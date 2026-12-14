use super::*;

fn sched(policy: SchedulePolicy, kv: usize, max_prefill: usize) -> Scheduler {
    Scheduler::new(SchedulerConfig {
        policy,
        kv_capacity: kv,
        max_prefill_tokens: max_prefill,
        page_size: 1,
    })
}

fn prompt(prefix: u32, shared: usize, unique: usize) -> Vec<Token> {
    let mut v: Vec<Token> = (0..shared as u32).map(|t| t + prefix * 1000).collect();
    v.extend((0..unique as u32).map(|t| 900_000 + prefix * 1000 + t));
    v
}

fn run_to_end(s: &mut Scheduler, rid: u64, tokens: usize) {
    for t in 0..tokens {
        s.on_decode_token(rid, 500_000 + t as Token).unwrap();
    }
    s.finish(rid).unwrap();
}

/// Every slot is either free in the pool or stored in the tree.
fn assert_no_leaks(s: &Scheduler) {
    assert_eq!(s.pool.available() + s.cache.total_size(), s.pool.capacity());
    s.cache.check_invariants();
}

#[test]
fn second_request_reuses_the_cached_prefix() {
    let mut s = sched(SchedulePolicy::Lpm, 1000, 1000);
    let system = prompt(1, 50, 0);
    let mut a = system.clone();
    a.extend([7, 7, 7]);
    let mut b = system.clone();
    b.extend([8, 8]);

    s.add_request(Request::new(1, a, 4, 0));
    let batch = s.get_next_batch().unwrap();
    assert_eq!(batch.cached_tokens, 0);
    assert_eq!(batch.extend_tokens, 53);
    run_to_end(&mut s, 1, 4);
    assert_no_leaks(&s);

    s.add_request(Request::new(2, b, 4, 1));
    let batch = s.get_next_batch().unwrap();
    assert_eq!(batch.cached_tokens, 50);
    assert_eq!(batch.extend_tokens, 2);
    run_to_end(&mut s, 2, 4);
    assert_no_leaks(&s);
}

#[test]
fn running_prefix_is_locked_against_eviction() {
    let mut s = sched(SchedulePolicy::Fcfs, 120, 1000);
    s.add_request(Request::new(1, prompt(1, 60, 0), 0, 0));
    s.get_next_batch().unwrap();
    s.finish(1).unwrap(); // 60 tokens cached, evictable

    let mut p = prompt(1, 60, 0);
    p.extend([1, 2, 3]);
    s.add_request(Request::new(2, p, 10, 1));
    s.get_next_batch().unwrap();
    assert_eq!(s.cache.protected_size(), 60);

    // A request needing the rest of the pool must not evict request 2's prefix.
    s.add_request(Request::new(3, prompt(2, 40, 0), 7, 2));
    let batch = s.get_next_batch().unwrap();
    assert_eq!(batch.rids, vec![3]);
    assert_eq!(s.cache.protected_size(), 60);
    run_to_end(&mut s, 2, 10);
    run_to_end(&mut s, 3, 7);
    assert_no_leaks(&s);
}

#[test]
fn admission_stops_when_kv_budget_runs_out() {
    let mut s = sched(SchedulePolicy::Fcfs, 100, 1000);
    s.add_request(Request::new(1, prompt(1, 40, 0), 20, 0)); // needs 60
    s.add_request(Request::new(2, prompt(2, 30, 0), 20, 1)); // needs 50: no room
    let batch = s.get_next_batch().unwrap();
    assert_eq!(batch.rids, vec![1]);
    assert_eq!(s.num_waiting(), 1);
    assert!(s.get_next_batch().is_none());

    run_to_end(&mut s, 1, 20);
    // Request 1's cache is evictable, so request 2 now fits.
    assert_eq!(s.get_next_batch().unwrap().rids, vec![2]);
    run_to_end(&mut s, 2, 20);
    assert_no_leaks(&s);
}

#[test]
fn prefill_token_limit_splits_batches() {
    let mut s = sched(SchedulePolicy::Fcfs, 10_000, 100);
    for i in 0..3 {
        s.add_request(Request::new(i, prompt(i as u32 + 1, 60, 0), 1, i));
    }
    assert_eq!(s.get_next_batch().unwrap().rids, vec![0]);
    assert_eq!(s.get_next_batch().unwrap().rids, vec![1]);
    assert_eq!(s.get_next_batch().unwrap().rids, vec![2]);
}

#[test]
fn lpm_prefers_longer_cached_prefixes() {
    let mut s = sched(SchedulePolicy::Lpm, 10_000, 10_000);
    s.add_request(Request::new(1, prompt(1, 100, 0), 0, 0));
    s.get_next_batch().unwrap();
    s.finish(1).unwrap();

    s.add_request(Request::new(2, prompt(2, 10, 5), 1, 1)); // no cache hit
    s.add_request(Request::new(3, prompt(1, 100, 5), 1, 2)); // 100 cached
    let batch = s.get_next_batch().unwrap();
    assert_eq!(batch.rids, vec![3, 2]);
    assert_eq!(batch.cached_tokens, 100);
}

#[test]
fn lpm_pushes_back_requests_sharing_an_uncached_prefix() {
    let planner = SchedulePlanner::new(SchedulePolicy::Lpm);
    let mut cache = RadixCache::new(1);
    let mut waiting = vec![
        Request::new(1, prompt(1, 64, 3), 1, 0),
        Request::new(2, prompt(1, 64, 4), 1, 1), // shares 64 tokens with 1
        Request::new(3, prompt(2, 10, 0), 1, 2),
    ];
    planner.calc_priority(&mut waiting, &mut cache);
    let order: Vec<u64> = waiting.iter().map(|r| r.rid).collect();
    assert_eq!(order, vec![1, 3, 2]);
}

#[test]
fn fcfs_and_lof_orders() {
    let mut cache = RadixCache::new(1);
    let mk = || {
        vec![
            Request::new(1, vec![1], 5, 2),
            Request::new(2, vec![2], 50, 1),
            Request::new(3, vec![3], 10, 0),
        ]
    };

    let mut w = mk();
    SchedulePlanner::new(SchedulePolicy::Fcfs).calc_priority(&mut w, &mut cache);
    assert_eq!(w.iter().map(|r| r.rid).collect::<Vec<_>>(), vec![3, 2, 1]);

    let mut w = mk();
    SchedulePlanner::new(SchedulePolicy::Lof).calc_priority(&mut w, &mut cache);
    assert_eq!(w.iter().map(|r| r.rid).collect::<Vec<_>>(), vec![2, 3, 1]);

    assert_eq!("lpm".parse::<SchedulePolicy>(), Ok(SchedulePolicy::Lpm));
    assert!("dfs-weight".parse::<SchedulePolicy>().is_err());
}

#[test]
fn unknown_request_is_an_error() {
    let mut s = sched(SchedulePolicy::Fcfs, 10, 10);
    assert_eq!(
        s.on_decode_token(9, 1),
        Err(SchedulerError::UnknownRequest(9))
    );
    assert!(s.finish(9).is_err());
}

#[test]
fn many_requests_with_shared_prefixes_do_not_leak() {
    let mut s = sched(SchedulePolicy::Lpm, 400, 200);
    let mut rid = 0u64;
    for round in 0..20u32 {
        for j in 0..4u32 {
            let mut p = prompt(round % 3, 30, 0);
            p.extend([round, j, 42]);
            s.add_request(Request::new(rid, p, 5, rid));
            rid += 1;
        }
        while let Some(batch) = s.get_next_batch() {
            for r in batch.rids {
                run_to_end(&mut s, r, 5);
            }
        }
        assert_eq!(s.num_waiting(), 0);
        assert_no_leaks(&s);
    }
}
