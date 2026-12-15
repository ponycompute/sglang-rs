use super::*;

fn sched(policy: SchedulePolicy, kv: usize, max_prefill: usize) -> Scheduler {
    sched_chunked(policy, kv, max_prefill, None, 1)
}

fn sched_chunked(
    policy: SchedulePolicy,
    kv: usize,
    max_prefill: usize,
    chunk: Option<usize>,
    page_size: usize,
) -> Scheduler {
    Scheduler::new(SchedulerConfig {
        policy,
        kv_capacity: kv,
        max_prefill_tokens: max_prefill,
        chunked_prefill_size: chunk,
        page_size,
        new_token_ratio: None,
        max_running_requests: None,
        priority: None,
        enable_mixed_chunk: false,
        speculative_num_draft_tokens: 0,
        eviction_policy: EvictionPolicy::Lru,
        policy_options: Default::default(),
        max_loras_per_batch: None,
        enable_session_radix_cache: false,
        hicache: None,
    })
}

fn entry(rid: u64, start: usize, len: usize, is_last_chunk: bool) -> PrefillEntry {
    PrefillEntry {
        rid,
        start,
        len,
        is_last_chunk,
    }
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
    assert_eq!(batch.rids(), vec![3]);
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
    assert_eq!(batch.rids(), vec![1]);
    assert_eq!(s.num_waiting(), 1);
    assert!(s.get_next_batch().is_none());

    run_to_end(&mut s, 1, 20);
    // Request 1's cache is evictable, so request 2 now fits.
    assert_eq!(s.get_next_batch().unwrap().rids(), vec![2]);
    run_to_end(&mut s, 2, 20);
    assert_no_leaks(&s);
}

#[test]
fn prefill_token_limit_splits_batches() {
    let mut s = sched(SchedulePolicy::Fcfs, 10_000, 100);
    for i in 0..3 {
        s.add_request(Request::new(i, prompt(i as u32 + 1, 60, 0), 1, i));
    }
    assert_eq!(s.get_next_batch().unwrap().rids(), vec![0]);
    assert_eq!(s.get_next_batch().unwrap().rids(), vec![1]);
    assert_eq!(s.get_next_batch().unwrap().rids(), vec![2]);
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
    assert_eq!(batch.rids(), vec![3, 2]);
    assert_eq!(batch.cached_tokens, 100);
}

#[test]
fn lpm_pushes_back_requests_sharing_an_uncached_prefix() {
    let mut planner = SchedulePlanner::new(SchedulePolicy::Lpm);
    let mut cache = RadixCache::new(1);
    let mut waiting = vec![
        Request::new(1, prompt(1, 64, 3), 1, 0),
        Request::new(2, prompt(1, 64, 4), 1, 1), // shares 64 tokens with 1
        Request::new(3, prompt(2, 10, 0), 1, 2),
    ];
    planner.calc_priority(&mut waiting, &mut cache, RankContext::default());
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
    SchedulePlanner::new(SchedulePolicy::Fcfs).calc_priority(
        &mut w,
        &mut cache,
        RankContext::default(),
    );
    assert_eq!(w.iter().map(|r| r.rid).collect::<Vec<_>>(), vec![3, 2, 1]);

    let mut w = mk();
    SchedulePlanner::new(SchedulePolicy::Lof).calc_priority(
        &mut w,
        &mut cache,
        RankContext::default(),
    );
    assert_eq!(w.iter().map(|r| r.rid).collect::<Vec<_>>(), vec![2, 3, 1]);

    assert_eq!("lpm".parse::<SchedulePolicy>(), Ok(SchedulePolicy::Lpm));
    assert!("dfs".parse::<SchedulePolicy>().is_err());
    for name in SchedulePolicy::NAMES {
        assert!(name.parse::<SchedulePolicy>().is_ok(), "{name}");
    }
}

fn rids(w: &[Request]) -> Vec<u64> {
    w.iter().map(|r| r.rid).collect()
}

fn rank(planner: &mut SchedulePlanner, w: &mut [Request], cache: &mut RadixCache, processed: u64) {
    let ctx = RankContext {
        processed_tokens: processed,
        running_routing_keys: None,
    };
    planner.calc_priority(w, cache, ctx);
}

#[test]
fn dfs_weight_walks_the_heaviest_subtree_first() {
    let mut cache = RadixCache::new(1);
    let a: Vec<Token> = (0..10).collect();
    let b: Vec<Token> = (100..110).collect();
    cache.insert(&a, &(0..10).collect::<Vec<_>>());
    cache.insert(&b, &(10..20).collect::<Vec<_>>());
    let with = |p: &[Token], extra: Token| {
        let mut v = p.to_vec();
        v.extend([extra, extra + 1]);
        v
    };
    // One request under `a`, two under `b`, one with nothing cached.
    let mut w = vec![
        Request::new(1, with(&a, 500), 1, 0),
        Request::new(2, vec![900, 901, 902], 1, 1),
        Request::new(3, with(&b, 600), 1, 2),
        Request::new(4, with(&b, 700), 1, 3),
    ];
    let mut p = SchedulePlanner::new(SchedulePolicy::DfsWeight);
    rank(&mut p, &mut w, &mut cache, 0);
    // b's subtree (weight 2) first, then a's, then the root's own request.
    assert_eq!(rids(&w), vec![3, 4, 1, 2]);
}

#[test]
fn hrrn_ages_by_processed_tokens() {
    let mut cache = RadixCache::new(1);
    let mut short = Request::new(1, (0..11).collect(), 1, 0);
    short.arrival_processed_tokens = 90; // waited 10 tokens for 10 uncached
    let mut long = Request::new(2, (100..201).collect(), 1, 1);
    long.arrival_processed_tokens = 0; // waited 100 tokens for 100 uncached
    let mut fresh = Request::new(3, (300..304).collect(), 1, 2);
    fresh.arrival_processed_tokens = 100; // waited 0 tokens
    let mut w = vec![short, long, fresh];
    let mut p = SchedulePlanner::new(SchedulePolicy::Hrrn);
    rank(&mut p, &mut w, &mut cache, 100);
    // Response ratios: short 1+10/11, long 1+100/101, fresh 1+0.
    assert_eq!(rids(&w), vec![2, 1, 3]);
}

#[test]
fn shortest_prefill_first_with_aging() {
    let mut cache = RadixCache::new(1);
    let cached: Vec<Token> = (0..50).collect();
    cache.insert(&cached, &(0..50).collect::<Vec<_>>());
    let mk = || {
        let mut long_cached = cached.clone();
        long_cached.extend(1000..1005); // 55 tokens, 49 cached: 6 uncached
        let mut old = Request::new(1, (200..240).collect(), 1, 0); // 40 uncached
        old.arrival_processed_tokens = 0;
        let mut mid = Request::new(2, (300..320).collect(), 1, 1); // 20 uncached
        mid.arrival_processed_tokens = 100;
        let mut hit = Request::new(3, long_cached, 1, 2);
        hit.arrival_processed_tokens = 100;
        vec![old, mid, hit]
    };
    let mut w = mk();
    let mut p = SchedulePlanner::new(SchedulePolicy::ShortestPrefillFirst);
    rank(&mut p, &mut w, &mut cache, 100);
    assert_eq!(rids(&w), vec![3, 2, 1]);

    // With aging 0.5, the old request's rank is 40 - 0.5 * 100 = -10.
    let options = PolicyOptions {
        shortest_prefill_aging_factor: 0.5,
        ..Default::default()
    };
    let mut p = SchedulePlanner::new(SchedulePolicy::ShortestPrefillFirst)
        .with_options(options)
        .unwrap();
    let mut w = mk();
    rank(&mut p, &mut w, &mut cache, 100);
    assert_eq!(rids(&w), vec![1, 3, 2]);

    let err = SchedulePlanner::new(SchedulePolicy::Fcfs)
        .with_options(options)
        .unwrap_err();
    assert!(err.contains("requires schedule_policy=shortest-prefill-first"));
}

#[test]
fn uniboost_boosts_short_prefills_but_not_forever() {
    let o = PolicyOptions {
        uniboost_rank_invariant: true,
        ..Default::default()
    };
    // gamma 10/s, alpha 64us/token: 100 tokens = 6.4 ms of work.
    let mut short = Request::new(1, (0..101).collect(), 1, 1);
    short.arrival_processed_tokens = 1000;
    let mut long = Request::new(2, (1000..11001).collect(), 1, 0);
    long.arrival_processed_tokens = 0;
    let rs = policy::uniboost_rank(&o, &short, policy::prefill_work(&short));
    let rl = policy::uniboost_rank(&o, &long, policy::prefill_work(&long));
    // The short request arrived 64 ms later but its boost, ln(1/(1-e^-0.064))/10
    // = 0.28 s, outweighs that.
    assert!(rs < rl, "{rs} {rl}");
    let mut w = vec![long.clone(), short.clone()];
    let mut p = SchedulePlanner::new(SchedulePolicy::UniBoost)
        .with_options(o)
        .unwrap();
    rank(&mut p, &mut w, &mut RadixCache::new(1), 1000);
    assert_eq!(rids(&w), vec![1, 2]);

    // A short request arriving 10 s of tokens later waits its turn.
    let mut late = short;
    late.arrival_processed_tokens = 200_000; // 12.8 s
    let mut w = vec![late, long];
    rank(&mut p, &mut w, &mut RadixCache::new(1), 200_000);
    assert_eq!(rids(&w), vec![2, 1]);

    let bad = PolicyOptions {
        uniboost_gamma: 0.0,
        ..Default::default()
    };
    assert!(SchedulePlanner::new(SchedulePolicy::UniBoost)
        .with_options(bad)
        .is_err());
}

#[test]
fn random_and_routing_key_orders() {
    let mut cache = RadixCache::new(1);
    let mk = || -> Vec<Request> {
        (0..20u64)
            .map(|i| Request::new(i, vec![i as Token], 1, i))
            .collect()
    };
    let mut w = mk();
    let mut p = SchedulePlanner::new(SchedulePolicy::Random).with_seed(7);
    rank(&mut p, &mut w, &mut cache, 0);
    let mut sorted = rids(&w);
    assert_ne!(sorted, (0..20).collect::<Vec<_>>());
    sorted.sort();
    assert_eq!(sorted, (0..20).collect::<Vec<_>>());

    let keyed = |rid: u64, k: Option<&str>| {
        Request::new(rid, vec![rid as Token], 1, rid).with_routing_key(k.map(String::from))
    };
    let mut w = vec![
        keyed(1, None),
        keyed(2, Some("b")),
        keyed(3, Some("z")),
        keyed(4, Some("a")),
        keyed(5, Some("b")),
    ];
    let counts: HashMap<String, usize> = [("a".to_string(), 1), ("b".to_string(), 3)].into();
    let ctx = RankContext {
        processed_tokens: 0,
        running_routing_keys: Some(&counts),
    };
    SchedulePlanner::new(SchedulePolicy::RoutingKey).calc_priority(&mut w, &mut cache, ctx);
    // Most frequent running key first; unknown keys after, by key.
    assert_eq!(rids(&w), vec![2, 5, 4, 1, 3]);
}

#[test]
fn routing_key_policy_follows_running_requests() {
    let mut s = sched(SchedulePolicy::RoutingKey, 1000, 1000);
    s.add_request(Request::new(1, vec![1, 2], 8, 0).with_routing_key(Some("x".into())));
    s.get_next_batch().unwrap();
    s.add_request(Request::new(2, vec![3, 4], 8, 1).with_routing_key(Some("y".into())));
    s.add_request(Request::new(3, vec![5, 6], 8, 2).with_routing_key(Some("x".into())));
    s.max_running_requests = Some(2);
    let batch = s.get_next_batch().unwrap();
    assert_eq!(batch.rids(), vec![3]);
}

#[test]
fn processed_tokens_stamp_arrivals() {
    let mut s = sched(SchedulePolicy::Hrrn, 1000, 1000);
    s.add_request(Request::new(1, (0..10).collect(), 8, 0));
    s.get_next_batch().unwrap();
    s.add_request(Request::new(2, (20..30).collect(), 8, 1));
    assert_eq!(s.waiting[0].arrival_processed_tokens, 10);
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
            for r in batch.rids() {
                run_to_end(&mut s, r, 5);
            }
        }
        assert_eq!(s.num_waiting(), 0);
        assert_no_leaks(&s);
    }
}

// ---- chunked prefill ------------------------------------------------------

#[test]
fn long_prompt_is_split_into_chunks() {
    let mut s = sched_chunked(SchedulePolicy::Fcfs, 10_000, 10_000, Some(100), 1);
    s.add_request(Request::new(1, prompt(1, 250, 0), 5, 0));

    let b = s.get_next_batch().unwrap();
    assert_eq!(b.entries, vec![entry(1, 0, 100, false)]);
    assert!(s.chunked().is_some());
    assert!(s.on_decode_token(1, 7).is_err(), "no decoding mid-prefill");

    let b = s.get_next_batch().unwrap();
    assert_eq!(b.entries, vec![entry(1, 100, 100, false)]);
    assert_eq!(b.cached_tokens, 100);

    let b = s.get_next_batch().unwrap();
    assert_eq!(b.entries, vec![entry(1, 200, 50, true)]);
    assert!(s.chunked().is_none());
    assert!(s.get_next_batch().is_none());

    run_to_end(&mut s, 1, 5);
    assert_no_leaks(&s);
    assert_eq!(s.cache.match_prefix(&prompt(1, 250, 0)).prefix_len(), 250);
}

#[test]
fn finished_chunks_are_cached_and_locked_between_batches() {
    let mut s = sched_chunked(SchedulePolicy::Lpm, 10_000, 10_000, Some(100), 1);
    let long = prompt(1, 300, 0);
    s.add_request(Request::new(1, long.clone(), 1, 0));
    s.get_next_batch().unwrap(); // chunk [0, 100)

    // A second request with the same first 150 tokens arrives. The next pass
    // first publishes chunk 1, so request 2 reuses its 100 tokens.
    let mut other = long[..150].to_vec();
    other.extend([1, 2, 3]);
    s.add_request(Request::new(2, other, 1, 1));
    let b = s.get_next_batch().unwrap(); // chunk [100, 200) spends the budget
    assert_eq!(b.entries, vec![entry(1, 100, 100, false)]);
    assert_eq!(s.cache.protected_size(), 100);
    assert_eq!(s.cache.evictable_size(), 0, "chunk 1 must not be evictable");

    // The last chunk spends the whole chunk budget; request 2 waits a pass.
    let b = s.get_next_batch().unwrap();
    assert_eq!(b.entries, vec![entry(1, 200, 100, true)]);
    let b = s.get_next_batch().unwrap();
    assert_eq!(
        b.entries,
        vec![entry(2, 150, 3, true)],
        "request 2 reuses all 150 shared tokens"
    );
    run_to_end(&mut s, 1, 1);
    run_to_end(&mut s, 2, 1);
    assert_no_leaks(&s);
}

#[test]
fn only_one_request_is_chunked_at_a_time() {
    let mut s = sched_chunked(SchedulePolicy::Fcfs, 10_000, 10_000, Some(100), 1);
    s.add_request(Request::new(1, prompt(1, 150, 0), 1, 0));
    s.add_request(Request::new(2, prompt(2, 150, 0), 1, 1));

    assert_eq!(
        s.get_next_batch().unwrap().entries,
        vec![entry(1, 0, 100, false)]
    );
    // Request 1 finishes its prompt with 50 tokens; the 50 left over may not
    // start a second chunked request in the same batch.
    assert_eq!(
        s.get_next_batch().unwrap().entries,
        vec![entry(1, 100, 50, true)]
    );
    assert_eq!(
        s.get_next_batch().unwrap().entries,
        vec![entry(2, 0, 100, false)]
    );
    assert_eq!(
        s.get_next_batch().unwrap().entries,
        vec![entry(2, 100, 50, true)]
    );
    run_to_end(&mut s, 1, 1);
    run_to_end(&mut s, 2, 1);
    assert_no_leaks(&s);
}

#[test]
fn leftover_chunk_budget_goes_to_the_next_request() {
    let mut s = sched_chunked(SchedulePolicy::Fcfs, 10_000, 10_000, Some(100), 1);
    s.add_request(Request::new(1, prompt(1, 30, 0), 1, 0));
    s.add_request(Request::new(2, prompt(2, 200, 0), 1, 1));
    let b = s.get_next_batch().unwrap();
    assert_eq!(
        b.entries,
        vec![entry(1, 0, 30, true), entry(2, 0, 70, false)]
    );
    assert_eq!(b.extend_tokens, 100);
    assert_eq!(
        s.get_next_batch().unwrap().entries,
        vec![entry(2, 70, 100, false)]
    );
    assert_eq!(
        s.get_next_batch().unwrap().entries,
        vec![entry(2, 170, 30, true)]
    );
    run_to_end(&mut s, 1, 1);
    run_to_end(&mut s, 2, 1);
    assert_no_leaks(&s);
}

#[test]
fn chunk_boundaries_land_on_pages() {
    let mut s = sched_chunked(SchedulePolicy::Fcfs, 10_000, 10_000, Some(10), 4);
    s.add_request(Request::new(1, prompt(1, 25, 0), 2, 0));
    let mut starts = Vec::new();
    while let Some(b) = s.get_next_batch() {
        let e = b.entries[0];
        starts.push((e.start, e.len, e.is_last_chunk));
    }
    // 10-token chunks are cut to 8 so each chunk ends on a 4-token page.
    assert_eq!(starts, vec![(0, 8, false), (8, 8, false), (16, 9, true)]);
    run_to_end(&mut s, 1, 2);
    assert_no_leaks(&s);
}

#[test]
fn chunked_request_waits_when_kv_runs_out_and_blocks_others() {
    let mut s = sched_chunked(SchedulePolicy::Fcfs, 120, 10_000, Some(100), 1);
    s.add_request(Request::new(1, prompt(1, 200, 0), 1, 0));
    assert_eq!(
        s.get_next_batch().unwrap().entries,
        vec![entry(1, 0, 100, false)]
    );
    assert_eq!(
        s.get_next_batch().unwrap().entries,
        vec![entry(1, 100, 20, false)]
    );
    // The pool is full and everything cached is locked by request 1. A short
    // request must not jump ahead (SGLang would retract here; not ported yet).
    s.add_request(Request::new(2, prompt(2, 1, 0), 1, 1));
    assert!(s.get_next_batch().is_none());
    assert_eq!(s.num_waiting(), 1);
}

#[test]
fn without_chunking_long_prompts_run_whole() {
    let mut s = sched_chunked(SchedulePolicy::Fcfs, 10_000, 100, None, 1);
    s.add_request(Request::new(1, prompt(1, 250, 0), 1, 0));
    assert_eq!(
        s.get_next_batch().unwrap().entries,
        vec![entry(1, 0, 250, true)]
    );
}

#[test]
fn many_chunked_requests_with_shared_prefixes_do_not_leak() {
    for page_size in [1usize, 4] {
        let mut s = sched_chunked(SchedulePolicy::Lpm, 2_000, 400, Some(64), page_size);
        let mut rid = 0u64;
        for round in 0..15u32 {
            for j in 0..3u32 {
                let mut p = prompt(round % 2, 90 + (j as usize) * 37, 0);
                p.extend([round, j, 42]);
                s.add_request(Request::new(rid, p, 6, rid));
                rid += 1;
            }
            while let Some(batch) = s.get_next_batch() {
                for e in batch.entries.iter().filter(|e| e.is_last_chunk) {
                    run_to_end(&mut s, e.rid, 6);
                }
                s.cache.check_invariants();
            }
            assert_eq!(s.num_waiting(), 0);
            assert!(s.chunked().is_none());
            assert_no_leaks(&s);
        }
    }
}

fn sched_ratio(kv: usize, max_prefill: usize) -> Scheduler {
    Scheduler::new(SchedulerConfig {
        policy: SchedulePolicy::Fcfs,
        kv_capacity: kv,
        max_prefill_tokens: max_prefill,
        chunked_prefill_size: None,
        page_size: 1,
        new_token_ratio: Some(NewTokenRatioConfig::default()),
        max_running_requests: None,
        priority: None,
        enable_mixed_chunk: false,
        speculative_num_draft_tokens: 0,
        eviction_policy: EvictionPolicy::Lru,
        policy_options: Default::default(),
        max_loras_per_batch: None,
        enable_session_radix_cache: false,
        hicache: None,
    })
}

/// Runs one decode step for every request the scheduler picks.
fn decode_step(s: &mut Scheduler, token: Token) -> DecodeStep {
    let step = s.prepare_decode();
    for &rid in &step.rids {
        s.on_decode_token(rid, token).unwrap();
    }
    step
}

#[test]
fn full_reservation_never_needs_retraction() {
    let mut s = sched(SchedulePolicy::Fcfs, 100, 1000);
    for rid in 0..4 {
        s.add_request(Request::new(rid, prompt(rid as u32, 0, 10), 15, rid));
    }
    s.get_next_batch().unwrap();
    assert_eq!(s.num_running(), 4);
    for t in 0..15 {
        let step = decode_step(&mut s, t);
        assert!(step.retracted.is_empty());
        assert_eq!(step.rids.len(), 4);
    }
    for rid in 0..4 {
        s.finish(rid).unwrap();
    }
    assert_no_leaks(&s);
}

#[test]
fn ratio_admits_more_and_retracts_when_it_guessed_low() {
    let mut s = sched_ratio(200, 1000);
    for rid in 0..4 {
        s.add_request(Request::new(rid, prompt(rid as u32, 0, 10), 60, rid));
    }
    // New requests reserve their full budget, so the first batch takes two
    // (10 + 60 each). Running requests reserve only 0.7 of theirs, which
    // leaves room for a third; full reservation would not.
    assert_eq!(s.get_next_batch().unwrap().entries.len(), 2);
    assert_eq!(s.get_next_batch().unwrap().entries.len(), 1);
    assert!(s.get_next_batch().is_none());
    assert_eq!(s.num_running(), 3);

    let mut retracted = Vec::new();
    for t in 0..60 {
        let step = decode_step(&mut s, 100 + t);
        retracted.extend(step.retracted);
        assert!(step.aborted.is_empty());
    }
    // 3 x 70 tokens do not fit in 200, so one request had to step back.
    assert_eq!(retracted.len(), 1);
    assert_eq!(s.num_running(), 2);
    s.cache.check_invariants();
}

#[test]
fn retraction_picks_fewest_outputs_then_longest_prompt() {
    let mut s = sched(SchedulePolicy::Fcfs, 1000, 1000);
    s.add_request(Request::new(1, prompt(1, 0, 10), 100, 0));
    s.get_next_batch().unwrap();
    s.on_decode_token(1, 7).unwrap();
    s.add_request(Request::new(2, prompt(2, 0, 30), 100, 1));
    s.add_request(Request::new(3, prompt(3, 0, 20), 100, 2));
    s.get_next_batch().unwrap();

    // 1 has an output; 2 and 3 have none, and 2 has the longer prompt.
    let mut hogs = Vec::new();
    let mut victims = Vec::new();
    for _ in 0..2 {
        hogs.push(s.pool.alloc(s.pool.available()).unwrap());
        let step = s.prepare_decode();
        victims.extend(step.retracted);
    }
    assert_eq!(victims, vec![2, 3]);
    assert_eq!(s.prepare_decode().rids, vec![1]);
    for h in hogs {
        s.pool.free(h);
    }
}

#[test]
fn retracted_request_resumes_with_its_tokens_and_cached_prefix() {
    let mut s = sched(SchedulePolicy::Fcfs, 1000, 1000);
    let system = prompt(1, 40, 0);
    // Cache the system prompt first so the retracted request keeps a prefix.
    s.add_request(Request::new(9, system.clone(), 0, 0));
    s.get_next_batch().unwrap();
    s.finish(9).unwrap();

    let mut p = system.clone();
    p.extend([5, 6, 7]);
    s.add_request(Request::new(1, p.clone(), 10, 1));
    let batch = s.get_next_batch().unwrap();
    assert_eq!(batch.cached_tokens, 40);
    for t in [11, 12, 13] {
        s.on_decode_token(1, t).unwrap();
    }
    assert!(s.retract(1));
    assert_eq!(s.num_running(), 0);
    assert_eq!(s.num_waiting(), 1);
    assert_no_leaks(&s);

    let batch = s.get_next_batch().unwrap();
    // The system prompt is still cached; prompt tail and outputs are redone.
    assert_eq!(batch.entries, vec![entry(1, 40, 6, true)]);
    let r = s.running(1).unwrap();
    assert_eq!(r.req.retraction_count, 1);
    assert_eq!(r.req.max_new_tokens, 7);
    assert_eq!(r.req.origin_input_len, 43);
    for t in [14, 15] {
        s.on_decode_token(1, t).unwrap();
    }
    let done = s.finish(1).unwrap();
    assert_eq!(done.all_output_ids(), vec![11, 12, 13, 14, 15]);
    assert_no_leaks(&s);
}

#[test]
fn last_request_is_aborted_when_it_cannot_decode() {
    let mut s = sched(SchedulePolicy::Fcfs, 50, 1000);
    s.add_request(Request::new(1, prompt(1, 0, 10), 5, 0));
    s.get_next_batch().unwrap();
    let free = s.pool.available();
    let hog = s.pool.alloc(free).unwrap();
    let step = s.prepare_decode();
    assert!(step.rids.is_empty());
    assert!(step.retracted.is_empty());
    assert_eq!(step.aborted.len(), 1);
    assert_eq!(step.aborted[0].req.rid, 1);
    s.pool.free(hog);
    assert_no_leaks(&s);
}

#[test]
fn ratio_decays_while_decoding_and_resets_when_idle() {
    let mut s = sched_ratio(10_000, 1000);
    s.add_request(Request::new(1, prompt(1, 0, 10), 1000, 0));
    s.get_next_batch().unwrap();
    let start = s.new_token_ratio().unwrap();
    for t in 0..10 {
        decode_step(&mut s, t);
    }
    assert!(s.new_token_ratio().unwrap() < start);
    s.finish(1).unwrap();
    s.prepare_decode();
    assert_eq!(s.new_token_ratio().unwrap(), start);
}

#[test]
fn memory_pressure_workload_finishes_without_leaks() {
    // Many requests with shared prefixes, a small pool and the ratio
    // reservation: retractions happen, and every request still finishes
    // with exactly its budget of tokens.
    let mut s = sched_ratio(250, 200);
    let budget = |rid: u64| 40 + (rid as usize * 7) % 50;
    for rid in 0..20u64 {
        s.add_request(Request::new(
            rid,
            prompt((rid % 3) as u32, 20, 5),
            budget(rid),
            rid,
        ));
    }
    let mut finished = std::collections::HashMap::new();
    let mut retractions = 0;
    for _ in 0..10_000 {
        if finished.len() == 20 {
            break;
        }
        s.get_next_batch();
        let step = s.prepare_decode();
        retractions += step.retracted.len();
        assert!(step.aborted.is_empty());
        for &rid in &step.rids {
            s.on_decode_token(rid, 1).unwrap();
            let r = s.running(rid).unwrap();
            if r.output_ids.len() >= r.req.max_new_tokens {
                let done = s.finish(rid).unwrap();
                finished.insert(rid, done.all_output_ids().len());
            }
        }
    }
    assert_eq!(finished.len(), 20);
    for (rid, n) in finished {
        assert_eq!(n, budget(rid), "request {rid}");
    }
    assert!(
        retractions > 0,
        "the pool is small enough to force retractions"
    );
    assert_no_leaks(&s);
}

fn sched_prio(kv: usize, max_running: Option<usize>, prio: PriorityConfig) -> Scheduler {
    Scheduler::new(SchedulerConfig {
        new_token_ratio: None,
        max_running_requests: max_running,
        priority: Some(prio),
        ..SchedulerConfig::new(kv, 1000)
    })
}

#[test]
fn priority_orders_the_queue_before_the_policy() {
    let mut s = sched_prio(1000, Some(1), PriorityConfig::default());
    s.add_request(Request::new(1, prompt(1, 0, 5), 1, 0).with_priority(1));
    s.add_request(Request::new(2, prompt(2, 0, 5), 1, 1).with_priority(5));
    s.add_request(Request::new(3, prompt(3, 0, 5), 1, 2).with_priority(5));
    let mut order = Vec::new();
    while let Some(b) = s.get_next_batch() {
        let rid = b.entries[0].rid;
        order.push(rid);
        s.finish(rid).unwrap();
    }
    assert_eq!(order, vec![2, 3, 1]);

    let low_first = PriorityConfig {
        low_values_first: true,
        ..PriorityConfig::default()
    };
    let mut s = sched_prio(1000, Some(1), low_first);
    s.add_request(Request::new(1, prompt(1, 0, 5), 1, 0).with_priority(1));
    s.add_request(Request::new(2, prompt(2, 0, 5), 1, 1).with_priority(5));
    let b = s.get_next_batch().unwrap();
    assert_eq!(b.rids(), vec![1]);
}

#[test]
fn urgent_request_preempts_less_urgent_running_ones() {
    let mut s = sched_prio(100, None, PriorityConfig::default());
    s.add_request(Request::new(1, prompt(1, 0, 20), 20, 0).with_priority(0));
    s.add_request(Request::new(2, prompt(2, 0, 20), 20, 1).with_priority(0));
    assert_eq!(s.get_next_batch().unwrap().entries.len(), 2);
    for t in 0..3 {
        s.on_decode_token(1, t).unwrap();
        s.on_decode_token(2, t).unwrap();
    }
    // 20 free tokens; the urgent request needs 30 + 10.
    s.add_request(Request::new(3, prompt(3, 0, 30), 10, 2).with_priority(100));
    let b = s.get_next_batch().unwrap();
    assert_eq!(b.rids(), vec![3]);
    // The most recent arrival among equals goes first, and one is enough.
    assert_eq!(b.preempted, vec![2]);
    assert!(s.running(1).is_some());
    assert_eq!(s.num_waiting(), 1);

    run_to_end(&mut s, 3, 10);
    run_to_end(&mut s, 1, 17);
    let b = s.get_next_batch().unwrap();
    assert_eq!(b.entries, vec![entry(2, 0, 23, true)]);
    for t in 0..17 {
        s.on_decode_token(2, 50 + t).unwrap();
    }
    assert_eq!(s.finish(2).unwrap().all_output_ids().len(), 20);
    assert_no_leaks(&s);
}

#[test]
fn preemption_needs_a_priority_gap_above_the_threshold() {
    let mut s = sched_prio(100, None, PriorityConfig::default());
    s.add_request(Request::new(1, prompt(1, 0, 40), 40, 0).with_priority(0));
    s.get_next_batch().unwrap();
    // Better by exactly the threshold: not enough.
    s.add_request(Request::new(2, prompt(2, 0, 30), 10, 1).with_priority(10));
    assert!(s.get_next_batch().is_none());
    assert!(s.running(1).is_some());

    let no_preempt = PriorityConfig {
        enable_preemption: false,
        ..PriorityConfig::default()
    };
    let mut s = sched_prio(100, None, no_preempt);
    s.add_request(Request::new(1, prompt(1, 0, 40), 40, 0));
    s.get_next_batch().unwrap();
    s.add_request(Request::new(2, prompt(2, 0, 30), 10, 1).with_priority(1000));
    assert!(s.get_next_batch().is_none());
}

#[test]
fn max_running_requests_caps_admission_and_preemption_frees_a_slot() {
    let mut s = sched_prio(1000, Some(2), PriorityConfig::default());
    for rid in 0..3 {
        s.add_request(Request::new(rid, prompt(rid as u32, 0, 5), 5, rid));
    }
    assert_eq!(s.get_next_batch().unwrap().entries.len(), 2);
    assert!(s.get_next_batch().is_none());
    assert_eq!(s.num_running(), 2);

    s.add_request(Request::new(9, prompt(9, 0, 5), 5, 9).with_priority(50));
    let b = s.get_next_batch().unwrap();
    assert_eq!(b.rids(), vec![9]);
    assert_eq!(b.preempted, vec![1]);
    assert_eq!(s.num_running(), 2);
}

#[test]
fn schedule_prefers_prefill_then_decodes() {
    let mut s = sched(SchedulePolicy::Fcfs, 1000, 1000);
    s.add_request(Request::new(1, prompt(1, 0, 10), 2, 0));
    let f = s.schedule().unwrap();
    assert_eq!(f.mode, ForwardMode::Extend);
    s.on_decode_token(1, 1).unwrap();
    let f = s.schedule().unwrap();
    assert_eq!(f.mode, ForwardMode::Decode);
    assert_eq!(f.decode.rids, vec![1]);
    s.on_decode_token(1, 2).unwrap();
    s.finish(1).unwrap();
    assert!(s.schedule().is_none());
}

#[test]
fn mixed_chunk_folds_decode_rows_into_the_prefill() {
    let mut s = Scheduler::new(SchedulerConfig {
        new_token_ratio: None,
        chunked_prefill_size: Some(64),
        enable_mixed_chunk: true,
        ..SchedulerConfig::new(10_000, 1000)
    });
    s.add_request(Request::new(1, prompt(1, 0, 10), 50, 0));
    s.add_request(Request::new(2, prompt(2, 0, 10), 50, 1));
    assert_eq!(s.schedule().unwrap().mode, ForwardMode::Extend);
    s.on_decode_token(1, 1).unwrap();
    s.on_decode_token(2, 1).unwrap();

    s.add_request(Request::new(3, prompt(3, 0, 200), 5, 2));
    let f = s.schedule().unwrap();
    assert_eq!(f.mode, ForwardMode::Mixed);
    assert_eq!(f.decode.rids, vec![1, 2]);
    // Two decode rows leave 62 of the 64-token chunk for the prompt.
    assert_eq!(f.prefill.unwrap().entries, vec![entry(3, 0, 62, false)]);
}

#[test]
fn engine_loop_with_priorities_and_pressure_finishes_everything() {
    let mut s = Scheduler::new(SchedulerConfig {
        policy: SchedulePolicy::Lpm,
        chunked_prefill_size: Some(32),
        enable_mixed_chunk: true,
        max_running_requests: Some(6),
        priority: Some(PriorityConfig::default()),
        ..SchedulerConfig::new(400, 128)
    });
    let budget = |rid: u64| 20 + (rid as usize * 13) % 60;
    let mut next = 0u64;
    let mut finished = std::collections::HashMap::new();
    let (mut preemptions, mut retractions) = (0, 0);
    for step in 0..20_000u64 {
        if next < 40 && step % 3 == 0 {
            let prio = if next % 7 == 0 {
                100
            } else {
                (next % 3) as i64
            };
            let p = prompt((next % 4) as u32, 24, 5 + (next as usize % 40));
            s.add_request(Request::new(next, p, budget(next), next).with_priority(prio));
            next += 1;
        }
        let Some(f) = s.schedule() else {
            if next == 40 && finished.len() == 40 {
                break;
            }
            continue;
        };
        assert!(f.decode.aborted.is_empty());
        retractions += f.decode.retracted.len();
        let mut produced: Vec<u64> = f.decode.rids.clone();
        if let Some(p) = &f.prefill {
            preemptions += p.preempted.len();
            produced.extend(p.entries.iter().filter(|e| e.is_last_chunk).map(|e| e.rid));
        }
        for rid in produced {
            s.on_decode_token(rid, 7).unwrap();
            let r = s.running(rid).unwrap();
            if r.output_ids.len() >= r.req.max_new_tokens {
                let done = s.finish(rid).unwrap();
                finished.insert(rid, done.all_output_ids().len());
            }
        }
    }
    assert_eq!(finished.len(), 40);
    for (rid, n) in finished {
        assert_eq!(n, budget(rid), "request {rid}");
    }
    assert!(preemptions + retractions > 0);
    assert_no_leaks(&s);
}

#[test]
fn request_larger_than_the_pool_is_rejected() {
    let mut s = sched(SchedulePolicy::Fcfs, 100, 1000);
    let err = s
        .try_add_request(Request::new(1, prompt(1, 0, 90), 20, 0))
        .unwrap_err();
    assert_eq!(
        err,
        SchedulerError::RequestTooLarge {
            rid: 1,
            needed: 110,
            capacity: 100
        }
    );
    assert!(s
        .try_add_request(Request::new(2, prompt(1, 0, 80), 20, 0))
        .is_ok());
    assert_eq!(s.num_waiting(), 1);
}

#[test]
fn rows_carry_tokens_positions_and_slots() {
    let mut s = Scheduler::new(SchedulerConfig {
        new_token_ratio: None,
        chunked_prefill_size: Some(8),
        ..SchedulerConfig::new(1000, 1000)
    });
    let p = prompt(1, 0, 12);
    s.add_request(Request::new(1, p.clone(), 3, 0));
    let f = s.schedule().unwrap();
    assert_eq!(f.extend_rows.len(), 1);
    let row = &f.extend_rows[0];
    assert_eq!(
        (row.start, row.tokens.as_slice(), row.sample),
        (0, &p[..8], false)
    );
    assert_eq!(row.kv_indices.len(), 8);

    let f = s.schedule().unwrap();
    let row = &f.extend_rows[0];
    assert_eq!(
        (row.start, row.tokens.as_slice(), row.sample),
        (8, &p[8..], true)
    );
    assert_eq!(row.kv_indices.len(), 12);
    s.on_decode_token(1, 77).unwrap();

    let f = s.schedule().unwrap();
    assert_eq!(f.mode, ForwardMode::Decode);
    let row = &f.decode_rows[0];
    assert_eq!((row.position, row.input), (12, Some(77)));
    assert_eq!(row.kv_indices.len(), 13);
    assert_eq!(
        &row.kv_indices[..12],
        s.kv_indices(1).unwrap().get(..12).unwrap()
    );
}

#[test]
fn speculative_rows_take_draft_slots_and_verify_frees_rejects() {
    let mut s = Scheduler::new(SchedulerConfig {
        new_token_ratio: None,
        speculative_num_draft_tokens: 3,
        ..SchedulerConfig::new(1000, 1000)
    });
    s.add_request(Request::new(1, prompt(1, 0, 10), 20, 0));
    s.schedule().unwrap();
    s.on_decode_token(1, 5).unwrap();

    let f = s.schedule().unwrap();
    let row = &f.decode_rows[0];
    assert_eq!((row.position, row.input), (10, Some(5)));
    assert_eq!(row.kv_indices.len(), 14);
    let free_before = s.pool.available();
    // Two drafts accepted, then the bonus token: one draft slot rejected.
    s.on_verify(1, &[6, 7, 8]).unwrap();
    assert_eq!(s.pool.available(), free_before + 1);
    let r = s.running(1).unwrap();
    assert_eq!(r.kv_indices.len(), r.committed_kv_len());
    assert_eq!(r.output_ids, vec![5, 6, 7, 8]);

    let f = s.schedule().unwrap();
    assert_eq!(f.decode_rows[0].position, 13);
    s.on_verify(1, &[9]).unwrap();
    s.finish(1).unwrap();
    assert_no_leaks(&s);
}

#[test]
fn overlap_schedules_ahead_with_future_tokens() {
    let mut s = Scheduler::new(SchedulerConfig {
        new_token_ratio: None,
        ..SchedulerConfig::new(1000, 1000)
    });
    s.add_request(Request::new(1, prompt(1, 0, 10), 3, 0));
    // Pass 1 (prefill) is launched; pass 2 is planned before its token is in.
    let p1 = s.schedule().unwrap();
    assert_eq!(p1.mode, ForwardMode::Extend);
    let p2 = s.schedule().unwrap();
    assert_eq!(p2.decode_rows[0].position, 10);
    assert_eq!(p2.decode_rows[0].input, None);
    s.on_decode_token(1, 41).unwrap(); // pass 1's output
    let p3 = s.schedule().unwrap();
    assert_eq!(p3.decode_rows[0].position, 11);
    assert_eq!(p3.decode_rows[0].input, None);
    s.on_decode_token(1, 42).unwrap(); // pass 2's output
    s.on_decode_token(1, 43).unwrap(); // pass 3's output: budget reached
                                       // Pass 4 was planned ahead and is wasted; its slot is freed on finish.
    s.schedule().unwrap();
    let done = s.finish(1).unwrap();
    assert_eq!(done.output_ids, vec![41, 42, 43]);
    let mut seq = prompt(1, 0, 10);
    seq.extend([41, 42, 43]);
    // Prompt and outputs but the newest are cached.
    assert_eq!(s.cache.match_prefix(&seq).prefix_len(), 12);
    assert_no_leaks(&s);
}

#[test]
fn abort_frees_waiting_chunked_and_running() {
    let mut s = Scheduler::new(SchedulerConfig {
        new_token_ratio: None,
        chunked_prefill_size: Some(4),
        ..SchedulerConfig::new(1000, 1000)
    });
    s.add_request(Request::new(1, prompt(1, 0, 10), 5, 0));
    s.add_request(Request::new(2, prompt(2, 0, 3), 5, 1));
    s.schedule().unwrap(); // first chunk of request 1
    assert!(s.chunked().is_some());
    assert!(s.is_waiting(2));
    assert!(s.abort(1));
    assert!(s.chunked().is_none());
    s.schedule().unwrap(); // request 2 prefills
    s.on_decode_token(2, 9).unwrap();
    assert!(s.abort(2));
    assert!(!s.abort(2));
    assert_eq!(s.num_running(), 0);
    assert_no_leaks(&s);
}

#[test]
fn max_loras_per_batch_skips_requests_over_the_limit() {
    let mut s = Scheduler::new(SchedulerConfig {
        new_token_ratio: None,
        max_loras_per_batch: Some(2),
        ..SchedulerConfig::new(1000, 1000)
    });
    for (rid, lora) in [(1, Some(10)), (2, Some(20)), (3, None), (4, Some(10))] {
        s.add_request(Request::new(rid, prompt(rid as u32, 0, 4), 2, rid).with_lora_id(lora));
    }
    let rids = |f: &ForwardBatch| f.extend_rows.iter().map(|r| r.rid).collect::<Vec<_>>();
    // The base model would be a third adapter; request 4 shares one.
    let f = s.schedule().unwrap();
    assert_eq!(rids(&f), vec![1, 2, 4]);
    for rid in [1, 2, 4] {
        s.on_decode_token(rid, 5).unwrap();
    }
    // While they run, request 3 still waits.
    let f = s.schedule().unwrap();
    assert_eq!(f.mode, ForwardMode::Decode);
    for rid in [1, 2, 4] {
        s.finish(rid).unwrap();
    }
    let f = s.schedule().unwrap();
    assert_eq!(rids(&f), vec![3]);
}

#[test]
fn session_kv_is_evicted_after_unreferenced_kv() {
    let run = |close: bool| {
        let mut cfg = SchedulerConfig::new(100, 1000);
        cfg.enable_session_radix_cache = true;
        let mut s = Scheduler::new(cfg);
        // The session's turn finishes first, so plain LRU would evict it
        // first.
        let a = prompt(1, 40, 0);
        s.add_request(Request::new(1, a.clone(), 4, 0).with_session_id(Some("chat".into())));
        s.get_next_batch().unwrap();
        run_to_end(&mut s, 1, 4);
        s.add_request(Request::new(2, prompt(2, 40, 0), 4, 1));
        s.get_next_batch().unwrap();
        run_to_end(&mut s, 2, 4);
        if close {
            s.close_session("chat");
        }
        // This one needs about half the pool: one of the two goes.
        s.add_request(Request::new(3, prompt(3, 30, 0), 4, 2));
        s.get_next_batch().unwrap();
        run_to_end(&mut s, 3, 4);
        assert_no_leaks(&s);
        s.add_request(Request::new(4, a, 4, 3));
        s.get_next_batch().unwrap().cached_tokens
    };
    // A full match keeps one token to prefill.
    assert_eq!(run(false), 39);
    assert_eq!(run(true), 0);
}

#[test]
fn bounded_lpm_keeps_ranking_a_long_queue() {
    let run = |policy: SchedulePolicy| {
        let mut s = sched(policy, 10_000, 6_000);
        // 130 requests: even ones share a 5000-token prefix, odd ones are
        // large and unrelated. FCFS would evict the shared prefix between
        // its uses; the gate sees that.
        for i in 0..130u64 {
            let ids = if i % 2 == 0 {
                prompt(1, 5000, 10 + i as usize % 7)
            } else {
                prompt(100 + i as u32, 0, 6000)
            };
            s.add_request(Request::new(i, ids, 1, i));
        }
        let b1 = s.get_next_batch().unwrap();
        assert_eq!(b1.cached_tokens, 0);
        let first = b1.rids()[0];
        run_to_end(&mut s, first, 1);
        let b2 = s.get_next_batch().unwrap();
        (s.bounded_lpm_active(), b2.cached_tokens)
    };
    let (active, cached) = run(SchedulePolicy::Lpm);
    assert!(active);
    // Every shared-prefix member fits beside the cached prefix now.
    assert!(cached >= 5000, "{cached}");
    // FCFS (what LPM falls back to on a long queue without the bounded
    // batch) runs the unrelated request next.
    assert_eq!(run(SchedulePolicy::Fcfs), (false, 0));
}

#[test]
fn bounded_lpm_stays_off_without_shared_prefixes() {
    let mut s = sched(SchedulePolicy::Lpm, 100_000, 6_000);
    for i in 0..130u64 {
        s.add_request(Request::new(i, prompt(i as u32, 0, 20), 1, i));
    }
    s.get_next_batch().unwrap();
    assert!(!s.bounded_lpm_active());
}

#[test]
fn hicache_backs_up_evicted_kv_and_loads_it_back() {
    let run = |host: Option<usize>| {
        let mut cfg = SchedulerConfig::new(100, 1000);
        cfg.hicache = host.map(HiCacheConfig::new);
        let mut s = Scheduler::new(cfg);
        let a = prompt(1, 40, 0);
        s.add_request(Request::new(1, a.clone(), 4, 0));
        s.get_next_batch().unwrap();
        run_to_end(&mut s, 1, 4);
        assert!(s.take_kv_copies().is_empty());
        // Needs most of the pool: request 1's KV is evicted.
        s.add_request(Request::new(2, prompt(2, 0, 80), 4, 1));
        s.get_next_batch().unwrap();
        let backups = row_copies(s.take_kv_copies());
        run_to_end(&mut s, 2, 4);
        assert_no_leaks(&s);
        s.add_request(Request::new(3, a, 4, 2));
        let cached = s.get_next_batch().unwrap().cached_tokens;
        let loads = row_copies(s.take_kv_copies());
        (cached, backups, loads, s.hicache_stats())
    };
    let (cached, backups, loads, stats) = run(None);
    assert_eq!((cached, backups.len(), loads.len(), stats), (0, 0, 0, None));

    let (cached, backups, loads, stats) = run(Some(200));
    // A full match keeps one token to prefill.
    assert_eq!(cached, 39);
    let stats = stats.unwrap();
    assert!(stats.backed_up_tokens >= 39, "{stats:?}");
    assert_eq!(stats.loaded_back_tokens, 39);
    assert_eq!(stats.dropped_tokens, 0);
    assert!(backups.iter().all(|c| c.direction == CopyDirection::ToHost));
    // Request 3's load-back may first back up request 2's KV, but the
    // load itself reads the host slots request 1's KV went to.
    let to_dev: Vec<_> = loads
        .iter()
        .filter(|c| c.direction == CopyDirection::ToDevice)
        .flat_map(|c| c.pairs.iter().copied())
        .collect();
    assert_eq!(to_dev.len(), 39);
    let backed: HashMap<KvIndex, KvIndex> = backups
        .iter()
        .flat_map(|c| c.pairs.iter().map(|&(d, h)| (h, d)))
        .collect();
    for (h, _) in &to_dev {
        assert!(backed.contains_key(h), "host slot {h} was never written");
    }
}

fn row_copies(t: Vec<KvTransfer>) -> Vec<KvCopy> {
    t.iter()
        .map(|c| c.as_copy().expect("a row copy").clone())
        .collect()
}

#[test]
fn page_hashes_match_sglangs_chain() {
    // hashlib: sha256(prior_digest || u32 LE tokens of the page).
    assert_eq!(
        page_hashes(&(1..10).collect::<Vec<_>>(), 4, None),
        [
            "cf97adeedb59e05bfd73a2b4c2a8885708c4f4f70c84c64b27120e72ab733b72",
            "4ebfa8a1f3c341517621838c6e1b9aa350307e3f00b3cbd1a07ef740f54396d6",
        ]
    );
    assert_eq!(
        page_hashes(&[151643, 0, u32::MAX], 1, None),
        [
            "760b68531cab7e8a5007dde42c3f91a8a1954193e80d93908cff50c00938b72b",
            "507f8766e4003a1954b1b393edceb153ed91872c21af0e11fbb7ddf9ae36927d",
            "ba4085ff552248408f27ae5fc4c86b972f236c382fe154f67c4dd90cfdf2cf15",
        ]
    );
}

#[test]
fn hicache_storage_writes_pages_and_prefetches_them_into_a_fresh_scheduler() {
    let dir = std::env::temp_dir().join(format!("sglang-rs-l3-sched-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let cfg = || {
        let mut c = SchedulerConfig::new(100, 1000);
        c.page_size = 4;
        c.hicache = Some(HiCacheConfig {
            host_capacity: 200,
            storage: Some(StorageConfig {
                dir: dir.clone(),
                suffix: "_test".into(),
            }),
        });
        c
    };
    let a = prompt(1, 40, 0);
    // Stands in for the runner: makes the files the writes name.
    let apply = |t: Vec<KvTransfer>| {
        let mut loads = 0;
        for c in t {
            match c {
                KvTransfer::Store { file, slots } => {
                    assert_eq!(slots.len(), 4);
                    std::fs::create_dir_all(file.parent().unwrap()).unwrap();
                    std::fs::write(file, b"page").unwrap();
                }
                KvTransfer::Load { file, slots } => {
                    assert_eq!(slots.len(), 4);
                    assert!(file.exists());
                    loads += 4;
                }
                KvTransfer::Copy(_) => {}
            }
        }
        loads
    };
    let mut s = Scheduler::new(cfg());
    s.add_request(Request::new(1, a.clone(), 4, 0));
    s.get_next_batch().unwrap();
    run_to_end(&mut s, 1, 4);
    apply(s.take_kv_copies());
    let stored = s.hicache_stats().unwrap().stored_pages;
    // 40 prompt + 3 committed output tokens: 10 full pages.
    assert_eq!(stored, 10);
    let files = std::fs::read_dir(&dir).unwrap().count();
    assert_eq!(files, 10);
    // The same prompt again writes nothing new.
    s.add_request(Request::new(2, a.clone(), 4, 1));
    s.get_next_batch().unwrap();
    run_to_end(&mut s, 2, 4);
    apply(s.take_kv_copies());
    assert_eq!(s.hicache_stats().unwrap().stored_pages, 10);
    assert_no_leaks(&s);

    let mut b = Scheduler::new(cfg());
    b.add_request(Request::new(3, a, 4, 0));
    let cached = b.get_next_batch().unwrap().cached_tokens;
    let loaded = apply(b.take_kv_copies());
    // The match key leaves out the last prompt token, so 9 of the 10
    // pages are read, and they are all cached.
    assert_eq!(loaded, 36);
    assert_eq!(cached, 36);
    assert_eq!(b.hicache_stats().unwrap().prefetched_tokens, 36);
    run_to_end(&mut b, 3, 4);
    assert_no_leaks(&b);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn hicache_skips_backups_when_the_host_is_full() {
    let mut cfg = SchedulerConfig::new(100, 1000);
    cfg.hicache = Some(HiCacheConfig::new(10));
    let mut s = Scheduler::new(cfg);
    s.add_request(Request::new(1, prompt(1, 40, 0), 4, 0));
    s.get_next_batch().unwrap();
    run_to_end(&mut s, 1, 4);
    s.add_request(Request::new(2, prompt(2, 0, 80), 4, 1));
    s.get_next_batch().unwrap();
    let stats = s.hicache_stats().unwrap();
    assert_eq!(stats.backed_up_tokens, 0);
    assert!(stats.dropped_tokens > 0);
    assert!(s.take_kv_copies().is_empty());
}
