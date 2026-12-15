use super::*;

fn idx(range: std::ops::Range<usize>) -> Vec<KvIndex> {
    range.collect()
}

#[test]
fn empty_cache_matches_nothing() {
    let mut c = RadixCache::new(1);
    let m = c.match_prefix(&[1, 2, 3]);
    assert_eq!(m.prefix_len(), 0);
    assert_eq!(m.last_node, NodeId::ROOT);
    assert_eq!(c.match_prefix(&[]).last_node, NodeId::ROOT);
    c.check_invariants();
}

#[test]
fn insert_then_match_full_and_partial() {
    let mut c = RadixCache::new(1);
    let r = c.insert(&[1, 2, 3, 4], &idx(10..14));
    assert_eq!(r.prefix_len, 0);
    assert_eq!(c.total_size(), 4);
    assert_eq!(c.evictable_size(), 4);

    let m = c.match_prefix(&[1, 2, 3, 4, 5]);
    assert_eq!(m.indices, vec![10, 11, 12, 13]);

    // A match ending inside a node splits it.
    let m = c.match_prefix(&[1, 2, 9]);
    assert_eq!(m.indices, vec![10, 11]);
    assert_eq!(c.node_count(), 3);
    assert_eq!(c.path_indices(m.last_node), vec![10, 11]);
    c.check_invariants();
}

#[test]
fn insert_reports_already_cached_prefix() {
    let mut c = RadixCache::new(1);
    c.insert(&[1, 2, 3], &idx(0..3));
    let r = c.insert(&[1, 2, 3, 4, 5], &idx(100..105));
    // The first three slots (100..103) are duplicates for the caller to free.
    assert_eq!(r.prefix_len, 3);
    assert_eq!(
        c.match_prefix(&[1, 2, 3, 4, 5]).indices,
        vec![0, 1, 2, 103, 104]
    );
    assert_eq!(c.total_size(), 5);
    c.check_invariants();
}

#[test]
fn branching_keys_share_the_prefix() {
    let mut c = RadixCache::new(1);
    c.insert(&[1, 2, 3, 4], &idx(0..4));
    let r = c.insert(&[1, 2, 7, 8], &idx(10..14));
    assert_eq!(r.prefix_len, 2);
    assert_eq!(c.total_size(), 6);
    assert_eq!(c.match_prefix(&[1, 2, 7, 8]).indices, vec![0, 1, 12, 13]);
    assert_eq!(c.match_prefix(&[1, 2, 3, 4]).indices, vec![0, 1, 2, 3]);
    c.check_invariants();
}

#[test]
fn eviction_is_lru_over_leaves() {
    let mut c = RadixCache::new(1);
    c.insert(&[1, 1], &idx(0..2)); // oldest
    c.insert(&[2, 2], &idx(2..4));
    c.insert(&[3, 3], &idx(4..6));
    c.match_prefix(&[1, 1]); // touch: now [2,2] is the oldest

    let freed = c.evict(2);
    assert_eq!(freed, vec![2, 3]);
    assert_eq!(c.match_prefix(&[2, 2]).prefix_len(), 0);
    assert_eq!(c.match_prefix(&[1, 1]).prefix_len(), 2);
    assert_eq!(c.total_size(), 4);
    c.check_invariants();
}

#[test]
fn eviction_cascades_to_parent_once_it_becomes_a_leaf() {
    let mut c = RadixCache::new(1);
    c.insert(&[1, 2, 3], &idx(0..3));
    c.insert(&[1, 2, 4], &idx(10..13)); // tree: [1,2] -> {[3], [4]}
    let freed = c.evict(100);
    let mut freed_sorted = freed.clone();
    freed_sorted.sort();
    assert_eq!(freed_sorted, vec![0, 1, 2, 12]);
    assert_eq!(c.total_size(), 0);
    assert_eq!(c.node_count(), 1);
    c.check_invariants();
}

#[test]
fn locked_nodes_survive_eviction() {
    let mut c = RadixCache::new(1);
    let a = c.insert(&[1, 2, 3], &idx(0..3)).last_node;
    c.insert(&[9, 9], &idx(5..7));
    assert_eq!(c.inc_lock_ref(a), -3);
    assert_eq!(c.protected_size(), 3);
    assert_eq!(c.evictable_size(), 2);

    let freed = c.evict(100);
    assert_eq!(freed, vec![5, 6]);
    assert_eq!(c.match_prefix(&[1, 2, 3]).prefix_len(), 3);

    assert_eq!(c.dec_lock_ref(a), 3);
    assert_eq!(c.protected_size(), 0);
    assert_eq!(c.evict(100), vec![0, 1, 2]);
    c.check_invariants();
}

#[test]
fn lock_covers_the_whole_path_and_survives_splits() {
    let mut c = RadixCache::new(1);
    let leaf = c.insert(&[1, 2, 3, 4], &idx(0..4)).last_node;
    c.inc_lock_ref(leaf);
    // Splitting a locked node copies the lock to the new parent.
    c.insert(&[1, 2, 8], &idx(20..23));
    c.check_invariants();
    assert_eq!(c.protected_size(), 4);
    assert_eq!(c.evictable_size(), 1);
    c.dec_lock_ref(leaf);
    assert_eq!(c.protected_size(), 0);
    assert_eq!(c.evictable_size(), 5);
    c.check_invariants();
}

#[test]
fn nested_locks_need_matching_unlocks() {
    let mut c = RadixCache::new(1);
    let n = c.insert(&[1, 2], &idx(0..2)).last_node;
    assert_eq!(c.inc_lock_ref(n), -2);
    assert_eq!(c.inc_lock_ref(n), 0);
    assert_eq!(c.dec_lock_ref(n), 0);
    assert!(c.evict(10).is_empty());
    assert_eq!(c.dec_lock_ref(n), 2);
    assert_eq!(c.evict(10).len(), 2);
}

#[test]
fn page_size_truncates_and_matches_whole_pages() {
    let mut c = RadixCache::new(2);
    // Trailing partial page (token 5) is dropped.
    let r = c.insert(&[1, 2, 3, 4, 5], &idx(0..5));
    assert_eq!(r.prefix_len, 0);
    assert_eq!(c.total_size(), 4);
    // [1,2,3,9]: the second page differs, so only the first page matches.
    assert_eq!(c.match_prefix(&[1, 2, 3, 9]).indices, vec![0, 1]);
    // [1,9,...]: the first page differs, no match.
    assert_eq!(c.match_prefix(&[1, 9, 3, 4]).prefix_len(), 0);
    c.check_invariants();
}

#[test]
fn hit_count_counts_reuse() {
    let mut c = RadixCache::new(1);
    let n = c.insert(&[1, 2], &idx(0..2)).last_node;
    c.insert(&[1, 2], &idx(5..7));
    c.insert(&[1, 2], &idx(8..10));
    // The insert that created the node counts as its first hit, as in SGLang.
    assert_eq!(c.hit_count(n), 3);
}

#[test]
fn evicted_ids_are_reused() {
    let mut c = RadixCache::new(1);
    let a = c.insert(&[1], &idx(0..1)).last_node;
    c.evict(1);
    assert!(!c.contains(a));
    let b = c.insert(&[2], &idx(1..2)).last_node;
    assert_eq!(a, b);
    assert_eq!(c.node_count(), 2);
}

/// Small deterministic PRNG so the property test needs no dependencies.
struct XorShift(u64);
impl XorShift {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// Compares the tree against a naive model: a map from every cached
/// page-aligned prefix to the KV indices of its last page. The longest-prefix
/// match is computed by brute force over that map.
#[test]
fn random_ops_agree_with_naive_model() {
    for page_size in [1usize, 2, 4] {
        let mut rng = XorShift(0x9E37_79B9_7F4A_7C15 ^ page_size as u64);
        let mut c = RadixCache::new(page_size);
        let mut model: HashMap<Vec<Token>, Vec<KvIndex>> = HashMap::new();
        let mut next_kv = 0usize;
        let cached_pages = |model: &HashMap<Vec<Token>, Vec<KvIndex>>, key: &[Token]| {
            let mut out = Vec::new();
            for end in (page_size..=key.len()).step_by(page_size) {
                match model.get(&key[..end]) {
                    Some(v) => out.extend_from_slice(v),
                    None => break,
                }
            }
            out
        };

        for _ in 0..2000 {
            let len = rng.below(12) as usize;
            let key: Vec<Token> = (0..len).map(|_| rng.below(3) as Token).collect();
            let aligned = key.len() / page_size * page_size;
            if rng.below(3) < 2 {
                let value: Vec<KvIndex> = (next_kv..next_kv + key.len()).collect();
                next_kv += key.len();
                let expected_prefix = cached_pages(&model, &key).len();
                let r = c.insert(&key, &value);
                assert_eq!(r.prefix_len, expected_prefix);
                for end in ((expected_prefix + page_size)..=aligned).step_by(page_size) {
                    model.insert(key[..end].to_vec(), value[end - page_size..end].to_vec());
                }
            } else {
                assert_eq!(c.match_prefix(&key).indices, cached_pages(&model, &key));
            }
            c.check_invariants();
            assert_eq!(c.total_size(), model.len() * page_size);
        }

        // Evicting everything returns every stored index exactly once.
        let mut freed = c.evict(usize::MAX);
        freed.sort();
        let mut all: Vec<KvIndex> = model.values().flatten().copied().collect();
        all.sort();
        assert_eq!(freed, all);
        assert_eq!(c.total_size(), 0);
    }
}

/// Inserts three one-token leaves 1, 2, 3 (in that order), then touches
/// them as `touch` says, and returns the order `evict` removes them in.
fn eviction_order(policy: EvictionPolicy, touch: &[u32], priorities: [i64; 3]) -> Vec<u32> {
    let mut c = RadixCache::new(1).with_policy(policy);
    for (t, p) in [1u32, 2, 3].into_iter().zip(priorities) {
        c.insert_in(None, &[t], &[t as usize], p);
    }
    for &t in touch {
        c.insert(&[t], &[t as usize + 10]);
    }
    let mut order = Vec::new();
    for _ in 0..3 {
        let freed = c.evict(1);
        assert_eq!(freed.len(), 1);
        order.push(freed[0] as u32);
        c.check_invariants();
    }
    order
}

#[test]
fn eviction_policies_pick_in_sglang_order() {
    // Touch 1 twice and 2 once after creating 1, 2, 3.
    let touch = [1, 2, 1];
    let p = [0, 0, 0];
    assert_eq!(eviction_order(EvictionPolicy::Lru, &touch, p), [3, 2, 1]);
    assert_eq!(eviction_order(EvictionPolicy::Mru, &touch, p), [1, 2, 3]);
    assert_eq!(eviction_order(EvictionPolicy::Fifo, &touch, p), [1, 2, 3]);
    assert_eq!(eviction_order(EvictionPolicy::Filo, &touch, p), [3, 2, 1]);
    // Hits: 1 has 3, 2 has 2, 3 has 1.
    assert_eq!(
        eviction_order(EvictionPolicy::Lfu, &[2, 1, 1], p),
        [3, 2, 1]
    );
    // LFU breaks ties by recency: 2 and 3 both have one hit, 2 is older.
    assert_eq!(eviction_order(EvictionPolicy::Lfu, &[1], p), [2, 3, 1]);
    // SLRU: 3 (one hit) is probationary; 1 and 2 (two hits) are protected
    // and go in LRU order.
    let slru = EvictionPolicy::Slru {
        protected_threshold: 2,
    };
    assert_eq!(eviction_order(slru, &[2, 1], p), [3, 2, 1]);
    assert_eq!(eviction_order(slru, &[1, 2], p), [3, 1, 2]);
    // Priority: lowest first, LRU within one priority.
    assert_eq!(
        eviction_order(EvictionPolicy::Priority, &[], [5, 1, 1]),
        [2, 3, 1]
    );
}

#[test]
fn priority_propagates_up_the_path_and_through_splits() {
    let mut c = RadixCache::new(1).with_policy(EvictionPolicy::Priority);
    c.insert_in(None, &[1, 2, 3], &idx(0..3), 7);
    c.insert_in(None, &[1, 2, 9], &idx(10..13), 1);
    c.insert_in(None, &[5], &idx(20..21), 3);
    c.check_invariants();
    // [9] has priority 1 and goes first, then [5] (3), then [3] (7); the
    // shared [1, 2] keeps 7 from the first insert.
    assert_eq!(c.evict(1), vec![12]);
    assert_eq!(c.evict(1), vec![20]);
    assert_eq!(c.evict(1), vec![2]);
    assert_eq!(c.evict(2), vec![0, 1]);
}

#[test]
fn namespaces_do_not_share() {
    let mut c = RadixCache::new(1);
    c.insert(&[1, 2, 3], &idx(0..3));
    c.insert_in(Some("lora-a"), &[1, 2, 3], &idx(10..13), 0);
    assert_eq!(c.match_prefix(&[1, 2, 3]).indices, idx(0..3));
    assert_eq!(
        c.match_prefix_in(Some("lora-a"), &[1, 2, 3]).indices,
        idx(10..13)
    );
    assert_eq!(c.match_prefix_in(Some("salt"), &[1, 2, 3]).prefix_len(), 0);
    c.check_invariants();

    // Locks stop at the namespace root, and eviction covers every namespace.
    let m = c.match_prefix_in(Some("lora-a"), &[1, 2]);
    c.inc_lock_ref(m.last_node);
    assert_eq!(c.evictable_size(), 4);
    assert_eq!(c.protected_size(), 2);
    c.check_invariants();
    let mut freed = c.evict(10);
    freed.sort();
    assert_eq!(freed, vec![0, 1, 2, 12]);
    c.dec_lock_ref(m.last_node);
    assert_eq!(c.evict(10), vec![10, 11]);
    c.check_invariants();
}

#[test]
fn session_references_are_evicted_last() {
    let mut c = RadixCache::new(1);
    c.insert(&[1, 2, 3], &[10, 11, 12]);
    let s = c.insert(&[1, 2, 4], &[10, 11, 13]).last_node;
    c.insert(&[7, 8], &[20, 21]);
    c.set_session_leaf("a", s);
    assert_eq!(c.session_leaves("a"), vec![s]);
    // LRU would take the [1,2,4] leaf before [7,8]; the reference keeps it.
    let freed = c.evict(1);
    assert_eq!(freed, vec![12]);
    let freed = c.evict(2);
    assert_eq!(freed, vec![20, 21]);
    c.check_invariants();
    // Under more pressure the referenced path goes too, ending the reference.
    let freed = c.evict(3);
    assert_eq!(freed.len(), 3);
    assert!(c.session_leaves("a").is_empty());
    c.release_session("a");
    c.check_invariants();

    // Release returns the path to plain LRU order.
    let mut c = RadixCache::new(1);
    let s = c.insert(&[1, 2], &[10, 11]).last_node;
    c.insert(&[5], &[50]);
    c.set_session_leaf("b", s);
    c.release_session("b");
    assert_eq!(c.session_refs(s), 0);
    assert_eq!(c.evict(1), vec![10, 11]);
}

#[test]
fn session_leaves_follow_turns_and_count_sessions() {
    let mut c = RadixCache::new(1);
    let t1 = c.insert(&[1, 2], &[10, 11]).last_node;
    c.set_session_leaf("a", t1);
    // The next turn extends the first: its leaf replaces the earlier one.
    let t2 = c.insert(&[1, 2, 3], &[10, 11, 12]).last_node;
    c.set_session_leaf("a", t2);
    assert_eq!(c.session_leaves("a"), vec![t2]);
    assert_eq!(c.session_refs(t1), 1);
    // A branch adds a second leaf; the shared prefix still counts once.
    let b = c.insert(&[1, 2, 9], &[10, 11, 19]).last_node;
    c.set_session_leaf("a", b);
    assert_eq!(c.session_leaves("a").len(), 2);
    assert_eq!(c.session_refs(t1), 1);
    // A second session on one branch: that leaf is kept longest.
    c.set_session_leaf("b", b);
    assert_eq!(c.session_refs(b), 2);
    assert_eq!(c.session_refs(t1), 2);
    let other = c.insert(&[5], &[50]).last_node;
    c.inc_lock_ref(other);
    c.dec_lock_ref(other);
    assert_eq!(c.evict(1), vec![50]);
    assert_eq!(c.evict(1), vec![12]);
    // Evicting a leaf falls back to its parent for that session.
    assert_eq!(c.session_leaves("a"), vec![b]);
    c.release_session("a");
    assert_eq!(c.session_refs(b), 1);
    c.release_session("b");
    assert_eq!(c.session_refs(t1), 0);
    c.check_invariants();
}

#[test]
fn split_keeps_session_coverage() {
    let mut c = RadixCache::new(1);
    let leaf = c.insert(&[1, 2, 3, 4], &[10, 11, 12, 13]).last_node;
    c.set_session_leaf("a", leaf);
    // This insert splits the referenced node at [1,2].
    c.insert(&[1, 2, 7], &[10, 11, 17]);
    c.release_session("a");
    let m = c.match_prefix(&[1, 2]);
    assert_eq!(c.session_refs(m.last_node), 0);
    c.check_invariants();
}

#[test]
fn evict_paths_reports_each_removed_leaf_with_its_full_path() {
    let mut c = RadixCache::new(1);
    c.insert(&[1, 2, 3, 4], &idx(0..4));
    c.insert(&[1, 2, 7, 8, 9], &idx(10..15));
    c.insert_in(Some("lora"), &[5, 6], &idx(20..22), 0);
    // LRU: the first leaf goes first.
    let (freed, paths) = c.evict_paths(2);
    assert_eq!(freed, vec![2, 3]);
    assert_eq!(
        paths,
        vec![EvictedPath {
            ns: None,
            key: vec![1, 2, 3, 4],
            values: vec![0, 1, 2, 3],
            leaf_len: 2,
        }]
    );
    // Evicting everything takes the parent once its last child is gone,
    // and reports the namespace.
    let (freed, paths) = c.evict_paths(100);
    assert_eq!(freed.len(), 2 + 3 + 2);
    assert!(paths.contains(&EvictedPath {
        ns: Some("lora".into()),
        key: vec![5, 6],
        values: vec![20, 21],
        leaf_len: 2,
    }));
    assert!(paths.contains(&EvictedPath {
        ns: None,
        key: vec![1, 2, 7, 8, 9],
        values: vec![0, 1, 12, 13, 14],
        leaf_len: 3,
    }));
    assert_eq!(c.total_size(), 0);
    c.check_invariants();
}

#[test]
fn path_key_walks_back_to_the_root() {
    let mut c = RadixCache::new(1);
    c.insert_in(Some("a"), &[1, 2, 3], &idx(0..3), 0);
    c.insert_in(Some("a"), &[1, 2, 9], &idx(5..8), 0);
    let m = c.match_prefix_in(Some("a"), &[1, 2, 9]);
    assert_eq!(c.path_key(m.last_node), (Some("a".into()), vec![1, 2, 9]));
    let m = c.match_prefix(&[1, 2]);
    assert_eq!(c.path_key(m.last_node), (None, vec![]));
}
