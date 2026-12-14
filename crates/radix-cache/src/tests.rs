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
    assert_eq!(c.hit_count(n), 2);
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
