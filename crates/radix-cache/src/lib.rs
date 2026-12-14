//! A RadixAttention-style prefix cache, ported from SGLang's
//! `python/sglang/srt/mem_cache/radix_cache.py`.
//!
//! The tree maps token-id sequences to KV-cache slot indices. Requests that
//! share a prompt prefix share the KV slots of that prefix. Nodes hold a
//! segment of tokens (a compressed radix edge) plus the matching slot indices.
//!
//! Differences from the Python original, on purpose:
//!
//! * Nodes live in an arena (`Vec<Option<Node>>`) and are addressed by
//!   [`NodeId`] instead of `Rc`/pointer links, which keeps ownership simple.
//! * Time is a logical clock that ticks on every access, so LRU eviction is
//!   deterministic and testable.
//! * Eviction returns the freed KV indices instead of calling an allocator.
//!   The caller owns the KV pool.
//! * Insert returns how much of the key was already cached. The caller frees
//!   its own duplicate slots for that prefix, exactly like SGLang does after
//!   `insert`.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

/// A token id.
pub type Token = u32;
/// An index into the KV-cache pool.
pub type KvIndex = usize;

/// Handle to a node in the tree. Stable until the node is evicted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeId(usize);

impl NodeId {
    /// The root node. It holds no tokens and is never evicted.
    pub const ROOT: NodeId = NodeId(0);
}

#[derive(Debug)]
struct Node {
    parent: Option<NodeId>,
    /// Children keyed by the first page of their key.
    children: HashMap<Vec<Token>, NodeId>,
    key: Vec<Token>,
    value: Vec<KvIndex>,
    lock_ref: u32,
    last_access: u64,
    hit_count: u64,
}

impl Node {
    fn new(parent: Option<NodeId>, key: Vec<Token>, value: Vec<KvIndex>, now: u64) -> Self {
        Node {
            parent,
            children: HashMap::new(),
            key,
            value,
            lock_ref: 0,
            last_access: now,
            hit_count: 0,
        }
    }
}

/// Result of [`RadixCache::match_prefix`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatchResult {
    /// KV indices of the longest cached prefix, in token order.
    pub indices: Vec<KvIndex>,
    /// The node where the matched prefix ends. Lock it to keep the prefix alive.
    pub last_node: NodeId,
}

impl MatchResult {
    /// Number of matched tokens.
    pub fn prefix_len(&self) -> usize {
        self.indices.len()
    }
}

/// Result of [`RadixCache::insert`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InsertResult {
    /// How many leading tokens of the key were already in the tree. The
    /// caller's KV slots for those tokens are duplicates and can be freed.
    pub prefix_len: usize,
    /// The node where the inserted key ends.
    pub last_node: NodeId,
}

/// A radix tree of token sequences with LRU eviction and reference-count
/// locking.
#[derive(Debug)]
pub struct RadixCache {
    nodes: Vec<Option<Node>>,
    free_ids: Vec<usize>,
    page_size: usize,
    clock: u64,
    evictable_size: usize,
    protected_size: usize,
}

impl Default for RadixCache {
    fn default() -> Self {
        Self::new(1)
    }
}

impl RadixCache {
    /// Creates an empty cache. Keys are matched and stored in whole pages of
    /// `page_size` tokens; a trailing partial page is ignored.
    pub fn new(page_size: usize) -> Self {
        assert!(page_size >= 1, "page_size must be at least 1");
        let root = Node::new(None, Vec::new(), Vec::new(), 0);
        RadixCache {
            nodes: vec![Some(root)],
            free_ids: Vec::new(),
            page_size,
            clock: 0,
            evictable_size: 0,
            protected_size: 0,
        }
    }

    /// Drops every cached entry.
    pub fn reset(&mut self) {
        *self = Self::new(self.page_size);
    }

    pub fn page_size(&self) -> usize {
        self.page_size
    }

    /// Tokens that can be evicted right now (not locked by any request).
    pub fn evictable_size(&self) -> usize {
        self.evictable_size
    }

    /// Tokens held by locked nodes.
    pub fn protected_size(&self) -> usize {
        self.protected_size
    }

    /// Total tokens stored in the tree.
    pub fn total_size(&self) -> usize {
        self.nodes.iter().flatten().map(|n| n.key.len()).sum()
    }

    /// Number of live nodes, root included.
    pub fn node_count(&self) -> usize {
        self.nodes.iter().flatten().count()
    }

    /// Current lock count of `node`.
    pub fn lock_ref(&self, node: NodeId) -> u32 {
        self.node(node).lock_ref
    }

    /// How many times `node` was hit by an insert that reused it.
    pub fn hit_count(&self, node: NodeId) -> u64 {
        self.node(node).hit_count
    }

    /// Whether `node` is still in the tree.
    pub fn contains(&self, node: NodeId) -> bool {
        self.nodes.get(node.0).is_some_and(|n| n.is_some())
    }

    /// Finds the longest cached prefix of `key`.
    ///
    /// Like SGLang, this may split a node when the match ends inside its
    /// segment, so the returned `last_node` covers exactly the match.
    pub fn match_prefix(&mut self, key: &[Token]) -> MatchResult {
        let key = self.page_aligned(key);
        let now = self.tick();
        self.node_mut(NodeId::ROOT).last_access = now;
        let mut indices = Vec::new();
        let mut node = NodeId::ROOT;
        let mut rest = key;
        while !rest.is_empty() {
            let Some(child) = self.child(node, rest) else {
                break;
            };
            self.node_mut(child).last_access = now;
            let matched = self.match_len(&self.node(child).key, rest);
            if matched < self.node(child).key.len() {
                let new_node = self.split(child, matched);
                indices.extend_from_slice(&self.node(new_node).value);
                node = new_node;
                break;
            }
            indices.extend_from_slice(&self.node(child).value);
            node = child;
            rest = &rest[matched..];
        }
        MatchResult {
            indices,
            last_node: node,
        }
    }

    /// Inserts `key` with its KV slot indices `value` (one per token).
    ///
    /// Returns how many leading tokens were already cached. Their indices in
    /// `value` were not stored, so the caller should free them.
    pub fn insert(&mut self, key: &[Token], value: &[KvIndex]) -> InsertResult {
        assert_eq!(key.len(), value.len(), "key and value lengths differ");
        let key = self.page_aligned(key);
        let mut value = &value[..key.len()];
        let now = self.tick();
        self.node_mut(NodeId::ROOT).last_access = now;

        let mut node = NodeId::ROOT;
        let mut rest = key;
        let mut prefix_len = 0;
        while !rest.is_empty() {
            let Some(child) = self.child(node, rest) else {
                break;
            };
            self.node_mut(child).last_access = now;
            let matched = self.match_len(&self.node(child).key, rest);
            prefix_len += matched;
            rest = &rest[matched..];
            value = &value[matched..];
            node = if matched < self.node(child).key.len() {
                self.split(child, matched)
            } else {
                child
            };
            self.node_mut(node).hit_count += 1;
        }

        if !rest.is_empty() {
            let id = self.alloc(Node::new(Some(node), rest.to_vec(), value.to_vec(), now));
            let first = self.first_page(rest).to_vec();
            self.node_mut(node).children.insert(first, id);
            self.evictable_size += rest.len();
            node = id;
        }
        InsertResult {
            prefix_len,
            last_node: node,
        }
    }

    /// Locks the path from `node` up to the root so it cannot be evicted.
    /// Returns the change in evictable size (zero or negative).
    pub fn inc_lock_ref(&mut self, node: NodeId) -> isize {
        let mut delta = 0isize;
        let mut cur = node;
        while cur != NodeId::ROOT {
            let len = self.node(cur).key.len();
            let n = self.node_mut(cur);
            let was_unlocked = n.lock_ref == 0;
            n.lock_ref += 1;
            let parent = n.parent.expect("non-root node has a parent");
            if was_unlocked {
                delta -= len as isize;
                self.evictable_size -= len;
                self.protected_size += len;
            }
            cur = parent;
        }
        delta
    }

    /// Releases a lock taken with [`inc_lock_ref`](Self::inc_lock_ref).
    /// Returns the change in evictable size (zero or positive).
    pub fn dec_lock_ref(&mut self, node: NodeId) -> isize {
        let mut delta = 0isize;
        let mut cur = node;
        while cur != NodeId::ROOT {
            let len = self.node(cur).key.len();
            let n = self.node_mut(cur);
            assert!(n.lock_ref > 0, "dec_lock_ref on an unlocked node");
            n.lock_ref -= 1;
            let unlocked = n.lock_ref == 0;
            let parent = n.parent.expect("non-root node has a parent");
            if unlocked {
                delta += len as isize;
                self.evictable_size += len;
                self.protected_size -= len;
            }
            cur = parent;
        }
        delta
    }

    /// Evicts least-recently-used unlocked leaves until at least `num_tokens`
    /// tokens are freed or nothing more can be evicted. Returns the freed KV
    /// indices; the caller returns them to its pool.
    pub fn evict(&mut self, num_tokens: usize) -> Vec<KvIndex> {
        let mut heap: BinaryHeap<Reverse<(u64, NodeId)>> = self
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, n)| n.as_ref().map(|n| (NodeId(i), n)))
            .filter(|(id, n)| self.is_evictable_leaf(*id, n))
            .map(|(id, n)| Reverse((n.last_access, id)))
            .collect();

        let mut freed = Vec::new();
        while freed.len() < num_tokens {
            let Some(Reverse((_, id))) = heap.pop() else {
                break;
            };
            let node = self.nodes[id.0].take().expect("heap holds live nodes");
            self.free_ids.push(id.0);
            self.evictable_size -= node.key.len();
            let parent = node.parent.expect("leaf has a parent");
            let first = self.first_page(&node.key).to_vec();
            let removed = self.node_mut(parent).children.remove(&first);
            debug_assert_eq!(removed, Some(id));
            freed.extend(node.value);

            let p = self.node(parent);
            if self.is_evictable_leaf(parent, p) {
                heap.push(Reverse((p.last_access, parent)));
            }
        }
        freed
    }

    /// KV indices along the path from the root to `node`, in token order.
    pub fn path_indices(&self, node: NodeId) -> Vec<KvIndex> {
        let mut segments = Vec::new();
        let mut cur = node;
        while cur != NodeId::ROOT {
            let n = self.node(cur);
            segments.push(&n.value[..]);
            cur = n.parent.expect("non-root node has a parent");
        }
        segments
            .iter()
            .rev()
            .flat_map(|s| s.iter().copied())
            .collect()
    }

    /// Checks the tree's internal invariants. Meant for tests.
    pub fn check_invariants(&self) {
        let mut evictable = 0;
        let mut protected = 0;
        for (i, n) in self.nodes.iter().enumerate() {
            let Some(n) = n else { continue };
            assert_eq!(n.key.len(), n.value.len(), "node {i}: key/value length");
            if i == 0 {
                assert!(n.key.is_empty() && n.parent.is_none(), "root shape");
            } else {
                assert!(!n.key.is_empty(), "node {i}: empty key");
                assert_eq!(
                    n.key.len() % self.page_size,
                    0,
                    "node {i}: not page aligned"
                );
                let p = self.node(n.parent.expect("parent"));
                assert_eq!(p.children.get(self.first_page(&n.key)), Some(&NodeId(i)));
                assert!(p.lock_ref >= n.lock_ref || n.parent == Some(NodeId::ROOT));
                if n.lock_ref == 0 {
                    evictable += n.key.len();
                } else {
                    protected += n.key.len();
                }
            }
            for (k, c) in &n.children {
                assert_eq!(self.node(*c).parent, Some(NodeId(i)), "child parent link");
                assert_eq!(k.as_slice(), self.first_page(&self.node(*c).key));
            }
        }
        assert_eq!(evictable, self.evictable_size, "evictable_size");
        assert_eq!(protected, self.protected_size, "protected_size");
    }

    // ---- internals -------------------------------------------------------

    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    fn node(&self, id: NodeId) -> &Node {
        self.nodes[id.0].as_ref().expect("stale NodeId")
    }

    fn node_mut(&mut self, id: NodeId) -> &mut Node {
        self.nodes[id.0].as_mut().expect("stale NodeId")
    }

    fn alloc(&mut self, node: Node) -> NodeId {
        match self.free_ids.pop() {
            Some(i) => {
                self.nodes[i] = Some(node);
                NodeId(i)
            }
            None => {
                self.nodes.push(Some(node));
                NodeId(self.nodes.len() - 1)
            }
        }
    }

    fn page_aligned<'a>(&self, key: &'a [Token]) -> &'a [Token] {
        &key[..key.len() / self.page_size * self.page_size]
    }

    fn first_page<'a>(&self, key: &'a [Token]) -> &'a [Token] {
        &key[..self.page_size.min(key.len())]
    }

    fn child(&self, node: NodeId, key: &[Token]) -> Option<NodeId> {
        self.node(node).children.get(self.first_page(key)).copied()
    }

    /// Length of the common prefix, rounded down to whole pages.
    fn match_len(&self, a: &[Token], b: &[Token]) -> usize {
        let common = a.iter().zip(b).take_while(|(x, y)| x == y).count();
        common / self.page_size * self.page_size
    }

    fn is_evictable_leaf(&self, id: NodeId, n: &Node) -> bool {
        id != NodeId::ROOT && n.children.is_empty() && n.lock_ref == 0
    }

    /// Splits `child` at `at`: a new node takes the first `at` tokens and
    /// becomes `child`'s parent. Returns the new node.
    fn split(&mut self, child: NodeId, at: usize) -> NodeId {
        debug_assert!(at > 0 && at < self.node(child).key.len());
        let (parent, prefix_key, prefix_val, lock_ref, hit_count, last_access) = {
            let c = self.node_mut(child);
            let suffix_key = c.key.split_off(at);
            let suffix_val = c.value.split_off(at);
            let prefix_key = std::mem::replace(&mut c.key, suffix_key);
            let prefix_val = std::mem::replace(&mut c.value, suffix_val);
            (
                c.parent.expect("split never touches root"),
                prefix_key,
                prefix_val,
                c.lock_ref,
                c.hit_count,
                c.last_access,
            )
        };
        let first = self.first_page(&prefix_key).to_vec();
        let mut new_node = Node::new(Some(parent), prefix_key, prefix_val, last_access);
        new_node.lock_ref = lock_ref;
        new_node.hit_count = hit_count;
        let child_first = self.first_page(&self.node(child).key).to_vec();
        new_node.children.insert(child_first, child);
        let new_id = self.alloc(new_node);
        self.node_mut(child).parent = Some(new_id);
        self.node_mut(parent).children.insert(first, new_id);
        new_id
    }
}

#[cfg(test)]
mod tests;
