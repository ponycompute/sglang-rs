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
    /// Logical time of creation (FIFO / FILO eviction).
    created: u64,
    /// Highest request priority that inserted through this node.
    priority: i64,
    /// Sessions that reference this node (SGLang's
    /// `--enable-session-radix-cache`): leaves with fewer are evicted
    /// first.
    session_refs: u32,
}

/// Eviction order: fewer session references first, then the policy.
type EvictKey = (u32, (i64, i64));

/// Which unlocked leaf [`RadixCache::evict`] removes first (SGLang's
/// `--radix-eviction-policy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EvictionPolicy {
    /// Least recently used.
    #[default]
    Lru,
    /// Fewest hits, then least recently used.
    Lfu,
    /// Oldest first.
    Fifo,
    /// Most recently used.
    Mru,
    /// Newest first.
    Filo,
    /// Lowest request priority, then least recently used.
    Priority,
    /// Segmented LRU: leaves hit fewer than `protected_threshold` times
    /// (probationary) go before protected ones, each in LRU order.
    Slru { protected_threshold: u64 },
}

impl EvictionPolicy {
    /// Policy names as `--radix-eviction-policy` takes them.
    pub const NAMES: &'static [&'static str] =
        &["lru", "lfu", "fifo", "mru", "filo", "priority", "slru"];

    /// Parses a policy name (case-insensitive). SLRU uses SGLang's default
    /// threshold of 2.
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name.to_ascii_lowercase().as_str() {
            "lru" => Self::Lru,
            "lfu" => Self::Lfu,
            "fifo" => Self::Fifo,
            "mru" => Self::Mru,
            "filo" => Self::Filo,
            "priority" => Self::Priority,
            "slru" => Self::Slru {
                protected_threshold: 2,
            },
            _ => return None,
        })
    }

    /// The eviction order key: smaller goes first.
    fn key(self, n: &Node) -> (i64, i64) {
        let t = n.last_access as i64;
        match self {
            Self::Lru => (0, t),
            Self::Lfu => (n.hit_count as i64, t),
            Self::Fifo => (0, n.created as i64),
            Self::Mru => (0, -t),
            Self::Filo => (0, -(n.created as i64)),
            Self::Priority => (n.priority, t),
            Self::Slru {
                protected_threshold,
            } => (i64::from(n.hit_count >= protected_threshold), t),
        }
    }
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
            created: now,
            priority: 0,
            session_refs: 0,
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

/// A leaf [`RadixCache::evict_paths`] removed, with its path from the root.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvictedPath {
    pub ns: Option<String>,
    pub key: Vec<Token>,
    /// KV indices of the whole path; the last `leaf_len` were the leaf's
    /// and are free now, the rest are still cached.
    pub values: Vec<KvIndex>,
    pub leaf_len: usize,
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
    policy: EvictionPolicy,
    /// Root nodes of `extra_key` namespaces.
    ns_roots: HashMap<String, NodeId>,
    /// The leaves each session references.
    session_leaves: HashMap<String, Vec<NodeId>>,
    /// Every node each session references (its leaves' paths).
    session_cover: HashMap<String, std::collections::HashSet<NodeId>>,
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
        let mut root = Node::new(None, Vec::new(), Vec::new(), 0);
        root.priority = i64::MIN;
        RadixCache {
            nodes: vec![Some(root)],
            free_ids: Vec::new(),
            page_size,
            clock: 0,
            evictable_size: 0,
            protected_size: 0,
            policy: EvictionPolicy::Lru,
            ns_roots: HashMap::new(),
            session_leaves: HashMap::new(),
            session_cover: HashMap::new(),
        }
    }

    /// Sets the eviction policy.
    pub fn with_policy(mut self, policy: EvictionPolicy) -> Self {
        self.policy = policy;
        self
    }

    pub fn policy(&self) -> EvictionPolicy {
        self.policy
    }

    /// Drops every cached entry.
    pub fn reset(&mut self) {
        *self = Self::new(self.page_size).with_policy(self.policy);
    }

    /// The root of namespace `ns` (`None` is the default namespace).
    pub fn root(&mut self, ns: Option<&str>) -> NodeId {
        let Some(ns) = ns else {
            return NodeId::ROOT;
        };
        if let Some(&id) = self.ns_roots.get(ns) {
            return id;
        }
        let mut n = Node::new(None, Vec::new(), Vec::new(), self.clock);
        n.priority = i64::MIN;
        let id = self.alloc(n);
        self.ns_roots.insert(ns.to_string(), id);
        id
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
        self.match_prefix_in(None, key)
    }

    /// [`match_prefix`](Self::match_prefix) in namespace `ns`.
    pub fn match_prefix_in(&mut self, ns: Option<&str>, key: &[Token]) -> MatchResult {
        let root = self.root(ns);
        let key = self.page_aligned(key);
        let now = self.tick();
        self.node_mut(root).last_access = now;
        let mut indices = Vec::new();
        let mut node = root;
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
        self.insert_in(None, key, value, 0)
    }

    /// [`insert`](Self::insert) in namespace `ns`, by a request of
    /// `priority`: each node on the path keeps the highest priority that
    /// inserted through it (for [`EvictionPolicy::Priority`]).
    pub fn insert_in(
        &mut self,
        ns: Option<&str>,
        key: &[Token],
        value: &[KvIndex],
        priority: i64,
    ) -> InsertResult {
        assert_eq!(key.len(), value.len(), "key and value lengths differ");
        let root = self.root(ns);
        let key = self.page_aligned(key);
        let mut value = &value[..key.len()];
        let now = self.tick();
        self.node_mut(root).last_access = now;

        let mut node = root;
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
            let n = self.node_mut(node);
            n.hit_count += 1;
            n.priority = n.priority.max(priority);
        }

        if !rest.is_empty() {
            let mut new = Node::new(Some(node), rest.to_vec(), value.to_vec(), now);
            // SGLang counts the insert that creates a node as its first hit.
            new.hit_count = 1;
            new.priority = priority;
            let id = self.alloc(new);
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
        while !self.is_root(cur) {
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

    /// Registers `node`, where a finished request of session `id` ended,
    /// as one of the session's leaves (SGLang's session ref tracker): every
    /// node from it up to the root counts one more referencing session, and
    /// [`evict`](Self::evict) takes unreferenced leaves first, then ones
    /// with fewer sessions. A leaf below an earlier leaf of the session
    /// replaces it; a leaf on another branch is added. Unlike a lock, a
    /// reference does not pin memory: under pressure referenced nodes are
    /// still evicted.
    pub fn set_session_leaf(&mut self, id: &str, node: NodeId) {
        if self.is_root(node) {
            return;
        }
        if self
            .session_leaves
            .get(id)
            .is_some_and(|l| l.contains(&node))
        {
            return;
        }
        let mut path = Vec::new();
        let mut cur = node;
        while !self.is_root(cur) {
            path.push(cur);
            cur = self.node(cur).parent.expect("non-root node has a parent");
        }
        let cover = self.session_cover.entry(id.to_string()).or_default();
        let newly: Vec<NodeId> = path
            .iter()
            .copied()
            .take_while(|n| cover.insert(*n))
            .collect();
        for n in &newly {
            self.node_mut(*n).session_refs += 1;
        }
        // An earlier leaf on the path is now an inner node of the
        // session's coverage.
        let ancestors: std::collections::HashSet<NodeId> = path[1..].iter().copied().collect();
        let leaves = self.session_leaves.entry(id.to_string()).or_default();
        leaves.retain(|l| !ancestors.contains(l));
        leaves.push(node);
    }

    /// Drops every reference of session `id` (SGLang's
    /// `release_radix_session`). The KV stays cached and goes back to the
    /// normal eviction order.
    pub fn release_session(&mut self, id: &str) {
        self.session_leaves.remove(id);
        let Some(cover) = self.session_cover.remove(id) else {
            return;
        };
        for n in cover {
            self.node_mut(n).session_refs -= 1;
        }
    }

    /// The leaves session `id` references.
    pub fn session_leaves(&self, id: &str) -> Vec<NodeId> {
        self.session_leaves.get(id).cloned().unwrap_or_default()
    }

    /// How many sessions reference `node`.
    pub fn session_refs(&self, node: NodeId) -> u32 {
        self.node(node).session_refs
    }

    /// Evicted leaf `id` leaves the sessions that referenced it; each falls
    /// back to `parent` (SGLang's `discard_deleted_session_leaf`).
    fn drop_session_leaf(&mut self, id: NodeId, parent: NodeId) {
        let root = self.is_root(parent);
        let siblings: Vec<NodeId> = self.node(parent).children.values().copied().collect();
        for (sid, cover) in self.session_cover.iter_mut() {
            if !cover.remove(&id) {
                continue;
            }
            // The parent becomes a leaf only if no other branch of the
            // session runs through it.
            let inner = siblings.iter().any(|c| cover.contains(c));
            if let Some(leaves) = self.session_leaves.get_mut(sid) {
                if let Some(i) = leaves.iter().position(|l| *l == id) {
                    leaves.swap_remove(i);
                    if !root && !inner && !leaves.contains(&parent) {
                        leaves.push(parent);
                    }
                }
            }
        }
    }

    /// Releases a lock taken with [`inc_lock_ref`](Self::inc_lock_ref).
    /// Returns the change in evictable size (zero or positive).
    pub fn dec_lock_ref(&mut self, node: NodeId) -> isize {
        let mut delta = 0isize;
        let mut cur = node;
        while !self.is_root(cur) {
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

    /// Evicts unlocked leaves in the policy's order (least recently used
    /// first by default) until at least `num_tokens` tokens are freed or
    /// nothing more can be evicted. Returns the freed KV indices; the caller
    /// returns them to its pool.
    pub fn evict(&mut self, num_tokens: usize) -> Vec<KvIndex> {
        self.evict_inner(num_tokens, None)
    }

    /// [`RadixCache::evict`], also returning each evicted leaf's whole path
    /// (its namespace, tokens and KV indices from the root), read before the
    /// leaf is removed, so a host tier can back it up (SGLang's
    /// `HiRadixCache` write-back on eviction). The leaf's own indices are
    /// the path's last `leaf_len`, and are also in the returned free list.
    pub fn evict_paths(&mut self, num_tokens: usize) -> (Vec<KvIndex>, Vec<EvictedPath>) {
        let mut paths = Vec::new();
        let freed = self.evict_inner(num_tokens, Some(&mut paths));
        (freed, paths)
    }

    /// The namespace `node` belongs to, and its tokens from the root.
    pub fn path_key(&self, node: NodeId) -> (Option<String>, Vec<Token>) {
        let mut segments = Vec::new();
        let mut cur = node;
        while !self.is_root(cur) {
            let n = self.node(cur);
            segments.push(&n.key[..]);
            cur = n.parent.expect("non-root node has a parent");
        }
        let ns = if cur == NodeId::ROOT {
            None
        } else {
            self.ns_roots
                .iter()
                .find(|(_, &id)| id == cur)
                .map(|(k, _)| k.clone())
        };
        let key = segments
            .iter()
            .rev()
            .flat_map(|s| s.iter().copied())
            .collect();
        (ns, key)
    }

    fn evict_inner(
        &mut self,
        num_tokens: usize,
        mut paths: Option<&mut Vec<EvictedPath>>,
    ) -> Vec<KvIndex> {
        let policy = self.policy;
        let mut heap: BinaryHeap<Reverse<(EvictKey, NodeId)>> = self
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, n)| n.as_ref().map(|n| (NodeId(i), n)))
            .filter(|(id, n)| self.is_evictable_leaf(*id, n))
            .map(|(id, n)| Reverse(((n.session_refs, policy.key(n)), id)))
            .collect();

        let mut freed = Vec::new();
        while freed.len() < num_tokens {
            let Some(Reverse((_, id))) = heap.pop() else {
                break;
            };
            if let Some(paths) = paths.as_deref_mut() {
                let (ns, key) = self.path_key(id);
                paths.push(EvictedPath {
                    ns,
                    key,
                    values: self.path_indices(id),
                    leaf_len: self.node(id).value.len(),
                });
            }
            let node = self.nodes[id.0].take().expect("heap holds live nodes");
            self.free_ids.push(id.0);
            if node.session_refs > 0 {
                self.drop_session_leaf(id, node.parent.expect("leaf has a parent"));
            }
            self.evictable_size -= node.key.len();
            let parent = node.parent.expect("leaf has a parent");
            let first = self.first_page(&node.key).to_vec();
            let removed = self.node_mut(parent).children.remove(&first);
            debug_assert_eq!(removed, Some(id));
            freed.extend(node.value);

            let p = self.node(parent);
            if self.is_evictable_leaf(parent, p) {
                heap.push(Reverse(((p.session_refs, policy.key(p)), parent)));
            }
        }
        freed
    }

    /// Orders the requests whose matched prefixes end at `nodes`: depth
    /// first, heavier subtrees (more requests) first, and a node's own
    /// requests after its children's (SGLang: `dfs_weight_order`). Returns
    /// indices into `nodes`. The default namespace is walked first, then the
    /// other namespaces by name; nodes no longer in the tree go last.
    pub fn dfs_weight_order(&self, nodes: &[NodeId]) -> Vec<usize> {
        let mut at: HashMap<NodeId, Vec<usize>> = HashMap::new();
        for (i, &n) in nodes.iter().enumerate() {
            at.entry(n).or_default().push(i);
        }
        let mut ns: Vec<_> = self.ns_roots.iter().collect();
        ns.sort();
        let roots: Vec<NodeId> = std::iter::once(NodeId::ROOT)
            .chain(ns.into_iter().map(|(_, &id)| id))
            .collect();
        let live = |n: &NodeId| self.contains(*n);
        let mut weight: HashMap<NodeId, usize> = at
            .iter()
            .filter(|(n, _)| live(n))
            .map(|(n, v)| (*n, v.len()))
            .collect();
        for &root in &roots {
            let mut stack = vec![(root, false)];
            while let Some((n, visited)) = stack.pop() {
                let node = self.node(n);
                if visited {
                    let w = weight.get(&n).copied().unwrap_or(0)
                        + node
                            .children
                            .values()
                            .map(|c| weight.get(c).copied().unwrap_or(0))
                            .sum::<usize>();
                    if w > 0 {
                        weight.insert(n, w);
                    }
                    continue;
                }
                stack.push((n, true));
                stack.extend(node.children.values().map(|&c| (c, false)));
            }
        }
        let mut order = Vec::with_capacity(nodes.len());
        for &root in &roots {
            let mut stack = vec![(root, false)];
            while let Some((n, visited)) = stack.pop() {
                if visited {
                    if let Some(ix) = at.remove(&n) {
                        order.extend(ix);
                    }
                    continue;
                }
                let node = self.node(n);
                let mut children: Vec<(&Vec<Token>, NodeId)> =
                    node.children.iter().map(|(k, &c)| (k, c)).collect();
                // Heaviest first; the first page breaks ties so the order
                // does not depend on hash order.
                children.sort_by(|a, b| {
                    let wa = weight.get(&a.1).copied().unwrap_or(0);
                    let wb = weight.get(&b.1).copied().unwrap_or(0);
                    wb.cmp(&wa).then_with(|| a.0.cmp(b.0))
                });
                stack.push((n, true));
                stack.extend(children.into_iter().rev().map(|(_, c)| (c, false)));
            }
        }
        let mut rest: Vec<usize> = at.into_values().flatten().collect();
        rest.sort_unstable();
        order.extend(rest);
        order
    }

    /// KV indices along the path from the root to `node`, in token order.
    pub fn path_indices(&self, node: NodeId) -> Vec<KvIndex> {
        let mut segments = Vec::new();
        let mut cur = node;
        while !self.is_root(cur) {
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
            if let Some(parent) = n.parent {
                assert!(!n.key.is_empty(), "node {i}: empty key");
                assert_eq!(
                    n.key.len() % self.page_size,
                    0,
                    "node {i}: not page aligned"
                );
                let p = self.node(parent);
                assert_eq!(p.children.get(self.first_page(&n.key)), Some(&NodeId(i)));
                assert!(p.lock_ref >= n.lock_ref || p.parent.is_none());
                if n.lock_ref == 0 {
                    evictable += n.key.len();
                } else {
                    protected += n.key.len();
                }
            } else {
                assert!(n.key.is_empty(), "root shape");
                assert!(
                    i == 0 || self.ns_roots.values().any(|r| r.0 == i),
                    "node {i}: orphan root"
                );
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

    fn is_evictable_leaf(&self, _id: NodeId, n: &Node) -> bool {
        n.parent.is_some() && n.children.is_empty() && n.lock_ref == 0
    }

    fn is_root(&self, id: NodeId) -> bool {
        self.node(id).parent.is_none()
    }

    /// Splits `child` at `at`: a new node takes the first `at` tokens and
    /// becomes `child`'s parent. Returns the new node.
    fn split(&mut self, child: NodeId, at: usize) -> NodeId {
        debug_assert!(at > 0 && at < self.node(child).key.len());
        let (
            parent,
            prefix_key,
            prefix_val,
            lock_ref,
            hit_count,
            last_access,
            created,
            priority,
            session_refs,
        ) = {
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
                c.created,
                c.priority,
                c.session_refs,
            )
        };
        let first = self.first_page(&prefix_key).to_vec();
        let mut new_node = Node::new(Some(parent), prefix_key, prefix_val, last_access);
        new_node.lock_ref = lock_ref;
        new_node.hit_count = hit_count;
        new_node.created = created;
        new_node.priority = priority;
        new_node.session_refs = session_refs;
        let child_first = self.first_page(&self.node(child).key).to_vec();
        new_node.children.insert(child_first, child);
        let new_id = self.alloc(new_node);
        if session_refs > 0 {
            for cover in self.session_cover.values_mut() {
                if cover.contains(&child) {
                    cover.insert(new_id);
                }
            }
        }
        self.node_mut(child).parent = Some(new_id);
        self.node_mut(parent).children.insert(first, new_id);
        new_id
    }
}

#[cfg(test)]
mod tests;
