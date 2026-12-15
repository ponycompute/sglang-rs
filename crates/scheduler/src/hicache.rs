//! The host-memory tier of the hierarchical cache (SGLang's HiCache:
//! `HiRadixCache` with a `MHATokenToKVPoolHost`), write-back flavour.
//!
//! When the device radix cache evicts a leaf, its whole path is backed up
//! into a host radix tree (only the tokens the host does not hold yet are
//! copied). When a request is admitted and the host holds a longer prefix
//! than the device, the extra tokens are loaded back into fresh device
//! slots and inserted into the device tree before the request's prefix is
//! matched again. The scheduler only plans slot copies; the model side
//! carries them out, in order, before the next forward pass.
//!
//! With a storage backend (SGLang's L3, `--hicache-storage-backend file`),
//! every full page a finished request leaves in the cache is also written
//! to a file named by the page's hash chain, and an admitted request whose
//! prefix continues past what the host holds first reads the following
//! pages that exist on disk into the host tier, from where the load-back
//! above brings them to the device.

use std::collections::HashSet;
use std::path::PathBuf;

use sglang_radix_cache::{EvictedPath, KvIndex, MatchResult, RadixCache};
use sha2::{Digest, Sha256};

use crate::pool::KvPool;

/// Settings for the host tier (SGLang: `--enable-hierarchical-cache`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HiCacheConfig {
    /// Host KV slots (SGLang sizes it with `--hicache-ratio` times the
    /// device pool, or `--hicache-size` in GB).
    pub host_capacity: usize,
    /// The file storage tier below the host, if any.
    pub storage: Option<StorageConfig>,
}

impl HiCacheConfig {
    /// A host tier of `host_capacity` slots without storage.
    pub fn new(host_capacity: usize) -> Self {
        HiCacheConfig {
            host_capacity,
            storage: None,
        }
    }
}

/// SGLang's `HiCacheFile` backend: one file per page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StorageConfig {
    /// The directory (SGLang: `file_storage_path`, default `/tmp/hicache`).
    pub dir: PathBuf,
    /// Appended to each page hash in the file name (SGLang: the
    /// `_{model}_{tp_rank}_{tp_size}` config suffix), so that models and
    /// KV layouts do not read each other's pages.
    pub suffix: String,
}

/// The hash chain of `tokens`' full pages, as SGLang's HiCache storage
/// keys them (`get_hash_str` with `page_size`): each page's key is the hex
/// SHA-256 of the previous page's digest followed by the page's token ids
/// as little-endian u32s. `seed` starts the chain (SGLang seeds it from
/// the request's `extra_key` and `cache_salt`).
pub fn page_hashes(tokens: &[u32], page_size: usize, seed: Option<[u8; 32]>) -> Vec<String> {
    let mut prior = seed;
    tokens
        .chunks_exact(page_size.max(1))
        .map(|page| {
            let mut h = Sha256::new();
            if let Some(p) = &prior {
                h.update(p);
            }
            for t in page {
                h.update(t.to_le_bytes());
            }
            let d: [u8; 32] = h.finalize().into();
            prior = Some(d);
            d.iter().map(|b| format!("{b:02x}")).collect()
        })
        .collect()
}

/// The chain seed for a cache namespace. SGLang hashes `extra_key` and
/// `cache_salt` separately (`storage_namespace_seed`); here the radix
/// namespace already joins them, so namespaced keys differ from SGLang's.
/// Unnamespaced requests have no seed, as in SGLang.
fn namespace_seed(ns: Option<&str>) -> Option<[u8; 32]> {
    ns.map(|ns| {
        let mut h = Sha256::new();
        h.update(b"sglang-rs-cache-namespace-v1");
        h.update(ns.as_bytes());
        h.finalize().into()
    })
}

/// One KV transfer the model side runs before the next forward pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KvTransfer {
    /// Rows between the device and host pools.
    Copy(KvCopy),
    /// Writes one page, read from these device slots, to `file` (skipped
    /// when the file exists).
    Store { file: PathBuf, slots: Vec<KvIndex> },
    /// Reads one page from `file` into these host slots.
    Load { file: PathBuf, slots: Vec<KvIndex> },
}

impl KvTransfer {
    /// The row copy, if this is one.
    pub fn as_copy(&self) -> Option<&KvCopy> {
        match self {
            KvTransfer::Copy(c) => Some(c),
            _ => None,
        }
    }
}

#[derive(Debug)]
struct Storage {
    cfg: StorageConfig,
    /// Pages known to be on disk or planned to be written.
    known: HashSet<String>,
}

impl Storage {
    fn file(&self, key: &str) -> PathBuf {
        self.cfg.dir.join(format!("{key}{}.bin", self.cfg.suffix))
    }

    fn exists(&mut self, key: &str) -> bool {
        if self.known.contains(key) {
            return true;
        }
        let there = self.file(key).exists();
        if there {
            self.known.insert(key.to_string());
        }
        there
    }
}

/// Which way a [`KvCopy`] moves KV.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CopyDirection {
    /// Device slots to host slots (a back-up of evicted KV).
    ToHost,
    /// Host slots to device slots (a load-back on a host hit).
    ToDevice,
}

/// KV rows to copy, as `(source slot, destination slot)` pairs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvCopy {
    pub direction: CopyDirection,
    pub pairs: Vec<(KvIndex, KvIndex)>,
}

/// Counters for the host tier.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HiCacheStats {
    /// Tokens copied to the host.
    pub backed_up_tokens: u64,
    /// Tokens copied back to the device.
    pub loaded_back_tokens: u64,
    /// Evicted tokens the host could not take (it was full of locked or
    /// in-use entries).
    pub dropped_tokens: u64,
    /// Pages planned to be written to storage.
    pub stored_pages: u64,
    /// Tokens read from storage into the host.
    pub prefetched_tokens: u64,
}

#[derive(Debug)]
pub(crate) struct HostTier {
    pub cache: RadixCache,
    pool: KvPool,
    pub copies: Vec<KvTransfer>,
    pub stats: HiCacheStats,
    storage: Option<Storage>,
    page_size: usize,
}

impl HostTier {
    pub fn new(cfg: HiCacheConfig, page_size: usize) -> Self {
        HostTier {
            cache: RadixCache::new(page_size),
            pool: KvPool::new(cfg.host_capacity),
            copies: Vec::new(),
            stats: HiCacheStats::default(),
            storage: cfg.storage.map(|cfg| Storage {
                cfg,
                known: HashSet::new(),
            }),
            page_size: page_size.max(1),
        }
    }

    /// Plans writes of `tokens`' full pages that storage lacks, from the
    /// device slots in `slots` (SGLang's write-back of cached pages to
    /// the storage backend).
    pub fn store(&mut self, ns: Option<&str>, tokens: &[u32], slots: &[KvIndex]) {
        let p = self.page_size;
        let Some(st) = self.storage.as_mut() else {
            return;
        };
        let n = tokens.len().min(slots.len()) / p * p;
        for (i, key) in page_hashes(&tokens[..n], p, namespace_seed(ns))
            .into_iter()
            .enumerate()
        {
            if st.exists(&key) {
                continue;
            }
            self.copies.push(KvTransfer::Store {
                file: st.file(&key),
                slots: slots[i * p..(i + 1) * p].to_vec(),
            });
            st.known.insert(key);
            self.stats.stored_pages += 1;
        }
    }

    /// Reads the pages of `key` that follow the host's match from storage
    /// into the host tree, as long as consecutive pages exist on disk and
    /// the result would reach past `device_len` (SGLang's prefetch from
    /// storage, here run to completion before the pass).
    pub fn prefetch(&mut self, ns: Option<&str>, key: &[u32], device_len: usize) {
        let p = self.page_size;
        if self.storage.is_none() {
            return;
        }
        let m = self.cache.match_prefix_in(ns, key);
        let start = m.prefix_len();
        let full = key.len() / p * p;
        if start >= full {
            return;
        }
        let st = self.storage.as_mut().expect("storage");
        let hashes = page_hashes(&key[..full], p, namespace_seed(ns));
        let first = start / p;
        let pages = hashes[first..].iter().take_while(|h| st.exists(h)).count();
        let end = start + pages * p;
        if pages == 0 || end <= device_len {
            return;
        }
        self.cache.inc_lock_ref(m.last_node);
        let slots = self.alloc(pages * p);
        self.cache.dec_lock_ref(m.last_node);
        let Some(slots) = slots else {
            return;
        };
        let st = self.storage.as_ref().expect("storage");
        for (j, h) in hashes[first..first + pages].iter().enumerate() {
            self.copies.push(KvTransfer::Load {
                file: st.file(h),
                slots: slots[j * p..(j + 1) * p].to_vec(),
            });
        }
        self.stats.prefetched_tokens += (pages * p) as u64;
        let mut values = m.indices;
        values.extend_from_slice(&slots);
        let ins = self.cache.insert_in(ns, &key[..end], &values, 0);
        debug_assert_eq!(ins.prefix_len, start, "the host prefix was locked");
    }

    /// Host slots, evicting host entries if needed.
    fn alloc(&mut self, n: usize) -> Option<Vec<KvIndex>> {
        if self.pool.available() < n {
            let freed = self.cache.evict(n - self.pool.available());
            self.pool.free(freed);
        }
        self.pool.alloc(n)
    }

    /// Backs up paths the device just evicted. Their device slots must not
    /// be written before the planned copies run.
    pub fn back_up(&mut self, paths: Vec<EvictedPath>) {
        for p in paths {
            let ns = p.ns.as_deref();
            let m = self.cache.match_prefix_in(ns, &p.key);
            let have = m.prefix_len();
            if have >= p.key.len() {
                continue;
            }
            let need = p.key.len() - have;
            // Keep the matched host prefix while making room.
            self.cache.inc_lock_ref(m.last_node);
            let slots = self.alloc(need);
            self.cache.dec_lock_ref(m.last_node);
            let Some(slots) = slots else {
                self.stats.dropped_tokens += p.leaf_len as u64;
                continue;
            };
            self.copies.push(KvTransfer::Copy(KvCopy {
                direction: CopyDirection::ToHost,
                pairs: p.values[have..]
                    .iter()
                    .copied()
                    .zip(slots.iter().copied())
                    .collect(),
            }));
            self.stats.backed_up_tokens += need as u64;
            let mut values = m.indices;
            values.extend_from_slice(&slots);
            let ins = self.cache.insert_in(ns, &p.key, &values, 0);
            debug_assert_eq!(ins.prefix_len, have, "the host prefix was locked");
        }
    }

    /// The host's match for `key` when it is longer than `device_len`.
    pub fn longer_match(
        &mut self,
        ns: Option<&str>,
        key: &[u32],
        device_len: usize,
    ) -> Option<MatchResult> {
        let m = self.cache.match_prefix_in(ns, key);
        (m.prefix_len() > device_len).then_some(m)
    }
}
