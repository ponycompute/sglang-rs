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

use sglang_radix_cache::{EvictedPath, KvIndex, MatchResult, RadixCache};

use crate::pool::KvPool;

/// Settings for the host tier (SGLang: `--enable-hierarchical-cache`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HiCacheConfig {
    /// Host KV slots (SGLang sizes it with `--hicache-ratio` times the
    /// device pool, or `--hicache-size` in GB).
    pub host_capacity: usize,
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
}

#[derive(Debug)]
pub(crate) struct HostTier {
    pub cache: RadixCache,
    pool: KvPool,
    pub copies: Vec<KvCopy>,
    pub stats: HiCacheStats,
}

impl HostTier {
    pub fn new(cfg: HiCacheConfig, page_size: usize) -> Self {
        HostTier {
            cache: RadixCache::new(page_size),
            pool: KvPool::new(cfg.host_capacity),
            copies: Vec::new(),
            stats: HiCacheStats::default(),
        }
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
            self.copies.push(KvCopy {
                direction: CopyDirection::ToHost,
                pairs: p.values[have..]
                    .iter()
                    .copied()
                    .zip(slots.iter().copied())
                    .collect(),
            });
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
