//! Scheduler skeleton, after SGLang's `managers/scheduler.py` and
//! `managers/scheduler_components/prefill_admission.py`.
//!
//! This crate runs no model. It decides which waiting requests to prefill,
//! splits long prompts into chunks, keeps cached prefixes locked in the radix
//! cache while requests run, and writes their KV slots back into the cache
//! when they finish. A model runner plugs in later by consuming
//! [`PrefillBatch`] and reporting tokens with [`Scheduler::on_decode_token`].

mod adder;
mod policy;
mod pool;
mod ratio;
mod request;

pub use adder::{AddReqResult, Admitted, NextChunk, PrefillAdder};
pub use policy::{SchedulePlanner, SchedulePolicy};
pub use pool::KvPool;
pub use ratio::{NewTokenRatio, NewTokenRatioConfig};
pub use request::Request;

use sglang_radix_cache::{KvIndex, RadixCache, Token};
use std::collections::HashMap;

/// A request that has been (partly) prefilled.
#[derive(Debug)]
pub struct RunningRequest {
    pub req: Request,
    /// KV slots for every token computed so far: prompt, then outputs.
    /// The first `req.prefix_len()` of them belong to the radix cache.
    pub kv_indices: Vec<KvIndex>,
    pub output_ids: Vec<Token>,
}

impl RunningRequest {
    fn remaining_output_budget(&self) -> usize {
        self.req
            .max_new_tokens
            .saturating_sub(self.output_ids.len())
    }

    /// Every token generated for this request, including those generated
    /// before a retraction.
    pub fn all_output_ids(&self) -> Vec<Token> {
        let mut out = self.req.prior_output_ids().to_vec();
        out.extend(&self.output_ids);
        out
    }
}

/// The requests to run in the next decode step, after any retraction
/// (SGLang: `update_running_batch`).
#[derive(Debug, Default)]
pub struct DecodeStep {
    /// Requests that get one new token this step, by rid.
    pub rids: Vec<u64>,
    /// Requests moved back to the waiting queue to free memory. They keep
    /// their generated tokens and re-prefill them when readmitted.
    pub retracted: Vec<u64>,
    /// Requests dropped because even alone they could not decode.
    pub aborted: Vec<RunningRequest>,
}

/// One request's share of a prefill batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillEntry {
    pub rid: u64,
    /// Prompt position of the first token computed in this batch. Tokens
    /// before it already have KV (cached prefix or earlier chunks).
    pub start: usize,
    /// Prompt tokens computed in this batch.
    pub len: usize,
    /// False when more chunks of this prompt follow in later batches.
    pub is_last_chunk: bool,
}

/// One prefill batch handed to the model runner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefillBatch {
    /// In admission order. A resumed chunked request, if any, comes first.
    pub entries: Vec<PrefillEntry>,
    /// Prompt tokens to compute in this batch.
    pub extend_tokens: usize,
    /// Prompt tokens that already had KV (cache hits and earlier chunks).
    pub cached_tokens: usize,
}

impl PrefillBatch {
    pub fn rids(&self) -> Vec<u64> {
        self.entries.iter().map(|e| e.rid).collect()
    }
}

#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    pub policy: SchedulePolicy,
    /// KV pool size in tokens.
    pub kv_capacity: usize,
    /// Prompt tokens allowed in one prefill batch.
    pub max_prefill_tokens: usize,
    /// Prompt tokens computed per batch before a long prompt is split
    /// (SGLang: `--chunked-prefill-size`). `None` disables chunking.
    pub chunked_prefill_size: Option<usize>,
    pub page_size: usize,
    /// How much of a running request's remaining output budget admission
    /// reserves. `None` reserves all of it, so a decode step never runs out
    /// of memory; `Some` reserves a decaying fraction, as SGLang does, and
    /// relies on [`Scheduler::prepare_decode`] to retract when it guesses low.
    pub new_token_ratio: Option<NewTokenRatioConfig>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SchedulerError {
    UnknownRequest(u64),
    OutOfKvMemory,
}

impl std::fmt::Display for SchedulerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownRequest(rid) => write!(f, "unknown request {rid}"),
            Self::OutOfKvMemory => write!(f, "out of KV memory"),
        }
    }
}

impl std::error::Error for SchedulerError {}

/// Owns the waiting queue, the running set, the radix cache and the KV pool.
#[derive(Debug)]
pub struct Scheduler {
    planner: SchedulePlanner,
    max_prefill_tokens: usize,
    chunked_prefill_size: Option<usize>,
    pub cache: RadixCache,
    pub pool: KvPool,
    waiting: Vec<Request>,
    running: HashMap<u64, RunningRequest>,
    /// The one request between chunks (SGLang: `chunked_req`). It is in
    /// neither the waiting queue nor the running set.
    chunked: Option<RunningRequest>,
    new_token_ratio: Option<NewTokenRatio>,
}

/// Output tokens beyond this are not reserved for any one request
/// (SGLang: `CLIP_MAX_NEW_TOKENS`).
pub const CLIP_MAX_NEW_TOKENS: usize = 4096;

impl Scheduler {
    pub fn new(config: SchedulerConfig) -> Self {
        Self {
            planner: SchedulePlanner::new(config.policy),
            max_prefill_tokens: config.max_prefill_tokens,
            chunked_prefill_size: config.chunked_prefill_size,
            cache: RadixCache::new(config.page_size),
            pool: KvPool::new(config.kv_capacity),
            waiting: Vec::new(),
            running: HashMap::new(),
            chunked: None,
            new_token_ratio: config.new_token_ratio.map(NewTokenRatio::new),
        }
    }

    /// The current reservation fraction, if the scheduler estimates one.
    pub fn new_token_ratio(&self) -> Option<f64> {
        self.new_token_ratio.map(|r| r.current)
    }

    pub fn num_running(&self) -> usize {
        self.running.len()
    }

    pub fn add_request(&mut self, req: Request) {
        self.waiting.push(req);
    }

    pub fn num_waiting(&self) -> usize {
        self.waiting.len()
    }

    pub fn running(&self, rid: u64) -> Option<&RunningRequest> {
        self.running.get(&rid)
    }

    /// The request currently between chunks, if any.
    pub fn chunked(&self) -> Option<&RunningRequest> {
        self.chunked.as_ref()
    }

    /// KV tokens that new requests may use: free slots plus evictable cache,
    /// minus the output budget still reserved by running requests.
    pub fn available_tokens(&self) -> usize {
        let reserved: usize = match self.new_token_ratio {
            None => self
                .running
                .values()
                .map(|r| r.remaining_output_budget())
                .sum(),
            Some(ratio) => self
                .running
                .values()
                .map(|r| {
                    let budget = r.remaining_output_budget().min(CLIP_MAX_NEW_TOKENS);
                    (budget as f64 * ratio.current) as usize
                })
                .sum(),
        };
        (self.pool.available() + self.cache.evictable_size()).saturating_sub(reserved)
    }

    /// Whether every request in `rids` can get one more KV slot, counting
    /// slots that eviction would free (SGLang: `check_decode_mem`).
    fn decode_fits(&self, n: usize) -> bool {
        n <= self.pool.available() + self.cache.evictable_size()
    }

    /// Picks the running requests for the next decode step. If their next
    /// tokens do not fit in memory, retracts requests until they do, in
    /// SGLang's order: fewest generated tokens first, then longest prompt
    /// first. At least one request always stays; if even that one cannot
    /// decode, it is aborted (SGLang: `retract_decode`).
    pub fn prepare_decode(&mut self) -> DecodeStep {
        let mut step = DecodeStep::default();
        if self.running.is_empty() {
            if let Some(r) = self.new_token_ratio.as_mut() {
                r.reset();
            }
            return step;
        }

        // Most-preferred to keep first; victims come off the end.
        let mut order: Vec<u64> = self.running.keys().copied().collect();
        order.sort_by_key(|rid| {
            let r = &self.running[rid];
            (
                std::cmp::Reverse(r.output_ids.len()),
                r.req.input_ids.len(),
                std::cmp::Reverse(r.req.arrival),
                std::cmp::Reverse(*rid),
            )
        });

        if self.decode_fits(order.len()) {
            if let Some(r) = self.new_token_ratio.as_mut() {
                r.decay_step();
            }
        } else {
            while order.len() > 1 && !self.decode_fits(order.len()) {
                let victim = order.pop().expect("more than one left");
                self.retract(victim);
                step.retracted.push(victim);
            }
            if !self.decode_fits(order.len()) {
                let last = order.pop().expect("one left");
                let r = self.running.remove(&last).expect("running");
                step.aborted.push(self.release_unfinished(r));
            }
            if let Some(ratio) = self.new_token_ratio.as_mut() {
                ratio.after_retract(self.running.values());
            }
        }
        order.sort_unstable();
        step.rids = order;
        step
    }

    /// Moves a running request back to the waiting queue and frees its KV.
    /// The generated tokens join its prompt, so it resumes by prefilling them
    /// (mostly from cache, if the prefix survived) and then decoding on.
    pub fn retract(&mut self, rid: u64) -> bool {
        let Some(r) = self.running.remove(&rid) else {
            return false;
        };
        let r = self.release_unfinished(r);
        let mut req = r.req;
        req.max_new_tokens = req.max_new_tokens.saturating_sub(r.output_ids.len());
        req.input_ids.extend(r.output_ids);
        req.retraction_count += 1;
        self.waiting.push(req);
        true
    }

    /// Frees a request's own KV slots without caching them and unlocks its
    /// prefix (SGLang: `release_kv_cache(checkpoint=False)`).
    fn release_unfinished(&mut self, mut r: RunningRequest) -> RunningRequest {
        let protected = r.req.prefix_len();
        self.pool.free(r.kv_indices.drain(protected..));
        self.cache.dec_lock_ref(r.req.last_node);
        r.kv_indices.clear();
        r.req.prefix_indices.clear();
        r.req.last_node = sglang_radix_cache::NodeId::ROOT;
        r
    }

    /// Picks the next prefill batch, or `None` if nothing can be admitted.
    ///
    /// Call it again only after the previous batch has run: the first thing
    /// it does is publish the previous chunk of a chunked request to the cache.
    pub fn get_next_batch(&mut self) -> Option<PrefillBatch> {
        if let Some(c) = self.chunked.as_mut() {
            Self::checkpoint(&mut self.cache, &mut self.pool, c);
        }
        if self.waiting.is_empty() && self.chunked.is_none() {
            return None;
        }

        let mut adder = PrefillAdder::new(
            self.cache.page_size(),
            self.available_tokens(),
            self.max_prefill_tokens,
            self.chunked_prefill_size,
        );
        let mut batch = PrefillBatch {
            entries: Vec::new(),
            extend_tokens: 0,
            cached_tokens: 0,
        };

        // The resumed chunked request goes first, so a long prompt is never
        // starved by short ones.
        if let Some(mut c) = self.chunked.take() {
            let computed = c.kv_indices.len();
            match adder.add_chunked_req(&c.req, computed) {
                None => self.chunked = Some(c),
                Some(chunk) => {
                    let slots = self
                        .alloc(chunk.len)
                        .expect("admission reserved room for the chunk");
                    c.kv_indices.extend(slots);
                    batch.entries.push(PrefillEntry {
                        rid: c.req.rid,
                        start: computed,
                        len: chunk.len,
                        is_last_chunk: chunk.is_last,
                    });
                    batch.extend_tokens += chunk.len;
                    batch.cached_tokens += computed;
                    if chunk.is_last {
                        self.running.insert(c.req.rid, c);
                    } else {
                        self.chunked = Some(c);
                    }
                }
            }
        }

        if !adder.chunked_waits && !self.waiting.is_empty() {
            self.admit_waiting(&mut adder);
        }

        for Admitted {
            req,
            extend_len,
            is_chunked,
        } in adder.can_run
        {
            let slots = self
                .alloc(extend_len)
                .expect("admission reserved room for the prompt");
            let start = req.prefix_len();
            let mut kv_indices = req.prefix_indices.clone();
            kv_indices.extend(slots);
            batch.entries.push(PrefillEntry {
                rid: req.rid,
                start,
                len: extend_len,
                is_last_chunk: !is_chunked,
            });
            batch.extend_tokens += extend_len;
            batch.cached_tokens += start;
            let r = RunningRequest {
                req,
                kv_indices,
                output_ids: Vec::new(),
            };
            if is_chunked {
                debug_assert!(self.chunked.is_none(), "one chunked request at a time");
                self.chunked = Some(r);
            } else {
                self.running.insert(r.req.rid, r);
            }
        }
        (!batch.entries.is_empty()).then_some(batch)
    }

    /// Records one generated token for `rid` and gives it a KV slot.
    pub fn on_decode_token(&mut self, rid: u64, token: Token) -> Result<(), SchedulerError> {
        if !self.running.contains_key(&rid) {
            return Err(SchedulerError::UnknownRequest(rid));
        }
        let slot = self.alloc(1).ok_or(SchedulerError::OutOfKvMemory)?;
        let r = self.running.get_mut(&rid).expect("checked above");
        r.output_ids.push(token);
        r.kv_indices.extend(slot);
        Ok(())
    }

    /// Finishes `rid`: caches its tokens, frees duplicate slots and unlocks
    /// its prefix (SGLang: `cache_finished_req`).
    pub fn finish(&mut self, rid: u64) -> Result<RunningRequest, SchedulerError> {
        let r = self
            .running
            .remove(&rid)
            .ok_or(SchedulerError::UnknownRequest(rid))?;
        let mut tokens = r.req.input_ids.clone();
        tokens.extend(&r.output_ids);
        let inserted = self.cache.insert(&tokens, &r.kv_indices);
        let aligned = tokens.len() / self.cache.page_size() * self.cache.page_size();

        // Slots the tree already had (beyond our own locked prefix) are
        // duplicates; a trailing partial page never entered the tree.
        let protected = r.req.prefix_len();
        let dup_end = inserted.prefix_len.max(protected);
        self.pool
            .free(r.kv_indices[protected..dup_end].iter().copied());
        self.pool
            .free(r.kv_indices[aligned.max(dup_end)..].iter().copied());
        self.cache.dec_lock_ref(r.req.last_node);
        Ok(r)
    }

    fn admit_waiting(&mut self, adder: &mut PrefillAdder) {
        let mut waiting = std::mem::take(&mut self.waiting);
        self.planner.calc_priority(&mut waiting, &mut self.cache);
        // Policies that skip matching still need a current match to admit.
        if self.planner.policy() != SchedulePolicy::Lpm
            || waiting.len() > policy::PREFIX_MATCH_MAX_QUEUE
        {
            for r in waiting.iter_mut() {
                r.set_match(self.cache.match_prefix(&r.input_ids));
            }
        }
        let mut queue = waiting.into_iter();
        for req in queue.by_ref() {
            if let Err((req, _reason)) = adder.add_one_req(req, &mut self.cache) {
                self.waiting.push(req);
                break;
            }
        }
        self.waiting.extend(queue);
    }

    /// Publishes the computed part of a chunked request to the cache and
    /// moves its lock to the new prefix end (SGLang: `checkpoint_kv_cache`,
    /// `RadixCache.checkpoint`). Later requests can then reuse those tokens
    /// even before the chunked request finishes.
    fn checkpoint(cache: &mut RadixCache, pool: &mut KvPool, c: &mut RunningRequest) {
        let computed = c.kv_indices.len();
        let page = cache.page_size();
        let aligned = computed / page * page;
        let protected = c.req.prefix_len();
        if aligned <= protected {
            return;
        }
        let tokens = &c.req.input_ids[..aligned];
        let inserted = cache.insert(tokens, &c.kv_indices[..aligned]);
        // Another request may have cached some of these tokens meanwhile;
        // our copies of them are duplicates.
        pool.free(
            c.kv_indices[protected..inserted.prefix_len.max(protected)]
                .iter()
                .copied(),
        );

        let m = cache.match_prefix(tokens);
        assert_eq!(
            m.prefix_len(),
            aligned,
            "checkpointed prefix must be cached"
        );
        c.kv_indices[..aligned].copy_from_slice(&m.indices);
        cache.inc_lock_ref(m.last_node);
        cache.dec_lock_ref(c.req.last_node);
        c.req.set_match(m);
    }

    /// Takes `n` slots, evicting from the cache if the pool runs short.
    fn alloc(&mut self, n: usize) -> Option<Vec<KvIndex>> {
        if self.pool.available() < n {
            let freed = self.cache.evict(n - self.pool.available());
            self.pool.free(freed);
        }
        self.pool.alloc(n)
    }
}

#[cfg(test)]
mod tests;
