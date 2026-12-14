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

/// What a forward pass computes (SGLang: `ForwardMode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ForwardMode {
    /// Prefill only.
    Extend,
    /// One new token for each running request.
    Decode,
    /// A prefill batch with the running requests' decode step folded in.
    Mixed,
}

/// One forward pass for the model runner.
#[derive(Debug)]
pub struct ForwardBatch {
    pub mode: ForwardMode,
    /// Prompt tokens to compute; `None` in decode mode.
    pub prefill: Option<PrefillBatch>,
    /// Running requests that get one token; empty in extend mode.
    pub decode: DecodeStep,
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
    /// Running requests retracted so that a more urgent request fits.
    pub preempted: Vec<u64>,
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
    /// Most requests running at once, counting this batch's admissions
    /// (SGLang: `--max-running-requests`). `None` means no limit.
    pub max_running_requests: Option<usize>,
    /// Priority scheduling (SGLang: `--enable-priority-scheduling`).
    pub priority: Option<PriorityConfig>,
    /// Run the decode step of running requests inside a prefill batch
    /// (SGLang: `--enable-mixed-chunk`). Only used with chunked prefill.
    pub enable_mixed_chunk: bool,
}

impl SchedulerConfig {
    /// A config with SGLang's defaults for everything but the sizes.
    pub fn new(kv_capacity: usize, max_prefill_tokens: usize) -> Self {
        Self {
            policy: SchedulePolicy::Fcfs,
            kv_capacity,
            max_prefill_tokens,
            chunked_prefill_size: None,
            page_size: 1,
            new_token_ratio: Some(NewTokenRatioConfig::default()),
            max_running_requests: None,
            priority: None,
            enable_mixed_chunk: false,
        }
    }
}

/// Settings for priority scheduling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PriorityConfig {
    /// Smaller `Request::priority` values are more urgent
    /// (SGLang: `--schedule-low-priority-values-first`).
    pub low_values_first: bool,
    /// Let an urgent request retract less urgent running ones when it does
    /// not fit (SGLang turns this on with priority scheduling).
    pub enable_preemption: bool,
    /// A request may preempt another only if its priority is better by more
    /// than this (SGLang: `--priority-scheduling-preemption-threshold`, 10).
    pub preemption_threshold: i64,
}

impl Default for PriorityConfig {
    fn default() -> Self {
        Self {
            low_values_first: false,
            enable_preemption: true,
            preemption_threshold: 10,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SchedulerError {
    UnknownRequest(u64),
    OutOfKvMemory,
    /// The prompt plus its reserved output cannot fit in the whole pool.
    RequestTooLarge {
        rid: u64,
        needed: usize,
        capacity: usize,
    },
}

impl std::fmt::Display for SchedulerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownRequest(rid) => write!(f, "unknown request {rid}"),
            Self::OutOfKvMemory => write!(f, "out of KV memory"),
            Self::RequestTooLarge {
                rid,
                needed,
                capacity,
            } => write!(
                f,
                "request {rid} needs {needed} KV tokens but the pool holds {capacity}"
            ),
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
    max_running_requests: Option<usize>,
    priority: Option<PriorityConfig>,
    enable_mixed_chunk: bool,
}

/// Output tokens beyond this are not reserved for any one request
/// (SGLang: `CLIP_MAX_NEW_TOKENS`).
pub const CLIP_MAX_NEW_TOKENS: usize = 4096;

impl Scheduler {
    pub fn new(config: SchedulerConfig) -> Self {
        Self {
            planner: match config.priority {
                Some(p) => SchedulePlanner::with_priority(config.policy, p.low_values_first),
                None => SchedulePlanner::new(config.policy),
            },
            max_running_requests: config.max_running_requests,
            priority: config.priority,
            enable_mixed_chunk: config.enable_mixed_chunk,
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

    /// Queues `req` unless it could never be admitted, even into an empty
    /// pool. A request like that would wait forever.
    pub fn try_add_request(&mut self, req: Request) -> Result<(), SchedulerError> {
        let needed = req.input_ids.len() + req.max_new_tokens.min(CLIP_MAX_NEW_TOKENS);
        let capacity = self.pool.capacity();
        if needed > capacity {
            return Err(SchedulerError::RequestTooLarge {
                rid: req.rid,
                needed,
                capacity,
            });
        }
        self.add_request(req);
        Ok(())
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
        let reserved: usize = self.running.values().map(|r| self.reserved_for(r)).sum();
        (self.pool.available() + self.cache.evictable_size()).saturating_sub(reserved)
    }

    /// Output tokens admission keeps free for a running request
    /// (SGLang: `_get_running_request_total_token_offset`).
    fn reserved_for(&self, r: &RunningRequest) -> usize {
        match self.new_token_ratio {
            None => r.remaining_output_budget(),
            Some(ratio) => {
                let budget = r.remaining_output_budget().min(CLIP_MAX_NEW_TOKENS);
                (budget as f64 * ratio.current) as usize
            }
        }
    }

    /// Whether every request in `rids` can get one more KV slot, counting
    /// slots that eviction would free (SGLang: `check_decode_mem`).
    fn decode_fits(&self, n: usize) -> bool {
        n <= self.pool.available() + self.cache.evictable_size()
    }

    /// Plans the next forward pass, the way SGLang's
    /// `get_next_batch_to_run` does: a prefill batch whenever one can be
    /// admitted, otherwise a decode step for the running requests. With mixed
    /// chunk on, a prefill batch also carries the running requests' decode.
    ///
    /// After the pass, report each new token with [`Self::on_decode_token`]:
    /// one for every decode row, and one for every prefill entry whose
    /// `is_last_chunk` is set. Then [`Self::finish`] the requests that stop.
    pub fn schedule(&mut self) -> Option<ForwardBatch> {
        let has_prefill_work = !self.waiting.is_empty() || self.chunked.is_some();
        let mixed = self.enable_mixed_chunk
            && self.chunked_prefill_size.is_some()
            && !self.running.is_empty();
        if mixed && has_prefill_work {
            // Settle the decode rows first, so admission budgets for them.
            let mut decode = self.prepare_decode();
            let prefill = self.prefill_batch(decode.rids.len());
            // Admission may have preempted some of the decode rows.
            decode.rids.retain(|rid| self.running.contains_key(rid));
            let mode = if prefill.is_some() {
                ForwardMode::Mixed
            } else {
                ForwardMode::Decode
            };
            return Some(ForwardBatch {
                mode,
                prefill,
                decode,
            });
        }
        if has_prefill_work {
            if let Some(prefill) = self.get_next_batch() {
                return Some(ForwardBatch {
                    mode: ForwardMode::Extend,
                    prefill: Some(prefill),
                    decode: DecodeStep::default(),
                });
            }
        }
        let decode = self.prepare_decode();
        if decode.rids.is_empty() && decode.aborted.is_empty() {
            return None;
        }
        Some(ForwardBatch {
            mode: ForwardMode::Decode,
            prefill: None,
            decode,
        })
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
        self.prefill_batch(0)
    }

    /// Picks the next prefill batch while `decode_rows` running requests
    /// decode in the same forward pass: their new tokens come out of the KV
    /// budget and, as in SGLang's mixed chunk, out of the chunk budget.
    fn prefill_batch(&mut self, decode_rows: usize) -> Option<PrefillBatch> {
        if let Some(c) = self.chunked.as_mut() {
            Self::checkpoint(&mut self.cache, &mut self.pool, c);
        }
        if self.waiting.is_empty() && self.chunked.is_none() {
            return None;
        }

        let mut adder = PrefillAdder::new(
            self.cache.page_size(),
            self.available_tokens().saturating_sub(decode_rows),
            self.max_prefill_tokens,
            self.chunked_prefill_size
                .map(|c| c.saturating_sub(decode_rows)),
        );
        let mut batch = PrefillBatch {
            entries: Vec::new(),
            extend_tokens: 0,
            cached_tokens: 0,
            preempted: Vec::new(),
        };

        // The resumed chunked request goes first, so a long prompt is never
        // starved by short ones.
        let mut last_chunk_done = None;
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
                        // Joins the running set after admission, so it
                        // cannot be preempted in the pass that finishes it.
                        last_chunk_done = Some(c);
                    } else {
                        self.chunked = Some(c);
                    }
                }
            }
        }

        if !adder.chunked_waits && !self.waiting.is_empty() {
            let extra = usize::from(last_chunk_done.is_some());
            batch.preempted = self.admit_waiting(&mut adder, extra);
        }
        if let Some(c) = last_chunk_done {
            self.running.insert(c.req.rid, c);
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

    /// Admits waiting requests in policy order until one does not fit.
    /// Returns the running requests preempted along the way.
    fn admit_waiting(&mut self, adder: &mut PrefillAdder, extra_running: usize) -> Vec<u64> {
        let mut preempted = Vec::new();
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
            let running = self.running.len()
                + adder.can_run.len()
                + usize::from(self.chunked.is_some())
                + extra_running;
            let at_limit = self.max_running_requests.is_some_and(|m| running >= m);
            if at_limit && !self.preempt_for(&req, adder, true, &mut preempted) {
                self.waiting.push(req);
                break;
            }
            match adder.add_one_req(req, &mut self.cache) {
                Ok(()) => {}
                Err((req, AddReqResult::NoToken))
                    if self.preempt_for(&req, adder, false, &mut preempted) =>
                {
                    if let Err((req, _)) = adder.add_one_req(req, &mut self.cache) {
                        self.waiting.push(req);
                        break;
                    }
                }
                Err((req, _reason)) => {
                    self.waiting.push(req);
                    break;
                }
            }
        }
        self.waiting.extend(queue);
        preempted
    }

    /// Retracts running requests less urgent than `req` so that it fits
    /// (SGLang: `PrefillAdder.preempt_to_schedule`). With `for_slot`, one
    /// victim is enough to free a running slot; otherwise victims are taken
    /// until their KV and reserved output tokens cover `req`. Retracts
    /// nothing unless enough victims exist.
    fn preempt_for(
        &mut self,
        req: &Request,
        adder: &mut PrefillAdder,
        for_slot: bool,
        preempted: &mut Vec<u64>,
    ) -> bool {
        let Some(p) = self.priority.filter(|p| p.enable_preemption) else {
            return false;
        };
        if adder.chunked_waits {
            return false;
        }
        let sign: i64 = if p.low_values_first { 1 } else { -1 };
        // Least urgent first; among equals, the most recent arrival first.
        let mut candidates: Vec<&RunningRequest> = self.running.values().collect();
        candidates.sort_by_key(|r| {
            (
                r.req.priority.saturating_mul(-sign),
                std::cmp::Reverse(r.req.arrival),
                std::cmp::Reverse(r.req.rid),
            )
        });

        let need = req.extend_len() + req.max_new_tokens.min(CLIP_MAX_NEW_TOKENS);
        let mut missing = need.saturating_sub(adder.rem_total_tokens);
        let mut need_slot = for_slot;
        let mut victims = Vec::new();
        let mut gain = 0;
        for r in candidates {
            if missing == 0 && !need_slot {
                break;
            }
            let diff = (req.priority - r.req.priority).saturating_mul(-sign);
            if diff <= p.preemption_threshold {
                break;
            }
            // Its reserved output tokens come back, and so do its own slots.
            let freed = self.reserved_for(r) + r.kv_indices.len() - r.req.prefix_len();
            gain += freed;
            missing = missing.saturating_sub(freed);
            need_slot = false;
            victims.push(r.req.rid);
        }
        if victims.is_empty() || missing > 0 || need_slot {
            return false;
        }
        for rid in victims {
            self.retract(rid);
            preempted.push(rid);
        }
        // The retracted requests went to the end of the waiting queue; the
        // caller merges its queue after them, and the next pass re-sorts.
        adder.rem_total_tokens += gain;
        true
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
