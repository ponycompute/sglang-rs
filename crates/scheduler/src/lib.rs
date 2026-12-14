//! Scheduler skeleton, after SGLang's `managers/scheduler.py` and
//! `managers/scheduler_components/prefill_admission.py`.
//!
//! This crate runs no model. It decides which waiting requests to prefill,
//! keeps their cached prefixes locked in the radix cache while they run, and
//! writes their KV slots back into the cache when they finish. A model
//! runner plugs in later by consuming [`PrefillBatch`] and reporting tokens
//! with [`Scheduler::on_decode_token`].

mod policy;
mod pool;
mod request;

pub use policy::{SchedulePlanner, SchedulePolicy};
pub use pool::KvPool;
pub use request::Request;

use sglang_radix_cache::{KvIndex, RadixCache, Token};
use std::collections::HashMap;

/// Outcome of trying to admit one request (SGLang: `AddReqResult`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AddReqResult {
    /// Admitted; try the next request.
    Continue,
    /// Not enough KV room for this request's prompt plus its output budget.
    NoToken,
    /// Stopped for another reason, such as the per-batch prefill token limit.
    Other,
}

/// Tracks the token budgets of one prefill batch while requests are added
/// (SGLang: `PrefillAdder`, without chunked prefill for now).
#[derive(Debug)]
pub struct PrefillAdder {
    /// KV tokens left for prompts and reserved outputs.
    pub rem_total_tokens: usize,
    /// Prompt tokens left in this batch.
    pub rem_input_tokens: usize,
    pub can_run: Vec<Request>,
}

impl PrefillAdder {
    pub fn new(rem_total_tokens: usize, rem_input_tokens: usize) -> Self {
        Self {
            rem_total_tokens,
            rem_input_tokens,
            can_run: Vec::new(),
        }
    }

    /// Tries to admit `req`, whose prefix match must be current. On success
    /// the request's prefix is locked in `cache` so it cannot be evicted.
    pub fn add_one_req(
        &mut self,
        req: Request,
        cache: &mut RadixCache,
    ) -> Result<(), (Request, AddReqResult)> {
        let extend = req.extend_len();
        let needed = extend + req.max_new_tokens;
        if needed > self.rem_total_tokens {
            return Err((req, AddReqResult::NoToken));
        }
        // Always let the first request in, even if its prompt is larger than
        // the batch limit; SGLang would chunk it instead.
        if extend > self.rem_input_tokens && !self.can_run.is_empty() {
            return Err((req, AddReqResult::Other));
        }
        cache.inc_lock_ref(req.last_node);
        self.rem_total_tokens -= needed;
        self.rem_input_tokens = self.rem_input_tokens.saturating_sub(extend);
        self.can_run.push(req);
        Ok(())
    }
}

/// A request that has been prefilled or is decoding.
#[derive(Debug)]
pub struct RunningRequest {
    pub req: Request,
    /// KV slots for every token so far: cached prefix, prompt, then outputs.
    pub kv_indices: Vec<KvIndex>,
    pub output_ids: Vec<Token>,
}

impl RunningRequest {
    fn remaining_output_budget(&self) -> usize {
        self.req
            .max_new_tokens
            .saturating_sub(self.output_ids.len())
    }
}

/// One prefill batch handed to the model runner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefillBatch {
    /// Admitted request ids, in admission order.
    pub rids: Vec<u64>,
    /// Prompt tokens to compute in this batch (cached prefixes excluded).
    pub extend_tokens: usize,
    /// Prompt tokens served from the prefix cache.
    pub cached_tokens: usize,
}

#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    pub policy: SchedulePolicy,
    /// KV pool size in tokens.
    pub kv_capacity: usize,
    /// Prompt tokens allowed in one prefill batch.
    pub max_prefill_tokens: usize,
    pub page_size: usize,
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
    pub cache: RadixCache,
    pub pool: KvPool,
    waiting: Vec<Request>,
    running: HashMap<u64, RunningRequest>,
}

impl Scheduler {
    pub fn new(config: SchedulerConfig) -> Self {
        Self {
            planner: SchedulePlanner::new(config.policy),
            max_prefill_tokens: config.max_prefill_tokens,
            cache: RadixCache::new(config.page_size),
            pool: KvPool::new(config.kv_capacity),
            waiting: Vec::new(),
            running: HashMap::new(),
        }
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

    /// KV tokens that new requests may use: free slots plus evictable cache,
    /// minus the output budget still reserved by running requests.
    pub fn available_tokens(&self) -> usize {
        let reserved: usize = self
            .running
            .values()
            .map(|r| r.remaining_output_budget())
            .sum();
        (self.pool.available() + self.cache.evictable_size()).saturating_sub(reserved)
    }

    /// Picks the next prefill batch, or `None` if nothing can be admitted.
    pub fn get_next_batch(&mut self) -> Option<PrefillBatch> {
        if self.waiting.is_empty() {
            return None;
        }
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

        let mut adder = PrefillAdder::new(self.available_tokens(), self.max_prefill_tokens);
        let mut queue = waiting.into_iter();
        for req in queue.by_ref() {
            if let Err((req, _reason)) = adder.add_one_req(req, &mut self.cache) {
                self.waiting.push(req);
                break;
            }
        }
        self.waiting.extend(queue);
        if adder.can_run.is_empty() {
            return None;
        }

        let mut batch = PrefillBatch {
            rids: Vec::new(),
            extend_tokens: 0,
            cached_tokens: 0,
        };
        for req in adder.can_run {
            let extend = req.extend_len();
            let new_slots = self
                .alloc(extend)
                .expect("admission reserved room for the prompt");
            let mut kv_indices = req.prefix_indices.clone();
            kv_indices.extend(new_slots);
            batch.rids.push(req.rid);
            batch.extend_tokens += extend;
            batch.cached_tokens += req.prefix_len();
            self.running.insert(
                req.rid,
                RunningRequest {
                    req,
                    kv_indices,
                    output_ids: Vec::new(),
                },
            );
        }
        Some(batch)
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
