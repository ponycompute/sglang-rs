//! Ordering of the waiting queue, after SGLang's
//! `managers/schedule_policies/` (`policy.py`, `planner.py`, `rankers/`).

use sglang_radix_cache::RadixCache;
use std::collections::HashSet;

use crate::request::Request;

/// Waiting queues longer than this skip prefix matching and fall back to
/// FCFS, so ranking stays cheap under load (SGLang: `WAITING_QUEUE_PREFIX_MATCH_MAX`).
pub const PREFIX_MATCH_MAX_QUEUE: usize = 128;
/// Requests with at most this many cached tokens are checked for prefixes
/// shared with requests ahead of them in the queue
/// (SGLang: `IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD`).
pub const IN_BATCH_CHECK_THRESHOLD: usize = 32;
/// A checked request sharing at least this many tokens with an earlier
/// waiting request is pushed back, so the earlier one fills the cache first
/// (SGLang: `IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD`).
pub const IN_BATCH_DEPRIORITIZE_THRESHOLD: usize = 32;

/// Scheduling policies. A subset of SGLang's `SchedulePolicy` enum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SchedulePolicy {
    /// Longest prefix match: requests with the most cached tokens go first.
    Lpm,
    /// First come, first served.
    Fcfs,
    /// Longest output first.
    Lof,
}

impl std::str::FromStr for SchedulePolicy {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "lpm" => Ok(Self::Lpm),
            "fcfs" => Ok(Self::Fcfs),
            "lof" => Ok(Self::Lof),
            other => Err(format!("unknown schedule policy: {other}")),
        }
    }
}

/// Ranks the waiting queue for one scheduling pass.
#[derive(Debug)]
pub struct SchedulePlanner {
    policy: SchedulePolicy,
}

impl SchedulePlanner {
    pub fn new(policy: SchedulePolicy) -> Self {
        Self { policy }
    }

    pub fn policy(&self) -> SchedulePolicy {
        self.policy
    }

    /// Sorts `waiting` in admission order. For LPM this also refreshes each
    /// request's matched prefix against `cache`.
    pub fn calc_priority(&self, waiting: &mut [Request], cache: &mut RadixCache) {
        match self.policy {
            SchedulePolicy::Lpm if waiting.len() <= PREFIX_MATCH_MAX_QUEUE => {
                let deprioritized = compute_prefix_matches(waiting, cache);
                // Stable sort keeps arrival order among equal keys.
                waiting.sort_by_key(|r| {
                    if deprioritized.contains(&r.rid) {
                        (1, 0)
                    } else {
                        (0, usize::MAX - r.prefix_len())
                    }
                });
            }
            SchedulePolicy::Lpm | SchedulePolicy::Fcfs => {
                waiting.sort_by_key(|r| r.arrival);
            }
            SchedulePolicy::Lof => {
                waiting.sort_by_key(|r| std::cmp::Reverse(r.max_new_tokens));
            }
        }
    }
}

/// Matches every waiting request against the cache and returns the ids of
/// requests to push back because an earlier waiting request shares their
/// prefix. Uses a throwaway radix tree of the queue itself, as SGLang does.
fn compute_prefix_matches(waiting: &mut [Request], cache: &mut RadixCache) -> HashSet<u64> {
    let mut in_queue = RadixCache::new(1);
    let mut deprioritized = HashSet::new();
    for r in waiting.iter_mut() {
        r.set_match(cache.match_prefix(&r.input_ids));
        if r.prefix_len() <= IN_BATCH_CHECK_THRESHOLD {
            let shared = in_queue.match_prefix(&r.input_ids).prefix_len();
            if shared >= IN_BATCH_DEPRIORITIZE_THRESHOLD {
                deprioritized.insert(r.rid);
            } else {
                // Values are unused in the throwaway tree.
                let dummy = vec![0; r.input_ids.len()];
                in_queue.insert(&r.input_ids, &dummy);
            }
        }
    }
    deprioritized
}
