//! Ordering of the waiting queue, after SGLang's
//! `managers/schedule_policies/` (`policy.py`, `planner.py`, `rankers/`).

use sglang_radix_cache::RadixCache;
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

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
/// UniBoost re-matches this many requests at the head of the sorted queue
/// (SGLang: `UNIBOOST_MATCH_WINDOW_SIZE`).
pub const UNIBOOST_MATCH_WINDOW: usize = 64;
/// UniBoost's prefill cost per token in seconds (SGLang's default for
/// `SGLANG_UNIBOOST_ALPHA_US_PER_TOKEN`, 64 µs).
pub const UNIBOOST_DEFAULT_ALPHA_S_PER_TOKEN: f64 = 64e-6;

/// Scheduling policies (SGLang's `SchedulePolicy` enum).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SchedulePolicy {
    /// Longest prefix match: requests with the most cached tokens go first.
    Lpm,
    /// Depth-first walk of the prefix tree, heaviest subtrees first.
    DfsWeight,
    /// Highest response ratio next, with prefill tokens as the clock.
    Hrrn,
    /// Least uncached prefill work first, with optional aging.
    ShortestPrefillFirst,
    /// Tail-aware admission boosting of short prefills.
    UniBoost,
    /// First come, first served.
    Fcfs,
    /// Longest output first.
    Lof,
    /// A random order every pass.
    Random,
    /// Requests whose routing key is frequent among running requests first.
    RoutingKey,
}

impl SchedulePolicy {
    /// The names `--schedule-policy` accepts, in SGLang's order.
    pub const NAMES: &'static [&'static str] = &[
        "lpm",
        "dfs-weight",
        "hrrn",
        "shortest-prefill-first",
        "uniboost",
        "fcfs",
        "lof",
        "random",
        "routing-key",
    ];

    /// Whether the policy matches every waiting request against the cache
    /// before ranking (SGLang's `QueueMatch` plan).
    fn matches_queue(self) -> bool {
        matches!(
            self,
            Self::Lpm | Self::DfsWeight | Self::Hrrn | Self::ShortestPrefillFirst
        )
    }

    /// Whether the policy ranks as FCFS on a long queue.
    fn falls_back_to_fcfs(self) -> bool {
        matches!(self, Self::Lpm | Self::Hrrn)
    }
}

impl std::str::FromStr for SchedulePolicy {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        Ok(match s {
            "lpm" => Self::Lpm,
            "dfs-weight" => Self::DfsWeight,
            "hrrn" => Self::Hrrn,
            "shortest-prefill-first" => Self::ShortestPrefillFirst,
            "uniboost" => Self::UniBoost,
            "fcfs" => Self::Fcfs,
            "lof" => Self::Lof,
            "random" => Self::Random,
            "routing-key" => Self::RoutingKey,
            other => return Err(format!("Unknown schedule_policy: {other}")),
        })
    }
}

/// Knobs of the work-ranking policies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PolicyOptions {
    /// Shortest-prefill-first lowers a request's rank by this many tokens
    /// per prefill token processed while it waited (SGLang:
    /// `--shortest-prefill-aging-factor`).
    pub shortest_prefill_aging_factor: f64,
    /// UniBoost's decay rate per second (SGLang: `--uniboost-gamma`).
    pub uniboost_gamma: f64,
    /// UniBoost's prefill seconds per token.
    pub uniboost_alpha_s_per_token: f64,
    /// UniBoost clocks arrival by prefill tokens processed instead of wall
    /// time, so every rank agrees (SGLang: `uniboost_rank_invariant`).
    pub uniboost_rank_invariant: bool,
}

impl Default for PolicyOptions {
    fn default() -> Self {
        Self {
            shortest_prefill_aging_factor: 0.0,
            uniboost_gamma: 10.0,
            uniboost_alpha_s_per_token: UNIBOOST_DEFAULT_ALPHA_S_PER_TOKEN,
            uniboost_rank_invariant: false,
        }
    }
}

/// What a ranking pass sees besides the queue.
#[derive(Debug, Default, Clone, Copy)]
pub struct RankContext<'a> {
    /// Prefill tokens the scheduler has processed so far.
    pub processed_tokens: u64,
    /// How many running requests carry each routing key.
    pub running_routing_keys: Option<&'a HashMap<String, usize>>,
}

/// Ranks the waiting queue for one scheduling pass.
#[derive(Debug)]
pub struct SchedulePlanner {
    policy: SchedulePolicy,
    /// `Some(1)` sorts low priority values first, `Some(-1)` high values
    /// first, `None` ignores priority (SGLang: `priority_sign`).
    priority_sign: Option<i64>,
    options: PolicyOptions,
    rng: u64,
}

impl SchedulePlanner {
    pub fn new(policy: SchedulePolicy) -> Self {
        Self {
            policy,
            priority_sign: None,
            options: PolicyOptions::default(),
            rng: seed(),
        }
    }

    /// Ranks by request priority first, then by the policy.
    pub fn with_priority(policy: SchedulePolicy, low_values_first: bool) -> Self {
        Self {
            priority_sign: Some(if low_values_first { 1 } else { -1 }),
            ..Self::new(policy)
        }
    }

    /// Sets the policy knobs, checked as SGLang checks them.
    pub fn with_options(mut self, options: PolicyOptions) -> Result<Self, String> {
        let f = options.shortest_prefill_aging_factor;
        if !f.is_finite() || f < 0.0 {
            return Err(format!(
                "shortest_prefill_aging_factor must be finite and >= 0, got {f}"
            ));
        }
        if f != 0.0 && self.policy != SchedulePolicy::ShortestPrefillFirst {
            return Err(
                "shortest_prefill_aging_factor requires schedule_policy=shortest-prefill-first"
                    .into(),
            );
        }
        if self.policy == SchedulePolicy::UniBoost {
            let (g, a) = (options.uniboost_gamma, options.uniboost_alpha_s_per_token);
            if !(g.is_finite() && g > 0.0) {
                return Err(format!("uniboost_gamma must be finite and > 0, got {g}"));
            }
            if !(a.is_finite() && a > 0.0) {
                return Err(format!(
                    "SGLANG_UNIBOOST_ALPHA_US_PER_TOKEN must be finite and > 0, got {}",
                    a * 1e6
                ));
            }
            if !(g * a > 0.0 && ((g * a).ln() / g).is_finite()) {
                return Err(format!("uniboost_gamma={g} is too small for alpha={a}"));
            }
        }
        self.options = options;
        Ok(self)
    }

    /// Fixes the random policy's seed, for tests.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.rng = seed | 1;
        self
    }

    /// Sort key for priority: smaller is admitted first.
    fn prio(&self, r: &Request) -> i64 {
        self.priority_sign
            .map_or(0, |s| r.priority.saturating_mul(s))
    }

    pub fn policy(&self) -> SchedulePolicy {
        self.policy
    }

    /// Sorts `waiting` in admission order. Returns whether every request's
    /// prefix match against `cache` is now current; if not, the caller
    /// matches them before admitting.
    pub fn calc_priority(
        &mut self,
        waiting: &mut [Request],
        cache: &mut RadixCache,
        ctx: RankContext<'_>,
    ) -> bool {
        let policy = if self.policy.falls_back_to_fcfs()
            && waiting.len() > PREFIX_MATCH_MAX_QUEUE
            && !(self.policy == SchedulePolicy::Lpm && self.priority_sign.is_some())
        {
            SchedulePolicy::Fcfs
        } else {
            self.policy
        };
        match policy {
            SchedulePolicy::Lpm if self.priority_sign.is_some() => {
                // Priority first, then longest prefix within a priority, for
                // the first PREFIX_MATCH_MAX_QUEUE requests in priority order.
                waiting.sort_by_key(|r| (self.prio(r), r.arrival));
                let head = waiting.len().min(PREFIX_MATCH_MAX_QUEUE);
                let deprioritized = compute_prefix_matches(&mut waiting[..head], cache, None);
                waiting[..head].sort_by_key(|r| {
                    (
                        self.prio(r),
                        deprioritized.contains(&r.rid),
                        usize::MAX - r.prefix_len(),
                    )
                });
                return head == waiting.len();
            }
            SchedulePolicy::Lpm => rank_lpm(waiting, cache),
            SchedulePolicy::DfsWeight => {
                compute_prefix_matches(waiting, cache, None);
                let nodes: Vec<_> = waiting.iter().map(|r| r.last_node).collect();
                let order = cache.dfs_weight_order(&nodes);
                permute(waiting, &order);
            }
            SchedulePolicy::Hrrn => {
                let deprioritized = compute_prefix_matches(waiting, cache, None);
                let now = ctx.processed_tokens;
                let key = |r: &Request| -> (f64, u64) {
                    if deprioritized.contains(&r.rid) {
                        return (f64::INFINITY, r.rid);
                    }
                    let uncached = r.origin_input_len.saturating_sub(r.prefix_len());
                    if uncached == 0 {
                        return (f64::NEG_INFINITY, r.rid);
                    }
                    let waited = now.saturating_sub(r.arrival_processed_tokens);
                    (-(waited as f64 / uncached as f64), r.rid)
                };
                waiting.sort_by(|a, b| cmp_f64_key(key(a), key(b)));
            }
            SchedulePolicy::ShortestPrefillFirst => {
                let aging = self.options.shortest_prefill_aging_factor;
                let leader = |r: &Request| (self.prio(r), prefill_work(r) as f64);
                let deprioritized = compute_prefix_matches(waiting, cache, Some(&leader));
                let now = ctx.processed_tokens;
                waiting.sort_by(|a, b| {
                    let rank = |r: &Request| {
                        let waited = now.saturating_sub(r.arrival_processed_tokens);
                        prefill_work(r) as f64 - aging * waited as f64
                    };
                    self.prio(a)
                        .cmp(&self.prio(b))
                        .then(
                            deprioritized
                                .contains(&a.rid)
                                .cmp(&deprioritized.contains(&b.rid)),
                        )
                        .then(rank(a).total_cmp(&rank(b)))
                        .then(a.arrival.cmp(&b.arrival))
                });
            }
            SchedulePolicy::UniBoost => {
                // Rank all, then match and dedup the head window and rank it
                // again; its deprioritized requests move to the end.
                for r in waiting.iter_mut() {
                    r.set_match(
                        cache.match_prefix_in(r.extra_key.as_deref(), r.prefix_match_key()),
                    );
                }
                let o = self.options;
                let rank = |r: &Request| uniboost_rank(&o, r, prefill_work(r));
                waiting.sort_by(|a, b| rank(a).total_cmp(&rank(b)));
                let head = waiting.len().min(UNIBOOST_MATCH_WINDOW);
                let leader = |r: &Request| (0, rank(r));
                let deprioritized =
                    compute_prefix_matches(&mut waiting[..head], cache, Some(&leader));
                waiting[..head].sort_by(|a, b| {
                    deprioritized
                        .contains(&a.rid)
                        .cmp(&deprioritized.contains(&b.rid))
                        .then(rank(a).total_cmp(&rank(b)))
                });
                let moved = waiting[..head]
                    .iter()
                    .filter(|r| deprioritized.contains(&r.rid))
                    .count();
                waiting[head - moved..].rotate_left(moved);
            }
            SchedulePolicy::Fcfs => {
                waiting.sort_by_key(|r| (self.prio(r), r.arrival));
            }
            SchedulePolicy::Lof => {
                waiting.sort_by_key(|r| (self.prio(r), std::cmp::Reverse(r.max_new_tokens)));
            }
            SchedulePolicy::Random => {
                for i in (1..waiting.len()).rev() {
                    let j = (self.next_rand() % (i as u64 + 1)) as usize;
                    waiting.swap(i, j);
                }
            }
            SchedulePolicy::RoutingKey => {
                let Some(counts) = ctx.running_routing_keys.filter(|c| !c.is_empty()) else {
                    return false;
                };
                waiting.sort_by(|a, b| {
                    let key = |r: &Request| match r.routing_key.as_deref() {
                        Some(k) if counts.contains_key(k) => {
                            (0, std::cmp::Reverse(counts[k]), k.to_string())
                        }
                        k => (1, std::cmp::Reverse(0), k.unwrap_or("").to_string()),
                    };
                    key(a).cmp(&key(b))
                });
            }
        }
        policy.matches_queue() || policy == SchedulePolicy::UniBoost
    }

    fn next_rand(&mut self) -> u64 {
        // xorshift64*
        let mut x = self.rng;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
}

fn seed() -> u64 {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    t | 1
}

/// Reorders `v` so that `v[i]` becomes the old `v[order[i]]`.
fn permute(v: &mut [Request], order: &[usize]) {
    let mut taken: Vec<Option<Request>> = v.iter().cloned().map(Some).collect();
    for (slot, &i) in v.iter_mut().zip(order) {
        *slot = taken[i].take().expect("order is a permutation");
    }
}

fn cmp_f64_key(a: (f64, u64), b: (f64, u64)) -> Ordering {
    a.0.total_cmp(&b.0).then(a.1.cmp(&b.1))
}

/// Uncached prompt and output tokens of `r`, at least 1 (SGLang: `prefill_work`).
/// LPM order: longest cached prefix first; requests whose shared prefix
/// another one in the batch computes go last. Matches every request.
pub fn rank_lpm(waiting: &mut [Request], cache: &mut RadixCache) {
    let deprioritized = compute_prefix_matches(waiting, cache, None);
    // Stable sort keeps arrival order among equal keys.
    waiting.sort_by_key(|r| {
        if deprioritized.contains(&r.rid) {
            (1, 0)
        } else {
            (0, usize::MAX - r.prefix_len())
        }
    });
}

pub fn prefill_work(r: &Request) -> usize {
    r.input_ids.len().saturating_sub(r.prefix_len()).max(1)
}

/// UniBoost's admission rank in seconds, `arrival - b(alpha * work)` with
/// `b(w) = ln(1 / (1 - e^(-gamma w))) / gamma`; lower is admitted first.
/// The boost decays to 0 for long work, so long requests keep their FCFS
/// place and are never starved.
pub fn uniboost_rank(o: &PolicyOptions, r: &Request, work: usize) -> f64 {
    let arrival = if o.uniboost_rank_invariant {
        o.uniboost_alpha_s_per_token * r.arrival_processed_tokens as f64
    } else {
        r.wait_entry_secs
    };
    let gw = o.uniboost_gamma * o.uniboost_alpha_s_per_token * work.max(1) as f64;
    arrival + (-(-gw).exp_m1()).ln() / o.uniboost_gamma
}

/// A key that picks which of the requests sharing an uncached prefix runs
/// first; smaller wins.
type LeaderKey<'a> = &'a dyn Fn(&Request) -> (i64, f64);

/// Matches every waiting request against the cache and returns the ids of
/// requests to push back because another waiting request shares their
/// prefix. Uses a throwaway radix tree of the queue itself, as SGLang does.
/// Of the requests sharing a prefix, the first by `leader` (or by queue
/// order) runs.
fn compute_prefix_matches(
    waiting: &mut [Request],
    cache: &mut RadixCache,
    leader: Option<LeaderKey<'_>>,
) -> HashSet<u64> {
    let mut candidates = Vec::new();
    for (i, r) in waiting.iter_mut().enumerate() {
        r.set_match(cache.match_prefix_in(r.extra_key.as_deref(), r.prefix_match_key()));
        if r.prefix_len() <= IN_BATCH_CHECK_THRESHOLD {
            candidates.push(i);
        }
    }
    if let Some(key) = leader {
        candidates.sort_by(|&a, &b| {
            let (ka, kb) = (key(&waiting[a]), key(&waiting[b]));
            ka.0.cmp(&kb.0).then(ka.1.total_cmp(&kb.1))
        });
    }
    let mut in_queue = RadixCache::new(1);
    let mut deprioritized = HashSet::new();
    for i in candidates {
        let r = &waiting[i];
        let ns = r.extra_key.as_deref();
        let shared = in_queue
            .match_prefix_in(ns, r.prefix_match_key())
            .prefix_len();
        if shared >= IN_BATCH_DEPRIORITIZE_THRESHOLD {
            deprioritized.insert(r.rid);
        } else {
            // Values are unused in the throwaway tree.
            let dummy = vec![0; r.input_ids.len()];
            in_queue.insert_in(ns, &r.input_ids, &dummy, 0);
        }
    }
    deprioritized
}
