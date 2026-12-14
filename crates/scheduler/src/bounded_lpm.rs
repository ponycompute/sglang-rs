//! Bounded LPM (SGLang's `schedule_policies/bounded_lpm.py` and
//! `lpm_opportunity.py`): on a long LPM queue, admission ranks and admits
//! from a fixed batch at the queue's head instead of falling back to FCFS,
//! when the queue shows enough long shared prefixes that FCFS would evict
//! before reuse.

use std::collections::{HashMap, HashSet};

use sglang_radix_cache::Token;

use crate::request::Request;

/// Requests in a bounded batch (SGLang's `BOUNDED_LPM_WINDOW_SIZE`).
pub const BOUNDED_LPM_WINDOW_SIZE: usize = 64;
/// Leading tokens two requests must share to count as a reuse pair.
pub const PREFIX_TOKENS: usize = 4096;
/// Scheduling passes between gate checks.
pub const RECHECK_PASSES: u64 = 32;

/// What [`competition_opportunity`] found.
#[derive(Debug, Clone, PartialEq)]
pub struct Opportunity {
    pub allowed: bool,
    pub risk_tokens: usize,
}

/// Queue-only interference proxy (SGLang's `competition_opportunity`):
/// counts the prefix tokens of long-prefix reuse pairs whose intervening
/// unique input working set, the target prefix included, exceeds the KV
/// capacity. Bounded LPM is worth it when that risk reaches 1.5x capacity.
/// `requests` are (tokens, cache namespace) pairs in queue order.
pub fn competition_opportunity(
    requests: &[(&[Token], Option<&str>)],
    capacity: usize,
) -> Opportunity {
    let none = Opportunity {
        allowed: false,
        risk_tokens: 0,
    };
    if capacity == 0 || requests.len() > BOUNDED_LPM_WINDOW_SIZE {
        return none;
    }
    let seq = |i: usize| requests[i].0;
    let ns = |i: usize| requests[i].1;
    // Groups by namespace and the first PREFIX_TOKENS tokens, in queue
    // order of first appearance.
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut group_of: HashMap<(Option<&str>, &[Token]), usize> = HashMap::new();
    for (i, (tokens, n)) in requests.iter().enumerate() {
        if tokens.len() >= PREFIX_TOKENS {
            let key = (*n, &tokens[..PREFIX_TOKENS]);
            let g = *group_of.entry(key).or_insert_with(|| {
                groups.push(Vec::new());
                groups.len() - 1
            });
            groups[g].push(i);
        }
    }
    let mut lcp: HashMap<(usize, usize), usize> = HashMap::new();
    let mut common = |a: usize, b: usize, known: usize| -> usize {
        let key = (a.min(b), a.max(b));
        *lcp.entry(key).or_insert_with(|| {
            let (x, y) = (seq(a), seq(b));
            let limit = x.len().min(y.len());
            let mut i = known.min(limit);
            while i < limit && x[i] == y[i] {
                i += 1;
            }
            i
        })
    };
    let mut risk = 0usize;
    for positions in &groups {
        for w in positions.windows(2) {
            let (left, right) = (w[0], w[1]);
            let prefix = common(left, right, PREFIX_TOKENS);
            // Requests between the pair, by namespace (first-seen order).
            let mut between: Vec<(Option<&str>, Vec<usize>)> = Vec::new();
            for i in left + 1..right {
                match between.iter_mut().find(|(n, _)| *n == ns(i)) {
                    Some((_, v)) => v.push(i),
                    None => between.push((ns(i), vec![i])),
                }
            }
            let mut footprint = 0usize;
            for (_, idx) in &between {
                let mut ordered = idx.clone();
                ordered.sort_by(|a, b| seq(*a).cmp(seq(*b)));
                footprint += seq(ordered[0]).len();
                for p in ordered.windows(2) {
                    footprint += seq(p[1]).len() - common(p[0], p[1], 0);
                }
            }
            let overlap = between
                .iter()
                .find(|(n, _)| *n == ns(left))
                .map(|(_, v)| {
                    v.iter()
                        .map(|&v| prefix.min(common(left, v, 0)))
                        .max()
                        .unwrap_or(0)
                })
                .unwrap_or(0);
            let working_set = footprint + prefix - overlap;
            if working_set > capacity {
                risk += prefix;
            }
        }
    }
    Opportunity {
        allowed: 2 * risk >= 3 * capacity,
        risk_tokens: risk,
    }
}

/// Admission state on a long LPM queue (SGLang's `BoundedLpmAdmission`):
/// the fixed batch admission takes from, and the one fallback batch behind
/// it once a member was skipped. Requests are held by rid.
#[derive(Debug, Default)]
pub struct BoundedLpm {
    long_queue_len: usize,
    gate_calls: u64,
    pub active: bool,
    pub members: Vec<u64>,
    next_members: Vec<u64>,
    next_selected: bool,
    skipped: HashSet<u64>,
}

impl BoundedLpm {
    /// Engages only on a queue longer than `long_queue_len`.
    pub fn new(long_queue_len: usize) -> Self {
        Self {
            long_queue_len,
            ..Self::default()
        }
    }

    /// Prunes departed members and picks the next batch. `gate_open` is
    /// false for caches the gate was not measured on. Returns whether the
    /// state changed.
    pub fn refresh(&mut self, waiting: &[Request], capacity: usize, gate_open: bool) -> bool {
        let was_active = self.active;
        if !was_active && waiting.len() <= self.long_queue_len {
            return false;
        }
        if was_active {
            let live: HashSet<u64> = waiting.iter().map(|r| r.rid).collect();
            self.members.retain(|r| live.contains(r));
            self.next_members.retain(|r| live.contains(r));
        }
        if self.members.is_empty() {
            self.members = std::mem::take(&mut self.next_members);
            self.next_selected = false;
            if self.members.is_empty()
                && waiting.len() > self.long_queue_len
                && self.should_start_batch(waiting, capacity, gate_open)
            {
                self.members = waiting
                    .iter()
                    .take(BOUNDED_LPM_WINDOW_SIZE)
                    .map(|r| r.rid)
                    .collect();
            }
        }
        // Committed batches finish even after the queue shrinks back.
        self.active = !self.members.is_empty();
        self.active != was_active
    }

    fn should_start_batch(
        &mut self,
        waiting: &[Request],
        capacity: usize,
        gate_open: bool,
    ) -> bool {
        self.gate_calls += 1;
        if (self.gate_calls - 1) % RECHECK_PASSES != 0 || !gate_open {
            return false;
        }
        let window: Vec<(&[Token], Option<&str>)> = waiting
            .iter()
            .take(BOUNDED_LPM_WINDOW_SIZE)
            .map(|r| (r.input_ids.as_slice(), r.extra_key.as_deref()))
            .collect();
        competition_opportunity(&window, capacity).allowed
    }

    /// Clears the skips of the last pass.
    pub fn reset_skipped(&mut self) {
        self.skipped.clear();
    }

    /// Records a current member skipped for a temporary prerequisite.
    pub fn mark_skipped(&mut self, rid: u64) {
        if self.active && self.members.contains(&rid) {
            self.skipped.insert(rid);
        }
    }

    /// Whether the fallback batch may be tried this pass.
    pub fn any_skipped(&self) -> bool {
        !self.skipped.is_empty()
    }

    /// The fallback batch: once per epoch, the first requests outside the
    /// current batch in queue order.
    pub fn next_batch(&mut self, waiting_rids: &[u64]) -> Vec<u64> {
        if !self.next_selected {
            let members: HashSet<u64> = self.members.iter().copied().collect();
            self.next_members = waiting_rids
                .iter()
                .copied()
                .filter(|r| !members.contains(r))
                .take(BOUNDED_LPM_WINDOW_SIZE)
                .collect();
            self.next_selected = true;
        }
        self.next_members.clone()
    }

    /// Retires admitted (or departed) requests; never refills a batch
    /// within an epoch.
    pub fn retire(&mut self, rid: u64) {
        self.members.retain(|r| *r != rid);
        self.next_members.retain(|r| *r != rid);
        self.skipped.remove(&rid);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seq(head: Token, len: usize, tail: Token) -> Vec<Token> {
        let mut v = vec![head; PREFIX_TOKENS];
        v.extend(std::iter::repeat_n(tail, len));
        v
    }

    #[test]
    fn opportunity_counts_threatened_pairs() {
        // Two requests sharing a 4096+ prefix with a large unrelated one
        // between them: the prefix would be evicted under FCFS.
        let a = seq(1, 100, 2);
        let mid: Vec<Token> = (0..9000).map(|t| 100_000 + t).collect();
        let b = seq(1, 100, 3);
        let reqs = vec![
            (a.as_slice(), None),
            (mid.as_slice(), None),
            (b.as_slice(), None),
        ];
        let o = competition_opportunity(&reqs, 5000);
        // Working set: 9000 + prefix 4096 > 5000, risk = prefix.
        assert_eq!(o.risk_tokens, PREFIX_TOKENS);
        assert!(o.allowed == (2 * PREFIX_TOKENS >= 3 * 5000));
        let o = competition_opportunity(&reqs, 2000);
        assert!(o.allowed);
        // Enough room for both: no risk.
        assert_eq!(competition_opportunity(&reqs, 20_000).risk_tokens, 0);
        // Another namespace shares nothing.
        let reqs = vec![
            (a.as_slice(), None),
            (mid.as_slice(), None),
            (b.as_slice(), Some("x")),
        ];
        assert_eq!(competition_opportunity(&reqs, 2000).risk_tokens, 0);
    }

    #[test]
    fn intervening_requests_sharing_a_prefix_count_once() {
        let a = seq(1, 10, 2);
        let m1 = seq(7, 10, 8);
        let m2 = seq(7, 10, 9);
        let b = seq(1, 10, 3);
        let reqs = vec![
            (a.as_slice(), None),
            (m1.as_slice(), None),
            (m2.as_slice(), None),
            (b.as_slice(), None),
        ];
        // m1 and m2 share 4096 + 0 tokens: footprint 4106 + 10.
        let cap = 4106 + 10 + PREFIX_TOKENS - 1;
        assert_eq!(
            competition_opportunity(&reqs, cap).risk_tokens,
            PREFIX_TOKENS
        );
        assert_eq!(competition_opportunity(&reqs, cap + 1).risk_tokens, 0);
    }
}
