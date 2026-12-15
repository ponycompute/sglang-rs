//! EAGLE (1/2) speculative decoding with linear drafts (SGLang's `EAGLE`
//! algorithm with `--speculative-eagle-topk 1`).
//!
//! The draft head drafts from the target's final hidden states: its input
//! at position `i` is the token at `i + 1` and the target's hidden state at
//! `i` (the one that predicted that token). Each target pass hands its
//! hidden states to [`EagleDraft::record`]; proposing first feeds the head
//! every position it has not seen with real inputs, then runs one step per
//! draft on its own output hidden state, as SGLang's `draft_forward` does
//! for a single top-1 branch. Verification is the same lossless check as
//! for n-gram and draft-model drafts.
//!
//! The head keeps its own KV pool. Positions the target never computed
//! (a prefix-cache hit) have no hidden state; the head sees zeros there,
//! which only lowers acceptance. SGLang instead keeps draft KV in the
//! shared cache.

use std::collections::HashMap;

use sglang_model::{KvPool, Llama, Logits, RowInput};

#[derive(Default)]
struct EagleSeq {
    /// The token fed at each position whose KV the head holds (the token
    /// at `i + 1` for position `i`).
    inputs: Vec<u32>,
    slots: Vec<usize>,
    /// The target's hidden states for positions `0..known`, flattened.
    hidden: Vec<f32>,
}

pub(crate) struct EagleDraft {
    model: Llama,
    kv: KvPool,
    free: Vec<usize>,
    seqs: HashMap<u64, EagleSeq>,
    width: usize,
}

impl EagleDraft {
    pub fn new(model: Llama, capacity: usize) -> Self {
        let kv = model.new_kv_pool(capacity);
        let width = model.config().hidden_size;
        EagleDraft {
            model,
            kv,
            free: (0..capacity).rev().collect(),
            seqs: HashMap::new(),
            width,
        }
    }

    pub fn set_deterministic(&mut self, on: bool) {
        self.model.set_deterministic(on);
    }

    pub fn free(&mut self, rid: u64) {
        if let Some(s) = self.seqs.remove(&rid) {
            self.free.extend(s.slots);
        }
    }

    #[cfg(test)]
    pub fn used_slots(&self) -> usize {
        self.seqs.values().map(|s| s.slots.len()).sum()
    }

    /// Stores the target's hidden states for positions
    /// `start..start + n`; `data` holds at least `n` of them. Anything the
    /// request held from `start` on is replaced.
    pub fn record(&mut self, rid: u64, start: usize, n: usize, data: &[f32]) {
        let w = self.width;
        let seq = self.seqs.entry(rid).or_default();
        seq.hidden.resize(start * w, 0.0);
        seq.hidden.extend_from_slice(&data[..n * w]);
    }

    /// Up to `n` greedy drafts after each `history`, batched across
    /// requests. A request that cannot get draft slots gets no drafts.
    pub fn propose(&mut self, reqs: &[(u64, &[u32], usize)]) -> Result<Vec<Vec<u32>>, String> {
        let w = self.width;
        let mut out = vec![Vec::new(); reqs.len()];
        // (index, start position, tokens to feed, their hidden inputs)
        let mut active: Vec<(usize, usize, Vec<u32>, Vec<f32>)> = Vec::new();
        for (i, &(rid, history, n)) in reqs.iter().enumerate() {
            // Position `last` holds the newest token; the head reads the
            // token after each position it feeds, so it can feed up to
            // `last - 1`.
            if n == 0 || history.len() < 2 {
                continue;
            }
            let last = history.len() - 1;
            let seq = self.seqs.entry(rid).or_default();
            let common = seq
                .inputs
                .iter()
                .zip(&history[1..])
                .take_while(|(a, b)| a == b)
                .count()
                .min(last - 1);
            seq.inputs.truncate(common);
            let need = last + n - 1;
            if seq.slots.len() < need {
                let more = need - seq.slots.len();
                if self.free.len() < more {
                    continue;
                }
                let at = self.free.len() - more;
                seq.slots.extend(self.free.drain(at..).rev());
            }
            let toks = history[common + 1..=last].to_vec();
            let mut aux = vec![0.0; toks.len() * w];
            let have = seq.hidden.len().min(last * w);
            if have > common * w {
                aux[..have - common * w].copy_from_slice(&seq.hidden[common * w..have]);
            }
            seq.inputs.extend_from_slice(&toks);
            active.push((i, common, toks, aux));
        }
        let mut round = 0;
        while !active.is_empty() {
            let inputs: Vec<RowInput> = active
                .iter()
                .map(|(i, start, toks, _)| RowInput {
                    tokens: toks,
                    start: *start,
                    kv_indices: &self.seqs[&reqs[*i].0].slots[..start + toks.len()],
                    logits: Logits::Last,
                })
                .collect();
            let aux: Vec<f32> = active.iter().flat_map(|a| a.3.iter().copied()).collect();
            let (logits, hidden) = self
                .model
                .forward_eagle(&inputs, &aux, &mut self.kv)
                .map_err(|e| format!("EAGLE head: {e}"))?;
            let mut next = Vec::with_capacity(active.len());
            for (((i, start, toks, _), l), h) in active.into_iter().zip(logits).zip(hidden) {
                let t = argmax(&l);
                out[i].push(t);
                if round + 1 < reqs[i].2 {
                    next.push((i, start + toks.len(), vec![t], h[h.len() - w..].to_vec()));
                }
            }
            active = next;
            round += 1;
        }
        Ok(out)
    }
}

fn argmax(l: &[f32]) -> u32 {
    let mut best = 0;
    for (i, v) in l.iter().enumerate() {
        if *v > l[best] {
            best = i;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use sglang_model::ModelConfig;

    fn models() -> (Llama, Llama) {
        let cfg = ModelConfig::tiny(64);
        let target = Llama::random(&cfg, 3, &sglang_model::test_device()).unwrap();
        let mut ecfg = cfg.clone();
        ecfg.architectures = vec!["LlamaForCausalLMEagle".into()];
        ecfg.num_hidden_layers = 1;
        let head = Llama::random_eagle(&ecfg, 9, &target).unwrap();
        (target, head)
    }

    /// The drafts a head gives when run from scratch on one sequence.
    fn reference(head: &Llama, history: &[u32], hidden: &[f32], n: usize) -> Vec<u32> {
        let w = head.config().hidden_size;
        let mut kv = head.new_kv_pool(64);
        let last = history.len() - 1;
        let slots: Vec<usize> = (0..last + n).collect();
        let (l, h) = head
            .forward_eagle(
                &[RowInput {
                    tokens: &history[1..],
                    start: 0,
                    kv_indices: &slots[..last],
                    logits: Logits::Last,
                }],
                &hidden[..last * w],
                &mut kv,
            )
            .unwrap();
        let mut out = vec![argmax(&l[0])];
        let mut g = h[0][h[0].len() - w..].to_vec();
        for j in 1..n {
            let pos = last + j - 1;
            let (l, h) = head
                .forward_eagle(
                    &[RowInput {
                        tokens: &[out[j - 1]],
                        start: pos,
                        kv_indices: &slots[..pos + 1],
                        logits: Logits::Last,
                    }],
                    &g,
                    &mut kv,
                )
                .unwrap();
            out.push(argmax(&l[0]));
            g = h[0].clone();
        }
        out
    }

    fn target_hidden(target: &Llama, toks: &[u32]) -> Vec<f32> {
        let mut kv = target.new_kv_pool(64);
        let slots: Vec<usize> = (0..toks.len()).collect();
        let (_, h) = target
            .forward_with_hidden(
                &[RowInput {
                    tokens: toks,
                    start: 0,
                    kv_indices: &slots,
                    logits: Logits::None,
                }],
                &[],
                &mut kv,
            )
            .unwrap();
        h.into_iter().next().unwrap()
    }

    #[test]
    fn drafts_follow_the_head_and_catch_up_incrementally() {
        let (target, head) = models();
        let reference_head = models().1;
        let mut d = EagleDraft::new(head, 64);
        let prompt: Vec<u32> = vec![5, 6, 7, 8, 9];
        let ph = target_hidden(&target, &prompt);
        d.record(1, 0, prompt.len(), &ph);
        let mut history = prompt.clone();
        history.push(11); // sampled after the prompt
        let out = d.propose(&[(1, &history, 3)]).unwrap();
        assert_eq!(out[0], reference(&reference_head, &history, &ph, 3));

        // The target accepts one draft and adds a bonus token; it hands
        // over hidden states for the two new positions.
        let mut h2 = history.clone();
        h2.extend([out[0][0], 40]);
        let th = target_hidden(&target, &h2);
        let w = target.config().hidden_size;
        d.record(1, history.len() - 1, 2, &th[(history.len() - 1) * w..]);
        let again = d.propose(&[(1, &h2, 3)]).unwrap();
        assert_eq!(again[0], reference(&reference_head, &h2, &th, 3));
        assert_eq!(d.used_slots(), h2.len() - 1 + 2);
        d.free(1);
        assert_eq!(d.used_slots(), 0);
        assert_eq!(d.free.len(), 64);
    }

    #[test]
    fn missing_hidden_states_read_as_zeros_and_short_pools_give_no_drafts() {
        let (_, head) = models();
        let mut d = EagleDraft::new(head, 4);
        // No hidden states recorded (a prefix-cache hit): still drafts.
        let out = d.propose(&[(1, &[1, 2, 3], 2)]).unwrap();
        assert_eq!(out[0].len(), 2);
        // Not enough slots for a second, longer request.
        let out = d.propose(&[(2, &[1, 2, 3, 4], 3)]).unwrap();
        assert!(out[0].is_empty());
        // A one-token history has nothing to feed.
        assert!(d.propose(&[(3, &[1], 2)]).unwrap()[0].is_empty());
    }
}
