//! Draft-model speculative decoding (SGLang's `STANDALONE` speculative
//! algorithm): a smaller model with the same tokenizer proposes the next
//! tokens greedily, and the target model verifies them in one pass, exactly
//! as for n-gram drafts.
//!
//! The draft model keeps its own KV pool. Each request owns a list of draft
//! slots and the tokens whose KV they hold; before proposing, the draft
//! catches up on whatever the target accepted since the last step (the
//! longest common prefix is kept, the rest is recomputed).

use std::collections::HashMap;

use sglang_model::{KvPool, Llama, Logits, RowInput};

struct DraftSeq {
    /// Tokens whose KV is in `slots[..tokens.len()]`.
    tokens: Vec<u32>,
    slots: Vec<usize>,
}

pub(crate) struct DraftModel {
    model: Llama,
    kv: KvPool,
    free: Vec<usize>,
    seqs: HashMap<u64, DraftSeq>,
}

impl DraftModel {
    pub fn new(model: Llama, capacity: usize) -> Self {
        let kv = model.new_kv_pool(capacity);
        DraftModel {
            model,
            kv,
            // Pop from the end: lowest slots first.
            free: (0..capacity).rev().collect(),
            seqs: HashMap::new(),
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.model.config().vocab_size
    }

    pub fn set_deterministic(&mut self, on: bool) {
        self.model.set_deterministic(on);
    }

    /// Returns a request's draft slots to the pool.
    pub fn free(&mut self, rid: u64) {
        if let Some(s) = self.seqs.remove(&rid) {
            self.free.extend(s.slots);
        }
    }

    /// Slots in use, for tests.
    #[cfg(test)]
    pub fn used_slots(&self) -> usize {
        self.seqs.values().map(|s| s.slots.len()).sum()
    }

    /// Up to `n` greedy draft tokens after each `history`, batched across
    /// requests. A request that cannot get draft slots gets no drafts.
    pub fn propose(&mut self, reqs: &[(u64, &[u32], usize)]) -> Result<Vec<Vec<u32>>, String> {
        let mut out = vec![Vec::new(); reqs.len()];
        // (index, start position, tokens to feed)
        let mut active: Vec<(usize, usize, Vec<u32>)> = Vec::new();
        for (i, &(rid, history, n)) in reqs.iter().enumerate() {
            if n == 0 || history.is_empty() {
                continue;
            }
            let seq = self.seqs.entry(rid).or_insert_with(|| DraftSeq {
                tokens: Vec::new(),
                slots: Vec::new(),
            });
            let common = seq
                .tokens
                .iter()
                .zip(history)
                .take_while(|(a, b)| a == b)
                .count()
                // Feed at least one token to get the next logits.
                .min(history.len() - 1);
            seq.tokens.truncate(common);
            // Positions `0..history.len() + n - 1` are written this step.
            let need = history.len() + n - 1;
            if seq.slots.len() < need {
                let more = need - seq.slots.len();
                if self.free.len() < more {
                    continue;
                }
                let at = self.free.len() - more;
                seq.slots.extend(self.free.drain(at..).rev());
            }
            active.push((i, common, history[common..].to_vec()));
        }
        let mut round = 0;
        while !active.is_empty() {
            let inputs: Vec<RowInput> = active
                .iter()
                .map(|(i, start, toks)| {
                    let seq = &self.seqs[&reqs[*i].0];
                    RowInput {
                        tokens: toks,
                        start: *start,
                        kv_indices: &seq.slots[..start + toks.len()],
                        logits: Logits::Last,
                        tree: None,
                    }
                })
                .collect();
            let logits = self
                .model
                .forward(&inputs, &mut self.kv)
                .map_err(|e| format!("draft model: {e}"))?;
            let mut next = Vec::with_capacity(active.len());
            for ((i, start, toks), l) in active.into_iter().zip(logits) {
                let rid = reqs[i].0;
                let seq = self.seqs.get_mut(&rid).expect("draft sequence");
                seq.tokens.extend_from_slice(&toks);
                let t = argmax(&l);
                out[i].push(t);
                if round + 1 < reqs[i].2 {
                    next.push((i, start + toks.len(), vec![t]));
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

    fn greedy_continuation(model: &Llama, prompt: &[u32], n: usize) -> Vec<u32> {
        let mut kv = model.new_kv_pool(64);
        let mut toks = prompt.to_vec();
        for _ in 0..n {
            let slots: Vec<usize> = (0..toks.len()).collect();
            let l = model
                .forward(
                    &[RowInput {
                        tokens: &toks,
                        start: 0,
                        kv_indices: &slots,
                        logits: Logits::Last,
                        tree: None,
                    }],
                    &mut kv,
                )
                .unwrap();
            toks.push(argmax(&l[0]));
        }
        toks[prompt.len()..].to_vec()
    }

    #[test]
    fn drafts_are_the_draft_models_greedy_continuation_and_slots_are_reused() {
        let cfg = ModelConfig::tiny(64);
        let model = Llama::random(&cfg, 7, &sglang_model::test_device()).unwrap();
        let reference = Llama::random(&cfg, 7, &sglang_model::test_device()).unwrap();
        let mut dm = DraftModel::new(model, 64);
        let h1: Vec<u32> = vec![1, 2, 3, 4];
        let h2: Vec<u32> = vec![9, 8];
        let out = dm.propose(&[(1, &h1, 3), (2, &h2, 2)]).unwrap();
        assert_eq!(out[0], greedy_continuation(&reference, &h1, 3));
        assert_eq!(out[1], greedy_continuation(&reference, &h2, 2));
        // The target accepted one draft and a different bonus token: the
        // draft keeps the common prefix and recomputes the rest.
        let mut h1b = h1.clone();
        h1b.extend([out[0][0], 63]);
        let again = dm.propose(&[(1, &h1b, 3)]).unwrap();
        assert_eq!(again[0], greedy_continuation(&reference, &h1b, 3));
        assert_eq!(dm.used_slots(), h1b.len() + 2 + h2.len() + 1);
        dm.free(1);
        dm.free(2);
        assert_eq!(dm.used_slots(), 0);
        assert_eq!(dm.free.len(), 64);
    }

    #[test]
    fn requests_without_room_get_no_drafts() {
        let cfg = ModelConfig::tiny(64);
        let model = Llama::random(&cfg, 7, &sglang_model::test_device()).unwrap();
        let mut dm = DraftModel::new(model, 4);
        let h: Vec<u32> = vec![1, 2, 3, 4];
        let out = dm.propose(&[(1, &h, 3)]).unwrap();
        assert!(out[0].is_empty());
    }
}
