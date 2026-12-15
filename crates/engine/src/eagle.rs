//! EAGLE (1/2) speculative decoding (SGLang's `EAGLE` algorithm): linear
//! drafts with `--speculative-eagle-topk 1`, token trees above that.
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
//! With `topk > 1` the head grows a tree as SGLang's `draft_forward` does:
//! the root's `topk` likeliest tokens start `topk` branches; each later
//! step runs every branch, scores its `topk` children by the product of
//! the probabilities along the path (`select_top_k_tokens`), and keeps the
//! `topk` best of those `topk * topk` as the next branches. The tree sent
//! to verification is the `num_draft_tokens` best of every candidate seen
//! (`organize_draft_results`), in the order they were drafted. Branches
//! write their KV into scratch slots of the head's pool, freed after
//! drafting.
//!
//! The head keeps its own KV pool. Positions the target never computed
//! (a prefix-cache hit) have no hidden state; the head sees zeros there,
//! which only lowers acceptance. SGLang instead keeps draft KV in the
//! shared cache.
//!
//! Requests with images or videos: as SGLang's `LlamaForCausalLMEagle3`,
//! an EAGLE3 head reads the target's input embeddings at image and video
//! positions (`forward_batch.mm_input_embeds`, shifted one position as the
//! tokens are) and, when its own config has an `mrope_section`, the
//! request's M-RoPE positions (`forward_batch.mrope_positions`); later
//! positions sit at `index + delta` on every axis. An EAGLE (1/2) head
//! (`LlamaForCausalLMEagle`, `Qwen2ForCausalLMEagle`) embeds the token ids,
//! which at those positions are the placeholder token (SGLang writes the
//! placeholder ids back over the pad values before the draft runs), with
//! plain positions.

use std::collections::HashMap;

use sglang_model::{KvPool, Llama, Logits, RowInput, RowMm};

/// What an EAGLE head reads of a request with images or videos (the
/// runner's per-request state).
pub(crate) trait DraftMedia {
    /// The M-RoPE position of sequence position `p`.
    fn position(&self, p: usize) -> [u32; 3];
    /// The target's input embeddings at the image and video positions in
    /// `s..e`, as runs (offset from `s`, rows).
    fn embeds(&self, s: usize, e: usize) -> Vec<(usize, &[f32])>;
}

/// The multimodal part of a fed row of `n` tokens at positions `start..`:
/// M-RoPE positions when the head uses them and, for real (not drafted)
/// tokens of a head that reads them, the target's input embeddings of the
/// tokens fed, those at `start + 1..` (the head reads the token after each
/// position).
type FeedMm<'m> = (Option<Vec<[u32; 3]>>, Vec<(usize, &'m [f32])>);

fn feed_mm<'m>(
    (mrope, embeds): (bool, bool),
    media: Option<&'m dyn DraftMedia>,
    start: usize,
    n: usize,
    real: bool,
) -> FeedMm<'m> {
    let Some(m) = media else {
        return (None, Vec::new());
    };
    let pos = mrope.then(|| (start..start + n).map(|p| m.position(p)).collect());
    let runs = if embeds && real {
        m.embeds(start + 1, start + 1 + n)
    } else {
        Vec::new()
    };
    (pos, runs)
}

fn row_mms<'a>(feeds: &'a [FeedMm<'a>]) -> Vec<RowMm<'a>> {
    feeds
        .iter()
        .map(|(p, e)| RowMm {
            positions: p.as_deref(),
            embeds: e.clone(),
        })
        .collect()
}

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
    /// Floats per position of the recorded target states (the head's
    /// `eagle_input_width`).
    width: usize,
    /// Floats per position of the head's own output hidden states.
    out_width: usize,
    /// With images or videos: whether the head takes M-RoPE positions and
    /// the target's input embeddings (both: an EAGLE3 head; positions only
    /// when its config has an `mrope_section`).
    media: (bool, bool),
}

impl EagleDraft {
    pub fn new(model: Llama, capacity: usize) -> Self {
        let kv = model.new_kv_pool(capacity);
        let width = model.eagle_input_width();
        let out_width = model.config().hidden_size;
        let e3 = model.is_eagle3();
        EagleDraft {
            media: (e3 && model.uses_mrope(), e3),
            model,
            kv,
            free: (0..capacity).rev().collect(),
            seqs: HashMap::new(),
            width,
            out_width,
        }
    }

    /// Whether the head reads the target's input embeddings at image and
    /// video positions.
    pub fn reads_media_embeds(&self) -> bool {
        self.media.1
    }

    pub fn set_deterministic(&mut self, on: bool) {
        self.model.set_deterministic(on);
    }

    /// The head's `k` likeliest tokens as target token ids (an EAGLE3
    /// head's logits are over its own vocabulary).
    fn top_k_tokens(&self, logits: &[f32], k: usize) -> Vec<(f32, u32)> {
        top_k(&softmax(logits), k)
            .into_iter()
            .map(|(p, t)| (p, self.model.draft_token(t)))
            .collect()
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
    #[cfg(test)]
    pub fn propose(&mut self, reqs: &[(u64, &[u32], usize)]) -> Result<Vec<Vec<u32>>, String> {
        self.propose_with(reqs, &[])
    }

    /// [`propose`](Self::propose) with each request's images and videos
    /// (`media[i]` for `reqs[i]`; missing entries are text).
    pub fn propose_with(
        &mut self,
        reqs: &[(u64, &[u32], usize)],
        media: &[Option<&dyn DraftMedia>],
    ) -> Result<Vec<Vec<u32>>, String> {
        let media_of = |i: usize| media.get(i).copied().flatten();
        let (w, ow) = (self.width, self.out_width);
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
                    tree: None,
                })
                .collect();
            let aux: Vec<f32> = active.iter().flat_map(|a| a.3.iter().copied()).collect();
            let feeds: Vec<FeedMm> = active
                .iter()
                .map(|(i, start, toks, _)| {
                    feed_mm(self.media, media_of(*i), *start, toks.len(), round == 0)
                })
                .collect();
            let (logits, hidden) = self
                .model
                .forward_eagle_mm(&inputs, &aux, &row_mms(&feeds), &mut self.kv)
                .map_err(|e| format!("EAGLE head: {e}"))?;
            let mut next = Vec::with_capacity(active.len());
            for (((i, start, toks, _), l), h) in active.into_iter().zip(logits).zip(hidden) {
                let t = self.model.draft_token(argmax(&l));
                out[i].push(t);
                if round + 1 < reqs[i].2 {
                    next.push((i, start + toks.len(), vec![t], h[h.len() - ow..].to_vec()));
                }
            }
            active = next;
            round += 1;
        }
        Ok(out)
    }
}

/// A token tree from [`EagleDraft::propose_tree`]: the drafted tokens and
/// each one's parent, an index into `[root] + tokens` (0 is the root, the
/// token being verified).
pub(crate) type DraftTree = (Vec<u32>, Vec<usize>);

/// The bookkeeping of one request's tree draft, apart from the model
/// (SGLang's `select_top_k_tokens` and `organize_draft_results`): every
/// candidate as (score, token, parent candidate), and the branches still
/// growing as (candidate, score).
#[derive(Default)]
pub(crate) struct Growth {
    cands: Vec<(f32, u32, Option<usize>)>,
    beams: Vec<(usize, f32)>,
}

impl Growth {
    /// The root's `topk` likeliest tokens, best first, start the branches.
    pub fn first(&mut self, top: &[(f32, u32)]) {
        for &(p, t) in top {
            self.beams.push((self.cands.len(), p));
            self.cands.push((p, t, None));
        }
    }

    /// Every branch's `topk` likeliest next tokens, in branch order. All
    /// `topk * topk` children become candidates, scored by the path's
    /// probability; the `topk` best become the branches. Returns, for each
    /// new branch, the index of the branch it grew from.
    pub fn step(&mut self, tops: &[Vec<(f32, u32)>], topk: usize) -> Vec<usize> {
        let mut kids = Vec::new();
        for (bi, (&(cand, score), top)) in self.beams.iter().zip(tops).enumerate() {
            for &(p, t) in top {
                kids.push((score * p, self.cands.len(), bi));
                self.cands.push((score * p, t, Some(cand)));
            }
        }
        kids.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        kids.truncate(topk);
        self.beams = kids.iter().map(|&(s, c, _)| (c, s)).collect();
        kids.iter().map(|k| k.2).collect()
    }

    /// The token of each growing branch.
    pub fn tokens(&self) -> Vec<u32> {
        self.beams.iter().map(|&(c, _)| self.cands[c].1).collect()
    }

    /// The `n` best candidates as a tree, in drafting order. A child never
    /// outscores its parent, so the parent is kept too, except on a tie at
    /// the cut; such a child is dropped (SGLang's tree builder leaves it
    /// unreachable).
    pub fn tree(&self, n: usize) -> DraftTree {
        let c = &self.cands;
        let mut best: Vec<usize> = (0..c.len()).collect();
        best.sort_by(|&a, &b| c[b].0.total_cmp(&c[a].0).then(a.cmp(&b)));
        best.truncate(n);
        best.sort_unstable();
        let mut at = vec![0usize; c.len()];
        let (mut toks, mut parents) = (Vec::new(), Vec::new());
        for &ci in &best {
            let parent = match c[ci].2 {
                None => 0,
                Some(p) if at[p] > 0 => at[p],
                Some(_) => continue,
            };
            toks.push(c[ci].1);
            parents.push(parent);
            at[ci] = toks.len();
        }
        (toks, parents)
    }
}

/// What a growing branch needs to be fed to the head.
struct Feed {
    req: usize,
    /// The head's output hidden state that predicted the branch's token.
    hidden: Vec<f32>,
    /// Scratch slots holding the KV of the branch's fed ancestors.
    chain: Vec<usize>,
}

impl EagleDraft {
    /// Token trees of up to `reqs[i].2` drafts after each history, grown
    /// `steps` levels deep with `topk` branches, with each request's images
    /// and videos (`media[i]`, as in [`propose_with`](Self::propose_with)).
    /// A request that cannot get draft slots gets no drafts.
    pub fn propose_tree_with(
        &mut self,
        reqs: &[(u64, &[u32], usize)],
        media: &[Option<&dyn DraftMedia>],
        topk: usize,
        steps: usize,
    ) -> Result<Vec<DraftTree>, String> {
        let media_of = |i: usize| media.get(i).copied().flatten();
        let (w, ow) = (self.width, self.out_width);
        let mut out: Vec<DraftTree> = vec![(Vec::new(), Vec::new()); reqs.len()];
        // Feed each request's unseen real positions, as in `propose`.
        let mut first: Vec<(usize, usize, Vec<u32>, Vec<f32>)> = Vec::new();
        let scratch_per_req = topk * steps.saturating_sub(1);
        // Scratch slots promised to the requests taken so far.
        let mut reserved = 0;
        for (i, &(rid, history, n)) in reqs.iter().enumerate() {
            if n == 0 || history.len() < 2 || self.free.len() < reserved + scratch_per_req {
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
            if seq.slots.len() < last {
                let more = last - seq.slots.len();
                if self.free.len() < more + reserved + scratch_per_req {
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
            reserved += scratch_per_req;
            first.push((i, common, toks, aux));
        }
        if first.is_empty() {
            return Ok(out);
        }
        let inputs: Vec<RowInput> = first
            .iter()
            .map(|(i, start, toks, _)| RowInput {
                tokens: toks,
                start: *start,
                kv_indices: &self.seqs[&reqs[*i].0].slots[..start + toks.len()],
                logits: Logits::Last,
                tree: None,
            })
            .collect();
        let aux: Vec<f32> = first.iter().flat_map(|a| a.3.iter().copied()).collect();
        let feeds: Vec<FeedMm> = first
            .iter()
            .map(|(i, start, toks, _)| feed_mm(self.media, media_of(*i), *start, toks.len(), true))
            .collect();
        let (logits, hidden) = self
            .model
            .forward_eagle_mm(&inputs, &aux, &row_mms(&feeds), &mut self.kv)
            .map_err(|e| format!("EAGLE head: {e}"))?;
        let mut growth: Vec<Growth> = (0..reqs.len()).map(|_| Growth::default()).collect();
        // The growing branches of every request, request by request.
        let mut feeds = Vec::new();
        for (((i, _, _, _), l), h) in first.iter().zip(logits).zip(hidden) {
            let top = self.top_k_tokens(&l, topk);
            growth[*i].first(&top);
            for _ in &top {
                feeds.push(Feed {
                    req: *i,
                    hidden: h[h.len() - ow..].to_vec(),
                    chain: Vec::new(),
                });
            }
        }
        let mut scratch = Vec::new();
        for _ in 1..steps {
            let slots: Vec<usize> = feeds
                .iter()
                .map(|_| self.free.pop().expect("scratch slots were checked"))
                .collect();
            scratch.extend_from_slice(&slots);
            let toks: Vec<[u32; 1]> = (0..reqs.len())
                .flat_map(|r| growth[r].tokens())
                .map(|t| [t])
                .collect();
            let kvs: Vec<Vec<usize>> = feeds
                .iter()
                .zip(&slots)
                .map(|(f, &s)| {
                    let last = reqs[f.req].1.len() - 1;
                    let mut kv = self.seqs[&reqs[f.req].0].slots[..last].to_vec();
                    kv.extend_from_slice(&f.chain);
                    kv.push(s);
                    kv
                })
                .collect();
            let inputs: Vec<RowInput> = kvs
                .iter()
                .zip(&toks)
                .map(|(kv, t)| RowInput {
                    tokens: t,
                    start: kv.len() - 1,
                    kv_indices: kv,
                    logits: Logits::Last,
                    tree: None,
                })
                .collect();
            let aux: Vec<f32> = feeds
                .iter()
                .flat_map(|f| f.hidden.iter().copied())
                .collect();
            let branch_mm: Vec<FeedMm> = feeds
                .iter()
                .zip(&kvs)
                .map(|(f, kv)| feed_mm(self.media, media_of(f.req), kv.len() - 1, 1, false))
                .collect();
            let (logits, hidden) = self
                .model
                .forward_eagle_mm(&inputs, &aux, &row_mms(&branch_mm), &mut self.kv)
                .map_err(|e| format!("EAGLE head: {e}"))?;
            let mut tops: Vec<Vec<Vec<(f32, u32)>>> = vec![Vec::new(); reqs.len()];
            let mut outs: Vec<Vec<f32>> = Vec::with_capacity(feeds.len());
            for ((f, l), h) in feeds.iter().zip(logits).zip(hidden) {
                tops[f.req].push(self.top_k_tokens(&l, topk));
                outs.push(h[h.len() - ow..].to_vec());
            }
            // Feeds are grouped by request: `base` is a request's first.
            let mut next = Vec::with_capacity(feeds.len());
            let mut base = 0;
            for (r, t) in tops.iter().enumerate() {
                if t.is_empty() {
                    continue;
                }
                for from in growth[r].step(t, topk) {
                    let parent = &feeds[base + from];
                    let mut chain = parent.chain.clone();
                    chain.push(slots[base + from]);
                    next.push(Feed {
                        req: r,
                        hidden: outs[base + from].clone(),
                        chain,
                    });
                }
                base += t.len();
            }
            feeds = next;
        }
        self.free.extend(scratch);
        for (i, g) in growth.iter().enumerate() {
            out[i] = g.tree(reqs[i].2);
        }
        Ok(out)
    }
}

fn softmax(l: &[f32]) -> Vec<f32> {
    let m = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = l.iter().map(|x| (x - m).exp()).collect();
    let s: f32 = e.iter().sum();
    e.into_iter().map(|x| x / s).collect()
}

/// The `k` likeliest tokens as (probability, token), best first; ties go
/// to the lower token id.
fn top_k(p: &[f32], k: usize) -> Vec<(f32, u32)> {
    let mut idx: Vec<u32> = (0..p.len() as u32).collect();
    idx.sort_by(|&a, &b| p[b as usize].total_cmp(&p[a as usize]).then(a.cmp(&b)));
    idx.into_iter()
        .take(k)
        .map(|t| (p[t as usize], t))
        .collect()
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
                    tree: None,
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
                        tree: None,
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
                    tree: None,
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

    /// One image's worth of a request, as the runner gives it.
    struct TestMedia {
        positions: Vec<[u32; 3]>,
        delta: i64,
        span: std::ops::Range<usize>,
        rows: Vec<f32>,
        hidden: usize,
    }

    impl DraftMedia for TestMedia {
        fn position(&self, p: usize) -> [u32; 3] {
            match self.positions.get(p) {
                Some(x) => *x,
                None => [(p as i64 + self.delta) as u32; 3],
            }
        }

        fn embeds(&self, s: usize, e: usize) -> Vec<(usize, &[f32])> {
            let (a, b) = (self.span.start.max(s), self.span.end.min(e));
            let h = self.hidden;
            if a < b {
                let r = &self.rows[(a - self.span.start) * h..(b - self.span.start) * h];
                vec![(a - s, r)]
            } else {
                Vec::new()
            }
        }
    }

    fn noise(n: usize, seed: u64) -> Vec<f32> {
        let mut x = seed;
        (0..n)
            .map(|_| {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((x >> 40) as f32 / (1u64 << 24) as f32) - 0.5
            })
            .collect()
    }

    /// The drafts and first logits of a head run from scratch with explicit
    /// M-RoPE positions and input embeddings (or neither).
    fn reference_mm(
        head: &Llama,
        history: &[u32],
        aux: &[f32],
        media: &TestMedia,
        (mrope, embeds): (bool, bool),
        n: usize,
    ) -> (Vec<u32>, Vec<f32>) {
        let w = head.config().hidden_size;
        let mut kv = head.new_kv_pool(64);
        let last = history.len() - 1;
        let slots: Vec<usize> = (0..last + n).collect();
        let pos: Vec<[u32; 3]> = (0..last).map(|p| media.position(p)).collect();
        let first = RowMm {
            positions: mrope.then_some(&pos[..]),
            embeds: if embeds {
                media.embeds(1, last + 1)
            } else {
                Vec::new()
            },
        };
        let row = RowInput {
            tokens: &history[1..],
            start: 0,
            kv_indices: &slots[..last],
            logits: Logits::Last,
            tree: None,
        };
        let (l, h) = head
            .forward_eagle_mm(&[row], aux, &[first], &mut kv)
            .unwrap();
        let first_logits = l[0].clone();
        let mut out = vec![head.draft_token(argmax(&l[0]))];
        let mut g = h[0][h[0].len() - w..].to_vec();
        for j in 1..n {
            let at = last + j - 1;
            let p = [media.position(at)];
            let mm = RowMm {
                positions: mrope.then_some(&p[..]),
                embeds: Vec::new(),
            };
            let row = RowInput {
                tokens: &out[j - 1..j],
                start: at,
                kv_indices: &slots[..at + 1],
                logits: Logits::Last,
                tree: None,
            };
            let (l, h) = head.forward_eagle_mm(&[row], &g, &[mm], &mut kv).unwrap();
            out.push(head.draft_token(argmax(&l[0])));
            g = h[0].clone();
        }
        (out, first_logits)
    }

    /// As SGLang's heads read a request with an image: an EAGLE3 head the
    /// target's input embeddings of the tokens it is fed (position `p`
    /// reads the token at `p + 1`) and, when its config has an
    /// `mrope_section`, the request's M-RoPE positions, drafted tokens at
    /// `p + delta`; an EAGLE head neither. Chains and (top-1) trees agree.
    #[test]
    fn heads_read_images_as_sglang_does() {
        let dev = sglang_model::test_device();
        let mut tcfg = ModelConfig::tiny(64);
        tcfg.num_hidden_layers = 4;
        let target = Llama::random(&tcfg, 3, &dev).unwrap();
        let head = |arch: &str, mrope: bool| {
            let mut c = ModelConfig::tiny(64);
            c.architectures = vec![arch.into()];
            c.num_hidden_layers = 1;
            if mrope {
                c.rope_scaling =
                    Some(serde_json::json!({"type": "mrope", "mrope_section": [2, 3, 3]}));
            }
            Llama::random_eagle(&c, 9, &target).unwrap()
        };
        // Two text tokens, an image of four (a 2x2 merged grid), two text
        // tokens, then the token sampled after the prompt.
        let history: Vec<u32> = vec![5, 6, 9, 9, 9, 9, 7, 8, 11];
        let last = history.len() - 1;
        let media = TestMedia {
            positions: vec![
                [0; 3],
                [1; 3],
                [2, 2, 2],
                [2, 2, 3],
                [2, 3, 2],
                [2, 3, 3],
                [4; 3],
                [5; 3],
            ],
            delta: 6 - 8,
            span: 2..6,
            rows: noise(4 * 64, 7),
            hidden: 64,
        };
        let text = TestMedia {
            positions: Vec::new(),
            delta: 0,
            span: 0..0,
            rows: Vec::new(),
            hidden: 64,
        };
        for (arch, mrope, reads) in [
            ("LlamaForCausalLMEagle3", true, (true, true)),
            ("LlamaForCausalLMEagle3", false, (false, true)),
            ("LlamaForCausalLMEagle", false, (false, false)),
        ] {
            let h = head(arch, mrope);
            let aux = noise(last * h.eagle_input_width(), 11);
            let (want, logits) = reference_mm(&h, &history, &aux, &media, reads, 3);
            let mut d = EagleDraft::new(head(arch, mrope), 64);
            d.record(1, 0, last, &aux);
            let got = d
                .propose_with(&[(1, &history, 3)], &[Some(&media)])
                .unwrap();
            assert_eq!(got[0], want, "{arch} {mrope}");
            let mut d = EagleDraft::new(head(arch, mrope), 64);
            d.record(1, 0, last, &aux);
            let (tree, parents) = d
                .propose_tree_with(&[(1, &history, 3)], &[Some(&media)], 1, 3)
                .unwrap()
                .remove(0);
            assert_eq!(
                (tree, parents),
                (want.clone(), vec![0, 1, 2]),
                "{arch} tree"
            );
            // What the head reads changes its output; an EAGLE head reads
            // the same as for text.
            let (plain, plain_logits) = reference_mm(&h, &history, &aux, &text, (false, false), 3);
            let diff = logits
                .iter()
                .zip(&plain_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            match reads {
                (false, false) => assert_eq!((want, diff), (plain, 0.0), "{arch}"),
                _ => assert!(diff > 1e-3, "{arch} {mrope}: {diff}"),
            }
        }
    }

    /// The tree SGLang's own `select_top_k_tokens` and
    /// `organize_draft_results` build from the same draft distributions
    /// (`parity/eagle_tree.py`).
    #[test]
    fn tree_growth_matches_sglang() {
        let cases: serde_json::Value =
            serde_json::from_str(include_str!("../../../parity/expected/eagle_tree.json")).unwrap();
        let top = |v: &serde_json::Value| -> Vec<(f32, u32)> {
            v.as_array()
                .unwrap()
                .iter()
                .map(|pt| {
                    (
                        pt[0].as_f64().unwrap() as f32,
                        pt[1].as_u64().unwrap() as u32,
                    )
                })
                .collect()
        };
        for c in cases.as_array().unwrap() {
            let k = c["topk"].as_u64().unwrap() as usize;
            let n = c["num_draft_tokens"].as_u64().unwrap() as usize;
            let tables = c["tables"].as_array().unwrap();
            let mut g = Growth::default();
            g.first(&top(&tables[0][0]));
            for t in &tables[1..] {
                let tops: Vec<_> = t.as_array().unwrap().iter().map(top).collect();
                g.step(&tops, k);
            }
            let (toks, parents) = g.tree(n - 1);
            let want_toks: Vec<u32> = serde_json::from_value(c["tokens"].clone()).unwrap();
            let want_parents: Vec<usize> = serde_json::from_value(c["parents"].clone()).unwrap();
            assert_eq!(
                (toks, parents),
                (want_toks, want_parents),
                "{}",
                c["tables"]
            );
        }
    }
}
