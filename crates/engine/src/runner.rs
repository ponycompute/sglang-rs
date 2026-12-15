//! The model side of the engine (SGLang's `TpModelWorker`): runs forward
//! passes and samples, owning each request's sampling state (penalties,
//! grammar, RNG). It runs on the engine's thread, or on a thread of its own
//! with overlap scheduling, where passes arrive one ahead of their results.

use std::collections::HashMap;

use sglang_grammar::{Grammar, TokenBitmask};
use std::sync::Arc;

use sglang_model::{KvDtype, KvPool, Llama, Logits, LoraAdapter, RowInput, RowMm};
use sglang_multimodal::MediaItem;
use sglang_sampling::{
    apply_logit_bias, sample_watermarked, CustomLogitProcessor, PenaltyState, SamplingParams,
    SplitMix64, Watermark, WatermarkSettings,
};

use sglang_scheduler::{CopyDirection, KvTransfer};

use crate::draft::DraftModel;
use crate::eagle::{DraftMedia, EagleDraft};

/// What proposes drafts in place of n-gram lookup.
pub(crate) enum Drafter {
    Model(DraftModel),
    Eagle(EagleDraft),
}

impl Drafter {
    /// Linear drafts; `media[i]` gives an EAGLE head request `i`'s images
    /// and videos (a draft model takes none: the engine refuses them).
    fn propose(
        &mut self,
        reqs: &[(u64, &[u32], usize)],
        media: &[Option<&dyn DraftMedia>],
    ) -> Result<Vec<Vec<u32>>, String> {
        match self {
            Drafter::Model(d) => d.propose(reqs),
            Drafter::Eagle(d) => d.propose_with(reqs, media),
        }
    }

    fn free(&mut self, rid: u64) {
        match self {
            Drafter::Model(d) => d.free(rid),
            Drafter::Eagle(d) => d.free(rid),
        }
    }
}
use crate::ngram::{self, NgramConfig};

/// What a new request brings to the runner.
pub(crate) struct SamplerInit {
    pub params: SamplingParams,
    pub stop_tokens: Vec<u32>,
    pub grammar: Option<Box<dyn Grammar>>,
    pub rng: SplitMix64,
    pub top_logprobs: usize,
    /// Token ids whose logprobs are returned with every sampled token.
    pub token_ids_logprob: Vec<u32>,
    pub prompt: Vec<u32>,
    pub custom_logit_processor: Option<CustomLogitProcessor>,
    pub watermark: Option<WatermarkSettings>,
    /// The LoRA adapter slot the request runs with.
    pub lora: Option<usize>,
    /// The request's images, for a vision-language model.
    pub mm: Option<MmInit>,
}

/// A request's images and videos as the runner needs them (SGLang's
/// `MultimodalInputs` on the scheduler side).
pub(crate) struct MmInit {
    /// In prompt order.
    pub items: Vec<MediaItem>,
    /// The prompt positions of each item's tokens.
    pub spans: Vec<std::ops::Range<usize>>,
    /// M-RoPE position of each prompt token.
    pub positions: Vec<[u32; 3]>,
    /// Added to the index of each token after the prompt.
    pub delta: i64,
}

/// A request's images and videos and their embeddings, each computed the
/// first time a row reaches part of it (SGLang's `general_mm_embed_routine`
/// runs the encoder for the items a chunk covers and caches the result).
struct MmState {
    init: MmInit,
    embeds: Vec<Option<Vec<f32>>>,
    hidden: usize,
}

impl DraftMedia for MmState {
    fn position(&self, p: usize) -> [u32; 3] {
        MmState::position(self, p)
    }

    fn embeds(&self, s: usize, e: usize) -> Vec<(usize, &[f32])> {
        self.runs(s, e, self.hidden)
    }
}

impl MmState {
    /// Encodes the items that overlap positions `s..e` and are not encoded
    /// yet.
    fn encode(&mut self, model: &Llama, s: usize, e: usize) -> Result<(), String> {
        for k in 0..self.init.spans.len() {
            let span = &self.init.spans[k];
            if self.embeds[k].is_none() && span.start < e && s < span.end {
                let item = &self.init.items[k];
                let emb = model
                    .encode_media(&item.pixel_values, item.grid_thw)
                    .map_err(|e| e.to_string())?;
                self.embeds[k] = Some(emb);
            }
        }
        Ok(())
    }

    /// The M-RoPE position of sequence position `p`.
    fn position(&self, p: usize) -> [u32; 3] {
        match self.init.positions.get(p) {
            Some(x) => *x,
            None => [(p as i64 + self.init.delta) as u32; 3],
        }
    }

    /// The image embedding runs of the positions `s..e`, as row offsets.
    fn runs(&self, s: usize, e: usize, hidden: usize) -> Vec<(usize, &[f32])> {
        let mut out = Vec::new();
        for (span, emb) in self.init.spans.iter().zip(&self.embeds) {
            let (a, b) = (span.start.max(s), span.end.min(e));
            if let (true, Some(emb)) = (a < b, emb) {
                out.push((
                    a - s,
                    &emb[(a - span.start) * hidden..(b - span.start) * hidden],
                ));
            }
        }
        out
    }
}

struct SamplerState {
    params: SamplingParams,
    bias: Vec<(u32, f32)>,
    stop_tokens: Vec<u32>,
    penalties: PenaltyState,
    grammar: Option<Box<dyn Grammar>>,
    mask: Option<TokenBitmask>,
    rng: SplitMix64,
    top_logprobs: usize,
    token_ids_logprob: Vec<u32>,
    /// Prompt and accepted outputs, for n-gram drafts.
    history: Vec<u32>,
    prompt_len: usize,
    custom_logit_processor: Option<CustomLogitProcessor>,
    watermark: Option<Watermark>,
    lora: Option<usize>,
    /// The grammar rejected a sampled token; the engine aborts the request.
    failed: bool,
}

/// One row of a pass, as the runner receives it.
#[derive(Debug, Clone)]
pub(crate) struct RowPlan {
    pub rid: u64,
    pub start: usize,
    /// For a decode row, one token, or empty when the input is the token
    /// sampled for this request by the previous pass (overlap).
    pub tokens: Vec<u32>,
    pub kv_indices: Vec<usize>,
    pub kind: RowKind,
    /// Prompt logprobs to compute from this row's logits.
    pub score: Option<ScorePlan>,
    /// Hidden states to return instead of logits (an embedding request):
    /// every new token's when true, the last token's when false.
    pub hidden: Option<bool>,
}

/// Prompt positions to score in an extend row: the logits at row index
/// `from + i` are scored against `targets[i]`, the next prompt token.
#[derive(Debug, Clone)]
pub(crate) struct ScorePlan {
    pub from: usize,
    pub targets: Vec<u32>,
    pub top_k: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RowKind {
    /// Prompt tokens; sample after the last one when `sample` is set.
    Extend { sample: bool },
    /// One new token per request.
    Decode,
    /// The input token plus up to `max_drafts` n-gram drafts, verified.
    Verify { max_drafts: usize },
}

/// A token the runner sampled.
#[derive(Debug, Clone, PartialEq)]
pub struct SampledToken {
    pub token: u32,
    pub logprob: f32,
    pub top_logprobs: Vec<(u32, f32)>,
    /// Logprobs of the request's `token_ids_logprob` ids, in that order,
    /// from the same distribution as `logprob` (SGLang's
    /// `output_token_ids_logprobs`).
    pub token_ids_logprobs: Vec<(u32, f32)>,
}

/// What one row of a pass produced.
#[derive(Debug, Clone)]
pub(crate) struct RowResult {
    pub rid: u64,
    /// Empty for a non-final prefill chunk; one token for an extend or
    /// decode row; the accepted drafts and the bonus token for a verify row.
    pub tokens: Vec<SampledToken>,
    /// Drafts proposed in a verify row.
    pub drafts: usize,
    /// The grammar rejected the sampled token.
    pub grammar_failed: bool,
    /// Logprobs of `ScorePlan::targets`, from the raw logits (no
    /// temperature or penalties, as SGLang's input logprobs).
    pub prompt_logprobs: Vec<SampledToken>,
    /// Hidden states, for a row with `RowPlan::hidden`.
    pub hidden: Vec<f32>,
}

pub(crate) enum RunnerMsg {
    Add(u64, Box<SamplerInit>),
    Run(Vec<RowPlan>),
    /// Forget tokens the engine dropped (sampled for a request that was
    /// retracted while the pass was in flight).
    Rollback(u64, Vec<u32>),
    Free(u64),
    /// Loads (`Some`) or unloads a LoRA adapter slot.
    SetLora(usize, Option<Arc<LoraAdapter>>),
    /// Moves KV between the device pool and the host tier, before the
    /// next run.
    CopyKv(Vec<KvTransfer>),
}

/// Writes one page of the device pool to `file` as SGLang's file backend
/// does: to a temporary name, then renamed into place, and not at all when
/// the file is already there.
fn store_page(kv: &KvPool, file: &std::path::Path, slots: &[usize]) -> std::io::Result<()> {
    if file.exists() {
        return Ok(());
    }
    if let Some(dir) = file.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = file.with_extension(format!("tmp{}", std::process::id()));
    std::fs::write(&tmp, kv.page_bytes(slots))?;
    std::fs::rename(&tmp, file)
}

pub(crate) struct Runner {
    model: Llama,
    kv: KvPool,
    samplers: HashMap<u64, SamplerState>,
    /// The last token sampled per request: the input of a decode row planned
    /// before that token was known.
    last_token: HashMap<u64, u32>,
    ngram: NgramConfig,
    /// Proposes drafts in place of n-gram lookup when set.
    draft: Option<Drafter>,
    mask_vocab: usize,
    /// The hierarchical cache's host pool.
    host: Option<KvPool>,
    /// Requests with images.
    mm: HashMap<u64, MmState>,
}

impl Runner {
    pub fn new(
        model: Llama,
        kv_capacity: usize,
        ngram: NgramConfig,
        draft: Option<Drafter>,
        mask_vocab: usize,
        host_capacity: Option<usize>,
        kv_dtype: KvDtype,
    ) -> Self {
        let kv = model.new_kv_pool_as(kv_capacity, kv_dtype);
        let host = host_capacity.map(|c| model.new_kv_pool_as(c, kv_dtype));
        Runner {
            host,
            model,
            kv,
            samplers: HashMap::new(),
            last_token: HashMap::new(),
            ngram,
            draft,
            mask_vocab,
            mm: HashMap::new(),
        }
    }

    /// Handles one message; a `Run` returns its results.
    pub fn handle(&mut self, msg: RunnerMsg) -> Option<Result<Vec<RowResult>, String>> {
        match msg {
            RunnerMsg::Add(rid, init) => {
                let mut init = *init;
                if let Some(mm) = init.mm.take() {
                    let n = mm.items.len();
                    self.mm.insert(
                        rid,
                        MmState {
                            init: mm,
                            embeds: vec![None; n],
                            hidden: self.model.config().hidden_size,
                        },
                    );
                }
                let mask = init
                    .grammar
                    .as_ref()
                    .map(|_| TokenBitmask::new(self.mask_vocab));
                self.samplers.insert(
                    rid,
                    SamplerState {
                        bias: init.params.logit_bias_ids(),
                        params: init.params,
                        stop_tokens: init.stop_tokens,
                        penalties: PenaltyState::new(),
                        grammar: init.grammar,
                        mask,
                        rng: init.rng,
                        top_logprobs: init.top_logprobs,
                        token_ids_logprob: init.token_ids_logprob,
                        prompt_len: init.prompt.len(),
                        history: init.prompt,
                        custom_logit_processor: init.custom_logit_processor,
                        watermark: init.watermark.map(Watermark::new),
                        lora: init.lora,
                        failed: false,
                    },
                );
                None
            }
            RunnerMsg::Run(rows) => Some(self.run(rows)),
            RunnerMsg::Rollback(rid, tokens) => {
                if let Some(s) = self.samplers.get_mut(&rid) {
                    if let Some(g) = s.grammar.as_mut() {
                        g.rollback(tokens.len());
                    }
                    if let Some(w) = s.watermark.as_mut() {
                        w.rollback(tokens.len());
                    }
                    for &t in tokens.iter().rev() {
                        s.penalties.remove(t);
                        if s.history.last() == Some(&t) {
                            s.history.pop();
                        }
                    }
                }
                None
            }
            RunnerMsg::Free(rid) => {
                self.samplers.remove(&rid);
                self.last_token.remove(&rid);
                self.mm.remove(&rid);
                if let Some(d) = self.draft.as_mut() {
                    d.free(rid);
                }
                None
            }
            RunnerMsg::SetLora(slot, adapter) => {
                self.model.set_adapter(slot, adapter);
                None
            }
            RunnerMsg::CopyKv(copies) => {
                let host = self.host.as_mut().expect("KV copies need the host tier");
                for c in copies {
                    match c {
                        KvTransfer::Copy(c) => match c.direction {
                            CopyDirection::ToHost => host.copy_from(&self.kv, &c.pairs),
                            CopyDirection::ToDevice => self.kv.copy_from(host, &c.pairs),
                        },
                        KvTransfer::Store { file, slots } => {
                            if let Err(e) = store_page(&self.kv, &file, &slots) {
                                eprintln!("hicache storage: writing {}: {e}", file.display());
                            }
                        }
                        KvTransfer::Load { file, slots } => {
                            // A failed read leaves the host slots as they
                            // were; the tokens are then wrong, so say so.
                            let r = std::fs::read(&file)
                                .map_err(|e| e.to_string())
                                .and_then(|b| host.set_page_bytes(&slots, &b));
                            if let Err(e) = r {
                                eprintln!("hicache storage: reading {}: {e}", file.display());
                            }
                        }
                    }
                }
                None
            }
        }
    }

    fn run(&mut self, mut rows: Vec<RowPlan>) -> Result<Vec<RowResult>, String> {
        // Fill in future tokens and attach drafts.
        let mut drafts = vec![0usize; rows.len()];
        for (i, r) in rows.iter_mut().enumerate() {
            if !matches!(r.kind, RowKind::Extend { .. }) && r.tokens.is_empty() {
                let t = *self
                    .last_token
                    .get(&r.rid)
                    .ok_or_else(|| format!("no token in flight for request {}", r.rid))?;
                r.tokens.push(t);
            }
            if let RowKind::Verify { max_drafts } = r.kind {
                if self.draft.is_none() {
                    let s = &self.samplers[&r.rid];
                    let mut cfg = self.ngram;
                    cfg.num_draft_tokens = max_drafts;
                    let d = ngram::propose(&s.history, &cfg);
                    drafts[i] = d.len();
                    r.tokens.extend(d);
                }
            }
        }
        // Each row's token tree (EAGLE with topk > 1): parents of
        // `tokens`, the root first.
        let mut trees: Vec<Option<Vec<Option<usize>>>> = vec![None; rows.len()];
        if let Some(dm) = self.draft.as_mut() {
            // One batched draft run for every verify row.
            let idx: Vec<usize> = rows
                .iter()
                .enumerate()
                .filter(|(_, r)| matches!(r.kind, RowKind::Verify { .. }))
                .map(|(i, _)| i)
                .collect();
            if !idx.is_empty() {
                // An EAGLE3 head reads the target's input embeddings at image
                // and video positions; a prefix-cache hit can cover a whole
                // item the target never encoded for this request.
                if matches!(dm, Drafter::Eagle(e) if e.reads_media_embeds()) {
                    for &i in &idx {
                        let r = &rows[i];
                        if let (Some(st), Some(smp)) =
                            (self.mm.get_mut(&r.rid), self.samplers.get(&r.rid))
                        {
                            st.encode(&self.model, 0, smp.history.len())?;
                        }
                    }
                }
                let media: Vec<Option<&dyn DraftMedia>> = idx
                    .iter()
                    .map(|&i| self.mm.get(&rows[i].rid).map(|m| m as &dyn DraftMedia))
                    .collect();
                let reqs: Vec<(u64, &[u32], usize)> = idx
                    .iter()
                    .map(|&i| {
                        let r = &rows[i];
                        let RowKind::Verify { max_drafts } = r.kind else {
                            unreachable!()
                        };
                        let h = self.samplers.get(&r.rid).map(|s| s.history.as_slice());
                        (r.rid, h.unwrap_or(&[]), max_drafts)
                    })
                    .collect();
                match dm {
                    Drafter::Eagle(e) if self.ngram.eagle_topk > 1 => {
                        let (k, steps) = (self.ngram.eagle_topk, self.ngram.eagle_steps);
                        let proposed = e.propose_tree_with(&reqs, &media, k, steps)?;
                        for (i, (d, parents)) in idx.into_iter().zip(proposed) {
                            drafts[i] = d.len();
                            rows[i].tokens.extend(d);
                            let mut t = vec![None];
                            t.extend(parents.into_iter().map(Some));
                            trees[i] = Some(t);
                        }
                    }
                    _ => {
                        let proposed = dm.propose(&reqs, &media)?;
                        for (i, d) in idx.into_iter().zip(proposed) {
                            drafts[i] = d.len();
                            rows[i].tokens.extend(d);
                        }
                    }
                }
            }
        }
        // Rows of requests with images or videos: the prompt's real token ids
        // in place of the scheduler's pad values, the embeddings of the items
        // the row reaches (computed once per request), and M-RoPE positions.
        let vocab = self.model.config().vocab_size;
        let hidden = self.model.config().hidden_size;
        let mut mm_positions: Vec<Option<Vec<[u32; 3]>>> = vec![None; rows.len()];
        for (i, r) in rows.iter_mut().enumerate() {
            let Some(st) = self.mm.get_mut(&r.rid) else {
                continue;
            };
            let (s, e) = (r.start, r.start + r.tokens.len());
            if let Some(smp) = self.samplers.get(&r.rid) {
                for (j, t) in r.tokens.iter_mut().enumerate() {
                    if *t as usize >= vocab {
                        *t = *smp
                            .history
                            .get(s + j)
                            .ok_or("a pad value past the prompt")?;
                    }
                }
            }
            st.encode(&self.model, s, e)?;
            mm_positions[i] = Some(match &trees[i] {
                // A tree token sits at the row's start plus its depth.
                Some(parents) => {
                    let mut depth = vec![0usize; parents.len()];
                    for (j, p) in parents.iter().enumerate() {
                        if let Some(p) = *p {
                            depth[j] = depth[p] + 1;
                        }
                    }
                    depth.iter().map(|d| st.position(s + d)).collect()
                }
                None => (s..e).map(|p| st.position(p)).collect(),
            });
        }
        let mm_rows: Vec<RowMm> = rows
            .iter()
            .zip(&mm_positions)
            .map(|(r, p)| match (p, self.mm.get(&r.rid)) {
                (Some(p), Some(st)) => RowMm {
                    positions: Some(p),
                    embeds: st.runs(r.start, r.start + r.tokens.len(), hidden),
                },
                _ => RowMm::default(),
            })
            .collect();
        let inputs: Vec<RowInput> = rows
            .iter()
            .zip(&trees)
            .map(|(r, tree)| RowInput {
                tokens: &r.tokens,
                start: r.start,
                kv_indices: &r.kv_indices[..r.start + r.tokens.len()],
                logits: match r.kind {
                    _ if r.hidden == Some(true) => Logits::HiddenAll,
                    _ if r.hidden == Some(false) => Logits::HiddenLast,
                    _ if r.score.is_some() => Logits::All,
                    RowKind::Extend { sample: false } => Logits::None,
                    RowKind::Extend { sample: true } | RowKind::Decode => Logits::Last,
                    RowKind::Verify { .. } => Logits::All,
                },
                tree: tree.as_deref(),
            })
            .collect();
        let adapters: Vec<Option<usize>> = rows
            .iter()
            .map(|r| self.samplers.get(&r.rid).and_then(|s| s.lora))
            .collect();
        let (logits, hidden) = if matches!(self.draft, Some(Drafter::Eagle(_))) {
            // An EAGLE head drafts from the target's hidden states.
            let (l, h) = self
                .model
                .forward_mm_with_hidden(&inputs, &adapters, &mm_rows, &mut self.kv)
                .map_err(|e| e.to_string())?;
            (l, Some(h))
        } else if mm_positions.iter().any(Option::is_some) {
            // Image and video requests run without draft models.
            let l = self
                .model
                .forward_mm(&inputs, &adapters, &mm_rows, &mut self.kv)
                .map_err(|e| e.to_string())?;
            (l, None)
        } else {
            let l = self
                .model
                .forward_lora(&inputs, &adapters, &mut self.kv)
                .map_err(|e| e.to_string())?;
            (l, None)
        };

        let mut out = Vec::with_capacity(rows.len());
        for (((r, mut l), nd), tree) in rows.iter().zip(logits).zip(drafts).zip(&trees) {
            // A verify row's accepted tokens: indices into `r.tokens`, the
            // root first (a chain without a tree).
            let mut path = vec![0usize];
            let mut res = RowResult {
                rid: r.rid,
                tokens: Vec::new(),
                drafts: nd,
                grammar_failed: false,
                prompt_logprobs: Vec::new(),
                hidden: Vec::new(),
            };
            if r.hidden.is_some() {
                res.hidden = l;
                out.push(res);
                continue;
            }
            if let Some(sp) = &r.score {
                for (i, &target) in sp.targets.iter().enumerate() {
                    let j = sp.from + i;
                    res.prompt_logprobs.push(score_token(
                        &l[j * vocab..(j + 1) * vocab],
                        target,
                        sp.top_k,
                    ));
                }
                if r.kind != RowKind::Decode && !matches!(r.kind, RowKind::Verify { .. }) {
                    // Keep only the last row's logits for sampling.
                    let n = l.len() / vocab;
                    l.drain(..(n - 1) * vocab);
                }
            }
            let Some(s) = self.samplers.get_mut(&r.rid) else {
                out.push(res);
                continue;
            };
            match r.kind {
                RowKind::Extend { sample: false } => {}
                RowKind::Extend { sample: true } | RowKind::Decode => {
                    if !s.failed {
                        let t = s.sample_one(&mut l);
                        res.tokens.push(t);
                    }
                }
                RowKind::Verify { .. } => {
                    // A draft is accepted when the token sampled after the
                    // tokens before it equals it: exact for greedy, and for
                    // sampling the same as rejection sampling against a
                    // one-token draft distribution. In a tree the walk
                    // moves to the child holding the sampled token, as
                    // SGLang's `verify_tree_greedy` does.
                    let mut at = 0;
                    loop {
                        if s.failed {
                            break;
                        }
                        let t = s.sample_one(&mut l[at * vocab..(at + 1) * vocab]);
                        let tok = t.token;
                        res.tokens.push(t);
                        let next = match tree {
                            None => (at < nd && r.tokens[at + 1] == tok).then_some(at + 1),
                            Some(p) => (at + 1..r.tokens.len())
                                .find(|&c| p[c] == Some(at) && r.tokens[c] == tok),
                        };
                        match next {
                            Some(c) => {
                                at = c;
                                path.push(c);
                            }
                            None => break,
                        }
                    }
                    if tree.is_some() {
                        // Accepted KV rows move to the positions they now
                        // hold.
                        let moves: Vec<(usize, usize)> = path
                            .iter()
                            .enumerate()
                            .skip(1)
                            .map(|(m, &c)| (r.kv_indices[r.start + c], r.kv_indices[r.start + m]))
                            .collect();
                        self.kv.move_rows(&moves);
                    }
                }
            }
            res.grammar_failed = s.failed;
            if let (Some(Drafter::Eagle(e)), Some(h)) = (self.draft.as_mut(), hidden.as_ref()) {
                // Hidden states of the positions whose tokens are now
                // known: every prefill token, and in a verify row the last
                // token plus the accepted drafts.
                let n = match r.kind {
                    RowKind::Verify { .. } => res.tokens.len().min(r.tokens.len()),
                    _ => r.tokens.len(),
                };
                let h = &h[out.len()];
                if tree.is_some() {
                    // The accepted path's rows, in order.
                    let w = h.len() / r.tokens.len();
                    let rows: Vec<f32> = path[..n]
                        .iter()
                        .flat_map(|&c| h[c * w..(c + 1) * w].iter().copied())
                        .collect();
                    e.record(r.rid, r.start, n, &rows);
                } else {
                    e.record(r.rid, r.start, n, h);
                }
            }
            if let Some(t) = res.tokens.last() {
                self.last_token.insert(r.rid, t.token);
            }
            out.push(res);
        }
        Ok(out)
    }
}

/// The logprob of `target` and the `top_k` best tokens under `logits`.
fn score_token(logits: &[f32], target: u32, top_k: usize) -> SampledToken {
    let lp = sglang_sampling::log_softmax(logits, 1.0);
    let mut top = Vec::new();
    if top_k > 0 {
        let mut idx: Vec<u32> = (0..lp.len() as u32).collect();
        let k = top_k.min(idx.len());
        idx.select_nth_unstable_by(k - 1, |a, b| lp[*b as usize].total_cmp(&lp[*a as usize]));
        idx.truncate(k);
        idx.sort_by(|a, b| lp[*b as usize].total_cmp(&lp[*a as usize]));
        top = idx.into_iter().map(|t| (t, lp[t as usize])).collect();
    }
    SampledToken {
        token: target,
        logprob: lp[target as usize],
        top_logprobs: top,
        token_ids_logprobs: Vec::new(),
    }
}

impl SamplerState {
    /// Logit bias, penalties, grammar mask, then the draw; the token is
    /// then fed to the grammar and the penalty counts.
    fn sample_one(&mut self, logits: &mut [f32]) -> SampledToken {
        apply_logit_bias(logits, &self.bias);
        self.penalties
            .apply(logits, &self.params, &self.stop_tokens);
        if let (Some(g), Some(mask)) = (self.grammar.as_mut(), self.mask.as_mut()) {
            g.fill_vocab_mask(mask);
            mask.apply(logits);
        }
        if let Some(p) = self.custom_logit_processor {
            let (prompt, output) = self
                .history
                .split_at(self.prompt_len.min(self.history.len()));
            p.apply_for(logits, &self.params, prompt, output);
        }
        let token_ids_logprobs = if self.token_ids_logprob.is_empty() {
            Vec::new()
        } else {
            // The distribution `sample` reports `logprob` from: greedy
            // requests use temperature 1.
            let t = if self.params.is_greedy() {
                1.0
            } else {
                self.params.temperature
            };
            let lp = sglang_sampling::log_softmax(logits, t);
            self.token_ids_logprob
                .iter()
                .map(|&id| {
                    (
                        id,
                        lp.get(id as usize).copied().unwrap_or(f32::NEG_INFINITY),
                    )
                })
                .collect()
        };
        let o = sample_watermarked(
            logits,
            &self.params,
            &mut self.rng,
            self.top_logprobs,
            self.watermark
                .as_mut()
                .map(|w| (w, self.history.as_slice())),
        );
        if let Some(g) = self.grammar.as_mut() {
            if g.accept_token(o.token).is_err() {
                self.failed = true;
            }
        }
        self.penalties.accumulate(o.token);
        self.history.push(o.token);
        SampledToken {
            token: o.token,
            logprob: o.logprob,
            top_logprobs: o.top_logprobs,
            token_ids_logprobs,
        }
    }
}
