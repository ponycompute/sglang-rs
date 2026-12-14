//! Sampling, ported from SGLang's `srt/sampling` and `layers/sampler.py`.
//!
//! Per step, for one request's logits row:
//!
//! 1. [`apply_logit_bias`]: OpenAI `logit_bias`.
//! 2. [`PenaltyState::apply`]: frequency and presence penalties (additive,
//!    from output token counts), repetition penalty (scaling, for tokens
//!    already in the output), and `min_new_tokens` (stop tokens get -inf
//!    until enough tokens were generated).
//! 3. The grammar mask, if any (in `sglang-grammar`).
//! 4. [`sample`]: greedy argmax, or temperature, then top-k, top-p and min-p
//!    on the sorted probabilities, then a draw from what is left.
//!
//! [`check_finish`] is SGLang's `Req.check_finished` for one new token.

mod logit_processor;
mod params;
mod rng;
#[cfg(test)]
mod tests;
pub mod watermark;

pub use logit_processor::{tail_has_repeat, CustomLogitProcessor, UOCR_PAGE_GUARD_PROCESSOR};
pub use params::{
    InvalidParams, OneOrMany, RawWatermark, SamplingParams, LOGIT_BIAS_ABS_MAX, SAMPLING_EPS,
    TOP_K_ALL,
};
pub use rng::SplitMix64;
pub use watermark::{
    Watermark, WatermarkDetection, WatermarkDetector, WatermarkRequest, WatermarkServerConfig,
    WatermarkSettings,
};

use std::collections::HashMap;

pub type TokenId = u32;

/// Adds `logit_bias` to the row.
pub fn apply_logit_bias(logits: &mut [f32], bias: &[(TokenId, f32)]) {
    for &(t, b) in bias {
        if let Some(l) = logits.get_mut(t as usize) {
            *l += b;
        }
    }
}

/// One request's penalty history: how often each token was generated.
#[derive(Debug, Clone, Default)]
pub struct PenaltyState {
    counts: HashMap<TokenId, u32>,
    generated: usize,
}

impl PenaltyState {
    pub fn new() -> Self {
        Self::default()
    }

    /// Counts a generated token.
    pub fn accumulate(&mut self, token: TokenId) {
        *self.counts.entry(token).or_insert(0) += 1;
        self.generated += 1;
    }

    /// Forgets the last tokens (speculative rollback, retraction).
    pub fn remove(&mut self, token: TokenId) {
        if let Some(c) = self.counts.get_mut(&token) {
            *c -= 1;
            if *c == 0 {
                self.counts.remove(&token);
            }
            self.generated -= 1;
        }
    }

    pub fn generated(&self) -> usize {
        self.generated
    }

    pub fn count(&self, token: TokenId) -> u32 {
        self.counts.get(&token).copied().unwrap_or(0)
    }

    /// Applies the penalties in `params`. `stop_tokens` are EOS plus the
    /// request's `stop_token_ids`, blocked while fewer than
    /// `min_new_tokens` tokens were generated.
    pub fn apply(&self, logits: &mut [f32], params: &SamplingParams, stop_tokens: &[TokenId]) {
        let (freq, pres, rep) = (
            params.frequency_penalty,
            params.presence_penalty,
            params.repetition_penalty,
        );
        if freq != 0.0 || pres != 0.0 || rep != 1.0 {
            for (&t, &c) in &self.counts {
                let Some(l) = logits.get_mut(t as usize) else {
                    continue;
                };
                *l -= freq * c as f32 + pres;
                if rep != 1.0 {
                    *l = if *l < 0.0 { *l * rep } else { *l / rep };
                }
            }
        }
        if self.generated < params.min_new_tokens {
            for &t in stop_tokens {
                if let Some(l) = logits.get_mut(t as usize) {
                    *l = f32::NEG_INFINITY;
                }
            }
        }
    }
}

/// The sampled token and its log-probabilities.
#[derive(Debug, Clone, PartialEq)]
pub struct SampleOutput {
    pub token: TokenId,
    /// Log-probability of `token` under the temperature-scaled distribution
    /// (before top-k/top-p/min-p truncation).
    pub logprob: f32,
    /// The `top_logprobs` most likely tokens, most likely first.
    pub top_logprobs: Vec<(TokenId, f32)>,
}

/// Log-softmax of `logits / temperature`.
pub fn log_softmax(logits: &[f32], temperature: f32) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if max == f32::NEG_INFINITY {
        return vec![f32::NEG_INFINITY; logits.len()];
    }
    let scaled: Vec<f32> = logits.iter().map(|l| (l - max) / temperature).collect();
    let lse = scaled.iter().map(|s| (*s as f64).exp()).sum::<f64>().ln() as f32;
    scaled.into_iter().map(|s| s - lse).collect()
}

/// Draws one token from a processed logits row.
pub fn sample(
    logits: &[f32],
    params: &SamplingParams,
    rng: &mut SplitMix64,
    top_logprobs: usize,
) -> SampleOutput {
    sample_watermarked(logits, params, rng, top_logprobs, None)
}

/// [`sample`] with an optional watermark: `(state, history)`, where
/// `history` is the prompt and the output so far. A watermarked position
/// replaces the random draw with the keyed Gumbel pick over the same
/// truncated distribution; greedy rows (`top_k <= 1`) never are. The
/// reported logprobs are the unwatermarked distribution's.
pub fn sample_watermarked(
    logits: &[f32],
    params: &SamplingParams,
    rng: &mut SplitMix64,
    top_logprobs: usize,
    watermark: Option<(&mut Watermark, &[TokenId])>,
) -> SampleOutput {
    let temperature = if params.is_greedy() {
        1.0
    } else {
        params.temperature
    };
    let logprobs = log_softmax(logits, temperature);
    let token = if params.is_greedy() {
        if let Some((w, _)) = watermark {
            w.commit(None);
        }
        argmax(logits)
    } else {
        let probs = truncated_probs(&logprobs, params);
        match watermark {
            Some((w, _)) if params.top_k == 1 => {
                w.commit(None);
                draw(&probs, rng)
            }
            Some((w, history)) => {
                let ctx = w.candidate(history);
                let pick = ctx.and_then(|c| w.select(c, &probs));
                let forced = if pick.is_some() { ctx } else { None };
                w.commit(forced);
                pick.unwrap_or_else(|| draw(&probs, rng))
            }
            None => draw(&probs, rng),
        }
    };
    let top = if top_logprobs > 0 {
        let mut idx: Vec<usize> = (0..logprobs.len()).collect();
        let k = top_logprobs.min(idx.len());
        idx.select_nth_unstable_by(k.saturating_sub(1), |&a, &b| {
            logprobs[b].total_cmp(&logprobs[a])
        });
        idx.truncate(k);
        idx.sort_by(|&a, &b| logprobs[b].total_cmp(&logprobs[a]).then(a.cmp(&b)));
        idx.into_iter()
            .map(|i| (i as TokenId, logprobs[i]))
            .collect()
    } else {
        Vec::new()
    };
    SampleOutput {
        token,
        logprob: logprobs
            .get(token as usize)
            .copied()
            .unwrap_or(f32::NEG_INFINITY),
        top_logprobs: top,
    }
}

/// Index of the largest logit (the first one on ties, like `torch.argmax`).
pub fn argmax(logits: &[f32]) -> TokenId {
    let mut best = 0;
    for (i, &l) in logits.iter().enumerate() {
        if l > logits[best] {
            best = i;
        }
    }
    best as TokenId
}

/// SGLang's `top_k_top_p_min_p_sampling_from_probs_torch`: sort the
/// probabilities, zero everything past top-k, past the top-p mass and below
/// `min_p` times the largest. Returns what is left, most likely first and
/// renormalized to sum to one.
pub fn truncated_probs(logprobs: &[f32], params: &SamplingParams) -> Vec<(usize, f64)> {
    let mut probs: Vec<(usize, f64)> = logprobs
        .iter()
        .enumerate()
        .filter(|(_, l)| **l > f32::NEG_INFINITY)
        .map(|(i, l)| (i, (*l as f64).exp()))
        .collect();
    if probs.is_empty() {
        return probs;
    }
    probs.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let k = (params.top_k.max(1) as usize).min(probs.len());
    probs.truncate(k);
    let top_p = params.top_p as f64;
    let mut cum = 0.0;
    let mut keep = probs.len();
    for (j, (_, p)) in probs.iter().enumerate() {
        // Drop a token when the mass before it already exceeds top_p.
        if cum > top_p {
            keep = j;
            break;
        }
        cum += p;
    }
    probs.truncate(keep.max(1));
    if params.min_p > 0.0 {
        let threshold = probs[0].1 * params.min_p as f64;
        probs.retain(|(_, p)| *p >= threshold);
    }
    let total: f64 = probs.iter().map(|(_, p)| p).sum();
    for p in &mut probs {
        p.1 /= total;
    }
    probs
}

/// One draw from [`truncated_probs`].
fn draw(probs: &[(usize, f64)], rng: &mut SplitMix64) -> TokenId {
    if probs.is_empty() {
        return 0;
    }
    let total: f64 = probs.iter().map(|(_, p)| p).sum();
    let mut u = rng.next_f64() * total;
    for &(i, p) in probs {
        if u < p {
            return i as TokenId;
        }
        u -= p;
    }
    probs.last().unwrap().0 as TokenId
}

/// Why a request stopped (SGLang's `FINISH_*` classes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FinishReason {
    /// `max_new_tokens` reached (`finish_reason: "length"`).
    Length(usize),
    /// EOS or a `stop_token_ids` entry (`"stop"`, `matched` = the id).
    StopToken(TokenId),
    /// A stop string matched (`"stop"`, `matched` = the string).
    StopString(String),
    /// A `stop_regex` pattern matched (`"stop"`, `matched` = the pattern,
    /// SGLang's `FINISHED_MATCHED_REGEX`).
    StopRegex(String),
    /// Aborted, e.g. invalid grammar or client disconnect.
    Abort(String),
}

impl FinishReason {
    /// The OpenAI `finish_reason` string.
    pub fn openai(&self) -> &'static str {
        match self {
            FinishReason::Length(_) => "length",
            FinishReason::StopToken(_)
            | FinishReason::StopString(_)
            | FinishReason::StopRegex(_) => "stop",
            FinishReason::Abort(_) => "abort",
        }
    }
}

/// Checks a newly generated token against the length limit and stop
/// tokens. Stop strings are checked on decoded text by the detokenizer.
pub fn check_finish(
    params: &SamplingParams,
    num_output_tokens: usize,
    last_token: TokenId,
    eos_token_ids: &[TokenId],
) -> Option<FinishReason> {
    if !params.ignore_eos
        && (eos_token_ids.contains(&last_token)
            || params
                .stop_token_ids
                .as_ref()
                .is_some_and(|s| s.contains(&last_token)))
    {
        return Some(FinishReason::StopToken(last_token));
    }
    if let Some(max) = params.max_new_tokens {
        if num_output_tokens >= max {
            return Some(FinishReason::Length(max));
        }
    }
    None
}

/// EOS plus the request's own stop ids, the tokens `min_new_tokens` blocks.
pub fn stop_tokens(params: &SamplingParams, eos_token_ids: &[TokenId]) -> Vec<TokenId> {
    let mut v: Vec<TokenId> = eos_token_ids.to_vec();
    v.extend(params.stop_token_ids.iter().flatten());
    v.sort_unstable();
    v.dedup();
    v
}
