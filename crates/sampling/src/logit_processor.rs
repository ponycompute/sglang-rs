//! Built-in custom logit processors, after SGLang's
//! `sampling/custom_logit_processor.py`.
//!
//! SGLang ships a processor as a pickled Python class (`dill` hex inside
//! JSON) and runs it on the logits tensor. Pickled Python cannot run here, so
//! a request names one of SGLang's built-in processors instead, either by
//! class name or as `{"name": "..."}`; its per-request arguments come from
//! `sampling_params.custom_params`, with the same keys SGLang reads.

use serde_json::{Map, Value};
use std::collections::HashSet;

/// The page-guard processor SGLang allows without
/// `--enable-custom-logit-processor` (`UOCR_PAGE_GUARD_PROCESSOR`).
pub const UOCR_PAGE_GUARD_PROCESSOR: &str = "sglang:uocr-page-guard";

/// A built-in processor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CustomLogitProcessor {
    /// Masks `custom_params.token_ids`.
    DisallowedTokens,
    /// Ends an open thinking block once it holds `thinking_budget` tokens:
    /// first a newline, then the end-of-thinking token.
    ThinkingBudget { start: u32, end: u32, newline: u32 },
    /// Blocks repeated n-grams in a sliding window, optionally stops a
    /// periodic tail and keeps one output page per prompt page.
    NoRepeatNGram,
}

impl CustomLogitProcessor {
    /// Class names accepted, in SGLang's spelling.
    pub const NAMES: &'static [&'static str] = &[
        "DisallowedTokensLogitsProcessor",
        "Glm4MoeThinkingBudgetLogitProcessor",
        "Qwen3ThinkingBudgetLogitProcessor",
        "DeepSeekR1ThinkingBudgetLogitProcessor",
        "InklingThinkingBudgetLogitProcessor",
        "DeepseekOCRNoRepeatNGramLogitProcessor",
        UOCR_PAGE_GUARD_PROCESSOR,
    ];

    /// Parses a request's `custom_logit_processor`: a class name, or JSON
    /// with a `name` field.
    pub fn from_spec(spec: &str) -> Result<Self, String> {
        let spec = spec.trim();
        let name = if spec.starts_with('{') {
            let v: Value = serde_json::from_str(spec)
                .map_err(|e| format!("invalid custom_logit_processor JSON: {e}"))?;
            if v.get("callable").is_some() {
                return Err(format!(
                    "custom_logit_processor holds a pickled Python callable, which sglang-rs \
                     cannot run; name a built-in processor instead: {}",
                    Self::NAMES.join(", ")
                ));
            }
            v.get("name")
                .and_then(Value::as_str)
                .ok_or("custom_logit_processor JSON needs a \"name\"")?
                .to_string()
        } else {
            spec.to_string()
        };
        // Accept a module path such as `sglang.srt....Qwen3ThinkingBudgetLogitProcessor`.
        let short = name.rsplit('.').next().unwrap_or(&name);
        let budget = |start, end, newline| Self::ThinkingBudget {
            start,
            end,
            newline,
        };
        Ok(match short {
            "DisallowedTokensLogitsProcessor" => Self::DisallowedTokens,
            "Glm4MoeThinkingBudgetLogitProcessor" => budget(151350, 151351, 198),
            "Qwen3ThinkingBudgetLogitProcessor" => budget(151667, 151668, 198),
            "DeepSeekR1ThinkingBudgetLogitProcessor" => budget(128798, 128799, 201),
            "InklingThinkingBudgetLogitProcessor" => budget(200008, 200010, 198),
            "DeepseekOCRNoRepeatNGramLogitProcessor" => Self::NoRepeatNGram,
            _ if name == UOCR_PAGE_GUARD_PROCESSOR => Self::NoRepeatNGram,
            _ => {
                return Err(format!(
                    "unknown custom_logit_processor {name:?}; built-in processors: {}",
                    Self::NAMES.join(", ")
                ))
            }
        })
    }

    /// [`Self::apply`] with the request's `custom_params`.
    pub fn apply_for(
        &self,
        logits: &mut [f32],
        params: &crate::SamplingParams,
        prompt: &[u32],
        output: &[u32],
    ) {
        let empty = Map::new();
        self.apply(
            logits,
            params.custom_params.as_ref().unwrap_or(&empty),
            prompt,
            output,
        );
    }

    /// Edits one row of logits in place. `prompt` and `output` are the
    /// request's prompt and the tokens generated so far.
    pub fn apply(
        &self,
        logits: &mut [f32],
        params: &Map<String, Value>,
        prompt: &[u32],
        output: &[u32],
    ) {
        let vocab = logits.len();
        match *self {
            Self::DisallowedTokens => {
                for id in int_list(params.get("token_ids")) {
                    if let Some(l) = usize::try_from(id).ok().and_then(|i| logits.get_mut(i)) {
                        *l = f32::NEG_INFINITY;
                    }
                }
            }
            Self::ThinkingBudget {
                start,
                end,
                newline,
            } => {
                let Some(budget) = params.get("thinking_budget").and_then(Value::as_i64) else {
                    return;
                };
                if budget < 0 {
                    return;
                }
                let total = prompt.len() + output.len();
                let at = |i: usize| {
                    if i < prompt.len() {
                        prompt[i]
                    } else {
                        output[i - prompt.len()]
                    }
                };
                // The index of the open thinking block's start token, if any.
                let mut open = None;
                for i in (0..total).rev() {
                    let t = at(i);
                    if t == start {
                        open = Some(i);
                        break;
                    }
                    if t == end {
                        break;
                    }
                }
                let Some(open) = open else { return };
                if ((total - open - 1) as i64) < budget {
                    return;
                }
                let forced = if output.last() == Some(&newline) {
                    end
                } else {
                    newline
                };
                force(logits, forced as usize);
            }
            Self::NoRepeatNGram => {
                let eos =
                    opt_int(params, "eos_token_id").filter(|&e| e >= 0 && (e as usize) < vocab);
                let rep_max = opt_int(params, "rep_max_pattern_size").unwrap_or(0);
                let rep_count = opt_int(params, "rep_min_count").unwrap_or(0);
                let rep_min = opt_int(params, "rep_min_pattern_size").unwrap_or(0);
                if let Some(e) = eos {
                    if rep_max > 0
                        && rep_count >= 2
                        && tail_has_repeat(
                            output,
                            rep_min as usize,
                            rep_max as usize,
                            rep_count as usize,
                        )
                    {
                        force(logits, e as usize);
                        return;
                    }
                }
                match page_guard(prompt, output, params, eos, vocab) {
                    Some((Some(f), _)) => {
                        force(logits, f);
                        return;
                    }
                    Some((None, Some(b))) => logits[b] = f32::NEG_INFINITY,
                    _ => {}
                }
                for t in ngram_banned(prompt, output, params, vocab) {
                    logits[t] = f32::NEG_INFINITY;
                }
            }
        }
    }
}

fn force(logits: &mut [f32], token: usize) {
    if token >= logits.len() {
        return;
    }
    logits.iter_mut().for_each(|l| *l = f32::NEG_INFINITY);
    logits[token] = 0.0;
}

fn int_list(v: Option<&Value>) -> Vec<i64> {
    v.and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_i64).collect())
        .unwrap_or_default()
}

fn opt_int(params: &Map<String, Value>, key: &str) -> Option<i64> {
    match params.get(key)? {
        Value::Number(n) => n.as_i64(),
        Value::String(s) => s.parse().ok(),
        _ => None,
    }
}

/// Whether `ids` ends in a pattern of `min..=max` tokens repeated at least
/// `count` times (SGLang: `_tail_has_repeat`).
pub fn tail_has_repeat(ids: &[u32], min: usize, max: usize, count: usize) -> bool {
    let n = ids.len();
    for len in min.max(1)..=max {
        if len * count > n {
            break;
        }
        let matched = (1..=len).all(|k| {
            let target = ids[n - k];
            (1..count).all(|m| ids[n - (len * m + k)] == target)
        });
        if matched {
            return true;
        }
    }
    false
}

/// Tokens that would repeat an n-gram inside the sliding window
/// (SGLang: `_ngram_banned_tokens`).
fn ngram_banned(
    prompt: &[u32],
    output: &[u32],
    params: &Map<String, Value>,
    vocab: usize,
) -> Vec<usize> {
    let ngram = opt_int(params, "ngram_size").unwrap_or(0);
    let window = opt_int(params, "window_size").unwrap_or(0);
    if ngram <= 0 || window <= 0 {
        return Vec::new();
    }
    let (ngram, window) = (ngram as usize, window as usize);
    let output_only = params.get("ngram_output_only").and_then(Value::as_bool) == Some(true);
    let seq: Vec<u32> = if output_only || output.len() >= window {
        output[output.len().saturating_sub(window)..].to_vec()
    } else {
        let from_prompt = window - output.len();
        let mut s = prompt[prompt.len().saturating_sub(from_prompt)..].to_vec();
        s.extend_from_slice(output);
        s
    };
    if seq.len() < ngram {
        return Vec::new();
    }
    let start = seq.len().saturating_sub(window);
    let end = seq.len() - ngram + 1;
    let prefix = &seq[seq.len() - (ngram - 1)..];
    let whitelist: HashSet<i64> = int_list(params.get("whitelist_token_ids"))
        .into_iter()
        .collect();
    let mut banned = Vec::new();
    let mut seen = HashSet::new();
    for i in start..end {
        if ngram == 1 || &seq[i..i + ngram - 1] == prefix {
            let t = seq[i + ngram - 1];
            if (t as usize) < vocab && !whitelist.contains(&(t as i64)) && seen.insert(t) {
                banned.push(t as usize);
            }
        }
    }
    banned
}

/// One output page per prompt page: `(forced, banned)`, or `None` to leave
/// the step alone (SGLang: `_page_guard`, without document windows; a
/// `lookahead` param still counts pages read ahead).
fn page_guard(
    prompt: &[u32],
    output: &[u32],
    params: &Map<String, Value>,
    eos: Option<i64>,
    vocab: usize,
) -> Option<(Option<usize>, Option<usize>)> {
    let page = opt_int(params, "page_token_id")?;
    let eos = eos?;
    if page < 0 || page as usize >= vocab {
        return None;
    }
    let (page, eos) = (page as u32, eos as usize);
    let max_page_tokens = opt_int(params, "max_page_tokens").unwrap_or(0);
    let lookahead = opt_int(params, "lookahead").unwrap_or(0);
    let end_on_marker = lookahead > 0;
    let expected = prompt.iter().filter(|&&t| t == page).count() as i64 - lookahead;
    if expected <= 0 {
        return None;
    }
    let marks = output.iter().filter(|&&t| t == page).count() as i64;
    let last = output
        .iter()
        .rposition(|&t| t == page)
        .map_or(-1, |i| i as i64);
    if marks > expected {
        return Some((Some(eos), None));
    }
    if max_page_tokens > 0 && max_page_tokens <= output.len() as i64 - (last + 1) {
        return Some((
            Some(if marks < expected { page as usize } else { eos }),
            None,
        ));
    }
    if marks < expected {
        return Some((None, Some(eos)));
    }
    if end_on_marker {
        return None;
    }
    Some((None, Some(page as usize)))
}
