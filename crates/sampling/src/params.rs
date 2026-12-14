use std::collections::HashMap;

use serde::{Deserialize, Serialize};

/// Temperatures below this mean greedy decoding.
pub const SAMPLING_EPS: f32 = 1e-6;
/// `top_k` value that keeps every token.
pub const TOP_K_ALL: i64 = 1 << 30;
pub const LOGIT_BIAS_ABS_MAX: f32 = 1e30;

/// One string or a list of strings, as the API accepts for `stop`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum OneOrMany {
    One(String),
    Many(Vec<String>),
}

impl OneOrMany {
    pub fn into_vec(self) -> Vec<String> {
        match self {
            OneOrMany::One(s) => vec![s],
            OneOrMany::Many(v) => v,
        }
    }
}

/// SGLang's `SamplingParams`, with the same field names and defaults, so a
/// `/generate` request body deserializes unchanged.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SamplingParams {
    pub max_new_tokens: Option<usize>,
    pub stop: Option<OneOrMany>,
    /// Regexes that end generation when the output text matches
    /// (SGLang's `stop_regex`; Rust `regex` syntax, so no look-around or
    /// backreferences).
    pub stop_regex: Option<OneOrMany>,
    pub stop_token_ids: Option<Vec<u32>>,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i64,
    pub min_p: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub repetition_penalty: f32,
    pub min_new_tokens: usize,
    pub n: usize,
    pub json_schema: Option<String>,
    pub regex: Option<String>,
    pub ebnf: Option<String>,
    pub structural_tag: Option<String>,
    pub ignore_eos: bool,
    pub skip_special_tokens: bool,
    pub spaces_between_special_tokens: bool,
    pub no_stop_trim: bool,
    pub stream_interval: Option<usize>,
    /// Token id (as a string, like OpenAI) to additive bias.
    pub logit_bias: Option<HashMap<String, f32>>,
    pub sampling_seed: Option<i64>,
    /// Arguments for the request's custom logit processor.
    pub custom_params: Option<serde_json::Map<String, serde_json::Value>>,
    /// The request's `watermark` object, unparsed (the server resolves it
    /// against `--watermark-config`). Never serialized or printed.
    #[serde(skip_serializing)]
    pub watermark: Option<RawWatermark>,
}

/// A `watermark` field as sent; its `Debug` hides the key.
#[derive(Clone, PartialEq, Deserialize)]
#[serde(transparent)]
pub struct RawWatermark(pub serde_json::Value);

impl std::fmt::Debug for RawWatermark {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RawWatermark(<redacted>)")
    }
}

impl Default for SamplingParams {
    fn default() -> Self {
        SamplingParams {
            max_new_tokens: Some(128),
            stop: None,
            stop_regex: None,
            stop_token_ids: None,
            temperature: 1.0,
            top_p: 1.0,
            top_k: -1,
            min_p: 0.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            repetition_penalty: 1.0,
            min_new_tokens: 0,
            n: 1,
            json_schema: None,
            regex: None,
            ebnf: None,
            structural_tag: None,
            ignore_eos: false,
            skip_special_tokens: true,
            spaces_between_special_tokens: true,
            no_stop_trim: false,
            stream_interval: None,
            logit_bias: None,
            sampling_seed: None,
            custom_params: None,
            watermark: None,
        }
    }
}

/// SGLang's limits on `stop_regex`.
pub const MAX_STOP_REGEX_LEN: usize = 256;
pub const MAX_STOP_REGEX_COUNT: usize = 32;

/// Why sampling parameters were rejected (SGLang raises `ValueError`).
#[derive(Debug, Clone, PartialEq)]
pub struct InvalidParams(pub String);

impl std::fmt::Display for InvalidParams {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for InvalidParams {}

impl SamplingParams {
    /// SGLang's `__post_init__`: temperature 0 becomes greedy (`top_k = 1`),
    /// `top_k = -1` keeps every token, and empty constraints are dropped.
    pub fn normalize(&mut self) {
        // Only 0 <= t < eps is greedy; a negative value is left for verify.
        if (0.0..SAMPLING_EPS).contains(&self.temperature) {
            self.temperature = 1.0;
            self.top_k = 1;
        }
        if self.top_k == -1 {
            self.top_k = TOP_K_ALL;
        }
        for c in [
            &mut self.json_schema,
            &mut self.regex,
            &mut self.ebnf,
            &mut self.structural_tag,
        ] {
            if c.as_deref() == Some("") {
                *c = None;
            }
        }
    }

    pub fn is_greedy(&self) -> bool {
        self.top_k == 1 || self.temperature < SAMPLING_EPS
    }

    pub fn stop_regexes(&self) -> Vec<String> {
        self.stop_regex
            .clone()
            .map(OneOrMany::into_vec)
            .unwrap_or_default()
    }

    pub fn stop_strings(&self) -> Vec<String> {
        self.stop
            .clone()
            .map(OneOrMany::into_vec)
            .unwrap_or_default()
    }

    /// SGLang's `verify`, run after [`SamplingParams::normalize`].
    pub fn verify(&self, vocab_size: usize) -> Result<(), InvalidParams> {
        let err = |m: String| Err(InvalidParams(m));
        if self.n == 0 {
            return err("n must be at least 1".into());
        }
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return err(format!(
                "temperature must be a non-negative finite number, got {}.",
                self.temperature
            ));
        }
        if !(self.top_p > 0.0 && self.top_p <= 1.0) {
            return err(format!("top_p must be in (0, 1], got {}.", self.top_p));
        }
        if !(0.0..=1.0).contains(&self.min_p) {
            return err(format!("min_p must be in [0, 1], got {}.", self.min_p));
        }
        if self.top_k < 1 {
            return err(format!(
                "top_k must be -1 (disable) or at least 1, got {}.",
                self.top_k
            ));
        }
        if !(-2.0..=2.0).contains(&self.frequency_penalty) {
            return err(format!(
                "frequency_penalty must be in [-2, 2], got {}.",
                self.frequency_penalty
            ));
        }
        if !(-2.0..=2.0).contains(&self.presence_penalty) {
            return err(format!(
                "presence_penalty must be in [-2, 2], got {}.",
                self.presence_penalty
            ));
        }
        if !(self.repetition_penalty > 0.0 && self.repetition_penalty <= 2.0) {
            return err(format!(
                "repetition_penalty must be in (0, 2] (1.0 = no penalty), got {}.",
                self.repetition_penalty
            ));
        }
        if let Some(max) = self.max_new_tokens {
            if self.min_new_tokens > max {
                return err(format!(
                    "min_new_tokens must be in [0, max_new_tokens({max})], got {}.",
                    self.min_new_tokens
                ));
            }
        }
        if let Some(bias) = &self.logit_bias {
            for (k, v) in bias {
                match k.parse::<usize>() {
                    Ok(id) if id < vocab_size => {}
                    _ => {
                        return err(format!(
                            "logit_bias must has keys in [0, {}], got {k}.",
                            vocab_size - 1
                        ))
                    }
                }
                if !v.is_finite() || v.abs() > LOGIT_BIAS_ABS_MAX {
                    return err(format!(
                        "logit_bias values must be finite numbers with magnitude <= 1e30, got {v} for token {k}."
                    ));
                }
            }
        }
        let regexes = self.stop_regexes();
        if regexes.len() > MAX_STOP_REGEX_COUNT {
            return err(format!(
                "at most {MAX_STOP_REGEX_COUNT} stop_regex patterns are allowed, got {}",
                regexes.len()
            ));
        }
        for r in &regexes {
            if r.len() > MAX_STOP_REGEX_LEN {
                return err(format!(
                    "stop_regex is {} bytes, over the {MAX_STOP_REGEX_LEN}-byte limit",
                    r.len()
                ));
            }
        }
        let constraints = [
            &self.json_schema,
            &self.regex,
            &self.ebnf,
            &self.structural_tag,
        ]
        .iter()
        .filter(|c| c.is_some())
        .count();
        if constraints > 1 {
            return err(
                "Only one of regex, json_schema, ebnf, or structural_tag can be set.".into(),
            );
        }
        Ok(())
    }

    /// Parsed `logit_bias` (call after [`SamplingParams::verify`]).
    pub fn logit_bias_ids(&self) -> Vec<(u32, f32)> {
        let mut v: Vec<(u32, f32)> = self
            .logit_bias
            .iter()
            .flatten()
            .filter_map(|(k, b)| Some((k.parse().ok()?, *b)))
            .collect();
        v.sort_by_key(|(id, _)| *id);
        v
    }

    pub fn uses_penalties(&self) -> bool {
        self.frequency_penalty != 0.0
            || self.presence_penalty != 0.0
            || self.repetition_penalty != 1.0
            || self.min_new_tokens > 0
    }
}
