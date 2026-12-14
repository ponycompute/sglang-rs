//! Aaronson-Gumbel text watermarking, after SGLang's
//! `srt/sampling/watermarking/` (`gumbel/algorithm.py`, `gumbel/detector.py`,
//! `config.py` and `gumbel/adapter.py`).
//!
//! After penalties, bias, grammar masks, temperature and top-k/top-p/min-p
//! truncation leave probabilities `p[t]`, a watermarked position picks
//! `argmax_t log(u[t]) / p[t]`, where `u[t]` is a uniform value hashed from the
//! key, the last `context_window` tokens and `t`. That picks `t` with
//! probability `p[t]`, so the output distribution is unchanged, and a detector
//! with the key can test the text for the bias. The hash contract (MurmurHash3
//! x86 32-bit mix and finalizer) is SGLang's, so its detector scores text from
//! this server and the other way round.
//!
//! SynthID (`--watermark-algorithm synthid`) is not ported.

use std::collections::HashSet;

use serde_json::{Map, Value};

/// Largest context window a server may configure.
pub const MAX_WATERMARK_CONTEXT_WINDOW: usize = 64;
/// Distinct contexts a request watermarks at most (and the detector's default
/// prefix length).
pub const MAX_WATERMARKED_CONTEXTS_PER_REQUEST: usize = 4096;
const MAX_CONFIG_BYTES: usize = 4096;
const UINT32_SCALE: f64 = 4294967296.0;

fn mix(state: u32, value: u32) -> u32 {
    let mut v = value.wrapping_mul(0xcc9e2d51);
    v = v.rotate_left(15);
    v = v.wrapping_mul(0x1b873593);
    let s = (state ^ v).rotate_left(13);
    s.wrapping_mul(5).wrapping_add(0xe6546b64)
}

fn fmix32(mut v: u32) -> u32 {
    v ^= v >> 16;
    v = v.wrapping_mul(0x85ebca6b);
    v ^= v >> 13;
    v = v.wrapping_mul(0xc2b2ae35);
    v ^ (v >> 16)
}

/// `fmix32(mix(...mix(0, c_1)..., c_L) XOR 4L)`.
pub fn hash_context(tokens: &[u32]) -> u32 {
    let s = tokens.iter().fold(0, |s, &t| mix(s, t));
    fmix32(s ^ (4 * tokens.len() as u32))
}

/// The hash behind `u` for `token` after a context.
pub fn watermark_hash(key: u64, context_hash: u32, token: u32) -> u32 {
    let mut s = mix(0, key as u32);
    s = mix(s, (key >> 32) as u32);
    s = mix(s, context_hash);
    s = mix(s, token);
    fmix32(s ^ 16)
}

/// The dual-key coin: key A is used when it is below the mixing threshold.
pub fn position_coin(key_a: u64, key_b: u64, context_hash: u32) -> u32 {
    let mut s = mix(0, key_a as u32);
    s = mix(s, (key_a >> 32) as u32);
    s = mix(s, key_b as u32);
    s = mix(s, (key_b >> 32) as u32);
    s = mix(s, context_hash);
    fmix32(s ^ 20)
}

/// `log(u)` for `u = (hash + 0.5) / 2^32`, kept precise near one (where
/// `u` itself would round to 1.0) by `log1p(-(2^32 - hash - 0.5) / 2^32)`.
pub fn log_uniform(hash: u32) -> f64 {
    if hash < (1 << 31) {
        ((hash as f64 + 0.5) / UINT32_SCALE).ln()
    } else {
        (-((u32::MAX - hash) as f64 + 0.5) / UINT32_SCALE).ln_1p()
    }
}

/// `-log(1 - u)`, the detector's per-context score (exponential(1) under
/// the null hypothesis).
fn detector_score(hash: u32) -> f64 {
    -(-((hash as f64 + 0.5) / UINT32_SCALE)).ln_1p()
}

/// A key: 1 to 16 hex digits with an optional `0x` prefix.
pub fn parse_watermark_key(value: &str) -> Result<u64, String> {
    let digits = value
        .strip_prefix("0x")
        .or_else(|| value.strip_prefix("0X"))
        .unwrap_or(value);
    if !(1..=16).contains(&digits.len()) {
        return Err("watermark key must contain 1 to 16 hex digits".into());
    }
    if !digits.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err("watermark key must contain only hex digits".into());
    }
    u64::from_str_radix(digits, 16).map_err(|e| e.to_string())
}

/// `--watermark-config`, resolved (SGLang's `WatermarkServerConfig` plus
/// its defaults).
#[derive(Clone, PartialEq)]
pub struct WatermarkServerConfig {
    pub key: Option<u64>,
    pub key_b: Option<u64>,
    pub context_window: usize,
    pub mixing_probability: f64,
    pub max_probability: f64,
    pub default_enabled: bool,
    pub enforce_all: bool,
}

impl std::fmt::Debug for WatermarkServerConfig {
    // Keys never reach logs.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let r = |k: &Option<u64>| if k.is_some() { "<redacted>" } else { "None" };
        f.debug_struct("WatermarkServerConfig")
            .field("key", &r(&self.key))
            .field("key_b", &r(&self.key_b))
            .field("context_window", &self.context_window)
            .field("mixing_probability", &self.mixing_probability)
            .field("max_probability", &self.max_probability)
            .field("default_enabled", &self.default_enabled)
            .field("enforce_all", &self.enforce_all)
            .finish()
    }
}

impl Default for WatermarkServerConfig {
    fn default() -> Self {
        Self {
            key: None,
            key_b: None,
            context_window: 4,
            mixing_probability: 0.5,
            max_probability: 1.0,
            default_enabled: false,
            enforce_all: false,
        }
    }
}

const GUMBEL_FIELDS: [&str; 7] = [
    "key",
    "key_b",
    "context_window",
    "mixing_probability",
    "max_probability",
    "default_enabled",
    "enforce_all",
];
const SYNTHID_FIELDS: [&str; 5] = [
    "keys",
    "ngram_len",
    "num_candidates",
    "context_history_size",
    "skip_first_ngram_calls",
];

impl WatermarkServerConfig {
    /// `load_watermark_config` followed by `check_server_args`: `source` is
    /// inline JSON when it starts with `{`, otherwise a file path.
    pub fn load(source: &str) -> Result<Self, String> {
        let payload = if source.trim_start().starts_with('{') {
            source.to_string()
        } else {
            read_config_file(source)?
        };
        if payload.len() > MAX_CONFIG_BYTES {
            return Err("watermark config exceeds 4096 bytes".into());
        }
        let raw: Value = serde_json::from_str(&payload)
            .map_err(|_| "failed to read watermark config JSON".to_string())?;
        let Value::Object(raw) = raw else {
            return Err("watermark config must be a JSON object".into());
        };
        Self::from_map(&raw)
    }

    fn from_map(raw: &Map<String, Value>) -> Result<Self, String> {
        if raw
            .keys()
            .any(|k| !GUMBEL_FIELDS.contains(&k.as_str()) && !SYNTHID_FIELDS.contains(&k.as_str()))
        {
            return Err("watermark config contains unknown fields".into());
        }
        let mut set: Vec<&str> = raw
            .iter()
            .filter(|(k, v)| !v.is_null() && SYNTHID_FIELDS.contains(&k.as_str()))
            .map(|(k, _)| k.as_str())
            .collect();
        if !set.is_empty() {
            set.sort();
            return Err(format!(
                "watermark config fields {set:?} are not supported with --watermark-algorithm gumbel"
            ));
        }
        let get = |k: &str| raw.get(k).filter(|v| !v.is_null());
        let key = |k: &str| -> Result<Option<u64>, String> {
            match get(k) {
                None => Ok(None),
                Some(Value::String(s)) => parse_watermark_key(s).map(Some),
                Some(_) => Err("watermark key must be a hex string".into()),
            }
        };
        let mut c = Self {
            key: key("key")?,
            key_b: key("key_b")?,
            ..Self::default()
        };
        if let Some(v) = get("context_window") {
            match v.as_u64() {
                Some(n)
                    if (1..=MAX_WATERMARK_CONTEXT_WINDOW as u64).contains(&n) && !v.is_f64() =>
                {
                    c.context_window = n as usize
                }
                _ => {
                    return Err(
                        "watermark config context_window must be an integer from 1 to 64".into(),
                    )
                }
            }
        }
        for (name, slot) in [
            ("mixing_probability", &mut c.mixing_probability),
            ("max_probability", &mut c.max_probability),
        ] {
            if let Some(v) = get(name) {
                *slot = v
                    .as_f64()
                    .ok_or_else(|| format!("watermark config {name} must be a number"))?;
            }
        }
        for (name, slot) in [
            ("default_enabled", &mut c.default_enabled),
            ("enforce_all", &mut c.enforce_all),
        ] {
            if let Some(v) = get(name) {
                *slot = v
                    .as_bool()
                    .ok_or_else(|| format!("watermark config {name} must be a boolean"))?;
            }
        }
        c.check()?;
        Ok(c)
    }

    /// `gumbel/adapter.py::check_server_args`.
    pub fn check(&self) -> Result<(), String> {
        if self.key_b.is_some() && self.key.is_none() {
            return Err("watermark key_b requires a server key".into());
        }
        if !(self.mixing_probability > 0.0 && self.mixing_probability < 1.0) {
            return Err("watermark mixing_probability must be strictly between 0 and 1".into());
        }
        if self.key_b.is_none() && self.mixing_probability != 0.5 {
            return Err("watermark mixing_probability requires key_b".into());
        }
        if !(self.max_probability > 0.0 && self.max_probability <= 1.0) {
            return Err("watermark max_probability must be greater than 0 and at most 1".into());
        }
        if (self.default_enabled || self.enforce_all) && self.key.is_none() {
            return Err("watermark default_enabled and enforce_all require a server key".into());
        }
        Ok(())
    }

    /// `resolve_watermark_request`: the watermark settings for a request
    /// with this (already parsed) `watermark` field, or `None` when it is
    /// not watermarked. `server_enabled` is `--enable-watermark`.
    pub fn resolve(
        server: Option<&Self>,
        request: Option<&WatermarkRequest>,
    ) -> Result<Option<WatermarkSettings>, String> {
        let default = Self::default();
        let cfg = server.unwrap_or(&default);
        let context_window = match request.and_then(|r| r.context_window) {
            Some(w) if w > cfg.context_window => {
                return Err("request watermark context_window cannot exceed the server's watermark context_window".into())
            }
            Some(w) => w,
            None => cfg.context_window,
        };
        let request_key = match request {
            None => {
                if !(cfg.default_enabled || cfg.enforce_all) {
                    return Ok(None);
                }
                None
            }
            Some(r) if r.enabled == Some(false) => {
                if r.key.is_some() {
                    return Err(
                        "request watermark key cannot be combined with enabled=false".into(),
                    );
                }
                if cfg.enforce_all {
                    return Err("request watermark enabled=false is not allowed when the server sets watermark enforce_all".into());
                }
                return Ok(None);
            }
            Some(r) => {
                if r.enabled != Some(true) && r.key.is_none() {
                    return Err("request watermark must set enabled or key".into());
                }
                r.key
            }
        };
        if server.is_none() {
            return Err(
                "request watermarking requires the server to enable --enable-watermark".into(),
            );
        }
        let key = request_key.or(cfg.key).ok_or_else(|| {
            "request watermark enabled=true requires a server default key or request key"
                .to_string()
        })?;
        Ok(Some(WatermarkSettings {
            key,
            key_b: cfg.key_b,
            mixing_threshold: (cfg.mixing_probability * UINT32_SCALE) as u64,
            context_window,
            max_probability: cfg.max_probability,
        }))
    }
}

fn read_config_file(path: &str) -> Result<String, String> {
    let fail = || "failed to read watermark config JSON".to_string();
    let path = if let Some(rest) = path.strip_prefix("~/") {
        std::path::PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(rest)
    } else {
        std::path::PathBuf::from(path)
    };
    let meta = std::fs::metadata(&path).map_err(|_| fail())?;
    if !meta.is_file() {
        return Err("watermark config must be a readable regular file".into());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if meta.permissions().mode() & 0o077 != 0 {
            eprintln!(
                "warning: watermark config is readable by group or other users; restrict it to the server account"
            );
        }
    }
    let bytes = std::fs::read(&path).map_err(|_| fail())?;
    String::from_utf8(bytes).map_err(|_| fail())
}

/// A request's `watermark` object (`WatermarkRequestConfig`).
#[derive(Clone, Default, PartialEq)]
pub struct WatermarkRequest {
    pub enabled: Option<bool>,
    pub key: Option<u64>,
    pub context_window: Option<usize>,
}

impl std::fmt::Debug for WatermarkRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WatermarkRequest")
            .field("enabled", &self.enabled)
            .field("key", &self.key.map(|_| "<redacted>"))
            .field("context_window", &self.context_window)
            .finish()
    }
}

impl WatermarkRequest {
    /// `normalize_watermark_request`: `null` is no field.
    pub fn parse(value: &Value) -> Result<Option<Self>, String> {
        let obj = match value {
            Value::Null => return Ok(None),
            Value::Object(o) => o,
            _ => return Err("watermark must be an object".into()),
        };
        if obj
            .keys()
            .any(|k| !["enabled", "key", "context_window"].contains(&k.as_str()))
        {
            return Err("watermark contains unknown fields".into());
        }
        let mut r = Self::default();
        match obj.get("enabled") {
            None | Some(Value::Null) => {}
            Some(Value::Bool(b)) => r.enabled = Some(*b),
            Some(_) => return Err("watermark enabled must be a boolean".into()),
        }
        match obj.get("key") {
            None | Some(Value::Null) => {}
            Some(Value::String(s)) => r.key = Some(parse_watermark_key(s)?),
            Some(_) => return Err("watermark key must be a hex string".into()),
        }
        match obj.get("context_window") {
            None | Some(Value::Null) => {}
            Some(v) => match v.as_u64() {
                Some(n) if n >= 1 && !v.is_f64() => r.context_window = Some(n as usize),
                _ => return Err("watermark context_window must be a positive integer".into()),
            },
        }
        Ok(Some(r))
    }
}

/// The resolved settings of one watermarked request.
#[derive(Clone, PartialEq)]
pub struct WatermarkSettings {
    pub key: u64,
    pub key_b: Option<u64>,
    /// `floor(mixing_probability * 2^32)`.
    pub mixing_threshold: u64,
    pub context_window: usize,
    pub max_probability: f64,
}

impl std::fmt::Debug for WatermarkSettings {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WatermarkSettings")
            .field("key", &"<redacted>")
            .field("key_b", &self.key_b.map(|_| "<redacted>"))
            .field("context_window", &self.context_window)
            .field("max_probability", &self.max_probability)
            .finish()
    }
}

/// Per-request runtime state: the contexts already forced, and for each
/// output token the context it forced (so a rollback can undo it).
#[derive(Debug, Clone)]
pub struct Watermark {
    pub settings: WatermarkSettings,
    seen: HashSet<u32>,
    forced: Vec<Option<u32>>,
    limit: usize,
}

impl Watermark {
    pub fn new(settings: WatermarkSettings) -> Self {
        Self::with_limit(settings, MAX_WATERMARKED_CONTEXTS_PER_REQUEST)
    }

    /// `limit` is `min(4096, per-request token capacity)`.
    pub fn with_limit(settings: WatermarkSettings, limit: usize) -> Self {
        Self {
            settings,
            seen: HashSet::new(),
            forced: Vec::new(),
            limit: limit.clamp(1, MAX_WATERMARKED_CONTEXTS_PER_REQUEST),
        }
    }

    /// Contexts forced so far.
    pub fn forced_contexts(&self) -> usize {
        self.seen.len()
    }

    /// The context hash this position would force, or `None` when the
    /// position samples normally (empty context, repeated context, budget
    /// used up).
    pub fn candidate(&self, history: &[u32]) -> Option<u32> {
        if history.is_empty() || self.seen.len() >= self.limit {
            return None;
        }
        let h = self.settings.context_window.min(history.len());
        let ctx = hash_context(&history[history.len() - h..]);
        (!self.seen.contains(&ctx)).then_some(ctx)
    }

    /// Picks `argmax log(u) / p` over the truncated, renormalized
    /// distribution `probs` (token, probability), or returns `None` when the
    /// entropy gate (`max_probability`) leaves the position to ordinary
    /// sampling. Ties go to the lowest token id.
    pub fn select(&self, ctx: u32, probs: &[(usize, f64)]) -> Option<u32> {
        let top = probs.iter().map(|p| p.1).fold(0.0, f64::max);
        if top > self.settings.max_probability {
            return None;
        }
        let s = &self.settings;
        let key = match s.key_b {
            Some(b) if (position_coin(s.key, b, ctx) as u64) >= s.mixing_threshold => b,
            _ => s.key,
        };
        let mut best: Option<(f64, usize)> = None;
        for &(t, p) in probs {
            if p <= 0.0 {
                continue;
            }
            // SGLang scores in fp32.
            let score = (log_uniform(watermark_hash(key, ctx, t as u32)) as f32 / p as f32) as f64;
            let better = match best {
                None => true,
                Some((bs, bt)) => score > bs || (score == bs && t < bt),
            };
            if better {
                best = Some((score, t));
            }
        }
        best.map(|(_, t)| t as u32)
    }

    /// Records the token sampled at this position: `forced` is the context
    /// that was forced, if any.
    pub fn commit(&mut self, forced: Option<u32>) {
        if let Some(c) = forced {
            self.seen.insert(c);
        }
        self.forced.push(forced);
    }

    /// Undoes the last `n` committed positions.
    pub fn rollback(&mut self, n: usize) {
        for _ in 0..n {
            if let Some(Some(c)) = self.forced.pop() {
                self.seen.remove(&c);
            }
        }
    }
}

/// One statistic of a detection (`WatermarkStatistics`).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct WatermarkStatistics {
    pub num_contexts: usize,
    pub score: f64,
    pub z_score: f64,
    pub p_value: f64,
    pub log_p_value: f64,
}

/// `log P(Gamma(shape, 1) > score)`, summing the Poisson terms in log space.
fn gamma_log_survival(score: f64, shape: usize) -> f64 {
    if score == 0.0 {
        return 0.0;
    }
    let ls = score.ln();
    let mut lg = 0.0;
    let terms: Vec<f64> = (0..shape)
        .map(|k| {
            if k > 0 {
                lg += (k as f64).ln();
            }
            k as f64 * ls - lg
        })
        .collect();
    let peak = terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = terms.iter().map(|t| (t - peak).exp()).sum();
    (-score + peak + sum.ln()).min(0.0)
}

impl WatermarkStatistics {
    pub fn from_scores(scores: &[f64]) -> Self {
        let n = scores.len();
        if n == 0 {
            return Self {
                num_contexts: 0,
                score: 0.0,
                z_score: 0.0,
                p_value: 1.0,
                log_p_value: 0.0,
            };
        }
        let score: f64 = scores.iter().sum();
        let log_p = gamma_log_survival(score, n);
        Self {
            num_contexts: n,
            score,
            z_score: (score - n as f64) / (n as f64).sqrt(),
            p_value: log_p.exp(),
            log_p_value: log_p,
        }
    }
}

/// `WatermarkDetection`.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct WatermarkDetection {
    pub combined: WatermarkStatistics,
    pub key_a_all_positions: WatermarkStatistics,
    pub key_b_all_positions: Option<WatermarkStatistics>,
    pub key_a_partition: Option<WatermarkStatistics>,
    pub key_b_partition: Option<WatermarkStatistics>,
    pub prefix_limit_reached: bool,
    pub tokens_examined: usize,
    pub repeated_contexts: usize,
    pub skipped_initial_tokens: usize,
}

/// `WatermarkDetector`: scores token ids for the bias a key leaves.
#[derive(Clone)]
pub struct WatermarkDetector {
    key_a: u64,
    key_b: Option<u64>,
    mixing_threshold: u64,
    pub context_window: usize,
    pub max_contexts: usize,
}

impl WatermarkDetector {
    pub fn new(
        key: u64,
        key_b: Option<u64>,
        mixing_probability: f64,
        context_window: usize,
        max_contexts: usize,
    ) -> Result<Self, String> {
        if !(mixing_probability > 0.0 && mixing_probability < 1.0) {
            return Err("watermark mixing probability must be strictly between 0 and 1".into());
        }
        if !(1..=MAX_WATERMARK_CONTEXT_WINDOW).contains(&context_window) {
            return Err("context_window must be an integer from 1 to 64".into());
        }
        if !(1..=MAX_WATERMARKED_CONTEXTS_PER_REQUEST).contains(&max_contexts) {
            return Err("max_contexts must be an integer from 1 to 4096".into());
        }
        Ok(Self {
            key_a: key,
            key_b,
            mixing_threshold: (mixing_probability * UINT32_SCALE) as u64,
            context_window,
            max_contexts,
        })
    }

    pub fn detect_tokens(&self, token_ids: &[u32], prompt_token_ids: &[u32]) -> WatermarkDetection {
        let h = self.context_window;
        let p0 = prompt_token_ids.len().saturating_sub(h);
        let mut tokens = prompt_token_ids[p0..].to_vec();
        tokens.extend_from_slice(token_ids);
        let start = prompt_token_ids.len().min(h);
        let first = if prompt_token_ids.is_empty() {
            h.min(token_ids.len())
        } else {
            start
        };
        let mut seen: HashSet<&[u32]> = HashSet::new();
        let (mut sa, mut sb, mut pa, mut pb) = (vec![], vec![], vec![], vec![]);
        let mut repeated = 0;
        let mut examined = first - start;
        for pos in first..tokens.len() {
            examined = pos - start + 1;
            let ctx = &tokens[pos.saturating_sub(h)..pos];
            if !seen.insert(ctx) {
                repeated += 1;
                continue;
            }
            let ch = hash_context(ctx);
            let a = detector_score(watermark_hash(self.key_a, ch, tokens[pos]));
            sa.push(a);
            if let Some(kb) = self.key_b {
                let b = detector_score(watermark_hash(kb, ch, tokens[pos]));
                sb.push(b);
                if (position_coin(self.key_a, kb, ch) as u64) < self.mixing_threshold {
                    pa.push(a);
                } else {
                    pb.push(b);
                }
            }
            if seen.len() == self.max_contexts {
                break;
            }
        }
        let dual = self.key_b.is_some();
        let stats = WatermarkStatistics::from_scores;
        let combined = if dual {
            let mut all = pa.clone();
            all.extend_from_slice(&pb);
            stats(&all)
        } else {
            stats(&sa)
        };
        WatermarkDetection {
            combined,
            key_a_all_positions: stats(&sa),
            key_b_all_positions: dual.then(|| stats(&sb)),
            key_a_partition: dual.then(|| stats(&pa)),
            key_b_partition: dual.then(|| stats(&pb)),
            prefix_limit_reached: seen.len() == self.max_contexts,
            tokens_examined: examined,
            repeated_contexts: repeated,
            skipped_initial_tokens: first - start,
        }
    }
}
