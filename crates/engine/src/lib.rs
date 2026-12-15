//! The engine loop (SGLang's `Scheduler.event_loop_normal` /
//! `event_loop_overlap` with its `TpModelWorker` and detokenizer): plans a
//! forward pass, runs it, samples, and turns tokens into streamed text with
//! stop handling.
//!
//! The scheduler, detokenizer and finish checks run on the caller's thread.
//! The model and the per-request sampling state live in a runner: on the same
//! thread, or with overlap scheduling on its own thread, one pass ahead of
//! the results being processed.

mod draft;
mod eagle;
mod lora_registry;
mod ngram;
mod runner;
mod stop_regex;

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;

use lora_registry::{read_adapter, LoraRegistry};
use sglang_grammar::{GrammarBackend, GrammarConfig, GrammarSpec};
pub use sglang_model::KvDtype;
use sglang_model::{Device, Llama, LoraAdapter, ModelConfig};
use sglang_multimodal::{
    expand_media_tokens, mrope_positions_media, MediaItem, Modality, MropeItem, MropeSpec,
    MultimodalInputs,
};
use sglang_sampling::{
    check_finish, stop_tokens, CustomLogitProcessor, FinishReason, SamplingParams, SplitMix64,
    WatermarkSettings,
};
use sglang_scheduler::{ForwardBatch, Request, Scheduler, SchedulerConfig, SchedulerError};
pub use sglang_scheduler::{HiCacheConfig, HiCacheStats, StorageConfig};
use sglang_tokenizer::{IncrementalDetokenizer, StopMatch, StopStrings, Tokenizer};

pub use lora_registry::{LoraConfig, LoraInfo};
pub use ngram::{propose as ngram_propose, NgramConfig};
pub use runner::SampledToken;
use runner::{MmInit, RowKind, RowPlan, RowResult, Runner, RunnerMsg, SamplerInit, ScorePlan};

pub use sglang_grammar::Backend as GrammarBackendKind;
pub use sglang_multimodal;
pub use sglang_sampling;

/// Engine settings (the server arguments that shape the loop).
#[derive(Debug, Clone)]
pub struct EngineConfig {
    /// Scheduling and memory: KV pool size, chunked prefill, mixed chunk,
    /// priorities. `speculative_num_draft_tokens` is set from `speculative`.
    pub scheduler: SchedulerConfig,
    /// Run the model on its own thread one pass ahead
    /// (SGLang's overlap scheduler, on unless `--disable-overlap-schedule`).
    pub overlap: bool,
    /// N-gram speculative decoding. Not combined with overlap.
    pub speculative: Option<NgramConfig>,
    /// Grammar backend for structured output; `None` turns it off.
    pub grammar: Option<GrammarConfig>,
    /// Longest prompt plus output, in tokens. `None` uses the model's
    /// `max_position_embeddings`.
    pub context_length: Option<usize>,
    /// Seed for requests without `sampling_seed`.
    pub random_seed: u64,
    /// Batch-invariant execution: a request's tokens and logprobs do not
    /// depend on the rest of its batch or on chunking
    /// (`--enable-deterministic-inference`). Slower: every matmul runs one
    /// row at a time.
    pub deterministic_inference: bool,
    /// LoRA serving. The per-batch adapter limit is
    /// `scheduler.max_loras_per_batch`.
    pub lora: LoraConfig,
    /// How the target model's KV pool (and the host tier) store values
    /// (`--kv-cache-dtype`). Draft models keep f32 pools.
    pub kv_cache_dtype: KvDtype,
}

impl EngineConfig {
    pub fn new(kv_capacity: usize) -> Self {
        EngineConfig {
            scheduler: SchedulerConfig::new(kv_capacity, 16384),
            overlap: false,
            speculative: None,
            grammar: Some(GrammarConfig::default()),
            context_length: None,
            random_seed: 0,
            deterministic_inference: false,
            lora: LoraConfig::default(),
            kv_cache_dtype: KvDtype::F32,
        }
    }
}

/// A generation request (SGLang's `GenerateReqInput`, one prompt).
#[derive(Debug, Clone, Default)]
pub struct GenerateRequest {
    pub input_ids: Vec<u32>,
    pub sampling_params: SamplingParams,
    /// A constraint from the OpenAI layer (`response_format`, choices).
    /// When `None`, `json_schema` / `regex` / `ebnf` / `structural_tag` in
    /// the sampling params are used.
    pub constraint: Option<GrammarSpec>,
    pub return_logprob: bool,
    pub top_logprobs_num: usize,
    /// With `return_logprob`, also return logprobs of the prompt tokens
    /// from this position on (SGLang's `logprob_start_len`; `None` is -1).
    pub logprob_start_len: Option<usize>,
    pub priority: i64,
    /// Return a pooled hidden state instead of generating (an embedding
    /// request). Sampling params other than the length limit are ignored.
    pub embed: Option<Pooling>,
    /// With `return_logprob`, also return these tokens' logprobs at every
    /// sampled position (SGLang's `token_ids_logprob`, used by `/v1/score`).
    pub token_ids_logprob: Vec<u32>,
    /// Prefix-cache namespace (SGLang's `extra_key` and `cache_salt`):
    /// cached prefixes are shared only between requests with equal values.
    pub extra_key: Option<String>,
    pub cache_salt: Option<String>,
    /// Key for the routing-key schedule policy (SGLang's `routing_key`).
    pub routing_key: Option<String>,
    /// A built-in custom logit processor; its arguments are
    /// `sampling_params.custom_params`.
    pub custom_logit_processor: Option<CustomLogitProcessor>,
    /// Resolved text-watermark settings, or `None` for ordinary sampling.
    pub watermark: Option<WatermarkSettings>,
    /// The LoRA adapter to run with, by its loaded name (SGLang's
    /// `lora_path`).
    pub lora_path: Option<String>,
    /// The session this request is a turn of (for session cache
    /// references; the server assembles the turn's tokens).
    pub session_id: Option<String>,
    /// The data-parallel replica to run on (SGLang's `routed_dp_rank`).
    /// Read by the server's data-parallel router; the engine ignores it.
    pub routed_dp_rank: Option<i64>,
    /// Preprocessed images for a vision-language model, in prompt order.
    /// Each run of the model's image token in `input_ids` is one image's
    /// placeholder and is expanded to that image's token count (as
    /// SGLang's processor matches `<|vision_start|>(<|image_pad|>)+`).
    pub images: Vec<MediaItem>,
    /// Preprocessed videos, in prompt order, for runs of the model's video
    /// token (`<|video_pad|>`).
    pub videos: Vec<MediaItem>,
}

/// The radix-cache namespace of `extra_key` and `cache_salt`.
fn cache_namespace(extra_key: &Option<String>, cache_salt: &Option<String>) -> Option<String> {
    let k = extra_key.as_deref().filter(|k| !k.is_empty());
    let s = cache_salt.as_deref().filter(|s| !s.is_empty());
    (k.is_some() || s.is_some()).then(|| format!("{}\u{0}{}", k.unwrap_or(""), s.unwrap_or("")))
}

/// A request's images and videos, ready for the scheduler and the runner.
struct PreparedMedia {
    inputs: MultimodalInputs,
    /// M-RoPE position of each prompt token.
    positions: Vec<[u32; 3]>,
    /// Added to the index of each token after the prompt.
    delta: i64,
}

/// How an embedding is pooled from the final hidden states (SGLang's
/// `PoolingType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Pooling {
    /// The last token's hidden state (decoder embedding models).
    #[default]
    Last,
    /// The mean over every prompt position.
    Mean,
    /// The first token's hidden state.
    Cls,
}

/// An embedding being pooled across a request's extend chunks.
struct EmbedState {
    pooling: Pooling,
    dim: usize,
    /// The sum of the hidden states of positions `[0, covered)` (Mean), or
    /// the first (Cls) or last (Last) one.
    acc: Vec<f32>,
    covered: usize,
}

impl EmbedState {
    /// Adds the hidden states of an extend row starting at `start`.
    /// Positions that a retracted request recomputes count once.
    fn add(&mut self, start: usize, hidden: &[f32], last_chunk: bool) {
        if hidden.is_empty() {
            return;
        }
        let dim = self.dim;
        match self.pooling {
            Pooling::Last => {
                if last_chunk {
                    self.acc = hidden[hidden.len() - dim..].to_vec();
                }
            }
            Pooling::Cls => {
                if start == 0 && self.acc.is_empty() {
                    self.acc = hidden[..dim].to_vec();
                }
            }
            Pooling::Mean => {
                if self.acc.is_empty() {
                    self.acc = vec![0.0; dim];
                }
                for (i, row) in hidden.chunks_exact(dim).enumerate() {
                    if start + i < self.covered {
                        continue;
                    }
                    for (a, h) in self.acc.iter_mut().zip(row) {
                        *a += h;
                    }
                }
                self.covered = self.covered.max(start + hidden.len() / dim);
            }
        }
    }

    /// The pooled embedding (not normalized).
    fn result(&self) -> Vec<f32> {
        match self.pooling {
            Pooling::Mean => {
                let n = self.covered.max(1) as f32;
                self.acc.iter().map(|a| a / n).collect()
            }
            _ => self.acc.clone(),
        }
    }

    /// Which hidden states an extend row needs: all of them, the last one,
    /// or none (`None`).
    fn plan(&self, start: usize, sample: bool) -> Option<bool> {
        match self.pooling {
            Pooling::Last => sample.then_some(false),
            Pooling::Mean => Some(true),
            Pooling::Cls => (start == 0 && self.acc.is_empty()).then_some(true),
        }
    }
}

/// A prompt token's logprob (SGLang's `input_token_logprobs` entry). The
/// first scored position has none, since nothing before it is scored.
#[derive(Debug, Clone, PartialEq)]
pub struct PromptLogprob {
    pub token: u32,
    pub logprob: Option<f32>,
    pub top_logprobs: Vec<(u32, f32)>,
}

/// Why a request was refused before running.
#[derive(Debug, Clone, PartialEq)]
pub enum EngineError {
    InvalidRequest(String),
    Scheduler(SchedulerError),
    Runner(String),
}

impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EngineError::InvalidRequest(m) | EngineError::Runner(m) => f.write_str(m),
            EngineError::Scheduler(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for EngineError {}

/// Streamed output of one request after one step.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RequestOutput {
    pub rid: u64,
    /// Tokens generated in this step.
    pub token_ids: Vec<u32>,
    /// Text that can be shown now (held back while it may begin a stop
    /// string).
    pub text: String,
    /// Logprobs of `token_ids` when requested.
    pub logprobs: Vec<SampledToken>,
    /// Prompt logprobs, on the first output that carries tokens, when
    /// `logprob_start_len` was set.
    pub input_logprobs: Vec<PromptLogprob>,
    /// Set on the request's last output.
    pub finish_reason: Option<FinishReason>,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    /// Prompt tokens served from the prefix cache.
    pub cached_tokens: usize,
    /// The pooled embedding (not normalized), on an embedding request's
    /// only output.
    pub embedding: Option<Vec<f32>>,
}

/// A finished request, from [`Engine::generate`].
#[derive(Debug, Clone, PartialEq)]
pub struct Completion {
    pub rid: u64,
    pub text: String,
    pub token_ids: Vec<u32>,
    pub logprobs: Vec<SampledToken>,
    pub input_logprobs: Vec<PromptLogprob>,
    pub finish_reason: FinishReason,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub embedding: Option<Vec<f32>>,
}

/// Counters for `/get_server_info`-style reporting.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EngineStats {
    pub forward_passes: u64,
    pub prefill_tokens: u64,
    pub cached_tokens: u64,
    pub generated_tokens: u64,
    pub retractions: u64,
    pub spec_drafts: u64,
    pub spec_accepted: u64,
}

/// What the engine holds right now (SGLang's scheduler gauges).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EngineLoad {
    pub num_running_reqs: usize,
    pub num_queue_reqs: usize,
    /// KV slots held by requests.
    pub num_used_tokens: usize,
    pub max_total_num_tokens: usize,
}

struct ReqState {
    params: SamplingParams,
    prompt_len: usize,
    output_ids: Vec<u32>,
    detok: IncrementalDetokenizer,
    stops: StopStrings,
    stop_regexes: Vec<stop_regex::StopRegex>,
    eos: Vec<u32>,
    text: String,
    emitted: usize,
    return_logprob: bool,
    cached_tokens: Option<usize>,
    input_lp: Option<InputLp>,
    embed: Option<EmbedState>,
    /// The LoRA slot the request holds.
    lora: Option<usize>,
}

/// Prompt logprobs being collected for a request.
struct InputLp {
    /// `logprob_start_len`.
    start: usize,
    /// The original prompt.
    prompt: Vec<u32>,
    top_k: usize,
    /// One entry per prompt position from `start`; entry 0 stays `None`.
    vals: Vec<Option<SampledToken>>,
    sent: bool,
}

impl InputLp {
    /// The positions of an extend row `[start, start + len)` to score:
    /// position `q` predicts prompt token `q + 1`.
    fn plan(&self, row_start: usize, len: usize) -> Option<ScorePlan> {
        let lo = row_start.max(self.start);
        let hi = (row_start + len).min(self.prompt.len() - 1);
        (lo < hi).then(|| ScorePlan {
            from: lo - row_start,
            targets: self.prompt[lo + 1..hi + 1].to_vec(),
            top_k: self.top_k,
        })
    }

    /// Records scores from a row whose first target is at `first_target`.
    fn record(&mut self, first_target: usize, scores: Vec<SampledToken>) {
        for (i, s) in scores.into_iter().enumerate() {
            let k = first_target + i - self.start;
            if self.vals[k].is_none() {
                self.vals[k] = Some(s);
            }
        }
    }

    fn take(&mut self) -> Vec<PromptLogprob> {
        if self.sent {
            return Vec::new();
        }
        self.sent = true;
        self.prompt[self.start..]
            .iter()
            .zip(&self.vals)
            .map(|(&token, v)| PromptLogprob {
                token,
                logprob: v.as_ref().map(|s| s.logprob),
                top_logprobs: v
                    .as_ref()
                    .map(|s| s.top_logprobs.clone())
                    .unwrap_or_default(),
            })
            .collect()
    }
}

enum RunnerHandle {
    Local(Box<Runner>),
    Thread {
        tx: Sender<RunnerMsg>,
        rx: Receiver<Result<Vec<RowResult>, String>>,
        join: Option<JoinHandle<()>>,
    },
}

/// Rows of a pass the engine is waiting on.
struct InFlight {
    rows: Vec<Meta>,
}

/// What the engine planned for one row.
struct Meta {
    rid: u64,
    /// As scheduled (an embedding row runs without sampling, but its last
    /// chunk is still `Extend { sample: true }` here).
    kind: RowKind,
    /// The first prompt position scored, if any.
    first_target: Option<usize>,
    start: usize,
}

pub struct Engine {
    tokenizer: Arc<Tokenizer>,
    sched: Scheduler,
    runner: RunnerHandle,
    grammar: Option<GrammarBackend>,
    states: HashMap<u64, ReqState>,
    in_flight: VecDeque<InFlight>,
    local_result: Option<Result<Vec<RowResult>, String>>,
    /// Requests retracted while a pass holding a token for them was in
    /// flight; that token is dropped even if they are readmitted at once.
    stale: HashSet<u64>,
    eos: Vec<u32>,
    vocab_size: usize,
    /// Floats in an embedding: the hidden size, or the number of labels of
    /// a classification or reward model.
    hidden_size: usize,
    /// A classification or reward model: it only scores (last-token pooled
    /// head outputs) and cannot generate.
    classifier: bool,
    context_length: usize,
    next_rid: u64,
    clock: u64,
    random_seed: u64,
    speculative: bool,
    overlap: bool,
    stats: EngineStats,
    model_cfg: ModelConfig,
    device: Device,
    loras: LoraRegistry,
    /// The model has a vision tower.
    multimodal: bool,
    /// Drafts come from a standalone draft model (which takes no images or
    /// videos; EAGLE heads do).
    standalone_draft: bool,
}

impl Engine {
    pub fn new(
        model: Llama,
        tokenizer: Arc<Tokenizer>,
        cfg: EngineConfig,
    ) -> Result<Self, EngineError> {
        Self::with_draft_model(model, None, tokenizer, cfg)
    }

    /// An engine whose speculative drafts come from `draft`, a smaller model
    /// with the same vocabulary (SGLang's `STANDALONE` algorithm), instead
    /// of n-gram lookup. Needs `cfg.speculative` for the draft count.
    pub fn with_draft_model(
        mut model: Llama,
        draft: Option<Llama>,
        tokenizer: Arc<Tokenizer>,
        mut cfg: EngineConfig,
    ) -> Result<Self, EngineError> {
        if draft.is_some() && cfg.speculative.is_none() {
            return Err(EngineError::InvalidRequest(
                "a draft model needs speculative decoding settings".into(),
            ));
        }
        if cfg.deterministic_inference {
            model.set_deterministic(true);
        }
        if cfg.overlap && cfg.speculative.is_some() {
            return Err(EngineError::InvalidRequest(
                "speculative decoding runs without the overlap scheduler".into(),
            ));
        }
        cfg.lora.validate().map_err(EngineError::InvalidRequest)?;
        let mcfg = model.config().clone();
        let device = model.device().clone();
        let embed_dim = model.hidden_output_dim();
        let classifier = model.is_classifier();
        let multimodal = model.is_multimodal();
        let standalone_draft = draft.as_ref().is_some_and(|d| !d.is_eagle());
        let mut eos = mcfg.eos_token_ids();
        if eos.is_empty() {
            eos = tokenizer.eos_token_ids();
        }
        // Tokens the tokenizer says end generation too (SGLang's
        // `additional_stop_token_ids`: Ergo's message-closing id).
        for id in tokenizer.additional_stop_token_ids() {
            if !eos.contains(&id) {
                eos.push(id);
            }
        }
        let grammar = match cfg.grammar.take() {
            Some(mut g) => {
                g.vocab_size = Some(mcfg.vocab_size.max(tokenizer.vocab_size()));
                g.eos_token_ids.get_or_insert_with(|| eos.clone());
                Some(
                    GrammarBackend::new(&tokenizer, g)
                        .map_err(|e| EngineError::InvalidRequest(e.to_string()))?,
                )
            }
            None => None,
        };
        let mask_vocab = grammar
            .as_ref()
            .map(|g| g.vocab().vocab_size)
            .unwrap_or(mcfg.vocab_size);
        let ngram = cfg.speculative.unwrap_or_default();
        cfg.scheduler.speculative_num_draft_tokens =
            cfg.speculative.map(|s| s.num_draft_tokens).unwrap_or(0);
        let kv_capacity = cfg.scheduler.kv_capacity;
        let draft = match draft {
            Some(d) => {
                if d.config().vocab_size != mcfg.vocab_size {
                    return Err(EngineError::InvalidRequest(format!(
                        "the draft model's vocabulary ({}) differs from the target's ({})",
                        d.config().vocab_size,
                        mcfg.vocab_size
                    )));
                }
                let tree = cfg.speculative.is_some_and(|s| s.eagle_topk > 1);
                if tree && !d.is_eagle() {
                    return Err(EngineError::InvalidRequest(
                        "token-tree drafts (eagle topk > 1) need an EAGLE head".into(),
                    ));
                }
                if tree && cfg.deterministic_inference {
                    return Err(EngineError::InvalidRequest(
                        "token-tree drafts are not batch-invariant: use eagle topk 1 with deterministic inference".into(),
                    ));
                }
                if d.is_eagle3() {
                    // The head reads the target's residual stream at a few
                    // layers, not its final hidden state.
                    let layers = d.config().eagle3_capture_layers(mcfg.num_hidden_layers);
                    model
                        .set_aux_capture(layers)
                        .map_err(|e| EngineError::InvalidRequest(e.to_string()))?;
                }
                if d.is_eagle() {
                    let mut e = eagle::EagleDraft::new(d, kv_capacity);
                    e.set_deterministic(cfg.deterministic_inference);
                    Some(runner::Drafter::Eagle(e))
                } else {
                    let mut dm = draft::DraftModel::new(d, kv_capacity);
                    dm.set_deterministic(cfg.deterministic_inference);
                    debug_assert_eq!(dm.vocab_size(), mcfg.vocab_size);
                    Some(runner::Drafter::Model(dm))
                }
            }
            None => None,
        };
        let host_capacity = cfg.scheduler.hicache.as_ref().map(|h| h.host_capacity);
        let runner = Runner::new(
            model,
            kv_capacity,
            ngram,
            draft,
            mask_vocab,
            host_capacity,
            cfg.kv_cache_dtype,
        );
        let runner = if cfg.overlap {
            let (tx, worker_rx) = channel::<RunnerMsg>();
            let (worker_tx, rx) = channel();
            let join = std::thread::Builder::new()
                .name("sglang-runner".into())
                .spawn(move || {
                    let mut runner = runner;
                    for msg in worker_rx {
                        if let Some(r) = runner.handle(msg) {
                            if worker_tx.send(r).is_err() {
                                break;
                            }
                        }
                    }
                })
                .map_err(|e| EngineError::Runner(e.to_string()))?;
            RunnerHandle::Thread {
                tx,
                rx,
                join: Some(join),
            }
        } else {
            RunnerHandle::Local(Box::new(runner))
        };
        Ok(Engine {
            context_length: cfg.context_length.unwrap_or(mcfg.max_position_embeddings),
            vocab_size: mcfg.vocab_size,
            hidden_size: embed_dim,
            classifier,
            sched: Scheduler::new(cfg.scheduler),
            tokenizer,
            runner,
            grammar,
            states: HashMap::new(),
            in_flight: VecDeque::new(),
            local_result: None,
            stale: HashSet::new(),
            eos,
            next_rid: 1,
            clock: 0,
            random_seed: cfg.random_seed,
            speculative: cfg.speculative.is_some(),
            overlap: cfg.overlap,
            stats: EngineStats::default(),
            model_cfg: mcfg,
            device,
            loras: LoraRegistry::new(cfg.lora),
            multimodal,
            standalone_draft,
        })
    }

    pub fn tokenizer(&self) -> &Arc<Tokenizer> {
        &self.tokenizer
    }

    pub fn context_length(&self) -> usize {
        self.context_length
    }

    pub fn stats(&self) -> &EngineStats {
        &self.stats
    }

    /// Host-tier counters, when the hierarchical cache is on.
    pub fn hicache_stats(&self) -> Option<HiCacheStats> {
        self.sched.hicache_stats()
    }

    pub fn load(&self) -> EngineLoad {
        let (used, cap) = self.sched.kv_usage();
        EngineLoad {
            num_running_reqs: self.sched.num_running()
                + usize::from(self.sched.chunked().is_some()),
            num_queue_reqs: self.sched.num_waiting(),
            num_used_tokens: used,
            max_total_num_tokens: cap,
        }
    }

    pub fn eos_token_ids(&self) -> &[u32] {
        &self.eos
    }

    /// Requests not finished yet.
    pub fn num_unfinished(&self) -> usize {
        self.states.len()
    }

    pub fn has_work(&self) -> bool {
        !self.states.is_empty() || !self.in_flight.is_empty()
    }

    /// Whether the model is a classification or reward model (SGLang:
    /// `is_generation` false): requests must be embedding requests, and
    /// their result is the score head's output.
    pub fn is_classifier(&self) -> bool {
        self.classifier
    }

    /// Queues a request; returns its id.
    pub fn add_request(&mut self, mut req: GenerateRequest) -> Result<u64, EngineError> {
        if self.classifier {
            match req.embed {
                // Scores come from the last token, as SGLang's Pooler(LAST).
                Some(_) => req.embed = Some(Pooling::Last),
                None => {
                    return Err(EngineError::InvalidRequest(
                        "This model does not support generation; it is a classification or reward model".into(),
                    ))
                }
            }
        }
        let mm = if req.images.is_empty() && req.videos.is_empty() {
            None
        } else {
            let (ids, mm) = self.prepare_media(&req)?;
            req.input_ids = ids;
            Some(mm)
        };
        let mut params = req.sampling_params;
        params.normalize();
        params
            .verify(self.vocab_size)
            .map_err(|e| EngineError::InvalidRequest(e.0))?;
        let prompt_len = req.input_ids.len();
        if prompt_len == 0 {
            return Err(EngineError::InvalidRequest("the prompt is empty".into()));
        }
        if let Some(&t) = req
            .input_ids
            .iter()
            .find(|&&t| t as usize >= self.vocab_size)
        {
            return Err(EngineError::InvalidRequest(format!(
                "token id {t} is outside the vocabulary of {}",
                self.vocab_size
            )));
        }
        if prompt_len >= self.context_length {
            return Err(EngineError::InvalidRequest(format!(
                "the input ({prompt_len} tokens) is longer than the model's context length ({} tokens)",
                self.context_length
            )));
        }
        let room = self.context_length - prompt_len;
        let max_new = if req.embed.is_some() {
            1
        } else {
            params.max_new_tokens.unwrap_or(room).min(room)
        };
        params.max_new_tokens = Some(max_new);

        let spec = if req.embed.is_some() {
            None
        } else {
            req.constraint.or_else(|| constraint_from_params(&params))
        };
        let grammar =
            match spec {
                Some(spec) => {
                    let backend = self.grammar.as_ref().ok_or_else(|| {
                        EngineError::InvalidRequest("structured output is turned off".into())
                    })?;
                    Some(backend.get(&spec).map_err(|e| {
                        EngineError::InvalidRequest(format!("invalid grammar: {e}"))
                    })?)
                }
                None => None,
            };

        let stop_regexes = params
            .stop_regexes()
            .iter()
            .map(|p| stop_regex::StopRegex::new(p))
            .collect::<Result<Vec<_>, _>>()
            .map_err(EngineError::InvalidRequest)?;

        let logprob_start = if req.return_logprob && req.embed.is_none() {
            req.logprob_start_len
        } else {
            None
        };
        if let Some(s) = logprob_start {
            if s >= prompt_len {
                return Err(EngineError::InvalidRequest(format!(
                    "logprob_start_len ({s}) must be less than the input length ({prompt_len})"
                )));
            }
        }

        let lora = match req.lora_path.as_deref().filter(|p| !p.is_empty()) {
            Some(name) => Some(
                self.loras
                    .acquire(name)
                    .map_err(EngineError::InvalidRequest)?,
            ),
            None => None,
        };
        let mut namespace = cache_namespace(&req.extra_key, &req.cache_salt);
        if let Some(l) = lora {
            // SGLang appends the adapter id to `extra_key`.
            namespace = Some(format!(
                "{}\u{1}lora{}",
                namespace.unwrap_or_default(),
                l.id
            ));
        }

        // The scheduler and the prefix cache see each image's tokens as
        // pad values derived from the image (SGLang's `pad_input_ids`).
        let sched_ids = match &mm {
            Some(m) => {
                if let Some(ns) = m.inputs.cache_namespace() {
                    namespace = Some(format!("{}\u{2}{ns}", namespace.unwrap_or_default()));
                }
                m.inputs.pad_input_ids(&req.input_ids)
            }
            None => req.input_ids.clone(),
        };
        let rid = self.next_rid;
        self.next_rid += 1;
        self.clock += 1;
        let sreq = Request::new(rid, sched_ids, max_new.max(1), self.clock)
            .with_priority(req.priority)
            .with_extra_key(namespace)
            .with_lora_id(lora.map(|l| l.id))
            .with_routing_key(req.routing_key.clone())
            .with_session_id(req.session_id.clone())
            .with_max_prefix_len(match req.embed {
                // Every position's hidden state is needed, so nothing comes
                // from the cache.
                Some(Pooling::Mean | Pooling::Cls) => Some(0),
                _ => logprob_start,
            });
        if let Err(e) = self.sched.try_add_request(sreq) {
            if let Some(l) = lora {
                self.release_lora(Some(l.slot));
            }
            return Err(EngineError::Scheduler(e));
        }

        let init = SamplerInit {
            stop_tokens: stop_tokens(&params, &self.eos),
            grammar,
            rng: SplitMix64::for_request(params.sampling_seed, self.random_seed ^ rid),
            top_logprobs: if req.return_logprob {
                req.top_logprobs_num
            } else {
                0
            },
            token_ids_logprob: if req.return_logprob {
                req.token_ids_logprob.clone()
            } else {
                Vec::new()
            },
            prompt: req.input_ids.clone(),
            custom_logit_processor: req.custom_logit_processor,
            watermark: req.watermark.clone(),
            lora: lora.map(|l| l.slot),
            params: params.clone(),
            mm: mm.map(|m| MmInit {
                items: m.inputs.items,
                spans: m.inputs.offsets,
                positions: m.positions,
                delta: m.delta,
            }),
        };
        self.send(RunnerMsg::Add(rid, Box::new(init)));
        self.states.insert(
            rid,
            ReqState {
                stops: StopStrings::new(params.stop_strings()),
                stop_regexes,
                detok: IncrementalDetokenizer::new(&req.input_ids, params.skip_special_tokens),
                params,
                prompt_len,
                output_ids: Vec::new(),
                eos: self.eos.clone(),
                text: String::new(),
                emitted: 0,
                return_logprob: req.return_logprob,
                cached_tokens: None,
                input_lp: logprob_start.map(|start| InputLp {
                    start,
                    prompt: req.input_ids.clone(),
                    top_k: req.top_logprobs_num,
                    vals: vec![None; prompt_len - start],
                    sent: false,
                }),
                embed: req.embed.map(|pooling| EmbedState {
                    pooling,
                    dim: self.hidden_size,
                    acc: Vec::new(),
                    covered: 0,
                }),
                lora: lora.map(|l| l.slot),
            },
        );
        Ok(rid)
    }

    /// Expands a request's image and video placeholders and works out what
    /// its items need from the scheduler and the runner (SGLang's processor
    /// output: offsets, M-RoPE positions and their delta).
    fn prepare_media(
        &self,
        req: &GenerateRequest,
    ) -> Result<(Vec<u32>, PreparedMedia), EngineError> {
        let bad = |m: &str| EngineError::InvalidRequest(m.to_string());
        let cfg = &self.model_cfg;
        let (Some(vc), Some(image_id), true) =
            (&cfg.vision_config, cfg.image_token_id, self.multimodal)
        else {
            return Err(bad("this model does not take images or videos"));
        };
        if req.session_id.is_some() {
            return Err(bad("images and videos in sessions are not supported"));
        }
        if self.standalone_draft {
            return Err(bad(
                "images and videos are not supported with a standalone draft model",
            ));
        }
        if req.images.iter().any(|i| i.modality != Modality::Image)
            || req.videos.iter().any(|v| v.modality != Modality::Video)
        {
            return Err(bad("a video was given as an image or an image as a video"));
        }
        let merge = vc.spatial_merge_size;
        let count = |items: &[MediaItem]| -> Vec<usize> {
            items.iter().map(|i| i.num_tokens(merge)).collect()
        };
        let (ids, runs) = expand_media_tokens(
            &req.input_ids,
            image_id,
            &count(&req.images),
            cfg.video_token_id,
            &count(&req.videos),
        )
        .map_err(EngineError::InvalidRequest)?;
        let items: Vec<MediaItem> = runs
            .iter()
            .map(|r| match r.modality {
                Modality::Image => req.images[r.index].clone(),
                Modality::Video => req.videos[r.index].clone(),
            })
            .collect();
        let mrope: Vec<MropeItem> = items
            .iter()
            .map(|i| MropeItem {
                modality: i.modality,
                grid_thw: i.grid_thw,
                second_per_grid_t: i.second_per_grid_t,
            })
            .collect();
        let spec = MropeSpec {
            image_token_id: image_id,
            video_token_id: cfg.video_token_id,
            vision_start_token_id: cfg
                .vision_start_token_id
                .ok_or_else(|| bad("the model config has no vision_start_token_id"))?,
            merge_size: merge,
            // `Qwen2_5_VLVisionConfig`'s default is 4.
            tokens_per_second: cfg
                .is_qwen2_5_vl()
                .then(|| vc.tokens_per_second.unwrap_or(4.0) as f32),
        };
        let (positions, delta) =
            mrope_positions_media(&ids, &mrope, &spec).map_err(EngineError::InvalidRequest)?;
        Ok((
            ids,
            PreparedMedia {
                inputs: MultimodalInputs {
                    items,
                    offsets: runs.into_iter().map(|r| r.span).collect(),
                },
                positions,
                delta,
            },
        ))
    }

    /// Stops a request; its last output reports `Abort`.
    pub fn abort(&mut self, rid: u64) -> Option<RequestOutput> {
        let st = self.states.remove(&rid)?;
        self.sched.abort(rid);
        self.send(RunnerMsg::Free(rid));
        self.release_lora(st.lora);
        Some(RequestOutput {
            rid,
            token_ids: Vec::new(),
            text: String::new(),
            logprobs: Vec::new(),
            finish_reason: Some(FinishReason::Abort("aborted".into())),
            prompt_tokens: st.prompt_len,
            completion_tokens: st.output_ids.len(),
            cached_tokens: st.cached_tokens.unwrap_or(0),
            ..Default::default()
        })
    }

    /// Runs one loop iteration: plans and launches a pass, and processes
    /// the results of the pass before it (overlap) or of this one.
    pub fn step(&mut self) -> Result<Vec<RequestOutput>, EngineError> {
        let mut outputs = Vec::new();
        let batch = self.sched.schedule();
        let launched = match batch {
            Some(b) => {
                self.launch(b, &mut outputs);
                true
            }
            None => false,
        };
        let wait = if self.overlap {
            self.in_flight.len() > 1 || (!launched && !self.in_flight.is_empty())
        } else {
            !self.in_flight.is_empty()
        };
        if wait {
            let pass = self.in_flight.pop_front().expect("a pass in flight");
            let results = self.recv()?;
            self.process(pass, results, &mut outputs)?;
        }
        // Page writes a finish planned: their slots stay in the cache, and
        // no later pass can reuse them before this message is handled.
        let copies = self.sched.take_kv_copies();
        if !copies.is_empty() {
            self.send(RunnerMsg::CopyKv(copies));
        }
        Ok(outputs)
    }

    /// Runs `reqs` to completion and returns them in order.
    pub fn generate(&mut self, reqs: Vec<GenerateRequest>) -> Result<Vec<Completion>, EngineError> {
        let mut order = Vec::new();
        let mut acc: HashMap<u64, Completion> = HashMap::new();
        for r in reqs {
            let rid = self.add_request(r)?;
            order.push(rid);
        }
        let mut done = 0;
        let mut idle = 0;
        while done < order.len() {
            let outs = self.step()?;
            idle = if outs.is_empty() { idle + 1 } else { 0 };
            if idle > 10_000 {
                return Err(EngineError::Runner("the engine made no progress".into()));
            }
            for o in outs {
                let c = acc.entry(o.rid).or_insert_with(|| Completion {
                    rid: o.rid,
                    text: String::new(),
                    token_ids: Vec::new(),
                    logprobs: Vec::new(),
                    input_logprobs: Vec::new(),
                    finish_reason: FinishReason::Abort(String::new()),
                    prompt_tokens: o.prompt_tokens,
                    cached_tokens: 0,
                    embedding: None,
                });
                c.text.push_str(&o.text);
                c.token_ids.extend(&o.token_ids);
                c.logprobs.extend(o.logprobs);
                c.input_logprobs.extend(o.input_logprobs);
                c.cached_tokens = o.cached_tokens;
                if o.embedding.is_some() {
                    c.embedding = o.embedding;
                }
                if let Some(f) = o.finish_reason {
                    c.finish_reason = f;
                    done += 1;
                }
            }
        }
        Ok(order
            .into_iter()
            .map(|rid| acc.remove(&rid).expect("finished"))
            .collect())
    }

    /// Loads a PEFT adapter directory under `name` (SGLang's
    /// `/load_lora_adapter` and `--lora-paths`). `pinned` is recorded;
    /// every loaded adapter stays in memory here.
    pub fn load_lora(&mut self, name: &str, path: &str, pinned: bool) -> Result<(), EngineError> {
        if !self.loras.config.enabled {
            return Err(EngineError::InvalidRequest(
                "LoRA is not enabled; launch the server with --enable-lora or --lora-paths".into(),
            ));
        }
        let adapter = read_adapter(path, &self.model_cfg, &self.device)
            .map_err(EngineError::InvalidRequest)?;
        self.add_lora(name, path, pinned, adapter)
    }

    /// Adds an adapter that is already in memory.
    pub fn add_lora(
        &mut self,
        name: &str,
        path: &str,
        pinned: bool,
        adapter: LoraAdapter,
    ) -> Result<(), EngineError> {
        let info = LoraInfo {
            name: name.to_string(),
            path: path.to_string(),
            pinned,
        };
        let slot = self
            .loras
            .admit(&info, &adapter)
            .map_err(EngineError::InvalidRequest)?;
        self.send(RunnerMsg::SetLora(slot, Some(Arc::new(adapter))));
        Ok(())
    }

    /// Unloads an adapter by name. Requests already running on it finish
    /// with it; new requests naming it are refused.
    /// Starts tagging the KV of session `id`'s turns (with
    /// `enable_session_radix_cache`).
    pub fn open_session(&mut self, id: &str) {
        self.sched.open_session(id);
    }

    /// Drops session `id`'s cache reference.
    pub fn close_session(&mut self, id: &str) {
        self.sched.close_session(id);
    }

    pub fn unload_lora(&mut self, name: &str) -> Result<(), EngineError> {
        let slot = self
            .loras
            .unload(name)
            .map_err(EngineError::InvalidRequest)?;
        if let Some(slot) = slot {
            self.send(RunnerMsg::SetLora(slot, None));
        }
        Ok(())
    }

    /// The loaded adapters, by name.
    pub fn loaded_loras(&self) -> Vec<LoraInfo> {
        self.loras.loaded()
    }

    pub fn lora_enabled(&self) -> bool {
        self.loras.config.enabled
    }

    fn release_lora(&mut self, slot: Option<usize>) {
        if let Some(slot) = slot.and_then(|s| self.loras.release(s)) {
            self.send(RunnerMsg::SetLora(slot, None));
        }
    }

    fn send(&mut self, msg: RunnerMsg) {
        match &mut self.runner {
            RunnerHandle::Local(r) => {
                debug_assert!(!matches!(msg, RunnerMsg::Run(_)));
                r.handle(msg);
            }
            RunnerHandle::Thread { tx, .. } => {
                // A closed channel surfaces as an error in `recv`.
                let _ = tx.send(msg);
            }
        }
    }

    fn launch(&mut self, b: ForwardBatch, outputs: &mut Vec<RequestOutput>) {
        // Host-tier copies go first: this run may overwrite the slots
        // they read, and the runner handles messages in order.
        let copies = self.sched.take_kv_copies();
        if !copies.is_empty() {
            self.send(RunnerMsg::CopyKv(copies));
        }
        self.stats.forward_passes += 1;
        if let Some(p) = &b.prefill {
            self.stats.prefill_tokens += p.extend_tokens as u64;
            self.stats.retractions += p.preempted.len() as u64;
        }
        self.stats.retractions += b.decode.retracted.len() as u64;
        if let Some(prev) = self.in_flight.back() {
            let retracted = b
                .decode
                .retracted
                .iter()
                .chain(b.prefill.iter().flat_map(|p| &p.preempted));
            for &rid in retracted {
                if prev.rows.iter().any(|m| m.rid == rid) {
                    self.stale.insert(rid);
                }
            }
        }
        for r in b.decode.aborted {
            let rid = r.req.rid;
            if let Some(st) = self.states.remove(&rid) {
                self.send(RunnerMsg::Free(rid));
                self.release_lora(st.lora);
                outputs.push(RequestOutput {
                    rid,
                    token_ids: Vec::new(),
                    text: String::new(),
                    logprobs: Vec::new(),
                    finish_reason: Some(FinishReason::Abort("out of KV memory".into())),
                    prompt_tokens: st.prompt_len,
                    completion_tokens: st.output_ids.len(),
                    cached_tokens: st.cached_tokens.unwrap_or(0),
                    ..Default::default()
                });
            }
        }
        let mut rows = Vec::new();
        let mut meta = Vec::new();
        for e in b.extend_rows {
            if let Some(st) = self.states.get_mut(&e.rid) {
                if st.cached_tokens.is_none() {
                    st.cached_tokens = Some(e.start);
                    self.stats.cached_tokens += e.start as u64;
                }
            }
            let kind = RowKind::Extend { sample: e.sample };
            let score = self
                .states
                .get(&e.rid)
                .and_then(|st| st.input_lp.as_ref())
                .and_then(|lp| lp.plan(e.start, e.tokens.len()));
            let embed = self.states.get(&e.rid).and_then(|st| st.embed.as_ref());
            let hidden = embed.and_then(|em| em.plan(e.start, e.sample));
            meta.push(Meta {
                rid: e.rid,
                kind,
                first_target: score.as_ref().map(|s| e.start + s.from + 1),
                start: e.start,
            });
            rows.push(RowPlan {
                rid: e.rid,
                start: e.start,
                tokens: e.tokens,
                kv_indices: e.kv_indices,
                // An embedding request samples nothing.
                kind: if embed.is_some() {
                    RowKind::Extend { sample: false }
                } else {
                    kind
                },
                score,
                hidden,
            });
        }
        for d in b.decode_rows {
            if self.states.get(&d.rid).is_some_and(|st| st.embed.is_some()) {
                // An embedding request whose last chunk is still in flight
                // (overlap); it finishes when that chunk is processed.
                continue;
            }
            let kind = if self.speculative {
                RowKind::Verify {
                    max_drafts: d.kv_indices.len() - d.position - 1,
                }
            } else {
                RowKind::Decode
            };
            meta.push(Meta {
                rid: d.rid,
                kind,
                first_target: None,
                start: d.position,
            });
            rows.push(RowPlan {
                rid: d.rid,
                start: d.position,
                tokens: d.input.into_iter().collect(),
                kv_indices: d.kv_indices,
                kind,
                score: None,
                hidden: None,
            });
        }
        self.in_flight.push_back(InFlight { rows: meta });
        match &mut self.runner {
            RunnerHandle::Local(r) => {
                let res = r
                    .handle(RunnerMsg::Run(rows))
                    .expect("a run returns results");
                self.local_result = Some(res);
            }
            RunnerHandle::Thread { tx, .. } => {
                let _ = tx.send(RunnerMsg::Run(rows));
            }
        }
    }

    fn recv(&mut self) -> Result<Vec<RowResult>, EngineError> {
        let res = match &mut self.runner {
            RunnerHandle::Local(_) => self
                .local_result
                .take()
                .expect("the local run left its result"),
            RunnerHandle::Thread { rx, .. } => rx
                .recv()
                .map_err(|_| EngineError::Runner("the runner thread stopped".into()))?,
        };
        res.map_err(EngineError::Runner)
    }

    fn process(
        &mut self,
        pass: InFlight,
        results: Vec<RowResult>,
        outputs: &mut Vec<RequestOutput>,
    ) -> Result<(), EngineError> {
        debug_assert_eq!(pass.rows.len(), results.len());
        for (m, mut res) in pass.rows.into_iter().zip(results) {
            let Meta {
                rid,
                kind,
                first_target,
                start,
            } = m;
            debug_assert_eq!(rid, res.rid);
            if let Some(em) = self.states.get_mut(&rid).and_then(|s| s.embed.as_mut()) {
                let last = kind == RowKind::Extend { sample: true };
                em.add(start, &res.hidden, last);
                if last {
                    self.stale.remove(&rid);
                    self.finish_embedding(rid, outputs);
                }
                continue;
            }
            if let (Some(first), Some(lp)) = (
                first_target,
                self.states.get_mut(&rid).and_then(|s| s.input_lp.as_mut()),
            ) {
                lp.record(first, std::mem::take(&mut res.prompt_logprobs));
            }
            if res.tokens.is_empty() {
                continue;
            }
            let ids: Vec<u32> = res.tokens.iter().map(|t| t.token).collect();
            if self.stale.remove(&rid) {
                if self.states.contains_key(&rid) {
                    self.send(RunnerMsg::Rollback(rid, ids));
                }
                continue;
            }
            let recorded = match kind {
                RowKind::Verify { .. } => self.sched.on_verify(rid, &ids),
                _ => self.sched.on_decode_token(rid, ids[0]),
            };
            if recorded.is_err() {
                // Finished, aborted, or retracted while the pass was in
                // flight. A retracted request will resample this position.
                if self.states.contains_key(&rid) {
                    self.send(RunnerMsg::Rollback(rid, ids));
                }
                continue;
            }
            if let RowKind::Verify { .. } = kind {
                self.stats.spec_drafts += res.drafts as u64;
                self.stats.spec_accepted += (ids.len() - 1) as u64;
            }
            if res.grammar_failed {
                self.finish(
                    rid,
                    Vec::new(),
                    Vec::new(),
                    FinishReason::Abort("the grammar rejected the sampled token".into()),
                    outputs,
                );
                continue;
            }
            self.accept_tokens(rid, res.tokens, outputs)?;
        }
        Ok(())
    }

    /// Appends sampled tokens to a request: detokenizes, checks stop
    /// tokens, stop strings and the length limit, and emits text.
    fn accept_tokens(
        &mut self,
        rid: u64,
        tokens: Vec<SampledToken>,
        outputs: &mut Vec<RequestOutput>,
    ) -> Result<(), EngineError> {
        let tok = self.tokenizer.clone();
        let st = self
            .states
            .get_mut(&rid)
            .expect("recorded requests have state");
        let mut new_ids = Vec::new();
        let mut logprobs = Vec::new();
        let mut finish = None;
        for t in tokens {
            st.output_ids.push(t.token);
            new_ids.push(t.token);
            let id = t.token;
            if st.return_logprob {
                logprobs.push(t);
            }
            finish = check_finish(&st.params, st.output_ids.len(), id, &st.eos);
            let before = st.text.len();
            let det = |e: sglang_tokenizer::TokenizerError| EngineError::Runner(e.0);
            if let Some(FinishReason::StopToken(s)) = finish {
                let rest = st
                    .detok
                    .finish(
                        &tok,
                        &[id],
                        Some(&StopMatch::Token(s)),
                        st.params.no_stop_trim,
                    )
                    .map_err(det)?;
                st.text.push_str(&rest);
            } else {
                let delta = st.detok.step(&tok, &[id]).map_err(det)?;
                st.text.push_str(&delta);
                if finish.is_some() {
                    let rest = st
                        .detok
                        .finish(&tok, &[], None, st.params.no_stop_trim)
                        .map_err(det)?;
                    st.text.push_str(&rest);
                }
            }
            if !st.stops.is_empty() {
                let added = st.text.len() - before;
                if let Some((pos, s)) = st.stops.find(&st.text, added) {
                    let cut = if st.params.no_stop_trim {
                        pos + s.len()
                    } else {
                        pos
                    };
                    let s = s.to_string();
                    st.text.truncate(cut.max(st.emitted));
                    finish = Some(FinishReason::StopString(s));
                }
            }
            if finish.is_none() || matches!(finish, Some(FinishReason::Length(_))) {
                let first = st
                    .stop_regexes
                    .iter()
                    .filter_map(|r| r.find(&st.text).map(|m| (m, r.pattern().to_string())))
                    .min_by_key(|((start, _), _)| *start);
                if let Some(((start, end), pattern)) = first {
                    let cut = if st.params.no_stop_trim { end } else { start };
                    st.text.truncate(cut.max(st.emitted));
                    finish = Some(FinishReason::StopRegex(pattern));
                }
            }
            if finish.is_some() {
                break;
            }
        }
        self.stats.generated_tokens += new_ids.len() as u64;
        match finish {
            Some(f) => self.finish(rid, new_ids, logprobs, f, outputs),
            None => {
                let st = self.states.get_mut(&rid).expect("state");
                let mut hold = st.stops.partial_suffix_len(&st.text);
                for r in &mut st.stop_regexes {
                    hold = hold.max(r.partial_suffix_len(&st.text));
                }
                let upto = (st.text.len() - hold).max(st.emitted);
                let text = st.text[st.emitted..upto].to_string();
                st.emitted = upto;
                outputs.push(RequestOutput {
                    rid,
                    token_ids: new_ids,
                    text,
                    logprobs,
                    input_logprobs: st.input_lp.as_mut().map(InputLp::take).unwrap_or_default(),
                    finish_reason: None,
                    prompt_tokens: st.prompt_len,
                    completion_tokens: st.output_ids.len(),
                    cached_tokens: st.cached_tokens.unwrap_or(0),
                    embedding: None,
                });
            }
        }
        Ok(())
    }

    fn finish_embedding(&mut self, rid: u64, outputs: &mut Vec<RequestOutput>) {
        let Some(st) = self.states.remove(&rid) else {
            return;
        };
        if self.sched.finish(rid).is_err() {
            // Retracted while its last chunk was in flight.
            self.sched.abort(rid);
        }
        self.send(RunnerMsg::Free(rid));
        self.release_lora(st.lora);
        outputs.push(RequestOutput {
            rid,
            finish_reason: Some(FinishReason::Length(0)),
            prompt_tokens: st.prompt_len,
            cached_tokens: st.cached_tokens.unwrap_or(0),
            embedding: st.embed.map(|e| e.result()),
            ..Default::default()
        });
    }

    fn finish(
        &mut self,
        rid: u64,
        token_ids: Vec<u32>,
        logprobs: Vec<SampledToken>,
        reason: FinishReason,
        outputs: &mut Vec<RequestOutput>,
    ) {
        let Some(mut st) = self.states.remove(&rid) else {
            return;
        };
        let _ = self.sched.finish(rid);
        self.send(RunnerMsg::Free(rid));
        self.release_lora(st.lora);
        outputs.push(RequestOutput {
            rid,
            token_ids,
            text: st.text[st.emitted.min(st.text.len())..].to_string(),
            logprobs,
            input_logprobs: st.input_lp.as_mut().map(InputLp::take).unwrap_or_default(),
            finish_reason: Some(reason),
            prompt_tokens: st.prompt_len,
            completion_tokens: st.output_ids.len(),
            cached_tokens: st.cached_tokens.unwrap_or(0),
            embedding: None,
        });
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        if let RunnerHandle::Thread { tx, join, .. } = &mut self.runner {
            // Closing the channel ends the runner's loop.
            let (dead, _) = channel();
            *tx = dead;
            if let Some(j) = join.take() {
                let _ = j.join();
            }
        }
    }
}

/// The constraint named in SGLang sampling params.
pub fn constraint_from_params(p: &SamplingParams) -> Option<GrammarSpec> {
    if let Some(s) = &p.json_schema {
        return Some(GrammarSpec::JsonSchema(s.clone()));
    }
    if let Some(s) = &p.regex {
        return Some(GrammarSpec::Regex(s.clone()));
    }
    if let Some(s) = &p.ebnf {
        return Some(GrammarSpec::Ebnf(s.clone()));
    }
    p.structural_tag
        .as_ref()
        .map(|s| GrammarSpec::StructuralTag(s.clone()))
}

#[cfg(test)]
mod tests;
