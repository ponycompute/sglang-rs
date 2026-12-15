//! HTTP server for sglang-rs: OpenAI-compatible `/v1/completions`,
//! `/v1/chat/completions`, `/v1/embeddings` and `/v1/models`, and SGLang's
//! native `/generate`, `/encode`, `/health`, `/health_generate`, `/get_model_info` and
//! `/get_server_info` (SGLang's `http_server.py` and `serving_*.py`), plus
//! the Anthropic, Ollama, Responses and Cohere embed wire formats.

pub(crate) mod anthropic;
mod classify;
mod cohere;
mod compat;
mod ergo;
pub mod metrics;
mod ollama;
pub mod protocol;
mod responses;
mod sessions;
pub mod worker;

use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::StreamExt;
use serde_json::{json, Value};
use sglang_engine::{GenerateRequest, Pooling, PromptLogprob, RequestOutput, SampledToken};
use sglang_function_call::{format_by_name, parse_complete, CallDelta, Tool, ToolCallParser};
use sglang_grammar::GrammarSpec;
use sglang_multimodal::{
    expand_media_tokens, load_image_with, load_video_frames, MediaItem, MediaPolicy,
    Qwen2VlImageProcessor, Qwen2VlVideoProcessor, VideoSource,
};
use sglang_reasoning::ReasoningParser;
use sglang_sampling::{
    CustomLogitProcessor, FinishReason, SamplingParams, WatermarkRequest, WatermarkServerConfig,
    WatermarkSettings, UOCR_PAGE_GUARD_PROCESSOR,
};
use sglang_tokenizer::{ChatTemplate, Tokenizer};

pub use classify::Classifier;
use protocol::*;
pub use worker::{EngineHandle, LoadBalanceMethod};
use worker::{LoraCmd, OutputRx};

/// What the handlers share.
pub struct ServerState {
    pub engine: EngineHandle,
    pub tokenizer: Arc<Tokenizer>,
    pub chat_template: Option<ChatTemplate>,
    pub model_name: String,
    pub model_path: String,
    pub context_length: usize,
    /// Settings shown by `/get_server_info`.
    pub server_args: Value,
    /// `--tool-call-parser`: the format tool calls are parsed from.
    pub tool_call_parser: Option<String>,
    /// `--reasoning-parser`: splits chat output into `reasoning_content`
    /// and the answer.
    pub reasoning_parser: Option<String>,
    /// The model is Ergo: chat prompts come from Ergo's encoder and output
    /// is split by its CONTROL ids (SGLang's `ErgoChatEncodingAdapter`).
    pub ergo: bool,
    /// How `/v1/embeddings` and `/encode` pool hidden states.
    pub embedding_pooling: Pooling,
    /// Chat sampling defaults from `generation_config.json`
    /// (`--sampling-defaults model`).
    pub sampling_defaults: SamplingDefaults,
    /// Set for a sequence-classification or reward model: `/v1/classify`
    /// works, and embeddings are the raw head scores (not normalized).
    pub classifier: Option<Classifier>,
    /// Served at `/metrics` when set (`--enable-metrics`).
    pub metrics: Option<Arc<metrics::Metrics>>,
    /// `--enable-custom-logit-processor`.
    pub enable_custom_logit_processor: bool,
    /// `--enable-watermark` with its `--watermark-config`.
    pub watermark: Option<WatermarkServerConfig>,
    /// Stored Responses-API responses (`--enable-response-store`).
    responses: Option<responses::Store>,
    /// Open `/open_session` sessions.
    sessions: sessions::Sessions,
    /// The tokenizer's beginning-of-sequence token, stripped from a
    /// session turn's input after its history.
    bos: Option<u32>,
    /// `--enable-streaming-session`.
    enable_streaming_session: bool,
    /// Set for a vision-language model: requests may carry images.
    vision: Option<VisionSetup>,
    created: u64,
    next_id: AtomicU64,
}

/// What the server needs to take images and videos (a vision-language
/// model).
#[derive(Debug, Clone)]
pub struct VisionSetup {
    /// The checkpoint's `preprocessor_config.json` settings.
    pub processor: Qwen2VlImageProcessor,
    /// The model's image placeholder token (`<|image_pad|>`).
    pub image_token_id: u32,
    /// `video_preprocessor_config.json` (else `preprocessor_config.json`)
    /// settings.
    pub video_processor: Qwen2VlVideoProcessor,
    /// The model's video placeholder token (`<|video_pad|>`), if it takes
    /// videos.
    pub video_token_id: Option<u32>,
    /// The rules for client-supplied media sources (http(s) URLs, local
    /// files).
    pub media: MediaPolicy,
}

/// A prompt's media sources, in the order of their placeholders per kind.
#[derive(Debug, Clone, Default)]
struct MediaSources {
    images: Vec<String>,
    videos: Vec<VideoSource>,
}

impl MediaSources {
    fn is_empty(&self) -> bool {
        self.images.is_empty() && self.videos.is_empty()
    }
}

/// A prompt's preprocessed images and videos.
#[derive(Debug, Clone, Default)]
struct Media {
    images: Vec<MediaItem>,
    videos: Vec<MediaItem>,
}

/// The text Qwen2-VL's chat template writes for each image, which
/// `/generate` also accepts as `<image>` (SGLang's legacy sentinel).
pub const IMAGE_PLACEHOLDER: &str = "<|vision_start|><|image_pad|><|vision_end|>";

/// Loads and preprocesses a prompt's images and videos (SGLang's
/// `load_mm_data` and the image and video processors), on the calling
/// thread. A video's temporal patches span `temporal_patch_size / 2`
/// seconds, the `second_per_grid_ts` Qwen2.5-VL's processor gives at its
/// default 2 fps.
fn load_media_now(s: &ServerState, srcs: &MediaSources) -> Result<Media> {
    if srcs.is_empty() {
        return Ok(Media::default());
    }
    let v = s
        .vision
        .as_ref()
        .ok_or_else(|| AppError::bad("this model does not take images or videos"))?;
    if !srcs.videos.is_empty() && v.video_token_id.is_none() {
        return Err(AppError::bad("this model does not take videos"));
    }
    let images = srcs
        .images
        .iter()
        .map(|src| {
            let img = load_image_with(src, &v.media).map_err(AppError::bad)?;
            let out = v.processor.preprocess(&img).map_err(AppError::bad)?;
            Ok(MediaItem::new(out.pixel_values, out.grid_thw))
        })
        .collect::<Result<_>>()?;
    let spg = v.video_processor.temporal_patch_size as f32 / 2.0;
    let videos = srcs
        .videos
        .iter()
        .map(|src| {
            let frames = load_video_frames(src, &v.media).map_err(AppError::bad)?;
            let out = v
                .video_processor
                .preprocess(&frames)
                .map_err(AppError::bad)?;
            Ok(MediaItem::video(out.pixel_values, out.grid_thw, spg))
        })
        .collect::<Result<_>>()?;
    Ok(Media { images, videos })
}

/// [`load_media_now`] for each prompt's sources, on a blocking thread:
/// downloads, decoding and preprocessing stay off the async handlers (SGLang
/// loads media on its I/O worker threads).
async fn load_media(s: &Arc<ServerState>, lists: Vec<MediaSources>) -> Result<Vec<Media>> {
    if lists.iter().all(MediaSources::is_empty) {
        return Ok(lists.iter().map(|_| Media::default()).collect());
    }
    let s = s.clone();
    tokio::task::spawn_blocking(move || lists.iter().map(|l| load_media_now(&s, l)).collect())
        .await
        .map_err(|e| AppError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
}

/// SGLang's `detect_jinja_template_content_format`: a template that
/// mentions images, video, audio or vision, or loops over a message's
/// `content`, takes message content as a list of parts ("openai");
/// otherwise as a string. (SGLang walks the template's syntax tree; this
/// looks for `for ... in message['content']`-style tags.)
fn template_takes_parts(src: &str) -> bool {
    if ["image", "audio", "video", "vision"]
        .iter()
        .any(|k| src.contains(k))
    {
        return true;
    }
    src.split("{%").skip(1).any(|tag| {
        let tag = tag.split("%}").next().unwrap_or("");
        let tag = tag.trim_start_matches(['-', '+']).trim_start();
        tag.starts_with("for ")
            && ["message", "msg", "m"].iter().any(|v| {
                [
                    format!(" in {v}['content']"),
                    format!(" in {v}[\"content\"]"),
                    format!(" in {v}.content"),
                ]
                .iter()
                .any(|p| tag.contains(p.as_str()))
            })
    })
}

impl ServerState {
    pub fn new(
        engine: EngineHandle,
        tokenizer: Arc<Tokenizer>,
        chat_template: Option<ChatTemplate>,
        model_name: String,
        model_path: String,
        context_length: usize,
        server_args: Value,
    ) -> Self {
        let bos = tokenizer.bos_token_id();
        ServerState {
            engine,
            tokenizer,
            chat_template,
            model_name,
            model_path,
            context_length,
            server_args,
            tool_call_parser: None,
            reasoning_parser: None,
            ergo: false,
            embedding_pooling: Pooling::Last,
            sampling_defaults: SamplingDefaults::default(),
            classifier: None,
            metrics: None,
            enable_custom_logit_processor: false,
            watermark: None,
            responses: None,
            sessions: sessions::Sessions::default(),
            enable_streaming_session: false,
            vision: None,
            bos,
            created: now(),
            next_id: AtomicU64::new(1),
        }
    }

    /// Sets the tool-call parser (a name from
    /// [`sglang_function_call::PARSER_NAMES`]).
    pub fn with_tool_call_parser(mut self, name: Option<String>) -> Self {
        self.tool_call_parser = name;
        self
    }

    /// Sets the reasoning parser (a name from
    /// [`sglang_reasoning::REASONING_PARSER_NAMES`]).
    pub fn with_reasoning_parser(mut self, name: Option<String>) -> Self {
        self.reasoning_parser = name;
        self
    }

    /// Serves an Ergo model's chat (see [`ServerState::ergo`]). SGLang
    /// defaults both parsers to `ergo` for it and refuses others.
    pub fn with_ergo(mut self, on: bool) -> std::result::Result<Self, String> {
        if on {
            check_ergo_parsers(
                self.reasoning_parser.as_deref(),
                self.tool_call_parser.as_deref(),
            )?;
            self.reasoning_parser = Some("ergo".into());
            self.tool_call_parser = Some("ergo".into());
        }
        self.ergo = on;
        Ok(self)
    }

    /// Lets requests name a custom logit processor.
    pub fn with_custom_logit_processor(mut self, enable: bool) -> Self {
        self.enable_custom_logit_processor = enable;
        self
    }

    /// Keeps Responses-API responses for `previous_response_id`,
    /// retrieval and background runs (`--enable-response-store`).
    pub fn with_response_store(mut self, enable: bool) -> Self {
        self.responses = enable.then(responses::Store::default);
        self
    }

    /// Lets `/open_session` open streaming sessions
    /// (`--enable-streaming-session`).
    pub fn with_streaming_session(mut self, enable: bool) -> Self {
        self.enable_streaming_session = enable;
        self
    }

    /// Lets requests carry images, processed with `processor` (a
    /// vision-language model).
    pub fn with_vision(mut self, vision: Option<VisionSetup>) -> Self {
        self.vision = vision;
        self
    }

    /// Turns on text watermarking (`--enable-watermark`).
    pub fn with_watermark(mut self, config: Option<WatermarkServerConfig>) -> Self {
        self.watermark = config;
        self
    }

    /// Resolves a request's `watermark` object against the server config
    /// (SGLang's `resolve_watermark_request`); errors are HTTP 400.
    fn watermark(&self, value: Option<&Value>) -> Result<Option<WatermarkSettings>> {
        let req = match value {
            Some(v) => WatermarkRequest::parse(v).map_err(AppError::bad)?,
            None => None,
        };
        WatermarkServerConfig::resolve(self.watermark.as_ref(), req.as_ref()).map_err(AppError::bad)
    }

    /// Parses a request's `custom_logit_processor`, as SGLang's tokenizer
    /// manager checks it.
    fn logit_processor(&self, spec: Option<String>) -> Result<Option<CustomLogitProcessor>> {
        let Some(spec) = spec.filter(|s| !s.is_empty()) else {
            return Ok(None);
        };
        if !self.enable_custom_logit_processor && spec != UOCR_PAGE_GUARD_PROCESSOR {
            return Err(AppError::bad(
                "The server is not configured to enable custom logit processor. \
                 Please set `--enable-custom-logit-processor` to enable this feature.",
            ));
        }
        CustomLogitProcessor::from_spec(&spec)
            .map(Some)
            .map_err(AppError::bad)
    }

    /// Serves `metrics` (the one the engine thread records into) at
    /// `/metrics`.
    pub fn with_metrics(mut self, metrics: Option<Arc<metrics::Metrics>>) -> Self {
        self.metrics = metrics;
        self
    }

    /// Marks the model as a classification or reward model.
    pub fn with_classifier(mut self, classifier: Classifier) -> Self {
        self.classifier = Some(classifier);
        self
    }

    /// Sets how embeddings are pooled.
    /// Chat sampling defaults for requests that leave them unset.
    pub fn with_sampling_defaults(mut self, d: SamplingDefaults) -> Self {
        self.sampling_defaults = d;
        self
    }

    pub fn with_embedding_pooling(mut self, pooling: Pooling) -> Self {
        self.embedding_pooling = pooling;
        self
    }

    fn id(&self, prefix: &str) -> String {
        format!(
            "{prefix}-{:016x}",
            self.next_id.fetch_add(1, Ordering::Relaxed) ^ self.created
        )
    }

    fn token_str(&self, id: u32) -> String {
        self.tokenizer.decode(&[id], false).unwrap_or_default()
    }
}

/// An Ergo model's parsers must be `ergo` or unset (unset means `ergo`),
/// as SGLang's `ErgoChatEncodingAdapter` requires.
pub fn check_ergo_parsers(
    reasoning_parser: Option<&str>,
    tool_call_parser: Option<&str>,
) -> std::result::Result<(), String> {
    let r = reasoning_parser.unwrap_or("ergo");
    let t = tool_call_parser.unwrap_or("ergo");
    if (r, t) != ("ergo", "ergo") {
        return Err(format!(
            "Ergo requires ergo parsers; got --reasoning-parser '{r}' and \
             --tool-call-parser '{t}'. Leave both unset."
        ));
    }
    Ok(())
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn router(state: Arc<ServerState>) -> Router {
    let router = if state.metrics.is_some() {
        Router::new().route("/metrics", get(metrics_text))
    } else {
        Router::new()
    };
    router
        .route("/health", get(health))
        .route("/health_generate", get(health_generate))
        .route("/get_model_info", get(model_info))
        .route("/get_server_info", get(server_info))
        .route("/v1/models", get(models))
        .route("/generate", post(generate))
        .route("/v1/completions", post(completions))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/embeddings", post(embeddings))
        .route("/encode", post(encode_native))
        .route("/v1/classify", post(classify::classify))
        .route("/v1/score", post(score))
        .route("/v1/rerank", post(rerank))
        .route("/v1/messages", post(anthropic::messages))
        .route("/v1/messages/count_tokens", post(anthropic::count_tokens))
        .route("/v1/responses", post(responses::create))
        .route("/v1/responses/{id}", get(responses::retrieve))
        .route("/v1/responses/{id}/cancel", post(responses::cancel))
        .route("/v2/embed", post(cohere::embed_v2))
        .route("/api/chat", post(ollama::chat))
        .route("/api/generate", post(ollama::generate))
        .route("/api/tags", get(ollama::tags))
        .route("/api/show", post(ollama::show))
        .route(
            "/open_session",
            get(sessions::open_session).post(sessions::open_session),
        )
        .route(
            "/close_session",
            get(sessions::close_session).post(sessions::close_session),
        )
        .route("/", get(root))
        .route("/load_lora_adapter", post(load_lora_adapter))
        .route("/unload_lora_adapter", post(unload_lora_adapter))
        .with_state(state)
}

/// An OpenAI-style error body.
#[derive(Debug)]
pub struct AppError(StatusCode, String);

impl AppError {
    fn bad(msg: impl Into<String>) -> Self {
        AppError(StatusCode::BAD_REQUEST, msg.into())
    }
}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        let kind = if self.0 == StatusCode::BAD_REQUEST {
            "BadRequestError"
        } else {
            "InternalServerError"
        };
        let body = json!({
            "object": "error",
            "message": self.1,
            "type": kind,
            "param": null,
            "code": self.0.as_u16(),
        });
        (self.0, Json(body)).into_response()
    }
}

type Result<T> = std::result::Result<T, AppError>;

async fn metrics_text(State(s): State<Arc<ServerState>>) -> Response {
    let body = s.metrics.as_ref().map(|m| m.render()).unwrap_or_default();
    (
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
        .into_response()
}

async fn root() -> Json<&'static str> {
    Json("SGLang is running")
}

async fn health() -> StatusCode {
    StatusCode::OK
}

async fn health_generate(State(s): State<Arc<ServerState>>) -> Result<StatusCode> {
    let req = GenerateRequest {
        input_ids: vec![s.tokenizer.eos_token_ids().first().copied().unwrap_or(0)],
        sampling_params: SamplingParams {
            max_new_tokens: Some(1),
            ignore_eos: true,
            ..Default::default()
        },
        ..Default::default()
    };
    collect(s.engine.submit(vec![req]), 1).await?;
    Ok(StatusCode::OK)
}

async fn model_info(State(s): State<Arc<ServerState>>) -> Json<Value> {
    Json(json!({
        "model_path": s.model_path,
        "tokenizer_path": s.model_path,
        "is_generation": true,
        "served_model_name": s.model_name,
    }))
}

async fn server_info(State(s): State<Arc<ServerState>>) -> Json<Value> {
    let stats = s.engine.stats().await.unwrap_or_default();
    let mut info = s.server_args.clone();
    info["version"] = json!(env!("CARGO_PKG_VERSION"));
    info["context_length"] = json!(s.context_length);
    info["stats"] = json!({
        "forward_passes": stats.forward_passes,
        "prefill_tokens": stats.prefill_tokens,
        "cached_tokens": stats.cached_tokens,
        "generated_tokens": stats.generated_tokens,
        "retractions": stats.retractions,
        "spec_drafts": stats.spec_drafts,
        "spec_accepted": stats.spec_accepted,
    });
    Json(info)
}

async fn models(State(s): State<Arc<ServerState>>) -> Json<Value> {
    let mut data = vec![json!({
        "id": s.model_name,
        "object": "model",
        "created": s.created,
        "owned_by": "sglang-rs",
        "root": s.model_name,
        "max_model_len": s.context_length,
    })];
    // Loaded LoRA adapters, as SGLang lists them.
    for l in s.engine.lora(LoraCmd::List).await.unwrap_or_default() {
        data.push(json!({
            "id": l.name,
            "object": "model",
            "created": s.created,
            "owned_by": "sglang-rs",
            "root": l.path,
            "parent": s.model_name,
            "max_model_len": null,
        }));
    }
    Json(json!({"object": "list", "data": data}))
}

/// The reply of the LoRA endpoints (SGLang's `LoRAUpdateOutput`).
fn lora_update(r: std::result::Result<Vec<sglang_engine::LoraInfo>, String>) -> Response {
    match r {
        Ok(list) => {
            let loaded: serde_json::Map<String, Value> =
                list.into_iter().map(|l| (l.name, json!(l.path))).collect();
            Json(json!({"success": true, "error_message": null, "loaded_adapters": loaded}))
                .into_response()
        }
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({"success": false, "error_message": e, "loaded_adapters": null})),
        )
            .into_response(),
    }
}

async fn load_lora_adapter(
    State(s): State<Arc<ServerState>>,
    Json(b): Json<LoadLoraBody>,
) -> Response {
    lora_update(
        s.engine
            .lora(LoraCmd::Load {
                name: b.lora_name,
                path: b.lora_path,
                pinned: b.pinned,
            })
            .await,
    )
}

async fn unload_lora_adapter(
    State(s): State<Arc<ServerState>>,
    Json(b): Json<UnloadLoraBody>,
) -> Response {
    lora_update(s.engine.lora(LoraCmd::Unload { name: b.lora_name }).await)
}

/// Everything one choice produced.
#[derive(Debug, Default, Clone)]
struct Choice {
    text: String,
    token_ids: Vec<u32>,
    logprobs: Vec<SampledToken>,
    input_logprobs: Vec<PromptLogprob>,
    finish: Option<FinishReason>,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_tokens: usize,
    embedding: Option<Vec<f32>>,
}

impl Choice {
    fn add(&mut self, o: RequestOutput) {
        self.text.push_str(&o.text);
        self.token_ids.extend(&o.token_ids);
        self.logprobs.extend(o.logprobs);
        self.input_logprobs.extend(o.input_logprobs);
        self.prompt_tokens = o.prompt_tokens;
        self.completion_tokens = o.completion_tokens;
        self.cached_tokens = o.cached_tokens;
        if o.embedding.is_some() {
            self.embedding = o.embedding;
        }
        if o.finish_reason.is_some() {
            self.finish = o.finish_reason;
        }
    }
}

/// Waits for `n` choices to finish.
async fn collect(mut rx: OutputRx, n: usize) -> Result<Vec<Choice>> {
    let mut choices = vec![Choice::default(); n];
    let mut left = n;
    while left > 0 {
        let Some((i, out)) = rx.recv().await else {
            return Err(AppError(
                StatusCode::INTERNAL_SERVER_ERROR,
                "the engine stopped".into(),
            ));
        };
        let o = out.map_err(AppError::bad)?;
        let done = o.finish_reason.is_some();
        choices[i].add(o);
        if done {
            left -= 1;
        }
    }
    Ok(choices)
}

/// What a streaming formatter is handed.
enum StreamEvent {
    Out(usize, RequestOutput),
    /// After every choice finished.
    End,
}

/// Turns engine outputs into server-sent events: `format` maps each output
/// to zero or more JSON chunks; `[DONE]` ends the stream.
fn sse<F>(rx: OutputRx, n: usize, format: F) -> Response
where
    F: FnMut(StreamEvent) -> Vec<Value> + Send + 'static,
{
    struct St<F> {
        rx: OutputRx,
        left: usize,
        done: bool,
        format: F,
    }
    let st = St {
        rx,
        left: n,
        done: false,
        format,
    };
    let stream = futures_util::stream::unfold(st, |mut st| async move {
        if st.done {
            return None;
        }
        let mut events: Vec<String> = Vec::new();
        match st.rx.recv().await {
            None => {
                events.push(json!({"error": {"message": "the engine stopped"}}).to_string());
                st.done = true;
            }
            Some((_, Err(e))) => {
                events.push(json!({"error": {"message": e, "code": 400}}).to_string());
                st.done = true;
            }
            Some((i, Ok(o))) => {
                if o.finish_reason.is_some() {
                    st.left -= 1;
                }
                events.extend(
                    (st.format)(StreamEvent::Out(i, o))
                        .iter()
                        .map(Value::to_string),
                );
                if st.left == 0 {
                    events.extend((st.format)(StreamEvent::End).iter().map(Value::to_string));
                    st.done = true;
                }
            }
        }
        if st.done {
            events.push("[DONE]".into());
        }
        Some((events, st))
    })
    .flat_map(|events| {
        futures_util::stream::iter(
            events
                .into_iter()
                .map(|e| Ok::<_, Infallible>(Event::default().data(e))),
        )
    });
    Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response()
}

fn matched_stop(f: &FinishReason) -> Value {
    match f {
        FinishReason::StopToken(t) => json!(t),
        FinishReason::StopString(s) | FinishReason::StopRegex(s) => json!(s),
        _ => Value::Null,
    }
}

fn finish_reason_str(f: &Option<FinishReason>) -> Value {
    f.as_ref().map(|f| json!(f.openai())).unwrap_or(Value::Null)
}

// ---------------------------------------------------------------------------
// /generate

fn native_finish(f: &Option<FinishReason>) -> Value {
    match f {
        None => Value::Null,
        Some(FinishReason::Length(n)) => json!({"type": "length", "length": n}),
        Some(FinishReason::StopToken(t)) => json!({"type": "stop", "matched": t}),
        Some(FinishReason::StopString(s)) | Some(FinishReason::StopRegex(s)) => {
            json!({"type": "stop", "matched": s})
        }
        Some(FinishReason::Abort(m)) => json!({"type": "abort", "message": m}),
    }
}

fn native_logprobs(lps: &[SampledToken]) -> (Value, Value) {
    let tokens: Vec<Value> = lps
        .iter()
        .map(|l| json!([l.logprob, l.token, null]))
        .collect();
    let tops: Vec<Value> = lps
        .iter()
        .map(|l| {
            Value::Array(
                l.top_logprobs
                    .iter()
                    .map(|(t, p)| json!([p, t, null]))
                    .collect(),
            )
        })
        .collect();
    (Value::Array(tokens), Value::Array(tops))
}

fn native_input_logprobs(lps: &[PromptLogprob]) -> (Value, Value) {
    let tokens: Vec<Value> = lps
        .iter()
        .map(|l| json!([l.logprob, l.token, null]))
        .collect();
    let tops: Vec<Value> = lps
        .iter()
        .map(|l| match l.logprob {
            None => Value::Null,
            Some(_) => Value::Array(
                l.top_logprobs
                    .iter()
                    .map(|(t, p)| json!([p, t, null]))
                    .collect(),
            ),
        })
        .collect();
    (Value::Array(tokens), Value::Array(tops))
}

fn native_body(id: &str, c: &Choice, return_logprob: bool) -> Value {
    let mut meta = json!({
        "id": id,
        "finish_reason": native_finish(&c.finish),
        "prompt_tokens": c.prompt_tokens,
        "completion_tokens": c.completion_tokens,
        "cached_tokens": c.cached_tokens,
    });
    if return_logprob {
        let (tok, top) = native_logprobs(&c.logprobs);
        meta["output_token_logprobs"] = tok;
        meta["output_top_logprobs"] = top;
        if c.logprobs.iter().any(|l| !l.token_ids_logprobs.is_empty()) {
            meta["output_token_ids_logprobs"] = c
                .logprobs
                .iter()
                .map(|l| {
                    l.token_ids_logprobs
                        .iter()
                        .map(|(t, p)| json!([p, t, null]))
                        .collect::<Vec<_>>()
                })
                .collect();
        }
        if !c.input_logprobs.is_empty() {
            let (tok, top) = native_input_logprobs(&c.input_logprobs);
            meta["input_token_logprobs"] = tok;
            meta["input_top_logprobs"] = top;
        }
    }
    json!({ "text": c.text, "output_ids": c.token_ids, "meta_info": meta })
}

/// SGLang's native endpoints answer errors as `{"error": {"message"}}`
/// (`_create_error_response`), not in the OpenAI shape.
pub(crate) fn native_error(e: AppError) -> Response {
    (e.0, Json(json!({"error": {"message": e.1}}))).into_response()
}

async fn generate(state: State<Arc<ServerState>>, body: Json<GenerateBody>) -> Response {
    generate_inner(state, body)
        .await
        .unwrap_or_else(native_error)
}

async fn generate_inner(
    State(s): State<Arc<ServerState>>,
    Json(body): Json<GenerateBody>,
) -> Result<Response> {
    let routing_key = body.routing_key.clone();
    // SGLang's legacy `<image>` sentinel is the model's image placeholder.
    let text = |t: &str| -> Result<Vec<u32>> {
        match (&s.vision, body.image_data.is_some()) {
            (Some(_), true) => encode(&s, &t.replace("<image>", IMAGE_PLACEHOLDER), true),
            _ => encode(&s, t, true),
        }
    };
    let (inputs, batch): (Vec<Vec<u32>>, bool) = match (&body.text, &body.input_ids) {
        (Some(_), Some(_)) => return Err(AppError::bad("give either text or input_ids, not both")),
        (Some(OneOrManyText::One(t)), None) => (vec![text(t)?], false),
        (Some(OneOrManyText::Many(ts)), None) => {
            (ts.iter().map(|t| text(t)).collect::<Result<_>>()?, true)
        }
        (None, Some(IdsOrBatch::One(ids))) => (vec![ids.clone()], false),
        (None, Some(IdsOrBatch::Many(ids))) => (ids.clone(), true),
        (None, None) => return Err(AppError::bad("either text or input_ids should be provided")),
    };
    let image_srcs = image_lists(&body.image_data, inputs.len(), batch)?;
    let video_srcs = video_lists(&body.video_data, inputs.len(), batch)?;
    let srcs: Vec<MediaSources> = image_srcs
        .into_iter()
        .zip(video_srcs)
        .map(|(images, videos)| MediaSources { images, videos })
        .collect();
    if srcs.iter().any(|l| !l.is_empty()) && body.session_params.is_some() {
        return Err(AppError::bad(
            "images and videos in sessions are not supported",
        ));
    }
    let media = load_media(&s, srcs).await?;
    let params = body.sampling_params.clone().unwrap_or_default();
    let n = params.n.max(1);
    if body.session_id.is_some() && body.session_params.is_some() {
        return Err(AppError::bad(
            "session_id and session_params cannot both be set.",
        ));
    }
    // A session turn: its prompt is the session's history plus this input.
    let mut inputs = inputs;
    let mut turn: Option<(String, sessions::Plan)> = None;
    if let Some(sp) = body.session_params.as_ref().filter(|p| p.id.is_some()) {
        if inputs.len() != 1 || n != 1 {
            return Err(AppError::bad(
                "A session request takes a single prompt and n = 1.",
            ));
        }
        let rid = body.rid.clone().unwrap_or_else(|| s.id("gen"));
        let plan = s.sessions.begin(&s, sp, &rid, inputs.remove(0), s.bos)?;
        inputs = vec![plan.input_ids.clone()];
        turn = Some((rid, plan));
    } else if inputs.iter().any(|i| i.is_empty()) {
        return Err(AppError::bad("input_ids cannot be empty."));
    }
    let radix_session = match &turn {
        Some((_, p)) => p.radix_session.clone(),
        None => body.session_id.clone(),
    };
    let logprob_start_len = match body.logprob_start_len {
        None | Some(-1) => None,
        Some(s) if s >= 0 => Some(s as usize),
        Some(s) => {
            return Err(AppError::bad(format!(
                "logprob_start_len must be an integer >= -1, got {s}."
            )))
        }
    };
    // `watermark` goes at the top level or inside `sampling_params`, and
    // at the top level may be a list with one object per prompt.
    let in_params = params.watermark.as_ref().map(|w| w.0.clone());
    let top = body.watermark.as_ref().map(|w| w.0.clone());
    let watermarks: Vec<Option<Value>> = match (top, in_params) {
        (Some(_), Some(_)) => {
            return Err(AppError::bad(
                "pass watermark either at the top level or inside sampling_params, not both",
            ))
        }
        (Some(Value::Array(list)), None) => {
            if list.len() != inputs.len() {
                return Err(AppError::bad(format!(
                    "watermark has {} entries for {} prompts",
                    list.len(),
                    inputs.len()
                )));
            }
            list.iter().map(|v| Some(v.clone())).collect()
        }
        (one, other) => vec![one.or(other); inputs.len()],
    };
    let mut reqs = Vec::new();
    for (i, ids) in inputs.iter().enumerate() {
        let watermark = s.watermark(watermarks[i].as_ref())?;
        let extra_key = per_prompt(&body.extra_key, i, inputs.len(), "extra_key")?;
        let cache_salt = per_prompt(&body.cache_salt, i, inputs.len(), "cache_salt")?;
        let lora_path = lora_for(&s, None, &body.lora_path, i, inputs.len())?;
        let custom_logit_processor = s.logit_processor(per_prompt(
            &body.custom_logit_processor,
            i,
            inputs.len(),
            "custom_logit_processor",
        )?)?;
        for j in 0..n {
            reqs.push(GenerateRequest {
                input_ids: ids.clone(),
                sampling_params: with_seed_offset(&params, j),
                constraint: None,
                return_logprob: body.return_logprob,
                top_logprobs_num: body.top_logprobs_num,
                logprob_start_len,
                priority: body.priority.unwrap_or(0),
                embed: None,
                token_ids_logprob: body.token_ids_logprob.clone().unwrap_or_default(),
                extra_key: extra_key.clone(),
                cache_salt: cache_salt.clone(),
                routing_key: routing_key.clone(),
                custom_logit_processor,
                watermark: watermark.clone(),
                lora_path: lora_path.clone(),
                session_id: radix_session.clone(),
                routed_dp_rank: body.routed_dp_rank,
                images: media[i].images.clone(),
                videos: media[i].videos.clone(),
            });
        }
    }
    let total = reqs.len();
    let (ids, mut guard): (Vec<String>, Option<sessions::TurnGuard>) = match turn {
        Some((rid, plan)) => (vec![rid], plan.guard),
        None => ((0..total).map(|_| s.id("gen")).collect(), None),
    };
    let rx = s.engine.submit(reqs);
    let batch = batch || n > 1;
    if body.stream {
        let mut acc = vec![Choice::default(); total];
        let lp = body.return_logprob;
        return Ok(sse(rx, total, move |ev| match ev {
            StreamEvent::Out(i, o) => {
                acc[i].add(o);
                let mut v = native_body(&ids[i], &acc[i], lp);
                if batch {
                    v["index"] = json!(i);
                }
                vec![v]
            }
            StreamEvent::End => {
                if let Some(mut g) = guard.take() {
                    g.output = acc[0].token_ids.clone();
                    g.finish(!matches!(acc[0].finish, Some(FinishReason::Abort(_))));
                }
                Vec::new()
            }
        }));
    }
    let choices = collect(rx, total).await?;
    if let Some(mut g) = guard.take() {
        g.output = choices[0].token_ids.clone();
        g.finish(!matches!(choices[0].finish, Some(FinishReason::Abort(_))));
    }
    let bodies: Vec<Value> = choices
        .iter()
        .zip(&ids)
        .map(|(c, id)| native_body(id, c, body.return_logprob))
        .collect();
    Ok(Json(if batch {
        Value::Array(bodies)
    } else {
        bodies.into_iter().next().unwrap()
    })
    .into_response())
}

/// Choice `j` of `n` gets seed `seed + j`, so choices differ.
fn with_seed_offset(p: &SamplingParams, j: usize) -> SamplingParams {
    let mut p = p.clone();
    if j > 0 {
        p.sampling_seed = p.sampling_seed.map(|s| s.wrapping_add(j as i64));
    }
    p.n = 1;
    p
}

/// The `extra_key` / `cache_salt` of prompt `i` of `n`.
/// Splits `served:adapter` in an OpenAI `model` field (SGLang's
/// `_parse_model_parameter`): the adapter, if one is named.
fn adapter_from_model(served: &str, model: Option<&str>) -> Option<String> {
    let model = model?;
    if !model.contains(':') || model == served {
        return None;
    }
    let adapter = match model.strip_prefix(served).and_then(|r| r.strip_prefix(':')) {
        Some(a) => a,
        None => model.split_once(':').map(|(_, a)| a)?,
    };
    let a = adapter.trim();
    (!a.is_empty()).then(|| a.to_string())
}

/// Prompt `i`'s LoRA adapter: the `model` field's adapter wins over
/// `lora_path` (SGLang's `_resolve_lora_path`).
fn lora_for(
    s: &ServerState,
    model: Option<&str>,
    explicit: &Option<LoraPath>,
    i: usize,
    n: usize,
) -> Result<Option<String>> {
    if let Some(a) = adapter_from_model(&s.model_name, model) {
        return Ok(Some(a));
    }
    match explicit {
        None => Ok(None),
        Some(LoraPath::One(p)) => Ok(Some(p.clone()).filter(|p| !p.is_empty())),
        Some(LoraPath::Many(ps)) if ps.len() == n => Ok(ps[i].clone()),
        Some(LoraPath::Many(_)) => Err(AppError::bad(
            "The length of lora_path should be equal to the batch size.",
        )),
    }
}

fn per_prompt(v: &Option<OneOrManyText>, i: usize, n: usize, name: &str) -> Result<Option<String>> {
    match v {
        None => Ok(None),
        Some(OneOrManyText::One(t)) => Ok(Some(t.clone())),
        Some(OneOrManyText::Many(ts)) if ts.len() == n => Ok(Some(ts[i].clone())),
        Some(OneOrManyText::Many(_)) => Err(AppError::bad(format!(
            "The length of {name} should be equal to the batch size."
        ))),
    }
}

/// `/generate`'s `image_data` as one list of sources per prompt (SGLang's
/// `GenerateReqInput` normalization): for one prompt a source or a list;
/// for a batch one entry (a source, a list or null) per prompt.
fn image_lists(v: &Option<Value>, prompts: usize, batch: bool) -> Result<Vec<Vec<String>>> {
    let bad =
        || AppError::bad("image_data must be a string, a list of strings, or one entry per prompt");
    let list = |v: &Value| -> Result<Vec<String>> {
        match v {
            Value::Null => Ok(Vec::new()),
            Value::String(s) => Ok(vec![s.clone()]),
            Value::Array(a) => a
                .iter()
                .map(|x| x.as_str().map(str::to_string).ok_or_else(bad))
                .collect(),
            _ => Err(bad()),
        }
    };
    match v {
        None | Some(Value::Null) => Ok(vec![Vec::new(); prompts]),
        Some(v) if !batch => Ok(vec![list(v)?]),
        Some(Value::Array(a)) if a.len() == prompts => a.iter().map(list).collect(),
        Some(_) => Err(AppError::bad(format!(
            "image_data needs one entry per prompt ({prompts})"
        ))),
    }
}

/// `/generate`'s `video_data` as one list of videos per prompt, normalized
/// as `image_data` is: for one prompt a video or a list of videos; for a
/// batch one entry (a video, a list of them, or null) per prompt. A video
/// is one source (an animated GIF) or a list of frame sources (SGLang hands
/// such a list to the processor as the video's frames).
fn video_lists(v: &Option<Value>, prompts: usize, batch: bool) -> Result<Vec<Vec<VideoSource>>> {
    let bad = || {
        AppError::bad(
            "video_data must be a video (a source or a list of frame sources), a list of videos, or one entry per prompt",
        )
    };
    let frames = |a: &[Value]| -> Result<VideoSource> {
        a.iter()
            .map(|x| x.as_str().map(str::to_string).ok_or_else(bad))
            .collect::<Result<_>>()
            .map(VideoSource::Frames)
    };
    let one = |v: &Value| -> Result<VideoSource> {
        match v {
            Value::String(s) => Ok(VideoSource::File(s.clone())),
            Value::Array(a) => frames(a),
            _ => Err(bad()),
        }
    };
    let list = |v: &Value| -> Result<Vec<VideoSource>> {
        match v {
            Value::Null => Ok(Vec::new()),
            Value::String(_) => Ok(vec![one(v)?]),
            Value::Array(a) => a.iter().map(one).collect(),
            _ => Err(bad()),
        }
    };
    match v {
        None | Some(Value::Null) => Ok(vec![Vec::new(); prompts]),
        Some(v) if !batch => Ok(vec![list(v)?]),
        Some(Value::Array(a)) if a.len() == prompts => a.iter().map(list).collect(),
        Some(_) => Err(AppError::bad(format!(
            "video_data needs one entry per prompt ({prompts})"
        ))),
    }
}

/// Encodes a prompt; `special` asks for the special tokens the tokenizer
/// adds by default. Ergo's tokenizer adds none by default (SGLang's
/// `ErgoTokenizer.encode` defaults `add_special_tokens` to false, and its
/// tokenizer manager passes none), so it never gets a BOS here.
fn encode(s: &ServerState, text: &str, special: bool) -> Result<Vec<u32>> {
    let special = special && s.tokenizer.ergo().is_none();
    s.tokenizer
        .encode(text, special)
        .map_err(|e| AppError::bad(e.to_string()))
}

// ---------------------------------------------------------------------------
// /v1/embeddings and /encode

/// Runs embedding requests and returns each pooled embedding, cut to
/// `dimensions` and L2-normalized (SGLang's `Pooler` with `normalize`),
/// with its prompt and cached token counts.
async fn embed(
    s: &ServerState,
    inputs: Vec<Vec<u32>>,
    dimensions: Option<usize>,
    loras: Vec<Option<String>>,
) -> Result<Vec<(Vec<f32>, usize, usize)>> {
    if inputs.is_empty() {
        return Err(AppError::bad("the input is empty"));
    }
    if dimensions == Some(0) {
        return Err(AppError::bad("dimensions must be at least 1"));
    }
    let reqs = inputs
        .into_iter()
        .enumerate()
        .map(|(i, ids)| GenerateRequest {
            input_ids: ids,
            embed: Some(s.embedding_pooling),
            lora_path: loras.get(i).cloned().flatten(),
            ..Default::default()
        })
        .collect::<Vec<_>>();
    let n = reqs.len();
    let choices = collect(s.engine.submit(reqs), n).await?;
    choices
        .into_iter()
        .map(|c| {
            if let Some(FinishReason::Abort(m)) = &c.finish {
                return Err(AppError(StatusCode::INTERNAL_SERVER_ERROR, m.clone()));
            }
            let mut e = c.embedding.unwrap_or_default();
            if let Some(d) = dimensions {
                if d > e.len() {
                    return Err(AppError::bad(format!(
                        "dimensions ({d}) is larger than the model's hidden size ({})",
                        e.len()
                    )));
                }
                e.truncate(d);
            }
            // A score head's output is not normalized (SGLang's
            // Pooler(LAST, normalize=False) for these models).
            if s.classifier.is_none() {
                normalize(&mut e);
            }
            Ok((e, c.prompt_tokens, c.cached_tokens))
        })
        .collect()
}

fn normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    for x in v {
        *x /= norm;
    }
}

/// Standard base64 of the little-endian f32 bytes.
fn base64_f32(v: &[f32]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for c in bytes.chunks(3) {
        let n = (c[0] as u32) << 16
            | (*c.get(1).unwrap_or(&0) as u32) << 8
            | *c.get(2).unwrap_or(&0) as u32;
        for k in 0..4 {
            if k <= c.len() {
                out.push(T[(n >> (18 - 6 * k)) as usize & 63] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

async fn embeddings(
    State(s): State<Arc<ServerState>>,
    Json(req): Json<EmbeddingRequest>,
) -> Result<Response> {
    let base64 = match req.encoding_format.as_deref() {
        None | Some("float") => false,
        Some("base64") => true,
        Some(f) => {
            return Err(AppError::bad(format!(
                "encoding_format must be float or base64, got {f}"
            )))
        }
    };
    let inputs = match &req.input {
        Prompt::Text(t) => vec![encode(&s, t, true)?],
        Prompt::Texts(ts) => ts
            .iter()
            .map(|t| encode(&s, t, true))
            .collect::<Result<_>>()?,
        Prompt::Ids(ids) => vec![ids.clone()],
        Prompt::IdLists(l) => l.clone(),
    };
    let loras = (0..inputs.len())
        .map(|i| lora_for(&s, req.model.as_deref(), &req.lora_path, i, inputs.len()))
        .collect::<Result<Vec<_>>>()?;
    let out = embed(&s, inputs, req.dimensions, loras).await?;
    let prompt_tokens: usize = out.iter().map(|o| o.1).sum();
    let data: Vec<Value> = out
        .into_iter()
        .enumerate()
        .map(|(i, (e, _, _))| {
            json!({
                "object": "embedding",
                "index": i,
                "embedding": if base64 { json!(base64_f32(&e)) } else { json!(e) },
            })
        })
        .collect();
    Ok(Json(json!({
        "object": "list",
        "data": data,
        "model": req.model.clone().unwrap_or_else(|| s.model_name.clone()),
        "usage": {"prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens},
    }))
    .into_response())
}

async fn encode_native(
    State(s): State<Arc<ServerState>>,
    Json(body): Json<EncodeBody>,
) -> Result<Response> {
    let (inputs, batch): (Vec<Vec<u32>>, bool) = match (&body.text, &body.input_ids) {
        (Some(_), Some(_)) => return Err(AppError::bad("give either text or input_ids, not both")),
        (Some(OneOrManyText::One(t)), None) => (vec![encode(&s, t, true)?], false),
        (Some(OneOrManyText::Many(ts)), None) => (
            ts.iter()
                .map(|t| encode(&s, t, true))
                .collect::<Result<_>>()?,
            true,
        ),
        (None, Some(IdsOrBatch::One(ids))) => (vec![ids.clone()], false),
        (None, Some(IdsOrBatch::Many(ids))) => (ids.clone(), true),
        (None, None) => return Err(AppError::bad("either text or input_ids should be provided")),
    };
    let loras = (0..inputs.len())
        .map(|i| lora_for(&s, None, &body.lora_path, i, inputs.len()))
        .collect::<Result<Vec<_>>>()?;
    let out = embed(&s, inputs, body.dimensions, loras).await?;
    let bodies: Vec<Value> = out
        .into_iter()
        .map(|(e, prompt, cached)| {
            json!({
                "embedding": e,
                "meta_info": {
                    "id": s.id("embd"),
                    "prompt_tokens": prompt,
                    "cached_tokens": cached,
                    "finish_reason": {"type": "length", "length": 0},
                },
            })
        })
        .collect();
    Ok(Json(if batch {
        Value::Array(bodies)
    } else {
        bodies.into_iter().next().unwrap()
    })
    .into_response())
}

// ---------------------------------------------------------------------------
// /v1/completions

/// A scored token for the completions `logprobs` object: prompt tokens
/// (when echoed) and generated ones.
struct LpItem<'a> {
    token: u32,
    logprob: Option<f32>,
    top: &'a [(u32, f32)],
}

fn lp_items<'a>(prompt: &'a [PromptLogprob], out: &'a [SampledToken]) -> Vec<LpItem<'a>> {
    prompt
        .iter()
        .map(|p| LpItem {
            token: p.token,
            logprob: p.logprob,
            top: &p.top_logprobs,
        })
        .chain(out.iter().map(|o| LpItem {
            token: o.token,
            logprob: Some(o.logprob),
            top: &o.top_logprobs,
        }))
        .collect()
}

/// OpenAI's legacy `logprobs` object; `offset` is the text offset of the
/// first item, and is advanced past the items.
fn completion_logprobs(s: &ServerState, items: &[LpItem], offset: &mut usize) -> Value {
    let mut tokens = Vec::new();
    let mut token_logprobs = Vec::new();
    let mut top = Vec::new();
    let mut offsets = Vec::new();
    for l in items {
        let t = s.token_str(l.token);
        offsets.push(*offset);
        *offset += t.len();
        tokens.push(t);
        token_logprobs.push(json!(l.logprob));
        top.push(match l.logprob {
            None => Value::Null,
            Some(_) => Value::Object(
                l.top
                    .iter()
                    .map(|(id, p)| (s.token_str(*id), json!(p)))
                    .collect(),
            ),
        });
    }
    json!({ "tokens": tokens, "token_logprobs": token_logprobs, "top_logprobs": top, "text_offset": offsets })
}

/// The routing key OpenAI-style requests carry in a header (SGLang:
/// `ROUTING_KEY_HEADER`).
fn routing_key_header(headers: &HeaderMap) -> Option<String> {
    headers
        .get("x-sgl-routing-key")
        .and_then(|v| v.to_str().ok())
        .filter(|v| !v.is_empty())
        .map(String::from)
}

/// The data-parallel rank in the `X-Data-Parallel-Rank` header, which
/// overrides the body's `routed_dp_rank` (SGLang:
/// `extract_routed_dp_rank_from_header`).
fn dp_rank_header(headers: &HeaderMap) -> Result<Option<i64>> {
    let Some(v) = headers.get("x-data-parallel-rank") else {
        return Ok(None);
    };
    let v = v.to_str().unwrap_or("").trim();
    v.parse()
        .map(Some)
        .map_err(|_| AppError::bad(format!("invalid X-Data-Parallel-Rank header: {v:?}")))
}

async fn completions(
    State(s): State<Arc<ServerState>>,
    headers: HeaderMap,
    Json(req): Json<CompletionRequest>,
) -> Result<Response> {
    let routing_key = routing_key_header(&headers);
    let routed_dp_rank = dp_rank_header(&headers)?.or(req.extras.routed_dp_rank);
    let prompts: Vec<(Vec<u32>, String)> = match &req.prompt {
        Prompt::Text(t) => vec![(encode(&s, t, true)?, t.clone())],
        Prompt::Texts(ts) => ts
            .iter()
            .map(|t| Ok((encode(&s, t, true)?, t.clone())))
            .collect::<Result<_>>()?,
        Prompt::Ids(ids) => vec![(
            ids.clone(),
            s.tokenizer.decode(ids, false).unwrap_or_default(),
        )],
        Prompt::IdLists(l) => l
            .iter()
            .map(|ids| {
                (
                    ids.clone(),
                    s.tokenizer.decode(ids, false).unwrap_or_default(),
                )
            })
            .collect(),
    };
    if prompts.is_empty() {
        return Err(AppError::bad("the prompt is empty"));
    }
    let n = req.n.unwrap_or(1).max(1);
    let params = openai_params(
        Some(req.max_tokens.unwrap_or(16)),
        req.temperature,
        req.top_p,
        req.stop.clone(),
        req.presence_penalty,
        req.frequency_penalty,
        req.logit_bias.clone(),
        req.seed,
        &req.extras,
    );
    let return_logprob = req.logprobs.is_some();
    let watermark = s.watermark(req.extras.watermark.as_ref().map(|w| &w.0))?;
    let mut reqs = Vec::new();
    for (i, (ids, _)) in prompts.iter().enumerate() {
        let extra_key = per_prompt(&req.extras.extra_key, i, prompts.len(), "extra_key")?;
        let cache_salt = per_prompt(&req.extras.cache_salt, i, prompts.len(), "cache_salt")?;
        let lora_path = lora_for(
            &s,
            req.model.as_deref(),
            &req.extras.lora_path,
            i,
            prompts.len(),
        )?;
        let custom_logit_processor =
            s.logit_processor(req.extras.custom_logit_processor.clone())?;
        for j in 0..n {
            reqs.push(GenerateRequest {
                input_ids: ids.clone(),
                sampling_params: with_seed_offset(&params, j),
                constraint: None,
                return_logprob,
                top_logprobs_num: req.logprobs.unwrap_or(0),
                // echo + logprobs returns the prompt's logprobs too.
                logprob_start_len: (req.echo && return_logprob).then_some(0),
                priority: req.extras.priority.unwrap_or(0),
                embed: None,
                token_ids_logprob: Vec::new(),
                extra_key: extra_key.clone(),
                cache_salt: cache_salt.clone(),
                routing_key: routing_key.clone(),
                custom_logit_processor,
                watermark: watermark.clone(),
                lora_path: lora_path.clone(),
                session_id: None,
                routed_dp_rank,
                images: Vec::new(),
                videos: Vec::new(),
            });
        }
    }
    let total = reqs.len();
    let echo: Vec<String> = (0..total)
        .map(|i| {
            if req.echo {
                prompts[i / n].1.clone()
            } else {
                String::new()
            }
        })
        .collect();
    let id = s.id("cmpl");
    let model = req.model.clone().unwrap_or_else(|| s.model_name.clone());
    let rx = s.engine.submit(reqs);
    let created = now();

    if req.stream {
        let include_usage = req.stream_options.as_ref().is_some_and(|o| o.include_usage);
        let mut started = vec![false; total];
        let mut usage = vec![(0usize, 0usize, 0usize); total];
        let mut offsets = vec![0usize; total];
        let st = s.clone();
        return Ok(sse(rx, total, move |ev| match ev {
            StreamEvent::Out(i, o) => {
                let mut text = String::new();
                if !started[i] {
                    started[i] = true;
                    text.push_str(&echo[i]);
                }
                text.push_str(&o.text);
                let logprobs = if return_logprob {
                    let items = lp_items(&o.input_logprobs, &o.logprobs);
                    completion_logprobs(&st, &items, &mut offsets[i])
                } else {
                    Value::Null
                };
                usage[i] = (o.prompt_tokens, o.completion_tokens, o.cached_tokens);
                let fin = &o.finish_reason;
                if text.is_empty() && fin.is_none() {
                    return Vec::new();
                }
                vec![json!({
                    "id": id, "object": "text_completion", "created": created, "model": model,
                    "choices": [{
                        "index": i, "text": text, "logprobs": logprobs,
                        "finish_reason": finish_reason_str(fin),
                        "matched_stop": fin.as_ref().map(matched_stop).unwrap_or(Value::Null),
                    }],
                })]
            }
            StreamEvent::End => {
                if !include_usage {
                    return Vec::new();
                }
                let u = total_usage(&usage, n);
                vec![json!({
                    "id": id, "object": "text_completion", "created": created, "model": model,
                    "choices": [], "usage": u,
                })]
            }
        }));
    }

    let choices = collect(rx, total).await?;
    let usage: Vec<(usize, usize, usize)> = choices
        .iter()
        .map(|c| (c.prompt_tokens, c.completion_tokens, c.cached_tokens))
        .collect();
    let out: Vec<Value> = choices
        .iter()
        .enumerate()
        .map(|(i, c)| {
            json!({
                "index": i,
                "text": format!("{}{}", echo[i], c.text),
                "logprobs": if return_logprob {
                    completion_logprobs(&s, &lp_items(&c.input_logprobs, &c.logprobs), &mut 0)
                } else {
                    Value::Null
                },
                "finish_reason": finish_reason_str(&c.finish),
                "matched_stop": c.finish.as_ref().map(matched_stop).unwrap_or(Value::Null),
            })
        })
        .collect();
    Ok(Json(json!({
        "id": id, "object": "text_completion", "created": created, "model": model,
        "choices": out, "usage": total_usage(&usage, n),
    }))
    .into_response())
}

/// Prompt tokens count once per prompt (not per choice), as SGLang does.
fn total_usage(per_choice: &[(usize, usize, usize)], n: usize) -> Usage {
    let mut prompt = 0;
    let mut completion = 0;
    let mut cached = 0;
    for (i, (p, c, k)) in per_choice.iter().enumerate() {
        if i % n == 0 {
            prompt += p;
            cached += k;
        }
        completion += c;
    }
    Usage::new(prompt, completion, cached)
}

// ---------------------------------------------------------------------------
// /v1/chat/completions

/// The messages as the chat template reads them. With `as_parts` (an
/// "openai"-format template), list content stays a list, with each image
/// part reduced to `{"type": "image"}` and each `video_url` part to
/// `{"type": "video"}`, their URLs appended to `media`, as SGLang's
/// `process_content_for_template_format` does; otherwise text parts are
/// joined into a string. A `video_url` URL is one source (an animated GIF)
/// or a list of frame sources.
fn chat_messages_json(
    msgs: &[ChatMessageIn],
    as_parts: bool,
    media: &mut MediaSources,
) -> Result<Value> {
    let mut out = Vec::new();
    for m in msgs {
        let content = match &m.content {
            None => json!(""),
            Some(Content::Text(t)) => json!(t),
            Some(Content::Parts(parts)) => {
                let mut text = String::new();
                let mut list = Vec::new();
                for p in parts {
                    match p["type"].as_str() {
                        Some("text") | Some("input_text") => {
                            let t = p["text"].as_str().unwrap_or("");
                            text.push_str(t);
                            list.push(json!({"type": "text", "text": t}));
                        }
                        Some("image_url") | Some("input_image") if as_parts => {
                            let url = match &p["image_url"] {
                                Value::String(u) => Some(u.as_str()),
                                v => v["url"].as_str(),
                            }
                            .ok_or_else(|| AppError::bad("an image_url part needs a url"))?;
                            media.images.push(url.to_string());
                            list.push(json!({"type": "image"}));
                        }
                        Some("video_url") if as_parts => {
                            let bad = || {
                                AppError::bad("a video_url part needs a url (a source or a list of frame sources)")
                            };
                            let video = match &p["video_url"]["url"] {
                                Value::String(u) => VideoSource::File(u.clone()),
                                Value::Array(a) => VideoSource::Frames(
                                    a.iter()
                                        .map(|x| x.as_str().map(str::to_string).ok_or_else(bad))
                                        .collect::<Result<_>>()?,
                                ),
                                _ => return Err(bad()),
                            };
                            media.videos.push(video);
                            list.push(json!({"type": "video"}));
                        }
                        Some("image_url") | Some("input_image") | Some("video_url") => {
                            return Err(AppError::bad(
                                "this model's chat template does not take images or videos",
                            ))
                        }
                        other => {
                            return Err(AppError::bad(format!(
                            "content part type {} is not supported (text, images and videos only)",
                            other.unwrap_or("?")
                        )))
                        }
                    }
                }
                if as_parts {
                    Value::Array(list)
                } else {
                    json!(text)
                }
            }
        };
        let mut obj = m.rest.clone();
        // Templates index into arguments, so JSON-string arguments of
        // earlier calls become objects (SGLang's
        // normalize_assistant_tool_call_arguments).
        if let Some(Value::Array(calls)) = obj.get_mut("tool_calls") {
            for c in calls {
                if let Some(a) = c.pointer_mut("/function/arguments") {
                    if let Some(parsed) = a
                        .as_str()
                        .and_then(|s| serde_json::from_str::<Value>(s).ok())
                    {
                        *a = parsed;
                    }
                }
            }
        }
        obj.insert("role".into(), json!(m.role));
        obj.insert("content".into(), json!(content));
        out.push(Value::Object(obj));
    }
    Ok(Value::Array(out))
}

fn chat_logprobs(s: &ServerState, lps: &[SampledToken]) -> Value {
    let entry = |id: u32, p: f32| {
        let t = s.token_str(id);
        json!({ "token": t, "logprob": p, "bytes": t.as_bytes() })
    };
    let content: Vec<Value> = lps
        .iter()
        .map(|l| {
            let mut e = entry(l.token, l.logprob);
            e["top_logprobs"] =
                Value::Array(l.top_logprobs.iter().map(|(t, p)| entry(*t, *p)).collect());
            e
        })
        .collect();
    json!({ "content": content })
}

fn response_format_constraint(rf: &Option<ResponseFormat>) -> Result<Option<GrammarSpec>> {
    let Some(rf) = rf else { return Ok(None) };
    match rf.kind.as_str() {
        "text" => Ok(None),
        "json_object" => Ok(Some(GrammarSpec::JsonObject)),
        "json_schema" => {
            let schema = rf
                .json_schema
                .as_ref()
                .and_then(|j| j.schema.clone())
                .ok_or_else(|| AppError::bad("response_format.json_schema.schema is required"))?;
            Ok(Some(GrammarSpec::JsonSchema(schema.to_string())))
        }
        other => Err(AppError::bad(format!(
            "response_format type {other} is not supported"
        ))),
    }
}

/// How a chat request uses tools.
struct ToolSetup {
    tools: Vec<Tool>,
    /// The format calls are parsed from (`None`: no parsing).
    format: Option<String>,
    /// The tools given to the chat template.
    template_tools: Option<Value>,
    /// The constraint a forcing `tool_choice` puts on the output.
    constraint: Option<GrammarSpec>,
    /// For Kimi K2's call ids: the calls already in the conversation.
    history_calls: usize,
}

impl ToolSetup {
    fn parser(&self) -> Option<ToolCallParser> {
        let f = format_by_name(self.format.as_deref()?)?;
        Some(ToolCallParser::new(f, self.tools.clone()))
    }

    fn call_id(&self, s: &ServerState, name: &str, index: usize) -> String {
        if self.format.as_deref() == Some("kimi_k2") {
            format!("functions.{name}:{}", self.history_calls + index)
        } else {
            format!(
                "call_{:08x}{:016x}",
                s.created as u32,
                s.next_id.fetch_add(1, Ordering::Relaxed)
            )
        }
    }
}

/// Works out the tools, the parser and any constraint for a chat request,
/// as SGLang's `serving_chat.py` does: `tool_choice` `"none"` hides the
/// tools; `"auto"` (the default with tools) parses the model's own markup
/// when `--tool-call-parser` is set; `"required"` or a named function
/// constrains the output to a JSON array of calls, which needs no parser.
fn tool_setup(s: &ServerState, req: &ChatRequest) -> Result<ToolSetup> {
    let tools = match &req.tools {
        Some(v) if !v.is_null() => Tool::from_openai(v).map_err(AppError::bad)?,
        _ => Vec::new(),
    };
    let default = if tools.is_empty() { "none" } else { "auto" };
    let (kind, named) = match &req.tool_choice {
        None | Some(Value::Null) => (default.to_string(), None),
        Some(Value::String(c)) if ["none", "auto", "required"].contains(&c.as_str()) => {
            (c.clone(), None)
        }
        Some(Value::Object(o)) => {
            let name = o
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .ok_or_else(|| AppError::bad("tool_choice.function.name is required"))?;
            ("named".to_string(), Some(name.to_string()))
        }
        Some(other) => return Err(AppError::bad(format!("invalid tool_choice: {other}"))),
    };
    let history_calls = req
        .messages
        .iter()
        .filter_map(|m| m.rest.get("tool_calls").and_then(Value::as_array))
        .map(Vec::len)
        .sum();
    let mut setup = ToolSetup {
        tools,
        format: None,
        template_tools: None,
        constraint: None,
        history_calls,
    };
    if kind != "none" && !setup.tools.is_empty() && s.tool_call_parser.as_deref() == Some("ergo") {
        // SGLang's `ErgoDetector` on a model that is not Ergo: refused
        // without the CONTROL pieces, and it never parses text.
        return Err(AppError::bad(
            if s.tokenizer
                .ergo()
                .is_some_and(|t| t.control_protocol().is_some())
            {
                ergo::DETECTOR_TEXT_ERROR
            } else {
                ergo::DETECTOR_NO_CONTROL_ERROR
            },
        ));
    }
    match kind.as_str() {
        "none" => {}
        "auto" => {
            if !setup.tools.is_empty() {
                setup.template_tools = req.tools.clone();
                setup.format = s.tool_call_parser.clone();
            }
        }
        _ => {
            if setup.tools.is_empty() {
                return Err(AppError::bad(format!("tool_choice {kind} requires tools")));
            }
            if req
                .response_format
                .as_ref()
                .is_some_and(|r| r.kind != "text")
            {
                return Err(AppError::bad(
                    "response_format cannot be combined with a tool_choice that forces a call",
                ));
            }
            let schema = sglang_function_call::required_schema(
                &setup.tools,
                named.as_deref(),
                req.parallel_tool_calls.unwrap_or(true),
            )
            .ok_or_else(|| {
                AppError::bad(format!(
                    "tool_choice names a function that is not in tools: {}",
                    named.as_deref().unwrap_or("")
                ))
            })?;
            // Compact JSON keeps a weak model from padding with whitespace.
            let mut schema = schema;
            schema["x-guidance"] = json!({"whitespace_flexible": false});
            setup.constraint = Some(GrammarSpec::JsonSchema(schema.to_string()));
            setup.format = Some("json_array".into());
            setup.template_tools = match &named {
                Some(n) => req.tools.as_ref().and_then(Value::as_array).map(|a| {
                    Value::Array(
                        a.iter()
                            .filter(|t| {
                                t.pointer("/function/name").and_then(Value::as_str) == Some(n)
                            })
                            .cloned()
                            .collect(),
                    )
                }),
                None => req.tools.clone(),
            };
        }
    }
    Ok(setup)
}

/// OpenAI's streamed `tool_calls` entries for some call deltas.
fn tool_call_deltas(s: &ServerState, setup: &ToolSetup, deltas: &[CallDelta]) -> Value {
    Value::Array(
        deltas
            .iter()
            .map(|d| match &d.name {
                Some(name) => json!({
                    "index": d.index, "id": setup.call_id(s, name, d.index), "type": "function",
                    "function": {"name": name, "arguments": d.arguments},
                }),
                None => json!({"index": d.index, "function": {"arguments": d.arguments}}),
            })
            .collect(),
    )
}

/// How a chat request splits reasoning from the answer.
struct ReasoningSetup {
    spec: sglang_reasoning::Spec,
    /// Whether the model starts inside the reasoning block.
    requested: bool,
    stream: bool,
    nonempty: Option<bool>,
    /// The rendered prompt, for `response_template` formats, whose last
    /// assistant message may already have opened a region.
    prefix: String,
}

impl ReasoningSetup {
    fn parser(&self) -> ReasoningParser {
        ReasoningParser::from_spec(self.spec, self.requested, self.stream, self.nonempty)
            .with_prefix(&self.prefix)
    }
}

/// Works out reasoning parsing for a chat request, as SGLang's
/// `serving_chat.py` does: with `--reasoning-parser` set and
/// `separate_reasoning` not false, the model starts inside the reasoning
/// block when the rendered prompt leaves one open, or else when the
/// model's default reasoning mode says the request thinks. (SGLang reads
/// the first from the chat template's source; this port reads the prompt
/// the template produced.)
fn reasoning_setup(s: &ServerState, req: &ChatRequest, prompt: &str) -> Option<ReasoningSetup> {
    let name = s.reasoning_parser.as_deref()?;
    if req.separate_reasoning == Some(false) {
        return None;
    }
    let kwargs = req.chat_template_kwargs.clone().unwrap_or_default();
    // K2 Horizon's markers follow the effort; the template's value wins.
    let effort = match kwargs.get("reasoning_effort") {
        None | Some(Value::Null) => req.reasoning_effort.as_deref(),
        Some(Value::String(e)) => Some(e.as_str()),
        Some(_) => Some(""),
    };
    let spec = sglang_reasoning::spec(name)?.for_effort(effort);
    let requested = match spec.prompt_opens(prompt) {
        Some(opens) => opens,
        None => spec.request_thinks(&kwargs, req.reasoning_effort.as_deref()),
    };
    let mut nonempty = match kwargs.get("force_nonempty_content") {
        Some(Value::Bool(true)) => Some(true),
        _ => None,
    };
    if name == "granite_thinking_parser"
        && kwargs.get("enable_thinking") == Some(&Value::Bool(false))
    {
        nonempty = Some(true);
    }
    let prefix = if spec.kind == sglang_reasoning::Kind::ResponseTemplate {
        prompt.to_string()
    } else {
        String::new()
    };
    Some(ReasoningSetup {
        spec,
        requested,
        stream: req.stream_reasoning.unwrap_or(true),
        nonempty,
        prefix,
    })
}

/// Parsers whose markers are special tokens the detokenizer would drop
/// (SGLang's `_patch_reasoning_skip_special_tokens`,
/// `configure_response_template_request` for Beam, and the gpt-oss model
/// check in `_process_messages`, which keeps the Harmony tokens).
fn reasoning_keeps_special_tokens(name: &str, req: &ChatRequest) -> bool {
    match name {
        "xing4_0" | "qwen4" | "gigachat4" | "gpt-oss" => true,
        "apertus2509" | "kimi_k3" | "inkling" | "muse" | "beam" => true,
        "mistral" => req.reasoning_effort.as_deref().is_some_and(|e| e != "none"),
        _ => false,
    }
}

/// The rendered prompt and the sources of the images and videos it holds,
/// in order.
fn render_chat(
    template: &ChatTemplate,
    req: &ChatRequest,
    tools: &ToolSetup,
) -> Result<(String, MediaSources)> {
    let mut media = MediaSources::default();
    let msgs = chat_messages_json(
        &req.messages,
        template_takes_parts(template.source()),
        &mut media,
    )?;
    let prompt = template
        .render_with_kwargs(
            &msgs,
            true,
            tools.template_tools.as_ref(),
            req.chat_template_kwargs.as_ref(),
        )
        .map_err(|e| AppError::bad(e.to_string()))?;
    Ok((prompt, media))
}

/// The prompt ids a chat body would run with (for token counting).
pub(crate) fn chat_prompt_ids(
    s: &ServerState,
    body: Value,
) -> std::result::Result<Vec<u32>, compat::ChatError> {
    let err = |e: AppError| compat::ChatError {
        status: e.0,
        message: e.1,
    };
    let req: ChatRequest =
        serde_json::from_value(body).map_err(|e| compat::ChatError::bad(e.to_string()))?;
    if s.ergo {
        return ergo::ErgoChat::new(s, &req).map(|c| c.ids).map_err(err);
    }
    let template = s
        .chat_template
        .as_ref()
        .ok_or_else(|| compat::ChatError::bad("this model has no chat template"))?;
    let tools = tool_setup(s, &req).map_err(err)?;
    let (prompt, srcs) = render_chat(template, &req, &tools).map_err(err)?;
    let ids = encode(s, &prompt, false).map_err(err)?;
    if srcs.is_empty() {
        return Ok(ids);
    }
    // Count each image as the tokens it expands to.
    let media = load_media_now(s, &srcs).map_err(err)?;
    let v = s.vision.as_ref().expect("load_media_now checked");
    let counts = |items: &[MediaItem]| -> Vec<usize> {
        items
            .iter()
            .map(|i| v.processor.num_tokens(i.grid_thw))
            .collect()
    };
    expand_media_tokens(
        &ids,
        v.image_token_id,
        &counts(&media.images),
        v.video_token_id,
        &counts(&media.videos),
    )
    .map(|(ids, _)| ids)
    .map_err(compat::ChatError::bad)
}

/// A chat body's sampling parameters: the request's values, then the
/// model's `generation_config.json` defaults, then OpenAI's.
fn chat_params(s: &ServerState, req: &ChatRequest) -> SamplingParams {
    let d = &s.sampling_defaults;
    let mut extras = req.extras.clone();
    extras.top_k = extras.top_k.or(d.top_k);
    extras.min_p = extras.min_p.or(d.min_p);
    extras.repetition_penalty = extras.repetition_penalty.or(d.repetition_penalty);
    openai_params(
        req.max_completion_tokens.or(req.max_tokens),
        req.temperature.or(d.temperature),
        req.top_p.or(d.top_p),
        req.stop.clone(),
        req.presence_penalty,
        req.frequency_penalty,
        req.logit_bias.clone(),
        req.seed,
        &extras,
    )
}

/// The engine requests of a chat body's `n` choices over `ids`.
fn chat_engine_requests(
    s: &ServerState,
    req: &ChatRequest,
    headers: &HeaderMap,
    ids: Vec<u32>,
    params: SamplingParams,
    constraint: Option<GrammarSpec>,
    media: Media,
) -> Result<Vec<GenerateRequest>> {
    let routing_key = routing_key_header(headers);
    let routed_dp_rank = dp_rank_header(headers)?.or(req.extras.routed_dp_rank);
    let n = req.n.unwrap_or(1).max(1);
    let custom_logit_processor = s.logit_processor(req.extras.custom_logit_processor.clone())?;
    let watermark = s.watermark(req.extras.watermark.as_ref().map(|w| &w.0))?;
    let lora_path = lora_for(s, req.model.as_deref(), &req.extras.lora_path, 0, 1)?;
    Ok((0..n)
        .map(|j| GenerateRequest {
            input_ids: ids.clone(),
            sampling_params: with_seed_offset(&params, j),
            constraint: constraint.clone(),
            return_logprob: req.logprobs,
            top_logprobs_num: req.top_logprobs.unwrap_or(0),
            logprob_start_len: None,
            priority: req.extras.priority.unwrap_or(0),
            embed: None,
            token_ids_logprob: Vec::new(),
            extra_key: per_prompt(&req.extras.extra_key, 0, 1, "extra_key")
                .ok()
                .flatten(),
            cache_salt: per_prompt(&req.extras.cache_salt, 0, 1, "cache_salt")
                .ok()
                .flatten(),
            routing_key: routing_key.clone(),
            custom_logit_processor,
            watermark: watermark.clone(),
            lora_path: lora_path.clone(),
            session_id: None,
            routed_dp_rank,
            images: media.images.clone(),
            videos: media.videos.clone(),
        })
        .collect())
}

async fn chat_completions(
    State(s): State<Arc<ServerState>>,
    headers: HeaderMap,
    Json(req): Json<ChatRequest>,
) -> Result<Response> {
    if s.ergo {
        return ergo::chat_completions(s, headers, req).await;
    }
    let template = s
        .chat_template
        .as_ref()
        .ok_or_else(|| AppError::bad("this model has no chat template"))?;
    if req.messages.is_empty() {
        return Err(AppError::bad("messages is empty"));
    }
    let tools = Arc::new(tool_setup(&s, &req)?);
    let (prompt, srcs) = render_chat(template, &req, &tools)?;
    let media = load_media(&s, vec![srcs]).await?.remove(0);
    let reasoning = reasoning_setup(&s, &req, &prompt).map(Arc::new);
    let ids = encode(&s, &prompt, false)?;
    let constraint = match &tools.constraint {
        Some(c) => Some(c.clone()),
        None => response_format_constraint(&req.response_format)?,
    };
    let n = req.n.unwrap_or(1).max(1);
    let mut params = chat_params(&s, &req);
    if tools.format.is_some() {
        // Tool-call markers are often special tokens.
        params.skip_special_tokens = false;
    }
    if reasoning.is_some()
        && s.reasoning_parser
            .as_deref()
            .is_some_and(|n| reasoning_keeps_special_tokens(n, &req))
    {
        params.skip_special_tokens = false;
    }
    let reqs = chat_engine_requests(&s, &req, &headers, ids, params, constraint, media)?;
    let id = s.id("chatcmpl");
    let model = req.model.clone().unwrap_or_else(|| s.model_name.clone());
    let created = now();
    let rx = s.engine.submit(reqs);
    let return_logprob = req.logprobs;

    if req.stream {
        let include_usage = req.stream_options.as_ref().is_some_and(|o| o.include_usage);
        let continuous = req
            .stream_options
            .as_ref()
            .is_some_and(|o| o.include_usage && o.continuous_usage_stats);
        let mut started = vec![false; n];
        let mut usage = vec![(0usize, 0usize, 0usize); n];
        let mut parsers: Vec<Option<ToolCallParser>> = (0..n).map(|_| tools.parser()).collect();
        let mut thinkers: Vec<Option<ReasoningParser>> = (0..n)
            .map(|_| reasoning.as_ref().map(|r| r.parser()))
            .collect();
        let st = s.clone();
        let chunk = move |choice: Value| {
            json!({
                "id": id, "object": "chat.completion.chunk", "created": created,
                "model": model, "choices": [choice],
            })
        };
        let usage_chunk = {
            let chunk = chunk.clone();
            move |u: Usage| {
                let mut c = chunk(Value::Null);
                c["choices"] = json!([]);
                c["usage"] = json!(u);
                c
            }
        };
        return Ok(sse(rx, n, move |ev| match ev {
            StreamEvent::Out(i, o) => {
                let mut out = Vec::new();
                if !started[i] {
                    started[i] = true;
                    out.push(chunk(json!({
                        "index": i, "delta": {"role": "assistant", "content": ""},
                        "logprobs": null, "finish_reason": null,
                    })));
                }
                usage[i] = (o.prompt_tokens, o.completion_tokens, o.cached_tokens);
                let (thought, text) = match thinkers[i].as_mut() {
                    Some(t) => {
                        let mut r = t.push(&o.text);
                        if o.finish_reason.is_some() {
                            r.extend(t.finish());
                        }
                        (r.reasoning, r.normal)
                    }
                    None => (String::new(), o.text.clone()),
                };
                let mut lp = if return_logprob && !o.logprobs.is_empty() {
                    chat_logprobs(&st, &o.logprobs)
                } else {
                    Value::Null
                };
                if !thought.is_empty() {
                    out.push(chunk(json!({
                        "index": i, "delta": {"reasoning_content": thought},
                        "logprobs": std::mem::take(&mut lp), "finish_reason": null,
                    })));
                }
                let (content, calls) = match parsers[i].as_mut() {
                    Some(p) => {
                        let mut d = p.push(&text);
                        if o.finish_reason.is_some() {
                            let f = p.finish();
                            d.normal_text.push_str(&f.normal_text);
                            d.calls.extend(f.calls);
                        }
                        (d.normal_text, d.calls)
                    }
                    None => (text, Vec::new()),
                };
                if !content.is_empty() || (!lp.is_null() && calls.is_empty()) {
                    out.push(chunk(json!({
                        "index": i, "delta": {"content": content},
                        "logprobs": std::mem::take(&mut lp), "finish_reason": null,
                    })));
                }
                if !calls.is_empty() {
                    out.push(chunk(json!({
                        "index": i, "delta": {"tool_calls": tool_call_deltas(&st, &tools, &calls)},
                        "logprobs": lp, "finish_reason": null,
                    })));
                }
                if let Some(f) = &o.finish_reason {
                    let called = parsers[i].as_ref().is_some_and(ToolCallParser::has_calls);
                    let (reason, matched) = if called && f.openai() == "stop" {
                        ("tool_calls", Value::Null)
                    } else {
                        (f.openai(), matched_stop(f))
                    };
                    out.push(chunk(json!({
                        "index": i, "delta": {}, "logprobs": null,
                        "finish_reason": reason, "matched_stop": matched,
                    })));
                }
                if continuous {
                    let u = json!(Usage::new(
                        o.prompt_tokens,
                        o.completion_tokens,
                        o.cached_tokens
                    ));
                    for c in &mut out {
                        c["usage"] = u.clone();
                    }
                }
                out
            }
            StreamEvent::End => {
                if include_usage {
                    vec![usage_chunk(total_usage(&usage, n))]
                } else {
                    Vec::new()
                }
            }
        }));
    }

    let choices = collect(rx, n).await?;
    let usage: Vec<(usize, usize, usize)> = choices
        .iter()
        .map(|c| (c.prompt_tokens, c.completion_tokens, c.cached_tokens))
        .collect();
    let out: Vec<Value> = choices
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let (thought, text) = match &reasoning {
                Some(r) => {
                    let p = r.parser().parse_complete(&c.text);
                    (Some(p.reasoning), p.normal)
                }
                None => (None, c.text.clone()),
            };
            let mut message = json!({"role": "assistant", "content": text});
            if let Some(t) = thought {
                message["reasoning_content"] = if t.is_empty() { Value::Null } else { json!(t) };
            }
            let mut finish = json!(finish_reason_str(&c.finish));
            let mut matched = c.finish.as_ref().map(matched_stop).unwrap_or(Value::Null);
            if let Some(f) = tools.format.as_deref().and_then(format_by_name) {
                let (content, calls) = parse_complete(f.as_ref(), &tools.tools, &text);
                message["content"] = json!(content);
                if !calls.is_empty() {
                    if content.is_empty() {
                        message["content"] = Value::Null;
                    }
                    message["tool_calls"] = Value::Array(
                        calls
                            .iter()
                            .enumerate()
                            .map(|(k, call)| {
                                json!({
                                    "id": tools.call_id(&s, &call.name, k), "index": k, "type": "function",
                                    "function": {"name": call.name, "arguments": call.arguments},
                                })
                            })
                            .collect(),
                    );
                    if finish == "stop" {
                        finish = json!("tool_calls");
                        matched = Value::Null;
                    }
                }
            }
            json!({
                "index": i,
                "message": message,
                "logprobs": if return_logprob { chat_logprobs(&s, &c.logprobs) } else { Value::Null },
                "finish_reason": finish,
                "matched_stop": matched,
            })
        })
        .collect();
    Ok(Json(json!({
        "id": id, "object": "chat.completion", "created": created, "model": model,
        "choices": out, "usage": total_usage(&usage, n),
    }))
    .into_response())
}

/// A plain chat template for `--load-format dummy` and for models whose
/// tokenizer config has none (`--chat-template plain`).
pub const PLAIN_CHAT_TEMPLATE: &str = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}{% if add_generation_prompt %}assistant:{% endif %}";

#[cfg(test)]
mod tests;

// ---------------------------------------------------------------------------
// /v1/score and /v1/rerank

/// Scores from label logprobs (SGLang's `_convert_logprobs_to_scores`).
fn label_scores(lps: &[f32], apply_softmax: bool, temperature: f64) -> Vec<f64> {
    if apply_softmax {
        let max = lps.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        if max == f64::NEG_INFINITY {
            return vec![0.0; lps.len()];
        }
        let w: Vec<f64> = lps
            .iter()
            .map(|&l| ((l as f64 - max) / temperature).exp())
            .collect();
        let sum: f64 = w.iter().sum();
        w.into_iter().map(|x| x / sum).collect()
    } else {
        lps.iter()
            .map(|&l| {
                if l == f32::NEG_INFINITY {
                    0.0
                } else {
                    (l as f64).exp()
                }
            })
            .collect()
    }
}

/// Runs each prompt one step and returns the logprobs of its labels at
/// the next position, with the prompt token counts.
async fn label_logprobs(
    s: &ServerState,
    prompts: Vec<Vec<u32>>,
    labels: &[Vec<u32>],
) -> Result<Vec<(Vec<f32>, usize)>> {
    let reqs: Vec<GenerateRequest> = prompts
        .into_iter()
        .zip(labels)
        .map(|(ids, l)| GenerateRequest {
            input_ids: ids,
            sampling_params: SamplingParams {
                max_new_tokens: Some(1),
                temperature: 0.0,
                ignore_eos: true,
                ..Default::default()
            },
            return_logprob: true,
            token_ids_logprob: l.clone(),
            ..Default::default()
        })
        .collect();
    let n = reqs.len();
    let choices = collect(s.engine.submit(reqs), n).await?;
    choices
        .into_iter()
        .zip(labels)
        .map(|(c, l)| {
            if let Some(FinishReason::Abort(m)) = &c.finish {
                return Err(AppError::bad(m.clone()));
            }
            let got = c
                .logprobs
                .first()
                .map(|t| t.token_ids_logprobs.clone())
                .unwrap_or_default();
            let lps = l
                .iter()
                .map(|id| {
                    got.iter()
                        .find(|(t, _)| t == id)
                        .map(|(_, p)| *p)
                        .unwrap_or(f32::NEG_INFINITY)
                })
                .collect();
            Ok((lps, c.prompt_tokens))
        })
        .collect()
}

async fn score(
    State(s): State<Arc<ServerState>>,
    Json(req): Json<ScoringRequest>,
) -> Result<Response> {
    if !req.temperature.is_finite() || req.temperature <= 0.0 {
        return Err(AppError::bad(
            "temperature must be finite and greater than zero",
        ));
    }
    if req.temperature != 1.0 && !req.apply_softmax {
        return Err(AppError::bad("temperature requires apply_softmax=True"));
    }
    if req.return_pooled_hidden_states {
        return Err(AppError::bad(
            "return_pooled_hidden_states is only supported for non-generation models",
        ));
    }
    if req.score_extraction_token.is_some() || req.embed_override_token_id.is_some() {
        return Err(AppError::bad(
            "score_extraction_token and embedding overrides are not supported",
        ));
    }
    let Some(labels) = req.label_token_ids.clone() else {
        return Err(AppError::bad(
            "label_token_ids is required for generation (CausalLM) models.",
        ));
    };
    let Some(items) = req.items.clone() else {
        return Err(AppError::bad("items must be provided"));
    };
    let model = req.model.clone().unwrap_or_else(|| s.model_name.clone());
    let num_items = match &items {
        ScoreItems::Text(_) => 1,
        ScoreItems::Texts(v) => v.len(),
        ScoreItems::IdLists(v) => v.len(),
    };
    if num_items == 0 {
        let mut body = json!({
            "scores": [], "pooled_hidden_states": null, "token_logprobs": null,
            "model": model, "usage": {"prompt_tokens": 0, "total_tokens": 0,
            "completion_tokens": 0}, "object": "scoring",
        });
        if req.return_token_logprobs {
            body["token_logprobs"] = json!([]);
        }
        return Ok(Json(body).into_response());
    }
    let labels: Vec<Vec<u32>> = match labels {
        LabelIds::Shared(l) => {
            if l.is_empty() {
                return Err(AppError::bad("label_token_ids must be a nonempty list"));
            }
            vec![l; num_items]
        }
        LabelIds::PerItem(ls) => {
            if ls.is_empty() {
                return Err(AppError::bad("label_token_ids must be a nonempty list"));
            }
            if ls.len() != num_items {
                return Err(AppError::bad("label_token_ids must have one list per item"));
            }
            ls
        }
    };
    let vocab = s.tokenizer.vocab_size();
    for l in &labels {
        if l.is_empty() {
            return Err(AppError::bad(
                "each item must have a nonempty candidate list",
            ));
        }
        let mut seen = std::collections::HashSet::new();
        if !l.iter().all(|t| seen.insert(*t)) {
            return Err(AppError::bad(
                "label_token_ids must not contain duplicate tokens",
            ));
        }
        if let Some(t) = l.iter().find(|&&t| t as usize >= vocab) {
            return Err(AppError::bad(format!(
                "Token ID {t} is out of vocabulary (vocab size: {vocab})"
            )));
        }
    }
    let prompts: Vec<Vec<u32>> = match (&req.query, &items) {
        (None | Some(ScoreQuery::Text(_)), ScoreItems::Text(_) | ScoreItems::Texts(_)) => {
            let q = match &req.query {
                Some(ScoreQuery::Text(q)) => q.as_str(),
                _ => "",
            };
            let texts: Vec<&str> = match &items {
                ScoreItems::Text(t) => vec![t],
                ScoreItems::Texts(ts) => ts.iter().map(String::as_str).collect(),
                ScoreItems::IdLists(_) => unreachable!(),
            };
            texts
                .into_iter()
                .map(|item| {
                    let text = if req.item_first {
                        format!("{item}{q}")
                    } else {
                        format!("{q}{item}")
                    };
                    encode(&s, &text, true)
                })
                .collect::<Result<_>>()?
        }
        (None | Some(ScoreQuery::Ids(_)), ScoreItems::IdLists(lists)) => {
            let q: &[u32] = match &req.query {
                Some(ScoreQuery::Ids(q)) => q,
                _ => &[],
            };
            lists
                .iter()
                .map(|item| {
                    if req.item_first {
                        [item.as_slice(), q].concat()
                    } else {
                        [q, item.as_slice()].concat()
                    }
                })
                .collect()
        }
        _ => {
            return Err(AppError::bad(
                "query and items must both be text or both be token ids",
            ))
        }
    };
    if prompts.iter().any(|p| p.is_empty()) {
        return Err(AppError::bad("a query and item pair is empty"));
    }
    let out = label_logprobs(&s, prompts, &labels).await?;
    let prompt_tokens: usize = out.iter().map(|o| o.1).sum();
    let scores: Vec<Vec<f64>> = out
        .iter()
        .map(|(lps, _)| label_scores(lps, req.apply_softmax, req.temperature))
        .collect();
    let token_logprobs = req.return_token_logprobs.then(|| {
        out.iter()
            .map(|(lps, _)| {
                lps.iter()
                    .map(|&l| if l.is_finite() { json!(l) } else { json!(null) })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    });
    Ok(Json(json!({
        "scores": scores,
        "pooled_hidden_states": null,
        "token_logprobs": token_logprobs,
        "model": model,
        "usage": {"prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens,
                  "completion_tokens": 0},
        "object": "scoring",
    }))
    .into_response())
}

/// A rerank input as text: a string, or the text parts of a content list
/// joined with spaces. `Err` names the first non-text part.
fn rerank_text(v: &Value) -> std::result::Result<String, String> {
    match v {
        Value::String(t) => Ok(t.clone()),
        Value::Array(parts) => {
            let mut texts = Vec::new();
            for p in parts {
                match p["type"].as_str() {
                    Some("text") => texts.push(p["text"].as_str().unwrap_or("").to_string()),
                    Some(other) => return Err(other.to_string()),
                    None => return Err("unknown".into()),
                }
            }
            Ok(texts.join(" "))
        }
        _ => Err("unknown".into()),
    }
}

/// Whether a template is a Qwen3-style yes/no reranker template.
fn is_yes_no_reranker(src: &str) -> bool {
    let t = src.to_lowercase();
    t.contains("answer can only be \"yes\" or \"no\"")
        || (t.contains("answer can only be") && t.contains("\"yes\"") && t.contains("\"no\""))
}

/// Whether the template filters messages by `role == <role>` (SGLang reads
/// this from the parsed template; this checks the source text).
fn compares_role(src: &str, role: &str) -> bool {
    let compact: String = src.chars().filter(|c| !c.is_whitespace()).collect();
    ["==", "isequalto", "iseq"].iter().any(|op| {
        ["'", "\""]
            .iter()
            .any(|q| compact.contains(&format!("role{op}{q}{role}{q}")))
    })
}

async fn rerank(
    State(s): State<Arc<ServerState>>,
    Json(req): Json<RerankRequest>,
) -> Result<Response> {
    if req.top_n.is_some_and(|n| n < 1) {
        return Err(AppError::bad(
            "Value error, parameter top_n should be larger than 0.",
        ));
    }
    let empty = |v: &Value| match v {
        Value::Null => true,
        Value::String(t) => t.is_empty(),
        Value::Array(a) => a.is_empty(),
        _ => false,
    };
    if empty(&req.query) {
        return Err(AppError::bad("Query cannot be empty"));
    }
    if req.query.as_str().is_some_and(|q| q.trim().is_empty()) {
        return Err(AppError::bad("Query cannot be empty or whitespace only"));
    }
    if req.documents.is_empty() {
        return Err(AppError::bad("Documents cannot be empty"));
    }
    for d in &req.documents {
        if empty(d) {
            return Err(AppError::bad("Each document must be a non-empty string"));
        }
        if d.as_str().is_some_and(|t| t.trim().is_empty()) {
            return Err(AppError::bad(
                "Each document cannot be empty or whitespace only",
            ));
        }
    }
    let nontext =
        |e: String| AppError::bad(format!("only text rerank inputs are supported, got {e}"));
    let query = rerank_text(&req.query).map_err(nontext)?;
    let docs: Vec<String> = req
        .documents
        .iter()
        .map(|d| rerank_text(d).map_err(nontext))
        .collect::<Result<_>>()?;
    let Some(tmpl) = s
        .chat_template
        .as_ref()
        .filter(|t| is_yes_no_reranker(t.source()))
    else {
        if s.classifier.is_none() {
            return Err(AppError::bad(
                "this server reranks with a yes/no reranker chat template \
                 (Qwen3-Reranker style) or a sequence-classification \
                 (cross-encoder) model; this model is neither",
            ));
        }
        // Cross-encoder: each (query, document) pair through the
        // tokenizer's pair encoding, scored by the head's first output.
        let pairs = docs
            .iter()
            .map(|d| {
                s.tokenizer
                    .encode_pair(&query, d, true)
                    .map_err(|e| AppError::bad(e.to_string()))
            })
            .collect::<Result<Vec<_>>>()?;
        let n = pairs.len();
        let out = embed(&s, pairs, None, vec![None; n]).await?;
        let scores: Vec<f64> = out
            .iter()
            .map(|(e, _, _)| e.first().copied().unwrap_or_default() as f64)
            .collect();
        return Ok(Json(rerank_body(&req, scores)).into_response());
    };

    let yes_no = |w: &str| -> Result<u32> {
        match encode(&s, w, false)?.as_slice() {
            [id] => Ok(*id),
            _ => s.tokenizer.token_to_id(w).ok_or_else(|| {
                AppError::bad(format!("the tokenizer has no single token for {w:?}"))
            }),
        }
    };
    let (yes, no) = (yes_no("yes")?, yes_no("no")?);

    let src = tmpl.source();
    let by_role = compares_role(src, "query") && compares_role(src, "document");
    let adds_system = compares_role(src, "system");
    let (qr, dr) = if by_role {
        ("query", "document")
    } else {
        ("user", "user")
    };
    let mut prompts = Vec::with_capacity(docs.len());
    for doc in &docs {
        let mut messages = vec![
            json!({"role": qr, "content": query}),
            json!({"role": dr, "content": doc}),
        ];
        let instruct = req.instruct.as_deref().filter(|i| !i.is_empty());
        if let (Some(i), true, true) = (instruct, by_role, adds_system) {
            messages.insert(0, json!({"role": "system", "content": i}));
        }
        let mut vars = serde_json::Map::new();
        vars.insert("messages".into(), Value::Array(messages));
        if let Some(i) = instruct {
            vars.insert("instruct".into(), json!(i));
        }
        let text = tmpl
            .render_plain(&vars)
            .map_err(|e| AppError::bad(e.to_string()))?;
        prompts.push(encode(&s, &text, true)?);
    }
    let labels = vec![vec![yes, no]; prompts.len()];
    let out = label_logprobs(&s, prompts, &labels).await?;
    let results: Vec<(f64, usize)> = out
        .iter()
        .enumerate()
        .map(|(i, (lps, _))| {
            let p = label_scores(lps, false, 1.0);
            let sum = p[0] + p[1];
            (if sum == 0.0 { 0.0 } else { p[0] / sum }, i)
        })
        .collect();
    Ok(Json(rerank_body(
        &req,
        results.into_iter().map(|r| r.0).collect(),
    ))
    .into_response())
}

/// Results sorted by score, best first, cut to `top_n`.
fn rerank_body(req: &RerankRequest, scores: Vec<f64>) -> Vec<Value> {
    let mut results: Vec<(f64, usize)> = scores.into_iter().zip(0..).collect();
    results.sort_by(|a, b| b.0.total_cmp(&a.0));
    if let Some(n) = req.top_n {
        results.truncate(n as usize);
    }
    results
        .into_iter()
        .map(|(score, i)| {
            let mut r = json!({"score": score, "index": i, "meta_info": null});
            if req.return_documents {
                r["document"] = req.documents[i].clone();
            }
            r
        })
        .collect()
}
