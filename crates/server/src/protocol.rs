//! Request and response bodies: OpenAI's completions and chat completions,
//! and SGLang's native `/generate`.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sglang_sampling::{OneOrMany, SamplingParams};

/// `"text"`, `["a", "b"]`, `[1, 2]` or `[[1, 2], [3]]`.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum Prompt {
    Text(String),
    Texts(Vec<String>),
    Ids(Vec<u32>),
    IdLists(Vec<Vec<u32>>),
}

/// Chat sampling defaults from the model's `generation_config.json`
/// (SGLang's `--sampling-defaults model`, its default): a chat request that
/// leaves one of these unset gets the model's value before OpenAI's
/// (`ModelConfig.get_default_sampling_params`, `to_sampling_params`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SamplingDefaults {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i64>,
    pub min_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
}

impl SamplingDefaults {
    /// The keys SGLang reads from a `generation_config.json` text; keys
    /// that are absent or null stay unset.
    pub fn from_generation_config(json: &str) -> Result<Self, String> {
        let v: Value =
            serde_json::from_str(json).map_err(|e| format!("generation_config.json: {e}"))?;
        let f = |k: &str| v.get(k).and_then(Value::as_f64);
        Ok(SamplingDefaults {
            temperature: f("temperature").map(|x| x as f32),
            top_p: f("top_p").map(|x| x as f32),
            top_k: f("top_k").map(|x| x as i64),
            min_p: f("min_p").map(|x| x as f32),
            repetition_penalty: f("repetition_penalty").map(|x| x as f32),
        })
    }

    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

/// SGLang-specific sampling extras accepted on the OpenAI endpoints.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct Extras {
    pub top_k: Option<i64>,
    pub min_p: Option<f32>,
    pub min_tokens: Option<usize>,
    pub repetition_penalty: Option<f32>,
    pub stop_token_ids: Option<Vec<u32>>,
    pub stop_regex: Option<OneOrMany>,
    pub ignore_eos: Option<bool>,
    pub skip_special_tokens: Option<bool>,
    pub no_stop_trim: Option<bool>,
    pub regex: Option<String>,
    pub json_schema: Option<String>,
    pub ebnf: Option<String>,
    pub priority: Option<i64>,
    /// Prefix-cache namespace: one string, or one per prompt.
    pub extra_key: Option<OneOrManyText>,
    pub cache_salt: Option<OneOrManyText>,
    /// A built-in custom logit processor's name.
    pub custom_logit_processor: Option<String>,
    /// Arguments for the custom logit processor.
    pub custom_params: Option<serde_json::Map<String, serde_json::Value>>,
    /// Text watermark control (`enabled`, `key`, `context_window`).
    pub watermark: Option<sglang_sampling::RawWatermark>,
    /// LoRA adapter name (the `model` field's `base:adapter` form wins).
    pub lora_path: Option<LoraPath>,
    /// The data-parallel replica to run on (the `X-Data-Parallel-Rank`
    /// header wins).
    pub routed_dp_rank: Option<i64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
    /// Puts the running usage on every chunk (SGLang's extension).
    #[serde(default)]
    pub continuous_usage_stats: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub prompt: Prompt,
    pub max_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub n: Option<usize>,
    #[serde(default)]
    pub stream: bool,
    pub stream_options: Option<StreamOptions>,
    pub logprobs: Option<usize>,
    #[serde(default)]
    pub echo: bool,
    pub stop: Option<OneOrMany>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub logit_bias: Option<HashMap<String, f32>>,
    pub seed: Option<i64>,
    #[serde(default)]
    pub user: Option<String>,
    #[serde(flatten)]
    pub extras: Extras,
}

/// Message content: a string or a list of parts (text, and images for a
/// vision-language model).
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum Content {
    Text(String),
    Parts(Vec<Value>),
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatMessageIn {
    pub role: String,
    #[serde(default)]
    pub content: Option<Content>,
    #[serde(flatten)]
    pub rest: serde_json::Map<String, Value>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ResponseFormat {
    #[serde(rename = "type")]
    pub kind: String,
    pub json_schema: Option<JsonSchemaFormat>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct JsonSchemaFormat {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(alias = "schema_")]
    pub schema: Option<Value>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<ChatMessageIn>,
    pub max_tokens: Option<usize>,
    pub max_completion_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub n: Option<usize>,
    #[serde(default)]
    pub stream: bool,
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub logprobs: bool,
    pub top_logprobs: Option<usize>,
    pub stop: Option<OneOrMany>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub logit_bias: Option<HashMap<String, f32>>,
    pub seed: Option<i64>,
    pub response_format: Option<ResponseFormat>,
    pub tools: Option<Value>,
    /// `"none"`, `"auto"`, `"required"` or `{"type": "function",
    /// "function": {"name": ...}}`.
    pub tool_choice: Option<Value>,
    pub parallel_tool_calls: Option<bool>,
    #[serde(default)]
    pub user: Option<String>,
    /// Extra chat-template variables, such as `enable_thinking`.
    pub chat_template_kwargs: Option<serde_json::Map<String, Value>>,
    /// Splits reasoning into `reasoning_content` (default true; needs
    /// `--reasoning-parser`).
    pub separate_reasoning: Option<bool>,
    /// Streams reasoning as it comes (default true); false sends it in one
    /// piece when the block closes.
    pub stream_reasoning: Option<bool>,
    pub reasoning_effort: Option<String>,
    /// Continue the final assistant message instead of starting a new
    /// one (read by Ergo's chat encoding).
    pub continue_final_message: Option<bool>,
    #[serde(flatten)]
    pub extras: Extras,
}

/// SGLang's `/generate` body (`GenerateReqInput`).
#[derive(Debug, Clone, Deserialize)]
pub struct GenerateBody {
    pub text: Option<OneOrManyText>,
    pub input_ids: Option<IdsOrBatch>,
    #[serde(default)]
    pub sampling_params: Option<SamplingParams>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub return_logprob: bool,
    #[serde(default)]
    pub top_logprobs_num: usize,
    /// Prompt position to start prompt logprobs at; -1 (the default) for
    /// none.
    #[serde(default)]
    pub logprob_start_len: Option<i64>,
    /// With `return_logprob`, token ids whose logprobs are returned at
    /// every output position (`output_token_ids_logprobs`).
    #[serde(default)]
    pub token_ids_logprob: Option<Vec<u32>>,
    #[serde(default)]
    pub priority: Option<i64>,
    /// Prefix-cache namespace: one string, or one per prompt.
    #[serde(default)]
    pub extra_key: Option<OneOrManyText>,
    #[serde(default)]
    pub cache_salt: Option<OneOrManyText>,
    /// Key for the routing-key schedule policy.
    pub routing_key: Option<String>,
    /// The data-parallel replica to run on.
    #[serde(default)]
    pub routed_dp_rank: Option<i64>,
    /// Images for a vision-language model: one source (a `data:` URL, a
    /// file path or base64) or a list of them for one prompt; for a batch,
    /// one entry (a source or a list) per prompt.
    #[serde(default)]
    pub image_data: Option<Value>,
    /// Videos, normalized as `image_data`; a video is one source (an
    /// animated GIF) or a list of frame sources.
    #[serde(default)]
    pub video_data: Option<Value>,
    /// A built-in custom logit processor: one name, or one per prompt.
    #[serde(default)]
    pub custom_logit_processor: Option<OneOrManyText>,
    /// Text watermark control: one object, or one per prompt.
    #[serde(default)]
    pub watermark: Option<sglang_sampling::RawWatermark>,
    /// LoRA adapter name: one, or one per prompt (`null` for the base
    /// model).
    #[serde(default)]
    pub lora_path: Option<LoraPath>,
    /// Continue a session opened with `/open_session`.
    #[serde(default)]
    pub session_params: Option<crate::sessions::SessionParams>,
    /// Tag this request's KV with a session for
    /// `--enable-session-radix-cache` (no open needed).
    #[serde(default)]
    pub session_id: Option<String>,
    /// The request id (`meta_info.id`); generated when absent.
    #[serde(default)]
    pub rid: Option<String>,
}

/// SGLang's `lora_path`: one adapter name, or one per prompt.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum LoraPath {
    One(String),
    Many(Vec<Option<String>>),
}

/// `/load_lora_adapter` (SGLang's `LoadLoRAAdapterReqInput`).
#[derive(Debug, Clone, Deserialize)]
pub struct LoadLoraBody {
    pub lora_name: String,
    pub lora_path: String,
    #[serde(default)]
    pub pinned: bool,
}

/// `/unload_lora_adapter`.
#[derive(Debug, Clone, Deserialize)]
pub struct UnloadLoraBody {
    pub lora_name: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum OneOrManyText {
    One(String),
    Many(Vec<String>),
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum IdsOrBatch {
    One(Vec<u32>),
    Many(Vec<Vec<u32>>),
}

#[derive(Debug, Clone, Serialize)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<PromptTokensDetails>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PromptTokensDetails {
    pub cached_tokens: usize,
}

impl Usage {
    pub fn new(prompt: usize, completion: usize, cached: usize) -> Self {
        Usage {
            prompt_tokens: prompt,
            completion_tokens: completion,
            total_tokens: prompt + completion,
            prompt_tokens_details: (cached > 0).then_some(PromptTokensDetails {
                cached_tokens: cached,
            }),
        }
    }
}

/// Fills the common OpenAI sampling fields into SGLang sampling params.
#[allow(clippy::too_many_arguments)]
pub fn openai_params(
    max_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    stop: Option<OneOrMany>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    logit_bias: Option<HashMap<String, f32>>,
    seed: Option<i64>,
    extras: &Extras,
) -> SamplingParams {
    let d = SamplingParams::default();
    SamplingParams {
        max_new_tokens: max_tokens,
        temperature: temperature.unwrap_or(d.temperature),
        top_p: top_p.unwrap_or(d.top_p),
        top_k: extras.top_k.unwrap_or(d.top_k),
        min_p: extras.min_p.unwrap_or(d.min_p),
        stop,
        stop_token_ids: extras.stop_token_ids.clone(),
        stop_regex: extras.stop_regex.clone(),
        presence_penalty: presence_penalty.unwrap_or(0.0),
        frequency_penalty: frequency_penalty.unwrap_or(0.0),
        repetition_penalty: extras.repetition_penalty.unwrap_or(1.0),
        min_new_tokens: extras.min_tokens.unwrap_or(0),
        ignore_eos: extras.ignore_eos.unwrap_or(false),
        skip_special_tokens: extras.skip_special_tokens.unwrap_or(true),
        no_stop_trim: extras.no_stop_trim.unwrap_or(false),
        regex: extras.regex.clone(),
        json_schema: extras.json_schema.clone(),
        ebnf: extras.ebnf.clone(),
        logit_bias,
        sampling_seed: seed,
        custom_params: extras.custom_params.clone(),
        ..d
    }
}

/// OpenAI's `/v1/embeddings` body (SGLang's `EmbeddingRequest`).
#[derive(Debug, Clone, Deserialize)]
pub struct EmbeddingRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub input: Prompt,
    /// `"float"` (the default) or `"base64"` (little-endian f32).
    #[serde(default)]
    pub encoding_format: Option<String>,
    /// Keep the first this many dimensions (then normalize again).
    #[serde(default)]
    pub dimensions: Option<usize>,
    #[serde(default)]
    pub user: Option<String>,
    #[serde(default)]
    pub lora_path: Option<LoraPath>,
}

/// SGLang's native `/encode` body (`EmbeddingReqInput`).
#[derive(Debug, Clone, Deserialize)]
pub struct EncodeBody {
    pub text: Option<OneOrManyText>,
    pub input_ids: Option<IdsOrBatch>,
    #[serde(default)]
    pub dimensions: Option<usize>,
    #[serde(default)]
    pub lora_path: Option<LoraPath>,
}

/// A text or pre-tokenized `/v1/score` query.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum ScoreQuery {
    Text(String),
    Ids(Vec<u32>),
}

/// `/v1/score` items: one text, several texts, or token-id lists.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum ScoreItems {
    Text(String),
    Texts(Vec<String>),
    IdLists(Vec<Vec<u32>>),
}

/// Label ids shared by every item, or one list per item.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum LabelIds {
    Shared(Vec<u32>),
    PerItem(Vec<Vec<u32>>),
}

/// SGLang's `/v1/score` body (`ScoringRequest`), without embedding
/// overrides and setwise readout.
#[derive(Debug, Clone, Deserialize)]
pub struct ScoringRequest {
    #[serde(default)]
    pub query: Option<ScoreQuery>,
    #[serde(default)]
    pub items: Option<ScoreItems>,
    #[serde(default)]
    pub label_token_ids: Option<LabelIds>,
    #[serde(default)]
    pub apply_softmax: bool,
    #[serde(default = "one")]
    pub temperature: f64,
    #[serde(default)]
    pub return_token_logprobs: bool,
    #[serde(default)]
    pub item_first: bool,
    #[serde(default)]
    pub return_pooled_hidden_states: bool,
    #[serde(default)]
    pub score_extraction_token: Option<String>,
    #[serde(default)]
    pub embed_override_token_id: Option<u32>,
    #[serde(default)]
    pub rid: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
}

fn one() -> f64 {
    1.0
}

/// SGLang's `/v1/rerank` body (`V1RerankReqInput`), text documents only.
#[derive(Debug, Clone, Deserialize)]
pub struct RerankRequest {
    pub query: Value,
    pub documents: Vec<Value>,
    #[serde(default)]
    pub instruct: Option<String>,
    #[serde(default)]
    pub top_n: Option<i64>,
    #[serde(default = "yes")]
    pub return_documents: bool,
    #[serde(default)]
    pub model: Option<String>,
}

fn yes() -> bool {
    true
}
