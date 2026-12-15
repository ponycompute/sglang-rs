//! `sglang-rs`: serve a model over HTTP, like `python -m sglang.launch_server`.
#![recursion_limit = "256"]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use clap::Parser;
use serde_json::json;
use sglang_engine::{Engine, EngineConfig, NgramConfig};
use sglang_grammar::{Backend, GrammarConfig};
use sglang_model::{Device, Llama, ModelConfig};
use sglang_scheduler::{PriorityConfig, SchedulePolicy};
use sglang_server::protocol::SamplingDefaults;
use sglang_server::{router, EngineHandle, LoadBalanceMethod, ServerState, PLAIN_CHAT_TEMPLATE};
use sglang_tokenizer::{ChatTemplate, Tokenizer};

#[derive(Parser, Debug)]
#[command(
    name = "sglang-rs",
    about = "An experimental Rust port of SGLang's server"
)]
struct Args {
    /// A Hugging Face model directory (config.json, *.safetensors,
    /// tokenizer.json). Not needed with `--load-format dummy`.
    #[arg(long)]
    model_path: Option<PathBuf>,
    /// `auto` reads safetensors; `dummy` uses random weights (a tiny model
    /// and a test tokenizer when there is no model path).
    #[arg(long, default_value = "auto")]
    load_format: String,
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 30000)]
    port: u16,
    #[arg(long)]
    served_model_name: Option<String>,
    /// A chat template file (Jinja), or `plain` for a simple built-in one.
    #[arg(long)]
    chat_template: Option<String>,
    /// KV cache size in tokens.
    #[arg(long, default_value_t = 16384)]
    max_total_tokens: usize,
    #[arg(long, default_value_t = 16384)]
    max_prefill_tokens: usize,
    /// Chunk size for long prompts; -1 turns chunking off.
    #[arg(long, default_value_t = 8192, allow_hyphen_values = true)]
    chunked_prefill_size: i64,
    #[arg(long)]
    enable_mixed_chunk: bool,
    /// Let requests name a built-in custom logit processor.
    #[arg(long)]
    enable_custom_logit_processor: bool,
    #[arg(long)]
    max_running_requests: Option<usize>,
    #[arg(long, default_value = "fcfs",
          value_parser = clap::builder::PossibleValuesParser::new(SchedulePolicy::NAMES))]
    schedule_policy: String,
    /// Shortest-prefill-first lowers a waiting request's rank by this many
    /// tokens per prefill token processed while it waited.
    #[arg(long, default_value_t = 0.0)]
    shortest_prefill_aging_factor: f64,
    /// UniBoost decay rate per second.
    #[arg(long, default_value_t = 10.0)]
    uniboost_gamma: f64,
    #[arg(long)]
    disable_overlap_schedule: bool,
    #[arg(long)]
    enable_priority_scheduling: bool,
    #[arg(long)]
    schedule_low_priority_values_first: bool,
    #[arg(long, default_value_t = 1)]
    page_size: usize,
    /// Which cached prefix is evicted first: lru, lfu, fifo, mru, filo,
    /// priority or slru.
    #[arg(long, default_value = "lru", value_parser = clap::builder::PossibleValuesParser::new(sglang_scheduler::EvictionPolicy::NAMES))]
    radix_eviction_policy: String,
    /// NGRAM (prompt lookup), STANDALONE (a draft model), EAGLE (an
    /// EAGLE-1/2 head) or EAGLE3 (an EAGLE3 head); EAGLE heads draft token
    /// trees with --speculative-eagle-topk > 1. The draft comes from
    /// --speculative-draft-model-path. NEXTN / MTP is not ported.
    #[arg(long)]
    speculative_algorithm: Option<String>,
    /// The draft model for STANDALONE (a directory like --model-path, with
    /// the same vocabulary) or the EAGLE head's directory.
    #[arg(long)]
    speculative_draft_model_path: Option<PathBuf>,
    #[arg(long, default_value_t = 4)]
    speculative_num_draft_tokens: usize,
    /// EAGLE draft steps (defaults to --speculative-num-draft-tokens - 1).
    #[arg(long)]
    speculative_num_steps: Option<usize>,
    /// EAGLE branching: 1 drafts a single chain of --speculative-num-steps
    /// tokens; above 1, a tree of --speculative-num-draft-tokens tokens
    /// (the root included) --speculative-num-steps deep.
    #[arg(long)]
    speculative_eagle_topk: Option<usize>,
    /// llguidance, outlines or none.
    #[arg(long, default_value = "llguidance")]
    grammar_backend: String,
    #[arg(long)]
    context_length: Option<usize>,
    /// The model's tool-call markup: deepseekv3, deepseekv31, glm, hermes,
    /// kimi_k2, llama3, mistral, pythonic, qwen (qwen25), qwen3_coder, and
    /// ergo (parsed from token ids; the default for an Ergo model).
    #[arg(long, value_parser = clap::builder::PossibleValuesParser::new(tool_call_parser_names()))]
    tool_call_parser: Option<String>,
    /// Splits chat output into reasoning_content and the answer: deepseek-r1,
    /// qwen3, glm45, kimi_k2, mistral, gemma4 and the other names SGLang
    /// uses for marker-based formats.
    #[arg(long, value_parser = clap::builder::PossibleValuesParser::new(sglang_reasoning::REASONING_PARSER_NAMES))]
    reasoning_parser: Option<String>,
    /// How /v1/embeddings and /encode pool hidden states: last (decoder
    /// embedding models such as e5-mistral), mean, or cls.
    #[arg(long, default_value = "last", value_parser = ["last", "mean", "cls"])]
    embedding_pooling: String,
    /// Serve Prometheus metrics at /metrics.
    #[arg(long)]
    enable_metrics: bool,
    #[arg(long, default_value_t = 0)]
    random_seed: u64,
    /// Batch-invariant execution: results do not depend on batching or
    /// chunking. Slower (every matmul runs one row at a time).
    #[arg(long)]
    enable_deterministic_inference: bool,
    /// Accept text-watermarking requests (Aaronson-Gumbel).
    #[arg(long)]
    enable_watermark: bool,
    /// gumbel (synthid is not ported).
    #[arg(long, default_value = "gumbel",
          value_parser = clap::builder::PossibleValuesParser::new(["gumbel", "synthid"]))]
    watermark_algorithm: String,
    /// Watermark settings: a JSON file path, or inline JSON starting with `{`.
    #[arg(long)]
    watermark_config: Option<String>,
    /// Serve LoRA adapters (on when `--lora-paths` is given).
    #[arg(long)]
    enable_lora: bool,
    /// Adapters to load: `PATH`, `NAME=PATH`, or JSON
    /// `{"lora_name": ..., "lora_path": ..., "pinned": ...}`.
    #[arg(long, num_args = 1..)]
    lora_paths: Vec<String>,
    /// Distinct adapters (the base model counts as one) in a running batch.
    #[arg(long, default_value_t = 8)]
    max_loras_per_batch: usize,
    /// Most adapters loaded at once.
    #[arg(long)]
    max_loaded_loras: Option<usize>,
    /// Largest adapter rank accepted.
    #[arg(long)]
    max_lora_rank: Option<usize>,
    /// Projections adapters may target (`all`, `q_proj`, ... `gate_up_proj`).
    #[arg(long, num_args = 1..)]
    lora_target_modules: Vec<String>,
    /// Keep `/v1/responses` results for `previous_response_id`, retrieval,
    /// `background` runs and cancel.
    #[arg(long)]
    enable_response_store: bool,
    /// Tag each session's finished KV (requests with a `session_id`, or
    /// non-streaming session turns) so eviction takes unreferenced KV
    /// first.
    #[arg(long)]
    enable_session_radix_cache: bool,
    /// A host-memory KV tier below the radix cache: evicted prefixes are
    /// backed up to host memory and loaded back on a later hit.
    #[arg(long, alias = "enable-hicache")]
    enable_hierarchical_cache: bool,
    /// Host pool size as a multiple of the device pool (SGLang's
    /// default in cache mode).
    #[arg(long)]
    hicache_ratio: Option<f64>,
    /// Host pool size in GB; overrides --hicache-ratio.
    #[arg(long, default_value_t = 0)]
    hicache_size: u64,
    /// Only write_back is ported: KV goes to the host when it is evicted.
    /// (SGLang defaults to write_through.)
    #[arg(long, default_value = "write_back")]
    hicache_write_policy: String,
    /// A storage tier below the host (SGLang's L3). Only `file` is
    /// ported: one file per KV page, named by the page's hash chain.
    #[arg(long)]
    hicache_storage_backend: Option<String>,
    /// SGLang's prefetch policies. Prefetch here always completes before
    /// the request runs (wait_complete), whichever is given.
    #[arg(long, default_value = "timeout")]
    hicache_storage_prefetch_policy: String,
    /// JSON (or `@file`) with backend settings; the file backend reads
    /// `file_storage_path`.
    #[arg(long)]
    hicache_storage_backend_extra_config: Option<String>,
    /// Let `/open_session` open streaming sessions.
    #[arg(long)]
    enable_streaming_session: bool,
    /// cpu, metal (needs a build with `--features metal`), or cuda (needs
    /// `--features cuda`; untested).
    #[arg(long, default_value = "cpu")]
    device: String,
    /// auto (Metal's fused SDPA kernels on a Metal device, plain attention
    /// elsewhere), metal (the fused kernels; needs --device metal) or
    /// torch_native (plain matmul-softmax attention). SGLang's CUDA
    /// backends (flashinfer, fa3, triton, ...) are not available.
    #[arg(long, default_value = "auto")]
    attention_backend: String,
    /// model: chat requests that leave temperature, top_p, top_k, min_p or
    /// repetition_penalty unset take them from the model's
    /// generation_config.json (SGLang's default); openai: OpenAI's
    /// constants.
    #[arg(long, default_value = "model")]
    sampling_defaults: String,
    /// KV cache storage: auto (f32), bf16 / bfloat16, fp8_e4m3, fp8_e5m2.
    /// Values are rounded when stored; attention runs in f32.
    #[arg(long, default_value = "auto")]
    kv_cache_dtype: String,
    /// Data-parallel replicas: each loads the whole model and runs its
    /// own engine thread with its own KV pool of --max-total-tokens.
    #[arg(long, alias = "data-parallel-size", default_value_t = 1)]
    dp_size: usize,
    /// How requests are spread over the replicas: auto (round_robin),
    /// round_robin, total_requests or total_tokens.
    #[arg(long, default_value = "auto")]
    load_balance_method: String,
    /// Restrict client-supplied http(s) image and video URLs to these
    /// hostnames (redirect targets too). An allowlisted host may resolve
    /// to a private address; local media files are then refused.
    #[arg(long, num_args = 1..)]
    allowed_media_domains: Vec<String>,
    /// Allow http(s) media URLs that resolve to private, loopback or
    /// link-local addresses (refused by default).
    #[arg(long)]
    allow_private_media_hosts: bool,
    /// Maximum MiB of one client-supplied media download or local media
    /// file; 0 for no cap.
    #[arg(long, default_value_t = 64)]
    media_url_max_file_size_mb: u64,
    /// Seconds for one media download, redirects and body included
    /// (default: REQUEST_TIMEOUT, else 3 for an image, 10 for a video).
    #[arg(long)]
    media_url_timeout: Option<f64>,
    /// Refuse client media that names local files (paths or file:// URLs).
    #[arg(long)]
    no_allow_local_media_files: bool,
}

fn device(name: &str) -> Result<Device, String> {
    match name {
        "cpu" => Ok(Device::Cpu),
        "cuda" => Device::new_cuda(0).map_err(|e| format!("cuda: {e}")),
        "metal" | "mps" => Device::new_metal(0).map_err(|e| format!("metal: {e}")),
        other => Err(format!("unknown device {other}")),
    }
}

fn load_chat_template(
    arg: &Option<String>,
    dir: Option<&Path>,
) -> Result<Option<ChatTemplate>, String> {
    match arg.as_deref() {
        Some("plain") => ChatTemplate::new(PLAIN_CHAT_TEMPLATE, None, None)
            .map(Some)
            .map_err(|e| e.to_string()),
        Some(path) => {
            let src = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
            ChatTemplate::new(&src, None, None)
                .map(Some)
                .map_err(|e| e.to_string())
        }
        None => {
            let Some(dir) = dir else { return Ok(None) };
            let p = dir.join("tokenizer_config.json");
            let found = match std::fs::read_to_string(&p) {
                Ok(json) => ChatTemplate::from_tokenizer_config(&json),
                Err(e) => Err(sglang_tokenizer::ChatTemplateError(e.to_string())),
            };
            // Vision-language checkpoints may keep the template beside the
            // processor (`chat_template.jinja`, `chat_template.json`).
            let found = found.or_else(|e| {
                if let Ok(src) = std::fs::read_to_string(dir.join("chat_template.jinja")) {
                    return ChatTemplate::new(&src, None, None);
                }
                match std::fs::read_to_string(dir.join("chat_template.json")) {
                    Ok(json) => ChatTemplate::from_tokenizer_config(&json),
                    Err(_) => Err(e),
                }
            });
            match found {
                Ok(t) => Ok(Some(t)),
                Err(e) => {
                    eprintln!("no chat template ({e}); /v1/chat/completions will return 400");
                    Ok(None)
                }
            }
        }
    }
}

/// One `--lora-paths` entry: (name, path, pinned).
fn parse_lora_path(v: &str) -> Result<(String, String, bool), String> {
    let v = v.trim();
    if v.starts_with('{') {
        let j: serde_json::Value =
            serde_json::from_str(v).map_err(|e| format!("--lora-paths {v}: {e}"))?;
        let name = j["lora_name"]
            .as_str()
            .ok_or("--lora-paths JSON needs lora_name")?;
        let path = j["lora_path"]
            .as_str()
            .ok_or("--lora-paths JSON needs lora_path")?;
        return Ok((
            name.into(),
            path.into(),
            j["pinned"].as_bool().unwrap_or(false),
        ));
    }
    Ok(match v.split_once('=') {
        Some((n, p)) => (n.into(), p.into(), false),
        None => (v.into(), v.into(), false),
    })
}

/// The file backend's directory, as SGLang's `HiCacheFile` picks it: the
/// `SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR` environment variable, else
/// `file_storage_path` in the extra config, else `/tmp/hicache`.
fn storage_dir(extra: Option<&str>) -> Result<PathBuf, String> {
    if let Ok(d) = std::env::var("SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR") {
        return Ok(d.into());
    }
    if let Some(src) = extra {
        let text = match src.strip_prefix('@') {
            Some(f) => std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?,
            None => src.to_string(),
        };
        let v: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| format!("--hicache-storage-backend-extra-config: {e}"))?;
        if let Some(p) = v.get("file_storage_path").and_then(|p| p.as_str()) {
            return Ok(p.into());
        }
    }
    Ok("/tmp/hicache".into())
}

/// `--tool-call-parser` names: the text parsers, and `ergo`, which the Ergo
/// chat path parses by token id.
fn tool_call_parser_names() -> Vec<&'static str> {
    let mut v = sglang_function_call::PARSER_NAMES.to_vec();
    v.push("ergo");
    v
}

fn main() -> Result<(), String> {
    let a = Args::parse();
    // Checked here so a bad --device fails before anything loads; each
    // replica opens its own below.
    let fused_attention = match a.attention_backend.as_str() {
        "auto" => true,
        "metal" | "sdpa" => {
            if !device(&a.device)?.is_metal() {
                return Err("--attention-backend metal needs --device metal".into());
            }
            true
        }
        "torch_native" | "native" => false,
        "flashinfer" | "fa3" | "fa4" | "triton" | "flashmla" | "cutlass_mla" | "trtllm_mha"
        | "trtllm_mla" | "aiter" | "wave" | "intel_amx" | "ascend" => {
            return Err(format!(
                "--attention-backend {} is a CUDA (or vendor) kernel library, not available here; use auto, metal or torch_native",
                a.attention_backend
            ))
        }
        other => return Err(format!("unknown --attention-backend {other}")),
    };
    device(&a.device)?;
    let device_name = a.device.clone();
    let dummy = a.load_format == "dummy";

    let mut ergo = false;
    let (tokenizer, model_cfg, model_name, template): (
        Arc<Tokenizer>,
        Option<ModelConfig>,
        String,
        _,
    ) = match (&a.model_path, dummy) {
        (Some(dir), _) => {
            let tok = Tokenizer::from_dir(dir).map_err(|e| e.to_string())?;
            let cfg_json =
                std::fs::read_to_string(dir.join("config.json")).map_err(|e| e.to_string())?;
            let cfg = ModelConfig::from_json(&cfg_json)?;
            // SGLang picks Ergo's chat encoding by the architecture.
            ergo = cfg.is_ergo();
            if ergo {
                sglang_server::check_ergo_parsers(
                    a.reasoning_parser.as_deref(),
                    a.tool_call_parser.as_deref(),
                )?;
            }
            let name = dir
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "model".into());
            // Ergo's chat prompts come from its own encoder, not a template.
            let t = if ergo {
                None
            } else {
                load_chat_template(&a.chat_template, Some(dir))?
            };
            (Arc::new(tok), Some(cfg), name, t)
        }
        (None, true) => {
            let tok = sglang_tokenizer::testing::test_tokenizer();
            let t = load_chat_template(
                &Some(a.chat_template.clone().unwrap_or("plain".into())),
                None,
            )?;
            (Arc::new(tok), None, "dummy".into(), t)
        }
        (None, false) => return Err("--model-path is required (or use --load-format dummy)".into()),
    };

    let mut sc = sglang_scheduler::SchedulerConfig::new(a.max_total_tokens, a.max_prefill_tokens);
    sc.policy = a.schedule_policy.parse().map_err(|e: String| e)?;
    sc.policy_options = sglang_scheduler::PolicyOptions {
        shortest_prefill_aging_factor: a.shortest_prefill_aging_factor,
        uniboost_gamma: a.uniboost_gamma,
        uniboost_alpha_s_per_token: std::env::var("SGLANG_UNIBOOST_ALPHA_US_PER_TOKEN")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .map_or(
                sglang_scheduler::PolicyOptions::default().uniboost_alpha_s_per_token,
                |us| us / 1e6,
            ),
        uniboost_rank_invariant: false,
    };
    sc.chunked_prefill_size =
        (a.chunked_prefill_size > 0).then_some(a.chunked_prefill_size as usize);
    sc.enable_mixed_chunk = a.enable_mixed_chunk;
    sc.max_running_requests = a.max_running_requests;
    sc.page_size = a.page_size;
    sc.eviction_policy = sglang_scheduler::EvictionPolicy::from_name(&a.radix_eviction_policy)
        .ok_or("unknown radix eviction policy")?;
    if a.enable_priority_scheduling {
        sc.priority = Some(PriorityConfig {
            low_values_first: a.schedule_low_priority_values_first,
            ..Default::default()
        });
    }
    sc.planner()?;
    let speculative = match a.speculative_algorithm.as_deref() {
        None => None,
        Some(s) if s.eq_ignore_ascii_case("ngram") => Some(NgramConfig {
            num_draft_tokens: a.speculative_num_draft_tokens,
            ..Default::default()
        }),
        Some(s) if s.eq_ignore_ascii_case("standalone") => {
            if a.speculative_draft_model_path.is_none() && !dummy {
                return Err(
                    "STANDALONE speculative decoding needs --speculative-draft-model-path".into(),
                );
            }
            Some(NgramConfig {
                num_draft_tokens: a.speculative_num_draft_tokens,
                ..Default::default()
            })
        }
        Some(s) if s.eq_ignore_ascii_case("eagle") || s.eq_ignore_ascii_case("eagle3") => {
            if a.speculative_draft_model_path.is_none() && !dummy {
                return Err(
                    "EAGLE speculative decoding needs --speculative-draft-model-path".into(),
                );
            }
            let topk = a.speculative_eagle_topk.unwrap_or(1).max(1);
            let steps = a
                .speculative_num_steps
                .unwrap_or(a.speculative_num_draft_tokens.saturating_sub(1))
                .max(1);
            if topk == 1 {
                Some(NgramConfig {
                    num_draft_tokens: steps,
                    ..Default::default()
                })
            } else {
                // A tree: --speculative-num-draft-tokens counts the root.
                if a.speculative_num_draft_tokens < 2 {
                    return Err("--speculative-num-draft-tokens must be at least 2".into());
                }
                Some(NgramConfig {
                    num_draft_tokens: a.speculative_num_draft_tokens - 1,
                    eagle_topk: topk,
                    eagle_steps: steps,
                    ..Default::default()
                })
            }
        }
        Some(s) => {
            return Err(format!(
                "speculative algorithm {s} is not ported (NGRAM, STANDALONE and EAGLE are)"
            ))
        }
    };
    let eagle3 = a
        .speculative_algorithm
        .as_deref()
        .is_some_and(|s| s.eq_ignore_ascii_case("eagle3"));
    let eagle = eagle3
        || a.speculative_algorithm
            .as_deref()
            .is_some_and(|s| s.eq_ignore_ascii_case("eagle"));
    let standalone = eagle
        || a.speculative_algorithm
            .as_deref()
            .is_some_and(|s| s.eq_ignore_ascii_case("standalone"));
    let draft_path = a.speculative_draft_model_path.clone();
    let grammar = match a.grammar_backend.as_str() {
        "none" => None,
        "outlines" | "xgrammar" => Some(GrammarConfig {
            backend: Backend::Outlines,
            ..Default::default()
        }),
        #[cfg(feature = "llguidance")]
        "llguidance" => Some(GrammarConfig {
            backend: Backend::Llguidance,
            ..Default::default()
        }),
        other => {
            return Err(format!(
                "grammar backend {other} is not available in this build"
            ))
        }
    };
    let mut ec = EngineConfig::new(a.max_total_tokens);
    ec.scheduler = sc;
    ec.overlap = !a.disable_overlap_schedule && speculative.is_none();
    ec.speculative = speculative;
    ec.grammar = grammar;
    ec.context_length = a.context_length;
    ec.random_seed = a.random_seed;
    ec.deterministic_inference = a.enable_deterministic_inference;
    let lora_paths = a
        .lora_paths
        .iter()
        .map(|p| parse_lora_path(p))
        .collect::<Result<Vec<_>, _>>()?;
    let enable_lora = a.enable_lora || !lora_paths.is_empty();
    ec.lora = sglang_engine::LoraConfig {
        enabled: enable_lora,
        max_loaded_loras: a.max_loaded_loras,
        max_lora_rank: a.max_lora_rank,
        target_modules: (!a.lora_target_modules.is_empty()).then(|| a.lora_target_modules.clone()),
    };
    ec.lora.validate()?;
    if let Some(m) = a.max_loaded_loras {
        if m < a.max_loras_per_batch {
            return Err(format!(
                "--max-loaded-loras ({m}) must be at least --max-loras-per-batch ({})",
                a.max_loras_per_batch
            ));
        }
    }
    if enable_lora {
        ec.scheduler.max_loras_per_batch = Some(a.max_loras_per_batch);
    }
    ec.scheduler.enable_session_radix_cache = a.enable_session_radix_cache;
    ec.kv_cache_dtype = sglang_engine::KvDtype::parse(&a.kv_cache_dtype)?;
    if a.enable_hierarchical_cache {
        if a.hicache_write_policy != "write_back" {
            return Err(format!(
                "--hicache-write-policy {} is not ported (write_back is)",
                a.hicache_write_policy
            ));
        }
        let host_capacity = if a.hicache_size > 0 {
            let mcfg = model_cfg
                .clone()
                .unwrap_or_else(|| ModelConfig::tiny(tokenizer.vocab_size()));
            // K and V rows for every layer, in the KV cache's dtype.
            let per_token = mcfg.num_hidden_layers
                * (mcfg.kv_width() + mcfg.v_width())
                * ec.kv_cache_dtype.bytes();
            (a.hicache_size as usize * 1_000_000_000) / per_token.max(1)
        } else {
            let ratio = a.hicache_ratio.unwrap_or(2.0);
            if ratio <= 0.0 {
                return Err("--hicache-ratio must be positive".into());
            }
            (a.max_total_tokens as f64 * ratio) as usize
        };
        let storage = match a.hicache_storage_backend.as_deref() {
            None => None,
            Some("file") => {
                if !["best_effort", "wait_complete", "timeout"]
                    .contains(&a.hicache_storage_prefetch_policy.as_str())
                {
                    return Err(format!(
                        "unknown --hicache-storage-prefetch-policy {}",
                        a.hicache_storage_prefetch_policy
                    ));
                }
                let dir = storage_dir(a.hicache_storage_backend_extra_config.as_deref())?;
                let model = if dummy {
                    format!("dummy-seed{}", a.random_seed)
                } else {
                    model_name.replace('/', "-")
                };
                Some(sglang_engine::StorageConfig {
                    dir,
                    suffix: format!("_{model}_0_1_{}", a.kv_cache_dtype),
                })
            }
            Some(b) => {
                return Err(format!(
                    "--hicache-storage-backend {b} needs an external service, which is not \
                     ported (file is)"
                ))
            }
        };
        ec.scheduler.hicache = Some(sglang_engine::HiCacheConfig {
            host_capacity,
            storage,
        });
    } else if a.hicache_ratio.is_some() || a.hicache_size > 0 {
        return Err("--hicache-ratio and --hicache-size need --enable-hierarchical-cache".into());
    } else if a.hicache_storage_backend.is_some() {
        return Err("--hicache-storage-backend needs --enable-hierarchical-cache".into());
    }
    if a.watermark_config.is_some() && !a.enable_watermark {
        return Err("--watermark-config requires --enable-watermark".into());
    }
    let watermark = if a.enable_watermark {
        if a.watermark_algorithm != "gumbel" {
            return Err("--watermark-algorithm synthid is not supported by sglang-rs".into());
        }
        Some(match &a.watermark_config {
            Some(src) => sglang_sampling::WatermarkServerConfig::load(src)?,
            None => sglang_sampling::WatermarkServerConfig::default(),
        })
    } else {
        None
    };

    let mut args_json = json!({
        "model_path": a.model_path.as_ref().map(|p| p.display().to_string()).unwrap_or("dummy".into()),
        "load_format": a.load_format,
        "max_total_tokens": a.max_total_tokens,
        "chunked_prefill_size": a.chunked_prefill_size,
        "enable_mixed_chunk": a.enable_mixed_chunk,
        "schedule_policy": a.schedule_policy,
        "disable_overlap_schedule": !ec.overlap,
        "speculative_algorithm": a.speculative_algorithm,
        "speculative_draft_model_path": a.speculative_draft_model_path.as_ref().map(|p| p.display().to_string()),
        "speculative_num_draft_tokens": a.speculative_num_draft_tokens,
        "speculative_num_steps": a.speculative_num_steps,
        "speculative_eagle_topk": a.speculative_eagle_topk.unwrap_or(1),
        "attention_backend": a.attention_backend,
        "sampling_defaults": a.sampling_defaults,
        "grammar_backend": a.grammar_backend,
        "tool_call_parser": a.tool_call_parser,
        "reasoning_parser": a.reasoning_parser,
        "enable_custom_logit_processor": a.enable_custom_logit_processor,
        "enable_deterministic_inference": a.enable_deterministic_inference,
        "enable_watermark": a.enable_watermark,
        "watermark_algorithm": a.watermark_algorithm,
        // Redacted, as SGLang does: the config holds keys.
        "watermark_config": a.watermark_config.as_ref().map(|_| "<redacted>"),
        "embedding_pooling": a.embedding_pooling,
        "enable_metrics": a.enable_metrics,
        "page_size": a.page_size,
        "radix_eviction_policy": a.radix_eviction_policy,
        "shortest_prefill_aging_factor": a.shortest_prefill_aging_factor,
        "uniboost_gamma": a.uniboost_gamma,
        "enable_lora": enable_lora,
        "lora_paths": a.lora_paths,
        "max_loras_per_batch": a.max_loras_per_batch,
        "max_loaded_loras": a.max_loaded_loras,
        "max_lora_rank": a.max_lora_rank,
        "lora_target_modules": a.lora_target_modules,
        "enable_response_store": a.enable_response_store,
        "enable_session_radix_cache": a.enable_session_radix_cache,
        "enable_streaming_session": a.enable_streaming_session,
        "enable_hierarchical_cache": a.enable_hierarchical_cache,
        "hicache_ratio": a.hicache_ratio.unwrap_or(2.0),
        "hicache_size": a.hicache_size,
        "hicache_write_policy": a.hicache_write_policy,
        "device": a.device,
    });
    if ergo {
        args_json["tool_call_parser"] = json!("ergo");
        args_json["reasoning_parser"] = json!("ergo");
    }
    args_json["dp_size"] = json!(a.dp_size);
    args_json["hicache_storage_backend"] = json!(a.hicache_storage_backend);
    args_json["hicache_storage_prefetch_policy"] = json!(a.hicache_storage_prefetch_policy);
    args_json["kv_cache_dtype"] = json!(a.kv_cache_dtype);
    args_json["load_balance_method"] = json!(a.load_balance_method);
    args_json["allowed_media_domains"] = json!(a.allowed_media_domains);
    args_json["allow_private_media_hosts"] = json!(a.allow_private_media_hosts);
    args_json["media_url_max_file_size_mb"] = json!(a.media_url_max_file_size_mb);
    args_json["media_url_timeout"] = json!(a.media_url_timeout);
    args_json["allow_local_media_files"] = json!(!a.no_allow_local_media_files);

    let name = a.served_model_name.clone().unwrap_or(model_name);
    let metrics = a
        .enable_metrics
        .then(|| Arc::new(sglang_server::metrics::Metrics::new(&name)));
    let path = a.model_path.clone();
    let tok2 = tokenizer.clone();
    let classifier = model_cfg
        .as_ref()
        .filter(|c| c.head() != sglang_model::Head::Lm)
        .map(|c| sglang_server::Classifier {
            labels: c.label_names(),
            multi_label: c.problem_type.as_deref() == Some("multi_label_classification"),
        });
    let vocab = tokenizer.vocab_size();
    let (tx, rx) = std::sync::mpsc::channel::<Result<usize, String>>();
    if a.dp_size == 0 {
        return Err("--dp-size must be at least 1".into());
    }
    let lb_method = LoadBalanceMethod::parse(&a.load_balance_method)?;
    // A vision-language model takes images, processed with the
    // checkpoint's `preprocessor_config.json` (defaults without one), and
    // videos, processed with `video_preprocessor_config.json` or, as
    // `transformers` falls back to it, `preprocessor_config.json`.
    let vision = match (&model_cfg, &a.model_path) {
        (Some(c), Some(dir)) if c.vision_config.is_some() => {
            let image_token_id = c
                .image_token_id
                .ok_or("a vision-language config needs image_token_id")?;
            let read = |name: &str| -> Result<Option<serde_json::Value>, String> {
                match std::fs::read(dir.join(name)) {
                    Ok(b) => serde_json::from_slice(&b)
                        .map(Some)
                        .map_err(|e| format!("{name}: {e}")),
                    Err(_) => Ok(None),
                }
            };
            let image_cfg = read("preprocessor_config.json")?;
            let processor = image_cfg
                .as_ref()
                .map(sglang_multimodal::Qwen2VlImageProcessor::from_config)
                .unwrap_or_default();
            let video_processor = read("video_preprocessor_config.json")?
                .or(image_cfg)
                .as_ref()
                .map(sglang_multimodal::Qwen2VlVideoProcessor::from_config)
                .unwrap_or_default();
            if a.media_url_timeout
                .is_some_and(|t| !(t > 0.0 && t.is_finite()))
            {
                return Err("--media-url-timeout must be positive".into());
            }
            let media = sglang_multimodal::MediaPolicy {
                allow_private_hosts: a.allow_private_media_hosts,
                max_file_size: a.media_url_max_file_size_mb * 1024 * 1024,
                timeout: a.media_url_timeout.map(std::time::Duration::from_secs_f64),
                allow_local_files: !a.no_allow_local_media_files,
                ..Default::default()
            }
            .with_allowed_domains(&a.allowed_media_domains)?;
            Some(sglang_server::VisionSetup {
                processor,
                image_token_id,
                video_processor,
                video_token_id: c.video_token_id,
                media,
            })
        }
        _ => None,
    };
    let engine = EngineHandle::spawn_replicas(
        a.dp_size,
        lb_method,
        move |_rank| {
            // One device per replica thread: a Metal device is not safe to
            // drive from several threads at once.
            let dev = match device(&device_name) {
                Ok(d) => d,
                Err(e) => {
                    let _ = tx.send(Err(e.clone()));
                    panic!("device: {e}");
                }
            };
            let model = match (&path, dummy, model_cfg.clone()) {
                (Some(_), true, Some(cfg)) => Llama::random(&cfg, 0, &dev),
                (Some(dir), false, _) => Llama::from_dir(dir, &dev),
                _ => Llama::random(&ModelConfig::tiny(vocab), 0, &dev),
            };
            let mut model = match model {
                Ok(m) => m,
                Err(e) => {
                    let _ = tx.send(Err(e.to_string()));
                    panic!("model load failed: {e}");
                }
            };
            model.set_fused_attention(fused_attention);
            let draft = if standalone {
                let d = match (&draft_path, dummy, eagle) {
                    (Some(dir), false, false) => Llama::from_dir(dir, &dev),
                    (Some(dir), false, true) => Llama::eagle_from_dir(dir, &model).and_then(|d| {
                        if d.is_eagle3() != eagle3 {
                            Err(sglang_model::candle_error(format!(
                                "--speculative-algorithm {} does not match the head at {} (an EAGLE{} head)",
                                if eagle3 { "EAGLE3" } else { "EAGLE" },
                                dir.display(),
                                if d.is_eagle3() { "3" } else { "" }
                            )))
                        } else {
                            Ok(d)
                        }
                    }),
                    (_, _, false) => Llama::random(model.config(), 1, &dev),
                    (_, _, true) => {
                        let mut c = model.config().clone();
                        let arch = c.architectures.first().cloned().unwrap_or_default();
                        c.architectures = vec![format!("{arch}Eagle{}", if eagle3 { "3" } else { "" })];
                        if eagle3 {
                            // Layers the dummy target has: the first, the
                            // middle and the one before the last.
                            let l = c.num_hidden_layers.saturating_sub(2);
                            c.eagle3.eagle_config = Some(serde_json::json!({
                                "eagle_aux_hidden_state_layer_ids": [0, l / 2, l]
                            }));
                        }
                        c.num_hidden_layers = 1;
                        Llama::random_eagle(&c, 1, &model)
                    }
                };
                match d {
                    Ok(mut d) => {
                        d.set_fused_attention(fused_attention);
                        Some(d)
                    }
                    Err(e) => {
                        let _ = tx.send(Err(format!("draft model: {e}")));
                        panic!("draft model load failed: {e}");
                    }
                }
            } else {
                None
            };
            match Engine::with_draft_model(model, draft, tok2.clone(), ec.clone()) {
                Ok(mut e) => {
                    for (name, path, pinned) in &lora_paths {
                        if let Err(err) = e.load_lora(name, path, *pinned) {
                            let _ = tx.send(Err(err.to_string()));
                            panic!("LoRA load failed: {err}");
                        }
                    }
                    let _ = tx.send(Ok(e.context_length()));
                    e
                }
                Err(e) => {
                    let _ = tx.send(Err(format!("{e:?}")));
                    panic!("engine setup failed: {e:?}");
                }
            }
        },
        metrics.clone(),
    )
    .map_err(|e| e.to_string())?;
    let mut context_length = 0;
    for _ in 0..a.dp_size {
        context_length = rx
            .recv()
            .map_err(|_| "the engine thread stopped".to_string())??;
    }

    let sampling_defaults = match (a.sampling_defaults.as_str(), &a.model_path) {
        ("openai", _) | ("model", None) => SamplingDefaults::default(),
        ("model", Some(dir)) => match std::fs::read_to_string(dir.join("generation_config.json")) {
            Ok(json) => SamplingDefaults::from_generation_config(&json)?,
            Err(_) => SamplingDefaults::default(),
        },
        (other, _) => {
            return Err(format!(
                "unknown --sampling-defaults {other} (model or openai)"
            ))
        }
    };
    if !sampling_defaults.is_empty() {
        eprintln!("Using default chat sampling params from model generation config: {sampling_defaults:?}");
    }
    let mut state = ServerState::new(
        engine,
        tokenizer,
        template,
        name.clone(),
        a.model_path
            .map(|p| p.display().to_string())
            .unwrap_or("dummy".into()),
        context_length,
        args_json,
    )
    .with_tool_call_parser(a.tool_call_parser.clone())
    .with_reasoning_parser(a.reasoning_parser.clone())
    .with_ergo(ergo)?
    .with_custom_logit_processor(a.enable_custom_logit_processor)
    .with_watermark(watermark)
    .with_metrics(metrics)
    .with_sampling_defaults(sampling_defaults)
    .with_response_store(a.enable_response_store)
    .with_streaming_session(a.enable_streaming_session)
    .with_vision(vision)
    .with_embedding_pooling(match a.embedding_pooling.as_str() {
        "mean" => sglang_engine::Pooling::Mean,
        "cls" => sglang_engine::Pooling::Cls,
        _ => sglang_engine::Pooling::Last,
    });
    if let Some(c) = classifier {
        state = state.with_classifier(c);
    }
    let app = router(Arc::new(state));
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| e.to_string())?;
    rt.block_on(async move {
        let addr = format!("{}:{}", a.host, a.port);
        let listener = tokio::net::TcpListener::bind(&addr)
            .await
            .map_err(|e| format!("{addr}: {e}"))?;
        eprintln!("sglang-rs serving {name} on http://{addr}");
        axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = tokio::signal::ctrl_c().await;
            })
            .await
            .map_err(|e| e.to_string())
    })
}
