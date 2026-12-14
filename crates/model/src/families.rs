//! Each decoder family against an independent NumPy forward pass
//! (`tools/reference/hf_forward.py`, written from Hugging Face's modeling
//! code). The fixtures in `tests/data/` hold that script's logits for the
//! seeded random weights `Llama::random` builds; regenerate them with
//! `SGLANG_RS_REF_DIR=/tmp/ref cargo test -p sglang-model dump_reference -- --ignored`
//! and `tools/reference/regen.sh /tmp/ref`.

use super::*;
use serde_json::{json, Value};

const SEED: u64 = 21;
const TOKENS: [u32; 11] = [3, 17, 42, 9, 9, 60, 1, 33, 17, 42, 5];

/// (fixture name, config) for each family, small enough to check exactly.
fn cases() -> Vec<(&'static str, Value)> {
    let base = |arch: &str| {
        json!({
            "architectures": [arch], "vocab_size": 64, "hidden_size": 32,
            "intermediate_size": 48, "num_hidden_layers": 3, "num_attention_heads": 4,
            "num_key_value_heads": 2, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
            "max_position_embeddings": 64, "tie_word_embeddings": false
        })
    };
    let with = |mut v: Value, extra: Value| {
        for (k, x) in extra.as_object().unwrap() {
            v[k] = x.clone();
        }
        v
    };
    vec![
        (
            "llama3_rope",
            with(
                base("LlamaForCausalLM"),
                json!({"rope_scaling": {"rope_type": "llama3", "factor": 8.0,
                    "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                    "original_max_position_embeddings": 16}}),
            ),
        ),
        (
            "mistral_window",
            with(base("MistralForCausalLM"), json!({"sliding_window": 4})),
        ),
        (
            "qwen3",
            with(
                base("Qwen3ForCausalLM"),
                json!({"head_dim": 16, "rope_theta": 1000000.0, "tie_word_embeddings": true}),
            ),
        ),
        (
            "gemma",
            with(
                base("GemmaForCausalLM"),
                json!({"head_dim": 16, "hidden_act": "gelu_pytorch_tanh", "tie_word_embeddings": true}),
            ),
        ),
        (
            "gemma2",
            with(
                base("Gemma2ForCausalLM"),
                json!({"num_hidden_layers": 4, "head_dim": 16, "hidden_activation": "gelu_pytorch_tanh",
                    "query_pre_attn_scalar": 24, "attn_logit_softcapping": 5.0,
                    "final_logit_softcapping": 3.0, "sliding_window": 3, "tie_word_embeddings": true}),
            ),
        ),
        (
            "gemma3",
            with(
                base("Gemma3ForCausalLM"),
                json!({"num_hidden_layers": 4, "head_dim": 16, "hidden_activation": "gelu_pytorch_tanh",
                    "query_pre_attn_scalar": 16, "sliding_window": 3, "sliding_window_pattern": 2,
                    "rope_theta": 1000000.0, "rope_local_base_freq": 100.0,
                    "rope_scaling": {"rope_type": "linear", "factor": 2.0},
                    "tie_word_embeddings": true}),
            ),
        ),
        (
            "phi3",
            with(base("Phi3ForCausalLM"), json!({"sliding_window": 5})),
        ),
        (
            "mixtral",
            with(
                base("MixtralForCausalLM"),
                json!({"num_local_experts": 4, "num_experts_per_tok": 2}),
            ),
        ),
        (
            "qwen2_moe",
            with(
                base("Qwen2MoeForCausalLM"),
                json!({"num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 24,
                    "shared_expert_intermediate_size": 40, "norm_topk_prob": false,
                    "decoder_sparse_step": 1, "mlp_only_layers": [1],
                    "use_sliding_window": false, "sliding_window": 4}),
            ),
        ),
        (
            "qwen3_moe",
            with(
                base("Qwen3MoeForCausalLM"),
                json!({"num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 24,
                    "norm_topk_prob": true, "head_dim": 16}),
            ),
        ),
    ]
}

fn build(cfg: &Value) -> (Llama, ModelConfig) {
    let cfg: ModelConfig = serde_json::from_value(cfg.clone()).unwrap();
    (Llama::random(&cfg, SEED, &Device::Cpu).unwrap(), cfg)
}

#[test]
#[ignore]
fn dump_reference_models() {
    let dir = std::path::PathBuf::from(std::env::var("SGLANG_RS_REF_DIR").unwrap());
    for (name, cfg_json) in cases() {
        let cfg: ModelConfig = serde_json::from_value(cfg_json.clone()).unwrap();
        let w = Llama::random_weights(&cfg, SEED, &Device::Cpu).unwrap();
        let d = dir.join(name);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("config.json"), cfg_json.to_string()).unwrap();
        candle_core::safetensors::save(&w, d.join("model.safetensors")).unwrap();
        std::fs::write(d.join("tokens.json"), json!(TOKENS).to_string()).unwrap();
    }
}

#[test]
fn families_match_the_reference_forward() {
    let data = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    for (name, cfg_json) in cases() {
        let (m, cfg) = build(&cfg_json);
        let fixture: Value =
            serde_json::from_slice(&std::fs::read(data.join(format!("{name}.json"))).unwrap())
                .unwrap();
        let want: Vec<f32> = fixture["logits"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|r| {
                r.as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_f64().unwrap() as f32)
            })
            .collect();
        let n = TOKENS.len();
        let slots: Vec<usize> = (10..10 + n).collect();
        let mut kv = m.new_kv_pool(64);
        let got = m
            .forward(
                &[RowInput {
                    tokens: &TOKENS,
                    start: 0,
                    kv_indices: &slots,
                    logits: Logits::All,
                }],
                &mut kv,
            )
            .unwrap()
            .remove(0);
        let diff = max_diff(&got, &want);
        assert!(diff < 2e-3, "{name}: full prefill differs by {diff}");

        // Chunked prefill then decode steps give the same logits.
        let mut kv = m.new_kv_pool(64);
        let mut chunked = Vec::new();
        for (s, e) in [(0, 4), (4, 7), (7, 8), (8, 9), (9, 10), (10, 11)] {
            chunked.extend(
                m.forward(
                    &[RowInput {
                        tokens: &TOKENS[s..e],
                        start: s,
                        kv_indices: &slots[..e],
                        logits: Logits::All,
                    }],
                    &mut kv,
                )
                .unwrap()
                .remove(0),
            );
        }
        let diff = max_diff(&chunked, &want);
        assert!(diff < 2e-3, "{name}: chunked differs by {diff}");
        assert_eq!(cfg.vocab_size * n, want.len());
    }
}

#[test]
fn unsupported_rope_scaling_is_an_error() {
    let mut cfg = ModelConfig::tiny(32);
    cfg.rope_scaling = Some(json!({"rope_type": "yarn", "factor": 4.0}));
    let err = Llama::random(&cfg, 1, &Device::Cpu)
        .err()
        .unwrap()
        .to_string();
    assert!(err.contains("yarn"), "{err}");
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}
