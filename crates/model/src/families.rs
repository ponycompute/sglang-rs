//! Each decoder family against an independent NumPy forward pass
//! (`tools/reference/hf_forward.py`, written from Hugging Face's modeling
//! code). The fixtures in `tests/data/` hold that script's logits for the
//! seeded random weights `Llama::random` builds; regenerate them with
//! `SGLANG_RS_REF_DIR=/tmp/ref cargo test -p sglang-model dump_reference -- --ignored`
//! and `tools/reference/regen.sh /tmp/ref`. The fixtures in
//! `tests/data/torch/` come from `transformers` on PyTorch
//! (`tools/reference/torch_forward.py`).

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
        // Rotary scalings. The pretraining lengths are small so the 11
        // prompt and 8 generated tokens reach the scaled frequencies.
        (
            "qwen2_yarn",
            with(
                base("Qwen2ForCausalLM"),
                json!({"head_dim": 16, "rope_theta": 100.0,
                    "rope_scaling": {"rope_type": "yarn", "factor": 4.0,
                        "original_max_position_embeddings": 16, "beta_fast": 8.0,
                        "beta_slow": 0.5, "mscale": 1.0, "mscale_all_dim": 0.5,
                        "truncate": false}}),
            ),
        ),
        (
            "llama_dynamic",
            with(
                base("LlamaForCausalLM"),
                json!({"max_position_embeddings": 8,
                    "rope_scaling": {"rope_type": "dynamic", "factor": 4.0}}),
            ),
        ),
        (
            "phi3_longrope",
            with(
                base("Phi3ForCausalLM"),
                json!({"original_max_position_embeddings": 8,
                    "rope_scaling": {"rope_type": "longrope",
                        "short_factor": [1.0, 1.3, 1.7, 2.1],
                        "long_factor": [1.5, 3.0, 6.0, 9.0]}}),
            ),
        ),
        // Dense families beyond Llama.
        ("olmo2", base("Olmo2ForCausalLM")),
        (
            "granite",
            with(
                base("GraniteForCausalLM"),
                json!({"embedding_multiplier": 4.0, "residual_multiplier": 0.5,
                    "attention_multiplier": 0.2, "logits_scaling": 2.5,
                    "attention_bias": true, "mlp_bias": true,
                    "rope_scaling": {"rope_type": "default"}}),
            ),
        ),
        (
            "cohere",
            with(
                base("CohereForCausalLM"),
                json!({"layer_norm_eps": 1e-5, "logit_scale": 0.5, "use_qk_norm": true,
                    "tie_word_embeddings": true}),
            ),
        ),
        (
            "starcoder2",
            with(
                base("Starcoder2ForCausalLM"),
                json!({"hidden_act": "gelu", "norm_epsilon": 1e-5, "use_bias": true,
                    "sliding_window": 5, "tie_word_embeddings": true}),
            ),
        ),
        (
            "phi",
            with(
                base("PhiForCausalLM"),
                json!({"hidden_act": "gelu_new", "layer_norm_eps": 1e-5,
                    "partial_rotary_factor": 0.5}),
            ),
        ),
        // DeepSeek: multi-head latent attention (V2 with a plain q_proj, V3
        // with a compressed query), a dense first layer, then routed and
        // shared experts. Value heads are narrower than key heads, and the
        // YaRN scalings carry `mscale_all_dim` into the softmax scale.
        (
            "deepseek_v2",
            with(
                base("DeepseekV2ForCausalLM"),
                json!({"num_key_value_heads": 4, "q_lora_rank": null, "kv_lora_rank": 16,
                    "qk_nope_head_dim": 8, "qk_rope_head_dim": 4, "v_head_dim": 6,
                    "first_k_dense_replace": 1, "n_routed_experts": 8,
                    "num_experts_per_tok": 2, "moe_intermediate_size": 12,
                    "n_shared_experts": 2, "routed_scaling_factor": 1.5,
                    "topk_method": "group_limited_greedy", "n_group": 2, "topk_group": 1,
                    "norm_topk_prob": false,
                    "rope_scaling": {"type": "yarn", "factor": 4.0,
                        "original_max_position_embeddings": 16, "beta_fast": 8.0,
                        "beta_slow": 0.5, "mscale": 1.0, "mscale_all_dim": 0.8}}),
            ),
        ),
        (
            "deepseek_v3",
            with(
                base("DeepseekV3ForCausalLM"),
                json!({"num_hidden_layers": 4, "num_key_value_heads": 4,
                    "q_lora_rank": 24, "kv_lora_rank": 16,
                    "qk_nope_head_dim": 8, "qk_rope_head_dim": 4, "v_head_dim": 6,
                    "first_k_dense_replace": 1, "n_routed_experts": 8,
                    "num_experts_per_tok": 2, "moe_intermediate_size": 12,
                    "n_shared_experts": 1, "routed_scaling_factor": 2.5,
                    "n_group": 2, "topk_group": 1, "norm_topk_prob": true,
                    "rope_scaling": {"type": "yarn", "factor": 4.0,
                        "original_max_position_embeddings": 16, "beta_fast": 32.0,
                        "beta_slow": 1.0, "mscale": 1.0, "mscale_all_dim": 1.0}}),
            ),
        ),
        // gpt-oss: attention sinks, q/k/v/o biases, alternating sliding and
        // full layers, YaRN, a biased router and clamped SwiGLU experts (a
        // small limit so the clamp acts).
        (
            "gpt_oss",
            with(
                base("GptOssForCausalLM"),
                json!({"num_hidden_layers": 4, "head_dim": 16, "intermediate_size": 24,
                    "num_local_experts": 4, "num_experts_per_tok": 2,
                    "sliding_window": 3, "attention_bias": true, "rms_norm_eps": 1e-5,
                    "layer_types": ["sliding_attention", "full_attention",
                        "sliding_attention", "full_attention"],
                    "swiglu_limit": 1.5, "rope_theta": 100.0,
                    "rope_scaling": {"rope_type": "yarn", "factor": 4.0,
                        "original_max_position_embeddings": 16, "beta_fast": 8.0,
                        "beta_slow": 0.5, "truncate": false}}),
            ),
        ),
    ]
}

fn build(cfg: &Value) -> (Llama, ModelConfig) {
    let cfg: ModelConfig = serde_json::from_value(cfg.clone()).unwrap();
    (
        Llama::random(&cfg, SEED, &crate::test_device()).unwrap(),
        cfg,
    )
}

#[test]
#[ignore]
fn dump_reference_models() {
    let dir = std::path::PathBuf::from(std::env::var("SGLANG_RS_REF_DIR").unwrap());
    for (name, cfg_json) in cases() {
        let cfg: ModelConfig = serde_json::from_value(cfg_json.clone()).unwrap();
        let w = Llama::random_weights(&cfg, SEED, &crate::test_device()).unwrap();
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
                    tree: None,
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
                        tree: None,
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

/// Each family against Hugging Face `transformers` itself on PyTorch
/// (`tools/reference/torch_forward.py`, CPU, float32, eager attention): the
/// prompt's logits, then a greedy continuation decoded one token at a time
/// through the KV cache, with each chosen token's log-probability.
#[test]
fn families_match_transformers_on_pytorch() {
    let data = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/torch");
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
        let greedy: Vec<u32> = serde_json::from_value(fixture["greedy"].clone()).unwrap();
        let want_lp: Vec<f64> = serde_json::from_value(fixture["greedy_logprobs"].clone()).unwrap();

        let slots: Vec<usize> = (10..10 + TOKENS.len() + greedy.len()).collect();
        let mut kv = m.new_kv_pool(64);
        let logits = m
            .forward(
                &[RowInput {
                    tokens: &TOKENS,
                    start: 0,
                    kv_indices: &slots[..TOKENS.len()],
                    logits: Logits::All,
                    tree: None,
                }],
                &mut kv,
            )
            .unwrap()
            .remove(0);
        let diff = max_diff(&logits, &want);
        assert!(diff < 1e-4, "{name}: prompt logits differ by {diff}");

        let v = cfg.vocab_size;
        let mut last = logits[logits.len() - v..].to_vec();
        let mut seq = TOKENS.to_vec();
        for (step, (&want_tok, &want_lp)) in greedy.iter().zip(&want_lp).enumerate() {
            let tok = (0..v)
                .max_by(|&a, &b| last[a].total_cmp(&last[b]).then(b.cmp(&a)))
                .unwrap() as u32;
            assert_eq!(tok, want_tok, "{name}: greedy token {step}");
            let max = last.iter().map(|&x| x as f64).fold(f64::MIN, f64::max);
            let lse = max
                + last
                    .iter()
                    .map(|&x| (x as f64 - max).exp())
                    .sum::<f64>()
                    .ln();
            let lp = last[tok as usize] as f64 - lse;
            assert!(
                (lp - want_lp).abs() < 1e-4,
                "{name}: step {step} logprob {lp} vs {want_lp}"
            );
            seq.push(tok);
            let n = seq.len();
            last = m
                .forward(
                    &[RowInput {
                        tokens: &seq[n - 1..],
                        start: n - 1,
                        kv_indices: &slots[..n],
                        logits: Logits::All,
                        tree: None,
                    }],
                    &mut kv,
                )
                .unwrap()
                .remove(0);
        }
    }
}

/// In deterministic mode every family's logits for a row are bitwise the
/// same alone, beside another row, and prefilled in chunks.
#[test]
fn families_are_batch_and_chunk_invariant_when_deterministic() {
    for (name, cfg_json) in cases() {
        let (mut m, _) = build(&cfg_json);
        m.set_deterministic(true);
        let n = TOKENS.len();
        let slots: Vec<usize> = (0..n).collect();
        let other: Vec<u32> = TOKENS.iter().rev().copied().collect();
        let other_slots: Vec<usize> = (n..2 * n).collect();
        let row = |s: usize, e: usize| RowInput {
            tokens: &TOKENS[s..e],
            start: s,
            kv_indices: &slots[..e],
            logits: Logits::All,
            tree: None,
        };
        let mut kv = m.new_kv_pool(2 * n);
        let alone = m.forward(&[row(0, n)], &mut kv).unwrap().remove(0);
        let mut kv = m.new_kv_pool(2 * n);
        let batched = m
            .forward(
                &[
                    RowInput {
                        tokens: &other,
                        start: 0,
                        kv_indices: &other_slots,
                        logits: Logits::All,
                        tree: None,
                    },
                    row(0, n),
                ],
                &mut kv,
            )
            .unwrap()
            .remove(1);
        assert_eq!(alone, batched, "{name}: batched");
        let mut kv = m.new_kv_pool(2 * n);
        let mut chunked = Vec::new();
        for (s, e) in [(0, 5), (5, 6), (6, n)] {
            chunked.extend(m.forward(&[row(s, e)], &mut kv).unwrap().remove(0));
        }
        assert_eq!(alone, chunked, "{name}: chunked");
    }
}

#[test]
fn unsupported_rope_scaling_is_an_error() {
    let mut cfg = ModelConfig::tiny(32);
    cfg.rope_scaling = Some(json!({"rope_type": "mrope", "factor": 4.0}));
    let err = Llama::random(&cfg, 1, &crate::test_device())
        .err()
        .unwrap()
        .to_string();
    assert!(err.contains("mrope"), "{err}");
    // LongRoPE factors must cover the rotary dimensions.
    cfg.rope_scaling = Some(json!({"rope_type": "longrope",
        "short_factor": [1.0], "long_factor": [1.0]}));
    let err = Llama::random(&cfg, 1, &crate::test_device())
        .err()
        .unwrap()
        .to_string();
    assert!(err.contains("short_factor"), "{err}");
}

#[test]
fn unknown_architecture_is_an_error_naming_it() {
    let mut cfg = ModelConfig::tiny(32);
    cfg.architectures = vec!["GPTNeoXForCausalLM".into()];
    let err = Llama::random(&cfg, 1, &crate::test_device())
        .err()
        .unwrap()
        .to_string();
    assert!(err.contains("GPTNeoXForCausalLM"), "{err}");
    // No architecture at all is Llama, and wrappers keep their base.
    cfg.architectures.clear();
    assert_eq!(cfg.try_family(), Ok(Family::Llama));
    cfg.architectures = vec!["Starcoder2ForSequenceClassification".into()];
    assert_eq!(cfg.try_family(), Ok(Family::Starcoder2));
    for arch in SUPPORTED_ARCHITECTURES {
        cfg.architectures = vec![arch.to_string()];
        assert!(cfg.try_family().is_ok(), "{arch}");
    }
}

/// `dynamic` and `longrope` rotate each position with the frequencies of
/// a sequence ending there: a token's logits do not depend on how many
/// tokens follow it in the same pass.
#[test]
fn length_dependent_rope_is_per_position() {
    for name in ["llama_dynamic", "phi3_longrope"] {
        let (_, cfg_json) = cases().into_iter().find(|c| c.0 == name).unwrap();
        let (m, _) = build(&cfg_json);
        let run = |n: usize| {
            let slots: Vec<usize> = (0..n).collect();
            let mut kv = m.new_kv_pool(32);
            m.forward(
                &[RowInput {
                    tokens: &TOKENS[..n],
                    start: 0,
                    kv_indices: &slots,
                    logits: Logits::All,
                    tree: None,
                }],
                &mut kv,
            )
            .unwrap()
            .remove(0)
        };
        let short = run(6);
        let long = run(TOKENS.len());
        let diff = max_diff(&short, &long[..short.len()]);
        assert!(diff < 1e-5, "{name}: {diff}");
    }
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// The EAGLE head case: a Llama target and a two-layer `LlamaForCausalLMEagle`
/// head over it.
fn eagle_case() -> (Value, Value) {
    let target = json!({
        "architectures": ["LlamaForCausalLM"], "vocab_size": 64, "hidden_size": 32,
        "intermediate_size": 48, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
        "max_position_embeddings": 64, "tie_word_embeddings": false
    });
    let mut head = target.clone();
    head["architectures"] = json!(["LlamaForCausalLMEagle"]);
    (target, head)
}

/// A fixed hidden state per token, as the target would hand the head.
fn eagle_aux(n: usize, h: usize) -> Vec<f32> {
    (0..n * h)
        .map(|i| ((i as f32) * 0.37).sin() * 0.8)
        .collect()
}

fn eagle_models() -> (Llama, Llama, ModelConfig) {
    let (t, e) = eagle_case();
    let tc: ModelConfig = serde_json::from_value(t).unwrap();
    let ec: ModelConfig = serde_json::from_value(e).unwrap();
    let target = Llama::random(&tc, SEED, &crate::test_device()).unwrap();
    let head = Llama::random_eagle(&ec, SEED + 1, &target).unwrap();
    (target, head, ec)
}

#[test]
#[ignore]
fn dump_reference_eagle() {
    let dir = std::path::PathBuf::from(std::env::var("SGLANG_RS_REF_DIR").unwrap());
    let (t, e) = eagle_case();
    let tc: ModelConfig = serde_json::from_value(t).unwrap();
    let ec: ModelConfig = serde_json::from_value(e.clone()).unwrap();
    let tw = Llama::random_weights(&tc, SEED, &crate::test_device()).unwrap();
    let mut w = Llama::random_eagle_weights(&ec, SEED + 1, &crate::test_device()).unwrap();
    // The head runs on the target's embedding and LM head.
    w.remove("model.norm.weight");
    w.insert(
        "model.embed_tokens.weight".into(),
        tw["model.embed_tokens.weight"].clone(),
    );
    w.insert("lm_head.weight".into(), tw["lm_head.weight"].clone());
    let d = dir.join("eagle");
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(d.join("config.json"), e.to_string()).unwrap();
    candle_core::safetensors::save(&w, d.join("model.safetensors")).unwrap();
    std::fs::write(d.join("tokens.json"), json!(TOKENS).to_string()).unwrap();
    let h = ec.hidden_size;
    let aux = eagle_aux(TOKENS.len(), h);
    let rows: Vec<Vec<f32>> = aux.chunks(h).map(|c| c.to_vec()).collect();
    std::fs::write(d.join("aux.json"), json!(rows).to_string()).unwrap();
}

#[test]
fn eagle_head_matches_the_reference_forward() {
    let data = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    let fixture: Value =
        serde_json::from_slice(&std::fs::read(data.join("eagle.json")).unwrap()).unwrap();
    let flat = |k: &str| -> Vec<f32> {
        fixture[k]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|r| {
                r.as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_f64().unwrap() as f32)
            })
            .collect()
    };
    let (want_logits, want_hidden) = (flat("logits"), flat("hidden"));
    let (_target, head, cfg) = eagle_models();
    assert!(head.is_eagle());
    let h = cfg.hidden_size;
    let n = TOKENS.len();
    let aux = eagle_aux(n, h);
    let slots: Vec<usize> = (5..5 + n).collect();
    let mut kv = head.new_kv_pool(64);
    let (l, hid) = head
        .forward_eagle(
            &[RowInput {
                tokens: &TOKENS,
                start: 0,
                kv_indices: &slots,
                logits: Logits::All,
                tree: None,
            }],
            &aux,
            &mut kv,
        )
        .unwrap();
    let diff = max_diff(&l[0], &want_logits);
    assert!(diff < 2e-3, "eagle logits differ by {diff}");
    let diff = max_diff(&hid[0], &want_hidden);
    assert!(diff < 2e-3, "eagle hidden differs by {diff}");

    // Prefill then one-token steps, as drafting runs it.
    let mut kv = head.new_kv_pool(64);
    let mut l2 = Vec::new();
    let mut h2 = Vec::new();
    for (s, e) in [(0, 6), (6, 7), (7, 8), (8, 11)] {
        let (l, hid) = head
            .forward_eagle(
                &[RowInput {
                    tokens: &TOKENS[s..e],
                    start: s,
                    kv_indices: &slots[..e],
                    logits: Logits::All,
                    tree: None,
                }],
                &aux[s * h..e * h],
                &mut kv,
            )
            .unwrap();
        l2.extend(l.into_iter().flatten());
        h2.extend(hid.into_iter().flatten());
    }
    assert!(max_diff(&l2, &want_logits) < 2e-3);
    assert!(max_diff(&h2, &want_hidden) < 2e-3);
}

#[test]
fn target_hidden_states_are_the_embedding_outputs() {
    let (target, _, _) = eagle_models();
    let n = TOKENS.len();
    let slots: Vec<usize> = (0..n).collect();
    let row = |logits| RowInput {
        tokens: &TOKENS,
        start: 0,
        kv_indices: &slots,
        logits,
        tree: None,
    };
    let mut kv = target.new_kv_pool(64);
    let (l, hid) = target
        .forward_with_hidden(&[row(Logits::All)], &[], &mut kv)
        .unwrap();
    let mut kv = target.new_kv_pool(64);
    let want_h = target.forward(&[row(Logits::HiddenAll)], &mut kv).unwrap();
    let mut kv = target.new_kv_pool(64);
    let want_l = target.forward(&[row(Logits::All)], &mut kv).unwrap();
    assert_eq!(hid, want_h);
    assert_eq!(l, want_l);
    // A plain model refuses the EAGLE pass.
    assert!(target
        .forward_eagle(&[row(Logits::All)], &[0.0; 0], &mut kv)
        .is_err());
}

#[test]
fn eagle_head_loads_from_an_eagle_checkpoint_directory() {
    let (target, head, cfg) = eagle_models();
    let (_, e) = eagle_case();
    // EAGLE releases name tensors without the `model.` prefix.
    let w: std::collections::HashMap<String, Tensor> =
        Llama::random_eagle_weights(&cfg, SEED + 1, &crate::test_device())
            .unwrap()
            .into_iter()
            .filter(|(k, _)| !k.contains("embed_tokens") && !k.starts_with("lm_head"))
            .map(|(k, v)| (k.strip_prefix("model.").unwrap().to_string(), v))
            .collect();
    let dir = std::env::temp_dir().join(format!("sglang-rs-eagle-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), e.to_string()).unwrap();
    candle_core::safetensors::save(&w, dir.join("model.safetensors")).unwrap();
    let loaded = Llama::eagle_from_dir(&dir, &target).unwrap();
    let n = TOKENS.len();
    let aux = eagle_aux(n, cfg.hidden_size);
    let slots: Vec<usize> = (0..n).collect();
    let run = |m: &Llama| {
        let mut kv = m.new_kv_pool(64);
        m.forward_eagle(
            &[RowInput {
                tokens: &TOKENS,
                start: 0,
                kv_indices: &slots,
                logits: Logits::All,
                tree: None,
            }],
            &aux,
            &mut kv,
        )
        .unwrap()
    };
    assert_eq!(run(&loaded), run(&head));
    // A plain checkpoint is not an EAGLE head, and an EAGLE head does not
    // load as a model of its own.
    let mut plain = e.clone();
    plain["architectures"] = json!(["LlamaForCausalLM"]);
    std::fs::write(dir.join("config.json"), plain.to_string()).unwrap();
    assert!(Llama::eagle_from_dir(&dir, &target).is_err());
    std::fs::write(dir.join("config.json"), e.to_string()).unwrap();
    let err = Llama::from_dir(&dir, &crate::test_device())
        .err()
        .unwrap()
        .to_string();
    assert!(err.contains("unsupported"), "{err}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Logits of `TOKENS` run as a 6-token prefill and then one token at a
/// time, so later positions read the earlier ones back from the pool.
fn chunked_logits(m: &Llama, dtype: crate::KvDtype) -> (Vec<f32>, KvPool) {
    let slots: Vec<usize> = (0..TOKENS.len()).collect();
    let mut kv = m.new_kv_pool_as(TOKENS.len(), dtype);
    let mut out = Vec::new();
    let mut ends = vec![6];
    ends.extend(7..=TOKENS.len());
    let mut s = 0;
    for e in ends {
        out.extend(
            m.forward(
                &[RowInput {
                    tokens: &TOKENS[s..e],
                    start: s,
                    kv_indices: &slots[..e],
                    logits: Logits::All,
                    tree: None,
                }],
                &mut kv,
            )
            .unwrap()
            .remove(0),
        );
        s = e;
    }
    (out, kv)
}

#[test]
fn quantized_kv_cache_stores_rounded_rows_and_stays_close() {
    use crate::KvDtype;
    let cfg = ModelConfig::tiny(64);
    let m = Llama::random(&cfg, 3, &crate::test_device()).unwrap();
    let (exact, kv32) = chunked_logits(&m, KvDtype::F32);
    let slots: Vec<usize> = (0..TOKENS.len()).collect();
    for (dtype, tol) in [
        (KvDtype::Bf16, 0.02),
        (KvDtype::Fp8E5M2, 0.4),
        (KvDtype::Fp8E4M3, 0.2),
    ] {
        let (got, kv) = chunked_logits(&m, dtype);
        // Each stored row is the exact row rounded once to the dtype: the
        // first prefill writes the same K and V either way.
        let mut want = KvPool::with_dtype(1, TOKENS.len(), kv32.width(), dtype);
        let (k32, v32) = kv32.gather(0, &slots[..6]);
        let w = kv32.width();
        for i in 0..6 {
            want.write(0, i, &k32[i * w..(i + 1) * w], &v32[i * w..(i + 1) * w]);
        }
        assert_eq!(
            kv.gather(0, &slots[..6]),
            want.gather(0, &slots[..6]),
            "{dtype:?}"
        );
        let diff = max_diff(&got, &exact);
        assert!(
            diff > 0.0,
            "{dtype:?}: the pool should be read back rounded"
        );
        assert!(diff < tol, "{dtype:?}: logits differ by {diff}");
    }
}

/// The config of a case in [`cases`].
fn case(name: &str) -> Value {
    cases().into_iter().find(|c| c.0 == name).unwrap().1
}

#[test]
fn mla_caches_expanded_heads_with_narrower_values() {
    let (m, cfg) = build(&case("deepseek_v2"));
    // Every head's [nope | rope] key and its value.
    assert_eq!(cfg.head_dim(), 12);
    assert_eq!(cfg.rotary_dim(), 4);
    let kv = m.new_kv_pool(8);
    assert_eq!((kv.width(), kv.v_width()), (4 * 12, 4 * 6));
    // An unknown V2 routing method is refused by name.
    let mut c = case("deepseek_v2");
    c["topk_method"] = json!("noaux_tc");
    let cfg: ModelConfig = serde_json::from_value(c).unwrap();
    let err = Llama::random(&cfg, SEED, &crate::test_device())
        .err()
        .unwrap()
        .to_string();
    assert!(err.contains("noaux_tc"), "{err}");
    // LoRA adapters are not ported for MLA.
    let dir = std::env::temp_dir().join(format!("sglang-rs-mla-lora-{}", std::process::id()));
    let mut llama = ModelConfig::tiny(64);
    llama.hidden_size = cfg.hidden_size;
    crate::write_random_adapter(&dir, &llama, 2, 4.0, 1).unwrap();
    let err = crate::LoraAdapter::from_dir(&dir, &cfg, &crate::test_device())
        .err()
        .unwrap()
        .to_string();
    assert!(err.contains("not supported"), "{err}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn quantized_checkpoints_are_refused() {
    // FP8 block-quantized DeepSeek-V3 and MXFP4 gpt-oss name their method.
    for (name, method) in [("deepseek_v3", "fp8"), ("gpt_oss", "mxfp4")] {
        let mut c = case(name);
        c["quantization_config"] = json!({"quant_method": method});
        let cfg: ModelConfig = serde_json::from_value(c).unwrap();
        let err = Llama::random(&cfg, SEED, &crate::test_device())
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains(method), "{err}");
    }
    // MXFP4 expert blocks without a quantization_config.
    let cfg: ModelConfig = serde_json::from_value(case("gpt_oss")).unwrap();
    let mut w = Llama::random_weights(&cfg, SEED, &crate::test_device()).unwrap();
    w.insert(
        "model.layers.0.mlp.experts.gate_up_proj_blocks".into(),
        Tensor::zeros(4, DType::U8, &crate::test_device()).unwrap(),
    );
    let err = Llama::load(
        candle_nn::VarBuilder::from_tensors(w, DType::F32, &crate::test_device()),
        &cfg,
    )
    .err()
    .unwrap()
    .to_string();
    assert!(err.contains("MXFP4"), "{err}");
}

/// EAGLE3 cases: (name, target config, head config). The first has its
/// own 24-token vocabulary (`d2t`) and the default capture layers; the
/// second names its layers and norms the target states before `fc`, and
/// predicts over the target's vocabulary.
fn eagle3_cases() -> Vec<(&'static str, Value, Value)> {
    let target = json!({
        "architectures": ["LlamaForCausalLM"], "vocab_size": 64, "hidden_size": 32,
        "intermediate_size": 48, "num_hidden_layers": 8, "num_attention_heads": 4,
        "num_key_value_heads": 2, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
        "max_position_embeddings": 64, "tie_word_embeddings": false
    });
    let head = |extra: Value| {
        let mut h = json!({
            "architectures": ["LlamaForCausalLMEagle3"], "vocab_size": 64, "hidden_size": 32,
            "intermediate_size": 40, "num_hidden_layers": 1, "num_attention_heads": 4,
            "num_key_value_heads": 2, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
            "max_position_embeddings": 64, "tie_word_embeddings": false
        });
        for (k, v) in extra.as_object().unwrap() {
            h[k] = v.clone();
        }
        h
    };
    vec![
        (
            "eagle3_d2t",
            target.clone(),
            head(json!({"draft_vocab_size": 24})),
        ),
        (
            "eagle3_norms",
            target,
            head(json!({
                "eagle_config": {"eagle_aux_hidden_state_layer_ids": [0, 3, 6]},
                "norm_before_fc": true, "fc_norm": true
            })),
        ),
    ]
}

fn eagle3_models(t: &Value, e: &Value) -> (Llama, Llama, ModelConfig) {
    let tc: ModelConfig = serde_json::from_value(t.clone()).unwrap();
    let ec: ModelConfig = serde_json::from_value(e.clone()).unwrap();
    let mut target = Llama::random(&tc, SEED, &crate::test_device()).unwrap();
    let head = Llama::random_eagle(&ec, SEED + 2, &target).unwrap();
    target
        .set_aux_capture(ec.eagle3_capture_layers(tc.num_hidden_layers))
        .unwrap();
    (target, head, ec)
}

#[test]
#[ignore]
fn dump_reference_eagle3() {
    let dir = std::path::PathBuf::from(std::env::var("SGLANG_RS_REF_DIR").unwrap());
    for (name, t, e) in eagle3_cases() {
        let tc: ModelConfig = serde_json::from_value(t.clone()).unwrap();
        let ec: ModelConfig = serde_json::from_value(e.clone()).unwrap();
        let tw = Llama::random_weights(&tc, SEED, &crate::test_device()).unwrap();
        let hw = Llama::random_eagle3_weights(&ec, SEED + 2, &tc, &crate::test_device()).unwrap();
        let d = dir.join(name);
        for (sub, cfg, w) in [("target", &t, &tw), ("head", &e, &hw)] {
            std::fs::create_dir_all(d.join(sub)).unwrap();
            std::fs::write(d.join(sub).join("config.json"), cfg.to_string()).unwrap();
            candle_core::safetensors::save(w, d.join(sub).join("model.safetensors")).unwrap();
        }
        std::fs::write(d.join("tokens.json"), json!(TOKENS).to_string()).unwrap();
    }
}

/// An EAGLE3 head and its target against `tools/reference/eagle3_forward.py`
/// (transformers for the target's hidden states, SGLang's
/// `llama_eagle3.py` written out in torch for the head): the captured
/// target states, the head's logits (its own vocabulary) and output
/// states over a prompt, and one more step from its own output.
#[test]
fn eagle3_head_matches_the_reference_forward() {
    let data = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    for (name, t, e) in eagle3_cases() {
        let fixture: Value =
            serde_json::from_slice(&std::fs::read(data.join(format!("{name}.json"))).unwrap())
                .unwrap();
        let flat = |k: &str| -> Vec<f32> {
            fixture[k]
                .as_array()
                .unwrap()
                .iter()
                .flat_map(|r| {
                    r.as_array()
                        .unwrap()
                        .iter()
                        .map(|x| x.as_f64().unwrap() as f32)
                        .collect::<Vec<_>>()
                })
                .collect()
        };
        let (target, head, ec) = eagle3_models(&t, &e);
        assert!(head.is_eagle3());
        let n = TOKENS.len();
        let slots: Vec<usize> = (0..n + 1).collect();
        fn row<'a>(toks: &'a [u32], start: usize, kv: &'a [usize]) -> RowInput<'a> {
            RowInput {
                tokens: toks,
                start,
                kv_indices: &kv[..start + toks.len()],
                logits: Logits::All,
                tree: None,
            }
        }
        let mut tkv = target.new_kv_pool(64);
        let (_, aux) = target
            .forward_with_hidden(&[row(&TOKENS, 0, &slots)], &[], &mut tkv)
            .unwrap();
        let d = max_diff(&aux[0], &flat("aux"));
        assert!(d < 1e-4, "{name}: captured target states differ by {d}");

        let mut kv = head.new_kv_pool(64);
        let (l, hid) = head
            .forward_eagle(&[row(&TOKENS, 0, &slots)], &aux[0], &mut kv)
            .unwrap();
        let d = max_diff(&l[0], &flat("logits"));
        assert!(d < 1e-4, "{name}: head logits differ by {d}");
        let d = max_diff(&hid[0], &flat("hidden"));
        assert!(d < 1e-4, "{name}: head hidden states differ by {d}");
        // A step on the head's own last output state.
        let w = ec.hidden_size;
        let next = [7u32];
        let (l2, _) = head
            .forward_eagle(&[row(&next, n, &slots)], &hid[0][(n - 1) * w..], &mut kv)
            .unwrap();
        let d = max_diff(&l2[0], &flat("step_logits"));
        assert!(d < 1e-4, "{name}: second-step logits differ by {d}");
        // Draft logit indices map to target tokens through d2t.
        let map: Vec<u32> = (0..l[0].len() / n)
            .map(|i| head.draft_token(i as u32))
            .collect();
        let want: Vec<u32> = serde_json::from_value(fixture["to_target"].clone()).unwrap();
        assert_eq!(map, want, "{name}");
    }
}
