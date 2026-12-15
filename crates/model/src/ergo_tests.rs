//! Ergo against the independent PyTorch forward pass
//! `tools/reference/ergo_forward.py` (written from SGLang's model code;
//! `transformers` has no Ergo), on a dense and a MoE model with seeded
//! random weights in SGLang's checkpoint form. Regenerate the fixtures with
//! `SGLANG_RS_REF_DIR=/tmp/ref cargo test -p sglang-model dump_ergo_reference -- --ignored`
//! and `python tools/reference/ergo_forward.py /tmp/ref/NAME crates/model/tests/data/torch/NAME.json`.

use super::*;
use serde_json::{json, Value};
use std::collections::HashMap;

const SEED: u64 = 21;
const TOKENS: [u32; 11] = [3, 17, 42, 9, 9, 60, 1, 33, 17, 42, 5];

/// (fixture name, config.json) of the two Ergo cases: four layers, every
/// second one global with a score factor, a four-token local window (so
/// the window acts within the prompt), and in the MoE model one dense
/// ReLU² layer, then six experts of which two are picked per token.
fn ergo_cases() -> Vec<(&'static str, Value)> {
    let base = json!({
        "architectures": ["ErgoForCausalLM"], "model_type": "ergo", "vocab_size": 64,
        "hidden_size": 32, "num_hidden_layers": 4, "num_attention_heads": 4,
        "num_key_value_heads": 2, "head_dim": 8, "intermediate_size": 48,
        "max_position_embeddings": 64, "rope_theta": 10000.0, "rms_norm_eps": 1e-6,
        "global_attention_every_n_layers": 2, "local_attention_window": 4,
        "global_attention_scale": 1.5, "num_experts": 0, "tie_word_embeddings": true
    });
    let mut moe = base.clone();
    for (k, v) in json!({"num_experts": 6, "num_experts_per_tok": 2, "num_dense_blocks": 1,
        "first_dense_intermediate_size": 40, "moe_intermediate_size": 12,
        "shared_intermediate_size": 20, "moe_routed_scaling_factor": 2.5})
    .as_object()
    .unwrap()
    {
        moe[k] = v.clone();
    }
    vec![("ergo_dense", base), ("ergo_moe", moe)]
}

fn cfg_of(v: &Value) -> ModelConfig {
    ModelConfig::from_json(&v.to_string()).unwrap()
}

fn logits(m: &Llama, tokens: &[u32]) -> Vec<f32> {
    let slots: Vec<usize> = (0..tokens.len()).collect();
    let mut kv = m.new_kv_pool(64);
    m.forward(
        &[RowInput {
            tokens,
            start: 0,
            kv_indices: &slots,
            logits: Logits::All,
            tree: None,
        }],
        &mut kv,
    )
    .unwrap()
    .remove(0)
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[test]
#[ignore]
fn dump_ergo_reference() {
    let dir = std::path::PathBuf::from(std::env::var("SGLANG_RS_REF_DIR").unwrap());
    for (name, cfg_json) in ergo_cases() {
        let cfg = cfg_of(&cfg_json);
        let w = Llama::random_ergo_checkpoint(&cfg, SEED, &Device::Cpu).unwrap();
        let d = dir.join(name);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("config.json"), cfg_json.to_string()).unwrap();
        candle_core::safetensors::save(&w, d.join("model.safetensors")).unwrap();
        std::fs::write(d.join("tokens.json"), json!(TOKENS).to_string()).unwrap();
    }
}

/// The prompt's logits within 1e-4, and an 8-token greedy continuation
/// decoded one token at a time through the KV cache, each token's
/// log-probability within 1e-4.
#[test]
fn ergo_matches_the_pytorch_reference() {
    let data = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/torch");
    for (name, cfg_json) in ergo_cases() {
        let cfg = cfg_of(&cfg_json);
        let m = Llama::random(&cfg, SEED, &crate::test_device()).unwrap();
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
        let got = m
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
        let diff = max_diff(&got, &want);
        assert!(diff < 1e-4, "{name}: prompt logits differ by {diff}");
        let v = cfg.vocab_size;
        let mut last = got[got.len() - v..].to_vec();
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

/// Chunked prefill and decode steps give the prompt's logits, and in
/// deterministic mode a row is bitwise the same alone, batched and chunked.
#[test]
fn ergo_chunked_prefill_and_batches() {
    for (name, cfg_json) in ergo_cases() {
        let cfg = cfg_of(&cfg_json);
        let mut m = Llama::random(&cfg, SEED, &crate::test_device()).unwrap();
        let full = logits(&m, &TOKENS);
        let slots: Vec<usize> = (0..TOKENS.len()).collect();
        let mut kv = m.new_kv_pool(64);
        let mut chunked = Vec::new();
        for (s, e) in [(0, 3), (3, 7), (7, 8), (8, 11)] {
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
        let diff = max_diff(&full, &chunked);
        assert!(diff < 1e-4, "{name}: chunked differs by {diff}");

        m.set_deterministic(true);
        let n = TOKENS.len();
        let other: Vec<u32> = TOKENS.iter().rev().copied().collect();
        let other_slots: Vec<usize> = (n..2 * n).collect();
        let alone = logits(&m, &TOKENS);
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
                    RowInput {
                        tokens: &TOKENS,
                        start: 0,
                        kv_indices: &slots,
                        logits: Logits::All,
                        tree: None,
                    },
                ],
                &mut kv,
            )
            .unwrap()
            .remove(1);
        assert_eq!(alone, batched, "{name}: batched");
    }
}

/// A checkpoint directory loads into the same model, and SGLang's loader
/// errors are kept.
#[test]
fn ergo_checkpoints_load_with_sglangs_checks() {
    let (name, cfg_json) = ergo_cases().remove(1);
    let cfg = cfg_of(&cfg_json);
    let dev = crate::test_device();
    let w = Llama::random_ergo_checkpoint(&cfg, SEED, &Device::Cpu).unwrap();
    let dir = std::env::temp_dir().join(format!("sglang-rs-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), cfg_json.to_string()).unwrap();
    candle_core::safetensors::save(&w, dir.join("model.safetensors")).unwrap();
    let loaded = Llama::from_dir(&dir, &dev);
    std::fs::remove_dir_all(&dir).unwrap();
    let loaded = loaded.unwrap();
    let random = Llama::random(&cfg, SEED, &dev).unwrap();
    assert_eq!(logits(&loaded, &TOKENS), logits(&random, &TOKENS));
    assert!(w.contains_key("layers.1.feed_forward.up_proj[0:3]"));
    assert!(w.contains_key("layers.1.feed_forward.up_proj[3:6]"));

    let err = |w: HashMap<String, Tensor>| match Llama::load_ergo(w, &cfg, &Device::Cpu) {
        Ok(_) => panic!("loaded"),
        Err(e) => e.to_string(),
    };
    let mut bad = w.clone();
    bad.insert(
        "layers.0.extra.weight".into(),
        Tensor::zeros(1, DType::F32, &Device::Cpu).unwrap(),
    );
    assert_eq!(
        err(bad),
        "Unexpected Ergo weight: layers.0.extra.weight (r=0)"
    );
    let mut bad = w.clone();
    bad.remove("norm.weight");
    bad.remove("layers.2.ffn_norm.weight");
    assert_eq!(
        err(bad),
        "Missing Ergo weights (r=0): ['model.layers.2.ffn_norm.weight', 'model.norm.weight']"
    );
    let mut bad = w.clone();
    let stack = bad["layers.1.feed_forward.down_proj[3:6]"].clone();
    bad.insert("layers.1.feed_forward.down_proj[2:5]".into(), stack);
    assert_eq!(
        err(bad),
        "Duplicate Ergo experts model.layers.1.feed_forward.down_proj: [2]"
    );
    let mut bad = w.clone();
    bad.remove("layers.3.feed_forward.up_proj[3:6]");
    assert_eq!(
        err(bad),
        "Ergo model.layers.3.feed_forward.up_proj: 3/6 (ep=0)"
    );
    // The whole stack in one tensor loads too.
    let mut whole = w.clone();
    let a = whole.remove("layers.1.feed_forward.up_proj[0:3]").unwrap();
    let b = whole.remove("layers.1.feed_forward.up_proj[3:6]").unwrap();
    whole.insert(
        "layers.1.feed_forward.up_proj".into(),
        Tensor::cat(&[&a, &b], 0).unwrap(),
    );
    assert!(Llama::load_ergo(whole, &cfg, &Device::Cpu).is_ok());
}

#[test]
fn ergo_config_defaults_and_layers() {
    // ErgoConfig's defaults fill what a config leaves out.
    let c =
        ModelConfig::from_json(r#"{"model_type": "ergo", "vocab_size": 64, "hidden_size": 32}"#)
            .unwrap();
    assert!(c.is_ergo());
    assert_eq!(c.rms_norm_eps, 1e-12);
    assert_eq!(c.num_hidden_layers, 16);
    assert_eq!(c.head_dim(), 128);
    assert_eq!(c.intermediate_size, 5504);
    assert_eq!(c.rope_theta, 1e6);
    // Every fourth layer is global: no window, no rotary.
    assert_eq!(c.layer_window(0), Some(512));
    assert_eq!(c.layer_window(3), None);
    assert!(c.layer_rope(2) && !c.layer_rope(3));
    assert!(!c.is_moe_layer(1));
    let cfg = cfg_of(&ergo_cases()[1].1);
    assert!(!cfg.is_moe_layer(0) && cfg.is_moe_layer(1));
    assert_eq!(cfg.layer_attn_scale(1), 1.5 / 8f64.sqrt());
    assert_eq!(cfg.layer_attn_scale(0), 1.0 / 8f64.sqrt());
    // LoRA adapters are refused.
    let e = crate::LoraAdapter::from_tensors(&json!({}), HashMap::new(), &cfg, &Device::Cpu);
    assert!(e.unwrap_err().to_string().contains("Ergo"));
}
