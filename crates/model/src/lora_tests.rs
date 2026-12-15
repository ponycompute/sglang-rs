//! LoRA: an adapter applied at run time gives the same logits as the base
//! weights with `scaling * B @ A` merged in (what PEFT's `merge_and_unload`
//! produces), rows with different adapters share a pass, and unsupported
//! adapters are refused.

use std::collections::HashMap;

use candle_core::{DType, Tensor};
use candle_nn::VarBuilder;
use serde_json::{json, Value};

use super::*;

const TOKENS: [u32; 9] = [5, 9, 2, 44, 17, 3, 3, 60, 21];

fn cfg(arch: &str, extra: Value) -> ModelConfig {
    let mut v = json!({
        "architectures": [arch], "vocab_size": 64, "hidden_size": 32,
        "intermediate_size": 48, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
        "max_position_embeddings": 64, "tie_word_embeddings": false
    });
    for (k, x) in extra.as_object().unwrap() {
        v[k] = x.clone();
    }
    serde_json::from_value(v).unwrap()
}

/// Random PEFT tensors for `(layer, projection, out, in)` and the merged
/// base weights.
fn adapter_for(
    cfg: &ModelConfig,
    base: &HashMap<String, Tensor>,
    rank: usize,
    alpha: f64,
    seed: u64,
) -> (Value, HashMap<String, Tensor>, HashMap<String, Tensor>) {
    let dev = crate::test_device();
    let mut lora = HashMap::new();
    let mut merged = base.clone();
    let mut rng = sglang_test_rng(seed);
    let fused = cfg.family() == Family::Phi3;
    let plain: Vec<String>;
    let projs: Vec<&str> = if !cfg.gated_mlp() {
        let [_, up, down] = cfg.mlp_names();
        plain = vec![
            "self_attn.q_proj".into(),
            "self_attn.k_proj".into(),
            "self_attn.v_proj".into(),
            format!("self_attn.{}", cfg.o_name()),
            format!("mlp.{up}"),
            format!("mlp.{down}"),
        ];
        plain.iter().map(String::as_str).collect()
    } else if fused {
        vec![
            "self_attn.qkv_proj",
            "self_attn.o_proj",
            "mlp.gate_up_proj",
            "mlp.down_proj",
        ]
    } else {
        vec![
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        ]
    };
    for l in 0..cfg.num_hidden_layers {
        for p in &projs {
            let wname = format!("model.layers.{l}.{p}.weight");
            let w = &base[&wname];
            let (out, inp) = w.dims2().unwrap();
            let mut rand = |n: usize| -> Vec<f32> { (0..n).map(|_| rng() * 0.3).collect() };
            let a = Tensor::from_vec(rand(rank * inp), (rank, inp), &dev).unwrap();
            let b = Tensor::from_vec(rand(out * rank), (out, rank), &dev).unwrap();
            let delta = (b.matmul(&a).unwrap() * (alpha / rank as f64)).unwrap();
            merged.insert(wname, (w + delta).unwrap());
            let pre = format!("base_model.model.model.layers.{l}.{p}");
            lora.insert(format!("{pre}.lora_A.weight"), a);
            lora.insert(format!("{pre}.lora_B.weight"), b);
        }
    }
    let conf = json!({"r": rank, "lora_alpha": alpha, "target_modules": projs.iter().map(|p| p.rsplit('.').next().unwrap()).collect::<Vec<_>>(), "bias": "none"});
    (conf, lora, merged)
}

/// A small xorshift in [-1, 1), so the test does not depend on the model's
/// own generator.
fn sglang_test_rng(seed: u64) -> impl FnMut() -> f32 {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn run(m: &Llama, rows: &[(&[u32], Option<usize>)]) -> Vec<Vec<f32>> {
    let mut kv = m.new_kv_pool(256);
    let mut next = 0;
    let slots: Vec<Vec<usize>> = rows
        .iter()
        .map(|(t, _)| {
            let s: Vec<usize> = (next..next + t.len()).collect();
            next += t.len();
            s
        })
        .collect();
    let inputs: Vec<RowInput> = rows
        .iter()
        .zip(&slots)
        .map(|((t, _), s)| RowInput {
            tokens: t,
            start: 0,
            kv_indices: s,
            logits: Logits::All,
            tree: None,
        })
        .collect();
    let adapters: Vec<Option<usize>> = rows.iter().map(|(_, a)| *a).collect();
    m.forward_lora(&inputs, &adapters, &mut kv).unwrap()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[test]
fn lora_matches_merged_weights_for_each_family() {
    let dev = crate::test_device();
    for (arch, extra) in [
        ("LlamaForCausalLM", json!({})),
        ("Qwen2ForCausalLM", json!({})),
        ("Qwen3ForCausalLM", json!({"head_dim": 16})),
        (
            "Gemma2ForCausalLM",
            json!({"head_dim": 16, "hidden_activation": "gelu_pytorch_tanh", "query_pre_attn_scalar": 16, "sliding_window": 4, "attn_logit_softcapping": 20.0}),
        ),
        ("Phi3ForCausalLM", json!({})),
        (
            "Starcoder2ForCausalLM",
            json!({"tie_word_embeddings": true}),
        ),
        ("PhiForCausalLM", json!({})),
        ("CohereForCausalLM", json!({"tie_word_embeddings": true})),
    ] {
        let c = cfg(arch, extra);
        let base = Llama::random_weights(&c, 7, &dev).unwrap();
        let (conf, tensors, merged) = adapter_for(&c, &base, 4, 8.0, 3);
        let mut m = Llama::load(VarBuilder::from_tensors(base, DType::F32, &dev), &c).unwrap();
        let adapter = LoraAdapter::from_tensors(&conf, tensors, &c, &dev).unwrap();
        assert_eq!((adapter.rank(), adapter.scaling()), (4, 2.0));
        let slot = m.add_adapter(adapter);
        let merged = Llama::load(VarBuilder::from_tensors(merged, DType::F32, &dev), &c).unwrap();

        let want = run(&merged, &[(&TOKENS, None)]).remove(0);
        let base_out = run(&m, &[(&TOKENS, None)]).remove(0);
        let got = run(&m, &[(&TOKENS, Some(slot))]).remove(0);
        assert!(
            max_diff(&got, &want) < 1e-4,
            "{arch}: {}",
            max_diff(&got, &want)
        );
        assert!(
            max_diff(&base_out, &want) > 1e-2,
            "{arch}: the adapter changes nothing"
        );

        // Base and adapter rows in one pass give what they give alone.
        let mixed = run(
            &m,
            &[
                (&TOKENS[..5], Some(slot)),
                (&TOKENS, None),
                (&TOKENS[2..], Some(slot)),
            ],
        );
        let alone = [
            run(&m, &[(&TOKENS[..5], Some(slot))]).remove(0),
            base_out.clone(),
            run(&m, &[(&TOKENS[2..], Some(slot))]).remove(0),
        ];
        for (a, b) in mixed.iter().zip(&alone) {
            assert!(max_diff(a, b) < 1e-4, "{arch}: mixed batch");
        }
    }
}

#[test]
fn two_adapters_and_slots() {
    let dev = crate::test_device();
    let c = cfg("LlamaForCausalLM", json!({}));
    let base = Llama::random_weights(&c, 1, &dev).unwrap();
    let (c1, t1, m1) = adapter_for(&c, &base, 2, 4.0, 11);
    let (c2, t2, m2) = adapter_for(&c, &base, 8, 8.0, 12);
    let mut m = Llama::load(VarBuilder::from_tensors(base, DType::F32, &dev), &c).unwrap();
    let s1 = m.add_adapter(LoraAdapter::from_tensors(&c1, t1, &c, &dev).unwrap());
    let s2 = m.add_adapter(LoraAdapter::from_tensors(&c2, t2, &c, &dev).unwrap());
    assert_eq!((s1, s2), (0, 1));
    let want1 = run(
        &Llama::load(VarBuilder::from_tensors(m1, DType::F32, &dev), &c).unwrap(),
        &[(&TOKENS, None)],
    );
    let want2 = run(
        &Llama::load(VarBuilder::from_tensors(m2, DType::F32, &dev), &c).unwrap(),
        &[(&TOKENS, None)],
    );
    let got = run(&m, &[(&TOKENS, Some(s2)), (&TOKENS, Some(s1))]);
    assert!(max_diff(&got[0], &want2[0]) < 1e-4);
    assert!(max_diff(&got[1], &want1[0]) < 1e-4);

    // A freed slot is reused; an empty slot is an error.
    m.remove_adapter(s1);
    let mut kv = m.new_kv_pool(16);
    let slots: Vec<usize> = (0..3).collect();
    let row = RowInput {
        tokens: &TOKENS[..3],
        start: 0,
        kv_indices: &slots,
        logits: Logits::Last,
        tree: None,
    };
    assert!(m.forward_lora(&[row], &[Some(s1)], &mut kv).is_err());
    let (c3, t3, _) = adapter_for(&c, &Llama::random_weights(&c, 1, &dev).unwrap(), 2, 2.0, 13);
    assert_eq!(
        m.add_adapter(LoraAdapter::from_tensors(&c3, t3, &c, &dev).unwrap()),
        s1
    );
}

#[test]
fn deterministic_lora_is_batch_invariant() {
    let dev = crate::test_device();
    let c = cfg("Qwen2ForCausalLM", json!({}));
    let base = Llama::random_weights(&c, 5, &dev).unwrap();
    let (conf, tensors, _) = adapter_for(&c, &base, 4, 8.0, 9);
    let mut m = Llama::load(VarBuilder::from_tensors(base, DType::F32, &dev), &c).unwrap();
    let s = m.add_adapter(LoraAdapter::from_tensors(&conf, tensors, &c, &dev).unwrap());
    m.set_deterministic(true);
    let alone = run(&m, &[(&TOKENS, Some(s))]).remove(0);
    let batched = run(
        &m,
        &[(&TOKENS[..4], None), (&TOKENS, Some(s)), (&TOKENS, Some(s))],
    );
    assert_eq!(alone, batched[1]);
    assert_eq!(alone, batched[2]);
}

#[test]
fn adapters_load_from_a_peft_directory() {
    let dev = crate::test_device();
    let c = cfg("LlamaForCausalLM", json!({}));
    let base = Llama::random_weights(&c, 2, &dev).unwrap();
    let (mut conf, tensors, merged) = adapter_for(&c, &base, 4, 16.0, 4);
    conf["use_rslora"] = json!(true);
    let dir = std::env::temp_dir().join(format!("sglang-rs-lora-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("adapter_config.json"), conf.to_string()).unwrap();
    // PEFT also writes names with the adapter name (`lora_A.default`).
    let renamed: HashMap<String, Tensor> = tensors
        .into_iter()
        .map(|(k, v)| {
            (
                k.replace("lora_A.", "lora_A.default.")
                    .replace("lora_B.", "lora_B.default."),
                v,
            )
        })
        .collect();
    candle_core::safetensors::save(&renamed, dir.join("adapter_model.safetensors")).unwrap();
    let a = LoraAdapter::from_dir(&dir, &c, &dev).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    // rsLoRA: alpha / sqrt(r).
    assert_eq!(a.scaling(), 8.0);
    assert_eq!(a.modules().len(), 7);
    let mut m = Llama::load(VarBuilder::from_tensors(base.clone(), DType::F32, &dev), &c).unwrap();
    let s = m.add_adapter(a);
    // The merged weights in `adapter_for` used alpha / r = 4; rsLoRA
    // doubles the delta, which is the same as merging twice the delta.
    let doubled: HashMap<String, Tensor> = merged
        .into_iter()
        .map(|(k, w)| {
            let d = (&w - &base[&k]).unwrap();
            (k.clone(), (&base[&k] + (d * 2.0).unwrap()).unwrap())
        })
        .collect();
    let want = run(
        &Llama::load(VarBuilder::from_tensors(doubled, DType::F32, &dev), &c).unwrap(),
        &[(&TOKENS, None)],
    );
    let got = run(&m, &[(&TOKENS, Some(s))]);
    assert!(max_diff(&got[0], &want[0]) < 1e-4);
}

#[test]
fn unsupported_adapters_are_refused() {
    let dev = crate::test_device();
    let c = cfg("LlamaForCausalLM", json!({}));
    let base = Llama::random_weights(&c, 2, &dev).unwrap();
    let (conf, tensors, _) = adapter_for(&c, &base, 4, 8.0, 4);
    let err = |conf: &Value, t: HashMap<String, Tensor>, c: &ModelConfig| {
        LoraAdapter::from_tensors(conf, t, c, &dev)
            .err()
            .unwrap()
            .to_string()
    };
    let mut dora = conf.clone();
    dora["use_dora"] = json!(true);
    assert!(err(&dora, tensors.clone(), &c).contains("DoRA"));
    let mut saved = conf.clone();
    saved["modules_to_save"] = json!(["lm_head"]);
    assert!(err(&saved, tensors.clone(), &c).contains("modules_to_save"));
    let mut wrong_rank = conf.clone();
    wrong_rank["r"] = json!(3);
    assert!(err(&wrong_rank, tensors.clone(), &c).contains("rank 3"));
    let mut embed = tensors.clone();
    embed.insert(
        "base_model.model.model.embed_tokens.lora_A.weight".into(),
        Tensor::zeros((4, 64), DType::F32, &dev).unwrap(),
    );
    assert!(err(&conf, embed, &c).contains("unsupported LoRA weight"));
    let mut half = tensors.clone();
    half.remove("base_model.model.model.layers.1.mlp.up_proj.lora_B.weight");
    assert!(err(&conf, half, &c).contains("both lora_A and lora_B"));

    // MLP LoRA on a mixture-of-experts layer.
    let moe = cfg(
        "MixtralForCausalLM",
        json!({"num_local_experts": 2, "num_experts_per_tok": 1}),
    );
    let mut mt = HashMap::new();
    mt.insert(
        "base_model.model.model.layers.0.mlp.gate_proj.lora_A.weight".to_string(),
        Tensor::zeros((4, 32), DType::F32, &dev).unwrap(),
    );
    mt.insert(
        "base_model.model.model.layers.0.mlp.gate_proj.lora_B.weight".to_string(),
        Tensor::zeros((48, 4), DType::F32, &dev).unwrap(),
    );
    assert!(err(&conf, mt, &moe).contains("mixture-of-experts"));
}
