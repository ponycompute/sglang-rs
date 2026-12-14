use super::*;

fn model() -> (Llama, ModelConfig) {
    let cfg = ModelConfig::tiny(300);
    (Llama::random(&cfg, 7, &Device::Cpu).unwrap(), cfg)
}

fn tokens(n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| (i * 37 + 11) % 300).collect()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// Full prefill of `toks` into slots `slots`, logits for every position.
fn full(m: &Llama, toks: &[u32], slots: &[usize]) -> Vec<f32> {
    let mut kv = m.new_kv_pool(64);
    m.forward(
        &[RowInput {
            tokens: toks,
            start: 0,
            kv_indices: slots,
            logits: Logits::All,
        }],
        &mut kv,
    )
    .unwrap()
    .remove(0)
}

#[test]
fn logits_are_finite_and_vary() {
    let (m, cfg) = model();
    let t = tokens(5);
    let slots: Vec<usize> = (0..5).collect();
    let l = full(&m, &t, &slots);
    assert_eq!(l.len(), 5 * cfg.vocab_size);
    assert!(l.iter().all(|x| x.is_finite()));
    assert!(max_diff(&l[..cfg.vocab_size], &l[cfg.vocab_size..2 * cfg.vocab_size]) > 1e-3);
}

#[test]
fn chunked_prefill_matches_full_prefill() {
    let (m, cfg) = model();
    let v = cfg.vocab_size;
    let t = tokens(12);
    let slots: Vec<usize> = (20..32).collect();
    let reference = full(&m, &t, &slots);

    let mut kv = m.new_kv_pool(64);
    let mut got = Vec::new();
    for (s, e) in [(0, 5), (5, 9), (9, 12)] {
        let out = m
            .forward(
                &[RowInput {
                    tokens: &t[s..e],
                    start: s,
                    kv_indices: &slots[..e],
                    logits: Logits::All,
                }],
                &mut kv,
            )
            .unwrap();
        got.extend_from_slice(&out[0]);
    }
    assert_eq!(got.len(), 12 * v);
    assert!(
        max_diff(&got, &reference) < 1e-4,
        "{}",
        max_diff(&got, &reference)
    );
}

#[test]
fn decode_steps_match_extend_logits() {
    let (m, cfg) = model();
    let v = cfg.vocab_size;
    let t = tokens(8);
    let slots: Vec<usize> = vec![3, 9, 1, 40, 41, 7, 12, 50]; // scattered slots
    let reference = full(&m, &t, &slots);

    let mut kv = m.new_kv_pool(64);
    m.forward(
        &[RowInput {
            tokens: &t[..5],
            start: 0,
            kv_indices: &slots[..5],
            logits: Logits::None,
        }],
        &mut kv,
    )
    .unwrap();
    for p in 5..8 {
        let out = m
            .forward(
                &[RowInput {
                    tokens: &t[p..p + 1],
                    start: p,
                    kv_indices: &slots[..p + 1],
                    logits: Logits::Last,
                }],
                &mut kv,
            )
            .unwrap();
        assert!(max_diff(&out[0], &reference[p * v..(p + 1) * v]) < 1e-4);
    }
}

#[test]
fn prefix_reuse_across_requests() {
    // Two requests share a 6-token prefix; the second reuses the first's
    // KV slots (what the radix cache hands back) and only computes its tail.
    let (m, cfg) = model();
    let v = cfg.vocab_size;
    let a = tokens(9);
    let mut b = a[..6].to_vec();
    b.extend([5, 6, 7, 8]);
    let slots_a: Vec<usize> = (0..9).collect();
    let mut slots_b: Vec<usize> = slots_a[..6].to_vec();
    slots_b.extend(30..34);

    let mut kv = m.new_kv_pool(64);
    m.forward(
        &[RowInput {
            tokens: &a,
            start: 0,
            kv_indices: &slots_a,
            logits: Logits::Last,
        }],
        &mut kv,
    )
    .unwrap();
    let out = m
        .forward(
            &[RowInput {
                tokens: &b[6..],
                start: 6,
                kv_indices: &slots_b,
                logits: Logits::All,
            }],
            &mut kv,
        )
        .unwrap();
    let reference = full(&m, &b, &slots_b);
    assert!(max_diff(&out[0], &reference[6 * v..]) < 1e-4);
}

#[test]
fn mixed_batch_matches_separate_runs() {
    // One extend row and one decode row in the same pass (mixed chunk).
    let (m, cfg) = model();
    let v = cfg.vocab_size;
    let a = tokens(6);
    let b: Vec<u32> = vec![1, 2, 3, 4];
    let sa: Vec<usize> = (0..6).collect();
    let sb: Vec<usize> = (10..14).collect();

    let mut kv = m.new_kv_pool(64);
    m.forward(
        &[RowInput {
            tokens: &b[..3],
            start: 0,
            kv_indices: &sb[..3],
            logits: Logits::None,
        }],
        &mut kv,
    )
    .unwrap();
    let out = m
        .forward(
            &[
                RowInput {
                    tokens: &a,
                    start: 0,
                    kv_indices: &sa,
                    logits: Logits::Last,
                },
                RowInput {
                    tokens: &b[3..],
                    start: 3,
                    kv_indices: &sb,
                    logits: Logits::Last,
                },
            ],
            &mut kv,
        )
        .unwrap();
    let ra = full(&m, &a, &sa);
    let rb = full(&m, &b, &sb);
    assert!(max_diff(&out[0], &ra[5 * v..]) < 1e-4);
    assert!(max_diff(&out[1], &rb[3 * v..]) < 1e-4);
}

#[test]
fn qwen2_biases_and_tied_embeddings_load() {
    let mut cfg = ModelConfig::tiny(100);
    cfg.architectures = vec!["Qwen2ForCausalLM".into()];
    cfg.tie_word_embeddings = true;
    let m = Llama::random(&cfg, 1, &Device::Cpu).unwrap();
    let out = full(&m, &[1, 2, 3], &[0, 1, 2]);
    assert_eq!(out.len(), 3 * 100);
    assert!(out.iter().all(|x| x.is_finite()));
}

#[test]
fn safetensors_round_trip() {
    let cfg = ModelConfig::tiny(120);
    let dir = std::env::temp_dir().join(format!("sglang-rs-model-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let w = Llama::random_weights(&cfg, 3, &Device::Cpu).unwrap();
    candle_core::safetensors::save(&w, dir.join("model.safetensors")).unwrap();
    let json = serde_json::json!({
        "architectures": ["LlamaForCausalLM"],
        "vocab_size": 120, "hidden_size": 64, "intermediate_size": 128,
        "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
        "max_position_embeddings": 2048, "eos_token_id": [2, 3]
    });
    std::fs::write(dir.join("config.json"), json.to_string()).unwrap();

    let loaded = Llama::from_dir(&dir, &Device::Cpu).unwrap();
    assert_eq!(loaded.config().eos_token_ids(), vec![2, 3]);
    let direct = Llama::random(&cfg, 3, &Device::Cpu).unwrap();
    let t = [5u32, 6, 7, 8];
    let s = [0usize, 1, 2, 3];
    assert!(max_diff(&full(&loaded, &t, &s), &full(&direct, &t, &s)) < 1e-6);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn unsupported_architecture_is_refused() {
    let dir = std::env::temp_dir().join(format!("sglang-rs-model-bad-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("config.json"),
        r#"{"architectures":["GPT2LMHeadModel"],"vocab_size":10,"hidden_size":8,"intermediate_size":8,"num_hidden_layers":1,"num_attention_heads":2}"#,
    )
    .unwrap();
    assert!(Llama::from_dir(&dir, &Device::Cpu).is_err());
    std::fs::remove_dir_all(&dir).ok();
}
