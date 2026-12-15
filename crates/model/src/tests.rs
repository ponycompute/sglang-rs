use super::*;

fn model() -> (Llama, ModelConfig) {
    let cfg = ModelConfig::tiny(300);
    (Llama::random(&cfg, 7, &crate::test_device()).unwrap(), cfg)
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
            tree: None,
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
                    tree: None,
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
            tree: None,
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
                    tree: None,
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
            tree: None,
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
                tree: None,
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
            tree: None,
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
                    tree: None,
                },
                RowInput {
                    tokens: &b[3..],
                    start: 3,
                    kv_indices: &sb,
                    logits: Logits::Last,
                    tree: None,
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
    let m = Llama::random(&cfg, 1, &crate::test_device()).unwrap();
    let out = full(&m, &[1, 2, 3], &[0, 1, 2]);
    assert_eq!(out.len(), 3 * 100);
    assert!(out.iter().all(|x| x.is_finite()));
}

#[test]
fn safetensors_round_trip() {
    let cfg = ModelConfig::tiny(120);
    let dir = std::env::temp_dir().join(format!("sglang-rs-model-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let w = Llama::random_weights(&cfg, 3, &crate::test_device()).unwrap();
    candle_core::safetensors::save(&w, dir.join("model.safetensors")).unwrap();
    let json = serde_json::json!({
        "architectures": ["LlamaForCausalLM"],
        "vocab_size": 120, "hidden_size": 64, "intermediate_size": 128,
        "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
        "max_position_embeddings": 2048, "eos_token_id": [2, 3]
    });
    std::fs::write(dir.join("config.json"), json.to_string()).unwrap();

    let loaded = Llama::from_dir(&dir, &crate::test_device()).unwrap();
    assert_eq!(loaded.config().eos_token_ids(), vec![2, 3]);
    let direct = Llama::random(&cfg, 3, &crate::test_device()).unwrap();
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
    assert!(Llama::from_dir(&dir, &crate::test_device()).is_err());
    std::fs::remove_dir_all(&dir).ok();
}

fn last_hidden(m: &Llama, toks: &[u32]) -> Vec<f32> {
    let mut kv = m.new_kv_pool(64);
    let slots: Vec<usize> = (0..toks.len()).collect();
    m.forward(
        &[RowInput {
            tokens: toks,
            start: 0,
            kv_indices: &slots,
            logits: Logits::HiddenLast,
            tree: None,
        }],
        &mut kv,
    )
    .unwrap()
    .remove(0)
}

fn matvec(w: &candle_core::Tensor, b: Option<&candle_core::Tensor>, x: &[f32]) -> Vec<f32> {
    let w = w.to_vec2::<f32>().unwrap();
    let b = b.map(|b| b.to_vec1::<f32>().unwrap());
    w.iter()
        .enumerate()
        .map(|(i, row)| {
            row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>() + b.as_ref().map_or(0.0, |b| b[i])
        })
        .collect()
}

#[test]
fn sequence_classification_head_scores_the_last_hidden_state() {
    for arch in [
        "LlamaForSequenceClassification",
        "Qwen2ForSequenceClassification",
        "Qwen3ForSequenceClassification",
        "Gemma2ForSequenceClassification",
    ] {
        let mut cfg = ModelConfig::tiny(100);
        cfg.architectures = vec![arch.into()];
        cfg.num_labels = Some(3);
        let mut lm = cfg.clone();
        lm.architectures = vec![sglang_base(arch)];
        let m = Llama::random(&cfg, 4, &crate::test_device()).unwrap();
        assert!(m.is_classifier());
        assert_eq!(m.hidden_output_dim(), 3);
        // The decoder weights come first from the same seed, so the causal
        // LM's final hidden state is the classifier's input.
        let base = Llama::random(&lm, 4, &crate::test_device()).unwrap();
        let toks = [5u32, 9, 2, 77];
        let h = last_hidden(&base, &toks);
        let w = Llama::random_weights(&cfg, 4, &crate::test_device()).unwrap();
        assert!(!w.contains_key("lm_head.weight"));
        let want = matvec(&w["score.weight"], None, &h);
        let got = last_hidden(&m, &toks);
        assert!(max_diff(&got, &want) < 1e-4, "{arch}");
        // No LM head: generation is refused.
        let mut kv = m.new_kv_pool(8);
        assert!(m
            .forward(
                &[RowInput {
                    tokens: &toks,
                    start: 0,
                    kv_indices: &[0, 1, 2, 3],
                    logits: Logits::Last,
                    tree: None,
                }],
                &mut kv,
            )
            .is_err());
    }
}

fn sglang_base(arch: &str) -> String {
    crate::base_architecture(arch)
}

#[test]
fn reward_model_mlp_head() {
    let mut cfg = ModelConfig::tiny(100);
    cfg.architectures = vec!["Qwen2ForRewardModel".into()];
    assert_eq!(cfg.num_labels(), 1);
    assert_eq!(cfg.family(), Family::Llama);
    assert!(cfg.qkv_bias());
    let mut lm = cfg.clone();
    lm.architectures = vec!["Qwen2ForCausalLM".into()];
    let m = Llama::random(&cfg, 9, &crate::test_device()).unwrap();
    let base = Llama::random(&lm, 9, &crate::test_device()).unwrap();
    let toks = [1u32, 2, 3];
    let h = last_hidden(&base, &toks);
    let w = Llama::random_weights(&cfg, 9, &crate::test_device()).unwrap();
    let a: Vec<f32> = matvec(&w["score.0.weight"], Some(&w["score.0.bias"]), &h)
        .into_iter()
        .map(|x| x.max(0.0))
        .collect();
    let want = matvec(&w["score.2.weight"], Some(&w["score.2.bias"]), &a);
    assert!(max_diff(&last_hidden(&m, &toks), &want) < 1e-4);
}

#[test]
fn classification_labels_come_from_the_config() {
    let cfg: ModelConfig = serde_json::from_value(serde_json::json!({
        "architectures": ["LlamaForSequenceClassification"],
        "vocab_size": 10, "hidden_size": 8, "intermediate_size": 8,
        "num_hidden_layers": 1, "num_attention_heads": 2,
        "id2label": {"0": "negative", "1": "positive"},
        "problem_type": "single_label_classification"
    }))
    .unwrap();
    assert!(cfg.is_supported());
    assert_eq!(cfg.num_labels(), 2);
    assert_eq!(cfg.label_names(), vec!["negative", "positive"]);
    let mut c2 = cfg.clone();
    c2.id2label = None;
    c2.num_labels = Some(3);
    assert_eq!(c2.label_names(), vec!["LABEL_0", "LABEL_1", "LABEL_2"]);
    c2.architectures = vec!["InternLM2ForRewardModel".into()];
    assert!(!c2.is_supported());
}

#[test]
fn tree_rows_match_each_path_run_alone() {
    // A prefix in cache, then a token tree: root 0; 1 and 2 under it; 3
    // under 1; 4 under 2; 5 under 3. Each token's logits must be those of
    // its root-to-token path run as a plain sequence.
    let (m, cfg) = model();
    let v = cfg.vocab_size;
    let prefix = tokens(6);
    let tree = [5u32, 40, 41, 77, 78, 120];
    let parents = [None, Some(0), Some(0), Some(1), Some(2), Some(3)];
    let mut kv = m.new_kv_pool(64);
    let slots: Vec<usize> = (10..10 + prefix.len() + tree.len()).collect();
    let row = |toks, start, kv_indices, logits, tree| RowInput {
        tokens: toks,
        start,
        kv_indices,
        logits,
        tree,
    };
    m.forward(&[row(&prefix, 0, &slots[..6], Logits::None, None)], &mut kv)
        .unwrap();
    let got = m
        .forward(
            &[row(&tree, 6, &slots, Logits::All, Some(&parents))],
            &mut kv,
        )
        .unwrap()
        .remove(0);
    for i in 0..tree.len() {
        let mut path = vec![i];
        while let Some(p) = parents[*path.last().unwrap()] {
            path.push(p);
        }
        path.reverse();
        let mut seq = prefix.clone();
        seq.extend(path.iter().map(|&j| tree[j]));
        let s: Vec<usize> = (0..seq.len()).collect();
        let want = full(&m, &seq, &s);
        let last = &want[(seq.len() - 1) * v..];
        let d = max_diff(&got[i * v..(i + 1) * v], last);
        assert!(d < 1e-4, "tree token {i} differs by {d}");
    }
}

#[test]
fn kv_rows_move_within_a_pool() {
    let mut kv = KvPool::with_dtype(2, 8, 3, KvDtype::Bf16);
    kv.write(1, 5, &[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]);
    kv.move_rows(&[(5, 2)]);
    assert_eq!(
        kv.gather(1, &[2]),
        (vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0])
    );
}

/// Metal's fused SDPA kernels give the plain attention's logits: prefill
/// (causal, then with a sliding window), decode steps (vector kernel),
/// soft-capping, and a tree row of more than 8 tokens. Runs on a Metal
/// device only (`SGLANG_RS_TEST_DEVICE=metal`).
#[test]
fn fused_metal_attention_matches_plain_attention() {
    let dev = crate::test_device();
    if !dev.is_metal() {
        return;
    }
    let mut base = ModelConfig::tiny(300);
    base.hidden_size = 256; // head_dim 64
    let mut window = base.clone();
    window.architectures = vec!["MistralForCausalLM".into()];
    window.sliding_window = Some(5);
    let mut capped = base.clone();
    capped.attn_logit_softcapping = Some(20.0);
    for (name, cfg) in [("causal", base), ("window", window), ("softcap", capped)] {
        let fused = Llama::random(&cfg, 9, &dev).unwrap();
        assert!(fused.fused_attention());
        let mut plain = Llama::random(&cfg, 9, &dev).unwrap();
        plain.set_fused_attention(false);
        let v = cfg.vocab_size;
        let run = |m: &Llama| -> Vec<f32> {
            let mut kv = m.new_kv_pool(64);
            let t = tokens(20);
            let slots: Vec<usize> = (0..40).collect();
            let row = |toks, start, logits, tree| RowInput {
                tokens: toks,
                start,
                kv_indices: &slots[..start + toks.len()],
                logits,
                tree,
            };
            let mut out = m
                .forward(&[row(&t[..12], 0, Logits::All, None)], &mut kv)
                .unwrap()
                .remove(0);
            for i in 12..16 {
                out.extend(
                    m.forward(&[row(&t[i..i + 1], i, Logits::Last, None)], &mut kv)
                        .unwrap()
                        .remove(0),
                );
            }
            let tree: Vec<u32> = (0..10).map(|i| 30 + i).collect();
            let parents: Vec<Option<usize>> = (0..10)
                .map(|i| if i == 0 { None } else { Some((i - 1) / 2) })
                .collect();
            out.extend(
                m.forward(&[row(&tree, 16, Logits::All, Some(&parents))], &mut kv)
                    .unwrap()
                    .remove(0),
            );
            out
        };
        let (a, b) = (run(&fused), run(&plain));
        assert_eq!(a.len(), (12 + 4 + 10) * v);
        let d = max_diff(&a, &b);
        assert!(d < 1e-4, "{name}: fused attention differs by {d}");
    }
}
