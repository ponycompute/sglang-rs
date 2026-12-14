use crate::*;

fn params(f: impl FnOnce(&mut SamplingParams)) -> SamplingParams {
    let mut p = SamplingParams::default();
    f(&mut p);
    p.normalize();
    p.verify(100).unwrap();
    p
}

fn histogram(logits: &[f32], p: &SamplingParams, n: usize) -> Vec<usize> {
    let mut rng = SplitMix64::new(7);
    let mut h = vec![0; logits.len()];
    for _ in 0..n {
        h[sample(logits, p, &mut rng, 0).token as usize] += 1;
    }
    h
}

#[test]
fn deserializes_sglang_json_and_normalizes() {
    let mut p: SamplingParams = serde_json::from_str(
        r#"{"temperature": 0, "max_new_tokens": 5, "stop": "\n", "logit_bias": {"3": -100}}"#,
    )
    .unwrap();
    p.normalize();
    assert!(p.is_greedy());
    assert_eq!(p.top_k, 1);
    assert_eq!(p.max_new_tokens, Some(5));
    assert_eq!(p.stop_strings(), vec!["\n".to_string()]);
    assert_eq!(p.logit_bias_ids(), vec![(3, -100.0)]);
    let d = params(|_| {});
    assert_eq!(d.top_k, TOP_K_ALL);
    assert!(!d.is_greedy());
}

#[test]
fn verify_rejects_bad_values() {
    type Edit = Box<dyn Fn(&mut SamplingParams)>;
    let bad: Vec<Edit> = vec![
        Box::new(|p| p.top_p = 0.0),
        Box::new(|p| p.min_p = 1.5),
        Box::new(|p| p.top_k = 0),
        Box::new(|p| p.frequency_penalty = 3.0),
        Box::new(|p| p.repetition_penalty = 0.0),
        Box::new(|p| p.temperature = f32::NAN),
        Box::new(|p| p.temperature = -1.0),
        Box::new(|p| {
            p.min_new_tokens = 10;
            p.max_new_tokens = Some(5)
        }),
        Box::new(|p| p.logit_bias = Some([("100".to_string(), 1.0)].into())),
        Box::new(|p| {
            p.regex = Some("a".into());
            p.json_schema = Some("{}".into())
        }),
    ];
    for f in bad {
        let mut p = SamplingParams::default();
        f(&mut p);
        p.normalize();
        assert!(p.verify(100).is_err(), "{p:?}");
    }
}

#[test]
fn greedy_takes_argmax_and_reports_logprobs() {
    let p = params(|p| p.temperature = 0.0);
    let logits = [1.0, 3.0, 2.0, 3.0];
    let mut rng = SplitMix64::new(1);
    let out = sample(&logits, &p, &mut rng, 2);
    assert_eq!(out.token, 1);
    let lp = log_softmax(&logits, 1.0);
    assert!((out.logprob - lp[1]).abs() < 1e-6);
    assert_eq!(
        out.top_logprobs.iter().map(|x| x.0).collect::<Vec<_>>(),
        vec![1, 3]
    );
    let total: f32 = lp.iter().map(|l| l.exp()).sum();
    assert!((total - 1.0).abs() < 1e-5);
}

#[test]
fn top_k_and_top_p_and_min_p_truncate() {
    // Probabilities about 0.64, 0.24, 0.09, 0.03.
    let logits = [3.0, 2.0, 1.0, 0.0];
    let h = histogram(&logits, &params(|p| p.top_k = 2), 4000);
    assert_eq!(h[2] + h[3], 0);
    assert!(h[0] > h[1] && h[1] > 0);

    let h = histogram(&logits, &params(|p| p.top_p = 0.5), 2000);
    assert_eq!(h[0], 2000, "0.64 alone covers top_p 0.5");

    let h = histogram(&logits, &params(|p| p.top_p = 0.8), 4000);
    assert_eq!(h[2] + h[3], 0);
    assert!(h[1] > 0);

    let h = histogram(&logits, &params(|p| p.min_p = 0.3), 4000);
    // 0.09 < 0.3 * 0.64, 0.24 >= 0.19.
    assert_eq!(h[2] + h[3], 0);
    assert!(h[1] > 0);
}

#[test]
fn temperature_matches_softmax_frequencies() {
    let logits = [1.0, 0.0];
    let p = params(|p| p.temperature = 0.5);
    let n = 20000;
    let h = histogram(&logits, &p, n);
    let expected = 1.0 / (1.0 + (-2.0f64).exp());
    let got = h[0] as f64 / n as f64;
    assert!((got - expected).abs() < 0.02, "{got} vs {expected}");
}

#[test]
fn seeded_sampling_is_reproducible() {
    let logits: Vec<f32> = (0..50).map(|i| (i as f32 * 0.37).sin()).collect();
    let p = params(|p| p.sampling_seed = Some(42));
    let run = || {
        let mut rng = SplitMix64::for_request(p.sampling_seed, 0);
        (0..20)
            .map(|_| sample(&logits, &p, &mut rng, 0).token)
            .collect::<Vec<_>>()
    };
    assert_eq!(run(), run());
}

#[test]
fn penalties_follow_sglang_formulas() {
    let mut st = PenaltyState::new();
    st.accumulate(1);
    st.accumulate(1);
    st.accumulate(2);
    let p = params(|p| {
        p.frequency_penalty = 0.5;
        p.presence_penalty = 0.25;
    });
    let mut logits = vec![1.0, 1.0, 1.0, 1.0];
    st.apply(&mut logits, &p, &[]);
    assert_eq!(logits, vec![1.0, 1.0 - 1.0 - 0.25, 1.0 - 0.5 - 0.25, 1.0]);

    let p = params(|p| p.repetition_penalty = 2.0);
    let mut logits = vec![1.0, 4.0, -4.0, 4.0];
    st.apply(&mut logits, &p, &[]);
    assert_eq!(logits, vec![1.0, 2.0, -8.0, 4.0]);

    st.remove(2);
    assert_eq!(st.count(2), 0);
    assert_eq!(st.generated(), 2);
}

#[test]
fn min_new_tokens_blocks_stop_tokens() {
    let p = params(|p| {
        p.min_new_tokens = 2;
        p.stop_token_ids = Some(vec![5]);
    });
    let stops = stop_tokens(&p, &[9]);
    assert_eq!(stops, vec![5, 9]);
    let mut st = PenaltyState::new();
    let mut logits = vec![0.0; 10];
    st.apply(&mut logits, &p, &stops);
    assert_eq!(logits[5], f32::NEG_INFINITY);
    assert_eq!(logits[9], f32::NEG_INFINITY);
    st.accumulate(0);
    st.accumulate(0);
    let mut logits = vec![0.0; 10];
    st.apply(&mut logits, &p, &stops);
    assert_eq!(logits[9], 0.0);
}

#[test]
fn logit_bias_and_finish_checks() {
    let p = params(|p| {
        p.logit_bias = Some([("2".to_string(), 10.0)].into());
        p.temperature = 0.0;
        p.max_new_tokens = Some(3);
        p.stop_token_ids = Some(vec![4]);
    });
    let mut logits = vec![1.0, 2.0, 0.0, 0.0, 0.0];
    apply_logit_bias(&mut logits, &p.logit_bias_ids());
    assert_eq!(sample(&logits, &p, &mut SplitMix64::new(0), 0).token, 2);

    let eos = [0];
    assert_eq!(
        check_finish(&p, 1, 0, &eos),
        Some(FinishReason::StopToken(0))
    );
    assert_eq!(
        check_finish(&p, 1, 4, &eos),
        Some(FinishReason::StopToken(4))
    );
    assert_eq!(check_finish(&p, 2, 1, &eos), None);
    assert_eq!(check_finish(&p, 3, 1, &eos), Some(FinishReason::Length(3)));
    let mut ignore = p.clone();
    ignore.ignore_eos = true;
    assert_eq!(check_finish(&ignore, 1, 0, &eos), None);
    assert_eq!(FinishReason::Length(3).openai(), "length");
}

#[test]
fn fully_masked_rows_do_not_panic() {
    let logits = [f32::NEG_INFINITY; 4];
    let p = params(|_| {});
    let out = sample(&logits, &p, &mut SplitMix64::new(0), 1);
    assert!(out.token < 4);
}

mod logit_processors {
    use crate::{tail_has_repeat, CustomLogitProcessor};
    use serde_json::{json, Map, Value};

    fn params(v: Value) -> Map<String, Value> {
        v.as_object().unwrap().clone()
    }

    fn masked(l: &[f32]) -> Vec<usize> {
        (0..l.len())
            .filter(|&i| l[i] == f32::NEG_INFINITY)
            .collect()
    }

    #[test]
    fn specs_parse_like_sglang_names() {
        let p = CustomLogitProcessor::from_spec("Qwen3ThinkingBudgetLogitProcessor").unwrap();
        assert_eq!(
            p,
            CustomLogitProcessor::ThinkingBudget {
                start: 151667,
                end: 151668,
                newline: 198
            }
        );
        assert_eq!(
            CustomLogitProcessor::from_spec(r#"{"name": "DisallowedTokensLogitsProcessor"}"#),
            Ok(CustomLogitProcessor::DisallowedTokens)
        );
        assert_eq!(
            CustomLogitProcessor::from_spec("sglang:uocr-page-guard"),
            Ok(CustomLogitProcessor::NoRepeatNGram)
        );
        let e = CustomLogitProcessor::from_spec(r#"{"callable": "80049500"}"#).unwrap_err();
        assert!(e.contains("pickled Python"), "{e}");
        assert!(CustomLogitProcessor::from_spec("Nope").is_err());
    }

    #[test]
    fn disallowed_tokens_and_thinking_budget() {
        let mut l = vec![0.0; 8];
        CustomLogitProcessor::DisallowedTokens.apply(
            &mut l,
            &params(json!({"token_ids": [1, 3, 99]})),
            &[],
            &[],
        );
        assert_eq!(masked(&l), vec![1, 3]);

        let p = CustomLogitProcessor::ThinkingBudget {
            start: 5,
            end: 6,
            newline: 7,
        };
        let budget = params(json!({"thinking_budget": 2}));
        // Only one token after the start: under budget.
        let mut l = vec![0.0; 8];
        p.apply(&mut l, &budget, &[1, 5], &[2]);
        assert!(masked(&l).is_empty());
        // Two tokens: force a newline first.
        p.apply(&mut l, &budget, &[1, 5], &[2, 3]);
        assert_eq!(masked(&l).len(), 7);
        assert_eq!(l[7], 0.0);
        // After the newline: force the end token.
        let mut l = vec![0.0; 8];
        p.apply(&mut l, &budget, &[1, 5], &[2, 3, 7]);
        assert_eq!(l[6], 0.0);
        // A closed block is left alone.
        let mut l = vec![0.0; 8];
        p.apply(&mut l, &budget, &[1, 5, 2, 6], &[2, 3, 4]);
        assert!(masked(&l).is_empty());
    }

    #[test]
    fn no_repeat_ngram_repeat_stop_and_page_guard() {
        let p = CustomLogitProcessor::NoRepeatNGram;
        // 3-grams in a window of 8: the output ends in [1, 2], and "1 2 3"
        // already occurred, so 3 is banned; 4 is whitelisted.
        let mut l = vec![0.0; 10];
        let ng = params(json!({"ngram_size": 3, "window_size": 8, "whitelist_token_ids": [4]}));
        p.apply(&mut l, &ng, &[1, 2, 3, 1, 2, 4], &[1, 2]);
        assert_eq!(masked(&l), vec![3]);

        assert!(tail_has_repeat(&[9, 1, 2, 1, 2, 1, 2], 1, 3, 3));
        assert!(!tail_has_repeat(&[9, 1, 2, 1, 2], 1, 3, 3));
        let mut l = vec![0.0; 10];
        let rep = params(json!({"rep_max_pattern_size": 3, "rep_min_count": 3, "eos_token_id": 0}));
        p.apply(&mut l, &rep, &[], &[9, 1, 2, 1, 2, 1, 2]);
        assert_eq!(l[0], 0.0);
        assert_eq!(masked(&l).len(), 9);

        // Two prompt pages (marker 8): EOS (0) is masked until the second
        // marker, then the marker is masked.
        let pg = params(json!({"page_token_id": 8, "eos_token_id": 0}));
        let prompt = [8, 1, 8, 2];
        let mut l = vec![0.0; 10];
        p.apply(&mut l, &pg, &prompt, &[8, 5]);
        assert_eq!(masked(&l), vec![0]);
        let mut l = vec![0.0; 10];
        p.apply(&mut l, &pg, &prompt, &[8, 5, 8, 6]);
        assert_eq!(masked(&l), vec![8]);
        // A third marker forces EOS.
        let mut l = vec![0.0; 10];
        p.apply(&mut l, &pg, &prompt, &[8, 5, 8, 6, 8]);
        assert_eq!(l[0], 0.0);
        assert_eq!(masked(&l).len(), 9);
    }
}

mod watermarking {
    use crate::watermark::*;
    use crate::{sample, sample_watermarked, SamplingParams, SplitMix64};
    use serde_json::json;

    const KEY: &str = "0xdeadbeefcafe1234";

    // Reference values from SGLang's `gumbel/detector.py`.
    #[test]
    fn hashes_match_sglang() {
        let k = parse_watermark_key(KEY).unwrap();
        let kb = parse_watermark_key("ffff000011112222").unwrap();
        assert_eq!(hash_context(&[1, 2, 3, 4]), 1145416960);
        assert_eq!(hash_context(&[]), 0);
        assert_eq!(hash_context(&[70000]), 135450728);
        assert_eq!(watermark_hash(k, 1145416960, 17), 1995846089);
        assert_eq!(watermark_hash(kb, 5, 0), 3808941336);
        assert_eq!(position_coin(k, kb, 12345), 1718132402);
        // Near one, log(u) stays negative instead of rounding to log(1).
        assert!(log_uniform(u32::MAX) < 0.0);
        assert!(log_uniform(0) < log_uniform(1 << 31));
    }

    #[test]
    fn detection_matches_sglang() {
        let k = parse_watermark_key(KEY).unwrap();
        let d = WatermarkDetector::new(k, None, 0.5, 3, 4096).unwrap();
        let r = d.detect_tokens(&[5, 6, 7, 5, 6, 7, 5, 6, 7, 9, 10, 11], &[1, 2, 3, 4]);
        assert_eq!(r.combined.num_contexts, 8);
        assert!((r.combined.score - 7.239978530534634).abs() < 1e-9);
        assert!((r.combined.p_value - 0.5630045156965655).abs() < 1e-9);
        assert!((r.combined.log_p_value + 0.5744676300991858).abs() < 1e-9);
        assert_eq!((r.tokens_examined, r.repeated_contexts), (12, 4));
        assert_eq!(r.skipped_initial_tokens, 0);

        let kb = parse_watermark_key("ffff000011112222").unwrap();
        let d = WatermarkDetector::new(k, Some(kb), 0.3, 2, 4096).unwrap();
        let r = d.detect_tokens(&[5, 6, 7, 8, 9, 10, 11, 12], &[]);
        assert_eq!(r.combined.num_contexts, 6);
        assert!((r.combined.score - 4.033601292023154).abs() < 1e-9);
        assert_eq!(r.key_a_partition.as_ref().unwrap().num_contexts, 1);
        assert_eq!(r.key_b_partition.as_ref().unwrap().num_contexts, 5);
        assert_eq!(r.skipped_initial_tokens, 2);
    }

    fn settings(window: usize) -> WatermarkSettings {
        let cfg = WatermarkServerConfig::load(&format!(
            r#"{{"key": "{KEY}", "context_window": {window}}}"#
        ))
        .unwrap();
        WatermarkServerConfig::resolve(
            Some(&cfg),
            Some(&WatermarkRequest {
                enabled: Some(true),
                ..Default::default()
            }),
        )
        .unwrap()
        .unwrap()
    }

    /// Generates `n` tokens from pseudo-random high-entropy logits.
    fn generate(n: usize, wm: Option<&mut Watermark>, seed: u64) -> Vec<u32> {
        let mut params = SamplingParams {
            temperature: 1.0,
            ..Default::default()
        };
        params.normalize();
        let mut rng = SplitMix64::new(seed);
        let mut logit_rng = SplitMix64::new(99);
        let mut hist = vec![1u32, 2, 3, 4];
        let mut wm = wm;
        for _ in 0..n {
            let logits: Vec<f32> = (0..64).map(|_| logit_rng.next_f64() as f32 * 2.0).collect();
            let o = match wm.as_deref_mut() {
                Some(w) => sample_watermarked(&logits, &params, &mut rng, 0, Some((w, &hist))),
                None => sample(&logits, &params, &mut rng, 0),
            };
            hist.push(o.token);
        }
        hist.split_off(4)
    }

    #[test]
    fn watermarked_text_is_detected_and_plain_text_is_not() {
        let s = settings(4);
        let mut w = Watermark::new(s.clone());
        let marked = generate(300, Some(&mut w), 7);
        let plain = generate(300, None, 7);
        let d = WatermarkDetector::new(s.key, None, 0.5, 4, 4096).unwrap();
        let hit = d.detect_tokens(&marked, &[1, 2, 3, 4]);
        let miss = d.detect_tokens(&plain, &[1, 2, 3, 4]);
        assert!(hit.combined.z_score > 4.0, "{:?}", hit.combined);
        assert!(hit.combined.p_value < 1e-4);
        assert!(miss.combined.z_score.abs() < 3.0, "{:?}", miss.combined);
        // The wrong key sees nothing.
        let other = WatermarkDetector::new(0x1234, None, 0.5, 4, 4096).unwrap();
        assert!(other.detect_tokens(&marked, &[1, 2, 3, 4]).combined.z_score < 3.0);
        assert_eq!(w.forced_contexts(), hit.combined.num_contexts);
    }

    #[test]
    fn gumbel_pick_keeps_the_distribution() {
        // Over many contexts the forced pick lands on each token with its
        // probability.
        let w = Watermark::new(settings(4));
        let probs = [(0usize, 0.5), (1, 0.3), (2, 0.2)];
        let mut counts = [0usize; 3];
        for c in 0..20000u32 {
            let t = w.select(hash_context(&[c]), &probs).unwrap();
            counts[t as usize] += 1;
        }
        for (i, &(_, p)) in probs.iter().enumerate() {
            let f = counts[i] as f64 / 20000.0;
            assert!((f - p).abs() < 0.015, "{counts:?}");
        }
    }

    #[test]
    fn repeated_contexts_gate_greedy_and_rollback() {
        let mut w = Watermark::new(settings(2));
        let hist = [9u32, 8, 7];
        let ctx = w.candidate(&hist).unwrap();
        assert_eq!(ctx, hash_context(&[8, 7]));
        w.commit(Some(ctx));
        // The same context is not forced twice.
        assert_eq!(w.candidate(&[1, 8, 7]), None);
        w.rollback(1);
        assert_eq!(w.candidate(&[1, 8, 7]), Some(ctx));
        // An empty context is never forced.
        assert_eq!(w.candidate(&[]), None);

        // Entropy gate: a peaked distribution is left alone.
        let mut gated = settings(2);
        gated.max_probability = 0.6;
        let g = Watermark::new(gated);
        assert_eq!(g.select(ctx, &[(0, 0.7), (1, 0.3)]), None);
        assert!(g.select(ctx, &[(0, 0.5), (1, 0.5)]).is_some());

        // Greedy rows sample normally and record nothing.
        let mut w = Watermark::new(settings(2));
        let params = SamplingParams {
            temperature: 0.0,
            ..Default::default()
        };
        let mut rng = SplitMix64::new(1);
        let o = sample_watermarked(
            &[0.0, 3.0, 1.0],
            &params,
            &mut rng,
            0,
            Some((&mut w, &hist)),
        );
        assert_eq!(o.token, 1);
        assert_eq!(w.forced_contexts(), 0);
    }

    #[test]
    fn server_config_and_request_resolution() {
        let bad = |s: &str| WatermarkServerConfig::load(s).unwrap_err();
        assert_eq!(
            bad(r#"{"nope": 1}"#),
            "watermark config contains unknown fields"
        );
        assert!(bad(r#"{"keys": [1]}"#).contains("not supported with --watermark-algorithm gumbel"));
        assert_eq!(
            bad(r#"{"context_window": 65}"#),
            "watermark config context_window must be an integer from 1 to 64"
        );
        assert_eq!(
            bad(r#"{"key_b": "ab"}"#),
            "watermark key_b requires a server key"
        );
        assert_eq!(
            bad(r#"{"key": "ab", "mixing_probability": 0.3}"#),
            "watermark mixing_probability requires key_b"
        );
        assert_eq!(
            bad(r#"{"default_enabled": true}"#),
            "watermark default_enabled and enforce_all require a server key"
        );
        assert_eq!(
            bad(r#"{"key": "xyz"}"#),
            "watermark key must contain only hex digits"
        );
        assert_eq!(
            bad(r#"{"key": "12345678901234567"}"#),
            "watermark key must contain 1 to 16 hex digits"
        );
        // Keys never show up in Debug output.
        let cfg = WatermarkServerConfig::load(r#"{"key": "abc"}"#).unwrap();
        assert!(!format!("{cfg:?}").contains("abc") && !format!("{cfg:?}").contains("2748"));

        let req = |v| WatermarkRequest::parse(&v).unwrap();
        let on = req(json!({"enabled": true}));
        let off = req(json!({"enabled": false}));
        let own = req(json!({"key": "0x10"}));
        let r = WatermarkServerConfig::resolve;
        // Disabled server.
        assert_eq!(r(None, None).unwrap(), None);
        assert_eq!(r(None, off.as_ref()).unwrap(), None);
        assert!(r(None, on.as_ref())
            .unwrap_err()
            .contains("--enable-watermark"));
        // No server key.
        let nokey = WatermarkServerConfig::default();
        assert!(r(Some(&nokey), on.as_ref())
            .unwrap_err()
            .contains("server default key"));
        assert_eq!(r(Some(&nokey), own.as_ref()).unwrap().unwrap().key, 0x10);
        // Server key, opt-in.
        assert_eq!(r(Some(&cfg), None).unwrap(), None);
        assert_eq!(r(Some(&cfg), on.as_ref()).unwrap().unwrap().key, 0xabc);
        // default_enabled and enforce_all.
        let de = WatermarkServerConfig::load(r#"{"key": "abc", "default_enabled": true}"#).unwrap();
        assert_eq!(r(Some(&de), None).unwrap().unwrap().key, 0xabc);
        assert_eq!(r(Some(&de), off.as_ref()).unwrap(), None);
        let ea = WatermarkServerConfig::load(r#"{"key": "abc", "enforce_all": true}"#).unwrap();
        assert!(r(Some(&ea), off.as_ref())
            .unwrap_err()
            .contains("enforce_all"));
        // Request errors.
        assert!(WatermarkRequest::parse(&json!({"foo": 1})).is_err());
        assert!(r(Some(&cfg), req(json!({})).as_ref()).is_err());
        assert!(r(
            Some(&cfg),
            req(json!({"enabled": false, "key": "1"})).as_ref()
        )
        .is_err());
        assert!(r(
            Some(&cfg),
            req(json!({"enabled": true, "context_window": 5})).as_ref()
        )
        .unwrap_err()
        .contains("cannot exceed"));
        assert!(WatermarkRequest::parse(&json!({"context_window": 0})).is_err());
    }
}
