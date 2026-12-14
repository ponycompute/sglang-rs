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
