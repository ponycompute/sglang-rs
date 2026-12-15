use super::*;
use sglang_model::ModelConfig;
use sglang_tokenizer::testing::test_tokenizer;

fn engine_with(cfg: impl FnOnce(&mut EngineConfig)) -> Engine {
    let tok = Arc::new(test_tokenizer());
    let mcfg = ModelConfig::tiny(tok.vocab_size());
    let model = Llama::random(&mcfg, 11, &sglang_model::test_device()).unwrap();
    let mut c = EngineConfig::new(512);
    c.scheduler.new_token_ratio = None;
    cfg(&mut c);
    Engine::new(model, tok, c).unwrap()
}

fn greedy(max: usize) -> SamplingParams {
    SamplingParams {
        temperature: 0.0,
        max_new_tokens: Some(max),
        ignore_eos: true,
        ..Default::default()
    }
}

fn req(engine: &Engine, prompt: &str, params: SamplingParams) -> GenerateRequest {
    GenerateRequest {
        input_ids: engine.tokenizer().encode(prompt, false).unwrap(),
        sampling_params: params,
        ..Default::default()
    }
}

const PROMPTS: [&str; 4] = [
    "hello world, the cat sat on the mat",
    "the the the hello",
    "abc abc abc abc abc",
    "hello world",
];

fn run(cfg: impl FnOnce(&mut EngineConfig), params: SamplingParams) -> Vec<Completion> {
    let mut e = engine_with(cfg);
    let reqs = PROMPTS.iter().map(|p| req(&e, p, params.clone())).collect();
    e.generate(reqs).unwrap()
}

fn ids(c: &[Completion]) -> Vec<Vec<u32>> {
    c.iter().map(|c| c.token_ids.clone()).collect()
}

#[test]
fn greedy_generation_is_deterministic_and_reports_length() {
    let a = run(|_| {}, greedy(12));
    let b = run(|_| {}, greedy(12));
    assert_eq!(ids(&a), ids(&b));
    for c in &a {
        assert_eq!(c.token_ids.len(), 12);
        assert_eq!(c.finish_reason, FinishReason::Length(12));
    }
}

#[test]
fn text_is_the_detokenized_output() {
    let mut e = engine_with(|_| {});
    let r = req(&e, "hello", greedy(10));
    let c = e.generate(vec![r]).unwrap().remove(0);
    let tok = test_tokenizer();
    assert_eq!(c.text, tok.decode(&c.token_ids, true).unwrap());
}

#[test]
fn overlap_gives_the_same_tokens() {
    let plain = run(|_| {}, greedy(10));
    let overlap = run(|c| c.overlap = true, greedy(10));
    assert_eq!(ids(&plain), ids(&overlap));
}

#[test]
fn chunked_prefill_and_mixed_chunk_give_the_same_tokens() {
    let plain = run(|_| {}, greedy(10));
    let chunked = run(
        |c| {
            c.scheduler.chunked_prefill_size = Some(5);
            c.scheduler.enable_mixed_chunk = true;
        },
        greedy(10),
    );
    assert_eq!(ids(&plain), ids(&chunked));
    let both = run(
        |c| {
            c.scheduler.chunked_prefill_size = Some(5);
            c.scheduler.enable_mixed_chunk = true;
            c.overlap = true;
        },
        greedy(10),
    );
    assert_eq!(ids(&plain), ids(&both));
}

#[test]
fn ngram_speculation_gives_the_same_greedy_tokens() {
    let plain = run(|_| {}, greedy(24));
    let mut e = engine_with(|c| c.speculative = Some(NgramConfig::default()));
    let reqs = PROMPTS.iter().map(|p| req(&e, p, greedy(24))).collect();
    let spec = e.generate(reqs).unwrap();
    assert_eq!(ids(&plain), ids(&spec));
    let s = e.stats();
    assert!(s.spec_drafts > 0, "{s:?}");
    // Fewer passes than tokens when drafts are accepted.
    assert!(s.spec_accepted <= s.spec_drafts);
    eprintln!("ngram stats: {s:?}");
}

fn draft_engine(draft_seed: u64, kv: usize) -> Engine {
    let tok = Arc::new(test_tokenizer());
    let mcfg = ModelConfig::tiny(tok.vocab_size());
    let model = Llama::random(&mcfg, 11, &sglang_model::test_device()).unwrap();
    let draft = Llama::random(&mcfg, draft_seed, &sglang_model::test_device()).unwrap();
    let mut c = EngineConfig::new(kv);
    c.scheduler.new_token_ratio = None;
    c.speculative = Some(NgramConfig::default());
    Engine::with_draft_model(model, Some(draft), tok, c).unwrap()
}

#[test]
fn draft_model_speculation_gives_the_same_greedy_tokens() {
    let plain = run(|_| {}, greedy(24));
    // The target as its own draft: every draft is accepted.
    let mut e = draft_engine(11, 512);
    let reqs = PROMPTS.iter().map(|p| req(&e, p, greedy(24))).collect();
    let spec = e.generate(reqs).unwrap();
    assert_eq!(ids(&plain), ids(&spec));
    let s = e.stats();
    assert!(s.spec_drafts > 0, "{s:?}");
    // The last step of each request may propose past max_new_tokens.
    assert!(
        s.spec_accepted * 10 >= s.spec_drafts * 7,
        "self-drafts should mostly be accepted: {s:?}"
    );
    // A different draft model: fewer acceptances, same tokens.
    let mut e = draft_engine(5, 512);
    let reqs = PROMPTS.iter().map(|p| req(&e, p, greedy(24))).collect();
    let spec = e.generate(reqs).unwrap();
    assert_eq!(ids(&plain), ids(&spec));
    let s2 = e.stats();
    assert!(s2.spec_accepted <= s2.spec_drafts);
    assert!(s2.spec_accepted < s.spec_accepted, "{s2:?} vs {s:?}");
}

#[test]
fn draft_model_speculation_keeps_seeded_sampling_valid() {
    let params = SamplingParams {
        temperature: 0.7,
        max_new_tokens: Some(16),
        ignore_eos: true,
        sampling_seed: Some(3),
        ..Default::default()
    };
    let mut e = draft_engine(5, 512);
    let reqs = PROMPTS.iter().map(|p| req(&e, p, params.clone())).collect();
    let out = e.generate(reqs).unwrap();
    for c in &out {
        assert_eq!(c.token_ids.len(), 16);
    }
}

#[test]
fn draft_model_with_another_vocabulary_is_refused() {
    let tok = Arc::new(test_tokenizer());
    let mcfg = ModelConfig::tiny(tok.vocab_size());
    let model = Llama::random(&mcfg, 11, &sglang_model::test_device()).unwrap();
    let draft = Llama::random(
        &ModelConfig::tiny(tok.vocab_size() + 8),
        1,
        &sglang_model::test_device(),
    )
    .unwrap();
    let mut c = EngineConfig::new(256);
    c.speculative = Some(NgramConfig::default());
    assert!(Engine::with_draft_model(model, Some(draft), tok, c).is_err());
}

#[test]
fn seeded_sampling_is_reproducible_across_loops() {
    let params = SamplingParams {
        temperature: 0.8,
        top_p: 0.9,
        top_k: 50,
        sampling_seed: Some(42),
        max_new_tokens: Some(10),
        ignore_eos: true,
        ..Default::default()
    };
    let a = run(|_| {}, params.clone());
    let b = run(|c| c.overlap = true, params.clone());
    assert_eq!(ids(&a), ids(&b));
    let greedy_ids = ids(&run(|_| {}, greedy(10)));
    assert_ne!(ids(&a), greedy_ids);
}

#[test]
fn retraction_under_memory_pressure_keeps_outputs() {
    // A pool too small for every request at once: requests are retracted
    // and re-prefilled, and still produce what they produce alone.
    let alone: Vec<Vec<u32>> = PROMPTS
        .iter()
        .map(|p| {
            let mut e = engine_with(|_| {});
            let r = req(&e, p, greedy(30));
            e.generate(vec![r]).unwrap().remove(0).token_ids
        })
        .collect();
    for overlap in [false, true] {
        let mut e = engine_with(|c| {
            c.scheduler.kv_capacity = 90;
            c.scheduler.new_token_ratio = Some(sglang_scheduler::NewTokenRatioConfig {
                init: 0.05,
                ..Default::default()
            });
            c.overlap = overlap;
        });
        let reqs = PROMPTS.iter().map(|p| req(&e, p, greedy(30))).collect();
        let got = e.generate(reqs).unwrap();
        assert!(
            e.stats().retractions > 0,
            "overlap {overlap}: {:?}",
            e.stats()
        );
        assert_eq!(ids(&got), alone, "overlap {overlap}");
    }
}

#[test]
fn regex_constraint_is_followed() {
    for overlap in [false, true] {
        let mut e = engine_with(|c| c.overlap = overlap);
        let params = SamplingParams {
            temperature: 1.0,
            sampling_seed: Some(3),
            max_new_tokens: Some(40),
            regex: Some("(yes|no), [0-9]{2,3}".into()),
            ..Default::default()
        };
        let r = req(&e, "answer:", params);
        let c = e.generate(vec![r]).unwrap().remove(0);
        let re = regex_lite(&c.text);
        assert!(re, "{:?}", c.text);
        assert!(
            matches!(c.finish_reason, FinishReason::StopToken(_)),
            "{:?}",
            c.finish_reason
        );
    }
}

fn regex_lite(s: &str) -> bool {
    let Some((word, num)) = s.split_once(", ") else {
        return false;
    };
    (word == "yes" || word == "no")
        && (2..=3).contains(&num.len())
        && num.bytes().all(|b| b.is_ascii_digit())
}

#[test]
fn json_schema_constraint_gives_valid_json() {
    let mut e = engine_with(|_| {});
    let schema = r#"{"type":"object","properties":{"name":{"type":"string","maxLength":6},"ok":{"type":"boolean"}},"required":["name","ok"],"additionalProperties":false}"#;
    let params = SamplingParams {
        sampling_seed: Some(9),
        max_new_tokens: Some(300),
        json_schema: Some(schema.into()),
        ..Default::default()
    };
    let r = req(&e, "json:", params);
    let c = e.generate(vec![r]).unwrap().remove(0);
    assert!(
        matches!(c.finish_reason, FinishReason::StopToken(_)),
        "{c:?}"
    );
    let v: serde_json::Value = serde_json::from_str(&c.text).expect(&c.text);
    assert!(
        v["name"].as_str().unwrap().chars().count() <= 6,
        "{}",
        c.text
    );
    assert!(v["ok"].is_boolean(), "{}", c.text);
}

#[test]
fn choice_constraint_picks_one_choice() {
    let mut e = engine_with(|_| {});
    let choices = vec!["red".to_string(), "green".into(), "blue".into()];
    let mut r = req(
        &e,
        "color:",
        SamplingParams {
            sampling_seed: Some(1),
            ..Default::default()
        },
    );
    r.constraint = Some(GrammarSpec::Choice(choices.clone()));
    let c = e.generate(vec![r]).unwrap().remove(0);
    assert!(choices.contains(&c.text), "{:?}", c.text);
}

#[test]
fn stop_string_cuts_the_output() {
    let mut e = engine_with(|_| {});
    let full = e
        .generate(vec![req(&e, "hello world", greedy(20))])
        .unwrap()
        .remove(0);
    // Stop on a piece from the middle of the greedy text.
    let chars: Vec<char> = full.text.chars().collect();
    assert!(chars.len() >= 8, "{:?}", full.text);
    let stop: String = chars[4..6].iter().collect();
    let expected_prefix = &full.text[..full.text.find(&stop).unwrap()];
    for no_stop_trim in [false, true] {
        let params = SamplingParams {
            stop: Some(sglang_sampling::OneOrMany::One(stop.clone())),
            no_stop_trim,
            ..greedy(20)
        };
        let mut e = engine_with(|_| {});
        let r = req(&e, "hello world", params);
        let c = e.generate(vec![r]).unwrap().remove(0);
        assert_eq!(c.finish_reason, FinishReason::StopString(stop.clone()));
        if no_stop_trim {
            assert_eq!(c.text, format!("{expected_prefix}{stop}"));
        } else {
            assert_eq!(c.text, expected_prefix);
        }
    }
}

#[test]
fn streamed_text_never_shows_a_stop_string() {
    let mut e = engine_with(|_| {});
    let full = e
        .generate(vec![req(&e, "abc abc", greedy(20))])
        .unwrap()
        .remove(0);
    let chars: Vec<char> = full.text.chars().collect();
    let stop: String = chars[5..8].iter().collect();
    let params = SamplingParams {
        stop: Some(sglang_sampling::OneOrMany::One(stop.clone())),
        ..greedy(20)
    };
    let mut e = engine_with(|_| {});
    let rid = e.add_request(req(&e, "abc abc", params)).unwrap();
    let mut streamed = String::new();
    while e.has_work() {
        for o in e.step().unwrap() {
            assert_eq!(o.rid, rid);
            streamed.push_str(&o.text);
            assert!(!streamed.contains(&stop), "{streamed:?}");
        }
    }
    assert_eq!(streamed, &full.text[..full.text.find(&stop).unwrap()]);
}

#[test]
fn stop_regex_cuts_and_streams_without_the_match() {
    let mut e = engine_with(|_| {});
    let full = e
        .generate(vec![req(&e, "abc abc", greedy(20))])
        .unwrap()
        .remove(0);
    let chars: Vec<char> = full.text.chars().collect();
    assert!(chars.len() >= 8, "{:?}", full.text);
    // Two literal characters around a wildcard, taken from the greedy text.
    let pattern = format!(
        "{}.{}",
        regex::escape(&chars[5].to_string()),
        regex::escape(&chars[7].to_string())
    );
    let m = regex::Regex::new(&pattern)
        .unwrap()
        .find(&full.text)
        .unwrap();
    for no_stop_trim in [false, true] {
        let params = SamplingParams {
            stop_regex: Some(sglang_sampling::OneOrMany::One(pattern.clone())),
            no_stop_trim,
            ..greedy(20)
        };
        let mut e = engine_with(|_| {});
        let rid = e.add_request(req(&e, "abc abc", params)).unwrap();
        let mut streamed = String::new();
        let mut finish = None;
        while e.has_work() {
            for o in e.step().unwrap() {
                assert_eq!(o.rid, rid);
                streamed.push_str(&o.text);
                if !no_stop_trim {
                    assert!(!streamed.contains(m.as_str()), "{streamed:?}");
                }
                if o.finish_reason.is_some() {
                    finish = o.finish_reason;
                }
            }
        }
        assert_eq!(finish, Some(FinishReason::StopRegex(pattern.clone())));
        let end = if no_stop_trim { m.end() } else { m.start() };
        assert_eq!(streamed, &full.text[..end]);
    }
}

#[test]
fn bad_stop_regex_is_refused() {
    let mut e = engine_with(|_| {});
    for p in [r"(?=a)b", r"(a)\1", "("] {
        let params = SamplingParams {
            stop_regex: Some(sglang_sampling::OneOrMany::One(p.into())),
            ..greedy(4)
        };
        let r = req(&e, "hello", params);
        assert!(
            matches!(e.add_request(r), Err(EngineError::InvalidRequest(_))),
            "{p}"
        );
    }
}

#[test]
fn eos_stops_and_is_trimmed() {
    // A large bias on EOS makes it the first token.
    let mut e = engine_with(|_| {});
    let eos = e.eos_token_ids()[0];
    let mut bias = std::collections::HashMap::new();
    bias.insert(eos.to_string(), 1000.0);
    let params = SamplingParams {
        temperature: 0.0,
        logit_bias: Some(bias.clone()),
        ..Default::default()
    };
    let c = e.generate(vec![req(&e, "hi", params)]).unwrap().remove(0);
    assert_eq!(c.finish_reason, FinishReason::StopToken(eos));
    assert_eq!(c.token_ids, vec![eos]);
    assert_eq!(c.text, "");
    // min_new_tokens holds EOS back.
    let params = SamplingParams {
        temperature: 0.0,
        logit_bias: Some(bias),
        min_new_tokens: 3,
        ..Default::default()
    };
    let c = e.generate(vec![req(&e, "hi", params)]).unwrap().remove(0);
    assert_eq!(c.token_ids.len(), 4);
}

#[test]
fn logprobs_are_returned() {
    let mut e = engine_with(|_| {});
    let mut r = req(&e, "hello", greedy(5));
    r.return_logprob = true;
    r.top_logprobs_num = 3;
    let c = e.generate(vec![r]).unwrap().remove(0);
    assert_eq!(c.logprobs.len(), 5);
    for (lp, &t) in c.logprobs.iter().zip(&c.token_ids) {
        assert_eq!(lp.token, t);
        assert!(lp.logprob <= 0.0);
        assert_eq!(lp.top_logprobs.len(), 3);
        // Greedy: the chosen token is the most likely one.
        assert_eq!(lp.top_logprobs[0].0, t);
    }
}

#[test]
fn prefix_cache_is_reported() {
    let mut e = engine_with(|_| {});
    let a = req(&e, "the cat sat on the mat and then", greedy(4));
    let b = req(&e, "the cat sat on the mat and then it slept", greedy(4));
    let first = e.generate(vec![a]).unwrap().remove(0);
    assert_eq!(first.cached_tokens, 0);
    let second = e.generate(vec![b]).unwrap().remove(0);
    assert!(second.cached_tokens > 0, "{second:?}");
    assert!(e.stats().cached_tokens > 0);
}

#[test]
fn abort_ends_a_request() {
    let mut e = engine_with(|_| {});
    let rid = e.add_request(req(&e, "hello", greedy(50))).unwrap();
    e.step().unwrap();
    let out = e.abort(rid).unwrap();
    assert!(matches!(out.finish_reason, Some(FinishReason::Abort(_))));
    assert!(!e.has_work());
    assert!(e.abort(rid).is_none());
}

#[test]
fn bad_requests_are_refused() {
    let mut e = engine_with(|c| c.context_length = Some(16));
    assert!(e.add_request(GenerateRequest::default()).is_err());
    let long = req(
        &e,
        "this prompt is much longer than sixteen tokens",
        greedy(1),
    );
    assert!(e.add_request(long).is_err());
    let bad = SamplingParams {
        top_p: 2.0,
        ..Default::default()
    };
    assert!(e.add_request(req(&e, "hi", bad)).is_err());
    let grammar = SamplingParams {
        regex: Some("(".into()),
        ..Default::default()
    };
    assert!(e.add_request(req(&e, "hi", grammar)).is_err());
    // Output is clipped to the context window.
    let r = req(
        &e,
        "hello",
        SamplingParams {
            max_new_tokens: None,
            ..greedy(1)
        },
    );
    let n = r.input_ids.len();
    let c = e.generate(vec![r]).unwrap().remove(0);
    assert_eq!(c.token_ids.len(), 16 - n);
}

#[test]
fn speculation_refuses_overlap() {
    let tok = Arc::new(test_tokenizer());
    let model = Llama::random(
        &ModelConfig::tiny(tok.vocab_size()),
        1,
        &sglang_model::test_device(),
    )
    .unwrap();
    let mut c = EngineConfig::new(64);
    c.overlap = true;
    c.speculative = Some(NgramConfig::default());
    assert!(Engine::new(model, tok, c).is_err());
}

/// Prompt logprobs straight from the model: position q scores token q + 1.
fn reference_prompt_logprobs(prompt: &[u32]) -> Vec<f32> {
    let tok = test_tokenizer();
    let mcfg = ModelConfig::tiny(tok.vocab_size());
    let model = Llama::random(&mcfg, 11, &sglang_model::test_device()).unwrap();
    let mut kv = model.new_kv_pool(64);
    let slots: Vec<usize> = (0..prompt.len()).collect();
    let rows = [sglang_model::RowInput {
        tokens: prompt,
        start: 0,
        kv_indices: &slots,
        logits: sglang_model::Logits::All,
        tree: None,
    }];
    let l = model.forward(&rows, &mut kv).unwrap().remove(0);
    let v = mcfg.vocab_size;
    (0..prompt.len() - 1)
        .map(|q| sglang_sampling::log_softmax(&l[q * v..(q + 1) * v], 1.0)[prompt[q + 1] as usize])
        .collect()
}

#[test]
fn prompt_logprobs_match_the_model_with_chunks_overlap_and_cache() {
    let prompt = "hello world, the cat sat on the mat";
    let ids = test_tokenizer().encode(prompt, false).unwrap();
    let expect = reference_prompt_logprobs(&ids);
    let lp_req = |e: &Engine, start: usize| GenerateRequest {
        return_logprob: true,
        top_logprobs_num: 3,
        logprob_start_len: Some(start),
        ..req(e, prompt, greedy(3))
    };
    let configs: [fn(&mut EngineConfig); 3] = [
        |_| {},
        |c| c.scheduler.chunked_prefill_size = Some(5),
        |c| {
            c.scheduler.chunked_prefill_size = Some(4);
            c.overlap = true;
        },
    ];
    for cfg in configs {
        let mut e = engine_with(cfg);
        // Fill the prefix cache first; prompt logprobs must still cover
        // every position.
        e.generate(vec![req(&e, prompt, greedy(3))]).unwrap();
        let c = e.generate(vec![lp_req(&e, 0)]).unwrap().remove(0);
        assert_eq!(c.input_logprobs.len(), ids.len());
        assert_eq!(c.input_logprobs[0].logprob, None);
        for (i, p) in c.input_logprobs.iter().enumerate() {
            assert_eq!(p.token, ids[i]);
            if i > 0 {
                let got = p.logprob.unwrap();
                assert!(
                    (got - expect[i - 1]).abs() < 1e-4,
                    "{i}: {got} vs {}",
                    expect[i - 1]
                );
                assert_eq!(p.top_logprobs.len(), 3);
                assert!(p.top_logprobs[0].1 >= got - 1e-6);
            }
        }
        assert_eq!(c.logprobs.len(), 3);

        // From position 4: four fewer entries, and the cache serves at most 4.
        let c = e.generate(vec![lp_req(&e, 4)]).unwrap().remove(0);
        assert_eq!(c.input_logprobs.len(), ids.len() - 4);
        assert_eq!(c.input_logprobs[0].logprob, None);
        assert!((c.input_logprobs[1].logprob.unwrap() - expect[4]).abs() < 1e-4);
        assert!(c.cached_tokens <= 4, "{}", c.cached_tokens);
    }

    let mut e = engine_with(|_| {});
    let bad = lp_req(&e, ids.len());
    assert!(matches!(
        e.add_request(bad),
        Err(EngineError::InvalidRequest(_))
    ));
}

fn reference_hidden(prompt: &[u32]) -> Vec<Vec<f32>> {
    let tok = test_tokenizer();
    let mcfg = ModelConfig::tiny(tok.vocab_size());
    let model = Llama::random(&mcfg, 11, &sglang_model::test_device()).unwrap();
    let mut kv = model.new_kv_pool(64);
    let slots: Vec<usize> = (0..prompt.len()).collect();
    let rows = [sglang_model::RowInput {
        tokens: prompt,
        start: 0,
        kv_indices: &slots,
        logits: sglang_model::Logits::HiddenAll,
        tree: None,
    }];
    let h = model.forward(&rows, &mut kv).unwrap().remove(0);
    h.chunks_exact(mcfg.hidden_size)
        .map(|r| r.to_vec())
        .collect()
}

fn assert_close(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() < 1e-4, "{what} [{i}]: {x} vs {y}");
    }
}

#[test]
fn embeddings_match_the_model_with_chunks_overlap_cache_and_retraction() {
    let prompt = "hello world, the cat sat on the mat";
    let ids = test_tokenizer().encode(prompt, false).unwrap();
    let hidden = reference_hidden(&ids);
    let dim = hidden[0].len();
    let mean: Vec<f32> = (0..dim)
        .map(|j| hidden.iter().map(|r| r[j]).sum::<f32>() / hidden.len() as f32)
        .collect();
    let expect = |p: Pooling| match p {
        Pooling::Last => hidden.last().unwrap().clone(),
        Pooling::Cls => hidden[0].clone(),
        Pooling::Mean => mean.clone(),
    };
    let configs: [fn(&mut EngineConfig); 3] = [
        |_| {},
        |c| c.scheduler.chunked_prefill_size = Some(5),
        |c| {
            c.scheduler.chunked_prefill_size = Some(4);
            c.overlap = true;
        },
    ];
    for (k, cfg) in configs.into_iter().enumerate() {
        let mut e = engine_with(cfg);
        // Fill the prefix cache first, and run generation alongside.
        e.generate(vec![req(&e, prompt, greedy(3))]).unwrap();
        for p in [Pooling::Last, Pooling::Mean, Pooling::Cls] {
            let r = GenerateRequest {
                embed: Some(p),
                ..req(&e, prompt, greedy(5))
            };
            let mut reqs = vec![r];
            reqs.push(req(&e, "the the the hello", greedy(6)));
            let got = e.generate(reqs).unwrap();
            let c = &got[0];
            assert!(c.token_ids.is_empty());
            assert_eq!(c.prompt_tokens, ids.len());
            assert_close(
                c.embedding.as_ref().unwrap(),
                &expect(p),
                &format!("{k} {p:?}"),
            );
            assert_eq!(got[1].token_ids.len(), 6);
            assert!(got[1].embedding.is_none());
        }
        assert_eq!(e.num_unfinished(), 0);
    }

    // Many embedding requests in a small pool, with generation pushing
    // them out: each still gets its own embedding.
    for overlap in [false, true] {
        let mut e = engine_with(|c| {
            c.scheduler.kv_capacity = 90;
            c.scheduler.chunked_prefill_size = Some(8);
            c.scheduler.new_token_ratio = Some(sglang_scheduler::NewTokenRatioConfig {
                init: 0.05,
                ..Default::default()
            });
            c.overlap = overlap;
        });
        let mut reqs: Vec<GenerateRequest> =
            PROMPTS.iter().map(|p| req(&e, p, greedy(30))).collect();
        for p in [Pooling::Mean, Pooling::Last, Pooling::Cls] {
            reqs.push(GenerateRequest {
                embed: Some(p),
                ..req(&e, prompt, greedy(1))
            });
        }
        let got = e.generate(reqs).unwrap();
        for (c, p) in got[4..]
            .iter()
            .zip([Pooling::Mean, Pooling::Last, Pooling::Cls])
        {
            assert_close(
                c.embedding.as_ref().unwrap(),
                &expect(p),
                &format!("pressure overlap {overlap} {p:?}"),
            );
        }
    }
}

#[test]
fn custom_logit_processors_edit_the_logits() {
    let mut e = engine_with(|_| {});
    let base = e.generate(vec![req(&e, PROMPTS[0], greedy(6))]).unwrap();
    let banned: Vec<u32> = base[0].token_ids.clone();

    // Ban every token the greedy run produced: none of them can appear.
    let mut p = greedy(6);
    p.custom_params = Some(
        serde_json::json!({ "token_ids": banned })
            .as_object()
            .unwrap()
            .clone(),
    );
    let mut r = req(&e, PROMPTS[0], p);
    r.custom_logit_processor = Some(CustomLogitProcessor::DisallowedTokens);
    let out = e.generate(vec![r]).unwrap();
    assert!(out[0].token_ids.iter().all(|t| !banned.contains(t)));

    // A thinking budget of 2 after an open block forces newline, then end.
    let (start, end, newline) = (5, 6, 7);
    let mut p = greedy(4);
    p.custom_params = Some(
        serde_json::json!({ "thinking_budget": 2 })
            .as_object()
            .unwrap()
            .clone(),
    );
    let mut r = GenerateRequest {
        input_ids: vec![9, 10, start, 11, 12],
        sampling_params: p,
        ..Default::default()
    };
    r.custom_logit_processor = Some(CustomLogitProcessor::ThinkingBudget {
        start,
        end,
        newline,
    });
    let out = e.generate(vec![r]).unwrap();
    assert_eq!(out[0].token_ids[..2], [newline, end]);
}

#[test]
fn deterministic_inference_is_batch_and_chunk_invariant() {
    let mut p = greedy(8);
    p.sampling_seed = Some(3);
    let lps = |c: &Completion| -> Vec<f32> { c.logprobs.iter().map(|l| l.logprob).collect() };
    let mut alone_engine = engine_with(|c| c.deterministic_inference = true);
    let mut r = req(&alone_engine, PROMPTS[0], p.clone());
    r.return_logprob = true;
    let alone = alone_engine.generate(vec![r.clone()]).unwrap();

    // In a batch of four, with the prompt prefilled in chunks of 3.
    let mut e = engine_with(|c| {
        c.deterministic_inference = true;
        c.scheduler.chunked_prefill_size = Some(3);
    });
    let mut reqs: Vec<_> = PROMPTS.iter().map(|q| req(&e, q, p.clone())).collect();
    reqs[2] = r;
    let batch = e.generate(reqs).unwrap();
    assert_eq!(alone[0].token_ids, batch[2].token_ids);
    // Bitwise equal, not just close.
    assert_eq!(lps(&alone[0]), lps(&batch[2]));
}

#[test]
fn watermarking_survives_overlap_and_ngram_speculation() {
    let settings = sglang_sampling::WatermarkServerConfig::resolve(
        Some(&sglang_sampling::WatermarkServerConfig::load(r#"{"key": "5eed"}"#).unwrap()),
        Some(&sglang_sampling::WatermarkRequest {
            enabled: Some(true),
            ..Default::default()
        }),
    )
    .unwrap()
    .unwrap();
    let params = SamplingParams {
        temperature: 1.0,
        sampling_seed: Some(9),
        max_new_tokens: Some(40),
        ignore_eos: true,
        ..Default::default()
    };
    let gen = |cfg: &dyn Fn(&mut EngineConfig), wm: bool| -> Vec<Vec<u32>> {
        let mut e = engine_with(|c| cfg(c));
        let reqs = PROMPTS
            .iter()
            .map(|p| {
                let mut r = req(&e, p, params.clone());
                r.watermark = wm.then(|| settings.clone());
                r
            })
            .collect();
        ids(&e.generate(reqs).unwrap())
    };
    let plain = gen(&|_| {}, false);
    let marked = gen(&|_| {}, true);
    assert_ne!(plain, marked);
    assert_eq!(marked, gen(&|c| c.overlap = true, true));
    assert_eq!(
        marked,
        gen(&|c| c.speculative = Some(NgramConfig::default()), true)
    );
}

fn lora_engine(cfg: impl FnOnce(&mut EngineConfig)) -> (Engine, std::path::PathBuf) {
    let dir = std::env::temp_dir().join(format!(
        "sglang-rs-engine-lora-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let mcfg = ModelConfig::tiny(test_tokenizer().vocab_size());
    sglang_model::write_random_adapter(&dir.join("a"), &mcfg, 4, 8.0, 1).unwrap();
    sglang_model::write_random_adapter(&dir.join("b"), &mcfg, 2, 4.0, 2).unwrap();
    let e = engine_with(|c| {
        c.lora.enabled = true;
        c.scheduler.max_loras_per_batch = Some(8);
        cfg(c)
    });
    (e, dir)
}

fn with_lora(mut r: GenerateRequest, name: Option<&str>) -> GenerateRequest {
    r.lora_path = name.map(str::to_string);
    r
}

#[test]
fn lora_requests_batch_with_base_requests() {
    let solo = |name: Option<&str>, cfg: fn(&mut EngineConfig)| {
        let (mut e, dir) = lora_engine(cfg);
        e.load_lora("a", dir.join("a").to_str().unwrap(), false)
            .unwrap();
        e.load_lora("b", dir.join("b").to_str().unwrap(), true)
            .unwrap();
        let r = with_lora(req(&e, PROMPTS[0], greedy(10)), name);
        e.generate(vec![r]).unwrap().remove(0).token_ids
    };
    let base = solo(None, |_| {});
    let a = solo(Some("a"), |_| {});
    let b = solo(Some("b"), |_| {});
    assert_ne!(base, a);
    assert_ne!(a, b);

    for cfg in [
        (|_: &mut EngineConfig| {}) as fn(&mut EngineConfig),
        |c| c.overlap = true,
        |c| c.scheduler.chunked_prefill_size = Some(4),
        // One adapter per batch: the requests run one group at a time.
        |c| c.scheduler.max_loras_per_batch = Some(1),
    ] {
        let (mut e, dir) = lora_engine(cfg);
        e.load_lora("a", dir.join("a").to_str().unwrap(), false)
            .unwrap();
        e.load_lora("b", dir.join("b").to_str().unwrap(), false)
            .unwrap();
        let reqs = vec![
            with_lora(req(&e, PROMPTS[0], greedy(10)), Some("a")),
            with_lora(req(&e, PROMPTS[0], greedy(10)), None),
            with_lora(req(&e, PROMPTS[0], greedy(10)), Some("b")),
            with_lora(req(&e, PROMPTS[0], greedy(10)), Some("a")),
        ];
        let out = ids(&e.generate(reqs).unwrap());
        assert_eq!(out, vec![a.clone(), base.clone(), b.clone(), a.clone()]);
        let _ = std::fs::remove_dir_all(dir);
    }
}

#[test]
fn lora_prefixes_are_cached_per_adapter() {
    let (mut e, dir) = lora_engine(|_| {});
    e.load_lora("a", dir.join("a").to_str().unwrap(), false)
        .unwrap();
    let p = "the cat sat on the mat and then";
    let first = e.generate(vec![req(&e, p, greedy(2))]).unwrap().remove(0);
    assert_eq!(first.cached_tokens, 0);
    let other = e
        .generate(vec![with_lora(req(&e, p, greedy(2)), Some("a"))])
        .unwrap()
        .remove(0);
    assert_eq!(other.cached_tokens, 0, "the base model's KV is not reused");
    let again = e
        .generate(vec![with_lora(req(&e, p, greedy(2)), Some("a"))])
        .unwrap()
        .remove(0);
    assert!(again.cached_tokens > 0);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn lora_adapters_load_and_unload() {
    let (mut e, dir) = lora_engine(|_| {});
    let a = dir.join("a").to_str().unwrap().to_string();
    let b = dir.join("b").to_str().unwrap().to_string();
    let err = |r: Result<(), EngineError>| r.unwrap_err().to_string();
    let missing = e.add_request(with_lora(req(&e, "hi", greedy(1)), Some("a")));
    assert!(missing
        .unwrap_err()
        .to_string()
        .contains("never been loaded"));
    e.load_lora("a", &a, false).unwrap();
    assert!(err(e.load_lora("a", &b, false)).contains("already loaded"));
    assert!(err(e.load_lora("a2", &a, false)).contains("already loaded with name: a"));
    assert!(err(e.load_lora("c", "/nonexistent", false)).contains("Failed to load LoRA adapter"));

    let want = e
        .generate(vec![with_lora(req(&e, PROMPTS[1], greedy(8)), Some("a"))])
        .unwrap()
        .remove(0)
        .token_ids;
    // Unloading while a request runs on it: the request finishes with it.
    let rid = e
        .add_request(with_lora(req(&e, PROMPTS[1], greedy(8)), Some("a")))
        .unwrap();
    let mut got: Vec<u32> = e
        .step()
        .unwrap()
        .into_iter()
        .flat_map(|o| o.token_ids)
        .collect();
    e.unload_lora("a").unwrap();
    assert!(e.loaded_loras().is_empty());
    assert!(e
        .add_request(with_lora(req(&e, "hi", greedy(1)), Some("a")))
        .is_err());
    while e.has_work() {
        for o in e.step().unwrap() {
            assert_eq!(o.rid, rid);
            got.extend(o.token_ids);
        }
    }
    assert_eq!(got, want);
    assert!(err(e.unload_lora("a")).contains("does not exist"));
    // The name can be loaded again, with other weights.
    e.load_lora("a", &b, false).unwrap();
    let names: Vec<String> = e.loaded_loras().into_iter().map(|l| l.name).collect();
    assert_eq!(names, vec!["a"]);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn lora_limits_and_disabled_lora() {
    let mut e = engine_with(|_| {});
    let r = with_lora(req(&e, "hi", greedy(1)), Some("x"));
    assert!(e
        .add_request(r)
        .unwrap_err()
        .to_string()
        .contains("LoRA is not enabled"));

    let (mut e, dir) = lora_engine(|c| {
        c.lora.max_loaded_loras = Some(1);
        c.lora.max_lora_rank = Some(2);
    });
    let a = dir.join("a").to_str().unwrap().to_string();
    let b = dir.join("b").to_str().unwrap().to_string();
    assert!(e
        .load_lora("a", &a, false)
        .unwrap_err()
        .to_string()
        .contains("--max-lora-rank"));
    e.load_lora("b", &b, false).unwrap();
    assert!(e
        .load_lora("b2", &a, false)
        .unwrap_err()
        .to_string()
        .contains("--max-loaded-loras"));

    let (mut e, _) = lora_engine(|c| c.lora.target_modules = Some(vec!["qkv_proj".into()]));
    assert!(e
        .load_lora("b", &b, false)
        .unwrap_err()
        .to_string()
        .contains("o_proj, which is not in --lora-target-modules"));
    let bad = EngineConfig {
        lora: LoraConfig {
            enabled: true,
            target_modules: Some(vec!["lm_head".into()]),
            ..Default::default()
        },
        ..EngineConfig::new(64)
    };
    let tok = Arc::new(test_tokenizer());
    let m = Llama::random(
        &ModelConfig::tiny(tok.vocab_size()),
        1,
        &sglang_model::test_device(),
    )
    .unwrap();
    assert!(Engine::new(m, tok, bad).is_err());
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn classification_models_score_the_last_token_and_refuse_generation() {
    let tok = Arc::new(test_tokenizer());
    let mut mcfg = ModelConfig::tiny(tok.vocab_size());
    mcfg.architectures = vec!["LlamaForSequenceClassification".into()];
    mcfg.num_labels = Some(4);
    let reference = Llama::random(&mcfg, 11, &sglang_model::test_device()).unwrap();
    let prompt = "hello world, the cat sat on the mat";
    let ids = tok.encode(prompt, false).unwrap();
    let mut kv = reference.new_kv_pool(64);
    let slots: Vec<usize> = (0..ids.len()).collect();
    let want = reference
        .forward(
            &[sglang_model::RowInput {
                tokens: &ids,
                start: 0,
                kv_indices: &slots,
                logits: sglang_model::Logits::HiddenLast,
                tree: None,
            }],
            &mut kv,
        )
        .unwrap()
        .remove(0);
    assert_eq!(want.len(), 4);
    for chunk in [None, Some(4)] {
        let mut c = EngineConfig::new(512);
        c.scheduler.chunked_prefill_size = chunk;
        let mut e = Engine::new(
            Llama::random(&mcfg, 11, &sglang_model::test_device()).unwrap(),
            tok.clone(),
            c,
        )
        .unwrap();
        assert!(e.is_classifier());
        // Whatever pooling is asked for, the head reads the last token.
        let r = GenerateRequest {
            embed: Some(Pooling::Mean),
            ..req(&e, prompt, greedy(1))
        };
        let got = e.generate(vec![r]).unwrap();
        assert_close(got[0].embedding.as_ref().unwrap(), &want, "classifier");
        assert!(matches!(
            e.add_request(req(&e, prompt, greedy(3))),
            Err(EngineError::InvalidRequest(_))
        ));
    }
}

#[test]
fn hicache_reuses_evicted_prefixes_with_the_same_tokens() {
    let a = "the cat sat on the mat and then the dog sat on the log and slept";
    let b = "abc abc abc hello world hello world abc abc abc hello world again";
    let a2 = "the cat sat on the mat and then the dog sat on the log and woke up";
    for overlap in [false, true] {
        // A fresh engine with room for everything is the reference.
        let mut fresh = engine_with(|c| c.overlap = overlap);
        let want = fresh.generate(vec![req(&fresh, a2, greedy(8))]).unwrap();

        let run = |hicache: bool| {
            let mut e = engine_with(|c| {
                c.overlap = overlap;
                c.scheduler.kv_capacity = 96;
                c.scheduler.hicache = hicache.then(|| HiCacheConfig::new(256));
            });
            let n = e.tokenizer().encode(a, false).unwrap().len();
            assert!(n + e.tokenizer().encode(b, false).unwrap().len() > 96 - 16);
            e.generate(vec![req(&e, a, greedy(8))]).unwrap();
            e.generate(vec![req(&e, b, greedy(8))]).unwrap();
            let out = e.generate(vec![req(&e, a2, greedy(8))]).unwrap();
            (out, e.hicache_stats())
        };
        let (plain, none) = run(false);
        assert_eq!(none, None);
        assert_eq!(plain[0].cached_tokens, 0, "request a was evicted");
        let (hi, stats) = run(true);
        let stats = stats.unwrap();
        assert!(hi[0].cached_tokens > 10, "{:?} {stats:?}", hi[0]);
        assert_eq!(stats.loaded_back_tokens as usize, hi[0].cached_tokens);
        assert!(stats.backed_up_tokens > 0);
        assert_eq!(ids(&want), ids(&plain));
        assert_eq!(ids(&want), ids(&hi), "overlap {overlap}");
    }
}

fn eagle_engine(kv: usize, cfg: impl FnOnce(&mut EngineConfig)) -> Engine {
    let tok = Arc::new(test_tokenizer());
    let mcfg = ModelConfig::tiny(tok.vocab_size());
    let model = Llama::random(&mcfg, 11, &sglang_model::test_device()).unwrap();
    let mut ecfg = mcfg.clone();
    ecfg.architectures = vec!["LlamaForCausalLMEagle".into()];
    ecfg.num_hidden_layers = 1;
    let head = Llama::random_eagle(&ecfg, 4, &model).unwrap();
    let mut c = EngineConfig::new(kv);
    c.scheduler.new_token_ratio = None;
    c.speculative = Some(NgramConfig::default());
    cfg(&mut c);
    Engine::with_draft_model(model, Some(head), tok, c).unwrap()
}

#[test]
fn eagle_speculation_gives_the_same_greedy_tokens() {
    let plain = run(|_| {}, greedy(24));
    for chunk in [None, Some(5)] {
        let mut e = eagle_engine(512, |c| c.scheduler.chunked_prefill_size = chunk);
        let reqs = PROMPTS.iter().map(|p| req(&e, p, greedy(24))).collect();
        let spec = e.generate(reqs).unwrap();
        assert_eq!(ids(&plain), ids(&spec), "chunk {chunk:?}");
        let s = e.stats();
        assert!(s.spec_drafts > 0, "{s:?}");
        assert!(s.spec_accepted <= s.spec_drafts);
        // Again with every prompt cached: the head sees no target hidden
        // states for the cached part, and the tokens stay the same.
        let reqs = PROMPTS.iter().map(|p| req(&e, p, greedy(24))).collect();
        let again = e.generate(reqs).unwrap();
        assert!(again.iter().any(|c| c.cached_tokens > 0));
        assert_eq!(ids(&plain), ids(&again));
    }
}

/// An engine over a 6-token model, optionally with an EAGLE head drafting
/// `topk`-wide trees of `nodes` tokens `steps` deep: a vocabulary this
/// small makes the random head's drafts often right, so verification
/// accepts (and moves) tree tokens.
fn small_vocab_engine(spec: Option<(usize, usize, usize)>, chunk: Option<usize>) -> Engine {
    let tok = Arc::new(test_tokenizer());
    let mcfg = ModelConfig::tiny(6);
    let model = Llama::random(&mcfg, 11, &sglang_model::test_device()).unwrap();
    let mut c = EngineConfig::new(512);
    c.scheduler.new_token_ratio = None;
    c.scheduler.chunked_prefill_size = chunk;
    let Some((topk, steps, nodes)) = spec else {
        return Engine::new(model, tok, c).unwrap();
    };
    let mut ecfg = mcfg.clone();
    ecfg.architectures = vec!["LlamaForCausalLMEagle".into()];
    ecfg.num_hidden_layers = 1;
    let head = Llama::random_eagle(&ecfg, 4, &model).unwrap();
    c.speculative = Some(NgramConfig {
        num_draft_tokens: nodes,
        eagle_topk: topk,
        eagle_steps: steps,
        ..Default::default()
    });
    Engine::with_draft_model(model, Some(head), tok, c).unwrap()
}

fn small_vocab_prompts(params: &SamplingParams) -> Vec<GenerateRequest> {
    [
        vec![1u32, 2, 3, 4, 5, 0, 1, 2],
        vec![3, 3, 3, 1],
        vec![5, 4],
    ]
    .into_iter()
    .map(|input_ids| GenerateRequest {
        input_ids,
        sampling_params: params.clone(),
        ..Default::default()
    })
    .collect()
}

#[test]
fn eagle_tree_drafts_give_the_same_greedy_tokens() {
    let plain = small_vocab_engine(None, None)
        .generate(small_vocab_prompts(&greedy(24)))
        .unwrap();
    for (topk, steps, nodes) in [(1, 3, 3), (2, 3, 5), (3, 3, 7), (3, 4, 9)] {
        for chunk in [None, Some(3)] {
            let mut e = small_vocab_engine(Some((topk, steps, nodes)), chunk);
            let spec = e.generate(small_vocab_prompts(&greedy(24))).unwrap();
            let what = format!("topk {topk} steps {steps} nodes {nodes} chunk {chunk:?}");
            assert_eq!(ids(&plain), ids(&spec), "{what}");
            let s = e.stats();
            assert!(
                s.spec_accepted > 0 && s.spec_accepted <= s.spec_drafts,
                "{what} {s:?}"
            );
            // Cached prompts: same tokens again.
            let again = e.generate(small_vocab_prompts(&greedy(24))).unwrap();
            assert_eq!(ids(&plain), ids(&again), "{what} cached");
        }
    }
}

#[test]
fn eagle3_drafts_give_the_same_greedy_tokens() {
    // A 6-layer, 6-token target; EAGLE3 heads over its whole vocabulary
    // or over 3 of its tokens (`d2t`), drafting chains and trees.
    let tok = Arc::new(test_tokenizer());
    let mut mcfg = ModelConfig::tiny(6);
    mcfg.num_hidden_layers = 6;
    let engine = |spec: Option<(usize, usize, usize, Option<usize>)>| {
        let dev = sglang_model::test_device();
        let model = Llama::random(&mcfg, 11, &dev).unwrap();
        let mut c = EngineConfig::new(512);
        c.scheduler.new_token_ratio = None;
        c.scheduler.chunked_prefill_size = Some(4);
        let Some((topk, steps, nodes, draft_vocab)) = spec else {
            return Engine::new(model, tok.clone(), c).unwrap();
        };
        let mut ecfg = mcfg.clone();
        ecfg.architectures = vec!["LlamaForCausalLMEagle3".into()];
        ecfg.num_hidden_layers = 1;
        ecfg.eagle3.draft_vocab_size = draft_vocab;
        let head = Llama::random_eagle(&ecfg, 4, &model).unwrap();
        assert!(head.is_eagle3());
        c.speculative = Some(NgramConfig {
            num_draft_tokens: nodes,
            eagle_topk: topk,
            eagle_steps: steps,
            ..Default::default()
        });
        Engine::with_draft_model(model, Some(head), tok.clone(), c).unwrap()
    };
    let plain = engine(None)
        .generate(small_vocab_prompts(&greedy(20)))
        .unwrap();
    for spec in [
        (1, 3, 3, None),
        (3, 3, 7, None),
        (1, 2, 2, Some(3)),
        (2, 3, 5, Some(3)),
    ] {
        let mut e = engine(Some(spec));
        let got = e.generate(small_vocab_prompts(&greedy(20))).unwrap();
        assert_eq!(ids(&plain), ids(&got), "{spec:?}");
        let s = e.stats();
        assert!(
            s.spec_accepted > 0 && s.spec_accepted <= s.spec_drafts,
            "{spec:?} {s:?}"
        );
    }
}

#[test]
fn eagle_tree_drafts_keep_seeded_sampling_valid() {
    let params = SamplingParams {
        temperature: 0.8,
        max_new_tokens: Some(20),
        ignore_eos: true,
        sampling_seed: Some(5),
        ..Default::default()
    };
    let mut e = small_vocab_engine(Some((3, 3, 7)), None);
    for c in e.generate(small_vocab_prompts(&params)).unwrap() {
        assert_eq!(c.token_ids.len(), 20);
        assert!(c.token_ids.iter().all(|&t| t < 6));
    }
    assert!(e.stats().spec_accepted > 0);
}

#[test]
fn eagle_tree_drafts_are_refused_without_a_head_or_when_deterministic() {
    let tok = Arc::new(test_tokenizer());
    let mcfg = ModelConfig::tiny(6);
    let dev = sglang_model::test_device();
    let tree = NgramConfig {
        num_draft_tokens: 5,
        eagle_topk: 2,
        eagle_steps: 2,
        ..Default::default()
    };
    let mut c = EngineConfig::new(256);
    c.speculative = Some(tree);
    let model = Llama::random(&mcfg, 11, &dev).unwrap();
    let draft = Llama::random(&mcfg, 12, &dev).unwrap();
    let err = Engine::with_draft_model(model, Some(draft), tok.clone(), c.clone()).err();
    assert!(format!("{err:?}").contains("EAGLE head"), "{err:?}");
    c.deterministic_inference = true;
    let model = Llama::random(&mcfg, 11, &dev).unwrap();
    let mut ecfg = mcfg.clone();
    ecfg.architectures = vec!["LlamaForCausalLMEagle".into()];
    ecfg.num_hidden_layers = 1;
    let head = Llama::random_eagle(&ecfg, 4, &model).unwrap();
    let err = Engine::with_draft_model(model, Some(head), tok, c).err();
    assert!(format!("{err:?}").contains("batch-invariant"), "{err:?}");
}

#[test]
fn eagle_speculation_keeps_seeded_sampling_valid() {
    let params = SamplingParams {
        temperature: 0.7,
        max_new_tokens: Some(16),
        ignore_eos: true,
        sampling_seed: Some(3),
        ..Default::default()
    };
    let mut e = eagle_engine(512, |_| {});
    let reqs = PROMPTS.iter().map(|p| req(&e, p, params.clone())).collect();
    for c in e.generate(reqs).unwrap() {
        assert_eq!(c.token_ids.len(), 16);
    }
}

#[test]
fn quantized_kv_cache_reuses_prefixes_and_host_copies_with_the_same_tokens() {
    let a = "the cat sat on the mat and then the dog sat on the log and slept";
    let b = "abc abc abc hello world hello world abc abc abc hello world again";
    let a2 = "the cat sat on the mat and then the dog sat on the log and woke up";
    for dtype in [KvDtype::Bf16, KvDtype::Fp8E4M3, KvDtype::Fp8E5M2] {
        // A fresh engine with the same KV dtype is the reference.
        let mut fresh = engine_with(|c| c.kv_cache_dtype = dtype);
        let want = fresh.generate(vec![req(&fresh, a2, greedy(8))]).unwrap();
        // A cached prefix (straight from the radix cache, or evicted to the
        // host tier and loaded back) holds the same rounded rows a fresh
        // prefill writes, so the tokens match.
        for hicache in [false, true] {
            let mut e = engine_with(|c| {
                c.kv_cache_dtype = dtype;
                if hicache {
                    c.scheduler.kv_capacity = 96;
                    c.scheduler.hicache = Some(HiCacheConfig::new(256));
                }
            });
            e.generate(vec![req(&e, a, greedy(8))]).unwrap();
            if hicache {
                e.generate(vec![req(&e, b, greedy(8))]).unwrap();
            }
            let out = e.generate(vec![req(&e, a2, greedy(8))]).unwrap();
            assert!(out[0].cached_tokens > 10, "{dtype:?}: {:?}", out[0]);
            if hicache {
                assert!(e.hicache_stats().unwrap().loaded_back_tokens > 0);
            }
            assert_eq!(ids(&want), ids(&out), "{dtype:?} hicache {hicache}");
        }
    }
}

#[test]
fn storage_tier_pages_survive_into_a_fresh_engine() {
    let a = "the cat sat on the mat and then the dog sat on the log and slept";
    let a2 = "the cat sat on the mat and then the dog sat on the log and woke up";
    for dtype in [KvDtype::F32, KvDtype::Fp8E4M3] {
        let dir = std::env::temp_dir().join(format!(
            "sglang-rs-l3-engine-{}-{}",
            std::process::id(),
            dtype.bytes()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let with_storage = |c: &mut EngineConfig| {
            c.kv_cache_dtype = dtype;
            c.scheduler.page_size = 4;
            c.scheduler.hicache = Some(HiCacheConfig {
                host_capacity: 256,
                storage: Some(StorageConfig {
                    dir: dir.clone(),
                    suffix: format!("_tiny_{}", dtype.bytes()),
                }),
            });
        };
        let mut fresh = engine_with(|c| {
            c.kv_cache_dtype = dtype;
            c.scheduler.page_size = 4;
        });
        let want = fresh.generate(vec![req(&fresh, a2, greedy(8))]).unwrap();
        assert_eq!(want[0].cached_tokens, 0);

        let mut writer = engine_with(with_storage);
        writer.generate(vec![req(&writer, a, greedy(8))]).unwrap();
        let stored = writer.hicache_stats().unwrap().stored_pages;
        assert!(stored > 3, "{stored}");
        drop(writer);
        let pages = std::fs::read_dir(&dir).unwrap().count() as u64;
        assert_eq!(pages, stored);

        // A new engine has empty device and host caches: the shared prefix
        // comes from the page files.
        let mut reader = engine_with(with_storage);
        let out = reader.generate(vec![req(&reader, a2, greedy(8))]).unwrap();
        assert!(out[0].cached_tokens >= 8, "{dtype:?}: {:?}", out[0]);
        let stats = reader.hicache_stats().unwrap();
        assert_eq!(stats.prefetched_tokens as usize, out[0].cached_tokens);
        assert_eq!(ids(&want), ids(&out), "{dtype:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Greedy generation through the whole engine (scheduler, chunked prefill,
/// mixed batches, overlap, several requests at once) gives the tokens and
/// log-probabilities `transformers` on PyTorch gives for the same model
/// (`crates/model/tests/data/torch`, from `tools/reference/torch_forward.py`;
/// Ergo from `tools/reference/ergo_forward.py`).
#[test]
fn greedy_generation_matches_transformers_on_pytorch() {
    let tokens: Vec<u32> = vec![3, 17, 42, 9, 9, 60, 1, 33, 17, 42, 5];
    let base = serde_json::json!({
        "vocab_size": 64, "hidden_size": 32, "intermediate_size": 48,
        "num_hidden_layers": 3, "num_attention_heads": 4, "num_key_value_heads": 2,
        "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "max_position_embeddings": 64,
        "tie_word_embeddings": false
    });
    let cases = [
        (
            "qwen3",
            serde_json::json!({"architectures": ["Qwen3ForCausalLM"], "head_dim": 16,
            "rope_theta": 1000000.0, "tie_word_embeddings": true}),
        ),
        (
            "gemma2",
            serde_json::json!({"architectures": ["Gemma2ForCausalLM"],
            "num_hidden_layers": 4, "head_dim": 16, "hidden_activation": "gelu_pytorch_tanh",
            "query_pre_attn_scalar": 24, "attn_logit_softcapping": 5.0,
            "final_logit_softcapping": 3.0, "sliding_window": 3, "tie_word_embeddings": true}),
        ),
        (
            "mixtral",
            serde_json::json!({"architectures": ["MixtralForCausalLM"],
            "num_local_experts": 4, "num_experts_per_tok": 2}),
        ),
        (
            "deepseek_v3",
            serde_json::json!({"architectures": ["DeepseekV3ForCausalLM"],
            "num_hidden_layers": 4, "num_key_value_heads": 4,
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
        (
            "gpt_oss",
            serde_json::json!({"architectures": ["GptOssForCausalLM"],
            "num_hidden_layers": 4, "head_dim": 16, "intermediate_size": 24,
            "num_local_experts": 4, "num_experts_per_tok": 2,
            "sliding_window": 3, "attention_bias": true, "rms_norm_eps": 1e-5,
            "layer_types": ["sliding_attention", "full_attention",
                "sliding_attention", "full_attention"],
            "swiglu_limit": 1.5, "rope_theta": 100.0,
            "rope_scaling": {"rope_type": "yarn", "factor": 4.0,
                "original_max_position_embeddings": 16, "beta_fast": 8.0,
                "beta_slow": 0.5, "truncate": false}}),
        ),
        // Ergo (against `tools/reference/ergo_forward.py`): local and
        // global layers, a window shorter than the prompt.
        (
            "ergo_dense",
            serde_json::json!({"architectures": ["ErgoForCausalLM"], "model_type": "ergo",
            "num_hidden_layers": 4, "head_dim": 8, "global_attention_every_n_layers": 2,
            "local_attention_window": 4, "global_attention_scale": 1.5, "num_experts": 0}),
        ),
        (
            "ergo_moe",
            serde_json::json!({"architectures": ["ErgoForCausalLM"], "model_type": "ergo",
            "num_hidden_layers": 4, "head_dim": 8, "global_attention_every_n_layers": 2,
            "local_attention_window": 4, "global_attention_scale": 1.5, "num_experts": 6,
            "num_experts_per_tok": 2, "num_dense_blocks": 1,
            "first_dense_intermediate_size": 40, "moe_intermediate_size": 12,
            "shared_intermediate_size": 20, "moe_routed_scaling_factor": 2.5}),
        ),
    ];
    let data = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../model/tests/data/torch");
    for (name, extra) in cases {
        let mut cfg = base.clone();
        for (k, v) in extra.as_object().unwrap() {
            cfg[k] = v.clone();
        }
        let mcfg: ModelConfig = serde_json::from_value(cfg).unwrap();
        let fixture: serde_json::Value =
            serde_json::from_slice(&std::fs::read(data.join(format!("{name}.json"))).unwrap())
                .unwrap();
        let want: Vec<u32> = serde_json::from_value(fixture["greedy"].clone()).unwrap();
        let want_lp: Vec<f64> = serde_json::from_value(fixture["greedy_logprobs"].clone()).unwrap();
        let setups: [fn(&mut EngineConfig); 3] = [
            |_| {},
            |c| {
                c.scheduler.chunked_prefill_size = Some(4);
                c.scheduler.enable_mixed_chunk = true;
            },
            |c| {
                c.scheduler.chunked_prefill_size = Some(4);
                c.overlap = true;
            },
        ];
        for (i, setup) in setups.into_iter().enumerate() {
            let model = Llama::random(&mcfg, 21, &sglang_model::test_device()).unwrap();
            let mut c = EngineConfig::new(512);
            c.scheduler.new_token_ratio = None;
            setup(&mut c);
            let mut e = Engine::new(model, Arc::new(test_tokenizer()), c).unwrap();
            let reqs = (0..3)
                .map(|_| GenerateRequest {
                    input_ids: tokens.clone(),
                    sampling_params: greedy(want.len()),
                    return_logprob: true,
                    ..Default::default()
                })
                .collect();
            for out in e.generate(reqs).unwrap() {
                assert_eq!(out.token_ids, want, "{name} setup {i}");
                for (step, (lp, w)) in out.logprobs.iter().zip(&want_lp).enumerate() {
                    let d = (lp.logprob as f64 - w).abs();
                    assert!(
                        d < 1e-4,
                        "{name} setup {i} step {step}: {} vs {w}",
                        lp.logprob
                    );
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Images (Qwen2-VL)

use sglang_model::{Logits, RowInput};
use sglang_multimodal::MediaItem;
use sglang_tokenizer::testing::vision_test_tokenizer;

fn vl_config(tok: &sglang_tokenizer::Tokenizer) -> ModelConfig {
    let id = |t: &str| tok.token_to_id(t).unwrap();
    ModelConfig::from_value(serde_json::json!({
        "architectures": ["Qwen2VLForConditionalGeneration"], "vocab_size": tok.vocab_size(),
        "hidden_size": 64, "intermediate_size": 96, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "rms_norm_eps": 1e-6,
        "max_position_embeddings": 256, "use_sliding_window": false,
        "vision_start_token_id": id("<|vision_start|>"), "vision_end_token_id": id("<|vision_end|>"),
        "image_token_id": id("<|image_pad|>"), "video_token_id": id("<|video_pad|>"),
        "rope_scaling": {"type": "mrope", "mrope_section": [2, 3, 3]},
        "vision_config": {"depth": 1, "embed_dim": 32, "hidden_size": 64, "mlp_ratio": 2,
            "num_heads": 2, "patch_size": 14, "spatial_merge_size": 2, "temporal_patch_size": 2}
    }))
    .unwrap()
}

fn vl_engine(cfg: impl FnOnce(&mut EngineConfig)) -> Engine {
    let tok = Arc::new(vision_test_tokenizer());
    let model = Llama::random(&vl_config(&tok), 5, &sglang_model::test_device()).unwrap();
    let mut c = EngineConfig::new(512);
    c.scheduler.new_token_ratio = None;
    cfg(&mut c);
    Engine::new(model, tok, c).unwrap()
}

/// Synthetic preprocessed pixels (1176 floats per patch).
fn pixels(seed: u64, grid: [usize; 3]) -> Vec<f32> {
    let n = grid.iter().product::<usize>() * 1176;
    let mut x = seed;
    (0..n)
        .map(|_| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((x >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0
        })
        .collect()
}

/// A synthetic preprocessed image.
fn image(seed: u64, grid: [usize; 3]) -> MediaItem {
    MediaItem::new(pixels(seed, grid), grid)
}

/// A synthetic preprocessed video (one second per temporal patch).
fn video(seed: u64, grid: [usize; 3]) -> MediaItem {
    MediaItem::video(pixels(seed, grid), grid, 1.0)
}

const IMG: &str = "<|vision_start|><|image_pad|><|vision_end|>";
const VID: &str = "<|vision_start|><|video_pad|><|vision_end|>";

fn vl_req(e: &Engine, prompt: &str, images: Vec<MediaItem>, max: usize) -> GenerateRequest {
    GenerateRequest {
        images,
        ..req(e, prompt, greedy(max))
    }
}

fn vl_requests(e: &Engine) -> Vec<GenerateRequest> {
    vec![
        vl_req(
            e,
            &format!("hello {IMG} the world"),
            vec![image(1, [1, 4, 6])],
            8,
        ),
        vl_req(
            e,
            &format!("{IMG} abc {IMG} the cat"),
            vec![image(2, [1, 2, 4]), image(3, [1, 4, 4])],
            8,
        ),
        vl_req(e, "hello world, the cat sat", Vec::new(), 8),
        // A video (two temporal patches) between two images.
        GenerateRequest {
            videos: vec![video(4, [2, 4, 4])],
            ..vl_req(
                e,
                &format!("{IMG} a clip {VID} and {IMG} done"),
                vec![image(5, [1, 2, 4]), image(6, [1, 4, 2])],
                8,
            )
        },
    ]
}

/// Image and video requests through the engine give the model's own
/// greedy tokens (`Llama::forward_mm` with the image and video embeddings
/// and M-RoPE positions, the path checked against `transformers`), whole,
/// with chunked prefill cutting through the images and videos, mixed
/// chunks and overlap.
#[test]
fn image_requests_match_the_model_with_chunks_and_overlap() {
    let mut e = vl_engine(|_| {});
    let plain = e.generate(vl_requests(&e)).unwrap();

    // The model directly, one request at a time.
    let tok = vision_test_tokenizer();
    let cfg = vl_config(&tok);
    let m = Llama::random(&cfg, 5, &sglang_model::test_device()).unwrap();
    let spec = sglang_multimodal::MropeSpec {
        image_token_id: cfg.image_token_id.unwrap(),
        video_token_id: cfg.video_token_id,
        vision_start_token_id: cfg.vision_start_token_id.unwrap(),
        merge_size: 2,
        tokens_per_second: None,
    };
    for (r, got) in vl_requests(&e).into_iter().zip(&plain) {
        let count = |v: &[MediaItem]| v.iter().map(|i| i.num_tokens(2)).collect::<Vec<_>>();
        let (ids, runs) = sglang_multimodal::expand_media_tokens(
            &r.input_ids,
            spec.image_token_id,
            &count(&r.images),
            spec.video_token_id,
            &count(&r.videos),
        )
        .unwrap();
        assert_eq!(got.prompt_tokens, ids.len());
        let items: Vec<&MediaItem> = runs
            .iter()
            .map(|x| match x.modality {
                sglang_multimodal::Modality::Image => &r.images[x.index],
                sglang_multimodal::Modality::Video => &r.videos[x.index],
            })
            .collect();
        let spans: Vec<std::ops::Range<usize>> = runs.iter().map(|x| x.span.clone()).collect();
        let mrope: Vec<sglang_multimodal::MropeItem> = items
            .iter()
            .map(|i| sglang_multimodal::MropeItem {
                modality: i.modality,
                grid_thw: i.grid_thw,
                second_per_grid_t: i.second_per_grid_t,
            })
            .collect();
        let (pos, delta) = sglang_multimodal::mrope_positions_media(&ids, &mrope, &spec).unwrap();
        let embeds: Vec<Vec<f32>> = items
            .iter()
            .map(|i| m.encode_media(&i.pixel_values, i.grid_thw).unwrap())
            .collect();
        let slots: Vec<usize> = (0..ids.len() + 8).collect();
        let mut kv = m.new_kv_pool(ids.len() + 8);
        let mut seq = ids.clone();
        let mut out = Vec::new();
        let mut s = 0;
        while out.len() < 8 {
            let e = seq.len();
            let p: Vec<[u32; 3]> = (s..e)
                .map(|i| {
                    pos.get(i)
                        .copied()
                        .unwrap_or([(i as i64 + delta) as u32; 3])
                })
                .collect();
            let runs: Vec<(usize, &[f32])> = spans
                .iter()
                .zip(&embeds)
                .filter(|(sp, _)| sp.start >= s && sp.end <= e)
                .map(|(sp, x)| (sp.start - s, x.as_slice()))
                .collect();
            let l = m
                .forward_mm(
                    &[RowInput {
                        tokens: &seq[s..e],
                        start: s,
                        kv_indices: &slots[..e],
                        logits: Logits::Last,
                        tree: None,
                    }],
                    &[],
                    &[sglang_model::RowMm {
                        positions: Some(&p),
                        embeds: runs,
                    }],
                    &mut kv,
                )
                .unwrap()
                .remove(0);
            let t = (0..l.len())
                .max_by(|&a, &b| l[a].total_cmp(&l[b]).then(b.cmp(&a)))
                .unwrap() as u32;
            out.push(t);
            seq.push(t);
            s = e;
        }
        assert_eq!(got.token_ids, out);
    }

    for (name, cfg) in [
        ("chunked", (Some(5), false, false)),
        ("mixed chunks", (Some(5), true, false)),
        ("chunked with overlap", (Some(3), true, true)),
    ] {
        let mut e = vl_engine(|c| {
            c.scheduler.chunked_prefill_size = cfg.0;
            c.scheduler.enable_mixed_chunk = cfg.1;
            c.overlap = cfg.2;
        });
        let got = e.generate(vl_requests(&e)).unwrap();
        assert_eq!(ids(&plain), ids(&got), "{name}");
    }
    // N-gram speculation: verify rows take positions after the prompt.
    let mut e = vl_engine(|c| c.speculative = Some(NgramConfig::default()));
    let got = e.generate(vl_requests(&e)).unwrap();
    assert_eq!(ids(&plain), ids(&got), "n-gram speculation");
}

/// A Qwen2-VL target over a 12-token vocabulary (6 `<|vision_start|>`, 7
/// `<|vision_end|>`, 8 `<|image_pad|>`, 9 `<|video_pad|>`): small enough that
/// a random EAGLE head's drafts are often accepted.
fn small_vl_engine(
    head: Option<(&str, bool)>,
    spec: (usize, usize, usize),
    chunk: Option<usize>,
) -> Engine {
    let cfg = ModelConfig::from_value(serde_json::json!({
        "architectures": ["Qwen2VLForConditionalGeneration"], "vocab_size": 12,
        "hidden_size": 64, "intermediate_size": 96, "num_hidden_layers": 4,
        "num_attention_heads": 4, "num_key_value_heads": 2, "rms_norm_eps": 1e-6,
        "max_position_embeddings": 256, "use_sliding_window": false,
        "vision_start_token_id": 6, "vision_end_token_id": 7, "image_token_id": 8,
        "video_token_id": 9, "rope_scaling": {"type": "mrope", "mrope_section": [2, 3, 3]},
        "vision_config": {"depth": 1, "embed_dim": 32, "hidden_size": 64, "mlp_ratio": 2,
            "num_heads": 2, "patch_size": 14, "spatial_merge_size": 2, "temporal_patch_size": 2}
    }))
    .unwrap();
    let dev = sglang_model::test_device();
    let model = Llama::random(&cfg, 11, &dev).unwrap();
    let tok = Arc::new(test_tokenizer());
    let mut c = EngineConfig::new(512);
    c.scheduler.new_token_ratio = None;
    c.scheduler.chunked_prefill_size = chunk;
    let Some((arch, mrope)) = head else {
        return Engine::new(model, tok, c).unwrap();
    };
    // A head's own config: a one-layer Llama, with M-RoPE when `mrope`.
    let mut hcfg = ModelConfig::tiny(12);
    hcfg.architectures = vec![arch.into()];
    hcfg.num_hidden_layers = 1;
    if mrope {
        hcfg.rope_scaling = Some(serde_json::json!({"type": "mrope", "mrope_section": [2, 3, 3]}));
    }
    let head = Llama::random_eagle(&hcfg, 4, &model).unwrap();
    assert_eq!(head.uses_mrope(), mrope);
    let (topk, steps, nodes) = spec;
    c.speculative = Some(NgramConfig {
        num_draft_tokens: nodes,
        eagle_topk: topk,
        eagle_steps: steps,
        ..Default::default()
    });
    Engine::with_draft_model(model, Some(head), tok, c).unwrap()
}

fn small_vl_requests() -> Vec<GenerateRequest> {
    let r = |input_ids: Vec<u32>, images, videos| GenerateRequest {
        input_ids,
        images,
        videos,
        sampling_params: greedy(16),
        ..Default::default()
    };
    vec![
        r(
            vec![1, 2, 6, 8, 7, 3, 4, 5, 0],
            vec![image(21, [1, 4, 4])],
            Vec::new(),
        ),
        r(
            vec![3, 6, 9, 7, 1, 6, 8, 7, 2],
            vec![image(22, [1, 2, 4])],
            vec![video(23, [2, 4, 4])],
        ),
        r(vec![5, 4, 3], Vec::new(), Vec::new()),
    ]
}

/// Images and videos with EAGLE and EAGLE3 speculation, chains and trees,
/// whole and with chunked prefill cutting through them: the greedy tokens
/// are the target's own. The heads see what SGLang gives them (EAGLE3: the
/// target's image and video embeddings, M-RoPE positions when the head's
/// config has them; EAGLE: the placeholder tokens); verification keeps the
/// output lossless either way. Cached prompts (a prefix hit that covers
/// whole images) give the same tokens again.
#[test]
fn image_and_video_requests_with_eagle_keep_the_targets_tokens() {
    let plain = small_vl_engine(None, (1, 1, 1), None)
        .generate(small_vl_requests())
        .unwrap();
    let mut accepted = 0;
    for head in [
        ("LlamaForCausalLMEagle", false),
        ("LlamaForCausalLMEagle3", false),
        ("LlamaForCausalLMEagle3", true),
    ] {
        for (spec, chunk) in [
            ((1, 3, 3), None),
            ((1, 3, 3), Some(3)),
            ((2, 3, 5), Some(3)),
        ] {
            let what = format!("{head:?} spec {spec:?} chunk {chunk:?}");
            let mut e = small_vl_engine(Some(head), spec, chunk);
            let got = e.generate(small_vl_requests()).unwrap();
            assert_eq!(ids(&plain), ids(&got), "{what}");
            let again = e.generate(small_vl_requests()).unwrap();
            assert!(again[0].cached_tokens > 0, "{what}");
            assert_eq!(ids(&plain), ids(&again), "{what} cached");
            let s = e.stats();
            assert!(s.spec_accepted <= s.spec_drafts, "{what} {s:?}");
            accepted += s.spec_accepted;
        }
    }
    assert!(accepted > 0);
}

/// The prefix cache keys image tokens by the image (SGLang's pad values):
/// the same image shares the whole prompt, another image only the text
/// before it, and an image too short for a whole pad cycle is kept apart
/// by the cache namespace.
#[test]
fn different_images_do_not_share_cached_prefixes() {
    let mut e = vl_engine(|_| {});
    let prompt = format!("hello world {IMG} the cat");
    let text_before = e
        .tokenizer()
        .encode("hello world <|vision_start|>", false)
        .unwrap()
        .len();
    let x = image(7, [1, 4, 4]);
    let y = image(8, [1, 4, 4]);
    let first = e
        .generate(vec![vl_req(&e, &prompt, vec![x.clone()], 4)])
        .unwrap()
        .remove(0);
    assert_eq!(first.cached_tokens, 0);
    let other = e
        .generate(vec![vl_req(&e, &prompt, vec![y.clone()], 4)])
        .unwrap()
        .remove(0);
    assert_eq!(other.cached_tokens, text_before);
    let mut fresh = vl_engine(|_| {});
    let alone = fresh
        .generate(vec![vl_req(&fresh, &prompt, vec![y], 4)])
        .unwrap()
        .remove(0);
    assert_eq!(other.token_ids, alone.token_ids);
    let again = e
        .generate(vec![vl_req(&e, &prompt, vec![x], 4)])
        .unwrap()
        .remove(0);
    assert_eq!(again.cached_tokens, again.prompt_tokens - 1);
    assert_eq!(again.token_ids, first.token_ids);

    // A one-token image ([1, 2, 2] merges to one token) names the cache
    // namespace: another such image shares nothing, the same one all.
    let a = image(9, [1, 2, 2]);
    let b = image(10, [1, 2, 2]);
    let p = format!("the cat {IMG} abc");
    let one = e
        .generate(vec![vl_req(&e, &p, vec![a.clone()], 2)])
        .unwrap()
        .remove(0);
    let two = e
        .generate(vec![vl_req(&e, &p, vec![b], 2)])
        .unwrap()
        .remove(0);
    assert_eq!(two.cached_tokens, 0);
    let three = e
        .generate(vec![vl_req(&e, &p, vec![a], 2)])
        .unwrap()
        .remove(0);
    assert_eq!(three.cached_tokens, three.prompt_tokens - 1);
    assert_eq!(one.token_ids, three.token_ids);
}

/// Retracted image requests are re-prefilled (pad values back to real
/// ids, the cached image embeddings, positions after the prompt for the
/// tokens generated before the retraction) and give their tokens alone.
#[test]
fn retracted_image_requests_keep_their_outputs() {
    let reqs = |e: &Engine| -> Vec<GenerateRequest> {
        vl_requests(e)
            .into_iter()
            .map(|mut r| {
                r.sampling_params.max_new_tokens = Some(24);
                r
            })
            .collect()
    };
    let n = reqs(&vl_engine(|_| {})).len();
    let alone: Vec<Vec<u32>> = (0..n)
        .map(|i| {
            let mut e = vl_engine(|_| {});
            let r = reqs(&e).remove(i);
            e.generate(vec![r]).unwrap().remove(0).token_ids
        })
        .collect();
    for overlap in [false, true] {
        let mut e = vl_engine(|c| {
            c.scheduler.kv_capacity = 64;
            c.scheduler.new_token_ratio = Some(sglang_scheduler::NewTokenRatioConfig {
                init: 0.05,
                ..Default::default()
            });
            c.overlap = overlap;
        });
        let got = e.generate(reqs(&e)).unwrap();
        assert!(
            e.stats().retractions > 0,
            "overlap {overlap}: {:?}",
            e.stats()
        );
        assert_eq!(ids(&got), alone, "overlap {overlap}");
    }
}

#[test]
fn bad_image_requests_are_refused() {
    let mut e = vl_engine(|_| {});
    // Two placeholders, one image.
    let r = vl_req(&e, &format!("{IMG} {IMG}"), vec![image(1, [1, 2, 2])], 1);
    assert!(e
        .add_request(r)
        .unwrap_err()
        .to_string()
        .contains("placeholder"));
    let mut r = vl_req(&e, &format!("a {IMG}"), vec![image(1, [1, 2, 2])], 1);
    r.session_id = Some("s".into());
    assert!(e.add_request(r).is_err());
    // A video placeholder with no video, and a video given as an image.
    let r = vl_req(&e, &format!("a {VID}"), vec![image(1, [1, 2, 2])], 1);
    assert!(e.add_request(r).unwrap_err().to_string().contains("video"));
    let r = vl_req(&e, &format!("a {IMG}"), vec![video(1, [2, 2, 2])], 1);
    assert!(e.add_request(r).is_err());
    // A text model takes no images.
    let mut t = engine_with(|_| {});
    let r = GenerateRequest {
        images: vec![image(1, [1, 2, 2])],
        ..req(&t, "hello", greedy(1))
    };
    assert!(t.add_request(r).unwrap_err().to_string().contains("images"));
}
