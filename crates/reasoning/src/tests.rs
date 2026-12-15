use super::*;
use serde_json::json;

fn one_shot(name: &str, requested: bool, text: &str) -> Parsed {
    ReasoningParser::new(name, requested, true, None)
        .unwrap()
        .parse_complete(text)
}

/// Streams `text` in chunks of `size` characters.
fn streamed(name: &str, requested: bool, stream: bool, text: &str, size: usize) -> Parsed {
    let mut p = ReasoningParser::new(name, requested, stream, None).unwrap();
    let chars: Vec<char> = text.chars().collect();
    let mut out = Parsed::default();
    for c in chars.chunks(size) {
        let chunk: String = c.iter().collect();
        out.extend(p.push(&chunk));
    }
    out.extend(p.finish());
    out
}

/// Well-formed generations for a format: (requested, text).
fn cases(s: &Spec) -> Vec<(bool, String)> {
    let open = format!("{}{}", s.start, s.label);
    let end = s.end;
    let mut v = vec![
        (
            true,
            format!("Let me think. 2+2 is 4, ünï ✓{end}The answer is 4."),
        ),
        (true, format!("{open}Thinking hard{end}Answer.")),
        (true, "Still thinking when the tokens ran out".to_string()),
        (true, format!("short{end}")),
    ];
    match s.kind {
        Kind::Prefilled | Kind::Qwen4 | Kind::GigaChat4 => {
            v.push((false, "A plain answer with <think> in it.".into()))
        }
        Kind::Cohere => {}
        _ => {
            v.push((false, format!("{open}self-opened{end}then the answer")));
        }
    }
    if s.force == Force::Request && s.kind == Kind::Base {
        v.push((false, "A plain answer.".into()));
    }
    if let Some(t) = s.tool_start {
        v.push((true, format!("plan the call{t}{{\"name\": \"f\"}}")));
    }
    if s.kind == Kind::Cohere {
        v.push((
            true,
            format!("why{end}<|START_TEXT|>The answer<|END_TEXT|>"),
        ));
        v.push((false, "<|START_TEXT|>no thinking<|END_TEXT|>".into()));
        v.push((true, "why<|START_ACTION|>[{\"tool_name\": \"f\"}]".into()));
    }
    if s.kind == Kind::GigaChat4 {
        v.push((true, format!("r{end}answer</s>")));
        v.push((false, "answer<|message_sep|></s> \n".into()));
    }
    v
}

#[test]
fn streaming_in_any_chunks_matches_the_one_shot_parse() {
    for name in REASONING_PARSER_NAMES {
        let s = spec(name).unwrap();
        if s.kind == Kind::GptOss {
            // SGLang's Harmony parser reads a structural token split across
            // chunks as text; see `gpt_oss_streams_with_whole_tokens`.
            continue;
        }
        for (requested, text) in cases(&s) {
            let want = one_shot(name, requested, &text);
            let n = text.chars().count();
            for size in 1..=n {
                for stream in [true, false] {
                    let got = streamed(name, requested, stream, &text, size);
                    if s.nonempty {
                        // An unclosed block streams as reasoning first and
                        // then again as the answer; a closed block with an
                        // empty answer stays reasoning (as in SGLang, a
                        // stream cannot take back what it sent).
                        assert!(
                            got.normal == want.normal
                                || (want.reasoning.is_empty() && got.reasoning == want.normal),
                            "{name} {text:?} size {size}: {got:?} vs {want:?}"
                        );
                    } else {
                        assert_eq!(
                            got, want,
                            "{name} {requested} {text:?} size {size} stream {stream}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn deepseek_r1_splits_with_or_without_the_start_tag() {
    for text in [
        "I need to think...</think>The answer is 42.",
        "<think>I need to think...</think>The answer is 42.",
    ] {
        assert_eq!(
            one_shot("deepseek-r1", false, text),
            Parsed::both("I need to think...", "The answer is 42.")
        );
    }
    // Truncated before the end marker: all reasoning.
    assert_eq!(
        one_shot("deepseek-r1", false, "still going"),
        Parsed::reasoning("still going")
    );
}

#[test]
fn qwen3_follows_the_request_and_tool_calls_end_reasoning() {
    assert_eq!(one_shot("qwen3", false, "Hi!"), Parsed::normal("Hi!"));
    assert_eq!(
        one_shot("qwen3", false, "<think>hmm</think>\n\nHi!"),
        Parsed::both("hmm", "\n\nHi!")
    );
    assert_eq!(
        one_shot(
            "qwen3",
            true,
            "call it\n<tool_call>{\"name\":\"f\"}</tool_call>"
        ),
        Parsed::both("call it\n", "<tool_call>{\"name\":\"f\"}</tool_call>")
    );
    // The end marker split across chunks is held back, not streamed.
    let mut p = ReasoningParser::new("qwen3", true, true, None).unwrap();
    assert_eq!(p.push("abc</th"), Parsed::reasoning("abc"));
    assert_eq!(p.push("ink>ok"), Parsed::normal("ok"));
    assert!(!p.in_reasoning());
    // stream_reasoning false holds the block until it closes.
    let mut p = ReasoningParser::new("qwen3", true, false, None).unwrap();
    assert_eq!(p.push("abc"), Parsed::default());
    assert_eq!(p.push("def</think>x"), Parsed::both("abcdef", "x"));
}

#[test]
fn format_specific_markers() {
    assert_eq!(
        one_shot("kimi", true, "◁think▷r◁/think▷a"),
        Parsed::both("r", "a")
    );
    // Kimi and Mistral never start inside the block.
    assert_eq!(one_shot("kimi", true, "plain"), Parsed::normal("plain"));
    assert_eq!(
        one_shot("mistral", true, "[THINK]r[/THINK]a"),
        Parsed::both("r", "a")
    );
    assert_eq!(one_shot("mistral", true, "plain"), Parsed::normal("plain"));
    // Mistral blocks reopen, a stray close is dropped, and markers inside a
    // tool-call payload are argument text.
    assert_eq!(
        one_shot("mistral", false, "[THINK]r[/THINK]a[THINK]r2[/THINK]b"),
        Parsed::both("rr2", "ab")
    );
    assert_eq!(
        one_shot("mistral", false, "x[/THINK]y"),
        Parsed::normal("xy")
    );
    assert_eq!(
        one_shot("mistral", false, r#"[TOOL_CALLS]f[ARGS]{"a": "[THINK]x"}"#),
        Parsed::normal(r#"[TOOL_CALLS]f[ARGS]{"a": "[THINK]x"}"#)
    );
    assert_eq!(
        one_shot("gemma4", false, "<|channel>thought\nr<channel|>a"),
        Parsed::both("r", "a")
    );
    assert_eq!(
        one_shot("ernie55", true, "r<ernie:tool_call>x"),
        Parsed::both("r", "<ernie:tool_call>x")
    );
    assert_eq!(
        one_shot("kimi_k2", true, "r<|tool_calls_section_begin|>x"),
        Parsed::both("r", "<|tool_calls_section_begin|>x")
    );
    assert_eq!(
        one_shot("minimax-append-think", true, "r</think>a"),
        Parsed::normal("<think>r</think>a")
    );
}

#[test]
fn prefilled_formats_never_reopen_the_block() {
    // Step5: after the block closes, a <think> in the answer is text.
    assert_eq!(
        one_shot("step5", false, "r</think>a <think>b</think>"),
        Parsed::both("r", "a <think>b</think>")
    );
    let got = streamed("step5", false, true, "r</think>a <think>b</think>", 1);
    assert_eq!(got, Parsed::both("r", "a <think>b</think>"));
    // Qwen4 with thinking off: all answer, markers included.
    assert_eq!(
        one_shot("qwen4", false, "<think>x</think>y"),
        Parsed::normal("<think>x</think>y")
    );
    assert_eq!(
        one_shot("qwen4", true, "<think>x <think> y</think>z"),
        Parsed::both("x <think> y", "z")
    );
}

#[test]
fn minimax_m3_drops_one_stray_leading_end_marker() {
    assert_eq!(
        one_shot("minimax-m3", false, " </mm:think>answer"),
        Parsed::normal("answer")
    );
    let got = streamed("minimax-m3", false, true, " </mm:think>answer", 1);
    assert_eq!(got, Parsed::normal("answer"));
    assert_eq!(
        one_shot("minimax-m3", true, "r</mm:think>a"),
        Parsed::both("r", "a")
    );
}

#[test]
fn granite_strips_the_newlines_before_the_answer() {
    let text = "<think>r\n</think>\n\nanswer";
    let want = Parsed::both("r\n", "answer");
    assert_eq!(one_shot("granite_thinking_parser", false, text), want);
    for size in 1..=text.len() {
        assert_eq!(
            streamed("granite_thinking_parser", false, true, text, size),
            want
        );
    }
}

#[test]
fn gigachat4_drops_trailing_end_markers() {
    assert_eq!(
        one_shot("gigachat4", true, "r</think>answer</s>"),
        Parsed::both("r", "answer")
    );
    assert_eq!(
        one_shot("gigachat4", false, "answer<|message_sep|></s>\n"),
        Parsed::normal("answer")
    );
    // A marker in the middle stays.
    assert_eq!(
        one_shot("gigachat4", false, "a</s>b"),
        Parsed::normal("a</s>b")
    );
}

#[test]
fn cohere_returns_the_text_block_or_passes_actions_through() {
    assert_eq!(
        one_shot(
            "cohere_command4",
            true,
            "why<|END_THINKING|><|START_TEXT|>It is 4.<|END_TEXT|>"
        ),
        Parsed::both("why", "It is 4.")
    );
    assert_eq!(
        one_shot(
            "cohere_command4",
            true,
            "why<|START_ACTION|>[...]<|END_ACTION|>"
        ),
        Parsed::both("why", "<|START_ACTION|>[...]<|END_ACTION|>")
    );
    assert_eq!(
        one_shot("cohere_command4", true, "ran out"),
        Parsed::reasoning("ran out")
    );
}

#[test]
fn force_nonempty_content_turns_an_unclosed_block_into_the_answer() {
    assert_eq!(
        one_shot("xing4_0", true, "no close"),
        Parsed::normal("no close")
    );
    let mut p = ReasoningParser::new("qwen3", true, true, Some(true)).unwrap();
    assert_eq!(p.parse_complete("no close"), Parsed::normal("no close"));
    let mut p = ReasoningParser::new("qwen3", true, true, Some(true)).unwrap();
    assert_eq!(p.push("no "), Parsed::reasoning("no "));
    assert_eq!(p.push("close"), Parsed::reasoning("close"));
    assert_eq!(p.finish(), Parsed::normal("no close"));
}

#[test]
fn request_defaults() {
    let kw = |v: serde_json::Value| v.as_object().unwrap().clone();
    let empty = Map::new();
    let q = spec("qwen3").unwrap();
    assert!(q.request_thinks(&empty, None));
    assert!(!q.request_thinks(&kw(json!({"enable_thinking": false})), None));
    let v3 = spec("deepseek-v3").unwrap();
    assert!(!v3.request_thinks(&empty, None));
    assert!(v3.request_thinks(&kw(json!({"thinking": true})), None));
    let m = spec("mistral").unwrap();
    assert!(!m.request_thinks(&empty, None));
    assert!(!m.request_thinks(&empty, Some("none")));
    assert!(m.request_thinks(&empty, Some("high")));
    let h = spec("hunyuan").unwrap();
    assert!(!h.request_thinks(&empty, Some("no_think")));
    assert!(h.request_thinks(&empty, Some("medium")));
    let m3 = spec("minimax-m3").unwrap();
    assert!(m3.request_thinks(&kw(json!({"thinking_mode": "enabled"})), None));
    let iq = spec("iquest_q1").unwrap();
    assert!(iq.request_thinks(&empty, None));
    assert!(!iq.request_thinks(&kw(json!({"thinking": false})), None));
    assert!(spec("deepseek-r1").unwrap().starts_inside(false));
    assert!(!spec("kimi").unwrap().starts_inside(true));
    assert!(spec("nope").is_none());
}

#[test]
fn prompt_opens_reads_the_end_of_the_rendered_prompt() {
    let q = spec("qwen3").unwrap();
    assert_eq!(
        q.prompt_opens("<|im_start|>assistant\n<think>\n"),
        Some(true)
    );
    assert_eq!(
        q.prompt_opens("<|im_start|>assistant\n<think>\n\n</think>\n\n"),
        Some(false)
    );
    assert_eq!(q.prompt_opens("<|im_start|>assistant\n"), None);
    let g = spec("gemma4").unwrap();
    assert_eq!(g.prompt_opens("<|channel>thought\n"), Some(true));
}

#[test]
fn partial_tail_respects_char_boundaries() {
    assert_eq!(partial_tail("abc</th", "</think>"), 4);
    assert_eq!(partial_tail("abc", "</think>"), 0);
    assert_eq!(partial_tail("x◁/thi", "◁/think▷"), "◁/thi".len());
    assert_eq!(partial_tail("ab", ""), 0);
}

/// Streams `text` one character at a time.
fn by_char(p: &mut ReasoningParser, text: &str) -> Parsed {
    let mut out = Parsed::default();
    let mut buf = [0u8; 4];
    for c in text.chars() {
        out.extend(p.push(c.encode_utf8(&mut buf)));
    }
    out.extend(p.finish());
    out
}

#[test]
fn k2_horizon_markers_follow_the_reasoning_effort() {
    let s = spec("k2_horizon").unwrap();
    assert!(s.starts_inside(false));
    assert_eq!(s.for_effort(None).end, "</ifm|think>");
    assert_eq!(s.for_effort(Some("low")).end, "</ifm|think_faster>");
    // An unsupported level gets the medium pair, as the template does.
    assert_eq!(s.for_effort(Some("max")).end, "</ifm|think_fast>");
    assert_eq!(
        spec("qwen3").unwrap().for_effort(Some("low")).end,
        "</think>"
    );
    let mut p = ReasoningParser::from_spec(s.for_effort(Some("low")), true, true, None);
    assert_eq!(
        p.parse_complete("r</ifm|think>x</ifm|think_faster>a"),
        Parsed::both("r</ifm|think>x", "a")
    );
    // The tool-call prefix covers both the singular and plural tags.
    assert_eq!(
        one_shot("k2_horizon", true, "plan<ifm|tool_calls>[]"),
        Parsed::both("plan", "<ifm|tool_calls>[]")
    );
}

#[test]
fn apertus_blocks_reopen_and_tool_calls_inside_them_are_answer_text() {
    let text = "Hi<|inner_prefix|>plan<|tools_prefix|>[{\"f\": {}}]<|tools_suffix|>more\
                <|inner_suffix|>a<|inner_prefix|>r2<|inner_suffix|>b";
    let want = Parsed::both(
        "planmorer2",
        "Hi<|tools_prefix|>[{\"f\": {}}]<|tools_suffix|>ab",
    );
    // The request never opens the block.
    assert_eq!(one_shot("apertus2509", true, text), want);
    for stream in [true, false] {
        let mut p = ReasoningParser::new("apertus2509", true, stream, None).unwrap();
        assert_eq!(by_char(&mut p, text), want, "stream {stream}");
    }
    assert_eq!(
        one_shot(
            "apertus2509",
            false,
            "<|inner_prefix|>cut <|tools_prefix|>[1"
        ),
        Parsed::both("cut ", "<|tools_prefix|>[1")
    );
}

#[test]
fn kimi_k3_unwraps_the_response_channel() {
    let k3 = "<|open|>think<|sep|>r<|close|>think<|sep|><|open|>response<|sep|>a\
              <|close|>response<|sep|><|close|>message<|sep|>";
    assert_eq!(one_shot("kimi_k3", false, k3), Parsed::both("r", "a"));
    let mut p = ReasoningParser::new("kimi_k3", false, true, None).unwrap();
    assert_eq!(by_char(&mut p, k3), Parsed::both("r", "a"));
    // The prompt may open the think channel.
    assert_eq!(
        one_shot("kimi_k3", true, "r<|close|>think<|sep|>a"),
        Parsed::both("r", "a")
    );
    // A tools channel ends the reasoning and passes through raw.
    let tools = "r<|open|>tools<|sep|><|open|>call<|sep|>{}<|close|>tools<|sep|>";
    let want = Parsed::both(
        "r",
        "<|open|>tools<|sep|><|open|>call<|sep|>{}<|close|>tools<|sep|>",
    );
    assert_eq!(one_shot("kimi_k3", true, tools), want);
    let mut p = ReasoningParser::new("kimi_k3", true, true, None).unwrap();
    assert_eq!(by_char(&mut p, tools), want);
    // A bare response close shows the think channel was skipped: the
    // streamed "reasoning" is replayed as the answer.
    let skipped = "answer<|close|>response<|sep|><|close|>message<|sep|>";
    assert_eq!(one_shot("kimi_k3", true, skipped), Parsed::normal("answer"));
    let mut p = ReasoningParser::new("kimi_k3", true, true, None).unwrap();
    assert_eq!(p.push("answer"), Parsed::reasoning("answer"));
    assert_eq!(p.push("<|close|>response<|sep|>"), Parsed::normal("answer"));
    // Cut off inside a marker: the partial marker is dropped.
    assert_eq!(
        one_shot("kimi_k3", true, "r<|close|>"),
        Parsed::reasoning("r")
    );
    assert!(spec("kimi_k3").unwrap().request_thinks(&Map::new(), None));
}

#[test]
fn inkling_routes_typed_blocks() {
    let text = "<|message_model|><|content_thinking|>r<|end_message|>\
                <|message_model|><|content_text|>a <|message_model|> b<|end_message|>\
                <|message_model|><|content_invoke_tool_json|>{}<|end_message|>\
                <|content_model_end_sampling|>";
    let want = Parsed::both(
        "r",
        "a <|message_model|> b<|message_model|><|content_invoke_tool_json|>{}<|end_message|>",
    );
    for requested in [true, false] {
        assert_eq!(one_shot("inkling", requested, text), want);
    }
    for stream in [true, false] {
        let mut p = ReasoningParser::new("inkling", false, stream, None).unwrap();
        assert_eq!(by_char(&mut p, text), want, "stream {stream}");
    }
    // Text with no control token is the answer; a cut-off thinking block
    // is reasoning.
    assert_eq!(one_shot("inkling", true, "plain"), Parsed::normal("plain"));
    let mut p = ReasoningParser::new("inkling", false, false, None).unwrap();
    assert_eq!(
        by_char(&mut p, "<|content_thinking|>cut"),
        Parsed::reasoning("cut")
    );
}

#[test]
fn muse_reads_recipient_channels() {
    let text = " to=self<|message|>a<|eom|><|start|>assistant to=self<|message|>b<|eom|>\
                <|start|>assistant to=user<|message|>c<|eot|>";
    let want = Parsed::both("a\nb", "c");
    assert_eq!(one_shot("muse", false, text), want);
    for stream in [true, false] {
        let mut p = ReasoningParser::new("muse", false, stream, None).unwrap();
        assert_eq!(by_char(&mut p, text), want, "stream {stream}");
    }
    // A tool channel keeps its framing; unframed prose is the answer.
    let call = " to=self<|message|>p<|eom|><|start|>assistant to=functions.f<|message|>\
                <atem:function_calls></atem:function_calls><|eom|>";
    assert_eq!(
        one_shot("muse", false, call),
        Parsed::both(
            "p",
            "<|start|>assistant to=functions.f<|message|><atem:function_calls></atem:function_calls><|eom|>"
        )
    );
    assert_eq!(one_shot("muse", false, "Hello"), Parsed::normal("Hello"));
    // With a tool-call parser downstream, answer channels keep framing too
    // when the output holds a call.
    let both = " to=user<|message|>x<|eot|><|start|>assistant to=functions.f<|message|>\
                <atem:invoke name=\"f\"></atem:invoke><|eom|>";
    let mut p = ReasoningParser::new("muse", false, true, None)
        .unwrap()
        .with_tool_call_parser(true);
    assert!(p
        .parse_complete(both)
        .normal
        .starts_with(" to=user<|message|>x<|eot|>"));
    // Constrained output: commentary is reasoning.
    let mut p = ReasoningParser::new("muse", false, true, None)
        .unwrap()
        .with_commentary_as_reasoning(true);
    assert_eq!(
        p.parse_complete(
            " to=commentary<|message|>u<|eom|><|start|>assistant to=user<|message|>d<|eot|>"
        ),
        Parsed::both("u", "d")
    );
}

#[test]
fn beam_uses_its_response_template() {
    let text = "<|channel|>analysis<|message|>r<|end|><|start|>assistant\
                <|channel|>final<|message|>a<|return|>";
    assert_eq!(one_shot("beam", false, text), Parsed::both("r", "a"));
    let mut p = ReasoningParser::new("beam", false, true, None).unwrap();
    assert_eq!(by_char(&mut p, text), Parsed::both("r", "a"));
    // A tool call region goes back verbatim, delimiters included.
    let call = "<|channel|>analysis<|message|>r<|end|><|start|>assistant to=functions.f\
                <|channel|>analysis <|constrain|>xml<|message|>x<|call|>";
    let want = Parsed::both(
        "r",
        " to=functions.f<|channel|>analysis <|constrain|>xml<|message|>x<|call|>",
    );
    assert_eq!(one_shot("beam", false, call), want);
    let mut p = ReasoningParser::new("beam", false, true, None).unwrap();
    assert_eq!(by_char(&mut p, call), want);
    // Cut off in the closer: the missing anchor is completed.
    let mut p = ReasoningParser::new("beam", false, false, None).unwrap();
    assert_eq!(
        by_char(&mut p, "<|channel|>analysis<|message|>r<|end|>"),
        Parsed::reasoning("r")
    );
    // A prompt that opened the analysis channel.
    let mut p = ReasoningParser::new("beam", false, true, None)
        .unwrap()
        .with_prefix(
            "<|start|>user<|message|>q<|end|><|start|>assistant<|channel|>analysis<|message|>",
        );
    assert_eq!(
        p.parse_complete("r<|end|><|start|>assistant<|channel|>final<|message|>a<|end|>"),
        Parsed::both("r", "a")
    );
}

#[test]
fn response_templates_load_from_json() {
    let t = json!({
        "start_anchor": "<|im_start|>assistant\n",
        "fields": {
            "reasoning_content": {"open_pattern": "<think>\\n?", "close_pattern": "\\n?</think>\\n*"},
            "tool_calls": {"open": "<tool_call>", "close": "</tool_call>", "content": "json"},
        },
    });
    let t = std::sync::Arc::new(ResponseTemplate::from_json(&t).unwrap());
    assert_eq!(t.think_markers(), (None, None));
    let text = "<think>\nr\n</think>\n\na<tool_call>{}</tool_call>";
    let want = Parsed::both("r", "a<tool_call>{}</tool_call>");
    let mut p = ReasoningParser::with_response_template(t.clone(), true, None);
    assert_eq!(p.parse_complete(text), want);
    for stream in [true, false] {
        let mut p = ReasoningParser::with_response_template(t.clone(), stream, None);
        assert_eq!(by_char(&mut p, text), want, "stream {stream}");
    }
    // force_nonempty_content: reasoning left open is the answer.
    let mut p = ReasoningParser::with_response_template(t.clone(), true, Some(true));
    assert_eq!(p.parse_complete("<think>cut"), Parsed::normal("cut"));
    let mut p = ReasoningParser::with_response_template(t, true, Some(true));
    assert_eq!(p.push("<think>cut"), Parsed::reasoning("cut"));
    assert_eq!(p.finish(), Parsed::normal("cut"));
    for bad in [
        json!({"start_anchor": "x", "fields": {"other": {}}}),
        json!({"start_anchor": "x", "fields": {"thinking": {"open": "a", "content": "json"}}}),
        json!({"fields": {"thinking": {"open": "a"}}}),
        json!({"start_anchor": "x", "fields": {"content": {}, "thinking": {}}}),
    ] {
        assert!(ResponseTemplate::from_json(&bad).is_err(), "{bad}");
    }
}

#[test]
fn delimiter_literals_expand_simple_patterns() {
    assert_eq!(
        template::literals(r"<\|start\|>assistant"),
        Some(vec!["<|start|>assistant".to_string()])
    );
    assert_eq!(
        template::literals(r"a(?:b|c)d?"),
        Some(vec!["ab".into(), "abd".into(), "ac".into(), "acd".into()])
    );
    assert_eq!(template::literals(r"a\s"), None);
    assert_eq!(template::literals(r"^a"), None);
}

/// Splits `text` into pieces of `size` characters, keeping each Harmony
/// structural token whole, as a tokenizer emits it.
fn harmony_pieces(text: &str, size: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut plain = String::new();
    let mut rest = text;
    let flush = |plain: &mut String, out: &mut Vec<String>| {
        let chars: Vec<char> = plain.chars().collect();
        out.extend(chars.chunks(size).map(|c| c.iter().collect::<String>()));
        plain.clear();
    };
    while !rest.is_empty() {
        let tok = rest
            .starts_with("<|")
            .then(|| rest.find("|>").map(|e| &rest[..e + 2]))
            .flatten();
        match tok {
            Some(t) => {
                flush(&mut plain, &mut out);
                out.push(t.to_string());
                rest = &rest[t.len()..];
            }
            None => {
                let c = rest.chars().next().unwrap();
                plain.push(c);
                rest = &rest[c.len_utf8()..];
            }
        }
    }
    flush(&mut plain, &mut out);
    out
}

#[test]
fn gpt_oss_streams_with_whole_tokens() {
    let call = "<|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{\"city\": \"Paris\"}<|call|>";
    let cases = [
        (
            "<|channel|>analysis<|message|>Let me think.<|end|><|start|>assistant<|channel|>final<|message|>The answer is 4.<|return|>".to_string(),
            Parsed::both("Let me think.", "The answer is 4."),
        ),
        (
            format!("<|channel|>analysis<|message|>Need the weather.<|end|>{call}"),
            Parsed::both("Need the weather.", call),
        ),
        (
            "<|channel|>analysis<|message|>cut off".to_string(),
            Parsed::reasoning("cut off"),
        ),
        (
            "analysisLet me think.assistantfinalThe answer.".to_string(),
            Parsed::both("Let me think.", "The answer."),
        ),
        // No Harmony markup at all: SGLang never picks a format and keeps
        // the text.
        ("The answer is 4.".to_string(), Parsed::default()),
    ];
    for (text, want) in cases {
        assert_eq!(one_shot("gpt-oss", true, &text), want, "{text:?}");
        if text.starts_with("analysis") {
            // The text format streams differently (see parity/).
            continue;
        }
        for size in 1..8 {
            let mut p = ReasoningParser::new("gpt-oss", true, true, None).unwrap();
            let mut got = Parsed::default();
            for piece in harmony_pieces(&text, size) {
                got.extend(p.push(&piece));
            }
            got.extend(p.finish());
            assert_eq!(got, want, "{text:?} size {size}");
        }
    }
}
