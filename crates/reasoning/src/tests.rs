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
