//! Compares Ergo's chat encoding and token-id output parser with SGLang's
//! (`serving_ergo.py`) on the cases in `parity/expected/ergo.json` (made by
//! `parity/ergo.py`): prompt ids or the error, the joined assistant
//! indices, and every parser step's segments and token spans, for the
//! whole output and for chunks of 1, 3 and 7 ids. Everything must match.

use std::sync::Arc;

use serde_json::{json, Value};
use sglang_tokenizer::ergo::{
    encode_messages, joined_assistant_indices, ChatOptions, ErgoOutputParser, ErgoTokenizer,
    Matched, ParserOptions, Segment,
};

fn model(name: &str) -> ErgoTokenizer {
    let path = format!(
        "{}/tests/data/sentencepiece/{name}",
        env!("CARGO_MANIFEST_DIR")
    );
    ErgoTokenizer::from_file(path, None).unwrap()
}

fn expected() -> Value {
    let path = format!(
        "{}/../../parity/expected/ergo.json",
        env!("CARGO_MANIFEST_DIR")
    );
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

#[test]
fn ergo_chat_encoding_matches_sglang() {
    let exp = expected();
    let bpe = model("ergo_bpe.model");
    let plain = model("ergo_plain.model");
    let cases = exp["encode"].as_array().unwrap();
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let tok = if case["model"] == "ergo_plain.model" {
            &plain
        } else {
            &bpe
        };
        let msgs = case["messages"].as_array().unwrap();
        let o = &case["options"];
        let joined = if o["joined"] == true {
            joined_assistant_indices(msgs)
        } else {
            Default::default()
        };
        assert_eq!(
            joined.iter().map(|&i| i as u64).collect::<Vec<_>>(),
            case["joined"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap())
                .collect::<Vec<_>>(),
            "{name}: joined indices"
        );
        let opts = ChatOptions {
            tools: o["tools"].as_array().cloned(),
            thinking: o["thinking"].as_bool().unwrap_or(true),
            continue_final_message: o["continue_final_message"] == true,
            joined_indices: joined,
        };
        match (encode_messages(tok, msgs, &opts), case.get("ids")) {
            (Ok(got), Some(want)) => assert_eq!(got, ids(want), "{name}"),
            (Err(e), None) => assert_eq!(e, case["error"].as_str().unwrap(), "{name}"),
            (got, _) => panic!("{name}: got {got:?}, want {case}"),
        }
    }
    assert!(cases.len() >= 30);
}

fn segments(segs: &[Segment]) -> Value {
    Value::Array(
        segs.iter()
            .map(|s| match s {
                Segment::Reasoning(t) => json!(["reasoning", t]),
                Segment::Content(t) => json!(["content", t]),
                Segment::ToolCall(c) => json!(["tool_call", [c.index, c.name, c.arguments]]),
            })
            .collect(),
    )
}

fn run(tok: &Arc<ErgoTokenizer>, case: &Value, chunk: Option<usize>) -> Value {
    let o = &case["options"];
    let flag = |k: &str, d: bool| o[k].as_bool().unwrap_or(d);
    let opts = ParserOptions {
        starts_in_reasoning: flag("starts_in_reasoning", false),
        parse_tool_calls: flag("parse_tool_calls", false),
        separate_reasoning: flag("separate_reasoning", true),
        stream_reasoning: flag("stream_reasoning", true),
        track_spans: flag("track_spans", false),
        ignore_eos: flag("ignore_eos", false),
        stop: o["stop"]
            .as_array()
            .map(|a| a.iter().map(|s| s.as_str().unwrap().to_string()).collect())
            .unwrap_or_default(),
    };
    let matched = match &case["finish_reason"]["matched"] {
        Value::Number(n) => Matched::Token(n.as_u64().unwrap() as u32),
        Value::String(s) => Matched::Str(s.clone()),
        _ => Matched::None,
    };
    let keep = case["keep_matched_stop"] == true;
    let all = ids(&case["ids"]);
    let pieces: Vec<&[u32]> = match chunk {
        Some(n) if !all.is_empty() => all.chunks(n).collect(),
        _ => vec![&all[..]],
    };
    let mut p = ErgoOutputParser::new(tok.clone(), opts);
    let mut steps = Vec::new();
    let span_json = |p: &ErgoOutputParser| json!(p.spans());
    for piece in &pieces[..pieces.len() - 1] {
        let d = p.feed(piece);
        steps.push(json!({"delta": segments(&d.segments), "spans": span_json(&p)}));
    }
    let d = p.finish(pieces[pieces.len() - 1], &matched, keep);
    steps.push(json!({"delta": segments(&d.segments), "spans": span_json(&p)}));
    json!({"steps": steps, "consumed": p.num_consumed_tokens})
}

#[test]
fn ergo_output_parser_matches_sglang() {
    let exp = expected();
    let tok = Arc::new(model("ergo_bpe.model"));
    let mut runs = 0;
    for case in exp["parser"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        for (key, chunk) in [
            ("whole", None),
            ("1", Some(1)),
            ("3", Some(3)),
            ("7", Some(7)),
        ] {
            let got = run(&tok, case, chunk);
            assert_eq!(got, case["runs"][key], "{name} ({key})");
            runs += 1;
        }
    }
    assert!(runs >= 120, "only {runs} runs");
}
