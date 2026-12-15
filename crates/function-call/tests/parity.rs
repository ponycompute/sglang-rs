//! Compares the tool-call parsers with SGLang's on the inputs recorded in
//! `parity/expected/tool_calls.json` (made by `parity/tool_calls.py`, which
//! runs SGLang's own Python parsers). Cases listed in
//! `parity/known_differences.json` must still differ; every other case must
//! match. See `parity/README.md`.

use serde_json::{json, Value};
use sglang_function_call::{format_by_name, parse_complete, Tool, ToolCallParser};

fn load(file: &str) -> Value {
    let path = format!("{}/../../parity/{file}", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap()
}

fn args(text: &str) -> Value {
    if text.is_empty() {
        return json!({});
    }
    serde_json::from_str(text).unwrap_or_else(|_| json!({ "unparsed": text }))
}

fn whole(name: &str, tools: &[Tool], text: &str) -> Value {
    let format = format_by_name(name).unwrap();
    let (normal, calls) = parse_complete(format.as_ref(), tools, text);
    json!({
        "normal": normal,
        "calls": calls.iter().map(|c| json!({"name": c.name, "arguments": args(&c.arguments)})).collect::<Vec<_>>(),
    })
}

fn streamed(name: &str, tools: &[Tool], pieces: &[Value]) -> Value {
    let mut p = ToolCallParser::new(format_by_name(name).unwrap(), tools.to_vec());
    let mut normal = String::new();
    let mut calls: Vec<(String, String)> = Vec::new();
    let mut apply = |d: sglang_function_call::Delta| {
        normal.push_str(&d.normal_text);
        for c in d.calls {
            while calls.len() <= c.index {
                calls.push(Default::default());
            }
            if let Some(n) = c.name {
                calls[c.index].0 = n;
            }
            calls[c.index].1.push_str(&c.arguments);
        }
    };
    for piece in pieces {
        apply(p.push(piece.as_str().unwrap()));
    }
    apply(p.finish());
    json!({
        "normal": normal,
        "calls": calls.iter().map(|(n, a)| json!({"name": n, "arguments": args(a)})).collect::<Vec<_>>(),
    })
}

/// The comparison's tolerances (parity/README.md): content text is
/// compared without surrounding whitespace, and JSON numbers by value
/// (`3` equals `3.0`).
fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => x.as_f64() == y.as_f64(),
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(a, b)| same(a, b))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len()
                && x.iter().all(|(k, v)| {
                    y.get(k).is_some_and(|w| {
                        if k == "normal" {
                            v.as_str().map(str::trim) == w.as_str().map(str::trim)
                        } else {
                            same(v, w)
                        }
                    })
                })
        }
        _ => a == b,
    }
}

/// `(parser, mode, text)` of every case where sglang-rs and SGLang differ.
fn differences() -> Vec<(String, String, String, Value, Value)> {
    let data = load("expected/tool_calls.json");
    let tools = Tool::from_openai(&data["tools"]).unwrap();
    let mut out = Vec::new();
    for case in data["cases"].as_array().unwrap() {
        let name = case["parser"].as_str().unwrap();
        let text = case["text"].as_str().unwrap();
        let mut modes = vec![("whole".to_string(), whole(name, &tools, text))];
        for s in data["steps"].as_array().unwrap() {
            let pieces = case["chunks"][s.to_string()].as_array().unwrap();
            modes.push((format!("stream_{s}"), streamed(name, &tools, pieces)));
        }
        for (mode, ours) in modes {
            let theirs = &case[&mode];
            if !same(&ours, theirs) {
                out.push((name.into(), mode, text.into(), ours, theirs.clone()));
            }
        }
    }
    out
}

#[test]
fn tool_call_parsers_match_sglang() {
    let diffs = differences();
    if let Ok(path) = std::env::var("PARITY_REPORT") {
        let report: Vec<Value> = diffs
            .iter()
            .map(|(n, m, t, ours, theirs)| {
                json!({"parser": n, "mode": m, "text": t, "ours": ours, "sglang": theirs})
            })
            .collect();
        std::fs::write(path, serde_json::to_string_pretty(&report).unwrap()).unwrap();
    }
    let known = load("known_differences.json");
    let known: Vec<(String, String)> = known["tool_calls"]
        .as_array()
        .unwrap()
        .iter()
        .map(|k| {
            (
                k["parser"].as_str().unwrap().to_string(),
                k["text"].as_str().unwrap().to_string(),
            )
        })
        .collect();
    let mut unexplained = Vec::new();
    for (n, m, t, _, _) in &diffs {
        if !known.iter().any(|(kn, kt)| kn == n && kt == t) {
            unexplained.push(format!("{n} {m} {t:?}"));
        }
    }
    assert!(
        unexplained.is_empty(),
        "differences not in known_differences.json:\n{}",
        unexplained.join("\n")
    );
    for (kn, kt) in &known {
        assert!(
            diffs.iter().any(|(n, _, t, _, _)| n == kn && t == kt),
            "{kn} {kt:?} is listed as a difference but now matches SGLang"
        );
    }
}
