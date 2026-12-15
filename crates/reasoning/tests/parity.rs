//! Compares the reasoning parsers with SGLang's on the inputs recorded in
//! `parity/expected/reasoning.json` (made by `parity/reasoning.py`, which
//! runs SGLang's own Python parsers). Cases listed under `reasoning` in
//! `parity/known_differences.json` must still differ; every other case must
//! match exactly. See `parity/README.md`.

use std::sync::Arc;

use serde_json::{json, Value};
use sglang_reasoning::{ReasoningParser, ResponseTemplate};

fn load(file: &str) -> Value {
    let path = format!("{}/../../parity/{file}", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap()
}

/// The parser for a case: by name, with the request's `reasoning_effort`
/// or the checkpoint's `response_template` when the case gives one.
fn parser(name: &str, requested: bool, options: &Value) -> Option<ReasoningParser> {
    if let Some(t) = options.get("response_template") {
        let t = ResponseTemplate::from_json(t).expect("template loads");
        return Some(ReasoningParser::with_response_template(
            Arc::new(t),
            true,
            None,
        ));
    }
    let effort = options.get("reasoning_effort").and_then(Value::as_str);
    let spec = sglang_reasoning::spec(name)?.for_effort(effort);
    Some(ReasoningParser::from_spec(spec, requested, true, None))
}

/// `(parser, requested, mode, text, ours, sglang)` of every difference, and
/// the SGLang parsers sglang-rs does not have.
#[allow(clippy::type_complexity)]
fn differences() -> (
    Vec<(String, bool, String, String, Value, Value)>,
    Vec<String>,
) {
    let data = load("expected/reasoning.json");
    let mut out = Vec::new();
    let mut missing = Vec::new();
    for case in data["cases"].as_array().unwrap() {
        let name = case["parser"].as_str().unwrap();
        let requested = case["requested"].as_bool().unwrap();
        let text = case["text"].as_str().unwrap();
        let options = &case["options"];
        let Some(mut p) = parser(name, requested, options) else {
            if !missing.iter().any(|m| m == name) {
                missing.push(name.to_string());
            }
            continue;
        };
        let w = p.parse_complete(text);
        let mut modes = vec![(
            "whole".to_string(),
            json!({"reasoning": w.reasoning, "normal": w.normal}),
        )];
        for s in data["steps"].as_array().unwrap() {
            let mut p = parser(name, requested, options).unwrap();
            let mut all = sglang_reasoning::Parsed::default();
            for piece in case["chunks"][s.to_string()].as_array().unwrap() {
                all.extend(p.push(piece.as_str().unwrap()));
            }
            all.extend(p.finish());
            modes.push((
                format!("stream_{s}"),
                json!({"reasoning": all.reasoning, "normal": all.normal}),
            ));
        }
        for (mode, ours) in modes {
            if ours != case[&mode] {
                let theirs = case[&mode].clone();
                out.push((name.into(), requested, mode, text.into(), ours, theirs));
            }
        }
    }
    (out, missing)
}

#[test]
fn reasoning_parsers_match_sglang() {
    let (diffs, missing) = differences();
    if let Ok(path) = std::env::var("PARITY_REPORT") {
        let report: Vec<Value> = diffs
            .iter()
            .map(|(n, r, m, t, ours, theirs)| {
                json!({"parser": n, "requested": r, "mode": m, "text": t, "ours": ours, "sglang": theirs})
            })
            .collect();
        std::fs::write(
            path,
            serde_json::to_string_pretty(&json!({"diffs": report, "missing": missing})).unwrap(),
        )
        .unwrap();
    }
    let known = load("known_differences.json");
    let listed = |n: &str, r: bool, t: &str| {
        known["reasoning"]
            .as_array()
            .unwrap()
            .iter()
            .any(|k| k["parser"] == n && k["requested"] == r && k["text"] == t)
    };
    let unexplained: Vec<String> = diffs
        .iter()
        .filter(|(n, r, _, t, _, _)| !listed(n, *r, t))
        .map(|(n, r, m, t, _, _)| format!("{n} requested={r} {m} {t:?}"))
        .collect();
    assert!(
        unexplained.is_empty(),
        "differences not in known_differences.json:\n{}",
        unexplained.join("\n")
    );
    for k in known["reasoning"].as_array().unwrap() {
        assert!(
            diffs
                .iter()
                .any(|(n, r, _, t, _, _)| k["parser"] == n.as_str()
                    && k["requested"] == *r
                    && k["text"] == t.as_str()),
            "{k} is listed as a difference but now matches SGLang"
        );
    }
    let not_ported: Vec<&str> = known["reasoning_not_ported"]
        .as_array()
        .map(|a| a.iter().filter_map(|v| v["parser"].as_str()).collect())
        .unwrap_or_default();
    assert_eq!(
        missing, not_ported,
        "SGLang reasoning parsers sglang-rs lacks"
    );
}
