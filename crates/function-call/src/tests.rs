use super::*;
use serde_json::json;

fn tools() -> Vec<Tool> {
    Tool::from_openai(&json!([
        {"type": "function", "function": {"name": "get_weather", "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"},
                           "metric": {"type": "boolean"}, "tags": {"type": "array"}}}}},
        {"type": "function", "function": {"name": "search", "parameters": {
            "type": "object", "properties": {"q": {"type": "string"}}}}},
    ]))
    .unwrap()
}

/// Streams `text` through the parser in pieces of `step` characters and
/// returns the content text and the calls rebuilt from the deltas.
fn stream(name: &str, text: &str, step: usize) -> (String, Vec<ToolCall>) {
    let mut p = ToolCallParser::new(format_by_name(name).unwrap(), tools());
    let chars: Vec<char> = text.chars().collect();
    let mut normal = String::new();
    let mut calls: Vec<ToolCall> = Vec::new();
    let mut apply = |d: Delta, normal: &mut String| {
        normal.push_str(&d.normal_text);
        for c in d.calls {
            if let Some(n) = c.name {
                assert_eq!(c.index, calls.len(), "indices count up");
                calls.push(ToolCall {
                    name: n,
                    arguments: String::new(),
                });
            }
            calls[c.index].arguments.push_str(&c.arguments);
        }
    };
    for piece in chars.chunks(step) {
        let s: String = piece.iter().collect();
        apply(p.push(&s), &mut normal);
    }
    apply(p.finish(), &mut normal);
    (normal, calls)
}

/// Checks one output against the expected calls, whole and streamed in
/// pieces of every size from 1 to 7 characters.
fn check(name: &str, text: &str, content: &str, expect: &[(&str, Value)]) {
    let format = format_by_name(name).unwrap();
    let (normal, calls) = parse_complete(format.as_ref(), &tools(), text);
    assert_eq!(normal, content, "{name}: content");
    assert_eq!(calls.len(), expect.len(), "{name}: {calls:?}");
    for (c, (n, args)) in calls.iter().zip(expect) {
        assert_eq!(c.name, *n);
        let got: Value = serde_json::from_str(&c.arguments)
            .unwrap_or_else(|e| panic!("{name}: bad arguments {:?}: {e}", c.arguments));
        assert_eq!(&got, args, "{name}");
    }
    for step in 1..8 {
        let (s_normal, s_calls) = stream(name, text, step);
        assert_eq!(s_normal.trim(), content, "{name} step {step}: content");
        assert_eq!(s_calls, calls, "{name} step {step}");
    }
}

fn weather() -> Value {
    json!({"city": "Paris", "days": 3})
}

#[test]
fn hermes_and_qwen() {
    let text = "Let me check.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": 3}}\n</tool_call>\n<tool_call>\n{\"name\": \"search\", \"arguments\": {\"q\": \"a \\\"b\\\" </tool_call>\"}}\n</tool_call>";
    for name in ["hermes", "qwen", "qwen25"] {
        check(
            name,
            text,
            "Let me check.",
            &[
                ("get_weather", weather()),
                ("search", json!({"q": "a \"b\" </tool_call>"})),
            ],
        );
    }
    // Plain text passes through, even with a lone `<`.
    check("hermes", "1 < 2 and <tool", "1 < 2 and <tool", &[]);
}

#[test]
fn unknown_tools_are_dropped() {
    let text = "<tool_call>{\"name\": \"rm_rf\", \"arguments\": {}}</tool_call><tool_call>{\"name\": \"search\", \"arguments\": {\"q\": \"x\"}}</tool_call>";
    check("hermes", text, "", &[("search", json!({"q": "x"}))]);
}

#[test]
fn llama3() {
    let text = "<|python_tag|>{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\", \"days\": 3}};{\"name\": \"search\", \"parameters\": {\"q\": \"x\"}}";
    check(
        "llama3",
        text,
        "",
        &[("get_weather", weather()), ("search", json!({"q": "x"}))],
    );
    // Without the tag, a leading object is a call; other text is content.
    check(
        "llama3",
        "  {\"name\": \"search\", \"parameters\": {\"q\": \"y\"}}",
        "",
        &[("search", json!({"q": "y"}))],
    );
    check(
        "llama3",
        "Sure, {braces} here.",
        "Sure, {braces} here.",
        &[],
    );
}

#[test]
fn mistral() {
    let text = "[TOOL_CALLS] [{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": 3}}, {\"name\": \"search\", \"arguments\": {\"q\": \"x\"}}]";
    check(
        "mistral",
        text,
        "",
        &[("get_weather", weather()), ("search", json!({"q": "x"}))],
    );
    let compact = "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\", \"days\": 3}[TOOL_CALLS]search[ARGS]{\"q\": \"x\"}";
    check(
        "mistral",
        compact,
        "",
        &[("get_weather", weather()), ("search", json!({"q": "x"}))],
    );
}

#[test]
fn deepseek() {
    let v3 = "Hi<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather\n```json\n{\"city\": \"Paris\", \"days\": 3}\n```<｜tool▁call▁end｜>\n<｜tool▁call▁begin｜>function<｜tool▁sep｜>search\n```json\n{\"q\": \"x\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>";
    check(
        "deepseekv3",
        v3,
        "Hi",
        &[("get_weather", weather()), ("search", json!({"q": "x"}))],
    );
    let v31 = "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{\"city\": \"Paris\", \"days\": 3}<｜tool▁call▁end｜><｜tool▁call▁begin｜>search<｜tool▁sep｜>{\"q\": \"x\"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>";
    check(
        "deepseekv31",
        v31,
        "",
        &[("get_weather", weather()), ("search", json!({"q": "x"}))],
    );
}

#[test]
fn kimi_k2() {
    let text = "ok<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{\"city\": \"Paris\", \"days\": 3}<|tool_call_end|><|tool_call_begin|>functions.search:1<|tool_call_argument_begin|>{\"q\": \"x\"}<|tool_call_end|><|tool_calls_section_end|>";
    check(
        "kimi_k2",
        text,
        "ok",
        &[("get_weather", weather()), ("search", json!({"q": "x"}))],
    );
}

#[test]
fn glm_converts_by_schema() {
    let text = "<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n<arg_key>days</arg_key>\n<arg_value>3</arg_value>\n<arg_key>metric</arg_key>\n<arg_value>True</arg_value>\n</tool_call>";
    check(
        "glm",
        text,
        "",
        &[(
            "get_weather",
            json!({"city": "Paris", "days": 3, "metric": true}),
        )],
    );
    // A string-typed value that looks like a number stays a string.
    check(
        "glm",
        "<tool_call>search\n<arg_key>q</arg_key>\n<arg_value>42</arg_value>\n</tool_call>",
        "",
        &[("search", json!({"q": "42"}))],
    );
}

#[test]
fn qwen3_coder() {
    let text = "I'll look.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=tags>\n[\"a\", \"b\"]\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=search>\n<parameter=q>\nline 1\nline 2\n</parameter>\n</function>\n</tool_call>";
    check(
        "qwen3_coder",
        text,
        "I'll look.",
        &[
            (
                "get_weather",
                json!({"city": "Paris", "days": 3, "tags": ["a", "b"]}),
            ),
            ("search", json!({"q": "line 1\nline 2"})),
        ],
    );
}

#[test]
fn pythonic() {
    let text = "[get_weather(city='Paris', days=3), search(q=\"it's (x)\")]";
    check(
        "pythonic",
        text,
        "",
        &[
            ("get_weather", weather()),
            ("search", json!({"q": "it's (x)"})),
        ],
    );
    check(
        "pythonic",
        "<|python_start|>[search(q=[1, 2.5, None, True])]<|python_end|>",
        "",
        &[("search", json!({"q": [1, 2.5, null, true]}))],
    );
    check("pythonic", "No calls [here].", "No calls [here].", &[]);
}

#[test]
fn json_array_for_forced_tool_choice() {
    let text = "[{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\", \"days\": 3}}, {\"name\": \"search\", \"parameters\": {\"q\": \"x\"}}]";
    check(
        "json_array",
        text,
        "",
        &[("get_weather", weather()), ("search", json!({"q": "x"}))],
    );
}

#[test]
fn arguments_stream_before_the_call_ends() {
    let mut p = ToolCallParser::new(format_by_name("hermes").unwrap(), tools());
    let d = p.push("<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"ci");
    assert_eq!(d.calls.len(), 1);
    assert_eq!(d.calls[0].name.as_deref(), Some("get_weather"));
    assert_eq!(d.calls[0].arguments, "{\"ci");
    let d = p.push("ty\": \"Rome\"}}");
    assert_eq!(d.calls[0].name, None);
    assert_eq!(d.calls[0].arguments, "ty\": \"Rome\"}");
    assert!(p.push("</tool_call>").calls.is_empty());
    assert!(p.has_calls());
}

#[test]
fn required_schema_shapes() {
    let t = tools();
    let s = required_schema(&t, None, true).unwrap();
    assert_eq!(s["minItems"], 1);
    assert_eq!(s["items"]["anyOf"].as_array().unwrap().len(), 2);
    let s = required_schema(&t, Some("search"), false).unwrap();
    assert_eq!(s["maxItems"], 1);
    assert_eq!(s["items"]["properties"]["name"]["enum"][0], "search");
    assert!(required_schema(&t, Some("nope"), true).is_none());
    assert!(Tool::from_openai(&json!([{"type": "function", "function": {}}])).is_err());
}
