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
    dump_case(name, text);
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
        assert_eq!(
            s_normal.trim(),
            content.trim(),
            "{name} step {step}: content"
        );
        assert_eq!(s_calls, calls, "{name} step {step}");
    }
}

/// With `SGLANG_RS_DUMP_CASES=<file>`, appends each checked input to the
/// file as a JSON line, for the SGLang comparison in `parity/`.
fn dump_case(name: &str, text: &str) {
    if let Ok(path) = std::env::var("SGLANG_RS_DUMP_CASES") {
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .unwrap();
        writeln!(f, "{}", json!({"parser": name, "text": text})).unwrap();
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
    // Without the tag, an object at the very start is a call; other text,
    // leading whitespace included (as in SGLang), is content.
    check(
        "llama3",
        "{\"name\": \"search\", \"parameters\": {\"q\": \"y\"}}",
        "",
        &[("search", json!({"q": "y"}))],
    );
    let spaced = "  {\"name\": \"search\", \"parameters\": {\"q\": \"y\"}}";
    check("llama3", spaced, spaced, &[]);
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

fn search(q: &str) -> Value {
    json!({ "q": q })
}

/// DSML text with the given tag prefix (`<｜DSML｜` + `name`).
fn dsml(section: &str, sp: &str) -> String {
    let t = |n: &str| format!("<｜DSML｜{sp}{n}");
    let c = |n: &str| format!("</｜DSML｜{sp}{n}>");
    format!(
        "Let me check.\n\n{open}>\n{inv} name=\"get_weather\">\n{par} name=\"city\" string=\"true\">Paris{pc}\n{par} name=\"days\" string=\"false\">3{pc}\n{ic}\n{inv} name=\"search\">\n{{\"q\": \"rust\"}}\n{ic}\n{inv} name=\"search\"/>\n{close}",
        open = t(section),
        close = c(section),
        inv = t("invoke"),
        ic = c("invoke"),
        par = t("parameter"),
        pc = c("parameter"),
    )
}

#[test]
fn deepseek_dsml() {
    let expect = [
        ("get_weather", weather()),
        ("search", search("rust")),
        ("search", json!({})),
    ];
    check(
        "deepseekv32",
        &dsml("function_calls", ""),
        "Let me check.",
        &expect,
    );
    check(
        "deepseekv4",
        &dsml("tool_calls", ""),
        "Let me check.",
        &expect,
    );
    check("deepseekv41", &dsml("calls", " "), "Let me check.", &expect);
}

#[test]
fn gigachat() {
    let text = "Sure.\n<｜GCML｜tool_calls>\n<｜GCML｜invoke name=\"get_weather\">\n<｜GCML｜parameter name=\"city\" string=\"true\">Paris</｜GCML｜parameter>\n<｜GCML｜parameter name=\"days\" string=\"false\">3</｜GCML｜parameter>\n</｜GCML｜invoke>\n<｜GCML｜invoke name=\"search\">\n<｜GCML｜parameter name=\"q\" string=\"true\"> x </｜GCML｜parameter>\n</｜GCML｜invoke>\n</｜GCML｜tool_calls>";
    for name in ["gigachat35", "gigachat4"] {
        check(
            name,
            text,
            "Sure.",
            &[("get_weather", weather()), ("search", search(" x "))],
        );
    }
    let text = "Sure.<|message_sep|>function call<|role_sep|>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": 3}}";
    check("gigachat3", text, "Sure.", &[("get_weather", weather())]);
    let text = "<|function_call|>{\"name\": \"search\", \"arguments\": {\"q\": \"a\"}}";
    check("gigachat3", text, "", &[("search", search("a"))]);
}

#[test]
fn minimax_ernie_dots_step3_invoke_formats() {
    let body = "<invoke name=\"get_weather\">\n<parameter name=\"city\">Paris</parameter>\n<parameter name=\"days\">3</parameter>\n<parameter name=\"metric\">yes</parameter>\n</invoke>\n<invoke name=\"search\">\n<parameter name=\"q\">\n rust lang \n</parameter>\n</invoke>";
    let typed = json!({"city": "Paris", "days": 3, "metric": true});
    for (name, tag) in [
        ("minimax-m2", "minimax:tool_call"),
        ("ernie55", "ernie:tool_call"),
    ] {
        let text = format!("Checking.\n<{tag}>\n{body}\n</{tag}>");
        check(
            name,
            &text,
            "Checking.",
            &[
                ("get_weather", typed.clone()),
                ("search", search(" rust lang ")),
            ],
        );
    }
    // Dots: bare or quoted names, trimmed values.
    let text = "Hi<dots_function_call>\n<invoke name=get_weather>\n<parameter name=city> Paris </parameter>\n<parameter name='days'>3</parameter>\n</invoke>\n</dots_function_call><dots_function_call><invoke name=\"search\"><parameter name=\"q\">x</parameter></invoke></dots_function_call>";
    check(
        "dots",
        text,
        "Hi",
        &[("get_weather", weather()), ("search", search("x"))],
    );
    let text = "<｜tool_calls_begin｜>\n<｜tool_call_begin｜>function<｜tool_sep｜><steptml:invoke name=\"get_weather\">\n<steptml:parameter name=\"city\">Paris</steptml:parameter>\n<steptml:parameter name=\"days\">3</steptml:parameter>\n</steptml:invoke><｜tool_call_end｜>\n<｜tool_call_begin｜>function<｜tool_sep｜><steptml:invoke name=\"search\">\n<steptml:parameter name=\"q\">rust</steptml:parameter>\n</steptml:invoke><｜tool_call_end｜>\n<｜tool_calls_end｜>";
    check(
        "step3",
        text,
        "",
        &[("get_weather", weather()), ("search", search("rust"))],
    );
}

#[test]
fn minicpm5_cdata_and_entities() {
    let text = "Ok <function name=\"get_weather\"><param name=\"city\"><![CDATA[New </param> York]]></param><param name=\"days\">3</param></function>\n<function name='search'><param name=\"q\">a &amp; b</param></function>";
    check(
        "minicpm5",
        text,
        "Ok",
        &[
            (
                "get_weather",
                json!({"city": "New </param> York", "days": 3}),
            ),
            ("search", search("a & b")),
        ],
    );
}

#[test]
fn glm47_family() {
    let text = "<tool_call>get_weather<arg_key>city</arg_key><arg_value>\"Paris\"</arg_value><arg_key>days</arg_key><arg_value>3</arg_value></tool_call><tool_call>search<arg_key>q</arg_key><arg_value>[1]</arg_value></tool_call>";
    for name in ["glm47", "flint"] {
        check(
            name,
            text,
            "",
            &[("get_weather", weather()), ("search", search("[1]"))],
        );
    }
    // IQuest keeps string arguments exactly as written.
    let text = "<iquest_tool_call>get_weather<arg_key>city</arg_key><arg_value>\"Paris\"</arg_value><arg_key>days</arg_key><arg_value>3</arg_value></iquest_tool_call>";
    check(
        "iquest_q1",
        text,
        "",
        &[("get_weather", json!({"city": "\"Paris\"", "days": 3}))],
    );
    let text = "x<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>\nParis\n</arg_value>\n<arg_key>days</arg_key>\n<arg_value>3</arg_value>\n</tool_call><tool_call>search\n<arg_key>q</arg_key>\n<arg_value>UTC</arg_value>\n</tool_call>";
    check(
        "poolside_v1",
        text,
        "x",
        &[("get_weather", weather()), ("search", search("UTC"))],
    );
    for name in ["ling3", "glm"] {
        let text =
            "<tool_call>\nsearch\n<arg_key>q</arg_key>\n<arg_value>rust</arg_value>\n</tool_call>";
        check(name, text, "", &[("search", search("rust"))]);
    }
}

#[test]
fn spark25_sends_compact_arguments() {
    let text = "<tool_call>get_weather\n<arg_key>city</arg_key><arg_value>Paris</arg_value>\n<arg_key>days</arg_key><arg_value>3.0</arg_value>\n<arg_key>metric</arg_key><arg_value>NULL</arg_value>\n</tool_call>";
    let expect = json!({"city": "Paris", "days": 3, "metric": null});
    check("spark25", text, "", &[("get_weather", expect)]);
    let f = format_by_name("spark25").unwrap();
    let (_, calls) = parse_complete(f.as_ref(), &tools(), text);
    assert_eq!(
        calls[0].arguments,
        r#"{"city":"Paris","days":3,"metric":null}"#
    );
}

#[test]
fn hunyuan_k2_horizon_xing() {
    let text = "Sure\n<tool_calls>\n<tool_call>get_weather<tool_sep>\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n<arg_key>days</arg_key>\n<arg_value>3</arg_value>\n</tool_call>\n<tool_call>search<tool_sep>\n<arg_key>q</arg_key>\n<arg_value>a b</arg_value>\n</tool_call>\n</tool_calls>";
    check(
        "hunyuan",
        text,
        "Sure",
        &[("get_weather", weather()), ("search", search("a b"))],
    );

    let text = "<ifm|tool_calls><ifm|tool_call>get_weather<ifm|arg_key>city</ifm|arg_key><ifm|arg_type>string</ifm|arg_type><ifm|arg_value>Paris</ifm|arg_value><ifm|arg_key>days</ifm|arg_key><ifm|arg_value>3</ifm|arg_value><ifm|arg_key>extra</ifm|arg_key><ifm|arg_type>number</ifm|arg_type><ifm|arg_value>2.5</ifm|arg_value></ifm|tool_call><ifm|tool_call>{\"name\": \"search\", \"arguments\": {\"q\": \"UTC\"}}</ifm|tool_call></ifm|tool_calls>";
    check(
        "k2_horizon",
        text,
        "",
        &[
            (
                "get_weather",
                json!({"city": "Paris", "days": 3, "extra": 2.5}),
            ),
            ("search", search("UTC")),
        ],
    );

    let text = "<tool_call>get_weather<param_key>city</param_key> <param_value> Paris </param_value><param_key>days</param_key><param_value>3</param_value></tool_call><tool_call>{\"name\": \"search\", \"arguments\": {\"q\": \"a\"}}</tool_call><tool_call>search{\"q\": \"b\"}</tool_call>";
    check(
        "xing4_0",
        text,
        "",
        &[
            ("get_weather", weather()),
            ("search", search("a")),
            ("search", search("b")),
        ],
    );
}

#[test]
fn json_payload_formats() {
    let text = "Hi<|action_start|> <|plugin|>\n{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\", \"days\": 3}}<|action_end|><|action_start|> <|plugin|>\n{\"name\": \"search\", \"parameters\": {\"q\": \"x\"}}<|action_end|>";
    check(
        "interns1",
        text,
        "Hi",
        &[("get_weather", weather()), ("search", search("x"))],
    );

    let text = "Plan.<|START_ACTION|>[{\"tool_call_id\": \"0\", \"tool_name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\", \"days\": 3}}, {\"tool_call_id\": \"1\", \"tool_name\": \"search\", \"parameters\": {\"q\": \"x\"}}]<|END_ACTION|>";
    check(
        "cohere_command4",
        text,
        "Plan.",
        &[("get_weather", weather()), ("search", search("x"))],
    );

    let text = "<|tools_prefix|>[{\"get_weather\": {\"city\": \"Paris\", \"days\": 3}}, {\"search\": {\"q\": \"x\"}}]<|tools_suffix|>";
    check(
        "apertus2509",
        text,
        "",
        &[("get_weather", weather()), ("search", search("x"))],
    );

    let text = "Hm<tool_call>\n{\"name\": \"search\", \"arguments\": {\"q\": \"x\"}}\n</tool_call>";
    check("trinity", text, "Hm", &[("search", search("x"))]);
}

#[test]
fn lfm2_pythonic_or_json() {
    let text = "Ok<|tool_call_start|>[get_weather(city=\"Paris\", days=3), search(q='x')]<|tool_call_end|>";
    check(
        "lfm2",
        text,
        "Ok",
        &[("get_weather", weather()), ("search", search("x"))],
    );
    let text = "<|tool_call_start|>[{\"name\": \"search\", \"arguments\": {\"q\": \"x\"}}]<|tool_call_end|>";
    check("lfm2", text, "", &[("search", search("x"))]);
}

#[test]
fn gemma4_object_syntax() {
    let text = "Sure<|tool_call>call:get_weather{city:<|\"|>Paris, France<|\"|>,days:3,tags:[<|\"|>a<|\"|>,b],metric:true}<tool_call|><|tool_call>call:search{q:<|\"|>x}<|\"|>}<tool_call|>";
    check(
        "gemma4",
        text,
        "Sure",
        &[
            (
                "get_weather",
                json!({"city": "Paris, France", "days": 3, "tags": ["a", "b"], "metric": true}),
            ),
            ("search", search("x}")),
        ],
    );
}

#[test]
fn kimi_k3_tags() {
    let text = "<|open|>tools<|sep|><|open|>call tool=\"get_weather\" index=\"1\"<|sep|><|open|>argument key=\"city\" type=\"string\"<|sep|>Paris<|close|>argument<|sep|><|open|>argument key=\"days\" type=\"number\"<|sep|>3<|close|>argument<|sep|><|close|>call<|sep|><|open|>call tool=\"search\" index=\"2\"<|sep|><|open|>argument key=\"q\"<|sep|>&quot;x&quot;<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|>";
    check(
        "kimi_k3",
        text,
        "",
        &[
            ("get_weather", weather()),
            ("search", search("&quot;x&quot;")),
        ],
    );
}

#[test]
fn minimax_m3_nested_elements() {
    let ns = "]<]minimax[>[";
    let text = format!(
        "Ok\n{ns}<tool_call>{ns}<invoke name=\"get_weather\">{ns}<city> Paris {ns}</city>{ns}<days>3{ns}</days>\n{ns} <tags>{ns}<item>a{ns}</item>{ns}<item>true{ns}</item>{ns}</tags>{ns}</invoke>{ns}<invoke name=\"search\">{ns}<q>null{ns}</q>{ns}</invoke>{ns}</tool_call>"
    );
    check(
        "minimax-m3",
        &text,
        "Ok",
        &[
            (
                "get_weather",
                json!({"city": "Paris", "days": 3, "tags": ["a", true]}),
            ),
            ("search", search("null")),
        ],
    );
}

#[test]
fn qwen3_coder_aliases_and_zyphra() {
    let calls = "<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>";
    let text = format!("Ok\n<tool_call>\n{calls}\n</tool_call>");
    for name in [
        "qwen4",
        "step3p5",
        "step5",
        "nanbeige",
        "granite_toolcall_parser",
    ] {
        check(name, &text, "Ok", &[("get_weather", weather())]);
    }
    // MiMo keeps the value's newlines, as SGLang's detector does.
    check(
        "mimo",
        &text,
        "Ok",
        &[("get_weather", json!({"city": "\nParis\n", "days": 3}))],
    );
    let text = format!("Ok\n<zyphra_tool_call>\n{calls}\n</zyphra_tool_call>");
    check("zyphra_xml", &text, "Ok", &[("get_weather", weather())]);
}

/// One Beam call: its opener and parameter tags (`(key, value)`).
fn beam_call(name: &str, params: &[(&str, &str)]) -> String {
    let tags: Vec<String> = params
        .iter()
        .map(|(k, v)| format!("<rfl:parameter name=\"{k}\">\n{v}\n</rfl:parameter>"))
        .collect();
    format!(
        " to={name}<|channel|>analysis <|constrain|>xml<|message|>{}",
        tags.join("\n")
    )
}

#[test]
fn beam_response_template() {
    // Reasoning, then two calls; a string value may hold markup, even the
    // closing tag (only a newline before it ends the value).
    let text = format!(
        "<|channel|>analysis<|message|>Let me check.<|end|><|start|>assistant{}<|end|><|start|>assistant{}<|call|>",
        beam_call(
            "get_weather",
            &[("city", "Paris"), ("days", "3"), ("tags", "[\"a\", {\"b\": [1, 2]}]")]
        ),
        beam_call("search", &[("q", "a <b>\"x\"</b> </rfl:parameter>")]),
    );
    check(
        "beam",
        &text,
        "<|channel|>analysis<|message|>Let me check.<|end|><|start|>assistant",
        &[
            (
                "get_weather",
                json!({"city": "Paris", "days": 3, "tags": ["a", {"b": [1, 2]}]}),
            ),
            ("search", json!({"q": "a <b>\"x\"</b> </rfl:parameter>"})),
        ],
    );
    // A call to an unknown tool is dropped; a tag without its closing tag
    // ends at the next one; values are cast by the schema; the answer after
    // the calls is content.
    let text = format!(
        "Hi{}<|end|><|start|>assistant to=get_weather<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name=\"metric\">\ntrue\n<rfl:parameter name=\"days\">\n4.0\n</rfl:parameter><|call|><|start|>assistant<|channel|>final<|message|>Done.<|return|>",
        beam_call("rm", &[("path", "/")]),
    );
    check(
        "beam",
        &text,
        "Hi<|start|>assistant<|channel|>final<|message|>Done.<|return|>",
        &[("get_weather", json!({"metric": true, "days": 4}))],
    );
    // An output that stops after `<|end|>` still closes its call.
    let text = format!("Calling.{}<|end|>", beam_call("search", &[("q", "42")]));
    check("beam", &text, "Calling.", &[("search", json!({"q": "42"}))]);
    // Casts as Python's `int`, `float` and `json.loads`; string arguments
    // keep their spaces, and text that does not cast stays text.
    let text = format!(
        "{}<|call|>",
        beam_call(
            "get_weather",
            &[
                ("city", "  Paris "),
                ("days", "+7"),
                ("metric", "0"),
                ("tags", "not json")
            ]
        )
    );
    check(
        "beam",
        &text,
        "",
        &[(
            "get_weather",
            json!({"city": "  Paris ", "days": 7, "metric": false, "tags": "not json"}),
        )],
    );
    let plain = "Use the to= syntax, to=me later.";
    check("beam", plain, plain, &[]);
}

#[test]
fn muse_channels() {
    let text = "to=self<|message|>I should look this up.<|eom|>\n<|start|>assistant to=functions.get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n<atem:parameter name=\"days\">3</atem:parameter>\n</atem:invoke>\n<atem:invoke name=\"search\">\n<atem:parameter name=\"q\">a <b>\"x\"</b> {\"k\": [1]}</atem:parameter>\n</atem:invoke>\n<atem:invoke name=\"rm_rf\"><atem:parameter name=\"p\">/</atem:parameter></atem:invoke>\n<atem:invoke name=\"get_weather\"><atem:parameter name=\"tags\">[\"a\", {\"b\": null}]</atem:parameter><atem:parameter name=\"metric\">true</atem:parameter></atem:invoke>\n</atem:function_calls><|eom|>";
    check(
        "muse",
        text,
        "I should look this up.",
        &[
            ("get_weather", weather()),
            ("search", json!({"q": "a <b>\"x\"</b> {\"k\": [1]}"})),
            (
                "get_weather",
                json!({"tags": ["a", {"b": null}], "metric": true}),
            ),
        ],
    );
    // Prose and commentary are content; a namespaced name is resolved; a
    // value that is JSON is sent as JSON.
    let text = "Sure.<|eom|><|start|>assistant to=commentary<|message|> Checking now.<|eom|><|start|>assistant to=functions.search<|message|><atem:function_calls><atem:invoke name=\"functions.search\"><atem:parameter name=\"q\">{\"a\": [1, {\"b\": \"<x>\"}]}</atem:parameter></atem:invoke></atem:function_calls><|eom|>";
    check(
        "muse",
        text,
        "Sure. Checking now.",
        &[("search", json!({"q": {"a": [1, {"b": "<x>"}]}}))],
    );
    // A header without a recipient is the answer's.
    let text = "<|start|>assistant<|message|>Hi.<|eom|><|start|>assistant to=search<|message|><atem:invoke name=\"search\"><atem:parameter name=\"q\">\"quoted\"</atem:parameter></atem:invoke><|eom|>";
    check("muse", text, "Hi.", &[("search", json!({"q": "quoted"}))]);
    check("muse", "The weather is fine.", "The weather is fine.", &[]);
}

#[test]
fn inkling_control_tokens() {
    let text = "Let me check.<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\": \"get_weather\", \"args\": {\"city\": \"Paris\", \"days\": 3}}<|end_message|><|message_model|>search<|content_invoke_tool_json|>{\"name\":\"search\",\"args\":{\"q\":\"a <|end|> \\\"b\\\" {x}\"}}<|end_message|><|message_model|>rm_rf<|content_invoke_tool_json|>{\"name\":\"rm_rf\",\"args\":{}}<|end_message|>";
    // Inkling sends calls to undeclared tools too.
    for name in ["inkling", "inkling2"] {
        check(
            name,
            text,
            "Let me check.",
            &[
                ("get_weather", weather()),
                ("search", json!({"q": "a <|end|> \"b\" {x}"})),
                ("rm_rf", json!({})),
            ],
        );
    }
    // A raw-text call has no name; control tokens leave the content.
    let text = "<|message_model|><|content_text|>Hello there.<|end_message|><|message_model|><|content_invoke_tool_text|>look up the weather<|end_message|>";
    check(
        "inkling",
        text,
        "Hello there.",
        &[("", json!({"text": "look up the weather"}))],
    );
    // Text after a call is content.
    let text = "Plan:<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\": \"get_weather\", \"args\": {\"tags\": [\"a\", {\"b\": [1, 2]}]}}<|end_message|> after";
    check(
        "inkling2",
        text,
        "Plan: after",
        &[("get_weather", json!({"tags": ["a", {"b": [1, 2]}]}))],
    );
    // A payload with a stray control token is recovered.
    let text = "<|message_model|>search<|content_invoke_tool_json|>{\"name\": \"search\",<|content_text|> \"args\": {\"q\": \"x\"}}<|end_message|>";
    check("inkling", text, "", &[("search", json!({"q": "x"}))]);
}

#[test]
fn every_listed_parser_has_a_format() {
    for name in PARSER_NAMES {
        assert!(format_by_name(name).is_some(), "{name}");
    }
}

/// Streams `text` in pieces of `step` characters with each `<|…|>` token
/// kept whole, as a tokenizer emits gpt-oss's Harmony tokens.
fn stream_tokens(name: &str, text: &str, step: usize) -> (String, Vec<ToolCall>) {
    let mut pieces = Vec::new();
    let mut plain = String::new();
    let mut rest = text;
    let flush = |plain: &mut String, pieces: &mut Vec<String>| {
        let chars: Vec<char> = plain.chars().collect();
        pieces.extend(chars.chunks(step).map(|c| c.iter().collect::<String>()));
        plain.clear();
    };
    while let Some(c) = rest.chars().next() {
        let tok = rest
            .starts_with("<|")
            .then(|| rest.find("|>").map(|e| &rest[..e + 2]))
            .flatten();
        if let Some(t) = tok {
            flush(&mut plain, &mut pieces);
            pieces.push(t.to_string());
            rest = &rest[t.len()..];
        } else {
            plain.push(c);
            rest = &rest[c.len_utf8()..];
        }
    }
    flush(&mut plain, &mut pieces);
    let mut p = ToolCallParser::new(format_by_name(name).unwrap(), tools());
    let mut normal = String::new();
    let mut calls: Vec<ToolCall> = Vec::new();
    for d in pieces
        .iter()
        .map(|s| p.push(s))
        .collect::<Vec<_>>()
        .into_iter()
        .chain([p.finish()])
    {
        normal.push_str(&d.normal_text);
        for c in d.calls {
            assert_eq!(c.index, calls.len(), "calls come whole");
            calls.push(ToolCall {
                name: c.name.unwrap(),
                arguments: c.arguments,
            });
        }
    }
    (normal, calls)
}

/// A gpt-oss output: the whole parse gives `whole` and the calls
/// `expect`; streaming with whole tokens gives `streamed` and the calls
/// `stream_calls` (SGLang's two readings differ for some outputs).
fn check_gpt_oss(
    text: &str,
    whole: &str,
    expect: &[(&str, Value)],
    streamed: &str,
    stream_calls: &[(&str, Value)],
) {
    dump_case("gpt-oss", text);
    let (normal, calls) = parse_complete(&gpt_oss::GptOss, &tools(), text);
    assert_eq!(normal, whole, "{text:?}");
    let named = |calls: &[ToolCall]| -> Vec<(String, Value)> {
        calls
            .iter()
            .map(|c| (c.name.clone(), serde_json::from_str(&c.arguments).unwrap()))
            .collect()
    };
    let want = |e: &[(&str, Value)]| -> Vec<(String, Value)> {
        e.iter().map(|(n, v)| (n.to_string(), v.clone())).collect()
    };
    assert_eq!(named(&calls), want(expect), "{text:?}");
    for step in 1..8 {
        let (s_normal, s_calls) = stream_tokens("gpt-oss", text, step);
        assert_eq!(s_normal, streamed, "{text:?} step {step}");
        assert_eq!(named(&s_calls), want(stream_calls), "{text:?} step {step}");
    }
}

#[test]
fn gpt_oss_harmony_channels() {
    let weather_call = |args: &str| {
        format!("<|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{args}<|call|>")
    };
    let paris = "{\"city\": \"Paris\", \"days\": 3}";
    // Reasoning, then a call.
    let text = format!(
        "<|channel|>analysis<|message|>Need the weather.<|end|>{}",
        weather_call(paris)
    );
    check_gpt_oss(
        &text,
        "",
        &[("get_weather", weather())],
        "",
        &[("get_weather", weather())],
    );
    // A commentary preamble before the call is content.
    let text = format!(
        "<|start|>assistant<|channel|>commentary<|message|>Let me check the weather.<|end|>{}",
        weather_call(paris)
    );
    check_gpt_oss(
        &text,
        "Let me check the weather.",
        &[("get_weather", weather())],
        "Let me check the weather.",
        &[("get_weather", weather())],
    );
    // Several calls, nested arguments, and a call to an undeclared tool,
    // which is dropped.
    let nested = json!({"city": "Paris", "tags": ["a", {"b": [1, 2]}]});
    let text = format!(
        "{}<|start|>assistant<|channel|>commentary to=functions.rm_rf <|constrain|>json<|message|>{{\"path\": \"/\"}}<|call|><|start|>assistant<|channel|>commentary to=functions.search <|constrain|>json<|message|>{{\"q\": \"rust\"}}<|call|>",
        weather_call(&nested.to_string())
    );
    let calls = [("get_weather", nested.clone()), ("search", search("rust"))];
    check_gpt_oss(&text, "", &calls, "", &calls);
    // No arguments, and arguments that are not JSON (dropped).
    let text = format!("{}{}", weather_call(""), weather_call("{\"city\": Paris}"));
    check_gpt_oss(
        &text,
        "",
        &[("get_weather", json!({}))],
        "",
        &[("get_weather", json!({}))],
    );
    // Cut off inside the call: nothing.
    let cut = weather_call(paris);
    let cut = &cut[..cut.len() - 20];
    check_gpt_oss(cut, "", &[], "", &[]);
    // A final answer and no call: the whole parse finds no call marker and
    // keeps the text as it is; streaming sends the answer.
    let text = "<|channel|>analysis<|message|>Easy.<|end|><|start|>assistant<|channel|>final<|message|>The answer is 4.<|return|>";
    check_gpt_oss(text, text, &[], "The answer is 4.", &[]);
    // A call without `<|start|>assistant`: only streaming finds it.
    let text = "<|channel|>analysis<|message|>Hmm.<|end|><|channel|>commentary to=functions.search <|constrain|>json<|message|>{\"q\": \"x\"}<|call|>";
    check_gpt_oss(text, text, &[], "", &[("search", search("x"))]);
    // The recipient in the role header: neither finds the call.
    let text = format!(
        "<|start|>assistant to=functions.get_weather<|channel|>commentary <|constrain|>json<|message|>{paris}<|call|>"
    );
    check_gpt_oss(&text, &text, &[], "", &[]);
}

#[test]
fn gpt_oss_text_format() {
    // Harmony's text fallback has no call marker, so the whole parse keeps
    // it; SGLang's streamed reading of it depends on the chunks (compared
    // in parity/).
    for text in [
        "analysisNeed the weather.assistantfinalIt is sunny in Paris.",
        "commentaryChecking.assistantfinalDone.",
    ] {
        dump_case("gpt-oss", text);
        let (normal, calls) = parse_complete(&gpt_oss::GptOss, &tools(), text);
        assert_eq!((normal.as_str(), calls.len()), (text, 0));
    }
}
