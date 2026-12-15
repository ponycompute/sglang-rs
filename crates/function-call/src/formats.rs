//! The markups of the models SGLang's parsers cover, one type each.

use serde_json::Value;

use crate::json::{scan_call_object_keys, scan_value, skip_ws, Keys, Scan, CALL_KEYS};
use crate::pythonic::Pythonic;
use crate::{find_leading, find_markers, Format, Snap, Start, Tool};

/// The `--tool-call-parser` names this port knows (a subset of SGLang's).
pub const PARSER_NAMES: &[&str] = &[
    "apertus2509",
    "beam",
    "cohere_command4",
    "deepseekv3",
    "deepseekv31",
    "deepseekv32",
    "deepseekv4",
    "deepseekv41",
    "dots",
    "ernie55",
    "flint",
    "gemma4",
    "gigachat3",
    "gigachat35",
    "gigachat4",
    "glm",
    "glm47",
    "gpt-oss",
    "granite_toolcall_parser",
    "hermes",
    "hunyuan",
    "inkling",
    "inkling2",
    "interns1",
    "iquest_q1",
    "k2_horizon",
    "kimi_k2",
    "kimi_k3",
    "lfm2",
    "ling3",
    "llama3",
    "mimo",
    "minicpm5",
    "minimax-m2",
    "minimax-m3",
    "mistral",
    "muse",
    "nanbeige",
    "poolside_v1",
    "pythonic",
    "qwen",
    "qwen25",
    "qwen3_coder",
    "qwen4",
    "spark25",
    "step3",
    "step3p5",
    "step5",
    "trinity",
    "xing4_0",
    "zyphra_xml",
];

/// The format for a `--tool-call-parser` name. `json_array` is the format
/// used under a `tool_choice` that forces calls.
pub fn format_by_name(name: &str) -> Option<Box<dyn Format>> {
    Some(match name {
        // Trinity also drops `<think>` tags, which the reasoning parser does.
        "hermes" | "qwen" | "qwen25" | "trinity" => Box::new(Hermes),
        "llama3" => Box::new(Llama3),
        "mistral" => Box::new(Mistral),
        "deepseekv3" => Box::new(DeepSeekV3),
        "deepseekv31" => Box::new(DeepSeekV31),
        "kimi_k2" => Box::new(KimiK2),
        "glm" | "ling3" => Box::new(Glm),
        // Same markup as Qwen3-Coder, with small differences in how
        // malformed calls are recovered.
        "qwen3_coder" | "qwen4" | "step3p5" | "step5" | "nanbeige" | "granite_toolcall_parser" => {
            Box::new(Qwen3Coder)
        }
        // MiMo keeps parameter values as written, newlines included.
        "mimo" => Box::new(MiMo),
        "pythonic" => Box::new(Pythonic),
        "json_array" => Box::new(JsonArray),
        "gpt-oss" => Box::new(crate::gpt_oss::GptOss),
        other => {
            return crate::extra::extra_format(other)
                .or_else(|| crate::framed::framed_format(other))
        }
    })
}

/// A snapshot from a JSON call object.
pub(crate) fn object_snap(text: &str) -> (Snap, Option<usize>) {
    object_snap_keys(text, &CALL_KEYS)
}

/// [`object_snap`] with other key names.
pub(crate) fn object_snap_keys(text: &str, keys: &Keys) -> (Snap, Option<usize>) {
    let o = scan_call_object_keys(text, keys);
    let complete = o.end.is_some() && !o.invalid;
    let args = match (o.args, complete) {
        (Some(a), _) => a,
        (None, true) => "{}".to_string(),
        (None, false) => String::new(),
    };
    (
        Snap {
            name: o.name,
            args,
            complete,
        },
        o.end,
    )
}

/// The blocks that each start with `open`: the text after the marker up to
/// `close` (or the end), and whether `close` was found.
pub(crate) fn blocks<'a>(section: &'a str, open: &str, close: &str) -> Vec<(&'a str, bool)> {
    let mut out = Vec::new();
    let mut rest = section;
    while let Some(p) = rest.find(open) {
        let body = &rest[p + open.len()..];
        match body.find(close) {
            Some(e) => {
                out.push((&body[..e], true));
                rest = &body[e + close.len()..];
            }
            None => {
                // A later open marker inside an unclosed block starts a new one.
                match body.find(open) {
                    Some(n) => {
                        out.push((&body[..n], false));
                        rest = &body[n..];
                    }
                    None => {
                        out.push((body, false));
                        break;
                    }
                }
            }
        }
    }
    out
}

/// Arguments built from key/value pairs (the XML formats), as
/// `{"k": v, ...}` in Python's `json.dumps` style, closed once `done`.
pub(crate) fn args_from_pairs(pairs: &[(String, Value)], done: bool) -> String {
    let mut s = String::from("{");
    for (i, (k, v)) in pairs.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        s.push_str(&serde_json::to_string(k).unwrap_or_default());
        s.push_str(": ");
        s.push_str(&serde_json::to_string(v).unwrap_or_default());
    }
    if done {
        s.push('}');
    }
    s
}

/// Converts an XML-format argument value by its schema type, as SGLang's
/// `_convert_param_value` does: strings stay as written, other types are
/// parsed as JSON (falling back to the string), `null` is null.
pub(crate) fn convert_param(raw: &str, tool: Option<&Tool>, key: &str) -> Value {
    if raw.eq_ignore_ascii_case("null") {
        return Value::Null;
    }
    let Some(schema) = tool.and_then(|t| t.param_schema(key)) else {
        return Value::String(raw.to_string());
    };
    let ty = match schema.get("type") {
        Some(Value::String(t)) => t.as_str(),
        Some(Value::Array(ts)) => ts
            .iter()
            .filter_map(Value::as_str)
            .find(|t| *t != "null")
            .unwrap_or("string"),
        _ if schema.get("enum").is_some() => "string",
        _ => "object",
    };
    match ty {
        "string" => Value::String(raw.to_string()),
        "boolean" => match raw.trim().to_ascii_lowercase().as_str() {
            "true" => Value::Bool(true),
            "false" => Value::Bool(false),
            _ => Value::String(raw.to_string()),
        },
        _ => serde_json::from_str(raw.trim()).unwrap_or_else(|_| Value::String(raw.to_string())),
    }
}

pub(crate) fn tool<'a>(tools: &'a [Tool], name: &str) -> Option<&'a Tool> {
    tools.iter().find(|t| t.name == name)
}

/// Hermes, Qwen 2.5 and Qwen 3:
/// `<tool_call>{"name": ..., "arguments": {...}}</tool_call>`, one call per
/// block.
pub struct Hermes;

impl Format for Hermes {
    fn find_start(&self, text: &str) -> Start {
        find_markers(text, &["<tool_call>"])
    }
    fn parse(&self, section: &str, _: &[Tool]) -> Vec<Snap> {
        // The object's own end, not the next `</tool_call>`, ends a call, so
        // the closing tag may appear inside an argument string.
        let mut out = Vec::new();
        let mut rest = section;
        while let Some(p) = rest.find("<tool_call>") {
            let body = &rest[p + "<tool_call>".len()..];
            let (snap, end) = object_snap(body);
            let invalid = snap.name.is_none()
                && !snap.complete
                && skip_ws(body, 0) < body.len()
                && !body[skip_ws(body, 0)..].starts_with('{');
            if !invalid {
                out.push(snap);
            }
            match end {
                Some(e) => rest = &body[e..],
                None if invalid => rest = body,
                None => break,
            }
        }
        out
    }
}

/// Consecutive call objects separated by `sep` (and whitespace), up to an
/// optional `close`.
pub(crate) fn object_run(s: &str, sep: u8, close: Option<u8>) -> Vec<Snap> {
    object_run_keys(s, sep, close, &CALL_KEYS)
}

/// [`object_run`] with other key names.
pub(crate) fn object_run_keys(mut s: &str, sep: u8, close: Option<u8>, keys: &Keys) -> Vec<Snap> {
    let mut out = Vec::new();
    loop {
        let mut i = skip_ws(s, 0);
        while i < s.len() && s.as_bytes()[i] == sep {
            i = skip_ws(s, i + 1);
        }
        if i == s.len() || Some(s.as_bytes()[i]) == close {
            return out;
        }
        if s.as_bytes()[i] != b'{' {
            return out;
        }
        let (snap, end) = object_snap_keys(&s[i..], keys);
        out.push(snap);
        match end {
            Some(e) => s = &s[i + e..],
            None => return out,
        }
    }
}

/// Llama 3.1 / 3.2 JSON calls: `<|python_tag|>{"name": ..., "parameters":
/// {...}}`, or the bare object at the start of the output, with several
/// calls separated by `;`.
pub struct Llama3;

impl Format for Llama3 {
    fn find_start(&self, text: &str) -> Start {
        match find_markers(text, &["<|python_tag|>"]) {
            Start::At(p) => Start::At(p),
            // SGLang takes a bare object only at the very start, with no
            // leading whitespace.
            _ if text.starts_with('{') => Start::At(0),
            _ if text.is_empty() => Start::Maybe(0),
            m => m,
        }
    }
    fn parse(&self, section: &str, _: &[Tool]) -> Vec<Snap> {
        let s = section.strip_prefix("<|python_tag|>").unwrap_or(section);
        object_run(s, b';', None)
    }
}

/// Mistral: `[TOOL_CALLS] [{"name": ..., "arguments": {...}}, ...]`, or the
/// newer compact `[TOOL_CALLS]name[ARGS]{...}`.
pub struct Mistral;

impl Format for Mistral {
    fn find_start(&self, text: &str) -> Start {
        find_markers(text, &["[TOOL_CALLS]"])
    }
    fn parse(&self, section: &str, _: &[Tool]) -> Vec<Snap> {
        let mut out = Vec::new();
        let mut rest = section;
        while let Some(body) = rest.strip_prefix("[TOOL_CALLS]") {
            let i = skip_ws(body, 0);
            if body[i..].starts_with('[') {
                return [out, object_run(&body[i + 1..], b',', Some(b']'))].concat();
            }
            // Compact form.
            let Some(a) = body.find("[ARGS]") else {
                return out;
            };
            let name = body[..a].trim().to_string();
            let args_text = &body[a + "[ARGS]".len()..];
            match scan_value(args_text) {
                Scan::Complete { start, end } => {
                    out.push(Snap {
                        name: Some(name),
                        args: args_text[start..end].to_string(),
                        complete: true,
                    });
                    rest = args_text[end..].trim_start();
                }
                Scan::Partial { start } => {
                    out.push(Snap {
                        name: Some(name),
                        args: args_text[start..].to_string(),
                        complete: false,
                    });
                    return out;
                }
                _ => {
                    out.push(Snap {
                        name: Some(name),
                        ..Snap::default()
                    });
                    return out;
                }
            }
        }
        out
    }
}

const DS_CALLS_BEGIN: &str = "<｜tool▁calls▁begin｜>";
const DS_CALL_BEGIN: &str = "<｜tool▁call▁begin｜>";
const DS_CALL_END: &str = "<｜tool▁call▁end｜>";
const DS_SEP: &str = "<｜tool▁sep｜>";

/// Raw JSON arguments at the start of `text`, as a snapshot.
pub(crate) fn json_args_snap(name: String, text: &str, block_done: bool) -> Snap {
    match scan_value(text) {
        Scan::Complete { start, end } => Snap {
            name: Some(name),
            args: text[start..end].to_string(),
            complete: true,
        },
        Scan::Partial { start } => Snap {
            name: Some(name),
            args: text[start..].to_string(),
            complete: false,
        },
        Scan::Empty if block_done => Snap {
            name: Some(name),
            args: "{}".into(),
            complete: true,
        },
        _ => Snap {
            name: Some(name),
            ..Snap::default()
        },
    }
}

/// DeepSeek V3: `<｜tool▁call▁begin｜>function<｜tool▁sep｜>NAME\n```json\n{...}\n```<｜tool▁call▁end｜>`.
pub struct DeepSeekV3;

impl Format for DeepSeekV3 {
    fn find_start(&self, text: &str) -> Start {
        find_markers(text, &[DS_CALLS_BEGIN, DS_CALL_BEGIN])
    }
    fn parse(&self, section: &str, _: &[Tool]) -> Vec<Snap> {
        let mut out = Vec::new();
        for (body, done) in blocks(section, DS_CALL_BEGIN, DS_CALL_END) {
            let Some(sep) = body.find(DS_SEP) else { break };
            let after = &body[sep + DS_SEP.len()..];
            let Some(nl) = after.find('\n') else { break };
            let name = after[..nl].trim().to_string();
            let mut args = &after[nl + 1..];
            if let Some(a) = args.strip_prefix("```json") {
                args = a;
            } else if "```json".starts_with(args) {
                out.push(Snap {
                    name: Some(name),
                    ..Snap::default()
                });
                break;
            }
            out.push(json_args_snap(name, args, done));
            if !done {
                break;
            }
        }
        out
    }
}

/// DeepSeek V3.1: `<｜tool▁call▁begin｜>NAME<｜tool▁sep｜>{...}<｜tool▁call▁end｜>`.
pub struct DeepSeekV31;

impl Format for DeepSeekV31 {
    fn find_start(&self, text: &str) -> Start {
        find_markers(text, &[DS_CALLS_BEGIN, DS_CALL_BEGIN])
    }
    fn parse(&self, section: &str, _: &[Tool]) -> Vec<Snap> {
        let mut out = Vec::new();
        for (body, done) in blocks(section, DS_CALL_BEGIN, DS_CALL_END) {
            let Some(sep) = body.find(DS_SEP) else { break };
            let name = body[..sep].trim().to_string();
            out.push(json_args_snap(name, &body[sep + DS_SEP.len()..], done));
            if !done {
                break;
            }
        }
        out
    }
}

/// Kimi K2: `<|tool_call_begin|>functions.NAME:IDX<|tool_call_argument_begin|>{...}<|tool_call_end|>`.
pub struct KimiK2;

impl Format for KimiK2 {
    fn find_start(&self, text: &str) -> Start {
        find_markers(
            text,
            &["<|tool_calls_section_begin|>", "<|tool_call_begin|>"],
        )
    }
    fn parse(&self, section: &str, _: &[Tool]) -> Vec<Snap> {
        const ARG: &str = "<|tool_call_argument_begin|>";
        let mut out = Vec::new();
        for (body, done) in blocks(section, "<|tool_call_begin|>", "<|tool_call_end|>") {
            let Some(a) = body.find(ARG) else { break };
            let id = body[..a].trim();
            let id = id.strip_prefix("functions.").unwrap_or(id);
            // `name:index`; a bare counter names no function.
            let name = match id.rsplit_once(':') {
                Some((n, i)) if i.bytes().all(|b| b.is_ascii_digit()) => n.to_string(),
                _ => String::new(),
            };
            let mut snap = json_args_snap(name, &body[a + ARG.len()..], done);
            if snap.name.as_deref() == Some("") {
                snap.name = None;
            }
            out.push(snap);
            if !done {
                break;
            }
        }
        out
    }
}

/// GLM-4.5 / 4.6: `<tool_call>NAME\n<arg_key>k</arg_key>\n<arg_value>v</arg_value>\n</tool_call>`.
pub struct Glm;

impl Format for Glm {
    fn find_start(&self, text: &str) -> Start {
        find_markers(text, &["<tool_call>"])
    }
    fn parse(&self, section: &str, tools: &[Tool]) -> Vec<Snap> {
        let mut out = Vec::new();
        for (body, done) in blocks(section, "<tool_call>", "</tool_call>") {
            // Ling 3 may put whitespace before the name.
            let body = body.trim_start();
            // The name ends at a newline (or a literal `\n`) or the first key.
            let ends = [body.find('\n'), body.find("\\n"), body.find("<arg_key>")];
            let Some(name_end) = ends.into_iter().flatten().min() else {
                if done {
                    let name = body.trim().to_string();
                    out.push(Snap {
                        name: Some(name),
                        args: "{}".into(),
                        complete: true,
                    });
                    continue;
                }
                break;
            };
            let name = body[..name_end].trim().to_string();
            let t = tool(tools, &name);
            let mut pairs = Vec::new();
            let mut rest = &body[name_end..];
            while let Some(k) = rest.find("<arg_key>") {
                let after = &rest[k + "<arg_key>".len()..];
                let Some(ke) = after.find("</arg_key>") else {
                    break;
                };
                let key = after[..ke].trim().to_string();
                let after = &after[ke + "</arg_key>".len()..];
                let Some(v) = after.find("<arg_value>") else {
                    break;
                };
                let val = &after[v + "<arg_value>".len()..];
                let Some(ve) = val.find("</arg_value>") else {
                    break;
                };
                pairs.push((key.clone(), convert_param(&val[..ve], t, &key)));
                rest = &val[ve + "</arg_value>".len()..];
            }
            out.push(Snap {
                name: Some(name),
                args: args_from_pairs(&pairs, done),
                complete: done,
            });
            if !done {
                break;
            }
        }
        out
    }
}

/// Qwen3-Coder: `<tool_call>\n<function=NAME>\n<parameter=P>\nVALUE\n</parameter>\n</function>\n</tool_call>`.
pub struct Qwen3Coder;

impl Format for Qwen3Coder {
    fn find_start(&self, text: &str) -> Start {
        find_markers(text, &["<tool_call>", "<function="])
    }
    fn parse(&self, section: &str, tools: &[Tool]) -> Vec<Snap> {
        coder_calls(section, tools, true)
    }
}

/// MiMo: Qwen3-Coder's markup, with parameter values kept as written.
pub struct MiMo;

impl Format for MiMo {
    fn find_start(&self, text: &str) -> Start {
        find_markers(text, &["<tool_call>", "<function="])
    }
    fn parse(&self, section: &str, tools: &[Tool]) -> Vec<Snap> {
        coder_calls(section, tools, false)
    }
}

/// Qwen3-Coder calls; `strip` drops one newline on each side of a value.
fn coder_calls(section: &str, tools: &[Tool], strip: bool) -> Vec<Snap> {
    {
        let mut out = Vec::new();
        for (body, done) in blocks(section, "<function=", "</function>") {
            let Some(ne) = body.find('>') else { break };
            let name = body[..ne].trim().to_string();
            let t = tool(tools, &name);
            let mut pairs = Vec::new();
            let mut rest = &body[ne + 1..];
            while let Some(p) = rest.find("<parameter=") {
                let after = &rest[p + "<parameter=".len()..];
                let Some(ke) = after.find('>') else { break };
                let key = after[..ke].trim().to_string();
                let val = &after[ke + 1..];
                // A value ends at its closing tag, or (when the model drops
                // it) at the next parameter or the end of the function.
                let end = match (val.find("</parameter>"), val.find("<parameter=")) {
                    (Some(e), Some(n)) if n < e => Some((n, 0)),
                    (Some(e), _) => Some((e, "</parameter>".len())),
                    (None, Some(n)) => Some((n, 0)),
                    (None, None) if done => Some((val.len(), 0)),
                    (None, None) => None,
                };
                let Some((e, skip)) = end else { break };
                let mut v = &val[..e];
                if strip {
                    v = v.strip_prefix('\n').unwrap_or(v);
                    v = v.strip_suffix('\n').unwrap_or(v);
                }
                pairs.push((key.clone(), convert_param(v, t, &key)));
                rest = &val[e + skip..];
            }
            out.push(Snap {
                name: Some(name),
                args: args_from_pairs(&pairs, done),
                complete: done,
            });
            if !done {
                break;
            }
        }
        out
    }
}

/// The JSON array that a forcing `tool_choice` constrains the output to:
/// `[{"name": ..., "parameters": {...}}, ...]`.
pub struct JsonArray;

impl Format for JsonArray {
    fn find_start(&self, text: &str) -> Start {
        find_leading(text, &[], '[')
    }
    fn parse(&self, section: &str, _: &[Tool]) -> Vec<Snap> {
        let i = skip_ws(section, 0);
        object_run(&section[i + 1..], b',', Some(b']'))
    }
}
