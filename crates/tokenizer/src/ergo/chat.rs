//! Ergo's chat encoding, SGLang's `serving_ergo.encode_messages`: each
//! message is `<speaker label><ctrl0>body<ctrl100>`, assistant bodies hold
//! reasoning between `<ctrl1>`/`<ctrl2>` and each tool call's JSON between
//! `<ctrl3>`/`<ctrl4>`, tool definitions follow the first system message,
//! and the prompt ends opening an assistant message inside reasoning.

use std::collections::{BTreeSet, HashSet};

use serde_json::Value;

use super::pyjson::{loads, PyJson};
use super::ErgoTokenizer;

/// The system prompt used when the conversation has none.
pub const DEFAULT_SYSTEM_PROMPT: &str = "You are Ergo, a model built by Amazon. You are a helpful agent that is good at everything. Do not present yourself as a real human being; act as a helpful assistant.";

/// `_COMPLETION_ONLY_ERROR`: a tokenizer without the CONTROL pieces.
pub const COMPLETION_ONLY_ERROR: &str =
    "Ergo tokenizer has no CONTROL pieces; serves /generate and /v1/completions only.";

fn speaker_label(role: &str) -> Option<&'static str> {
    Some(match role {
        "system" | "developer" => "System",
        "user" => "User",
        "assistant" => "Assistant",
        "tool" | "function" => "CodeExecutor",
        _ => return None,
    })
}

/// Python's truthiness of a JSON value.
pub(crate) fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|f| f != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

/// Python's `repr` of a JSON value (for error messages).
fn py_repr(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => "None".into(),
        Some(Value::Bool(true)) => "True".into(),
        Some(Value::Bool(false)) => "False".into(),
        Some(Value::String(s)) => {
            let q = if s.contains('\'') && !s.contains('"') {
                '"'
            } else {
                '\''
            };
            let mut out = String::from(q);
            for c in s.chars() {
                match c {
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    c if c == q => {
                        out.push('\\');
                        out.push(c);
                    }
                    c if (c as u32) < 0x20 || c as u32 == 0x7F => {
                        out.push_str(&format!("\\x{:02x}", c as u32))
                    }
                    c => out.push(c),
                }
            }
            out.push(q);
            out
        }
        Some(Value::Array(a)) => format!(
            "[{}]",
            a.iter()
                .map(|x| py_repr(Some(x)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Some(v) => v.to_string(),
    }
}

fn role(m: &Value) -> &str {
    m.get("role").and_then(Value::as_str).unwrap_or("")
}

/// `ErgoChatEncodingAdapter.joined_assistant_indices`: the assistant
/// messages that continue the assistant message before them (one turn
/// split across messages, as the Anthropic and Responses converters make).
pub fn joined_assistant_indices(msgs: &[Value]) -> BTreeSet<usize> {
    let mut joined = BTreeSet::new();
    let mut calls = false;
    for (i, m) in msgs.iter().enumerate() {
        if !m.is_object() || m.get("role").and_then(Value::as_str) != Some("assistant") {
            calls = false;
            continue;
        }
        if let Some(p) = i.checked_sub(1).map(|j| &msgs[j]) {
            if p.is_object() && p.get("role").and_then(Value::as_str) == Some("assistant") {
                let r = truthy(p.get("reasoning_content")) && !truthy(p.get("content"));
                let p_open = calls || (r && !truthy(p.get("tool_calls")));
                if p_open || truthy(m.get("reasoning_content")) || truthy(m.get("tool_calls")) {
                    joined.insert(i);
                }
            }
        }
        calls = calls || truthy(m.get("tool_calls"));
    }
    joined
}

/// How [`encode_messages`] renders a conversation.
#[derive(Debug, Clone, Default)]
pub struct ChatOptions {
    /// The tool definitions shown to the model (`{"type": "function",
    /// "function": {...}}` objects).
    pub tools: Option<Vec<Value>>,
    /// Whether the generation prompt leaves reasoning open.
    pub thinking: bool,
    /// Continue the final assistant message instead of starting a new one.
    pub continue_final_message: bool,
    /// From [`joined_assistant_indices`].
    pub joined_indices: BTreeSet<usize>,
}

/// One message with its joined mark.
struct Msg<'a> {
    m: &'a Value,
    joined: bool,
}

/// `continues_final_assistant`.
pub fn continues_final_assistant(last_role: Option<&str>, continue_final_message: bool) -> bool {
    continue_final_message && last_role == Some("assistant")
}

/// `encode_messages`: the prompt ids of a conversation.
pub fn encode_messages(
    tok: &ErgoTokenizer,
    messages: &[Value],
    opts: &ChatOptions,
) -> Result<Vec<u32>, String> {
    let p = *tok
        .control_protocol()
        .ok_or_else(|| COMPLETION_ONLY_ERROR.to_string())?;
    let mut msgs: Vec<Msg> = messages.iter().map(|m| Msg { m, joined: false }).collect();
    for &i in &opts.joined_indices {
        if 0 < i
            && i < msgs.len()
            && role(msgs[i].m) == "assistant"
            && role(msgs[i - 1].m) == "assistant"
        {
            msgs[i].joined = true;
        }
    }
    let default_system = serde_json::json!({"role": "system", "content": DEFAULT_SYSTEM_PROMPT});
    let mut ordered = order_tool_results(&msgs)?;
    if !messages
        .iter()
        .any(|m| matches!(role(m), "system" | "developer"))
    {
        ordered.insert(
            0,
            Msg {
                m: &default_system,
                joined: false,
            },
        );
    }
    let cont = continues_final_assistant(
        ordered.last().map(|m| role(m.m)),
        opts.continue_final_message,
    );
    let mut out: Vec<u32> = Vec::new();
    let mut pending_tools: Option<&[Value]> = opts.tools.as_deref().filter(|t| !t.is_empty());
    for (idx, msg) in ordered.iter().enumerate() {
        let r = role(msg.m);
        let label = speaker_label(r)
            .ok_or_else(|| format!("Unsupported Ergo chat role: {}", py_repr(msg.m.get("role"))))?;
        if !msg.joined {
            if !out.is_empty() {
                out.extend(tok.encode("\n", false));
            }
            out.extend(tok.encode(label, false));
            out.push(p.open_id);
        }
        if r == "assistant" {
            out.extend(encode_assistant_body(tok, msg.m, msg.joined)?);
        } else {
            let mut text = content_to_text(msg.m.get("content"), r)?;
            if matches!(r, "system" | "developer") {
                if let Some(tools) = pending_tools.take() {
                    // Concatenated before tokenizing, so the trailing "\n"
                    // merges as in training.
                    text.push_str(&format_tool_definitions(tools)?);
                }
            }
            out.extend(tok.encode(&text, false));
        }
        let next = ordered.get(idx + 1);
        if !next.is_some_and(|n| n.joined) && !(cont && next.is_none()) {
            out.push(p.close_id);
        }
    }
    if !cont {
        out.extend(tok.encode("\nAssistant", false));
        out.push(p.open_id);
        out.push(p.reasoning_open_id);
        if !opts.thinking {
            out.push(p.reasoning_close_id);
        }
    }
    Ok(out)
}

/// `_order_tool_results`: every run of tool results follows the assistant
/// message (and the messages joined to it) whose calls it answers, one
/// result per call, in call order when the results name their call ids.
fn order_tool_results<'a>(messages: &[Msg<'a>]) -> Result<Vec<Msg<'a>>, String> {
    let is_result = |m: &Value| matches!(role(m), "tool" | "function");
    let mut ordered = Vec::new();
    let mut i = 0;
    while i < messages.len() {
        let msg = &messages[i];
        i += 1;
        if is_result(msg.m) {
            return Err("Ergo tool results must follow assistant tool calls".into());
        }
        ordered.push(Msg {
            m: msg.m,
            joined: msg.joined,
        });
        if role(msg.m) != "assistant" {
            continue;
        }
        let tool_calls = |m: &'a Value| -> Vec<&'a Value> {
            m.get("tool_calls")
                .and_then(Value::as_array)
                .map(|a| a.iter().collect())
                .unwrap_or_default()
        };
        let mut calls = tool_calls(msg.m);
        while i < messages.len() && messages[i].joined {
            ordered.push(Msg {
                m: messages[i].m,
                joined: true,
            });
            calls.extend(tool_calls(messages[i].m));
            i += 1;
        }
        if calls.is_empty() {
            continue;
        }
        let start = i;
        while i < messages.len() && is_result(messages[i].m) {
            i += 1;
        }
        let res = &messages[start..i];
        if res.is_empty() && i == messages.len() {
            continue;
        }
        if res.len() != calls.len() {
            return Err(format!(
                "Ergo tool-result run requires {} results; got {}",
                calls.len(),
                res.len()
            ));
        }
        let rids: Vec<Option<&Value>> = res
            .iter()
            .map(|r| r.m.get("tool_call_id").filter(|v| !v.is_null()))
            .collect();
        if rids.iter().all(Option::is_none) {
            ordered.extend(res.iter().map(|r| Msg {
                m: r.m,
                joined: r.joined,
            }));
            continue;
        }
        if rids.iter().any(Option::is_none) {
            return Err("Ergo tool-result run must provide/omit all tool_call_id".into());
        }
        let cids: Vec<Option<&Value>> = calls
            .iter()
            .map(|c| c.get("id").filter(|v| !v.is_null()))
            .collect();
        let key = |v: &Option<&Value>| v.map(|v| v.to_string());
        let cset: HashSet<_> = cids.iter().map(key).collect();
        if cids.iter().any(Option::is_none) || cset.len() != cids.len() {
            return Err("Ergo assistant tool calls must have unique ids".into());
        }
        let rset: HashSet<_> = rids.iter().map(key).collect();
        if rset.len() != rids.len() || rset != cset {
            let list = |ids: &[Option<&Value>]| {
                py_repr(Some(&Value::Array(
                    ids.iter()
                        .map(|v| v.cloned().unwrap_or(Value::Null))
                        .collect(),
                )))
            };
            return Err(format!(
                "Ergo tool_call_id mismatch: {} vs {}",
                list(&cids),
                list(&rids)
            ));
        }
        for cid in &cids {
            let j = rids.iter().position(|r| key(r) == key(cid)).unwrap();
            ordered.push(Msg {
                m: res[j].m,
                joined: res[j].joined,
            });
        }
    }
    Ok(ordered)
}

/// `_encode_assistant_body`.
fn encode_assistant_body(
    tok: &ErgoTokenizer,
    msg: &Value,
    joined: bool,
) -> Result<Vec<u32>, String> {
    let p = *tok.control_protocol().expect("checked by encode_messages");
    let r = content_to_text(msg.get("reasoning_content"), "assistant reasoning")?;
    let c = content_to_text(msg.get("content"), "assistant")?;
    let mut out = Vec::new();
    if !r.is_empty() || !joined {
        out.push(p.reasoning_open_id);
        out.extend(tok.encode(&r, false));
        out.push(p.reasoning_close_id);
    }
    out.extend(tok.encode(&c, false));
    for call in msg
        .get("tool_calls")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let func = call.get("function").unwrap_or(&Value::Null);
        let args = func.get("arguments").filter(|a| truthy(Some(a)));
        let args = match args {
            None => PyJson::Dict(Vec::new()),
            Some(Value::String(s)) => loads(s).ok_or_else(|| {
                "Ergo assistant tool call arguments must be valid JSON".to_string()
            })?,
            Some(v) => PyJson::from_value(v),
        };
        if !matches!(args, PyJson::Dict(_)) {
            return Err("Ergo assistant tool call arguments must be a JSON object".into());
        }
        let name = func
            .get("name")
            .ok_or_else(|| "Ergo assistant tool call has no function name".to_string())?;
        let d = PyJson::Dict(vec![
            ("name".into(), PyJson::from_value(name)),
            ("arguments".into(), args),
        ]);
        out.push(p.function_open_id);
        out.extend(tok.encode(&d.dumps(true), false));
        out.push(p.function_close_id);
    }
    Ok(out)
}

/// `_content_to_text`: a string, or the text of a list of text parts.
fn content_to_text(content: Option<&Value>, role: &str) -> Result<String, String> {
    match content {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for p in parts {
                match p {
                    Value::String(s) => out.push_str(s),
                    Value::Object(o) if o.get("type").and_then(Value::as_str) == Some("text") => {
                        out.push_str(o.get("text").and_then(Value::as_str).unwrap_or(""))
                    }
                    _ => {
                        return Err(format!(
                            "Ergo {role} text parts only, got {}",
                            py_repr(p.get("type"))
                        ))
                    }
                }
            }
            Ok(out)
        }
        Some(_) => Err(format!(
            "Ergo {role} content must be a string or a list of parts"
        )),
    }
}

/// `_format_tool_definitions`.
fn format_tool_definitions(tools: &[Value]) -> Result<String, String> {
    let defs = tools
        .iter()
        .map(tool_definition)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(format!(
        "\nThe tool definition is:\n\n```json\n{}\n```",
        PyJson::List(defs).dumps(true)
    ))
}

/// `_tool_definition`: `{"type": "function", "function": {name,
/// description, parameters}}`, the parameters an object schema with
/// `properties` right after `type`.
fn tool_definition(tool: &Value) -> Result<PyJson, String> {
    if !tool.is_object() {
        return Err("Ergo tool definitions must be objects".into());
    }
    let func = tool.get("function").filter(|f| truthy(Some(f)));
    let get = |k: &str| func.and_then(|f| f.get(k));
    let name = get("name").map(PyJson::from_value).unwrap_or(PyJson::Null);
    let desc = match get("description") {
        Some(d) if truthy(Some(d)) => PyJson::from_value(d),
        _ => PyJson::Str(String::new()),
    };
    let params = match get("parameters") {
        None | Some(Value::Null) => PyJson::Dict(Vec::new()),
        Some(v) => PyJson::from_value(v),
    };
    let PyJson::Dict(mut items) = params else {
        let n = get("name").cloned();
        return Err(format!(
            "tool {}: parameters must be a JSON object",
            py_repr(n.as_ref())
        ));
    };
    if !items.iter().any(|(k, _)| k == "type") {
        items.insert(0, ("type".into(), PyJson::Str("object".into())));
    }
    if !items.iter().any(|(k, _)| k == "properties") {
        let at = items.iter().position(|(k, _)| k == "type").unwrap() + 1;
        items.insert(at, ("properties".into(), PyJson::Dict(Vec::new())));
    }
    Ok(PyJson::Dict(vec![
        ("type".into(), PyJson::Str("function".into())),
        (
            "function".into(),
            PyJson::Dict(vec![
                ("name".into(), name),
                ("description".into(), desc),
                ("parameters".into(), PyJson::Dict(items)),
            ]),
        ),
    ]))
}
