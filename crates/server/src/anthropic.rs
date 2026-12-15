//! Anthropic Messages API: `/v1/messages` and `/v1/messages/count_tokens`
//! (SGLang's `entrypoints/anthropic/serving.py`), translated to and from
//! `/v1/chat/completions`.

use std::convert::Infallible;
use std::sync::Arc;

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures_util::StreamExt;
use serde_json::{json, Map, Value};

use crate::compat::{content_text, hex_id, run_chat, set_reasoning, ChatError, ChatOut};
use crate::ServerState;

/// SGLang's `ERROR_TYPE_MAP`.
fn error_type(status: StatusCode) -> &'static str {
    match status.as_u16() {
        400 => "invalid_request_error",
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        408 => "request_timeout_error",
        429 => "rate_limit_error",
        503 => "overloaded_error",
        _ => "api_error",
    }
}

fn error_response(e: ChatError) -> Response {
    let message = if e.status.is_server_error() {
        "Internal server error".to_string()
    } else {
        e.message
    };
    (
        e.status,
        Json(json!({"type": "error", "error": {"type": error_type(e.status), "message": message}})),
    )
        .into_response()
}

/// SGLang's `STOP_REASON_MAP`.
fn stop_reason(finish: Option<&str>) -> &'static str {
    match finish.unwrap_or("stop") {
        "length" => "max_tokens",
        "tool_calls" => "tool_use",
        _ => "end_turn",
    }
}

fn usage(u: &Value, input: bool, output: bool) -> Value {
    let mut m = Map::new();
    let cached = u["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap_or(0);
    if input {
        let prompt = u["prompt_tokens"].as_u64().unwrap_or(0);
        m.insert("input_tokens".into(), json!(prompt.saturating_sub(cached)));
        if cached > 0 {
            m.insert("cache_read_input_tokens".into(), json!(cached));
        }
    }
    if output {
        m.insert(
            "output_tokens".into(),
            json!(u["completion_tokens"].as_u64().unwrap_or(0)),
        );
    }
    Value::Object(m)
}

fn search_result_text(item: &Value) -> String {
    let mut parts = Vec::new();
    if let Some(t) = item["title"].as_str().filter(|t| !t.is_empty()) {
        parts.push(format!("Title: {t}"));
    }
    match &item["source"] {
        Value::Object(o) => {
            if let Some(s) = o
                .get("url")
                .or_else(|| o.get("text"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                parts.push(format!("Source: {s}"));
            }
        }
        Value::String(s) if !s.is_empty() => parts.push(format!("Source: {s}")),
        _ => {}
    }
    let content = content_text(&item["content"]);
    if !content.is_empty() {
        parts.push(format!("Content: {content}"));
    }
    parts.join("\n")
}

fn image_part(source: &Value) -> Option<Value> {
    if source["type"] == "base64" {
        let data = source["data"].as_str().filter(|d| !d.is_empty())?;
        let media = source["media_type"].as_str().unwrap_or("image/png");
        return Some(
            json!({"type": "image_url", "image_url": {"url": format!("data:{media};base64,{data}")}}),
        );
    }
    let url = source["url"].as_str()?;
    Some(json!({"type": "image_url", "image_url": {"url": url}}))
}

/// A `tool_result`'s content as tool-message contents and plain text.
fn tool_result_content(content: &Value) -> (Vec<Value>, String) {
    let Value::Array(items) = content else {
        let text = match content {
            Value::String(s) => s.clone(),
            Value::Null => String::new(),
            v => v.to_string(),
        };
        return (vec![json!(text)], text);
    };
    let mut parts = Vec::new();
    let mut texts = Vec::new();
    for item in items {
        match item["type"].as_str() {
            Some("text") => {
                if let Some(t) = item["text"].as_str().filter(|t| !t.is_empty()) {
                    texts.push(t.to_string());
                    parts.push(json!({"type": "text", "text": t}));
                }
            }
            Some("image") => parts.extend(image_part(&item["source"])),
            Some("search_result") => {
                let t = search_result_text(item);
                if !t.is_empty() {
                    texts.push(t.clone());
                    parts.push(json!({"type": "text", "text": t}));
                }
            }
            _ => {}
        }
    }
    let text = texts.join("\n");
    let contents = match parts.as_slice() {
        [] => vec![json!("")],
        [p] if p["type"] == "text" => vec![p["text"].clone()],
        _ => vec![Value::Array(parts)],
    };
    (contents, text)
}

fn system_text(content: &Value) -> Option<String> {
    let t = match content {
        Value::String(s) => s.trim().to_string(),
        Value::Array(blocks) => blocks
            .iter()
            .filter(|b| b["type"] == "text")
            .filter_map(|b| b["text"].as_str().map(str::trim))
            .filter(|t| !t.is_empty())
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    };
    (!t.is_empty()).then_some(t)
}

fn bad(m: impl Into<String>) -> ChatError {
    ChatError::bad(m)
}

/// The OpenAI chat body for an Anthropic Messages request (SGLang's
/// `_convert_to_chat_completion_request`).
pub(crate) fn to_chat(s: &ServerState, req: &Value) -> std::result::Result<Value, ChatError> {
    if req["model"].as_str().is_none_or(str::is_empty) {
        return Err(bad("model: Model is required"));
    }
    let Some(msgs) = req["messages"].as_array() else {
        return Err(bad("messages: Field required"));
    };
    let mut out: Vec<Value> = Vec::new();

    let mut system = Vec::new();
    match &req["system"] {
        Value::String(t) if !t.trim().is_empty() => system.push(t.clone()),
        Value::Array(blocks) => system.extend(
            blocks
                .iter()
                .filter(|b| b["type"] == "text")
                .filter_map(|b| b["text"].as_str())
                .filter(|t| !t.is_empty())
                .map(str::to_string),
        ),
        _ => {}
    }
    // Leading system-role messages join the system prompt; later ones are
    // attached to the turn before them as `<system>` notes.
    let leading = msgs.iter().take_while(|m| m["role"] == "system").count();
    system.extend(
        msgs[..leading]
            .iter()
            .filter_map(|m| system_text(&m["content"])),
    );
    if !system.is_empty() {
        out.push(json!({"role": "system", "content": system.join("\n")}));
    }

    for (i, msg) in msgs.iter().enumerate() {
        let role = msg["role"].as_str().unwrap_or("");
        if !matches!(role, "user" | "assistant" | "system") {
            return Err(bad(format!(
                "messages.{i}.role: Input should be 'user', 'assistant' or 'system'"
            )));
        }
        if role == "system" {
            if i >= leading {
                if let Some(t) = system_text(&msg["content"]) {
                    let note = format!("<system>{t}</system>");
                    match out.last_mut() {
                        Some(prev) if matches!(prev["role"].as_str(), Some("user" | "tool")) => {
                            match &mut prev["content"] {
                                Value::String(c) if !c.is_empty() => *c = format!("{c}\n\n{note}"),
                                Value::Array(parts) => {
                                    parts.push(json!({"type": "text", "text": note}))
                                }
                                c => *c = json!(note),
                            }
                        }
                        _ => out.push(json!({"role": "user", "content": note})),
                    }
                }
            }
            continue;
        }
        let blocks = match &msg["content"] {
            Value::String(t) => {
                out.push(json!({"role": role, "content": t}));
                continue;
            }
            Value::Array(b) => b,
            _ => return Err(bad(format!("messages.{i}.content: Field required"))),
        };
        let mut m = json!({"role": role});
        let mut parts: Vec<Value> = Vec::new();
        let mut calls: Vec<Value> = Vec::new();
        if role == "assistant" {
            if blocks.iter().any(|b| b["type"] == "redacted_thinking") {
                return Err(bad("Anthropic redacted_thinking history is not supported"));
            }
            let thinking: Vec<&str> = blocks
                .iter()
                .filter(|b| b["type"] == "thinking")
                .filter_map(|b| b["thinking"].as_str())
                .filter(|t| !t.is_empty())
                .collect();
            if !thinking.is_empty() {
                m["reasoning_content"] = json!(thinking.join("\n"));
            }
        }
        for b in blocks {
            match b["type"].as_str() {
                Some("thinking" | "redacted_thinking") => {}
                Some("text") => {
                    if let Some(t) = b["text"].as_str() {
                        parts.push(json!({"type": "text", "text": t}));
                    }
                }
                Some("image") => parts.extend(image_part(&b["source"])),
                Some("search_result") => {
                    let t = search_result_text(b);
                    if !t.is_empty() {
                        parts.push(json!({"type": "text", "text": t}));
                    }
                }
                Some("tool_use") => calls.push(json!({
                    "id": b["id"].as_str().map(str::to_string).unwrap_or_else(|| format!("call_{}", hex_id())),
                    "type": "function",
                    "function": {
                        "name": b["name"].as_str().unwrap_or(""),
                        "arguments": if b["input"].is_object() { b["input"].to_string() } else { "{}".into() },
                    },
                })),
                Some("tool_result") => {
                    let (contents, text) = tool_result_content(&b["content"]);
                    let id = b["tool_use_id"].as_str().or(b["id"].as_str()).unwrap_or("");
                    if role == "user" {
                        // Text before the result stays before it.
                        if !parts.is_empty() {
                            out.push(user_message(std::mem::take(&mut parts)));
                        }
                        for c in contents {
                            out.push(json!({"role": "tool", "tool_call_id": id, "content": c}));
                        }
                    } else {
                        parts.push(json!({"type": "text", "text": format!("Tool result: {text}")}));
                    }
                }
                Some("tool_removal") => {
                    return Err(bad(
                        "tool_removal blocks are not supported; a tool cannot be withdrawn mid-conversation",
                    ))
                }
                Some("tool_addition") => {
                    return Err(bad("tool_addition blocks are not supported by this model"))
                }
                _ => {}
            }
        }
        if !calls.is_empty() {
            m["tool_calls"] = Value::Array(calls.clone());
        }
        if !parts.is_empty() {
            m["content"] = match parts.as_slice() {
                [p] if p["type"] == "text" => p["text"].clone(),
                _ => Value::Array(parts),
            };
            out.push(m);
        } else if !calls.is_empty() {
            out.push(m);
        } else if role == "assistant" {
            m["content"] = json!("");
            out.push(m);
        }
    }

    let mut body = json!({
        "messages": out,
        "model": req["model"],
        "max_tokens": req["max_tokens"],
        "stream": req["stream"].as_bool().unwrap_or(false),
    });
    for (from, to) in [
        ("temperature", "temperature"),
        ("top_p", "top_p"),
        ("top_k", "top_k"),
        ("stop_sequences", "stop"),
        ("cache_salt", "cache_salt"),
    ] {
        if !req[from].is_null() {
            body[to] = req[from].clone();
        }
    }
    if body["stream"] == true {
        body["stream_options"] = json!({"include_usage": true, "continuous_usage_stats": true});
    }
    if req["thinking"].is_object() {
        let enabled = req["thinking"]["type"] != "disabled";
        set_reasoning(s, &mut body, enabled, "Anthropic")?;
    }
    let oc = &req["output_config"];
    if oc["format"].is_object() {
        body["response_format"] = json!({
            "type": "json_schema",
            "json_schema": {"name": "response", "schema": oc["format"]["schema"], "strict": true},
        });
    }
    if let Some(e) = oc["effort"].as_str() {
        body["reasoning_effort"] = json!(if e == "xhigh" { "max" } else { e });
    }

    // Server-side tools (web_search_*, bash_*, ...) have no schema to send.
    let mut tools = Vec::new();
    for t in req["tools"].as_array().into_iter().flatten() {
        let custom = t["type"].is_null() || t["type"] == "custom";
        if !custom {
            continue;
        }
        let Some(schema) = t.get("input_schema").filter(|v| v.is_object()) else {
            return Err(bad(format!(
                "tools: tool {} needs an input_schema",
                t["name"].as_str().unwrap_or("?")
            )));
        };
        let mut f = json!({"name": t["name"], "parameters": schema, "strict": t["strict"].as_bool().unwrap_or(false)});
        if let Some(d) = t["description"].as_str() {
            f["description"] = json!(d);
        }
        tools.push(json!({"type": "function", "function": f}));
    }
    if !tools.is_empty() {
        body["tools"] = Value::Array(tools.clone());
    }
    let tc = &req["tool_choice"];
    if tc.is_object() {
        body["parallel_tool_calls"] = json!(tc["disable_parallel_tool_use"] != true);
        let kind = tc["type"].as_str().unwrap_or("");
        match kind {
            "none" => body["tool_choice"] = json!("none"),
            _ if !tools.is_empty() => match kind {
                "auto" => body["tool_choice"] = json!("auto"),
                "any" => body["tool_choice"] = json!("required"),
                "tool" => {
                    let name = tc["name"].as_str().unwrap_or("");
                    if !tools.iter().any(|t| t["function"]["name"] == name) {
                        return Err(bad(format!(
                            "tool_choice references tool '{name}' but it is not in the forwarded tools list (server-side Anthropic tools cannot be selected)"
                        )));
                    }
                    body["tool_choice"] = json!({"type": "function", "function": {"name": name}});
                }
                _ => return Err(bad(format!("tool_choice: unknown type '{kind}'"))),
            },
            "any" | "tool" => {
                return Err(bad(format!(
                    "tool_choice='{kind}' requires at least one custom tool; all supplied tools were server-side Anthropic built-ins which the OpenAI-compatible backend cannot invoke"
                )))
            }
            _ => {}
        }
    } else if !tools.is_empty() {
        body["tool_choice"] = json!("auto");
    }
    Ok(body)
}

fn user_message(parts: Vec<Value>) -> Value {
    match parts.as_slice() {
        [p] if p["type"] == "text" => json!({"role": "user", "content": p["text"]}),
        _ => json!({"role": "user", "content": parts}),
    }
}

fn validate(req: &Value) -> std::result::Result<(), ChatError> {
    match req["max_tokens"].as_i64() {
        None => Err(bad("max_tokens: Field required")),
        Some(n) if n <= 0 => Err(bad("max_tokens: Value error, max_tokens must be positive")),
        _ => Ok(()),
    }
}

/// `POST /v1/messages`.
pub(crate) async fn messages(
    State(s): State<Arc<ServerState>>,
    headers: HeaderMap,
    Json(req): Json<Value>,
) -> Response {
    let body = match validate(&req).and_then(|_| to_chat(&s, &req)) {
        Ok(b) => b,
        Err(e) => return error_response(e),
    };
    let model = req["model"].as_str().unwrap_or("").to_string();
    match run_chat(s, headers, body).await {
        Err(e) => error_response(e),
        Ok(ChatOut::Full(v)) => Json(full_message(&v)).into_response(),
        Ok(ChatOut::Stream(chunks)) => stream_message(chunks, model),
    }
}

/// SGLang's `_convert_response`.
fn full_message(v: &Value) -> Value {
    let choice = &v["choices"][0];
    let msg = &choice["message"];
    let mut content = Vec::new();
    if let Some(t) = msg["reasoning_content"].as_str().filter(|t| !t.is_empty()) {
        content.push(json!({"type": "thinking", "thinking": t}));
    }
    if let Some(t) = msg["content"].as_str().filter(|t| !t.is_empty()) {
        content.push(json!({"type": "text", "text": t}));
    }
    for tc in msg["tool_calls"].as_array().into_iter().flatten() {
        let input = tc["function"]["arguments"]
            .as_str()
            .and_then(|a| serde_json::from_str::<Value>(a).ok())
            .filter(Value::is_object)
            .unwrap_or_else(|| json!({}));
        content.push(json!({"type": "tool_use", "id": tc["id"], "name": tc["function"]["name"], "input": input}));
    }
    if content.is_empty() {
        content.push(json!({"type": "text", "text": ""}));
    }
    json!({
        "id": format!("msg_{}", hex_id()),
        "type": "message",
        "role": "assistant",
        "content": content,
        "model": v["model"],
        "stop_reason": stop_reason(choice["finish_reason"].as_str()),
        "usage": usage(&v["usage"], true, true),
    })
}

/// Anthropic's event stream (SGLang's `_generate_anthropic_stream`).
struct Streamer {
    id: String,
    model: String,
    started: bool,
    open: Option<&'static str>,
    index: usize,
    finish: Option<String>,
    output: Value,
    had_content: bool,
}

impl Streamer {
    fn emit(kind: &str, data: Value) -> Event {
        Event::default().event(kind).data(data.to_string())
    }

    fn start(&mut self, u: &Value) -> Vec<Event> {
        if self.started {
            return Vec::new();
        }
        self.started = true;
        let mut usage = if u.is_object() {
            usage(u, true, true)
        } else {
            json!({"input_tokens": 0, "output_tokens": 0})
        };
        usage["output_tokens"] = json!(0);
        vec![Self::emit(
            "message_start",
            json!({"type": "message_start", "message": {
                "id": self.id, "type": "message", "role": "assistant", "content": [],
                "model": self.model, "stop_reason": null, "stop_sequence": null, "usage": usage,
            }}),
        )]
    }

    fn close(&mut self) -> Vec<Event> {
        if self.open.take().is_none() {
            return Vec::new();
        }
        let e = Self::emit(
            "content_block_stop",
            json!({"type": "content_block_stop", "index": self.index}),
        );
        self.index += 1;
        vec![e]
    }

    fn open(&mut self, kind: &'static str, block: Value, force_new: bool) -> Vec<Event> {
        let mut out = Vec::new();
        if self.open.is_some() && (force_new || self.open != Some(kind)) {
            out.extend(self.close());
        }
        if self.open.is_none() {
            out.push(Self::emit(
                "content_block_start",
                json!({"type": "content_block_start", "index": self.index, "content_block": block}),
            ));
            self.open = Some(kind);
        }
        out
    }

    fn delta(&self, d: Value) -> Event {
        Self::emit(
            "content_block_delta",
            json!({"type": "content_block_delta", "index": self.index, "delta": d}),
        )
    }

    fn chunk(&mut self, c: &Value) -> Vec<Event> {
        let mut out = Vec::new();
        if c["usage"].is_object() {
            self.output = usage(&c["usage"], false, true);
        }
        let Some(choice) = c["choices"].get(0) else {
            if c["usage"].is_object() {
                out.extend(self.start(&c["usage"]));
            }
            return out;
        };
        if let Some(f) = choice["finish_reason"].as_str() {
            self.finish = Some(f.to_string());
        }
        let d = &choice["delta"];
        let reasoning = d["reasoning_content"].as_str().filter(|t| !t.is_empty());
        let text = d["content"].as_str().filter(|t| !t.is_empty());
        let calls = d["tool_calls"].as_array().filter(|a| !a.is_empty());
        if reasoning.is_some() || text.is_some() || calls.is_some() || c["usage"].is_object() {
            out.extend(self.start(&c["usage"]));
        }
        if let Some(t) = reasoning {
            out.extend(self.open(
                "thinking",
                json!({"type": "thinking", "thinking": ""}),
                false,
            ));
            out.push(self.delta(json!({"type": "thinking_delta", "thinking": t})));
            self.had_content = true;
        }
        for tc in calls.into_iter().flatten() {
            let f = &tc["function"];
            if let Some(name) = f["name"].as_str().filter(|n| !n.is_empty()) {
                let id = tc["id"]
                    .as_str()
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("toolu_{}", hex_id()));
                out.extend(self.open(
                    "tool_use",
                    json!({"type": "tool_use", "id": id, "name": name, "input": {}}),
                    true,
                ));
                self.had_content = true;
            }
            if let Some(a) = f["arguments"].as_str().filter(|a| !a.is_empty()) {
                if self.open == Some("tool_use") {
                    out.push(self.delta(json!({"type": "input_json_delta", "partial_json": a})));
                    self.had_content = true;
                }
            }
        }
        if let Some(t) = text {
            out.extend(self.open("text", json!({"type": "text", "text": ""}), false));
            out.push(self.delta(json!({"type": "text_delta", "text": t})));
            self.had_content = true;
        }
        out
    }

    fn done(&mut self) -> Vec<Event> {
        let mut out = self.start(&Value::Null);
        if !self.had_content && self.finish.is_none() {
            out.push(Self::emit(
                "error",
                json!({"type": "error", "error": {"type": "api_error", "message": "Backend produced no content"}}),
            ));
            out.push(Self::emit("message_stop", json!({"type": "message_stop"})));
            return out;
        }
        out.extend(self.close());
        let usage = if self.output.is_object() {
            self.output.clone()
        } else {
            json!({"output_tokens": 0})
        };
        out.push(Self::emit(
            "message_delta",
            json!({"type": "message_delta",
                   "delta": {"stop_reason": stop_reason(self.finish.as_deref()), "stop_sequence": null},
                   "usage": usage}),
        ));
        out.push(Self::emit("message_stop", json!({"type": "message_stop"})));
        out
    }

    fn fail(&mut self, e: ChatError) -> Vec<Event> {
        let mut out = self.start(&Value::Null);
        out.extend(self.close());
        out.push(Self::emit(
            "error",
            json!({"type": "error", "error": {"type": error_type(e.status), "message": e.message}}),
        ));
        out.push(Self::emit("message_stop", json!({"type": "message_stop"})));
        out
    }
}

fn stream_message(chunks: crate::compat::ChunkStream, model: String) -> Response {
    let st = Streamer {
        id: format!("msg_{}", hex_id()),
        model,
        started: false,
        open: None,
        index: 0,
        finish: None,
        output: Value::Null,
        had_content: false,
    };
    let stream = futures_util::stream::unfold((chunks, Some(st)), |(mut chunks, st)| async move {
        let mut st = st?;
        match chunks.next().await {
            Some(Ok(c)) => {
                let ev = st.chunk(&c);
                Some((ev, (chunks, Some(st))))
            }
            Some(Err(e)) => Some((st.fail(e), (chunks, None))),
            None => Some((st.done(), (chunks, None))),
        }
    })
    .flat_map(|evs| futures_util::stream::iter(evs.into_iter().map(Ok::<_, Infallible>)));
    Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response()
}

/// `POST /v1/messages/count_tokens`: the rendered prompt's length.
pub(crate) async fn count_tokens(
    State(s): State<Arc<ServerState>>,
    Json(mut req): Json<Value>,
) -> Response {
    req["max_tokens"] = json!(1);
    req["stream"] = json!(false);
    let body = match to_chat(&s, &req) {
        Ok(b) => b,
        Err(e) => return error_response(e),
    };
    // Images may be downloaded: off the async thread.
    let ids = tokio::task::spawn_blocking(move || crate::chat_prompt_ids(&s, body)).await;
    match ids {
        Ok(Ok(ids)) => Json(json!({"input_tokens": ids.len()})).into_response(),
        Ok(Err(e)) => error_response(e),
        Err(e) => error_response(ChatError {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: e.to_string(),
        }),
    }
}
