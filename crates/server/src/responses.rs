//! OpenAI Responses API: `POST /v1/responses`, `GET /v1/responses/{id}`
//! and `POST /v1/responses/{id}/cancel` (SGLang's `serving_responses.py`),
//! run through `/v1/chat/completions`. With `--enable-response-store` the
//! server keeps responses for `previous_response_id`, retrieval and
//! `background` runs.

use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::{Arc, Mutex};

use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures_util::StreamExt;
use serde_json::{json, Value};

use crate::compat::{content_text, hex_id, run_chat, set_reasoning, ChatError, ChatOut};
use crate::worker::LoraCmd;
use crate::{now, ServerState};

struct Stored {
    response: Value,
    /// Chat messages up to and including this response's output.
    history: Vec<Value>,
    task: Option<tokio::task::AbortHandle>,
}

/// The response store.
#[derive(Default)]
pub(crate) struct Store(Mutex<HashMap<String, Stored>>);

impl Store {
    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<String, Stored>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }
}

fn error(status: StatusCode, message: impl Into<String>, param: Option<&str>) -> Response {
    (
        status,
        Json(json!({"error": {
            "message": message.into(),
            "type": "invalid_request_error",
            "param": param,
            "code": status.as_u16(),
        }})),
    )
        .into_response()
}

fn store_disabled(param: &str) -> Response {
    error(
        StatusCode::BAD_REQUEST,
        "Response store is disabled. Stateful Responses require --enable-response-store on a standalone server; response storage is unavailable in PD mode.",
        Some(param),
    )
}

fn invalid_id(id: &str) -> Response {
    error(
        StatusCode::BAD_REQUEST,
        format!("Invalid 'response_id': '{id}'. Expected an ID that begins with 'resp'."),
        Some("response_id"),
    )
}

fn not_found(id: &str) -> Response {
    error(
        StatusCode::NOT_FOUND,
        format!("Response with id '{id}' not found."),
        Some("response_id"),
    )
}

/// Chat messages for a Responses `input` (a string or a list of items).
fn input_messages(input: &Value) -> std::result::Result<Vec<Value>, ChatError> {
    let items = match input {
        Value::String(s) => return Ok(vec![json!({"role": "user", "content": s})]),
        Value::Array(items) => items,
        _ => return Err(ChatError::bad("input: must be a string or a list of items")),
    };
    let mut out: Vec<Value> = Vec::new();
    // An assistant message still open for tool calls or text.
    fn last_assistant(out: &mut [Value]) -> Option<&mut Value> {
        out.last_mut().filter(|m| m["role"] == "assistant")
    }
    for item in items {
        let kind = item["type"].as_str().unwrap_or("message");
        match kind {
            "message" => {
                let role = match item["role"].as_str() {
                    Some("developer") => "system",
                    Some(r @ ("user" | "system" | "assistant")) => r,
                    r => {
                        return Err(ChatError::bad(format!(
                            "input: unsupported message role {}",
                            r.map(|r| format!("'{r}'")).unwrap_or("(none)".into())
                        )))
                    }
                };
                let content = message_content(&item["content"]);
                if role == "assistant" {
                    if let Some(m) = last_assistant(&mut out) {
                        if m["tool_calls"].is_null()
                            && m["content"].as_str().is_none_or(str::is_empty)
                        {
                            m["content"] = content;
                            continue;
                        }
                    }
                }
                out.push(json!({"role": role, "content": content}));
            }
            "function_call" => {
                let args = match &item["arguments"] {
                    Value::String(a) => a.clone(),
                    Value::Null => "{}".into(),
                    v => v.to_string(),
                };
                if serde_json::from_str::<Value>(&args).is_err() {
                    return Err(ChatError::bad(format!(
                        "input: function_call '{}' has arguments that are not complete JSON",
                        item["name"].as_str().unwrap_or("")
                    )));
                }
                let call = json!({
                    "id": item["call_id"], "type": "function",
                    "function": {"name": item["name"], "arguments": args},
                });
                match last_assistant(&mut out) {
                    Some(m) => match m["tool_calls"].as_array_mut() {
                        Some(calls) => calls.push(call),
                        None => m["tool_calls"] = json!([call]),
                    },
                    None => {
                        out.push(json!({"role": "assistant", "content": "", "tool_calls": [call]}))
                    }
                }
            }
            "function_call_output" => {
                let output = match &item["output"] {
                    Value::String(s) => s.clone(),
                    v @ Value::Array(_) => content_text(v),
                    Value::Null => String::new(),
                    v => v.to_string(),
                };
                out.push(
                    json!({"role": "tool", "tool_call_id": item["call_id"], "content": output}),
                );
            }
            "reasoning" => {
                let text = item["content"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|c| c["text"].as_str())
                    .collect::<Vec<_>>()
                    .join("\n");
                if !text.is_empty() {
                    match last_assistant(&mut out) {
                        Some(m)
                            if m["reasoning_content"].is_null() && m["tool_calls"].is_null() =>
                        {
                            m["reasoning_content"] = json!(text)
                        }
                        _ => out.push(
                            json!({"role": "assistant", "content": "", "reasoning_content": text}),
                        ),
                    }
                }
            }
            other => {
                return Err(ChatError::bad(format!(
                    "input: item type '{other}' is not supported"
                )))
            }
        }
    }
    Ok(out)
}

/// A message's content: a string stays; parts become chat parts.
fn message_content(c: &Value) -> Value {
    let Value::Array(parts) = c else {
        return c.clone();
    };
    let images = parts.iter().any(|p| p["type"] == "input_image");
    if !images {
        return json!(content_text(c));
    }
    Value::Array(
        parts
            .iter()
            .filter_map(|p| match p["type"].as_str() {
                Some("input_text" | "output_text" | "text") => {
                    Some(json!({"type": "text", "text": p["text"]}))
                }
                Some("input_image") => {
                    Some(json!({"type": "image_url", "image_url": {"url": p["image_url"]}}))
                }
                _ => None,
            })
            .collect(),
    )
}

/// Chat messages that replay a response's output in a later turn.
fn output_messages(output: &[Value]) -> Vec<Value> {
    let items: Vec<Value> = output
        .iter()
        .map(|o| {
            let mut o = o.clone();
            if o["type"] == "message" {
                o["role"] = json!("assistant");
            }
            o
        })
        .collect();
    input_messages(&Value::Array(items)).unwrap_or_default()
}

/// The chat body for a Responses request (without its history).
fn chat_body(
    s: &ServerState,
    req: &Value,
    messages: Vec<Value>,
) -> std::result::Result<Value, ChatError> {
    let mut body = json!({"messages": messages, "stream": req["stream"] == true});
    for (from, to) in [
        ("model", "model"),
        ("max_output_tokens", "max_tokens"),
        ("temperature", "temperature"),
        ("top_p", "top_p"),
        ("top_k", "top_k"),
        ("min_p", "min_p"),
        ("stop", "stop"),
        ("frequency_penalty", "frequency_penalty"),
        ("presence_penalty", "presence_penalty"),
        ("repetition_penalty", "repetition_penalty"),
        ("parallel_tool_calls", "parallel_tool_calls"),
        ("chat_template_kwargs", "chat_template_kwargs"),
        ("priority", "priority"),
        ("extra_key", "extra_key"),
        ("cache_salt", "cache_salt"),
        ("user", "user"),
    ] {
        if !req[from].is_null() {
            body[to] = req[from].clone();
        }
    }
    if body["stream"] == true {
        body["stream_options"] = json!({"include_usage": true});
    }
    let mut tools = Vec::new();
    for t in req["tools"].as_array().into_iter().flatten() {
        let kind = t["type"].as_str().unwrap_or("");
        if kind != "function" {
            return Err(ChatError::bad(format!(
                "tools: tool type '{kind}' is not supported"
            )));
        }
        let mut f = json!({"name": t["name"], "parameters": t.get("parameters").cloned().unwrap_or(json!({"type": "object"}))});
        if let Some(d) = t["description"].as_str() {
            f["description"] = json!(d);
        }
        if let Some(strict) = t["strict"].as_bool() {
            f["strict"] = json!(strict);
        }
        tools.push(json!({"type": "function", "function": f}));
    }
    if !tools.is_empty() {
        body["tools"] = Value::Array(tools);
    }
    match &req["tool_choice"] {
        Value::Null => {}
        Value::String(c) if matches!(c.as_str(), "auto" | "required" | "none") => {
            body["tool_choice"] = json!(c)
        }
        Value::Object(o) if o.get("type").and_then(Value::as_str) == Some("function") => {
            body["tool_choice"] = json!({"type": "function", "function": {"name": o.get("name")}})
        }
        other => {
            return Err(ChatError::bad(format!(
                "tool_choice: unsupported value {other}"
            )));
        }
    }
    let format = &req["text"]["format"];
    match format["type"].as_str() {
        None | Some("text") => {}
        Some("json_object") => body["response_format"] = json!({"type": "json_object"}),
        Some("json_schema") => {
            body["response_format"] = json!({"type": "json_schema", "json_schema": {
                "name": format["name"].as_str().unwrap_or("response"),
                "schema": format["schema"],
                "strict": format["strict"],
            }})
        }
        Some(other) => {
            return Err(ChatError::bad(format!(
                "text.format: type '{other}' is not supported"
            )))
        }
    }
    match req["reasoning"]["effort"].as_str() {
        Some("none") => {
            if s.reasoning_parser.is_some() {
                set_reasoning(s, &mut body, false, "Responses")?;
            }
        }
        Some(e) => body["reasoning_effort"] = json!(e),
        None => {}
    }
    Ok(body)
}

fn usage(u: &Value) -> Value {
    if !u.is_object() {
        return Value::Null;
    }
    json!({
        "input_tokens": u["prompt_tokens"],
        "input_tokens_details": {
            "cached_tokens": u["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap_or(0),
            "cache_write_tokens": 0,
        },
        "output_tokens": u["completion_tokens"],
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": u["total_tokens"],
    })
}

/// The response object around `output`.
fn response_object(s: &ServerState, req: &Value, id: &str, created: u64, status: &str) -> Value {
    json!({
        "id": id,
        "object": "response",
        "created_at": created,
        "model": req["model"].as_str().unwrap_or(&s.model_name),
        "output": [],
        "status": status,
        "usage": null,
        "parallel_tool_calls": req["parallel_tool_calls"].as_bool().unwrap_or(true),
        "tool_choice": if req["tool_choice"].is_null() { json!("auto") } else { req["tool_choice"].clone() },
        "tools": if req["tools"].is_array() { req["tools"].clone() } else { json!([]) },
        "error": null,
        "incomplete_details": null,
        "instructions": req["instructions"],
        "max_output_tokens": req["max_output_tokens"],
        "previous_response_id": req["previous_response_id"],
        "reasoning": req["reasoning"],
        "store": req["store"].as_bool().unwrap_or(true),
        "temperature": req["temperature"],
        "text": if req["text"].is_object() { req["text"].clone() } else { json!({"format": {"type": "text"}}) },
        "top_p": req["top_p"],
        "truncation": req["truncation"].as_str().unwrap_or("disabled"),
        "user": req["user"],
        "metadata": req["metadata"],
        "background": req["background"].as_bool().unwrap_or(false),
    })
}

fn reasoning_item(id: &str, text: &str, summary: bool, status: &str) -> Value {
    json!({
        "id": id, "type": "reasoning",
        "summary": if summary { json!([{"type": "summary_text", "text": text}]) } else { json!([]) },
        "content": [{"type": "reasoning_text", "text": text}],
        "status": status,
    })
}

fn message_item(id: &str, text: &str, status: &str) -> Value {
    json!({
        "id": id, "type": "message", "role": "assistant", "status": status,
        "content": if status == "in_progress" { json!([]) } else { json!([text_part(text)]) },
    })
}

fn text_part(text: &str) -> Value {
    json!({"type": "output_text", "text": text, "annotations": [], "logprobs": []})
}

fn call_item(id: &str, call_id: &str, name: &Value, args: &str, status: &str) -> Value {
    json!({"id": id, "type": "function_call", "call_id": call_id, "name": name, "arguments": args, "status": status})
}

fn short_id() -> String {
    hex_id()[..24].to_string()
}

/// Fills the response's status, output and usage from a chat reply.
fn finish_response(resp: &mut Value, output: Vec<Value>, finish: Option<&str>, u: &Value) {
    resp["output"] = Value::Array(output);
    resp["usage"] = usage(u);
    if finish == Some("length") {
        resp["status"] = json!("incomplete");
        resp["incomplete_details"] = json!({"reason": "max_output_tokens"});
    } else {
        resp["status"] = json!("completed");
    }
}

fn full_output(v: &Value, summary: bool) -> Vec<Value> {
    let msg = &v["choices"][0]["message"];
    let mut out = Vec::new();
    if let Some(t) = msg["reasoning_content"].as_str().filter(|t| !t.is_empty()) {
        out.push(reasoning_item(
            &format!("rs_{}", short_id()),
            t,
            summary,
            "completed",
        ));
    }
    let calls = msg["tool_calls"].as_array().filter(|c| !c.is_empty());
    let text = msg["content"].as_str().unwrap_or("");
    if !text.is_empty() || calls.is_none() {
        out.push(message_item(
            &format!("msg_{}", hex_id()),
            text,
            "completed",
        ));
    }
    for c in calls.into_iter().flatten() {
        out.push(call_item(
            &format!("fc_{}", &hex_id()[..8]),
            &format!("call_{}", short_id()),
            &c["function"]["name"],
            c["function"]["arguments"].as_str().unwrap_or("{}"),
            "completed",
        ));
    }
    out
}

fn model_known(s: &ServerState, model: &str, adapters: &[String]) -> bool {
    model == s.model_name
        || adapters.iter().any(|a| a == model)
        || model
            .strip_prefix(s.model_name.as_str())
            .is_some_and(|r| r.starts_with(':'))
}

/// `POST /v1/responses`.
pub(crate) async fn create(
    State(s): State<Arc<ServerState>>,
    headers: HeaderMap,
    Json(req): Json<Value>,
) -> Response {
    let store_on = s.responses.is_some() && req["store"].as_bool().unwrap_or(true);
    let mut history = Vec::new();
    if let Some(prev) = req["previous_response_id"].as_str() {
        let Some(store) = &s.responses else {
            return store_disabled("previous_response_id");
        };
        if !prev.starts_with("resp_") {
            return invalid_id(prev);
        }
        match store.lock().get(prev) {
            Some(p) => history = p.history.clone(),
            None => return not_found(prev),
        }
    }
    let background = req["background"] == true;
    if background {
        if s.responses.is_none() {
            return store_disabled("background");
        }
        if req["store"] == false {
            return error(
                StatusCode::BAD_REQUEST,
                "background=true requires store=true.",
                Some("store"),
            );
        }
    }
    if let Some(model) = req["model"].as_str() {
        let adapters: Vec<String> = s
            .engine
            .lora(LoraCmd::List)
            .await
            .unwrap_or_default()
            .into_iter()
            .map(|l| l.name)
            .collect();
        if !model_known(&s, model, &adapters) {
            return error(
                StatusCode::NOT_FOUND,
                format!("The model '{model}' does not exist"),
                Some("model"),
            );
        }
    }
    let input = match input_messages(&req["input"]) {
        Ok(m) => m,
        Err(e) => return error(e.status, e.message, Some("input")),
    };
    history.extend(input);
    let mut messages = Vec::new();
    if let Some(i) = req["instructions"].as_str().filter(|i| !i.is_empty()) {
        messages.push(json!({"role": "system", "content": i}));
    }
    messages.extend(history.iter().cloned());
    let body = match chat_body(&s, &req, messages) {
        Ok(b) => b,
        Err(e) => return error(e.status, e.message, None),
    };
    let id = format!("resp_{}", hex_id());
    let created = now();
    let summary = req["reasoning"]["summary"].is_string();

    if background && req["stream"] != true {
        let resp = response_object(&s, &req, &id, created, "queued");
        let store = s.responses.as_ref().unwrap();
        store.lock().insert(
            id.clone(),
            Stored {
                response: resp.clone(),
                history: history.clone(),
                task: None,
            },
        );
        let (s2, id2) = (s.clone(), id.clone());
        let task = tokio::spawn(async move {
            let set = |f: &dyn Fn(&mut Stored)| {
                if let Some(e) = s2.responses.as_ref().unwrap().lock().get_mut(&id2) {
                    f(e)
                }
            };
            set(&|e| e.response["status"] = json!("in_progress"));
            let result = run_chat(s2.clone(), HeaderMap::new(), body).await;
            set(&|e| {
                if e.response["status"] == "cancelled" {
                    return;
                }
                match &result {
                    Ok(ChatOut::Full(v)) => {
                        let out = full_output(v, summary);
                        e.history.extend(output_messages(&out));
                        finish_response(
                            &mut e.response,
                            out,
                            v["choices"][0]["finish_reason"].as_str(),
                            &v["usage"],
                        );
                    }
                    Ok(ChatOut::Stream(_)) => {}
                    Err(err) => {
                        e.response["status"] = json!("failed");
                        e.response["error"] =
                            json!({"code": "server_error", "message": err.message});
                    }
                }
                e.task = None;
            });
        });
        if let Some(e) = store.lock().get_mut(&id) {
            if e.response["status"] == "queued" || e.response["status"] == "in_progress" {
                e.task = Some(task.abort_handle());
            }
        }
        return Json(resp).into_response();
    }

    let result = run_chat(s.clone(), headers, body).await;
    match result {
        Err(e) => error(e.status, e.message, None),
        Ok(ChatOut::Full(v)) => {
            let mut resp = response_object(&s, &req, &id, created, "completed");
            let out = full_output(&v, summary);
            history.extend(output_messages(&out));
            finish_response(
                &mut resp,
                out,
                v["choices"][0]["finish_reason"].as_str(),
                &v["usage"],
            );
            if store_on {
                s.responses.as_ref().unwrap().lock().insert(
                    id,
                    Stored {
                        response: resp.clone(),
                        history,
                        task: None,
                    },
                );
            }
            Json(resp).into_response()
        }
        Ok(ChatOut::Stream(chunks)) => {
            let resp = response_object(&s, &req, &id, created, "in_progress");
            stream(s, chunks, resp, history, store_on, summary)
        }
    }
}

/// Streaming state: the items opened so far.
struct Streamer {
    seq: u64,
    resp: Value,
    output: Vec<Value>,
    summary: bool,
    /// Index into `output` and text of the open reasoning item.
    reasoning: Option<(usize, String)>,
    message: Option<(usize, String)>,
    /// Open function calls by chat tool-call index.
    calls: HashMap<u64, (usize, String)>,
    finish: Option<String>,
    usage: Value,
}

impl Streamer {
    fn ev(&mut self, kind: &str, mut fields: Value) -> Event {
        fields["type"] = json!(kind);
        fields["sequence_number"] = json!(self.seq);
        self.seq += 1;
        Event::default().event(kind).data(fields.to_string())
    }

    fn item_id(&self, i: usize) -> Value {
        self.output[i]["id"].clone()
    }

    fn close_reasoning(&mut self) -> Vec<Event> {
        let Some((i, text)) = self.reasoning.take() else {
            return Vec::new();
        };
        let id = self.item_id(i);
        self.output[i] = reasoning_item(id.as_str().unwrap(), &text, self.summary, "completed");
        let item = self.output[i].clone();
        vec![
            self.ev(
                "response.reasoning_text.done",
                json!({"item_id": id, "output_index": i, "content_index": 0, "text": text}),
            ),
            self.ev(
                "response.output_item.done",
                json!({"output_index": i, "item": item}),
            ),
        ]
    }

    fn close_message(&mut self) -> Vec<Event> {
        let Some((i, text)) = self.message.take() else {
            return Vec::new();
        };
        let id = self.item_id(i);
        self.output[i] = message_item(id.as_str().unwrap(), &text, "completed");
        let item = self.output[i].clone();
        vec![
            self.ev("response.output_text.done", json!({"item_id": id, "output_index": i, "content_index": 0, "text": text, "logprobs": []})),
            self.ev("response.content_part.done", json!({"item_id": id, "output_index": i, "content_index": 0, "part": text_part(&text)})),
            self.ev("response.output_item.done", json!({"output_index": i, "item": item})),
        ]
    }

    fn close_calls(&mut self) -> Vec<Event> {
        let mut calls: Vec<(u64, (usize, String))> = self.calls.drain().collect();
        calls.sort_by_key(|(k, _)| *k);
        let mut out = Vec::new();
        for (_, (i, args)) in calls {
            let mut item = self.output[i].clone();
            item["arguments"] = json!(args);
            item["status"] = json!("completed");
            self.output[i] = item.clone();
            let id = item["id"].clone();
            out.push(self.ev(
                "response.function_call_arguments.done",
                json!({"item_id": id, "output_index": i, "arguments": args}),
            ));
            out.push(self.ev(
                "response.output_item.done",
                json!({"output_index": i, "item": item}),
            ));
        }
        out
    }

    fn start(&mut self) -> Vec<Event> {
        let r = self.resp.clone();
        vec![
            self.ev("response.created", json!({"response": r})),
            self.ev("response.in_progress", json!({"response": r})),
        ]
    }

    fn chunk(&mut self, c: &Value) -> Vec<Event> {
        let mut out = Vec::new();
        if c["usage"].is_object() {
            self.usage = c["usage"].clone();
        }
        let Some(choice) = c["choices"].get(0) else {
            return out;
        };
        if let Some(f) = choice["finish_reason"].as_str() {
            self.finish = Some(f.to_string());
        }
        let d = &choice["delta"];
        if let Some(t) = d["reasoning_content"].as_str().filter(|t| !t.is_empty()) {
            if self.reasoning.is_none() {
                out.extend(self.close_message());
                let i = self.output.len();
                let id = format!("rs_{}", short_id());
                self.output
                    .push(reasoning_item(&id, "", self.summary, "in_progress"));
                let item = self.output[i].clone();
                out.push(self.ev(
                    "response.output_item.added",
                    json!({"output_index": i, "item": item}),
                ));
                self.reasoning = Some((i, String::new()));
            }
            let (i, text) = self.reasoning.as_mut().unwrap();
            text.push_str(t);
            let i = *i;
            let id = self.item_id(i);
            out.push(self.ev(
                "response.reasoning_text.delta",
                json!({"item_id": id, "output_index": i, "content_index": 0, "delta": t}),
            ));
        }
        if let Some(t) = d["content"].as_str().filter(|t| !t.is_empty()) {
            out.extend(self.close_reasoning());
            if self.message.is_none() {
                let i = self.output.len();
                let id = format!("msg_{}", hex_id());
                self.output.push(message_item(&id, "", "in_progress"));
                let item = self.output[i].clone();
                out.push(self.ev(
                    "response.output_item.added",
                    json!({"output_index": i, "item": item}),
                ));
                out.push(self.ev("response.content_part.added", json!({"item_id": id, "output_index": i, "content_index": 0, "part": text_part("")})));
                self.message = Some((i, String::new()));
            }
            let (i, text) = self.message.as_mut().unwrap();
            text.push_str(t);
            let i = *i;
            let id = self.item_id(i);
            out.push(self.ev("response.output_text.delta", json!({"item_id": id, "output_index": i, "content_index": 0, "delta": t, "logprobs": []})));
        }
        for tc in d["tool_calls"].as_array().into_iter().flatten() {
            let k = tc["index"].as_u64().unwrap_or(0);
            if let Some(name) = tc["function"]["name"].as_str().filter(|n| !n.is_empty()) {
                out.extend(self.close_reasoning());
                out.extend(self.close_message());
                let i = self.output.len();
                let item = call_item(
                    &format!("fc_{}", &hex_id()[..8]),
                    &format!("call_{}", short_id()),
                    &json!(name),
                    "",
                    "in_progress",
                );
                self.output.push(item.clone());
                out.push(self.ev(
                    "response.output_item.added",
                    json!({"output_index": i, "item": item}),
                ));
                self.calls.insert(k, (i, String::new()));
            }
            if let Some(a) = tc["function"]["arguments"]
                .as_str()
                .filter(|a| !a.is_empty())
            {
                if let Some((i, args)) = self.calls.get_mut(&k) {
                    args.push_str(a);
                    let i = *i;
                    let id = self.item_id(i);
                    out.push(self.ev(
                        "response.function_call_arguments.delta",
                        json!({"item_id": id, "output_index": i, "delta": a}),
                    ));
                }
            }
        }
        out
    }

    fn done(&mut self) -> Vec<Event> {
        let mut out = self.close_reasoning();
        out.extend(self.close_message());
        out.extend(self.close_calls());
        if self.output.is_empty() {
            self.output
                .push(message_item(&format!("msg_{}", hex_id()), "", "completed"));
        }
        let output = self.output.clone();
        let mut resp = self.resp.clone();
        finish_response(&mut resp, output, self.finish.as_deref(), &self.usage);
        self.resp = resp.clone();
        let kind = if resp["status"] == "incomplete" {
            "response.incomplete"
        } else {
            "response.completed"
        };
        out.push(self.ev(kind, json!({"response": resp})));
        out
    }

    fn fail(&mut self, e: &ChatError) -> Vec<Event> {
        let mut resp = self.resp.clone();
        resp["status"] = json!("failed");
        resp["error"] = json!({"code": "server_error", "message": e.message});
        self.resp = resp.clone();
        vec![self.ev("response.failed", json!({"response": resp}))]
    }
}

fn stream(
    s: Arc<ServerState>,
    chunks: crate::compat::ChunkStream,
    resp: Value,
    history: Vec<Value>,
    store_on: bool,
    summary: bool,
) -> Response {
    let st = Streamer {
        seq: 0,
        resp,
        output: Vec::new(),
        summary,
        reasoning: None,
        message: None,
        calls: HashMap::new(),
        finish: None,
        usage: Value::Null,
    };
    let state = (chunks, Some(st), true, s, history, store_on);
    let events = futures_util::stream::unfold(
        state,
        |(mut chunks, st, first, s, history, store_on)| async move {
            let mut st = st?;
            if first {
                let ev = st.start();
                return Some((ev, (chunks, Some(st), false, s, history, store_on)));
            }
            match chunks.next().await {
                Some(Ok(c)) => {
                    let ev = st.chunk(&c);
                    Some((ev, (chunks, Some(st), false, s, history, store_on)))
                }
                end => {
                    let ev = match end {
                        Some(Err(e)) => st.fail(&e),
                        _ => st.done(),
                    };
                    if store_on {
                        let mut h = history.clone();
                        h.extend(output_messages(
                            st.resp["output"]
                                .as_array()
                                .map(Vec::as_slice)
                                .unwrap_or(&[]),
                        ));
                        let id = st.resp["id"].as_str().unwrap_or("").to_string();
                        s.responses.as_ref().unwrap().lock().insert(
                            id,
                            Stored {
                                response: st.resp.clone(),
                                history: h,
                                task: None,
                            },
                        );
                    }
                    Some((ev, (chunks, None, false, s, history, store_on)))
                }
            }
        },
    )
    .flat_map(|evs| futures_util::stream::iter(evs.into_iter().map(Ok::<_, Infallible>)));
    Sse::new(events)
        .keep_alive(KeepAlive::default())
        .into_response()
}

/// `GET /v1/responses/{id}`.
pub(crate) async fn retrieve(
    State(s): State<Arc<ServerState>>,
    Path(id): Path<String>,
) -> Response {
    let Some(store) = &s.responses else {
        return store_disabled("response_id");
    };
    if !id.starts_with("resp_") {
        return invalid_id(&id);
    }
    match store.lock().get(&id) {
        Some(e) => Json(e.response.clone()).into_response(),
        None => not_found(&id),
    }
}

/// `POST /v1/responses/{id}/cancel`: stops a queued or running background
/// response; a finished one comes back unchanged.
pub(crate) async fn cancel(State(s): State<Arc<ServerState>>, Path(id): Path<String>) -> Response {
    let Some(store) = &s.responses else {
        return store_disabled("response_id");
    };
    if !id.starts_with("resp_") {
        return invalid_id(&id);
    }
    let mut map = store.lock();
    let Some(e) = map.get_mut(&id) else {
        return not_found(&id);
    };
    if e.response["status"] == "queued" || e.response["status"] == "in_progress" {
        e.response["status"] = json!("cancelled");
        // Dropping the chat call drops its output channel, which aborts
        // the engine request.
        if let Some(t) = e.task.take() {
            t.abort();
        }
    }
    Json(e.response.clone()).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_items_become_chat_messages() {
        let input = json!([
            {"role": "developer", "content": "D"},
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "q"}]},
            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "think"}]},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "a"}]},
            {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{\"x\":1}"},
            {"type": "function_call", "call_id": "c2", "name": "g", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": "R1"},
            {"type": "function_call_output", "call_id": "c2", "output": [{"type": "input_text", "text": "R2"}]},
        ]);
        assert_eq!(
            input_messages(&input).unwrap(),
            vec![
                json!({"role": "system", "content": "D"}),
                json!({"role": "user", "content": "q"}),
                json!({"role": "assistant", "content": "a", "reasoning_content": "think", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"x\":1}"}},
                    {"id": "c2", "type": "function", "function": {"name": "g", "arguments": "{}"}},
                ]}),
                json!({"role": "tool", "tool_call_id": "c1", "content": "R1"}),
                json!({"role": "tool", "tool_call_id": "c2", "content": "R2"}),
            ]
        );
        assert!(input_messages(
            &json!([{"type": "function_call", "call_id": "c", "name": "f", "arguments": "{\"x\""}])
        )
        .unwrap_err()
        .message
        .contains("not complete JSON"));
        assert!(input_messages(&json!([{"type": "web_search_call"}]))
            .unwrap_err()
            .message
            .contains("not supported"));
    }
}
