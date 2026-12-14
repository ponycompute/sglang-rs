//! Ollama-compatible API: `/api/chat`, `/api/generate`, `/api/tags` and
//! `/api/show` (SGLang's `entrypoints/ollama/serving.py`). Replies are
//! newline-delimited JSON when streaming.

use std::sync::Arc;
use std::time::Instant;

use axum::body::Body;
use axum::extract::State;
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures_util::StreamExt;
use serde_json::{json, Value};

use crate::compat::{
    content_text, run_chat, run_generate, set_reasoning, timestamp, AnyJson, ChatError, ChatOut,
};
use crate::ServerState;

fn error_response(e: ChatError) -> Response {
    (e.status, Json(json!({"error": e.message}))).into_response()
}

/// Ollama `options` as sampling fields (SGLang's
/// `_convert_options_to_sampling_params`), with Ollama's longer default
/// length.
fn options(opts: &Value, max_key: &str, stop_key: &str) -> serde_json::Map<String, Value> {
    let mut m = serde_json::Map::new();
    for (from, to) in [
        ("temperature", "temperature"),
        ("top_p", "top_p"),
        ("top_k", "top_k"),
        ("num_predict", max_key),
        ("stop", stop_key),
        ("presence_penalty", "presence_penalty"),
        ("frequency_penalty", "frequency_penalty"),
        ("seed", "seed"),
    ] {
        if let Some(v) = opts.get(from).filter(|v| !v.is_null()) {
            m.insert(to.into(), v.clone());
        }
    }
    m.entry(max_key.to_string()).or_insert(json!(2048));
    m
}

/// Ollama reports `length` when it ran out of tokens, `stop` otherwise.
fn done_reason(openai_finish: Option<&str>) -> &'static str {
    match openai_finish {
        Some("length") => "length",
        _ => "stop",
    }
}

fn ndjson(lines: impl futures_util::Stream<Item = Value> + Send + 'static) -> Response {
    let body =
        Body::from_stream(lines.map(|v| Ok::<_, std::convert::Infallible>(format!("{v}\n"))));
    ([(header::CONTENT_TYPE, "application/x-ndjson")], body).into_response()
}

/// `format`: `"json"` or a JSON schema.
fn response_format(format: &Value) -> Option<Value> {
    match format {
        Value::String(f) if f == "json" => Some(json!({"type": "json_object"})),
        Value::Object(_) => Some(
            json!({"type": "json_schema", "json_schema": {"name": "response", "schema": format}}),
        ),
        _ => None,
    }
}

/// `POST /api/chat`.
pub(crate) async fn chat(
    State(s): State<Arc<ServerState>>,
    headers: HeaderMap,
    AnyJson(req): AnyJson,
) -> Response {
    let start = Instant::now();
    let model = req["model"]
        .as_str()
        .map(str::to_string)
        .unwrap_or_else(|| s.model_name.clone());
    let Some(msgs) = req["messages"].as_array() else {
        return error_response(ChatError::bad("messages: Field required"));
    };
    let stream = req["stream"].as_bool().unwrap_or(true);
    let messages: Vec<Value> = msgs
        .iter()
        .map(|m| {
            let mut out = json!({"role": m["role"], "content": content_text(&m["content"])});
            if let Some(calls) = m["tool_calls"].as_array() {
                out["tool_calls"] = Value::Array(
                    calls
                        .iter()
                        .enumerate()
                        .map(|(i, c)| {
                            let args = &c["function"]["arguments"];
                            json!({"id": format!("call_{i}"), "type": "function", "function": {
                                "name": c["function"]["name"],
                                "arguments": if args.is_string() { args.clone() } else { json!(args.to_string()) },
                            }})
                        })
                        .collect(),
                );
            }
            out
        })
        .collect();
    let mut body = Value::Object(options(&req["options"], "max_tokens", "stop"));
    body["messages"] = Value::Array(messages);
    body["model"] = json!(model);
    body["stream"] = json!(stream);
    if stream {
        body["stream_options"] = json!({"include_usage": true});
    }
    if let Some(rf) = response_format(&req["format"]) {
        body["response_format"] = rf;
    }
    if req["tools"].is_array() {
        body["tools"] = req["tools"].clone();
    }
    if let Some(think) = req["think"].as_bool() {
        if s.reasoning_parser.is_some() {
            if let Err(e) = set_reasoning(&s, &mut body, think, "Ollama") {
                return error_response(e);
            }
        }
    }
    match run_chat(s, headers, body).await {
        Err(e) => error_response(e),
        Ok(ChatOut::Full(v)) => {
            let m = &v["choices"][0]["message"];
            Json(json!({
                "model": model,
                "created_at": timestamp(),
                "message": chat_message(m),
                "done": true,
                "done_reason": done_reason(v["choices"][0]["finish_reason"].as_str()),
                "total_duration": start.elapsed().as_nanos() as u64,
                "prompt_eval_count": v["usage"]["prompt_tokens"],
                "eval_count": v["usage"]["completion_tokens"],
            }))
            .into_response()
        }
        Ok(ChatOut::Stream(chunks)) => {
            let mut finish: Option<String> = None;
            let lines = chunks
                .map(Some)
                .chain(futures_util::stream::iter([None]))
                .filter_map(move |item| {
                    let line = match item {
                        Some(Ok(c)) => {
                            let choice = &c["choices"][0];
                            if let Some(f) = choice["finish_reason"].as_str() {
                                finish = Some(f.to_string());
                            }
                            let d = &choice["delta"];
                            let has = ["content", "reasoning_content"]
                                .iter()
                                .any(|k| d[*k].as_str().is_some_and(|t| !t.is_empty()))
                                || d["tool_calls"].is_array();
                            if c["choices"].as_array().is_some_and(Vec::is_empty)
                                && c["usage"].is_object()
                            {
                                Some(json!({
                                    "model": model, "created_at": timestamp(),
                                    "message": {"role": "assistant", "content": ""},
                                    "done": true, "done_reason": done_reason(finish.as_deref()),
                                    "total_duration": start.elapsed().as_nanos() as u64,
                                    "prompt_eval_count": c["usage"]["prompt_tokens"],
                                    "eval_count": c["usage"]["completion_tokens"],
                                }))
                            } else if has {
                                Some(json!({
                                    "model": model, "created_at": timestamp(),
                                    "message": chat_message(d), "done": false,
                                }))
                            } else {
                                None
                            }
                        }
                        Some(Err(e)) => Some(json!({"error": e.message})),
                        None => None,
                    };
                    std::future::ready(line)
                });
            ndjson(lines)
        }
    }
}

/// An OpenAI message or delta as an Ollama message.
fn chat_message(m: &Value) -> Value {
    let mut out = json!({"role": "assistant", "content": m["content"].as_str().unwrap_or("")});
    if let Some(t) = m["reasoning_content"].as_str().filter(|t| !t.is_empty()) {
        out["thinking"] = json!(t);
    }
    if let Some(calls) = m["tool_calls"].as_array().filter(|c| !c.is_empty()) {
        out["tool_calls"] = Value::Array(
            calls
                .iter()
                .filter(|c| c["function"]["name"].is_string())
                .map(|c| {
                    let args = c["function"]["arguments"]
                        .as_str()
                        .and_then(|a| serde_json::from_str::<Value>(a).ok())
                        .unwrap_or_else(|| json!({}));
                    json!({"function": {"name": c["function"]["name"], "arguments": args}})
                })
                .collect(),
        );
    }
    out
}

/// `POST /api/generate`: a raw prompt, `system` put in front.
pub(crate) async fn generate(State(s): State<Arc<ServerState>>, AnyJson(req): AnyJson) -> Response {
    let start = Instant::now();
    let model = req["model"]
        .as_str()
        .map(str::to_string)
        .unwrap_or_else(|| s.model_name.clone());
    let stream = req["stream"].as_bool().unwrap_or(true);
    let mut prompt = req["prompt"].as_str().unwrap_or("").to_string();
    if let Some(sys) = req["system"].as_str().filter(|t| !t.is_empty()) {
        prompt = format!("{sys}\n\n{prompt}");
    }
    // The Ollama CLI sends an empty request to load the model.
    if prompt.trim().is_empty() {
        let v = json!({"model": model, "created_at": timestamp(), "response": "", "done": true, "done_reason": "stop"});
        return if stream {
            ndjson(futures_util::stream::iter([v]))
        } else {
            Json(v).into_response()
        };
    }
    let mut params = options(&req["options"], "max_new_tokens", "stop");
    match &req["format"] {
        Value::String(f) if f == "json" => {
            params.insert("json_schema".into(), json!(r#"{"type": "object"}"#));
        }
        f @ Value::Object(_) => {
            params.insert("json_schema".into(), json!(f.to_string()));
        }
        _ => {}
    }
    let body = json!({"text": prompt, "sampling_params": params, "stream": stream});
    match run_generate(s, body).await {
        Err(e) => error_response(e),
        Ok(ChatOut::Full(v)) => Json(json!({
            "model": model,
            "created_at": timestamp(),
            "response": v["text"],
            "done": true,
            "done_reason": native_done_reason(&v),
            "total_duration": start.elapsed().as_nanos() as u64,
            "prompt_eval_count": v["meta_info"]["prompt_tokens"],
            "eval_count": v["meta_info"]["completion_tokens"],
        }))
        .into_response(),
        Ok(ChatOut::Stream(chunks)) => {
            let mut seen = 0usize;
            let lines = chunks.flat_map(move |item| {
                let out: Vec<Value> = match item {
                    Ok(v) => {
                        let text = v["text"].as_str().unwrap_or("");
                        let delta = text.get(seen..).unwrap_or("").to_string();
                        seen = text.len();
                        let mut out = Vec::new();
                        if !delta.is_empty() {
                            out.push(json!({"model": model, "created_at": timestamp(), "response": delta, "done": false}));
                        }
                        if !v["meta_info"]["finish_reason"].is_null() {
                            out.push(json!({
                                "model": model, "created_at": timestamp(), "response": "", "done": true,
                                "done_reason": native_done_reason(&v),
                                "total_duration": start.elapsed().as_nanos() as u64,
                                "prompt_eval_count": v["meta_info"]["prompt_tokens"],
                                "eval_count": v["meta_info"]["completion_tokens"],
                            }));
                        }
                        out
                    }
                    Err(e) => vec![json!({"error": e.message})],
                };
                futures_util::stream::iter(out)
            });
            ndjson(lines)
        }
    }
}

fn native_done_reason(v: &Value) -> &'static str {
    match v["meta_info"]["finish_reason"]["type"].as_str() {
        Some("length") => "length",
        _ => "stop",
    }
}

fn family(model: &str) -> String {
    let mut f = model.rsplit('/').next().unwrap_or(model).to_string();
    for suffix in ["-Instruct", "-Chat", "-Base"] {
        if let Some(stripped) = f.strip_suffix(suffix) {
            f = stripped.to_string();
            break;
        }
    }
    f
}

/// `GET /api/tags`: the served model.
pub(crate) async fn tags(State(s): State<Arc<ServerState>>) -> Json<Value> {
    let name = &s.model_name;
    Json(json!({"models": [{
        "name": name,
        "model": name,
        "modified_at": timestamp(),
        "size": 0,
        "digest": "sha256:sglang0000000000000000000000000000000000000000000000000000000000",
        "details": {
            "format": "sglang",
            "family": name.rsplit('/').next().unwrap_or(name),
            "parameter_size": "unknown",
        },
    }]}))
}

/// `POST /api/show`.
pub(crate) async fn show(State(s): State<Arc<ServerState>>, AnyJson(req): AnyJson) -> Response {
    let Some(model) = req["model"].as_str() else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "model: Field required"})),
        )
            .into_response();
    };
    let fam = family(model);
    let ctx = s.context_length;
    Json(json!({
        "license": "",
        "modelfile": format!("FROM {model}\nPARAMETER num_ctx {ctx}\n"),
        "parameters": format!("num_ctx {ctx}"),
        "template": "",
        "modified_at": timestamp(),
        "details": {
            "parent_model": "", "format": "sglang", "family": fam, "families": [fam],
            "parameter_size": "unknown", "quantization_level": "",
        },
        "model_info": {
            "general.architecture": fam,
            "general.name": model,
            "general.parameter_count": 0,
            format!("{fam}.context_length"): ctx,
            format!("{fam}.block_count"): 0,
            format!("{fam}.embedding_length"): 0,
            format!("{fam}.attention.head_count"): 0,
        },
        "capabilities": ["completion"],
    }))
    .into_response()
}
