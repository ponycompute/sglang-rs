//! Shared plumbing for the APIs that SGLang serves by translating to
//! `/v1/chat/completions` (Anthropic Messages, Ollama and the Responses
//! API): build an OpenAI chat body, run it through the chat handler, and
//! read back the reply or its stream of chunks.

use std::sync::Arc;

use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures_util::stream::BoxStream;
use futures_util::StreamExt;
use serde_json::Value;

use crate::protocol::ChatRequest;
use crate::{chat_completions, ServerState};

/// A failed chat call: HTTP status and message.
#[derive(Debug, Clone)]
pub(crate) struct ChatError {
    pub status: StatusCode,
    pub message: String,
}

impl ChatError {
    pub fn bad(message: impl Into<String>) -> Self {
        ChatError {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
        }
    }
}

/// One item of a chat stream: an OpenAI `chat.completion.chunk`, or the
/// error envelope the chat stream ends with.
pub(crate) type ChunkStream = BoxStream<'static, std::result::Result<Value, ChatError>>;

pub(crate) enum ChatOut {
    Full(Value),
    Stream(ChunkStream),
}

/// Runs an OpenAI chat-completions body through the chat handler.
pub(crate) async fn run_chat(
    s: Arc<ServerState>,
    headers: HeaderMap,
    body: Value,
) -> std::result::Result<ChatOut, ChatError> {
    let stream = body.get("stream").and_then(Value::as_bool) == Some(true);
    let req: ChatRequest =
        serde_json::from_value(body).map_err(|e| ChatError::bad(e.to_string()))?;
    let res = chat_completions(State(s), headers, Json(req))
        .await
        .map_err(|e| ChatError {
            status: e.0,
            message: e.1,
        })?;
    if res.status() != StatusCode::OK {
        let status = res.status();
        let v = read_json(res).await?;
        return Err(ChatError {
            status,
            message: v["message"]
                .as_str()
                .unwrap_or("request failed")
                .to_string(),
        });
    }
    if !stream {
        return Ok(ChatOut::Full(read_json(res).await?));
    }
    Ok(ChatOut::Stream(sse_values(res.into_body())))
}

/// Runs a native `/generate` body; a stream yields its cumulative outputs.
pub(crate) async fn run_generate(
    s: Arc<ServerState>,
    body: Value,
) -> std::result::Result<ChatOut, ChatError> {
    let stream = body.get("stream").and_then(Value::as_bool) == Some(true);
    let req: crate::protocol::GenerateBody =
        serde_json::from_value(body).map_err(|e| ChatError::bad(e.to_string()))?;
    let res = crate::generate_inner(State(s), Json(req))
        .await
        .map_err(|e| ChatError {
            status: e.0,
            message: e.1,
        })?;
    if res.status() != StatusCode::OK {
        let status = res.status();
        let v = read_json(res).await?;
        return Err(ChatError {
            status,
            message: v["message"]
                .as_str()
                .unwrap_or("request failed")
                .to_string(),
        });
    }
    if !stream {
        return Ok(ChatOut::Full(read_json(res).await?));
    }
    Ok(ChatOut::Stream(sse_values(res.into_body())))
}

async fn read_json(res: Response) -> std::result::Result<Value, ChatError> {
    let bytes = axum::body::to_bytes(res.into_body(), usize::MAX)
        .await
        .map_err(|e| ChatError {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: e.to_string(),
        })?;
    serde_json::from_slice(&bytes).map_err(|e| ChatError {
        status: StatusCode::INTERNAL_SERVER_ERROR,
        message: e.to_string(),
    })
}

/// The JSON `data:` payloads of an SSE body, up to `[DONE]`. An
/// `{"error": ...}` payload becomes an `Err`.
fn sse_values(body: Body) -> ChunkStream {
    struct St {
        body: futures_util::stream::BoxStream<'static, Result<axum::body::Bytes, axum::Error>>,
        buf: String,
        done: bool,
    }
    let st = St {
        body: body.into_data_stream().boxed(),
        buf: String::new(),
        done: false,
    };
    futures_util::stream::unfold(st, |mut st| async move {
        loop {
            if st.done {
                return None;
            }
            if let Some(end) = st.buf.find("\n\n") {
                let event: String = st.buf.drain(..end + 2).collect();
                let data: Vec<&str> = event
                    .lines()
                    .filter_map(|l| l.strip_prefix("data:").map(str::trim_start))
                    .collect();
                if data.is_empty() {
                    continue;
                }
                let data = data.join("\n");
                if data == "[DONE]" {
                    return None;
                }
                let item = match serde_json::from_str::<Value>(&data) {
                    Ok(v) if v.get("error").is_some() => {
                        st.done = true;
                        let e = &v["error"];
                        let status = e["code"]
                            .as_u64()
                            .and_then(|c| StatusCode::from_u16(c as u16).ok())
                            .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
                        Err(ChatError {
                            status,
                            message: e["message"].as_str().unwrap_or("stream error").to_string(),
                        })
                    }
                    Ok(v) => Ok(v),
                    Err(e) => {
                        st.done = true;
                        Err(ChatError {
                            status: StatusCode::INTERNAL_SERVER_ERROR,
                            message: e.to_string(),
                        })
                    }
                };
                return Some((item, st));
            }
            match st.body.next().await {
                Some(Ok(b)) => st.buf.push_str(&String::from_utf8_lossy(&b)),
                _ => return None,
            }
        }
    })
    .boxed()
}

/// Text of a message's content: a string, or the text of its `text`
/// parts joined by newlines.
pub(crate) fn content_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter(|p| {
                matches!(
                    p["type"].as_str(),
                    Some("text" | "input_text" | "output_text")
                )
            })
            .filter_map(|p| p["text"].as_str())
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

/// Turns reasoning on or off for a request the way the server's reasoning
/// parser reads it back (SGLang's `apply_reasoning_enabled`).
pub(crate) fn set_reasoning(
    s: &ServerState,
    body: &mut Value,
    enabled: bool,
    api: &str,
) -> std::result::Result<(), ChatError> {
    use sglang_reasoning::ReasoningDefault::*;
    let Some(name) = s.reasoning_parser.as_deref() else {
        if enabled {
            return Err(ChatError::bad(format!(
                "{api} thinking is not supported for models without a reasoning parser"
            )));
        }
        return Ok(());
    };
    let Some(spec) = sglang_reasoning::spec(name) else {
        return Ok(());
    };
    let kwarg = |body: &mut Value, k: &str, v: Value| {
        if !body["chat_template_kwargs"].is_object() {
            body["chat_template_kwargs"] = serde_json::json!({});
        }
        body["chat_template_kwargs"][k] = v;
    };
    match spec.default {
        Always if !enabled => {
            return Err(ChatError::bad(format!(
                "Reasoning parser '{name}' is always-on and cannot be disabled via {api} thinking"
            )))
        }
        Always => {}
        Toggle(k) | Explicit(k) => kwarg(body, k, Value::Bool(enabled)),
        Mistral => body["reasoning_effort"] = (if enabled { "medium" } else { "none" }).into(),
        Hunyuan => body["reasoning_effort"] = (if enabled { "medium" } else { "no_think" }).into(),
        MiniMaxM3 => kwarg(
            body,
            "thinking_mode",
            (if enabled { "enabled" } else { "disabled" }).into(),
        ),
        IQuest => {
            kwarg(body, "thinking", Value::Bool(enabled));
            kwarg(body, "enable_thinking", Value::Bool(enabled));
        }
        Never if enabled => {
            return Err(ChatError::bad(format!(
                "{api} thinking is not supported for reasoning parser '{name}'"
            )))
        }
        Never => {}
    }
    Ok(())
}

/// RFC 3339 UTC time with milliseconds, as Ollama writes `created_at`.
pub(crate) fn timestamp() -> String {
    let d = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let secs = d.as_secs() as i64;
    let (days, rem) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    // Civil date from days since 1970-01-01 (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if month <= 2 { y + 1 } else { y };
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{:03}Z",
        rem / 3600,
        rem % 3600 / 60,
        rem % 60,
        d.subsec_millis()
    )
}

/// A random-looking hex id (process-unique; not cryptographic).
pub(crate) fn hex_id() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static N: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed);
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64;
    let mix = |mut x: u64| {
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51afd7ed558ccd);
        x ^= x >> 33;
        x = x.wrapping_mul(0xc4ceb9fe1a85ec53);
        x ^ (x >> 33)
    };
    format!(
        "{:016x}{:016x}",
        mix(t ^ n.rotate_left(32)),
        mix(n.wrapping_add(t))
    )
}

/// A JSON body whatever its content type, as Ollama clients (and `curl
/// -d`) do not always send `application/json`.
pub(crate) struct AnyJson(pub(crate) Value);

impl<S: Send + Sync> axum::extract::FromRequest<S> for AnyJson {
    type Rejection = Response;

    async fn from_request(req: axum::extract::Request, state: &S) -> Result<Self, Response> {
        let bytes = axum::body::Bytes::from_request(req, state)
            .await
            .map_err(IntoResponse::into_response)?;
        serde_json::from_slice(&bytes).map(AnyJson).map_err(|e| {
            (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({"error": format!("invalid JSON body: {e}")})),
            )
                .into_response()
        })
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn timestamp_is_rfc3339_utc() {
        let t = super::timestamp();
        assert_eq!(t.len(), 24, "{t}");
        assert!(t.ends_with('Z') && t.as_bytes()[10] == b'T', "{t}");
        assert!(t.starts_with("20"), "{t}");
    }
}
