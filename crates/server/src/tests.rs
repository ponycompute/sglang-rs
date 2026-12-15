use super::*;
use axum::body::Body;
use axum::http::Request;
use http_body_util::BodyExt;
use sglang_engine::{Engine, EngineConfig};
use sglang_model::{Llama, ModelConfig};
use sglang_tokenizer::testing::test_tokenizer;
use tower::ServiceExt;

fn app() -> Router {
    app_with(None)
}

fn app_with(tool_call_parser: Option<&str>) -> Router {
    app_full(tool_call_parser, None)
}

fn app_full(tool_call_parser: Option<&str>, reasoning_parser: Option<&str>) -> Router {
    app_custom(
        test_tokenizer(),
        PLAIN_CHAT_TEMPLATE,
        tool_call_parser,
        reasoning_parser,
    )
}

fn app_custom(
    tok: sglang_tokenizer::Tokenizer,
    template: &str,
    tool_call_parser: Option<&str>,
    reasoning_parser: Option<&str>,
) -> Router {
    router(Arc::new(state_custom(
        tok,
        template,
        tool_call_parser,
        reasoning_parser,
    )))
}

fn state_custom(
    tok: sglang_tokenizer::Tokenizer,
    template: &str,
    tool_call_parser: Option<&str>,
    reasoning_parser: Option<&str>,
) -> ServerState {
    let tok = Arc::new(tok);
    let t2 = tok.clone();
    let engine = EngineHandle::spawn(move || {
        let mcfg = ModelConfig::tiny(t2.vocab_size());
        let model = Llama::random(&mcfg, 11, &sglang_model::test_device()).unwrap();
        Engine::new(model, t2, EngineConfig::new(512)).unwrap()
    })
    .unwrap();
    let tmpl = ChatTemplate::new(template, None, None).unwrap();
    ServerState::new(
        engine,
        tok,
        Some(tmpl),
        "tiny".into(),
        "dummy".into(),
        2048,
        json!({"load_format": "dummy"}),
    )
    .with_tool_call_parser(tool_call_parser.map(str::to_string))
    .with_reasoning_parser(reasoning_parser.map(str::to_string))
}

async fn call(app: &Router, method: &str, uri: &str, body: Option<Value>) -> (StatusCode, String) {
    let req = Request::builder().method(method).uri(uri);
    let req = match body {
        Some(b) => req
            .header("content-type", "application/json")
            .body(Body::from(b.to_string()))
            .unwrap(),
        None => req.body(Body::empty()).unwrap(),
    };
    let res = app.clone().oneshot(req).await.unwrap();
    let status = res.status();
    let bytes = res.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

async fn post(app: &Router, uri: &str, body: Value) -> (StatusCode, Value) {
    let (s, text) = call(app, "POST", uri, Some(body)).await;
    (
        s,
        serde_json::from_str(&text).unwrap_or(Value::String(text)),
    )
}

/// The `data:` payloads of an SSE body.
fn sse_events(body: &str) -> Vec<String> {
    body.lines()
        .filter_map(|l| l.strip_prefix("data: ").or_else(|| l.strip_prefix("data:")))
        .map(str::to_string)
        .collect()
}

fn greedy(max: usize) -> Value {
    json!({"temperature": 0.0, "max_new_tokens": max, "ignore_eos": true})
}

#[tokio::test]
async fn health_models_and_info() {
    let app = app();
    assert_eq!(call(&app, "GET", "/health", None).await.0, StatusCode::OK);
    assert_eq!(
        call(&app, "GET", "/health_generate", None).await.0,
        StatusCode::OK
    );
    let (_, m) = call(&app, "GET", "/v1/models", None).await;
    let m: Value = serde_json::from_str(&m).unwrap();
    assert_eq!(m["data"][0]["id"], "tiny");
    let (_, info) = call(&app, "GET", "/get_model_info", None).await;
    assert!(info.contains("\"is_generation\":true"));
    let (_, info) = call(&app, "GET", "/get_server_info", None).await;
    let info: Value = serde_json::from_str(&info).unwrap();
    assert!(info["stats"]["forward_passes"].as_u64().unwrap() >= 1);
}

#[tokio::test]
async fn generate_native_single_and_batch() {
    let app = app();
    let (s, v) = post(
        &app,
        "/generate",
        json!({"text": "hello world", "sampling_params": greedy(8)}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["output_ids"].as_array().unwrap().len(), 8);
    assert_eq!(v["meta_info"]["finish_reason"]["type"], "length");
    assert_eq!(v["meta_info"]["completion_tokens"], 8);

    // Same prompt again: deterministic, and the prefix cache is used.
    let (_, v2) = post(
        &app,
        "/generate",
        json!({"text": "hello world", "sampling_params": greedy(8)}),
    )
    .await;
    assert_eq!(v["output_ids"], v2["output_ids"]);
    assert_eq!(v["text"], v2["text"]);

    let (_, b) = post(
        &app,
        "/generate",
        json!({"text": ["hello world", "the cat"], "sampling_params": greedy(4), "return_logprob": true}),
    )
    .await;
    let b = b.as_array().unwrap();
    assert_eq!(b.len(), 2);
    assert_eq!(
        b[0]["output_ids"],
        json!(v["output_ids"].as_array().unwrap()[..4])
    );
    assert_eq!(
        b[1]["meta_info"]["output_token_logprobs"]
            .as_array()
            .unwrap()
            .len(),
        4
    );
}

#[tokio::test]
async fn generate_streams_cumulative_text() {
    let app = app();
    let (_, full) = post(
        &app,
        "/generate",
        json!({"text": "abc abc", "sampling_params": greedy(6)}),
    )
    .await;
    let (s, body) = call(
        &app,
        "POST",
        "/generate",
        Some(json!({"text": "abc abc", "sampling_params": greedy(6), "stream": true})),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    let ev = sse_events(&body);
    assert_eq!(ev.last().unwrap(), "[DONE]");
    let last: Value = serde_json::from_str(&ev[ev.len() - 2]).unwrap();
    assert_eq!(last["text"], full["text"]);
    assert_eq!(last["meta_info"]["finish_reason"]["type"], "length");
}

#[tokio::test]
async fn completions_basic_n_echo_logprobs() {
    let app = app();
    let (s, v) = post(
        &app,
        "/v1/completions",
        json!({"model": "tiny", "prompt": "hello world", "max_tokens": 5, "temperature": 0.0,
               "ignore_eos": true, "logprobs": 2, "echo": true}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["object"], "text_completion");
    let c = &v["choices"][0];
    assert!(c["text"].as_str().unwrap().starts_with("hello world"));
    assert_eq!(c["finish_reason"], "length");
    // echo + logprobs: the prompt's tokens come first, the first with no
    // logprob, then the 5 generated ones.
    let p = v["usage"]["prompt_tokens"].as_u64().unwrap() as usize;
    let lp = &c["logprobs"];
    assert_eq!(lp["tokens"].as_array().unwrap().len(), p + 5);
    assert!(lp["token_logprobs"][0].is_null());
    assert!(lp["top_logprobs"][0].is_null());
    assert!(lp["token_logprobs"][1].as_f64().unwrap() <= 0.0);
    assert_eq!(lp["top_logprobs"][p].as_object().unwrap().len().min(2), 2);
    assert_eq!(lp["text_offset"][0], 0);
    let offs: Vec<u64> = lp["text_offset"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| o.as_u64().unwrap())
        .collect();
    assert!(offs.windows(2).all(|w| w[0] <= w[1]));
    assert_eq!(v["usage"]["completion_tokens"], 5);

    // logprobs without echo: only the generated tokens, offsets from 0.
    let (_, v) = post(
        &app,
        "/v1/completions",
        json!({"prompt": "hello world", "max_tokens": 3, "temperature": 0.0,
               "ignore_eos": true, "logprobs": 1}),
    )
    .await;
    let lp = &v["choices"][0]["logprobs"];
    assert_eq!(lp["tokens"].as_array().unwrap().len(), 3);
    assert_eq!(lp["text_offset"][0], 0);

    // n = 3 with a seed: three choices, prompt counted once.
    let (_, v) = post(
        &app,
        "/v1/completions",
        json!({"prompt": "the cat", "max_tokens": 6, "temperature": 1.0, "n": 3, "seed": 7, "ignore_eos": true}),
    )
    .await;
    assert_eq!(v["choices"].as_array().unwrap().len(), 3);
    assert_eq!(v["usage"]["completion_tokens"], 18);
    let p = v["usage"]["prompt_tokens"].as_u64().unwrap();
    assert!(p > 0 && p < 10);
}

#[tokio::test]
async fn completions_stream_matches_and_reports_usage() {
    let app = app();
    let body =
        json!({"prompt": "hello world", "max_tokens": 7, "temperature": 0.0, "ignore_eos": true});
    let (_, full) = post(&app, "/v1/completions", body.clone()).await;
    let mut sb = body.clone();
    sb["stream"] = json!(true);
    sb["stream_options"] = json!({"include_usage": true});
    let (_, text) = call(&app, "POST", "/v1/completions", Some(sb)).await;
    let ev = sse_events(&text);
    assert_eq!(ev.last().unwrap(), "[DONE]");
    let chunks: Vec<Value> = ev[..ev.len() - 1]
        .iter()
        .map(|e| serde_json::from_str(e).unwrap())
        .collect();
    let joined: String = chunks
        .iter()
        .filter_map(|c| c["choices"].get(0).and_then(|c| c["text"].as_str()))
        .collect();
    assert_eq!(joined, full["choices"][0]["text"].as_str().unwrap());
    let usage = chunks.last().unwrap();
    assert_eq!(usage["usage"]["completion_tokens"], 7);
    assert!(chunks
        .iter()
        .any(|c| c["choices"][0]["finish_reason"] == "length"));
}

#[tokio::test]
async fn completions_stop_string() {
    let app = app();
    let (_, full) = post(
        &app,
        "/v1/completions",
        json!({"prompt": "hello world", "max_tokens": 12, "temperature": 0.0, "ignore_eos": true}),
    )
    .await;
    let text = full["choices"][0]["text"].as_str().unwrap().to_string();
    // Stop on a short piece from the middle of the greedy output.
    let mid: String = text.chars().skip(3).take(2).collect();
    if mid.trim().is_empty() {
        return;
    }
    let (_, v) = post(
        &app,
        "/v1/completions",
        json!({"prompt": "hello world", "max_tokens": 12, "temperature": 0.0, "ignore_eos": true, "stop": mid}),
    )
    .await;
    let c = &v["choices"][0];
    assert_eq!(c["finish_reason"], "stop");
    assert_eq!(c["matched_stop"], json!(mid));
    assert!(!c["text"].as_str().unwrap().contains(&mid));
    assert!(text.starts_with(c["text"].as_str().unwrap()));
}

#[tokio::test]
async fn chat_completion_and_stream() {
    let app = app();
    let body = json!({
        "model": "tiny",
        "messages": [{"role": "system", "content": "be brief"},
                     {"role": "user", "content": [{"type": "text", "text": "hello"}]}],
        "max_tokens": 6, "temperature": 0.0, "ignore_eos": true, "logprobs": true, "top_logprobs": 2,
    });
    let (s, v) = post(&app, "/v1/chat/completions", body.clone()).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["object"], "chat.completion");
    assert_eq!(v["choices"][0]["message"]["role"], "assistant");
    assert_eq!(
        v["choices"][0]["logprobs"]["content"]
            .as_array()
            .unwrap()
            .len(),
        6
    );
    assert_eq!(
        v["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
            .as_array()
            .unwrap()
            .len(),
        2
    );

    let mut sb = body.clone();
    sb["stream"] = json!(true);
    let (_, text) = call(&app, "POST", "/v1/chat/completions", Some(sb)).await;
    let ev = sse_events(&text);
    assert_eq!(ev.last().unwrap(), "[DONE]");
    let chunks: Vec<Value> = ev[..ev.len() - 1]
        .iter()
        .map(|e| serde_json::from_str(e).unwrap())
        .collect();
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    let joined: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(
        joined,
        v["choices"][0]["message"]["content"].as_str().unwrap()
    );
    assert_eq!(
        chunks.last().unwrap()["choices"][0]["finish_reason"],
        "length"
    );
}

#[cfg(feature = "llguidance")]
#[tokio::test]
async fn chat_response_format_json_schema() {
    let app = app();
    let schema = json!({
        "type": "object",
        "properties": {"name": {"type": "string", "maxLength": 8}, "age": {"type": "integer", "minimum": 0, "maximum": 150}},
        "required": ["name", "age"],
        "additionalProperties": false,
        // Compact JSON: a random model would otherwise pad with whitespace.
        "x-guidance": {"whitespace_flexible": false},
    });
    let (s, v) = post(
        &app,
        "/v1/chat/completions",
        json!({"messages": [{"role": "user", "content": "person"}], "max_tokens": 300,
               "temperature": 0.0,
               "response_format": {"type": "json_schema", "json_schema": {"name": "p", "schema": schema}}}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let content = v["choices"][0]["message"]["content"].as_str().unwrap();
    let parsed: Value = serde_json::from_str(content).unwrap_or_else(|e| panic!("{e}: {content}"));
    assert!(parsed["name"].is_string() && parsed["age"].is_i64());
}

#[tokio::test]
async fn bad_requests_get_openai_errors() {
    let app = app();
    let (s, v) = post(
        &app,
        "/v1/completions",
        json!({"prompt": "hi", "temperature": -1.0}),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
    assert_eq!(v["object"], "error");
    assert_eq!(v["code"], 400);

    let (s, v) = post(
        &app,
        "/v1/completions",
        json!({"prompt": "hi", "stop_regex": "(?=a)"}),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
    assert!(v["message"].as_str().unwrap().contains("stop_regex"));

    let (s, _) = post(&app, "/v1/chat/completions", json!({"messages": []})).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);

    let (s, v) = post(
        &app,
        "/generate",
        json!({"input_ids": [999999], "sampling_params": greedy(2)}),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");

    let (s, _) = post(&app, "/generate", json!({"sampling_params": greedy(2)})).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);

    // The engine still serves after errors.
    let (s, _) = post(
        &app,
        "/generate",
        json!({"text": "ok", "sampling_params": greedy(2)}),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
}

#[tokio::test]
async fn generate_prompt_logprobs() {
    let app = app();
    let (s, v) = post(
        &app,
        "/generate",
        json!({"text": "the cat sat on the mat", "sampling_params": greedy(2),
               "return_logprob": true, "logprob_start_len": 0, "top_logprobs_num": 2}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let m = &v["meta_info"];
    let p = m["prompt_tokens"].as_u64().unwrap() as usize;
    let toks = m["input_token_logprobs"].as_array().unwrap();
    assert_eq!(toks.len(), p);
    assert!(toks[0][0].is_null());
    assert!(toks[1][0].as_f64().unwrap() <= 0.0);
    assert!(m["input_top_logprobs"][0].is_null());
    assert_eq!(m["input_top_logprobs"][1].as_array().unwrap().len(), 2);

    // A later start returns fewer entries; -1 returns none.
    let (_, v) = post(
        &app,
        "/generate",
        json!({"text": "the cat sat on the mat", "sampling_params": greedy(2),
               "return_logprob": true, "logprob_start_len": 3}),
    )
    .await;
    assert_eq!(
        v["meta_info"]["input_token_logprobs"]
            .as_array()
            .unwrap()
            .len(),
        p - 3
    );
    let (_, v) = post(
        &app,
        "/generate",
        json!({"text": "the cat sat on the mat", "sampling_params": greedy(2),
               "return_logprob": true, "logprob_start_len": -1}),
    )
    .await;
    assert!(v["meta_info"].get("input_token_logprobs").is_none());

    // A start past the prompt is a bad request.
    let (s, _) = post(
        &app,
        "/generate",
        json!({"text": "the cat", "sampling_params": greedy(2),
               "return_logprob": true, "logprob_start_len": 50}),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
}

fn weather_tools() -> Value {
    json!([
        {"type": "function", "function": {"name": "get_weather", "parameters": {
            "type": "object",
            "properties": {"unit": {"enum": ["c", "f"]}, "days": {"type": "integer", "minimum": 1, "maximum": 7}},
            "required": ["unit", "days"], "additionalProperties": false}}},
        {"type": "function", "function": {"name": "get_time", "parameters": {
            "type": "object", "properties": {"utc": {"type": "boolean"}},
            "required": ["utc"], "additionalProperties": false}}},
    ])
}

#[tokio::test]
async fn chat_forced_tool_choice_returns_tool_calls() {
    let app = app();
    let body = |choice: Value, stream: bool| {
        json!({"messages": [{"role": "user", "content": "weather?"}], "tools": weather_tools(),
               "tool_choice": choice, "parallel_tool_calls": false, "max_tokens": 200,
               "temperature": 0.0, "stream": stream})
    };
    // A named function: one call to it, with arguments that fit its schema.
    let named = json!({"type": "function", "function": {"name": "get_weather"}});
    let (s, v) = post(&app, "/v1/chat/completions", body(named.clone(), false)).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let c = &v["choices"][0];
    assert_eq!(c["finish_reason"], "tool_calls", "{v}");
    let calls = c["message"]["tool_calls"].as_array().unwrap();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["type"], "function");
    assert!(calls[0]["id"].as_str().unwrap().starts_with("call_"));
    assert_eq!(calls[0]["function"]["name"], "get_weather");
    let args: Value =
        serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
    assert!(["c", "f"].contains(&args["unit"].as_str().unwrap()));
    let days = args["days"].as_i64().unwrap();
    assert!((1..=7).contains(&days));
    assert!(c["message"]["content"].is_null());

    // Streaming gives the same call: a name delta, then argument text.
    let (s, text) = call(
        &app,
        "POST",
        "/v1/chat/completions",
        Some(body(named, true)),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    let mut name = None;
    let mut arguments = String::new();
    let mut finish = None;
    for e in sse_events(&text) {
        if e == "[DONE]" {
            continue;
        }
        let v: Value = serde_json::from_str(&e).unwrap();
        let ch = &v["choices"][0];
        if let Some(tc) = ch["delta"]["tool_calls"].as_array() {
            for t in tc {
                assert_eq!(t["index"], 0);
                if let Some(n) = t["function"]["name"].as_str() {
                    assert!(name.is_none());
                    assert!(t["id"].as_str().unwrap().starts_with("call_"));
                    name = Some(n.to_string());
                }
                arguments.push_str(t["function"]["arguments"].as_str().unwrap());
            }
        }
        assert!(
            ch["delta"]["content"].as_str().unwrap_or("").is_empty(),
            "{e}"
        );
        if let Some(f) = ch["finish_reason"].as_str() {
            finish = Some(f.to_string());
        }
    }
    assert_eq!(name.as_deref(), Some("get_weather"));
    assert_eq!(serde_json::from_str::<Value>(&arguments).unwrap(), args);
    assert_eq!(finish.as_deref(), Some("tool_calls"));

    // "required": any declared tool.
    let (s, v) = post(&app, "/v1/chat/completions", body(json!("required"), false)).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let n = v["choices"][0]["message"]["tool_calls"][0]["function"]["name"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(n == "get_weather" || n == "get_time");
}

#[tokio::test]
async fn chat_auto_tools_without_markup_is_plain_content() {
    let app = app_with(Some("hermes"));
    let (s, v) = post(
        &app,
        "/v1/chat/completions",
        json!({"messages": [{"role": "user", "content": "hi"},
                            {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function",
                              "function": {"name": "get_time", "arguments": "{\"utc\": true}"}}]},
                            {"role": "tool", "tool_call_id": "call_1", "content": "12:00"}],
               "tools": weather_tools(), "max_tokens": 5, "temperature": 0.0, "ignore_eos": true}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let c = &v["choices"][0];
    assert_eq!(c["finish_reason"], "length");
    assert!(c["message"].get("tool_calls").is_none());
    assert!(c["message"]["content"].is_string());
}

#[tokio::test]
async fn chat_tool_choice_errors() {
    let app = app();
    let msgs = json!([{"role": "user", "content": "hi"}]);
    for (body, needle) in [
        (
            json!({"messages": msgs, "tool_choice": "required"}),
            "requires tools",
        ),
        (
            json!({"messages": msgs, "tools": weather_tools(),
                   "tool_choice": {"type": "function", "function": {"name": "nope"}}}),
            "not in tools",
        ),
        (
            json!({"messages": msgs, "tools": weather_tools(), "tool_choice": "always"}),
            "tool_choice",
        ),
        (
            json!({"messages": msgs, "tools": [{"type": "function", "function": {}}]}),
            "name",
        ),
    ] {
        let (s, v) = post(&app, "/v1/chat/completions", body).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
        assert!(v["message"].as_str().unwrap().contains(needle), "{v}");
    }
}

#[tokio::test]
async fn embeddings_float_base64_dimensions_and_encode() {
    let app = app();
    let (s, v) = post(
        &app,
        "/v1/embeddings",
        json!({"input": ["hello world", "the cat sat"], "model": "tiny"}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["object"], "list");
    let data = v["data"].as_array().unwrap();
    assert_eq!(data.len(), 2);
    let e0: Vec<f32> = serde_json::from_value(data[0]["embedding"].clone()).unwrap();
    let e1: Vec<f32> = serde_json::from_value(data[1]["embedding"].clone()).unwrap();
    assert_eq!(e0.len(), ModelConfig::tiny(8).hidden_size);
    assert_eq!(data[1]["index"], 1);
    let norm: f32 = e0.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-4, "{norm}");
    assert_ne!(e0, e1);
    let tok = test_tokenizer();
    let n0 = tok.encode("hello world", true).unwrap().len();
    let n1 = tok.encode("the cat sat", true).unwrap().len();
    assert_eq!(v["usage"]["prompt_tokens"], n0 + n1);
    assert_eq!(v["usage"]["total_tokens"], n0 + n1);

    // The same text alone, base64.
    let (_, b) = post(
        &app,
        "/v1/embeddings",
        json!({"input": "hello world", "encoding_format": "base64"}),
    )
    .await;
    // Batched and single runs can differ in the last bits.
    let s64 = b["data"][0]["embedding"].as_str().unwrap();
    assert_eq!(s64.len(), (e0.len() * 4).div_ceil(3) * 4);
    let eb = unbase64_f32(s64);
    assert_eq!(eb.len(), e0.len());
    for (a, b) in eb.iter().zip(&e0) {
        assert!((a - b).abs() < 1e-5);
    }

    // Token ids give the same embedding as their text.
    let ids = tok.encode("hello world", true).unwrap();
    let (_, t) = post(&app, "/v1/embeddings", json!({"input": ids})).await;
    let et: Vec<f32> = serde_json::from_value(t["data"][0]["embedding"].clone()).unwrap();
    for (a, b) in et.iter().zip(&e0) {
        assert!((a - b).abs() < 1e-5);
    }

    // dimensions keeps a prefix and normalizes again.
    let (_, d) = post(
        &app,
        "/v1/embeddings",
        json!({"input": "hello world", "dimensions": 4}),
    )
    .await;
    let ed: Vec<f32> = serde_json::from_value(d["data"][0]["embedding"].clone()).unwrap();
    assert_eq!(ed.len(), 4);
    let mut want = e0[..4].to_vec();
    normalize(&mut want);
    for (a, b) in ed.iter().zip(&want) {
        assert!((a - b).abs() < 1e-5);
    }

    // Native /encode.
    let (s, n) = post(&app, "/encode", json!({"text": "hello world"})).await;
    assert_eq!(s, StatusCode::OK, "{n}");
    let en: Vec<f32> = serde_json::from_value(n["embedding"].clone()).unwrap();
    for (a, b) in en.iter().zip(&e0) {
        assert!((a - b).abs() < 1e-5);
    }
    assert_eq!(n["meta_info"]["prompt_tokens"], n0);
    let (_, nb) = post(&app, "/encode", json!({"text": ["a b", "c"]})).await;
    assert_eq!(nb.as_array().unwrap().len(), 2);

    // Errors.
    for bad in [
        json!({"input": "x", "encoding_format": "hex"}),
        json!({"input": "x", "dimensions": 0}),
        json!({"input": "x", "dimensions": 100000}),
        json!({"input": []}),
    ] {
        let (s, e) = post(&app, "/v1/embeddings", bad.clone()).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{bad} {e}");
    }
}

#[test]
fn base64_matches_known_values() {
    // 1.0f32 = 00 00 80 3f.
    assert_eq!(base64_f32(&[1.0]), "AACAPw==");
    assert_eq!(base64_f32(&[1.0, -2.0]), "AACAPwAAAMA=");
    assert_eq!(base64_f32(&[]), "");
}

fn unbase64_f32(s: &str) -> Vec<f32> {
    const T: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut bits = 0u32;
    let mut nbits = 0;
    let mut bytes = Vec::new();
    for c in s.bytes().filter(|&c| c != b'=') {
        bits = bits << 6 | T.iter().position(|&t| t == c).unwrap() as u32;
        nbits += 6;
        if nbits >= 8 {
            nbits -= 8;
            bytes.push((bits >> nbits) as u8);
        }
    }
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[tokio::test]
async fn metrics_endpoint_counts_requests() {
    // Off by default.
    assert_eq!(
        call(&app(), "GET", "/metrics", None).await.0,
        StatusCode::NOT_FOUND
    );

    let tok = Arc::new(test_tokenizer());
    let t2 = tok.clone();
    let m = Arc::new(metrics::Metrics::new("tiny"));
    let engine = EngineHandle::spawn_with_metrics(
        move || {
            let mcfg = ModelConfig::tiny(t2.vocab_size());
            let model = Llama::random(&mcfg, 11, &sglang_model::test_device()).unwrap();
            Engine::new(model, t2, EngineConfig::new(512)).unwrap()
        },
        Some(m.clone()),
    )
    .unwrap();
    let state = ServerState::new(
        engine,
        tok,
        None,
        "tiny".into(),
        "dummy".into(),
        2048,
        json!({}),
    )
    .with_metrics(Some(m));
    let app = router(Arc::new(state));

    for _ in 0..2 {
        let (s, _) = post(
            &app,
            "/generate",
            json!({"text": "hello world", "sampling_params": greedy(5)}),
        )
        .await;
        assert_eq!(s, StatusCode::OK);
    }
    post(&app, "/v1/embeddings", json!({"input": "hello"})).await;
    let (s, text) = call(&app, "GET", "/metrics", None).await;
    assert_eq!(s, StatusCode::OK);
    let get = |name: &str| -> f64 {
        let prefix = format!("sglang:{name}{{model_name=\"tiny\",engine_type=\"unified\"}} ");
        text.lines()
            .find_map(|l| l.strip_prefix(prefix.as_str()))
            .unwrap_or_else(|| panic!("no {name} in\n{text}"))
            .parse()
            .unwrap()
    };
    assert_eq!(get("num_requests_total"), 3.0);
    assert_eq!(get("generation_tokens_total"), 10.0);
    let prompt = test_tokenizer().encode("hello world", true).unwrap().len();
    let hello = test_tokenizer().encode("hello", true).unwrap().len();
    assert_eq!(get("prompt_tokens_total"), (2 * prompt + hello) as f64);
    // The second identical prompt hits the cache.
    assert!(get("cached_tokens_total") > 0.0);
    assert!(get("cache_hit_rate") > 0.0);
    assert_eq!(get("num_running_reqs"), 0.0);
    assert_eq!(get("max_total_num_tokens"), 512.0);
    assert_eq!(get("time_to_first_token_seconds_count"), 3.0);
    assert_eq!(get("inter_token_latency_seconds_count"), 8.0);
    assert_eq!(get("e2e_request_latency_seconds_count"), 3.0);
    assert!(text.contains("# TYPE sglang:e2e_request_latency_seconds histogram"));
}

/// Joins one delta field of a chat stream.
fn joined_delta(text: &str, field: &str) -> String {
    sse_events(text)
        .iter()
        .filter(|e| *e != "[DONE]")
        .map(|e| serde_json::from_str::<Value>(e).unwrap())
        .filter_map(|c| c["choices"][0]["delta"][field].as_str().map(str::to_string))
        .collect()
}

#[cfg(feature = "llguidance")]
#[tokio::test]
async fn chat_reasoning_content_split_streamed_and_toggled() {
    let app = app_full(None, Some("deepseek-r1"));
    let body = json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 40,
                      "temperature": 0.0, "regex": "[a-z]{6}</think>[a-z]{4}"});
    let (s, v) = post(&app, "/v1/chat/completions", body.clone()).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let m = &v["choices"][0]["message"];
    let thought = m["reasoning_content"].as_str().unwrap().to_string();
    let answer = m["content"].as_str().unwrap().to_string();
    assert_eq!(thought.len(), 6, "{v}");
    assert_eq!(answer.len(), 4, "{v}");

    // Streamed: the same split, as reasoning_content then content deltas,
    // whether reasoning streams or comes in one piece.
    for stream_reasoning in [true, false] {
        let mut sb = body.clone();
        sb["stream"] = json!(true);
        sb["stream_reasoning"] = json!(stream_reasoning);
        let (_, text) = call(&app, "POST", "/v1/chat/completions", Some(sb)).await;
        assert_eq!(joined_delta(&text, "reasoning_content"), thought);
        assert_eq!(joined_delta(&text, "content"), answer);
    }

    // separate_reasoning false: the raw text.
    let mut nb = body.clone();
    nb["separate_reasoning"] = json!(false);
    let (_, v) = post(&app, "/v1/chat/completions", nb).await;
    let m = &v["choices"][0]["message"];
    assert!(m.get("reasoning_content").is_none());
    assert_eq!(m["content"], json!(format!("{thought}</think>{answer}")));

    // Qwen3 thinks by default; enable_thinking false (a template kwarg)
    // makes the same output the answer.
    let app = app_full(None, Some("qwen3"));
    let (_, v) = post(&app, "/v1/chat/completions", body.clone()).await;
    assert_eq!(
        v["choices"][0]["message"]["reasoning_content"],
        json!(thought)
    );
    let mut kb = body.clone();
    kb["chat_template_kwargs"] = json!({"enable_thinking": false});
    let (_, v) = post(&app, "/v1/chat/completions", kb).await;
    let m = &v["choices"][0]["message"];
    assert!(m["reasoning_content"].is_null(), "{v}");
    assert_eq!(m["content"], json!(format!("{thought}</think>{answer}")));
}

#[tokio::test]
async fn score_label_probabilities() {
    let app = app();
    let a = "a".as_bytes()[0] as u32;
    let b = "b".as_bytes()[0] as u32;
    let (s, v) = post(
        &app,
        "/v1/score",
        json!({"query": "the cat ", "items": ["sat", "ran"], "label_token_ids": [a, b]}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["object"], "scoring");
    let scores = v["scores"].as_array().unwrap();
    assert_eq!(scores.len(), 2);
    for row in scores {
        let row = row.as_array().unwrap();
        assert_eq!(row.len(), 2);
        let sum: f64 = row.iter().map(|x| x.as_f64().unwrap()).sum();
        assert!(sum > 0.0 && sum < 1.0, "{row:?}");
    }

    // The scores are the probabilities /generate reports for the same
    // prompt's next token.
    let (_, g) = post(
        &app,
        "/generate",
        json!({"text": "the cat sat", "sampling_params": greedy(1),
               "return_logprob": true, "token_ids_logprob": [a, b]}),
    )
    .await;
    let ids = &g["meta_info"]["output_token_ids_logprobs"][0];
    assert_eq!(ids[0][1], a);
    let lp_a = ids[0][0].as_f64().unwrap();
    assert!((lp_a.exp() - scores[0][0].as_f64().unwrap()).abs() < 1e-5);
    assert_eq!(
        v["usage"]["prompt_tokens"].as_u64().unwrap(),
        2 * g["meta_info"]["prompt_tokens"].as_u64().unwrap()
    );

    // Softmax over the labels sums to one; a temperature sharpens it.
    let (_, sm) = post(
        &app,
        "/v1/score",
        json!({"query": "the cat ", "items": "sat", "label_token_ids": [a, b],
               "apply_softmax": true, "return_token_logprobs": true}),
    )
    .await;
    let row: Vec<f64> = sm["scores"][0]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect();
    assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    assert_eq!(sm["token_logprobs"][0].as_array().unwrap().len(), 2);
    let (_, cold) = post(
        &app,
        "/v1/score",
        json!({"query": "the cat ", "items": "sat", "label_token_ids": [a, b],
               "apply_softmax": true, "temperature": 0.5}),
    )
    .await;
    let c0 = cold["scores"][0][0].as_f64().unwrap();
    assert!((c0 - 0.5).abs() >= (row[0] - 0.5).abs());

    // Token ids, item_first, per-item labels.
    let (s, v) = post(
        &app,
        "/v1/score",
        json!({"query": [1, 2], "items": [[3], [4, 5]], "label_token_ids": [[a], [b, a]],
               "item_first": true}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["scores"][1].as_array().unwrap().len(), 2);
    assert_eq!(v["usage"]["prompt_tokens"], 3 + 4);

    // Empty items give an empty result.
    let (_, v) = post(
        &app,
        "/v1/score",
        json!({"query": "x", "items": [], "label_token_ids": [a]}),
    )
    .await;
    assert_eq!(v["scores"], json!([]));

    for (body, msg) in [
        (json!({"items": ["x"]}), "label_token_ids is required"),
        (
            json!({"query": "x", "label_token_ids": [a]}),
            "items must be provided",
        ),
        (
            json!({"items": ["x"], "label_token_ids": [a, a]}),
            "duplicate",
        ),
        (
            json!({"items": ["x"], "label_token_ids": [999999]}),
            "out of vocabulary",
        ),
        (
            json!({"items": ["x", "y"], "label_token_ids": [[a]]}),
            "one list per item",
        ),
        (
            json!({"items": ["x"], "label_token_ids": [a], "temperature": 2.0}),
            "requires apply_softmax",
        ),
        (
            json!({"items": ["x"], "label_token_ids": [a], "temperature": 0.0, "apply_softmax": true}),
            "greater than zero",
        ),
        (
            json!({"query": [1], "items": ["x"], "label_token_ids": [a]}),
            "both be text",
        ),
    ] {
        let (s, v) = post(&app, "/v1/score", body).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
        assert!(v["message"].as_str().unwrap().contains(msg), "{v}");
    }
}

const RERANK_TEMPLATE: &str = "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n<Instruct>: {{ instruct | default('Given a web search query, retrieve relevant passages that answer the query') }}\n<Query>: {{ messages[0]['content'] }}\n<Document>: {{ messages[1]['content'] }}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

#[tokio::test]
async fn rerank_yes_no_template() {
    let tok = sglang_tokenizer::testing::test_tokenizer_with_merges(&[
        ("y", "e"),
        ("ye", "s"),
        ("n", "o"),
    ]);
    let app = app_custom(tok, RERANK_TEMPLATE, None, None);
    let docs = json!(["cats sit on mats", "dogs run in parks", [{"type": "text", "text": "birds"}, {"type": "text", "text": "fly"}]]);
    let (s, v) = post(
        &app,
        "/v1/rerank",
        json!({"query": "where do cats sit?", "documents": docs}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let out = v.as_array().unwrap();
    assert_eq!(out.len(), 3);
    let mut seen: Vec<u64> = out.iter().map(|r| r["index"].as_u64().unwrap()).collect();
    let scores: Vec<f64> = out.iter().map(|r| r["score"].as_f64().unwrap()).collect();
    assert!(scores.windows(2).all(|w| w[0] >= w[1]), "{scores:?}");
    assert!(scores.iter().all(|s| (0.0..=1.0).contains(s)));
    for r in out {
        assert_eq!(r["document"], docs[r["index"].as_u64().unwrap() as usize]);
    }
    seen.sort();
    assert_eq!(seen, vec![0, 1, 2]);

    // The score is p(yes) / (p(yes) + p(no)) of the rendered prompt.
    let first = out[0]["index"].as_u64().unwrap() as usize;
    let doc = ["cats sit on mats", "dogs run in parks", "birds fly"][first];
    let prompt = RERANK_TEMPLATE
        .replace(
            "{{ instruct | default('Given a web search query, retrieve relevant passages that answer the query') }}",
            "Given a web search query, retrieve relevant passages that answer the query",
        )
        .replace("{{ messages[0]['content'] }}", "where do cats sit?")
        .replace("{{ messages[1]['content'] }}", doc);
    // Jinja drops one trailing newline.
    let prompt = prompt.strip_suffix('\n').unwrap();
    let (_, sc) = post(
        &app,
        "/v1/score",
        json!({"items": [prompt], "label_token_ids": [
            test_tokenizer_with_yes_no_id("yes"), test_tokenizer_with_yes_no_id("no")]}),
    )
    .await;
    let (py, pn) = (
        sc["scores"][0][0].as_f64().unwrap(),
        sc["scores"][0][1].as_f64().unwrap(),
    );
    assert!((py / (py + pn) - scores[0]).abs() < 1e-6, "{sc} {scores:?}");

    // top_n, return_documents, instruct.
    let (_, v) = post(
        &app,
        "/v1/rerank",
        json!({"query": "q", "documents": ["a", "b", "c"], "top_n": 2,
               "return_documents": false, "instruct": "Find letters"}),
    )
    .await;
    assert_eq!(v.as_array().unwrap().len(), 2);
    assert!(v[0].get("document").is_none());

    for (body, msg) in [
        (
            json!({"query": "", "documents": ["a"]}),
            "Query cannot be empty",
        ),
        (
            json!({"query": "  ", "documents": ["a"]}),
            "whitespace only",
        ),
        (
            json!({"query": "q", "documents": []}),
            "Documents cannot be empty",
        ),
        (json!({"query": "q", "documents": [" "]}), "whitespace only"),
        (
            json!({"query": "q", "documents": ["a"], "top_n": 0}),
            "larger than 0",
        ),
        (
            json!({"query": "q", "documents": [[{"type": "image_url", "image_url": {"url": "x"}}]]}),
            "only text",
        ),
    ] {
        let (s, v) = post(&app, "/v1/rerank", body).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
        assert!(v["message"].as_str().unwrap().contains(msg), "{v}");
    }

    // Without a reranker template the request is refused.
    let (s, v) = post(
        &app_with(None),
        "/v1/rerank",
        json!({"query": "q", "documents": ["a"]}),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert!(v["message"]
        .as_str()
        .unwrap()
        .contains("reranker chat template"));
}

fn test_tokenizer_with_yes_no_id(w: &str) -> u32 {
    let t = sglang_tokenizer::testing::test_tokenizer_with_merges(&[
        ("y", "e"),
        ("ye", "s"),
        ("n", "o"),
    ]);
    let ids = t.encode(w, false).unwrap();
    assert_eq!(ids.len(), 1);
    ids[0]
}

#[tokio::test]
async fn extra_key_and_cache_salt_separate_cached_prefixes() {
    let app = app();
    let prompt = "the quick brown fox jumps over the lazy dog again and again";
    let cached = |v: &Value| v["meta_info"]["cached_tokens"].as_u64().unwrap();
    let gen = |extra: Value| {
        let mut body = json!({"text": prompt, "sampling_params": greedy(1)});
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        body
    };
    let (_, v) = post(&app, "/generate", gen(json!({}))).await;
    assert_eq!(cached(&v), 0);
    let (_, v) = post(&app, "/generate", gen(json!({}))).await;
    assert!(cached(&v) > 0);
    // Another namespace starts cold, then hits its own entries.
    let (_, v) = post(&app, "/generate", gen(json!({"extra_key": "lora-a"}))).await;
    assert_eq!(cached(&v), 0);
    let (_, v) = post(&app, "/generate", gen(json!({"extra_key": "lora-a"}))).await;
    assert!(cached(&v) > 0);
    let (_, v) = post(&app, "/generate", gen(json!({"cache_salt": "lora-a"}))).await;
    assert_eq!(
        cached(&v),
        0,
        "a salt is not the same namespace as an extra_key"
    );
    // An empty key is the default namespace.
    let (_, v) = post(&app, "/generate", gen(json!({"extra_key": ""}))).await;
    assert!(cached(&v) > 0);
    // Per-prompt keys must match the batch size.
    let (s, v) = post(
        &app,
        "/generate",
        json!({"text": ["a", "b"], "extra_key": ["x"], "sampling_params": greedy(1)}),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");

    // The OpenAI endpoints take the same fields.
    let comp = |extra: Value| {
        let mut body = json!({"prompt": prompt, "max_tokens": 1, "temperature": 0});
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        body
    };
    let (_, v) = post(&app, "/v1/completions", comp(json!({"cache_salt": "s1"}))).await;
    assert_eq!(
        v["usage"]["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap_or(0),
        0
    );
    let (_, v) = post(&app, "/v1/completions", comp(json!({"cache_salt": "s1"}))).await;
    assert!(
        v["usage"]["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap()
            > 0,
        "{v}"
    );
}

#[tokio::test]
async fn custom_logit_processor_needs_the_flag() {
    let body = json!({
        "text": "hello world",
        "custom_logit_processor": "DisallowedTokensLogitsProcessor",
        "sampling_params": {"max_new_tokens": 3, "temperature": 0, "ignore_eos": true,
                            "custom_params": {"token_ids": [1, 2, 3]}},
    });
    let (s, v) = post(&app(), "/generate", body.clone()).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert!(
        v.to_string().contains("--enable-custom-logit-processor"),
        "{v}"
    );

    let state = state_custom(test_tokenizer(), PLAIN_CHAT_TEMPLATE, None, None)
        .with_custom_logit_processor(true);
    let app = router(Arc::new(state));
    let (s, v) = post(&app, "/generate", body).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let ids: Vec<u64> = serde_json::from_value(v["output_ids"].clone()).unwrap();
    assert!(ids.iter().all(|t| ![1, 2, 3].contains(t)), "{ids:?}");

    let (s, v) = post(
        &app,
        "/v1/chat/completions",
        json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2,
               "custom_logit_processor": "{\"callable\": \"00\"}"}),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert!(v.to_string().contains("pickled Python"), "{v}");
}

#[tokio::test]
async fn watermark_requests_resolve_and_mark_the_text() {
    let body = |wm: Value| {
        json!({
            "input_ids": [5, 6, 7, 8],
            "sampling_params": {"max_new_tokens": 160, "temperature": 1.0, "ignore_eos": true,
                                "sampling_seed": 3},
            "watermark": wm,
        })
    };
    // Off by default.
    let (s, v) = post(&app(), "/generate", body(json!({"enabled": true}))).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert!(v.to_string().contains("--enable-watermark"), "{v}");
    let (s, _) = post(&app(), "/generate", body(json!({"enabled": false}))).await;
    assert_eq!(s, StatusCode::OK);

    let cfg = sglang_sampling::WatermarkServerConfig::load(r#"{"key": "c0ffee"}"#).unwrap();
    let state =
        state_custom(test_tokenizer(), PLAIN_CHAT_TEMPLATE, None, None).with_watermark(Some(cfg));
    let app = router(Arc::new(state));
    let ids = |v: &Value| -> Vec<u32> { serde_json::from_value(v["output_ids"].clone()).unwrap() };
    let (s, marked) = post(&app, "/generate", body(json!({"enabled": true}))).await;
    assert_eq!(s, StatusCode::OK, "{marked}");
    let (_, plain) = post(&app, "/generate", body(Value::Null)).await;
    // Inside sampling_params works too, and gives the same text.
    let mut b = body(Value::Null);
    b["sampling_params"]["watermark"] = json!({"enabled": true});
    let (_, inner) = post(&app, "/generate", b).await;
    assert_eq!(ids(&marked), ids(&inner));

    let d = sglang_sampling::WatermarkDetector::new(0xc0ffee, None, 0.5, 4, 4096).unwrap();
    let hit = d.detect_tokens(&ids(&marked), &[5, 6, 7, 8]).combined;
    let miss = d.detect_tokens(&ids(&plain), &[5, 6, 7, 8]).combined;
    assert!(hit.z_score > 3.0 && hit.p_value < 1e-3, "{hit:?}");
    assert!(miss.z_score < 3.0, "{miss:?}");

    // A request key replaces the server key.
    let (_, own) = post(
        &app,
        "/v1/completions",
        json!({
            "prompt": [5, 6, 7, 8], "max_tokens": 160, "temperature": 1.0,
            "watermark": {"key": "0xbeef"}, "ignore_eos": true,
        }),
    )
    .await;
    let text = own["choices"][0]["text"].as_str().unwrap().to_string();
    assert!(!text.is_empty());

    // Errors.
    let bad = [
        (
            json!({"enabled": true, "context_window": 5}),
            "cannot exceed",
        ),
        (json!({"enabled": false, "key": "1"}), "enabled=false"),
        (json!({"key": "zz"}), "hex digits"),
        (json!({"oops": 1}), "unknown fields"),
        (json!({}), "must set enabled or key"),
    ];
    for (wm, msg) in bad {
        let (s, v) = post(&app, "/generate", body(wm)).await;
        assert_eq!(s, StatusCode::BAD_REQUEST);
        assert!(v.to_string().contains(msg), "{v}");
    }
    let mut both = body(json!({"enabled": true}));
    both["sampling_params"]["watermark"] = json!({"enabled": true});
    let (s, _) = post(&app, "/generate", both).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    let (s, v) = post(
        &app,
        "/v1/chat/completions",
        json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2,
               "watermark": {"enabled": "yes"}}),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert!(v.to_string().contains("boolean"), "{v}");
}

/// A server with LoRA on and two random adapters written under a temp dir.
fn lora_app(enabled: bool) -> (Router, std::path::PathBuf) {
    let dir = std::env::temp_dir().join(format!(
        "sglang-rs-server-lora-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let tok = Arc::new(test_tokenizer());
    let mcfg = ModelConfig::tiny(tok.vocab_size());
    sglang_model::write_random_adapter(&dir.join("a"), &mcfg, 4, 16.0, 1).unwrap();
    sglang_model::write_random_adapter(&dir.join("b"), &mcfg, 2, 8.0, 2).unwrap();
    let t2 = tok.clone();
    let engine = EngineHandle::spawn(move || {
        let model = Llama::random(&mcfg, 11, &sglang_model::test_device()).unwrap();
        let mut ec = EngineConfig::new(512);
        ec.lora.enabled = enabled;
        ec.lora.max_loaded_loras = Some(2);
        ec.scheduler.max_loras_per_batch = Some(8);
        Engine::new(model, t2, ec).unwrap()
    })
    .unwrap();
    let tmpl = ChatTemplate::new(PLAIN_CHAT_TEMPLATE, None, None).unwrap();
    let state = ServerState::new(
        engine,
        tok,
        Some(tmpl),
        "tiny".into(),
        "dummy".into(),
        2048,
        json!({}),
    );
    (router(Arc::new(state)), dir)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn lora_adapters_load_serve_and_unload() {
    let (app, dir) = lora_app(true);
    let path = |n: &str| dir.join(n).to_string_lossy().to_string();

    let (s, v) = post(
        &app,
        "/load_lora_adapter",
        json!({"lora_name": "a", "lora_path": path("a")}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["success"], true);
    assert_eq!(v["loaded_adapters"]["a"], path("a"));
    let (s, v) = post(
        &app,
        "/load_lora_adapter",
        json!({"lora_name": "b", "lora_path": path("b")}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["loaded_adapters"].as_object().unwrap().len(), 2);

    // Errors keep SGLang's reply shape.
    let (s, v) = post(
        &app,
        "/load_lora_adapter",
        json!({"lora_name": "a", "lora_path": path("a")}),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(v["success"], false);
    assert!(
        v["error_message"]
            .as_str()
            .unwrap()
            .contains("already loaded"),
        "{v}"
    );
    let (s, v) = post(
        &app,
        "/load_lora_adapter",
        json!({"lora_name": "c", "lora_path": path("a")}),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert!(
        v["error_message"]
            .as_str()
            .unwrap()
            .contains("is already loaded with name"),
        "{v}"
    );

    // /v1/models lists the adapters under the base model.
    let (_, text) = call(&app, "GET", "/v1/models", None).await;
    let models: Value = serde_json::from_str(&text).unwrap();
    let ids: Vec<&str> = models["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, ["tiny", "a", "b"]);
    assert_eq!(models["data"][1]["parent"], "tiny");
    assert_eq!(models["data"][1]["root"], path("a"));

    // Adapters change the output; a per-prompt list mixes them in one batch.
    let gen = |lora: Value| {
        json!({"input_ids": [[5, 6, 7, 8], [5, 6, 7, 8], [5, 6, 7, 8]],
               "sampling_params": greedy(6), "lora_path": lora})
    };
    let ids = |v: &Value, i: usize| v[i]["output_ids"].clone();
    let (s, base) = post(&app, "/generate", gen(Value::Null)).await;
    assert_eq!(s, StatusCode::OK, "{base}");
    let (s, mixed) = post(&app, "/generate", gen(json!([null, "a", "b"]))).await;
    assert_eq!(s, StatusCode::OK, "{mixed}");
    let (_, only_a) = post(&app, "/generate", gen(json!("a"))).await;
    assert_eq!(ids(&mixed, 0), ids(&base, 0));
    assert_eq!(ids(&mixed, 1), ids(&only_a, 0));
    assert_ne!(ids(&mixed, 1), ids(&base, 0));
    assert_ne!(ids(&mixed, 2), ids(&base, 0));
    assert_ne!(ids(&mixed, 1), ids(&mixed, 2));

    let (s, v) = post(&app, "/generate", gen(json!(["a"]))).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert!(v.to_string().contains("equal to the batch size"), "{v}");

    // OpenAI routes take the adapter from `model` as `base:adapter`.
    let comp = |model: &str| {
        json!({"model": model, "prompt": [5, 6, 7, 8], "max_tokens": 6,
               "temperature": 0, "ignore_eos": true})
    };
    let (s, c_base) = post(&app, "/v1/completions", comp("tiny")).await;
    assert_eq!(s, StatusCode::OK, "{c_base}");
    let (s, c_a) = post(&app, "/v1/completions", comp("tiny:a")).await;
    assert_eq!(s, StatusCode::OK, "{c_a}");
    assert_eq!(c_a["choices"][0]["text"], {
        let (_, t) = post(
            &app,
            "/generate",
            json!({"input_ids": [5, 6, 7, 8], "sampling_params": greedy(6), "lora_path": "a"}),
        )
        .await;
        t["text"].clone()
    });
    let (s, v) = post(&app, "/v1/completions", comp("tiny:nope")).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert!(v.to_string().contains("never been loaded"), "{v}");

    // Unloading frees the name.
    let (s, v) = post(&app, "/unload_lora_adapter", json!({"lora_name": "a"})).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["loaded_adapters"].as_object().unwrap().len(), 1);
    let (s, v) = post(&app, "/unload_lora_adapter", json!({"lora_name": "a"})).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert!(
        v["error_message"]
            .as_str()
            .unwrap()
            .contains("does not exist"),
        "{v}"
    );
    let (s, _) = post(&app, "/generate", gen(json!("a"))).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn lora_requests_need_lora_enabled() {
    let (app, dir) = lora_app(false);
    let (s, v) = post(
        &app,
        "/generate",
        json!({"text": "hi", "sampling_params": greedy(2), "lora_path": "a"}),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert!(v.to_string().contains("LoRA is not enabled"), "{v}");
    let (s, v) = post(
        &app,
        "/load_lora_adapter",
        json!({"lora_name": "a", "lora_path": dir.join("a").to_string_lossy()}),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(v["success"], false, "{v}");
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// Anthropic Messages and Ollama

/// `(event, data)` pairs of an SSE body with named events.
fn named_events(body: &str) -> Vec<(String, Value)> {
    body.split("\n\n")
        .filter_map(|e| {
            let kind = e.lines().find_map(|l| l.strip_prefix("event: "))?;
            let data = e.lines().find_map(|l| l.strip_prefix("data: "))?;
            Some((kind.to_string(), serde_json::from_str(data).unwrap()))
        })
        .collect()
}

#[tokio::test]
async fn anthropic_messages_match_chat_and_stream() {
    let app = app();
    let msg = json!({
        "model": "tiny", "max_tokens": 8, "temperature": 0, "system": "be brief",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hi there"}]}],
    });
    let (s, v) = post(&app, "/v1/messages", msg.clone()).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["type"], "message");
    assert_eq!(v["role"], "assistant");
    assert!(v["id"].as_str().unwrap().starts_with("msg_"));
    let (_, chat) = post(
        &app,
        "/v1/chat/completions",
        json!({"messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi there"}],
               "max_tokens": 8, "temperature": 0}),
    )
    .await;
    let text = chat["choices"][0]["message"]["content"].as_str().unwrap();
    assert_eq!(v["content"][0], json!({"type": "text", "text": text}));
    let finish = chat["choices"][0]["finish_reason"].as_str().unwrap();
    assert_eq!(
        v["stop_reason"],
        if finish == "length" {
            "max_tokens"
        } else {
            "end_turn"
        }
    );
    assert_eq!(v["usage"]["input_tokens"], chat["usage"]["prompt_tokens"]);
    assert_eq!(
        v["usage"]["output_tokens"],
        chat["usage"]["completion_tokens"]
    );

    // count_tokens renders the same prompt.
    let (s, c) = post(&app, "/v1/messages/count_tokens", msg.clone()).await;
    assert_eq!(s, StatusCode::OK, "{c}");
    assert_eq!(c["input_tokens"], v["usage"]["input_tokens"]);

    // The stream: message_start, one text block, message_delta, message_stop.
    let mut sm = msg.clone();
    sm["stream"] = json!(true);
    let (s, body) = call(&app, "POST", "/v1/messages", Some(sm)).await;
    assert_eq!(s, StatusCode::OK);
    let evs = named_events(&body);
    let kinds: Vec<&str> = evs.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(kinds[0], "message_start", "{kinds:?}");
    // The prompt is cached by now, so part of it counts as a cache read.
    let u = &evs[0].1["message"]["usage"];
    assert_eq!(
        u["input_tokens"].as_u64().unwrap() + u["cache_read_input_tokens"].as_u64().unwrap_or(0),
        v["usage"]["input_tokens"].as_u64().unwrap()
    );
    assert_eq!(evs[0].1["message"]["usage"]["output_tokens"], 0);
    assert_eq!(kinds[1], "content_block_start");
    assert_eq!(evs[1].1["content_block"]["type"], "text");
    assert_eq!(
        &kinds[kinds.len() - 3..],
        ["content_block_stop", "message_delta", "message_stop"]
    );
    let joined: String = evs
        .iter()
        .filter(|(k, _)| k == "content_block_delta")
        .map(|(_, d)| {
            assert_eq!(d["delta"]["type"], "text_delta");
            d["delta"]["text"].as_str().unwrap().to_string()
        })
        .collect();
    assert_eq!(joined, text);
    let end = &evs[evs.len() - 2].1;
    assert_eq!(end["delta"]["stop_reason"], v["stop_reason"]);
    assert_eq!(end["usage"]["output_tokens"], v["usage"]["output_tokens"]);
}

#[tokio::test]
async fn anthropic_tool_use_round_trip() {
    let app = app_with(Some("qwen25"));
    let tools = json!([{"name": "get_weather", "description": "weather",
        "input_schema": {"type": "object", "properties": {"unit": {"enum": ["c", "f"]}},
                         "required": ["unit"], "additionalProperties": false}}]);
    let req = json!({"model": "tiny", "max_tokens": 120, "temperature": 0, "tools": tools,
        "tool_choice": {"type": "tool", "name": "get_weather", "disable_parallel_tool_use": true},
        "messages": [{"role": "user", "content": "weather?"}]});
    let (s, v) = post(&app, "/v1/messages", req.clone()).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["stop_reason"], "tool_use", "{v}");
    let block = &v["content"][0];
    assert_eq!(block["type"], "tool_use");
    assert_eq!(block["name"], "get_weather");
    assert!(
        ["c", "f"].contains(&block["input"]["unit"].as_str().unwrap()),
        "{v}"
    );

    let mut sr = req.clone();
    sr["stream"] = json!(true);
    let (_, body) = call(&app, "POST", "/v1/messages", Some(sr)).await;
    let evs = named_events(&body);
    let start = evs
        .iter()
        .find(|(k, d)| k == "content_block_start" && d["content_block"]["type"] == "tool_use")
        .expect("a tool_use block");
    assert_eq!(start.1["content_block"]["name"], "get_weather");
    let json_text: String = evs
        .iter()
        .filter(|(_, d)| d["delta"]["type"] == "input_json_delta")
        .map(|(_, d)| d["delta"]["partial_json"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(
        serde_json::from_str::<Value>(&json_text).unwrap(),
        block["input"]
    );
    assert_eq!(
        evs.iter().find(|(k, _)| k == "message_delta").unwrap().1["delta"]["stop_reason"],
        "tool_use"
    );
}

#[test]
fn anthropic_history_converts_to_chat_messages() {
    let state = state_custom(test_tokenizer(), PLAIN_CHAT_TEMPLATE, None, None);
    let req = json!({"model": "m", "max_tokens": 5, "system": [{"type": "text", "text": "S"}],
        "messages": [
            {"role": "system", "content": "S2"},
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "hmm"},
                {"type": "text", "text": "calling"},
                {"type": "tool_use", "id": "t1", "name": "f", "input": {"x": 1}}]},
            {"role": "user", "content": [
                {"type": "text", "text": "before"},
                {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "R"}]},
                {"type": "text", "text": "after"}]},
            {"role": "system", "content": "late"},
        ],
        "stop_sequences": ["END"], "top_k": 3,
        "tool_choice": {"type": "any"},
        "tools": [{"name": "f", "input_schema": {"type": "object"}},
                  {"type": "web_search_20250305", "name": "web_search"}]});
    let b = crate::anthropic::to_chat(&state, &req).unwrap();
    assert_eq!(
        b["messages"],
        json!([
            {"role": "system", "content": "S\nS2"},
            {"role": "user", "content": "q"},
            {"role": "assistant", "reasoning_content": "hmm", "content": "calling",
             "tool_calls": [{"id": "t1", "type": "function",
                             "function": {"name": "f", "arguments": "{\"x\":1}"}}]},
            {"role": "user", "content": "before"},
            {"role": "tool", "tool_call_id": "t1", "content": "R"},
            {"role": "user", "content": "after\n\n<system>late</system>"},
        ])
    );
    assert_eq!(b["stop"], json!(["END"]));
    assert_eq!(b["top_k"], 3);
    assert_eq!(b["tool_choice"], "required");
    assert_eq!(b["tools"].as_array().unwrap().len(), 1);

    // Thinking toggles go where the reasoning parser reads them.
    let qwen = state_custom(test_tokenizer(), PLAIN_CHAT_TEMPLATE, None, Some("qwen3"));
    let mut t = json!({"model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": "q"}],
                       "thinking": {"type": "disabled"}});
    let b = crate::anthropic::to_chat(&qwen, &t).unwrap();
    assert_eq!(b["chat_template_kwargs"]["enable_thinking"], false);
    t["thinking"] = json!({"type": "enabled", "budget_tokens": 100});
    assert!(crate::anthropic::to_chat(&state, &t)
        .unwrap_err()
        .message
        .contains("without a reasoning parser"));
    let r1 = state_custom(
        test_tokenizer(),
        PLAIN_CHAT_TEMPLATE,
        None,
        Some("deepseek-r1"),
    );
    t["thinking"] = json!({"type": "disabled"});
    assert!(crate::anthropic::to_chat(&r1, &t)
        .unwrap_err()
        .message
        .contains("always-on"));
}

#[tokio::test]
async fn anthropic_errors_use_its_envelope() {
    let app = app();
    let cases = [
        (json!({"model": "m", "messages": []}), "max_tokens"),
        (
            json!({"model": "m", "max_tokens": 0, "messages": []}),
            "must be positive",
        ),
        (
            json!({"model": "m", "max_tokens": 4, "messages": [{"role": "user", "content": "q"}],
                   "tool_choice": {"type": "any"}}),
            "requires at least one custom tool",
        ),
        (
            json!({"model": "m", "max_tokens": 4, "messages": [{"role": "assistant",
                   "content": [{"type": "redacted_thinking", "data": "x"}]}]}),
            "redacted_thinking",
        ),
    ];
    for (body, want) in cases {
        let (s, v) = post(&app, "/v1/messages", body).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
        assert_eq!(v["type"], "error");
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert!(
            v["error"]["message"].as_str().unwrap().contains(want),
            "{v}"
        );
    }
}

fn ndjson_lines(body: &str) -> Vec<Value> {
    body.lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

#[tokio::test]
async fn ollama_chat_and_generate() {
    let app = app();
    let msgs = json!([{"role": "user", "content": "hi"}]);
    let (s, v) = post(
        &app,
        "/api/chat",
        json!({"model": "tiny", "messages": msgs, "stream": false,
               "options": {"temperature": 0, "num_predict": 6}}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let (_, chat) = post(
        &app,
        "/v1/chat/completions",
        json!({"messages": msgs, "max_tokens": 6, "temperature": 0}),
    )
    .await;
    let text = chat["choices"][0]["message"]["content"].as_str().unwrap();
    assert_eq!(v["message"], json!({"role": "assistant", "content": text}));
    assert_eq!(v["done"], true);
    assert_eq!(v["eval_count"], chat["usage"]["completion_tokens"]);
    assert_eq!(v["prompt_eval_count"], chat["usage"]["prompt_tokens"]);
    assert!(v["created_at"].as_str().unwrap().ends_with('Z'));

    // Streaming (the default): content lines, then a done line with counts.
    let (s, body) = call(
        &app,
        "POST",
        "/api/chat",
        Some(json!({"model": "tiny", "messages": msgs, "options": {"temperature": 0, "num_predict": 6}})),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    let lines = ndjson_lines(&body);
    let last = lines.last().unwrap();
    assert_eq!(last["done"], true);
    assert_eq!(last["eval_count"], chat["usage"]["completion_tokens"]);
    let joined: String = lines[..lines.len() - 1]
        .iter()
        .map(|l| {
            assert_eq!(l["done"], false);
            l["message"]["content"].as_str().unwrap().to_string()
        })
        .collect();
    assert_eq!(joined, text);

    // /api/generate is a raw prompt, like /generate.
    let (_, native) = post(
        &app,
        "/generate",
        json!({"text": "sys\n\nhello", "sampling_params": {"temperature": 0, "max_new_tokens": 5}}),
    )
    .await;
    let g = json!({"model": "tiny", "prompt": "hello", "system": "sys",
                   "options": {"temperature": 0, "num_predict": 5}});
    let mut nb = g.clone();
    nb["stream"] = json!(false);
    let (s, v) = post(&app, "/api/generate", nb).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["response"], native["text"]);
    let want = if native["meta_info"]["finish_reason"]["type"] == "length" {
        "length"
    } else {
        "stop"
    };
    assert_eq!(v["done_reason"], want);
    let (_, body) = call(&app, "POST", "/api/generate", Some(g)).await;
    let lines = ndjson_lines(&body);
    assert_eq!(lines.last().unwrap()["done"], true);
    assert_eq!(lines.last().unwrap()["done_reason"], want);
    let joined: String = lines
        .iter()
        .map(|l| l["response"].as_str().unwrap())
        .collect();
    assert_eq!(json!(joined), native["text"]);

    // An empty prompt (the CLI's load request) answers at once.
    let (_, v) = post(
        &app,
        "/api/generate",
        json!({"model": "tiny", "prompt": "", "stream": false}),
    )
    .await;
    assert_eq!(v["done"], true);
    assert_eq!(v["response"], "");

    // `format` with a schema constrains the reply.
    let schema = json!({"type": "object", "properties": {"a": {"enum": ["x", "y"]}},
                        "required": ["a"], "additionalProperties": false,
                        "x-guidance": {"whitespace_flexible": false}});
    let (_, v) = post(
        &app,
        "/api/chat",
        json!({"model": "tiny", "messages": msgs, "stream": false, "format": schema,
               "options": {"temperature": 0, "num_predict": 60}}),
    )
    .await;
    let out: Value = serde_json::from_str(v["message"]["content"].as_str().unwrap()).unwrap();
    assert!(out["a"] == "x" || out["a"] == "y", "{v}");
}

#[tokio::test]
async fn ollama_tags_show_and_root() {
    let app = app();
    let (s, text) = call(&app, "GET", "/api/tags", None).await;
    assert_eq!(s, StatusCode::OK);
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["models"][0]["name"], "tiny");
    let (_, v) = post(&app, "/api/show", json!({"model": "org/Qwen2-Instruct"})).await;
    assert_eq!(v["details"]["family"], "Qwen2");
    assert_eq!(v["model_info"]["Qwen2.context_length"], 2048);
    assert_eq!(v["parameters"], "num_ctx 2048");
    let (_, text) = call(&app, "GET", "/", None).await;
    assert_eq!(text, "\"SGLang is running\"");
}

// ---------------------------------------------------------------------------
// Responses API

fn responses_app(tool_call_parser: Option<&str>, store: bool) -> Router {
    router(Arc::new(
        state_custom(
            test_tokenizer(),
            PLAIN_CHAT_TEMPLATE,
            tool_call_parser,
            None,
        )
        .with_response_store(store),
    ))
}

#[tokio::test]
async fn responses_match_chat_and_stream() {
    let app = responses_app(None, true);
    let req = json!({"model": "tiny", "input": "hi there", "instructions": "be brief",
                     "max_output_tokens": 8, "temperature": 0});
    let (s, v) = post(&app, "/v1/responses", req.clone()).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["object"], "response");
    assert!(v["id"].as_str().unwrap().starts_with("resp_"));
    let (_, chat) = post(
        &app,
        "/v1/chat/completions",
        json!({"messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi there"}],
               "max_tokens": 8, "temperature": 0}),
    )
    .await;
    let text = chat["choices"][0]["message"]["content"].as_str().unwrap();
    let msg = &v["output"][0];
    assert_eq!(msg["type"], "message");
    assert_eq!(msg["content"][0]["type"], "output_text");
    assert_eq!(msg["content"][0]["text"], text);
    let finish = chat["choices"][0]["finish_reason"].as_str().unwrap();
    assert_eq!(
        v["status"],
        if finish == "length" {
            "incomplete"
        } else {
            "completed"
        }
    );
    if finish == "length" {
        assert_eq!(v["incomplete_details"]["reason"], "max_output_tokens");
    }
    assert_eq!(v["usage"]["input_tokens"], chat["usage"]["prompt_tokens"]);
    assert_eq!(
        v["usage"]["output_tokens"],
        chat["usage"]["completion_tokens"]
    );
    assert_eq!(v["instructions"], "be brief");
    assert_eq!(v["max_output_tokens"], 8);

    // Stored: GET returns it.
    let id = v["id"].as_str().unwrap();
    let (s, got) = call(&app, "GET", &format!("/v1/responses/{id}"), None).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(serde_json::from_str::<Value>(&got).unwrap(), v);

    // Stream: created, in_progress, item added, part added, deltas, dones, completed.
    let mut sr = req.clone();
    sr["stream"] = json!(true);
    let (s, body) = call(&app, "POST", "/v1/responses", Some(sr)).await;
    assert_eq!(s, StatusCode::OK);
    let evs = named_events(&body);
    let kinds: Vec<&str> = evs.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(
        &kinds[..4],
        [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.content_part.added"
        ],
        "{kinds:?}"
    );
    let n = kinds.len();
    assert_eq!(
        &kinds[n - 4..],
        [
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            if finish == "length" {
                "response.incomplete"
            } else {
                "response.completed"
            }
        ]
    );
    for (i, (k, d)) in evs.iter().enumerate() {
        assert_eq!(d["type"], k.as_str());
        assert_eq!(d["sequence_number"], i);
    }
    let joined: String = evs
        .iter()
        .filter(|(k, _)| k == "response.output_text.delta")
        .map(|(_, d)| d["delta"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(joined, text);
    let last = &evs[n - 1].1["response"];
    assert_eq!(last["output"][0]["content"][0]["text"], text);
    assert_eq!(
        last["usage"]["output_tokens"],
        chat["usage"]["completion_tokens"]
    );
    // The streamed response is stored too.
    let sid = last["id"].as_str().unwrap();
    let (s, _) = call(&app, "GET", &format!("/v1/responses/{sid}"), None).await;
    assert_eq!(s, StatusCode::OK);
}

#[tokio::test]
async fn responses_previous_response_continues_history() {
    let app = responses_app(None, true);
    let (_, first) = post(
        &app,
        "/v1/responses",
        json!({"input": "one", "max_output_tokens": 4, "temperature": 0}),
    )
    .await;
    let reply = first["output"][0]["content"][0]["text"]
        .as_str()
        .unwrap()
        .to_string();
    let id = first["id"].as_str().unwrap();
    let (s, second) = post(
        &app,
        "/v1/responses",
        json!({"input": "two", "previous_response_id": id, "max_output_tokens": 4, "temperature": 0}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{second}");
    assert_eq!(second["previous_response_id"], id);
    // The same conversation spelled out as chat messages.
    let (_, chat) = post(
        &app,
        "/v1/chat/completions",
        json!({"messages": [{"role": "user", "content": "one"}, {"role": "assistant", "content": reply},
                             {"role": "user", "content": "two"}],
               "max_tokens": 4, "temperature": 0}),
    )
    .await;
    assert_eq!(
        second["usage"]["input_tokens"],
        chat["usage"]["prompt_tokens"]
    );
    assert_eq!(
        second["output"][0]["content"][0]["text"],
        chat["choices"][0]["message"]["content"]
    );
    // store=false is not kept.
    let (_, unstored) = post(
        &app,
        "/v1/responses",
        json!({"input": "x", "store": false, "max_output_tokens": 2}),
    )
    .await;
    let uid = unstored["id"].as_str().unwrap();
    assert_eq!(
        call(&app, "GET", &format!("/v1/responses/{uid}"), None)
            .await
            .0,
        StatusCode::NOT_FOUND
    );
}

#[tokio::test]
async fn responses_function_calls() {
    let app = responses_app(Some("qwen25"), true);
    let tools = json!([{"type": "function", "name": "get_weather", "description": "weather",
        "parameters": {"type": "object", "properties": {"unit": {"enum": ["c", "f"]}},
                       "required": ["unit"], "additionalProperties": false}}]);
    let req = json!({"input": "weather?", "tools": tools, "max_output_tokens": 120, "temperature": 0,
        "tool_choice": {"type": "function", "name": "get_weather"}, "parallel_tool_calls": false});
    let (s, v) = post(&app, "/v1/responses", req.clone()).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let call_item = v["output"]
        .as_array()
        .unwrap()
        .iter()
        .find(|o| o["type"] == "function_call")
        .expect("a call");
    assert_eq!(call_item["name"], "get_weather");
    assert!(call_item["call_id"].as_str().unwrap().starts_with("call_"));
    let args: Value = serde_json::from_str(call_item["arguments"].as_str().unwrap()).unwrap();
    assert!(["c", "f"].contains(&args["unit"].as_str().unwrap()), "{v}");
    assert_eq!(v["parallel_tool_calls"], false);

    // Stream: argument deltas join to the same arguments.
    let mut sr = req.clone();
    sr["stream"] = json!(true);
    let (_, body) = call(&app, "POST", "/v1/responses", Some(sr)).await;
    let evs = named_events(&body);
    let added = evs
        .iter()
        .find(|(k, d)| k == "response.output_item.added" && d["item"]["type"] == "function_call")
        .expect("call added");
    assert_eq!(added.1["item"]["name"], "get_weather");
    let joined: String = evs
        .iter()
        .filter(|(k, _)| k == "response.function_call_arguments.delta")
        .map(|(_, d)| d["delta"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(serde_json::from_str::<Value>(&joined).unwrap(), args);
    let done = evs
        .iter()
        .find(|(k, _)| k == "response.function_call_arguments.done")
        .unwrap();
    assert_eq!(done.1["arguments"], joined);

    // The call and its output go back in as input items.
    let (s, next) = post(
        &app,
        "/v1/responses",
        json!({"input": [
            {"role": "user", "content": "weather?"},
            {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{\"unit\":\"c\"}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "21C"}],
            "tools": tools, "tool_choice": "none", "max_output_tokens": 4, "temperature": 0}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{next}");
    assert_eq!(next["output"][0]["type"], "message");

    // Only function tools are served.
    let (s, e) = post(
        &app,
        "/v1/responses",
        json!({"input": "x", "tools": [{"type": "web_search"}]}),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert!(
        e["error"]["message"]
            .as_str()
            .unwrap()
            .contains("web_search"),
        "{e}"
    );
}

#[tokio::test]
async fn responses_json_schema_format() {
    let app = responses_app(None, false);
    let (s, v) = post(
        &app,
        "/v1/responses",
        json!({"input": "x", "max_output_tokens": 60, "temperature": 0,
               "text": {"format": {"type": "json_schema", "name": "r", "schema":
                   {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"],
                    "additionalProperties": false, "x-guidance": {"whitespace_flexible": false}}}}}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let text = v["output"][0]["content"][0]["text"].as_str().unwrap();
    let parsed: Value = serde_json::from_str(text).unwrap();
    assert!(parsed["ok"].is_boolean(), "{text}");
    assert_eq!(v["text"]["format"]["type"], "json_schema");
}

#[tokio::test]
async fn responses_store_errors() {
    let off = responses_app(None, false);
    for (body, param) in [
        (
            json!({"input": "x", "previous_response_id": "resp_1"}),
            "previous_response_id",
        ),
        (json!({"input": "x", "background": true}), "background"),
    ] {
        let (s, e) = post(&off, "/v1/responses", body).await;
        assert_eq!(s, StatusCode::BAD_REQUEST);
        assert!(
            e["error"]["message"]
                .as_str()
                .unwrap()
                .starts_with("Response store is disabled"),
            "{e}"
        );
        assert_eq!(e["error"]["param"], param);
    }
    assert_eq!(
        call(&off, "GET", "/v1/responses/resp_1", None).await.0,
        StatusCode::BAD_REQUEST
    );

    let on = responses_app(None, true);
    let (s, e) = post(
        &on,
        "/v1/responses",
        json!({"input": "x", "background": true, "store": false}),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(
        e["error"]["message"],
        "background=true requires store=true."
    );
    let (s, e) = post(
        &on,
        "/v1/responses",
        json!({"input": "x", "previous_response_id": "resp_nope"}),
    )
    .await;
    assert_eq!(s, StatusCode::NOT_FOUND);
    assert_eq!(
        e["error"]["message"],
        "Response with id 'resp_nope' not found."
    );
    let (s, body) = call(&on, "GET", "/v1/responses/abc", None).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert!(
        body.contains("Expected an ID that begins with 'resp'"),
        "{body}"
    );
    let (s, e) = post(
        &on,
        "/v1/responses",
        json!({"input": "x", "model": "other"}),
    )
    .await;
    assert_eq!(s, StatusCode::NOT_FOUND);
    assert_eq!(e["error"]["message"], "The model 'other' does not exist");
    let (s, e) = post(
        &on,
        "/v1/responses",
        json!({"input": [{"type": "web_search_call"}]}),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{e}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn responses_background_and_cancel() {
    let app = responses_app(None, true);
    let (s, v) = post(
        &app,
        "/v1/responses",
        json!({"input": "hi", "background": true, "max_output_tokens": 6, "temperature": 0}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["status"], "queued");
    assert_eq!(v["background"], true);
    let id = v["id"].as_str().unwrap().to_string();
    let mut done = Value::Null;
    for _ in 0..200 {
        let (_, got) = call(&app, "GET", &format!("/v1/responses/{id}"), None).await;
        let got: Value = serde_json::from_str(&got).unwrap();
        if got["status"] != "queued" && got["status"] != "in_progress" {
            done = got;
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    assert!(
        ["completed", "incomplete"].contains(&done["status"].as_str().unwrap()),
        "{done}"
    );
    assert_eq!(done["usage"]["output_tokens"], 6);
    // Cancelling a finished response returns it unchanged.
    let (s, c) = post(&app, &format!("/v1/responses/{id}/cancel"), json!({})).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(c, done);

    // A long run cancelled while it is going.
    let (_, v) = post(
        &app,
        "/v1/responses",
        json!({"input": "hi", "background": true, "max_output_tokens": 400, "temperature": 0,
               "ignore_eos": true}),
    )
    .await;
    let id = v["id"].as_str().unwrap().to_string();
    let (s, c) = post(&app, &format!("/v1/responses/{id}/cancel"), json!({})).await;
    assert_eq!(s, StatusCode::OK);
    if c["status"] != "completed" && c["status"] != "incomplete" {
        assert_eq!(c["status"], "cancelled", "{c}");
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        let (_, got) = call(&app, "GET", &format!("/v1/responses/{id}"), None).await;
        assert_eq!(
            serde_json::from_str::<Value>(&got).unwrap()["status"],
            "cancelled"
        );
    }
    assert_eq!(
        post(&app, "/v1/responses/resp_missing/cancel", json!({}))
            .await
            .0,
        StatusCode::NOT_FOUND
    );
}

#[tokio::test]
async fn cohere_embed_matches_openai_embeddings() {
    let app = app();
    let (s, v) = post(
        &app,
        "/v2/embed",
        json!({"texts": ["hello world", "abc"], "embedding_types": ["float", "base64", "ubinary", "binary"],
               "output_dimension": 16}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["response_type"], "embeddings_by_type");
    assert!(v["id"].as_str().unwrap().starts_with("embd-"));
    assert_eq!(v["texts"], json!(["hello world", "abc"]));
    assert_eq!(v["meta"]["api_version"]["version"], "2");
    let (_, o) = post(
        &app,
        "/v1/embeddings",
        json!({"input": ["hello world", "abc"], "dimensions": 16}),
    )
    .await;
    let (_, ob) = post(
        &app,
        "/v1/embeddings",
        json!({"input": ["hello world", "abc"], "dimensions": 16, "encoding_format": "base64"}),
    )
    .await;
    // Same values as /v1/embeddings, up to batch-order rounding.
    for i in 0..2 {
        let row: Vec<f64> = serde_json::from_value(v["embeddings"]["float"][i].clone()).unwrap();
        let theirs: Vec<f64> = serde_json::from_value(o["data"][i]["embedding"].clone()).unwrap();
        assert_eq!(row.len(), 16);
        assert!(row.iter().zip(&theirs).all(|(a, b)| (a - b).abs() < 1e-5));
        assert_eq!(
            v["embeddings"]["base64"][i].as_str().unwrap().len(),
            ob["data"][i]["embedding"].as_str().unwrap().len()
        );
        let bytes: Vec<u64> = row
            .chunks(8)
            .map(|c| c.iter().fold(0, |b, &x| (b << 1) | u64::from(x >= 0.0)))
            .collect();
        assert_eq!(v["embeddings"]["ubinary"][i], json!(bytes));
        let signed: Vec<i64> = bytes.iter().map(|&b| b as i64 - 128).collect();
        assert_eq!(v["embeddings"]["binary"][i], json!(signed));
    }
    assert_eq!(
        v["meta"]["billed_units"]["input_tokens"],
        o["usage"]["prompt_tokens"]
    );
    assert_eq!(v["meta"]["billed_units"]["image_tokens"], 0);

    // Only float by default; unrequested types are left out.
    let (_, d) = post(&app, "/v2/embed", json!({"texts": ["abc"]})).await;
    assert_eq!(d["embeddings"].as_object().unwrap().len(), 1);

    // Truncation to max_tokens keeps the start (END) or the end (START).
    let long = "one two three four five six seven eight";
    let (_, ids) = post(&app, "/v1/embeddings", json!({"input": [long]})).await;
    let n = ids["usage"]["prompt_tokens"].as_u64().unwrap();
    assert!(n > 4);
    for mode in ["END", "START"] {
        let (s, t) = post(
            &app,
            "/v2/embed",
            json!({"texts": [long], "truncate": mode, "max_tokens": 4}),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{t}");
        assert_eq!(t["meta"]["billed_units"]["input_tokens"], 4);
    }
    let (s, e) = post(
        &app,
        "/v2/embed",
        json!({"texts": [long], "truncate": "NONE", "max_tokens": 4}),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert!(
        e["error"]["message"]
            .as_str()
            .unwrap()
            .contains("truncate=NONE"),
        "{e}"
    );
    assert_eq!(e["error"]["type"], "BadRequestError");

    // Text `inputs` go through the chat template.
    let (s, t) = post(
        &app,
        "/v2/embed",
        json!({"inputs": [{"content": [{"type": "text", "text": "abc"}]}]}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{t}");
    assert!(t["texts"].is_null());

    for (body, status) in [
        (json!({"texts": []}), StatusCode::BAD_REQUEST),
        (
            json!({"texts": ["a"], "images": ["x"]}),
            StatusCode::BAD_REQUEST,
        ),
        (json!({"images": ["data:x"]}), StatusCode::BAD_REQUEST),
        (
            json!({"texts": ["a"], "embedding_types": ["binary"], "output_dimension": 12}),
            StatusCode::BAD_REQUEST,
        ),
        (
            json!({"texts": ["a"], "model": "nope"}),
            StatusCode::NOT_FOUND,
        ),
    ] {
        let (s, e) = post(&app, "/v2/embed", body.clone()).await;
        assert_eq!(s, status, "{body} {e}");
        assert_eq!(e["error"]["code"], status.as_u16());
    }
}

fn session_app(streaming: bool) -> Router {
    router(Arc::new(
        state_custom(test_tokenizer(), PLAIN_CHAT_TEMPLATE, None, None)
            .with_streaming_session(streaming),
    ))
}

async fn turn(app: &Router, ids: &[u32], sp: Value) -> (StatusCode, Value) {
    post(
        app,
        "/generate",
        json!({"input_ids": ids, "sampling_params": greedy(4), "session_params": sp}),
    )
    .await
}

async fn plain(app: &Router, ids: &[u32]) -> Vec<u32> {
    let (s, v) = post(
        app,
        "/generate",
        json!({"input_ids": ids, "sampling_params": greedy(4)}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    serde_json::from_value(v["output_ids"].clone()).unwrap()
}

fn out_ids(v: &Value) -> Vec<u32> {
    serde_json::from_value(v["output_ids"].clone()).unwrap()
}

#[tokio::test]
async fn session_turns_continue_from_history() {
    let app = session_app(false);
    let (s, sid) = post(&app, "/open_session", json!({"capacity_of_str_len": 1000})).await;
    assert_eq!(s, StatusCode::OK);
    let sid = sid.as_str().unwrap().to_string();
    assert_eq!(sid.len(), 32);

    let (s, t1) = turn(&app, &[5, 6, 7], json!({"id": sid})).await;
    assert_eq!(s, StatusCode::OK, "{t1}");
    let r1 = t1["meta_info"]["id"].as_str().unwrap().to_string();
    let o1 = out_ids(&t1);
    assert_eq!(o1, plain(&app, &[5, 6, 7]).await);

    // Appending to turn r1 runs its prompt, its output and the new tokens.
    let (_, t2) = turn(&app, &[8, 9], json!({"id": sid, "rid": r1})).await;
    let mut full = vec![5, 6, 7];
    full.extend(&o1);
    full.extend([8, 9]);
    assert_eq!(out_ids(&t2), plain(&app, &full).await);
    assert_eq!(t2["meta_info"]["prompt_tokens"], full.len());

    // A second branch from the same turn.
    let (_, t2b) = turn(&app, &[10], json!({"id": sid, "rid": r1})).await;
    let mut full_b = vec![5, 6, 7];
    full_b.extend(&o1);
    full_b.push(10);
    assert_eq!(out_ids(&t2b), plain(&app, &full_b).await);

    // drop_previous_output keeps only the earlier prompt; an offset cuts.
    let (_, d) = turn(
        &app,
        &[8, 9],
        json!({"id": sid, "rid": r1, "drop_previous_output": true}),
    )
    .await;
    assert_eq!(out_ids(&d), plain(&app, &[5, 6, 7, 8, 9]).await);
    let (_, o) = turn(&app, &[8, 9], json!({"id": sid, "rid": r1, "offset": 2})).await;
    assert_eq!(out_ids(&o), plain(&app, &[5, 6, 8, 9]).await);

    // A caller-chosen rid names the turn.
    let (_, named) = post(
        &app,
        "/generate",
        json!({"input_ids": [3], "rid": "mine", "sampling_params": greedy(2),
               "session_params": {"id": sid, "rid": r1}}),
    )
    .await;
    assert_eq!(named["meta_info"]["id"], "mine");
    let (s, _) = turn(&app, &[4], json!({"id": sid, "rid": "mine"})).await;
    assert_eq!(s, StatusCode::OK);

    // Errors, with SGLang's messages.
    let msg = |v: &Value| {
        v["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .to_string()
    };
    let (s, e) = turn(&app, &[1], json!({"id": sid, "rid": "nope"})).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(msg(&e), "Invalid request session id");
    let (_, e) = turn(&app, &[1], json!({"id": sid, "replace": true})).await;
    assert!(msg(&e).starts_with("Session replace is not supported."));
    let (_, e) = turn(&app, &[1], json!({"id": sid, "share_history": true})).await;
    assert_eq!(msg(&e), "Only a streaming session shares its history.");
    let (_, e) = turn(&app, &[], json!({"id": sid})).await;
    assert_eq!(
        msg(&e),
        "A session request must contain input tokens after restoring history."
    );
    let (_, e) = post(
        &app,
        "/generate",
        json!({"input_ids": [1], "session_id": "x", "session_params": {"id": sid}}),
    )
    .await;
    assert_eq!(msg(&e), "session_id and session_params cannot both be set.");
    let (s, e) = post(
        &app,
        "/open_session",
        json!({"capacity_of_str_len": 10, "session_id": sid}),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(
        msg(&e),
        "Failed to open the session. Check if a session with the same id is still open."
    );
    let (_, e) = post(
        &app,
        "/open_session",
        json!({"capacity_of_str_len": 10, "streaming": true}),
    )
    .await;
    assert_eq!(
        msg(&e),
        "Streaming sessions are disabled. Please relaunch with --enable-streaming-session."
    );

    // Close: an empty 200, then the id is gone.
    let (s, body) = call(
        &app,
        "POST",
        "/close_session",
        Some(json!({"session_id": sid})),
    )
    .await;
    assert_eq!((s, body.as_str()), (StatusCode::OK, ""));
    let (_, e) = turn(&app, &[1], json!({"id": sid})).await;
    assert_eq!(
        msg(&e),
        format!("Invalid request: session id {sid} does not exist")
    );
    // A named id can be opened again after close.
    let (s, v) = post(
        &app,
        "/open_session",
        json!({"capacity_of_str_len": 10, "session_id": sid}),
    )
    .await;
    assert_eq!((s, v), (StatusCode::OK, json!(sid)));
}

#[tokio::test]
async fn streaming_session_appends_and_forks() {
    let app = session_app(true);
    let (_, sid) = post(
        &app,
        "/open_session",
        json!({"capacity_of_str_len": 1000, "session_id": "s1", "streaming": true}),
    )
    .await;
    assert_eq!(sid, "s1");
    let sp = json!({"id": "s1"});
    let (_, t1) = turn(&app, &[5, 6, 7], sp.clone()).await;
    let r1 = t1["meta_info"]["id"].as_str().unwrap().to_string();
    let o1 = out_ids(&t1);
    // The next turn continues from the latest one without a rid; it also
    // runs as a streamed response.
    let (s, body) = call(
        &app,
        "POST",
        "/generate",
        Some(
            json!({"input_ids": [8], "sampling_params": greedy(4), "stream": true,
                    "session_params": sp}),
        ),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    let events = sse_events(&body);
    let last: Value = serde_json::from_str(&events[events.len() - 2]).unwrap();
    let o2 = out_ids(&last);
    let mut h = vec![5, 6, 7];
    h.extend(&o1);
    h.push(8);
    assert_eq!(o2, plain(&app, &h).await);

    // A fork continues from turn r1's output minus one token and leaves
    // the session where it was.
    let (_, f) = turn(&app, &[9], json!({"id": "s1", "rid": r1, "offset": -1})).await;
    let mut fork = vec![5, 6, 7];
    fork.extend(&o1[..o1.len() - 1]);
    fork.push(9);
    assert_eq!(out_ids(&f), plain(&app, &fork).await);
    let (_, t3) = turn(&app, &[2], sp.clone()).await;
    let mut h3 = h.clone();
    h3.extend(&o2);
    h3.push(2);
    assert_eq!(out_ids(&t3), plain(&app, &h3).await);

    let msg = |v: &Value| {
        v["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .to_string()
    };
    let (_, e) = turn(&app, &[9], json!({"id": "s1", "rid": r1, "offset": -9})).await;
    assert_eq!(
        msg(&e),
        "A fork's offset drops tokens of its turn's output: offset -9 is not in [-4, -1]."
    );
    let (_, e) = turn(&app, &[9], json!({"id": "s1", "offset": 2})).await;
    assert!(msg(&e).starts_with("Streaming sessions do not support a positive offset"));
    let (_, e) = turn(
        &app,
        &[9],
        json!({"id": "s1", "drop_previous_output": true}),
    )
    .await;
    assert_eq!(
        msg(&e),
        "Streaming sessions do not support drop_previous_output."
    );
}

#[tokio::test]
async fn classify_returns_labels_and_probabilities() {
    let tok = Arc::new(test_tokenizer());
    let mut mcfg = ModelConfig::tiny(tok.vocab_size());
    mcfg.architectures = vec!["Qwen2ForSequenceClassification".into()];
    mcfg.id2label = Some(
        [("0", "neg"), ("1", "neu"), ("2", "pos")]
            .into_iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect(),
    );
    let labels = mcfg.label_names();
    let reference = Llama::random(&mcfg, 11, &sglang_model::test_device()).unwrap();
    let t2 = tok.clone();
    let m2 = mcfg.clone();
    let engine = EngineHandle::spawn(move || {
        let model = Llama::random(&m2, 11, &sglang_model::test_device()).unwrap();
        Engine::new(model, t2, EngineConfig::new(512)).unwrap()
    })
    .unwrap();
    let state = ServerState::new(
        engine,
        tok.clone(),
        None,
        "cls".into(),
        "dummy".into(),
        2048,
        json!({}),
    )
    .with_classifier(Classifier {
        labels: labels.clone(),
        multi_label: false,
    });
    let app = router(Arc::new(state));

    let texts = ["the cat sat", "hello world"];
    let (st, v) = post(&app, "/v1/classify", json!({"input": texts})).await;
    assert_eq!(st, StatusCode::OK, "{v}");
    assert_eq!(v["object"], "list");
    assert!(v["id"].as_str().unwrap().starts_with("classify-"));
    assert_eq!(v["usage"]["completion_tokens"], 0);
    for (i, t) in texts.iter().enumerate() {
        let ids = tok.encode(t, true).unwrap();
        let mut kv = reference.new_kv_pool(64);
        let slots: Vec<usize> = (0..ids.len()).collect();
        let scores = reference
            .forward(
                &[sglang_model::RowInput {
                    tokens: &ids,
                    start: 0,
                    kv_indices: &slots,
                    logits: sglang_model::Logits::HiddenLast,
                    tree: None,
                }],
                &mut kv,
            )
            .unwrap()
            .remove(0);
        let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let z: f32 = scores.iter().map(|x| (x - m).exp()).sum();
        let d = &v["data"][i];
        assert_eq!(d["index"], i);
        assert_eq!(d["num_classes"], 3);
        let probs: Vec<f64> = d["probs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect();
        for (p, s) in probs.iter().zip(&scores) {
            assert!((p - ((s - m).exp() / z) as f64).abs() < 1e-5);
        }
        let arg = (0..3)
            .max_by(|a, b| scores[*a].total_cmp(&scores[*b]))
            .unwrap();
        assert_eq!(d["label"], labels[arg]);
    }
    // Embeddings are the raw head scores, not normalized.
    let (st, v) = post(&app, "/v1/embeddings", json!({"input": "the cat sat"})).await;
    assert_eq!(st, StatusCode::OK);
    let e = v["data"][0]["embedding"].as_array().unwrap();
    assert_eq!(e.len(), 3);
    let (st, v) = post(&app, "/v1/classify", json!({"input": "  "})).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{v}");
    // A classification model cannot generate.
    let (st, _) = post(
        &app,
        "/generate",
        json!({"text": "hi", "sampling_params": greedy(2)}),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    // A cross-encoder rerank: each pair scored by the head's first output.
    let docs = ["the cat sat", "on the mat", "hello"];
    let (st, v) = post(
        &app,
        "/v1/rerank",
        json!({"query": "where is the cat", "documents": docs, "top_n": 2, "return_documents": true}),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{v}");
    let r = v.as_array().unwrap();
    assert_eq!(r.len(), 2);
    let mut want: Vec<(f32, usize)> = docs
        .iter()
        .enumerate()
        .map(|(i, d)| {
            let ids = tok.encode_pair("where is the cat", d, true).unwrap();
            let mut kv = reference.new_kv_pool(64);
            let slots: Vec<usize> = (0..ids.len()).collect();
            let s = reference
                .forward(
                    &[sglang_model::RowInput {
                        tokens: &ids,
                        start: 0,
                        kv_indices: &slots,
                        logits: sglang_model::Logits::HiddenLast,
                        tree: None,
                    }],
                    &mut kv,
                )
                .unwrap();
            (s[0][0], i)
        })
        .collect();
    want.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (got, (score, i)) in r.iter().zip(&want) {
        assert_eq!(got["index"], *i);
        assert!((got["score"].as_f64().unwrap() - *score as f64).abs() < 1e-4);
        assert_eq!(got["document"], docs[*i]);
    }
    // A generation model has no /v1/classify.
    let (st, _) = post(&app_with(None), "/v1/classify", json!({"input": "hi"})).await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
}

/// Two data-parallel replicas with different weights, so a reply shows
/// which replica ran it.
fn dp_app(method: LoadBalanceMethod) -> Router {
    let tok = Arc::new(test_tokenizer());
    let t2 = tok.clone();
    let engine = EngineHandle::spawn_replicas(
        2,
        method,
        move |rank| {
            let mcfg = ModelConfig::tiny(t2.vocab_size());
            let model =
                Llama::random(&mcfg, 11 + 100 * rank as u64, &sglang_model::test_device()).unwrap();
            Engine::new(model, t2.clone(), EngineConfig::new(512)).unwrap()
        },
        None,
    )
    .unwrap();
    assert_eq!(engine.dp_size(), 2);
    let tmpl = ChatTemplate::new(PLAIN_CHAT_TEMPLATE, None, None).unwrap();
    router(Arc::new(ServerState::new(
        engine,
        tok,
        Some(tmpl),
        "tiny".into(),
        "dummy".into(),
        2048,
        json!({"load_format": "dummy", "dp_size": 2}),
    )))
}

async fn dp_generate(app: &Router, rank: Option<i64>) -> (StatusCode, Value) {
    let mut body = json!({"input_ids": [5, 6, 7, 8], "sampling_params": greedy(6)});
    if let Some(r) = rank {
        body["routed_dp_rank"] = json!(r);
    }
    post(app, "/generate", body).await
}

#[tokio::test]
async fn data_parallel_round_robin_alternates_replicas() {
    let app = dp_app(LoadBalanceMethod::RoundRobin);
    let (s0, a) = dp_generate(&app, Some(0)).await;
    let (s1, b) = dp_generate(&app, Some(1)).await;
    assert_eq!((s0, s1), (StatusCode::OK, StatusCode::OK));
    let (a, b) = (a["output_ids"].clone(), b["output_ids"].clone());
    assert_ne!(a, b, "the replicas should differ");
    let mut seen = Vec::new();
    for _ in 0..4 {
        let (s, v) = dp_generate(&app, None).await;
        assert_eq!(s, StatusCode::OK);
        seen.push(v["output_ids"].clone());
    }
    assert_eq!(seen, vec![a.clone(), b.clone(), a, b]);
    // Counters are summed over both replicas.
    let (_, info) = call(&app, "GET", "/get_server_info", None).await;
    let info: Value = serde_json::from_str(&info).unwrap();
    assert_eq!(info["dp_size"], 2);
}

#[tokio::test]
async fn data_parallel_rank_header_and_bad_ranks() {
    let app = dp_app(LoadBalanceMethod::TotalRequests);
    let (_, b) = dp_generate(&app, Some(1)).await;
    let (s, bad) = dp_generate(&app, Some(2)).await;
    assert_ne!(s, StatusCode::OK);
    assert!(bad.to_string().contains("DP rank 2 is not active"), "{bad}");
    // The header overrides the body.
    let req = Request::builder()
        .method("POST")
        .uri("/v1/completions")
        .header("content-type", "application/json")
        .header("x-data-parallel-rank", "1")
        .body(Body::from(
            json!({"prompt": [5, 6, 7, 8], "max_tokens": 6, "temperature": 0.0,
                   "ignore_eos": true, "routed_dp_rank": 0})
            .to_string(),
        ))
        .unwrap();
    let res = app.clone().oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let v: Value =
        serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    let (_, via_body) = post(
        &app,
        "/v1/completions",
        json!({"prompt": [5, 6, 7, 8], "max_tokens": 6, "temperature": 0.0,
               "ignore_eos": true, "routed_dp_rank": 1}),
    )
    .await;
    assert_eq!(v["choices"][0]["text"], via_body["choices"][0]["text"]);
    let (_, rank0) = post(
        &app,
        "/v1/completions",
        json!({"prompt": [5, 6, 7, 8], "max_tokens": 6, "temperature": 0.0,
               "ignore_eos": true, "routed_dp_rank": 0}),
    )
    .await;
    assert_ne!(rank0["choices"][0]["text"], via_body["choices"][0]["text"]);
    assert!(b["output_ids"].is_array());
    let req = Request::builder()
        .method("POST")
        .uri("/v1/completions")
        .header("content-type", "application/json")
        .header("x-data-parallel-rank", "one")
        .body(Body::from(
            json!({"prompt": "hi", "max_tokens": 1}).to_string(),
        ))
        .unwrap();
    assert_eq!(
        app.clone().oneshot(req).await.unwrap().status(),
        StatusCode::BAD_REQUEST
    );
}

// ---------------------------------------------------------------------------
// Images (Qwen2-VL)

/// Qwen2-VL-Instruct's chat template.
const QWEN2_VL_TEMPLATE: &str = "{% set image_count = namespace(value=0) %}{% set video_count = namespace(value=0) %}{% for message in messages %}{% if loop.first and message['role'] != 'system' %}<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n{% endif %}<|im_start|>{{ message['role'] }}\n{% if message['content'] is string %}{{ message['content'] }}<|im_end|>\n{% else %}{% for content in message['content'] %}{% if content['type'] == 'image' or 'image' in content or 'image_url' in content %}{% set image_count.value = image_count.value + 1 %}{% if add_vision_id %}Picture {{ image_count.value }}: {% endif %}<|vision_start|><|image_pad|><|vision_end|>{% elif content['type'] == 'video' or 'video' in content %}{% set video_count.value = video_count.value + 1 %}{% if add_vision_id %}Video {{ video_count.value }}: {% endif %}<|vision_start|><|video_pad|><|vision_end|>{% elif 'text' in content %}{{ content['text'] }}{% endif %}{% endfor %}<|im_end|>\n{% endif %}{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

fn vl_app() -> (Router, Arc<sglang_tokenizer::Tokenizer>) {
    vl_app_with(sglang_multimodal::MediaPolicy::default())
}

fn vl_app_with(
    media: sglang_multimodal::MediaPolicy,
) -> (Router, Arc<sglang_tokenizer::Tokenizer>) {
    let tok = Arc::new(sglang_tokenizer::testing::vision_test_tokenizer());
    let id = |t: &str| tok.token_to_id(t).unwrap();
    let cfg = json!({
        "architectures": ["Qwen2VLForConditionalGeneration"], "vocab_size": tok.vocab_size(),
        "hidden_size": 64, "intermediate_size": 96, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "max_position_embeddings": 512,
        "use_sliding_window": false, "eos_token_id": id("<|im_end|>"),
        "vision_start_token_id": id("<|vision_start|>"), "vision_end_token_id": id("<|vision_end|>"),
        "image_token_id": id("<|image_pad|>"), "video_token_id": id("<|video_pad|>"),
        "rope_scaling": {"type": "mrope", "mrope_section": [2, 3, 3]},
        "vision_config": {"depth": 1, "embed_dim": 32, "hidden_size": 64, "mlp_ratio": 2,
            "num_heads": 2, "patch_size": 14, "spatial_merge_size": 2, "temporal_patch_size": 2}
    });
    let t2 = tok.clone();
    let engine = EngineHandle::spawn(move || {
        let cfg = ModelConfig::from_value(cfg).unwrap();
        let model = Llama::random(&cfg, 5, &sglang_model::test_device()).unwrap();
        Engine::new(model, t2, EngineConfig::new(1024)).unwrap()
    })
    .unwrap();
    let state = ServerState::new(
        engine,
        tok.clone(),
        Some(ChatTemplate::new(QWEN2_VL_TEMPLATE, None, None).unwrap()),
        "tiny-vl".into(),
        "dummy".into(),
        512,
        json!({"load_format": "dummy"}),
    )
    .with_vision(Some(VisionSetup {
        processor: sglang_multimodal::Qwen2VlImageProcessor::default(),
        image_token_id: id("<|image_pad|>"),
        // A released checkpoint's bounds (its preprocessor_config.json).
        video_processor: sglang_multimodal::Qwen2VlVideoProcessor {
            min_pixels: 3136,
            max_pixels: 12845056,
            ..Default::default()
        },
        video_token_id: Some(id("<|video_pad|>")),
        media,
    }));
    (router(Arc::new(state)), tok)
}

/// A fixture PNG of the image-processor tests (45x31: six image tokens
/// after `smart_resize`) as a path and as a `data:` URL.
fn fixture_image() -> (String, String) {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../multimodal/tests/data/rgb_45x31.png")
        .canonicalize()
        .unwrap();
    let bytes = std::fs::read(&path).unwrap();
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut b64 = String::new();
    for c in bytes.chunks(3) {
        let n = c.iter().fold(0u32, |a, &b| (a << 8) | b as u32) << (8 * (3 - c.len()));
        for k in 0..4 {
            b64.push(if k <= c.len() {
                T[(n >> (18 - 6 * k)) as usize & 63] as char
            } else {
                '='
            });
        }
    }
    (
        path.display().to_string(),
        format!("data:image/png;base64,{b64}"),
    )
}

#[tokio::test]
async fn chat_with_images_from_data_urls_and_files() {
    let (app, tok) = vl_app();
    let (path, url) = fixture_image();
    let body = |src: &str| {
        json!({"messages": [{"role": "user", "content": [
            {"type": "text", "text": "what is "},
            {"type": "image_url", "image_url": {"url": src}},
            {"type": "text", "text": " this?"}]}],
            "max_tokens": 4, "temperature": 0, "ignore_eos": true})
    };
    let (st, a) = post(&app, "/v1/chat/completions", body(&url)).await;
    assert_eq!(st, StatusCode::OK, "{a}");
    let rendered = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nwhat is <|vision_start|><|image_pad|><|vision_end|> this?<|im_end|>\n<|im_start|>assistant\n";
    let k = tok.encode(rendered, false).unwrap().len();
    // The placeholder becomes the image's six tokens.
    assert_eq!(a["usage"]["prompt_tokens"], json!(k - 1 + 6));
    assert_eq!(a["usage"]["completion_tokens"], json!(4));
    // The same image from a file: the same answer, every prompt token but
    // the last from the prefix cache.
    let (st, b) = post(&app, "/v1/chat/completions", body(&path)).await;
    assert_eq!(st, StatusCode::OK, "{b}");
    assert_eq!(
        a["choices"][0]["message"]["content"],
        b["choices"][0]["message"]["content"]
    );
    assert_eq!(
        b["usage"]["prompt_tokens_details"]["cached_tokens"],
        json!(k - 1 + 6 - 1)
    );
    // Anthropic image blocks arrive as the same image.
    let b64 = url.split_once(',').unwrap().1;
    let (st, m) = post(
        &app,
        "/v1/messages",
        json!({"model": "tiny-vl", "max_tokens": 2, "messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
            {"type": "text", "text": "hi"}]}]}),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{m}");
    // count_tokens counts the image's tokens.
    let (st, c) = post(
        &app,
        "/v1/messages/count_tokens",
        json!({"model": "tiny-vl", "messages": [{"role": "user", "content": [
            {"type": "text", "text": "what is "},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
            {"type": "text", "text": " this?"}]}]}),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{c}");
    assert_eq!(c["input_tokens"], json!(k - 1 + 6));
    // The Responses API's input_image parts.
    let (st, r) = post(
        &app,
        "/v1/responses",
        json!({"model": "tiny-vl", "max_output_tokens": 2, "input": [{"role": "user",
            "content": [{"type": "input_text", "text": "what is "},
                {"type": "input_image", "image_url": url}, {"type": "input_text", "text": " this?"}]}]}),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{r}");
    assert_eq!(r["usage"]["input_tokens"], json!(k - 1 + 6));
    // Errors: a bad image and a missing file are the client's fault.
    let (st, e) = post(
        &app,
        "/v1/chat/completions",
        body("data:image/png;base64,AAAA"),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{e}");
    let (st, _) = post(&app, "/v1/chat/completions", body("/no/such/file.png")).await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
}

/// http(s) image URLs, fetched as SGLang's `load_image` does, from a
/// server on 127.0.0.1 (tests never reach the internet): the same answer
/// as the image from a file; a missing image, a body that is not an image,
/// a server too slow for the deadline, and (by default) a private host are
/// the client's errors.
#[tokio::test]
async fn images_from_http_urls() {
    use sglang_multimodal::testing::{serve, Reply};
    let (path, _) = fixture_image();
    let png = std::fs::read(&path).unwrap();
    let addr = serve(vec![
        ("/cat.png".into(), Reply::Body("image/png", png.clone())),
        ("/moved".into(), Reply::Redirect("/cat.png".into())),
        (
            "/page".into(),
            Reply::Body("text/html", b"<html></html>".to_vec()),
        ),
        (
            "/slow.png".into(),
            Reply::Slow(
                std::time::Duration::from_secs(3),
                Box::new(Reply::Body("image/png", png)),
            ),
        ),
    ]);
    let url = |p: &str| format!("http://{addr}{p}");
    let (app, _) = vl_app_with(sglang_multimodal::MediaPolicy {
        allow_private_hosts: true,
        timeout: Some(std::time::Duration::from_millis(500)),
        ..Default::default()
    });
    let chat = |src: String| {
        json!({"messages": [{"role": "user", "content": [
            {"type": "text", "text": "what is "},
            {"type": "image_url", "image_url": {"url": src}}]}],
            "max_tokens": 3, "temperature": 0})
    };
    let (st, a) = post(&app, "/v1/chat/completions", chat(url("/cat.png"))).await;
    assert_eq!(st, StatusCode::OK, "{a}");
    let (st, b) = post(&app, "/v1/chat/completions", chat(path.clone())).await;
    assert_eq!(st, StatusCode::OK, "{b}");
    assert_eq!(
        a["choices"][0]["message"]["content"],
        b["choices"][0]["message"]["content"]
    );
    let (st, g) = post(
        &app,
        "/generate",
        json!({"text": "look <image>", "image_data": url("/moved"), "sampling_params": greedy(2)}),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{g}");
    for (p, why) in [
        ("/missing.png", "404"),
        ("/page", "decoding"),
        ("/slow.png", "Timed out"),
    ] {
        let (st, e) = post(&app, "/v1/chat/completions", chat(url(p))).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{p}: {e}");
        assert!(e.to_string().contains(why), "{p}: {e}");
    }
    // SGLang's default refuses private hosts.
    let (strict, _) = vl_app();
    let (st, e) = post(&strict, "/v1/chat/completions", chat(url("/cat.png"))).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{e}");
    assert!(e.to_string().contains("non-public"), "{e}");
}

#[tokio::test]
async fn generate_takes_image_data() {
    let (app, tok) = vl_app();
    let (path, url) = fixture_image();
    let k = tok
        .encode(
            "look <|vision_start|><|image_pad|><|vision_end|> here",
            true,
        )
        .unwrap()
        .len();
    let (st, a) = post(
        &app,
        "/generate",
        json!({"text": "look <image> here", "image_data": url, "sampling_params": greedy(3)}),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{a}");
    assert_eq!(a["meta_info"]["prompt_tokens"], json!(k - 1 + 6));
    // The same prompt written with the placeholder, the image as a list.
    let (st, b) = post(
        &app,
        "/generate",
        json!({"text": "look <|vision_start|><|image_pad|><|vision_end|> here",
            "image_data": [path], "sampling_params": greedy(3)}),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{b}");
    assert_eq!(a["output_ids"], b["output_ids"]);
    // A batch with an image for the first prompt only.
    let (st, c) = post(
        &app,
        "/generate",
        json!({"text": ["look <image> here", "no image"], "image_data": [url, null],
            "sampling_params": greedy(2)}),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{c}");
    assert_eq!(c[0]["output_ids"].as_array().unwrap().len(), 2);
    // Two images for one placeholder.
    let (st, e) = post(
        &app,
        "/generate",
        json!({"text": "look <image>", "image_data": [url, url], "sampling_params": greedy(1)}),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{e}");
}

/// Videos as frame lists or animated GIFs, in chat `video_url` parts and
/// `/generate`'s `video_data`: each expands to its tokens (three 50x38
/// frames, padded to two temporal patches of 2x3 merged patches), the
/// prefix cache keys them by content, and bad videos are the client's
/// errors.
#[tokio::test]
async fn chat_and_generate_take_videos() {
    let (app, tok) = vl_app();
    let data = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../multimodal/tests/data")
        .canonicalize()
        .unwrap();
    let frame = |i: usize| {
        data.join(format!("video_50x38_{i}.png"))
            .display()
            .to_string()
    };
    let frames = json!([frame(0), frame(1), frame(2)]);
    let gif = data.join("anim_40x30.gif").display().to_string();
    let chat = |url: Value| {
        json!({"messages": [{"role": "user", "content": [
            {"type": "text", "text": "what happens in "},
            {"type": "video_url", "video_url": {"url": url}},
            {"type": "text", "text": "?"}]}],
            "max_tokens": 3, "temperature": 0, "ignore_eos": true})
    };
    let rendered = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nwhat happens in <|vision_start|><|video_pad|><|vision_end|>?<|im_end|>\n<|im_start|>assistant\n";
    let k = tok.encode(rendered, false).unwrap().len();
    let (st, a) = post(&app, "/v1/chat/completions", chat(frames.clone())).await;
    assert_eq!(st, StatusCode::OK, "{a}");
    assert_eq!(a["usage"]["prompt_tokens"], json!(k - 1 + 12));
    // The same video again: all but the last prompt token cached.
    let (st, b) = post(&app, "/v1/chat/completions", chat(frames.clone())).await;
    assert_eq!(st, StatusCode::OK, "{b}");
    assert_eq!(
        b["usage"]["prompt_tokens_details"]["cached_tokens"],
        json!(k - 1 + 12 - 1)
    );
    assert_eq!(
        a["choices"][0]["message"]["content"],
        b["choices"][0]["message"]["content"]
    );
    // An animated GIF (three 40x30 frames, the same token count); another
    // video shares only the text before it.
    let (st, g) = post(&app, "/v1/chat/completions", chat(json!(gif))).await;
    assert_eq!(st, StatusCode::OK, "{g}");
    assert_eq!(g["usage"]["prompt_tokens"], json!(k - 1 + 12));
    let before = tok
        .encode(rendered.split("<|video_pad|>").next().unwrap(), false)
        .unwrap()
        .len();
    assert_eq!(
        g["usage"]["prompt_tokens_details"]["cached_tokens"],
        json!(before)
    );
    // /generate: one video given as frames, with an image.
    let (path, _) = fixture_image();
    let (st, r) = post(
        &app,
        "/generate",
        json!({"text": "a <image> and <|vision_start|><|video_pad|><|vision_end|> b",
            "image_data": path, "video_data": [frames], "sampling_params": greedy(2)}),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{r}");
    let text = tok
        .encode(
            "a <|vision_start|><|image_pad|><|vision_end|> and <|vision_start|><|video_pad|><|vision_end|> b",
            true,
        )
        .unwrap()
        .len();
    assert_eq!(r["meta_info"]["prompt_tokens"], json!(text - 2 + 6 + 12));
    // Errors: frames of two sizes, a still image as a video file, two
    // videos for one placeholder.
    let mixed = json!([
        frame(0),
        data.join("video_90x64_0.png").display().to_string()
    ]);
    let (st, e) = post(&app, "/v1/chat/completions", chat(mixed)).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{e}");
    let (st, e) = post(&app, "/v1/chat/completions", chat(json!(path))).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{e}");
    assert!(e.to_string().contains("GIF"), "{e}");
    let (st, e) = post(
        &app,
        "/generate",
        json!({"text": "<|vision_start|><|video_pad|><|vision_end|>",
            "video_data": [gif.clone(), gif], "sampling_params": greedy(1)}),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{e}");
}

#[tokio::test]
async fn text_models_refuse_images() {
    let app = app();
    let (_, url) = fixture_image();
    let (st, e) = post(
        &app,
        "/v1/chat/completions",
        json!({"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": url}}]}], "max_tokens": 1}),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{e}");
    let (st, e) = post(
        &app,
        "/generate",
        json!({"text": "a", "image_data": url, "sampling_params": greedy(1)}),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{e}");
    assert!(template_takes_parts(QWEN2_VL_TEMPLATE));
    assert!(template_takes_parts(
        "{%- for part in message.content %}{{ part.text }}{% endfor %}"
    ));
    assert!(!template_takes_parts(PLAIN_CHAT_TEMPLATE));
}

// Ergo: chat through Ergo's encoder and token-id output parser.

fn ergo_tok(model: &str) -> sglang_tokenizer::Tokenizer {
    let path = format!(
        "{}/../tokenizer/tests/data/sentencepiece/{model}",
        env!("CARGO_MANIFEST_DIR")
    );
    sglang_tokenizer::Tokenizer::from_ergo(
        sglang_tokenizer::ErgoTokenizer::from_file(path, None).unwrap(),
    )
}

/// A tiny random model behind the test Ergo tokenizer (`ergo_bpe.model`:
/// `<ctrl0>` 4, `<ctrl100>` 5, `<ctrl1>` 6, `<ctrl2>` 7, `<ctrl3>` 8,
/// `<ctrl4>` 9).
fn ergo_state(model: &str) -> ServerState {
    let tok = Arc::new(ergo_tok(model));
    let t2 = tok.clone();
    let engine = EngineHandle::spawn(move || {
        let mcfg = ModelConfig::tiny(t2.vocab_size());
        let model = Llama::random(&mcfg, 11, &sglang_model::test_device()).unwrap();
        Engine::new(model, t2, EngineConfig::new(512)).unwrap()
    })
    .unwrap();
    ServerState::new(
        engine,
        tok,
        None,
        "ergo-tiny".into(),
        "dummy".into(),
        2048,
        json!({"load_format": "dummy"}),
    )
    .with_ergo(true)
    .unwrap()
}

/// A Lark grammar (through the `ebnf` extra) that makes the model write
/// reasoning, a reply, a tool call and the closing CONTROL id.
fn ergo_forced(thinking: bool) -> String {
    let call = r#""{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}""#;
    if thinking {
        format!(r#"start: "Plan" <[7]> "Sunny" <[8]> {call} <[9]> <[5]>"#)
    } else {
        r#"start: "Sunny" <[5]>"#.to_string()
    }
}

fn ergo_tools() -> Value {
    json!([{"type": "function", "function": {"name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}])
}

#[cfg(feature = "llguidance")]
#[tokio::test]
async fn ergo_chat_parses_reasoning_and_tool_calls_by_token_id() {
    let state = ergo_state("ergo_bpe.model");
    let msgs = json!([{"role": "user", "content": "Weather in Paris?"}]);
    let want_prompt = sglang_tokenizer::ergo::encode_messages(
        state.tokenizer.ergo().unwrap(),
        msgs.as_array().unwrap(),
        &sglang_tokenizer::ergo::ChatOptions {
            tools: Some(ergo_tools().as_array().unwrap().clone()),
            thinking: true,
            ..Default::default()
        },
    )
    .unwrap();
    let app = router(Arc::new(state));
    let body = json!({"messages": msgs, "tools": ergo_tools(), "max_tokens": 60,
                      "temperature": 0.0, "ebnf": ergo_forced(true)});
    let (s, v) = post(&app, "/v1/chat/completions", body.clone()).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let c = &v["choices"][0];
    assert_eq!(c["message"]["reasoning_content"], "Plan", "{v}");
    assert_eq!(c["message"]["content"], "Sunny");
    let tc = &c["message"]["tool_calls"][0];
    assert_eq!(tc["function"]["name"], "get_weather");
    assert_eq!(tc["function"]["arguments"], r#"{"city": "Paris"}"#);
    assert!(tc["id"].as_str().unwrap().starts_with("call_"));
    assert_eq!(c["finish_reason"], "tool_calls");
    assert!(c["matched_stop"].is_null());
    // The prompt is Ergo's encoding, tools included.
    assert_eq!(v["usage"]["prompt_tokens"], want_prompt.len());

    // Streamed: the same split, one chunk per segment.
    let mut sb = body.clone();
    sb["stream"] = json!(true);
    let (s, text) = call(&app, "POST", "/v1/chat/completions", Some(sb)).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(joined_delta(&text, "reasoning_content"), "Plan");
    assert_eq!(joined_delta(&text, "content"), "Sunny");
    let chunks: Vec<Value> = sse_events(&text)
        .iter()
        .filter(|e| *e != "[DONE]")
        .map(|e| serde_json::from_str(e).unwrap())
        .collect();
    let calls: Vec<&Value> = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["tool_calls"].as_array())
        .flatten()
        .collect();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["function"]["arguments"], r#"{"city": "Paris"}"#);
    let last = &chunks.last().unwrap()["choices"][0];
    assert_eq!(last["finish_reason"], "tool_calls");

    // Thinking off: the prompt closes reasoning, so all of it is content.
    let mut nb = json!({"messages": msgs, "max_tokens": 20, "temperature": 0.0,
                        "ebnf": ergo_forced(false), "chat_template_kwargs": {"thinking": false}});
    let (_, v) = post(&app, "/v1/chat/completions", nb.clone()).await;
    let c = &v["choices"][0];
    assert_eq!(c["message"]["content"], "Sunny", "{v}");
    assert!(c["message"]["reasoning_content"].is_null());
    assert!(c["message"].get("tool_calls").is_none());
    assert_eq!(c["finish_reason"], "stop");
    assert_eq!(c["matched_stop"], 5);

    // tool_choice "none": the tools are not shown and a payload is text.
    nb = body.clone();
    nb["tool_choice"] = json!("none");
    let (_, v) = post(&app, "/v1/chat/completions", nb).await;
    let c = &v["choices"][0];
    assert!(c["message"].get("tool_calls").is_none(), "{v}");
    assert_eq!(
        c["message"]["content"],
        r#"Sunny{"name":"get_weather","arguments":{"city":"Paris"}}"#
    );
    assert_eq!(c["finish_reason"], "stop");
}

#[tokio::test]
async fn ergo_chat_errors_follow_sglang() {
    let app = router(Arc::new(ergo_state("ergo_bpe.model")));
    let user = json!({"role": "user", "content": "hi"});
    for (body, needle) in [
        (
            json!({"messages": [user], "tool_choice": "required"}),
            "Tools cannot be empty if tool choice is set to required.",
        ),
        (
            json!({"messages": [user], "tools": ergo_tools(),
                   "tool_choice": {"type": "function", "function": {"name": "nope"}}}),
            "Tool 'nope' not found in tools list.",
        ),
        (
            json!({"messages": [{"role": "tool", "content": "x"}, user]}),
            "Ergo tool results must follow assistant tool calls",
        ),
        (
            json!({"messages": [user, {"role": "assistant", "content": "", "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{bad"}}]}]}),
            "Assistant tool call function.arguments must be valid JSON.",
        ),
        (
            json!({"messages": [{"role": "narrator", "content": "x"}]}),
            "Unsupported Ergo chat role: 'narrator'",
        ),
    ] {
        let (s, v) = post(&app, "/v1/chat/completions", body).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
        assert!(v["message"].as_str().unwrap().contains(needle), "{v}");
    }

    // An Ergo tokenizer without the CONTROL pieces serves completions
    // only: text is encoded without a BOS.
    let app = router(Arc::new(ergo_state("ergo_plain.model")));
    let (s, v) = post(&app, "/v1/chat/completions", json!({"messages": [user]})).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(
        v["message"],
        "Ergo tokenizer has no CONTROL pieces; serves /generate and /v1/completions only."
    );
    let tok = ergo_tok("ergo_plain.model");
    let want = tok.encode("hello world", false).unwrap().len();
    let (s, v) = post(
        &app,
        "/generate",
        json!({"text": "hello world", "sampling_params": greedy(4)}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["meta_info"]["prompt_tokens"], want);
    let ids: Vec<u32> = v["output_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect();
    // Decoded after the prompt's last tokens, so a leading word boundary
    // keeps its space.
    assert_eq!(
        v["text"].as_str().unwrap().trim_start(),
        tok.decode(&ids, true).unwrap()
    );
    let (s, v) = post(
        &app,
        "/v1/completions",
        json!({"prompt": "hello world", "max_tokens": 3, "temperature": 0.0, "ignore_eos": true}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["usage"]["prompt_tokens"], want);

    // Ergo's parsers are ergo or unset.
    let st = ergo_state("ergo_bpe.model");
    assert_eq!(st.tool_call_parser.as_deref(), Some("ergo"));
    assert_eq!(st.reasoning_parser.as_deref(), Some("ergo"));
    let err = check_ergo_parsers(Some("qwen3"), None).unwrap_err();
    assert_eq!(
        err,
        "Ergo requires ergo parsers; got --reasoning-parser 'qwen3' and --tool-call-parser \
         'ergo'. Leave both unset."
    );

    // --tool-call-parser ergo on another model never parses text.
    let app = app_with(Some("ergo"));
    let (s, v) = post(
        &app,
        "/v1/chat/completions",
        json!({"messages": [user], "tools": ergo_tools(), "max_tokens": 2}),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(
        v["message"],
        "Ergo tokenizer has no CONTROL pieces; completion only."
    );
}

#[tokio::test]
async fn chat_takes_unset_sampling_params_from_generation_config() {
    let d = SamplingDefaults::from_generation_config(
        r#"{"do_sample": true, "temperature": 0.0, "top_p": 0.8, "top_k": 20,
            "repetition_penalty": 2.0, "min_p": null}"#,
    )
    .unwrap();
    assert_eq!(
        d,
        SamplingDefaults {
            temperature: Some(0.0),
            top_p: Some(0.8),
            top_k: Some(20),
            min_p: None,
            repetition_penalty: Some(2.0),
        }
    );
    let app = router(Arc::new(
        state_custom(test_tokenizer(), PLAIN_CHAT_TEMPLATE, None, None).with_sampling_defaults(d),
    ));
    let msgs = json!([{"role": "user", "content": "the the the the hello"}]);
    let chat = |extra: Value| {
        let mut b = json!({"messages": msgs, "max_tokens": 24, "ignore_eos": true});
        for (k, v) in extra.as_object().unwrap() {
            b[k] = v.clone();
        }
        b
    };
    let text = |v: &Value| {
        v["choices"][0]["message"]["content"]
            .as_str()
            .unwrap()
            .to_string()
    };
    // Nothing set: the model's greedy temperature and its penalty.
    let (s, a) = post(&app, "/v1/chat/completions", chat(json!({}))).await;
    assert_eq!(s, StatusCode::OK, "{a}");
    // The same values written out give the same text.
    let (_, b) = post(
        &app,
        "/v1/chat/completions",
        chat(json!({"temperature": 0.0, "top_p": 0.8, "top_k": 20, "repetition_penalty": 2.0})),
    )
    .await;
    assert_eq!(text(&a), text(&b));
    // A request's own value wins over the model's.
    let (_, c) = post(
        &app,
        "/v1/chat/completions",
        chat(json!({"repetition_penalty": 1.0})),
    )
    .await;
    assert_ne!(text(&a), text(&c));
}

/// `tool_choice` `"required"` or a named function: the output is held to
/// SGLang's token-triggered tag (the call opener, `{"name":..,"arguments":`
/// and the tool's strict schema, the call closer), so a call comes out.
#[cfg(feature = "llguidance")]
#[tokio::test]
async fn ergo_forced_tool_calls_follow_the_structural_tag() {
    let app = router(Arc::new(ergo_state("ergo_bpe.model")));
    let tools = json!([
        {"type": "function", "function": {"name": "get_weather", "strict": true,
            "parameters": {"type": "object", "additionalProperties": false,
                "required": ["city"],
                "properties": {"city": {"type": "string", "enum": ["Paris", "Rome"]}}}}},
        {"type": "function", "function": {"name": "get_time", "strict": true,
            "parameters": {"type": "object", "additionalProperties": false,
                "required": ["zone"],
                "properties": {"zone": {"type": "string", "enum": ["UTC"]}}}}}
    ]);
    let user = json!({"role": "user", "content": "Weather in Paris?"});
    // The random model is nudged to open a call (`<ctrl3>` is 8) right
    // away; the grammar does the rest.
    let body = |choice: Value| {
        json!({"messages": [user], "tools": tools, "tool_choice": choice,
               "parallel_tool_calls": false, "max_tokens": 80, "temperature": 0.0,
               "logit_bias": {"8": 30.0}, "chat_template_kwargs": {"thinking": false}})
    };
    for (choice, names) in [
        (json!("required"), vec!["get_weather", "get_time"]),
        (
            json!({"type": "function", "function": {"name": "get_time"}}),
            vec!["get_time"],
        ),
    ] {
        let (s, v) = post(&app, "/v1/chat/completions", body(choice.clone())).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        let c = &v["choices"][0];
        let calls = c["message"]["tool_calls"]
            .as_array()
            .unwrap_or_else(|| panic!("no tool call: {v}"));
        assert_eq!(calls.len(), 1, "{v}");
        let name = calls[0]["function"]["name"].as_str().unwrap();
        assert!(names.contains(&name), "{choice}: {v}");
        let args: Value =
            serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        let want = if name == "get_time" {
            json!(["UTC"])
        } else {
            json!(["Paris", "Rome"])
        };
        let arg = args.as_object().unwrap().values().next().unwrap().clone();
        assert!(want.as_array().unwrap().contains(&arg), "{v}");
        assert_eq!(c["finish_reason"], "tool_calls", "{v}");
    }

    // The grammar itself: free text excludes the other special ids, a call
    // is the opener, the head, the schema and the closer, one call only
    // without parallel calls.
    let tok = ergo_tok("ergo_bpe.model");
    let g = crate::ergo::tool_call_grammar(
        tok.ergo().unwrap(),
        tools.as_array().unwrap(),
        Some("get_weather"),
        false,
    );
    assert!(g.starts_with("start: free call end\n"), "{g}");
    assert!(
        g.contains(r#"<[8]> "{\"name\":\"get_weather\",\"arguments\":" %json {"#),
        "{g}"
    );
    assert!(!g.contains("get_time"), "{g}");
    assert!(g.contains("end: <[5]> | <["), "{g}");
}
