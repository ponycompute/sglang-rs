//! Chat completions for an Ergo model, as SGLang's
//! `ErgoChatEncodingAdapter` (`entrypoints/openai/serving_ergo.py`) serves
//! them: the prompt comes from Ergo's own encoder, not a chat template,
//! and the output is split into reasoning, content and tool calls by its
//! CONTROL token ids ([`ErgoOutputParser`]), never by decoded text.
//!
//! `tool_choice` `"required"` or a named function constrains the output
//! as SGLang's `ErgoDetector.get_structural_tag` does with xgrammar's
//! `TokenTriggeredTagsFormat`, written here as an llguidance Lark grammar
//! ([`tool_call_grammar`]).
//!
//! Not ported: the strict-thinking token filter of SGLang's reasoner
//! grammar backend; the Responses API's per-segment logprob spans.

use std::sync::Arc;

use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};
use sglang_grammar::GrammarSpec;
use sglang_sampling::FinishReason;
use sglang_tokenizer::ergo::{
    continues_final_assistant, encode_messages, ChatOptions, ErgoOutputDelta, ErgoOutputParser,
    ErgoTokenizer, Matched, ParserOptions, Segment,
};

use crate::protocol::{ChatRequest, Content, Usage};
use crate::{
    chat_engine_requests, chat_logprobs, chat_params, collect, finish_reason_str, matched_stop,
    now, response_format_constraint, sse, total_usage, AppError, Result, ServerState, StreamEvent,
};

/// `ErgoDetector` refusing to parse text (`_TEXT_PARSING_ERROR` of
/// `function_call/ergo_detector.py`).
pub(crate) const DETECTOR_TEXT_ERROR: &str =
    "Ergo tool calls are parsed from token ids, not from text";
/// `ErgoDetector` on a tokenizer without the CONTROL pieces.
pub(crate) const DETECTOR_NO_CONTROL_ERROR: &str =
    "Ergo tokenizer has no CONTROL pieces; completion only.";

/// One chat request's Ergo prompt and output-parser settings.
pub(crate) struct ErgoChat {
    pub ids: Vec<u32>,
    tok: Arc<ErgoTokenizer>,
    opts: ParserOptions,
    keep_matched_stop: bool,
    /// Tools are declared and `tool_choice` is not `"none"`: the prompt
    /// shows them and calls are parsed (`tool_call_parsing_active`).
    tools_active: bool,
    /// The grammar forcing tool calls (`tool_choice` `"required"` or a
    /// named function).
    tool_constraint: Option<GrammarSpec>,
}

/// A request message as SGLang's `model_dump` gives it to the encoder.
fn message_json(m: &crate::protocol::ChatMessageIn) -> Value {
    let mut obj = m.rest.clone();
    obj.insert("role".into(), json!(m.role));
    obj.insert(
        "content".into(),
        match &m.content {
            None => Value::Null,
            Some(Content::Text(t)) => json!(t),
            Some(Content::Parts(p)) => Value::Array(p.clone()),
        },
    );
    Value::Object(obj)
}

/// `parse_tool_call_arguments` in strict mode (`history_tool_call_arguments
/// = "strict"`): JSON-string arguments of earlier calls must parse to an
/// object.
fn normalize_history_arguments(msg: &mut Value) -> Result<()> {
    if msg.get("role").and_then(Value::as_str) != Some("assistant") {
        return Ok(());
    }
    let Some(Value::Array(calls)) = msg.get_mut("tool_calls") else {
        return Ok(());
    };
    for call in calls {
        let Some(func) = call.get_mut("function").filter(|f| f.is_object()) else {
            continue;
        };
        if let Some(Value::String(a)) = func.get("arguments") {
            let parsed: Value = serde_json::from_str(a).map_err(|_| {
                AppError::bad("Assistant tool call function.arguments must be valid JSON.")
            })?;
            if !parsed.is_object() {
                return Err(AppError::bad(
                    "Assistant tool call function.arguments must be a JSON object.",
                ));
            }
            func["arguments"] = parsed;
        }
    }
    Ok(())
}

impl ErgoChat {
    /// Validates a request and encodes its prompt (`validate_request`,
    /// SGLang's tool-choice checks, `encode_messages`).
    pub fn new(s: &ServerState, req: &ChatRequest) -> Result<Self> {
        let tok = s
            .tokenizer
            .ergo_shared()
            .filter(|t| t.control_protocol().is_some())
            .ok_or_else(|| AppError::bad(sglang_tokenizer::ergo::COMPLETION_ONLY_ERROR))?;
        let tools: Vec<Value> = match &req.tools {
            Some(Value::Array(a)) => a.clone(),
            Some(Value::Null) | None => Vec::new(),
            Some(_) => return Err(AppError::bad("tools must be a list")),
        };
        let choice = req.tool_choice.clone().unwrap_or(json!("auto"));
        match &choice {
            Value::String(c) if c.eq_ignore_ascii_case("required") => {
                if tools.is_empty() {
                    return Err(AppError::bad(
                        "Tools cannot be empty if tool choice is set to required.",
                    ));
                }
            }
            Value::String(c) if c == "auto" || c == "none" => {}
            Value::Object(o) => {
                if tools.is_empty() {
                    return Err(AppError::bad(
                        "Tools cannot be empty if tool choice is set to a specific tool.",
                    ));
                }
                let name = o
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
                    .ok_or_else(|| AppError::bad("tool_choice.function.name is required"))?;
                if !tools
                    .iter()
                    .any(|t| t.pointer("/function/name").and_then(Value::as_str) == Some(name))
                {
                    return Err(AppError::bad(format!(
                        "Tool '{name}' not found in tools list."
                    )));
                }
            }
            other => return Err(AppError::bad(format!("invalid tool_choice: {other}"))),
        }
        let tools_active = !tools.is_empty() && choice != json!("none");
        let tool_constraint = if tools_active && choice != json!("auto") {
            let named = choice.pointer("/function/name").and_then(Value::as_str);
            let parallel = req.parallel_tool_calls.unwrap_or(true);
            Some(GrammarSpec::Ebnf(tool_call_grammar(
                &tok, &tools, named, parallel,
            )))
        } else {
            None
        };
        let mut messages: Vec<Value> = req.messages.iter().map(message_json).collect();
        for m in &mut messages {
            normalize_history_arguments(m)?;
        }
        // SGLang sets `thinking: true` in Ergo's default chat-template
        // kwargs; a request's own value wins.
        let thinking = match req
            .chat_template_kwargs
            .as_ref()
            .and_then(|k| k.get("thinking"))
        {
            None => true,
            Some(v) => truthy(v),
        };
        let cont_flag = req.continue_final_message.unwrap_or(false);
        let opts = ChatOptions {
            tools: tools_active.then(|| tools.clone()),
            thinking,
            continue_final_message: cont_flag,
            joined_indices: Default::default(),
        };
        let ids = encode_messages(&tok, &messages, &opts).map_err(AppError::bad)?;
        let cont =
            continues_final_assistant(req.messages.last().map(|m| m.role.as_str()), cont_flag);
        let stop = match &req.stop {
            None => Vec::new(),
            Some(sglang_sampling::OneOrMany::One(s)) => vec![s.clone()],
            Some(sglang_sampling::OneOrMany::Many(v)) => v.clone(),
        }
        .into_iter()
        .filter(|s| !s.is_empty())
        .collect();
        let opts = ParserOptions {
            starts_in_reasoning: thinking && !cont,
            parse_tool_calls: tools_active,
            separate_reasoning: req.separate_reasoning.unwrap_or(true),
            stream_reasoning: req.stream_reasoning.unwrap_or(true),
            track_spans: false,
            ignore_eos: req.extras.ignore_eos.unwrap_or(false),
            stop,
        };
        Ok(ErgoChat {
            ids,
            tok,
            opts,
            keep_matched_stop: req.extras.no_stop_trim.unwrap_or(false),
            tools_active,
            tool_constraint,
        })
    }

    fn parser(&self) -> ErgoOutputParser {
        ErgoOutputParser::new(self.tok.clone(), self.opts.clone())
    }
}

/// Python's truthiness of a JSON value.
fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// The parser's view of how a choice ended (SGLang's `matched`).
fn matched(f: &FinishReason) -> Matched {
    match f {
        FinishReason::StopToken(t) => Matched::Token(*t),
        FinishReason::StopString(s) | FinishReason::StopRegex(s) => Matched::Str(s.clone()),
        _ => Matched::None,
    }
}

fn tool_call_json(s: &ServerState, c: &sglang_tokenizer::ergo::ErgoToolCall) -> Value {
    json!({
        "id": format!("call_{:08x}{:016x}", s.created as u32,
                      s.next_id.fetch_add(1, std::sync::atomic::Ordering::Relaxed)),
        "index": c.index, "type": "function",
        "function": {"name": c.name, "arguments": c.arguments},
    })
}

/// The finish reason and `matched_stop` of a choice: a stop with tool
/// calls reports `tool_calls` and no match (`parse_chat_response`).
fn finish_fields(f: &Option<FinishReason>, called: bool) -> (Value, Value) {
    match f {
        Some(f) if called && f.openai() == "stop" => (json!("tool_calls"), Value::Null),
        Some(f) => (json!(f.openai()), matched_stop(f)),
        None => (finish_reason_str(f), Value::Null),
    }
}

/// `/v1/chat/completions` for an Ergo model.
pub(crate) async fn chat_completions(
    s: Arc<ServerState>,
    headers: HeaderMap,
    req: ChatRequest,
) -> Result<Response> {
    let chat = Arc::new(ErgoChat::new(&s, &req)?);
    let mut params = chat_params(&s, &req);
    if chat.tools_active {
        // As SGLang does for any request whose tools are in play.
        params.skip_special_tokens = false;
    }
    let constraint = match &chat.tool_constraint {
        Some(c) => Some(c.clone()),
        None => response_format_constraint(&req.response_format)?,
    };
    let reqs = chat_engine_requests(
        &s,
        &req,
        &headers,
        chat.ids.clone(),
        params,
        constraint,
        Default::default(),
    )?;
    let n = reqs.len();
    let id = s.id("chatcmpl");
    let model = req.model.clone().unwrap_or_else(|| s.model_name.clone());
    let created = now();
    let rx = s.engine.submit(reqs);
    let return_logprob = req.logprobs;

    if req.stream {
        let include_usage = req.stream_options.as_ref().is_some_and(|o| o.include_usage);
        let continuous = req
            .stream_options
            .as_ref()
            .is_some_and(|o| o.include_usage && o.continuous_usage_stats);
        let mut started = vec![false; n];
        let mut called = vec![false; n];
        let mut usage = vec![(0usize, 0usize, 0usize); n];
        let mut parsers: Vec<ErgoOutputParser> = (0..n).map(|_| chat.parser()).collect();
        let st = s.clone();
        let keep = chat.keep_matched_stop;
        let chunk = move |choice: Value| {
            json!({
                "id": id, "object": "chat.completion.chunk", "created": created,
                "model": model, "choices": [choice],
            })
        };
        let usage_chunk = {
            let chunk = chunk.clone();
            move |u: Usage| {
                let mut c = chunk(Value::Null);
                c["choices"] = json!([]);
                c["usage"] = json!(u);
                c
            }
        };
        return Ok(sse(rx, n, move |ev| match ev {
            StreamEvent::Out(i, o) => {
                let mut out = Vec::new();
                if !started[i] {
                    started[i] = true;
                    out.push(chunk(json!({
                        "index": i, "delta": {"role": "assistant", "content": ""},
                        "logprobs": null, "finish_reason": null,
                    })));
                }
                usage[i] = (o.prompt_tokens, o.completion_tokens, o.cached_tokens);
                let d: ErgoOutputDelta = match &o.finish_reason {
                    None => parsers[i].feed(&o.token_ids),
                    Some(f) => parsers[i].finish(&o.token_ids, &matched(f), keep),
                };
                called[i] |= !d.tool_calls.is_empty();
                // `stream_chat_chunks`: one chunk per segment, the step's
                // logprobs riding on the first.
                let mut lp = if return_logprob && !o.logprobs.is_empty() {
                    Some(chat_logprobs(&st, &o.logprobs))
                } else {
                    None
                };
                for seg in &d.segments {
                    let delta = match seg {
                        Segment::Reasoning(r) => json!({"reasoning_content": r}),
                        Segment::Content(c) => json!({"content": c}),
                        Segment::ToolCall(c) => json!({"tool_calls": [tool_call_json(&st, c)]}),
                    };
                    out.push(chunk(json!({
                        "index": i, "delta": delta,
                        "logprobs": lp.take().unwrap_or(Value::Null), "finish_reason": null,
                    })));
                }
                if let Some(lp) = lp {
                    out.push(chunk(json!({
                        "index": i, "delta": {}, "logprobs": lp, "finish_reason": null,
                    })));
                }
                if o.finish_reason.is_some() {
                    let (reason, matched) = finish_fields(&o.finish_reason, called[i]);
                    out.push(chunk(json!({
                        "index": i, "delta": {}, "logprobs": null,
                        "finish_reason": reason, "matched_stop": matched,
                    })));
                }
                if continuous {
                    let u = json!(Usage::new(
                        o.prompt_tokens,
                        o.completion_tokens,
                        o.cached_tokens
                    ));
                    for c in &mut out {
                        c["usage"] = u.clone();
                    }
                }
                out
            }
            StreamEvent::End => {
                if include_usage {
                    vec![usage_chunk(total_usage(&usage, n))]
                } else {
                    Vec::new()
                }
            }
        }));
    }

    let choices = collect(rx, n).await?;
    let usage: Vec<(usize, usize, usize)> = choices
        .iter()
        .map(|c| (c.prompt_tokens, c.completion_tokens, c.cached_tokens))
        .collect();
    let out: Vec<Value> = choices
        .iter()
        .enumerate()
        .map(|(i, c)| {
            // `parse_chat_response`.
            let m = c.finish.as_ref().map(matched).unwrap_or(Matched::None);
            let d = chat
                .parser()
                .finish(&c.token_ids, &m, chat.keep_matched_stop);
            let mut message = json!({
                "role": "assistant", "content": d.content,
                "reasoning_content": if d.reasoning.is_empty() { Value::Null } else { json!(d.reasoning) },
            });
            if !d.tool_calls.is_empty() {
                message["tool_calls"] = Value::Array(
                    d.tool_calls.iter().map(|t| tool_call_json(&s, t)).collect(),
                );
            }
            let (finish, matched) = finish_fields(&c.finish, !d.tool_calls.is_empty());
            json!({
                "index": i,
                "message": message,
                "logprobs": if return_logprob { chat_logprobs(&s, &c.logprobs) } else { Value::Null },
                "finish_reason": finish,
                "matched_stop": matched,
            })
        })
        .collect();
    Ok(Json(json!({
        "id": id, "object": "chat.completion", "created": created, "model": req.model.clone().unwrap_or_else(|| s.model_name.clone()),
        "choices": out, "usage": total_usage(&usage, n),
    }))
    .into_response())
}

/// SGLang's `ErgoDetector.get_structural_tag` for a forced tool call, as
/// an llguidance Lark grammar. xgrammar's `TokenTriggeredTagsFormat` lets
/// the model write free text (any token but Ergo's special ids other than
/// the reasoning markers, the call opener, the closing id and EOS) until
/// it emits `<ctrl3>`; that starts a call, `{"name":<name>,"arguments":`,
/// a JSON value of the tool's `parameters` (when the tool is `strict`, any
/// object otherwise), `}` and `<ctrl4>`. `at_least_one` (any choice but
/// `"auto"`) needs a call before the end; `stop_after_first` (no
/// `parallel_tool_calls`) ends after the first. Here the end is the
/// closing id or EOS, so a stop token is only reachable once the calls
/// are done. Whitespace in the JSON is capped at four characters a run,
/// as `max_whitespace_cnt=4` does; unlike xgrammar's `any_order=True`,
/// llguidance keeps the schema's property order.
pub(crate) fn tool_call_grammar(
    tok: &ErgoTokenizer,
    tools: &[Value],
    named: Option<&str>,
    parallel: bool,
) -> String {
    let p = tok
        .control_protocol()
        .expect("checked: the tokenizer has CONTROL pieces");
    let allowed = [
        p.reasoning_open_id,
        p.function_open_id,
        p.close_id,
        tok.eos_token_id(),
    ];
    let mut excluded: Vec<u32> = tok
        .all_special_ids()
        .iter()
        .copied()
        .filter(|t| !allowed.contains(t))
        .collect();
    // The trigger and the stop tokens leave free text by their own rules.
    excluded.extend([p.function_open_id, p.close_id, tok.eos_token_id()]);
    excluded.sort_unstable();
    excluded.dedup();
    let ids = |v: &[u32]| v.iter().map(u32::to_string).collect::<Vec<_>>().join(",");
    let mut calls = Vec::new();
    for t in tools {
        let Some(name) = t.pointer("/function/name").and_then(Value::as_str) else {
            continue;
        };
        if named.is_some_and(|n| n != name) {
            continue;
        }
        let strict = t.pointer("/function/strict").and_then(Value::as_bool) == Some(true);
        let mut schema = match t.pointer("/function/parameters") {
            Some(s) if strict && !s.is_null() => s.clone(),
            _ => json!({"type": "object"}),
        };
        if let Some(o) = schema.as_object_mut() {
            // xgrammar's `max_whitespace_cnt=4`: at most four spaces, tabs
            // or newlines between tokens.
            o.insert(
                "x-guidance".into(),
                json!({"whitespace_pattern": "[ \\n\\t]{0,4}"}),
            );
        }
        // Python's `json.dumps(name, ensure_ascii=False)`, then the text
        // as a Lark string literal.
        let head = format!(
            "{{\"name\":{},\"arguments\":",
            serde_json::to_string(name).unwrap()
        );
        calls.push(format!(
            "<[{}]> {} %json {} \"}}\" <[{}]>",
            p.function_open_id,
            serde_json::to_string(&head).unwrap(),
            schema,
            p.function_close_id
        ));
    }
    let free = if excluded.is_empty() {
        "<[*]>*".to_string()
    } else {
        format!("<[^{}]>*", ids(&excluded))
    };
    let body = if parallel {
        "free call (free call)* free"
    } else {
        "free call"
    };
    format!(
        "start: {body} end\nfree: {free}\ncall: {}\nend: <[{}]> | <[{}]>\n",
        calls
            .iter()
            .map(|c| format!("({c})"))
            .collect::<Vec<_>>()
            .join(" | "),
        p.close_id,
        tok.eos_token_id()
    )
}
