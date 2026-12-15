//! gpt-oss (SGLang's `GptOssDetector` in `function_call/gpt_oss_detector.py`):
//! calls are Harmony blocks read through the reasoning crate's
//! [`HarmonyParser`],
//!
//! ```text
//! <|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{"city": "Paris"}<|call|>
//! ```
//!
//! Each block ended by `<|call|>` whose header names `to=NAMESPACE.NAME`
//! followed by `<|constrain|>json<|message|>` is a call to `NAME` with the
//! JSON after the message token; a call to an undeclared tool or with
//! arguments that are not JSON is dropped (SGLang keeps unknown tools only
//! under `SGLANG_FORWARD_UNKNOWN_TOOLS`, off by default, which this port
//! does not read). Calls are sent whole, once their block ends.
//!
//! A whole output is parsed only if it holds
//! `<|start|>assistant<|channel|>commentary`; its content is the normal
//! events joined by spaces. Streaming follows the detector's own
//! `parse_streaming_increment`, stepped as `parse_streaming_segments` does,
//! and keeps its state across chunks: SGLang's result depends on what each
//! chunk held, so it cannot be rebuilt from the text alone.

use serde_json::Value;
use sglang_reasoning::harmony::{py_space, py_strip, Event, EventKind, HarmonyParser};

use crate::pythonic::to_python_json;
use crate::{Format, FormatStream, Output, Seen, Snap, Start, Tool, ToolCall};

/// The detector's `bot_token`.
const BOT: &str = "<|start|>assistant<|channel|>commentary";
const ARGS_OPEN: &str = "<|constrain|>json<|message|>";
const CALL: &str = "<|call|>";
/// The markers whose presence keeps buffered text from passing through.
const MARKERS: [&str; 8] = [
    "<|start|>",
    "<|channel|>",
    "<|message|>",
    "<|constrain|>",
    "<|end|>",
    "<|call|>",
    "<|return|>",
    "assistantfinal",
];
/// `parse_streaming_segments`' `_MAX_STEPS_PER_CHUNK`.
const MAX_STEPS: usize = 1024;

pub struct GptOss;

/// `tool_extract_pattern`
/// (`to=([a-zA-Z_][a-zA-Z0-9_.-]*)\s*<\|constrain\|>json<\|message\|>(.*?)(?:<\|call\|>|$)`)
/// searched in `content`: the full function name and the argument text.
fn extract_pattern(content: &str) -> Option<(&str, &str)> {
    let mut from = 0;
    while let Some(r) = content[from..].find("to=") {
        let at = from + r;
        from = at + 1;
        let name_start = at + 3;
        let bytes = content.as_bytes();
        if !bytes
            .get(name_start)
            .is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_')
        {
            continue;
        }
        let mut name_end = name_start + 1;
        while bytes
            .get(name_end)
            .is_some_and(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
        {
            name_end += 1;
        }
        let after_ws = content[name_end..]
            .find(|c: char| !py_space(c))
            .map_or(content.len(), |i| name_end + i);
        if !content[after_ws..].starts_with(ARGS_OPEN) {
            continue;
        }
        let args_start = after_ws + ARGS_OPEN.len();
        // The lazy body ends at the first <|call|>, or at `$`: the end, or
        // just before a final newline.
        let mut args_end = content[args_start..]
            .find(CALL)
            .map_or(content.len(), |i| args_start + i);
        if content.ends_with('\n') && content.len() > args_start {
            args_end = args_end.min(content.len() - 1);
        }
        return Some((
            &content[name_start..name_end],
            &content[args_start..args_end],
        ));
    }
    None
}

/// `_extract_tool_call_from_event`: the call in a tool-call event, if it
/// names a declared tool and its arguments are JSON.
fn extract_call(content: &str, tools: &[Tool]) -> Option<ToolCall> {
    let (full_name, json) = extract_pattern(content)?;
    let name = full_name.rsplit('.').next().unwrap_or(full_name);
    if !tools.iter().any(|t| t.name == name) {
        return None;
    }
    let args: Value = if py_strip(json).is_empty() {
        Value::Object(Default::default())
    } else {
        serde_json::from_str(json).ok()?
    };
    Some(ToolCall {
        name: name.to_string(),
        arguments: to_python_json(&args),
    })
}

fn event_calls<'a>(events: &'a [Event], tools: &'a [Tool]) -> impl Iterator<Item = ToolCall> + 'a {
    events
        .iter()
        .filter(|e| e.kind == EventKind::ToolCall)
        .filter_map(|e| extract_call(e.raw_or_content(), tools))
}

fn normal_text(events: &[Event]) -> String {
    events
        .iter()
        .filter(|e| e.kind == EventKind::Normal)
        .map(|e| e.content.as_str())
        .collect()
}

impl Format for GptOss {
    fn find_start(&self, text: &str) -> Start {
        text.find(BOT).map_or(Start::No, Start::At)
    }

    fn parse(&self, _section: &str, _tools: &[Tool]) -> Vec<Snap> {
        Vec::new()
    }

    /// `detect_and_parse` (streaming goes through [`Format::streamer`]).
    fn parse_output(&self, text: &str, tools: &[Tool], _seen: Seen) -> Option<Output> {
        if !text.contains(BOT) {
            return Some(Output {
                content: text.to_string(),
                calls: Vec::new(),
            });
        }
        let mut harmony = HarmonyParser::new();
        let mut events = harmony.parse(text);
        events.extend(harmony.parse(""));
        let calls = event_calls(&events, tools)
            .map(|c| Snap {
                name: Some(c.name),
                args: c.arguments,
                complete: true,
            })
            .collect();
        let normal: Vec<&str> = events
            .iter()
            .filter(|e| e.kind == EventKind::Normal)
            .map(|e| e.content.as_str())
            .collect();
        Some(Output {
            content: py_strip(&normal.join(" ")).to_string(),
            calls,
        })
    }

    fn streamer(&self) -> Option<Box<dyn FormatStream>> {
        Some(Box::new(GptOssStream::default()))
    }
}

/// The detector's streaming state: its own `_buffer` and the Harmony
/// parser's.
#[derive(Default)]
struct GptOssStream {
    harmony: HarmonyParser,
    buffer: String,
}

impl GptOssStream {
    /// `parse_streaming_increment`. The detector's `current_tool_name_sent`
    /// is never true, so it is left out.
    fn step(&mut self, new_text: &str, tools: &[Tool]) -> (String, Vec<ToolCall>) {
        self.buffer.push_str(new_text);
        let events = self.harmony.parse(new_text);

        // Plain text with no Harmony markers passes through.
        if events.is_empty() && !MARKERS.iter().any(|m| self.buffer.contains(m)) {
            return (std::mem::take(&mut self.buffer), Vec::new());
        }

        if !self.buffer.contains("<|channel|>commentary to=") {
            // No tool call in sight: send the normal text (a call block
            // that does not show `commentary to=` here is dropped).
            let normal = normal_text(&events);
            if !normal.is_empty() || !events.is_empty() {
                self.buffer.clear();
                return (normal, Vec::new());
            }
            return (String::new(), Vec::new());
        }

        if events.is_empty() {
            return (String::new(), Vec::new());
        }
        let mut normal = String::new();
        let mut calls = Vec::new();
        for e in &events {
            match e.kind {
                EventKind::ToolCall => calls.extend(extract_call(e.raw_or_content(), tools)),
                EventKind::Normal => normal.push_str(&e.content),
                EventKind::Reasoning => {}
            }
        }
        self.buffer.clear();
        (normal, calls)
    }
}

impl FormatStream for GptOssStream {
    /// `FunctionCallParser.parse_stream_chunk`: steps until a step makes no
    /// progress (`parse_streaming_segments`). With no tools declared the
    /// text passes through, as SGLang's `FunctionCallParser` does.
    fn push(&mut self, chunk: &str, tools: &[Tool]) -> (String, Vec<ToolCall>) {
        if tools.is_empty() {
            return (chunk.to_string(), Vec::new());
        }
        let mut normal = String::new();
        let mut calls = Vec::new();
        for i in 0..MAX_STEPS {
            let text = if i == 0 { chunk } else { "" };
            let held = format!("{}{text}", self.buffer);
            let (n, c) = self.step(text, tools);
            if c.is_empty() && self.buffer == held && (text.is_empty() || n.is_empty()) {
                break;
            }
            normal.push_str(&n);
            calls.extend(c);
        }
        (normal, calls)
    }

    /// The base detector's `finish`: nothing is flushed.
    fn finish(&mut self, _tools: &[Tool]) -> (String, Vec<ToolCall>) {
        (String::new(), Vec::new())
    }
}
