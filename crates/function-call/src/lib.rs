//! Tool-call parsers: a port of SGLang's `srt/function_call` package.
//!
//! A model asked to call tools writes the calls in its own markup, such as
//! `<tool_call>{"name": ..., "arguments": ...}</tool_call>` for Qwen and
//! Hermes or `<｜tool▁call▁begin｜>...` for DeepSeek. A [`Format`] knows one
//! such markup; [`ToolCallParser`] feeds it streamed text and turns it into
//! content text plus tool-call deltas (name first, then argument text), as
//! the OpenAI streaming API sends them.
//!
//! Each format is written as a pure function from the text after the first
//! tool-call marker to a snapshot of the calls seen so far
//! ([`Format::parse`]). The parser diffs snapshots, so a format never keeps
//! streaming state of its own; that is the main difference from SGLang,
//! whose detectors each carry a hand-written incremental state machine.
//!
//! A few markups also frame the content text (channel headers, control
//! tokens, text between and after the calls); their formats read the whole
//! output instead ([`Format::parse_output`]) and return the content too.
//!
//! gpt-oss is the exception to snapshots: SGLang reads it through a
//! stateful Harmony parser whose streamed result depends on what each chunk
//! held, so its format streams through state of its own
//! ([`Format::streamer`]).

mod extra;
mod formats;
mod framed;
mod gpt_oss;
pub mod json;
mod pythonic;

use serde_json::Value;

pub use formats::{format_by_name, PARSER_NAMES};

/// A tool the request declared (`tools[i].function`).
#[derive(Debug, Clone, PartialEq)]
pub struct Tool {
    pub name: String,
    /// The JSON schema of the arguments (`{}` when none was given).
    pub parameters: Value,
}

impl Tool {
    /// Reads OpenAI's `tools` array: `[{"type": "function", "function":
    /// {"name", "description", "parameters"}}]`.
    pub fn from_openai(tools: &Value) -> Result<Vec<Tool>, String> {
        let arr = tools.as_array().ok_or("tools must be an array")?;
        arr.iter()
            .map(|t| {
                if t.get("type").and_then(Value::as_str).unwrap_or("function") != "function" {
                    return Err("only tools of type function are supported".to_string());
                }
                let f = t.get("function").ok_or("tools[].function is required")?;
                let name = f
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|n| !n.is_empty())
                    .ok_or("tools[].function.name is required")?;
                Ok(Tool {
                    name: name.to_string(),
                    parameters: f
                        .get("parameters")
                        .filter(|p| !p.is_null())
                        .cloned()
                        .unwrap_or_else(|| serde_json::json!({"type": "object", "properties": {}})),
                })
            })
            .collect()
    }

    /// The schema of one argument, if the tool declares it.
    pub fn param_schema(&self, name: &str) -> Option<&Value> {
        self.parameters.get("properties")?.get(name)
    }
}

/// One finished tool call.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub name: String,
    /// The arguments as JSON text.
    pub arguments: String,
}

/// What a format has seen of one call so far.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Snap {
    /// The function name, once it is whole.
    pub name: Option<String>,
    /// The argument JSON seen so far. Successive snapshots of one call must
    /// extend it (each is a prefix of the next).
    pub args: String,
    /// Whether the call is whole.
    pub complete: bool,
}

/// Where the tool-call section starts in the output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Start {
    /// The section starts at this byte.
    At(usize),
    /// No section yet, but the text from this byte on could still turn into
    /// a marker, so it is held back.
    Maybe(usize),
    /// No section.
    No,
}

/// How much of the output a [`Format::parse_output`] call sees.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Seen {
    /// The output so far, while it streams: text that may still turn into
    /// markup is held back.
    Streaming,
    /// The whole output, at the end of a stream.
    StreamEnd,
    /// The whole output, parsed in one go (SGLang's `detect_and_parse`,
    /// which for some models reads the text differently from streaming).
    Whole,
}

/// What a format that reads the whole output has seen: the content text
/// and the calls.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Output {
    /// The content so far. While streaming, successive outputs must extend
    /// it (each is a prefix of the next).
    pub content: String,
    pub calls: Vec<Snap>,
}

/// One model's tool-call markup.
pub trait Format: Send + Sync {
    /// Where the tool-call section starts in `text` (the output so far).
    fn find_start(&self, text: &str) -> Start;
    /// The calls in `section` (the text from the start on). `tools` gives
    /// argument types to formats whose arguments are not JSON.
    fn parse(&self, section: &str, tools: &[Tool]) -> Vec<Snap>;
    /// The content and calls of the whole output `text`, for formats whose
    /// markup frames the content too. `None` (the default) means the
    /// content is the text before [`Format::find_start`] and the calls come
    /// from [`Format::parse`]; such formats leave `parse` empty.
    fn parse_output(&self, _text: &str, _tools: &[Tool], _seen: Seen) -> Option<Output> {
        None
    }
    /// Whether calls to tools the request did not declare are kept (SGLang
    /// drops them, except for the models whose detector surfaces them).
    fn keeps_unknown_tools(&self) -> bool {
        false
    }
    /// A parser with state of its own for streaming, for formats whose
    /// SGLang detector carries state that the text so far does not give
    /// back (gpt-oss's Harmony parser, which reads each chunk against what
    /// it buffered). `None` (the default) means streaming goes through
    /// [`Format::parse_output`] or [`Format::parse`].
    fn streamer(&self) -> Option<Box<dyn FormatStream>> {
        None
    }
}

/// The streaming state of a format that keeps one (see
/// [`Format::streamer`]): the content text and whole calls each chunk
/// completes.
pub trait FormatStream: Send + Sync {
    /// Reads the next chunk.
    fn push(&mut self, chunk: &str, tools: &[Tool]) -> (String, Vec<ToolCall>);
    /// Ends the stream.
    fn finish(&mut self, tools: &[Tool]) -> (String, Vec<ToolCall>);
}

/// [`Start`] for formats that begin at any of `markers`.
pub(crate) fn find_markers(text: &str, markers: &[&str]) -> Start {
    if let Some(pos) = markers.iter().filter_map(|m| text.find(m)).min() {
        return Start::At(pos);
    }
    let mut hold = text.len();
    for m in markers {
        for k in (1..m.len().min(text.len() + 1)).rev() {
            if m.is_char_boundary(k) && text.ends_with(&m[..k]) {
                hold = hold.min(text.len() - k);
                break;
            }
        }
    }
    if hold < text.len() {
        Start::Maybe(hold)
    } else {
        Start::No
    }
}

/// [`Start`] for formats whose output must begin (after whitespace and the
/// optional `prefixes`) with `open`, such as `[` or `{`.
pub(crate) fn find_leading(text: &str, prefixes: &[&str], open: char) -> Start {
    let mut i = json::skip_ws(text, 0);
    for p in prefixes {
        if text[i..].starts_with(p) {
            i = json::skip_ws(text, i + p.len());
        } else if p.starts_with(&text[i..]) && i < text.len() {
            return Start::Maybe(0);
        }
    }
    match text[i..].chars().next() {
        None => Start::Maybe(0),
        Some(c) if c == open => Start::At(0),
        Some(_) => Start::No,
    }
}

/// A delta for one call, as a streaming chunk sends it.
#[derive(Debug, Clone, PartialEq)]
pub struct CallDelta {
    /// The call's position among this output's calls (OpenAI's `index`).
    pub index: usize,
    /// The name, on the call's first delta.
    pub name: Option<String>,
    /// New argument text.
    pub arguments: String,
}

/// What one piece of streamed text turns into.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Delta {
    pub normal_text: String,
    pub calls: Vec<CallDelta>,
}

#[derive(Debug, Default)]
struct Sent {
    index: Option<usize>,
    skip: bool,
    args: String,
}

/// Turns streamed output into content text and tool-call deltas.
pub struct ToolCallParser {
    format: Box<dyn Format>,
    tools: Vec<Tool>,
    text: String,
    section: Option<usize>,
    emitted: usize,
    sent: Vec<Sent>,
    next_index: usize,
    /// The content sent so far, for formats with [`Format::parse_output`].
    content: String,
    /// The format's own streaming state, if it keeps one.
    stream: Option<Box<dyn FormatStream>>,
}

impl ToolCallParser {
    pub fn new(format: Box<dyn Format>, tools: Vec<Tool>) -> Self {
        ToolCallParser {
            stream: format.streamer(),
            format,
            tools,
            text: String::new(),
            section: None,
            emitted: 0,
            sent: Vec::new(),
            next_index: 0,
            content: String::new(),
        }
    }

    /// Whether any call has been sent.
    pub fn has_calls(&self) -> bool {
        self.next_index > 0
    }

    fn known(&self, name: &str) -> bool {
        self.format.keeps_unknown_tools() || self.tools.iter().any(|t| t.name == name)
    }

    /// Feeds new output text.
    pub fn push(&mut self, new_text: &str) -> Delta {
        if let Some(s) = self.stream.as_mut() {
            let (normal, calls) = s.push(new_text, &self.tools);
            return self.whole_calls(normal, calls);
        }
        self.text.push_str(new_text);
        if let Some(o) = self
            .format
            .parse_output(&self.text, &self.tools, Seen::Streaming)
        {
            return self.apply_output(o);
        }
        let mut out = Delta::default();
        if self.section.is_none() {
            let upto = match self.format.find_start(&self.text) {
                Start::At(p) => {
                    self.section = Some(p);
                    p
                }
                Start::Maybe(p) => p,
                Start::No => self.text.len(),
            };
            if upto > self.emitted {
                out.normal_text = self.text[self.emitted..upto].to_string();
                self.emitted = upto;
            }
        }
        let Some(sec) = self.section else {
            return out;
        };
        let snaps = self.format.parse(&self.text[sec..], &self.tools);
        self.send_calls(&snaps, &mut out);
        out
    }

    /// A delta of content and whole calls from a [`FormatStream`], each
    /// call sent at once (name and all its arguments).
    fn whole_calls(&mut self, normal_text: String, calls: Vec<ToolCall>) -> Delta {
        let calls = calls
            .into_iter()
            .map(|c| {
                let index = self.next_index;
                self.next_index += 1;
                CallDelta {
                    index,
                    name: Some(c.name),
                    arguments: c.arguments,
                }
            })
            .collect();
        Delta { normal_text, calls }
    }

    /// The new content and call deltas of a whole-output parse.
    fn apply_output(&mut self, o: Output) -> Delta {
        let mut out = Delta::default();
        if o.content.len() > self.content.len() && o.content.starts_with(&self.content) {
            out.normal_text = o.content[self.content.len()..].to_string();
            self.content = o.content;
        }
        self.send_calls(&o.calls, &mut out);
        out
    }

    /// Adds the deltas of `snaps` (the calls seen so far) to `out`.
    fn send_calls(&mut self, snaps: &[Snap], out: &mut Delta) {
        for (i, snap) in snaps.iter().enumerate() {
            if i == self.sent.len() {
                self.sent.push(Sent::default());
            }
            let Some(name) = &snap.name else { continue };
            if self.sent[i].skip {
                continue;
            }
            let mut first = None;
            if self.sent[i].index.is_none() {
                if !self.known(name) {
                    self.sent[i].skip = true;
                    continue;
                }
                self.sent[i].index = Some(self.next_index);
                self.next_index += 1;
                first = Some(name.clone());
            }
            let st = &mut self.sent[i];
            let mut arguments = String::new();
            if snap.args.len() > st.args.len() && snap.args.starts_with(&st.args) {
                arguments = snap.args[st.args.len()..].to_string();
                st.args = snap.args.clone();
            }
            if first.is_some() || !arguments.is_empty() {
                out.calls.push(CallDelta {
                    index: st.index.unwrap_or(0),
                    name: first,
                    arguments,
                });
            }
        }
    }

    /// Ends the stream: text held back as a possible marker is content.
    pub fn finish(&mut self) -> Delta {
        if let Some(s) = self.stream.as_mut() {
            let (normal, calls) = s.finish(&self.tools);
            return self.whole_calls(normal, calls);
        }
        if let Some(o) = self
            .format
            .parse_output(&self.text, &self.tools, Seen::StreamEnd)
        {
            return self.apply_output(o);
        }
        let mut out = Delta::default();
        if self.section.is_none() && self.emitted < self.text.len() {
            out.normal_text = self.text[self.emitted..].to_string();
            self.emitted = self.text.len();
        }
        out
    }
}

/// Parses a whole output: the content before the first call (trimmed, as
/// SGLang does, when there are calls; the whole content for formats with
/// [`Format::parse_output`]) and the complete calls to declared tools. An output with a marker but no complete call keeps only the text
/// before the marker, as in SGLang.
pub fn parse_complete(format: &dyn Format, tools: &[Tool], text: &str) -> (String, Vec<ToolCall>) {
    let pos = match format.find_start(text) {
        Start::At(p) => p,
        _ => return (text.to_string(), Vec::new()),
    };
    let known = |name: &str| format.keeps_unknown_tools() || tools.iter().any(|t| t.name == name);
    if let Some(o) = format.parse_output(text, tools, Seen::Whole) {
        let calls = o
            .calls
            .into_iter()
            .filter(|s| s.complete)
            .filter_map(|s| {
                let name = s.name?;
                known(&name).then_some(ToolCall {
                    name,
                    arguments: s.args,
                })
            })
            .collect();
        return (o.content.trim().to_string(), calls);
    }
    let calls: Vec<ToolCall> = format
        .parse(&text[pos..], tools)
        .into_iter()
        .filter(|s| s.complete)
        .filter_map(|s| {
            let name = s.name?;
            known(&name).then_some(ToolCall {
                name,
                arguments: s.args,
            })
        })
        .collect();
    (text[..pos].trim().to_string(), calls)
}

/// The JSON-schema constraint SGLang uses for `tool_choice` `"required"` or
/// a named function: an array of `{"name", "parameters"}` objects.
pub fn required_schema(tools: &[Tool], named: Option<&str>, parallel: bool) -> Option<Value> {
    let item = |t: &Tool| {
        serde_json::json!({
            "type": "object",
            "properties": {
                "name": {"type": "string", "enum": [t.name]},
                "parameters": t.parameters,
            },
            "required": ["name", "parameters"],
            // Not in SGLang's schema; without it a constrained model may
            // add keys after the arguments and never close the object.
            "additionalProperties": false,
        })
    };
    let items = match named {
        Some(n) => item(tools.iter().find(|t| t.name == n)?),
        None if tools.is_empty() => return None,
        None => serde_json::json!({"anyOf": tools.iter().map(item).collect::<Vec<_>>()}),
    };
    let mut schema = serde_json::json!({"type": "array", "minItems": 1, "items": items});
    if !parallel {
        schema["maxItems"] = 1.into();
    }
    Some(schema)
}

#[cfg(test)]
mod tests;
