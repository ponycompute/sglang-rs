//! Markups that frame the content text as well as the calls, so the format
//! reads the whole output ([`Format::parse_output`]): Muse Glimmer's
//! channels, Inkling's control tokens and Beam's response template.
//!
//! Each is a port of the SGLang detector's own scan, run over the whole
//! output each time it grows. Special tokens are taken to arrive whole, as
//! they do from a tokenizer; where SGLang's result then depends on what one
//! streamed chunk held, the scan takes the chunk to end at the token.

use std::cmp::Reverse;

use serde_json::{Map, Number, Value};

use crate::formats::args_from_pairs;
use crate::pythonic::to_python_json;
use crate::{Format, Output, Seen, Snap, Start, Tool};

/// Python's `str.isspace`, which regex `\s` and `str.strip` follow.
fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Python's `\w` (a Unicode word character).
fn word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn py_strip(s: &str) -> &str {
    s.trim_matches(py_space)
}

/// Sets `key` in `pairs` as a Python dict assignment does: a key seen
/// before keeps its place and takes the new value.
fn set_pair(pairs: &mut Vec<(String, Value)>, key: String, value: Value) {
    match pairs.iter_mut().find(|(k, _)| *k == key) {
        Some(p) => p.1 = value,
        None => pairs.push((key, value)),
    }
}

/// The longest suffix of `text` (shorter than `max_len`) that is a proper
/// or whole prefix of one of `markers`: SGLang's `partial_marker_len`.
fn partial_marker_len(text: &str, markers: &[&str], max_len: usize) -> usize {
    for k in (1..=text.len().min(max_len - 1)).rev() {
        if !text.is_char_boundary(text.len() - k) {
            continue;
        }
        let tail = &text[text.len() - k..];
        if markers.iter().any(|m| m.starts_with(tail)) {
            return k;
        }
    }
    0
}

/// The shortest suffix of `text` that is a proper prefix of `token`:
/// SGLang's `_ends_with_partial_token`.
fn ends_with_partial(text: &str, token: &str) -> usize {
    for i in 1..(text.len() + 1).min(token.len()) {
        if text.is_char_boundary(text.len() - i) && token.starts_with(&text[text.len() - i..]) {
            return i;
        }
    }
    0
}

/// An XML-ish opening tag `<TAG ... name="N" ...>` at or after `from`,
/// matched as SGLang's `<TAG\b[^>]*?\bname="(?P<name>[^"]+)"[^>]*?>`:
/// `(start, name, end)`.
fn named_tag<'a>(text: &'a str, from: usize, tag: &str) -> Option<(usize, &'a str, usize)> {
    let mut search = from;
    while let Some(p) = text[search..].find(tag) {
        let start = search + p;
        search = start + 1;
        let after = start + tag.len();
        // `\b` after the tag name: the next character is not a word character.
        if text[after..].chars().next().is_some_and(word_char) {
            continue;
        }
        // `[^>]*?\bname="`: the first `name="` that ends a run without `>`.
        let mut i = after;
        while let Some(q) = text[i..].find("name=\"") {
            let at = i + q;
            if text[after..at].contains('>') {
                break;
            }
            i = at + 1;
            if text[..at].chars().next_back().is_some_and(word_char) {
                continue;
            }
            let name_start = at + "name=\"".len();
            let Some(nl) = text[name_start..].find('"') else {
                break;
            };
            if nl == 0 {
                continue;
            }
            let quote = name_start + nl;
            let Some(gt) = text[quote + 1..].find('>') else {
                break;
            };
            return Some((start, &text[name_start..quote], quote + 1 + gt + 1));
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Muse Glimmer

const MUSE_MESSAGE: &str = "<|message|>";
const MUSE_EOM: &str = "<|eom|>";
const MUSE_EOT: &str = "<|eot|>";
const MUSE_START: &str = "<|start|>";
const ATEM_CALLS_OPEN: &str = "<atem:function_calls>";
const ATEM_INVOKE: &str = "<atem:invoke";
const ATEM_INVOKE_CLOSE: &str = "</atem:invoke>";
const ATEM_PARAM: &str = "<atem:parameter";
const ATEM_PARAM_CLOSE: &str = "</atem:parameter>";
/// `MAX_MARKER`: the longest marker that can straddle two chunks.
const MUSE_MAX_MARKER: usize = ATEM_CALLS_OPEN.len();

/// Muse Glimmer (SGLang's `MuseGlimmerDetector`): channels
/// `<|start|>assistant to=RECIPIENT<|message|>BODY<|eom|>` (the first
/// header may come without `<|start|>`). A body sent to `user`, `self`,
/// `commentary` or no one is content; a body sent to any other recipient
/// holds ATEM calls,
/// `<atem:function_calls><atem:invoke name="f"><atem:parameter name="k">v</atem:parameter></atem:invoke></atem:function_calls>`,
/// with each value read as JSON when it is JSON. Headers, channel tokens
/// and other text in a tool channel are dropped.
pub struct Muse;

/// Whether the start of the output could still grow into a header:
/// SGLang's `could_start_header`.
fn could_start_header(text: &str) -> bool {
    let s = text.trim_start_matches(py_space);
    if s.is_empty() {
        return true;
    }
    let head: String = s.chars().take(3).collect();
    if !(s.starts_with("to=") || "to=".starts_with(head.as_str())) {
        return false;
    }
    if s.contains(MUSE_MESSAGE) {
        return true;
    }
    let rest = s.get(3..).unwrap_or("");
    let (recipient, marker) = match rest.find('<') {
        Some(a) => (&rest[..a], Some(&rest[a..])),
        None => (rest, None),
    };
    if recipient.chars().any(py_space) {
        return false;
    }
    marker.is_none_or(|m| MUSE_MESSAGE.starts_with(m))
}

/// The recipient a header names (`to=([^\s<]+)`), or `user`.
fn recipient(header: &str) -> String {
    let mut from = 0;
    while let Some(p) = header[from..].find("to=") {
        let start = from + p + 3;
        let name: String = header[start..]
            .chars()
            .take_while(|&c| !py_space(c) && c != '<')
            .collect();
        if !name.is_empty() {
            return name;
        }
        from = from + p + 1;
    }
    "user".to_string()
}

/// The registered name a call means: SGLang's `_normalize_name`, which
/// strips the chat template's `functions.` namespace.
fn normalize_name(emitted: &str, tools: &[Tool]) -> String {
    if tools.is_empty() || tools.iter().any(|t| t.name == emitted) || !emitted.contains('.') {
        return emitted.to_string();
    }
    let (head, tail) = emitted.split_once('.').unwrap_or((emitted, ""));
    if head == tail && tools.iter().any(|t| t.name == head) {
        return head.to_string();
    }
    let leaf = emitted.rsplit('.').next().unwrap_or(emitted);
    let mut matches = tools
        .iter()
        .filter(|t| t.name.rsplit('.').next() == Some(leaf));
    match (matches.next(), matches.next()) {
        (Some(t), None) => t.name.clone(),
        _ => emitted.to_string(),
    }
}

/// The parameters of an invoke's body, each value read as JSON when it is
/// JSON (`_decode_value`).
fn atem_params(body: &str) -> Vec<(String, Value)> {
    let mut pairs = Vec::new();
    let mut from = 0;
    while let Some((start, key, open_end)) = named_tag(body, from, ATEM_PARAM) {
        // `(?P<value>.*?)</atem:parameter>`: a tag without its close is
        // tried again one character later.
        let Some(c) = body[open_end..].find(ATEM_PARAM_CLOSE) else {
            from = start + 1;
            continue;
        };
        let raw = &body[open_end..open_end + c];
        let value = serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_string()));
        set_pair(&mut pairs, key.to_string(), value);
        from = open_end + c + ATEM_PARAM_CLOSE.len();
    }
    pairs
}

struct MuseScan<'a> {
    tools: &'a [Tool],
    out: Output,
    recipient: Option<String>,
    open_invoke: Option<String>,
}

impl MuseScan<'_> {
    /// `_consume_body`: how much of `chunk` was used.
    fn body(&mut self, chunk: &str, last: bool) -> usize {
        let tool_channel = self
            .recipient
            .as_deref()
            .is_some_and(|r| !matches!(r, "commentary" | "self" | "user"));
        if !tool_channel {
            self.out.content.push_str(chunk);
            return chunk.len();
        }
        let mut pos = 0;
        while pos < chunk.len() {
            let Some(name) = self.open_invoke.clone() else {
                match named_tag(chunk, pos, ATEM_INVOKE) {
                    Some((_, name, end)) => {
                        self.open_invoke = Some(name.to_string());
                        pos = end;
                        continue;
                    }
                    None => return if last { chunk.len() } else { pos },
                }
            };
            let Some(c) = chunk[pos..].find(ATEM_INVOKE_CLOSE) else {
                return if last { chunk.len() } else { pos };
            };
            let pairs = atem_params(&chunk[pos..pos + c]);
            self.out.calls.push(Snap {
                name: Some(normalize_name(&name, self.tools)),
                args: args_from_pairs(&pairs, true),
                complete: true,
            });
            self.open_invoke = None;
            pos += c + ATEM_INVOKE_CLOSE.len();
        }
        chunk.len()
    }
}

impl Format for Muse {
    fn find_start(&self, text: &str) -> Start {
        match [ATEM_INVOKE, ATEM_CALLS_OPEN]
            .iter()
            .filter_map(|m| text.find(m))
            .min()
        {
            Some(p) => Start::At(p),
            None => Start::No,
        }
    }
    fn parse(&self, _: &str, _: &[Tool]) -> Vec<Snap> {
        Vec::new()
    }
    fn parse_output(&self, text: &str, tools: &[Tool], seen: Seen) -> Option<Output> {
        let mut s = MuseScan {
            tools,
            out: Output::default(),
            recipient: None,
            open_invoke: None,
        };
        let mut in_body = false;
        let mut at_start = true;
        let mut b = 0;
        while b < text.len() {
            if !in_body {
                if !(at_start && could_start_header(&text[b..])) {
                    let buf = &text[b..];
                    let ws = buf.len() - buf.trim_start_matches(py_space).len();
                    let head: String = buf[ws..].chars().take(MUSE_START.chars().count()).collect();
                    if !MUSE_START.starts_with(head.as_str()) {
                        // Unframed prose: no header is coming.
                        in_body = true;
                        s.recipient = None;
                        at_start = false;
                        continue;
                    }
                    s.out.content.push_str(&buf[..ws]);
                    b += ws;
                    if head.len() < MUSE_START.len() {
                        break;
                    }
                }
                let Some(idx) = text[b..].find(MUSE_MESSAGE) else {
                    break;
                };
                s.recipient = Some(recipient(&text[b..b + idx]));
                b += idx + MUSE_MESSAGE.len();
                in_body = true;
                at_start = false;
                continue;
            }
            let end = [MUSE_EOM, MUSE_EOT]
                .iter()
                .filter_map(|t| text[b..].find(t).map(|i| (i, t.len())))
                .min();
            match end {
                None => {
                    let markers = [
                        MUSE_MESSAGE,
                        MUSE_EOM,
                        MUSE_EOT,
                        MUSE_START,
                        ATEM_CALLS_OPEN,
                        ATEM_INVOKE,
                    ];
                    let keep = partial_marker_len(&text[b..], &markers, MUSE_MAX_MARKER);
                    let chunk = &text[b..text.len() - keep];
                    if chunk.is_empty() {
                        break;
                    }
                    let used = s.body(chunk, false);
                    if used == 0 {
                        break;
                    }
                    b += used;
                }
                Some((i, len)) => {
                    s.body(&text[b..b + i], true);
                    b += i + len;
                    in_body = false;
                    s.recipient = None;
                    s.open_invoke = None;
                }
            }
        }
        // `finish`: a body cut off is read to its end; a header cut off is
        // content.
        if seen != Seen::Streaming && b < text.len() {
            if in_body {
                s.body(&text[b..], true);
            } else {
                s.out.content.push_str(&text[b..]);
            }
        }
        Some(s.out)
    }
}

// ---------------------------------------------------------------------------
// Inkling

const INK_MESSAGE_MODEL: &str = "<|message_model|>";
const INK_TOOL_JSON: &str = "<|content_invoke_tool_json|>";
const INK_TOOL_TEXT: &str = "<|content_invoke_tool_text|>";
const INK_END: &str = "<|end_message|>";
/// `INKLING_CONTROL_TOKENS`: every framing token, removed from content.
const INK_CONTROL: &[&str] = &[
    "<|endoftext|>",
    "<|message_user|>",
    INK_MESSAGE_MODEL,
    "<|message_system|>",
    "<|message_tool|>",
    "<|content_text|>",
    "<|content_image|>",
    "<|content_model_end_sampling|>",
    "<|content_thinking|>",
    INK_END,
    "<|content_audio_input|>",
    "<|content_tool_error|>",
    "<|content_xml|>",
    "<|audio_end|>",
    INK_TOOL_JSON,
    INK_TOOL_TEXT,
    "<|content_invoke_tool|>",
    "<|model_trigger_generation|>",
];

/// Inkling and Inkling 2 (SGLang's `InklingDetector`):
/// `<|message_model|>NAME<|content_invoke_tool_json|>{"name": ..., "args": {...}}<|end_message|>`,
/// or a raw-text call `<|content_invoke_tool_text|>TEXT<|end_message|>`
/// (sent with an empty name and `{"text": TEXT}`). Control tokens are
/// removed from the content, calls to undeclared tools are kept, and a
/// call whose JSON does not parse ends the parse: the one call that can be
/// read from the last JSON marker is kept and the rest is content.
pub struct Inkling;

fn ink_clean(text: &str) -> String {
    let mut s = text.to_string();
    for t in INK_CONTROL {
        if s.contains(t) {
            s = s.replace(t, "");
        }
    }
    s
}

/// The first tool marker at or after `from`: `(position, marker, is_json)`.
fn ink_marker(text: &str, from: usize) -> Option<(usize, &'static str, bool)> {
    let json = text[from..].find(INK_TOOL_JSON).map(|p| from + p);
    let raw = text[from..].find(INK_TOOL_TEXT).map(|p| from + p);
    match (json, raw) {
        (None, None) => None,
        (Some(j), Some(t)) if t < j => Some((t, INK_TOOL_TEXT, false)),
        (Some(j), _) => Some((j, INK_TOOL_JSON, true)),
        (None, Some(t)) => Some((t, INK_TOOL_TEXT, false)),
    }
}

/// Where a trailing `<|message_model|>` header that holds no control token
/// yet starts (a tool-call header that may still be forming).
fn ink_pending_header(text: &str) -> Option<usize> {
    let p = text.rfind(INK_MESSAGE_MODEL)?;
    let header = &text[p + INK_MESSAGE_MODEL.len()..];
    (!INK_CONTROL.iter().any(|t| header.contains(t))).then_some(p)
}

/// `text` without a trailing tool-call header.
fn ink_prefix(text: &str) -> &str {
    &text[..ink_pending_header(text).unwrap_or(text.len())]
}

/// A call from a `{"name": str, "args": {...}}` payload.
fn ink_call(payload: &Value) -> Option<Snap> {
    let name = payload.get("name")?.as_str()?;
    let args = payload.get("args").filter(|a| a.is_object())?;
    Some(Snap {
        name: Some(name.to_string()),
        args: to_python_json(args),
        complete: true,
    })
}

/// A strictly framed JSON call (`_canonical_json_call`).
fn ink_canonical(body: &str) -> Option<Snap> {
    let payload: Value = serde_json::from_str(py_strip(body)).ok()?;
    ink_call(&payload)
}

/// A raw-text call (`_text_tool_call`).
fn ink_text_call(body: &str) -> Snap {
    let mut m = Map::new();
    m.insert("text".into(), Value::String(ink_clean(body)));
    Snap {
        name: Some(String::new()),
        args: to_python_json(&Value::Object(m)),
        complete: true,
    }
}

/// The one call read from the last JSON marker through the next end token
/// or the end of `text` (`_recover_last_json_call`).
fn ink_recover(text: &str) -> Option<Snap> {
    let last = text.rfind(INK_TOOL_JSON)?;
    let body = &text[last + INK_TOOL_JSON.len()..];
    let body = &body[..body.find(INK_END).unwrap_or(body.len())];
    let payload: Value = serde_json::from_str(py_strip(&ink_clean(body))).ok()?;
    let named = payload
        .get("name")
        .and_then(Value::as_str)
        .is_some_and(|n| !n.is_empty());
    named.then(|| ink_call(&payload)).flatten()
}

impl Inkling {
    /// `detect_and_parse` on a text with a tool marker.
    fn whole(text: &str) -> Output {
        let mut content = String::new();
        let mut calls = Vec::new();
        let mut pos = 0;
        let mut framed = true;
        while pos < text.len() {
            let Some((mp, marker, json)) = ink_marker(text, pos) else {
                content.push_str(&text[pos..]);
                break;
            };
            content.push_str(ink_prefix(&text[pos..mp]));
            let body_start = mp + marker.len();
            let Some(e) = text[body_start..].find(INK_END) else {
                framed = false;
                break;
            };
            let body = &text[body_start..body_start + e];
            let call = if json {
                ink_canonical(body)
            } else {
                Some(ink_text_call(body))
            };
            let Some(call) = call else {
                framed = false;
                break;
            };
            calls.push(call);
            pos = body_start + e + INK_END.len();
        }
        if framed {
            return Output {
                content: ink_clean(&content),
                calls,
            };
        }
        match ink_recover(text) {
            Some(call) => Output {
                content: String::new(),
                calls: vec![call],
            },
            None => Output {
                content: ink_clean(text),
                calls: Vec::new(),
            },
        }
    }

    /// `parse_streaming_increment` over the output so far.
    fn stream(text: &str, end: bool) -> Output {
        let mut out = Output::default();
        let mut b = 0;
        loop {
            if b >= text.len() {
                return out;
            }
            let buf = &text[b..];
            let Some((mp, marker, json)) = ink_marker(buf, 0) else {
                // Hold back a header that may still turn into a call, or a
                // control token cut off.
                let mut hold = ink_pending_header(buf).unwrap_or(buf.len());
                if hold == buf.len() {
                    let partial = INK_CONTROL
                        .iter()
                        .map(|t| ends_with_partial(buf, t))
                        .max()
                        .unwrap_or(0);
                    hold = buf.len() - partial;
                }
                if end {
                    hold = buf.len();
                }
                out.content.push_str(&ink_clean(&buf[..hold]));
                return out;
            };
            out.content.push_str(&ink_clean(ink_prefix(&buf[..mp])));
            let body_start = mp + marker.len();
            // A call stays whole until its end token.
            let Some(e) = buf[body_start..].find(INK_END) else {
                return out;
            };
            let body = &buf[body_start..body_start + e];
            let close = body_start + e + INK_END.len();
            let call = if json {
                ink_canonical(body)
            } else {
                Some(ink_text_call(body))
            };
            match call {
                Some(call) => {
                    out.calls.push(call);
                    b += close;
                }
                None => {
                    // The call does not frame: one call is recovered from
                    // what the stream held (from the marker to its end
                    // token), and the rest of the output is content.
                    let held = &buf[mp..close];
                    match ink_recover(held) {
                        Some(call) => out.calls.push(call),
                        None => out.content.push_str(&ink_clean(held)),
                    }
                    let rest = &buf[close..];
                    let partial = if end {
                        0
                    } else {
                        INK_CONTROL
                            .iter()
                            .map(|t| ends_with_partial(rest, t))
                            .max()
                            .unwrap_or(0)
                    };
                    out.content
                        .push_str(&ink_clean(&rest[..rest.len() - partial]));
                    return out;
                }
            }
        }
    }
}

impl Format for Inkling {
    fn find_start(&self, text: &str) -> Start {
        match ink_marker(text, 0) {
            Some((p, _, _)) => Start::At(p),
            None => Start::No,
        }
    }
    fn parse(&self, _: &str, _: &[Tool]) -> Vec<Snap> {
        Vec::new()
    }
    fn parse_output(&self, text: &str, _: &[Tool], seen: Seen) -> Option<Output> {
        Some(match seen {
            Seen::Whole => Inkling::whole(text),
            Seen::Streaming => Inkling::stream(text, false),
            Seen::StreamEnd => Inkling::stream(text, true),
        })
    }
    fn keeps_unknown_tools(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// Beam

const BEAM_OPEN: &str = " to=";
const BEAM_OPEN_TAIL: &str = "<|channel|>analysis <|constrain|>xml<|message|>";
const BEAM_CLOSERS: [&str; 2] = ["<|end|><|start|>assistant", "<|call|>"];
/// The message start anchor, which ends the first closer.
const BEAM_ANCHOR: &str = "<|start|>assistant";
const RFL_PARAM: &str = "<rfl:parameter name=\"";
const RFL_PARAM_CLOSE: &str = "</rfl:parameter>";

/// Beam (SGLang's `BeamDetector`, a `ResponseTemplateToolDetector` with
/// Beam's built-in template): each call is
/// ` to=NAME<|channel|>analysis <|constrain|>xml<|message|>` then
/// `<rfl:parameter name="k">\nVALUE\n</rfl:parameter>` tags, closed by
/// `<|end|><|start|>assistant` or `<|call|>`. Everything outside the calls
/// is content. Values are text, cast to the type the tool's schema gives.
/// A call is sent once it is closed; one that the output cuts off is
/// dropped, unless only the `<|start|>assistant` of its closer is missing.
pub struct Beam;

enum BeamOpen<'a> {
    /// A whole opener: `(start, name, end)`.
    Whole(usize, &'a str, usize),
    /// The output ends inside an opener that starts here.
    Partial(usize),
}

/// The first opener at or after `from`; with `last`, only whole ones.
fn beam_open(text: &str, from: usize, last: bool) -> Option<BeamOpen<'_>> {
    let mut search = from;
    while let Some(p) = text[search..].find(BEAM_OPEN) {
        let start = search + p;
        search = start + 1;
        let rest = &text[start + BEAM_OPEN.len()..];
        let name_len = rest
            .char_indices()
            .find(|&(_, c)| py_space(c) || c == '<')
            .map_or(rest.len(), |(i, _)| i);
        if name_len == rest.len() {
            if last {
                continue;
            }
            return Some(BeamOpen::Partial(start));
        }
        if name_len == 0 {
            continue;
        }
        let tail = &rest[name_len..];
        if tail.starts_with(BEAM_OPEN_TAIL) {
            let end = start + BEAM_OPEN.len() + name_len + BEAM_OPEN_TAIL.len();
            return Some(BeamOpen::Whole(start, &rest[..name_len], end));
        }
        if !last && BEAM_OPEN_TAIL.starts_with(tail) {
            return Some(BeamOpen::Partial(start));
        }
    }
    if last {
        return None;
    }
    // The output ends in a piece of ` to=`.
    (text.len().saturating_sub(BEAM_OPEN.len() - 1).max(from)..text.len())
        .find(|&i| text.is_char_boundary(i) && BEAM_OPEN.starts_with(&text[i..]))
        .map(BeamOpen::Partial)
}

/// The parameter tags of a call's body, as
/// `<rfl:parameter name="(?P<key>[^"]+)">\n(?P<value>.*?)\n(?:</rfl:parameter>|(?=<rfl:parameter name="))`.
fn rfl_params(body: &str) -> Vec<(String, String)> {
    let mut pairs: Vec<(String, String)> = Vec::new();
    let mut from = 0;
    while let Some(p) = body[from..].find(RFL_PARAM) {
        let start = from + p;
        from = start + 1;
        let key_start = start + RFL_PARAM.len();
        let Some(kl) = body[key_start..].find('"') else {
            continue;
        };
        if kl == 0 || !body[key_start + kl..].starts_with("\">\n") {
            continue;
        }
        let value_start = key_start + kl + 3;
        let mut v = value_start;
        let found = loop {
            let Some(n) = body[v..].find('\n') else {
                break None;
            };
            let nl = v + n;
            let after = &body[nl + 1..];
            if after.starts_with(RFL_PARAM_CLOSE) {
                break Some((nl, nl + 1 + RFL_PARAM_CLOSE.len()));
            }
            if after.starts_with(RFL_PARAM) {
                break Some((nl, nl + 1));
            }
            v = nl + 1;
        };
        let Some((value_end, end)) = found else {
            continue;
        };
        let key = body[key_start..key_start + kl].to_string();
        let value = body[value_start..value_end].to_string();
        match pairs.iter_mut().find(|(k, _)| *k == key) {
            Some(p) => p.1 = value,
            None => pairs.push((key, value)),
        }
        from = end;
    }
    pairs
}

const JSON_TYPES: [&str; 7] = [
    "string", "number", "integer", "boolean", "array", "object", "null",
];

/// The JSON type of a value, as Python's `type()` of `json.loads` gives it.
fn json_kinds(v: &Value) -> &'static [&'static str] {
    match v {
        Value::Bool(_) => &["boolean"],
        Value::Number(n) if n.is_i64() || n.is_u64() => &["integer", "number"],
        Value::Number(_) => &["number"],
        Value::Null => &["null"],
        Value::Object(_) => &["object"],
        Value::Array(_) => &["array"],
        Value::String(_) => &["string"],
    }
}

fn value_kind(v: &Value) -> &'static str {
    match v {
        Value::Number(n) if n.is_i64() || n.is_u64() => "integer",
        other => json_kinds(other)[0],
    }
}

/// The types a schema without `type`, `anyOf` or `oneOf` admits, inferred
/// from its other keywords (`typed_parameters`); `None` when any type fits.
fn inferred_types(schema: &Map<String, Value>) -> Option<Vec<&'static str>> {
    let has = |keys: &[&str]| keys.iter().any(|k| schema.contains_key(*k));
    let types: Vec<&'static str> = if let Some(c) = schema.get("const") {
        vec![value_kind(c)]
    } else if let Some(Value::Array(e)) = schema.get("enum") {
        JSON_TYPES
            .into_iter()
            .filter(|t| e.iter().any(|v| value_kind(v) == *t))
            .collect()
    } else if has(&[
        "additionalProperties",
        "dependentRequired",
        "dependentSchemas",
        "maxProperties",
        "minProperties",
        "patternProperties",
        "properties",
        "propertyNames",
        "required",
    ]) {
        vec!["object"]
    } else if has(&[
        "contains",
        "items",
        "maxContains",
        "maxItems",
        "minContains",
        "minItems",
        "prefixItems",
        "uniqueItems",
    ]) {
        vec!["array"]
    } else if has(&["format", "maxLength", "minLength", "pattern"]) {
        vec!["string"]
    } else if has(&[
        "exclusiveMaximum",
        "exclusiveMinimum",
        "maximum",
        "minimum",
        "multipleOf",
    ]) {
        vec!["number"]
    } else {
        return None;
    };
    (!types.is_empty()).then_some(types)
}

/// The types an argument's schema declares (`_schema_types`), after the
/// inference of `typed_parameters`.
fn schema_types(schema: &Value) -> Vec<String> {
    let Some(obj) = schema.as_object() else {
        return Vec::new();
    };
    let mut types: Vec<String> = Vec::new();
    match obj.get("type") {
        Some(Value::String(t)) => types.push(t.clone()),
        Some(Value::Array(ts)) => {
            types.extend(ts.iter().filter_map(Value::as_str).map(String::from))
        }
        _ => {}
    }
    for union in ["anyOf", "oneOf"] {
        if let Some(Value::Array(choices)) = obj.get(union) {
            for c in choices {
                types.extend(schema_types(c));
            }
        }
    }
    if !["type", "anyOf", "oneOf"]
        .iter()
        .any(|k| obj.contains_key(*k))
    {
        if let Some(inferred) = inferred_types(obj) {
            types.extend(inferred.into_iter().map(String::from));
        }
    }
    let nullable = obj.get("nullable").is_some_and(|n| match n {
        Value::Bool(b) => *b,
        Value::Null => false,
        Value::Number(x) => x.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    });
    if nullable && !types.iter().any(|t| t == "null") {
        types.push("null".into());
    }
    types
}

/// Python's `int(text)`: an optionally signed run of digits, which may
/// have leading zeros, single underscores between digits and whitespace
/// around it.
fn py_int(text: &str) -> Option<Value> {
    let t = py_strip(text);
    let (neg, digits) = match t.as_bytes().first() {
        Some(b'-') => (true, &t[1..]),
        Some(b'+') => (false, &t[1..]),
        _ => (false, t),
    };
    if digits.is_empty()
        || digits.starts_with('_')
        || digits.ends_with('_')
        || digits.contains("__")
        || !digits.chars().all(|c| c.is_ascii_digit() || c == '_')
    {
        return None;
    }
    let d = digits.replace('_', "");
    let d = d.trim_start_matches('0');
    let d = if d.is_empty() { "0" } else { d };
    let sign = if neg && d != "0" { "-" } else { "" };
    serde_json::from_str::<Number>(&format!("{sign}{d}"))
        .ok()
        .map(Value::Number)
}

/// Python's `float(text)`.
fn py_float(text: &str) -> Option<f64> {
    let t = py_strip(text);
    if t.contains("__") || t.starts_with('_') || t.ends_with('_') {
        return None;
    }
    t.replace('_', "").parse::<f64>().ok()
}

fn whole_number(f: f64) -> Value {
    if f.abs() < 9.0e18 {
        Value::from(f as i64)
    } else {
        Number::from_f64(f).map_or(Value::Null, Value::Number)
    }
}

/// An argument's text cast to the types its schema declares (`_coerce`);
/// the text itself when no cast applies.
fn coerce(raw: &str, types: &[String]) -> Value {
    let keep = || Value::String(raw.to_string());
    let mut types: Vec<&str> = types.iter().map(String::as_str).collect();
    if types.contains(&"string") && types.iter().any(|t| *t != "string") {
        // Only text that is exactly the JSON of another declared type is cast.
        let Ok(decoded) = serde_json::from_str::<Value>(raw) else {
            return keep();
        };
        if raw != py_strip(raw) {
            return keep();
        }
        let kinds = json_kinds(&decoded);
        types.retain(|t| kinds.contains(t));
    }
    for t in types {
        match t {
            "integer" => {
                if let Some(v) = py_int(raw) {
                    return v;
                }
                match py_float(raw) {
                    Some(f) if f.is_finite() && f.fract() == 0.0 => return whole_number(f),
                    _ => continue,
                }
            }
            "number" => {
                if let Some(v) = py_int(raw) {
                    return v;
                }
                let Some(f) = py_float(raw).filter(|f| f.is_finite()) else {
                    continue;
                };
                if f.fract() == 0.0 && !raw.contains('.') {
                    return whole_number(f);
                }
                return Number::from_f64(f).map_or_else(keep, Value::Number);
            }
            "boolean" => match py_strip(raw).to_lowercase().as_str() {
                "true" | "1" => return Value::Bool(true),
                "false" | "0" => return Value::Bool(false),
                _ => {}
            },
            "null" if matches!(py_strip(raw), "null" | "None") => return Value::Null,
            "object" | "array" => {
                if let Ok(v) = serde_json::from_str::<Value>(raw) {
                    if v.is_object() == (t == "object") && (v.is_object() || v.is_array()) {
                        return v;
                    }
                }
            }
            _ => {}
        }
    }
    keep()
}

/// The arguments of one Beam call: its tags, cast by the tool's schema.
fn beam_args(name: &str, body: &str, tools: &[Tool]) -> String {
    let tool = tools.iter().find(|t| t.name == name);
    let pairs: Vec<(String, Value)> = rfl_params(body)
        .into_iter()
        .map(|(k, raw)| {
            let types = tool
                .and_then(|t| t.param_schema(&k))
                .map(schema_types)
                .unwrap_or_default();
            let v = if types.is_empty() {
                Value::String(raw)
            } else {
                coerce(&raw, &types)
            };
            (k, v)
        })
        .collect();
    args_from_pairs(&pairs, true)
}

/// The first closer at or after `from`: `(start, end)`.
fn beam_closer(text: &str, from: usize) -> Option<(usize, usize)> {
    BEAM_CLOSERS
        .iter()
        .filter_map(|c| text[from..].find(c).map(|p| (from + p, Reverse(c.len()))))
        .min()
        .map(|(p, Reverse(len))| (p, p + len))
}

/// Where the first closer starts in the body of a call that the output
/// cut off, when only its `<|start|>assistant` part is missing (SGLang's
/// `_closer_rest`, which completes it at the end of the output).
fn beam_cut_closer(body: &str) -> Option<usize> {
    let closer = BEAM_CLOSERS[0];
    (closer.len() - BEAM_ANCHOR.len()..closer.len())
        .rev()
        .find(|&cut| body.ends_with(&closer[..cut]))
        .map(|cut| body.len() - cut)
}

impl Format for Beam {
    fn find_start(&self, text: &str) -> Start {
        match beam_open(text, 0, true) {
            Some(BeamOpen::Whole(p, _, _)) => Start::At(p),
            _ => Start::No,
        }
    }
    fn parse(&self, _: &str, _: &[Tool]) -> Vec<Snap> {
        Vec::new()
    }
    fn parse_output(&self, text: &str, tools: &[Tool], seen: Seen) -> Option<Output> {
        let last = seen != Seen::Streaming;
        let mut out = Output::default();
        let mut pos = 0;
        loop {
            let (start, name, body_start) = match beam_open(text, pos, last) {
                None => {
                    out.content.push_str(&text[pos..]);
                    break;
                }
                Some(BeamOpen::Partial(start)) => {
                    out.content.push_str(&text[pos..start]);
                    break;
                }
                Some(BeamOpen::Whole(start, name, end)) => (start, name, end),
            };
            out.content.push_str(&text[pos..start]);
            if !last && body_start == text.len() {
                // An opener at the very end may still grow.
                break;
            }
            match beam_closer(text, body_start) {
                Some((c, end)) => {
                    out.calls.push(Snap {
                        name: Some(name.to_string()),
                        args: beam_args(name, &text[body_start..c], tools),
                        complete: true,
                    });
                    pos = end;
                }
                None => {
                    let body = &text[body_start..];
                    if let Some(c) = beam_cut_closer(body).filter(|_| last) {
                        out.calls.push(Snap {
                            name: Some(name.to_string()),
                            args: beam_args(name, &body[..c], tools),
                            complete: true,
                        });
                    } else {
                        // The name is sent when the call opens; the
                        // arguments only once it closes.
                        out.calls.push(Snap {
                            name: Some(name.to_string()),
                            ..Snap::default()
                        });
                    }
                    break;
                }
            }
        }
        Some(out)
    }
}

/// The formats in this module by `--tool-call-parser` name.
pub(crate) fn framed_format(name: &str) -> Option<Box<dyn Format>> {
    Some(match name {
        "muse" => Box::new(Muse),
        "inkling" | "inkling2" => Box::new(Inkling),
        "beam" => Box::new(Beam),
        _ => return None,
    })
}
