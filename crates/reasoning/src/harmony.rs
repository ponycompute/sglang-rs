//! The Harmony format of gpt-oss: a port of SGLang's `HarmonyParser`
//! (`srt/parser/harmony_parser.py`), which both the `gpt-oss` reasoning
//! parser (SGLang's `GptOssDetector` in `reasoning_parser.py`) and the
//! `gpt-oss` tool-call parser (`function_call/gpt_oss_detector.py`) read
//! the output through.
//!
//! The model writes channels:
//!
//! ```text
//! <|channel|>analysis<|message|>reasoning<|end|>
//! <|start|>assistant<|channel|>commentary to=functions.f <|constrain|>json<|message|>{...}<|call|>
//! <|start|>assistant<|channel|>final<|message|>answer<|return|>
//! ```
//!
//! [`HarmonyParser::parse`] takes the output chunk by chunk and returns
//! events: `analysis` is reasoning, `final` and commentary preambles are
//! normal text, and a block ended by `<|call|>` is a tool call (its raw text
//! kept for the tool-call parser). Text without channel tokens is read in
//! the text fallback format (`analysis… assistantfinal…`), SGLang's
//! `TextStrategy`. Offsets are bytes where SGLang's are characters; the
//! markers are ASCII, so the two cut the text in the same places.

use std::sync::OnceLock;

use regex::Regex;

const START: &str = "<|start|>";
const CHANNEL: &str = "<|channel|>";
const MESSAGE: &str = "<|message|>";
const CONSTRAIN: &str = "<|constrain|>";
const END: &str = "<|end|>";
const CALL: &str = "<|call|>";
const RETURN: &str = "<|return|>";

/// The structural tokens, in SGLang's `TOKENS` order (also its
/// `guard_tokens` and the list `_is_standalone_structural_token` checks).
const TOKENS: [(&str, Tok); 7] = [
    (START, Tok::Start),
    (CHANNEL, Tok::Channel),
    (MESSAGE, Tok::Message),
    (CONSTRAIN, Tok::Constrain),
    (END, Tok::End),
    (CALL, Tok::Call),
    (RETURN, Tok::Return),
];

const GUARD: [&str; 7] = [START, CHANNEL, MESSAGE, CONSTRAIN, END, CALL, RETURN];

/// What a parsed event is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventKind {
    /// Answer text (the `final` channel, a commentary preamble, text
    /// outside any channel).
    Normal,
    /// The `analysis` channel.
    Reasoning,
    /// A block ended by `<|call|>`.
    ToolCall,
}

/// SGLang's `Event`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Event {
    pub kind: EventKind,
    pub content: String,
    /// For a tool call, the block with its structural tokens, from its
    /// `<|start|>` or `<|channel|>` through `<|call|>`.
    pub raw_text: Option<String>,
}

impl Event {
    fn new(kind: EventKind, content: impl Into<String>) -> Self {
        Self {
            kind,
            content: content.into(),
            raw_text: None,
        }
    }

    fn normal(content: impl Into<String>) -> Self {
        Self::new(EventKind::Normal, content)
    }

    /// The raw text when there is some, else the content (SGLang's
    /// `event.raw_text if event.raw_text else event.content`).
    pub fn raw_or_content(&self) -> &str {
        match &self.raw_text {
            Some(r) if !r.is_empty() => r,
            _ => &self.content,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tok {
    Text,
    Start,
    Channel,
    Message,
    Constrain,
    End,
    Call,
    Return,
}

/// SGLang's `Token`: a span of the text.
#[derive(Debug, Clone, Copy)]
struct Token {
    ty: Tok,
    start: usize,
    end: usize,
}

/// Python's `str.isspace`, which `str.strip` and regex `\s` follow.
pub fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Python's `str.strip()`.
pub fn py_strip(s: &str) -> &str {
    s.trim_matches(py_space)
}

/// SGLang's `prefix_hold`: splits off the longest tail of `text` that could
/// be the start of one of `tokens`, as `(emit_now, keep_for_later)`.
fn prefix_hold<'a>(text: &'a str, tokens: &[&str]) -> (&'a str, &'a str) {
    let mut max_hold = 0;
    for tok in tokens {
        if tok.is_empty() {
            continue;
        }
        let longest = (tok.len() - 1).min(text.len());
        for k in (1..=longest).rev() {
            let cut = text.len() - k;
            if text.is_char_boundary(cut) && tok.starts_with(&text[cut..]) {
                max_hold = max_hold.max(k);
                break;
            }
        }
    }
    text.split_at(text.len() - max_hold)
}

/// SGLang's `iter_tokens`: the structural tokens and the text between them.
/// A trailing piece of a token is one text token; an unknown `<|…|>` token
/// is text, up to the next marker.
fn iter_tokens(text: &str) -> Vec<Token> {
    let tok = |ty, start, end| Token { ty, start, end };
    let len = text.len();
    let mut out = Vec::new();
    let mut pos = 0;
    let mut has_unknown = false;
    while pos < len {
        let Some(rel) = text[pos..].find("<|") else {
            break;
        };
        let marker = pos + rel;
        if marker > pos {
            out.push(tok(Tok::Text, pos, marker));
        }
        if let Some((lit, ty)) = TOKENS.iter().find(|(l, _)| text[marker..].starts_with(l)) {
            out.push(tok(*ty, marker, marker + lit.len()));
            pos = marker + lit.len();
            continue;
        }
        let tail = &text[marker..];
        if TOKENS.iter().any(|(l, _)| l.starts_with(tail)) {
            // A token cut off at the end: hold the whole tail.
            out.push(tok(Tok::Text, marker, len));
            pos = len;
            break;
        }
        // An unknown token such as <|weird|>: "<|" first, then its body and
        // the text after it up to the next marker.
        has_unknown = true;
        out.push(tok(Tok::Text, marker, marker + 2));
        match text[marker + 2..].find("|>") {
            Some(r) => {
                let close = marker + 2 + r;
                match text[close + 2..].find("<|") {
                    Some(r2) => {
                        let next = close + 2 + r2;
                        out.push(tok(Tok::Text, marker + 2, next));
                        pos = next;
                    }
                    None => {
                        out.push(tok(Tok::Text, marker + 2, len));
                        pos = len;
                        break;
                    }
                }
            }
            None => pos = marker + 2,
        }
    }
    if pos < len {
        out.push(tok(Tok::Text, pos, len));
    } else if pos == len && has_unknown && TOKENS.iter().any(|(l, _)| text.ends_with(l)) {
        // SGLang adds an empty text token here.
        out.push(tok(Tok::Text, pos, pos));
    }
    out
}

/// SGLang's `_extract_channel_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChannelType {
    Analysis,
    Commentary,
    Final,
}

fn channel_type(header: &str) -> Option<ChannelType> {
    let h = py_strip(header).to_lowercase();
    if h.starts_with("analysis") {
        Some(ChannelType::Analysis)
    } else if h.starts_with("commentary") {
        Some(ChannelType::Commentary)
    } else if h.starts_with("final") {
        Some(ChannelType::Final)
    } else {
        None
    }
}

/// The first `<|channel|>` and the first `<|message|>` from `from` on (the
/// scan stops at the message).
fn channel_and_message(tokens: &[Token], from: usize) -> (Option<usize>, Option<usize>) {
    let mut channel = None;
    for (i, t) in tokens.iter().enumerate().skip(from) {
        if t.ty == Tok::Channel && channel.is_none() {
            channel = Some(i);
        } else if t.ty == Tok::Message {
            return (channel, Some(i));
        }
    }
    (channel, None)
}

/// SGLang's `CanonicalStrategy`: the format with channel tokens.
mod canonical {
    use super::*;

    pub(super) fn parse(text: &str) -> (Vec<Event>, String) {
        let mut events = Vec::new();
        let tokens = iter_tokens(text);
        let mut pos = 0;
        while pos < tokens.len() {
            let token = tokens[pos];
            match token.ty {
                Tok::Text if pos == tokens.len() - 1 => {
                    // The last token may be the start of a structural one.
                    let (emit, hold) = prefix_hold(&text[token.start..token.end], &GUARD);
                    if !emit.is_empty() {
                        events.push(Event::normal(emit));
                    }
                    return (events, hold.to_string());
                }
                Tok::Start | Tok::Channel => match parse_block(text, &tokens, pos) {
                    Some((event, next)) => {
                        events.push(event);
                        pos = next;
                    }
                    None => {
                        // An incomplete block: stream the analysis so far, or
                        // hold the rest.
                        if let Some((event, remaining)) = partial_analysis(text, &tokens, pos) {
                            events.push(event);
                            return (events, remaining);
                        }
                        return (events, text[tokens[pos].start..].to_string());
                    }
                },
                _ => {
                    if !commentary_filler(text, &tokens, pos) {
                        let content = &text[token.start..token.end];
                        if !standalone_structural(content) {
                            events.push(Event::normal(content));
                        }
                    }
                    pos += 1;
                }
            }
        }
        (events, String::new())
    }

    /// SGLang's `_parse_partial_analysis`: the analysis text so far of an
    /// unfinished block, keeping the block's header for the next parse.
    fn partial_analysis(text: &str, tokens: &[Token], start_pos: usize) -> Option<(Event, String)> {
        let mut pos = start_pos;
        if tokens[pos].ty == Tok::Start {
            pos += 1;
        }
        let (channel, message) = channel_and_message(tokens, pos);
        let (channel, message) = (channel?, message?);
        let header_start = match tokens.get(channel + 1) {
            Some(t) => t.start,
            None => tokens[channel].end,
        };
        let header = &text[header_start..tokens[message].start];
        if channel_type(header) != Some(ChannelType::Analysis) {
            // Only analysis streams; tool calls wait for their end.
            return None;
        }
        let content_start = tokens[message].end;
        Some((
            Event::new(EventKind::Reasoning, &text[content_start..]),
            text[tokens[start_pos].start..content_start].to_string(),
        ))
    }

    /// SGLang's `_parse_block`: the block starting at token `start_pos`
    /// and the token after it, or `None` while it is incomplete.
    fn parse_block(text: &str, tokens: &[Token], start_pos: usize) -> Option<(Event, usize)> {
        let mut pos = start_pos;
        if tokens[pos].ty == Tok::Start {
            pos += 1;
        }
        let (channel, message) = channel_and_message(tokens, pos);
        let message = message?;
        let Some(channel) = channel else {
            // No channel: a tool response, read as normal text.
            let content_start = tokens[message].end;
            let end = (message + 1..tokens.len())
                .find(|&i| matches!(tokens[i].ty, Tok::End | Tok::Call | Tok::Return))?;
            return Some((
                Event::normal(&text[content_start..tokens[end].start]),
                end + 1,
            ));
        };
        let header_start = tokens[channel + 1].start;
        let kind = channel_type(&text[header_start..tokens[message].start])?;

        let content_start = tokens[message].end;
        let ends: &[Tok] = match kind {
            ChannelType::Final => &[Tok::Return],
            ChannelType::Analysis | ChannelType::Commentary => &[Tok::End, Tok::Call],
        };
        let Some(end_pos) = (message + 1..tokens.len()).find(|&i| ends.contains(&tokens[i].ty))
        else {
            // A final block may end with the output.
            return (kind == ChannelType::Final)
                .then(|| (Event::normal(&text[content_start..]), tokens.len()));
        };
        let end_token = tokens[end_pos];
        let content = &text[content_start..end_token.start];
        let call = || Event {
            kind: EventKind::ToolCall,
            content: py_strip(content).to_string(),
            raw_text: Some(text[tokens[start_pos].start..end_token.end].to_string()),
        };
        Some(match kind {
            // Built-in tools (browser, python) call from the analysis channel.
            ChannelType::Analysis if end_token.ty == Tok::Call => (call(), end_pos + 1),
            ChannelType::Analysis => (Event::new(EventKind::Reasoning, content), end_pos + 1),
            ChannelType::Commentary if end_token.ty == Tok::Call => (call(), end_pos + 1),
            ChannelType::Commentary => (Event::normal(content), end_pos + 1),
            ChannelType::Final => {
                // Text right after <|return|> belongs to the answer.
                if end_token.ty == Tok::Return {
                    if let Some(next) = tokens.get(end_pos + 1).filter(|t| t.ty == Tok::Text) {
                        let joined = format!("{content}{}", &text[next.start..next.end]);
                        return Some((Event::normal(joined), end_pos + 2));
                    }
                }
                (Event::normal(content), end_pos + 1)
            }
        })
    }

    /// SGLang's `_is_commentary_filler_between_blocks`: a stray
    /// `commentary` or `<|message|>` right after `<|call|>`.
    fn commentary_filler(text: &str, tokens: &[Token], pos: usize) -> bool {
        let current = tokens[pos];
        let current_text = py_strip(&text[current.start..current.end]).to_lowercase();
        if pos == 0 || tokens[pos - 1].ty != Tok::Call {
            return false;
        }
        if tokens.get(pos + 1).is_some_and(|t| t.ty == Tok::Channel) && current_text == "commentary"
        {
            return true;
        }
        current.ty == Tok::Message || (current.ty == Tok::Text && current_text == "commentary")
    }

    /// SGLang's `_is_standalone_structural_token`.
    fn standalone_structural(content: &str) -> bool {
        GUARD.contains(&py_strip(content))
    }
}

/// SGLang's `TextStrategy`: the fallback format without channel tokens,
/// `analysis…assistantfinal…`.
mod text {
    use super::*;

    struct Patterns {
        analysis_then_final: Regex,
        final_only: Regex,
        analysis_only: Regex,
        open_channel: Regex,
    }

    fn patterns() -> &'static Patterns {
        static P: OnceLock<Patterns> = OnceLock::new();
        P.get_or_init(|| Patterns {
            analysis_then_final: Regex::new(
                r"(?is)^\s*(?:assistant)?\s*(analysis|commentary)(.*?)\s*assistantfinal\s*(.*)\s*$",
            )
            .unwrap(),
            final_only: Regex::new(r"(?is)^\s*assistantfinal\s*(.*)\s*$").unwrap(),
            analysis_only: Regex::new(r"(?is)^\s*(?:assistant)?\s*(analysis|commentary)(.*)\s*$")
                .unwrap(),
            open_channel: Regex::new(r"(?i)(?:^|\s)(?:assistant)?\s*(analysis|commentary)")
                .unwrap(),
        })
    }

    pub(super) fn parse(text: &str) -> (Vec<Event>, String) {
        let p = patterns();
        let mut events = Vec::new();

        if let Some(m) = p.analysis_then_final.captures(text) {
            let channel = m[1].to_lowercase();
            let reasoning = py_strip(&m[2]);
            let answer = py_strip(&m[3]);
            if channel == "analysis" && !reasoning.is_empty() {
                events.push(Event::new(EventKind::Reasoning, reasoning));
            } else if channel == "commentary" && !reasoning.is_empty() {
                events.push(Event::normal(reasoning));
            }
            if !answer.is_empty() {
                events.push(Event::normal(answer));
            }
            return (events, String::new());
        }

        // `assistantfinal` may be arriving ("assistantfin"): hold everything.
        if p.open_channel.is_match(text) {
            let low = text.to_lowercase();
            if low.contains("assistantfin") && !low.contains("assistantfinal") {
                return (events, text.to_string());
            }
        }

        if let Some(m) = p.final_only.captures(text) {
            let answer = py_strip(&m[1]);
            if !answer.is_empty() {
                events.push(Event::normal(answer));
            }
            return (events, String::new());
        }

        if let Some(m) = p.analysis_only.captures(text) {
            let channel = &m[1];
            let body = m.get(2).unwrap();
            let (emit, hold) = prefix_hold(body.as_str(), &["assistantfinal"]);
            let keep = || format!("{}{hold}", &text[..body.start()]);
            let lower = channel.to_lowercase();
            if lower == "analysis" && !emit.is_empty() {
                events.push(Event::new(EventKind::Reasoning, emit));
                // Keep the channel word so the next chunk parses the same way.
                let rest = if hold.is_empty() {
                    channel.to_string()
                } else {
                    keep()
                };
                return (events, rest);
            } else if lower == "commentary" && !emit.is_empty() {
                let out = if hold.is_empty() {
                    py_strip(emit)
                } else {
                    emit
                };
                events.push(Event::normal(out));
                let rest = if hold.is_empty() {
                    String::new()
                } else {
                    keep()
                };
                return (events, rest);
            }
            return (events, keep());
        }

        let (emit, hold) = prefix_hold(text, &["analysis", "commentary", "assistantfinal"]);
        if !emit.is_empty() {
            events.push(Event::normal(emit));
        }
        (events, hold.to_string())
    }

    /// Whether the buffer reads as the text format (SGLang's check in
    /// `HarmonyParser.parse`).
    pub(super) fn detected(buffer: &str) -> bool {
        static P: OnceLock<Regex> = OnceLock::new();
        P.get_or_init(|| {
            Regex::new(r"(?i)(?:^|\s)(?:assistant)?\s*(analysis|commentary|assistantfinal)")
                .unwrap()
        })
        .is_match(buffer)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Strategy {
    Canonical,
    Text,
}

/// SGLang's `HarmonyParser`: picks the format from the first text that
/// shows it, then parses the buffered output on each chunk. A `<|call|>`
/// is followed by a `commentary` word that is dropped, as SGLang does.
#[derive(Debug, Clone, Default)]
pub struct HarmonyParser {
    strategy: Option<Strategy>,
    buffer: String,
    filter_commentary: bool,
    partial_commentary: String,
}

impl HarmonyParser {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds `chunk` to the buffered output and returns the events it
    /// completes. `parse("")` parses the buffer again, which is how SGLang
    /// flushes it for a whole output.
    pub fn parse(&mut self, chunk: &str) -> Vec<Event> {
        self.buffer.push_str(chunk);
        let strategy = match self.strategy {
            Some(s) => s,
            None => {
                let s = if self.buffer.contains(CHANNEL) || self.buffer.contains(START) {
                    Strategy::Canonical
                } else if text::detected(&self.buffer) {
                    Strategy::Text
                } else {
                    // Not determined yet: hold.
                    return Vec::new();
                };
                self.strategy = Some(s);
                s
            }
        };
        let (events, remaining) = match strategy {
            Strategy::Canonical => canonical::parse(&self.buffer),
            Strategy::Text => text::parse(&self.buffer),
        };
        let buffer_has_call = self.buffer.trim_end_matches(py_space).ends_with(CALL);
        self.buffer = remaining;

        let mut out = Vec::with_capacity(events.len());
        for event in events {
            if event.kind == EventKind::Normal {
                if self.filter_commentary || !self.partial_commentary.is_empty() {
                    let potential = format!(
                        "{}{}",
                        self.partial_commentary,
                        py_strip(&event.content).to_lowercase()
                    );
                    if potential == "commentary" {
                        self.partial_commentary.clear();
                        self.filter_commentary = false;
                        continue;
                    } else if "commentary".starts_with(&potential) {
                        self.partial_commentary = potential;
                        continue;
                    }
                    self.partial_commentary.clear();
                    self.filter_commentary = false;
                } else {
                    self.partial_commentary.clear();
                }
            }
            if event.kind == EventKind::ToolCall {
                self.filter_commentary = true;
                self.partial_commentary.clear();
            } else if buffer_has_call {
                self.filter_commentary = true;
            }
            out.push(event);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(events: &[Event]) -> Vec<(EventKind, &str)> {
        events
            .iter()
            .map(|e| (e.kind, e.content.as_str()))
            .collect()
    }

    #[test]
    fn channels_become_events() {
        let mut p = HarmonyParser::new();
        let text = "<|channel|>analysis<|message|>Think.<|end|><|start|>assistant<|channel|>commentary to=functions.f <|constrain|>json<|message|>{\"a\": 1}<|call|><|start|>assistant<|channel|>final<|message|>Done.<|return|>";
        let mut events = p.parse(text);
        events.extend(p.parse(""));
        assert_eq!(
            kinds(&events),
            [
                (EventKind::Reasoning, "Think."),
                (EventKind::ToolCall, "{\"a\": 1}"),
                (EventKind::Normal, "Done."),
            ]
        );
        assert_eq!(
            events[1].raw_text.as_deref(),
            Some("<|start|>assistant<|channel|>commentary to=functions.f <|constrain|>json<|message|>{\"a\": 1}<|call|>")
        );
    }

    #[test]
    fn analysis_streams_before_its_end() {
        let mut p = HarmonyParser::new();
        assert!(p.parse("<|channel|>").is_empty());
        assert!(p.parse("analysis").is_empty());
        assert_eq!(kinds(&p.parse("<|message|>")), [(EventKind::Reasoning, "")]);
        assert_eq!(kinds(&p.parse("abc")), [(EventKind::Reasoning, "abc")]);
        assert_eq!(kinds(&p.parse("<|end|>")), [(EventKind::Reasoning, "")]);
    }

    #[test]
    fn text_format() {
        let mut p = HarmonyParser::new();
        let mut events = p.parse("analysisLet me think.assistantfinalThe answer.");
        events.extend(p.parse(""));
        assert_eq!(
            kinds(&events),
            [
                (EventKind::Reasoning, "Let me think."),
                (EventKind::Normal, "The answer.")
            ]
        );
    }

    #[test]
    fn tokens_and_holds() {
        assert_eq!(prefix_hold("abc<|ch", &GUARD), ("abc", "<|ch"));
        assert_eq!(prefix_hold("abc", &GUARD), ("abc", ""));
        let t = iter_tokens("a<|weird|>b<|end|>");
        let spans: Vec<_> = t.iter().map(|t| (t.ty, t.start, t.end)).collect();
        assert_eq!(
            spans,
            [
                (Tok::Text, 0, 1),
                (Tok::Text, 1, 3),
                (Tok::Text, 3, 11),
                (Tok::End, 11, 18),
                (Tok::Text, 18, 18),
            ]
        );
    }
}
