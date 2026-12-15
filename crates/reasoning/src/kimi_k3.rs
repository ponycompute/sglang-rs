//! Kimi K3 (SGLang's `KimiK3Detector` and its `kimik3_format` helpers):
//! reasoning is the XTML `think` channel,
//! `<|open|>think<|sep|> … <|close|>think<|sep|>`, where each marker is
//! several tokens, so a stream can stop inside one. The answer after it is
//! unwrapped from the `response` and `message` markers; a `tools` channel
//! passes through raw for the tool-call parser. A bare
//! `<|close|>response<|sep|>` before any think close shows the model skipped
//! the think channel, so the text before it is the answer.

use crate::{partial_tail, Parsed, ReasoningParser};

pub(crate) const THINK_OPEN: &str = "<|open|>think<|sep|>";
pub(crate) const THINK_CLOSE: &str = "<|close|>think<|sep|>";
const RESPONSE_OPEN: &str = "<|open|>response<|sep|>";
const RESPONSE_CLOSE: &str = "<|close|>response<|sep|>";
pub(crate) const TOOLS_OPEN: &str = "<|open|>tools<|sep|>";
const MESSAGE_CLOSE: &str = "<|close|>message<|sep|>";

/// What a generation cut short by `max_tokens` may end with: a control token
/// or a channel name before its `<|sep|>` (`_PARTIAL_MARKER_SUFFIXES`).
const PARTIAL_MARKER_SUFFIXES: [&str; 8] = [
    "<|open|>",
    "<|close|>",
    "<|close|>think",
    "<|open|>response",
    "<|close|>response",
    "<|open|>tools",
    "<|close|>tools",
    "<|close|>message",
];

/// Streaming state beyond the common buffer.
#[derive(Debug, Clone, Default)]
pub(crate) struct State {
    reasoning_done: bool,
    tools_passthrough: bool,
    /// Everything streamed so far, kept under `force_nonempty_content`.
    stream_text: String,
    /// Reasoning sent since the block opened, replayed as the answer when the
    /// think channel turns out to have been skipped.
    streamed: String,
    /// After a skipped think channel, a late think close is dropped.
    discard_think_close: bool,
}

fn find_from(text: &str, pat: &str, from: usize) -> Option<usize> {
    text.get(from..)?.find(pat).map(|i| i + from)
}

/// `partial_suffix_len`: the longest tail of `text` that starts a marker.
fn partial_suffix(text: &str, markers: &[&str]) -> usize {
    markers
        .iter()
        .map(|m| partial_tail(text, m))
        .max()
        .unwrap_or(0)
}

/// `strip_partial_marker_suffix`.
fn strip_partial_marker(text: &str) -> &str {
    PARTIAL_MARKER_SUFFIXES
        .iter()
        .find_map(|s| text.strip_suffix(s))
        .unwrap_or(text)
}

fn remove_all(text: &str, markers: &[&str]) -> String {
    markers
        .iter()
        .fold(text.to_string(), |t, m| t.replace(m, ""))
}

/// `strip_response_wrappers`.
fn strip_response_wrappers(text: &str) -> String {
    let inner = match text.find(RESPONSE_OPEN) {
        Some(o) => {
            let body = &text[o + RESPONSE_OPEN.len()..];
            match body.find(RESPONSE_CLOSE) {
                Some(c) => body[..c].to_string(),
                None => body.to_string(),
            }
        }
        None => text.replace(RESPONSE_CLOSE, ""),
    };
    let inner = inner.replace(MESSAGE_CLOSE, "");
    strip_partial_marker(&inner).to_string()
}

/// `_clean_content`: unwraps the answer and keeps a tools channel raw.
fn clean_content(text: &str) -> String {
    match text.find(TOOLS_OPEN) {
        Some(t) => strip_response_wrappers(&text[..t]) + &text[t..],
        None => strip_response_wrappers(text),
    }
}

/// `_next_channel_idx`: where a response or tools channel opens.
fn next_channel(text: &str, from: usize) -> Option<usize> {
    [RESPONSE_OPEN, TOOLS_OPEN]
        .iter()
        .filter_map(|m| find_from(text, m, from))
        .min()
}

/// `_skipped_think_channel`: a response close comes before any think close
/// or channel open.
fn skipped_think(text: &str, from: usize, close: Option<usize>, channel: Option<usize>) -> bool {
    find_from(text, RESPONSE_CLOSE, from)
        .is_some_and(|rc| [close, channel].iter().all(|b| b.is_none_or(|b| rc < b)))
}

/// `_is_skipped_think_answer`: no think markers at all, but an answer close.
fn skipped_think_answer(text: &str) -> bool {
    let bare = |m: &str| m.strip_suffix("<|sep|>").unwrap_or(m).to_string();
    !text.contains(THINK_OPEN)
        && !text.contains(THINK_CLOSE)
        && !text.contains(&bare(THINK_OPEN))
        && !text.contains(&bare(THINK_CLOSE))
        && (text.contains(RESPONSE_CLOSE) || text.contains(MESSAGE_CLOSE))
}

impl ReasoningParser {
    /// SGLang's `KimiK3Detector.detect_and_parse`.
    pub(crate) fn kimi_k3_complete(&self, text: &str) -> Parsed {
        let in_reasoning = self.in_reasoning || text.contains(THINK_OPEN);
        if !in_reasoning && !text.contains(THINK_CLOSE) {
            return Parsed::normal(clean_content(text));
        }
        if self.nonempty && skipped_think_answer(text) {
            return Parsed::normal(clean_content(text));
        }
        let start = text.find(THINK_OPEN).map_or(0, |o| o + THINK_OPEN.len());
        let close = find_from(text, THINK_CLOSE, start);
        let tools = find_from(text, TOOLS_OPEN, start);
        let channel = next_channel(text, start);
        if skipped_think(text, start, close, channel) {
            let rest = text[start..].replace(THINK_CLOSE, "");
            return Parsed::normal(clean_content(&rest));
        }
        match (close, tools) {
            (Some(c), Some(t)) if t < c => Parsed::both(
                strip_partial_marker(&text[start..t]),
                clean_content(&text[t..]),
            ),
            (None, _) => match channel {
                Some(ch) => Parsed::both(
                    strip_partial_marker(&text[start..ch]),
                    clean_content(&text[ch..]),
                ),
                None => Parsed::reasoning(strip_partial_marker(&text[start..])),
            },
            (Some(c), _) => Parsed::both(
                &text[start..c],
                clean_content(&text[c + THINK_CLOSE.len()..]),
            ),
        }
    }

    /// SGLang's `KimiK3Detector.parse_streaming_increment`.
    pub(crate) fn kimi_k3_push(&mut self, chunk: &str) -> Parsed {
        self.buffer.push_str(chunk);
        if self.nonempty {
            self.k3.stream_text.push_str(chunk);
        }
        if !self.in_reasoning && !self.k3.reasoning_done {
            if let Some(o) = self.buffer.find(THINK_OPEN) {
                self.buffer.drain(..o + THINK_OPEN.len());
                self.in_reasoning = true;
                self.stripped_start = true;
            } else if THINK_OPEN.starts_with(self.buffer.as_str()) {
                return Parsed::default();
            } else {
                self.k3.reasoning_done = true;
            }
        }
        if !self.in_reasoning {
            return Parsed::normal(self.kimi_k3_drain());
        }
        if !self.stripped_start {
            if let Some(o) = self.buffer.find(THINK_OPEN) {
                self.buffer.drain(..o + THINK_OPEN.len());
                self.stripped_start = true;
            }
        }
        let buf = self.buffer.clone();
        let close = buf.find(THINK_CLOSE);
        let tools = buf.find(TOOLS_OPEN);
        let channel = next_channel(&buf, 0);
        if skipped_think(&buf, 0, close, channel) {
            let replay = std::mem::take(&mut self.k3.streamed);
            self.in_reasoning = false;
            self.k3.reasoning_done = true;
            self.k3.discard_think_close = true;
            return Parsed::normal(replay + &self.kimi_k3_drain());
        }
        if let Some(c) = close.filter(|&c| tools.is_none_or(|t| t >= c)) {
            self.buffer = buf[c + THINK_CLOSE.len()..].to_string();
            self.in_reasoning = false;
            self.k3.reasoning_done = true;
            self.k3.streamed.clear();
            return Parsed::both(&buf[..c], self.kimi_k3_drain());
        }
        if let Some(ch) = channel {
            self.buffer = buf[ch..].to_string();
            self.in_reasoning = false;
            self.k3.reasoning_done = true;
            self.k3.streamed.clear();
            self.k3.tools_passthrough = buf[ch..].starts_with(TOOLS_OPEN);
            let reasoning = strip_partial_marker(&buf[..ch]);
            return Parsed::both(reasoning, self.kimi_k3_drain());
        }
        if !self.stream_reasoning {
            return Parsed::default();
        }
        let mut markers = vec![
            THINK_CLOSE,
            TOOLS_OPEN,
            RESPONSE_OPEN,
            RESPONSE_CLOSE,
            MESSAGE_CLOSE,
        ];
        if !self.stripped_start {
            markers.push(THINK_OPEN);
        }
        let hold = partial_suffix(&buf, &markers);
        let emit = strip_partial_marker(&buf[..buf.len() - hold]);
        self.buffer = buf[emit.len()..].to_string();
        self.k3.streamed.push_str(emit);
        Parsed::reasoning(emit)
    }

    /// SGLang's `KimiK3Detector.finish`.
    pub(crate) fn kimi_k3_finish(&mut self) -> Parsed {
        self.k3.streamed.clear();
        if !self.nonempty {
            return self.base_finish();
        }
        let text = std::mem::take(&mut self.k3.stream_text);
        if self.in_reasoning && skipped_think_answer(&text) {
            self.buffer.clear();
            return Parsed::normal(clean_content(&text));
        }
        if self.in_reasoning && !self.stream_reasoning && !self.buffer.is_empty() {
            return Parsed::reasoning(std::mem::take(&mut self.buffer));
        }
        Parsed::default()
    }

    /// SGLang's `KimiK3Detector._drain_content`: the answer so far, less a
    /// tail that may start a marker.
    fn kimi_k3_drain(&mut self) -> String {
        if self.buffer.is_empty() {
            return String::new();
        }
        let discard = self.k3.discard_think_close;
        let think_hold = |buf: &str| {
            if discard {
                partial_tail(buf, THINK_CLOSE)
            } else {
                0
            }
        };
        let buf = std::mem::take(&mut self.buffer);
        if self.k3.tools_passthrough {
            let cut = buf.len() - think_hold(&buf);
            self.buffer = buf[cut..].to_string();
            let emit = &buf[..cut];
            return if discard {
                emit.replace(THINK_CLOSE, "")
            } else {
                emit.to_string()
            };
        }
        if let Some(t) = buf.find(TOOLS_OPEN) {
            let cut = buf.len() - think_hold(&buf);
            self.buffer = buf[cut..].to_string();
            let emit = &buf[..cut];
            let t = t.min(emit.len());
            let mut head = remove_all(&emit[..t], &[RESPONSE_OPEN, RESPONSE_CLOSE, MESSAGE_CLOSE]);
            let mut tail = emit[t..].to_string();
            if discard {
                head = head.replace(THINK_CLOSE, "");
                tail = tail.replace(THINK_CLOSE, "");
            }
            self.k3.tools_passthrough = true;
            return head + &tail;
        }
        let mut markers = vec![RESPONSE_OPEN, RESPONSE_CLOSE, MESSAGE_CLOSE, TOOLS_OPEN];
        if discard {
            markers.push(THINK_CLOSE);
        }
        let cut = buf.len() - partial_suffix(&buf, &markers);
        self.buffer = buf[cut..].to_string();
        let mut emit = remove_all(&buf[..cut], &[RESPONSE_OPEN, RESPONSE_CLOSE, MESSAGE_CLOSE]);
        if discard {
            emit = emit.replace(THINK_CLOSE, "");
        }
        emit
    }
}
