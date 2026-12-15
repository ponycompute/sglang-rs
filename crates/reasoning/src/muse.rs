//! Muse Glimmer (SGLang's `MuseGlimmerDetector` and its
//! `muse_glimmer_format` helpers): the prompt ends at `<|start|>assistant`
//! and the model writes each channel's header itself:
//!
//! ```text
//!  to=self<|message|>reasoning<|eom|><|start|>assistant to=user<|message|>answer<|eot|>
//! ```
//!
//! The `to=self` channel is reasoning; `to=user` and `to=commentary` are the
//! answer; any other recipient is a tool call, passed through with its
//! header and terminator for the tool-call parser. Text with no header is
//! the answer.

use crate::{Parsed, ReasoningParser};

const MESSAGE: &str = "<|message|>";
pub(crate) const EOM: &str = "<|eom|>";
const EOT: &str = "<|eot|>";
const START: &str = "<|start|>";
pub(crate) const REASONING_START: &str = " to=self<|message|>";
const REASONING_RECIPIENT: &str = "self";
const COMMENTARY_RECIPIENT: &str = "commentary";
/// `MAX_CHANNEL_MARKER`: the longest channel marker.
const MAX_CHANNEL_MARKER: usize = MESSAGE.len();

/// Channel state.
#[derive(Debug, Clone)]
pub(crate) struct State {
    recipient: Option<String>,
    in_body: bool,
    at_stream_start: bool,
    /// Reasoning held back under `stream_reasoning: false`.
    pending_reasoning: String,
    saw_reasoning_block: bool,
    /// The answer feeds a tool-call parser, so answer channels keep their
    /// framing (SGLang's `tool_call_parser_active`).
    tool_call_parser_active: bool,
    /// `to=commentary` is reasoning too (SGLang's `commentary_is_reasoning`,
    /// set for constrained output).
    commentary_is_reasoning: bool,
}

impl Default for State {
    fn default() -> Self {
        Self {
            recipient: None,
            in_body: false,
            at_stream_start: true,
            pending_reasoning: String::new(),
            saw_reasoning_block: false,
            tool_call_parser_active: false,
            commentary_is_reasoning: false,
        }
    }
}

/// `could_start_header`: whether the text may still grow into a header.
fn could_start_header(text: &str) -> bool {
    let stripped = text.trim_start();
    if stripped.is_empty() {
        return true;
    }
    let first3: String = stripped.chars().take(3).collect();
    if !(stripped.starts_with("to=") || "to=".starts_with(first3.as_str())) {
        return false;
    }
    if stripped.contains(MESSAGE) {
        return true;
    }
    let after: String = stripped.chars().skip(3).collect();
    let (recipient, marker) = match after.split_once('<') {
        Some((r, m)) => (r, Some(m)),
        None => (after.as_str(), None),
    };
    if recipient.chars().any(char::is_whitespace) {
        return false;
    }
    marker.is_none_or(|m| MESSAGE.starts_with(&format!("<{m}")))
}

/// `RECIPIENT_RE` (`to=([^\s<]+)`) searched in a header.
fn recipient(header: &str) -> Option<String> {
    let mut at = 0;
    while let Some(i) = header[at..].find("to=") {
        let rest = &header[at + i + 3..];
        let name: String = rest
            .chars()
            .take_while(|c| !c.is_whitespace() && *c != '<')
            .collect();
        if !name.is_empty() {
            return Some(name);
        }
        at += i + 1;
    }
    None
}

/// `has_atem_markers`.
fn has_atem_markers(text: &str) -> bool {
    text.contains("<atem:invoke") || text.contains("<atem:function_calls>")
}

/// `partial_marker_len`: the longest tail that could still become a marker
/// (a whole `<|start|>` included).
fn partial_marker_len(text: &str, markers: &[&str]) -> usize {
    (1..=text.len().min(MAX_CHANNEL_MARKER - 1))
        .rev()
        .find(|&k| {
            text.is_char_boundary(text.len() - k)
                && markers
                    .iter()
                    .any(|m| m.starts_with(&text[text.len() - k..]))
        })
        .unwrap_or(0)
}

impl ReasoningParser {
    /// Hands answer channels to a tool-call parser with their framing
    /// (SGLang's `tool_call_parser_active`). Only Muse reads it.
    pub fn with_tool_call_parser(mut self, active: bool) -> Self {
        self.muse.tool_call_parser_active = active;
        self
    }

    /// Returns `to=commentary` updates as reasoning, as SGLang does for
    /// constrained output (`commentary_is_reasoning`). Only Muse reads it.
    pub fn with_commentary_as_reasoning(mut self, on: bool) -> Self {
        self.muse.commentary_is_reasoning = on;
        self
    }

    pub(crate) fn muse_in_reasoning(&self) -> bool {
        self.muse.in_body && self.muse_sink_is_reasoning(self.muse.recipient.as_deref())
    }

    fn muse_sink_is_reasoning(&self, recipient: Option<&str>) -> bool {
        recipient == Some(REASONING_RECIPIENT)
            || (self.muse.commentary_is_reasoning && recipient == Some(COMMENTARY_RECIPIENT))
    }

    /// Whether a channel keeps its header and terminator in the answer.
    fn muse_framed(&self, recipient: Option<&str>, preserve: bool) -> bool {
        preserve || !matches!(recipient, Some("user" | "commentary"))
    }

    /// SGLang's `_consume`: drains the buffer into (reasoning, answer). With
    /// `flush` false a tail that may start a marker waits.
    fn muse_consume(&mut self, flush: bool, preserve: bool) -> Parsed {
        let mut out = Parsed::default();
        while !self.buffer.is_empty() {
            if !self.muse.in_body {
                if !(self.muse.at_stream_start && could_start_header(&self.buffer)) {
                    let ws = self.buffer.len() - self.buffer.trim_start().len();
                    let head: String = self.buffer[ws..].chars().take(START.len()).collect();
                    if !START.starts_with(head.as_str()) {
                        // Unframed prose.
                        self.muse.in_body = true;
                        self.muse.recipient = None;
                        self.muse.at_stream_start = false;
                        continue;
                    }
                    if ws > 0 {
                        out.normal.push_str(&self.buffer[..ws]);
                        self.buffer.drain(..ws);
                    }
                    if head.len() < START.len() {
                        break;
                    }
                }
                let Some(idx) = self.buffer.find(MESSAGE) else {
                    if flush {
                        out.normal.push_str(&std::mem::take(&mut self.buffer));
                    }
                    break;
                };
                self.muse.at_stream_start = false;
                let header = self.buffer[..idx].to_string();
                let to = recipient(&header).unwrap_or_else(|| "user".into());
                self.buffer.drain(..idx + MESSAGE.len());
                self.muse.in_body = true;
                if self.muse_sink_is_reasoning(Some(&to)) {
                    if self.muse.saw_reasoning_block {
                        out.reasoning.push('\n');
                    }
                    self.muse.saw_reasoning_block = true;
                } else if self.muse_framed(Some(&to), preserve) {
                    // Keep the header for the tool-call parser.
                    out.normal.push_str(&header);
                    out.normal.push_str(MESSAGE);
                }
                self.muse.recipient = Some(to);
                continue;
            }

            let end = [EOM, EOT]
                .iter()
                .filter_map(|t| self.buffer.find(t).map(|i| (i, *t)))
                .min();
            let to = self.muse.recipient.clone();
            let reasoning = self.muse_sink_is_reasoning(to.as_deref());
            if let Some((i, tok)) = end {
                let body = self.buffer[..i].to_string();
                self.buffer.drain(..i + tok.len());
                self.muse.in_body = false;
                if reasoning {
                    out.reasoning.push_str(&body);
                } else {
                    out.normal.push_str(&body);
                    if self.muse_framed(to.as_deref(), preserve) {
                        out.normal.push_str(tok);
                    }
                }
                self.muse.recipient = None;
                continue;
            }

            let body = if flush {
                std::mem::take(&mut self.buffer)
            } else {
                let keep = partial_marker_len(&self.buffer, &[EOM, EOT, START]);
                if keep == self.buffer.len() {
                    break;
                }
                let rest = self.buffer.split_off(self.buffer.len() - keep);
                std::mem::replace(&mut self.buffer, rest)
            };
            if body.is_empty() {
                break;
            }
            if reasoning {
                out.reasoning.push_str(&body);
            } else {
                out.normal.push_str(&body);
            }
        }
        out
    }

    /// SGLang's `MuseGlimmerDetector.detect_and_parse`.
    pub(crate) fn muse_complete(&mut self, text: &str) -> Parsed {
        self.buffer.push_str(text);
        let raw = self.buffer.clone();
        let mut r = self.muse_consume(true, false);
        if self.muse.tool_call_parser_active && has_atem_markers(&r.normal) {
            // A tool call is present: keep every channel's framing.
            self.buffer = raw;
            self.muse.recipient = None;
            self.muse.in_body = false;
            self.muse.at_stream_start = true;
            self.muse.saw_reasoning_block = false;
            r = self.muse_consume(true, true);
        }
        self.swap_if_empty(r)
    }

    /// SGLang's `MuseGlimmerDetector.parse_streaming_increment`.
    pub(crate) fn muse_push(&mut self, chunk: &str) -> Parsed {
        self.buffer.push_str(chunk);
        let mut r = self.muse_consume(false, self.muse.tool_call_parser_active);
        if !self.stream_reasoning {
            self.muse
                .pending_reasoning
                .push_str(&std::mem::take(&mut r.reasoning));
            if !self.muse.in_body && !self.muse.pending_reasoning.is_empty() {
                r.reasoning = std::mem::take(&mut self.muse.pending_reasoning);
            }
        }
        if self.nonempty {
            // Dropped on real content, not when the channel closes.
            self.accumulated.push_str(&r.reasoning);
            if !r.normal.is_empty() {
                self.accumulated.clear();
            }
        }
        r
    }

    /// SGLang's `MuseGlimmerDetector.finish`.
    pub(crate) fn muse_finish(&mut self) -> Parsed {
        let mut r = self.muse_consume(true, self.muse.tool_call_parser_active);
        let pending = std::mem::take(&mut self.muse.pending_reasoning);
        r.reasoning.insert_str(0, &pending);
        if self.nonempty {
            let promoted = std::mem::take(&mut self.accumulated) + &r.reasoning;
            if r.normal.is_empty() && !promoted.is_empty() {
                return Parsed::normal(promoted);
            }
        }
        r
    }
}
