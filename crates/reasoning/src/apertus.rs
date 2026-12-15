//! Apertus 2509 (SGLang's `Apertus2509Detector`): reasoning sits between
//! `<|inner_prefix|>` and `<|inner_suffix|>`, any number of times, and a
//! tool call (`<|tools_prefix|>[ … <|tools_suffix|>`) written inside a block
//! is answer text, so the tool-call parser sees it.

use crate::{partial_tail, Parsed, ReasoningParser};

const TOOL_START: &str = "<|tools_prefix|>[";
const TOOL_END: &str = "<|tools_suffix|>";

/// Streaming state beyond the common buffer.
#[derive(Debug, Clone, Default)]
pub(crate) struct State {
    /// Inside a tool call written in a reasoning block.
    in_tool: bool,
    /// Reasoning held back under `stream_reasoning: false`.
    acc: String,
}

/// Splits the inside of one block into reasoning and the tool calls in it
/// (SGLang's `_split_inner_reasoning`).
fn split_inner(inner: &str, out: &mut Parsed) {
    let mut cur = inner;
    loop {
        let Some(s) = cur.find(TOOL_START) else {
            out.reasoning.push_str(cur);
            return;
        };
        out.reasoning.push_str(&cur[..s]);
        match cur[s..].find(TOOL_END) {
            None => {
                out.normal.push_str(&cur[s..]);
                return;
            }
            Some(e) => {
                let end = s + e + TOOL_END.len();
                out.normal.push_str(&cur[s..end]);
                cur = &cur[end..];
            }
        }
    }
}

impl ReasoningParser {
    /// SGLang's `detect_and_parse_block_sequence`, joined.
    pub(crate) fn apertus_complete(&self, text: &str) -> Parsed {
        let (start, end) = (self.spec.start, self.spec.end);
        let mut out = Parsed::default();
        let mut rest = text;
        if self.in_reasoning {
            let Some(e) = rest.find(end) else {
                split_inner(rest, &mut out);
                return out;
            };
            split_inner(&rest[..e], &mut out);
            rest = &rest[e + end.len()..];
        }
        loop {
            let Some(s) = rest.find(start) else {
                out.normal.push_str(rest);
                return out;
            };
            out.normal.push_str(&rest[..s]);
            rest = &rest[s + start.len()..];
            let Some(e) = rest.find(end) else {
                split_inner(rest, &mut out);
                return out;
            };
            split_inner(&rest[..e], &mut out);
            rest = &rest[e + end.len()..];
        }
    }

    /// SGLang's `Apertus2509Detector.parse_streaming_increment`.
    pub(crate) fn apertus_push(&mut self, chunk: &str) -> Parsed {
        let (start, end) = (self.spec.start, self.spec.end);
        self.buffer.push_str(chunk);
        let mut out = Parsed::default();
        loop {
            if !self.in_reasoning {
                let Some(s) = self.buffer.find(start) else {
                    let cut = self.buffer.len() - partial_tail(&self.buffer, start);
                    out.normal.push_str(&self.buffer[..cut]);
                    self.buffer.drain(..cut);
                    return out;
                };
                out.normal.push_str(&self.buffer[..s]);
                self.buffer.drain(..s + start.len());
                self.in_reasoning = true;
                self.apertus = State::default();
                continue;
            }
            if self.apertus.in_tool {
                let Some(e) = self.buffer.find(TOOL_END) else {
                    let cut = self.buffer.len() - partial_tail(&self.buffer, TOOL_END);
                    out.normal.push_str(&self.buffer[..cut]);
                    self.buffer.drain(..cut);
                    return out;
                };
                let e = e + TOOL_END.len();
                out.normal.push_str(&self.buffer[..e]);
                self.buffer.drain(..e);
                self.apertus.in_tool = false;
                continue;
            }
            let tool = self.buffer.find(TOOL_START);
            let close = self.buffer.find(end);
            match (tool, close) {
                (None, None) => {
                    if self.stream_reasoning {
                        let hold = partial_tail(&self.buffer, end)
                            .max(partial_tail(&self.buffer, TOOL_START));
                        let cut = self.buffer.len() - hold;
                        out.reasoning.push_str(&self.buffer[..cut]);
                        self.buffer.drain(..cut);
                    }
                    return out;
                }
                (t, Some(e)) if t.is_none_or(|t| e <= t) => {
                    let chunk = &self.buffer[..e];
                    if self.stream_reasoning {
                        out.reasoning.push_str(chunk);
                    } else {
                        self.apertus.acc.push_str(chunk);
                        out.reasoning
                            .push_str(&std::mem::take(&mut self.apertus.acc));
                    }
                    self.buffer.drain(..e + end.len());
                    self.in_reasoning = false;
                }
                (Some(t), _) => {
                    let chunk = &self.buffer[..t];
                    if self.stream_reasoning {
                        out.reasoning.push_str(chunk);
                    } else {
                        self.apertus.acc.push_str(chunk);
                    }
                    self.buffer.drain(..t);
                    self.apertus.in_tool = true;
                }
                (None, Some(_)) => unreachable!(),
            }
        }
    }
}
