//! Inkling (SGLang's `InklingDetector`): the model writes typed content
//! blocks, each opened by a control token and closed by `<|end_message|>`:
//!
//! ```text
//! <|message_model|><|content_thinking|>reasoning<|end_message|>
//! <|message_model|><|content_text|>answer<|end_message|>
//! <|content_model_end_sampling|>
//! ```
//!
//! Thinking blocks are reasoning, text blocks are the answer, and tool
//! invocation blocks pass through with their framing for the tool-call
//! parser. The request's thinking switch and `force_nonempty_content` play
//! no part.

use crate::{partial_tail, Parsed, ReasoningParser};

const MESSAGE_MODEL: &str = "<|message_model|>";
const CONTENT_TEXT: &str = "<|content_text|>";
pub(crate) const CONTENT_THINKING: &str = "<|content_thinking|>";
const CONTENT_MODEL_END_SAMPLING: &str = "<|content_model_end_sampling|>";
pub(crate) const END_MESSAGE: &str = "<|end_message|>";
const CONTENT_INVOKE_TOOL_JSON: &str = "<|content_invoke_tool_json|>";
const CONTENT_INVOKE_TOOL_TEXT: &str = "<|content_invoke_tool_text|>";

/// `INKLING_CONTROL_TOKENS`: every framing token, plus control tokens with
/// no framing id. None is a prefix of another.
const CONTROL_TOKENS: [&str; 18] = [
    "<|endoftext|>",
    "<|message_user|>",
    MESSAGE_MODEL,
    "<|message_system|>",
    "<|message_tool|>",
    CONTENT_TEXT,
    "<|content_image|>",
    CONTENT_MODEL_END_SAMPLING,
    CONTENT_THINKING,
    END_MESSAGE,
    "<|content_audio_input|>",
    "<|content_tool_error|>",
    "<|content_xml|>",
    "<|audio_end|>",
    CONTENT_INVOKE_TOOL_JSON,
    CONTENT_INVOKE_TOOL_TEXT,
    "<|content_invoke_tool|>",
    "<|model_trigger_generation|>",
];

/// The open block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Block {
    Reasoning,
    Content,
    Tool,
    /// After `<|message_model|>`, before the content token.
    Header,
}

/// Parsing state; the common buffer holds a control token split across
/// chunks.
#[derive(Debug, Clone, Default)]
pub(crate) struct State {
    block: Option<Block>,
    pending_header: String,
    /// Reasoning held back under `stream_reasoning: false`.
    pending_reasoning: String,
}

/// The first control token in `text` at or after `from`.
fn next_control(text: &str, from: usize) -> Option<(usize, &'static str)> {
    let mut at = from;
    while let Some(i) = text[at..].find("<|") {
        let i = at + i;
        if let Some(t) = CONTROL_TOKENS.iter().find(|t| text[i..].starts_with(*t)) {
            return Some((i, t));
        }
        at = i + 2;
    }
    None
}

impl ReasoningParser {
    pub(crate) fn inkling_in_reasoning(&self) -> bool {
        self.inkling.block == Some(Block::Reasoning)
    }

    /// SGLang's `InklingDetector.detect_and_parse`: parses from a fresh
    /// state, and leaves the state fresh.
    pub(crate) fn inkling_complete(&mut self, text: &str) -> Parsed {
        self.buffer.clear();
        self.inkling = State::default();
        let mut r = self.inkling_blocks(text);
        let st = std::mem::take(&mut self.inkling);
        if st.block == Some(Block::Reasoning) && !self.stream_reasoning {
            r.reasoning.push_str(&st.pending_reasoning);
        }
        r
    }

    pub(crate) fn inkling_push(&mut self, chunk: &str) -> Parsed {
        let mut text = std::mem::take(&mut self.buffer) + chunk;
        let hold = CONTROL_TOKENS
            .iter()
            .map(|t| partial_tail(&text, t))
            .max()
            .unwrap_or(0);
        self.buffer = text.split_off(text.len() - hold);
        self.inkling_blocks(&text)
    }

    /// Flushes reasoning held under `stream_reasoning: false`; a split
    /// control token still held is dropped, as SGLang does.
    pub(crate) fn inkling_finish(&mut self) -> Parsed {
        let st = std::mem::take(&mut self.inkling);
        self.buffer.clear();
        if st.block == Some(Block::Reasoning) && !self.stream_reasoning {
            return Parsed::reasoning(st.pending_reasoning);
        }
        Parsed::default()
    }

    fn inkling_emit(&mut self, text: &str, out: &mut Parsed) {
        match self.inkling.block {
            Some(Block::Reasoning) if self.stream_reasoning => out.reasoning.push_str(text),
            Some(Block::Reasoning) => self.inkling.pending_reasoning.push_str(text),
            Some(Block::Header) => self.inkling.pending_header.push_str(text),
            Some(Block::Content | Block::Tool) | None => out.normal.push_str(text),
        }
    }

    fn inkling_flush_reasoning(&mut self, out: &mut Parsed) {
        if self.inkling.block == Some(Block::Reasoning) && !self.stream_reasoning {
            out.reasoning
                .push_str(&std::mem::take(&mut self.inkling.pending_reasoning));
        }
    }

    /// SGLang's `InklingDetector._parse_blocks`.
    fn inkling_blocks(&mut self, text: &str) -> Parsed {
        let mut out = Parsed::default();
        let mut pos = 0;
        while let Some((i, token)) = next_control(text, pos) {
            self.inkling_emit(&text[pos..i], &mut out);
            pos = i + token.len();
            let block = self.inkling.block;
            if token == MESSAGE_MODEL {
                if matches!(block, None | Some(Block::Header)) {
                    self.inkling_flush_reasoning(&mut out);
                    self.inkling.pending_header.clear();
                    self.inkling.block = Some(Block::Header);
                } else {
                    // Inside an open block it is text the model wrote.
                    self.inkling_emit(token, &mut out);
                }
            } else if token == CONTENT_INVOKE_TOOL_JSON || token == CONTENT_INVOKE_TOOL_TEXT {
                self.inkling_flush_reasoning(&mut out);
                if block == Some(Block::Header) {
                    out.normal.push_str(MESSAGE_MODEL);
                    out.normal
                        .push_str(&std::mem::take(&mut self.inkling.pending_header));
                }
                out.normal.push_str(token);
                self.inkling.block = Some(Block::Tool);
            } else if block == Some(Block::Tool) {
                out.normal.push_str(token);
                if token == END_MESSAGE || token == CONTENT_MODEL_END_SAMPLING {
                    self.inkling.block = None;
                }
            } else if token == CONTENT_THINKING || token == CONTENT_TEXT {
                self.inkling_flush_reasoning(&mut out);
                self.inkling.pending_header.clear();
                self.inkling.block = Some(if token == CONTENT_THINKING {
                    Block::Reasoning
                } else {
                    Block::Content
                });
            } else if token == END_MESSAGE || token == CONTENT_MODEL_END_SAMPLING {
                self.inkling_flush_reasoning(&mut out);
                self.inkling.pending_header.clear();
                self.inkling.block = None;
            }
            // Any other control token is dropped.
        }
        self.inkling_emit(&text[pos..], &mut out);
        out
    }
}
