//! gpt-oss (SGLang's `GptOssDetector` in `reasoning_parser.py`): the output
//! is read through [`HarmonyParser`]. The `analysis` channel is the
//! reasoning; normal text and tool calls are the answer, a tool call with
//! its structural tokens so the `gpt-oss` tool-call parser can read it.
//!
//! SGLang always forces this parser into reasoning and never leaves it, so
//! the base `finish` has nothing to flush: text the Harmony parser still
//! holds when the stream ends (an unfinished commentary or tool-call block)
//! is dropped. `stream_reasoning` is not read, as in SGLang.

use crate::harmony::{Event, EventKind};
use crate::{Parsed, ReasoningParser};

/// The detector's `think_start_token` and `think_end_token`.
pub(crate) const ANALYSIS_START: &str = "<|channel|>analysis<|message|>";
pub(crate) const END: &str = "<|end|>";

/// Reasoning from the reasoning events; normal text from the normal ones and
/// the raw text of the tool calls, in order.
fn split(events: &[Event]) -> Parsed {
    let mut out = Parsed::default();
    for e in events {
        match e.kind {
            EventKind::Reasoning => out.reasoning.push_str(&e.content),
            EventKind::Normal => out.normal.push_str(&e.content),
            EventKind::ToolCall => out.normal.push_str(e.raw_or_content()),
        }
    }
    out
}

impl ReasoningParser {
    /// `detect_and_parse`: the text, then an empty chunk to flush the
    /// Harmony buffer.
    pub(crate) fn gpt_oss_complete(&mut self, text: &str) -> Parsed {
        let mut events = self.harmony.parse(text);
        events.extend(self.harmony.parse(""));
        let r = split(&events);
        self.swap_if_empty(r)
    }

    /// `parse_streaming_increment`.
    pub(crate) fn gpt_oss_push(&mut self, chunk: &str) -> Parsed {
        let events = self.harmony.parse(chunk);
        split(&events)
    }

    /// The base `finish`: still inside reasoning with an empty buffer, so
    /// nothing (also under `force_nonempty_content`, whose reasoning the
    /// overridden streaming never accumulates).
    pub(crate) fn gpt_oss_finish(&mut self) -> Parsed {
        Parsed::default()
    }
}
