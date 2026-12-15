//! Reasoning parsers: a port of SGLang's `srt/parser/reasoning_parser.py`.
//!
//! A reasoning model writes its thinking between markers such as
//! `<think>` and `</think>` before the answer. [`ReasoningParser`] splits
//! the generated text into `reasoning_content` and the answer, either all at
//! once ([`ReasoningParser::parse_complete`]) or chunk by chunk while
//! streaming ([`ReasoningParser::push`] then [`ReasoningParser::finish`]).
//!
//! Most formats differ only in their markers and in whether the prompt
//! already opened the block ("forced" reasoning), so one detector serves
//! them, configured by a [`Spec`]. A few formats get small extra rules,
//! named by [`Kind`], each following its SGLang class.

use serde_json::{Map, Value};

mod apertus;
mod gpt_oss;
pub mod harmony;
mod inkling;
mod kimi_k3;
mod muse;
mod template;
#[cfg(test)]
mod tests;

pub use template::ResponseTemplate;

/// Text split into reasoning and answer.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Parsed {
    pub reasoning: String,
    pub normal: String,
}

impl Parsed {
    fn normal(s: impl Into<String>) -> Self {
        Self {
            reasoning: String::new(),
            normal: s.into(),
        }
    }

    fn reasoning(s: impl Into<String>) -> Self {
        Self {
            reasoning: s.into(),
            normal: String::new(),
        }
    }

    fn both(reasoning: impl Into<String>, normal: impl Into<String>) -> Self {
        Self {
            reasoning: reasoning.into(),
            normal: normal.into(),
        }
    }

    /// Appends another result to this one.
    pub fn extend(&mut self, other: Parsed) {
        self.reasoning.push_str(&other.reasoning);
        self.normal.push_str(&other.normal);
    }
}

/// Whether the detector starts inside the reasoning block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Force {
    /// The request decides (the prompt opened the block, or the model's
    /// default reasoning mode says it thinks).
    Request,
    /// Always starts inside (DeepSeek-R1, Step5, `qwen3-thinking`, MiniMax).
    Always,
    /// Never starts inside: the model opens its own block (Kimi, Mistral).
    Never,
}

/// When a request turns reasoning on, if the chat template does not say
/// (SGLang's `reasoning_default` modes, read when the template has no
/// reasoning toggle SGLang can detect).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningDefault {
    /// Always thinks.
    Always,
    /// Thinks unless `chat_template_kwargs[key]` is `false`.
    Toggle(&'static str),
    /// Thinks only when `chat_template_kwargs[key]` is `true`.
    Explicit(&'static str),
    /// Mistral: thinks when `reasoning_effort` is set and not `"none"`.
    Mistral,
    /// Hunyuan: thinks when `reasoning_effort` is set and not `"none"` or
    /// `"no_think"`.
    Hunyuan,
    /// MiniMax-M3: thinks when `chat_template_kwargs.thinking_mode` is
    /// `"enabled"`.
    MiniMaxM3,
    /// IQuest-Q1: thinks unless both `thinking` and `enable_thinking` are
    /// given and false.
    IQuest,
    /// Never thinks unless the prompt opens the block.
    Never,
}

/// Format-specific rules on top of the common detector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// SGLang's `BaseReasoningFormatDetector`.
    Base,
    /// Step5: the template opens the block, so once it closes nothing
    /// reopens it, and only a leading start marker is the model's own.
    Prefilled,
    /// Qwen4: the prompt opens the block (or opens and closes it); only
    /// `</think>` ends it and nothing else is markup.
    Qwen4,
    /// `minimax-append-think`: no parsing; puts `<think>` back in front.
    AppendThink,
    /// MiniMax-M3: a non-thinking reply may open with one stray end marker.
    MiniMaxM3,
    /// Granite: drops the newlines that start the answer after a think
    /// block.
    Granite,
    /// GigaChat 4: prefilled like Step5, and drops trailing `</s>` and
    /// `<|message_sep|>` markers.
    GigaChat4,
    /// Cohere Command 4: the answer sits between `<|START_TEXT|>` and
    /// `<|END_TEXT|>`; a `<|START_ACTION|>` block passes through for the
    /// tool-call parser.
    Cohere,
    /// Mistral: `[THINK]` and `[/THINK]` open and close blocks anywhere, any
    /// number of times, and a stray `[/THINK]` is dropped; markers inside a
    /// `[TOOL_CALLS]` JSON payload are argument text.
    Mistral,
    /// K2 Horizon: the common detector, with markers chosen by the
    /// request's `reasoning_effort` (see [`Spec::for_effort`]).
    K2Horizon,
    /// Apertus 2509: `<|inner_prefix|>` blocks open and close anywhere, and a
    /// `<|tools_prefix|>[ … <|tools_suffix|>` call inside one is answer text.
    Apertus,
    /// Kimi K3: XTML channels; the answer is unwrapped from its `response`
    /// and `message` markers and a `tools` channel passes through.
    KimiK3,
    /// Inkling: typed content blocks, each opened by a control token.
    Inkling,
    /// Muse Glimmer: recipient channels (`to=self` is the reasoning).
    Muse,
    /// A `response_template` grammar (Beam's built-in one, or one given to
    /// [`ReasoningParser::with_response_template`]).
    ResponseTemplate,
    /// gpt-oss: Harmony channels read by [`harmony::HarmonyParser`]
    /// (`analysis` is the reasoning; tool calls pass through raw).
    GptOss,
}

/// One reasoning format.
#[derive(Debug, Clone, Copy)]
pub struct Spec {
    pub start: &'static str,
    pub end: &'static str,
    /// Text the model writes right after the start marker (Gemma 4's
    /// `thought\n`), stripped with it.
    pub label: &'static str,
    /// A tool-call marker that also ends the reasoning block.
    pub tool_start: Option<&'static str>,
    pub force: Force,
    pub default: ReasoningDefault,
    /// SGLang's `force_nonempty_content` default: an unclosed block is the
    /// answer, not reasoning.
    pub nonempty: bool,
    pub kind: Kind,
}

const fn base(start: &'static str, end: &'static str) -> Spec {
    Spec {
        start,
        end,
        label: "",
        tool_start: None,
        force: Force::Request,
        default: ReasoningDefault::Always,
        nonempty: false,
        kind: Kind::Base,
    }
}

const THINK: Spec = base("<think>", "</think>");

const R1: Spec = Spec {
    force: Force::Always,
    ..THINK
};

const QWEN3: Spec = Spec {
    tool_start: Some("<tool_call>"),
    default: ReasoningDefault::Toggle("enable_thinking"),
    ..THINK
};

/// SGLang's `K2V3Detector`: the template opens the block, so the parser is
/// always forced; the markers follow `reasoning_effort` (`high` by default).
const K2_HORIZON: Spec = Spec {
    tool_start: Some("<ifm|tool_call"),
    force: Force::Always,
    kind: Kind::K2Horizon,
    ..base("<ifm|think>", "</ifm|think>")
};

/// The reasoning parser names (`--reasoning-parser`) this port knows.
pub const REASONING_PARSER_NAMES: &[&str] = &[
    "apertus2509",
    "beam",
    "cohere_command4",
    "deepseek-r1",
    "deepseek-v3",
    "deepseek-v4",
    "deepseek-v41",
    "dots",
    "ergo",
    "ernie55",
    "flint",
    "gemma4",
    "gigachat35",
    "gigachat4",
    "glm45",
    "gpt-oss",
    "granite_thinking_parser",
    "hunyuan",
    "interns1",
    "inkling",
    "iquest_q1",
    "k2_horizon",
    "kimi",
    "kimi_k2",
    "kimi_k3",
    "ling3",
    "mimo",
    "minimax",
    "minimax-append-think",
    "minimax-m3",
    "mistral",
    "muse",
    "nanbeige",
    "nemotron_3",
    "poolside_v1",
    "qwen3",
    "qwen3-thinking",
    "qwen4",
    "step3",
    "step3p5",
    "step5",
    "xing4_0",
];

/// The format of a reasoning parser name (case-insensitive).
pub fn spec(name: &str) -> Option<Spec> {
    use ReasoningDefault::*;
    let s = match name.to_ascii_lowercase().as_str() {
        "deepseek-r1" | "step3" | "step3p5" | "gigachat35" => R1,
        "qwen3" | "dots" | "nanbeige" | "interns1" => QWEN3,
        "qwen3-thinking" | "minimax" => Spec {
            force: Force::Always,
            ..QWEN3
        },
        "deepseek-v3" => Spec {
            default: Explicit("thinking"),
            ..QWEN3
        },
        "mimo" | "poolside_v1" => Spec {
            default: Explicit("enable_thinking"),
            ..QWEN3
        },
        "flint" => Spec {
            default: Never,
            ..QWEN3
        },
        "xing4_0" => Spec {
            nonempty: true,
            ..QWEN3
        },
        "qwen4" => Spec {
            default: Toggle("enable_thinking"),
            kind: Kind::Qwen4,
            ..THINK
        },
        "deepseek-v4" | "deepseek-v41" => Spec {
            default: Explicit("thinking"),
            ..THINK
        },
        "glm45" | "nemotron_3" => QWEN3,
        "ling3" => Spec {
            nonempty: true,
            ..QWEN3
        },
        "granite_thinking_parser" => Spec {
            kind: Kind::Granite,
            ..QWEN3
        },
        "step5" => Spec {
            force: Force::Always,
            tool_start: Some("<tool_call>"),
            kind: Kind::Prefilled,
            ..THINK
        },
        "gigachat4" => Spec {
            default: Toggle("reasoning"),
            kind: Kind::GigaChat4,
            ..THINK
        },
        "iquest_q1" => Spec {
            default: IQuest,
            ..THINK
        },
        "hunyuan" => Spec {
            tool_start: Some("<tool_calls>"),
            default: Hunyuan,
            ..THINK
        },
        "kimi" => Spec {
            force: Force::Never,
            ..base("◁think▷", "◁/think▷")
        },
        "kimi_k2" => Spec {
            tool_start: Some("<|tool_calls_section_begin|>"),
            default: Toggle("thinking"),
            ..THINK
        },
        "ernie55" => Spec {
            tool_start: Some("<ernie:tool_call>"),
            default: Toggle("enable_thinking"),
            ..base("<ernie:think>", "</ernie:think>")
        },
        "minimax-append-think" => Spec {
            kind: Kind::AppendThink,
            ..THINK
        },
        "minimax-m3" => Spec {
            default: MiniMaxM3,
            kind: Kind::MiniMaxM3,
            ..base("<mm:think>", "</mm:think>")
        },
        "mistral" => Spec {
            force: Force::Never,
            default: Mistral,
            kind: Kind::Mistral,
            ..base("[THINK]", "[/THINK]")
        },
        "gemma4" => Spec {
            label: "thought\n",
            default: Explicit("enable_thinking"),
            ..base("<|channel>", "<channel|>")
        },
        "ergo" => Spec {
            default: Explicit("thinking"),
            ..base("<ctrl1>", "<ctrl2>")
        },
        "cohere_command4" => Spec {
            kind: Kind::Cohere,
            ..base("<|START_THINKING|>", "<|END_THINKING|>")
        },
        "k2_horizon" => K2_HORIZON,
        "apertus2509" => Spec {
            force: Force::Never,
            kind: Kind::Apertus,
            ..base("<|inner_prefix|>", "<|inner_suffix|>")
        },
        "kimi_k3" => Spec {
            tool_start: Some(kimi_k3::TOOLS_OPEN),
            default: Toggle("thinking"),
            kind: Kind::KimiK3,
            ..base(kimi_k3::THINK_OPEN, kimi_k3::THINK_CLOSE)
        },
        "inkling" => Spec {
            force: Force::Never,
            kind: Kind::Inkling,
            ..base(inkling::CONTENT_THINKING, inkling::END_MESSAGE)
        },
        "muse" => Spec {
            force: Force::Never,
            kind: Kind::Muse,
            ..base(muse::REASONING_START, muse::EOM)
        },
        "beam" => template::BEAM_SPEC,
        // SGLang's `ReasoningParser` always forces gpt-oss.
        "gpt-oss" => Spec {
            force: Force::Always,
            kind: Kind::GptOss,
            ..base(gpt_oss::ANALYSIS_START, gpt_oss::END)
        },
        _ => return None,
    };
    Some(s)
}

impl Spec {
    /// The format for a request's `reasoning_effort`: K2 Horizon has one
    /// marker pair per level (an unsupported level gets the `medium` pair, as
    /// the template's fallback does); other formats are unchanged. SGLang
    /// reads `chat_template_kwargs.reasoning_effort` first, then the request's
    /// `reasoning_effort`.
    pub fn for_effort(self, effort: Option<&str>) -> Spec {
        if self.kind != Kind::K2Horizon {
            return self;
        }
        let (start, end) = match effort {
            None | Some("high") => ("<ifm|think>", "</ifm|think>"),
            Some("low") => ("<ifm|think_faster>", "</ifm|think_faster>"),
            Some(_) => ("<ifm|think_fast>", "</ifm|think_fast>"),
        };
        Spec { start, end, ..self }
    }

    /// Whether a request thinks by the model's default mode, given its
    /// `chat_template_kwargs` and `reasoning_effort` (SGLang's
    /// `_get_reasoning_from_request` when the template gives no toggle).
    pub fn request_thinks(&self, kwargs: &Map<String, Value>, effort: Option<&str>) -> bool {
        use ReasoningDefault::*;
        match self.default {
            Always => true,
            Never => false,
            Toggle(k) => kwargs.get(k) != Some(&Value::Bool(false)),
            Explicit(k) => kwargs.get(k) == Some(&Value::Bool(true)),
            Mistral => effort.is_some_and(|e| e != "none"),
            Hunyuan => effort.is_some_and(|e| e != "none" && e != "no_think"),
            MiniMaxM3 => kwargs.get("thinking_mode").and_then(Value::as_str) == Some("enabled"),
            IQuest => {
                let t = kwargs.get("thinking").filter(|v| !v.is_null());
                let e = kwargs.get("enable_thinking").filter(|v| !v.is_null());
                if t.is_none() && e.is_none() {
                    true
                } else {
                    truthy(t) || truthy(e)
                }
            }
        }
    }

    /// Whether a rendered prompt leaves the model inside the reasoning
    /// block (`Some(true)`), closes the block it opened (`Some(false)`, as
    /// templates do with thinking off), or neither (`None`).
    pub fn prompt_opens(&self, prompt: &str) -> Option<bool> {
        let p = prompt.trim_end();
        let open = format!("{}{}", self.start, self.label);
        if p.ends_with(open.trim_end()) {
            Some(true)
        } else if p.ends_with(self.end) && p.contains(self.start) {
            Some(false)
        } else {
            None
        }
    }

    /// Whether the detector starts inside the block, given what the
    /// request asked for.
    pub fn starts_inside(&self, requested: bool) -> bool {
        match self.force {
            Force::Always => true,
            Force::Never => false,
            Force::Request => requested,
        }
    }
}

fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64() != Some(0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

/// The length of the longest tail of `buf` that is a strict prefix of
/// `token` (SGLang's `_ends_with_partial_token`).
fn partial_tail(buf: &str, token: &str) -> usize {
    if token.is_empty() {
        return 0;
    }
    let max = buf.len().min(token.len() - 1);
    (1..=max)
        .rev()
        .find(|&i| buf.is_char_boundary(buf.len() - i) && token.starts_with(&buf[buf.len() - i..]))
        .unwrap_or(0)
}

const COHERE_TEXT_START: &str = "<|START_TEXT|>";
const COHERE_TEXT_END: &str = "<|END_TEXT|>";
const COHERE_ACTION_START: &str = "<|START_ACTION|>";
const MISTRAL_TOOL_CALLS: &str = "[TOOL_CALLS";
const MISTRAL_ARGS: &str = "[ARGS";

/// The first of `markers` in `text` (the earliest; on a tie the one that
/// sorts first, as SGLang's `min` over `(index, marker)` does), or with
/// `hold` the text up to a tail that may start one.
fn find_marker(text: &str, markers: &[&'static str], hold: bool) -> (usize, Option<&'static str>) {
    let hit = markers
        .iter()
        .filter_map(|m| text.find(m).map(|i| (i, *m)))
        .min();
    if let Some((i, m)) = hit {
        return (i, Some(m));
    }
    let keep = if hold {
        markers
            .iter()
            .map(|m| partial_tail(text, m))
            .max()
            .unwrap_or(0)
    } else {
        0
    };
    (text.len() - keep, None)
}

const GIGACHAT_END_MARKERS: [&str; 2] = ["</s>", "<|message_sep|>"];

/// Splits generated text into reasoning and answer for one format.
#[derive(Debug, Clone)]
pub struct ReasoningParser {
    spec: Spec,
    stream_reasoning: bool,
    nonempty: bool,
    in_reasoning: bool,
    buffer: String,
    stripped_start: bool,
    accumulated: String,
    // Kind-specific state.
    first_chunk_seen: bool,
    lead_buffer: String,
    checked_leading_close: bool,
    content_started: bool,
    reasoning_seen: bool,
    terminal_buffer: String,
    finishing: bool,
    at_output_start: bool,
    reasoning_done: bool,
    saw_text_start: bool,
    saw_text_end: bool,
    action_mode: bool,
    mistral: MistralState,
    apertus: apertus::State,
    k3: kimi_k3::State,
    inkling: inkling::State,
    muse: muse::State,
    template: Option<Box<template::State>>,
    harmony: harmony::HarmonyParser,
}

/// Where a Mistral parser is in a `[TOOL_CALLS]` call (SGLang's
/// `MistralDetector` fields of the same names).
#[derive(Debug, Clone, Default)]
struct MistralState {
    in_tool_header: bool,
    payload_depth: usize,
    payload_in_string: bool,
    payload_escaped: bool,
    pending_reasoning: String,
}

impl ReasoningParser {
    /// A parser for the format `name`. `requested` says whether the request
    /// thinks (see [`Spec::request_thinks`] and [`Spec::prompt_opens`]);
    /// formats that always or never start inside the block ignore it.
    /// `stream_reasoning: false` holds the reasoning back until the block
    /// closes. `force_nonempty` (SGLang's `chat_template_kwargs
    /// .force_nonempty_content`) overrides the format's default.
    pub fn new(
        name: &str,
        requested: bool,
        stream_reasoning: bool,
        force_nonempty: Option<bool>,
    ) -> Option<Self> {
        Some(Self::from_spec(
            spec(name)?,
            requested,
            stream_reasoning,
            force_nonempty,
        ))
    }

    pub fn from_spec(
        spec: Spec,
        requested: bool,
        stream_reasoning: bool,
        force_nonempty: Option<bool>,
    ) -> Self {
        Self {
            in_reasoning: spec.starts_inside(requested),
            spec,
            stream_reasoning,
            nonempty: force_nonempty.unwrap_or(spec.nonempty),
            buffer: String::new(),
            stripped_start: false,
            accumulated: String::new(),
            first_chunk_seen: false,
            lead_buffer: String::new(),
            checked_leading_close: false,
            content_started: false,
            reasoning_seen: false,
            terminal_buffer: String::new(),
            finishing: false,
            at_output_start: true,
            reasoning_done: false,
            saw_text_start: false,
            saw_text_end: false,
            action_mode: false,
            mistral: MistralState::default(),
            apertus: Default::default(),
            k3: Default::default(),
            inkling: Default::default(),
            muse: Default::default(),
            template: template::State::for_spec(&spec),
            harmony: Default::default(),
        }
    }

    pub fn spec(&self) -> &Spec {
        &self.spec
    }

    /// Whether the parser is inside the reasoning block.
    pub fn in_reasoning(&self) -> bool {
        match self.spec.kind {
            Kind::Cohere => !self.reasoning_done,
            Kind::Inkling => self.inkling_in_reasoning(),
            Kind::Muse => self.muse_in_reasoning(),
            Kind::ResponseTemplate => self.template_in_reasoning(),
            _ => self.in_reasoning,
        }
    }

    fn open_marker(&self) -> String {
        format!("{}{}", self.spec.start, self.spec.label)
    }

    fn find_tool_start(&self, text: &str) -> Option<usize> {
        self.spec.tool_start.and_then(|t| text.find(t))
    }

    fn swap_if_empty(&self, mut r: Parsed) -> Parsed {
        if self.nonempty && r.normal.is_empty() {
            std::mem::swap(&mut r.normal, &mut r.reasoning);
        }
        r
    }

    // -----------------------------------------------------------------
    // One-shot parsing

    /// Parses a whole generation at once.
    pub fn parse_complete(&mut self, text: &str) -> Parsed {
        match self.spec.kind {
            Kind::AppendThink => Parsed::normal(format!("{}{text}", self.spec.start)),
            Kind::MiniMaxM3 => {
                let mut text = text;
                if !self.in_reasoning {
                    if let Some(rest) = text.trim_start().strip_prefix(self.spec.end) {
                        text = rest;
                    }
                }
                let r = self.base_complete(text);
                self.swap_if_empty(r)
            }
            Kind::Granite => {
                let mut r = self.base_complete(text);
                let end_present = text.contains(self.spec.end);
                let content_absent = end_present && r.normal.is_empty();
                if end_present && !r.normal.is_empty() {
                    r.normal = r.normal.trim_start_matches('\n').to_string();
                }
                if self.nonempty && r.normal.is_empty() && (content_absent || !end_present) {
                    std::mem::swap(&mut r.normal, &mut r.reasoning);
                }
                r
            }
            Kind::Qwen4 => {
                if !self.in_reasoning {
                    return self.swap_if_empty(Parsed::normal(text));
                }
                let text = text.strip_prefix(self.spec.start).unwrap_or(text);
                let r = match text.split_once(self.spec.end) {
                    Some((a, b)) => Parsed::both(a, b),
                    None => Parsed::reasoning(text),
                };
                self.swap_if_empty(r)
            }
            Kind::GigaChat4 => {
                let text = strip_gigachat_tail(text);
                if !self.in_reasoning {
                    return self.swap_if_empty(Parsed::normal(text));
                }
                let text = text.strip_prefix(self.spec.start).unwrap_or(text);
                let r = match text.split_once(self.spec.end) {
                    Some((a, b)) => Parsed::both(a, b),
                    None => Parsed::reasoning(text),
                };
                self.swap_if_empty(r)
            }
            Kind::Cohere => {
                let r = self.cohere_complete(text);
                self.swap_if_empty(r)
            }
            Kind::Mistral => {
                let r = self.mistral_split(text, false);
                self.swap_if_empty(r)
            }
            Kind::Apertus => {
                let r = self.apertus_complete(text);
                self.swap_if_empty(r)
            }
            Kind::KimiK3 => self.kimi_k3_complete(text),
            Kind::Inkling => self.inkling_complete(text),
            Kind::Muse => self.muse_complete(text),
            Kind::ResponseTemplate => self.template_complete(text),
            Kind::GptOss => self.gpt_oss_complete(text),
            Kind::Base | Kind::Prefilled | Kind::K2Horizon => {
                let r = if self.spec.kind == Kind::Prefilled && !self.in_reasoning {
                    Parsed::normal(text)
                } else {
                    self.base_complete(text)
                };
                self.swap_if_empty(r)
            }
        }
    }

    /// SGLang's `BaseReasoningFormatDetector._detect_and_parse_impl`.
    fn base_complete(&self, text: &str) -> Parsed {
        if !(self.in_reasoning || text.contains(self.spec.start)) {
            return Parsed::normal(text);
        }
        let open = self.open_marker();
        let mut t = text;
        while let Some(rest) = t.strip_prefix(open.as_str()) {
            t = rest;
        }
        let end_idx = t.find(self.spec.end);
        if let Some(tool) = self.find_tool_start(t) {
            if end_idx.is_none_or(|e| tool < e) {
                return Parsed::both(&t[..tool], &t[tool..]);
            }
        }
        match end_idx {
            Some(e) => Parsed::both(&t[..e], &t[e + self.spec.end.len()..]),
            None => Parsed::reasoning(t),
        }
    }

    fn cohere_complete(&self, text: &str) -> Parsed {
        let end = text.find(self.spec.end);
        let (reasoning, rest) = if let Some(e) = end {
            (&text[..e], &text[e + self.spec.end.len()..])
        } else if let Some(s) = text.find(COHERE_TEXT_START) {
            (&text[..s], &text[s..])
        } else if let Some(a) = text.find(COHERE_ACTION_START) {
            (&text[..a], &text[a..])
        } else {
            (text, "")
        };
        let reasoning = reasoning
            .strip_prefix(self.open_marker().as_str())
            .unwrap_or(reasoning);
        Parsed::both(reasoning, cohere_strip_text(rest))
    }

    // -----------------------------------------------------------------
    // Streaming

    /// Parses the next streamed chunk.
    pub fn push(&mut self, chunk: &str) -> Parsed {
        match self.spec.kind {
            Kind::AppendThink => {
                if !self.first_chunk_seen {
                    self.first_chunk_seen = true;
                    return Parsed::normal(format!("{}{chunk}", self.spec.start));
                }
                Parsed::normal(chunk)
            }
            Kind::MiniMaxM3 => {
                let mut chunk = chunk.to_string();
                if !self.checked_leading_close && !self.in_reasoning {
                    self.lead_buffer.push_str(&chunk);
                    let stripped = self.lead_buffer.trim_start();
                    // Wait while the text could still become the marker
                    // (SGLang relies on it being one token).
                    if stripped.is_empty()
                        || (self.spec.end.starts_with(stripped) && stripped != self.spec.end)
                    {
                        return Parsed::default();
                    }
                    self.checked_leading_close = true;
                    chunk = match stripped.strip_prefix(self.spec.end) {
                        Some(rest) => rest.to_string(),
                        None => self.lead_buffer.clone(),
                    };
                    self.lead_buffer.clear();
                    if chunk.is_empty() {
                        return Parsed::default();
                    }
                }
                self.push_tracked(&chunk)
            }
            Kind::Granite => {
                let was = self.in_reasoning;
                let mut r = self.push_tracked(chunk);
                if was || self.in_reasoning || self.stripped_start || !r.reasoning.is_empty() {
                    self.reasoning_seen = true;
                }
                if self.reasoning_seen && !self.content_started && !r.normal.is_empty() {
                    r.normal = r.normal.trim_start_matches('\n').to_string();
                    if !r.normal.is_empty() {
                        self.content_started = true;
                    }
                }
                r
            }
            Kind::Cohere => self.cohere_push(chunk),
            Kind::Apertus => self.apertus_push(chunk),
            Kind::KimiK3 => self.kimi_k3_push(chunk),
            Kind::Inkling => self.inkling_push(chunk),
            Kind::Muse => self.muse_push(chunk),
            Kind::ResponseTemplate => self.template_push(chunk),
            Kind::GptOss => self.gpt_oss_push(chunk),
            _ => self.push_tracked(chunk),
        }
    }

    /// SGLang's `parse_streaming_increment`: the impl plus the bookkeeping
    /// for `force_nonempty_content`.
    fn push_tracked(&mut self, chunk: &str) -> Parsed {
        let r = match self.spec.kind {
            Kind::Prefilled => self.prefilled_push(chunk),
            Kind::Qwen4 => self.qwen4_push(chunk),
            Kind::GigaChat4 => self.gigachat_push(chunk),
            Kind::Mistral => self.mistral_push(chunk),
            _ => self.base_push(chunk),
        };
        if self.nonempty {
            if self.in_reasoning {
                self.accumulated.push_str(&r.reasoning);
            } else {
                self.accumulated.clear();
            }
        }
        r
    }

    fn prefilled_push(&mut self, chunk: &str) -> Parsed {
        if !self.in_reasoning {
            return Parsed::normal(chunk);
        }
        let pending = format!("{}{chunk}", self.buffer);
        if !(pending.starts_with(self.spec.start) || self.spec.start.starts_with(&pending)) {
            self.stripped_start = true;
        }
        self.base_push(chunk)
    }

    fn qwen4_push(&mut self, chunk: &str) -> Parsed {
        if !self.in_reasoning {
            return Parsed::normal(chunk);
        }
        let mut cur = format!("{}{chunk}", self.buffer);
        if self.at_output_start {
            if self.spec.start.starts_with(&cur) && cur != self.spec.start {
                self.buffer = cur;
                return Parsed::default();
            }
            if let Some(rest) = cur.strip_prefix(self.spec.start) {
                cur = rest.to_string();
            }
            self.at_output_start = false;
        }
        if let Some((a, b)) = cur.split_once(self.spec.end) {
            self.buffer.clear();
            self.in_reasoning = false;
            return Parsed::both(a, b);
        }
        if !self.stream_reasoning {
            self.buffer = cur;
            return Parsed::default();
        }
        let hold = partial_tail(&cur, self.spec.end);
        let cut = cur.len() - hold;
        self.buffer = cur[cut..].to_string();
        cur.truncate(cut);
        Parsed::reasoning(cur)
    }

    fn gigachat_push(&mut self, chunk: &str) -> Parsed {
        let mut text = std::mem::take(&mut self.terminal_buffer) + chunk;
        if !self.finishing {
            let hold = GIGACHAT_END_MARKERS
                .iter()
                .map(|m| partial_tail(&text, m))
                .max()
                .unwrap_or(0);
            let mut end = text.len() - hold;
            end = gigachat_tail_start(&text[..end]).unwrap_or(end);
            self.terminal_buffer = text[end..].to_string();
            text.truncate(end);
        }
        if !self.in_reasoning {
            return Parsed::normal(text);
        }
        let pending = format!("{}{text}", self.buffer);
        if !(pending.starts_with(self.spec.start) || self.spec.start.starts_with(&pending)) {
            self.stripped_start = true;
        }
        self.base_push(&text)
    }

    /// SGLang's `BaseReasoningFormatDetector._parse_streaming_increment_impl`.
    fn base_push(&mut self, chunk: &str) -> Parsed {
        self.buffer.push_str(chunk);
        let mut cur = self.buffer.clone();
        let open = self.open_marker();

        let mut tokens = vec![open.as_str(), self.spec.end];
        if let Some(t) = self.spec.tool_start {
            tokens.push(t);
        }
        if tokens.iter().any(|t| t.starts_with(&cur) && *t != cur) {
            return Parsed::default();
        }

        if !self.stripped_start {
            if let Some(i) = cur.find(open.as_str()) {
                cur.replace_range(i..i + open.len(), "");
                self.buffer = cur.clone();
                self.stripped_start = true;
                self.in_reasoning = true;
            }
        }

        let end_idx = if self.in_reasoning {
            cur.find(self.spec.end)
        } else {
            None
        };
        let tool_idx = if self.in_reasoning {
            self.find_tool_start(&cur)
        } else {
            None
        };

        if let Some(e) = end_idx {
            if tool_idx.is_none_or(|t| e < t) {
                self.buffer.clear();
                self.in_reasoning = false;
                return Parsed::both(&cur[..e], &cur[e + self.spec.end.len()..]);
            }
        }

        if self.in_reasoning {
            if let Some(t) = tool_idx {
                self.buffer.clear();
                self.in_reasoning = false;
                return Parsed::both(&cur[..t], &cur[t..]);
            }
            if !self.stream_reasoning {
                return Parsed::default();
            }
            let mut hold_tokens = vec![self.spec.end];
            if let Some(t) = self.spec.tool_start {
                hold_tokens.push(t);
            }
            if !self.stripped_start {
                hold_tokens.push(open.as_str());
            }
            let hold = hold_tokens
                .iter()
                .map(|t| partial_tail(&cur, t))
                .max()
                .unwrap_or(0);
            let cut = cur.len() - hold;
            self.buffer = cur[cut..].to_string();
            return Parsed::reasoning(&cur[..cut]);
        }

        self.buffer.clear();
        Parsed::normal(cur)
    }

    fn cohere_push(&mut self, chunk: &str) -> Parsed {
        self.buffer.push_str(chunk);
        if self.at_output_start && !self.reasoning_done {
            // Some checkpoints echo the start marker the template wrote;
            // SGLang strips it only in the one-shot parse.
            let open = self.open_marker();
            if open.starts_with(self.buffer.as_str()) && self.buffer != open {
                return Parsed::default();
            }
            if let Some(rest) = self.buffer.strip_prefix(open.as_str()) {
                self.buffer = rest.to_string();
            }
            self.at_output_start = false;
        }
        let mut buf = self.buffer.clone();
        let markers = [self.spec.end, COHERE_TEXT_START, COHERE_ACTION_START];
        if !self.reasoning_done {
            let first = markers
                .iter()
                .enumerate()
                .filter_map(|(k, m)| buf.find(m).map(|p| (p, k)))
                .min();
            let Some((pos, k)) = first else {
                if !self.stream_reasoning {
                    return Parsed::default();
                }
                let keep = markers.iter().map(|m| m.len()).max().unwrap_or(1) - 1;
                if buf.len() > keep {
                    let mut cut = buf.len() - keep;
                    while !buf.is_char_boundary(cut) {
                        cut -= 1;
                    }
                    self.buffer = buf[cut..].to_string();
                    return Parsed::reasoning(&buf[..cut]);
                }
                return Parsed::default();
            };
            let reasoning = buf[..pos].to_string();
            self.buffer = if k == 0 {
                buf[pos + markers[0].len()..].to_string()
            } else {
                buf[pos..].to_string()
            };
            self.reasoning_done = true;
            self.in_reasoning = false;
            if !reasoning.is_empty() {
                // SGLang returns here and handles the rest on the next
                // chunk; this port goes on so a final chunk is not lost.
                let mut r = Parsed::reasoning(reasoning);
                r.extend(self.cohere_after(String::new()));
                return r;
            }
            buf = self.buffer.clone();
            self.buffer.clear();
            return self.cohere_after(buf);
        }
        self.buffer.clear();
        self.cohere_after(buf)
    }

    /// The part of the Cohere state machine after the reasoning closed.
    /// `buf` is the new text; the held buffer is prepended.
    fn cohere_after(&mut self, buf: String) -> Parsed {
        let mut buf = std::mem::take(&mut self.buffer) + &buf;
        if self.action_mode {
            return Parsed::normal(buf);
        }
        if !self.saw_text_start {
            let s = buf.find(COHERE_TEXT_START);
            let a = buf.find(COHERE_ACTION_START);
            match (s, a) {
                (None, None) => {
                    let keep = COHERE_TEXT_START.len().max(COHERE_ACTION_START.len()) - 1;
                    if buf.len() > keep {
                        let mut cut = buf.len() - keep;
                        while !buf.is_char_boundary(cut) {
                            cut -= 1;
                        }
                        self.buffer = buf[cut..].to_string();
                    } else {
                        self.buffer = buf;
                    }
                    return Parsed::default();
                }
                (Some(s), a) if a.is_none_or(|a| s < a) => {
                    buf = buf[s + COHERE_TEXT_START.len()..].to_string();
                    self.saw_text_start = true;
                }
                (_, Some(a)) => {
                    self.action_mode = true;
                    return Parsed::normal(&buf[a..]);
                }
                _ => unreachable!(),
            }
        }
        if self.saw_text_start && !self.saw_text_end {
            if let Some(e) = buf.find(COHERE_TEXT_END) {
                self.saw_text_end = true;
                return Parsed::normal(&buf[..e]);
            }
            let hold = partial_tail(&buf, COHERE_TEXT_END);
            let cut = buf.len() - hold;
            self.buffer = buf[cut..].to_string();
            return Parsed::normal(&buf[..cut]);
        }
        Parsed::default()
    }

    /// Flushes what is still held when the stream ends.
    pub fn finish(&mut self) -> Parsed {
        match self.spec.kind {
            Kind::AppendThink => Parsed::default(),
            Kind::Cohere => {
                let buf = std::mem::take(&mut self.buffer);
                let r = if !self.reasoning_done {
                    let open = self.open_marker();
                    Parsed::reasoning(buf.strip_prefix(open.as_str()).unwrap_or(&buf))
                } else if self.saw_text_start && !self.saw_text_end {
                    Parsed::normal(buf)
                } else {
                    return Parsed::default();
                };
                self.swap_if_empty(r)
            }
            Kind::GigaChat4 => {
                self.finishing = true;
                self.terminal_buffer = strip_gigachat_tail(&self.terminal_buffer).to_string();
                let mut r = self.push_tracked("");
                r.extend(self.base_finish());
                r
            }
            Kind::MiniMaxM3 if !self.lead_buffer.is_empty() => {
                // Only whitespace was seen.
                let lead = std::mem::take(&mut self.lead_buffer);
                let mut r = self.push_tracked(&lead);
                r.extend(self.base_finish());
                r
            }
            Kind::Mistral => {
                let pending = std::mem::take(&mut self.mistral.pending_reasoning);
                self.buffer.insert_str(0, &pending);
                self.base_finish()
            }
            Kind::KimiK3 => self.kimi_k3_finish(),
            Kind::Inkling => self.inkling_finish(),
            Kind::Muse => self.muse_finish(),
            Kind::ResponseTemplate => self.template_finish(),
            Kind::GptOss => self.gpt_oss_finish(),
            _ => self.base_finish(),
        }
    }

    // -----------------------------------------------------------------
    // Mistral (SGLang's `MistralDetector`)

    fn mistral_push(&mut self, chunk: &str) -> Parsed {
        let text = std::mem::take(&mut self.buffer) + chunk;
        let mut r = self.mistral_split(&text, true);
        if !self.stream_reasoning {
            self.mistral.pending_reasoning += &std::mem::take(&mut r.reasoning);
            if !self.in_reasoning {
                r.reasoning = std::mem::take(&mut self.mistral.pending_reasoning);
            }
        }
        r
    }

    /// SGLang's `MistralDetector._split`: content goes to the side the last
    /// marker chose; with `hold`, a tail that may start a marker waits in the
    /// buffer.
    fn mistral_split(&mut self, text: &str, hold: bool) -> Parsed {
        let mut r = Parsed::default();
        let mut text = text;
        while !text.is_empty() {
            let (end, marker) = self.mistral_scan(text, hold);
            if self.in_reasoning {
                r.reasoning.push_str(&text[..end]);
            } else {
                r.normal.push_str(&text[..end]);
            }
            text = &text[end..];
            match marker {
                Some(m) => {
                    text = &text[m.len()..];
                    self.mistral_enter(m, &mut r.normal);
                }
                None if end == 0 => break,
                None => {}
            }
        }
        self.buffer = text.to_string();
        r
    }

    /// Length of the content before the next marker, and that marker; no
    /// marker for a held-back tail or where a tool-call payload starts or
    /// ends.
    fn mistral_scan(&mut self, text: &str, hold: bool) -> (usize, Option<&'static str>) {
        let (start, end) = (self.spec.start, self.spec.end);
        if self.in_reasoning {
            return find_marker(text, &[start, end], hold);
        }
        if self.mistral.payload_depth > 0 {
            return self.mistral_scan_payload(text, hold);
        }
        if !self.mistral.in_tool_header {
            return find_marker(text, &[start, end, MISTRAL_TOOL_CALLS], hold);
        }
        let (stop, marker) =
            find_marker(text, &[start, end, MISTRAL_TOOL_CALLS, MISTRAL_ARGS], hold);
        match text[..stop].find(['{', '[']) {
            None => (stop, marker),
            Some(p) => {
                self.mistral.in_tool_header = false;
                self.mistral.payload_depth = 1;
                (p + 1, None)
            }
        }
    }

    fn mistral_scan_payload(&mut self, text: &str, hold: bool) -> (usize, Option<&'static str>) {
        let st = &mut self.mistral;
        for (i, ch) in text.char_indices() {
            if st.payload_in_string {
                if st.payload_escaped {
                    st.payload_escaped = false;
                } else if ch == '\\' {
                    st.payload_escaped = true;
                } else if ch == '"' {
                    st.payload_in_string = false;
                }
                continue;
            }
            if ch == '[' {
                // Outside strings a marker is not JSON, so it still ends a
                // malformed payload.
                let rest = &text[i..];
                for marker in [self.spec.start, self.spec.end] {
                    if rest.starts_with(marker) {
                        return (i, Some(marker));
                    }
                    if hold && rest.len() < marker.len() && marker.starts_with(rest) {
                        return (i, None);
                    }
                }
            }
            match ch {
                '"' => st.payload_in_string = true,
                '{' | '[' => st.payload_depth += 1,
                '}' | ']' => {
                    st.payload_depth -= 1;
                    if st.payload_depth == 0 {
                        return (i + 1, None);
                    }
                }
                _ => {}
            }
        }
        (text.len(), None)
    }

    fn mistral_enter(&mut self, marker: &str, normal: &mut String) {
        if marker == MISTRAL_TOOL_CALLS || marker == MISTRAL_ARGS {
            normal.push_str(marker);
            self.mistral.in_tool_header = true;
            return;
        }
        self.in_reasoning = marker == self.spec.start;
        self.mistral.in_tool_header = false;
        self.mistral.payload_depth = 0;
        self.mistral.payload_in_string = false;
        self.mistral.payload_escaped = false;
    }

    fn base_finish(&mut self) -> Parsed {
        if !self.in_reasoning {
            return Parsed::normal(std::mem::take(&mut self.buffer));
        }
        let mut buf = std::mem::take(&mut self.buffer);
        if !matches!(self.spec.kind, Kind::Qwen4 | Kind::GigaChat4) {
            let open = self.open_marker();
            if let Some(rest) = buf.strip_prefix(open.as_str()) {
                buf = rest.to_string();
            }
        }
        if self.nonempty {
            let normal = std::mem::take(&mut self.accumulated) + &buf;
            return Parsed::normal(normal);
        }
        Parsed::reasoning(buf)
    }
}

fn cohere_strip_text(raw: &str) -> String {
    if raw.is_empty() {
        return String::new();
    }
    let Some(s) = raw.find(COHERE_TEXT_START) else {
        return if raw.contains(COHERE_ACTION_START) {
            raw.to_string()
        } else {
            String::new()
        };
    };
    let tail = &raw[s + COHERE_TEXT_START.len()..];
    match tail.find(COHERE_TEXT_END) {
        Some(e) => tail[..e].to_string(),
        None => tail.to_string(),
    }
}

/// Where a trailing run of GigaChat end markers (and whitespace after it)
/// starts, if `text` ends with one.
fn gigachat_tail_start(text: &str) -> Option<usize> {
    let mut end = text.trim_end().len();
    let mut start = None;
    'outer: loop {
        for m in GIGACHAT_END_MARKERS {
            if text[..end].ends_with(m) {
                end -= m.len();
                start = Some(end);
                continue 'outer;
            }
        }
        break;
    }
    start
}

fn strip_gigachat_tail(text: &str) -> &str {
    match gigachat_tail_start(text) {
        Some(i) => &text[..i],
        None => text,
    }
}
