//! `response_template` reasoning (SGLang's `ResponseTemplateReasoningDetector`
//! with its `ResponseTemplateStreamAdapter` and the HuggingFace
//! `ResponseParser` it drives), and Beam, which is that detector with a
//! built-in template (`BeamReasoningDetector`).
//!
//! A template names the regions of an assistant message (`thinking`,
//! `content`, `tool_calls`) by the delimiters that open and close them.
//! The parser streams text into the open region and, when a delimiter may
//! still be growing at the end of the text so far, holds the text from its
//! start back. Thinking is reasoning; the answer and the raw text of tool
//! regions, delimiters included, are the answer.
//!
//! Only what decides the reasoning split is ported: region values (the
//! parsed tool calls, the stripped text) are not computed, since the
//! reasoning detector routes a region's raw text whether its value parses
//! or not. Delimiter patterns use Rust's `regex` syntax, so a pattern that
//! needs look-around is refused.

use std::sync::{Arc, OnceLock};

use regex::Regex;
use regex_automata::dfa::{dense, Automaton};
use regex_automata::{Anchored, Input, MatchKind};
use serde_json::{json, Map, Value};

use crate::{Force, Kind, Parsed, ReasoningDefault, ReasoningParser, Spec};

const THINKING: &str = "thinking";
const REASONING_CONTENT: &str = "reasoning_content";
const CONTENT: &str = "content";
const TOOLS: &str = "tool_calls";
/// The bound on literals expanded from one delimiter pattern.
const MAX_LITERALS: usize = 16;

/// Beam's thinking markers, which its [`Spec`] reports.
const BEAM_THINK_OPEN: &str = "<|channel|>analysis<|message|>";
const BEAM_THINK_CLOSE: &str = "<|end|><|start|>assistant";

/// `beam`: Beam's built-in template (SGLang's `BEAM_RESPONSE_TEMPLATE`).
pub(crate) const BEAM_SPEC: Spec = Spec {
    start: BEAM_THINK_OPEN,
    end: BEAM_THINK_CLOSE,
    label: "",
    tool_start: None,
    force: Force::Never,
    default: ReasoningDefault::Always,
    nonempty: false,
    kind: Kind::ResponseTemplate,
};

fn beam_template() -> Arc<ResponseTemplate> {
    static BEAM: OnceLock<Arc<ResponseTemplate>> = OnceLock::new();
    BEAM.get_or_init(|| {
        let t = json!({
            "defaults": {"role": "assistant"},
            "start_anchor_pattern": r"<\|start\|>assistant",
            "fields": {
                "thinking": {
                    "open": BEAM_THINK_OPEN,
                    "close": BEAM_THINK_CLOSE,
                    "content": "text",
                },
                "content": {
                    "open": "<|channel|>final<|message|>",
                    "close": ["<|return|>", "<|end|>", "<|call|>"],
                    "content": "text",
                },
                "tool_calls": {
                    "open_pattern": concat!(
                        r" to=(?P<name>[^\s<]+)",
                        r"<\|channel\|>analysis <\|constrain\|>xml<\|message\|>"
                    ),
                    "close": ["<|end|><|start|>assistant", "<|call|>"],
                    "repeats": true,
                    "content": "xml-inline",
                    "content_args": {
                        "tag_pattern": concat!(
                            r#"<rfl:parameter name="(?P<key>[^"]+)">"#,
                            r#"\n(?P<value>.*?)\n(?:</rfl:parameter>|(?=<rfl:parameter name="))"#
                        ),
                        "value_parser": {"name": "text", "args": {"strip": false}},
                    },
                    "transform": {
                        "type": "function",
                        "function": {"name": "{name}", "arguments": "{content}"},
                    },
                },
            },
        });
        Arc::new(ResponseTemplate::from_json(&t).expect("Beam's template is valid"))
    })
    .clone()
}

/// A region delimiter: literals or a pattern (SGLang's `_compile_anchor`).
#[derive(Debug)]
struct Delim {
    re: Regex,
    /// Anchored, with every match kept, so a dead state means no match can
    /// start here: the `regex` module's partial matching.
    dfa: dense::DFA<Vec<u32>>,
    literals: Option<Vec<String>>,
    /// One literal is a strict prefix of another, so a match at the end of
    /// the text may still grow.
    can_extend: bool,
}

impl Delim {
    fn new(
        field: &Map<String, Value>,
        literal: &str,
        pattern: &str,
        scope: &str,
    ) -> Result<Option<Self>, String> {
        if field.contains_key(literal) && field.contains_key(pattern) {
            return Err(format!(
                "{scope}: cannot specify both '{literal}' and '{pattern}'"
            ));
        }
        let (source, literals) = if let Some(raw) = field.get(literal) {
            let list: Vec<String> = match raw {
                Value::String(s) => vec![s.clone()],
                Value::Array(a) if !a.is_empty() => a
                    .iter()
                    .map(|v| v.as_str().map(str::to_string))
                    .collect::<Option<_>>()
                    .ok_or_else(|| {
                        format!("{scope}: '{literal}' list must contain only strings")
                    })?,
                _ => {
                    return Err(format!(
                        "{scope}: '{literal}' must be a string or a non-empty list of strings"
                    ))
                }
            };
            let mut lits: Vec<String> = Vec::new();
            for l in list {
                if l.is_empty() {
                    return Err(format!(
                        "{scope}: '{literal}' literals cannot be empty strings"
                    ));
                }
                if !lits.contains(&l) {
                    lits.push(l);
                }
            }
            let mut ordered = lits.clone();
            ordered.sort_by_key(|l| std::cmp::Reverse(l.chars().count()));
            let src = ordered
                .iter()
                .map(|l| regex::escape(l))
                .collect::<Vec<_>>()
                .join("|");
            (src, Some(lits))
        } else if let Some(raw) = field.get(pattern) {
            let p = raw
                .as_str()
                .ok_or_else(|| format!("{scope}: '{pattern}' must be a string"))?;
            // Python's `\Z` is Rust's `\z`.
            (p.replace(r"\Z", r"\z"), None)
        } else {
            return Ok(None);
        };
        let full = format!("(?s:{source})");
        let re = Regex::new(&full).map_err(|e| format!("{scope}: invalid {pattern} regex: {e}"))?;
        let dfa = dense::Builder::new()
            .configure(
                dense::Config::new()
                    .match_kind(MatchKind::All)
                    .start_kind(regex_automata::dfa::StartKind::Anchored),
            )
            .build(&full)
            .map_err(|e| format!("{scope}: invalid {pattern} regex: {e}"))?;
        let can_extend = literals.as_ref().is_some_and(|l| {
            l.iter()
                .any(|a| l.iter().any(|b| a != b && a.starts_with(b.as_str())))
        });
        Ok(Some(Self {
            re,
            dfa,
            literals,
            can_extend,
        }))
    }

    /// Whether `text[at..]` is the start of a match (it may be all of one).
    fn viable_at(&self, text: &str, at: usize) -> bool {
        let input = Input::new(text).range(at..).anchored(Anchored::Yes);
        let Ok(mut sid) = self.dfa.start_state_forward(&input) else {
            return false;
        };
        for &b in &text.as_bytes()[at..] {
            sid = self.dfa.next_state(sid, b);
            if self.dfa.is_dead_state(sid) || self.dfa.is_quit_state(sid) {
                return false;
            }
        }
        true
    }

    /// The `regex` module's `search(text, pos, partial=...)`: the leftmost
    /// complete match, or else (with `partial`) the leftmost place where the
    /// rest of the text starts one, as `(start, end, partial)`.
    fn search(&self, text: &str, pos: usize, partial: bool) -> Option<(usize, usize, bool)> {
        if let Some(m) = self.re.find_at(text, pos) {
            return Some((m.start(), m.end(), false));
        }
        if !partial {
            return None;
        }
        (pos..=text.len())
            .filter(|&s| text.is_char_boundary(s))
            .find(|&s| s == text.len() || self.viable_at(text, s))
            .map(|s| (s, text.len(), true))
    }
}

/// One region of the message.
#[derive(Debug)]
struct Field {
    name: String,
    open: Option<Delim>,
    close: Option<Delim>,
}

/// A loaded `response_template`, as the serving detectors use it.
#[derive(Debug)]
pub struct ResponseTemplate {
    fields: Vec<Field>,
    /// The field without an opener, which takes text outside other regions.
    implicit: Option<usize>,
    start_anchor: Regex,
    /// The literal strings the assistant message starts after, if the
    /// anchor is literal (SGLang's `message_start_anchors`).
    anchors: Vec<String>,
    think_open: Option<String>,
    think_close: Option<String>,
}

impl ResponseTemplate {
    /// Loads and checks a template (SGLang's `load_response_template` and
    /// `_check_serving_fields`), in the form the streaming reasoning parser
    /// uses: every field optional, and an empty `content` field to take
    /// stray text when every other field has an opener.
    pub fn from_json(template: &Value) -> Result<Self, String> {
        let t = template
            .as_object()
            .ok_or("response_template must be a dict")?;
        if t.get("version").is_some_and(|v| v != &json!(1)) {
            return Err("Unsupported response_template version".into());
        }
        let known = [
            "version",
            "defaults",
            "fields",
            "start_anchor",
            "start_anchor_pattern",
        ];
        if let Some(k) = t.keys().find(|k| !known.contains(&k.as_str())) {
            return Err(format!("Unknown keys in response_template: {k}"));
        }
        if let Some(d) = t.get("defaults") {
            let d = d
                .as_object()
                .ok_or("response_template.defaults must be a dict")?;
            if let Some(k) = d.keys().find(|k| *k != "role") {
                return Err(format!(
                    "response_template contains unsupported semantic fields: {k}"
                ));
            }
        }
        let mut raw = t
            .get("fields")
            .and_then(Value::as_object)
            .filter(|f| !f.is_empty())
            .ok_or("response_template.fields must be a non-empty dict")?
            .clone();
        if let Some(r) = raw.remove(REASONING_CONTENT) {
            if raw.contains_key(THINKING) {
                return Err("response_template cannot declare both 'thinking' and 'reasoning_content' fields".into());
            }
            raw.insert(THINKING.into(), r);
        }
        let all_open = raw.values().all(|f| {
            f.as_object()
                .is_some_and(|f| f.contains_key("open") || f.contains_key("open_pattern"))
        });
        if !raw.contains_key(CONTENT) && all_open {
            raw.insert(CONTENT.into(), json!({}));
        }
        let mut fields = Vec::new();
        for (name, f) in &raw {
            if ![THINKING, CONTENT, TOOLS].contains(&name.as_str()) {
                return Err(format!(
                    "response_template contains unsupported semantic fields: {name}"
                ));
            }
            let scope = format!("Field '{name}'");
            let f = f.as_object().ok_or(format!("{scope} must be a dict"))?;
            let allowed = [
                "open",
                "open_pattern",
                "close",
                "close_pattern",
                "content",
                "content_args",
                "repeats",
                "join",
                "optional",
                "transform",
                "transform_each",
            ];
            if let Some(k) = f.keys().find(|k| !allowed.contains(&k.as_str())) {
                return Err(format!("{scope}: unknown keys {k}"));
            }
            if name != TOOLS
                && (f.get("content").is_some_and(|c| c != "text")
                    || f.get("transform").is_some_and(|v| !v.is_null())
                    || f.get("join").is_some_and(|j| !j.is_null() && j != ""))
            {
                return Err(format!(
                    "response_template field '{name}' uses semantics that cannot be streamed by the OpenAI serving adapter"
                ));
            }
            let open = Delim::new(f, "open", "open_pattern", &scope)?;
            if name == TOOLS && open.is_none() {
                return Err("response_template field 'tool_calls' needs 'open' or 'open_pattern' so tool calls can be told apart from other text".into());
            }
            let close = Delim::new(f, "close", "close_pattern", &scope)?;
            fields.push(Field {
                name: name.clone(),
                open,
                close,
            });
        }
        let implicit: Vec<usize> = (0..fields.len())
            .filter(|&i| fields[i].open.is_none())
            .collect();
        if implicit.len() > 1 {
            return Err("At most one field may omit 'open'/'open_pattern'".into());
        }
        let anchor = Delim::new(
            t,
            "start_anchor",
            "start_anchor_pattern",
            "response_template",
        )?
        .ok_or("response_template must define 'start_anchor' or 'start_anchor_pattern'.")?;
        let anchors = match &anchor.literals {
            Some(l) => l.clone(),
            None => t
                .get("start_anchor_pattern")
                .and_then(Value::as_str)
                .and_then(literals)
                .unwrap_or_default(),
        };
        let thinking = fields.iter().find(|f| f.name == THINKING);
        let first = |d: Option<&Delim>| d.and_then(|d| d.literals.as_ref()).map(|l| l[0].clone());
        Ok(Self {
            think_open: thinking.and_then(|f| first(f.open.as_ref())),
            think_close: thinking.and_then(|f| first(f.close.as_ref())),
            implicit: implicit.first().copied(),
            start_anchor: anchor.re,
            anchors,
            fields,
        })
    }

    /// The thinking block's first literal opener and closer, if it has them
    /// (SGLang's `think_start_token` and `think_end_token`).
    pub fn think_markers(&self) -> (Option<&str>, Option<&str>) {
        (self.think_open.as_deref(), self.think_close.as_deref())
    }

    /// `truncate_past_last_anchor`: the prompt from the start of the last
    /// assistant message.
    fn truncate_past_last_anchor<'a>(&self, text: &'a str) -> &'a str {
        match self.start_anchor.find_iter(text).last() {
            Some(m) => &text[m.end()..],
            None => text,
        }
    }

    fn index(&self, name: &str) -> Option<usize> {
        self.fields.iter().position(|f| f.name == name)
    }
}

/// `_literals` for a delimiter pattern: its literal alternatives, if it is
/// a plain alternation of literals (escapes, `(?:…)` groups and `?` only).
pub(crate) fn literals(pattern: &str) -> Option<Vec<String>> {
    let p: Vec<char> = pattern.chars().collect();
    let (lits, i) = alternatives(&p, 0)?;
    (i == p.len()).then_some(lits)
}

fn alternatives(p: &[char], mut i: usize) -> Option<(Vec<String>, usize)> {
    let mut out: Vec<String> = Vec::new();
    loop {
        let (branch, j) = concatenation(p, i)?;
        i = j;
        for b in branch {
            if !out.contains(&b) {
                out.push(b);
            }
        }
        if p.get(i) != Some(&'|') {
            break;
        }
        i += 1;
    }
    (out.len() <= MAX_LITERALS).then_some((out, i))
}

fn concatenation(p: &[char], mut i: usize) -> Option<(Vec<String>, usize)> {
    let mut lits = vec![String::new()];
    while i < p.len() && p[i] != '|' && p[i] != ')' {
        let atom: Vec<String> = if p[i..].starts_with(&['(', '?', ':']) {
            let (a, j) = alternatives(p, i + 3)?;
            if p.get(j) != Some(&')') {
                return None;
            }
            i = j + 1;
            a
        } else if p[i] == '\\' && i + 1 < p.len() {
            let c = p[i + 1];
            let lit = match c {
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                c if c.is_alphanumeric() => return None,
                c => c,
            };
            i += 2;
            vec![lit.to_string()]
        } else if ".^$*+?{}[]\\|()".contains(p[i]) {
            // `^` and look-ahead are not literal text here.
            return None;
        } else {
            i += 1;
            vec![p[i - 1].to_string()]
        };
        let atom = if p.get(i) == Some(&'?') {
            i += 1;
            std::iter::once(String::new()).chain(atom).collect()
        } else {
            atom
        };
        lits = lits
            .iter()
            .flat_map(|a| atom.iter().map(move |b| format!("{a}{b}")))
            .collect();
        if lits.len() > MAX_LITERALS {
            return None;
        }
    }
    Some((lits, i))
}

/// A parser event (SGLang's `region_open`, `region_chunk` and
/// `region_close`; spans are byte ranges of the parser's input).
#[derive(Debug, Clone)]
enum Event {
    Open {
        field: usize,
        start: usize,
        end: usize,
    },
    Chunk {
        field: usize,
        text: String,
    },
    Close {
        field: usize,
        start: usize,
        end: usize,
    },
}

impl Event {
    fn field(&self) -> usize {
        match self {
            Event::Open { field, .. } | Event::Chunk { field, .. } | Event::Close { field, .. } => {
                *field
            }
        }
    }
}

/// The HuggingFace `ResponseParser`, without region values.
#[derive(Debug, Clone)]
struct Parser {
    t: Arc<ResponseTemplate>,
    buffer: String,
    pos: usize,
    current: Option<usize>,
    opened: bool,
    prefix_len: usize,
}

impl Parser {
    fn new(t: Arc<ResponseTemplate>, prefix: &str, initial: &mut Vec<Event>) -> Self {
        let mut p = Self {
            current: t.implicit,
            t,
            buffer: String::new(),
            pos: 0,
            opened: false,
            prefix_len: 0,
        };
        let truncated = p.t.truncate_past_last_anchor(prefix).to_string();
        if !truncated.is_empty() {
            p.buffer = truncated;
            p.process(initial, false);
            p.prefix_len = p.buffer.len();
        }
        p
    }

    fn feed(&mut self, text: &str) -> Vec<Event> {
        self.buffer.push_str(text);
        let mut events = Vec::new();
        self.process(&mut events, false);
        events
    }

    fn finalize(&mut self) -> Vec<Event> {
        let mut events = Vec::new();
        self.process(&mut events, true);
        events
    }

    fn process(&mut self, events: &mut Vec<Event>, eos: bool) {
        loop {
            let (best, hold) = self.scan(eos);
            if let Some((open, field, start, end)) = best {
                if start > self.pos {
                    let text = self.buffer[self.pos..start].to_string();
                    self.accumulate(events, &text);
                }
                self.pos = end;
                if open {
                    self.close_current(events, start, start);
                    self.current = Some(field);
                    self.opened = true;
                    events.push(Event::Open { field, start, end });
                } else {
                    let had_content = self.opened;
                    self.close_current(events, start, end);
                    // A zero-width close of an empty region would fire again.
                    if !had_content && start == end {
                        break;
                    }
                }
                continue;
            }
            if eos {
                if self.pos < self.buffer.len() {
                    let text = self.buffer[self.pos..].to_string();
                    self.accumulate(events, &text);
                    self.pos = self.buffer.len();
                }
                self.close_current(events, self.pos, self.pos);
                break;
            }
            if hold > self.pos {
                let text = self.buffer[self.pos..hold].to_string();
                self.accumulate(events, &text);
                self.pos = hold;
            }
            break;
        }
    }

    /// `_watchlist`: the open region's closer, or, outside any explicit
    /// region, every opener and the implicit region's closer.
    fn watchlist(&self) -> Vec<(bool, usize)> {
        if let Some(c) = self.current.filter(|c| Some(*c) != self.t.implicit) {
            return if self.t.fields[c].close.is_some() {
                vec![(false, c)]
            } else {
                vec![]
            };
        }
        let mut w: Vec<(bool, usize)> = (0..self.t.fields.len())
            .filter(|&i| self.t.fields[i].open.is_some())
            .map(|i| (true, i))
            .collect();
        if let Some(i) = self
            .t
            .implicit
            .filter(|&i| self.t.fields[i].close.is_some())
        {
            w.push((false, i));
        }
        w
    }

    /// `_scan`: the earliest delimiter that can be taken now (longest on a
    /// tie, openers before closers), and where held text starts.
    #[allow(clippy::type_complexity)]
    fn scan(&self, eos: bool) -> (Option<(bool, usize, usize, usize)>, usize) {
        let mut best: Option<(
            (usize, std::cmp::Reverse<usize>, u8, &str),
            (bool, usize, usize, usize),
        )> = None;
        let mut hold = self.buffer.len();
        for (open, i) in self.watchlist() {
            let field = &self.t.fields[i];
            let d = if open { &field.open } else { &field.close };
            let d = d.as_ref().expect("watched delimiters exist");
            let Some((start, end, partial)) = d.search(&self.buffer, self.pos, !eos) else {
                continue;
            };
            if !eos && (partial || self.can_grow(d, start, end)) {
                hold = hold.min(start);
                continue;
            }
            let key = (
                start,
                std::cmp::Reverse(end - start),
                u8::from(!open),
                field.name.as_str(),
            );
            if best.as_ref().is_none_or(|(k, _)| key < *k) {
                best = Some((key, (open, i, start, end)));
            }
        }
        let best = best.map(|(_, b)| b).filter(|b| b.2 < hold);
        (best, hold)
    }

    /// `_can_grow`: a match ending at the end of the text may still change.
    fn can_grow(&self, d: &Delim, start: usize, end: usize) -> bool {
        if end != self.buffer.len() {
            return false;
        }
        start == end || d.literals.is_none() || d.can_extend
    }

    fn accumulate(&mut self, events: &mut Vec<Event>, text: &str) {
        let Some(field) = self.current else {
            return;
        };
        if text.is_empty() {
            return;
        }
        if !self.opened {
            events.push(Event::Open {
                field,
                start: self.pos,
                end: self.pos,
            });
            self.opened = true;
        }
        // Held prompt bytes belong to the prompt, not the chunk.
        let skip = self.prefix_len.saturating_sub(self.pos).min(text.len());
        if skip < text.len() {
            events.push(Event::Chunk {
                field,
                text: text[skip..].to_string(),
            });
        }
    }

    fn close_current(&mut self, events: &mut Vec<Event>, start: usize, end: usize) {
        if let (Some(field), true) = (self.current, self.opened) {
            events.push(Event::Close { field, start, end });
        }
        self.current = self.t.implicit;
        self.opened = false;
    }
}

/// SGLang's `ResponseTemplateStreamAdapter` for the reasoning detector
/// (no JSON-schema grammar).
#[derive(Debug, Clone)]
pub(crate) struct State {
    t: Arc<ResponseTemplate>,
    prefix: String,
    parser: Option<Parser>,
    prefix_end: usize,
    finalized: bool,
    /// The open region's field and the end of its opener.
    open_region: Option<(usize, usize)>,
    /// Reasoning held back under `stream_reasoning: false`.
    pending_reasoning: String,
    /// Thinking text of the open region, under `force_nonempty_content`.
    open_reasoning: String,
}

impl State {
    pub(crate) fn for_spec(spec: &Spec) -> Option<Box<Self>> {
        (spec.kind == Kind::ResponseTemplate).then(|| Box::new(Self::new(beam_template(), "")))
    }

    fn new(t: Arc<ResponseTemplate>, prefix: &str) -> Self {
        Self {
            t,
            prefix: prefix.to_string(),
            parser: None,
            prefix_end: 0,
            finalized: false,
            open_region: None,
            pending_reasoning: String::new(),
            open_reasoning: String::new(),
        }
    }

    /// `_start`: makes the parser, replaying a tool region the prompt left
    /// open.
    fn start(&mut self) -> Vec<Event> {
        if self.parser.is_some() {
            return Vec::new();
        }
        let mut initial = Vec::new();
        let parser = Parser::new(self.t.clone(), &self.prefix, &mut initial);
        self.prefix_end = parser.buffer.len();
        self.parser = Some(parser);
        self.track(&initial);
        let tools = self.t.index(TOOLS);
        for e in initial.iter().rev() {
            if Some(e.field()) == tools && !matches!(e, Event::Chunk { .. }) {
                return if matches!(e, Event::Open { .. }) {
                    vec![e.clone()]
                } else {
                    Vec::new()
                };
            }
        }
        Vec::new()
    }

    fn feed(&mut self, text: &str) -> Vec<Event> {
        if self.finalized {
            return Vec::new();
        }
        let mut events = self.start();
        let fed = self.parser.as_mut().expect("started").feed(text);
        self.track(&fed);
        events.extend(fed);
        events
    }

    fn finalize(&mut self) -> Vec<Event> {
        if self.finalized {
            return Vec::new();
        }
        let mut events = self.start();
        self.finalized = true;
        let rest = self.closer_rest();
        let parser = self.parser.as_mut().expect("started");
        events.extend(parser.feed(&rest));
        events.extend(parser.finalize());
        events
    }

    fn track(&mut self, events: &[Event]) {
        for e in events {
            match e {
                Event::Open { field, end, .. } => self.open_region = Some((*field, *end)),
                Event::Close { .. } => self.open_region = None,
                Event::Chunk { .. } => {}
            }
        }
    }

    /// `_closer_rest`: the rest of a closer the output stopped inside, when
    /// only the next message's start anchor is missing.
    fn closer_rest(&self) -> String {
        let Some((field, end)) = self.open_region else {
            return String::new();
        };
        let text = &self.parser.as_ref().expect("started").buffer[end..];
        let closers = self.t.fields[field]
            .close
            .as_ref()
            .and_then(|d| d.literals.as_ref());
        for closer in closers.into_iter().flatten() {
            for anchor in &self.t.anchors {
                if anchor.is_empty() || !closer.ends_with(anchor.as_str()) || closer == anchor {
                    continue;
                }
                let cuts: Vec<usize> = closer.char_indices().map(|(i, _)| i).collect();
                let (n, a) = (cuts.len(), anchor.chars().count());
                for k in (n - a..n).rev() {
                    let cut = cuts[k];
                    if text.ends_with(&closer[..cut]) {
                        return closer[cut..].to_string();
                    }
                }
            }
        }
        String::new()
    }

    fn generated_text(&self, start: usize, end: usize) -> &str {
        let buf = &self.parser.as_ref().expect("started").buffer;
        &buf[start.max(self.prefix_end).min(end)..end]
    }

    /// `route_reasoning_events`.
    fn route(&mut self, events: &[Event], stream_reasoning: bool) -> Parsed {
        let (thinking, content, tools) = (
            self.t.index(THINKING),
            self.t.index(CONTENT),
            self.t.index(TOOLS),
        );
        let mut out = Parsed::default();
        for e in events {
            let f = Some(e.field());
            match e {
                Event::Chunk { text, .. } if f == thinking => {
                    if stream_reasoning {
                        out.reasoning.push_str(text);
                    } else {
                        self.pending_reasoning.push_str(text);
                    }
                }
                Event::Close { .. } if f == thinking => {
                    if !stream_reasoning {
                        out.reasoning
                            .push_str(&std::mem::take(&mut self.pending_reasoning));
                    }
                }
                Event::Chunk { text, .. } if f == content || f == tools => {
                    out.normal.push_str(text);
                }
                Event::Open { start, end, .. } | Event::Close { start, end, .. } if f == tools => {
                    // Tool regions go back verbatim for the tool-call parser.
                    let text = self.generated_text(*start, *end).to_string();
                    out.normal.push_str(&text);
                }
                _ => {}
            }
        }
        out
    }

    /// `_track_open_reasoning`: the thinking text of a region `events`
    /// close.
    fn track_open_reasoning(&mut self, events: &[Event]) -> Option<String> {
        let thinking = self.t.index(THINKING);
        let mut closed = None;
        for e in events.iter().filter(|e| Some(e.field()) == thinking) {
            match e {
                Event::Chunk { text, .. } => self.open_reasoning.push_str(text),
                Event::Close { .. } => closed = Some(std::mem::take(&mut self.open_reasoning)),
                Event::Open { .. } => {}
            }
        }
        closed
    }

    fn in_thinking(&self) -> bool {
        let thinking = self.t.index(THINKING);
        self.parser
            .as_ref()
            .is_some_and(|p| p.current.is_some() && p.current == thinking && p.opened)
    }
}

impl ReasoningParser {
    /// A parser for a `response_template` (SGLang's
    /// `--reasoning-parser response_template`, with the template from the
    /// checkpoint's tokenizer config). It ignores whether the request
    /// thinks: the template's regions decide.
    pub fn with_response_template(
        template: Arc<ResponseTemplate>,
        stream_reasoning: bool,
        force_nonempty: Option<bool>,
    ) -> Self {
        let spec = Spec {
            start: "",
            end: "",
            default: ReasoningDefault::Explicit("enable_thinking"),
            ..BEAM_SPEC
        };
        let mut p = Self::from_spec(spec, false, stream_reasoning, force_nonempty);
        p.template = Some(Box::new(State::new(template, "")));
        p
    }

    /// Gives a template parser the rendered prompt, whose last assistant
    /// message may already have opened a region (SGLang's
    /// `_response_parser_prefix`). Other formats ignore it.
    pub fn with_prefix(mut self, prompt: &str) -> Self {
        if let Some(st) = self.template.as_mut() {
            **st = State::new(st.t.clone(), prompt);
        }
        self
    }

    fn template_state(&mut self) -> &mut State {
        self.template
            .as_mut()
            .expect("template parsers have a template")
    }

    pub(crate) fn template_in_reasoning(&self) -> bool {
        self.template.as_ref().is_some_and(|s| s.in_thinking())
    }

    /// SGLang's `ResponseTemplateReasoningDetector.detect_and_parse`, on a
    /// fresh adapter.
    pub(crate) fn template_complete(&mut self, text: &str) -> Parsed {
        let st = self.template_state();
        let mut fresh = State::new(st.t.clone(), &st.prefix);
        let mut events = fresh.feed(text);
        events.extend(fresh.finalize());
        let mut r = fresh.route(&events, true);
        if self.nonempty && r.normal.is_empty() {
            r.normal = std::mem::take(&mut r.reasoning);
        }
        r
    }

    pub(crate) fn template_push(&mut self, chunk: &str) -> Parsed {
        let (nonempty, stream) = (self.nonempty, self.stream_reasoning);
        let st = self.template_state();
        let events = st.feed(chunk);
        if nonempty {
            st.track_open_reasoning(&events);
        }
        st.route(&events, stream)
    }

    pub(crate) fn template_finish(&mut self) -> Parsed {
        let (nonempty, stream) = (self.nonempty, self.stream_reasoning);
        let st = self.template_state();
        let events = st.finalize();
        let mut r = st.route(&events, stream);
        // Reasoning left open at the end is the answer too.
        if nonempty {
            if let Some(unclosed) = st.track_open_reasoning(&events) {
                r.normal.push_str(&unclosed);
                r.reasoning.clear();
            }
        }
        r
    }
}
