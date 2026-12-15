//! Ergo's output parser, SGLang's `serving_ergo.ErgoOutputParser`:
//! splits generated token ids into reasoning, content and tool calls by
//! their CONTROL ids (never by decoded text), whole or streamed.
//!
//! Text is decoded a token at a time against the last few tokens of the
//! same segment, so SentencePiece's word-boundary spaces survive; a token
//! whose text ends in U+FFFD (part of a multi-byte character) waits for
//! the next. With stop strings, as many trailing tokens are held back as
//! could start one. A tool call's JSON payload is decoded whole when its
//! closing id arrives; one that does not parse as `{"name": str,
//! "arguments": object}` is passed on as content.

use std::sync::Arc;

use super::pyjson::{loads, PyJson};
use super::{ErgoControlProtocol, ErgoTokenizer};

/// Preceding tokens kept so SentencePiece preserves word-boundary spaces
/// (`_DECODE_CONTEXT_TOKENS`).
const DECODE_CONTEXT_TOKENS: usize = 5;

/// A parsed tool call: its index among this output's calls, its name and
/// its arguments as `json.dumps` writes them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ErgoToolCall {
    pub index: usize,
    pub name: String,
    pub arguments: String,
}

/// One piece of output, in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Segment {
    Reasoning(String),
    Content(String),
    ToolCall(ErgoToolCall),
}

/// What a [`ErgoOutputParser::feed`] or [`ErgoOutputParser::finish`]
/// call produced (`ErgoOutputDelta`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ErgoOutputDelta {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<ErgoToolCall>,
    pub segments: Vec<Segment>,
}

/// How generation ended, as far as the parser cares (the `matched` of
/// SGLang's finish reason).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Matched {
    None,
    /// A stop token (EOS, the message-closing id or a request's stop id).
    Token(u32),
    /// A stop string.
    Str(String),
}

/// The parser's settings (`ErgoOutputParser.__init__`'s arguments).
#[derive(Debug, Clone)]
pub struct ParserOptions {
    /// The prompt left reasoning open.
    pub starts_in_reasoning: bool,
    /// Tool-call payloads are parsed; otherwise they are content.
    pub parse_tool_calls: bool,
    /// Reasoning is reported apart from content (default true).
    pub separate_reasoning: bool,
    /// Reasoning is streamed as it comes (default true); otherwise it is
    /// sent when it ends.
    pub stream_reasoning: bool,
    /// Keep each text segment's token positions (the Responses API's
    /// logprobs; default true). Changes how a rejected payload is decoded.
    pub track_spans: bool,
    /// EOS and the message-closing id do not end the output.
    pub ignore_eos: bool,
    /// The request's stop strings.
    pub stop: Vec<String>,
}

impl Default for ParserOptions {
    fn default() -> Self {
        ParserOptions {
            starts_in_reasoning: false,
            parse_tool_calls: false,
            separate_reasoning: true,
            stream_reasoning: true,
            track_spans: true,
            ignore_eos: false,
            stop: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Reasoning,
    Content,
}

/// `ErgoOutputParser`.
pub struct ErgoOutputParser {
    tok: Arc<ErgoTokenizer>,
    p: ErgoControlProtocol,
    end_ids: Vec<u32>,
    ctrl_ids: Vec<u32>,
    parse_tools: bool,
    sep_reason: bool,
    hold_r: bool,
    track_spans: bool,
    r_buf: Vec<String>,
    in_reasoning: bool,
    payload: Option<Vec<u32>>,
    ppos: Vec<usize>,
    n_calls: usize,
    ended: bool,
    /// Output tokens taken in so far (`num_consumed_tokens`).
    pub num_consumed_tokens: usize,
    pos: usize,
    upos: Vec<usize>,
    /// Per segment of the last call: `(char offset, token position)`.
    spans: Vec<Vec<(usize, usize)>>,
    ctx_ids: Vec<u32>,
    undecoded: Vec<u32>,
    pending: Vec<u32>,
    hold: usize,
}

/// Index (in chars) of the first char where `a` and `b` differ, or the
/// shorter length; returns the rest of `b` from there.
fn suffix_after_common(a: &str, b: &str) -> String {
    let n = a.chars().zip(b.chars()).take_while(|(x, y)| x == y).count();
    b.chars().skip(n).collect()
}

fn char_len(s: &str) -> usize {
    s.chars().count()
}

impl ErgoOutputParser {
    /// A parser for one output. Panics if the tokenizer has no CONTROL
    /// protocol (requests are refused before that).
    pub fn new(tok: Arc<ErgoTokenizer>, opts: ParserOptions) -> Self {
        let p = *tok
            .control_protocol()
            .expect("an Ergo output parser needs the CONTROL pieces");
        let end_ids = vec![p.close_id, tok.eos_token_id()];
        let mut ctrl_ids = end_ids.clone();
        ctrl_ids.extend([
            p.open_id,
            p.reasoning_open_id,
            p.reasoning_close_id,
            p.function_open_id,
            p.function_close_id,
        ]);
        ctrl_ids.extend_from_slice(tok.control_token_ids());
        let hold = opts
            .stop
            .iter()
            .map(|s| char_len(s))
            .max()
            .unwrap_or(0)
            .saturating_sub(1);
        ErgoOutputParser {
            end_ids: if opts.ignore_eos { Vec::new() } else { end_ids },
            ctrl_ids,
            parse_tools: opts.parse_tool_calls,
            sep_reason: opts.separate_reasoning,
            hold_r: !opts.stream_reasoning && opts.separate_reasoning,
            track_spans: opts.track_spans,
            r_buf: Vec::new(),
            in_reasoning: opts.starts_in_reasoning,
            payload: None,
            ppos: Vec::new(),
            n_calls: 0,
            ended: false,
            num_consumed_tokens: 0,
            pos: 0,
            upos: Vec::new(),
            spans: Vec::new(),
            ctx_ids: Vec::new(),
            undecoded: Vec::new(),
            pending: Vec::new(),
            hold,
            tok,
            p,
        }
    }

    /// The token positions behind each segment of the last call.
    pub fn spans(&self) -> &[Vec<(usize, usize)>] {
        &self.spans
    }

    fn decode(&self, ids: &[u32]) -> String {
        self.tok.decode(ids, false)
    }

    /// `_decode_suffix`: the text `suffix` adds after the last few ids of
    /// `prefix`.
    fn decode_suffix(&self, prefix: &[u32], suffix: &[u32]) -> String {
        let ctx = &prefix[prefix.len().saturating_sub(DECODE_CONTEXT_TOKENS)..];
        let a = self.decode(ctx);
        let both: Vec<u32> = ctx.iter().chain(suffix).copied().collect();
        suffix_after_common(&a, &self.decode(&both))
    }

    /// Takes in generated ids (`feed`).
    pub fn feed(&mut self, ids: &[u32]) -> ErgoOutputDelta {
        self.num_consumed_tokens += ids.len();
        self.spans.clear();
        if self.ended {
            return ErgoOutputDelta::default();
        }
        self.pending.extend_from_slice(ids);
        let ready = self.release_pending();
        if ready.is_empty() {
            return ErgoOutputDelta::default();
        }
        let mut segs = Vec::new();
        self.consume(&ready, &mut segs);
        if self.ended {
            self.finish_segments(&mut segs);
        }
        build_delta(segs)
    }

    /// Takes in the last ids and ends the output (`finish`): a stop token
    /// that is not a CONTROL id is dropped unless `keep_matched_stop`, and
    /// a stop string is cut from the end of the last text segment (kept,
    /// with what precedes it, when `keep_matched_stop`).
    pub fn finish(
        &mut self,
        ids: &[u32],
        matched: &Matched,
        keep_matched_stop: bool,
    ) -> ErgoOutputDelta {
        self.num_consumed_tokens += ids.len();
        self.spans.clear();
        if self.ended {
            return ErgoOutputDelta::default();
        }
        let mut ids: Vec<u32> = std::mem::take(&mut self.pending)
            .into_iter()
            .chain(ids.iter().copied())
            .collect();
        if let Matched::Token(m) = matched {
            if !keep_matched_stop && ids.last() == Some(m) && !self.ctrl_ids.contains(m) {
                ids.pop();
            }
        }
        let stop = match matched {
            Matched::Str(s) if !s.is_empty() && !ids.is_empty() => Some(s.as_str()),
            _ => None,
        };
        let tail = if stop.is_some() {
            let mut pre = self.ctx_ids.clone();
            pre.extend_from_slice(&self.undecoded);
            pre.extend(self.payload.iter().flatten());
            pre.extend_from_slice(&ids[..ids.len() - 1]);
            char_len(&self.decode_suffix(&pre, &ids[ids.len() - 1..]))
        } else {
            0
        };
        let mut segs = Vec::new();
        self.consume(&ids, &mut segs);
        self.finish_segments(&mut segs);
        if let Some(m) = stop {
            let last = match segs.last_mut() {
                Some((_, Segment::Reasoning(t) | Segment::Content(t))) => Some(t),
                _ => None,
            };
            if let Some(txt) = last {
                let chars: Vec<char> = txt.chars().collect();
                let mlen = char_len(m);
                let from = chars.len().saturating_sub(tail + mlen - 1);
                let needle: Vec<char> = m.chars().collect();
                let found = (from..=chars.len().saturating_sub(mlen))
                    .find(|&i| i + mlen <= chars.len() && chars[i..i + mlen] == needle[..]);
                if let Some(mut cut) = found {
                    if keep_matched_stop {
                        cut += mlen;
                    }
                    if cut > 0 {
                        *txt = chars[..cut].iter().collect();
                        if let Some(sp) = self.spans.last_mut() {
                            sp.retain(|x| x.0 < cut);
                        }
                    } else {
                        segs.pop();
                        self.spans.pop();
                    }
                }
            }
        }
        build_delta(segs)
    }

    /// `_release_pending`: with stop strings, holds back the trailing ids
    /// whose text could still be the start of one.
    fn release_pending(&mut self) -> Vec<u32> {
        if self.hold == 0 {
            return std::mem::take(&mut self.pending);
        }
        let mut b = self.ctx_ids.clone();
        b.extend_from_slice(&self.undecoded);
        let p = std::mem::take(&mut self.pending);
        let mut h = p.len();
        while h > 0 {
            let mut prefix = b.clone();
            prefix.extend_from_slice(&p[..h]);
            let text = self.decode_suffix(&prefix, &p[h..]);
            if char_len(text.trim_end_matches('\u{FFFD}')) >= self.hold {
                break;
            }
            h -= 1;
        }
        self.pending = p[h..].to_vec();
        p[..h].to_vec()
    }

    /// `_add`: appends text to the last segment when it is the same kind.
    fn add(&mut self, segs: &mut Vec<(Kind, Segment)>, kind: Kind, text: String, pos: Vec<usize>) {
        if text.is_empty() {
            return;
        }
        let kind = if kind == Kind::Reasoning && !self.sep_reason {
            Kind::Content
        } else {
            kind
        };
        if let Some((k, Segment::Reasoning(t) | Segment::Content(t))) = segs.last_mut() {
            if *k == kind {
                let off = char_len(t);
                t.push_str(&text);
                if let Some(sp) = self.spans.last_mut() {
                    sp.extend(pos.into_iter().map(|i| (off, i)));
                }
                return;
            }
        }
        segs.push((
            kind,
            match kind {
                Kind::Reasoning => Segment::Reasoning(text),
                Kind::Content => Segment::Content(text),
            },
        ));
        self.spans.push(pos.into_iter().map(|i| (0, i)).collect());
    }

    fn consume(&mut self, ids: &[u32], segs: &mut Vec<(Kind, Segment)>) {
        let p = self.p;
        for &tid in ids {
            let pos = self.pos;
            self.pos += 1;
            if self.ended {
                break;
            }
            if self.end_ids.contains(&tid) {
                self.ended = true;
            } else if self.in_reasoning {
                if tid == p.reasoning_close_id {
                    self.flush_reasoning(segs);
                    let (t, ps) = self.flush();
                    self.add(segs, Kind::Reasoning, t, ps);
                    self.in_reasoning = false;
                } else if tid != p.reasoning_open_id {
                    let (txt, tpos) = self.dec(tid, pos);
                    if self.hold_r {
                        if !txt.is_empty() {
                            self.r_buf.push(txt);
                        }
                    } else {
                        self.add(segs, Kind::Reasoning, txt, tpos);
                    }
                }
            } else if let Some(payload) = self.payload.as_mut() {
                if tid != p.function_close_id {
                    payload.push(tid);
                    self.ppos.push(pos);
                } else {
                    let pids = self.payload.take().unwrap();
                    let ppos = std::mem::take(&mut self.ppos);
                    let text = self.decode(&pids);
                    match self.parse_call(&text) {
                        Some(call) => {
                            segs.push((Kind::Content, Segment::ToolCall(call)));
                            self.spans.push(Vec::new());
                            self.n_calls += 1;
                        }
                        None => self.emit_raw(segs, &pids, &ppos, Some(text)),
                    }
                }
            } else if tid == p.reasoning_open_id || tid == p.function_open_id {
                let (t, ps) = self.flush();
                self.add(segs, Kind::Content, t, ps);
                if tid == p.reasoning_open_id {
                    self.in_reasoning = true;
                } else {
                    self.payload = Some(Vec::new());
                    self.ppos.clear();
                }
            } else if tid != p.function_close_id {
                let (t, ps) = self.dec(tid, pos);
                self.add(segs, Kind::Content, t, ps);
            }
        }
    }

    /// `_parse_call`.
    fn parse_call(&self, payload: &str) -> Option<ErgoToolCall> {
        if !self.parse_tools {
            return None;
        }
        let v = loads(payload)?;
        let (Some(PyJson::Str(name)), Some(args @ PyJson::Dict(_))) =
            (v.get("name"), v.get("arguments"))
        else {
            return None;
        };
        Some(ErgoToolCall {
            index: self.n_calls,
            name: name.clone(),
            arguments: args.dumps(false),
        })
    }

    /// `_emit_raw`: a payload that is not a call, as content.
    fn emit_raw(
        &mut self,
        segs: &mut Vec<(Kind, Segment)>,
        ids: &[u32],
        ppos: &[usize],
        text: Option<String>,
    ) {
        if !self.track_spans {
            let out = text.unwrap_or_else(|| self.decode(ids));
            self.add(segs, Kind::Content, out, Vec::new());
            return;
        }
        self.ctx_ids.clear();
        self.undecoded.clear();
        self.upos.clear();
        for (&tid, &pos) in ids.iter().zip(ppos) {
            let (t, ps) = self.dec(tid, pos);
            self.add(segs, Kind::Content, t, ps);
        }
        let (t, ps) = self.flush();
        self.add(segs, Kind::Content, t, ps);
    }

    fn flush_reasoning(&mut self, segs: &mut Vec<(Kind, Segment)>) {
        if !self.r_buf.is_empty() {
            let text = self.r_buf.concat();
            self.r_buf.clear();
            self.add(segs, Kind::Reasoning, text, Vec::new());
        }
    }

    /// `_finish`.
    fn finish_segments(&mut self, segs: &mut Vec<(Kind, Segment)>) {
        self.flush_reasoning(segs);
        let kind = if self.in_reasoning {
            Kind::Reasoning
        } else {
            Kind::Content
        };
        let (t, ps) = self.flush();
        self.add(segs, kind, t, ps);
        if let Some(pids) = self.payload.take() {
            let ppos = std::mem::take(&mut self.ppos);
            self.emit_raw(segs, &pids, &ppos, None);
        }
        self.ended = true;
    }

    /// `_dec`: the text one more id adds to the current segment.
    fn dec(&mut self, tid: u32, pos: usize) -> (String, Vec<usize>) {
        self.undecoded.push(tid);
        self.upos.push(pos);
        let out = self.decode_suffix(&self.ctx_ids, &self.undecoded);
        if out.ends_with('\u{FFFD}') {
            return (String::new(), Vec::new());
        }
        let mut ctx = std::mem::take(&mut self.ctx_ids);
        ctx.append(&mut self.undecoded);
        self.ctx_ids = ctx[ctx.len().saturating_sub(DECODE_CONTEXT_TOKENS)..].to_vec();
        (out, std::mem::take(&mut self.upos))
    }

    /// `_flush`: what is left undecoded, and a fresh segment context.
    fn flush(&mut self) -> (String, Vec<usize>) {
        let out = if self.undecoded.is_empty() {
            String::new()
        } else {
            self.decode_suffix(&self.ctx_ids, &self.undecoded)
        };
        self.ctx_ids.clear();
        self.undecoded.clear();
        (out, std::mem::take(&mut self.upos))
    }
}

fn build_delta(segs: Vec<(Kind, Segment)>) -> ErgoOutputDelta {
    let mut d = ErgoOutputDelta::default();
    for (_, s) in &segs {
        match s {
            Segment::Reasoning(t) => d.reasoning.push_str(t),
            Segment::Content(t) => d.content.push_str(t),
            Segment::ToolCall(c) => d.tool_calls.push(c.clone()),
        }
    }
    d.segments = segs.into_iter().map(|(_, s)| s).collect();
    d
}
