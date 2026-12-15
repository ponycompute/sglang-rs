//! The llguidance backend (SGLang's `GuidanceBackend`).

use std::sync::Arc;

use llguidance::api::TopLevelGrammar;
use llguidance::toktrie::{TokEnv, TokRxInfo, TokTrie, TokenizerEnv};
use llguidance::{Matcher, ParserFactory};
use serde_json::{json, Value};
use sglang_tokenizer::Tokenizer;

use crate::{Grammar, GrammarError, GrammarSpec, TokenBitmask, TokenId, Vocab};

pub(crate) struct LlgFactory {
    factory: Arc<ParserFactory>,
    eos: Arc<Vec<TokenId>>,
    vocab_size: usize,
}

fn invalid(e: impl std::fmt::Display) -> GrammarError {
    GrammarError::Invalid(e.to_string())
}

impl LlgFactory {
    pub(crate) fn new(tokenizer: &Tokenizer, vocab: &Vocab) -> Result<Self, GrammarError> {
        let env: TokEnv = match tokenizer.hf() {
            Some(hf) => {
                let mut bt = toktrie_hf_tokenizers::ByteTokenizer::from_tokenizer(hf.clone())
                    .map_err(invalid)?;
                if !vocab.eos.is_empty() {
                    bt.set_eos_tokens(&vocab.eos);
                }
                bt.into_tok_env(Some(vocab.vocab_size)).map_err(invalid)?
            }
            None => Arc::new(PlainEnv::new(tokenizer, vocab)),
        };
        let mut factory = ParserFactory::new_simple(&env).map_err(invalid)?;
        factory.set_stderr_log_level(0);
        Ok(LlgFactory {
            factory: Arc::new(factory),
            eos: Arc::new(vocab.eos.clone()),
            vocab_size: vocab.vocab_size,
        })
    }

    pub(crate) fn compile(
        &self,
        spec: &GrammarSpec,
        whitespace: Option<&str>,
    ) -> Result<Box<dyn Grammar>, GrammarError> {
        let grammar = match spec {
            GrammarSpec::Regex(r) => TopLevelGrammar::from_regex(r),
            GrammarSpec::JsonSchema(s) => {
                let mut schema: Value = serde_json::from_str(s).map_err(invalid)?;
                add_json_options(&mut schema, whitespace);
                TopLevelGrammar::from_json_schema(schema)
            }
            GrammarSpec::JsonObject => {
                let mut schema = json!({"type": "object"});
                add_json_options(&mut schema, whitespace);
                TopLevelGrammar::from_json_schema(schema)
            }
            GrammarSpec::Choice(c) => TopLevelGrammar::from_regex(
                &c.iter()
                    .map(|s| regex_syntax::escape(s))
                    .collect::<Vec<_>>()
                    .join("|"),
            ),
            GrammarSpec::Ebnf(text) => TopLevelGrammar::from_lark(ebnf_to_lark(text)?),
            GrammarSpec::StructuralTag(text) => {
                TopLevelGrammar::from_lark(structural_tag_to_lark(text)?)
            }
        };
        let parser = self.factory.create_parser(grammar);
        let matcher = Matcher::new(parser);
        if let Some(e) = matcher.get_error() {
            return Err(GrammarError::Invalid(e));
        }
        Ok(Box::new(LlgGrammar {
            matcher,
            eos: self.eos.clone(),
            vocab_size: self.vocab_size,
            finished: false,
            eos_in_matcher: false,
        }))
    }
}

/// A token environment from the vocabulary's bytes, for tokenizers that are
/// not Hugging Face ones (Ergo's SentencePiece): special tokens get
/// llguidance's `0xFF` marker, and text is tokenized by the tokenizer
/// itself.
struct PlainEnv {
    trie: TokTrie,
    tokenizer: Tokenizer,
}

impl PlainEnv {
    fn new(tokenizer: &Tokenizer, vocab: &Vocab) -> Self {
        let words: Vec<Vec<u8>> = vocab
            .token_bytes
            .iter()
            .enumerate()
            .map(|(i, b)| match b {
                Some(b) if !b.is_empty() => b.clone(),
                _ => {
                    let mut name = format!(".<[{i}]>").into_bytes();
                    name[0] = TokTrie::SPECIAL_TOKEN_MARKER;
                    name
                }
            })
            .collect();
        let eos = vocab.eos.first().copied().unwrap_or(0);
        let info = TokRxInfo::new(words.len() as u32, eos);
        let mut trie = TokTrie::from(&info, &words);
        if vocab.eos.len() > 1 {
            trie = trie.with_eos_tokens(&vocab.eos);
        }
        PlainEnv {
            trie,
            tokenizer: tokenizer.clone(),
        }
    }
}

impl TokenizerEnv for PlainEnv {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }

    fn tokenize_bytes(&self, s: &[u8]) -> Vec<TokenId> {
        self.trie
            .tokenize_with_greedy_fallback(s, |s| self.tokenizer.encode_fragment(s))
    }
}

fn add_json_options(schema: &mut Value, whitespace: Option<&str>) {
    if let (Some(ws), Some(obj)) = (whitespace, schema.as_object_mut()) {
        obj.insert(
            "x-guidance".into(),
            json!({"whitespace_flexible": true, "whitespace_pattern": ws}),
        );
    }
}

pub(crate) struct LlgGrammar {
    matcher: Matcher,
    eos: Arc<Vec<TokenId>>,
    vocab_size: usize,
    finished: bool,
    /// Whether the EOS that finished the grammar went through the matcher.
    eos_in_matcher: bool,
}

impl LlgGrammar {
    fn allowed(&mut self, token: TokenId) -> bool {
        match self.matcher.compute_mask_or_eos() {
            Ok(m) => (token as usize) < m.len() && m.is_allowed(token),
            Err(_) => false,
        }
    }
}

impl Grammar for LlgGrammar {
    fn accept_token(&mut self, token: TokenId) -> Result<(), GrammarError> {
        if self.finished {
            return Err(GrammarError::Finished);
        }
        let is_eos = self.eos.contains(&token);
        if is_eos && self.matcher.is_stopped() {
            self.finished = true;
            self.eos_in_matcher = false;
            return Ok(());
        }
        // A rejected token puts the matcher in a sticky error state, so
        // check first.
        if !self.allowed(token) {
            return Err(GrammarError::TokenRejected(token));
        }
        self.matcher.consume_token(token).map_err(invalid)?;
        if is_eos && self.matcher.is_stopped() {
            self.finished = true;
            self.eos_in_matcher = true;
        }
        Ok(())
    }

    fn try_accept_tokens(&mut self, tokens: &[TokenId]) -> bool {
        for (done, &t) in tokens.iter().enumerate() {
            if self.accept_token(t).is_err() {
                self.rollback(done);
                return false;
            }
        }
        true
    }

    fn rollback(&mut self, mut k: usize) {
        if k == 0 {
            return;
        }
        if self.finished {
            self.finished = false;
            if !self.eos_in_matcher {
                k -= 1;
            }
            self.eos_in_matcher = false;
        }
        if k > 0 {
            let _ = self.matcher.rollback(k);
        }
    }

    fn is_terminated(&self) -> bool {
        self.finished
    }

    fn fill_vocab_mask(&mut self, mask: &mut TokenBitmask) {
        mask.clear();
        if self.finished {
            for &t in self.eos.iter() {
                mask.allow(t);
            }
            return;
        }
        if let Ok(m) = self.matcher.compute_mask_or_eos() {
            let src = m.as_slice();
            for (dst, w) in mask.words_mut().iter_mut().zip(src) {
                *dst = *w;
            }
        }
    }

    fn copy(&self) -> Box<dyn Grammar> {
        Box::new(LlgGrammar {
            matcher: self.matcher.deep_clone(),
            eos: self.eos.clone(),
            vocab_size: self.vocab_size,
            finished: self.finished,
            eos_in_matcher: self.eos_in_matcher,
        })
    }

    fn jump_forward(&mut self) -> Option<String> {
        if self.finished {
            return None;
        }
        let bytes = self.matcher.compute_ff_bytes();
        let valid = match std::str::from_utf8(&bytes) {
            Ok(_) => bytes.len(),
            Err(e) => e.valid_up_to(),
        };
        let s = String::from_utf8(bytes[..valid].to_vec()).ok()?;
        (!s.is_empty()).then_some(s)
    }
}

/// GBNF (`root ::= ...`, the EBNF dialect xgrammar and llama.cpp use) to
/// llguidance's Lark syntax. Text without `::=` is taken as Lark already.
pub fn ebnf_to_lark(text: &str) -> Result<String, GrammarError> {
    if !text.contains("::=") {
        return Ok(text.to_string());
    }
    let rule_name = |n: &str| -> String {
        if n == "root" {
            return "start".into();
        }
        let mut s: String = n
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() {
                    c.to_ascii_lowercase()
                } else {
                    '_'
                }
            })
            .collect();
        if s == "start" || s.starts_with(|c: char| c.is_ascii_digit()) {
            s.insert_str(0, "r_");
        }
        s
    };
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        match c {
            '#' => {
                while i < chars.len() && chars[i] != '\n' {
                    i += 1;
                }
            }
            '"' => {
                let start = i;
                i += 1;
                while i < chars.len() && chars[i] != '"' {
                    if chars[i] == '\\' {
                        i += 1;
                    }
                    i += 1;
                }
                if i >= chars.len() {
                    return Err(GrammarError::Invalid("EBNF: unterminated string".into()));
                }
                i += 1;
                out.extend(&chars[start..i]);
            }
            '[' => {
                out.push_str("/[");
                i += 1;
                while i < chars.len() && chars[i] != ']' {
                    if chars[i] == '\\' {
                        out.push('\\');
                        i += 1;
                        if i < chars.len() {
                            out.push(chars[i]);
                        }
                    } else if chars[i] == '/' {
                        out.push_str("\\/");
                    } else {
                        out.push(chars[i]);
                    }
                    i += 1;
                }
                if i >= chars.len() {
                    return Err(GrammarError::Invalid(
                        "EBNF: unterminated character class".into(),
                    ));
                }
                out.push_str("]/");
                i += 1;
            }
            c if c.is_ascii_alphabetic() || c == '_' => {
                let start = i;
                while i < chars.len()
                    && (chars[i].is_ascii_alphanumeric() || chars[i] == '_' || chars[i] == '-')
                {
                    i += 1;
                }
                let name: String = chars[start..i].iter().collect();
                let mut j = i;
                while j < chars.len() && (chars[j] == ' ' || chars[j] == '\t') {
                    j += 1;
                }
                let is_def = chars[j..].starts_with(&[':', ':', '=']);
                if is_def {
                    out.push('\n');
                    out.push_str(&rule_name(&name));
                    out.push(':');
                    i = j + 3;
                } else {
                    out.push_str(&rule_name(&name));
                }
            }
            '\n' => {
                out.push(' ');
                i += 1;
            }
            _ => {
                out.push(c);
                i += 1;
            }
        }
    }
    Ok(out.trim().to_string() + "\n")
}

/// SGLang's legacy structural tag, as a Lark grammar: free text that never
/// contains a trigger, and wherever a trigger appears, one of the tags it
/// starts (`begin`, a JSON value for `schema`, `end`).
pub fn structural_tag_to_lark(text: &str) -> Result<String, GrammarError> {
    let tag: Value = serde_json::from_str(text).map_err(invalid)?;
    let structures = tag
        .get("structures")
        .and_then(Value::as_array)
        .ok_or_else(|| GrammarError::Unsupported("structural tag without structures".into()))?;
    let triggers: Vec<&str> = tag
        .get("triggers")
        .and_then(Value::as_array)
        .ok_or_else(|| GrammarError::Invalid("structural tag without triggers".into()))?
        .iter()
        .filter_map(Value::as_str)
        .collect();
    if triggers.is_empty() || structures.is_empty() {
        return Err(GrammarError::Invalid("structural tag is empty".into()));
    }
    let lit = |s: &str| serde_json::to_string(s).expect("string");
    // Free text is split at the first trigger: TRIG_k is "text without any
    // trigger, then trigger k" as one lexeme, so the lexer never has to
    // decide where plain text ends. The rest of the tag follows.
    let mut tags_for: Vec<Vec<String>> = vec![Vec::new(); triggers.len()];
    let mut rules = Vec::new();
    for (i, s) in structures.iter().enumerate() {
        let begin = s.get("begin").and_then(Value::as_str).unwrap_or_default();
        let end = s.get("end").and_then(Value::as_str).unwrap_or_default();
        let schema = s.get("schema").cloned().unwrap_or(json!({}));
        let Some(k) = triggers.iter().position(|t| begin.starts_with(t)) else {
            return Err(GrammarError::Invalid(format!(
                "structure begin {begin:?} starts with no trigger"
            )));
        };
        let rest = &begin[triggers[k].len()..];
        let mut rule = format!("tag_{i}:");
        if !rest.is_empty() {
            rule.push_str(&format!(" {}", lit(rest)));
        }
        rule.push_str(&format!(" %json {schema}"));
        if !end.is_empty() {
            rule.push_str(&format!(" {}", lit(end)));
        }
        rules.push(rule);
        tags_for[k].push(format!("tag_{i}"));
    }
    let trig_rx = triggers
        .iter()
        .map(|t| regex_syntax::escape(t).replace('/', "\\/"))
        .collect::<Vec<_>>()
        .join("|");
    let mut segs = Vec::new();
    for (k, t) in triggers.iter().enumerate() {
        if tags_for[k].is_empty() {
            continue;
        }
        rules.push(format!("TRIG_{k}: NO_TRIGGER {}", lit(t)));
        segs.push(format!("TRIG_{k} ({})", tags_for[k].join(" | ")));
    }
    Ok(format!(
        "start: seg* TEXT?\nseg: {}\nNO_TRIGGER: /(.|\\n)*/ & ~/(.|\\n)*({trig_rx})(.|\\n)*/\nTEXT: /(.|\\n)+/ & ~/(.|\\n)*({trig_rx})(.|\\n)*/\n{}\n",
        segs.join(" | "),
        rules.join("\n")
    ))
}
