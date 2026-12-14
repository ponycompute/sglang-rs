//! Grammar-constrained decoding, ported from SGLang's
//! `srt/constrained` package.
//!
//! A request with a structured-output constraint (`regex`, `json_schema`,
//! `ebnf` or `structural_tag` in SGLang's sampling params, or the OpenAI
//! `response_format`) gets a [`Grammar`] object. Before each sampling step
//! the engine asks the grammar for a [`TokenBitmask`] of allowed tokens and
//! masks the logits; after sampling it feeds the chosen token back with
//! [`Grammar::accept_token`]. Speculative decoding uses
//! [`Grammar::try_accept_tokens`] and [`Grammar::rollback`], and
//! jump-forward decoding uses [`Grammar::jump_forward`].
//!
//! Two backends, matching two of SGLang's three:
//!
//! - [`Backend::Outlines`]: our own port of the outlines approach. The
//!   regex (or the regex built from a JSON schema) becomes an anchored
//!   byte-level DFA, and each DFA state's allowed tokens are found by
//!   walking a byte trie of the vocabulary, then cached.
//! - [`Backend::Llguidance`] (Cargo feature `llguidance`, on by default):
//!   Microsoft's llguidance, which also handles EBNF/Lark grammars and
//!   structural tags.
//!
//! SGLang's default xgrammar backend is a C++ library and is not ported.

mod bitmask;
pub mod json_schema;
#[cfg(feature = "llguidance")]
mod llg;
mod regex_backend;
#[cfg(test)]
mod tests;

pub use bitmask::TokenBitmask;
pub use regex_backend::{RegexGrammar, RegexIndex};

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use sglang_tokenizer::Tokenizer;

pub type TokenId = u32;

/// Why a grammar could not be built or used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GrammarError {
    /// The regex, schema or grammar text is invalid.
    Invalid(String),
    /// The backend does not support this kind of constraint.
    Unsupported(String),
    /// The token is not allowed in the current state.
    TokenRejected(TokenId),
    /// The grammar already ended.
    Finished,
}

impl std::fmt::Display for GrammarError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GrammarError::Invalid(m) => write!(f, "invalid grammar: {m}"),
            GrammarError::Unsupported(m) => write!(f, "unsupported grammar: {m}"),
            GrammarError::TokenRejected(t) => write!(f, "token {t} is not allowed here"),
            GrammarError::Finished => write!(f, "grammar already finished"),
        }
    }
}

impl std::error::Error for GrammarError {}

/// The per-request constraint object, SGLang's `BaseGrammarObject`.
pub trait Grammar: Send {
    /// Feeds one sampled token. An end-of-sequence token is accepted only
    /// where the grammar may end, and finishes it.
    fn accept_token(&mut self, token: TokenId) -> Result<(), GrammarError>;

    /// Feeds several tokens, all or none (speculative verification).
    fn try_accept_tokens(&mut self, tokens: &[TokenId]) -> bool;

    /// Undoes the last `k` accepted tokens.
    fn rollback(&mut self, k: usize);

    /// Whether an end-of-sequence token was accepted.
    fn is_terminated(&self) -> bool;

    /// Writes the allowed next tokens into `mask` (cleared first).
    fn fill_vocab_mask(&mut self, mask: &mut TokenBitmask);

    /// A fresh copy in the same state, for a new request from the cache.
    fn copy(&self) -> Box<dyn Grammar>;

    /// Text the grammar forces next, if any (jump-forward decoding). The
    /// engine appends it, retokenizes and calls [`Grammar::jump_and_retokenize`].
    fn jump_forward(&mut self) -> Option<String> {
        None
    }

    /// Replaces the output tokens after a jump-forward retokenization:
    /// rolls back to the common prefix of `old` and `new`, then accepts the
    /// rest of `new`.
    fn jump_and_retokenize(&mut self, old: &[TokenId], new: &[TokenId]) -> bool {
        let common = old.iter().zip(new).take_while(|(a, b)| a == b).count();
        self.rollback(old.len() - common);
        self.try_accept_tokens(&new[common..])
    }
}

/// What a request asks for, SGLang's `(key_type, key_string)` pair.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum GrammarSpec {
    /// A Rust-syntax regex the whole output must match.
    Regex(String),
    /// A JSON schema, as JSON text.
    JsonSchema(String),
    /// Any JSON object (`response_format: {"type": "json_object"}`).
    JsonObject,
    /// One of these literal strings.
    Choice(Vec<String>),
    /// An EBNF grammar: GBNF (`root ::= ...`) or llguidance Lark (`start: ...`).
    Ebnf(String),
    /// SGLang's legacy structural tag JSON (`structures` + `triggers`).
    StructuralTag(String),
}

/// Which engine compiles grammars.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    /// The built-in DFA backend (regex, JSON schema, choice).
    Outlines,
    /// llguidance (everything, including EBNF and structural tags).
    #[cfg(feature = "llguidance")]
    Llguidance,
}

impl Default for Backend {
    fn default() -> Self {
        #[cfg(feature = "llguidance")]
        return Backend::Llguidance;
        #[cfg(not(feature = "llguidance"))]
        return Backend::Outlines;
    }
}

/// Backend settings, mirroring SGLang's server args.
#[derive(Debug, Clone)]
pub struct GrammarConfig {
    pub backend: Backend,
    /// Whitespace allowed between JSON tokens (outlines' `whitespace_pattern`).
    /// `None` uses outlines' default, at most one space.
    pub whitespace_pattern: Option<String>,
    /// The model's vocabulary size if it is larger than the tokenizer's
    /// (padded embedding rows are never allowed).
    pub vocab_size: Option<usize>,
    /// End-of-sequence ids. `None` uses [`Tokenizer::eos_token_ids`].
    pub eos_token_ids: Option<Vec<TokenId>>,
    /// Maximum number of compiled grammars kept for reuse.
    pub cache_size: usize,
}

impl Default for GrammarConfig {
    fn default() -> Self {
        GrammarConfig {
            backend: Backend::default(),
            whitespace_pattern: None,
            vocab_size: None,
            eos_token_ids: None,
            cache_size: 256,
        }
    }
}

/// The vocabulary as grammar engines see it.
pub struct Vocab {
    pub vocab_size: usize,
    pub token_bytes: Vec<Option<Vec<u8>>>,
    pub eos: Vec<TokenId>,
}

/// Compiles [`GrammarSpec`]s into [`Grammar`] objects and caches them,
/// SGLang's `BaseGrammarBackend`.
pub struct GrammarBackend {
    config: GrammarConfig,
    vocab: Arc<Vocab>,
    trie: Arc<regex_backend::TokenTrie>,
    cache: Mutex<GrammarCache>,
    #[cfg(feature = "llguidance")]
    llg: Option<llg::LlgFactory>,
}

#[derive(Default)]
struct GrammarCache {
    map: HashMap<GrammarSpec, Box<dyn Grammar>>,
    order: Vec<GrammarSpec>,
}

impl GrammarBackend {
    pub fn new(tokenizer: &Tokenizer, config: GrammarConfig) -> Result<Self, GrammarError> {
        let mut token_bytes = tokenizer.token_bytes();
        let vocab_size = config.vocab_size.unwrap_or(0).max(token_bytes.len());
        token_bytes.resize(vocab_size, None);
        let eos = config
            .eos_token_ids
            .clone()
            .unwrap_or_else(|| tokenizer.eos_token_ids());
        let vocab = Arc::new(Vocab {
            vocab_size,
            token_bytes,
            eos,
        });
        let trie = Arc::new(regex_backend::TokenTrie::new(&vocab.token_bytes));
        #[cfg(feature = "llguidance")]
        let llg = match config.backend {
            Backend::Llguidance => Some(llg::LlgFactory::new(tokenizer, &vocab)?),
            Backend::Outlines => None,
        };
        Ok(GrammarBackend {
            config,
            vocab,
            trie,
            cache: Mutex::new(GrammarCache::default()),
            #[cfg(feature = "llguidance")]
            llg,
        })
    }

    pub fn vocab(&self) -> &Vocab {
        &self.vocab
    }

    pub fn backend(&self) -> Backend {
        self.config.backend
    }

    /// A grammar for `spec`, from the cache when it was compiled before.
    pub fn get(&self, spec: &GrammarSpec) -> Result<Box<dyn Grammar>, GrammarError> {
        if let Some(g) = self.cache.lock().unwrap().map.get(spec) {
            return Ok(g.copy());
        }
        let g = self.compile(spec)?;
        let copy = g.copy();
        let mut cache = self.cache.lock().unwrap();
        if self.config.cache_size > 0 {
            if cache.order.len() >= self.config.cache_size {
                let old = cache.order.remove(0);
                cache.map.remove(&old);
            }
            cache.order.push(spec.clone());
            cache.map.insert(spec.clone(), g);
        }
        Ok(copy)
    }

    /// Compiles `spec` without the cache.
    pub fn compile(&self, spec: &GrammarSpec) -> Result<Box<dyn Grammar>, GrammarError> {
        match self.config.backend {
            Backend::Outlines => self.compile_outlines(spec),
            #[cfg(feature = "llguidance")]
            Backend::Llguidance => self
                .llg
                .as_ref()
                .expect("llguidance factory")
                .compile(spec, self.config.whitespace_pattern.as_deref()),
        }
    }

    fn compile_outlines(&self, spec: &GrammarSpec) -> Result<Box<dyn Grammar>, GrammarError> {
        let ws = self.config.whitespace_pattern.as_deref();
        let regex = match spec {
            GrammarSpec::Regex(r) => r.clone(),
            GrammarSpec::JsonSchema(s) => {
                let schema: serde_json::Value = serde_json::from_str(s)
                    .map_err(|e| GrammarError::Invalid(format!("JSON schema: {e}")))?;
                json_schema::build_regex_from_schema(&schema, ws)?
            }
            GrammarSpec::JsonObject => json_schema::json_object_regex(ws),
            GrammarSpec::Choice(choices) => choices
                .iter()
                .map(|c| regex_syntax::escape(c))
                .collect::<Vec<_>>()
                .join("|"),
            GrammarSpec::Ebnf(_) | GrammarSpec::StructuralTag(_) => {
                return Err(GrammarError::Unsupported(
                    "EBNF and structural tags need the llguidance backend".into(),
                ))
            }
        };
        let index = RegexIndex::new(&regex, self.vocab.clone(), self.trie.clone())?;
        Ok(Box::new(RegexGrammar::new(Arc::new(index))))
    }
}
