//! Tokenization for sglang-rs, after SGLang's `TokenizerManager`,
//! `DetokenizerManager` and `managers/incremental_detokenize.py`.
//!
//! - [`Tokenizer`] wraps a Hugging Face `tokenizer.json` (the `tokenizers`
//!   crate, the same Rust code `transformers` fast tokenizers run).
//! - [`IncrementalDetokenizer`] turns a stream of output ids into text
//!   deltas without splitting UTF-8 characters, with SGLang's
//!   surrogate/read offsets.
//! - [`StopStrings`] finds stop strings in generated text.
//! - [`ChatTemplate`] renders a Hugging Face Jinja chat template.
//! - [`ergo`]: Ergo's SentencePiece tokenizer ([`sentencepiece`], a Rust
//!   port of the C++ library's encoder and decoder).

mod chat;
mod detokenize;
pub mod ergo;
pub mod sentencepiece;
mod stop;
pub mod testing;
#[cfg(test)]
mod tests;

pub use chat::{ChatMessage, ChatTemplate, ChatTemplateError};
pub use detokenize::{find_printable_text, IncrementalDetokenizer, PROMPT_TAIL_LEN};
pub use ergo::ErgoTokenizer;
pub use stop::{StopMatch, StopStrings};

use std::path::Path;
use std::sync::Arc;

/// Errors from loading or running a tokenizer.
#[derive(Debug)]
pub struct TokenizerError(pub String);

impl std::fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "tokenizer error: {}", self.0)
    }
}

impl std::error::Error for TokenizerError {}

fn err(e: impl std::fmt::Display) -> TokenizerError {
    TokenizerError(e.to_string())
}

/// A Hugging Face tokenizer, or Ergo's SentencePiece one.
#[derive(Clone)]
pub struct Tokenizer {
    inner: Backend,
}

#[derive(Clone)]
enum Backend {
    Hf(Box<tokenizers::Tokenizer>),
    Ergo(Arc<ErgoTokenizer>),
}

impl std::fmt::Debug for Tokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tokenizer")
            .field("vocab_size", &self.vocab_size())
            .field("ergo", &self.ergo().is_some())
            .finish()
    }
}

impl Tokenizer {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, TokenizerError> {
        Ok(Self {
            inner: Backend::Hf(Box::new(
                tokenizers::Tokenizer::from_file(path).map_err(err)?,
            )),
        })
    }

    /// Loads the contents of a `tokenizer.json`.
    pub fn from_json(json: &str) -> Result<Self, TokenizerError> {
        Ok(Self {
            inner: Backend::Hf(Box::new(json.parse().map_err(err)?)),
        })
    }

    pub fn from_inner(inner: tokenizers::Tokenizer) -> Self {
        Self {
            inner: Backend::Hf(Box::new(inner)),
        }
    }

    pub fn from_ergo(tok: ErgoTokenizer) -> Self {
        Self {
            inner: Backend::Ergo(Arc::new(tok)),
        }
    }

    /// A model directory's tokenizer: Ergo's `tokenizer.model` when
    /// `tokenizer_config.json` names `ErgoTokenizer` (as SGLang's
    /// `get_tokenizer` decides), else `tokenizer.json`.
    pub fn from_dir(dir: &Path) -> Result<Self, TokenizerError> {
        if ErgoTokenizer::is_ergo_dir(dir) {
            return ErgoTokenizer::from_dir(dir)
                .map(Self::from_ergo)
                .map_err(TokenizerError);
        }
        Self::from_file(dir.join("tokenizer.json"))
    }

    /// The Hugging Face tokenizer, unless this is Ergo's.
    pub fn hf(&self) -> Option<&tokenizers::Tokenizer> {
        match &self.inner {
            Backend::Hf(t) => Some(t),
            Backend::Ergo(_) => None,
        }
    }

    /// Ergo's tokenizer, if this is one.
    pub fn ergo(&self) -> Option<&ErgoTokenizer> {
        match &self.inner {
            Backend::Ergo(t) => Some(t),
            Backend::Hf(_) => None,
        }
    }

    /// Ergo's tokenizer, shared (an output parser keeps one).
    pub fn ergo_shared(&self) -> Option<Arc<ErgoTokenizer>> {
        match &self.inner {
            Backend::Ergo(t) => Some(t.clone()),
            Backend::Hf(_) => None,
        }
    }

    /// Vocabulary size, added tokens included.
    pub fn vocab_size(&self) -> usize {
        match &self.inner {
            Backend::Hf(t) => t.get_vocab_size(true),
            Backend::Ergo(t) => t.vocab_size(),
        }
    }

    /// Encodes a sentence pair with the tokenizer's pair template (a
    /// cross-encoder's `tokenizer(query, document)`).
    pub fn encode_pair(
        &self,
        first: &str,
        second: &str,
        add_special_tokens: bool,
    ) -> Result<Vec<u32>, TokenizerError> {
        let Backend::Hf(t) = &self.inner else {
            return Err(TokenizerError(
                "Ergo's tokenizer does not encode sentence pairs".into(),
            ));
        };
        Ok(t.encode((first, second), add_special_tokens)
            .map_err(err)?
            .get_ids()
            .to_vec())
    }

    /// Encodes text; `add_special_tokens` adds what the tokenizer's
    /// post-processor adds (Ergo's: a BOS).
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, TokenizerError> {
        match &self.inner {
            Backend::Hf(t) => Ok(t
                .encode(text, add_special_tokens)
                .map_err(err)?
                .get_ids()
                .to_vec()),
            Backend::Ergo(t) => Ok(t.encode(text, add_special_tokens)),
        }
    }

    /// Encodes a fragment of a longer text, for grammar engines: as
    /// [`encode`](Self::encode) without special tokens, and without
    /// SentencePiece's dummy prefix.
    pub fn encode_fragment(&self, text: &str) -> Vec<u32> {
        match &self.inner {
            Backend::Hf(t) => t
                .encode(text, false)
                .map(|e| e.get_ids().to_vec())
                .unwrap_or_default(),
            Backend::Ergo(t) => t.sentencepiece().encode_with(text, false),
        }
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, TokenizerError> {
        match &self.inner {
            Backend::Hf(t) => t.decode(ids, skip_special_tokens).map_err(err),
            Backend::Ergo(t) => Ok(t.decode(ids, skip_special_tokens)),
        }
    }

    /// The id of a token; `None` when it is not in the vocabulary.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        match &self.inner {
            Backend::Hf(t) => t.token_to_id(token),
            Backend::Ergo(t) => {
                let sp = t.sentencepiece();
                sp.contains(token).then(|| sp.piece_to_id(token))
            }
        }
    }

    pub fn id_to_token(&self, id: u32) -> Option<String> {
        match &self.inner {
            Backend::Hf(t) => t.id_to_token(id),
            Backend::Ergo(t) => t.sentencepiece().id_to_piece(id).map(str::to_string),
        }
    }

    /// Whether `id` is one of the tokenizer's special tokens (Ergo: its
    /// CONTROL pieces and the unknown piece).
    pub fn is_special(&self, id: u32) -> bool {
        match &self.inner {
            Backend::Hf(t) => t
                .get_added_tokens_decoder()
                .get(&id)
                .is_some_and(|a| a.special),
            Backend::Ergo(t) => t.is_special(id),
        }
    }

    /// The bytes each id stands for, for grammar engines that walk token
    /// bytes through an automaton. Special tokens map to `None`. Byte-level
    /// BPE vocabularies (GPT-2, Llama 3, Qwen) are mapped back through the
    /// byte alphabet; SentencePiece-style ones turn `▁` into a space and
    /// `<0xNN>` byte-fallback tokens into that byte.
    pub fn token_bytes(&self) -> Vec<Option<Vec<u8>>> {
        let hf = match &self.inner {
            Backend::Hf(t) => t,
            Backend::Ergo(t) => {
                // As `ErgoTokenizer._xgrammar_spelling` spells them, with the
                // special ids (CONTROL pieces, unknown) left out.
                let sp = t.sentencepiece();
                return (0..sp.vocab_size() as u32)
                    .map(|id| {
                        let piece = sp.id_to_piece(id)?;
                        if t.is_special(id) {
                            None
                        } else if sp.is_byte(id) {
                            u8::from_str_radix(&piece[3..5], 16).ok().map(|b| vec![b])
                        } else {
                            Some(piece.replace('\u{2581}', " ").into_bytes())
                        }
                    })
                    .collect();
            }
        };
        let byte_level = matches!(
            hf.get_decoder(),
            Some(tokenizers::DecoderWrapper::ByteLevel(_))
        );
        let unicode_to_byte: std::collections::HashMap<char, u8> = testing::bytes_to_unicode()
            .iter()
            .enumerate()
            .map(|(b, &c)| (c, b as u8))
            .collect();
        let special: std::collections::HashSet<u32> = hf
            .get_added_tokens_decoder()
            .iter()
            .filter(|(_, t)| t.special)
            .map(|(&id, _)| id)
            .collect();
        (0..self.vocab_size() as u32)
            .map(|id| {
                if special.contains(&id) {
                    return None;
                }
                let tok = hf.id_to_token(id)?;
                if byte_level {
                    tok.chars()
                        .map(|c| unicode_to_byte.get(&c).copied())
                        .collect()
                } else if let Some(hex) = tok
                    .strip_prefix("<0x")
                    .and_then(|t| t.strip_suffix('>'))
                    .filter(|h| h.len() == 2)
                {
                    u8::from_str_radix(hex, 16).ok().map(|b| vec![b])
                } else {
                    Some(tok.replace('\u{2581}', " ").into_bytes())
                }
            })
            .collect()
    }

    /// The beginning-of-sequence token the tokenizer's post-processor puts
    /// in front of an encoded text, if any.
    pub fn bos_token_id(&self) -> Option<u32> {
        if let Backend::Ergo(t) = &self.inner {
            return Some(t.bos_token_id());
        }
        let with = self.encode("", true).ok()?;
        let without = self.encode("", false).ok()?;
        (without.is_empty() && !with.is_empty()).then(|| with[0])
    }

    /// Ids of the special tokens that end generation by default: the
    /// usual end-of-sequence names that exist in this vocabulary.
    pub fn eos_token_ids(&self) -> Vec<u32> {
        if let Backend::Ergo(t) = &self.inner {
            return vec![t.eos_token_id()];
        }
        [
            "</s>",
            "<|endoftext|>",
            "<|eot_id|>",
            "<|end_of_text|>",
            "<|im_end|>",
            "<eos>",
            "<|eos|>",
        ]
        .iter()
        .filter_map(|t| self.token_to_id(t))
        .collect()
    }

    /// Tokens that end generation like EOS whatever the model config
    /// says (SGLang's `additional_stop_token_ids`; Ergo: the
    /// message-closing CONTROL piece).
    pub fn additional_stop_token_ids(&self) -> Vec<u32> {
        match &self.inner {
            Backend::Hf(_) => Vec::new(),
            Backend::Ergo(t) => t.additional_stop_token_ids(),
        }
    }
}
