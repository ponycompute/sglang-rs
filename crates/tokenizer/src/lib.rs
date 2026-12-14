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

mod chat;
mod detokenize;
mod stop;
pub mod testing;
#[cfg(test)]
mod tests;

pub use chat::{ChatMessage, ChatTemplate, ChatTemplateError};
pub use detokenize::{find_printable_text, IncrementalDetokenizer, PROMPT_TAIL_LEN};
pub use stop::{StopMatch, StopStrings};

use std::path::Path;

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

/// A Hugging Face tokenizer.
#[derive(Clone)]
pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
}

impl std::fmt::Debug for Tokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tokenizer")
            .field("vocab_size", &self.vocab_size())
            .finish()
    }
}

impl Tokenizer {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, TokenizerError> {
        Ok(Self {
            inner: tokenizers::Tokenizer::from_file(path).map_err(err)?,
        })
    }

    /// Loads the contents of a `tokenizer.json`.
    pub fn from_json(json: &str) -> Result<Self, TokenizerError> {
        Ok(Self {
            inner: json.parse().map_err(err)?,
        })
    }

    pub fn from_inner(inner: tokenizers::Tokenizer) -> Self {
        Self { inner }
    }

    pub fn inner(&self) -> &tokenizers::Tokenizer {
        &self.inner
    }

    /// Vocabulary size, added tokens included.
    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, TokenizerError> {
        Ok(self
            .inner
            .encode(text, add_special_tokens)
            .map_err(err)?
            .get_ids()
            .to_vec())
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, TokenizerError> {
        self.inner.decode(ids, skip_special_tokens).map_err(err)
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    pub fn id_to_token(&self, id: u32) -> Option<String> {
        self.inner.id_to_token(id)
    }

    /// The text form of every id, for grammar compilers that work on the
    /// raw token strings. Ids with no token map to an empty string.
    pub fn decoded_vocab(&self) -> Vec<String> {
        (0..self.vocab_size() as u32)
            .map(|id| self.decode(&[id], false).unwrap_or_default())
            .collect()
    }
}
