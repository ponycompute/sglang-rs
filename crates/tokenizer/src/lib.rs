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

    /// Encodes a sentence pair with the tokenizer's pair template (a
    /// cross-encoder's `tokenizer(query, document)`).
    pub fn encode_pair(
        &self,
        first: &str,
        second: &str,
        add_special_tokens: bool,
    ) -> Result<Vec<u32>, TokenizerError> {
        Ok(self
            .inner
            .encode((first, second), add_special_tokens)
            .map_err(err)?
            .get_ids()
            .to_vec())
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

    /// The bytes each id stands for, for grammar engines that walk token
    /// bytes through an automaton. Special tokens map to `None`. Byte-level
    /// BPE vocabularies (GPT-2, Llama 3, Qwen) are mapped back through the
    /// byte alphabet; SentencePiece-style ones turn `▁` into a space and
    /// `<0xNN>` byte-fallback tokens into that byte.
    pub fn token_bytes(&self) -> Vec<Option<Vec<u8>>> {
        let byte_level = matches!(
            self.inner.get_decoder(),
            Some(tokenizers::DecoderWrapper::ByteLevel(_))
        );
        let unicode_to_byte: std::collections::HashMap<char, u8> = testing::bytes_to_unicode()
            .iter()
            .enumerate()
            .map(|(b, &c)| (c, b as u8))
            .collect();
        let special: std::collections::HashSet<u32> = self
            .inner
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
                let tok = self.inner.id_to_token(id)?;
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
        let with = self.encode("", true).ok()?;
        let without = self.encode("", false).ok()?;
        (without.is_empty() && !with.is_empty()).then(|| with[0])
    }

    /// Ids of the special tokens that end generation by default: the
    /// usual end-of-sequence names that exist in this vocabulary.
    pub fn eos_token_ids(&self) -> Vec<u32> {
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
}
