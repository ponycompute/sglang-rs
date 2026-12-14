//! Incremental detokenization, after SGLang's `DetokenizeState`.
//!
//! Decoding one token at a time breaks characters that span several tokens
//! (byte-level BPE splits most non-ASCII characters) and loses the spaces
//! some tokenizers add between tokens. SGLang keeps two offsets into the id
//! list: text is decoded from the *surrogate* offset, a few tokens back, so
//! the tokenizer sees context, and only the part after the *read* offset is
//! new. A delta ending in U+FFFD is an incomplete character and is held
//! back; so is an unfinished word, by `find_printable_text`.

use crate::{StopMatch, Tokenizer, TokenizerError};

/// Prompt tokens kept as decoding context (SGLang: `PROMPT_TAIL_LEN`).
pub const PROMPT_TAIL_LEN: usize = 5;

const REPLACEMENT: char = '\u{FFFD}';

fn is_cjk(c: char) -> bool {
    matches!(c as u32,
        0x4E00..=0x9FFF
        | 0x3400..=0x4DBF
        | 0x20000..=0x2A6DF
        | 0x2A700..=0x2B73F
        | 0x2B740..=0x2B81F
        | 0x2B820..=0x2CEAF
        | 0xF900..=0xFAFF
        | 0x2F800..=0x2FA1F)
}

/// The longest prefix of `text` made of whole words (SGLang:
/// `find_printable_text`): all of it after a newline or a CJK character,
/// otherwise up to the last space.
pub fn find_printable_text(text: &str) -> &str {
    let mut rev = text.chars().rev();
    let last = rev.next();
    let second = rev.next();
    if text.ends_with('\n') || last.is_some_and(is_cjk) {
        return text;
    }
    if let (Some(l), Some(s)) = (last, second) {
        if is_cjk(s) {
            return &text[..text.len() - l.len_utf8()];
        }
    }
    match text.rfind(' ') {
        Some(i) => &text[..i + 1],
        None => "",
    }
}

/// Drops the first `n` characters of `s`.
fn skip_chars(s: &str, n: usize) -> &str {
    match s.char_indices().nth(n) {
        Some((i, _)) => &s[i..],
        None => "",
    }
}

/// Streams one request's output ids as text.
#[derive(Debug, Clone)]
pub struct IncrementalDetokenizer {
    ids: Vec<u32>,
    surr_offset: usize,
    read_offset: usize,
    skip_special_tokens: bool,
    /// Text of every id up to `read_offset`, past the prompt tail.
    decoded: String,
    decoded_chars: usize,
    /// Characters already handed out.
    sent_chars: usize,
    finished: bool,
}

impl IncrementalDetokenizer {
    /// Starts with the last [`PROMPT_TAIL_LEN`] prompt ids as context.
    pub fn new(prompt_ids: &[u32], skip_special_tokens: bool) -> Self {
        let tail = &prompt_ids[prompt_ids.len().saturating_sub(PROMPT_TAIL_LEN)..];
        Self {
            ids: tail.to_vec(),
            surr_offset: 0,
            read_offset: tail.len(),
            skip_special_tokens,
            decoded: String::new(),
            decoded_chars: 0,
            sent_chars: 0,
            finished: false,
        }
    }

    fn texts(&self, tok: &Tokenizer, read_ids: &[u32]) -> Result<(String, String), TokenizerError> {
        let read = tok.decode(read_ids, self.skip_special_tokens)?;
        let surr = tok.decode(
            &self.ids[self.surr_offset..self.read_offset],
            self.skip_special_tokens,
        )?;
        Ok((read, surr))
    }

    /// Adds newly generated ids; returns the text that can be shown now.
    pub fn step(&mut self, tok: &Tokenizer, new_ids: &[u32]) -> Result<String, TokenizerError> {
        assert!(!self.finished, "step after finish");
        self.ids.extend_from_slice(new_ids);
        let (read, surr) = self.texts(tok, &self.ids[self.surr_offset..])?;
        let new_text = skip_chars(&read, surr.chars().count());
        let pending = self.sent_chars - self.decoded_chars;
        if !new_text.is_empty() && !new_text.ends_with(REPLACEMENT) {
            self.decoded.push_str(new_text);
            self.decoded_chars += new_text.chars().count();
            self.surr_offset = self.read_offset;
            self.read_offset = self.ids.len();
            self.sent_chars = self.decoded_chars;
            Ok(skip_chars(new_text, pending).to_string())
        } else {
            let printable = find_printable_text(new_text);
            let n = printable.chars().count();
            self.sent_chars = self.decoded_chars + n;
            Ok(skip_chars(printable, pending).to_string())
        }
    }

    /// Adds the last ids and returns the rest of the text. With a matched
    /// stop, the text is cut before it (at it, with `no_stop_trim`, the stop
    /// is kept); a stop token is dropped unless `no_stop_trim`.
    pub fn finish(
        &mut self,
        tok: &Tokenizer,
        new_ids: &[u32],
        stop: Option<&StopMatch>,
        no_stop_trim: bool,
    ) -> Result<String, TokenizerError> {
        assert!(!self.finished, "finish twice");
        self.finished = true;
        self.ids.extend_from_slice(new_ids);
        let mut read_ids = &self.ids[self.surr_offset..];
        if let Some(StopMatch::Token(_)) = stop {
            if !no_stop_trim && read_ids.len() > self.read_offset - self.surr_offset {
                read_ids = &read_ids[..read_ids.len() - 1];
            }
        }
        let (read, surr) = self.texts(tok, read_ids)?;
        let new_text = skip_chars(&read, surr.chars().count());
        let mut output = format!("{}{}", self.decoded, new_text);
        if let Some(StopMatch::Str(s)) = stop {
            if let Some(pos) = output.find(s.as_str()) {
                output.truncate(if no_stop_trim { pos + s.len() } else { pos });
            }
        }
        let rest = skip_chars(&output, self.sent_chars).to_string();
        self.sent_chars = output.chars().count();
        self.decoded = output;
        self.decoded_chars = self.sent_chars;
        Ok(rest)
    }

    /// The text handed out so far, once finished; before that, the text
    /// decoded so far, which may run ahead of what was handed out.
    pub fn text(&self) -> &str {
        &self.decoded
    }
}
