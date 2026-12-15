//! Ergo's tokenizer (SGLang's `tokenizer/ergo_tokenizer.py`): a
//! SentencePiece model whose CONTROL pieces `<ctrl0>`, `<ctrl100>`,
//! `<ctrl1>` … `<ctrl4>` frame messages, reasoning and tool calls by token
//! id; its chat encoding ([`chat`]) and output parser ([`output`]) from
//! SGLang's `entrypoints/openai/serving_ergo.py`.

pub mod chat;
pub mod output;
pub mod pyjson;

pub use chat::{
    continues_final_assistant, encode_messages, joined_assistant_indices, ChatOptions,
    COMPLETION_ONLY_ERROR, DEFAULT_SYSTEM_PROMPT,
};
pub use output::{
    ErgoOutputDelta, ErgoOutputParser, ErgoToolCall, Matched, ParserOptions, Segment,
};

use std::collections::HashSet;
use std::path::Path;

use crate::sentencepiece::SentencePiece;

/// The CONTROL pieces, in `ErgoControlProtocol`'s field order.
const CONTROL_PIECES: [&str; 6] = [
    "<ctrl0>",
    "<ctrl100>",
    "<ctrl1>",
    "<ctrl2>",
    "<ctrl3>",
    "<ctrl4>",
];

/// The ids that frame Ergo's chat (SGLang's `ErgoControlProtocol`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ErgoControlProtocol {
    /// `<ctrl0>`: opens a message after its speaker label.
    pub open_id: u32,
    /// `<ctrl100>`: closes a message; also a stop token.
    pub close_id: u32,
    /// `<ctrl1>` / `<ctrl2>`: around reasoning.
    pub reasoning_open_id: u32,
    pub reasoning_close_id: u32,
    /// `<ctrl3>` / `<ctrl4>`: around a tool call's JSON.
    pub function_open_id: u32,
    pub function_close_id: u32,
}

impl ErgoControlProtocol {
    /// `ErgoControlProtocol.from_sentencepiece`: `None` when none of the
    /// pieces is a CONTROL piece of the model (a completion-only
    /// tokenizer), an error naming them when only some are.
    pub fn from_sentencepiece(sp: &SentencePiece) -> Result<Option<Self>, String> {
        let ids = CONTROL_PIECES.map(|p| sp.piece_to_id(p));
        let bad: Vec<&str> = CONTROL_PIECES
            .iter()
            .zip(ids)
            .filter(|&(p, id)| sp.id_to_piece(id) != Some(p) || !sp.is_control(id))
            .map(|(p, _)| *p)
            .collect();
        if bad.len() == CONTROL_PIECES.len() {
            return Ok(None);
        }
        if !bad.is_empty() {
            return Err(format!(
                "Ergo tokenizer CONTROL pieces missing: {}",
                bad.join(", ")
            ));
        }
        let [open_id, close_id, reasoning_open_id, reasoning_close_id, function_open_id, function_close_id] =
            ids;
        Ok(Some(ErgoControlProtocol {
            open_id,
            close_id,
            reasoning_open_id,
            reasoning_close_id,
            function_open_id,
            function_close_id,
        }))
    }
}

/// SGLang's `ErgoTokenizer`: encodes without a BOS unless asked, decodes
/// ids in range (dropping the special ones on request), and treats every
/// CONTROL piece and the unknown piece as special.
#[derive(Debug, Clone)]
pub struct ErgoTokenizer {
    sp: SentencePiece,
    control_protocol: Option<ErgoControlProtocol>,
    bos: u32,
    eos: u32,
    pad: u32,
    unk: u32,
    /// Every CONTROL piece, sorted.
    control_ids: Vec<u32>,
    /// The CONTROL pieces and the unknown piece, sorted.
    all_special_ids: Vec<u32>,
    special: HashSet<u32>,
    /// `vocab_size` of the model's `config.json`, if given.
    model_vocab_size: Option<usize>,
}

impl ErgoTokenizer {
    /// Wraps a model, with `ErgoTokenizer.__init__`'s errors: a partial
    /// CONTROL protocol, and a model without a BOS, EOS, pad or unknown
    /// piece (SentencePiece reports those as -1, which
    /// `id_to_piece` refuses).
    pub fn new(sp: SentencePiece, model_vocab_size: Option<usize>) -> Result<Self, String> {
        let control_protocol = ErgoControlProtocol::from_sentencepiece(&sp)?;
        let need = |id: Option<u32>, name: &str| {
            id.ok_or_else(|| format!("piece id is out of range. (the model has no {name} piece)"))
        };
        let bos = need(sp.bos_id(), "BOS")?;
        let eos = need(sp.eos_id(), "EOS")?;
        let pad = need(sp.pad_id(), "pad")?;
        let unk = need(sp.unk_id(), "unknown")?;
        let v = sp.vocab_size() as u32;
        let control_ids: Vec<u32> = (0..v).filter(|&i| sp.is_control(i)).collect();
        let mut all_special_ids = control_ids.clone();
        if unk < v {
            all_special_ids.push(unk);
        }
        all_special_ids.sort_unstable();
        all_special_ids.dedup();
        let special = all_special_ids.iter().copied().collect();
        Ok(ErgoTokenizer {
            sp,
            control_protocol,
            bos,
            eos,
            pad,
            unk,
            control_ids,
            all_special_ids,
            special,
            model_vocab_size,
        })
    }

    /// Loads a `tokenizer.model`.
    pub fn from_file(
        path: impl AsRef<Path>,
        model_vocab_size: Option<usize>,
    ) -> Result<Self, String> {
        Self::new(SentencePiece::from_file(path)?, model_vocab_size)
    }

    /// `ErgoTokenizer.from_pretrained` for a model directory:
    /// `tokenizer.model`, with `config.json`'s `vocab_size` when present.
    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let vocab = std::fs::read_to_string(dir.join("config.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            .and_then(|v| v.get("vocab_size").and_then(|n| n.as_u64()))
            .map(|n| n as usize);
        Self::from_file(dir.join("tokenizer.model"), vocab)
    }

    /// Whether a model directory's tokenizer is Ergo's
    /// (`tokenizer_config.json` names `ErgoTokenizer`, as SGLang's
    /// `_is_ergo_tokenizer` checks).
    pub fn is_ergo_dir(dir: &Path) -> bool {
        std::fs::read_to_string(dir.join("tokenizer_config.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            .is_some_and(|v| {
                v.get("tokenizer_class").and_then(|c| c.as_str()) == Some("ErgoTokenizer")
            })
    }

    pub fn sentencepiece(&self) -> &SentencePiece {
        &self.sp
    }

    pub fn control_protocol(&self) -> Option<&ErgoControlProtocol> {
        self.control_protocol.as_ref()
    }

    pub fn vocab_size(&self) -> usize {
        self.sp.vocab_size()
    }

    pub fn model_vocab_size(&self) -> Option<usize> {
        self.model_vocab_size
    }

    pub fn bos_token_id(&self) -> u32 {
        self.bos
    }

    pub fn eos_token_id(&self) -> u32 {
        self.eos
    }

    pub fn pad_token_id(&self) -> u32 {
        self.pad
    }

    pub fn unk_token_id(&self) -> u32 {
        self.unk
    }

    pub fn control_token_ids(&self) -> &[u32] {
        &self.control_ids
    }

    pub fn all_special_ids(&self) -> &[u32] {
        &self.all_special_ids
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.special.contains(&id)
    }

    /// The message-closing id, which ends generation like EOS
    /// (`additional_stop_token_ids`).
    pub fn additional_stop_token_ids(&self) -> Vec<u32> {
        self.control_protocol.iter().map(|p| p.close_id).collect()
    }

    /// `encode`: no BOS unless `add_special_tokens`.
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Vec<u32> {
        let ids = self.sp.encode(text);
        if add_special_tokens {
            std::iter::once(self.bos).chain(ids).collect()
        } else {
            ids
        }
    }

    /// `decode`: ids outside the vocabulary are dropped, and with
    /// `skip_special_tokens` so are the special ones.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> String {
        let v = self.sp.vocab_size() as u32;
        let kept: Vec<u32> = ids
            .iter()
            .copied()
            .filter(|&t| t < v && !(skip_special_tokens && self.special.contains(&t)))
            .collect();
        self.sp.decode(&kept).unwrap_or_default()
    }
}
