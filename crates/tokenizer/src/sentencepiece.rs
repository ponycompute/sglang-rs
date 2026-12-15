//! SentencePiece models (`tokenizer.model`) in Rust, encoding and decoding
//! as the C++ library does (version 0.2.1, the one SGLang pins), for
//! Ergo's tokenizer (SGLang's `tokenizer/ergo_tokenizer.py` wraps
//! `sentencepiece.SentencePieceProcessor`).
//!
//! The file is a `ModelProto` protobuf; only the fields encoding and
//! decoding read are parsed. Unigram (the optimized Viterbi encoder) and
//! BPE models are supported, with the normalizer's precompiled character
//! map (a Darts double-array trie), user-defined symbols, byte fallback,
//! merged unknown runs and BPE's re-segmentation of unused pieces. Checked
//! against Python's `sentencepiece` by `parity/ergo_tokenizer.py`.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

/// U+2581, SentencePiece's visible space.
const SPACE: &str = "\u{2581}";
/// U+FFFD in UTF-8.
const REPLACEMENT: &[u8] = b"\xEF\xBF\xBD";
/// `kUnkPenalty` of the unigram model.
const UNK_PENALTY: f32 = 10.0;

/// A piece's `ModelProto.SentencePiece.Type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PieceKind {
    Normal,
    Unknown,
    Control,
    UserDefined,
    Unused,
    Byte,
}

impl PieceKind {
    fn from_proto(v: u64) -> Result<Self, String> {
        Ok(match v {
            1 => PieceKind::Normal,
            2 => PieceKind::Unknown,
            3 => PieceKind::Control,
            4 => PieceKind::UserDefined,
            5 => PieceKind::Unused,
            6 => PieceKind::Byte,
            _ => return Err(format!("unknown piece type {v}")),
        })
    }

    /// Pieces SentencePiece keeps in `pieces_` (the others are reserved).
    fn is_vocab(self) -> bool {
        matches!(
            self,
            PieceKind::Normal | PieceKind::UserDefined | PieceKind::Unused
        )
    }
}

#[derive(Debug, Clone)]
struct Piece {
    text: String,
    score: f32,
    kind: PieceKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelType {
    Unigram,
    Bpe,
}

/// A byte trie (SentencePiece uses Darts double arrays; any trie finds the
/// same prefixes), stored as sorted edge lists.
#[derive(Debug, Clone, Default)]
struct Trie {
    /// Per node: the first edge in `edges` and the value, if a key ends here.
    nodes: Vec<(u32, Option<u32>)>,
    edges: Vec<(u8, u32)>,
}

impl Trie {
    fn build<'a>(keys: impl IntoIterator<Item = (&'a [u8], u32)>) -> Trie {
        #[derive(Default)]
        struct N {
            next: Vec<(u8, usize)>,
            value: Option<u32>,
        }
        let mut tmp = vec![N::default()];
        for (key, value) in keys {
            let mut n = 0;
            for &b in key {
                n = match tmp[n].next.binary_search_by_key(&b, |e| e.0) {
                    Ok(i) => tmp[n].next[i].1,
                    Err(i) => {
                        tmp.push(N::default());
                        let c = tmp.len() - 1;
                        tmp[n].next.insert(i, (b, c));
                        c
                    }
                };
            }
            tmp[n].value = Some(value);
        }
        let mut t = Trie::default();
        for n in &tmp {
            t.nodes.push((t.edges.len() as u32, n.value));
            t.edges.extend(n.next.iter().map(|&(b, c)| (b, c as u32)));
        }
        t.nodes.push((t.edges.len() as u32, None));
        t
    }

    fn is_empty(&self) -> bool {
        self.edges.is_empty()
    }

    fn child(&self, node: u32, b: u8) -> Option<u32> {
        let lo = self.nodes[node as usize].0 as usize;
        let hi = self.nodes[node as usize + 1].0 as usize;
        let e = &self.edges[lo..hi];
        e.binary_search_by_key(&b, |x| x.0).ok().map(|i| e[i].1)
    }

    /// Every key that is a prefix of `s`, shortest first: `(length, value)`.
    fn prefixes<'a>(&'a self, s: &'a [u8]) -> impl Iterator<Item = (usize, u32)> + 'a {
        let mut node = Some(0u32);
        s.iter().enumerate().filter_map(move |(i, &b)| {
            node = node.and_then(|n| self.child(n, b));
            node.and_then(|n| self.nodes[n as usize].1.map(|v| (i + 1, v)))
        })
    }

    fn longest(&self, s: &[u8]) -> Option<usize> {
        self.prefixes(s).last().map(|(n, _)| n)
    }
}

/// The normalizer's precompiled character map: a Darts double-array trie
/// whose values index NUL-terminated replacement strings.
#[derive(Debug, Clone)]
struct CharsMap {
    units: Vec<u32>,
    normalized: Vec<u8>,
}

impl CharsMap {
    /// `<trie size (u32 LE)><double array><replacement strings>`, with
    /// `DecodePrecompiledCharsMap`'s checks.
    fn parse(blob: &[u8]) -> Result<Self, String> {
        if blob.len() <= 4 {
            return Err("Blob for normalization rule is broken.".into());
        }
        let size = u32::from_le_bytes(blob[..4].try_into().unwrap()) as usize;
        if size >= blob.len() {
            return Err("Trie data size exceeds the input blob size.".into());
        }
        if size < 1024 || size & 0x3FF != 0 {
            return Err("Trie data size is not divisible by 1024.".into());
        }
        let units = blob[4..4 + size]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let normalized = blob[4 + size..].to_vec();
        if normalized.last() != Some(&0) {
            return Err("normalized block must be null terminated.".into());
        }
        Ok(CharsMap { units, normalized })
    }

    /// The longest rule matching a prefix of `key`: `(length, value)`
    /// (Darts' `commonPrefixSearch`).
    fn longest(&self, key: &[u8]) -> Option<(usize, usize)> {
        let offset = |u: u32| ((u >> 10) << ((u & (1 << 9)) >> 6)) as usize;
        let label = |u: u32| u & ((1 << 31) | 0xFF);
        let has_leaf = |u: u32| (u >> 8) & 1 == 1;
        let mut id = offset(*self.units.first()?);
        let mut best = None;
        for (i, &b) in key.iter().enumerate() {
            id ^= b as usize;
            let unit = *self.units.get(id)?;
            if label(unit) != b as u32 {
                break;
            }
            id ^= offset(unit);
            if has_leaf(unit) {
                let value = self.units.get(id)? & ((1 << 31) - 1);
                best = Some((i + 1, value as usize));
            }
        }
        best
    }

    fn replacement(&self, value: usize) -> &[u8] {
        let s = &self.normalized[value..];
        &s[..s.iter().position(|&b| b == 0).unwrap_or(s.len())]
    }
}

/// `NormalizerSpec` and the normalizer that applies it.
#[derive(Debug, Clone)]
struct Normalizer {
    chars_map: Option<CharsMap>,
    add_dummy_prefix: bool,
    remove_extra_whitespaces: bool,
    escape_whitespaces: bool,
    treat_whitespace_as_suffix: bool,
}

impl Default for Normalizer {
    fn default() -> Self {
        Normalizer {
            chars_map: None,
            add_dummy_prefix: true,
            remove_extra_whitespaces: true,
            escape_whitespaces: true,
            treat_whitespace_as_suffix: false,
        }
    }
}

/// The length of the UTF-8 sequence `b` starts, from its first byte only
/// (`string_util::OneCharLen`).
fn one_char_len(b: u8) -> usize {
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4][(b >> 4) as usize]
}

/// `string_util::IsValidDecodeUTF8`: whether `s` starts with a valid
/// character, and its length (1 for an invalid byte).
fn valid_utf8_prefix(s: &[u8]) -> (bool, usize) {
    let trail = |b: u8| (b & 0xC0) == 0x80;
    let ok = |c: u32| c < 0xD800 || (0xE000..=0x10FFFF).contains(&c);
    let (cp, n) = match s {
        [] => return (false, 1),
        [a, ..] if *a < 0x80 => (*a as u32, 1),
        [a, b, ..] if a & 0xE0 == 0xC0 => {
            let c = ((*a as u32 & 0x1F) << 6) | (*b as u32 & 0x3F);
            if trail(*b) && c >= 0x80 && ok(c) {
                (c, 2)
            } else {
                (0xFFFD, 1)
            }
        }
        [a, b, c, ..] if a & 0xF0 == 0xE0 => {
            let cp = ((*a as u32 & 0x0F) << 12) | ((*b as u32 & 0x3F) << 6) | (*c as u32 & 0x3F);
            if trail(*b) && trail(*c) && cp >= 0x800 && ok(cp) {
                (cp, 3)
            } else {
                (0xFFFD, 1)
            }
        }
        [a, b, c, d, ..] if a & 0xF8 == 0xF0 => {
            let cp = ((*a as u32 & 0x07) << 18)
                | ((*b as u32 & 0x3F) << 12)
                | ((*c as u32 & 0x3F) << 6)
                | (*d as u32 & 0x3F);
            if trail(*b) && trail(*c) && trail(*d) && cp >= 0x10000 && ok(cp) {
                (cp, 4)
            } else {
                (0xFFFD, 1)
            }
        }
        _ => (0xFFFD, 1),
    };
    (cp != 0xFFFD || n == 3, n)
}

impl Normalizer {
    /// The normalized form of the longest rule (or user-defined symbol, or
    /// else the first character) at the start of `input`, and the bytes it
    /// covers (`Normalizer::NormalizePrefix`).
    fn normalize_prefix<'a>(
        &'a self,
        input: &'a [u8],
        matcher: Option<&Trie>,
    ) -> (&'a [u8], usize) {
        if let Some(n) = matcher.and_then(|m| m.longest(input)) {
            return (&input[..n], n);
        }
        if let Some(cm) = &self.chars_map {
            if let Some((n, v)) = cm.longest(input) {
                if n <= input.len() && v < cm.normalized.len() {
                    return (cm.replacement(v), n);
                }
            }
        }
        match valid_utf8_prefix(input) {
            (true, n) => (&input[..n], n),
            (false, _) => (REPLACEMENT, 1),
        }
    }

    /// `Normalizer::Normalize` (`dummy_prefix: false` leaves out the dummy
    /// prefix even when the spec adds one).
    fn normalize(&self, input: &str, matcher: Option<&Trie>, dummy_prefix: bool) -> Vec<u8> {
        let mut rest = input.as_bytes();
        if self.remove_extra_whitespaces {
            while !rest.is_empty() {
                let (p, n) = self.normalize_prefix(rest, matcher);
                if p != b" " {
                    break;
                }
                rest = &rest[n..];
            }
        }
        let mut out = Vec::with_capacity(rest.len() * 3);
        if rest.is_empty() {
            return out;
        }
        let space: &[u8] = if self.escape_whitespaces {
            SPACE.as_bytes()
        } else {
            b" "
        };
        let add_dummy = self.add_dummy_prefix && dummy_prefix;
        if !self.treat_whitespace_as_suffix && add_dummy {
            out.extend_from_slice(space);
        }
        let mut is_prev_space = self.remove_extra_whitespaces;
        while !rest.is_empty() {
            let (p, n) = self.normalize_prefix(rest, matcher);
            let mut sp = p;
            while is_prev_space && sp.first() == Some(&b' ') {
                sp = &sp[1..];
            }
            if !sp.is_empty() {
                for &c in sp {
                    if self.escape_whitespaces && c == b' ' {
                        out.extend_from_slice(SPACE.as_bytes());
                    } else {
                        out.push(c);
                    }
                }
                is_prev_space = sp.last() == Some(&b' ');
            }
            rest = &rest[n..];
            if !self.remove_extra_whitespaces {
                is_prev_space = false;
            }
        }
        if self.remove_extra_whitespaces {
            while out.ends_with(space) {
                out.truncate(out.len() - space.len());
            }
        }
        if self.treat_whitespace_as_suffix && add_dummy {
            out.extend_from_slice(space);
        }
        out
    }
}

/// A minimal protobuf reader for `ModelProto`.
struct Proto<'a> {
    buf: &'a [u8],
}

enum Field<'a> {
    Varint(u64),
    Fixed32(u32),
    Bytes(&'a [u8]),
    Other,
}

impl<'a> Proto<'a> {
    fn varint(&mut self) -> Result<u64, String> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let (&b, rest) = self.buf.split_first().ok_or("truncated varint")?;
            self.buf = rest;
            v |= ((b & 0x7F) as u64) << shift;
            if b & 0x80 == 0 {
                return Ok(v);
            }
        }
        Err("varint too long".into())
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if n > self.buf.len() {
            return Err("truncated field".into());
        }
        let (a, b) = self.buf.split_at(n);
        self.buf = b;
        Ok(a)
    }

    fn next(&mut self) -> Result<Option<(u64, Field<'a>)>, String> {
        if self.buf.is_empty() {
            return Ok(None);
        }
        let key = self.varint()?;
        let field = match key & 7 {
            0 => Field::Varint(self.varint()?),
            1 => {
                self.take(8)?;
                Field::Other
            }
            2 => {
                let n = self.varint()? as usize;
                Field::Bytes(self.take(n)?)
            }
            5 => Field::Fixed32(u32::from_le_bytes(self.take(4)?.try_into().unwrap())),
            w => return Err(format!("unsupported protobuf wire type {w}")),
        };
        Ok(Some((key >> 3, field)))
    }
}

fn utf8(b: &[u8]) -> Result<String, String> {
    String::from_utf8(b.to_vec()).map_err(|_| "a string field is not UTF-8".to_string())
}

/// `TrainerSpec` fields encoding and decoding read.
#[derive(Debug, Clone)]
struct TrainerSpec {
    model_type: u64,
    byte_fallback: bool,
    treat_whitespace_as_suffix: bool,
    unk_surface: Option<String>,
    unk_piece: String,
    bos_piece: String,
    eos_piece: String,
    pad_piece: String,
}

impl Default for TrainerSpec {
    fn default() -> Self {
        TrainerSpec {
            model_type: 1,
            byte_fallback: false,
            treat_whitespace_as_suffix: false,
            unk_surface: None,
            unk_piece: String::new(),
            bos_piece: String::new(),
            eos_piece: String::new(),
            pad_piece: String::new(),
        }
    }
}

fn parse_trainer(buf: &[u8], t: &mut TrainerSpec) -> Result<(), String> {
    let mut p = Proto { buf };
    while let Some((num, f)) = p.next()? {
        match (num, f) {
            (3, Field::Varint(v)) => t.model_type = v,
            (35, Field::Varint(v)) => t.byte_fallback = v != 0,
            (24, Field::Varint(v)) => t.treat_whitespace_as_suffix = v != 0,
            (44, Field::Bytes(b)) => t.unk_surface = Some(utf8(b)?),
            (45, Field::Bytes(b)) => t.unk_piece = utf8(b)?,
            (46, Field::Bytes(b)) => t.bos_piece = utf8(b)?,
            (47, Field::Bytes(b)) => t.eos_piece = utf8(b)?,
            (48, Field::Bytes(b)) => t.pad_piece = utf8(b)?,
            _ => {}
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Default)]
struct NormalizerSpec {
    chars_map: Vec<u8>,
    add_dummy_prefix: Option<bool>,
    remove_extra_whitespaces: Option<bool>,
    escape_whitespaces: Option<bool>,
}

fn parse_normalizer(buf: &[u8], n: &mut NormalizerSpec) -> Result<(), String> {
    let mut p = Proto { buf };
    while let Some((num, f)) = p.next()? {
        match (num, f) {
            (2, Field::Bytes(b)) => n.chars_map = b.to_vec(),
            (3, Field::Varint(v)) => n.add_dummy_prefix = Some(v != 0),
            (4, Field::Varint(v)) => n.remove_extra_whitespaces = Some(v != 0),
            (5, Field::Varint(v)) => n.escape_whitespaces = Some(v != 0),
            _ => {}
        }
    }
    Ok(())
}

impl NormalizerSpec {
    fn build(&self, treat_whitespace_as_suffix: bool) -> Result<Normalizer, String> {
        Ok(Normalizer {
            chars_map: if self.chars_map.is_empty() {
                None
            } else {
                Some(CharsMap::parse(&self.chars_map)?)
            },
            add_dummy_prefix: self.add_dummy_prefix.unwrap_or(true),
            remove_extra_whitespaces: self.remove_extra_whitespaces.unwrap_or(true),
            escape_whitespaces: self.escape_whitespaces.unwrap_or(true),
            treat_whitespace_as_suffix,
        })
    }
}

fn parse_piece(buf: &[u8]) -> Result<Piece, String> {
    let mut piece = Piece {
        text: String::new(),
        score: 0.0,
        kind: PieceKind::Normal,
    };
    let mut p = Proto { buf };
    while let Some((num, f)) = p.next()? {
        match (num, f) {
            (1, Field::Bytes(b)) => piece.text = utf8(b)?,
            (2, Field::Fixed32(v)) => piece.score = f32::from_bits(v),
            (3, Field::Varint(v)) => piece.kind = PieceKind::from_proto(v)?,
            _ => {}
        }
    }
    Ok(piece)
}

/// `<0xNN>` for a byte.
fn byte_piece(b: u8) -> String {
    format!("<0x{b:02X}>")
}

/// The byte a `<0xNN>` piece stands for.
fn piece_byte(piece: &str) -> Option<u8> {
    let hex = piece.strip_prefix("<0x")?.strip_suffix('>')?;
    (hex.len() == 2
        && hex
            .bytes()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_lowercase()))
    .then(|| u8::from_str_radix(hex, 16).ok())
    .flatten()
}

/// A loaded SentencePiece model (`SentencePieceProcessor`).
#[derive(Debug, Clone)]
pub struct SentencePiece {
    pieces: Vec<Piece>,
    model_type: ModelType,
    /// NORMAL, USER_DEFINED and UNUSED pieces (`pieces_`).
    vocab: HashMap<String, u32>,
    /// CONTROL, UNKNOWN and BYTE pieces (`reserved_id_map_`).
    reserved: HashMap<String, u32>,
    unk_id: u32,
    byte_fallback: bool,
    /// The user-defined symbols (`PrefixMatcher`).
    user_defined: Trie,
    /// Unigram: every piece of `vocab`.
    trie: Trie,
    min_score: f32,
    max_score: f32,
    normalizer: Normalizer,
    denormalizer: Option<Normalizer>,
    unk_surface: String,
    trainer: TrainerSpec,
}

impl SentencePiece {
    pub fn from_file(path: impl AsRef<std::path::Path>) -> Result<Self, String> {
        let bytes = std::fs::read(path.as_ref())
            .map_err(|e| format!("{}: {e}", path.as_ref().display()))?;
        Self::from_bytes(&bytes)
    }

    /// Parses a serialized `ModelProto`, with the checks of
    /// `ModelInterface::InitializePieces`.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut pieces = Vec::new();
        let mut trainer = TrainerSpec::default();
        let mut norm = NormalizerSpec::default();
        let mut denorm: Option<NormalizerSpec> = None;
        let mut p = Proto { buf: bytes };
        while let Some((num, f)) = p.next()? {
            match (num, f) {
                (1, Field::Bytes(b)) => pieces.push(parse_piece(b)?),
                (2, Field::Bytes(b)) => parse_trainer(b, &mut trainer)?,
                (3, Field::Bytes(b)) => parse_normalizer(b, &mut norm)?,
                (5, Field::Bytes(b)) => {
                    parse_normalizer(b, denorm.get_or_insert_with(Default::default))?
                }
                _ => {}
            }
        }
        let model_type = match trainer.model_type {
            1 => ModelType::Unigram,
            2 => ModelType::Bpe,
            3 => return Err("SentencePiece WORD models are not supported".into()),
            4 => return Err("SentencePiece CHAR models are not supported".into()),
            t => return Err(format!("unknown SentencePiece model type {t}")),
        };
        let mut vocab = HashMap::new();
        let mut reserved = HashMap::new();
        let mut unk_id = None;
        let mut bytes_found = [false; 256];
        let mut user_defined = Vec::new();
        for (i, piece) in pieces.iter().enumerate() {
            if piece.text.is_empty() {
                return Err("piece must not be empty.".into());
            }
            let map = if piece.kind.is_vocab() {
                &mut vocab
            } else {
                &mut reserved
            };
            if map.insert(piece.text.clone(), i as u32).is_some() {
                return Err(format!("{} is already defined.", piece.text));
            }
            match piece.kind {
                PieceKind::UserDefined => user_defined.push(piece.text.as_bytes()),
                PieceKind::Unknown => {
                    if unk_id.replace(i as u32).is_some() {
                        return Err("unk is already defined.".into());
                    }
                }
                PieceKind::Byte => {
                    if !trainer.byte_fallback {
                        return Err(format!(
                            "byte piece {} is found although `byte_fallback` is false.",
                            piece.text
                        ));
                    }
                    let b = piece_byte(&piece.text)
                        .ok_or_else(|| format!("byte piece {} is invalid.", piece.text))?;
                    bytes_found[b as usize] = true;
                }
                _ => {}
            }
        }
        let unk_id = unk_id.ok_or("unk is not defined.")?;
        if trainer.byte_fallback && bytes_found.contains(&false) {
            return Err("there are not 256 byte pieces although `byte_fallback` is true.".into());
        }
        let user_defined = Trie::build(user_defined.into_iter().map(|k| (k, 0)));
        let (mut min_score, mut max_score) = (f32::MAX, f32::MIN_POSITIVE);
        for p in pieces.iter().filter(|p| p.kind == PieceKind::Normal) {
            min_score = min_score.min(p.score);
            max_score = max_score.max(p.score);
        }
        let trie = if model_type == ModelType::Unigram {
            if vocab.is_empty() {
                return Err("no pieces are loaded.".into());
            }
            Trie::build(vocab.iter().map(|(k, &v)| (k.as_bytes(), v)))
        } else {
            Trie::default()
        };
        let normalizer = norm.build(trainer.treat_whitespace_as_suffix)?;
        let denormalizer = match denorm {
            Some(d) if !d.chars_map.is_empty() => Some(d.build(false)?),
            _ => None,
        };
        Ok(SentencePiece {
            unk_surface: trainer
                .unk_surface
                .clone()
                .unwrap_or_else(|| " \u{2047} ".into()),
            byte_fallback: trainer.byte_fallback,
            pieces,
            model_type,
            vocab,
            reserved,
            unk_id,
            user_defined,
            trie,
            min_score,
            max_score,
            normalizer,
            denormalizer,
            trainer,
        })
    }

    pub fn model_type(&self) -> ModelType {
        self.model_type
    }

    /// `vocab_size()`: the number of pieces.
    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    /// `id_to_piece`; `None` out of range.
    pub fn id_to_piece(&self, id: u32) -> Option<&str> {
        self.pieces.get(id as usize).map(|p| p.text.as_str())
    }

    pub fn kind(&self, id: u32) -> Option<PieceKind> {
        self.pieces.get(id as usize).map(|p| p.kind)
    }

    pub fn is_control(&self, id: u32) -> bool {
        self.kind(id) == Some(PieceKind::Control)
    }

    pub fn is_byte(&self, id: u32) -> bool {
        self.kind(id) == Some(PieceKind::Byte)
    }

    pub fn is_unknown(&self, id: u32) -> bool {
        self.kind(id) == Some(PieceKind::Unknown)
    }

    /// `piece_to_id`: reserved pieces first, then the vocabulary; the
    /// unknown id for anything else.
    pub fn piece_to_id(&self, piece: &str) -> u32 {
        self.reserved
            .get(piece)
            .or_else(|| self.vocab.get(piece))
            .copied()
            .unwrap_or(self.unk_id)
    }

    /// Whether `piece` is a piece of the model.
    pub fn contains(&self, piece: &str) -> bool {
        self.reserved.contains_key(piece) || self.vocab.contains_key(piece)
    }

    fn special_id(&self, piece: &str, default: &str, kind: PieceKind) -> Option<u32> {
        let piece = if piece.is_empty() { default } else { piece };
        let id = self.piece_to_id(piece);
        (self.kind(id) == Some(kind)).then_some(id)
    }

    /// `unk_id()` (`None` for SentencePiece's -1).
    pub fn unk_id(&self) -> Option<u32> {
        self.special_id(&self.trainer.unk_piece, "<unk>", PieceKind::Unknown)
    }

    pub fn bos_id(&self) -> Option<u32> {
        self.special_id(&self.trainer.bos_piece, "<s>", PieceKind::Control)
    }

    pub fn eos_id(&self) -> Option<u32> {
        self.special_id(&self.trainer.eos_piece, "</s>", PieceKind::Control)
    }

    pub fn pad_id(&self) -> Option<u32> {
        self.special_id(&self.trainer.pad_piece, "<pad>", PieceKind::Control)
    }

    /// Encodes text into ids (`encode(text, out_type=int)`).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.encode_with(text, true)
    }

    /// [`encode`](Self::encode), optionally without the dummy prefix (for
    /// grammar engines, which tokenize fragments of a text).
    pub fn encode_with(&self, text: &str, dummy_prefix: bool) -> Vec<u32> {
        let matcher = (!self.user_defined.is_empty()).then_some(&self.user_defined);
        let normalized = self.normalizer.normalize(text, matcher, dummy_prefix);
        let result = match self.model_type {
            ModelType::Unigram => self.encode_unigram(&normalized),
            ModelType::Bpe => self.encode_bpe(&normalized),
        };
        // `PopulateSentencePieceText`: unknown pieces become their bytes
        // with byte fallback; otherwise a run of them is one unknown.
        let mut ids = Vec::with_capacity(result.len());
        let mut prev_unk = false;
        for (piece, id) in result {
            let unk = self.is_unknown(id);
            if unk && self.byte_fallback {
                ids.extend(piece.iter().map(|&b| self.piece_to_id(&byte_piece(b))));
            } else if !(unk && prev_unk) {
                ids.push(id);
            }
            prev_unk = unk;
        }
        ids
    }

    /// The user-defined symbol, or else the character, at the start of `s`
    /// (`PrefixMatcher::PrefixMatch`).
    fn prefix_match(&self, s: &[u8]) -> (usize, bool) {
        match self.user_defined.longest(s) {
            Some(n) => (n, true),
            None => (one_char_len(s[0]).min(s.len()), false),
        }
    }

    /// `unigram::Model::EncodeOptimized`, with its mix of float and double
    /// arithmetic.
    fn encode_unigram<'a>(&self, s: &'a [u8]) -> Vec<(&'a [u8], u32)> {
        #[derive(Clone, Copy)]
        struct Best {
            id: u32,
            score: f32,
            starts_at: Option<usize>,
        }
        let size = s.len();
        if size == 0 {
            return Vec::new();
        }
        let unk_score = self.min_score - UNK_PENALTY;
        let mut best = vec![
            Best {
                id: self.unk_id,
                score: 0.0,
                starts_at: None,
            };
            size + 1
        ];
        let mut starts_at = 0;
        while starts_at < size {
            let till_here = best[starts_at].score;
            let mblen = one_char_len(s[starts_at]).min(size - starts_at);
            let mut has_single_node = false;
            for (len, id) in self.trie.prefixes(&s[starts_at..]) {
                let kind = self.pieces[id as usize].kind;
                if kind == PieceKind::Unused {
                    continue;
                }
                let score: f64 = if kind == PieceKind::UserDefined {
                    (len as f32 * self.max_score) as f64 - 0.1
                } else {
                    self.pieces[id as usize].score as f64
                };
                let candidate = score + till_here as f64;
                let t = &mut best[starts_at + len];
                if t.starts_at.is_none() || candidate > t.score as f64 {
                    *t = Best {
                        id,
                        score: candidate as f32,
                        starts_at: Some(starts_at),
                    };
                }
                if len == mblen {
                    has_single_node = true;
                }
            }
            if !has_single_node {
                let candidate = unk_score + till_here;
                let t = &mut best[starts_at + mblen];
                if t.starts_at.is_none() || candidate > t.score {
                    *t = Best {
                        id: self.unk_id,
                        score: candidate,
                        starts_at: Some(starts_at),
                    };
                }
            }
            starts_at += mblen;
        }
        let mut out = Vec::new();
        let mut end = size;
        while end > 0 {
            let b = best[end];
            let start = b.starts_at.unwrap_or(0);
            out.push((&s[start..end], b.id));
            end = start;
        }
        out.reverse();
        out
    }

    /// The id of a vocabulary piece that BPE may merge into; `None` for a
    /// string that is not one (`PieceToIdNoReserved` plus its checks).
    fn mergeable(&self, piece: &[u8]) -> Option<u32> {
        let piece = std::str::from_utf8(piece).ok()?;
        self.vocab.get(piece).copied()
    }

    /// `bpe::Model::Encode`: repeatedly merges the adjacent pair whose
    /// merged piece scores highest (leftmost first), user-defined symbols
    /// never merging, then re-segments unused pieces.
    fn encode_bpe<'a>(&self, s: &'a [u8]) -> Vec<(&'a [u8], u32)> {
        #[derive(Clone, Copy)]
        struct Sym {
            prev: isize,
            next: isize,
            freeze: bool,
            start: usize,
            len: usize,
        }
        struct Pair {
            score: f32,
            left: usize,
            right: usize,
            size: usize,
        }
        impl PartialEq for Pair {
            fn eq(&self, o: &Self) -> bool {
                self.cmp(o) == Ordering::Equal
            }
        }
        impl Eq for Pair {}
        impl PartialOrd for Pair {
            fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
                Some(self.cmp(o))
            }
        }
        impl Ord for Pair {
            // Higher score first, then the leftmost pair.
            fn cmp(&self, o: &Self) -> Ordering {
                self.score
                    .partial_cmp(&o.score)
                    .unwrap_or(Ordering::Equal)
                    .then(o.left.cmp(&self.left))
            }
        }
        if s.is_empty() {
            return Vec::new();
        }
        let mut syms: Vec<Sym> = Vec::new();
        let mut pos = 0;
        while pos < s.len() {
            let (n, freeze) = self.prefix_match(&s[pos..]);
            let i = syms.len() as isize;
            syms.push(Sym {
                prev: i - 1,
                next: if pos + n < s.len() { i + 1 } else { -1 },
                freeze,
                start: pos,
                len: n,
            });
            pos += n;
        }
        let mut agenda = BinaryHeap::new();
        let mut rev_merge: HashMap<&[u8], (&[u8], &[u8])> = HashMap::new();
        let add = |syms: &[Sym],
                   agenda: &mut BinaryHeap<Pair>,
                   rev: &mut HashMap<&'a [u8], (&'a [u8], &'a [u8])>,
                   left: isize,
                   right: isize| {
            if left < 0 || right < 0 {
                return;
            }
            let (l, r) = (syms[left as usize], syms[right as usize]);
            if l.freeze || r.freeze {
                return;
            }
            let piece = &s[l.start..l.start + l.len + r.len];
            let Some(id) = self.mergeable(piece) else {
                return;
            };
            agenda.push(Pair {
                score: self.pieces[id as usize].score,
                left: left as usize,
                right: right as usize,
                size: piece.len(),
            });
            if self.pieces[id as usize].kind == PieceKind::Unused {
                rev.insert(
                    piece,
                    (&s[l.start..l.start + l.len], &s[r.start..r.start + r.len]),
                );
            }
        };
        for i in 1..syms.len() {
            add(
                &syms,
                &mut agenda,
                &mut rev_merge,
                i as isize - 1,
                i as isize,
            );
        }
        while let Some(top) = agenda.pop() {
            let (l, r) = (syms[top.left], syms[top.right]);
            if l.len == 0 || r.len == 0 || l.len + r.len != top.size {
                continue;
            }
            syms[top.left].len += r.len;
            syms[top.left].next = r.next;
            if r.next >= 0 {
                syms[r.next as usize].prev = top.left as isize;
            }
            syms[top.right].len = 0;
            let prev = syms[top.left].prev;
            let next = syms[top.left].next;
            add(&syms, &mut agenda, &mut rev_merge, prev, top.left as isize);
            add(&syms, &mut agenda, &mut rev_merge, top.left as isize, next);
        }
        let mut out = Vec::new();
        fn reseg<'a>(
            sp: &SentencePiece,
            rev: &HashMap<&'a [u8], (&'a [u8], &'a [u8])>,
            w: &'a [u8],
            depth: usize,
            out: &mut Vec<(&'a [u8], u32)>,
        ) {
            let id = sp.mergeable(w);
            match id {
                None => out.push((w, sp.unk_id)),
                Some(id) if depth > 100 || sp.pieces[id as usize].kind != PieceKind::Unused => {
                    out.push((w, id))
                }
                Some(_) => match rev.get(w) {
                    Some(&(a, b)) => {
                        reseg(sp, rev, a, depth + 1, out);
                        reseg(sp, rev, b, depth + 1, out);
                    }
                    None => out.push((w, sp.unk_id)),
                },
            }
        }
        let mut i: isize = 0;
        while i >= 0 && (i as usize) < syms.len() {
            let sym = syms[i as usize];
            reseg(
                self,
                &rev_merge,
                &s[sym.start..sym.start + sym.len],
                0,
                &mut out,
            );
            i = sym.next;
        }
        out
    }

    /// Decodes ids into text (`SentencePieceProcessor::Decode`): control
    /// pieces are invisible, unknown ones show the unknown surface, runs of
    /// byte pieces are read as UTF-8 (each invalid byte one U+FFFD), the
    /// leading `▁` of the first piece is dropped when the normalizer adds a
    /// dummy prefix or removes extra whitespace, and `▁` reads as a space.
    /// Ids out of range are an error, as SentencePiece's.
    pub fn decode(&self, ids: &[u32]) -> Result<String, String> {
        let mut pieces = Vec::with_capacity(ids.len());
        for &id in ids {
            let p = self
                .id_to_piece(id)
                .ok_or_else(|| format!("Out of range: piece id is out of range. ({id})"))?;
            pieces.push((p, self.piece_to_id(p)));
        }
        let norm = &self.normalizer;
        let strip_bos_ws = norm.add_dummy_prefix || norm.remove_extra_whitespaces;
        let mut text: Vec<u8> = Vec::new();
        let flush_bytes = |text: &mut Vec<u8>, run: &[(&str, u32)]| {
            let bytes: Vec<u8> = run.iter().filter_map(|(p, _)| piece_byte(p)).collect();
            let mut off = 0;
            while off < bytes.len() {
                let (valid, n) = valid_utf8_prefix(&bytes[off..]);
                if valid {
                    text.extend_from_slice(&bytes[off..off + n]);
                } else {
                    text.extend_from_slice(REPLACEMENT);
                }
                off += n;
            }
        };
        let mut byte_start = 0;
        let mut is_bos_ws = true;
        let mut bos_ws_seen = false;
        for (i, &(piece, id)) in pieces.iter().enumerate() {
            if self.is_byte(id) {
                continue;
            }
            flush_bytes(&mut text, &pieces[byte_start..i]);
            if bos_ws_seen || !text.is_empty() {
                is_bos_ws = false;
            }
            byte_start = i + 1;
            bos_ws_seen = false;
            if self.is_control(id) {
                continue;
            }
            if self.is_unknown(id) {
                if self.id_to_piece(id) == Some(piece) {
                    text.extend_from_slice(self.unk_surface.as_bytes());
                } else {
                    text.extend_from_slice(piece.as_bytes());
                }
                continue;
            }
            let mut piece = piece;
            if is_bos_ws && strip_bos_ws {
                if let Some(rest) = piece.strip_prefix(SPACE) {
                    piece = rest;
                    bos_ws_seen = !norm.remove_extra_whitespaces;
                }
            }
            text.extend_from_slice(piece.replace(SPACE, " ").as_bytes());
        }
        flush_bytes(&mut text, &pieces[byte_start..]);
        let text = String::from_utf8_lossy(&text).into_owned();
        Ok(match &self.denormalizer {
            Some(d) => String::from_utf8_lossy(&d.normalize(&text, None, true)).into_owned(),
            None => text,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_prefix_matches_sentencepiece() {
        assert_eq!(valid_utf8_prefix("a".as_bytes()), (true, 1));
        assert_eq!(valid_utf8_prefix("가".as_bytes()), (true, 3));
        assert_eq!(valid_utf8_prefix("😀".as_bytes()), (true, 4));
        // A cut sequence, an overlong form and a surrogate are one bad byte.
        assert_eq!(valid_utf8_prefix(&"가".as_bytes()[..2]), (false, 1));
        assert_eq!(valid_utf8_prefix(&[0xC0, 0x80]), (false, 1));
        assert_eq!(valid_utf8_prefix(&[0xED, 0xA0, 0x80]), (false, 1));
        // U+FFFD itself is a valid character.
        assert_eq!(valid_utf8_prefix(REPLACEMENT), (true, 3));
    }

    #[test]
    fn byte_pieces_round_trip() {
        for b in 0..=255u8 {
            assert_eq!(piece_byte(&byte_piece(b)), Some(b));
        }
        assert_eq!(piece_byte("<0x0a>"), None);
        assert_eq!(piece_byte("<0x1>"), None);
    }
}
