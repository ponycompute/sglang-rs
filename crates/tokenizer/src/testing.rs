//! A small byte-level BPE tokenizer built in code, for tests here and in
//! other crates (this environment cannot download real tokenizers).

use std::collections::HashMap;
use tokenizers::models::bpe::BPE;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::AddedToken;

use crate::Tokenizer;

/// GPT-2's byte to printable-character map, which byte-level BPE vocabs use.
pub fn bytes_to_unicode() -> [char; 256] {
    let mut printable: Vec<u32> = (b'!' as u32..=b'~' as u32).collect();
    printable.extend(0xA1..=0xAC);
    printable.extend(0xAE..=0xFF);
    let mut map = ['\0'; 256];
    let mut extra = 0;
    for b in 0..256u32 {
        map[b as usize] = if printable.contains(&b) {
            char::from_u32(b).unwrap()
        } else {
            extra += 1;
            char::from_u32(255 + extra).unwrap()
        };
    }
    map
}

/// End-of-sequence token of [`test_tokenizer`].
pub const EOS: &str = "<|eos|>";

/// Byte-level BPE with the 256 byte tokens (ids 0..256 in byte order), a
/// few English merges, and `<|eos|>` as a special token.
pub fn test_tokenizer() -> Tokenizer {
    test_tokenizer_with_merges(&[])
}

/// [`test_tokenizer`] with `extra` merges after its own (each adds one
/// token, so `("y", "e"), ("ye", "s")` makes `yes` a single token).
pub fn test_tokenizer_with_merges(extra: &[(&str, &str)]) -> Tokenizer {
    let chars = bytes_to_unicode();
    let mut vocab: HashMap<String, u32> = HashMap::new();
    for (b, c) in chars.iter().enumerate() {
        vocab.insert(c.to_string(), b as u32);
    }
    let merges_src = [
        ("h", "e"),
        ("l", "l"),
        ("he", "ll"),
        ("hell", "o"),
        ("Ġ", "w"),
        ("o", "r"),
        ("Ġw", "or"),
        ("Ġwor", "l"),
        ("Ġworl", "d"),
        ("Ġ", "t"),
        ("Ġt", "h"),
        ("Ġth", "e"),
    ];
    let mut merges = Vec::new();
    for &(a, b) in merges_src.iter().chain(extra) {
        let id = vocab.len() as u32;
        vocab.insert(format!("{a}{b}"), id);
        merges.push((a.to_string(), b.to_string()));
    }
    let bpe = BPE::builder()
        .vocab_and_merges(
            vocab
                .into_iter()
                .collect::<tokenizers::models::bpe::Vocab>(),
            merges,
        )
        .build()
        .expect("valid BPE");
    let mut tok = tokenizers::Tokenizer::new(bpe);
    tok.with_pre_tokenizer(Some(ByteLevel::default().add_prefix_space(false)));
    tok.with_decoder(Some(ByteLevel::default()));
    tok.add_special_tokens(&[AddedToken::from(EOS, true)]);
    Tokenizer::from_inner(tok)
}

/// Qwen2-VL's chat and vision special tokens, as
/// [`vision_test_tokenizer`] adds them.
pub const VISION_TOKENS: [&str; 6] = [
    "<|im_start|>",
    "<|im_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
];

/// [`test_tokenizer`] with [`VISION_TOKENS`] as special tokens (after
/// `<|eos|>`), for vision-language tests.
pub fn vision_test_tokenizer() -> Tokenizer {
    let mut tok = test_tokenizer()
        .hf()
        .expect("a Hugging Face tokenizer")
        .clone();
    let added: Vec<AddedToken> = VISION_TOKENS
        .iter()
        .map(|t| AddedToken::from(*t, true))
        .collect();
    tok.add_special_tokens(&added);
    Tokenizer::from_inner(tok)
}
