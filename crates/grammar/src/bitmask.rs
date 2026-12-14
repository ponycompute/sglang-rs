use crate::TokenId;

/// Allowed next tokens as a packed bit set, one bit per vocabulary id
/// (xgrammar/llguidance layout: 32 ids per `u32` word, bit set = allowed).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenBitmask {
    vocab_size: usize,
    words: Vec<u32>,
}

impl TokenBitmask {
    /// A mask with every token allowed.
    pub fn new(vocab_size: usize) -> Self {
        let mut m = TokenBitmask {
            vocab_size,
            words: vec![0; vocab_size.div_ceil(32)],
        };
        m.allow_all();
        m
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn words(&self) -> &[u32] {
        &self.words
    }

    pub fn words_mut(&mut self) -> &mut [u32] {
        &mut self.words
    }

    pub fn clear(&mut self) {
        self.words.fill(0);
    }

    pub fn allow_all(&mut self) {
        self.words.fill(u32::MAX);
        let tail = self.vocab_size % 32;
        if tail != 0 {
            if let Some(last) = self.words.last_mut() {
                *last = (1u32 << tail) - 1;
            }
        }
    }

    pub fn allow(&mut self, token: TokenId) {
        let t = token as usize;
        if t < self.vocab_size {
            self.words[t / 32] |= 1 << (t % 32);
        }
    }

    pub fn forbid(&mut self, token: TokenId) {
        let t = token as usize;
        if t < self.vocab_size {
            self.words[t / 32] &= !(1 << (t % 32));
        }
    }

    pub fn is_allowed(&self, token: TokenId) -> bool {
        let t = token as usize;
        t < self.vocab_size && self.words[t / 32] >> (t % 32) & 1 == 1
    }

    pub fn count_allowed(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    pub fn allowed(&self) -> impl Iterator<Item = TokenId> + '_ {
        (0..self.vocab_size as TokenId).filter(|&t| self.is_allowed(t))
    }

    /// Keeps only tokens allowed by both masks.
    pub fn intersect(&mut self, other: &TokenBitmask) {
        for (a, b) in self.words.iter_mut().zip(&other.words) {
            *a &= b;
        }
    }

    /// Sets the logits of forbidden tokens to negative infinity
    /// (SGLang's `apply_vocab_mask`). Logits past the mask's vocabulary
    /// (padded embedding rows) are forbidden too.
    pub fn apply(&self, logits: &mut [f32]) {
        for (i, l) in logits.iter_mut().enumerate() {
            if !self.is_allowed(i as TokenId) {
                *l = f32::NEG_INFINITY;
            }
        }
    }
}
