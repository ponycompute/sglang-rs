//! N-gram drafts for speculative decoding (SGLang's `NGRAM` speculative
//! algorithm, in its simplest form: prompt lookup). The last `n` tokens of
//! the sequence are looked up earlier in the same sequence, longest `n`
//! first, and the tokens that followed the most recent match are proposed.

/// Settings for n-gram speculative decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NgramConfig {
    /// Draft tokens proposed per step
    /// (SGLang: `--speculative-num-draft-tokens`, minus the input token).
    pub num_draft_tokens: usize,
    /// Longest suffix to look up (SGLang: `--speculative-ngram-max-match-window-size`).
    pub max_match: usize,
    /// Shortest suffix to look up (SGLang: `--speculative-ngram-min-match-window-size`).
    pub min_match: usize,
    /// EAGLE branching (`--speculative-eagle-topk`): above 1 the head
    /// drafts a token tree of `num_draft_tokens` nodes.
    pub eagle_topk: usize,
    /// EAGLE tree depth (`--speculative-num-steps`), with `eagle_topk > 1`.
    pub eagle_steps: usize,
}

impl Default for NgramConfig {
    fn default() -> Self {
        NgramConfig {
            num_draft_tokens: 4,
            max_match: 4,
            min_match: 1,
            eagle_topk: 1,
            eagle_steps: 0,
        }
    }
}

/// Up to `cfg.num_draft_tokens` tokens that followed the most recent earlier
/// occurrence of the longest matching suffix of `history`.
pub fn propose(history: &[u32], cfg: &NgramConfig) -> Vec<u32> {
    let len = history.len();
    let max = cfg.max_match.min(len.saturating_sub(1));
    for n in (cfg.min_match.max(1)..=max).rev() {
        let suffix = &history[len - n..];
        // Most recent occurrence that ends before the suffix itself.
        for start in (0..len - n).rev() {
            if &history[start..start + n] == suffix {
                let from = start + n;
                let to = (from + cfg.num_draft_tokens).min(len);
                if from < to {
                    return history[from..to].to_vec();
                }
            }
        }
    }
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proposes_what_followed_the_longest_match() {
        let cfg = NgramConfig {
            num_draft_tokens: 3,
            max_match: 3,
            min_match: 1,
            eagle_topk: 1,
            eagle_steps: 0,
        };
        // "1 2 3 4 5 ... 1 2" -> "3 4 5"
        assert_eq!(propose(&[1, 2, 3, 4, 5, 9, 1, 2], &cfg), vec![3, 4, 5]);
        // The most recent match wins.
        assert_eq!(propose(&[7, 1, 8, 1, 9, 1], &cfg), vec![9, 1]);
        assert!(propose(&[1, 2, 3], &cfg).is_empty());
        assert!(propose(&[], &cfg).is_empty());
    }
}
