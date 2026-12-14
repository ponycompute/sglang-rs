//! Stop conditions on generated text, after SGLang's `Req.check_finished`.

/// What ended a request early.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopMatch {
    /// A stop string appeared in the output.
    Str(String),
    /// A stop or end-of-sequence token was sampled.
    Token(u32),
}

/// A request's stop strings.
#[derive(Debug, Clone, Default)]
pub struct StopStrings {
    stops: Vec<String>,
    max_len: usize,
}

impl StopStrings {
    pub fn new<S: Into<String>>(stops: impl IntoIterator<Item = S>) -> Self {
        let stops: Vec<String> = stops
            .into_iter()
            .map(Into::into)
            .filter(|s: &String| !s.is_empty())
            .collect();
        let max_len = stops.iter().map(|s| s.len()).max().unwrap_or(0);
        Self { stops, max_len }
    }

    pub fn is_empty(&self) -> bool {
        self.stops.is_empty()
    }

    /// Longest stop string in bytes (SGLang: `stop_str_max_len`).
    pub fn max_len(&self) -> usize {
        self.max_len
    }

    /// Finds the earliest stop string in `text`. Only the last
    /// `new_len + max_len` bytes can hold a new match, so callers checking
    /// after every token may pass how much text was just added.
    pub fn find(&self, text: &str, new_len: usize) -> Option<(usize, &str)> {
        let mut from = text.len().saturating_sub(new_len + self.max_len);
        while !text.is_char_boundary(from) {
            from -= 1;
        }
        self.stops
            .iter()
            .filter_map(|s| {
                text[from..]
                    .find(s.as_str())
                    .map(|p| (from + p, s.as_str()))
            })
            .min_by_key(|(p, _)| *p)
    }

    /// Bytes at the end of `text` that could be the start of a stop string.
    /// A streaming server holds them back until the next token shows
    /// whether a stop follows.
    pub fn partial_suffix_len(&self, text: &str) -> usize {
        let mut best = 0;
        for s in &self.stops {
            for k in (1..s.len().min(text.len() + 1)).rev() {
                if k <= best {
                    break;
                }
                if s.is_char_boundary(k)
                    && text.is_char_boundary(text.len() - k)
                    && text.ends_with(&s[..k])
                {
                    best = k;
                    break;
                }
            }
        }
        best
    }
}
