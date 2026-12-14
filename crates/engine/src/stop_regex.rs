//! `stop_regex` (SGLang's `FINISHED_MATCHED_REGEX`): end generation when the
//! output text matches a pattern.
//!
//! SGLang searches a tail window of the decoded output with CPython's `re`,
//! after admission checks that bound backtracking. Rust's `regex` runs in
//! linear time, so no cost checks are needed; look-around and backreferences
//! are not supported and are refused at admission. Unlike SGLang, the matched
//! text is trimmed like a stop string (SGLang looks for the pattern's source
//! text in the output, which only trims literal patterns), and streamed text
//! holds back a tail that could still grow into a match.

use regex::Regex;
use regex_automata::hybrid::dfa::{Cache, DFA};
use regex_automata::util::start::Config as StartConfig;
use regex_automata::Anchored;

/// Only suffixes this many bytes long or shorter are held back while
/// streaming; a longer partial match is shown.
const HOLD_WINDOW: usize = 64;

pub(crate) struct StopRegex {
    pattern: String,
    re: Regex,
    dfa: DFA,
    cache: Cache,
}

impl std::fmt::Debug for StopRegex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("StopRegex").field(&self.pattern).finish()
    }
}

impl StopRegex {
    pub(crate) fn new(pattern: &str) -> Result<Self, String> {
        let re = Regex::new(pattern).map_err(|e| format!("invalid stop_regex {pattern:?}: {e}"))?;
        let dfa = DFA::new(pattern).map_err(|e| format!("invalid stop_regex {pattern:?}: {e}"))?;
        let cache = dfa.create_cache();
        Ok(StopRegex {
            pattern: pattern.to_string(),
            re,
            dfa,
            cache,
        })
    }

    pub(crate) fn pattern(&self) -> &str {
        &self.pattern
    }

    /// The first match in `text`, as `(start, end)`.
    pub(crate) fn find(&self, text: &str) -> Option<(usize, usize)> {
        // An empty match would stop at once; SGLang's `re.search` would too,
        // but only for patterns like `a*`, which are almost always mistakes.
        self.re
            .find_iter(text)
            .find(|m| !m.is_empty())
            .map(|m| (m.start(), m.end()))
    }

    /// Length of the longest suffix of `text` (at most [`HOLD_WINDOW`]
    /// bytes, on a char boundary) that is a prefix of some match.
    pub(crate) fn partial_suffix_len(&mut self, text: &str) -> usize {
        let lo = text.len().saturating_sub(HOLD_WINDOW);
        for start in (lo..text.len()).filter(|&i| text.is_char_boundary(i)) {
            if self.is_live(&text.as_bytes()[start..]) {
                return text.len() - start;
            }
        }
        0
    }

    /// Whether the DFA, anchored at the start of `bytes`, can still reach a
    /// match after reading them.
    fn is_live(&mut self, bytes: &[u8]) -> bool {
        let cfg = StartConfig::new().anchored(Anchored::Yes);
        let Ok(mut sid) = self.dfa.start_state(&mut self.cache, &cfg) else {
            return false;
        };
        for &b in bytes {
            match self.dfa.next_state(&mut self.cache, sid, b) {
                Ok(next) => sid = next,
                Err(_) => return true,
            }
            if sid.is_dead() || sid.is_quit() {
                return sid.is_quit();
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_and_holds_partial_matches() {
        let mut r = StopRegex::new(r"ID-\d{3}").unwrap();
        assert_eq!(r.find("x ID-12 ID-123 y"), Some((8, 14)));
        assert_eq!(r.find("ID-12"), None);
        assert_eq!(r.partial_suffix_len("abc ID-1"), 4);
        assert_eq!(r.partial_suffix_len("abc I"), 1);
        assert_eq!(r.partial_suffix_len("abc xyz"), 0);
        assert!(StopRegex::new(r"(?=a)").is_err());
        assert!(StopRegex::new(r"(a)\1").is_err());
        let r = StopRegex::new("a*").unwrap();
        assert_eq!(r.find("bbb"), None);
    }
}
