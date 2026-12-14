//! The outlines-style backend: an anchored byte-level DFA for the whole
//! output, plus a cache of each DFA state's allowed tokens.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use regex_automata::dfa::dense::{self, DFA};
use regex_automata::dfa::{Automaton, StartKind};
use regex_automata::util::primitives::StateID;
use regex_automata::util::start;
use regex_automata::{Anchored, MatchKind};

use crate::{Grammar, GrammarError, TokenBitmask, TokenId, Vocab};

/// A byte trie of the vocabulary, so one DFA walk covers every token that
/// shares a prefix (outlines builds the same kind of index).
pub(crate) struct TokenTrie {
    nodes: Vec<TrieNode>,
}

#[derive(Default)]
struct TrieNode {
    children: Vec<(u8, u32)>,
    tokens: Vec<TokenId>,
}

impl TokenTrie {
    pub(crate) fn new(token_bytes: &[Option<Vec<u8>>]) -> Self {
        let mut nodes = vec![TrieNode::default()];
        for (id, bytes) in token_bytes.iter().enumerate() {
            let Some(bytes) = bytes else { continue };
            if bytes.is_empty() {
                continue;
            }
            let mut n = 0usize;
            for &b in bytes {
                n = match nodes[n].children.iter().find(|(c, _)| *c == b) {
                    Some(&(_, child)) => child as usize,
                    None => {
                        nodes.push(TrieNode::default());
                        let child = nodes.len() - 1;
                        nodes[n].children.push((b, child as u32));
                        child
                    }
                };
            }
            nodes[n].tokens.push(id as TokenId);
        }
        TokenTrie { nodes }
    }
}

/// A compiled regex with its token index, shared by every request that
/// uses the same constraint (outlines' `RegexGuide`).
pub struct RegexIndex {
    dfa: DFA<Vec<u32>>,
    start: StateID,
    /// States from which a full match is still reachable. The DFA reports
    /// matches one byte late, so a state can be non-dead only because the
    /// text before its last byte matched; such states are not live.
    live: HashSet<StateID>,
    vocab: Arc<Vocab>,
    trie: Arc<TokenTrie>,
    masks: Mutex<HashMap<StateID, Arc<TokenBitmask>>>,
}

impl RegexIndex {
    pub(crate) fn new(
        pattern: &str,
        vocab: Arc<Vocab>,
        trie: Arc<TokenTrie>,
    ) -> Result<Self, GrammarError> {
        let dfa = dense::Builder::new()
            .configure(
                dense::Config::new()
                    .match_kind(MatchKind::All)
                    .start_kind(StartKind::Anchored)
                    .dfa_size_limit(Some(512 << 20))
                    .determinize_size_limit(Some(512 << 20)),
            )
            .build(pattern)
            .map_err(|e| GrammarError::Invalid(format!("regex: {e}")))?;
        let start = dfa
            .start_state(&start::Config::new().anchored(Anchored::Yes))
            .map_err(|e| GrammarError::Invalid(format!("regex: {e}")))?;
        let live = live_states(&dfa, start);
        Ok(RegexIndex {
            dfa,
            start,
            live,
            vocab,
            trie,
            masks: Mutex::new(HashMap::new()),
        })
    }

    pub fn start(&self) -> StateID {
        self.start
    }

    fn dead(&self, s: StateID) -> bool {
        !self.live.contains(&s)
    }

    /// Number of live DFA states.
    pub fn num_states(&self) -> usize {
        self.live.len()
    }

    /// The state after `bytes`, or `None` if they leave the language.
    pub fn walk(&self, mut s: StateID, bytes: &[u8]) -> Option<StateID> {
        for &b in bytes {
            s = self.dfa.next_state(s, b);
            if self.dead(s) {
                return None;
            }
        }
        Some(s)
    }

    /// Whether the text read so far is a full match.
    pub fn is_match(&self, s: StateID) -> bool {
        self.dfa.is_match_state(self.dfa.next_eoi_state(s))
    }

    fn is_eos(&self, t: TokenId) -> bool {
        self.vocab.eos.contains(&t)
    }

    /// Allowed tokens in state `s`: every token whose bytes keep the DFA
    /// alive, plus EOS at a full match. Computed once per state.
    pub fn mask(&self, s: StateID) -> Arc<TokenBitmask> {
        if let Some(m) = self.masks.lock().unwrap().get(&s) {
            return m.clone();
        }
        let mut mask = TokenBitmask::new(self.vocab.vocab_size);
        mask.clear();
        let mut stack = vec![(0usize, s)];
        while let Some((node, state)) = stack.pop() {
            for &(b, child) in &self.trie.nodes[node].children {
                let next = self.dfa.next_state(state, b);
                if self.dead(next) {
                    continue;
                }
                let child = child as usize;
                for &t in &self.trie.nodes[child].tokens {
                    mask.allow(t);
                }
                stack.push((child, next));
            }
        }
        if self.is_match(s) {
            for &t in &self.vocab.eos {
                mask.allow(t);
            }
        }
        let mask = Arc::new(mask);
        self.masks.lock().unwrap().insert(s, mask.clone());
        mask
    }

    /// Bytes every continuation from `s` must start with, stopping at a
    /// full match or where two bytes are possible.
    pub fn forced_bytes(&self, mut s: StateID) -> Vec<u8> {
        let mut out = Vec::new();
        while !self.is_match(s) {
            let mut only = None;
            for b in 0..=255u8 {
                let n = self.dfa.next_state(s, b);
                if !self.dead(n) {
                    if only.is_some() {
                        return out;
                    }
                    only = Some((b, n));
                }
            }
            match only {
                Some((b, n)) => {
                    out.push(b);
                    s = n;
                }
                None => break,
            }
        }
        out
    }

    /// Number of DFA states with a cached mask.
    pub fn cached_states(&self) -> usize {
        self.masks.lock().unwrap().len()
    }
}

fn eoi_match(dfa: &DFA<Vec<u32>>, s: StateID) -> bool {
    dfa.is_match_state(dfa.next_eoi_state(s))
}

/// Explores every state reachable from `start` (one byte per equivalence
/// class), then walks the edges backwards from states where the input may
/// end, to find the states that can still reach a match.
fn live_states(dfa: &DFA<Vec<u32>>, start: StateID) -> HashSet<StateID> {
    let reps: Vec<u8> = dfa
        .byte_classes()
        .representatives(0..=255)
        .filter_map(|u| u.as_u8())
        .collect();
    let mut index: HashMap<StateID, usize> = HashMap::new();
    let mut states = vec![start];
    index.insert(start, 0);
    let mut preds: Vec<Vec<usize>> = vec![Vec::new()];
    let mut i = 0;
    while i < states.len() {
        let s = states[i];
        for &b in &reps {
            let n = dfa.next_state(s, b);
            if dfa.is_dead_state(n) || dfa.is_quit_state(n) {
                continue;
            }
            let j = *index.entry(n).or_insert_with(|| {
                states.push(n);
                preds.push(Vec::new());
                states.len() - 1
            });
            preds[j].push(i);
        }
        i += 1;
    }
    let mut live = vec![false; states.len()];
    let mut queue: Vec<usize> = (0..states.len())
        .filter(|&j| eoi_match(dfa, states[j]))
        .collect();
    for &j in &queue {
        live[j] = true;
    }
    while let Some(j) = queue.pop() {
        for &p in &preds[j] {
            if !live[p] {
                live[p] = true;
                queue.push(p);
            }
        }
    }
    states
        .into_iter()
        .zip(live)
        .filter_map(|(s, l)| l.then_some(s))
        .collect()
}

/// One request's position in a [`RegexIndex`] (SGLang's `OutlinesGrammar`).
pub struct RegexGrammar {
    index: Arc<RegexIndex>,
    states: Vec<StateID>,
    finished: bool,
}

impl RegexGrammar {
    pub fn new(index: Arc<RegexIndex>) -> Self {
        let start = index.start();
        RegexGrammar {
            index,
            states: vec![start],
            finished: false,
        }
    }

    fn state(&self) -> StateID {
        *self.states.last().unwrap()
    }

    fn step(&self, s: StateID, t: TokenId) -> Option<StateID> {
        let bytes = self.index.vocab.token_bytes.get(t as usize)?.as_deref()?;
        self.index.walk(s, bytes)
    }

    /// Whether the output so far is a full match (EOS would be accepted).
    pub fn can_end(&self) -> bool {
        self.index.is_match(self.state())
    }
}

impl Grammar for RegexGrammar {
    fn accept_token(&mut self, token: TokenId) -> Result<(), GrammarError> {
        if self.finished {
            return Err(GrammarError::Finished);
        }
        if self.index.is_eos(token) {
            if self.can_end() {
                self.finished = true;
                return Ok(());
            }
            return Err(GrammarError::TokenRejected(token));
        }
        let next = self
            .step(self.state(), token)
            .ok_or(GrammarError::TokenRejected(token))?;
        self.states.push(next);
        Ok(())
    }

    fn try_accept_tokens(&mut self, tokens: &[TokenId]) -> bool {
        let mark = self.states.len();
        let was_finished = self.finished;
        for &t in tokens {
            if self.accept_token(t).is_err() {
                self.states.truncate(mark);
                self.finished = was_finished;
                return false;
            }
        }
        true
    }

    fn rollback(&mut self, mut k: usize) {
        if k > 0 && self.finished {
            self.finished = false;
            k -= 1;
        }
        let keep = self.states.len().saturating_sub(k).max(1);
        self.states.truncate(keep);
    }

    fn is_terminated(&self) -> bool {
        self.finished
    }

    fn fill_vocab_mask(&mut self, mask: &mut TokenBitmask) {
        if self.finished {
            // Only EOS may follow a finished grammar.
            mask.clear();
            for &t in &self.index.vocab.eos {
                mask.allow(t);
            }
            return;
        }
        let m = self.index.mask(self.state());
        mask.clear();
        for (dst, src) in mask.words_mut().iter_mut().zip(m.words()) {
            *dst = *src;
        }
    }

    fn copy(&self) -> Box<dyn Grammar> {
        Box::new(RegexGrammar {
            index: self.index.clone(),
            states: self.states.clone(),
            finished: self.finished,
        })
    }

    fn jump_forward(&mut self) -> Option<String> {
        if self.finished {
            return None;
        }
        let mut bytes = self.index.forced_bytes(self.state());
        // Keep whole characters only; the rest comes from sampling.
        let valid = match std::str::from_utf8(&bytes) {
            Ok(_) => bytes.len(),
            Err(e) => e.valid_up_to(),
        };
        bytes.truncate(valid);
        if bytes.is_empty() {
            None
        } else {
            String::from_utf8(bytes).ok()
        }
    }
}
