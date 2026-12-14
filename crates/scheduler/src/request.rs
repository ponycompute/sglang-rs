//! A generation request as the scheduler sees it.

use sglang_radix_cache::{KvIndex, MatchResult, NodeId, Token};

/// A request waiting for or running on the engine.
#[derive(Debug, Clone)]
pub struct Request {
    pub rid: u64,
    pub input_ids: Vec<Token>,
    pub max_new_tokens: usize,
    /// Logical arrival time; lower arrives first.
    pub arrival: u64,
    /// KV indices of the cached prefix, set by prefix matching.
    pub prefix_indices: Vec<KvIndex>,
    /// Tree node where the cached prefix ends.
    pub last_node: NodeId,
}

impl Request {
    pub fn new(rid: u64, input_ids: Vec<Token>, max_new_tokens: usize, arrival: u64) -> Self {
        Self {
            rid,
            input_ids,
            max_new_tokens,
            arrival,
            prefix_indices: Vec::new(),
            last_node: NodeId::ROOT,
        }
    }

    /// Cached prefix length in tokens.
    pub fn prefix_len(&self) -> usize {
        self.prefix_indices.len()
    }

    /// Tokens that still need a prefill pass.
    pub fn extend_len(&self) -> usize {
        self.input_ids.len() - self.prefix_len()
    }

    pub(crate) fn set_match(&mut self, m: MatchResult) {
        self.prefix_indices = m.indices;
        self.last_node = m.last_node;
    }
}
