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
    /// Length of the original prompt. After a retraction, `input_ids` also
    /// holds the tokens generated before it, which are re-prefilled on resume.
    pub origin_input_len: usize,
    /// Times this request was retracted to free KV memory.
    pub retraction_count: u32,
    /// Scheduling priority; only read when priority scheduling is on.
    /// Larger is more urgent unless `low_values_first` is set.
    pub priority: i64,
    /// Longest prefix the cache may serve. Prompt logprobs from position `s`
    /// need the logits from `s` on, so those positions must be computed
    /// (SGLang caps `max_prefix_len` at `logprob_start_len`).
    pub max_prefix_len: Option<usize>,
    /// Cache namespace (SGLang's `extra_key`, e.g. a LoRA id or a cache
    /// salt): prefixes are shared only between requests with the same key.
    pub extra_key: Option<String>,
    /// Key for the routing-key policy (SGLang's `routing_key`).
    pub routing_key: Option<String>,
    /// The scheduler's processed-prefill-token count when this request last
    /// entered the waiting queue (HRRN and shortest-prefill aging clock).
    pub arrival_processed_tokens: u64,
    /// Seconds since process start when this request last entered the
    /// waiting queue (UniBoost's wall clock).
    pub wait_entry_secs: f64,
    /// The LoRA adapter this request runs with (SGLang's `lora_id`), for
    /// `max_loras_per_batch`.
    pub lora_id: Option<u64>,
    /// The session this request is a turn of; with session references on,
    /// its finished KV is tagged with it.
    pub session_id: Option<String>,
}

/// Seconds since the first call, a process-wide monotonic clock.
pub fn now_secs() -> f64 {
    static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    EPOCH
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_secs_f64()
}

impl Request {
    pub fn new(rid: u64, input_ids: Vec<Token>, max_new_tokens: usize, arrival: u64) -> Self {
        Self {
            rid,
            origin_input_len: input_ids.len(),
            retraction_count: 0,
            priority: 0,
            max_prefix_len: None,
            extra_key: None,
            routing_key: None,
            arrival_processed_tokens: 0,
            wait_entry_secs: now_secs(),
            lora_id: None,
            session_id: None,
            input_ids,
            max_new_tokens,
            arrival,
            prefix_indices: Vec::new(),
            last_node: NodeId::ROOT,
        }
    }

    pub fn with_priority(mut self, priority: i64) -> Self {
        self.priority = priority;
        self
    }

    pub fn with_session_id(mut self, id: Option<String>) -> Self {
        self.session_id = id;
        self
    }

    pub fn with_lora_id(mut self, id: Option<u64>) -> Self {
        self.lora_id = id;
        self
    }

    pub fn with_extra_key(mut self, key: Option<String>) -> Self {
        self.extra_key = key.filter(|k| !k.is_empty());
        self
    }

    pub fn with_routing_key(mut self, key: Option<String>) -> Self {
        self.routing_key = key.filter(|k| !k.is_empty());
        self
    }

    pub fn with_max_prefix_len(mut self, max: Option<usize>) -> Self {
        self.max_prefix_len = max;
        self
    }

    /// Cached prefix length in tokens.
    pub fn prefix_len(&self) -> usize {
        self.prefix_indices.len()
    }

    /// Tokens that still need a prefill pass.
    pub fn extend_len(&self) -> usize {
        self.input_ids.len() - self.prefix_len()
    }

    /// The tokens a cached prefix may cover: all but the last, which must be
    /// computed to get the logits for the first output (SGLang:
    /// `adjust_max_prefix_ids`).
    pub fn prefix_match_key(&self) -> &[Token] {
        let mut n = self.input_ids.len().saturating_sub(1);
        if let Some(max) = self.max_prefix_len {
            n = n.min(max);
        }
        &self.input_ids[..n]
    }

    /// Tokens generated before the last retraction, now part of `input_ids`.
    pub fn prior_output_ids(&self) -> &[Token] {
        &self.input_ids[self.origin_input_len..]
    }

    pub(crate) fn set_match(&mut self, m: MatchResult) {
        self.prefix_indices = m.indices;
        self.last_node = m.last_node;
    }
}
