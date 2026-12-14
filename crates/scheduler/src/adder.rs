//! Prefill admission, after SGLang's `PrefillAdder` in
//! `managers/scheduler_components/prefill_admission.py`.

use sglang_radix_cache::{NodeId, RadixCache};

use crate::request::Request;

/// Outcome of trying to admit one request (SGLang: `AddReqResult`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AddReqResult {
    /// Admitted; try the next request.
    Continue,
    /// Not enough KV room for this request's prompt plus its output budget.
    NoToken,
    /// Stopped for another reason: the prefill token limit, the chunk budget,
    /// or a chunked request that already holds the one chunked slot.
    Other,
}

/// A request picked for this prefill batch.
#[derive(Debug)]
pub struct Admitted {
    pub req: Request,
    /// Prompt tokens to compute in this batch.
    pub extend_len: usize,
    /// True when only part of the prompt fits and the rest comes in later
    /// batches (SGLang: `new_chunked_req`).
    pub is_chunked: bool,
}

/// The next chunk of a request that is between chunks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NextChunk {
    pub len: usize,
    /// The chunk reaches the end of the prompt; the request can decode next.
    pub is_last: bool,
}

/// Tracks the token budgets of one prefill batch while requests are added.
#[derive(Debug)]
pub struct PrefillAdder {
    page_size: usize,
    /// KV tokens left for prompts and reserved outputs.
    pub rem_total_tokens: usize,
    /// Prompt tokens left in this batch.
    pub rem_input_tokens: usize,
    /// Chunk budget left in this batch; `None` disables chunked prefill.
    pub rem_chunk_tokens: Option<usize>,
    pub can_run: Vec<Admitted>,
    /// Only one request may be mid-prefill at a time.
    pub has_chunked: bool,
    /// The resumed chunked request found no room; nothing else gets in.
    pub chunked_waits: bool,
}

impl PrefillAdder {
    pub fn new(
        page_size: usize,
        rem_total_tokens: usize,
        rem_input_tokens: usize,
        rem_chunk_tokens: Option<usize>,
    ) -> Self {
        Self {
            page_size,
            rem_total_tokens,
            rem_input_tokens,
            rem_chunk_tokens,
            can_run: Vec::new(),
            has_chunked: false,
            chunked_waits: false,
        }
    }

    /// Sizes the next chunk of a request that is between chunks, with
    /// `computed` prompt tokens already holding KV (SGLang: `add_chunked_req`).
    /// Returns `None` when there is no room, which also closes this pass.
    pub fn add_chunked_req(&mut self, req: &Request, computed: usize) -> Option<NextChunk> {
        self.has_chunked = true;
        let remaining = req.input_ids.len() - computed;
        let chunk_budget = self.rem_chunk_tokens.unwrap_or(usize::MAX);
        if remaining <= chunk_budget
            && remaining + clip(req.max_new_tokens) <= self.rem_total_tokens
        {
            self.charge(remaining, remaining + clip(req.max_new_tokens));
            return Some(NextChunk {
                len: remaining,
                is_last: true,
            });
        }
        // Not the last chunk: stop short of the prompt end and reserve no
        // output tokens yet.
        let want = chunk_budget.min(self.rem_total_tokens).min(remaining - 1);
        let len = self.page_aligned_len(computed, want);
        if len == 0 {
            self.chunked_waits = true;
            return None;
        }
        self.charge(len, len);
        Some(NextChunk {
            len,
            is_last: false,
        })
    }

    /// Tries to admit `req`, whose prefix match must be current. On success
    /// the request's prefix is locked in `cache` so it cannot be evicted, and
    /// a prompt longer than the chunk budget is cut to fit.
    #[allow(clippy::result_large_err)]
    pub fn add_one_req(
        &mut self,
        req: Request,
        cache: &mut RadixCache,
    ) -> Result<(), (Request, AddReqResult)> {
        if self.chunked_waits {
            return Err((req, AddReqResult::Other));
        }
        let extend = req.extend_len();
        let saved_total = self.rem_total_tokens;
        self.lock(cache, req.last_node);

        let result = match self.rem_chunk_tokens {
            Some(budget) if extend > budget => {
                if self.has_chunked {
                    Err(AddReqResult::Other)
                } else {
                    let want = budget.min(self.rem_total_tokens);
                    let len = self.page_aligned_len(req.prefix_len(), want);
                    if len == 0 {
                        Err(if budget == 0 {
                            AddReqResult::Other
                        } else {
                            AddReqResult::NoToken
                        })
                    } else {
                        Ok((len, len, true))
                    }
                }
            }
            _ => {
                let needed = extend + clip(req.max_new_tokens);
                if needed > self.rem_total_tokens {
                    Err(AddReqResult::NoToken)
                } else if extend > self.rem_input_tokens && !self.can_run.is_empty() {
                    // The first request may exceed the input limit; without
                    // chunking it would never run otherwise.
                    Err(AddReqResult::Other)
                } else {
                    Ok((extend, needed, false))
                }
            }
        };

        match result {
            Ok((extend_len, total, is_chunked)) => {
                self.charge(extend_len, total);
                self.has_chunked |= is_chunked;
                self.can_run.push(Admitted {
                    req,
                    extend_len,
                    is_chunked,
                });
                Ok(())
            }
            Err(reason) => {
                cache.dec_lock_ref(req.last_node);
                self.rem_total_tokens = saved_total;
                Err((req, reason))
            }
        }
    }

    /// Locks `node` and charges the cache tokens it takes out of the
    /// evictable pool (SGLang adds `inc_lock_ref`'s delta to the budget).
    fn lock(&mut self, cache: &mut RadixCache, node: NodeId) {
        let delta = cache.inc_lock_ref(node);
        self.rem_total_tokens = self.rem_total_tokens.saturating_sub(delta.unsigned_abs());
    }

    fn charge(&mut self, extend_len: usize, total: usize) {
        self.rem_total_tokens -= total;
        self.rem_input_tokens = self.rem_input_tokens.saturating_sub(extend_len);
        if let Some(c) = self.rem_chunk_tokens.as_mut() {
            *c = c.saturating_sub(extend_len);
        }
    }

    /// Largest length `<= want` such that `start + len` ends on a page boundary.
    fn page_aligned_len(&self, start: usize, want: usize) -> usize {
        let end = start.saturating_add(want) / self.page_size * self.page_size;
        end.saturating_sub(start)
    }
}

/// Output tokens reserved for one new request.
fn clip(max_new_tokens: usize) -> usize {
    max_new_tokens.min(crate::CLIP_MAX_NEW_TOKENS)
}
