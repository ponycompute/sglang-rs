# Design notes

Reference: SGLang at commit `e644b3ed3969590410faaba2daf1df7c85af0b7b` (2026-12-14).

## 1. Radix prefix cache (`crates/radix-cache`)

### What SGLang does

`RadixCache` in `python/sglang/srt/mem_cache/radix_cache.py` is a radix tree
over token ids. Each `TreeNode` stores a run of tokens (`key`), a tensor of
KV-pool slot indices for those tokens (`value`), a `lock_ref` count, an
access timestamp and a hit count. Children are keyed by the node's first
page of tokens (`child_key`).

* `match_prefix(key)` walks the tree, collects the `value` of each node on
  the path, and if the match ends inside a node, **splits** it so the
  returned `last_node` ends exactly at the match.
* `insert(key, value)` walks the same way, splits when needed, appends a
  new leaf for the unmatched rest, and returns how many tokens were already
  cached. The caller frees its own slots for that duplicate prefix.
* `inc_lock_ref(node)` / `dec_lock_ref(node)` walk from the node to the root.
  A node with `lock_ref > 0` is protected; the cache tracks
  `evictable_size_` and `protected_size_` as tokens move between the two.
* `evict(num_tokens)` heap-pops unlocked leaves by eviction priority (LRU by
  default, see `evict_policy.py`), frees their slots, and pushes the parent
  once it becomes a leaf.
* With `page_size > 1`, keys are truncated to whole pages and matching
  advances page by page.

### Rust mapping

| Python | Rust |
|---|---|
| `TreeNode` objects with `parent` / `children` references | `Vec<Option<Node>>` arena, `NodeId(usize)` handles, free list for reuse |
| `time.monotonic()` | logical clock (`u64`) that ticks per operation, so LRU is deterministic |
| `token_to_kv_pool_allocator.free(...)` inside `evict` | `evict` returns the freed `Vec<KvIndex>`; the caller owns the pool |
| `torch.Tensor` values | `Vec<usize>` slot indices |
| `evictable_leaves` set kept up to date | leaves collected when `evict` runs (simpler; fine at this scale) |

An arena avoids `Rc<RefCell<...>>` cycles between parent and child and makes
the borrow checker happy without `unsafe`. A stale `NodeId` panics instead of
dangling.

`check_invariants()` verifies parent/child links, page alignment, and that
`evictable_size + protected_size` equals the tokens in the tree. A
randomized test compares the tree to a brute-force model for page sizes
1, 2 and 4.

### Not ported yet

`extra_key` namespaces (LoRA isolation), the EAGLE bigram key view,
priority-aware eviction and other `evict_policy.py` strategies, KV events,
hierarchical (host-memory) cache, SWA / Mamba hybrid trees.

## 2. Scheduler (`crates/scheduler`)

### What SGLang does

Each scheduling pass in `Scheduler` asks `SchedulePlanner.calc_priority` to
order the waiting queue, then feeds requests one by one to a `PrefillAdder`
until it says stop.

* **Policies** (`schedule_policies/policy.py`): LPM (longest prefix match),
  DFS-weight, FCFS, LOF (longest output first), random, HRRN,
  shortest-prefill-first, UniBoost, routing-key.
* **LPM** (`rankers/lpm.py`, `planner.py`) matches each waiting request
  against the cache and sorts by matched length, longest first. When the
  queue is longer than 128, it falls back to FCFS to bound the cost.
* **In-queue prefix check**: requests with at most 32 cached tokens are also
  matched against a throwaway radix tree built from earlier waiting requests.
  If one shares at least 32 tokens with an earlier request, it is pushed back,
  so the earlier one fills the cache and the later one gets a cache hit.
* **`PrefillAdder.add_one_req`** checks the request's prompt plus reserved
  output tokens against the remaining KV budget (`NO_TOKEN`), and its prompt
  against the per-batch prefill limit (`OTHER`), chunking long prompts. An
  admitted request's prefix node is locked.
* On finish, `cache_finished_req` inserts the full token sequence into the
  tree, frees duplicate slots, and unlocks the old prefix node.

### Rust mapping

* `SchedulePolicy` / `SchedulePlanner` with LPM, FCFS and LOF, including the
  128-request fallback and the 32/32 in-queue check (using a second
  `RadixCache` as the throwaway tree, as SGLang does).
* `PrefillAdder` with `AddReqResult::{Continue, NoToken, Other}`.
* `Scheduler` ties together the waiting queue, running set, `RadixCache` and
  a minimal `KvPool` slot allocator. `get_next_batch` admits a batch,
  `on_decode_token` gives each new token a slot (evicting from the cache when
  the pool is short), and `finish` writes the request back to the cache.
* Tests check that every slot is either free or in the tree after each round,
  that running prefixes are never evicted, and the ordering of each policy.

### Chunked prefill

**What SGLang does.** With `--chunked-prefill-size N`, `PrefillAdder` keeps a
per-batch chunk budget (`rem_chunk_tokens`). A request whose prompt does not
fit the remaining budget is cut, page-aligned, and becomes `new_chunked_req`
with no output tokens reserved. Only one request can be mid-prefill at a time
(`has_chunked_req`). Between batches the scheduler keeps it in `chunked_req`,
outside both the waiting queue and the running batch. After each chunk runs,
`checkpoint_kv_cache` / `RadixCache.checkpoint` inserts the computed prefix
into the tree, frees duplicate slots, re-matches to adopt the tree's slots and
moves the request's lock to the new prefix end. On the next pass,
`add_chunked_req` is called **before** any waiting request, sizes the next
chunk from the remaining budget and memory, and when no room is left the
chunked request waits and closes the pass (`chunked_req_waits`).

**Rust mapping.**

* `SchedulerConfig::chunked_prefill_size: Option<usize>`; `None` keeps the
  old run-whole behaviour.
* `PrefillAdder` gains `rem_chunk_tokens`, `has_chunked` and `chunked_waits`.
  `add_one_req` cuts a too-long prompt to a page-aligned chunk;
  `add_chunked_req` returns a `NextChunk { len, is_last }`. A non-final chunk
  always stops before the prompt end, and the last chunk reserves the output
  budget.
* Locking a matched prefix now charges the tokens it takes out of the
  evictable pool against the KV budget, as SGLang adds `inc_lock_ref`'s delta.
* `Scheduler` holds `chunked: Option<RunningRequest>`. `get_next_batch`
  checkpoints it first, then resumes it ahead of the waiting queue.
* `PrefillBatch` now lists `PrefillEntry { rid, start, len, is_last_chunk }`
  so a model runner knows which prompt slice to compute.
* Tests cover splitting, page-aligned cuts, the one-chunked-request rule,
  sharing leftover budget, cache reuse of a half-prefilled prompt by another
  request, waiting when KV runs out, and a leak check over many rounds at
  page sizes 1 and 4.

Not ported: dynamic chunk sizing, `chunked_req_limit` from the planner,
Mamba/SWA grid alignment, exact chunk fill, pipeline-parallel chunk handling.

### Not ported yet

Retraction and `new_token_ratio` decay, decode batching,
priority scheduling and preemption, DFS-weight and the other rankers,
disaggregated prefill/decode, overlap scheduling, speculative decoding.

## 3. Suggested next steps

1. Retraction: when decode or a waiting chunked request runs out of KV
   memory, push running requests back to the queue (today a chunked request
   that runs out simply waits).
2. A decode loop: a `ScheduleBatch`-like struct that mixes prefill and decode
   and a `ModelRunner` trait the scheduler calls.
3. A first model runner on Candle (CPU first, then CUDA) to run a small model
   end to end, with the radix cache feeding real KV slots.
4. Benchmarks comparing the Rust radix cache with the Python one on
   shared-prefix workloads.
