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

### Eviction policies and namespaces

`evict` orders leaves by an `(i64, i64)` key that `EvictionPolicy` builds
from the node, the tuples `evict_policy.py` returns: `(0, last_access)` for
LRU, `(hit_count, last_access)` for LFU, the creation time for FIFO, the
negated times for MRU and FILO, `(priority, last_access)` for priority and
`(hit_count >= threshold, last_access)` for SLRU. Nodes record their
creation time and the highest request priority that inserted through them
(a split copies both), and the insert that creates a node counts as its
first hit, as in `_insert_helper`.

SGLang keys children by `(extra_key, first page)`, so requests with
different `extra_key`s never share a node. Here each namespace has its own
root node in the arena (created on first use, never evicted); lock walks
and path walks stop at any node without a parent. The engine combines
`extra_key` and `cache_salt` into one namespace string.

### Session references

With `--enable-session-radix-cache`, a finished request that carries a
session id registers the node its insert ended on as one of the session's
leaves, as SGLang's `UnifiedSessionRefTracker` does for the full-attention
component. The cache keeps, per session, the set of nodes on its leaves'
paths; each node counts the sessions that cover it (`session_refs`), and
`evict`'s key becomes `(session_refs, policy key)`, so unreferenced leaves
go first and then those with fewer sessions. A leaf below an earlier leaf
replaces it; one on another branch is added. References are not locks:
under pressure a referenced leaf is still evicted, and the session falls
back to its parent. A split copies the count and adds the new node to the
covering sessions. Closing a session releases its counts and leaves a
tombstone in the scheduler, so a turn that finishes after the close tags
nothing until the id is opened again.

### Hierarchical cache (host-memory tier)

SGLang's `HiRadixCache` keeps a second copy of evicted KV in a host pool
(`MHATokenToKVPoolHost`) and a `HiCacheController` moves pages between GPU
and host on CUDA streams. sglang-rs keeps the same split of planning and
copying, with the write-back policy:

* `RadixCache::evict_paths` reports, for each leaf it removes, the leaf's
  full key from the root (with its namespace) and the KV indices of the
  whole path. The scheduler's `HostTier` (`crates/scheduler/src/hicache.rs`)
  matches that key against its own radix tree over a host `KvPool`,
  allocates host slots only for the part the host lacks (evicting host
  entries if needed, with the matched host prefix locked), records a
  `KvCopy { ToHost, pairs }` and inserts the full key.
* Before admitting a request, `Scheduler::load_back` matches its prompt on
  the host. If the host holds more than the device, it allocates device
  slots for the difference (which may itself back up other entries),
  records a `KvCopy { ToDevice, pairs }`, inserts the longer prefix into
  the device tree and matches the request again, so the request sees the
  loaded tokens as cached.
* `Scheduler::take_kv_copies` hands the planned copies to the engine,
  which sends them to the runner as `RunnerMsg::CopyKv` before the next
  `Run`. The runner owns a host `sglang_model::KvPool` beside the device
  pool and copies K and V rows for every layer. The runner handles
  messages in order, so a copy reads slots before any later pass can
  overwrite them; this also holds with the overlap thread.

With `--hicache-storage-backend file` (SGLang's L3 `HiCacheFile`), a
third tier sits below the host:

* When a request finishes, `HostTier::store` plans a `KvTransfer::Store`
  for each full page of its committed tokens that is not on disk yet.
  The page key is SGLang's hash chain (`get_hash_str` with a page size):
  hex SHA-256 of the previous page's digest followed by the page's token
  ids as little-endian u32s. The file is
  `{dir}/{key}{suffix}.bin`, with the suffix
  `_{model}_0_1_{kv dtype}` (SGLang uses `_{model}_{tp_rank}_{tp_size}`;
  the dtype is added because pages hold raw stored bytes). The runner
  writes the page from the device pool to a temporary name and renames it
  into place, and skips files that exist, as SGLang does. The engine sends
  these writes at the end of every step, so they run even when no further
  pass follows; their slots stay in the radix cache until a later
  schedule evicts them, which comes after the write in the runner's queue.
* Before the host load-back, `HostTier::prefetch` matches the prompt on
  the host, counts the consecutive pages after that match whose files
  exist, and, when that reaches past the device match, allocates host
  slots, plans `KvTransfer::Load`s from the files and inserts the pages
  into the host tree. The load-back then brings them to the device.
* Page layout: per layer, the K rows of the page's slots, then its V
  rows, in the pool's stored dtype (raw f32, bf16 or FP8 bits). A file
  whose length does not match the model and dtype is refused with a
  message, and the request then runs on whatever the host slots held, so
  the suffix keeps different models and dtypes apart.
* The directory comes from `SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR`,
  else `file_storage_path` in `--hicache-storage-backend-extra-config`,
  else `/tmp/hicache`, in SGLang's order.

Differences from SGLang in the storage tier: prefetch always completes
before the request is admitted (SGLang's `wait_complete`; the
`best_effort` and `timeout` policies are accepted and behave the same),
reads and writes are synchronous on the runner thread, and namespaced
requests (`extra_key`, `cache_salt`, LoRA) seed the chain with
`sha256("sglang-rs-cache-namespace-v1" + namespace)` rather than SGLang's
`storage_namespace_seed`, so their keys differ from SGLang's (plain
requests have no seed in either, so their keys match). Mooncake, 3FS,
NIXL, AIBrix, EIC and the other backends need external services and are
refused.

Differences from SGLang: write-through policies, page-first host
layouts and decode-time host retraction are not ported, and the copies are plain
memory copies on the scheduler's critical path rather than asynchronous
streams. The default `--hicache-write-policy` is `write_back` here
because it is the only one ported (SGLang defaults to `write_through`).

### Not ported yet

The EAGLE bigram key view, the `tlru` and `state_cost` policies, KV
events, the hierarchical cache's network storage backends, SWA / Mamba hybrid trees.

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

* `SchedulePolicy` / `SchedulePlanner` with all nine SGLang policies: LPM,
  DFS-weight, HRRN, shortest-prefill-first, UniBoost, FCFS, LOF, random and
  routing-key, including the 128-request FCFS fallback (LPM and HRRN) and the
  32/32 in-queue check (using a second `RadixCache` as the throwaway tree, as
  SGLang does). Shortest-prefill-first and UniBoost pick which of the
  requests sharing an uncached prefix runs by their own rank (SGLang's
  `leader_key`). `calc_priority` takes a `RankContext` (processed prefill
  tokens, routing-key counts of running requests) and returns whether every
  request's prefix match is current, so the scheduler matches the rest.
* HRRN and shortest-prefill aging use the scheduler's processed-prefill-token
  count as their clock: each request records it when it enters the waiting
  queue (`arrival_processed_tokens`), and each prefill batch adds its extend
  tokens. UniBoost ranks by `arrival - ln(1/(1 - e^(-gamma alpha work)))/gamma`
  with a wall clock (`wait_entry_secs`), or the token clock when
  `uniboost_rank_invariant` is set.
* `RadixCache::dfs_weight_order` walks each namespace's tree depth first,
  heavier subtrees first, with ties broken by the child's first page so the
  order does not depend on hash order.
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

### Bounded LPM

LPM falls back to FCFS on a queue longer than 128 so ranking stays cheap.
SGLang's bounded LPM keeps cache-aware order in that case when it pays:
every 32 passes a gate looks at the first 64 requests, finds pairs that
share their first 4096 tokens in one namespace, and adds up the prefixes
whose intervening requests (their distinct tokens, counted along sorted
order) would push the prefix out of the KV pool. When that risk reaches
1.5x the pool, those 64 requests become a fixed batch: each pass ranks
them by LPM and admits only from them until they are gone, then the next
batch is picked. A member skipped for a temporary reason (the LoRA limit)
opens one fallback batch of the next 64. `bounded_lpm.rs` keeps the batch
by rid; `Scheduler::admit_bounded` runs the batch and the fallback, and
the rest of the queue keeps its order.

### Retraction and the new-token ratio

SGLang admits requests by reserving room for the tokens that running
requests will still generate. Reserving the full `max_new_tokens` wastes
memory, because most requests stop early, so it reserves
`min(remaining, 4096) * new_token_ratio`. The ratio starts at 0.7, drops by
`(0.7 - 0.7 * 0.14) / 600` after every decode step that fits, and resets to
0.7 when nothing is running. When the guess is too low, the next decode step
does not fit, and `retract_decode` sends requests back to the queue.

In sglang-rs:

- `SchedulerConfig::new_token_ratio` is `None` (reserve the whole budget, so
  decode never runs out) or `Some(NewTokenRatioConfig)` with SGLang's
  defaults. New requests always reserve `min(max_new_tokens, 4096)`.
- `Scheduler::prepare_decode` returns a `DecodeStep`: the requests to decode,
  the ones retracted, and any aborted. If the step needs more slots than
  `pool.available() + cache.evictable_size()`, it retracts in SGLang's order
  (fewest generated tokens first, then longest prompt) until it fits, always
  keeping one request, and aborts that one if even it cannot decode.
- A retracted request frees its own slots without caching them and unlocks
  its prefix, like `release_kv_cache(checkpoint=False)`. Its generated
  tokens are appended to its prompt, `max_new_tokens` shrinks by the same
  amount, and `origin_input_len` remembers where the prompt ended. When it is
  readmitted, the prefix that survived in the cache is reused and the rest is
  prefilled again. `RunningRequest::all_output_ids` returns every generated
  token across retractions.
- After a retraction the ratio becomes
  `min(1, (decoded + 20 * kept) / (sum of max_new_tokens + 1))` over the
  requests that stayed.
- `Scheduler::retract(rid)` is public, for preemption by priority later.

Tests cover full reservation never retracting, the ratio admitting a third
request that then has to step back, the victim order, a resumed request
keeping its cached prefix and its tokens, aborting a lone request that cannot
decode, ratio decay and reset, and a 20-request workload on a small pool that
retracts and still finishes every request with its exact budget and no leaks.

Not ported: KV backup to host on retraction (PD decode), beam groups,
`retraction_policy=priority` (comes with priority scheduling), evicting
the tree right after a retraction (sglang-rs evicts when it allocates).

### Forward batches, priority and preemption

`Scheduler::schedule` plans one forward pass, like SGLang's
`get_next_batch_to_run`: a prefill batch (`ForwardMode::Extend`) whenever
one can be admitted, otherwise a decode step (`ForwardMode::Decode`) built by
`prepare_decode`. With `enable_mixed_chunk` and chunked prefill, the running
requests' decode step rides along in the prefill batch (`ForwardMode::Mixed`):
the decode rows are settled first, and each one takes a token out of the KV
budget and out of the chunk budget, as SGLang's mixed chunk does. The model
runner reports one token for every decode row and for every prefill entry
whose `is_last_chunk` is set.

`max_running_requests` caps the running set, counting this pass's
admissions and the chunked request. `PriorityConfig` turns on priority
scheduling: the planner sorts by priority first (high values first unless
`low_values_first`), then by the policy; LPM ranks by prefix within a
priority. With preemption on, a request that hits the running cap or does not
fit in KV retracts running requests whose priority is worse by more than
`preemption_threshold` (10, as in SGLang), least urgent and most recent
first, until their reserved output tokens and own KV slots cover it. Nothing
is retracted unless enough victims exist. Preempted requests are retracted
the same way as under memory pressure and listed in
`PrefillBatch::preempted`. A request that finishes its last chunk joins the
running set only after admission, so it is never preempted in that pass.

`try_add_request` rejects a request whose prompt plus reserved output is
larger than the whole pool, which would otherwise wait forever.

Tests cover priority order in both directions, preemption by memory and by
the running cap, the threshold, preemption turned off, extend-then-decode
scheduling, the chunk budget in mixed mode, and an engine-style loop of 40
requests with priorities, chunking, mixed batches, a running cap and a small
pool that preempts and retracts and still finishes every request with its
exact budget and no leaks.

### Rows for the runner, overlap and speculative hooks

Decode slots are now allocated when a decode step is planned, as SGLang's
`prepare_for_decode` allocates `out_cache_loc`: a decode row's slot holds its
input token's KV, which the pass computes. `on_decode_token` only records the
sampled token. A request's `committed_kv_len` is its prompt plus every output
but the newest; `finish` caches exactly that and frees any slot past it.

Every `ForwardBatch` carries `extend_rows` and `decode_rows` with the tokens,
positions and full slot lists a runner needs, so the batch can cross to a
runner thread without borrowing the scheduler.

Overlap scheduling: `schedule` may be called again before the previous
pass's tokens are reported. A decode row whose input token is not known yet
gets `input: None`, SGLang's future token id; the runner takes it from the
previous pass's output. A request that finishes while a pass is in flight
frees that pass's slot in `finish`; because passes run in order on the
runner, a later pass that reuses the slot writes after it. Tokens reported
for a request that has since finished or been retracted come back as
`UnknownRequest` and are dropped. The engine loop that keeps one pass in
flight comes with the model runner.

Speculative decoding hooks: with `speculative_num_draft_tokens = k`, each
decode row takes `1 + k` slots, the memory check counts them, and
`on_verify(rid, accepted)` appends the accepted drafts and bonus token and
frees the rejected drafts' slots. Draft models (EAGLE, n-gram) come with the
model runner.

### Not ported yet

UniBoost's gamma-Ada controller, bounded LPM,
disaggregated prefill/decode, overlap scheduling, speculative decoding.

## 3. Tokenizer (`crates/tokenizer`)

- `Tokenizer` wraps the Hugging Face `tokenizers` crate, which is the Rust
  code behind `transformers` fast tokenizers, so a model's `tokenizer.json`
  loads unchanged.
- `IncrementalDetokenizer` ports SGLang's `DetokenizeState`: it starts with
  the last 5 prompt ids as context, decodes from a surrogate offset, and only
  emits the text past the read offset. A delta that ends in U+FFFD (half of a
  multi-byte character) is held back, and so is an unfinished word
  (`find_printable_text`). `finish` trims a matched stop string or stop
  token, or keeps it with `no_stop_trim`, as `trim_matched_stop` does.
- `StopStrings` finds the earliest stop string, searching only the tail that
  new text can affect, and reports how many trailing bytes could start a
  stop string so a streaming server can hold them back.
- `ChatTemplate` renders Hugging Face Jinja chat templates with `minijinja`
  plus Python string methods, `raise_exception` and `strftime_now`, and reads
  `chat_template`, `bos_token` and `eos_token` from `tokenizer_config.json`.
- Ergo's tokenizer is a SentencePiece `tokenizer.model`, which the
  `tokenizers` crate cannot load faithfully (its added-token matching would
  turn the text `<ctrl0>` into the CONTROL id, and its normalizer handles
  the precompiled character map by grapheme, not by SentencePiece's longest
  byte match). `sentencepiece.rs` ports SentencePiece 0.2.1 (the version
  SGLang pins) instead: a small protobuf reader for `ModelProto`, the
  normalizer (Darts double-array lookups in the precompiled map, user-defined
  symbols left alone, dummy prefix, collapsed whitespace), the optimized
  unigram Viterbi with its float/double score arithmetic and its user-defined
  bonus, BPE's merge agenda (highest score, then leftmost; frozen user-defined
  symbols; unused pieces re-segmented), byte fallback or merged unknown runs,
  and the decoder (invisible CONTROL pieces, the unknown surface, one leading
  `▁` dropped, each invalid byte of a byte run one U+FFFD). `Tokenizer` is an
  enum over the two; `ergo::ErgoTokenizer` adds SGLang's CONTROL protocol,
  special-id sets and no-BOS default. `ergo::chat` and `ergo::output` port
  `serving_ergo.py`'s encoder and token-id parser, with `ergo::pyjson`
  writing JSON as Python's `json.dumps` does (the payloads the model sees
  and the arguments it returns are compared as text).
- `testing::test_tokenizer` builds a small byte-level BPE in code, because
  this environment cannot download real tokenizers. Tests stream Korean,
  Chinese and accented text one byte token at a time and check that no delta
  splits a character.

## 4. Structured output (`crates/grammar`)

SGLang gives each constrained request a grammar object. Before sampling, the
grammar fills a vocabulary mask; after sampling, the engine feeds the token
back. `sglang-grammar` keeps that interface as the `Grammar` trait
(`accept_token`, `try_accept_tokens`, `rollback`, `is_terminated`,
`fill_vocab_mask`, `copy`, `jump_forward`) and `GrammarBackend`, which
compiles a `GrammarSpec` (regex, JSON schema, `json_object`, choice, EBNF,
structural tag) and caches the result, handing out copies.

- **Outlines backend (our own code).** The regex becomes an anchored
  byte-level dense DFA (`regex-automata`, `MatchKind::All`). The DFA reports
  a match one byte late, so a state can look alive only because the text
  before its last byte matched; we explore the reachable states once and
  keep only those that can still reach a match. A state's allowed tokens are
  found by walking a byte trie of the vocabulary, one DFA step per trie
  edge, and cached per state. EOS is allowed exactly where the text so far is
  a full match. Jump-forward follows states with a single live byte.
- **JSON schema to regex** ports outlines' `build_regex_from_schema`,
  including its whitespace rule (`[ ]?` by default). Properties come out in
  schema order; optional ones may be skipped, which is built as "pick the
  first property present, then each later one is required or optional".
  Recursive `$ref`s are expanded three levels; deeper branches can't be taken,
  so a recursive list is empty there.
- **llguidance backend** (Cargo feature `llguidance`, on by default) wraps
  Microsoft's Rust crate with the same EOS and rollback handling as SGLang's
  `GuidanceGrammar`. GBNF (`root ::= ...`) is translated to llguidance's
  Lark syntax. A legacy structural tag becomes
  `start: seg* TEXT?` where each `seg` is one lexeme "text with no trigger,
  then trigger k" followed by the rest of one of that trigger's tags
  (`begin` remainder, `%json` schema, `end`). Making the text and the
  trigger one lexeme matters: with separate lexemes the lexer keeps
  extending the free text through the trigger and can't back out.
  llguidance only allows the canonical tokenization of forced text, so a
  model has to emit tokens the way the tokenizer would.
- **Not ported:** the xgrammar backend (a C++ library), the reasoning-aware
  grammar wrapper (`reasoner_grammar_backend.py`, grammar starts after
  `</think>`), and batched mask kernels.

## 5. Sampling (`crates/sampling`)

`SamplingParams` has SGLang's field names and defaults, so a `/generate`
body deserializes as is; `normalize` turns temperature 0 into `top_k = 1`
and `top_k = -1` into "all", and `verify` has SGLang's range checks and
messages. Per step and per request: `apply_logit_bias`, then
`PenaltyState::apply` (frequency and presence subtract `f * count + p`
for generated tokens, repetition divides positive logits and multiplies
negative ones, `min_new_tokens` puts -inf on EOS and stop ids), then the
grammar mask, then `sample`. Greedy is argmax; otherwise the probabilities
at the request's temperature are sorted and cut by top-k, then top-p (a
token is dropped when the mass before it already exceeds `top_p`), then
min-p, and one token is drawn with a seeded SplitMix64. Logprobs come from
the temperature-scaled distribution before truncation.

Custom logit processors run after the grammar mask. SGLang ships pickled
Python callables (`CustomLogitProcessor.to_str()`); those cannot run here,
so `CustomLogitProcessor::from_spec` accepts the names of SGLang's
built-ins (`DisallowedTokensLogitsProcessor`, the thinking-budget
processors for GLM-4 MoE, Qwen3, DeepSeek-R1 and Inkling, and
`NoRepeatNGramLogitProcessor`, plus the always-allowed UOCR page guard),
as a class name, a dotted path or `{"name": ...}`, with their arguments
from `sampling_params.custom_params`. A JSON spec with a `callable` is
rejected with a clear error. As in SGLang the server needs
`--enable-custom-logit-processor`.

Text watermarking (`watermark.rs`) is SGLang's Aaronson-Gumbel scheme with
the same hash contract, so SGLang's detector reads text from this server
and `WatermarkDetector` here reads SGLang's. After truncation,
`sample_watermarked` replaces the draw with `argmax log(u[t]) / p[t]`,
where `u[t]` hashes the key, the last `context_window` tokens of the
request's history (prompt plus output) and `t`; `log(u)` uses the `log1p`
form above `2^31` as SGLang does. A context is forced once per request
(the rest sample normally), the budget is 4096 contexts, greedy rows and
rows above `max_probability` are left alone, and dual-key mode picks key
A or B with the per-context coin. The runner keeps one `Watermark` per
request; a rollback (n-gram verify, stop trimming) pops the contexts the
rolled-back tokens forced, so speculative and overlap runs give the same
tokens as plain decoding. `--watermark-config` (inline JSON or a file,
4096 bytes at most) and the per-request `watermark` object
(`enabled`, `key`, `context_window`) follow SGLang's validation table and
messages. Keys are redacted from `Debug` output and `/get_server_info`.
SynthID is not ported.

## 6. Model runner (`crates/model`)

SGLang's `ModelRunner` takes a `ForwardBatch` whose rows are ragged: every
row's new tokens are packed into one `[T, hidden]` tensor for the
projections and MLP, and attention reads each row's KV through
`req_to_token` slot numbers. `Llama::forward` takes the same shape:
`RowInput { tokens, start, kv_indices, logits }` per row, where
`kv_indices` covers positions `0..start + tokens.len()` (the radix-cache
prefix plus the new slots, exactly what the scheduler's extend and decode
rows carry). The pass writes the new K/V into `KvPool` at those slots and
then attends per row over the gathered slots with a causal mask offset by
`start`. Grouped-query attention repeats KV heads; rotary embedding is the
non-interleaved Hugging Face layout with precomputed cos/sin tables.
`Logits::{None, Last, All}` matches SGLang's choice between a non-final
prefill chunk, a normal step, and speculative verification or prompt
logprobs.

`--kv-cache-dtype` sets how the pool stores K and V (`KvDtype`): `auto`
(f32 here), `bf16`, `fp8_e4m3` or `fp8_e5m2`. Rows are rounded to the
store dtype when written and widened back to f32 when gathered, as
SGLang's `set_kv_buffer` casts into the pool's store dtype; the conversion
follows PyTorch's casts (round to nearest even, E4M3 turns values from 480
up into NaN, E5M2 overflows to infinity from 61440). Because attention
reads every position back from the pool, even inside the prefill that
wrote it, a prefix served from the radix cache or loaded back from the
host tier gives the same tokens as a fresh prefill with the same dtype
(`quantized_kv_cache_reuses_prefixes_and_host_copies_with_the_same_tokens`).
The host tier stores the same dtype and copies the stored bits. Not
ported: checkpoint `k_scale` / `v_scale` (scales are 1.0, SGLang's value
for a checkpoint without them), `mxfp8`, `nvfp4`, `fp4_mx_block16` and
`int8`, which need block scales and GPU kernels; draft-model and EAGLE
pools stay f32.

Weights load from Hugging Face names (`model.layers.N.self_attn.q_proj`
...) through Candle's `VarBuilder`, from memory-mapped safetensors in
`from_dir`; Qwen2's q/k/v biases and tied embeddings are handled.
`Llama::random` builds a seeded random model, because this environment
cannot download weights. Tests check that chunked prefill, decode steps
on scattered slots, prefix reuse across requests and mixed batches all
give the same logits as one full prefill (within 1e-4), and that a
safetensors save and load round trip gives the same model.

Other decoder families share the same loop. `ModelConfig::family()`
reads `architectures` and switches the parts that differ in Hugging
Face's code: Qwen3 and Gemma 3 normalize q and k per head before rope;
Gemma scales embeddings by sqrt(hidden), stores norm weights as w with
the layer computing (1 + w), uses GeLU-tanh and ties the LM head; Gemma 2
and 3 add norms after attention and after the MLP, scale attention by
`query_pre_attn_scalar`, and Gemma 2 soft-caps attention and final
logits. Sliding windows are per layer (`ModelConfig::layer_window`):
Mistral every layer, Qwen from `max_window_layers` up when
`use_sliding_window`, Gemma 2 every other layer, Gemma 3 all but every
sixth with a separate local rope table, or `layer_types` when the config
has it. A windowed layer still writes all KV; the mask limits what it
reads. Phi-3's fused `qkv_proj` and `gate_up_proj` are split at load.
MoE layers (Mixtral, Qwen2-MoE, Qwen3-MoE) route each token to the top-k
experts by softmax, optionally renormalize, and run each expert once on
its tokens with `index_select` / `index_add`; Qwen2-MoE adds a shared
expert scaled by sigmoid of its gate. `tools/reference/hf_forward.py` is
a separate NumPy implementation written from the Hugging Face modeling
files; `tests/data/` holds its logits for one seeded model per family,
and `families_match_the_reference_forward` checks full and chunked
prefill against them within 2e-3 (a broken window mask, softcap or MoE
renormalization moves them by 0.04 to 1.4).

`--enable-deterministic-inference` makes the output independent of
batching and chunking (SGLang does this with batch-invariant kernels).
Here `Llama::set_deterministic` runs every projection and the LM head one
row at a time, so a token's matmul never depends on how many rows share
the pass, and attention runs per query row over exactly its causal prefix
(no mask over a wider block). A test checks that a request gives bitwise
the same logprobs alone and in a batch of four with chunk size 3; without
the flag the results differ in the last digits. It is several times
slower.

LoRA (`lora.rs`) reads PEFT adapters into `LoraAdapter`: for each layer
and projection a pair `A^T [in, r]`, `B^T [r, out]` and a scale
(`alpha / r`, or `alpha / sqrt(r)` with rsLoRA). Phi-3's fused
`qkv_proj` and `gate_up_proj` adapters are split by rows of B. The model
keeps adapters in slots; `forward_lora` takes one optional slot per row,
groups consecutive rows with the same adapter into spans and adds
`scale * (x A^T) B^T` to that span's projection output, so base rows and
rows of several adapters share one batch (SGLang does the same with
segmented GEMM kernels). A test checks every family against weights with
`W + scale * B A` merged in, alone and in mixed batches. MoE expert layers
take no MLP LoRA; such an adapter is refused.

Ergo (`ergo.rs`, a child module of `llama.rs` so it can build the same
`Layer`s) fits the shared decoder with a few per-layer fields: no rotary on
global layers, a per-layer score scale, and `blend`, the two per-channel
coefficient pairs that replace `h + branch` with `bc * branch + rc * h`
(SGLang computes them once at load from each `ErgoResidual.scale`, and so
does this port). Its MLPs carry their own activation (gated SiLU, or ReLU²
for the dense blocks of MoE models and every expert), and its MoE block
RMS-norms each expert's output with that expert's scale before the
weighted sum (`ExpertNorms`). Weights are not under Hugging Face names, so
`load_ergo` reads SGLang's checkpoint names and layouts directly, with its
loader's errors, and `random` builds a seeded checkpoint in that same form,
which is what the PyTorch reference reads.

The attention here is plain matmul on f32 and gathers KV on the host; it
is the reference path, not a fast one. FlashInfer-style paged kernels and
CUDA graphs need a GPU. The `cuda` feature only switches Candle's backend.

## 6b. Vision-language models (`crates/multimodal`, `crates/model/src/vision.rs`)

### What SGLang does

For Qwen2-VL and Qwen2.5-VL, the tokenizer manager's multimodal processor
(`multimodal/processors/qwen_vl.py`, wrapping the Hugging Face processor)
loads each image and video (`multimodal/media_io.py`), runs the image and
video processors, expands every `<|vision_start|><|image_pad|><|vision_end|>`
and `<|video_pad|>` placeholder to the item's token count, records each
item's token offsets, computes the M-RoPE positions (`get_rope_index`) and
identifies each item by a hash of its features. The scheduler replaces the image tokens with pad values derived
from that hash (`pad_input_ids`, `MultimodalDataItem.pad_values`), so the
radix cache, which keys on token ids, never shares a prefix across
different images. In the forward pass `general_mm_embed_routine` runs the
vision encoder for the items the chunk covers (with an embedding cache),
writes the embeddings over the placeholder positions, and the rotary
embedding takes `[3, T]` positions (`MRotaryEmbedding`).

### Rust mapping

| SGLang | sglang-rs |
|---|---|
| `get_image_bytes`, `load_image`, `download_remote_media`, `configure_media_url_security` | `sglang_multimodal::{media_bytes, load_image_with, MediaPolicy}`: `data:` URLs, http(s) URLs, files, base64 (`load.rs`) |
| `load_video` | `load_video_frames`: a list of frame sources, or an animated GIF |
| `Qwen2VLImageProcessor` (`transformers`, slow path) | `Qwen2VlImageProcessor`, with Pillow's `convert("RGB")` and bicubic `resize` ported (`pil.rs`) |
| `Qwen2VLVideoProcessor` (`transformers`, torchvision) | `Qwen2VlVideoProcessor`, with PyTorch's uint8 antialiased bicubic ported (`pil.rs`) |
| `MultimodalDataItem` (`modality`, `hash`, `pad_values`, `offsets`) | `MediaItem` (`modality`, `identity`: SHA-256 of modality, grid and pixel values; `pad_values()`) and `MultimodalInputs` (items in prompt order and their token ranges) |
| `pad_mm_tokens` / `build_padded_input_ids` | `MultimodalInputs::pad_input_ids`; the engine gives the scheduler the padded ids |
| `media_kv_namespace_identities` | `MultimodalInputs::cache_namespace`, joined to the request's radix namespace |
| `get_rope_index` (images and videos) | `mrope_positions_media` |
| `general_mm_embed_routine`, `embed_mm_inputs` | the runner's per-request `MmState` and `RowMm` runs; `Llama::forward_mm` writes them over the token embeddings |
| `forward_batch.mm_input_embeds` / `mrope_positions` in EAGLE draft extends | `EagleDraft::propose_with` / `propose_tree_with` with `DraftMedia`; `Llama::forward_eagle_mm` |
| `MRotaryEmbedding` | `Llama::mrope_cos_sin`: per section, the existing cos/sin table indexed by that axis's positions |
| `Qwen2VisionTransformer`, `Qwen2_5_VisionTransformer` | `VisionTower` (`vision.rs`) |

**Image processor.** Pillow resamples 8-bit images in fixed point: per
axis, bicubic weights (a = -0.5, support scaled by the downscale factor)
normalized and rounded to 22 fractional bits, a horizontal pass rounded and
clipped to 8 bits, then a vertical pass over that. `pil.rs` follows
`libImaging/Resample.c` step for step, and the rescale (float64 times
1/255, then float32) and normalize (float32, the CLIP mean and std rounded
from Python floats) are the same operations numpy runs, so `pixel_values`
come out bit for bit. `smart_resize` uses Python's round-half-even. PNG
decoding is exact; JPEG decoders differ (the `image` crate's zune-jpeg
against Pillow's libjpeg-turbo), within 3 levels on the fixture.
`transformers`' fast processor (torchvision, which SGLang can use) resizes
in float and differs from the slow one by up to 0.015 in `pixel_values`;
this port follows the slow one.

**Pad values.** SGLang's token ids are int64 and each of the four sentinels
per image keeps 62 bits of a SHA-256 of the image's identity. sglang-rs's
token ids are `u32`, so each sentinel here is `1_000_000 + x mod (2^32 -
1_000_000)` for 32 bits of the digest; four per image give about 128 bits
once the image's span holds a whole cycle. Spans shorter than the cycle
(possible with a small `min_pixels`) are not bound by their tokens; as in
SGLang, the identities of the images up to the last such one go into the
request's cache namespace, so requests with other images share nothing
with it. Image tokens stay real ids everywhere else (the detokenizer,
penalties, n-gram history, prompt logprobs); the runner swaps the pad
values in a row back for the request's real ids before the embedding
lookup.

**Media sources.** `media_bytes` takes what SGLang's `get_image_bytes`
takes: a `data:` URL, an http(s) URL, a `file://` URL or path, else base64.
Downloads follow `open_remote_media` with a blocking `ureq` client (rustls
on *ring*: aws-lc's C build is too heavy here): one deadline covers the
redirects and the body (`media_url_timeout`: the flag, else
`REQUEST_TIMEOUT`, else 3 s for an image and 10 s for a video), redirects
(at most five) are followed by hand so each target is checked again, the
declared and the received size are capped, `Accept-Encoding: identity` is
sent, and 4xx/5xx answers are errors. Without `--allow-private-media-hosts`
a host is refused when any address it resolves to is private, loopback,
link-local or reserved (SGLang's `media_networks.json`, IPv4-mapped IPv6
read as IPv4); the check runs in ureq's resolver, on the addresses the
connection then uses, which is what SGLang's pinned connections do against
DNS rebinding. `--allowed-media-domains` limits hosts to the list (and those
may be private) and turns local files off. The server loads a request's
media on a blocking thread (`spawn_blocking`), not the async handler.
Sources differ from SGLang's in two ways: any existing path is read as a
file, where SGLang reads only absolute ones, and EXIF orientation is not
applied.

**Videos.** SGLang's `load_video` decodes a video file with torchcodec or
decord, samples frames (`smart_nframes`: 2 fps, 4 to 768 frames, an even
count) and resizes them with torchvision's bilinear to its own pixel budget
(`preprocess_video_sync`), then hands them to `Qwen2VLVideoProcessor`; a list
of frames skips the decoding, the sampling and that resize and goes to the
processor as it is. sglang-rs has no video decoder (ffmpeg would be the
only practical one), so it takes the list-of-frames path: a video is a list
of frame sources, each loaded as an image (the frames must share a size),
or an animated GIF, whose frames the `image` crate composites (all of them:
there is no frame rate to sample by). The processor resizes each frame to
`smart_resize` of its size with the video bounds and torchvision's
antialiased bicubic, which on uint8 frames runs PyTorch's separable fixed
point kernel: the weights of each axis are Pillow's (same support, bounds
and normalization, but ATen writes the filter's outer piece as
`((A x - 5A) x + 8A) x - 4A`) rounded to int16 with as many fractional bits
as the axis's largest weight allows, each pass rounded and clipped to 8
bits. Rescale and normalize are fused as `transformers` fuses them
(`(x - 255 mean) / (255 std)` in float32), the last frame is repeated to
fill the last temporal patch, and two frames make a temporal patch. A
video's temporal patches go through the tower as frames (attention within
each; Qwen2.5-VL's windows per frame). M-RoPE gives a video's tokens the
temporal patch index (Qwen2-VL) or `t * second_per_grid_t *
tokens_per_second` in float32, truncated (Qwen2.5-VL, as SGLang;
`transformers` 4.57 casts `second_per_grid_t` to an integer first, which
agrees for whole seconds), with `second_per_grid_t = temporal_patch_size /
2`, what the processor gives at its default 2 fps. A video is identified
(and padded) like an image, with the modality in its hash.

**Positions and chunking.** The engine expands the placeholders and
computes each prompt token's `[t, h, w]` position and the delta (`max + 1 -
len`) at admission. A row covering positions `s..e` gets
`positions[p]` for prompt tokens and `p + delta` on all three axes for
anything after the prompt (decode, verify, and output tokens re-prefilled
after a retraction). Text-only rows of a vision-language model pass no
positions: the same position on all three axes is the ordinary rotary
embedding. Each image is encoded the first time a row reaches any of its
tokens, and kept until the request is freed, so a row that starts inside an image (a
chunk boundary, or a prefix-cache hit that ends there because part of the
image's tokens were evicted) takes the embedding rows it needs. N-gram
speculation works (its rows are ordinary rows); so does EAGLE (below);
standalone draft models would need the images too, and are refused with
images and videos.

**EAGLE.** In SGLang the target stores its input embeddings
(`mm_input_embeds`) when speculation is on; the draft extend shifts them
one position, as it shifts the token ids, and embeds the last position's
token itself. `LlamaForCausalLMEagle3` reads them, and its M-RoPE positions
when its own config has an `mrope_section`; `LlamaForCausalLMEagle` and
`Qwen2ForCausalLMEagle` read neither and embed the token ids, which at image
positions are the placeholder token by then. sglang-rs does the same: the
runner hands each request's `MmState` to the head as `DraftMedia`; an
EAGLE3 head's fed row at position `p` (token `p + 1`) takes the target's
embedding of that token when it is an image or video token, and the
head's rows take `position(p)` (the prompt's M-RoPE position, or `p +
delta`) when it uses M-RoPE. An item a prefix hit kept from the target is
encoded for the head. The target's verify rows take M-RoPE positions too,
tree tokens at their depth. Two differences remain: SGLang feeds the head
per prefill chunk and embeds the next chunk's first token id at a chunk's
last position, while sglang-rs feeds the head when it next drafts, with the
target's embedding there (they differ only inside an image or video).

**Vision towers.** The checkpoint's Conv3d has kernel equal to stride, so it
is a linear layer over the flattened `[3, 2, 14, 14]` patch. The 2-D rotary
embedding gives each head's first half the patch row's frequencies and the
second half its column's, which is Candle's non-interleaved `rope` with a
`[n, head_dim / 2]` table. Qwen2-VL's blocks attend within each image
(`cu_seqlens`); Qwen2.5-VL's reorder merge units into windows of
`window_size` pixels (`get_window_index`; trailing empty windows vanish as
`unique_consecutive` drops them) and attend per window except in
`fullatt_block_indexes`, and the merger output is put back in order
(`argsort(window_index)`).

Checked against `transformers` (`tools/reference/qwen2_vl_processor.py`,
`qwen2_vl_video_processor.py`, `qwen2_vl_forward.py`): image and video
processor output bit for bit, positions exactly, image and video
embeddings, logits and greedy log-probabilities within 1e-5; and, through
the engine, the model's own greedy tokens with chunked prefill, mixed
chunks, overlap and EAGLE / EAGLE3 speculation, and the prefix cache with
equal, different and one-token images. No released checkpoint was run.

### Not ported

Video files and frame sampling from a container (no video decoder; see
above), per-request `fps` and video kwargs, EXIF orientation, SGLang's
`--allowed-local-media-paths` and its refusal of proxies, other
vision-language families (Qwen3-VL's deepstack and interleaved M-RoPE,
LLaVA, Gemma 3 and Llama 4 vision, InternVL, ...), audio, precomputed
embeddings as input, the cross-request embedding cache, images and videos
in sessions and with standalone draft models, encoder disaggregation and
the GPU vision kernels. Media of one request load one after another
(SGLang's I/O workers load them in parallel).

## 7. Engine loop (`crates/engine`)

`Engine::step` is one turn of SGLang's event loop: `Scheduler::schedule`
plans a pass, the runner computes it and samples, and the results are
reported back (`on_decode_token`, or `on_verify` for speculative rows),
detokenized and checked for stops. The split follows SGLang's processes:
the runner (SGLang's `TpModelWorker`) owns the model, the KV memory and
every request's sampling state (logit bias, penalty counts, grammar matcher,
RNG, n-gram history), and the engine side owns the scheduler, the
incremental detokenizers and the finish checks.

Overlap scheduling (`EngineConfig::overlap`) moves the runner to its own
thread. Each step launches the next pass and then waits for the previous
one, so scheduling and detokenizing overlap the forward pass, as in
`event_loop_overlap`. Decode rows planned before their input is known
carry no token and the runner fills in the last token it sampled for that
request. Finish checks run one step late, so a finished request may get one
wasted pass, as in SGLang. A request retracted while a pass holding a token
for it is in flight drops that token, and the runner rolls it back out of
the grammar and penalty state, because the request resamples that position
after it is re-prefilled.

N-gram speculative decoding (`EngineConfig::speculative`) proposes up to
`k` tokens by looking up the sequence's last 1..4 tokens earlier in the
same sequence (prompt lookup). The scheduler gives each decode row `1 + k`
slots; the runner computes the input and drafts in one row with
`Logits::All`, then samples position by position and accepts a draft while
the sampled token equals it. For greedy decoding that is exact; for
sampling it is rejection sampling against a one-token draft distribution,
so the output distribution is unchanged. The accepted drafts and the bonus
token go to `on_verify`, which frees the rejected drafts' slots. It is not
combined with overlap.

Draft-model speculation (`Engine::with_draft_model`, SGLang's
`STANDALONE`) swaps the n-gram lookup for a second, smaller model with the
same vocabulary; verification and the accept rule are unchanged. The draft
model lives in the runner with its own KV pool and a free list of slots.
For each request it remembers which tokens its slots hold. Before a step it
keeps the longest common prefix of those tokens and the request's history
(prompt plus accepted outputs), feeds the rest as one extend row, then
feeds its own greedy tokens one decode round at a time, all verify rows of
the pass batched together. A request whose slots cannot grow gets no drafts
that step and decodes normally. Slots return to the free list when the
request is freed.

EAGLE (`crates/engine/src/eagle.rs`, SGLang's `EAGLE`) uses the same hooks with a head that drafts
from the target's hidden states. `Llama` gains an `eagle_fc` and
`forward_eagle`: the input is `fc(cat(embedding, hidden))`, layer 0 has no
input norm and there is no final norm, as in SGLang's `llama_eagle.py`;
the head shares the target's embedding and LM head, as SGLang's EAGLE
worker does. When an EAGLE head is loaded the runner calls
`forward_with_hidden` for the target and records, per request, the final
hidden state of every position whose token is settled (all prefill
tokens; in a verify row the last token and the accepted drafts). The
head's position `i` reads the token at `i + 1` and the target's hidden
state at `i`. Before a step it keeps the positions whose input tokens still
match the history, feeds the rest in one extend row, then runs one
decode round per draft on its own output hidden state. Positions skipped
by a prefix-cache hit have no hidden state and read zeros; this only
lowers acceptance.

With `--speculative-eagle-topk k > 1` the head drafts a token tree, as
SGLang's `draft_forward` does: the root's `k` likeliest tokens start `k`
branches; each of the `--speculative-num-steps - 1` later steps feeds
every branch (its KV chain is the request's head slots plus scratch slots
for its fed ancestors, so no tree mask is needed in the head), scores
the `k * k` children by the product of the probabilities on their path
and keeps the `k` best as branches; the tree is the
`--speculative-num-draft-tokens - 1` best candidates in drafting order
(`Growth` in `eagle.rs`, SGLang's `select_top_k_tokens` and
`organize_draft_results`). Verification runs the tree as one row:
`RowInput::tree` gives each token's parent, the token sits at the row's
start plus its depth, and the attention mask lets it see the cached
positions and its ancestors (SGLang's tree mask). The runner walks from
the root, sampling at each node and moving to the child holding the
sampled token (`verify_tree_greedy`; for sampling the same draw-and-match
as linear drafts), then moves the accepted tokens' KV rows to the slots
the scheduler expects them in (`KvPool::move_rows`,
`move_accept_tokens_to_target_kvcache`) and records their hidden states
for the head. Tree verification is not batch-invariant and is refused
with deterministic inference.

EAGLE3 heads (`*ForCausalLMEagle3`, SGLang's `llama_eagle3.py`) read
other target states: the engine calls `Llama::set_aux_capture` on the
target with the head's capture layers, and the target's
`forward_with_hidden` then returns, per position, the residual stream
entering each of those layers side by side (SGLang captures the input of
layer `id + 1` for each `eagle_aux_hidden_state_layer_ids` entry). The
head's `forward_eagle` takes either such rows (first step: optional
norms, then `fc`) or rows of its own output width (later steps), runs
its one layer on `cat(input_layernorm(embed), hidden_norm(hidden))` with
`hidden` as the residual, takes logits from `norm` of the result and
hands back the un-normed residual. Its LM head covers its own vocabulary;
`draft_token` maps an index to the target token (`d + d2t[d]`), and the
draft code maps every proposed token before feeding or verifying it.
EagleDraft keeps two widths: the recorded target states and the head's
output. Checked against
an independent NumPy forward of the head (`tools/reference/hf_forward.py`)
and, end to end, for unchanged greedy tokens with chunked prefill and a
cached prefix; tree drafts also for unchanged greedy tokens over a
6-token vocabulary (where the random head's trees are often accepted, so
off-chain tokens get accepted and their KV moved), tree attention against
running each root-to-token path alone, and the tree shape against
SGLang's own selection code on random distributions
(`parity/eagle_tree.py`). Requests with images and videos take the path
of section 6b: the head reads the target's input embeddings and M-RoPE
positions where SGLang's does. No trained EAGLE checkpoint could be
downloaded here, so acceptance rates on real heads are not measured.

Text: each token goes through `IncrementalDetokenizer::step`; stop strings
are searched in the new text plus the longest stop's length before it, and
streamed text holds back any tail that could begin a stop string, so a
stop string never reaches the client. A stop token is trimmed unless
`no_stop_trim`. Tests check that overlap, chunked prefill, mixed chunks,
speculation and retraction under a small KV pool all give the same greedy
tokens as the plain loop, and that seeded sampling is reproducible.

Found while building it: the scheduler matched the whole prompt against
the prefix cache, so a prompt that was entirely cached had nothing left to
compute and no logits for its first token. It now matches all but the last
token, as SGLang's `adjust_max_prefix_ids` does.

### Stop regex

`stop_regex` uses Rust's `regex`, which runs in linear time, so SGLang's
admission checks against catastrophic backtracking (`stop_regex.py`) are not
needed; look-around and backreferences are refused instead. The engine
searches the whole output text after each token. Two deliberate differences
from SGLang: the match is trimmed from the text like a stop string (SGLang's
detokenizer searches for the pattern's source text, so it only trims literal
patterns), and streaming holds back up to 64 bytes that a lazy DFA says could
still grow into a match, so streamed text never shows a match that is later
cut.

### Prompt logprobs

`logprob_start_len` (SGLang's name; -1 means none) asks for the logprob of
each prompt token from that position on. As in SGLang, the request's radix
prefix match is capped at that position (`Request::with_max_prefix_len`),
so the tokens to score are always recomputed and never served from the
cache. Each extend row the scheduler builds for the request (one per chunk
of a chunked prefill) carries a `ScorePlan` for the positions it covers;
the runner asks the model for `Logits::All` on that row and scores the
next prompt token at each position with a temperature-1 log-softmax plus
top-k. The engine stitches the chunks together and sends the whole list
with the request's first output. The first entry has no logprob, as in
SGLang. A retracted request is re-prefilled, but entries already scored
are kept. `/generate` returns `input_token_logprobs` and
`input_top_logprobs`; `/v1/completions` with `echo` and `logprobs` puts the
prompt tokens in front of the generated ones, with text offsets from 0.

### Embeddings

An embedding request is a `GenerateRequest` with `embed: Some(pooling)`.
It goes through the same scheduler as generation, so it is batched,
chunked and retracted like any prompt, with a length limit of one token
that it never uses. Its extend rows run without sampling and ask the model
for hidden states instead of logits (`Logits::HiddenAll` or `HiddenLast`:
the rows after the final RMSNorm, before the LM head). The engine pools
them per request: `Last` takes the last prompt position from the final
chunk, `Cls` the first position, and `Mean` sums every position once
(positions recomputed after a retraction are not counted again) and
divides at the end. `Mean` and `Cls` cap the prefix match at 0, since a
cached position has no hidden state; `Last` can use the cache, because the
last prompt token is always recomputed. When the final chunk's result
arrives the request finishes with `RequestOutput::embedding` and its
prompt enters the radix cache; with overlap, a decode row the scheduler
already planned for it is dropped. The server cuts the vector to
`dimensions` if given, L2-normalizes it as SGLang's `Pooler` does, and
encodes it as floats or base64 (little-endian f32). SGLang picks the
pooling from the model class; here `--embedding-pooling` sets it.

### LoRA

`LoraRegistry` mirrors SGLang's `LoRARegistry`: names map to model slots
and ids, `--max-loaded-loras` and `--max-lora-rank` are checked on load,
and a request holds a reference to its adapter. Unloading an adapter that
running requests use only removes the name; its slot is cleared when the
last of them finishes, aborts or is retracted away. The adapter id is
added to the request's radix-cache namespace, so a prefix computed with one
adapter is never reused with another or with the base model. The
scheduler's `max_loras_per_batch` skips a waiting request whose adapter
would make one adapter too many in the running batch (the base model
counts as one), as SGLang's prefill admission does.

## 7b. Tool calls (`crates/function-call`)

SGLang has one detector class per model markup, each a hand-written
streaming state machine on top of `BaseFormatDetector` and a partial JSON
parser. Here a format is a pure function: `Format::find_start` says where
the tool-call section begins (or how much text to hold back because it
could still become a marker), and `Format::parse` turns the section seen
so far into a snapshot of calls, each with its name once whole and the
argument JSON so far. `ToolCallParser` diffs successive snapshots into
OpenAI's deltas: a call's first delta carries its name, later ones the new
argument text. This works as long as each call's argument text only grows,
which the formats keep: JSON arguments are passed through raw (a small
scanner finds where values end without parsing them), and the XML formats
(GLM, Qwen3-Coder and the others below) add a `"key": value` pair only once its closing tag
arrives and close the object when the call ends. XML values are typed by the
tool's schema as in SGLang (`string` stays a string, other types are parsed
as JSON, `null` is null), and Pythonic arguments are read by a small parser
for Python literals. Two differences: argument text is the model's own
JSON, not re-serialized with `json.dumps` spacing, and Hermes calls end at
the end of their JSON object, so `</tool_call>` may appear inside an
argument string. Calls to tools the request did not declare are dropped.

Most of the other markups are two shapes with different tags, so they are
two configurable types in `extra.rs` rather than one type each.
`Invoke` covers `<invoke name="f"><parameter name="k">v</parameter>`
calls (DeepSeek V3.2/V4/V4.1 DSML, GigaChat 3.5/4 GCML, MiniMax M2, ERNIE
5.5, dots, Step 3, MiniCPM 5), and `KeyValue` covers `NAME<key>k</key>
<value>v</value>` blocks (GLM-4.7, IQuest Q1, Poolside, Spark 2.5,
Hunyuan, K2 Horizon, Xing 4.0). Each instance picks how argument text is
typed, since the detectors differ there (DSML's `string="true"`, MiniMax's
`yes`/`on` booleans, GLM-4.7 unquoting JSON strings, IQuest keeping them
raw, Spark's compact JSON). Gemma 4's `key:<|"|>v<|"|>` objects, Kimi K3's
`<|open|>argument ...<|sep|>` tags and MiniMax M3's namespaced nested
elements have their own small readers and send their arguments once the
call is whole. Formats that differ from an existing one only in recovery
from malformed output share its type (Qwen 4, Step 3.5, Step 5, Nanbeige,
MiMo and Granite use Qwen3-Coder's; Ling 3 uses GLM's; Trinity uses
Hermes'). Content around the calls is the text before the first marker;
SGLang's per-model clean-ups of that text (GigaChat's `<|message_sep|>`,
Trinity's `<think>` tags, Step 3's text after the section) are not ported.
Not ported at all: `gpt-oss`, `muse` and `beam` (Harmony-style channels),
`inkling` / `inkling2` (control-token headers) and `response_template` (a
template-driven engine). `ergo` is not a text format: an Ergo model's calls
are read from token ids by the server's Ergo path (section 8).

The chat endpoint follows `serving_chat.py`: `tool_choice` `"none"` keeps
the tools out of the template; `"auto"` (the default when tools are given)
parses the model's markup if `--tool-call-parser` is set, with special
tokens kept in the text because many markers are special tokens;
`"required"` or a named function constrains the output to a JSON array of
`{"name", "parameters"}` objects (SGLang's `get_json_schema_constraint`,
plus `additionalProperties: false` so a weak model cannot wander off after
the arguments) and parses that array, so it works without a parser. A
finish by stop becomes `"tool_calls"` when there are calls, and Kimi K2
gets its `functions.NAME:INDEX` call ids.

## 7c. Reasoning (`crates/reasoning`)

SGLang's `reasoning_parser.py` has a base detector and about forty
subclasses. Most subclasses change only the markers, the tool-call marker
that also ends the block, and whether the block is open from the start
("forced"). So the port has one detector, `ReasoningParser`, configured by a
`Spec` (markers, label, tool marker, `Force`, the default reasoning mode
and `force_nonempty_content`), and a `Kind` adds the few rules a format
needs on top: Step5 and GigaChat 4 never reopen a prefilled block, Qwen4
treats only `</think>` as markup, MiniMax-M3 drops a stray leading end
marker, Granite trims the newlines before the answer, Cohere unwraps its
`<|START_TEXT|>` block and passes `<|START_ACTION|>` through to the
tool-call parser. The channel formats have their own modules with their
own streaming state: Apertus (`<|inner_prefix|>` blocks with tool calls
inside), Kimi K3 (XTML `think`/`response`/`tools` channels, with the
skipped-think replay), Inkling (typed content blocks) and Muse
(`to=self`/`to=user` recipient channels). K2 Horizon picks its markers by
`reasoning_effort` (`Spec::for_effort`). `response_template` grammars
(`template.rs`, also Beam's built-in one) port the HuggingFace
`ResponseParser`'s region scan; the `regex` module's partial matching,
which holds back a delimiter that may still be growing, is an anchored
`regex-automata` DFA with every match kept, walked until it dies. Only the
reasoning split is ported, not region values (tool calls are parsed by the
tool-call parser), and patterns use Rust regex syntax, so look-around is
refused. `gpt-oss` (Harmony) is not ported. The streaming code follows the
base class line by line:
a chunk that could still become a marker is held, the start marker is
stripped once, the reasoning tail that could be the start of the end or
tool marker is held back, and `finish` flushes what is left (as the answer
under `force_nonempty_content`). A test streams every format's cases in
chunks of every size and checks the result equals the one-shot parse.

Whether a request starts inside the block is SGLang's `force_reasoning`:
the template forcing it, or the parser's default mode read from
`chat_template_kwargs` (`enable_thinking`, `thinking`, `thinking_mode`) or
`reasoning_effort`. SGLang works out the template part from the
template's source; here the rendered prompt is read instead: a prompt that
ends with the start marker opens the block, and one that ends with a
closed block (thinking off) does not. `chat_template_kwargs` are also
passed to the template, so `enable_thinking` changes the prompt as it does
in SGLang. In a chat response the reasoning goes to `reasoning_content`
(the message field, or `delta.reasoning_content` chunks) and only the
answer goes on to the tool-call parser.

## 8. HTTP server (`crates/server`)

SGLang's `http_server.py` hands requests to the `TokenizerManager`, which
talks to the scheduler process over ZMQ. Here the engine runs on one
thread (`worker.rs`, `EngineHandle`): it blocks when idle, takes new
requests from a channel, steps, and sends each output to the request's
channel. Axum handlers on a Tokio runtime submit `GenerateRequest`s and
read those channels. A handler whose client goes away drops its receiver,
and the engine thread aborts the request on its next step, as SGLang does
on disconnect.

* `/v1/completions` and `/v1/chat/completions` follow
  `serving_completions.py` and `serving_chat.py`: OpenAI fields map to
  `SamplingParams` (`openai_params`), SGLang's extras (`top_k`, `min_p`,
  `regex`, `json_schema`, `ebnf`, `ignore_eos`, ...) are accepted on the same
  body, `response_format` becomes a grammar constraint, and `n` becomes `n`
  requests with seeds `seed + i`. Usage counts each prompt once.
* `/generate` takes SGLang's `GenerateReqInput` (text or ids, single or
  batch, `sampling_params` in SGLang's JSON) and returns `text`,
  `output_ids` and `meta_info` with SGLang's `finish_reason` shape.
* `/v1/embeddings` follows `serving_embedding.py` (`input` as a string,
  strings, ids or id lists; `encoding_format`; `dimensions`), and `/encode`
  takes `EmbeddingReqInput` and returns `embedding` and `meta_info`.
* `/v1/score` follows `score_request`: each query and item pair (text
  joined then tokenized, or token ids concatenated; `item_first` swaps
  them) runs as a one-token greedy request with `token_ids_logprob` set to
  its labels. The runner reads those ids from the same log-softmax that
  the sampled token's logprob comes from, after bias, penalties and the
  grammar mask, where SGLang reads them from the logits of a zero-token
  request; with no penalties the two are the same. Scores are `exp(lp)`,
  or a softmax over the labels at `temperature`.
* `/v1/rerank` takes the decoder path of `serving_rerank.py` when the chat
  template says the answer can only be "yes" or "no": it renders the
  template in a plain Jinja environment (no block trimming, no special
  tokens, as SGLang's sandboxed one) with the query and document as two
  messages, by `query`/`document` role when the template compares roles
  with those names and as `user` otherwise (SGLang parses the template to
  decide this; here the source text is searched), adds `instruct`, scores
  the yes and no tokens and sorts. Without such a template, a
  sequence-classification model takes the cross-encoder path: each
  (query, document) pair goes through the tokenizer's pair encoding and
  scores by the head's first output.
* Classification and reward models (`*ForSequenceClassification`,
  `Qwen2ForRewardModel`, `Qwen3ForRewardModel`) load as the causal model
  they are built on, with the LM head replaced by the score head (a
  bias-free linear layer, or linear-ReLU-linear for the reward models).
  The head runs inside the forward pass on the hidden states a row asks
  for, so an embedding request returns scores; the engine pools them from
  the last token whatever pooling was asked (SGLang's `Pooler(LAST)`) and
  refuses generation. The server skips L2 normalization for them and
  serves `/v1/classify` (`classify.rs`): softmax, or sigmoid for
  `multi_label_classification`, the argmax's `id2label` name, and
  SGLang's validation messages.
* `--enable-metrics` serves Prometheus text at `/metrics` (`metrics.rs`).
  The engine thread records each request's arrival and outputs, so time to
  first token, inter-token latency (an output carrying several tokens counts
  as that many equal gaps) and end-to-end latency are measured where SGLang's
  tokenizer manager measures them, with its histogram buckets. After every
  step, before outputs are sent, it also records the engine's load (running
  and queued requests, KV slots held by requests) and counters; generation
  throughput is averaged over the last five seconds. Series carry
  `model_name` and `engine_type="unified"` as in SGLang.
* Streaming is server-sent events ending in `data: [DONE]`. Text never shows
  a partial stop string, because the engine holds it back.
* Errors use OpenAI's body (`{"object": "error", "message", "type", "code"}`).

* LoRA: `/load_lora_adapter` and `/unload_lora_adapter` reply with SGLang's
  `{success, error_message, loaded_adapters}`; `/v1/models` lists loaded
  adapters with `parent` set to the base model. `lora_path` on `/generate`,
  `/encode` and the OpenAI routes is a name or one per prompt, and on the
  OpenAI routes `model: "base:adapter"` picks the adapter first, as
  SGLang's `_resolve_lora_path` does.

* Other wire formats run through the chat path, so templates, parsers and
  constraints behave the same: Anthropic `/v1/messages` (`anthropic.rs`)
  and Ollama `/api/chat` / `/api/generate` (`ollama.rs`) translate the body
  into a chat request and re-shape the reply or the SSE chunks;
  `compat.rs` holds the shared pieces (calling the chat handler in
  process, reading its SSE, the `thinking` switch per reasoning parser).
  The Responses API (`responses.rs`) does the same and, with
  `--enable-response-store`, keeps each response with the chat messages it
  ended on, so `previous_response_id` replays them; `background` runs are
  tokio tasks that cancel drops. Cohere `/v2/embed` (`cohere.rs`) sits on
  the embedding path with request-scoped truncation.

* Sessions (`sessions.rs`) follow SGLang's `SessionController`, but live
  in the server rather than the scheduler: the session builds a turn's
  full prompt from the turn it continues (prompt, visible output, new
  tokens; or a cut at `offset`) before the request reaches the engine, and
  a guard records the turn's output when the response ends, or marks it
  aborted if the request fails or the client goes away. Prefix reuse then
  comes from the radix cache, as it does in SGLang. Native endpoints
  (`/generate`, `/open_session`, `/close_session`) answer errors as
  `{"error": {"message"}}`, SGLang's `_create_error_response`.

* Data parallelism (`--dp-size`, `--load-balance-method`) follows
  `data_parallel_controller.py`, with threads in place of processes:
  `EngineHandle::spawn_replicas` starts one engine thread per rank, each
  with the whole model and its own KV pool, and a router picks a replica
  per HTTP request (the `n` choices of one request stay together, so they
  share the prompt's cache). `round_robin` (`auto`) takes turns;
  `total_requests` and `total_tokens` pick the replica with the fewest
  unfinished requests or prompt tokens, as `DPBudget.dispatch` does. Here
  the counts are exact: the router charges a replica at dispatch and the
  replica releases each request when it finishes, where SGLang refreshes
  the budget from scheduler reports. `routed_dp_rank` (body, or the
  `X-Data-Parallel-Rank` header, which wins) sends a request to a given
  replica, and an inactive rank fails with SGLang's "DP rank N is not
  active." Session turns go to the replica their id hashes to, so the
  session's cache references stay on one replica. LoRA loads and unloads
  go to every replica; `/get_server_info` counters and the `/metrics`
  gauges are sums over replicas. `follow_bootstrap_room` needs PD
  disaggregation and is refused.

* Images and videos: chat `image_url` / `input_image` parts go to the
  template as `{"type": "image"}` and `video_url` parts as `{"type":
  "video"}` when it takes content lists (SGLang's
  `detect_jinja_template_content_format`; here a keyword check and a scan of
  `for ... in message['content']` tags instead of a syntax tree), so
  Qwen2-VL's template writes its placeholders; the server loads and
  preprocesses each item on a blocking thread (downloads included) and the
  engine expands the placeholders. A `video_url`'s `url` is a GIF source or
  a list of frame sources. `/generate` takes `image_data`, with `<image>`
  standing for the image placeholder, and `video_data` (normalized the same
  way, a video being a source or a list of frames). The media URL flags
  (`--allowed-media-domains`, `--allow-private-media-hosts`,
  `--media-url-max-file-size-mb`, `--media-url-timeout`,
  `--no-allow-local-media-files`) set the `MediaPolicy`. See section 6b.

An Ergo model (`ServerState::ergo`) takes another chat path
(`ergo.rs`), as SGLang's `ErgoChatEncodingAdapter` does: the prompt comes
from Ergo's encoder (no chat template), each choice's output ids run
through an `ErgoOutputParser` (fed per engine output when streaming,
finished with the finish reason's matched stop), and each reasoning,
content or tool-call segment becomes one chunk. Because the Anthropic,
Ollama and Responses endpoints translate into chat bodies, they go through
it too. `tool_choice` `required` or a named function adds a grammar
(`ergo::tool_call_grammar`): SGLang's token-triggered structural tag for
Ergo written in llguidance Lark, with the free-text token set, the call
framing by CONTROL ids, the strict tool schema, `at_least_one` and
`stop_after_first`. Not ported: the
strict-thinking filter of SGLang's reasoner grammar backend.


Not ported: API keys and multiple tokenizer workers.

## 9. Suggested next steps

1. Benchmarks comparing the Rust radix cache with the Python one on
   shared-prefix workloads, and end-to-end throughput on a small model.
