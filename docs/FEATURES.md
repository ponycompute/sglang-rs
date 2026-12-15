# SGLang feature inventory

What SGLang (runtime `srt`) supports, where it lives in SGLang, and where
sglang-rs stands. Reference: SGLang commit `e644b3ed` (2026-12-14).

Status values:

* **done**: implemented in sglang-rs with passing tests.
* **partial**: the core path works; the listed parts are missing.
* **in progress**: being worked on now.
* **not started**
* **needs GPU**: needs CUDA kernels or multi-GPU hardware. Code may exist
  behind a Cargo feature, but it is not tested here and not claimed to work.
* **needs external services**: talks to a service (a storage cluster, a
  network fabric) that this environment does not have; refused at launch.

This environment is CPU-only and cannot download model weights, so model
tests use small randomly initialised models.

## Memory and caching

| Feature | SGLang module | sglang-rs | Status |
|---|---|---|---|
| RadixAttention prefix cache | `mem_cache/radix_cache.py` | `crates/radix-cache` | done |
| Paged KV (page size > 1) | `mem_cache/radix_cache.py` | `crates/radix-cache` | done |
| LRU eviction | `mem_cache/evict_policy.py` | `crates/radix-cache` | done |
| Other eviction policies (LFU, priority, FIFO) | `mem_cache/evict_policy.py` | `EvictionPolicy` in `crates/radix-cache`, `--radix-eviction-policy`: `lru`, `lfu`, `fifo`, `mru`, `filo`, `priority` (highest request priority that inserted through a node, kept across splits), `slru` (threshold 2). The insert that creates a node counts as its first hit, as in SGLang. Not ported: `tlru`, `state_cost` and `joint_lru` (they need the hybrid and Mamba caches), and the extra prompt-boundary split SGLang makes for priority eviction | partial |
| `extra_key` namespaces (LoRA / salt isolation) | `mem_cache/radix_cache.py` | One root node per namespace in the same arena (`RadixCache::{match_prefix_in, insert_in}`), so namespaces share eviction but never slots; `extra_key` and `cache_salt` on `/generate`, `/v1/completions` and `/v1/chat/completions` (a string, or one per prompt) | done |
| Token-to-KV slot allocator | `mem_cache/allocator/` | `crates/scheduler/src/pool.rs` | done |
| Hierarchical cache: host-memory tier | `mem_cache/hiradix_cache.py`, `memory_pool_host.py`, `managers/cache_controller.py` | `crates/scheduler/src/hicache.rs`, `--enable-hierarchical-cache` (`--enable-hicache`), `--hicache-ratio` (default 2.0), `--hicache-size` (GB of f32 KV), `--hicache-write-policy write_back`: evicted device KV is backed up to a host pool with its own radix tree, and a later request whose prompt the host holds further than the device loads the difference back before admission. Tested: the loaded KV gives the same greedy tokens as a fresh run, with and without the overlap thread. Not ported: `write_through` and `write_through_selective` (SGLang's default is `write_through`), `buffer_only` mode, page-first layouts, asynchronous copy streams, host retraction | done (CPU) |
| Hierarchical cache: file storage backend (L3) | `mem_cache/hicache_storage.py` (`HiCacheFile`), `mem_cache/utils.py` (`get_hash_str`), `--hicache-storage-backend file`, `--hicache-storage-backend-extra-config`, `--hicache-storage-prefetch-policy` | `crates/scheduler/src/hicache.rs` (`page_hashes`, `HostTier::store`, `HostTier::prefetch`), runner `KvTransfer::Store` / `Load`, `KvPool::page_bytes`: finished requests' full pages are written once per hash-chain key to `{dir}/{hash}{suffix}.bin` (tmp file, then rename), and a new request reads the pages that follow its host match into the host tier before the load-back. Tested: page keys equal Python `hashlib` over SGLang's chain; a fresh engine reading another engine's pages gets the same greedy tokens as a fresh run (f32 and FP8); a restarted server reported 48 of 49 prompt tokens cached. Differences: prefetch is synchronous (`wait_complete`), namespaced keys use our own seed, the file suffix adds the KV dtype | done (CPU) |
| Hierarchical cache: network storage backends | `mem_cache/storage/` (Mooncake, 3FS, NIXL, AIBrix, EIC, LMCache) | refused at launch: each needs its external service | needs external services |
| Hybrid SWA / Mamba caches | `mem_cache/hybrid_cache/`, `mamba_*` | Not ported. Gemma 2/3 sliding windows run as a mask over the full KV here, so they are correct but keep every row; the separate SWA pool and eviction, and Mamba state caches (which need the Mamba / hybrid model layers), are not built | not started |
| Quantized KV cache: bf16, FP8 (E4M3, E5M2) | `mem_cache/kv_cache_dtype.py`, `memory_pool.py` (`set_kv_buffer`), `--kv-cache-dtype` | `crates/model/src/kv.rs` `KvDtype`: rows rounded to the store dtype on write (PyTorch's cast rules) and widened to f32 on gather; host tier copies stored bits; `--hicache-size` sized by the dtype. Logits stay within 0.02 (bf16) and 0.2 / 0.4 (E4M3 / E5M2) of f32 on the tiny test model. Not ported: checkpoint KV scales (1.0 used), draft pools (stay f32) | done (CPU) |
| Quantized KV cache: MXFP8, NVFP4, FP4 block-16, INT8 | `layers/quantization/kvfp4_tensor.py` | refused at launch: block scales and GPU kernels | needs GPU |
| Session-aware radix cache | `mem_cache/unified_cache/session_ref_tracker.py` | `RadixCache::{set_session_leaf, release_session}`, `--enable-session-radix-cache`: a finished request with a top-level `session_id` (or a non-streaming session turn) registers its leaf; a deeper leaf replaces its ancestor and a branch adds one; every node counts the sessions covering it, and eviction takes fewer-referenced leaves first, then the policy. An evicted leaf falls back to its parent; `/close_session` releases the references and later finishes tag nothing until the id is opened again. Full-attention tree only (no SWA / Mamba components) | done (CPU) |

## Scheduling

| Feature | SGLang module | sglang-rs | Status |
|---|---|---|---|
| Policies LPM / FCFS / LOF | `managers/schedule_policies/` | `crates/scheduler/src/policy.rs` | done |
| Policies DFS-weight / random / HRRN / shortest-prefill / UniBoost / routing-key | `schedule_policies/rankers/` | `policy.rs`; `RadixCache::dfs_weight_order`; `--shortest-prefill-aging-factor`, `--uniboost-gamma`, `SGLANG_UNIBOOST_ALPHA_US_PER_TOKEN`; routing key from `/generate`'s `routing_key` or the `x-sgl-routing-key` header. The scheduler counts processed prefill tokens and stamps each request when it enters the queue, as SGLang does. Not ported: UniBoost's gamma-Ada controller and its first-seen-only matching (the whole queue is matched each pass, then the head window of 64 is deduplicated) | done |
| In-queue prefix deprioritization | `schedule_policies/planner.py` | `policy.rs` | done |
| Prefill admission with KV budget | `scheduler_components/prefill_admission.py` | `adder.rs` | done |
| Chunked prefill | `prefill_admission.py`, `scheduler.py` | `adder.rs`, `lib.rs` | done |
| Retraction under memory pressure | `managers/schedule_batch.py` (`retract_decode`), `scheduler.py` | `lib.rs` (`prepare_decode`, `retract`) | done |
| New-token ratio estimate | `scheduler_components/new_token_ratio_tracker.py` | `ratio.rs` | done |
| Decode batching / mixed batches | `managers/schedule_batch.py`, `scheduler.py` (`get_next_batch_to_run`, `--enable-mixed-chunk`) | `lib.rs` (`schedule`, `ForwardBatch`) | done |
| Max running requests | `--max-running-requests` | `lib.rs` | done |
| Priority scheduling and preemption | `prefill_admission.py` (`preempt_to_schedule`), `schedule_policies/` | `policy.rs`, `lib.rs` (`preempt_for`) | done |
| Overlap scheduling (CPU/GPU pipelining) | `managers/overlap_*`, `tp_worker` | scheduler: `DecodeRow::input` = future token; engine: runner thread one pass ahead (`EngineConfig::overlap`), stale tokens of retracted requests rolled back | done |
| Bounded LPM | `schedule_policies/bounded_lpm.py`, `lpm_opportunity.py` | `crates/scheduler/src/bounded_lpm.rs`: on an LPM queue longer than 128 (no priority scheduling), every 32 passes the gate runs SGLang's `competition_opportunity` over the first 64 requests (reuse pairs sharing 4096 leading tokens per namespace whose intervening working set exceeds KV capacity; engage when the risk reaches 1.5x capacity); admission then takes the fixed 64-request batch in LPM order, and one fallback batch once a member is skipped. Off with the session radix cache, as in SGLang | done (CPU) |
| Dynamic chunk sizing | `scheduler_components/dynamic_chunk_sizer.py` | SGLang uses it only with pipeline parallelism (`pp_size > 1`) | needs GPU |
| PD disaggregation | `disaggregation/` | | needs GPU |
| Data parallelism | `managers/data_parallel_controller.py`, `--dp-size`, `--load-balance-method` | `crates/server/src/worker.rs`: one engine thread per replica (whole model each), router with `round_robin` / `auto`, `total_requests`, `total_tokens`; `routed_dp_rank` in the body and the `X-Data-Parallel-Rank` header; session turns pinned to one replica; LoRA changes broadcast; counters and gauges summed. Not ported: `follow_bootstrap_room` (needs PD disaggregation), DP attention, replicas on separate GPUs | done (CPU) |
| Tensor / pipeline / expert parallelism | `distributed/`, `layers/moe/` | needs several devices and collective communication (NCCL); the CPU build has one device | needs GPU |

## Sampling and decoding

| Feature | SGLang module | sglang-rs | Status |
|---|---|---|---|
| temperature / top-k / top-p / min-p, greedy, `sampling_seed` | `sampling/sampling_params.py`, `layers/sampler.py` | `sglang-sampling`: `SamplingParams` (same JSON fields, `normalize`/`verify`), `sample` with sorted top-k → top-p → min-p truncation, seeded SplitMix64 | done |
| frequency / presence / repetition penalties, min_new_tokens | `sampling/penalties.py` | `PenaltyState` (output token counts; additive and scaling penalties as in `_compute_logit_penalties`) | done |
| logit bias | `sampling/logit_bias.py` | `apply_logit_bias`, keys checked in `verify` | done |
| Stop strings / stop token ids / stop regex, ignore_eos | `sampling_params.py`, `stop_regex.py` | stop strings: `crates/tokenizer/src/stop.rs`; stop token ids, EOS, `ignore_eos`, length: `check_finish`; `stop_regex`: `crates/engine/src/stop_regex.rs` (Rust `regex` syntax, trimmed like a stop string, held back while streaming) | done |
| `n > 1` parallel sampling | `sampling_params.py` | at the API layer: `n` requests with seeds `seed + i`, sharing the prompt through the prefix cache | done |
| Logprobs (top-k logprobs) | `layers/logits_processor.py` | `SampleOutput::{logprob, top_logprobs}` from the temperature-scaled distribution; prompt logprobs via `logprob_start_len` (scored per prefill chunk, prefix match capped so they are recomputed); `token_ids_logprob` on `/generate` (`output_token_ids_logprobs`) | done |
| Custom logit processors | `sampling/custom_logit_processor.py` | `sglang-sampling::CustomLogitProcessor`: the built-ins by name (disallowed tokens, thinking budget for GLM-4 MoE / Qwen3 / DeepSeek-R1 / Inkling, no-repeat n-gram, UOCR page guard without document windows), arguments from `custom_params`; `--enable-custom-logit-processor` as in SGLang. Pickled Python callables cannot run and are rejected | done (built-ins only) |
| Structured output: regex | `constrained/` (xgrammar / outlines / llguidance) | `sglang-grammar`: own outlines-style DFA backend (`RegexIndex`, per-state token masks over a vocabulary trie) and llguidance backend | done |
| Structured output: JSON schema, `json_object`, choices | `constrained/outlines_backend.py`, `llguidance_backend.py` | `json_schema::build_regex_from_schema` port (types, enum/const, required/optional, arrays, formats, anyOf/allOf, `$ref`), or llguidance's schema compiler | done |
| Structured output: EBNF, structural tags | `constrained/xgrammar_backend.py`, `llguidance_backend.py` | llguidance backend; GBNF converted to Lark; legacy structural tags (`structures` + `triggers`) built as a Lark grammar | done |
| Grammar rollback, speculative accept, jump-forward | `base_grammar_backend.py`, `jump_forward` in outlines backend | `Grammar::rollback`, `try_accept_tokens`, `jump_forward` + `jump_and_retokenize` | done |
| xgrammar backend | `constrained/xgrammar_backend.py` | C++ library, not ported; the other two backends cover the same inputs | not started |
| Speculative decoding: n-gram | `speculative/ngram_*` | `crates/engine/src/ngram.rs` (prompt-lookup drafts), verify rows with `Logits::All`, lossless accept rule, `on_verify` frees rejected slots | done |
| Speculative decoding: standalone draft model | `speculative/standalone_worker.py` | `crates/engine/src/draft.rs`: `Engine::with_draft_model`, `--speculative-algorithm STANDALONE --speculative-draft-model-path`. A second model with the same vocabulary keeps its own KV pool, catches up on accepted tokens (longest common prefix kept), proposes greedy drafts batched across requests, and the target verifies them with the same lossless accept rule as n-gram. Linear drafts only: SGLang's tree drafts (`--speculative-eagle-topk` > 1) are not ported | done (CPU) |
| Speculative decoding: EAGLE (1/2) | `speculative/eagle_worker.py`, `models/llama_eagle.py`, `qwen2_eagle.py` | `crates/engine/src/eagle.rs`, `Llama::{eagle_from_dir, forward_eagle, forward_with_hidden}`, `--speculative-algorithm EAGLE --speculative-draft-model-path --speculative-num-steps`: a `*ForCausalLMEagle` head over the target's final hidden states, sharing its embedding and LM head, linear drafts verified losslessly. Head forward checked against a NumPy reference; greedy tokens unchanged end to end. Not ported: `--speculative-eagle-topk` > 1 (tree drafts and tree attention), the hot-token vocabulary map, draft KV shared through the radix cache (a cached prefix gives the head zeros), CUDA-graph drafting. Never run with a trained checkpoint here | partial |
| Speculative decoding: EAGLE3 / NEXTN / MTP | `speculative/eagle_*`, `models/llama_eagle3.py`, `deepseek_nextn.py` | EAGLE3 reads auxiliary hidden states from three target layers and a draft vocabulary; NEXTN needs the DeepSeek-V3 MTP layers (MLA, not ported) | not started |
| Text watermarking | `sampling/watermarking/` | `sglang-sampling::watermark`: Aaronson-Gumbel with SGLang's hash contract (cross-checked values), repeated-context masking, 4096-context budget, greedy bypass, `max_probability` gate, dual key, rollback for n-gram verify; `--enable-watermark`, `--watermark-config`, per-request `watermark` on `/generate` (top level, in `sampling_params`, or a list) and the OpenAI endpoints; `WatermarkDetector` with SGLang's statistics. SynthID not ported | done (Gumbel) |
| Deterministic inference | `--enable-deterministic-inference` | `Llama::set_deterministic`: per-row matmuls and causal-prefix attention, so results are bitwise the same alone, batched or chunked (tested); CPU only, slower | done (CPU) |

## Models and execution

| Feature | SGLang module | sglang-rs | Status |
|---|---|---|---|
| Model runner (ragged extend / decode / mixed batches over scheduler slots) | `model_executor/model_runner.py` | `crates/model` | done (CPU) |
| Llama-family models (Llama, Mistral, Qwen2, grouped-query attention, tied embeddings) | `models/llama.py`, `models/qwen2.py` | `crates/model/src/llama.rs` | done (CPU) |
| Qwen3, Gemma 1/2/3, Phi-3, Mixtral, Qwen2-MoE, Qwen3-MoE | `models/qwen3.py`, `gemma*.py`, `phi3.py`, `mixtral.py`, `qwen2_moe.py`, `qwen3_moe.py` | `crates/model/src/llama.rs` with `ModelConfig::family()`: q/k norm, Gemma's scaled embeddings, (1+w) norms, GeLU-tanh, sandwich norms, `query_pre_attn_scalar`, attention and final logit soft-capping, sliding-window layers (Mistral, Qwen `max_window_layers`, Gemma 2 alternating, Gemma 3 pattern with its local rope base, `layer_types`), fused Phi-3 projections, top-k MoE with optional renormalization and Qwen2-MoE's gated shared expert, `mlp_only_layers` / `decoder_sparse_step`; rope scaling `linear` and `llama3`. Each family checked against an independent NumPy forward pass (`tools/reference/hf_forward.py`). Not ported: `yarn`, `dynamic`, `longrope` rope scaling (refused at load), expert parallelism and fused MoE kernels, Gemma 3 vision tower | done (CPU) |
| Other architectures (DeepSeek MLA, Llama 4, GLM, multimodal models...) | `models/` | Not ported: each needs its own layers (MLA's compressed KV, Llama 4's chunked attention and MoE routing, GLM's partial rotary), and no checkpoints can be downloaded here to check them against | not started |
| Candle CUDA backend | | `crates/model`, feature `cuda` | needs GPU (builds behind the flag, untested) |
| Attention backends (FlashInfer, FA3, Triton, ...) | `layers/attention/` | | needs GPU |
| CUDA graphs | `model_executor/cuda_graph_runner.py` | | needs GPU |
| Quantization (FP8, AWQ, GPTQ, ...) | `layers/quantization/` | | needs GPU |
| LoRA adapters (multi-LoRA batching) | `lora/` | PEFT adapters (`adapter_config.json` + `adapter_model.safetensors`, rsLoRA, `.default.` names, Phi-3 fused `qkv_proj`/`gate_up_proj`) on q/k/v/o and dense MLP projections; one batch mixes base rows and several adapters (`Llama::forward_lora`, tested equal to merged weights for five families and bitwise batch-invariant in deterministic mode); `--max-loras-per-batch` admission limit as in SGLang; `--enable-lora`, `--lora-paths`, `--max-loaded-loras`, `--max-lora-rank`, `--lora-target-modules`; `/load_lora_adapter`, `/unload_lora_adapter` (unload waits for running requests), adapters in `/v1/models`, `lora_path` (one or per prompt) and `model: "base:adapter"`; a separate radix-cache namespace per adapter. Not ported: DoRA, embedding / LM-head LoRA, LoRA on MoE experts, GPU LoRA kernels and backends, adapter eviction and overlapped loading, `load_lora_adapter_from_tensors` | done (CPU) |
| Vision / multimodal models | `multimodal/`, `models/*vl*` | Not ported: needs image processors, vision encoders and the multimodal data path through the tokenizer and scheduler | not started |
| Embedding / reward / classify models | `entrypoints/openai/serving_embedding.py`, `serving_classify.py`, `layers/pooler.py`, `models/*_classification.py`, `*_rm.py`, `*_reward.py` | Embeddings from any loaded Llama-family model: `GenerateRequest::embed` with `Pooling::{Last, Mean, Cls}` (`--embedding-pooling`), pooled from the final-norm hidden states across prefill chunks, L2-normalized by the server. Classification and reward heads: `*ForSequenceClassification` for every supported family (bias-free linear head, `num_labels`, `id2label`, `problem_type`) and `Qwen2ForRewardModel` / `Qwen3ForRewardModel` (linear-ReLU-linear), last-token pooled, not normalized; `/v1/classify` with softmax or sigmoid. Not ported: token classification, BERT/RoBERTa encoders, InternLM2 and Llama `WithNormal_Weights` reward heads, pooled hidden states alongside scores | partial |
| Safetensors weight loading (Hugging Face names, sharded files) | `model_loader/` | `Llama::from_dir` | done |

## Serving and APIs

| Feature | SGLang module | sglang-rs | Status |
|---|---|---|---|
| Tokenizer manager (HF tokenizers) | `managers/tokenizer_manager.py` | `crates/tokenizer` (`Tokenizer`) | done |
| Incremental detokenizer | `managers/detokenizer_manager.py`, `incremental_detokenize.py` | `crates/tokenizer/src/detokenize.rs` | done |
| Chat templates | `entrypoints/openai/chat_encoding.py` | `crates/tokenizer/src/chat.rs` (minijinja) | done |
| OpenAI `/v1/completions` | `entrypoints/openai/serving_completions.py` | `crates/server`: text / id / batch prompts, `n`, `echo`, `logprobs`, stop, SGLang extras (`top_k`, `regex`, `json_schema`, ...), SSE streaming with `include_usage` | done |
| OpenAI `/v1/chat/completions` (incl. streaming) | `entrypoints/openai/serving_chat.py` | `crates/server`: chat template (tools passed to it), text content parts, `response_format` (`json_object`, `json_schema`), `logprobs` / `top_logprobs`, `n`, SSE streaming, tools and `tool_choice` (`tool_calls` in the message and in stream deltas). Images are not supported | done |
| OpenAI `/v1/models` | `entrypoints/http_server.py` | `crates/server` | done |
| Native `/generate`, `/health`, `/health_generate`, `/get_model_info`, `/get_server_info` | `entrypoints/http_server.py` | `crates/server`: single and batch text or ids, `sampling_params` in SGLang's JSON, logprobs, streaming | done |
| Server launcher (`launch_server` flags) | `server_args.py`, `launch_server.py` | `sglang-rs` binary: model path, dummy weights, KV size, chunked prefill, mixed chunk, policy, overlap, priority, NGRAM, STANDALONE and EAGLE speculation, hierarchical cache and its file storage tier, data parallelism, KV dtype, grammar backend, page size, LoRA, device | partial |
| `/v1/embeddings`, `/v1/rerank`, `/v1/score` | `entrypoints/openai/serving_*` | `crates/server`: `/v1/embeddings` (string, strings, ids or id lists; `encoding_format` float or base64; `dimensions`) and native `/encode`. `/v1/score`: text or token-id query and items, shared or per-item `label_token_ids`, `apply_softmax`, `temperature`, `item_first`, `return_token_logprobs`, SGLang's validation messages (no embedding overrides, setwise readout or multi-item packing). `/v1/rerank`: the decoder path for Qwen3-Reranker-style yes/no chat templates, score p(yes)/(p(yes)+p(no)), `top_n`, `return_documents`, `instruct`; text only. The cross-encoder path works with a sequence-classification model (pair-encoded query and document, score from the head) | partial |
| Tool / function calling parsers | `function_call/` | `crates/function-call`: 50 of SGLang's 52 `--tool-call-parser` names (`hermes`, `qwen`, `llama3`, `mistral`, `deepseekv3`/`v31`/`v32`/`v4`/`v41`, `kimi_k2`, `kimi_k3`, `glm`, `glm47`, `qwen3_coder`, `qwen4`, `pythonic`, `minimax-m2`/`m3`, `gemma4`, `gigachat3`/`35`/`4`, `hunyuan`, `step3`, `lfm2`, `cohere_command4`, `muse`, `inkling`/`inkling2`, `beam`, `gpt-oss` and the rest), streaming deltas, unknown tools dropped (kept for Inkling, as SGLang does); the content text follows SGLang for Muse (channel headers removed), Inkling (control tokens removed) and Beam (text between and after calls kept) and gpt-oss (Harmony channels read through the ported `HarmonyParser`, calls sent whole once their block ends, its streaming state kept across chunks as SGLang's detector does); `tool_choice` `required` / named through a JSON-schema constraint (`json_array_parser.py`). Not ported: `ergo` (SGLang parses its calls from token ids, not text), `response_template` (a checkpoint-supplied template of arbitrary regexes matched with partial matching; Beam's built-in template is ported by hand), clean-up of the content text around calls for the other formats, structural-tag constraints for `auto`, `SGLANG_FORWARD_UNKNOWN_TOOLS` | partial |
| Reasoning content parser | `parser/reasoning_parser.py` | `crates/reasoning`, `--reasoning-parser`: 42 of SGLang's 43 names (the marker-based formats: `deepseek-r1`, `qwen3`, `qwen3-thinking`, `qwen4`, `glm45`, `kimi`, `kimi_k2`, `mistral`, `gemma4`, `step5`, `minimax-m3`, `cohere_command4`, `gigachat4` and the rest; the channel formats `kimi_k3`, `apertus2509`, `inkling`, `muse`; `gpt-oss` through a port of SGLang's `HarmonyParser` (canonical channels and the `analysis…assistantfinal` text fallback; special tokens kept in the output); `k2_horizon` by `reasoning_effort`; `beam` through a `response_template` engine, which `ReasoningParser::with_response_template` also takes a checkpoint's template for), one-shot and streaming with split markers held back, tool-call markers ending the block, `force_nonempty_content`; chat `reasoning_content` (message and deltas), `separate_reasoning`, `stream_reasoning`, `chat_template_kwargs` (also passed to the template), `reasoning_effort`. Not ported: `--reasoning-parser response_template` (the server does not read the tokenizer's template), `response_template` delimiters with look-around, Muse's `tool_call_parser_active` / `commentary_is_reasoning` from the server, `continue_final_message`, Hunyuan's suffixed token names, the reasoning-aware grammar wrapper | partial |
| Anthropic Messages API | `entrypoints/anthropic/` | `crates/server/src/anthropic.rs`: `/v1/messages` (one-shot and SSE with `message_start` … `message_stop`), `/v1/messages/count_tokens`; system blocks and mid-conversation system messages, text / image / `search_result` / `tool_use` / `tool_result` / `thinking` blocks, custom tools and `tool_choice` (`auto` / `any` / `tool` / `none`, `disable_parallel_tool_use`), `thinking` mapped onto the reasoning parser's switch, `output_config.format` and `effort`, `stop_sequences`, cache-read usage, Anthropic's error envelope. Not ported: server tools, `redacted_thinking`, beta tool-addition blocks | done (CPU) |
| Ollama API | `entrypoints/ollama/` | `crates/server/src/ollama.rs`: `/api/chat` and `/api/generate` (NDJSON streaming, `options`, `format` json or schema, `think`, `system`), `/api/tags`, `/api/show`, `GET /` health text; bodies accepted without a JSON content type as Ollama clients send them. `done_reason` is `length` when the token limit stops the run (SGLang always says `stop`). Not ported: the smart router, images, `keep_alive` | done (CPU) |
| Responses API | `entrypoints/openai/serving_responses.py` | `crates/server/src/responses.rs`: `/v1/responses` one-shot and SSE (`response.created` … `response.completed` / `incomplete` with sequence numbers, text, reasoning and function-call argument deltas), string or item `input` (messages, `function_call`, `function_call_output`, `reasoning`), `instructions`, function tools and `tool_choice`, `text.format` json_object / json_schema, `reasoning.effort`; `--enable-response-store` adds `previous_response_id`, `GET /v1/responses/{id}`, `background` runs and `POST /v1/responses/{id}/cancel`, with SGLang's error messages. Not ported: built-in tools (web search, code interpreter, MCP), Harmony / gpt-oss, `include` logprobs, encrypted reasoning, conversations | done (CPU) |
| Cohere embed API | `entrypoints/cohere/` | `crates/server/src/cohere.rs`: `/v2/embed` with `texts` or text `inputs` (rendered through the chat template), `float` / `base64` / `binary` / `ubinary` (sign bits packed most significant first, as `np.packbits`), `output_dimension`, `truncate` END / START / NONE with `max_tokens` keeping the tokenizer's special tokens, Cohere's error envelope. Not ported: images, `input_type` task instructions (always reported as unsupported) | done (CPU) |
| Sessions (`/open_session`, `session_params`) | `session/session_controller.py` | `crates/server/src/sessions.rs`: open (named or random id, `timeout`), close (deferred while a streaming turn runs); `/generate` `session_params` with `rid` (append to any finished turn, branch), `offset`, `drop_previous_output`, BOS stripped after history; streaming sessions (`--enable-streaming-session`): one turn at a time, continue from the latest, fork with a negative offset (1024 forkable turns); SGLang's error messages. A top-level `rid` names the turn. `share_history` is accepted on streaming sessions, where every turn's KV already goes to the radix cache. Not ported: media in sessions, `capacity_of_str_len` limits | done (CPU) |
| Offline engine API | `entrypoints/engine.py` | `sglang-engine`: `Engine::{add_request, step, generate, abort}` | done |
| Request abort | `managers/scheduler.py` (`abort_request`) | `Scheduler::abort`, `Engine::abort` | done |
| Prometheus metrics | `observability/metrics_collector.py` | `crates/server/src/metrics.rs`, `--enable-metrics`, `/metrics`: running/queued requests, used tokens and token usage, cache hit rate, generation throughput, spec accept rate, retractions, token and request counters, and SGLang's TTFT, inter-token and end-to-end latency histograms (same names and buckets). Per-stage, grammar, disaggregation and GPU metrics are not ported | partial |
| Frontend language (`sgl.gen`, `fork`, ...) | `python/sglang/lang/` | Not ported: it is a Python client library that talks to the server over HTTP, so SGLang's own frontend can be pointed at sglang-rs's `/generate` | not started |

## Parity with SGLang

The parsers are compared with SGLang's own Python code (commit `e644b3ed`)
on the same inputs, each parsed whole and streamed in chunks of 1, 3 and 7
characters; see [parity/README.md](../parity/README.md).

| Area | Inputs | Parsers | Inputs that differ | Tolerance |
|---|---|---|---|---|
| Tool calls | 131 | 50 | 13 (37 of 524 runs) | arguments compared as JSON (numbers by value), text outside calls trimmed |
| Reasoning | 746 | 43 | 8 (24 of 2,984 runs) | exact |

Every difference is listed with its reason in `parity/known_differences.json`
and the tests fail on any other. Most are SGLang giving different results
for the same input depending on whether, or where, the stream was split (for
example the Cohere detector strips an echoed `<|START_THINKING|>` in a whole
parse but keeps it when streaming); sglang-rs gives one result, except for
gpt-oss, whose Harmony parser state it ports as SGLang has it, so it matches
SGLang's streamed results for every chunking. The rest are
inputs where SGLang drops or mangles a call and sglang-rs keeps it. Not
compared: `ergo` and `response_template` tool calls (not ported).

Model outputs are compared with Hugging Face `transformers` on PyTorch (CPU,
float32), the reference SGLang's own model tests use: for all ten supported
families the prompt logits agree within 1e-4 (about 1e-5 in practice) and an
8-token greedy continuation gives the same tokens with log-probabilities
within 1e-4, both through the model alone and, for Qwen3, Gemma 2 and
Mixtral, through the whole engine with chunked prefill, mixed batches and
overlap. These are small random-weight models: SGLang's own runtime (CUDA
kernels) and released checkpoints (the Hugging Face hub) are not available
here.

