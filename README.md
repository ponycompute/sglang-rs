# sglang-rs

An experimental, for-fun Rust port of [SGLang](https://github.com/sgl-project/sglang),
the LLM serving framework.

The port starts with the parts of SGLang that are pure data-structure and
policy logic, where Rust's ownership model fits well and no GPU is needed:

| Crate | Ports | Status |
|---|---|---|
| `sglang-radix-cache` | `srt/mem_cache/radix_cache.py` (RadixAttention prefix cache) | insert, longest-prefix match with node split, seven eviction policies, ref-count locking, page size > 1, session references, eviction paths for the host tier |
| `sglang-scheduler` | `srt/managers/schedule_policies/`, `scheduler_components/prefill_admission.py`, `schedule_batch.py` | all nine SGLang schedule policies (LPM, DFS-weight, HRRN, shortest-prefill-first, UniBoost, FCFS, LOF, random, routing-key), prefill admission with KV budgets, chunked prefill, retraction under memory pressure, new-token ratio, extend / decode / mixed forward batches, priority scheduling and preemption, overlap and speculative-decoding hooks, the HiCache host-memory tier (write-back) and its file storage tier (L3, SGLang's page hash chain) |
| `sglang-tokenizer` | `managers/tokenizer_manager.py`, `incremental_detokenize.py`, chat templates, `tokenizer/ergo_tokenizer.py`, `serving_ergo.py` | Hugging Face tokenizers, incremental detokenizer, stop strings, Jinja chat templates; Ergo's SentencePiece tokenizer (a Rust port of SentencePiece's unigram and BPE encoders and decoder), its chat encoding and token-id output parser |
| `sglang-sampling` | `srt/sampling/`, `layers/sampler.py` | sampling params (same JSON), temperature / top-k / top-p / min-p, penalties, logit bias, seeds, logprobs, finish checks, built-in custom logit processors, Gumbel text watermarking and its detector |
| `sglang-model` | `model_executor/model_runner.py`, `models/` | Llama, Mistral, Qwen2/3, Gemma 1/2/3, Phi, Phi-3, OLMo 2, Granite, Cohere Command-R, StarCoder2, Mixtral, Qwen2/3-MoE, DeepSeek-V2/V3 with multi-head latent attention, gpt-oss with attention sinks (linear, llama3, yarn, dynamic and longrope rope scaling), the vision-language Qwen2-VL and Qwen2.5-VL (vision towers with windowed attention, M-RoPE, images and videos), and Ergo (dense and MoE, checked against a PyTorch port of SGLang's model code), checked against transformers on PyTorch, on Candle (CPU; Metal behind the `metal` feature; CUDA behind the `cuda` feature, untested), KV read and written through scheduler slots, ragged extend / decode / mixed batches, safetensors loading, batch-invariant mode (`--enable-deterministic-inference`), multi-LoRA batching with PEFT adapters, sequence-classification and reward heads |
| `sglang-multimodal` | `srt/multimodal/processors/qwen_vl.py`, `multimodal/media_io.py`, `managers/mm_utils.py`, `multimodal/mrope_rope_index.py` | images from `data:` URLs, http(s) URLs (SGLang's media URL guards: deadline, redirects, size cap, private hosts refused), files or base64; videos as frame lists or animated GIFs; the Qwen2-VL image processor with Pillow's RGB conversion and bicubic resize ported and the Qwen2-VL video processor with torchvision's uint8 bicubic ported (pixel values bit-identical to `transformers`' for PNG frames and images); placeholder expansion, SGLang's hash-derived pad values for the prefix cache, M-RoPE positions for images and videos |
| `sglang-engine` | `managers/scheduler.py` event loops, `tp_worker.py`, `speculative/ngram_*`, `entrypoints/engine.py` | the loop that ties it together: scheduling, forward, sampling with penalties and grammar masks, detokenizing with stop strings, overlap scheduling on a runner thread, n-gram, draft-model, EAGLE and EAGLE3 speculative decoding (chains and token trees; EAGLE heads with images and videos too), abort |
| `sglang-grammar` | `srt/constrained/` | structured output: regex, JSON schema, `json_object`, choices (own DFA backend), EBNF and structural tags (llguidance), rollback, jump-forward |
| `sglang-function-call` | `srt/function_call/` | tool-call parsers for 50 of SGLang's 52 `--tool-call-parser` formats (`ergo` is parsed from token ids by the server's Ergo path) (Qwen / Hermes, Llama 3, Mistral, gpt-oss Harmony, DeepSeek V3 to V4.1, Kimi K2 and K3, GLM-4.5 and 4.7, Qwen3-Coder, MiniMax, Gemma 4 and more), streamed as name and argument deltas |
| `sglang-reasoning` | `srt/parser/reasoning_parser.py` | reasoning parsers for 42 of SGLang's 43 `--reasoning-parser` names (gpt-oss Harmony, DeepSeek-R1, Qwen3, Qwen4, GLM-4.5, Kimi, Mistral, Gemma 4, Step5, MiniMax, Cohere and more), one-shot and streaming |
| `sglang-server` | `srt/entrypoints/http_server.py`, `entrypoints/openai/serving_*.py`, `server_args.py` | OpenAI-compatible `/v1/completions`, `/v1/chat/completions`, `/v1/embeddings`, `/v1/score`, `/v1/rerank` (yes/no reranker templates or cross-encoders), `/v1/classify`, `/v1/models`; native `/generate`, `/encode`, `/health`, Prometheus `/metrics` (`--enable-metrics`), `/get_model_info`, `/get_server_info`; SSE streaming; tool calls (`--tool-call-parser`, `tool_choice`); `reasoning_content` (`--reasoning-parser`); LoRA (`--lora-paths`, `/load_lora_adapter`, `lora_path`); Anthropic `/v1/messages`, Ollama `/api/*`, the Responses API (`--enable-response-store`) and Cohere `/v2/embed`; Ergo's chat encoding and token-id parsing for `ErgoForCausalLM`; images and videos in chat messages (`image_url`, `video_url`), images in the Responses and Anthropic APIs, `/generate`'s `image_data` and `video_data` for Qwen2-VL / Qwen2.5-VL; sessions (`/open_session`, `session_params`, streaming sessions and forks) and the session-aware radix cache; the hierarchical cache's host-memory tier (`--enable-hierarchical-cache`) and file storage tier (`--hicache-storage-backend file`); data-parallel replicas (`--dp-size`, `--load-balance-method`, `routed_dp_rank`); bf16 and FP8 KV cache storage (`--kv-cache-dtype`); the `sglang-rs` launcher |

## Run a server

```sh
# A tiny random model and a test tokenizer, to try the API with no download:
cargo run --release -p sglang-server -- --load-format dummy --port 30000

# A Llama / Mistral / Qwen / Gemma / Phi-3 / Mixtral checkpoint in Hugging Face format (CPU),
# or an Ergo one (tokenizer.model with tokenizer_class ErgoTokenizer):
cargo run --release -p sglang-server -- --model-path /path/to/Qwen2.5-0.5B-Instruct

curl localhost:30000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":32}'

# A Qwen2-VL / Qwen2.5-VL checkpoint takes images (data: URLs, http(s) URLs, local paths):
curl localhost:30000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":[{"type":"text","text":"What is this?"},
       {"type":"image_url","image_url":{"url":"/path/to/image.png"}}]}],"max_tokens":32}'

# and videos, as a list of frames (or an animated GIF); video files are not decoded:
curl localhost:30000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":[{"type":"text","text":"What happens?"},
       {"type":"video_url","video_url":{"url":["/f0.png","/f1.png","/f2.png"]}}]}],"max_tokens":32}'
```

Models run on the CPU with Candle, or on an Apple-silicon GPU with
`--features metal` and `--device metal` (attention through Metal's fused
SDPA kernels where they apply, `--attention-backend`). A CUDA build (`--features cuda`,
`--device cuda`) compiles but is untested.

## Build and test

```sh
cargo test
# The model, engine and server suites again, on the Metal backend:
SGLANG_RS_TEST_DEVICE=metal cargo test -p sglang-model -p sglang-engine -p sglang-server --features sglang-model/metal
```

The radix cache and scheduler use only the standard library. The tokenizer
crate uses `tokenizers` and `minijinja`. The multimodal crate uses `image`
(PNG, JPEG and GIF decoding only), `sha2`, and `ureq` with rustls (on
*ring*) for http(s) media. The grammar crate uses
`regex-automata`, and `llguidance` unless built with
`--no-default-features`. The model crate uses Candle.

[docs/FEATURES.md](docs/FEATURES.md) lists SGLang's features and where each
one stands here.

The tool-call and reasoning parsers, and Ergo's tokenizer, chat encoding
and output parser, are also checked against SGLang's own Python code on the
same inputs, whole and streamed; see
[parity/README.md](parity/README.md) for what is compared, the tolerances
and the differences that remain.

## Design

See [docs/design.md](docs/design.md) for how the Python structures map to Rust
and what is deliberately left out.

## Not affiliated

This is an independent experiment, not an official SGLang project.

## License

Apache-2.0, the same as SGLang. Code here is a re-implementation in Rust
informed by reading SGLang's source.
