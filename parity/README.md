# Parity with SGLang

These tests run SGLang's own Python code on a set of inputs, store what it
returns, and check that sglang-rs returns the same thing. The stored results
are in `expected/`; the Rust tests read them, so `cargo test` needs no Python.

| Area | SGLang code | Rust test | Inputs |
|---|---|---|---|
| Tool-call parsers | `FunctionCallParser` | `crates/function-call/tests/parity.rs` | every input of the crate's unit tests, plus a plain-text reply per parser |
| EAGLE3 head | `llama_eagle3.py` (written out in torch) over transformers' captured hidden states | `eagle3_head_matches_the_reference_forward` in `crates/model/src/families.rs` | two head configurations (own vocabulary with `d2t`; named layers with `norm_before_fc` and `fc_norm`), prompt and one more step, within 1e-4 (`tools/reference/eagle3_forward.py`) |
| EAGLE tree drafts | `select_top_k_tokens`, `organize_draft_results` (and the parent lookup of `sgl_build_tree_kernel_efficient`) | `tree_growth_matches_sglang` in `crates/engine/src/eagle.rs` | 8 random draft-head distributions, topk 2 to 8, 2 to 6 steps (`parity/eagle_tree.py`, run with torch) |
| Reasoning parsers | `ReasoningParser` | `crates/reasoning/tests/parity.rs` | inputs built from each detector's own markers, plus format-specific ones (`EXTRA` in `reasoning.py`), each K2 Horizon effort level and two sample `response_template`s (`OPTIONS`) |
| Ergo tokenizer | Python `sentencepiece` 0.2.1 and `ErgoTokenizer` | `crates/tokenizer/tests/ergo_tokenizer.rs` | 738 texts (fixed edge cases, random strings over a pool with CJK, emoji, odd spaces and SentencePiece's own symbols, corpus lines) and 649 id lists (CONTROL, byte and `▁` pieces, cut multi-byte characters, ids past the vocabulary) on three models `ergo_tokenizer.py` trains (`crates/tokenizer/tests/data/sentencepiece/`: a Gemma-like BPE, a unigram with a custom normalization map, a completion-only unigram), plus one with a partial CONTROL protocol, which must be refused with SGLang's message |
| Ergo chat encoding and output parser | `serving_ergo.encode_messages`, `joined_assistant_indices`, `ErgoOutputParser` | `crates/tokenizer/tests/ergo_parity.rs` | 33 conversations (tools, tool-result ordering and its errors, reasoning history, joined assistant messages, `continue_final_message`, thinking off, content parts) and 33 token-id outputs (reasoning, tool calls, malformed and unterminated payloads, multi-byte characters, stop tokens and strings, `ignore_eos`, held reasoning, token spans), encoded with `ergo_bpe.model` |

Each input is parsed four ways: whole (`parse_non_stream` / `parse_complete`)
and streamed in chunks of 1, 3 and 7 characters (for Ergo's parser, 1, 3 and
7 token ids, every step's segments and token spans compared). A special token is never
split across chunks (anything matching `<…>` or `[UPPER_CASE]`, plus each
detector's start and end markers), because a real model emits it as one
token and SGLang's detectors rely on that. The chunks are stored with the
expected results, so both sides see exactly the same pieces.

## Tolerances

- Tool calls: arguments are compared as JSON values, numbers by value
  (`1` equals `1.0`); the text outside calls is compared with surrounding
  whitespace trimmed. Call order and names must match exactly.
- Reasoning: reasoning and answer text must match exactly.
- Ergo: everything must match exactly: token ids, decoded text, prompt ids
  or the error message, and each parser step's segments (tool-call
  arguments as the text SGLang's `json.dumps` writes, not as JSON values).

## Known differences

`known_differences.json` lists every input where the two disagree, with the
reason. The tests fail on any difference not listed there, and also on a
listed one that has started to match, so the list stays true. Most listed
cases are SGLang being inconsistent with itself (its whole and streamed
results differ, or a streamed result depends on where the chunks split);
sglang-rs follows the behavior that does not depend on chunking. The rest
are inputs where SGLang drops or mangles a call (a GLM call with the name on
its own line, a Hermes argument string containing `</tool_call>`, spaces
around a MiniMax-M3 value) and sglang-rs keeps it. gpt-oss
is the exception: SGLang reads it through a stateful `HarmonyParser` whose
streamed result can depend on the chunks (its text fallback format,
`analysis…assistantfinal…`, comes out mangled when streamed through the
tool-call parser), and sglang-rs ports that state as it is, so it matches
SGLang for every chunking and has no listed differences. `reasoning_not_ported`
lists SGLang reasoning parsers that sglang-rs does not have.

Streamed runs end the way SGLang's serving code ends a stream: the harness
calls `parse_stream_end` for tool calls and `parse_stream_end` / `finish`
for reasoning, and the Rust tests call `finish`.

## Model outputs

Model outputs are compared with Hugging Face `transformers` running on
PyTorch (CPU, float32, eager attention), which is also what SGLang's own
model tests compare against. For each supported family (Llama 3 rope,
Mistral sliding window, Qwen3, Gemma 1/2/3, Phi-3, Mixtral, Qwen2-MoE,
Qwen3-MoE, OLMo 2, Granite, Cohere, StarCoder2, Phi, DeepSeek-V2 and V3
with multi-head latent attention, gpt-oss with attention sinks) and rope
scaling
(Qwen2 with `yarn`, Llama with `dynamic`, Phi-3 with `longrope`),
`tools/reference/torch_forward.py` loads the same seeded random weights
sglang-rs uses, checks that every weight came from the checkpoint, and
records the prompt's logits and an 8-token greedy continuation with each
token's log-probability (`crates/model/tests/data/torch/`). For `dynamic`
and `longrope`, whose frequencies `transformers` picks from the length of
each call, it feeds every token one at a time through `transformers`' KV
cache, which is the per-position rule sglang-rs follows.

- `crates/model`: `families_match_transformers_on_pytorch` checks the
  prompt logits within 1e-4 and the greedy tokens exactly, decoding one token
  at a time through the KV cache, with log-probabilities within 1e-4.
- `crates/engine`: `greedy_generation_matches_transformers_on_pytorch` runs
  Qwen3, Gemma 2 and Mixtral through the whole engine (scheduler, chunked
  prefill, mixed batches, overlap, three requests sharing a cached prefix)
  and checks the same tokens and log-probabilities.

All twenty-one cases match: the largest logit difference is about 1e-5
(about 2e-6 for DeepSeek-V2, DeepSeek-V3 and gpt-oss).

`transformers` has no Ergo, so `tools/reference/ergo_forward.py` is an
independent eager PyTorch forward written from SGLang's `models/ergo.py`
(plain torch ops for its fused norm-residual kernel, per-expert RMSNorm and
weighted route sum, sigmoid top-k with a correction bias, non-neox rotary
and the sliding window), reading the checkpoint the way SGLang's loader
does. `crates/model` (`ergo_matches_the_pytorch_reference`) and
`crates/engine` check a dense and a MoE Ergo model against it with the same
tolerances: the largest logit difference is 6.6e-6 (dense) and 2.9e-6
(MoE). To regenerate:

```
pip install torch transformers safetensors
SGLANG_RS_REF_DIR=/tmp/ref cargo test -p sglang-model dump_reference -- --ignored
for m in /tmp/ref/*/; do n=$(basename $m); [ $n = eagle ] && continue
  python tools/reference/torch_forward.py $m crates/model/tests/data/torch/$n.json; done
SGLANG_RS_REF_DIR=/tmp/ref cargo test -p sglang-model dump_ergo_reference -- --ignored
for n in ergo_dense ergo_moe; do
  python tools/reference/ergo_forward.py /tmp/ref/$n crates/model/tests/data/torch/$n.json; done
```

### Vision-language models

Qwen2-VL and Qwen2.5-VL are compared the same way, with two images in the
prompt, or an image and a five-frame video
(`tools/reference/qwen2_vl_forward.py`, fixtures
`crates/model/tests/data/torch/qwen2_vl.json`, `qwen2_5_vl.json`,
`qwen2_vl_video.json` and `qwen2_5_vl_video.json`): the images go through
`transformers`' `Qwen2VLImageProcessor` (the slow, Pillow path), the
video's frames (loaded with `transformers`' `load_image`, as a video given
as image paths is) through `Qwen2VLVideoProcessor` with a released
checkpoint's bounds (`min_pixels` 3136, `max_pixels` 12845056), each
placeholder is expanded as `Qwen2VLProcessor` does, and the script records
the expanded ids, the M-RoPE positions and delta (`get_rope_index`, with
Qwen2.5-VL's `second_per_grid_ts` of 1.0, its processor's value at 2 fps),
each item's embeddings from the vision tower and merger
(`get_image_features`, `get_video_features`), the prompt logits, and an
8-token greedy continuation decoded through the KV cache with positions
from `rope_deltas`, as generation does.

- `crates/multimodal`: `processor_matches_transformers` runs seven fixture
  images (RGB, RGBA, gray, gray with alpha, palette, JPEG; upscaled and
  downscaled, `min_pixels` / `max_pixels` set) through the image processor
  and requires the same grid, resized pixels and `pixel_values` (compared
  by SHA-256, so bit for bit). The JPEG case starts from Pillow's decoded
  pixels, which the `image` crate's decoder matches within 3 levels (0.37 on
  average); `smart_resize_matches_transformers` checks the target sizes and
  the aspect-ratio error (`tools/reference/qwen2_vl_processor.py`).
  `video_processor_matches_transformers` runs five fixture videos (five
  50x38 PNG frames upscaled, an odd count padded with the last frame; four
  frames at the default video bounds, upscaled to 280x364; four RGBA 90x64
  frames downscaled to 28x56, which exercises the antialiased kernel; one
  frame; a three-frame GIF) through the video processor and requires the
  same decoded frames (the GIF against Pillow's `ImageSequence` frames),
  resized frames and `pixel_values_videos`, all by SHA-256
  (`tools/reference/qwen2_vl_video_processor.py`; PyTorch 2.10 on an ARM
  CPU, which runs ATen's generic uint8 kernel rather than the AVX2 one).
- `crates/model`: `vision_language_models_match_transformers_on_pytorch`
  checks the expansion and positions exactly, the image embeddings within
  1e-4 (at most 2.7e-6 in practice), the prompt logits within 1e-4 (7.1e-6),
  whole and in chunks cut through the images, and the greedy tokens with
  log-probabilities within 1e-4 (1.0e-6). Qwen2.5-VL's windows are exercised:
  with full attention in every block its embeddings differ by 1.3.
  `video_prompts_match_transformers_on_pytorch` does the same for the
  image-and-video prompt: video embeddings within 1e-4 (2.6e-6 in practice),
  logits 6.8e-6 (chunked 7.1e-6, cut through the video), greedy
  log-probabilities 8.1e-7, the same greedy tokens; Qwen2.5-VL's video
  positions step by `tokens_per_second` (2) per temporal patch.
- `crates/engine`: `image_requests_match_the_model_with_chunks_and_overlap`
  checks that the engine (placeholder expansion, pad values, per-row M-RoPE
  positions and embedding runs, chunked prefill, mixed chunks, overlap)
  gives the model's own greedy tokens, for images and a video between two
  images; `different_images_do_not_share_cached_prefixes` checks the prefix
  cache against SGLang's pad-value scheme;
  `image_and_video_requests_with_eagle_keep_the_targets_tokens` checks
  EAGLE and EAGLE3 heads (with and without M-RoPE; chains and trees; whole
  and with chunked prefill; cached prompts) give the target's own greedy
  tokens, and `heads_read_images_as_sglang_does` that each head reads what
  SGLang's does (EAGLE3: the target's input embeddings, shifted, and M-RoPE
  positions when its config has them; EAGLE: neither) against the head run
  directly.
- `crates/multimodal`, `crates/server`: http(s) media through a server on
  127.0.0.1 started by the test (`http_media_follows_sglang_guards`,
  `images_from_http_urls`): redirects (relative and absolute; a loop gives
  up after five), 404 and 500, a body that is not an image, the size cap
  (declared and streamed), the deadline, private hosts refused by default
  (as an address and by name), the domain allowlist; these are checked
  against SGLang's rules as read from `media_io.py`, not by running it.

`transformers`' fast image processor (torchvision) differs from the slow
one by up to 0.015 in `pixel_values` on these images; sglang-rs follows the
slow one. To regenerate:

```
python tools/reference/qwen2_vl_processor.py crates/multimodal/tests/data
python tools/reference/qwen2_vl_video_processor.py crates/multimodal/tests/data
SGLANG_RS_REF_DIR=/tmp/ref cargo test -p sglang-model dump_vl_reference -- --ignored
for n in qwen2_vl qwen2_5_vl qwen2_vl_video qwen2_5_vl_video; do
  python tools/reference/qwen2_vl_forward.py /tmp/ref/$n crates/model/tests/data/torch/$n.json; done
```

`Qwen2VLVideoProcessor(min_pixels=..)` writes into the class's `size` dict
in `transformers` 4.57, so later processors in the same process inherit it;
the video script restores the defaults before each case.

## What is not compared

SGLang's own runtime is not run: it needs its CUDA (or Intel AMX CPU)
kernels and a GPU-sized install, and the Hugging Face hub (for real
checkpoints) is not reachable from the environment these were made in. So
the model checks use small random-weight models, not released checkpoints,
and `transformers` (for Ergo, a PyTorch port of SGLang's model code) stands
in for SGLang's model code. No real Ergo checkpoint or tokenizer was run:
the Ergo tokenizer tests use SentencePiece models trained for them, whose
CONTROL pieces sit where the test put them. The adapter's serving glue
(`parse_chat_response`, `stream_chat_chunks`) is ported by reading it and
checked by `crates/server` tests, not run against SGLang. For the
vision-language models `transformers`' image and video processors also
stand in for SGLang's (which wraps them, or on CUDA runs its own GPU path),
and SGLang's video-file path (decoding, 2 fps sampling, its bilinear
pre-resize) is not compared: sglang-rs takes videos as frames or GIFs.

## Regenerating

```
python -m venv venv
venv/bin/pip install pydantic partial_json_parser orjson regex msgspec numpy openai jsonschema referencing
SGLANG_PYTHON=/path/to/sglang/python                         # a checkout of SGLang
SGLANG_COMMIT=$(git -C /path/to/sglang rev-parse --short=8 HEAD)
SGLANG_RS_DUMP_CASES=/tmp/fc_cases.jsonl cargo test -q -p sglang-function-call --lib -- --test-threads=1
SGLANG_COMMIT=$SGLANG_COMMIT venv/bin/python parity/tool_calls.py /tmp/fc_cases.jsonl
SGLANG_COMMIT=$SGLANG_COMMIT venv/bin/python parity/reasoning.py
PARITY_REPORT=/tmp/diffs.json cargo test -p sglang-function-call --test parity
PARITY_REPORT=/tmp/diffs.json cargo test -p sglang-reasoning --test parity
venv/bin/pip install msgspec sentencepiece==0.2.1
SGLANG_PYTHON=$SGLANG_PYTHON venv/bin/python parity/ergo_tokenizer.py   # --retrain trains new models
SGLANG_PYTHON=$SGLANG_PYTHON venv/bin/python parity/ergo.py
cargo test -p sglang-tokenizer --test ergo_tokenizer --test ergo_parity
```

`stubs.py` lets SGLang's parsers import without torch: it replaces torch,
transformers and the other heavy packages with inert modules, and loads
`sglang.srt` straight from `SGLANG_PYTHON` without running
`sglang/__init__.py`. Only the parser code runs for real. `ergo.py` also
stubs the three modules `serving_ergo.py` imports only for its adapter
methods (`protocol`, `core_types`, `runtime_context`), which it does not run.

## Real checkpoints

`tools/reference/real_checkpoint.py` runs a served checkpoint against
`transformers` (float32, eager) on four chat prompts, 48 greedy tokens
each. Run on 2026-12-15 on an M4:

| Checkpoint | Device | Tokens | Largest log-prob difference |
|---|---|---|---|
| HuggingFaceTB/SmolLM2-135M-Instruct (Llama) | CPU, Metal | all equal | 5.8e-5 |
| Qwen/Qwen2.5-0.5B-Instruct (Qwen2, tied embeddings, q/k/v bias) | CPU, Metal | all equal | 1.4e-4 |

The prompt log-probabilities of a 17-token text also agree within 2e-4
for Qwen2.5-0.5B. These runs found one difference, now fixed: SGLang takes
chat sampling defaults from `generation_config.json`
(`--sampling-defaults model`), which sglang-rs had not ported. No larger,
vision-language, EAGLE or Ergo checkpoint was run (disk space).

