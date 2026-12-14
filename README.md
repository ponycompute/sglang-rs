# sglang-rs

An experimental, for-fun Rust port of [SGLang](https://github.com/sgl-project/sglang),
the LLM serving framework.

The port starts with the parts of SGLang that are pure data-structure and
policy logic, where Rust's ownership model fits well and no GPU is needed:

| Crate | Ports | Status |
|---|---|---|
| `sglang-radix-cache` | `srt/mem_cache/radix_cache.py` (RadixAttention prefix cache) | insert, longest-prefix match with node split, LRU eviction, ref-count locking, page size > 1 |
| `sglang-scheduler` | `srt/managers/schedule_policies/`, `scheduler_components/prefill_admission.py` | LPM / FCFS / LOF ranking, in-queue prefix deprioritization, prefill admission with KV budgets, chunked prefill, finish-time cache write-back |

Model execution is out of scope for now. The plan is to reuse existing CUDA
kernels (FlashInfer and friends) and Rust model runners (Candle, mistral.rs)
rather than rewrite them.

## Build and test

```sh
cargo test
```

No dependencies outside the standard library.

## Design

See [docs/design.md](docs/design.md) for how the Python structures map to Rust
and what is deliberately left out.

## Not affiliated

This is an independent experiment, not an official SGLang project.

## License

Apache-2.0, the same as SGLang. Code here is a re-implementation in Rust
informed by reading SGLang's source.
