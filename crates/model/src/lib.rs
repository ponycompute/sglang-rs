//! Model runner for sglang-rs: Llama-family decoders (Llama, Mistral,
//! Qwen2) on Candle, reading and writing KV through the scheduler's slot
//! indices (SGLang's `ModelRunner` + `MHATokenToKVPool`).
//!
//! CPU is the tested path. The `cuda` feature switches Candle to its CUDA
//! backend; it is untested here.

mod config;
mod kv;
mod llama;

pub use config::{ModelConfig, SUPPORTED_ARCHITECTURES};
pub use kv::KvPool;
pub use llama::{Llama, Logits, RowInput};

pub use candle_core::Device;

#[cfg(test)]
mod tests;
