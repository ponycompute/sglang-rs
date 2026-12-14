//! Model runner for sglang-rs: decoder-only transformers (Llama, Mistral,
//! Qwen2/3, Gemma 1/2/3, Phi-3, and the Mixtral, Qwen2-MoE and Qwen3-MoE
//! mixtures of experts) on Candle, reading and writing KV through the scheduler's slot
//! indices (SGLang's `ModelRunner` + `MHATokenToKVPool`).
//!
//! CPU is the tested path. The `cuda` feature switches Candle to its CUDA
//! backend; it is untested here.

mod config;
mod kv;
mod llama;

pub use config::{Family, ModelConfig, SUPPORTED_ARCHITECTURES};
pub use kv::KvPool;
pub use llama::{Llama, Logits, RowInput};

pub use candle_core::Device;

#[cfg(test)]
mod families;
#[cfg(test)]
mod tests;
