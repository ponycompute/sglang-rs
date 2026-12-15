//! Model runner for sglang-rs: decoder-only transformers (Llama, Mistral,
//! Qwen2/3, Gemma 1/2/3, Phi-3, OLMo 2, Granite, Cohere, StarCoder2, Phi,
//! the Mixtral, Qwen2-MoE and Qwen3-MoE mixtures of experts, DeepSeek-V2/V3
//! with multi-head latent attention, and gpt-oss) on Candle,
//! with `linear`, `llama3`, `yarn`, `dynamic` and `longrope` rope scaling,
//! reading and writing KV through the scheduler's slot indices (SGLang's
//! `ModelRunner` + `MHATokenToKVPool`).
//!
//! LoRA adapters in PEFT's format can be loaded into slots and picked per
//! row (`Llama::forward_lora`).
//!
//! CPU is the tested path. The `cuda` feature switches Candle to its CUDA
//! backend; it is untested here.

mod config;
mod kv;
mod llama;
mod lora;
mod rope;

pub use config::{
    base_architecture, Act, Block, Family, Head, ModelConfig, NormKind, QkNorm,
    SUPPORTED_ARCHITECTURES,
};
pub use kv::{KvDtype, KvPool};
pub use llama::{Llama, Logits, RowInput};
pub use lora::{write_random_adapter, LoraAdapter, LoraModule, LORA_TARGET_MODULES};

pub use candle_core::{DType, Device, Tensor};

#[cfg(test)]
mod families;
#[cfg(test)]
mod lora_tests;
#[cfg(test)]
mod tests;
