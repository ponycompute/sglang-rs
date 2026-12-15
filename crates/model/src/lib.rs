//! Model runner for sglang-rs: decoder-only transformers (Llama, Mistral,
//! Qwen2/3, Gemma 1/2/3, Phi-3, OLMo 2, Granite, Cohere, StarCoder2, Phi,
//! the Mixtral, Qwen2-MoE and Qwen3-MoE mixtures of experts, DeepSeek-V2/V3
//! with multi-head latent attention, gpt-oss, and Ergo) on Candle,
//! with `linear`, `llama3`, `yarn`, `dynamic` and `longrope` rope scaling,
//! reading and writing KV through the scheduler's slot indices (SGLang's
//! `ModelRunner` + `MHATokenToKVPool`).
//!
//! LoRA adapters in PEFT's format can be loaded into slots and picked per
//! row (`Llama::forward_lora`).
//!
//! Qwen2-VL adds a vision tower (`Llama::encode_media`, for images and
//! videos) and M-RoPE; a row takes its 3-D positions and image or video
//! embeddings through `Llama::forward_mm`.
//!
//! CPU is the tested path. The `cuda` feature switches Candle to its CUDA
//! backend; it is untested here.

mod config;
mod kv;
mod llama;
mod lora;
mod rope;
mod vision;

pub use config::{
    base_architecture, Act, Block, Family, Head, ModelConfig, NormKind, QkNorm, VisionConfig,
    SUPPORTED_ARCHITECTURES,
};
pub use kv::{KvDtype, KvPool};
pub use llama::{Llama, Logits, RowInput, RowMm};
pub use lora::{write_random_adapter, LoraAdapter, LoraModule, LORA_TARGET_MODULES};

pub use candle_core::{DType, Device, Tensor};

/// A model error carrying `msg`.
pub fn candle_error(msg: String) -> candle_core::Error {
    candle_core::Error::Msg(msg)
}

/// The device the test suites run models on: `SGLANG_RS_TEST_DEVICE=metal`
/// (a build with `--features metal`) or `cuda`; the CPU otherwise. Lets
/// the same tests check the GPU backends against the CPU fixtures.
#[doc(hidden)]
pub fn test_device() -> Device {
    // One device per thread: each `new_metal` call makes a distinct device
    // (Candle refuses ops that mix them), and a Metal device is not safe
    // to drive from several threads at once, so parallel tests each get
    // their own.
    thread_local! {
        static DEV: Device = match std::env::var("SGLANG_RS_TEST_DEVICE").as_deref() {
            Ok("metal") => Device::new_metal(0).expect("SGLANG_RS_TEST_DEVICE=metal"),
            Ok("cuda") => Device::new_cuda(0).expect("SGLANG_RS_TEST_DEVICE=cuda"),
            Ok("cpu") | Ok("") | Err(_) => Device::Cpu,
            Ok(other) => panic!("unknown SGLANG_RS_TEST_DEVICE {other}"),
        };
    }
    DEV.with(Device::clone)
}

#[cfg(test)]
mod ergo_tests;
#[cfg(test)]
mod families;
#[cfg(test)]
mod lora_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod vl_tests;
