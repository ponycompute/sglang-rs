//! Images for vision-language models (SGLang's `srt/multimodal/` and the
//! multimodal parts of `managers/`): loading (`data:` URLs, files, base64),
//! the Qwen2-VL image processor with Pillow's decoding and bicubic resize
//! ported so the pixel values match `transformers`' slow processor, and the
//! per-request bookkeeping the scheduler needs: placeholder expansion,
//! hash-derived pad values for the prefix cache, and M-RoPE positions.

mod inputs;
mod load;
mod pil;
mod qwen_vl;

pub use inputs::{
    expand_image_tokens, mrope_positions, ImageItem, MultimodalInputs, MM_PAD_SHIFT_VALUE,
    PAD_CYCLE,
};
pub use load::{base64_decode, decode_image, image_bytes, load_image};
pub use pil::{resize_bicubic, to_rgb, RgbImage};
pub use qwen_vl::{smart_resize, ProcessedImage, Qwen2VlImageProcessor};

#[cfg(test)]
mod tests;
