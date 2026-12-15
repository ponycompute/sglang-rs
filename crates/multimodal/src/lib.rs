//! Images and videos for vision-language models (SGLang's `srt/multimodal/`
//! and the multimodal parts of `managers/`): loading (`data:` URLs, http(s)
//! URLs under SGLang's media URL guards, files, base64; a video as frames or
//! an animated GIF), the Qwen2-VL image processor with Pillow's decoding and
//! bicubic resize ported so the pixel values match `transformers`' slow
//! processor, the Qwen2-VL video processor with torchvision's uint8 resize,
//! and the per-request bookkeeping the scheduler needs: placeholder
//! expansion, hash-derived pad values for the prefix cache, and M-RoPE
//! positions.

mod inputs;
mod load;
mod pil;
mod qwen_vl;
pub mod testing;

pub use inputs::{
    expand_image_tokens, expand_media_tokens, mrope_positions, mrope_positions_media, MediaItem,
    Modality, MropeItem, MropeSpec, MultimodalInputs, PlaceholderRun, MM_PAD_SHIFT_VALUE,
    PAD_CYCLE,
};
pub use load::{
    base64_decode, decode_gif_frames, decode_image, image_bytes, ip_is_public, load_image,
    load_image_with, load_video_frames, media_bytes, MediaKind, MediaPolicy, VideoSource,
};
pub use pil::{resize_bicubic, resize_bicubic_torch, to_rgb, RgbImage};
pub use qwen_vl::{
    smart_resize, ProcessedImage, ProcessedVideo, Qwen2VlImageProcessor, Qwen2VlVideoProcessor,
};

#[cfg(test)]
mod tests;
