//! A request's images on their way through the scheduler (SGLang's
//! `MultimodalDataItem` and `MultimodalInputs` in `managers/req_types.py`,
//! the padding in `managers/mm_utils.py`, and `get_rope_index` in
//! `multimodal/mrope_rope_index.py`).
//!
//! The prefix cache keys on token ids, and every `<|image_pad|>` has the same
//! id, so two prompts with different images would share a cached prefix. As
//! in SGLang, the scheduler instead sees each image's tokens replaced by pad
//! values derived from a hash of the image (`pad_input_ids`): equal images
//! give equal keys, different images part at their first token. SGLang's
//! token ids are int64 and each of its four sentinels per image keeps 62
//! bits of a SHA-256; sglang-rs's are `u32`, so each sentinel here keeps
//! about 32 bits (four per image: about 128 bits once a span holds a whole
//! cycle). As in SGLang (`media_kv_namespace_identities`), an image whose
//! span is shorter than the cycle is not told apart by its tokens alone; its
//! identity, and those of the images before it, go into the request's cache
//! namespace instead.

use std::ops::Range;
use std::sync::Arc;

use sha2::{Digest, Sha256};

/// SGLang's `MM_PAD_SHIFT_VALUE`: pad values start here, above any
/// vocabulary.
pub const MM_PAD_SHIFT_VALUE: u32 = 1_000_000;

/// Pad values per image, repeated over its span (SGLang: four sentinels).
pub const PAD_CYCLE: usize = 4;

/// One preprocessed image (SGLang's `MultimodalDataItem` of modality
/// IMAGE).
#[derive(Debug, Clone)]
pub struct ImageItem {
    /// `[grid_t * grid_h * grid_w, 3 * temporal_patch * patch^2]` floats.
    pub pixel_values: Arc<Vec<f32>>,
    pub grid_thw: [usize; 3],
    /// SHA-256 of the grid and the pixel values: the image's identity for
    /// the prefix cache (SGLang hashes the processed feature tensor).
    pub identity: [u8; 32],
}

impl ImageItem {
    pub fn new(pixel_values: Vec<f32>, grid_thw: [usize; 3]) -> Self {
        let mut h = Sha256::new();
        h.update(b"sglang-rs-image-v1");
        for g in grid_thw {
            h.update((g as u64).to_le_bytes());
        }
        let mut buf = Vec::with_capacity(4096);
        for chunk in pixel_values.chunks(1024) {
            buf.clear();
            for v in chunk {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            h.update(&buf);
        }
        ImageItem {
            pixel_values: Arc::new(pixel_values),
            grid_thw,
            identity: h.finalize().into(),
        }
    }

    /// The number of LLM tokens (`<|image_pad|>`) the image becomes.
    pub fn num_tokens(&self, merge_size: usize) -> usize {
        self.grid_thw.iter().product::<usize>() / (merge_size * merge_size)
    }

    /// The image's pad values (SGLang's `_compute_pad_values`: SHA-256 of
    /// a tag and the identity, cut into sentinels at or above
    /// [`MM_PAD_SHIFT_VALUE`]).
    pub fn pad_values(&self) -> [u32; PAD_CYCLE] {
        let mut h = Sha256::new();
        h.update(b"sglang-mm-wide-pad-v1");
        h.update(self.identity);
        let d: [u8; 32] = h.finalize().into();
        let room = u32::MAX - MM_PAD_SHIFT_VALUE;
        std::array::from_fn(|i| {
            let x = u32::from_be_bytes([d[4 * i], d[4 * i + 1], d[4 * i + 2], d[4 * i + 3]]);
            MM_PAD_SHIFT_VALUE + x % room
        })
    }

    /// The identity as lowercase hex.
    pub fn identity_hex(&self) -> String {
        self.identity.iter().map(|b| format!("{b:02x}")).collect()
    }
}

/// The images of one request and where their tokens are (SGLang's
/// `MultimodalInputs`).
#[derive(Debug, Clone, Default)]
pub struct MultimodalInputs {
    pub images: Vec<ImageItem>,
    /// The prompt positions of each image's tokens, in prompt order.
    pub offsets: Vec<Range<usize>>,
}

impl MultimodalInputs {
    /// The prompt with each image's tokens replaced by the cycle of its pad
    /// values (SGLang's `pad_mm_tokens` / `build_padded_input_ids`): the
    /// token ids the scheduler and the prefix cache see.
    pub fn pad_input_ids(&self, ids: &[u32]) -> Vec<u32> {
        let mut out = ids.to_vec();
        for (img, r) in self.images.iter().zip(&self.offsets) {
            let pads = img.pad_values();
            let end = r.end.min(out.len());
            for (i, p) in (r.start..end).enumerate() {
                out[p] = pads[i % PAD_CYCLE];
            }
        }
        out
    }

    /// The cache namespace the padded tokens alone cannot provide (SGLang's
    /// `media_kv_namespace_identities`): the trailing images whose spans
    /// hold a whole cycle of pad values are told apart by their tokens; the
    /// rest, up to the last image that does not, are named here.
    pub fn cache_namespace(&self) -> Option<String> {
        let mut leading = self.images.len();
        for r in self.offsets.iter().rev() {
            if r.len() < PAD_CYCLE {
                break;
            }
            leading -= 1;
        }
        (leading > 0).then(|| {
            let ids: Vec<String> = self.images[..leading]
                .iter()
                .map(ImageItem::identity_hex)
                .collect();
            format!("mm:{}", ids.join(","))
        })
    }
}

/// Expands each image placeholder of a tokenized prompt (a run of
/// `image_token_id`, as the chat template writes one per image) to that
/// image's token count, as `Qwen2VLProcessor` does to the text. Returns the
/// new ids and each image's token span.
pub fn expand_image_tokens(
    ids: &[u32],
    image_token_id: u32,
    counts: &[usize],
) -> Result<(Vec<u32>, Vec<Range<usize>>), String> {
    let mut out = Vec::with_capacity(ids.len() + counts.iter().sum::<usize>());
    let mut spans = Vec::with_capacity(counts.len());
    let mut i = 0;
    while i < ids.len() {
        if ids[i] != image_token_id {
            out.push(ids[i]);
            i += 1;
            continue;
        }
        while i < ids.len() && ids[i] == image_token_id {
            i += 1;
        }
        let n = *counts.get(spans.len()).ok_or_else(|| {
            format!(
                "the prompt has more image placeholders than the {} image(s) given",
                counts.len()
            )
        })?;
        spans.push(out.len()..out.len() + n);
        out.extend(std::iter::repeat_n(image_token_id, n));
    }
    if spans.len() != counts.len() {
        return Err(format!(
            "the prompt has {} image placeholder(s) for {} image(s)",
            spans.len(),
            counts.len()
        ));
    }
    Ok((out, spans))
}

/// M-RoPE positions of a prompt with images (`get_rope_index` for
/// `qwen2_vl` / `qwen2_5_vl` images; SGLang's
/// `MRotaryEmbedding.get_rope_index`): text tokens advance all three axes
/// together; an image's tokens take `(t, h, w)` grid coordinates (merged
/// patches) offset by the position after the text before it, and the text
/// after it resumes one past the largest position so far. Returns the
/// `[t, h, w]` position of every prompt token and the delta (`max + 1 -
/// len`) that later tokens add to their index.
pub fn mrope_positions(
    ids: &[u32],
    image_token_id: u32,
    vision_start_token_id: u32,
    grids: &[[usize; 3]],
    merge_size: usize,
) -> Result<(Vec<[u32; 3]>, i64), String> {
    let n_images = ids
        .windows(2)
        .filter(|w| w[0] == vision_start_token_id && w[1] == image_token_id)
        .count();
    if n_images != grids.len() {
        return Err(format!(
            "the prompt has {n_images} image(s) after vision-start tokens, {} were given",
            grids.len()
        ));
    }
    let mut pos: Vec<[u32; 3]> = Vec::with_capacity(ids.len());
    let mut next = 0u32;
    let mut st = 0usize;
    for g in grids {
        let ed = ids[st..]
            .iter()
            .position(|&t| t == image_token_id)
            .map(|p| p + st)
            .ok_or("an image's tokens are missing from the prompt")?;
        for i in 0..(ed - st) as u32 {
            pos.push([next + i; 3]);
        }
        let base = next + (ed - st) as u32;
        let (gt, gh, gw) = (g[0], g[1] / merge_size, g[2] / merge_size);
        let mut max = 0;
        for t in 0..gt {
            for h in 0..gh {
                for w in 0..gw {
                    let p = [base + t as u32, base + h as u32, base + w as u32];
                    max = max.max(p[0]).max(p[1]).max(p[2]);
                    pos.push(p);
                }
            }
        }
        if pos.len() > ids.len() {
            return Err("an image's tokens run past the end of the prompt".into());
        }
        next = max + 1;
        st = ed + gt * gh * gw;
    }
    for i in 0..(ids.len() - st) as u32 {
        pos.push([next + i; 3]);
    }
    let max = pos.iter().flatten().copied().max().unwrap_or(0) as i64;
    Ok((pos, max + 1 - ids.len() as i64))
}
