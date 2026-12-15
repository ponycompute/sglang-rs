//! A request's images and videos on their way through the scheduler
//! (SGLang's `MultimodalDataItem` and `MultimodalInputs` in
//! `managers/req_types.py`, the padding in `managers/mm_utils.py`, and
//! `get_rope_index` in `multimodal/mrope_rope_index.py`).
//!
//! The prefix cache keys on token ids, and every `<|image_pad|>` has the same
//! id, so two prompts with different images would share a cached prefix. As
//! in SGLang, the scheduler instead sees each item's tokens replaced by pad
//! values derived from a hash of the item (`pad_input_ids`): equal items
//! give equal keys, different items part at their first token. SGLang's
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

/// What a [`MediaItem`] is (SGLang's `Modality`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Modality {
    Image,
    Video,
}

/// One preprocessed image or video (SGLang's `MultimodalDataItem` of
/// modality IMAGE or VIDEO).
#[derive(Debug, Clone)]
pub struct MediaItem {
    /// `[grid_t * grid_h * grid_w, 3 * temporal_patch * patch^2]` floats
    /// (`pixel_values` or `pixel_values_videos`).
    pub pixel_values: Arc<Vec<f32>>,
    pub grid_thw: [usize; 3],
    pub modality: Modality,
    /// A video's seconds per temporal patch (Qwen2.5-VL's
    /// `second_per_grid_ts`: `temporal_patch_size / fps`); 0 for an image.
    pub second_per_grid_t: f32,
    /// SHA-256 of the modality, grid and pixel values: the item's identity
    /// for the prefix cache (SGLang hashes the processed feature tensor).
    pub identity: [u8; 32],
}

impl MediaItem {
    /// A preprocessed image.
    pub fn new(pixel_values: Vec<f32>, grid_thw: [usize; 3]) -> Self {
        Self::build(pixel_values, grid_thw, Modality::Image, 0.0)
    }

    /// A preprocessed video whose temporal patches span `second_per_grid_t`
    /// seconds each.
    pub fn video(pixel_values: Vec<f32>, grid_thw: [usize; 3], second_per_grid_t: f32) -> Self {
        Self::build(pixel_values, grid_thw, Modality::Video, second_per_grid_t)
    }

    fn build(
        pixel_values: Vec<f32>,
        grid_thw: [usize; 3],
        modality: Modality,
        second_per_grid_t: f32,
    ) -> Self {
        let mut h = Sha256::new();
        match modality {
            Modality::Image => h.update(b"sglang-rs-image-v1"),
            Modality::Video => {
                h.update(b"sglang-rs-video-v1");
                h.update(second_per_grid_t.to_le_bytes());
            }
        }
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
        MediaItem {
            pixel_values: Arc::new(pixel_values),
            grid_thw,
            modality,
            second_per_grid_t,
            identity: h.finalize().into(),
        }
    }

    /// The number of LLM tokens (`<|image_pad|>` or `<|video_pad|>`) the
    /// item becomes.
    pub fn num_tokens(&self, merge_size: usize) -> usize {
        self.grid_thw.iter().product::<usize>() / (merge_size * merge_size)
    }

    /// The item's pad values (SGLang's `_compute_pad_values`: SHA-256 of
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

/// The images and videos of one request and where their tokens are
/// (SGLang's `MultimodalInputs`).
#[derive(Debug, Clone, Default)]
pub struct MultimodalInputs {
    /// In prompt order.
    pub items: Vec<MediaItem>,
    /// The prompt positions of each item's tokens.
    pub offsets: Vec<Range<usize>>,
}

impl MultimodalInputs {
    /// The prompt with each item's tokens replaced by the cycle of its pad
    /// values (SGLang's `pad_mm_tokens` / `build_padded_input_ids`): the
    /// token ids the scheduler and the prefix cache see.
    pub fn pad_input_ids(&self, ids: &[u32]) -> Vec<u32> {
        let mut out = ids.to_vec();
        for (img, r) in self.items.iter().zip(&self.offsets) {
            let pads = img.pad_values();
            let end = r.end.min(out.len());
            for (i, p) in (r.start..end).enumerate() {
                out[p] = pads[i % PAD_CYCLE];
            }
        }
        out
    }

    /// The cache namespace the padded tokens alone cannot provide (SGLang's
    /// `media_kv_namespace_identities`): the trailing items whose spans
    /// hold a whole cycle of pad values are told apart by their tokens; the
    /// rest, up to the last item that does not, are named here.
    pub fn cache_namespace(&self) -> Option<String> {
        let mut leading = self.items.len();
        for r in self.offsets.iter().rev() {
            if r.len() < PAD_CYCLE {
                break;
            }
            leading -= 1;
        }
        (leading > 0).then(|| {
            let ids: Vec<String> = self.items[..leading]
                .iter()
                .map(MediaItem::identity_hex)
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
    let (out, runs) = expand_media_tokens(ids, image_token_id, counts, None, &[])?;
    Ok((out, runs.into_iter().map(|r| r.span).collect()))
}

/// One expanded placeholder run (see [`expand_media_tokens`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlaceholderRun {
    pub modality: Modality,
    /// The item's index among those of its modality.
    pub index: usize,
    /// The item's tokens in the expanded prompt.
    pub span: Range<usize>,
}

/// Expands every placeholder run of a tokenized prompt to its item's token
/// count, as `Qwen2VLProcessor` does to `<|image_pad|>` and
/// `<|video_pad|>`: runs of `image_token_id` take the images' counts in
/// order, runs of `video_token_id` the videos'. Returns the new ids and the
/// runs in prompt order.
pub fn expand_media_tokens(
    ids: &[u32],
    image_token_id: u32,
    image_counts: &[usize],
    video_token_id: Option<u32>,
    video_counts: &[usize],
) -> Result<(Vec<u32>, Vec<PlaceholderRun>), String> {
    if video_token_id.is_none() && !video_counts.is_empty() {
        return Err("this model does not take videos".into());
    }
    let total = image_counts.iter().chain(video_counts).sum::<usize>();
    let mut out = Vec::with_capacity(ids.len() + total);
    let mut runs = Vec::with_capacity(image_counts.len() + video_counts.len());
    let mut seen = [0usize; 2];
    let mut i = 0;
    while i < ids.len() {
        let t = ids[i];
        let (modality, counts, name) = if t == image_token_id {
            (Modality::Image, image_counts, "image")
        } else if Some(t) == video_token_id {
            (Modality::Video, video_counts, "video")
        } else {
            out.push(t);
            i += 1;
            continue;
        };
        while i < ids.len() && ids[i] == t {
            i += 1;
        }
        let k = &mut seen[modality as usize];
        let n = *counts.get(*k).ok_or_else(|| {
            format!(
                "the prompt has more {name} placeholders than the {} {name}(s) given",
                counts.len()
            )
        })?;
        runs.push(PlaceholderRun {
            modality,
            index: *k,
            span: out.len()..out.len() + n,
        });
        *k += 1;
        out.extend(std::iter::repeat_n(t, n));
    }
    for (name, got, counts) in [
        ("image", seen[0], image_counts),
        ("video", seen[1], video_counts),
    ] {
        if got != counts.len() {
            return Err(format!(
                "the prompt has {got} {name} placeholder(s) for {} {name}(s)",
                counts.len()
            ));
        }
    }
    Ok((out, runs))
}

/// What M-RoPE needs of an image or video, in prompt order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MropeItem {
    pub modality: Modality,
    pub grid_thw: [usize; 3],
    /// Qwen2.5-VL's seconds per temporal patch (0 for an image).
    pub second_per_grid_t: f32,
}

/// The model's side of `get_rope_index`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MropeSpec {
    pub image_token_id: u32,
    pub video_token_id: Option<u32>,
    pub vision_start_token_id: u32,
    pub merge_size: usize,
    /// Qwen2.5-VL's `vision_config.tokens_per_second`; `None` for Qwen2-VL,
    /// whose temporal position is the temporal patch's index.
    pub tokens_per_second: Option<f32>,
}

/// M-RoPE positions of a prompt with images (`get_rope_index` for
/// `qwen2_vl` images; see [`mrope_positions_media`]).
pub fn mrope_positions(
    ids: &[u32],
    image_token_id: u32,
    vision_start_token_id: u32,
    grids: &[[usize; 3]],
    merge_size: usize,
) -> Result<(Vec<[u32; 3]>, i64), String> {
    let items: Vec<MropeItem> = grids
        .iter()
        .map(|&grid_thw| MropeItem {
            modality: Modality::Image,
            grid_thw,
            second_per_grid_t: 0.0,
        })
        .collect();
    let spec = MropeSpec {
        image_token_id,
        video_token_id: None,
        vision_start_token_id,
        merge_size,
        tokens_per_second: None,
    };
    mrope_positions_media(ids, &items, &spec)
}

/// M-RoPE positions of a prompt with images and videos (SGLang's
/// `MRotaryEmbedding.get_rope_index` for `qwen2_vl` and `qwen2_5_vl`): text
/// tokens advance all three axes together; an item's tokens take `(t, h,
/// w)` grid coordinates (merged patches) offset by the position after the
/// text before it, and the text after it resumes one past the largest
/// position so far. The temporal coordinate is the temporal patch's index
/// (Qwen2-VL) or, with `tokens_per_second` (Qwen2.5-VL), `t *
/// second_per_grid_t * tokens_per_second` in float32 truncated, as SGLang
/// computes it (`transformers` 4.57 casts `second_per_grid_t` to an integer
/// first, which agrees for whole seconds, as with the default 2 fps).
/// Returns the `[t, h, w]` position of every prompt token and the delta
/// (`max + 1 - len`) that later tokens add to their index.
pub fn mrope_positions_media(
    ids: &[u32],
    items: &[MropeItem],
    spec: &MropeSpec,
) -> Result<(Vec<[u32; 3]>, i64), String> {
    let token = |m: Modality| match m {
        Modality::Image => Some(spec.image_token_id),
        Modality::Video => spec.video_token_id,
    };
    for (m, name) in [(Modality::Image, "image"), (Modality::Video, "video")] {
        let given = items.iter().filter(|i| i.modality == m).count();
        let found = token(m).map_or(0, |t| {
            ids.windows(2)
                .filter(|w| w[0] == spec.vision_start_token_id && w[1] == t)
                .count()
        });
        if found != given {
            return Err(format!(
                "the prompt has {found} {name}(s) after vision-start tokens, {given} were given"
            ));
        }
    }
    let merge = spec.merge_size;
    let mut pos: Vec<[u32; 3]> = Vec::with_capacity(ids.len());
    let mut next = 0u32;
    let mut st = 0usize;
    for item in items {
        let tok = token(item.modality).ok_or("this model does not take videos")?;
        let ed = ids[st..]
            .iter()
            .position(|&t| t == tok)
            .map(|p| p + st)
            .ok_or("an item's tokens are missing from the prompt")?;
        for i in 0..(ed - st) as u32 {
            pos.push([next + i; 3]);
        }
        let base = next + (ed - st) as u32;
        let g = item.grid_thw;
        let (gt, gh, gw) = (g[0], g[1] / merge, g[2] / merge);
        let mut max = 0;
        for t in 0..gt {
            let tt = match spec.tokens_per_second {
                Some(tps) => ((t as f32 * item.second_per_grid_t) * tps) as i64 as u32,
                None => t as u32,
            };
            for h in 0..gh {
                for w in 0..gw {
                    let p = [base + tt, base + h as u32, base + w as u32];
                    max = max.max(p[0]).max(p[1]).max(p[2]);
                    pos.push(p);
                }
            }
        }
        if pos.len() > ids.len() {
            return Err("an item's tokens run past the end of the prompt".into());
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
