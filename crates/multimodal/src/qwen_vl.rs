//! The Qwen2-VL / Qwen2.5-VL image and video processors: `transformers`'
//! `Qwen2VLImageProcessor` (the slow, PIL path that SGLang's
//! `QwenVLImageProcessor` wraps) and `Qwen2VLVideoProcessor` (torchvision):
//! `smart_resize`, a bicubic resize, rescale and normalize with the OpenAI
//! CLIP mean and std, frames grouped into temporal patches (an image's one
//! frame repeated), and patches flattened in the order the vision tower and
//! its patch merger read them.

use serde_json::Value;

use crate::pil::{resize_bicubic, resize_bicubic_torch, RgbImage};

/// `OPENAI_CLIP_MEAN` / `OPENAI_CLIP_STD`, as Python floats (numpy turns
/// them into float32 from the double).
const CLIP_MEAN: [f64; 3] = [0.48145466, 0.4578275, 0.40821073];
const CLIP_STD: [f64; 3] = [0.26862954, 0.26130258, 0.27577711];

/// Settings of `Qwen2VLImageProcessor` (`preprocessor_config.json`).
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen2VlImageProcessor {
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub merge_size: usize,
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
}

/// One processed image: `pixel_values` is `[grid_t * grid_h * grid_w,
/// 3 * temporal_patch_size * patch_size^2]`, row-major.
#[derive(Debug, Clone, PartialEq)]
pub struct ProcessedImage {
    pub pixel_values: Vec<f32>,
    pub grid_thw: [usize; 3],
    /// The size the image was resized to.
    pub resized: RgbImage,
}

impl Default for Qwen2VlImageProcessor {
    fn default() -> Self {
        Qwen2VlImageProcessor {
            patch_size: 14,
            temporal_patch_size: 2,
            merge_size: 2,
            min_pixels: 56 * 56,
            max_pixels: 28 * 28 * 1280,
            image_mean: CLIP_MEAN.map(|x| x as f32),
            image_std: CLIP_STD.map(|x| x as f32),
        }
    }
}

/// `smart_resize`: the size nearest to `(height, width)` whose sides are
/// multiples of `factor` and whose area is within `[min_pixels,
/// max_pixels]`, keeping the aspect ratio. Python's `round` rounds halves
/// to even, so this does too.
pub fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize), String> {
    let (h, w, f) = (height as f64, width as f64, factor as f64);
    let ratio = h.max(w) / h.min(w);
    if ratio > 200.0 {
        return Err(format!(
            "absolute aspect ratio must be smaller than 200, got {ratio:?}"
        ));
    }
    let mut h_bar = (h / f).round_ties_even() * f;
    let mut w_bar = (w / f).round_ties_even() * f;
    if h_bar * w_bar > max_pixels as f64 {
        let beta = ((h * w) / max_pixels as f64).sqrt();
        h_bar = f.max((h / beta / f).floor() * f);
        w_bar = f.max((w / beta / f).floor() * f);
    } else if h_bar * w_bar < min_pixels as f64 {
        let beta = (min_pixels as f64 / (h * w)).sqrt();
        h_bar = (h * beta / f).ceil() * f;
        w_bar = (w * beta / f).ceil() * f;
    }
    Ok((h_bar as usize, w_bar as usize))
}

impl Qwen2VlImageProcessor {
    /// Reads `preprocessor_config.json`. As in `transformers`, `min_pixels`
    /// and `max_pixels` set the area bounds (`size`'s `shortest_edge` and
    /// `longest_edge` are read when they are missing).
    pub fn from_config(v: &Value) -> Self {
        let mut p = Self::default();
        let k = ConfigKeys::read(v);
        p.patch_size = k.patch_size.unwrap_or(p.patch_size);
        p.temporal_patch_size = k.temporal_patch_size.unwrap_or(p.temporal_patch_size);
        p.merge_size = k.merge_size.unwrap_or(p.merge_size);
        p.min_pixels = k.min_pixels.unwrap_or(p.min_pixels);
        p.max_pixels = k.max_pixels.unwrap_or(p.max_pixels);
        p.image_mean = k.image_mean.unwrap_or(p.image_mean);
        p.image_std = k.image_std.unwrap_or(p.image_std);
        p
    }

    /// Floats per patch row of `pixel_values`.
    pub fn patch_dim(&self) -> usize {
        3 * self.temporal_patch_size * self.patch_size * self.patch_size
    }

    /// The `(height, width)` an image is resized to.
    pub fn target_size(&self, height: usize, width: usize) -> Result<(usize, usize), String> {
        smart_resize(
            height,
            width,
            self.patch_size * self.merge_size,
            self.min_pixels,
            self.max_pixels,
        )
    }

    /// `Qwen2VLImageProcessor._preprocess` for one image.
    pub fn preprocess(&self, img: &RgbImage) -> Result<ProcessedImage, String> {
        if img.width == 0 || img.height == 0 {
            return Err("the image is empty".into());
        }
        let (h, w) = self.target_size(img.height, img.width)?;
        let resized = if (h, w) == (img.height, img.width) {
            img.clone()
        } else {
            resize_bicubic(img, w, h)
        };
        // rescale: float64 times 1/255, then float32; normalize in float32.
        let scale = 1.0f64 / 255.0;
        let norm: Vec<f32> = resized
            .data
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let c = i % 3;
                ((v as f64 * scale) as f32 - self.image_mean[c]) / self.image_std[c]
            })
            .collect();
        let (ps, tps, m) = (self.patch_size, self.temporal_patch_size, self.merge_size);
        let (gh, gw) = (h / ps, w / ps);
        // One frame, repeated to fill the temporal patch.
        let grid_t = 1;
        let dim = self.patch_dim();
        let mut out = Vec::with_capacity(grid_t * gh * gw * dim);
        // patches.reshape(t, tps, C, gh/m, m, ps, gw/m, m, ps)
        //   .transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
        for bh in 0..gh / m {
            for bw in 0..gw / m {
                for mh in 0..m {
                    for mw in 0..m {
                        for c in 0..3 {
                            for _ in 0..tps {
                                for py in 0..ps {
                                    let y = (bh * m + mh) * ps + py;
                                    for px in 0..ps {
                                        let x = (bw * m + mw) * ps + px;
                                        out.push(norm[(y * w + x) * 3 + c]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(ProcessedImage {
            pixel_values: out,
            grid_thw: [grid_t, gh, gw],
            resized,
        })
    }

    /// The number of `<|image_pad|>` tokens an image of this grid stands
    /// for (`grid_t * grid_h * grid_w / merge_size^2`).
    pub fn num_tokens(&self, grid_thw: [usize; 3]) -> usize {
        grid_thw.iter().product::<usize>() / (self.merge_size * self.merge_size)
    }
}

/// The sizes and normalization of a processor config: `patch_size`,
/// `temporal_patch_size`, `merge_size`, `min_pixels` / `max_pixels` (or
/// `size`'s `shortest_edge` / `longest_edge`), `image_mean`, `image_std`.
struct ConfigKeys {
    patch_size: Option<usize>,
    temporal_patch_size: Option<usize>,
    merge_size: Option<usize>,
    min_pixels: Option<usize>,
    max_pixels: Option<usize>,
    image_mean: Option<[f32; 3]>,
    image_std: Option<[f32; 3]>,
}

impl ConfigKeys {
    fn read(v: &Value) -> Self {
        let num = |k: &str| v.get(k).and_then(Value::as_u64).map(|x| x as usize);
        let size = |k: &str| {
            v.get("size")
                .and_then(|s| s.get(k))
                .and_then(Value::as_u64)
                .map(|x| x as usize)
        };
        let triple = |k: &str| -> Option<[f32; 3]> {
            let a = v.get(k)?.as_array()?;
            (a.len() == 3).then(|| [0, 1, 2].map(|i| a[i].as_f64().unwrap_or(0.0) as f32))
        };
        ConfigKeys {
            patch_size: num("patch_size"),
            temporal_patch_size: num("temporal_patch_size"),
            merge_size: num("merge_size"),
            min_pixels: num("min_pixels").or_else(|| size("shortest_edge")),
            max_pixels: num("max_pixels").or_else(|| size("longest_edge")),
            image_mean: triple("image_mean"),
            image_std: triple("image_std"),
        }
    }
}

/// Settings of `transformers`' `Qwen2VLVideoProcessor`, read from
/// `video_preprocessor_config.json` or, as `transformers` falls back to it,
/// the checkpoint's `preprocessor_config.json` (so a released Qwen2-VL
/// checkpoint's video bounds are its image bounds, `min_pixels` 3136 and
/// `max_pixels` 12845056).
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen2VlVideoProcessor {
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub merge_size: usize,
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    /// `rescale_factor` (1 / 255), folded into the mean and std.
    pub rescale_factor: f64,
}

/// One processed video: `pixel_values` is `[grid_t * grid_h * grid_w,
/// 3 * temporal_patch_size * patch_size^2]`, row-major
/// (`pixel_values_videos`).
#[derive(Debug, Clone, PartialEq)]
pub struct ProcessedVideo {
    pub pixel_values: Vec<f32>,
    pub grid_thw: [usize; 3],
    /// The frames after resizing.
    pub resized: Vec<RgbImage>,
}

impl Default for Qwen2VlVideoProcessor {
    fn default() -> Self {
        Qwen2VlVideoProcessor {
            patch_size: 14,
            temporal_patch_size: 2,
            merge_size: 2,
            min_pixels: 128 * 28 * 28,
            max_pixels: 28 * 28 * 768,
            image_mean: CLIP_MEAN.map(|x| x as f32),
            image_std: CLIP_STD.map(|x| x as f32),
            rescale_factor: 1.0 / 255.0,
        }
    }
}

impl Qwen2VlVideoProcessor {
    /// Reads a video (or image) processor config; missing keys keep the
    /// video processor's defaults (`min_pixels` 128 * 28 * 28, `max_pixels`
    /// 768 * 28 * 28).
    pub fn from_config(v: &Value) -> Self {
        let mut p = Self::default();
        let k = ConfigKeys::read(v);
        p.patch_size = k.patch_size.unwrap_or(p.patch_size);
        p.temporal_patch_size = k.temporal_patch_size.unwrap_or(p.temporal_patch_size);
        p.merge_size = k.merge_size.unwrap_or(p.merge_size);
        p.min_pixels = k.min_pixels.unwrap_or(p.min_pixels);
        p.max_pixels = k.max_pixels.unwrap_or(p.max_pixels);
        p.image_mean = k.image_mean.unwrap_or(p.image_mean);
        p.image_std = k.image_std.unwrap_or(p.image_std);
        if let Some(r) = v.get("rescale_factor").and_then(Value::as_f64) {
            p.rescale_factor = r;
        }
        p
    }

    /// Floats per patch row of `pixel_values`.
    pub fn patch_dim(&self) -> usize {
        3 * self.temporal_patch_size * self.patch_size * self.patch_size
    }

    /// `Qwen2VLVideoProcessor._preprocess` for one video given as frames
    /// (all the same size): each frame resized to `smart_resize` of its size
    /// with torchvision's antialiased bicubic on uint8, rescale and
    /// normalize fused as `(x - mean / rescale) / (std / rescale)` in
    /// float32, the last frame repeated to fill the last temporal patch, and
    /// patches flattened `(t, h / m, w / m, m, m)` by `(c, temporal, y, x)`.
    /// No frame sampling: `do_sample_frames` is off for Qwen2-VL, and SGLang
    /// hands a list of frames over as it is.
    pub fn preprocess(&self, frames: &[RgbImage]) -> Result<ProcessedVideo, String> {
        let first = frames.first().ok_or("a video needs at least one frame")?;
        let (h0, w0) = (first.height, first.width);
        if h0 == 0 || w0 == 0 {
            return Err("the video's frames are empty".into());
        }
        if let Some(f) = frames.iter().find(|f| (f.height, f.width) != (h0, w0)) {
            return Err(format!(
                "a video's frames must have one size: {w0}x{h0} and {}x{}",
                f.width, f.height
            ));
        }
        let (ps, tps, m) = (self.patch_size, self.temporal_patch_size, self.merge_size);
        let (h, w) = smart_resize(h0, w0, ps * m, self.min_pixels, self.max_pixels)?;
        let resized: Vec<RgbImage> = frames
            .iter()
            .map(|f| {
                if (h, w) == (h0, w0) {
                    f.clone()
                } else {
                    resize_bicubic_torch(f, w, h)
                }
            })
            .collect();
        // `torch.tensor(mean) * (1.0 / rescale_factor)` in float32, then
        // `normalize`: `(x - mean) / std` in float32.
        let k = (1.0 / self.rescale_factor) as f32;
        let mean = self.image_mean.map(|x| x * k);
        let std = self.image_std.map(|x| x * k);
        let norm: Vec<Vec<f32>> = resized
            .iter()
            .map(|f| {
                f.data
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| (v as f32 - mean[i % 3]) / std[i % 3])
                    .collect()
            })
            .collect();
        // The last frame repeated `temporal_patch_size - 1` times when the
        // count is not a multiple of it.
        let mut idx: Vec<usize> = (0..frames.len()).collect();
        if idx.len() % tps != 0 {
            idx.extend(std::iter::repeat_n(frames.len() - 1, tps - 1));
        }
        if idx.len() % tps != 0 {
            return Err(format!(
                "{} frames do not fill temporal patches of {tps}",
                frames.len()
            ));
        }
        let (gt, gh, gw) = (idx.len() / tps, h / ps, w / ps);
        let mut out = Vec::with_capacity(gt * gh * gw * self.patch_dim());
        // view(t, tps, C, gh/m, m, ps, gw/m, m, ps)
        //   .permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
        for t in 0..gt {
            for bh in 0..gh / m {
                for bw in 0..gw / m {
                    for mh in 0..m {
                        for mw in 0..m {
                            for c in 0..3 {
                                for tp in 0..tps {
                                    let f = &norm[idx[t * tps + tp]];
                                    for py in 0..ps {
                                        let y = (bh * m + mh) * ps + py;
                                        for px in 0..ps {
                                            let x = (bw * m + mw) * ps + px;
                                            out.push(f[(y * w + x) * 3 + c]);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(ProcessedVideo {
            pixel_values: out,
            grid_thw: [gt, gh, gw],
            resized,
        })
    }

    /// The number of `<|video_pad|>` tokens a video of this grid stands
    /// for.
    pub fn num_tokens(&self, grid_thw: [usize; 3]) -> usize {
        grid_thw.iter().product::<usize>() / (self.merge_size * self.merge_size)
    }
}
