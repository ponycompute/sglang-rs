//! The Qwen2-VL / Qwen2.5-VL image processor: `transformers`'
//! `Qwen2VLImageProcessor` (the slow, PIL path that SGLang's
//! `QwenVLImageProcessor` wraps): `smart_resize`, a bicubic resize, rescale
//! and normalize with the OpenAI CLIP mean and std, the frame repeated to the
//! temporal patch size, and patches flattened in the order the vision tower
//! and its patch merger read them.

use serde_json::Value;

use crate::pil::{resize_bicubic, RgbImage};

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
        let num = |k: &str| v.get(k).and_then(Value::as_u64).map(|x| x as usize);
        let size = |k: &str| {
            v.get("size")
                .and_then(|s| s.get(k))
                .and_then(Value::as_u64)
                .map(|x| x as usize)
        };
        if let Some(x) = num("patch_size") {
            p.patch_size = x;
        }
        if let Some(x) = num("temporal_patch_size") {
            p.temporal_patch_size = x;
        }
        if let Some(x) = num("merge_size") {
            p.merge_size = x;
        }
        if let Some(x) = num("min_pixels").or_else(|| size("shortest_edge")) {
            p.min_pixels = x;
        }
        if let Some(x) = num("max_pixels").or_else(|| size("longest_edge")) {
            p.max_pixels = x;
        }
        let triple = |k: &str| -> Option<[f32; 3]> {
            let a = v.get(k)?.as_array()?;
            (a.len() == 3).then(|| [0, 1, 2].map(|i| a[i].as_f64().unwrap_or(0.0) as f32))
        };
        if let Some(m) = triple("image_mean") {
            p.image_mean = m;
        }
        if let Some(s) = triple("image_std") {
            p.image_std = s;
        }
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
