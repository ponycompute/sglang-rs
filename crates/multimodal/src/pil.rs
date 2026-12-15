//! The parts of Pillow that `transformers`' slow image processors go
//! through, ported so the pixels come out the same: decoding to RGB as
//! `Image.convert("RGB")` does, and `Image.resize` with the bicubic filter
//! (`libImaging/Resample.c`: separable two-pass resampling in 8-bit fixed
//! point, each pass rounded and clipped to 8 bits).

use image::DynamicImage;

/// An 8-bit RGB image, rows top to bottom, `[r, g, b]` per pixel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl RgbImage {
    pub fn new(width: usize, height: usize, data: Vec<u8>) -> Self {
        assert_eq!(data.len(), width * height * 3, "RGB data size");
        RgbImage {
            width,
            height,
            data,
        }
    }
}

/// Converts a decoded image to RGB as Pillow's `convert("RGB")` does
/// (what `transformers`' `convert_to_rgb` calls): alpha is dropped, gray is
/// copied to the three channels, a palette is looked up (the PNG decoder
/// expands it). For 16-bit images Pillow reads colour as the high byte of
/// each sample (`RGB;16B`) and clips 16-bit gray (`I;16`) at 255.
pub fn to_rgb(img: &DynamicImage) -> Result<RgbImage, String> {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let mut out = Vec::with_capacity(w * h * 3);
    match img {
        DynamicImage::ImageRgb8(b) => out.extend_from_slice(b.as_raw()),
        DynamicImage::ImageRgba8(b) => {
            for p in b.as_raw().chunks_exact(4) {
                out.extend_from_slice(&p[..3]);
            }
        }
        DynamicImage::ImageLuma8(b) => {
            for &l in b.as_raw() {
                out.extend_from_slice(&[l, l, l]);
            }
        }
        DynamicImage::ImageLumaA8(b) => {
            for p in b.as_raw().chunks_exact(2) {
                out.extend_from_slice(&[p[0], p[0], p[0]]);
            }
        }
        DynamicImage::ImageRgb16(b) => out.extend(b.as_raw().iter().map(|&v| (v >> 8) as u8)),
        DynamicImage::ImageRgba16(b) => {
            for p in b.as_raw().chunks_exact(4) {
                out.extend(p[..3].iter().map(|&v| (v >> 8) as u8));
            }
        }
        DynamicImage::ImageLuma16(b) => {
            for &l in b.as_raw() {
                let l = l.min(255) as u8;
                out.extend_from_slice(&[l, l, l]);
            }
        }
        DynamicImage::ImageLumaA16(b) => {
            for p in b.as_raw().chunks_exact(2) {
                let l = p[0].min(255) as u8;
                out.extend_from_slice(&[l, l, l]);
            }
        }
        other => return Err(format!("unsupported pixel format {:?}", other.color())),
    }
    Ok(RgbImage::new(w, h, out))
}

/// Fixed-point bits of the 8-bit resampler (`PRECISION_BITS`).
const PRECISION_BITS: u32 = 32 - 8 - 2;

/// Pillow's `bicubic_filter` (a = -0.5), support 2.
fn bicubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// The resampling weights of one axis (`precompute_coeffs` followed by
/// `normalize_coeffs_8bpc`): per output pixel, the first input pixel, the
/// number of input pixels, and the fixed-point weights.
struct Coeffs {
    ksize: usize,
    bounds: Vec<(usize, usize)>,
    kk: Vec<i32>,
}

fn coeffs(in_size: usize, out_size: usize) -> Coeffs {
    // The box is the whole input (`in0 = 0`, `in1 = in_size`, as floats).
    let in0 = 0.0f32;
    let in1 = in_size as f32;
    let scale = (in1 - in0) as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = 2.0 * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let mut bounds = Vec::with_capacity(out_size);
    let mut kk = vec![0i32; out_size * ksize];
    let mut k = vec![0f64; ksize];
    for xx in 0..out_size {
        let center = in0 as f64 + (xx as f64 + 0.5) * scale;
        let ss = 1.0 / filterscale;
        // C's `(int)` truncates toward zero.
        let xmin = ((center - support + 0.5) as i64).max(0);
        let xmax = ((center + support + 0.5) as i64).min(in_size as i64) - xmin;
        let n = xmax.max(0) as usize;
        let mut ww = 0.0;
        for (x, kx) in k.iter_mut().enumerate().take(n) {
            let w = bicubic(((x as i64 + xmin) as f64 - center + 0.5) * ss);
            *kx = w;
            ww += w;
        }
        for x in 0..n {
            let v = if ww != 0.0 { k[x] / ww } else { k[x] };
            let f = v * (1u32 << PRECISION_BITS) as f64;
            kk[xx * ksize + x] = if v < 0.0 {
                (-0.5 + f) as i32
            } else {
                (0.5 + f) as i32
            };
        }
        bounds.push((xmin as usize, n));
    }
    Coeffs { ksize, bounds, kk }
}

/// `clip8`: the fixed-point sum's integer part, clamped to `0..=255`.
fn clip8(v: i32) -> u8 {
    (v >> PRECISION_BITS).clamp(0, 255) as u8
}

/// `Image.resize((width, height), Image.BICUBIC)` on an RGB image, as
/// Pillow computes it: a horizontal pass when the width changes, then a
/// vertical pass when the height changes, each to 8 bits.
pub fn resize_bicubic(img: &RgbImage, width: usize, height: usize) -> RgbImage {
    let mut cur = img.clone();
    if width != cur.width {
        let c = coeffs(cur.width, width);
        let mut out = vec![0u8; width * cur.height * 3];
        for y in 0..cur.height {
            let row = &cur.data[y * cur.width * 3..(y + 1) * cur.width * 3];
            for (xx, &(xmin, n)) in c.bounds.iter().enumerate() {
                let k = &c.kk[xx * c.ksize..xx * c.ksize + n];
                let mut ss = [1i32 << (PRECISION_BITS - 1); 3];
                for (x, &kx) in k.iter().enumerate() {
                    let p = &row[(xmin + x) * 3..(xmin + x) * 3 + 3];
                    for ch in 0..3 {
                        ss[ch] += p[ch] as i32 * kx;
                    }
                }
                for ch in 0..3 {
                    out[(y * width + xx) * 3 + ch] = clip8(ss[ch]);
                }
            }
        }
        cur = RgbImage::new(width, cur.height, out);
    }
    if height != cur.height {
        let c = coeffs(cur.height, height);
        let w = cur.width;
        let mut out = vec![0u8; w * height * 3];
        for (yy, &(ymin, n)) in c.bounds.iter().enumerate() {
            let k = &c.kk[yy * c.ksize..yy * c.ksize + n];
            for xx in 0..w {
                let mut ss = [1i32 << (PRECISION_BITS - 1); 3];
                for (y, &ky) in k.iter().enumerate() {
                    let p = &cur.data[((ymin + y) * w + xx) * 3..((ymin + y) * w + xx) * 3 + 3];
                    for ch in 0..3 {
                        ss[ch] += p[ch] as i32 * ky;
                    }
                }
                for ch in 0..3 {
                    out[(yy * w + xx) * 3 + ch] = clip8(ss[ch]);
                }
            }
        }
        cur = RgbImage::new(w, height, out);
    }
    cur
}
