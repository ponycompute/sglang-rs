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

/// Fixed-point bits of Pillow's 8-bit resampler (`PRECISION_BITS`).
const PRECISION_BITS: u32 = 32 - 8 - 2;

/// Whose 8-bit bicubic resampler to follow. Both are separable, two
/// passes in fixed point with the same support and bounds (a = -0.5,
/// support scaled by the downscale factor), each pass rounded and clipped
/// to 8 bits; they differ in the filter's arithmetic and the fixed point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Flavor {
    /// Pillow's `Image.resize(..., BICUBIC)` (`libImaging/Resample.c`):
    /// 22 fractional bits.
    Pillow,
    /// PyTorch's `interpolate(uint8, mode="bicubic", antialias=True)` on
    /// the CPU, as torchvision's `resize` runs it on uint8 frames
    /// (`aten/src/ATen/native/cpu/UpSampleKernel.cpp`:
    /// `_compute_index_ranges_int16_weights`, `basic_loop_aa_horizontal`
    /// and `basic_loop_aa_vertical` for `uint8_t`): int16 weights with as
    /// many fractional bits as the axis's largest weight allows.
    Aten,
}

/// The bicubic filter (a = -0.5), support 2: Pillow's `bicubic_filter`,
/// or ATen's `aa_filter` (`cubic_convolution1` / `cubic_convolution2`),
/// which writes the outer piece with other floating-point steps.
fn bicubic(x: f64, flavor: Flavor) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        match flavor {
            Flavor::Pillow => (((x - 5.0) * x + 8.0) * x - 4.0) * A,
            Flavor::Aten => ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A,
        }
    } else {
        0.0
    }
}

/// The resampling weights of one axis (Pillow's `precompute_coeffs` and
/// `normalize_coeffs_8bpc`; ATen's `_compute_indices_min_size_weights_aa`
/// and the int16 rescale): per output pixel, the first input pixel, the
/// number of input pixels, and the fixed-point weights with `bits`
/// fractional bits.
struct Coeffs {
    ksize: usize,
    bounds: Vec<(usize, usize)>,
    kk: Vec<i32>,
    bits: u32,
}

fn coeffs(in_size: usize, out_size: usize, flavor: Flavor) -> Coeffs {
    // Pillow's box is the whole input (`in0 = 0`, `in1 = in_size`, as
    // floats); ATen's scale is `input_size / output_size` in double. Both
    // come to the same value.
    let scale = in_size as f32 as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = 2.0 * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let mut bounds = Vec::with_capacity(out_size);
    let mut weights = vec![0f64; out_size * ksize];
    let mut wt_max = 0f64;
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let ss = 1.0 / filterscale;
        // C's `(int)` truncates toward zero.
        let xmin = ((center - support + 0.5) as i64).max(0);
        let xmax = ((center + support + 0.5) as i64).min(in_size as i64) - xmin;
        // ATen clips the count to the kernel size ("rare cases ... due to
        // precision"); Pillow's never exceeds it.
        let n = (xmax.max(0) as usize).min(ksize);
        let k = &mut weights[xx * ksize..xx * ksize + n];
        let mut ww = 0.0;
        for (x, kx) in k.iter_mut().enumerate() {
            let w = bicubic(((x as i64 + xmin) as f64 - center + 0.5) * ss, flavor);
            *kx = w;
            ww += w;
        }
        if ww != 0.0 {
            for kx in k.iter_mut() {
                *kx /= ww;
                wt_max = wt_max.max(*kx);
            }
        }
        bounds.push((xmin as usize, n));
    }
    let bits = match flavor {
        Flavor::Pillow => PRECISION_BITS,
        Flavor::Aten => {
            // The most bits that keep the largest weight within int16.
            let mut p = 0;
            while p < 22 {
                if (0.5 + wt_max * (1u32 << (p + 1)) as f64) as i32 >= 1 << 15 {
                    break;
                }
                p += 1;
            }
            p
        }
    };
    let kk = weights
        .iter()
        .map(|&v| {
            let f = v * (1u32 << bits) as f64;
            if f < 0.0 {
                (-0.5 + f) as i32
            } else {
                (0.5 + f) as i32
            }
        })
        .collect();
    Coeffs {
        ksize,
        bounds,
        kk,
        bits,
    }
}

/// The fixed-point sum's integer part, clamped to `0..=255` (Pillow's
/// `clip8`, ATen's `std::clamp(output >> weights_precision, 0, 255)`).
fn clip8(v: i32, bits: u32) -> u8 {
    (v >> bits).clamp(0, 255) as u8
}

/// A horizontal pass when the width changes, then a vertical pass when
/// the height changes, each to 8 bits.
fn resample(img: &RgbImage, width: usize, height: usize, flavor: Flavor) -> RgbImage {
    let mut cur = img.clone();
    if width != cur.width {
        let c = coeffs(cur.width, width, flavor);
        let mut out = vec![0u8; width * cur.height * 3];
        for y in 0..cur.height {
            let row = &cur.data[y * cur.width * 3..(y + 1) * cur.width * 3];
            for (xx, &(xmin, n)) in c.bounds.iter().enumerate() {
                let k = &c.kk[xx * c.ksize..xx * c.ksize + n];
                let mut ss = [1i32 << (c.bits - 1); 3];
                for (x, &kx) in k.iter().enumerate() {
                    let p = &row[(xmin + x) * 3..(xmin + x) * 3 + 3];
                    for ch in 0..3 {
                        ss[ch] += p[ch] as i32 * kx;
                    }
                }
                for ch in 0..3 {
                    out[(y * width + xx) * 3 + ch] = clip8(ss[ch], c.bits);
                }
            }
        }
        cur = RgbImage::new(width, cur.height, out);
    }
    if height != cur.height {
        let c = coeffs(cur.height, height, flavor);
        let w = cur.width;
        let mut out = vec![0u8; w * height * 3];
        for (yy, &(ymin, n)) in c.bounds.iter().enumerate() {
            let k = &c.kk[yy * c.ksize..yy * c.ksize + n];
            for xx in 0..w {
                let mut ss = [1i32 << (c.bits - 1); 3];
                for (y, &ky) in k.iter().enumerate() {
                    let p = &cur.data[((ymin + y) * w + xx) * 3..((ymin + y) * w + xx) * 3 + 3];
                    for ch in 0..3 {
                        ss[ch] += p[ch] as i32 * ky;
                    }
                }
                for ch in 0..3 {
                    out[(yy * w + xx) * 3 + ch] = clip8(ss[ch], c.bits);
                }
            }
        }
        cur = RgbImage::new(w, height, out);
    }
    cur
}

/// `Image.resize((width, height), Image.BICUBIC)` on an RGB image, as
/// Pillow computes it.
pub fn resize_bicubic(img: &RgbImage, width: usize, height: usize) -> RgbImage {
    resample(img, width, height, Flavor::Pillow)
}

/// torchvision's `resize(..., BICUBIC, antialias=True)` of a uint8 frame
/// on the CPU (what `transformers`' video processors run): PyTorch's
/// separable uint8 kernel with int16 weights, as it runs without AVX2 (the
/// AVX2 kernel x86 CPUs take uses the same weights and integer sums; not
/// checked here, on an ARM CPU).
pub fn resize_bicubic_torch(img: &RgbImage, width: usize, height: usize) -> RgbImage {
    resample(img, width, height, Flavor::Aten)
}
