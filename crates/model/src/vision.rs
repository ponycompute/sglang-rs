//! Qwen2-VL's vision tower and patch merger (`transformers`'
//! `Qwen2VisionTransformerPretrainedModel`, SGLang's
//! `Qwen2VisionTransformer` in `models/qwen2_vl.py`): a patch embedding
//! (the checkpoint's Conv3d, whose kernel equals its stride, applied as a
//! linear layer over each flattened patch), pre-norm blocks of LayerNorm,
//! full attention within each image (or video frame, SGLang's
//! `cu_seqlens`) with a 2-D rotary embedding over the patch's row and
//! column, and a QuickGELU MLP; then the merger: LayerNorm, each 2x2 window
//! of patches concatenated, and a GELU MLP into the language model's width.
//! Patches arrive in the image processor's order, which already groups each
//! merge window together.

use candle_core::{Device, Module, Result, Tensor};
use candle_nn::{Linear, VarBuilder};

use crate::llama::layer_norm;
use crate::VisionConfig;

/// LayerNorm epsilon of the tower and the merger.
const EPS: f32 = 1e-6;

/// What a randomly initialised weight is drawn as.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Init {
    /// Normal with this scale.
    Normal(f32),
    /// A norm weight: one plus a small normal.
    NormWeight,
}

/// The tower's sizes, resolved from a `vision_config`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Dims {
    pub width: usize,
    pub out: usize,
    pub mlp: usize,
    pub heads: usize,
    pub depth: usize,
    pub merge: usize,
    pub patch_dim: usize,
}

impl Dims {
    pub fn of(vc: &VisionConfig, text_hidden: usize) -> Self {
        let width = vc.embed_dim.unwrap_or(1280);
        Dims {
            width,
            out: vc.hidden_size.unwrap_or(text_hidden),
            mlp: (width as f64 * vc.mlp_ratio.unwrap_or(4.0)) as usize,
            heads: vc.num_heads,
            depth: vc.depth,
            merge: vc.spatial_merge_size,
            patch_dim: vc.in_channels * vc.temporal_patch_size * vc.patch_size * vc.patch_size,
        }
    }
}

/// Checkpoint names (under `visual.`), shapes and initialisation of the
/// tower's weights, in the order `Llama::random_weights` draws them.
pub(crate) fn weight_specs(
    vc: &VisionConfig,
    text_hidden: usize,
) -> Vec<(String, Vec<usize>, Init)> {
    let d = Dims::of(vc, text_hidden);
    let w = |n: usize| Init::Normal((1.0 / n as f32).sqrt());
    let b = Init::Normal(0.1);
    let mut v = vec![(
        "patch_embed.proj.weight".to_string(),
        vec![
            d.width,
            vc.in_channels,
            vc.temporal_patch_size,
            vc.patch_size,
            vc.patch_size,
        ],
        w(d.patch_dim),
    )];
    for i in 0..d.depth {
        let p = format!("blocks.{i}");
        for n in ["norm1", "norm2"] {
            v.push((format!("{p}.{n}.weight"), vec![d.width], Init::NormWeight));
            v.push((format!("{p}.{n}.bias"), vec![d.width], b));
        }
        for (name, out, inp) in [
            ("attn.qkv", 3 * d.width, d.width),
            ("attn.proj", d.width, d.width),
            ("mlp.fc1", d.mlp, d.width),
            ("mlp.fc2", d.width, d.mlp),
        ] {
            v.push((format!("{p}.{name}.weight"), vec![out, inp], w(inp)));
            v.push((format!("{p}.{name}.bias"), vec![out], b));
        }
    }
    let m = d.width * d.merge * d.merge;
    v.push(("merger.ln_q.weight".into(), vec![d.width], Init::NormWeight));
    v.push(("merger.ln_q.bias".into(), vec![d.width], b));
    v.push(("merger.mlp.0.weight".into(), vec![m, m], w(m)));
    v.push(("merger.mlp.0.bias".into(), vec![m], b));
    v.push(("merger.mlp.2.weight".into(), vec![d.out, m], w(m)));
    v.push(("merger.mlp.2.bias".into(), vec![d.out], b));
    v
}

struct Ln {
    w: Tensor,
    b: Tensor,
}

impl Ln {
    fn load(vb: &VarBuilder, n: usize) -> Result<Self> {
        Ok(Ln {
            w: vb.get(n, "weight")?,
            b: vb.get(n, "bias")?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        layer_norm(x, EPS)?
            .broadcast_mul(&self.w)?
            .broadcast_add(&self.b)
    }
}

fn linear(vb: &VarBuilder, inp: usize, out: usize) -> Result<Linear> {
    Ok(Linear::new(
        vb.get((out, inp), "weight")?,
        Some(vb.get(out, "bias")?),
    ))
}

struct Block {
    norm1: Ln,
    norm2: Ln,
    qkv: Linear,
    proj: Linear,
    fc1: Linear,
    fc2: Linear,
}

/// The vision tower and merger of a Qwen2-VL checkpoint.
pub(crate) struct VisionTower {
    dims: Dims,
    patch_embed: Linear,
    blocks: Vec<Block>,
    ln_q: Ln,
    merger_fc1: Linear,
    merger_fc2: Linear,
    /// Rotary inverse frequencies of each half (row, column) of a head.
    inv_freq: Vec<f32>,
    device: Device,
}

impl VisionTower {
    /// Loads the tower from `vb` (the `visual` prefix).
    pub fn load(vb: VarBuilder, vc: &VisionConfig, text_hidden: usize) -> Result<Self> {
        let d = Dims::of(vc, text_hidden);
        if d.width % d.heads != 0 || (d.width / d.heads) % 4 != 0 {
            return Err(candle_core::Error::Msg(format!(
                "vision width {} must split into {} heads of a size divisible by 4",
                d.width, d.heads
            )));
        }
        if let Some(act) = vc.hidden_act.as_deref().filter(|a| *a != "quick_gelu") {
            return Err(candle_core::Error::Msg(format!(
                "Qwen2-VL vision activation {act:?} is not supported (quick_gelu is)"
            )));
        }
        let conv = vb.get(
            (
                d.width,
                vc.in_channels,
                vc.temporal_patch_size,
                vc.patch_size,
                vc.patch_size,
            ),
            "patch_embed.proj.weight",
        )?;
        let patch_embed = Linear::new(conv.reshape((d.width, d.patch_dim))?, None);
        let mut blocks = Vec::with_capacity(d.depth);
        for i in 0..d.depth {
            let b = vb.pp(format!("blocks.{i}"));
            blocks.push(Block {
                norm1: Ln::load(&b.pp("norm1"), d.width)?,
                norm2: Ln::load(&b.pp("norm2"), d.width)?,
                qkv: linear(&b.pp("attn.qkv"), d.width, 3 * d.width)?,
                proj: linear(&b.pp("attn.proj"), d.width, d.width)?,
                fc1: linear(&b.pp("mlp.fc1"), d.width, d.mlp)?,
                fc2: linear(&b.pp("mlp.fc2"), d.mlp, d.width)?,
            });
        }
        let m = vb.pp("merger");
        let wide = d.width * d.merge * d.merge;
        // `VisionRotaryEmbedding(head_dim // 2)`, in float32 as torch has it.
        let dim = d.width / d.heads / 2;
        let inv_freq = (0..dim / 2)
            .map(|i| 1.0f32 / 10000f32.powf((2 * i) as f32 / dim as f32))
            .collect();
        Ok(VisionTower {
            ln_q: Ln::load(&m.pp("ln_q"), d.width)?,
            merger_fc1: linear(&m.pp("mlp.0"), wide, wide)?,
            merger_fc2: linear(&m.pp("mlp.2"), wide, d.out)?,
            patch_embed,
            blocks,
            inv_freq,
            device: vb.device().clone(),
            dims: d,
        })
    }

    /// Floats per patch of `pixel_values`.
    pub fn patch_dim(&self) -> usize {
        self.dims.patch_dim
    }

    /// The width of the embeddings it returns.
    pub fn out_dim(&self) -> usize {
        self.dims.out
    }

    /// The cos and sin of each patch's rotary angles, `[n, head_dim / 2]`:
    /// the row frequencies then the column frequencies (`rot_pos_emb`).
    fn rotary(&self, grid: [usize; 3]) -> Result<(Tensor, Tensor)> {
        let m = self.dims.merge;
        let (gt, gh, gw) = (grid[0], grid[1], grid[2]);
        let q = self.inv_freq.len();
        let mut cos = Vec::with_capacity(gt * gh * gw * 2 * q);
        let mut sin = Vec::with_capacity(cos.capacity());
        for _ in 0..gt {
            for bh in 0..gh / m {
                for bw in 0..gw / m {
                    for mh in 0..m {
                        for mw in 0..m {
                            for p in [bh * m + mh, bw * m + mw] {
                                for &f in &self.inv_freq {
                                    let a = p as f32 * f;
                                    cos.push(a.cos());
                                    sin.push(a.sin());
                                }
                            }
                        }
                    }
                }
            }
        }
        let n = gt * gh * gw;
        Ok((
            Tensor::from_vec(cos, (n, 2 * q), &self.device)?,
            Tensor::from_vec(sin, (n, 2 * q), &self.device)?,
        ))
    }

    /// One image's (or video's) patches, `[t * h * w, patch_dim]`, to its
    /// LLM embeddings, `[t * h * w / merge^2, out]`.
    pub fn forward(&self, pixels: &[f32], grid: [usize; 3]) -> Result<Tensor> {
        let d = &self.dims;
        let n: usize = grid.iter().product();
        if pixels.len() != n * d.patch_dim || grid[1] % d.merge != 0 || grid[2] % d.merge != 0 {
            return Err(candle_core::Error::Msg(format!(
                "pixel values ({} floats) do not fit grid {grid:?} with {}-float patches",
                pixels.len(),
                d.patch_dim
            )));
        }
        let x = Tensor::from_slice(pixels, (n, d.patch_dim), &self.device)?;
        let mut h = self.patch_embed.forward(&x)?;
        let (cos, sin) = self.rotary(grid)?;
        let (heads, hd) = (d.heads, d.width / d.heads);
        let scale = 1.0 / (hd as f64).sqrt();
        let frame = grid[1] * grid[2];
        for b in &self.blocks {
            let x = b.norm1.forward(&h)?;
            let qkv = b.qkv.forward(&x)?.reshape((n, 3, heads, hd))?;
            // [n, heads, hd] -> [1, heads, n, hd]
            let part = |i: usize| -> Result<Tensor> {
                qkv.narrow(1, i, 1)?
                    .squeeze(1)?
                    .transpose(0, 1)?
                    .unsqueeze(0)?
                    .contiguous()
            };
            let q = candle_nn::rotary_emb::rope(&part(0)?, &cos, &sin)?;
            let k = candle_nn::rotary_emb::rope(&part(1)?, &cos, &sin)?;
            let v = part(2)?;
            // Attention within each frame (`cu_seqlens`).
            let mut outs = Vec::with_capacity(grid[0]);
            for f in 0..grid[0] {
                let s = |t: &Tensor| t.narrow(2, f * frame, frame)?.contiguous();
                let (q, k, v) = (s(&q)?, s(&k)?, s(&v)?);
                let scores = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * scale)?;
                let p = candle_nn::ops::softmax_last_dim(&scores)?;
                outs.push(p.matmul(&v)?);
            }
            let o = Tensor::cat(&outs, 2)?
                .squeeze(0)?
                .transpose(0, 1)?
                .reshape((n, d.width))?;
            h = (h + b.proj.forward(&o)?)?;
            let x = b.norm2.forward(&h)?;
            let y = b.fc1.forward(&x)?;
            // QuickGELU: x * sigmoid(1.702 x).
            let y = (&y * candle_nn::ops::sigmoid(&(&y * 1.702)?)?)?;
            h = (h + b.fc2.forward(&y)?)?;
        }
        let x = self
            .ln_q
            .forward(&h)?
            .reshape((n / (d.merge * d.merge), d.width * d.merge * d.merge))?;
        self.merger_fc2
            .forward(&self.merger_fc1.forward(&x)?.gelu_erf()?)
    }
}
