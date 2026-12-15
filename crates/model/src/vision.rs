//! The vision towers and patch mergers of Qwen2-VL and Qwen2.5-VL
//! (`transformers`' `Qwen2VisionTransformerPretrainedModel` and
//! `Qwen2_5_VisionTransformerPretrainedModel`; SGLang's
//! `Qwen2VisionTransformer` in `models/qwen2_vl.py` and
//! `Qwen2_5_VisionTransformer` in `models/qwen2_5_vl.py`).
//!
//! Both embed each patch with the checkpoint's Conv3d (its kernel equals
//! its stride, so it runs as a linear layer over the flattened patch), run
//! pre-norm blocks whose attention turns q and k by a 2-D rotary embedding
//! over the patch's row and column, then merge each 2x2 window of patches
//! (normalized and concatenated) through a GELU MLP into the language
//! model's width. Patches arrive in the image processor's order, which
//! already keeps each merge window together.
//!
//! Qwen2-VL: LayerNorm, a QuickGELU MLP, full attention within each image
//! (or video frame: SGLang's `cu_seqlens`). Qwen2.5-VL: RMSNorm, a SwiGLU
//! MLP with biases, and windowed attention: merge units are reordered into
//! windows of `window_size` pixels (`get_window_index`) and attend within
//! their window, except in the `fullatt_block_indexes` blocks; the merger
//! output is put back in order.

use candle_core::{Device, Module, Result, Tensor};
use candle_nn::{Linear, VarBuilder};

use crate::llama::layer_norm;
use crate::VisionConfig;

/// Norm epsilon of the tower and the merger.
const EPS: f32 = 1e-6;

/// What a randomly initialised weight is drawn as.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Init {
    /// Normal with this scale.
    Normal(f32),
    /// A norm weight: one plus a small normal.
    NormWeight,
}

/// The tower's sizes and variant, resolved from a `vision_config`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Dims {
    /// Qwen2.5-VL (else Qwen2-VL).
    pub v25: bool,
    pub width: usize,
    pub out: usize,
    pub mlp: usize,
    pub heads: usize,
    pub depth: usize,
    pub merge: usize,
    pub patch: usize,
    pub patch_dim: usize,
}

impl Dims {
    pub fn of(vc: &VisionConfig, text_hidden: usize, v25: bool) -> Self {
        let (width, out, mlp) = if v25 {
            let w = vc.hidden_size.unwrap_or(3584);
            (
                w,
                vc.out_hidden_size.unwrap_or(text_hidden),
                vc.intermediate_size.unwrap_or(3420),
            )
        } else {
            let w = vc.embed_dim.unwrap_or(1280);
            (
                w,
                vc.hidden_size.unwrap_or(text_hidden),
                (w as f64 * vc.mlp_ratio.unwrap_or(4.0)) as usize,
            )
        };
        Dims {
            v25,
            width,
            out,
            mlp,
            heads: vc.num_heads,
            depth: vc.depth,
            merge: vc.spatial_merge_size,
            patch: vc.patch_size,
            patch_dim: vc.in_channels * vc.temporal_patch_size * vc.patch_size * vc.patch_size,
        }
    }
}

/// Checkpoint names (under `visual.`), shapes and initialisation of the
/// tower's weights, in the order `Llama::random_weights` draws them.
pub(crate) fn weight_specs(
    vc: &VisionConfig,
    text_hidden: usize,
    v25: bool,
) -> Vec<(String, Vec<usize>, Init)> {
    let d = Dims::of(vc, text_hidden, v25);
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
    let norm = |v: &mut Vec<(String, Vec<usize>, Init)>, name: String| {
        v.push((format!("{name}.weight"), vec![d.width], Init::NormWeight));
        if !v25 {
            v.push((format!("{name}.bias"), vec![d.width], b));
        }
    };
    for i in 0..d.depth {
        let p = format!("blocks.{i}");
        norm(&mut v, format!("{p}.norm1"));
        norm(&mut v, format!("{p}.norm2"));
        let mut mats = vec![
            ("attn.qkv", 3 * d.width, d.width),
            ("attn.proj", d.width, d.width),
        ];
        if v25 {
            mats.extend([
                ("mlp.gate_proj", d.mlp, d.width),
                ("mlp.up_proj", d.mlp, d.width),
                ("mlp.down_proj", d.width, d.mlp),
            ]);
        } else {
            mats.extend([("mlp.fc1", d.mlp, d.width), ("mlp.fc2", d.width, d.mlp)]);
        }
        for (name, out, inp) in mats {
            v.push((format!("{p}.{name}.weight"), vec![out, inp], w(inp)));
            v.push((format!("{p}.{name}.bias"), vec![out], b));
        }
    }
    let m = d.width * d.merge * d.merge;
    norm(&mut v, "merger.ln_q".into());
    v.push(("merger.mlp.0.weight".into(), vec![m, m], w(m)));
    v.push(("merger.mlp.0.bias".into(), vec![m], b));
    v.push(("merger.mlp.2.weight".into(), vec![d.out, m], w(m)));
    v.push(("merger.mlp.2.bias".into(), vec![d.out], b));
    v
}

/// A LayerNorm (with its bias) or, without one, an RMSNorm.
struct Norm {
    w: Tensor,
    b: Option<Tensor>,
}

impl Norm {
    fn load(vb: &VarBuilder, n: usize, rms: bool) -> Result<Self> {
        Ok(Norm {
            w: vb.get(n, "weight")?,
            b: if rms { None } else { Some(vb.get(n, "bias")?) },
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match &self.b {
            Some(b) => layer_norm(x, EPS)?.broadcast_mul(&self.w)?.broadcast_add(b),
            None => candle_nn::ops::rms_norm(&x.contiguous()?, &self.w, EPS),
        }
    }
}

fn linear(vb: &VarBuilder, inp: usize, out: usize) -> Result<Linear> {
    Ok(Linear::new(
        vb.get((out, inp), "weight")?,
        Some(vb.get(out, "bias")?),
    ))
}

enum Mlp {
    /// Qwen2-VL: `fc2(quick_gelu(fc1(x)))`.
    QuickGelu(Linear, Linear),
    /// Qwen2.5-VL: `down(silu(gate(x)) * up(x))`.
    SwiGlu(Linear, Linear, Linear),
}

struct Block {
    norm1: Norm,
    norm2: Norm,
    qkv: Linear,
    proj: Linear,
    mlp: Mlp,
    /// Qwen2.5-VL: attends within windows (not in the full-attention
    /// blocks).
    windowed: bool,
}

/// The vision tower and merger of a Qwen2-VL or Qwen2.5-VL checkpoint.
pub(crate) struct VisionTower {
    dims: Dims,
    patch_embed: Linear,
    blocks: Vec<Block>,
    ln_q: Norm,
    merger_fc1: Linear,
    merger_fc2: Linear,
    /// Rotary inverse frequencies of each half (row, column) of a head.
    inv_freq: Vec<f32>,
    /// Qwen2.5-VL: the window side, in merge units.
    window: usize,
    device: Device,
}

impl VisionTower {
    /// Loads the tower from `vb` (the `visual` prefix).
    pub fn load(vb: VarBuilder, vc: &VisionConfig, text_hidden: usize, v25: bool) -> Result<Self> {
        let msg = |m: String| candle_core::Error::Msg(m);
        let d = Dims::of(vc, text_hidden, v25);
        if d.width % d.heads != 0 || (d.width / d.heads) % 4 != 0 {
            return Err(msg(format!(
                "vision width {} must split into {} heads of a size divisible by 4",
                d.width, d.heads
            )));
        }
        let want_act = if v25 { "silu" } else { "quick_gelu" };
        if let Some(act) = vc.hidden_act.as_deref().filter(|a| *a != want_act) {
            return Err(msg(format!(
                "vision activation {act:?} is not supported ({want_act} is)"
            )));
        }
        let window = if v25 {
            vc.window_size.unwrap_or(112) / d.merge / d.patch
        } else {
            0
        };
        if v25 && window == 0 {
            return Err(msg("window_size is smaller than one merge unit".into()));
        }
        let full = vc
            .fullatt_block_indexes
            .clone()
            .unwrap_or_else(|| vec![7, 15, 23, 31]);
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
            let m = b.pp("mlp");
            blocks.push(Block {
                norm1: Norm::load(&b.pp("norm1"), d.width, v25)?,
                norm2: Norm::load(&b.pp("norm2"), d.width, v25)?,
                qkv: linear(&b.pp("attn.qkv"), d.width, 3 * d.width)?,
                proj: linear(&b.pp("attn.proj"), d.width, d.width)?,
                mlp: if v25 {
                    Mlp::SwiGlu(
                        linear(&m.pp("gate_proj"), d.width, d.mlp)?,
                        linear(&m.pp("up_proj"), d.width, d.mlp)?,
                        linear(&m.pp("down_proj"), d.mlp, d.width)?,
                    )
                } else {
                    Mlp::QuickGelu(
                        linear(&m.pp("fc1"), d.width, d.mlp)?,
                        linear(&m.pp("fc2"), d.mlp, d.width)?,
                    )
                },
                windowed: v25 && !full.contains(&i),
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
            ln_q: Norm::load(&m.pp("ln_q"), d.width, v25)?,
            merger_fc1: linear(&m.pp("mlp.0"), wide, wide)?,
            merger_fc2: linear(&m.pp("mlp.2"), wide, d.out)?,
            patch_embed,
            blocks,
            inv_freq,
            window,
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
    /// the row frequencies then the column frequencies (`rot_pos_emb`),
    /// for the patches in `order` (merge units of four patches).
    fn rotary(&self, grid: [usize; 3], order: &[usize]) -> Result<(Tensor, Tensor)> {
        let m = self.dims.merge;
        let gw = grid[2] / m;
        let per_frame = grid[1] / m * gw;
        let q = self.inv_freq.len();
        let n = order.len() * m * m;
        let mut cos = Vec::with_capacity(n * 2 * q);
        let mut sin = Vec::with_capacity(n * 2 * q);
        for &u in order {
            let (bh, bw) = ((u % per_frame) / gw, u % gw);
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
        Ok((
            Tensor::from_vec(cos, (n, 2 * q), &self.device)?,
            Tensor::from_vec(sin, (n, 2 * q), &self.device)?,
        ))
    }

    /// Qwen2.5-VL's `get_window_index`: the merge units in window order
    /// (frames, then windows row by row, then units row by row within a
    /// window) and each window's unit count.
    fn windows(&self, grid: [usize; 3]) -> (Vec<usize>, Vec<usize>) {
        let m = self.dims.merge;
        let (gt, gh, gw) = (grid[0], grid[1] / m, grid[2] / m);
        let ws = self.window;
        let mut order = Vec::with_capacity(gt * gh * gw);
        let mut sizes = Vec::new();
        for t in 0..gt {
            for wh in (0..gh).step_by(ws) {
                for ww in (0..gw).step_by(ws) {
                    let before = order.len();
                    for h in wh..(wh + ws).min(gh) {
                        for w in ww..(ww + ws).min(gw) {
                            order.push((t * gh + h) * gw + w);
                        }
                    }
                    sizes.push(order.len() - before);
                }
            }
        }
        (order, sizes)
    }

    /// One image's (or video's) patches, `[t * h * w, patch_dim]`, to its
    /// LLM embeddings, `[t * h * w / merge^2, out]`.
    pub fn forward(&self, pixels: &[f32], grid: [usize; 3]) -> Result<Tensor> {
        let d = &self.dims;
        let unit = d.merge * d.merge;
        let n: usize = grid.iter().product();
        if pixels.len() != n * d.patch_dim || grid[1] % d.merge != 0 || grid[2] % d.merge != 0 {
            return Err(candle_core::Error::Msg(format!(
                "pixel values ({} floats) do not fit grid {grid:?} with {}-float patches",
                pixels.len(),
                d.patch_dim
            )));
        }
        let units = n / unit;
        // Qwen2.5-VL reorders merge units into windows; Qwen2-VL keeps the
        // processor's order.
        let (order, windows) = if d.v25 {
            self.windows(grid)
        } else {
            ((0..units).collect(), Vec::new())
        };
        let x = Tensor::from_slice(pixels, (n, d.patch_dim), &self.device)?;
        let mut h = self.patch_embed.forward(&x)?;
        if d.v25 {
            let idx: Vec<u32> = order.iter().map(|&u| u as u32).collect();
            let idx = Tensor::from_vec(idx, units, &self.device)?;
            h = h
                .reshape((units, unit * d.width))?
                .index_select(&idx, 0)?
                .reshape((n, d.width))?;
        }
        let (cos, sin) = self.rotary(grid, &order)?;
        let (heads, hd) = (d.heads, d.width / d.heads);
        let scale = 1.0 / (hd as f64).sqrt();
        // Token ranges that attend to each other: each frame (`cu_seqlens`),
        // or each window (`cu_window_seqlens`).
        let frame = grid[1] * grid[2];
        let frames: Vec<(usize, usize)> = (0..grid[0]).map(|f| (f * frame, frame)).collect();
        let mut wins = Vec::with_capacity(windows.len());
        let mut at = 0;
        for &k in &windows {
            wins.push((at, k * unit));
            at += k * unit;
        }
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
            let ranges = if b.windowed { &wins } else { &frames };
            let mut outs = Vec::with_capacity(ranges.len());
            for &(s, len) in ranges {
                let cut = |t: &Tensor| t.narrow(2, s, len)?.contiguous();
                let (q, k, v) = (cut(&q)?, cut(&k)?, cut(&v)?);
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
            let y = match &b.mlp {
                Mlp::QuickGelu(fc1, fc2) => {
                    let y = fc1.forward(&x)?;
                    // x * sigmoid(1.702 x)
                    fc2.forward(&(&y * candle_nn::ops::sigmoid(&(&y * 1.702)?)?)?)?
                }
                Mlp::SwiGlu(gate, up, down) => {
                    down.forward(&(candle_nn::ops::silu(&gate.forward(&x)?)? * up.forward(&x)?)?)?
                }
            };
            h = (h + y)?;
        }
        let x = self.ln_q.forward(&h)?.reshape((units, unit * d.width))?;
        let y = self
            .merger_fc2
            .forward(&self.merger_fc1.forward(&x)?.gelu_erf()?)?;
        if !d.v25 {
            return Ok(y);
        }
        // Back to the processor's order (`argsort(window_index)`).
        let mut back = vec![0u32; units];
        for (i, &u) in order.iter().enumerate() {
            back[u] = i as u32;
        }
        y.index_select(&Tensor::from_vec(back, units, &self.device)?, 0)
    }
}
