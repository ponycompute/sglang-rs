use std::collections::HashMap;
use std::path::Path;

use candle_core::{DType, Device, Module, Result, Tensor};
use candle_nn::{Embedding, Linear, VarBuilder};

use crate::{KvPool, ModelConfig};

/// One sequence's slice of a forward pass (SGLang's ragged batch: every
/// row's new tokens go through the projections together, attention runs
/// per row over that row's KV slots).
#[derive(Debug, Clone)]
pub struct RowInput<'a> {
    /// The new tokens.
    pub tokens: &'a [u32],
    /// Position of `tokens[0]`.
    pub start: usize,
    /// Slots for positions `0..start + tokens.len()`. The first `start`
    /// already hold KV; the rest are written by this pass.
    pub kv_indices: &'a [usize],
    pub logits: Logits,
}

/// Which positions of a row need logits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Logits {
    /// None (a prefill chunk that is not the last).
    None,
    /// The last token (prefill end, decode).
    Last,
    /// Every new token (speculative verification, prompt logprobs).
    All,
    /// The final hidden state (after the last norm, before the LM head) of
    /// the last token, for embeddings.
    HiddenLast,
    /// The final hidden states of every new token, for embeddings.
    HiddenAll,
}

struct Layer {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    gate: Linear,
    up: Linear,
    down: Linear,
    input_norm: Tensor,
    post_norm: Tensor,
}

/// A Llama-family decoder (Llama, Mistral, Qwen2) that reads and writes KV
/// through the scheduler's slot indices.
pub struct Llama {
    cfg: ModelConfig,
    device: Device,
    embed: Embedding,
    layers: Vec<Layer>,
    norm: Tensor,
    lm_head: Linear,
    cos: Tensor,
    sin: Tensor,
    /// Batch-invariant mode: every matmul runs one row at a time and each
    /// query attends to exactly its causal prefix, so a token's logits do
    /// not depend on what else is in the batch or how the prompt was
    /// chunked (SGLang: `--enable-deterministic-inference`).
    deterministic: bool,
}

fn linear(vb: &VarBuilder, name: &str, inp: usize, out: usize, bias: bool) -> Result<Linear> {
    let vb = vb.pp(name);
    let w = vb.get((out, inp), "weight")?;
    let b = if bias {
        Some(vb.get(out, "bias")?)
    } else {
        None
    };
    Ok(Linear::new(w, b))
}

impl Llama {
    /// Loads Hugging Face weight names (`model.layers.N.self_attn.q_proj`...).
    pub fn load(vb: VarBuilder, cfg: &ModelConfig) -> Result<Self> {
        let (h, d) = (cfg.hidden_size, cfg.head_dim());
        let (nh, nkv) = (cfg.num_attention_heads, cfg.num_kv_heads());
        let bias = cfg.qkv_bias();
        let m = vb.pp("model");
        let embed_w = m.get((cfg.vocab_size, h), "embed_tokens.weight")?;
        let mut layers = Vec::new();
        for i in 0..cfg.num_hidden_layers {
            let l = m.pp(format!("layers.{i}"));
            let a = l.pp("self_attn");
            let mlp = l.pp("mlp");
            layers.push(Layer {
                q: linear(&a, "q_proj", h, nh * d, bias)?,
                k: linear(&a, "k_proj", h, nkv * d, bias)?,
                v: linear(&a, "v_proj", h, nkv * d, bias)?,
                o: linear(&a, "o_proj", nh * d, h, false)?,
                gate: linear(&mlp, "gate_proj", h, cfg.intermediate_size, false)?,
                up: linear(&mlp, "up_proj", h, cfg.intermediate_size, false)?,
                down: linear(&mlp, "down_proj", cfg.intermediate_size, h, false)?,
                input_norm: l.get(h, "input_layernorm.weight")?,
                post_norm: l.get(h, "post_attention_layernorm.weight")?,
            });
        }
        let norm = m.get(h, "norm.weight")?;
        let lm_head = if cfg.tie_word_embeddings {
            Linear::new(embed_w.clone(), None)
        } else {
            linear(&vb, "lm_head", h, cfg.vocab_size, false)?
        };
        let device = vb.device().clone();
        let (cos, sin) = rope_tables(cfg, &device)?;
        Ok(Llama {
            cfg: cfg.clone(),
            device,
            embed: Embedding::new(embed_w, h),
            layers,
            norm,
            lm_head,
            cos,
            sin,
            deterministic: false,
        })
    }

    /// Turns batch-invariant execution on or off.
    pub fn set_deterministic(&mut self, on: bool) {
        self.deterministic = on;
    }

    pub fn deterministic(&self) -> bool {
        self.deterministic
    }

    /// `l.forward(x)`, one row at a time in deterministic mode.
    fn lin(&self, l: &Linear, x: &Tensor) -> Result<Tensor> {
        let m = x.dim(0)?;
        if !self.deterministic || m <= 1 {
            return l.forward(x);
        }
        let rows = (0..m)
            .map(|i| l.forward(&x.narrow(0, i, 1)?))
            .collect::<Result<Vec<_>>>()?;
        Tensor::cat(&rows, 0)
    }

    /// Loads `config.json` and `*.safetensors` from a model directory.
    pub fn from_dir(dir: &Path, device: &Device) -> Result<Self> {
        let cfg: ModelConfig = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)
            .map_err(|e| candle_core::Error::Msg(format!("config.json: {e}")))?;
        if !cfg
            .architectures
            .iter()
            .any(|a| crate::SUPPORTED_ARCHITECTURES.contains(&a.as_str()))
        {
            return Err(candle_core::Error::Msg(format!(
                "unsupported architecture {:?}",
                cfg.architectures
            )));
        }
        let mut files: Vec<_> = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .collect();
        files.sort();
        // SAFETY: the files are memory-mapped read-only and not modified
        // while the model is alive.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&files, DType::F32, device)? };
        Self::load(vb, &cfg)
    }

    /// The weights of a randomly initialised model, under Hugging Face
    /// names, from a fixed seed (this environment can't download weights).
    pub fn random_weights(
        cfg: &ModelConfig,
        seed: u64,
        device: &Device,
    ) -> Result<HashMap<String, Tensor>> {
        let mut rng = seed;
        let mut normal = |n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    let mut u = || {
                        rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
                        let mut z = rng;
                        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
                    };
                    let (a, b) = (u().max(1e-12), u());
                    ((-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()) as f32 * scale
                })
                .collect()
        };
        let (h, d) = (cfg.hidden_size, cfg.head_dim());
        let (nh, nkv, inter) = (
            cfg.num_attention_heads,
            cfg.num_kv_heads(),
            cfg.intermediate_size,
        );
        let mut w = HashMap::new();
        let mut put = |name: String, shape: Vec<usize>, data: Vec<f32>| -> Result<()> {
            w.insert(name, Tensor::from_vec(data, shape, device)?);
            Ok(())
        };
        put(
            "model.embed_tokens.weight".into(),
            vec![cfg.vocab_size, h],
            normal(cfg.vocab_size * h, 1.0),
        )?;
        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{i}");
            let s = (1.0 / h as f32).sqrt();
            for (name, out, inp) in [
                ("self_attn.q_proj", nh * d, h),
                ("self_attn.k_proj", nkv * d, h),
                ("self_attn.v_proj", nkv * d, h),
                ("self_attn.o_proj", h, nh * d),
                ("mlp.gate_proj", inter, h),
                ("mlp.up_proj", inter, h),
                ("mlp.down_proj", h, inter),
            ] {
                put(
                    format!("{p}.{name}.weight"),
                    vec![out, inp],
                    normal(out * inp, s),
                )?;
            }
            if cfg.qkv_bias() {
                for (name, out) in [("q_proj", nh * d), ("k_proj", nkv * d), ("v_proj", nkv * d)] {
                    put(
                        format!("{p}.self_attn.{name}.bias"),
                        vec![out],
                        normal(out, 0.1),
                    )?;
                }
            }
            put(format!("{p}.input_layernorm.weight"), vec![h], vec![1.0; h])?;
            put(
                format!("{p}.post_attention_layernorm.weight"),
                vec![h],
                vec![1.0; h],
            )?;
        }
        put("model.norm.weight".into(), vec![h], vec![1.0; h])?;
        if !cfg.tie_word_embeddings {
            put(
                "lm_head.weight".into(),
                vec![cfg.vocab_size, h],
                normal(cfg.vocab_size * h, (1.0 / h as f32).sqrt()),
            )?;
        }
        Ok(w)
    }

    /// A randomly initialised model (see [`Llama::random_weights`]).
    pub fn random(cfg: &ModelConfig, seed: u64, device: &Device) -> Result<Self> {
        let w = Self::random_weights(cfg, seed, device)?;
        Self::load(VarBuilder::from_tensors(w, DType::F32, device), cfg)
    }

    pub fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// A KV pool sized for this model.
    pub fn new_kv_pool(&self, capacity: usize) -> KvPool {
        KvPool::new(self.cfg.num_hidden_layers, capacity, self.cfg.kv_width())
    }

    /// Runs the rows, writes their KV into `kv`, and returns, per row, the
    /// logits it asked for (`[n, vocab]` flattened row-major, `n` = 0, 1
    /// or the number of new tokens), or `[n, hidden]` hidden states for the
    /// `Hidden*` kinds.
    pub fn forward(&self, rows: &[RowInput], kv: &mut KvPool) -> Result<Vec<Vec<f32>>> {
        let cfg = &self.cfg;
        let (nh, nkv, d) = (cfg.num_attention_heads, cfg.num_kv_heads(), cfg.head_dim());
        let mut ids = Vec::new();
        let mut positions = Vec::new();
        for r in rows {
            assert_eq!(
                r.kv_indices.len(),
                r.start + r.tokens.len(),
                "a row needs one slot per position"
            );
            ids.extend_from_slice(r.tokens);
            positions.extend((r.start..r.start + r.tokens.len()).map(|p| p as u32));
        }
        let total = ids.len();
        if total == 0 {
            return Ok(rows.iter().map(|_| Vec::new()).collect());
        }
        let ids = Tensor::from_vec(ids, total, &self.device)?;
        let pos = Tensor::from_vec(positions, total, &self.device)?;
        let cos = self.cos.index_select(&pos, 0)?;
        let sin = self.sin.index_select(&pos, 0)?;
        let eps = cfg.rms_norm_eps as f32;
        let scale = 1.0 / (d as f64).sqrt();

        let mut h = self.embed.forward(&ids)?;
        for (li, layer) in self.layers.iter().enumerate() {
            let x = candle_nn::ops::rms_norm(&h, &layer.input_norm, eps)?;
            let rope = |t: Tensor, heads: usize| -> Result<Tensor> {
                // [T, heads*d] -> [1, heads, T, d] for rope, then back.
                let t = t
                    .reshape((total, heads, d))?
                    .transpose(0, 1)?
                    .unsqueeze(0)?
                    .contiguous()?;
                let t = candle_nn::rotary_emb::rope(&t, &cos, &sin)?;
                t.squeeze(0)?.transpose(0, 1)?.reshape((total, heads * d))
            };
            let q = rope(self.lin(&layer.q, &x)?, nh)?;
            let k = rope(self.lin(&layer.k, &x)?, nkv)?;
            let v = self.lin(&layer.v, &x)?;
            let k_host = k.to_vec2::<f32>()?;
            let v_host = v.to_vec2::<f32>()?;

            let mut outs = Vec::with_capacity(rows.len());
            let mut off = 0;
            for r in rows {
                let n = r.tokens.len();
                for i in 0..n {
                    kv.write(
                        li,
                        r.kv_indices[r.start + i],
                        &k_host[off + i],
                        &v_host[off + i],
                    );
                }
                let len = r.start + n;
                let (kr, vr) = kv.gather(li, r.kv_indices);
                let rep = nh / nkv;
                let expand = |t: Vec<f32>| -> Result<Tensor> {
                    Tensor::from_vec(t, (len, nkv, d), &self.device)?
                        .transpose(0, 1)? // [nkv, len, d]
                        .unsqueeze(1)?
                        .expand((nkv, rep, len, d))?
                        .reshape((nh, len, d))
                };
                let kr = expand(kr)?;
                let vr = expand(vr)?;
                let qr = q
                    .narrow(0, off, n)?
                    .reshape((n, nh, d))?
                    .transpose(0, 1)?
                    .contiguous()?; // [nh, n, d]
                if self.deterministic {
                    // One query at a time over exactly its causal prefix.
                    let mut rows_out = Vec::with_capacity(n);
                    for i in 0..n {
                        let upto = r.start + i + 1;
                        let qi = qr.narrow(1, i, 1)?.contiguous()?; // [nh, 1, d]
                        let ki = kr.narrow(1, 0, upto)?.transpose(1, 2)?.contiguous()?;
                        let vi = vr.narrow(1, 0, upto)?.contiguous()?;
                        let p = candle_nn::ops::softmax_last_dim(&(qi.matmul(&ki)? * scale)?)?;
                        rows_out.push(p.matmul(&vi)?.transpose(0, 1)?.reshape((1, nh * d))?);
                    }
                    outs.push(Tensor::cat(&rows_out, 0)?);
                    off += n;
                    continue;
                }
                let scores = (qr.matmul(&kr.transpose(1, 2)?.contiguous()?)? * scale)?; // [nh, n, len]
                let mask: Vec<f32> = (0..n)
                    .flat_map(|i| {
                        (0..len).map(move |j| {
                            if j <= r.start + i {
                                0.0
                            } else {
                                f32::NEG_INFINITY
                            }
                        })
                    })
                    .collect();
                let mask = Tensor::from_vec(mask, (1, n, len), &self.device)?;
                let p = candle_nn::ops::softmax_last_dim(&scores.broadcast_add(&mask)?)?;
                let o = p.matmul(&vr.contiguous()?)?; // [nh, n, d]
                outs.push(o.transpose(0, 1)?.reshape((n, nh * d))?);
                off += n;
            }
            let attn = Tensor::cat(&outs, 0)?;
            h = (h + self.lin(&layer.o, &attn)?)?;
            let x = candle_nn::ops::rms_norm(&h, &layer.post_norm, eps)?;
            let mlp = self.lin(
                &layer.down,
                &(candle_nn::ops::silu(&self.lin(&layer.gate, &x)?)? * self.lin(&layer.up, &x)?)?,
            )?;
            h = (h + mlp)?;
        }
        let h = candle_nn::ops::rms_norm(&h, &self.norm, eps)?;

        let mut out = Vec::with_capacity(rows.len());
        let mut off = 0;
        for r in rows {
            let n = r.tokens.len();
            let take = match r.logits {
                _ if n == 0 => None,
                Logits::None => None,
                Logits::Last | Logits::HiddenLast => Some((off + n - 1, 1)),
                Logits::All | Logits::HiddenAll => Some((off, n)),
            };
            let hidden = matches!(r.logits, Logits::HiddenLast | Logits::HiddenAll);
            out.push(match take {
                None => Vec::new(),
                Some((s, k)) if hidden => h.narrow(0, s, k)?.flatten_all()?.to_vec1::<f32>()?,
                Some((s, k)) => self
                    .lin(&self.lm_head, &h.narrow(0, s, k)?)?
                    .flatten_all()?
                    .to_vec1::<f32>()?,
            });
            off += n;
        }
        Ok(out)
    }
}

/// cos/sin tables `[max_positions, head_dim / 2]` for the non-interleaved
/// (Hugging Face Llama) rotary embedding.
fn rope_tables(cfg: &ModelConfig, device: &Device) -> Result<(Tensor, Tensor)> {
    let d = cfg.head_dim();
    let inv: Vec<f32> = (0..d / 2)
        .map(|i| 1.0 / cfg.rope_theta.powf(2.0 * i as f64 / d as f64) as f32)
        .collect();
    let n = cfg.max_position_embeddings;
    let inv = Tensor::from_vec(inv, (1, d / 2), device)?;
    let t = Tensor::arange(0u32, n as u32, device)?
        .to_dtype(DType::F32)?
        .reshape((n, 1))?;
    let freqs = t.broadcast_mul(&inv)?;
    Ok((freqs.cos()?, freqs.sin()?))
}
