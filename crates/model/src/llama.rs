use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use candle_core::{DType, Device, Module, Result, Tensor};
use candle_nn::{Embedding, Linear, VarBuilder};

use crate::lora::{LoraAdapter, LoraModule};
use crate::{Family, Head, KvPool, ModelConfig};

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

/// A SwiGLU / GeGLU feed-forward block.
struct Ffn {
    gate: Linear,
    up: Linear,
    down: Linear,
}

/// A mixture-of-experts block (Mixtral's `block_sparse_moe`, Qwen MoE's
/// `mlp`): a router picks `top_k` experts per token.
struct Moe {
    router: Linear,
    experts: Vec<Ffn>,
    top_k: usize,
    /// Renormalize the top-k routing weights to sum to one.
    norm_topk: bool,
    /// Qwen2-MoE's shared expert and its sigmoid gate.
    shared: Option<(Ffn, Linear)>,
}

enum Mlp {
    Dense(Ffn),
    Moe(Moe),
}

struct Layer {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    /// Per-head RMSNorm on q and k (Qwen3, Gemma 3).
    q_norm: Option<Tensor>,
    k_norm: Option<Tensor>,
    mlp: Mlp,
    input_norm: Tensor,
    /// `post_attention_layernorm`: before the MLP, or (Gemma 2/3) on the
    /// attention output.
    post_norm: Tensor,
    /// Gemma 2/3: `pre_feedforward_layernorm`, `post_feedforward_layernorm`.
    pre_ff_norm: Option<Tensor>,
    post_ff_norm: Option<Tensor>,
    /// Sliding-window width, if this layer has one.
    window: Option<usize>,
    /// Use the local rotary table (Gemma 3 sliding layers).
    local_rope: bool,
}

/// A sequence-classification or reward head.
enum ScoreHead {
    Linear(Linear),
    /// `score.0` (linear), ReLU, `score.2` (linear).
    Mlp(Linear, Linear),
}

/// A decoder-only transformer (Llama, Mistral, Qwen2/3, Gemma 1/2/3,
/// Phi-3, Mixtral, Qwen2/3-MoE) that reads and writes KV through the
/// scheduler's slot indices.
pub struct Llama {
    cfg: ModelConfig,
    device: Device,
    embed: Embedding,
    layers: Vec<Layer>,
    norm: Tensor,
    /// `None` for a classification or reward model, which cannot generate.
    lm_head: Option<Linear>,
    /// The score head of a classification or reward model, applied to the
    /// hidden states a row asks for.
    score: Option<ScoreHead>,
    cos: Tensor,
    sin: Tensor,
    /// Gemma 3's local rotary table.
    local_rope: Option<(Tensor, Tensor)>,
    /// Batch-invariant mode: every matmul runs one row at a time and each
    /// query attends to exactly its causal prefix, so a token's logits do
    /// not depend on what else is in the batch or how the prompt was
    /// chunked (SGLang: `--enable-deterministic-inference`).
    deterministic: bool,
    /// Loaded LoRA adapters by slot; rows pick one in `forward_lora`.
    adapters: Vec<Option<Arc<LoraAdapter>>>,
    /// An EAGLE draft head's `fc` (`[hidden, 2 * hidden]`): the input is
    /// `fc(cat(embedding, target hidden))`, the first layer has no input
    /// norm and the output has no final norm (SGLang:
    /// `LlamaForCausalLMEagle`).
    eagle_fc: Option<Linear>,
}

/// Per-row outputs and per-row hidden states, each flattened.
pub type RowsAndHidden = (Vec<Vec<f32>>, Vec<Vec<f32>>);

/// Consecutive tokens of the packed batch that share an adapter:
/// `(adapter, offset, length)`.
type Spans<'a> = [(Option<&'a LoraAdapter>, usize, usize)];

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

fn ffn(vb: &VarBuilder, names: [&str; 3], h: usize, inter: usize) -> Result<Ffn> {
    Ok(Ffn {
        gate: linear(vb, names[0], h, inter, false)?,
        up: linear(vb, names[1], h, inter, false)?,
        down: linear(vb, names[2], inter, h, false)?,
    })
}

/// An RMSNorm weight; Gemma stores `w` for a scale of `1 + w`.
fn norm(vb: &VarBuilder, name: &str, n: usize, gemma: bool) -> Result<Tensor> {
    let w = vb.get(n, name)?;
    if gemma {
        w.affine(1.0, 1.0)
    } else {
        Ok(w)
    }
}

/// Slices rows `[from, from + n)` of a fused `[out, in]` weight.
fn rows_of(w: &Tensor, from: usize, n: usize) -> Result<Linear> {
    Ok(Linear::new(w.narrow(0, from, n)?.contiguous()?, None))
}

impl Llama {
    /// Loads Hugging Face weight names (`model.layers.N.self_attn.q_proj`...).
    pub fn load(vb: VarBuilder, cfg: &ModelConfig) -> Result<Self> {
        let (h, d) = (cfg.hidden_size, cfg.head_dim());
        let (nh, nkv) = (cfg.num_attention_heads, cfg.num_kv_heads());
        let fam = cfg.family();
        let gemma = cfg.is_gemma();
        let bias = cfg.qkv_bias();
        let m = vb.pp("model");
        let embed_w = m.get((cfg.vocab_size, h), "embed_tokens.weight")?;
        let mut layers = Vec::new();
        for i in 0..cfg.num_hidden_layers {
            let l = m.pp(format!("layers.{i}"));
            let a = l.pp("self_attn");
            let (q, k, v) = if fam == Family::Phi3 {
                let w = a.get(((nh + 2 * nkv) * d, h), "qkv_proj.weight")?;
                (
                    rows_of(&w, 0, nh * d)?,
                    rows_of(&w, nh * d, nkv * d)?,
                    rows_of(&w, (nh + nkv) * d, nkv * d)?,
                )
            } else {
                (
                    linear(&a, "q_proj", h, nh * d, bias)?,
                    linear(&a, "k_proj", h, nkv * d, bias)?,
                    linear(&a, "v_proj", h, nkv * d, bias)?,
                )
            };
            let (q_norm, k_norm) = if cfg.qk_norm() {
                (
                    Some(norm(&a, "q_norm.weight", d, gemma)?),
                    Some(norm(&a, "k_norm.weight", d, gemma)?),
                )
            } else {
                (None, None)
            };
            let mlp = if cfg.is_moe_layer(i) {
                let n = cfg.num_experts.unwrap_or(0);
                let top_k = cfg.num_experts_per_tok.unwrap_or(2);
                if fam == Family::Mixtral {
                    let b = l.pp("block_sparse_moe");
                    Mlp::Moe(Moe {
                        router: linear(&b, "gate", h, n, false)?,
                        experts: (0..n)
                            .map(|j| {
                                ffn(
                                    &b.pp(format!("experts.{j}")),
                                    ["w1", "w3", "w2"],
                                    h,
                                    cfg.intermediate_size,
                                )
                            })
                            .collect::<Result<_>>()?,
                        top_k,
                        norm_topk: true,
                        shared: None,
                    })
                } else {
                    let b = l.pp("mlp");
                    let inter = cfg.moe_intermediate_size.unwrap_or(cfg.intermediate_size);
                    let names = ["gate_proj", "up_proj", "down_proj"];
                    let shared = match cfg.shared_expert_intermediate_size {
                        Some(si) if si > 0 && fam == Family::Qwen2Moe => Some((
                            ffn(&b.pp("shared_expert"), names, h, si)?,
                            linear(&b, "shared_expert_gate", h, 1, false)?,
                        )),
                        _ => None,
                    };
                    Mlp::Moe(Moe {
                        router: linear(&b, "gate", h, n, false)?,
                        experts: (0..n)
                            .map(|j| ffn(&b.pp(format!("experts.{j}")), names, h, inter))
                            .collect::<Result<_>>()?,
                        top_k,
                        norm_topk: cfg.norm_topk_prob.unwrap_or(fam == Family::Qwen3Moe),
                        shared,
                    })
                }
            } else if fam == Family::Phi3 {
                let mlp = l.pp("mlp");
                let inter = cfg.intermediate_size;
                let w = mlp.get((2 * inter, h), "gate_up_proj.weight")?;
                Mlp::Dense(Ffn {
                    gate: rows_of(&w, 0, inter)?,
                    up: rows_of(&w, inter, inter)?,
                    down: linear(&mlp, "down_proj", inter, h, false)?,
                })
            } else {
                Mlp::Dense(ffn(
                    &l.pp("mlp"),
                    ["gate_proj", "up_proj", "down_proj"],
                    h,
                    cfg.intermediate_size,
                )?)
            };
            let sandwich = cfg.sandwich_norms();
            layers.push(Layer {
                q,
                k,
                v,
                o: linear(&a, "o_proj", nh * d, h, false)?,
                q_norm,
                k_norm,
                mlp,
                input_norm: norm(&l, "input_layernorm.weight", h, gemma)?,
                post_norm: norm(&l, "post_attention_layernorm.weight", h, gemma)?,
                pre_ff_norm: sandwich
                    .then(|| norm(&l, "pre_feedforward_layernorm.weight", h, gemma))
                    .transpose()?,
                post_ff_norm: sandwich
                    .then(|| norm(&l, "post_feedforward_layernorm.weight", h, gemma))
                    .transpose()?,
                window: cfg.layer_window(i),
                local_rope: cfg.local_rope(i),
            });
        }
        let norm_w = norm(&m, "norm.weight", h, gemma)?;
        let head = cfg.head();
        let lm_head = if head != Head::Lm {
            None
        } else if cfg.tie_word_embeddings || (gemma && !vb.contains_tensor("lm_head.weight")) {
            Some(Linear::new(embed_w.clone(), None))
        } else {
            Some(linear(&vb, "lm_head", h, cfg.vocab_size, false)?)
        };
        let labels = cfg.num_labels();
        let score = match head {
            Head::Lm => None,
            Head::Classify => {
                if vb.contains_tensor("score.bias") {
                    return Err(candle_core::Error::Msg(
                        "Checkpoint has score.bias, but the sequence-classification score head is bias-free (as in HF transformers).".into(),
                    ));
                }
                Some(ScoreHead::Linear(linear(&vb, "score", h, labels, false)?))
            }
            Head::RewardMlp => Some(ScoreHead::Mlp(
                linear(&vb, "score.0", h, h, true)?,
                linear(&vb, "score.2", h, labels, true)?,
            )),
        };
        let device = vb.device().clone();
        let (cos, sin) = rope_tables(cfg, cfg.rope_theta, cfg.rope_scaling.as_ref(), &device)?;
        let local_rope = if fam == Family::Gemma3 {
            Some(rope_tables(
                cfg,
                cfg.rope_local_base_freq.unwrap_or(10000.0),
                None,
                &device,
            )?)
        } else {
            None
        };
        Ok(Llama {
            cfg: cfg.clone(),
            device,
            embed: Embedding::new(embed_w, h),
            layers,
            norm: norm_w,
            lm_head,
            score,
            cos,
            sin,
            local_rope,
            deterministic: false,
            adapters: Vec::new(),
            eagle_fc: None,
        })
    }

    /// Loads an EAGLE draft head from its checkpoint tensors (names as in
    /// the EAGLE releases: `fc.*`, `layers.N.*`, optionally `embed_tokens`
    /// and `lm_head`). As in SGLang's EAGLE worker, the embedding and LM
    /// head are the target's.
    pub fn eagle_from_tensors(
        tensors: HashMap<String, Tensor>,
        cfg: &ModelConfig,
        target: &Llama,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        if h != target.cfg.hidden_size || cfg.vocab_size != target.cfg.vocab_size {
            return Err(candle_core::Error::Msg(format!(
                "the EAGLE head (hidden {h}, vocab {}) does not match the target (hidden {}, vocab {})",
                cfg.vocab_size, target.cfg.hidden_size, target.cfg.vocab_size
            )));
        }
        let Some(lm_head) = &target.lm_head else {
            return Err(candle_core::Error::Msg(
                "the target has no LM head to share".into(),
            ));
        };
        let device = target.device.clone();
        let mut w = HashMap::new();
        for (name, t) in tensors {
            let name = name.strip_prefix("model.").unwrap_or(&name).to_string();
            if name.starts_with("lm_head") || name.starts_with("embed_tokens") {
                continue;
            }
            w.insert(format!("model.{name}"), t.to_device(&device)?);
        }
        let take = |w: &mut HashMap<String, Tensor>, name: &str| {
            w.remove(&format!("model.{name}"))
                .ok_or_else(|| candle_core::Error::Msg(format!("EAGLE checkpoint has no {name}")))
        };
        let fc_w = take(&mut w, "fc.weight")?;
        let fc_b = w.remove("model.fc.bias");
        let ones = Tensor::ones(h, DType::F32, &device)?;
        // Unused: the first layer's input norm and the final norm.
        w.entry("model.layers.0.input_layernorm.weight".into())
            .or_insert_with(|| ones.clone());
        w.insert("model.norm.weight".into(), ones);
        w.insert(
            "model.embed_tokens.weight".into(),
            target.embed.embeddings().clone(),
        );
        w.insert("lm_head.weight".into(), lm_head.weight().clone());
        let mut c = cfg.clone();
        c.architectures = vec![base_architecture_of(cfg)];
        c.tie_word_embeddings = false;
        let mut m = Self::load(VarBuilder::from_tensors(w, DType::F32, &device), &c)?;
        m.eagle_fc = Some(Linear::new(fc_w, fc_b));
        Ok(m)
    }

    /// Loads an EAGLE head from a directory (`config.json` and
    /// `*.safetensors`); see [`Llama::eagle_from_tensors`].
    pub fn eagle_from_dir(dir: &Path, target: &Llama) -> Result<Self> {
        let cfg: ModelConfig = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)
            .map_err(|e| candle_core::Error::Msg(format!("config.json: {e}")))?;
        if !cfg.is_eagle() {
            return Err(candle_core::Error::Msg(format!(
                "not an EAGLE head: {:?} (EAGLE3 heads are not ported)",
                cfg.architectures
            )));
        }
        let mut tensors = HashMap::new();
        for e in std::fs::read_dir(dir)? {
            let p = e?.path();
            if p.extension().is_some_and(|x| x == "safetensors") {
                tensors.extend(candle_core::safetensors::load(&p, &target.device)?);
            }
        }
        Self::eagle_from_tensors(tensors, &cfg, target)
    }

    /// A randomly initialised EAGLE head with `cfg`'s layer shapes, for
    /// tests.
    pub fn random_eagle(cfg: &ModelConfig, seed: u64, target: &Llama) -> Result<Self> {
        let w = Self::random_eagle_weights(cfg, seed, &target.device)?;
        Self::eagle_from_tensors(w, cfg, target)
    }

    /// The weights [`Llama::random_eagle`] uses: `cfg`'s layers plus
    /// `model.fc.*`.
    pub fn random_eagle_weights(
        cfg: &ModelConfig,
        seed: u64,
        device: &Device,
    ) -> Result<HashMap<String, Tensor>> {
        let mut base = cfg.clone();
        base.architectures = vec![base_architecture_of(cfg)];
        let mut w = Self::random_weights(&base, seed, device)?;
        let h = cfg.hidden_size;
        let mut rng = seed ^ 0x5eed_ea61e;
        let fc: Vec<f32> = (0..h * 2 * h)
            .map(|_| {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((rng >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0 * (1.0 / h as f32).sqrt()
            })
            .collect();
        w.insert(
            "model.fc.weight".into(),
            Tensor::from_vec(fc, (h, 2 * h), device)?,
        );
        let bias: Vec<f32> = (0..h).map(|i| ((i * 7 % 11) as f32 - 5.0) * 0.01).collect();
        w.insert("model.fc.bias".into(), Tensor::from_vec(bias, h, device)?);
        Ok(w)
    }

    /// Whether this is an EAGLE draft head.
    pub fn is_eagle(&self) -> bool {
        self.eagle_fc.is_some()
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

    /// A feed-forward block on `[T, hidden]`.
    fn ffn(&self, f: &Ffn, x: &Tensor, gelu: bool) -> Result<Tensor> {
        self.ffn_lora(f, x, gelu, None)
    }

    /// A feed-forward block with the rows' LoRA deltas (`lora` is the layer
    /// and the batch's spans).
    fn ffn_lora(
        &self,
        f: &Ffn,
        x: &Tensor,
        gelu: bool,
        lora: Option<(usize, &Spans)>,
    ) -> Result<Tensor> {
        let p = |l: &Linear, m: LoraModule, x: &Tensor| match lora {
            Some((li, spans)) => self.proj(l, x, li, m, spans),
            None => self.lin(l, x),
        };
        let g = p(&f.gate, LoraModule::Gate, x)?;
        let g = if gelu {
            g.gelu()?
        } else {
            candle_nn::ops::silu(&g)?
        };
        p(
            &f.down,
            LoraModule::Down,
            &(g * p(&f.up, LoraModule::Up, x)?)?,
        )
    }

    /// `l.forward(x)` plus `scaling * (x A^T) B^T` for each span whose
    /// adapter targets this projection.
    fn proj(
        &self,
        l: &Linear,
        x: &Tensor,
        li: usize,
        m: LoraModule,
        spans: &Spans,
    ) -> Result<Tensor> {
        let y = self.lin(l, x)?;
        if !spans
            .iter()
            .any(|(a, _, _)| a.is_some_and(|a| a.get(li, m).is_some()))
        {
            return Ok(y);
        }
        let out = y.dim(1)?;
        let mut parts = Vec::with_capacity(spans.len());
        for &(a, off, n) in spans {
            let delta = match a.and_then(|a| a.get(li, m).map(|p| (p, a.scaling()))) {
                Some((pair, s)) => {
                    let xs = x.narrow(0, off, n)?;
                    let one = |xs: &Tensor| xs.matmul(&pair.a_t)?.matmul(&pair.b_t);
                    let d = if self.deterministic && n > 1 {
                        let rows = (0..n)
                            .map(|i| one(&xs.narrow(0, i, 1)?))
                            .collect::<Result<Vec<_>>>()?;
                        Tensor::cat(&rows, 0)?
                    } else {
                        one(&xs)?
                    };
                    (d * s)?
                }
                None => Tensor::zeros((n, out), y.dtype(), &self.device)?,
            };
            parts.push(delta);
        }
        y + Tensor::cat(&parts, 0)?
    }

    /// Loads an adapter into a free slot and returns the slot.
    pub fn add_adapter(&mut self, adapter: LoraAdapter) -> usize {
        let a = Some(Arc::new(adapter));
        match self.adapters.iter().position(Option::is_none) {
            Some(i) => {
                self.adapters[i] = a;
                i
            }
            None => {
                self.adapters.push(a);
                self.adapters.len() - 1
            }
        }
    }

    /// Puts an adapter in `slot` (replacing what was there).
    pub fn set_adapter(&mut self, slot: usize, adapter: Option<Arc<LoraAdapter>>) {
        if self.adapters.len() <= slot {
            self.adapters.resize(slot + 1, None);
        }
        self.adapters[slot] = adapter;
    }

    /// Unloads the adapter in `slot`.
    pub fn remove_adapter(&mut self, slot: usize) {
        if let Some(a) = self.adapters.get_mut(slot) {
            *a = None;
        }
    }

    fn mlp(&self, m: &Mlp, x: &Tensor, gelu: bool, lora: (usize, &Spans)) -> Result<Tensor> {
        match m {
            Mlp::Dense(f) => self.ffn_lora(f, x, gelu, Some(lora)),
            Mlp::Moe(moe) => self.moe(moe, x, gelu),
        }
    }

    /// Top-k routing: softmax over the router logits, keep the `top_k`
    /// largest (renormalized when `norm_topk`), and sum the chosen
    /// experts' outputs with those weights. Tokens are grouped per expert,
    /// as SGLang's fused MoE does.
    fn moe(&self, moe: &Moe, x: &Tensor, gelu: bool) -> Result<Tensor> {
        let logits = self.lin(&moe.router, x)?.to_vec2::<f32>()?;
        let ne = moe.experts.len();
        let mut per_expert: Vec<(Vec<u32>, Vec<f32>)> = vec![(Vec::new(), Vec::new()); ne];
        for (ti, row) in logits.iter().enumerate() {
            let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = row.iter().map(|l| (l - m).exp()).collect();
            let z: f32 = e.iter().sum();
            let mut idx: Vec<usize> = (0..ne).collect();
            idx.sort_by(|&a, &b| e[b].total_cmp(&e[a]).then(a.cmp(&b)));
            idx.truncate(moe.top_k.min(ne));
            let sel: f32 = idx.iter().map(|&i| e[i] / z).sum();
            for &i in &idx {
                let mut w = e[i] / z;
                if moe.norm_topk {
                    w /= sel;
                }
                per_expert[i].0.push(ti as u32);
                per_expert[i].1.push(w);
            }
        }
        let mut out = x.zeros_like()?;
        for (ei, (toks, ws)) in per_expert.into_iter().enumerate() {
            if toks.is_empty() {
                continue;
            }
            let n = toks.len();
            let idx = Tensor::from_vec(toks, n, &self.device)?;
            let y = self.ffn(&moe.experts[ei], &x.index_select(&idx, 0)?, gelu)?;
            let w = Tensor::from_vec(ws, (n, 1), &self.device)?;
            out = out.index_add(&idx, &y.broadcast_mul(&w)?, 0)?;
        }
        if let Some((shared, gate)) = &moe.shared {
            let g = candle_nn::ops::sigmoid(&self.lin(gate, x)?)?;
            out = (out + self.ffn(shared, x, gelu)?.broadcast_mul(&g)?)?;
        }
        Ok(out)
    }

    /// Loads `config.json` and `*.safetensors` from a model directory.
    pub fn from_dir(dir: &Path, device: &Device) -> Result<Self> {
        let cfg: ModelConfig = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)
            .map_err(|e| candle_core::Error::Msg(format!("config.json: {e}")))?;
        if !cfg.is_supported() {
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
        let fam = cfg.family();
        let mut w = HashMap::new();
        let mut put = |name: String, shape: Vec<usize>, data: Vec<f32>| -> Result<()> {
            w.insert(name, Tensor::from_vec(data, shape, device)?);
            Ok(())
        };
        // Norm weights: all ones for the Llama family (as before), and
        // random around the identity for the others, so a wrong norm
        // formula shows up in tests.
        let llama = fam == Family::Llama;
        let gemma = cfg.is_gemma();
        let norm_w = |n: usize, normal: &mut dyn FnMut(usize, f32) -> Vec<f32>| -> Vec<f32> {
            if llama {
                vec![1.0; n]
            } else {
                let base = if gemma { 0.0 } else { 1.0 };
                normal(n, 0.1).into_iter().map(|x| x + base).collect()
            }
        };
        put(
            "model.embed_tokens.weight".into(),
            vec![cfg.vocab_size, h],
            normal(cfg.vocab_size * h, if gemma { 0.1 } else { 1.0 }),
        )?;
        let s = (1.0 / h as f32).sqrt();
        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{i}");
            let mut mats: Vec<(String, usize, usize)> = Vec::new();
            if fam == Family::Phi3 {
                mats.push(("self_attn.qkv_proj".into(), (nh + 2 * nkv) * d, h));
            } else {
                mats.push(("self_attn.q_proj".into(), nh * d, h));
                mats.push(("self_attn.k_proj".into(), nkv * d, h));
                mats.push(("self_attn.v_proj".into(), nkv * d, h));
            }
            mats.push(("self_attn.o_proj".into(), h, nh * d));
            if cfg.is_moe_layer(i) {
                let n = cfg.num_experts.unwrap_or(0);
                if fam == Family::Mixtral {
                    mats.push(("block_sparse_moe.gate".into(), n, h));
                    for j in 0..n {
                        let e = format!("block_sparse_moe.experts.{j}");
                        mats.push((format!("{e}.w1"), inter, h));
                        mats.push((format!("{e}.w3"), inter, h));
                        mats.push((format!("{e}.w2"), h, inter));
                    }
                } else {
                    let mi = cfg.moe_intermediate_size.unwrap_or(inter);
                    mats.push(("mlp.gate".into(), n, h));
                    for j in 0..n {
                        let e = format!("mlp.experts.{j}");
                        mats.push((format!("{e}.gate_proj"), mi, h));
                        mats.push((format!("{e}.up_proj"), mi, h));
                        mats.push((format!("{e}.down_proj"), h, mi));
                    }
                    if let Some(si) = cfg
                        .shared_expert_intermediate_size
                        .filter(|_| fam == Family::Qwen2Moe)
                    {
                        mats.push(("mlp.shared_expert.gate_proj".into(), si, h));
                        mats.push(("mlp.shared_expert.up_proj".into(), si, h));
                        mats.push(("mlp.shared_expert.down_proj".into(), h, si));
                        mats.push(("mlp.shared_expert_gate".into(), 1, h));
                    }
                }
            } else if fam == Family::Phi3 {
                mats.push(("mlp.gate_up_proj".into(), 2 * inter, h));
                mats.push(("mlp.down_proj".into(), h, inter));
            } else {
                mats.push(("mlp.gate_proj".into(), inter, h));
                mats.push(("mlp.up_proj".into(), inter, h));
                mats.push(("mlp.down_proj".into(), h, inter));
            }
            for (name, out, inp) in mats {
                // Routers get a larger scale so routing is not uniform.
                let scale = if name.ends_with(".gate") { 1.0 } else { s };
                put(
                    format!("{p}.{name}.weight"),
                    vec![out, inp],
                    normal(out * inp, scale),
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
            if cfg.qk_norm() {
                for name in ["q_norm", "k_norm"] {
                    let v = norm_w(d, &mut normal);
                    put(format!("{p}.self_attn.{name}.weight"), vec![d], v)?;
                }
            }
            let mut norms = vec!["input_layernorm", "post_attention_layernorm"];
            if cfg.sandwich_norms() {
                norms.extend(["pre_feedforward_layernorm", "post_feedforward_layernorm"]);
            }
            for name in norms {
                let v = norm_w(h, &mut normal);
                put(format!("{p}.{name}.weight"), vec![h], v)?;
            }
        }
        let v = norm_w(h, &mut normal);
        put("model.norm.weight".into(), vec![h], v)?;
        match cfg.head() {
            Head::Lm => {}
            Head::Classify => {
                let n = cfg.num_labels();
                put("score.weight".into(), vec![n, h], normal(n * h, s))?;
            }
            Head::RewardMlp => {
                let n = cfg.num_labels();
                put("score.0.weight".into(), vec![h, h], normal(h * h, s))?;
                put("score.0.bias".into(), vec![h], normal(h, 0.1))?;
                put("score.2.weight".into(), vec![n, h], normal(n * h, s))?;
                put("score.2.bias".into(), vec![n], normal(n, 0.1))?;
            }
        }
        if cfg.head() == Head::Lm && !cfg.tie_word_embeddings && !gemma {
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

    /// Whether the model has a score head instead of an LM head.
    pub fn is_classifier(&self) -> bool {
        self.score.is_some()
    }

    /// Floats per token in `Logits::HiddenLast`/`HiddenAll` output: the
    /// number of labels for a classification or reward model, else the
    /// hidden size.
    pub fn hidden_output_dim(&self) -> usize {
        if self.score.is_some() {
            self.cfg.num_labels()
        } else {
            self.cfg.hidden_size
        }
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// A KV pool sized for this model.
    pub fn new_kv_pool(&self, capacity: usize) -> KvPool {
        self.new_kv_pool_as(capacity, crate::KvDtype::F32)
    }

    /// A KV pool sized for this model, storing values as `dtype`.
    pub fn new_kv_pool_as(&self, capacity: usize, dtype: crate::KvDtype) -> KvPool {
        KvPool::with_dtype(
            self.cfg.num_hidden_layers,
            capacity,
            self.cfg.kv_width(),
            dtype,
        )
    }

    /// Runs the rows, writes their KV into `kv`, and returns, per row, the
    /// logits it asked for (`[n, vocab]` flattened row-major, `n` = 0, 1
    /// or the number of new tokens), or `[n, hidden]` hidden states for the
    /// `Hidden*` kinds.
    pub fn forward(&self, rows: &[RowInput], kv: &mut KvPool) -> Result<Vec<Vec<f32>>> {
        self.forward_lora(rows, &[], kv)
    }

    /// [`forward`](Self::forward) with a LoRA adapter slot per row
    /// (`adapters[i]` for `rows[i]`; missing entries and `None` run the base
    /// model). Rows with different adapters share the pass, as in SGLang's
    /// multi-LoRA batching.
    pub fn forward_lora(
        &self,
        rows: &[RowInput],
        adapters: &[Option<usize>],
        kv: &mut KvPool,
    ) -> Result<Vec<Vec<f32>>> {
        Ok(self.forward_core(rows, adapters, kv, None)?.0)
    }

    /// [`forward_lora`](Self::forward_lora), also returning per row the
    /// final hidden states (after the last norm) of every new token,
    /// `[n, hidden]` flattened: what an EAGLE head drafts from.
    pub fn forward_with_hidden(
        &self,
        rows: &[RowInput],
        adapters: &[Option<usize>],
        kv: &mut KvPool,
    ) -> Result<RowsAndHidden> {
        let (out, h) = self.forward_core(rows, adapters, kv, None)?;
        Ok((out, split_rows(rows, h, self.cfg.hidden_size)?))
    }

    /// An EAGLE head's pass: `aux` holds one target (or previous draft)
    /// hidden state per new token, in row order. Returns the logits asked
    /// for and, per row, the head's output hidden states for every new
    /// token (the next step's `aux`).
    pub fn forward_eagle(
        &self,
        rows: &[RowInput],
        aux: &[f32],
        kv: &mut KvPool,
    ) -> Result<RowsAndHidden> {
        if self.eagle_fc.is_none() {
            return Err(candle_core::Error::Msg("not an EAGLE head".into()));
        }
        let (out, h) = self.forward_core(rows, &[], kv, Some(aux))?;
        Ok((out, split_rows(rows, h, self.cfg.hidden_size)?))
    }

    fn forward_core(
        &self,
        rows: &[RowInput],
        adapters: &[Option<usize>],
        kv: &mut KvPool,
        aux: Option<&[f32]>,
    ) -> Result<(Vec<Vec<f32>>, Option<Tensor>)> {
        let cfg = &self.cfg;
        let mut spans: Vec<(Option<&LoraAdapter>, usize, usize)> = Vec::new();
        {
            let mut off = 0;
            for (i, r) in rows.iter().enumerate() {
                let a = match adapters.get(i).copied().flatten() {
                    Some(slot) => Some(
                        self.adapters
                            .get(slot)
                            .and_then(|a| a.as_deref())
                            .ok_or_else(|| {
                                candle_core::Error::Msg(format!("no LoRA adapter in slot {slot}"))
                            })?,
                    ),
                    None => None,
                };
                let n = r.tokens.len();
                match spans.last_mut() {
                    Some((last, _, len)) if same(*last, a) => *len += n,
                    _ => spans.push((a, off, n)),
                }
                off += n;
            }
        }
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
            return Ok((rows.iter().map(|_| Vec::new()).collect(), None));
        }
        let ids = Tensor::from_vec(ids, total, &self.device)?;
        let pos = Tensor::from_vec(positions, total, &self.device)?;
        let cos = self.cos.index_select(&pos, 0)?;
        let sin = self.sin.index_select(&pos, 0)?;
        let local = match &self.local_rope {
            Some((c, s)) => Some((c.index_select(&pos, 0)?, s.index_select(&pos, 0)?)),
            None => None,
        };
        let eps = cfg.rms_norm_eps as f32;
        let scale = cfg.attn_scale();
        let softcap = cfg.attn_logit_softcapping;
        let gelu = cfg.gelu();

        let mut h = self.embed.forward(&ids)?;
        if cfg.is_gemma() {
            h = (h * (cfg.hidden_size as f64).sqrt())?;
        }
        if let Some(fc) = &self.eagle_fc {
            let aux = aux.ok_or_else(|| {
                candle_core::Error::Msg("an EAGLE head needs hidden states".into())
            })?;
            if aux.len() != total * cfg.hidden_size {
                return Err(candle_core::Error::Msg(format!(
                    "EAGLE input: {} floats for {total} tokens",
                    aux.len()
                )));
            }
            let aux = Tensor::from_slice(aux, (total, cfg.hidden_size), &self.device)?;
            h = self.lin(fc, &Tensor::cat(&[&h, &aux], 1)?)?;
        }
        for (li, layer) in self.layers.iter().enumerate() {
            let x = if li == 0 && self.eagle_fc.is_some() {
                h.clone()
            } else {
                candle_nn::ops::rms_norm(&h, &layer.input_norm, eps)?
            };
            let (cos, sin) = match (&local, layer.local_rope) {
                (Some((c, s)), true) => (c, s),
                _ => (&cos, &sin),
            };
            let rope = |t: Tensor, heads: usize, qk_norm: Option<&Tensor>| -> Result<Tensor> {
                // [T, heads*d] -> [1, heads, T, d] for rope, then back.
                let mut t = t.reshape((total, heads, d))?;
                if let Some(w) = qk_norm {
                    t = candle_nn::ops::rms_norm(&t.contiguous()?, w, eps)?;
                }
                let t = t.transpose(0, 1)?.unsqueeze(0)?.contiguous()?;
                let t = candle_nn::rotary_emb::rope(&t, cos, sin)?;
                t.squeeze(0)?.transpose(0, 1)?.reshape((total, heads * d))
            };
            let q = rope(
                self.proj(&layer.q, &x, li, LoraModule::Q, &spans)?,
                nh,
                layer.q_norm.as_ref(),
            )?;
            let k = rope(
                self.proj(&layer.k, &x, li, LoraModule::K, &spans)?,
                nkv,
                layer.k_norm.as_ref(),
            )?;
            let v = self.proj(&layer.v, &x, li, LoraModule::V, &spans)?;
            let k_host = k.to_vec2::<f32>()?;
            let v_host = v.to_vec2::<f32>()?;
            let soft = |t: Tensor| -> Result<Tensor> {
                match softcap {
                    Some(c) => (t / c)?.tanh()? * c,
                    None => Ok(t),
                }
            };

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
                    // One query at a time over exactly its causal prefix
                    // (or window).
                    let mut rows_out = Vec::with_capacity(n);
                    for i in 0..n {
                        let upto = r.start + i + 1;
                        let lo = layer.window.map_or(0, |w| upto.saturating_sub(w));
                        let qi = qr.narrow(1, i, 1)?.contiguous()?; // [nh, 1, d]
                        let ki = kr.narrow(1, lo, upto - lo)?.transpose(1, 2)?.contiguous()?;
                        let vi = vr.narrow(1, lo, upto - lo)?.contiguous()?;
                        let p =
                            candle_nn::ops::softmax_last_dim(&soft((qi.matmul(&ki)? * scale)?)?)?;
                        rows_out.push(p.matmul(&vi)?.transpose(0, 1)?.reshape((1, nh * d))?);
                    }
                    outs.push(Tensor::cat(&rows_out, 0)?);
                    off += n;
                    continue;
                }
                let scores = soft((qr.matmul(&kr.transpose(1, 2)?.contiguous()?)? * scale)?)?; // [nh, n, len]
                let window = layer.window;
                let mask: Vec<f32> = (0..n)
                    .flat_map(|i| {
                        let qp = r.start + i;
                        (0..len).map(move |j| {
                            if j <= qp && window.is_none_or(|w| qp - j < w) {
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
            let attn = self.proj(&layer.o, &attn, li, LoraModule::O, &spans)?;
            let x = if let (Some(pre), Some(post)) = (&layer.pre_ff_norm, &layer.post_ff_norm) {
                // Gemma 2/3: norm the attention output, then norm before
                // and after the MLP.
                h = (h + candle_nn::ops::rms_norm(&attn, &layer.post_norm, eps)?)?;
                let x = candle_nn::ops::rms_norm(&h, pre, eps)?;
                let y = self.mlp(&layer.mlp, &x, gelu, (li, &spans))?;
                h = (h + candle_nn::ops::rms_norm(&y, post, eps)?)?;
                continue;
            } else {
                h = (h + attn)?;
                candle_nn::ops::rms_norm(&h, &layer.post_norm, eps)?
            };
            h = (h + self.mlp(&layer.mlp, &x, gelu, (li, &spans))?)?;
        }
        let h = if self.eagle_fc.is_some() {
            h
        } else {
            candle_nn::ops::rms_norm(&h, &self.norm, eps)?
        };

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
                Some((s, k)) if hidden => {
                    let x = h.narrow(0, s, k)?;
                    let x = match &self.score {
                        None => x,
                        Some(ScoreHead::Linear(w)) => self.lin(w, &x)?,
                        Some(ScoreHead::Mlp(a, b)) => self.lin(b, &self.lin(a, &x)?.relu()?)?,
                    };
                    x.flatten_all()?.to_vec1::<f32>()?
                }
                Some((s, k)) => {
                    let Some(lm_head) = &self.lm_head else {
                        return Err(candle_core::Error::Msg(
                            "a classification or reward model has no LM head".into(),
                        ));
                    };
                    let l = self.lin(lm_head, &h.narrow(0, s, k)?)?;
                    let l = match cfg.final_logit_softcapping {
                        Some(c) => ((l / c)?.tanh()? * c)?,
                        None => l,
                    };
                    l.flatten_all()?.to_vec1::<f32>()?
                }
            });
            off += n;
        }
        Ok((out, Some(h)))
    }
}

/// The architecture an EAGLE head's layers follow.
fn base_architecture_of(cfg: &ModelConfig) -> String {
    cfg.architectures
        .first()
        .map(|a| crate::base_architecture(a))
        .unwrap_or_else(|| "LlamaForCausalLM".into())
}

/// Splits `[total, width]` hidden states into flattened per-row blocks.
fn split_rows(rows: &[RowInput], h: Option<Tensor>, width: usize) -> Result<Vec<Vec<f32>>> {
    let Some(h) = h else {
        return Ok(rows.iter().map(|_| Vec::new()).collect());
    };
    let all = h.flatten_all()?.to_vec1::<f32>()?;
    let mut off = 0;
    Ok(rows
        .iter()
        .map(|r| {
            let n = r.tokens.len() * width;
            let v = all[off..off + n].to_vec();
            off += n;
            v
        })
        .collect())
}

/// cos/sin tables `[max_positions, head_dim / 2]` for the non-interleaved
/// (Hugging Face Llama) rotary embedding, with `linear` or `llama3`
/// `rope_scaling`.
fn rope_tables(
    cfg: &ModelConfig,
    theta: f64,
    scaling: Option<&serde_json::Value>,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let d = cfg.head_dim();
    let mut inv: Vec<f64> = (0..d / 2)
        .map(|i| 1.0 / theta.powf(2.0 * i as f64 / d as f64))
        .collect();
    if let Some(sc) = scaling.filter(|v| !v.is_null()) {
        let kind = sc
            .get("rope_type")
            .or_else(|| sc.get("type"))
            .and_then(|v| v.as_str())
            .unwrap_or("default");
        let f = |k: &str, default: f64| sc.get(k).and_then(|v| v.as_f64()).unwrap_or(default);
        let factor = f("factor", 1.0);
        match kind {
            "default" => {}
            "linear" => inv.iter_mut().for_each(|x| *x /= factor),
            "llama3" => {
                let (lo, hi) = (f("low_freq_factor", 1.0), f("high_freq_factor", 4.0));
                let old = f("original_max_position_embeddings", 8192.0);
                let (lo_wl, hi_wl) = (old / lo, old / hi);
                for x in inv.iter_mut() {
                    let wl = 2.0 * std::f64::consts::PI / *x;
                    if wl < hi_wl {
                    } else if wl > lo_wl {
                        *x /= factor;
                    } else {
                        let smooth = (old / wl - lo) / (hi - lo);
                        *x = (1.0 - smooth) * *x / factor + smooth * *x;
                    }
                }
            }
            other => {
                return Err(candle_core::Error::Msg(format!(
                    "rope_scaling type {other:?} is not supported (linear and llama3 are)"
                )))
            }
        }
    }
    let inv: Vec<f32> = inv.into_iter().map(|x| x as f32).collect();
    let n = cfg.max_position_embeddings;
    let inv = Tensor::from_vec(inv, (1, d / 2), device)?;
    let t = Tensor::arange(0u32, n as u32, device)?
        .to_dtype(DType::F32)?
        .reshape((n, 1))?;
    let freqs = t.broadcast_mul(&inv)?;
    Ok((freqs.cos()?, freqs.sin()?))
}

/// Whether two rows use the same adapter (by identity).
fn same(a: Option<&LoraAdapter>, b: Option<&LoraAdapter>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => std::ptr::eq(x, y),
        _ => false,
    }
}
