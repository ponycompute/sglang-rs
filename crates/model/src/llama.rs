use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use candle_core::{DType, Device, Module, Result, Tensor};
use candle_nn::{Embedding, Linear, VarBuilder};

use crate::lora::{LoraAdapter, LoraModule};
use crate::rope::rope_tables;
use crate::vision::{self, VisionTower};
use crate::{Act, Block, Family, Head, KvPool, ModelConfig, NormKind, QkNorm};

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
    /// A token tree instead of a run of consecutive tokens (EAGLE tree
    /// verification): the parent of each new token, an index into
    /// `tokens` smaller than its own, with `None` for the first (the
    /// root, whose parent is the last cached position). A token sits at
    /// `start` plus its depth and attends to the cached positions and its
    /// own ancestors, as SGLang's tree mask has it. Its KV still goes to
    /// `kv_indices[start + i]`.
    pub tree: Option<&'a [Option<usize>]>,
}

/// Depth below the root of each token of a tree row (the root is 0).
fn tree_depths(parents: &[Option<usize>]) -> Vec<usize> {
    let mut d = vec![0; parents.len()];
    for (i, p) in parents.iter().enumerate() {
        if let Some(p) = *p {
            assert!(p < i, "a tree token's parent comes before it");
            d[i] = d[p] + 1;
        }
    }
    d
}

/// Whether tree token `j` is `i` or one of its ancestors.
fn tree_sees(parents: &[Option<usize>], i: usize, j: usize) -> bool {
    let mut at = Some(i);
    while let Some(a) = at {
        if a == j {
            return true;
        }
        if a < j {
            return false;
        }
        at = parents[a];
    }
    false
}

/// The multimodal part of one row (its slice of SGLang's
/// `MultimodalInputs`: M-RoPE positions and the image embeddings that
/// replace placeholder tokens).
#[derive(Debug, Clone, Default)]
pub struct RowMm<'a> {
    /// The M-RoPE `[t, h, w]` position of each new token. `None` gives
    /// token `i` position `start + i` on all three axes, as for text.
    pub positions: Option<&'a [[u32; 3]]>,
    /// Runs of input embeddings that replace token embeddings: the index of
    /// the run's first new token, and `[n, hidden]` floats.
    pub embeds: Vec<(usize, &'a [f32])>,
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

/// A SwiGLU / GeGLU feed-forward block, or (without `gate`) a plain
/// `down(act(up(x)))` one (StarCoder2's `c_fc`/`c_proj`, Phi's
/// `fc1`/`fc2`).
struct Ffn {
    gate: Option<Linear>,
    up: Linear,
    down: Linear,
    /// gpt-oss's clamped SwiGLU `(alpha, limit)`: `(clamp(up, ±limit) + 1)
    /// * g * sigmoid(alpha * g)` with `g = min(gate, limit)`, in place of
    /// `act(gate) * up`.
    clamp: Option<(f64, f64)>,
    /// This block's activation, when not the model's (Ergo mixes SiLU and
    /// ReLU² blocks).
    act: Option<Act>,
}

/// An RMSNorm (`bias` is `None`) or a LayerNorm (`bias` holds zeros when
/// the checkpoint has none).
struct Norm {
    w: Tensor,
    bias: Option<Tensor>,
}

impl Norm {
    fn forward(&self, x: &Tensor, eps: f32) -> Result<Tensor> {
        match &self.bias {
            None => candle_nn::ops::rms_norm(&x.contiguous()?, &self.w, eps),
            Some(b) => layer_norm(x, eps)?.broadcast_mul(&self.w)?.broadcast_add(b),
        }
    }
}

/// `(x - mean) / sqrt(var + eps)` over the last dimension, as
/// `torch.nn.LayerNorm` computes it.
pub(crate) fn layer_norm(x: &Tensor, eps: f32) -> Result<Tensor> {
    use candle_core::D;
    let c = x.broadcast_sub(&x.mean_keepdim(D::Minus1)?)?;
    let var = c.sqr()?.mean_keepdim(D::Minus1)?;
    c.broadcast_div(&(var + eps as f64)?.sqrt()?)
}

/// The q or k norm of a layer (see [`QkNorm`]).
enum QkW {
    /// RMSNorm over each head with a `[head_dim]` weight.
    Head(Tensor),
    /// RMSNorm over the full `[heads * head_dim]` projection.
    Full(Tensor),
    /// Bias-free LayerNorm over each head with a `[heads, head_dim]`
    /// weight.
    HeadLayer(Tensor),
}

/// How a router turns its logits into experts and weights.
enum Routing {
    /// Softmax over every expert, then the `top_k` largest (Mixtral, Qwen
    /// MoE, DeepSeek-V2), renormalized to sum to one when `norm`. With
    /// `groups` (`n_group`, `topk_group`), only the experts of the
    /// `topk_group` groups with the largest maximum score compete
    /// (DeepSeek-V2's `group_limited_greedy`).
    Softmax {
        norm: bool,
        groups: Option<(usize, usize)>,
    },
    /// DeepSeek-V3: sigmoid scores; the choice adds a per-expert
    /// correction bias and keeps the `topk_group` groups whose two best
    /// biased scores sum highest; the weights are the unbiased scores,
    /// renormalized (plus 1e-20) when `norm`.
    Sigmoid {
        bias: Vec<f32>,
        groups: (usize, usize),
        norm: bool,
    },
    /// gpt-oss: the `top_k` largest logits, softmaxed among themselves.
    TopKSoftmax,
}

/// A mixture-of-experts block (Mixtral's `block_sparse_moe`, Qwen MoE's,
/// DeepSeek's and gpt-oss's `mlp`): a router picks `top_k` experts per
/// token.
struct Moe {
    router: Linear,
    experts: Vec<Ffn>,
    top_k: usize,
    routing: Routing,
    /// DeepSeek's `routed_scaling_factor` (1 elsewhere).
    scale: f32,
    /// A shared expert every token goes through: Qwen2-MoE's, with its
    /// sigmoid gate, or DeepSeek's `shared_experts`, ungated.
    shared: Option<(Ffn, Option<Linear>)>,
    /// Ergo: an RMSNorm on each expert's output (with that expert's scale)
    /// and on the shared expert's, before they are summed.
    out_norms: Option<ExpertNorms>,
}

/// Ergo's `expert_output_norm` and `shared_expert_output_norm`.
struct ExpertNorms {
    experts: Vec<Tensor>,
    shared: Tensor,
    eps: f32,
}

enum Mlp {
    Dense(Ffn),
    Moe(Moe),
}

/// DeepSeek's multi-head latent attention projections. K and V come from
/// one compressed latent per token: `kv_a` gives the latent and a single
/// rotary key head shared by every query head, `kv_b` expands the
/// normalized latent into every head's unrotated key part and value.
struct Mla {
    /// `q_a_proj` and `q_a_layernorm`'s weight, when the query is
    /// compressed too (`q_lora_rank`).
    q_a: Option<(Linear, Tensor)>,
    /// `q_b_proj` (or `q_proj`): every head's `[nope | rope]` query.
    q_b: Linear,
    /// `kv_a_proj_with_mqa`: `[latent | rope key]`.
    kv_a: Linear,
    kv_a_norm: Tensor,
    /// `kv_b_proj`: every head's `[nope key | value]`.
    kv_b: Linear,
}

/// How a layer projects q, k and v.
enum Qkv {
    Mha { q: Linear, k: Linear, v: Linear },
    Mla(Mla),
}

struct Layer {
    qkv: Qkv,
    o: Linear,
    /// Norms on q and k (Qwen3, Gemma 3, OLMo 2, Cohere).
    q_norm: Option<QkW>,
    k_norm: Option<QkW>,
    mlp: Mlp,
    /// Before attention (and, in a parallel block, the MLP); none in
    /// OLMo 2.
    input_norm: Option<Norm>,
    /// On the attention output (Gemma 2/3, OLMo 2).
    attn_out_norm: Option<Norm>,
    /// Before the MLP (`post_attention_layernorm` in Llama,
    /// `pre_feedforward_layernorm` in Gemma 2/3).
    pre_mlp_norm: Option<Norm>,
    /// On the MLP output (Gemma 2/3, OLMo 2).
    mlp_out_norm: Option<Norm>,
    /// Attention and MLP both read the input norm (Cohere, Phi).
    parallel: bool,
    /// Sliding-window width, if this layer has one.
    window: Option<usize>,
    /// Use the local rotary table (Gemma 3 sliding layers).
    local_rope: bool,
    /// gpt-oss: a learned logit per head that joins each query's softmax
    /// and is then dropped (an attention sink).
    sinks: Option<Tensor>,
    /// Whether q and k are turned (not on Ergo's global layers).
    rope: bool,
    /// This layer's attention score scale, when not the model's.
    scale: Option<f64>,
    /// Ergo: the attention and MLP branches join the residual stream as
    /// `branch_coefficient * branch + residual_coefficient * h` (each a
    /// `[hidden]` vector) instead of `h + branch`.
    blend: Option<[(Tensor, Tensor); 2]>,
}

/// A sequence-classification or reward head.
enum ScoreHead {
    Linear(Linear),
    /// `score.0` (linear), ReLU, `score.2` (linear).
    Mlp(Linear, Linear),
}

/// A decoder-only transformer (Llama, Mistral, Qwen2/3, Gemma 1/2/3,
/// Phi-3, Mixtral, Qwen2/3-MoE, OLMo 2, Granite, Cohere, StarCoder2, Phi,
/// DeepSeek-V2/V3, gpt-oss) that reads and writes KV through the
/// scheduler's slot indices. DeepSeek's MLA caches every head's expanded
/// key and value, not the compressed latent.
pub struct Llama {
    cfg: ModelConfig,
    device: Device,
    embed: Embedding,
    layers: Vec<Layer>,
    norm: Norm,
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
    /// Attention through Metal's fused SDPA kernels where they apply
    /// (`--attention-backend`); on by default on a Metal device.
    fused_attention: bool,
    /// Loaded LoRA adapters by slot; rows pick one in `forward_lora`.
    adapters: Vec<Option<Arc<LoraAdapter>>>,
    /// An EAGLE draft head's `fc` (`[hidden, 2 * hidden]`): the input is
    /// `fc(cat(embedding, target hidden))`, the first layer has no input
    /// norm and the output has no final norm (SGLang:
    /// `LlamaForCausalLMEagle`).
    eagle_fc: Option<Linear>,
    /// An EAGLE3 head's extra parts (with `eagle_fc` as its `fc`).
    eagle3: Option<Eagle3>,
    /// Target layers whose input (the residual stream) the hidden states
    /// handed to an EAGLE3 head are made of, in order.
    capture: Vec<usize>,
    /// A vision-language model's vision tower (Qwen2-VL, Qwen2.5-VL).
    vision: Option<VisionTower>,
    /// M-RoPE's `mrope_section`: how many rotary frequency pairs follow
    /// the temporal, height and width positions.
    mrope: Option<[usize; 3]>,
}

/// What an EAGLE3 head (`LlamaForCausalLMEagle3`) adds to the decoder:
/// its `fc` reads `n_aux` target states of `in_width` each (optionally
/// normed first), its one layer attends over `cat(input_layernorm(embed),
/// hidden_norm(hidden))` (twice the hidden size) with `hidden` as the
/// residual, and its logits are over its own vocabulary.
struct Eagle3 {
    n_aux: usize,
    in_width: usize,
    /// `norm_before_fc`: an RMSNorm over all `n_aux * in_width` values.
    input_norm: Option<Tensor>,
    /// `fc_norm`: an RMSNorm per target state.
    fc_norms: Option<Vec<Tensor>>,
    hidden_norm: Tensor,
    /// The next step reads the normed output, not the residual.
    norm_output: bool,
    /// Target token id of each draft token id (`d + d2t[d]`); `None` when
    /// the head predicts over the target's vocabulary.
    to_target: Option<Vec<u32>>,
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

fn ffn(vb: &VarBuilder, names: [&str; 3], h: usize, inter: usize, bias: bool) -> Result<Ffn> {
    Ok(Ffn {
        gate: Some(linear(vb, names[0], h, inter, bias)?),
        up: linear(vb, names[1], h, inter, bias)?,
        down: linear(vb, names[2], inter, h, bias)?,
        clamp: None,
        act: None,
    })
}

fn msg(m: impl Into<String>) -> candle_core::Error {
    candle_core::Error::Msg(m.into())
}

/// DeepSeek's multi-head latent attention weights (`self_attn.*`).
fn load_mla(a: &VarBuilder, cfg: &ModelConfig) -> Result<Mla> {
    let (h, nh) = (cfg.hidden_size, cfg.num_attention_heads);
    let need = |v: Option<usize>, name: &str| {
        v.filter(|&x| x > 0)
            .ok_or_else(|| msg(format!("DeepSeek MLA needs {name} in config.json")))
    };
    let rank = need(cfg.kv_lora_rank, "kv_lora_rank")?;
    let nope = need(cfg.qk_nope_head_dim, "qk_nope_head_dim")?;
    let rope = need(cfg.qk_rope_head_dim, "qk_rope_head_dim")?;
    let vd = need(cfg.v_head_dim, "v_head_dim")?;
    let bias = cfg.attention_bias;
    let q_a = match cfg.q_lora_rank {
        Some(r) => Some((
            linear(a, "q_a_proj", h, r, bias)?,
            a.get(r, "q_a_layernorm.weight")?,
        )),
        None => None,
    };
    let q_b = match &q_a {
        Some((qa, _)) => linear(
            a,
            "q_b_proj",
            qa.weight().dim(0)?,
            nh * (nope + rope),
            false,
        )?,
        None => linear(a, "q_proj", h, nh * (nope + rope), false)?,
    };
    Ok(Mla {
        q_a,
        q_b,
        kv_a: linear(a, "kv_a_proj_with_mqa", h, rank + rope, bias)?,
        kv_a_norm: a.get(rank, "kv_a_layernorm.weight")?,
        kv_b: linear(a, "kv_b_proj", rank, nh * (nope + vd), false)?,
    })
}

/// A DeepSeek MoE block (`mlp.gate`, `mlp.experts.N.*`,
/// `mlp.shared_experts`).
fn load_deepseek_moe(b: &VarBuilder, cfg: &ModelConfig) -> Result<Moe> {
    let h = cfg.hidden_size;
    let n = cfg.num_experts.unwrap_or(0);
    let inter = cfg.moe_intermediate_size.unwrap_or(cfg.intermediate_size);
    let names = ["gate_proj", "up_proj", "down_proj"];
    let groups = || -> Result<(usize, usize)> {
        let (g, k) = (cfg.n_group.unwrap_or(1).max(1), cfg.topk_group.unwrap_or(1));
        if n % g != 0 || k == 0 || k > g {
            return Err(msg(format!(
                "{n} experts cannot form n_group {g} with topk_group {k}"
            )));
        }
        Ok((g, k))
    };
    let routing = if cfg.family() == Family::DeepseekV3 {
        Routing::Sigmoid {
            bias: b
                .get(n, "gate.e_score_correction_bias")?
                .to_dtype(DType::F32)?
                .to_vec1()?,
            groups: groups()?,
            norm: cfg.norm_topk_prob.unwrap_or(true),
        }
    } else {
        // `transformers` applies no renormalization here, whatever
        // `norm_topk_prob` says (every DeepSeek-V2 release sets it false).
        let groups = match cfg.topk_method.as_deref() {
            None | Some("greedy") => None,
            Some("group_limited_greedy") => Some(groups()?),
            Some(other) => {
                return Err(msg(format!(
                    "DeepSeek-V2 topk_method {other:?} is not supported (greedy and group_limited_greedy are)"
                )))
            }
        };
        Routing::Softmax {
            norm: false,
            groups,
        }
    };
    let shared = match cfg.n_shared_experts {
        Some(s) if s > 0 => Some((
            ffn(&b.pp("shared_experts"), names, h, inter * s, cfg.mlp_bias())?,
            None,
        )),
        _ => None,
    };
    Ok(Moe {
        router: linear(b, "gate", h, n, false)?,
        experts: (0..n)
            .map(|j| ffn(&b.pp(format!("experts.{j}")), names, h, inter, false))
            .collect::<Result<_>>()?,
        top_k: cfg.num_experts_per_tok.unwrap_or(1),
        routing,
        scale: cfg.routed_scaling_factor.unwrap_or(1.0) as f32,
        shared,
        out_norms: None,
    })
}

/// A gpt-oss MoE block: `mlp.router` (with a bias) and the experts' stacked
/// `gate_up_proj` `[E, hidden, 2 * inter]` (gate and up interleaved),
/// `down_proj` `[E, inter, hidden]` and their biases.
fn load_gpt_oss_moe(b: &VarBuilder, cfg: &ModelConfig) -> Result<Moe> {
    let (h, inter) = (cfg.hidden_size, cfg.intermediate_size);
    let n = cfg.num_experts.unwrap_or(0);
    if b.contains_tensor("experts.gate_up_proj_blocks") {
        return Err(msg(
            "MXFP4-quantized gpt-oss experts are not supported; load a checkpoint with unquantized (bf16 / f32) experts",
        ));
    }
    let gu = b.get((n, h, 2 * inter), "experts.gate_up_proj")?;
    let gu_b = b.get((n, 2 * inter), "experts.gate_up_proj_bias")?;
    let down = b.get((n, inter, h), "experts.down_proj")?;
    let down_b = b.get((n, h), "experts.down_proj_bias")?;
    let clamp = Some((
        cfg.swiglu_alpha.unwrap_or(1.702),
        cfg.swiglu_limit.unwrap_or(7.0),
    ));
    let experts = (0..n)
        .map(|j| {
            // Columns 0, 2, 4... of `gate_up_proj` are the gate, 1, 3, 5...
            // the up projection.
            let w = gu.get(j)?.reshape((h, inter, 2))?;
            let bias = gu_b.get(j)?.reshape((inter, 2))?;
            let half = |i: usize| -> Result<Linear> {
                Ok(Linear::new(
                    w.narrow(2, i, 1)?.squeeze(2)?.t()?.contiguous()?,
                    Some(bias.narrow(1, i, 1)?.squeeze(1)?.contiguous()?),
                ))
            };
            Ok(Ffn {
                gate: Some(half(0)?),
                up: half(1)?,
                down: Linear::new(down.get(j)?.t()?.contiguous()?, Some(down_b.get(j)?)),
                clamp,
                act: None,
            })
        })
        .collect::<Result<_>>()?;
    Ok(Moe {
        router: linear(b, "router", h, n, true)?,
        experts,
        top_k: cfg.num_experts_per_tok.unwrap_or(4),
        routing: Routing::TopKSoftmax,
        scale: 1.0,
        shared: None,
        out_norms: None,
    })
}

/// The MLP of a dense layer, gated or plain as the family has it.
fn dense_mlp(vb: &VarBuilder, cfg: &ModelConfig) -> Result<Ffn> {
    let (h, inter, bias) = (cfg.hidden_size, cfg.intermediate_size, cfg.mlp_bias());
    let names = cfg.mlp_names();
    if cfg.gated_mlp() {
        ffn(vb, names, h, inter, bias)
    } else {
        Ok(Ffn {
            gate: None,
            up: linear(vb, names[1], h, inter, bias)?,
            down: linear(vb, names[2], inter, h, bias)?,
            clamp: None,
            act: None,
        })
    }
}

/// The norm `name` (`name.weight`, and `name.bias` for a LayerNorm with
/// one).
fn load_norm(vb: &VarBuilder, name: &str, n: usize, cfg: &ModelConfig) -> Result<Norm> {
    Ok(match cfg.norm_kind() {
        NormKind::Rms => Norm {
            w: norm(vb, &format!("{name}.weight"), n, cfg.is_gemma())?,
            bias: None,
        },
        NormKind::Layer { bias } => Norm {
            w: vb.get(n, &format!("{name}.weight"))?,
            bias: Some(if bias {
                vb.get(n, &format!("{name}.bias"))?
            } else {
                Tensor::zeros(n, DType::F32, vb.device())?
            }),
        },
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

/// The seeded host-side generator random weights come from (SplitMix64,
/// Box-Muller), so a model is the same on every device.
pub(crate) struct HostRng(pub u64);

impl HostRng {
    /// `n` normal samples times `scale`.
    pub fn normal(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                let mut u = || {
                    self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
                    let mut z = self.0;
                    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
                };
                let (a, b) = (u().max(1e-12), u());
                ((-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()) as f32 * scale
            })
            .collect()
    }
}

#[path = "ergo.rs"]
mod ergo;

impl Llama {
    /// Loads Hugging Face weight names (`model.layers.N.self_attn.q_proj`...).
    pub fn load(vb: VarBuilder, cfg: &ModelConfig) -> Result<Self> {
        let (h, d) = (cfg.hidden_size, cfg.head_dim());
        let (nh, nkv) = (cfg.num_attention_heads, cfg.num_kv_heads());
        let fam = cfg.try_family().map_err(candle_core::Error::Msg)?;
        if fam == Family::Ergo {
            return Err(msg(
                "Ergo checkpoints do not use Hugging Face weight names; load them with Llama::from_dir",
            ));
        }
        if let Some(q) = &cfg.quantization_config {
            let method = q
                .get("quant_method")
                .and_then(|m| m.as_str())
                .unwrap_or("unknown");
            return Err(msg(format!(
                "quantized checkpoints are not supported (quantization_config with quant_method {method:?}): their weights would load without their scales"
            )));
        }
        if fam == Family::Phi && cfg.qk_layernorm == Some(true) {
            return Err(candle_core::Error::Msg(
                "Phi with qk_layernorm is not supported".into(),
            ));
        }
        let gemma = cfg.is_gemma();
        let bias = cfg.qkv_bias();
        // Vision-language checkpoints keep the decoder under `model.` (as
        // released) or `model.language_model.` (as `transformers` 4.52+
        // names it), and the tower under `visual.` or `model.visual.`.
        let new_names = vb.contains_tensor("model.language_model.embed_tokens.weight");
        let m = if new_names {
            vb.pp("model.language_model")
        } else {
            vb.pp("model")
        };
        let embed_w = m.get((cfg.vocab_size, h), "embed_tokens.weight")?;
        let mut layers = Vec::new();
        for i in 0..cfg.num_hidden_layers {
            let l = m.pp(format!("layers.{i}"));
            let a = l.pp("self_attn");
            let qkv = if cfg.is_mla() {
                Qkv::Mla(load_mla(&a, cfg)?)
            } else if fam == Family::Phi3 {
                let w = a.get(((nh + 2 * nkv) * d, h), "qkv_proj.weight")?;
                Qkv::Mha {
                    q: rows_of(&w, 0, nh * d)?,
                    k: rows_of(&w, nh * d, nkv * d)?,
                    v: rows_of(&w, (nh + nkv) * d, nkv * d)?,
                }
            } else {
                Qkv::Mha {
                    q: linear(&a, "q_proj", h, nh * d, bias)?,
                    k: linear(&a, "k_proj", h, nkv * d, bias)?,
                    v: linear(&a, "v_proj", h, nkv * d, bias)?,
                }
            };
            let (q_norm, k_norm) = match cfg.qk_norm() {
                QkNorm::None => (None, None),
                QkNorm::RmsPerHead => (
                    Some(QkW::Head(norm(&a, "q_norm.weight", d, gemma)?)),
                    Some(QkW::Head(norm(&a, "k_norm.weight", d, gemma)?)),
                ),
                QkNorm::RmsFull => (
                    Some(QkW::Full(a.get(nh * d, "q_norm.weight")?)),
                    Some(QkW::Full(a.get(nkv * d, "k_norm.weight")?)),
                ),
                QkNorm::LayerPerHead => (
                    Some(QkW::HeadLayer(a.get((nh, d), "q_norm.weight")?)),
                    Some(QkW::HeadLayer(a.get((nkv, d), "k_norm.weight")?)),
                ),
            };
            let mlp = if cfg.is_moe_layer(i) {
                let n = cfg.num_experts.unwrap_or(0);
                let top_k = cfg.num_experts_per_tok.unwrap_or(2);
                if cfg.is_mla() {
                    Mlp::Moe(load_deepseek_moe(&l.pp("mlp"), cfg)?)
                } else if fam == Family::GptOss {
                    Mlp::Moe(load_gpt_oss_moe(&l.pp("mlp"), cfg)?)
                } else if fam == Family::Mixtral {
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
                                    false,
                                )
                            })
                            .collect::<Result<_>>()?,
                        top_k,
                        routing: Routing::Softmax {
                            norm: true,
                            groups: None,
                        },
                        scale: 1.0,
                        shared: None,
                        out_norms: None,
                    })
                } else {
                    let b = l.pp("mlp");
                    let inter = cfg.moe_intermediate_size.unwrap_or(cfg.intermediate_size);
                    let names = ["gate_proj", "up_proj", "down_proj"];
                    let shared = match cfg.shared_expert_intermediate_size {
                        Some(si) if si > 0 && fam == Family::Qwen2Moe => Some((
                            ffn(&b.pp("shared_expert"), names, h, si, false)?,
                            Some(linear(&b, "shared_expert_gate", h, 1, false)?),
                        )),
                        _ => None,
                    };
                    Mlp::Moe(Moe {
                        router: linear(&b, "gate", h, n, false)?,
                        experts: (0..n)
                            .map(|j| ffn(&b.pp(format!("experts.{j}")), names, h, inter, false))
                            .collect::<Result<_>>()?,
                        top_k,
                        routing: Routing::Softmax {
                            norm: cfg.norm_topk_prob.unwrap_or(fam == Family::Qwen3Moe),
                            groups: None,
                        },
                        scale: 1.0,
                        shared,
                        out_norms: None,
                    })
                }
            } else if fam == Family::Phi3 {
                let mlp = l.pp("mlp");
                let inter = cfg.intermediate_size;
                let w = mlp.get((2 * inter, h), "gate_up_proj.weight")?;
                Mlp::Dense(Ffn {
                    gate: Some(rows_of(&w, 0, inter)?),
                    up: rows_of(&w, inter, inter)?,
                    down: linear(&mlp, "down_proj", inter, h, false)?,
                    clamp: None,
                    act: None,
                })
            } else {
                Mlp::Dense(dense_mlp(&l.pp("mlp"), cfg)?)
            };
            let ln = |name: &str| load_norm(&l, name, h, cfg).map(Some);
            let (input_norm, attn_out_norm, pre_mlp_norm, mlp_out_norm) = match cfg.block() {
                Block::PreNorm => (
                    ln("input_layernorm")?,
                    None,
                    ln("post_attention_layernorm")?,
                    None,
                ),
                Block::Sandwich => (
                    ln("input_layernorm")?,
                    ln("post_attention_layernorm")?,
                    ln("pre_feedforward_layernorm")?,
                    ln("post_feedforward_layernorm")?,
                ),
                Block::PostNorm => (
                    None,
                    ln("post_attention_layernorm")?,
                    None,
                    ln("post_feedforward_layernorm")?,
                ),
                Block::Parallel => (ln("input_layernorm")?, None, None, None),
            };
            let sinks = if fam == Family::GptOss {
                Some(a.get(nh, "sinks")?)
            } else {
                None
            };
            layers.push(Layer {
                qkv,
                o: linear(&a, cfg.o_name(), nh * cfg.v_head_dim(), h, cfg.o_bias())?,
                q_norm,
                k_norm,
                mlp,
                input_norm,
                attn_out_norm,
                pre_mlp_norm,
                mlp_out_norm,
                parallel: cfg.block() == Block::Parallel,
                window: cfg.layer_window(i),
                local_rope: cfg.local_rope(i),
                sinks,
                rope: true,
                scale: None,
                blend: None,
            });
        }
        let norm_w = load_norm(&m, cfg.final_norm_name(), h, cfg)?;
        let head = cfg.head();
        let lm_head = if head != Head::Lm {
            None
        } else if cfg.tie_word_embeddings
            || (cfg.ties_by_default() && !vb.contains_tensor("lm_head.weight"))
        {
            Some(Linear::new(embed_w.clone(), None))
        } else {
            Some(linear(
                &vb,
                "lm_head",
                h,
                cfg.vocab_size,
                cfg.lm_head_bias(),
            )?)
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
        // gpt-oss's rotary default when the config names none.
        let gpt_oss_rope = serde_json::json!({"rope_type": "yarn", "factor": 32.0,
            "beta_fast": 32.0, "beta_slow": 1.0, "truncate": false,
            "original_max_position_embeddings": 4096});
        let rope_params = match cfg.rope_params() {
            None if fam == Family::GptOss => Some(&gpt_oss_rope),
            p => p,
        };
        let (cos, sin) = rope_tables(cfg, cfg.rope_theta(), rope_params, &device)?;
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
        let mrope = cfg.mrope_section();
        if let Some(sec) = mrope {
            if sec.iter().sum::<usize>() * 2 != cfg.rotary_dim() {
                return Err(msg(format!(
                    "mrope_section {sec:?} must cover the {} rotary frequencies",
                    cfg.rotary_dim() / 2
                )));
            }
        }
        let vision = match &cfg.vision_config {
            Some(vc) => {
                let tower = VisionTower::load(
                    if new_names {
                        vb.pp("model.visual")
                    } else {
                        vb.pp("visual")
                    },
                    vc,
                    h,
                    cfg.is_qwen2_5_vl(),
                )?;
                if tower.out_dim() != h {
                    return Err(msg(format!(
                        "the vision merger projects to {}, the language model is {h} wide",
                        tower.out_dim()
                    )));
                }
                Some(tower)
            }
            None => None,
        };
        Ok(Llama {
            cfg: cfg.clone(),
            fused_attention: device.is_metal(),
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
            eagle3: None,
            capture: Vec::new(),
            vision,
            mrope,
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
        if cfg.is_eagle3() {
            return Self::eagle3_from_tensors(tensors, cfg, target);
        }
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
                "not an EAGLE or EAGLE3 head: {:?}",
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
        let w = if cfg.is_eagle3() {
            Self::random_eagle3_weights(cfg, seed, &target.cfg, &target.device)?
        } else {
            Self::random_eagle_weights(cfg, seed, &target.device)?
        };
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

    /// Whether this is an EAGLE3 draft head.
    pub fn is_eagle3(&self) -> bool {
        self.eagle3.is_some()
    }

    /// Floats per position of the target hidden states a draft head reads
    /// first: the target's final hidden state (EAGLE), or its captured
    /// layer inputs side by side (EAGLE3).
    pub fn eagle_input_width(&self) -> usize {
        match &self.eagle3 {
            Some(e) => e.n_aux * e.in_width,
            None => self.cfg.hidden_size,
        }
    }

    /// The target token an EAGLE3 head's logit index stands for.
    pub fn draft_token(&self, i: u32) -> u32 {
        match self.eagle3.as_ref().and_then(|e| e.to_target.as_ref()) {
            Some(m) => m[i as usize],
            None => i,
        }
    }

    /// Makes `forward_with_hidden` hand back, per position, the residual
    /// stream entering each of `layers` side by side instead of the final
    /// hidden state (what an EAGLE3 head reads). Empty: the final state.
    pub fn set_aux_capture(&mut self, layers: Vec<usize>) -> Result<()> {
        if let Some(&l) = layers.iter().find(|&&l| l >= self.layers.len()) {
            return Err(candle_core::Error::Msg(format!(
                "cannot capture layer {l} of {}",
                self.layers.len()
            )));
        }
        self.capture = layers;
        Ok(())
    }

    /// Loads an EAGLE3 head from its checkpoint tensors (SGLang's
    /// `LlamaForCausalLMEagle3.load_weights`: legacy `midlayer.*` and
    /// `aux_norm_*` names, `d2t` as draft-to-target offsets, `t2d`
    /// ignored). The embedding is the target's; the LM head is the
    /// checkpoint's (its own vocabulary) or, without one, the target's.
    pub fn eagle3_from_tensors(
        tensors: HashMap<String, Tensor>,
        cfg: &ModelConfig,
        target: &Llama,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let in_width = cfg.eagle3.target_hidden_size.unwrap_or(h);
        if in_width != target.cfg.hidden_size || cfg.vocab_size != target.cfg.vocab_size {
            return Err(candle_core::Error::Msg(format!(
                "the EAGLE3 head (target hidden {in_width}, vocab {}) does not match the target (hidden {}, vocab {})",
                cfg.vocab_size, target.cfg.hidden_size, target.cfg.vocab_size
            )));
        }
        if h != in_width {
            return Err(candle_core::Error::Msg(format!(
                "an EAGLE3 head of hidden size {h} over a target of {in_width} is not ported"
            )));
        }
        if cfg.num_hidden_layers != 1 {
            return Err(candle_core::Error::Msg(format!(
                "EAGLE3 heads have one layer, not {}",
                cfg.num_hidden_layers
            )));
        }
        let device = target.device.clone();
        let mut w = HashMap::new();
        for (name, t) in tensors {
            let mut name = name.strip_prefix("model.").unwrap_or(&name).to_string();
            for (old, new) in [
                ("midlayer", "layers.0"),
                ("aux_norm_low", "fc_norm.0"),
                ("aux_norm_mid", "fc_norm.1"),
                ("aux_norm_high", "fc_norm.2"),
            ] {
                if name.contains(old) {
                    name = name.replace(old, new);
                }
            }
            if name.contains("t2d") || name.starts_with("embed_tokens") {
                continue;
            }
            w.insert(name, t.to_device(&device)?);
        }
        let take = |w: &mut HashMap<String, Tensor>, name: &str| {
            w.remove(name)
                .ok_or_else(|| candle_core::Error::Msg(format!("EAGLE3 checkpoint has no {name}")))
        };
        let n_aux = cfg.eagle3_num_aux();
        let fc_w = take(&mut w, "fc.weight")?;
        if fc_w.dims() != [h, n_aux * in_width] {
            return Err(candle_core::Error::Msg(format!(
                "EAGLE3 fc.weight is {:?}, expected [{h}, {}]",
                fc_w.dims(),
                n_aux * in_width
            )));
        }
        let fc_b = w.remove("fc.bias");
        let to_target = match w.remove("d2t") {
            Some(d) => {
                let d = d.to_dtype(DType::I64)?.to_vec1::<i64>()?;
                Some(
                    d.iter()
                        .enumerate()
                        .map(|(i, &o)| {
                            let t = i as i64 + o;
                            if t < 0 || t as usize >= cfg.vocab_size {
                                Err(candle_core::Error::Msg(format!(
                                    "d2t maps draft token {i} to {t}, outside the vocabulary"
                                )))
                            } else {
                                Ok(t as u32)
                            }
                        })
                        .collect::<Result<Vec<u32>>>()?,
                )
            }
            None => None,
        };
        let hidden_norm = take(&mut w, "layers.0.hidden_norm.weight")?;
        let input_norm = if cfg.eagle3_norm_before_fc() {
            Some(take(&mut w, "input_norm.weight")?)
        } else {
            None
        };
        let fc_norms = if cfg
            .eagle3
            .fc_norm
            .or(cfg.eagle3.use_aux_norm)
            .unwrap_or(false)
        {
            Some(
                (0..n_aux)
                    .map(|i| take(&mut w, &format!("fc_norm.{i}.weight")))
                    .collect::<Result<Vec<_>>>()?,
            )
        } else {
            None
        };
        // The first layer's q, k and v read twice the hidden size; load the
        // layer with stand-ins and put them in after.
        let mut qkv = Vec::new();
        for p in ["q_proj", "k_proj", "v_proj"] {
            let name = format!("layers.0.self_attn.{p}.weight");
            let t = take(&mut w, &name)?;
            if t.dim(1)? != 2 * h {
                return Err(candle_core::Error::Msg(format!(
                    "EAGLE3 {name} reads {} values, expected {}",
                    t.dim(1)?,
                    2 * h
                )));
            }
            w.insert(name, Tensor::zeros((t.dim(0)?, h), DType::F32, &device)?);
            qkv.push(t);
        }
        let draft_vocab = match w.remove("lm_head.weight") {
            Some(head) => {
                if to_target
                    .as_ref()
                    .is_some_and(|m| m.len() != head.dim(0).unwrap_or(0))
                {
                    return Err(candle_core::Error::Msg(
                        "EAGLE3 d2t and lm_head differ in size".into(),
                    ));
                }
                Some(head)
            }
            None => None,
        };
        let Some(target_head) = &target.lm_head else {
            return Err(candle_core::Error::Msg(
                "the target has no LM head to share".into(),
            ));
        };
        let mut vw: HashMap<String, Tensor> = w
            .into_iter()
            .map(|(k, t)| (format!("model.{k}"), t))
            .collect();
        vw.insert(
            "model.embed_tokens.weight".into(),
            target.embed.embeddings().clone(),
        );
        vw.insert("lm_head.weight".into(), target_head.weight().clone());
        let mut c = cfg.clone();
        c.architectures = vec![base_architecture_of(cfg)];
        c.tie_word_embeddings = false;
        let mut m = Self::load(VarBuilder::from_tensors(vw, DType::F32, &device), &c)?;
        if let Qkv::Mha { q, k, v } = &mut m.layers[0].qkv {
            let mut it = qkv.into_iter();
            for l in [q, k, v] {
                *l = Linear::new(it.next().expect("three projections"), None);
            }
        }
        if let Some(head) = draft_vocab {
            m.lm_head = Some(Linear::new(head, None));
        }
        m.eagle_fc = Some(Linear::new(fc_w, fc_b));
        m.eagle3 = Some(Eagle3 {
            n_aux,
            in_width,
            input_norm,
            fc_norms,
            hidden_norm,
            norm_output: cfg.eagle3.norm_output.unwrap_or(false),
            to_target,
        });
        Ok(m)
    }

    /// Weights for a random EAGLE3 head over `target`: `cfg`'s one layer
    /// (q, k and v reading twice the hidden size), `hidden_norm`, `fc`
    /// over three target states, a final norm, and, with
    /// `draft_vocab_size`, an LM head over every other target token and
    /// its `d2t`.
    pub fn random_eagle3_weights(
        cfg: &ModelConfig,
        seed: u64,
        target: &ModelConfig,
        device: &Device,
    ) -> Result<HashMap<String, Tensor>> {
        let mut base = cfg.clone();
        base.architectures = vec![base_architecture_of(cfg)];
        let src = Self::random_weights(&base, seed, device)?;
        let h = cfg.hidden_size;
        let n_aux = cfg.eagle3_num_aux();
        let in_w = cfg.eagle3.target_hidden_size.unwrap_or(target.hidden_size);
        let mut rng = seed ^ 0x00ea_61e3;
        let mut rand = |n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    rng = rng
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    ((rng >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0 * scale
                })
                .collect()
        };
        let mut w = HashMap::new();
        for (name, t) in src {
            let name = name.strip_prefix("model.").unwrap_or(&name).to_string();
            if name.starts_with("embed_tokens") || name.starts_with("lm_head") {
                continue;
            }
            w.insert(name, t);
        }
        let s = (1.0 / (2 * h) as f32).sqrt();
        for p in ["q_proj", "k_proj", "v_proj"] {
            let name = format!("layers.0.self_attn.{p}.weight");
            let out = w[&name].dim(0)?;
            w.insert(
                name,
                Tensor::from_vec(rand(out * 2 * h, s), (out, 2 * h), device)?,
            );
        }
        let norm = |rand: &mut dyn FnMut(usize, f32) -> Vec<f32>, n: usize| -> Result<Tensor> {
            let v: Vec<f32> = rand(n, 0.2).into_iter().map(|x| 1.0 + x).collect();
            Tensor::from_vec(v, n, device)
        };
        w.insert("layers.0.hidden_norm.weight".into(), norm(&mut rand, h)?);
        w.insert("norm.weight".into(), norm(&mut rand, h)?);
        let fs = (1.0 / (n_aux * in_w) as f32).sqrt();
        w.insert(
            "fc.weight".into(),
            Tensor::from_vec(rand(h * n_aux * in_w, fs), (h, n_aux * in_w), device)?,
        );
        if cfg.eagle3_norm_before_fc() {
            w.insert("input_norm.weight".into(), norm(&mut rand, n_aux * in_w)?);
        }
        if cfg
            .eagle3
            .fc_norm
            .or(cfg.eagle3.use_aux_norm)
            .unwrap_or(false)
        {
            for i in 0..n_aux {
                w.insert(format!("fc_norm.{i}.weight"), norm(&mut rand, in_w)?);
            }
        }
        if let Some(dv) = cfg.eagle3.draft_vocab_size {
            // Draft token i stands for target token 2i (or the last ones).
            let map: Vec<i64> = (0..dv)
                .map(|i| (2 * i).min(target.vocab_size - dv + i) as i64 - i as i64)
                .collect();
            w.insert("d2t".into(), Tensor::from_vec(map, dv, device)?);
            w.insert(
                "lm_head.weight".into(),
                Tensor::from_vec(rand(dv * h, (1.0 / h as f32).sqrt()), (dv, h), device)?,
            );
        }
        Ok(w)
    }

    /// Turns batch-invariant execution on or off.
    pub fn set_deterministic(&mut self, on: bool) {
        self.deterministic = on;
    }

    /// Uses Metal's fused scaled-dot-product-attention kernels (Candle's
    /// `sdpa`, from MLX) where they apply; off, attention runs as plain
    /// matmuls and a softmax. Only takes effect on a Metal device.
    pub fn set_fused_attention(&mut self, on: bool) {
        self.fused_attention = on && self.device.is_metal();
    }

    pub fn fused_attention(&self) -> bool {
        self.fused_attention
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
    fn ffn(&self, f: &Ffn, x: &Tensor, act: Act) -> Result<Tensor> {
        self.ffn_lora(f, x, act, None)
    }

    /// A feed-forward block with the rows' LoRA deltas (`lora` is the layer
    /// and the batch's spans).
    fn ffn_lora(
        &self,
        f: &Ffn,
        x: &Tensor,
        act: Act,
        lora: Option<(usize, &Spans)>,
    ) -> Result<Tensor> {
        let p = |l: &Linear, m: LoraModule, x: &Tensor| match lora {
            Some((li, spans)) => self.proj(l, x, li, m, spans),
            None => self.lin(l, x),
        };
        let act = f.act.unwrap_or(act);
        let act = |t: Tensor| match act {
            Act::Silu => candle_nn::ops::silu(&t),
            Act::GeluTanh => t.gelu(),
            Act::GeluErf => t.gelu_erf(),
            Act::Relu2 => t.relu()?.sqr(),
        };
        let inner = match (&f.gate, f.clamp) {
            (Some(gate), Some((alpha, limit))) => {
                let g = p(gate, LoraModule::Gate, x)?.minimum(limit)?;
                let u = p(&f.up, LoraModule::Up, x)?.clamp(-limit, limit)?;
                let glu = (&g * candle_nn::ops::sigmoid(&(&g * alpha)?)?)?;
                ((u + 1.0)? * glu)?
            }
            (Some(gate), None) => {
                (act(p(gate, LoraModule::Gate, x)?)? * p(&f.up, LoraModule::Up, x)?)?
            }
            (None, _) => act(p(&f.up, LoraModule::Up, x)?)?,
        };
        p(&f.down, LoraModule::Down, &inner)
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

    fn mlp(&self, m: &Mlp, x: &Tensor, act: Act, lora: (usize, &Spans)) -> Result<Tensor> {
        match m {
            Mlp::Dense(f) => self.ffn_lora(f, x, act, Some(lora)),
            Mlp::Moe(moe) => self.moe(moe, x, act),
        }
    }

    /// Top-k routing (see [`Routing`]), then the chosen experts' outputs
    /// summed with their weights. Tokens are grouped per expert, as
    /// SGLang's fused MoE does.
    fn moe(&self, moe: &Moe, x: &Tensor, act: Act) -> Result<Tensor> {
        let logits = self.lin(&moe.router, x)?.to_vec2::<f32>()?;
        let ne = moe.experts.len();
        let mut per_expert: Vec<(Vec<u32>, Vec<f32>)> = vec![(Vec::new(), Vec::new()); ne];
        for (ti, row) in logits.iter().enumerate() {
            for (i, w) in route(&moe.routing, row, moe.top_k.min(ne)) {
                per_expert[i].0.push(ti as u32);
                per_expert[i].1.push(w * moe.scale);
            }
        }
        let mut out = x.zeros_like()?;
        for (ei, (toks, ws)) in per_expert.into_iter().enumerate() {
            if toks.is_empty() {
                continue;
            }
            let n = toks.len();
            let idx = Tensor::from_vec(toks, n, &self.device)?;
            let mut y = self.ffn(&moe.experts[ei], &x.index_select(&idx, 0)?, act)?;
            if let Some(norms) = &moe.out_norms {
                y = candle_nn::ops::rms_norm(&y, &norms.experts[ei], norms.eps)?;
            }
            let w = Tensor::from_vec(ws, (n, 1), &self.device)?;
            out = out.index_add(&idx, &y.broadcast_mul(&w)?, 0)?;
        }
        match &moe.shared {
            Some((shared, Some(gate))) => {
                let g = candle_nn::ops::sigmoid(&self.lin(gate, x)?)?;
                out = (out + self.ffn(shared, x, act)?.broadcast_mul(&g)?)?;
            }
            Some((shared, None)) => {
                let y = self.ffn(shared, x, act)?;
                let y = match &moe.out_norms {
                    Some(n) => candle_nn::ops::rms_norm(&y, &n.shared, n.eps)?,
                    None => y,
                };
                out = (out + y)?;
            }
            None => {}
        }
        Ok(out)
    }

    /// Softmax of `[heads, n, len]` attention scores over the keys; with
    /// attention sinks, each head's sink logit joins every query's softmax
    /// and its probability is dropped.
    /// One row's attention through Metal's fused SDPA kernels, as
    /// `[n, heads * dv]`, or `None` where they do not apply: head sizes
    /// other than 32, 64, 72, 80, 96, 128 and 256, different K and V
    /// widths (MLA), attention sinks, batch-invariant mode, and 2 to 8
    /// queries. One query (decode) uses the vector kernel, which takes no
    /// mask, so only when no sliding window cuts its keys; more than 8
    /// (prefill, chunks, trees) use the full kernel, causal by itself or
    /// with the window or tree mask added, and without soft-capping.
    /// `q` is `[heads, n, d]`; `k` and `v` are `[kv_heads, len, d]` (the
    /// kernels read grouped heads themselves).
    #[allow(clippy::too_many_arguments)]
    fn fused_attn(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        r: &RowInput,
        layer: &Layer,
        len: usize,
        scale: f64,
        softcap: Option<f64>,
    ) -> Result<Option<Tensor>> {
        let (nh, n, d) = q.dims3()?;
        let dv = v.dim(2)?;
        if !self.fused_attention
            || self.deterministic
            || d != dv
            || !matches!(d, 32 | 64 | 72 | 80 | 96 | 128 | 256)
            || layer.sinks.is_some()
            || (2..=8).contains(&n)
        {
            return Ok(None);
        }
        let window = layer.window;
        let (mask, causal) = if n == 1 {
            if window.is_some_and(|w| len > w) {
                return Ok(None);
            }
            (None, false)
        } else {
            if softcap.is_some() {
                return Ok(None);
            }
            match (r.tree, window) {
                (None, None) => (None, true),
                (tree, _) => {
                    let depth = tree.map(tree_depths);
                    let st = r.start;
                    let mut m = Vec::with_capacity(n * len);
                    for i in 0..n {
                        let qp = st + depth.as_ref().map_or(i, |d| d[i]);
                        for j in 0..len {
                            let (seen, kp) = match (tree, &depth) {
                                (Some(t), Some(dp)) if j >= st => {
                                    (tree_sees(t, i, j - st), st + dp[j - st])
                                }
                                (Some(_), _) => (true, j),
                                _ => (j <= qp, j),
                            };
                            let ok = seen && kp <= qp && window.is_none_or(|w| qp - kp < w);
                            m.push(if ok { 0.0f32 } else { f32::NEG_INFINITY });
                        }
                    }
                    let m = Tensor::from_vec(m, (1, 1, n, len), &self.device)?
                        .expand((1, nh, n, len))?
                        .contiguous()?;
                    (Some(m), false)
                }
            }
        };
        let o = candle_nn::ops::sdpa(
            &q.unsqueeze(0)?,
            &k.unsqueeze(0)?,
            &v.unsqueeze(0)?,
            mask.as_ref(),
            causal,
            scale as f32,
            softcap.map_or(1.0, |c| c as f32),
        )?; // [1, heads, n, dv]
        Ok(Some(o.squeeze(0)?.transpose(0, 1)?.reshape((n, nh * dv))?))
    }

    fn attn_softmax(&self, scores: Tensor, layer: &Layer) -> Result<Tensor> {
        let Some(sinks) = &layer.sinks else {
            return candle_nn::ops::softmax_last_dim(&scores);
        };
        let (heads, n, len) = scores.dims3()?;
        let sink = sinks.reshape((heads, 1, 1))?.expand((heads, n, 1))?;
        let all = Tensor::cat(&[&scores, &sink.contiguous()?], 2)?.contiguous()?;
        // Contiguous: Metal's matmul refuses the narrowed strides.
        candle_nn::ops::softmax_last_dim(&all)?
            .narrow(2, 0, len)?
            .contiguous()
    }

    /// DeepSeek MLA's per-head q, k and v for `[T, hidden]` input `x`:
    /// q and k as `[T, heads * (nope + rope)]` with the rotary part turned
    /// (the single rotary key head shared by every head), v as
    /// `[T, heads * v_head_dim]`.
    fn mla_qkv(
        &self,
        m: &Mla,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let cfg = &self.cfg;
        let total = x.dim(0)?;
        let nh = cfg.num_attention_heads;
        let rope_d = cfg.rotary_dim();
        let nope = cfg.head_dim() - rope_d;
        let vd = cfg.v_head_dim();
        let rank = m.kv_a_norm.dim(0)?;
        // `transformers` builds both latent norms with its default 1e-6.
        let eps = 1e-6;
        let q = match &m.q_a {
            Some((a, w)) => {
                let c = candle_nn::ops::rms_norm(&self.lin(a, x)?, w, eps)?;
                self.lin(&m.q_b, &c)?
            }
            None => self.lin(&m.q_b, x)?,
        }
        .reshape((total, nh, nope + rope_d))?;
        let ckv = self.lin(&m.kv_a, x)?;
        let latent =
            candle_nn::ops::rms_norm(&ckv.narrow(1, 0, rank)?.contiguous()?, &m.kv_a_norm, eps)?;
        let kv = self
            .lin(&m.kv_b, &latent)?
            .reshape((total, nh, nope + vd))?;
        let interleaved = cfg.rope_interleaved();
        // [T, heads, rope] -> turned, same shape.
        let turn = |t: Tensor| -> Result<Tensor> {
            let t = t.transpose(0, 1)?.unsqueeze(0)?.contiguous()?;
            let t = if interleaved {
                candle_nn::rotary_emb::rope_i(&t, cos, sin)?
            } else {
                candle_nn::rotary_emb::rope(&t, cos, sin)?
            };
            t.squeeze(0)?.transpose(0, 1)
        };
        let q_pe = turn(q.narrow(2, nope, rope_d)?)?;
        let k_pe = turn(ckv.narrow(1, rank, rope_d)?.reshape((total, 1, rope_d))?)?
            .broadcast_as((total, nh, rope_d))?;
        let q = Tensor::cat(&[&q.narrow(2, 0, nope)?, &q_pe], 2)?;
        let k = Tensor::cat(&[&kv.narrow(2, 0, nope)?, &k_pe], 2)?;
        let v = kv.narrow(2, nope, vd)?.contiguous()?;
        Ok((
            q.reshape((total, nh * (nope + rope_d)))?,
            k.reshape((total, nh * (nope + rope_d)))?,
            v.reshape((total, nh * vd))?,
        ))
    }

    /// Loads `config.json` and `*.safetensors` from a model directory.
    pub fn from_dir(dir: &Path, device: &Device) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)
            .map_err(|e| candle_core::Error::Msg(format!("config.json: {e}")))?;
        let cfg = ModelConfig::from_value(v)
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
        if cfg.is_ergo() {
            return Self::load_ergo_files(&files, &cfg, device);
        }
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
        let mut rng = HostRng(seed);
        let mut normal = |n: usize, scale: f32| rng.normal(n, scale);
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
            // (name, shape, scale) of tensors that are not `[out, in]`
            // weights, and the extra norms, drawn after the weights.
            let mut extra: Vec<(String, Vec<usize>, f32)> = Vec::new();
            let mut extra_norms: Vec<(String, usize)> = Vec::new();
            let mla = cfg.is_mla();
            if mla {
                let rank = cfg.kv_lora_rank.unwrap_or(0);
                let rope = cfg.rotary_dim();
                let nope = d - rope;
                match cfg.q_lora_rank {
                    Some(r) => {
                        mats.push(("self_attn.q_a_proj".into(), r, h));
                        mats.push(("self_attn.q_b_proj".into(), nh * d, r));
                        extra_norms.push(("self_attn.q_a_layernorm".into(), r));
                    }
                    None => mats.push(("self_attn.q_proj".into(), nh * d, h)),
                }
                mats.push(("self_attn.kv_a_proj_with_mqa".into(), rank + rope, h));
                mats.push((
                    "self_attn.kv_b_proj".into(),
                    nh * (nope + cfg.v_head_dim()),
                    rank,
                ));
                extra_norms.push(("self_attn.kv_a_layernorm".into(), rank));
                if cfg.attention_bias {
                    if let Some(r) = cfg.q_lora_rank {
                        extra.push(("self_attn.q_a_proj.bias".into(), vec![r], 0.1));
                    }
                    extra.push((
                        "self_attn.kv_a_proj_with_mqa.bias".into(),
                        vec![rank + rope],
                        0.1,
                    ));
                }
            } else if fam == Family::Phi3 {
                mats.push(("self_attn.qkv_proj".into(), (nh + 2 * nkv) * d, h));
            } else {
                mats.push(("self_attn.q_proj".into(), nh * d, h));
                mats.push(("self_attn.k_proj".into(), nkv * d, h));
                mats.push(("self_attn.v_proj".into(), nkv * d, h));
            }
            mats.push((
                format!("self_attn.{}", cfg.o_name()),
                h,
                nh * cfg.v_head_dim(),
            ));
            if fam == Family::GptOss {
                extra.push(("self_attn.sinks".into(), vec![nh], 1.0));
            }
            if cfg.is_moe_layer(i) {
                let n = cfg.num_experts.unwrap_or(0);
                if mla {
                    let mi = cfg.moe_intermediate_size.unwrap_or(inter);
                    mats.push(("mlp.gate".into(), n, h));
                    for j in 0..n {
                        let e = format!("mlp.experts.{j}");
                        mats.push((format!("{e}.gate_proj"), mi, h));
                        mats.push((format!("{e}.up_proj"), mi, h));
                        mats.push((format!("{e}.down_proj"), h, mi));
                    }
                    if let Some(si) = cfg.n_shared_experts.filter(|&k| k > 0) {
                        let si = si * mi;
                        mats.push(("mlp.shared_experts.gate_proj".into(), si, h));
                        mats.push(("mlp.shared_experts.up_proj".into(), si, h));
                        mats.push(("mlp.shared_experts.down_proj".into(), h, si));
                        if cfg.mlp_bias() {
                            for (name, n) in [("gate_proj", si), ("up_proj", si), ("down_proj", h)]
                            {
                                extra.push((
                                    format!("mlp.shared_experts.{name}.bias"),
                                    vec![n],
                                    0.1,
                                ));
                            }
                        }
                    }
                    if fam == Family::DeepseekV3 {
                        extra.push(("mlp.gate.e_score_correction_bias".into(), vec![n], 0.1));
                    }
                } else if fam == Family::GptOss {
                    extra.push(("mlp.router.weight".into(), vec![n, h], 1.0));
                    extra.push(("mlp.router.bias".into(), vec![n], 0.1));
                    extra.push(("mlp.experts.gate_up_proj".into(), vec![n, h, 2 * inter], s));
                    extra.push((
                        "mlp.experts.gate_up_proj_bias".into(),
                        vec![n, 2 * inter],
                        0.1,
                    ));
                    extra.push(("mlp.experts.down_proj".into(), vec![n, inter, h], s));
                    extra.push(("mlp.experts.down_proj_bias".into(), vec![n, h], 0.1));
                } else if fam == Family::Mixtral {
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
                let [gate, up, down] = cfg.mlp_names();
                if cfg.gated_mlp() {
                    mats.push((format!("mlp.{gate}"), inter, h));
                }
                mats.push((format!("mlp.{up}"), inter, h));
                mats.push((format!("mlp.{down}"), h, inter));
            }
            for (name, out, inp) in mats {
                // Routers get a larger scale so routing is not uniform
                // (DeepSeek-V3's sigmoid scores a smaller one, so they do not
                // saturate).
                let scale = match name.ends_with(".gate") {
                    true if fam == Family::DeepseekV3 => 0.3,
                    true => 1.0,
                    false => s,
                };
                put(
                    format!("{p}.{name}.weight"),
                    vec![out, inp],
                    normal(out * inp, scale),
                )?;
            }
            for (name, shape, scale) in extra {
                let n = shape.iter().product();
                put(format!("{p}.{name}"), shape, normal(n, scale))?;
            }
            for (name, n) in extra_norms {
                let v = norm_w(n, &mut normal);
                put(format!("{p}.{name}.weight"), vec![n], v)?;
            }
            if cfg.qkv_bias() && !mla {
                for (name, out) in [("q_proj", nh * d), ("k_proj", nkv * d), ("v_proj", nkv * d)] {
                    put(
                        format!("{p}.self_attn.{name}.bias"),
                        vec![out],
                        normal(out, 0.1),
                    )?;
                }
            }
            if cfg.o_bias() {
                let name = format!("{p}.self_attn.{}.bias", cfg.o_name());
                put(name, vec![h], normal(h, 0.1))?;
            }
            if cfg.mlp_bias() && !cfg.is_moe_layer(i) {
                let [gate, up, down] = cfg.mlp_names();
                if cfg.gated_mlp() {
                    put(
                        format!("{p}.mlp.{gate}.bias"),
                        vec![inter],
                        normal(inter, 0.1),
                    )?;
                }
                put(
                    format!("{p}.mlp.{up}.bias"),
                    vec![inter],
                    normal(inter, 0.1),
                )?;
                put(format!("{p}.mlp.{down}.bias"), vec![h], normal(h, 0.1))?;
            }
            let qk_shapes = match cfg.qk_norm() {
                QkNorm::None => None,
                QkNorm::RmsPerHead => Some((vec![d], vec![d])),
                QkNorm::RmsFull => Some((vec![nh * d], vec![nkv * d])),
                QkNorm::LayerPerHead => Some((vec![nh, d], vec![nkv, d])),
            };
            if let Some((qs, ks)) = qk_shapes {
                for (name, shape) in [("q_norm", qs), ("k_norm", ks)] {
                    let v = norm_w(shape.iter().product(), &mut normal);
                    put(format!("{p}.self_attn.{name}.weight"), shape, v)?;
                }
            }
            let norms: &[&str] = match cfg.block() {
                Block::PreNorm => &["input_layernorm", "post_attention_layernorm"],
                Block::Sandwich => &[
                    "input_layernorm",
                    "post_attention_layernorm",
                    "pre_feedforward_layernorm",
                    "post_feedforward_layernorm",
                ],
                Block::PostNorm => &["post_attention_layernorm", "post_feedforward_layernorm"],
                Block::Parallel => &["input_layernorm"],
            };
            for name in norms {
                let v = norm_w(h, &mut normal);
                put(format!("{p}.{name}.weight"), vec![h], v)?;
                if cfg.norm_kind() == (NormKind::Layer { bias: true }) {
                    put(format!("{p}.{name}.bias"), vec![h], normal(h, 0.1))?;
                }
            }
        }
        let v = norm_w(h, &mut normal);
        let final_norm = cfg.final_norm_name();
        put(format!("model.{final_norm}.weight"), vec![h], v)?;
        if cfg.norm_kind() == (NormKind::Layer { bias: true }) {
            put(format!("model.{final_norm}.bias"), vec![h], normal(h, 0.1))?;
        }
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
            if cfg.lm_head_bias() {
                let n = cfg.vocab_size;
                put("lm_head.bias".into(), vec![n], normal(n, 0.1))?;
            }
        }
        if let Some(vc) = &cfg.vision_config {
            for (name, shape, init) in vision::weight_specs(vc, h, cfg.is_qwen2_5_vl()) {
                let n = shape.iter().product();
                let v = match init {
                    vision::Init::Normal(s) => normal(n, s),
                    vision::Init::NormWeight => {
                        normal(n, 0.1).into_iter().map(|x| x + 1.0).collect()
                    }
                };
                put(format!("visual.{name}"), shape, v)?;
            }
        }
        Ok(w)
    }

    /// A randomly initialised model (see [`Llama::random_weights`]).
    pub fn random(cfg: &ModelConfig, seed: u64, device: &Device) -> Result<Self> {
        if cfg.is_ergo() {
            return Self::load_ergo(
                Self::random_ergo_checkpoint(cfg, seed, device)?,
                cfg,
                device,
            );
        }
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

    /// Whether the model has a vision tower (takes images).
    pub fn is_multimodal(&self) -> bool {
        self.vision.is_some()
    }

    /// One image's or video's LLM embeddings (`get_image_features`,
    /// `get_video_features`): its pixel values (`[t * h * w, patch_dim]`,
    /// as the image or video processor returns them) through the vision
    /// tower and merger, `[t * h * w / merge^2, hidden]` flattened. A
    /// video's frames (temporal patches) attend within themselves.
    pub fn encode_media(&self, pixel_values: &[f32], grid_thw: [usize; 3]) -> Result<Vec<f32>> {
        let v = self
            .vision
            .as_ref()
            .ok_or_else(|| msg("this model has no vision tower"))?;
        v.forward(pixel_values, grid_thw)?
            .flatten_all()?
            .to_vec1::<f32>()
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
        KvPool::with_widths(
            self.cfg.num_hidden_layers,
            capacity,
            self.cfg.kv_width(),
            self.cfg.v_width(),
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
        Ok(self.forward_core(rows, adapters, kv, None, &[])?.0)
    }

    /// [`forward_lora`](Self::forward_lora) for a vision-language model:
    /// `mm[i]` gives `rows[i]` its M-RoPE positions and image embeddings
    /// (missing entries are text).
    pub fn forward_mm(
        &self,
        rows: &[RowInput],
        adapters: &[Option<usize>],
        mm: &[RowMm],
        kv: &mut KvPool,
    ) -> Result<Vec<Vec<f32>>> {
        Ok(self.forward_core(rows, adapters, kv, None, mm)?.0)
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
        self.forward_mm_with_hidden(rows, adapters, &[], kv)
    }

    /// [`forward_with_hidden`](Self::forward_with_hidden) with each row's
    /// M-RoPE positions and image or video embeddings, as
    /// [`forward_mm`](Self::forward_mm).
    pub fn forward_mm_with_hidden(
        &self,
        rows: &[RowInput],
        adapters: &[Option<usize>],
        mm: &[RowMm],
        kv: &mut KvPool,
    ) -> Result<RowsAndHidden> {
        let (out, h) = self.forward_core(rows, adapters, kv, None, mm)?;
        let width = self.cfg.hidden_size * self.capture.len().max(1);
        Ok((out, split_rows(rows, h, width)?))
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
        self.forward_eagle_mm(rows, aux, &[], kv)
    }

    /// [`forward_eagle`](Self::forward_eagle) with input embeddings that
    /// replace some token embeddings and M-RoPE positions per row (SGLang's
    /// `forward_batch.mm_input_embeds` and `mrope_positions`, which an
    /// EAGLE3 head reads for a request with images or videos).
    pub fn forward_eagle_mm(
        &self,
        rows: &[RowInput],
        aux: &[f32],
        mm: &[RowMm],
        kv: &mut KvPool,
    ) -> Result<RowsAndHidden> {
        if self.eagle_fc.is_none() {
            return Err(candle_core::Error::Msg("not an EAGLE head".into()));
        }
        let (out, h) = self.forward_core(rows, &[], kv, Some(aux), mm)?;
        Ok((out, split_rows(rows, h, self.cfg.hidden_size)?))
    }

    /// Whether the model turns q and k by M-RoPE (its config has an
    /// `mrope_section`).
    pub fn uses_mrope(&self) -> bool {
        self.mrope.is_some()
    }

    /// M-RoPE's cos and sin per token (`apply_multimodal_rotary_pos_emb`):
    /// the first `section[0]` frequency pairs turn by the temporal
    /// position, the next `section[1]` by the height and the rest by the
    /// width position. Text tokens have the same position on every axis,
    /// which is the ordinary rotary embedding.
    fn mrope_cos_sin(
        &self,
        rows: &[RowInput],
        mm: &[RowMm],
        flat: &[u32],
        section: [usize; 3],
    ) -> Result<(Tensor, Tensor)> {
        let total = flat.len();
        let mut axes = [
            Vec::with_capacity(total),
            Vec::with_capacity(total),
            Vec::with_capacity(total),
        ];
        let mut off = 0;
        for (i, r) in rows.iter().enumerate() {
            let n = r.tokens.len();
            match mm.get(i).and_then(|m| m.positions) {
                Some(p) => {
                    if p.len() != n {
                        return Err(msg(format!(
                            "a row has {n} tokens and {} M-RoPE positions",
                            p.len()
                        )));
                    }
                    for x in p {
                        for (a, v) in axes.iter_mut().zip(x) {
                            a.push(*v);
                        }
                    }
                }
                None => {
                    for a in axes.iter_mut() {
                        a.extend_from_slice(&flat[off..off + n]);
                    }
                }
            }
            off += n;
        }
        let mut cos = Vec::with_capacity(3);
        let mut sin = Vec::with_capacity(3);
        let mut from = 0;
        for (a, &width) in axes.into_iter().zip(&section) {
            let p = Tensor::from_vec(a, total, &self.device)?;
            cos.push(self.cos.index_select(&p, 0)?.narrow(1, from, width)?);
            sin.push(self.sin.index_select(&p, 0)?.narrow(1, from, width)?);
            from += width;
        }
        Ok((
            Tensor::cat(&cos, 1)?.contiguous()?,
            Tensor::cat(&sin, 1)?.contiguous()?,
        ))
    }

    /// The token embeddings `[total, hidden]` with each row's image
    /// embedding runs written over them (`embed_mm_inputs`).
    fn replace_embeds(&self, h: Tensor, rows: &[RowInput], mm: &[RowMm]) -> Result<Tensor> {
        let hidden = self.cfg.hidden_size;
        let mut parts = Vec::new();
        let mut off = 0;
        for (i, r) in rows.iter().enumerate() {
            let n = r.tokens.len();
            let mut at = 0;
            let mut runs: Vec<&(usize, &[f32])> = mm
                .get(i)
                .map(|m| m.embeds.iter().collect())
                .unwrap_or_default();
            runs.sort_by_key(|(s, _)| *s);
            for &&(s, e) in &runs {
                let k = e.len() / hidden;
                if e.len() % hidden != 0 || s < at || s + k > n {
                    return Err(msg("an embedding run does not fit its row"));
                }
                if s > at {
                    parts.push(h.narrow(0, off + at, s - at)?);
                }
                parts.push(Tensor::from_slice(e, (k, hidden), &self.device)?);
                at = s + k;
            }
            if n > at {
                parts.push(h.narrow(0, off + at, n - at)?);
            }
            off += n;
        }
        Tensor::cat(&parts, 0)
    }

    fn forward_core(
        &self,
        rows: &[RowInput],
        adapters: &[Option<usize>],
        kv: &mut KvPool,
        aux: Option<&[f32]>,
        mm: &[RowMm],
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
        // The value head size (narrower than `d` in MLA).
        let dv = cfg.v_head_dim();
        let mut ids = Vec::new();
        let mut positions = Vec::new();
        for r in rows {
            assert_eq!(
                r.kv_indices.len(),
                r.start + r.tokens.len(),
                "a row needs one slot per position"
            );
            ids.extend_from_slice(r.tokens);
            match r.tree {
                Some(t) => {
                    assert_eq!(t.len(), r.tokens.len(), "one parent per tree token");
                    if self.deterministic {
                        return Err(candle_core::Error::Msg(
                            "tree verification is not batch-invariant".into(),
                        ));
                    }
                    positions.extend(tree_depths(t).into_iter().map(|d| (r.start + d) as u32));
                }
                None => positions.extend((r.start..r.start + r.tokens.len()).map(|p| p as u32)),
            }
        }
        let total = ids.len();
        if total == 0 {
            return Ok((rows.iter().map(|_| Vec::new()).collect(), None));
        }
        let ids = Tensor::from_vec(ids, total, &self.device)?;
        let pos = Tensor::from_vec(positions.clone(), total, &self.device)?;
        let (cos, sin) = match self.mrope {
            Some(sec) if mm.iter().any(|m| m.positions.is_some()) => {
                self.mrope_cos_sin(rows, mm, &positions, sec)?
            }
            _ => (
                self.cos.index_select(&pos, 0)?,
                self.sin.index_select(&pos, 0)?,
            ),
        };
        let local = match &self.local_rope {
            Some((c, s)) => Some((c.index_select(&pos, 0)?, s.index_select(&pos, 0)?)),
            None => None,
        };
        let eps = cfg.norm_eps() as f32;
        let qk_eps = cfg.rms_norm_eps as f32;
        let ln_eps = cfg.layer_norm_eps.unwrap_or(1e-5) as f32;
        let scale = cfg.attn_scale();
        let softcap = cfg.attn_logit_softcapping;
        let act = cfg.act();
        let rd = cfg.rotary_dim();
        let interleaved = cfg.rope_interleaved();
        let residual = cfg.residual_scale();

        let mut h = self.embed.forward(&ids)?;
        if let Some(s) = cfg.embed_scale() {
            h = (h * s)?;
        }
        if mm.iter().any(|m| !m.embeds.is_empty()) {
            h = self.replace_embeds(h, rows, mm)?;
        }
        // An EAGLE3 head's first layer input (`cat(input_layernorm(embed),
        // hidden_norm(hidden))`); `h` becomes the hidden state, the residual.
        let mut eagle3_x = None;
        if let (Some(e3), Some(fc)) = (&self.eagle3, &self.eagle_fc) {
            let aux = aux.ok_or_else(|| {
                candle_core::Error::Msg("an EAGLE3 head needs hidden states".into())
            })?;
            let wide = e3.n_aux * e3.in_width;
            let hid = if aux.len() == total * wide {
                // Target states: optional norms, then `fc`.
                let mut a = Tensor::from_slice(aux, (total, wide), &self.device)?;
                if let Some(w) = &e3.input_norm {
                    a = candle_nn::ops::rms_norm(&a, w, qk_eps)?;
                }
                if let Some(ws) = &e3.fc_norms {
                    let parts = ws
                        .iter()
                        .enumerate()
                        .map(|(i, w)| {
                            let c = a.narrow(1, i * e3.in_width, e3.in_width)?.contiguous()?;
                            candle_nn::ops::rms_norm(&c, w, qk_eps)
                        })
                        .collect::<Result<Vec<_>>>()?;
                    a = Tensor::cat(&parts, 1)?;
                }
                self.lin(fc, &a)?
            } else if aux.len() == total * cfg.hidden_size {
                // The head's own output from the step before.
                Tensor::from_slice(aux, (total, cfg.hidden_size), &self.device)?
            } else {
                return Err(candle_core::Error::Msg(format!(
                    "EAGLE3 input: {} floats for {total} tokens",
                    aux.len()
                )));
            };
            let e = match &self.layers[0].input_norm {
                Some(n) => n.forward(&h, eps)?,
                None => h.clone(),
            };
            let hn = candle_nn::ops::rms_norm(&hid.contiguous()?, &e3.hidden_norm, qk_eps)?;
            eagle3_x = Some(Tensor::cat(&[&e, &hn], 1)?);
            h = hid;
        } else if let Some(fc) = &self.eagle_fc {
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
        let mut captured = Vec::with_capacity(self.capture.len());
        for (li, layer) in self.layers.iter().enumerate() {
            let scale = layer.scale.unwrap_or(scale);
            for &c in &self.capture {
                if c == li {
                    captured.push(h.clone());
                }
            }
            let x = match (&layer.input_norm, eagle3_x.take()) {
                (_, Some(x)) => x,
                (Some(n), None) if !(li == 0 && self.eagle_fc.is_some()) => n.forward(&h, eps)?,
                _ => h.clone(),
            };
            let (cos, sin) = match (&local, layer.local_rope) {
                (Some((c, s)), true) => (c, s),
                _ => (&cos, &sin),
            };
            let rope = |t: Tensor, heads: usize, qk_norm: Option<&QkW>| -> Result<Tensor> {
                // [T, heads*d] -> [1, heads, T, d] for rope, then back.
                let t = match qk_norm {
                    Some(QkW::Full(w)) => candle_nn::ops::rms_norm(&t.contiguous()?, w, qk_eps)?,
                    _ => t,
                };
                let mut t = t.reshape((total, heads, d))?;
                match qk_norm {
                    Some(QkW::Head(w)) => {
                        t = candle_nn::ops::rms_norm(&t.contiguous()?, w, qk_eps)?;
                    }
                    Some(QkW::HeadLayer(w)) => t = layer_norm(&t, ln_eps)?.broadcast_mul(w)?,
                    _ => {}
                }
                if !layer.rope {
                    return t.reshape((total, heads * d));
                }
                let t = t.transpose(0, 1)?.unsqueeze(0)?.contiguous()?;
                let turn = |t: &Tensor| {
                    if interleaved {
                        candle_nn::rotary_emb::rope_i(t, cos, sin)
                    } else {
                        candle_nn::rotary_emb::rope(t, cos, sin)
                    }
                };
                let t = if rd == d {
                    turn(&t)?
                } else {
                    // Partial rotary: the first `rd` dims turn, the rest pass.
                    let r = turn(&t.narrow(3, 0, rd)?.contiguous()?)?;
                    Tensor::cat(&[&r, &t.narrow(3, rd, d - rd)?], 3)?
                };
                t.squeeze(0)?.transpose(0, 1)?.reshape((total, heads * d))
            };
            let (q, k, v) = match &layer.qkv {
                Qkv::Mha { q, k, v } => (
                    rope(
                        self.proj(q, &x, li, LoraModule::Q, &spans)?,
                        nh,
                        layer.q_norm.as_ref(),
                    )?,
                    rope(
                        self.proj(k, &x, li, LoraModule::K, &spans)?,
                        nkv,
                        layer.k_norm.as_ref(),
                    )?,
                    self.proj(v, &x, li, LoraModule::V, &spans)?,
                ),
                Qkv::Mla(m) => self.mla_qkv(m, &x, cos, sin)?,
            };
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
                // [nkv, len, d]
                let heads = |t: Vec<f32>, d: usize| -> Result<Tensor> {
                    Tensor::from_vec(t, (len, nkv, d), &self.device)?
                        .transpose(0, 1)?
                        .contiguous()
                };
                let (kh, vh) = (heads(kr, d)?, heads(vr, dv)?);
                let qr = q
                    .narrow(0, off, n)?
                    .reshape((n, nh, d))?
                    .transpose(0, 1)?
                    .contiguous()?; // [nh, n, d]
                if let Some(o) = self.fused_attn(&qr, &kh, &vh, r, layer, len, scale, softcap)? {
                    outs.push(o);
                    off += n;
                    continue;
                }
                let expand = |t: &Tensor, d: usize| -> Result<Tensor> {
                    t.unsqueeze(1)?
                        .expand((nkv, rep, len, d))?
                        .reshape((nh, len, d))
                };
                let kr = expand(&kh, d)?;
                let vr = expand(&vh, dv)?;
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
                        let p = self.attn_softmax(soft((qi.matmul(&ki)? * scale)?)?, layer)?;
                        rows_out.push(p.matmul(&vi)?.transpose(0, 1)?.reshape((1, nh * dv))?);
                    }
                    outs.push(Tensor::cat(&rows_out, 0)?);
                    off += n;
                    continue;
                }
                let scores = soft((qr.matmul(&kr.transpose(1, 2)?.contiguous()?)? * scale)?)?; // [nh, n, len]
                let window = layer.window;
                let mask: Vec<f32> = match r.tree {
                    None => (0..n)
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
                        .collect(),
                    Some(t) => {
                        let depth = tree_depths(t);
                        let st = r.start;
                        (0..n)
                            .flat_map(|i| {
                                let qp = st + depth[i];
                                let depth = &depth;
                                (0..len).map(move |j| {
                                    let (seen, kp) = if j < st {
                                        (true, j)
                                    } else {
                                        (tree_sees(t, i, j - st), st + depth[j - st])
                                    };
                                    if seen && window.is_none_or(|w| qp - kp < w) {
                                        0.0
                                    } else {
                                        f32::NEG_INFINITY
                                    }
                                })
                            })
                            .collect()
                    }
                };
                let mask = Tensor::from_vec(mask, (1, n, len), &self.device)?;
                let p = self.attn_softmax(scores.broadcast_add(&mask)?, layer)?;
                let o = p.matmul(&vr.contiguous()?)?; // [nh, n, dv]
                outs.push(o.transpose(0, 1)?.reshape((n, nh * dv))?);
                off += n;
            }
            let attn = Tensor::cat(&outs, 0)?;
            let attn = self.proj(&layer.o, &attn, li, LoraModule::O, &spans)?;
            let attn = match &layer.attn_out_norm {
                Some(n) => n.forward(&attn, eps)?,
                None => attn,
            };
            let res = |t: Tensor| match residual {
                Some(r) => t * r,
                None => Ok(t),
            };
            if layer.parallel {
                // Cohere, Phi: attention and MLP both read the input norm.
                let y = self.mlp(&layer.mlp, &x, act, (li, &spans))?;
                h = ((h + res(attn)?)? + res(y)?)?;
                continue;
            }
            h = match &layer.blend {
                Some([(bc, rc), _]) => (attn.broadcast_mul(bc)? + h.broadcast_mul(rc)?)?,
                None => (h + res(attn)?)?,
            };
            let x = match &layer.pre_mlp_norm {
                Some(n) => n.forward(&h, eps)?,
                None => h.clone(),
            };
            let y = self.mlp(&layer.mlp, &x, act, (li, &spans))?;
            let y = match &layer.mlp_out_norm {
                Some(n) => n.forward(&y, eps)?,
                None => y,
            };
            h = match &layer.blend {
                Some([_, (bc, rc)]) => (y.broadcast_mul(bc)? + h.broadcast_mul(rc)?)?,
                None => (h + res(y)?)?,
            };
        }
        // `h` feeds the LM head; `out_h` is what goes back to the caller
        // (a draft head's next input, or a target's states for its head).
        let (h, out_h) = match &self.eagle3 {
            // SGLang: logits from `norm(h)`, the residual `h` for the next
            // step (or the normed output with `norm_output`).
            Some(e3) => {
                let n = self.norm.forward(&h, eps)?;
                let out = if e3.norm_output { n.clone() } else { h };
                (n, out)
            }
            None if self.eagle_fc.is_some() => (h.clone(), h),
            None => {
                let n = self.norm.forward(&h, eps)?;
                (n.clone(), n)
            }
        };
        let out_h = if captured.is_empty() {
            out_h
        } else {
            Tensor::cat(&captured, 1)?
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
                    let l = match cfg.logits_scale() {
                        Some(m) => (l * m)?,
                        None => l,
                    };
                    let l = match cfg.final_logit_softcapping {
                        Some(c) => ((l / c)?.tanh()? * c)?,
                        None => l,
                    };
                    l.flatten_all()?.to_vec1::<f32>()?
                }
            });
            off += n;
        }
        Ok((out, Some(out_h)))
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

/// Whether two rows use the same adapter (by identity).
fn same(a: Option<&LoraAdapter>, b: Option<&LoraAdapter>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => std::ptr::eq(x, y),
        _ => false,
    }
}

/// The experts a token goes to and their weights (before the routed
/// scaling factor), from its router logits.
fn route(routing: &Routing, logits: &[f32], top_k: usize) -> Vec<(usize, f32)> {
    let ne = logits.len();
    // The `top_k` largest of `key` (lowest index first among equals).
    let top = |key: &[f32], k: usize| -> Vec<usize> {
        let mut idx: Vec<usize> = (0..key.len()).collect();
        idx.sort_by(|&a, &b| key[b].total_cmp(&key[a]).then(a.cmp(&b)));
        idx.truncate(k);
        idx
    };
    // Keeps the experts of the `keep` groups (of `n` equal ones) whose
    // `group_score` is highest; the others get `fill`.
    let limit_groups = |key: &mut [f32], (n, keep): (usize, usize), fill: f32, two: bool| {
        let size = ne / n;
        let scores: Vec<f32> = key
            .chunks(size)
            .map(|g| {
                if two {
                    let t = top(g, 2);
                    t.iter().map(|&i| g[i]).sum()
                } else {
                    g.iter().copied().fold(f32::NEG_INFINITY, f32::max)
                }
            })
            .collect();
        let kept = top(&scores, keep);
        for (gi, g) in key.chunks_mut(size).enumerate() {
            if !kept.contains(&gi) {
                g.iter_mut().for_each(|x| *x = fill);
            }
        }
    };
    match routing {
        Routing::Softmax { norm, groups } => {
            let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = logits.iter().map(|l| (l - m).exp()).collect();
            let z: f32 = e.iter().sum();
            let p: Vec<f32> = e.iter().map(|x| x / z).collect();
            // Ranked by `e` (the order of `p`).
            let mut key = e;
            if let Some(g) = groups {
                limit_groups(&mut key, *g, 0.0, false);
            }
            let idx = top(&key, top_k);
            let sel: f32 = idx.iter().map(|&i| p[i]).sum();
            idx.into_iter()
                .map(|i| (i, if *norm { p[i] / sel } else { p[i] }))
                .collect()
        }
        Routing::Sigmoid { bias, groups, norm } => {
            let scores: Vec<f32> = logits.iter().map(|&l| 1.0 / (1.0 + (-l).exp())).collect();
            let mut choice: Vec<f32> = scores.iter().zip(bias).map(|(s, b)| s + b).collect();
            limit_groups(&mut choice, *groups, f32::NEG_INFINITY, true);
            let idx = top(&choice, top_k);
            let sel: f32 = idx.iter().map(|&i| scores[i]).sum::<f32>() + 1e-20;
            idx.into_iter()
                .map(|i| (i, if *norm { scores[i] / sel } else { scores[i] }))
                .collect()
        }
        Routing::TopKSoftmax => {
            let idx = top(logits, top_k);
            let m = logits[idx[0]];
            let e: Vec<f32> = idx.iter().map(|&i| (logits[i] - m).exp()).collect();
            let z: f32 = e.iter().sum();
            idx.into_iter().zip(e).map(|(i, e)| (i, e / z)).collect()
        }
    }
}
