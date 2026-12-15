//! Ergo (`ErgoForCausalLM`, SGLang's `models/ergo.py`) in the decoder:
//! its checkpoint names and layouts as SGLang's `load_weights` reads them,
//! seeded random checkpoints in that form for tests, and its residual
//! coefficients.
//!
//! A block is `res = bc * norm(attn(norm(res))) + rc * res` and the same
//! around the MLP (SGLang's fused `ergo_norm_residual_norm`), where `bc` and
//! `rc` come from a learned per-channel `scale` (`ErgoResidual`). Attention
//! has a fused `wqkv`, per-head q/k RMSNorm, and is local (sliding window,
//! interleaved rotary) except on every `global_attention_every_n_layers`-th
//! layer (no rotary, `global_attention_scale`). The MLP is a gated SiLU
//! `up_gate` (`[up, gate]` rows) in dense models; MoE models start with
//! `num_dense_blocks` non-gated ReLU² layers, then route with sigmoid scores
//! plus `router_bias` to ReLU² experts whose outputs are each RMS-normed
//! with their own scale before the weighted sum, plus a ReLU² shared expert
//! with its own output norm.
//!
//! Not ported: mxfp8 / mxfp4 expert quantization, mega-MoE, DeepEP and
//! TP/EP sharding (CUDA kernels and several GPUs), the bf16 compute of the
//! dense path (everything here runs in float32; only the router's weights
//! are rounded to bf16, as SGLang stores them).

use std::collections::{BTreeSet, HashMap};
use std::path::PathBuf;

use super::*;

const STACKS: [&str; 2] = ["up_proj", "down_proj"];

/// `ErgoResidual.refresh_coefficients`: `sigmoid(s)` for the branch and
/// `sqrt(1 - sigmoid(s)^2)` for the residual, in the cancellation-free form
/// `sigmoid(s) * sqrt(2 e^-s + e^-2s)` from `s = 1` up.
fn residual_coefficients(scale: &[f32]) -> (Vec<f32>, Vec<f32>) {
    scale
        .iter()
        .map(|&s| {
            let sig = 1.0 / (1.0 + (-s).exp());
            let rc = if s < 1.0 {
                (1.0 - sig * sig).sqrt()
            } else {
                sig * (2.0 * (-s).exp() + (-2.0 * s).exp()).sqrt()
            };
            (sig, rc)
        })
        .unzip()
}

/// Python's repr of a list of strings.
fn py_list(names: &[String]) -> String {
    let items: Vec<String> = names.iter().map(|n| format!("'{n}'")).collect();
    format!("[{}]", items.join(", "))
}

/// The width of layer `i`'s dense MLP and whether it is gated: SiLU over
/// `intermediate_size` in a dense model, ReLU² over
/// `first_dense_intermediate_size` before a MoE model's routed layers.
fn dense_kind(cfg: &ModelConfig) -> (usize, bool) {
    if cfg.num_experts.unwrap_or(0) == 0 {
        (cfg.intermediate_size, true)
    } else {
        (
            cfg.first_dense_intermediate_size
                .unwrap_or(cfg.intermediate_size),
            false,
        )
    }
}

/// Every checkpoint name and its shape, SGLang's `_checkpoint_weight_names`
/// (with its `model.` prefix, which checkpoints leave out except on
/// `output.`). Expert stacks are `[experts, ...]`.
fn ergo_shapes(cfg: &ModelConfig) -> Vec<(String, Vec<usize>)> {
    let (h, hd) = (cfg.hidden_size, cfg.head_dim());
    let (nh, nkv) = (cfg.num_attention_heads, cfg.num_kv_heads());
    let ne = cfg.num_experts.unwrap_or(0);
    let mi = cfg.moe_intermediate_size.unwrap_or(cfg.intermediate_size);
    let si = cfg.shared_intermediate_size.unwrap_or(mi);
    let (di, gated) = dense_kind(cfg);
    let mut v = vec![(
        "model.tok_embeddings.weight".to_string(),
        vec![cfg.vocab_size, h],
    )];
    for i in 0..cfg.num_hidden_layers {
        let p = format!("model.layers.{i}");
        let mut put = |n: &str, shape: Vec<usize>| v.push((format!("{p}.{n}"), shape));
        put("attention_norm.weight", vec![h]);
        put("attention.wqkv.weight", vec![(nh + 2 * nkv) * hd, h]);
        put("attention.wo.weight", vec![h, nh * hd]);
        put("attention.q_norm.weight", vec![hd]);
        put("attention.k_norm.weight", vec![hd]);
        put("post_attention_norm.weight", vec![h]);
        put("post_attention_residual.scale", vec![h]);
        put("ffn_norm.weight", vec![h]);
        if cfg.is_moe_layer(i) {
            put("feed_forward.gate_kernel", vec![h, ne]);
            put("feed_forward.router_bias", vec![ne]);
            put("feed_forward.expert_output_norm.scale", vec![ne, h]);
            put("feed_forward.shared_up_proj", vec![h, si]);
            put("feed_forward.shared_down_proj", vec![si, h]);
            put("feed_forward.shared_expert_output_norm.scale", vec![h]);
            put("feed_forward.up_proj", vec![ne, h, mi]);
            put("feed_forward.down_proj", vec![ne, mi, h]);
        } else if gated {
            put("feed_forward.up_gate.weight", vec![2 * di, h]);
            put("feed_forward.down.weight", vec![h, di]);
        } else {
            put("feed_forward.up.weight", vec![di, h]);
            put("feed_forward.down.weight", vec![h, di]);
        }
        put("post_ffn_norm.weight", vec![h]);
        put("post_ffn_residual.scale", vec![h]);
    }
    v.push(("model.norm.weight".into(), vec![h]));
    v.push(("output.weight".into(), vec![cfg.vocab_size, h]));
    v
}

fn is_stack(name: &str) -> bool {
    STACKS
        .iter()
        .any(|s| name.ends_with(&format!(".feed_forward.{s}")))
}

/// `name[a:b]`: the name and the first expert a slice of a stack holds.
fn split_slice(name: &str) -> (&str, usize) {
    if let Some(open) = name
        .strip_suffix(']')
        .and_then(|n| n.rfind('[').map(|i| (n, i)))
    {
        let (n, i) = open;
        if let Some((a, b)) = n[i + 1..].split_once(':') {
            if !a.is_empty()
                && !b.is_empty()
                && a.bytes().all(|c| c.is_ascii_digit())
                && b.bytes().all(|c| c.is_ascii_digit())
            {
                if let Ok(first) = a.parse() {
                    return (&n[..i], first);
                }
            }
        }
    }
    (name, 0)
}

/// Rounds to bf16 and back (round to nearest even, as torch's
/// `.to(torch.bfloat16)`).
fn bf16_round(t: &Tensor) -> Result<Tensor> {
    let v: Vec<f32> = t
        .flatten_all()?
        .to_vec1::<f32>()?
        .into_iter()
        .map(|x| half::bf16::from_f32(x).to_f32())
        .collect();
    Tensor::from_vec(v, t.shape(), t.device())
}

fn lin(w: Tensor) -> Result<Linear> {
    Ok(Linear::new(w.contiguous()?, None))
}

impl Llama {
    /// A seeded random Ergo checkpoint, under SGLang's names and layouts:
    /// the router's `gate_kernel` and the shared expert's projections
    /// transposed, expert stacks `up_proj` `[E, hidden, inter]` and
    /// `down_proj` `[E, inter, hidden]` split in two `name[a:b]` slices.
    pub(crate) fn random_ergo_checkpoint(
        cfg: &ModelConfig,
        seed: u64,
        device: &Device,
    ) -> Result<HashMap<String, Tensor>> {
        let mut rng = HostRng(seed);
        let ne = cfg.num_experts.unwrap_or(0);
        let mut out = HashMap::new();
        for (name, shape) in ergo_shapes(cfg) {
            let n: usize = shape.iter().product();
            let fan_in = *shape.last().unwrap() as f32;
            let leaf = name.rsplit('.').next().unwrap();
            let data = if name.ends_with("residual.scale") {
                // Spread out, so both forms of the residual coefficient run.
                rng.normal(n, 1.5)
            } else if name.ends_with("norm.weight") || name.ends_with("norm.scale") {
                rng.normal(n, 0.1).into_iter().map(|x| x + 1.0).collect()
            } else if leaf == "router_bias" {
                rng.normal(n, 0.1)
            } else if leaf == "gate_kernel" {
                // Small, so the sigmoid scores stay apart.
                rng.normal(n, 0.3 / (cfg.hidden_size as f32).sqrt())
            } else if name.ends_with("tok_embeddings.weight") {
                rng.normal(n, 1.0)
            } else {
                // These are stored `[in, out]`.
                let fan_in = match leaf {
                    "shared_up_proj" | "shared_down_proj" | "up_proj" | "down_proj" => {
                        shape[shape.len() - 2] as f32
                    }
                    _ => fan_in,
                };
                rng.normal(n, 1.0 / fan_in.sqrt())
            };
            let t = Tensor::from_vec(data, shape.as_slice(), device)?;
            let key = name.strip_prefix("model.").unwrap_or(&name).to_string();
            if is_stack(&name) && ne >= 2 {
                let k = ne / 2;
                out.insert(format!("{key}[0:{k}]"), t.narrow(0, 0, k)?.contiguous()?);
                out.insert(
                    format!("{key}[{k}:{ne}]"),
                    t.narrow(0, k, ne - k)?.contiguous()?,
                );
            } else {
                out.insert(key, t);
            }
        }
        Ok(out)
    }

    /// Reads every tensor of an Ergo checkpoint's safetensors files.
    pub(crate) fn load_ergo_files(
        files: &[PathBuf],
        cfg: &ModelConfig,
        device: &Device,
    ) -> Result<Self> {
        let mut tensors = HashMap::new();
        for f in files {
            for (k, v) in candle_core::safetensors::load(f, device)? {
                tensors.insert(k, v.to_dtype(DType::F32)?);
            }
        }
        Self::load_ergo(tensors, cfg, device)
    }

    /// Builds an Ergo model from its checkpoint tensors, with the checks of
    /// SGLang's `ErgoForCausalLM.load_weights`: every name must be one the
    /// model has, expert stacks may come in `name[a:b]` slices that must
    /// not overlap and must cover every expert, and nothing may be missing.
    pub(crate) fn load_ergo(
        tensors: HashMap<String, Tensor>,
        cfg: &ModelConfig,
        device: &Device,
    ) -> Result<Self> {
        if let Some(q) = &cfg.quantization_config {
            let method = q
                .get("quant_method")
                .and_then(|m| m.as_str())
                .unwrap_or("unknown");
            return Err(msg(format!(
                "quantized Ergo checkpoints are not supported (quant_method {method:?}; mxfp8 and \
                 mxfp4 experts need SGLang's CUDA kernels)"
            )));
        }
        let shapes: HashMap<String, Vec<usize>> = ergo_shapes(cfg).into_iter().collect();
        let ne = cfg.num_experts.unwrap_or(0);
        let mut names: Vec<&String> = tensors.keys().collect();
        names.sort();
        let mut plain: HashMap<String, Tensor> = HashMap::new();
        let mut experts: HashMap<String, Vec<Option<Tensor>>> = HashMap::new();
        for ckpt in names {
            let w = &tensors[ckpt];
            let (base, first) = split_slice(ckpt);
            let name = if base.starts_with("output.") {
                base.to_string()
            } else {
                format!("model.{base}")
            };
            let Some(shape) = shapes.get(&name) else {
                return Err(msg(format!("Unexpected Ergo weight: {ckpt} (r=0)")));
            };
            if is_stack(&name) {
                let seen = experts
                    .entry(name.clone())
                    .or_insert_with(|| vec![None; ne]);
                let n = w.dims().first().copied().unwrap_or(0);
                if w.dims().len() != 3 || w.dims()[1..] != shape[1..] {
                    return Err(msg(format!(
                        "Ergo expert {name}: shape {:?} != [n, {}, {}]",
                        w.dims(),
                        shape[1],
                        shape[2]
                    )));
                }
                let (lo, hi) = (first.min(ne), (first + n).min(ne));
                let dup: Vec<usize> = (lo..hi).filter(|&e| seen[e].is_some()).take(8).collect();
                if !dup.is_empty() {
                    return Err(msg(format!("Duplicate Ergo experts {name}: {dup:?}")));
                }
                for (e, slot) in seen.iter_mut().enumerate().take(hi).skip(lo) {
                    // Stored with the input dimension first; a Linear
                    // wants `[out, in]`.
                    *slot = Some(w.get(e - first)?.t()?.contiguous()?);
                }
            } else {
                if w.dims() != shape.as_slice() {
                    return Err(msg(format!("Ergo {name}: {:?} != {:?}", w.dims(), shape)));
                }
                plain.insert(name, w.clone());
            }
        }
        let mut stacks: HashMap<String, Vec<Tensor>> = HashMap::new();
        for (name, slots) in experts {
            let have = slots.iter().filter(|s| s.is_some()).count();
            if have != ne {
                return Err(msg(format!("Ergo {name}: {have}/{ne} (ep=0)")));
            }
            stacks.insert(name, slots.into_iter().map(Option::unwrap).collect());
        }
        let missing: BTreeSet<&String> = shapes
            .keys()
            .filter(|n| !plain.contains_key(*n) && !stacks.contains_key(*n))
            .collect();
        if !missing.is_empty() {
            let first: Vec<String> = missing.into_iter().take(10).cloned().collect();
            return Err(msg(format!(
                "Missing Ergo weights (r=0): {}",
                py_list(&first)
            )));
        }
        let take = |n: String| plain[&n].clone();
        let (h, hd) = (cfg.hidden_size, cfg.head_dim());
        let (nh, nkv) = (cfg.num_attention_heads, cfg.num_kv_heads());
        let eps = cfg.rms_norm_eps as f32;
        let (di, gated) = dense_kind(cfg);
        let rms = |w: Tensor| Norm { w, bias: None };
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = |n: &str| format!("model.layers.{i}.{n}");
            let wqkv = take(p("attention.wqkv.weight"));
            let coef = |n: &str| -> Result<(Tensor, Tensor)> {
                let s = take(p(n)).to_vec1::<f32>()?;
                let (bc, rc) = residual_coefficients(&s);
                Ok((
                    Tensor::from_vec(bc, h, device)?,
                    Tensor::from_vec(rc, h, device)?,
                ))
            };
            let relu2 = |up: Tensor, down: Tensor| -> Result<Ffn> {
                Ok(Ffn {
                    gate: None,
                    up: lin(up)?,
                    down: lin(down)?,
                    clamp: None,
                    act: Some(Act::Relu2),
                })
            };
            let mlp = if cfg.is_moe_layer(i) {
                let f = |n: &str| p(&format!("feed_forward.{n}"));
                let ups = &stacks[&f("up_proj")];
                let downs = &stacks[&f("down_proj")];
                let norms = take(f("expert_output_norm.scale"));
                Mlp::Moe(Moe {
                    // `linear_bf16_fp32` over the bf16 `gate_kernel`.
                    router: lin(bf16_round(&take(f("gate_kernel")).t()?.contiguous()?)?)?,
                    experts: ups
                        .iter()
                        .zip(downs)
                        .map(|(u, d)| relu2(u.clone(), d.clone()))
                        .collect::<Result<_>>()?,
                    top_k: cfg.num_experts_per_tok.unwrap_or(8),
                    routing: Routing::Sigmoid {
                        bias: take(f("router_bias")).to_vec1::<f32>()?,
                        groups: (1, 1),
                        norm: true,
                    },
                    scale: cfg.moe_routed_scaling_factor.unwrap_or(1.0) as f32,
                    shared: Some((
                        relu2(
                            take(f("shared_up_proj")).t()?,
                            take(f("shared_down_proj")).t()?,
                        )?,
                        None,
                    )),
                    out_norms: Some(ExpertNorms {
                        experts: (0..ne).map(|e| norms.get(e)).collect::<Result<_>>()?,
                        shared: take(f("shared_expert_output_norm.scale")),
                        eps,
                    }),
                })
            } else if gated {
                // `up_gate` holds `[up; gate]`.
                let ug = take(p("feed_forward.up_gate.weight"));
                Mlp::Dense(Ffn {
                    gate: Some(rows_of(&ug, di, di)?),
                    up: rows_of(&ug, 0, di)?,
                    down: lin(take(p("feed_forward.down.weight")))?,
                    clamp: None,
                    act: Some(Act::Silu),
                })
            } else {
                Mlp::Dense(relu2(
                    take(p("feed_forward.up.weight")),
                    take(p("feed_forward.down.weight")),
                )?)
            };
            layers.push(Layer {
                qkv: Qkv::Mha {
                    q: rows_of(&wqkv, 0, nh * hd)?,
                    k: rows_of(&wqkv, nh * hd, nkv * hd)?,
                    v: rows_of(&wqkv, (nh + nkv) * hd, nkv * hd)?,
                },
                o: lin(take(p("attention.wo.weight")))?,
                q_norm: Some(QkW::Head(take(p("attention.q_norm.weight")))),
                k_norm: Some(QkW::Head(take(p("attention.k_norm.weight")))),
                mlp,
                input_norm: Some(rms(take(p("attention_norm.weight")))),
                attn_out_norm: Some(rms(take(p("post_attention_norm.weight")))),
                pre_mlp_norm: Some(rms(take(p("ffn_norm.weight")))),
                mlp_out_norm: Some(rms(take(p("post_ffn_norm.weight")))),
                parallel: false,
                window: cfg.layer_window(i),
                local_rope: false,
                sinks: None,
                rope: cfg.layer_rope(i),
                scale: Some(cfg.layer_attn_scale(i)),
                blend: Some([
                    coef("post_attention_residual.scale")?,
                    coef("post_ffn_residual.scale")?,
                ]),
            });
        }
        let (cos, sin) = rope_tables(cfg, cfg.rope_theta(), None, device)?;
        Ok(Llama {
            cfg: cfg.clone(),
            fused_attention: device.is_metal(),
            device: device.clone(),
            embed: Embedding::new(take("model.tok_embeddings.weight".into()), h),
            layers,
            norm: rms(take("model.norm.weight".into())),
            lm_head: Some(lin(take("output.weight".into()))?),
            score: None,
            cos,
            sin,
            local_rope: None,
            deterministic: false,
            adapters: Vec::new(),
            eagle_fc: None,
            eagle3: None,
            capture: Vec::new(),
            vision: None,
            mrope: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn residual_coefficients_keep_unit_norm() {
        let s = [-6.0, -1.0, 0.0, 0.99, 1.0, 3.0, 20.0, 60.0];
        let (bc, rc) = residual_coefficients(&s);
        for i in 0..s.len() {
            assert!(
                (bc[i] * bc[i] + rc[i] * rc[i] - 1.0).abs() < 1e-6,
                "{}",
                s[i]
            );
        }
        // The stable form keeps precision where 1 - sigmoid^2 cancels.
        assert!(rc[7] > 0.0 && (rc[7] - (2.0f64 * (-60.0f64).exp()).sqrt() as f32).abs() < 1e-18);
    }

    #[test]
    fn slice_names_parse_as_sglang_does() {
        assert_eq!(split_slice("a.up_proj[0:4]"), ("a.up_proj", 0));
        assert_eq!(split_slice("a.up_proj[12:16]"), ("a.up_proj", 12));
        assert_eq!(split_slice("a.up_proj"), ("a.up_proj", 0));
        assert_eq!(split_slice("a.up_proj[x:4]"), ("a.up_proj[x:4]", 0));
        assert_eq!(split_slice("a.up_proj[3:]"), ("a.up_proj[3:]", 0));
    }
}
