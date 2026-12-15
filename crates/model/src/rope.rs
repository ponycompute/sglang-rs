//! Rotary embedding tables: the cos/sin of every position for the inverse
//! frequencies `transformers` computes (`modeling_rope_utils.py`) for each
//! `rope_type`: `default`, `linear`, `llama3`, `yarn` (also as
//! `deepseek_yarn`), `dynamic` (NTK) and `longrope`.
//!
//! `dynamic` and `longrope` depend on the sequence length: `transformers`
//! picks the frequencies of a forward call from `max(position_ids) + 1`.
//! Here position `p` always uses the frequencies `transformers` would use
//! for a sequence that ends at `p` (length `p + 1`), so a token's rotation
//! does not depend on how its sequence was chunked or batched, and cached
//! keys stay valid. That is exactly `transformers` fed one token at a time
//! through its KV cache, and the same as a one-shot `transformers` forward
//! whenever the whole sequence stays within `max_position_embeddings`
//! (`dynamic`) or `original_max_position_embeddings` (`longrope`). A
//! one-shot `transformers` forward over a longer sequence instead applies
//! the rescaled (`dynamic`) or long (`longrope`) frequencies to every
//! position of that call, and Phi-3's `generate()` recomputes its cache
//! when it crosses the switch point.

use candle_core::{Device, Result, Tensor};
use serde_json::Value;

use crate::{Family, ModelConfig};

fn err(msg: impl Into<String>) -> candle_core::Error {
    candle_core::Error::Msg(msg.into())
}

/// The inverse frequencies of each position.
enum Freqs {
    /// The same for every position.
    Fixed(Vec<f64>),
    /// Dynamic NTK: positions past `max_pos` raise the base.
    Dynamic {
        theta: f64,
        factor: f64,
        max_pos: usize,
    },
    /// LongRoPE: `short` before `switch`, `long` from it on.
    Long {
        short: Vec<f64>,
        long: Vec<f64>,
        switch: usize,
    },
}

/// `transformers`' `yarn_get_mscale`.
fn yarn_mscale(scale: f64, mscale: f64) -> f64 {
    if scale <= 1.0 {
        1.0
    } else {
        0.1 * mscale * scale.ln() + 1.0
    }
}

/// The scaling kind `rope_scaling` names (`rope_type`, or the older
/// `type`), as `transformers` reads it.
pub(crate) fn rope_kind<'a>(cfg: &ModelConfig, sc: Option<&'a Value>) -> &'a str {
    let kind = sc
        .and_then(|sc| sc.get("rope_type").or_else(|| sc.get("type")))
        .and_then(Value::as_str)
        .unwrap_or("default");
    // Phi-3 configs from before LongRoPE had its name; SGLang and vLLM read
    // `deepseek_yarn` as YaRN; Qwen2-VL's `mrope` computes its frequencies
    // as `default` (`transformers` renames it so), as does an EAGLE3 head
    // with an `mrope_section` (SGLang's `LlamaForCausalLMEagle3` sets
    // `rope_type` to `default` for it).
    if cfg.family() == Family::Phi3 && matches!(kind, "su" | "yarn") {
        "longrope"
    } else if kind == "deepseek_yarn" {
        "yarn"
    } else if kind == "mrope" && (cfg.family() == Family::Qwen2Vl || cfg.mrope_section().is_some())
    {
        "default"
    } else {
        kind
    }
}

/// cos/sin tables `[positions, rotary_dim / 2]` for base `theta` and
/// `scaling` (a `rope_scaling` dictionary), each already multiplied by the
/// scaling's attention factor (YaRN, LongRoPE), as `transformers` does.
pub(crate) fn rope_tables(
    cfg: &ModelConfig,
    theta: f64,
    scaling: Option<&Value>,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let dim = cfg.rotary_dim();
    if dim == 0 || dim % 2 != 0 || dim > cfg.head_dim() {
        return Err(err(format!(
            "rotary dimension {dim} must be even and at most head_dim {}",
            cfg.head_dim()
        )));
    }
    let half = dim / 2;
    let inv_of = |base: f64| -> Vec<f64> {
        (0..half)
            .map(|i| 1.0 / base.powf((2 * i) as f64 / dim as f64))
            .collect()
    };
    let sc = scaling.filter(|v| v.is_object());
    let num = |k: &str| sc.and_then(|s| s.get(k)).and_then(Value::as_f64);
    let max_pos = cfg.max_position_embeddings;
    // As `ModelConfig::original_max_positions`, from this table's scaling.
    let orig_max = cfg
        .original_max_position_embeddings
        .or_else(|| {
            sc.and_then(|s| s.get("original_max_position_embeddings"))
                .and_then(Value::as_u64)
                .map(|v| v as usize)
        })
        .unwrap_or(max_pos);
    let mut positions = max_pos;
    let mut attn = 1.0;
    let mut inv = inv_of(theta);
    let freqs = match rope_kind(cfg, sc) {
        "default" => Freqs::Fixed(inv),
        "linear" => {
            let factor = num("factor").unwrap_or(1.0);
            inv.iter_mut().for_each(|x| *x /= factor);
            Freqs::Fixed(inv)
        }
        "llama3" => {
            let factor = num("factor").unwrap_or(1.0);
            let (lo, hi) = (
                num("low_freq_factor").unwrap_or(1.0),
                num("high_freq_factor").unwrap_or(4.0),
            );
            let old = orig_max as f64;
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
            Freqs::Fixed(inv)
        }
        "yarn" => {
            let orig = orig_max;
            let factor = num("factor").unwrap_or(max_pos as f64 / orig as f64);
            attn = match (num("attention_factor"), num("mscale"), num("mscale_all_dim")) {
                (Some(a), _, _) => a,
                (None, Some(m), Some(all)) if m != 0.0 && all != 0.0 => {
                    yarn_mscale(factor, m) / yarn_mscale(factor, all)
                }
                _ => yarn_mscale(factor, 1.0),
            };
            let beta_fast = num("beta_fast").filter(|&b| b != 0.0).unwrap_or(32.0);
            let beta_slow = num("beta_slow").filter(|&b| b != 0.0).unwrap_or(1.0);
            let truncate = sc
                .and_then(|s| s.get("truncate"))
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let corr = |rot: f64| {
                dim as f64 * (orig as f64 / (rot * 2.0 * std::f64::consts::PI)).ln()
                    / (2.0 * theta.ln())
            };
            let (mut low, mut high) = (corr(beta_fast), corr(beta_slow));
            if truncate {
                low = low.floor();
                high = high.ceil();
            }
            let low = low.max(0.0);
            let mut high = high.min(dim as f64 - 1.0);
            if low == high {
                high += 0.001;
            }
            for (i, x) in inv.iter_mut().enumerate() {
                // 1 keeps the original frequency, 0 interpolates it.
                let ramp = ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
                let extra = 1.0 - ramp;
                *x = *x / factor * (1.0 - extra) + *x * extra;
            }
            Freqs::Fixed(inv)
        }
        "dynamic" => {
            let factor = num("factor").unwrap_or(1.0);
            positions = ((max_pos as f64 * factor).ceil() as usize).max(max_pos);
            Freqs::Dynamic {
                theta,
                factor,
                max_pos,
            }
        }
        "longrope" => {
            let orig = orig_max;
            let factors = |k: &str| -> Result<Vec<f64>> {
                let v: Vec<f64> = sc
                    .and_then(|s| s.get(k))
                    .and_then(Value::as_array)
                    .ok_or_else(|| err(format!("longrope rope_scaling needs {k}")))?
                    .iter()
                    .map(|x| x.as_f64().ok_or_else(|| err(format!("{k}: not a number"))))
                    .collect::<Result<_>>()?;
                if v.len() != half {
                    return Err(err(format!(
                        "longrope {k} has {} entries, the rotary embedding {half}",
                        v.len()
                    )));
                }
                Ok(v)
            };
            let (short, long) = (factors("short_factor")?, factors("long_factor")?);
            let factor = num("factor").unwrap_or(max_pos as f64 / orig as f64);
            attn = match num("attention_factor") {
                Some(a) => a,
                None if factor <= 1.0 => 1.0,
                None => (1.0 + factor.ln() / (orig as f64).ln()).sqrt(),
            };
            let scaled = |f: &[f64]| inv.iter().zip(f).map(|(x, f)| x / f).collect();
            Freqs::Long {
                short: scaled(&short),
                long: scaled(&long),
                switch: orig,
            }
        }
        other => {
            return Err(err(format!(
                "rope_scaling type {other:?} is not supported (default, linear, llama3, yarn, dynamic and longrope are)"
            )))
        }
    };
    let to32 = |v: &[f64]| v.iter().map(|&x| x as f32).collect::<Vec<f32>>();
    let mut cos = Vec::with_capacity(positions * half);
    let mut sin = Vec::with_capacity(positions * half);
    let attn = attn as f32;
    let fixed = match &freqs {
        Freqs::Fixed(v) => to32(v),
        Freqs::Dynamic { theta, .. } => to32(&inv_of(*theta)),
        Freqs::Long { short, .. } => to32(short),
    };
    let long = match &freqs {
        Freqs::Long { long, .. } => to32(long),
        _ => Vec::new(),
    };
    for p in 0..positions {
        let scaled;
        let row: &[f32] = match &freqs {
            Freqs::Dynamic {
                theta,
                factor,
                max_pos,
            } if p + 1 > *max_pos => {
                // transformers' `_compute_dynamic_ntk_parameters` for a
                // sequence of length p + 1.
                let len = (p + 1) as f64;
                let base = theta
                    * ((factor * len / *max_pos as f64) - (factor - 1.0))
                        .powf(dim as f64 / (dim as f64 - 2.0));
                scaled = to32(&inv_of(base));
                &scaled
            }
            Freqs::Long { switch, .. } if p + 1 > *switch => &long,
            _ => &fixed,
        };
        for &f in row {
            let a = p as f32 * f;
            cos.push(a.cos() * attn);
            sin.push(a.sin() * attn);
        }
    }
    Ok((
        Tensor::from_vec(cos, (positions, half), device)?,
        Tensor::from_vec(sin, (positions, half), device)?,
    ))
}
