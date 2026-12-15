//! LoRA adapters in PEFT's format (SGLang's `lora/lora.py`,
//! `lora_config.py`): `adapter_config.json` plus `adapter_model.safetensors`,
//! applied as `y += scaling * (x A^T) B^T` on the targeted projections of
//! the rows that asked for the adapter.

use std::collections::HashMap;
use std::path::Path;

use candle_core::{DType, Device, Result, Tensor};
use serde_json::Value;

use crate::config::{Family, ModelConfig};

/// A projection LoRA can target. Phi-3's fused `qkv_proj` and
/// `gate_up_proj` are split into these at load; Phi's `dense` is `O`, and
/// the plain MLPs' `fc1`/`c_fc` and `fc2`/`c_proj` are `Up` and `Down`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum LoraModule {
    Q,
    K,
    V,
    O,
    Gate,
    Up,
    Down,
}

impl LoraModule {
    /// The `--lora-target-modules` / PEFT `target_modules` name.
    pub fn name(self) -> &'static str {
        match self {
            LoraModule::Q => "q_proj",
            LoraModule::K => "k_proj",
            LoraModule::V => "v_proj",
            LoraModule::O => "o_proj",
            LoraModule::Gate => "gate_proj",
            LoraModule::Up => "up_proj",
            LoraModule::Down => "down_proj",
        }
    }

    fn is_mlp(self) -> bool {
        matches!(self, LoraModule::Gate | LoraModule::Up | LoraModule::Down)
    }
}

/// Target module names accepted by `--lora-target-modules` (plus `all`).
pub const LORA_TARGET_MODULES: [&str; 9] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "qkv_proj",
    "gate_up_proj",
];

/// `A^T` `[in, r]` and `B^T` `[r, out]`, ready for `x.matmul`.
#[derive(Debug, Clone)]
pub(crate) struct LoraPair {
    pub a_t: Tensor,
    pub b_t: Tensor,
}

/// One loaded adapter.
#[derive(Debug, Clone)]
pub struct LoraAdapter {
    rank: usize,
    scaling: f64,
    target_modules: Vec<String>,
    weights: HashMap<(usize, LoraModule), LoraPair>,
}

fn bad(msg: impl Into<String>) -> candle_core::Error {
    candle_core::Error::Msg(msg.into())
}

impl LoraAdapter {
    /// Loads a PEFT adapter directory for a model with config `cfg`.
    pub fn from_dir(dir: &Path, cfg: &ModelConfig, device: &Device) -> Result<Self> {
        let conf_path = dir.join("adapter_config.json");
        let conf: Value = serde_json::from_slice(
            &std::fs::read(&conf_path)
                .map_err(|e| bad(format!("cannot read {}: {e}", conf_path.display())))?,
        )
        .map_err(|e| bad(format!("{}: {e}", conf_path.display())))?;
        let st = dir.join("adapter_model.safetensors");
        if !st.exists() {
            return Err(bad(format!(
                "{} has no adapter_model.safetensors (PyTorch .bin adapters are not supported)",
                dir.display()
            )));
        }
        let tensors = candle_core::safetensors::load(&st, device)?;
        Self::from_tensors(&conf, tensors, cfg, device)
    }

    /// Builds an adapter from its `adapter_config.json` and PEFT tensor
    /// names (`base_model.model.model.layers.N.self_attn.q_proj.lora_A.weight`).
    pub fn from_tensors(
        conf: &Value,
        tensors: HashMap<String, Tensor>,
        cfg: &ModelConfig,
        device: &Device,
    ) -> Result<Self> {
        if cfg.is_ergo() {
            return Err(bad(
                "LoRA adapters on Ergo models (fused wqkv and up_gate projections) are not supported",
            ));
        }
        if cfg.is_mla() {
            return Err(bad(
                "LoRA adapters on DeepSeek models (multi-head latent attention) are not supported",
            ));
        }
        let rank = conf
            .get("r")
            .and_then(Value::as_u64)
            .ok_or_else(|| bad("adapter_config.json has no rank `r`"))? as usize;
        if rank == 0 {
            return Err(bad("LoRA rank must be positive"));
        }
        let alpha = conf
            .get("lora_alpha")
            .and_then(Value::as_f64)
            .unwrap_or(rank as f64);
        if conf.get("use_dora").and_then(Value::as_bool) == Some(true) {
            return Err(bad("DoRA adapters (use_dora) are not supported"));
        }
        if let Some(b) = conf.get("bias").and_then(Value::as_str) {
            if b != "none" {
                return Err(bad(format!("LoRA bias {b:?} is not supported")));
            }
        }
        if conf
            .get("modules_to_save")
            .is_some_and(|m| m.as_array().is_some_and(|a| !a.is_empty()))
        {
            return Err(bad(
                "adapters with modules_to_save (fully replaced modules) are not supported",
            ));
        }
        for k in ["rank_pattern", "alpha_pattern"] {
            if conf
                .get(k)
                .is_some_and(|m| m.as_object().is_some_and(|o| !o.is_empty()))
            {
                return Err(bad(format!("per-module ranks ({k}) are not supported")));
            }
        }
        let scaling = if conf.get("use_rslora").and_then(Value::as_bool) == Some(true) {
            alpha / (rank as f64).sqrt()
        } else {
            alpha / rank as f64
        };
        let target_modules = match conf.get("target_modules") {
            Some(Value::String(s)) => vec![s.clone()],
            Some(Value::Array(a)) => a
                .iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect(),
            _ => Vec::new(),
        };

        let (h, d) = (cfg.hidden_size, cfg.head_dim());
        let (nh, nkv) = (cfg.num_attention_heads, cfg.num_kv_heads());
        let dims = |m: LoraModule| -> (usize, usize) {
            let inter = cfg.intermediate_size;
            match m {
                LoraModule::Q => (h, nh * d),
                LoraModule::K | LoraModule::V => (h, nkv * d),
                LoraModule::O => (nh * d, h),
                LoraModule::Gate | LoraModule::Up => (h, inter),
                LoraModule::Down => (inter, h),
            }
        };

        // Group the A and B halves by (layer, projection name).
        let mut halves: HashMap<(usize, String), (Option<Tensor>, Option<Tensor>)> = HashMap::new();
        for (name, t) in tensors {
            let key = name
                .strip_prefix("base_model.model.")
                .unwrap_or(&name)
                .replace(".default.", ".");
            let rest = key
                .strip_prefix("model.layers.")
                .ok_or_else(|| bad(format!("unsupported LoRA weight {name}")))?;
            let (layer, rest) = rest
                .split_once('.')
                .ok_or_else(|| bad(format!("unsupported LoRA weight {name}")))?;
            let layer: usize = layer
                .parse()
                .map_err(|_| bad(format!("unsupported LoRA weight {name}")))?;
            if layer >= cfg.num_hidden_layers {
                return Err(bad(format!(
                    "{name}: the model has {} layers",
                    cfg.num_hidden_layers
                )));
            }
            let (proj, half) = if let Some(p) = rest.strip_suffix(".lora_A.weight") {
                (p, 0)
            } else if let Some(p) = rest.strip_suffix(".lora_B.weight") {
                (p, 1)
            } else {
                return Err(bad(format!("unsupported LoRA weight {name}")));
            };
            let e = halves.entry((layer, proj.to_string())).or_default();
            let t = t.to_dtype(DType::F32)?;
            if half == 0 {
                e.0 = Some(t);
            } else {
                e.1 = Some(t);
            }
        }

        let mut weights = HashMap::new();
        let mut add = |layer: usize, m: LoraModule, a: &Tensor, b: Tensor| -> Result<()> {
            let (inp, out) = dims(m);
            if a.dims() != [rank, inp] || b.dims() != [out, rank] {
                return Err(bad(format!(
                    "layer {layer} {}: LoRA shapes {:?} and {:?} do not match rank {rank} and the model ({out} x {inp})",
                    m.name(),
                    a.dims(),
                    b.dims()
                )));
            }
            if m.is_mlp() && cfg.is_moe_layer(layer) {
                return Err(bad(format!(
                    "layer {layer}: LoRA on mixture-of-experts layers is not supported"
                )));
            }
            weights.insert(
                (layer, m),
                LoraPair {
                    a_t: a.t()?.contiguous()?.to_device(device)?,
                    b_t: b.t()?.contiguous()?.to_device(device)?,
                },
            );
            Ok(())
        };
        let mut keys: Vec<_> = halves.into_iter().collect();
        keys.sort_by(|a, b| a.0.cmp(&b.0));
        for ((layer, proj), pair) in keys {
            let (Some(a), Some(b)) = pair else {
                return Err(bad(format!(
                    "layer {layer} {proj}: LoRA needs both lora_A and lora_B"
                )));
            };
            let gated = cfg.gated_mlp();
            let one = |p: &str| -> Option<LoraModule> {
                Some(match p {
                    "self_attn.q_proj" => LoraModule::Q,
                    "self_attn.k_proj" => LoraModule::K,
                    "self_attn.v_proj" => LoraModule::V,
                    // Phi names its output projection `dense`.
                    "self_attn.o_proj" | "self_attn.dense" => LoraModule::O,
                    "mlp.gate_proj" if gated => LoraModule::Gate,
                    "mlp.up_proj" if gated => LoraModule::Up,
                    "mlp.down_proj" if gated => LoraModule::Down,
                    // The plain MLPs' input and output projections.
                    "mlp.fc1" | "mlp.c_fc" if !gated => LoraModule::Up,
                    "mlp.fc2" | "mlp.c_proj" if !gated => LoraModule::Down,
                    _ => return None,
                })
            };
            match (proj.as_str(), cfg.family()) {
                ("self_attn.qkv_proj", Family::Phi3) => {
                    let (q, kv) = (nh * d, nkv * d);
                    add(layer, LoraModule::Q, &a, b.narrow(0, 0, q)?)?;
                    add(layer, LoraModule::K, &a, b.narrow(0, q, kv)?)?;
                    add(layer, LoraModule::V, &a, b.narrow(0, q + kv, kv)?)?;
                }
                ("mlp.gate_up_proj", Family::Phi3) => {
                    let inter = cfg.intermediate_size;
                    add(layer, LoraModule::Gate, &a, b.narrow(0, 0, inter)?)?;
                    add(layer, LoraModule::Up, &a, b.narrow(0, inter, inter)?)?;
                }
                (p, _) => match one(p) {
                    Some(m) => add(layer, m, &a, b)?,
                    None => {
                        return Err(bad(format!(
                            "layer {layer}: LoRA on {p} is not supported (attention and dense MLP projections are)"
                        )))
                    }
                },
            }
        }
        if weights.is_empty() {
            return Err(bad("the adapter has no LoRA weights"));
        }
        Ok(LoraAdapter {
            rank,
            scaling,
            target_modules,
            weights,
        })
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn scaling(&self) -> f64 {
        self.scaling
    }

    /// `target_modules` from the adapter config.
    pub fn target_modules(&self) -> &[String] {
        &self.target_modules
    }

    /// The projections that have weights, by their unfused names.
    pub fn modules(&self) -> Vec<LoraModule> {
        let mut m: Vec<LoraModule> = self.weights.keys().map(|(_, m)| *m).collect();
        m.sort();
        m.dedup();
        m
    }

    pub(crate) fn get(&self, layer: usize, m: LoraModule) -> Option<&LoraPair> {
        self.weights.get(&(layer, m))
    }
}

/// Writes a seeded random PEFT adapter for `cfg` to `dir`
/// (`adapter_config.json` and `adapter_model.safetensors`) on every
/// attention and dense MLP projection: for tests and `--load-format dummy`
/// setups, since adapters cannot be downloaded here.
pub fn write_random_adapter(
    dir: &Path,
    cfg: &ModelConfig,
    rank: usize,
    alpha: f64,
    seed: u64,
) -> Result<()> {
    let (h, d) = (cfg.hidden_size, cfg.head_dim());
    let (nh, nkv, inter) = (
        cfg.num_attention_heads,
        cfg.num_kv_heads(),
        cfg.intermediate_size,
    );
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut rand = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.4
            })
            .collect()
    };
    let mut projs: Vec<(String, usize, usize)> = Vec::new();
    for l in 0..cfg.num_hidden_layers {
        let p = |n: &str| format!("model.layers.{l}.{n}");
        projs.push((p("self_attn.q_proj"), nh * d, h));
        projs.push((p("self_attn.k_proj"), nkv * d, h));
        projs.push((p("self_attn.v_proj"), nkv * d, h));
        projs.push((p("self_attn.o_proj"), h, nh * d));
        if !cfg.is_moe_layer(l) {
            projs.push((p("mlp.gate_proj"), inter, h));
            projs.push((p("mlp.up_proj"), inter, h));
            projs.push((p("mlp.down_proj"), h, inter));
        }
    }
    let dev = Device::Cpu;
    let mut tensors = HashMap::new();
    for (name, out, inp) in projs {
        let pre = format!("base_model.model.{name}");
        tensors.insert(
            format!("{pre}.lora_A.weight"),
            Tensor::from_vec(rand(rank * inp), (rank, inp), &dev)?,
        );
        tensors.insert(
            format!("{pre}.lora_B.weight"),
            Tensor::from_vec(rand(out * rank), (out, rank), &dev)?,
        );
    }
    std::fs::create_dir_all(dir).map_err(|e| bad(e.to_string()))?;
    let conf = serde_json::json!({
        "peft_type": "LORA", "r": rank, "lora_alpha": alpha, "bias": "none",
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    });
    std::fs::write(dir.join("adapter_config.json"), conf.to_string())
        .map_err(|e| bad(e.to_string()))?;
    candle_core::safetensors::save(&tensors, dir.join("adapter_model.safetensors"))
}
