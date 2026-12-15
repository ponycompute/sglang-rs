use serde::Deserialize;

/// The parts of a Hugging Face `config.json` the Llama-family runner reads.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct ModelConfig {
    #[serde(default)]
    pub architectures: Vec<String>,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    #[serde(default)]
    pub head_dim: Option<usize>,
    #[serde(default = "default_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// Biases on q/k/v (Qwen2 has them without saying so in the config).
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub eos_token_id: Option<serde_json::Value>,

    /// `silu` (Llama, Qwen, Mistral) or `gelu_pytorch_tanh` (Gemma).
    #[serde(default, alias = "hidden_activation")]
    pub hidden_act: Option<String>,
    /// `rope_scaling` (`linear`, `dynamic` is not handled, `llama3`).
    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,
    /// Sliding-window attention width (Mistral, Gemma 2/3, Qwen2 with
    /// `use_sliding_window`).
    #[serde(default)]
    pub sliding_window: Option<usize>,
    #[serde(default)]
    pub use_sliding_window: Option<bool>,
    #[serde(default)]
    pub max_window_layers: Option<usize>,
    /// Per-layer `sliding_attention` / `full_attention` (Gemma 3, newer
    /// configs).
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    /// Gemma 3: every n-th layer is global, the others sliding.
    #[serde(default)]
    pub sliding_window_pattern: Option<usize>,
    /// Gemma 3: rotary base of the sliding layers.
    #[serde(default)]
    pub rope_local_base_freq: Option<f64>,
    /// Gemma 2/3: attention scale is `query_pre_attn_scalar^-0.5`.
    #[serde(default)]
    pub query_pre_attn_scalar: Option<f64>,
    #[serde(default)]
    pub attn_logit_softcapping: Option<f64>,
    #[serde(default)]
    pub final_logit_softcapping: Option<f64>,

    /// Mixture of experts: `num_local_experts` (Mixtral) or `num_experts`
    /// (Qwen MoE).
    #[serde(default, alias = "num_local_experts")]
    pub num_experts: Option<usize>,
    #[serde(default)]
    pub num_experts_per_tok: Option<usize>,
    #[serde(default)]
    pub moe_intermediate_size: Option<usize>,
    #[serde(default)]
    pub shared_expert_intermediate_size: Option<usize>,
    #[serde(default)]
    pub norm_topk_prob: Option<bool>,
    #[serde(default)]
    pub decoder_sparse_step: Option<usize>,
    #[serde(default)]
    pub mlp_only_layers: Option<Vec<usize>>,

    /// Sequence classification and reward models: the number of scores.
    #[serde(default)]
    pub num_labels: Option<usize>,
    /// Class names by index (Hugging Face writes the keys as strings).
    #[serde(default)]
    pub id2label: Option<std::collections::BTreeMap<String, String>>,
    /// `multi_label_classification` makes `/v1/classify` use sigmoid.
    #[serde(default)]
    pub problem_type: Option<String>,
}

/// What a model computes from its final hidden states.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Head {
    /// Next-token logits (`*ForCausalLM`).
    Lm,
    /// A bias-free linear score head on the last token
    /// (`*ForSequenceClassification`).
    Classify,
    /// Linear, ReLU, linear (with biases) on the last token
    /// (`Qwen2ForRewardModel`, `Qwen3ForRewardModel`).
    RewardMlp,
}

/// The causal-LM architecture a classification or reward architecture is
/// built on (`Qwen2ForRewardModel` is `Qwen2ForCausalLM` plus a head).
pub fn base_architecture(arch: &str) -> String {
    for suffix in [
        "ForSequenceClassification",
        "ForRewardModel",
        "ForCausalLMEagle",
    ] {
        if let Some(stem) = arch.strip_suffix(suffix) {
            return format!("{stem}ForCausalLM");
        }
    }
    arch.to_string()
}

impl Default for ModelConfig {
    fn default() -> Self {
        ModelConfig {
            architectures: vec!["LlamaForCausalLM".into()],
            vocab_size: 0,
            hidden_size: 0,
            intermediate_size: 0,
            num_hidden_layers: 0,
            num_attention_heads: 1,
            num_key_value_heads: None,
            head_dim: None,
            rms_norm_eps: default_eps(),
            rope_theta: default_theta(),
            max_position_embeddings: default_max_pos(),
            tie_word_embeddings: false,
            attention_bias: false,
            eos_token_id: None,
            hidden_act: None,
            rope_scaling: None,
            sliding_window: None,
            use_sliding_window: None,
            max_window_layers: None,
            layer_types: None,
            sliding_window_pattern: None,
            rope_local_base_freq: None,
            query_pre_attn_scalar: None,
            attn_logit_softcapping: None,
            final_logit_softcapping: None,
            num_experts: None,
            num_experts_per_tok: None,
            moe_intermediate_size: None,
            shared_expert_intermediate_size: None,
            norm_topk_prob: None,
            decoder_sparse_step: None,
            mlp_only_layers: None,
            num_labels: None,
            id2label: None,
            problem_type: None,
        }
    }
}

/// The decoder families [`crate::Llama`] runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    /// Llama, Mistral, Qwen2 (q/k/v bias).
    Llama,
    /// Qwen3: per-head RMSNorm on q and k.
    Qwen3,
    /// Gemma: scaled embeddings, `(1 + w)` norms, GeLU-tanh.
    Gemma,
    /// Gemma 2: Gemma plus sandwich norms, soft-capping, alternating
    /// sliding windows.
    Gemma2,
    /// Gemma 3 (text): Gemma 2 without soft-capping, with q/k norms and a
    /// local rotary base on sliding layers.
    Gemma3,
    /// Mixtral: top-k softmax routing over SwiGLU experts.
    Mixtral,
    /// Qwen2-MoE: routed experts plus a gated shared expert.
    Qwen2Moe,
    /// Qwen3-MoE: routed experts, q/k norms.
    Qwen3Moe,
    /// Phi-3: fused `qkv_proj` and `gate_up_proj`.
    Phi3,
}

fn default_eps() -> f64 {
    1e-6
}
fn default_theta() -> f64 {
    10000.0
}
fn default_max_pos() -> usize {
    4096
}

/// Architectures whose weights load into [`crate::Llama`].
pub const SUPPORTED_ARCHITECTURES: &[&str] = &[
    "LlamaForCausalLM",
    "MistralForCausalLM",
    "Qwen2ForCausalLM",
    "Qwen3ForCausalLM",
    "GemmaForCausalLM",
    "Gemma2ForCausalLM",
    "Gemma3ForCausalLM",
    "MixtralForCausalLM",
    "Qwen2MoeForCausalLM",
    "Qwen3MoeForCausalLM",
    "Phi3ForCausalLM",
];

impl ModelConfig {
    /// A 2-layer model for tests: 4 query heads, 2 KV heads (grouped-query
    /// attention), head size 16.
    pub fn tiny(vocab_size: usize) -> Self {
        ModelConfig {
            architectures: vec!["LlamaForCausalLM".into()],
            vocab_size,
            hidden_size: 64,
            intermediate_size: 128,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            head_dim: None,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            max_position_embeddings: 2048,
            tie_word_embeddings: false,
            attention_bias: false,
            eos_token_id: None,
            ..Default::default()
        }
    }

    /// The decoder family of the first supported architecture.
    pub fn family(&self) -> Family {
        for a in &self.architectures {
            let a = base_architecture(a);
            let f = match a.as_str() {
                "Qwen3ForCausalLM" => Family::Qwen3,
                "GemmaForCausalLM" => Family::Gemma,
                "Gemma2ForCausalLM" => Family::Gemma2,
                "Gemma3ForCausalLM" => Family::Gemma3,
                "MixtralForCausalLM" => Family::Mixtral,
                "Qwen2MoeForCausalLM" => Family::Qwen2Moe,
                "Qwen3MoeForCausalLM" => Family::Qwen3Moe,
                "Phi3ForCausalLM" => Family::Phi3,
                "LlamaForCausalLM" | "MistralForCausalLM" | "Qwen2ForCausalLM" => Family::Llama,
                _ => continue,
            };
            return f;
        }
        Family::Llama
    }

    /// Gemma-style `(1 + w)` RMSNorm, scaled embeddings and GeLU.
    pub fn is_gemma(&self) -> bool {
        matches!(
            self.family(),
            Family::Gemma | Family::Gemma2 | Family::Gemma3
        )
    }

    /// Per-head RMSNorm on q and k.
    pub fn qk_norm(&self) -> bool {
        matches!(
            self.family(),
            Family::Qwen3 | Family::Qwen3Moe | Family::Gemma3
        )
    }

    /// Gemma 2/3 norms around attention and the MLP.
    pub fn sandwich_norms(&self) -> bool {
        matches!(self.family(), Family::Gemma2 | Family::Gemma3)
    }

    /// GeLU (tanh approximation) instead of SiLU in the MLP.
    pub fn gelu(&self) -> bool {
        match self.hidden_act.as_deref() {
            Some(a) => a.starts_with("gelu"),
            None => self.is_gemma(),
        }
    }

    /// The sliding window of layer `i`, if it has one.
    pub fn layer_window(&self, i: usize) -> Option<usize> {
        let w = self.sliding_window?;
        if let Some(types) = &self.layer_types {
            return (types.get(i).map(String::as_str) == Some("sliding_attention")).then_some(w);
        }
        match self.family() {
            // Even layers slide.
            Family::Gemma2 => (i % 2 == 0).then_some(w),
            Family::Gemma3 => {
                let p = self.sliding_window_pattern.unwrap_or(6);
                ((i + 1) % p != 0).then_some(w)
            }
            Family::Qwen2Moe | Family::Llama | Family::Qwen3 | Family::Qwen3Moe
                if self.use_sliding_window.is_some() =>
            {
                // Qwen: off unless `use_sliding_window`, and then only from
                // `max_window_layers` on.
                (self.use_sliding_window == Some(true) && i >= self.max_window_layers.unwrap_or(0))
                    .then_some(w)
            }
            Family::Gemma => None,
            _ => Some(w),
        }
    }

    /// Whether layer `i` uses the local rotary base (Gemma 3 sliding layers).
    pub fn local_rope(&self, i: usize) -> bool {
        self.family() == Family::Gemma3 && self.layer_window(i).is_some()
    }

    /// Whether layer `i` is a mixture-of-experts layer.
    pub fn is_moe_layer(&self, i: usize) -> bool {
        if !self.num_experts.is_some_and(|n| n > 0) {
            return false;
        }
        match self.family() {
            Family::Mixtral => true,
            Family::Qwen2Moe | Family::Qwen3Moe => {
                !self
                    .mlp_only_layers
                    .as_ref()
                    .is_some_and(|l| l.contains(&i))
                    && (i + 1) % self.decoder_sparse_step.unwrap_or(1).max(1) == 0
            }
            _ => false,
        }
    }

    /// Attention score scale.
    pub fn attn_scale(&self) -> f64 {
        match self.query_pre_attn_scalar {
            Some(s) if self.sandwich_norms() => 1.0 / s.sqrt(),
            _ => 1.0 / (self.head_dim() as f64).sqrt(),
        }
    }

    pub fn num_kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn qkv_bias(&self) -> bool {
        self.attention_bias
            || self.architectures.iter().any(|a| {
                let a = base_architecture(a);
                a == "Qwen2ForCausalLM" || a == "Qwen2MoeForCausalLM"
            })
    }

    /// The head on top of the decoder, from the architecture name.
    pub fn head(&self) -> Head {
        for a in &self.architectures {
            if a.ends_with("ForSequenceClassification") {
                return Head::Classify;
            }
            if a == "Qwen2ForRewardModel" || a == "Qwen3ForRewardModel" {
                return Head::RewardMlp;
            }
        }
        Head::Lm
    }

    /// The number of scores a classification or reward head returns:
    /// `num_labels`, else the size of `id2label`, else Hugging Face's
    /// default (2 for classification, 1 for reward models).
    pub fn num_labels(&self) -> usize {
        self.num_labels
            .or_else(|| self.id2label.as_ref().map(|m| m.len()))
            .unwrap_or(match self.head() {
                Head::RewardMlp => 1,
                _ => 2,
            })
    }

    /// Class names by index: `id2label`, or `LABEL_i`.
    pub fn label_names(&self) -> Vec<String> {
        (0..self.num_labels())
            .map(|i| {
                self.id2label
                    .as_ref()
                    .and_then(|m| m.get(&i.to_string()).cloned())
                    .unwrap_or_else(|| format!("LABEL_{i}"))
            })
            .collect()
    }

    /// The architecture names `from_dir` accepts: the supported causal LMs
    /// and their sequence-classification and reward variants.
    pub fn is_supported(&self) -> bool {
        self.architectures.iter().any(|a| {
            let ok_head = !a.ends_with("ForRewardModel")
                || a == "Qwen2ForRewardModel"
                || a == "Qwen3ForRewardModel";
            // An EAGLE head loads only as a draft beside its target.
            ok_head
                && !a.ends_with("ForCausalLMEagle")
                && SUPPORTED_ARCHITECTURES.contains(&base_architecture(a).as_str())
        })
    }

    /// An EAGLE (1/2) draft head, such as `LlamaForCausalLMEagle`: one or
    /// more decoder layers over `fc(cat(embedding, target hidden))`.
    pub fn is_eagle(&self) -> bool {
        self.architectures.iter().any(|a| {
            a.ends_with("ForCausalLMEagle")
                && SUPPORTED_ARCHITECTURES.contains(&base_architecture(a).as_str())
        })
    }

    /// Floats per token per layer for K (and again for V).
    pub fn kv_width(&self) -> usize {
        self.num_kv_heads() * self.head_dim()
    }

    /// `eos_token_id` as a list (it may be a number or a list).
    pub fn eos_token_ids(&self) -> Vec<u32> {
        match &self.eos_token_id {
            Some(serde_json::Value::Number(n)) => {
                n.as_u64().map(|x| x as u32).into_iter().collect()
            }
            Some(serde_json::Value::Array(a)) => a
                .iter()
                .filter_map(|x| x.as_u64())
                .map(|x| x as u32)
                .collect(),
            _ => Vec::new(),
        }
    }
}
