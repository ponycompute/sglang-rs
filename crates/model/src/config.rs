use serde::Deserialize;

/// The `config.json` keys of an EAGLE3 head that SGLang's
/// `llama_eagle3.py` reads.
#[derive(Debug, Clone, PartialEq, Default, Deserialize)]
pub struct Eagle3Config {
    /// The head's own (smaller) vocabulary; `d2t` maps it to the target's.
    #[serde(default)]
    pub draft_vocab_size: Option<usize>,
    /// The target's hidden size, when it differs from the head's.
    #[serde(default)]
    pub target_hidden_size: Option<usize>,
    /// How many target layers feed the head (3 by default).
    #[serde(default)]
    pub num_aux_hidden_states: Option<usize>,
    /// `eagle_aux_hidden_state_layer_ids` and `norm_before_fc`.
    #[serde(default)]
    pub eagle_config: Option<serde_json::Value>,
    /// An RMSNorm over the concatenated target states before `fc`.
    #[serde(default)]
    pub norm_before_fc: Option<bool>,
    /// An RMSNorm per target state before `fc` (`use_aux_norm` too).
    #[serde(default)]
    pub fc_norm: Option<bool>,
    #[serde(default)]
    pub use_aux_norm: Option<bool>,
    /// The next step reads the normed output instead of the residual.
    #[serde(default)]
    pub norm_output: Option<bool>,
}

/// The parts of a Hugging Face `config.json` the decoder runner reads.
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
    /// `rope_scaling`: `default`, `linear`, `llama3`, `yarn`, `dynamic`
    /// (NTK) or `longrope`.
    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,
    /// The same dictionary under the name `transformers` 5 writes; it may
    /// also hold `rope_theta` and `partial_rotary_factor`.
    #[serde(default)]
    pub rope_parameters: Option<serde_json::Value>,
    /// The pretraining context of a scaled rotary embedding. `transformers`
    /// prefers this top-level value (Phi-3 writes it) to the one inside
    /// `rope_scaling`.
    #[serde(default)]
    pub original_max_position_embeddings: Option<usize>,
    /// The fraction of each head the rotary embedding turns (Phi: 0.5).
    #[serde(default)]
    pub partial_rotary_factor: Option<f64>,
    /// LayerNorm epsilon (Cohere, Phi; `norm_epsilon` in StarCoder2).
    #[serde(default, alias = "norm_epsilon")]
    pub layer_norm_eps: Option<f64>,
    /// StarCoder2: biases on every projection (default true).
    #[serde(default)]
    pub use_bias: Option<bool>,
    /// Biases on the MLP projections (Llama, Granite).
    #[serde(default)]
    pub mlp_bias: bool,
    /// Granite: the embeddings are multiplied by this.
    #[serde(default)]
    pub embedding_multiplier: Option<f64>,
    /// Granite: each block's attention and MLP output are multiplied by
    /// this before the residual add.
    #[serde(default)]
    pub residual_multiplier: Option<f64>,
    /// Granite: the attention score scale (instead of `head_dim^-0.5`).
    #[serde(default)]
    pub attention_multiplier: Option<f64>,
    /// Granite: the logits are divided by this.
    #[serde(default)]
    pub logits_scaling: Option<f64>,
    /// Cohere: the logits are multiplied by this (default 0.0625).
    #[serde(default)]
    pub logit_scale: Option<f64>,
    /// Cohere: per-head LayerNorm on q and k (Command R+).
    #[serde(default)]
    pub use_qk_norm: Option<bool>,
    /// Phi: LayerNorm on q and k (not ported).
    #[serde(default)]
    pub qk_layernorm: Option<bool>,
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

    /// An EAGLE3 head's settings (`LlamaForCausalLMEagle3`).
    #[serde(flatten)]
    pub eagle3: Eagle3Config,

    /// Mixture of experts: `num_local_experts` (Mixtral, gpt-oss),
    /// `num_experts` (Qwen MoE) or `n_routed_experts` (DeepSeek).
    #[serde(default, alias = "num_local_experts", alias = "n_routed_experts")]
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

    /// DeepSeek multi-head latent attention: the rank of the compressed
    /// query (`None`: a plain `q_proj`, as DeepSeek-V2-Lite).
    #[serde(default)]
    pub q_lora_rank: Option<usize>,
    /// DeepSeek MLA: the rank of the compressed K/V latent.
    #[serde(default)]
    pub kv_lora_rank: Option<usize>,
    /// DeepSeek MLA: the per-head query/key dims without and with the
    /// rotary embedding, and the per-head value dim.
    #[serde(default)]
    pub qk_nope_head_dim: Option<usize>,
    #[serde(default)]
    pub qk_rope_head_dim: Option<usize>,
    #[serde(default)]
    pub v_head_dim: Option<usize>,
    /// DeepSeek-V3: the rotary pairs are adjacent (default true); false
    /// rotates the two halves.
    #[serde(default)]
    pub rope_interleave: Option<bool>,
    /// DeepSeek: layers before this one have a dense MLP, the rest are MoE.
    #[serde(default)]
    pub first_k_dense_replace: Option<usize>,
    /// DeepSeek: shared experts (one MLP of `n * moe_intermediate_size`).
    #[serde(default)]
    pub n_shared_experts: Option<usize>,
    /// DeepSeek: the routed experts' weights are multiplied by this.
    #[serde(default)]
    pub routed_scaling_factor: Option<f64>,
    /// DeepSeek-V2: `greedy` or `group_limited_greedy`.
    #[serde(default)]
    pub topk_method: Option<String>,
    /// DeepSeek: expert groups, and how many of them a token may use.
    #[serde(default)]
    pub n_group: Option<usize>,
    #[serde(default)]
    pub topk_group: Option<usize>,
    /// gpt-oss: the clamped SwiGLU's sigmoid gain (default 1.702) and
    /// clamp (default 7.0).
    #[serde(default)]
    pub swiglu_alpha: Option<f64>,
    #[serde(default)]
    pub swiglu_limit: Option<f64>,
    /// A quantized checkpoint's `quantization_config` (refused at load:
    /// the weights would be read without their scales).
    #[serde(default)]
    pub quantization_config: Option<serde_json::Value>,

    /// `model_type` (Ergo configs may name no architecture).
    #[serde(default)]
    pub model_type: Option<String>,
    /// Ergo: every n-th layer is global (full attention, no rotary
    /// embedding), the others local (default 4).
    #[serde(default)]
    pub global_attention_every_n_layers: Option<usize>,
    /// Ergo: the local layers' sliding window, current token included
    /// (default 512).
    #[serde(default)]
    pub local_attention_window: Option<usize>,
    /// Ergo: the global layers' extra attention-score factor.
    #[serde(default)]
    pub global_attention_scale: Option<f64>,
    /// Ergo MoE: layers before this one are dense (default 1).
    #[serde(default)]
    pub num_dense_blocks: Option<usize>,
    /// Ergo MoE: the width of the dense layers' non-gated ReLU² MLP.
    #[serde(default)]
    pub first_dense_intermediate_size: Option<usize>,
    /// Ergo MoE: the shared expert's width.
    #[serde(default)]
    pub shared_intermediate_size: Option<usize>,
    /// Ergo MoE: the routed experts' weights are multiplied by this.
    #[serde(default)]
    pub moe_routed_scaling_factor: Option<f64>,

    /// Sequence classification and reward models: the number of scores.
    #[serde(default)]
    pub num_labels: Option<usize>,
    /// Class names by index (Hugging Face writes the keys as strings).
    #[serde(default)]
    pub id2label: Option<std::collections::BTreeMap<String, String>>,
    /// `multi_label_classification` makes `/v1/classify` use sigmoid.
    #[serde(default)]
    pub problem_type: Option<String>,

    /// Vision-language models (Qwen2-VL, Qwen2.5-VL): the vision tower.
    #[serde(default)]
    pub vision_config: Option<VisionConfig>,
    /// The token an image's placeholder is made of (`<|image_pad|>`).
    #[serde(default)]
    pub image_token_id: Option<u32>,
    #[serde(default)]
    pub video_token_id: Option<u32>,
    /// The token before each image (`<|vision_start|>`), which M-RoPE's
    /// position scan looks for.
    #[serde(default)]
    pub vision_start_token_id: Option<u32>,
    #[serde(default)]
    pub vision_end_token_id: Option<u32>,
}

/// A vision tower's `vision_config` (Qwen2-VL's
/// `Qwen2VLVisionConfig`, Qwen2.5-VL's `Qwen2_5_VLVisionConfig`). The two
/// name their widths differently: Qwen2-VL's tower is `embed_dim` wide and
/// projects to `hidden_size`; Qwen2.5-VL's is `hidden_size` wide and
/// projects to `out_hidden_size`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct VisionConfig {
    #[serde(default = "default_depth")]
    pub depth: usize,
    #[serde(default)]
    pub embed_dim: Option<usize>,
    #[serde(default)]
    pub hidden_size: Option<usize>,
    #[serde(default)]
    pub out_hidden_size: Option<usize>,
    /// Qwen2-VL: the MLP is `embed_dim * mlp_ratio` wide (default 4).
    #[serde(default)]
    pub mlp_ratio: Option<f64>,
    /// Qwen2.5-VL: the MLP's width.
    #[serde(default)]
    pub intermediate_size: Option<usize>,
    #[serde(default = "default_vision_heads")]
    pub num_heads: usize,
    #[serde(default = "default_in_channels", alias = "in_chans")]
    pub in_channels: usize,
    #[serde(default = "default_patch_size", alias = "spatial_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_merge")]
    pub spatial_merge_size: usize,
    #[serde(default = "default_merge")]
    pub temporal_patch_size: usize,
    /// `quick_gelu` (Qwen2-VL) or `silu` (Qwen2.5-VL).
    #[serde(default)]
    pub hidden_act: Option<String>,
    /// Qwen2.5-VL: windowed attention over `window_size` pixels, except in
    /// the `fullatt_block_indexes` blocks.
    #[serde(default)]
    pub window_size: Option<usize>,
    #[serde(default)]
    pub fullatt_block_indexes: Option<Vec<usize>>,
    #[serde(default)]
    pub tokens_per_second: Option<f64>,
}

fn default_depth() -> usize {
    32
}
fn default_vision_heads() -> usize {
    16
}
fn default_in_channels() -> usize {
    3
}
fn default_patch_size() -> usize {
    14
}
fn default_merge() -> usize {
    2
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
        "ForCausalLMEagle3",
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
            rope_parameters: None,
            original_max_position_embeddings: None,
            partial_rotary_factor: None,
            layer_norm_eps: None,
            use_bias: None,
            mlp_bias: false,
            embedding_multiplier: None,
            residual_multiplier: None,
            attention_multiplier: None,
            logits_scaling: None,
            logit_scale: None,
            use_qk_norm: None,
            qk_layernorm: None,
            sliding_window: None,
            use_sliding_window: None,
            max_window_layers: None,
            layer_types: None,
            sliding_window_pattern: None,
            rope_local_base_freq: None,
            query_pre_attn_scalar: None,
            attn_logit_softcapping: None,
            final_logit_softcapping: None,
            eagle3: Eagle3Config::default(),
            num_experts: None,
            num_experts_per_tok: None,
            moe_intermediate_size: None,
            shared_expert_intermediate_size: None,
            norm_topk_prob: None,
            decoder_sparse_step: None,
            mlp_only_layers: None,
            q_lora_rank: None,
            kv_lora_rank: None,
            qk_nope_head_dim: None,
            qk_rope_head_dim: None,
            v_head_dim: None,
            rope_interleave: None,
            first_k_dense_replace: None,
            n_shared_experts: None,
            routed_scaling_factor: None,
            topk_method: None,
            n_group: None,
            topk_group: None,
            swiglu_alpha: None,
            swiglu_limit: None,
            quantization_config: None,
            model_type: None,
            global_attention_every_n_layers: None,
            local_attention_window: None,
            global_attention_scale: None,
            num_dense_blocks: None,
            first_dense_intermediate_size: None,
            shared_intermediate_size: None,
            moe_routed_scaling_factor: None,
            num_labels: None,
            id2label: None,
            problem_type: None,
            vision_config: None,
            image_token_id: None,
            video_token_id: None,
            vision_start_token_id: None,
            vision_end_token_id: None,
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
    /// OLMo 2: no input norms; RMSNorm on the attention and MLP outputs,
    /// and on q and k over their full width.
    Olmo2,
    /// Granite: Llama with embedding, residual, attention and logit
    /// multipliers.
    Granite,
    /// Cohere Command-R: bias-free LayerNorm, attention and MLP in
    /// parallel from one norm, interleaved rotary, `logit_scale`.
    Cohere,
    /// StarCoder2: LayerNorm with bias, a GeLU MLP (`c_fc`, `c_proj`) and
    /// biases on every projection.
    Starcoder2,
    /// Phi (phi-1/1.5/2): LayerNorm, attention and MLP in parallel, partial
    /// rotary, `dense` and `fc1`/`fc2` with biases, a biased LM head.
    Phi,
    /// DeepSeek-V2: multi-head latent attention, dense then MoE layers with
    /// shared experts, softmax routing (`greedy` / `group_limited_greedy`).
    DeepseekV2,
    /// DeepSeek-V3: DeepSeek-V2 with sigmoid routing, a score correction
    /// bias and group top-k.
    DeepseekV3,
    /// gpt-oss: attention sinks, alternating sliding layers, MoE with a
    /// biased router and clamped SwiGLU experts with biases.
    GptOss,
    /// Qwen2-VL and Qwen2.5-VL: the Qwen2 decoder with M-RoPE under a
    /// vision tower.
    Qwen2Vl,
    /// Ergo (SGLang's `models/ergo.py`): sandwich norms whose residual adds
    /// are per-channel sigmoid blends, fused `wqkv` with per-head q/k
    /// norms, local (sliding, interleaved rotary) and global (no rotary)
    /// layers, and MoE layers with sigmoid routing, ReLU² experts and an
    /// RMSNorm on every expert's output.
    Ergo,
}

/// How each layer arranges its norms around attention and the MLP.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Block {
    /// `h += attn(norm(h)); h += mlp(norm(h))`.
    PreNorm,
    /// Gemma 2/3: pre-norms plus norms on the attention and MLP outputs.
    Sandwich,
    /// OLMo 2: norms on the attention and MLP outputs only.
    PostNorm,
    /// Cohere, Phi: `x = norm(h); h += attn(x) + mlp(x)`.
    Parallel,
}

/// The normalization layers a family uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormKind {
    /// RMSNorm (Gemma's `(1 + w)` is folded into the weight at load).
    Rms,
    /// LayerNorm (mean-subtracted), with or without a bias.
    Layer { bias: bool },
}

/// Normalization of q and k before the rotary embedding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QkNorm {
    None,
    /// RMSNorm over each head, one `[head_dim]` weight (Qwen3, Gemma 3).
    RmsPerHead,
    /// RMSNorm over all heads together, `[heads * head_dim]` (OLMo 2).
    RmsFull,
    /// Bias-free LayerNorm over each head, a `[heads, head_dim]` weight
    /// (Cohere `use_qk_norm`).
    LayerPerHead,
}

/// The MLP activation (Hugging Face `ACT2FN` names).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Act {
    Silu,
    /// `gelu_pytorch_tanh`, `gelu_new`, `gelu_fast`.
    GeluTanh,
    /// `gelu`: the exact (erf) GeLU.
    GeluErf,
    /// `relu2`: `relu(x)^2` (Ergo's non-gated MLPs and experts).
    Relu2,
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
    "Olmo2ForCausalLM",
    "GraniteForCausalLM",
    "CohereForCausalLM",
    "Starcoder2ForCausalLM",
    "PhiForCausalLM",
    "DeepseekV2ForCausalLM",
    "DeepseekV3ForCausalLM",
    "GptOssForCausalLM",
    "Qwen2VLForConditionalGeneration",
    "Qwen2_5_VLForConditionalGeneration",
    "ErgoForCausalLM",
];

/// The family of a causal-LM architecture name.
fn family_of(arch: &str) -> Option<Family> {
    Some(match arch {
        "LlamaForCausalLM" | "MistralForCausalLM" | "Qwen2ForCausalLM" => Family::Llama,
        "Qwen3ForCausalLM" => Family::Qwen3,
        "GemmaForCausalLM" => Family::Gemma,
        "Gemma2ForCausalLM" => Family::Gemma2,
        "Gemma3ForCausalLM" => Family::Gemma3,
        "MixtralForCausalLM" => Family::Mixtral,
        "Qwen2MoeForCausalLM" => Family::Qwen2Moe,
        "Qwen3MoeForCausalLM" => Family::Qwen3Moe,
        "Phi3ForCausalLM" => Family::Phi3,
        "Olmo2ForCausalLM" => Family::Olmo2,
        "GraniteForCausalLM" => Family::Granite,
        "CohereForCausalLM" => Family::Cohere,
        "Starcoder2ForCausalLM" => Family::Starcoder2,
        "PhiForCausalLM" => Family::Phi,
        "DeepseekV2ForCausalLM" => Family::DeepseekV2,
        "DeepseekV3ForCausalLM" => Family::DeepseekV3,
        "GptOssForCausalLM" => Family::GptOss,
        "Qwen2VLForConditionalGeneration" | "Qwen2_5_VLForConditionalGeneration" => Family::Qwen2Vl,
        "ErgoForCausalLM" => Family::Ergo,
        _ => return None,
    })
}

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

    /// The decoder family of the first supported architecture (classifier,
    /// reward and EAGLE names count as their causal LM). A config that
    /// names no architecture is Llama; one that names only unknown
    /// architectures is an error naming them.
    pub fn try_family(&self) -> Result<Family, String> {
        if self.architectures.is_empty() {
            if self.model_type.as_deref() == Some("ergo") {
                return Ok(Family::Ergo);
            }
            return Ok(Family::Llama);
        }
        self.architectures
            .iter()
            .find_map(|a| family_of(&base_architecture(a)))
            .ok_or_else(|| {
                format!(
                    "unsupported architecture {} (supported: {})",
                    self.architectures.join(", "),
                    SUPPORTED_ARCHITECTURES.join(", ")
                )
            })
    }

    /// [`ModelConfig::try_family`] for a config that loaded (an unknown
    /// architecture never gets this far: [`crate::Llama::load`] refuses
    /// it).
    pub fn family(&self) -> Family {
        self.try_family().unwrap_or(Family::Llama)
    }

    /// Gemma-style `(1 + w)` RMSNorm, scaled embeddings and GeLU.
    pub fn is_gemma(&self) -> bool {
        matches!(
            self.family(),
            Family::Gemma | Family::Gemma2 | Family::Gemma3
        )
    }

    /// How q and k are normalized before the rotary embedding.
    pub fn qk_norm(&self) -> QkNorm {
        match self.family() {
            Family::Qwen3 | Family::Qwen3Moe | Family::Gemma3 | Family::Ergo => QkNorm::RmsPerHead,
            Family::Olmo2 => QkNorm::RmsFull,
            Family::Cohere if self.use_qk_norm == Some(true) => QkNorm::LayerPerHead,
            _ => QkNorm::None,
        }
    }

    /// Gemma 2/3 norms around attention and the MLP.
    pub fn sandwich_norms(&self) -> bool {
        matches!(self.family(), Family::Gemma2 | Family::Gemma3)
    }

    /// The arrangement of norms, attention and MLP in a layer.
    pub fn block(&self) -> Block {
        match self.family() {
            Family::Gemma2 | Family::Gemma3 | Family::Ergo => Block::Sandwich,
            Family::Olmo2 => Block::PostNorm,
            Family::Cohere | Family::Phi => Block::Parallel,
            _ => Block::PreNorm,
        }
    }

    /// RMSNorm or LayerNorm.
    pub fn norm_kind(&self) -> NormKind {
        match self.family() {
            Family::Cohere => NormKind::Layer { bias: false },
            Family::Starcoder2 | Family::Phi => NormKind::Layer { bias: true },
            _ => NormKind::Rms,
        }
    }

    /// The epsilon of the family's norms.
    pub fn norm_eps(&self) -> f64 {
        match self.norm_kind() {
            NormKind::Rms => self.rms_norm_eps,
            NormKind::Layer { .. } => self.layer_norm_eps.unwrap_or(1e-5),
        }
    }

    /// The MLP activation. Gemma always runs the tanh GeLU.
    pub fn act(&self) -> Act {
        match self.hidden_act.as_deref() {
            Some("gelu") if !self.is_gemma() => Act::GeluErf,
            Some(a) if a.starts_with("gelu") => Act::GeluTanh,
            Some(_) => Act::Silu,
            None if self.is_gemma() => Act::GeluTanh,
            None => match self.family() {
                Family::Starcoder2 | Family::Phi => Act::GeluTanh,
                _ => Act::Silu,
            },
        }
    }

    /// GeLU (either form) instead of SiLU in the MLP.
    pub fn gelu(&self) -> bool {
        self.act() != Act::Silu
    }

    /// A gated (`act(gate) * up`) MLP; otherwise `act(fc1)` then `fc2`.
    pub fn gated_mlp(&self) -> bool {
        !matches!(self.family(), Family::Starcoder2 | Family::Phi)
    }

    /// Checkpoint names of the MLP's projections: `[gate, up, down]` for a
    /// gated MLP, `[_, in, out]` otherwise.
    pub fn mlp_names(&self) -> [&'static str; 3] {
        match self.family() {
            Family::Phi => ["", "fc1", "fc2"],
            Family::Starcoder2 => ["", "c_fc", "c_proj"],
            _ => ["gate_proj", "up_proj", "down_proj"],
        }
    }

    /// The attention output projection's name.
    pub fn o_name(&self) -> &'static str {
        if self.family() == Family::Phi {
            "dense"
        } else {
            "o_proj"
        }
    }

    /// The final norm's name under `model.`.
    pub fn final_norm_name(&self) -> &'static str {
        if self.family() == Family::Phi {
            "final_layernorm"
        } else {
            "norm"
        }
    }

    /// Biases on the attention output projection.
    pub fn o_bias(&self) -> bool {
        match self.family() {
            Family::Starcoder2 => self.use_bias.unwrap_or(true),
            Family::Phi | Family::GptOss => true,
            Family::Mixtral | Family::Phi3 | Family::Qwen2Moe => false,
            _ => self.attention_bias && !self.is_arch("Qwen2ForCausalLM"),
        }
    }

    /// Biases on the MLP projections.
    pub fn mlp_bias(&self) -> bool {
        match self.family() {
            Family::Starcoder2 => self.use_bias.unwrap_or(true),
            Family::Phi => true,
            Family::Llama | Family::Granite | Family::DeepseekV2 => self.mlp_bias,
            _ => false,
        }
    }

    /// A bias on the LM head (Phi).
    pub fn lm_head_bias(&self) -> bool {
        self.family() == Family::Phi
    }

    /// Families whose checkpoints may leave out `lm_head.weight` and use the
    /// embedding instead, whatever `tie_word_embeddings` says
    /// (`transformers` defaults it to true for them).
    pub fn ties_by_default(&self) -> bool {
        self.is_gemma() || matches!(self.family(), Family::Cohere | Family::Starcoder2)
    }

    /// The `rope_scaling` dictionary (or `transformers` 5's
    /// `rope_parameters`), if any.
    pub fn rope_params(&self) -> Option<&serde_json::Value> {
        self.rope_scaling
            .as_ref()
            .or(self.rope_parameters.as_ref())
            .filter(|v| v.is_object())
    }

    /// The rotary base: `rope_theta`, unless `rope_parameters` holds one.
    pub fn rope_theta(&self) -> f64 {
        self.rope_params()
            .and_then(|p| p.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .unwrap_or(self.rope_theta)
    }

    /// The number of dimensions of each head the rotary embedding turns
    /// (`head_dim * partial_rotary_factor`, as `transformers` rounds it).
    pub fn rotary_dim(&self) -> usize {
        if self.is_mla() {
            return self.qk_rope_head_dim.unwrap_or(64);
        }
        let f = self
            .partial_rotary_factor
            .or_else(|| {
                self.rope_params()
                    .and_then(|p| p.get("partial_rotary_factor"))
                    .and_then(|v| v.as_f64())
            })
            .unwrap_or(if self.family() == Family::Phi {
                0.5
            } else {
                1.0
            });
        (self.head_dim() as f64 * f) as usize
    }

    /// Cohere rotates adjacent pairs `(x[2i], x[2i+1])` instead of the two
    /// halves of the head.
    pub fn rope_interleaved(&self) -> bool {
        match self.family() {
            // Ergo's `get_rope(..., is_neox_style=False)`.
            Family::Cohere | Family::DeepseekV2 | Family::Ergo => true,
            Family::DeepseekV3 => self.rope_interleave != Some(false),
            _ => false,
        }
    }

    /// The pretraining context of a scaled rotary embedding, as
    /// `transformers` standardizes it: the top-level value, else the one in
    /// `rope_scaling`, else `max_position_embeddings`.
    pub fn original_max_positions(&self) -> usize {
        self.original_max_position_embeddings
            .or_else(|| {
                self.rope_params()
                    .and_then(|p| p.get("original_max_position_embeddings"))
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize)
            })
            .unwrap_or(self.max_position_embeddings)
    }

    /// The factor the embeddings are multiplied by (Gemma: `sqrt(hidden)`,
    /// Granite: `embedding_multiplier`).
    pub fn embed_scale(&self) -> Option<f64> {
        if self.is_gemma() {
            Some((self.hidden_size as f64).sqrt())
        } else if self.family() == Family::Granite {
            self.embedding_multiplier
        } else {
            None
        }
    }

    /// Granite's `residual_multiplier`.
    pub fn residual_scale(&self) -> Option<f64> {
        (self.family() == Family::Granite)
            .then_some(self.residual_multiplier)
            .flatten()
    }

    /// The factor the logits are multiplied by (Granite:
    /// `1 / logits_scaling`, Cohere: `logit_scale`).
    pub fn logits_scale(&self) -> Option<f64> {
        match self.family() {
            Family::Granite => self.logits_scaling.map(|s| 1.0 / s),
            Family::Cohere => Some(self.logit_scale.unwrap_or(0.0625)),
            _ => None,
        }
    }

    fn is_arch(&self, name: &str) -> bool {
        self.architectures
            .iter()
            .any(|a| base_architecture(a) == name)
    }

    /// The sliding window of layer `i`, if it has one.
    pub fn layer_window(&self, i: usize) -> Option<usize> {
        if self.family() == Family::Ergo {
            // SGLang's `sliding_window_size` is `local_attention_window - 1`
            // keys before the current one.
            return (!self.ergo_global_layer(i))
                .then(|| self.local_attention_window.unwrap_or(512));
        }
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
            // Qwen2-VL's text config drops the window unless
            // `use_sliding_window`.
            Family::Qwen2Vl => (self.use_sliding_window == Some(true)
                && i >= self.max_window_layers.unwrap_or(0))
            .then_some(w),
            // gpt-oss without `layer_types`: even layers slide.
            Family::GptOss => (i % 2 == 0).then_some(w),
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
            Family::DeepseekV2 | Family::DeepseekV3 => i >= self.first_k_dense_replace.unwrap_or(0),
            Family::GptOss => true,
            Family::Ergo => i >= self.num_dense_blocks.unwrap_or(1),
            _ => false,
        }
    }

    /// Ergo: whether layer `i` is a global layer (full attention, no
    /// rotary embedding).
    pub fn ergo_global_layer(&self, i: usize) -> bool {
        (i + 1) % self.global_attention_every_n_layers.unwrap_or(4).max(1) == 0
    }

    /// The attention score scale of layer `i` ([`attn_scale`](Self::attn_scale)
    /// times Ergo's `global_attention_scale` on its global layers).
    pub fn layer_attn_scale(&self, i: usize) -> f64 {
        match self.global_attention_scale {
            Some(g) if self.family() == Family::Ergo && self.ergo_global_layer(i) => {
                self.attn_scale() * g
            }
            _ => self.attn_scale(),
        }
    }

    /// Whether layer `i` turns q and k with the rotary embedding (not
    /// Ergo's global layers).
    pub fn layer_rope(&self, i: usize) -> bool {
        !(self.family() == Family::Ergo && self.ergo_global_layer(i))
    }

    /// Attention score scale.
    pub fn attn_scale(&self) -> f64 {
        if self.is_mla() {
            // `transformers`' `yarn_apply_mscale`: a scaled rotary embedding
            // with `mscale_all_dim` also scales the softmax, by the square of
            // YaRN's mscale (DeepSeek's `softmax_scale * mscale * mscale`).
            let base = 1.0 / (self.head_dim() as f64).sqrt();
            let p = self.rope_params();
            let num = |k: &str| p.and_then(|p| p.get(k)).and_then(|v| v.as_f64());
            let kind = crate::rope::rope_kind(self, p);
            return match (num("mscale_all_dim"), num("factor")) {
                (Some(all), Some(factor)) if kind != "default" && all != 0.0 && factor > 1.0 => {
                    let m = 0.1 * all * factor.ln() + 1.0;
                    base * m * m
                }
                _ => base,
            };
        }
        match (self.query_pre_attn_scalar, self.attention_multiplier) {
            (Some(s), _) if self.sandwich_norms() => 1.0 / s.sqrt(),
            (_, Some(m)) if self.family() == Family::Granite => m,
            _ => 1.0 / (self.head_dim() as f64).sqrt(),
        }
    }

    /// Heads of K and V. MLA expands its latent into a K and a V for every
    /// query head.
    pub fn num_kv_heads(&self) -> usize {
        if self.is_mla() {
            return self.num_attention_heads;
        }
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    /// The query and key head size (MLA: `qk_nope_head_dim +
    /// qk_rope_head_dim`).
    pub fn head_dim(&self) -> usize {
        if self.is_mla() {
            return self.qk_nope_head_dim.unwrap_or(128) + self.qk_rope_head_dim.unwrap_or(64);
        }
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    /// The value head size (MLA: `v_head_dim`; otherwise `head_dim`).
    pub fn v_head_dim(&self) -> usize {
        if self.is_mla() {
            return self.v_head_dim.unwrap_or(128);
        }
        self.head_dim()
    }

    /// DeepSeek's multi-head latent attention.
    pub fn is_mla(&self) -> bool {
        matches!(self.family(), Family::DeepseekV2 | Family::DeepseekV3)
    }

    /// Biases on q, k and v.
    pub fn qkv_bias(&self) -> bool {
        match self.family() {
            Family::Starcoder2 => self.use_bias.unwrap_or(true),
            // gpt-oss: `attention_bias` defaults to true in `transformers`.
            Family::Phi | Family::Qwen2Moe | Family::GptOss | Family::Qwen2Vl => true,
            _ => self.attention_bias || self.is_arch("Qwen2ForCausalLM"),
        }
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

    /// Parses a `config.json` (see [`ModelConfig::from_value`]).
    pub fn from_json(text: &str) -> Result<Self, String> {
        Self::from_value(serde_json::from_str(text).map_err(|e| e.to_string())?)
    }

    /// Reads a parsed `config.json`, filling the keys an Ergo config leaves
    /// out with `ErgoConfig`'s defaults (`configs/ergo.py`). A config with
    /// a nested `text_config` (as newer `transformers` writes
    /// vision-language models) also reads the text model's keys from it
    /// where the top level lacks them.
    pub fn from_value(mut v: serde_json::Value) -> Result<Self, String> {
        if let Some(serde_json::Value::Object(text)) = v.get("text_config").cloned() {
            if let Some(top) = v.as_object_mut() {
                for (k, x) in text {
                    top.entry(k).or_insert(x);
                }
            }
        }
        let ergo = match v.get("architectures").and_then(|a| a.as_array()) {
            Some(a) if !a.is_empty() => a.iter().any(|x| x == "ErgoForCausalLM"),
            _ => v.get("model_type").and_then(|t| t.as_str()) == Some("ergo"),
        };
        if let (true, Some(obj)) = (ergo, v.as_object_mut()) {
            let defaults = serde_json::json!({
                "vocab_size": 262144, "hidden_size": 2048, "num_hidden_layers": 16,
                "num_attention_heads": 16, "num_key_value_heads": 16, "head_dim": 128,
                "max_position_embeddings": 16384, "rope_theta": 1e6, "rms_norm_eps": 1e-12,
                "global_attention_every_n_layers": 4, "local_attention_window": 512,
                "intermediate_size": 5504, "num_experts": 0, "num_experts_per_tok": 8,
                "num_dense_blocks": 1,
            });
            for (k, d) in defaults.as_object().unwrap() {
                if obj.get(k).is_none_or(|x| x.is_null()) {
                    obj.insert(k.clone(), d.clone());
                }
            }
        }
        serde_json::from_value(v).map_err(|e| e.to_string())
    }

    /// An Ergo model (`ErgoForCausalLM`).
    pub fn is_ergo(&self) -> bool {
        self.family() == Family::Ergo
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
            (a.ends_with("ForCausalLMEagle") || a.ends_with("ForCausalLMEagle3"))
                && SUPPORTED_ARCHITECTURES.contains(&base_architecture(a).as_str())
        })
    }

    /// An EAGLE3 head (`*ForCausalLMEagle3`).
    pub fn is_eagle3(&self) -> bool {
        self.is_eagle()
            && self
                .architectures
                .iter()
                .any(|a| a.ends_with("ForCausalLMEagle3"))
    }

    /// How many target hidden states an EAGLE3 head reads.
    pub fn eagle3_num_aux(&self) -> usize {
        let ids = self.eagle3_layer_ids().map(|v| v.len());
        self.eagle3.num_aux_hidden_states.or(ids).unwrap_or(3)
    }

    fn eagle3_layer_ids(&self) -> Option<Vec<usize>> {
        let ids = self
            .eagle3
            .eagle_config
            .as_ref()?
            .get("eagle_aux_hidden_state_layer_ids")?;
        serde_json::from_value(ids.clone()).ok()
    }

    /// The target layers whose input an EAGLE3 head reads, for a target of
    /// `target_layers` layers: `eagle_aux_hidden_state_layer_ids` plus one
    /// (SGLang captures the input of the next layer, the residual stream
    /// after the named one), or `[2, L / 2, L - 3]`
    /// (`set_eagle3_layers_to_capture`).
    pub fn eagle3_capture_layers(&self, target_layers: usize) -> Vec<usize> {
        match self.eagle3_layer_ids() {
            Some(ids) => ids.into_iter().map(|i| i + 1).collect(),
            None => vec![2, target_layers / 2, target_layers.saturating_sub(3)],
        }
    }

    /// `norm_before_fc`, from `eagle_config` or the top level.
    pub fn eagle3_norm_before_fc(&self) -> bool {
        let nested = self
            .eagle3
            .eagle_config
            .as_ref()
            .and_then(|c| c.get("norm_before_fc"))
            .and_then(|v| v.as_bool());
        nested.or(self.eagle3.norm_before_fc).unwrap_or(false)
    }

    /// Floats per token per layer for K.
    pub fn kv_width(&self) -> usize {
        self.num_kv_heads() * self.head_dim()
    }

    /// Floats per token per layer for V (MLA's value heads are narrower
    /// than its key heads).
    pub fn v_width(&self) -> usize {
        self.num_kv_heads() * self.v_head_dim()
    }

    /// Qwen2.5-VL's vision tower (RMSNorm, SwiGLU, windowed attention)
    /// rather than Qwen2-VL's.
    pub fn is_qwen2_5_vl(&self) -> bool {
        self.is_arch("Qwen2_5_VLForConditionalGeneration")
    }

    /// M-RoPE's `mrope_section` (rotary frequency pairs that follow the
    /// temporal, height and width positions), for a model with M-RoPE.
    pub fn mrope_section(&self) -> Option<[usize; 3]> {
        let s = self.rope_params()?.get("mrope_section")?.as_array()?;
        if s.len() != 3 {
            return None;
        }
        let v: Vec<usize> = s
            .iter()
            .filter_map(|x| x.as_u64())
            .map(|x| x as usize)
            .collect();
        (v.len() == 3).then(|| [v[0], v[1], v[2]])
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
