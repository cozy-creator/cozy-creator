//! Unified model configuration for `crates/models/qwen-lm` (`cr-401`, `cr-418`).
//!
//! Covers all Cozy text-encoder and native LLM architecture variants:
//! - [`QwenArch::Qwen25Vl`] (`qwen2_5_vl`: QKV bias, contiguous 3D M-RoPE, SwiGLU)
//! - [`QwenArch::Qwen3`] (`qwen3`: per-head Q/K RMSNorm, 1D RoPE, SwiGLU)
//! - [`QwenArch::Qwen3Vl`] (`qwen3_vl`: Q/K RMSNorm, interleaved 3D M-RoPE, DeepStack vision)
//! - [`QwenArch::Qwen35`] (`qwen3_5`: hybrid Gated DeltaNet + output-gated full attention, partial M-RoPE, zero-centered RMSNorm)
//! - [`QwenArch::Qwen35Moe`] (`qwen3_5_moe`: hybrid GDN + full attention + top-k MoE + shared expert)
//! - [`QwenArch::Qwen4Exp`] (`qwen4exp`: hybrid GDN + QSA sparse attention + MoE + PLE n-gram conv + MTP)
//! - [`QwenArch::Mistral3`] (`mistral3`: FLUX.2 [dev] GQA + optional sliding window + `llama_4_scaling_beta` + SwiGLU)
//! - [`QwenArch::Gemma4`] (`gemma4`: LTX-2.5 dual head dims + SWA/full + shared KV + 4x zero-centered RMSNorm + GeGLU)

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use serde_json::Value;
use strassen::{Error, Result};

/// Supported LLM and diffusion text-encoder architecture variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QwenArch {
    Qwen25Vl,
    Qwen3,
    Qwen3Vl,
    Qwen35,
    Qwen35Moe,
    Qwen4Exp,
    Mistral3,
    Gemma4,
}

impl QwenArch {
    /// Canonical architecture identifier string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Qwen25Vl => "qwen2_5_vl",
            Self::Qwen3 => "qwen3",
            Self::Qwen3Vl => "qwen3_vl",
            Self::Qwen35 => "qwen3_5",
            Self::Qwen35Moe => "qwen3_5_moe",
            Self::Qwen4Exp => "qwen4exp",
            Self::Mistral3 => "mistral3",
            Self::Gemma4 => "gemma4",
        }
    }

    /// Detect [`QwenArch`] from a HuggingFace `config.json` `architectures` / `model_type` tag.
    pub fn from_hf_tag(tag: &str) -> Option<Self> {
        match tag {
            "Qwen2_5_VLForConditionalGeneration"
            | "Qwen2_5_VLModel"
            | "Qwen2_5_VLTextModel"
            | "qwen2_5_vl"
            | "qwen2_5_vl_text"
            | "qwen25vl" => Some(Self::Qwen25Vl),
            "Qwen3ForCausalLM" | "Qwen3Model" | "qwen3" => Some(Self::Qwen3),
            "Qwen3VLForConditionalGeneration"
            | "Qwen3VLModel"
            | "Qwen3VLTextModel"
            | "qwen3_vl"
            | "qwen3_vl_text"
            | "qwen3vl" => Some(Self::Qwen3Vl),
            "Qwen3_5ForConditionalGeneration"
            | "Qwen3_5ForCausalLM"
            | "Qwen3_5Model"
            | "Qwen3_5TextModel"
            | "OpenJevModel"
            | "qwen3_5"
            | "qwen3_5_text"
            | "qwen35" => Some(Self::Qwen35),
            "Qwen3_5MoeForConditionalGeneration"
            | "Qwen3_5MoeForCausalLM"
            | "Qwen3_5MoeModel"
            | "Qwen3_5MoeTextModel"
            | "qwen3_5_moe"
            | "qwen3_5_moe_text"
            | "qwen35moe" => Some(Self::Qwen35Moe),
            "Qwen4ExpForConditionalGeneration"
            | "Qwen4ExpForCausalLM"
            | "Qwen4ForCausalLM"
            | "qwen4exp"
            | "qwen4" => Some(Self::Qwen4Exp),
            "Mistral3ForConditionalGeneration"
            | "Mistral3Model"
            | "Ministral3ForCausalLM"
            | "Ministral3Model"
            | "mistral3"
            | "ministral3" => Some(Self::Mistral3),
            "Gemma4ForConditionalGeneration"
            | "Gemma4UnifiedForConditionalGeneration"
            | "Gemma4ForCausalLM"
            | "Gemma4TextModel"
            | "Gemma4Model"
            | "gemma4"
            | "gemma4_text" => Some(Self::Gemma4),
            _ => None,
        }
    }

    /// Whether this architecture uses zero-centered `(1 + weight)` RMSNorm scaling.
    pub const fn uses_zero_centered_rmsnorm(self) -> bool {
        matches!(
            self,
            Self::Qwen35 | Self::Qwen35Moe | Self::Qwen4Exp | Self::Gemma4
        )
    }

    /// Whether this architecture uses per-head Q/K RMSNorm in attention layers.
    pub const fn uses_qk_norm(self) -> bool {
        matches!(
            self,
            Self::Qwen3
                | Self::Qwen3Vl
                | Self::Qwen35
                | Self::Qwen35Moe
                | Self::Qwen4Exp
                | Self::Gemma4
        )
    }

    /// Whether this architecture has additive Q/K/V projection biases (Qwen2.5-VL).
    pub const fn uses_qkv_bias(self) -> bool {
        matches!(self, Self::Qwen25Vl)
    }

    /// Whether this architecture uses output-gated full attention (`attn_out * sigmoid(gate)`).
    pub const fn uses_output_gated_attention(self) -> bool {
        matches!(self, Self::Qwen35 | Self::Qwen35Moe | Self::Qwen4Exp)
    }

    /// Whether this architecture uses post-attention and post-FFN RMSNorms (Gemma4 4-norm block).
    pub const fn uses_post_block_norms(self) -> bool {
        matches!(self, Self::Gemma4)
    }

    /// Whether token embeddings are scaled by `sqrt(hidden_size)` (Gemma4).
    pub const fn scales_token_embeddings(self) -> bool {
        matches!(self, Self::Gemma4)
    }
}

/// 3D M-RoPE frequency allocation convention across `[T, H, W]` axes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MropeLayout {
    /// Standard 1D RoPE (no multi-axis sections).
    None,
    /// Contiguous `[T, H, W]` bands along `head_dim / 2` (Qwen2.5-VL `[16, 24, 24]`).
    Contiguous,
    /// Interleaved `(t, h, w, t, h, w, ...)` frequency bands (Qwen3-VL `[24, 20, 20]`, Qwen3.5 `[11, 11, 10]`).
    Interleaved,
}

/// Per-layer sequence-mixing mechanism.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LayerAttentionKind {
    /// Standard causal Grouped-Query Attention (with optional sliding window, shared KV source,
    /// and proportional/partial RoPE).
    FullAttention {
        head_dim: usize,
        num_kv_heads: usize,
        sliding_window: Option<usize>,
        rope_theta: f64,
        rotary_dim: usize,
        /// Gemma4 proportional full-attention RoPE zeroes rotation beyond `rotary_dim` while
        /// computing base frequencies over full `head_dim`.
        proportional_rope: bool,
        /// Optional earlier layer index whose K/V projections are reused verbatim (Gemma4 shared KV).
        shared_kv_source_layer: Option<usize>,
    },
    /// Qwen3.5 / Qwen4 Gated DeltaNet linear attention with depthwise causal Conv1d.
    GatedDeltaNet {
        num_k_heads: usize,
        num_v_heads: usize,
        key_head_dim: usize,
        value_head_dim: usize,
        conv_kernel_size: usize,
    },
    /// Qwen4Exp QSA (Query-Sparse Attention) with lightning indexer & pooled block selection.
    QsaSparseAttention {
        head_dim: usize,
        num_kv_heads: usize,
        rope_theta: f64,
        rotary_dim: usize,
        indexer_dim: usize,
        pool_size: usize,
        top_k_blocks: usize,
    },
}

/// Per-layer feed-forward network topology.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LayerFfnKind {
    /// Dense SwiGLU (`down(silu(gate(x)) * up(x))`).
    DenseSwiGlu { intermediate_size: usize },
    /// Dense GeGLU (`down(gelu_tanh(gate(x)) * up(x))`, Gemma4).
    DenseGeGlu { intermediate_size: usize },
    /// Sparse top-k routed MoE SwiGLU + optional gated shared expert (Qwen3.5-MoE, Qwen4Exp).
    MoeSwiGlu {
        num_experts: usize,
        top_k: usize,
        expert_intermediate_size: usize,
        shared_expert_intermediate_size: Option<usize>,
    },
}

/// Vision encoder / merger tower configuration (Qwen2.5-VL / Qwen3-VL / Qwen3.5-VL).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisionTowerConfig {
    pub in_channels: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub spatial_merge_size: usize,
    pub hidden_size: usize,
    pub out_hidden_size: usize,
    pub depth: usize,
    pub num_heads: usize,
    pub intermediate_size: usize,
    pub num_position_embeddings: usize,
    pub deepstack_visual_indexes: Vec<usize>,
}

impl VisionTowerConfig {
    /// Flattened input patch dimension `in_channels * temporal_patch_size * patch_size^2`.
    pub const fn patch_in_features(&self) -> usize {
        self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size
    }

    /// Spatial merger input dimension `hidden_size * spatial_merge_size^2`.
    pub const fn merged_in_features(&self) -> usize {
        self.hidden_size * self.spatial_merge_size * self.spatial_merge_size
    }
}

/// Per-Layer Embedding (PLE) n-gram hash + dilated causal conv1d configuration (Qwen4Exp).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PleConfig {
    pub ngram_size: usize,
    pub conv_kernel_size: usize,
    pub num_heads: usize,
    pub table_rows: usize,
    pub embd_dim: usize,
    pub eos_token_id: u32,
    pub image_token_id: Option<u32>,
}

impl PleConfig {
    /// Dilated causal conv1d history width: `(conv_kernel_size - 1) * ngram_size`.
    pub const fn conv_history_len(&self) -> usize {
        self.conv_kernel_size.saturating_sub(1) * self.ngram_size
    }
}

/// Multi-Token Prediction (MTP) speculative draft block configuration (Qwen3.5 / Qwen4Exp).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MtpConfig {
    pub max_draft_tokens: usize,
    pub hidden_size: usize,
    pub head_dim: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub indexer_dim: usize,
    pub pool_size: usize,
    pub head_identity: String,
}

/// Unified architecture configuration for [`crate::QwenLmModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QwenLmConfig {
    pub arch: QwenArch,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub max_position_embeddings: usize,
    pub mrope_layout: MropeLayout,
    pub mrope_section: [usize; 3],
    pub zero_centered_rmsnorm: bool,
    pub use_qk_norm: bool,
    pub use_qkv_bias: bool,
    pub output_gated_attention: bool,
    pub post_block_norms: bool,
    pub scale_embeddings: bool,
    pub has_lm_head: bool,
    /// Optional Mistral3 Llama-4 style log-position attention temperature scaling beta.
    pub attention_temperature_beta: Option<f32>,
    /// Floor scale for Mistral3 attention temperature scaling (default `730.0` / `8192.0`).
    pub attention_temperature_floor: f32,
    /// Per-layer sequence-mixing specification (`len == num_hidden_layers`).
    pub layer_attention: Vec<LayerAttentionKind>,
    /// Per-layer feed-forward specification (`len == num_hidden_layers`).
    pub layer_ffn: Vec<LayerFfnKind>,
    /// Optional multimodal vision tower config.
    pub vision: Option<VisionTowerConfig>,
    /// Optional Per-Layer Embedding config (Qwen4Exp).
    pub ple: Option<PleConfig>,
    /// Optional MTP speculative head config.
    pub mtp: Option<MtpConfig>,
    /// Chunk size for chunked Gated DeltaNet prefill (default `64`).
    pub gdn_chunk_size: usize,
}

impl QwenLmConfig {
    /// Validate internal geometry invariants before weight loading or execution.
    pub fn validate(&self) -> Result<()> {
        if self.vocab_size == 0 || self.hidden_size == 0 || self.num_hidden_layers == 0 {
            return Err(Error::Config(format!(
                "QwenLmConfig {:?}: vocab_size, hidden_size, and num_hidden_layers must be > 0",
                self.arch
            )));
        }
        if self.layer_attention.len() != self.num_hidden_layers {
            return Err(Error::Config(format!(
                "QwenLmConfig {:?}: layer_attention len {} != num_hidden_layers {}",
                self.arch,
                self.layer_attention.len(),
                self.num_hidden_layers
            )));
        }
        if self.layer_ffn.len() != self.num_hidden_layers {
            return Err(Error::Config(format!(
                "QwenLmConfig {:?}: layer_ffn len {} != num_hidden_layers {}",
                self.arch,
                self.layer_ffn.len(),
                self.num_hidden_layers
            )));
        }
        for (idx, attn) in self.layer_attention.iter().enumerate() {
            match attn {
                LayerAttentionKind::FullAttention {
                    head_dim,
                    num_kv_heads,
                    rotary_dim,
                    ..
                }
                | LayerAttentionKind::QsaSparseAttention {
                    head_dim,
                    num_kv_heads,
                    rotary_dim,
                    ..
                } => {
                    if *head_dim == 0
                        || !head_dim.is_multiple_of(2)
                        || *num_kv_heads == 0
                        || !self.num_attention_heads.is_multiple_of(*num_kv_heads)
                    {
                        return Err(Error::Config(format!(
                            "QwenLmConfig {:?} layer {idx}: invalid GQA geometry heads={}, kv_heads={num_kv_heads}, head_dim={head_dim}",
                            self.arch, self.num_attention_heads
                        )));
                    }
                    if *rotary_dim == 0 || !rotary_dim.is_multiple_of(2) || *rotary_dim > *head_dim {
                        return Err(Error::Config(format!(
                            "QwenLmConfig {:?} layer {idx}: invalid rotary_dim={rotary_dim} for head_dim={head_dim}",
                            self.arch
                        )));
                    }
                    if let LayerAttentionKind::FullAttention {
                        shared_kv_source_layer: Some(src),
                        ..
                    } = attn
                        && *src >= idx
                    {
                        return Err(Error::Config(format!(
                            "QwenLmConfig {:?} layer {idx}: shared_kv_source_layer={src} must be < {idx}",
                            self.arch
                        )));
                    }
                }
                LayerAttentionKind::GatedDeltaNet {
                    num_k_heads,
                    num_v_heads,
                    key_head_dim,
                    value_head_dim,
                    conv_kernel_size,
                } => {
                    if *num_k_heads == 0
                        || *num_v_heads == 0
                        || !num_v_heads.is_multiple_of(*num_k_heads)
                        || *key_head_dim == 0
                        || *value_head_dim == 0
                        || *conv_kernel_size == 0
                    {
                        return Err(Error::Config(format!(
                            "QwenLmConfig {:?} layer {idx}: invalid GDN config k_heads={num_k_heads}, v_heads={num_v_heads}, dk={key_head_dim}, dv={value_head_dim}, conv={conv_kernel_size}",
                            self.arch
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// Parse a HuggingFace `config.json` document into [`QwenLmConfig`].
    pub fn from_hf_json(root: &Value) -> Result<Self> {
        let arch = detect_arch_from_json(root)?;
        let text = root
            .get("text_config")
            .and_then(Value::as_object)
            .or_else(|| root.as_object())
            .ok_or_else(|| Error::Config("HF config.json must be a JSON object".into()))?;
        let top = root.as_object().expect("checked above");
        let get = |k: &str| {
            text.get(k)
                .filter(|v| !v.is_null())
                .or_else(|| top.get(k).filter(|v| !v.is_null()))
        };
        let req_usize = |keys: &[&str], label: &str| -> Result<usize> {
            keys.iter()
                .find_map(|k| get(k).and_then(Value::as_u64))
                .map(|v| v as usize)
                .ok_or_else(|| Error::Config(format!("HF config missing `{label}`")))
        };
        let opt_usize = |keys: &[&str]| -> Option<usize> {
            keys.iter()
                .find_map(|k| get(k).and_then(Value::as_u64))
                .map(|v| v as usize)
        };
        let opt_f64 = |keys: &[&str]| -> Option<f64> {
            keys.iter().find_map(|k| get(k).and_then(Value::as_f64))
        };

        let vocab_size = req_usize(&["vocab_size"], "vocab_size")?;
        let hidden_size = req_usize(&["hidden_size", "n_embd"], "hidden_size")?;
        let num_hidden_layers = req_usize(&["num_hidden_layers", "n_layer"], "num_hidden_layers")?;
        let num_attention_heads = req_usize(&["num_attention_heads", "n_head"], "num_attention_heads")?;
        let num_key_value_heads = opt_usize(&["num_key_value_heads"]).unwrap_or(num_attention_heads);
        let head_dim = opt_usize(&["head_dim"]).unwrap_or(hidden_size / num_attention_heads.max(1));
        let intermediate_size = opt_usize(&["intermediate_size", "moe_intermediate_size"])
            .unwrap_or(hidden_size * 4);
        let rms_norm_eps = opt_f64(&["rms_norm_eps", "layer_norm_epsilon"]).unwrap_or(1e-6) as f32;
        let max_position_embeddings = opt_usize(&["max_position_embeddings"]).unwrap_or(32_768);

        let rope_params = get("rope_parameters")
            .and_then(Value::as_object)
            .or_else(|| get("rope_scaling").and_then(Value::as_object));
        let full_rope = rope_params
            .and_then(|rp| rp.get("full_attention").and_then(Value::as_object))
            .or(rope_params);
        let swa_rope = rope_params
            .and_then(|rp| rp.get("sliding_attention").and_then(Value::as_object));

        let default_theta = match arch {
            QwenArch::Qwen3Vl => 5_000_000.0,
            QwenArch::Qwen25Vl | QwenArch::Mistral3 | QwenArch::Gemma4 => 1_000_000.0,
            QwenArch::Qwen3 | QwenArch::Qwen35 | QwenArch::Qwen35Moe | QwenArch::Qwen4Exp => 10_000.0,
        };
        let rope_theta = full_rope
            .and_then(|rp| rp.get("rope_theta").and_then(Value::as_f64))
            .or_else(|| opt_f64(&["rope_theta"]))
            .unwrap_or(default_theta);

        let (mrope_layout, default_section) = match arch {
            QwenArch::Qwen25Vl => (MropeLayout::Contiguous, [16, 24, 24]),
            QwenArch::Qwen3Vl => (MropeLayout::Interleaved, [24, 20, 20]),
            QwenArch::Qwen35 | QwenArch::Qwen35Moe | QwenArch::Qwen4Exp => {
                (MropeLayout::Interleaved, [11, 11, 10])
            }
            QwenArch::Qwen3 | QwenArch::Mistral3 | QwenArch::Gemma4 => {
                (MropeLayout::None, [0, 0, 0])
            }
        };
        let mut mrope_section = default_section;
        if let Some(arr) = full_rope
            .and_then(|rp| rp.get("mrope_section"))
            .and_then(Value::as_array)
            && arr.len() >= 3
        {
            for i in 0..3 {
                if let Some(v) = arr[i].as_u64() {
                    mrope_section[i] = v as usize;
                }
            }
        }

        let attention_temperature_beta = full_rope
            .and_then(|rp| rp.get("llama_4_scaling_beta").and_then(Value::as_f64))
            .map(|v| v as f32);

        let layer_types_json = get("layer_types").and_then(Value::as_array);
        let mut layer_attention = Vec::with_capacity(num_hidden_layers);
        let mut layer_ffn = Vec::with_capacity(num_hidden_layers);

        match arch {
            QwenArch::Qwen25Vl | QwenArch::Qwen3 | QwenArch::Qwen3Vl | QwenArch::Mistral3 => {
                let sw = opt_usize(&["sliding_window"]);
                for _ in 0..num_hidden_layers {
                    layer_attention.push(LayerAttentionKind::FullAttention {
                        head_dim,
                        num_kv_heads: num_key_value_heads,
                        sliding_window: sw,
                        rope_theta,
                        rotary_dim: head_dim,
                        proportional_rope: false,
                        shared_kv_source_layer: None,
                    });
                    layer_ffn.push(LayerFfnKind::DenseSwiGlu { intermediate_size });
                }
            }
            QwenArch::Qwen35 | QwenArch::Qwen35Moe | QwenArch::Qwen4Exp => {
                let partial = full_rope
                    .and_then(|rp| rp.get("partial_rotary_factor").and_then(Value::as_f64))
                    .or_else(|| opt_f64(&["partial_rotary_factor"]))
                    .unwrap_or(0.25);
                let rotary_dim = (((head_dim as f64) * partial).round() as usize)
                    .max(2)
                    .min(head_dim)
                    & !1;
                let full_interval = opt_usize(&["full_attention_interval"]).unwrap_or(4).max(1);
                let gdn_k_heads = opt_usize(&["linear_num_key_heads"]).unwrap_or(num_key_value_heads);
                let gdn_v_heads = opt_usize(&["linear_num_value_heads"]).unwrap_or(num_attention_heads);
                let gdn_k_dim = opt_usize(&["linear_key_head_dim"]).unwrap_or(head_dim);
                let gdn_v_dim = opt_usize(&["linear_value_head_dim"]).unwrap_or(head_dim);
                let gdn_conv = opt_usize(&["linear_conv_kernel_dim"]).unwrap_or(4);
                let qsa_indexer_dim = opt_usize(&["qsa_indexer_dim"]).unwrap_or(head_dim / 2).max(4);
                let qsa_pool_size = opt_usize(&["qsa_pool_size"]).unwrap_or(4).max(1);
                let qsa_top_k_blocks = opt_usize(&["qsa_top_k_blocks"]).unwrap_or(8).max(1);

                let num_experts = opt_usize(&["num_experts", "num_local_experts"]).unwrap_or(0);
                let top_k = opt_usize(&["num_experts_per_tok"]).unwrap_or(2);
                let expert_ff = opt_usize(&["moe_intermediate_size"]).unwrap_or(intermediate_size);
                let shared_ff = opt_usize(&["shared_expert_intermediate_size"]).filter(|&n| n > 0);

                for i in 0..num_hidden_layers {
                    let is_linear = layer_types_json
                        .and_then(|arr| arr.get(i))
                        .and_then(Value::as_str)
                        .map_or((i + 1) % full_interval != 0, |t| t == "linear_attention");
                    if is_linear {
                        layer_attention.push(LayerAttentionKind::GatedDeltaNet {
                            num_k_heads: gdn_k_heads,
                            num_v_heads: gdn_v_heads,
                            key_head_dim: gdn_k_dim,
                            value_head_dim: gdn_v_dim,
                            conv_kernel_size: gdn_conv,
                        });
                    } else if arch == QwenArch::Qwen4Exp {
                        layer_attention.push(LayerAttentionKind::QsaSparseAttention {
                            head_dim,
                            num_kv_heads: num_key_value_heads,
                            rope_theta,
                            rotary_dim,
                            indexer_dim: qsa_indexer_dim,
                            pool_size: qsa_pool_size,
                            top_k_blocks: qsa_top_k_blocks,
                        });
                    } else {
                        layer_attention.push(LayerAttentionKind::FullAttention {
                            head_dim,
                            num_kv_heads: num_key_value_heads,
                            sliding_window: None,
                            rope_theta,
                            rotary_dim,
                            proportional_rope: false,
                            shared_kv_source_layer: None,
                        });
                    }

                    if matches!(arch, QwenArch::Qwen35Moe | QwenArch::Qwen4Exp) && num_experts > 0 {
                        layer_ffn.push(LayerFfnKind::MoeSwiGlu {
                            num_experts,
                            top_k: top_k.min(num_experts).max(1),
                            expert_intermediate_size: expert_ff,
                            shared_expert_intermediate_size: shared_ff,
                        });
                    } else {
                        layer_ffn.push(LayerFfnKind::DenseSwiGlu { intermediate_size });
                    }
                }
            }
            QwenArch::Gemma4 => {
                let sw = opt_usize(&["sliding_window"]).unwrap_or(1024);
                let shared_kv = opt_usize(&["num_kv_shared_layers"])
                    .unwrap_or(0)
                    .min(num_hidden_layers.saturating_sub(2));
                let first_shared = num_hidden_layers.saturating_sub(shared_kv);
                let head_dim_full = opt_usize(&["global_head_dim"]).unwrap_or(head_dim);
                let kv_full = opt_usize(&["num_global_key_value_heads"]).unwrap_or(num_key_value_heads);
                let swa_theta = swa_rope
                    .and_then(|rp| rp.get("rope_theta").and_then(Value::as_f64))
                    .unwrap_or(10_000.0);
                let partial_full = full_rope
                    .and_then(|rp| rp.get("partial_rotary_factor").and_then(Value::as_f64))
                    .unwrap_or(0.25);
                let rotary_full = (((head_dim_full as f64) * partial_full).floor() as usize)
                    .max(2)
                    .min(head_dim_full)
                    & !1;
                let double_wide = get("use_double_wide_mlp")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);

                let mut last_non_shared_swa: Option<usize> = None;
                let mut last_non_shared_full: Option<usize> = None;
                for i in 0..num_hidden_layers {
                    let is_swa = layer_types_json
                        .and_then(|arr| arr.get(i))
                        .and_then(Value::as_str)
                        .map_or((i + 1) % 6 != 0, |t| t == "sliding_attention");
                    let shared_src = if i >= first_shared {
                        if is_swa {
                            last_non_shared_swa
                        } else {
                            last_non_shared_full
                        }
                    } else {
                        if is_swa {
                            last_non_shared_swa = Some(i);
                        } else {
                            last_non_shared_full = Some(i);
                        }
                        None
                    };
                    if is_swa {
                        layer_attention.push(LayerAttentionKind::FullAttention {
                            head_dim,
                            num_kv_heads: num_key_value_heads,
                            sliding_window: Some(sw),
                            rope_theta: swa_theta,
                            rotary_dim: head_dim,
                            proportional_rope: false,
                            shared_kv_source_layer: shared_src,
                        });
                    } else {
                        layer_attention.push(LayerAttentionKind::FullAttention {
                            head_dim: head_dim_full,
                            num_kv_heads: kv_full,
                            sliding_window: None,
                            rope_theta,
                            rotary_dim: rotary_full,
                            proportional_rope: true,
                            shared_kv_source_layer: shared_src,
                        });
                    }
                    let ff = if double_wide && i >= first_shared {
                        intermediate_size * 2
                    } else {
                        intermediate_size
                    };
                    layer_ffn.push(LayerFfnKind::DenseGeGlu {
                        intermediate_size: ff,
                    });
                }
            }
        }

        let cfg = Self {
            arch,
            vocab_size,
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            intermediate_size,
            rms_norm_eps,
            rope_theta,
            max_position_embeddings,
            mrope_layout,
            mrope_section,
            zero_centered_rmsnorm: arch.uses_zero_centered_rmsnorm(),
            use_qk_norm: arch.uses_qk_norm(),
            use_qkv_bias: arch.uses_qkv_bias(),
            output_gated_attention: arch.uses_output_gated_attention(),
            post_block_norms: arch.uses_post_block_norms(),
            scale_embeddings: arch.scales_token_embeddings(),
            has_lm_head: true,
            attention_temperature_beta,
            attention_temperature_floor: 730.0,
            layer_attention,
            layer_ffn,
            vision: None,
            ple: None,
            mtp: None,
            gdn_chunk_size: 64,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Tiny synthetic configuration for deterministic CPU unit testing of any [`QwenArch`].
    pub fn tiny_for_arch(arch: QwenArch) -> Self {
        match arch {
            QwenArch::Qwen25Vl => Self {
                arch,
                vocab_size: 64,
                hidden_size: 16,
                num_hidden_layers: 2,
                num_attention_heads: 4,
                num_key_value_heads: 2,
                head_dim: 8,
                intermediate_size: 32,
                rms_norm_eps: 1e-6,
                rope_theta: 1_000_000.0,
                max_position_embeddings: 256,
                mrope_layout: MropeLayout::Contiguous,
                mrope_section: [2, 1, 1],
                zero_centered_rmsnorm: false,
                use_qk_norm: false,
                use_qkv_bias: true,
                output_gated_attention: false,
                post_block_norms: false,
                scale_embeddings: false,
                has_lm_head: true,
                attention_temperature_beta: None,
                attention_temperature_floor: 730.0,
                layer_attention: vec![
                    LayerAttentionKind::FullAttention {
                        head_dim: 8,
                        num_kv_heads: 2,
                        sliding_window: None,
                        rope_theta: 1_000_000.0,
                        rotary_dim: 8,
                        proportional_rope: false,
                        shared_kv_source_layer: None,
                    };
                    2
                ],
                layer_ffn: vec![LayerFfnKind::DenseSwiGlu { intermediate_size: 32 }; 2],
                vision: Some(VisionTowerConfig {
                    in_channels: 3,
                    patch_size: 2,
                    temporal_patch_size: 2,
                    spatial_merge_size: 2,
                    hidden_size: 8,
                    out_hidden_size: 16,
                    depth: 2,
                    num_heads: 2,
                    intermediate_size: 16,
                    num_position_embeddings: 16,
                    deepstack_visual_indexes: vec![],
                }),
                ple: None,
                mtp: None,
                gdn_chunk_size: 4,
            },
            QwenArch::Qwen3 => Self {
                arch,
                vocab_size: 64,
                hidden_size: 16,
                num_hidden_layers: 3,
                num_attention_heads: 4,
                num_key_value_heads: 2,
                head_dim: 8,
                intermediate_size: 32,
                rms_norm_eps: 1e-6,
                rope_theta: 10_000.0,
                max_position_embeddings: 256,
                mrope_layout: MropeLayout::None,
                mrope_section: [0, 0, 0],
                zero_centered_rmsnorm: false,
                use_qk_norm: true,
                use_qkv_bias: false,
                output_gated_attention: false,
                post_block_norms: false,
                scale_embeddings: false,
                has_lm_head: true,
                attention_temperature_beta: None,
                attention_temperature_floor: 730.0,
                layer_attention: vec![
                    LayerAttentionKind::FullAttention {
                        head_dim: 8,
                        num_kv_heads: 2,
                        sliding_window: None,
                        rope_theta: 10_000.0,
                        rotary_dim: 8,
                        proportional_rope: false,
                        shared_kv_source_layer: None,
                    };
                    3
                ],
                layer_ffn: vec![LayerFfnKind::DenseSwiGlu { intermediate_size: 32 }; 3],
                vision: None,
                ple: None,
                mtp: None,
                gdn_chunk_size: 4,
            },
            QwenArch::Qwen3Vl => Self {
                arch,
                vocab_size: 64,
                hidden_size: 16,
                num_hidden_layers: 3,
                num_attention_heads: 4,
                num_key_value_heads: 2,
                head_dim: 12,
                intermediate_size: 32,
                rms_norm_eps: 1e-6,
                rope_theta: 5_000_000.0,
                max_position_embeddings: 256,
                mrope_layout: MropeLayout::Interleaved,
                mrope_section: [2, 2, 2],
                zero_centered_rmsnorm: false,
                use_qk_norm: true,
                use_qkv_bias: false,
                output_gated_attention: false,
                post_block_norms: false,
                scale_embeddings: false,
                has_lm_head: true,
                attention_temperature_beta: None,
                attention_temperature_floor: 730.0,
                layer_attention: vec![
                    LayerAttentionKind::FullAttention {
                        head_dim: 12,
                        num_kv_heads: 2,
                        sliding_window: None,
                        rope_theta: 5_000_000.0,
                        rotary_dim: 12,
                        proportional_rope: false,
                        shared_kv_source_layer: None,
                    };
                    3
                ],
                layer_ffn: vec![LayerFfnKind::DenseSwiGlu { intermediate_size: 32 }; 3],
                vision: Some(VisionTowerConfig {
                    in_channels: 3,
                    patch_size: 2,
                    temporal_patch_size: 2,
                    spatial_merge_size: 2,
                    hidden_size: 8,
                    out_hidden_size: 16,
                    depth: 2,
                    num_heads: 2,
                    intermediate_size: 16,
                    num_position_embeddings: 16,
                    deepstack_visual_indexes: vec![0, 1],
                }),
                ple: None,
                mtp: None,
                gdn_chunk_size: 4,
            },
            QwenArch::Qwen35 => Self {
                arch,
                vocab_size: 64,
                hidden_size: 16,
                num_hidden_layers: 4,
                num_attention_heads: 4,
                num_key_value_heads: 2,
                head_dim: 16,
                intermediate_size: 32,
                rms_norm_eps: 1e-6,
                rope_theta: 10_000.0,
                max_position_embeddings: 256,
                mrope_layout: MropeLayout::Interleaved,
                mrope_section: [2, 1, 1],
                zero_centered_rmsnorm: true,
                use_qk_norm: true,
                use_qkv_bias: false,
                output_gated_attention: true,
                post_block_norms: false,
                scale_embeddings: false,
                has_lm_head: true,
                attention_temperature_beta: None,
                attention_temperature_floor: 730.0,
                layer_attention: vec![
                    LayerAttentionKind::GatedDeltaNet {
                        num_k_heads: 2,
                        num_v_heads: 4,
                        key_head_dim: 4,
                        value_head_dim: 4,
                        conv_kernel_size: 4,
                    },
                    LayerAttentionKind::GatedDeltaNet {
                        num_k_heads: 2,
                        num_v_heads: 4,
                        key_head_dim: 4,
                        value_head_dim: 4,
                        conv_kernel_size: 4,
                    },
                    LayerAttentionKind::GatedDeltaNet {
                        num_k_heads: 2,
                        num_v_heads: 4,
                        key_head_dim: 4,
                        value_head_dim: 4,
                        conv_kernel_size: 4,
                    },
                    LayerAttentionKind::FullAttention {
                        head_dim: 16,
                        num_kv_heads: 2,
                        sliding_window: None,
                        rope_theta: 10_000.0,
                        rotary_dim: 8,
                        proportional_rope: false,
                        shared_kv_source_layer: None,
                    },
                ],
                layer_ffn: vec![LayerFfnKind::DenseSwiGlu { intermediate_size: 32 }; 4],
                vision: None,
                ple: None,
                mtp: None,
                gdn_chunk_size: 4,
            },
            QwenArch::Qwen35Moe => Self {
                arch,
                vocab_size: 64,
                hidden_size: 16,
                num_hidden_layers: 2,
                num_attention_heads: 4,
                num_key_value_heads: 2,
                head_dim: 16,
                intermediate_size: 16,
                rms_norm_eps: 1e-6,
                rope_theta: 10_000.0,
                max_position_embeddings: 256,
                mrope_layout: MropeLayout::Interleaved,
                mrope_section: [2, 1, 1],
                zero_centered_rmsnorm: true,
                use_qk_norm: true,
                use_qkv_bias: false,
                output_gated_attention: true,
                post_block_norms: false,
                scale_embeddings: false,
                has_lm_head: true,
                attention_temperature_beta: None,
                attention_temperature_floor: 730.0,
                layer_attention: vec![
                    LayerAttentionKind::GatedDeltaNet {
                        num_k_heads: 2,
                        num_v_heads: 4,
                        key_head_dim: 4,
                        value_head_dim: 4,
                        conv_kernel_size: 4,
                    },
                    LayerAttentionKind::FullAttention {
                        head_dim: 16,
                        num_kv_heads: 2,
                        sliding_window: None,
                        rope_theta: 10_000.0,
                        rotary_dim: 8,
                        proportional_rope: false,
                        shared_kv_source_layer: None,
                    },
                ],
                layer_ffn: vec![
                    LayerFfnKind::MoeSwiGlu {
                        num_experts: 4,
                        top_k: 2,
                        expert_intermediate_size: 16,
                        shared_expert_intermediate_size: Some(16),
                    };
                    2
                ],
                vision: None,
                ple: None,
                mtp: None,
                gdn_chunk_size: 4,
            },
            QwenArch::Qwen4Exp => Self {
                arch,
                vocab_size: 64,
                hidden_size: 16,
                num_hidden_layers: 2,
                num_attention_heads: 4,
                num_key_value_heads: 2,
                head_dim: 16,
                intermediate_size: 16,
                rms_norm_eps: 1e-6,
                rope_theta: 10_000.0,
                max_position_embeddings: 256,
                mrope_layout: MropeLayout::Interleaved,
                mrope_section: [2, 1, 1],
                zero_centered_rmsnorm: true,
                use_qk_norm: true,
                use_qkv_bias: false,
                output_gated_attention: true,
                post_block_norms: false,
                scale_embeddings: false,
                has_lm_head: true,
                attention_temperature_beta: None,
                attention_temperature_floor: 730.0,
                layer_attention: vec![
                    LayerAttentionKind::GatedDeltaNet {
                        num_k_heads: 2,
                        num_v_heads: 4,
                        key_head_dim: 4,
                        value_head_dim: 4,
                        conv_kernel_size: 4,
                    },
                    LayerAttentionKind::QsaSparseAttention {
                        head_dim: 16,
                        num_kv_heads: 2,
                        rope_theta: 10_000.0,
                        rotary_dim: 8,
                        indexer_dim: 8,
                        pool_size: 4,
                        top_k_blocks: 2,
                    },
                ],
                layer_ffn: vec![
                    LayerFfnKind::MoeSwiGlu {
                        num_experts: 4,
                        top_k: 2,
                        expert_intermediate_size: 16,
                        shared_expert_intermediate_size: Some(16),
                    };
                    2
                ],
                vision: None,
                ple: Some(PleConfig {
                    ngram_size: 3,
                    conv_kernel_size: 3,
                    num_heads: 2,
                    table_rows: 32,
                    embd_dim: 16,
                    eos_token_id: 2,
                    image_token_id: Some(60),
                }),
                mtp: Some(MtpConfig {
                    max_draft_tokens: 4,
                    hidden_size: 16,
                    head_dim: 16,
                    num_heads: 4,
                    num_kv_heads: 2,
                    indexer_dim: 8,
                    pool_size: 4,
                    head_identity: "qwen4exp-mtp-v1".into(),
                }),
                gdn_chunk_size: 4,
            },
            QwenArch::Mistral3 => Self {
                arch,
                vocab_size: 64,
                hidden_size: 16,
                num_hidden_layers: 3,
                num_attention_heads: 4,
                num_key_value_heads: 2,
                head_dim: 8,
                intermediate_size: 32,
                rms_norm_eps: 1e-5,
                rope_theta: 1_000_000.0,
                max_position_embeddings: 256,
                mrope_layout: MropeLayout::None,
                mrope_section: [0, 0, 0],
                zero_centered_rmsnorm: false,
                use_qk_norm: false,
                use_qkv_bias: false,
                output_gated_attention: false,
                post_block_norms: false,
                scale_embeddings: false,
                has_lm_head: false,
                attention_temperature_beta: Some(0.1),
                attention_temperature_floor: 4.0,
                layer_attention: vec![
                    LayerAttentionKind::FullAttention {
                        head_dim: 8,
                        num_kv_heads: 2,
                        sliding_window: Some(4),
                        rope_theta: 1_000_000.0,
                        rotary_dim: 8,
                        proportional_rope: false,
                        shared_kv_source_layer: None,
                    };
                    3
                ],
                layer_ffn: vec![LayerFfnKind::DenseSwiGlu { intermediate_size: 32 }; 3],
                vision: None,
                ple: None,
                mtp: None,
                gdn_chunk_size: 4,
            },
            QwenArch::Gemma4 => Self {
                arch,
                vocab_size: 64,
                hidden_size: 16,
                num_hidden_layers: 4,
                num_attention_heads: 4,
                num_key_value_heads: 2,
                head_dim: 8,
                intermediate_size: 24,
                rms_norm_eps: 1e-6,
                rope_theta: 1_000_000.0,
                max_position_embeddings: 256,
                mrope_layout: MropeLayout::None,
                mrope_section: [0, 0, 0],
                zero_centered_rmsnorm: true,
                use_qk_norm: true,
                use_qkv_bias: false,
                output_gated_attention: false,
                post_block_norms: true,
                scale_embeddings: true,
                has_lm_head: false,
                attention_temperature_beta: None,
                attention_temperature_floor: 730.0,
                layer_attention: vec![
                    LayerAttentionKind::FullAttention {
                        head_dim: 8,
                        num_kv_heads: 2,
                        sliding_window: Some(4),
                        rope_theta: 10_000.0,
                        rotary_dim: 8,
                        proportional_rope: false,
                        shared_kv_source_layer: None,
                    },
                    LayerAttentionKind::FullAttention {
                        head_dim: 16,
                        num_kv_heads: 2,
                        sliding_window: None,
                        rope_theta: 1_000_000.0,
                        rotary_dim: 4,
                        proportional_rope: true,
                        shared_kv_source_layer: None,
                    },
                    LayerAttentionKind::FullAttention {
                        head_dim: 8,
                        num_kv_heads: 2,
                        sliding_window: Some(4),
                        rope_theta: 10_000.0,
                        rotary_dim: 8,
                        proportional_rope: false,
                        shared_kv_source_layer: Some(0),
                    },
                    LayerAttentionKind::FullAttention {
                        head_dim: 16,
                        num_kv_heads: 2,
                        sliding_window: None,
                        rope_theta: 1_000_000.0,
                        rotary_dim: 4,
                        proportional_rope: true,
                        shared_kv_source_layer: Some(1),
                    },
                ],
                layer_ffn: vec![
                    LayerFfnKind::DenseGeGlu {
                        intermediate_size: 24,
                    },
                    LayerFfnKind::DenseGeGlu {
                        intermediate_size: 24,
                    },
                    LayerFfnKind::DenseGeGlu {
                        intermediate_size: 48,
                    },
                    LayerFfnKind::DenseGeGlu {
                        intermediate_size: 48,
                    },
                ],
                vision: None,
                ple: None,
                mtp: None,
                gdn_chunk_size: 4,
            },
        }
    }
}

fn detect_arch_from_json(root: &Value) -> Result<QwenArch> {
    if let Some(arches) = root.get("architectures").and_then(Value::as_array) {
        for entry in arches {
            if let Some(arch) = entry.as_str().and_then(QwenArch::from_hf_tag) {
                return Ok(arch);
            }
        }
    }
    if let Some(arch) = root
        .get("model_type")
        .and_then(Value::as_str)
        .and_then(QwenArch::from_hf_tag)
    {
        return Ok(arch);
    }
    if let Some(arch) = root
        .get("text_config")
        .and_then(|v| v.get("model_type"))
        .and_then(Value::as_str)
        .and_then(QwenArch::from_hf_tag)
    {
        return Ok(arch);
    }
    Err(Error::Config(
        "could not detect supported Qwen/Mistral3/Gemma4 architecture from config.json".into(),
    ))
}
