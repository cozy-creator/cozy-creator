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
//! - [`QwenArch::Gemma4`] (`gemma4`: LTX-2.5 dual head dims + SWA/full + shared KV + 4x standard RMSNorm + GeGLU)

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use strassen::{Error, Result};

use crate::tokenizer::{GgufTensorMeta, GgufValue};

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
            | "qwen35" | "qwen36" | "qwen3_6" | "qwen3_6_text" => Some(Self::Qwen35),
            "Qwen3_5MoeForConditionalGeneration"
            | "Qwen3_5MoeForCausalLM"
            | "Qwen3_5MoeModel"
            | "Qwen3_5MoeTextModel"
            | "qwen3_5_moe"
            | "qwen3_5_moe_text"
            | "qwen35moe" | "qwen36moe" | "qwen3_6_moe" | "qwen3_6_moe_text" => Some(Self::Qwen35Moe),
            "Qwen4ExpForConditionalGeneration"
            | "Qwen4ExpForCausalLM"
            | "Qwen4MoeForConditionalGeneration"
            | "Qwen4MoeForCausalLM"
            | "Qwen4ForConditionalGeneration"
            | "Qwen4ForCausalLM"
            | "qwen4exp"
            | "qwen4_moe"
            | "qwen4moe"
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
            | "gemma4_text"
            | "gemma4_unified"
            | "gemma4_unified_text" => Some(Self::Gemma4),
            _ => None,
        }
    }

    /// Whether this architecture uses zero-centered `(1 + weight)` RMSNorm scaling.
    /// Gemma-4 uses standard `weight` RMSNorm (matching `crates/llm/src/loader.rs`).
    pub const fn uses_zero_centered_rmsnorm(self) -> bool {
        matches!(self, Self::Qwen35 | Self::Qwen35Moe | Self::Qwen4Exp)
    }

    /// Whether this architecture applies parameterless RMSNorm to V after `v_proj` (Gemma-4).
    pub const fn uses_v_norm(self) -> bool {
        matches!(self, Self::Gemma4)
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
    /// Qwen4Exp QSA (Query-Sparse Attention) with multi-head ReLU lightning indexer & pooled block selection.
    QsaSparseAttention {
        head_dim: usize,
        num_kv_heads: usize,
        rope_theta: f64,
        rotary_dim: usize,
        indexer_num_heads: usize,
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
    /// Zero-based linear-attention decoder layer where PLE executes (before `hc_attn`).
    pub layer_idx: usize,
    pub ngram_size: usize,
    /// Hash heads per n-gram order (`num_heads == (ngram_size - 1) * heads_per_ngram`).
    pub heads_per_ngram: usize,
    pub conv_kernel_size: usize,
    pub num_heads: usize,
    pub table_rows: usize,
    /// Per-head embedding width (`ple_head_dim == n_embd_per_layer`); concatenated PLE width is
    /// `num_heads * embd_dim` (`== hidden_size` in Qwen4Exp).
    pub embd_dim: usize,
    pub eos_token_id: u32,
    pub image_token_id: Option<u32>,
    /// Exact 64-bit prime multipliers `[ngram_size]` (`qwen4exp.ple.layer_multipliers`).
    pub layer_multipliers: Vec<u64>,
    /// Per-head row offsets `[num_heads]` into `per_layer_token_embd.weight`.
    pub head_offsets: Vec<u32>,
    /// Per-head modulo vocab sizes `[num_heads]`.
    pub head_vocab_sizes: Vec<u32>,
}

impl PleConfig {
    /// Dilated causal conv1d history width: `(conv_kernel_size - 1) * ngram_size`.
    pub const fn conv_history_len(&self) -> usize {
        self.conv_kernel_size.saturating_sub(1) * self.ngram_size
    }

    /// Concatenated PLE embedding width across all heads (`num_heads * embd_dim`).
    #[inline]
    pub const fn concat_dim(&self) -> usize {
        self.num_heads * self.embd_dim
    }

    /// Dilated causal Conv1d channel width (`hc * hidden_size` for HC Qwen4Exp).
    #[inline]
    pub const fn conv_channels(&self, hc_count: usize, hidden_size: usize) -> usize {
        let hc = if hc_count > 0 { hc_count } else { 1 };
        hc * hidden_size
    }

    /// Default deterministic 64-bit prime multipliers when synthetic configs omit explicit primes.
    pub fn default_prime_multipliers(ngram_size: usize) -> Vec<u64> {
        const PRIMES: [u64; 8] = [
            1_000_000_007,
            10_000_000_019,
            35_184_372_088_777,
            17_592_186_044_423,
            8_796_093_022_237,
            4_398_046_511_119,
            2_199_023_255_579,
            1_099_511_627_791,
        ];
        (0..ngram_size.max(2))
            .map(|i| PRIMES[i % PRIMES.len()])
            .collect()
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
    /// Parameterless RMSNorm applied to V after `v_proj` (Gemma-4).
    pub use_v_norm: bool,
    /// Gemma-4 global full-attention K=V tying (`v_proj` omitted; V reuses pre-norm K).
    pub attention_k_eq_v: bool,
    pub use_qkv_bias: bool,
    pub output_gated_attention: bool,
    pub post_block_norms: bool,
    pub scale_embeddings: bool,
    pub has_lm_head: bool,
    /// Optional final logit softcapping (`softcap * tanh(logits / softcap)`, e.g. Gemma-4 `30.0`).
    pub final_logit_softcapping: Option<f32>,
    /// Optional Gemma-4 E2B Per-Layer Input width (`hidden_size_per_layer_input`, e.g. `256`).
    pub gemma4_ple_dim: Option<usize>,
    /// Optional Gemma-4 E2B Per-Layer Input vocab rows (defaults to `vocab_size` when `None`).
    pub gemma4_ple_vocab_size: Option<usize>,
    /// RoPE pairing layout: `true` = NeoX split-half (HF checkpoints, Qwen, Gemma-4),
    /// `false` = Norm interleaved (GGUF Mistral-3 with row-permuted Q/K weights).
    pub rope_is_neox: bool,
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
    /// Low-rank gated Hyper-Connection stream count (`> 1` for Qwen4Exp, `1` for standard residual).
    pub hyper_connection_count: usize,
    /// Low-rank bottleneck width for Hyper-Connection pre-mix (`> 0` when `hyper_connection_count > 1`).
    pub hyper_connection_low_rank: usize,
}

impl QwenLmConfig {
    /// True iff this model uses Qwen4Exp low-rank gated Hyper-Connections (`hc > 1`).
    #[inline]
    pub const fn has_hyper_connections(&self) -> bool {
        self.hyper_connection_count > 1
    }

    /// Effective MTP carry row width (`hc * hidden_size` for HC models, else `hidden_size`).
    #[inline]
    pub const fn mtp_carry_dim(&self) -> usize {
        let hc = if self.hyper_connection_count > 0 {
            self.hyper_connection_count
        } else {
            1
        };
        self.hidden_size * hc
    }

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
        if self.hyper_connection_count > 1 && self.hyper_connection_low_rank == 0 {
            return Err(Error::Config(format!(
                "QwenLmConfig {:?}: hyper_connection_count={} requires hyper_connection_low_rank > 0",
                self.arch, self.hyper_connection_count
            )));
        }
        if let Some(ref ple) = self.ple {
            if ple.layer_idx >= self.num_hidden_layers {
                return Err(Error::Config(format!(
                    "QwenLmConfig {:?}: ple.layer_idx={} >= num_hidden_layers={}",
                    self.arch, ple.layer_idx, self.num_hidden_layers
                )));
            }
            if ple.ngram_size < 2 || ple.num_heads == 0 || ple.conv_kernel_size == 0 || ple.embd_dim == 0 {
                return Err(Error::Config(format!(
                    "QwenLmConfig {:?}: invalid PLE config ngram={}, heads={}, conv={}, embd_dim={}",
                    self.arch, ple.ngram_size, ple.num_heads, ple.conv_kernel_size, ple.embd_dim
                )));
            }
            if !ple.layer_multipliers.is_empty() && ple.layer_multipliers.len() < ple.ngram_size {
                return Err(Error::Config(format!(
                    "QwenLmConfig {:?}: ple.layer_multipliers len {} < ngram_size {}",
                    self.arch,
                    ple.layer_multipliers.len(),
                    ple.ngram_size
                )));
            }
            if !ple.head_offsets.is_empty() && ple.head_offsets.len() != ple.num_heads {
                return Err(Error::Config(format!(
                    "QwenLmConfig {:?}: ple.head_offsets len {} != num_heads {}",
                    self.arch,
                    ple.head_offsets.len(),
                    ple.num_heads
                )));
            }
            if !ple.head_vocab_sizes.is_empty() && ple.head_vocab_sizes.len() != ple.num_heads {
                return Err(Error::Config(format!(
                    "QwenLmConfig {:?}: ple.head_vocab_sizes len {} != num_heads {}",
                    self.arch,
                    ple.head_vocab_sizes.len(),
                    ple.num_heads
                )));
            }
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
                    if let LayerAttentionKind::QsaSparseAttention {
                        indexer_num_heads,
                        indexer_dim,
                        pool_size,
                        top_k_blocks,
                        ..
                    } = attn
                        && (*indexer_num_heads == 0 || *indexer_dim == 0 || *pool_size == 0 || *top_k_blocks == 0)
                    {
                        return Err(Error::Config(format!(
                            "QwenLmConfig {:?} layer {idx}: invalid QSA geometry idx_heads={indexer_num_heads}, idx_dim={indexer_dim}, pool={pool_size}, top_k={top_k_blocks}",
                            self.arch
                        )));
                    }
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
                        || key_head_dim != value_head_dim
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
        let attention_temperature_floor = full_rope
            .and_then(|rp| {
                rp.get("floor_scale")
                    .or_else(|| rp.get("llama_4_scaling_original_max_position_embeddings"))
                    .or_else(|| rp.get("original_max_position_embeddings"))
                    .and_then(Value::as_f64)
            })
            .filter(|&v| v > 0.0)
            .unwrap_or(730.0) as f32;
        let attention_k_eq_v = get("attention_k_eq_v")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let final_logit_softcapping = opt_f64(&["final_logit_softcapping"])
            .filter(|&v| v > 0.0)
            .map(|v| v as f32);
        let gemma4_ple_dim = opt_usize(&["hidden_size_per_layer_input"]).filter(|&v| v > 0);
        let gemma4_ple_vocab_size = opt_usize(&["vocab_size_per_layer_input"]).filter(|&v| v > 0);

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
                let qsa_indexer_heads =
                    opt_usize(&["indexer_n_heads", "qsa_indexer_heads"]).unwrap_or(4).max(1);
                let qsa_indexer_dim =
                    opt_usize(&["indexer_head_dim", "qsa_indexer_dim"]).unwrap_or(head_dim / 2).max(4);
                let qsa_pool_size =
                    opt_usize(&["indexer_compress_ratio", "qsa_pool_size"]).unwrap_or(4).max(1);
                let qsa_top_k_blocks = opt_usize(&["indexer_budget"])
                    .map(|b| (b / qsa_pool_size).max(1))
                    .or_else(|| opt_usize(&["qsa_top_k_blocks"]))
                    .unwrap_or(8)
                    .max(1);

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
                            indexer_num_heads: qsa_indexer_heads,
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

        let hc_count = match opt_usize(&["hc_count", "hyper_connection_count"]) {
            Some(c) if c <= 1 => {
                return Err(Error::Config(format!(
                    "HF config hc_count must be > 1, got {c}"
                )));
            }
            Some(c) => c,
            None => 1,
        };
        let hc_low_rank = if hc_count > 1 {
            opt_usize(&["hc_lowrank", "hyper_connection_low_rank"])
                .filter(|&v| v > 0)
                .ok_or_else(|| {
                    Error::Config("HF config with hc_count > 1 requires hc_lowrank > 0".into())
                })?
        } else {
            0
        };

        let ple_layer_idx = get("ple_layer_ids")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(Value::as_u64)
            .map(|id_1based| (id_1based as usize).saturating_sub(1))
            .unwrap_or(0);
        let ple = if let (Some(table_rows), Some(embd_dim)) = (
            opt_usize(&["ple_table_rows", "ple_vocab_size", "engram_vocab_size"]),
            opt_usize(&["ple_embd_dim", "ple_embedding_length", "engram_dim"]),
        ) {
            let ngram_size = opt_usize(&["ngram_size", "ple_ngram_size", "engram_ngram_size"])
                .unwrap_or(3)
                .max(2);
            let heads_per_ngram = opt_usize(&["heads_per_ngram"]).unwrap_or_else(|| {
                let nh = opt_usize(&["ple_num_heads", "engram_num_heads"]).unwrap_or(2);
                (nh / (ngram_size - 1).max(1)).max(1)
            });
            let num_heads = opt_usize(&["ple_num_heads", "engram_num_heads"])
                .unwrap_or((ngram_size - 1) * heads_per_ngram);
            let per_head = (table_rows / num_heads.max(1)).max(1) as u32;
            let head_offsets = (0..num_heads).map(|h| (h as u32) * per_head).collect();
            let head_vocab_sizes = vec![per_head; num_heads];
            Some(PleConfig {
                layer_idx: ple_layer_idx,
                ngram_size,
                heads_per_ngram,
                conv_kernel_size: opt_usize(&["ple_conv_kernel_size", "engram_conv_kernel"])
                    .unwrap_or(4),
                num_heads,
                table_rows,
                embd_dim,
                eos_token_id: opt_usize(&["eos_token_id"]).unwrap_or(151_645) as u32,
                image_token_id: opt_usize(&["image_token_id"]).map(|v| v as u32),
                layer_multipliers: PleConfig::default_prime_multipliers(ngram_size),
                head_offsets,
                head_vocab_sizes,
            })
        } else {
            None
        };

        let mtp_layers = opt_usize(&[
            "num_nextn_predict_layers",
            "mtp_num_hidden_layers",
            "mtp_depth",
        ])
        .unwrap_or(0);
        let mtp = if mtp_layers > 0 {
            Some(MtpConfig {
                max_draft_tokens: mtp_layers.clamp(1, 3),
                hidden_size: hidden_size * hc_count.max(1),
                head_dim,
                num_heads: num_attention_heads,
                num_kv_heads: num_key_value_heads,
                indexer_dim: opt_usize(&["indexer_head_dim", "qsa_indexer_dim"])
                    .unwrap_or(head_dim / 2)
                    .max(4),
                pool_size: opt_usize(&["indexer_compress_ratio", "qsa_pool_size"])
                    .unwrap_or(16)
                    .max(1),
                head_identity: format!("{}-mtp-v1", arch.as_str()),
            })
        } else {
            None
        };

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
            use_v_norm: arch.uses_v_norm(),
            attention_k_eq_v,
            use_qkv_bias: arch.uses_qkv_bias(),
            output_gated_attention: arch.uses_output_gated_attention(),
            post_block_norms: arch.uses_post_block_norms(),
            scale_embeddings: arch.scales_token_embeddings(),
            has_lm_head: true,
            final_logit_softcapping,
            gemma4_ple_dim,
            gemma4_ple_vocab_size,
            rope_is_neox: true,
            attention_temperature_beta,
            attention_temperature_floor,
            layer_attention,
            layer_ffn,
            vision: None,
            ple,
            mtp,
            gdn_chunk_size: 64,
            hyper_connection_count: hc_count,
            hyper_connection_low_rank: hc_low_rank,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Derive a canonical [`QwenLmConfig`] directly from parsed GGUF v2/v3 KV metadata and tensor
    /// directory (`qwen3`, `qwen25vl`, `qwen3vl`, `qwen35`, `qwen35moe`, `qwen4exp`, `mistral3`,
    /// `gemma4`), including hybrid Gated DeltaNet + Full/QSA attention, 256-expert MoE + shared
    /// expert, Qwen4Exp PLE tables (`per_layer_token_embd.*`), and MTP draft heads (`mtp.*`).
    pub fn from_gguf_kv(
        kv: &BTreeMap<String, GgufValue>,
        tensors: &[GgufTensorMeta],
    ) -> Result<Self> {
        let arch_str = kv
            .get("general.architecture")
            .and_then(GgufValue::as_str)
            .unwrap_or("qwen3");
        let get_u = |suffix: &str| -> Option<usize> {
            kv.get(&format!("{arch_str}.{suffix}"))
                .and_then(GgufValue::as_usize)
        };
        let get_f = |suffix: &str| -> Option<f64> {
            kv.get(&format!("{arch_str}.{suffix}"))
                .and_then(GgufValue::as_f64)
        };
        let get_u_or_first_pos = |suffix: &str| -> Option<usize> {
            let key = format!("{arch_str}.{suffix}");
            kv.get(&key).and_then(|v| {
                v.as_usize().or_else(|| {
                    v.as_i32_slice()
                        .and_then(|arr| arr.iter().copied().find(|&x| x > 0).map(|x| x as usize))
                }).or_else(|| {
                    v.as_u64_slice()
                        .and_then(|arr| arr.iter().copied().find(|&x| x > 0).map(|x| x as usize))
                })
            })
        };

        // GGUF stores all serialized blocks, including the trained NextN suffix
        // (llama.cpp b13235, llama_hparams::n_layer). HF already counts the target.
        let all_blocks = get_u("block_count")
            .ok_or_else(|| Error::Config(format!("GGUF missing {arch_str}.block_count")))?;
        let nextn = match kv.get(&format!("{arch_str}.nextn_predict_layers")) {
            Some(value) => value.as_usize().ok_or_else(|| {
                Error::Config(format!("invalid {arch_str}.nextn_predict_layers"))
            })?,
            None => 0,
        };
        if all_blocks > 512 || nextn >= all_blocks {
            return Err(Error::Config(format!(
                "invalid {arch_str} block_count={all_blocks}, nextn_predict_layers={nextn}"
            )));
        }
        let num_hidden_layers = all_blocks - nextn;
        let all_tensors = tensors;
        // Keep draft-only Q/K norms, gate dimensions and routers out of target
        // geometry inference. The weight bank still retains those tensors.
        let tensors: Vec<_> = all_tensors.iter().filter(|t| {
            !t.name.strip_prefix("blk.").and_then(|s| s.split_once('.'))
                .and_then(|(i, _)| i.parse::<usize>().ok())
                .is_some_and(|i| i >= num_hidden_layers)
        }).collect();
        let hidden_size = get_u("embedding_length")
            .ok_or_else(|| Error::Config(format!("GGUF missing {arch_str}.embedding_length")))?;
        let num_attention_heads = get_u_or_first_pos("attention.head_count")
            .ok_or_else(|| Error::Config(format!("GGUF missing {arch_str}.attention.head_count")))?;
        let head_dim = get_u("attention.key_length")
            .or_else(|| {
                tensors
                    .iter()
                    .find(|t| t.name.ends_with(".attn_q_norm.weight"))
                    .and_then(|t| t.dims_ggml.first().copied())
            })
            .unwrap_or(hidden_size / num_attention_heads.max(1));
        let num_key_value_heads = get_u_or_first_pos("attention.head_count_kv")
            .or_else(|| {
                tensors
                    .iter()
                    .find(|t| t.name.ends_with(".attn_k.weight"))
                    .and_then(|t| t.dims_ggml.get(1).copied())
                    .filter(|&k_out| head_dim > 0 && k_out.is_multiple_of(head_dim))
                    .map(|k_out| k_out / head_dim)
            })
            .unwrap_or(num_attention_heads);
        let intermediate_size = get_u_or_first_pos("feed_forward_length").unwrap_or(hidden_size * 4);
        let max_position_embeddings = get_u("context_length").unwrap_or(32_768);
        let rope_theta = get_f("rope.freq_base").unwrap_or(1_000_000.0);
        let rms_norm_eps = get_f("attention.layer_norm_rms_epsilon").unwrap_or(1e-6) as f32;
        let vocab_size = kv
            .get("tokenizer.ggml.tokens")
            .and_then(GgufValue::as_str_slice)
            .map(<[String]>::len)
            .or_else(|| {
                tensors
                    .iter()
                    .find(|t| t.name == "token_embd.weight")
                    .and_then(|t| t.dims_ggml.get(1).copied())
            })
            .ok_or_else(|| Error::Config("GGUF missing vocab_size".into()))?;

        let has_lm_head = tensors.iter().any(|t| t.name == "output.weight");
        let has_q_norm = tensors
            .iter()
            .any(|t| t.name.ends_with(".attn_q_norm.weight"));
        let has_q_bias = tensors.iter().any(|t| t.name.ends_with(".attn_q.bias"));
        let has_gdn = tensors
            .iter()
            .any(|t| t.name.ends_with(".ssm_conv1d.weight") || t.name.ends_with(".ssm_a"))
            || get_u("ssm.state_size").is_some();
        let has_qsa = tensors.iter().any(|t| {
            t.name.ends_with(".indexer.q_proj.weight")
                || t.name.ends_with(".attn_indexer_q.weight")
                || t.name.ends_with(".qsa_indexer_q.weight")
        }) || kv.contains_key(&format!("{arch_str}.attention.indexer.head_count"));
        let has_ple = tensors
            .iter()
            .any(|t| t.name == "per_layer_token_embd.weight" || t.name == "engram_embd.weight")
            || kv.contains_key(&format!("{arch_str}.ple.layers"));
        let has_mtp_tensors = all_tensors.iter().any(|t| {
            t.name.starts_with("mtp.")
                || t.name.starts_with("model.mtp.")
                || t.name.starts_with("nextn.")
                || t.name.contains(".nextn.")
        });

        let num_experts = get_u("expert_count")
            .or_else(|| {
                tensors
                    .iter()
                    .find(|t| {
                        t.name.ends_with(".ffn_gate_exps.weight")
                            || t.name.ends_with(".ffn_gate_up_exps.weight")
                            || t.name.ends_with(".ffn_down_exps.weight")
                    })
                    .and_then(|t| t.dims_ggml.get(2).copied())
            })
            .or_else(|| {
                tensors
                    .iter()
                    .find(|t| t.name.ends_with(".ffn_gate_inp.weight"))
                    .and_then(|t| t.dims_ggml.get(1).copied())
            })
            .unwrap_or(0);
        let top_k = get_u("expert_used_count").unwrap_or(if num_experts >= 64 {
            8
        } else if num_experts > 0 {
            2
        } else {
            0
        });
        let expert_inter = get_u_or_first_pos("expert_feed_forward_length")
            .or_else(|| {
                tensors
                    .iter()
                    .find(|t| t.name.ends_with(".ffn_gate_exps.weight"))
                    .and_then(|t| t.dims_ggml.get(1).copied())
            })
            .or_else(|| {
                tensors
                    .iter()
                    .find(|t| t.name.ends_with(".ffn_gate_up_exps.weight"))
                    .and_then(|t| t.dims_ggml.get(1).copied().map(|n| n / 2))
            })
            .or_else(|| {
                tensors
                    .iter()
                    .find(|t| t.name.ends_with(".ffn_down_exps.weight"))
                    .and_then(|t| t.dims_ggml.first().copied())
            })
            .unwrap_or(intermediate_size);
        let shared_inter = get_u("expert_shared_feed_forward_length")
            .filter(|&n| n > 0)
            .or_else(|| {
                tensors
                    .iter()
                    .find(|t| {
                        t.name.ends_with(".ffn_gate_shexp.weight")
                            || t.name.ends_with(".ffn_up_shexp.weight")
                    })
                    .and_then(|t| t.dims_ggml.get(1).copied())
            });

        let arch_lc = arch_str.to_ascii_lowercase();
        let arch = if arch_lc.starts_with("gemma") {
            QwenArch::Gemma4
        } else if arch_lc.contains("mistral") {
            QwenArch::Mistral3
        } else if arch_lc.starts_with("qwen4") || has_qsa || has_ple {
            QwenArch::Qwen4Exp
        } else if matches!(arch_lc.as_str(), "qwen35moe" | "qwen3_5_moe" | "qwen36moe" | "qwen3_6_moe" | "qwen3.6_moe")
            || (has_gdn && num_experts > 0)
        {
            QwenArch::Qwen35Moe
        } else if matches!(arch_lc.as_str(), "qwen35" | "qwen3_5" | "qwen36" | "qwen3_6" | "qwen3.6") || has_gdn {
            QwenArch::Qwen35
        } else if matches!(
            arch_lc.as_str(),
            "qwen3vl" | "qwen3_vl" | "qwen3-vl" | "qwen3vlmoe"
        ) || arch_lc.starts_with("qwen3vl")
            || arch_lc.starts_with("qwen3_vl")
        {
            QwenArch::Qwen3Vl
        } else if matches!(
            arch_lc.as_str(),
            "qwen2vl" | "qwen25vl" | "qwen2_vl" | "qwen2_5_vl"
        ) || arch_lc.starts_with("qwen2vl")
            || arch_lc.starts_with("qwen25vl")
        {
            QwenArch::Qwen25Vl
        } else {
            QwenArch::Qwen3
        };

        let output_gated = tensors
            .iter()
            .find(|t| t.name.ends_with(".attn_q.weight"))
            .map_or_else(
                || arch.uses_output_gated_attention(),
                |t| t.dims_ggml.get(1).copied() == Some(num_attention_heads * head_dim * 2),
            );

        let ssm_conv_k = get_u("ssm.conv_kernel")
            .or_else(|| {
                tensors
                    .iter()
                    .find(|t| t.name.ends_with(".ssm_conv1d.weight"))
                    .and_then(|t| t.dims_ggml.first().copied())
            })
            .unwrap_or(4);
        let ssm_state_size = get_u("ssm.state_size")
            .or_else(|| {
                tensors
                    .iter()
                    .find(|t| t.name.ends_with(".ssm_norm.weight"))
                    .and_then(|t| t.dims_ggml.first().copied())
            })
            .unwrap_or(128);
        let ssm_time_step_rank = get_u("ssm.time_step_rank")
            .or_else(|| {
                tensors
                    .iter()
                    .find(|t| t.name.ends_with(".ssm_a") || t.name.ends_with(".ssm_a.weight"))
                    .and_then(|t| t.dims_ggml.first().copied())
            })
            .unwrap_or(32);
        let ssm_inner_size = get_u("ssm.inner_size")
            .or_else(|| {
                tensors
                    .iter()
                    .find(|t| t.name.ends_with(".ssm_out.weight"))
                    .and_then(|t| t.dims_ggml.first().copied())
            })
            .unwrap_or(ssm_time_step_rank * ssm_state_size);
        let v_head_dim = ssm_inner_size / ssm_time_step_rank.max(1);
        let ssm_group_count = get_u("ssm.group_count")
            .or_else(|| {
                tensors
                    .iter()
                    .find(|t| t.name.ends_with(".ssm_conv1d.weight"))
                    .and_then(|t| t.dims_ggml.get(1).copied())
                    .and_then(|qkv_dim| qkv_dim.checked_sub(ssm_inner_size))
                    .filter(|&two_kd| ssm_state_size > 0 && two_kd.is_multiple_of(2 * ssm_state_size))
                    .map(|two_kd| two_kd / (2 * ssm_state_size))
            })
            .unwrap_or(16);
        let rotary_dim = get_u("rope.dimension_count")
            .unwrap_or(head_dim)
            .min(head_dim)
            .max(2)
            & !1;
        let full_attn_interval = get_u("full_attention_interval").unwrap_or(4).max(1);
        let compress_ratios = kv
            .get(&format!("{arch_str}.attention.compress_ratios"))
            .and_then(GgufValue::as_usize_vec);
        let mut compress_kpool: Option<usize> = None;
        if let Some(ref ratios) = compress_ratios {
            for &r in ratios {
                if r == 0 {
                    continue;
                }
                if let Some(prev) = compress_kpool
                    && prev != r
                {
                    return Err(Error::Config(format!(
                        "QSA layers must share one compress ratio, got {prev} and {r}"
                    )));
                }
                compress_kpool = Some(r);
            }
        }
        let indexer_top_k_tokens = get_u("attention.indexer.top_k");
        if let Some(kpool) = compress_kpool {
            if kpool == 1 {
                return Err(Error::Config(format!(
                    "QSA compress_ratio must be > 1, got {kpool}"
                )));
            }
            if let Some(top_k_tok) = indexer_top_k_tokens
                && (top_k_tok == 0 || !top_k_tok.is_multiple_of(kpool))
            {
                return Err(Error::Config(format!(
                    "QSA indexer.top_k={top_k_tok} must be positive and divisible by compress_ratio={kpool}"
                )));
            }
        }
        let qsa_pool_size = compress_kpool
            .or_else(|| get_u("qsa.pool_size"))
            .or_else(|| get_u("attention.qsa_pool_size"))
            .unwrap_or(16);
        let qsa_top_k_blocks = indexer_top_k_tokens
            .map(|tok| (tok / qsa_pool_size.max(1)).max(1))
            .or_else(|| get_u("qsa.top_k_blocks"))
            .or_else(|| get_u("attention.qsa_top_k_blocks"))
            .unwrap_or(4);
        let qsa_indexer_num_heads_kv = get_u("attention.indexer.head_count");
        let qsa_indexer_dim_kv = get_u("attention.indexer.key_length");

        // Hyper-Connections (`qwen4exp.cpp:47-55`): strictly validate when key is present;
        // infer from HC tensors if present; otherwise 1/0 for minimal metadata tests.
        let hc_count_key = format!("{arch_str}.hyper_connection.count");
        let hc_lr_key = format!("{arch_str}.hyper_connection.low_rank");
        let (hyper_connection_count, hyper_connection_low_rank) =
            if kv.contains_key(&hc_count_key) || kv.contains_key(&hc_lr_key) {
                let hc = get_u("hyper_connection.count").unwrap_or(0);
                let lr = get_u("hyper_connection.low_rank").unwrap_or(0);
                if hc <= 1 {
                    return Err(Error::Config(format!(
                        "{hc_count_key} must be greater than one, got {hc}"
                    )));
                }
                if lr == 0 {
                    return Err(Error::Config(format!(
                        "{hc_lr_key} must be greater than zero, got {lr}"
                    )));
                }
                (hc, lr)
            } else if arch == QwenArch::Qwen4Exp {
                let hc_inferred = tensors
                    .iter()
                    .find(|t| t.name.ends_with(".hc_attn_norm.weight") || t.name == "output_hc_norm.weight")
                    .and_then(|t| {
                        if t.dims_ggml.len() >= 2 {
                            t.dims_ggml.get(1).copied()
                        } else {
                            t.dims_ggml
                                .first()
                                .copied()
                                .filter(|&tot| hidden_size > 0 && tot.is_multiple_of(hidden_size))
                                .map(|tot| tot / hidden_size)
                        }
                    })
                    .unwrap_or(1);
                if hc_inferred > 1 {
                    let lr_inferred = tensors
                        .iter()
                        .find(|t| t.name.ends_with(".hc_attn_down.weight"))
                        .and_then(|t| t.dims_ggml.get(1).copied())
                        .or_else(|| {
                            tensors
                                .iter()
                                .find(|t| t.name.ends_with(".hc_attn_down_inject.weight"))
                                .and_then(|t| t.dims_ggml.get(1).copied())
                                .and_then(|tot| tot.checked_sub(hc_inferred))
                        })
                        .unwrap_or(0);
                    if lr_inferred == 0 {
                        return Err(Error::Config(format!(
                            "Qwen4Exp HC tensors found (hc={hc_inferred}) but hyper_connection.low_rank could not be inferred"
                        )));
                    }
                    (hc_inferred, lr_inferred)
                } else {
                    (1, 0)
                }
            } else {
                (1, 0)
            };

        let recurrent_layers_bool = kv
            .get(&format!("{arch_str}.attention.recurrent_layers"))
            .and_then(|v| {
                v.as_bool_slice()
                    .map(<[bool]>::to_vec)
                    .or_else(|| v.as_i32_slice().map(|a| a.iter().map(|&x| x != 0).collect()))
                    .or_else(|| v.as_u64_slice().map(|a| a.iter().map(|&x| x != 0).collect()))
            });
        let kv_heads_per_layer = kv.get(&format!("{arch_str}.attention.head_count_kv")).and_then(GgufValue::as_i32_slice);
        let ff_per_layer = kv.get(&format!("{arch_str}.feed_forward_length")).and_then(GgufValue::as_i32_slice);
        let swa_pattern = kv.get(&format!("{arch_str}.attention.sliding_window_pattern")).and_then(GgufValue::as_bool_slice);
        let sw_window = get_u("attention.sliding_window");
        let shared_kv_layers = get_u("attention.shared_kv_layers").unwrap_or(0).min(num_hidden_layers.saturating_sub(2));
        let first_shared = num_hidden_layers.saturating_sub(shared_kv_layers);
        let (head_dim_swa, swa_theta) = (get_u("attention.key_length_swa").unwrap_or(head_dim), get_f("rope.freq_base_swa").unwrap_or(10_000.0));
        let rotary_dim_swa = get_u("rope.dimension_count_swa").unwrap_or(head_dim_swa).min(head_dim_swa).max(2) & !1;
        let has_rope_freqs = tensors.iter().any(|t| t.name == "rope_freqs.weight");
        let has_blk_tensors = tensors.iter().any(|t| t.name.starts_with("blk."));

        let mut layer_attention = Vec::with_capacity(num_hidden_layers);
        let mut layer_ffn = Vec::with_capacity(num_hidden_layers);
        let (mut last_swa, mut last_full, mut detected_k_eq_v) = (None, None, false);
        for i in 0..num_hidden_layers {
            let is_gdn = if has_blk_tensors {
                tensors.iter().any(|t| t.name == format!("blk.{i}.ssm_conv1d.weight") || t.name == format!("blk.{i}.ssm_a") || t.name == format!("blk.{i}.ssm_a.weight"))
            } else if let Some(ref rec) = recurrent_layers_bool {
                rec.get(i).copied().unwrap_or(false)
            } else if let Some(arr) = kv_heads_per_layer {
                arr.get(i).copied() == Some(0)
            } else {
                has_gdn && (i + 1) % full_attn_interval != 0
            };
            let qsa_q_tensor = tensors.iter().find(|t| {
                t.name == format!("blk.{i}.indexer.q_proj.weight")
                    || t.name == format!("blk.{i}.attn_indexer_q.weight")
                    || t.name == format!("blk.{i}.qsa_indexer_q.weight")
            });
            let qsa_k_tensor = tensors.iter().find(|t| {
                t.name == format!("blk.{i}.indexer.k_proj.weight")
                    || t.name == format!("blk.{i}.attn_indexer_k.weight")
                    || t.name == format!("blk.{i}.qsa_indexer_k.weight")
            });
            let compress_is_qsa = compress_ratios
                .as_ref()
                .and_then(|r| r.get(i).copied())
                .is_some_and(|r| r > 0);
            let layer_kv_heads = kv_heads_per_layer.and_then(|a| a.get(i).copied()).filter(|&v| v > 0).map_or(num_key_value_heads, |v| v as usize);
            if is_gdn {
                layer_attention.push(LayerAttentionKind::GatedDeltaNet {
                    num_k_heads: ssm_group_count, num_v_heads: ssm_time_step_rank,
                    key_head_dim: ssm_state_size, value_head_dim: v_head_dim, conv_kernel_size: ssm_conv_k,
                });
            } else if qsa_q_tensor.is_some() || compress_is_qsa {
                let k_out = qsa_k_tensor.and_then(|t| t.dims_ggml.get(1).copied());
                let q_out = qsa_q_tensor.and_then(|t| t.dims_ggml.get(1).copied());
                let idx_dim = qsa_indexer_dim_kv
                    .or(k_out)
                    .or_else(|| {
                        q_out.map(|q| {
                            let h = qsa_indexer_num_heads_kv.unwrap_or(1).max(1);
                            (q / h).max(1)
                        })
                    })
                    .unwrap_or(head_dim);
                let idx_heads = qsa_indexer_num_heads_kv
                    .or_else(|| {
                        q_out
                            .filter(|&q| idx_dim > 0 && q.is_multiple_of(idx_dim))
                            .map(|q| (q / idx_dim).max(1))
                    })
                    .unwrap_or(1);
                layer_attention.push(LayerAttentionKind::QsaSparseAttention {
                    head_dim,
                    num_kv_heads: layer_kv_heads,
                    rope_theta,
                    rotary_dim,
                    indexer_num_heads: idx_heads,
                    indexer_dim: idx_dim,
                    pool_size: qsa_pool_size,
                    top_k_blocks: qsa_top_k_blocks,
                });
            } else if arch == QwenArch::Gemma4 {
                let is_swa = swa_pattern.and_then(|a| a.get(i).copied()).unwrap_or_else(|| sw_window.is_some() && (i + 1) % 6 != 0);
                let shared_src = if shared_kv_layers > 0 && i >= first_shared {
                    if is_swa { last_swa } else { last_full }
                } else {
                    if is_swa { last_swa = Some(i); } else { last_full = Some(i); }
                    None
                };
                if !is_swa && shared_src.is_none() && has_blk_tensors
                    && tensors.iter().any(|t| t.name == format!("blk.{i}.attn_k.weight"))
                    && !tensors.iter().any(|t| t.name == format!("blk.{i}.attn_v.weight"))
                {
                    detected_k_eq_v = true;
                }
                let (hd, sw, theta, rdim, prop) = if is_swa {
                    (head_dim_swa, sw_window, swa_theta, rotary_dim_swa, false)
                } else {
                    let r = if has_rope_freqs { (head_dim / 4).max(2).min(head_dim) & !1 } else { rotary_dim };
                    (head_dim, None, rope_theta, r, has_rope_freqs)
                };
                layer_attention.push(LayerAttentionKind::FullAttention {
                    head_dim: hd, num_kv_heads: layer_kv_heads, sliding_window: sw,
                    rope_theta: theta, rotary_dim: rdim, proportional_rope: prop, shared_kv_source_layer: shared_src,
                });
            } else {
                layer_attention.push(LayerAttentionKind::FullAttention {
                    head_dim, num_kv_heads: layer_kv_heads, sliding_window: sw_window,
                    rope_theta, rotary_dim, proportional_rope: false, shared_kv_source_layer: None,
                });
            }

            let layer_inter = ff_per_layer.and_then(|a| a.get(i).copied()).filter(|&v| v > 0).map_or(intermediate_size, |v| v as usize);
            let is_moe = num_experts > 0 && (!has_blk_tensors || tensors.iter().any(|t| {
                t.name == format!("blk.{i}.ffn_gate_exps.weight") || t.name == format!("blk.{i}.ffn_gate_up_exps.weight") || t.name == format!("blk.{i}.ffn_down_exps.weight")
            }));
            layer_ffn.push(if is_moe {
                LayerFfnKind::MoeSwiGlu {
                    num_experts, top_k: top_k.min(num_experts).max(1),
                    expert_intermediate_size: expert_inter, shared_expert_intermediate_size: shared_inter,
                }
            } else if arch == QwenArch::Gemma4 {
                LayerFfnKind::DenseGeGlu { intermediate_size: layer_inter }
            } else {
                LayerFfnKind::DenseSwiGlu { intermediate_size: layer_inter }
            });
        }

        let ple_layers_kv = kv
            .get(&format!("{arch_str}.ple.layers"))
            .and_then(GgufValue::as_usize_vec);
        let ple_tensor = tensors
            .iter()
            .find(|t| t.name == "per_layer_token_embd.weight" || t.name == "engram_embd.weight");
        let ple = if arch != QwenArch::Gemma4 && (ple_layers_kv.is_some() || ple_tensor.is_some()) {
            let layer_idx = if let Some(ref layers) = ple_layers_kv {
                if layers.len() != 1 {
                    return Err(Error::Config(format!(
                        "{arch_str}.ple.layers lists {} layers, but only one PLE layer is supported",
                        layers.len()
                    )));
                }
                let il = layers[0];
                if il >= num_hidden_layers {
                    return Err(Error::Config(format!(
                        "PLE layer {il} is out of range (num_hidden_layers={num_hidden_layers})"
                    )));
                }
                if !matches!(layer_attention[il], LayerAttentionKind::GatedDeltaNet { .. }) {
                    return Err(Error::Config(format!(
                        "PLE layer {il} is not a linear attention layer"
                    )));
                }
                il
            } else {
                tensors
                    .iter()
                    .find_map(|t| {
                        let rest = t.name.strip_prefix("blk.")?;
                        let (idx_s, suffix) = rest.split_once('.')?;
                        if matches!(
                            suffix,
                            "ple_conv1d.weight" | "ple_conv.weight" | "engram_conv.weight" | "ple_key.weight"
                        ) {
                            idx_s.parse::<usize>().ok()
                        } else {
                            None
                        }
                    })
                    .unwrap_or(0)
            };
            let embd_dim = get_u("embedding_length_per_layer_input")
                .or_else(|| ple_tensor.and_then(|t| t.dims_ggml.first().copied()))
                .ok_or_else(|| Error::Config(format!("GGUF missing {arch_str} PLE embd_dim")))?;
            let table_rows = ple_tensor
                .and_then(|t| t.dims_ggml.get(1).copied())
                .unwrap_or(0);
            let ngram_size = get_u("ple.ngram_size")
                .or_else(|| get_u("engram.ngram_size"))
                .or_else(|| get_u("per_layer_embd_ngram"))
                .unwrap_or(3);
            let heads_per_ngram_kv = get_u("ple.heads_per_ngram");
            let num_heads = heads_per_ngram_kv
                .map(|h| ngram_size.saturating_sub(1) * h)
                .or_else(|| get_u("ple.head_count"))
                .or_else(|| get_u("engram.head_count"))
                .or_else(|| get_u("per_layer_embd_heads"))
                .unwrap_or(4);
            let heads_per_ngram = heads_per_ngram_kv
                .unwrap_or_else(|| (num_heads / ngram_size.saturating_sub(1).max(1)).max(1));
            let conv_kernel_size = get_u("ple.conv_kernel")
                .or_else(|| get_u("engram.conv_kernel"))
                .or_else(|| {
                    tensors
                        .iter()
                        .find(|c| {
                            c.name.ends_with(".ple_conv1d.weight")
                                || c.name.ends_with(".ple_conv.weight")
                                || c.name.ends_with(".engram_conv.weight")
                        })
                        .and_then(|c| c.dims_ggml.first().copied())
                })
                .unwrap_or(4);
            let eos_token_id = get_u("ple.eos_token_id")
                .map(|v| v as u32)
                .or_else(|| {
                    kv.get("tokenizer.ggml.eos_token_id")
                        .and_then(GgufValue::as_u32)
                })
                .unwrap_or(151_645);
            let image_token_id = get_u("ple.image_token_id")
                .filter(|&v| v > 0)
                .map(|v| v as u32)
                .or_else(|| {
                    kv.get("tokenizer.ggml.image_token_id")
                        .and_then(GgufValue::as_u32)
                });
            let layer_multipliers = kv
                .get(&format!("{arch_str}.ple.layer_multipliers"))
                .and_then(GgufValue::as_u64_vec)
                .unwrap_or_default();
            let head_offsets = kv
                .get(&format!("{arch_str}.ple.head_offsets"))
                .and_then(GgufValue::as_u64_vec)
                .unwrap_or_default();
            let head_vocab_sizes = kv
                .get(&format!("{arch_str}.ple.head_vocab_sizes"))
                .and_then(GgufValue::as_u64_vec)
                .unwrap_or_default();
            if ple_layers_kv.is_some() {
                if layer_multipliers.len() < ngram_size {
                    return Err(Error::Config(format!(
                        "{arch_str}.ple.layer_multipliers has {} entries, need >= {ngram_size}",
                        layer_multipliers.len()
                    )));
                }
                if head_offsets.len() < num_heads || head_vocab_sizes.len() < num_heads {
                    return Err(Error::Config(format!(
                        "{arch_str}.ple.head_offsets/head_vocab_sizes too short for num_heads={num_heads}"
                    )));
                }
                for h in 0..num_heads {
                    let off = head_offsets[h];
                    let vs = head_vocab_sizes[h];
                    if vs == 0
                        || off > i32::MAX as u64
                        || vs > i32::MAX as u64
                        || off.saturating_add(vs) > i32::MAX as u64
                    {
                        return Err(Error::Config(format!(
                            "PLE head {h} range [{off}, +{vs}) does not fit i32 row index"
                        )));
                    }
                }
            }
            let inferred_table_rows = if table_rows > 0 {
                table_rows
            } else {
                head_offsets
                    .iter()
                    .zip(head_vocab_sizes.iter())
                    .map(|(&o, &v)| (o + v) as usize)
                    .max()
                    .unwrap_or(0)
            };
            Some(PleConfig {
                layer_idx,
                embd_dim,
                table_rows: inferred_table_rows,
                ngram_size,
                heads_per_ngram,
                num_heads,
                conv_kernel_size,
                eos_token_id,
                image_token_id,
                layer_multipliers: layer_multipliers.into_iter().take(ngram_size).collect(),
                head_offsets: head_offsets.into_iter().take(num_heads).map(|x| x as u32).collect(),
                head_vocab_sizes: head_vocab_sizes.into_iter().take(num_heads).map(|x| x as u32).collect(),
            })
        } else {
            None
        };

        let draft_width = get_u("mtp.draft_tokens");
        let mtp = if nextn > 0 || has_mtp_tensors || get_u("mtp.block_count").unwrap_or(0) > 0
            || draft_width.unwrap_or(0) > 0
        {
            // One NextN block can be applied repeatedly during a speculative step.
            let max_draft_tokens = draft_width.unwrap_or(3).clamp(1, 3);
            let mtp_indexer_dim = qsa_indexer_dim_kv
                .or_else(|| {
                    all_tensors
                        .iter()
                        .find(|t| {
                            t.name == format!("blk.{num_hidden_layers}.indexer.k_proj.weight")
                                || (t.name.contains("mtp") && t.name.contains("indexer_q"))
                        })
                        .and_then(|t| t.dims_ggml.get(1).copied())
                })
                .unwrap_or((head_dim / 2).max(4));
            Some(MtpConfig {
                max_draft_tokens,
                hidden_size: hidden_size * hyper_connection_count.max(1),
                head_dim,
                num_heads: num_attention_heads,
                num_kv_heads: num_key_value_heads,
                indexer_dim: mtp_indexer_dim,
                pool_size: qsa_pool_size.max(1),
                head_identity: format!("{arch_str}-mtp-gguf"),
            })
        } else {
            None
        };

        let mut cfg = Self::tiny_for_arch(arch);
        cfg.arch = arch;
        cfg.vocab_size = vocab_size;
        cfg.hidden_size = hidden_size;
        cfg.intermediate_size = intermediate_size;
        cfg.num_hidden_layers = num_hidden_layers;
        cfg.num_attention_heads = num_attention_heads;
        cfg.num_key_value_heads = num_key_value_heads;
        cfg.head_dim = head_dim;
        cfg.rms_norm_eps = rms_norm_eps;
        cfg.rope_theta = rope_theta;
        cfg.max_position_embeddings = max_position_embeddings;
        cfg.has_lm_head = has_lm_head;
        cfg.use_qkv_bias = has_q_bias;
        cfg.use_qk_norm = has_q_norm;
        cfg.use_v_norm = arch.uses_v_norm();
        cfg.attention_k_eq_v = detected_k_eq_v || kv.get(&format!("{arch_str}.attention.k_eq_v")).and_then(GgufValue::as_bool).unwrap_or(false);
        cfg.final_logit_softcapping = get_f("final_logit_softcapping").filter(|&v| v > 0.0).map(|v| v as f32);
        cfg.gemma4_ple_dim = (arch == QwenArch::Gemma4).then(|| get_u("embedding_length_per_layer_input").filter(|&v| v > 0)).flatten();
        cfg.gemma4_ple_vocab_size = None;
        cfg.rope_is_neox = !matches!(arch, QwenArch::Mistral3);
        cfg.attention_temperature_beta = get_f("attention.temperature_scale").filter(|&v| v != 0.0).map(|v| v as f32);
        cfg.attention_temperature_floor = get_f("attention.temperature_floor_scale").or_else(|| get_f("rope.scaling.original_context_length")).filter(|&v| v > 0.0).unwrap_or(730.0) as f32;
        cfg.output_gated_attention = output_gated;
        // Standard `llama.cpp` GGUF conversion bakes `+ 1.0` into zero-centered RMSNorm weights.
        cfg.zero_centered_rmsnorm = false;
        cfg.post_block_norms = matches!(arch, QwenArch::Gemma4)
            && tensors
                .iter()
                .any(|t| t.name.ends_with(".post_ffw_norm.weight"));
        cfg.gdn_chunk_size = 64;
        // Clear any `tiny_for_arch` default M-RoPE sections unless explicitly declared by this GGUF.
        cfg.mrope_layout = MropeLayout::None;
        cfg.mrope_section = [0, 0, 0];
        if let Some(sections) = kv
            .get(&format!("{arch_str}.rope.dimension_sections"))
            .and_then(GgufValue::as_i32_slice)
            && sections.len() >= 3
            && sections[..3].iter().any(|&v| v > 0)
        {
            cfg.mrope_section = [
                sections[0].max(0) as usize,
                sections[1].max(0) as usize,
                sections[2].max(0) as usize,
            ];
            cfg.mrope_layout = if matches!(
                arch,
                QwenArch::Qwen3Vl | QwenArch::Qwen35 | QwenArch::Qwen35Moe | QwenArch::Qwen4Exp
            ) {
                MropeLayout::Interleaved
            } else {
                MropeLayout::Contiguous
            };
        }
        cfg.layer_attention = layer_attention;
        cfg.layer_ffn = layer_ffn;
        cfg.ple = ple;
        cfg.mtp = mtp;
        cfg.vision = None;
        cfg.hyper_connection_count = hyper_connection_count;
        cfg.hyper_connection_low_rank = hyper_connection_low_rank;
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
                use_v_norm: false,
                attention_k_eq_v: false,
                use_qkv_bias: true,
                output_gated_attention: false,
                post_block_norms: false,
                scale_embeddings: false,
                has_lm_head: true,
                final_logit_softcapping: None,
                gemma4_ple_dim: None,
                gemma4_ple_vocab_size: None,
                rope_is_neox: true,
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
                hyper_connection_count: 1,
                hyper_connection_low_rank: 0,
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
                use_v_norm: false,
                attention_k_eq_v: false,
                use_qkv_bias: false,
                output_gated_attention: false,
                post_block_norms: false,
                scale_embeddings: false,
                has_lm_head: true,
                final_logit_softcapping: None,
                gemma4_ple_dim: None,
                gemma4_ple_vocab_size: None,
                rope_is_neox: true,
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
                hyper_connection_count: 1,
                hyper_connection_low_rank: 0,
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
                use_v_norm: false,
                attention_k_eq_v: false,
                use_qkv_bias: false,
                output_gated_attention: false,
                post_block_norms: false,
                scale_embeddings: false,
                has_lm_head: true,
                final_logit_softcapping: None,
                gemma4_ple_dim: None,
                gemma4_ple_vocab_size: None,
                rope_is_neox: true,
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
                hyper_connection_count: 1,
                hyper_connection_low_rank: 0,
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
                use_v_norm: false,
                attention_k_eq_v: false,
                use_qkv_bias: false,
                output_gated_attention: true,
                post_block_norms: false,
                scale_embeddings: false,
                has_lm_head: true,
                final_logit_softcapping: None,
                gemma4_ple_dim: None,
                gemma4_ple_vocab_size: None,
                rope_is_neox: true,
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
                hyper_connection_count: 1,
                hyper_connection_low_rank: 0,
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
                use_v_norm: false,
                attention_k_eq_v: false,
                use_qkv_bias: false,
                output_gated_attention: true,
                post_block_norms: false,
                scale_embeddings: false,
                has_lm_head: true,
                final_logit_softcapping: None,
                gemma4_ple_dim: None,
                gemma4_ple_vocab_size: None,
                rope_is_neox: true,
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
                hyper_connection_count: 1,
                hyper_connection_low_rank: 0,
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
                use_v_norm: false,
                attention_k_eq_v: false,
                use_qkv_bias: false,
                output_gated_attention: true,
                post_block_norms: false,
                scale_embeddings: false,
                has_lm_head: true,
                final_logit_softcapping: None,
                gemma4_ple_dim: None,
                gemma4_ple_vocab_size: None,
                rope_is_neox: true,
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
                        indexer_num_heads: 2,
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
                    layer_idx: 0,
                    ngram_size: 3,
                    heads_per_ngram: 1,
                    conv_kernel_size: 3,
                    num_heads: 2,
                    table_rows: 32,
                    embd_dim: 8,
                    eos_token_id: 2,
                    image_token_id: Some(60),
                    layer_multipliers: vec![1_000_000_007, 10_000_000_019, 35_184_372_088_777],
                    head_offsets: vec![0, 16],
                    head_vocab_sizes: vec![16, 16],
                }),
                mtp: Some(MtpConfig {
                    max_draft_tokens: 4,
                    hidden_size: 64,
                    head_dim: 16,
                    num_heads: 4,
                    num_kv_heads: 2,
                    indexer_dim: 8,
                    pool_size: 4,
                    head_identity: "qwen4exp-mtp-v1".into(),
                }),
                gdn_chunk_size: 4,
                hyper_connection_count: 4,
                hyper_connection_low_rank: 8,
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
                use_v_norm: false,
                attention_k_eq_v: false,
                use_qkv_bias: false,
                output_gated_attention: false,
                post_block_norms: false,
                scale_embeddings: false,
                has_lm_head: false,
                final_logit_softcapping: None,
                gemma4_ple_dim: None,
                gemma4_ple_vocab_size: None,
                rope_is_neox: true,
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
                hyper_connection_count: 1,
                hyper_connection_low_rank: 0,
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
                zero_centered_rmsnorm: false,
                use_qk_norm: true,
                use_v_norm: true,
                attention_k_eq_v: false,
                use_qkv_bias: false,
                output_gated_attention: false,
                post_block_norms: true,
                scale_embeddings: true,
                has_lm_head: false,
                final_logit_softcapping: None,
                gemma4_ple_dim: None,
                gemma4_ple_vocab_size: None,
                rope_is_neox: true,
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
                hyper_connection_count: 1,
                hyper_connection_low_rank: 0,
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

#[cfg(test)]
mod tests {
    use serde_json::json;
    use super::*;

    #[test]
    fn gemma4_and_mistral3_config_parity() {
        assert!(!QwenArch::Gemma4.uses_zero_centered_rmsnorm());
        assert!(QwenArch::Gemma4.uses_v_norm() && QwenArch::Qwen35.uses_zero_centered_rmsnorm());
        assert!(!QwenLmConfig::tiny_for_arch(QwenArch::Gemma4).zero_centered_rmsnorm);
        assert_eq!(QwenArch::from_hf_tag("gemma4_unified"), Some(QwenArch::Gemma4));
        let g4 = QwenLmConfig::from_hf_json(&json!({
            "model_type": "gemma4_unified",
            "text_config": {
                "vocab_size": 262144, "hidden_size": 1536, "num_hidden_layers": 2,
                "num_attention_heads": 8, "num_key_value_heads": 4, "num_global_key_value_heads": 2,
                "head_dim": 256, "global_head_dim": 512, "intermediate_size": 6144, "sliding_window": 512,
                "attention_k_eq_v": true, "final_logit_softcapping": 30.0, "hidden_size_per_layer_input": 256,
                "layer_types": ["sliding_attention", "full_attention"],
                "rope_parameters": { "full_attention": { "rope_theta": 1e6, "partial_rotary_factor": 0.25 }, "sliding_attention": { "rope_theta": 1e4 } }
            }
        })).unwrap();
        assert!(!g4.zero_centered_rmsnorm && g4.use_v_norm && g4.attention_k_eq_v && g4.rope_is_neox);
        assert_eq!((g4.final_logit_softcapping, g4.gemma4_ple_dim), (Some(30.0), Some(256)));

        let hf_m3 = QwenLmConfig::from_hf_json(&json!({
            "model_type": "mistral3",
            "text_config": { "vocab_size": 32768, "hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "intermediate_size": 128, "rope_parameters": { "rope_theta": 1e6, "llama_4_scaling_beta": 0.1 } }
        })).unwrap();
        assert!(hf_m3.rope_is_neox && hf_m3.attention_temperature_beta == Some(0.1));

        let kv = BTreeMap::from([
            ("general.architecture".into(), GgufValue::Str("mistral3".into())),
            ("mistral3.block_count".into(), GgufValue::U32(2)),
            ("mistral3.embedding_length".into(), GgufValue::U32(64)),
            ("mistral3.attention.head_count".into(), GgufValue::U32(4)),
            ("mistral3.attention.head_count_kv".into(), GgufValue::U32(2)),
            ("mistral3.attention.temperature_scale".into(), GgufValue::F32(0.1)),
        ]);
        let gguf_m3 = QwenLmConfig::from_gguf_kv(&kv, &[GgufTensorMeta { name: "token_embd.weight".into(), dims_ggml: vec![64, 128], ggml_type: 0, offset: 0 }]).unwrap();
        assert!(!gguf_m3.rope_is_neox && gguf_m3.attention_temperature_beta == Some(0.1));
    }
}
