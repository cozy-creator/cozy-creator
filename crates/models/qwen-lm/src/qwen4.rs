//! Qwen-4 (`qwen4exp`, e.g. `Qwen4-35B-A3B`) hybrid Hyper-Connections + Per-Layer Embeddings
//! (PLE) + Gated DeltaNet (`sigmoid(z)`) + QSA Sparse Attention + MoE + Sigmoid-Gated Shared
//! Expert + optional `ShiftedOwnKv` MTP draft (`cl-1454`).
//!
//! Direct port of `llama.cpp b13235` `src/models/qwen4exp.cpp` onto pure `strassen::prelude::*`:
//! - **Low-Rank Gated Hyper-Connections (`hc_count = 4`, `hc_lowrank = 256`)**:
//!   - Stream init: replicates token embedding across `hc` residual streams `[T, hc, d]`.
//!   - Pre-block mixer (`hc_attn`, `hc_ffn`): per-stream grouped RMSNorm -> flatten `[T, hc*d]` ->
//!     `down_inject` (or separate `down`+`inject`) * `1/hc` -> `silu(lo)` -> `up` ->
//!     `mean_s(xn * sigmoid(gate))`.
//!   - Post-block combine: `res_hc += block_out * (2 * sigmoid(inject))`.
//!   - Output HC head (`output_hc_{norm,down,up}`, no `inject`): replaces `output_norm`; MTP
//!     carry taps `res_hc [1, T, hc*d]` BEFORE `output_hc`, while TE layer taps expose
//!     `mean_s(res_hc) [1, T, d]`.
//! - **Host-Resident 64-Bit Prime PLE (`ple.layers`, zero GPU VRAM for the 14.08 GB `Q5_0` table)**:
//!   - Runs BEFORE `hc_attn` on each declared PLE layer with exact 64-bit unsigned prime hash,
//!     `ple_key`/`ple_value` projections, grouped RMSNorms (`ple_norm_{key,query,conv}`),
//!     `Ops::ple_gate_value`, rolling history (`keep = (conv_kernel - 1) * dilation`), and dilated
//!     depthwise `Conv1d` + `SiLU`.
//! - **Hybrid Attention Trunk**:
//!   - 30 GDN recurrent layers reusing `qwen3_5::gdn_body_with_gate(..., use_sigmoid_gate = true)`.
//!   - 10 QSA sparse attention layers (`indexer.{q,k}_proj`, `indexer.{q,k}_norm`, `qsa_blocks`,
//!     and `qwen3_5::gated_full_attn_with_select` with fast cuDNN dense shortcut for `sk <= (top_k_blocks + 1) * kpool - 1`).
//! - **MoE + Sigmoid-Gated Shared Expert** on every layer (`packed_experts` 3D `[E, out, in]` or
//!   per-expert fallback, `Q4_K` gate/up + `Q6_K` down, normalized softmax routing, plus separate
//!   `ffn_{gate,up,down}_shexp` scaled by `sigmoid(ffn_gate_inp_shexp(x))`).
//! - **Multimodal Vision Tower**: reuses `qwen3_vl::{vl_layout, vision_tower}` (`mmproj`).
//!
//! Strictly `#![forbid(unsafe_code)]` and depends only on `strassen::prelude::*` + `serde`.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use strassen::llm::prelude::*;
use strassen::prelude::*;

use crate::common::{
    default_conv_kernel, default_eps, default_full_attention_interval, default_mrope_11_11_10,
    default_rope_theta_10m, default_true, embed_3d, hf_text_obj, opt_bool, opt_f32, opt_u32,
    opt_u64_vec, opt_usize, opt_usize_vec, parse_hf_json_root, parse_max_position_embeddings,
    parse_mrope_sections, parse_mtp_draft_flag, parse_partial_rotary_dim, parse_rope_theta,
    parse_tie_word_embeddings, post_attn_norm_key, req_usize, resolve_lm_head_key, rms_norm_qwen,
    rope_is_interleaved, says_gguf_values, swiglu_named,
};
use crate::qwen3_5::{Qwen35Config, gdn_body_with_gate, gated_full_attn_with_select};

/// Exact Per-Layer Embedding (PLE) n-gram configuration (`qwen4exp.ple.*`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen4PleConfig {
    /// Zero-based trunk layer indices where PLE runs BEFORE `hc_attn` (e.g. `[1]` in GGUF).
    #[serde(default = "default_ple_layers")]
    pub layers: Vec<usize>,
    #[serde(default = "default_ple_ngram_size")]
    pub ngram_size: usize,
    #[serde(default = "default_ple_heads_per_ngram")]
    pub heads_per_ngram: usize,
    #[serde(default = "default_ple_embd_dim")]
    pub embd_dim: usize,
    #[serde(default = "default_ple_conv_kernel")]
    pub conv_kernel: usize,
    /// Causal convolution dilation (defaults to `ngram_size` = 3, giving `keep = 9`).
    #[serde(default)]
    pub dilation: Option<usize>,
    #[serde(default = "default_qwen4_eos_id")]
    pub eos_token_id: u32,
    #[serde(default)]
    pub image_token_id: Option<u32>,
    #[serde(default)]
    pub layer_multipliers: Vec<u64>,
    #[serde(default)]
    pub head_offsets: Vec<u64>,
    #[serde(default)]
    pub head_vocab_sizes: Vec<u64>,
}

impl Qwen4PleConfig {
    #[inline]
    pub fn effective_dilation(&self) -> usize {
        self.dilation.unwrap_or(self.ngram_size).max(1)
    }

    #[inline]
    pub fn num_heads(&self) -> usize {
        self.ngram_size.saturating_sub(1) * self.heads_per_ngram
    }

    #[inline]
    pub fn concat_dim(&self) -> usize {
        self.num_heads() * self.embd_dim
    }

    pub fn to_host_table_spec(self: &std::sync::Arc<Self>, dtype: DType) -> HostTableSpec {
        let payload: std::sync::Arc<dyn std::any::Any + Send + Sync> =
            std::sync::Arc::<Self>::clone(self);
        HostTableSpec {
            tag: "qwen4_ple".to_owned(),
            cols: self.concat_dim(),
            dtype,
            gather: gather_qwen4_ple_bytes,
            payload: Some(payload),
        }
    }

    pub fn validate(&self) -> AuthorResult<()> {
        let nh = self.num_heads();
        if self.ngram_size < 2 || self.heads_per_ngram == 0 || self.embd_dim == 0 || self.conv_kernel == 0
        {
            return Err(AuthorError::InvalidOp {
                op: "Qwen4PleConfig::validate".into(),
                detail: format!(
                    "invalid PLE geometry ngram={}, heads_per_ngram={}, embd_dim={}, conv_kernel={}",
                    self.ngram_size, self.heads_per_ngram, self.embd_dim, self.conv_kernel
                ),
            });
        }
        if self.layer_multipliers.len() < self.ngram_size
            || self.head_offsets.len() != nh
            || self.head_vocab_sizes.len() != nh
        {
            return Err(AuthorError::InvalidOp {
                op: "Qwen4PleConfig::validate".into(),
                detail: format!(
                    "PLE hash table mismatch: multipliers={} (need >={}), offsets={} (need {nh}), vocab_sizes={} (need {nh})",
                    self.layer_multipliers.len(),
                    self.ngram_size,
                    self.head_offsets.len(),
                    self.head_vocab_sizes.len()
                ),
            });
        }
        Ok(())
    }
}

/// QSA lightning-indexer sparse attention parameters (`qwen4exp.attention.indexer.*`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen4QsaConfig {
    #[serde(default = "default_qsa_heads")]
    pub indexer_heads: usize,
    #[serde(default = "default_qsa_dim")]
    pub indexer_dim: usize,
    #[serde(default = "default_qsa_kpool")]
    pub kpool: usize,
    /// Selected top-k token budget (e.g. `2048` -> `top_k_blocks = 2048 / 4 = 512`).
    #[serde(default = "default_qsa_top_k_tokens")]
    pub top_k_tokens: usize,
    #[serde(default = "default_qsa_rotary_dim")]
    pub rotary_dim: usize,
}

impl Default for Qwen4QsaConfig {
    fn default() -> Self {
        Self {
            indexer_heads: default_qsa_heads(),
            indexer_dim: default_qsa_dim(),
            kpool: default_qsa_kpool(),
            top_k_tokens: default_qsa_top_k_tokens(),
            rotary_dim: default_qsa_rotary_dim(),
        }
    }
}

impl Qwen4QsaConfig {
    #[inline]
    pub fn top_k_blocks(&self) -> usize {
        (self.top_k_tokens / self.kpool.max(1)).max(1)
    }

    #[inline]
    pub fn dense_prefix_threshold(&self) -> usize {
        (self.top_k_blocks() + 1)
            .saturating_mul(self.kpool.max(1))
            .saturating_sub(1)
    }
}

/// Validated Qwen-4 (`qwen4exp`) configuration (`SlotConfig`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Qwen4Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub trunk_layers: usize,
    #[serde(default = "default_full_attention_interval")]
    pub full_attention_interval: usize,
    #[serde(default)]
    pub layer_is_recurrent: Vec<bool>,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub partial_rotary_dim: usize,
    #[serde(default = "default_mrope_11_11_10")]
    pub mrope_sections: [i32; 4],
    #[serde(default = "default_rope_theta_10m")]
    pub rope_theta: f32,
    #[serde(default = "default_eps")]
    pub rms_norm_eps: f32,
    #[serde(default)]
    pub zero_centered_rmsnorm: bool,
    #[serde(default)]
    pub gdn_repeat_interleave: bool,
    #[serde(default = "default_conv_kernel")]
    pub conv_kernel: usize,
    pub delta_net_k_heads: usize,
    pub delta_net_v_heads: usize,
    pub delta_net_head_dim: usize,
    /// Hyper-Connection stream count (`hc = 4`, `0` or `1` disables HC).
    #[serde(default = "default_hc_count")]
    pub hc_count: usize,
    /// Hyper-Connection low-rank bottleneck dimension (`256`).
    #[serde(default = "default_hc_lowrank")]
    pub hc_lowrank: usize,
    /// Routed MoE expert count (`256`).
    pub num_experts: usize,
    /// Active routed experts per token (`8`).
    pub num_experts_per_tok: usize,
    /// Per-expert SwiGLU intermediate width (`512`).
    pub moe_intermediate_size: usize,
    /// Shared SwiGLU intermediate width (`512`; `0` disables shared expert).
    #[serde(default)]
    pub shared_expert_intermediate_size: usize,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    /// Optional Per-Layer Embedding (PLE) configuration.
    #[serde(default)]
    pub ple: Option<Qwen4PleConfig>,
    /// Optional QSA sparse attention indexer configuration (present on non-GDN layers when enabled).
    #[serde(default)]
    pub qsa: Option<Qwen4QsaConfig>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub has_mtp_draft: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_position_embeddings: Option<usize>,
    /// Optional bundled Qwen3-VL-compatible multimodal vision tower config (`mmproj`).
    #[serde(default)]
    pub vision: Option<crate::qwen3_vl::Qwen3VlVisionConfig>,
}

impl Qwen4Config {
    /// Parse a HuggingFace `config.json` (or GGUF-synthesized `qwen4exp` JSON) into a validated
    /// [`Qwen4Config`].
    pub fn from_hf_config_json(bytes: &[u8]) -> AuthorResult<Self> {
        const OP: &str = "qwen4::Qwen4Config::from_hf_config_json";
        let root = parse_hf_json_root(bytes, OP)?;
        let root_obj = root.as_object().expect("validated object");
        let text_obj = hf_text_obj(root_obj, false);

        let hidden_size = req_usize(text_obj, "hidden_size", OP)?;
        let heads = req_usize(text_obj, "num_attention_heads", OP)?;
        let head_dim = opt_usize(text_obj, "head_dim").unwrap_or(256);
        let trunk_layers = req_usize(text_obj, "num_hidden_layers", OP)?;
        let compress_ratios = opt_u64_vec(text_obj, "compress_ratios");
        let compress_kpool = compress_ratios
            .iter()
            .copied()
            .find(|&r| r > 0)
            .and_then(|r| usize::try_from(r).ok());
        let layer_is_recurrent: Vec<bool> = text_obj
            .get("layer_is_recurrent")
            .and_then(serde_json::Value::as_array)
            .filter(|a| !a.is_empty())
            .map(|arr| arr.iter().map(|v| v.as_bool() == Some(true)).collect())
            .or_else(|| {
                text_obj
                    .get("layer_types")
                    .and_then(serde_json::Value::as_array)
                    .filter(|a| !a.is_empty())
                    .map(|arr| {
                        arr.iter()
                            .map(|v| {
                                matches!(
                                    v.as_str(),
                                    Some("linear_attention" | "gated_delta_net" | "recurrent")
                                )
                            })
                            .collect()
                    })
            })
            .or_else(|| {
                (compress_ratios.len() >= trunk_layers && trunk_layers > 0).then(|| {
                    compress_ratios
                        .iter()
                        .take(trunk_layers)
                        .map(|&r| r == 0)
                        .collect()
                })
            })
            .unwrap_or_default();

        let gguf_values = says_gguf_values(root_obj);
        let delta_net_k_heads = opt_usize(text_obj, "linear_num_key_heads")
            .or_else(|| opt_usize(text_obj, "delta_net_k_heads"))
            .unwrap_or(heads);
        let moe_intermediate_size = opt_usize(text_obj, "moe_intermediate_size")
            .or_else(|| opt_usize(text_obj, "intermediate_size"))
            .unwrap_or(512);
        let has_non_null = |key: &str| text_obj.get(key).is_some_and(|v| !v.is_null());
        let opt_u32_or_first = |obj: &serde_json::Map<String, serde_json::Value>, key: &str| {
            opt_u32(obj, key).or_else(|| {
                obj.get(key)
                    .and_then(serde_json::Value::as_array)
                    .and_then(|arr| arr.iter().find_map(serde_json::Value::as_u64))
                    .map(|v| v as u32)
            })
        };

        // Parse optional PLE config (nested `"ple"` object or flat `ple_*` HF fields).
        let ple = if let Some(ple_obj) = text_obj
            .get("ple")
            .or_else(|| root_obj.get("ple"))
            .and_then(serde_json::Value::as_object)
        {
            let layer_multipliers = opt_u64_vec(ple_obj, "layer_multipliers");
            let head_offsets = opt_u64_vec(ple_obj, "head_offsets");
            (!layer_multipliers.is_empty() && !head_offsets.is_empty()).then(|| Qwen4PleConfig {
                layers: if ple_obj
                    .get("layers")
                    .and_then(serde_json::Value::as_array)
                    .is_none()
                {
                    default_ple_layers()
                } else {
                    opt_usize_vec(ple_obj, "layers")
                },
                ngram_size: opt_usize(ple_obj, "ngram_size").unwrap_or(default_ple_ngram_size()),
                heads_per_ngram: opt_usize(ple_obj, "heads_per_ngram")
                    .unwrap_or(default_ple_heads_per_ngram()),
                embd_dim: opt_usize(ple_obj, "embd_dim").unwrap_or(default_ple_embd_dim()),
                conv_kernel: opt_usize(ple_obj, "conv_kernel").unwrap_or(default_ple_conv_kernel()),
                dilation: opt_usize(ple_obj, "dilation"),
                eos_token_id: opt_u32_or_first(ple_obj, "eos_token_id")
                    .or_else(|| opt_u32_or_first(text_obj, "eos_token_id"))
                    .or_else(|| opt_u32_or_first(root_obj, "eos_token_id"))
                    .unwrap_or(default_qwen4_eos_id()),
                image_token_id: opt_u32(ple_obj, "image_token_id")
                    .or_else(|| opt_u32(text_obj, "image_token_id"))
                    .or_else(|| opt_u32(root_obj, "image_token_id")),
                layer_multipliers,
                head_offsets,
                head_vocab_sizes: opt_u64_vec(ple_obj, "head_vocab_sizes"),
            })
        } else if has_non_null("ple_layer_ids")
            || has_non_null("ple_ngram_size")
            || has_non_null("ple_layer_multipliers")
        {
            let layer_multipliers = opt_u64_vec(text_obj, "ple_layer_multipliers");
            let head_offsets = opt_u64_vec(text_obj, "ple_head_offsets");
            (!layer_multipliers.is_empty() && !head_offsets.is_empty()).then(|| Qwen4PleConfig {
                layers: if text_obj
                    .get("ple_layer_ids")
                    .and_then(serde_json::Value::as_array)
                    .is_none()
                {
                    default_ple_layers()
                } else {
                    opt_usize_vec(text_obj, "ple_layer_ids")
                },
                ngram_size: opt_usize(text_obj, "ple_ngram_size").unwrap_or(default_ple_ngram_size()),
                heads_per_ngram: opt_usize(text_obj, "ple_heads_per_ngram")
                    .unwrap_or(default_ple_heads_per_ngram()),
                embd_dim: opt_usize(text_obj, "ple_embd_dim").unwrap_or(default_ple_embd_dim()),
                conv_kernel: opt_usize(text_obj, "ple_conv_kernel")
                    .unwrap_or(default_ple_conv_kernel()),
                dilation: opt_usize(text_obj, "ple_dilation"),
                eos_token_id: opt_u32_or_first(text_obj, "ple_eos_token_id")
                    .or_else(|| opt_u32_or_first(text_obj, "eos_token_id"))
                    .or_else(|| opt_u32_or_first(root_obj, "eos_token_id"))
                    .unwrap_or(default_qwen4_eos_id()),
                image_token_id: opt_u32(text_obj, "ple_image_token_id")
                    .or_else(|| opt_u32(text_obj, "image_token_id"))
                    .or_else(|| opt_u32(root_obj, "image_token_id")),
                layer_multipliers,
                head_offsets,
                head_vocab_sizes: opt_u64_vec(text_obj, "ple_head_vocab_sizes"),
            })
        } else {
            None
        };

        // Parse optional QSA sparse indexer config.
        let qsa = if let Some(qsa_obj) = text_obj
            .get("qsa")
            .or_else(|| root_obj.get("qsa"))
            .and_then(serde_json::Value::as_object)
        {
            Some(Qwen4QsaConfig {
                indexer_heads: opt_usize(qsa_obj, "indexer_heads").unwrap_or(default_qsa_heads()),
                indexer_dim: opt_usize(qsa_obj, "indexer_dim").unwrap_or(default_qsa_dim()),
                kpool: opt_usize(qsa_obj, "kpool")
                    .or(compress_kpool)
                    .unwrap_or(default_qsa_kpool()),
                top_k_tokens: opt_usize(qsa_obj, "top_k_tokens")
                    .unwrap_or(default_qsa_top_k_tokens()),
                rotary_dim: opt_usize(qsa_obj, "rotary_dim").unwrap_or(default_qsa_rotary_dim()),
            })
        } else if compress_kpool.is_some()
            || has_non_null("qsa_kpool")
            || has_non_null("indexer_pool_size")
            || has_non_null("indexer_head_dim")
            || has_non_null("qsa_indexer_dim")
            || has_non_null("indexer_num_heads")
            || has_non_null("qsa_indexer_heads")
            || has_non_null("sparse_attention_top_k")
            || has_non_null("qsa_top_k_tokens")
            || has_non_null("indexer_rotary_dim")
            || has_non_null("qsa_rotary_dim")
        {
            Some(Qwen4QsaConfig {
                indexer_heads: opt_usize(text_obj, "indexer_num_heads")
                    .or_else(|| opt_usize(text_obj, "qsa_indexer_heads"))
                    .unwrap_or(default_qsa_heads()),
                indexer_dim: opt_usize(text_obj, "indexer_head_dim")
                    .or_else(|| opt_usize(text_obj, "qsa_indexer_dim"))
                    .unwrap_or(default_qsa_dim()),
                kpool: opt_usize(text_obj, "qsa_kpool")
                    .or_else(|| opt_usize(text_obj, "indexer_pool_size"))
                    .or(compress_kpool)
                    .unwrap_or(default_qsa_kpool()),
                top_k_tokens: opt_usize(text_obj, "sparse_attention_top_k")
                    .or_else(|| opt_usize(text_obj, "qsa_top_k_tokens"))
                    .unwrap_or(default_qsa_top_k_tokens()),
                rotary_dim: opt_usize(text_obj, "indexer_rotary_dim")
                    .or_else(|| opt_usize(text_obj, "qsa_rotary_dim"))
                    .unwrap_or(default_qsa_rotary_dim()),
            })
        } else {
            None
        };

        let cfg = Self {
            vocab_size: req_usize(text_obj, "vocab_size", OP)?,
            hidden_size,
            trunk_layers,
            full_attention_interval: opt_usize(text_obj, "full_attention_interval").unwrap_or(4),
            layer_is_recurrent,
            heads,
            kv_heads: opt_usize(text_obj, "num_key_value_heads").unwrap_or(heads),
            head_dim,
            partial_rotary_dim: parse_partial_rotary_dim(text_obj, head_dim),
            mrope_sections: parse_mrope_sections(text_obj, default_mrope_11_11_10()),
            rope_theta: parse_rope_theta(text_obj, root_obj, 10_000_000.0),
            rms_norm_eps: opt_f32(text_obj, "rms_norm_eps").unwrap_or(1e-6),
            zero_centered_rmsnorm: !gguf_values,
            gdn_repeat_interleave: !gguf_values,
            conv_kernel: opt_usize(text_obj, "linear_conv_kernel_dim")
                .or_else(|| opt_usize(text_obj, "conv_kernel"))
                .unwrap_or(4),
            delta_net_k_heads,
            delta_net_v_heads: opt_usize(text_obj, "linear_num_value_heads")
                .or_else(|| opt_usize(text_obj, "delta_net_v_heads"))
                .unwrap_or(delta_net_k_heads),
            delta_net_head_dim: opt_usize(text_obj, "linear_key_head_dim")
                .or_else(|| opt_usize(text_obj, "linear_value_head_dim"))
                .or_else(|| opt_usize(text_obj, "delta_net_head_dim"))
                .unwrap_or(128),
            hc_count: opt_usize(text_obj, "hc_count")
                .or_else(|| opt_usize(text_obj, "hyper_connection_count"))
                .or_else(|| opt_usize(text_obj, "num_residual_streams"))
                .unwrap_or(default_hc_count()),
            hc_lowrank: opt_usize(text_obj, "hc_lowrank")
                .or_else(|| opt_usize(text_obj, "hyper_connection_lowrank"))
                .or_else(|| opt_usize(text_obj, "hc_bottleneck_dim"))
                .unwrap_or(default_hc_lowrank()),
            num_experts: opt_usize(text_obj, "num_experts").unwrap_or(256),
            num_experts_per_tok: opt_usize(text_obj, "num_experts_per_tok").unwrap_or(8),
            moe_intermediate_size,
            shared_expert_intermediate_size: opt_usize(text_obj, "shared_expert_intermediate_size")
                .or_else(|| opt_usize(text_obj, "intermediate_size"))
                .unwrap_or(moe_intermediate_size),
            norm_topk_prob: opt_bool(text_obj, "norm_topk_prob").unwrap_or(true),
            ple,
            qsa,
            tie_word_embeddings: parse_tie_word_embeddings(text_obj, root_obj),
            has_mtp_draft: parse_mtp_draft_flag(text_obj, root_obj),
            max_position_embeddings: parse_max_position_embeddings(text_obj, root_obj),
            vision: crate::qwen3_vl::Qwen3VlVisionConfig::from_hf_root_json(root_obj, hidden_size)?,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate all structural invariants before recording.
    pub fn validate(&self) -> AuthorResult<()> {
        if self.vocab_size == 0
            || self.hidden_size == 0
            || self.trunk_layers == 0
            || self.heads == 0
            || self.kv_heads == 0
            || self.head_dim == 0
            || self.num_experts == 0
            || self.num_experts_per_tok == 0
            || self.num_experts_per_tok > self.num_experts
            || self.moe_intermediate_size == 0
        {
            return Err(AuthorError::InvalidOp {
                op: "Qwen4Config::validate".into(),
                detail: "all core Qwen4Config dimensions must be > 0 and top_k <= num_experts"
                    .into(),
            });
        }
        if !self.heads.is_multiple_of(self.kv_heads) {
            return Err(AuthorError::InvalidOp {
                op: "Qwen4Config::validate".into(),
                detail: format!(
                    "heads ({}) must be divisible by kv_heads ({})",
                    self.heads, self.kv_heads
                ),
            });
        }
        if self.hc_count > 1 && self.hc_lowrank == 0 {
            return Err(AuthorError::InvalidOp {
                op: "Qwen4Config::validate".into(),
                detail: "hc_lowrank must be > 0 when hc_count > 1".into(),
            });
        }
        if let Some(ref ple) = self.ple {
            ple.validate()?;
        }
        if let Some(ref qsa) = self.qsa
            && (qsa.indexer_heads == 0 || qsa.indexer_dim == 0 || qsa.kpool == 0)
        {
            return Err(AuthorError::InvalidOp {
                op: "Qwen4Config::validate".into(),
                detail: "QSA indexer_heads, indexer_dim, and kpool must be > 0".into(),
            });
        }
        if let Some(ref v) = self.vision {
            v.validate()?;
        }
        self.as_qwen35_attn_cfg().validate()
    }

    #[inline]
    pub fn has_hc(&self) -> bool {
        self.hc_count > 1
    }

    #[inline]
    pub fn is_recurrent(&self, layer: usize) -> bool {
        if let Some(&flag) = self.layer_is_recurrent.get(layer) {
            flag
        } else {
            !(layer + 1).is_multiple_of(self.full_attention_interval.max(1))
        }
    }

    #[inline]
    pub fn has_ple_at(&self, layer: usize) -> bool {
        self.ple
            .as_ref()
            .is_some_and(|p| p.layers.contains(&layer))
    }

    fn as_qwen35_attn_cfg(&self) -> Qwen35Config {
        Qwen35Config {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            trunk_layers: self.trunk_layers,
            full_attention_interval: self.full_attention_interval.max(1),
            layer_is_recurrent: self.layer_is_recurrent.clone(),
            heads: self.heads,
            kv_heads: self.kv_heads,
            head_dim: self.head_dim,
            partial_rotary_dim: self.partial_rotary_dim,
            mrope_sections: self.mrope_sections,
            rope_theta: self.rope_theta,
            intermediate_size: self.moe_intermediate_size.max(1),
            rms_norm_eps: self.rms_norm_eps,
            zero_centered_rmsnorm: self.zero_centered_rmsnorm,
            gdn_repeat_interleave: self.gdn_repeat_interleave,
            conv_kernel: self.conv_kernel,
            delta_net_k_heads: self.delta_net_k_heads,
            delta_net_v_heads: self.delta_net_v_heads,
            delta_net_head_dim: self.delta_net_head_dim,
            tie_word_embeddings: self.tie_word_embeddings,
            has_mtp_draft: self.has_mtp_draft,
            nextn: None,
            max_position_embeddings: self.max_position_embeddings,
            vision: None,
        }
    }
}

// ============================================================================
// Pure Author Building Blocks (Grouped RMSNorm, HC, PLE, QSA, MoE + Shared)
// ============================================================================

/// RMSNorm over `[T, hc, d]` whose weight has a part for each of the `hc` streams.
fn stream_norm<'g>(o: &Ops<'g>, name: &str, x: Value<'g>, hc: usize, c: &Qwen4Config) -> AuthorResult<Value<'g>> {
    let shape = [hc * c.hidden_size];
    o.rms_norm_with_weight(name, &format!("{name}.weight"), &shape, x, c.rms_norm_eps, c.zero_centered_rmsnorm)
}

/// Initialize `hc` identical residual streams `[T, hc, d]` from `[1, T, d]`.
fn hc_init_streams<'g>(
    o: &Ops<'g>,
    emb_1td: Value<'g>,
    seq_len: usize,
    hc: usize,
    d: usize,
) -> AuthorResult<Value<'g>> {
    let one = o.reshape(emb_1td, [seq_len, 1, d])?;
    o.expand(one, &[seq_len, hc, d])
}

/// Mean across the `hc` residual streams `[T, hc, d]` -> `[1, T, d]` (for TE layer taps).
fn hc_stream_mean<'g>(
    o: &Ops<'g>,
    res_hc: Value<'g>,
    seq_len: usize,
    hc: usize,
    d: usize,
) -> AuthorResult<Value<'g>> {
    let mut acc = o.reshape(o.slice(res_hc, 1, 0, 1)?, [seq_len, d])?;
    for s in 1..hc {
        let sl = o.reshape(o.slice(res_hc, 1, s, 1)?, [seq_len, d])?;
        acc = o.add(acc, sl)?;
    }
    let avg = if hc > 1 {
        o.scale(acc, 1.0_f32 / (hc as f32))?
    } else {
        acc
    };
    o.reshape(avg, [1, seq_len, d])
}

/// Low-rank gated Hyper-Connection mixer (`qwen4exp.cpp:360-427`), optionally returning `raw_inject`.
fn hc_mix_core<'g>(
    o: &Ops<'g>,
    prefix: &str,
    res_hc: Value<'g>,
    seq_len: usize,
    hc: usize,
    c: &Qwen4Config,
    with_inject: bool,
) -> AuthorResult<(Value<'g>, Option<Value<'g>>)> {
    let d = c.hidden_size;
    let inv_hc = 1.0_f32 / (hc as f32);
    let hc_dim = hc * d;
    let xn = stream_norm(o, &format!("{prefix}_norm"), res_hc, hc, c)?;
    let xn_2d = o.reshape(xn, [seq_len, hc_dim])?;
    let di_key = format!("{prefix}_down_inject");
    let (lo, raw_inject) = if with_inject && o.has_weight(&format!("{di_key}.weight")) {
        let lo_inj = o.scale(o.linear(&di_key, xn_2d, c.hc_lowrank + hc)?, inv_hc)?;
        let lo = o.slice(lo_inj, 1, 0, c.hc_lowrank)?;
        let inj = o.slice(lo_inj, 1, c.hc_lowrank, hc)?;
        (lo, Some(inj))
    } else {
        let lo = o.scale(o.linear(&format!("{prefix}_down"), xn_2d, c.hc_lowrank)?, inv_hc)?;
        let inj = if with_inject {
            Some(o.scale(o.linear(&format!("{prefix}_inject"), xn_2d, hc)?, inv_hc)?)
        } else {
            None
        };
        (lo, inj)
    };
    let gate_2d = o.linear(&format!("{prefix}_up"), o.silu(lo)?, hc_dim)?;
    let gate = o.reshape(gate_2d, [seq_len, hc, d])?;
    let mixed = o.gated_stream_sum(xn, gate, inv_hc)?;
    Ok((o.reshape(mixed, [1, seq_len, d])?, raw_inject))
}

/// Low-rank gated Hyper-Connection pre-block mixer returning `(mixed: [1, T, d], raw_inject: [T, hc])`.
fn hc_mix<'g>(
    o: &Ops<'g>,
    prefix: &str,
    res_hc: Value<'g>,
    seq_len: usize,
    hc: usize,
    c: &Qwen4Config,
) -> AuthorResult<(Value<'g>, Value<'g>)> {
    let (mixed, inj) = hc_mix_core(o, prefix, res_hc, seq_len, hc, c, true)?;
    Ok((mixed, inj.expect("with_inject = true")))
}

/// Low-rank Hyper-Connection post-block combine:
/// `res_hc[t, s, c] += block_out[0, t, c] * (2 * sigmoid(raw_inject[t, s]))`.
fn hc_combine<'g>(
    o: &Ops<'g>,
    res_hc: Value<'g>,
    block_out_1td: Value<'g>,
    raw_inject: Value<'g>,
    seq_len: usize,
    d: usize,
) -> AuthorResult<Value<'g>> {
    let block_out = o.reshape(block_out_1td, [seq_len, d])?;
    o.gated_stream_add(res_hc, block_out, raw_inject, 2.0_f32)
}

/// Final Hyper-Connection head mixer (`output_hc_{norm,down,up}`, no `inject`).
fn hc_head_mix<'g>(
    o: &Ops<'g>,
    prefix: &str,
    res_hc: Value<'g>,
    seq_len: usize,
    hc: usize,
    c: &Qwen4Config,
) -> AuthorResult<Value<'g>> {
    Ok(hc_mix_core(o, prefix, res_hc, seq_len, hc, c, false)?.0)
}

/// Exact 64-bit unsigned prime-multiplier n-gram hash matching upstream `llama.cpp`
/// `qwen4exp.cpp:1465-1492`: current EOS does NOT erase own context, while any earlier EOS
/// or missing predecessor cuts all older slots to `eos_token_id`.
pub fn ple_ngram_hash_exact_u64(
    window: &[u32],
    ngram_size: usize,
    heads_per_ngram: usize,
    eos_token_id: u32,
    layer_multipliers: &[u64],
    head_offsets: &[u64],
    head_vocab_sizes: &[u64],
) -> Vec<usize> {
    let n_heads = ngram_size.saturating_sub(1) * heads_per_ngram;
    if n_heads == 0
        || window.is_empty()
        || layer_multipliers.len() < ngram_size
        || head_offsets.len() < n_heads
        || head_vocab_sizes.len() < n_heads
    {
        return vec![0; n_heads];
    }
    let mut ctx = vec![eos_token_id; ngram_size];
    ctx[0] = *window.last().expect("window non-empty");
    let mut cut = false;
    for s in 1..ngram_size {
        if !cut {
            if s >= window.len() {
                cut = true;
            } else {
                let t = window[window.len() - 1 - s];
                if t == eos_token_id {
                    cut = true;
                } else {
                    ctx[s] = t;
                }
            }
        }
        if cut {
            ctx[s] = eos_token_id;
        }
    }
    let mut out = vec![0usize; n_heads];
    for n in 2..=ngram_size {
        let mut mixed = u64::from(ctx[0]).wrapping_mul(layer_multipliers[0]);
        for j in 1..n {
            mixed ^= u64::from(ctx[j]).wrapping_mul(layer_multipliers[j]);
        }
        let base = (n - 2) * heads_per_ngram;
        for g in 0..heads_per_ngram {
            let h_i = base + g;
            let vocab = head_vocab_sizes[h_i].max(1);
            out[h_i] = (mixed % vocab + head_offsets[h_i]) as usize;
        }
    }
    out
}

/// Host-resident Qwen4 PLE n-gram table gather (0 B GPU VRAM): computes exact 64-bit prime n-gram
/// row indices over `history_ids[..cursor] ++ token_ids` and reads only those rows, times the table's
/// scale, as `[seq_len, n_heads * embd_dim]` of `ctx.dtype` (compatible with `FastGraphInput::Host`
/// CUDA-graph replay).
fn gather_qwen4_ple_bytes(ctx: &HostTableCtx<'_>) -> AuthorResult<Vec<u8>> {
    let ple = ctx.payload.and_then(|p| p.downcast_ref::<Qwen4PleConfig>()).ok_or_else(|| AuthorError::InvalidOp {
        op: "qwen4::gather_ple_bytes".into(),
        detail: format!("slot '{}' has no 'ple' config attached", ctx.role),
    })?;
    let seq_len = ctx.token_ids.len();
    let n_heads = ple.num_heads();
    let tail_keep = ple.ngram_size.saturating_sub(1);
    let prefix_len = ctx.cursor.min(ctx.history_ids.len());
    let tail_start = prefix_len.saturating_sub(tail_keep);
    // Match `llama.cpp` `qwen4exp.cpp:117-119, 1648-1655`: every image/video media embedding
    // position hashes as `img_tok = ple_image_token_id != 0 ? ple_image_token_id : ple_eos`.
    let img_tok = ple
        .image_token_id
        .filter(|&id| id != 0)
        .unwrap_or(ple.eos_token_id);
    let mut scratch = Vec::with_capacity((prefix_len - tail_start) + seq_len);
    for (offset, &tok) in ctx.history_ids[tail_start..prefix_len].iter().enumerate() {
        let is_media = ctx.history_kinds.get(tail_start + offset) == Some(&TokenKind::Vision);
        scratch.push(if is_media { img_tok } else { tok });
    }
    let mut flat_rows: Vec<usize> = Vec::with_capacity(seq_len * n_heads);
    for (idx, &tok) in ctx.token_ids.iter().enumerate() {
        let eff_tok = if idx < ctx.valid_rows {
            if ctx.token_kinds.get(idx) == Some(&TokenKind::Vision) {
                img_tok
            } else {
                tok
            }
        } else {
            ple.eos_token_id
        };
        scratch.push(eff_tok);
        let rows = ple_ngram_hash_exact_u64(
            &scratch,
            ple.ngram_size,
            ple.heads_per_ngram,
            ple.eos_token_id,
            &ple.layer_multipliers,
            &ple.head_offsets,
            &ple.head_vocab_sizes,
        );
        flat_rows.extend_from_slice(&rows);
    }
    let scale = ctx.resolver.load_weight_scalar_f32(ctx.role, "per_layer_token_embd.scale")?;
    let mut rows = ctx.resolver.load_weight_rows(
        ctx.role,
        "per_layer_token_embd.weight",
        &flat_rows,
        ple.embd_dim,
        scale.unwrap_or(1.0),
        ctx.dtype,
    )?;
    rows[ctx.valid_rows.min(ctx.token_ids.len()) * ple.concat_dim() * ctx.dtype.byte_size()..].fill(0);
    Ok(rows)
}

/// Input operands and geometry for Qwen4Exp QSA sparse lightning-indexer mask builder.
#[derive(Debug, Clone, Copy)]
struct QsaSpec<'g> {
    idx_q: Value<'g>,
    idx_k_raw: Value<'g>,
    pos_ids: Value<'g>,
    k_norm_weight: &'g str,
    n_idx_heads: usize,
    idx_dim: usize,
    kpool: usize,
    top_k_blocks: usize,
    rope_dim: usize,
    rope_interleaved: bool,
    rope_theta: f32,
    mrope_sections: [i32; 4],
    eps: f32,
    zero_centered_k_norm: bool,
}

/// Qwen4Exp QSA sparse lightning-indexer cache update + compact `[seq_q, top_k_blocks + 2]` `I32`
/// block-index wrapper built on Strassen's generic [`Kv::declare_in_place_rows`] and
/// [`Kv::step_cursor`] primitives.
fn qsa_blocks<'g>(
    ops: &Ops<'g>,
    kv: &mut Kv<'g>,
    layer: usize,
    spec: &QsaSpec<'g>,
) -> AuthorResult<Value<'g>> {
    if spec.kpool == 0 || spec.idx_dim == 0 || spec.n_idx_heads == 0 || spec.top_k_blocks == 0 {
        return Err(AuthorError::InvalidShape {
            op: "qwen4::qsa_blocks".into(),
            detail: format!(
                "layer {layer} invalid QSA dims heads={}, idx_dim={}, kpool={}, top_k_blocks={}",
                spec.n_idx_heads, spec.idx_dim, spec.kpool, spec.top_k_blocks
            ),
        });
    }
    let cursor = kv.step_cursor();
    if cursor.stateless {
        let (blocks, _) = ops.qsa_index_blocks(
            "qsa_blocks",
            spec.idx_q,
            spec.idx_k_raw,
            spec.pos_ids,
            None,
            cursor.valid_q_len,
            None,
            None,
            None,
            spec.k_norm_weight,
            spec.n_idx_heads,
            spec.idx_dim,
            spec.kpool,
            spec.top_k_blocks,
            spec.rope_dim,
            spec.rope_interleaved,
            spec.rope_theta,
            spec.mrope_sections,
            spec.eps,
            spec.zero_centered_k_norm,
            false,
        )?;
        Ok(blocks)
    } else {
        let max_pools = (cursor.kv_cap / spec.kpool).max(1);
        let rows = |n| TensorDesc::contiguous(vec![n, spec.idx_dim], DType::F32);
        let kc_in = kv.declare_in_place_rows(layer, "qsa_keys", 1, rows(cursor.kv_cap))?;
        let pk_in = kv.declare_in_place_rows(layer, "qsa_pools", spec.kpool, rows(max_pools))?;
        let pl = cursor.prefix_len.ok_or_else(|| AuthorError::InvalidOp {
            op: "qwen4::qsa_blocks".into(),
            detail: "stateful recording has no prefix_len scalar".into(),
        })?;
        let (blocks, updated) = ops.qsa_index_blocks(
            "qsa_blocks",
            spec.idx_q,
            spec.idx_k_raw,
            spec.pos_ids,
            Some(pl),
            cursor.valid_q_len,
            Some(kc_in),
            Some(pk_in),
            cursor.scatter_pos,
            spec.k_norm_weight,
            spec.n_idx_heads,
            spec.idx_dim,
            spec.kpool,
            spec.top_k_blocks,
            spec.rope_dim,
            spec.rope_interleaved,
            spec.rope_theta,
            spec.mrope_sections,
            spec.eps,
            spec.zero_centered_k_norm,
            cursor.scatter_into_prefix,
        )?;
        if let Some((keys, pools)) = updated.filter(|_| !cursor.scatter_into_prefix) {
            kv.commit_in_place_rows(ops, layer, "qsa_keys", keys)?;
            kv.commit_in_place_rows(ops, layer, "qsa_pools", pools)?;
        }
        Ok(blocks)
    }
}

/// Faithful Qwen4Exp PLE block (`qwen4exp.cpp:1505-1647`), running BEFORE `hc_attn`:
/// 1. Host-resident n-gram lookup `t.host_table(&spec)` (`[T, 2048]`, 0 B VRAM).
/// 2. `ple_key` -> grouped `ple_norm_key`, grouped `ple_norm_query` on `res_hc`, `ple_value`.
/// 3. `ple_gate_value(key, query, value)` -> `gated [T, hc, d]`.
/// 4. Grouped `ple_norm_conv` -> `kv.history(layer, "ple", keep)` -> dilated depthwise `Conv1d` + `SiLU`.
/// 5. `res_hc += gated + conv_out`.
#[allow(clippy::too_many_arguments)]
fn ple_block<'g>(
    b: &Ops<'g>,
    t: &Toks<'g>,
    kv: &mut Kv<'g>,
    layer: usize,
    res_hc: Value<'g>,
    seq_len: usize,
    c: &Qwen4Config,
    ple: &std::sync::Arc<Qwen4PleConfig>,
) -> AuthorResult<Value<'g>> {
    let hc = c.hc_count.max(1);
    let d = c.hidden_size;
    let hc_dim = hc * d;
    let dt = b.dtype(res_hc)?;

    let ple_emb = t.host_table(&ple.to_host_table_spec(dt))?;
    let key_raw = b.reshape(b.linear("ple_key", ple_emb, hc_dim)?, [seq_len, hc, d])?;
    let value = b.linear("ple_value", ple_emb, d)?;

    let key = stream_norm(b, "ple_norm_key", key_raw, hc, c)?;
    let query = stream_norm(b, "ple_norm_query", res_hc, hc, c)?;
    let gated = b.ple_gate_value(key, query, value)?;
    let normed = stream_norm(b, "ple_norm_conv", gated, hc, c)?;
    let normed_2d = b.reshape(normed, [seq_len, hc_dim])?;

    let dilation = ple.effective_dilation();
    let keep = ple.conv_kernel.saturating_sub(1) * dilation;
    let hist = kv.history(b, layer, "ple", normed_2d, keep)?;
    let total_t = keep + seq_len;

    let hist_f32 = if dt != DType::F32 {
        b.cast(hist, DType::F32)?
    } else {
        hist
    };
    let hist_ncl = b.permute(b.reshape(hist_f32, [1, total_t, hc_dim])?, &[0, 2, 1])?;
    let conv_f32 = b.conv1d(
        "ple_conv1d",
        hist_ncl,
        hc_dim,
        ple.conv_kernel,
        1,
        0,
        0,
        dilation,
        hc_dim,
        0,
        BiasMode::None,
    )?;
    let conv_act_f32 = b.silu(b.permute(conv_f32, &[0, 2, 1])?)?;
    let conv_act = if dt != DType::F32 {
        b.cast(conv_act_f32, dt)?
    } else {
        conv_act_f32
    };
    let conv_out = b.reshape(conv_act, [seq_len, hc, d])?;
    b.add(res_hc, b.add(gated, conv_out)?)
}

fn has_block_ple_weights(b: &Ops<'_>) -> bool {
    b.has_weight("ple_key.weight")
        || b.has_weight("ple_value.weight")
        || b.has_weight("ple_norm_key.weight")
        || b.has_weight("ple_norm_query.weight")
        || b.has_weight("ple_norm_conv.weight")
        || b.has_weight("ple_conv1d.weight")
}

fn has_block_indexer_weights(b: &Ops<'_>) -> bool {
    b.has_weight("indexer.q_proj.weight")
        || b.has_weight("indexer.k_proj.weight")
        || b.has_weight("indexer.q_norm.weight")
        || b.has_weight("indexer.k_norm.weight")
}

/// Qwen4Exp QSA sparse attention body (`qwen4exp.cpp:895-1214`): computes indexer Q/K + compact
/// `[seq_q, top_k_blocks + 2]` `I32` block indices via [`qsa_blocks`], then runs output-gated
/// block-skipping sparse attention via `qwen3_5::gated_full_attn_with_select` (using cuDNN dense
/// causal fast-path on prefill when `sk <= (top_k_blocks + 1) * kpool - 1`).
#[allow(clippy::too_many_arguments)]
fn qsa_attn<'g>(
    b: &Ops<'g>,
    kv_layer: usize,
    n: Value<'g>,
    p: &Pos<'g>,
    kv: &mut Kv<'g>,
    c: &Qwen4Config,
    attn_cfg: &Qwen35Config,
) -> AuthorResult<Value<'g>> {
    let has_indexer = has_block_indexer_weights(b);
    let Some(ref qsa) = c.qsa else {
        if has_indexer {
            return Err(AuthorError::InvalidOp {
                op: "qwen4::qsa_attn".into(),
                detail: format!(
                    "layer {kv_layer} has QSA indexer weights (indexer.*), \
                     but Qwen4Config.qsa is not declared"
                ),
            });
        }
        return gated_full_attn_with_select(b, kv_layer, n, p, kv, attn_cfg, None, 0, 0);
    };
    if !has_indexer {
        return gated_full_attn_with_select(b, kv_layer, n, p, kv, attn_cfg, None, 0, 0);
    }
    if !b.has_weight("indexer.q_proj.weight") || !b.has_weight("indexer.k_proj.weight") {
        return Err(AuthorError::InvalidOp {
            op: "qwen4::qsa_attn".into(),
            detail: format!(
                "layer {kv_layer} has partial QSA indexer weights (q_proj={}, k_proj={}); \
                 both indexer.q_proj.weight and indexer.k_proj.weight are required",
                b.has_weight("indexer.q_proj.weight"),
                b.has_weight("indexer.k_proj.weight"),
            ),
        });
    }

    let n_shape = b.shape(n)?;
    let seq_len = if n_shape.len() == 3 {
        n_shape[1]
    } else {
        n_shape[0]
    };
    let iq_raw = b.reshape(
        b.linear("indexer.q_proj", n, qsa.indexer_heads * qsa.indexer_dim)?,
        [1, seq_len, qsa.indexer_heads, qsa.indexer_dim],
    )?;
    let iq_norm = rms_norm_qwen(
        b,
        "indexer.q_norm",
        iq_raw,
        c.rms_norm_eps,
        c.zero_centered_rmsnorm,
    )?;
    let rope_interleaved = rope_is_interleaved(b, p)?;
    let iq_rot = if qsa.rotary_dim >= 2 {
        b.rope_pos_sections(
            iq_norm,
            p.ids(),
            qsa.rotary_dim,
            rope_interleaved,
            c.rope_theta,
            c.mrope_sections,
        )?
    } else {
        iq_norm
    };
    let ik_raw = b.reshape(
        b.linear("indexer.k_proj", n, qsa.indexer_dim)?,
        [seq_len, qsa.indexer_dim],
    )?;
    let select_blocks = qsa_blocks(
        b,
        kv,
        kv_layer,
        &QsaSpec {
            idx_q: iq_rot,
            idx_k_raw: ik_raw,
            pos_ids: p.ids(),
            k_norm_weight: "indexer.k_norm.weight",
            n_idx_heads: qsa.indexer_heads,
            idx_dim: qsa.indexer_dim,
            kpool: qsa.kpool,
            top_k_blocks: qsa.top_k_blocks(),
            rope_dim: qsa.rotary_dim,
            rope_interleaved,
            rope_theta: c.rope_theta,
            mrope_sections: c.mrope_sections,
            eps: c.rms_norm_eps,
            zero_centered_k_norm: c.zero_centered_rmsnorm,
        },
    )?;
    gated_full_attn_with_select(
        b,
        kv_layer,
        n,
        p,
        kv,
        attn_cfg,
        Some(select_blocks),
        qsa.kpool,
        qsa.dense_prefix_threshold(),
    )
}

/// MoE routed experts (packed 3D `[E, out, in]` or per-expert fallback) + optional sigmoid-gated
/// shared SwiGLU expert (`ffn_{gate,up,down}_shexp` * `sigmoid(ffn_gate_inp_shexp(x))`).
fn moe_ffn<'g>(b: &Ops<'g>, x: Value<'g>, c: &Qwen4Config) -> AuthorResult<Value<'g>> {
    let x_shape = b.shape(x)?;
    let packed = b.has_weight("ffn_up_exps.weight");
    let (gate_proj, up_proj, down_proj) = if packed {
        ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")
    } else {
        ("ffn_gate", "ffn_up", "ffn_down")
    };
    let routed = b.moe(
        "",
        x,
        &Moe {
            experts: c.num_experts,
            top_k: c.num_experts_per_tok,
            shared: 0,
            hidden: c.moe_intermediate_size,
            act: FfnAct::SwiGlu,
            router: Router {
                dtype: DType::F32,
                score: RouterScore::Softmax,
                renorm: c.norm_topk_prob,
                combine: DType::F32,
            },
            keys: MoeKeys {
                router: "ffn_gate_inp".to_owned(),
                expert_prefix: "experts".to_owned(),
                shared_prefix: None,
                gate_proj: gate_proj.to_owned(),
                up_proj: up_proj.to_owned(),
                down_proj: down_proj.to_owned(),
                packed_experts: packed,
            },
        },
    )?;

    if c.shared_expert_intermediate_size > 0 && b.has_weight("ffn_up_shexp.weight") {
        let shared = swiglu_named(
            b,
            x,
            "ffn_gate_shexp",
            "ffn_up_shexp",
            "ffn_down_shexp",
            c.shared_expert_intermediate_size,
            c.hidden_size,
        )?;
        if !b.has_weight("ffn_gate_inp_shexp.weight") {
            return b.add(routed, shared);
        }
        // One stream, added to under a gate per token.
        let (d, gate) = (c.hidden_size, b.linear("ffn_gate_inp_shexp", x, 1)?);
        let n = x_shape.iter().product::<usize>() / d;
        let (routed, shared) = (b.reshape(routed, [n, 1, d])?, b.reshape(shared, [n, d])?);
        let out = b.gated_stream_add(routed, shared, b.reshape(gate, [n, 1])?, 1.0)?;
        b.reshape(out, x_shape)
    } else {
        Ok(routed)
    }
}

/// Project Qwen4 logits (sharing one `gather_rows` when `separate_carry` is `None`) and select
/// hidden carry rows.
fn project_qwen4_out<'g>(
    o: &Ops<'g>,
    p: &Pos<'g>,
    h_head: Value<'g>,
    separate_carry: Option<Value<'g>>,
    c: &Qwen4Config,
) -> AuthorResult<LmOut<'g>> {
    if p.needs_logits() {
        let selected = o.gather_rows(h_head, p.outputs(), 1)?;
        let head_key = resolve_lm_head_key(o, "output", c.tie_word_embeddings);
        let logits = o.linear(head_key, selected, c.vocab_size)?;
        let hidden = match separate_carry {
            Some(carry) if p.all_hidden() => carry,
            Some(carry) => o.gather_rows(carry, p.outputs(), 1)?,
            None if p.all_hidden() => h_head,
            None => selected,
        };
        Ok(LmOut {
            logits: Some(logits),
            hidden: Some(hidden),
        })
    } else {
        Ok(LmOut {
            logits: None,
            hidden: Some(separate_carry.unwrap_or(h_head)),
        })
    }
}

// ============================================================================
// Trunk Forward & Optional `ShiftedOwnKv` MTP Draft Forward
// ============================================================================

/// Qwen-4 (`qwen4exp`) trunk forward (`ForwardFn`).
pub fn forward<'g>(
    o: &Ops<'g>,
    t: &Toks<'g>,
    p: &Pos<'g>,
    kv: &mut Kv<'g>,
) -> AuthorResult<LmOut<'g>> {
    let c = o.config::<Qwen4Config>()?;
    c.validate()?;
    if c.ple.as_ref().is_none_or(|p| p.layers.is_empty())
        && (o.has_weight("per_layer_token_embd.weight")
            || o.has_weight("per_layer_token_embd.scale"))
    {
        return Err(AuthorError::InvalidOp {
            op: "qwen4::forward".into(),
            detail: "weights contain per-layer embedding table (per_layer_token_embd.*), \
                     but Qwen4Config.ple is missing or declares empty layers"
                .into(),
        });
    }
    let attn_cfg = c.as_qwen35_attn_cfg();

    let (_, seq_len, x0) =
        embed_3d(o, t, "token_embd", c.hidden_size, c.tie_word_embeddings, true, "qwen4::forward")?;
    let x0 = o.tap_layer("embedding", None, x0);

    if c.has_hc() {
        let hc = c.hc_count;
        let d = c.hidden_size;
        let mut res_hc = hc_init_streams(o, x0, seq_len, hc, d)?;
        let ple_arc = c.ple.as_ref().map(|p| std::sync::Arc::new(p.clone()));

        for i in 0..c.trunk_layers {
            res_hc = o.block(i, "blk", |b| {
                let mut cur = res_hc;
                let has_ple = has_block_ple_weights(b);
                if has_ple && !c.has_ple_at(i) {
                    return Err(AuthorError::InvalidOp {
                        op: "qwen4::forward".into(),
                        detail: format!(
                            "blk.{i} has per-layer embedding weights (ple_*), \
                             but Qwen4Config.ple does not declare layer {i}"
                        ),
                    });
                }
                if has_block_indexer_weights(b) && c.is_recurrent(i) {
                    return Err(AuthorError::InvalidOp {
                        op: "qwen4::forward".into(),
                        detail: format!(
                            "blk.{i} has QSA indexer weights (indexer.*), \
                             but Qwen4Config marks layer {i} as recurrent"
                        ),
                    });
                }
                if let Some(ref ple) = ple_arc
                    && c.has_ple_at(i)
                    && has_ple
                {
                    if !b.has_weight("ple_key.weight") {
                        return Err(AuthorError::InvalidOp {
                            op: "qwen4::forward".into(),
                            detail: format!(
                                "blk.{i} has partial per-layer embedding weights (missing ple_key.weight)"
                            ),
                        });
                    }
                    cur = ple_block(b, t, kv, i, cur, seq_len, &c, ple)?;
                }
                let (attn_in, attn_inj) = hc_mix(b, "hc_attn", cur, seq_len, hc, &c)?;
                let attn_out = if c.is_recurrent(i) {
                    gdn_body_with_gate(b, i, attn_in, kv, &attn_cfg, true)?
                } else {
                    qsa_attn(b, i, attn_in, p, kv, &c, &attn_cfg)?
                };
                cur = hc_combine(b, cur, attn_out, attn_inj, seq_len, d)?;

                let (ffn_in, ffn_inj) = hc_mix(b, "hc_ffn", cur, seq_len, hc, &c)?;
                let ffn_out = moe_ffn(b, ffn_in, &c)?;
                hc_combine(b, cur, ffn_out, ffn_inj, seq_len, d)
            })?;

            if !p.needs_logits() {
                let mean_h = hc_stream_mean(o, res_hc, seq_len, hc, d)?;
                let _ = o.tap_layer("l_out", Some(i), mean_h);
            }
        }

        let h_head = hc_head_mix(o, "output_hc", res_hc, seq_len, hc, &c)?;
        let h_head = o.tap_layer("result_norm", None, h_head);

        // MTP carry taps `res_hc` flattened to `[1, seq_len, hc * d]` BEFORE `output_hc`, while
        // headless TE encoding exposes `[1, seq_len, d]` stream-mean / head output.
        let mtp_carry = (p.needs_logits() && c.has_mtp_draft)
            .then(|| o.reshape(res_hc, [1, seq_len, hc * d]))
            .transpose()?;
        project_qwen4_out(o, p, h_head, mtp_carry, &c)
    } else {
        // Standard single-stream residual fallback (`hc_count <= 1`).
        if c.ple.as_ref().is_some_and(|p| !p.layers.is_empty())
            || o.has_weight("per_layer_token_embd.weight")
            || o.has_weight("per_layer_token_embd.scale")
        {
            return Err(AuthorError::InvalidOp {
                op: "qwen4::forward".into(),
                detail: format!(
                    "per-layer embeddings (ple) require hc_count > 1 (got hc_count={})",
                    c.hc_count
                ),
            });
        }
        let mut x = x0;
        for i in 0..c.trunk_layers {
            x = o.block(i, "blk", |b| {
                if has_block_ple_weights(b) || c.has_ple_at(i) {
                    return Err(AuthorError::InvalidOp {
                        op: "qwen4::forward".into(),
                        detail: format!(
                            "blk.{i} uses per-layer embeddings (ple), which requires hc_count > 1 (got hc_count={})",
                            c.hc_count
                        ),
                    });
                }
                if has_block_indexer_weights(b) && c.is_recurrent(i) {
                    return Err(AuthorError::InvalidOp {
                        op: "qwen4::forward".into(),
                        detail: format!(
                            "blk.{i} has QSA indexer weights (indexer.*), \
                             but Qwen4Config marks layer {i} as recurrent"
                        ),
                    });
                }
                let n = rms_norm_qwen(b, "attn_norm", x, c.rms_norm_eps, c.zero_centered_rmsnorm)?;
                let a = if c.is_recurrent(i) {
                    gdn_body_with_gate(b, i, n, kv, &attn_cfg, true)?
                } else {
                    qsa_attn(b, i, n, p, kv, &c, &attn_cfg)?
                };
                let u = b.add(x, a)?;
                let fn_in = rms_norm_qwen(
                    b,
                    post_attn_norm_key(b),
                    u,
                    c.rms_norm_eps,
                    c.zero_centered_rmsnorm,
                )?;
                let mlp = moe_ffn(b, fn_in, &c)?;
                b.add(u, mlp)
            })?;
            x = o.tap_layer("l_out", Some(i), x);
        }
        let h = o.tap_layer(
            "result_norm",
            None,
            rms_norm_qwen(o, "output_norm", x, c.rms_norm_eps, c.zero_centered_rmsnorm)?,
        );
        project_qwen4_out(o, p, h, None, &c)
    }
}

/// Optional Qwen-4 `ShiftedOwnKv` MTP draft forward (`blk.{trunk_layers}` + `nextn.*`,
/// `qwen4exp.cpp:595-688`).
pub fn draft_forward<'g>(
    o: &Ops<'g>,
    t: &Toks<'g>,
    h_prev: Value<'g>,
    p: &Pos<'g>,
    kv: &mut Kv<'g>,
) -> AuthorResult<LmOut<'g>> {
    let c = o.config::<Qwen4Config>()?;
    c.validate()?;
    if !c.has_mtp_draft {
        return Err(AuthorError::Unsupported {
            op: "qwen4::draft_forward".into(),
            detail: "checkpoint config declares has_mtp_draft = false".into(),
        });
    }
    let attn_cfg = c.as_qwen35_attn_cfg();
    let d = c.hidden_size;
    let hc = c.hc_count.max(1);
    let hc_dim = hc * d;

    let (_, seq_len, e) = embed_3d(o, t, "token_embd", d, c.tie_word_embeddings, true, "qwen4::draft_forward")?;
    let h_prev_3d = match o.shape(h_prev)?.as_slice() {
        &[s, hd] if s == seq_len && hd == hc_dim => o.reshape(h_prev, [1, seq_len, hc_dim])?,
        &[1, s, hd] if s == seq_len && hd == hc_dim => h_prev,
        other => {
            return Err(AuthorError::InvalidShape {
                op: "qwen4::draft_forward".into(),
                detail: format!("h_prev shape {other:?} must match [(1,) {seq_len}, {hc_dim}]"),
            });
        }
    };

    let (res_hc, own_head) = o.block(c.trunk_layers, "blk", |b| {
        let e_norm = rms_norm_qwen(b, "nextn.enorm", e, c.rms_norm_eps, c.zero_centered_rmsnorm)?;
        let e_rep = b.expand(b.reshape(e_norm, [seq_len, 1, d])?, &[seq_len, hc, d])?;
        let h_hc = b.reshape(h_prev_3d, [seq_len, hc, d])?;
        // llama.cpp and vLLM take one norm over the whole row; one a stream keeps more drafts on the only Qwen4 measured.
        let h_norm = stream_norm(b, "nextn.hnorm", h_hc, hc, &c)?;
        let eh = b.concat(&[e_rep, h_norm], 2)?; // [seq_len, hc, 2*d]
        let mut cur = b.linear("nextn.eh_proj", eh, d)?; // [seq_len, hc, d]

        let (attn_in, attn_inj) = hc_mix(b, "hc_attn", cur, seq_len, hc, &c)?;
        let attn_out = qsa_attn(b, 0, attn_in, p, kv, &c, &attn_cfg)?;
        cur = hc_combine(b, cur, attn_out, attn_inj, seq_len, d)?;

        let (ffn_in, ffn_inj) = hc_mix(b, "hc_ffn", cur, seq_len, hc, &c)?;
        let ffn_out = moe_ffn(b, ffn_in, &c)?;
        cur = hc_combine(b, cur, ffn_out, ffn_inj, seq_len, d)?;
        let own_head = b
            .has_weight("nextn.hc_head_norm.weight")
            .then(|| hc_head_mix(b, "nextn.hc_head", cur, seq_len, hc, &c))
            .transpose()?;
        Ok((cur, own_head))
    })?;

    let h_head = match own_head {
        Some(h) => h,
        None => hc_head_mix(o, "output_hc", res_hc, seq_len, hc, &c)?,
    };
    let carry = o.reshape(res_hc, [1, seq_len, hc_dim])?;
    project_qwen4_out(o, p, h_head, Some(carry), &c)
}

/// Of the 35B in Q4_K, the most of stories, code and a chat: 1.61 on an RTX 5090, 1.71 on an RTX 4090 (cr-575); drafted, 304
/// of 370 answers were right, undrafted 306 (cr-503). No other size or precision was measured.
fn round_cost(facts: &SlotFacts) -> Option<f64> {
    let config = facts.config::<Qwen4Config>().ok()?;
    ((config.hidden_size, config.trunk_layers, facts.encoding()?) == (2048, 40, WeightEncoding::GgmlQ4K)).then_some(1.71)
}

/// Exported linked Qwen-4 (`qwen4exp`) [`Lm`] model (HC + host-resident PLE + GDN sigmoid + QSA +
/// MoE + sigmoid-gated shared expert + Qwen3-VL vision tower + optional `ShiftedOwnKv` MTP draft).
pub const MODEL: Lm = Lm {
    forward,
    media: Some(MediaModel {
        layout: crate::qwen3_vl::vl_layout,
        encode: crate::qwen3_vl::vision_tower,
        positions: Some(crate::qwen3_vl::build_tower_positions_4d),
    }),
    draft: Some(Draft {
        run: draft_forward,
        mode: DraftMode::ShiftedOwnKv,
        round_cost,
    }),
    chat_dialect: Some(crate::chat_dialect::QWEN_CHAT_DIALECT),
};

// ============================================================================
// Serde Defaults
// ============================================================================

const fn default_hc_count() -> usize { 4 }
const fn default_hc_lowrank() -> usize { 256 }
fn default_ple_layers() -> Vec<usize> { vec![1] }
const fn default_ple_ngram_size() -> usize { 3 }
const fn default_ple_heads_per_ngram() -> usize { 8 }
const fn default_ple_embd_dim() -> usize { 128 }
const fn default_ple_conv_kernel() -> usize { 4 }
const fn default_qwen4_eos_id() -> u32 { 248_044 }
const fn default_qsa_heads() -> usize { 4 }
const fn default_qsa_dim() -> usize { 128 }
const fn default_qsa_kpool() -> usize { 4 }
const fn default_qsa_top_k_tokens() -> usize { 2048 }
const fn default_qsa_rotary_dim() -> usize { 64 }

#[cfg(test)]
mod tests {
    use super::*;
    use strassen::author::CheckpointWeightStore;

    fn sample_qwen4_35b_cfg() -> Qwen4Config {
        Qwen4Config {
            vocab_size: 248_320,
            hidden_size: 2048,
            trunk_layers: 40,
            full_attention_interval: 4,
            layer_is_recurrent: vec![],
            heads: 16,
            kv_heads: 2,
            head_dim: 256,
            partial_rotary_dim: 64,
            mrope_sections: [11, 11, 10, 0],
            rope_theta: 10_000_000.0,
            rms_norm_eps: 1e-6,
            zero_centered_rmsnorm: false,
            gdn_repeat_interleave: false,
            conv_kernel: 4,
            delta_net_k_heads: 16,
            delta_net_v_heads: 32,
            delta_net_head_dim: 128,
            hc_count: 4,
            hc_lowrank: 256,
            num_experts: 256,
            num_experts_per_tok: 8,
            moe_intermediate_size: 512,
            shared_expert_intermediate_size: 512,
            norm_topk_prob: true,
            ple: Some(Qwen4PleConfig {
                layers: vec![1],
                ngram_size: 3,
                heads_per_ngram: 8,
                embd_dim: 128,
                conv_kernel: 4,
                dilation: None,
                eos_token_id: 248_044,
                image_token_id: Some(248_056),
                layer_multipliers: vec![23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071],
                head_offsets: (0..16).map(|h| h * 10_000_000).collect(),
                head_vocab_sizes: vec![10_000_000; 16],
            }),
            qsa: Some(Qwen4QsaConfig::default()),
            tie_word_embeddings: false,
            has_mtp_draft: false,
            max_position_embeddings: Some(1_048_576),
            vision: None,
        }
    }

    #[test]
    fn qwen4_35b_config_and_schedule_invariants() {
        assert!(MODEL.media.is_some());
        let draft = MODEL.draft.expect("Qwen4 exports optional ShiftedOwnKv draft");
        assert_eq!(draft.mode, DraftMode::ShiftedOwnKv);

        let cfg = sample_qwen4_35b_cfg();
        cfg.validate().unwrap();
        assert!(cfg.has_hc());
        assert!(cfg.has_ple_at(1));
        assert!(!cfg.has_ple_at(0));
        assert!(!cfg.has_ple_at(2));

        let qsa_layers: Vec<usize> = (0..cfg.trunk_layers)
            .filter(|&i| !cfg.is_recurrent(i))
            .collect();
        assert_eq!(qsa_layers, vec![3, 7, 11, 15, 19, 23, 27, 31, 35, 39]);
        let qsa = cfg.qsa.as_ref().unwrap();
        assert_eq!(qsa.top_k_blocks(), 512);
        assert_eq!(qsa.dense_prefix_threshold(), 2051);
        let ple = cfg.ple.as_ref().unwrap();
        assert_eq!(ple.num_heads(), 16);
        assert_eq!(ple.effective_dilation(), 3);
    }

    #[test]
    fn qwen4_ple_exact_u64_prime_hash_and_eos_cut() {
        let mult = [23_703_573_157_769u64, 20_109_073_645_365, 8_052_911_324_071];
        let offsets: Vec<u64> = (0..16).map(|h| h * 1_000_000).collect();
        let vocabs = vec![1_000_000u64; 16];
        let eos = 248_044u32;

        // Current EOS does NOT erase its own context `[10, 20, eos]`:
        let h_cur_eos = ple_ngram_hash_exact_u64(&[10, 20, eos], 3, 8, eos, &mult, &offsets, &vocabs);
        let m2 = u64::from(eos).wrapping_mul(mult[0]) ^ u64::from(20u32).wrapping_mul(mult[1]);
        let m3 = m2 ^ u64::from(10u32).wrapping_mul(mult[2]);
        assert_eq!(h_cur_eos[0], (m2 % 1_000_000) as usize);
        assert_eq!(h_cur_eos[8], (m3 % 1_000_000 + 8_000_000) as usize);

        // Previous EOS cuts all older predecessors to EOS: `[99, eos, 42]` == `[eos, eos, 42]`.
        let h_cut = ple_ngram_hash_exact_u64(&[99, eos, 42], 3, 8, eos, &mult, &offsets, &vocabs);
        let h_ref = ple_ngram_hash_exact_u64(&[eos, eos, 42], 3, 8, eos, &mult, &offsets, &vocabs);
        assert_eq!(h_cut, h_ref);
    }

    #[test]
    fn qwen4_ple_host_gather_substitutes_image_token_id_for_media_and_falls_back_to_eos() {
        // cr-672 [P1-3]: Every image/video media token (`TokenKind::Vision`) must hash as
        // `img_tok = if ple.image_token_id != 0 { ple.image_token_id } else { ple.eos_token_id }`,
        // both inside the current chunk AND in the history tail across chunk boundaries!
        let store = CheckpointWeightStore::new();
        let embd_dim = 2usize;
        let table_rows = 64usize;
        let mut table = vec![0.0_f32; table_rows * embd_dim];
        for r in 0..table_rows {
            table[r * embd_dim] = r as f32;
            table[r * embd_dim + 1] = (r as f32) * 0.5;
        }
        store
            .insert_f32("model", "per_layer_token_embd.weight", [table_rows, embd_dim], &table)
            .unwrap();

        let make_ple = |image_token_id: Option<u32>| {
            std::sync::Arc::new(Qwen4PleConfig {
                layers: vec![1],
                ngram_size: 3,
                heads_per_ngram: 1,
                embd_dim,
                conv_kernel: 4,
                dilation: None,
                eos_token_id: 248_044,
                image_token_id,
                layer_multipliers: vec![23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071],
                head_offsets: vec![0, 32],
                head_vocab_sizes: vec![32, 32],
            })
        };

        let gather = |ple: &std::sync::Arc<Qwen4PleConfig>,
                      hist_ids: &[u32],
                      hist_kinds: &[TokenKind],
                      cursor: usize,
                      tok_ids: &[u32],
                      tok_kinds: &[TokenKind]| {
            let payload: std::sync::Arc<dyn std::any::Any + Send + Sync> =
                std::sync::Arc::<Qwen4PleConfig>::clone(ple);
            let ctx = HostTableCtx {
                resolver: &store,
                role: "model",
                payload: Some(payload.as_ref()),
                tag: "qwen4_ple",
                cols: ple.concat_dim(),
                dtype: DType::F32,
                history_ids: hist_ids,
                history_kinds: hist_kinds,
                cursor,
                token_ids: tok_ids,
                token_kinds: tok_kinds,
                valid_rows: tok_ids.len(),
            };
            gather_qwen4_ple_bytes(&ctx).unwrap()
        };

        let image_pad = 248_056u32;
        let video_pad = 248_057u32;
        let vision_start = 248_053u32;
        let vision_end = 248_054u32;

        // 1. With `ple.image_token_id = Some(248_056)`: `<|video_pad|>` media rows and the
        //    `ngram_size - 1 = 2` following text tokens MUST hash identically to `<|image_pad|>`,
        //    both in a single chunk and when split right after the video pad!
        let ple_img = make_ple(Some(image_pad));
        let vid_ids = [vision_start, video_pad, video_pad, vision_end, 42, 77];
        let img_ids = [vision_start, image_pad, image_pad, vision_end, 42, 77];
        let kinds = [
            TokenKind::Special,
            TokenKind::Vision,
            TokenKind::Vision,
            TokenKind::Special,
            TokenKind::Text,
            TokenKind::Text,
        ];
        let got_vid = gather(&ple_img, &[], &[], 0, &vid_ids, &kinds);
        let got_img = gather(&ple_img, &[], &[], 0, &img_ids, &kinds);
        assert_eq!(
            got_vid, got_img,
            "<|video_pad|> media span + trailing text must hash identically to ple.image_token_id"
        );
        // Cross-chunk tail check: chunk 2 starts right after the two `<|video_pad|>` tokens.
        let chunk2_vid = gather(&ple_img, &vid_ids, &kinds, 3, &vid_ids[3..], &kinds[3..]);
        let chunk2_img = gather(&ple_img, &img_ids, &kinds, 3, &img_ids[3..], &kinds[3..]);
        assert_eq!(chunk2_vid, chunk2_img);
        assert_eq!(
            chunk2_vid,
            got_vid[3 * ple_img.concat_dim() * 4..],
            "cross-chunk history_kinds must preserve ple.image_token_id substitution"
        );

        // 2. With `ple.image_token_id == Some(0)` or `None`: media positions fall back to
        //    `ple.eos_token_id` (matching `llama.cpp` `qwen4exp.cpp:117-119, 1648-1655`).
        let eos = 248_044u32;
        let eos_ids = [vision_start, eos, eos, vision_end, 42, 77];
        let all_text = [TokenKind::Text; 6];
        for fallback_img_id in [Some(0), None] {
            let ple_fb = make_ple(fallback_img_id);
            let got_fb = gather(&ple_fb, &[], &[], 0, &vid_ids, &kinds);
            let got_eos = gather(&ple_fb, &[], &[], 0, &eos_ids, &all_text);
            assert_eq!(
                got_fb, got_eos,
                "ple.image_token_id={fallback_img_id:?} must fall back to ple.eos_token_id on media rows"
            );
        }
    }

    #[test]
    fn qwen4_nested_ple_config_falls_back_image_token_id_to_text_and_root() {
        let base_ple = |extra_ple: &str, text_img: Option<u32>, root_img: Option<u32>| {
            let mut text_obj = serde_json::json!({
                "vocab_size": 248320,
                "hidden_size": 2048,
                "num_hidden_layers": 4,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "linear_num_value_heads": 32,
                "linear_value_head_dim": 128,
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "ple": {
                    "layers": [1],
                    "ngram_size": 3,
                    "heads_per_ngram": 1,
                    "layer_multipliers": [23703573157769u64, 20109073645365u64, 8052911324071u64],
                    "head_offsets": [0u64, 10000000u64],
                    "head_vocab_sizes": [10000000u64, 10000000u64]
                }
            });
            if !extra_ple.is_empty() {
                let extra: serde_json::Value = serde_json::from_str(extra_ple).unwrap();
                for (k, v) in extra.as_object().unwrap() {
                    text_obj["ple"][k] = v.clone();
                }
            }
            if let Some(id) = text_img {
                text_obj["image_token_id"] = serde_json::json!(id);
            }
            let mut root = serde_json::json!({ "text_config": text_obj });
            if let Some(id) = root_img {
                root["image_token_id"] = serde_json::json!(id);
            }
            Qwen4Config::from_hf_config_json(&serde_json::to_vec(&root).unwrap()).unwrap()
        };

        // 1. Explicit `ple.image_token_id` wins over `text_config` and root.
        let c1 = base_ple(r#"{"image_token_id": 248099}"#, Some(248056), Some(248055));
        assert_eq!(c1.ple.as_ref().unwrap().image_token_id, Some(248099));

        // 2. Omitted in nested `ple` falls back to `text_config.image_token_id`.
        let c2 = base_ple("", Some(248056), Some(248055));
        assert_eq!(c2.ple.as_ref().unwrap().image_token_id, Some(248056));

        // 3. Omitted in both nested `ple` and `text_config` falls back to root `image_token_id`.
        let c3 = base_ple("", None, Some(248055));
        assert_eq!(c3.ple.as_ref().unwrap().image_token_id, Some(248055));

        // 4. Omitted everywhere yields `None`.
        let c4 = base_ple("", None, None);
        assert_eq!(c4.ple.as_ref().unwrap().image_token_id, None);
    }
}
