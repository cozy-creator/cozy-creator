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
//!   - 10 QSA sparse attention layers (`indexer.{q,k}_proj`, `indexer.{q,k}_norm`, `Kv::qsa_mask`,
//!     and `qwen3_5::gated_full_attn_with_bias` with fast cuDNN dense shortcut for `sk <= (top_k_blocks + 1) * kpool - 1`).
//! - **MoE + Sigmoid-Gated Shared Expert** on every layer (`packed_experts` 3D `[E, out, in]` or
//!   per-expert fallback, `Q4_K` gate/up + `Q6_K` down, normalized softmax routing, plus separate
//!   `ffn_{gate,up,down}_shexp` scaled by `sigmoid(ffn_gate_inp_shexp(x))`).
//! - **Multimodal Vision Tower**: reuses `qwen3_vl::{vl_layout, vision_tower}` (`mmproj`).
//!
//! Strictly `#![forbid(unsafe_code)]` and depends only on `strassen::prelude::*` + `serde`.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use strassen::prelude::*;

use crate::qwen3_5::{
    Qwen35Config, gdn_body_with_gate, gated_full_attn_with_bias, qwen35_rms_norm,
};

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

    pub fn to_embed_spec(&self, dtype: DType) -> PleEmbedSpec {
        PleEmbedSpec {
            table: "per_layer_token_embd.weight".to_owned(),
            scale_key: Some("per_layer_token_embd.scale".to_owned()),
            ngram_size: self.ngram_size,
            heads_per_ngram: self.heads_per_ngram,
            embd_dim: self.embd_dim,
            eos_token_id: self.eos_token_id,
            layer_multipliers: self.layer_multipliers.clone(),
            head_offsets: self.head_offsets.clone(),
            head_vocab_sizes: self.head_vocab_sizes.clone(),
            dtype,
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
    #[serde(default = "default_qwen4_mrope_sections")]
    pub mrope_sections: [i32; 4],
    #[serde(default = "default_qwen4_rope_theta")]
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
        let root: serde_json::Value =
            serde_json::from_slice(bytes).map_err(|e| AuthorError::InvalidOp {
                op: "qwen4::Qwen4Config::from_hf_config_json".into(),
                detail: format!("invalid Qwen4 config JSON: {e}"),
            })?;
        let root_obj = root.as_object().ok_or_else(|| AuthorError::InvalidOp {
            op: "qwen4::Qwen4Config::from_hf_config_json".into(),
            detail: "Qwen4 config JSON root must be an object".into(),
        })?;
        let text_obj = root_obj
            .get("text_config")
            .and_then(serde_json::Value::as_object)
            .unwrap_or(root_obj);

        let req_usize = |key: &str| -> AuthorResult<usize> {
            let v = text_obj
                .get(key)
                .and_then(serde_json::Value::as_u64)
                .ok_or_else(|| AuthorError::InvalidOp {
                    op: "qwen4::Qwen4Config::from_hf_config_json".into(),
                    detail: format!("Qwen4 config missing integer '{key}'"),
                })?;
            usize::try_from(v).map_err(|_| AuthorError::InvalidOp {
                op: "qwen4::Qwen4Config::from_hf_config_json".into(),
                detail: format!("Qwen4 config '{key}'={v} overflows usize"),
            })
        };
        let opt_usize = |key: &str| -> Option<usize> {
            text_obj
                .get(key)
                .and_then(serde_json::Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
        };
        let opt_u64_vec = |obj: &serde_json::Map<String, serde_json::Value>, key: &str| -> Vec<u64> {
            obj.get(key)
                .and_then(serde_json::Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| {
                            v.as_u64()
                                .or_else(|| v.as_i64().and_then(|i| u64::try_from(i).ok()))
                        })
                        .collect()
                })
                .unwrap_or_default()
        };

        let vocab_size = req_usize("vocab_size")?;
        let hidden_size = req_usize("hidden_size")?;
        let trunk_layers = req_usize("num_hidden_layers")?;
        let full_attention_interval = opt_usize("full_attention_interval").unwrap_or(4);
        let layer_is_recurrent: Vec<bool> = text_obj
            .get("layer_is_recurrent")
            .and_then(serde_json::Value::as_array)
            .map(|arr| arr.iter().map(|v| v.as_bool() == Some(true)).collect())
            .or_else(|| {
                text_obj
                    .get("layer_types")
                    .and_then(serde_json::Value::as_array)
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
            .unwrap_or_default();

        let heads = req_usize("num_attention_heads")?;
        let kv_heads = opt_usize("num_key_value_heads").unwrap_or(heads);
        let head_dim = opt_usize("head_dim").unwrap_or(256);

        let partial_rotary_dim = opt_usize("partial_rotary_dim").unwrap_or_else(|| {
            let factor = text_obj
                .get("partial_rotary_factor")
                .and_then(serde_json::Value::as_f64)
                .or_else(|| {
                    text_obj
                        .get("rope_parameters")
                        .and_then(|v| v.get("partial_rotary_factor"))
                        .and_then(serde_json::Value::as_f64)
                })
                .unwrap_or(0.25);
            (((head_dim as f64) * factor).round() as usize).clamp(2, head_dim)
        });

        let mut mrope_sections = default_qwen4_mrope_sections();
        let mrope_arr = text_obj
            .get("mrope_sections")
            .or_else(|| {
                text_obj
                    .get("rope_parameters")
                    .and_then(|v| v.get("mrope_section"))
            })
            .or_else(|| {
                text_obj
                    .get("rope_scaling")
                    .and_then(|v| v.get("mrope_section"))
            })
            .and_then(serde_json::Value::as_array);
        if let Some(arr) = mrope_arr {
            mrope_sections = [0, 0, 0, 0];
            for (i, v) in arr.iter().take(4).enumerate() {
                mrope_sections[i] = v.as_i64().unwrap_or(0) as i32;
            }
        }

        let rope_theta = text_obj
            .get("rope_theta")
            .and_then(serde_json::Value::as_f64)
            .or_else(|| {
                text_obj
                    .get("rope_parameters")
                    .and_then(|v| v.get("rope_theta"))
                    .and_then(serde_json::Value::as_f64)
            })
            .unwrap_or(10_000_000.0) as f32;

        let rms_norm_eps = text_obj
            .get("rms_norm_eps")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(1e-6) as f32;

        let is_gguf_synthesized = root_obj
            .get("cozy_gguf_canonical")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let zero_centered_rmsnorm = text_obj
            .get("zero_centered_rmsnorm")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(!is_gguf_synthesized);
        let gdn_repeat_interleave = text_obj
            .get("gdn_repeat_interleave")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(!is_gguf_synthesized);

        let conv_kernel = opt_usize("linear_conv_kernel_dim")
            .or_else(|| opt_usize("conv_kernel"))
            .unwrap_or(4);
        let delta_net_k_heads = opt_usize("linear_num_key_heads")
            .or_else(|| opt_usize("delta_net_k_heads"))
            .unwrap_or(heads);
        let delta_net_v_heads = opt_usize("linear_num_value_heads")
            .or_else(|| opt_usize("delta_net_v_heads"))
            .unwrap_or(delta_net_k_heads);
        let delta_net_head_dim = opt_usize("linear_key_head_dim")
            .or_else(|| opt_usize("linear_value_head_dim"))
            .or_else(|| opt_usize("delta_net_head_dim"))
            .unwrap_or(128);

        let hc_count = opt_usize("hc_count")
            .or_else(|| opt_usize("hyper_connection_count"))
            .or_else(|| opt_usize("num_residual_streams"))
            .unwrap_or(default_hc_count());
        let hc_lowrank = opt_usize("hc_lowrank")
            .or_else(|| opt_usize("hyper_connection_lowrank"))
            .or_else(|| opt_usize("hc_bottleneck_dim"))
            .unwrap_or(default_hc_lowrank());

        let num_experts = opt_usize("num_experts").unwrap_or(256);
        let num_experts_per_tok = opt_usize("num_experts_per_tok").unwrap_or(8);
        let moe_intermediate_size = opt_usize("moe_intermediate_size")
            .or_else(|| opt_usize("intermediate_size"))
            .unwrap_or(512);
        let shared_expert_intermediate_size = opt_usize("shared_expert_intermediate_size")
            .or_else(|| opt_usize("intermediate_size"))
            .unwrap_or(moe_intermediate_size);
        let norm_topk_prob = text_obj
            .get("norm_topk_prob")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(true);

        // Parse optional PLE config (nested `"ple"` object or flat `ple_*` HF fields).
        let ple = if let Some(ple_obj) = text_obj
            .get("ple")
            .and_then(serde_json::Value::as_object)
        {
            let layers = ple_obj
                .get("layers")
                .and_then(serde_json::Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_u64().and_then(|u| usize::try_from(u).ok()))
                        .collect::<Vec<_>>()
                })
                .unwrap_or_else(default_ple_layers);
            let ngram_size = ple_obj
                .get("ngram_size")
                .and_then(serde_json::Value::as_u64)
                .and_then(|u| usize::try_from(u).ok())
                .unwrap_or(default_ple_ngram_size());
            let heads_per_ngram = ple_obj
                .get("heads_per_ngram")
                .and_then(serde_json::Value::as_u64)
                .and_then(|u| usize::try_from(u).ok())
                .unwrap_or(default_ple_heads_per_ngram());
            let embd_dim = ple_obj
                .get("embd_dim")
                .and_then(serde_json::Value::as_u64)
                .and_then(|u| usize::try_from(u).ok())
                .unwrap_or(default_ple_embd_dim());
            let conv_kernel = ple_obj
                .get("conv_kernel")
                .and_then(serde_json::Value::as_u64)
                .and_then(|u| usize::try_from(u).ok())
                .unwrap_or(default_ple_conv_kernel());
            let dilation = ple_obj
                .get("dilation")
                .and_then(serde_json::Value::as_u64)
                .and_then(|u| usize::try_from(u).ok());
            let eos_token_id = ple_obj
                .get("eos_token_id")
                .and_then(serde_json::Value::as_u64)
                .map_or(default_qwen4_eos_id(), |u| u as u32);
            let image_token_id = ple_obj
                .get("image_token_id")
                .and_then(serde_json::Value::as_u64)
                .map(|u| u as u32);
            let layer_multipliers = opt_u64_vec(ple_obj, "layer_multipliers");
            let head_offsets = opt_u64_vec(ple_obj, "head_offsets");
            let head_vocab_sizes = opt_u64_vec(ple_obj, "head_vocab_sizes");
            if !layer_multipliers.is_empty() && !head_offsets.is_empty() {
                Some(Qwen4PleConfig {
                    layers,
                    ngram_size,
                    heads_per_ngram,
                    embd_dim,
                    conv_kernel,
                    dilation,
                    eos_token_id,
                    image_token_id,
                    layer_multipliers,
                    head_offsets,
                    head_vocab_sizes,
                })
            } else {
                None
            }
        } else if text_obj.contains_key("ple_layer_ids") || text_obj.contains_key("ple_ngram_size")
        {
            let layers = text_obj
                .get("ple_layer_ids")
                .and_then(serde_json::Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_u64().and_then(|u| usize::try_from(u).ok()))
                        .collect::<Vec<_>>()
                })
                .unwrap_or_else(default_ple_layers);
            let layer_multipliers = opt_u64_vec(text_obj, "ple_layer_multipliers");
            let head_offsets = opt_u64_vec(text_obj, "ple_head_offsets");
            let head_vocab_sizes = opt_u64_vec(text_obj, "ple_head_vocab_sizes");
            if !layer_multipliers.is_empty() && !head_offsets.is_empty() {
                Some(Qwen4PleConfig {
                    layers,
                    ngram_size: opt_usize("ple_ngram_size").unwrap_or(default_ple_ngram_size()),
                    heads_per_ngram: opt_usize("ple_heads_per_ngram")
                        .unwrap_or(default_ple_heads_per_ngram()),
                    embd_dim: opt_usize("ple_embd_dim").unwrap_or(default_ple_embd_dim()),
                    conv_kernel: opt_usize("ple_conv_kernel").unwrap_or(default_ple_conv_kernel()),
                    dilation: opt_usize("ple_dilation"),
                    eos_token_id: text_obj
                        .get("eos_token_id")
                        .and_then(serde_json::Value::as_u64)
                        .map_or(default_qwen4_eos_id(), |u| u as u32),
                    image_token_id: root_obj
                        .get("image_token_id")
                        .and_then(serde_json::Value::as_u64)
                        .map(|u| u as u32),
                    layer_multipliers,
                    head_offsets,
                    head_vocab_sizes,
                })
            } else {
                None
            }
        } else {
            None
        };

        // Parse optional QSA sparse indexer config.
        let qsa = if let Some(qsa_obj) = text_obj
            .get("qsa")
            .and_then(serde_json::Value::as_object)
        {
            Some(Qwen4QsaConfig {
                indexer_heads: qsa_obj
                    .get("indexer_heads")
                    .and_then(serde_json::Value::as_u64)
                    .map_or(default_qsa_heads(), |u| u as usize),
                indexer_dim: qsa_obj
                    .get("indexer_dim")
                    .and_then(serde_json::Value::as_u64)
                    .map_or(default_qsa_dim(), |u| u as usize),
                kpool: qsa_obj
                    .get("kpool")
                    .and_then(serde_json::Value::as_u64)
                    .map_or(default_qsa_kpool(), |u| u as usize),
                top_k_tokens: qsa_obj
                    .get("top_k_tokens")
                    .and_then(serde_json::Value::as_u64)
                    .map_or(default_qsa_top_k_tokens(), |u| u as usize),
                rotary_dim: qsa_obj
                    .get("rotary_dim")
                    .and_then(serde_json::Value::as_u64)
                    .map_or(default_qsa_rotary_dim(), |u| u as usize),
            })
        } else if text_obj.contains_key("qsa_kpool")
            || text_obj.contains_key("indexer_head_dim")
            || text_obj.contains_key("sparse_attention_top_k")
        {
            Some(Qwen4QsaConfig {
                indexer_heads: opt_usize("indexer_num_heads")
                    .or_else(|| opt_usize("qsa_indexer_heads"))
                    .unwrap_or(default_qsa_heads()),
                indexer_dim: opt_usize("indexer_head_dim")
                    .or_else(|| opt_usize("qsa_indexer_dim"))
                    .unwrap_or(default_qsa_dim()),
                kpool: opt_usize("qsa_kpool")
                    .or_else(|| opt_usize("indexer_pool_size"))
                    .unwrap_or(default_qsa_kpool()),
                top_k_tokens: opt_usize("sparse_attention_top_k")
                    .or_else(|| opt_usize("qsa_top_k_tokens"))
                    .unwrap_or(default_qsa_top_k_tokens()),
                rotary_dim: opt_usize("indexer_rotary_dim")
                    .or_else(|| opt_usize("qsa_rotary_dim"))
                    .unwrap_or(default_qsa_rotary_dim()),
            })
        } else {
            None
        };

        let tie_word_embeddings = text_obj
            .get("tie_word_embeddings")
            .and_then(serde_json::Value::as_bool)
            .or_else(|| {
                root_obj
                    .get("tie_word_embeddings")
                    .and_then(serde_json::Value::as_bool)
            })
            .unwrap_or(false);
        let has_mtp_draft = text_obj
            .get("has_mtp_draft")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or_else(|| {
                opt_usize("mtp_num_hidden_layers")
                    .or_else(|| {
                        root_obj
                            .get("mtp_num_hidden_layers")
                            .and_then(serde_json::Value::as_u64)
                            .and_then(|v| usize::try_from(v).ok())
                    })
                    .unwrap_or(0)
                    > 0
            });
        let max_position_embeddings = opt_usize("max_position_embeddings")
            .or_else(|| {
                root_obj
                    .get("max_position_embeddings")
                    .and_then(serde_json::Value::as_u64)
                    .and_then(|v| usize::try_from(v).ok())
            })
            .or_else(|| opt_usize("context_length"))
            .or_else(|| opt_usize("max_seq_len"))
            .filter(|&n| n > 0);
        let vision =
            crate::qwen3_vl::Qwen3VlVisionConfig::from_hf_root_json(root_obj, hidden_size)?;

        let cfg = Self {
            vocab_size,
            hidden_size,
            trunk_layers,
            full_attention_interval,
            layer_is_recurrent,
            heads,
            kv_heads,
            head_dim,
            partial_rotary_dim,
            mrope_sections,
            rope_theta,
            rms_norm_eps,
            zero_centered_rmsnorm,
            gdn_repeat_interleave,
            conv_kernel,
            delta_net_k_heads,
            delta_net_v_heads,
            delta_net_head_dim,
            hc_count,
            hc_lowrank,
            num_experts,
            num_experts_per_tok,
            moe_intermediate_size,
            shared_expert_intermediate_size,
            norm_topk_prob,
            ple,
            qsa,
            tie_word_embeddings,
            has_mtp_draft,
            max_position_embeddings,
            vision,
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

/// Per-stream grouped RMSNorm over `[T, hc, d]` with `[hc * d]` weight vector
/// (`norm_base * w`, or `norm_base + norm_base * w` when `zero_centered`).
fn grouped_rms_norm<'g>(
    o: &Ops<'g>,
    name: &str,
    x: Value<'g>,
    hc: usize,
    d: usize,
    eps: f32,
    zero_centered: bool,
) -> AuthorResult<Value<'g>> {
    let x_shape = o.shape(x)?;
    let x_dt = o.dtype(x)?;
    let base = o.rms_norm(name, x, eps)?;
    let w = o.weight_tensor(&format!("{name}.weight"), &[hc * d], x_dt)?;
    let w_exp = o.expand(o.reshape(w, [1, hc, d])?, &x_shape)?;
    let scaled = o.mul(base, w_exp)?;
    if zero_centered {
        o.add(base, scaled)
    } else {
        Ok(scaled)
    }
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

/// Low-rank gated Hyper-Connection pre-block mixer (`qwen4exp.cpp:360-427`).
/// Returns `(mixed: [1, T, d], raw_inject: [T, hc])`.
#[allow(clippy::too_many_arguments)]
fn hc_mix<'g>(
    o: &Ops<'g>,
    prefix: &str,
    res_hc: Value<'g>,
    seq_len: usize,
    hc: usize,
    hc_lowrank: usize,
    d: usize,
    eps: f32,
    zero_centered: bool,
) -> AuthorResult<(Value<'g>, Value<'g>)> {
    let inv_hc = 1.0_f32 / (hc as f32);
    let hc_dim = hc * d;
    let xn = grouped_rms_norm(
        o,
        &format!("{prefix}_norm"),
        res_hc,
        hc,
        d,
        eps,
        zero_centered,
    )?;
    let xn_2d = o.reshape(xn, [seq_len, hc_dim])?;
    let di_key = format!("{prefix}_down_inject");
    let (lo, raw_inject) = if o.has_weight(&format!("{di_key}.weight")) {
        let lo_inj = o.scale(o.linear(&di_key, xn_2d, hc_lowrank + hc)?, inv_hc)?;
        let lo = o.slice(lo_inj, 1, 0, hc_lowrank)?;
        let inj = o.slice(lo_inj, 1, hc_lowrank, hc)?;
        (lo, inj)
    } else {
        let lo = o.scale(
            o.linear(&format!("{prefix}_down"), xn_2d, hc_lowrank)?,
            inv_hc,
        )?;
        let inj = o.scale(o.linear(&format!("{prefix}_inject"), xn_2d, hc)?, inv_hc)?;
        (lo, inj)
    };
    let gate_2d = o.linear(&format!("{prefix}_up"), o.silu(lo)?, hc_dim)?;
    let gate = o.reshape(gate_2d, [seq_len, hc, d])?;
    let weighted = o.mul(xn, o.sigmoid(gate)?)?;
    let mixed = hc_stream_mean(o, weighted, seq_len, hc, d)?;
    Ok((mixed, raw_inject))
}

/// Low-rank Hyper-Connection post-block combine:
/// `res_hc[t, s, c] += block_out[0, t, c] * (2 * sigmoid(raw_inject[t, s]))`.
fn hc_combine<'g>(
    o: &Ops<'g>,
    res_hc: Value<'g>,
    block_out_1td: Value<'g>,
    raw_inject: Value<'g>,
    seq_len: usize,
    hc: usize,
    d: usize,
) -> AuthorResult<Value<'g>> {
    let gate = o.scale(o.sigmoid(raw_inject)?, 2.0_f32)?;
    let gate_exp = o.expand(o.reshape(gate, [seq_len, hc, 1])?, &[seq_len, hc, d])?;
    let blk_exp = o.expand(o.reshape(block_out_1td, [seq_len, 1, d])?, &[seq_len, hc, d])?;
    o.add(res_hc, o.mul(blk_exp, gate_exp)?)
}

/// Final Hyper-Connection head mixer (`output_hc_{norm,down,up}`, no `inject`).
#[allow(clippy::too_many_arguments)]
fn hc_head_mix<'g>(
    o: &Ops<'g>,
    prefix: &str,
    res_hc: Value<'g>,
    seq_len: usize,
    hc: usize,
    hc_lowrank: usize,
    d: usize,
    eps: f32,
    zero_centered: bool,
) -> AuthorResult<Value<'g>> {
    let inv_hc = 1.0_f32 / (hc as f32);
    let hc_dim = hc * d;
    let xn = grouped_rms_norm(
        o,
        &format!("{prefix}_norm"),
        res_hc,
        hc,
        d,
        eps,
        zero_centered,
    )?;
    let xn_2d = o.reshape(xn, [seq_len, hc_dim])?;
    let lo = o.scale(
        o.linear(&format!("{prefix}_down"), xn_2d, hc_lowrank)?,
        inv_hc,
    )?;
    let gate_2d = o.linear(&format!("{prefix}_up"), o.silu(lo)?, hc_dim)?;
    let gate = o.reshape(gate_2d, [seq_len, hc, d])?;
    let weighted = o.mul(xn, o.sigmoid(gate)?)?;
    hc_stream_mean(o, weighted, seq_len, hc, d)
}

/// Faithful Qwen4Exp PLE block (`qwen4exp.cpp:1505-1647`), running BEFORE `hc_attn`:
/// 1. Host-resident n-gram lookup `t.ple_embed(&spec)` (`[T, 2048]`, 0 B VRAM).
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
    ple: &Qwen4PleConfig,
) -> AuthorResult<Value<'g>> {
    let hc = c.hc_count.max(1);
    let d = c.hidden_size;
    let hc_dim = hc * d;
    let dt = b.dtype(res_hc)?;

    let ple_emb = t.ple_embed(&ple.to_embed_spec(dt))?;
    let key_raw = b.reshape(b.linear("ple_key", ple_emb, hc_dim)?, [seq_len, hc, d])?;
    let value = b.linear("ple_value", ple_emb, d)?;

    let key = grouped_rms_norm(
        b,
        "ple_norm_key",
        key_raw,
        hc,
        d,
        c.rms_norm_eps,
        c.zero_centered_rmsnorm,
    )?;
    let query = grouped_rms_norm(
        b,
        "ple_norm_query",
        res_hc,
        hc,
        d,
        c.rms_norm_eps,
        c.zero_centered_rmsnorm,
    )?;
    let gated = b.ple_gate_value(key, query, value)?;
    let normed = grouped_rms_norm(
        b,
        "ple_norm_conv",
        gated,
        hc,
        d,
        c.rms_norm_eps,
        c.zero_centered_rmsnorm,
    )?;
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

/// Qwen4Exp QSA sparse attention body (`qwen4exp.cpp:895-1214`): computes indexer Q/K + sparse
/// top-k additive mask via `Kv::qsa_mask`, then runs output-gated full attention via
/// `qwen3_5::gated_full_attn_with_bias` (using cuDNN dense causal fast-path when
/// `sk <= (top_k_blocks + 1) * kpool - 1`).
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
    let Some(ref qsa) = c.qsa else {
        return gated_full_attn_with_bias(b, kv_layer, n, p, kv, attn_cfg, None, 0);
    };
    if !b.has_weight("indexer.q_proj.weight") || !b.has_weight("indexer.k_proj.weight") {
        return gated_full_attn_with_bias(b, kv_layer, n, p, kv, attn_cfg, None, 0);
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
    let iq_norm = qwen35_rms_norm(
        b,
        "indexer.q_norm",
        iq_raw,
        c.rms_norm_eps,
        c.zero_centered_rmsnorm,
    )?;
    let pos_shape = b.shape(p.ids())?;
    let rope_interleaved = pos_shape.len() == 2 && pos_shape[0] == 4;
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
    let mask_dtype = if matches!(b.dtype(n)?, DType::Bf16 | DType::Fp16) {
        DType::Fp16
    } else {
        DType::F32
    };
    let mask_bias = kv.qsa_mask(
        b,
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
            mask_dtype,
        },
    )?;
    gated_full_attn_with_bias(
        b,
        kv_layer,
        n,
        p,
        kv,
        attn_cfg,
        Some(mask_bias),
        qsa.dense_prefix_threshold(),
    )
}

/// MoE routed experts (packed 3D `[E, out, in]` or per-expert fallback) + optional sigmoid-gated
/// shared SwiGLU expert (`ffn_{gate,up,down}_shexp` * `sigmoid(ffn_gate_inp_shexp(x))`).
fn moe_ffn<'g>(b: &Ops<'g>, x: Value<'g>, c: &Qwen4Config) -> AuthorResult<Value<'g>> {
    let x_shape = b.shape(x)?;
    let packed = b.has_weight("ffn_up_exps.weight");
    let keys = if packed {
        MoeKeys {
            router: "ffn_gate_inp".to_owned(),
            expert_prefix: "experts".to_owned(),
            shared_prefix: None,
            gate_proj: "ffn_gate_exps".to_owned(),
            up_proj: "ffn_up_exps".to_owned(),
            down_proj: "ffn_down_exps".to_owned(),
            packed_experts: true,
        }
    } else {
        MoeKeys {
            router: "ffn_gate_inp".to_owned(),
            expert_prefix: "experts".to_owned(),
            shared_prefix: None,
            gate_proj: "ffn_gate".to_owned(),
            up_proj: "ffn_up".to_owned(),
            down_proj: "ffn_down".to_owned(),
            packed_experts: false,
        }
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
            keys,
        },
    )?;

    if c.shared_expert_intermediate_size > 0 && b.has_weight("ffn_up_shexp.weight") {
        let sh_gate = b.linear("ffn_gate_shexp", x, c.shared_expert_intermediate_size)?;
        let sh_up = b.linear("ffn_up_shexp", x, c.shared_expert_intermediate_size)?;
        let mut sh_out = b.linear("ffn_down_shexp", b.silu_mul(sh_gate, sh_up)?, c.hidden_size)?;
        if b.has_weight("ffn_gate_inp_shexp.weight") {
            let sh_scale = b.sigmoid(b.linear("ffn_gate_inp_shexp", x, 1)?)?;
            let sh_scale_exp = b.expand(sh_scale, &x_shape)?;
            sh_out = b.mul(sh_out, sh_scale_exp)?;
        }
        b.add(routed, sh_out)
    } else {
        Ok(routed)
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
    let attn_cfg = c.as_qwen35_attn_cfg();

    let emb = t.embed(o, "token_embd", 1.0)?;
    let emb_shape = o.shape(emb)?;
    let (seq_len, x0) = match emb_shape.as_slice() {
        &[s, d] if d == c.hidden_size => (s, o.reshape(emb, [1, s, c.hidden_size])?),
        &[1, s, d] if d == c.hidden_size => (s, emb),
        other => {
            return Err(AuthorError::InvalidShape {
                op: "qwen4::forward".into(),
                detail: format!(
                    "expected embedding [S, {}] or [1, S, {}], got {other:?}",
                    c.hidden_size, c.hidden_size
                ),
            });
        }
    };
    let x0 = o.tap_layer("embedding", None, x0);

    if c.has_hc() {
        let hc = c.hc_count;
        let d = c.hidden_size;
        let mut res_hc = hc_init_streams(o, x0, seq_len, hc, d)?;

        for i in 0..c.trunk_layers {
            res_hc = o.block(i, "blk", |b| {
                let mut cur = res_hc;
                if let Some(ref ple) = c.ple
                    && c.has_ple_at(i)
                    && b.has_weight("ple_key.weight")
                {
                    cur = ple_block(b, t, kv, i, cur, seq_len, &c, ple)?;
                }
                let (attn_in, attn_inj) = hc_mix(
                    b,
                    "hc_attn",
                    cur,
                    seq_len,
                    hc,
                    c.hc_lowrank,
                    d,
                    c.rms_norm_eps,
                    c.zero_centered_rmsnorm,
                )?;
                let attn_out = if c.is_recurrent(i) {
                    gdn_body_with_gate(b, i, attn_in, kv, &attn_cfg, true)?
                } else {
                    qsa_attn(b, i, attn_in, p, kv, &c, &attn_cfg)?
                };
                cur = hc_combine(b, cur, attn_out, attn_inj, seq_len, hc, d)?;

                let (ffn_in, ffn_inj) = hc_mix(
                    b,
                    "hc_ffn",
                    cur,
                    seq_len,
                    hc,
                    c.hc_lowrank,
                    d,
                    c.rms_norm_eps,
                    c.zero_centered_rmsnorm,
                )?;
                let ffn_out = moe_ffn(b, ffn_in, &c)?;
                hc_combine(b, cur, ffn_out, ffn_inj, seq_len, hc, d)
            })?;

            if !p.needs_logits() {
                let mean_h = hc_stream_mean(o, res_hc, seq_len, hc, d)?;
                let _ = o.tap_layer("l_out", Some(i), mean_h);
            }
        }

        let h_head = hc_head_mix(
            o,
            "output_hc",
            res_hc,
            seq_len,
            hc,
            c.hc_lowrank,
            d,
            c.rms_norm_eps,
            c.zero_centered_rmsnorm,
        )?;
        let h_head = o.tap_layer("result_norm", None, h_head);

        // MTP carry taps `res_hc` flattened to `[1, seq_len, hc * d]` BEFORE `output_hc`, while
        // headless TE encoding exposes `[1, seq_len, d]` stream-mean / head output.
        let carry_full = if c.has_mtp_draft {
            o.reshape(res_hc, [1, seq_len, hc * d])?
        } else {
            h_head
        };
        let (logits, hidden) = if p.needs_logits() {
            let selected = o.gather_rows(h_head, p.outputs(), 1)?;
            let head_key = if o.has_weight("output.weight") {
                "output"
            } else if c.tie_word_embeddings {
                "token_embd"
            } else {
                "output"
            };
            let l = o.linear(head_key, selected, c.vocab_size)?;
            let carry = if p.all_hidden() {
                carry_full
            } else if c.has_mtp_draft {
                o.gather_rows(carry_full, p.outputs(), 1)?
            } else {
                selected
            };
            (Some(l), Some(carry))
        } else {
            (None, Some(h_head))
        };
        Ok(LmOut { logits, hidden })
    } else {
        // Standard single-stream residual fallback (`hc_count <= 1`).
        let mut x = x0;
        for i in 0..c.trunk_layers {
            x = o.block(i, "blk", |b| {
                let n =
                    qwen35_rms_norm(b, "attn_norm", x, c.rms_norm_eps, c.zero_centered_rmsnorm)?;
                let a = if c.is_recurrent(i) {
                    gdn_body_with_gate(b, i, n, kv, &attn_cfg, true)?
                } else {
                    qsa_attn(b, i, n, p, kv, &c, &attn_cfg)?
                };
                let u = b.add(x, a)?;
                let post_key = if b.has_weight("attn_post_norm.weight") {
                    "attn_post_norm"
                } else {
                    "ffn_norm"
                };
                let fn_in =
                    qwen35_rms_norm(b, post_key, u, c.rms_norm_eps, c.zero_centered_rmsnorm)?;
                let mlp = moe_ffn(b, fn_in, &c)?;
                b.add(u, mlp)
            })?;
            x = o.tap_layer("l_out", Some(i), x);
        }
        let h = o.tap_layer(
            "result_norm",
            None,
            qwen35_rms_norm(o, "output_norm", x, c.rms_norm_eps, c.zero_centered_rmsnorm)?,
        );
        let (logits, hidden) = if p.needs_logits() {
            let selected = o.gather_rows(h, p.outputs(), 1)?;
            let head_key = if o.has_weight("output.weight") {
                "output"
            } else if c.tie_word_embeddings {
                "token_embd"
            } else {
                "output"
            };
            let l = o.linear(head_key, selected, c.vocab_size)?;
            let carry = if p.all_hidden() { h } else { selected };
            (Some(l), Some(carry))
        } else {
            (None, Some(h))
        };
        Ok(LmOut { logits, hidden })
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

    let e_raw = t.embed(o, "token_embd", 1.0)?;
    let e_shape = o.shape(e_raw)?;
    let (seq_len, e) = match e_shape.as_slice() {
        &[s, ed] if ed == d => (s, o.reshape(e_raw, [1, s, d])?),
        &[1, s, ed] if ed == d => (s, e_raw),
        other => {
            return Err(AuthorError::InvalidShape {
                op: "qwen4::draft_forward".into(),
                detail: format!("expected draft embed [S, {d}], got {other:?}"),
            });
        }
    };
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

    let res_hc = o.block(c.trunk_layers, "blk", |b| {
        let e_norm = qwen35_rms_norm(b, "nextn.enorm", e, c.rms_norm_eps, c.zero_centered_rmsnorm)?;
        let e_rep = b.expand(b.reshape(e_norm, [seq_len, 1, d])?, &[seq_len, hc, d])?;
        let h_hc = b.reshape(h_prev_3d, [seq_len, hc, d])?;
        let h_norm = grouped_rms_norm(
            b,
            "nextn.hnorm",
            h_hc,
            hc,
            d,
            c.rms_norm_eps,
            c.zero_centered_rmsnorm,
        )?;
        let eh = b.concat(&[e_rep, h_norm], 2)?; // [seq_len, hc, 2*d]
        let mut cur = b.linear("nextn.eh_proj", eh, d)?; // [seq_len, hc, d]

        let (attn_in, attn_inj) = hc_mix(
            b,
            "hc_attn",
            cur,
            seq_len,
            hc,
            c.hc_lowrank,
            d,
            c.rms_norm_eps,
            c.zero_centered_rmsnorm,
        )?;
        let attn_out = qsa_attn(b, 0, attn_in, p, kv, &c, &attn_cfg)?;
        cur = hc_combine(b, cur, attn_out, attn_inj, seq_len, hc, d)?;

        let (ffn_in, ffn_inj) = hc_mix(
            b,
            "hc_ffn",
            cur,
            seq_len,
            hc,
            c.hc_lowrank,
            d,
            c.rms_norm_eps,
            c.zero_centered_rmsnorm,
        )?;
        let ffn_out = moe_ffn(b, ffn_in, &c)?;
        hc_combine(b, cur, ffn_out, ffn_inj, seq_len, hc, d)
    })?;

    let head_prefix = if o.has_weight("nextn.hc_head_norm.weight") {
        "nextn.hc_head"
    } else {
        "output_hc"
    };
    let h_head = hc_head_mix(
        o,
        head_prefix,
        res_hc,
        seq_len,
        hc,
        c.hc_lowrank,
        d,
        c.rms_norm_eps,
        c.zero_centered_rmsnorm,
    )?;
    let carry = o.reshape(res_hc, [1, seq_len, hc_dim])?;
    let logits = if p.needs_logits() {
        let selected = o.gather_rows(h_head, p.outputs(), 1)?;
        let head_key = if o.has_weight("output.weight") {
            "output"
        } else if c.tie_word_embeddings {
            "token_embd"
        } else {
            "output"
        };
        Some(o.linear(head_key, selected, c.vocab_size)?)
    } else {
        None
    };
    let hidden = if p.all_hidden() || !p.needs_logits() {
        Some(carry)
    } else {
        Some(o.gather_rows(carry, p.outputs(), 1)?)
    };
    Ok(LmOut { logits, hidden })
}

/// Exported linked Qwen-4 (`qwen4exp`) [`Lm`] model (HC + host-resident PLE + GDN sigmoid + QSA +
/// MoE + sigmoid-gated shared expert + Qwen3-VL vision tower + optional `ShiftedOwnKv` MTP draft).
pub const MODEL: Lm = Lm {
    forward,
    media: Some(MediaModel {
        layout: crate::qwen3_vl::vl_layout,
        encode: crate::qwen3_vl::vision_tower,
    }),
    draft: Some(Draft {
        run: draft_forward,
        mode: DraftMode::ShiftedOwnKv,
        // A saved prefix doesn't hold its QSA index caches.
        auto: false,
    }),
};

// ============================================================================
// Serde Defaults
// ============================================================================

const fn default_full_attention_interval() -> usize {
    4
}
const fn default_qwen4_mrope_sections() -> [i32; 4] {
    [11, 11, 10, 0]
}
const fn default_qwen4_rope_theta() -> f32 {
    10_000_000.0
}
const fn default_eps() -> f32 {
    1e-6
}
const fn default_conv_kernel() -> usize {
    4
}
const fn default_hc_count() -> usize {
    4
}
const fn default_hc_lowrank() -> usize {
    256
}
const fn default_true() -> bool {
    true
}
fn default_ple_layers() -> Vec<usize> {
    vec![1]
}
const fn default_ple_ngram_size() -> usize {
    3
}
const fn default_ple_heads_per_ngram() -> usize {
    8
}
const fn default_ple_embd_dim() -> usize {
    128
}
const fn default_ple_conv_kernel() -> usize {
    4
}
const fn default_qwen4_eos_id() -> u32 {
    248_044
}
const fn default_qsa_heads() -> usize {
    4
}
const fn default_qsa_dim() -> usize {
    128
}
const fn default_qsa_kpool() -> usize {
    4
}
const fn default_qsa_top_k_tokens() -> usize {
    2048
}
const fn default_qsa_rotary_dim() -> usize {
    64
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
