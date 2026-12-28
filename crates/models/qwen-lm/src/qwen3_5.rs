//! Qwen3.5 hybrid Gated DeltaNet + output-gated full attention + `ShiftedOwnKv` NextN MTP draft
//! head (`cr-445` Milestone 3).
//!
//! Direct port of `llama.cpp b13235` `src/models/qwen35.cpp`:
//! - Hybrid trunk (`0..trunk_layers`, strictly excluding NextN blocks):
//!   - **Recurrent layers** (Gated DeltaNet, `LLM-API-REVIEW-CODEX.md` §3 [E]):
//!     `qkvz` + `beta`/`alpha` -> `sigmoid(beta)` & `ssm_a * softplus(alpha + ssm_dt.bias)` ->
//!     `kv.history(b, i, "qkv", raw, conv_kernel - 1)` -> valid depthwise conv1d + SiLU ->
//!     unit L2 normalization `scale(unweighted_rms(., eps / d), 1 / sqrt(d))` on `q`/`k` ->
//!     `kv.delta_net` -> `rms("ssm_norm", y) * silu(z)` -> `ssm_out`.
//!   - **Full attention layers** (`gated_full`):
//!     per-head split `attn_q` -> `(q, gate)`, per-head RMSNorm on `q`/`k`, partial interleaved
//!     3-axis M-RoPE, `kv.attend(..., Cache::Full, ...)`, multiply by `sigmoid(gate)` BEFORE
//!     `attn_output`.
//!   - Returns `LmOut { logits, hidden: Some(carry_rows(p, h)) }`, preserving
//!     ALL valid target carries when `p.all_hidden()` is true (feeding a shifted draft!).
//! - **`ShiftedOwnKv` NextN MTP draft head** (`draft_forward`, `qwen35.cpp:521-696`):
//!   `concat_last(rms("nextn.enorm", embed), rms("nextn.hnorm", h_prev))` -> `nextn.eh_proj` ->
//!   `gated_full` on **private draft KV layer 0** (physical weights in block `trunk_layers`) ->
//!   SwiGLU -> shared head norm -> optional logits (omitted on headless draft catch-up!).
//! - **With experts** (`cozy.qwen3_5_moe.lm/1`, `src/models/qwen35moe.cpp`): the same trunk and head, each layer's SwiGLU replaced by
//!   the mixture that Qwen4 has (`common::moe_ffn`).
//!
//! Strictly `#![forbid(unsafe_code)]` and depends only on `strassen::prelude::*` + `serde`.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use strassen::llm::prelude::*;
use strassen::prelude::*;

use crate::common::{
    MoeConfig, default_conv_kernel, default_eps, default_full_attention_interval,
    default_mrope_11_11_10, default_rope_theta_10m, default_true, embed_3d, final_norm_with_taps, first_weight_stem,
    hf_text_obj, moe_ffn, opt_bool, opt_f32, opt_usize, parse_hf_json_root, parse_max_position_embeddings,
    parse_mrope_sections, parse_mtp_draft_flag, parse_partial_rotary_dim, parse_rope_theta,
    parse_tie_word_embeddings, post_attn_norm_key, req_usize, resolve_lm_head_key, rms_norm_qwen,
    rope_is_interleaved, says_gguf_values, swiglu,
};

/// Optional NextN / MTP draft-head weight-table and reduced-vocabulary (`d2t`) overrides.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Qwen35NextnConfig {
    /// Draft token embedding table key (defaults to target `"token_embd"` when `None`).
    #[serde(default)]
    pub embed_table: Option<String>,
    /// Draft language-model head key (defaults to target `"output"` when `None`).
    #[serde(default)]
    pub shared_head: Option<String>,
    /// Trimmed draft vocabulary size when a reduced head + `d2t` table is used (`None` => full `vocab_size`).
    #[serde(default)]
    pub draft_vocab_size: Option<usize>,
    /// Optional draft-to-target vocabulary scatter map key (e.g. `"nextn.d2t"`).
    #[serde(default)]
    pub d2t_key: Option<String>,
    /// When `true` (upstream `llama.cpp` convention), `target_id = draft_idx + d2t[draft_idx]`;
    /// when `false`, `target_id = d2t[draft_idx]`.
    #[serde(default = "default_true")]
    pub d2t_is_delta: bool,
}

/// Validated Qwen3.5 hybrid trunk + NextN MTP draft configuration (`SlotConfig`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Qwen35Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    /// Number of trunk decoder layers (strictly excludes the NextN draft block at `trunk_layers`).
    pub trunk_layers: usize,
    /// Stride between full-attention layers when `layer_is_recurrent` is empty (default `4`:
    /// layers `0,1,2` recurrent GDN, layer `3` gated full attention, etc.).
    #[serde(default = "default_full_attention_interval")]
    pub full_attention_interval: usize,
    /// Optional explicit per-layer recurrent mask (`len == trunk_layers`). Overrides
    /// `full_attention_interval` when non-empty.
    #[serde(default)]
    pub layer_is_recurrent: Vec<bool>,
    /// Full-attention query head count.
    pub heads: usize,
    /// Full-attention KV head count.
    pub kv_heads: usize,
    /// Full-attention head dimension (e.g. `256`).
    pub head_dim: usize,
    /// Active partial rotary dimension for `gated_full` (e.g. `64` = 25% of `256`).
    pub partial_rotary_dim: usize,
    /// Interleaved 3-axis M-RoPE sections `[T, H, W, 0]` (default `[11, 11, 10, 0]`, sum = `32`).
    #[serde(default = "default_mrope_11_11_10")]
    pub mrope_sections: [i32; 4],
    #[serde(default = "default_rope_theta_10m")]
    pub rope_theta: f32,
    pub intermediate_size: usize,
    /// Every layer's experts, in place of its SwiGLU; `None` in the plain model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moe: Option<MoeConfig>,
    #[serde(default = "default_eps")]
    pub rms_norm_eps: f32,
    /// Whether trunk/NextN RMSNorm weights use zero-centered `(1 + w)` scaling (`false` for
    /// llama.cpp-imported logical tensors where `+1` is already folded; `true` for raw HF tensors).
    /// Note: `ssm_norm` in GDN is ALWAYS plain `w`, never zero-centered.
    #[serde(default)]
    pub zero_centered_rmsnorm: bool,
    /// Whether Gated DeltaNet Q/K heads expand via HuggingFace grouped `repeat_interleave`
    /// (`v_head / (Hv / Hk)`, `true` for raw HF / HF-keyed `.cozytensors` checkpoints where
    /// `Hv > Hk`, e.g. Qwen3.5-9B `Hk=16, Hv=32` and 27B `Hk=16, Hv=48`) vs GGML interleaved
    /// modulo (`v_head % Hk`, `false` for `llama.cpp`-converted GGUF files where
    /// `_LinearAttentionVReorderBase` already permuted V/Z/A/B/out_proj heads).
    #[serde(default)]
    pub gdn_repeat_interleave: bool,
    /// Causal depthwise Conv1d kernel size for Gated DeltaNet (default `4`, history `keep = 3`).
    #[serde(default = "default_conv_kernel")]
    pub conv_kernel: usize,
    /// Gated DeltaNet Q/K head count (`Hk`).
    pub delta_net_k_heads: usize,
    /// Gated DeltaNet V head count (`Hv`, must satisfy `Hv % Hk == 0`).
    pub delta_net_v_heads: usize,
    /// Gated DeltaNet per-head dimension (`d`, e.g. `128`).
    pub delta_net_head_dim: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// Whether this checkpoint includes a trained NextN MTP draft block at layer `trunk_layers`.
    #[serde(default)]
    pub has_mtp_draft: bool,
    /// Optional NextN table/head/d2t overrides.
    #[serde(default)]
    pub nextn: Option<Qwen35NextnConfig>,
    /// Optional maximum context window (`max_position_embeddings` / `context_length`) enforced
    /// upfront before prefill & KV allocation (`cr-445`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_position_embeddings: Option<usize>,
    /// Optional bundled Qwen3.5 multimodal vision tower config (shares Qwen3-VL ViT).
    #[serde(default)]
    pub vision: Option<crate::qwen3_vl::Qwen3VlVisionConfig>,
}

impl Qwen35Config {
    /// Parse a standard HuggingFace Qwen3.5 `config.json` (nested `text_config` or flat root)
    /// into a validated [`Qwen35Config`]. Its `cozy_gguf_canonical` says which form the weights' values have (absent:
    /// Hugging Face's).
    pub fn from_hf_config_json(bytes: &[u8]) -> AuthorResult<Self> {
        const OP: &str = "qwen3_5::Qwen35Config::from_hf_config_json";
        let root = parse_hf_json_root(bytes, OP)?;
        let root_obj = root.as_object().expect("validated object");
        let text_obj = hf_text_obj(root_obj, false);

        let hidden_size = req_usize(text_obj, "hidden_size", OP)?;
        let heads = req_usize(text_obj, "num_attention_heads", OP)?;
        let head_dim = opt_usize(text_obj, "head_dim").unwrap_or(256);
        let layer_is_recurrent: Vec<bool> = text_obj
            .get("layer_types")
            .and_then(serde_json::Value::as_array)
            .map(|arr| {
                arr.iter()
                    .map(|v| v.as_str() == Some("linear_attention"))
                    .collect()
            })
            .unwrap_or_default();
        let delta_net_k_heads = opt_usize(text_obj, "linear_num_key_heads").unwrap_or(heads);
        let gguf_values = says_gguf_values(root_obj);

        let cfg = Self {
            vocab_size: req_usize(text_obj, "vocab_size", OP)?,
            hidden_size,
            trunk_layers: req_usize(text_obj, "num_hidden_layers", OP)?,
            full_attention_interval: opt_usize(text_obj, "full_attention_interval").unwrap_or(4),
            layer_is_recurrent,
            heads,
            kv_heads: opt_usize(text_obj, "num_key_value_heads").unwrap_or(heads),
            head_dim,
            partial_rotary_dim: parse_partial_rotary_dim(text_obj, head_dim),
            mrope_sections: parse_mrope_sections(text_obj, default_mrope_11_11_10()),
            rope_theta: parse_rope_theta(text_obj, root_obj, 10_000_000.0),
            // Transformers' own config of the model with experts has none.
            intermediate_size: opt_usize(text_obj, "intermediate_size")
                .or_else(|| opt_usize(text_obj, "moe_intermediate_size"))
                .map_or_else(|| req_usize(text_obj, "intermediate_size", OP), Ok)?,
            moe: None,
            rms_norm_eps: opt_f32(text_obj, "rms_norm_eps").unwrap_or(1e-6),
            zero_centered_rmsnorm: !gguf_values,
            gdn_repeat_interleave: !gguf_values,
            conv_kernel: opt_usize(text_obj, "linear_conv_kernel_dim").unwrap_or(4),
            delta_net_k_heads,
            delta_net_v_heads: opt_usize(text_obj, "linear_num_value_heads")
                .unwrap_or(delta_net_k_heads),
            delta_net_head_dim: opt_usize(text_obj, "linear_key_head_dim")
                .or_else(|| opt_usize(text_obj, "linear_value_head_dim"))
                .unwrap_or(128),
            tie_word_embeddings: parse_tie_word_embeddings(text_obj, root_obj),
            has_mtp_draft: parse_mtp_draft_flag(text_obj, root_obj),
            nextn: None,
            max_position_embeddings: parse_max_position_embeddings(text_obj, root_obj),
            vision: crate::qwen3_vl::Qwen3VlVisionConfig::from_hf_root_json(root_obj, hidden_size)?,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// [`Self::from_hf_config_json`] of the model with experts. Only its architecture says so: plain models state a count of experts too.
    pub fn from_hf_moe_config_json(bytes: &[u8]) -> AuthorResult<Self> {
        const OP: &str = "qwen3_5::Qwen35Config::from_hf_moe_config_json";
        let root = parse_hf_json_root(bytes, OP)?;
        let text = hf_text_obj(root.as_object().expect("validated object"), false);
        let hidden = req_usize(text, "moe_intermediate_size", OP)?;
        let moe = MoeConfig {
            experts: req_usize(text, "num_experts", OP)?,
            top_k: req_usize(text, "num_experts_per_tok", OP)?,
            hidden,
            shared_hidden: opt_usize(text, "shared_expert_intermediate_size").unwrap_or(hidden),
            renorm: opt_bool(text, "norm_topk_prob").unwrap_or(true),
        };
        let cfg = Self { moe: Some(moe), ..Self::from_hf_config_json(bytes)? };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate all structural invariants of Qwen3.5 before recording.
    pub fn validate(&self) -> AuthorResult<()> {
        if self.vocab_size == 0
            || self.hidden_size == 0
            || self.trunk_layers == 0
            || self.heads == 0
            || self.kv_heads == 0
            || self.head_dim == 0
            || self.intermediate_size == 0
        {
            return Err(AuthorError::InvalidOp {
                op: "Qwen35Config::validate".into(),
                detail: "all core Qwen35Config dimensions must be > 0".into(),
            });
        }
        if let Some(m) = &self.moe
            && (m.hidden == 0 || m.top_k == 0 || m.top_k > m.experts)
        {
            return Err(AuthorError::InvalidOp {
                op: "Qwen35Config::validate".into(),
                detail: format!("{} of {} experts of width {}", m.top_k, m.experts, m.hidden),
            });
        }
        if !self.heads.is_multiple_of(self.kv_heads) {
            return Err(AuthorError::InvalidOp {
                op: "Qwen35Config::validate".into(),
                detail: format!(
                    "heads ({}) must be divisible by kv_heads ({})",
                    self.heads, self.kv_heads
                ),
            });
        }
        if self.full_attention_interval == 0 {
            return Err(AuthorError::InvalidOp {
                op: "Qwen35Config::validate".into(),
                detail: "full_attention_interval must be >= 1".into(),
            });
        }
        if !self.layer_is_recurrent.is_empty() && self.layer_is_recurrent.len() != self.trunk_layers
        {
            return Err(AuthorError::InvalidOp {
                op: "Qwen35Config::validate".into(),
                detail: format!(
                    "layer_is_recurrent len ({}) != trunk_layers ({})",
                    self.layer_is_recurrent.len(),
                    self.trunk_layers
                ),
            });
        }
        if self.partial_rotary_dim == 0
            || self.partial_rotary_dim > self.head_dim
            || !self.partial_rotary_dim.is_multiple_of(2)
        {
            return Err(AuthorError::InvalidOp {
                op: "Qwen35Config::validate".into(),
                detail: format!(
                    "partial_rotary_dim ({}) must be even and in 2..={}",
                    self.partial_rotary_dim, self.head_dim
                ),
            });
        }
        let section_sum: i64 = self.mrope_sections.iter().map(|&s| i64::from(s)).sum();
        if self.mrope_sections.iter().any(|&s| s < 0)
            || section_sum > (self.partial_rotary_dim / 2) as i64
        {
            return Err(AuthorError::InvalidOp {
                op: "Qwen35Config::validate".into(),
                detail: format!(
                    "mrope_sections {:?} sum ({section_sum}) exceeds partial_rotary_dim/2 ({})",
                    self.mrope_sections,
                    self.partial_rotary_dim / 2
                ),
            });
        }
        if self.conv_kernel == 0
            || self.delta_net_k_heads == 0
            || self.delta_net_v_heads == 0
            || self.delta_net_head_dim == 0
            || !self
                .delta_net_v_heads
                .is_multiple_of(self.delta_net_k_heads)
        {
            return Err(AuthorError::InvalidOp {
                op: "Qwen35Config::validate".into(),
                detail: format!(
                    "invalid GDN geometry conv_kernel={}, Hk={}, Hv={}, d={}",
                    self.conv_kernel,
                    self.delta_net_k_heads,
                    self.delta_net_v_heads,
                    self.delta_net_head_dim
                ),
            });
        }
        if let Some(ref nx) = self.nextn
            && let Some(dv) = nx.draft_vocab_size
            && (dv == 0 || dv > self.vocab_size)
        {
            return Err(AuthorError::InvalidOp {
                op: "Qwen35Config::validate".into(),
                detail: format!(
                    "nextn.draft_vocab_size ({dv}) must be in 1..={}",
                    self.vocab_size
                ),
            });
        }
        if let Some(ref v) = self.vision {
            v.validate()?;
        }
        Ok(())
    }

    /// True iff trunk layer `layer` is a Gated DeltaNet recurrent layer (`false` => `gated_full`).
    #[inline]
    pub fn is_recurrent(&self, layer: usize) -> bool {
        if let Some(&flag) = self.layer_is_recurrent.get(layer) {
            flag
        } else {
            !(layer + 1).is_multiple_of(self.full_attention_interval.max(1))
        }
    }

    /// Flattened GDN Q/K width (`Hk * d`).
    #[inline]
    pub const fn gdn_key_dim(&self) -> usize {
        self.delta_net_k_heads * self.delta_net_head_dim
    }

    /// Flattened GDN V / gate Z width (`Hv * d`).
    #[inline]
    pub const fn gdn_value_dim(&self) -> usize {
        self.delta_net_v_heads * self.delta_net_head_dim
    }

    /// Flattened pre-conv QKV width (`2 * Hk * d + Hv * d`).
    #[inline]
    pub const fn gdn_qkv_dim(&self) -> usize {
        2 * self.gdn_key_dim() + self.gdn_value_dim()
    }

    /// NextN token embedding table name (falls back to target `"token_embd"`).
    #[inline]
    pub fn nextn_table_or_target(&self) -> &str {
        self.nextn
            .as_ref()
            .and_then(|n| n.embed_table.as_deref())
            .unwrap_or("token_embd")
    }

    /// NextN shared language-head name (falls back to target `"output"`).
    #[inline]
    pub fn shared_head_or_target(&self) -> &str {
        self.nextn
            .as_ref()
            .and_then(|n| n.shared_head.as_deref())
            .unwrap_or("output")
    }

    /// Effective draft projection width (`nextn.draft_vocab_size`, or full `vocab_size`).
    #[inline]
    pub fn draft_vocab_size(&self) -> usize {
        self.nextn
            .as_ref()
            .and_then(|n| n.draft_vocab_size)
            .unwrap_or(self.vocab_size)
    }

    /// True iff the NextN head uses a reduced vocabulary requiring `d2t` scatter to target IDs.
    #[inline]
    pub fn uses_d2t_scatter(&self) -> bool {
        self.nextn.as_ref().is_some_and(|n| {
            n.d2t_key.is_some() || n.draft_vocab_size.is_some_and(|dv| dv < self.vocab_size)
        })
    }
}

// ============================================================================
// Shared Hybrid Attention Blocks (Gated DeltaNet & Output-Gated Full Attention)
// ============================================================================

/// Shared Gated DeltaNet recurrent layer body for Qwen3.5 (`use_sigmoid_gate = false`: `silu(z)`)
/// and Qwen4Exp (`use_sigmoid_gate = true`: `sigmoid(z)`, `qwen4exp.cpp:723-733`).
pub(crate) fn gdn_body_with_gate<'g>(
    b: &Ops<'g>,
    layer: usize,
    n: Value<'g>,
    kv: &mut Kv<'g>,
    c: &Qwen35Config,
    use_sigmoid_gate: bool,
) -> AuthorResult<Value<'g>> {
    let n_shape = b.shape(n)?;
    let n_dtype = b.dtype(n)?;
    let is_3d = n_shape.len() == 3;
    let (batch, seq_len) = if is_3d {
        (n_shape[0], n_shape[1])
    } else {
        (1usize, n_shape[0])
    };
    let last_ax = n_shape.len() - 1;
    let hk = c.delta_net_k_heads;
    let hv = c.delta_net_v_heads;
    let d = c.delta_net_head_dim;
    let key_dim = c.gdn_key_dim();
    let val_dim = c.gdn_value_dim();
    let qkv_dim = c.gdn_qkv_dim();

    // 1. `qkvz` projection (fused `attn_qkvz` / `attn_qkv_gate` or separate `qkv` + `z` gate).
    let (raw, z) = if b.has_weight("attn_qkvz.weight") || b.has_weight("attn_qkv_gate.weight") {
        let fused_key = first_weight_stem(b, &["attn_qkvz"], "attn_qkv_gate");
        let qkvz = b.linear(fused_key, n, qkv_dim + val_dim)?;
        (b.slice(qkvz, last_ax, 0, qkv_dim)?, b.slice(qkvz, last_ax, qkv_dim, val_dim)?)
    } else {
        let raw = b.linear(first_weight_stem(b, &["attn_qkv"], "in_proj_qkv"), n, qkv_dim)?;
        let z = b.linear(first_weight_stem(b, &["attn_gate"], "in_proj_z"), n, val_dim)?;
        (raw, z)
    };

    // 2. `beta` and `alpha` projections (fused `ssm_ba` / `ssm_beta_alpha` or separate `beta` + `alpha`).
    let (beta_raw, alpha) =
        if b.has_weight("ssm_ba.weight") || b.has_weight("ssm_beta_alpha.weight") {
            let ba = b.linear(first_weight_stem(b, &["ssm_ba"], "ssm_beta_alpha"), n, 2 * hv)?;
            (b.slice(ba, last_ax, 0, hv)?, b.slice(ba, last_ax, hv, hv)?)
        } else {
            let beta_raw = b.linear(first_weight_stem(b, &["ssm_beta"], "in_proj_b"), n, hv)?;
            let alpha = b.linear(first_weight_stem(b, &["ssm_alpha"], "in_proj_a"), n, hv)?;
            (beta_raw, alpha)
        };

    // Keep GDN decay gate `g`, update rate `beta`, and unit-L2 normalized `q`/`k` strictly in
    // `F32` into `DeltaNet` across BOTH prefill and decode (`cr-672` [P1-5], matching HF
    // `modeling_qwen3_5.py:433-651`, `llama.cpp`, and `Pass F_GDN_F32`). On decode (`rows <= 8`),
    // `Pass F_GDN_DECAY` and `Pass F_GDN_F32` fold these casts away with zero overhead.
    let beta_in = if n_dtype != DType::F32 {
        b.cast(beta_raw, DType::F32)?
    } else {
        beta_raw
    };
    let beta = b.sigmoid(beta_in)?;
    let alpha_f32 = if n_dtype != DType::F32 {
        b.cast(alpha, DType::F32)?
    } else {
        alpha
    };
    let gate = if b.has_weight("ssm_a_log") {
        // HF Qwen3.5 stores raw `A_log`: `gate = -exp(A_log) * softplus(alpha + dt_bias)`.
        b.gdn_decay_gate(alpha_f32, "ssm_a_log", "ssm_dt.bias")?
    } else {
        // GGUF Qwen3.5 stores pre-exponentiated negative `ssm_a = -exp(A_log)` in F32; never
        // downcast `ssm_dt.bias` or `ssm_a` to BF16!
        let alpha_shape = b.shape(alpha_f32)?;
        let mut param_shape = vec![1usize; alpha_shape.len()];
        param_shape[alpha_shape.len() - 1] = hv;

        let dt_bias = b.weight_tensor("ssm_dt.bias", &[hv], DType::F32)?;
        let dt_bias = b.expand(b.reshape(dt_bias, param_shape.clone())?, &alpha_shape)?;
        let ssm_a = b.weight_tensor("ssm_a", &[hv], DType::F32)?;
        let ssm_a = b.expand(b.reshape(ssm_a, param_shape)?, &alpha_shape)?;

        let sp = b.softplus(b.add(alpha_f32, dt_bias)?)?;
        b.mul(ssm_a, sp)?
    };

    // 3. Pre-convolution rolling history `[keep + seq_len, qkv_dim]` (`keep = conv_kernel - 1`).
    let keep = c.conv_kernel.saturating_sub(1);
    let w = kv.history(b, layer, "qkv", raw, keep)?;
    let total_t = keep + seq_len;

    // 4. Valid depthwise 1D convolution via `conv2d_grouped(groups = qkv_dim, kernel = [1, K])` + SiLU.
    let w_3d = b.reshape(w, [batch, total_t, qkv_dim])?;
    let w_nchw = b.reshape(b.permute(w_3d, &[0, 2, 1])?, [batch, qkv_dim, 1, total_t])?;
    let conv_out = b.conv2d_grouped(
        "ssm_conv1d",
        w_nchw,
        qkv_dim,
        [1, c.conv_kernel],
        [1, 1],
        [0, 0],
        qkv_dim,
        BiasMode::None,
    )?;
    let conv_3d = b.permute(b.reshape(conv_out, [batch, qkv_dim, seq_len])?, &[0, 2, 1])?;
    let conv_act = b.silu(conv_3d)?;

    // 5. Split `(q, k, v)` and apply exact unit-L2 normalization to `q` and `k`:
    //    `scale(unweighted_rms(x, eps / d), 1 / sqrt(d)) == x / sqrt(sum(x^2) + eps)`.
    let q_flat = b.slice(conv_act, 2, 0, key_dim)?;
    let k_flat = b.slice(conv_act, 2, key_dim, key_dim)?;
    let v_flat = b.slice(conv_act, 2, 2 * key_dim, val_dim)?;

    let q_heads = b.reshape(q_flat, [batch, seq_len, hk, d])?;
    let k_heads = b.reshape(k_flat, [batch, seq_len, hk, d])?;
    let v_heads = b.reshape(v_flat, [batch, seq_len, hv, d])?;

    let q_heads_f32 = if n_dtype != DType::F32 {
        b.cast(q_heads, DType::F32)?
    } else {
        q_heads
    };
    let k_heads_f32 = if n_dtype != DType::F32 {
        b.cast(k_heads, DType::F32)?
    } else {
        k_heads
    };
    let eps_over_d = c.rms_norm_eps / (d as f32);
    let inv_sqrt_d = 1.0_f32 / (d as f32).sqrt();
    let q_norm = b.scale(b.rms_norm("gdn_q_norm", q_heads_f32, eps_over_d)?, inv_sqrt_d)?;
    let k_norm = b.scale(b.rms_norm("gdn_k_norm", k_heads_f32, eps_over_d)?, inv_sqrt_d)?;

    // HF Qwen3.5 grouped value attention (`modeling_qwen3_5.py:370`) repeats each Q/K head across
    // `Hv / Hk` consecutive V heads (`h_k = h_v / ratio`), whereas GGML `gated_delta_net` indexes
    // `h_k = h_v % Hk` (relying on GGUF conversion permuting V/Z/A/B/out_proj). Expanding Q/K
    // via rank-3 `reshape -> expand -> reshape` makes `Hv == Hk` inside `kv.delta_net` so both
    // CPU and CUDA (`ggml_gdn` / `ggml_gdn_mma`) match HF weights bit-for-bit!
    let (q_gdn, k_gdn) = if c.gdn_repeat_interleave && hv > hk {
        let ratio = hv / hk;
        let flat_k = batch * seq_len * hk;
        let q_rep = b.reshape(
            b.expand(b.reshape(q_norm, [flat_k, 1, d])?, &[flat_k, ratio, d])?,
            [batch, seq_len, hv, d],
        )?;
        let k_rep = b.reshape(
            b.expand(b.reshape(k_norm, [flat_k, 1, d])?, &[flat_k, ratio, d])?,
            [batch, seq_len, hv, d],
        )?;
        (q_rep, k_rep)
    } else {
        (q_norm, k_norm)
    };

    let gate_3d = b.reshape(gate, [batch, seq_len, hv])?;
    let beta_3d = b.reshape(beta, [batch, seq_len, hv])?;

    // 6. Gated DeltaNet recurrent attention (`y = S'^T q / sqrt(d)`).
    let y = kv.delta_net(
        b,
        layer,
        &DeltaNet {
            q: q_gdn,
            k: k_gdn,
            v: v_heads,
            gate: gate_3d,
            beta: beta_3d,
        },
    )?;

    // 7. Per-head plain RMSNorm (`ssm_norm`, NEVER zero-centered) * `silu(z)` -> `ssm_out`.
    let y_norm = b.rms_norm_weighted("ssm_norm", y, c.rms_norm_eps)?;
    let z_heads = b.reshape(z, [batch, seq_len, hv, d])?;
    let z_gate = if use_sigmoid_gate {
        b.sigmoid(z_heads)?
    } else {
        b.silu(z_heads)?
    };
    let gated = b.mul(y_norm, z_gate)?;
    let flat = if is_3d {
        b.reshape(gated, [batch, seq_len, val_dim])?
    } else {
        b.reshape(gated, [seq_len, val_dim])?
    };
    b.linear("ssm_out", flat, c.hidden_size)
}

/// Exact Qwen3.5 output-gated full attention (`qwen35.cpp`, `LLM-API-REVIEW-CODEX.md` §3):
/// - `attn_q` projects `[2 * heads * head_dim]`, split **per head** into `(q, gate)`!
/// - Per-head RMSNorm on `q` (`attn_q_norm`) and `k` (`attn_k_norm`).
/// - Partial interleaved 3-axis M-RoPE (`rot_dim = c.partial_rotary_dim`, `sections = c.mrope_sections`).
/// - `kv.attend(b, kv_layer, Cache::Full, q, Some((k, v)), &attn)`.
/// - Multiply attention output by `sigmoid(gate)` BEFORE `attn_output`.
fn gated_full_attn<'g>(
    b: &Ops<'g>,
    kv_layer: usize,
    n: Value<'g>,
    p: &Pos<'g>,
    kv: &mut Kv<'g>,
    c: &Qwen35Config,
) -> AuthorResult<Value<'g>> {
    gated_full_attn_with_select(b, kv_layer, n, p, kv, c, None, 0, 0)
}

/// Shared output-gated full attention with optional compact QSA sparse block selection.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gated_full_attn_with_select<'g>(
    b: &Ops<'g>,
    kv_layer: usize,
    n: Value<'g>,
    p: &Pos<'g>,
    kv: &mut Kv<'g>,
    c: &Qwen35Config,
    select_blocks: Option<Value<'g>>,
    select_block_size: usize,
    mask_dense_up_to: usize,
) -> AuthorResult<Value<'g>> {
    let n_shape = b.shape(n)?;
    let is_3d = n_shape.len() == 3;
    let (batch, seq_len) = if is_3d {
        (n_shape[0], n_shape[1])
    } else {
        (1usize, n_shape[0])
    };
    let q_dim = c.heads * c.head_dim;
    let kv_dim = c.kv_heads * c.head_dim;

    // Per-head split of `attn_q` (`[.., heads, 2, head_dim]`) into `q` and output `gate`.
    let q_and_gate = b.linear_opt_bias("attn_q", n, 2 * q_dim)?;
    let qg_5d = b.reshape(q_and_gate, [batch, seq_len, c.heads, 2, c.head_dim])?;
    let q = b.reshape(
        b.slice(qg_5d, 3, 0, 1)?,
        [batch, seq_len, c.heads, c.head_dim],
    )?;
    let gate = b.reshape(
        b.slice(qg_5d, 3, 1, 1)?,
        [batch, seq_len, c.heads, c.head_dim],
    )?;

    let k = b.reshape(
        b.linear_opt_bias("attn_k", n, kv_dim)?,
        [batch, seq_len, c.kv_heads, c.head_dim],
    )?;
    let v = b.reshape(
        b.linear_opt_bias("attn_v", n, kv_dim)?,
        [batch, seq_len, c.kv_heads, c.head_dim],
    )?;

    let q = rms_norm_qwen(b, "attn_q_norm", q, c.rms_norm_eps, c.zero_centered_rmsnorm)?;
    let k = rms_norm_qwen(b, "attn_k_norm", k, c.rms_norm_eps, c.zero_centered_rmsnorm)?;

    let rope_interleaved = rope_is_interleaved(b, p)?;
    let q = b.rope_pos_sections(
        q,
        p.ids(),
        c.partial_rotary_dim,
        rope_interleaved,
        c.rope_theta,
        c.mrope_sections,
    )?;
    let k = b.rope_pos_sections(
        k,
        p.ids(),
        c.partial_rotary_dim,
        rope_interleaved,
        c.rope_theta,
        c.mrope_sections,
    )?;

    let causal_seq = p.seq(MediaAttention::Causal);
    let mut attn = Attn::new(c.heads, c.kv_heads, c.head_dim);
    attn.scale = Some(1.0_f32 / (c.head_dim as f32).sqrt());
    attn.causal = Causal::BottomRight;
    attn.segments = Some((causal_seq, causal_seq));
    if let Some(blocks) = select_blocks {
        attn.select = Some(blocks);
    }

    let y = kv.attend_with_dense_threshold(
        b,
        kv_layer,
        Cache::Full,
        q,
        Some((k, v)),
        &attn,
        select_block_size,
        mask_dense_up_to,
    )?;
    let gated_y = b.mul(y, b.sigmoid(gate)?)?;
    let flat = if is_3d {
        b.reshape(gated_y, [batch, seq_len, q_dim])?
    } else {
        b.reshape(gated_y, [seq_len, q_dim])?
    };
    b.linear_opt_bias("attn_output", flat, c.hidden_size)
}

/// A layer's SwiGLU, or its experts.
fn ffn<'g>(b: &Ops<'g>, x: Value<'g>, c: &Qwen35Config) -> AuthorResult<Value<'g>> {
    match &c.moe {
        Some(moe) => {
            let shared = ["ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight", "ffn_gate_inp_shexp.weight"];
            if let Some(lacks) = shared.iter().find(|key| moe.shared_hidden > 0 && !b.has_weight(key)) {
                return Err(AuthorError::InvalidOp {
                    op: "qwen3_5::ffn".into(),
                    detail: format!("the config has a shared expert, but a layer lacks {lacks}"),
                });
            }
            moe_ffn(b, x, c.hidden_size, moe)
        }
        None => swiglu(b, x, c.intermediate_size, c.hidden_size),
    }
}

/// Select carry rows returned on `LmOut::hidden`:
/// - When `p.all_hidden()` is true (e.g. target feeding a shifted draft on prefill/verify):
///   preserve ALL valid hidden rows (`h`).
/// - Otherwise when `p.needs_logits()` is true: gather only `p.outputs()`.
/// - Otherwise (headless chunk needing no carry): return `h` (pruned if unused).
fn carry_rows<'g>(
    o: &Ops<'g>,
    p: &Pos<'g>,
    h: Value<'g>,
    seq_axis: usize,
) -> AuthorResult<Value<'g>> {
    if p.all_hidden() || !p.needs_logits() {
        Ok(h)
    } else {
        o.gather_rows(h, p.outputs(), seq_axis)
    }
}

// ============================================================================
// Trunk Forward & NextN `ShiftedOwnKv` Draft Forward (`src/models/qwen35.cpp`)
// ============================================================================

/// Qwen3.5 hybrid trunk forward (`ForwardFn`, exact port of `src/models/qwen35.cpp:155-505`).
pub fn forward<'g>(
    o: &Ops<'g>,
    t: &Toks<'g>,
    p: &Pos<'g>,
    kv: &mut Kv<'g>,
) -> AuthorResult<LmOut<'g>> {
    let c = o.config::<Qwen35Config>()?;
    c.validate()?;

    let (_, _, x0) = embed_3d(o, t, "token_embd", c.hidden_size, c.tie_word_embeddings, false, "qwen3_5::forward")?;
    let mut x = o.tap_layer("embedding", None, x0);

    for i in 0..c.trunk_layers {
        x = o.block(i, "blk", |b| {
            let n = rms_norm_qwen(b, "attn_norm", x, c.rms_norm_eps, c.zero_centered_rmsnorm)?;
            let a = if c.is_recurrent(i) {
                gdn_body_with_gate(b, i, n, kv, &c, false)?
            } else {
                gated_full_attn(b, i, n, p, kv, &c)?
            };
            let u = b.add(x, a)?;
            let fn_in = rms_norm_qwen(
                b,
                post_attn_norm_key(b),
                u,
                c.rms_norm_eps,
                c.zero_centered_rmsnorm,
            )?;
            let mlp = ffn(b, fn_in, &c)?;
            b.add(u, mlp)
        })?;
        x = o.tap_layer("l_out", Some(i), x);
    }

    let h = final_norm_with_taps(o, p, x, c.rms_norm_eps, c.zero_centered_rmsnorm)?;
    // Share ONE `GatherRows` between `logits` and `hidden` when `!p.all_hidden() && p.needs_logits()`
    // so dead `carry_rows` never leaves a second consumer on `output_norm` (unlocking Pass F6b!).
    let (logits, hidden) = if p.needs_logits() {
        let selected = o.gather_rows(h, p.outputs(), 1)?;
        let head_key = resolve_lm_head_key(o, "output", c.tie_word_embeddings);
        let l = o.linear(head_key, selected, c.vocab_size)?;
        let carry = if p.all_hidden() { h } else { selected };
        (Some(l), Some(carry))
    } else {
        (None, Some(carry_rows(o, p, h, 1)?))
    };
    Ok(LmOut { logits, hidden })
}

/// Qwen3.5 `ShiftedOwnKv` NextN MTP draft forward (`DraftFn`, exact port of
/// `src/models/qwen35.cpp:521-696` & `LLM-API-REVIEW-CODEX.md` §3).
///
/// - Pairs token embedding `e` FIRST with previous hidden carry `h_prev` SECOND via separate
///   learned norms `nextn.enorm` and `nextn.hnorm`.
/// - Reads physical weights from block `c.trunk_layers` while writing its private draft KV cache
///   at layer index `0` (strictly isolated from target KV layers!).
/// - Omits logits projection & `d2t` scatter during headless draft catch-up (`!p.needs_logits()`).
pub fn draft_forward<'g>(
    o: &Ops<'g>,
    t: &Toks<'g>,
    h_prev: Value<'g>,
    p: &Pos<'g>,
    kv: &mut Kv<'g>,
) -> AuthorResult<LmOut<'g>> {
    let c = o.config::<Qwen35Config>()?;
    c.validate()?;
    if !c.has_mtp_draft {
        return Err(AuthorError::Unsupported {
            op: "qwen3_5::draft_forward".into(),
            detail: "checkpoint config declares has_mtp_draft = false".into(),
        });
    }

    let (batch, seq_len, e) = embed_3d(
        o,
        t,
        c.nextn_table_or_target(),
        c.hidden_size,
        c.tie_word_embeddings,
        false,
        "qwen3_5::draft_forward",
    )?;
    let h_shape = o.shape(h_prev)?;
    let h_prev_3d = match h_shape.as_slice() {
        &[s, d] if s == seq_len && d == c.hidden_size && batch == 1 => {
            o.reshape(h_prev, [1, seq_len, c.hidden_size])?
        }
        &[b, s, d] if b == batch && s == seq_len && d == c.hidden_size => h_prev,
        other => {
            return Err(AuthorError::InvalidShape {
                op: "qwen3_5::draft_forward".into(),
                detail: format!(
                    "h_prev shape {other:?} must match [({batch},) {seq_len}, {}]",
                    c.hidden_size
                ),
            });
        }
    };
    let (seq_axis, last_axis) = (1usize, 2usize);

    let run_mtp_block =
        |b: &Ops<'g>, kv: &mut Kv<'g>, enorm: &str, hnorm: &str, eh_proj: &str| -> AuthorResult<Value<'g>> {
            let e_norm = rms_norm_qwen(b, enorm, e, c.rms_norm_eps, c.zero_centered_rmsnorm)?;
            let h_norm = rms_norm_qwen(b, hnorm, h_prev_3d, c.rms_norm_eps, c.zero_centered_rmsnorm)?;
            // Token embedding FIRST, previous hidden carry SECOND (`LLM-API-REVIEW-CODEX.md` [F]).
            let eh = b.concat(&[e_norm, h_norm], last_axis)?;
            let x = b.linear(eh_proj, eh, c.hidden_size)?;
            // Private draft KV cache at layer index `0` (never aliases target trunk KV layers!).
            let attn_in = rms_norm_qwen(b, "attn_norm", x, c.rms_norm_eps, c.zero_centered_rmsnorm)?;
            let u = b.add(x, gated_full_attn(b, 0, attn_in, p, kv, &c)?)?;
            let ffn_in = rms_norm_qwen(
                b,
                post_attn_norm_key(b),
                u,
                c.rms_norm_eps,
                c.zero_centered_rmsnorm,
            )?;
            b.add(u, ffn(b, ffn_in, &c)?)
        };

    let norm = |b: &Ops<'g>, key: &str, y| rms_norm_qwen(b, key, y, c.rms_norm_eps, c.zero_centered_rmsnorm);
    // The head's own final norm, where the checkpoint has one.
    let own_norm = |b: &Ops<'g>, key: &str, y| {
        b.has_weight(&format!("{key}.weight")).then(|| norm(b, key, y)).transpose()
    };
    let (y, normed) = if o.has_weight("mtp.eh_proj.weight") {
        let b = o.sub("mtp");
        let y = run_mtp_block(&b, kv, "enorm", "hnorm", "eh_proj")?;
        (y, own_norm(&b, "shared_head_norm", y)?)
    } else {
        o.block(c.trunk_layers, "blk", |b| {
            let y = run_mtp_block(b, kv, "nextn.enorm", "nextn.hnorm", "nextn.eh_proj")?;
            Ok((y, own_norm(b, "nextn.shared_head_norm", y)?))
        })?
    };
    let h = match normed {
        Some(h) => h,
        None => norm(o, "output_norm", y)?,
    };

    let logits = if p.needs_logits() {
        if c.uses_d2t_scatter() {
            return Err(AuthorError::Unsupported {
                op: "qwen3_5::draft_forward".into(),
                detail: format!(
                    "reduced-vocabulary NextN d2t scatter (draft_vocab={} -> vocab={}) requires on-device scatter_rows with -inf mask",
                    c.draft_vocab_size(),
                    c.vocab_size
                ),
            });
        }
        let selected = o.gather_rows(h, p.outputs(), seq_axis)?;
        let head_key = resolve_lm_head_key(o, c.shared_head_or_target(), c.tie_word_embeddings);
        Some(o.linear(head_key, selected, c.draft_vocab_size())?)
    } else {
        None
    };

    let hidden = Some(carry_rows(o, p, h, seq_axis)?);
    Ok(LmOut { logits, hidden })
}

/// As measured on an RTX 5090, the most of stories, code and a chat (cr-575). Right with drafts and without: the 9B in Q8_0
/// 383 and 385 of 400 answers (cr-454), in Q4_K 197 and 196 of 370, in bf16 220 and 219; the 27B in Q4_K 298 and 296, in Q8_0 301 and
/// 302 (cr-575). No other size or precision was measured.
fn round_cost(facts: &SlotFacts) -> Option<f64> {
    let config = facts.config::<Qwen35Config>().ok()?;
    match (config.hidden_size, config.trunk_layers, facts.encoding()?) {
        (4096, 32, WeightEncoding::GgmlQ8_0) => Some(1.57),
        (4096, 32, WeightEncoding::GgmlQ4K) => Some(1.66),
        (4096, 32, WeightEncoding::Bf16) => Some(1.49),
        (5120, 64, WeightEncoding::GgmlQ8_0) => Some(1.35),
        (5120, 64, WeightEncoding::GgmlQ4K) => Some(1.45),
        _ => None,
    }
}

/// Exported linked Qwen3.5 [`Lm`] model (hybrid GDN + gated full trunk + multimodal vision tower
/// + `ShiftedOwnKv` NextN draft).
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

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_qwen35_cfg() -> Qwen35Config {
        Qwen35Config {
            vocab_size: 248_320,
            hidden_size: 2048,
            trunk_layers: 24,
            full_attention_interval: 4,
            layer_is_recurrent: vec![],
            heads: 16,
            kv_heads: 4,
            head_dim: 256,
            partial_rotary_dim: 64,
            mrope_sections: [11, 11, 10, 0],
            rope_theta: 10_000_000.0,
            intermediate_size: 6144,
            moe: None,
            rms_norm_eps: 1e-6,
            zero_centered_rmsnorm: false,
            gdn_repeat_interleave: false,
            conv_kernel: 4,
            delta_net_k_heads: 16,
            delta_net_v_heads: 32,
            delta_net_head_dim: 128,
            tie_word_embeddings: false,
            has_mtp_draft: true,
            nextn: Some(Qwen35NextnConfig {
                embed_table: None,
                shared_head: None,
                draft_vocab_size: None,
                d2t_key: None,
                d2t_is_delta: true,
            }),
            max_position_embeddings: Some(262_144),
            vision: None,
        }
    }

    #[test]
    fn qwen35_model_export_and_hybrid_layer_schedule() {
        assert!(MODEL.media.is_some());
        let draft = MODEL.draft.expect("Qwen3.5 must export ShiftedOwnKv draft");
        assert_eq!(draft.mode, DraftMode::ShiftedOwnKv);

        let cfg = sample_qwen35_cfg();
        cfg.validate().unwrap();
        assert_eq!(cfg.gdn_key_dim(), 2048);
        assert_eq!(cfg.gdn_value_dim(), 4096);
        assert_eq!(cfg.gdn_qkv_dim(), 8192);

        // 24 trunk layers with full_attention_interval=4 -> 18 recurrent + 6 full layers (3, 7, 11, 15, 19, 23).
        let full_layers: Vec<usize> = (0..cfg.trunk_layers)
            .filter(|&i| !cfg.is_recurrent(i))
            .collect();
        assert_eq!(full_layers, vec![3, 7, 11, 15, 19, 23]);
        assert_eq!(cfg.nextn_table_or_target(), "token_embd");
        assert_eq!(cfg.shared_head_or_target(), "output");
        assert!(!cfg.uses_d2t_scatter());

        // Reject invalid Hv % Hk != 0 loudly.
        let mut bad = cfg.clone();
        bad.delta_net_v_heads = 30;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn qwen3_5_hf_config_json_parses_real_0_8b_and_9b_schemas() {
        let raw = br#"{
            "tie_word_embeddings": true,
            "text_config": {
                "vocab_size": 248320,
                "hidden_size": 1024,
                "num_hidden_layers": 24,
                "full_attention_interval": 4,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "intermediate_size": 3584,
                "rms_norm_eps": 1e-6,
                "linear_conv_kernel_dim": 4,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 16,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "mtp_num_hidden_layers": 1,
                "rope_parameters": {
                    "rope_theta": 10000000.0,
                    "partial_rotary_factor": 0.25,
                    "mrope_section": [11, 11, 10]
                }
            }
        }"#;
        let cfg = Qwen35Config::from_hf_config_json(raw).unwrap();
        assert_eq!(cfg.trunk_layers, 24);
        assert_eq!(cfg.partial_rotary_dim, 64);
        assert_eq!(cfg.mrope_sections, [11, 11, 10, 0]);
        assert!(cfg.zero_centered_rmsnorm);
        assert!(cfg.has_mtp_draft);
        assert!(cfg.is_recurrent(0));
        assert!(!cfg.is_recurrent(3));
    }

    /// Qwen3.6 35B-A3B's own config.
    #[test]
    fn experts_are_read_only_where_the_architecture_has_them() {
        let raw = br#"{"model_type": "qwen3_5_moe", "text_config": {
            "vocab_size": 248320, "hidden_size": 2048, "num_hidden_layers": 40, "full_attention_interval": 4,
            "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256, "rms_norm_eps": 1e-6,
            "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_key_head_dim": 128, "mtp_num_hidden_layers": 1,
            "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512}}"#;
        let moe = Qwen35Config::from_hf_moe_config_json(raw).unwrap();
        assert_eq!(moe.moe, Some(MoeConfig { experts: 256, top_k: 8, hidden: 512, shared_hidden: 512, renorm: true }));
        assert!(moe.has_mtp_draft && moe.gdn_repeat_interleave);
        let plain = Qwen35Config::from_hf_config_json(raw).unwrap();
        assert_eq!(plain.moe, None);
        assert!(!serde_json::to_string(&plain).unwrap().contains("moe"));
    }

    #[test]
    fn lm_equality_distinguishes_media_and_draft_towers() {
        static LM_NO_MEDIA: Lm = Lm {
            forward: MODEL.forward,
            media: None,
            draft: None,
            chat_dialect: None,
        };
        assert_ne!(LM_NO_MEDIA, MODEL);
    }
}
