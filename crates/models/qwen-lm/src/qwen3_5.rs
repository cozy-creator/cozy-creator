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
//!   - Returns `LmOut { logits: requested_projection, hidden: Some(carry_rows(p, h)) }`, preserving
//!     ALL valid target carries when `p.all_hidden()` is true (feeding a shifted draft!).
//! - **`ShiftedOwnKv` NextN MTP draft head** (`draft_forward`, `qwen35.cpp:521-696`):
//!   `concat_last(rms("nextn.enorm", embed), rms("nextn.hnorm", h_prev))` -> `nextn.eh_proj` ->
//!   `gated_full` on **private draft KV layer 0** (physical weights in block `trunk_layers`) ->
//!   SwiGLU -> shared head norm -> optional logits (omitted on headless draft catch-up!) + `d2t`
//!   reduced-vocabulary scatter.
//!
//! Strictly `#![forbid(unsafe_code)]` and depends only on `strassen::prelude::*` + `serde`.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use strassen::prelude::*;

/// Optional NextN / MTP draft-head weight-table and reduced-vocabulary (`d2t`) overrides.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Qwen35NextnConfig {
    /// Draft token embedding table key (defaults to target `"token_embd"` when `None`).
    #[serde(default)]
    pub embed_table: Option<String>,
    /// Draft output RMSNorm key (defaults to target `"output_norm"` when `None`).
    #[serde(default)]
    pub shared_head_norm: Option<String>,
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
    #[serde(default = "default_qwen35_mrope_sections")]
    pub mrope_sections: [i32; 4],
    #[serde(default = "default_qwen35_rope_theta")]
    pub rope_theta: f32,
    pub intermediate_size: usize,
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
    /// into a validated [`Qwen35Config`] with `zero_centered_rmsnorm = true`.
    pub fn from_hf_config_json(bytes: &[u8]) -> AuthorResult<Self> {
        let root: serde_json::Value =
            serde_json::from_slice(bytes).map_err(|e| AuthorError::InvalidOp {
                op: "qwen3_5::Qwen35Config::from_hf_config_json".into(),
                detail: format!("invalid HF config.json: {e}"),
            })?;
        let root_obj = root.as_object().ok_or_else(|| AuthorError::InvalidOp {
            op: "qwen3_5::Qwen35Config::from_hf_config_json".into(),
            detail: "HF config.json root must be a JSON object".into(),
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
                    op: "qwen3_5::Qwen35Config::from_hf_config_json".into(),
                    detail: format!("HF config.json missing integer '{key}'"),
                })?;
            usize::try_from(v).map_err(|_| AuthorError::InvalidOp {
                op: "qwen3_5::Qwen35Config::from_hf_config_json".into(),
                detail: format!("HF config.json '{key}'={v} overflows usize"),
            })
        };
        let opt_usize = |key: &str| -> Option<usize> {
            text_obj
                .get(key)
                .and_then(serde_json::Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
        };

        let vocab_size = req_usize("vocab_size")?;
        let hidden_size = req_usize("hidden_size")?;
        let trunk_layers = req_usize("num_hidden_layers")?;
        let full_attention_interval = opt_usize("full_attention_interval").unwrap_or(4);
        let layer_is_recurrent: Vec<bool> = text_obj
            .get("layer_types")
            .and_then(serde_json::Value::as_array)
            .map(|arr| {
                arr.iter()
                    .map(|v| v.as_str() == Some("linear_attention"))
                    .collect()
            })
            .unwrap_or_default();

        let heads = req_usize("num_attention_heads")?;
        let kv_heads = opt_usize("num_key_value_heads").unwrap_or(heads);
        let head_dim = opt_usize("head_dim").unwrap_or(256);

        let partial_rotary_factor = text_obj
            .get("partial_rotary_factor")
            .and_then(serde_json::Value::as_f64)
            .or_else(|| {
                text_obj
                    .get("rope_parameters")
                    .and_then(|v| v.get("partial_rotary_factor"))
                    .and_then(serde_json::Value::as_f64)
            })
            .unwrap_or(0.25);
        let partial_rotary_dim =
            (((head_dim as f64) * partial_rotary_factor).round() as usize).clamp(2, head_dim);

        let mut mrope_sections = default_qwen35_mrope_sections();
        let mrope_arr = text_obj
            .get("rope_parameters")
            .and_then(|v| v.get("mrope_section"))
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

        let intermediate_size = req_usize("intermediate_size")?;
        let rms_norm_eps = text_obj
            .get("rms_norm_eps")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(1e-6) as f32;

        let conv_kernel = opt_usize("linear_conv_kernel_dim").unwrap_or(4);
        let delta_net_k_heads = opt_usize("linear_num_key_heads").unwrap_or(heads);
        let delta_net_v_heads = opt_usize("linear_num_value_heads").unwrap_or(delta_net_k_heads);
        let delta_net_head_dim = opt_usize("linear_key_head_dim")
            .or_else(|| opt_usize("linear_value_head_dim"))
            .unwrap_or(128);

        let tie_word_embeddings = text_obj
            .get("tie_word_embeddings")
            .and_then(serde_json::Value::as_bool)
            .or_else(|| {
                root_obj
                    .get("tie_word_embeddings")
                    .and_then(serde_json::Value::as_bool)
            })
            .unwrap_or(false);

        let mtp_layers = opt_usize("mtp_num_hidden_layers")
            .or_else(|| {
                root_obj
                    .get("mtp_num_hidden_layers")
                    .and_then(serde_json::Value::as_u64)
                    .and_then(|v| usize::try_from(v).ok())
            })
            .unwrap_or(0);
        let has_mtp_draft = mtp_layers > 0;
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
        let vision = crate::qwen3_vl::Qwen3VlVisionConfig::from_hf_root_json(root_obj, hidden_size)?;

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
            intermediate_size,
            rms_norm_eps,
            zero_centered_rmsnorm: true,
            gdn_repeat_interleave: true,
            conv_kernel,
            delta_net_k_heads,
            delta_net_v_heads,
            delta_net_head_dim,
            tie_word_embeddings,
            has_mtp_draft,
            nextn: None,
            max_position_embeddings,
            vision,
        };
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

    /// NextN shared output RMSNorm name (falls back to target `"output_norm"`).
    #[inline]
    pub fn shared_head_norm_or_target(&self) -> &str {
        self.nextn
            .as_ref()
            .and_then(|n| n.shared_head_norm.as_deref())
            .unwrap_or("output_norm")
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
// Shared Building Blocks (RMSNorm, SwiGLU, Gated Full Attention, GDN)
// ============================================================================

/// Weighted RMSNorm supporting both standard `w * rms(x)` (llama.cpp-canonical weights) and
/// zero-centered `(1 + w) * rms(x)` (raw HF Qwen3.5/Qwen4 weights) natively via `OpKind::RmsNorm`.
pub(crate) fn qwen35_rms_norm<'g>(
    o: &Ops<'g>,
    name: &str,
    x: Value<'g>,
    eps: f32,
    zero_centered: bool,
) -> AuthorResult<Value<'g>> {
    if zero_centered {
        o.rms_norm_zero_centered(name, x, eps)
    } else {
        o.rms_norm_weighted(name, x, eps)
    }
}

/// SwiGLU feed-forward block: `ffn_down(silu(ffn_gate(x)) * ffn_up(x))`.
fn swiglu<'g>(
    b: &Ops<'g>,
    x: Value<'g>,
    intermediate_size: usize,
    hidden_size: usize,
) -> AuthorResult<Value<'g>> {
    let gate = b.linear("ffn_gate", x, intermediate_size)?;
    let up = b.linear("ffn_up", x, intermediate_size)?;
    let act = b.silu_mul(gate, up)?;
    b.linear("ffn_down", act, hidden_size)
}

/// Stable `softplus(x) = ln(1 + exp(x))` via `Ops::softplus`.
fn record_softplus<'g>(o: &Ops<'g>, x: Value<'g>) -> AuthorResult<Value<'g>> {
    o.softplus(x)
}

/// Exact Qwen3.5 Gated DeltaNet recurrent layer body (`qwen35.cpp:368-500`, `LLM-API-REVIEW-CODEX` [E]).
///
/// Records:
/// 1. Fused `attn_qkvz` or separate `attn_qkv` + `attn_gate` projections -> `(raw, z)`.
/// 2. Fused `ssm_ba` or separate `ssm_beta` + `ssm_alpha` projections -> `beta = sigmoid(beta_raw)`,
///    `gate = ssm_a * softplus(alpha + ssm_dt.bias)`.
/// 3. Pre-conv rolling history `w = kv.history(b, layer, "qkv", raw, conv_kernel - 1)`.
/// 4. Valid depthwise Conv1d (`ssm_conv1d`) + SiLU -> split `(q, k, v)`.
/// 5. Unit L2 normalization on `q` and `k`: `scale(unweighted_rms(., eps / d), 1 / sqrt(d))`.
/// 6. Recurrent update `y = kv.delta_net(b, layer, &DeltaNet { q, k, v, gate, beta })`.
/// 7. Output gated RMSNorm `rms("ssm_norm", y) * silu(z)` -> `ssm_out`.
fn gdn_body<'g>(
    b: &Ops<'g>,
    layer: usize,
    n: Value<'g>,
    kv: &mut Kv<'g>,
    c: &Qwen35Config,
) -> AuthorResult<Value<'g>> {
    gdn_body_with_gate(b, layer, n, kv, c, false)
}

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
        let fused_key = if b.has_weight("attn_qkvz.weight") {
            "attn_qkvz"
        } else {
            "attn_qkv_gate"
        };
        let qkvz = b.linear(fused_key, n, qkv_dim + val_dim)?;
        let raw = b.slice(qkvz, last_ax, 0, qkv_dim)?;
        let z = b.slice(qkvz, last_ax, qkv_dim, val_dim)?;
        (raw, z)
    } else {
        let qkv_key = if b.has_weight("attn_qkv.weight") {
            "attn_qkv"
        } else {
            "in_proj_qkv"
        };
        let z_key = if b.has_weight("attn_gate.weight") {
            "attn_gate"
        } else {
            "in_proj_z"
        };
        let raw = b.linear(qkv_key, n, qkv_dim)?;
        let z = b.linear(z_key, n, val_dim)?;
        (raw, z)
    };

    // 2. `beta` and `alpha` projections (fused `ssm_ba` / `ssm_beta_alpha` or separate `beta` + `alpha`).
    let (beta_raw, alpha) =
        if b.has_weight("ssm_ba.weight") || b.has_weight("ssm_beta_alpha.weight") {
            let ba_key = if b.has_weight("ssm_ba.weight") {
                "ssm_ba"
            } else {
                "ssm_beta_alpha"
            };
            let ba = b.linear(ba_key, n, 2 * hv)?;
            let beta_raw = b.slice(ba, last_ax, 0, hv)?;
            let alpha = b.slice(ba, last_ax, hv, hv)?;
            (beta_raw, alpha)
        } else {
            let beta_key = if b.has_weight("ssm_beta.weight") {
                "ssm_beta"
            } else {
                "in_proj_b"
            };
            let alpha_key = if b.has_weight("ssm_alpha.weight") {
                "ssm_alpha"
            } else {
                "in_proj_a"
            };
            let beta_raw = b.linear(beta_key, n, hv)?;
            let alpha = b.linear(alpha_key, n, hv)?;
            (beta_raw, alpha)
        };

    let beta = b.sigmoid(beta_raw)?;
    let gate = if b.has_weight("ssm_a_log") {
        // HF Qwen3.5 stores raw `A_log`: `gate = -exp(A_log) * softplus(alpha + dt_bias)`.
        b.gdn_decay_gate(alpha, "ssm_a_log", "ssm_dt.bias")?
    } else {
        // GGUF Qwen3.5 stores pre-exponentiated negative `ssm_a = -exp(A_log)`.
        let alpha_shape = b.shape(alpha)?;
        let mut param_shape = vec![1usize; alpha_shape.len()];
        param_shape[alpha_shape.len() - 1] = hv;

        let dt_bias = b.weight_tensor("ssm_dt.bias", &[hv], n_dtype)?;
        let dt_bias = b.expand(b.reshape(dt_bias, param_shape.clone())?, &alpha_shape)?;
        let ssm_a = b.weight_tensor("ssm_a", &[hv], n_dtype)?;
        let ssm_a = b.expand(b.reshape(ssm_a, param_shape)?, &alpha_shape)?;

        let alpha_biased = b.add(alpha, dt_bias)?;
        let sp = record_softplus(b, alpha_biased)?;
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

    let eps_over_d = c.rms_norm_eps / (d as f32);
    let inv_sqrt_d = 1.0_f32 / (d as f32).sqrt();
    let q_norm = b.scale(b.rms_norm("gdn_q_norm", q_heads, eps_over_d)?, inv_sqrt_d)?;
    let k_norm = b.scale(b.rms_norm("gdn_k_norm", k_heads, eps_over_d)?, inv_sqrt_d)?;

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
    let y_norm = if b
        .weight_desc("ssm_norm.weight")
        .is_some_and(|wd| wd.dtype != n_dtype)
    {
        let base = b.rms_norm("ssm_norm", y, c.rms_norm_eps)?;
        let w = b.weight_tensor("ssm_norm.weight", &[d], n_dtype)?;
        let w_exp = b.expand(b.reshape(w, [1, 1, 1, d])?, &[batch, seq_len, hv, d])?;
        b.mul(base, w_exp)?
    } else {
        b.rms_norm_weighted("ssm_norm", y, c.rms_norm_eps)?
    };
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
    gated_full_attn_with_bias(b, kv_layer, n, p, kv, c, None, 0)
}

/// Shared output-gated full attention with optional additive sparse mask bias (Qwen4Exp QSA).
#[allow(clippy::too_many_arguments)]
pub(crate) fn gated_full_attn_with_bias<'g>(
    b: &Ops<'g>,
    kv_layer: usize,
    n: Value<'g>,
    p: &Pos<'g>,
    kv: &mut Kv<'g>,
    c: &Qwen35Config,
    mask_bias: Option<Value<'g>>,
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

    let q = qwen35_rms_norm(b, "attn_q_norm", q, c.rms_norm_eps, c.zero_centered_rmsnorm)?;
    let k = qwen35_rms_norm(b, "attn_k_norm", k, c.rms_norm_eps, c.zero_centered_rmsnorm)?;

    let pos_shape = b.shape(p.ids())?;
    let rope_interleaved = pos_shape.len() == 2 && pos_shape[0] == 4;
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
    if let Some(mb) = mask_bias {
        attn.bias = Some(Bias::Key(mb));
    }

    let y = kv.attend_with_dense_threshold(
        b,
        kv_layer,
        Cache::Full,
        q,
        Some((k, v)),
        &attn,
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

/// Project output logits ONLY when `p.needs_logits()` is true.
fn requested_projection<'g>(
    o: &Ops<'g>,
    p: &Pos<'g>,
    h: Value<'g>,
    seq_axis: usize,
    head_name: &str,
    tie_word_embeddings: bool,
    out_vocab: usize,
) -> AuthorResult<Option<Value<'g>>> {
    if !p.needs_logits() {
        return Ok(None);
    }
    let selected = o.gather_rows(h, p.outputs(), seq_axis)?;
    let head_key = if o.has_weight(&format!("{head_name}.weight")) {
        head_name
    } else if tie_word_embeddings {
        "token_embd"
    } else {
        head_name
    };
    Ok(Some(o.linear(head_key, selected, out_vocab)?))
}

/// Scatter reduced-vocabulary draft logits to target vocabulary IDs via `d2t`, or pass through
/// unchanged when the draft head already covers the full target vocabulary.
fn scatter_d2t_or_identity<'g>(
    o: &Ops<'g>,
    draft_logits: Value<'g>,
    c: &Qwen35Config,
) -> AuthorResult<Value<'g>> {
    if !c.uses_d2t_scatter() {
        return Ok(draft_logits);
    }
    let _ = o.desc(draft_logits)?;
    Err(AuthorError::Unsupported {
        op: "qwen3_5::scatter_d2t".into(),
        detail: format!(
            "reduced-vocabulary NextN d2t scatter (draft_vocab={} -> vocab={}) requires on-device scatter_rows with -inf mask; host reference available via scatter_d2t_logits_f32",
            c.draft_vocab_size(),
            c.vocab_size
        ),
    })
}

/// Pure host reference implementation of `d2t` draft-to-target logit scatter (`qwen35.cpp` /
/// `LLM-API-REVIEW-CODEX.md` [F]): initializes target logits to `-inf` and scatters each draft
/// logit `i` to `target_id = i + d2t[i]` (when `is_delta == true`) or `d2t[i]` (when `false`).
pub fn scatter_d2t_logits_f32(
    draft_logits: &[f32],
    d2t: &[i32],
    rows: usize,
    target_vocab_size: usize,
    is_delta: bool,
) -> AuthorResult<Vec<f32>> {
    let draft_vocab = d2t.len();
    if draft_vocab == 0 || target_vocab_size == 0 || draft_logits.len() != rows * draft_vocab {
        return Err(AuthorError::InvalidShape {
            op: "qwen3_5::scatter_d2t_logits_f32".into(),
            detail: format!(
                "invalid dims draft_logits={} rows={rows} draft_vocab={draft_vocab} target_vocab={target_vocab_size}",
                draft_logits.len()
            ),
        });
    }
    let mut target_ids = Vec::with_capacity(draft_vocab);
    for (i, &entry) in d2t.iter().enumerate() {
        let tid = if is_delta {
            (i as i64) + i64::from(entry)
        } else {
            i64::from(entry)
        };
        if tid < 0 || (tid as usize) >= target_vocab_size {
            return Err(AuthorError::InvalidOp {
                op: "qwen3_5::scatter_d2t_logits_f32".into(),
                detail: format!(
                    "d2t[{i}]={entry} maps to out-of-range target_id={tid} (target_vocab={target_vocab_size})"
                ),
            });
        }
        target_ids.push(tid as usize);
    }

    let mut out = vec![f32::NEG_INFINITY; rows * target_vocab_size];
    for r in 0..rows {
        let src = &draft_logits[r * draft_vocab..(r + 1) * draft_vocab];
        let dst = &mut out[r * target_vocab_size..(r + 1) * target_vocab_size];
        for (i, &val) in src.iter().enumerate() {
            dst[target_ids[i]] = val;
        }
    }
    Ok(out)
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

    let emb = t.embed(o, "token_embd", 1.0)?;
    let emb_shape = o.shape(emb)?;
    let x0 = match emb_shape.as_slice() {
        &[s, d] if d == c.hidden_size => o.reshape(emb, [1, s, c.hidden_size])?,
        &[_, _, d] if d == c.hidden_size => emb,
        other => {
            return Err(AuthorError::InvalidShape {
                op: "qwen3_5::forward".into(),
                detail: format!(
                    "expected embedding [S, {}] or [B, S, {}], got {other:?}",
                    c.hidden_size, c.hidden_size
                ),
            });
        }
    };
    let mut x = o.tap_layer("embedding", None, x0);

    for i in 0..c.trunk_layers {
        x = o.block(i, "blk", |b| {
            let n = qwen35_rms_norm(b, "attn_norm", x, c.rms_norm_eps, c.zero_centered_rmsnorm)?;
            let a = if c.is_recurrent(i) {
                gdn_body(b, i, n, kv, &c)?
            } else {
                gated_full_attn(b, i, n, p, kv, &c)?
            };
            let u = b.add(x, a)?;
            let post_norm_key = if b.has_weight("attn_post_norm.weight") {
                "attn_post_norm"
            } else if b.has_weight("post_attention_norm.weight") {
                "post_attention_norm"
            } else {
                "ffn_norm"
            };
            let fn_in = qwen35_rms_norm(
                b,
                post_norm_key,
                u,
                c.rms_norm_eps,
                c.zero_centered_rmsnorm,
            )?;
            let mlp = swiglu(b, fn_in, c.intermediate_size, c.hidden_size)?;
            b.add(u, mlp)
        })?;
        x = o.tap_layer("l_out", Some(i), x);
    }

    let x = o.tap_layer("result_pre_norm", None, x);
    let h = if o.has_weight("output_norm.weight") || p.needs_logits() {
        o.tap_layer(
            "result_norm",
            None,
            qwen35_rms_norm(o, "output_norm", x, c.rms_norm_eps, c.zero_centered_rmsnorm)?,
        )
    } else {
        x
    };
    // Share ONE `GatherRows` between `logits` and `hidden` when `!p.all_hidden() && p.needs_logits()`
    // so dead `carry_rows` never leaves a second consumer on `output_norm` (unlocking Pass F6b!).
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

    let e_raw = t.embed(o, c.nextn_table_or_target(), 1.0)?;
    let e_shape = o.shape(e_raw)?;
    let (batch, seq_len, e) = match e_shape.as_slice() {
        &[s, d] if d == c.hidden_size => (1usize, s, o.reshape(e_raw, [1, s, c.hidden_size])?),
        &[b, s, d] if d == c.hidden_size => (b, s, e_raw),
        other => {
            return Err(AuthorError::InvalidShape {
                op: "qwen3_5::draft_forward".into(),
                detail: format!(
                    "expected draft embed [S, {}] or [B, S, {}], got {other:?}",
                    c.hidden_size, c.hidden_size
                ),
            });
        }
    };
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

    let use_hf_mtp = o.has_weight("mtp.eh_proj.weight");
    let y = if use_hf_mtp {
        let b = o.sub("mtp");
        let e_norm = qwen35_rms_norm(&b, "enorm", e, c.rms_norm_eps, c.zero_centered_rmsnorm)?;
        let h_norm = qwen35_rms_norm(
            &b,
            "hnorm",
            h_prev_3d,
            c.rms_norm_eps,
            c.zero_centered_rmsnorm,
        )?;
        // Token embedding FIRST, previous hidden carry SECOND (`LLM-API-REVIEW-CODEX.md` [F]).
        let eh = b.concat(&[e_norm, h_norm], last_axis)?;
        let x = b.linear("eh_proj", eh, c.hidden_size)?;

        // Private draft KV cache at layer index `0` (never aliases target trunk KV layers!).
        let attn_in = qwen35_rms_norm(&b, "attn_norm", x, c.rms_norm_eps, c.zero_centered_rmsnorm)?;
        let u = b.add(x, gated_full_attn(&b, 0, attn_in, p, kv, &c)?)?;
        let post_norm_key = if b.has_weight("attn_post_norm.weight") {
            "attn_post_norm"
        } else if b.has_weight("post_attention_norm.weight") {
            "post_attention_norm"
        } else {
            "ffn_norm"
        };
        let ffn_in = qwen35_rms_norm(
            &b,
            post_norm_key,
            u,
            c.rms_norm_eps,
            c.zero_centered_rmsnorm,
        )?;
        b.add(u, swiglu(&b, ffn_in, c.intermediate_size, c.hidden_size)?)?
    } else {
        o.block(c.trunk_layers, "blk", |b| {
            let e_norm =
                qwen35_rms_norm(b, "nextn.enorm", e, c.rms_norm_eps, c.zero_centered_rmsnorm)?;
            let h_norm = qwen35_rms_norm(
                b,
                "nextn.hnorm",
                h_prev_3d,
                c.rms_norm_eps,
                c.zero_centered_rmsnorm,
            )?;
            // Token embedding FIRST, previous hidden carry SECOND (`LLM-API-REVIEW-CODEX.md` [F]).
            let eh = b.concat(&[e_norm, h_norm], last_axis)?;
            let x = b.linear("nextn.eh_proj", eh, c.hidden_size)?;

            // Private draft KV cache at layer index `0` (never aliases target trunk KV layers!).
            let attn_in =
                qwen35_rms_norm(b, "attn_norm", x, c.rms_norm_eps, c.zero_centered_rmsnorm)?;
            let u = b.add(x, gated_full_attn(b, 0, attn_in, p, kv, &c)?)?;
            let post_norm_key = if b.has_weight("attn_post_norm.weight") {
                "attn_post_norm"
            } else if b.has_weight("post_attention_norm.weight") {
                "post_attention_norm"
            } else {
                "ffn_norm"
            };
            let ffn_in = qwen35_rms_norm(
                b,
                post_norm_key,
                u,
                c.rms_norm_eps,
                c.zero_centered_rmsnorm,
            )?;
            b.add(u, swiglu(b, ffn_in, c.intermediate_size, c.hidden_size)?)
        })?
    };

    let head_norm_key = if use_hf_mtp && o.has_weight("mtp.shared_head_norm.weight") {
        "mtp.shared_head_norm"
    } else {
        c.shared_head_norm_or_target()
    };
    let h = qwen35_rms_norm(
        o,
        head_norm_key,
        y,
        c.rms_norm_eps,
        c.zero_centered_rmsnorm,
    )?;

    let logits = if p.needs_logits() {
        let z = requested_projection(
            o,
            p,
            h,
            seq_axis,
            c.shared_head_or_target(),
            c.tie_word_embeddings,
            c.draft_vocab_size(),
        )?
        .expect("needs_logits() is true");
        Some(scatter_d2t_or_identity(o, z, &c)?)
    } else {
        None
    };

    let hidden = Some(carry_rows(o, p, h, seq_axis)?);
    Ok(LmOut { logits, hidden })
}

/// Exported linked Qwen3.5 [`Lm`] model (hybrid GDN + gated full trunk + multimodal vision tower
/// + `ShiftedOwnKv` NextN draft).
pub const MODEL: Lm = Lm {
    forward,
    media: Some(MediaModel {
        layout: crate::qwen3_vl::vl_layout,
        encode: crate::qwen3_vl::vision_tower,
    }),
    draft: Some(Draft {
        run: draft_forward,
        mode: DraftMode::ShiftedOwnKv,
        auto: true,
    }),
};

// ============================================================================
// Serde Defaults
// ============================================================================

const fn default_full_attention_interval() -> usize {
    4
}
const fn default_qwen35_mrope_sections() -> [i32; 4] {
    [11, 11, 10, 0]
}
const fn default_qwen35_rope_theta() -> f32 {
    10_000_000.0
}
const fn default_eps() -> f32 {
    1e-6
}
const fn default_conv_kernel() -> usize {
    4
}
const fn default_true() -> bool {
    true
}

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
                shared_head_norm: Some("nextn.shared_head_norm".into()),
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
        assert_eq!(cfg.shared_head_norm_or_target(), "nextn.shared_head_norm");
        assert_eq!(cfg.shared_head_or_target(), "output");
        assert!(!cfg.uses_d2t_scatter());

        // Reject invalid Hv % Hk != 0 loudly.
        let mut bad = cfg.clone();
        bad.delta_net_v_heads = 30;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn d2t_scatter_maps_reduced_draft_vocab_and_masks_excluded_ids_with_neg_inf() {
        // Delta encoding (`target = i + d2t[i]`):
        // draft 0 -> 0 + 1 = 1, draft 1 -> 1 + 2 = 3, draft 2 -> 2 + 4 = 6 (target_vocab = 8).
        let draft_logits = [1.25_f32, -0.5, 3.75];
        let d2t = [1i32, 2, 4];
        let full = scatter_d2t_logits_f32(&draft_logits, &d2t, 1, 8, true).unwrap();
        assert_eq!(full.len(), 8);
        for &masked_idx in &[0usize, 2, 4, 5, 7] {
            assert!(
                full[masked_idx].is_infinite() && full[masked_idx].is_sign_negative(),
                "excluded target vocab id {masked_idx} must be -inf"
            );
        }
        assert_eq!(full[1], 1.25);
        assert_eq!(full[3], -0.5);
        assert_eq!(full[6], 3.75);

        // Out-of-range d2t target id is refused loudly.
        assert!(scatter_d2t_logits_f32(&draft_logits, &[1, 2, 10], 1, 8, true).is_err());
    }
}
