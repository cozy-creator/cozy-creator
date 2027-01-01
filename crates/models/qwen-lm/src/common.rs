//! Internal shared Qwen-family HF config JSON helpers and pure `Ops<'g>` building blocks
//! reused across `qwen3`, `qwen3_vl`, `qwen3_5`, and `qwen4` (`cr-499`).

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value as Json};
use strassen::llm::prelude::*;
use strassen::prelude::*;
use strassen_model::native_llm::GGUF_VALUES;

pub(crate) type JsonObj = Map<String, Json>;

// ============================================================================
// Shared Serde Defaults
// ============================================================================

pub(crate) const fn default_eps() -> f32 {
    1e-6
}
pub(crate) const fn default_true() -> bool {
    true
}
pub(crate) const fn default_full_attention_interval() -> usize {
    4
}
pub(crate) const fn default_conv_kernel() -> usize {
    4
}
pub(crate) const fn default_rope_theta_10m() -> f32 {
    10_000_000.0
}
pub(crate) const fn default_mrope_11_11_10() -> [i32; 4] {
    [11, 11, 10, 0]
}

// ============================================================================
// Shared HF `config.json` Parsing Helpers
// ============================================================================

pub(crate) fn parse_hf_json_root(bytes: &[u8], op: &str) -> AuthorResult<Json> {
    let root: Json = serde_json::from_slice(bytes).map_err(|e| AuthorError::InvalidOp {
        op: op.into(),
        detail: format!("invalid HF config.json: {e}"),
    })?;
    if !root.is_object() {
        return Err(AuthorError::InvalidOp {
            op: op.into(),
            detail: "HF config.json root must be a JSON object".into(),
        });
    }
    Ok(root)
}

pub(crate) fn hf_text_obj<'a>(root: &'a JsonObj, prefer_root_with_layers: bool) -> &'a JsonObj {
    if prefer_root_with_layers && root.contains_key("num_hidden_layers") {
        root
    } else {
        root.get("text_config")
            .and_then(Json::as_object)
            .unwrap_or(root)
    }
}

pub(crate) fn req_usize(obj: &JsonObj, key: &str, op: &str) -> AuthorResult<usize> {
    let v = obj
        .get(key)
        .and_then(Json::as_u64)
        .ok_or_else(|| AuthorError::InvalidOp {
            op: op.into(),
            detail: format!("HF config.json missing integer '{key}'"),
        })?;
    usize::try_from(v).map_err(|_| AuthorError::InvalidOp {
        op: op.into(),
        detail: format!("HF config.json '{key}'={v} overflows usize"),
    })
}

pub(crate) fn opt_usize_checked(obj: &JsonObj, key: &str, op: &str) -> AuthorResult<Option<usize>> {
    match obj.get(key) {
        None | Some(Json::Null) => Ok(None),
        Some(v) => {
            let n = v.as_u64().ok_or_else(|| AuthorError::InvalidOp {
                op: op.into(),
                detail: format!("HF config.json '{key}' must be a non-negative integer"),
            })?;
            usize::try_from(n).map(Some).map_err(|_| AuthorError::InvalidOp {
                op: op.into(),
                detail: format!("HF config.json '{key}'={n} overflows usize"),
            })
        }
    }
}

pub(crate) fn opt_u64(obj: &JsonObj, key: &str) -> Option<u64> {
    let v = obj.get(key)?;
    v.as_u64()
        .or_else(|| v.as_i64().and_then(|i| u64::try_from(i).ok()))
}

pub(crate) fn opt_usize(obj: &JsonObj, key: &str) -> Option<usize> {
    opt_u64(obj, key).and_then(|v| usize::try_from(v).ok())
}

pub(crate) fn opt_u32(obj: &JsonObj, key: &str) -> Option<u32> {
    obj.get(key).and_then(Json::as_u64).map(|v| v as u32)
}

/// Whether a config says its weights hold the values llama.cpp's converter wrote; if it says nothing, Hugging Face's.
pub(crate) fn says_gguf_values(root: &JsonObj) -> bool {
    opt_bool(root, GGUF_VALUES).unwrap_or(false)
}

pub(crate) fn opt_bool(obj: &JsonObj, key: &str) -> Option<bool> {
    obj.get(key).and_then(Json::as_bool)
}

pub(crate) fn opt_f32(obj: &JsonObj, key: &str) -> Option<f32> {
    obj.get(key).and_then(Json::as_f64).map(|v| v as f32)
}

pub(crate) fn opt_f32_3(obj: &JsonObj, key: &str) -> Option<[f32; 3]> {
    let arr = obj
        .get(key)
        .and_then(Json::as_array)
        .filter(|a| a.len() == 3)?;
    Some([
        arr[0].as_f64()? as f32,
        arr[1].as_f64()? as f32,
        arr[2].as_f64()? as f32,
    ])
}

pub(crate) fn opt_u64_vec(obj: &JsonObj, key: &str) -> Vec<u64> {
    obj.get(key)
        .and_then(Json::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|v| {
                    v.as_u64()
                        .or_else(|| v.as_i64().and_then(|i| u64::try_from(i).ok()))
                })
                .collect()
        })
        .unwrap_or_default()
}

pub(crate) fn opt_usize_vec(obj: &JsonObj, key: &str) -> Vec<usize> {
    obj.get(key)
        .and_then(Json::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_u64().and_then(|u| usize::try_from(u).ok()))
                .collect()
        })
        .unwrap_or_default()
}

pub(crate) fn parse_rope_theta(text: &JsonObj, root: &JsonObj, default: f32) -> f32 {
    opt_f32(text, "rope_theta")
        .or_else(|| {
            text.get("rope_parameters")
                .and_then(|v| v.get("rope_theta"))
                .and_then(Json::as_f64)
                .map(|v| v as f32)
        })
        .or_else(|| {
            text.get("rope_scaling")
                .and_then(|v| v.get("rope_theta"))
                .and_then(Json::as_f64)
                .map(|v| v as f32)
        })
        .or_else(|| opt_f32(root, "rope_theta"))
        .unwrap_or(default)
}

pub(crate) fn parse_mrope_sections(text: &JsonObj, default: [i32; 4]) -> [i32; 4] {
    let arr = text
        .get("mrope_sections")
        .or_else(|| text.get("rope_parameters").and_then(|v| v.get("mrope_section")))
        .or_else(|| text.get("rope_scaling").and_then(|v| v.get("mrope_section")))
        .and_then(Json::as_array);
    let Some(arr) = arr else {
        return default;
    };
    let mut out = [0i32; 4];
    for (i, v) in arr.iter().take(4).enumerate() {
        out[i] = v.as_i64().unwrap_or(0) as i32;
    }
    out
}

pub(crate) fn parse_partial_rotary_dim(text: &JsonObj, head_dim: usize) -> usize {
    opt_usize(text, "partial_rotary_dim").unwrap_or_else(|| {
        let factor = text
            .get("partial_rotary_factor")
            .and_then(Json::as_f64)
            .or_else(|| {
                text.get("rope_parameters")
                    .and_then(|v| v.get("partial_rotary_factor"))
                    .and_then(Json::as_f64)
            })
            .unwrap_or(0.25);
        (((head_dim as f64) * factor).round() as usize).clamp(2, head_dim)
    })
}

pub(crate) fn parse_tie_word_embeddings(text: &JsonObj, root: &JsonObj) -> bool {
    opt_bool(text, "tie_word_embeddings")
        .or_else(|| opt_bool(root, "tie_word_embeddings"))
        .unwrap_or(false)
}

pub(crate) fn parse_max_position_embeddings(text: &JsonObj, root: &JsonObj) -> Option<usize> {
    opt_usize(text, "max_position_embeddings")
        .or_else(|| opt_usize(root, "max_position_embeddings"))
        .or_else(|| opt_usize(text, "context_length"))
        .or_else(|| opt_usize(text, "max_seq_len"))
        .filter(|&n| n > 0)
}

pub(crate) fn parse_mtp_draft_flag(text: &JsonObj, root: &JsonObj) -> bool {
    opt_bool(text, "has_mtp_draft")
        .or_else(|| opt_bool(root, "has_mtp_draft"))
        .unwrap_or_else(|| {
            opt_usize(text, "mtp_num_hidden_layers")
                .or_else(|| opt_usize(root, "mtp_num_hidden_layers"))
                .unwrap_or(0)
                > 0
        })
}

// ============================================================================
// Shared Pure `Ops<'g>` Qwen Transformer Building Blocks
// ============================================================================

/// Embed tokens and normalize to 3D `[batch, seq_len, hidden_size]`.
pub(crate) fn embed_3d<'g>(
    o: &Ops<'g>,
    t: &Toks<'g>,
    table: &str,
    hidden_size: usize,
    tied: bool,
    require_batch_1: bool,
    op: &str,
) -> AuthorResult<(usize, usize, Value<'g>)> {
    // Where the output layer reads it too, each word needs all of the table.
    let shared = tied && !o.has_weight("output.weight");
    let emb = if shared { t.embed(o, table, 1.0)? } else { t.embed_off_card(o, table, 1.0)? };
    let shape = o.shape(emb)?;
    match shape.as_slice() {
        &[s, d] if d == hidden_size => Ok((1, s, o.reshape(emb, [1, s, hidden_size])?)),
        &[b, s, d] if d == hidden_size && (!require_batch_1 || b == 1) => Ok((b, s, emb)),
        other => Err(AuthorError::InvalidShape {
            op: op.into(),
            detail: format!("expected embedding [S, {hidden_size}] or [B, S, {hidden_size}], got {other:?}"),
        }),
    }
}

/// Weighted RMSNorm supporting both standard `w * rms(x)` (llama.cpp-canonical) and zero-centered
/// `(1 + w) * rms(x)` (raw HF Qwen3.5/Qwen4).
pub(crate) fn rms_norm_qwen<'g>(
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

/// SwiGLU feed-forward block with configurable projection keys.
pub(crate) fn swiglu_named<'g>(
    b: &Ops<'g>,
    x: Value<'g>,
    gate_key: &str,
    up_key: &str,
    down_key: &str,
    intermediate_size: usize,
    hidden_size: usize,
) -> AuthorResult<Value<'g>> {
    let gate = b.linear(gate_key, x, intermediate_size)?;
    let up = b.linear(up_key, x, intermediate_size)?;
    let act = b.silu_mul(gate, up)?;
    b.linear(down_key, act, hidden_size)
}

/// Standard SwiGLU feed-forward block (`ffn_gate`, `ffn_up`, `ffn_down`).
pub(crate) fn swiglu<'g>(
    b: &Ops<'g>,
    x: Value<'g>,
    intermediate_size: usize,
    hidden_size: usize,
) -> AuthorResult<Value<'g>> {
    swiglu_named(b, x, "ffn_gate", "ffn_up", "ffn_down", intermediate_size, hidden_size)
}

/// A layer's mixture of experts, the same in Qwen3.5 and Qwen4.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MoeConfig {
    pub experts: usize,
    /// How many of them compute each token.
    pub top_k: usize,
    /// An expert's SwiGLU width.
    pub hidden: usize,
    /// The width of the expert that computes every token (`0`: there is none).
    pub shared_hidden: usize,
    /// Whether the weights of a token's experts are scaled to add up to 1.
    pub renorm: bool,
}

/// The experts that a softmax router picks, and one shared SwiGLU expert under a sigmoid gate a token. The routed ones are three
/// banks `[E, out, in]`, or a matrix each.
pub(crate) fn moe_ffn<'g>(b: &Ops<'g>, x: Value<'g>, d: usize, c: &MoeConfig) -> AuthorResult<Value<'g>> {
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
            experts: c.experts,
            top_k: c.top_k,
            shared: 0,
            hidden: c.hidden,
            act: FfnAct::SwiGlu,
            router: Router {
                dtype: DType::F32,
                score: RouterScore::Softmax,
                renorm: c.renorm,
                combine: DType::F32,
                ..Router::default()
            },
            keys: MoeKeys {
                router: "ffn_gate_inp".to_owned(),
                expert_prefix: "experts".to_owned(),
                shared_prefix: None,
                gate_proj: gate_proj.to_owned(),
                up_proj: up_proj.to_owned(),
                down_proj: down_proj.to_owned(),
                packed_experts: packed,
                pick_bias: None,
            },
        },
    )?;
    if c.shared_hidden == 0 || !b.has_weight("ffn_up_shexp.weight") {
        return Ok(routed);
    }
    let shared = swiglu_named(b, x, "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp", c.shared_hidden, d)?;
    if !b.has_weight("ffn_gate_inp_shexp.weight") {
        return b.add(routed, shared);
    }
    // One stream, added to under a gate per token.
    let x_shape = b.shape(x)?;
    let gate = b.linear("ffn_gate_inp_shexp", x, 1)?;
    let n = x_shape.iter().product::<usize>() / d;
    let (routed, shared) = (b.reshape(routed, [n, 1, d])?, b.reshape(shared, [n, d])?);
    let out = b.gated_stream_add(routed, shared, b.reshape(gate, [n, 1])?, 1.0)?;
    b.reshape(out, x_shape)
}

/// Resolve post-attention RMSNorm key across HF and GGUF Qwen3.5/Qwen4 conventions.
pub(crate) fn post_attn_norm_key(b: &Ops<'_>) -> &'static str {
    if b.has_weight("attn_post_norm.weight") {
        "attn_post_norm"
    } else if b.has_weight("post_attention_norm.weight") {
        "post_attention_norm"
    } else {
        "ffn_norm"
    }
}

/// True when `p.ids()` carries 4-row `[4, seq]` M-RoPE positions (requiring interleaved IM-RoPE).
pub(crate) fn rope_is_interleaved<'g>(o: &Ops<'g>, p: &Pos<'g>) -> AuthorResult<bool> {
    let s = o.shape(p.ids())?;
    Ok(s.len() == 2 && s[0] == 4)
}

/// Fused (`attn_qkv`) or split (`attn_q`, `attn_k`, `attn_v`) QKV linear projection.
pub(crate) fn qkv_proj<'g>(
    b: &Ops<'g>,
    n: Value<'g>,
    q_dim: usize,
    kv_dim: usize,
    fused: bool,
    opt_bias: bool,
) -> AuthorResult<(Value<'g>, Value<'g>, Value<'g>)> {
    let lin = |key: &str, out: usize| {
        if opt_bias {
            b.linear_opt_bias(key, n, out)
        } else {
            b.linear(key, n, out)
        }
    };
    if fused {
        let qkv = lin("attn_qkv", q_dim + 2 * kv_dim)?;
        let q = b.slice(qkv, 2, 0, q_dim)?;
        let k = b.slice(qkv, 2, q_dim, kv_dim)?;
        let v = b.slice(qkv, 2, q_dim + kv_dim, kv_dim)?;
        Ok((q, k, v))
    } else {
        Ok((lin("attn_q", q_dim)?, lin("attn_k", kv_dim)?, lin("attn_v", kv_dim)?))
    }
}

/// Resolve language-model output head weight key (`preferred`, falling back to `"token_embd"` when tied).
pub(crate) fn resolve_lm_head_key<'a>(
    o: &Ops<'_>,
    preferred: &'a str,
    tie_word_embeddings: bool,
) -> &'a str {
    if o.has_weight(&format!("{preferred}.weight")) {
        preferred
    } else if tie_word_embeddings {
        "token_embd"
    } else {
        preferred
    }
}

/// Tap `result_pre_norm` and apply final `output_norm` + `result_norm` tap when present or needed.
pub(crate) fn final_norm_with_taps<'g>(
    o: &Ops<'g>,
    p: &Pos<'g>,
    x: Value<'g>,
    eps: f32,
    zero_centered: bool,
) -> AuthorResult<Value<'g>> {
    let x = o.tap_layer("result_pre_norm", None, x);
    if o.has_weight("output_norm.weight") || p.needs_logits() {
        let normed = rms_norm_qwen(o, "output_norm", x, eps, zero_centered)?;
        Ok(o.tap_layer("result_norm", None, normed))
    } else {
        Ok(x)
    }
}

/// Pick the first weight stem whose `"{stem}.weight"` exists in `b`, or return `fallback`.
pub(crate) fn first_weight_stem<'a>(b: &Ops<'_>, stems: &[&'a str], fallback: &'a str) -> &'a str {
    stems
        .iter()
        .copied()
        .find(|s| b.has_weight(&format!("{s}.weight")))
        .unwrap_or(fallback)
}
