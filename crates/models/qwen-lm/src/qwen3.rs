//! Qwen3 dense language model (`llama.cpp b13235` `src/models/qwen3.cpp:57-158`, `cr-445` M1).
//!
//! One shared [`forward`] serves headless text encoding (`Pos::needs_logits() == false`, zero LM
//! head weight lookup), prefill, single-token decode, and speculative verification.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use strassen::prelude::*;

/// Validated Qwen3 dense slot configuration (`SlotConfig`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Qwen3Config {
    pub layers: usize,
    pub hidden_size: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub fused_qkv: bool,
    #[serde(default)]
    pub qkv_bias: bool,
    /// Optional maximum context window (`max_position_embeddings` / `context_length`) enforced
    /// upfront before prefill & KV allocation (`cr-445`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_position_embeddings: Option<usize>,
}

impl Qwen3Config {
    /// Parse a standard HuggingFace `config.json` (including nested `text_config` and
    /// `rope_parameters.rope_theta` variants) into a validated [`Qwen3Config`].
    pub fn from_hf_config_json(bytes: &[u8]) -> Result<Self> {
        let root: serde_json::Value =
            serde_json::from_slice(bytes).map_err(|e| AuthorError::InvalidOp {
                op: "qwen3::Qwen3Config::from_hf_config_json".into(),
                detail: format!("invalid HF config.json: {e}"),
            })?;
        let root_obj = root.as_object().ok_or_else(|| AuthorError::InvalidOp {
            op: "qwen3::Qwen3Config::from_hf_config_json".into(),
            detail: "HF config.json root must be a JSON object".into(),
        })?;
        let cfg_obj = if root_obj.contains_key("num_hidden_layers") {
            root_obj
        } else if let Some(tc) = root_obj
            .get("text_config")
            .and_then(serde_json::Value::as_object)
        {
            tc
        } else {
            root_obj
        };

        let req_usize = |key: &str| -> Result<usize> {
            let v = cfg_obj
                .get(key)
                .and_then(serde_json::Value::as_u64)
                .ok_or_else(|| AuthorError::InvalidOp {
                    op: "qwen3::Qwen3Config::from_hf_config_json".into(),
                    detail: format!("HF config.json missing positive integer '{key}'"),
                })?;
            usize::try_from(v).map_err(|_| AuthorError::InvalidOp {
                op: "qwen3::Qwen3Config::from_hf_config_json".into(),
                detail: format!("HF config.json '{key}'={v} overflows usize"),
            })
        };
        let opt_usize = |key: &str| -> Result<Option<usize>> {
            match cfg_obj.get(key) {
                None | Some(serde_json::Value::Null) => Ok(None),
                Some(v) => {
                    let n = v.as_u64().ok_or_else(|| AuthorError::InvalidOp {
                        op: "qwen3::Qwen3Config::from_hf_config_json".into(),
                        detail: format!("HF config.json '{key}' must be a non-negative integer"),
                    })?;
                    usize::try_from(n).map(Some).map_err(|_| AuthorError::InvalidOp {
                        op: "qwen3::Qwen3Config::from_hf_config_json".into(),
                        detail: format!("HF config.json '{key}'={n} overflows usize"),
                    })
                }
            }
        };

        let layers = req_usize("num_hidden_layers")?;
        let hidden_size = req_usize("hidden_size")?;
        let heads = req_usize("num_attention_heads")?;
        let kv_heads = opt_usize("num_key_value_heads")?.unwrap_or(heads);
        let head_dim = match opt_usize("head_dim")? {
            Some(hd) => hd,
            None => {
                if heads == 0 || !hidden_size.is_multiple_of(heads) {
                    return Err(AuthorError::InvalidOp {
                        op: "qwen3::Qwen3Config::from_hf_config_json".into(),
                        detail: format!(
                            "HF config.json omitted 'head_dim' and hidden_size ({hidden_size}) is not divisible by num_attention_heads ({heads})"
                        ),
                    });
                }
                hidden_size / heads
            }
        };
        let intermediate_size = req_usize("intermediate_size")?;
        let vocab_size = req_usize("vocab_size")?;

        let rms_norm_eps = cfg_obj
            .get("rms_norm_eps")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(1e-6) as f32;

        let rope_theta = cfg_obj
            .get("rope_theta")
            .and_then(serde_json::Value::as_f64)
            .or_else(|| {
                cfg_obj
                    .get("rope_parameters")
                    .and_then(|v| v.get("rope_theta"))
                    .and_then(serde_json::Value::as_f64)
            })
            .or_else(|| {
                cfg_obj
                    .get("rope_scaling")
                    .and_then(|v| v.get("rope_theta"))
                    .and_then(serde_json::Value::as_f64)
            })
            .or_else(|| {
                root_obj
                    .get("rope_theta")
                    .and_then(serde_json::Value::as_f64)
            })
            .unwrap_or(1_000_000.0) as f32;

        let tie_word_embeddings = cfg_obj
            .get("tie_word_embeddings")
            .and_then(serde_json::Value::as_bool)
            .or_else(|| {
                root_obj
                    .get("tie_word_embeddings")
                    .and_then(serde_json::Value::as_bool)
            })
            .unwrap_or(false);

        let qkv_bias = cfg_obj
            .get("attention_bias")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let max_position_embeddings = opt_usize("max_position_embeddings")?
            .or(opt_usize("context_length")?)
            .or(opt_usize("max_seq_len")?)
            .filter(|&n| n > 0);

        let config = Self {
            layers,
            hidden_size,
            heads,
            kv_heads,
            head_dim,
            intermediate_size,
            vocab_size,
            rms_norm_eps,
            rope_theta,
            tie_word_embeddings,
            fused_qkv: false,
            qkv_bias,
            max_position_embeddings,
        };
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<()> {
        if self.layers == 0
            || self.hidden_size == 0
            || self.heads == 0
            || self.kv_heads == 0
            || !self.heads.is_multiple_of(self.kv_heads)
            || self.head_dim == 0
            || !self.head_dim.is_multiple_of(2)
            || self.intermediate_size == 0
            || self.vocab_size == 0
            || !self.rms_norm_eps.is_finite()
            || self.rms_norm_eps <= 0.0
            || !self.rope_theta.is_finite()
            || self.rope_theta <= 0.0
        {
            return Err(AuthorError::InvalidOp {
                op: "qwen3::Qwen3Config::validate".into(),
                detail: format!("invalid Qwen3Config: {self:?}"),
            });
        }
        Ok(())
    }
}

/// Exported Qwen3 dense [`Lm`] definition for `Request::encode_text` and `Request::generate`.
pub const MODEL: Lm = Lm {
    forward,
    media: None,
    draft: None,
};

/// Single unified Qwen3 dense forward (`llama.cpp b13235` `src/models/qwen3.cpp:57-158`).
pub fn forward<'g>(o: &Ops<'g>, t: &Toks<'g>, p: &Pos<'g>, kv: &mut Kv<'g>) -> Result<LmOut<'g>> {
    let c = o.config::<Qwen3Config>()?;
    c.validate()?;

    let emb = t.embed(o, "token_embd", 1.0)?;
    let emb_shape = o.shape(emb)?;
    let seq_len = emb_shape[0];
    let x0 = o.reshape(emb, [1, seq_len, c.hidden_size])?;
    let mut x = o.tap_layer("embedding", None, x0);

    let causal_seq = p.seq(MediaAttention::Causal);
    let q_dim = c.heads * c.head_dim;
    let kv_dim = c.kv_heads * c.head_dim;

    for i in 0..c.layers {
        x = o.block(i, "blk", |b| {
            let n = b.rms_norm_weighted("attn_norm", x, c.rms_norm_eps)?;
            let (q_lin, k_lin, v_lin) = if c.fused_qkv {
                let qkv = if c.qkv_bias {
                    b.linear_opt_bias("attn_qkv", n, q_dim + 2 * kv_dim)?
                } else {
                    b.linear("attn_qkv", n, q_dim + 2 * kv_dim)?
                };
                let q = b.slice(qkv, 2, 0, q_dim)?;
                let k = b.slice(qkv, 2, q_dim, kv_dim)?;
                let v = b.slice(qkv, 2, q_dim + kv_dim, kv_dim)?;
                (q, k, v)
            } else if c.qkv_bias {
                (
                    b.linear_opt_bias("attn_q", n, q_dim)?,
                    b.linear_opt_bias("attn_k", n, kv_dim)?,
                    b.linear_opt_bias("attn_v", n, kv_dim)?,
                )
            } else {
                (
                    b.linear("attn_q", n, q_dim)?,
                    b.linear("attn_k", n, kv_dim)?,
                    b.linear("attn_v", n, kv_dim)?,
                )
            };

            let q = b.reshape(q_lin, [1, seq_len, c.heads, c.head_dim])?;
            let k = b.reshape(k_lin, [1, seq_len, c.kv_heads, c.head_dim])?;
            let v = b.reshape(v_lin, [1, seq_len, c.kv_heads, c.head_dim])?;

            let q = b.rms_norm_weighted("attn_q_norm", q, c.rms_norm_eps)?;
            let k = b.rms_norm_weighted("attn_k_norm", k, c.rms_norm_eps)?;

            let q = b.rope_pos(q, p.ids(), c.head_dim, false, c.rope_theta)?;
            let k = b.rope_pos(k, p.ids(), c.head_dim, false, c.rope_theta)?;

            let mut attn = Attn::new(c.heads, c.kv_heads, c.head_dim);
            attn.causal = Causal::BottomRight;
            attn.segments = Some((causal_seq, causal_seq));
            let y = kv.attend(b, i, Cache::Full, q, Some((k, v)), &attn)?;

            let y_flat = b.reshape(y, [1, seq_len, q_dim])?;
            let attn_out = b.linear_opt_bias("attn_output", y_flat, c.hidden_size)?;
            let u = b.add(x, attn_out)?;

            let fn_in = b.rms_norm_weighted("ffn_norm", u, c.rms_norm_eps)?;
            let gate = b.linear("ffn_gate", fn_in, c.intermediate_size)?;
            let up = b.linear("ffn_up", fn_in, c.intermediate_size)?;
            let act = b.silu_mul(gate, up)?;
            let down = b.linear("ffn_down", act, c.hidden_size)?;
            b.add(u, down)
        })?;
        x = o.tap_layer("l_out", Some(i), x);
    }

    let x = o.tap_layer("result_pre_norm", None, x);
    let z = if o.has_weight("output_norm.weight") || p.needs_logits() {
        o.tap_layer(
            "result_norm",
            None,
            o.rms_norm_weighted("output_norm", x, c.rms_norm_eps)?,
        )
    } else {
        x
    };

    let logits = if p.needs_logits() {
        let selected = o.gather_rows(z, p.outputs(), 1)?;
        let head_key = if c.tie_word_embeddings && !o.has_weight("output.weight") {
            "token_embd"
        } else {
            "output"
        };
        Some(o.linear_opt_bias(head_key, selected, c.vocab_size)?)
    } else {
        None
    };

    Ok(LmOut {
        logits,
        hidden: None,
    })
}
