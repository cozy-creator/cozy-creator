//! Qwen3 dense language model (`llama.cpp b13235` `src/models/qwen3.cpp:57-158`, `cr-445` M1).
//!
//! One shared [`forward`] serves headless text encoding (`Pos::needs_logits() == false`, zero LM
//! head weight lookup), prefill, single-token decode, and speculative verification.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use strassen::llm::prelude::*;
use strassen::prelude::*;

use crate::common::{
    embed_3d, final_norm_with_taps, hf_text_obj, opt_bool, opt_f32, opt_usize_checked,
    parse_hf_json_root, parse_rope_theta, parse_tie_word_embeddings, qkv_proj, req_usize,
    resolve_lm_head_key, swiglu,
};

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
        const OP: &str = "qwen3::Qwen3Config::from_hf_config_json";
        let root = parse_hf_json_root(bytes, OP)?;
        let root_obj = root.as_object().expect("validated object");
        let cfg_obj = hf_text_obj(root_obj, true);

        let layers = req_usize(cfg_obj, "num_hidden_layers", OP)?;
        let hidden_size = req_usize(cfg_obj, "hidden_size", OP)?;
        let heads = req_usize(cfg_obj, "num_attention_heads", OP)?;
        let kv_heads = opt_usize_checked(cfg_obj, "num_key_value_heads", OP)?.unwrap_or(heads);
        let head_dim = match opt_usize_checked(cfg_obj, "head_dim", OP)? {
            Some(hd) => hd,
            None => {
                if heads == 0 || !hidden_size.is_multiple_of(heads) {
                    return Err(AuthorError::InvalidOp {
                        op: OP.into(),
                        detail: format!(
                            "HF config.json omitted 'head_dim' and hidden_size ({hidden_size}) is not divisible by num_attention_heads ({heads})"
                        ),
                    });
                }
                hidden_size / heads
            }
        };
        let max_position_embeddings = opt_usize_checked(cfg_obj, "max_position_embeddings", OP)?
            .or(opt_usize_checked(cfg_obj, "context_length", OP)?)
            .or(opt_usize_checked(cfg_obj, "max_seq_len", OP)?)
            .filter(|&n| n > 0);

        let config = Self {
            layers,
            hidden_size,
            heads,
            kv_heads,
            head_dim,
            intermediate_size: req_usize(cfg_obj, "intermediate_size", OP)?,
            vocab_size: req_usize(cfg_obj, "vocab_size", OP)?,
            rms_norm_eps: opt_f32(cfg_obj, "rms_norm_eps").unwrap_or(1e-6),
            rope_theta: parse_rope_theta(cfg_obj, root_obj, 1_000_000.0),
            tie_word_embeddings: parse_tie_word_embeddings(cfg_obj, root_obj),
            fused_qkv: false,
            qkv_bias: opt_bool(cfg_obj, "attention_bias").unwrap_or(false),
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
    chat_dialect: Some(crate::chat_dialect::QWEN_CHAT_DIALECT),
};

/// Single unified Qwen3 dense forward (`llama.cpp b13235` `src/models/qwen3.cpp:57-158`).
pub fn forward<'g>(o: &Ops<'g>, t: &Toks<'g>, p: &Pos<'g>, kv: &mut Kv<'g>) -> Result<LmOut<'g>> {
    let c = o.config::<Qwen3Config>()?;
    c.validate()?;

    let (batch, seq_len, x0) = embed_3d(o, t, "token_embd", c.hidden_size, c.tie_word_embeddings, false, "qwen3::forward")?;
    let mut x = o.tap_layer("embedding", None, x0);

    let causal_seq = p.seq(MediaAttention::Causal);
    let q_dim = c.heads * c.head_dim;
    let kv_dim = c.kv_heads * c.head_dim;

    for i in 0..c.layers {
        x = o.block(i, "blk", |b| {
            let n = b.rms_norm_weighted("attn_norm", x, c.rms_norm_eps)?;
            let (q_lin, k_lin, v_lin) = qkv_proj(b, n, q_dim, kv_dim, c.fused_qkv, c.qkv_bias)?;

            let q = b.reshape(q_lin, [batch, seq_len, c.heads, c.head_dim])?;
            let k = b.reshape(k_lin, [batch, seq_len, c.kv_heads, c.head_dim])?;
            let v = b.reshape(v_lin, [batch, seq_len, c.kv_heads, c.head_dim])?;

            let q = b.rms_norm_weighted("attn_q_norm", q, c.rms_norm_eps)?;
            let k = b.rms_norm_weighted("attn_k_norm", k, c.rms_norm_eps)?;
            let q = b.rope_pos(q, p.ids(), c.head_dim, false, c.rope_theta)?;
            let k = b.rope_pos(k, p.ids(), c.head_dim, false, c.rope_theta)?;

            let mut attn = Attn::new(c.heads, c.kv_heads, c.head_dim);
            attn.causal = Causal::BottomRight;
            attn.segments = Some((causal_seq, causal_seq));
            let y = kv.attend(b, i, Cache::Full, q, Some((k, v)), &attn)?;

            let y_flat = b.reshape(y, [batch, seq_len, q_dim])?;
            let u = b.add(x, b.linear_opt_bias("attn_output", y_flat, c.hidden_size)?)?;

            let fn_in = b.rms_norm_weighted("ffn_norm", u, c.rms_norm_eps)?;
            let down = swiglu(b, fn_in, c.intermediate_size, c.hidden_size)?;
            b.add(u, down)
        })?;
        x = o.tap_layer("l_out", Some(i), x);
    }

    let z = final_norm_with_taps(o, p, x, c.rms_norm_eps, false)?;
    let logits = if p.needs_logits() {
        let selected = o.gather_rows(z, p.outputs(), 1)?;
        let head_key = resolve_lm_head_key(o, "output", c.tie_word_embeddings);
        Some(o.linear_opt_bias(head_key, selected, c.vocab_size)?)
    } else {
        None
    };

    Ok(LmOut {
        logits,
        hidden: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen3_hf_config_json_parses_06b_schema() {
        let qwen3_06b_cfg = serde_json::json!({
            "architectures": ["Qwen3ForCausalLM"],
            "attention_bias": false,
            "head_dim": 128,
            "hidden_size": 1024,
            "intermediate_size": 3072,
            "num_attention_heads": 16,
            "num_hidden_layers": 28,
            "num_key_value_heads": 8,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1_000_000.0,
            "tie_word_embeddings": true,
            "vocab_size": 151936
        });
        let parsed =
            Qwen3Config::from_hf_config_json(&serde_json::to_vec(&qwen3_06b_cfg).unwrap()).unwrap();
        assert_eq!(parsed.layers, 28);
        assert_eq!(parsed.hidden_size, 1024);
        assert_eq!(parsed.heads, 16);
        assert_eq!(parsed.kv_heads, 8);
        assert_eq!(parsed.head_dim, 128);
        assert_eq!(parsed.intermediate_size, 3072);
        assert_eq!(parsed.vocab_size, 151936);
        assert!(parsed.tie_word_embeddings);
        assert!(!parsed.qkv_bias);
    }

    #[test]
    fn raw_qwen3_tokenizer_does_not_append_spurious_eos() {
        let qwen3_tok_json = r#"{
            "version": "1.0",
            "added_tokens": [
                {"id": 0, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 1, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 2, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 3, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
                {"id": 4, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false}
            ],
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
            "post_processor": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": true},
            "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
            "model": {
                "type": "BPE",
                "vocab": {
                    "<|endoftext|>": 0, "<|im_start|>": 1, "<|im_end|>": 2, "<think>": 3, "</think>": 4,
                    "u": 5, "s": 6, "e": 7, "r": 8, "a": 9, "i": 10, "t": 11, "n": 12,
                    "d": 13, "f": 14, "o": 15, "x": 16, "Ċ": 17, "Ġ": 18
                },
                "merges": []
            }
        }"#;
        let tok = strassen::tokenizer::Tokenizer::from_json_str(qwen3_tok_json).unwrap();
        assert!(!tok.special_tokens().add_bos_default);
        assert!(!tok.special_tokens().add_eos_default);
        assert!(tok.special_tokens().eos.is_some());

        let formatted = "<|im_start|>user\nred fox<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        let ids = tok.encode_with_special_parsing(formatted, true);
        // Must end with `\n\n` (17, 17), never a spurious trailing `<|endoftext|>` (0) or `<|im_end|>` (2).
        assert_eq!(ids[ids.len() - 2..], [17, 17]);
    }
}
