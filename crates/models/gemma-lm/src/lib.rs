//! Gemma 4's dense language model, as a text encoder: other models read the states of its layers. It writes no answers yet.
//!
//! From `transformers` 5.14 `modeling_gemma4_unified.py`. What sets it apart from Qwen: norms before and after each part,
//! a learned factor on every layer's result, values normed like queries and keys, attention without `1 / sqrt(d)`, and
//! every sixth layer global, with wider heads that share one key and value head.

#![forbid(unsafe_code)]

mod arch;
mod config;

pub use arch::{GEMMA4_ARCH, Gemma4ArchSpec, hf_to_gguf_key, register_global_architectures};
pub use config::{Gemma4Config, Layers};

use strassen::diffusion::f32_to_bf16_bits;
use strassen::llm::prelude::*;
use strassen::prelude::*;

/// For `Request::encode_text`.
pub const MODEL: Lm = Lm { forward, media: None, draft: None, chat_dialect: None };

/// The states that `transformers` calls `output_hidden_states`: the embedding, every layer's result but the last one's, and
/// that one after the final norm.
pub fn all_hidden_states(layers: usize, pack: LayerPack) -> Taps {
    let blocks = (0..layers.saturating_sub(1) as u32).map(Tap::BlockOut);
    Taps::new(std::iter::once(Tap::Embedding).chain(blocks).chain([Tap::FinalNorm]).collect(), pack)
}

fn forward<'g>(o: &Ops<'g>, t: &Toks<'g>, p: &Pos<'g>, kv: &mut Kv<'g>) -> Result<LmOut<'g>> {
    let c = o.config::<Gemma4Config>()?;
    if p.needs_logits() {
        return Err(AuthorError::Unsupported { op: "gemma4".into(), detail: "Gemma 4 runs as a text encoder only".into() });
    }
    // Rounded to BF16 as in the original, 62 instead of 61.97 for a width of 3840.
    let scale = f32::from_bits(u32::from(f32_to_bf16_bits((c.hidden_size as f32).sqrt())) << 16);
    let embedded = t.embed_off_card(o, "token_embd", scale)?;
    let seq = o.shape(embedded)?.iter().rev().nth(1).copied().unwrap_or(1);
    let mut x = o.tap_layer("embedding", None, o.reshape(embedded, [1, seq, c.hidden_size])?);
    for i in 0..c.layers {
        x = o.block(i, "blk", |b| {
            let a = attention(b, &c, p, kv, i, seq, b.rms_norm_weighted("attn_norm", x, c.rms_norm_eps)?)?;
            let x = b.add(x, b.rms_norm_weighted("post_attention_norm", a, c.rms_norm_eps)?)?;
            let n = b.rms_norm_weighted("ffn_norm", x, c.rms_norm_eps)?;
            let gate = b.gelu(b.linear("ffn_gate", n, c.intermediate_size)?)?;
            let up = b.linear("ffn_up", n, c.intermediate_size)?;
            let down = b.linear("ffn_down", b.mul(gate, up)?, c.hidden_size)?;
            let x = b.add(x, b.rms_norm_weighted("post_ffw_norm", down, c.rms_norm_eps)?)?;
            b.scale_by(x, b.weight_tensor_cast("layer_output_scale.weight", &[1], b.dtype(x)?)?)
        })?;
        x = o.tap_layer("l_out", Some(i), x);
    }
    let x = o.tap_layer("result_pre_norm", None, x);
    if o.has_weight("output_norm.weight") {
        o.tap_layer("result_norm", None, o.rms_norm_weighted("output_norm", x, c.rms_norm_eps)?);
    }
    Ok(LmOut { logits: None, hidden: None })
}

fn attention<'g>(b: &Ops<'g>, c: &Gemma4Config, p: &Pos<'g>, kv: &mut Kv<'g>, layer: usize, seq: usize, x: Value<'g>) -> Result<Value<'g>> {
    let global = c.is_global(layer);
    let kind = if global { &c.global } else { &c.local };
    let (heads, d) = (c.heads, kind.head_dim);
    let q = b.reshape(b.linear("attn_q", x, heads * d)?, [1, seq, heads, d])?;
    let k = b.reshape(b.linear("attn_k", x, kind.kv_heads * d)?, [1, seq, kind.kv_heads, d])?;
    let v = if global && c.global_values_are_keys { k } else { b.reshape(b.linear("attn_v", x, kind.kv_heads * d)?, [1, seq, kind.kv_heads, d])? };
    let placed = |name, y| rotate(b, b.rms_norm_weighted(name, y, c.rms_norm_eps)?, p, kind);
    let (q, k) = (placed("attn_q_norm", q)?, placed("attn_k_norm", k)?);
    let v = b.rms_norm("attn_v_norm", v, c.rms_norm_eps)?;

    let causal = p.seq(MediaAttention::Causal);
    let mut attn = Attn::new(heads, kind.kv_heads, d);
    attn.causal = Causal::BottomRight;
    attn.segments = Some((causal, causal));
    attn.scale = Some(1.0);
    let y = if d > 256 {
        // The cards' attention kernels end at 256 a head. This one is exact at any width, and slower.
        b.attention(q, &[(k, v)], &attn)?
    } else {
        let sees = if global || seq <= c.sliding_window { Cache::Full } else { Cache::Sliding(c.sliding_window as u32) };
        kv.attend(b, layer, sees, q, Some((k, v)), &attn)?
    };
    b.linear("attn_output", b.reshape(y, [1, seq, heads * d])?, c.hidden_size)
}

/// Rotates the first `rotated` of the `head_dim / 2` pairs `(i, i + head_dim / 2)`, at frequencies spaced for all of them. The
/// rotation wants its pairs side by side, so they're put in front; queries and keys alike, which leaves their products as they are.
fn rotate<'g>(b: &Ops<'g>, y: Value<'g>, p: &Pos<'g>, kind: &Layers) -> Result<Value<'g>> {
    let (half, pairs) = (kind.head_dim / 2, kind.rotated);
    if pairs == half {
        return b.rope_pos(y, p.ids(), kind.head_dim, false, kind.rope_theta);
    }
    let part = |start, len| b.slice(y, 3, start, len);
    let y = b.concat(&[part(0, pairs)?, part(half, pairs)?, part(pairs, half - pairs)?, part(half + pairs, half - pairs)?], 3)?;
    let theta = kind.rope_theta.powf(pairs as f32 / half as f32);
    b.rope_pos(y, p.ids(), 2 * pairs, false, theta)
}
