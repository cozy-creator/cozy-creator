//! Pure, stateless [`Net`] `SigLIP2` / `SigLIP2-NaFlex` vision encoder (`cr-436` Phase 3):
//! Conv2d (`[B, C, H, W]`) or NaFlex Linear (`[B, S, C*P*P]`) patch embeddings, learned or
//! pre-resized positional embeddings, Pre-LN ViT blocks with `Net::block` residency markers and
//! valid-prefix K/V slicing, `post_layernorm`, and optional Multihead Attention Pooling (MAP) head.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use strassen::author::{AuthorError, AuthorResult, Net, Value};
use strassen::exec::{AttentionMask, AttentionParams};

use crate::vision::Siglip2VisionConfig;

/// MLP activation function for SigLIP2 / ViT vision blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Siglip2Activation { #[default] GeluTanh, GeluErf }

/// Structural hyperparameters for stateless [`Net`] SigLIP2 vision encoder graphs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Siglip2NetConfig {
    pub hidden_size: usize, pub intermediate_size: usize, pub num_hidden_layers: usize,
    pub num_attention_heads: usize, pub num_channels: usize, pub patch_size: usize,
    pub num_patches: usize, pub layer_norm_eps: f32, pub key_prefix: String,
    pub mlp_activation: Siglip2Activation, pub add_position_embedding: bool, pub use_head: bool,
}

impl Default for Siglip2NetConfig { fn default() -> Self { Self::so400m_naflex() } }

impl Siglip2NetConfig {
    /// `SigLIP2-SO400M-NaFlex` (`1152`-dim, `27` layers, `16` heads, `16x16` patches, Hunyuan-Image-3).
    pub fn so400m_naflex() -> Self {
        Self {
            hidden_size: 1152, intermediate_size: 4304, num_hidden_layers: 27, num_attention_heads: 16,
            num_channels: 3, patch_size: 16, num_patches: 256, layer_norm_eps: 1e-6,
            key_prefix: "vision_model.".to_owned(), mlp_activation: Siglip2Activation::GeluTanh,
            add_position_embedding: true, use_head: false,
        }
    }
    /// Standard fixed-grid `SigLIP2-SO400M-Patch14-384` (`27x27 = 729` patches) with MAP head.
    pub fn so400m_patch14_384() -> Self { Self { patch_size: 14, num_patches: 729, use_head: true, ..Self::so400m_naflex() } }
    /// Standard fixed-grid `SigLIP2-SO400M-Patch16-256` (`16x16 = 256` patches) with MAP head.
    pub fn so400m_patch16_256() -> Self { Self { use_head: true, ..Self::so400m_naflex() } }
    #[inline] pub fn head_dim(&self) -> usize { self.hidden_size / self.num_attention_heads }
    #[inline] pub fn patch_input_dim(&self) -> usize { self.num_channels * self.patch_size * self.patch_size }
    pub fn validate(&self) -> AuthorResult<()> {
        if self.hidden_size == 0 || self.intermediate_size == 0 || self.num_hidden_layers == 0 || self.num_attention_heads == 0
            || !self.hidden_size.is_multiple_of(self.num_attention_heads) || self.num_channels == 0 || self.patch_size == 0
            || !self.layer_norm_eps.is_finite() || self.layer_norm_eps <= 0.0 || (self.add_position_embedding && self.num_patches == 0)
        { return Err(AuthorError::InvalidOp { op: "siglip2_vision_forward".to_owned(), detail: format!("invalid Siglip2NetConfig: {self:?}") }); }
        Ok(())
    }
}

impl From<&Siglip2VisionConfig> for Siglip2NetConfig {
    fn from(v: &Siglip2VisionConfig) -> Self {
        Self {
            hidden_size: v.hidden_size, intermediate_size: v.intermediate_size, num_hidden_layers: v.num_hidden_layers,
            num_attention_heads: v.num_attention_heads, num_channels: v.num_channels, patch_size: v.patch_size,
            num_patches: v.num_patches, layer_norm_eps: v.layer_norm_eps, key_prefix: v.key_prefix.clone(),
            mlp_activation: Siglip2Activation::GeluTanh, add_position_embedding: true, use_head: false,
        }
    }
}

/// Recorded outputs of [`siglip2_vision_forward`].
#[derive(Debug, Clone, Copy)]
pub struct Siglip2NetOutput<'g> { pub last_hidden_state: Value<'g>, pub pooler_output: Option<Value<'g>> }

/// Stateless [`Net`] forward for `SigLIP2` / `SigLIP2-NaFlex` vision encoders.
///
/// Accepts 4D NCHW `[B, C, H, W]` (Conv2d `patch_embedding`) or 3D NaFlex `[B, S, C*P*P]` (Linear).
/// Uses `pos_embed` if provided, else loads `embeddings.position_embedding.weight`.
pub fn siglip2_vision_forward<'g>(
    net: &Net<'g>, pixels: Value<'g>, pos_embed: Option<Value<'g>>, valid_len: Option<usize>, cfg: &Siglip2NetConfig,
) -> AuthorResult<Siglip2NetOutput<'g>> {
    cfg.validate()?;
    let (px_desc, d, heads, head_dim, inter, eps) = (net.desc(pixels)?, cfg.hidden_size, cfg.num_attention_heads, cfg.head_dim(), cfg.intermediate_size, cfg.layer_norm_eps);
    let (vm, p) = (net.sub(cfg.key_prefix.trim_end_matches('.')), cfg.patch_size);
    let emb = vm.sub("embeddings");
    let (b, seq, mut hidden) = match px_desc.shape.as_slice() {
        &[b, c, h, w] if b > 0 && c == cfg.num_channels && h > 0 && w > 0 && h.is_multiple_of(p) && w.is_multiple_of(p) => {
            let seq = (h / p) * (w / p);
            let conv = emb.conv2d("patch_embedding", pixels, d, [p, p], [p, p], [0, 0])?;
            (b, seq, emb.permute(emb.reshape(conv, [b, d, seq])?, &[0, 2, 1])?)
        }
        &[b, seq, pdim] if b > 0 && seq > 0 && pdim == cfg.patch_input_dim() => (b, seq, emb.linear_bias("patch_embedding", pixels, d)?),
        other => return Err(AuthorError::InvalidShape { op: "siglip2_vision_forward".to_owned(), detail: format!("incompatible pixels {other:?}") }),
    };

    if let Some(pe) = pos_embed {
        let pe_b = match net.shape(pe)?.as_slice() {
            &[1, ps, pd] if ps == seq && pd == d => repeat_batch(net, pe, b)?,
            &[pb, ps, pd] if pb == b && ps == seq && pd == d => pe,
            other => return Err(AuthorError::InvalidShape { op: "siglip2_vision_forward".to_owned(), detail: format!("bad pos_embed {other:?}") }),
        };
        hidden = vm.add(hidden, pe_b)?;
    } else if cfg.add_position_embedding {
        if seq != cfg.num_patches { return Err(AuthorError::InvalidShape { op: "siglip2_vision_forward".to_owned(), detail: format!("seq={seq} != num_patches={}", cfg.num_patches) }); }
        let pos_w = emb.weight_tensor("position_embedding.weight", &[cfg.num_patches, d], px_desc.dtype)?;
        hidden = vm.add(hidden, repeat_batch(&emb, emb.reshape(pos_w, [1, seq, d])?, b)?)?;
    }

    let (kv_len, enc) = (valid_len.map_or(seq, |v| v.min(seq).max(1)), vm.sub("encoder"));
    let params = AttentionParams { heads, kv_heads: heads, head_dim, mask: AttentionMask::Dense, scale: None };
    for i in 0..cfg.num_hidden_layers {
        hidden = enc.block(i, "layers", |blk| {
            let (xn1, sa) = (blk.layer_norm("layer_norm1", hidden, eps, true)?, blk.sub("self_attn"));
            let q = sa.reshape(sa.linear_bias("q_proj", xn1, d)?, [b, seq, heads, head_dim])?;
            let (mut k, mut v) = (sa.reshape(sa.linear_bias("k_proj", xn1, d)?, [b, seq, heads, head_dim])?, sa.reshape(sa.linear_bias("v_proj", xn1, d)?, [b, seq, heads, head_dim])?);
            if kv_len < seq { (k, v) = (sa.slice(k, 1, 0, kv_len)?, sa.slice(v, 1, 0, kv_len)?); }
            let h = blk.add(hidden, sa.linear_bias("out_proj", sa.reshape(sa.attention(q, k, v, params.clone())?, [b, seq, d])?, d)?)?;
            let (xn2, mlp) = (blk.layer_norm("layer_norm2", h, eps, true)?, blk.sub("mlp"));
            blk.add(h, mlp.linear_bias("fc2", apply_act(&mlp, mlp.linear_bias("fc1", xn2, inter)?, cfg.mlp_activation)?, d)?)
        })?;
    }

    let last_hidden_state = vm.layer_norm("post_layernorm", hidden, eps, true)?;
    let pooler_output = if cfg.use_head {
        Some(vm.block_named("head", |head| {
            let probe = repeat_batch(head, head.weight_tensor("probe", &[1, 1, d], px_desc.dtype)?, b)?;
            let (kv_src, att) = (if kv_len < seq { head.slice(last_hidden_state, 1, 0, kv_len)? } else { last_hidden_state }, head.sub("attention"));
            let (q, k, v) = if att.has_weight("in_proj_weight") {
                let qkv = att.linear_with_keys("in_proj", "in_proj_weight", att.has_weight("in_proj_bias").then_some("in_proj_bias"), att.concat(&[probe, kv_src], 1)?, 3 * d)?;
                let (qt, kvt) = (att.slice(qkv, 1, 0, 1)?, att.slice(qkv, 1, 1, kv_len)?);
                (att.reshape(att.slice(qt, 2, 0, d)?, [b, 1, heads, head_dim])?, att.reshape(att.slice(kvt, 2, d, d)?, [b, kv_len, heads, head_dim])?, att.reshape(att.slice(kvt, 2, 2 * d, d)?, [b, kv_len, heads, head_dim])?)
            } else {
                (att.reshape(att.linear_bias("q_proj", probe, d)?, [b, 1, heads, head_dim])?, att.reshape(att.linear_bias("k_proj", kv_src, d)?, [b, kv_len, heads, head_dim])?, att.reshape(att.linear_bias("v_proj", kv_src, d)?, [b, kv_len, heads, head_dim])?)
            };
            let pooled = att.linear_bias("out_proj", att.reshape(att.attention(q, k, v, params)?, [b, 1, d])?, d)?;
            let (ln, mlp) = (head.layer_norm("layernorm", pooled, eps, true)?, head.sub("mlp"));
            head.reshape(head.add(pooled, mlp.linear_bias("fc2", apply_act(&mlp, mlp.linear_bias("fc1", ln, inter)?, cfg.mlp_activation)?, d)?)?, [b, d])
        })?)
    } else { None };
    Ok(Siglip2NetOutput { last_hidden_state, pooler_output })
}

fn repeat_batch<'g>(net: &Net<'g>, x: Value<'g>, b: usize) -> AuthorResult<Value<'g>> { if b <= 1 { Ok(x) } else { net.concat(&vec![x; b], 0) } }
fn apply_act<'g>(net: &Net<'g>, x: Value<'g>, act: Siglip2Activation) -> AuthorResult<Value<'g>> { match act { Siglip2Activation::GeluTanh => net.gelu(x), Siglip2Activation::GeluErf => net.gelu_erf(x) } }

#[cfg(test)]
mod tests {
    use super::*;
    use strassen::{DType, Layout, author::MemoryWeightResolver, exec::{ExecTarget, HardwareBudget, TensorDesc, bind_cuda_plan, compile_plan_ladder_prepared}};
    fn k(p: &str, t: &str) -> String { if p.is_empty() { t.to_owned() } else { format!("{p}.{t}") } }
    fn wb(r: &mut MemoryWeightResolver, p: &str, t: &str, w: Vec<usize>, b: usize) { let f = k(p, t); r.insert_bf16("model", format!("{f}.weight"), w).unwrap(); r.insert_bf16("model", format!("{f}.bias"), vec![b]).unwrap(); }
    fn populate(cfg: &Siglip2NetConfig, conv: bool) -> MemoryWeightResolver {
        let (mut r, pfx, d, inter, p) = (MemoryWeightResolver::new(), cfg.key_prefix.trim_end_matches('.'), cfg.hidden_size, cfg.intermediate_size, cfg.patch_size);
        if conv { wb(&mut r, pfx, "embeddings.patch_embedding", vec![d, cfg.num_channels, p, p], d); r.insert_bf16("model", k(pfx, "embeddings.position_embedding.weight"), vec![cfg.num_patches, d]).unwrap(); }
        else { wb(&mut r, pfx, "embeddings.patch_embedding", vec![d, cfg.patch_input_dim()], d); }
        for i in 0..cfg.num_hidden_layers {
            let lp = format!("encoder.layers.{i}");
            wb(&mut r, pfx, &format!("{lp}.layer_norm1"), vec![d], d); wb(&mut r, pfx, &format!("{lp}.layer_norm2"), vec![d], d);
            for pr in ["q_proj", "k_proj", "v_proj", "out_proj"] { wb(&mut r, pfx, &format!("{lp}.self_attn.{pr}"), vec![d, d], d); }
            wb(&mut r, pfx, &format!("{lp}.mlp.fc1"), vec![inter, d], inter); wb(&mut r, pfx, &format!("{lp}.mlp.fc2"), vec![d, inter], d);
        }
        wb(&mut r, pfx, "post_layernorm", vec![d], d);
        if cfg.use_head {
            for (t, s) in [("head.probe", vec![1, 1, d]), ("head.attention.in_proj_weight", vec![3 * d, d]), ("head.attention.in_proj_bias", vec![3 * d])] { r.insert_bf16("model", k(pfx, t), s).unwrap(); }
            wb(&mut r, pfx, "head.attention.out_proj", vec![d, d], d); wb(&mut r, pfx, "head.layernorm", vec![d], d);
            wb(&mut r, pfx, "head.mlp.fc1", vec![inter, d], inter); wb(&mut r, pfx, "head.mlp.fc2", vec![d, inter], d);
        }
        r
    }
    #[test]
    fn siglip2_vision_forward_binds_cleanly_on_sm120() {
        let budget = HardwareBudget { usable_vram_bytes: 1 << 30, vram_cap_bytes: None, pcie_h2d_gbps: 25.0, steps: 1, block_compute_ms_hint: 1.0 };
        let check = |g: &strassen::OpGraph| { for p in &compile_plan_ladder_prepared(g, ExecTarget::Sm120, &budget, |_, _| Ok(1 << 20)).expect("plans").plans { bind_cuda_plan(g, p).expect("binds"); } };
        let cfg_conv = Siglip2NetConfig { hidden_size: 16, intermediate_size: 32, num_hidden_layers: 2, num_attention_heads: 2, num_channels: 3, patch_size: 4, num_patches: 4, layer_norm_eps: 1e-6, key_prefix: "vision_model.".to_owned(), mlp_activation: Siglip2Activation::GeluTanh, add_position_embedding: true, use_head: true };
        let g_conv = Net::record_multi(&[("pixels", TensorDesc::new(vec![1, 3, 8, 8], DType::Bf16, Layout::Nchw))], &populate(&cfg_conv, true), |n, xs| { let o = siglip2_vision_forward(n, xs[0], None, None, &cfg_conv)?; Ok(vec![o.last_hidden_state, o.pooler_output.expect("MAP head")]) }).unwrap();
        assert!(g_conv.value_desc(g_conv.outputs[0]).unwrap().shape == [1, 4, 16] && g_conv.value_desc(g_conv.outputs[1]).unwrap().shape == [1, 16]);
        check(&g_conv);
        let cfg_nf = Siglip2NetConfig { use_head: false, ..cfg_conv };
        let g_nf = Net::record(&[("pixels", TensorDesc::contiguous(vec![1, 6, 48], DType::Bf16)), ("pos_embed", TensorDesc::contiguous(vec![1, 6, 16], DType::Bf16))], &populate(&cfg_nf, false), |n, xs| Ok(siglip2_vision_forward(n, xs[0], Some(xs[1]), Some(4), &cfg_nf)?.last_hidden_state)).unwrap();
        assert_eq!(g_nf.value_desc(g_nf.outputs[0]).unwrap().shape, &[1, 6, 16]);
        check(&g_nf);
    }
}
