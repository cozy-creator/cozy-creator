//! Shared `SigLIP2-NaFlex` vision encoder tower (`#![forbid(unsafe_code)]`).
//!
//! Lifted from `hunyuan-image-3` onto `strassen::nn` primitives and the shared pre-norm
//! transformer block in [`crate::clip`]: aspect-preserving NaFlex patch grid, FP32 antialiased
//! bilinear resizing (`align_corners=False, antialias=True`), and zero-mask valid-prefix K/V attention.

use serde::{Deserialize, Serialize};
use strassen::ctx::StepCtx;
use strassen::nn::{LayerNorm, Linear, add_in_place};
use strassen::tensor::Tensor;
use strassen::manifest::WeightManifest;
use strassen::weights::{PinnedModule, WeightLoader, WeightTensor};

use crate::clip::{ClipActivation, PreNormEncoderLayer, load_encoder_layers};
use crate::{Error, Result};

/// Hyperparameters for a `SigLIP2-NaFlex` vision encoder tower.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Siglip2VisionConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_channels: usize,
    pub patch_size: usize,
    pub num_patches: usize,
    pub max_num_patches: usize,
    pub layer_norm_eps: f32,
    pub key_prefix: String,
}

impl Default for Siglip2VisionConfig {
    fn default() -> Self { Self::so400m_naflex() }
}

impl Siglip2VisionConfig {
    /// Canonical `SigLIP2-SO400M-NaFlex` (`1152`-dim, `27` layers, `16` heads, `16x16` patches).
    pub fn so400m_naflex() -> Self {
        Self {
            hidden_size: 1152, intermediate_size: 4304, num_hidden_layers: 27, num_attention_heads: 16,
            num_channels: 3, patch_size: 16, num_patches: 256, max_num_patches: 256,
            layer_norm_eps: 1e-6, key_prefix: "vision_model.".to_owned(),
        }
    }

    pub fn validate(&self) -> Result<()> {
        let side = self.pos_grid_side();
        if self.hidden_size == 0 || self.intermediate_size == 0 || self.num_hidden_layers == 0
            || self.num_attention_heads == 0 || !self.hidden_size.is_multiple_of(self.num_attention_heads)
            || self.num_channels == 0 || self.patch_size == 0 || self.num_patches == 0
            || side * side != self.num_patches || self.max_num_patches == 0
        {
            return Err(Error::Config(format!("invalid Siglip2VisionConfig: {self:?}")));
        }
        Ok(())
    }

    #[inline] pub fn head_dim(&self) -> usize { self.hidden_size / self.num_attention_heads }
    #[inline] pub fn patch_input_dim(&self) -> usize { self.num_channels * self.patch_size * self.patch_size }
    #[inline] pub fn pos_grid_side(&self) -> usize { (self.num_patches as f64).sqrt().round() as usize }
}

/// Preprocessed SigLIP2 NaFlex patch buffer ready for [`Siglip2VisionTower::encode_image`].
#[derive(Debug, Clone)]
pub struct Siglip2PreprocessedImage {
    pub pixel_values: Vec<f32>,
    pub token_height: usize,
    pub token_width: usize,
    pub max_num_patches: usize,
    pub orig_width: usize,
    pub orig_height: usize,
}

impl Siglip2PreprocessedImage {
    #[inline] pub fn valid_len(&self) -> usize { self.token_height * self.token_width }
}

/// Aspect-preserving NaFlex `(token_height, token_width)` patch grid with `h_p * w_p <= max_num_patches`.
pub fn na_flex_patch_grid(orig_h: usize, orig_w: usize, patch_size: usize, max_num_patches: usize) -> (usize, usize) {
    let (h, w, p, mp) = (orig_h.max(1) as f64, orig_w.max(1) as f64, patch_size.max(1) as f64, max_num_patches.max(1) as f64);
    let (mut lo, mut hi) = (0.0f64, (mp.sqrt() * p / h.min(w)).max(1.0) * 2.0);
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        if ((h * mid) / p).floor().max(1.0) * ((w * mid) / p).floor().max(1.0) <= mp { lo = mid; } else { hi = mid; }
    }
    let (mut hp, mut wp) = (((h * lo) / p).floor().max(1.0) as usize, ((w * lo) / p).floor().max(1.0) as usize);
    while hp * wp > max_num_patches {
        if hp >= wp && hp > 1 { hp -= 1; } else if wp > 1 { wp -= 1; } else { break; }
    }
    (hp.max(1), wp.max(1))
}

fn bilinear_aa_1d(in_sz: usize, out_sz: usize) -> Vec<(usize, Vec<f32>)> {
    let scale = (in_sz as f64) / (out_sz.max(1) as f64);
    let (invscale, support) = if scale >= 1.0 { (1.0 / scale, scale) } else { (1.0, 1.0) };
    (0..out_sz).map(|i| {
        let c = (i as f64 + 0.5) * scale;
        let xmin = ((c - support + 0.5).floor() as isize).max(0) as usize;
        let xmax = ((c + support + 0.5).floor() as isize).clamp(0, in_sz as isize) as usize;
        let ws: Vec<f64> = (xmin..xmax).map(|j| (1.0 - (((j as f64 + 0.5) - c) * invscale).abs()).max(0.0)).collect();
        let s: f64 = ws.iter().sum();
        let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
        (xmin, ws.into_iter().map(|w| (w * inv) as f32).collect())
    }).collect()
}

/// Pure-Rust FP32 antialiased bilinear CHW resize (`F.interpolate(..., mode="bilinear", align_corners=False, antialias=True)`).
pub fn resize_chw_bilinear_antialias(src: &[f32], ch: usize, in_h: usize, in_w: usize, out_h: usize, out_w: usize) -> Vec<f32> {
    if in_h == out_h && in_w == out_w { return src.to_vec(); }
    let (yw, xw) = (bilinear_aa_1d(in_h, out_h), bilinear_aa_1d(in_w, out_w));
    let (in_p, tmp_p, out_p) = (in_h * in_w, in_h * out_w, out_h * out_w);
    let mut tmp = vec![0.0f32; ch * tmp_p];
    for c in 0..ch {
        for y in 0..in_h {
            let sr = &src[c * in_p + y * in_w..c * in_p + (y + 1) * in_w];
            let tr = &mut tmp[c * tmp_p + y * out_w..c * tmp_p + (y + 1) * out_w];
            for (ox, (xmin, ws)) in xw.iter().enumerate() {
                tr[ox] = ws.iter().enumerate().map(|(k, &w)| sr[xmin + k] * w).sum();
            }
        }
    }
    let mut out = vec![0.0f32; ch * out_p];
    for c in 0..ch {
        for (oy, (ymin, ws)) in yw.iter().enumerate() {
            let or = &mut out[c * out_p + oy * out_w..c * out_p + (oy + 1) * out_w];
            for (k, &w) in ws.iter().enumerate().filter(|(_, w)| **w != 0.0) {
                let tr = &tmp[c * tmp_p + (ymin + k) * out_w..c * tmp_p + (ymin + k + 1) * out_w];
                for ox in 0..out_w { or[ox] += tr[ox] * w; }
            }
        }
    }
    out
}

/// Resize `[src_h, src_w, D]` positional embeddings to `[max_len, D]` via FP32 antialiased bilinear.
pub fn resize_siglip2_pos_embed(
    pos_hwc: &[f32], src_h: usize, src_w: usize, d: usize, target_h: usize, target_w: usize, max_len: usize,
) -> Result<Vec<f32>> {
    let (src_hw, valid_len) = (src_h * src_w, target_h * target_w);
    if pos_hwc.len() != src_hw * d || valid_len > max_len {
        return Err(Error::Config("resize_siglip2_pos_embed invalid dimensions".into()));
    }
    let mut chw = vec![0.0f32; d * src_hw];
    for pos in 0..src_hw { for c in 0..d { chw[c * src_hw + pos] = pos_hwc[pos * d + c]; } }
    let resized = resize_chw_bilinear_antialias(&chw, d, src_h, src_w, target_h, target_w);
    let mut out = vec![0.0f32; max_len * d];
    for pos in 0..valid_len { for c in 0..d { out[pos * d + c] = resized[c * valid_len + pos]; } }
    if valid_len > 0 && valid_len < max_len {
        let first = out[..d].to_vec();
        for pos in valid_len..max_len { out[pos * d..(pos + 1) * d].copy_from_slice(&first); }
    }
    Ok(out)
}

/// Preprocess HWC RGB `u8` pixels into normalized `[-1, 1]` SigLIP2 NaFlex patches.
pub fn preprocess_siglip2_image(rgb: &[u8], orig_w: usize, orig_h: usize, cfg: &Siglip2VisionConfig) -> Result<Siglip2PreprocessedImage> {
    if rgb.len() != orig_w * orig_h * 3 || cfg.num_channels != 3 {
        return Err(Error::Config("preprocess_siglip2_image: RGB buffer length mismatch".into()));
    }
    let (hp, wp) = na_flex_patch_grid(orig_h, orig_w, cfg.patch_size, cfg.max_num_patches);
    let (th, tw, hw_in) = (hp * cfg.patch_size, wp * cfg.patch_size, orig_h * orig_w);
    let mut chw = vec![0.0f32; 3 * hw_in];
    for pix in 0..hw_in { for c in 0..3 { chw[c * hw_in + pix] = (f32::from(rgb[pix * 3 + c]) / 255.0 - 0.5) / 0.5; } }
    let resized = resize_chw_bilinear_antialias(&chw, 3, orig_h, orig_w, th, tw);
    let (p, pdim, hw_out) = (cfg.patch_size, cfg.patch_input_dim(), th * tw);
    let mut pixel_values = vec![0.0f32; cfg.max_num_patches * pdim];
    for py in 0..hp {
        for px in 0..wp {
            let dst = &mut pixel_values[(py * wp + px) * pdim..(py * wp + px + 1) * pdim];
            let mut k = 0usize;
            for dy in 0..p {
                for dx in 0..p {
                    let pix = (py * p + dy) * tw + px * p + dx;
                    for c in 0..3 {
                        dst[k] = resized[c * hw_out + pix];
                        k += 1;
                    }
                }
            }
        }
    }
    Ok(Siglip2PreprocessedImage { pixel_values, token_height: hp, token_width: wp, max_num_patches: cfg.max_num_patches, orig_width: orig_w, orig_height: orig_h })
}

#[derive(Debug, Clone)]
struct Siglip2VisionInner {
    patch_embedding: Linear,
    position_embedding: WeightTensor,
    layers: Vec<PreNormEncoderLayer>,
    post_layernorm: LayerNorm,
}

/// Reusable `SigLIP2-NaFlex` vision encoder tower returning `[1, max_num_patches, hidden_size]` BF16.
#[derive(Debug, Clone)]
pub struct Siglip2VisionTower {
    config: Siglip2VisionConfig,
    module: PinnedModule<Siglip2VisionInner>,
    manifest: WeightManifest,
}

impl Siglip2VisionTower {
    pub fn load(config: Siglip2VisionConfig, w: &WeightLoader) -> Result<Self> {
        config.validate()?;
        let prefix = config.key_prefix.trim_end_matches('.');
        let module = w.stage_group("siglip2_vision_tower", |g| {
            let vm = if prefix.is_empty() { g.clone() } else { g.pp(prefix) };
            let emb = vm.pp("embeddings");
            let patch_embedding = emb.linear_bias_no_quant("patch_embedding", config.patch_input_dim(), config.hidden_size)?;
            let position_embedding = emb.tensor("position_embedding.weight", [config.num_patches, config.hidden_size])?;
            let layers = load_encoder_layers(
                &vm.pp("encoder").pp("layers"), config.num_hidden_layers, config.hidden_size,
                config.intermediate_size, config.num_attention_heads, config.layer_norm_eps,
                ClipActivation::GeluTanh, false, false,
            )?;
            let post_layernorm = vm.layer_norm("post_layernorm", config.hidden_size, config.layer_norm_eps, true)?;
            Ok(Siglip2VisionInner { patch_embedding, position_embedding, layers, post_layernorm })
        })?;
        Ok(Self { config, module, manifest: w.finish_manifest() })
    }

    pub fn config(&self) -> &Siglip2VisionConfig { &self.config }
    pub fn manifest(&self) -> &WeightManifest { &self.manifest }

    /// Encode a preprocessed image into `[1, max_num_patches, hidden_size]` BF16 hidden states.
    pub fn encode_image(&self, ctx: &StepCtx, img: &Siglip2PreprocessedImage) -> Result<Tensor> {
        let (cfg, seq_len, valid_len) = (&self.config, img.max_num_patches, img.valid_len().min(img.max_num_patches).max(1));
        self.module.with_pinned(ctx, |m| {
            let px = ctx.from_host_f32_as_bf16(&img.pixel_values, [1, seq_len, cfg.patch_input_dim()])?;
            let mut hidden = m.patch_embedding.forward(ctx, &px)?;
            let pos_host = ctx.to_host_f32(m.position_embedding.as_tensor())?;
            let side = cfg.pos_grid_side();
            let resized = resize_siglip2_pos_embed(&pos_host, side, side, cfg.hidden_size, img.token_height, img.token_width, seq_len)?;
            add_in_place(ctx, &mut hidden, &ctx.from_host_f32_as_bf16(&resized, [1, seq_len, cfg.hidden_size])?)?;
            for (idx, layer) in m.layers.iter().enumerate() {
                layer.forward_in_place(ctx, &mut hidden, idx, Some(valid_len))?;
            }
            m.post_layernorm.forward(ctx, &hidden)
        })
    }

    /// Preprocess and encode raw HWC RGB bytes into `([1, max_num_patches, hidden_size], metadata)`.
    pub fn encode_rgb(&self, ctx: &StepCtx, rgb: &[u8], w: usize, h: usize) -> Result<(Tensor, Siglip2PreprocessedImage)> {
        let prep = preprocess_siglip2_image(rgb, w, h, &self.config)?;
        let out = self.encode_image(ctx, &prep)?;
        Ok((out, prep))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use strassen::engine::Engine;
    use strassen::kernels::{QuantLane, SmArch};
    use strassen::DType;
    use super::*;

    #[test]
    fn siglip2_vision_tower_tiny_cpu_forward_shape_and_finite() {
        let cfg = Siglip2VisionConfig {
            hidden_size: 16, intermediate_size: 32, num_hidden_layers: 2, num_attention_heads: 2,
            num_channels: 3, patch_size: 4, num_patches: 16, max_num_patches: 12,
            layer_norm_eps: 1e-6, key_prefix: "vision_model.".to_owned(),
        };
        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024).unwrap();
        let tower = Siglip2VisionTower::load(cfg, &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 77)).unwrap();
        let rgb: Vec<u8> = (0..(12 * 16 * 3)).map(|i| ((i * 29) % 251) as u8).collect();
        let (out, prep) = tower.encode_rgb(&ctx, &rgb, 16, 12).unwrap();
        assert_eq!(out.shape(), &[1, 12, 16]);
        assert_eq!(out.dtype(), DType::Bf16);
        assert!(prep.valid_len() > 0 && prep.valid_len() <= 12);
        assert!(ctx.to_host_f32(&out).unwrap().iter().all(|v| v.is_finite()));
    }
}
