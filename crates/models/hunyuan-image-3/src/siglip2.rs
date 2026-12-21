//! `SigLIP2-SO400M-NaFlex` vision encoder + `LightProjector` (`vision_aligner`) for
//! `Hunyuan-Image-3` on `strassen::author::Net`.
//!
//! Strictly `#![forbid(unsafe_code)]`:
//! - 27 encoder layers, `hidden_size = 1152`, `num_heads = 16`, `head_dim = 72`, `gelu_tanh` MLP.
//! - Antialiased bilinear 2D positional embedding resize (`[16, 16] -> [h_p, w_p]` in FP32, matching
//!   PyTorch `F.interpolate(..., mode="bilinear", align_corners=False, antialias=True)`).
//! - Valid patches are strictly a contiguous prefix `0..h_p*w_p`, so attention slices K/V to
//!   `0..valid_len` with zero 4D mask kernel (bit-identical to `-inf` padding mask).

use strassen::author::{AuthorResult, Net, WeightResolver};
use strassen::exec::{AttentionMask, AttentionParams, OpGraph, TensorDesc};
use strassen::{DType, Error, Result};

use crate::config::{LightProjectorConfig, Siglip2Config};

/// Preprocessed SigLIP2 NaFlex patch tensor ready for [`record_siglip2_vision_graph`].
#[derive(Debug, Clone)]
pub struct Siglip2PreprocessedImage {
    /// Flattened patches of shape `[max_num_patches, 3 * patch_size * patch_size]` in FP32,
    /// normalized to `[-1, 1]` with padding rows `valid_len..max_num_patches` set to `0.0`.
    pub pixel_values: Vec<f32>,
    /// Number of valid vertical patches (`h_p`).
    pub token_height: usize,
    /// Number of valid horizontal patches (`w_p`).
    pub token_width: usize,
    /// Total padded sequence length (`max_num_patches`, e.g. `256`).
    pub max_num_patches: usize,
    /// Original image width before resizing.
    pub orig_width: usize,
    /// Original image height before resizing.
    pub orig_height: usize,
}

impl Siglip2PreprocessedImage {
    #[inline]
    pub fn valid_len(&self) -> usize {
        self.token_height * self.token_width
    }
}

/// Compute the `(token_height, token_width)` patch grid for an image `(height, width)` under
/// `Siglip2ImageProcessorFast` NaFlex (`h_p * w_p <= max_num_patches`, preserving aspect ratio).
pub fn na_flex_patch_grid(
    orig_height: usize,
    orig_width: usize,
    patch_size: usize,
    max_num_patches: usize,
) -> (usize, usize) {
    let h = orig_height.max(1) as f64;
    let w = orig_width.max(1) as f64;
    let p = patch_size.max(1) as f64;
    let max_p = max_num_patches.max(1) as f64;

    let mut lo = 0.0f64;
    let mut hi = (max_p.sqrt() * p / h.min(w)).max(1.0) * 2.0;
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        let hp = ((h * mid) / p).floor().max(1.0);
        let wp = ((w * mid) / p).floor().max(1.0);
        if hp * wp <= max_p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mut hp = ((h * lo) / p).floor().max(1.0) as usize;
    let mut wp = ((w * lo) / p).floor().max(1.0) as usize;
    while hp * wp > max_num_patches {
        if hp >= wp && hp > 1 {
            hp -= 1;
        } else if wp > 1 {
            wp -= 1;
        } else {
            break;
        }
    }
    (hp.max(1), wp.max(1))
}

/// Preprocess an RGB `u8` HWC image `(orig_height, orig_width)` into SigLIP2 NaFlex patches.
pub fn preprocess_siglip2_image(
    rgb: &[u8],
    orig_width: usize,
    orig_height: usize,
    cfg: &Siglip2Config,
) -> Result<Siglip2PreprocessedImage> {
    if rgb.len() != orig_width * orig_height * 3 {
        return Err(Error::Config(format!(
            "preprocess_siglip2_image: rgb len {} != {orig_width}*{orig_height}*3",
            rgb.len()
        )));
    }
    let (h_p, w_p) =
        na_flex_patch_grid(orig_height, orig_width, cfg.patch_size, cfg.max_num_patches);
    let target_h = h_p * cfg.patch_size;
    let target_w = w_p * cfg.patch_size;

    let mut chw = vec![0.0f32; 3 * orig_height * orig_width];
    let hw_in = orig_height * orig_width;
    for y in 0..orig_height {
        for x in 0..orig_width {
            let idx = (y * orig_width + x) * 3;
            let pix = y * orig_width + x;
            chw[pix] = (f32::from(rgb[idx]) / 255.0 - 0.5) / 0.5;
            chw[hw_in + pix] = (f32::from(rgb[idx + 1]) / 255.0 - 0.5) / 0.5;
            chw[2 * hw_in + pix] = (f32::from(rgb[idx + 2]) / 255.0 - 0.5) / 0.5;
        }
    }
    let resized = resize_chw_bilinear_antialias(&chw, 3, orig_height, orig_width, target_h, target_w);

    // Patchify `[3, h_p*p, w_p*p]` -> `[max_num_patches, p*p*3]` in `[P, P, C]` order
    // (`[dy, dx, c]` per patch), matching HF `Siglip2ImageProcessorFast::convert_image_to_patches`.
    let p = cfg.patch_size;
    let patch_dim = cfg.patch_input_dim();
    let mut pixel_values = vec![0.0f32; cfg.max_num_patches * patch_dim];
    let hw_out = target_h * target_w;
    for py in 0..h_p {
        for px in 0..w_p {
            let patch_idx = py * w_p + px;
            let dst = &mut pixel_values[patch_idx * patch_dim..(patch_idx + 1) * patch_dim];
            let mut k = 0usize;
            for dy in 0..p {
                let y = py * p + dy;
                let row_base = y * target_w + px * p;
                for dx in 0..p {
                    let pix = row_base + dx;
                    for c in 0..3 {
                        dst[k] = resized[c * hw_out + pix];
                        k += 1;
                    }
                }
            }
        }
    }

    Ok(Siglip2PreprocessedImage {
        pixel_values,
        token_height: h_p,
        token_width: w_p,
        max_num_patches: cfg.max_num_patches,
        orig_width,
        orig_height,
    })
}

/// 1D filter tap weights for PyTorch `F.interpolate(..., mode="bilinear", align_corners=False, antialias=True)`.
fn bilinear_aa_1d_weights(in_size: usize, out_size: usize) -> Vec<(usize, Vec<f32>)> {
    let scale = (in_size as f64) / (out_size.max(1) as f64);
    let (invscale, support) = if scale >= 1.0 {
        (1.0 / scale, scale)
    } else {
        (1.0, 1.0)
    };
    let mut table = Vec::with_capacity(out_size);
    for i in 0..out_size {
        let center = (i as f64 + 0.5) * scale;
        let xmin = ((center - support + 0.5).floor() as isize).max(0) as usize;
        let xmax = ((center + support + 0.5).floor() as isize)
            .min(in_size as isize)
            .max(0) as usize;
        let mut ws = Vec::with_capacity(xmax.saturating_sub(xmin));
        let mut sum = 0.0f64;
        for j in xmin..xmax {
            let x = ((j as f64 + 0.5) - center) * invscale;
            let w = (1.0 - x.abs()).max(0.0);
            ws.push(w);
            sum += w;
        }
        let inv_sum = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        let ws_f32: Vec<f32> = ws.into_iter().map(|w| (w * inv_sum) as f32).collect();
        table.push((xmin, ws_f32));
    }
    table
}

/// Exact pure-Rust FP32 antialiased bilinear 2D resize on CHW data (`[C, H_in, W_in]` -> `[C, H_out, W_out]`),
/// matching PyTorch `F.interpolate(x, size=(out_h, out_w), mode="bilinear", align_corners=False, antialias=True)`.
pub fn resize_chw_bilinear_antialias(
    src: &[f32],
    channels: usize,
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
) -> Vec<f32> {
    debug_assert_eq!(src.len(), channels * in_h * in_w);
    if in_h == out_h && in_w == out_w {
        return src.to_vec();
    }
    let y_weights = bilinear_aa_1d_weights(in_h, out_h);
    let x_weights = bilinear_aa_1d_weights(in_w, out_w);

    let mut tmp = vec![0.0f32; channels * in_h * out_w];
    let in_plane = in_h * in_w;
    let tmp_plane = in_h * out_w;
    let out_plane = out_h * out_w;

    for c in 0..channels {
        let s_base = c * in_plane;
        let t_base = c * tmp_plane;
        for y in 0..in_h {
            let s_row = &src[s_base + y * in_w..s_base + (y + 1) * in_w];
            let t_row = &mut tmp[t_base + y * out_w..t_base + (y + 1) * out_w];
            for (ox, (xmin, ws)) in x_weights.iter().enumerate() {
                let mut acc = 0.0f32;
                for (k, &w) in ws.iter().enumerate() {
                    acc += s_row[xmin + k] * w;
                }
                t_row[ox] = acc;
            }
        }
    }

    let mut out = vec![0.0f32; channels * out_h * out_w];
    for c in 0..channels {
        let t_base = c * tmp_plane;
        let o_base = c * out_plane;
        for (oy, (ymin, ws)) in y_weights.iter().enumerate() {
            let o_row = &mut out[o_base + oy * out_w..o_base + (oy + 1) * out_w];
            for (k, &w) in ws.iter().enumerate() {
                if w == 0.0 {
                    continue;
                }
                let t_row = &tmp[t_base + (ymin + k) * out_w..t_base + (ymin + k + 1) * out_w];
                for ox in 0..out_w {
                    o_row[ox] += t_row[ox] * w;
                }
            }
        }
    }

    out
}

/// Resize SigLIP2 positional embeddings `[src_h, src_w, D]` -> `[max_len, D]` with FP32
/// antialiased bilinear interpolation and padding filled with `resized[0]` (matching
/// `Siglip2VisionEmbeddings.resize_positional_embeddings`).
pub fn resize_siglip2_pos_embed(
    pos_embed_hwc: &[f32],
    src_h: usize,
    src_w: usize,
    embed_dim: usize,
    target_h: usize,
    target_w: usize,
    max_length: usize,
) -> Result<Vec<f32>> {
    if pos_embed_hwc.len() != src_h * src_w * embed_dim {
        return Err(Error::Config(format!(
            "resize_siglip2_pos_embed len {} != {src_h}*{src_w}*{embed_dim}",
            pos_embed_hwc.len()
        )));
    }
    let valid_len = target_h * target_w;
    if valid_len > max_length {
        return Err(Error::Config(format!(
            "resize_siglip2_pos_embed valid_len {valid_len} > max_length {max_length}"
        )));
    }

    let src_hw = src_h * src_w;
    let mut chw = vec![0.0f32; embed_dim * src_hw];
    for pos in 0..src_hw {
        let row = &pos_embed_hwc[pos * embed_dim..(pos + 1) * embed_dim];
        for c in 0..embed_dim {
            chw[c * src_hw + pos] = row[c];
        }
    }

    let resized_chw =
        resize_chw_bilinear_antialias(&chw, embed_dim, src_h, src_w, target_h, target_w);

    let mut out = vec![0.0f32; max_length * embed_dim];
    for pos in 0..valid_len {
        let dst = &mut out[pos * embed_dim..(pos + 1) * embed_dim];
        for c in 0..embed_dim {
            dst[c] = resized_chw[c * valid_len + pos];
        }
    }
    if valid_len > 0 && valid_len < max_length {
        let first = out[..embed_dim].to_vec();
        for pos in valid_len..max_length {
            out[pos * embed_dim..(pos + 1) * embed_dim].copy_from_slice(&first);
        }
    }
    Ok(out)
}

/// Record `SigLIP2-SO400M-NaFlex` vision encoder + `LightProjector` (`vision_aligner`) onto
/// `strassen::author::Net`.
///
/// Inputs:
/// - `pixel_values`: `[1, seq_len, patch_input_dim]`
/// - `pos_embed`: `[1, seq_len, vit_cfg.hidden_size]` (already resized via [`resize_siglip2_pos_embed`])
///
/// Output: `[1, seq_len, aligner_cfg.n_embed]`.
pub fn record_siglip2_vision_graph(
    vit_cfg: &Siglip2Config,
    aligner_cfg: &LightProjectorConfig,
    seq_len: usize,
    valid_len: usize,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let valid_len = valid_len.min(seq_len).max(1);
    let patch_dim = vit_cfg.patch_input_dim();
    let d = vit_cfg.hidden_size;
    let num_heads = vit_cfg.num_attention_heads;
    let head_dim = vit_cfg.head_dim();
    let inter = vit_cfg.intermediate_size;
    let eps = vit_cfg.layer_norm_eps;

    let descs = [
        (
            "pixel_values",
            TensorDesc::contiguous(vec![1, seq_len, patch_dim], dtype),
        ),
        (
            "pos_embed",
            TensorDesc::contiguous(vec![1, seq_len, d], dtype),
        ),
    ];

    Net::record(&descs, resolver, |net, ins| {
        let vm = net.sub("vision_model");
        let patch_emb = vm
            .sub("embeddings")
            .linear_bias("patch_embedding", ins[0], d)?;
        let mut hidden = vm.add(patch_emb, ins[1])?;

        let attn_params = AttentionParams {
            heads: num_heads,
            kv_heads: num_heads,
            head_dim,
            mask: AttentionMask::Dense,
            scale: None,
        };

        let enc = vm.sub("encoder");
        for i in 0..vit_cfg.num_hidden_layers {
            hidden = enc.block(i, "layers", |blk| {
                let xn1 = blk.layer_norm("layer_norm1", hidden, eps, true)?;
                let attn = blk.sub("self_attn");
                let q = attn.reshape(
                    attn.linear_bias("q_proj", xn1, d)?,
                    vec![1, seq_len, num_heads, head_dim],
                )?;
                let k_full = attn.reshape(
                    attn.linear_bias("k_proj", xn1, d)?,
                    vec![1, seq_len, num_heads, head_dim],
                )?;
                let v_full = attn.reshape(
                    attn.linear_bias("v_proj", xn1, d)?,
                    vec![1, seq_len, num_heads, head_dim],
                )?;
                let k = if valid_len < seq_len {
                    attn.slice(k_full, 1, 0, valid_len)?
                } else {
                    k_full
                };
                let v = if valid_len < seq_len {
                    attn.slice(v_full, 1, 0, valid_len)?
                } else {
                    v_full
                };
                let attn_out = attn.attention(q, k, v, attn_params.clone())?;
                let flat = attn.reshape(attn_out, vec![1, seq_len, d])?;
                let attn_delta = attn.linear_bias("out_proj", flat, d)?;
                let h = blk.add(hidden, attn_delta)?;

                let xn2 = blk.layer_norm("layer_norm2", h, eps, true)?;
                let mlp = blk.sub("mlp");
                let up = mlp.linear_bias("fc1", xn2, inter)?;
                let act = mlp.gelu(up)?;
                let mlp_delta = mlp.linear_bias("fc2", act, d)?;
                blk.add(h, mlp_delta)
            })?;
        }

        let normed = vm.layer_norm("post_layernorm", hidden, eps, true)?;

        // LightProjector (`vision_aligner.layers.{0, 2, ...}` with exact `gelu_erf`).
        let aligner = net.sub("vision_aligner").sub("layers");
        let mut proj = aligner.linear_bias("0", normed, aligner_cfg.n_embed)?;
        for depth_idx in 1..aligner_cfg.depth {
            let act = aligner.gelu_erf(proj)?;
            proj = aligner.linear_bias(&format!("{}", depth_idx * 2), act, aligner_cfg.n_embed)?;
        }
        Ok(proj)
    })
}
