//! Qwen3-VL ViT vision tower (`model.visual.*`) authored cleanly on `strassen::author::Net`:
//! 2D SplitHalf RoPE, 27 ViT blocks (`gelu_tanh`), 3 DeepStack mergers (`layers 8, 16, 24`,
//! post-shuffle `LayerNorm(4608)` + exact `gelu_erf`), and final `merger` (pre-shuffle
//! `LayerNorm(1152)` + exact `gelu_erf`).
//!
//! One single forward definition ([`vision_forward`]) drives manifest derivation, shape
//! validation, residency planning, and live CPU/CUDA execution via `CudaExecBackend`.

use strassen::DType;
use strassen::author::{AuthorError, AuthorResult, Net, Value, WeightResolver};
use strassen::exec::{AttentionMask, AttentionParams, OpGraph, TensorDesc};
use strassen::{Error, Result};
use strassen_media::image::RgbImage;

use crate::config::HiDreamO1VisionConfig;

/// Preprocessed vision-tower patch batch for one or more condition images.
#[derive(Debug, Clone)]
pub struct VisionInputs {
    /// Flattened patch vectors `[N_total, C * T_p * P * P]` in `[-1, 1]` FP32, arranged in
    /// Qwen3-VL spatial merge order (`(grid_t, h/m, w/m, m, m, C, T_p, P, P)`).
    pub pixel_values: Vec<f32>,
    /// Per-image pre-merge patch grids `(grid_t, grid_h, grid_w)`.
    pub grid_thw: Vec<(usize, usize, usize)>,
    /// Per-image post-merge grids `(grid_t, grid_h / merge, grid_w / merge)` for `build_sequence`.
    pub merged_grids: Vec<(usize, usize, usize)>,
    /// Total number of pre-merge patch tokens (`sum(t * h * w)`).
    pub total_patches: usize,
}

/// Output bytes of the vision stage: final merged tokens (`pooler_bytes`) and per-DeepStack
/// intermediate merged features (`deepstack_bytes`, injected after decoder layers `0, 1, 2`).
#[derive(Debug, Clone)]
pub struct VisionOutputBytes {
    /// `[n_merged, out_hidden_size]` BF16 raw bytes replacing `<|image_pad|>` in prefix.
    pub pooler_bytes: Vec<u8>,
    /// `Vec<[n_merged, out_hidden_size]>` BF16 raw bytes (3 entries canonically).
    pub deepstack_bytes: Vec<Vec<u8>>,
    /// Number of merged visual tokens (`total_patches / merge^2`).
    pub n_merged: usize,
}

/// Preprocess condition RGB images into Qwen3-VL patch vectors (`Qwen2VLImageProcessor`).
///
/// Each image's `(width, height)` must be positive multiples of `patch_size * spatial_merge_size`
/// (`32` canonically). Single images are duplicated across `temporal_patch_size` (`2`) frames.
pub fn preprocess_condition_images(
    images: &[RgbImage],
    cfg: &HiDreamO1VisionConfig,
) -> Result<VisionInputs> {
    let p = cfg.patch_size;
    let t_p = cfg.temporal_patch_size;
    let m = cfg.spatial_merge_size;
    let step = p * m;
    let patch_dim = cfg.patch_in_features();

    let mut pixel_values = Vec::new();
    let mut grid_thw = Vec::with_capacity(images.len());
    let mut merged_grids = Vec::with_capacity(images.len());
    let mut total_patches = 0usize;

    for (idx, img) in images.iter().enumerate() {
        if img.width == 0
            || img.height == 0
            || !img.width.is_multiple_of(step)
            || !img.height.is_multiple_of(step)
        {
            return Err(Error::Config(format!(
                "condition image #{idx} ({}x{}) must be non-zero multiples of {step}",
                img.width, img.height
            )));
        }
        let grid_t = 1usize;
        let grid_h = img.height / p;
        let grid_w = img.width / p;
        let hm = grid_h / m;
        let wm = grid_w / m;
        let n_img = grid_t * grid_h * grid_w;
        pixel_values.reserve(n_img * patch_dim);

        // Emit in exact HF Qwen3-VL order:
        // (grid_t, hm, wm, mh, mw, C, T_p, ph, pw).
        for bh in 0..hm {
            for bw in 0..wm {
                for mh in 0..m {
                    for mw in 0..m {
                        let py0 = (bh * m + mh) * p;
                        let px0 = (bw * m + mw) * p;
                        for c in 0..cfg.in_channels {
                            for _ti in 0..t_p {
                                for dy in 0..p {
                                    let y = py0 + dy;
                                    for dx in 0..p {
                                        let x = px0 + dx;
                                        let byte = img.data[(y * img.width + x) * 3 + c];
                                        pixel_values.push((f32::from(byte) / 255.0 - 0.5) / 0.5);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        grid_thw.push((grid_t, grid_h, grid_w));
        merged_grids.push((grid_t, hm, wm));
        total_patches += n_img;
    }

    Ok(VisionInputs {
        pixel_values,
        grid_thw,
        merged_grids,
        total_patches,
    })
}

/// Bilinearly interpolate `[side * side, D]` learned vision positional embeddings into exact
/// Qwen3-VL merge-ordered `[N_total, D]` FP32 vectors (`fast_pos_embed_interpolate`).
pub fn fast_pos_embed_interpolate(
    pos_embed: &[f32],
    num_grid_per_side: usize,
    hidden_size: usize,
    merge_size: usize,
    grid_thw: &[(usize, usize, usize)],
) -> Result<Vec<f32>> {
    let expected = num_grid_per_side * num_grid_per_side * hidden_size;
    if pos_embed.len() != expected {
        return Err(Error::Config(format!(
            "fast_pos_embed_interpolate: pos_embed len {} != expected {expected}",
            pos_embed.len()
        )));
    }
    let total_patches: usize = grid_thw.iter().map(|&(t, h, w)| t * h * w).sum();
    let mut out = vec![0.0_f32; total_patches * hidden_size];
    let mut dst_tok = 0usize;
    let max_idx = num_grid_per_side.saturating_sub(1);

    let linspace = |n: usize| -> Vec<f64> {
        if n <= 1 {
            vec![0.0; n]
        } else {
            let step = (max_idx as f64) / ((n - 1) as f64);
            (0..n).map(|i| (i as f64) * step).collect()
        }
    };

    for &(t, h, w) in grid_thw {
        if !h.is_multiple_of(merge_size) || !w.is_multiple_of(merge_size) {
            return Err(Error::Config(format!(
                "fast_pos_embed_interpolate: grid ({h}, {w}) not divisible by merge_size {merge_size}"
            )));
        }
        let h_idxs = linspace(h);
        let w_idxs = linspace(w);
        let hm = h / merge_size;
        let wm = w / merge_size;

        // First compute interpolated grid in (h, w, D), then emit in merge order for each t.
        let mut grid_emb = vec![0.0_f32; h * w * hidden_size];
        for (r, &h_idx) in h_idxs.iter().enumerate().take(h) {
            let hf = h_idx.floor() as usize;
            let hc = (hf + 1).min(max_idx);
            let dh = (h_idx - (hf as f64)) as f32;
            let one_m_dh = 1.0 - dh;
            for (c, &w_idx) in w_idxs.iter().enumerate().take(w) {
                let wf = w_idx.floor() as usize;
                let wc = (wf + 1).min(max_idx);
                let dw = (w_idx - (wf as f64)) as f32;
                let one_m_dw = 1.0 - dw;

                let w00 = one_m_dh * one_m_dw;
                let w01 = one_m_dh * dw;
                let w10 = dh * one_m_dw;
                let w11 = dh * dw;

                let p00 = (hf * num_grid_per_side + wf) * hidden_size;
                let p01 = (hf * num_grid_per_side + wc) * hidden_size;
                let p10 = (hc * num_grid_per_side + wf) * hidden_size;
                let p11 = (hc * num_grid_per_side + wc) * hidden_size;
                let dst = (r * w + c) * hidden_size;
                for d in 0..hidden_size {
                    grid_emb[dst + d] = w00 * pos_embed[p00 + d]
                        + w01 * pos_embed[p01 + d]
                        + w10 * pos_embed[p10 + d]
                        + w11 * pos_embed[p11 + d];
                }
            }
        }

        for _ti in 0..t {
            for bh in 0..hm {
                for bw in 0..wm {
                    for mh in 0..merge_size {
                        for mw in 0..merge_size {
                            let r = bh * merge_size + mh;
                            let c = bw * merge_size + mw;
                            let src = (r * w + c) * hidden_size;
                            let dst = dst_tok * hidden_size;
                            out[dst..dst + hidden_size]
                                .copy_from_slice(&grid_emb[src..src + hidden_size]);
                            dst_tok += 1;
                        }
                    }
                }
            }
        }
    }

    Ok(out)
}

/// Build 2D vision RoPE `(cos, sin)` FP32 tables of shape `[N_total, head_dim / 2]` for
/// `RopeLayout::SplitHalf` (`Qwen3VLVisionModel.rot_pos_emb`).
pub fn build_vision_2d_rope_cos_sin(
    cfg: &HiDreamO1VisionConfig,
    grid_thw: &[(usize, usize, usize)],
) -> (Vec<f32>, Vec<f32>) {
    let head_dim = cfg.head_dim();
    let half = head_dim / 2; // 36 canonically (18 row + 18 col)
    let axis_freqs = half / 2; // 18
    let inv: Vec<f64> = (0..axis_freqs)
        .map(|i| 1.0 / cfg.rope_theta.powf((2 * i) as f64 / (half as f64)))
        .collect();

    let total_patches: usize = grid_thw.iter().map(|&(t, h, w)| t * h * w).sum();
    let mut cos_out = Vec::with_capacity(total_patches * half);
    let mut sin_out = Vec::with_capacity(total_patches * half);
    let m = cfg.spatial_merge_size;

    for &(t, h, w) in grid_thw {
        let hm = h / m;
        let wm = w / m;
        for _ti in 0..t {
            for bh in 0..hm {
                for bw in 0..wm {
                    for mh in 0..m {
                        for mw in 0..m {
                            let row = (bh * m + mh) as f64;
                            let col = (bw * m + mw) as f64;
                            for &f in &inv {
                                let a = row * f;
                                cos_out.push(a.cos() as f32);
                                sin_out.push(a.sin() as f32);
                            }
                            for &f in &inv {
                                let a = col * f;
                                cos_out.push(a.cos() as f32);
                                sin_out.push(a.sin() as f32);
                            }
                        }
                    }
                }
            }
        }
    }
    (cos_out, sin_out)
}

// ============================================================================
// Pure Qwen3-VL ViT Forward on `strassen::author::Net`
// ============================================================================

/// One Qwen3-VL ViT block (`model.visual.blocks.{i}.*`, 12 tensors).
fn vision_block_forward<'p>(
    blk: &Net<'p>,
    x: Value<'p>,
    cos: Value<'p>,
    sin: Value<'p>,
    img_spans: &[(usize, usize)],
    cfg: &HiDreamO1VisionConfig,
) -> AuthorResult<Value<'p>> {
    let total = blk.shape(x)?[0];
    let d = cfg.hidden_size;
    let h = cfg.num_heads;
    let hd = cfg.head_dim();
    let ff = cfg.intermediate_size;
    let eps = cfg.layer_norm_eps;
    let theta = cfg.rope_theta as f32;

    let n1 = blk.layer_norm("norm1", x, eps, true)?;
    let attn = blk.sub("attn");
    let qkv = attn.linear_bias("qkv", n1, 3 * d)?;
    let q = attn.reshape(attn.slice(qkv, 1, 0, d)?, [1, total, h, hd])?;
    let k = attn.reshape(attn.slice(qkv, 1, d, d)?, [1, total, h, hd])?;
    let v = attn.reshape(attn.slice(qkv, 1, 2 * d, d)?, [1, total, h, hd])?;

    let q = attn.rope(q, cos, sin, false, theta)?;
    let k = attn.rope(k, cos, sin, false, theta)?;

    let params = AttentionParams {
        heads: h,
        kv_heads: h,
        head_dim: hd,
        mask: AttentionMask::Dense,
        scale: None,
    };
    let attn_out = if img_spans.len() == 1 {
        attn.attention(q, k, v, params)?
    } else {
        let mut outs = Vec::with_capacity(img_spans.len());
        for &(start, len) in img_spans {
            let qs = attn.slice(q, 1, start, len)?;
            let ks = attn.slice(k, 1, start, len)?;
            let vs = attn.slice(v, 1, start, len)?;
            outs.push(attn.attention(qs, ks, vs, params.clone())?);
        }
        attn.concat(&outs, 1)?
    };

    let attn_flat = attn.reshape(attn_out, [total, d])?;
    let proj_out = attn.linear_bias("proj", attn_flat, d)?;
    let x = blk.add(x, proj_out)?;

    let n2 = blk.layer_norm("norm2", x, eps, true)?;
    let mlp = blk.sub("mlp");
    let h1 = mlp.linear_bias("linear_fc1", n2, ff)?;
    let act = mlp.gelu(h1)?;
    let mlp_out = mlp.linear_bias("linear_fc2", act, d)?;
    blk.add(x, mlp_out)
}

/// Qwen3-VL spatial patch merger (`model.visual.merger` or `deepstack_merger_list.{0..2}`):
/// merges `[N, D_v]` into `[N / merge^2, out_hidden_size]` using exact `gelu_erf`.
fn vision_patch_merger_forward<'p>(
    m: &Net<'p>,
    x: Value<'p>,
    cfg: &HiDreamO1VisionConfig,
    use_postshuffle_norm: bool,
) -> AuthorResult<Value<'p>> {
    let shape = m.shape(x)?;
    let n = shape[0];
    let d_v = shape[1];
    let merged_dim = cfg.merged_hidden_size();
    let merge_sq = merged_dim / d_v;
    if !n.is_multiple_of(merge_sq) {
        return Err(AuthorError::InvalidShape {
            op: "vision_patch_merger".to_owned(),
            detail: format!("token count {n} not divisible by merge^2 ({merge_sq})"),
        });
    }
    let n_merged = n / merge_sq;

    let h = if use_postshuffle_norm {
        let reshaped = m.reshape(x, [n_merged, merged_dim])?;
        m.layer_norm("norm", reshaped, cfg.layer_norm_eps, true)?
    } else {
        let normed = m.layer_norm("norm", x, cfg.layer_norm_eps, true)?;
        m.reshape(normed, [n_merged, merged_dim])?
    };
    let h1 = m.linear_bias("linear_fc1", h, merged_dim)?;
    let act = m.gelu_erf(h1)?;
    m.linear_bias("linear_fc2", act, cfg.out_hidden_size)
}

/// Complete Qwen3-VL ViT vision tower forward (`model.visual.*`).
///
/// Returns `[pooler_output, deepstack_0, deepstack_1, ...]` where every output has shape
/// `[total_patches / merge^2, out_hidden_size]`.
pub fn vision_forward<'p>(
    net: &Net<'p>,
    patches: Value<'p>,
    pos_embed_interp: Value<'p>,
    cos: Value<'p>,
    sin: Value<'p>,
    img_spans: &[(usize, usize)],
    cfg: &HiDreamO1VisionConfig,
) -> AuthorResult<Vec<Value<'p>>> {
    let vis = net.sub("model.visual");
    let pe = vis
        .sub("patch_embed")
        .linear_bias("proj", patches, cfg.hidden_size)?;
    let mut x = vis.add(pe, pos_embed_interp)?;

    let mut deepstack_outs = Vec::with_capacity(cfg.deepstack_visual_indexes.len());
    for layer_idx in 0..cfg.depth {
        x = vis.block(layer_idx, "blocks", |blk| {
            vision_block_forward(blk, x, cos, sin, img_spans, cfg)
        })?;
        if let Some(ds_pos) = cfg
            .deepstack_visual_indexes
            .iter()
            .position(|&idx| idx == layer_idx)
        {
            let ds = vision_patch_merger_forward(
                &vis.sub(format!("deepstack_merger_list.{ds_pos}")),
                x,
                cfg,
                true,
            )?;
            deepstack_outs.push(ds);
        }
    }

    let pooler = vision_patch_merger_forward(&vis.sub("merger"), x, cfg, false)?;
    let mut outputs = Vec::with_capacity(1 + deepstack_outs.len());
    outputs.push(pooler);
    outputs.extend(deepstack_outs);
    Ok(outputs)
}

/// Record [`vision_forward`] into an immutable [`OpGraph`].
///
/// Input order: `[patches, pos_embed_interp, cos, sin]`.
/// Output order: `[pooler_output, deepstack_0, ...]`.
pub fn record_vision_graph(
    cfg: &HiDreamO1VisionConfig,
    grid_thw: &[(usize, usize, usize)],
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let mut img_spans = Vec::with_capacity(grid_thw.len());
    let mut total_patches = 0usize;
    for &(t, h, w) in grid_thw {
        let len = t * h * w;
        img_spans.push((total_patches, len));
        total_patches += len;
    }
    if total_patches == 0 {
        return Err(AuthorError::InvalidShape {
            op: "record_vision_graph".to_owned(),
            detail: "grid_thw must contain at least one patch".to_owned(),
        });
    }

    let descs = [
        (
            "patches",
            TensorDesc::contiguous(vec![total_patches, cfg.patch_in_features()], dtype),
        ),
        (
            "pos_embed_interp",
            TensorDesc::contiguous(vec![total_patches, cfg.hidden_size], dtype),
        ),
        (
            "cos",
            TensorDesc::contiguous(vec![total_patches, cfg.head_dim() / 2], DType::F32),
        ),
        (
            "sin",
            TensorDesc::contiguous(vec![total_patches, cfg.head_dim() / 2], DType::F32),
        ),
    ];
    Net::record_multi(&descs, resolver, |net, ins| {
        vision_forward(net, ins[0], ins[1], ins[2], ins[3], &img_spans, cfg)
    })
}
