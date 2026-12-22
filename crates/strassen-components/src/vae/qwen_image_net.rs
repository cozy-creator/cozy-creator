//! Pure, stateless [`Ops`] encoder & decoder for Qwen-Image VAEs (`cr-436` Phase 2):
//! 238-tensor `AutoencoderKLQwenImage21` (16× RGBA, residual `AvgDown3D` / `DupUp3D`, 4D convs —
//! `qwen-image-2`) and 194-tensor lone-frame `AutoencoderKLQwenImage` (8× RGB, flat encoder,
//! causal 5D `Conv3d` — `krea-2` / `anima` / `qwen-image`). Zero weight structs, zero `StepCtx`.

#![forbid(unsafe_code)]

use strassen::exec::{ExecError, PlanError};
use strassen::prelude::*;

use crate::vae::qwen_image::QwenImage21VaeConfig;

/// Canonical configuration for stateless [`Ops`] Qwen-Image VAE encode / decode graphs.
pub type QwenImageVaeConfig = QwenImage21VaeConfig;

/// Mount a Qwen-Image VAE component into `store`, converting dense F32 tensors (such as
/// `madebyollin/texture-fix-vae`) to BF16 once at session load so CUDA runs native cuDNN BF16
/// Conv2d at half VRAM while leaving already-BF16 VAE checkpoints zero-copy.
pub fn mount_qwen_image_vae_bf16(
    store: &strassen::author::CheckpointWeightStore,
    slot: &str,
    ck: std::sync::Arc<tensorfs::store::Checkpoint>,
    component: &str,
) -> AuthorResult<()> {
    store.mount_checkpoint(slot, std::sync::Arc::clone(&ck), component)?;
    let comp = ck
        .component(component)
        .map_err(|e| AuthorError::InvalidOp {
            op: "mount_qwen_image_vae_bf16".into(),
            detail: e.to_string(),
        })?;
    let comp_prefix = format!("{component}.");
    for t in &comp.tensors {
        if matches!(t.body, tensorfs::format::Body::Data(_))
            && t.dtype == tensorfs::format::Dtype::F32
        {
            let raw = ck
                .read(component, &t.key)
                .map_err(|e| AuthorError::InvalidOp {
                    op: format!("mount_qwen_image_vae_bf16({})", t.key),
                    detail: e.to_string(),
                })?;
            let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
            let mut bf16 = Vec::with_capacity(raw.len() / 2);
            for chunk in raw.chunks_exact(4) {
                let bits = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                let b16 = if (bits & 0x7fff_ffff) > 0x7f80_0000 {
                    ((bits >> 16) as u16) | 0x0040
                } else {
                    let lsb = (bits >> 16) & 1;
                    ((bits.wrapping_add(0x7fff).wrapping_add(lsb)) >> 16) as u16
                };
                bf16.extend_from_slice(&b16.to_le_bytes());
            }
            if let Some(stripped) = t.key.strip_prefix(&comp_prefix) {
                store.insert_bytes(
                    slot,
                    stripped,
                    shape.clone(),
                    strassen::exec::WeightEncoding::Bf16,
                    bf16.clone(),
                )?;
            }
            store.insert_bytes(
                slot,
                &t.key,
                shape,
                strassen::exec::WeightEncoding::Bf16,
                bf16,
            )?;
        }
    }
    Ok(())
}

/// Encode NCHW `[N, in_channels, H, W]` pixels in `[-1, 1]` into raw Gaussian posterior moments
/// `[N, 2 * z_dim, H / scale, W / scale]` (`[mean, logvar]`).
pub fn qwen_image_vae_encode_moments<'g>(
    ops: &Ops<'g>,
    rgb: Value<'g>,
    cfg: &QwenImageVaeConfig,
) -> AuthorResult<Value<'g>> {
    validate_cfg(ops, rgb, cfg, "qwen_image_vae_encode")?;
    let [_, in_c, h, w] = shape_nchw(ops, rgb, "qwen_image_vae_encode")?;
    let scale = cfg.spatial_scale_factor() as usize;
    if in_c != cfg.in_channels
        || h == 0
        || w == 0
        || !h.is_multiple_of(scale)
        || !w.is_multiple_of(scale)
    {
        return Err(AuthorError::InvalidShape {
            op: "qwen_image_vae_encode".to_owned(),
            detail: format!(
                "expected [N, {}, H, W] multiples of {scale}, got C={in_c}, {h}x{w}",
                cfg.in_channels
            ),
        });
    }

    let dims = cfg.encoder_dims();
    let (first_c, last_c, two_z, c2d) = (
        dims[0],
        *dims.last().unwrap(),
        cfg.z_dim * 2,
        cfg.conv_weights_2d,
    );
    let enc = ops.sub("encoder");
    let mut cur = lone_conv(&enc, "conv_in", rgb, first_c, 3, 1, c2d)?;
    let mut flat_idx = 0usize;
    for (i, pair) in dims.windows(2).enumerate() {
        let (in_d, out_d, down) = (pair[0], pair[1], i + 1 < cfg.dim_mult.len());
        let temp_down = down && cfg.temperal_downsample[i];
        if cfg.is_residual {
            cur = enc.block(i, "down_blocks", |stage| {
                let (stage_in, mut h_s, mut r_in) = (cur, cur, in_d);
                for r in 0..cfg.num_res_blocks {
                    h_s = resnet(&stage.sub(format!("resnets.{r}")), h_s, r_in, out_d, cfg)?;
                    r_in = out_d;
                }
                if down {
                    let padded = stage.pad_2d(h_s, 1, 1)?;
                    h_s = stage.sub("downsampler.resample").conv2d(
                        "1",
                        padded,
                        out_d,
                        [3, 3],
                        [2, 2],
                        [0, 0],
                    )?;
                }
                let (ft, fs) = (if temp_down { 2 } else { 1 }, if down { 2 } else { 1 });
                stage.add(h_s, avg_down_3d(stage, stage_in, in_d, out_d, ft, fs)?)
            })?;
        } else {
            let mut r_in = in_d;
            for _ in 0..cfg.num_res_blocks {
                cur = enc.block(flat_idx, "down_blocks", |b| {
                    resnet(b, cur, r_in, out_d, cfg)
                })?;
                flat_idx += 1;
                r_in = out_d;
            }
            if down {
                cur = enc.block(flat_idx, "down_blocks", |b| {
                    let padded = b.pad_2d(cur, 1, 1)?;
                    b.sub("resample")
                        .conv2d("1", padded, out_d, [3, 3], [2, 2], [0, 0])
                })?;
                flat_idx += 1;
            }
        }
    }

    cur = mid_block(&enc, cur, last_c, cfg)?;
    cur = enc.silu(rms_norm_c(&enc, "norm_out", cur, false, cfg.norm_eps)?)?;
    cur = lone_conv(&enc, "conv_out", cur, two_z, 3, 1, c2d)?;
    lone_conv(ops, "quant_conv", cur, two_z, 1, 0, c2d)
}

/// Encode NCHW `[N, in_channels, H, W]` pixels in `[-1, 1]` into per-channel normalized posterior
/// mode latents `(mean - latents_mean) / latents_std` (`[N, z_dim, H / scale, W / scale]`).
pub fn qwen_image_vae_encode<'g>(
    ops: &Ops<'g>,
    rgb: Value<'g>,
    cfg: &QwenImageVaeConfig,
) -> AuthorResult<Value<'g>> {
    let moments = qwen_image_vae_encode_moments(ops, rgb, cfg)?;
    let mean = ops.slice(moments, 1, 0, cfg.z_dim)?;
    affine_channels(ops, mean, &cfg.latents_mean, &cfg.latents_std, true)
}

/// Decode denormalized NCHW `[N, z_dim, H_lat, W_lat]` latents directly into `[N, out_channels, H, W]`.
pub fn qwen_image_vae_decode_raw<'g>(
    ops: &Ops<'g>,
    latent: Value<'g>,
    cfg: &QwenImageVaeConfig,
) -> AuthorResult<Value<'g>> {
    validate_cfg(ops, latent, cfg, "qwen_image_vae_decode")?;
    let [_, z_c, h_lat, w_lat] = shape_nchw(ops, latent, "qwen_image_vae_decode")?;
    if z_c != cfg.z_dim || h_lat == 0 || w_lat == 0 {
        return Err(AuthorError::InvalidShape {
            op: "qwen_image_vae_decode".to_owned(),
            detail: format!(
                "expected [N, {}, H>0, W>0], got C={z_c}, {h_lat}x{w_lat}",
                cfg.z_dim
            ),
        });
    }

    let dims = cfg.decoder_dims();
    let (top_c, c2d, temp_up) = (dims[0], cfg.conv_weights_2d, cfg.temperal_upsample());
    let pq = lone_conv(ops, "post_quant_conv", latent, cfg.z_dim, 1, 0, c2d)?;
    let dec = ops.sub("decoder");
    let mut cur = lone_conv(&dec, "conv_in", pq, top_c, 3, 1, c2d)?;
    cur = mid_block(&dec, cur, top_c, cfg)?;

    for (i, pair) in dims.windows(2).enumerate() {
        let in_d = if i > 0 && !cfg.is_residual {
            pair[0] / 2
        } else {
            pair[0]
        };
        let (out_d, up) = (pair[1], i + 1 < cfg.dim_mult.len());
        let ft = if up && temp_up[i] { 2 } else { 1 };
        cur = dec.block(i, "up_blocks", |stage| {
            let (stage_in, mut h_s, mut r_in) = (cur, cur, in_d);
            for r in 0..=cfg.num_res_blocks {
                h_s = resnet(&stage.sub(format!("resnets.{r}")), h_s, r_in, out_d, cfg)?;
                r_in = out_d;
            }
            if up {
                let up2x = stage.upsample_nearest_2x(h_s)?;
                if cfg.is_residual {
                    h_s = stage.sub("upsampler.resample").conv2d(
                        "1",
                        up2x,
                        out_d,
                        [3, 3],
                        [1, 1],
                        [1, 1],
                    )?;
                    h_s = stage.add(h_s, dup_up_3d(stage, stage_in, in_d, out_d, ft, 2)?)?;
                } else {
                    h_s = stage.sub("upsamplers.0.resample").conv2d(
                        "1",
                        up2x,
                        out_d / 2,
                        [3, 3],
                        [1, 1],
                        [1, 1],
                    )?;
                }
            }
            Ok(h_s)
        })?;
    }

    cur = dec.silu(rms_norm_c(&dec, "norm_out", cur, false, cfg.norm_eps)?)?;
    lone_conv(&dec, "conv_out", cur, cfg.out_channels, 3, 1, c2d)
}

/// Denormalize normalized NCHW `[N, z_dim, H_lat, W_lat]` latents (`z * latents_std + latents_mean`)
/// and decode into `[N, out_channels, H, W]` pixels.
pub fn qwen_image_vae_decode<'g>(
    ops: &Ops<'g>,
    latent: Value<'g>,
    cfg: &QwenImageVaeConfig,
) -> AuthorResult<Value<'g>> {
    validate_cfg(ops, latent, cfg, "qwen_image_vae_decode")?;
    let [_, z_c, h_lat, w_lat] = shape_nchw(ops, latent, "qwen_image_vae_decode")?;
    if z_c != cfg.z_dim || h_lat == 0 || w_lat == 0 {
        return Err(AuthorError::InvalidShape {
            op: "qwen_image_vae_decode".to_owned(),
            detail: format!(
                "expected [N, {}, H>0, W>0], got C={z_c}, {h_lat}x{w_lat}",
                cfg.z_dim
            ),
        });
    }
    if cfg.latents_mean.len() != cfg.z_dim || cfg.latents_std.len() != cfg.z_dim {
        return Err(AuthorError::InvalidShape {
            op: "qwen_image_vae_decode".to_owned(),
            detail: format!(
                "latents_mean ({}) and latents_std ({}) must match z_dim ({})",
                cfg.latents_mean.len(),
                cfg.latents_std.len(),
                cfg.z_dim
            ),
        });
    }
    let denorm = affine_channels(ops, latent, &cfg.latents_mean, &cfg.latents_std, false)?;
    qwen_image_vae_decode_raw(ops, denorm, cfg)
}

fn is_oom_or_infeasible(err: &AuthorError) -> bool {
    matches!(
        err,
        AuthorError::Exec(ExecError::OutOfMemory { .. } | ExecError::LadderExhausted { .. })
            | AuthorError::Plan(
                PlanError::InfeasibleFloor { .. } | PlanError::SearchExhausted { .. }
            )
    )
}

fn build_2d_tile_plan(
    name: &'static str,
    src_h: usize,
    src_w: usize,
    tile_h: usize,
    tile_w: usize,
    overlap_h: usize,
    overlap_w: usize,
    scale_num: usize,
    scale_den: usize,
) -> TilePlan {
    let starts = |total: usize, tile: usize, ov: usize| -> Vec<(usize, usize)> {
        if tile >= total {
            return vec![(0, total)];
        }
        let stride = tile.saturating_sub(ov).max(1);
        let mut out = Vec::new();
        let mut s = 0usize;
        loop {
            if s + tile >= total {
                let last_s = total.saturating_sub(tile);
                if out.last().is_none_or(|&(ps, _)| ps != last_s) {
                    out.push((last_s, tile));
                }
                break;
            }
            out.push((s, tile));
            s += stride;
        }
        out
    };
    let ys = starts(src_h, tile_h, overlap_h);
    let xs = starts(src_w, tile_w, overlap_w);
    let mut tiles = Vec::with_capacity(ys.len() * xs.len());
    for &(y, th) in &ys {
        for &(x, tw) in &xs {
            let src = Region::rect_2d(y, x, th, tw);
            let dst = Region::rect_2d(
                y * scale_num / scale_den,
                x * scale_num / scale_den,
                th * scale_num / scale_den,
                tw * scale_num / scale_den,
            );
            tiles.push(Tile::new(src, dst, Window::Ramp));
        }
    }
    TilePlan::new(name, tiles, Accum::F32)
}

fn apply_channel_affine_2op<'g>(
    ops: &Ops<'g>,
    x: Value<'g>,
    scale_t: Value<'g>,
    bias_t: Value<'g>,
    out_dtype: DType,
) -> AuthorResult<Value<'g>> {
    let shape = ops.shape(x)?;
    let xf = if ops.dtype(x)? == DType::F32 {
        x
    } else {
        ops.cast(x, DType::F32)?
    };
    let s_exp = ops.expand(scale_t, &shape)?;
    let b_exp = ops.expand(bias_t, &shape)?;
    let out = ops.add(ops.mul(xf, s_exp)?, b_exp)?;
    if out_dtype == DType::F32 {
        Ok(out)
    } else {
        ops.cast(out, out_dtype)
    }
}

/// Encode planar NCHW `[1, in_channels, H, W]` BF16 pixels through `vae_slot` on [`Request<'r>`]
/// into packed DiT tokens `[1, (H/scale)*(W/scale), z_dim]` BF16.
///
/// Runs full-frame on device first (`0 B` readback, fast 2-op channel affine) and automatically
/// falls back to device-resident feathered 2D [`Request::tile_map`] (`Accum::F32`) under tight
/// VRAM caps.
pub async fn qwen_image_vae_encode_packed_on_request<'r>(
    req: &mut Request<'r>,
    vae_slot: &str,
    pixels_nchw: &HostTensor,
    cfg: &QwenImageVaeConfig,
) -> AuthorResult<Tensor<'r>> {
    let shape = pixels_nchw.shape();
    if shape.len() != 4 || shape[0] != 1 || shape[1] != cfg.in_channels {
        return Err(AuthorError::InvalidShape {
            op: "qwen_image_vae_encode_packed_on_request".into(),
            detail: format!("expected [1, {}, H, W], got {shape:?}", cfg.in_channels),
        });
    }
    let (h, w) = (shape[2], shape[3]);
    let scale = cfg.spatial_scale_factor() as usize;
    if h == 0 || w == 0 || !h.is_multiple_of(scale) || !w.is_multiple_of(scale) {
        return Err(AuthorError::InvalidShape {
            op: "qwen_image_vae_encode_packed_on_request".into(),
            detail: format!("dims {w}x{h} must be non-zero multiples of {scale}"),
        });
    }
    let (h_lat, w_lat, z_dim) = (h / scale, w / scale, cfg.z_dim);

    // Precompute affine `(mean - m) / s = mean * (1/s) + (-m/s)` once on host as [1, z_dim, 1, 1] F32.
    let inv_std: Vec<f32> = cfg.latents_std.iter().map(|&s| 1.0 / s).collect();
    let neg_mean_inv_std: Vec<f32> = cfg
        .latents_mean
        .iter()
        .zip(&inv_std)
        .map(|(&m, &is)| -m * is)
        .collect();
    let scale_t = req
        .import(HostTensor::from_f32(&inv_std, [1, z_dim, 1, 1])?.with_layout(Layout::Nchw))
        .await?;
    let bias_t = req
        .import(
            HostTensor::from_f32(&neg_mean_inv_std, [1, z_dim, 1, 1])?.with_layout(Layout::Nchw),
        )
        .await?;
    let full_dev = req.import(pixels_nchw.clone()).await?;

    let full_try = req
        .compute(&(&full_dev, &scale_t, &bias_t), |ops, (px, sc, bi)| {
            let moments = qwen_image_vae_encode_moments(&ops.slot(vae_slot)?, px, cfg)?;
            let mean = ops.slice(moments, 1, 0, z_dim)?;
            let norm = apply_channel_affine_2op(ops, mean, sc, bi, DType::Bf16)?;
            let bhwc = ops.permute(norm, &[0, 2, 3, 1])?;
            ops.reshape(bhwc, [1, h_lat * w_lat, z_dim])
        })
        .await;
    match full_try {
        Ok(packed) => return Ok(packed),
        Err(err) if is_oom_or_infeasible(&err) => {}
        Err(err) => return Err(err),
    }

    // Tight-VRAM device-resident tiled fallback via `req.tile_map` (`Accum::F32`), halving on OOM.
    let min_tile = (scale * 16).min(h).min(w).max(scale);
    let mut tile_px = (512usize / scale * scale).max(min_tile);
    loop {
        let ov_px = (64usize / scale * scale).min(tile_px / 2);
        let plan = build_2d_tile_plan(
            "qwen_vae_encode_2d",
            h,
            w,
            tile_px.min(h),
            tile_px.min(w),
            ov_px,
            ov_px,
            1,
            scale,
        );
        let tiled_res = req
            .tile_map(&full_dev, &plan, |ops, tile_px_v| {
                let moments = qwen_image_vae_encode_moments(&ops.slot(vae_slot)?, tile_px_v, cfg)?;
                ops.slice(moments, 1, 0, z_dim)
            })
            .await;
        match tiled_res {
            Ok(mean_nchw) => {
                return req
                    .compute(&(&mean_nchw, &scale_t, &bias_t), |ops, (m, sc, bi)| {
                        let norm = apply_channel_affine_2op(ops, m, sc, bi, DType::Bf16)?;
                        let bhwc = ops.permute(norm, &[0, 2, 3, 1])?;
                        ops.reshape(bhwc, [1, h_lat * w_lat, z_dim])
                    })
                    .await;
            }
            Err(err) if is_oom_or_infeasible(&err) && tile_px > min_tile => {
                tile_px = ((tile_px / 2) / scale * scale).max(min_tile);
            }
            Err(err) => return Err(err),
        }
    }
}

/// Decode packed DiT latents `[1, (out_h/scale)*(out_w/scale), z_dim]` (F32 or BF16) through
/// `vae_slot` on [`Request<'r>`] into NCHW `[1, out_channels, out_h, out_w]` pixels (`HostTensor`).
///
/// Denormalizes on device in 2 ops (`z * std + mean`), decodes full-frame on device first, and
/// automatically falls back to device-resident feathered 2D [`Request::tile_map`] (`Accum::F32`)
/// under tight VRAM caps.
pub async fn qwen_image_vae_decode_packed_on_request<'r>(
    req: &mut Request<'r>,
    vae_slot: &str,
    packed_latent: &Tensor<'r>,
    out_w: u32,
    out_h: u32,
    cfg: &QwenImageVaeConfig,
) -> AuthorResult<HostTensor> {
    let scale = cfg.spatial_scale_factor() as usize;
    let (h, w) = (out_h as usize, out_w as usize);
    if h == 0 || w == 0 || !h.is_multiple_of(scale) || !w.is_multiple_of(scale) {
        return Err(AuthorError::InvalidShape {
            op: "qwen_image_vae_decode_packed_on_request".into(),
            detail: format!("output dims {w}x{h} must be non-zero multiples of {scale}"),
        });
    }
    let (h_lat, w_lat, z_dim) = (h / scale, w / scale, cfg.z_dim);

    let std_t = req
        .import(HostTensor::from_f32(&cfg.latents_std, [1, z_dim, 1, 1])?.with_layout(Layout::Nchw))
        .await?;
    let mean_t = req
        .import(
            HostTensor::from_f32(&cfg.latents_mean, [1, z_dim, 1, 1])?.with_layout(Layout::Nchw),
        )
        .await?;

    // Unpack + denormalize on device into NCHW [1, z_dim, h_lat, w_lat] BF16.
    let denorm_nchw = req
        .compute(&(packed_latent, &std_t, &mean_t), |ops, (lat, st, mn)| {
            let bhwc = ops.reshape(lat, [1, h_lat, w_lat, z_dim])?;
            let nchw = ops.permute(bhwc, &[0, 3, 1, 2])?;
            apply_channel_affine_2op(ops, nchw, st, mn, DType::Bf16)
        })
        .await?;

    let full_try = req
        .compute(&denorm_nchw, |ops, z| {
            qwen_image_vae_decode_raw(&ops.slot(vae_slot)?, z, cfg)
        })
        .await;
    match full_try {
        Ok(decoded_dev) => return req.readback(&decoded_dev).await,
        Err(err) if is_oom_or_infeasible(&err) => {}
        Err(err) => return Err(err),
    }

    // Tight-VRAM device-resident tiled fallback via `req.tile_map` (`Accum::F32`), halving on OOM.
    let min_tile_lat = 16usize.min(h_lat).min(w_lat).max(4);
    let mut tile_lat = (512usize / scale).max(min_tile_lat);
    loop {
        let ov_lat = (64usize / scale).max(4).min(tile_lat / 2);
        let plan = build_2d_tile_plan(
            "qwen_vae_decode_2d",
            h_lat,
            w_lat,
            tile_lat.min(h_lat),
            tile_lat.min(w_lat),
            ov_lat,
            ov_lat,
            scale,
            1,
        );
        let tiled_res = req
            .tile_map(&denorm_nchw, &plan, |ops, tile_z| {
                qwen_image_vae_decode_raw(&ops.slot(vae_slot)?, tile_z, cfg)
            })
            .await;
        match tiled_res {
            Ok(decoded_dev) => return req.readback(&decoded_dev).await,
            Err(err) if is_oom_or_infeasible(&err) && tile_lat > min_tile_lat => {
                tile_lat = (tile_lat / 2).max(min_tile_lat);
            }
            Err(err) => return Err(err),
        }
    }
}

fn validate_cfg<'g>(
    ops: &Ops<'g>,
    x: Value<'g>,
    cfg: &QwenImageVaeConfig,
    op: &str,
) -> AuthorResult<()> {
    cfg.validate().map_err(AuthorError::Strassen)?;
    cfg.validate_dtype(ops.dtype(x)?)
        .map_err(AuthorError::Strassen)?;
    if cfg.patch_size.is_some_and(|p| p > 1) {
        return Err(AuthorError::InvalidOp {
            op: op.to_owned(),
            detail: format!("unsupported patch_size={:?}", cfg.patch_size),
        });
    }
    Ok(())
}

fn shape_nchw<'g>(ops: &Ops<'g>, x: Value<'g>, op: &str) -> AuthorResult<[usize; 4]> {
    let desc = ops.desc(x)?;
    if !matches!(desc.layout, Layout::Contiguous | Layout::Nchw) {
        return Err(AuthorError::InvalidShape {
            op: op.to_owned(),
            detail: format!("expected NCHW/Contiguous, got {:?}", desc.layout),
        });
    }
    desc.shape
        .as_slice()
        .try_into()
        .map_err(|_| AuthorError::InvalidShape {
            op: op.to_owned(),
            detail: format!("expected 4D NCHW, got {:?}", desc.shape),
        })
}

fn rms_norm_c<'g>(
    ops: &Ops<'g>,
    name: &str,
    x: Value<'g>,
    images: bool,
    eps: f32,
) -> AuthorResult<Value<'g>> {
    let [_, c, _, _] = shape_nchw(ops, x, "channel_rms_norm")?;
    let nhwc = ops.permute(x, &[0, 2, 3, 1])?;
    let key = format!("{name}.gamma");
    let normed = if images {
        ops.rms_norm_with_weight(name, &key, &[c, 1, 1], nhwc, eps)?
    } else {
        ops.rms_norm_with_weight(name, &key, &[c, 1, 1, 1], nhwc, eps)?
    };
    ops.permute(normed, &[0, 3, 1, 2])
}

fn lone_conv<'g>(
    ops: &Ops<'g>,
    name: &str,
    x: Value<'g>,
    oc: usize,
    k: usize,
    pad: usize,
    c2d: bool,
) -> AuthorResult<Value<'g>> {
    if c2d {
        return ops.conv2d(name, x, oc, [k, k], [1, 1], [pad, pad]);
    }
    let [n, ic, h, w] = shape_nchw(ops, x, name)?;
    let mut x5 = ops.reshape(x, [n, ic, 1, h, w])?;
    if k > 1 {
        let mut frames = vec![ops.scale(x5, 0.0)?; k - 1];
        frames.push(x5);
        x5 = ops.concat(&frames, 2)?;
    }
    let y5 = ops.conv3d(name, x5, oc, [k, k, k], [1, 1, 1], [0, pad, pad])?;
    ops.reshape(y5, [n, oc, h, w])
}

fn resnet<'g>(
    ops: &Ops<'g>,
    x: Value<'g>,
    ic: usize,
    oc: usize,
    cfg: &QwenImageVaeConfig,
) -> AuthorResult<Value<'g>> {
    let (eps, c2d) = (cfg.norm_eps, cfg.conv_weights_2d);
    let h = lone_conv(
        ops,
        "conv1",
        ops.silu(rms_norm_c(ops, "norm1", x, false, eps)?)?,
        oc,
        3,
        1,
        c2d,
    )?;
    let h = lone_conv(
        ops,
        "conv2",
        ops.silu(rms_norm_c(ops, "norm2", h, false, eps)?)?,
        oc,
        3,
        1,
        c2d,
    )?;
    let skip = if ic != oc {
        lone_conv(ops, "conv_shortcut", x, oc, 1, 0, c2d)?
    } else {
        x
    };
    ops.add(h, skip)
}

fn mid_block<'g>(
    ops: &Ops<'g>,
    x: Value<'g>,
    c: usize,
    cfg: &QwenImageVaeConfig,
) -> AuthorResult<Value<'g>> {
    ops.block_named("mid_block", |mid| {
        let h0 = resnet(&mid.sub("resnets.0"), x, c, c, cfg)?;
        let ha = mid_attn(&mid.sub("attentions.0"), h0, c, cfg.norm_eps)?;
        resnet(&mid.sub("resnets.1"), ha, c, c, cfg)
    })
}

fn mid_attn<'g>(ops: &Ops<'g>, x: Value<'g>, c: usize, eps: f32) -> AuthorResult<Value<'g>> {
    let [n, _, h, w] = shape_nchw(ops, x, "mid_attention")?;
    let seq = h * w;
    let qkv = ops.conv2d(
        "to_qkv",
        rms_norm_c(ops, "norm", x, true, eps)?,
        3 * c,
        [1, 1],
        [1, 1],
        [0, 0],
    )?;
    let flat = ops.permute(ops.reshape(qkv, [n, 3 * c, seq])?, &[0, 2, 1])?;
    let q = ops.reshape(ops.slice(flat, 2, 0, c)?, [n, seq, 1, c])?;
    let k = ops.reshape(ops.slice(flat, 2, c, c)?, [n, seq, 1, c])?;
    let v = ops.reshape(ops.slice(flat, 2, 2 * c, c)?, [n, seq, 1, c])?;
    let attn = if c > 256 {
        use strassen::exec::graph::AccumulationMask;
        let scoped = ops.with_precision(
            PrecisionReq::exact_dense().with_accumulation(
                AccumulationMask::F32
                    .union(AccumulationMask::BF16)
                    .union(AccumulationMask::F16),
            ),
        );
        let mut p = Attn::new(1, 1, c);
        p.approx = Approx::MayApproximate {
            protect_layers: false,
            protect_steps: false,
        };
        scoped.attention(q, &[(k, v)], &p)?
    } else {
        ops.attention(q, &[(k, v)], &Attn::new(1, 1, c))?
    };
    let ao = ops.reshape(
        ops.permute(ops.reshape(attn, [n, seq, c])?, &[0, 2, 1])?,
        [n, c, h, w],
    )?;
    ops.add(x, ops.conv2d("proj", ao, c, [1, 1], [1, 1], [0, 0])?)
}

/// Exact lone-frame `QwenImage21AvgDown3D` shortcut matching `qwen_image.rs`.
fn avg_down_3d<'g>(
    ops: &Ops<'g>,
    x: Value<'g>,
    ic: usize,
    oc: usize,
    ft: usize,
    fs: usize,
) -> AuthorResult<Value<'g>> {
    if ic == oc && ft == 1 && fs == 1 {
        return Ok(x);
    }
    let [n, _, h, w] = shape_nchw(ops, x, "avg_down_3d")?;
    let (oh, ow, group_size) = (h / fs, w / fs, (ic * ft * fs * fs) / oc);
    let x5 = ops.reshape(x, [n, ic, 1, h, w])?;
    let padded = if ft > 1 {
        let mut frames = vec![ops.scale(x5, 0.0)?; ft - 1];
        frames.push(x5);
        ops.concat(&frames, 2)?
    } else {
        x5
    };
    let folded = ops.permute(
        ops.reshape(padded, [n, ic * ft, oh, fs, ow, fs])?,
        &[0, 1, 3, 5, 2, 4],
    )?;
    let grouped = ops.reshape(folded, [n, oc, group_size, oh, ow])?;
    let mut acc = ops.slice(grouped, 2, 0, 1)?;
    for g in 1..group_size {
        acc = ops.add(acc, ops.slice(grouped, 2, g, 1)?)?;
    }
    ops.reshape(ops.scale(acc, 1.0 / (group_size as f32))?, [n, oc, oh, ow])
}

/// Exact lone-frame `QwenImage21DupUp3D` shortcut matching `qwen_image.rs`.
fn dup_up_3d<'g>(
    ops: &Ops<'g>,
    x: Value<'g>,
    ic: usize,
    oc: usize,
    ft: usize,
    fs: usize,
) -> AuthorResult<Value<'g>> {
    if ic == oc && fs == 2 {
        return ops.upsample_nearest_2x(x);
    }
    let [n, _, h, w] = shape_nchw(ops, x, "dup_up_3d")?;
    let repeats = (oc * ft * fs * fs) / ic;
    let exp = ops.reshape(x, [n, ic, 1, h, w])?;
    let rep = ops.concat(&vec![exp; repeats], 2)?;
    let last_t = ops.slice(ops.reshape(rep, [n, oc, ft, fs * fs, h, w])?, 2, ft - 1, 1)?;
    let sp = ops.permute(
        ops.reshape(last_t, [n, oc, fs, fs, h, w])?,
        &[0, 1, 4, 2, 5, 3],
    )?;
    ops.reshape(sp, [n, oc, h * fs, w * fs])
}

fn affine_channels<'g>(
    ops: &Ops<'g>,
    x: Value<'g>,
    mean: &[f32],
    std: &[f32],
    norm: bool,
) -> AuthorResult<Value<'g>> {
    let [_, c, _, _] = shape_nchw(ops, x, "affine_channels")?;
    if mean.len() != c || std.len() != c {
        return Err(AuthorError::InvalidShape {
            op: "affine_channels".to_owned(),
            detail: format!(
                "channel stats mismatch: input has {c} channels, mean.len()={}, std.len()={}",
                mean.len(),
                std.len()
            ),
        });
    }
    if mean.iter().any(|v| !v.is_finite()) || std.iter().any(|&v| !v.is_finite() || v == 0.0) {
        return Err(AuthorError::InvalidOp {
            op: "affine_channels".to_owned(),
            detail: "latents_mean must be finite and latents_std must be finite and non-zero"
                .to_owned(),
        });
    }
    if mean.iter().all(|&m| m.abs() <= 1e-9) && std.iter().all(|&s| (s - 1.0).abs() <= 1e-9) {
        return Ok(x);
    }
    let orig_dt = ops.dtype(x)?;
    let xf = if orig_dt == DType::F32 {
        x
    } else {
        ops.cast(x, DType::F32)?
    };
    let ch0 = ops.slice(xf, 1, 0, 1)?;
    let ones_1 = ops.two_sigmoid(ops.scale(ch0, 0.0)?)?;
    let mut parts = Vec::with_capacity(c);
    for idx in 0..c {
        let mut ch = if idx == 0 {
            ch0
        } else {
            ops.slice(xf, 1, idx, 1)?
        };
        let (m, s) = (mean[idx], std[idx]);
        if norm {
            if m.abs() > 1e-9 {
                ch = ops.add(ch, ops.scale(ones_1, -m)?)?;
            }
            if (s - 1.0).abs() > 1e-9 {
                ch = ops.scale(ch, 1.0 / s)?;
            }
        } else {
            if (s - 1.0).abs() > 1e-9 {
                ch = ops.scale(ch, s)?;
            }
            if m.abs() > 1e-9 {
                ch = ops.add(ch, ops.scale(ones_1, m)?)?;
            }
        }
        parts.push(ch);
    }
    let out = ops.concat(&parts, 1)?;
    if orig_dt == DType::F32 {
        Ok(out)
    } else {
        ops.cast(out, orig_dt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vae::qwen_image::{QWEN2_VAE_RMS_NORM_EPS, QwenImage21Vae, QwenImageVaeVariant};
    use strassen::author::MemoryWeightResolver;
    use strassen::exec::{
        ExecTarget, HardwareBudget, bind_cuda_plan, compile_plan_ladder_prepared,
    };

    #[test]
    fn qwen_image_vae_encode_and_decode_bind_cleanly_on_sm120() {
        let budget = HardwareBudget {
            usable_vram_bytes: 1 << 30,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        let check = |g: &strassen::OpGraph, expect: &[usize]| {
            assert_eq!(g.value_desc(g.outputs[0]).unwrap().shape, expect);
            let ladder =
                compile_plan_ladder_prepared(g, ExecTarget::Sm120, &budget, |_, _| Ok(1 << 20))
                    .expect("plans on sm_120");
            for plan in &ladder.plans {
                bind_cuda_plan(g, plan).expect("binds on sm_120");
            }
        };
        let cfg_21 = QwenImageVaeConfig {
            variant: QwenImageVaeVariant::Custom,
            in_channels: 4,
            out_channels: 4,
            z_dim: 4,
            base_dim: 4,
            decoder_base_dim: 4,
            dim_mult: vec![1, 2, 4, 4],
            num_res_blocks: 1,
            temperal_downsample: vec![false, true, true],
            is_residual: true,
            conv_weights_2d: true,
            patch_size: None,
            norm_eps: QWEN2_VAE_RMS_NORM_EPS,
            latents_mean: vec![0.1, -0.2, 0.3, -0.4],
            latents_std: vec![1.5, 2.0, 0.8, 1.2],
        };
        let cfg_rgb = QwenImageVaeConfig {
            in_channels: 3,
            out_channels: 3,
            dim_mult: vec![1, 2, 2],
            temperal_downsample: vec![false, true],
            is_residual: false,
            conv_weights_2d: false,
            latents_mean: vec![0.0; 4],
            latents_std: vec![1.0; 4],
            ..cfg_21.clone()
        };
        for (cfg, hp, wp) in [(&cfg_21, 16usize, 16usize), (&cfg_rgb, 8usize, 8usize)] {
            let mut r = MemoryWeightResolver::new();
            for w in QwenImage21Vae::manifest_for(cfg.clone()).unwrap().weights {
                r.insert_bf16("model", w.key, w.shape.to_vec()).unwrap();
            }
            let s = cfg.spatial_scale_factor() as usize;
            let rgb = TensorDesc::new(vec![1, cfg.in_channels, hp, wp], DType::Bf16, Layout::Nchw);
            let enc = Ops::record(&[("rgb", rgb)], &r, |o, xs| {
                qwen_image_vae_encode(o, xs[0], cfg)
            })
            .unwrap();
            check(&enc, &[1, cfg.z_dim, hp / s, wp / s]);
            let lat = TensorDesc::new(
                vec![1, cfg.z_dim, hp / s, wp / s],
                DType::Bf16,
                Layout::Nchw,
            );
            let dec = Ops::record(&[("latent", lat)], &r, |o, xs| {
                qwen_image_vae_decode(o, xs[0], cfg)
            })
            .unwrap();
            check(&dec, &[1, cfg.out_channels, hp, wp]);
        }
    }

    #[test]
    fn qwen_image_vae_denorm_validates_63_64_65_channel_bounds() {
        let r = MemoryWeightResolver::new();
        let mean_64 = vec![0.25_f32; 64];
        let std_64 = vec![1.5_f32; 64];

        let ok_64 = Ops::record(
            &[(
                "z",
                TensorDesc::new(vec![1, 64, 2, 2], DType::Bf16, Layout::Nchw),
            )],
            &r,
            |o, xs| affine_channels(o, xs[0], &mean_64, &std_64, false),
        );
        assert!(ok_64.is_ok(), "64-channel denorm must succeed");

        for bad_c in [63usize, 65] {
            let err = Ops::record(
                &[(
                    "z",
                    TensorDesc::new(vec![1, bad_c, 2, 2], DType::Bf16, Layout::Nchw),
                )],
                &r,
                |o, xs| affine_channels(o, xs[0], &mean_64, &std_64, false),
            )
            .expect_err("channel mismatch must refuse before indexing");
            assert!(
                matches!(err, AuthorError::InvalidShape { .. }),
                "bad_c={bad_c}: got {err:?}"
            );
        }

        let cfg_64 = QwenImageVaeConfig {
            variant: QwenImageVaeVariant::Custom,
            in_channels: 3,
            out_channels: 3,
            z_dim: 64,
            base_dim: 4,
            decoder_base_dim: 4,
            dim_mult: vec![1, 2],
            num_res_blocks: 1,
            temperal_downsample: vec![false],
            is_residual: false,
            conv_weights_2d: true,
            patch_size: None,
            norm_eps: QWEN2_VAE_RMS_NORM_EPS,
            latents_mean: mean_64,
            latents_std: std_64,
        };
        for bad_c in [63usize, 65] {
            let err = Ops::record(
                &[(
                    "z",
                    TensorDesc::new(vec![1, bad_c, 2, 2], DType::Bf16, Layout::Nchw),
                )],
                &r,
                |o, xs| qwen_image_vae_decode(o, xs[0], &cfg_64),
            )
            .expect_err("qwen_image_vae_decode must reject mismatched z_dim before affine");
            assert!(matches!(err, AuthorError::InvalidShape { .. }));
        }
    }
}
