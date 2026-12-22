//! Pure, stateless [`Net`] encoder & decoder for Qwen-Image VAEs (`cr-436` Phase 2):
//! 238-tensor `AutoencoderKLQwenImage21` (16× RGBA, residual `AvgDown3D` / `DupUp3D`, 4D convs —
//! `qwen-image-2`) and 194-tensor lone-frame `AutoencoderKLQwenImage` (8× RGB, flat encoder,
//! causal 5D `Conv3d` — `krea-2` / `anima` / `qwen-image`). Zero weight structs, zero `StepCtx`.

#![forbid(unsafe_code)]

use strassen::Layout;
use strassen::author::{AuthorError, AuthorResult, Net, Value};
use strassen::exec::{AttentionMask, AttentionParams, ExecError, PlanError};
use strassen::prelude::{DType, HostTensor, Request, Tensor};
use strassen_media::tiling::{
    TileGrid2d, accumulate_tile_nchw_f32, extract_tile_nchw_f32, feather_weights_2d,
    normalize_accumulated_nchw_f32,
};

use crate::vae::qwen_image::QwenImage21VaeConfig;

/// Canonical configuration for stateless [`Net`] Qwen-Image VAE encode / decode graphs.
pub type QwenImageVaeConfig = QwenImage21VaeConfig;

/// Encode NCHW `[N, in_channels, H, W]` pixels in `[-1, 1]` into raw Gaussian posterior moments
/// `[N, 2 * z_dim, H / scale, W / scale]` (`[mean, logvar]`).
pub fn qwen_image_vae_encode_moments<'g>(
    net: &Net<'g>,
    rgb: Value<'g>,
    cfg: &QwenImageVaeConfig,
) -> AuthorResult<Value<'g>> {
    validate_cfg(net, rgb, cfg, "qwen_image_vae_encode")?;
    let [_, in_c, h, w] = shape_nchw(net, rgb, "qwen_image_vae_encode")?;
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
    let enc = net.sub("encoder");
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
    lone_conv(net, "quant_conv", cur, two_z, 1, 0, c2d)
}

/// Encode NCHW `[N, in_channels, H, W]` pixels in `[-1, 1]` into per-channel normalized posterior
/// mode latents `(mean - latents_mean) / latents_std` (`[N, z_dim, H / scale, W / scale]`).
pub fn qwen_image_vae_encode<'g>(
    net: &Net<'g>,
    rgb: Value<'g>,
    cfg: &QwenImageVaeConfig,
) -> AuthorResult<Value<'g>> {
    let moments = qwen_image_vae_encode_moments(net, rgb, cfg)?;
    let mean = net.slice(moments, 1, 0, cfg.z_dim)?;
    affine_channels(net, mean, &cfg.latents_mean, &cfg.latents_std, true)
}

/// Decode denormalized NCHW `[N, z_dim, H_lat, W_lat]` latents directly into `[N, out_channels, H, W]`.
pub fn qwen_image_vae_decode_raw<'g>(
    net: &Net<'g>,
    latent: Value<'g>,
    cfg: &QwenImageVaeConfig,
) -> AuthorResult<Value<'g>> {
    validate_cfg(net, latent, cfg, "qwen_image_vae_decode")?;
    let [_, z_c, h_lat, w_lat] = shape_nchw(net, latent, "qwen_image_vae_decode")?;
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
    let pq = lone_conv(net, "post_quant_conv", latent, cfg.z_dim, 1, 0, c2d)?;
    let dec = net.sub("decoder");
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
                let up2x = upsample_nearest_2x(stage, h_s)?;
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
    net: &Net<'g>,
    latent: Value<'g>,
    cfg: &QwenImageVaeConfig,
) -> AuthorResult<Value<'g>> {
    validate_cfg(net, latent, cfg, "qwen_image_vae_decode")?;
    let denorm = affine_channels(net, latent, &cfg.latents_mean, &cfg.latents_std, false)?;
    qwen_image_vae_decode_raw(net, denorm, cfg)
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

/// Encode planar NCHW `[1, in_channels, H, W]` BF16 pixels through `vae_slot` on [`Request<'r>`]
/// into packed DiT tokens `[1, (H/scale)*(W/scale), z_dim]` BF16, staying 100% on-device on
/// full-frame fits and falling back automatically to feathered [`TileGrid2d`] spatial tiling on
/// tight VRAM caps (`#5398`).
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

    let full_dev = req.import(pixels_nchw.clone()).await?;
    let full_try = req
        .compute(&full_dev, |ops, px| {
            let z = qwen_image_vae_encode(&ops.slot(vae_slot)?, px, cfg)?;
            let bhwc = ops.permute(z, &[0, 2, 3, 1])?;
            ops.reshape(bhwc, [1, h_lat * w_lat, z_dim])
        })
        .await;
    match full_try {
        Ok(packed) => return Ok(packed),
        Err(err) if is_oom_or_infeasible(&err) => {}
        Err(err) => return Err(err),
    }

    // Tight-VRAM tiled fallback (`TileGrid2d` aligned to `scale`, halving on OOM).
    let src_f32 = pixels_nchw.to_f32()?;
    let min_tile = (scale * 16).min(h).min(w).max(scale);
    let mut tile_px = (512usize / scale * scale).max(min_tile);
    let mut ov_px = (64usize / scale * scale).min(tile_px / 2);
    loop {
        let grid = TileGrid2d::new(h, w, tile_px, tile_px, ov_px, ov_px).map_err(|e| {
            AuthorError::InvalidShape {
                op: "qwen_image_vae_encode_tiled".into(),
                detail: e.to_string(),
            }
        })?;
        let mut acc = vec![0.0_f32; z_dim * h_lat * w_lat];
        let mut weight_sum = vec![0.0_f32; h_lat * w_lat];
        let mut tiled_oom = false;
        for &rect in grid.tiles() {
            let tile_f32 = extract_tile_nchw_f32(&src_f32, cfg.in_channels, h, w, rect);
            let tile_ht = HostTensor::from_f32_as(
                &tile_f32,
                [1, cfg.in_channels, rect.height, rect.width],
                DType::Bf16,
            )?
            .with_layout(Layout::Nchw);
            let tile_dev = req.import(tile_ht).await?;
            let tile_res = req
                .compute(&tile_dev, |ops, px| {
                    qwen_image_vae_encode(&ops.slot(vae_slot)?, px, cfg)
                })
                .await;
            let z_dev = match tile_res {
                Ok(t) => t,
                Err(err) if is_oom_or_infeasible(&err) => {
                    tiled_oom = true;
                    break;
                }
                Err(err) => return Err(err),
            };
            let z_f32 = req.readback(&z_dev).await?.to_f32()?;
            let out_rect = strassen_media::tiling::TileRect2d {
                y: rect.y / scale,
                x: rect.x / scale,
                height: rect.height / scale,
                width: rect.width / scale,
            };
            let feather = feather_weights_2d(
                out_rect,
                h_lat,
                w_lat,
                grid.overlap_y / scale,
                grid.overlap_x / scale,
            );
            accumulate_tile_nchw_f32(
                &mut acc,
                &mut weight_sum,
                &z_f32,
                z_dim,
                h_lat,
                w_lat,
                out_rect,
                &feather,
            );
        }
        if !tiled_oom {
            normalize_accumulated_nchw_f32(&mut acc, &weight_sum, z_dim, h_lat, w_lat);
            let mut packed_f32 = vec![0.0_f32; h_lat * w_lat * z_dim];
            for y in 0..h_lat {
                for x in 0..w_lat {
                    let tok = y * w_lat + x;
                    for c in 0..z_dim {
                        packed_f32[tok * z_dim + c] = acc[c * h_lat * w_lat + tok];
                    }
                }
            }
            let ht = HostTensor::from_f32_as(&packed_f32, [1, h_lat * w_lat, z_dim], DType::Bf16)?;
            return req.import(ht).await;
        }
        let next = ((tile_px / 2) / scale * scale).max(min_tile);
        if next >= tile_px {
            return Err(AuthorError::Exec(ExecError::OutOfMemory {
                location: "qwen_image_vae_encode_tiled".into(),
                requested_bytes: 0,
                available_bytes: 0,
            }));
        }
        tile_px = next;
        ov_px = (ov_px.min(tile_px / 2) / scale) * scale;
    }
}

/// Decode packed DiT latents `[1, (height/scale)*(width/scale), z_dim]` (F32 or BF16) through
/// `vae_slot` on [`Request<'r>`] into planar NCHW `[1, out_channels, height, width]` pixels,
/// keeping latents 100% on-device when full-frame fits and falling back automatically to feathered
/// [`TileGrid2d`] spatial tiling on tight VRAM caps (`#5398`).
pub async fn qwen_image_vae_decode_packed_on_request<'r>(
    req: &mut Request<'r>,
    vae_slot: &str,
    packed_latent: &Tensor<'r>,
    width: u32,
    height: u32,
    cfg: &QwenImageVaeConfig,
) -> AuthorResult<HostTensor> {
    let scale = cfg.spatial_scale_factor() as usize;
    let (h, w) = (height as usize, width as usize);
    if h == 0 || w == 0 || !h.is_multiple_of(scale) || !w.is_multiple_of(scale) {
        return Err(AuthorError::InvalidShape {
            op: "qwen_image_vae_decode_packed_on_request".into(),
            detail: format!("dims {width}x{height} must be non-zero multiples of {scale}"),
        });
    }
    let (h_lat, w_lat, z_dim, out_c) = (h / scale, w / scale, cfg.z_dim, cfg.out_channels);

    let full_try = req
        .compute(packed_latent, |ops, lat| {
            let bf16 = if ops.dtype(lat)? == DType::Bf16 {
                lat
            } else {
                ops.cast(lat, DType::Bf16)?
            };
            let nchw = ops.permute(ops.reshape(bf16, [1, h_lat, w_lat, z_dim])?, &[0, 3, 1, 2])?;
            qwen_image_vae_decode(&ops.slot(vae_slot)?, nchw, cfg)
        })
        .await;
    match full_try {
        Ok(pixels_dev) => return req.readback(&pixels_dev).await,
        Err(err) if is_oom_or_infeasible(&err) => {}
        Err(err) => return Err(err),
    }

    // Tight-VRAM tiled fallback (`TileGrid2d` in latent space, halving down to 16 latents on OOM).
    let packed_f32 = req.readback(packed_latent).await?.to_f32()?;
    let mut lat_nchw = vec![0.0_f32; z_dim * h_lat * w_lat];
    for y in 0..h_lat {
        for x in 0..w_lat {
            let tok = y * w_lat + x;
            for c in 0..z_dim {
                lat_nchw[c * h_lat * w_lat + tok] = packed_f32[tok * z_dim + c];
            }
        }
    }
    let min_tile = 16usize.min(h_lat).min(w_lat).max(1);
    let mut tile_lat = 64usize.min(h_lat.max(w_lat)).max(min_tile);
    let mut ov_lat = 8usize.min(tile_lat / 2);
    loop {
        let grid =
            TileGrid2d::new(h_lat, w_lat, tile_lat, tile_lat, ov_lat, ov_lat).map_err(|e| {
                AuthorError::InvalidShape {
                    op: "qwen_image_vae_decode_tiled".into(),
                    detail: e.to_string(),
                }
            })?;
        let mut acc = vec![0.0_f32; out_c * h * w];
        let mut weight_sum = vec![0.0_f32; h * w];
        let mut tiled_oom = false;
        for &rect in grid.tiles() {
            let tile_f32 = extract_tile_nchw_f32(&lat_nchw, z_dim, h_lat, w_lat, rect);
            let tile_ht = HostTensor::from_f32_as(
                &tile_f32,
                [1, z_dim, rect.height, rect.width],
                DType::Bf16,
            )?
            .with_layout(Layout::Nchw);
            let tile_dev = req.import(tile_ht).await?;
            let tile_res = req
                .compute(&tile_dev, |ops, z| {
                    qwen_image_vae_decode(&ops.slot(vae_slot)?, z, cfg)
                })
                .await;
            let px_dev = match tile_res {
                Ok(t) => t,
                Err(err) if is_oom_or_infeasible(&err) => {
                    tiled_oom = true;
                    break;
                }
                Err(err) => return Err(err),
            };
            let px_f32 = req.readback(&px_dev).await?.to_f32()?;
            let out_rect = rect.scale(scale);
            let feather = feather_weights_2d(
                out_rect,
                h,
                w,
                grid.overlap_y * scale,
                grid.overlap_x * scale,
            );
            accumulate_tile_nchw_f32(
                &mut acc,
                &mut weight_sum,
                &px_f32,
                out_c,
                h,
                w,
                out_rect,
                &feather,
            );
        }
        if !tiled_oom {
            normalize_accumulated_nchw_f32(&mut acc, &weight_sum, out_c, h, w);
            return HostTensor::from_f32(&acc, [1, out_c, h, w])
                .map(|ht| ht.with_layout(Layout::Nchw));
        }
        let next = (tile_lat / 2).max(min_tile);
        if next >= tile_lat {
            return Err(AuthorError::Exec(ExecError::OutOfMemory {
                location: "qwen_image_vae_decode_tiled".into(),
                requested_bytes: 0,
                available_bytes: 0,
            }));
        }
        tile_lat = next;
        ov_lat = ov_lat.min(tile_lat / 2);
    }
}

fn validate_cfg<'g>(
    net: &Net<'g>,
    x: Value<'g>,
    cfg: &QwenImageVaeConfig,
    op: &str,
) -> AuthorResult<()> {
    cfg.validate().map_err(AuthorError::Strassen)?;
    cfg.validate_dtype(net.dtype(x)?)
        .map_err(AuthorError::Strassen)?;
    if cfg.patch_size.is_some_and(|p| p > 1) {
        return Err(AuthorError::InvalidOp {
            op: op.to_owned(),
            detail: format!("unsupported patch_size={:?}", cfg.patch_size),
        });
    }
    Ok(())
}

fn shape_nchw<'g>(net: &Net<'g>, x: Value<'g>, op: &str) -> AuthorResult<[usize; 4]> {
    let desc = net.desc(x)?;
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
    net: &Net<'g>,
    name: &str,
    x: Value<'g>,
    images: bool,
    eps: f32,
) -> AuthorResult<Value<'g>> {
    let [_, c, _, _] = shape_nchw(net, x, "channel_rms_norm")?;
    let nhwc = net.permute(x, &[0, 2, 3, 1])?;
    let key = format!("{name}.gamma");
    let normed = if images {
        net.rms_norm_with_weight(name, &key, &[c, 1, 1], nhwc, eps)?
    } else {
        net.rms_norm_with_weight(name, &key, &[c, 1, 1, 1], nhwc, eps)?
    };
    net.permute(normed, &[0, 3, 1, 2])
}

fn lone_conv<'g>(
    net: &Net<'g>,
    name: &str,
    x: Value<'g>,
    oc: usize,
    k: usize,
    pad: usize,
    c2d: bool,
) -> AuthorResult<Value<'g>> {
    if c2d {
        return net.conv2d(name, x, oc, [k, k], [1, 1], [pad, pad]);
    }
    let [n, ic, h, w] = shape_nchw(net, x, name)?;
    let mut x5 = net.reshape(x, [n, ic, 1, h, w])?;
    if k > 1 {
        let mut frames = vec![net.scale(x5, 0.0)?; k - 1];
        frames.push(x5);
        x5 = net.concat(&frames, 2)?;
    }
    let y5 = net.conv3d(name, x5, oc, [k, k, k], [1, 1, 1], [0, pad, pad])?;
    net.reshape(y5, [n, oc, h, w])
}

fn resnet<'g>(
    net: &Net<'g>,
    x: Value<'g>,
    ic: usize,
    oc: usize,
    cfg: &QwenImageVaeConfig,
) -> AuthorResult<Value<'g>> {
    let (eps, c2d) = (cfg.norm_eps, cfg.conv_weights_2d);
    let h = lone_conv(
        net,
        "conv1",
        net.silu(rms_norm_c(net, "norm1", x, false, eps)?)?,
        oc,
        3,
        1,
        c2d,
    )?;
    let h = lone_conv(
        net,
        "conv2",
        net.silu(rms_norm_c(net, "norm2", h, false, eps)?)?,
        oc,
        3,
        1,
        c2d,
    )?;
    let skip = if ic != oc {
        lone_conv(net, "conv_shortcut", x, oc, 1, 0, c2d)?
    } else {
        x
    };
    net.add(h, skip)
}

fn mid_block<'g>(
    net: &Net<'g>,
    x: Value<'g>,
    c: usize,
    cfg: &QwenImageVaeConfig,
) -> AuthorResult<Value<'g>> {
    net.block_named("mid_block", |mid| {
        let h0 = resnet(&mid.sub("resnets.0"), x, c, c, cfg)?;
        let ha = mid_attn(&mid.sub("attentions.0"), h0, c, cfg.norm_eps)?;
        resnet(&mid.sub("resnets.1"), ha, c, c, cfg)
    })
}

fn mid_attn<'g>(net: &Net<'g>, x: Value<'g>, c: usize, eps: f32) -> AuthorResult<Value<'g>> {
    let [n, _, h, w] = shape_nchw(net, x, "mid_attention")?;
    let seq = h * w;
    let qkv = net.conv2d(
        "to_qkv",
        rms_norm_c(net, "norm", x, true, eps)?,
        3 * c,
        [1, 1],
        [1, 1],
        [0, 0],
    )?;
    let flat = net.permute(net.reshape(qkv, [n, 3 * c, seq])?, &[0, 2, 1])?;
    let q = net.reshape(net.slice(flat, 2, 0, c)?, [n, seq, 1, c])?;
    let k = net.reshape(net.slice(flat, 2, c, c)?, [n, seq, 1, c])?;
    let v = net.reshape(net.slice(flat, 2, 2 * c, c)?, [n, seq, 1, c])?;
    let params = AttentionParams {
        heads: 1,
        kv_heads: 1,
        head_dim: c,
        mask: AttentionMask::Dense,
        scale: None,
    };
    let attn = net.attention(q, k, v, params)?;
    let ao = net.reshape(
        net.permute(net.reshape(attn, [n, seq, c])?, &[0, 2, 1])?,
        [n, c, h, w],
    )?;
    net.add(x, net.conv2d("proj", ao, c, [1, 1], [1, 1], [0, 0])?)
}

fn upsample_nearest_2x<'g>(net: &Net<'g>, x: Value<'g>) -> AuthorResult<Value<'g>> {
    let [n, c, h, w] = shape_nchw(net, x, "upsample_nearest_2x")?;
    let xw = net.reshape(x, [n, c, h, w, 1])?;
    let xh = net.reshape(net.concat(&[xw, xw], 4)?, [n, c, h, 1, w * 2])?;
    net.reshape(net.concat(&[xh, xh], 3)?, [n, c, h * 2, w * 2])
}

/// Exact lone-frame `QwenImage21AvgDown3D` shortcut matching `qwen_image.rs`.
fn avg_down_3d<'g>(
    net: &Net<'g>,
    x: Value<'g>,
    ic: usize,
    oc: usize,
    ft: usize,
    fs: usize,
) -> AuthorResult<Value<'g>> {
    if ic == oc && ft == 1 && fs == 1 {
        return Ok(x);
    }
    let [n, _, h, w] = shape_nchw(net, x, "avg_down_3d")?;
    let (oh, ow, group_size) = (h / fs, w / fs, (ic * ft * fs * fs) / oc);
    let x5 = net.reshape(x, [n, ic, 1, h, w])?;
    let padded = if ft > 1 {
        let mut frames = vec![net.scale(x5, 0.0)?; ft - 1];
        frames.push(x5);
        net.concat(&frames, 2)?
    } else {
        x5
    };
    let folded = net.permute(
        net.reshape(padded, [n, ic * ft, oh, fs, ow, fs])?,
        &[0, 1, 3, 5, 2, 4],
    )?;
    let grouped = net.reshape(folded, [n, oc, group_size, oh, ow])?;
    let mut acc = net.slice(grouped, 2, 0, 1)?;
    for g in 1..group_size {
        acc = net.add(acc, net.slice(grouped, 2, g, 1)?)?;
    }
    net.reshape(net.scale(acc, 1.0 / (group_size as f32))?, [n, oc, oh, ow])
}

/// Exact lone-frame `QwenImage21DupUp3D` shortcut matching `qwen_image.rs`.
fn dup_up_3d<'g>(
    net: &Net<'g>,
    x: Value<'g>,
    ic: usize,
    oc: usize,
    ft: usize,
    fs: usize,
) -> AuthorResult<Value<'g>> {
    if ic == oc && fs == 2 {
        return upsample_nearest_2x(net, x);
    }
    let [n, _, h, w] = shape_nchw(net, x, "dup_up_3d")?;
    let repeats = (oc * ft * fs * fs) / ic;
    let exp = net.reshape(x, [n, ic, 1, h, w])?;
    let rep = net.concat(&vec![exp; repeats], 2)?;
    let last_t = net.slice(net.reshape(rep, [n, oc, ft, fs * fs, h, w])?, 2, ft - 1, 1)?;
    let sp = net.permute(
        net.reshape(last_t, [n, oc, fs, fs, h, w])?,
        &[0, 1, 4, 2, 5, 3],
    )?;
    net.reshape(sp, [n, oc, h * fs, w * fs])
}

fn affine_channels<'g>(
    net: &Net<'g>,
    x: Value<'g>,
    mean: &[f32],
    std: &[f32],
    norm: bool,
) -> AuthorResult<Value<'g>> {
    let [_, c, _, _] = shape_nchw(net, x, "affine_channels")?;
    if mean.iter().all(|&m| m.abs() <= 1e-9) && std.iter().all(|&s| (s - 1.0).abs() <= 1e-9) {
        return Ok(x);
    }
    let ch0 = net.slice(x, 1, 0, 1)?;
    let ones_1 = net.two_sigmoid(net.scale(ch0, 0.0)?)?;
    let mut parts = Vec::with_capacity(c);
    for idx in 0..c {
        let mut ch = if idx == 0 {
            ch0
        } else {
            net.slice(x, 1, idx, 1)?
        };
        let (m, s) = (mean[idx], std[idx]);
        if norm {
            if m.abs() > 1e-9 {
                ch = net.add(ch, net.scale(ones_1, -m)?)?;
            }
            if (s - 1.0).abs() > 1e-9 {
                ch = net.scale(ch, 1.0 / s)?;
            }
        } else {
            if (s - 1.0).abs() > 1e-9 {
                ch = net.scale(ch, s)?;
            }
            if m.abs() > 1e-9 {
                ch = net.add(ch, net.scale(ones_1, m)?)?;
            }
        }
        parts.push(ch);
    }
    net.concat(&parts, 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vae::qwen_image::{QWEN2_VAE_RMS_NORM_EPS, QwenImage21Vae, QwenImageVaeVariant};
    use strassen::DType;
    use strassen::author::MemoryWeightResolver;
    use strassen::exec::{
        ExecTarget, HardwareBudget, TensorDesc, bind_cuda_plan, compile_plan_ladder_prepared,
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
            let enc = Net::record(&[("rgb", rgb)], &r, |n, xs| {
                qwen_image_vae_encode(n, xs[0], cfg)
            })
            .unwrap();
            check(&enc, &[1, cfg.z_dim, hp / s, wp / s]);
            let lat = TensorDesc::new(
                vec![1, cfg.z_dim, hp / s, wp / s],
                DType::Bf16,
                Layout::Nchw,
            );
            let dec = Net::record(&[("latent", lat)], &r, |n, xs| {
                qwen_image_vae_decode(n, xs[0], cfg)
            })
            .unwrap();
            check(&dec, &[1, cfg.out_channels, hp, wp]);
        }
    }
}
