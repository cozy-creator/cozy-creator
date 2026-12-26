//! Causal 3D CNN Encoder (`MiniMaxH3VideoEncoder3d` + `quant_conv`) on the unified Strassen
//! Developer API (`Ops<'g>` + `Request<'r>`), shared across `minimax-h3`, `minimax-h3-image`,
//! `p-h3-image`, and `orbit` / Regenerate-2K.

use std::time::Instant;

use serde::{Deserialize, Serialize};
use strassen::author::BiasMode;
use strassen::prelude::*;

use strassen_media::tiling::{
    CausalTemporalEncodePlan as TemporalEncodePlan, LatentStats, TileGridPlan, concat_axis_f32,
    round_trip_f16_slice, sample_posterior_f32, slice_axis_f32, stitch_tiles_f32,
};

use crate::video_vae::tiling::{
    CLIP_LENGTH, CONDITION_POSTERIOR_SEED, DEFAULT_LATENT_CHANNELS, H3_VIDEO_LATENTS_MEAN,
    H3_VIDEO_LATENTS_STD, MIN_OVERLAP, TILE_SIZE,
};
use crate::{MinimaxH3Error, Result};

/// Structural configuration for the MiniMax-H3 Causal 3D CNN Encoder (`encoder.*` + `quant_conv.*`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct H3VaeEncoderConfig {
    pub in_channels: usize,
    pub latent_channels: usize,
    pub block_out_channels: Vec<usize>,
    pub layers_per_block: usize,
    pub spatial_downsample_factors: Vec<usize>,
    pub temporal_downsample_factors: Vec<usize>,
    pub norm_num_groups: usize,
    pub norm_eps: f32,
    pub clip_length: usize,
    pub token_drop: usize,
    pub tile_size: usize,
    pub min_overlap: usize,
    pub tile_batch_size: usize,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
}

impl H3VaeEncoderConfig {
    /// Canonical 4-for-1 MiniMax-H3 video/image VAE encoder configuration (118 tensors).
    pub fn canonical() -> Self {
        Self {
            in_channels: 3,
            latent_channels: DEFAULT_LATENT_CHANNELS,
            block_out_channels: vec![128, 256, 256, 512, 512, 1024],
            layers_per_block: 2,
            spatial_downsample_factors: vec![2, 2, 2, 2, 1, 1],
            temporal_downsample_factors: vec![1, 2, 2, 1, 1, 1],
            norm_num_groups: 32,
            norm_eps: 1e-6,
            clip_length: CLIP_LENGTH,
            token_drop: 3,
            tile_size: TILE_SIZE,
            min_overlap: MIN_OVERLAP,
            tile_batch_size: 4,
            latents_mean: H3_VIDEO_LATENTS_MEAN.to_vec(),
            latents_std: H3_VIDEO_LATENTS_STD.to_vec(),
        }
    }

    #[inline]
    pub fn spatial_compression_ratio(&self) -> usize {
        self.spatial_downsample_factors.iter().copied().product()
    }

    #[inline]
    pub fn temporal_compression_ratio(&self) -> usize {
        self.temporal_downsample_factors.iter().copied().product()
    }

    pub fn validate(&self) -> Result<()> {
        if self.in_channels == 0 || self.latent_channels == 0 || self.block_out_channels.is_empty()
            || self.layers_per_block == 0 || self.norm_num_groups == 0
            || self.tile_batch_size == 0 || self.tile_size == 0 || self.clip_length == 0
        {
            return Err(MinimaxH3Error::Config(
                "H3VaeEncoderConfig dimensions, layers, and tiling params must be positive".into(),
            ));
        }
        let n = self.block_out_channels.len();
        if self.spatial_downsample_factors.len() != n || self.temporal_downsample_factors.len() != n {
            return Err(MinimaxH3Error::Config(
                "H3VaeEncoderConfig downsample factor lengths must match block_out_channels".into(),
            ));
        }
        for (i, &ch) in self.block_out_channels.iter().enumerate() {
            if ch == 0 || !ch.is_multiple_of(self.norm_num_groups)
                || self.spatial_downsample_factors[i] == 0
                || self.temporal_downsample_factors[i] == 0
            {
                return Err(MinimaxH3Error::Config(format!(
                    "H3VaeEncoderConfig invalid block {i} channels={ch}"
                )));
            }
        }
        if self.latents_mean.len() != self.latent_channels
            || self.latents_std.len() != self.latent_channels
        {
            return Err(MinimaxH3Error::Config(
                "H3VaeEncoderConfig latents_mean/std lengths must match latent_channels".into(),
            ));
        }
        Ok(())
    }

    pub fn latent_stats(&self) -> Result<LatentStats> {
        LatentStats::new(self.latents_mean.clone(), self.latents_std.clone()).map_err(Into::into)
    }
}

fn causal_reflect_pad3d<'g>(
    ops: &Ops<'g>,
    x: Value<'g>,
    pad_t_left: usize,
    spatial_pad: (usize, usize, usize, usize),
) -> AuthorResult<Value<'g>> {
    let mut h = if pad_t_left > 0 {
        ops.pad(x, &[(0, 0), (0, 0), (pad_t_left, 0), (0, 0), (0, 0)])?
    } else {
        x
    };
    let (pl, pr, pt, pb) = spatial_pad;
    if pl > 0 || pr > 0 {
        let w = ops.shape(h)?[4];
        let mut parts = Vec::with_capacity(3);
        if pl > 0 {
            let idx = if w > 1 { 1 } else { 0 };
            parts.push(ops.slice(h, 4, idx, 1)?);
        }
        parts.push(h);
        if pr > 0 {
            let idx = if w > 1 { w - 2 } else { 0 };
            parts.push(ops.slice(h, 4, idx, 1)?);
        }
        h = ops.concat(&parts, 4)?;
    }
    if pt > 0 || pb > 0 {
        let hh = ops.shape(h)?[3];
        let mut parts = Vec::with_capacity(3);
        if pt > 0 {
            let idx = if hh > 1 { 1 } else { 0 };
            parts.push(ops.slice(h, 3, idx, 1)?);
        }
        parts.push(h);
        if pb > 0 {
            let idx = if hh > 1 { hh - 2 } else { 0 };
            parts.push(ops.slice(h, 3, idx, 1)?);
        }
        h = ops.concat(&parts, 3)?;
    }
    Ok(h)
}

fn time_isolated_gn_silu<'g>(
    ops: &Ops<'g>,
    name: &str,
    x: Value<'g>,
    groups: usize,
    eps: f32,
) -> AuthorResult<Value<'g>> {
    let cur_dt = ops.dtype(x)?;
    let target_dt = match ops.weight_encoding(&format!("{name}.weight")) {
        Ok(strassen::exec::WeightEncoding::F32) => DType::F32,
        Ok(strassen::exec::WeightEncoding::Bf16) => DType::Bf16,
        Ok(strassen::exec::WeightEncoding::F16) => DType::Fp16,
        _ => cur_dt,
    };
    let x_in = if target_dt != cur_dt {
        ops.cast(x, target_dt)?
    } else {
        x
    };
    let sh = ops.shape(x_in)?;
    let (b, c, t, h, w) = (sh[0], sh[1], sh[2], sh[3], sh[4]);
    let btchw = ops.reshape(ops.permute(x_in, &[0, 2, 1, 3, 4])?, [b * t, c, h, w])?;
    let gn = ops.silu(ops.group_norm(name, btchw, groups, eps)?)?;
    ops.permute(ops.reshape(gn, [b, t, c, h, w])?, &[0, 2, 1, 3, 4])
}

/// Invoke `conv3d_grouped` casting `x` to match the weight's native dense float encoding when
/// a checkpoint mixes e.g. `BF16` `conv_in` with `FP16` residual `conv3d` layers.
#[allow(clippy::too_many_arguments)]
fn conv3d_matching_weight<'g>(
    ops: &Ops<'g>,
    name: &str,
    x: Value<'g>,
    out_channels: usize,
    kernel: [usize; 3],
    stride: [usize; 3],
    padding: [usize; 3],
    groups: usize,
    bias: BiasMode,
) -> AuthorResult<Value<'g>> {
    let cur_dt = ops.dtype(x)?;
    let target_dt = match ops.weight_encoding(&format!("{name}.weight")) {
        Ok(strassen::exec::WeightEncoding::F16) => DType::Fp16,
        Ok(strassen::exec::WeightEncoding::Bf16) => DType::Bf16,
        Ok(strassen::exec::WeightEncoding::F32) => DType::F32,
        _ => cur_dt,
    };
    let x_in = if target_dt != cur_dt {
        ops.cast(x, target_dt)?
    } else {
        x
    };
    ops.conv3d_grouped(name, x_in, out_channels, kernel, stride, padding, groups, bias)
}

/// Pure stateless `Ops<'g>` forward pass for one MiniMax-H3 Causal 3D VAE Encoder clip
/// `[B, in_channels, T, H, W] -> [B, 2 * latent_channels, T_out, H/16, W/16]`.
pub fn forward_h3_vae_encoder_clip<'g>(
    ops: &Ops<'g>,
    cfg: &H3VaeEncoderConfig,
    x: Value<'g>,
) -> AuthorResult<Value<'g>> {
    let enc = ops.sub("encoder");
    let first_ch = cfg.block_out_channels[0];
    let last_ch = *cfg.block_out_channels.last().unwrap_or(&first_ch);
    let moments_ch = 2 * cfg.latent_channels;

    let mut h = conv3d_matching_weight(
        &enc,
        "conv_in",
        causal_reflect_pad3d(&enc, x, 2, (1, 1, 1, 1))?,
        first_ch,
        [3, 3, 3],
        [1, 1, 1],
        [0, 0, 0],
        1,
        BiasMode::Required,
    )?;

    for (i, &out_ch) in cfg.block_out_channels.iter().enumerate() {
        let in_ch = if i == 0 { first_ch } else { cfg.block_out_channels[i - 1] };
        let tf = cfg.temporal_downsample_factors[i];
        let sf = cfg.spatial_downsample_factors[i];
        h = enc.block(i, "down_blocks", |blk| {
            let mut cur = h;
            for j in 0..cfg.layers_per_block {
                let r_in = if j == 0 { in_ch } else { out_ch };
                let r = blk.sub(format!("resnets.{j}"));
                let g1 = time_isolated_gn_silu(&r, "norm1", cur, cfg.norm_num_groups, cfg.norm_eps)?;
                let c1 = conv3d_matching_weight(
                    &r,
                    "conv1",
                    causal_reflect_pad3d(&r, g1, 2, (1, 1, 1, 1))?,
                    out_ch,
                    [3, 3, 3],
                    [1, 1, 1],
                    [0, 0, 0],
                    1,
                    BiasMode::Required,
                )?;
                let g2 = time_isolated_gn_silu(&r, "norm2", c1, cfg.norm_num_groups, cfg.norm_eps)?;
                let c2 = conv3d_matching_weight(
                    &r,
                    "conv2",
                    causal_reflect_pad3d(&r, g2, 2, (1, 1, 1, 1))?,
                    out_ch,
                    [3, 3, 3],
                    [1, 1, 1],
                    [0, 0, 0],
                    1,
                    BiasMode::Required,
                )?;
                let res = if r_in != out_ch {
                    conv3d_matching_weight(
                        &r,
                        "conv_shortcut",
                        cur,
                        out_ch,
                        [1, 1, 1],
                        [1, 1, 1],
                        [0, 0, 0],
                        1,
                        BiasMode::Required,
                    )?
                } else {
                    let c2_dt = r.dtype(c2)?;
                    if r.dtype(cur)? != c2_dt {
                        r.cast(cur, c2_dt)?
                    } else {
                        cur
                    }
                };
                cur = r.add(res, c2)?;
            }
            if tf * sf > 1 {
                let sp = if sf == 2 { (0, 1, 0, 1) } else { (0, 0, 0, 0) };
                let ds = blk.sub("downsamplers.0");
                cur = conv3d_matching_weight(
                    &ds,
                    "conv",
                    causal_reflect_pad3d(&ds, cur, 2, sp)?,
                    out_ch,
                    [3, 3, 3],
                    [tf, sf, sf],
                    [0, 0, 0],
                    1,
                    BiasMode::Required,
                )?;
            }
            Ok(cur)
        })?;
    }

    let _ = last_ch;
    let g_out = time_isolated_gn_silu(&enc, "norm_out", h, cfg.norm_num_groups, cfg.norm_eps)?;
    let c_out = conv3d_matching_weight(
        &enc,
        "conv_out",
        causal_reflect_pad3d(&enc, g_out, 2, (1, 1, 1, 1))?,
        moments_ch,
        [3, 3, 3],
        [1, 1, 1],
        [0, 0, 0],
        1,
        BiasMode::Required,
    )?;
    conv3d_matching_weight(
        ops,
        "quant_conv",
        c_out,
        moments_ch,
        [1, 1, 1],
        [1, 1, 1],
        [0, 0, 0],
        1,
        BiasMode::Required,
    )
}

async fn run_encoder_clip_untiled(
    req: &mut Request<'_>,
    slot: &str,
    cfg: &H3VaeEncoderConfig,
    data_f32: &[f32],
    shape: [usize; 5],
    act_dtype: DType,
) -> Result<(Vec<f32>, [usize; 5])> {
    let host_in = HostTensor::from_f32_as(data_f32, shape.to_vec(), act_dtype)?;
    let x_dev = req.import(host_in).await?;
    let slot_owned = slot.to_owned();
    let out_dev = req
        .compute(&x_dev, |ops, x| {
            let scoped = ops.slot(&slot_owned)?;
            forward_h3_vae_encoder_clip(&scoped, cfg, x)
        })
        .await?;
    let out_host = req.readback(&out_dev).await?;
    let out_sh: [usize; 5] = out_host
        .shape()
        .try_into()
        .map_err(|_| MinimaxH3Error::Geometry(format!("expected 5D moments, got {:?}", out_host.shape())))?;
    let vals = out_host.to_f32()?;
    Ok((vals, out_sh))
}

/// Encode one clip `[B, 3, T, H, W]` with optional spatial `256×256` tiling + linear ramp stitch.
pub async fn encode_h3_vae_clip_f32(
    req: &mut Request<'_>,
    slot: &str,
    cfg: &H3VaeEncoderConfig,
    ncthw: &[f32],
    shape: [usize; 5],
    act_dtype: DType,
    use_tiling: bool,
) -> Result<(Vec<f32>, [usize; 5])> {
    req.check_cancelled()?;
    let [b, c, t, h, w] = shape;
    if c != cfg.in_channels {
        return Err(MinimaxH3Error::Geometry(format!(
            "H3VaeEncoder channels {c} != {}",
            cfg.in_channels
        )));
    }
    if !use_tiling {
        return run_encoder_clip_untiled(req, slot, cfg, ncthw, shape, act_dtype).await;
    }
    let ratio = cfg.spatial_compression_ratio();
    if !h.is_multiple_of(ratio) || !w.is_multiple_of(ratio) {
        return Err(MinimaxH3Error::Geometry(format!(
            "H3VaeEncoder spatial dims ({h}, {w}) must be divisible by {ratio}"
        )));
    }
    let grid = TileGridPlan::build(h, w, cfg.tile_size, cfg.min_overlap, ratio)?;
    if grid.num_tiles() == 1 {
        return run_encoder_clip_untiled(req, slot, cfg, ncthw, shape, act_dtype).await;
    }

    let mut tile_coords = Vec::with_capacity(grid.num_tiles());
    for (&ys, &yl) in grid.y.starts.iter().zip(grid.y.lengths.iter()) {
        for (&xs, &xl) in grid.x.starts.iter().zip(grid.x.lengths.iter()) {
            tile_coords.push((ys, yl, xs, xl));
        }
    }

    let mut encoded_tiles: Vec<(Vec<f32>, Vec<usize>)> = Vec::with_capacity(tile_coords.len());
    if t == 1 && grid.all_tiles_same_size() && cfg.tile_batch_size > 1 {
        for chunk in tile_coords.chunks(cfg.tile_batch_size) {
            req.check_cancelled()?;
            let mut extracted = Vec::with_capacity(chunk.len());
            for &(ys, yl, xs, xl) in chunk {
                let (yt, ysh) = slice_axis_f32(ncthw, &shape, 3, ys, yl)?;
                extracted.push(slice_axis_f32(&yt, &ysh, 4, xs, xl)?);
            }
            let refs: Vec<(&[f32], &[usize])> =
                extracted.iter().map(|(d, s)| (d.as_slice(), s.as_slice())).collect();
            let (batched, bsh) = concat_axis_f32(&refs, 0)?;
            let bsh5: [usize; 5] = bsh.try_into().unwrap();
            let (out_b, out_sh) =
                run_encoder_clip_untiled(req, slot, cfg, &batched, bsh5, act_dtype).await?;
            for i in 0..chunk.len() {
                encoded_tiles.push(slice_axis_f32(&out_b, &out_sh, 0, i * b, b)?);
            }
        }
    } else {
        for &(ys, yl, xs, xl) in &tile_coords {
            req.check_cancelled()?;
            let (yt, ysh) = slice_axis_f32(ncthw, &shape, 3, ys, yl)?;
            let (tile, tsh) = slice_axis_f32(&yt, &ysh, 4, xs, xl)?;
            let tsh5: [usize; 5] = tsh.try_into().unwrap();
            let (out_t, out_sh) =
                run_encoder_clip_untiled(req, slot, cfg, &tile, tsh5, act_dtype).await?;
            encoded_tiles.push((out_t, out_sh.to_vec()));
        }
    }

    let num_cols = grid.num_cols();
    let mut rows = Vec::with_capacity(grid.num_rows());
    for r in 0..grid.num_rows() {
        rows.push(encoded_tiles[r * num_cols..(r + 1) * num_cols].to_vec());
    }
    let lat_y_ov = grid.y.latent_overlaps(ratio)?;
    let lat_x_ov = grid.x.latent_overlaps(ratio)?;
    let (stitched, st_sh) = stitch_tiles_f32(&rows, &lat_y_ov, &lat_x_ov)?;
    let st5: [usize; 5] = st_sh.try_into().unwrap();
    Ok((stitched, st5))
}

/// Default progress stage emitted per 17-frame clip during multi-frame H3 VAE encoding.
pub const H3_VAE_ENCODE_PROGRESS_STAGE: &str = "encoding reference video";

/// Encode a 1-frame image (`T == 1`) or multi-frame clip (`T >= 1`) into posterior moments
/// `[B, 2 * latent_channels, T_lat, H/16, W/16]`, reporting per-clip (`17`-frame) progress and
/// checking cancellation cleanly between clips (and tiles).
pub async fn encode_h3_vae_moments_f32(
    req: &mut Request<'_>,
    slot: &str,
    cfg: &H3VaeEncoderConfig,
    ncthw: &[f32],
    shape: [usize; 5],
    act_dtype: DType,
    use_tiling: bool,
) -> Result<(Vec<f32>, [usize; 5])> {
    encode_h3_vae_moments_f32_with_stage(
        req,
        slot,
        cfg,
        ncthw,
        shape,
        act_dtype,
        use_tiling,
        H3_VAE_ENCODE_PROGRESS_STAGE,
    )
    .await
}

/// Same as [`encode_h3_vae_moments_f32`] with an explicit progress stage label (e.g.
/// `"encoding reference video"` or `"encoding_draft"`).
#[allow(clippy::too_many_arguments)]
pub async fn encode_h3_vae_moments_f32_with_stage(
    req: &mut Request<'_>,
    slot: &str,
    cfg: &H3VaeEncoderConfig,
    ncthw: &[f32],
    shape: [usize; 5],
    act_dtype: DType,
    use_tiling: bool,
    progress_stage: &str,
) -> Result<(Vec<f32>, [usize; 5])> {
    req.check_cancelled()?;
    let num_frames = shape[2];
    let plan = TemporalEncodePlan::build(num_frames, cfg.clip_length, cfg.token_drop)?;
    if plan.single_frame {
        return encode_h3_vae_clip_f32(req, slot, cfg, ncthw, shape, act_dtype, use_tiling).await;
    }

    let t_start = Instant::now();
    if !progress_stage.is_empty() {
        req.stage(progress_stage);
    }

    let mut clip_moments: Vec<(Vec<f32>, Vec<usize>)> = Vec::with_capacity(plan.num_clips);
    for c in 0..plan.num_clips {
        req.check_cancelled()?;
        let start = c * plan.clip_length;
        let available = num_frames.saturating_sub(start).min(plan.clip_length);
        let (clip, csh) = if available == plan.clip_length {
            slice_axis_f32(ncthw, &shape, 2, start, plan.clip_length)?
        } else {
            let pad = plan.clip_length - available;
            let (head, head_sh) = slice_axis_f32(ncthw, &shape, 2, start, available)?;
            let (last_f, last_sh) = slice_axis_f32(ncthw, &shape, 2, num_frames - 1, 1)?;
            let mut parts: Vec<(&[f32], &[usize])> = Vec::with_capacity(1 + pad);
            parts.push((head.as_slice(), head_sh.as_slice()));
            for _ in 0..pad {
                parts.push((last_f.as_slice(), last_sh.as_slice()));
            }
            concat_axis_f32(&parts, 2)?
        };
        let csh5: [usize; 5] = csh.try_into().unwrap();
        let (m, msh) =
            encode_h3_vae_clip_f32(req, slot, cfg, &clip, csh5, act_dtype, use_tiling).await?;
        clip_moments.push((m, msh.to_vec()));
        req.progress(c + 1, plan.num_clips, progress_stage);
    }

    let (all_m, all_sh) = if clip_moments.len() == 1 {
        clip_moments.into_iter().next().unwrap()
    } else {
        let refs: Vec<(&[f32], &[usize])> =
            clip_moments.iter().map(|(d, s)| (d.as_slice(), s.as_slice())).collect();
        concat_axis_f32(&refs, 2)?
    };

    let result = if plan.token_drop > 0 {
        let t_lat = all_sh[2];
        if t_lat <= plan.token_drop {
            return Err(MinimaxH3Error::Geometry(format!(
                "encoded latent length {t_lat} <= token_drop {}",
                plan.token_drop
            )));
        }
        let (trimmed, tr_sh) = slice_axis_f32(&all_m, &all_sh, 2, 0, t_lat - plan.token_drop)?;
        (trimmed, tr_sh.try_into().unwrap())
    } else {
        (all_m, all_sh.try_into().unwrap())
    };
    tracing::info!(
        num_frames,
        num_clips = plan.num_clips,
        clip_length = plan.clip_length,
        height = shape[3],
        width = shape[4],
        use_tiling,
        total_ms = format_args!("{:.2}", t_start.elapsed().as_secs_f64() * 1000.0),
        "H3VaeEncoder multi-frame encode complete"
    );
    Ok(result)
}

/// Full MiniMax-H3 condition-encoding pipeline (`encode_vae_condition`):
/// `encode_moments` -> deterministic posterior sample (`seed = 42`) -> IEEE-754 FP16 round-trip
/// -> per-channel `(z - latents_mean) / latents_std`.
#[allow(clippy::too_many_arguments)]
pub async fn encode_h3_vae_condition_f32(
    req: &mut Request<'_>,
    slot: &str,
    cfg: &H3VaeEncoderConfig,
    ncthw: &[f32],
    shape: [usize; 5],
    act_dtype: DType,
    use_tiling: bool,
    seed: Option<u64>,
) -> Result<(Vec<f32>, [usize; 5])> {
    encode_h3_vae_condition_f32_with_stage(
        req,
        slot,
        cfg,
        ncthw,
        shape,
        act_dtype,
        use_tiling,
        seed,
        H3_VAE_ENCODE_PROGRESS_STAGE,
    )
    .await
}

/// Same as [`encode_h3_vae_condition_f32`] with an explicit per-clip progress stage label.
#[allow(clippy::too_many_arguments)]
pub async fn encode_h3_vae_condition_f32_with_stage(
    req: &mut Request<'_>,
    slot: &str,
    cfg: &H3VaeEncoderConfig,
    ncthw: &[f32],
    shape: [usize; 5],
    act_dtype: DType,
    use_tiling: bool,
    seed: Option<u64>,
    progress_stage: &str,
) -> Result<(Vec<f32>, [usize; 5])> {
    let (moments, msh) = encode_h3_vae_moments_f32_with_stage(
        req,
        slot,
        cfg,
        ncthw,
        shape,
        act_dtype,
        use_tiling,
        progress_stage,
    )
    .await?;
    let inner = msh[2] * msh[3] * msh[4];
    let mut z = sample_posterior_f32(
        &moments,
        msh[0],
        cfg.latent_channels,
        inner,
        seed.unwrap_or(CONDITION_POSTERIOR_SEED),
    )?;
    round_trip_f16_slice(&mut z);
    cfg.latent_stats()?.normalize_slice_in_place(&mut z, msh[0])?;
    Ok((z, [msh[0], cfg.latent_channels, msh[2], msh[3], msh[4]]))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use strassen::author::CheckpointWeightStore;
    use strassen::engine::Engine;
    use strassen::SmArch;
    use strassen_model::{HostAuthorSession, InvocationEnv, LocalRunHarness, ModelError, RunProgressSink};

    use super::*;

    fn tiny_encoder_cfg() -> H3VaeEncoderConfig {
        H3VaeEncoderConfig {
            in_channels: 3,
            latent_channels: 2,
            block_out_channels: vec![4],
            layers_per_block: 1,
            spatial_downsample_factors: vec![1],
            temporal_downsample_factors: vec![1],
            norm_num_groups: 2,
            norm_eps: 1e-6,
            clip_length: CLIP_LENGTH,
            token_drop: 3,
            tile_size: TILE_SIZE,
            min_overlap: MIN_OVERLAP,
            tile_batch_size: 1,
            latents_mean: vec![0.0; 2],
            latents_std: vec![1.0; 2],
        }
    }

    fn tiny_encoder_host() -> HostAuthorSession {
        let engine = Engine::cpu(SmArch::Sm89);
        let store = Arc::new(CheckpointWeightStore::new());
        let slot = "vae_encoder";
        let conv3 = |k: &str, oc: usize, ic: usize| {
            store
                .insert_f32(slot, &format!("{k}.weight"), [oc, ic, 3, 3, 3], &vec![0.01; oc * ic * 27])
                .unwrap();
            store
                .insert_f32(slot, &format!("{k}.bias"), [oc], &vec![0.0; oc])
                .unwrap();
        };
        let gn = |k: &str, c: usize| {
            store
                .insert_f32(slot, &format!("{k}.weight"), [c], &vec![1.0; c])
                .unwrap();
            store
                .insert_f32(slot, &format!("{k}.bias"), [c], &vec![0.0; c])
                .unwrap();
        };
        conv3("encoder.conv_in", 4, 3);
        gn("encoder.down_blocks.0.resnets.0.norm1", 4);
        conv3("encoder.down_blocks.0.resnets.0.conv1", 4, 4);
        gn("encoder.down_blocks.0.resnets.0.norm2", 4);
        conv3("encoder.down_blocks.0.resnets.0.conv2", 4, 4);
        gn("encoder.norm_out", 4);
        conv3("encoder.conv_out", 4, 4);
        store
            .insert_f32(slot, "quant_conv.weight", [4, 4, 1, 1, 1], &vec![0.01; 16])
            .unwrap();
        store
            .insert_f32(slot, "quant_conv.bias", [4], &vec![0.0; 4])
            .unwrap();
        HostAuthorSession::open_cpu(engine, store).unwrap()
    }

    #[test]
    fn multi_frame_vae_encode_reports_per_17_frame_clip_progress() {
        let cfg = tiny_encoder_cfg();
        let mut host = tiny_encoder_host();
        let mut harness = LocalRunHarness::new();
        let shape = [1, 3, 35, 2, 2]; // ceil(35 / 17) = 3 clips of 17 frames
        let ncthw = vec![0.1_f32; 3 * 35 * 2 * 2];

        let out_shape = {
            let mut env = harness.env();
            let arg = (&cfg, &ncthw, shape);
            host.run_request_with(&mut env, 1, &arg, |req, (c, data, sh)| {
                Box::pin(async move {
                    let (_vals, out_sh) = encode_h3_vae_moments_f32(
                        req,
                        "vae_encoder",
                        c,
                        data,
                        *sh,
                        DType::F32,
                        false,
                    )
                    .await
                    .map_err(|e| e.into_author_error("test_encode"))?;
                    Ok(out_sh)
                })
            })
            .unwrap()
        };

        assert_eq!(out_shape, [1, 4, 3 * CLIP_LENGTH - 3, 2, 2]);
        assert_eq!(harness.sink.stages, vec![H3_VAE_ENCODE_PROGRESS_STAGE]);
        assert_eq!(
            harness.sink.progress_events,
            vec![(1, 3, None), (2, 3, None), (3, 3, None)]
        );
    }

    #[test]
    fn multi_frame_vae_encode_stops_between_clips_on_cancel() {
        struct CancelAfterFirstClip {
            cancel: Arc<AtomicBool>,
            events: Vec<(usize, usize)>,
        }
        impl RunProgressSink for CancelAfterFirstClip {
            fn on_progress(&mut self, step: usize, total: usize, _sigma: Option<f64>) {
                self.events.push((step, total));
                if step == 1 {
                    self.cancel.store(true, Ordering::Release);
                }
            }
        }

        let cfg = tiny_encoder_cfg();
        let mut host = tiny_encoder_host();
        let harness = LocalRunHarness::new();
        let cancel = Arc::clone(&harness.cancel);
        let mut sink = CancelAfterFirstClip {
            cancel,
            events: Vec::new(),
        };
        let shape = [1, 3, 35, 2, 2];
        let ncthw = vec![0.1_f32; 3 * 35 * 2 * 2];

        let res = {
            let mut env = InvocationEnv::new(
                Arc::clone(&harness.engine),
                &harness.weights,
                harness.text_encoder.as_ref(),
                &mut sink,
                harness.yield_gate.clone(),
                Arc::clone(&harness.cancel),
            );
            let arg = (&cfg, &ncthw, shape);
            host.run_request_with(&mut env, 1, &arg, |req, (c, data, sh)| {
                Box::pin(async move {
                    encode_h3_vae_moments_f32(
                        req,
                        "vae_encoder",
                        c,
                        data,
                        *sh,
                        DType::F32,
                        false,
                    )
                    .await
                    .map_err(|e| e.into_author_error("test_encode_cancel"))
                })
            })
        };

        assert!(
            matches!(res, Err(ModelError::Cancelled)),
            "expected ModelError::Cancelled after clip 1, got {res:?}"
        );
        assert_eq!(sink.events, vec![(1, 3)]);
    }

    #[test]
    fn h3_vae_encoder_f32_graph_binds_cuda_plan_on_sm89_and_sm120() {
        use strassen::exec::bind_cuda_plan;
        use strassen::exec::kernels::ExecTarget;
        use strassen::exec::planner::{HardwareBudget, compile_plan_ladder_prepared};
        use strassen::exec::OpKind;

        let cfg = tiny_encoder_cfg();
        let host = tiny_encoder_host();
        let graph = Ops::record(
            &[(
                "x",
                TensorDesc::contiguous(vec![1, 3, 5, 4, 4], DType::F32),
            )],
            host.store(),
            |ops, xs| {
                let scoped = ops.slot("vae_encoder")?;
                forward_h3_vae_encoder_clip(&scoped, &cfg, xs[0])
            },
        )
        .unwrap();

        assert_eq!(graph.value_desc(graph.outputs[0]).unwrap().dtype, DType::F32);
        let mut saw_gn = 0usize;
        let mut saw_conv3d = 0usize;
        for n in &graph.nodes {
            match &n.op {
                OpKind::GroupNorm { .. } => {
                    saw_gn += 1;
                    assert_eq!(graph.value_desc(n.inputs[0]).unwrap().dtype, DType::F32);
                    assert_eq!(graph.value_desc(n.outputs[0]).unwrap().dtype, DType::F32);
                }
                OpKind::Conv3d { .. } => {
                    saw_conv3d += 1;
                    assert_eq!(graph.value_desc(n.inputs[0]).unwrap().dtype, DType::F32);
                    assert_eq!(graph.value_desc(n.outputs[0]).unwrap().dtype, DType::F32);
                }
                _ => {}
            }
        }
        assert!(saw_gn >= 3 && saw_conv3d >= 5);

        let budget = HardwareBudget {
            usable_vram_bytes: 24 << 30,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        for target in [ExecTarget::Sm89, ExecTarget::Sm120] {
            let plan = compile_plan_ladder_prepared(&graph, target, &budget, |_, _| Ok(1 << 20))
                .unwrap_or_else(|e| panic!("F32 H3VaeEncoder plan on {target}: {e}"))
                .primary()
                .expect("tier 0")
                .clone();
            bind_cuda_plan(&graph, &plan)
                .unwrap_or_else(|e| panic!("F32 H3VaeEncoder bind_cuda_plan on {target}: {e}"));
            assert!(
                plan.arena.kernel_choices.iter().any(|c| c.kernel_id == "group_norm_f32"),
                "H3VaeEncoder must bind group_norm_f32 on {target}"
            );
            assert!(
                plan.arena.kernel_choices.iter().any(|c| c.kernel_id == "cudnn_conv3d_f32_ex"),
                "H3VaeEncoder must bind cudnn_conv3d_f32_ex on {target}"
            );
            assert!(
                plan.arena.kernel_choices.iter().all(|c| c.capture_safe),
                "H3VaeEncoder F32 graph must remain 100% capture_safe on {target}"
            );
        }
    }
}
