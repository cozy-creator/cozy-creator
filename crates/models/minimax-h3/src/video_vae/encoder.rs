//! Causal 3D CNN Encoder (`MiniMaxH3VideoEncoder3d` + `quant_conv`) on the unified Strassen
//! Developer API (`Ops<'g>` + `Request<'r>`), shared across `minimax-h3`, `minimax-h3-image`,
//! `p-h3-image`, and `orbit` / Regenerate-2K.

use serde::{Deserialize, Serialize};
use strassen::author::{Before, CausalConv3d, PreNorm};
use strassen::prelude::*;
use strassen_media::tiling::{
    LatentStats, concat_axis_f32, round_trip_f16_slice, sample_posterior_f32, slice_axis_f32,
};
use strassen_model::tiled_vae::{SpatialBlendMode, TiledVaeEncodePlan, encode_causal_3d_tiled};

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

/// The first convolution, `[B, 3, T, H, W] -> [B, T, H, W, C]`: two zero frames in front, one mirrored pixel around. The op
/// pads no three channels, so that's done here, while they're only three.
fn conv_in<'g>(ops: &Ops<'g>, x: Value<'g>, out_channels: usize) -> AuthorResult<Value<'g>> {
    let x = ops.permute(x, &[0, 2, 3, 4, 1])?;
    let mut x = ops.pad(x, &[(0, 0), (2, 0), (0, 0), (0, 0), (0, 0)])?;
    for axis in [3, 2] {
        let size = ops.shape(x)?[axis];
        x = ops.concat(&[ops.slice(x, axis, 1, 1)?, x, ops.slice(x, axis, size - 2, 1)?], axis)?;
    }
    let with = CausalConv3d { before: Before::Included, ..CausalConv3d::default() };
    ops.causal_conv3d("conv_in", x, out_channels, [3, 3, 3], with).map(|(y, _)| y)
}

/// Pure stateless `Ops<'g>` forward pass for one MiniMax-H3 Causal 3D VAE Encoder clip
/// `[B, in_channels, T, H, W] -> [B, 2 * latent_channels, T_out, H/16, W/16]`, with channels last in between.
pub fn forward_h3_vae_encoder_clip<'g>(
    ops: &Ops<'g>,
    cfg: &H3VaeEncoderConfig,
    x: Value<'g>,
) -> AuthorResult<Value<'g>> {
    const AROUND: [usize; 4] = [1, 1, 1, 1];
    let enc = ops.sub("encoder");
    let first_ch = cfg.block_out_channels[0];
    let moments_ch = 2 * cfg.latent_channels;
    let norm = |name| Some(PreNorm { name, groups: cfg.norm_num_groups, eps: cfg.norm_eps });
    let conv = |ops: &Ops<'g>, name: &str, x, out_ch, kernel, stride, edges, pre_norm, residual| {
        let with = CausalConv3d { stride, edges, mirror: true, pre_norm, residual, ..CausalConv3d::default() };
        ops.causal_conv3d(name, x, out_ch, kernel, with).map(|(y, _)| y)
    };

    let mut h = conv_in(&enc, x, first_ch)?;
    let mut in_ch = first_ch;
    for (i, &out_ch) in cfg.block_out_channels.iter().enumerate() {
        let (tf, sf) = (cfg.temporal_downsample_factors[i], cfg.spatial_downsample_factors[i]);
        h = enc.block(i, "down_blocks", |blk| {
            for j in 0..cfg.layers_per_block {
                let r = blk.sub(format!("resnets.{j}"));
                let skip = if in_ch == out_ch {
                    h
                } else {
                    conv(&r, "conv_shortcut", h, out_ch, [1, 1, 1], [1, 1, 1], [0; 4], None, None)?
                };
                let y = conv(&r, "conv1", h, out_ch, [3, 3, 3], [1, 1, 1], AROUND, norm("norm1"), None)?;
                h = conv(&r, "conv2", y, out_ch, [3, 3, 3], [1, 1, 1], AROUND, norm("norm2"), Some(skip))?;
                in_ch = out_ch;
            }
            if tf * sf > 1 {
                let edges = if sf == 2 { [0, 1, 0, 1] } else { [0; 4] };
                h = conv(&blk.sub("downsamplers.0"), "conv", h, out_ch, [3, 3, 3], [tf, sf, sf], edges, None, None)?;
            }
            Ok(h)
        })?;
    }
    let h = conv(&enc, "conv_out", h, moments_ch, [3, 3, 3], [1, 1, 1], AROUND, norm("norm_out"), None)?;
    let h = conv(ops, "quant_conv", h, moments_ch, [1, 1, 1], [1, 1, 1], [0; 4], None, None)?;
    ops.permute(h, &[0, 4, 1, 2, 3])
}

fn h3_encode_plan(
    cfg: &H3VaeEncoderConfig,
    clip_length: usize,
    token_drop: usize,
    use_tiling: bool,
) -> TiledVaeEncodePlan {
    TiledVaeEncodePlan {
        in_channels: cfg.in_channels,
        spatial_ratio: cfg.spatial_compression_ratio(),
        clip_length,
        token_drop,
        tile_size_px: use_tiling.then_some(cfg.tile_size),
        min_overlap_px: cfg.min_overlap,
        tile_batch_size: cfg.tile_batch_size,
        blend_mode: SpatialBlendMode::EndpointRamp,
        allow_oom_tile_halving: false,
        min_tile_px: cfg.tile_size,
        max_oom_retries: 0,
    }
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
    let plan = h3_encode_plan(cfg, shape[2].max(1), 0, use_tiling);
    Ok(encode_causal_3d_tiled(req, &plan, ncthw, shape, act_dtype, "", async |req, x| {
        req.compute(x, |ops, x| forward_h3_vae_encoder_clip(&ops.slot(slot)?, cfg, x)).await
    })
    .await?)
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
    let plan = h3_encode_plan(cfg, cfg.clip_length, cfg.token_drop, use_tiling);
    Ok(encode_causal_3d_tiled(
        req,
        &plan,
        ncthw,
        shape,
        act_dtype,
        progress_stage,
        async |req, x| {
            req.compute(x, |ops, x| forward_h3_vae_encoder_clip(&ops.slot(slot)?, cfg, x))
                .await
        },
    )
    .await?)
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

/// Finalize concatenated per-clip posterior moments (`clip_moments` along axis 2, optional
/// trailing `token_drop`, deterministic posterior sample, IEEE-754 FP16 round-trip, and
/// per-channel latent normalization). Shared by both in-memory and streaming 17-frame clip
/// encoders (`cr-710`).
pub(crate) fn finish_h3_vae_condition_from_clip_moments(
    cfg: &H3VaeEncoderConfig,
    clip_moments: Vec<(Vec<f32>, Vec<usize>)>,
    token_drop: usize,
    seed: Option<u64>,
) -> Result<(Vec<f32>, [usize; 5])> {
    if clip_moments.is_empty() {
        return Err(MinimaxH3Error::Geometry(
            "finish_h3_vae_condition_from_clip_moments requires at least 1 clip".into(),
        ));
    }
    let (all_m, all_sh) = if clip_moments.len() == 1 {
        clip_moments.into_iter().next().unwrap()
    } else {
        let refs: Vec<(&[f32], &[usize])> = clip_moments
            .iter()
            .map(|(d, s)| (d.as_slice(), s.as_slice()))
            .collect();
        concat_axis_f32(&refs, 2)?
    };
    let (moments, msh): (Vec<f32>, [usize; 5]) = if token_drop > 0 {
        let t_lat = all_sh[2];
        if t_lat <= token_drop {
            return Err(MinimaxH3Error::Geometry(format!(
                "encoded latent length {t_lat} <= token_drop {token_drop}"
            )));
        }
        let (trimmed, tr_sh) = slice_axis_f32(&all_m, &all_sh, 2, 0, t_lat - token_drop)?;
        (trimmed, tr_sh.try_into().unwrap())
    } else {
        (all_m, all_sh.try_into().unwrap())
    };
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
    finish_h3_vae_condition_from_clip_moments(cfg, vec![(moments, msh.to_vec())], 0, seed)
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
    fn the_encoder_binds_in_fp16_on_every_kind_of_card() {
        use strassen::author::MemoryWeightResolver;
        use strassen::exec::{ExecTarget, HardwareBudget, bind_cuda_plan, compile_plan_ladder_prepared};

        let cfg = H3VaeEncoderConfig::canonical();
        let mut weights = MemoryWeightResolver::new();
        let mut add = |key: String, shape: Vec<usize>| {
            weights.insert_f16("model", format!("{key}.bias"), vec![shape[0]]).unwrap();
            weights.insert_f16("model", format!("{key}.weight"), shape).unwrap();
        };
        let moments = 2 * cfg.latent_channels;
        let mut from = cfg.block_out_channels[0];
        add("encoder.conv_in".into(), vec![from, 3, 3, 3, 3]);
        for (i, &to) in cfg.block_out_channels.iter().enumerate() {
            for j in 0..cfg.layers_per_block {
                let resnet = format!("encoder.down_blocks.{i}.resnets.{j}");
                add(format!("{resnet}.norm1"), vec![from]);
                add(format!("{resnet}.conv1"), vec![to, from, 3, 3, 3]);
                add(format!("{resnet}.norm2"), vec![to]);
                add(format!("{resnet}.conv2"), vec![to, to, 3, 3, 3]);
                if from != to {
                    add(format!("{resnet}.conv_shortcut"), vec![to, from, 1, 1, 1]);
                }
                from = to;
            }
            add(format!("encoder.down_blocks.{i}.downsamplers.0.conv"), vec![to, to, 3, 3, 3]);
        }
        add("encoder.norm_out".into(), vec![from]);
        add("encoder.conv_out".into(), vec![moments, from, 3, 3, 3]);
        add("quant_conv".into(), vec![moments, moments, 1, 1, 1]);

        let budget = HardwareBudget {
            usable_vram_bytes: 6 << 30,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        for (batch, frames) in [(1, CLIP_LENGTH), (cfg.tile_batch_size, 1)] {
            let x = TensorDesc::contiguous(vec![batch, 3, frames, TILE_SIZE, TILE_SIZE], DType::Fp16);
            let graph = Ops::record(&[("x", x)], &weights, |ops, x| forward_h3_vae_encoder_clip(ops, &cfg, x[0])).unwrap();
            for target in [ExecTarget::Sm86, ExecTarget::Sm89, ExecTarget::Sm120] {
                let ladder = compile_plan_ladder_prepared(&graph, target, &budget, |_, _| Ok(4 << 20)).unwrap();
                let plan = ladder.primary().expect("it fits");
                bind_cuda_plan(&graph, plan).unwrap_or_else(|e| panic!("{frames} frames on {target}: {e}"));
                assert!(plan.arena.kernel_choices.iter().all(|c| c.capture_safe), "{frames} frames on {target}");
            }
        }
    }
}
