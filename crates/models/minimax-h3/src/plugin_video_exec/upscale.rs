//! Open-H3-Regenerate-2K (`minimax-h3/upscale`) live execution: draft canvas sizing,
//! `LatentResizer3D` spatial upscaling, multi-window Sol sparse denoising (`#6106` / `cr-669`),
//! and distributed tiled Video VAE decode.

use std::fs;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use strassen::adapter::AttentionPolicy;
use strassen::prelude::*;
use strassen::{Error, Result};
use strassen_media::mux::{
    Mp4FrameStreamReader, Mp4Reader, Mp4StreamWriterConfig, VideoColorRange,
};
use strassen_media::resize::cover_crop_region;
use strassen_media::video::center_crop_rgb8_frames;
use strassen_model::load_safetensors_5d_latents_f32;
use strassen_model::tiled_vae::DistributedMp4Sink;

use super::adapters::{H3RequestAdapterBundle, H3VideoSessionMeta};
use super::audio::encode_audio_condition_on_request;
use super::av_context::read_media_raw_bytes;
use super::{
    H3_ADAPTER_BUNDLE_RESOURCE_KEY, H3_VIDEO_META_RESOURCE_KEY, LATENT_UPSCALER_SLOT,
    MinimaxH3ExecOutput, VAE_ENCODER_SLOT, decode_h3_video_tiled_to_mp4,
    encode_h3_qwen3vl_on_request, invalid_op, log_step_tokens, resolve_adaln_source_on_request,
};
use crate::continuation::AVContext;
use crate::plugin_video_req::{MediaSource, MinimaxH3UpscaleRequest, h3_upscale_sparse_schedule};
use crate::prompt_format as h3_prompt;
use crate::ref2va::{DeterministicNormalRng, GaussianRng, Ref2VaPackedPlan, trim_stereo_audio_latent_ticks};
use crate::runner::{H3TextCondInput, denoise_h3_ref2va_on_request};
use crate::upscale::{
    H3_LATENT_UPSCALER_MAX_SCALE, LatentResizer3DConfig, Upscale2kPlan, UpscaleResolution,
    blend_temporal_windows, forward_latent_resizer_3d,
};
use crate::video_vae::decoder::Rgb8FrameChunk;
use crate::video_vae::encoder::{
    encode_h3_vae_clip_f32, finish_h3_vae_condition_from_clip_moments,
};
use crate::video_vae::tiling::{
    CONDITION_POSTERIOR_SEED, H3_VIDEO_LATENTS_MEAN, TemporalEncodePlan, h3_video_latent_stats,
    normalize_rgb8_frames_to_ncthw,
};
use crate::{
    H3_AUDIO_SAMPLING_RATE, H3_CANVAS_MULTIPLE, H3_DEFAULT_HEIGHT, H3_DEFAULT_WIDTH, H3_FPS,
    H3_VAE_SPATIAL_COMPRESSION, H3DualSchedule, align_num_frames, audio_latent_num_frames,
    patchify_video_latents, unpatchify_video_latents,
};

#[derive(Serialize, Deserialize)]
struct H3UpscalePlanMeta {
    plan: Upscale2kPlan,
    token_tags: Vec<u8>,
    latent_frames: usize,
    target_lat_h: usize,
    target_lat_w: usize,
    win_pix_frames: u32,
}

fn target_short_edge_for_resolution(res: UpscaleResolution) -> u32 {
    match res {
        UpscaleResolution::R768p => 0,
        UpscaleResolution::R1080p => 1080,
        UpscaleResolution::R1440p => 1440,
        UpscaleResolution::R2160p => 2160,
    }
}

/// Resolve the 32px-aligned draft canvas `(draft_h, draft_w)` for `minimax-h3/upscale`.
pub fn resolve_upscale_draft_hw(
    in_h: u32,
    in_w: u32,
    resolution: UpscaleResolution,
) -> (u32, u32) {
    if (720..=784).contains(&in_h) && (1280..=1376).contains(&in_w) {
        return (H3_DEFAULT_HEIGHT, H3_DEFAULT_WIDTH);
    }
    if (720..=784).contains(&in_w) && (1280..=1376).contains(&in_h) {
        return (H3_DEFAULT_WIDTH, H3_DEFAULT_HEIGHT);
    }
    let grid = H3_CANVAS_MULTIPLE;
    let max_area = f64::from(H3_DEFAULT_HEIGHT) * f64::from(H3_DEFAULT_WIDTH);
    let area = (f64::from(in_h.max(1)) * f64::from(in_w.max(1))).max(1.0);
    if resolution == UpscaleResolution::R768p {
        if in_h >= grid
            && in_w >= grid
            && in_h.is_multiple_of(grid)
            && in_w.is_multiple_of(grid)
            && u64::from(in_h) * u64::from(in_w)
                <= u64::from(H3_DEFAULT_HEIGHT) * u64::from(H3_DEFAULT_WIDTH)
        {
            return (in_h, in_w);
        }
        let scale = (max_area / area).sqrt().min(1.0);
        let dh = (((f64::from(in_h) * scale) / f64::from(grid)).round() as u32).max(1) * grid;
        let dw = (((f64::from(in_w) * scale) / f64::from(grid)).round() as u32).max(1) * grid;
        return (dh, dw);
    }
    let scale = (max_area / area).sqrt();
    let dh = (((f64::from(in_h) * scale) / f64::from(grid)).round() as u32).max(1) * grid;
    let dw = (((f64::from(in_w) * scale) / f64::from(grid)).round() as u32).max(1) * grid;
    (dh, dw)
}

fn pixel_frames_for_latent_frames(latent_frames: usize) -> u32 {
    if latent_frames <= 2 {
        return 5;
    }
    ((latent_frames - 2).div_ceil(5) as u32) * 17 + 5
}

struct UpscaleSourceVideo {
    path: PathBuf,
    orig_width: u32,
    orig_height: u32,
    orig_frames: usize,
    fps: (u32, u32),
    color_range: Option<String>,
    audio_stereo: Option<(Vec<f32>, Vec<f32>)>,
}

/// Probe source video metadata and optional stereo audio without decoding RGB frames into RAM
/// (avoids ~27–32 GiB RAM allocations on 30–60 s clips, `cr-710`).
fn probe_upscale_source_video(src: &MediaSource) -> Result<UpscaleSourceVideo> {
    match src {
        MediaSource::Ref { field, value } => Err(Error::Config(format!(
            "input_not_staged: field `{field}` reference `{value}` was not staged"
        ))),
        MediaSource::Staged(path) => {
            let (probe, times) = Mp4Reader::probe_frame_times(path).map_err(|e| {
                Error::Config(format!(
                    "minimax-h3/upscale video probe {} failed: {e}",
                    path.display()
                ))
            })?;
            let orig_frames = if !times.is_empty() {
                times.len()
            } else {
                probe.frame_count.unwrap_or(0) as usize
            };
            if orig_frames == 0 || probe.width == 0 || probe.height == 0 {
                return Err(Error::Config(format!(
                    "minimax-h3/upscale video {} has no readable frames ({}x{}, frames={orig_frames})",
                    path.display(),
                    probe.width,
                    probe.height
                )));
            }
            let fps = if probe.fps_num > 0 && probe.fps_den > 0 {
                (probe.fps_num, probe.fps_den)
            } else {
                (H3_FPS, 1)
            };
            let audio_stereo = if probe.has_audio {
                let aud =
                    Mp4Reader::read_audio_stereo_f32(path, H3_AUDIO_SAMPLING_RATE, None, None)
                        .map_err(|e| {
                            Error::Config(format!(
                                "minimax-h3/upscale audio decode {} failed: {e}",
                                path.display()
                            ))
                        })?;
                (!aud.left.is_empty() && !aud.right.is_empty()).then_some((aud.left, aud.right))
            } else {
                None
            };
            Ok(UpscaleSourceVideo {
                path: path.clone(),
                orig_width: probe.width,
                orig_height: probe.height,
                orig_frames,
                fps,
                color_range: probe.color_range,
                audio_stereo,
            })
        }
        _ => Err(Error::Config(
            "minimax-h3/upscale `video` must be a video file path, asset_ref, or inline video".into(),
        )),
    }
}

fn load_upscale_input_latents(
    bytes: &[u8],
    expected_channels: usize,
) -> Result<([usize; 5], Vec<f32>, Option<String>)> {
    load_safetensors_5d_latents_f32(bytes, "latents", expected_channels)
        .map_err(|e| Error::Config(e.to_string()))
}

#[allow(clippy::too_many_arguments)]
async fn run_latent_resizer_pass_on_request(
    req: &mut Request<'_>,
    resizer_cfg: &LatentResizer3DConfig,
    resizer_dtype: DType,
    lat_vals: &[f32],
    lat_shape: [usize; 5],
    dst_h_lat: usize,
    dst_w_lat: usize,
) -> AuthorResult<([usize; 5], Vec<f32>)> {
    let v_channels = lat_shape[1];
    let scale = ((((dst_h_lat as f32) / (lat_shape[3] as f32))
        + ((dst_w_lat as f32) / (lat_shape[4] as f32)))
        * 0.5_f32)
        .min(H3_LATENT_UPSCALER_MAX_SCALE);
    let normalize_stats = (v_channels == H3_VIDEO_LATENTS_MEAN.len()).then(h3_video_latent_stats);

    let mut input_vals = lat_vals.to_vec();
    if let Some(ref stats) = normalize_stats {
        stats
            .normalize_slice_in_place(&mut input_vals, lat_shape[0])
            .map_err(|e| invalid_op("LatentResizer3D::normalize", e))?;
    }

    let x_dev = req
        .import(HostTensor::from_f32_as(
            &input_vals,
            lat_shape.to_vec(),
            resizer_dtype,
        )?)
        .await?;
    let s_dev = req
        .import(HostTensor::from_f32_as(
            &vec![scale - 1.0; lat_shape[0]],
            vec![lat_shape[0], 1],
            resizer_dtype,
        )?)
        .await?;
    let target_hw = (dst_h_lat, dst_w_lat);
    // All frames at once is the only way there is, so where that doesn't fit whole it goes in parts.
    let _ = req.memory_phase(MemoryPhase::MayGoInParts(true));
    let y_dev = req
        .compute(&(&x_dev, &s_dev), |ops, (x, s)| {
            let sc = ops.slot(LATENT_UPSCALER_SLOT)?;
            forward_latent_resizer_3d(&sc, resizer_cfg, x, s, target_hw)
        })
        .await;
    let _ = req.memory_phase(MemoryPhase::MayGoInParts(false));
    let y_dev = y_dev?;
    let out_h = req.readback(&y_dev).await?;

    let out_shape: [usize; 5] = out_h.shape().try_into().map_err(|_| AuthorError::InvalidShape {
        op: "LatentResizer3D".into(),
        detail: "LatentResizer3D output was not 5D".into(),
    })?;
    let mut out_vals = out_h.to_f32()?;
    if let Some(ref stats) = normalize_stats {
        stats
            .denormalize_slice_in_place(&mut out_vals, out_shape[0])
            .map_err(|e| invalid_op("LatentResizer3D::denormalize", e))?;
    }
    Ok((out_shape, out_vals))
}

/// Stream source video in bounded 17-frame clips via [`Mp4FrameStreamReader`] directly into the
/// H3 Video VAE encoder so peak host RAM stays O(17 frames) regardless of clip duration (`cr-710`).
async fn encode_upscale_draft_video_on_request(
    req: &mut Request<'_>,
    meta: &H3VideoSessionMeta,
    src: &UpscaleSourceVideo,
    draft_hw: (u32, u32),
) -> AuthorResult<([usize; 5], Vec<f32>)> {
    let (draft_h, draft_w) = draft_hw;
    let aligned_frames = align_num_frames(src.orig_frames.max(1) as u32)
        .map_err(|e| invalid_op("align_num_frames", e))? as usize;
    let plan = TemporalEncodePlan::build(
        aligned_frames,
        meta.video_enc_cfg.clip_length,
        meta.video_enc_cfg.token_drop,
    )
    .map_err(|e| invalid_op("TemporalEncodePlan::build", e))?;
    let crop = cover_crop_region(
        src.orig_width as usize,
        src.orig_height as usize,
        draft_w as usize,
        draft_h as usize,
    )
    .map_err(|e| invalid_op("cover_crop_region", e))?;
    let mut reader = Mp4FrameStreamReader::open(
        &src.path,
        Some(crop),
        Some((draft_w, draft_h)),
        Some("lanczos+accurate_rnd+full_chroma_int"),
    )
    .map_err(|e| invalid_op("Mp4FrameStreamReader::open", e))?;

    let frame_bytes = (draft_w as usize) * (draft_h as usize) * 3;
    let clip_len = if plan.single_frame { 1 } else { plan.clip_length };
    let mut clip_rgb = Vec::with_capacity(clip_len * frame_bytes);
    let mut frame_buf = Vec::with_capacity(frame_bytes);
    let mut last_frame = Vec::new();
    let mut eof = false;
    let mut clip_moments: Vec<(Vec<f32>, Vec<usize>)> = Vec::with_capacity(plan.num_clips);

    req.stage("encoding_draft");
    for c in 0..plan.num_clips {
        req.check_cancelled()?;
        clip_rgb.clear();
        for _ in 0..clip_len {
            if !eof {
                if reader
                    .read_next_frame_into(&mut frame_buf)
                    .map_err(|e| invalid_op("Mp4FrameStreamReader::read_next_frame_into", e))?
                {
                    if frame_buf.len() != frame_bytes {
                        return Err(invalid_op(
                            "encode_upscale_draft_video",
                            format!(
                                "streamed draft frame len {} != expected {frame_bytes} ({draft_w}x{draft_h}x3)",
                                frame_buf.len()
                            ),
                        ));
                    }
                    last_frame.clear();
                    last_frame.extend_from_slice(&frame_buf);
                    clip_rgb.extend_from_slice(&frame_buf);
                    continue;
                }
                eof = true;
            }
            if last_frame.is_empty() {
                return Err(invalid_op(
                    "encode_upscale_draft_video",
                    "source video decoded 0 frames",
                ));
            }
            clip_rgb.extend_from_slice(&last_frame);
        }
        let ncthw = normalize_rgb8_frames_to_ncthw(
            &clip_rgb,
            clip_len,
            draft_h as usize,
            draft_w as usize,
        )
        .map_err(|e| invalid_op("normalize_rgb8_frames_to_ncthw", e))?;
        let (m, msh) = encode_h3_vae_clip_f32(
            req,
            VAE_ENCODER_SLOT,
            &meta.video_enc_cfg,
            &ncthw,
            [1, 3, clip_len, draft_h as usize, draft_w as usize],
            meta.video_enc_dtype,
            true,
        )
        .await
        .map_err(|e| e.into_author_error("h3_vae_encode_draft_clip"))?;
        clip_moments.push((m, msh.to_vec()));
        req.progress(c + 1, plan.num_clips, "encoding_draft");
    }
    drop(reader);
    let token_drop = if plan.single_frame { 0 } else { plan.token_drop };
    let (z, z_shape) = finish_h3_vae_condition_from_clip_moments(
        &meta.video_enc_cfg,
        clip_moments,
        token_drop,
        Some(CONDITION_POSTERIOR_SEED),
    )
    .map_err(|e| e.into_author_error("h3_vae_finish_draft"))?;
    Ok((z_shape, z))
}

struct H3UpscaleLeaderLocal<'r> {
    src: UpscaleSourceVideo,
    work_dir: PathBuf,
    hs_dev: Option<Tensor<'r>>,
    effective_prompt: String,
    seed: u64,
    warnings: Vec<String>,
}

async fn prepare_h3_upscale_on_request<'r>(
    req: &mut Request<'r>,
    meta: &H3VideoSessionMeta,
    up_req: &MinimaxH3UpscaleRequest,
) -> AuthorResult<LeaderPrep<H3UpscalePlanMeta, H3UpscaleLeaderLocal<'r>, MinimaxH3ExecOutput>> {
    let cfg = &meta.model_cfg;
    let v_channels = cfg.in_channels as usize;
    let a_channels = cfg.audio_in_channels as usize;
    let seed = up_req.seed;
    let mut warnings = up_req.warnings.clone();
    let src = probe_upscale_source_video(&up_req.video)?;
    let work_dir = strassen_model::resolve_work_dir(req)?;

    let target_short = target_short_edge_for_resolution(up_req.resolution);
    if target_short > 0 && src.orig_width.min(src.orig_height) >= target_short {
        warnings.push(format!(
            "this video is {}x{}, already {:?}: it comes back as it is",
            src.orig_width, src.orig_height, up_req.resolution
        ));
        let mp4_bytes = fs::read(&src.path)
            .map_err(|e| invalid_op("read_upscale_passthrough_mp4", e))?;
        return Ok(LeaderPrep::ShortCircuit(MinimaxH3ExecOutput {
            mp4_bytes,
            has_audio: src.audio_stereo.is_some(),
            audio_sample_rate: H3_AUDIO_SAMPLING_RATE,
            width: src.orig_width,
            height: src.orig_height,
            num_frames: src.orig_frames as u32,
            fps: src.fps,
            duration_s: (src.orig_frames as f64) / RationalFps::new(src.fps.0, src.fps.1).as_f64(),
            effective_prompt: up_req.prompt.clone(),
            seed,
            warnings,
            upscale_resolution: Some(up_req.resolution),
            upscale_strength: Some(up_req.strength),
            ..Default::default()
        }));
    }

    if meta.latent_resizer.is_none() && up_req.resolution != UpscaleResolution::R768p {
        return Err(AuthorError::MissingWeight { slot: LATENT_UPSCALER_SLOT.into(), key: "upscaler".into() });
    }

    let mut draft_hw = resolve_upscale_draft_hw(src.orig_height, src.orig_width, up_req.resolution);
    let mut effective_prompt = up_req.prompt.clone();
    // What a take hands out to be gone on from is only its end, so it's upscaled from its video.
    let latents = up_req.latents.as_ref().map(read_media_raw_bytes)
        .filter(|read| !read.as_ref().is_ok_and(|bytes| AVContext::decode_safetensors(bytes).is_ok()));
    let (mut lat_shape, mut lat_vals): ([usize; 5], Vec<f32>) = if let Some(read) = latents {
        match read.and_then(|b| load_upscale_input_latents(&b, v_channels)) {
            Ok((shape, vals, lat_text)) => {
                if effective_prompt.is_empty() && let Some(t) = lat_text {
                    effective_prompt = t;
                }
                if shape[3] > 0 && shape[4] > 0 {
                    draft_hw = (
                        (shape[3] * H3_VAE_SPATIAL_COMPRESSION as usize) as u32,
                        (shape[4] * H3_VAE_SPATIAL_COMPRESSION as usize) as u32,
                    );
                }
                (shape, vals)
            }
            Err(err) => {
                warnings.push(format!("these latents can't be used, so it works from the video: {err}"));
                req.stage("encoding_draft");
                encode_upscale_draft_video_on_request(req, meta, &src, draft_hw).await?
            }
        }
    } else {
        req.stage("encoding_draft");
        encode_upscale_draft_video_on_request(req, meta, &src, draft_hw).await?
    };

    let plan = Upscale2kPlan::build(lat_shape[2], draft_hw, up_req.resolution, up_req.strength, up_req.preset)
        .map_err(|e| invalid_op("Upscale2kPlan::build", e))?;
    let total_upscale_passes = plan.upscale_passes_latent_hw.len();
    if total_upscale_passes > 0 {
        req.stage("upscaling_latents");
    }
    for (pass_idx, &(dst_h_lat, dst_w_lat)) in plan.upscale_passes_latent_hw.iter().enumerate() {
        req.check_cancelled()?;
        let Some((ref rcfg, rdt)) = meta.latent_resizer else {
            return Err(AuthorError::MissingWeight { slot: LATENT_UPSCALER_SLOT.into(), key: "LatentResizer3D".into() });
        };
        (lat_shape, lat_vals) =
            run_latent_resizer_pass_on_request(req, rcfg, rdt, &lat_vals, lat_shape, dst_h_lat, dst_w_lat).await?;
        req.progress(pass_idx + 1, total_upscale_passes, "upscaling_latents");
    }

    let [_, _, latent_frames, target_lat_h, target_lat_w] = lat_shape;
    req.stage("encoding prompt");
    let encoder_prompt = h3_prompt::encoder_prompt(true, &effective_prompt);
    let (hs_dev, token_tags) =
        encode_h3_qwen3vl_on_request(req, &encoder_prompt, &[], &[], cfg.text_dim as usize).await?;

    let low_rows = patchify_video_latents(&lat_vals, v_channels, latent_frames, target_lat_h, target_lat_w)
        .map_err(|e| invalid_op("patchify_video_latents", e))?;
    let mut rng = DeterministicNormalRng::new(seed);
    let noise_rows = rng.draw_normal("upscale_video_noise", &[low_rows.len()]);
    let start = plan.start_sigma as f32;
    let video_rows: Vec<f32> = low_rows.iter().zip(&noise_rows).map(|(&lo, &eps)| (1.0 - start) * lo + start * eps).collect();

    let win_pix_frames = pixel_frames_for_latent_frames(plan.windows[0].num_frames);
    let win_aud_latents = audio_latent_num_frames(win_pix_frames) as usize;
    let silence_samples = ((f64::from(win_pix_frames) / f64::from(H3_FPS)) * f64::from(H3_AUDIO_SAMPLING_RATE))
        .round().max(1.0) as usize;
    let silent_audio_rows = if meta.has_audio_vae {
        let zeros = vec![0.0_f32; silence_samples];
        let raw = encode_audio_condition_on_request(req, meta, &zeros, &zeros).await?;
        trim_stereo_audio_latent_ticks(raw, a_channels, win_aud_latents)
    } else {
        vec![0.0_f32; 2 * win_aud_latents * a_channels]
    };

    let dplan = DistributedPlan::new(H3UpscalePlanMeta {
        plan, token_tags, latent_frames, target_lat_h, target_lat_w, win_pix_frames,
    })
    .with_tensor(HostTensor::from_f32(&silent_audio_rows, [silent_audio_rows.len()])?)
    .with_tensor(HostTensor::from_f32(&video_rows, [video_rows.len()])?);
    Ok(LeaderPrep::Proceed {
        plan: dplan,
        leader_local: H3UpscaleLeaderLocal {
            src, work_dir, hs_dev: Some(hs_dev), effective_prompt, seed, warnings,
        },
    })
}

/// Resolve the per-step [`AttentionPolicy`] for a 1-evaluation multi-window upscale pass at
/// global step `step_idx` of `total_steps` so Sol sparse attention runs on sparse steps instead
/// of staying trapped at `s_idx = 0 < dense_first_steps` (`cr-669`).
pub(super) fn upscale_window_step_attention_policy(
    base: &AttentionPolicy,
    step_idx: usize,
    total_steps: usize,
) -> AttentionPolicy {
    let mut step_policy = base.clone();
    let in_sparse_window =
        step_idx >= base.dense_first_steps && step_idx + base.dense_last_steps < total_steps;
    if in_sparse_window {
        step_policy.dense_first_steps = 0;
        step_policy.dense_last_steps = 0;
    } else {
        step_policy.dense_first_steps = 1;
        step_policy.dense_last_steps = 0;
    }
    step_policy
}

#[allow(clippy::too_many_arguments)]
async fn run_upscale_denoise_pass<'r>(
    req: &mut Request<'r>,
    meta: &H3VideoSessionMeta,
    adapters: &H3RequestAdapterBundle,
    packed_plan: &mut Ref2VaPackedPlan,
    schedule: &H3DualSchedule,
    video_latents: Vec<f32>,
    audio_latents: Vec<f32>,
    hs_dev: &Tensor<'r>,
    attn_policy: &AttentionPolicy,
    report_steps: bool,
) -> AuthorResult<Option<Vec<f32>>> {
    packed_plan.video_latents = video_latents;
    packed_plan.audio_latents = audio_latents;
    packed_plan.build_timestep_plan(schedule).map_err(|e| invalid_op("build_timestep_plan", e))?;
    let adaln_src = resolve_adaln_source_on_request(
        req,
        meta,
        adapters.adaln_tables.clone(),
        adapters.adaln_curves.as_deref(),
        packed_plan,
        schedule,
    )
    .await?;
    let out = denoise_h3_ref2va_on_request(
        req, &meta.model_cfg, packed_plan, schedule, H3TextCondInput::Device(hs_dev), None,
        &adaln_src, attn_policy, &meta.outlier_key_blocks, meta.block_norm_weights.as_deref(),
        report_steps,
    ).await?;
    Ok(out.map(|o| o.target_video_f32))
}

async fn run_h3_upscale_denoise_and_decode<'r>(
    req: &mut Request<'r>,
    meta: &H3VideoSessionMeta,
    adapters: &H3RequestAdapterBundle,
    attn_policy: &AttentionPolicy,
    up_req: &MinimaxH3UpscaleRequest,
    dplan: DistributedPlan<H3UpscalePlanMeta>,
    mut leader_local: Option<H3UpscaleLeaderLocal<'r>>,
) -> AuthorResult<MinimaxH3ExecOutput> {
    let H3UpscalePlanMeta { plan, token_tags, latent_frames, target_lat_h, target_lat_w, win_pix_frames } = dplan.meta;
    if dplan.tensors.len() != 2 {
        return Err(invalid_op("execute_minimax_h3_upscale", format!("expected 2 plan tensors, got {}", dplan.tensors.len())));
    }
    let (silent_audio_rows, video_rows) = (dplan.tensors[0].to_f32()?, dplan.tensors[1].to_f32()?);
    let (is_leader, is_distributed) = (req.distributed().is_leader(), req.distributed().is_distributed());
    let hs_dev = req
        .distributed()
        .broadcast_device_tensor(leader_local.as_mut().and_then(|l| l.hs_dev.take()), Some(DType::Bf16))
        .await?;

    let v_channels = meta.model_cfg.in_channels as usize;
    let frame_stride = (target_lat_h / 2) * (target_lat_w / 2) * (meta.model_cfg.video_patch_dim() as usize);
    let ((comp_h, comp_w), (kept_h, kept_w)) = (plan.computed_hw, plan.kept_hw);
    // Every window has the same rows; only their values and timesteps differ.
    let cfg = &meta.model_cfg;
    let mut packed_plan = Ref2VaPackedPlan::build(
        &token_tags, &[], comp_w, comp_h, win_pix_frames,
        [cfg.patch_size[0] as u32, cfg.patch_size[1] as u32, cfg.patch_size[2] as u32],
        cfg.video_patch_dim() as usize, cfg.audio_in_channels as usize,
    ).map_err(|e| invalid_op("Ref2VaPackedPlan::build", e))?;
    if is_leader {
        log_step_tokens(up_req.counted_tokens, &packed_plan, token_tags.len());
        req.stage("denoising");
    }

    let refined_rows = if plan.windows.len() == 1 {
        let schedule = H3DualSchedule::upscale_2k(&plan).map_err(|e| invalid_op("H3DualSchedule::upscale_2k", e))?;
        run_upscale_denoise_pass(
            req, meta, adapters, &mut packed_plan,
            &schedule, video_rows, silent_audio_rows, &hs_dev, attn_policy, is_leader,
        ).await?
    } else {
        let total_steps = plan.num_steps();
        let mut cur_rows = video_rows;
        for step_idx in 0..total_steps {
            req.check_cancelled()?;
            let step_sched = H3DualSchedule::upscale_2k_step(&plan, step_idx)
                .map_err(|e| invalid_op("H3DualSchedule::upscale_2k_step", e))?;
            let step_policy = upscale_window_step_attention_policy(attn_policy, step_idx, total_steps);
            let mut win_outputs = Vec::with_capacity(plan.windows.len());
            for win in &plan.windows {
                let (lo, hi) = (win.start_frame * frame_stride, (win.start_frame + win.num_frames) * frame_stride);
                if let Some(out) = run_upscale_denoise_pass(
                    req, meta, adapters, &mut packed_plan,
                    &step_sched, cur_rows[lo..hi].to_vec(), silent_audio_rows.clone(), &hs_dev, &step_policy, false,
                ).await? {
                    win_outputs.push(out);
                }
            }
            if is_leader {
                let slices: Vec<&[f32]> = win_outputs.iter().map(Vec::as_slice).collect();
                cur_rows = blend_temporal_windows(&plan.windows, &slices, latent_frames, frame_stride)
                    .map_err(|e| invalid_op("blend_temporal_windows", e))?;
                req.progress(step_idx + 1, total_steps, "denoising");
            }
            if is_distributed && step_idx + 1 < total_steps {
                let expected_len = latent_frames * frame_stride;
                let r0 = is_leader
                    .then(|| HostTensor::from_f32(&cur_rows, [expected_len]).map(|t| vec![t]))
                    .transpose()?;
                let synced = req.distributed().broadcast_tensors(r0)?;
                if !is_leader {
                    if synced.len() != 1 || synced[0].shape() != [expected_len] {
                        return Err(AuthorError::InvalidShape {
                            op: "upscale_step_sync".into(),
                            detail: format!(
                                "unexpected synced video_rows shapes {:?} (expected [{expected_len}])",
                                synced.iter().map(|t| t.shape()).collect::<Vec<_>>()
                            ),
                        });
                    }
                    cur_rows = synced[0].to_f32()?;
                }
            }
            req.maybe_yield(step_idx, total_steps)?;
        }
        is_leader.then_some(cur_rows)
    };

    if !is_leader {
        req.check_cancelled()?;
        decode_h3_video_tiled_to_mp4(req, meta, None, &mut (), |_| {}, |_, ch| Ok(ch)).await?;
        req.check_cancelled()?;
        return Ok(MinimaxH3ExecOutput::follower_completed(0));
    }

    let video_rows = refined_rows.ok_or_else(|| invalid_op("upscale_2k", "H3 2K upscale rank 0 denoise returned None"))?;
    let local = leader_local.ok_or_else(|| invalid_op("execute_minimax_h3_upscale", "missing rank-0 local state"))?;
    if let Some((bad_idx, bad_val)) = video_rows.iter().copied().enumerate().find(|&(_, v)| !v.is_finite()) {
        return Err(invalid_op("upscale_finite_check", format!("non-finite refined video latent ({bad_val}) at {bad_idx}")));
    }
    let refined_ncthw = unpatchify_video_latents(&video_rows, v_channels, latent_frames, target_lat_h, target_lat_w)
        .map_err(|e| invalid_op("unpatchify_video_latents", e))?;

    req.stage("decoding");
    let out_mp4_path = local.work_dir.join("minimax-h3-upscale.mp4");
    let color_range = match local.src.color_range.as_deref() {
        Some("pc") => VideoColorRange::Full,
        _ => VideoColorRange::Limited,
    };
    let mp4_cfg = Mp4StreamWriterConfig::new(&out_mp4_path, kept_w, kept_h)
        .with_metadata_tag("title", "cozy-runtime minimax-h3/upscale")
        .for_keeping()
        .with_color_range(color_range)
        .with_fps_rational(local.src.fps.0, local.src.fps.1);
    let target_frames = local.src.orig_frames.max(1);
    let sink = DistributedMp4Sink::new(mp4_cfg)
        .with_audio(local.src.audio_stereo.as_ref().map(|(l, r)| (l.as_slice(), r.as_slice())))
        .with_frame_range(0, target_frames);
    let summary = decode_h3_video_tiled_to_mp4(
        req,
        meta,
        Some((&refined_ncthw, [1, v_channels, latent_frames, target_lat_h, target_lat_w], sink)),
        &mut (),
        |_| {},
        |_, chunk| {
            let cropped = center_crop_rgb8_frames(
                &chunk.data,
                chunk.num_frames,
                chunk.width,
                chunk.height,
                kept_w as usize,
                kept_h as usize,
            );
            Ok(Rgb8FrameChunk {
                num_frames: chunk.num_frames,
                width: kept_w as usize,
                height: kept_h as usize,
                data: cropped,
            })
        },
    )
    .await?
    .ok_or_else(|| invalid_op("decode_h3_video_tiled_to_mp4", "rank 0 missing MP4 summary"))?;
    let mp4_bytes = fs::read(&out_mp4_path).map_err(|e| invalid_op("read_upscale_mp4", e))?;
    req.progress(1, 1, "decoding");

    Ok(MinimaxH3ExecOutput {
        mp4_bytes,
        has_audio: summary.has_audio,
        audio_sample_rate: H3_AUDIO_SAMPLING_RATE,
        width: kept_w,
        height: kept_h,
        num_frames: summary.frames_written as u32,
        fps: local.src.fps,
        duration_s: (summary.frames_written as f64) / RationalFps::new(local.src.fps.0, local.src.fps.1).as_f64(),
        effective_prompt: local.effective_prompt,
        steps: plan.num_steps(),
        seed: local.seed,
        adapter_names: adapters.applied_names.clone(),
        warnings: local.warnings,
        upscale_resolution: Some(up_req.resolution),
        upscale_strength: Some(up_req.strength),
        ..Default::default()
    })
}

/// Execute `minimax-h3/upscale` (NVIDIA Open-H3-Regenerate-2K) on ONE unified [`Request<'_>`].
pub async fn execute_minimax_h3_upscale_on_request<'r>(
    req: &mut Request<'r>,
    up_req: &MinimaxH3UpscaleRequest,
) -> AuthorResult<MinimaxH3ExecOutput> {
    req.check_cancelled()?;
    let meta = req
        .host_resource::<H3VideoSessionMeta>(H3_VIDEO_META_RESOURCE_KEY)
        .ok_or_else(|| invalid_op("execute_minimax_h3_upscale", "missing mounted H3VideoSessionMeta host resource"))?;
    let adapters = req
        .host_resource::<H3RequestAdapterBundle>(H3_ADAPTER_BUNDLE_RESOURCE_KEY)
        .map(|a| (*a).clone())
        .unwrap_or_default();
    let attn_policy = req.attention_policy(AttentionPolicyRequest::Sparse {
        schedule: h3_upscale_sparse_schedule,
        override_backend: up_req.attention_backend,
    })?;
    let run_res = req
        .distributed()
        .leader_prepare_then_run(
            async |req| prepare_h3_upscale_on_request(req, &meta, up_req).await,
            async |req, dplan, local| {
                run_h3_upscale_denoise_and_decode(req, &meta, &adapters, &attn_policy, up_req, dplan, local).await
            },
        )
        .await?;
    Ok(match run_res {
        DistributedRun::Leader(out) => out,
        DistributedRun::FollowerDone => MinimaxH3ExecOutput::follower_completed(0),
    })
}
