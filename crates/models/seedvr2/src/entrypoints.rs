//! Pure-Rust typed `#[entrypoint]`s (`upscale` and `upscale_image`) + `TypedEntrypointPackage`
//! for `_/seedvr2` (`bytedance-seed/seedvr2-7b@0.1.1`).

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, mpsc};
use std::thread;

use cozy_model_catalog::models::seedvr2::{SPEC as SEEDVR2_SPEC, UpscaleImageInput, UpscaleInput};
use cozy_plugin_spec::StagedMedia;
use serde_json::{Value, json};
use strassen::DenoiseGeometry;
use strassen::adapter::ModelWorkload;
use strassen::author::CheckpointWeightStore;
use strassen::prelude::*;
use strassen_media::mux::{
    DecodedAudioStereoF32, Mp4AudioConfig, Mp4Reader, Mp4StreamWriter, Mp4StreamWriterConfig,
};
use strassen_model::{
    BoundaryWirePolicy, EntrypointMountPlan, EntrypointPrepareHints, EntrypointSlotMount,
    ModelError, Result as ModelResult, SlotMountKind, TypedEntrypointPackage, TypedPrepareCtx,
    WarmSessionKeySpec, WeightSlots, align_checkpoint_tensors_on_store,
};
use tensorfs::format::Dtype as CozyDtype;
use tensorfs::store::Checkpoint;

use crate::color::ColorCorrection;
use crate::config::{
    CONDITIONING_COMPONENT_NAME, DIT_COMPONENT_NAME, SeedVr2Config, SeedVr2DitConfig,
    SeedVr2VaeConfig, VAE_COMPONENT_NAME, looks_like_seedvr2_conditioning_component,
    looks_like_seedvr2_dit_component, looks_like_seedvr2_vae_component,
};
use crate::dit::dit_precompute_static;
use crate::pipeline::{
    AspectRatio, Resolution, RestoreOptions, RgbFrame, output_sizes, picture_size,
    resize_lanczos3_interleaved, restore_window, upscale_video_frames,
};

const INPUT_IMAGE_ARTIFACT_ID: &str = "input_image";

fn media_author_err(err: impl std::fmt::Display) -> AuthorError {
    AuthorError::Strassen(strassen::Error::Runtime(err.to_string()))
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

fn parse_aspect_ratio(raw: &str) -> ModelResult<Option<AspectRatio>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed == "16:9" {
        return Ok(Some(AspectRatio::Ratio16x9));
    }
    let (aw, ah) = strassen_media::aspect::parse_aspect_pair(trimmed).map_err(|e| {
        ModelError::InvalidInput(format!("invalid seedvr2 `aspect_ratio` {raw:?}: {e}"))
    })?;
    let ratio = aw / ah;
    if !ratio.is_finite() || !(0.25..=4.0).contains(&ratio) {
        return Err(ModelError::InvalidInput(format!(
            "unsupported seedvr2 `aspect_ratio` {raw:?} (ratio {ratio:.3} must be in 1:4..=4:1)"
        )));
    }
    let (nw, nh) = if aw <= 10_000.0 && ah <= 10_000.0 {
        (aw, ah)
    } else {
        (ratio, 1.0)
    };
    let ws = (nw * 1000.0).round() as u64;
    let hs = (nh * 1000.0).round() as u64;
    let g = gcd_u64(ws.max(1), hs.max(1));
    let w_u32 = u32::try_from((ws / g).max(1))
        .map_err(|_| ModelError::InvalidInput("seedvr2 aspect_ratio width overflow".into()))?;
    let h_u32 = u32::try_from((hs / g).max(1))
        .map_err(|_| ModelError::InvalidInput("seedvr2 aspect_ratio height overflow".into()))?;
    if w_u32 == 16 && h_u32 == 9 {
        Ok(Some(AspectRatio::Ratio16x9))
    } else {
        Ok(Some(AspectRatio::Custom(w_u32, h_u32)))
    }
}

fn select_aac_sample_rate(src_sr: Option<u32>) -> u32 {
    const AAC_RATES: [u32; 9] = [
        8_000, 11_025, 12_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000,
    ];
    match src_sr {
        Some(sr) if AAC_RATES.contains(&sr) => sr,
        _ => 48_000,
    }
}

fn apply_mux_fps(
    cfg: Mp4StreamWriterConfig,
    fps: f64,
    fps_rational: Option<(u32, u32)>,
) -> (Mp4StreamWriterConfig, f64) {
    match fps_rational {
        Some((num, den)) if num > 0 && den > 0 => (
            cfg.with_fps_rational(num, den),
            f64::from(num) / f64::from(den),
        ),
        _ => {
            let rounded = fps.round().clamp(1.0, 240.0) as u32;
            (cfg.with_fps(rounded), f64::from(rounded))
        }
    }
}

struct DecodedVideo {
    frames: Vec<RgbFrame>,
    fps: f64,
    fps_rational: Option<(u32, u32)>,
    audio: Option<DecodedAudioStereoF32>,
}

fn decode_staged_video(media: &StagedMedia) -> AuthorResult<DecodedVideo> {
    let path = media
        .resolved()
        .and_then(|r| r.path())
        .ok_or_else(|| AuthorError::InvalidOp {
            op: "seedvr2::decode_staged_video".into(),
            detail: format!("staged video `{}` has no resolved file path", media.id()),
        })?;
    let (probe, decoded) = Mp4Reader::probe_and_read_video_frames_rgb8(path, 0, None).map_err(|e| {
        AuthorError::Strassen(strassen::Error::Config(format!(
            "failed to decode seedvr2 input {}: {e}",
            path.display()
        )))
    })?;
    let w = decoded.width as usize;
    let h = decoded.height as usize;
    let frame_bytes = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| AuthorError::InvalidShape {
            op: "seedvr2::decode_staged_video".into(),
            detail: "decoded video frame byte overflow".into(),
        })?;
    let mut frames = Vec::with_capacity(decoded.frame_count);
    if frame_bytes > 0 {
        for slice in decoded.data.chunks_exact(frame_bytes) {
            frames.push(RgbFrame::new(w, h, slice.to_vec()).map_err(AuthorError::Strassen)?);
        }
    }
    let fps_rational =
        (probe.fps_num > 0 && probe.fps_den > 0).then_some((probe.fps_num, probe.fps_den));
    let fps = if probe.fps().is_finite() && probe.fps() > 0.0 {
        probe.fps()
    } else {
        24.0
    };
    let audio = if probe.has_audio {
        let sr = select_aac_sample_rate(probe.audio_sample_rate);
        let decoded_audio = Mp4Reader::read_audio_stereo_f32(path, sr, None, None).map_err(|e| {
            AuthorError::Strassen(strassen::Error::Config(format!(
                "failed to decode seedvr2 audio {}: {e}",
                path.display()
            )))
        })?;
        (!decoded_audio.left.is_empty()).then_some(decoded_audio)
    } else {
        None
    };
    Ok(DecodedVideo {
        frames,
        fps,
        fps_rational,
        audio,
    })
}

#[derive(Debug, Clone)]
struct PreparedUpscaleVideo {
    resolution: Resolution,
    aspect_ratio: Option<AspectRatio>,
    seed: u64,
    batch_size: Option<usize>,
    uniform_batch_size: bool,
    temporal_overlap: usize,
    prepend_frames: usize,
    color_correction: ColorCorrection,
    input_noise_scale: f32,
    latent_noise_scale: f32,
}

#[derive(Debug, Clone)]
struct PreparedUpscaleImage {
    resolution: Resolution,
    seed: u64,
    color_correction: ColorCorrection,
    input_noise_scale: f32,
    latent_noise_scale: f32,
}

/// Typed `#[entrypoint(package = "_/seedvr2")]` video restoration & upscaling entrypoint.
#[entrypoint(package = "_/seedvr2")]
async fn upscale(req: &mut Request<'_>, input: UpscaleInput) -> AuthorResult<Video> {
    req.check_cancelled()?;
    let plan = req
        .prepared::<PreparedUpscaleVideo>()
        .ok_or_else(|| AuthorError::InvalidOp {
            op: "seedvr2::upscale".into(),
            detail: "missing PreparedUpscaleVideo prepared state".into(),
        })?;
    let cfg: SeedVr2Config = req.config(DIT_COMPONENT_NAME)?;
    cfg.validate().map_err(AuthorError::Strassen)?;

    req.stage("decoding video");
    let DecodedVideo {
        frames,
        fps,
        fps_rational,
        audio,
    } = decode_staged_video(&input.video)?;
    let n_frames = frames.len();
    if n_frames == 0 {
        return Err(AuthorError::InvalidOp {
            op: "seedvr2::upscale".into(),
            detail: "input video contains zero frames".into(),
        });
    }
    let src_w = frames[0].width;
    let src_h = frames[0].height;
    let (_, (canvas_w, canvas_h)) =
        output_sizes(src_w, src_h, plan.resolution, plan.aspect_ratio)
            .map_err(AuthorError::Strassen)?;

    let tmp_dir = tempfile::tempdir().map_err(media_author_err)?;
    let mp4_path = tmp_dir.path().join("seedvr2_out.mp4");
    let (mut mux_cfg, exact_fps) = apply_mux_fps(
        Mp4StreamWriterConfig::new(&mp4_path, canvas_w as u32, canvas_h as u32)
            .with_preset("ultrafast"),
        fps,
        fps_rational,
    );
    let max_audio = |sr: u32| -> usize {
        ((n_frames as f64 / exact_fps) * f64::from(sr))
            .round()
            .max(0.0) as usize
    };
    let active_audio = audio.filter(|a| !a.left.is_empty() && max_audio(a.sample_rate) > 0);
    mux_cfg = match active_audio {
        Some(ref a) => mux_cfg.with_audio(Some(Mp4AudioConfig {
            sample_rate: a.sample_rate,
            channels: 2,
            bitrate_kbps: 192,
        })),
        None => mux_cfg.with_silent(),
    };
    let has_audio = active_audio.is_some();
    let mux_audio = active_audio.map(|a| {
        let cap = max_audio(a.sample_rate);
        let len = a.left.len().min(a.right.len()).min(cap);
        (a.left[..len].to_vec(), a.right[..len].to_vec())
    });

    let (tx, rx) = mpsc::sync_channel::<Option<Vec<u8>>>(8);
    let mp4_path_c = mp4_path.clone();
    let mux_handle = thread::spawn(move || -> AuthorResult<Vec<u8>> {
        let mut writer = Mp4StreamWriter::start(mux_cfg).map_err(media_author_err)?;
        let mut commit = false;
        while let Ok(msg) = rx.recv() {
            match msg {
                Some(rgb) => writer.push_rgb8_chunk(&rgb, 1).map_err(media_author_err)?,
                None => {
                    commit = true;
                    break;
                }
            }
        }
        if !commit {
            return Ok(Vec::new());
        }
        if let Some((left, right)) = mux_audio {
            writer
                .push_audio_stereo_f32(&left, &right)
                .map_err(media_author_err)?;
        }
        writer.finish().map_err(media_author_err)?;
        std::fs::read(&mp4_path_c).map_err(media_author_err)
    });

    let mut frame_idx = 0usize;
    let mut send_failed = false;
    let restore_opts = RestoreOptions {
        seed: plan.seed,
        color_correction: plan.color_correction,
        input_noise_scale: plan.input_noise_scale,
        latent_noise_scale: plan.latent_noise_scale,
    };

    let up_res = upscale_video_frames(
        req,
        &cfg,
        &frames,
        plan.resolution,
        plan.aspect_ratio,
        plan.batch_size,
        plan.uniform_batch_size,
        plan.temporal_overlap,
        plan.prepend_frames,
        restore_opts,
        DType::Bf16,
        |frame| {
            frame_idx += 1;
            if tx.send(Some(frame.rgb)).is_err() {
                send_failed = true;
                return Err(AuthorError::Strassen(strassen::Error::Runtime(
                    "MP4 mux worker exited unexpectedly".into(),
                )));
            }
            Ok(())
        },
    )
    .await;

    let (out_w, out_h, warnings) = match up_res {
        Ok(res) => res,
        Err(err) => {
            drop(tx);
            let mux_res = mux_handle.join();
            if send_failed
                && let Ok(Err(mux_err)) = mux_res
            {
                return Err(mux_err);
            }
            return Err(err);
        }
    };

    if let Err(err) = req.check_cancelled() {
        drop(tx);
        let _ = mux_handle.join();
        return Err(err);
    }
    req.stage("muxing");
    let _ = tx.send(None);
    drop(tx);
    let mp4_bytes = mux_handle.join().map_err(|_| {
        AuthorError::Strassen(strassen::Error::Runtime("MP4 mux worker panicked".into()))
    })??;
    req.progress(1, 1, "");

    let rat_fps = match fps_rational {
        Some((num, den)) if num > 0 && den > 0 => RationalFps::new(num, den),
        _ => RationalFps::new(exact_fps.round().clamp(1.0, 240.0) as u32, 1),
    };
    let total_frames = frame_idx as u32;
    let video_meta = BTreeMap::from([
        ("has_audio".into(), json!(has_audio)),
        ("num_frames".into(), json!(total_frames)),
        ("fps".into(), json!(exact_fps)),
        ("seed".into(), json!(plan.seed)),
    ]);
    let output_meta = BTreeMap::from([
        ("resolution".into(), json!(plan.resolution.as_str())),
        ("warnings".into(), json!(warnings)),
        ("width".into(), json!(out_w)),
        ("height".into(), json!(out_h)),
        ("num_frames".into(), json!(total_frames)),
        ("frame_count".into(), json!(total_frames)),
        ("fps".into(), json!(exact_fps)),
        ("seed".into(), json!(plan.seed)),
    ]);

    req.emit_encoded_video(EncodedVideoOutput {
        bytes: mp4_bytes,
        media_type: "video/mp4".into(),
        width: out_w as u32,
        height: out_h as u32,
        fps: rat_fps,
        frame_count: total_frames,
        has_audio,
        video_meta,
        output_meta,
        model_override: None,
        sidecars: Vec::new(),
    })
}

/// Typed `#[entrypoint(package = "_/seedvr2")]` single-image restoration & upscaling entrypoint,
/// preserving RGBA alpha cleanly (`Owner decision 2026-12-23`, `xs-288`).
#[entrypoint(package = "_/seedvr2")]
async fn upscale_image(req: &mut Request<'_>, _input: UpscaleImageInput) -> AuthorResult<Image> {
    req.check_cancelled()?;
    let plan = req
        .prepared::<PreparedUpscaleImage>()
        .ok_or_else(|| AuthorError::InvalidOp {
            op: "seedvr2::upscale_image".into(),
            detail: "missing PreparedUpscaleImage prepared state".into(),
        })?;
    let cfg: SeedVr2Config = req.config(DIT_COMPONENT_NAME)?;
    cfg.validate().map_err(AuthorError::Strassen)?;

    req.stage("reading picture");
    let img_handle = req.staged_image(INPUT_IMAGE_ARTIFACT_ID)?;
    let host_img = req.open_image(&img_handle).await?;
    let (iw, ih) = (host_img.width() as usize, host_img.height() as usize);
    let rgba_bytes = host_img.to_rgba8()?;
    let in_px = iw * ih;
    let mut rgb_data = Vec::with_capacity(in_px * 3);
    let mut alpha_plane = Vec::with_capacity(in_px);
    let mut has_alpha = false;
    for chunk in rgba_bytes.as_chunks::<4>().0 {
        rgb_data.extend_from_slice(&chunk[..3]);
        alpha_plane.push(chunk[3]);
        if chunk[3] < 255 {
            has_alpha = true;
        }
    }

    let (target_w, target_h) =
        picture_size(iw, ih, plan.resolution).map_err(AuthorError::Strassen)?;
    let src_frame = RgbFrame::new(iw, ih, rgb_data).map_err(AuthorError::Strassen)?;

    let static_state = dit_precompute_static(req, &cfg.dit, DType::Bf16).await?;
    let mut restored = restore_window(
        req,
        &cfg,
        &static_state,
        &[src_frame],
        target_w,
        target_h,
        RestoreOptions {
            seed: plan.seed,
            color_correction: plan.color_correction,
            input_noise_scale: plan.input_noise_scale,
            latent_noise_scale: plan.latent_noise_scale,
        },
        DType::Bf16,
    )
    .await?;
    let out_rgb = restored.pop().ok_or_else(|| {
        AuthorError::Strassen(strassen::Error::Runtime("restore_window returned empty".into()))
    })?;

    req.check_cancelled()?;
    req.stage("saving picture");
    let resized_alpha = has_alpha
        .then(|| {
            resize_lanczos3_interleaved(&alpha_plane, iw, ih, target_w, target_h, 1)
                .map_err(AuthorError::Strassen)
        })
        .transpose()?;
    let px = target_w * target_h;
    let mut out_rgba = vec![255u8; px * 4];
    for i in 0..px {
        out_rgba[i * 4] = out_rgb.rgb[i * 3];
        out_rgba[i * 4 + 1] = out_rgb.rgb[i * 3 + 1];
        out_rgba[i * 4 + 2] = out_rgb.rgb[i * 3 + 2];
        if let Some(ref a) = resized_alpha {
            out_rgba[i * 4 + 3] = a[i];
        }
    }

    req.set_output_meta("resolution", json!(plan.resolution.as_str()));
    req.set_output_meta("width", json!(target_w));
    req.set_output_meta("height", json!(target_h));
    req.set_output_meta("seed", json!(plan.seed));

    let host_out = HostImage::from_rgba8(target_w as u32, target_h as u32, out_rgba)?;
    req.image_from_host(host_out, &ImageEncode::rgba_png())
        .await
}

// ============================================================================
// Pure-Rust Weight Mounting, Synthetic Weights & Declarative Package
// ============================================================================

fn find_component(
    primary: &Arc<Checkpoint>,
    preferred_slot: Option<&Arc<Checkpoint>>,
    all: &[Arc<Checkpoint>],
    preferred_name: &str,
    pred: fn(&tensorfs::format::Component) -> bool,
) -> Option<(Arc<Checkpoint>, String)> {
    let check = |ck: &Arc<Checkpoint>| -> Option<String> {
        if let Some(c) = ck.header().component(preferred_name)
            && pred(c)
        {
            return Some(c.name.clone());
        }
        ck.header()
            .components()
            .iter()
            .find(|c| pred(c))
            .map(|c| c.name.clone())
    };
    if let Some(ck) = preferred_slot
        && let Some(n) = check(ck)
    {
        return Some((Arc::clone(ck), n));
    }
    if let Some(n) = check(primary) {
        return Some((Arc::clone(primary), n));
    }
    for ck in all {
        if let Some(n) = check(ck) {
            return Some((Arc::clone(ck), n));
        }
    }
    None
}

/// Mount `dit` (`F16`/`F32` -> `BF16`, preserving `int8.convrot` quantized weights untouched),
/// `vae` (native `F16`, aligning any `F32`/`BF16` to `F16`), and `conditioning` (`BF16`) onto
/// `store`.
pub fn mount_seedvr2_checkpoints(
    store: &CheckpointWeightStore,
    slots: &WeightSlots,
    slot_configs: &mut BTreeMap<String, Value>,
) -> ModelResult<()> {
    let primary = slots
        .checkpoint("model")
        .or_else(|| slots.checkpoint("dit"))
        .or_else(|| slots.checkpoint("primary"))
        .ok_or_else(|| ModelError::Weights("seedvr2 requires a bound `model` checkpoint".into()))?;
    let all = slots.all_checkpoints();

    let (dit_ck, dit_name) = find_component(
        primary,
        slots.checkpoint(DIT_COMPONENT_NAME),
        &all,
        DIT_COMPONENT_NAME,
        looks_like_seedvr2_dit_component,
    )
    .ok_or_else(|| ModelError::Weights("seedvr2 checkpoint missing `dit` (NaDiT) component".into()))?;
    let (vae_ck, vae_name) = find_component(
        primary,
        slots.checkpoint(VAE_COMPONENT_NAME),
        &all,
        VAE_COMPONENT_NAME,
        looks_like_seedvr2_vae_component,
    )
    .ok_or_else(|| ModelError::Weights("seedvr2 checkpoint missing `vae` component".into()))?;
    let (cond_ck, cond_name) = find_component(
        primary,
        slots.checkpoint(CONDITIONING_COMPONENT_NAME),
        &all,
        CONDITIONING_COMPONENT_NAME,
        looks_like_seedvr2_conditioning_component,
    )
    .ok_or_else(|| ModelError::Weights("seedvr2 checkpoint missing `conditioning` component".into()))?;

    let dit_comp = dit_ck
        .component(&dit_name)
        .map_err(|e| ModelError::Weights(e.to_string()))?;
    let vae_comp = vae_ck
        .component(&vae_name)
        .map_err(|e| ModelError::Weights(e.to_string()))?;
    let cond_comp = cond_ck
        .component(&cond_name)
        .map_err(|e| ModelError::Weights(e.to_string()))?;

    let dit_cfg = SeedVr2DitConfig::from_component(dit_comp, Some(cond_comp))?;
    let vae_cfg = SeedVr2VaeConfig::from_component(vae_comp)?;
    let cfg = SeedVr2Config {
        dit: dit_cfg,
        vae: vae_cfg,
    };
    cfg.validate()?;

    store
        .mount_checkpoint(DIT_COMPONENT_NAME, Arc::clone(&dit_ck), &dit_name)
        .map_err(|e| ModelError::Weights(format!("mount seedvr2 dit: {e}")))?;
    align_checkpoint_tensors_on_store(store, DIT_COMPONENT_NAME, &dit_ck, &dit_name, |meta| {
        matches!(meta.dtype, CozyDtype::F32 | CozyDtype::F16).then_some(CozyDtype::BF16)
    })?;

    store
        .mount_checkpoint(VAE_COMPONENT_NAME, Arc::clone(&vae_ck), &vae_name)
        .map_err(|e| ModelError::Weights(format!("mount seedvr2 vae: {e}")))?;
    align_checkpoint_tensors_on_store(store, VAE_COMPONENT_NAME, &vae_ck, &vae_name, |meta| {
        matches!(meta.dtype, CozyDtype::F32 | CozyDtype::BF16).then_some(CozyDtype::F16)
    })?;

    store
        .mount_checkpoint(CONDITIONING_COMPONENT_NAME, Arc::clone(&cond_ck), &cond_name)
        .map_err(|e| ModelError::Weights(format!("mount seedvr2 conditioning: {e}")))?;
    align_checkpoint_tensors_on_store(
        store,
        CONDITIONING_COMPONENT_NAME,
        &cond_ck,
        &cond_name,
        |meta| matches!(meta.dtype, CozyDtype::F32 | CozyDtype::F16).then_some(CozyDtype::BF16),
    )?;

    let cfg_json = serde_json::to_value(&cfg)
        .map_err(|e| ModelError::Weights(format!("serialize SeedVr2Config: {e}")))?;
    slot_configs.insert(DIT_COMPONENT_NAME.to_owned(), cfg_json.clone());
    slot_configs.insert(VAE_COMPONENT_NAME.to_owned(), cfg_json);
    Ok(())
}

/// Populate deterministic synthetic weights for `dit`, `vae`, and `conditioning` into `store`
/// for offline CPU tests and live CUDA-vs-CPU parity verification.
pub fn populate_synthetic_seedvr2_weights(
    store: &CheckpointWeightStore,
    cfg: &SeedVr2Config,
    seed: u64,
) -> strassen::Result<()> {
    cfg.validate()?;
    let fill = |slot: &str, specs: Vec<(String, Vec<usize>, DType)>, salt: u64| -> strassen::Result<()> {
        for (idx, (key, shape, dt)) in specs.into_iter().enumerate() {
            let numel: usize = shape.iter().product();
            let is_norm_w = (key.contains("norm") && key.ends_with(".weight"))
                || key.ends_with("_scale");
            let vals: Vec<f32> = (0..numel)
                .map(|j| {
                    if is_norm_w {
                        1.0
                    } else if key.ends_with("_shift") || key.ends_with("_gate") || key.ends_with(".bias") {
                        0.0
                    } else {
                        let mut z = seed
                            .wrapping_add(salt)
                            .wrapping_add((idx as u64).wrapping_mul(0x9e37_79b9))
                            .wrapping_add(j as u64);
                        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                        let u = ((z >> 40) as f32) / ((1u32 << 24) as f32);
                        (u - 0.5) * 0.04
                    }
                })
                .collect();
            let res = match dt {
                DType::Bf16 => store.insert_bf16(slot, &key, shape, &vals),
                DType::Fp16 => store.insert_f16(slot, &key, shape, &vals),
                DType::F32 => store.insert_f32(slot, &key, shape, &vals),
                other => {
                    return Err(strassen::Error::Config(format!(
                        "unsupported synthetic seedvr2 dtype {other}"
                    )));
                }
            };
            res.map_err(|e| strassen::Error::Runtime(e.to_string()))?;
        }
        Ok(())
    };
    fill(DIT_COMPONENT_NAME, cfg.dit.weight_specs(DType::Bf16)?, 0x101)?;
    fill(VAE_COMPONENT_NAME, cfg.vae.weight_specs(DType::Fp16)?, 0x202)?;
    fill(
        CONDITIONING_COMPONENT_NAME,
        vec![
            ("positive".into(), vec![cfg.dit.text_tokens, cfg.dit.txt_in_dim], DType::Bf16),
            ("negative".into(), vec![cfg.dit.text_tokens, cfg.dit.txt_in_dim], DType::Bf16),
        ],
        0x303,
    )?;
    Ok(())
}

fn prepare_upscale_video(
    input: &UpscaleInput,
    ctx: &TypedPrepareCtx<'_>,
) -> ModelResult<EntrypointPrepareHints> {
    let resolution = Resolution::parse(&input.resolution).ok_or_else(|| {
        ModelError::InvalidInput(format!("unsupported seedvr2 resolution {:?}", input.resolution))
    })?;
    let color_correction = ColorCorrection::parse(&input.color_correction).ok_or_else(|| {
        ModelError::InvalidInput(format!(
            "unsupported seedvr2 color_correction {:?}",
            input.color_correction
        ))
    })?;
    let aspect_ratio = match &input.aspect_ratio {
        Some(ar) => parse_aspect_ratio(ar.as_str())?,
        None => None,
    };
    let batch_size = input.batch_size.map(|v| v.max(1) as usize);
    let temporal_overlap = input.temporal_overlap.clamp(0, 16) as usize;
    let prepend_frames = input.prepend_frames.clamp(0, 32) as usize;
    let input_noise_scale = (input.input_noise_scale as f32).clamp(0.0, 1.0);
    let latent_noise_scale = (input.latent_noise_scale as f32).clamp(0.0, 1.0);

    let probed = input
        .video
        .resolved()
        .and_then(|r| r.path())
        .and_then(|p: &Path| Mp4Reader::probe(p).ok());

    let (cw, ch) = probed
        .as_ref()
        .filter(|p| p.width > 0 && p.height > 0)
        .and_then(|p| output_sizes(p.width as usize, p.height as usize, resolution, aspect_ratio).ok())
        .map(|(_, canvas)| canvas)
        .unwrap_or_else(|| resolution.canvas_size());
    let mut hints = EntrypointPrepareHints::typed(ctx.entrypoint);
    let frames_hint = probed
        .as_ref()
        .and_then(|p| p.frame_count)
        .unwrap_or(25)
        .max(1) as u32;
    hints.geometry = Some(DenoiseGeometry::video(cw as u32, ch as u32, frames_hint));
    hints.steps_hint = 1;
    hints.output_meta.width = cw as u32;
    hints.output_meta.height = ch as u32;
    hints.output_meta.seed = input.seed;
    hints.output_meta.extra_doc_fields.insert(
        "resolution".into(),
        Value::String(resolution.as_str().to_owned()),
    );
    hints.set_feature("resolution", resolution.as_str());
    hints.set_feature("color_correction", color_correction.as_str());
    hints.set_feature("seed", input.seed);
    hints.set_prepared_state(PreparedUpscaleVideo {
        resolution,
        aspect_ratio,
        seed: input.seed,
        batch_size,
        uniform_batch_size: input.uniform_batch_size,
        temporal_overlap,
        prepend_frames,
        color_correction,
        input_noise_scale,
        latent_noise_scale,
    });
    Ok(hints)
}

fn prepare_upscale_image(
    input: &UpscaleImageInput,
    ctx: &TypedPrepareCtx<'_>,
) -> ModelResult<EntrypointPrepareHints> {
    let resolution = Resolution::parse(&input.resolution).ok_or_else(|| {
        ModelError::InvalidInput(format!("unsupported seedvr2 resolution {:?}", input.resolution))
    })?;
    let color_correction = ColorCorrection::parse(&input.color_correction).ok_or_else(|| {
        ModelError::InvalidInput(format!(
            "unsupported seedvr2 color_correction {:?}",
            input.color_correction
        ))
    })?;
    let input_noise_scale = (input.input_noise_scale as f32).clamp(0.0, 1.0);
    let latent_noise_scale = (input.latent_noise_scale as f32).clamp(0.0, 1.0);

    let mut hints = EntrypointPrepareHints::typed(ctx.entrypoint);
    let (probed_dims, _digest) =
        hints.stage_single_image(ctx.is_staged, INPUT_IMAGE_ARTIFACT_ID, &input.image)?;
    let (gw, gh) = probed_dims
        .and_then(|(w, h)| picture_size(w as usize, h as usize, resolution).ok())
        .unwrap_or_else(|| resolution.canvas_size());
    hints.geometry = Some(DenoiseGeometry::image(gw as u32, gh as u32));
    hints.steps_hint = 1;
    hints.output_meta.width = gw as u32;
    hints.output_meta.height = gh as u32;
    hints.output_meta.seed = input.seed;
    hints.output_meta.format = cozy_plugin_spec::ImageFormat::Png;
    hints.output_meta.has_alpha = true;
    hints.output_meta.single_image_result = true;
    hints.output_meta.extra_doc_fields.insert(
        "resolution".into(),
        Value::String(resolution.as_str().to_owned()),
    );
    hints.set_feature("resolution", resolution.as_str());
    hints.set_feature("color_correction", color_correction.as_str());
    hints.set_feature("seed", input.seed);
    hints.set_prepared_state(PreparedUpscaleImage {
        resolution,
        seed: input.seed,
        color_correction,
        input_noise_scale,
        latent_noise_scale,
    });
    Ok(hints)
}

fn seedvr2_mount_plan(weights: &WeightSlots) -> ModelResult<EntrypointMountPlan> {
    let primary = weights
        .checkpoint("model")
        .or_else(|| weights.checkpoint("dit"))
        .or_else(|| weights.checkpoint("primary"))
        .ok_or_else(|| ModelError::Weights("seedvr2 requires a bound `model` checkpoint".into()))?;
    let all = weights.all_checkpoints();
    let dit_sha = find_component(
        primary,
        weights.checkpoint(DIT_COMPONENT_NAME),
        &all,
        DIT_COMPONENT_NAME,
        looks_like_seedvr2_dit_component,
    )
    .map(|(ck, _)| ck.id().sha256.clone())
    .unwrap_or_else(|| primary.id().sha256.clone());
    let mut warm_key = WarmSessionKeySpec::new().with_primary_sha(dit_sha);
    if let Some((vae_ck, vae_name)) = find_component(
        primary,
        weights.checkpoint(VAE_COMPONENT_NAME),
        &all,
        VAE_COMPONENT_NAME,
        looks_like_seedvr2_vae_component,
    ) {
        warm_key = warm_key.with_vae_tag(format!("{}:{vae_name}", vae_ck.id().sha256));
    }
    if let Some((cond_ck, cond_name)) = find_component(
        primary,
        weights.checkpoint(CONDITIONING_COMPONENT_NAME),
        &all,
        CONDITIONING_COMPONENT_NAME,
        looks_like_seedvr2_conditioning_component,
    ) {
        warm_key = warm_key.with_flag(
            CONDITIONING_COMPONENT_NAME,
            format!("{}:{cond_name}", cond_ck.id().sha256),
        );
    }

    Ok(EntrypointMountPlan {
        default_slot: DIT_COMPONENT_NAME.into(),
        slots: vec![EntrypointSlotMount {
            slot_name: DIT_COMPONENT_NAME.into(),
            weight_slot: "model".into(),
            fallback_weight_slots: vec!["primary".into(), "dit".into()],
            required: true,
            kind: SlotMountKind::Custom {
                mount: Arc::new(|_engine, store, slots, slot_configs, _resources| {
                    mount_seedvr2_checkpoints(store, slots, slot_configs)
                }),
            },
        }],
        declared_roles: vec![
            DIT_COMPONENT_NAME.into(),
            VAE_COMPONENT_NAME.into(),
            CONDITIONING_COMPONENT_NAME.into(),
        ],
        warm_key: Some(warm_key),
        primary_quant_slot: Some(("model".into(), Some(DIT_COMPONENT_NAME.into()))),
        ..EntrypointMountPlan::default()
    })
}

/// Declarative typed [`TypedEntrypointPackage`] registering SeedVR2 7B's `#[entrypoint]`s
/// (`upscale` + `upscale_image`).
pub fn package() -> TypedEntrypointPackage {
    TypedEntrypointPackage::new(&SEEDVR2_SPEC)
        .with_entrypoint(&UPSCALE_REGISTRATION, prepare_upscale_video)
        .with_entrypoint(&UPSCALE_IMAGE_REGISTRATION, prepare_upscale_image)
        .with_workload(ModelWorkload::VideoDit)
        .with_wire_policy(BoundaryWirePolicy::strict())
        .with_resolve_alias(|_, ep, _| ep.trim().is_empty().then_some("upscale"))
        .with_mount_plan(|weights, _| seedvr2_mount_plan(weights))
}
