//! Strassen v1 [`ModelPlugin`] implementation for **RelayVSR** (`_/relayvsr`,
//! alias `_/relay-vsr`, `cr-409` Wave 4).
//!
//! Preserves 100% of production streaming video super-resolution behavior:
//! - [`RelayVsrPipeline`] (`WanVSR` 834-tensor one-step distilled Wan2.2-TI2V-5B keyframe denoiser
//!   + `FlashVSR` 200-tensor 32M GQA streaming decoder).
//! - MP4 frame decode honoring display-matrix rotation & exact rational FPS, audio track decode
//!   with duration-clamped AAC passthrough, overlapped streaming `Mp4StreamWriter` muxing, and
//!   sequential bypass path for already-at-resolution inputs.
//! - Cooperative cancellation, `StepYieldGate` preemption, `DryRunTape` Stage-1 activation quotes
//!   (zero hand-rolled VRAM formulas, `cr-415`), `GraphKey`, and `TapRecorder` (`cr-420`).

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use std::any::Any;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::{Arc, mpsc};

use cozy_model_catalog::models::relayvsr::{
    SPEC as RELAYVSR_SPEC, UpscaleInput, UpscaleInputFields,
};
use cozy_plugin_spec::{
    MediaKind, ModelInputs, ModelOutput, ModelSpec, StagedInputs, StagedMedia,
};
use serde_json::{Value, json};
#[cfg(feature = "cuda")]
use strassen::adapter::QuantPolicy;
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::graph_cache::{ExecutionRegime, GraphKey};
use strassen::plan::{DevicePrepPlan, DryRunTape, DynamicBound, OfflineUnknownResolver};
use strassen::tensor::{DType, Layout};
#[cfg(feature = "cuda")]
use strassen_model::open_component_loader;
use strassen::{DenoiseGeometry, Error as StrassenError, QuantLane, SmArch, WeightLoader};
use strassen_media::mux::{
    DecodedAudioStereoF32, Mp4AudioConfig, Mp4Reader, Mp4StreamWriter, Mp4StreamWriterConfig,
};
use strassen_model::NormalizedModelPlugin;
use strassen_model::plugin::DryRunOptions;
use strassen_model::{
    ModelError, ModelPlugin, ModelSession, PrepareMeta, PreparedInvocation, Result, RunCtx,
    WeightSlots,
};
use tensorfs::store::Checkpoint;

use crate::config::{
    FLASH_COMPONENT_NAME, FRAME_STRIDE, FlashVsrConfig, RelayVsrConfig, WAN_COMPONENT_NAME,
    WAN_LQ_UNSHUFFLE_FACTOR, WanVsrConfig, looks_like_flash_vsr_component,
};
use crate::flash_vsr::{FlashHistory, FlashVsr};
use crate::pipeline::{
    AspectRatio, MAX_WINDOW_SIZE, MIN_WINDOW_SIZE, RelayVsrPipeline, Resolution, RgbFrame,
    UpscaleOptions, output_sizes,
};
use crate::wan_vsr::WanVsr;

/// Optional inline RGB8 frames source for standalone CPU tests (never parsed from wire JSON).
#[derive(Debug, Clone)]
enum RelayVideoSource {
    Staged(StagedMedia),
    #[cfg(test)]
    InlineFrames {
        width: u32,
        height: u32,
        fps: f64,
        frames_rgb: Vec<Vec<u8>>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ProbedRelaySource { width: u32, height: u32, frame_count: Option<u64>, is_bypass: bool }

#[derive(Debug, Clone)]
struct NormalizedRelayVsrRequest {
    video: RelayVideoSource,
    resolution: Resolution,
    aspect_ratio: Option<AspectRatio>,
    window_size: usize,
    seed: u64,
    probed_source: Option<ProbedRelaySource>,
}

impl NormalizedRelayVsrRequest {
    fn options(&self) -> UpscaleOptions {
        UpscaleOptions {
            resolution: self.resolution,
            aspect_ratio: self.aspect_ratio,
            window_size: self.window_size,
            seed: self.seed,
        }
    }

    fn effective_window_size(&self) -> usize {
        let base = self.window_size.clamp(MIN_WINDOW_SIZE, MAX_WINDOW_SIZE);
        match self.probed_source.and_then(|p| p.frame_count) {
            Some(fc) if fc > 0 => (fc as usize).min(base).max(1),
            _ => base,
        }
    }

    fn planning_geometry(&self) -> DenoiseGeometry {
        let eff_win = self.effective_window_size() as u32;
        if let Some(p) = self.probed_source {
            let scale = FlashVsrConfig::canonical().upscale_factor.max(1);
            let pad = |d: u32| (d as usize).max(1).div_ceil(FRAME_STRIDE) * FRAME_STRIDE;
            return DenoiseGeometry::video(
                u32::try_from(pad(p.width).saturating_mul(scale)).unwrap_or(u32::MAX),
                u32::try_from(pad(p.height).saturating_mul(scale)).unwrap_or(u32::MAX),
                eff_win,
            );
        }
        let (cw, ch) = self.resolution.canvas_size();
        DenoiseGeometry::video(cw as u32, ch as u32, eff_win)
    }

    fn probe_source_geometry(&mut self) {
        let raw = match &self.video {
            RelayVideoSource::Staged(m) => m.resolved().and_then(|r| r.path()).and_then(|p| Mp4Reader::probe(p).ok())
                .filter(|p| p.width > 0 && p.height > 0)
                .map(|p| {
                    let fc = p.frame_count.filter(|&n| n > 0).or_else(|| {
                        let (dur, fps) = (p.duration_secs.filter(|d| d.is_finite() && *d > 0.0)?, p.fps());
                        (fps.is_finite() && fps > 0.0).then(|| (dur * fps).round().max(1.0) as u64)
                    });
                    (p.width, p.height, fc)
                }),
            #[cfg(test)]
            RelayVideoSource::InlineFrames { width, height, frames_rgb, .. } => {
                (*width > 0 && *height > 0).then_some((*width, *height, Some(frames_rgb.len() as u64)))
            }
        };
        if let Some((width, height, frame_count)) = raw {
            let is_bypass = output_sizes(width as usize, height as usize, self.resolution, self.aspect_ratio)
                .is_ok_and(|(fitted, canvas)| fitted.0 <= width as usize && fitted.1 <= height as usize && canvas == fitted);
            self.probed_source = Some(ProbedRelaySource { width, height, frame_count, is_bypass });
        }
    }

    fn summary_features(&self, meta: &PrepareMeta) -> BTreeMap<String, Value> {
        let mut f = BTreeMap::new();
        f.insert("resolution".into(), Value::from(self.resolution.as_str()));
        f.insert("window_size".into(), Value::from(self.window_size));
        f.insert("seed".into(), Value::from(self.seed));
        if let Some(ar) = self.aspect_ratio {
            let label = match ar {
                AspectRatio::Ratio16x9 => "16:9".to_owned(),
                AspectRatio::Custom(w, h) => format!("{w}:{h}"),
            };
            f.insert("aspect_ratio".into(), Value::from(label));
        }
        f.insert("block_count".into(), Value::from(meta.block_count));
        if let Some(ref mode) = meta.residency_mode {
            f.insert("residency_mode".into(), mode.clone());
        }
        f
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

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

fn parse_relayvsr_aspect_ratio(raw: &str) -> Result<AspectRatio> {
    let trimmed = raw.trim();
    if trimmed == "16:9" {
        return Ok(AspectRatio::Ratio16x9);
    }
    let (aw, ah) = strassen_media::aspect::parse_aspect_pair(trimmed)
        .map_err(|e| ModelError::InvalidInput(format!("invalid relayvsr `aspect_ratio` {raw:?}: {e}")))?;
    let ratio = aw / ah;
    if !ratio.is_finite() || !(0.25..=4.0).contains(&ratio) {
        return Err(ModelError::InvalidInput(format!(
            "unsupported relayvsr `aspect_ratio` {raw:?} (ratio {ratio:.3} must be in 1:4..=4:1)"
        )));
    }
    let (norm_w, norm_h) = if aw <= 10_000.0 && ah <= 10_000.0 {
        (aw, ah)
    } else {
        (ratio, 1.0)
    };
    let w_scaled = (norm_w * 1000.0).round() as u64;
    let h_scaled = (norm_h * 1000.0).round() as u64;
    let g = gcd_u64(w_scaled.max(1), h_scaled.max(1));
    let w_u32 = u32::try_from((w_scaled / g).max(1)).map_err(|_| {
        ModelError::InvalidInput(format!("relayvsr `aspect_ratio` {raw:?} width overflows u32"))
    })?;
    let h_u32 = u32::try_from((h_scaled / g).max(1)).map_err(|_| {
        ModelError::InvalidInput(format!("relayvsr `aspect_ratio` {raw:?} height overflows u32"))
    })?;
    if w_u32 == 16 && h_u32 == 9 {
        Ok(AspectRatio::Ratio16x9)
    } else {
        Ok(AspectRatio::Custom(w_u32, h_u32))
    }
}

fn parse_resolution(raw: &str) -> Result<Resolution> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "1080p" | "hd" | "fhd" => Ok(Resolution::Hd1080p),
        "1440p" | "2k" | "qhd" => Ok(Resolution::Qhd1440p),
        "2160p" | "4k" | "uhd" => Ok(Resolution::Uhd2160p),
        other => Err(ModelError::InvalidInput(format!(
            "unsupported relayvsr `resolution` {other:?} (expected `1080p`, `1440p`, or `2160p`)"
        ))),
    }
}

fn normalize_wire_payload(mut payload: Value) -> Value {
    if payload.is_null() {
        payload = json!({});
    }
    if let Some(obj) = payload.as_object_mut() {
        if let Some(s) = obj.get("resolution").and_then(Value::as_str) {
            let mapped = match s.trim().to_ascii_lowercase().as_str() {
                "" | "1080p" | "hd" | "fhd" => Some("1080p"),
                "1440p" | "2k" | "qhd" => Some("1440p"),
                "2160p" | "4k" | "uhd" => Some("2160p"),
                _ => None,
            };
            if let Some(m) = mapped {
                obj.insert("resolution".to_owned(), Value::String(m.to_owned()));
            }
        }
        if let Some(s) = obj.get("aspect_ratio").and_then(Value::as_str) {
            let trimmed = s.trim();
            if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("preserve") {
                obj.insert("aspect_ratio".to_owned(), Value::Null);
            }
        }
    }
    payload
}

fn consume_inputs(inputs: UpscaleInput) -> Result<NormalizedRelayVsrRequest> {
    let UpscaleInputFields {
        video,
        resolution,
        seed,
        aspect_ratio,
        window_size,
    } = inputs.into_fields();

    let resolution = parse_resolution(&resolution)?;
    let parsed_ar = match aspect_ratio {
        Some(ar) => Some(parse_relayvsr_aspect_ratio(ar.as_str())?),
        None => None,
    };
    let window_size = usize::try_from(window_size)
        .ok()
        .filter(|n| (MIN_WINDOW_SIZE..=MAX_WINDOW_SIZE).contains(n))
        .ok_or_else(|| {
            ModelError::InvalidInput(format!(
                "relayvsr `window_size` ({window_size}) must be in {MIN_WINDOW_SIZE}..={MAX_WINDOW_SIZE}"
            ))
        })?;

    Ok(NormalizedRelayVsrRequest {
        video: RelayVideoSource::Staged(video),
        resolution,
        aspect_ratio: parsed_ar,
        window_size,
        seed,
        probed_source: None,
    })
}

fn apply_mux_fps(
    cfg: Mp4StreamWriterConfig,
    fps: f64,
    fps_rational: Option<(u32, u32)>,
) -> (Mp4StreamWriterConfig, f64) {
    if let Some((num, den)) = fps_rational
        && num > 0
        && den > 0
    {
        (cfg.with_fps_rational(num, den), f64::from(num) / f64::from(den))
    } else {
        let video_fps = fps.round().max(1.0) as u32;
        (cfg.with_fps(video_fps), f64::from(video_fps))
    }
}

#[allow(clippy::type_complexity)]
fn decode_video_source(
    source: &RelayVideoSource,
) -> Result<(
    Vec<RgbFrame>,
    f64,
    Option<(u32, u32)>,
    Option<DecodedAudioStereoF32>,
)> {
    match source {
        #[cfg(test)]
        RelayVideoSource::InlineFrames {
            width,
            height,
            fps,
            frames_rgb,
        } => {
            let mut frames = Vec::with_capacity(frames_rgb.len());
            for rgb in frames_rgb {
                frames.push(RgbFrame::new(*width as usize, *height as usize, rgb.clone())?);
            }
            Ok((frames, *fps, None, None))
        }
        RelayVideoSource::Staged(media) => {
            let resolved = media.resolved().ok_or_else(|| {
                ModelError::InvalidInput(format!("staged video `{}` was not resolved", media.id()))
            })?;
            let path = resolved.path().ok_or_else(|| {
                ModelError::InvalidInput(format!(
                    "staged video `{}` has no backing file path",
                    media.id()
                ))
            })?;
            let (probe, decoded) = Mp4Reader::probe_and_read_video_frames_rgb8(path, 0, None)
                .map_err(|e| {
                    ModelError::Execution(format!(
                        "failed to decode relayvsr input {}: {e}",
                        path.display()
                    ))
                })?;
            let w = decoded.width as usize;
            let h = decoded.height as usize;
            let frame_bytes = w
                .checked_mul(h)
                .and_then(|px| px.checked_mul(3))
                .ok_or_else(|| {
                    ModelError::Execution(format!(
                        "decoded RGB8 frame size overflow for relayvsr input {}",
                        path.display()
                    ))
                })?;
            let mut frames = Vec::with_capacity(decoded.frame_count);
            if frame_bytes > 0 {
                for slice in decoded.data.chunks_exact(frame_bytes) {
                    frames.push(RgbFrame::new(w, h, slice.to_vec())?);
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
                let decoded_audio =
                    Mp4Reader::read_audio_stereo_f32(path, sr, None, None).map_err(|e| {
                        ModelError::Execution(format!(
                            "failed to decode relayvsr input audio {}: {e}",
                            path.display()
                        ))
                    })?;
                (!decoded_audio.left.is_empty()).then_some(decoded_audio)
            } else {
                None
            };
            Ok((frames, fps, fps_rational, audio))
        }
    }
}

fn mux_relayvsr_mp4_with_rational(
    work_dir: &Path,
    frames: &[RgbFrame],
    fps: f64,
    fps_rational: Option<(u32, u32)>,
    audio: Option<&DecodedAudioStereoF32>,
) -> Result<(Vec<u8>, u32, u32, bool)> {
    let first = frames
        .first()
        .ok_or_else(|| ModelError::InvalidInput("relayvsr cannot mux zero video frames".into()))?;
    let w = first.width as u32;
    let h = first.height as u32;
    let mp4_path = work_dir.join("relayvsr_out.mp4");
    let (mut cfg, exact_fps) = apply_mux_fps(
        Mp4StreamWriterConfig::new(&mp4_path, w, h).with_preset("ultrafast"),
        fps,
        fps_rational,
    );
    let max_audio_samples = |sample_rate: u32| -> usize {
        ((frames.len() as f64 / exact_fps) * f64::from(sample_rate))
            .round()
            .max(0.0) as usize
    };
    let active_audio = audio.filter(|a| {
        !a.left.is_empty()
            && a.left.len() == a.right.len()
            && max_audio_samples(a.sample_rate) > 0
    });
    cfg = match active_audio {
        Some(a) => cfg.with_audio(Some(Mp4AudioConfig {
            sample_rate: a.sample_rate,
            channels: 2,
            bitrate_kbps: 192,
        })),
        None => cfg.with_silent(),
    };
    let mut writer = Mp4StreamWriter::start(cfg)
        .map_err(|e| ModelError::Execution(format!("MP4 mux start: {e}")))?;
    for frame in frames {
        writer
            .push_rgb8_chunk(&frame.rgb, 1)
            .map_err(|e| ModelError::Execution(format!("MP4 mux push: {e}")))?;
    }
    if let Some(a) = active_audio {
        let clamped_len = a.left.len().min(max_audio_samples(a.sample_rate));
        writer
            .push_audio_stereo_f32(&a.left[..clamped_len], &a.right[..clamped_len])
            .map_err(|e| ModelError::Execution(format!("MP4 mux audio push: {e}")))?;
    }
    let _summary = writer
        .finish()
        .map_err(|e| ModelError::Execution(format!("MP4 mux finish: {e}")))?;
    let bytes = fs::read(&mp4_path)
        .map_err(|e| ModelError::Execution(format!("read muxed MP4 {}: {e}", mp4_path.display())))?;
    Ok((bytes, w, h, active_audio.is_some()))
}

/// Locate the FlashVSR component across the primary checkpoint and optional companion checkpoints.
pub fn resolve_relayvsr_flash_component(
    primary_checkpoint: &Arc<Checkpoint>,
    flash_vsr_checkpoint: Option<&Arc<Checkpoint>>,
    extra_checkpoints: &[Arc<Checkpoint>],
) -> Result<(Arc<Checkpoint>, String)> {
    let find_flash = |ck: &Arc<Checkpoint>| -> Option<String> {
        if let Some(c) = ck.header().component(FLASH_COMPONENT_NAME)
            && looks_like_flash_vsr_component(c)
        {
            return Some(c.name.clone());
        }
        ck.header()
            .components()
            .iter()
            .find(|c| looks_like_flash_vsr_component(c))
            .map(|c| c.name.clone())
    };
    if let Some(fck) = flash_vsr_checkpoint {
        let name = find_flash(fck).ok_or_else(|| {
            ModelError::Weights(
                "relayvsr flash binding does not contain a valid `flash` (FlashVSR) component"
                    .into(),
            )
        })?;
        return Ok((Arc::clone(fck), name));
    }
    if let Some(name) = find_flash(primary_checkpoint) {
        return Ok((Arc::clone(primary_checkpoint), name));
    }
    for ck in extra_checkpoints {
        if let Some(name) = find_flash(ck) {
            return Ok((Arc::clone(ck), name));
        }
    }
    Err(ModelError::Weights(
        "relayvsr is missing required companion `flash` (FlashVSR) component in Load.models".into(),
    ))
}

fn run_relayvsr_dry_run_step(
    ctx: &mut StepCtx,
    cfg: &RelayVsrConfig,
    width: usize,
    height: usize,
    window_size: usize,
    wan_loader: &WeightLoader,
    flash_loader: &WeightLoader,
    dtype: DType,
) -> Result<()> {
    let scale = cfg.flash.upscale_factor.max(1);
    let patch_h = cfg.wan.patch_size[1].max(1);
    let patch_w = cfg.wan.patch_size[2].max(1);
    let align_h = ((WAN_LQ_UNSHUFFLE_FACTOR * patch_h).div_ceil(scale)).max(4);
    let align_w = ((WAN_LQ_UNSHUFFLE_FACTOR * patch_w).div_ceil(scale)).max(4);
    let h_lr = height.max(align_h).div_ceil(align_h) * align_h;
    let w_lr = width.max(align_w).div_ceil(align_w) * align_w;
    let h_up = h_lr * scale;
    let w_up = w_lr * scale;
    let lh = h_up / WAN_LQ_UNSHUFFLE_FACTOR;
    let lw = w_up / WAN_LQ_UNSHUFFLE_FACTOR;
    let win = window_size.clamp(MIN_WINDOW_SIZE, MAX_WINDOW_SIZE);

    let mut wan = WanVsr::load(wan_loader, &cfg.wan)?;
    let mut flash = FlashVsr::load(flash_loader, &cfg.flash)?;

    let upsampled = ctx
        .alloc_persistent([1, 3, h_up, w_up], dtype)?
        .with_layout(Layout::Nchw);
    let noise = ctx.alloc_persistent([1, cfg.wan.in_channels, lh, lw], dtype)?;
    let lr_frame = ctx
        .alloc_persistent([1, 3, h_lr, w_lr], dtype)?
        .with_layout(Layout::Nchw);

    let mut ring = wan.new_ring()?;
    let keyframe_lat = wan.keyframe(ctx, &upsampled, &noise, &mut ring)?;
    let cond = flash.condition(ctx, &keyframe_lat)?;
    let _ = flash.decode(ctx, &lr_frame, &cond, &cond, &FlashHistory::empty())?;

    if win > 1 {
        let wan_tokens = (lh / patch_h) * (lw / patch_w);
        let wan_kv_per_kf = (cfg.wan.num_layers as u64)
            .saturating_mul(2)
            .saturating_mul(wan_tokens as u64)
            .saturating_mul(cfg.wan.dim as u64)
            .saturating_mul(dtype.byte_size() as u64);
        ctx.declare_dynamic_bound(DynamicBound::KvGrowthBound {
            initial_tokens: 1,
            max_tokens: cfg.wan.ring_keyframes.max(1),
            bytes_per_token: wan_kv_per_kf,
        });
    }
    Ok(())
}

/// Fallibly record a real Stage-1 [`DryRunTape`] (`cr-415`) by running one RelayVSR temporal window
/// (`WanVSR::keyframe` + `FlashVSR::condition` + `FlashVSR::decode`) under `Engine::dry_run`.
pub fn try_build_relayvsr_dry_run_tape(
    cfg: &RelayVsrConfig,
    width: usize,
    height: usize,
    window_size: usize,
) -> Result<DryRunTape> {
    strassen_model::record_dry_run_tape("relayvsr", SmArch::Sm89, 1, 0, |ctx| {
        let wan_loader = WeightLoader::synthetic_on(Arc::clone(ctx.engine()), QuantLane::Bf16, 0)
            .with_vram_budget(u64::MAX, 0);
        let flash_loader =
            WeightLoader::synthetic_on(Arc::clone(ctx.engine()), QuantLane::Bf16, 1)
                .with_vram_budget(u64::MAX, 0);
        run_relayvsr_dry_run_step(
            ctx,
            cfg,
            width,
            height,
            window_size,
            &wan_loader,
            &flash_loader,
            DType::Bf16,
        )
    })
}

/// Record a real Stage-1 [`DryRunTape`] (`cr-415`) by running one RelayVSR temporal window
/// (`WanVSR::keyframe` + `FlashVSR::condition` + `FlashVSR::decode`) under `Engine::dry_run`.
pub fn build_relayvsr_dry_run_tape(
    cfg: &RelayVsrConfig,
    width: usize,
    height: usize,
    window_size: usize,
) -> DryRunTape {
    try_build_relayvsr_dry_run_tape(cfg, width, height, window_size)
        .expect("RelayVsrPlugin Engine::dry_run step")
}

/// Compute the streaming activation reserve for `WanVSR`'s weight-streaming window from a real
/// Stage-1 [`DryRunTape`], excluding `DynamicBound::KvGrowthBound` (the 6.04 GB full-ring bound)
/// because [`WanKeyframeCache`] budgets the KV ring independently via `select_wan_kv_ring_storage_mode`
/// (`perf-quality-gpu.md` §4 finding 6).
fn wan_streaming_activation_reserve_bytes(cfg: &RelayVsrConfig) -> Result<u64> {
    let tape = try_build_relayvsr_dry_run_tape(cfg, 512, 512, crate::DEFAULT_WINDOW_SIZE)?;
    let plan = DevicePrepPlan::prepare(&tape, &OfflineUnknownResolver, 1);
    Ok(plan.activation_peak_bytes.max(128 * 1024 * 1024))
}

/// Deterministic [`GraphKey`] for RelayVSR's temporal-window `StepGraph` cache.
pub fn build_relayvsr_graph_key(
    device: i32,
    width: usize,
    height: usize,
    window_size: usize,
) -> GraphKey {
    let regime = ExecutionRegime::new(format!(
        "relayvsr:dev{device}:{width}x{height}:w{window_size}"
    ));
    GraphKey::builder(0, 0).regime(&regime).build()
}

/// Resident warm GPU/CPU session for `relayvsr` (`WanVSR` + `FlashVSR`).
///
/// Field declaration order is safety-critical: `pipeline` (cached `StepGraph`s + fixed-VA
/// staging tensors) drops BEFORE `step_ctx` (shared scratch arena) and `engine`.
pub struct RelayVsrSession {
    pipeline: RelayVsrPipeline,
    step_ctx: Option<StepCtx>,
    engine: Arc<Engine>,
}

impl RelayVsrSession {
    pub fn from_pipeline(engine: Arc<Engine>, pipeline: RelayVsrPipeline) -> Self {
        Self {
            pipeline,
            step_ctx: None,
            engine,
        }
    }
}

impl ModelSession for RelayVsrSession {
    fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(&self.engine)]
    }

    fn supports_host_ram_demotion(&self) -> bool {
        self.engine.use_vmm_streaming()
    }

    fn release_scratch(&mut self) {
        if self.engine.is_cuda() {
            let _ = self.engine.sync_compute();
        }
        self.pipeline.clear_ephemera();
        if let Some(ref mut ctx) = self.step_ctx {
            let _ = ctx.release_idle_run_leases();
        }
        self.step_ctx = None;
        self.engine.release_ephemeral_buffers();
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Strassen v1 [`ModelPlugin`] for **RelayVSR** (`_/relayvsr`).
#[derive(Debug, Default)]
pub struct RelayVsrPlugin;

impl RelayVsrPlugin {
    pub fn new() -> Self {
        Self
    }

    fn execute_normalized(
        &self,
        ctx: &mut RunCtx<'_>,
        req: NormalizedRelayVsrRequest,
    ) -> Result<ModelOutput> {
        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }

        let (frames, fps, fps_rational, src_audio) = decode_video_source(&req.video)?;
        let options = req.options();

        let scratch = strassen_model::WorkDirGuard::new(ctx.work_dir())?;
        let work_dir = scratch.path();

        ctx.ensure_session::<RelayVsrSession>(self)?;

        let cancel_flag = Arc::clone(ctx.cancellation());
        let yield_gate = ctx.yield_gate().cloned();
        let _loop_guard = yield_gate.as_ref().map(|g| g.enter_loop());

        let stream_target: Option<(u32, u32)> = if let Some(first) = frames.first() {
            let (fitted, canvas) = output_sizes(
                first.width,
                first.height,
                options.resolution,
                options.aspect_ratio,
            )?;
            let is_bypass = fitted.0 <= first.width && fitted.1 <= first.height && canvas == fitted;
            if is_bypass {
                None
            } else {
                Some((canvas.0 as u32, canvas.1 as u32))
            }
        } else {
            None
        };

        let taps_enabled = ctx.tap_enabled();
        let mut first_frame_tap: Option<(usize, usize, Vec<u8>)> = None;
        let mut last_frame_tap: Option<(usize, usize, Vec<u8>)> = None;

        // Run pipeline (streaming or sequential) with session + live progress sink borrowed
        // disjointly so every decoded frame across temporal windows reports progress.
        let (mp4_bytes, out_w, out_h, total_frames, has_audio, keyframes_generated, warnings, peak_vram_bytes) = {
            let (_ctx_step, sess_opt, sink) = ctx.run_parts_mut();
            let session_ref: &mut RelayVsrSession = sess_opt
                .and_then(|s| s.as_any_mut().downcast_mut::<RelayVsrSession>())
                .ok_or_else(|| {
                    ModelError::Execution("relayvsr session missing or type mismatch".into())
                })?;

            let _lease_guard = session_ref.engine.idle_run_lease_guard();
            let scratch_bytes = if session_ref.engine.is_cuda() {
                256 * 1024 * 1024
            } else {
                64 * 1024 * 1024
            };
            let step_ctx = match session_ref.step_ctx.as_mut() {
                Some(existing) => {
                    existing.set_cancel(Arc::clone(&cancel_flag));
                    existing.begin_step();
                    existing
                }
                None => {
                    let fresh = StepCtx::with_engine(Arc::clone(&session_ref.engine), scratch_bytes)?
                        .with_cancel(Arc::clone(&cancel_flag));
                    session_ref.step_ctx.insert(fresh)
                }
            };

            sink.on_stage("upscaling");
            match stream_target {
                None => {
                    let n_frames = frames.len();
                    let progress_total = n_frames.max(1);
                    let mut finished: Vec<RgbFrame> = Vec::with_capacity(n_frames);
                    let mut frame_idx = 0usize;
                    let (keyframes_generated, warnings) =
                        session_ref.pipeline.upscale_rgb_frames_streaming(
                            step_ctx,
                            &frames,
                            &options,
                            |frame| {
                                if cancel_flag.load(std::sync::atomic::Ordering::Acquire) {
                                    return Err(StrassenError::Cancelled);
                                }
                                finished.push(frame);
                                frame_idx += 1;
                                sink.on_progress(frame_idx, progress_total, None);
                                Ok(())
                            },
                        )?;
                    if n_frames == 0 {
                        sink.on_progress(1, 1, None);
                    }
                    if cancel_flag.load(std::sync::atomic::Ordering::Acquire) {
                        return Err(ModelError::Cancelled);
                    }
                    if taps_enabled {
                        if let Some(first) = finished.first() {
                            first_frame_tap = Some((first.width, first.height, first.rgb.clone()));
                        }
                        if let Some(last) = finished.last() {
                            last_frame_tap = Some((last.width, last.height, last.rgb.clone()));
                        }
                    }
                    sink.on_stage("muxing");
                    let (bytes, w, h, has_audio) = mux_relayvsr_mp4_with_rational(
                        work_dir,
                        &finished,
                        fps,
                        fps_rational,
                        src_audio.as_ref(),
                    )?;
                    sink.on_progress(1, 1, None);
                    let peak = step_ctx.engine().mem_info().map_or(0, |(used, _)| used);
                    (
                        bytes,
                        w,
                        h,
                        finished.len() as u32,
                        has_audio,
                        keyframes_generated,
                        warnings,
                        peak,
                    )
                }
                Some((target_w, target_h)) => {

            let mp4_path = work_dir.join("relayvsr_out.mp4");
            let n_frames = frames.len();
            let (mut mux_cfg, exact_fps) = apply_mux_fps(
                Mp4StreamWriterConfig::new(&mp4_path, target_w, target_h).with_preset("ultrafast"),
                fps,
                fps_rational,
            );
            let max_audio_samples = |sample_rate: u32| -> usize {
                ((n_frames as f64 / exact_fps) * f64::from(sample_rate))
                    .round()
                    .max(0.0) as usize
            };
            let active_audio = src_audio.as_ref().filter(|a| {
                !a.left.is_empty()
                    && a.left.len() == a.right.len()
                    && max_audio_samples(a.sample_rate) > 0
            });
            let audio_clamped_len =
                active_audio.map(|a| a.left.len().min(max_audio_samples(a.sample_rate)));
            mux_cfg = match active_audio {
                Some(a) => mux_cfg.with_audio(Some(Mp4AudioConfig {
                    sample_rate: a.sample_rate,
                    channels: 2,
                    bitrate_kbps: 192,
                })),
                None => mux_cfg.with_silent(),
            };

            let (bytes, keyframes_generated, warnings) = std::thread::scope(|scope| {
                let (tx, rx) = mpsc::sync_channel::<Option<RgbFrame>>(4);
                let mux_handle = scope.spawn(move || -> Result<Vec<u8>> {
                    let mut mp4_writer = Mp4StreamWriter::start(mux_cfg)
                        .map_err(|e| ModelError::Execution(format!("MP4 mux start: {e}")))?;
                    let mut commit = false;
                    while let Ok(msg) = rx.recv() {
                        match msg {
                            Some(frame) => {
                                mp4_writer.push_rgb8_chunk(&frame.rgb, 1).map_err(|e| {
                                    ModelError::Execution(format!("MP4 mux push: {e}"))
                                })?;
                            }
                            None => {
                                commit = true;
                                break;
                            }
                        }
                    }
                    if !commit {
                        drop(mp4_writer);
                        return Ok(Vec::new());
                    }
                    if let (Some(a), Some(clamped_len)) = (active_audio, audio_clamped_len) {
                        mp4_writer
                            .push_audio_stereo_f32(&a.left[..clamped_len], &a.right[..clamped_len])
                            .map_err(|e| {
                                ModelError::Execution(format!("MP4 mux audio push: {e}"))
                            })?;
                    }
                    let _summary = mp4_writer
                        .finish()
                        .map_err(|e| ModelError::Execution(format!("MP4 mux finish: {e}")))?;
                    fs::read(&mp4_path).map_err(|e| {
                        ModelError::Execution(format!(
                            "read muxed MP4 {}: {e}",
                            mp4_path.display()
                        ))
                    })
                });

                let mut send_failed = false;
                let mut frame_idx = 0usize;
                let progress_total = n_frames.max(1);
                let engine_for_yield = Arc::clone(&session_ref.engine);
                let up_res = session_ref.pipeline.upscale_rgb_frames_streaming(
                    step_ctx,
                    &frames,
                    &options,
                    |frame| {
                        if cancel_flag.load(std::sync::atomic::Ordering::Acquire) {
                            return Err(StrassenError::Cancelled);
                        }
                        if taps_enabled {
                            if frame_idx == 0 {
                                first_frame_tap =
                                    Some((frame.width, frame.height, frame.rgb.clone()));
                            }
                            if frame_idx + 1 == n_frames {
                                last_frame_tap =
                                    Some((frame.width, frame.height, frame.rgb.clone()));
                            }
                        }
                        if tx.send(Some(frame)).is_err() {
                            send_failed = true;
                            return Err(StrassenError::Kernel(
                                "MP4 mux worker terminated early".into(),
                            ));
                        }
                        frame_idx += 1;
                        sink.on_progress(frame_idx, progress_total, None);
                        if frame_idx < n_frames
                            && frame_idx.is_multiple_of(options.window_size)
                            && let Some(gate) = yield_gate.as_ref()
                        {
                            let _ = gate.maybe_yield_at_step_boundary(
                                frame_idx / options.window_size,
                                Some(cancel_flag.as_ref()),
                                || {
                                    engine_for_yield.sync_compute()?;
                                    Ok(0)
                                },
                                || Ok(()),
                            )?;
                        }
                        Ok(())
                    },
                );

                let (keyframes_generated, warnings) = match up_res {
                    Ok(res) => res,
                    Err(up_err) => {
                        drop(tx);
                        let mux_res = mux_handle.join();
                        if send_failed
                            && let Ok(Err(mux_err)) = mux_res
                        {
                            return Err(mux_err);
                        }
                        return Err(ModelError::from(up_err));
                    }
                };

                if cancel_flag.load(std::sync::atomic::Ordering::Acquire) {
                    drop(tx);
                    let _ = mux_handle.join();
                    return Err(ModelError::Cancelled);
                }

                sink.on_stage("muxing");
                let _ = tx.send(None);
                drop(tx);
                let mp4_bytes = mux_handle.join().map_err(|_| {
                    ModelError::Execution("MP4 mux worker panicked".into())
                })??;
                sink.on_progress(1, 1, None);
                Ok((mp4_bytes, keyframes_generated, warnings))
            })?;

            let peak = step_ctx.engine().mem_info().map_or(0, |(used, _)| used);
            (
                bytes,
                target_w,
                target_h,
                n_frames as u32,
                active_audio.is_some(),
                keyframes_generated,
                warnings,
                peak,
            )
                }
            }
        };

        if taps_enabled {
            if let Some((fw, fh, rgb)) = first_frame_tap {
                let f32_vals: Vec<f32> = rgb.iter().map(|&b| f32::from(b) / 255.0).collect();
                ctx.tap_f32("video.frame0", Some(0), vec![fh, fw, 3], &f32_vals);
                ctx.tap_recorder_mut().set_decoded_rgb(rgb);
            }
            if let Some((lw, lh, rgb)) = last_frame_tap {
                let f32_vals: Vec<f32> = rgb.iter().map(|&b| f32::from(b) / 255.0).collect();
                ctx.tap_f32(
                    "video.frame_last",
                    Some(total_frames.saturating_sub(1) as usize),
                    vec![lh, lw, 3],
                    &f32_vals,
                );
            }
        }

        let artifact = ctx.emit_video(
            mp4_bytes,
            "video/mp4",
            out_w,
            out_h,
            fps,
            total_frames,
            has_audio,
            Some(req.seed),
            None,
        )?;

        let meta = ctx.run_meta_mut();
        meta.width = out_w;
        meta.height = out_h;
        meta.seed = req.seed;
        meta.peak_vram_bytes = peak_vram_bytes;
        meta.video_fields
            .insert("num_frames".into(), json!(total_frames));
        meta.video_fields.insert("fps".into(), json!(fps));
        meta.video_fields.insert("seed".into(), json!(req.seed));
        meta.extra_doc_fields
            .insert("resolution".into(), json!(req.resolution.as_str()));
        meta.extra_doc_fields
            .insert("keyframes_generated".into(), json!(keyframes_generated));
        meta.extra_doc_fields
            .insert("warnings".into(), json!(warnings));
        meta.extra_doc_fields.insert("width".into(), json!(out_w));
        meta.extra_doc_fields.insert("height".into(), json!(out_h));
        meta.extra_doc_fields
            .insert("num_frames".into(), json!(total_frames));
        meta.extra_doc_fields.insert("fps".into(), json!(fps));
        meta.extra_doc_fields.insert("seed".into(), json!(req.seed));

        Ok(ModelOutput::Video(artifact))
    }
}

impl ModelPlugin for RelayVsrPlugin {
    type Inputs = UpscaleInput;

    fn spec(&self) -> &'static ModelSpec {
        &RELAYVSR_SPEC
    }

    fn dry_run_step(
        &self, ctx: &mut StepCtx, geom: &DenoiseGeometry, weights: &WeightSlots,
    ) -> Result<()> {
        self.dry_run_step_for_prepared(ctx, geom, weights, None, &DryRunOptions::default())
    }

    fn dry_run_step_for_prepared(
        &self, ctx: &mut StepCtx, geom: &DenoiseGeometry, weights: &WeightSlots,
        prepared: Option<&PreparedInvocation>, _options: &DryRunOptions,
    ) -> Result<()> {
        let cfg = if let Some(c) = weights.resource::<RelayVsrConfig>("relayvsr_config") {
            (*c).clone()
        } else {
            let wan_cfg = weights.checkpoint("model").or_else(|| weights.checkpoint("transformer"))
                .and_then(|ck| ck.component(WAN_COMPONENT_NAME).ok()).and_then(|c| WanVsrConfig::from_component(c).ok())
                .unwrap_or_else(WanVsrConfig::canonical);
            let flash_cfg = weights.checkpoint("flash").or_else(|| weights.checkpoint("model"))
                .and_then(|ck| ck.component(FLASH_COMPONENT_NAME).ok()).and_then(|c| FlashVsrConfig::from_component(c).ok())
                .unwrap_or_else(FlashVsrConfig::canonical);
            RelayVsrConfig { wan: wan_cfg, flash: flash_cfg }
        };
        let wan_loader = strassen_model::dry_run_weight_loader(ctx.engine(), weights, &["model", "transformer", "wan"], WAN_COMPONENT_NAME)?;
        let flash_loader = strassen_model::dry_run_weight_loader(ctx.engine(), weights, &["flash", "model"], FLASH_COMPONENT_NAME)?;
        let scale = cfg.flash.upscale_factor.max(1);
        let (lr_w, lr_h, window_size) = if let Some(req) = prepared.and_then(|p| p.request.downcast_ref::<NormalizedRelayVsrRequest>())
            && let Some(probed) = req.probed_source
        {
            if probed.is_bypass { return Ok(()); }
            let pad = |d: u32| (d as usize).max(16).div_ceil(FRAME_STRIDE) * FRAME_STRIDE;
            (pad(probed.width), pad(probed.height), req.effective_window_size())
        } else {
            let win = if geom.frames > 1 { (geom.frames as usize).clamp(MIN_WINDOW_SIZE, MAX_WINDOW_SIZE) } else { crate::DEFAULT_WINDOW_SIZE };
            (((geom.width as usize).div_ceil(scale)).max(16), ((geom.height as usize).div_ceil(scale)).max(16), win)
        };
        run_relayvsr_dry_run_step(ctx, &cfg, lr_w, lr_h, window_size, &wan_loader, &flash_loader, DType::Bf16)
    }

    fn wire_fields_for_entrypoint(
        &self,
        entrypoint: &str,
    ) -> Option<&'static [cozy_plugin_spec::InputFieldSpec]> {
        match entrypoint {
            "" | "upscale" => Some(UpscaleInput::FIELDS),
            _ => None,
        }
    }

    fn load_session(
        &self,
        engine: Arc<Engine>,
        weights: &WeightSlots,
    ) -> Result<Box<dyn ModelSession>> {
        if let (Some(wan_wl), Some(flash_wl)) = (weights.loader("wan"), weights.loader("flash")) {
            let cfg = weights
                .resource::<RelayVsrConfig>("relayvsr_config")
                .map(|c| (*c).clone())
                .unwrap_or_else(RelayVsrConfig::tiny_test);
            let dtype = if engine.is_cuda() {
                DType::Bf16
            } else {
                DType::F32
            };
            let pipeline = RelayVsrPipeline::load(wan_wl, flash_wl, &cfg, dtype)?;
            return Ok(Box::new(RelayVsrSession::from_pipeline(engine, pipeline)));
        }

        let primary = weights
            .checkpoint("model")
            .or_else(|| weights.checkpoint("transformer"))
            .ok_or_else(|| {
                ModelError::Weights(
                    "relayvsr load_session requires a bound `model` checkpoint or loaders".into(),
                )
            })?;
        let flash_slot = weights.checkpoint("flash");
        let all_ckpts = weights.all_checkpoints();
        // Fail fast on missing companion `flash` (FlashVSR) BEFORE allocating WanVSR GPU VRAM.
        let (flash_ck, flash_comp_name) =
            resolve_relayvsr_flash_component(primary, flash_slot, &all_ckpts)?;

        #[cfg(feature = "cuda")]
        {
            let wan_comp = primary
                .component(WAN_COMPONENT_NAME)
                .map_err(|e| ModelError::Weights(e.to_string()))?;
            let wan_cfg = WanVsrConfig::from_component(wan_comp)?;

            let flash_comp = flash_ck
                .component(&flash_comp_name)
                .map_err(|e| ModelError::Weights(e.to_string()))?;
            let flash_cfg = FlashVsrConfig::from_component(flash_comp)?;

            let cfg = RelayVsrConfig {
                wan: wan_cfg,
                flash: flash_cfg,
            };
            cfg.validate()?;

            // Derive streaming activation reserve from Stage-1 DryRunTape without inflating load
            // by the 6.04 GB KvGrowthBound (KV ring is budgeted separately via HostStreamed fallback).
            let act_reserve = wan_streaming_activation_reserve_bytes(&cfg)?;

            let quant_policy = weights
                .resource::<QuantPolicy>("quant_policy")
                .map(|q| (*q).clone())
                .unwrap_or_else(QuantPolicy::auto);
            let wan_loader = open_component_loader(
                &engine,
                primary,
                WAN_COMPONENT_NAME,
                quant_policy,
            )?
            .with_vram_budget(engine.vram_budget_bytes(), act_reserve);
            let flash_loader = open_component_loader(
                &engine,
                &flash_ck,
                &flash_comp_name,
                QuantPolicy::force_bf16(),
            )?;

            let pipeline = RelayVsrPipeline::load(&wan_loader, &flash_loader, &cfg, DType::Bf16)?;
            Ok(Box::new(RelayVsrSession::from_pipeline(engine, pipeline)))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (flash_ck, flash_comp_name);
            Err(ModelError::Execution(
                "RelayVSR live checkpoint loading requires a CUDA build (`--features cuda`)".into(),
            ))
        }
    }

    fn prepare(
        &self,
        entrypoint: &str,
        payload: Value,
        meta: &PrepareMeta,
    ) -> Result<PreparedInvocation> {
        let ep = if entrypoint.is_empty() {
            "upscale"
        } else {
            entrypoint
        };
        if ep != "upscale" {
            return Err(ModelError::InvalidInput(format!(
                "plugin `{}` does not support entrypoint `{entrypoint}` (expected `upscale`)",
                self.spec().id
            )));
        }
        let inputs = self.parse_inputs::<UpscaleInput>(normalize_wire_payload(payload))?;
        let req = consume_inputs(inputs)?;
        let features = req.summary_features(meta);
        let geometry = Some(req.planning_geometry());
        Ok(PreparedInvocation {
            features,
            geometry,
            ..PreparedInvocation::new(ep, req)
        })
    }

    fn resolve_staged_prepared(
        &self,
        prepared: &mut PreparedInvocation,
        staged: &StagedInputs,
    ) -> Result<()> {
        let req = prepared.request_mut::<NormalizedRelayVsrRequest>()?;
        match &mut req.video {
            RelayVideoSource::Staged(media) => media.resolve("video", MediaKind::Video, staged)?,
            #[cfg(test)]
            RelayVideoSource::InlineFrames { .. } => {}
        }
        req.probe_source_geometry();
        prepared.geometry = Some(req.planning_geometry());
        Ok(())
    }

    fn run_prepared(
        &self,
        ctx: &mut RunCtx<'_>,
        prepared: PreparedInvocation,
    ) -> Result<ModelOutput> {
        self.execute_normalized(ctx, prepared.into_request::<NormalizedRelayVsrRequest>()?)
    }

    fn run(&self, ctx: &mut RunCtx<'_>, inputs: Self::Inputs) -> Result<ModelOutput> {
        let mut prepared = PreparedInvocation::new(UpscaleInput::ENTRYPOINT, consume_inputs(inputs)?);
        self.resolve_staged_prepared(&mut prepared, ctx.staged_inputs())?;
        self.run_prepared(ctx, prepared)
    }
}

#[cfg(test)]
mod tests {
    use cozy_plugin_spec::{ResolvedStagedMedia, SchemaError};
    use strassen::weights::WeightLoader;
    use strassen::{QuantLane, SmArch};
    use strassen_media::mux::{ffmpeg_available, ffprobe_available};
    use strassen_model::{ErasedModelPlugin, LocalRunHarness, compare_against_oracle};

    use super::*;

    #[test]
    fn relayvsr_spec_inputs_parity_dry_run_tape_and_graph_key() {
        let plugin = RelayVsrPlugin::new();
        let spec = plugin.spec();
        assert_eq!(spec.id, "_/relayvsr");
        assert_eq!(spec.family, "relay-vsr");
        let ep = spec.entrypoint("upscale").expect("upscale entrypoint");
        let wire_fields = ModelPlugin::wire_fields_for_entrypoint(&plugin, "upscale")
            .expect("wire fields");
        for catalog_field in ep.fields {
            assert!(
                wire_fields.iter().any(|f| f.name == catalog_field.name),
                "catalog field `{}` must be accepted by UpscaleInput",
                catalog_field.name
            );
        }

        let cfg = RelayVsrConfig::tiny_test();
        let mut t1 = build_relayvsr_dry_run_tape(&cfg, 64, 64, 8);
        let mut t2 = build_relayvsr_dry_run_tape(&cfg, 64, 64, 8);
        t1.label = "relayvsr".into();
        t2.label = "renamed".into();
        assert!(t1.ops.len() > 20, "real Engine::dry_run tape must record WanVSR + FlashVSR ops");
        assert!(t1.ops.iter().any(|o| o.vendor_plan_tag.as_deref().is_some_and(|t| t.starts_with("sdpa:"))));
        assert_eq!(t1.op_sequence_fingerprint(), t2.op_sequence_fingerprint());
        let plan_small = strassen::plan::DevicePrepPlan::prepare(
            &t1,
            &strassen::plan::OfflineUnknownResolver,
            1,
        );
        assert!(plan_small.activation_peak_bytes > 0);
        let canon = RelayVsrConfig::canonical();
        let canon_small = strassen::plan::DevicePrepPlan::prepare(
            &build_relayvsr_dry_run_tape(&canon, 128, 128, 8),
            &strassen::plan::OfflineUnknownResolver,
            1,
        );
        let canon_large = strassen::plan::DevicePrepPlan::prepare(
            &build_relayvsr_dry_run_tape(&canon, 512, 512, 8),
            &strassen::plan::OfflineUnknownResolver,
            1,
        );
        assert!(canon_small.activation_peak_bytes > 0);
        assert!(
            canon_large.max_rank_peak_bytes() > canon_small.max_rank_peak_bytes(),
            "RelayVSR canonical dry-run peak must scale monotonically with resolution ({} vs {})",
            canon_large.max_rank_peak_bytes(),
            canon_small.max_rank_peak_bytes()
        );
        // Load-time streaming activation reserve excludes the 6.04 GB KvGrowthBound and propagates
        // errors cleanly via `?` rather than panicking (perf-quality-gpu.md §4 finding 6).
        let load_reserve = wan_streaming_activation_reserve_bytes(&canon)
            .expect("canonical RelayVSR activation reserve");
        assert!(
            load_reserve >= 128 * 1024 * 1024 && load_reserve < 2 * (1u64 << 30),
            "WanVSR load-time activation reserve must stay bounded below 2 GiB (not 6.04 GB KV bound), got {load_reserve}"
        );
        let mut bad_cfg = cfg.clone();
        bad_cfg.wan.num_layers = 0;
        assert!(
            try_build_relayvsr_dry_run_tape(&bad_cfg, 64, 64, 8).is_err(),
            "try_build_relayvsr_dry_run_tape must return Err cleanly on invalid config"
        );

        let mut slots = WeightSlots::new();
        slots.insert_resource("relayvsr_config", Arc::new(cfg.clone()));
        let plugin_tape = ModelPlugin::build_dry_run_tape(
            &plugin,
            SmArch::Sm89,
            1,
            0,
            &DenoiseGeometry::video(256, 256, 8),
            &slots,
        )
        .expect("RelayVsrPlugin::build_dry_run_tape");
        assert_eq!(plugin_tape.op_sequence_fingerprint(), t1.op_sequence_fingerprint());

        // Real anti-cheat StepVerifier proof on tiny_test: CPU WanVsr + FlashVsr passes, extra op/alloc fails!
        let single_tape = build_relayvsr_dry_run_tape(&cfg, 8, 8, 1);
        let single_plan = strassen::plan::DevicePrepPlan::prepare(
            &single_tape,
            &strassen::plan::MapWorkspaceResolver::new(),
            1,
        );
        let cpu_eng = Engine::cpu(SmArch::Sm89);
        let mut cpu_ctx = StepCtx::with_engine(Arc::clone(&cpu_eng), 32 * 1024 * 1024).unwrap();
        let wan_wl = WeightLoader::synthetic_on(Arc::clone(&cpu_eng), QuantLane::Bf16, 0)
            .with_vram_budget(u64::MAX, 0);
        let flash_wl = WeightLoader::synthetic_on(Arc::clone(&cpu_eng), QuantLane::Bf16, 1)
            .with_vram_budget(u64::MAX, 0);
        let mut wan = WanVsr::load(&wan_wl, &cfg.wan).unwrap();
        let mut flash = FlashVsr::load(&flash_wl, &cfg.flash).unwrap();
        let up = cpu_ctx.alloc_persistent([1, 3, 32, 32], DType::Bf16).unwrap().with_layout(Layout::Nchw);
        let noise = cpu_ctx.alloc_persistent([1, cfg.wan.in_channels, 2, 2], DType::Bf16).unwrap();
        let lr = cpu_ctx.alloc_persistent([1, 3, 8, 8], DType::Bf16).unwrap().with_layout(Layout::Nchw);

        cpu_ctx.attach_step_verifier(strassen::plan::StepVerifier::strict(&single_tape, &single_plan));
        let mut ring = wan.new_ring().unwrap();
        let kf = wan.keyframe(&mut cpu_ctx, &up, &noise, &mut ring).unwrap();
        let cond = flash.condition(&mut cpu_ctx, &kf).unwrap();
        let _ = flash.decode(&mut cpu_ctx, &lr, &cond, &cond, &FlashHistory::empty()).unwrap();
        let report = cpu_ctx
            .finish_step_verification()
            .expect("real RelayVSR CPU step must pass StepVerifier");
        assert!(report.observed_op_count > 20);
        assert!(report.observed_bytes <= report.planned_bytes);

        // Negative anti-cheat test: extra undeclared op MUST fail StepVerifier!
        cpu_ctx.attach_step_verifier(strassen::plan::StepVerifier::strict(&single_tape, &single_plan));
        let mut ring2 = wan.new_ring().unwrap();
        let kf2 = wan.keyframe(&mut cpu_ctx, &up, &noise, &mut ring2).unwrap();
        let cond2 = flash.condition(&mut cpu_ctx, &kf2).unwrap();
        let _ = flash.decode(&mut cpu_ctx, &lr, &cond2, &cond2, &FlashHistory::empty()).unwrap();
        let _ = strassen::nn::silu(&cpu_ctx, &noise).unwrap();
        assert!(
            cpu_ctx.finish_step_verification().expect_err("extra op must fail StepVerifier").op_mismatch.is_some()
        );

        assert_eq!(
            build_relayvsr_graph_key(0, 64, 64, 8),
            build_relayvsr_graph_key(0, 64, 64, 8)
        );
        assert_ne!(
            build_relayvsr_graph_key(0, 64, 64, 8),
            build_relayvsr_graph_key(0, 128, 64, 8)
        );
    }

    #[test]
    fn relayvsr_request_validation_and_real_tiny_cpu_upscale() {
        let plugin = RelayVsrPlugin::new();
        let meta = PrepareMeta::default();

        // Inline base64 frames in JSON are refused; staged refs parse cleanly.
        assert!(
            plugin
                .prepare_wire(
                    "upscale",
                    json!({
                        "video": {
                            "width": 8,
                            "height": 8,
                            "fps": 24.0,
                            "frames_rgb_base64": ["AAAA"],
                        },
                        "resolution": "1080p",
                    }),
                    &meta,
                )
                .is_err()
        );

        let mut parsed = plugin
            .prepare_wire(
                "upscale",
                json!({
                    "video": "video",
                    "resolution": "1080p",
                    "window_size": 4,
                    "seed": 19,
                }),
                &meta,
            )
            .unwrap();
        assert_eq!(parsed.features["resolution"], json!("1080p"));
        assert_eq!(parsed.features["window_size"], json!(4));
        assert_eq!(parsed.features["seed"], json!(19));
        // Audit A5a removed the `image_1024()` placeholder; pre-staging uses target canvas & window.
        assert_eq!(parsed.geometry, Some(DenoiseGeometry::video(1920, 1080, 4)));
        let err = ModelPlugin::resolve_staged_prepared(&plugin, &mut parsed, &StagedInputs::new())
            .unwrap_err();
        assert!(matches!(
            err,
            ModelError::Schema(SchemaError::UnresolvedStagedMedia { .. })
        ));

        // Refuses missing video / out-of-range window_size / unknown resolution / unknown field loudly.
        assert!(plugin.prepare_wire("upscale", json!({}), &meta).is_err());
        assert!(
            plugin
                .prepare_wire("upscale", json!({"video": "v0", "resolution": "720p"}), &meta)
                .is_err()
        );
        assert!(
            plugin
                .prepare_wire("upscale", json!({"video": "v0", "window_size": 1}), &meta)
                .is_err()
        );
        assert!(
            plugin
                .prepare_wire("upscale", json!({"video": "v0", "fps": 30.0}), &meta)
                .is_err()
        );
        assert!(
            plugin
                .prepare_wire("upscale", json!({"video": "v0", "rogue_field": 1}), &meta)
                .is_err()
        );

        // Non-16:9 aspect ratios + huge finite ratios + preserve + out-of-range refusal.
        let r916 = plugin
            .prepare_wire("upscale", json!({"video": "v0", "aspect_ratio": "9:16"}), &meta)
            .unwrap();
        assert_eq!(r916.features["aspect_ratio"], json!("9:16"));
        let r11 = plugin
            .prepare_wire("upscale", json!({"video": "v0", "aspect_ratio": "1:1"}), &meta)
            .unwrap();
        assert_eq!(r11.features["aspect_ratio"], json!("1:1"));
        let r_pres = plugin
            .prepare_wire("upscale", json!({"video": "v0", "aspect_ratio": "preserve"}), &meta)
            .unwrap();
        assert!(!r_pres.features.contains_key("aspect_ratio"));
        let r_huge = plugin
            .prepare_wire("upscale", json!({"video": "v0", "aspect_ratio": "1e20:2e20"}), &meta)
            .unwrap();
        assert_eq!(r_huge.features["aspect_ratio"], json!("1:2"));
        assert!(
            plugin
                .prepare_wire("upscale", json!({"video": "v0", "aspect_ratio": "10:1"}), &meta)
                .is_err()
        );

        // Real tiny RelayVsrPipeline (WanVSR + FlashVSR) CPU execution!
        let engine = Engine::cpu(SmArch::Sm120);
        let cfg = RelayVsrConfig::tiny_test();
        let wan_wl = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 71);
        let flash_wl = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 73);
        let pipe = RelayVsrPipeline::load(&wan_wl, &flash_wl, &cfg, DType::F32).unwrap();

        if !ffmpeg_available() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let frame_rgb = vec![96u8; 8 * 8 * 3];
        let req = NormalizedRelayVsrRequest {
            video: RelayVideoSource::InlineFrames {
                width: 8,
                height: 8,
                fps: 24.0,
                frames_rgb: vec![frame_rgb.clone(), frame_rgb],
            },
            resolution: Resolution::Hd1080p,
            aspect_ratio: None,
            window_size: 4,
            seed: 19,
            probed_source: None,
        };
        let mut harness = LocalRunHarness::new()
            .with_engine(Arc::clone(&engine))
            .with_session(Box::new(RelayVsrSession::from_pipeline(engine, pipe)))
            .with_taps_enabled();
        let mut ctx = harness.ctx().unwrap().with_work_dir(dir.path());
        let out = plugin.execute_normalized(&mut ctx, req).unwrap();
        assert!(matches!(out, ModelOutput::Video(ref v) if v.frame_count == 2));
        assert_eq!(ctx.emitted_videos().len(), 1);
        assert!(!ctx.emitted_videos()[0].bytes.is_empty());

        let report = ctx.oracle_report(plugin.spec().id, "f32", 19);
        assert_eq!(report.taps.len(), 2);
        let cmp = compare_against_oracle(&report, &report, 0.999, 40.0).unwrap();
        assert!(cmp.passed);
        drop(ctx);
        assert_eq!(harness.sink.stages, vec!["upscaling", "muxing"]);
    }

    #[test]
    fn relayvsr_preserves_and_clamps_source_audio_while_keeping_silent_clips_silent() {
        if !ffmpeg_available() || !ffprobe_available() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let (w, h) = (16u32, 16u32);
        let frame_bytes = (w * h * 3) as usize;

        // 1. Input MP4 with 1.0s audio on a 4-frame (~0.167s) clip -> audio preserved & clamped.
        let src_av = dir.path().join("src_with_audio.mp4");
        let mut sw = Mp4StreamWriter::start(
            Mp4StreamWriterConfig::new(&src_av, w, h)
                .with_preset("ultrafast")
                .with_audio(Some(Mp4AudioConfig {
                    sample_rate: 32_000,
                    channels: 2,
                    bitrate_kbps: 192,
                })),
        )
        .unwrap();
        sw.push_rgb8_chunk(&vec![100u8; 4 * frame_bytes], 4).unwrap();
        let tone = vec![0.15f32; 32_000];
        sw.push_audio_stereo_f32(&tone, &tone).unwrap();
        sw.finish().unwrap();

        let mut media_av = StagedMedia::new("video").unwrap();
        let mut staged_av = StagedInputs::new();
        staged_av.insert(ResolvedStagedMedia::from_path(
            "video",
            MediaKind::Video,
            src_av,
        ));
        media_av.resolve("video", MediaKind::Video, &staged_av).unwrap();
        let (av_frames, av_fps, av_rat, av_audio) =
            decode_video_source(&RelayVideoSource::Staged(media_av)).unwrap();
        let (av_mp4, _, _, has_audio) =
            mux_relayvsr_mp4_with_rational(dir.path(), &av_frames, av_fps, av_rat, av_audio.as_ref())
                .unwrap();
        assert!(has_audio);
        let av_out_path = dir.path().join("verified_av.mp4");
        fs::write(&av_out_path, &av_mp4).unwrap();
        let out_probe = Mp4Reader::probe(&av_out_path).unwrap();
        assert!(out_probe.has_audio);
        let out_audio = Mp4Reader::read_audio_stereo_f32(&av_out_path, 32_000, None, None).unwrap();
        assert!(!out_audio.left.is_empty());
        assert!(out_audio.left.len() < 16_000);

        // 2. Silent input MP4 stays silent.
        let src_silent = dir.path().join("src_silent.mp4");
        let mut ssw = Mp4StreamWriter::start(
            Mp4StreamWriterConfig::new(&src_silent, w, h)
                .with_preset("ultrafast")
                .with_silent(),
        )
        .unwrap();
        ssw.push_rgb8_chunk(&vec![120u8; 4 * frame_bytes], 4).unwrap();
        ssw.finish().unwrap();

        let mut media_s = StagedMedia::new("video").unwrap();
        let mut staged_s = StagedInputs::new();
        staged_s.insert(ResolvedStagedMedia::from_path(
            "video",
            MediaKind::Video,
            src_silent,
        ));
        media_s.resolve("video", MediaKind::Video, &staged_s).unwrap();
        let (s_frames, s_fps, s_rat, s_audio) =
            decode_video_source(&RelayVideoSource::Staged(media_s)).unwrap();
        let (s_mp4, _, _, s_has_audio) =
            mux_relayvsr_mp4_with_rational(dir.path(), &s_frames, s_fps, s_rat, s_audio.as_ref())
                .unwrap();
        assert!(!s_has_audio);
        let s_out_path = dir.path().join("verified_silent.mp4");
        fs::write(&s_out_path, &s_mp4).unwrap();
        let s_probe = Mp4Reader::probe(&s_out_path).unwrap();
        assert!(!s_probe.has_audio);
    }

    #[test]
    fn relayvsr_streams_incremental_progress_across_temporal_windows() {
        if !ffmpeg_available() {
            return;
        }
        let engine = Engine::cpu(SmArch::Sm120);
        let cfg = RelayVsrConfig::tiny_test();
        let wan_wl = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 81);
        let flash_wl = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 83);
        let pipe = RelayVsrPipeline::load(&wan_wl, &flash_wl, &cfg, DType::F32).unwrap();
        let dir = tempfile::tempdir().unwrap();
        // 5 frames with window_size=3 exercises 2 temporal windows ([0..3] and [2..5]).
        let req = NormalizedRelayVsrRequest {
            video: RelayVideoSource::InlineFrames { width: 8, height: 8, fps: 24.0, frames_rgb: vec![vec![110u8; 8 * 8 * 3]; 5] },
            resolution: Resolution::Hd1080p, aspect_ratio: None, window_size: 3, seed: 7,
            probed_source: None,
        };
        let mut harness = LocalRunHarness::new()
            .with_engine(Arc::clone(&engine))
            .with_session(Box::new(RelayVsrSession::from_pipeline(engine, pipe)));
        let mut ctx = harness.ctx().unwrap().with_work_dir(dir.path());
        assert!(matches!(RelayVsrPlugin::new().execute_normalized(&mut ctx, req).unwrap(), ModelOutput::Video(ref v) if v.frame_count == 5));
        drop(ctx);
        assert_eq!(harness.sink.stages, vec!["upscaling", "muxing"]);
        assert_eq!(harness.sink.progress_events, vec![(1, 5, None), (2, 5, None), (3, 5, None), (4, 5, None), (5, 5, None), (1, 1, None)]);
    }

    #[test]
    fn relayvsr_dry_run_scales_with_real_staged_256x256_vs_1344x768_geometry() {
        let (plugin, meta, mut slots) = (RelayVsrPlugin::new(), PrepareMeta::default(), WeightSlots::new());
        slots.insert_resource("relayvsr_config", Arc::new(RelayVsrConfig::canonical()));
        let plan_inline = |w: u32, h: u32, frames: usize| {
            let mut prep = plugin.prepare_wire("upscale", json!({"video": "v", "resolution": "1080p", "window_size": 8}), &meta).unwrap();
            prep.request_mut::<NormalizedRelayVsrRequest>().unwrap().video = RelayVideoSource::InlineFrames { width: w, height: h, fps: 24.0, frames_rgb: vec![Vec::new(); frames] };
            ModelPlugin::resolve_staged_prepared(&plugin, &mut prep, &StagedInputs::new()).unwrap();
            let g = prep.geometry.unwrap();
            let tp = ModelPlugin::build_dry_run_tape_with_options(&plugin, SmArch::Sm89, 1, 0, &g, &slots, Some(&prep), &DryRunOptions::default()).unwrap();
            let tg = ModelPlugin::build_dry_run_tape(&plugin, SmArch::Sm89, 1, 0, &g, &slots).unwrap();
            (g, tp, tg)
        };
        let ((gs, ts, tgs), (gl, tl, tgl)) = (plan_inline(256, 256, 8), plan_inline(1344, 768, 8));
        assert_eq!((gs, gl), (DenoiseGeometry::video(1024, 1024, 8), DenoiseGeometry::video(5376, 3072, 8)));
        assert_eq!(u64::from(gl.width) * u64::from(gl.height) * 4, u64::from(gs.width) * u64::from(gs.height) * 63);
        assert_eq!((ts.op_sequence_fingerprint(), tl.op_sequence_fingerprint()), (tgs.op_sequence_fingerprint(), tgl.op_sequence_fingerprint()));
        let ps = strassen::plan::DevicePrepPlan::prepare(&ts, &strassen::plan::OfflineUnknownResolver, 1);
        let pl = strassen::plan::DevicePrepPlan::prepare(&tl, &strassen::plan::OfflineUnknownResolver, 1);
        assert!(pl.max_rank_peak_bytes() > ps.max_rank_peak_bytes() * 10);
        assert!(pl.dynamic_bound_peak_bytes > ps.dynamic_bound_peak_bytes * 10);
        assert!(plan_inline(1920, 1080, 8).1.ops.is_empty());

        if ffmpeg_available() && ffprobe_available() {
            let dir = tempfile::tempdir().unwrap();
            let run_mp4 = |name: &str, w: u32, h: u32| {
                let p = dir.path().join(name);
                let mut sw = Mp4StreamWriter::start(Mp4StreamWriterConfig::new(&p, w, h).with_preset("ultrafast").with_silent()).unwrap();
                sw.push_rgb8_chunk(&vec![64u8; (w * h * 3 * 2) as usize], 2).unwrap();
                sw.finish().unwrap();
                let mut prep = plugin.prepare_wire("upscale", json!({"video": "video", "resolution": "1080p", "window_size": 8}), &meta).unwrap();
                let mut staged = StagedInputs::new();
                staged.insert(ResolvedStagedMedia::from_path("video", MediaKind::Video, p));
                ModelPlugin::resolve_staged_prepared(&plugin, &mut prep, &staged).unwrap();
                let g = prep.geometry.unwrap();
                let tape = ModelPlugin::build_dry_run_tape_with_options(&plugin, SmArch::Sm89, 1, 0, &g, &slots, Some(&prep), &DryRunOptions::default()).unwrap();
                (g, strassen::plan::DevicePrepPlan::prepare(&tape, &strassen::plan::OfflineUnknownResolver, 1))
            };
            let ((mgs, mps), (mgl, mpl)) = (run_mp4("s256.mp4", 256, 256), run_mp4("s1344.mp4", 1344, 768));
            assert_eq!((mgs.width, mgs.height, mgs.frames), (1024, 1024, 2));
            assert_eq!((mgl.width, mgl.height, mgl.frames), (5376, 3072, 2));
            assert!(mpl.max_rank_peak_bytes() > mps.max_rank_peak_bytes() * 10);
        }
    }
}
