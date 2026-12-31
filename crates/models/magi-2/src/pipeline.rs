//! End-to-end MAGI-2 audio-video generation pipeline, multi-GPU Ulysses SP + Head-EP topology,
//! Preview-to-1080p Refiner 2-stage handoff, and clean merge seams for GPU DiT execution
//! ([`Magi2GpuBackend`]) and checkpoint conversion ([`Magi2CheckpointConverter`]) (`cr-805` Phase 2B).
//!
//! Strictly `#![forbid(unsafe_code)]`, zero Python, zero `cozy-model-catalog` dependency.

#![forbid(unsafe_code)]

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use strassen::adapter::SafetensorsArchive;
use strassen::dist::UlyssesPlan;
use strassen::{DitStepMetrics, Engine};
use strassen_model::{DitMoeTierPlan, TextEncoderService};

use crate::audio_vae::{
    EarVaeConfig, decode_ear_vae_latents, decode_stable_audio_open_latents,
    load_audio_latent_stats, load_ear_vae_weights, load_stable_audio_open_decoder_weights,
};
use crate::config::{Magi2Config, Magi2Error, Magi2Variant, Result};
use crate::media::{
    MAGI2_AUDIO_SAMPLE_RATE, Magi2Mp4MuxConfig, mux_rgb8_frames_to_mp4, write_contact_sheet_png,
    write_wav_pcm16_stereo,
};
use crate::prompt::{Magi2PromptEmbeds, PromptEncodeOptions, encode_prompt_or_load_file};
use crate::sampler::{
    StreamSolver,
    DualStreamSchedule, MagCacheConfig, MagCacheController, MagCacheDecision,
    apply_refiner_noise_f32, cfg_merge_velocity_f32, flagship_noise, latent_lengths,
    preview_latent_lengths, preview_noise, tail_frames, zero_snr_ddpm_sigma,
};
use crate::vae::{
    TurboVaedConfig, TurboVaedWindowShard, decode_turbo_vaed_to_rgb8, load_turbo_vaed_weights,
};
use crate::{NonCommercialAttestation, verify_variant_license_gate};

// ============================================================================
// Quantization & Converter Merge Seam (Subagent 2: `convert_magi2_checkpoint`)
// ============================================================================

/// Target checkpoint quantization lane for `magi2_run convert`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Magi2QuantFormat {
    Nvfp4,
    W4a8,
    Int8,
    Bf16,
    Int4,
}

impl Magi2QuantFormat {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "nvfp4" => Ok(Self::Nvfp4),
            "w4a8" => Ok(Self::W4a8),
            "int8" => Ok(Self::Int8),
            "bf16" => Ok(Self::Bf16),
            "int4" => Ok(Self::Int4),
            other => Err(Magi2Error::Config(format!(
                "unsupported MAGI-2 quant format {other:?} (expected nvfp4|w4a8|int8|bf16|int4)"
            ))),
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nvfp4 => "nvfp4",
            Self::W4a8 => "w4a8",
            Self::Int8 => "int8",
            Self::Bf16 => "bf16",
            Self::Int4 => "int4",
        }
    }
}

impl fmt::Display for Magi2QuantFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Request passed to [`Magi2CheckpointConverter::convert`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Magi2ConvertRequest {
    pub variant: Magi2Variant,
    pub input_dir: PathBuf,
    pub output_path: PathBuf,
    /// Format of the experts.
    pub quant: Magi2QuantFormat,
    /// Format of every other matrix.
    pub rest: Magi2QuantFormat,
    pub delete_source_shards: bool,
    pub attestation: Option<NonCommercialAttestation>,
}

/// Structured telemetry returned by [`Magi2CheckpointConverter::convert`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Magi2ConvertReport {
    pub variant: Magi2Variant,
    pub arch: String,
    pub quant: Magi2QuantFormat,
    pub input_dir: PathBuf,
    pub output_path: PathBuf,
    pub total_tensors: usize,
    pub routed_slabs: usize,
    pub output_bytes: u64,
    pub deleted_shards: usize,
    pub elapsed_ms: f64,
}

/// Merge seam trait connecting `magi2_run convert` to Subagent 2's `convert_magi2_checkpoint`.
pub trait Magi2CheckpointConverter: Send + Sync {
    fn converter_name(&self) -> &'static str;
    fn convert(&self, req: &Magi2ConvertRequest) -> Result<Magi2ConvertReport>;
}

/// Default placeholder converter seam wired until Subagent 2's `convert_magi2_checkpoint` is
/// plugged in during coordinator merge.
#[derive(Debug, Clone, Copy, Default)]
pub struct UnwiredMagi2Converter;

impl Magi2CheckpointConverter for UnwiredMagi2Converter {
    fn converter_name(&self) -> &'static str {
        "unwired-converter-seam"
    }

    fn convert(&self, req: &Magi2ConvertRequest) -> Result<Magi2ConvertReport> {
        Err(Magi2Error::Runtime(format!(
            "MAGI-2 converter seam is not yet wired to convert_magi2_checkpoint \
             (requested {:?} {:?} {} -> {})",
            req.variant,
            req.quant,
            req.input_dir.display(),
            req.output_path.display()
        )))
    }
}

/// Enforce licensing and input validation before dispatching a checkpoint conversion through
/// `converter`.
pub fn run_magi2_convert(
    req: &Magi2ConvertRequest,
    converter: &dyn Magi2CheckpointConverter,
) -> Result<Magi2ConvertReport> {
    verify_variant_license_gate(req.variant, req.attestation.as_ref())?;
    if !req.input_dir.exists() {
        return Err(Magi2Error::Config(format!(
            "MAGI-2 convert input path does not exist: {}",
            req.input_dir.display()
        )));
    }
    converter.convert(req)
}

// ============================================================================
// Multi-GPU Ulysses SP + Head-EP Topology & GPU Backend Seam (Subagent 1)
// ============================================================================

/// Multi-GPU parallelism plan combining Ulysses Sequence Parallelism (over total tokens `S` and
/// query heads `H_q`) with Multi-Head MoE Head Expert Parallelism (sharding `moe.num_heads` —
/// `12` for Preview 114B or `16` for Flagship 482B — across `world_size` GPUs).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Magi2DistTopology {
    pub world_size: usize,
    pub seq_len: usize,
    pub num_heads_q: usize,
    pub head_dim: usize,
    pub ulysses_seq_counts: Vec<usize>,
    pub ulysses_head_counts: Vec<usize>,
    pub moe_heads_total: usize,
    pub moe_head_counts: Vec<usize>,
    pub moe_head_offsets: Vec<usize>,
    pub attn_p2p_bytes_per_layer: usize,
}

impl Magi2DistTopology {
    /// Build a validated Ulysses SP + Head-EP topology for `world_size` GPUs (`1, 2, 4, 8`, or
    /// any `P >= 1`).
    pub fn plan(world_size: usize, cfg: &Magi2Config, seq_len: usize) -> Result<Self> {
        if world_size == 0 {
            return Err(Magi2Error::Config("--gpus must be >= 1".into()));
        }
        let ulysses = UlyssesPlan::new(world_size, seq_len, cfg.num_heads_q, cfg.head_dim)
            .map_err(|e| Magi2Error::Config(format!("UlyssesPlan error: {e}")))?;

        let moe_heads_total = cfg.moe.as_ref().map_or(0, |m| m.num_heads);
        let mut moe_head_counts = Vec::with_capacity(world_size);
        let mut moe_head_offsets = Vec::with_capacity(world_size);
        let mut cursor = 0usize;
        if moe_heads_total > 0 {
            let base = moe_heads_total / world_size;
            let rem = moe_heads_total % world_size;
            for rank in 0..world_size {
                let count = base + usize::from(rank < rem);
                moe_head_offsets.push(cursor);
                moe_head_counts.push(count);
                cursor += count;
            }
        } else {
            moe_head_counts.resize(world_size, 0);
            moe_head_offsets.resize(world_size, 0);
        }

        Ok(Self {
            world_size,
            seq_len,
            num_heads_q: cfg.num_heads_q,
            head_dim: cfg.head_dim,
            ulysses_seq_counts: ulysses.seq_counts().to_vec(),
            ulysses_head_counts: ulysses.head_counts().to_vec(),
            moe_heads_total,
            moe_head_counts,
            moe_head_offsets,
            attn_p2p_bytes_per_layer: ulysses.total_attention_p2p_bytes(2),
        })
    }
}

/// One kernel parity + CUDA Graph replay bit-equivalence test result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Magi2KernelParityItem {
    pub kernel: String,
    pub passed: bool,
    pub max_abs_diff: f64,
    pub tolerance: f64,
    pub graph_replay_bit_exact: bool,
    pub detail: String,
}

/// Aggregate report emitted by `magi2_run kernel-parity`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Magi2KernelParityReport {
    pub device: i32,
    pub sm_arch: String,
    pub cuda_enabled: bool,
    pub all_passed: bool,
    pub items: Vec<Magi2KernelParityItem>,
}

/// Residency metadata returned when a DiT model is loaded into [`Magi2GpuBackend`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Magi2LoadedModelInfo {
    pub variant: Magi2Variant,
    pub backend_name: String,
    pub checkpoint_path: PathBuf,
    pub tier_plan: Option<DitMoeTierPlan>,
    pub resident_vram_mib: f64,
}

/// Inputs supplied to [`Magi2GpuBackend::denoise_step`] for one denoising step.
///
/// For CFG variants (`use_cfg = true`, e.g. `Preview114B` and `Refiner7B`), both `prompt_embeds`
/// and `null_prompt_embeds` are supplied together so the GPU executor evaluates conditional and
/// unconditional branches in a **single CFG-merged weight sweep** and returns the already-merged
/// `(video_velocity, audio_velocity)`.
#[derive(Debug, Clone)]
pub struct Magi2StepInput<'a> {
    pub step_idx: usize,
    pub total_steps: usize,
    pub variant: Magi2Variant,
    pub video_latent: &'a [f32],
    pub video_shape: [usize; 4],
    pub audio_latent: &'a [f32],
    pub audio_shape: [usize; 2],
    pub video_t: f32,
    pub audio_t: f32,
    /// Video frame rate for this stage (`req.fps` for base, `req.fps * 2.0` for Refiner 7B), used
    /// by `MagiClock` to compute exact physical-second RoPE coordinates.
    pub fps: f64,
    pub prompt_embeds: &'a [f32],
    pub prompt_seq_len: usize,
    pub null_prompt_embeds: Option<&'a [f32]>,
    pub null_prompt_seq_len: usize,
    pub use_cfg: bool,
    pub video_cfg: f32,
    pub audio_cfg: f32,
    pub cfg_rescale: f32,
    pub magcache_skip_allowed: bool,
    pub cached_moe_delta: Option<&'a [f32]>,
    pub topology: &'a Magi2DistTopology,
    pub vram_cap_bytes: Option<u64>,
}

/// Velocity predictions and telemetry returned by [`Magi2GpuBackend::denoise_step`].
#[derive(Debug, Clone)]
pub struct Magi2StepOutput {
    pub video_velocity: Vec<f32>,
    pub audio_velocity: Vec<f32>,
    /// Optional Layer-1 residual probe driving [`MagCacheController`].
    pub layer1_residual_probe: Option<Vec<f32>>,
    /// Optional MoE residual delta cached when a full sweep ran.
    pub moe_residual_delta: Option<Vec<f32>>,
    pub moe_skipped: bool,
    pub step_ms: f64,
    pub peak_vram_mib: f64,
    /// Per-step hardware breakdown (attention / MoE / NCCL comm ms, DirectDisk & PCIe H2D bytes
    /// and times, peak VRAM, and VRAM/RAM/Disk slab hit counts) reported by real GPU backends.
    pub dit_metrics: Option<DitStepMetrics>,
}

/// Merge seam trait connecting [`run_magi2_generate`] and `magi2_run` to Subagent 1's
/// `DitMoeGpuExecutor` (10-line adapter on merge!).
pub trait Magi2GpuBackend: Send + Sync {
    fn backend_name(&self) -> &'static str;

    /// Load a validated MAGI-2 DiT checkpoint (`Preview114B`, `Refiner7B`, or `Flagship482B`)
    /// onto `topology.world_size` GPUs under optional `vram_cap_bytes`.
    fn load_model(
        &mut self,
        variant: Magi2Variant,
        config: &Magi2Config,
        checkpoint: &Path,
        topology: &Magi2DistTopology,
        vram_cap_bytes: Option<u64>,
    ) -> Result<Magi2LoadedModelInfo>;

    /// Execute one denoising step (single weight pass, CFG-merged when `input.use_cfg == true`).
    fn denoise_step(&mut self, input: &Magi2StepInput<'_>) -> Result<Magi2StepOutput>;

    /// Optional backend-specific GPU parity checks appended to `magi2_run kernel-parity`.
    fn run_extra_kernel_parity(&self, _device: i32) -> Result<Vec<Magi2KernelParityItem>> {
        Ok(Vec::new())
    }

    /// Release all loaded DiT GPU / pinned-RAM weights before running downstream VAEs.
    fn unload_model(&mut self) {}

    /// Peak VRAM observed across all loaded models / steps (MiB per GPU).
    fn peak_vram_mib(&self) -> f64 {
        0.0
    }
}

/// Default placeholder DiT backend seam wired until Subagent 1's `DitMoeGpuExecutor` is plugged
/// in during coordinator merge.
#[derive(Debug, Clone, Copy, Default)]
pub struct UnwiredDitGpuBackend;

impl Magi2GpuBackend for UnwiredDitGpuBackend {
    fn backend_name(&self) -> &'static str {
        "unwired-dit-gpu-backend-seam"
    }

    fn load_model(
        &mut self,
        variant: Magi2Variant,
        _config: &Magi2Config,
        checkpoint: &Path,
        topology: &Magi2DistTopology,
        _vram_cap_bytes: Option<u64>,
    ) -> Result<Magi2LoadedModelInfo> {
        Err(Magi2Error::Runtime(format!(
            "MAGI-2 GPU DiT backend seam is not yet wired to DitMoeGpuExecutor \
             (requested {variant:?} checkpoint {} across {} GPU(s))",
            checkpoint.display(),
            topology.world_size
        )))
    }

    fn denoise_step(&mut self, _input: &Magi2StepInput<'_>) -> Result<Magi2StepOutput> {
        Err(Magi2Error::Runtime(
            "MAGI-2 GPU DiT backend seam is not yet wired to DitMoeGpuExecutor".into(),
        ))
    }
}

// ============================================================================
// Start noise from a file and the refiner's enlarged latents
// ============================================================================

fn read_noise(path: &Path, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let file = crate::convert::SafetensorsFileReader::open(path)?;
    let info = file
        .tensor_info(name)
        .ok_or_else(|| Magi2Error::Config(format!("{} has no {name}", path.display())))?;
    if info.shape.iter().map(|&d| d as usize).ne(shape.iter().copied()) {
        return Err(Magi2Error::Shape(format!("{name} is {:?}, the film needs {shape:?}", info.shape)));
    }
    file.read_f32(name)
}

fn write_capture(path: &Path, tensors: &[(&str, &[usize], &[f32])]) -> Result<()> {
    let bytes = strassen_model::adapters::encode_f32_safetensors(&Default::default(), tensors, usize::MAX)
        .map_err(|e| Magi2Error::Io(e.to_string()))?;
    Ok(std::fs::write(path, bytes)?)
}

/// First, last and three steps between, counted from 1.
fn capture_steps(steps: usize) -> [usize; 5] {
    [1, (steps / 4).max(1), (steps / 2).max(1), (3 * steps / 4).max(1), steps]
}

/// The latents and time a step was given, and what it made of them if there's one branch only.
fn capture_state(dir: &Path, input: &Magi2StepInput<'_>, out: Option<&Magi2StepOutput>) -> Result<()> {
    let time = [input.video_t, input.audio_t];
    let mut t: Vec<(&str, &[usize], &[f32])> = vec![
        ("time", &[2], &time),
        ("video_latent", &input.video_shape, input.video_latent),
        ("audio_latent", &input.audio_shape, input.audio_latent),
    ];
    if let Some(o) = out {
        t.push(("cond_video", &input.video_shape, &o.video_velocity));
        t.push(("cond_audio", &input.audio_shape, &o.audio_velocity));
    }
    write_capture(&dir.join(format!("step_{:03}.safetensors", input.step_idx + 1)), &t)
}

/// What makes a film this film: its request, start noise and text. A file of another one is refused.
fn resume_key(req: &Magi2GenerateRequest, video: &[f32], audio: &[f32], text: &Magi2PromptEmbeds) -> Result<String> {
    let mut hash = cozytensors::sha256::Sha256::new();
    let what = format!("{:?} {} {} {} {} {:?}", req.variant, req.width, req.height, req.seconds, req.fps, req.steps);
    hash.update(what.as_bytes());
    hash.update(req.checkpoint.to_string_lossy().as_bytes());
    for part in [video, audio, &text.prompt_embeds] {
        for v in part {
            hash.update(&v.to_le_bytes());
        }
    }
    Ok(cozytensors::sha256::hex(&hash.finish()))
}

fn write_resume(
    path: &Path,
    key: &str,
    done: usize,
    video: (&[usize], &[f32]),
    audio: (&[usize], &[f32]),
) -> Result<()> {
    let part = path.with_extension("part");
    let meta = [("film".to_owned(), key.to_owned()), ("done".to_owned(), done.to_string())];
    let tensors = [("video_latent", video.0, video.1), ("audio_latent", audio.0, audio.1)];
    let bytes = strassen_model::adapters::encode_f32_safetensors(&meta.into_iter().collect(), &tensors, usize::MAX)
        .map_err(|e| Magi2Error::Io(e.to_string()))?;
    std::fs::write(&part, bytes)?;
    Ok(std::fs::rename(part, path)?)
}

fn read_resume(path: &Path, key: &str, video: &[usize], audio: &[usize]) -> Result<(usize, Vec<f32>, Vec<f32>)> {
    let file = SafetensorsArchive::from_file(path)
        .map_err(|e| Magi2Error::Io(format!("read {}: {e}", path.display())))?;
    if file.metadata_str("film") != Some(key) {
        return Err(Magi2Error::Config(format!("{} belongs to another film", path.display())));
    }
    let done = file.metadata_str("done").and_then(|d| d.parse().ok()).ok_or_else(|| {
        Magi2Error::Config(format!("{} doesn't say how many steps are done", path.display()))
    })?;
    Ok((done, read_noise(path, "video_latent", video)?, read_noise(path, "audio_latent", audio)?))
}

/// Each branch's velocity before guidance, with the latents and time it was given.
fn capture_branches(dir: &Path, input: &Magi2StepInput<'_>, backend: &mut dyn Magi2GpuBackend) -> Result<()> {
    let time = [input.video_t, input.audio_t];
    let mut branch = |scale: f32| {
        let mut one = input.clone();
        (one.video_cfg, one.audio_cfg, one.magcache_skip_allowed) = (scale, scale, false);
        backend.denoise_step(&one)
    };
    let cond = branch(1.0)?;
    let uncond = if input.use_cfg { Some(branch(0.0)?) } else { None };
    let mut t: Vec<(&str, &[usize], &[f32])> = vec![
        ("time", &[2], &time),
        ("video_latent", &input.video_shape, input.video_latent),
        ("audio_latent", &input.audio_shape, input.audio_latent),
        ("cond_video", &input.video_shape, &cond.video_velocity),
        ("cond_audio", &input.audio_shape, &cond.audio_velocity),
    ];
    if let Some(u) = &uncond {
        t.push(("uncond_video", &input.video_shape, &u.video_velocity));
        t.push(("uncond_audio", &input.audio_shape, &u.audio_velocity));
    }
    write_capture(&dir.join(format!("step_{:03}.safetensors", input.step_idx + 1)), &t)
}

/// Trilinear upsampling on `[C, T, H, W]` with `align_corners = true`, verbatim from
/// `MAGI-2-preview/inference/pipeline/inference_engine.py::evaluate_magi2_refiner_with_latent`:
/// `F.interpolate(latent_video, size=(2 * T - 1, H_ref, W_ref), mode="trilinear", align_corners=True)`.
pub fn trilinear_upsample_ncthw_align_corners_f32(
    src: &[f32],
    channels: usize,
    src_thw: [usize; 3],
    dst_thw: [usize; 3],
) -> Result<Vec<f32>> {
    let [st, sh, sw] = src_thw;
    let [dt, dh, dw] = dst_thw;
    if channels == 0 || st == 0 || sh == 0 || sw == 0 || dt == 0 || dh == 0 || dw == 0 {
        return Err(Magi2Error::Shape(format!(
            "trilinear_upsample requires positive dims: C={channels}, src={src_thw:?}, dst={dst_thw:?}"
        )));
    }
    let expected = channels * st * sh * sw;
    if src.len() != expected {
        return Err(Magi2Error::Shape(format!(
            "trilinear_upsample src len {} != {expected}",
            src.len()
        )));
    }
    let axis_coords = |src_n: usize, dst_n: usize| -> Vec<(usize, usize, f32)> {
        (0..dst_n)
            .map(|i| {
                if dst_n == 1 || src_n == 1 {
                    (0, 0, 0.0)
                } else {
                    let pos = (i as f64) * ((src_n - 1) as f64) / ((dst_n - 1) as f64);
                    let lo = (pos.floor() as usize).min(src_n - 1);
                    let hi = (lo + 1).min(src_n - 1);
                    let frac = (pos - (lo as f64)) as f32;
                    (lo, hi, frac)
                }
            })
            .collect()
    };
    let tz = axis_coords(st, dt);
    let ty = axis_coords(sh, dh);
    let tx = axis_coords(sw, dw);

    let mut out = vec![0.0_f32; channels * dt * dh * dw];
    let src_plane = st * sh * sw;
    let dst_plane = dt * dh * dw;

    for c in 0..channels {
        let s_c = &src[c * src_plane..(c + 1) * src_plane];
        let d_c = &mut out[c * dst_plane..(c + 1) * dst_plane];
        let at = |t: usize, h: usize, w: usize| s_c[(t * sh + h) * sw + w];

        for (ot, &(t0, t1, ft)) in tz.iter().enumerate() {
            let wt0 = 1.0 - ft;
            for (oh, &(h0, h1, fh)) in ty.iter().enumerate() {
                let wh0 = 1.0 - fh;
                let dst_row = (ot * dh + oh) * dw;
                for (ow, &(w0, w1, fw)) in tx.iter().enumerate() {
                    let ww0 = 1.0 - fw;
                    let c000 = at(t0, h0, w0);
                    let c001 = at(t0, h0, w1);
                    let c010 = at(t0, h1, w0);
                    let c011 = at(t0, h1, w1);
                    let c100 = at(t1, h0, w0);
                    let c101 = at(t1, h0, w1);
                    let c110 = at(t1, h1, w0);
                    let c111 = at(t1, h1, w1);

                    let c00 = c000 * ww0 + c001 * fw;
                    let c01 = c010 * ww0 + c011 * fw;
                    let c10 = c100 * ww0 + c101 * fw;
                    let c11 = c110 * ww0 + c111 * fw;

                    let c0 = c00 * wh0 + c01 * fh;
                    let c1 = c10 * wh0 + c11 * fh;
                    d_c[dst_row + ow] = c0 * wt0 + c1 * ft;
                }
            }
        }
    }
    Ok(out)
}

// ============================================================================
// End-to-End Generation Orchestrator (`run_magi2_generate`)
// ============================================================================

/// Full end-to-end MAGI-2 generation request covering both Apache-2.0 Preview 114B (+ optional
/// 1080p Refiner 7B) and BYO non-commercial Flagship 482B.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Magi2GenerateRequest {
    pub variant: Magi2Variant,
    pub checkpoint: PathBuf,
    pub refiner_checkpoint: Option<PathBuf>,
    pub video_vae_path: Option<PathBuf>,
    pub audio_vae_path: Option<PathBuf>,
    pub audio_stats_path: Option<PathBuf>,
    pub text_encoder_path: Option<PathBuf>,
    pub prompt_embeds_path: Option<PathBuf>,
    pub save_prompt_embeds_path: Option<PathBuf>,
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub output_mp4: PathBuf,
    pub wav_output: Option<PathBuf>,
    pub contact_sheet_png: Option<PathBuf>,
    pub gpus: usize,
    pub vram_cap_gib: Option<f64>,
    pub steps: Option<usize>,
    pub refiner_steps: Option<usize>,
    pub height: usize,
    pub width: usize,
    pub refiner_height: Option<usize>,
    pub refiner_width: Option<usize>,
    pub seconds: f64,
    pub fps: f64,
    pub seed: u64,
    /// Start noise from a file (`video_noise [C,T,H,W]`, `audio_noise [L,C]`, for the refiner
    /// `refiner_noise`) instead of the seed, to repeat a film of the original.
    pub noise_path: Option<PathBuf>,
    /// Folder that gets the start noise, both text features, the velocity of each branch at the first
    /// step, the latents at a few more and the last ones.
    pub capture_dir: Option<PathBuf>,
    /// File that gets the latents after every step. If it's there at the start and belongs to this
    /// film, the film goes on from it.
    pub resume_path: Option<PathBuf>,
    pub magcache: bool,
    pub attestation: Option<NonCommercialAttestation>,
}

/// Machine-readable benchmark & artifact report returned by [`run_magi2_generate`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Magi2GenerateReport {
    pub variant: Magi2Variant,
    pub backend_name: String,
    pub gpus: usize,
    pub vram_cap_gib: Option<f64>,
    pub prompt_source: String,
    pub prompt_seq_len: usize,
    pub width: usize,
    pub height: usize,
    pub output_fps: f64,
    pub seconds: f64,
    pub seed: u64,
    pub base_steps: usize,
    pub refiner_steps: usize,
    pub magcache_enabled: bool,
    pub magcache_skips: usize,
    pub video_latent_shape: [usize; 4],
    pub audio_latent_shape: [usize; 2],
    pub ulysses_seq_counts: Vec<usize>,
    pub ulysses_head_counts: Vec<usize>,
    pub moe_head_ep_counts: Vec<usize>,
    pub prompt_encode_ms: f64,
    pub base_denoise_ms: f64,
    pub base_per_step_ms: f64,
    pub refiner_denoise_ms: f64,
    pub video_vae_ms: f64,
    pub audio_vae_ms: f64,
    pub mux_ms: f64,
    pub total_ms: f64,
    pub peak_vram_mib: f64,
    /// Aggregated DiT GPU hardware telemetry across all base & refiner steps (`None` for mock/CPU
    /// backends that do not report [`DitStepMetrics`]).
    pub dit_metrics: Option<DitStepMetrics>,
    /// Measured aggregate DirectDisk streaming throughput (`GB/s`, `0.0` if no disk reads).
    pub disk_read_gbps: f64,
    /// Measured aggregate PCIe Host-to-Device streaming throughput (`GB/s`, `0.0` if no H2D).
    pub h2d_pcie_gbps: f64,
    pub output_mp4: PathBuf,
    pub wav_output: Option<PathBuf>,
    pub contact_sheet_png: Option<PathBuf>,
    pub output_frames: usize,
    pub audio_samples: usize,
    pub sample_rate: u32,
}

/// Execute the full MAGI-2 end-to-end audio-video pipeline:
/// 1. Enforce [`verify_variant_license_gate`] (`Flagship482B` refuses loudly without attestation).
/// 2. Encode or load Qwen3.5-27B layer-61 text embeddings (`--prompt-embeds` or live `qwen-lm`).
/// 3. Plan `UlyssesPlan` + `Head-EP` across `req.gpus` and run base diffusion (Preview 114B
///    CFG-merged single weight pass or Flagship 482B 16-step shifted Euler) + optional `MagCache`.
/// 4. Optionally run Preview Stage-2 1080p `Refiner7B` (trilinear `align_corners=true` upsample +
///    ZeroSNR DDPM noise injection at `noise_value = 220` + 5 CFG steps + `2x` FPS).
/// 5. Decode video via `TurboVAED` (`TurboV3-Wan22-TinyShallow_7_7` or `MAGI-2-TurboVAED`) -> RGB8.
/// 6. Decode audio via `StableAudioOpenDecoder` (Preview, `441/512` sinc resample -> 44.1 kHz)
///    or `EAR_VAE` (Flagship, 44.1 kHz).
/// 7. Mux H.264 + AAC `.mp4` via `platform::tools::ffmpeg` + optional WAV + keyframe PNG strip.
pub fn run_magi2_generate(
    req: &Magi2GenerateRequest,
    backend: &mut dyn Magi2GpuBackend,
    text_encoder: Option<&dyn TextEncoderService>,
    vae_engine: Arc<Engine>,
) -> Result<Magi2GenerateReport> {
    let t_total = Instant::now();
    if req.variant == Magi2Variant::Refiner7B {
        return Err(Magi2Error::Config(
            "generate --variant must be preview-114b or flagship-482b (pass refiner via --refiner)"
                .into(),
        ));
    }
    verify_variant_license_gate(req.variant, req.attestation.as_ref())?;
    if req.height == 0 || req.width == 0 || !req.height.is_multiple_of(16) || !req.width.is_multiple_of(16) {
        return Err(Magi2Error::Config(format!(
            "height ({}) and width ({}) must be positive multiples of 16",
            req.height, req.width
        )));
    }
    if req.gpus == 0 {
        return Err(Magi2Error::Config("--gpus must be >= 1".into()));
    }

    let mut base_cfg = match req.variant {
        Magi2Variant::Preview114B => Magi2Config::preview_114b(),
        Magi2Variant::Flagship482B => Magi2Config::flagship_482b(),
        Magi2Variant::Refiner7B => unreachable!(),
    };
    if let Some(steps) = req.steps {
        if steps == 0 {
            return Err(Magi2Error::Config("--steps must be >= 1".into()));
        }
        base_cfg.eval.num_inference_steps = steps;
    }
    base_cfg.validate()?;

    let vram_cap_bytes = req
        .vram_cap_gib
        .filter(|&g| g.is_finite() && g > 0.0)
        .map(|g| (g * 1024.0 * 1024.0 * 1024.0) as u64);

    // 1. Prompt conditioning (live Qwen3.5-27B OR cached .safetensors)
    let t_prompt = Instant::now();
    let prompt_embeds = encode_prompt_or_load_file(
        &req.prompt,
        req.negative_prompt.as_deref(),
        &[],
        &PromptEncodeOptions {
            prompt_embeds_path: req.prompt_embeds_path.as_deref(),
            save_prompt_embeds_path: req.save_prompt_embeds_path.as_deref(),
            text_encoder,
            tokenizer: None,
            include_uncond: base_cfg.eval.use_cfg,
            raw_prompt: matches!(req.variant, Magi2Variant::Preview114B | Magi2Variant::Refiner7B),
        },
    )?;
    let prompt_encode_ms = t_prompt.elapsed().as_secs_f64() * 1000.0;

    // 2. Latent shapes & multi-GPU Ulysses + Head-EP topology
    let latent_h = req.height / base_cfg.eval.vae_stride[1];
    let latent_w = req.width / base_cfg.eval.vae_stride[2];
    let (video_t, audio_t) = match req.variant {
        Magi2Variant::Preview114B => preview_latent_lengths(
            req.seconds,
            req.fps,
            base_cfg.eval.vae_stride[0],
            base_cfg.eval.data_proxy.audio_latent_fps,
        )?,
        Magi2Variant::Flagship482B => {
            latent_lengths(req.seconds, req.fps, base_cfg.eval.vae_stride[0])?
        }
        Magi2Variant::Refiner7B => unreachable!(),
    };
    let video_tokens = video_t * latent_h * latent_w;
    let total_seq_len = video_tokens + audio_t + prompt_embeds.seq_len;
    let topology = Magi2DistTopology::plan(req.gpus, &base_cfg, total_seq_len)?;

    let schedule = DualStreamSchedule::from_config(&base_cfg, vec![req.seed])?;
    let magcache_cfg = if req.magcache {
        match req.variant {
            Magi2Variant::Preview114B => MagCacheConfig::conservative_preview(),
            Magi2Variant::Flagship482B => MagCacheConfig::conservative_flagship(),
            Magi2Variant::Refiner7B => MagCacheConfig::disabled(),
        }
    } else {
        MagCacheConfig::disabled()
    };
    let mut magcache = MagCacheController::new(magcache_cfg, schedule.steps);

    // 3. Base DiT denoising loop
    let _loaded_base = backend.load_model(
        req.variant,
        &base_cfg,
        &req.checkpoint,
        &topology,
        vram_cap_bytes,
    )?;

    let mut video_shape = [base_cfg.video_in_channels, video_t, latent_h, latent_w];
    let audio_shape = [audio_t, base_cfg.audio_in_channels];
    let (video_len, audio_len) = (video_shape.iter().product(), audio_shape.iter().product());
    let (mut video_latent, mut audio_latent) = match &req.noise_path {
        Some(p) => (
            read_noise(p, "video_noise", &video_shape)?,
            read_noise(p, "audio_noise", &audio_shape)?,
        ),
        None if req.variant == Magi2Variant::Flagship482B => (
            flagship_noise(req.seed, "base_video", video_len),
            flagship_noise(req.seed, "base_audio", audio_len),
        ),
        None => preview_noise(req.seed, video_len, audio_len),
    };
    let (mut video_solver, mut audio_solver) = schedule.solvers()?;

    if let Some(dir) = &req.capture_dir {
        std::fs::create_dir_all(dir)?;
        let text = [prompt_embeds.seq_len, prompt_embeds.hidden_dim];
        let null_text = [prompt_embeds.null_seq_len, prompt_embeds.hidden_dim];
        let mut t: Vec<(&str, &[usize], &[f32])> = vec![
            ("video_noise", &video_shape, &video_latent),
            ("audio_noise", &audio_shape, &audio_latent),
            ("prompt_embeds", &text, &prompt_embeds.prompt_embeds),
        ];
        if let Some(n) = &prompt_embeds.null_prompt_embeds {
            t.push(("null_prompt_embeds", &null_text, n));
        }
        write_capture(&dir.join("inputs.safetensors"), &t)?;
        std::fs::write(
            dir.join("request.json"),
            serde_json::to_vec_pretty(req).map_err(|e| Magi2Error::Io(e.to_string()))?,
        )?;
    }

    let resume_key = resume_key(req, &video_latent, &audio_latent, &prompt_embeds)?;
    let mut first_step = 0;
    if let Some(path) = &req.resume_path {
        if !matches!(video_solver, StreamSolver::Euler(_)) {
            return Err(Magi2Error::Config("only a film without a multistep solver can go on from a file".into()));
        }
        if path.exists() {
            (first_step, video_latent, audio_latent) =
                read_resume(path, &resume_key, &video_shape, &audio_shape)?;
            eprintln!("[magi2 base] goes on after step {first_step}/{}", schedule.steps);
        }
    }

    let t_base = Instant::now();
    let mut peak_vram_mib = backend.peak_vram_mib();
    let mut agg_dit_metrics: Option<DitStepMetrics> = None;
    for step_idx in first_step..schedule.steps {
        let vt = schedule.video_sigmas[step_idx];
        let vt_next = schedule.video_sigmas[step_idx + 1];

        let step_in = Magi2StepInput {
            step_idx,
            total_steps: schedule.steps,
            variant: req.variant,
            video_latent: &video_latent,
            video_shape,
            audio_latent: &audio_latent,
            audio_shape,
            video_t: schedule.video_times[step_idx],
            audio_t: schedule.audio_times[step_idx],
            fps: req.fps,
            prompt_embeds: &prompt_embeds.prompt_embeds,
            prompt_seq_len: prompt_embeds.seq_len,
            null_prompt_embeds: prompt_embeds.null_prompt_embeds.as_deref(),
            null_prompt_seq_len: prompt_embeds.null_seq_len,
            use_cfg: schedule.use_cfg,
            video_cfg: schedule.video_cfg,
            audio_cfg: schedule.audio_cfg,
            cfg_rescale: schedule.cfg_rescale,
            magcache_skip_allowed: magcache.is_enabled(),
            cached_moe_delta: magcache.cached_delta(),
            topology: &topology,
            vram_cap_bytes,
        };
        let capture = req.capture_dir.as_ref().filter(|_| capture_steps(schedule.steps).contains(&(step_idx + 1)));
        // With guidance each branch alone costs a pass of its own, so only once.
        if let Some(dir) = capture.filter(|_| schedule.use_cfg) {
            if step_idx == 0 { capture_branches(dir, &step_in, backend)? } else { capture_state(dir, &step_in, None)? }
        }
        let out = backend.denoise_step(&step_in)?;
        if let Some(dir) = capture.filter(|_| !schedule.use_cfg) {
            capture_state(dir, &step_in, Some(&out))?;
        }
        peak_vram_mib = peak_vram_mib.max(out.peak_vram_mib);
        if let Some(ref m) = out.dit_metrics {
            accumulate_dit_metrics(&mut agg_dit_metrics, m);
            let rms = |xs: &[f32]| -> f64 {
                if xs.is_empty() {
                    return 0.0;
                }
                (xs.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>() / xs.len() as f64)
                    .sqrt()
            };
            if schedule.steps <= 30 || step_idx < 3 || step_idx + 1 == schedule.steps || (step_idx + 1) % 10 == 0 {
                eprintln!(
                    "[magi2 base {}/{}] t={:.4}->{:.4} step={:.1}ms v_vel_rms={:.3} a_vel_rms={:.3} z_v_rms={:.3} z_a_rms={:.3} h2d={:.2}GiB disk={:.2}GiB peak_vram={:.2}GiB skip={}",
                    step_idx + 1,
                    schedule.steps,
                    vt,
                    vt_next,
                    m.step_ms,
                    rms(&out.video_velocity),
                    rms(&out.audio_velocity),
                    rms(&video_latent),
                    rms(&audio_latent),
                    m.h2d_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    m.disk_read_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    m.peak_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    out.moe_skipped,
                );
            }
        }

        if let Some(ref probe) = out.layer1_residual_probe {
            let decision = magcache.decide_after_layer1(step_idx, probe)?;
            if matches!(decision, MagCacheDecision::RunFull { .. })
                && let Some(delta) = out.moe_residual_delta
            {
                magcache.update_cached_delta(delta);
            }
        } else if !out.moe_skipped
            && let Some(delta) = out.moe_residual_delta
        {
            magcache.update_cached_delta(delta);
        }

        video_solver.step(step_idx, &mut video_latent, &out.video_velocity)?;
        audio_solver.step(step_idx, &mut audio_latent, &out.audio_velocity)?;
        if let Some(path) = &req.resume_path {
            write_resume(path, &resume_key, step_idx + 1, (&video_shape, &video_latent), (&audio_shape, &audio_latent))?;
        }
    }
    let base_denoise_ms = t_base.elapsed().as_secs_f64() * 1000.0;
    let base_per_step_ms = base_denoise_ms / (schedule.steps as f64);

    if let Some(dir) = &req.capture_dir {
        write_capture(
            &dir.join("latents.safetensors"),
            &[
                ("video_latent", &video_shape, &video_latent),
                ("audio_latent", &audio_shape, &audio_latent),
            ],
        )?;
    }

    // 4. Optional Stage-2 1080p Refiner handoff (Preview 114B -> Refiner 7B)
    let mut output_width = req.width;
    let mut output_height = req.height;
    let mut output_fps = req.fps;
    let mut refiner_steps_run = 0usize;
    let mut refiner_denoise_ms = 0.0_f64;

    if let Some(ref refiner_ckpt) = req.refiner_checkpoint {
        let mut ref_cfg = Magi2Config::refiner_7b();
        if let Some(rs) = req.refiner_steps {
            if rs == 0 {
                return Err(Magi2Error::Config("--refiner-steps must be >= 1".into()));
            }
            ref_cfg.eval.num_inference_steps = rs;
        }
        ref_cfg.validate()?;

        let target_h = req.refiner_height.unwrap_or(1088);
        let target_w = req.refiner_width.unwrap_or(1920);
        if target_h == 0 || target_w == 0 || !target_h.is_multiple_of(16) || !target_w.is_multiple_of(16) {
            return Err(Magi2Error::Config(format!(
                "refiner resolution {target_w}x{target_h} must be positive multiples of 16"
            )));
        }
        let ref_t = video_shape[1] * 2 - 1;
        let ref_h = target_h / ref_cfg.eval.vae_stride[1];
        let ref_w = target_w / ref_cfg.eval.vae_stride[2];

        // Trilinear upsample (align_corners=true) + ZeroSNR DDPM noise injection at noise_value=220
        video_latent = trilinear_upsample_ncthw_align_corners_f32(
            &video_latent,
            video_shape[0],
            [video_shape[1], video_shape[2], video_shape[3]],
            [ref_t, ref_h, ref_w],
        )?;
        video_shape = [video_shape[0], ref_t, ref_h, ref_w];
        let noise_val = ref_cfg.eval.refiner_noise_value.unwrap_or(220) as usize;
        if noise_val > 0 {
            let sigma = zero_snr_ddpm_sigma(noise_val)?;
            let eps = match &req.noise_path {
                Some(p) => read_noise(p, "refiner_noise", &video_shape)?,
                None => preview_noise(req.seed.wrapping_add(1), video_latent.len(), 0).0,
            };
            apply_refiner_noise_f32(&mut video_latent, &eps, sigma)?;
        }

        let ref_seq_len = ref_t * ref_h * ref_w + prompt_embeds.seq_len;
        let ref_topology = Magi2DistTopology::plan(req.gpus, &ref_cfg, ref_seq_len)?;
        let ref_schedule = DualStreamSchedule::from_config(&ref_cfg, vec![req.seed])?;
        let (mut refiner_solver, _) = ref_schedule.solvers()?;
        let _loaded_ref = backend.load_model(
            Magi2Variant::Refiner7B,
            &ref_cfg,
            refiner_ckpt,
            &ref_topology,
            vram_cap_bytes,
        )?;

        let t_ref = Instant::now();
        // Verbatim `magi2_refiner.json`: `audio_noise_scale = -1.0` -> pass 0 audio tokens to
        // Refiner and preserve Preview's `audio_latent` verbatim!
        for step_idx in 0..ref_schedule.steps {
            let vt = ref_schedule.video_sigmas[step_idx];
            let vt_next = ref_schedule.video_sigmas[step_idx + 1];
            let step_in = Magi2StepInput {
                step_idx,
                total_steps: ref_schedule.steps,
                variant: Magi2Variant::Refiner7B,
                video_latent: &video_latent,
                video_shape,
                audio_latent: &[],
                audio_shape: [0, ref_cfg.audio_in_channels],
                video_t: ref_schedule.video_times[step_idx],
                audio_t: 0.0,
                fps: req.fps * 2.0,
                prompt_embeds: &prompt_embeds.prompt_embeds,
                prompt_seq_len: prompt_embeds.seq_len,
                null_prompt_embeds: prompt_embeds.null_prompt_embeds.as_deref(),
                null_prompt_seq_len: prompt_embeds.null_seq_len,
                use_cfg: ref_schedule.use_cfg,
                video_cfg: ref_schedule.video_cfg,
                audio_cfg: ref_schedule.audio_cfg,
                cfg_rescale: ref_schedule.cfg_rescale,
                magcache_skip_allowed: false,
                cached_moe_delta: None,
                topology: &ref_topology,
                vram_cap_bytes,
            };
            let out = backend.denoise_step(&step_in)?;
            peak_vram_mib = peak_vram_mib.max(out.peak_vram_mib);
            if let Some(ref m) = out.dit_metrics {
                accumulate_dit_metrics(&mut agg_dit_metrics, m);
                eprintln!(
                    "[magi2 refiner {}/{}] t={:.4}->{:.4} step={:.1}ms peak_vram={:.2}GiB",
                    step_idx + 1,
                    ref_schedule.steps,
                    vt,
                    vt_next,
                    m.step_ms,
                    m.peak_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                );
            }
            refiner_solver.step(step_idx, &mut video_latent, &out.video_velocity)?;
        }
        refiner_denoise_ms = t_ref.elapsed().as_secs_f64() * 1000.0;
        refiner_steps_run = ref_schedule.steps;
        output_width = target_w;
        output_height = target_h;
        output_fps = req.fps * 2.0;
    }

    // Release all DiT GPU/pinned-RAM weights before running TurboVAED & Audio VAE!
    backend.unload_model();

    // 5. Video VAE Decode (`MAGI-2-TurboVAED` / `TurboV3-Wan22-TinyShallow_7_7`)
    let t_vvae = Instant::now();
    // Only the Flagship repeats its last frame, at 25 frames a second.
    let tail = if req.variant == Magi2Variant::Flagship482B { tail_frames(output_fps) } else { 0 };
    let video_decoded = if let Some(ref vae_path) = req.video_vae_path {
        let (store, mut vae_cfg) = load_turbo_vaed_weights(vae_path, "model")?;
        if req.variant == Magi2Variant::Preview114B {
            let preview_defaults = TurboVaedConfig::preview_tiny_shallow_7_7();
            if vae_cfg.latent_channels != preview_defaults.latent_channels {
                vae_cfg = preview_defaults;
            }
        }
        let shard = if req.gpus > 1 {
            // Single-process decode gathers across all windows; multi-GPU rank workers call
            // `TurboVaedWindowShard::new(rank, world_size)` directly.
            let _ = TurboVaedWindowShard::new(0, req.gpus)?;
            None
        } else {
            None
        };
        decode_turbo_vaed_to_rgb8(
            Arc::clone(&vae_engine),
            store,
            &vae_cfg,
            &video_latent,
            video_shape,
            tail,
            vram_cap_bytes,
            shard,
        )?
    } else {
        return Err(Magi2Error::Config(
            "generate requires --video-vae <path> (MAGI-2-TurboVAED or TurboV3-Wan22-TinyShallow_7_7)"
                .into(),
        ));
    };
    let video_vae_ms = t_vvae.elapsed().as_secs_f64() * 1000.0;

    // 6. Audio VAE Decode (`StableAudioOpenDecoder` for Preview 114B, `EAR_VAE` for Flagship 482B)
    let t_avae = Instant::now();
    let decoded_audio: Option<(Vec<f32>, Vec<f32>, u32)> = if let Some(ref audio_path) = req.audio_vae_path {
        match req.variant {
            Magi2Variant::Preview114B => {
                let (store, sa_cfg) = load_stable_audio_open_decoder_weights(audio_path, "model")?;
                let (l, r) = decode_stable_audio_open_latents(
                    Arc::clone(&vae_engine),
                    store,
                    &sa_cfg,
                    &audio_latent,
                    audio_shape[0],
                    true,
                    vram_cap_bytes,
                )?;
                Some((l, r, sa_cfg.sample_rate as u32))
            }
            Magi2Variant::Flagship482B => {
                let store = load_ear_vae_weights(audio_path, "model")?;
                let ear_cfg = EarVaeConfig::canonical();
                let stats = Some(load_audio_latent_stats(req.audio_stats_path.as_ref().ok_or_else(
                    || Magi2Error::Config("the Flagship's sound needs its latent statistics (--audio-stats)".into()),
                )?)?);
                let (l, r) = decode_ear_vae_latents(
                    Arc::clone(&vae_engine),
                    store,
                    &ear_cfg,
                    stats.as_ref(),
                    &audio_latent,
                    audio_shape[0],
                    vram_cap_bytes,
                )?;
                Some((l, r, ear_cfg.sample_rate as u32))
            }
            Magi2Variant::Refiner7B => unreachable!(),
        }
    } else {
        None
    };
    let audio_vae_ms = t_avae.elapsed().as_secs_f64() * 1000.0;

    // 7. Media Export (optional WAV + FFmpeg H.264/AAC MP4 + keyframe contact-sheet PNG strip)
    let t_mux = Instant::now();
    let sample_rate = decoded_audio
        .as_ref()
        .map_or(MAGI2_AUDIO_SAMPLE_RATE, |(_, _, sr)| *sr);
    let audio_samples = decoded_audio.as_ref().map_or(0, |(l, _, _)| l.len());
    if let (Some(wav_path), Some((l, r, sr))) = (&req.wav_output, &decoded_audio) {
        write_wav_pcm16_stereo(wav_path, l, r, *sr)?;
    }

    let mut mux_cfg = Magi2Mp4MuxConfig::new(
        video_decoded.width as u32,
        video_decoded.height as u32,
        output_fps,
    );
    mux_cfg.audio_sample_rate = sample_rate;
    let audio_ref = decoded_audio
        .as_ref()
        .map(|(l, r, _)| (l.as_slice(), r.as_slice()));
    let _mux_summary = mux_rgb8_frames_to_mp4(
        &req.output_mp4,
        &video_decoded.rgb8,
        video_decoded.num_frames,
        audio_ref,
        &mux_cfg,
    )?;

    if let Some(ref sheet_path) = req.contact_sheet_png {
        let _ = write_contact_sheet_png(
            sheet_path,
            &video_decoded.rgb8,
            video_decoded.num_frames,
            video_decoded.width as u32,
            video_decoded.height as u32,
            8,
            320,
        )?;
    }
    let mux_ms = t_mux.elapsed().as_secs_f64() * 1000.0;
    let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
    let (disk_read_gbps, h2d_pcie_gbps) = match &agg_dit_metrics {
        Some(m) => {
            let disk = if m.disk_read_ms > 0.0 {
                (m.disk_read_bytes as f64 / 1e9) / (m.disk_read_ms / 1e3)
            } else {
                0.0
            };
            // `h2d_ms` records async `cuMemcpyHtoDAsync` enqueue time rather than DMA completion,
            // so report honest sustained step-averaged H2D throughput (`h2d_bytes / step_ms`).
            let h2d = if m.step_ms > 0.0 && m.h2d_bytes > 0 {
                (m.h2d_bytes as f64 / 1e9) / (m.step_ms / 1e3)
            } else {
                0.0
            };
            (disk, h2d)
        }
        None => (0.0, 0.0),
    };

    Ok(Magi2GenerateReport {
        variant: req.variant,
        backend_name: backend.backend_name().to_owned(),
        gpus: req.gpus,
        vram_cap_gib: req.vram_cap_gib,
        prompt_source: prompt_embeds.source,
        prompt_seq_len: prompt_embeds.seq_len,
        width: output_width,
        height: output_height,
        output_fps,
        seconds: req.seconds,
        seed: req.seed,
        base_steps: schedule.steps,
        refiner_steps: refiner_steps_run,
        magcache_enabled: magcache.is_enabled(),
        magcache_skips: magcache.total_skips(),
        video_latent_shape: video_shape,
        audio_latent_shape: audio_shape,
        ulysses_seq_counts: topology.ulysses_seq_counts,
        ulysses_head_counts: topology.ulysses_head_counts,
        moe_head_ep_counts: topology.moe_head_counts,
        prompt_encode_ms,
        base_denoise_ms,
        base_per_step_ms,
        refiner_denoise_ms,
        video_vae_ms,
        audio_vae_ms,
        mux_ms,
        total_ms,
        peak_vram_mib,
        dit_metrics: agg_dit_metrics,
        disk_read_gbps,
        h2d_pcie_gbps,
        output_mp4: req.output_mp4.clone(),
        wav_output: req.wav_output.clone(),
        contact_sheet_png: req.contact_sheet_png.clone(),
        output_frames: video_decoded.num_frames,
        audio_samples,
        sample_rate,
    })
}

fn accumulate_dit_metrics(acc: &mut Option<DitStepMetrics>, step: &DitStepMetrics) {
    acc.get_or_insert_with(DitStepMetrics::default).accumulate(step);
}

/// Helper for CFG backends that compute `(cond_v, uncond_v)` and `(cond_a, uncond_a)` in one
/// single CFG-batched weight sweep and want verbatim `Preview114B` / `Refiner7B` velocity merging.
pub fn merge_cfg_step_velocities(
    cond_video: &[f32],
    uncond_video: &[f32],
    cond_audio: &[f32],
    uncond_audio: &[f32],
    video_cfg: f32,
    audio_cfg: f32,
    cfg_rescale: f32,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let v = cfg_merge_velocity_f32(cond_video, uncond_video, video_cfg, cfg_rescale)?;
    let a = if cond_audio.is_empty() && uncond_audio.is_empty() {
        Vec::new()
    } else {
        cfg_merge_velocity_f32(cond_audio, uncond_audio, audio_cfg, cfg_rescale)?
    };
    Ok((v, a))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ulysses_plus_head_ep_topology_plans_1_2_4_8_gpus_cleanly() {
        let preview = Magi2Config::preview_114b();
        let flagship = Magi2Config::flagship_482b();

        for gpus in [1usize, 2, 4, 8] {
            let p_top = Magi2DistTopology::plan(gpus, &preview, 20_000).unwrap();
            assert_eq!(p_top.ulysses_seq_counts.iter().sum::<usize>(), 20_000);
            assert_eq!(p_top.ulysses_head_counts.iter().sum::<usize>(), 24);
            assert_eq!(p_top.moe_head_counts.iter().sum::<usize>(), 12);

            let f_top = Magi2DistTopology::plan(gpus, &flagship, 30_000).unwrap();
            assert_eq!(f_top.ulysses_seq_counts.iter().sum::<usize>(), 30_000);
            assert_eq!(f_top.ulysses_head_counts.iter().sum::<usize>(), 64);
            assert_eq!(f_top.moe_head_counts.iter().sum::<usize>(), 16);
        }
    }

    #[test]
    fn trilinear_upsample_align_corners_and_license_gate_enforced() {
        // Linear ramp along T, H, W must interpolate linearly with align_corners=true.
        // Shape [C=1, T=2, H=2, W=2] -> [C=1, T=3, H=3, W=3]
        let src = vec![0.0_f32, 2.0, 4.0, 6.0, 10.0, 12.0, 14.0, 16.0];
        let dst = trilinear_upsample_ncthw_align_corners_f32(&src, 1, [2, 2, 2], [3, 3, 3]).unwrap();
        assert_eq!(dst.len(), 27);
        assert!((dst[0] - 0.0).abs() < 1e-6);
        assert!((dst[1] - 1.0).abs() < 1e-6);
        assert!((dst[2] - 2.0).abs() < 1e-6);
        // Center point (t=1, h=1, w=1) is exact average of all 8 corners = 8.0.
        assert!((dst[1 * 9 + 1 * 3 + 1] - 8.0).abs() < 1e-6);
        assert!((dst[26] - 16.0).abs() < 1e-6);

        // Convert refuses Flagship 482B without attestation loudly.
        let req = Magi2ConvertRequest {
            variant: Magi2Variant::Flagship482B,
            input_dir: PathBuf::from("/tmp"),
            output_path: PathBuf::from("/tmp/out.cozytensors"),
            quant: Magi2QuantFormat::Nvfp4,
            rest: Magi2QuantFormat::Nvfp4,
            delete_source_shards: false,
            attestation: None,
        };
        assert!(matches!(
            run_magi2_convert(&req, &UnwiredMagi2Converter),
            Err(Magi2Error::LicenseGate(_))
        ));

    }

    #[test]
    fn a_film_goes_on_only_from_its_own_file() {
        let path = std::env::temp_dir().join(format!("magi2-resume-{}.safetensors", std::process::id()));
        let (video, audio) = (vec![1.5_f32, -2.0, 0.25, 8.0], vec![0.5_f32, 3.0]);
        write_resume(&path, "this film", 7, (&[4, 1, 1, 1], &video), (&[2, 1], &audio)).unwrap();
        let (done, v, a) = read_resume(&path, "this film", &[4, 1, 1, 1], &[2, 1]).unwrap();
        assert_eq!((done, v, a), (7, video, audio));
        assert!(read_resume(&path, "another film", &[4, 1, 1, 1], &[2, 1]).is_err());
        assert!(read_resume(&path, "this film", &[2, 2, 1, 1], &[2, 1]).is_err());
        std::fs::remove_file(path).unwrap();
    }
}
