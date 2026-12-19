//! Shared image & video pipeline drivers (`ImagePipelineDriver`, `VideoPipelineHelper`,
//! `WorkDirGuard`), staged-image provenance decoding, and text-embedding validation (`cr-402`).
//!
//! Replaces 13× copy-pasted `decode_staged_image_rgb`, 34× `BoundReferenceRecord` loops, 4×
//! `validate_text_embed_shape`, 24× `encode_image_rgba` + `RunArtifactMeta` builders, and
//! duplicated video temp-directory & artifact emission logic across model plugins.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use cozy_plugin_spec::{ImageFormat, ModelOutput, OutputArtifact, PromptReference, StagedMedia};
use serde_json::{Value, json};
use strassen::adapter::LoraSet;
use strassen::diffusion::{TimestepSchedule, img2img_init};
use strassen::graph_cache::{GraphCache, GraphKey};
use strassen::lora::{ActiveLoraKey, LoraLoadOptions, LoraSlotSpec, resolve_lora_slots};
use strassen::noise::Noise;
use strassen::residency::{
    StageGuard, VaeDecodePolicy, VaeTileConfig, is_oom_error, is_oom_message,
};
use strassen::scheduler::f32_to_bf16_bits;
use strassen::{Engine, StepCtx, Tensor};
use strassen_media::{ImageOutputFormat, encode_image_rgba, rgb8_to_rgba8};

use crate::ctx::{BoundReferenceRecord, RunCtx};
use crate::denoise::{DenoiseConfig, DenoiseLoop, DenoiseStep, DenoiseStepOutput, SlotPool};
use crate::error::{ModelError, Result};
use crate::oracle::TapSample;
use crate::preview::LatentRgbPreviewer;
use crate::session::next_session_instance_id;
use crate::weights::{ADAPTER_SLOTS_RESOURCE_KEY, AdapterCheckpointSlot, WeightSlots};

// ============================================================================
// Staged Image Decoding & Provenance Helpers
// ============================================================================

/// One decoded staged RGB8 image together with its content-addressed SHA-256 provenance digest
/// (`"sha256:<hex>"`) and assigned semantic role (`"edit"`, `"reference"`, `"control"`, etc.).
#[derive(Debug, Clone)]
pub struct DecodedStagedImage {
    pub width: u32,
    pub height: u32,
    pub rgb8: Vec<u8>,
    pub digest: String,
    pub role: String,
}

fn require_staged_path<'a>(media: &'a StagedMedia, label: &str) -> Result<&'a Path> {
    let resolved = media.resolved().ok_or_else(|| {
        ModelError::InvalidInput(format!("staged {label} `{}` was not resolved", media.id()))
    })?;
    resolved.path().ok_or_else(|| {
        ModelError::InvalidInput(format!(
            "staged {label} `{}` has no backing file path",
            media.id()
        ))
    })
}

/// Decode a resolved [`StagedMedia`] image file to `(width, height, rgb8, "sha256:<hex>")`.
///
/// Decodes via `strassen_media::image::decode_image_file_rgb` first (enforcing symlink rejection
/// and header-first 200 MP bomb checks) before hashing the backing file bytes.
pub fn decode_staged_image_rgb(media: &StagedMedia) -> Result<(u32, u32, Vec<u8>, String)> {
    let path = require_staged_path(media, "image")?;
    let (w, h, rgb) = strassen_media::image::decode_image_file_rgb(path).map_err(|e| {
        ModelError::Execution(format!("decode staged image {}: {e}", path.display()))
    })?;
    let file_bytes = fs::read(path).map_err(|e| {
        ModelError::Execution(format!("read staged image {}: {e}", path.display()))
    })?;
    let digest = format!("sha256:{}", tensorfs::sha256::hex_digest(&file_bytes));
    Ok((w, h, rgb, digest))
}

/// Decode a resolved [`StagedMedia`] image file to `(width, height, rgba8, "sha256:<hex>")`.
pub fn decode_staged_image_rgba(media: &StagedMedia) -> Result<(u32, u32, Vec<u8>, String)> {
    let path = require_staged_path(media, "image")?;
    let (w, h, rgba) = strassen_media::image::decode_image_file_rgba(path).map_err(|e| {
        ModelError::Execution(format!("decode staged RGBA image {}: {e}", path.display()))
    })?;
    let file_bytes = fs::read(path).map_err(|e| {
        ModelError::Execution(format!("read staged image {}: {e}", path.display()))
    })?;
    let digest = format!("sha256:{}", tensorfs::sha256::hex_digest(&file_bytes));
    Ok((w, h, rgba, digest))
}

/// Decode an ordered sequence of `(StagedMedia, role)` pairs into RGB8 pixel buffers while
/// collecting matching [`BoundReferenceRecord`] provenance entries for `RunArtifactMeta`.
pub fn decode_staged_images_with_provenance<'a, I>(
    items: I,
) -> Result<(Vec<DecodedStagedImage>, Vec<BoundReferenceRecord>)>
where
    I: IntoIterator<Item = (&'a StagedMedia, &'a str)>,
{
    let iter = items.into_iter();
    let (lower, _) = iter.size_hint();
    let mut images = Vec::with_capacity(lower);
    let mut records = Vec::with_capacity(lower);
    for (media, role) in iter {
        let (width, height, rgb8, digest) = decode_staged_image_rgb(media)?;
        records.push(BoundReferenceRecord {
            digest: digest.clone(),
            role: role.to_owned(),
        });
        images.push(DecodedStagedImage {
            width,
            height,
            rgb8,
            digest,
            role: role.to_owned(),
        });
    }
    Ok((images, records))
}

/// Decode a slice of [`PromptReference`] items into RGB8 images and provenance records.
///
/// Uses each reference's explicit `role` if set; otherwise labels index `0` as `"edit"` when
/// `first_is_edit` is `true`, and `"reference"` for all other entries.
pub fn decode_prompt_references_with_provenance(
    references: &[PromptReference],
    first_is_edit: bool,
) -> Result<(Vec<DecodedStagedImage>, Vec<BoundReferenceRecord>)> {
    let pairs: Vec<(&StagedMedia, &str)> = references
        .iter()
        .enumerate()
        .map(|(idx, r)| {
            let role = r.role.as_deref().unwrap_or(if first_is_edit && idx == 0 {
                "edit"
            } else {
                "reference"
            });
            (&r.media, role)
        })
        .collect();
    decode_staged_images_with_provenance(pairs)
}

// ============================================================================
// Text Embed Validation, Image Encoding & Adapter Slot Resolution Helpers
// ============================================================================

/// Validate a 2D `[S, D]` text-encoder hidden-state tensor shape (`S > 0 && D == expected_dim`).
pub fn validate_text_embed_shape(
    shape: &[usize],
    expected_dim: usize,
    label: &str,
) -> Result<(usize, usize)> {
    if shape.len() != 2 || shape[0] == 0 || shape[1] != expected_dim {
        return Err(ModelError::TextEncoder(format!(
            "{label} hidden states shape {shape:?} != expected [S>0, {expected_dim}]"
        )));
    }
    Ok((shape[0], shape[1]))
}

/// Encode an interleaved RGBA8 pixel buffer into the requested [`ImageFormat`] container.
///
/// Maps `ImageFormat::Png` -> PNG and `ImageFormat::Webp | ImageFormat::Jpeg` -> lossless WebP
/// (matching Strassen's pure-Rust lossless media codec surface). Plugins that strictly forbid
/// `ImageFormat::Jpeg` validate it during `prepare()` or set `reject_jpeg = true`.
pub fn encode_image_rgba_for_format(
    rgba: &[u8],
    width: u32,
    height: u32,
    format: ImageFormat,
) -> Result<Vec<u8>> {
    let media_fmt = match format {
        ImageFormat::Png => ImageOutputFormat::Png,
        ImageFormat::Webp | ImageFormat::Jpeg => ImageOutputFormat::Webp,
    };
    encode_image_rgba(rgba, width, height, media_fmt)
        .map_err(|e| ModelError::Execution(format!("image encode failed: {e}")))
}

/// Returns `true` when `err` represents a recoverable GPU / VRAM out-of-memory failure suitable
/// for [`VaeDecodePolicy`] adaptive tile step-down retry.
pub fn is_model_oom_error(err: &ModelError) -> bool {
    match err {
        ModelError::Strassen(se) => is_oom_error(se),
        ModelError::Execution(msg) => is_oom_message(msg),
        _ => false,
    }
}

/// Extract host-bound [`AdapterCheckpointSlot`]s from [`WeightSlots`] (`ADAPTER_SLOTS_RESOURCE_KEY`).
pub fn bound_adapter_slots(weights: &WeightSlots) -> Arc<Vec<AdapterCheckpointSlot>> {
    weights
        .resource::<Vec<AdapterCheckpointSlot>>(ADAPTER_SLOTS_RESOURCE_KEY)
        .unwrap_or_else(|| Arc::new(Vec::new()))
}

/// Resolve host-bound [`AdapterCheckpointSlot`]s paired with requested strengths into
/// `(Arc<LoraSet>, Vec<ActiveLoraKey>)` via [`strassen::lora::resolve_lora_slots`].
pub fn resolve_adapter_checkpoint_slots(
    model_label: &str,
    slots: &[(&AdapterCheckpointSlot, f32)],
    opts: &LoraLoadOptions,
) -> Result<(Arc<LoraSet>, Vec<ActiveLoraKey>)> {
    let specs: Vec<LoraSlotSpec> = slots
        .iter()
        .map(|(slot, strength)| {
            LoraSlotSpec::new(
                slot.slot_name.clone(),
                Arc::clone(&slot.checkpoint),
                *strength,
            )
        })
        .collect();
    Ok(resolve_lora_slots(model_label, &specs, opts)?)
}

// ============================================================================
// ImageBatchConfig & ImagePipelineDriver
// ============================================================================

/// Initial Gaussian latent PRNG selection for [`ImageBatchConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoiseKind {
    /// Exact PyTorch CPU MT19937 + Box-Muller (`Noise::torch_cpu`).
    TorchCpu,
    /// PyTorch CUDA Philox4x32-10 (`Noise::philox`).
    Philox,
    /// Legacy SplitMix64 (`Noise::splitmix64`) with optional per-model XOR salt.
    SplitMix64 { seed_xor: u64 },
}

impl NoiseKind {
    /// Sample `count` standard-normal `f32` values for `seed`, optionally rounding each element
    /// through BF16 (matching upstream `noise.to(torch.bfloat16).float()`).
    pub fn sample_f32(self, seed: u64, count: usize, quantize_bf16: bool) -> Vec<f32> {
        let mut raw = match self {
            Self::TorchCpu => Noise::torch_cpu(seed).randn_f32(count),
            Self::Philox => Noise::philox(seed).randn_f32(count),
            Self::SplitMix64 { seed_xor } => Noise::splitmix64(seed ^ seed_xor).randn_f32(count),
        };
        if quantize_bf16 {
            for v in &mut raw {
                *v = f32::from_bits(u32::from(f32_to_bf16_bits(*v)) << 16);
            }
        }
        raw
    }
}

/// Decoded RGBA8 image returned by the caller's VAE decode callback inside
/// [`ImagePipelineDriver`].
#[derive(Debug, Clone)]
pub struct DecodedRgbaImage {
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
    pub has_alpha: bool,
}

impl DecodedRgbaImage {
    /// Construct an opaque RGBA8 image descriptor.
    pub fn new(width: u32, height: u32, rgba8: Vec<u8>) -> Self {
        Self {
            width,
            height,
            rgba8,
            has_alpha: false,
        }
    }

    /// Promote interleaved RGB8 pixels into opaque RGBA8.
    pub fn from_rgb8(width: u32, height: u32, rgb8: &[u8]) -> Self {
        Self {
            width,
            height,
            rgba8: rgb8_to_rgba8(rgb8),
            has_alpha: false,
        }
    }

    /// Record whether this decoded image carries meaningful alpha transparency.
    #[inline]
    pub fn with_alpha(mut self, has_alpha: bool) -> Self {
        self.has_alpha = has_alpha;
        self
    }
}

/// Output from one denoising step executed inside [`ImagePipelineDriver`].
#[derive(Debug, Default)]
pub struct ImageStepResult {
    /// Standard [`DenoiseLoop`] output (optional preview latent, Stage-3 verifier records).
    pub denoise: DenoiseStepOutput,
    /// Optional Step-0 predicted velocity/noise `(shape, f32_values)` recorded as the `cr-420`
    /// `"v.step0"` parity oracle tap when `step.step_index == 0 && ctx.tap_enabled()`.
    pub v_step0_tap: Option<(Vec<usize>, Vec<f32>)>,
}

/// Finalized post-denoise latent returned by `finalize_latent` before VAE decoding.
#[derive(Debug)]
pub struct FinalizedLatent<L> {
    /// Model-specific latent representation forwarded into the VAE decoder callback.
    pub latent: L,
    /// Optional host `f32` `(shape, values)` recorded as the `cr-420` `"latent.final"` tap.
    pub tap_f32: Option<(Vec<usize>, Vec<f32>)>,
    /// Optional device/host [`Tensor`] recorded as the `cr-420` `"latent.final"` tap.
    pub tap_tensor: Option<Tensor>,
}

impl<L> FinalizedLatent<L> {
    pub fn new(latent: L) -> Self {
        Self {
            latent,
            tap_f32: None,
            tap_tensor: None,
        }
    }

    pub fn with_tap_f32(mut self, shape: Vec<usize>, values: Vec<f32>) -> Self {
        self.tap_f32 = Some((shape, values));
        self
    }

    pub fn with_tap_tensor(mut self, tensor: Tensor) -> Self {
        self.tap_tensor = Some(tensor);
        self
    }
}

/// Batch configuration for [`ImagePipelineDriver::run_batch`] / [`ImagePipelineDriver::run_batch_full`].
#[derive(Debug, Clone)]
pub struct ImageBatchConfig {
    pub prompt: String,
    pub width: u32,
    pub height: u32,
    pub steps: usize,
    pub guidance_scale: f32,
    pub seed: u64,
    pub num_images: u32,
    pub output_format: ImageFormat,
    /// When `true`, reject `ImageFormat::Jpeg` loudly with [`ModelError::InvalidInput`].
    pub reject_jpeg: bool,
    pub noise_kind: NoiseKind,
    pub quantize_noise_bf16: bool,
    pub noise_elements: usize,
    /// Optional clean start latent (`f32`) blended with sampled noise via [`img2img_init`] at
    /// `schedule.sigmas()[0]`.
    pub start_latent_f32: Option<Vec<f32>>,
    /// Scratch capacity (bytes) allocated for each ephemeral VAE [`StepCtx`] via [`StageGuard`].
    pub vae_scratch_bytes: usize,
    pub vae_decode_policy: VaeDecodePolicy,
    pub denoise_config: DenoiseConfig,
    pub references: Vec<BoundReferenceRecord>,
    pub adjustments: Vec<Value>,
    pub single_image_result: bool,
    pub image_collection_result: bool,
}

impl ImageBatchConfig {
    pub fn new(
        prompt: impl Into<String>,
        width: u32,
        height: u32,
        steps: usize,
        seed: u64,
        noise_elements: usize,
    ) -> Self {
        Self {
            prompt: prompt.into(),
            width,
            height,
            steps,
            guidance_scale: 1.0,
            seed,
            num_images: 1,
            output_format: ImageFormat::Webp,
            reject_jpeg: false,
            noise_kind: NoiseKind::TorchCpu,
            quantize_noise_bf16: false,
            noise_elements,
            start_latent_f32: None,
            vae_scratch_bytes: 64 * 1024 * 1024,
            vae_decode_policy: VaeDecodePolicy::default(),
            denoise_config: DenoiseConfig::default(),
            references: Vec::new(),
            adjustments: Vec::new(),
            single_image_result: false,
            image_collection_result: false,
        }
    }

    pub fn with_num_images(mut self, num_images: u32) -> Self {
        self.num_images = num_images.max(1);
        self
    }

    pub fn with_guidance_scale(mut self, guidance_scale: f32) -> Self {
        self.guidance_scale = guidance_scale;
        self
    }

    pub fn with_output_format(mut self, format: ImageFormat) -> Self {
        self.output_format = format;
        self
    }

    pub fn with_reject_jpeg(mut self, reject_jpeg: bool) -> Self {
        self.reject_jpeg = reject_jpeg;
        self
    }

    pub fn with_noise_kind(mut self, noise_kind: NoiseKind) -> Self {
        self.noise_kind = noise_kind;
        self
    }

    pub fn with_quantize_noise_bf16(mut self, quantize: bool) -> Self {
        self.quantize_noise_bf16 = quantize;
        self
    }

    pub fn with_start_latent(mut self, start_latent_f32: Vec<f32>) -> Self {
        self.start_latent_f32 = Some(start_latent_f32);
        self
    }

    pub fn with_vae_scratch_bytes(mut self, bytes: usize) -> Self {
        self.vae_scratch_bytes = bytes;
        self
    }

    pub fn with_vae_decode_policy(mut self, policy: VaeDecodePolicy) -> Self {
        self.vae_decode_policy = policy;
        self
    }

    pub fn with_denoise_config(mut self, denoise_config: DenoiseConfig) -> Self {
        self.denoise_config = denoise_config;
        self
    }

    pub fn with_references(mut self, references: Vec<BoundReferenceRecord>) -> Self {
        self.references = references;
        self
    }

    pub fn with_adjustments(mut self, adjustments: Vec<Value>) -> Self {
        self.adjustments = adjustments;
        self
    }
}

/// Unified multi-seed image pipeline driver handling seed iteration, Gaussian [`Noise`] sampling,
/// optional [`img2img_init`], [`DenoiseLoop`] + [`LatentRgbPreviewer`] previews, `cr-420`
/// `v.step0`/`latent.final`/`image` parity taps, [`VaeDecodePolicy`] + [`StageGuard`] adaptive
/// OOM-resilient VAE decoding, `peak_vram_bytes` tracking, PNG/WebP encoding, and
/// [`ModelOutput`] + [`crate::RunArtifactMeta`] emission.
///
/// Takes `&mut self` in [`Self::run_batch`] / [`Self::run_batch_full`] so warm sessions can
/// ALWAYS reclaim their fixed-VA [`SlotPool`] via [`Self::into_slots`] even when a run errors or
/// is cancelled.
#[derive(Default)]
pub struct ImagePipelineDriver {
    slots: SlotPool,
    previewer: Option<LatentRgbPreviewer>,
    graph_cache: Option<GraphCache<()>>,
    vae_engine: Option<Arc<Engine>>,
}

impl ImagePipelineDriver {
    pub fn new() -> Self {
        Self::default()
    }

    /// Attach a warm session's persistent fixed-VA [`SlotPool`].
    pub fn with_slots(mut self, slots: SlotPool) -> Self {
        self.slots = slots;
        self
    }

    /// Reclaim the persistent fixed-VA [`SlotPool`] after execution (even if `run_batch` returned
    /// `Err`).
    #[inline]
    pub fn into_slots(self) -> SlotPool {
        self.slots
    }

    /// Borrow the owned [`SlotPool`].
    #[inline]
    pub fn slots(&self) -> &SlotPool {
        &self.slots
    }

    /// Mutably borrow the owned [`SlotPool`].
    #[inline]
    pub fn slots_mut(&mut self) -> &mut SlotPool {
        &mut self.slots
    }

    /// Attach a [`LatentRgbPreviewer`] for automatic live step previews.
    pub fn with_previewer(mut self, previewer: LatentRgbPreviewer) -> Self {
        self.previewer = Some(previewer);
        self
    }

    /// Attach a warm [`GraphCache`] for automatic per-step graph capture/replay.
    pub fn with_graph_cache(mut self, cache: GraphCache<()>) -> Self {
        self.graph_cache = Some(cache);
        self
    }

    /// Use a dedicated [`Engine`] for ephemeral [`StageGuard`] VAE decode scopes (defaults to
    /// `ctx.engine()`).
    pub fn with_vae_engine(mut self, vae_engine: Arc<Engine>) -> Self {
        self.vae_engine = Some(vae_engine);
        self
    }

    /// Execute an image batch using default no-op yield/graph hooks (ideal for stateless plugins,
    /// simple models, and CPU tests).
    ///
    /// `prepare_seed` returns per-seed mutable state `Seed` passed into every `step_fn` call and
    /// consumed by `finalize_latent` after denoising completes, eliminating cross-closure borrow
    /// conflicts.
    #[allow(clippy::too_many_arguments)]
    pub fn run_batch<Seed, L, P, F, Fin, Dec>(
        &mut self,
        ctx: &mut RunCtx<'_>,
        cfg: &ImageBatchConfig,
        schedule: &TimestepSchedule,
        prepare_seed: P,
        step_fn: F,
        finalize_latent: Fin,
        decode_vae: Dec,
    ) -> Result<ModelOutput>
    where
        P: FnMut(&mut RunCtx<'_>, &mut SlotPool, usize, u64, Vec<f32>) -> Result<Seed>,
        F: FnMut(&mut RunCtx<'_>, &mut SlotPool, &mut Seed, &DenoiseStep) -> Result<ImageStepResult>,
        Fin: FnMut(&mut RunCtx<'_>, &SlotPool, Seed) -> Result<FinalizedLatent<L>>,
        Dec: FnMut(&StepCtx, &L, VaeTileConfig) -> Result<DecodedRgbaImage>,
    {
        self.run_batch_full(
            ctx,
            cfg,
            schedule,
            Option::<fn(&DenoiseStep) -> GraphKey>::None,
            |_c| Ok(0),
            |_c| Ok(()),
            prepare_seed,
            step_fn,
            finalize_latent,
            decode_vae,
        )
    }

    /// Execute an image batch with full [`GraphKey`] and Tier-2 [`strassen::StepYieldGate`]
    /// suspend/resume hooks.
    #[allow(clippy::too_many_arguments)]
    pub fn run_batch_full<Seed, L, G, S, R, P, F, Fin, Dec>(
        &mut self,
        ctx: &mut RunCtx<'_>,
        cfg: &ImageBatchConfig,
        schedule: &TimestepSchedule,
        mut graph_key_fn: Option<G>,
        mut on_suspend: S,
        mut on_resume: R,
        mut prepare_seed: P,
        mut step_fn: F,
        mut finalize_latent: Fin,
        mut decode_vae: Dec,
    ) -> Result<ModelOutput>
    where
        G: FnMut(&DenoiseStep) -> GraphKey,
        S: FnMut(&mut RunCtx<'_>) -> strassen::Result<u64>,
        R: FnMut(&mut RunCtx<'_>) -> strassen::Result<()>,
        P: FnMut(&mut RunCtx<'_>, &mut SlotPool, usize, u64, Vec<f32>) -> Result<Seed>,
        F: FnMut(&mut RunCtx<'_>, &mut SlotPool, &mut Seed, &DenoiseStep) -> Result<ImageStepResult>,
        Fin: FnMut(&mut RunCtx<'_>, &SlotPool, Seed) -> Result<FinalizedLatent<L>>,
        Dec: FnMut(&StepCtx, &L, VaeTileConfig) -> Result<DecodedRgbaImage>,
    {
        if cfg.width == 0 || cfg.height == 0 {
            return Err(ModelError::InvalidInput(format!(
                "ImageBatchConfig dimensions {}x{} must be non-zero",
                cfg.width, cfg.height
            )));
        }
        if cfg.reject_jpeg && cfg.output_format == ImageFormat::Jpeg {
            return Err(ModelError::InvalidInput(
                "this model supports lossless `webp` or `png` output_format".into(),
            ));
        }

        let engine = Arc::clone(ctx.engine());
        let vae_engine = self
            .vae_engine
            .clone()
            .unwrap_or_else(|| Arc::clone(&engine));
        engine.set_planned_denoise_steps(Some(schedule.steps()));

        let mut denoiser = DenoiseLoop::new(cfg.denoise_config.clone())
            .with_slots(std::mem::take(&mut self.slots));
        if let Some(previewer) = self.previewer.clone() {
            denoiser = denoiser.with_previewer(previewer);
        }
        if let Some(ref cache) = self.graph_cache {
            denoiser = denoiser.with_graph_cache(cache);
        }

        let num_images = cfg.num_images.max(1);
        let mut artifacts = Vec::with_capacity(num_images as usize);
        let mut peak_vram_bytes = 0u64;
        let mut final_dims = (cfg.width, cfg.height);
        let mut any_has_alpha = false;

        let batch_result: Result<()> = (|| {
            for img_idx in 0..num_images {
                if ctx.is_cancelled() {
                    return Err(ModelError::Cancelled);
                }

                let img_seed = cfg.seed.wrapping_add(u64::from(img_idx));
                let noise_f32 = cfg.noise_kind.sample_f32(
                    img_seed,
                    cfg.noise_elements,
                    cfg.quantize_noise_bf16,
                );
                let init_f32 = if let Some(ref start_f32) = cfg.start_latent_f32 {
                    let sigma0 = schedule.sigmas().first().copied().ok_or_else(|| {
                        ModelError::InvalidInput("empty timestep schedule for img2img_init".into())
                    })?;
                    let mut blended = vec![0.0_f32; noise_f32.len()];
                    img2img_init(start_f32, &noise_f32, sigma0, &mut blended)?;
                    blended
                } else {
                    noise_f32
                };

                let mut seed_state =
                    prepare_seed(ctx, denoiser.slots_mut(), img_idx as usize, img_seed, init_f32)?;

                ctx.set_stage("denoising");
                let _plan_guard = engine.denoise_plan_guard();
                denoiser.run(
                    ctx,
                    schedule,
                    None,
                    graph_key_fn.as_mut(),
                    |c| on_suspend(c),
                    |c| on_resume(c),
                    |c, slots, step| {
                        let out = step_fn(c, slots, &mut seed_state, step)?;
                        if step.step_index == 0
                            && c.tap_enabled()
                            && let Some((shape, vals)) = out.v_step0_tap
                        {
                            c.tap_f32("v.step0", Some(0), shape, &vals);
                        }
                        Ok(out.denoise)
                    },
                )?;
                drop(_plan_guard);
                engine.sync_compute()?;

                peak_vram_bytes = sample_peak_vram_bytes(ctx, peak_vram_bytes, &[vae_engine.as_ref()]);

                let finalized = finalize_latent(ctx, denoiser.slots(), seed_state)?;
                if ctx.tap_enabled() {
                    if let Some(ref tensor) = finalized.tap_tensor {
                        let tap =
                            TapSample::from_tensor("latent.final", None, ctx.step_ctx(), tensor)?;
                        ctx.tap("latent.final", tap);
                    } else if let Some((shape, vals)) = finalized.tap_f32 {
                        ctx.tap_f32("latent.final", None, shape, &vals);
                    }
                }

                // Decode via ephemeral `StageGuard` + `VaeDecodePolicy` OOM step-down retry.
                ctx.set_stage_phase("decoding", "peak_decode");
                let (decoded, _tile_used) = cfg.vae_decode_policy.decode_with_retry(
                    cfg.width,
                    cfg.height,
                    vae_engine.vram_budget_bytes(),
                    is_model_oom_error,
                    |_next_tile, aggressive| {
                        ctx.relieve_vram_for_decode(
                            &vae_engine,
                            cfg.vae_decode_policy.min_free_vram_bytes,
                            aggressive,
                        );
                    },
                    |tile| {
                        StageGuard::run_stage_try(&vae_engine, cfg.vae_scratch_bytes, |vae_ctx| {
                            decode_vae(vae_ctx, &finalized.latent, tile)
                        })
                    },
                )?;
                peak_vram_bytes = sample_peak_vram_bytes(ctx, peak_vram_bytes, &[vae_engine.as_ref()]);

                final_dims = (decoded.width, decoded.height);
                any_has_alpha |= decoded.has_alpha;

                if ctx.tap_enabled() {
                    let img_f32: Vec<f32> = decoded
                        .rgba8
                        .iter()
                        .map(|&b| f32::from(b) / 255.0)
                        .collect();
                    ctx.tap_f32(
                        "image",
                        None,
                        vec![decoded.height as usize, decoded.width as usize, 4],
                        &img_f32,
                    );
                    let mut rgb8 =
                        Vec::with_capacity((decoded.width as usize) * (decoded.height as usize) * 3);
                    for px in decoded.rgba8.as_chunks::<4>().0 {
                        rgb8.extend_from_slice(&px[..3]);
                    }
                    ctx.tap_recorder_mut().set_decoded_rgb(rgb8);
                }

                let encoded = encode_image_rgba_for_format(
                    &decoded.rgba8,
                    decoded.width,
                    decoded.height,
                    cfg.output_format,
                )?;
                ctx.progress((img_idx as usize) + 1, num_images as usize);

                let artifact = ctx.emit_image(
                    encoded,
                    cfg.output_format,
                    decoded.width,
                    decoded.height,
                    Some(img_seed),
                    Some(cfg.prompt.clone()),
                )?;
                artifacts.push(artifact);
            }
            Ok(())
        })();

        // Unconditionally reclaim `SlotPool` so warm sessions preserve fixed VAs even on Err.
        self.slots = denoiser.into_slots();
        batch_result?;

        let meta = ctx.run_meta_mut();
        meta.prompt = cfg.prompt.clone();
        meta.width = final_dims.0;
        meta.height = final_dims.1;
        meta.steps = cfg.steps;
        meta.guidance_scale = cfg.guidance_scale;
        meta.seed = cfg.seed;
        meta.format = cfg.output_format;
        meta.has_alpha = any_has_alpha;
        meta.single_image_result = cfg.single_image_result;
        meta.image_collection_result = cfg.image_collection_result;
        meta.references = cfg.references.clone();
        meta.peak_vram_bytes = peak_vram_bytes;
        meta.adjustments = cfg.adjustments.clone();

        if artifacts.len() == 1 {
            Ok(ModelOutput::Image(artifacts.remove(0)))
        } else {
            Ok(ModelOutput::Multi {
                artifacts: artifacts.into_iter().map(OutputArtifact::Image).collect(),
            })
        }
    }
}

fn sample_peak_vram_bytes(ctx: &RunCtx<'_>, current: u64, extra_engines: &[&Engine]) -> u64 {
    let mut peak = current.max(ctx.step_ctx().telemetry().scratch_high_water_bytes as u64);
    if let Some((used, _)) = ctx.engine().mem_info() {
        peak = peak.max(used);
    }
    for eng in extra_engines {
        if let Some((used, _)) = eng.mem_info() {
            peak = peak.max(used);
        }
    }
    peak
}

// ============================================================================
// VideoPipelineHelper & WorkDirGuard
// ============================================================================

/// RAII scratch working directory guard for video/audio muxing pipelines.
///
/// - When `ctx.work_dir()` is attached by the host, reuses that directory and leaves its
///   lifecycle owned by the host (`cleanup_on_drop = false`).
/// - Otherwise creates a unique temporary directory under `std::env::temp_dir()` and removes it
///   unconditionally on drop.
pub struct WorkDirGuard {
    path: PathBuf,
    cleanup_on_drop: bool,
}

impl WorkDirGuard {
    /// Resolve or allocate a scratch working directory for `ctx`.
    pub fn from_ctx(ctx: &RunCtx<'_>, prefix: &str) -> Result<Self> {
        if let Some(dir) = ctx.work_dir() {
            fs::create_dir_all(dir).map_err(|e| {
                ModelError::Execution(format!("create host work_dir {}: {e}", dir.display()))
            })?;
            return Ok(Self {
                path: dir.to_path_buf(),
                cleanup_on_drop: false,
            });
        }
        Self::new_temp(prefix)
    }

    /// Create a fresh self-owned temporary working directory that is removed on drop.
    pub fn new_temp(prefix: &str) -> Result<Self> {
        let sanitized: String = prefix
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '-'
                }
            })
            .collect();
        let dir = std::env::temp_dir().join(format!(
            "cozy-{sanitized}-{}-{}",
            std::process::id(),
            next_session_instance_id()
        ));
        fs::create_dir_all(&dir).map_err(|e| {
            ModelError::Execution(format!("create temp work_dir {}: {e}", dir.display()))
        })?;
        Ok(Self {
            path: dir,
            cleanup_on_drop: true,
        })
    }

    /// Path to the active scratch directory.
    #[inline]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Join a relative file name onto [`Self::path`].
    #[inline]
    pub fn join(&self, name: impl AsRef<Path>) -> PathBuf {
        self.path.join(name)
    }

    /// Returns `true` if this guard created the directory and will delete it on drop.
    #[inline]
    pub const fn owns_dir(&self) -> bool {
        self.cleanup_on_drop
    }
}

impl Drop for WorkDirGuard {
    fn drop(&mut self) {
        if self.cleanup_on_drop {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

/// Metadata required to emit a finalized video artifact and populate [`crate::RunArtifactMeta`].
#[derive(Debug, Clone)]
pub struct VideoArtifactMeta {
    pub media_type: String,
    pub width: u32,
    pub height: u32,
    pub num_frames: u32,
    pub fps: f64,
    pub has_audio: bool,
    pub audio_sample_rate: u32,
    pub seed: u64,
    pub prompt: String,
    pub peak_vram_bytes: u64,
    pub references: Vec<BoundReferenceRecord>,
    pub adjustments: Vec<Value>,
    pub extra_video_fields: BTreeMap<String, Value>,
    pub extra_doc_fields: BTreeMap<String, Value>,
}

impl VideoArtifactMeta {
    #[allow(clippy::too_many_arguments)]
    pub fn mp4(
        width: u32,
        height: u32,
        num_frames: u32,
        fps: f64,
        has_audio: bool,
        audio_sample_rate: u32,
        seed: u64,
        prompt: impl Into<String>,
    ) -> Self {
        Self {
            media_type: "video/mp4".to_owned(),
            width,
            height,
            num_frames,
            fps,
            has_audio,
            audio_sample_rate,
            seed,
            prompt: prompt.into(),
            peak_vram_bytes: 0,
            references: Vec::new(),
            adjustments: Vec::new(),
            extra_video_fields: BTreeMap::new(),
            extra_doc_fields: BTreeMap::new(),
        }
    }

    pub fn with_peak_vram_bytes(mut self, bytes: u64) -> Self {
        self.peak_vram_bytes = bytes;
        self
    }

    pub fn with_references(mut self, references: Vec<BoundReferenceRecord>) -> Self {
        self.references = references;
        self
    }

    pub fn with_adjustments(mut self, adjustments: Vec<Value>) -> Self {
        self.adjustments = adjustments;
        self
    }
}

/// Shared video-pipeline orchestration utilities (`WorkDirGuard`, canonical video artifact
/// emission, and multi-stage progress & peak-VRAM tracking).
pub struct VideoPipelineHelper;

impl VideoPipelineHelper {
    /// Resolve or allocate an RAII [`WorkDirGuard`] for intermediate muxing files.
    #[inline]
    pub fn work_dir(ctx: &RunCtx<'_>, prefix: &str) -> Result<WorkDirGuard> {
        WorkDirGuard::from_ctx(ctx, prefix)
    }

    /// Notify the host of a pipeline stage transition.
    #[inline]
    pub fn begin_stage(ctx: &mut RunCtx<'_>, stage: &str) {
        ctx.set_stage(stage);
    }

    /// Notify the host of a peak-VRAM decode stage transition (`phase = "peak_decode"`).
    #[inline]
    pub fn begin_peak_decode(ctx: &mut RunCtx<'_>, stage: &str) {
        ctx.set_stage_phase(stage, "peak_decode");
    }

    /// Emit 1-based global step progress for a multi-stage video pipeline starting at `step_offset`.
    #[inline]
    pub fn report_stage_step(
        ctx: &mut RunCtx<'_>,
        step_offset: usize,
        local_step_1based: usize,
        total_steps: usize,
        sigma: Option<f64>,
    ) {
        let global = step_offset.saturating_add(local_step_1based);
        if let Some(s) = sigma {
            ctx.progress_with_sigma(global, total_steps, s);
        } else {
            ctx.progress(global, total_steps);
        }
    }

    /// Sample and return the updated high-water `peak_vram_bytes` across `ctx` and `extra_engines`.
    #[inline]
    pub fn sample_peak_vram(
        ctx: &RunCtx<'_>,
        current_peak: u64,
        extra_engines: &[&Engine],
    ) -> u64 {
        sample_peak_vram_bytes(ctx, current_peak, extra_engines)
    }

    /// Emit an encoded video container via [`RunCtx::emit_video`], populate all standard
    /// [`crate::RunArtifactMeta`] video/document fields, and return [`ModelOutput::Video`].
    pub fn emit_video_artifact(
        ctx: &mut RunCtx<'_>,
        video_bytes: Vec<u8>,
        meta: VideoArtifactMeta,
    ) -> Result<ModelOutput> {
        let artifact = ctx.emit_video(
            video_bytes,
            meta.media_type,
            meta.width,
            meta.height,
            meta.fps,
            meta.num_frames,
            meta.has_audio,
            Some(meta.seed),
            Some(meta.prompt.clone()),
        )?;

        let run_meta = ctx.run_meta_mut();
        run_meta.prompt = meta.prompt.clone();
        run_meta.width = meta.width;
        run_meta.height = meta.height;
        run_meta.seed = meta.seed;
        run_meta.audio_sample_rate = meta.audio_sample_rate;
        run_meta.peak_vram_bytes = meta.peak_vram_bytes;
        if !meta.references.is_empty() {
            run_meta.references = meta.references;
        }
        if !meta.adjustments.is_empty() {
            run_meta.adjustments = meta.adjustments;
        }

        run_meta
            .video_fields
            .insert("num_frames".into(), json!(meta.num_frames));
        run_meta.video_fields.insert("fps".into(), json!(meta.fps));
        run_meta
            .video_fields
            .insert("has_audio".into(), json!(meta.has_audio));
        run_meta
            .video_fields
            .insert("audio_sample_rate".into(), json!(meta.audio_sample_rate));
        run_meta
            .video_fields
            .insert("seed".into(), json!(meta.seed));
        for (k, v) in meta.extra_video_fields {
            run_meta.video_fields.insert(k, v);
        }

        run_meta
            .extra_doc_fields
            .insert("width".into(), json!(meta.width));
        run_meta
            .extra_doc_fields
            .insert("height".into(), json!(meta.height));
        run_meta
            .extra_doc_fields
            .insert("num_frames".into(), json!(meta.num_frames));
        run_meta
            .extra_doc_fields
            .insert("fps".into(), json!(meta.fps));
        run_meta
            .extra_doc_fields
            .insert("has_audio".into(), json!(meta.has_audio));
        run_meta
            .extra_doc_fields
            .insert("seed".into(), json!(meta.seed));
        run_meta
            .extra_doc_fields
            .insert("prompt".into(), json!(meta.prompt));
        for (k, v) in meta.extra_doc_fields {
            run_meta.extra_doc_fields.insert(k, v);
        }

        Ok(ModelOutput::Video(artifact))
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use cozy_plugin_spec::{MediaKind, ResolvedStagedMedia, StagedInputs};
    use strassen::DType;
    use strassen::graph_cache::{ExecutionRegime, GraphCache};
    use strassen_media::encode_png_rgb;

    use crate::ctx::LocalRunHarness;

    use super::*;

    #[test]
    fn validate_text_embed_shape_accepts_valid_and_rejects_malformed() {
        assert_eq!(
            validate_text_embed_shape(&[77, 4096], 4096, "prompt").unwrap(),
            (77, 4096)
        );
        assert!(validate_text_embed_shape(&[0, 4096], 4096, "prompt").is_err());
        assert!(validate_text_embed_shape(&[77, 2048], 4096, "prompt").is_err());
        assert!(validate_text_embed_shape(&[1, 77, 4096], 4096, "prompt").is_err());
    }

    #[test]
    fn decode_staged_images_with_provenance_decodes_png_and_assigns_roles() {
        let dir = WorkDirGuard::new_temp("staged-prov-test").unwrap();
        let img1_path = dir.join("edit.png");
        let img2_path = dir.join("ref.png");

        let rgb1 = vec![255u8, 0, 0, 0, 255, 0, 0, 0, 255, 128, 128, 128]; // 2x2
        let rgb2 = vec![10u8, 20, 30, 40, 50, 60]; // 2x1
        let png1 = encode_png_rgb(&rgb1, 2, 2).unwrap();
        let png2 = encode_png_rgb(&rgb2, 2, 1).unwrap();
        fs::write(&img1_path, &png1).unwrap();
        fs::write(&img2_path, &png2).unwrap();

        let expected_digest1 = format!("sha256:{}", tensorfs::sha256::hex_digest(&png1));
        let expected_digest2 = format!("sha256:{}", tensorfs::sha256::hex_digest(&png2));

        let mut staged = StagedInputs::new();
        staged.insert(ResolvedStagedMedia::from_path(
            "img-1",
            MediaKind::Image,
            img1_path,
        ));
        staged.insert(ResolvedStagedMedia::from_path(
            "img-2",
            MediaKind::Image,
            img2_path,
        ));

        let mut ref1 = PromptReference {
            name: "image_1".into(),
            media: StagedMedia::new("img-1").unwrap(),
            role: None,
            description: None,
            placement_box: None,
        };
        let mut ref2 = PromptReference {
            name: "image_2".into(),
            media: StagedMedia::new("img-2").unwrap(),
            role: Some("style".into()),
            description: None,
            placement_box: None,
        };
        ref1.media.resolve("references[0]", MediaKind::Image, &staged).unwrap();
        ref2.media.resolve("references[1]", MediaKind::Image, &staged).unwrap();

        let (decoded, provenance) =
            decode_prompt_references_with_provenance(&[ref1, ref2], true).unwrap();
        assert_eq!(decoded.len(), 2);
        assert_eq!(provenance.len(), 2);

        assert_eq!((decoded[0].width, decoded[0].height), (2, 2));
        assert_eq!(decoded[0].rgb8, rgb1);
        assert_eq!(decoded[0].digest, expected_digest1);
        assert_eq!(decoded[0].role, "edit");
        assert_eq!(
            provenance[0],
            BoundReferenceRecord {
                digest: expected_digest1,
                role: "edit".into(),
            }
        );

        assert_eq!((decoded[1].width, decoded[1].height), (2, 1));
        assert_eq!(decoded[1].rgb8, rgb2);
        assert_eq!(decoded[1].digest, expected_digest2);
        assert_eq!(decoded[1].role, "style");
        assert_eq!(
            provenance[1],
            BoundReferenceRecord {
                digest: expected_digest2,
                role: "style".into(),
            }
        );
    }

    #[test]
    fn image_pipeline_driver_run_batch_end_to_end_cpu_with_taps_previews_and_oom_retry() {
        const W: u32 = 16;
        const H: u32 = 16;
        const LAT_ELEMS: usize = 3 * 4 * 4;

        let mut harness = LocalRunHarness::new().with_taps_enabled();
        let schedule = TimestepSchedule::linear(2);
        let graph_cache = GraphCache::new(4);

        let cfg = ImageBatchConfig::new("a sunny mountain cabin", W, H, 2, 100, LAT_ELEMS)
            .with_num_images(2)
            .with_guidance_scale(3.5)
            .with_output_format(ImageFormat::Png)
            .with_start_latent(vec![0.25_f32; LAT_ELEMS])
            .with_references(vec![BoundReferenceRecord {
                digest: "sha256:abc".into(),
                role: "reference".into(),
            }]);

        let mut driver = ImagePipelineDriver::new()
            .with_previewer(LatentRgbPreviewer::identity_rgb())
            .with_graph_cache(graph_cache);

        let mut seen_seeds = Vec::new();

        let (output, report, run_meta, emitted_count) = {
            let mut ctx = harness.ctx().unwrap();
            let out = driver
                .run_batch_full(
                    &mut ctx,
                    &cfg,
                    &schedule,
                    Some(|step: &DenoiseStep| {
                        GraphKey::builder(0, 0)
                            .regime(&ExecutionRegime::new("cpu_test"))
                            .scratch_gen(step.slot_pool_epoch)
                            .build()
                    }),
                    |_c| Ok(0),
                    |_c| Ok(()),
                    |c, slots, _img_idx, seed, init_f32| {
                        seen_seeds.push(seed);
                        let (_slot, _reused) =
                            slots.allocate_or_reuse(c.step_ctx(), "latent", &[1, 3, 4, 4], DType::F32)?;
                        Ok(init_f32)
                    },
                    |c, _slots, lat, step| {
                        let preview = c.step_ctx().from_host_f32(lat, [1, 3, 4, 4])?;
                        let v0 = (step.step_index == 0 && c.tap_enabled())
                            .then(|| (vec![1, 3, 4, 4], lat.clone()));
                        Ok(ImageStepResult {
                            denoise: DenoiseStepOutput {
                                preview_latent: Some(preview),
                                executed_ops: Vec::new(),
                                observed_peak_bytes: None,
                            },
                            v_step0_tap: v0,
                        })
                    },
                    |_c, _slots, lat| {
                        Ok(FinalizedLatent::new(lat.clone()).with_tap_f32(vec![1, 3, 4, 4], lat))
                    },
                    |vae_ctx, _latent, _tile| {
                        // Prove ephemeral StageGuard called begin_step() on the VAE StepCtx.
                        assert_eq!(vae_ctx.step_index(), 1);
                        let rgba = [120u8, 180, 220, 255].repeat((W * H) as usize);
                        Ok(DecodedRgbaImage::new(W, H, rgba))
                    },
                )
                .unwrap();
            let report = ctx.oracle_report("_/test-driver", "f32", cfg.seed);
            let meta = ctx.run_meta().clone();
            let emitted = ctx.emitted_images().len();
            (out, report, meta, emitted)
        };

        // Fixed-VA SlotPool is reclaimed cleanly for warm reuse!
        let reclaimed_slots = driver.into_slots();
        assert_eq!(reclaimed_slots.len(), 1);

        assert_eq!(seen_seeds, vec![100, 101]);
        assert_eq!(emitted_count, 2);
        match output {
            ModelOutput::Multi { artifacts } => {
                assert_eq!(artifacts.len(), 2);
                assert!(matches!(
                    &artifacts[0],
                    OutputArtifact::Image(img) if img.seed == Some(100) && img.format == ImageFormat::Png && img.byte_len > 8
                ));
                assert!(matches!(
                    &artifacts[1],
                    OutputArtifact::Image(img) if img.seed == Some(101) && img.width == W && img.height == H
                ));
            }
            other => panic!("expected ModelOutput::Multi for num_images=2, got {other:?}"),
        }

        // Verify RunArtifactMeta populated faithfully.
        assert_eq!(run_meta.prompt, "a sunny mountain cabin");
        assert_eq!((run_meta.width, run_meta.height), (W, H));
        assert_eq!(run_meta.steps, 2);
        assert_eq!(run_meta.seed, 100);
        assert_eq!(run_meta.format, ImageFormat::Png);
        assert_eq!(run_meta.references.len(), 1);

        // Verify previews + cr-420 taps (`v.step0`, `latent.final`, `image`, `output_digest`).
        assert_eq!(harness.sink.previews.len(), 4); // 2 images * 2 steps
        let tap_names: Vec<&str> = report.taps.iter().map(|t| t.name.as_str()).collect();
        assert!(tap_names.contains(&"v.step0"));
        assert!(tap_names.contains(&"latent.final"));
        assert!(tap_names.contains(&"image"));
        assert!(report.output_digest.is_some());
    }

    #[test]
    fn image_pipeline_driver_single_image_and_vae_oom_step_down_retry() {
        let mut harness = LocalRunHarness::new();
        let schedule = TimestepSchedule::linear(1);
        // 512x512 at latent_scale=8 -> 64x64 latents -> Full steps down to 32 on OOM!
        let cfg = ImageBatchConfig::new("single oom test", 512, 512, 1, 7, 16)
            .with_output_format(ImageFormat::Webp);

        let mut driver = ImagePipelineDriver::new();
        let mut seen_tiles = Vec::new();

        let output = {
            let mut ctx = harness.ctx().unwrap();
            driver
                .run_batch(
                    &mut ctx,
                    &cfg,
                    &schedule,
                    |_c, _slots, _idx, _seed, _init| Ok(()),
                    |_c, _slots, _state, _step| Ok(ImageStepResult::default()),
                    |_c, _slots, _state| Ok(FinalizedLatent::new(())),
                    |_vae_ctx, _lat, tile| {
                        seen_tiles.push(tile.tile_latent_size);
                        if tile.is_full() {
                            Err(ModelError::Strassen(strassen::Error::OutOfMemory(
                                "simulated VAE OOM".into(),
                            )))
                        } else {
                            let rgba = [64u8, 96, 128, 255].repeat(8 * 8);
                            Ok(DecodedRgbaImage::new(8, 8, rgba))
                        }
                    },
                )
                .unwrap()
        };

        assert_eq!(seen_tiles, vec![usize::MAX, 32]);
        assert!(matches!(
            output,
            ModelOutput::Image(img) if img.format == ImageFormat::Webp && img.width == 8 && img.height == 8
        ));
    }

    #[test]
    fn video_pipeline_helper_work_dir_guard_and_emit_video_artifact() {
        let mut harness = LocalRunHarness::new();

        // 1. Self-owned fallback WorkDirGuard creates a temp dir and deletes it on drop.
        let fallback_path = {
            let ctx = harness.ctx().unwrap();
            let wd = VideoPipelineHelper::work_dir(&ctx, "vid-test").unwrap();
            assert!(wd.owns_dir());
            assert!(wd.path().exists());
            fs::write(wd.join("probe.bin"), b"ok").unwrap();
            wd.path().to_path_buf()
        };
        assert!(
            !fallback_path.exists(),
            "self-owned WorkDirGuard must remove temporary directory on drop"
        );

        // 2. Host-owned work_dir is reused and NOT deleted on drop.
        let host_dir = WorkDirGuard::new_temp("host-owned-dir").unwrap();
        let host_path = host_dir.path().to_path_buf();
        let (out, meta) = {
            let mut ctx = harness.ctx().unwrap().with_work_dir(&host_path);
            {
                let wd = VideoPipelineHelper::work_dir(&ctx, "vid-test").unwrap();
                assert!(!wd.owns_dir());
                assert_eq!(wd.path(), host_path.as_path());
            }
            assert!(
                host_path.exists(),
                "host-owned work_dir must NOT be deleted when WorkDirGuard drops"
            );

            VideoPipelineHelper::begin_stage(&mut ctx, "denoising");
            VideoPipelineHelper::report_stage_step(&mut ctx, 4, 2, 8, Some(0.5));
            VideoPipelineHelper::begin_peak_decode(&mut ctx, "decoding");

            let vmeta = VideoArtifactMeta::mp4(
                640,
                360,
                25,
                24.0,
                true,
                48_000,
                99,
                "a timelapse sunset",
            )
            .with_peak_vram_bytes(1024 * 1024);
            let out = VideoPipelineHelper::emit_video_artifact(&mut ctx, b"ftypmp42".to_vec(), vmeta)
                .unwrap();
            let meta = ctx.run_meta().clone();
            (out, meta)
        };

        assert!(matches!(
            out,
            ModelOutput::Video(v) if v.width == 640 && v.height == 360 && v.frame_count == 25 && v.has_audio && v.seed == Some(99)
        ));
        assert_eq!(meta.audio_sample_rate, 48_000);
        assert_eq!(meta.peak_vram_bytes, 1024 * 1024);
        assert_eq!(meta.video_fields.get("num_frames"), Some(&json!(25)));
        assert_eq!(meta.extra_doc_fields.get("prompt"), Some(&json!("a timelapse sunset")));
        assert_eq!(harness.sink.progress_events, vec![(6, 8, Some(0.5))]);
    }
}
