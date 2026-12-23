//! Shared diffusion `PluginAdapter` helpers (`cr-432`, aligned with `cr-434` §2/§4/§9):
//! request policy refusal (`#5355`), cold/warm text-encoder stage attribution, `#5301`/`#5302`
//! reference image preparation & planar conversions, artifact encoding, deterministic
//! `TorchCpuRng` noise, `StepYieldGate` checks, standardized 4-tap oracle emission, and `RunCtx`
//! host conveniences (`req.encode_text` / `req.decode_image` / `req.noise` adapters).
//!
//! Hardware budgets, residency, graph capture, and OOM recovery belong strictly to the runtime
//! host — never to model-author code (`cr-434` §2/§9).

#![forbid(unsafe_code)]

use std::sync::Arc;

use cozy_plugin_spec::{ImageArtifact, ImageFormat, StagedMedia};
use strassen::adapter::{
    AttentionBackend, AttentionPolicy, InferenceProfile, ModelWorkload, QuantPolicy,
    QuantPreference,
};
use strassen::diffusion::f32_to_bf16_bits;
use strassen::noise::Noise;
use strassen::{DType, NoiseKey, NoiseSpec, QuantLane, Rng, StepYieldLoopGuard};
use strassen_media::image::{
    composite_rgba8_over_white, f32_chw_to_rgb_u8, f32_chw_to_rgba_u8, nchw_f32_to_rgb8,
    rgb8_to_nchw_f32, rgb8_to_nchw_neg1_1, rgb8_to_rgba8, rgba8_to_nchw_neg1_1,
};
use strassen_media::resize::{
    PadMode, RoundingMode, pad_rgb8, resize_cover_crop_rgb8, resize_cover_crop_rgba8,
    resize_lanczos_rgba8_premultiplied, resize_lanczos3_rgb8,
};

use crate::ctx::RunCtx;
use crate::error::{ModelError, Result};
use crate::media::{decode_staged_image_rgb, decode_staged_image_rgba};
pub use crate::output::ImageTaps;
use crate::output::{emit_rgb8_image_with_taps, emit_rgba8_image_with_taps};
use crate::text_encoder::{TextEncodeOutput, TextEncodeRequest};

pub const STAGE_LOADING_TEXT_ENCODER: &str = "loading text encoder";
pub const STAGE_ENCODING_PROMPT: &str = "encoding prompt";
pub const STAGE_DENOISING: &str = "denoising";
pub const STAGE_DECODING: &str = "decoding";

pub const TAP_PROMPT_EMBEDS: &str = "prompt_embeds";
pub const TAP_INIT_NOISE: &str = "init_noise";
pub const TAP_FINAL_LATENT: &str = "final_latent";
pub const TAP_DECODED_RGB: &str = "decoded_rgb";

// ---- 1. Request Policy Validation (#5355) ----

/// Declares the exact attention, quantization, and profile policies a `strassen::author`
/// diffusion execution path can faithfully honor (`#5355`, `cr-432`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SupportedPolicies {
    pub workload: ModelWorkload,
    pub active_lane: QuantLane,
    pub allowed_attention_backends: &'static [AttentionBackend],
    pub allows_lossy_profile_attention: bool,
    pub strict_lossless_profiles_only: bool,
    pub allowed_quant_preferences: &'static [QuantPreference],
    pub allowed_layer_override_lanes: &'static [QuantLane],
}

impl Default for SupportedPolicies {
    fn default() -> Self {
        Self::exact_dense_bf16()
    }
}

impl SupportedPolicies {
    /// Exact dense 16-bit attention over BF16 weights on `strassen::author`.
    pub const fn exact_dense_bf16() -> Self {
        Self {
            workload: ModelWorkload::ImageDit,
            active_lane: QuantLane::Bf16,
            allowed_attention_backends: &[],
            allows_lossy_profile_attention: false,
            strict_lossless_profiles_only: false,
            allowed_quant_preferences: &[QuantPreference::ForceBf16],
            allowed_layer_override_lanes: &[QuantLane::Bf16],
        }
    }

    /// Exact dense `strassen::author` policy matching execution `dtype`.
    pub const fn exact_dense_for_dtype(dtype: DType) -> Self {
        match dtype {
            DType::Bf16 => Self::exact_dense_bf16(),
            DType::Fp16 => Self {
                active_lane: QuantLane::Fp16,
                allowed_quant_preferences: &[QuantPreference::ForceFp16],
                allowed_layer_override_lanes: &[QuantLane::Fp16],
                ..Self::exact_dense_bf16()
            },
            _ => Self {
                allowed_quant_preferences: &[],
                allowed_layer_override_lanes: &[],
                ..Self::exact_dense_bf16()
            },
        }
    }

    /// Native checkpoint quantization lane policy for `CheckpointWeightStore`-backed models
    /// preserving pre-quantized `Int8ConvRot`, `Fp8Rowwise`, `Nvfp4`, `Bf16`, or `Fp16` weights
    /// with zero CPU dequantization (`#5355`, `#5365`, `#5367`).
    pub const fn for_native_checkpoint_lane(workload: ModelWorkload, lane: QuantLane) -> Self {
        let base = Self {
            workload,
            active_lane: lane,
            allowed_attention_backends: if matches!(workload, ModelWorkload::ImageDit) {
                DENSE_DIT_PINS
            } else {
                &[
                    AttentionBackend::Auto,
                    AttentionBackend::Cudnn,
                    AttentionBackend::FlashAttention,
                    AttentionBackend::Fp16Accum,
                    AttentionBackend::Int8Mma,
                ]
            },
            allows_lossy_profile_attention: true,
            ..Self::exact_dense_bf16()
        };
        match lane {
            QuantLane::Bf16 => base,
            QuantLane::Fp16 => Self {
                allowed_quant_preferences: &[QuantPreference::ForceFp16],
                allowed_layer_override_lanes: &[QuantLane::Fp16],
                ..base
            },
            QuantLane::Int8ConvRot => Self {
                allowed_quant_preferences: &[QuantPreference::ForceInt8],
                allowed_layer_override_lanes: &[QuantLane::Int8ConvRot, QuantLane::Bf16],
                ..base
            },
            QuantLane::Fp8Rowwise => Self {
                allowed_quant_preferences: &[QuantPreference::ForceFp8],
                allowed_layer_override_lanes: &[QuantLane::Fp8Rowwise, QuantLane::Bf16],
                ..base
            },
            QuantLane::Nvfp4 => Self {
                allowed_quant_preferences: &[QuantPreference::ForceNvfp4],
                allowed_layer_override_lanes: &[QuantLane::Nvfp4, QuantLane::Int8ConvRot, QuantLane::Bf16],
                ..base
            },
            _ => Self { allowed_quant_preferences: &[], allowed_layer_override_lanes: &[], ..base },
        }
    }
}

/// Detect the dominant native quantization lane of a `cozytensors/1` checkpoint [`tensorfs::format::Component`].
pub fn detect_component_quant_lane(component: &tensorfs::format::Component) -> QuantLane {
    let (mut has_nvfp4, mut has_fp8, mut has_int8, mut has_f16) = (false, false, false, false);
    for t in &component.tensors {
        match &t.body {
            tensorfs::format::Body::Encoded { .. } => match tensorfs::ExecLayout::validate_canonical(t) {
                Ok(tensorfs::ExecLayout::Nvfp4) => has_nvfp4 = true,
                Ok(tensorfs::ExecLayout::Fp8Rowwise) => has_fp8 = true,
                Ok(tensorfs::ExecLayout::Int8ConvRot) => has_int8 = true,
                _ => {}
            },
            tensorfs::format::Body::Data(_) => match &t.dtype {
                tensorfs::format::Dtype::F8_E4M3 => has_fp8 = true,
                tensorfs::format::Dtype::I8 => has_int8 = true,
                tensorfs::format::Dtype::F16 => has_f16 = true,
                _ => {}
            },
        }
    }
    if has_nvfp4 {
        QuantLane::Nvfp4
    } else if has_fp8 {
        QuantLane::Fp8Rowwise
    } else if has_int8 {
        QuantLane::Int8ConvRot
    } else if has_f16 {
        QuantLane::Fp16
    } else {
        QuantLane::Bf16
    }
}

fn unsupported_policy(model: &str, setting: &str, detail: impl std::fmt::Display) -> ModelError {
    ModelError::Strassen(strassen::Error::Unsupported(format!(
        "{model}: {setting} {detail} (cannot be honored by this strassen::author path)"
    )))
}

/// Validate a standalone [`QuantPolicy`] against `supported` (usable inside `load_session`).
pub fn validate_quant_policy(
    policy: &QuantPolicy,
    model_name: &str,
    supported: &SupportedPolicies,
) -> Result<()> {
    if policy.preference != QuantPreference::Auto
        && !supported
            .allowed_quant_preferences
            .contains(&policy.preference)
    {
        return Err(unsupported_policy(
            model_name,
            "quant_policy",
            format!("{:?} is not supported", policy.preference),
        ));
    }
    if let Some((key, lane)) = policy
        .layer_overrides
        .iter()
        .find(|(_, l)| !supported.allowed_layer_override_lanes.contains(l))
    {
        return Err(unsupported_policy(
            model_name,
            "quant_policy",
            format!("override {key:?} -> {lane:?} is not supported"),
        ));
    }
    Ok(())
}

// These are the explicit selections representable by the dense DiT recorder.
// A backend supported elsewhere (for example in an encoder) is not a DiT pin.
const DENSE_DIT_PINS: &[AttentionBackend] = &[
    AttentionBackend::FlashAttention,
    AttentionBackend::Int8Mma,
];

/// Reject incompatible caller intent during preparation, before acquiring a model lease.
pub fn validate_dit_pin(
    model: &str,
    profile: InferenceProfile,
    requested: Option<AttentionBackend>,
) -> Result<()> {
    let Some(pin) = requested.filter(|b| *b != AttentionBackend::Auto) else {
        return Ok(());
    };
    if !DENSE_DIT_PINS.contains(&pin) {
        return Err(unsupported_policy(model, "attention_backend", pin.as_str()));
    }
    if profile == InferenceProfile::Exact && pin.is_lossy() {
        return Err(unsupported_policy(model, "attention_backend", "lossy pin conflicts with Exact"));
    }
    Ok(())
}

/// Validate request-level policies and resolve `(use_int8_attn, exact_attn_layers)` for a DiT step.
pub fn resolve_dit_attention_policy(
    ctx: &RunCtx<'_>,
    model_name: &str,
    dominant_lane: QuantLane,
    head_dim: usize,
    target_len: usize,
) -> Result<(bool, Vec<usize>)> {
    let table = AttentionPolicy::from_table_for_lane(
        ModelWorkload::ImageDit,
        ctx.profile(),
        ctx.engine().arch(),
        dominant_lane,
    );
    let (allowed_prefs, allowed_lanes): (&'static [QuantPreference], &'static [QuantLane]) =
        match dominant_lane {
            QuantLane::Int8ConvRot => (&[QuantPreference::ForceInt8], &[QuantLane::Int8ConvRot]),
            QuantLane::Fp8Rowwise => (&[QuantPreference::ForceFp8], &[QuantLane::Fp8Rowwise]),
            QuantLane::Nvfp4 => (&[QuantPreference::ForceNvfp4], &[QuantLane::Nvfp4]),
            QuantLane::Fp16 => (&[QuantPreference::ForceFp16], &[QuantLane::Fp16]),
            _ => (&[QuantPreference::ForceBf16], &[QuantLane::Bf16]),
        };
    let int8_ok = matches!(head_dim, 64 | 128 | 256);
    let supported = SupportedPolicies {
        workload: ModelWorkload::ImageDit,
        active_lane: dominant_lane,
        allowed_attention_backends: if int8_ok {
            &[AttentionBackend::FlashAttention, AttentionBackend::Int8Mma]
        } else {
            &[AttentionBackend::FlashAttention]
        },
        allows_lossy_profile_attention: int8_ok
            && table.backend == AttentionBackend::Int8Mma
            && table.dense_step_backend == AttentionBackend::Int8Mma,
        strict_lossless_profiles_only: false,
        allowed_quant_preferences: allowed_prefs,
        allowed_layer_override_lanes: allowed_lanes,
    };
    ctx.validate_author_policy(model_name, &supported)?;
    let use_int8 = match ctx.attention_backend() {
        Some(AttentionBackend::Int8Mma) => int8_ok,
        Some(AttentionBackend::FlashAttention) => false,
        _ => {
            int8_ok && table.backend == AttentionBackend::Int8Mma && target_len >= table.min_seq_len
        }
    };
    let exact_layers = if matches!(ctx.attention_backend(), Some(AttentionBackend::Int8Mma)) {
        Vec::new()
    } else {
        table.outlier_layers
    };
    Ok((use_int8, exact_layers))
}

/// Derive a deterministic non-zero RNG stream ID (`| 1`) from ordered reference content digests
/// so rectified-flow reference editing / multi-turn edits at the same `seed` never collide with
/// T2I stream `0` (`self-resonance` fix from `#5418`). Returns `0` when `ref_digests` is empty.
pub fn reference_conditioned_noise_stream(domain: &str, ref_digests: &[String]) -> u32 {
    if ref_digests.is_empty() {
        return 0;
    }
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in domain.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    for digest in ref_digests {
        h ^= (digest.len() as u64).wrapping_add(1);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        for &b in digest.as_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^= h >> 31;
    ((h as u32) ^ ((h >> 32) as u32)) | 1
}

/// Build a [`Rng::TorchCpu`] [`NoiseSpec`] whose stream is `0` when `ref_digests` is empty
/// (bit-identical to `NoiseSpec::torch_cpu(seed, shape, dtype)` for 0-reference T2I) and a
/// deterministic non-zero stream from [`reference_conditioned_noise_stream`] when conditioning on
/// one or more ordered reference images.
pub fn reference_conditioned_torch_cpu_noise(
    seed: u64,
    domain: &str,
    ref_digests: &[String],
    shape: impl Into<Vec<usize>>,
    dtype: DType,
) -> NoiseSpec {
    let stream = reference_conditioned_noise_stream(domain, ref_digests);
    NoiseSpec::new(Rng::TorchCpu, NoiseKey::new(seed, stream, 0), shape, dtype)
}

/// Derive a deterministic `u64` seed for models that draw through a seed-only RNG.
///
/// Returns `seed` unchanged when `ref_digests` is empty (0-reference T2I bit-identical) and mixes
/// `(seed, reference_conditioned_noise_stream(domain, ref_digests))` via SplitMix64 avalanche when
/// `!ref_digests.is_empty()` so same-seed edits never reuse the source image's initial noise.
pub fn reference_conditioned_seed(seed: u64, domain: &str, ref_digests: &[String]) -> u64 {
    let stream = reference_conditioned_noise_stream(domain, ref_digests);
    if stream == 0 {
        return seed;
    }
    let mut z = (seed ^ u64::from(stream).wrapping_mul(0x9e37_79b9_7f4a_7c15))
        .wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Validate `ctx.attention_backend()`, `ctx.quant_policy()`, and `ctx.profile()` against
/// `supported`, loudly refusing any explicit policy the `strassen::author` path cannot honor (`#5355`).
pub fn validate_author_request_policy(
    ctx: &RunCtx<'_>,
    model_name: &str,
    supported: &SupportedPolicies,
) -> Result<()> {
    if let Some(backend) = ctx
        .attention_backend()
        .filter(|&b| b != AttentionBackend::Auto)
        && !supported.allowed_attention_backends.contains(&backend)
    {
        return Err(unsupported_policy(
            model_name,
            "attention_backend",
            format!("{backend:?} cannot be selected"),
        ));
    }
    let profile = ctx.profile();
    if supported.strict_lossless_profiles_only
        && !matches!(profile, InferenceProfile::Exact | InferenceProfile::Quality)
    {
        return Err(unsupported_policy(
            model_name,
            "profile",
            format!("{profile:?} is not supported"),
        ));
    }
    if !supported.allows_lossy_profile_attention {
        let arch = ctx.engine().arch();
        let attn = AttentionPolicy::from_table_for_lane(
            supported.workload,
            profile,
            arch,
            supported.active_lane,
        );
        if attn.backend.is_lossy() || attn.dense_step_backend.is_lossy() {
            return Err(unsupported_policy(
                model_name,
                "profile",
                format!(
                    "{profile:?} selects lossy {:?} attention on {arch:?}",
                    attn.backend
                ),
            ));
        }
    }
    validate_quant_policy(ctx.quant_policy(), model_name, supported)
}

// ---- 2. Text Encoder Stage Attribution ----

#[derive(Debug, Clone)]
pub struct StagedPromptEncoding {
    pub output: TextEncodeOutput,
    pub token_tags: Vec<u8>,
}

/// Invoke `ctx.text_encoder()` with uniform cold/warm stage progression
/// (`"loading text encoder"` on cold load -> `"encoding prompt"`) and cooperative cancellation.
pub fn encode_prompt_with_stages(
    ctx: &mut RunCtx<'_>,
    req: &TextEncodeRequest,
    text_encoder_warmed: &mut bool,
) -> Result<StagedPromptEncoding> {
    if ctx.is_cancelled() {
        return Err(ModelError::Cancelled);
    }
    let was_warmed = *text_encoder_warmed;
    let (output, token_tags) = {
        let (mut saw_loading, mut saw_encoding) = (false, false);
        let (te, sink) = ctx.text_encoder_and_sink_mut();
        if !was_warmed {
            sink.on_stage(STAGE_LOADING_TEXT_ENCODER);
            saw_loading = true;
        }
        let res = te.encode_with_tags_and_stage(req, &mut |stage| {
            if stage.starts_with(STAGE_LOADING_TEXT_ENCODER) {
                if saw_loading && stage == STAGE_LOADING_TEXT_ENCODER {
                    return;
                }
                saw_loading = true;
            }
            if stage == STAGE_ENCODING_PROMPT {
                saw_encoding = true;
            }
            sink.on_stage(stage);
        })?;
        if !saw_encoding {
            sink.on_stage(STAGE_ENCODING_PROMPT);
        }
        res
    };
    if ctx.is_cancelled() {
        return Err(ModelError::Cancelled);
    }
    *text_encoder_warmed = true;
    Ok(StagedPromptEncoding { output, token_tags })
}

/// Encode positive + optional CFG negative prompts with uniform cold/warm stage attribution,
/// using a single `encode_batch` window when both prompts differ.
pub fn encode_prompt_pair_with_stages(
    ctx: &mut RunCtx<'_>,
    pos_req: &TextEncodeRequest,
    neg_req: Option<&TextEncodeRequest>,
    text_encoder_warmed: &mut bool,
) -> Result<(TextEncodeOutput, Option<TextEncodeOutput>)> {
    let Some(neg) = neg_req else {
        return Ok((
            encode_prompt_with_stages(ctx, pos_req, text_encoder_warmed)?.output,
            None,
        ));
    };
    if pos_req == neg {
        let pos = encode_prompt_with_stages(ctx, pos_req, text_encoder_warmed)?.output;
        return Ok((pos.clone(), Some(pos)));
    }
    if ctx.is_cancelled() {
        return Err(ModelError::Cancelled);
    }
    if !*text_encoder_warmed {
        ctx.set_stage(STAGE_LOADING_TEXT_ENCODER);
    }
    ctx.set_stage(STAGE_ENCODING_PROMPT);
    let mut batch = ctx
        .text_encoder()
        .encode_batch(&[pos_req.clone(), neg.clone()])?;
    if ctx.is_cancelled() {
        return Err(ModelError::Cancelled);
    }
    if batch.len() != 2 {
        return Err(ModelError::TextEncoder(format!(
            "encode_batch returned {} outputs (expected 2)",
            batch.len()
        )));
    }
    *text_encoder_warmed = true;
    let neg_out = batch.pop().expect("len == 2");
    let pos_out = batch.pop().expect("len == 2");
    Ok((pos_out, Some(neg_out)))
}

// ---- 3. Reference Image Preparation, Planar Conversions & Artifact Encoding ----

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReferenceFitMode {
    AspectSnap {
        align: u32,
        min_side: u32,
        max_side: u32,
        target_area_pixels: Option<u64>,
        max_edge: Option<u32>,
    },
    CoverCrop {
        width: u32,
        height: u32,
    },
    ContainPad {
        width: u32,
        height: u32,
        pad_mode: PadMode,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReferencePrepSpec {
    pub fit: ReferenceFitMode,
    pub rounding: RoundingMode,
    /// Preserve straight RGBA8 in `rgba8` alongside white-composited RGB8 (`#5301`/`#5302`).
    pub preserve_alpha: bool,
}

impl ReferencePrepSpec {
    pub const fn new(fit: ReferenceFitMode) -> Self {
        Self {
            fit,
            rounding: RoundingMode::HalfAwayFromZero,
            preserve_alpha: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedReferenceImage {
    pub source_width: u32,
    pub source_height: u32,
    pub width: u32,
    pub height: u32,
    pub rgb8: Vec<u8>,
    pub rgba8: Option<Vec<u8>>,
    pub pad_crop_box: Option<(u32, u32, u32, u32)>,
    pub digest: Option<String>,
}

fn require_dims(label: &str, w: u32, h: u32) -> Result<()> {
    if w == 0 || h == 0 {
        return Err(ModelError::InvalidInput(format!(
            "{label} requires positive dims, got {w}x{h}"
        )));
    }
    Ok(())
}

/// Compute aspect-preserving `(width, height)` snapped to `align` within `[min_side, max_side]`.
pub fn compute_aspect_snapped_size(
    src_w: u32,
    src_h: u32,
    align: u32,
    min_side: u32,
    max_side: u32,
    target_area_pixels: Option<u64>,
    max_edge: Option<u32>,
) -> Result<(u32, u32)> {
    require_dims("reference image", src_w, src_h)?;
    if align == 0
        || min_side == 0
        || max_side < min_side
        || target_area_pixels == Some(0)
        || max_edge == Some(0)
    {
        return Err(ModelError::InvalidInput(format!(
            "invalid aspect-snap bounds: align={align}, min={min_side}, max={max_side}"
        )));
    }
    let lo = min_side
        .div_ceil(align)
        .checked_mul(align)
        .ok_or_else(|| ModelError::InvalidInput("aligned min_side overflows u32".into()))?;
    let hi = (max_side / align) * align;
    if lo > hi {
        return Err(ModelError::InvalidInput(format!(
            "no multiple of {align} in [{min_side}, {max_side}]"
        )));
    }
    let (mut raw_w, mut raw_h) = (f64::from(src_w), f64::from(src_h));
    if let Some(area) = target_area_pixels {
        let ratio = raw_w / raw_h;
        raw_w = ((area as f64) * ratio).sqrt();
        raw_h = raw_w / ratio;
    }
    for cap in [max_edge.map(f64::from), Some(f64::from(hi))]
        .into_iter()
        .flatten()
    {
        let longest = raw_w.max(raw_h);
        if longest > cap {
            let s = cap / longest;
            raw_w *= s;
            raw_h *= s;
        }
    }
    let snap = |v: f64| {
        ((v / f64::from(align)).round() as u32)
            .saturating_mul(align)
            .clamp(lo, hi)
    };
    Ok((snap(raw_w), snap(raw_h)))
}

#[inline]
fn composite_channel_over_white(c: u8, a: u8) -> u8 {
    match a {
        255 => c,
        0 => 255,
        _ => ((u16::from(c) * u16::from(a) + 255 * (255 - u16::from(a)) + 127) / 255) as u8,
    }
}

fn pad_rgba8(
    rgba: &[u8],
    (sw, sh): (u32, u32),
    (dw, dh): (u32, u32),
    (left, top): (u32, u32),
    mode: PadMode,
) -> Result<Vec<u8>> {
    let map = |mut idx: i64, n: i64| -> usize {
        if n <= 1 {
            return 0;
        }
        while idx < 0 || idx >= n {
            idx = match mode {
                PadMode::Reflect => {
                    if idx < 0 {
                        -idx
                    } else {
                        2 * (n - 1) - idx
                    }
                }
                PadMode::Symmetric => {
                    if idx < 0 {
                        -idx - 1
                    } else {
                        2 * n - 1 - idx
                    }
                }
            };
        }
        idx as usize
    };
    let expected = (sw as usize)
        .checked_mul(sh as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| ModelError::InvalidInput("RGBA pad src overflow".into()))?;
    let out_len = (dw as usize)
        .checked_mul(dh as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| ModelError::InvalidInput("RGBA pad dst overflow".into()))?;
    if rgba.len() != expected {
        return Err(ModelError::InvalidInput(format!(
            "RGBA pad len {} != {expected}",
            rgba.len()
        )));
    }
    let mut out = vec![0u8; out_len];
    for dy in 0..(dh as usize) {
        let (sy, dst_row) = (
            map(dy as i64 - i64::from(top), i64::from(sh)),
            dy * (dw as usize) * 4,
        );
        let src_row = sy * (sw as usize) * 4;
        for dx in 0..(dw as usize) {
            let sx = map(dx as i64 - i64::from(left), i64::from(sw));
            out[dst_row + dx * 4..dst_row + dx * 4 + 4]
                .copy_from_slice(&rgba[src_row + sx * 4..src_row + sx * 4 + 4]);
        }
    }
    Ok(out)
}

fn resize_pair(
    src_rgb: &[u8],
    src_rgba: Option<&[u8]>,
    (sw, sh): (u32, u32),
    (dw, dh): (u32, u32),
    cover: bool,
    rounding: RoundingMode,
) -> Result<(Vec<u8>, Option<Vec<u8>>)> {
    let (swu, shu, dwu, dhu) = (sw as usize, sh as usize, dw as usize, dh as usize);
    let rgb = match ((sw, sh) == (dw, dh), cover) {
        (true, _) => src_rgb.to_vec(),
        (false, true) => resize_cover_crop_rgb8(src_rgb, swu, shu, dwu, dhu, rounding)?,
        (false, false) => resize_lanczos3_rgb8(src_rgb, swu, shu, dwu, dhu, rounding)?,
    };
    let rgba = match src_rgba {
        None => None,
        Some(r) if (sw, sh) == (dw, dh) => Some(r.to_vec()),
        Some(r) if cover => Some(resize_cover_crop_rgba8(r, swu, shu, dwu, dhu, rounding)?),
        Some(r) => Some(resize_lanczos_rgba8_premultiplied(
            r, swu, shu, dwu, dhu, rounding,
        )?),
    };
    Ok((rgb, rgba))
}

/// Prepare in-memory RGB8 (`3`) or straight RGBA8 (`4`) reference pixels without allocating
/// unused 4-channel buffers (`#5301`/`#5302`).
pub fn prepare_reference_pixels(
    pixels: &[u8],
    src_channels: usize,
    src_w: u32,
    src_h: u32,
    spec: &ReferencePrepSpec,
) -> Result<PreparedReferenceImage> {
    require_dims("reference image", src_w, src_h)?;
    if !matches!(src_channels, 3 | 4) {
        return Err(ModelError::InvalidInput(format!(
            "reference expects 3 or 4 channels, got {src_channels}"
        )));
    }
    let expected = (src_w as usize)
        .checked_mul(src_h as usize)
        .and_then(|n| n.checked_mul(src_channels))
        .ok_or_else(|| ModelError::InvalidInput("reference pixel dimensions overflow".into()))?;
    if pixels.len() != expected {
        return Err(ModelError::InvalidInput(format!(
            "reference {src_w}x{src_h}x{src_channels} expects {expected} bytes, got {}",
            pixels.len()
        )));
    }
    let src_rgb_buf = (src_channels == 4).then(|| composite_rgba8_over_white(pixels));
    let src_rgb = src_rgb_buf.as_deref().unwrap_or(pixels);
    let src_rgba_buf = (spec.preserve_alpha && src_channels == 3).then(|| rgb8_to_rgba8(pixels));
    let src_rgba = spec
        .preserve_alpha
        .then(|| src_rgba_buf.as_deref().unwrap_or(pixels));

    let (width, height, rgb8, rgba8, pad_crop_box) = match spec.fit {
        ReferenceFitMode::AspectSnap {
            align,
            min_side,
            max_side,
            target_area_pixels,
            max_edge,
        } => {
            let (tw, th) = compute_aspect_snapped_size(
                src_w,
                src_h,
                align,
                min_side,
                max_side,
                target_area_pixels,
                max_edge,
            )?;
            let (rgb, rgba) = resize_pair(
                src_rgb,
                src_rgba,
                (src_w, src_h),
                (tw, th),
                false,
                spec.rounding,
            )?;
            (tw, th, rgb, rgba, None)
        }
        ReferenceFitMode::CoverCrop { width, height } => {
            require_dims("CoverCrop target", width, height)?;
            let (rgb, rgba) = resize_pair(
                src_rgb,
                src_rgba,
                (src_w, src_h),
                (width, height),
                true,
                spec.rounding,
            )?;
            (width, height, rgb, rgba, None)
        }
        ReferenceFitMode::ContainPad {
            width,
            height,
            pad_mode,
        } => {
            require_dims("ContainPad target", width, height)?;
            let scale =
                (f64::from(width) / f64::from(src_w)).min(f64::from(height) / f64::from(src_h));
            let fit_w = ((f64::from(src_w) * scale).round() as u32).clamp(1, width);
            let fit_h = ((f64::from(src_h) * scale).round() as u32).clamp(1, height);
            let (rgb, rgba) = resize_pair(
                src_rgb,
                src_rgba,
                (src_w, src_h),
                (fit_w, fit_h),
                false,
                spec.rounding,
            )?;
            if (fit_w, fit_h) == (width, height) {
                (width, height, rgb, rgba, None)
            } else {
                let (left, top) = ((width - fit_w) / 2, (height - fit_h) / 2);
                let padded_rgb =
                    pad_rgb8(&rgb, (fit_w, fit_h), (width, height), (left, top), pad_mode)?;
                let padded_rgba = rgba
                    .map(|r| pad_rgba8(&r, (fit_w, fit_h), (width, height), (left, top), pad_mode))
                    .transpose()?;
                (
                    width,
                    height,
                    padded_rgb,
                    padded_rgba,
                    Some((left, top, left + fit_w, top + fit_h)),
                )
            }
        }
    };
    Ok(PreparedReferenceImage {
        source_width: src_w,
        source_height: src_h,
        width,
        height,
        rgb8,
        rgba8,
        pad_crop_box,
        digest: None,
    })
}

/// Decode ONE staged reference image from disk, prepare it per `spec`, attach its `"sha256:..."`
/// digest, and immediately drop the raw source buffer (`#5302`).
pub fn prepare_reference_image(
    media: &StagedMedia,
    spec: &ReferencePrepSpec,
) -> Result<PreparedReferenceImage> {
    let (w, h, pixels, ch, digest) = if spec.preserve_alpha {
        let (w, h, rgba, digest) = decode_staged_image_rgba(media)?;
        (w, h, rgba, 4usize, digest)
    } else {
        let (w, h, rgb, digest) = decode_staged_image_rgb(media)?;
        (w, h, rgb, 3usize, digest)
    };
    let mut prepared = prepare_reference_pixels(&pixels, ch, w, h, spec)?;
    prepared.digest = Some(digest);
    Ok(prepared)
}

/// Convert interleaved RGB8 `[H, W, 3]` to planar `[3, H, W]` FP32 in `[-1, 1]`.
pub fn rgb_bytes_to_planar_f32_neg1_pos1(rgb: &[u8], width: u32, height: u32) -> Result<Vec<f32>> {
    require_dims("rgb_bytes_to_planar_f32_neg1_pos1", width, height)?;
    Ok(rgb8_to_nchw_neg1_1(rgb, width, height)?)
}

/// Convert interleaved RGB8 `[H, W, 3]` to planar `[3, H, W]` FP32 in `[0, 1]`.
pub fn rgb_bytes_to_planar_f32_zero_one(rgb: &[u8], width: u32, height: u32) -> Result<Vec<f32>> {
    require_dims("rgb_bytes_to_planar_f32_zero_one", width, height)?;
    Ok(rgb8_to_nchw_f32(rgb, width as usize, height as usize)?)
}

/// Convert interleaved RGBA8 `[H, W, 4]` directly to planar `[out_channels, H, W]` FP32 in `[-1, 1]`.
pub fn rgba_bytes_to_planar_f32_neg1_pos1(
    rgba: &[u8],
    width: u32,
    height: u32,
    out_channels: usize,
) -> Result<Vec<f32>> {
    require_dims("rgba_bytes_to_planar_f32_neg1_pos1", width, height)?;
    Ok(rgba8_to_nchw_neg1_1(rgba, out_channels, width, height)?)
}

/// Convert RGB8 (`3`) or straight RGBA8 (`4`) directly to planar `[dst_channels, H, W]` BF16
/// little-endian bytes in `[-1, 1]`, preserving FP32 normalization before BF16 rounding with ZERO
/// intermediate RGBA or FP32 full-image allocations (`#5301`).
pub fn rgb_or_rgba_bytes_to_planar_bf16_neg1_pos1(
    pixels: &[u8],
    src_channels: usize,
    dst_channels: usize,
    width: u32,
    height: u32,
) -> Result<Vec<u8>> {
    require_dims("rgb_or_rgba_bytes_to_planar_bf16_neg1_pos1", width, height)?;
    if !matches!(src_channels, 3 | 4) || !matches!(dst_channels, 3 | 4) {
        return Err(ModelError::InvalidInput(format!(
            "planar BF16 expects channels in {{3, 4}}, got {src_channels} -> {dst_channels}"
        )));
    }
    let hw = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| ModelError::InvalidInput("planar BF16 pixel overflow".into()))?;
    let expected_in = hw
        .checked_mul(src_channels)
        .ok_or_else(|| ModelError::InvalidInput("planar BF16 input byte overflow".into()))?;
    let out_bytes = hw
        .checked_mul(dst_channels)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| ModelError::InvalidInput("planar BF16 output byte overflow".into()))?;
    if pixels.len() != expected_in {
        return Err(ModelError::InvalidInput(format!(
            "planar BF16 {width}x{height}x{src_channels} expects {expected_in} bytes, got {}",
            pixels.len()
        )));
    }
    let (mut out, plane) = (vec![0u8; out_bytes], hw * 2);
    let to_bf16 = |b: u8| f32_to_bf16_bits(f32::from(b) / 127.5 - 1.0).to_le_bytes();
    let one = f32_to_bf16_bits(1.0).to_le_bytes();
    for i in 0..hw {
        let p = &pixels[i * src_channels..i * src_channels + src_channels];
        let (r, g, b) = if src_channels == 4 && dst_channels == 3 {
            (
                composite_channel_over_white(p[0], p[3]),
                composite_channel_over_white(p[1], p[3]),
                composite_channel_over_white(p[2], p[3]),
            )
        } else {
            (p[0], p[1], p[2])
        };
        let o = i * 2;
        out[o..o + 2].copy_from_slice(&to_bf16(r));
        out[plane + o..plane + o + 2].copy_from_slice(&to_bf16(g));
        out[2 * plane + o..2 * plane + o + 2].copy_from_slice(&to_bf16(b));
        if dst_channels == 4 {
            let a_bytes = if src_channels == 4 {
                to_bf16(p[3])
            } else {
                one
            };
            out[3 * plane + o..3 * plane + o + 2].copy_from_slice(&a_bytes);
        }
    }
    Ok(out)
}

/// Convert planar `[3, H, W]` FP32 in `[-1, 1]` to interleaved RGB8 `[H, W, 3]` (rejects NaN/Inf).
pub fn planar_f32_neg1_pos1_to_rgb8(planar: &[f32], width: u32, height: u32) -> Result<Vec<u8>> {
    require_dims("planar_f32_neg1_pos1_to_rgb8", width, height)?;
    let (rgb, stats) = f32_chw_to_rgb_u8(planar, width, height)?;
    if stats.non_finite > 0 {
        return Err(ModelError::Execution(format!(
            "decoded RGB has {}/{} non-finite values",
            stats.non_finite, stats.elements
        )));
    }
    Ok(rgb)
}

/// Convert planar `[3, H, W]` FP32 in `[0, 1]` to interleaved RGB8 `[H, W, 3]` (rejects NaN/Inf).
pub fn planar_f32_zero_one_to_rgb8(planar: &[f32], width: u32, height: u32) -> Result<Vec<u8>> {
    require_dims("planar_f32_zero_one_to_rgb8", width, height)?;
    if let Some((idx, &val)) = planar.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(ModelError::Execution(format!(
            "decoded [0, 1] RGB has non-finite value at {idx}: {val}"
        )));
    }
    Ok(nchw_f32_to_rgb8(planar, width as usize, height as usize)?)
}

/// Convert planar `[channels, H, W]` (`channels` in `{3, 4}`) FP32 in `[-1, 1]` to RGBA8.
pub fn planar_f32_neg1_pos1_to_rgba8(
    planar: &[f32],
    channels: usize,
    width: u32,
    height: u32,
) -> Result<Vec<u8>> {
    require_dims("planar_f32_neg1_pos1_to_rgba8", width, height)?;
    let (rgba, stats) = f32_chw_to_rgba_u8(planar, channels, width, height)?;
    if stats.non_finite > 0 {
        return Err(ModelError::Execution(format!(
            "decoded RGBA has {}/{} non-finite values",
            stats.non_finite, stats.elements
        )));
    }
    Ok(rgba)
}

/// Fast single-pass planar `[-1, 1]` BF16 CHW (`[C, H, W]` little-endian bytes) to packed RGBA8
/// conversion via a 64 KiB LUT (avoids allocating and scanning an intermediate `Vec<f32>`).
pub fn planar_bf16_neg1_pos1_to_rgba8(
    raw_bf16: &[u8],
    channels: usize,
    width: u32,
    height: u32,
) -> Result<Vec<u8>> {
    require_dims("planar_bf16_neg1_pos1_to_rgba8", width, height)?;
    if channels < 3 {
        return Err(ModelError::Execution(format!("decoded BF16 expects >= 3 channels, got {channels}")));
    }
    let plane = (width as usize).saturating_mul(height as usize);
    let need_bytes = channels.saturating_mul(plane).saturating_mul(2);
    if raw_bf16.len() < need_bytes {
        return Err(ModelError::Execution(format!(
            "decoded BF16 byte length {} < expected {need_bytes} ({channels}x{height}x{width})",
            raw_bf16.len()
        )));
    }
    static BF16_TO_U8: std::sync::OnceLock<[u8; 65536]> = std::sync::OnceLock::new();
    let lut = BF16_TO_U8.get_or_init(|| {
        let mut t = [0u8; 65536];
        for (bits, slot) in t.iter_mut().enumerate() {
            let f = f32::from_bits((bits as u32) << 16);
            *slot = if f.is_finite() {
                (((f.clamp(-1.0, 1.0) + 1.0) * 127.5).round()) as u8
            } else {
                0
            };
        }
        t
    });
    let plane_bytes = plane * 2;
    let r_plane = &raw_bf16[..plane_bytes];
    let g_plane = &raw_bf16[plane_bytes..2 * plane_bytes];
    let b_plane = &raw_bf16[2 * plane_bytes..3 * plane_bytes];
    let mut non_finite = 0usize;
    let mut rgba = vec![255u8; plane * 4];
    for i in 0..plane {
        let off = i * 2;
        let rb = u16::from_le_bytes([r_plane[off], r_plane[off + 1]]);
        let gb = u16::from_le_bytes([g_plane[off], g_plane[off + 1]]);
        let bb = u16::from_le_bytes([b_plane[off], b_plane[off + 1]]);
        if (rb & 0x7f80) == 0x7f80 || (gb & 0x7f80) == 0x7f80 || (bb & 0x7f80) == 0x7f80 {
            non_finite += 1;
        }
        let dst = i * 4;
        rgba[dst] = lut[rb as usize];
        rgba[dst + 1] = lut[gb as usize];
        rgba[dst + 2] = lut[bb as usize];
    }
    if non_finite > 0 {
        return Err(ModelError::Execution(format!(
            "decoded BF16 RGBA has {non_finite}/{plane} non-finite pixels"
        )));
    }
    Ok(rgba)
}

#[derive(Debug, Clone, Copy)]
pub enum DecodedImagePixels<'a> {
    Rgb8(&'a [u8]),
    Rgba8 {
        bytes: &'a [u8],
        keep_alpha: bool,
    },
    PlanarF32Neg1Pos1 {
        data: &'a [f32],
        channels: usize,
        keep_alpha: bool,
    },
}

/// Encode decoded VAE pixels into PNG or lossless WebP (loudly refusing `jpeg`), emit into `ctx`
/// with byte-limit and cancellation enforcement, and record image taps per `taps`.
#[allow(clippy::too_many_arguments)]
pub fn encode_image_artifact(
    ctx: &mut RunCtx<'_>,
    pixels: DecodedImagePixels<'_>,
    width: u32,
    height: u32,
    format: ImageFormat,
    seed: Option<u64>,
    prompt: Option<String>,
    taps: ImageTaps,
) -> Result<ImageArtifact> {
    require_dims("encode_image_artifact", width, height)?;
    match pixels {
        DecodedImagePixels::Rgb8(rgb) => {
            emit_rgb8_image_with_taps(ctx, rgb, width, height, format, seed, prompt, taps)
        }
        DecodedImagePixels::Rgba8 { bytes, keep_alpha } => emit_rgba8_image_with_taps(
            ctx, bytes, width, height, format, seed, prompt, keep_alpha, taps,
        ),
        DecodedImagePixels::PlanarF32Neg1Pos1 {
            data,
            channels: 3,
            keep_alpha: false,
        } => {
            let rgb = planar_f32_neg1_pos1_to_rgb8(data, width, height)?;
            emit_rgb8_image_with_taps(ctx, &rgb, width, height, format, seed, prompt, taps)
        }
        DecodedImagePixels::PlanarF32Neg1Pos1 {
            data,
            channels,
            keep_alpha,
        } => {
            let rgba = planar_f32_neg1_pos1_to_rgba8(data, channels, width, height)?;
            emit_rgba8_image_with_taps(
                ctx, &rgba, width, height, format, seed, prompt, keep_alpha, taps,
            )
        }
    }
}

// ---- 4. Deterministic Noise Init, StepYieldGate & Oracle Taps ----

/// Generate deterministic `N(0, 1)` Gaussian latent noise for `[batch, c, h, w]` via `Noise::torch_cpu(seed)`.
pub fn init_latent_noise_f32(seed: u64, shape: [usize; 4]) -> Result<Vec<f32>> {
    if shape.contains(&0) {
        return Err(ModelError::InvalidInput(format!(
            "latent noise shape {shape:?} must be strictly positive"
        )));
    }
    let count = shape
        .into_iter()
        .try_fold(1usize, usize::checked_mul)
        .ok_or_else(|| {
            ModelError::InvalidInput(format!("latent noise shape {shape:?} overflows usize"))
        })?;
    Ok(Noise::torch_cpu(seed).randn_f32(count))
}

/// Same as [`init_latent_noise_f32`], rounded to BF16 precision (`torch.randn(..., bfloat16)`).
pub fn init_latent_noise_bf16_f32(seed: u64, shape: [usize; 4]) -> Result<Vec<f32>> {
    Ok(init_latent_noise_f32(seed, shape)?
        .into_iter()
        .map(|v| f32::from_bits(u32::from(f32_to_bf16_bits(v)) << 16))
        .collect())
}

/// Enter `ctx`'s [`strassen::StepYieldGate`] sampler loop scope if attached.
#[inline]
pub fn enter_sampler_yield_scope(ctx: &RunCtx<'_>) -> Option<StepYieldLoopGuard> {
    ctx.yield_gate().map(|gate| gate.enter_loop())
}

/// Cooperative cancellation + Tier-2 [`strassen::StepYieldGate`] boundary check between diffusion
/// sampler steps. Returns `Ok(true)` if a preemption yield occurred.
pub fn check_step_yield_and_cancel(
    ctx: &mut RunCtx<'_>,
    step_idx: usize,
    total_steps: usize,
    on_suspend: impl FnOnce(&mut RunCtx<'_>) -> strassen::Result<u64>,
    on_resume: impl FnOnce(&mut RunCtx<'_>) -> strassen::Result<()>,
) -> Result<bool> {
    if ctx.is_cancelled() {
        return Err(ModelError::Cancelled);
    }
    if step_idx.saturating_add(1) >= total_steps {
        return Ok(false);
    }
    let Some(gate) = ctx.yield_gate().cloned() else {
        return Ok(false);
    };
    let cancel = Arc::clone(ctx.cancellation());
    let yielded = gate.maybe_yield_at_step_boundary_with(
        step_idx,
        Some(cancel.as_ref()),
        ctx,
        on_suspend,
        on_resume,
    )?;
    if ctx.is_cancelled() {
        return Err(ModelError::Cancelled);
    }
    Ok(yielded)
}

#[derive(Debug, Clone, Copy)]
pub struct FloatTapView<'a> {
    pub shape: &'a [usize],
    pub values: &'a [f32],
    pub step: Option<usize>,
}

#[derive(Debug, Clone, Copy)]
pub struct DecodedRgbTapView<'a> {
    pub width: u32,
    pub height: u32,
    pub rgb8: &'a [u8],
}

/// Standardized 4-tap diffusion oracle bundle (`prompt_embeds`, `init_noise`, `final_latent`, `decoded_rgb`).
#[derive(Debug, Clone, Copy, Default)]
pub struct StandardDiffusionTaps<'a> {
    pub prompt_embeds: Option<FloatTapView<'a>>,
    pub init_noise: Option<FloatTapView<'a>>,
    pub final_latent: Option<FloatTapView<'a>>,
    pub decoded_rgb: Option<DecodedRgbTapView<'a>>,
}

/// Emit the standardized 4-tap diffusion oracle bundle (`prompt_embeds`, `init_noise`,
/// `final_latent`, `decoded_rgb`). Zero-cost atomic no-op when `!ctx.tap_enabled()`.
pub fn emit_standard_diffusion_taps(
    ctx: &mut RunCtx<'_>,
    taps: &StandardDiffusionTaps<'_>,
) -> Result<()> {
    if !ctx.tap_enabled() {
        return Ok(());
    }
    for (name, opt_view) in [
        (TAP_PROMPT_EMBEDS, taps.prompt_embeds),
        (TAP_INIT_NOISE, taps.init_noise),
        (TAP_FINAL_LATENT, taps.final_latent),
    ] {
        if let Some(view) = opt_view {
            let expected = (!view.shape.is_empty())
                .then(|| {
                    view.shape
                        .iter()
                        .copied()
                        .try_fold(1usize, usize::checked_mul)
                })
                .flatten()
                .filter(|&n| n > 0)
                .ok_or_else(|| {
                    ModelError::InvalidInput(format!(
                        "oracle tap `{name}` invalid shape {:?}",
                        view.shape
                    ))
                })?;
            if view.values.len() != expected {
                return Err(ModelError::InvalidInput(format!(
                    "oracle tap `{name}` expects {expected} values, got {}",
                    view.values.len()
                )));
            }
            ctx.tap_f32(name, view.step, view.shape.to_vec(), view.values);
        }
    }
    if let Some(rgb) = taps.decoded_rgb {
        require_dims("decoded_rgb oracle tap", rgb.width, rgb.height)?;
        let expected = (rgb.width as usize)
            .checked_mul(rgb.height as usize)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| ModelError::InvalidInput("decoded_rgb oracle tap overflow".into()))?;
        if rgb.rgb8.len() != expected {
            return Err(ModelError::InvalidInput(format!(
                "decoded_rgb tap expects {expected} bytes, got {}",
                rgb.rgb8.len()
            )));
        }
        let values: Vec<f32> = rgb.rgb8.iter().map(|&b| f32::from(b) / 255.0).collect();
        ctx.tap_f32(
            TAP_DECODED_RGB,
            None,
            vec![rgb.height as usize, rgb.width as usize, 3],
            &values,
        );
        ctx.tap_recorder_mut().set_dimensions(rgb.width, rgb.height);
        ctx.tap_recorder_mut().set_decoded_rgb(rgb.rgb8.to_vec());
    }
    Ok(())
}

// ---- 5. RunCtx Host Conveniences (cr-434 Request Adapter Layer) ----

impl RunCtx<'_> {
    /// Host-side validation of requested attention, profile, and quantization policies (`#5355`).
    pub fn validate_author_policy(
        &self,
        model_name: &str,
        supported: &SupportedPolicies,
    ) -> Result<()> {
        validate_author_request_policy(self, model_name, supported)
    }

    /// Host convenience behind `cr-434`'s `req.encode_text`: encodes `req` with cold/warm stages
    /// and cancellation checks.
    pub fn encode_prompt_staged(
        &mut self,
        req: &TextEncodeRequest,
        text_encoder_warmed: &mut bool,
    ) -> Result<StagedPromptEncoding> {
        encode_prompt_with_stages(self, req, text_encoder_warmed)
    }

    /// Host convenience behind `cr-434`'s `req.noise`: checks cancellation and draws deterministic
    /// `N(0, 1)` Gaussian latent noise for `[batch, c, h, w]`.
    pub fn init_latent_noise_f32(&self, seed: u64, shape: [usize; 4]) -> Result<Vec<f32>> {
        if self.is_cancelled() {
            return Err(ModelError::Cancelled);
        }
        init_latent_noise_f32(seed, shape)
    }

    /// Host convenience behind `cr-434`'s `req.decode_image` publication step: encodes and emits
    /// a decoded image artifact with byte-limit, cancellation, and tap handling.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_image_artifact(
        &mut self,
        pixels: DecodedImagePixels<'_>,
        width: u32,
        height: u32,
        format: ImageFormat,
        seed: Option<u64>,
        prompt: Option<String>,
        taps: ImageTaps,
    ) -> Result<ImageArtifact> {
        encode_image_artifact(self, pixels, width, height, format, seed, prompt, taps)
    }

    /// Host convenience emitting the standardized 4-tap diffusion oracle bundle when taps are on.
    pub fn emit_standard_diffusion_taps(&mut self, taps: &StandardDiffusionTaps<'_>) -> Result<()> {
        emit_standard_diffusion_taps(self, taps)
    }
}

// ============================================================================
// Shared `#[entrypoint]` Diffusion Plumbing (`GEMINI-NEXT-11` §6 / `cr-455`)
// ============================================================================

/// Pack RGB8 (`src_channels = 3`) or RGBA8 (`src_channels = 4`) pixel bytes into a
/// `[1, dst_channels, H, W]` BF16 NCHW [`strassen::prelude::HostTensor`] normalized to `[-1, 1]`.
pub fn bytes_to_vae_bf16_nchw(
    pixels: &[u8],
    src_channels: usize,
    dst_channels: usize,
    w: u32,
    h: u32,
    op: &str,
) -> strassen::prelude::Result<strassen::prelude::HostTensor> {
    let bytes = rgb_or_rgba_bytes_to_planar_bf16_neg1_pos1(pixels, src_channels, dst_channels, w, h)
        .map_err(|e| strassen::prelude::AuthorError::InvalidOp {
            op: op.to_owned(),
            detail: e.to_string(),
        })?;
    strassen::prelude::HostTensor::from_raw(
        strassen::prelude::TensorDesc::new(
            vec![1, dst_channels, h as usize, w as usize],
            DType::Bf16,
            strassen::Layout::Nchw,
        ),
        bytes,
    )
}

/// Cover-crop resize RGB8 pixels to `(dst_w, dst_h)`, cloning unchanged if dimensions already match.
pub fn resize_rgb8_to_canvas(
    rgb: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    rounding: RoundingMode,
    op: &str,
) -> strassen::prelude::Result<Vec<u8>> {
    if src_w == dst_w && src_h == dst_h {
        return Ok(rgb.to_vec());
    }
    resize_cover_crop_rgb8(
        rgb,
        src_w as usize,
        src_h as usize,
        dst_w as usize,
        dst_h as usize,
        rounding,
    )
    .map_err(|e| strassen::prelude::AuthorError::InvalidOp {
        op: op.to_owned(),
        detail: e.to_string(),
    })
}

/// Cover-crop resize an RGBA8 reference into `(resized_rgba8, resized_white_composited_rgb8)`
/// for dual VAE + VLM reference conditioning.
pub fn resize_rgba8_and_white_rgb8(
    rgba: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    rounding: RoundingMode,
    op: &str,
) -> strassen::prelude::Result<(Vec<u8>, Vec<u8>)> {
    let rgb_over_white = composite_rgba8_over_white(rgba);
    if src_w == dst_w && src_h == dst_h {
        return Ok((rgba.to_vec(), rgb_over_white));
    }
    let r_rgba = resize_cover_crop_rgba8(
        rgba,
        src_w as usize,
        src_h as usize,
        dst_w as usize,
        dst_h as usize,
        rounding,
    )
    .map_err(|e| strassen::prelude::AuthorError::InvalidOp {
        op: format!("{op}::resize_rgba"),
        detail: e.to_string(),
    })?;
    let r_rgb = resize_cover_crop_rgb8(
        &rgb_over_white,
        src_w as usize,
        src_h as usize,
        dst_w as usize,
        dst_h as usize,
        rounding,
    )
    .map_err(|e| strassen::prelude::AuthorError::InvalidOp {
        op: format!("{op}::resize_rgb"),
        detail: e.to_string(),
    })?;
    Ok((r_rgba, r_rgb))
}

/// Emit `STAGE_ENCODING_PROMPT` when `te_slot` has a mounted native tokenizer, else
/// `STAGE_LOADING_TEXT_ENCODER`, and return whether the native TE is active.
pub fn enter_text_encode_stage(req: &mut strassen::prelude::Request<'_>, te_slot: &str) -> bool {
    let has_native_te = req.tokenizer(te_slot).is_ok();
    req.stage(if has_native_te {
        STAGE_ENCODING_PROMPT
    } else {
        STAGE_LOADING_TEXT_ENCODER
    });
    has_native_te
}

/// Validate a text-encoder hidden tensor has shape `[S, expected_dim]` or `[1, S, expected_dim]`
/// with `S > 0` (and `S <= max_tokens` if set), returning `S`.
pub fn validate_text_hidden_seq(
    hidden: &strassen::prelude::Tensor<'_>,
    expected_dim: usize,
    max_tokens: Option<usize>,
    op: &str,
) -> strassen::prelude::Result<usize> {
    match hidden.shape() {
        &[s, d] | &[1, s, d]
            if d == expected_dim && s > 0 && max_tokens.is_none_or(|m| s <= m) =>
        {
            Ok(s)
        }
        other => Err(strassen::prelude::AuthorError::InvalidShape {
            op: op.to_owned(),
            detail: format!("expected [S>0, {expected_dim}] or [1, S>0, {expected_dim}], got {other:?}"),
        }),
    }
}

/// Upload an [`strassen::prelude::NdRopeTables`] `(cos, sin)` pair onto device in `dtype`.
pub async fn import_rope_pair<'r>(
    req: &mut strassen::prelude::Request<'r>,
    rope: &strassen::prelude::NdRopeTables,
    dtype: DType,
) -> strassen::prelude::Result<(strassen::prelude::Tensor<'r>, strassen::prelude::Tensor<'r>)> {
    let cos = req.import(rope.cos_host_tensor(dtype)?).await?;
    let sin = req.import(rope.sin_host_tensor(dtype)?).await?;
    Ok((cos, sin))
}

/// Concatenate 0, 1, or N optional reference latent tensors along `axis` on device.
pub async fn concat_optional_tensors<'r>(
    req: &mut strassen::prelude::Request<'r>,
    mut tensors: Vec<strassen::prelude::Tensor<'r>>,
    axis: usize,
) -> strassen::prelude::Result<Option<strassen::prelude::Tensor<'r>>> {
    match tensors.len() {
        0 => Ok(None),
        1 => Ok(tensors.pop()),
        _ => Ok(Some(req.compute(&tensors, |ops, ts| ops.concat(&ts, axis)).await?)),
    }
}

/// Convert a decoded `[1, out_channels, H, W]` BF16/F32 [`strassen::prelude::HostTensor`] in
/// `[-1, 1]` into packed RGBA8 bytes.
pub fn decoded_host_tensor_to_rgba8(
    host: &strassen::prelude::HostTensor,
    out_channels: usize,
    width: u32,
    height: u32,
    op: &str,
) -> strassen::prelude::Result<Vec<u8>> {
    let res = if host.desc().dtype == DType::Bf16 {
        planar_bf16_neg1_pos1_to_rgba8(host.bytes(), out_channels, width, height)
    } else {
        let f32s = host.to_f32()?;
        planar_f32_neg1_pos1_to_rgba8(&f32s, out_channels, width, height)
    };
    res.map_err(|e| strassen::prelude::AuthorError::InvalidOp {
        op: op.to_owned(),
        detail: e.to_string(),
    })
}

/// Optionally crop RGBA8 pixels to `(left, top, crop_w, crop_h)` and encode as WebP / RGBA WebP.
pub async fn finish_rgba8_webp_output(
    req: &mut strassen::prelude::Request<'_>,
    rgba_full: Vec<u8>,
    width: u32,
    height: u32,
    crop_box: Option<(u32, u32, u32, u32)>,
    transparent: bool,
) -> strassen::prelude::Result<strassen::prelude::Image> {
    let (rgba, out_w, out_h) = match crop_box {
        Some((l, t, cw, ch)) if cw > 0 && ch > 0 && l + cw <= width && t + ch <= height => {
            let (sw, lu, tu, cwu, chu) =
                (width as usize, l as usize, t as usize, cw as usize, ch as usize);
            let mut out = Vec::with_capacity(cwu * chu * 4);
            for y in tu..(tu + chu) {
                let start = (y * sw + lu) * 4;
                out.extend_from_slice(&rgba_full[start..start + cwu * 4]);
            }
            (out, cw, ch)
        }
        _ => (rgba_full, width, height),
    };
    let enc = if transparent {
        strassen::prelude::ImageEncode::rgba_webp()
    } else {
        strassen::prelude::ImageEncode::webp()
    };
    let host_image = strassen::prelude::HostImage::from_rgba8(out_w, out_h, rgba)?;
    req.image_from_host(host_image, &enc).await
}

// ---- Targeted Unit Tests (Owner Rule #2: Sensitive Contracts Only) ----

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LocalRunHarness;
    use strassen::{Engine, SmArch};

    #[test]
    fn author_request_policy_refuses_unsupported_attention_quant_and_lossy_profiles() {
        let supported = SupportedPolicies::exact_dense_bf16();
        let refused = |r: Result<()>, needle: &str| matches!(r, Err(ModelError::Strassen(strassen::Error::Unsupported(ref m))) if m.contains(needle));
        let mut h = LocalRunHarness::new().with_engine(Engine::cpu(SmArch::Sm89));
        for profile in [InferenceProfile::Exact, InferenceProfile::Quality] {
            h.profile = profile;
            let ctx = h.ctx().unwrap();
            validate_author_request_policy(&ctx, "test-dit", &supported).unwrap();
            let ctx = ctx.with_policies(
                profile,
                Some(AttentionBackend::Auto),
                QuantPolicy::force_bf16(),
            );
            validate_author_request_policy(&ctx, "test-dit", &supported).unwrap();
        }
        for backend in [AttentionBackend::Int8Mma, AttentionBackend::Cudnn] {
            h.profile = InferenceProfile::Quality;
            h.attention_backend = Some(backend);
            assert!(refused(
                validate_author_request_policy(&h.ctx().unwrap(), "test-dit", &supported),
                "attention_backend"
            ));
        }
        h.attention_backend = None;
        for quant in [
            QuantPolicy::force_int8(),
            QuantPolicy::force_fp8(),
            QuantPolicy::auto().with_layer_override("blocks.0.attn.qkv", QuantLane::Int8ConvRot),
        ] {
            let ctx = h
                .ctx()
                .unwrap()
                .with_policies(InferenceProfile::Quality, None, quant);
            assert!(refused(
                validate_author_request_policy(&ctx, "test-dit", &supported),
                "quant_policy"
            ));
        }
        for profile in [InferenceProfile::Fast, InferenceProfile::Aggressive] {
            h.profile = profile;
            assert!(refused(
                validate_author_request_policy(&h.ctx().unwrap(), "test-dit", &supported),
                "profile"
            ));
        }
        let mut dc = LocalRunHarness::new().with_engine(Engine::cpu(SmArch::Sm90));
        dc.profile = InferenceProfile::Fast;
        let dc_ctx = dc.ctx().unwrap();
        validate_author_request_policy(&dc_ctx, "test-dit", &supported).unwrap();
        let strict = SupportedPolicies {
            strict_lossless_profiles_only: true,
            ..supported
        };
        assert!(refused(
            validate_author_request_policy(&dc_ctx, "test-dit", &strict),
            "profile"
        ));
    }

    #[test]
    fn planar_rgb_roundtrip_direct_bf16_and_aspect_resize_boundaries() {
        let mut rgb = Vec::with_capacity(256 * 3);
        for v in 0..=255u8 {
            rgb.extend_from_slice(&[v, 255 - v, v.wrapping_mul(3)]);
        }
        let neg1_pos1 = rgb_bytes_to_planar_f32_neg1_pos1(&rgb, 16, 16).unwrap();
        assert_eq!(
            planar_f32_neg1_pos1_to_rgb8(&neg1_pos1, 16, 16).unwrap(),
            rgb
        );
        let zero_one = rgb_bytes_to_planar_f32_zero_one(&rgb, 16, 16).unwrap();
        assert_eq!(planar_f32_zero_one_to_rgb8(&zero_one, 16, 16).unwrap(), rgb);
        let mut with_nan = neg1_pos1;
        with_nan[7] = f32::NAN;
        assert!(planar_f32_neg1_pos1_to_rgb8(&with_nan, 16, 16).is_err());

        // Direct RGBA -> planar BF16 matches FP32 normalization then BF16 bit-for-bit (`#5301`).
        let rgba = [0u8, 128, 255, 0, 10, 200, 50, 128, 255, 0, 127, 255];
        for dst_ch in [3usize, 4usize] {
            let direct =
                rgb_or_rgba_bytes_to_planar_bf16_neg1_pos1(&rgba, 4, dst_ch, 3, 1).unwrap();
            let expected: Vec<u8> = rgba_bytes_to_planar_f32_neg1_pos1(&rgba, 3, 1, dst_ch)
                .unwrap()
                .into_iter()
                .flat_map(|v| f32_to_bf16_bits(v).to_le_bytes())
                .collect();
            assert_eq!(direct, expected);
        }

        // Aspect-preserving snap & contain-pad boundaries.
        assert_eq!(
            compute_aspect_snapped_size(1500, 2000, 32, 32, 8192, Some(1024 * 1024), None).unwrap(),
            (896, 1184)
        );
        assert_eq!(
            compute_aspect_snapped_size(2048, 1024, 16, 16, 4096, None, Some(1024)).unwrap(),
            (1024, 512)
        );
        assert_eq!(
            compute_aspect_snapped_size(10_000, 10, 16, 64, 1024, None, None).unwrap(),
            (1024, 64)
        );
        assert!(compute_aspect_snapped_size(0, 64, 16, 16, 1024, None, None).is_err());
        let prep = prepare_reference_pixels(
            &[120u8; 24 * 12 * 3],
            3,
            24,
            12,
            &ReferencePrepSpec::new(ReferenceFitMode::ContainPad {
                width: 32,
                height: 32,
                pad_mode: PadMode::Reflect,
            }),
        )
        .unwrap();
        assert_eq!(
            (
                prep.width,
                prep.height,
                prep.pad_crop_box,
                prep.rgba8.is_none()
            ),
            (32, 32, Some((0, 8, 32, 24)), true)
        );
    }

    #[test]
    fn reference_conditioned_noise_helpers_isolate_edits_and_preserve_t2i() {
        let dom = "test-edit.i2i-noise-stream/1:";
        // 0-ref T2I -> stream 0 (bit-identical to NoiseSpec::torch_cpu) and unchanged seed.
        assert_eq!(reference_conditioned_noise_stream(dom, &[]), 0);
        assert_eq!(
            reference_conditioned_torch_cpu_noise(42, dom, &[], [16, 64], DType::F32),
            NoiseSpec::torch_cpu(42, [16, 64], DType::F32)
        );
        assert_eq!(reference_conditioned_seed(42, dom, &[]), 42);

        // 1-ref edit -> non-zero deterministic stream & distinct seed per digest.
        let ref_a = vec!["sha256:aaaa1111".to_owned()];
        let ref_b = vec!["sha256:bbbb2222".to_owned()];
        let s_a1 = reference_conditioned_noise_stream(dom, &ref_a);
        let s_a2 = reference_conditioned_noise_stream(dom, &ref_a);
        let s_b = reference_conditioned_noise_stream(dom, &ref_b);
        assert_ne!(s_a1, 0);
        assert_eq!(s_a1 & 1, 1);
        assert_eq!(s_a1, s_a2);
        assert_ne!(s_a1, s_b);
        assert_eq!(
            reference_conditioned_torch_cpu_noise(42, dom, &ref_a, [16, 64], DType::F32).key,
            NoiseKey::new(42, s_a1, 0)
        );
        let seed_a1 = reference_conditioned_seed(42, dom, &ref_a);
        assert_eq!(seed_a1, reference_conditioned_seed(42, dom, &ref_a));
        assert_ne!(seed_a1, 42);
        assert_ne!(seed_a1, reference_conditioned_seed(42, dom, &ref_b));

        // Reversed reference order -> distinct stream & seed.
        let ab = vec!["sha256:aaaa".to_owned(), "sha256:bbbb".to_owned()];
        let ba = vec!["sha256:bbbb".to_owned(), "sha256:aaaa".to_owned()];
        assert_ne!(
            reference_conditioned_noise_stream(dom, &ab),
            reference_conditioned_noise_stream(dom, &ba)
        );
        assert_ne!(
            reference_conditioned_seed(42, dom, &ab),
            reference_conditioned_seed(42, dom, &ba)
        );

        // `staged_media_digest` prefers pre-populated `ResolvedStagedMedia.sha256` without disk I/O.
        let mut staged = cozy_plugin_spec::StagedInputs::new();
        let mut item = cozy_plugin_spec::ResolvedStagedMedia::from_path(
            "img0",
            cozy_plugin_spec::MediaKind::Image,
            std::path::PathBuf::from("/nonexistent/never-read.png"),
        );
        item.sha256 = Some("ABCD1234".to_owned());
        staged.insert(item);
        let mut media = StagedMedia::from_wire_value("ref", serde_json::json!("img0")).unwrap();
        media
            .resolve("ref", cozy_plugin_spec::MediaKind::Image, &staged)
            .unwrap();
        assert_eq!(crate::media::staged_media_digest(&media), "sha256:abcd1234");
    }
}
