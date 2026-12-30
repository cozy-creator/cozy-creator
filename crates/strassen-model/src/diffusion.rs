//! Shared diffusion `#[entrypoint]` & request-policy helpers (`cr-432`, `cr-455`):
//! request policy refusal (`#5355`), cold/warm text-encoder stage attribution, `#5301` planar
//! pixel conversions, reference-conditioned RNG streams, and `strassen::prelude::Request` helpers.
//!
//! Hardware budgets, residency, graph capture, and OOM recovery belong strictly to the runtime
//! host — never to model-author code (`cr-434` §2/§9).

#![forbid(unsafe_code)]

use strassen::adapter::{
    AttentionBackend, AttentionPolicy, InferenceProfile, ModelWorkload, QuantPolicy,
    QuantPreference,
};
use strassen::diffusion::{
    CompressedRefCoords, SpatialRefPruneConfig, SpatialRefPruneStats, SpatialRgbGuide,
    compress_spatial_ref_tokens_with_rgb_guide,
};
use strassen::{DType, NoiseKey, NoiseSpec, QuantLane, Rng};
use strassen_media::character_picture;
use strassen_media::edit_frame::{
    EditFrame, OutpaintBlendMode, OutpaintFill, build_latent_keep_weights_f32,
    crop_edit_frame_overlap_rgba8, is_pure_outpaint, outpaint_paste_allowed, overlap_patches,
    patch_places, plan_unpadded_overlap_placement, prepare_unpadded_overlap_rgba8,
};
use strassen_media::edit_preserve::{SourceImage, paste_original_rgba8};
use strassen_media::image::{composite_rgba8_over_white, f32_chw_to_rgba_u8};
use strassen_media::kept_size::KeptSize;
use strassen_media::resize::{RoundingMode, resize_cover_crop_rgb8, resize_cover_crop_rgba8};

use crate::ctx::InvocationEnv;
use crate::error::{ModelError, Result};
use crate::geometry::{
    InPlaceEditSnapback, active_primary_edit_frame, prepare_conditioned_edit_frame_rgba_with_fill,
};
use crate::prepare::{ImageDitResolvedLayout, ResolvedImageRef};

pub(crate) const STAGE_LOADING_TEXT_ENCODER: &str = "loading text encoder";
pub(crate) const STAGE_ENCODING_PROMPT: &str = "encoding prompt";
pub const STAGE_DENOISING: &str = "denoising";
pub const STAGE_DECODING: &str = "decoding";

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
            QuantLane::W4A8ConvRot => Self {
                allowed_quant_preferences: &[QuantPreference::ForceW4A8],
                allowed_layer_override_lanes: &[QuantLane::W4A8ConvRot, QuantLane::Int8ConvRot, QuantLane::Bf16],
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

fn is_grafted_adapter_tensor_key(key: &str) -> bool {
    key.contains(".lora_A.")
        || key.contains(".lora_B.")
        || key.contains(".lora_down.")
        || key.contains(".lora_up.")
        || key.contains(".lora_magnitude_vector")
        || key.contains(".dora_scale")
        || key.contains(".lokr_")
        || key == "proj_out.heads"
        || key == crate::PDD_HEADS_KEY
}

/// Detect the dominant native quantization lane of a checkpoint [`tensorfs::format::Component`].
///
/// When `component` is a Cozy composed adapter view (`model_adapters.json`), grafted adapter
/// overlay tensors (LoRA/DoRA/LoKr factors and PDD output heads) are skipped so an `F16` adapter
/// grafted onto a `BF16` base never flips the detected base weight lane to `QuantLane::Fp16`.
pub fn detect_component_quant_lane(component: &tensorfs::format::Component) -> QuantLane {
    let is_composed_view = component
        .assets
        .contains_key(strassen::weights::COMPOSED_ADAPTER_GRAPH_ASSET);
    let (mut has_svdq, mut has_nvfp4, mut has_w4a8, mut has_fp8, mut has_int8, mut has_f16) =
        (false, false, false, false, false, false);
    for t in &component.tensors {
        if is_composed_view && is_grafted_adapter_tensor_key(&t.key) {
            continue;
        }
        match &t.body {
            tensorfs::format::Body::Encoded { .. } => {
                match tensorfs::ExecLayout::validate_canonical(t) {
                    Ok(tensorfs::ExecLayout::SvdqNvfp4) => has_svdq = true,
                    Ok(tensorfs::ExecLayout::Nvfp4) => has_nvfp4 = true,
                    Ok(tensorfs::ExecLayout::W4a8ConvRot) => has_w4a8 = true,
                    Ok(tensorfs::ExecLayout::Fp8Rowwise) => has_fp8 = true,
                    Ok(tensorfs::ExecLayout::Int8ConvRot) => has_int8 = true,
                    _ => {}
                }
            }
            tensorfs::format::Body::Data(_) => match &t.dtype {
                tensorfs::format::Dtype::F8_E4M3 => has_fp8 = true,
                tensorfs::format::Dtype::I8 => has_int8 = true,
                tensorfs::format::Dtype::F16 => has_f16 = true,
                _ => {}
            },
        }
    }
    if has_svdq {
        QuantLane::SvdqNvfp4
    } else if has_nvfp4 {
        QuantLane::Nvfp4
    } else if has_w4a8 {
        QuantLane::W4A8ConvRot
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

/// Resolve the canonical [`AttentionPolicy`] for `ModelWorkload::ImageDit` and `dit_lane`,
/// validating any explicit backend override against `arch` loudly.
pub fn resolve_image_attention_policy_for_lane(
    arch: strassen::SmArch,
    profile: InferenceProfile,
    explicit_backend: Option<AttentionBackend>,
    dit_lane: QuantLane,
) -> strassen::Result<AttentionPolicy> {
    let policy =
        AttentionPolicy::from_table_for_lane(ModelWorkload::ImageDit, profile, arch, dit_lane);
    match explicit_backend {
        Some(backend) => policy.with_validated_backend(backend, arch),
        None => Ok(policy),
    }
}

/// Estimate reference DiT patch token count for `DenoiseGeometry` VRAM planning given the
/// model's spatial pixel patch stride (`patch_pixels`, e.g. `16` or `32`).
pub fn estimate_reference_tokens(
    width: u32,
    height: u32,
    patch_pixels: u32,
    ref_count: u32,
) -> u32 {
    if ref_count == 0 {
        return 0;
    }
    let stride = patch_pixels.max(1);
    let per_ref = (width / stride)
        .max(1)
        .saturating_mul((height / stride).max(1));
    per_ref.saturating_mul(ref_count)
}

/// Returns `true` when `err` indicates a GPU out-of-memory failure eligible for staged VRAM
/// relief or step-down retry.
pub fn is_vram_oom_error(err: &strassen::Error) -> bool {
    match err {
        strassen::Error::OutOfMemory(_) => true,
        strassen::Error::Kernel(msg) => {
            let lower = msg.to_ascii_lowercase();
            lower.contains("out of memory")
                || lower.contains("cuda_error_out_of_memory")
                || lower.contains("vram cap")
                || lower.contains("vram budget")
        }
        _ => false,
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

/// Resolve [`strassen::prelude::DenseAttention`] for the active request, applying any QK-norm
/// outlier layers stored under [`crate::weights::OUTLIER_QK_LAYERS_RESOURCE_KEY`] during mount.
pub fn resolve_dense_attention_with_outliers(
    req: &strassen::prelude::Request<'_>,
) -> strassen::prelude::DenseAttention {
    let base = req.dense_attention();
    match req.host_resource::<Vec<usize>>(crate::weights::OUTLIER_QK_LAYERS_RESOURCE_KEY) {
        Some(layers) => base.with_outlier_layers(layers.iter().copied()),
        None => base,
    }
}

/// Derive a deterministic non-zero RNG stream ID (`| 1`) from ordered reference content digests
/// so rectified-flow reference editing / multi-turn edits at the same `seed` never collide with
/// T2I stream `0` (`self-resonance` fix from `#5418`). Returns `0` when `ref_digests` is empty.
pub(crate) fn reference_conditioned_noise_stream(domain: &str, ref_digests: &[String]) -> u32 {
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

/// Validate `env.attention_backend()`, `env.quant_policy()`, and `env.profile()` against
/// `supported`, loudly refusing any explicit policy the `strassen::author` path cannot honor (`#5355`).
pub fn validate_author_request_policy(
    env: &InvocationEnv<'_>,
    model_name: &str,
    supported: &SupportedPolicies,
) -> Result<()> {
    if let Some(backend) = env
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
    let profile = env.profile();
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
        let arch = env.engine().arch();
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
    validate_quant_policy(env.quant_policy(), model_name, supported)
}

// ---- 2. Aspect Snapping & Planar Conversions ----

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
    Ok(strassen_media::image::rgb_or_rgba_bytes_to_planar_bf16_neg1_pos1(
        pixels,
        src_channels,
        dst_channels,
        width,
        height,
    )?)
}

/// Convert planar `[channels, H, W]` (`channels` in `{3, 4}`) FP32 in `[-1, 1]` to RGBA8.
pub(crate) fn planar_f32_neg1_pos1_to_rgba8(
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
/// conversion via the shared 64 KiB LUT in `strassen-media`.
pub fn planar_bf16_neg1_pos1_to_rgba8(
    raw_bf16: &[u8],
    channels: usize,
    width: u32,
    height: u32,
) -> Result<Vec<u8>> {
    Ok(strassen_media::image::planar_bf16_neg1_pos1_to_rgba8(
        raw_bf16,
        channels,
        width,
        height,
    )?)
}

// ---- 3. InvocationEnv Host Convenience ----

impl InvocationEnv<'_> {
    /// Host-side validation of requested attention, profile, and quantization policies (`#5355`).
    pub fn validate_author_policy(
        &self,
        model_name: &str,
        supported: &SupportedPolicies,
    ) -> Result<()> {
        validate_author_request_policy(self, model_name, supported)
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

/// Pack RGB8 (`src_channels = 3`) or RGBA8 (`src_channels = 4`) pixel bytes into a
/// `[1, dst_channels, H, W]` FP16 NCHW [`strassen::prelude::HostTensor`] normalized to `[-1, 1]`.
pub fn bytes_to_vae_f16_nchw(
    pixels: &[u8],
    src_channels: usize,
    dst_channels: usize,
    w: u32,
    h: u32,
    op: &str,
) -> strassen::prelude::Result<strassen::prelude::HostTensor> {
    let bytes = strassen_media::image::rgb_or_rgba_bytes_to_planar_f16_neg1_pos1(
        pixels,
        src_channels,
        dst_channels,
        w,
        h,
    )
    .map_err(|e| strassen::prelude::AuthorError::InvalidOp {
        op: op.to_owned(),
        detail: e.to_string(),
    })?;
    strassen::prelude::HostTensor::from_raw(
        strassen::prelude::TensorDesc::new(
            vec![1, dst_channels, h as usize, w as usize],
            DType::Fp16,
            strassen::Layout::Nchw,
        ),
        bytes,
    )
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
pub(crate) fn enter_text_encode_stage(req: &mut strassen::prelude::Request<'_>, te_slot: &str) -> bool {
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

/// Run `req.reusable().encode_text(te_slot, spec)` (emitting the text-encode stage first when
/// `enter_stage` is true) and validate `encoded.hidden` against `expected_dim` and `max_tokens`.
pub async fn encode_image_dit_prompt<'r>(
    req: &mut strassen::prelude::Request<'r>, te_slot: &str, spec: &strassen::prelude::TextEncode<'_>,
    expected_dim: usize, max_tokens: Option<usize>, enter_stage: bool, op: &str,
) -> strassen::prelude::Result<(strassen::prelude::Encoded<'r>, usize)> {
    if enter_stage { let _ = enter_text_encode_stage(req, te_slot); }
    let encoded = req.reusable().encode_text(te_slot, spec).await?;
    let seq = validate_text_hidden_seq(&encoded.hidden, expected_dim, max_tokens, op)?;
    Ok((encoded, seq))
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

/// Packed token-sequence rank convention for [`compress_staged_ref_latents`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StagedRefLatentRank {
    /// Unbatched 2D token sequence `[kept_tokens, channels]` (e.g. FLUX.3 Klein).
    Rank2,
    /// Batch-1 3D token sequence `[1, kept_tokens, channels]` (e.g. Qwen-Image 2.1).
    Rank3Batch1,
}

impl StagedRefLatentRank {
    fn shape(self, kept_tokens: usize, channels: usize) -> Vec<usize> {
        match self {
            Self::Rank2 => vec![kept_tokens, channels],
            Self::Rank3Batch1 => vec![1, kept_tokens, channels],
        }
    }
}

/// Optionally apply RGB-guided pre-DiT spatial reference token compression (`cr-612`) and
/// optional first-reference outpaint source cropping (`cr-629`) to already-encoded device
/// reference latents while preserving each tensor's original dtype, model rank convention
/// ([`StagedRefLatentRank::Rank2`] or [`StagedRefLatentRank::Rank3Batch1`]), protected first edit
/// reference (`protect_first_ref`), and lone-reference protection (`ref_tensors.len() == 1`).
#[allow(clippy::too_many_arguments)]
pub async fn compress_staged_ref_latents<'r>(
    req: &mut strassen::prelude::Request<'r>,
    mut ref_tensors: Vec<strassen::prelude::Tensor<'r>>,
    ref_grids: &[(u32, u32)],
    rgb_guides: Option<&[SpatialRgbGuide]>,
    channels: usize,
    rank: StagedRefLatentRank,
    protect_first_ref: bool,
    first_ref_source_rect: Option<(u32, u32, u32, u32)>,
    min_refs: usize,
    prune_cfg: Option<&SpatialRefPruneConfig>,
    op: &str,
) -> strassen::prelude::Result<(
    Vec<strassen::prelude::Tensor<'r>>,
    Option<Vec<CompressedRefCoords>>,
    SpatialRefPruneStats,
)> {
    let mut stats = SpatialRefPruneStats::default();
    if ref_tensors.is_empty() || ref_tensors.len() != ref_grids.len() {
        return Ok((ref_tensors, None, stats));
    }
    let mut coords_per_ref: Vec<CompressedRefCoords> = vec![None; ref_tensors.len()];
    if let Some(rect) = first_ref_source_rect {
        let (grid_rows, grid_cols) = (ref_grids[0].0 as usize, ref_grids[0].1 as usize);
        let (col, row, cols, rows) = (rect.0 as usize, rect.1 as usize, rect.2 as usize, rect.3 as usize);
        ref_tensors[0] = req
            .compute(&ref_tensors[0], |ops, x| {
                let rows_only = ops.slice(ops.reshape(x, [grid_rows, grid_cols, channels])?, 0, row, rows)?;
                ops.reshape(ops.slice(rows_only, 1, col, cols)?, rank.shape(rows * cols, channels))
            })
            .await?;
        coords_per_ref[0] = Some(patch_places(rect));
    }
    let Some(cfg) = prune_cfg else {
        return Ok((ref_tensors, first_ref_source_rect.map(|_| coords_per_ref), stats));
    };
    if ref_tensors.len() < min_refs {
        return Ok((ref_tensors, first_ref_source_rect.map(|_| coords_per_ref), stats));
    }
    if let Some(gs) = rgb_guides
        && gs.len() != ref_tensors.len()
    {
        return Err(strassen::prelude::AuthorError::InvalidOp {
            op: op.to_owned(),
            detail: format!(
                "rgb_guides len ({}) != ref_tensors len ({})",
                gs.len(),
                ref_tensors.len()
            ),
        });
    }
    // A lone reference is mostly the picture to change, whether or not the request says so.
    let protect_first_ref =
        protect_first_ref || ref_tensors.len() == 1 || first_ref_source_rect.is_some();
    for (idx, (ref_t, &(rh, rw))) in ref_tensors.iter_mut().zip(ref_grids.iter()).enumerate() {
        let orig_tokens = (rh as usize).saturating_mul(rw as usize);
        if idx == 0 && protect_first_ref {
            stats.record_uncompressed(coords_per_ref[0].as_ref().map_or(orig_tokens, Vec::len));
            continue;
        }
        let lat_f32 = req.readback(ref_t).await?.to_f32()?;
        let res = compress_spatial_ref_tokens_with_rgb_guide(
            &lat_f32,
            rh as usize,
            rw as usize,
            channels,
            None,
            rgb_guides.map(|gs| &gs[idx]),
            cfg,
        )
        .map_err(|e| strassen::prelude::AuthorError::InvalidOp {
            op: op.to_owned(),
            detail: e.to_string(),
        })?;
        if stats.record_result(&res) {
            let compressed_ht = strassen::prelude::HostTensor::from_f32_as(
                &res.latents_f32,
                rank.shape(res.kept_tokens, channels),
                ref_t.dtype(),
            )?;
            *ref_t = req.import(compressed_ht).await?;
            coords_per_ref[idx] = Some(res.coords_yx);
        }
    }
    let any = coords_per_ref.iter().any(Option::is_some);
    Ok((ref_tensors, any.then_some(coords_per_ref), stats))
}

/// Convert a decoded `[1, out_channels, H, W]` FP16/BF16/F32 [`strassen::prelude::HostTensor`] in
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

/// What becomes of the original in the finished picture of an extension.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OriginalInExtension {
    /// Its pixels go back into their place, and the painted sides get its colour.
    PastedBack,
    /// It was enlarged too much to be pasted ([`outpaint_paste_allowed`]), and the picture only gets its colour. For a model that locks the latents.
    ColourMatched,
    LeftAsPainted,
}

impl OriginalInExtension {
    fn put_back(self, picture: &mut [u8], canvas: &SourceImage, mask: &[u8], model: &str) -> strassen::prelude::Result<()> {
        if self == Self::LeftAsPainted {
            return Ok(());
        }
        paste_original_rgba8(picture, canvas, mask, self == Self::PastedBack).map_err(|e| {
            strassen::prelude::AuthorError::InvalidOp { op: format!("{model}::paste_original"), detail: e.to_string() }
        })
    }
}

/// Post-decode outpaint paste / drift-less in-place edit snapback (`cr-667`) specification for
/// [`finish_image_dit_edit_rgba8`] and [`finish_image_dit_edit_rgb8`].
#[derive(Debug, Clone, Copy)]
pub struct ImageDitEditFinish<'a> {
    pub outpaint_mask: Option<&'a [u8]>,
    pub edit_source: Option<&'a SourceImage>,
    pub original: OriginalInExtension,
    /// Optional post-decode crop box `(left, top, crop_w, crop_h)` applied after outpaint paste
    /// and before in-place edit snapback.
    pub crop_box: Option<(u32, u32, u32, u32)>,
    /// The edited picture's own size, to which the pixels are brought back first.
    pub kept_size: Option<KeptSize>,
    pub snapback: InPlaceEditSnapback<'a>,
}

impl<'a> ImageDitEditFinish<'a> {
    /// Build post-decode edit finish parameters from a standard [`ImageDitResolvedLayout`].
    #[allow(clippy::too_many_arguments)]
    pub fn for_layout(
        layout: &'a ImageDitResolvedLayout,
        outpaint_mask: Option<&'a [u8]>,
        edit_source: Option<&'a SourceImage>,
        total_cond_refs: usize,
        (out_w, out_h): (u32, u32),
        blend: OutpaintBlendMode,
        model_label: &'a str,
    ) -> Self {
        let interior_preserve = !layout.upscale
            && !layout.references.is_empty()
            && is_pure_outpaint(layout.edit_frame, &layout.effective_prompt, total_cond_refs);
        let (outpaint_mask, edit_source, original) = if let (
            true,
            Some(mask),
            Some(canvas),
            Some(frame),
            Some(source),
        ) = (
            interior_preserve,
            outpaint_mask,
            edit_source,
            layout.edit_frame.as_ref(),
            layout.references.first(),
        ) {
            let paste = if source.src_width > 0 && source.src_height > 0 {
                outpaint_paste_allowed(
                    Some(mask),
                    frame,
                    source.src_width,
                    source.src_height,
                    out_w,
                    out_h,
                )
            } else {
                true
            };
            let original = match blend {
                _ if paste => OriginalInExtension::PastedBack,
                OutpaintBlendMode::LatentEarly => OriginalInExtension::ColourMatched,
                _ => OriginalInExtension::LeftAsPainted,
            };
            (Some(mask), Some(canvas), original)
        } else {
            (None, None, OriginalInExtension::LeftAsPainted)
        };
        Self {
            outpaint_mask,
            edit_source,
            original,
            crop_box: layout.single_ref_crop_box,
            kept_size: layout.kept_size,
            snapback: InPlaceEditSnapback {
                has_edit_target: layout.has_edit_target,
                upscale: layout.upscale,
                interior_preserve,
                edit_frame: layout.edit_frame,
                primary_ref_artifact_id: layout.references.first().map(|r| r.artifact_id.as_str()),
                model_label,
            },
        }
    }
}

/// The pixels and their size: the edited picture's own where that's kept, else as they were made.
fn at_kept_size<const CHANNELS: usize>(made: Vec<u8>, size: (u32, u32), finish: &ImageDitEditFinish<'_>) -> strassen::prelude::Result<(Vec<u8>, u32, u32)> {
    let Some(kept) = finish.kept_size else { return Ok((made, size.0, size.1)) };
    let made = kept.bring_back::<CHANNELS>(made).map_err(|why| strassen::prelude::AuthorError::InvalidOp { op: format!("{}::kept_size", finish.snapback.model_label), detail: why.to_string() })?;
    Ok((made, kept.source.0, kept.source.1))
}

/// Apply post-decode Workflow (1) feathered outpaint paste OR `cr-667` drift-less localized
/// in-place edit snapback (plus optional `single_ref_crop_box`) to decoded RGBA8 pixels.
pub async fn finish_image_dit_edit_rgba8(
    req: &mut strassen::prelude::Request<'_>,
    rgba_full: Vec<u8>,
    width: u32,
    height: u32,
    finish: ImageDitEditFinish<'_>,
) -> strassen::prelude::Result<(Vec<u8>, u32, u32)> {
    let (mut rgba_full, width, height) = at_kept_size::<4>(rgba_full, (width, height), &finish)?;
    if let (Some(mask), Some(canvas)) = (finish.outpaint_mask, finish.edit_source) {
        finish.original.put_back(&mut rgba_full, canvas, mask, finish.snapback.model_label)?;
        Ok(crate::geometry::crop_rgba8_box(
            rgba_full,
            width,
            height,
            finish.crop_box,
        ))
    } else {
        let (cropped, cw, ch) =
            crate::geometry::crop_rgba8_box(rgba_full, width, height, finish.crop_box);
        let snapped = crate::geometry::maybe_apply_in_place_edit_snapback_rgba8(
            req,
            cropped,
            cw,
            ch,
            finish.snapback,
        )
        .await?;
        Ok((snapped, cw, ch))
    }
}

/// Apply post-decode Workflow (1) feathered outpaint paste OR `cr-667` drift-less localized
/// in-place edit snapback to decoded RGB8 pixels (for RGB-native decoders such as MiniMax-H3).
pub async fn finish_image_dit_edit_rgb8(
    req: &mut strassen::prelude::Request<'_>,
    rgb_full: Vec<u8>,
    width: u32,
    height: u32,
    finish: ImageDitEditFinish<'_>,
) -> strassen::prelude::Result<(Vec<u8>, u32, u32)> {
    let (rgb_full, width, height) = at_kept_size::<3>(rgb_full, (width, height), &finish)?;
    if let (Some(mask), Some(canvas)) = (finish.outpaint_mask, finish.edit_source) {
        let mut rgba = strassen_media::image::rgb8_to_rgba8(&rgb_full);
        finish.original.put_back(&mut rgba, canvas, mask, finish.snapback.model_label)?;
        Ok((strassen_media::image::rgba8_to_rgb8(&rgba), width, height))
    } else {
        let snapped = crate::geometry::maybe_apply_in_place_edit_snapback_rgb8(
            req,
            rgb_full,
            width,
            height,
            finish.snapback,
        )
        .await?;
        Ok((snapped, width, height))
    }
}

/// Optionally crop RGBA8 pixels to `(left, top, crop_w, crop_h)` and encode as RGBA WebP.
pub async fn finish_rgba8_webp_output(
    req: &mut strassen::prelude::Request<'_>,
    rgba_full: Vec<u8>,
    width: u32,
    height: u32,
    crop_box: Option<(u32, u32, u32, u32)>,
) -> strassen::prelude::Result<strassen::prelude::Image> {
    let (rgba, out_w, out_h) = crate::geometry::crop_rgba8_box(rgba_full, width, height, crop_box);
    let host_image = strassen::prelude::HostImage::from_rgba8(out_w, out_h, rgba)?;
    req.image_from_host(host_image, &strassen::prelude::ImageEncode::webp())
        .await
}

// ---- 6. Rectified-Flow Early-Step Latent Outpaint Compositing (`cl-1463`) ----

/// Default fraction of denoising steps during which [`blend_flow_outpaint_velocity`] softly
/// anchors the known original overlap region before handing final seam refinement to the DiT.
pub(crate) const OUTPAINT_LATENT_CLAMP_FRACTION: f32 = 0.40;

/// Number of initial Euler steps (`1..=num_steps`) that receive latent outpaint clamping.
pub(crate) fn outpaint_early_clamp_steps(num_steps: usize) -> usize {
    if num_steps <= 1 {
        return 0;
    }
    ((num_steps as f32 * OUTPAINT_LATENT_CLAMP_FRACTION).round() as usize)
        .clamp(1, num_steps - 1)
}

/// Attach per-step scalar tables (`op_w_z0`, `op_w_eps0`, `op_inv_dt`, `op_str`) to `sampler`
/// for [`blend_flow_outpaint_velocity`] (`0 B` H2D per step).
///
/// Supports both rectified-flow Euler conventions:
/// - `data_ward == false` (decreasing `sigma: 1 -> 0`, e.g. FLUX.3 Klein):
///   `z_known = (1 - sigma_next) * z0 + sigma_next * eps0`, `dt = sigma_next - sigma < 0`.
/// - `data_ward == true` (increasing `t = 1 - sigma: 0 -> 1`, e.g. MiniMax-H3-Image):
///   `z_known = t_next * z0 + (1 - t_next) * eps0`, `dt = t_next - t > 0`.
pub fn attach_flow_outpaint_tables(
    sampler: strassen::prelude::Sampler,
    steps: &[strassen::prelude::StepInfo],
    data_ward: bool,
) -> strassen::prelude::Result<strassen::prelude::Sampler> {
    let clamp_steps = outpaint_early_clamp_steps(steps.len());
    let mut w_z0_ts = Vec::with_capacity(steps.len());
    let mut w_eps0_ts = Vec::with_capacity(steps.len());
    let mut inv_dt_ts = Vec::with_capacity(steps.len());
    let mut str_ts = Vec::with_capacity(steps.len());
    for (idx, st) in steps.iter().enumerate() {
        let s = st.sigma();
        let sn = st.sigma_next();
        let dt = sn - s;
        let (w_z0, w_eps0) = if data_ward { (sn, 1.0 - sn) } else { (1.0 - sn, sn) };
        let inv_dt = if dt.abs() > 1e-6 { 1.0 / dt } else { 0.0 };
        let strength = if idx < clamp_steps && dt.abs() > 1e-6 { 1.0 } else { 0.0 };
        w_z0_ts.push(strassen::prelude::HostTensor::from_f32(&[w_z0], vec![1, 1])?);
        w_eps0_ts.push(strassen::prelude::HostTensor::from_f32(&[w_eps0], vec![1, 1])?);
        inv_dt_ts.push(strassen::prelude::HostTensor::from_f32(&[inv_dt], vec![1, 1])?);
        str_ts.push(strassen::prelude::HostTensor::from_f32(&[strength], vec![1, 1])?);
    }
    sampler
        .with_tensor_table("op_w_z0", w_z0_ts)?
        .with_tensor_table("op_w_eps0", w_eps0_ts)?
        .with_tensor_table("op_inv_dt", inv_dt_ts)?
        .with_tensor_table("op_str", str_ts)
}

/// Velocity-space equivalent of rectified-flow latent outpaint compositing for `Request::sample`:
/// returns `v_out = v + w * ((z_known - x) / dt - v)` so the Euler update `x + dt * v_out` equals
/// `(1 - w) * (x + dt * v) + w * (w_z0 * z0 + w_eps0 * eps0)` identically in both `sigma`-ward
/// and `t`-ward conventions and commutes linearly with CFG.
#[allow(clippy::too_many_arguments)]
pub(crate) fn blend_flow_outpaint_velocity<'g>(
    ops: &strassen::prelude::Ops<'g>,
    v: strassen::prelude::Value<'g>,
    x_f32: strassen::prelude::Value<'g>,
    z_orig_f32: strassen::prelude::Value<'g>,
    noise_f32: strassen::prelude::Value<'g>,
    keep_weights_f32: strassen::prelude::Value<'g>,
    w_z0_t: strassen::prelude::Value<'g>,
    w_eps0_t: strassen::prelude::Value<'g>,
    inv_dt_t: strassen::prelude::Value<'g>,
    strength_t: strassen::prelude::Value<'g>,
) -> strassen::prelude::Result<strassen::prelude::Value<'g>> {
    let v_f32 = if ops.dtype(v)? == DType::F32 { v } else { ops.cast(v, DType::F32)? };
    let shape = ops.shape(x_f32)?;
    let rows = shape.first().copied().unwrap_or(1);
    let w_z0_full = ops.expand(w_z0_t, &shape)?;
    let w_eps0_full = ops.expand(w_eps0_t, &shape)?;
    let inv_dt_full = ops.expand(inv_dt_t, &shape)?;
    let str_col = ops.expand(strength_t, &[rows, 1])?;
    let eff_w_full = ops.expand(ops.mul(keep_weights_f32, str_col)?, &shape)?;
    let z_known = ops.add(ops.mul(z_orig_f32, w_z0_full)?, ops.mul(noise_f32, w_eps0_full)?)?;
    let v_known = ops.mul(ops.add(z_known, ops.scale(x_f32, -1.0)?)?, inv_dt_full)?;
    ops.add(v_f32, ops.mul(eff_w_full, ops.add(v_known, ops.scale(v_f32, -1.0)?)?)?)
}

/// Pre-uploaded device tensors `(z_orig_f32, noise_f32, keep_weights_f32)` for rectified-flow
/// early-step latent outpaint clamping (`cl-1463`). Implements `strassen::prelude::Bindings`.
pub type FlowOutpaintDevice<'r> = (
    strassen::prelude::Tensor<'r>,
    strassen::prelude::Tensor<'r>,
    strassen::prelude::Tensor<'r>,
);

/// Attach flow-outpaint tables to `sampler` and prepare `(z_orig_f32, noise, keep_weights)` from
/// an on-device reference latent tensor (`[rows * cols, channels]`), casting on device to `F32`.
#[allow(clippy::too_many_arguments)]
pub async fn prepare_flow_outpaint_from_device<'r>(
    req: &mut strassen::prelude::Request<'r>, sampler: strassen::prelude::Sampler,
    ref_latent: &strassen::prelude::Tensor<'r>, noise_f32: &strassen::prelude::Tensor<'r>,
    rows: u32, cols: u32, overlap_tok_rect: (u32, u32, u32, u32), data_ward: bool,
) -> strassen::prelude::Result<(strassen::prelude::Sampler, Option<FlowOutpaintDevice<'r>>)> {
    let tokens = (rows as usize).saturating_mul(cols as usize);
    if ref_latent.shape() != noise_f32.shape() || noise_f32.shape().first().copied() != Some(tokens) {
        return Ok((sampler, None));
    }
    let z0 = if ref_latent.dtype() == DType::F32 { ref_latent.clone() } else { req.compute(ref_latent, |ops, r| ops.cast(r, DType::F32)).await? };
    let kw = req.import(strassen::prelude::HostTensor::from_f32(&build_latent_keep_weights_f32(rows, cols, overlap_tok_rect, 1), vec![tokens, 1])?).await?;
    let steps: Vec<strassen::prelude::StepInfo> = sampler.steps().collect();
    Ok((attach_flow_outpaint_tables(sampler, &steps, data_ward)?, Some((z0, noise_f32.clone(), kw))))
}

/// Attach flow-outpaint tables to `sampler` and upload `(z_orig, noise, keep_weights)` from host `f32`.
#[allow(clippy::too_many_arguments)]
pub async fn prepare_flow_outpaint_from_host<'r>(
    req: &mut strassen::prelude::Request<'r>, sampler: strassen::prelude::Sampler,
    z_orig_f32: &[f32], noise_f32: &strassen::prelude::Tensor<'r>, keep_weights_f32: &[f32],
    tokens: usize, channels: usize, data_ward: bool,
) -> strassen::prelude::Result<(strassen::prelude::Sampler, Option<FlowOutpaintDevice<'r>>)> {
    if z_orig_f32.len() != tokens.saturating_mul(channels) || keep_weights_f32.len() != tokens {
        return Ok((sampler, None));
    }
    let steps: Vec<strassen::prelude::StepInfo> = sampler.steps().collect();
    let sampler = attach_flow_outpaint_tables(sampler, &steps, data_ward)?;
    let z0 = req.import(strassen::prelude::HostTensor::from_f32(z_orig_f32, vec![tokens, channels])?).await?;
    let kw = req.import(strassen::prelude::HostTensor::from_f32(keep_weights_f32, vec![tokens, 1])?).await?;
    Ok((sampler, Some((z0, noise_f32.clone(), kw))))
}

/// Apply [`blend_flow_outpaint_velocity`] inside a `Request::sample` closure when `blend` is `Some`.
pub fn apply_flow_outpaint_velocity<'g>(
    ops: &strassen::prelude::Ops<'g>, v: strassen::prelude::Value<'g>,
    x_f32: strassen::prelude::Value<'g>, st: &strassen::prelude::Step<'g>,
    blend: Option<(strassen::prelude::Value<'g>, strassen::prelude::Value<'g>, strassen::prelude::Value<'g>)>,
) -> strassen::prelude::Result<strassen::prelude::Value<'g>> {
    let Some((z0, eps0, kw)) = blend else { return Ok(v); };
    blend_flow_outpaint_velocity(ops, v, x_f32, z0, eps0, kw, st.tensor("op_w_z0")?, st.tensor("op_w_eps0")?, st.tensor("op_inv_dt")?, st.tensor("op_str")?)
}

/// Apply [`apply_flow_outpaint_velocity`] to both branches of a guided [`strassen::prelude::Preds`].
pub fn apply_flow_outpaint_preds<'g>(
    ops: &strassen::prelude::Ops<'g>, preds: strassen::prelude::Preds<'g>,
    x_f32: strassen::prelude::Value<'g>, st: &strassen::prelude::Step<'g>,
    blend: Option<(strassen::prelude::Value<'g>, strassen::prelude::Value<'g>, strassen::prelude::Value<'g>)>,
) -> strassen::prelude::Result<strassen::prelude::Preds<'g>> {
    let Some(b) = blend else { return Ok(preds); };
    let cond = apply_flow_outpaint_velocity(ops, preds.cond, x_f32, st, Some(b))?;
    let uncond = preds.uncond.map(|u| apply_flow_outpaint_velocity(ops, u, x_f32, st, Some(b))).transpose()?;
    Ok(strassen::prelude::Preds { cond, uncond })
}

// ---- 7. Staged RGBA Image-Reference Prep Helper ----

/// Policy configuring [`prepare_image_reference_rgba`] and [`prepare_staged_image_references`].
#[derive(Debug, Clone, Copy)]
pub struct ImageRefPrepPolicy<'a> {
    pub op_prefix: &'a str,
    pub vae_in_channels: usize,
    pub patch_px: u32,
    pub outpaint_fill: OutpaintFill,
    pub outpaint_blend: OutpaintBlendMode,
    /// Whether an outpaint `edit_frame` may pad reference 0 with synthetic margin fill
    /// (`White` / `EdgeSmear`) and produce outpaint preservation/clamping artifacts (`cr-584`).
    /// Must be `false` on multi-ref edits and prompt-driven interior edits so reference 0 stays
    /// a clean unpadded crop of the source image without white/smeared slabs.
    pub allow_outpaint_padding: bool,
    pub allow_pixel_preserve: bool,
    /// When `true` on Workflow (2) unpadded outpaint (`ef.has_outpaint() && !allow_outpaint_padding`),
    /// crop and resize reference 0 to its exact `patch_px`-aligned 1:1 overlap sub-rectangle inside
    /// `(layout.width, layout.height)` and emit `primary_ref_rope_offset = Some((tok_y, tok_x))`
    /// with ZERO padded margin pixels (`cr-665`).
    pub unpadded_outpaint_placement: bool,
    pub stage_vlm_media: bool,
}

/// Prepared RGBA8 image reference with optional VLM RGB8 buffer and outpaint tracking.
pub struct PreparedImageRefRgba {
    pub rgba: Vec<u8>,
    pub vlm_rgb: Option<Vec<u8>>,
    pub width: u32,
    pub height: u32,
    pub outpaint_mask: Option<Vec<u8>>,
    pub overlap_tok_rect: Option<(u32, u32, u32, u32)>,
    /// Workflow (2) unpadded outpaint RoPE `(row_offset, col_offset)` in target patch tokens.
    pub primary_ref_rope_offset: Option<(u32, u32)>,
    pub edit_source: Option<SourceImage>,
}

/// Prepared staged image references ready for VAE encoding, optional VLM encoding, RGB-guided
/// spatial reference pruning (`cr-612`), and outpaint.
pub struct PreparedImageReferences {
    pub vae_inputs: Vec<strassen::prelude::HostTensor>,
    pub grids: Vec<(u32, u32)>,
    pub rgb_guides: Vec<SpatialRgbGuide>,
    pub vlm_media: Vec<strassen::prelude::Media>,
    pub outpaint_mask: Option<Vec<u8>>,
    pub overlap_tok_rect: Option<(u32, u32, u32, u32)>,
    /// Workflow (2) unpadded outpaint RoPE `(row_offset, col_offset)` for reference 0 (`cr-665`).
    pub primary_ref_rope_offset: Option<(u32, u32)>,
    pub edit_source: Option<SourceImage>,
}

/// Prepare one RGBA8 reference image with active-primary edit framing or `prep_standard`.
#[allow(clippy::too_many_arguments)]
pub fn prepare_image_reference_rgba<FE, FS>(
    rgba: &[u8], src_dims: (u32, u32), idx: usize, layout: &ImageDitResolvedLayout,
    edit_frame: Option<EditFrame>, policy: ImageRefPrepPolicy<'_>,
    cond_dims_for_edit: FE, prep_standard: FS,
) -> strassen::prelude::Result<PreparedImageRefRgba>
where
    FE: FnOnce((u32, u32)) -> strassen::prelude::Result<(u32, u32)>,
    FS: FnOnce(&[u8], (u32, u32)) -> strassen::prelude::Result<(Vec<u8>, Option<Vec<u8>>, u32, u32)>,
{
    let canvas_dims = (layout.width, layout.height);
    if let Some(ef) = active_primary_edit_frame(idx, layout.upscale, layout.has_edit_target, edit_frame, src_dims, canvas_dims) {
        if ef.has_outpaint() && !policy.allow_outpaint_padding {
            if policy.unpadded_outpaint_placement {
                // Workflow (2) Edit + Canvas Expansion (`cr-665`): crop cleanly to the source
                // overlap and scale to its exact `patch_px`-aligned sub-rectangle inside the
                // target canvas with ZERO padded border pixels, ZERO outpaint mask, ZERO latent
                // lock, and exact shifted RoPE `(row_offset, col_offset)`.
                let placement = plan_unpadded_overlap_placement(
                    src_dims.0,
                    src_dims.1,
                    canvas_dims.0,
                    canvas_dims.1,
                    &ef,
                    policy.patch_px,
                )
                .map_err(|detail| strassen::prelude::AuthorError::InvalidOp {
                    op: format!("{}::edit_frame_unpadded_placement", policy.op_prefix),
                    detail,
                })?;
                let vae_rgba =
                    prepare_unpadded_overlap_rgba8(rgba, src_dims.0, src_dims.1, &placement)
                        .map_err(|detail| strassen::prelude::AuthorError::InvalidOp {
                            op: format!("{}::edit_frame_unpadded_overlap", policy.op_prefix),
                            detail,
                        })?;
                let vlm_rgb = policy
                    .stage_vlm_media
                    .then(|| composite_rgba8_over_white(&vae_rgba));
                let (width, height) = placement.dst_dims();
                return Ok(PreparedImageRefRgba {
                    rgba: vae_rgba,
                    vlm_rgb,
                    width,
                    height,
                    outpaint_mask: None,
                    overlap_tok_rect: None,
                    primary_ref_rope_offset: Some(placement.rope_offset_hw()),
                    edit_source: None,
                });
            }
            // Multi-ref or prompt-driven interior edit with an outpaint `edit_frame` (`cr-584`):
            // crop cleanly to the source overlap with ZERO white/smeared margin slabs, ZERO
            // latent clamping, and ZERO pixel paste-back.
            let (ov_rgba, ov_w, ov_h) = crop_edit_frame_overlap_rgba8(rgba, src_dims.0, src_dims.1, &ef)
                .map_err(|detail| strassen::prelude::AuthorError::InvalidOp {
                    op: format!("{}::edit_frame_overlap", policy.op_prefix),
                    detail,
                })?;
            let (vae_rgba, vlm_rgb, width, height) = prep_standard(&ov_rgba, (ov_w, ov_h))?;
            return Ok(PreparedImageRefRgba {
                rgba: vae_rgba,
                vlm_rgb: if policy.stage_vlm_media { vlm_rgb } else { None },
                width,
                height,
                outpaint_mask: None,
                overlap_tok_rect: None,
                primary_ref_rope_offset: None,
                edit_source: None,
            });
        }
        let cond_dims = cond_dims_for_edit(canvas_dims)?;
        let framed = prepare_conditioned_edit_frame_rgba_with_fill(
            rgba, src_dims, canvas_dims, cond_dims, &ef, policy.allow_pixel_preserve, policy.outpaint_fill, policy.op_prefix,
        )?;
        let overlap_tok_rect = (policy.outpaint_blend == OutpaintBlendMode::LatentEarly && framed.outpaint_mask.is_some())
            .then(|| overlap_patches(framed.overlap_rect, policy.patch_px))
            .flatten();
        return Ok(PreparedImageRefRgba {
            rgba: framed.vae_rgba, vlm_rgb: policy.stage_vlm_media.then_some(framed.vlm_rgb),
            width: cond_dims.0, height: cond_dims.1, outpaint_mask: framed.outpaint_mask,
            overlap_tok_rect, primary_ref_rope_offset: None, edit_source: framed.edit_source,
        });
    }
    let (vae_rgba, vlm_rgb, width, height) = prep_standard(rgba, src_dims)?;
    Ok(PreparedImageRefRgba {
        rgba: vae_rgba, vlm_rgb: if policy.stage_vlm_media { vlm_rgb } else { None },
        width, height, outpaint_mask: None, overlap_tok_rect: None, primary_ref_rope_offset: None, edit_source: None,
    })
}

/// Open, edit-frame/prep, and pack all staged image references in `layout` into FP16 NCHW VAE
/// host tensors (plus optional white-composited RGB8 `Media::Image` handles for VLM encoders).
pub async fn prepare_staged_image_references<FE, FS>(
    req: &mut strassen::prelude::Request<'_>, layout: &ImageDitResolvedLayout,
    policy: ImageRefPrepPolicy<'_>, mut cond_dims_for_edit: FE, mut prep_standard: FS,
) -> strassen::prelude::Result<PreparedImageReferences>
where
    FE: FnMut(&ResolvedImageRef, (u32, u32)) -> strassen::prelude::Result<(u32, u32)>,
    FS: FnMut(&[u8], (u32, u32), &ResolvedImageRef) -> strassen::prelude::Result<(Vec<u8>, Option<Vec<u8>>, u32, u32)>,
{
    let edit_frame = layout.edit_frame_parsed(&format!("{}::edit_frame", policy.op_prefix))?;
    let (vae_op, n, p) = (format!("{}::vae_ref", policy.op_prefix), layout.references.len(), policy.patch_px.max(1));
    let (mut vae_inputs, mut grids, mut rgb_guides) = (
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
    );
    let mut vlm_media = Vec::with_capacity(if policy.stage_vlm_media { n } else { 0 });
    let (mut outpaint_mask, mut overlap_tok_rect, mut primary_ref_rope_offset, mut edit_source) =
        (None, None, None, None);

    for (idx, r) in layout.references.iter().enumerate() {
        let img_handle = req.staged_image(&r.artifact_id)?;
        let host_img = req.open_image(&img_handle).await?;
        let (mut rgba, mut dims) = (host_img.to_rgba8()?, (host_img.width(), host_img.height()));
        if let Some(kept) = layout.kept_size.filter(|_| idx == 0) {
            rgba = kept.give(rgba, dims).map_err(|why| strassen::prelude::AuthorError::InvalidOp { op: format!("{}::kept_size", policy.op_prefix), detail: why.to_string() })?;
            dims = kept.given;
        }
        if let Some(body) = &r.body_sheet {
            let body = req.staged_image(&body.artifact_id)?;
            let body = req.open_image(&body).await?;
            (rgba, dims) = character_picture((&rgba, dims), (&body.to_rgba8()?, (body.width(), body.height())))
                .map_err(|e| strassen::prelude::AuthorError::InvalidOp { op: format!("{}::character_picture", policy.op_prefix), detail: e.to_string() })?;
        }
        let prepared = prepare_image_reference_rgba(
            &rgba, dims, idx, layout, edit_frame, policy,
            |canvas_dims| cond_dims_for_edit(r, canvas_dims),
            |buf, dims| prep_standard(buf, dims, r),
        )?;
        if prepared.outpaint_mask.is_some() {
            (outpaint_mask, overlap_tok_rect) = (prepared.outpaint_mask, prepared.overlap_tok_rect);
        }
        if idx == 0 && prepared.primary_ref_rope_offset.is_some() {
            primary_ref_rope_offset = prepared.primary_ref_rope_offset;
        }
        if prepared.edit_source.is_some() { edit_source = prepared.edit_source; }
        if let Some(vlm_rgb) = prepared.vlm_rgb {
            let vlm_img = req.stage_host_image(strassen::prelude::HostImage::from_rgb8(prepared.width, prepared.height, vlm_rgb)?)?;
            vlm_media.push(strassen::prelude::Media::Image(vlm_img));
        }
        let (grid_h, grid_w) = (prepared.height / p, prepared.width / p);
        rgb_guides.push(
            SpatialRgbGuide::from_rgba8_for_vae(
                &prepared.rgba,
                prepared.width as usize,
                prepared.height as usize,
                policy.vae_in_channels,
                grid_h as usize,
                grid_w as usize,
            )
            .map_err(|e| strassen::prelude::AuthorError::InvalidOp {
                op: format!("{}::rgb_guide", policy.op_prefix),
                detail: e.to_string(),
            })?,
        );
        vae_inputs.push(bytes_to_vae_f16_nchw(&prepared.rgba, 4, policy.vae_in_channels, prepared.width, prepared.height, &vae_op)?);
        grids.push((grid_h, grid_w));
    }
    Ok(PreparedImageReferences {
        vae_inputs,
        grids,
        rgb_guides,
        vlm_media,
        outpaint_mask,
        overlap_tok_rect,
        primary_ref_rope_offset,
        edit_source,
    })
}

/// Normalize `-0.0` to `+0.0` and return exact IEEE-754 binary32 bits for map lookup keys.
#[inline]
pub fn canonical_f32_bits(v: f32) -> u32 {
    if v == 0.0 {
        0.0_f32.to_bits()
    } else {
        v.to_bits()
    }
}

/// Read a device [`strassen::prelude::Tensor`] back to host raw BF16 little-endian bytes
/// (converting from FP32/FP16 only when needed), suitable for compact Ulysses rank-0 conditioning
/// broadcast or connector inputs.
pub async fn readback_tensor_bf16_bytes<'r>(
    req: &mut strassen::prelude::Request<'r>,
    tensor: &strassen::prelude::Tensor<'r>,
) -> strassen::prelude::AuthorResult<Vec<u8>> {
    let host = req.readback(tensor).await?;
    if host.dtype() == DType::Bf16 {
        Ok(host.into_bytes())
    } else {
        let f32s = host.to_f32()?;
        Ok(
            strassen::prelude::HostTensor::from_f32_as(&f32s, host.shape().to_vec(), DType::Bf16)?
                .into_bytes(),
        )
    }
}

/// Build [`SpatialRgbGuide`]s from RGB8 `(w, h, pixels)` refs and `(lat_h, lat_w)` grids;
/// `ratio_px = Some(r)` top-left crops when the VAE encoder trimmed border pixels.
pub fn build_rgb8_spatial_guides(
    enabled: bool, refs_rgb: &[(u32, u32, Vec<u8>)], latent_grids: &[(u32, u32)],
    grid_div: u32, ratio_px: Option<usize>, op: &str,
) -> strassen::prelude::Result<Vec<SpatialRgbGuide>> {
    if !enabled { return Ok(Vec::new()); }
    let err = |detail: String| strassen::prelude::AuthorError::InvalidOp { op: op.to_owned(), detail };
    if refs_rgb.len() != latent_grids.len() {
        return Err(err(format!("refs_rgb len ({}) != latent_grids len ({})", refs_rgb.len(), latent_grids.len())));
    }
    let div = grid_div.max(1);
    refs_rgb.iter().zip(latent_grids.iter()).map(|(&(vw, vh, ref rgb), &(lh, lw))| {
        let (w, h, gh, gw) = (vw as usize, vh as usize, (lh / div) as usize, (lw / div) as usize);
        let (used_w, used_h) = ratio_px.map_or((w, h), |r| ((lw as usize) * r, (lh as usize) * r));
        if used_w > w || used_h > h {
            return Err(err(format!("latent pixel span ({used_w}x{used_h}) exceeds resized ref ({vw}x{vh})")));
        }
        let guide = if used_w == w && used_h == h {
            SpatialRgbGuide::from_rgb8(rgb, w, h, gh, gw)
        } else {
            let mut cropped = Vec::with_capacity(used_w * used_h * 3);
            for y in 0..used_h { cropped.extend_from_slice(&rgb[y * w * 3..y * w * 3 + used_w * 3]); }
            SpatialRgbGuide::from_rgb8(&cropped, used_w, used_h, gh, gw)
        };
        guide.map_err(|e| err(e.to_string()))
    }).collect()
}

/// Emit the standard structured `tracing::info!` summary for spatial reference token compression.
pub fn log_spatial_prune_stats(model_name: &str, enabled: bool, stats: &SpatialRefPruneStats, rgb_guided: bool) {
    if !enabled || stats.tokens_before == 0 { return; }
    let kept_ratio = stats.tokens_after as f64 / stats.tokens_before as f64;
    tracing::info!(
        refs_compressed = stats.refs_compressed,
        tokens_before = stats.tokens_before,
        tokens_after = stats.tokens_after,
        kept_ratio = format_args!("{kept_ratio:.4}"),
        full_res = stats.full_res_tokens,
        pooled_2x2 = stats.pooled_2x2_tokens,
        dropped_uniform = stats.dropped_uniform_tokens,
        rgb_guided,
        "{model_name} spatial reference token compression complete"
    );
}

// ---- Targeted Unit Tests (Owner Rule #2: Sensitive Contracts Only) ----

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LocalRunHarness;
    use strassen::diffusion::f32_to_bf16_bits;
    use strassen::{Engine, SmArch};

    /// Above 1.25 an enlarged original isn't pasted back, but the check of the added sides still needs its canvas (cr-637).
    #[test]
    fn an_enlarged_original_keeps_its_canvas_and_only_gives_its_colour_where_latents_are_locked() {
        use OriginalInExtension::{ColourMatched, LeftAsPainted, PastedBack};
        let (width, height) = (128u32, 64u32);
        let layout = |side: u32| ImageDitResolvedLayout {
            effective_prompt: "Extend it.".into(), negative_prompt: String::new(), width, height, rows: 4, cols: 8, steps: 4, guidance_scale: 1.0,
            seed: 1, turbo: true, upscale: false, denoise: 1.0, has_edit_target: true,
            edit_frame: Some(EditFrame::rect(0.0, 0.0, 2.0, 1.0).with_preserve_interior(true)),
            references: vec![crate::prepare::ResolvedImageRef { artifact_id: "a".into(), digest: String::new(), is_edit: true, src_width: side, src_height: side, prep_width: side, prep_height: side, body_sheet: None }],
            init_artifact_id: None, init_digest: None, single_ref_crop_box: None, kept_size: None, total_ref_tokens: 0,
        };
        let mask: Vec<u8> = (0..height * width).map(|i| if i % width < 64 { 0 } else { 255 }).collect();
        let canvas = SourceImage::rgba8(128, 64, [200, 40, 40, 255].repeat(128 * 64)).unwrap();
        for (side, blend, expected) in [
            (64, OutpaintBlendMode::PixelPaste, PastedBack),
            (64, OutpaintBlendMode::LatentEarly, PastedBack),
            (40, OutpaintBlendMode::PixelPaste, LeftAsPainted),
            (40, OutpaintBlendMode::LatentEarly, ColourMatched),
        ] {
            let layout = layout(side);
            let finish = ImageDitEditFinish::for_layout(&layout, Some(&mask), Some(&canvas), 1, (width, height), blend, "m");
            assert_eq!(finish.original, expected, "{side} {blend:?}");
            assert!(finish.outpaint_mask.is_some() && finish.edit_source.is_some(), "{side} {blend:?}");
            let painted = [180, 60, 50, 255].repeat(128 * 64);
            let mut picture = painted.clone();
            finish.original.put_back(&mut picture, &canvas, &mask, "m").unwrap();
            assert_eq!(picture == painted, expected == LeftAsPainted, "{side} {blend:?}");
        }
    }

    #[test]
    fn author_request_policy_refuses_unsupported_attention_quant_and_lossy_profiles() {
        let supported = SupportedPolicies::exact_dense_bf16();
        let refused = |r: Result<()>, needle: &str| matches!(r, Err(ModelError::Strassen(strassen::Error::Unsupported(ref m))) if m.contains(needle));
        let mut h = LocalRunHarness::new().with_engine(Engine::cpu(SmArch::Sm89));
        for profile in [InferenceProfile::Exact, InferenceProfile::Quality] {
            h.profile = profile;
            let env = h.env();
            validate_author_request_policy(&env, "test-dit", &supported).unwrap();
            let env = env.with_policies(
                profile,
                Some(AttentionBackend::Auto),
                QuantPolicy::force_bf16(),
            );
            validate_author_request_policy(&env, "test-dit", &supported).unwrap();
        }
        for backend in [AttentionBackend::Int8Mma, AttentionBackend::Cudnn] {
            h.profile = InferenceProfile::Quality;
            h.attention_backend = Some(backend);
            assert!(refused(
                validate_author_request_policy(&h.env(), "test-dit", &supported),
                "attention_backend"
            ));
        }
        h.attention_backend = None;
        for quant in [
            QuantPolicy::force_int8(),
            QuantPolicy::force_fp8(),
            QuantPolicy::auto().with_layer_override("blocks.0.attn.qkv", QuantLane::Int8ConvRot),
        ] {
            let env = h
                .env()
                .with_policies(InferenceProfile::Quality, None, quant);
            assert!(refused(
                validate_author_request_policy(&env, "test-dit", &supported),
                "quant_policy"
            ));
        }
        for profile in [InferenceProfile::Fast, InferenceProfile::Aggressive] {
            h.profile = profile;
            assert!(refused(
                validate_author_request_policy(&h.env(), "test-dit", &supported),
                "profile"
            ));
        }
        let mut dc = LocalRunHarness::new().with_engine(Engine::cpu(SmArch::Sm90));
        dc.profile = InferenceProfile::Fast;
        let dc_env = dc.env();
        validate_author_request_policy(&dc_env, "test-dit", &supported).unwrap();
        let strict = SupportedPolicies {
            strict_lossless_profiles_only: true,
            ..supported
        };
        assert!(refused(
            validate_author_request_policy(&dc_env, "test-dit", &strict),
            "profile"
        ));
    }

    #[test]
    fn planar_bf16_roundtrip_and_aspect_snap_boundaries() {
        // Direct RGBA -> planar BF16 matches FP32 normalization then BF16 bit-for-bit (`#5301`).
        let rgba = [0u8, 128, 255, 0, 10, 200, 50, 128, 255, 0, 127, 255];
        for dst_ch in [3usize, 4usize] {
            let direct =
                rgb_or_rgba_bytes_to_planar_bf16_neg1_pos1(&rgba, 4, dst_ch, 3, 1).unwrap();
            let expected: Vec<u8> =
                strassen_media::image::rgba8_to_nchw_neg1_1(&rgba, dst_ch, 3, 1)
                    .unwrap()
                    .into_iter()
                    .flat_map(|v| f32_to_bf16_bits(v).to_le_bytes())
                    .collect();
            assert_eq!(direct, expected);
        }
        // 4-channel BF16 decode preserves exact alpha channel (`A = 0, 128, 255`).
        let bf16_4ch = rgb_or_rgba_bytes_to_planar_bf16_neg1_pos1(&rgba, 4, 4, 3, 1).unwrap();
        let dec_4ch = planar_bf16_neg1_pos1_to_rgba8(&bf16_4ch, 4, 3, 1).unwrap();
        assert_eq!([dec_4ch[3], dec_4ch[7], dec_4ch[11]], [0, 128, 255]);
        // Planar BF16 and F32 RGBA8 decoders reject non-finite values.
        let mut with_nan = vec![0.0f32; 3 * 2 * 2];
        with_nan[7] = f32::NAN;
        assert!(planar_f32_neg1_pos1_to_rgba8(&with_nan, 3, 2, 2).is_err());

        // Aspect-preserving snap boundaries.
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
    }

    #[test]
    fn reference_conditioned_noise_helpers_isolate_edits_and_preserve_t2i() {
        use cozy_plugin_spec::StagedMedia;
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
        assert_eq!(crate::staged_media::staged_media_digest(&media), "sha256:abcd1234");
    }

    #[test]
    fn shared_attention_policy_reference_tokens_and_vram_oom_classification() {
        assert_eq!(estimate_reference_tokens(1024, 1024, 32, 0), 0);
        assert_eq!(estimate_reference_tokens(1024, 1024, 32, 1), 1024);
        assert_eq!(estimate_reference_tokens(1024, 1024, 32, 3), 3072);
        assert_eq!(estimate_reference_tokens(1024, 1024, 16, 1), 4096);

        let policy = resolve_image_attention_policy_for_lane(
            SmArch::Sm89,
            InferenceProfile::Exact,
            None,
            QuantLane::Int8ConvRot,
        )
        .unwrap();
        assert!(!policy.backend.is_lossy());

        assert!(is_vram_oom_error(&strassen::Error::OutOfMemory(
            strassen::OutOfMemory::gpu("vmm full")
        )));
        assert!(is_vram_oom_error(&strassen::Error::Kernel(
            "CUDA_ERROR_OUT_OF_MEMORY during decode".into()
        )));
        assert!(is_vram_oom_error(&strassen::Error::Kernel(
            "exceeded VRAM budget".into()
        )));
        assert!(!is_vram_oom_error(&strassen::Error::Config(
            "bad shape".into()
        )));
        assert!(!is_vram_oom_error(&strassen::Error::Cancelled));
    }

    #[test]
    fn flow_outpaint_early_clamp_steps_and_tables_cover_both_conventions() {
        assert_eq!(outpaint_early_clamp_steps(0), 0);
        assert_eq!(outpaint_early_clamp_steps(1), 0);
        assert_eq!(outpaint_early_clamp_steps(4), 2);
        assert_eq!(outpaint_early_clamp_steps(6), 2);
        assert_eq!(outpaint_early_clamp_steps(40), 16);

        let s_dec = strassen::prelude::Sampler::new(
            strassen::prelude::SamplerKind::Euler,
            strassen::prelude::Grid::flow_match_shifted(4, 3.0).unwrap(),
            strassen::prelude::PredictionKind::Velocity,
        )
        .unwrap();
        let steps_dec: Vec<_> = s_dec.steps().collect();
        let _ = attach_flow_outpaint_tables(s_dec, &steps_dec, false).unwrap();

        let s_inc = strassen::prelude::Sampler::new(
            strassen::prelude::SamplerKind::Euler,
            strassen::prelude::Grid::Times { t: vec![0.0, 0.25, 0.5, 0.75, 1.0], increasing: true },
            strassen::prelude::PredictionKind::Velocity,
        )
        .unwrap();
        let steps_inc: Vec<_> = s_inc.steps().collect();
        let _ = attach_flow_outpaint_tables(s_inc, &steps_inc, true).unwrap();

        // Verify `blend_flow_outpaint_velocity` passes strict `cr-402` elementwise shape checks
        // with explicit `ops.expand` from `[1, 1]` scalar tables & `[N, 1]` keep weights to `[N, C]`.
        let descs = [
            ("v", strassen::prelude::TensorDesc::contiguous(vec![64, 128], DType::Bf16)),
            ("x", strassen::prelude::TensorDesc::contiguous(vec![64, 128], DType::F32)),
            ("z0", strassen::prelude::TensorDesc::contiguous(vec![64, 128], DType::F32)),
            ("eps0", strassen::prelude::TensorDesc::contiguous(vec![64, 128], DType::F32)),
            ("kw", strassen::prelude::TensorDesc::contiguous(vec![64, 1], DType::F32)),
            ("w_z0", strassen::prelude::TensorDesc::contiguous(vec![1, 1], DType::F32)),
            ("w_eps0", strassen::prelude::TensorDesc::contiguous(vec![1, 1], DType::F32)),
            ("inv_dt", strassen::prelude::TensorDesc::contiguous(vec![1, 1], DType::F32)),
            ("strength", strassen::prelude::TensorDesc::contiguous(vec![1, 1], DType::F32)),
        ];
        let g = strassen::prelude::Ops::record(
            &descs,
            &strassen::author::ProbeWeightResolver,
            |ops, ins| {
                blend_flow_outpaint_velocity(
                    ops, ins[0], ins[1], ins[2], ins[3], ins[4], ins[5], ins[6], ins[7], ins[8],
                )
            },
        )
        .unwrap();
        assert_eq!(g.outputs.len(), 1);
    }

    #[test]
    fn detect_component_quant_lane_ignores_grafted_f16_lora_on_bf16_base() {
        use std::collections::BTreeMap;
        use tensorfs::format::{Body, Component, Dtype, Location, ObjectRef, Tensor};

        let mk = |key: &str, dtype: Dtype| Tensor {
            key: key.into(),
            dtype,
            shape: vec![4, 4],
            body: Body::Data(Location { chunk: 0, offset: 0, length: 32 }),
        };
        let graph_asset = BTreeMap::from([(
            strassen::weights::COMPOSED_ADAPTER_GRAPH_ASSET.to_owned(),
            ObjectRef::of(b"{}"),
        )]);

        let bf16_base_with_f16_lora = Component {
            name: "transformer".into(),
            tensors: vec![
                mk("img_in.base_layer.weight", Dtype::BF16),
                mk("img_in.lora_A.adapter_0.weight", Dtype::F16),
                mk("img_in.lora_B.adapter_0.weight", Dtype::F16),
                mk("img_in.lora_magnitude_vector.adapter_0.weight", Dtype::F16),
                mk("img_in.lokr_w1.adapter_1.weight", Dtype::F16),
                mk("proj_out.heads", Dtype::F16),
            ],
            assets: graph_asset.clone(),
            ..Component::default()
        };
        assert_eq!(
            detect_component_quant_lane(&bf16_base_with_f16_lora),
            QuantLane::Bf16
        );

        let f16_base_with_bf16_lora = Component {
            name: "transformer".into(),
            tensors: vec![
                mk("img_in.base_layer.weight", Dtype::F16),
                mk("img_in.lora_A.adapter_0.weight", Dtype::BF16),
                mk("img_in.lora_B.adapter_0.weight", Dtype::BF16),
            ],
            assets: graph_asset,
            ..Component::default()
        };
        assert_eq!(
            detect_component_quant_lane(&f16_base_with_bf16_lora),
            QuantLane::Fp16
        );
    }

    #[test]
    fn compress_staged_ref_latents_supports_rank2_and_rank3_with_parity_and_guards() {
        use std::sync::Arc;
        use strassen::author::CheckpointWeightStore;
        use strassen::prelude::HostTensor;

        let store = Arc::new(CheckpointWeightStore::new());
        let mut host = crate::HostAuthorSession::open_cpu(Engine::cpu(SmArch::Sm89), store).unwrap();
        let mut harness = LocalRunHarness::new();
        let mut env = harness.env();

        let ch = 4usize;
        let r1_vals: Vec<f32> = (0..4 * ch).map(|i| (((i * 37 + 11) % 23) as f32 / 11.5) - 1.0).collect();
        let r2_vals: Vec<f32> = (0..36 * ch).map(|i| (((i * 53 + 17) % 29) as f32 / 14.5) - 1.0).collect();
        let r1_rgba = vec![128u8; 16 * 16 * 4];
        let mut r2_rgba = vec![255u8; 48 * 48 * 4];
        for py in 0..48 {
            for px in 0..48 {
                if (16..32).contains(&py) && (16..32).contains(&px) {
                    let off = (py * 48 + px) * 4;
                    let stripe = ((px + py) % 4) < 2;
                    r2_rgba[off..off + 4].copy_from_slice(if stripe {
                        &[210, 120, 80, 255]
                    } else {
                        &[25, 35, 140, 255]
                    });
                }
            }
        }
        let guides = vec![
            SpatialRgbGuide::from_rgba8_for_vae(&r1_rgba, 16, 16, 4, 2, 2).unwrap(),
            SpatialRgbGuide::from_rgba8_for_vae(&r2_rgba, 48, 48, 4, 6, 6).unwrap(),
        ];
        let grids = vec![(2u32, 2u32), (6u32, 6u32)];
        let cfg = SpatialRefPruneConfig::conservative();

        host.run_request(&mut env, 1, move |req| {
            Box::pin(async move {
                // 1. Rank2 (Klein `[tokens, ch]`) vs Rank3Batch1 (Qwen2 `[1, tokens, ch]`):
                //    identical coords, stats, dtype, and bit-exact compressed latent values.
                let r1_2d = req.import(HostTensor::from_f32_as(&r1_vals, [4, ch], DType::Bf16)?).await?;
                let r2_2d = req.import(HostTensor::from_f32_as(&r2_vals, [36, ch], DType::Bf16)?).await?;
                let (out_2d, coords_2d, stats_2d) = compress_staged_ref_latents(
                    req,
                    vec![r1_2d.clone(), r2_2d.clone()],
                    &grids,
                    Some(&guides),
                    ch,
                    StagedRefLatentRank::Rank2,
                    true,
                    None,
                    1,
                    Some(&cfg),
                    "test::rank2",
                )
                .await?;

                let r1_3d = req.import(HostTensor::from_f32_as(&r1_vals, [1, 4, ch], DType::Bf16)?).await?;
                let r2_3d = req.import(HostTensor::from_f32_as(&r2_vals, [1, 36, ch], DType::Bf16)?).await?;
                let (out_3d, coords_3d, stats_3d) = compress_staged_ref_latents(
                    req,
                    vec![r1_3d, r2_3d],
                    &grids,
                    Some(&guides),
                    ch,
                    StagedRefLatentRank::Rank3Batch1,
                    true,
                    None,
                    2,
                    Some(&cfg),
                    "test::rank3",
                )
                .await?;

                assert_eq!(stats_2d, stats_3d);
                assert_eq!(coords_2d, coords_3d);
                assert_eq!(stats_2d.refs_compressed, 1);
                assert_eq!(stats_2d.tokens_before, 40);
                let kept_r2 = coords_2d.as_ref().unwrap()[1].as_ref().unwrap().len();
                assert!(coords_2d.as_ref().unwrap()[0].is_none(), "protected ref0 must stay uncompressed");
                assert_eq!(out_2d[0].shape(), &[4, ch]);
                assert_eq!(out_2d[1].shape(), &[kept_r2, ch]);
                assert_eq!(out_2d[1].dtype(), DType::Bf16);
                assert_eq!(out_3d[0].shape(), &[1, 4, ch]);
                assert_eq!(out_3d[1].shape(), &[1, kept_r2, ch]);
                assert_eq!(out_3d[1].dtype(), DType::Bf16);
                let bytes_2d = req.readback(&out_2d[1]).await?.bytes().to_vec();
                let bytes_3d = req.readback(&out_3d[1]).await?.bytes().to_vec();
                assert_eq!(bytes_2d, bytes_3d, "Rank2 and Rank3Batch1 compressed payloads must be bit-exact");

                // 2. Original F32 dtype is preserved when compressing F32 tensors.
                let r1_f32 = req.import(HostTensor::from_f32(&r1_vals, [4, ch])?).await?;
                let r2_f32 = req.import(HostTensor::from_f32(&r2_vals, [36, ch])?).await?;
                let (out_f32, coords_f32, _) = compress_staged_ref_latents(
                    req,
                    vec![r1_f32, r2_f32],
                    &grids,
                    Some(&guides),
                    ch,
                    StagedRefLatentRank::Rank2,
                    true,
                    None,
                    1,
                    Some(&cfg),
                    "test::f32",
                )
                .await?;
                assert!(coords_f32.is_some());
                assert_eq!(out_f32[1].dtype(), DType::F32);

                // 3. Lone-ref protection holds even when `min_refs = 1` and `protect_first_ref = false`.
                let (lone_out, lone_coords, lone_stats) = compress_staged_ref_latents(
                    req,
                    vec![r2_2d.clone()],
                    &grids[1..],
                    Some(&guides[1..]),
                    ch,
                    StagedRefLatentRank::Rank2,
                    false,
                    None,
                    1,
                    Some(&cfg),
                    "test::lone",
                )
                .await?;
                assert!(lone_coords.is_none());
                assert_eq!(lone_stats.refs_compressed, 0);
                assert_eq!(lone_stats.tokens_before, 36);
                assert_eq!(lone_stats.tokens_after, 36);
                assert_eq!(lone_out[0].shape(), &[36, ch]);

                // 4. `min_refs = 2` returns early with zeroed stats on a lone ref.
                let (_, min2_coords, min2_stats) = compress_staged_ref_latents(
                    req,
                    vec![r2_2d.clone()],
                    &grids[1..],
                    Some(&guides[1..]),
                    ch,
                    StagedRefLatentRank::Rank2,
                    false,
                    None,
                    2,
                    Some(&cfg),
                    "test::min2",
                )
                .await?;
                assert!(min2_coords.is_none());
                assert_eq!(min2_stats, SpatialRefPruneStats::default());

                // 5. `prune_cfg = None` is a no-op; mismatched `rgb_guides` fails with caller `op`.
                let (_, none_coords, none_stats) = compress_staged_ref_latents(
                    req,
                    vec![r1_2d.clone(), r2_2d.clone()],
                    &grids,
                    Some(&guides),
                    ch,
                    StagedRefLatentRank::Rank2,
                    false,
                    None,
                    1,
                    None,
                    "test::disabled",
                )
                .await?;
                assert!(none_coords.is_none());
                assert_eq!(none_stats, SpatialRefPruneStats::default());

                let err = compress_staged_ref_latents(
                    req,
                    vec![r1_2d, r2_2d],
                    &grids,
                    Some(&guides[..1]),
                    ch,
                    StagedRefLatentRank::Rank2,
                    false,
                    None,
                    1,
                    Some(&cfg),
                    "test::bad_guides",
                )
                .await
                .unwrap_err();
                assert!(
                    matches!(err, strassen::prelude::AuthorError::InvalidOp { ref op, .. } if op == "test::bad_guides"),
                    "unexpected error: {err:?}"
                );

                // 6. `first_ref_source_rect = Some(...)` with `Rank3Batch1` and
                //    `protect_first_ref = false` crops ref0 to `[1, rows * cols, ch]`, preserves
                //    it uncompressed with exact `patch_places`, and still compresses ref1.
                let src_vals: Vec<f32> = (0..24)
                    .flat_map(|patch| [patch as f32, 1.0, 2.0, 3.0])
                    .collect();
                let src_r0 = req.import(HostTensor::from_f32(&src_vals, [1, 24, ch])?).await?;
                let src_r1 = req.import(HostTensor::from_f32_as(&r2_vals, [1, 36, ch], DType::Bf16)?).await?;
                let wall_4x6 = SpatialRgbGuide::from_rgba8_for_vae(
                    &vec![255u8; 32 * 48 * 4], 48, 32, 4, 4, 6,
                )
                .unwrap();
                let (src_out, src_coords, src_stats) = compress_staged_ref_latents(
                    req,
                    vec![src_r0, src_r1],
                    &[(4, 6), (6, 6)],
                    Some(&[wall_4x6, guides[1].clone()]),
                    ch,
                    StagedRefLatentRank::Rank3Batch1,
                    false,
                    Some((1, 1, 3, 2)),
                    2,
                    Some(&cfg),
                    "test::rank3_source_rect",
                )
                .await?;
                assert_eq!(src_out[0].shape(), &[1, 6, ch]);
                assert_eq!(
                    req.readback(&src_out[0]).await?.to_f32()?,
                    [
                        7.0, 1.0, 2.0, 3.0, 8.0, 1.0, 2.0, 3.0, 9.0, 1.0, 2.0, 3.0,
                        13.0, 1.0, 2.0, 3.0, 14.0, 1.0, 2.0, 3.0, 15.0, 1.0, 2.0, 3.0,
                    ]
                );
                let src_coords = src_coords.expect("source_rect + compressed ref1 must emit coords");
                assert_eq!(
                    src_coords[0].as_deref(),
                    Some(&[(1.0, 1.0), (1.0, 2.0), (1.0, 3.0), (2.0, 1.0), (2.0, 2.0), (2.0, 3.0)][..])
                );
                assert!(src_coords[1].is_some(), "ref1 must still compress alongside cropped ref0");
                assert_eq!(src_stats.refs_compressed, 1);
                assert_eq!(src_stats.tokens_before, 6 + 36);
                Ok(())
            })
        })
        .unwrap();
    }

    #[test]
    fn canonical_f32_bits_and_readback_tensor_bf16_bytes_preserve_values() {
        assert_eq!(canonical_f32_bits(-0.0_f32), 0.0_f32.to_bits());
        assert_eq!(canonical_f32_bits(0.0_f32), 0.0_f32.to_bits());
        assert_ne!(canonical_f32_bits(1.0_f32), canonical_f32_bits(-1.0_f32));
        assert_eq!(canonical_f32_bits(0.75_f32), 0.75_f32.to_bits());

        let mut harness = LocalRunHarness::new();
        let mut host = crate::HostAuthorSession::open_cpu(
            std::sync::Arc::clone(&harness.engine),
            std::sync::Arc::new(strassen::author::CheckpointWeightStore::new()),
        )
        .unwrap();
        let mut env = harness.env();
        let (bf16_direct, bf16_from_f32) = host
            .run_request(&mut env, 1, |req| {
                Box::pin(async move {
                    let vals = [1.5_f32, -2.0, 0.25, 0.0];
                    let t_bf16 = req
                        .import(strassen::prelude::HostTensor::from_f32_as(&vals, [2, 2], DType::Bf16)?)
                        .await?;
                    let t_f32 = req
                        .import(strassen::prelude::HostTensor::from_f32(&vals, [2, 2])?)
                        .await?;
                    let b1 = readback_tensor_bf16_bytes(req, &t_bf16).await?;
                    let b2 = readback_tensor_bf16_bytes(req, &t_f32).await?;
                    Ok((b1, b2))
                })
            })
            .unwrap();
        assert_eq!(bf16_direct, bf16_from_f32);
        assert_eq!(bf16_direct.len(), 8);
    }

    #[test]
    fn build_rgb8_spatial_guides_handles_disabled_exact_cropped_and_invalid_spans() {
        let refs = vec![(20u32, 20u32, vec![128u8; 20 * 20 * 3])];
        assert!(build_rgb8_spatial_guides(false, &refs, &[(4, 4)], 2, Some(4), "t").unwrap().is_empty());
        assert_eq!(build_rgb8_spatial_guides(true, &refs, &[(4, 4)], 2, None, "t").unwrap().len(), 1);
        // Top-left crop when latent span (16x16) < resized ref (20x20).
        assert_eq!(build_rgb8_spatial_guides(true, &refs, &[(4, 4)], 2, Some(4), "t").unwrap().len(), 1);
        // Overflowing latent span (32x32 > 20x20) and length mismatch fail closed.
        assert!(build_rgb8_spatial_guides(true, &refs, &[(4, 4)], 2, Some(8), "t").is_err());
        assert!(build_rgb8_spatial_guides(true, &refs, &[], 2, None, "t").is_err());
    }
}
