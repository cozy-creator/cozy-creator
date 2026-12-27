//! Pure typed `#[entrypoint]` + `req.sample` implementation of Qwen-Image 2.1 (`_/qwen-image-2`):
//! ZERO raw request JSON, ZERO double-parsing, ZERO `resolved_slot_configs` round-trip,
//! and ONE immutable resolved layout shared by admission & execution
//! (`Owner decision 2026-12-22`, `cr-455`, `GEMINI-NEXT-11` §6).

#![forbid(unsafe_code)]

use std::sync::Arc;

use cozy_model_catalog::models::qwen_image_2::{
    GenerateInput, GenerateTurboInput, ImageInput, SPEC as QWEN_IMAGE_2_SPEC, UpscaleInput,
};
use qwen_lm::qwen3_vl;
use serde::{Deserialize, Serialize};
use strassen::Error;
use strassen::adapter::InferenceProfile;
use strassen::author::CheckpointWeightStore;
use strassen::prelude::*;
use strassen_components::vae::{
    QWEN2_VAE_SCALE_FACTOR, QwenImage21VaeConfig, mount_qwen_image_vae_fp16,
    postprocess_decoded_nchw_f32, qwen_image_vae_decode_packed_on_request,
    qwen_image_vae_encode_packed_on_request,
};
use strassen_media::edit_frame::{
    EditFrame, OutpaintBlendMode, OutpaintFill, aspect_ratio_mismatches, is_pure_outpaint,
    outpaint_paste_allowed, settle_pure_outpaint,
};
use strassen_media::edit_preserve::{SourceImage, paste_original_rgba8};
use strassen_media::resize::{RoundingMode, resize_lanczos3_plane_u8};
use strassen_model::diffusion::{
    ImageRefPrepPolicy, STAGE_DECODING, STAGE_DENOISING, StagedRefLatentRank,
    compress_staged_ref_latents, compute_aspect_snapped_size, concat_optional_tensors,
    encode_image_dit_prompt, finish_rgba8_webp_output, import_rope_pair, log_spatial_prune_stats,
    prepare_staged_image_references, reference_conditioned_torch_cpu_noise,
    resize_rgba8_and_white_rgb8, validate_text_hidden_seq,
};
use strassen_model::geometry::validate_megapixels;
use strassen_model::staged_media::take_edit_references;
use strassen_model::prepare::positive_steps;
use strassen_model::{
    BoundaryOverrides, BoundaryWirePolicy, CustomSlotMountFn, EntrypointPrepareHints,
    ImageCanvasSpec, ImageDitGeometryPolicy, ImageDitPlanExtras, ImageDitPrepareSummary,
    ImageDitRequestInput, ImageDitResolvedLayout, InPlaceEditSnapback, ModelError, PDD_SLOT,
    PddPlan, StepCheckpointReader, StepCheckpointWriter, TensorDtypeCheck, TextEncodeRefMedia,
    TextEncodeRequest, TypedEntrypointPackage, TypedPrepareCtx, catalog_edit_frame,
    detect_outlier_qk_norm_layers, image_dit_package, maybe_apply_in_place_edit_snapback_rgba8,
    plan_image_dit_geometry, resolve_prepared_or, vae_slot_mount,
    validate_compressed_ref_grids_and_offset,
};

use crate::model::{
    forward_prefix, forward_prefix_block, forward_prefix_embed, forward_step, forward_step_block,
    forward_step_embed, forward_step_out_and_euler, slice_block_mods,
};
use crate::{
    CompressedRefCoords, QWEN2_DEFAULT_STEPS, QWEN2_FUN_ACC_SIGMAS, QWEN2_IMG_TOKENS_PER_SLOT,
    QWEN2_SIZE_MULTIPLE, Qwen2JointLayout, QwenImage2Config, QwenImage2SchedulerConfig,
    build_joint_layout_with_compressed_refs, build_qwen2_schedule, qwen2_model_timestep,
    timestep_sinusoidal_bf16,
};

pub const QWEN2_MAX_REFERENCES: usize = 10;
pub const QWEN2_UPSCALE_MAX_EXTRA_REFERENCES: usize = QWEN2_MAX_REFERENCES - 1;

const DIT_SLOT: &str = "model";
const VAE_SLOT: &str = "vae";
const TE_SLOT: &str = "text_encoder";
const QWEN2_OUTLIER_QK_LAYERS_RESOURCE_KEY: &str = "qwen_image_2.outlier_qk_layers";

const QWEN2_MAX_PIXELS: u64 = 16 * 1024 * 1024;
const QWEN2_REFERENCE_MIN_PIXELS: u64 = 65_536;
const QWEN2_REFERENCE_TARGET_AREA: f64 = (1024 * 1024) as f64;
const QWEN2_REFERENCE_ALIGN: u32 = 32;
const QWEN2_I2I_NOISE_DOMAIN: &str = "qwen-image-2.i2i-noise-stream/1:";

/// Exact 1:1 overlap-scale dimensions and centered M-RoPE offset placing an unpadded `<image1>`
/// overlap onto its exact target sub-rectangle in `(eff_w, eff_h)` (`cr-664`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen2ShiftedRopePlacement {
    pub prep_width: u32,
    pub prep_height: u32,
    pub ox_lat: i32,
    pub oy_lat: i32,
    pub ov_lat_w: i32,
    pub ov_lat_h: i32,
    pub rope_offset_hw: (i32, i32),
}

impl Qwen2ShiftedRopePlacement {
    /// Recompute `(h_off, w_off)` if the actual encoded latent grid `(ov_lat_h, ov_lat_w)` differs
    /// from the planned grid (clamping origin safely in-bounds).
    pub fn rope_offset_for_grid(
        self,
        ov_lat_h: u32,
        ov_lat_w: u32,
        target_lat_h: u32,
        target_lat_w: u32,
    ) -> (i32, i32) {
        let (ov_h, ov_w) = (ov_lat_h as i32, ov_lat_w as i32);
        let (t_h, t_w) = (target_lat_h as i32, target_lat_w as i32);
        let oy = self.oy_lat.clamp(0, (t_h - ov_h).max(0));
        let ox = self.ox_lat.clamp(0, (t_w - ov_w).max(0));
        (
            qwen2_centered_rope_offset(oy, t_h, ov_h),
            qwen2_centered_rope_offset(ox, t_w, ov_w),
        )
    }
}

/// Centered M-RoPE offset aligning unshifted reference coords `-(ov - ov/2)..(ov/2)` to target
/// coords `origin..origin+ov` inside `-(target - target/2)..(target/2)`.
#[inline]
pub fn qwen2_centered_rope_offset(origin_lat: i32, target_lat: i32, ov_lat: i32) -> i32 {
    origin_lat - (target_lat - target_lat / 2) + (ov_lat - ov_lat / 2)
}

/// Compute exact 1:1 overlap-scale `<image1>` dimensions (aligned to `QWEN2_REFERENCE_ALIGN = 32`
/// so latent dims are even and match `QWEN2_IMG_TOKENS_PER_SLOT = 4`) and shifted centered M-RoPE
/// `(h_off, w_off)` for a Workflow (2) edit + canvas expansion frame (`ef.has_outpaint()`).
pub fn qwen2_shifted_rope_placement(
    ef: EditFrame,
    (src_w, src_h): (u32, u32),
    (eff_w, eff_h): (u32, u32),
    vae_scale: u32,
) -> Qwen2ShiftedRopePlacement {
    let vae_scale = vae_scale.max(1);
    let align = QWEN2_REFERENCE_ALIGN.max(vae_scale.saturating_mul(2));
    let ox0 = ef.x.max(0.0);
    let ox1 = (ef.x + ef.w).min(1.0);
    let oy0 = ef.y.max(0.0);
    let oy1 = (ef.y + ef.h).min(1.0);

    let (fw, fh) = ef.framed_dimensions(src_w, src_h);
    let ar_mismatch = src_w > 0 && src_h > 0 && aspect_ratio_mismatches(fw, fh, eff_w, eff_h);

    let (dst_x0, dst_y0, dst_w, dst_h) = if ar_mismatch {
        // Explicit aspect override differs from `edit_frame`: uniform contain scale prevents
        // stretching `<image1>` while centering extra margins (matching `prepare_edit_frame`).
        let frame_w_px = ef.w * f64::from(src_w);
        let frame_h_px = ef.h * f64::from(src_h);
        let s = (f64::from(eff_w) / frame_w_px).min(f64::from(eff_h) / frame_h_px);
        let lead_x = (f64::from(eff_w) - frame_w_px * s) * 0.5;
        let lead_y = (f64::from(eff_h) - frame_h_px * s) * 0.5;
        (
            lead_x + (ox0 - ef.x) * f64::from(src_w) * s,
            lead_y + (oy0 - ef.y) * f64::from(src_h) * s,
            (ox1 - ox0) * f64::from(src_w) * s,
            (oy1 - oy0) * f64::from(src_h) * s,
        )
    } else {
        (
            ((ox0 - ef.x) / ef.w) * f64::from(eff_w),
            ((oy0 - ef.y) / ef.h) * f64::from(eff_h),
            ((ox1 - ox0) / ef.w) * f64::from(eff_w),
            ((oy1 - oy0) / ef.h) * f64::from(eff_h),
        )
    };

    let snap_align = |v: f64, max_dim: u32| -> u32 {
        let step = f64::from(align);
        let snapped = (v / step).round().max(1.0) as u32 * align;
        snapped.clamp(align.min(max_dim), max_dim)
    };
    let mut prep_w = snap_align(dst_w, eff_w);
    let mut prep_h = snap_align(dst_h, eff_h);

    // Prevent extreme zoom-out overlaps from dropping below Qwen3-VL `smart_resize` `min_pixels`
    // (`65,536`), which would otherwise upscale the VLM image while leaving the VAE grid smaller.
    if u64::from(eff_w) * u64::from(eff_h) >= QWEN2_REFERENCE_MIN_PIXELS
        && u64::from(prep_w) * u64::from(prep_h) < QWEN2_REFERENCE_MIN_PIXELS
    {
        let scale = (QWEN2_REFERENCE_MIN_PIXELS as f64
            / (f64::from(prep_w) * f64::from(prep_h)).max(1.0))
            .sqrt();
        let ceil_align = |v: f64, max_dim: u32| -> u32 {
            let step = f64::from(align);
            ((v / step).ceil().max(1.0) as u32 * align).clamp(align.min(max_dim), max_dim)
        };
        prep_w = ceil_align(f64::from(prep_w) * scale, eff_w);
        prep_h = ceil_align(f64::from(prep_h) * scale, eff_h);
        while u64::from(prep_w) * u64::from(prep_h) < QWEN2_REFERENCE_MIN_PIXELS {
            if prep_w + align <= eff_w && (prep_w <= prep_h || prep_h + align > eff_h) {
                prep_w += align;
            } else if prep_h + align <= eff_h {
                prep_h += align;
            } else {
                break;
            }
        }
    }

    let target_lat_w = (eff_w / vae_scale) as i32;
    let target_lat_h = (eff_h / vae_scale) as i32;
    let ov_lat_w = (prep_w / vae_scale) as i32;
    let ov_lat_h = (prep_h / vae_scale) as i32;

    const EPS: f64 = 1e-6;
    let compute_origin = |dst_start: f64,
                          dst_span: f64,
                          prep_span: u32,
                          open_lo: bool,
                          open_hi: bool,
                          target_lat: i32,
                          ov_lat: i32|
     -> i32 {
        let max_o = (target_lat - ov_lat).max(0);
        if !ar_mismatch && !open_lo && open_hi {
            return 0;
        }
        if !ar_mismatch && open_lo && !open_hi {
            return max_o;
        }
        // Preserve overlap center across 32-px snapping so symmetric expansions always map to
        // exact `(0, 0)` offset and off-center 4-sided expansions stay centered on `dst`.
        let adjusted_start = dst_start + (dst_span - f64::from(prep_span)) * 0.5;
        ((adjusted_start / f64::from(vae_scale)).round() as i32).clamp(0, max_o)
    };

    let ox_lat = compute_origin(
        dst_x0,
        dst_w,
        prep_w,
        ef.x < -EPS,
        ef.x + ef.w > 1.0 + EPS,
        target_lat_w,
        ov_lat_w,
    );
    let oy_lat = compute_origin(
        dst_y0,
        dst_h,
        prep_h,
        ef.y < -EPS,
        ef.y + ef.h > 1.0 + EPS,
        target_lat_h,
        ov_lat_h,
    );

    let h_off = qwen2_centered_rope_offset(oy_lat, target_lat_h, ov_lat_h);
    let w_off = qwen2_centered_rope_offset(ox_lat, target_lat_w, ov_lat_w);
    Qwen2ShiftedRopePlacement {
        prep_width: prep_w,
        prep_height: prep_h,
        ox_lat,
        oy_lat,
        ov_lat_w,
        ov_lat_h,
        rope_offset_hw: (h_off, w_off),
    }
}
/// White beside the source, which the model paints over in all four geometries tried, with the original pasted back (`cl-1463`).
pub const QWEN2_OUTPAINT_FILL: OutpaintFill = OutpaintFill::White;
pub const QWEN2_OUTPAINT_BLEND: OutpaintBlendMode = OutpaintBlendMode::PixelPaste;
const QWEN2_CANVAS: ImageCanvasSpec = ImageCanvasSpec {
    aspect_grid: QWEN2_SIZE_MULTIPLE,
    override_grid: QWEN2_SIZE_MULTIPLE,
    min_side: 64,
    max_side: 8192,
    override_max_side: 4096,
    max_pixels: QWEN2_MAX_PIXELS,
    patch_px: QWEN2_VAE_SCALE_FACTOR,
};

/// Canonical Qwen-Image 2.1 ChatML system prefix dropped from conditioning hidden states.
pub const QWEN_IMAGE_2_SYS_PREFIX: &str =
    "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";

/// Format a prompt + `num_images` ordered reference images into the exact Qwen-Image 2.1 ChatML
/// template (`QWEN_IMAGE_2_SYS_PREFIX` + `<|im_start|>user\n<image1><__media__>...{body}<|im_end|>\n<|im_start|>assistant\n`).
pub fn format_qwen_image_2_prompt(prompt: &str, num_images: usize) -> String {
    let body = if prompt.is_empty() { " " } else { prompt };
    if num_images == 0 {
        if prompt.starts_with(QWEN_IMAGE_2_SYS_PREFIX) {
            return prompt.to_owned();
        }
        return format!(
            "{QWEN_IMAGE_2_SYS_PREFIX}<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n"
        );
    }
    let mut out = String::with_capacity(
        QWEN_IMAGE_2_SYS_PREFIX.len() + num_images * 24 + body.len() + 48,
    );
    out.push_str(QWEN_IMAGE_2_SYS_PREFIX);
    out.push_str("<|im_start|>user\n");
    for pic_idx in 1..=num_images {
        if pic_idx > 1 {
            out.push(' ');
        }
        out.push_str(&format!("<image{pic_idx}><__media__>"));
    }
    out.push_str(body);
    out.push_str("<|im_end|>\n<|im_start|>assistant\n");
    out
}

// ============================================================================
// Public Domain Helpers
// ============================================================================

pub fn default_steps(turbo: bool) -> usize {
    if turbo { QWEN2_FUN_ACC_SIGMAS.len().saturating_sub(1) } else { QWEN2_DEFAULT_STEPS }
}

pub fn estimate_qwen2_text_tokens(prompt: &str) -> u32 {
    (prompt.len().div_ceil(3).saturating_add(64) as u32).clamp(256, 8192)
}

pub fn calculate_qwen2_reference_dimensions(width: u32, height: u32) -> strassen::Result<(u32, u32)> {
    compute_aspect_snapped_size(
        width, height, QWEN2_REFERENCE_ALIGN, QWEN2_REFERENCE_ALIGN, 8192,
        Some(QWEN2_REFERENCE_TARGET_AREA as u64), None,
    )
    .map_err(|e| Error::Config(e.to_string()))
}

pub fn qwen_image_2_text_encode_request(
    prompt: impl Into<String>,
    references: Vec<TextEncodeRefMedia>,
    drop_idx: usize,
    expected_hidden_dim: Option<usize>,
) -> TextEncodeRequest {
    let raw_prompt = prompt.into();
    let num_images = references
        .iter()
        .filter(|r| matches!(r, TextEncodeRefMedia::Image(_)))
        .count();
    let formatted = format_qwen_image_2_prompt(&raw_prompt, num_images);
    let mut req = TextEncodeRequest::new(formatted, 0)
        .with_pre_final_norm(true)
        .with_concat_layers(true)
        .with_hf_hidden_state_index(false)
        .with_chat_template_tokens(false, true)
        .with_drop_prefix(QWEN_IMAGE_2_SYS_PREFIX)
        .with_drop_idx(drop_idx)
        .with_return_image_pad_mask(true)
        .with_references(references);
    if let Some(dim) = expected_hidden_dim {
        req = req.with_expected_hidden_dim(dim);
    }
    req
}

/// Derive Qwen-Image 2.1's initial latent [`NoiseSpec`] matching upstream Diffusers
/// `QwenImage21Pipeline.prepare_latents` channel-major draw order (`[0, 2, 1]`).
///
/// - **Text-to-image (`ref_digests.is_empty()`):** stream `0` (`NoiseKey::new(seed, 0, 0)`),
///   matching `torch.randn((1, 1, C, H, W), seed).view(1, C, H*W).transpose(1, 2)` bit-for-bit.
/// - **Reference editing / multi-ref (`!ref_digests.is_empty()`):** deterministic non-zero stream
///   (`| 1`) hashed from ordered reference content digests via
///   [`reference_conditioned_torch_cpu_noise`], preventing rectified-flow same-noise self-resonance.
pub fn qwen2_latent_noise_spec(
    seed: u64,
    target_len: usize,
    channels: usize,
    ref_digests: &[String],
) -> NoiseSpec {
    reference_conditioned_torch_cpu_noise(
        seed,
        QWEN2_I2I_NOISE_DOMAIN,
        ref_digests,
        [1, target_len, channels],
        DType::F32,
    )
    .with_draw_order([0, 2, 1])
}

// ============================================================================
// Immutable Resolved Request Layout Shared by Admission & Execution
// ============================================================================

pub type Qwen2ResolvedLayout = ImageDitResolvedLayout;

// ============================================================================
// Pure `#[entrypoint]` Functions (`generate`, `generate_turbo`, `image`, `upscale`)
// ============================================================================

#[entrypoint(package = "_/qwen-image-2")]
async fn generate(req: &mut Request<'_>, input: GenerateInput) -> Result<Image> {
    let layout = resolve_qwen2_layout(req, "generate", || qwen2_from_generate(&input))?;
    run_qwen2_entrypoint(req, &layout).await
}

#[entrypoint(package = "_/qwen-image-2")]
async fn generate_turbo(req: &mut Request<'_>, input: GenerateTurboInput) -> Result<Image> {
    let layout = resolve_qwen2_layout(req, "generate_turbo", || qwen2_from_turbo(&input))?;
    run_qwen2_entrypoint(req, &layout).await
}

#[entrypoint(package = "_/qwen-image-2")]
async fn image(req: &mut Request<'_>, input: ImageInput) -> Result<Image> {
    let layout = resolve_qwen2_layout(req, "image", || qwen2_from_image(&input))?;
    run_qwen2_entrypoint(req, &layout).await
}

#[entrypoint(package = "_/qwen-image-2")]
async fn upscale(req: &mut Request<'_>, input: UpscaleInput) -> Result<Image> {
    let layout = resolve_qwen2_layout(req, "upscale", || qwen2_from_upscale(&input))?;
    run_qwen2_entrypoint(req, &layout).await
}

fn resolve_qwen2_layout(
    req: &Request<'_>,
    entrypoint: &str,
    fallback: impl FnOnce() -> ImageDitRequestInput,
) -> Result<Arc<Qwen2ResolvedLayout>> {
    resolve_prepared_or(req, &format!("qwen_image_2::{entrypoint}"), || {
        build_qwen2_layout(entrypoint, fallback(), BoundaryOverrides::default(), false).map(|(l, _)| l)
    })
}

const QWEN2_CHECKPOINT_KIND: &str = "qwen-image-2";

/// Modular prefix 3-tier `strassen::KvCache` and pre-DiT spatial reference compression policy
/// for Qwen-Image 2.1 (`cr-612`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Qwen2PrefixOptPolicy {
    /// Storage precision for the 3-tier `strassen::KvCache` where the card can't hold all of it (`Bf16` for `Exact`,
    /// `Fp8E4m3` default). Where it can, keys and values stay as they are.
    pub kv_storage_dtype: KvStorageDType,
    /// Residency placement policy for `strassen::KvCache` (default `KvResidencyPolicy::Auto`).
    pub kv_policy: KvResidencyPolicy,
    /// Encrypt Tier 2 ephemeral disk spills with AES-256-GCM (`aws-lc-rs`).
    pub kv_encrypt_disk: bool,
    /// Optional pre-DiT Spatial-PCRG + 2×2 centroid pooling applied to multi-reference runs.
    pub spatial_prune: Option<SpatialRefPruneConfig>,
    /// Minimum number of reference images required before engaging `spatial_prune` (default `2`).
    pub spatial_prune_min_refs: usize,
    /// When `true` (default), preserve `<image1>` uncompressed when it is a pixel-aligned edit
    /// target (`has_edit_target || upscale`) while compressing extra character/style references.
    pub protect_edit_target_ref: bool,
}

impl Default for Qwen2PrefixOptPolicy {
    fn default() -> Self {
        Self::for_profile(InferenceProfile::Quality)
    }
}

impl Qwen2PrefixOptPolicy {
    /// Derive the default prefix KV-cache + spatial reference compression policy for an
    /// [`InferenceProfile`]:
    /// - `Exact`: lossless BF16 3-tier `KvCache` (`Auto`), zero spatial reference compression.
    /// - `Quality` (production default): FP8 E4M3FN only where BF16 has no room on the card, zero spatial reference compression.
    /// - `Fast`: FP8 E4M3FN 3-tier `KvCache` + multi-ref `SpatialRefPruneConfig::default()` (`min_refs = 2`, protecting `<image1>`
    ///   on edit/outpaint/upscale).
    /// - `Aggressive`: FP8 E4M3FN 3-tier `KvCache` + multi-ref
    ///   `SpatialRefPruneConfig::aggressive()`.
    pub fn for_profile(profile: InferenceProfile) -> Self {
        Self {
            kv_storage_dtype: if profile == InferenceProfile::Exact {
                KvStorageDType::Bf16
            } else {
                KvStorageDType::Fp8E4m3
            },
            kv_policy: KvResidencyPolicy::Auto,
            kv_encrypt_disk: false,
            spatial_prune: SpatialRefPruneConfig::for_profile(profile),
            spatial_prune_min_refs: 2,
            protect_edit_target_ref: true,
        }
    }
}

/// Reserve exact mounted DiT weight bytes (`req.slot_weight_bytes(DIT_SLOT)`) plus active step
/// activation & KV staging headroom so `KvCacheConfig.vram_budget_bytes` preserves resident DiT
/// weights on 24–32 GiB GPUs (BF16 and INT8/FP8 alike) and streams cleanly via Tier 1
/// (`PinnedHost`) / Tier 2 (`Disk`) under tight 6–12 GiB VRAM caps (`cr-612` / `cr-657`).
fn qwen2_kv_cache_working_bytes(
    dit_weight_bytes: u64,
    cfg: &QwenImage2Config,
    prefix_len: usize,
    target_len: usize,
) -> u64 {
    let d = cfg.hidden_dim();
    let ff = cfg.mlp_hidden_dim();
    let active_rows = prefix_len.max(target_len) as u64;
    let act_bytes = active_rows
        .saturating_mul(d)
        .saturating_mul(8)
        .saturating_add(active_rows.saturating_mul(ff).saturating_mul(4));
    // ~18 B/elem active KV headroom: arena copy (4 B) + BF16 read (4 B) + SDPA concat (4 B) +
    // 2 rotating staging slots (4–6 B).
    let kv_active_bytes = (prefix_len as u64).saturating_mul(d).saturating_mul(18);
    let base = dit_weight_bytes
        .saturating_add(act_bytes)
        .saturating_add(kv_active_bytes);
    base.saturating_add(base / 10)
}

enum Qwen2DenoiseOutcome<'r> {
    Completed {
        latent: Tensor<'r>,
        /// Whether each step was one computation.
        whole: bool,
        prefix_ms: f64,
        denoise_ms: f64,
        kv_stats: Option<KvCacheStats>,
    },
    Paused {
        latent: Tensor<'r>,
        whole: bool,
        next_step: usize,
        total_steps: usize,
    },
}

/// Inspect `transformer_blocks.{i}.attn.{norm_q,norm_k}.weight` via
/// [`CheckpointWeightStore::read_f32`] and [`strassen::adapter::has_outlier_key_gain`] to find
/// every block whose Q or K RMSNorm gain carries an outlier channel
/// (`max(|w|) >= KEY_GAIN_CREST * rms(w)`), always including block `0`.
///
/// On `Qwen/Qwen-Image-2.1`, block 19 (`norm_q[73] = 6.469`, `norm_k[73] = 6.438`, `3.54× RMS`)
/// is automatically detected alongside block 0 so default `Int8Mma` attention routes blocks
/// `[0, 19]` to lossless 16-bit exact SDPA while blocks `1..18, 20..31` stay on `Int8Mma`.
pub fn detect_qwen2_outlier_qk_layers(
    store: &CheckpointWeightStore,
    slot: &str,
    num_layers: usize,
) -> Vec<usize> {
    detect_outlier_qk_norm_layers(
        store,
        slot,
        "transformer_blocks",
        num_layers,
        &["norm_q", "norm_k"],
        true,
    )
}

fn resolve_qwen2_attention(req: &Request<'_>) -> DenseAttention {
    let base = req.dense_attention();
    match req.host_resource::<Vec<usize>>(QWEN2_OUTLIER_QK_LAYERS_RESOURCE_KEY) {
        Some(layers) => base.with_outlier_layers(layers.iter().copied()),
        None => base,
    }
}

/// The picture from `latent` on. The pass over prompt and references, and each step, are one computation where the card
/// can hold it with all keys and values. If there's no plan for that, or memory runs out in it, they run block by
/// block, as does a picture that was paused so (`by_block`): its keys and values may be less exact.
#[allow(clippy::too_many_arguments)]
async fn denoise<'r>(
    req: &mut Request<'r>,
    cfg: &QwenImage2Config,
    joint: &Qwen2JointLayout,
    prompt_embeds: &Tensor<'r>,
    ref_latents: Option<&Tensor<'r>>,
    latent: Tensor<'r>,
    sigmas: &[f64],
    sampler: &Sampler,
    start_step: usize,
    pdd_steps: Option<usize>,
    policy: &Qwen2PrefixOptPolicy,
    by_block: bool,
) -> Result<Qwen2DenoiseOutcome<'r>> {
    let refs = ref_latents;
    if !by_block {
        let (start, began) = (latent.clone(), std::time::Instant::now());
        match denoise_whole(req, cfg, joint, prompt_embeds, refs, start, sigmas, sampler, start_step, pdd_steps).await {
            Err(err) if err.lacks_room_on_card() => {
                tracing::info!(tried_ms = began.elapsed().as_millis() as u64, "the picture is made block by block: {err}")
            }
            done => return done,
        }
    }
    denoise_by_block(req, cfg, joint, prompt_embeds, refs, latent, sigmas, sampler, start_step, pdd_steps, policy).await
}

struct Qwen2PddHeadTables {
    weights: Vec<HostTensor>,
    biases: Option<Vec<HostTensor>>,
}

/// Load Fun-Acc per-step PDD output heads (`pdd:pdd_head.{0..n-1}.weight` and optional `.bias`)
/// into F32 `HostTensor`s shaped `[1, out_c, D]` (and `[1, 1, out_c]`) indexed by step, so
/// [`denoise_whole`] and [`denoise_by_block`] bind them as step-invariant graph inputs via
/// [`Sampler::with_tensor_table`] without ever reading `st.index()` (`cr-730`).
fn load_qwen2_pdd_head_tables(
    req: &Request<'_>,
    cfg: &QwenImage2Config,
    sampler: &Sampler,
    pdd_steps: usize,
) -> Result<Qwen2PddHeadTables> {
    let (out_c, d) = (cfg.packed_out_channels() as usize, cfg.hidden_dim() as usize);
    let unique = pdd_steps.max(1);
    let mut unique_ws = Vec::with_capacity(unique);
    for idx in 0..unique {
        let key = format!("pdd_head.{idx}.weight");
        let ht = req.weight_host_tensor(Some(PDD_SLOT), &key)?;
        if ht.shape() != [out_c, d] {
            return Err(AuthorError::WeightShapeMismatch {
                slot: PDD_SLOT.to_owned(),
                key,
                expected: vec![out_c, d],
                actual: ht.shape().to_vec(),
            });
        }
        unique_ws.push(HostTensor::from_f32(&ht.to_f32()?, [1, out_c, d])?);
    }
    let has_bias = (0..unique)
        .any(|idx| req.weight_bytes(Some(PDD_SLOT), &format!("pdd_head.{idx}.bias")).is_some());
    let unique_bs = if has_bias {
        let mut bs = Vec::with_capacity(unique);
        for idx in 0..unique {
            let key = format!("pdd_head.{idx}.bias");
            if req.weight_bytes(Some(PDD_SLOT), &key).is_some() {
                let ht = req.weight_host_tensor(Some(PDD_SLOT), &key)?;
                if ht.shape() != [out_c] {
                    return Err(AuthorError::WeightShapeMismatch {
                        slot: PDD_SLOT.to_owned(),
                        key,
                        expected: vec![out_c],
                        actual: ht.shape().to_vec(),
                    });
                }
                bs.push(HostTensor::from_f32(&ht.to_f32()?, [1, 1, out_c])?);
            } else {
                bs.push(HostTensor::zeros(TensorDesc::contiguous(vec![1, 1, out_c], DType::F32))?);
            }
        }
        Some(bs)
    } else {
        None
    };

    let mut weights = Vec::with_capacity(sampler.num_steps());
    let mut biases = unique_bs.as_ref().map(|_| Vec::with_capacity(sampler.num_steps()));
    for st in sampler.steps() {
        let idx = st.index().min(pdd_steps.saturating_sub(1));
        weights.push(unique_ws[idx].clone());
        if let (Some(dst), Some(src)) = (biases.as_mut(), unique_bs.as_ref()) {
            dst.push(src[idx].clone());
        }
    }
    Ok(Qwen2PddHeadTables { weights, biases })
}

#[allow(clippy::too_many_arguments)]
async fn denoise_whole<'r>(
    req: &mut Request<'r>,
    cfg: &QwenImage2Config,
    joint: &Qwen2JointLayout,
    prompt_embeds: &Tensor<'r>,
    ref_latents: Option<&Tensor<'r>>,
    latent: Tensor<'r>,
    sigmas: &[f64],
    sampler: &Sampler,
    start_step: usize,
    pdd_steps: Option<usize>,
) -> Result<Qwen2DenoiseOutcome<'r>> {
    let t_dim = cfg.timestep_embed_dim as usize;
    let t_sin = |timestep: f32| {
        let bytes = timestep_sinusoidal_bf16(&[timestep], t_dim);
        HostTensor::from_raw(TensorDesc::contiguous(vec![1, t_dim], DType::Bf16), bytes)
    };
    let t_sins = sampler.steps().map(|st| t_sin(step_timestep(sigmas, &st))).collect::<Result<_>>()?;
    let mut sampler = sampler.clone().with_tensor_table("t_sin", t_sins)?;
    let (has_pdd_head, has_pdd_bias) = match pdd_steps {
        Some(n) => {
            let heads = load_qwen2_pdd_head_tables(req, cfg, &sampler, n)?;
            sampler = sampler.with_tensor_table("pdd_head_w", heads.weights)?;
            let has_b = if let Some(bs) = heads.biases {
                sampler = sampler.with_tensor_table("pdd_head_b", bs)?;
                true
            } else {
                false
            };
            (true, has_b)
        }
        None => (false, false),
    };

    let (prefix_len, target_len) = (joint.prefix_len, joint.target_len);
    let (cos_prefix, sin_prefix) = import_rope_pair(req, &joint.rope.slice_tokens(0, prefix_len)?, DType::F32).await?;
    let (cos_target, sin_target) =
        import_rope_pair(req, &joint.rope.slice_tokens(prefix_len, target_len)?, DType::F32).await?;
    let t_zero = req.import(t_sin(0.0)?).await?;

    let t_prefix0 = std::time::Instant::now();
    let made = req
        .compute_many(
            &((prompt_embeds, ref_latents), (&t_zero, &cos_prefix, &sin_prefix)),
            |ops, ((p, refs), (t0, cp, sp))| {
                let segments = &joint.token_metadata.prefix_segments;
                forward_prefix(ops, p, refs, t0, cp, sp, &joint.prefix_runs, segments, cfg)
            },
        )
        .await?;
    let prefix_kv: Vec<_> = made.as_chunks::<2>().0.iter().map(|[k, v]| (k.clone(), v.clone())).collect();
    drop(made);
    let prefix_ms = t_prefix0.elapsed().as_secs_f64() * 1000.0;

    let t_denoise0 = std::time::Instant::now();
    req.stage(STAGE_DENOISING);
    let attention = resolve_qwen2_attention(req);
    let cond = (&cos_target, &sin_target, &prefix_kv);
    let outcome = req
        .sample_resumable(latent, start_step, &sampler, &cond, |ops, x, st, (ct, st_r, kv)| {
            let pdd_head = if has_pdd_head {
                let w = st.tensor("pdd_head_w")?;
                let b = has_pdd_bias.then(|| st.tensor("pdd_head_b")).transpose()?;
                Some((w, b))
            } else {
                None
            };
            forward_step(ops, x, st.tensor("t_sin")?, ct, st_r, &kv, cfg, pdd_head, &attention)
        })
        .await?;
    Ok(match outcome {
        SampleOutcome::Completed(latent) => Qwen2DenoiseOutcome::Completed {
            latent,
            whole: true,
            prefix_ms,
            denoise_ms: t_denoise0.elapsed().as_secs_f64() * 1000.0,
            kv_stats: None,
        },
        SampleOutcome::Paused { state_tensors, next_step, total_steps } => Qwen2DenoiseOutcome::Paused {
            latent: state_tensors.into_iter().next().ok_or_else(|| AuthorError::InvalidOp {
                op: "qwen_image_2::pause".into(),
                detail: "paused sampler returned empty state_tensors".into(),
            })?,
            whole: true,
            next_step,
            total_steps,
        },
    })
}

fn step_timestep(sigmas: &[f64], step: &StepInfo) -> f32 {
    qwen2_model_timestep(sigmas.get(step.index()).copied().unwrap_or_else(|| f64::from(step.sigma())))
}

/// Execute Qwen-Image 2.1 per-block prefix encoding into 3-tier [`strassen::KvCache`] followed by
/// overlapped `prefetch_layer` / `read_layer` FP32 Euler denoising with step-boundary pause/resume.
#[allow(clippy::too_many_arguments)]
async fn denoise_by_block<'r>(
    req: &mut Request<'r>,
    cfg: &QwenImage2Config,
    joint: &Qwen2JointLayout,
    prompt_embeds: &Tensor<'r>,
    ref_latents: Option<&Tensor<'r>>,
    mut cur_latent: Tensor<'r>,
    sigmas: &[f64],
    sampler: &Sampler,
    start_step: usize,
    pdd_steps: Option<usize>,
    policy: &Qwen2PrefixOptPolicy,
) -> Result<Qwen2DenoiseOutcome<'r>> {
    let total_steps = sampler.num_steps();
    if total_steps == 0 {
        return Err(AuthorError::InvalidOp {
            op: "qwen_image_2::denoise".into(),
            detail: "sampler has 0 steps".into(),
        });
    }
    if start_step > total_steps {
        return Err(AuthorError::InvalidOp {
            op: "qwen_image_2::denoise".into(),
            detail: format!("start_step {start_step} exceeds total steps {total_steps}"),
        });
    }
    if start_step == total_steps {
        return Ok(Qwen2DenoiseOutcome::Completed {
            latent: cur_latent,
            whole: false,
            prefix_ms: 0.0,
            denoise_ms: 0.0,
            kv_stats: None,
        });
    }

    let t_dim = cfg.timestep_embed_dim as usize;
    let mem = req.memory_phase(MemoryPhase::PreDenoise {
        rows: joint.prefix_len.max(joint.target_len),
        ffn_dim: cfg.mlp_hidden_dim() as usize,
    });
    let effective_vram = mem.vram_budget_bytes;

    let mut kv_cfg = KvCacheConfig::new(cfg.num_layers)
        .with_storage_dtype(policy.kv_storage_dtype)
        .with_scale_granularity(KvScaleGranularity::PerHead)
        .with_seq_axis(1)
        .with_policy(policy.kv_policy)
        .with_disk_spill(true)
        .with_encrypt_disk(policy.kv_encrypt_disk)
        .with_staging_slots(2);
    if effective_vram > 0 && policy.kv_policy == KvResidencyPolicy::Auto {
        let dit_weight_bytes = req.slot_weight_bytes(DIT_SLOT)?;
        let working_bytes =
            qwen2_kv_cache_working_bytes(dit_weight_bytes, cfg, joint.prefix_len, joint.target_len);
        kv_cfg = kv_cfg.with_vram_budget(effective_vram.saturating_sub(working_bytes));
    }
    let mut kv_cache = req.create_kv_cache(kv_cfg)?;

    let (cos_target, sin_target) = import_rope_pair(
        req,
        &joint.rope.slice_tokens(joint.prefix_len, joint.target_len)?,
        DType::F32,
    )
    .await?;

    // 1. Per-block step-invariant prefix pass streaming `(k_prefix, v_prefix)` into `kv_cache`.
    let t_prefix0 = std::time::Instant::now();
    let has_prefix = joint.prefix_len > 0;
    if has_prefix {
        let (cos_prefix, sin_prefix) =
            import_rope_pair(req, &joint.rope.slice_tokens(0, joint.prefix_len)?, DType::F32)
                .await?;
        let t_zero_sin = req
            .import(HostTensor::from_raw(
                TensorDesc::contiguous(vec![1, t_dim], DType::Bf16),
                timestep_sinusoidal_bf16(&[0.0], t_dim),
            )?)
            .await?;

        let prefix_runs = &joint.prefix_runs;
        let prefix_segments = &joint.token_metadata.prefix_segments;
        let mut embed_outs = req
            .compute_many(
                &((prompt_embeds, ref_latents), &t_zero_sin),
                |ops, ((p, refs), t0)| forward_prefix_embed(ops, p, refs, t0, prefix_runs, cfg),
            )
            .await?;
        let prefix_mods = embed_outs.pop().expect("prefix_mods");
        let mut h_prefix = Some(embed_outs.pop().expect("h_prefix"));
        drop(t_zero_sin);

        for idx in 0..cfg.num_layers {
            req.check_cancelled()?;
            let compute_next_h = idx + 1 < cfg.num_layers;
            let h_in = h_prefix.take().expect("h_prefix");
            let mut outs = req
                .compute_many(
                    &(&h_in, &prefix_mods, &cos_prefix, &sin_prefix),
                    |ops, (h, m, cp, sp)| {
                        forward_prefix_block(
                            ops,
                            idx,
                            h,
                            slice_block_mods(ops, m, cfg)?,
                            cp,
                            sp,
                            prefix_segments,
                            compute_next_h,
                            cfg,
                        )
                    },
                )
                .await?;
            // Free the previous block's full-sequence prefix activation BEFORE quantizing and
            // writing `(k_p, v_p)` into `kv_cache` so VRAM headroom is reclaimed immediately.
            drop(h_in);
            let v_p = outs.pop().expect("v_prefix");
            let k_p = outs.pop().expect("k_prefix");
            if compute_next_h {
                h_prefix = Some(outs.pop().expect("h_next"));
            }
            kv_cache.write_layer(idx, &k_p, &v_p)?;
            drop((k_p, v_p));
        }
        drop((h_prefix, prefix_mods, cos_prefix, sin_prefix));
        req.sync_compute()?;
    }
    let prefix_ms = t_prefix0.elapsed().as_secs_f64() * 1000.0;

    // 2. Per-step FP32 Euler denoising overlapping `prefetch_layer(idx + 1)` with `read_layer(idx)`.
    let t_denoise0 = std::time::Instant::now();
    req.stage(STAGE_DENOISING);
    let attention = resolve_qwen2_attention(req);
    let pdd_tables = pdd_steps
        .map(|n| load_qwen2_pdd_head_tables(req, cfg, sampler, n))
        .transpose()?;

    for (s_idx, st) in sampler.steps().enumerate().skip(start_step) {
        req.check_cancelled()?;
        let t_sin_dev = req
            .import(HostTensor::from_raw(
                TensorDesc::contiguous(vec![1, t_dim], DType::Bf16),
                timestep_sinusoidal_bf16(&[step_timestep(sigmas, &st)], t_dim),
            )?)
            .await?;
        let dt_dev = req
            .import(HostTensor::from_f32(&[st.dt()], [1])?)
            .await?;

        let mut step_outs = req
            .compute_many(&(&cur_latent, &t_sin_dev), |ops, (x, t_sin)| {
                forward_step_embed(ops, x, t_sin, cfg)
            })
            .await?;
        let norm_out_scale = step_outs.pop().expect("norm_out_scale");
        let step_mods = step_outs.pop().expect("step_mods");
        let mut h = step_outs.pop().expect("h0");
        drop(t_sin_dev);

        if has_prefix {
            kv_cache.prefetch_layer(0)?;
        }
        for idx in 0..cfg.num_layers {
            if has_prefix {
                let (k_p, v_p) = kv_cache.read_layer(idx)?;
                if idx + 1 < cfg.num_layers {
                    kv_cache.prefetch_layer(idx + 1)?;
                }
                let next_h = req
                    .compute(
                        &((&h, &step_mods), (&cos_target, &sin_target), (&k_p, &v_p)),
                        |ops, ((x, m), (ct, st_r), (kp, vp))| {
                            forward_step_block(
                                ops,
                                idx,
                                x,
                                slice_block_mods(ops, m, cfg)?,
                                ct,
                                st_r,
                                Some((kp, vp)),
                                cfg,
                                &attention,
                            )
                        },
                    )
                    .await?;
                drop((k_p, v_p));
                h = next_h;
            } else {
                h = req
                    .compute(
                        &((&h, &step_mods), (&cos_target, &sin_target)),
                        |ops, ((x, m), (ct, st_r))| {
                            let mods = slice_block_mods(ops, m, cfg)?;
                            forward_step_block(ops, idx, x, mods, ct, st_r, None, cfg, &attention)
                        },
                    )
                    .await?;
            }
        }

        let pdd_head = match pdd_tables.as_ref() {
            Some(tables) => {
                let w = req.import(tables.weights[s_idx].clone()).await?;
                let b = match tables.biases.as_ref() {
                    Some(bs) => Some(req.import(bs[s_idx].clone()).await?),
                    None => None,
                };
                Some((w, b))
            }
            None => None,
        };
        let next_latent = req
            .compute(
                &((&cur_latent, &h), (&norm_out_scale, &dt_dev), &pdd_head),
                |ops, ((x, h_in), (nos, dt), pdd)| {
                    forward_step_out_and_euler(ops, x, h_in, nos, dt, cfg, pdd)
                },
            )
            .await?;
        drop((h, step_mods, norm_out_scale, dt_dev, pdd_head));
        cur_latent = next_latent;
        req.sync_compute()?;

        req.sampled(s_idx + 1, total_steps, STAGE_DENOISING, true);
        if matches!(req.check_yield_at_step(s_idx, total_steps)?, YieldCheck::YieldNow) {
            drop(kv_cache);
            return Ok(Qwen2DenoiseOutcome::Paused {
                latent: cur_latent,
                whole: false,
                next_step: s_idx + 1,
                total_steps,
            });
        }
        let _ = req.maybe_yield(s_idx, total_steps)?;
    }

    let denoise_ms = t_denoise0.elapsed().as_secs_f64() * 1000.0;
    let kv_stats = kv_cache.stats().ok();
    // Release all Tier 0 VRAM / Tier 1 pinned host RAM / Tier 2 ephemeral disk files immediately
    // BEFORE VAE decode.
    drop(kv_cache);
    Ok(Qwen2DenoiseOutcome::Completed {
        latent: cur_latent,
        whole: false,
        prefix_ms,
        denoise_ms,
        kv_stats,
    })
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Qwen2ResumeMeta {
    seed: u64,
    eff_w: u32,
    eff_h: u32,
    turbo: bool,
    text_seq_len: usize,
    has_padded_tokens: bool,
    ref_grids: Vec<(u32, u32)>,
    #[serde(default)]
    ref_spatial_offsets: Vec<(i32, i32)>,
    #[serde(default)]
    ref_compressed_coords: Option<Vec<CompressedRefCoords>>,
    /// [`denoise`].
    #[serde(default)]
    by_block: bool,
}

struct Qwen2ResumeState {
    next_step: usize,
    meta: Qwen2ResumeMeta,
    latent: HostTensor,
    prompt_embeds: HostTensor,
    ref_latents: Option<HostTensor>,
    image_pad_mask: Option<Vec<bool>>,
    outpaint_mask: Option<Vec<u8>>,
    edit_source: Option<SourceImage>,
}

fn decode_qwen2_resume_checkpoint(
    raw: &[u8],
    layout: &Qwen2ResolvedLayout,
    cfg: &QwenImage2Config,
    eff_w: u32,
    eff_h: u32,
    target_len: usize,
    expected_steps: usize,
) -> Result<Qwen2ResumeState> {
    let op = "qwen_image_2::resume_checkpoint";
    let packed_in_ch = cfg.packed_in_channels() as usize;
    let mut ckpt =
        StepCheckpointReader::<Qwen2ResumeMeta>::open(raw, QWEN2_CHECKPOINT_KIND, expected_steps)?;
    if (ckpt.meta.eff_w, ckpt.meta.eff_h) != (eff_w, eff_h) {
        return Err(AuthorError::InvalidShape {
            op: op.into(),
            detail: format!("checkpoint canvas {}x{} != request canvas {eff_w}x{eff_h}", ckpt.meta.eff_w, ckpt.meta.eff_h),
        });
    }
    if ckpt.meta.turbo != layout.turbo || ckpt.meta.seed != layout.seed {
        return Err(AuthorError::InvalidOp {
            op: op.into(),
            detail: format!("checkpoint turbo/seed ({}, {}) != request ({}, {})", ckpt.meta.turbo, ckpt.meta.seed, layout.turbo, layout.seed),
        });
    }
    if ckpt.meta.ref_spatial_offsets.len() > ckpt.meta.ref_grids.len() {
        return Err(AuthorError::InvalidShape {
            op: op.into(),
            detail: format!(
                "checkpoint ref_spatial_offsets len ({}) > ref_grids len ({})",
                ckpt.meta.ref_spatial_offsets.len(),
                ckpt.meta.ref_grids.len()
            ),
        });
    }
    let total_ref_tokens = validate_compressed_ref_grids_and_offset(
        &ckpt.meta.ref_grids,
        layout.references.len(),
        QWEN2_MAX_REFERENCES,
        1,
        QWEN2_IMG_TOKENS_PER_SLOT,
        ckpt.meta.ref_compressed_coords.as_deref(),
        None,
        (0, 0),
        op,
    )?;
    let text_seq_exp = ckpt.meta.text_seq_len;
    let latent = ckpt.take_host_tensor("latent", &[1, target_len, packed_in_ch], TensorDtypeCheck::Exact(DType::F32))?;
    let (prompt_embeds, prompt_seq) = ckpt.take_seq_host_tensor(
        "prompt_embeds", cfg.context_in_dim as usize, Some(text_seq_exp), None, TensorDtypeCheck::AnyFloat,
    )?;
    let ref_latents = (total_ref_tokens > 0)
        .then(|| ckpt.take_host_tensor("ref_latents", &[1, total_ref_tokens, packed_in_ch], TensorDtypeCheck::AnyFloat))
        .transpose()?;
    let image_pad_mask = ckpt.take_bool_mask("image_pad_mask", prompt_seq)?;
    let (outpaint_mask, edit_source) = ckpt.take_outpaint_artifacts(eff_w, eff_h, !layout.upscale)?;
    let next_step = ckpt.next_step;
    let meta = ckpt.finish()?;
    Ok(Qwen2ResumeState { next_step, meta, latent, prompt_embeds, ref_latents, image_pad_mask, outpaint_mask, edit_source })
}

async fn run_qwen2_entrypoint<'r>(
    req: &mut Request<'r>,
    layout: &Qwen2ResolvedLayout,
) -> Result<Image> {
    let t_req0 = std::time::Instant::now();
    let cfg: QwenImage2Config = req.config(DIT_SLOT)?;
    let vae_cfg: QwenImage21VaeConfig = req.config(VAE_SLOT)?;
    let pdd_plan: Option<PddPlan> = req.config(PDD_SLOT).ok();
    if layout.turbo && pdd_plan.is_none() {
        return Err(AuthorError::InvalidOp {
            op: "qwen_image_2::turbo".into(),
            detail: "Qwen-Image 2.1 `turbo: true` requires a bound Fun-Acc PDD adapter (`turbo_lora`)".into(),
        });
    }

    let vae_scale = vae_cfg.spatial_scale_factor();
    let align = vae_scale.max(QWEN2_SIZE_MULTIPLE.min(vae_scale * 2));
    if !layout.width.is_multiple_of(align) || !layout.height.is_multiple_of(align) {
        return Err(AuthorError::InvalidOp {
            op: "qwen_image_2::canvas".into(),
            detail: format!("Qwen-Image 2.1 dimensions ({}x{}) must be multiples of {align}", layout.width, layout.height),
        });
    }

    let (eff_w, eff_h) = (layout.width, layout.height);
    let (target_lat_h, target_lat_w) = (eff_h / vae_scale, eff_w / vae_scale);
    let target_len = (target_lat_h as usize).saturating_mul(target_lat_w as usize);
    let packed_in_ch = cfg.packed_in_channels() as usize;

    // Precompute deterministic flow schedule (shared by fresh + resume).
    let sigmas_f64 = match pdd_plan.as_ref() {
        Some(plan) => plan.sigmas.clone(),
        None => build_qwen2_schedule(&QwenImage2SchedulerConfig::base_21(), layout.steps.max(1), target_len),
    };
    let sampler = Sampler::new(
        SamplerKind::Euler,
        Grid::sigmas(sigmas_f64.iter().map(|&s| s as f32).collect(), SigmaSpace::Flow)?,
        PredictionKind::Velocity,
    )?;
    let actual_steps = sampler.num_steps().max(1);
    let policy = Qwen2PrefixOptPolicy::for_profile(req.inference_profile());

    // Resume fast path (`cr-497`): when `Invoke.resume_checkpoint` is present, skip Qwen3-VL
    // text encoding and QwenImage21VAE reference encoding completely!
    let (
        start_step,
        has_native_te,
        te_ms,
        prompt_embeds,
        text_seq_len,
        has_padded_tokens,
        image_pad_mask,
        ref_latents,
        ref_grids,
        ref_spatial_offsets,
        ref_compressed_coords,
        by_block,
        spatial_stats,
        outpaint_mask,
        edit_source,
        init_f32,
    ) = if let Some(resume_bytes) = req.resume_checkpoint().map(|b| b.to_vec()) {
        let ckpt = decode_qwen2_resume_checkpoint(
            &resume_bytes,
            layout,
            &cfg,
            eff_w,
            eff_h,
            target_len,
            sampler.num_steps(),
        )?;
        let prompt_embeds = req.import(ckpt.prompt_embeds).await?;
        let text_seq_len = validate_text_hidden_seq(
            &prompt_embeds,
            cfg.context_in_dim as usize,
            None,
            "qwen_image_2::resume_checkpoint",
        )?;
        let ref_latents = match ckpt.ref_latents {
            Some(ht) => Some(req.import(ht).await?),
            None => None,
        };
        let init_f32 = req.import(ckpt.latent).await?;
        (
            ckpt.next_step,
            false,
            0.0_f64,
            prompt_embeds,
            text_seq_len,
            ckpt.meta.has_padded_tokens,
            ckpt.image_pad_mask,
            ref_latents,
            ckpt.meta.ref_grids,
            ckpt.meta.ref_spatial_offsets,
            ckpt.meta.ref_compressed_coords,
            ckpt.meta.by_block,
            SpatialRefPruneStats::default(),
            ckpt.outpaint_mask,
            ckpt.edit_source,
            init_f32,
        )
    } else {
        // 1. Preprocess staged references for VLM + 4-channel RGBA QwenImage21VAE + edit preservation.
        let interior_preserve = !layout.upscale
            && is_pure_outpaint(
                layout.edit_frame,
                &layout.effective_prompt,
                layout.references.len(),
            );
        let prep_refs = prepare_staged_image_references(
            req,
            layout,
            ImageRefPrepPolicy {
                op_prefix: "qwen_image_2",
                vae_in_channels: vae_cfg.in_channels,
                patch_px: vae_scale,
                outpaint_fill: QWEN2_OUTPAINT_FILL,
                outpaint_blend: if interior_preserve {
                    QWEN2_OUTPAINT_BLEND
                } else {
                    OutpaintBlendMode::None
                },
                allow_outpaint_padding: interior_preserve,
                allow_pixel_preserve: interior_preserve,
                unpadded_outpaint_placement: false,
                stage_vlm_media: true,
            },
            |r, _| Ok((r.prep_width, r.prep_height)),
            |rgba, (w, h), r| {
                let (r_rgba, r_rgb) = resize_rgba8_and_white_rgb8(
                    rgba, w, h, r.prep_width, r.prep_height, RoundingMode::TiesToEven, "qwen_image_2",
                )?;
                Ok((r_rgba, Some(r_rgb), r.prep_width, r.prep_height))
            },
        )
        .await?;
        let workflow2_expand = !layout.upscale
            && !interior_preserve
            && layout.edit_frame.is_some_and(|ef| ef.has_outpaint());
        let ref_spatial_offsets = if workflow2_expand
            && let (Some(ef), Some(r0), Some(&(ov_lat_h, ov_lat_w))) = (
                layout.edit_frame,
                layout.references.first(),
                prep_refs.grids.first(),
            )
        {
            let placement = qwen2_shifted_rope_placement(
                ef,
                (r0.src_width, r0.src_height),
                (eff_w, eff_h),
                vae_scale,
            );
            vec![placement.rope_offset_for_grid(ov_lat_h, ov_lat_w, target_lat_h, target_lat_w)]
        } else {
            Vec::new()
        };
        let ref_digests = layout.ref_digests(false, false);

        // 2. Encode prompt (+ ordered reference images) via Qwen3-VL directly on-device (`P3`).
        let has_native_te = req.tokenizer(TE_SLOT).is_ok();
        let t_te0 = std::time::Instant::now();
        let formatted = format_qwen_image_2_prompt(&layout.effective_prompt, prep_refs.vlm_media.len());
        let overflow = if prep_refs.vlm_media.is_empty() { Overflow::Truncate } else { Overflow::Fail };
        let drop_prefix = if has_native_te {
            req.tokenize(TE_SLOT, QWEN_IMAGE_2_SYS_PREFIX, &TokenizeOpts {
                add_special_tokens: false, parse_special: true, max_tokens: None, pad_to: None,
            })?
            .len() as u32
        } else {
            0
        };
        let te_spec = TextEncode::raw(&qwen3_vl::MODEL, &formatted)
            .with_media(&prep_refs.vlm_media)
            .with_taps(Taps::pre_final_norm())
            .with_special(false, true)
            .with_drop_prefix(drop_prefix)
            .with_overflow(overflow);
        let (encoded, text_seq_len) = encode_image_dit_prompt(
            req, TE_SLOT, &te_spec, cfg.context_in_dim as usize, None, true, "qwen_image_2::encode_text",
        )
        .await?;
        let te_ms = t_te0.elapsed().as_secs_f64() * 1000.0;
        req.tap("text.hidden", &encoded.hidden)?;
        let has_padded_tokens = encoded.meta.kinds.iter().any(|&k| k == TokenKind::Pad);

        // 3. Encode optional reference images on device via unified Qwen-Image VAE, with opt-in
        //    pre-DiT spatial reference token compression for multi-ref runs (`cr-612`).
        let mut enc_refs = Vec::with_capacity(prep_refs.vae_inputs.len());
        for ht in &prep_refs.vae_inputs {
            enc_refs.push(qwen_image_vae_encode_packed_on_request(req, VAE_SLOT, ht, &vae_cfg).await?);
        }
        let protect_first = policy.protect_edit_target_ref
            && (layout.has_edit_target
                || layout.edit_frame.is_some()
                || layout.upscale
                || interior_preserve);
        let (enc_refs, ref_compressed_coords, spatial_stats) = compress_staged_ref_latents(
            req,
            enc_refs,
            &prep_refs.grids,
            Some(&prep_refs.rgb_guides),
            packed_in_ch,
            StagedRefLatentRank::Rank3Batch1,
            protect_first,
            None,
            policy.spatial_prune_min_refs,
            policy.spatial_prune.as_ref(),
            "qwen_image_2::spatial_prune",
        )
        .await?;
        log_spatial_prune_stats(
            "Qwen-Image 2.1", policy.spatial_prune.is_some(), &spatial_stats, !prep_refs.rgb_guides.is_empty(),
        );
        let ref_latents = concat_optional_tensors(req, enc_refs, 1).await?;

        let noise_spec = qwen2_latent_noise_spec(
            layout.seed, target_len, packed_in_ch, &ref_digests,
        );
        let init_f32 = req.noise(&noise_spec)?;
        req.tap("init.noise", &init_f32)?;

        (
            0usize,
            has_native_te,
            te_ms,
            encoded.hidden,
            text_seq_len,
            has_padded_tokens,
            encoded.meta.image_pad_mask,
            ref_latents,
            prep_refs.grids,
            ref_spatial_offsets,
            ref_compressed_coords,
            false,
            spatial_stats,
            prep_refs.outpaint_mask,
            prep_refs.edit_source,
            init_f32,
        )
    };

    // 4. Derive 3-axis interleaved M-RoPE (`NdRope`), then the pass over prompt and references into a
    //    `strassen::KvCache` and the FP32 Euler steps.
    let joint = build_joint_layout_with_compressed_refs(
        text_seq_len,
        (target_lat_h, target_lat_w),
        &ref_grids,
        &ref_spatial_offsets,
        ref_compressed_coords.as_deref(),
        image_pad_mask.as_deref(),
        has_padded_tokens,
        cfg.axes_dims_rope,
    )
    .map_err(|e| AuthorError::InvalidOp { op: "qwen_image_2::build_joint_layout".into(), detail: e.to_string() })?;

    let pdd_steps = pdd_plan.as_ref().map(|p| p.steps);
    let (final_latent, whole, prefix_ms, denoise_ms, kv_stats) = match denoise(
        req,
        &cfg,
        &joint,
        &prompt_embeds,
        ref_latents.as_ref(),
        init_f32,
        &sigmas_f64,
        &sampler,
        start_step,
        pdd_steps,
        &policy,
        by_block,
    )
    .await?
    {
        Qwen2DenoiseOutcome::Completed {
            latent,
            whole,
            prefix_ms,
            denoise_ms,
            kv_stats,
        } => (latent, whole, prefix_ms, denoise_ms, kv_stats),
        Qwen2DenoiseOutcome::Paused {
            latent,
            whole,
            next_step,
            total_steps,
        } => {
            let meta = Qwen2ResumeMeta {
                seed: layout.seed,
                eff_w,
                eff_h,
                turbo: layout.turbo,
                text_seq_len,
                has_padded_tokens,
                ref_grids,
                ref_spatial_offsets,
                ref_compressed_coords,
                by_block: !whole,
            };
            let mut w = StepCheckpointWriter::new(QWEN2_CHECKPOINT_KIND, next_step, total_steps, meta);
            w.push_tensor(req, "latent", &latent).await?;
            w.push_tensor(req, "prompt_embeds", &prompt_embeds).await?;
            w.push_opt_tensor(req, "ref_latents", ref_latents.as_ref()).await?;
            w.push_opt_bool_mask("image_pad_mask", image_pad_mask.as_deref())?;
            w.push_outpaint_artifacts(outpaint_mask.as_deref(), edit_source.as_ref())?;
            match w.finish_paused(req)? {}
        }
    };
    req.tap("latent.final", &final_latent)?;
    drop((prompt_embeds, ref_latents));

    // 6. Unified Qwen-Image VAE decode + optional masked edit preservation + WebP encode.
    req.stage(STAGE_DECODING);
    let t_vae0 = std::time::Instant::now();
    let decoded_nchw =
        qwen_image_vae_decode_packed_on_request(req, VAE_SLOT, &final_latent, eff_w, eff_h, &vae_cfg)
            .await?;
    let vae_ms = t_vae0.elapsed().as_secs_f64() * 1000.0;

    let decoded = postprocess_decoded_nchw_f32(
        &decoded_nchw.to_f32()?, vae_cfg.out_channels, eff_h as usize, eff_w as usize,
    )
    .map_err(|e| AuthorError::InvalidOp { op: "qwen_image_2::vae_postprocess".into(), detail: e.to_string() })?;
    let (out_w, out_h) = (decoded.width, decoded.height);
    let mut rgba = decoded.into_rgba8();
    let interior_preserve_post = !layout.upscale
        && is_pure_outpaint(
            layout.edit_frame,
            &layout.effective_prompt,
            layout.references.len(),
        );
    if layout.upscale {
        // The model decodes transparency of its own; an upscale keeps its picture's outline.
        let picture = req.staged_image(&layout.references[0].artifact_id)?;
        let picture = req.open_image(&picture).await?;
        let (width, height) = (picture.width() as usize, picture.height() as usize);
        keep_outline(&mut rgba, (out_w as usize, out_h as usize), &picture.to_rgba8()?, (width, height))?;
    } else if interior_preserve_post {
        if let (Some(mask), Some(canvas), Some(frame), Some(source)) = (
            outpaint_mask.as_deref(),
            edit_source.as_ref(),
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
            paste_original_rgba8(&mut rgba, canvas, mask, paste).map_err(|e| {
                AuthorError::InvalidOp {
                    op: "qwen_image_2::paste_original".into(),
                    detail: e.to_string(),
                }
            })?;
        }
    } else {
        rgba = maybe_apply_in_place_edit_snapback_rgba8(
            req,
            rgba,
            out_w,
            out_h,
            InPlaceEditSnapback {
                has_edit_target: layout.has_edit_target,
                upscale: layout.upscale,
                interior_preserve: interior_preserve_post,
                edit_frame: layout.edit_frame,
                primary_ref_artifact_id: layout.references.first().map(|r| r.artifact_id.as_str()),
                model_label: "qwen-image-2",
            },
        )
        .await?;
    }

    tracing::info!(
        native_te = has_native_te, resumed = start_step > 0, start_step, turbo = layout.turbo,
        steps = actual_steps, refs = layout.references.len(), prefix_len = joint.prefix_len,
        ref0_grid = ?ref_grids.first(),
        ref0_rope_offset = ?ref_spatial_offsets.first(),
        whole_steps = whole,
        kv_storage = ?if whole { KvStorageDType::Bf16 } else { policy.kv_storage_dtype },
        kv_vram_layers = kv_stats.as_ref().map(|s| s.vram_layers),
        kv_host_layers = kv_stats.as_ref().map(|s| s.host_layers),
        kv_disk_layers = kv_stats.as_ref().map(|s| s.disk_layers),
        kv_prefetch_hits = kv_stats.as_ref().map(|s| s.prefetch_hits),
        spatial_refs_compressed = spatial_stats.refs_compressed,
        spatial_tokens_before = spatial_stats.tokens_before,
        spatial_tokens_after = spatial_stats.tokens_after,
        spatial_pooled_2x2 = spatial_stats.pooled_2x2_tokens,
        spatial_dropped_uniform = spatial_stats.dropped_uniform_tokens,
        te_ms = format_args!("{te_ms:.1}"),
        prefix_ms = format_args!("{prefix_ms:.1}"), denoise_ms = format_args!("{denoise_ms:.1}"),
        vae_ms = format_args!("{vae_ms:.1}"),
        total_ms = format_args!("{:.1}", t_req0.elapsed().as_secs_f64() * 1000.0),
        "Qwen-Image 2.1 pure #[entrypoint] stage timings"
    );
    req.set_output_meta("steps", serde_json::json!(actual_steps));
    finish_rgba8_webp_output(req, rgba, out_w, out_h, None).await
}

// ============================================================================
// Pure-Rust Typed Preparation & Declarative `TypedEntrypointPackage` (0 Raw JSON!)
// ============================================================================

fn qwen2_from_generate(i: &GenerateInput) -> ImageDitRequestInput {
    ImageDitRequestInput::for_prompt(i.prompt.clone(), i.aspect_ratio.clone(), Some(i.megapixels), i.seed, false, i.edit_frame.as_ref().map(catalog_edit_frame))
}
fn qwen2_from_turbo(i: &GenerateTurboInput) -> ImageDitRequestInput {
    ImageDitRequestInput::for_prompt(i.prompt.clone(), i.aspect_ratio.clone(), Some(i.megapixels), i.seed, true, i.edit_frame.as_ref().map(catalog_edit_frame))
}
fn qwen2_from_image(i: &ImageInput) -> ImageDitRequestInput {
    ImageDitRequestInput::for_prompt(i.prompt.clone(), i.aspect_ratio.clone(), Some(i.megapixels), i.seed, i.turbo, i.edit_frame.as_ref().map(catalog_edit_frame))
}
/// Gives `rgba` the alpha of `picture`, resized to it.
fn keep_outline(rgba: &mut [u8], (out_w, out_h): (usize, usize), picture: &[u8], (w, h): (usize, usize)) -> Result<()> {
    let alpha: Vec<u8> = picture.as_chunks::<4>().0.iter().map(|px| px[3]).collect();
    let alpha = resize_lanczos3_plane_u8(&alpha, w, h, out_w, out_h, RoundingMode::TiesToEven)
        .map_err(|e| AuthorError::InvalidOp { op: "qwen_image_2::keep_outline".into(), detail: e.to_string() })?;
    for (px, alpha) in rgba.as_chunks_mut::<4>().0.iter_mut().zip(alpha) {
        px[3] = alpha;
    }
    Ok(())
}

/// What `upscale` asks for, after the card of ausboss's Restore LoRA (se-147). The person's words follow it and never replace it:
/// asked for nothing, the model redraws freely and can even make an opaque picture transparent (cr-559).
fn upscale_request(said: &str, has_references: bool) -> String {
    let picture = if has_references { "<image1>" } else { "the picture" };
    let request = format!(
        "Restore {picture} at a higher resolution: remove the blur, noise and JPEG compression artifacts and recover sharp, \
         clean detail and edges, keeping the same composition, subject, line work and colours."
    );
    if said.trim().is_empty() { request } else { format!("{request}\n\n{said}") }
}

fn qwen2_from_upscale(i: &UpscaleInput) -> ImageDitRequestInput {
    ImageDitRequestInput {
        prompt: i.prompt.clone(), megapixels: Some(i.megapixels), seed: i.seed,
        turbo: true, upscale: true, init_image: Some(i.image.clone()), ..Default::default()
    }
}

/// Upscale `(w, h)` on the `QWEN2_REFERENCE_ALIGN` (32 px) grid when its area falls below
/// Qwen3-VL's `min_pixels` (`65_536`), matching `qwen3_vl::smart_resize`'s `ceil` rounding so
/// VLM vision slots and VAE latent grids stay 100% token-aligned.
fn enforce_ref_min_pixels(w: u32, h: u32) -> (u32, u32) {
    let area = u64::from(w).saturating_mul(u64::from(h));
    if area >= QWEN2_REFERENCE_MIN_PIXELS || area == 0 {
        return (w, h);
    }
    let beta = (QWEN2_REFERENCE_MIN_PIXELS as f64 / area as f64).sqrt();
    let f = f64::from(QWEN2_REFERENCE_ALIGN);
    let w_up = (((f64::from(w) * beta / f).ceil() as u32) * QWEN2_REFERENCE_ALIGN)
        .clamp(QWEN2_REFERENCE_ALIGN, QWEN2_CANVAS.max_side);
    let h_up = (((f64::from(h) * beta / f).ceil() as u32) * QWEN2_REFERENCE_ALIGN)
        .clamp(QWEN2_REFERENCE_ALIGN, QWEN2_CANVAS.max_side);
    (w_up, h_up)
}

fn resolve_ref_dims(
    upscale: bool, has_edit_target: bool, edit_frame: Option<EditFrame>,
    allow_outpaint_padding: bool, ref_count: usize, idx: usize,
    src_w: u32, src_h: u32, canvas_w: u32, canvas_h: u32,
) -> strassen_model::Result<(u32, u32)> {
    if src_w == 0 || src_h == 0 {
        return Err(ModelError::InvalidInput(format!("Qwen-Image 2.1 reference image has zero dimension: {src_w}x{src_h}")));
    }
    let (w, h) = if idx == 0 && (upscale || has_edit_target || edit_frame.is_some()) {
        if let Some(ef) = edit_frame
            && !upscale
            && ef.has_outpaint()
            && !allow_outpaint_padding
        {
            // Workflow (2) edit + canvas expansion (`cr-664`): exact 1:1 overlap-scale `<image1>`
            // paired with centered M-RoPE `ref_spatial_offsets` (single-ref and multi-ref alike).
            let placement = qwen2_shifted_rope_placement(
                ef,
                (src_w, src_h),
                (canvas_w, canvas_h),
                QWEN2_VAE_SCALE_FACTOR,
            );
            (placement.prep_width, placement.prep_height)
        } else if !upscale && !allow_outpaint_padding && ref_count > 1 {
            // For non-outpaint multi-ref edits (`ref_count > 1`), cap `<image1>` to upstream
            // `QwenImage21Pipeline`'s 1 MP condition area using the cropped aspect ratio.
            let (rw, rh) = edit_frame.map_or((src_w, src_h), |ef| ef.overlap_dimensions(src_w, src_h));
            calculate_qwen2_reference_dimensions(rw, rh)?
        } else if upscale || edit_frame.is_some() || !aspect_ratio_mismatches(src_w, src_h, canvas_w, canvas_h) {
            if u64::from(canvas_w) * u64::from(canvas_h) <= QWEN2_MAX_PIXELS {
                (canvas_w, canvas_h)
            } else {
                QWEN2_CANVAS.resolve_aspect_size("Qwen-Image 2.1", canvas_w, canvas_h, 16.0)?
            }
        } else {
            let canvas_mp = (f64::from(canvas_w) * f64::from(canvas_h)) / ((1u64 << 20) as f64);
            QWEN2_CANVAS.resolve_aspect_size("Qwen-Image 2.1", src_w, src_h, canvas_mp)?
        }
    } else {
        calculate_qwen2_reference_dimensions(src_w, src_h)?
    };
    Ok(enforce_ref_min_pixels(w, h))
}

fn parse_angle_ref_parts(inner: &str) -> Option<(usize, usize, usize)> {
    let trimmed = inner.trim();
    let start = inner.find(trimmed)?;
    let end = start + trimmed.len();
    let lower = trimmed.to_ascii_lowercase();
    let prefix_len = if lower.starts_with("image") {
        5
    } else if lower.starts_with("picture") {
        7
    } else {
        return None;
    };
    let bytes = inner.as_bytes();
    let mut d_start = start + prefix_len;
    while d_start < end && matches!(bytes[d_start], b' ' | b'_') {
        d_start += 1;
    }
    if d_start >= end || !bytes[d_start..end].iter().all(u8::is_ascii_digit) {
        return None;
    }
    let n = inner[d_start..end]
        .parse::<usize>()
        .ok()
        .filter(|&v| v >= 1)?;
    Some((d_start, end, n))
}

/// Renumber `<imageN>` / `Picture N` prompt tags after promoting an edit reference from
/// `orig_edit_idx` (`0`-based) to index `0`.
fn renumber_promoted_angle_ref_labels(
    prompt: &str,
    orig_edit_idx: usize,
    ref_count: usize,
) -> String {
    if orig_edit_idx == 0 || orig_edit_idx >= ref_count || prompt.is_empty() {
        return prompt.to_owned();
    }
    let orig_1 = orig_edit_idx + 1;
    let remap = |n: usize| {
        if n == orig_1 {
            1
        } else if n < orig_1 {
            n + 1
        } else {
            n
        }
    };
    let bytes = prompt.as_bytes();
    let (mut out, mut i) = (String::with_capacity(prompt.len()), 0usize);
    while i < bytes.len() {
        if bytes[i] == b'<'
            && let Some(rel_close) = prompt[i + 1..].find('>')
        {
            let close = i + 1 + rel_close;
            let inner = &prompt[i + 1..close];
            if !inner.contains('<')
                && let Some((ds, de, n)) = parse_angle_ref_parts(inner)
                && n <= ref_count
            {
                out.push('<');
                out.push_str(&inner[..ds]);
                out.push_str(&remap(n).to_string());
                out.push_str(&inner[de..]);
                out.push('>');
                i = close + 1;
                continue;
            }
        } else if (i == 0 || (!bytes[i - 1].is_ascii_alphanumeric() && bytes[i - 1] != b'_'))
            && bytes.len() - i > 8
            && bytes[i..i + 7].eq_ignore_ascii_case(b"picture")
            && bytes[i + 7] == b' '
        {
            let mut ds = i + 7;
            while ds < bytes.len() && bytes[ds] == b' ' {
                ds += 1;
            }
            let mut de = ds;
            while de < bytes.len() && bytes[de].is_ascii_digit() {
                de += 1;
            }
            if de > ds
                && (de == bytes.len() || !bytes[de].is_ascii_alphanumeric())
                && let Ok(n) = prompt[ds..de].parse::<usize>()
                && (1..=ref_count).contains(&n)
            {
                out.push_str(&prompt[i..ds]);
                out.push_str(&remap(n).to_string());
                i = de;
                continue;
            }
        }
        let ch = prompt[i..].chars().next().expect("valid utf-8");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Shift `<imageN>` tags by `+1` when an explicit source image is prepended as `<image1>`.
fn shift_angle_ref_labels(prompt: &str, extra_refs: usize) -> String {
    if extra_refs == 0 {
        return prompt.to_owned();
    }
    let (mut spans, mut cursor, mut max_seen) = (Vec::new(), 0usize, 0usize);
    while let Some(rel_open) = prompt[cursor..].find('<') {
        let open = cursor + rel_open;
        let Some(rel_close) = prompt[open + 1..].find('>') else {
            break;
        };
        let close = open + 1 + rel_close;
        if let Some((_, _, n)) = parse_angle_ref_parts(&prompt[open + 1..close]) {
            max_seen = max_seen.max(n);
            spans.push((open, close + 1, n));
            cursor = close + 1;
        } else {
            cursor = open + 1;
        }
    }
    if spans.is_empty() || max_seen > extra_refs {
        return prompt.to_owned();
    }
    let (mut out, mut last) = (String::with_capacity(prompt.len() + spans.len()), 0usize);
    for (s, e, n) in spans {
        out.push_str(&prompt[last..s]);
        out.push_str(&format!("<image{}>", n + 1));
        last = e;
    }
    out.push_str(&prompt[last..]);
    out
}

fn build_qwen2_layout(
    entrypoint: &str,
    mut f: ImageDitRequestInput,
    overrides: BoundaryOverrides,
    is_staged: bool,
) -> strassen_model::Result<(Qwen2ResolvedLayout, ImageDitPrepareSummary)> {
    validate_megapixels(f.megapixels)?;
    let (prompt_text, mut references, edit) =
        take_edit_references(std::mem::take(&mut f.prompt), "Qwen-Image 2.1", QWEN2_MAX_REFERENCES)?;
    let mut upscale_source_prepended = false;
    if f.upscale && let Some(img) = f.init_image.take() {
        if references.len() > QWEN2_UPSCALE_MAX_EXTRA_REFERENCES {
            return Err(ModelError::InvalidInput(format!(
                "qwen-image-2/upscale accepts at most {QWEN2_UPSCALE_MAX_EXTRA_REFERENCES} extra reference images"
            )));
        }
        references.insert(0, img);
        upscale_source_prepended = true;
    }

    f.turbo = entrypoint.contains("turbo") || f.turbo;
    let steps = positive_steps(overrides.steps, default_steps(f.turbo))?;
    let has_edit_target = !f.upscale && edit.is_some();

    let prompt_ref_count = references.len().saturating_sub(usize::from(upscale_source_prepended));
    let renumbered = match edit.filter(|&i| i > 0) {
        Some(orig) => renumber_promoted_angle_ref_labels(&prompt_text, orig, prompt_ref_count),
        None => prompt_text,
    };
    let mut effective_prompt = if upscale_source_prepended {
        let extra = references.len() - 1;
        upscale_request(&shift_angle_ref_labels(&renumbered, extra), extra > 0)
    } else {
        renumbered
    };

    let interior_preserve = !f.upscale
        && settle_pure_outpaint(&mut f.edit_frame, &mut effective_prompt, references.len(), "<image1>");
    let planned = plan_image_dit_geometry(
        ImageDitGeometryPolicy {
            model_name: "Qwen-Image 2.1", ref_id_prefix: "qwen2_ref", init_id_prefix: "qwen2_init",
            canvas: QWEN2_CANVAS, block_inheritance: false,
            inherits_target: f.upscale || has_edit_target, has_edit_target,
            fallback_ref_dims: Some((1024, 1024)),
        },
        &f, &references, (overrides.width, overrides.height), is_staged,
        |idx, sw, sh, ew, eh, ef| {
            resolve_ref_dims(f.upscale, has_edit_target, ef, interior_preserve, references.len(), idx, sw, sh, ew, eh)
        },
    )?;

    let edit_preserve = interior_preserve && planned.edit_frame.is_some_and(|ef| ef.has_outpaint());
    let text_tokens = estimate_qwen2_text_tokens(&effective_prompt);
    Ok(planned.finish(f, ImageDitPlanExtras {
        effective_prompt, steps, guidance_scale: None, denoise: 1.0, upscale_denoise: None,
        text_tokens, edit_preserve, single_ref_crop_box: None,
    }))
}

fn finalize_qwen2_hints(
    spec: ImageDitRequestInput,
    ctx: &TypedPrepareCtx<'_>,
) -> strassen_model::Result<EntrypointPrepareHints> {
    let (layout, summary) = build_qwen2_layout(ctx.entrypoint, spec, *ctx.overrides, ctx.is_staged)?;
    let (turbo, upscale) = (layout.turbo, layout.upscale);
    let mut hints = EntrypointPrepareHints::from_image_dit_summary(ctx, summary, layout);
    if turbo { hints.lora_activations.insert("turbo_lora".into(), 1.0); }
    if upscale { hints.lora_activations.insert("restore_lora".into(), 1.0); }
    Ok(hints)
}

fn qwen_image_vae_mount() -> CustomSlotMountFn {
    let mount_vae = vae_slot_mount(VAE_SLOT, DIT_SLOT, |store, slot, ckpt, comp| {
        let vae_comp = ckpt
            .component(comp)
            .map_err(|e| ModelError::Weights(format!("Qwen-Image VAE component `{comp}`: {e}")))?;
        let vae_cfg = QwenImage21VaeConfig::from_config(vae_comp)
            .map_err(|e| ModelError::Weights(format!("invalid Qwen-Image VAE config in `{comp}`: {e}")))?;
        mount_qwen_image_vae_fp16(store, slot, Arc::clone(&ckpt), comp)
            .map_err(|e| ModelError::Weights(format!("mount Qwen-Image VAE slot `{slot}`: {e}")))?;
        Ok(vae_cfg)
    });
    Arc::new(move |engine, store, weights, slot_configs, resources| {
        mount_vae(engine, store, weights, slot_configs, resources)?;
        let num_layers = slot_configs
            .get(DIT_SLOT)
            .and_then(|v| serde_json::from_value::<QwenImage2Config>(v.clone()).ok())
            .map_or_else(|| QwenImage2Config::base_21().num_layers, |c| c.num_layers);
        let outlier_layers = detect_qwen2_outlier_qk_layers(store, DIT_SLOT, num_layers);
        if outlier_layers.len() > 1 {
            tracing::info!(
                ?outlier_layers,
                "Qwen-Image 2.1 QK-norm outlier blocks protected with lossless exact attention"
            );
        }
        resources.insert(
            QWEN2_OUTLIER_QK_LAYERS_RESOURCE_KEY.to_owned(),
            Arc::new(outlier_layers),
        );
        Ok(())
    })
}

/// Declarative typed [`TypedEntrypointPackage`] registering Qwen-Image 2.1's 4 `#[entrypoint]`
/// operations (`generate`, `generate_turbo`, `image`, `upscale`) with ZERO raw request JSON.
pub fn package() -> TypedEntrypointPackage {
    image_dit_package(
        &QWEN_IMAGE_2_SPEC,
        BoundaryWirePolicy::image_dit(),
        qwen_image_vae_mount(),
        QwenImage2Config::from_config,
        None,
        Some((|| qwen_image_2_text_encode_request("", Vec::new(), 0, Some(QwenImage2Config::base_21().context_in_dim as usize))) as fn() -> TextEncodeRequest),
        true,
    )
    .with_entrypoint(&GENERATE_REGISTRATION, |i: &GenerateInput, ctx| finalize_qwen2_hints(qwen2_from_generate(i), ctx))
    .with_entrypoint(&GENERATE_TURBO_REGISTRATION, |i: &GenerateTurboInput, ctx| finalize_qwen2_hints(qwen2_from_turbo(i), ctx))
    .with_entrypoint(&IMAGE_REGISTRATION, |i: &ImageInput, ctx| finalize_qwen2_hints(qwen2_from_image(i), ctx))
    .with_entrypoint(&UPSCALE_REGISTRATION, |i: &UpscaleInput, ctx| finalize_qwen2_hints(qwen2_from_upscale(i), ctx))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use cozy_plugin_spec::{MediaKind, StagedInputs};
    use serde_json::json;
    use strassen::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet};
    use strassen::author::CheckpointWeightStore;
    use strassen::engine::Engine;
    use strassen::exec::WeightByteSource;
    use strassen::yield_gate::StepYieldGate;
    use strassen::{SmArch, WeightResolver};
    use strassen_model::{
        HostAuthorSession, InvocationEnv, InvokeMeta, LocalRunHarness, PrepareMeta,
        VRAM_CAP_BYTES_RESOURCE_KEY, read_pdd_plan,
    };

    use super::*;

    fn make_cpu_host_with_proj(cap: Option<u64>) -> (HostAuthorSession, Arc<CheckpointWeightStore>) {
        let engine = Engine::cpu(SmArch::Sm89);
        let store = Arc::new(CheckpointWeightStore::new().with_strict_slots(true));
        let mut eye = vec![0.0_f32; 16];
        for i in 0..4 {
            eye[i * 4 + i] = 1.0;
        }
        store
            .insert_f32(WeightSlot::DEFAULT, "proj.weight", [4, 4], &eye)
            .unwrap();
        let host =
            HostAuthorSession::open_for_cpu_test(Arc::clone(&engine), cap, Arc::clone(&store))
                .unwrap();
        (host, store)
    }

    fn make_proj_lora(name: &str, out_dim: usize, in_dim: usize, delta_scale: f32) -> Arc<LoraSet> {
        let mut up = vec![0.0_f32; out_dim];
        up[0] = delta_scale;
        let mut down = vec![0.0_f32; in_dim];
        down[0] = 1.0;
        let layer = LoraLayerDelta::new(
            "proj",
            out_dim,
            in_dim,
            1,
            1.0,
            up,
            down,
            None,
            LoraFormat::StandardLora,
        )
        .unwrap();
        Arc::new(LoraSet::empty().with_adapter(LoraAdapter::from_layers(
            name,
            LoraFormat::StandardLora,
            1.0,
            vec![layer],
        )))
    }

    fn eval_proj(host: &mut HostAuthorSession, env: &mut InvocationEnv<'_>) -> Vec<f32> {
        host.run_request(env, 1, |req| {
            Box::pin(async move {
                let x = req
                    .import(HostTensor::from_f32(&[1.0, 2.0, 3.0, 4.0], [1, 4])?)
                    .await?;
                let y = req.compute(&x, |ops, v| ops.linear("proj", v, 4)).await?;
                req.readback(&y).await
            })
        })
        .unwrap()
        .to_f32()
        .unwrap()
    }

    #[test]
    fn the_catalogue_has_the_models_canvas() {
        let said = cozy_model_catalog::models::qwen_image_2::SPEC.canvas.unwrap();
        let own = (QWEN2_CANVAS.aspect_grid, QWEN2_CANVAS.min_side, QWEN2_CANVAS.max_side, QWEN2_CANVAS.max_pixels);
        assert_eq!((said.grid, said.min_side, said.max_side, (said.max_mp * strassen_media::BINARY_MEGAPIXEL) as u64), own);
    }

    #[test]
    fn entrypoints_register_with_real_wire_schema_hashes_and_executable_descriptors() {
        let pkg = package();
        let reg = pkg.build_registry().unwrap();
        for op in ["generate", "generate_turbo", "image", "upscale"] {
            let entry = pkg.find_registration(op).expect("registered entrypoint");
            assert_ne!(entry.schema_hash(), 0);
            let desc = (entry.descriptor)();
            let fn_json = desc.to_package_function_json();
            assert_eq!(fn_json["module"], "_/qwen-image-2");
            assert_eq!(fn_json["export"], op);
            assert_eq!(
                fn_json["schema_hash"],
                format!("{:016x}", entry.schema_hash())
            );
        }
        assert_eq!(GENERATE.schema_hash(), GENERATE_REGISTRATION.schema_hash());
        assert_eq!(
            GENERATE_TURBO.schema_hash(),
            GENERATE_TURBO_REGISTRATION.schema_hash()
        );
        assert!(reg.describe("_/qwen-image-2", "generate_turbo").is_some());
        assert!(reg.describe("_/qwen-image-2", "upscale").is_some());
    }

    #[test]
    fn qwen2_schedule_turbo_pdd_plan_prepare_and_prompt_wrapping_contracts() {
        let sigmas = build_qwen2_schedule(&QwenImage2SchedulerConfig::base_21(), 40, 4096);
        assert_eq!(sigmas.len(), 41);
        assert!((sigmas[0] - 1.0).abs() < 1e-6);
        assert_eq!(sigmas[40], 0.0);
        for w in sigmas.windows(2) {
            assert!(w[0] > w[1], "sigmas must strictly decrease: {w:?}");
        }

        let valid_pdd =
            br#"{"pdd_num_steps":4,"pdd_block_size":1,"pdd_sigmas":[1.0,0.91,0.78,0.55,0.0]}"#;
        let plan = read_pdd_plan(valid_pdd).unwrap();
        assert_eq!(plan.steps, 4);
        assert_eq!(plan.sigmas.len(), 5);
        assert!(
            read_pdd_plan(
                br#"{"pdd_num_steps":4,"pdd_block_size":2,"pdd_sigmas":[1.0,0.5,0.2,0.1,0.0]}"#
            )
            .is_err()
        );
        assert!(read_pdd_plan(br#"{"pdd_num_steps":4,"pdd_sigmas":[1.0,0.0]}"#).is_err());

        let f0 = format_qwen_image_2_prompt("a fox", 0);
        assert_eq!(
            f0,
            format!(
                "{QWEN_IMAGE_2_SYS_PREFIX}<|im_start|>user\na fox<|im_end|>\n<|im_start|>assistant\n"
            )
        );
        let f2 = format_qwen_image_2_prompt("Combine <image1> and <image2>", 2);
        assert!(f2.contains(
            "<|im_start|>user\n<image1><__media__> <image2><__media__>Combine <image1> and <image2><|im_end|>\n<|im_start|>assistant\n"
        ));

        let pkg = package();
        let meta = PrepareMeta::default();
        let prep = pkg
            .prepare_invocation(
                "generate",
                json!({"prompt": "editorial photo", "width": 1024, "height": 1024}),
                &meta,
                None,
            )
            .unwrap();
        assert!(!prep.turbo);
        assert!(prep.lora_activations.is_empty());
        assert!(prep.resolved_slot_configs.is_empty());
        assert!(prep.decoded_input.is_present());
        assert_eq!(prep.features["steps"], json!(40));
        assert_eq!(prep.features["seed"], json!(42));

        let prep_turbo = pkg
            .prepare_invocation(
                "generate_turbo",
                json!({"prompt": "glass orb", "width": 1024, "height": 1024}),
                &meta,
                None,
            )
            .unwrap();
        assert!(prep_turbo.turbo);
        assert_eq!(prep_turbo.lora_activations.get("turbo_lora"), Some(&1.0));
        assert_eq!(prep_turbo.features["steps"], json!(4));
        assert!(!prep_turbo.output_meta.has_alpha);

        let prep_upscale = pkg
            .prepare_invocation(
                "upscale",
                json!({"image": "img0", "megapixels": 4.0}),
                &meta,
                None,
            )
            .unwrap();
        assert!(prep_upscale.turbo);
        assert_eq!(prep_upscale.lora_activations.get("turbo_lora"), Some(&1.0));
        assert_eq!(prep_upscale.lora_activations.get("restore_lora"), Some(&1.0));
        assert_eq!(
            prep_upscale.output_meta.prompt,
            "Restore the picture at a higher resolution: remove the blur, noise and JPEG compression artifacts and recover sharp, \
             clean detail and edges, keeping the same composition, subject, line work and colours."
        );
        assert_eq!(upscale_request("the sign says OPEN", false), format!("{}\n\nthe sign says OPEN", prep_upscale.output_meta.prompt));
        let prep_said = pkg
            .prepare_invocation(
                "upscale",
                json!({"image": "img0", "prompt": {"text": "the lettering of <image1>", "references": {"image1": "img1"}}}),
                &meta,
                None,
            )
            .unwrap();
        assert_eq!(prep_said.output_meta.prompt, upscale_request("the lettering of <image2>", true));
        assert!(prep_said.output_meta.prompt.starts_with("Restore <image1> at"));

        // An opaque picture stays opaque whatever the model decoded, and a transparent one keeps its outline.
        let mut made = [[9, 9, 9, 0]; 16].concat();
        keep_outline(&mut made, (4, 4), &[[1, 2, 3, 255]; 4].concat(), (2, 2)).unwrap();
        assert_eq!(made, [[9, 9, 9, 255]; 16].concat());
        let half = [[0, 0, 0, 0], [0, 0, 0, 255], [0, 0, 0, 0], [0, 0, 0, 255]].concat();
        keep_outline(&mut made, (4, 4), &half, (2, 2)).unwrap();
        assert!(made.chunks_exact(16).all(|row| row[3] == 0 && row[15] == 255 && row[7] < row[11]));

        assert_eq!(
            calculate_qwen2_reference_dimensions(1500, 2000).unwrap(),
            (896, 1184)
        );
        assert!(
            pkg.prepare_invocation(
                "generate",
                json!({"prompt": "hi", "keep_unchanged": true}),
                &meta,
                None,
            )
            .is_err()
        );
        for ep in ["generate", "generate_turbo", "image"] {
            for val in [true, false] {
                let err = pkg
                    .prepare_invocation(
                        ep,
                        json!({"prompt": "glass orb", "transparent": val}),
                        &meta,
                        None,
                    )
                    .unwrap_err();
                assert!(
                    matches!(
                        err,
                        ModelError::Schema(cozy_plugin_spec::SchemaError::RetiredField {
                            ref field,
                            ref reason,
                            ..
                        }) if field == "transparent" && reason.contains("birefnet")
                    ),
                    "expected retired-field refusal for qwen-image-2/{ep} transparent={val}, got: {err:?}"
                );
            }
        }
    }

    #[test]
    fn staged_reference_resolves_exact_geometry_shared_by_admission_and_execution() {
        let dir = tempfile::tempdir().unwrap();
        let ref_path = dir.path().join("ref1500x2000.png");
        let rgb = vec![128u8; 1500 * 2000 * 3];
        let png = strassen_media::image::encode_png_rgb(&rgb, 1500, 2000).unwrap();
        std::fs::write(&ref_path, png).unwrap();

        let mut staged = StagedInputs::default();
        let mut item =
            cozy_plugin_spec::ResolvedStagedMedia::from_path("img0", MediaKind::Image, ref_path);
        item.width = Some(1500);
        item.height = Some(2000);
        item.media_type = "image/png".into();
        staged.insert(item);

        let pkg = package();
        let hints = pkg
            .prepare_invocation(
                "generate",
                json!({
                    "prompt": { "text": "portrait of <ref>", "references": { "ref": "img0" } },
                    "width": 1024,
                    "height": 1024
                }),
                &PrepareMeta::default(),
                Some(&staged),
            )
            .unwrap();
        let geom = hints.geometry.expect("geometry");
        let layout = hints.prepared_state::<Qwen2ResolvedLayout>().expect("typed layout");
        assert!(hints.resolved_slot_configs.is_empty());
        assert_eq!((layout.references[0].prep_width, layout.references[0].prep_height), (896, 1184));
        assert_eq!(layout.total_ref_tokens, 4144);
        assert_eq!(geom.reference_tokens, layout.total_ref_tokens);
        assert!(layout.references[0].digest.starts_with("sha256:"));
        assert_eq!(hints.output_meta.references[0].digest, layout.references[0].digest);
    }

    #[test]
    fn qwen2_noise_spec_matches_diffusers_t2i_and_wires_bound_ref_digests_into_request_noise() {
        let t2i = qwen2_latent_noise_spec(42, 4096, 64, &[]);
        assert_eq!(t2i.key.seed, 42);
        assert_eq!(t2i.key.stream, 0);
        assert_eq!(t2i.draw_order.as_deref(), Some(&[0, 2, 1][..]));

        let ref_a = vec!["sha256:aaaa1111".to_owned()];
        let ref_b = vec!["sha256:bbbb2222".to_owned()];
        let i2i_a1 = qwen2_latent_noise_spec(42, 4096, 64, &ref_a);
        let i2i_a2 = qwen2_latent_noise_spec(42, 4096, 64, &ref_a);
        let i2i_b = qwen2_latent_noise_spec(42, 4096, 64, &ref_b);
        assert_eq!(i2i_a1, i2i_a2);
        assert_ne!(i2i_a1.key.stream, 0);
        assert_ne!(i2i_a1.key.stream, i2i_b.key.stream);
        assert_eq!(i2i_a1.draw_order.as_deref(), Some(&[0, 2, 1][..]));

        let ab = qwen2_latent_noise_spec(42, 4096, 64, &["sha256:aaaa".into(), "sha256:bbbb".into()]);
        let ba = qwen2_latent_noise_spec(42, 4096, 64, &["sha256:bbbb".into(), "sha256:aaaa".into()]);
        assert_ne!(ab.key.stream, ba.key.stream);

        let (mut host, _) = make_cpu_host_with_proj(None);
        let mut harness = LocalRunHarness::new();
        let mut env = harness.env();
        let draw = |host: &mut HostAuthorSession, env: &mut InvocationEnv<'_>, digests: &[String]| {
            let spec = qwen2_latent_noise_spec(42, 8, 4, digests);
            host.run_request(env, 1, move |req| {
                Box::pin(async move {
                    let t = req.noise(&spec)?;
                    req.readback(&t).await
                })
            })
            .unwrap()
            .to_f32()
            .unwrap()
        };
        let n_t2i = draw(&mut host, &mut env, &[]);
        let n_a1 = draw(&mut host, &mut env, &ref_a);
        let n_a2 = draw(&mut host, &mut env, &ref_a);
        let n_b = draw(&mut host, &mut env, &ref_b);
        assert_eq!(n_a1, n_a2);
        assert_ne!(n_t2i, n_a1);
        assert_ne!(n_a1, n_b);
    }

    #[test]
    fn turbo_pdd_heads_and_adapters_commit_and_rollback_atomically_with_slot_revisions() {
        let (mut host, store) = make_cpu_host_with_proj(None);
        let mut harness = LocalRunHarness::new();
        let eval_with_loras = |host: &mut HostAuthorSession,
                               harness: &mut LocalRunHarness,
                               loras: &Arc<LoraSet>|
         -> Vec<f32> {
            let mut env = harness.env().with_loras(Arc::clone(loras));
            eval_proj(host, &mut env)
        };

        let make_plan = |steps: usize| PddPlan {
            steps,
            sigmas: vec![1.0, 0.75, 0.5, 0.25, 0.0],
            heads_shape: [steps, 2, 2],
        };
        let make_heads = |val: f32| HostTensor::from_f32(&vec![val; 4 * 2 * 2], [4, 2, 2]).unwrap();
        let empty = LoraSet::empty_arc();

        let rev0 = store.revision();
        let slot_revs0 = store.slot_revisions();
        assert!(store.resolve(PDD_SLOT, "pdd_head.0.weight").is_err());
        let bad_first_lora = make_proj_lora("pdd_bad_first", 8, 8, 5.0);
        let bad_first_heads = make_heads(9.0);
        assert!(
            host.sync_loras_with_dim0_slices(
                &bad_first_lora,
                Some((PDD_SLOT, "pdd_head", Some(&bad_first_heads))),
                Some((PDD_SLOT, Some(serde_json::to_value(make_plan(4)).unwrap()))),
            )
            .is_err()
        );
        assert_eq!(store.revision(), rev0);
        assert_eq!(store.slot_revisions(), slot_revs0);
        assert!(store.resolve(PDD_SLOT, "pdd_head.0.weight").is_err());
        assert_eq!(
            eval_with_loras(&mut host, &mut harness, &empty),
            vec![1.0, 2.0, 3.0, 4.0]
        );

        let lora_a = make_proj_lora("pdd_a", 4, 4, 1.0);
        let heads_a = make_heads(2.0);
        host.sync_loras_with_dim0_slices(
            &lora_a,
            Some((PDD_SLOT, "pdd_head", Some(&heads_a))),
            Some((PDD_SLOT, Some(serde_json::to_value(make_plan(4)).unwrap()))),
        )
        .unwrap();
        let rev_a = store.revision();
        let slot_revs_a = store.slot_revisions();
        assert!(rev_a > rev0);
        assert_eq!(
            eval_with_loras(&mut host, &mut harness, &lora_a),
            vec![2.0, 2.0, 3.0, 4.0]
        );

        let lora_b_bad = make_proj_lora("pdd_b_bad", 8, 8, 7.0);
        let heads_b = make_heads(9.0);
        assert!(
            host.sync_loras_with_dim0_slices(
                &lora_b_bad,
                Some((PDD_SLOT, "pdd_head", Some(&heads_b))),
                Some((PDD_SLOT, Some(serde_json::to_value(make_plan(4)).unwrap()))),
            )
            .is_err()
        );
        assert_eq!(store.revision(), rev_a);
        assert_eq!(store.slot_revisions(), slot_revs_a);
        assert_eq!(
            eval_with_loras(&mut host, &mut harness, &lora_a),
            vec![2.0, 2.0, 3.0, 4.0]
        );
        let h0_after = store
            .load_weight_bytes(PDD_SLOT, "pdd_head.0.weight")
            .unwrap();
        let vals_after: Vec<f32> = h0_after
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(vals_after, vec![2.0; 4]);

        let bad_heads = HostTensor::from_f32(&[3.0; 4], [4]).unwrap();
        let good_lora_b = make_proj_lora("pdd_good_b", 4, 4, 3.0);
        assert!(
            host.sync_loras_with_dim0_slices(
                &good_lora_b,
                Some((PDD_SLOT, "pdd_head", Some(&bad_heads))),
                Some((PDD_SLOT, Some(serde_json::to_value(make_plan(4)).unwrap()))),
            )
            .is_err()
        );
        assert_eq!(store.revision(), rev_a);
        assert_eq!(
            eval_with_loras(&mut host, &mut harness, &lora_a),
            vec![2.0, 2.0, 3.0, 4.0]
        );

        host.sync_loras_with_dim0_slices(
            &empty,
            Some((PDD_SLOT, "pdd_head", None)),
            Some((PDD_SLOT, None)),
        )
        .unwrap();
        assert!(store.resolve(PDD_SLOT, "pdd_head.0.weight").is_err());
        assert_eq!(
            eval_with_loras(&mut host, &mut harness, &empty),
            vec![1.0, 2.0, 3.0, 4.0]
        );
    }

    #[test]
    fn s5_telemetry_demote_and_req_sample_cooperative_yield_gate() {
        let cap = 32 * 1024 * 1024u64;
        let (mut host, _) = make_cpu_host_with_proj(Some(cap));
        let mut harness = LocalRunHarness::new();
        harness
            .weights
            .insert_resource(VRAM_CAP_BYTES_RESOURCE_KEY, Arc::new(cap));
        let gate = Arc::new(StepYieldGate::new());
        let handle = gate.request_yield();
        let yielded_flag = Arc::new(AtomicBool::new(false));
        let yielded_bg = Arc::clone(&yielded_flag);
        let waiter = std::thread::spawn(move || {
            let outcome = handle.wait_until_yielded();
            if matches!(outcome, strassen::YieldWaitOutcome::Yielded { .. }) {
                yielded_bg.store(true, Ordering::Release);
            }
            handle.release_yield();
        });
        harness.yield_gate = Some(Arc::clone(&gate));

        let mut env = harness.env().with_invoke_meta(InvokeMeta {
            vram_cap_bytes: Some(cap),
            ..Default::default()
        });

        let out = host
            .run_request(&mut env, 3, |req| {
                Box::pin(async move {
                    let x = req
                        .import(HostTensor::from_f32(&[1.0, 2.0, 3.0, 4.0], [1, 4])?)
                        .await?;
                    let sampler = Sampler::new(
                        SamplerKind::Euler,
                        Grid::sigmas(vec![1.0, 0.66, 0.33, 0.0], SigmaSpace::Flow)?,
                        PredictionKind::Velocity,
                    )?;
                    let fin = req
                        .sample(x, &sampler, &(), |ops, cur, _st, ()| {
                            let y = ops.linear("proj", cur, 4)?;
                            ops.scale(y, 0.0)
                        })
                        .await?;
                    req.readback(&fin).await
                })
            })
            .unwrap();
        waiter.join().unwrap();
        assert_eq!(out.to_f32().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        assert!(
            yielded_flag.load(Ordering::Acquire),
            "req.sample must cooperatively yield when StepYieldGate requests yield"
        );

        let vram = host.last_request_vram_telemetry();
        assert_eq!(vram.vram_cap_bytes, Some(cap));
        assert!(vram.peak_vram_bytes >= vram.end_residency_bytes);
        assert!(vram.peak_vram_bytes > 0);
        assert!(!vram.sample_source.is_empty());
        assert!(!vram.sample_interval.is_empty());

        assert!(host.resident_pinned_weight_count() >= 1);
        assert!(host.resident_gpu_bytes() > 0);
        host.demote();
        assert_eq!(host.resident_pinned_weight_count(), 0);
        assert_eq!(host.resident_gpu_bytes(), 0);
    }

    #[test]
    fn turbo_without_bound_pdd_overlay_refuses_loudly_through_operation_registry() {
        let pkg = package();
        let reg = pkg.build_registry().unwrap();
        let (mut host, _) = make_cpu_host_with_proj(None);
        host.set_slot_config_json(
            DIT_SLOT,
            serde_json::to_value(QwenImage2Config::base_21()).unwrap(),
        );
        host.set_slot_config_json(
            VAE_SLOT,
            serde_json::to_value(QwenImage21VaeConfig::qwen_image_21()).unwrap(),
        );
        let hints = pkg
            .prepare_invocation(
                "generate_turbo",
                json!({"prompt": "a red fox", "width": 512, "height": 512}),
                &PrepareMeta::default(),
                None,
            )
            .unwrap();
        let mut harness = LocalRunHarness::new();
        let mut env = harness.env();
        let err = host
            .run_entrypoint(
                &mut env,
                &reg,
                "_/qwen-image-2",
                "generate_turbo",
                Some(GENERATE_TURBO.schema_hash()),
                &hints,
                Default::default(),
            )
            .unwrap_err();
        assert!(
            err.to_string().contains("turbo_lora"),
            "expected missing turbo_lora refusal, got: {err}"
        );
        assert!(host.artifact_store().lock().unwrap().snapshot_ids().is_empty());
        assert_eq!(host.artifact_store().lock().unwrap().retained_bytes(), 0);
    }

    #[test]
    fn qwen2_step_checkpoint_roundtrips_t2i_and_ref_outpaint() {
        let tiny_cfg = QwenImage2Config {
            variant: crate::QwenImage2Variant::Custom,
            patch_size: 1,
            in_channels: 4,
            out_channels: 4,
            num_layers: 1,
            num_attention_heads: 1,
            attention_head_dim: 8,
            context_in_dim: 4,
            timestep_embed_dim: 4,
            mlp_ratio: 2,
            axes_dims_rope: [2, 2, 4],
            eps: 1e-6,
            causal_condition: true,
        };
        let latent =
            HostTensor::from_f32(&[0.25_f32, -0.5, 1.5, -2.0, 0.1, 0.2, 0.3, 0.4], [1, 2, 4])
                .unwrap();
        let prompt = HostTensor::from_f32_as(&[1.0_f32; 12], [1, 3, 4], DType::Bf16).unwrap();

        let pack_raw = |next_step: usize,
                        total_steps: usize,
                        meta: Qwen2ResumeMeta,
                        lat: &HostTensor,
                        pe: &HostTensor,
                        refs: Option<&HostTensor>,
                        pad_mask: Option<&[bool]>,
                        out_mask: Option<&[u8]>,
                        src: Option<&SourceImage>| {
            let mut w = StepCheckpointWriter::new(QWEN2_CHECKPOINT_KIND, next_step, total_steps, meta);
            w.push_host_tensor("latent", lat.clone()).unwrap();
            w.push_host_tensor("prompt_embeds", pe.clone()).unwrap();
            w.push_opt_host_tensor("ref_latents", refs.cloned()).unwrap();
            w.push_opt_bool_mask("image_pad_mask", pad_mask).unwrap();
            w.push_outpaint_artifacts(out_mask, src).unwrap();
            w.finish().unwrap()
        };

        // 1. Minimal T2I checkpoint.
        let t2i_layout = package()
            .prepare_invocation(
                "generate",
                json!({"prompt": "fox", "width": 64, "height": 64, "seed": 42}),
                &PrepareMeta::default(),
                None,
            )
            .unwrap()
            .prepared_state::<Qwen2ResolvedLayout>()
            .unwrap()
            .as_ref()
            .clone();
        let raw_t2i = pack_raw(
            2,
            40,
            Qwen2ResumeMeta {
                seed: 42,
                eff_w: 64,
                eff_h: 64,
                turbo: false,
                text_seq_len: 3,
                has_padded_tokens: false,
                ref_grids: vec![],
                ref_spatial_offsets: vec![],
                ref_compressed_coords: None,
                by_block: false,
            },
            &latent,
            &prompt,
            None,
            None,
            None,
            None,
        );
        let dec_t2i =
            decode_qwen2_resume_checkpoint(&raw_t2i, &t2i_layout, &tiny_cfg, 64, 64, 2, 40)
                .unwrap();
        assert_eq!((dec_t2i.next_step, dec_t2i.meta.seed), (2, 42));
        assert_eq!((dec_t2i.meta.eff_w, dec_t2i.meta.eff_h, dec_t2i.meta.turbo), (64, 64, false));
        assert_eq!(dec_t2i.latent, latent);
        assert_eq!(dec_t2i.prompt_embeds, prompt);
        assert!(dec_t2i.ref_latents.is_none());
        assert!(dec_t2i.image_pad_mask.is_none());
        assert!(dec_t2i.outpaint_mask.is_none());
        assert!(dec_t2i.edit_source.is_none());

        // 2. Multi-ref + image_pad_mask + outpaint_mask + RGBA8 SourceImage checkpoint.
        let refs = HostTensor::from_f32_as(&[0.5_f32; 16], [1, 4, 4], DType::Bf16).unwrap();
        let pad_mask = vec![false, true, false];
        let valid_out_mask = vec![255u8; 64 * 64];
        let valid_src = SourceImage::rgba8(64, 64, vec![12u8; 64 * 64 * 4]).unwrap();
        let mut layout = package()
            .prepare_invocation(
                "generate_turbo",
                json!({
                    "prompt": { "text": "edit <ref>", "references": { "ref": "img0" } },
                    "width": 64,
                    "height": 64,
                    "seed": 7
                }),
                &PrepareMeta::default(),
                None,
            )
            .unwrap()
            .prepared_state::<Qwen2ResolvedLayout>()
            .unwrap()
            .as_ref()
            .clone();
        let base_meta = Qwen2ResumeMeta {
            seed: 7,
            eff_w: 64,
            eff_h: 64,
            turbo: true,
            text_seq_len: 3,
            has_padded_tokens: true,
            ref_grids: vec![(2, 2)],
            ref_spatial_offsets: vec![(-3, 5)],
            ref_compressed_coords: None,
            by_block: false,
        };
        let raw_full = pack_raw(
            2,
            4,
            base_meta.clone(),
            &latent,
            &prompt,
            Some(&refs),
            Some(&pad_mask),
            Some(&valid_out_mask),
            Some(&valid_src),
        );
        let dec_full =
            decode_qwen2_resume_checkpoint(&raw_full, &layout, &tiny_cfg, 64, 64, 2, 4).unwrap();
        assert!(dec_full.meta.turbo && dec_full.meta.has_padded_tokens);
        assert_eq!(dec_full.meta.ref_grids, vec![(2, 2)]);
        assert_eq!(dec_full.meta.ref_spatial_offsets, vec![(-3, 5)]);
        assert_eq!(dec_full.ref_latents.as_ref(), Some(&refs));
        assert_eq!(dec_full.image_pad_mask.as_deref(), Some(pad_mask.as_slice()));
        assert_eq!(dec_full.outpaint_mask.as_deref(), Some(valid_out_mask.as_slice()));
        let dec_src = dec_full.edit_source.expect("edit_source");
        assert_eq!((dec_src.width, dec_src.height, dec_src.channels), (64, 64, 4));
        assert_eq!(dec_src.pixels, valid_src.pixels);

        // 3. Truncated bytes & adversarial resume validation fail closed.
        assert!(
            decode_qwen2_resume_checkpoint(
                &raw_t2i[..raw_t2i.len() - 3], &t2i_layout, &tiny_cfg, 64, 64, 2, 40,
            )
            .is_err()
        );
        // Mismatched total_steps, seed, overflowing ref_grids, oversized/non-float tensors, upscale outpaint.
        assert!(decode_qwen2_resume_checkpoint(&raw_full, &layout, &tiny_cfg, 64, 64, 2, 8).is_err());
        {
            let mut m = base_meta.clone();
            m.seed = 999;
            let raw = pack_raw(2, 4, m, &latent, &prompt, Some(&refs), Some(&pad_mask), None, None);
            assert!(decode_qwen2_resume_checkpoint(&raw, &layout, &tiny_cfg, 64, 64, 2, 4).is_err());
        }
        {
            let mut m = base_meta.clone();
            m.ref_grids = vec![(u32::MAX, u32::MAX)];
            let raw = pack_raw(2, 4, m, &latent, &prompt, Some(&refs), Some(&pad_mask), None, None);
            assert!(decode_qwen2_resume_checkpoint(&raw, &layout, &tiny_cfg, 64, 64, 2, 4).is_err());
        }
        {
            // More spatial offsets than reference grids must fail closed.
            let mut m = base_meta.clone();
            m.ref_spatial_offsets = vec![(0, -1), (2, 3)];
            let raw = pack_raw(2, 4, m, &latent, &prompt, Some(&refs), Some(&pad_mask), None, None);
            assert!(decode_qwen2_resume_checkpoint(&raw, &layout, &tiny_cfg, 64, 64, 2, 4).is_err());
        }
        {
            let big_refs = HostTensor::from_f32_as(&[0.5_f32; 32], [1, 8, 4], DType::Bf16).unwrap();
            let raw = pack_raw(2, 4, base_meta.clone(), &latent, &prompt, Some(&big_refs), Some(&pad_mask), None, None);
            assert!(decode_qwen2_resume_checkpoint(&raw, &layout, &tiny_cfg, 64, 64, 2, 4).is_err());
        }
        {
            let u8_refs = HostTensor::from_raw(TensorDesc::contiguous(vec![1, 4, 4], DType::U8), vec![0u8; 16]).unwrap();
            let raw = pack_raw(2, 4, base_meta.clone(), &latent, &prompt, Some(&u8_refs), Some(&pad_mask), None, None);
            assert!(decode_qwen2_resume_checkpoint(&raw, &layout, &tiny_cfg, 64, 64, 2, 4).is_err());
        }
        {
            // Compressed-ref checkpoint roundtrip succeeds with valid in-bounds coords and
            // fails closed on out-of-bounds coords or token-count mismatch.
            let comp_refs = HostTensor::from_f32_as(&[0.5_f32; 8], [1, 2, 4], DType::Bf16).unwrap();
            let mut m = base_meta.clone();
            m.ref_compressed_coords = Some(vec![Some(vec![(0.0, 0.0), (0.5, 0.5)])]);
            let raw_comp = pack_raw(2, 4, m.clone(), &latent, &prompt, Some(&comp_refs), Some(&pad_mask), None, None);
            let dec_comp = decode_qwen2_resume_checkpoint(&raw_comp, &layout, &tiny_cfg, 64, 64, 2, 4).unwrap();
            assert_eq!(dec_comp.meta.ref_compressed_coords, m.ref_compressed_coords);
            assert_eq!(dec_comp.ref_latents.as_ref(), Some(&comp_refs));

            let mut m_oob = m;
            m_oob.ref_compressed_coords = Some(vec![Some(vec![(0.0, 0.0), (2.5, 0.5)])]);
            let raw_oob = pack_raw(2, 4, m_oob, &latent, &prompt, Some(&comp_refs), Some(&pad_mask), None, None);
            assert!(decode_qwen2_resume_checkpoint(&raw_oob, &layout, &tiny_cfg, 64, 64, 2, 4).is_err());
        }
        {
            let u8_prompt = HostTensor::from_raw(TensorDesc::contiguous(vec![1, 3, 4], DType::U8), vec![0u8; 12]).unwrap();
            let raw = pack_raw(2, 4, base_meta, &latent, &u8_prompt, Some(&refs), Some(&pad_mask), None, None);
            assert!(decode_qwen2_resume_checkpoint(&raw, &layout, &tiny_cfg, 64, 64, 2, 4).is_err());
        }
        {
            layout.upscale = true;
            assert!(decode_qwen2_resume_checkpoint(&raw_full, &layout, &tiny_cfg, 64, 64, 2, 4).is_err());
        }
    }

    fn make_tiny_qwen2_2layer_fixture() -> (QwenImage2Config, Arc<CheckpointWeightStore>) {
        let cfg = QwenImage2Config {
            variant: crate::QwenImage2Variant::Custom,
            patch_size: 1,
            in_channels: 4,
            out_channels: 4,
            num_layers: 2,
            num_attention_heads: 1,
            attention_head_dim: 8,
            context_in_dim: 4,
            timestep_embed_dim: 4,
            mlp_ratio: 2,
            axes_dims_rope: [2, 2, 4],
            eps: 1e-6,
            causal_condition: true,
        };
        let (d, ff, in_c, ctx_c, t_c, hd) = (8usize, 16, 4, 4, 4, 8);
        let store = Arc::new(CheckpointWeightStore::new());
        let diag = |rows: usize, cols: usize, s: f32| -> Vec<f32> {
            let mut w = vec![0.0_f32; rows * cols];
            for i in 0..rows.min(cols) {
                w[i * cols + i] = s * (1.0 + (i as f32) * 0.05);
            }
            w
        };
        store.insert_bf16(DIT_SLOT, "img_in.weight", [d, in_c], &diag(d, in_c, 0.2)).unwrap();
        store.insert_bf16(DIT_SLOT, "txt_in.text_norm.weight", [ctx_c], &vec![0.1; ctx_c]).unwrap();
        store.insert_bf16(DIT_SLOT, "txt_in.in_layer.weight", [d, ctx_c], &diag(d, ctx_c, 0.25)).unwrap();
        store.insert_bf16(DIT_SLOT, "txt_in.out_layer.weight", [d, d], &diag(d, d, 0.25)).unwrap();
        store.insert_bf16(DIT_SLOT, "time_text_embed.timestep_embedder.linear_1.weight", [d, t_c], &diag(d, t_c, 0.3)).unwrap();
        store.insert_bf16(DIT_SLOT, "time_text_embed.timestep_embedder.linear_2.weight", [d, d], &diag(d, d, 0.3)).unwrap();
        store.insert_bf16(DIT_SLOT, "modulation.1.weight", [4 * d, d], &diag(4 * d, d, 0.1)).unwrap();
        store.insert_bf16(DIT_SLOT, "norm_out.linear.weight", [d, d], &diag(d, d, 0.15)).unwrap();
        store.insert_bf16(DIT_SLOT, "proj_out.weight", [in_c, d], &diag(in_c, d, 0.2)).unwrap();
        for layer in 0..cfg.num_layers {
            let p = format!("transformer_blocks.{layer}");
            let scale = 0.15 + (layer as f32) * 0.04;
            for leaf in ["attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0"] {
                store.insert_bf16(DIT_SLOT, format!("{p}.{leaf}.weight"), [d, d], &diag(d, d, scale)).unwrap();
            }
            store.insert_bf16(DIT_SLOT, format!("{p}.attn.norm_q.weight"), [hd], &vec![1.0; hd]).unwrap();
            store.insert_bf16(DIT_SLOT, format!("{p}.attn.norm_k.weight"), [hd], &vec![1.0; hd]).unwrap();
            store.insert_bf16(DIT_SLOT, format!("{p}.img_mlp.gate_layer.weight"), [ff, d], &diag(ff, d, 0.1 + 0.02 * layer as f32)).unwrap();
            store.insert_bf16(DIT_SLOT, format!("{p}.img_mlp.proj.weight"), [ff, d], &diag(ff, d, 0.1 + 0.02 * layer as f32)).unwrap();
            store.insert_bf16(DIT_SLOT, format!("{p}.img_mlp.out.weight"), [d, ff], &diag(d, ff, 0.1 + 0.02 * layer as f32)).unwrap();
        }
        for step in 0..4 {
            // Distinct per-step PDD heads prove resumed `st.index()` selects the exact right head!
            let s = 0.15 + (step as f32) * 0.07;
            store.insert_bf16(PDD_SLOT, format!("pdd_head.{step}.weight"), [in_c, d], &diag(in_c, d, s)).unwrap();
        }
        (cfg, store)
    }

    #[test]
    fn a_paused_picture_goes_on_the_way_it_began() {
        let (cfg, store) = make_tiny_qwen2_2layer_fixture();
        let mut host = HostAuthorSession::open_cpu(Engine::cpu(SmArch::Sm89), store)
            .unwrap()
            .with_default_slot(DIT_SLOT)
            .with_slot_config_json(DIT_SLOT, json!(cfg))
            .with_slot_config_json(VAE_SLOT, json!(QwenImage21VaeConfig::default()));
        let asked = json!({"prompt": "fox", "width": 64, "height": 64, "seed": 42});
        let asked = package().prepare_invocation("generate", asked, &PrepareMeta::default(), None).unwrap();
        let layout = asked.prepared_state::<Qwen2ResolvedLayout>().unwrap().as_ref().clone();
        for by_block in [false, true] {
            let meta = Qwen2ResumeMeta {
                seed: 42,
                eff_w: 64,
                eff_h: 64,
                turbo: false,
                text_seq_len: 3,
                has_padded_tokens: false,
                ref_grids: vec![],
                ref_spatial_offsets: vec![],
                ref_compressed_coords: None,
                by_block,
            };
            let mut first = StepCheckpointWriter::new(QWEN2_CHECKPOINT_KIND, 1, 40, meta);
            first.push_host_tensor("latent", HostTensor::from_f32(&[0.25; 64], [1, 16, 4]).unwrap()).unwrap();
            let prompt = HostTensor::from_f32_as(&[1.0; 12], [1, 3, 4], DType::Bf16).unwrap();
            first.push_host_tensor("prompt_embeds", prompt).unwrap();
            first.push_opt_host_tensor("ref_latents", None).unwrap();
            first.push_opt_bool_mask("image_pad_mask", None).unwrap();
            first.push_outpaint_artifacts(None, None).unwrap();
            let state = Some(Arc::from(first.finish().unwrap()));
            let mut harness = LocalRunHarness::new();
            let gate = StepYieldGate::new_arc();
            harness.yield_gate = Some(Arc::clone(&gate));
            let mut env = harness.env().with_invoke_meta(InvokeMeta { resume_checkpoint: state, ..Default::default() });
            let of_run = layout.clone();
            let paused = host.run_request(&mut env, 1, move |req| {
                Box::pin(async move {
                    gate.request_clean_yield();
                    run_qwen2_entrypoint(req, &of_run).await
                })
            });
            let state = match paused {
                Err(ModelError::Paused { state: Some(state), .. }) => state,
                other => panic!("{:?}", other.err()),
            };
            let second = decode_qwen2_resume_checkpoint(state.bytes(), &layout, &cfg, 64, 64, 16, 40).unwrap();
            assert_eq!((second.next_step, second.meta.by_block), (2, by_block));
        }
    }

    #[test]
    fn qwen2_sample_resumable_pause_and_resume_is_bit_exact_for_base_and_turbo_pdd() {
        let (cfg, store) = make_tiny_qwen2_2layer_fixture();
        let (in_c, ctx_c) = (4usize, 4usize);

        let prompt_ht = HostTensor::from_f32_as(
            &[0.5, -0.25, 0.75, 0.1, -0.3, 0.4, 0.2, -0.6, 0.15, -0.45, 0.35, 0.25],
            [1, 3, ctx_c],
            DType::Bf16,
        )
        .unwrap();
        let ref_ht = HostTensor::from_f32_as(
            &[0.2, 0.4, -0.1, 0.3, -0.2, 0.1, 0.5, -0.4, 0.3, -0.1, 0.2, 0.6, 0.1, 0.2, -0.3, 0.4],
            [1, 4, in_c],
            DType::Bf16,
        )
        .unwrap();
        let init_ht = HostTensor::from_f32(
            &[0.8, -0.4, 0.2, 1.1, -0.7, 0.3, -0.9, 0.5, 0.1, 0.6, -0.2, 0.4, -0.5, 0.9, 0.3, -0.8],
            [1, 4, in_c],
        )
        .unwrap();
        let sigmas = [1.0_f64, 0.75, 0.5, 0.25, 0.0];

        let run_segment = |host: &mut HostAuthorSession,
                           by_block: bool,
                           turbo: bool,
                           resume: Option<Vec<u8>>,
                           pause_after: Option<usize>|
         -> std::result::Result<Vec<f32>, (usize, usize, Vec<u8>)> {
            let mut harness = LocalRunHarness::new();
            let gate = StepYieldGate::new_arc();
            if pause_after.is_some() {
                harness.yield_gate = Some(Arc::clone(&gate));
            }
            let meta = InvokeMeta {
                resume_checkpoint: resume.map(Arc::from),
                ..Default::default()
            };
            let mut env = harness.env().with_invoke_meta(meta);
            let cfg_c = cfg.clone();
            let prompt_c = prompt_ht.clone();
            let ref_c = ref_ht.clone();
            let init_c = init_ht.clone();
            let gate_c = Arc::clone(&gate);
            let res = host.run_request(&mut env, 4, move |req| {
                Box::pin(async move {
                    let sampler = Sampler::new(
                        SamplerKind::Euler,
                        Grid::sigmas(sigmas.iter().map(|&s| s as f32).collect(), SigmaSpace::Flow)?,
                        PredictionKind::Velocity,
                    )?;
                    let (start_step, pe, rl, lat, ref_grids, ref_comp_coords, by_block, img_pad_mask) =
                        if let Some(raw) = req.resume_checkpoint().map(|b| b.to_vec()) {
                            let mut ck = StepCheckpointReader::<Qwen2ResumeMeta>::open(
                                &raw,
                                QWEN2_CHECKPOINT_KIND,
                                4,
                            )?;
                            assert_eq!(ck.meta.turbo, turbo);
                            let pe_ht = ck.take_host_tensor("prompt_embeds", &[1, 3, ctx_c], TensorDtypeCheck::AnyFloat)?;
                            let rl_ht = ck.take_host_tensor("ref_latents", &[1, 4, in_c], TensorDtypeCheck::AnyFloat)?;
                            let lat_ht = ck.take_host_tensor("latent", &[1, 4, in_c], TensorDtypeCheck::Exact(DType::F32))?;
                            let mask = ck.take_bool_mask("image_pad_mask", 3)?;
                            let ns = ck.next_step;
                            let meta = ck.finish()?;
                            (
                                ns,
                                req.import(pe_ht).await?,
                                Some(req.import(rl_ht).await?),
                                req.import(lat_ht).await?,
                                meta.ref_grids,
                                meta.ref_compressed_coords,
                                meta.by_block,
                                mask,
                            )
                        } else {
                            (
                                0usize,
                                req.import(prompt_c).await?,
                                Some(req.import(ref_c).await?),
                                req.import(init_c).await?,
                                vec![(2u32, 2u32)],
                                None,
                                by_block,
                                Some(vec![false, true, false]),
                            )
                        };

                    let joint = build_joint_layout_with_compressed_refs(
                        3,
                        (2, 2),
                        &ref_grids,
                        &[],
                        ref_comp_coords.as_deref(),
                        img_pad_mask.as_deref(),
                        false,
                        cfg_c.axes_dims_rope,
                    )
                    .map_err(|e| AuthorError::InvalidOp { op: "joint".into(), detail: e.to_string() })?;

                    if let Some(target_pause) = pause_after {
                        // Trigger clean yield immediately if we want to pause after `start_step + 1` == `target_pause`.
                        if target_pause == start_step + 1 {
                            gate_c.request_clean_yield();
                        }
                    }
                    let policy = Qwen2PrefixOptPolicy::for_profile(InferenceProfile::Quality);
                    let (refs, pdd) = (rl.as_ref(), turbo.then_some(4usize));
                    match denoise(
                        req, &cfg_c, &joint, &pe, refs, lat, &sigmas, &sampler, start_step, pdd, &policy, by_block,
                    )
                    .await?
                    {
                        Qwen2DenoiseOutcome::Completed { latent, whole, .. } => {
                            assert_eq!(whole, !by_block);
                            req.readback(&latent).await?.to_f32()
                        }
                        Qwen2DenoiseOutcome::Paused {
                            latent,
                            whole,
                            next_step,
                            total_steps,
                        } => {
                            assert_eq!(whole, !by_block);
                            let meta = Qwen2ResumeMeta {
                                seed: 42,
                                eff_w: 32,
                                eff_h: 32,
                                turbo,
                                text_seq_len: 3,
                                has_padded_tokens: false,
                                ref_grids,
                                ref_spatial_offsets: vec![],
                                ref_compressed_coords: ref_comp_coords,
                                by_block,
                            };
                            let mut w = StepCheckpointWriter::new(
                                QWEN2_CHECKPOINT_KIND,
                                next_step,
                                total_steps,
                                meta,
                            );
                            w.push_tensor(req, "latent", &latent).await?;
                            w.push_tensor(req, "prompt_embeds", &pe).await?;
                            w.push_opt_tensor(req, "ref_latents", rl.as_ref()).await?;
                            w.push_opt_bool_mask("image_pad_mask", img_pad_mask.as_deref())?;
                            match w.finish_paused(req)? {}
                        }
                    }
                })
            });
            match res {
                Ok(v) => Ok(v),
                Err(ModelError::Paused {
                    state: Some(state),
                    next_step,
                    total_steps,
                }) => Err((next_step, total_steps, state.bytes().to_vec())),
                Err(other) => panic!("unexpected error: {other:?}"),
            }
        };

        let mut host = HostAuthorSession::open_cpu(Engine::cpu(SmArch::Sm89), store)
            .unwrap()
            .with_default_slot(DIT_SLOT);
        for (turbo, by_block) in [(false, false), (true, false), (false, true), (true, true)] {
            let uninterrupted = run_segment(&mut host, by_block, turbo, None, None).unwrap();
            // Double pause (0 -> 1 -> 2 -> 4) exercising both base proj_out and distinct PDD heads!
            let (ns1, tot1, ckpt1) = run_segment(&mut host, by_block, turbo, None, Some(1)).unwrap_err();
            assert_eq!((ns1, tot1), (1, 4));
            let (ns2, tot2, ckpt2) = run_segment(&mut host, !by_block, turbo, Some(ckpt1), Some(2)).unwrap_err();
            assert_eq!((ns2, tot2), (2, 4));
            // A paused picture says itself how it goes on.
            let resumed = run_segment(&mut host, !by_block, turbo, Some(ckpt2), None).unwrap();
            assert_eq!(
                resumed.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                uninterrupted.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "qwen-image-2 (turbo={turbo}, by_block={by_block}) double pause+resume must be bit-exact"
            );
        }
    }

    #[test]
    fn a_picture_that_has_no_room_as_a_whole_is_made_block_by_block() {
        let (cfg, store) = make_tiny_qwen2_2layer_fixture();
        let (side, sigmas) = (24_u32, [1.0_f64, 0.5, 0.0]);
        let refs = (side * side) as usize;
        let wave = |n: usize| (0..n).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect::<Vec<f32>>();
        let mut pads = vec![true; refs / 4 + 2];
        (pads[0], pads[refs / 4 + 1]) = (false, false);
        let made = |limit: u64| {
            let mut host = HostAuthorSession::open_for_cpu_test(Engine::cpu(SmArch::Sm89), Some(limit), Arc::clone(&store))
                .unwrap()
                .with_default_slot(DIT_SLOT);
            let mut harness = LocalRunHarness::new();
            harness.weights.insert_resource(VRAM_CAP_BYTES_RESOURCE_KEY, Arc::new(limit));
            let (cfg, pads) = (cfg.clone(), pads.clone());
            host.run_request(&mut harness.env(), 1, move |req| {
                Box::pin(async move {
                    let sampler = Sampler::new(
                        SamplerKind::Euler,
                        Grid::sigmas(sigmas.iter().map(|&s| s as f32).collect(), SigmaSpace::Flow)?,
                        PredictionKind::Velocity,
                    )?;
                    let text = pads.len();
                    let prompt = req.import(HostTensor::from_f32_as(&wave(text * 4), [1, text, 4], DType::Bf16)?).await?;
                    let refs = req.import(HostTensor::from_f32_as(&wave(refs * 4), [1, refs, 4], DType::Bf16)?).await?;
                    let latent = req.import(HostTensor::from_f32(&wave(16), [1, 4, 4])?).await?;
                    let grids = [(side, side)];
                    let joint =
                        crate::build_joint_layout(text, (2, 2), &grids, Some(&pads), false, cfg.axes_dims_rope).unwrap();
                    // In BF16 both ways make the same picture.
                    let policy = Qwen2PrefixOptPolicy::for_profile(InferenceProfile::Exact);
                    match denoise(
                        req, &cfg, &joint, &prompt, Some(&refs), latent, &sigmas, &sampler, 0, None, &policy, false,
                    )
                    .await?
                    {
                        Qwen2DenoiseOutcome::Completed { latent, whole, .. } => {
                            Ok((whole, req.readback(&latent).await?.to_f32()?))
                        }
                        Qwen2DenoiseOutcome::Paused { .. } => unreachable!(),
                    }
                })
            })
        };
        // The least limit that has room for the whole.
        let (mut too_little, mut enough) = (0, 64 << 20);
        let (whole, picture) = made(enough).unwrap();
        assert!(whole);
        while enough - too_little > 1 {
            let limit = (too_little + enough) / 2;
            match made(limit) {
                Ok((true, same)) => {
                    assert_eq!(same, picture);
                    enough = limit;
                }
                _ => too_little = limit,
            }
        }
        let (whole, same) = made(too_little).unwrap_or_else(|err| panic!("at {too_little} bytes: {err}"));
        assert!(!whole);
        assert_eq!(same, picture);
    }

    #[test]
    fn qwen2_kv_cache_matches_across_all_three_tiers_fp8_bf16_and_spatial_ref_compression() {
        let (cfg, store) = make_tiny_qwen2_2layer_fixture();
        let (in_c, ctx_c) = (4usize, 4usize);
        let prompt_ht = HostTensor::from_f32_as(
            &[0.5, -0.25, 0.75, 0.1, -0.3, 0.4, 0.2, -0.6, 0.15, -0.45, 0.35, 0.25],
            [1, 3, ctx_c],
            DType::Bf16,
        )
        .unwrap();
        let ref_ht = HostTensor::from_f32_as(
            &[0.2, 0.4, -0.1, 0.3, -0.2, 0.1, 0.5, -0.4, 0.3, -0.1, 0.2, 0.6, 0.1, 0.2, -0.3, 0.4],
            [1, 4, in_c],
            DType::Bf16,
        )
        .unwrap();
        let init_ht = HostTensor::from_f32(
            &[0.8, -0.4, 0.2, 1.1, -0.7, 0.3, -0.9, 0.5, 0.1, 0.6, -0.2, 0.4, -0.5, 0.9, 0.3, -0.8],
            [1, 4, in_c],
        )
        .unwrap();
        let sigmas = [1.0_f64, 0.6, 0.2, 0.0];
        let mut host = HostAuthorSession::open_cpu(Engine::cpu(SmArch::Sm89), store)
            .unwrap()
            .with_default_slot(DIT_SLOT);

        let run_case = |host: &mut HostAuthorSession,
                        by_block: bool,
                        storage: KvStorageDType,
                        kv_policy: KvResidencyPolicy,
                        encrypt_disk: bool|
         -> (Vec<f32>, KvCacheStats) {
            let tmp = tempfile::tempdir().unwrap();
            let mut harness = LocalRunHarness::new();
            let mut env = harness.env().with_work_dir(tmp.path());
            let cfg_c = cfg.clone();
            let prompt_c = prompt_ht.clone();
            let ref_c = ref_ht.clone();
            let init_c = init_ht.clone();
            let policy = Qwen2PrefixOptPolicy {
                kv_storage_dtype: storage,
                kv_policy,
                kv_encrypt_disk: encrypt_disk,
                spatial_prune: None,
                spatial_prune_min_refs: 2,
                protect_edit_target_ref: true,
            };
            let out = host
                .run_request(&mut env, 3, move |req| {
                    Box::pin(async move {
                        let sampler = Sampler::new(
                            SamplerKind::Euler,
                            Grid::sigmas(sigmas.iter().map(|&s| s as f32).collect(), SigmaSpace::Flow)?,
                            PredictionKind::Velocity,
                        )?;
                        let pe = req.import(prompt_c).await?;
                        let rl = req.import(ref_c).await?;
                        let lat = req.import(init_c).await?;
                        let joint = build_joint_layout_with_compressed_refs(
                            3,
                            (2, 2),
                            &[(2, 2)],
                            &[],
                            None,
                            Some(&[false, true, false]),
                            false,
                            cfg_c.axes_dims_rope,
                        )
                        .map_err(|e| AuthorError::InvalidOp { op: "joint".into(), detail: e.to_string() })?;
                        match denoise(
                            req, &cfg_c, &joint, &pe, Some(&rl), lat, &sigmas, &sampler, 0, None, &policy, by_block,
                        )
                        .await?
                        {
                            Qwen2DenoiseOutcome::Completed { latent, kv_stats, .. } => {
                                Ok((req.readback(&latent).await?.to_f32()?, kv_stats.unwrap_or_default()))
                            }
                            Qwen2DenoiseOutcome::Paused { .. } => unreachable!(),
                        }
                    })
                })
                .unwrap();
            // Ephemeral Tier 2 disk subdir MUST be cleaned up automatically when KvCache drops!
            assert_eq!(std::fs::read_dir(tmp.path()).unwrap().count(), 0);
            out
        };

        let (bf16_vram, st_bf16_vram) =
            run_case(&mut host, true, KvStorageDType::Bf16, KvResidencyPolicy::ForceVram, false);
        let (bf16_host, st_bf16_host) =
            run_case(&mut host, true, KvStorageDType::Bf16, KvResidencyPolicy::ForceHost, false);
        let (bf16_disk, st_bf16_disk) =
            run_case(&mut host, true, KvStorageDType::Bf16, KvResidencyPolicy::ForceDisk, true);
        assert_eq!(st_bf16_vram.vram_layers, 2);
        assert_eq!(st_bf16_host.host_layers, 2);
        assert_eq!(st_bf16_disk.disk_layers, 2);
        assert!(st_bf16_host.prefetch_hits >= 6 && st_bf16_host.prefetch_misses == 0);
        assert!(st_bf16_disk.prefetch_hits >= 6 && st_bf16_disk.prefetch_misses == 0);
        assert_eq!(bf16_vram, bf16_host, "BF16 Tier 1 Host must be bit-exact to Tier 0 VRAM");
        assert_eq!(bf16_vram, bf16_disk, "BF16 Tier 2 Disk must be bit-exact to Tier 0 VRAM");
        // The policy is for what the card can't hold.
        let (whole, _) = run_case(&mut host, false, KvStorageDType::Fp8E4m3, KvResidencyPolicy::ForceDisk, true);
        assert_eq!(bf16_vram, whole, "block by block is the same computation");

        let (fp8_vram, st_fp8_vram) =
            run_case(&mut host, true, KvStorageDType::Fp8E4m3, KvResidencyPolicy::ForceVram, false);
        let (fp8_host, st_fp8_host) =
            run_case(&mut host, true, KvStorageDType::Fp8E4m3, KvResidencyPolicy::ForceHost, false);
        let (fp8_disk, st_fp8_disk) =
            run_case(&mut host, true, KvStorageDType::Fp8E4m3, KvResidencyPolicy::ForceDisk, true);
        assert_eq!(st_fp8_vram.vram_layers, 2);
        assert_eq!(st_fp8_host.host_layers, 2);
        assert_eq!(st_fp8_disk.disk_layers, 2);
        assert!(st_fp8_host.prefetch_hits >= 6 && st_fp8_host.prefetch_misses == 0);
        assert!(st_fp8_disk.prefetch_hits >= 6 && st_fp8_disk.prefetch_misses == 0);
        assert_eq!(fp8_vram, fp8_host, "FP8 Tier 1 Host must be bit-exact to Tier 0 VRAM");
        assert_eq!(fp8_vram, fp8_disk, "FP8 Tier 2 Disk must be bit-exact to Tier 0 VRAM");
        let max_fp8_diff = fp8_vram
            .iter()
            .zip(bf16_vram.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_fp8_diff < 0.05,
            "FP8 3-tier KvCache output drifted too far from BF16 baseline: max_diff={max_fp8_diff}"
        );

        // End-to-end Phase 2 spatial reference compression wiring test (2 refs: protected <image1>
        // + white-canvas character sheet <image2> -> <image2> compresses cleanly while <image1>
        // stays 100% uncompressed, and denoises cleanly through KvCache!).
        let mut harness = LocalRunHarness::new();
        let mut env = harness
            .env()
            .with_policies(InferenceProfile::Fast, None, strassen::adapter::QuantPolicy::default());
        let cfg_c = cfg.clone();
        let init_c = init_ht.clone();
        let (stats, out_f32) = host
            .run_request(&mut env, 2, move |req| {
                Box::pin(async move {
                    assert_eq!(req.inference_profile(), InferenceProfile::Fast);
                    let policy = Qwen2PrefixOptPolicy::for_profile(req.inference_profile());
                    assert!(policy.spatial_prune.is_some());

                    // 1 text + ref1 (2×2 = 1 slot) + 1 text + ref2 (6×6 = 9 slots) + 1 text = 13 prompt tokens.
                    let mut mask = vec![false; 13];
                    mask[1] = true; // ref1: 2×2
                    for slot in &mut mask[3..12] {
                        *slot = true; // ref2: 6×6 = 36 tokens = 9 VLM slots
                    }
                    let pe_vals: Vec<f32> = (0..13 * ctx_c).map(|i| ((i % 7) as f32 - 3.0) * 0.15).collect();
                    let pe = req.import(HostTensor::from_f32_as(&pe_vals, [1, 13, ctx_c], DType::Bf16)?).await?;

                    // ref1 (2×2): protected edit target.
                    let r1_ht = HostTensor::from_f32_as(&vec![0.5_f32; 4 * in_c], [1, 4, in_c], DType::Bf16)?;
                    // ref2 (6×6 = 36 tokens): blank white margin + sharp 2×2 central subject at (2..4, 2..4).
                    let mut r2_vals = Vec::with_capacity(36 * in_c);
                    for y in 0..6 {
                        for x in 0..6 {
                            for d in 0..in_c {
                                if (2..4).contains(&y) && (2..4).contains(&x) {
                                    r2_vals.push(if (y + x + d).is_multiple_of(2) { 1.5 } else { -1.5 });
                                } else {
                                    r2_vals.push(2.0);
                                }
                            }
                        }
                    }
                    let r2_ht = HostTensor::from_f32_as(&r2_vals, [1, 36, in_c], DType::Bf16)?;
                    let enc_refs = vec![req.import(r1_ht).await?, req.import(r2_ht).await?];
                    let ref_grids = vec![(2u32, 2u32), (6u32, 6u32)];

                    assert_eq!(
                        Qwen2PrefixOptPolicy::for_profile(InferenceProfile::Exact).spatial_prune,
                        None
                    );
                    let quality_policy = Qwen2PrefixOptPolicy::for_profile(InferenceProfile::Quality);
                    assert_eq!(quality_policy.spatial_prune, None);
                    let quality_policy = Qwen2PrefixOptPolicy { spatial_prune: Some(SpatialRefPruneConfig::conservative()), ..quality_policy };

                    // Exercise RGB-guided wiring (`Some(&rgb_guides)`) with noisy unit-variance
                    // latents (where `None` drops 0 tokens).
                    let noisy_r1_vals: Vec<f32> = (0..4 * in_c)
                        .map(|i| (((i * 37 + 11) % 23) as f32 / 11.5) - 1.0)
                        .collect();
                    let noisy_r2_vals: Vec<f32> = (0..36 * in_c)
                        .map(|i| (((i * 53 + 17) % 29) as f32 / 14.5) - 1.0)
                        .collect();
                    let noisy_r1_t = req.import(HostTensor::from_f32_as(&noisy_r1_vals, [1, 4, in_c], DType::Bf16)?).await?;
                    let noisy_r2_t = req.import(HostTensor::from_f32_as(&noisy_r2_vals, [1, 36, in_c], DType::Bf16)?).await?;
                    let r1_rgba = vec![128u8; (2 * 8) * (2 * 8) * 4];
                    let mut r2_rgba = vec![255u8; (6 * 8) * (6 * 8) * 4];
                    for py in 0..(6 * 8) {
                        for px in 0..(6 * 8) {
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
                    let rgb_guides = vec![
                        SpatialRgbGuide::from_rgba8_for_vae(&r1_rgba, 16, 16, 4, 2, 2)
                            .map_err(|e| AuthorError::InvalidOp { op: "rgb_guide_r1".into(), detail: e.to_string() })?,
                        SpatialRgbGuide::from_rgba8_for_vae(&r2_rgba, 48, 48, 4, 6, 6)
                            .map_err(|e| AuthorError::InvalidOp { op: "rgb_guide_r2".into(), detail: e.to_string() })?,
                    ];
                    let (_, _, noisy_none_stats) = compress_staged_ref_latents(
                        req,
                        vec![noisy_r1_t.clone(), noisy_r2_t.clone()],
                        &ref_grids,
                        None,
                        in_c,
                        StagedRefLatentRank::Rank3Batch1,
                        true,
                        None,
                        quality_policy.spatial_prune_min_refs,
                        quality_policy.spatial_prune.as_ref(),
                        "qwen_image_2::spatial_prune",
                    )
                    .await?;
                    assert_eq!(noisy_none_stats.refs_compressed, 0, "noisy latents without RGB guide must drop 0");
                    let (_, lone_coords, _) = compress_staged_ref_latents(
                        req,
                        vec![noisy_r2_t.clone()],
                        &ref_grids[1..],
                        Some(&rgb_guides[1..]),
                        in_c,
                        StagedRefLatentRank::Rank3Batch1,
                        false,
                        None,
                        quality_policy.spatial_prune_min_refs,
                        quality_policy.spatial_prune.as_ref(),
                        "qwen_image_2::spatial_prune",
                    )
                    .await?;
                    assert!(lone_coords.is_none(), "a lone reference stays whole");
                    let (_, rgb_comp_coords, rgb_stats) = compress_staged_ref_latents(
                        req,
                        vec![noisy_r1_t, noisy_r2_t],
                        &ref_grids,
                        Some(&rgb_guides),
                        in_c,
                        StagedRefLatentRank::Rank3Batch1,
                        true, // protect <image1>
                        None,
                        quality_policy.spatial_prune_min_refs,
                        quality_policy.spatial_prune.as_ref(),
                        "qwen_image_2::spatial_prune",
                    )
                    .await?;
                    assert_eq!(rgb_stats.refs_compressed, 1);
                    assert_eq!(rgb_stats.tokens_before, 40);
                    assert!(rgb_stats.tokens_after < 28, "expected RGB-guided ref2 compression, got {}", rgb_stats.tokens_after);
                    let rgb_comp = rgb_comp_coords.as_ref().expect("RGB-guided ref2 must be compressed");
                    assert!(rgb_comp[0].is_none(), "protected <image1> must stay uncompressed");
                    assert!(rgb_comp[1].is_some(), "RGB-guided <image2> must be spatially compressed");

                    let (enc_refs, comp_coords, sp_stats) = compress_staged_ref_latents(
                        req,
                        enc_refs,
                        &ref_grids,
                        None,
                        in_c,
                        StagedRefLatentRank::Rank3Batch1,
                        true, // protect <image1>
                        None,
                        policy.spatial_prune_min_refs,
                        policy.spatial_prune.as_ref(),
                        "qwen_image_2::spatial_prune",
                    )
                    .await?;
                    assert_eq!(sp_stats.refs_compressed, 1);
                    assert_eq!(sp_stats.tokens_before, 40);
                    assert!(sp_stats.tokens_after < 25, "expected blank-margin ref2 to compress significantly, got {}", sp_stats.tokens_after);
                    let comp = comp_coords.as_ref().expect("ref2 must be compressed");
                    assert!(comp[0].is_none(), "protected <image1> must stay uncompressed");
                    assert!(comp[1].is_some(), "<image2> must be spatially compressed");

                    let ref_latents = concat_optional_tensors(req, enc_refs, 1).await?;
                    let joint = build_joint_layout_with_compressed_refs(
                        13,
                        (2, 2),
                        &ref_grids,
                        &[],
                        comp_coords.as_deref(),
                        Some(&mask),
                        false,
                        cfg_c.axes_dims_rope,
                    )
                    .map_err(|e| AuthorError::InvalidOp { op: "joint".into(), detail: e.to_string() })?;
                    assert_eq!(joint.reference_tokens, sp_stats.tokens_after);

                    let sampler = Sampler::new(
                        SamplerKind::Euler,
                        Grid::sigmas(vec![1.0, 0.5, 0.0], SigmaSpace::Flow)?,
                        PredictionKind::Velocity,
                    )?;
                    let lat = req.import(init_c).await?;
                    match denoise(
                        req,
                        &cfg_c,
                        &joint,
                        &pe,
                        ref_latents.as_ref(),
                        lat,
                        &[1.0, 0.5, 0.0],
                        &sampler,
                        0,
                        None,
                        &policy,
                        false,
                    )
                    .await?
                    {
                        Qwen2DenoiseOutcome::Completed { latent, .. } => {
                            Ok((sp_stats, req.readback(&latent).await?.to_f32()?))
                        }
                        Qwen2DenoiseOutcome::Paused { .. } => unreachable!(),
                    }
                })
            })
            .unwrap();
        assert_eq!(stats.refs_compressed, 1);
        assert!(out_f32.iter().all(|v| v.is_finite()));

        // Verify `req.slot_weight_bytes(DIT_SLOT)` + `qwen2_kv_cache_working_bytes` accurately
        // distinguishes BF16 vs INT8 footprints and `memory_phase` honors `hw_budget.vram_cap_bytes`.
        let base = QwenImage2Config::base_21();
        let w_int8 = qwen2_kv_cache_working_bytes(8 * (1u64 << 30), &base, 16_384, 4_096);
        let w_bf16 = qwen2_kv_cache_working_bytes(15 * (1u64 << 30), &base, 16_384, 4_096);
        assert!(w_bf16 > w_int8 + 7 * (1u64 << 30), "BF16 working bytes ({w_bf16}) must exceed INT8 ({w_int8}) by >7 GiB");
        assert!(w_int8 > 6 * (1u64 << 30), "INT8 working bytes must exceed 6 GiB cap so KV spills off VRAM");

        let cap = 6 * (1u64 << 30);
        let (mut capped_host, _) = make_cpu_host_with_proj(Some(cap));
        let mut h2 = LocalRunHarness::new();
        let mut env2 = h2.env().with_invoke_meta(InvokeMeta {
            vram_cap_bytes: Some(cap),
            ..Default::default()
        });
        let (snap, slot_bytes) = capped_host
            .run_request(&mut env2, 1, |req| {
                Box::pin(async move {
                    req.sync_compute()?;
                    Ok((req.memory_phase(MemoryPhase::Inspect), req.slot_weight_bytes(DIT_SLOT)?))
                })
            })
            .unwrap();
        assert_eq!(snap.vram_budget_bytes, cap);
        assert!(slot_bytes > 0, "mounted DIT_SLOT must report positive exact weight bytes");
    }

    #[test]
    fn qwen_image_2_text_encode_request_formats_empty_prompt_with_sys_prefix() {
        let req = qwen_image_2_text_encode_request("", Vec::new(), 0, Some(3584));
        let expected = format_qwen_image_2_prompt("", 0);
        assert_eq!(req.prompt, expected);
        assert!(
            req.prompt.starts_with(QWEN_IMAGE_2_SYS_PREFIX),
            "empty prompt must still carry QWEN_IMAGE_2_SYS_PREFIX so drop_prefix matches"
        );
        assert!(
            req.prompt.len() > QWEN_IMAGE_2_SYS_PREFIX.len(),
            "formatted empty prompt must have user/assistant tokens beyond drop_prefix"
        );
        assert_eq!(req.drop_prefix.as_deref(), Some(QWEN_IMAGE_2_SYS_PREFIX));
        assert_eq!(req.drop_idx, 0);
        assert_eq!(req.expected_hidden_dim, Some(3584));
    }

    #[test]
    fn headlock_multi_ref_edit_frame_keeps_clean_unpadded_image1_without_white_slab_while_pure_outpaint_keeps_white_pad() {
        use cozy_plugin_spec::ResolvedStagedMedia;
        use strassen_model::diffusion::prepare_image_reference_rgba;

        let pkg = package();
        let meta = PrepareMeta::default();
        let headlock_frame = EditFrame::rect(-0.0954, 0.0, 1.5155, 0.9354);
        let pure_frame = headlock_frame.with_preserve_interior(true);
        let frame_json = json!({
            "x": headlock_frame.x,
            "y": headlock_frame.y,
            "w": headlock_frame.w,
            "h": headlock_frame.h,
        });
        let pure_frame_json = json!({
            "x": pure_frame.x,
            "y": pure_frame.y,
            "w": pure_frame.w,
            "h": pure_frame.h,
            "preserve_interior": true,
        });
        let make_staged = |entries: &[(&str, u32, u32)]| -> StagedInputs {
            let mut staged = StagedInputs::default();
            for (idx, &(id, w, h)) in entries.iter().enumerate() {
                let mut item = ResolvedStagedMedia::from_path(
                    id,
                    MediaKind::Image,
                    std::path::PathBuf::from(format!("/virtual/{id}.png")),
                );
                item.width = Some(w);
                item.height = Some(h);
                item.sha256 = Some(format!("{:064x}", idx + 1));
                staged.insert(item);
            }
            staged
        };

        // Solid green portrait source (`100x160`): any accidental `OutpaintFill::White` slab
        // will immediately show up as pure `[255, 255, 255]` pixels!
        let (sw, sh) = (100u32, 160u32);
        let green_rgba = [20u8, 200, 20, 255].repeat((sw * sh) as usize);

        // 1. Exact `headlock.27` 4-ref Character swap with outpaint `edit_frame`:
        //    ZERO white padding slabs, ZERO pixel paste, portrait aspect preserved on `<image1>`.
        let staged_4 = make_staged(&[
            ("hold", sw, sh),
            ("char_face", 1024, 1024),
            ("char_body", 1024, 1536),
            ("sophia", 1024, 1024),
        ]);
        let swap_prompt = "Edit <image1> to replace the seated woman with <image2> and <image3> and the standing woman with <image4> in a dark stone dungeon.";
        let hints_4 = pkg
            .prepare_invocation(
                "image",
                json!({
                    "prompt": {
                        "text": swap_prompt,
                        "references": [
                            {"key": "hold", "type": "image", "file": "hold", "role": "edit"},
                            {"key": "Character face", "type": "image", "file": "char_face", "role": "reference"},
                            {"key": "Character body", "type": "image", "file": "char_body", "role": "reference"},
                            {"key": "sophia", "type": "image", "file": "sophia", "role": "reference"}
                        ]
                    },
                    "aspect_ratio": "1:1",
                    "edit_frame": &frame_json
                }),
                &meta,
                Some(&staged_4),
            )
            .unwrap();
        assert!(hints_4.features.get("edit_preserve").is_none());
        let layout_4 = hints_4.prepared_state::<Qwen2ResolvedLayout>().unwrap();
        let ref0 = &layout_4.references[0];
        assert!(
            ref0.prep_width < ref0.prep_height,
            "unpadded portrait overlap must preserve portrait aspect (got {}x{})",
            ref0.prep_width,
            ref0.prep_height
        );
        // Under `cr-664`, Workflow (2) edit+expand sizes `<image1>` at exact 1:1 overlap scale
        // inside the 4 MP target canvas (1344x2048 on 2048x2048) paired with centered M-RoPE
        // offsets instead of shrinking `<image1>` to 1 MP.
        let expected_p = qwen2_shifted_rope_placement(
            headlock_frame,
            (sw, sh),
            (layout_4.width, layout_4.height),
            QWEN2_VAE_SCALE_FACTOR,
        );
        assert_eq!(
            (ref0.prep_width, ref0.prep_height),
            (expected_p.prep_width, expected_p.prep_height),
            "Workflow (2) edit+expand <image1> must use exact 1:1 overlap scale"
        );
        assert_eq!((ref0.prep_width, ref0.prep_height), (1344, 2048));
        assert_eq!(expected_p.rope_offset_hw, (0, -14));
        let interior_4 = layout_4.has_edit_target
            && is_pure_outpaint(
                layout_4.edit_frame,
                &layout_4.effective_prompt,
                layout_4.references.len(),
            );
        assert!(!interior_4);
        let prep_4 = prepare_image_reference_rgba(
            &green_rgba,
            (sw, sh),
            0,
            &layout_4,
            Some(headlock_frame),
            ImageRefPrepPolicy {
                op_prefix: "qwen_image_2",
                vae_in_channels: 4,
                patch_px: QWEN2_VAE_SCALE_FACTOR,
                outpaint_fill: QWEN2_OUTPAINT_FILL,
                outpaint_blend: OutpaintBlendMode::None,
                allow_outpaint_padding: false,
                allow_pixel_preserve: false,
                unpadded_outpaint_placement: false,
                stage_vlm_media: true,
            },
            |_| Ok((ref0.prep_width, ref0.prep_height)),
            |rgba, (w, h)| {
                let (r_rgba, r_rgb) = resize_rgba8_and_white_rgb8(
                    rgba, w, h, ref0.prep_width, ref0.prep_height, RoundingMode::TiesToEven, "qwen_image_2",
                )?;
                Ok((r_rgba, Some(r_rgb), ref0.prep_width, ref0.prep_height))
            },
        )
        .unwrap();
        assert!(prep_4.outpaint_mask.is_none());
        assert!(prep_4.edit_source.is_none());
        assert!(
            prep_4.rgba.chunks_exact(4).all(|px| px[1] > 180 && px[0] < 40 && px[2] < 40),
            "4-ref swap must NEVER inject white padding slabs into <image1>"
        );
        assert!(
            prep_4.vlm_rgb.as_ref().unwrap().chunks_exact(3).all(|px| px[1] > 180 && px[0] < 40 && px[2] < 40),
            "4-ref swap must NEVER inject white padding slabs into VLM <image1>"
        );

        // 2. Workflow (1) Pure Outpainting (`preserve_interior: true`) keeps `OutpaintFill::White`
        //    + `PixelPaste` (`cl-1463` intact).
        let staged_1 = make_staged(&[("hold", sw, sh)]);
        let pure_prompt = "Extend <image1> seamlessly beyond the right border, continuing the green studio backdrop.";
        let hints_1 = pkg
            .prepare_invocation(
                "image",
                json!({
                    "prompt": {
                        "text": pure_prompt,
                        "references": [
                            {"key": "hold", "type": "image", "file": "hold", "role": "edit"}
                        ]
                    },
                    "aspect_ratio": "1:1",
                    "edit_frame": &pure_frame_json
                }),
                &meta,
                Some(&staged_1),
            )
            .unwrap();
        assert_eq!(hints_1.features.get("edit_preserve"), Some(&json!(true)));
        let layout_1 = hints_1.prepared_state::<Qwen2ResolvedLayout>().unwrap();
        let ref0_1 = &layout_1.references[0];
        let mut small_layout_1 = (*layout_1).clone();
        small_layout_1.width = 128;
        small_layout_1.height = 128;
        let prep_1 = prepare_image_reference_rgba(
            &green_rgba,
            (sw, sh),
            0,
            &small_layout_1,
            Some(pure_frame),
            ImageRefPrepPolicy {
                op_prefix: "qwen_image_2",
                vae_in_channels: 4,
                patch_px: QWEN2_VAE_SCALE_FACTOR,
                outpaint_fill: QWEN2_OUTPAINT_FILL,
                outpaint_blend: QWEN2_OUTPAINT_BLEND,
                allow_outpaint_padding: true,
                allow_pixel_preserve: true,
                unpadded_outpaint_placement: false,
                stage_vlm_media: true,
            },
            |_| Ok((128, 128)),
            |rgba, (w, h)| {
                let (r_rgba, r_rgb) = resize_rgba8_and_white_rgb8(
                    rgba, w, h, ref0_1.prep_width, ref0_1.prep_height, RoundingMode::TiesToEven, "qwen_image_2",
                )?;
                Ok((r_rgba, Some(r_rgb), ref0_1.prep_width, ref0_1.prep_height))
            },
        )
        .unwrap();
        assert!(prep_1.outpaint_mask.is_some());
        assert!(prep_1.edit_source.is_some());
        // Rightmost column in outpaint margin is solid white (`[255, 255, 255, 255]`).
        let right_px = &prep_1.rgba[(64 * 128 + 127) * 4..(64 * 128 + 127) * 4 + 4];
        assert_eq!(right_px, &[255, 255, 255, 255]);

        // 3. Direct single-ref `role: "reference"` + `edit_frame.preserve_interior: true`
        //    (without `role: "edit"`) also honors Workflow (1) Pure Outpainting consistently.
        let hints_ref = pkg
            .prepare_invocation(
                "image",
                json!({
                    "prompt": {
                        "text": pure_prompt,
                        "references": [
                            {"key": "hold", "type": "image", "file": "hold", "role": "reference"}
                        ]
                    },
                    "aspect_ratio": "1:1",
                    "edit_frame": &pure_frame_json
                }),
                &meta,
                Some(&staged_1),
            )
            .unwrap();
        assert_eq!(hints_ref.features.get("edit_preserve"), Some(&json!(true)));

        // 4. Blank-prompt single-image outpaint (both empty `""` and Canvas bare `"<image1>"`)
        //    auto-enables pure outpainting, stamps `preserve_interior: true` onto the resolved
        //    layout, and supplies a continuation prompt so `OutpaintFill::White` never leaves
        //    white margins blank.
        for blank_text in ["", "<image1>"] {
            let hints_blank = pkg
                .prepare_invocation(
                    "image",
                    json!({
                        "prompt": {
                            "text": blank_text,
                            "references": [
                                {"key": "hold", "type": "image", "file": "hold", "role": "edit"}
                            ]
                        },
                        "aspect_ratio": "1:1",
                        "edit_frame": &frame_json
                    }),
                    &meta,
                    Some(&staged_1),
                )
                .unwrap();
            assert_eq!(hints_blank.features.get("edit_preserve"), Some(&json!(true)));
            let layout_blank = hints_blank.prepared_state::<Qwen2ResolvedLayout>().unwrap();
            assert!(layout_blank.edit_frame.is_some_and(|ef| ef.preserve_interior));
            assert!(layout_blank.effective_prompt.starts_with("Extend <image1> naturally"));
            assert!(is_pure_outpaint(
                layout_blank.edit_frame,
                &layout_blank.effective_prompt,
                layout_blank.references.len()
            ));
        }

        // 5. Multi-ref pure crop (portrait 1000x1600 cropped to landscape 5:4 box) sizes `<image1>`
        //    from the cropped overlap aspect ratio (landscape, <=1.2 MP) so no white letterbox
        //    bars are injected.
        let crop_frame_json = json!({"x": 0.0, "y": 0.25, "w": 1.0, "h": 0.5});
        let staged_crop = make_staged(&[
            ("hold", 1000, 1600),
            ("char_face", 1024, 1024),
        ]);
        let hints_crop = pkg
            .prepare_invocation(
                "image",
                json!({
                    "prompt": {
                        "text": "Replace the subject in <image1> with <image2> in a rainy alley.",
                        "references": [
                            {"key": "hold", "type": "image", "file": "hold", "role": "edit"},
                            {"key": "char_face", "type": "image", "file": "char_face", "role": "reference"}
                        ]
                    },
                    "edit_frame": &crop_frame_json
                }),
                &meta,
                Some(&staged_crop),
            )
            .unwrap();
        let layout_crop = hints_crop.prepared_state::<Qwen2ResolvedLayout>().unwrap();
        let ref0_crop = &layout_crop.references[0];
        assert!(
            ref0_crop.prep_width > ref0_crop.prep_height,
            "multi-ref landscape crop of portrait source must produce landscape <image1> (got {}x{})",
            ref0_crop.prep_width,
            ref0_crop.prep_height
        );
        assert!(
            u64::from(ref0_crop.prep_width) * u64::from(ref0_crop.prep_height) <= 1_200_000,
            "multi-ref pure crop <image1> must stay near 1 MP cap (got {}x{})",
            ref0_crop.prep_width,
            ref0_crop.prep_height
        );
    }

    #[test]
    fn qwen2_entrypoint_pause_resume_preserves_by_block_serialization() {
        let (cfg, store) = make_tiny_qwen2_2layer_fixture();
        let mut host = HostAuthorSession::open_cpu(Engine::cpu(SmArch::Sm89), store)
            .unwrap()
            .with_default_slot(DIT_SLOT)
            .with_slot_config_json(DIT_SLOT, json!(cfg))
            .with_slot_config_json(VAE_SLOT, json!(QwenImage21VaeConfig::default()));
        let asked = json!({"prompt": "fox", "width": 64, "height": 64, "seed": 42});
        let asked = package()
            .prepare_invocation("generate", asked, &PrepareMeta::default(), None)
            .unwrap();
        let layout = asked
            .prepared_state::<Qwen2ResolvedLayout>()
            .unwrap()
            .as_ref()
            .clone();

        for by_block in [false, true] {
            let meta = Qwen2ResumeMeta {
                seed: 42,
                eff_w: 64,
                eff_h: 64,
                turbo: false,
                text_seq_len: 3,
                has_padded_tokens: false,
                ref_grids: vec![],
                ref_spatial_offsets: vec![],
                ref_compressed_coords: None,
                by_block,
            };
            let mut first = StepCheckpointWriter::new(QWEN2_CHECKPOINT_KIND, 1, 40, meta);
            first
                .push_host_tensor("latent", HostTensor::from_f32(&[0.25; 64], [1, 16, 4]).unwrap())
                .unwrap();
            let prompt = HostTensor::from_f32_as(&[1.0; 12], [1, 3, 4], DType::Bf16).unwrap();
            first.push_host_tensor("prompt_embeds", prompt).unwrap();
            first.push_opt_host_tensor("ref_latents", None).unwrap();
            first.push_opt_bool_mask("image_pad_mask", None).unwrap();
            first.push_outpaint_artifacts(None, None).unwrap();
            let state = Some(Arc::from(first.finish().unwrap()));

            let mut harness = LocalRunHarness::new();
            let gate = StepYieldGate::new_arc();
            harness.yield_gate = Some(Arc::clone(&gate));
            let mut env = harness.env().with_invoke_meta(InvokeMeta {
                resume_checkpoint: state,
                ..Default::default()
            });
            let of_run = layout.clone();
            let paused = host.run_request(&mut env, 1, move |req| {
                Box::pin(async move {
                    gate.request_clean_yield();
                    run_qwen2_entrypoint(req, &of_run).await
                })
            });
            let state = match paused {
                Err(ModelError::Paused { state: Some(state), .. }) => state,
                other => panic!("expected paused checkpoint for by_block={by_block}, got: {:?}", other.err()),
            };
            let second =
                decode_qwen2_resume_checkpoint(state.bytes(), &layout, &cfg, 64, 64, 16, 40)
                    .unwrap();
            assert_eq!(second.next_step, 2);
            assert_eq!(
                second.meta.by_block, by_block,
                "real entrypoint pause must preserve by_block={by_block}"
            );
        }
    }

    #[test]
    fn qwen2_resume_checkpoint_handles_legacy_missing_by_block_and_rejects_invalid_compressed_refs() {
        let (cfg, _) = make_tiny_qwen2_2layer_fixture();
        let latent = HostTensor::from_f32(&[0.25_f32; 8], [1, 2, 4]).unwrap();
        let prompt = HostTensor::from_f32_as(&[1.0_f32; 12], [1, 3, 4], DType::Bf16).unwrap();
        let pad_mask = vec![false, true, false];

        // 1. Legacy payload omitting `by_block` and `ref_compressed_coords` defaults cleanly.
        let t2i_layout = package()
            .prepare_invocation(
                "generate",
                json!({"prompt": "fox", "width": 64, "height": 64, "seed": 42}),
                &PrepareMeta::default(),
                None,
            )
            .unwrap()
            .prepared_state::<Qwen2ResolvedLayout>()
            .unwrap()
            .as_ref()
            .clone();
        let mut legacy = StepCheckpointWriter::new(
            QWEN2_CHECKPOINT_KIND,
            2,
            40,
            json!({
                "seed": 42,
                "eff_w": 64,
                "eff_h": 64,
                "turbo": false,
                "text_seq_len": 3,
                "has_padded_tokens": false,
                "ref_grids": []
            }),
        );
        legacy.push_host_tensor("latent", latent.clone()).unwrap();
        legacy.push_host_tensor("prompt_embeds", prompt.clone()).unwrap();
        legacy.push_opt_host_tensor("ref_latents", None).unwrap();
        legacy.push_opt_bool_mask("image_pad_mask", None).unwrap();
        legacy.push_outpaint_artifacts(None, None).unwrap();
        let dec_legacy = decode_qwen2_resume_checkpoint(
            &legacy.finish().unwrap(),
            &t2i_layout,
            &cfg,
            64,
            64,
            2,
            40,
        )
        .unwrap();
        assert!(!dec_legacy.meta.by_block, "missing legacy by_block must default to false");
        assert!(dec_legacy.meta.ref_spatial_offsets.is_empty());
        assert!(dec_legacy.meta.ref_compressed_coords.is_none());

        // Explicit `by_block: true` round-trips through wire serialization.
        let mut block_w = StepCheckpointWriter::new(
            QWEN2_CHECKPOINT_KIND,
            3,
            40,
            Qwen2ResumeMeta {
                seed: 42,
                eff_w: 64,
                eff_h: 64,
                turbo: false,
                text_seq_len: 3,
                has_padded_tokens: false,
                ref_grids: vec![],
                ref_spatial_offsets: vec![],
                ref_compressed_coords: None,
                by_block: true,
            },
        );
        block_w.push_host_tensor("latent", latent.clone()).unwrap();
        block_w.push_host_tensor("prompt_embeds", prompt.clone()).unwrap();
        block_w.push_opt_host_tensor("ref_latents", None).unwrap();
        block_w.push_opt_bool_mask("image_pad_mask", None).unwrap();
        block_w.push_outpaint_artifacts(None, None).unwrap();
        let dec_block = decode_qwen2_resume_checkpoint(
            &block_w.finish().unwrap(),
            &t2i_layout,
            &cfg,
            64,
            64,
            2,
            40,
        )
        .unwrap();
        assert_eq!((dec_block.next_step, dec_block.meta.by_block), (3, true));

        // 2. Compressed-reference validation via shared `validate_compressed_ref_coords(..., 1)`:
        //    zero grids, overflow, length mismatch, empty/excess counts, invalid coords, and
        //    missing/mismatched `ref_latents` tensor all fail closed with InvalidShape.
        let ref_layout = package()
            .prepare_invocation(
                "generate_turbo",
                json!({
                    "prompt": { "text": "edit <ref>", "references": { "ref": "img0" } },
                    "width": 64,
                    "height": 64,
                    "seed": 7
                }),
                &PrepareMeta::default(),
                None,
            )
            .unwrap()
            .prepared_state::<Qwen2ResolvedLayout>()
            .unwrap()
            .as_ref()
            .clone();
        let pack_ref = |ref_grids: Vec<(u32, u32)>,
                        coords: Option<Vec<CompressedRefCoords>>,
                        refs: Option<HostTensor>| {
            let mut w = StepCheckpointWriter::new(
                QWEN2_CHECKPOINT_KIND,
                2,
                4,
                Qwen2ResumeMeta {
                    seed: 7,
                    eff_w: 64,
                    eff_h: 64,
                    turbo: true,
                    text_seq_len: 3,
                    has_padded_tokens: true,
                    ref_grids,
                    ref_spatial_offsets: vec![],
                    ref_compressed_coords: coords,
                    by_block: false,
                },
            );
            w.push_host_tensor("latent", latent.clone()).unwrap();
            w.push_host_tensor("prompt_embeds", prompt.clone()).unwrap();
            w.push_opt_host_tensor("ref_latents", refs).unwrap();
            w.push_opt_bool_mask("image_pad_mask", Some(&pad_mask)).unwrap();
            w.push_outpaint_artifacts(None, None).unwrap();
            w.finish().unwrap()
        };
        let two_tok_refs = HostTensor::from_f32_as(&[0.5_f32; 8], [1, 2, 4], DType::Bf16).unwrap();

        #[derive(Clone, Copy)]
        enum ExpectedErr {
            Shape(&'static str),
            Op(&'static str),
        }

        let invalid_cases: Vec<(&str, ExpectedErr, Vec<u8>)> = vec![
            (
                "zero grid height",
                ExpectedErr::Shape("qwen_image_2::resume_checkpoint"),
                pack_ref(vec![(0, 2)], Some(vec![Some(vec![(0.0, 0.0)])]), Some(two_tok_refs.clone())),
            ),
            (
                "zero grid width",
                ExpectedErr::Shape("qwen_image_2::resume_checkpoint"),
                pack_ref(vec![(2, 0)], Some(vec![Some(vec![(0.0, 0.0)])]), Some(two_tok_refs.clone())),
            ),
            (
                "overflowing grid with compressed coords",
                ExpectedErr::Shape("qwen_image_2::resume_checkpoint"),
                pack_ref(
                    vec![(u32::MAX, u32::MAX)],
                    Some(vec![Some(vec![(0.0, 0.0), (0.5, 0.5)])]),
                    Some(two_tok_refs.clone()),
                ),
            ),
            (
                "ref_compressed_coords len mismatch",
                ExpectedErr::Shape("qwen_image_2::resume_checkpoint"),
                pack_ref(
                    vec![(2, 2)],
                    Some(vec![Some(vec![(0.0, 0.0)]), None]),
                    Some(two_tok_refs.clone()),
                ),
            ),
            (
                "empty compressed coords",
                ExpectedErr::Shape("qwen_image_2::resume_checkpoint"),
                pack_ref(vec![(2, 2)], Some(vec![Some(vec![])]), Some(two_tok_refs.clone())),
            ),
            (
                "compressed coords exceed grid area",
                ExpectedErr::Shape("qwen_image_2::resume_checkpoint"),
                pack_ref(
                    vec![(2, 2)],
                    Some(vec![Some(vec![(0.0, 0.0); 5])]),
                    Some(HostTensor::from_f32_as(&[0.5_f32; 20], [1, 5, 4], DType::Bf16).unwrap()),
                ),
            ),
            (
                "negative coord",
                ExpectedErr::Shape("qwen_image_2::resume_checkpoint"),
                pack_ref(
                    vec![(2, 2)],
                    Some(vec![Some(vec![(-0.1, 0.0), (0.5, 0.5)])]),
                    Some(two_tok_refs.clone()),
                ),
            ),
            (
                "coord at upper y bound",
                ExpectedErr::Shape("qwen_image_2::resume_checkpoint"),
                pack_ref(
                    vec![(2, 2)],
                    Some(vec![Some(vec![(2.0, 0.0), (0.5, 0.5)])]),
                    Some(two_tok_refs.clone()),
                ),
            ),
            (
                "coord at upper x bound",
                ExpectedErr::Shape("qwen_image_2::resume_checkpoint"),
                pack_ref(
                    vec![(2, 2)],
                    Some(vec![Some(vec![(0.0, 2.0), (0.5, 0.5)])]),
                    Some(two_tok_refs.clone()),
                ),
            ),
            (
                "missing ref_latents tensor",
                ExpectedErr::Op("qwen-image-2::resume_checkpoint"),
                pack_ref(
                    vec![(2, 2)],
                    Some(vec![Some(vec![(0.0, 0.0), (0.5, 0.5)])]),
                    None,
                ),
            ),
            (
                "wrong ref_latents token count",
                ExpectedErr::Shape("qwen-image-2::resume_checkpoint"),
                pack_ref(
                    vec![(2, 2)],
                    Some(vec![Some(vec![(0.0, 0.0)])]),
                    Some(two_tok_refs),
                ),
            ),
        ];
        for (label, expected, raw) in invalid_cases {
            let err = decode_qwen2_resume_checkpoint(&raw, &ref_layout, &cfg, 64, 64, 2, 4)
                .err()
                .unwrap_or_else(|| panic!("expected rejection for {label}"));
            match (expected, &err) {
                (ExpectedErr::Shape(exp_op), AuthorError::InvalidShape { op, .. })
                | (ExpectedErr::Op(exp_op), AuthorError::InvalidOp { op, .. })
                    if op == exp_op => {}
                _ => panic!("unexpected error for {label}: {err:?}"),
            }
        }

        // Also directly assert non-finite coords, zero-grid, and 64-bit `checked_add` total
        // token overflow on `validate_compressed_ref_coords` (divisor 1).
        assert!(validate_compressed_ref_coords(&[(0, 2)], &[None], 1).is_err());
        assert!(
            validate_compressed_ref_coords(&[(u32::MAX, u32::MAX), (u32::MAX, u32::MAX)], &[None, None], 1)
                .is_err()
        );
        assert!(validate_compressed_ref_coords(&[(2, 2)], &[Some(vec![(f32::NAN, 0.0)])], 1).is_err());
        assert!(validate_compressed_ref_coords(&[(2, 2)], &[Some(vec![(f32::INFINITY, 0.0)])], 1).is_err());
    }

    #[test]
    fn qwen2_block0_and_block19_qk_norm_outliers_route_to_exact_attention_under_int8_mma() {
        use strassen::adapter::{AttentionBackend, AttentionPolicy, ModelWorkload};
        use strassen::exec::kernels::ExecTarget;
        use strassen::exec::planner::{HardwareBudget, compile_plan_ladder_prepared};
        use strassen::exec::{OpKind, OperandQuantMask, WeightEncoding, bind_cuda_plan};
        use strassen::kernels::QuantLane;

        let cfg = QwenImage2Config::base_21();
        let (d, heads, hd, ff) = (
            cfg.hidden_dim() as usize,
            cfg.num_attention_heads as usize,
            cfg.attention_head_dim as usize,
            cfg.mlp_hidden_dim() as usize,
        );

        // 1. Populate a 32-layer store matching real `Qwen/Qwen-Image-2.1` QK-norm statistics:
        //    blocks 0..18 & 20..31 uniform ~1.8 (absmax 2.5 < 3.0× RMS); block 19 spikes to
        //    `norm_q[73] = 6.469`, `norm_k[73] = 6.438` (~3.54× RMS).
        let store = Arc::new(CheckpointWeightStore::new());
        for layer in 0..cfg.num_layers {
            let mut nq = vec![1.77_f32; hd];
            let mut nk = vec![1.77_f32; hd];
            if layer == 19 {
                nq[73] = 6.469;
                nk[73] = 6.438;
            } else {
                nq[0] = 2.5;
                nk[0] = 2.5;
            }
            store
                .insert_bf16(DIT_SLOT, format!("transformer_blocks.{layer}.attn.norm_q.weight"), [hd], &nq)
                .unwrap();
            store
                .insert_bf16(DIT_SLOT, format!("transformer_blocks.{layer}.attn.norm_k.weight"), [hd], &nk)
                .unwrap();
        }
        let detected = detect_qwen2_outlier_qk_layers(&store, DIT_SLOT, cfg.num_layers);
        assert_eq!(detected, vec![0, 19]);

        // Single-sided outliers (norm_q-only OR norm_k-only) must also be detected.
        let single_sided = CheckpointWeightStore::new();
        for layer in 0..4 {
            let mut nq = vec![1.0_f32; hd];
            let mut nk = vec![1.0_f32; hd];
            if layer == 1 {
                nq[12] = 4.0;
            }
            if layer == 3 {
                nk[99] = 4.0;
            }
            single_sided
                .insert_bf16(DIT_SLOT, format!("transformer_blocks.{layer}.attn.norm_q.weight"), [hd], &nq)
                .unwrap();
            single_sided
                .insert_bf16(DIT_SLOT, format!("transformer_blocks.{layer}.attn.norm_k.weight"), [hd], &nk)
                .unwrap();
        }
        assert_eq!(detect_qwen2_outlier_qk_layers(&single_sided, DIT_SLOT, 4), vec![0, 1, 3]);

        // 2. Verify graph-level precision AND CUDA plan kernel choice across all 32 blocks under
        //    default `Int8Mma` (`Quality` + `Int8ConvRot`) on both `Sm89` and `Sm120`:
        //    blocks 0 and 19 route to lossless Exact 16-bit attention, while 1..18 & 20..31 keep Int8Mma.
        let mut r = strassen::author::MemoryWeightResolver::new();
        for layer in 0..cfg.num_layers {
            let p = format!("transformer_blocks.{layer}");
            for leaf in ["attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0"] {
                r.insert_shaped(DIT_SLOT, format!("{p}.{leaf}.weight"), vec![d, d], WeightEncoding::Int8)
                    .unwrap();
            }
            r.insert_bf16(DIT_SLOT, format!("{p}.attn.norm_q.weight"), vec![hd]).unwrap();
            r.insert_bf16(DIT_SLOT, format!("{p}.attn.norm_k.weight"), vec![hd]).unwrap();
            r.insert_shaped(DIT_SLOT, format!("{p}.img_mlp.gate_layer.weight"), vec![ff, d], WeightEncoding::Int8)
                .unwrap();
            r.insert_shaped(DIT_SLOT, format!("{p}.img_mlp.proj.weight"), vec![ff, d], WeightEncoding::Int8)
                .unwrap();
            r.insert_shaped(DIT_SLOT, format!("{p}.img_mlp.out.weight"), vec![d, ff], WeightEncoding::Int8)
                .unwrap();
        }

        let seq = 2048usize;
        let sb_descs = [
            ("h", TensorDesc::contiguous(vec![1, seq, d], DType::Bf16)),
            ("m", TensorDesc::contiguous(vec![1, 4 * d], DType::Bf16)),
            ("ct", TensorDesc::contiguous(vec![seq, hd / 2], DType::F32)),
            ("st", TensorDesc::contiguous(vec![seq, hd / 2], DType::F32)),
            ("kp", TensorDesc::contiguous(vec![1, 64, heads, hd], DType::Bf16)),
            ("vp", TensorDesc::contiguous(vec![1, 64, heads, hd], DType::Bf16)),
        ];
        let budget = HardwareBudget {
            usable_vram_bytes: 4 << 30,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };

        for (arch, target) in [(SmArch::Sm89, ExecTarget::Sm89), (SmArch::Sm120, ExecTarget::Sm120)] {
            let policy = AttentionPolicy::from_table_for_lane(
                ModelWorkload::ImageDit,
                InferenceProfile::Quality,
                arch,
                QuantLane::Int8ConvRot,
            );
            assert_eq!(policy.backend, AttentionBackend::Int8Mma);
            assert_eq!(policy.outlier_layers, vec![0]);

            let dense = DenseAttention::from_policy(policy).with_outlier_layers(detected.iter().copied());
            assert!(dense.is_outlier_layer(0));
            assert!(dense.is_outlier_layer(19));

            for layer in 0..cfg.num_layers {
                let g = Ops::record(&sb_descs, &r, |ops, i| {
                    forward_step_block(
                        ops,
                        layer,
                        i[0],
                        slice_block_mods(ops, i[1], &cfg)?,
                        i[2],
                        i[3],
                        Some((i[4], i[5])),
                        &cfg,
                        &dense,
                    )
                })
                .unwrap();
                let attn_nodes: Vec<_> = g
                    .nodes
                    .iter()
                    .filter(|n| matches!(n.op, OpKind::Attention(_) | OpKind::MaskedAttention { .. }))
                    .collect();
                assert_eq!(attn_nodes.len(), 1, "block {layer} must emit one attention node");
                let expect_exact = layer == 0 || layer == 19;
                if expect_exact {
                    assert_eq!(
                        attn_nodes[0].precision.allowed_operand_quant,
                        OperandQuantMask::FULL,
                        "block {layer} on {arch:?} must route to lossless Exact attention"
                    );
                } else {
                    assert_eq!(
                        attn_nodes[0].precision.allowed_operand_quant,
                        OperandQuantMask::INT8,
                        "block {layer} on {arch:?} must keep Int8Mma attention"
                    );
                }

                // Verify real CUDA plan binding on block 0, block 1 (Int8Mma), and block 19 (Exact).
                if matches!(layer, 0 | 1 | 19) {
                    let ladder = compile_plan_ladder_prepared(&g, target, &budget, |_, _| Ok(1 << 20))
                        .unwrap_or_else(|e| panic!("plan block {layer} on {target:?}: {e}"));
                    let plan = ladder.primary().expect("primary plan");
                    bind_cuda_plan(&g, plan)
                        .unwrap_or_else(|e| panic!("bind block {layer} on {target:?}: {e}"));
                    let uses_int8_kernel = plan
                        .arena
                        .kernel_choices
                        .iter()
                        .any(|k| k.kernel_id == "attention_int8_mma");
                    assert_eq!(
                        uses_int8_kernel,
                        !expect_exact,
                        "block {layer} on {target:?} kernel_choices mismatch (expect_exact={expect_exact})"
                    );
                }
            }
        }

        // 3. Explicit caller `--attention-backend int8-mma` pin (with cleared `outlier_layers`)
        //    must stay untouched by automatic outlier-layer augmentation.
        let mut explicit_pol = AttentionPolicy::from_table_for_lane(
            ModelWorkload::ImageDit,
            InferenceProfile::Quality,
            SmArch::Sm120,
            QuantLane::Int8ConvRot,
        )
        .with_validated_backend(AttentionBackend::Int8Mma, SmArch::Sm120)
        .unwrap();
        explicit_pol.outlier_layers.clear();
        let explicit_dense =
            DenseAttention::from_policy(explicit_pol).with_outlier_layers(detected.iter().copied());
        assert!(!explicit_dense.is_outlier_layer(0));
        assert!(!explicit_dense.is_outlier_layer(19));
    }

    #[test]
    fn resolve_ref_dims_enforces_min_pixels_for_vlm_vae_token_parity() {
        let tiny_cases = [
            (64u32, 64u32, 64u32, 64u32),
            (128, 128, 128, 128),
            (128, 160, 128, 160),
            (64, 256, 64, 256),
            (96, 128, 96, 128),
            (512, 512, 128, 128),
        ];
        let outpaint = EditFrame::rect(-0.25, 0.0, 1.5, 1.0);
        for (sw, sh, cw, ch) in tiny_cases {
            for (upscale, has_edit, ef, allow_pad) in [
                (false, true, None, false),
                (true, false, None, false),
                (false, true, Some(outpaint), false),
                (false, true, Some(outpaint), true),
            ] {
                let (rw, rh) =
                    resolve_ref_dims(upscale, has_edit, ef, allow_pad, 1, 0, sw, sh, cw, ch)
                        .unwrap();
                assert!(
                    rw.is_multiple_of(QWEN2_REFERENCE_ALIGN) && rh.is_multiple_of(QWEN2_REFERENCE_ALIGN),
                    "ref dims ({rw}x{rh}) must align to {QWEN2_REFERENCE_ALIGN}"
                );
                assert!(
                    u64::from(rw) * u64::from(rh) >= QWEN2_REFERENCE_MIN_PIXELS,
                    "ref dims ({rw}x{rh}) area {} < min_pixels {QWEN2_REFERENCE_MIN_PIXELS}",
                    u64::from(rw) * u64::from(rh)
                );
                // Exact VLM/VAE token parity: Qwen3-VL smart_resize must keep `(rh, rw)` unchanged!
                let (vlm_h, vlm_w) =
                    qwen3_vl::smart_resize(rh, rw, QWEN2_REFERENCE_ALIGN, QWEN2_REFERENCE_MIN_PIXELS, QWEN2_MAX_PIXELS)
                        .unwrap();
                assert_eq!(
                    (vlm_w, vlm_h),
                    (rw, rh),
                    "VLM smart_resize must match VAE ref dims ({rw}x{rh}) exactly"
                );
            }
        }
        // Standard >= 256×256 single-ref edit & upscale canvases remain unchanged.
        assert_eq!(
            resolve_ref_dims(false, true, None, false, 1, 0, 1024, 1024, 1024, 1024).unwrap(),
            (1024, 1024)
        );
        assert_eq!(
            resolve_ref_dims(true, false, None, false, 1, 0, 512, 512, 2048, 2048).unwrap(),
            (2048, 2048)
        );
    }

    #[test]
    fn qwen2_shifted_rope_placement_and_mrope_alignment_cover_all_expand_geometries() {
        use crate::build_qwen2_rope_ids_with_offsets;

        let verify_mrope_exact = |label: &str,
                                  ef: EditFrame,
                                  src: (u32, u32),
                                  canvas: (u32, u32),
                                  expected_off: Option<(i32, i32)>|
         -> Qwen2ShiftedRopePlacement {
            let p = qwen2_shifted_rope_placement(ef, src, canvas, QWEN2_VAE_SCALE_FACTOR);
            assert!(p.prep_width.is_multiple_of(QWEN2_REFERENCE_ALIGN), "{label}: prep_width alignment");
            assert!(p.prep_height.is_multiple_of(QWEN2_REFERENCE_ALIGN), "{label}: prep_height alignment");
            assert!(p.prep_width >= QWEN2_REFERENCE_ALIGN && p.prep_width <= canvas.0, "{label}");
            assert!(p.prep_height >= QWEN2_REFERENCE_ALIGN && p.prep_height <= canvas.1, "{label}");
            let (t_h, t_w) = (canvas.1 / QWEN2_VAE_SCALE_FACTOR, canvas.0 / QWEN2_VAE_SCALE_FACTOR);
            let (ov_h, ov_w) = (p.prep_height / QWEN2_VAE_SCALE_FACTOR, p.prep_width / QWEN2_VAE_SCALE_FACTOR);
            assert_eq!((p.ov_lat_h, p.ov_lat_w), (ov_h as i32, ov_w as i32), "{label}");
            assert!(p.ox_lat >= 0 && p.ox_lat + p.ov_lat_w <= t_w as i32, "{label}");
            assert!(p.oy_lat >= 0 && p.oy_lat + p.ov_lat_h <= t_h as i32, "{label}");
            if let Some(exp) = expected_off {
                assert_eq!(p.rope_offset_hw, exp, "{label}: unexpected rope_offset_hw");
            }

            // Build full M-RoPE IDs (1 text + ref0 + 1 text + target) and verify ref0 token (r, c)
            // matches target token (oy_lat + r, ox_lat + c) on BOTH H and W axes bit-exact!
            let ref_toks = (ov_h * ov_w) as usize;
            let tgt_toks = (t_h * t_w) as usize;
            let mut mask = Vec::with_capacity(1 + ref_toks + 1 + tgt_toks);
            mask.push(false);
            mask.resize(mask.len() + ref_toks, true);
            mask.push(false);
            mask.resize(mask.len() + tgt_toks, true);
            let ids = build_qwen2_rope_ids_with_offsets(
                &[(1, ov_h, ov_w), (1, t_h, t_w)],
                &mask,
                &[p.rope_offset_hw, (0, 0)],
            )
            .unwrap();
            let ref_base = 1;
            let tgt_base = 1 + ref_toks + 1;
            for r in 0..ov_h as usize {
                for c in 0..ov_w as usize {
                    let ref_id = ids[ref_base + r * ov_w as usize + c];
                    let tgt_r = (p.oy_lat as usize) + r;
                    let tgt_c = (p.ox_lat as usize) + c;
                    let tgt_id = ids[tgt_base + tgt_r * t_w as usize + tgt_c];
                    assert_eq!(
                        (ref_id[1], ref_id[2]),
                        (tgt_id[1], tgt_id[2]),
                        "{label}: ref ({r},{c}) M-RoPE {ref_id:?} != target ({tgt_r},{tgt_c}) {tgt_id:?}"
                    );
                }
            }
            p
        };

        // 1. Symmetric expansion (exact grid + real 16:9 cafe 1536x864 -> 3040x1376): `(0, 0)`.
        let sym = EditFrame::rect(-0.25, -0.10, 1.50, 1.20);
        let p_sym = verify_mrope_exact("symmetric_exact", sym, (1600, 1600), (2400, 1920), Some((0, 0)));
        assert_eq!((p_sym.prep_width, p_sym.prep_height, p_sym.ox_lat, p_sym.oy_lat), (1600, 1600, 25, 10));
        let p_cafe = verify_mrope_exact("symmetric_cafe_4mp", sym, (1536, 864), (3040, 1376), Some((0, 0)));
        assert_eq!((p_cafe.prep_width, p_cafe.prep_height, p_cafe.ox_lat, p_cafe.oy_lat), (2016, 1152, 32, 7));

        // 2. Right-only expansion: negative `w_off` aligning left edge bit-exact (`ox_lat = 0`).
        let right = EditFrame::rect(0.0, 0.0, 1.50, 1.0);
        let p_right = verify_mrope_exact("right_only", right, (1600, 1600), (2400, 1600), Some((0, -25)));
        assert_eq!((p_right.ox_lat, p_right.oy_lat), (0, 0));

        // 3. Left-only expansion: positive `w_off` aligning right edge bit-exact.
        let left = EditFrame::rect(-0.50, 0.0, 1.50, 1.0);
        let p_left = verify_mrope_exact("left_only", left, (1600, 1600), (2400, 1600), Some((0, 25)));
        assert_eq!((p_left.ox_lat, p_left.oy_lat), (50, 0));

        // 4. Top-only & bottom-only expansions.
        let top = EditFrame::rect(0.0, -0.50, 1.0, 1.50);
        let p_top = verify_mrope_exact("top_only", top, (1600, 1600), (1600, 2400), Some((25, 0)));
        assert_eq!((p_top.ox_lat, p_top.oy_lat), (0, 50));

        let bottom = EditFrame::rect(0.0, 0.0, 1.0, 1.50);
        let p_bot = verify_mrope_exact("bottom_only", bottom, (1600, 1600), (1600, 2400), Some((-25, 0)));
        assert_eq!((p_bot.ox_lat, p_bot.oy_lat), (0, 0));

        // 5. Asymmetric crop + expand (crop left 25% + expand right 50%; expand top 25% + crop bottom 25%).
        let asym = EditFrame::rect(0.25, -0.25, 1.25, 1.0);
        let p_asym = verify_mrope_exact("asym_crop_expand", asym, (1600, 1600), (2048, 1600), None);
        assert_eq!(p_asym.ox_lat, 0, "left-cropped/right-expanded must touch left edge");
        assert_eq!(
            p_asym.oy_lat + p_asym.ov_lat_h,
            (1600 / QWEN2_VAE_SCALE_FACTOR) as i32,
            "top-expanded/bottom-cropped must touch bottom edge"
        );
        assert!(p_asym.rope_offset_hw.0 > 0 && p_asym.rope_offset_hw.1 < 0);

        // 6. Explicit aspect-mismatched canvas (16:9 source + expand frame forced onto 1:1 canvas):
        //    uniform contain scaling keeps 16:9 aspect (zero stretch!) and aligns M-RoPE cleanly.
        let p_ar = verify_mrope_exact("aspect_mismatch", sym, (1920, 1080), (2048, 2048), Some((0, 0)));
        assert_eq!((p_ar.prep_width, p_ar.prep_height), (1376, 768));

        // 7. Extreme zoom-out stays >= `QWEN2_REFERENCE_MIN_PIXELS` (65,536) so Qwen3-VL `smart_resize`
        //    never upscales `<image1>` past the VAE latent grid.
        let extreme = EditFrame::rect(-2.5, -2.5, 6.0, 6.0);
        let p_ext = verify_mrope_exact("extreme_zoom_out", extreme, (1024, 1024), (1024, 1024), Some((0, 0)));
        assert!(u64::from(p_ext.prep_width) * u64::from(p_ext.prep_height) >= QWEN2_REFERENCE_MIN_PIXELS);
    }

    #[test]
    fn qwen2_workflow2_edit_expand_resolves_shifted_rope_dims_and_preserves_workflow1_and_5ref_layout() {
        let ef = EditFrame::rect(-0.25, -0.10, 1.50, 1.20);
        let (src_w, src_h) = (1536, 864);
        let (cw, ch) = (3040, 1376);

        // Workflow (2) edit + expand (`allow_outpaint_padding == false`) locks exact 1:1
        // overlap-scale `<image1>` (`2016x1152`) for both single-ref and 5-ref edits.
        for ref_count in [1usize, 5] {
            let d = resolve_ref_dims(false, true, Some(ef), false, ref_count, 0, src_w, src_h, cw, ch).unwrap();
            assert_eq!(d, (2016, 1152));
        }

        // Extra references (`idx >= 1`) stay at ~1 MP.
        for idx in 1..5 {
            let d = resolve_ref_dims(false, true, Some(ef), false, 5, idx, 2048, 1024, cw, ch).unwrap();
            assert_eq!(d, calculate_qwen2_reference_dimensions(2048, 1024).unwrap());
        }

        // Workflow (1) Pure Outpainting (`allow_outpaint_padding == true`) is 100% invariant.
        let d_pure = resolve_ref_dims(
            false,
            true,
            Some(ef.with_preserve_interior(true)),
            true,
            1,
            0,
            src_w,
            src_h,
            cw,
            ch,
        )
        .unwrap();
        assert_eq!(d_pure, (cw, ch));

        // Full 5-reference joint layout (`base + 4 character sheets`) with shifted M-RoPE on ref 0
        // and `(0, 0)` on refs 1..4 produces 11 block-causal prefix segments and valid RoPE tables.
        let ref_grids = [(4u32, 6u32), (2, 4), (4, 4), (2, 4), (4, 4)];
        let target_grid = (6u32, 10u32);
        let mut mask = vec![false; 2];
        for &(rh, rw) in &ref_grids {
            let slots = (rh as usize * rw as usize) / QWEN2_IMG_TOKENS_PER_SLOT;
            mask.resize(mask.len() + slots, true);
            mask.push(false);
        }
        let joint = build_joint_layout_with_compressed_refs(
            mask.len(),
            target_grid,
            &ref_grids,
            &[(-1, -2)],
            None,
            Some(&mask),
            false,
            crate::QWEN2_ROPE_AXES_DIMS,
        )
        .unwrap();
        assert_eq!(joint.token_metadata.prefix_segments.len(), 11);
        assert_eq!(joint.reference_tokens, 24 + 8 + 16 + 8 + 16);
        assert_eq!(joint.target_len, 60);
        assert_eq!(joint.prefix_len + joint.target_len, joint.total_len);
    }

    #[test]
    fn turbo_denoise_whole_reuses_single_step_invariant_graph_and_matches_explicit_per_step_pdd_heads() {
        use std::future::Future;
        use std::pin::pin;
        use std::task::{Context, Poll, Wake, Waker};
        use strassen::HardwareBudget;
        use strassen::author::facade::{SessionRequestHost, with_request};
        use strassen::author::{AuthorSession, OperationId, RequestSpec};

        struct ThreadWake(std::thread::Thread);
        impl Wake for ThreadWake {
            fn wake(self: Arc<Self>) {
                self.0.unpark();
            }
            fn wake_by_ref(self: &Arc<Self>) {
                self.0.unpark();
            }
        }
        fn block_on<F: Future>(fut: F) -> F::Output {
            let waker = Waker::from(Arc::new(ThreadWake(std::thread::current())));
            let mut cx = Context::from_waker(&waker);
            let mut fut = pin!(fut);
            loop {
                match fut.as_mut().poll(&mut cx) {
                    Poll::Ready(v) => return v,
                    Poll::Pending => std::thread::park(),
                }
            }
        }

        let make_session = |store: Arc<CheckpointWeightStore>| {
            let mut session = AuthorSession::new(
                Engine::cpu(SmArch::Sm89),
                RequestSpec::new(
                    1,
                    OperationId::new("_/qwen-image-2", "generate_turbo"),
                    HardwareBudget {
                        usable_vram_bytes: 8 << 30,
                        vram_cap_bytes: None,
                        pcie_h2d_gbps: 25.0,
                        steps: 4,
                        block_compute_ms_hint: 1.0,
                    },
                ),
            );
            session.rebind_weights(store);
            session
        };

        let (in_c, ctx_c) = (4usize, 4usize);
        let prompt_a = HostTensor::from_f32_as(
            &[0.5, -0.25, 0.75, 0.1, -0.3, 0.4, 0.2, -0.6, 0.15, -0.45, 0.35, 0.25],
            [1, 3, ctx_c],
            DType::Bf16,
        )
        .unwrap();
        let prompt_b = HostTensor::from_f32_as(
            &[-0.4, 0.6, -0.1, 0.3, 0.5, -0.2, 0.4, 0.1, -0.3, 0.2, -0.5, 0.45],
            [1, 3, ctx_c],
            DType::Bf16,
        )
        .unwrap();
        let ref_ht = HostTensor::from_f32_as(
            &[0.2, 0.4, -0.1, 0.3, -0.2, 0.1, 0.5, -0.4, 0.3, -0.1, 0.2, 0.6, 0.1, 0.2, -0.3, 0.4],
            [1, 4, in_c],
            DType::Bf16,
        )
        .unwrap();
        let init_ht = HostTensor::from_f32(
            &[0.8, -0.4, 0.2, 1.1, -0.7, 0.3, -0.9, 0.5, 0.1, 0.6, -0.2, 0.4, -0.5, 0.9, 0.3, -0.8],
            [1, 4, in_c],
        )
        .unwrap();
        let sigmas = [1.0_f64, 0.9169867, 0.7861579, 0.5494910, 0.0];

        // Dense asymmetric full-rank `[in_c, d]` PDD head weights so all columns `0..d`
        // (not just the leading diagonal) are exercised and any transpose/layout bug fails loudly.
        let install_dense_pdd_heads = |store: &CheckpointWeightStore, d: usize| {
            for step in 0..4 {
                let mut w = Vec::with_capacity(in_c * d);
                for r in 0..in_c {
                    for c in 0..d {
                        let sign = if (r * 3 + c * 5 + step).is_multiple_of(2) { 1.0_f32 } else { -1.0_f32 };
                        let mag = (((r * 7 + c * 3 + step * 5) % 9) + 1) as f32 * 0.03125;
                        w.push(sign * mag);
                    }
                }
                store
                    .insert_bf16(PDD_SLOT, format!("pdd_head.{step}.weight"), [in_c, d], &w)
                    .unwrap();
            }
        };

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum BiasCase {
            None,
            Partial,
            All,
        }
        let mut outs_by_case: Vec<Vec<f32>> = Vec::new();

        for bias_case in [BiasCase::None, BiasCase::Partial, BiasCase::All] {
            let (cfg, store) = make_tiny_qwen2_2layer_fixture();
            let d = cfg.hidden_dim() as usize;
            install_dense_pdd_heads(&store, d);
            for step in 0..4 {
                let insert_bias = match bias_case {
                    BiasCase::None => false,
                    BiasCase::Partial => step % 2 == 1,
                    BiasCase::All => true,
                };
                if insert_bias {
                    let bias: Vec<f32> = (0..in_c)
                        .map(|c| 0.25 * (step as f32 + 1.0) * (c as f32 - 1.25))
                        .collect();
                    store
                        .insert_bf16(PDD_SLOT, format!("pdd_head.{step}.bias"), [in_c], &bias)
                        .unwrap();
                }
            }
            let joint = build_joint_layout_with_compressed_refs(
                3,
                (2, 2),
                &[(2, 2)],
                &[],
                None,
                Some(&[false, true, false]),
                false,
                cfg.axes_dims_rope,
            )
            .unwrap();
            let sampler = Sampler::new(
                SamplerKind::Euler,
                Grid::sigmas(sigmas.iter().map(|&s| s as f32).collect(), SigmaSpace::Flow).unwrap(),
                PredictionKind::Velocity,
            )
            .unwrap();

            // 1. Run 4-step Turbo `denoise_whole` on a fresh session and assert ONLY 2 compiled
            //    graphs (1 prefix + 1 shared step graph across all 4 steps, 3 plan cache hits!).
            let mut session = make_session(Arc::clone(&store));
            let run_whole = |session: &mut AuthorSession, prompt: &HostTensor| -> Vec<f32> {
                let mut req_host = SessionRequestHost::new(session).with_default_slot(DIT_SLOT);
                with_request(&mut req_host, |req| {
                    block_on(async {
                        let pe = req.import(prompt.clone()).await?;
                        let rl = req.import(ref_ht.clone()).await?;
                        let lat = req.import(init_ht.clone()).await?;
                        match denoise_whole(
                            req, &cfg, &joint, &pe, Some(&rl), lat, &sigmas, &sampler, 0, Some(4),
                        )
                        .await?
                        {
                            Qwen2DenoiseOutcome::Completed { latent, whole, .. } => {
                                assert!(whole);
                                req.readback(&latent).await?.to_f32()
                            }
                            Qwen2DenoiseOutcome::Paused { .. } => unreachable!(),
                        }
                    })
                })
                .unwrap()
            };

            let whole_out = run_whole(&mut session, &prompt_a);
            assert_eq!(
                session.cached_plan_count(),
                2,
                "4-step Turbo denoise_whole (bias={bias_case:?}) must compile 1 prefix + 1 step-invariant DiT graph (not 1 + 4)"
            );
            assert_eq!(session.plan_cache_misses(), 2);
            assert_eq!(
                session.plan_cache_hits(),
                3,
                "steps 1..3 must hit the single step-0 compiled graph (matched_index == None)"
            );

            // Second warm call with different prompt values of the same shape incurs 0 new compiles!
            let _warm_out = run_whole(&mut session, &prompt_b);
            assert_eq!(session.cached_plan_count(), 2);
            assert_eq!(session.plan_cache_misses(), 2);
            assert_eq!(session.plan_cache_hits(), 8);

            // 2. Compare against explicit per-step `pdd:pdd_head.{step}` forward
            //    (`Modulate` + `linear_opt_bias("pdd_head.{step}")`, exact CUDA `ModulateLinear` semantics).
            let mut ref_session = make_session(Arc::clone(&store));
            let explicit_out = {
                let mut req_host = SessionRequestHost::new(&mut ref_session).with_default_slot(DIT_SLOT);
                with_request(&mut req_host, |req| {
                    block_on(async {
                        let pe = req.import(prompt_a.clone()).await?;
                        let rl = req.import(ref_ht.clone()).await?;
                        let mut cur = req.import(init_ht.clone()).await?;
                        let t_dim = cfg.timestep_embed_dim as usize;
                        let mk_t_sin = |ts: f32| {
                            HostTensor::from_raw(
                                TensorDesc::contiguous(vec![1, t_dim], DType::Bf16),
                                timestep_sinusoidal_bf16(&[ts], t_dim),
                            )
                        };
                        let (cp, sp) = import_rope_pair(req, &joint.rope.slice_tokens(0, joint.prefix_len)?, DType::F32).await?;
                        let (ct, st_r) = import_rope_pair(req, &joint.rope.slice_tokens(joint.prefix_len, joint.target_len)?, DType::F32).await?;
                        let t0 = req.import(mk_t_sin(0.0)?).await?;
                        let made = req
                            .compute_many(&((&pe, Some(&rl)), (&t0, &cp, &sp)), |ops, ((p, refs), (t0, cp, sp))| {
                                forward_prefix(ops, p, refs, t0, cp, sp, &joint.prefix_runs, &joint.token_metadata.prefix_segments, &cfg)
                            })
                            .await?;
                        let prefix_kv: Vec<_> = made.as_chunks::<2>().0.iter().map(|[k, v]| (k.clone(), v.clone())).collect();
                        let attention = resolve_qwen2_attention(req);
                        let out_c = cfg.packed_out_channels() as usize;
                        for st in sampler.steps() {
                            let step_idx = st.index();
                            let ts_dev = req.import(mk_t_sin(step_timestep(&sigmas, &st))?).await?;
                            let dt_dev = req.import(HostTensor::from_f32(&[st.dt()], [1])?).await?;
                            cur = req
                                .compute(&((&cur, &ts_dev, &dt_dev), (&ct, &st_r, &prefix_kv)), |ops, ((x, t_sin, dt), (ct, st_r, kv))| {
                                    let embedded = forward_step_embed(ops, x, t_sin, &cfg)?;
                                    let (mut h, mods) = (embedded[0], slice_block_mods(ops, embedded[1], &cfg)?);
                                    for idx in 0..cfg.num_layers {
                                        h = forward_step_block(ops, idx, h, mods, ct, st_r, kv.get(idx).copied(), &cfg, &attention)?;
                                    }
                                    let out_mod = Mod { shift: None, scale: embedded[2], rows: Rows::PerBatch };
                                    let mod_h = ops.modulate(h, &out_mod, Norm::LAYER, cfg.eps)?;
                                    let pdd = ops.slot(PDD_SLOT)?;
                                    let head_name = format!("pdd_head.{step_idx}");
                                    let v_pred = pdd.linear_opt_bias(&head_name, mod_h, out_c)?;
                                    let v_f32 = ops.cast(v_pred, DType::F32)?;
                                    ops.add(x, ops.scale_by(v_f32, dt)?)
                                })
                                .await?;
                        }
                        req.readback(&cur).await?.to_f32()
                    })
                })
                .unwrap()
            };
            let max_abs = whole_out
                .iter()
                .zip(explicit_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_abs <= 1e-5,
                "step-invariant Turbo denoise_whole (bias={bias_case:?}) must match explicit per-step pdd_head.{{0..3}} (max_abs={max_abs})"
            );

            // 3. Compare bit-for-bit against `denoise_by_block` (Exact BF16 KvCache).
            let mut blk_session = make_session(Arc::clone(&store));
            let by_block_out = {
                let mut req_host = SessionRequestHost::new(&mut blk_session).with_default_slot(DIT_SLOT);
                let policy = Qwen2PrefixOptPolicy::for_profile(InferenceProfile::Exact);
                with_request(&mut req_host, |req| {
                    block_on(async {
                        let pe = req.import(prompt_a.clone()).await?;
                        let rl = req.import(ref_ht.clone()).await?;
                        let lat = req.import(init_ht.clone()).await?;
                        match denoise_by_block(
                            req, &cfg, &joint, &pe, Some(&rl), lat, &sigmas, &sampler, 0, Some(4), &policy,
                        )
                        .await?
                        {
                            Qwen2DenoiseOutcome::Completed { latent, whole, .. } => {
                                assert!(!whole);
                                req.readback(&latent).await?.to_f32()
                            }
                            Qwen2DenoiseOutcome::Paused { .. } => unreachable!(),
                        }
                    })
                })
                .unwrap()
            };
            assert_eq!(
                whole_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                by_block_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "Turbo denoise_whole and denoise_by_block (bias={bias_case:?}) must be bit-identical"
            );

            // 4. Prove EVERY step (0, 1, 2, 3) actually applies its own `pdd_head.{step}` weight!
            if bias_case == BiasCase::None {
                for perturbed_step in 0..4 {
                    let (_, store_p) = make_tiny_qwen2_2layer_fixture();
                    install_dense_pdd_heads(&store_p, d);
                    let w: Vec<f32> = (0..in_c * d)
                        .map(|i| if i.is_multiple_of(3) { 1.75 } else { -0.5 })
                        .collect();
                    store_p
                        .insert_bf16(PDD_SLOT, format!("pdd_head.{perturbed_step}.weight"), [in_c, d], &w)
                        .unwrap();
                    let mut sess_p = make_session(store_p);
                    let out_p = run_whole(&mut sess_p, &prompt_a);
                    assert_ne!(
                        out_p, whole_out,
                        "perturbing pdd_head.{perturbed_step}.weight must change final output"
                    );
                }
            }

            outs_by_case.push(whole_out);
        }

        // Verify bias modes produce measurably distinct outputs (proving pdd_head_b is active
        // and partial bias zero-fill differs from both None and All).
        let diff_max = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0_f32, f32::max)
        };
        let out_none = &outs_by_case[0];
        let out_partial = &outs_by_case[1];
        let out_all = &outs_by_case[2];
        assert!(
            diff_max(out_all, out_none) > 1e-3,
            "with_bias=All must produce measurably different output from with_bias=None"
        );
        assert!(
            diff_max(out_partial, out_none) > 1e-3 && diff_max(out_partial, out_all) > 1e-3,
            "with_bias=Partial must differ measurably from both None and All"
        );
    }
}
