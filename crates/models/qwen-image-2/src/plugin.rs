//! Thin [`ModelPlugin`] and warm [`ModelSession`] for Qwen-Image 2.1 (`_/qwen-image-2`) built
//! strictly on `strassen::prelude` (`Request<'r>`, `Tensor<'r>`, `State<'r>`, `Sampler`, `NdRope`,
//! `NoiseSpec`), `strassen_llm::qwen3_vl`, `strassen_model::HostAuthorSession`, and unified
//! `strassen_components::vae::qwen_image_net`.

#![forbid(unsafe_code)]

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use cozy_model_catalog::models::qwen_image_2::{
    GenerateInput, GenerateInputFields, GenerateTurboInput, GenerateTurboInputFields, ImageInput,
    ImageInputFields, SPEC as QWEN_IMAGE_2_SPEC, UpscaleInput, UpscaleInputFields,
};
use cozy_plugin_spec::{
    AspectRatio, ImageFormat, MediaKind, ModelInputs, ModelOutput, ModelSpec, OutputArtifact,
    PromptInput, StagedInputs, StagedMedia,
};
use serde_json::Value;
use strassen::adapter::{InferenceProfile, LoraSet, parse_lora_key};
use strassen::author::noise::{NoiseKey, Rng};
use strassen::author::{AdapterOverlay, ArtifactStore, CheckpointWeightStore};
use strassen::engine::Engine;
use strassen::exec::WeightEncoding;
use strassen::kernels::QuantLane;
use strassen::prelude::{
    AuthorError, AuthorResult, DType, Grid, HostTensor, Layout, Media, NoiseSpec, Prediction,
    PredictionKind, Request, Sampler, SamplerKind, SigmaSpace, State, Tensor, TensorDesc,
    TokenKind, WeightSlot,
};
use strassen::weights::COMPOSED_ADAPTER_GRAPH_ASSET;
use strassen::{DenoiseGeometry, Error};
use strassen_components::media::SourceImage;
use strassen_components::vae::{
    QWEN2_VAE_SCALE_FACTOR, QwenImage21VaeConfig, mount_qwen_image_vae_bf16,
    postprocess_decoded_nchw_f32, qwen_image_vae_decode_packed_on_request,
    qwen_image_vae_encode_packed_on_request,
};
use strassen_llm::qwen3_vl::{
    QWEN_IMAGE_2_SYS_PREFIX, format_qwen_image_2_prompt, qwen_image_2_encode,
    qwen_image_2_raw_encode,
};
use strassen_media::aspect::DEFAULT_IMAGE_MEGAPIXELS;
use strassen_media::edit_frame::{
    EditFrame, aspect_ratio_mismatches, outpaint_paste_allowed, prepare_edit_frame,
    prepare_edit_frame_rgba8, resolve_inherited_canvas_aspect,
};
use strassen_media::edit_preserve::{KeepUnchangedConfig, preserve_unchanged_rgba8_masked};
use strassen_media::fit::SizeRule;
use strassen_media::image::composite_rgba8_over_white;
use strassen_media::resize::{RoundingMode, resize_cover_crop_rgb8, resize_cover_crop_rgba8};
use strassen_model::diffusion::{
    DecodedImagePixels, FloatTapView, ImageTaps, STAGE_DECODING, STAGE_DENOISING,
    STAGE_ENCODING_PROMPT, StandardDiffusionTaps, compute_aspect_snapped_size,
    resolve_dit_attention_policy, rgb_or_rgba_bytes_to_planar_bf16_neg1_pos1,
};
use strassen_model::media::{
    decode_staged_image_rgba, renumber_promoted_angle_ref_labels, shift_angle_ref_labels,
};
use strassen_model::{
    ADAPTER_SLOTS_RESOURCE_KEY, AdapterCheckpointSlot, BoundReferenceRecord, HostAuthorSession,
    ModelError, ModelPlugin, ModelSession, NormalizedModelPlugin, PrepareMeta, PreparedInvocation,
    Result, RunCtx, TextEncodeRefMedia, TextEncodeRequest, VRAM_CAP_BYTES_RESOURCE_KEY,
    WarmSessionKeySpec, WeightSlots,
};
use tensorfs::store::Checkpoint;

use crate::model::{forward_prefix, forward_step};
use crate::pdd::{
    LoadedPddOverlay, QWEN2_PDD_HEADS_KEY, QWEN2_PDD_SLOT, load_composed_view_adapters,
    load_lora_from_checkpoint, load_pdd_overlay_from_checkpoint,
};
use crate::{
    PddPlan, QWEN2_DEFAULT_STEPS, QWEN2_FUN_ACC_SIGMAS, QWEN2_SIZE_MULTIPLE, QwenImage2Config,
    QwenImage2SchedulerConfig, build_joint_layout, build_qwen2_schedule, qwen2_model_timestep,
    timestep_sinusoidal_bf16,
};

pub const QWEN2_MAX_REFERENCES: usize = 10;
pub const QWEN2_UPSCALE_MAX_EXTRA_REFERENCES: usize = QWEN2_MAX_REFERENCES - 1;
pub const QWEN2_TRANSPARENT_PROMPT_PREFIX: &str = "This is an RGBA image with transparency. ";
pub const QWEN2_TRANSPARENT_PROMPT_SUFFIX: &str =
    " The image has alpha channel and the background is transparent.";

const QWEN2_VAE_SLOT: &str = "vae";
const QWEN2_MAX_PIXELS: u64 = 16 * 1024 * 1024;
const QWEN2_REFERENCE_TARGET_AREA: f64 = (1024 * 1024) as f64;
const QWEN2_REFERENCE_ALIGN: u32 = 32;

// ============================================================================
// Public Domain Helpers
// ============================================================================

pub fn default_steps(turbo: bool) -> usize {
    if turbo {
        QWEN2_FUN_ACC_SIGMAS.len().saturating_sub(1)
    } else {
        QWEN2_DEFAULT_STEPS
    }
}

pub fn estimate_qwen2_text_tokens(prompt: &str) -> u32 {
    (prompt.len().div_ceil(3).saturating_add(64) as u32).clamp(256, 8192)
}

pub fn resolve_qwen_image_2_size(
    aspect_w: u32,
    aspect_h: u32,
    target_megapixels: f64,
) -> std::result::Result<(u32, u32), String> {
    if aspect_w == 0 || aspect_h == 0 {
        return Err(format!(
            "Qwen-Image 2.1 aspect dimensions must be non-zero, got {aspect_w}x{aspect_h}"
        ));
    }
    if !target_megapixels.is_finite() || target_megapixels <= 0.0 {
        return Err(format!(
            "Qwen-Image 2.1 `megapixels` ({target_megapixels}) must be finite and positive"
        ));
    }
    let area = (target_megapixels * (1u64 << 20) as f64).clamp(64.0 * 64.0, QWEN2_MAX_PIXELS as f64)
        as u64;
    let (mut w, mut h) = compute_aspect_snapped_size(
        aspect_w,
        aspect_h,
        QWEN2_SIZE_MULTIPLE,
        64,
        8192,
        Some(area),
        None,
    )
    .map_err(|e| e.to_string())?;
    while u64::from(w) * u64::from(h) > QWEN2_MAX_PIXELS {
        if w >= h && w > 64 {
            w -= QWEN2_SIZE_MULTIPLE;
        } else if h > 64 {
            h -= QWEN2_SIZE_MULTIPLE;
        } else {
            break;
        }
    }
    Ok((w, h))
}

pub fn calculate_qwen2_reference_dimensions(
    width: u32,
    height: u32,
) -> strassen::Result<(u32, u32)> {
    compute_aspect_snapped_size(
        width,
        height,
        QWEN2_REFERENCE_ALIGN,
        QWEN2_REFERENCE_ALIGN,
        8192,
        Some(QWEN2_REFERENCE_TARGET_AREA as u64),
        None,
    )
    .map_err(|e| Error::Config(e.to_string()))
}

pub fn wrap_qwen_image_2_transparent_prompt(prompt: &str, transparent: bool) -> String {
    if !transparent {
        return prompt.to_owned();
    }
    let trimmed = prompt.trim();
    if trimmed.is_empty() {
        return format!(
            "{}{}",
            QWEN2_TRANSPARENT_PROMPT_PREFIX.trim_end(),
            QWEN2_TRANSPARENT_PROMPT_SUFFIX
        );
    }
    let has_prefix = trimmed.starts_with(QWEN2_TRANSPARENT_PROMPT_PREFIX);
    let has_suffix = trimmed.ends_with(QWEN2_TRANSPARENT_PROMPT_SUFFIX.trim_start());
    if has_prefix && has_suffix {
        return trimmed.to_owned();
    }
    let body = if has_prefix {
        trimmed.to_owned()
    } else {
        format!("{QWEN2_TRANSPARENT_PROMPT_PREFIX}{trimmed}")
    };
    if has_suffix {
        body
    } else if body.ends_with(['.', '!', '?']) {
        format!("{body}{QWEN2_TRANSPARENT_PROMPT_SUFFIX}")
    } else {
        format!("{body}.{QWEN2_TRANSPARENT_PROMPT_SUFFIX}")
    }
}

pub fn qwen_image_2_text_encode_request(
    prompt: impl Into<String>,
    references: Vec<TextEncodeRefMedia>,
    drop_idx: usize,
    expected_hidden_dim: Option<usize>,
) -> TextEncodeRequest {
    let mut req = TextEncodeRequest::new(prompt, 0)
        .with_pre_final_norm(true)
        .with_concat_layers(true)
        .with_hf_hidden_state_index(false)
        .with_chat_template_tokens(false, true)
        .with_qwen3vl_mode("qwen_image_2")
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
/// - **Text-to-image (`ref_digests.is_empty()`):** uses stream `0` (`NoiseKey::new(seed, 0, 0)`),
///   matching `torch.randn((1, 1, C, H, W), seed).view(1, C, H*W).transpose(1, 2)` bit-for-bit.
/// - **Reference editing / multi-ref (`!ref_digests.is_empty()`):** derives a deterministic
///   non-zero stream ID from the ordered reference content digests (`| 1`) so editing a
///   `qwen-image-2`-generated image with the same `seed` (or chaining multi-turn edits with the
///   same `seed`) never collides with the source image's initial noise and avoids rectified-flow
///   same-noise self-resonance (over-contrast / suppressed edit adherence).
pub fn qwen2_latent_noise_spec(
    seed: u64,
    target_len: usize,
    channels: usize,
    ref_digests: &[String],
) -> NoiseSpec {
    let stream = if ref_digests.is_empty() {
        0u32
    } else {
        // Stable domain-separated FNV-1a 64-bit hash over ordered reference digests + SplitMix64
        // avalanche, forced non-zero (`| 1`) so I2I never collides with T2I stream `0`.
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in b"qwen-image-2.i2i-noise-stream/1:" {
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
    };
    NoiseSpec::new(
        Rng::TorchCpu,
        NoiseKey::new(seed, stream, 0),
        [1, target_len, channels],
        DType::F32,
    )
    .with_draw_order([0, 2, 1])
}

/// Extract ordered reference content digests from bound reference records for [`qwen2_latent_noise_spec`].
#[inline]
fn bound_ref_digests_from_refs(bound_refs: &[BoundReferenceRecord]) -> Vec<String> {
    bound_refs.iter().map(|r| r.digest.clone()).collect()
}

/// RAII request-scoped cleanup guard removing temporary staged reference images from the warm
/// [`ArtifactStore`] on EVERY completion path (normal completion, early error, or cancellation;
/// `S3`) while leaving any explicitly exported artifacts untouched.
struct StagedRefArtifactsGuard {
    store: Arc<Mutex<ArtifactStore>>,
    artifact_ids: Vec<String>,
}

impl StagedRefArtifactsGuard {
    fn new(store: Arc<Mutex<ArtifactStore>>) -> Self {
        Self {
            store,
            artifact_ids: Vec::new(),
        }
    }

    fn stage_rgb8_references(&mut self, refs: Vec<(u32, u32, Vec<u8>)>) -> Result<Vec<Media>> {
        let mut store = self.store.lock().unwrap_or_else(|e| e.into_inner());
        let mut handles = Vec::with_capacity(refs.len());
        for (rw, rh, rgb) in refs {
            let img = store
                .register_image_rgb8(rw, rh, rgb)
                .map_err(|e| ModelError::Execution(e.to_string()))?;
            self.artifact_ids.push(img.artifact_id().to_owned());
            handles.push(Media::Image(img));
        }
        Ok(handles)
    }
}

impl Drop for StagedRefArtifactsGuard {
    fn drop(&mut self) {
        if self.artifact_ids.is_empty() {
            return;
        }
        let mut store = self.store.lock().unwrap_or_else(|e| e.into_inner());
        for id in self.artifact_ids.drain(..) {
            store.remove(&id);
        }
    }
}

// ============================================================================
// Adapter Slot Discovery & Prompt Reference Alignment
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QwenImage2AdapterKind {
    FunAccPdd,
    StandardLora,
    ComposedView,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ActiveQwen2AdapterKey {
    slot_name: String,
    sha256: String,
    kind: &'static str,
}

#[derive(Debug, Clone)]
struct QwenImage2AdapterSlot {
    slot_name: String,
    kind: QwenImage2AdapterKind,
    checkpoint: Arc<Checkpoint>,
    sha256: String,
}

#[inline]
fn is_builtin_turbo_slot(slot_name: &str) -> bool {
    slot_name.rsplit('.').next().unwrap_or(slot_name) == "turbo_lora"
}

fn is_optional_companion_slot_name(slot_name: &str) -> bool {
    matches!(
        slot_name.rsplit('.').next().unwrap_or(slot_name),
        "turbo"
            | "turbo_lora"
            | "distill_lora"
            | "face_identity"
            | "birefnet"
            | "upscaler"
            | "rewriter"
            | "expander_i2i"
            | "expander_t2i"
    )
}

fn extract_adapter_slots(
    primary_ckpt: Option<&Arc<Checkpoint>>,
    primary_sha: &str,
    slots: &[AdapterCheckpointSlot],
    turbo: bool,
) -> Vec<QwenImage2AdapterSlot> {
    let mut out = Vec::new();
    if let Some(primary) = primary_ckpt
        && primary
            .header()
            .component("transformer")
            .is_some_and(|tf| tf.assets.contains_key(COMPOSED_ADAPTER_GRAPH_ASSET))
    {
        out.push(QwenImage2AdapterSlot {
            slot_name: "__composed_view__".into(),
            kind: QwenImage2AdapterKind::ComposedView,
            checkpoint: Arc::clone(primary),
            sha256: primary.id().sha256.clone(),
        });
    }
    for slot in slots {
        if (!turbo && is_builtin_turbo_slot(&slot.slot_name))
            || slot.checkpoint.id().sha256 == primary_sha
        {
            continue;
        }
        let Some(tf) = slot.checkpoint.header().component("transformer") else {
            continue;
        };
        let has_pdd = tf
            .tensors
            .iter()
            .any(|t| t.key == "proj_out.heads" || t.key == QWEN2_PDD_HEADS_KEY)
            || tf.assets.contains_key("pdd_config.json")
            || tf.assets.contains_key("transformer/pdd_config.json");
        let kind = if has_pdd {
            QwenImage2AdapterKind::FunAccPdd
        } else if !is_optional_companion_slot_name(&slot.slot_name)
            && tf.tensors.iter().any(|t| parse_lora_key(&t.key).is_some())
        {
            QwenImage2AdapterKind::StandardLora
        } else {
            continue;
        };
        out.push(QwenImage2AdapterSlot {
            slot_name: slot.slot_name.clone(),
            kind,
            checkpoint: Arc::clone(&slot.checkpoint),
            sha256: slot.checkpoint.id().sha256.clone(),
        });
    }
    out.sort_by(|a, b| a.slot_name.cmp(&b.slot_name).then(a.sha256.cmp(&b.sha256)));
    out
}

// ============================================================================
// Normalized Request & Input Decoding
// ============================================================================

#[derive(Debug, Clone)]
struct NormalizedQwenImage2Request {
    entrypoint: String,
    prompt_text: String,
    width: u32,
    height: u32,
    aspect_ratio: Option<String>,
    megapixels: Option<f64>,
    explicit_dimensions: bool,
    steps: usize,
    seed: u64,
    num_images: u32,
    turbo: bool,
    upscale: bool,
    upscale_source_prepended: bool,
    references: Vec<StagedMedia>,
    has_edit_target: bool,
    promoted_edit_from_index: Option<usize>,
    edit_frame: Option<EditFrame>,
    transparent: bool,
    output_format: ImageFormat,
    adjustments: Vec<Value>,
}

impl NormalizedQwenImage2Request {
    fn effective_prompt(&self) -> String {
        let prompt_ref_count = self
            .references
            .len()
            .saturating_sub(usize::from(self.upscale_source_prepended));
        let renumbered = match self.promoted_edit_from_index {
            Some(orig) => {
                renumber_promoted_angle_ref_labels(&self.prompt_text, orig, prompt_ref_count)
            }
            None => self.prompt_text.clone(),
        };
        let aligned = if self.upscale_source_prepended && self.references.len() > 1 {
            shift_angle_ref_labels(&renumbered, self.references.len() - 1)
        } else {
            renumbered
        };
        wrap_qwen_image_2_transparent_prompt(&aligned, self.transparent)
    }

    fn resolve_effective_dimensions(&self, src_dims: Option<(u32, u32)>) -> Result<(u32, u32)> {
        if let Some((fw, fh)) = resolve_inherited_canvas_aspect(
            self.explicit_dimensions,
            self.upscale || self.has_edit_target,
            if self.upscale { None } else { self.edit_frame },
            src_dims,
        ) {
            return resolve_qwen_image_2_size(
                fw,
                fh,
                self.megapixels.unwrap_or(DEFAULT_IMAGE_MEGAPIXELS),
            )
            .map_err(ModelError::InvalidInput);
        }
        Ok((self.width, self.height))
    }

    fn resolve_ref_dims(
        &self,
        idx: usize,
        src_w: u32,
        src_h: u32,
        canvas_w: u32,
        canvas_h: u32,
    ) -> Result<(u32, u32)> {
        if src_w == 0 || src_h == 0 {
            return Err(ModelError::InvalidInput(format!(
                "Qwen-Image 2.1 reference image has zero dimension: {src_w}x{src_h}"
            )));
        }
        if idx == 0 && (self.upscale || self.has_edit_target || self.edit_frame.is_some()) {
            if self.upscale
                || self.edit_frame.is_some()
                || !aspect_ratio_mismatches(src_w, src_h, canvas_w, canvas_h)
            {
                return if u64::from(canvas_w) * u64::from(canvas_h) <= QWEN2_MAX_PIXELS {
                    Ok((canvas_w, canvas_h))
                } else {
                    resolve_qwen_image_2_size(canvas_w, canvas_h, 16.0)
                        .map_err(ModelError::InvalidInput)
                };
            }
            let canvas_mp = (f64::from(canvas_w) * f64::from(canvas_h)) / ((1u64 << 20) as f64);
            return resolve_qwen_image_2_size(src_w, src_h, canvas_mp)
                .map_err(ModelError::InvalidInput);
        }
        Ok(calculate_qwen2_reference_dimensions(src_w, src_h)?)
    }

    fn resolve_staged(&mut self, staged: &StagedInputs) -> Result<()> {
        for (i, r) in self.references.iter_mut().enumerate() {
            r.resolve(&format!("reference_images[{i}]"), MediaKind::Image, staged)?;
        }
        Ok(())
    }
}

struct CommonQwen2Fields {
    prompt: PromptInput,
    aspect_ratio: Option<AspectRatio>,
    megapixels: Option<f64>,
    width: Option<u32>,
    height: Option<u32>,
    seed: Option<u64>,
    steps: Option<i64>,
    turbo: bool,
    upscale: bool,
    upscale_image: Option<StagedMedia>,
    edit_frame: Option<cozy_model_catalog::shared::EditFrame>,
    transparent: bool,
}

fn normalize_qwen2(ep: &str, f: CommonQwen2Fields) -> Result<NormalizedQwenImage2Request> {
    strassen_model::geometry::validate_megapixels(f.megapixels)?;
    let (prompt_text, mut references, edit) = strassen_model::media::take_edit_references(
        f.prompt,
        "Qwen-Image 2.1",
        QWEN2_MAX_REFERENCES,
    )?;
    let mut upscale_source_prepended = false;
    if f.upscale
        && let Some(img) = f.upscale_image
    {
        if references.len() > QWEN2_UPSCALE_MAX_EXTRA_REFERENCES {
            return Err(ModelError::InvalidInput(format!(
                "qwen-image-2/upscale accepts at most {QWEN2_UPSCALE_MAX_EXTRA_REFERENCES} extra reference images"
            )));
        }
        references.insert(0, img);
        upscale_source_prepended = true;
    }
    let edit_frame = strassen_model::geometry::validated_edit_frame(
        f.edit_frame.map(|ef| [ef.x, ef.y, ef.w, ef.h]),
    )?;
    let eff_turbo = ep.contains("turbo") || f.turbo;
    let explicit_dimensions = f.width.is_some() || f.height.is_some() || f.aspect_ratio.is_some();
    let (rw, rh) = strassen_model::geometry::aspect_pair_u32(f.aspect_ratio.as_ref());
    let (ar_w, ar_h) =
        resolve_qwen_image_2_size(rw, rh, f.megapixels.unwrap_or(DEFAULT_IMAGE_MEGAPIXELS))
            .map_err(ModelError::InvalidInput)?;
    let ((width, height), adjustments) = strassen_model::geometry::resolve_image_overrides(
        (f.width, f.height),
        (ar_w, ar_h),
        SizeRule::new(QWEN2_SIZE_MULTIPLE, 64, 4096),
    )?;
    let steps = strassen_model::prepare::positive_steps(f.steps, default_steps(eff_turbo))?;

    Ok(NormalizedQwenImage2Request {
        entrypoint: ep.to_owned(),
        prompt_text,
        width,
        height,
        aspect_ratio: f.aspect_ratio.map(|a| a.as_str().to_owned()),
        megapixels: if f.upscale {
            Some(f.megapixels.unwrap_or(DEFAULT_IMAGE_MEGAPIXELS))
        } else {
            f.megapixels
        },
        explicit_dimensions,
        steps,
        seed: f.seed.unwrap_or(42),
        num_images: 1,
        turbo: eff_turbo,
        upscale: f.upscale,
        upscale_source_prepended,
        references,
        has_edit_target: !f.upscale && edit.is_some(),
        promoted_edit_from_index: edit.filter(|&i| i > 0),
        edit_frame,
        transparent: f.transparent,
        output_format: ImageFormat::Webp,
        adjustments,
    })
}

fn resize_rgba8_and_rgb8(
    rgba: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Result<(Vec<u8>, Vec<u8>)> {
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
        RoundingMode::TiesToEven,
    )
    .map_err(|e| ModelError::InvalidInput(format!("Qwen-Image 2.1 RGBA resize failed: {e}")))?;
    let r_rgb = resize_cover_crop_rgb8(
        &rgb_over_white,
        src_w as usize,
        src_h as usize,
        dst_w as usize,
        dst_h as usize,
        RoundingMode::TiesToEven,
    )
    .map_err(|e| ModelError::InvalidInput(format!("Qwen-Image 2.1 VLM RGB resize failed: {e}")))?;
    Ok((r_rgba, r_rgb))
}

fn rgba8_to_vae_host_tensor(
    rgba: &[u8],
    w: u32,
    h: u32,
    dst_channels: usize,
) -> Result<HostTensor> {
    let bytes = rgb_or_rgba_bytes_to_planar_bf16_neg1_pos1(rgba, 4, dst_channels, w, h)?;
    HostTensor::from_raw(
        TensorDesc::new(
            vec![1, dst_channels, h as usize, w as usize],
            DType::Bf16,
            Layout::Nchw,
        ),
        bytes,
    )
    .map_err(|e| ModelError::Execution(e.to_string()))
}

// ============================================================================
// On-Device Request Execution (`Request<'r>` + Single-Graph Denoise + Unified VAE)
// ============================================================================

struct RunRequestEnv {
    cfg: QwenImage2Config,
    vae_cfg: QwenImage21VaeConfig,
    prompt_text: String,
    native_te_drop_prefix: Option<u32>,
    media_handles: Vec<Media>,
    bound_ref_digests: Vec<String>,
    ref_tensors: Vec<HostTensor>,
    ref_grids: Vec<(u32, u32)>,
    eff_w: u32,
    eff_h: u32,
    target_grid: (u32, u32),
    sigmas_f64: Vec<f64>,
    sampler: Sampler,
    pdd_steps: Option<usize>,
    use_int8_attn: bool,
    exact_attn_layers: Vec<usize>,
    seed: u64,
    num_images: u32,
    tap_enabled: bool,
}

struct SingleImageOutput {
    seed: u64,
    decoded_nchw: HostTensor,
    init_noise_f32: Option<Vec<f32>>,
    v0_f32: Option<Vec<f32>>,
    final_latent_f32: Option<Vec<f32>>,
}

struct RequestRunOutput {
    text_shape: Vec<usize>,
    text_hidden_f32: Option<Vec<f32>>,
    images: Vec<SingleImageOutput>,
}

#[allow(clippy::too_many_arguments)]
fn step_and_euler<'g>(
    ops: &strassen::prelude::Ops<'g>,
    x: strassen::prelude::Value<'g>,
    t_sin: strassen::prelude::Value<'g>,
    ct: strassen::prelude::Value<'g>,
    st: strassen::prelude::Value<'g>,
    pkv: &[strassen::prelude::Value<'g>],
    step_v: &strassen::prelude::Step<'g>,
    env: &RunRequestEnv,
    pdd_step: Option<usize>,
) -> AuthorResult<(strassen::prelude::Value<'g>, strassen::prelude::Value<'g>)> {
    let pred = forward_step(
        ops,
        x,
        t_sin,
        ct,
        st,
        pkv,
        &env.cfg,
        pdd_step,
        env.use_int8_attn,
        &env.exact_attn_layers,
    )?;
    let (next_x, _) = env
        .sampler
        .step_op(ops, step_v, x, Prediction::Velocity(pred), &[])?;
    Ok((next_x, pred))
}

async fn run_qwen2_request<'a, 'r>(
    req: &'a mut Request<'r>,
    env: &'a RunRequestEnv,
) -> AuthorResult<RequestRunOutput> {
    let t_req0 = std::time::Instant::now();
    // 1. Encode prompt (+ ordered reference images) via Qwen3-VL directly on-device (`P3`).
    req.progress(0, 0, STAGE_ENCODING_PROMPT);
    let formatted_native = env
        .native_te_drop_prefix
        .map(|_| format_qwen_image_2_prompt(&env.prompt_text, env.media_handles.len()));
    let encoded = if let (Some(drop_prefix), Some(formatted)) =
        (env.native_te_drop_prefix, formatted_native.as_deref())
    {
        let te_spec = qwen_image_2_raw_encode(formatted, &env.media_handles, drop_prefix, 0);
        req.encode_text("text_encoder", &te_spec).reusable().await?
    } else {
        let te_spec = qwen_image_2_encode(&env.prompt_text, &env.media_handles, None, 0, 0);
        req.encode_text("text_encoder", &te_spec).reusable().await?
    };
    let te_ms = t_req0.elapsed().as_secs_f64() * 1000.0;
    let expected_ctx_dim = env.cfg.context_in_dim as usize;
    let text_shape = encoded.hidden.shape().to_vec();
    let text_seq_len = match text_shape.as_slice() {
        &[s, c] if s > 0 && c == expected_ctx_dim => s,
        &[1, s, c] if s > 0 && c == expected_ctx_dim => s,
        other => {
            return Err(AuthorError::InvalidShape {
                op: "qwen_image_2::encode_text".into(),
                detail: format!(
                    "Qwen3-VL hidden shape {other:?} != expected [S>0, {expected_ctx_dim}]"
                ),
            });
        }
    };
    let text_hidden_f32 = if env.tap_enabled {
        Some(req.readback(&encoded.hidden).await?.to_f32()?)
    } else {
        None
    };
    let has_padded_tokens = encoded.meta.kinds.iter().any(|&k| k == TokenKind::Pad);

    // 2. Encode optional reference images on device via unified Qwen-Image VAE.
    let ref_latents: Option<Tensor<'r>> = if env.ref_tensors.is_empty() {
        None
    } else {
        let mut enc_refs = Vec::with_capacity(env.ref_tensors.len());
        for ht in &env.ref_tensors {
            enc_refs.push(
                qwen_image_vae_encode_packed_on_request(req, QWEN2_VAE_SLOT, ht, &env.vae_cfg)
                    .await?,
            );
        }
        if enc_refs.len() == 1 {
            Some(enc_refs.remove(0))
        } else {
            Some(req.compute(&enc_refs, |ops, rs| ops.concat(&rs, 1)).await?)
        }
    };

    // 3. Derive 3-axis M-RoPE (`NdRope`) + block-causal prefix layout once per request.
    let layout = build_joint_layout(
        text_seq_len,
        env.target_grid,
        &env.ref_grids,
        encoded.meta.image_pad_mask.as_deref(),
        has_padded_tokens,
        env.cfg.axes_dims_rope,
    )
    .map_err(|e| AuthorError::InvalidOp {
        op: "qwen_image_2::build_joint_layout".into(),
        detail: e.to_string(),
    })?;
    let prefix_rope = layout.rope.slice_tokens(0, layout.prefix_len)?;
    let target_rope = layout
        .rope
        .slice_tokens(layout.prefix_len, layout.target_len)?;
    let cos_prefix = req.import(prefix_rope.cos_host_tensor(DType::F32)?).await?;
    let sin_prefix = req.import(prefix_rope.sin_host_tensor(DType::F32)?).await?;
    let cos_target = req.import(target_rope.cos_host_tensor(DType::F32)?).await?;
    let sin_target = req.import(target_rope.sin_host_tensor(DType::F32)?).await?;

    let t_dim = env.cfg.timestep_embed_dim as usize;
    let t_zero_sin = req
        .import(HostTensor::from_raw(
            TensorDesc::contiguous(vec![1, t_dim], DType::Bf16),
            timestep_sinusoidal_bf16(&[0.0], t_dim),
        )?)
        .await?;

    // 4. Run `forward_prefix` ONCE: all 64 `(k_prefix, v_prefix)` tensors stay 100% on device.
    let t_prefix0 = std::time::Instant::now();
    let prefix_runs = &layout.prefix_runs;
    let prefix_segments = &layout.token_metadata.prefix_segments;
    let prefix_kv: Vec<Tensor<'r>> = req
        .compute_many(
            &(
                (&encoded.hidden, &ref_latents),
                (&t_zero_sin, &cos_prefix, &sin_prefix),
            ),
            |ops, ((p, refs), (t0, cp, sp))| {
                forward_prefix(
                    ops,
                    p,
                    refs,
                    t0,
                    cp,
                    sp,
                    prefix_runs,
                    prefix_segments,
                    &env.cfg,
                )
            },
        )
        .await?;
    let prefix_ms = t_prefix0.elapsed().as_secs_f64() * 1000.0;

    // 5. Pre-import per-step sinusoidal timestep embeddings BEFORE step 0 (0 B H2D in loop).
    let t_imp0 = std::time::Instant::now();
    let steps: Vec<_> = env.sampler.steps().collect();
    let mut step_t_sins = Vec::with_capacity(steps.len());
    for step in &steps {
        let sigma_f64 = env
            .sigmas_f64
            .get(step.index())
            .copied()
            .unwrap_or_else(|| f64::from(step.sigma()));
        let t_val = qwen2_model_timestep(sigma_f64);
        step_t_sins.push(
            req.import(HostTensor::from_raw(
                TensorDesc::contiguous(vec![1, t_dim], DType::Bf16),
                timestep_sinusoidal_bf16(&[t_val], t_dim),
            )?)
            .await?,
        );
    }
    let step_import_ms = t_imp0.elapsed().as_secs_f64() * 1000.0;

    // 6. Denoise: fuse `forward_step` + `sampler.step_op` into ONE `req.advance` graph per step
    //    so all 40 base steps capture ONCE and replay ONE CUDA Graph 39 times with 0 stalls!
    let t_denoise0 = std::time::Instant::now();
    let in_c = env.cfg.packed_in_channels() as usize;
    let num_images = env.num_images.max(1);
    let mut images = Vec::with_capacity(num_images as usize);
    for img_idx in 0..num_images {
        req.check_cancelled()?;
        let img_seed = env.seed.wrapping_add(u64::from(img_idx));
        let noise_spec =
            qwen2_latent_noise_spec(img_seed, layout.target_len, in_c, &env.bound_ref_digests);
        let init_tensor = req.noise(&noise_spec)?;
        let init_noise_f32 = if env.tap_enabled {
            Some(req.readback(&init_tensor).await?.to_f32()?)
        } else {
            None
        };
        let mut latent: State<'r> = req.state(init_tensor).await?;
        let mut v0_f32: Option<Vec<f32>> = None;

        req.progress(0, 0, STAGE_DENOISING);
        for step in &steps {
            req.check_cancelled()?;
            let step_idx = step.index();
            let pdd_step = env.pdd_steps.map(|n| step_idx.min(n.saturating_sub(1)));
            let step_inputs = (
                &step_t_sins[step_idx],
                &cos_target,
                &sin_target,
                &prefix_kv,
                step,
            );
            if env.tap_enabled && step_idx == 0 {
                let pred_t = req
                    .advance_with_output(
                        &mut latent,
                        &step_inputs,
                        |ops, x, (ts, ct, st, pkv, sv)| {
                            step_and_euler(ops, x, ts, ct, st, &pkv, &sv, env, pdd_step)
                        },
                    )
                    .await?;
                v0_f32 = Some(req.readback(&pred_t).await?.to_f32()?);
            } else {
                req.advance(
                    &mut latent,
                    &step_inputs,
                    |ops, x, (ts, ct, st, pkv, sv)| {
                        Ok(step_and_euler(ops, x, ts, ct, st, &pkv, &sv, env, pdd_step)?.0)
                    },
                )
                .await?;
            }
            req.progress(step_idx + 1, step.total(), STAGE_DENOISING);
            let _ = req.maybe_yield(step_idx, step.total())?;
        }

        let final_latent = latent.finish();
        let final_latent_f32 = if env.tap_enabled {
            Some(req.readback(&final_latent).await?.to_f32()?)
        } else {
            None
        };

        let denoise_ms = t_denoise0.elapsed().as_secs_f64() * 1000.0;
        req.progress(0, 0, STAGE_DECODING);
        let t_vae0 = std::time::Instant::now();
        let decoded_nchw = qwen_image_vae_decode_packed_on_request(
            req,
            QWEN2_VAE_SLOT,
            &final_latent,
            env.eff_w,
            env.eff_h,
            &env.vae_cfg,
        )
        .await?;
        let vae_ms = t_vae0.elapsed().as_secs_f64() * 1000.0;
        tracing::info!(
            img_idx,
            te_ms = format_args!("{te_ms:.1}"),
            prefix_ms = format_args!("{prefix_ms:.1}"),
            step_import_ms = format_args!("{step_import_ms:.1}"),
            denoise_ms = format_args!("{denoise_ms:.1}"),
            vae_ms = format_args!("{vae_ms:.1}"),
            total_ms = format_args!("{:.1}", t_req0.elapsed().as_secs_f64() * 1000.0),
            "Qwen-Image 2.1 stage timings"
        );
        images.push(SingleImageOutput {
            seed: img_seed,
            decoded_nchw,
            init_noise_f32,
            v0_f32,
            final_latent_f32,
        });
    }

    Ok(RequestRunOutput {
        text_shape,
        text_hidden_f32,
        images,
    })
}

// ============================================================================
// Warm `ModelSession` + Thin `ModelPlugin`
// ============================================================================

/// Warm GPU session for Qwen-Image 2.1 (`_/qwen-image-2`). Field order is safety-critical:
/// `host` drops BEFORE `engine`.
pub struct QwenImage2Session {
    host: HostAuthorSession,
    cfg: QwenImage2Config,
    vae_cfg: QwenImage21VaeConfig,
    dominant_lane: QuantLane,
    native_te_drop_prefix: Option<u32>,
    primary_checkpoint: Option<Arc<Checkpoint>>,
    primary_sha256: String,
    active_adapters: Vec<ActiveQwen2AdapterKey>,
    active_adapter_names: Vec<String>,
    active_pdd_plan: Option<PddPlan>,
    engine: Arc<Engine>,
}

impl QwenImage2Session {
    /// Atomically replace the active adapter stack AND companion PDD output heads on `self.host`
    /// (`§1.5`): both the PDD head slices and every adapter overlay are validated before any store
    /// mutation, and on any failure (including a failed FIRST activation with no prior PDD heads)
    /// adapters, PDD overrides, slot membership, and store revision roll back atomically!
    fn apply_adapter_stack_atomic(
        &mut self,
        requested_keys: Vec<ActiveQwen2AdapterKey>,
        pdd_overlay: Option<(String, LoadedPddOverlay)>,
        standard_loras: Vec<(String, Arc<LoraSet>)>,
    ) -> Result<()> {
        let mut new_stack: Vec<(String, AdapterOverlay)> =
            Vec::with_capacity(standard_loras.len() + usize::from(pdd_overlay.is_some()));
        let mut new_names: Vec<String> = Vec::with_capacity(new_stack.capacity());

        let (new_pdd_plan, new_pdd_heads) = if let Some((name, overlay)) = pdd_overlay {
            new_names.push(name.clone());
            new_stack.push((
                name,
                AdapterOverlay::from_lora_set(overlay.lora).with_slot(WeightSlot::DEFAULT),
            ));
            (Some(overlay.plan), Some(overlay.heads))
        } else {
            (None, None)
        };

        for (name, loras) in standard_loras {
            new_names.push(name.clone());
            new_stack.push((
                name,
                AdapterOverlay::from_lora_set(loras).with_slot(WeightSlot::DEFAULT),
            ));
        }

        self.host.set_adapter_stack_with_dim0_slices(
            new_stack,
            Some((QWEN2_PDD_SLOT, "pdd_head", new_pdd_heads.as_ref())),
        )?;

        self.active_pdd_plan = new_pdd_plan;
        self.active_adapter_names = new_names;
        self.active_adapters = requested_keys;
        Ok(())
    }

    fn sync_adapters(&mut self, weights: &WeightSlots, turbo: bool) -> Result<()> {
        let bound_arc = weights.resource::<Vec<AdapterCheckpointSlot>>(ADAPTER_SLOTS_RESOURCE_KEY);
        let bound_slots = bound_arc.as_deref().map(Vec::as_slice).unwrap_or(&[]);
        let primary_ckpt = self
            .primary_checkpoint
            .as_ref()
            .or_else(|| weights.checkpoint("transformer"));
        let adapter_slots =
            extract_adapter_slots(primary_ckpt, &self.primary_sha256, bound_slots, turbo);
        let requested_keys: Vec<ActiveQwen2AdapterKey> = adapter_slots
            .iter()
            .map(|s| ActiveQwen2AdapterKey {
                slot_name: s.slot_name.clone(),
                sha256: s.sha256.clone(),
                kind: match s.kind {
                    QwenImage2AdapterKind::ComposedView => "composed_view",
                    QwenImage2AdapterKind::FunAccPdd => "fun_acc_pdd",
                    QwenImage2AdapterKind::StandardLora => "standard_lora",
                },
            })
            .collect();
        if self.active_adapters == requested_keys {
            return Ok(());
        }

        let t_swap = std::time::Instant::now();
        let mut pdd_overlay: Option<(String, LoadedPddOverlay)> = None;
        let mut standard_loras: Vec<(String, Arc<LoraSet>)> = Vec::new();
        for slot in &adapter_slots {
            match slot.kind {
                QwenImage2AdapterKind::ComposedView => {
                    let composed = load_composed_view_adapters(&slot.checkpoint).map_err(|e| {
                        ModelError::Weights(format!(
                            "Qwen-Image 2.1 composed adapter view ({}): {e}",
                            slot.sha256
                        ))
                    })?;
                    if let Some(pdd) = composed.pdd {
                        pdd_overlay = Some((format!("__composed_pdd__:{}", slot.sha256), pdd));
                    }
                    standard_loras.extend(composed.loras);
                }
                QwenImage2AdapterKind::FunAccPdd => {
                    let name = format!("{}:{}", slot.slot_name, slot.sha256);
                    let overlay =
                        load_pdd_overlay_from_checkpoint(&slot.checkpoint, name.clone(), 1.0)
                            .map_err(|e| {
                                ModelError::Weights(format!(
                                    "Qwen-Image 2.1 Fun-Acc PDD slot {:?}: {e}",
                                    slot.slot_name
                                ))
                            })?;
                    pdd_overlay = Some((name, overlay));
                }
                QwenImage2AdapterKind::StandardLora => {
                    let name = format!("{}:{}", slot.slot_name, slot.sha256);
                    let loras = load_lora_from_checkpoint(&slot.checkpoint, name.clone(), 1.0)
                        .map_err(|e| {
                            ModelError::Weights(format!(
                                "Qwen-Image 2.1 LoRA slot {:?}: {e}",
                                slot.slot_name
                            ))
                        })?;
                    standard_loras.push((name, loras));
                }
            }
        }

        self.apply_adapter_stack_atomic(requested_keys, pdd_overlay, standard_loras)?;
        tracing::info!(
            adapters = self.active_adapters.len(),
            turbo,
            swap_ms = t_swap.elapsed().as_secs_f64() * 1000.0,
            "Qwen-Image 2.1 synced runtime adapters atomically on warm HostAuthorSession"
        );
        Ok(())
    }
}

impl ModelSession for QwenImage2Session {
    fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(&self.engine)]
    }
    fn supports_host_ram_demotion(&self) -> bool {
        true
    }
    fn handles_own_adapters(&self) -> bool {
        true
    }
    fn release_scratch(&mut self) {
        self.host.drain_for_yield();
    }
    fn demote(&mut self) {
        self.host.drain_all_for_release();
        self.engine.release_ephemeral_buffers();
        let _ = self.engine.reclaim_own_vmm_weights();
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

#[derive(Debug, Clone, Default)]
pub struct QwenImage2Plugin;

impl QwenImage2Plugin {
    pub fn new() -> Self {
        Self
    }

    fn execute_normalized(
        &self,
        ctx: &mut RunCtx<'_>,
        req: NormalizedQwenImage2Request,
    ) -> Result<ModelOutput> {
        let weights = ctx.weights().clone();
        let (cfg, vae_cfg, dominant_lane, pdd_plan, native_te_drop_prefix) = {
            let sess = ctx.ensure_session::<QwenImage2Session>(self)?;
            sess.sync_adapters(&weights, req.turbo)?;
            (
                sess.cfg.clone(),
                sess.vae_cfg.clone(),
                sess.dominant_lane,
                sess.active_pdd_plan.clone(),
                sess.native_te_drop_prefix,
            )
        };
        if req.turbo && pdd_plan.is_none() {
            return Err(ModelError::InvalidInput(
                "Qwen-Image 2.1 `turbo: true` requires a bound Fun-Acc PDD adapter (`turbo_lora`)"
                    .into(),
            ));
        }

        let vae_scale = vae_cfg.spatial_scale_factor();
        let align = vae_scale.max(QWEN2_SIZE_MULTIPLE.min(vae_scale * 2));
        let mut ref_decoded = Vec::with_capacity(req.references.len());
        let mut bound_refs = Vec::with_capacity(req.references.len());
        for (idx, r) in req.references.iter().enumerate() {
            let (w, h, rgba, digest) = decode_staged_image_rgba(r)?;
            ref_decoded.push((w, h, rgba));
            bound_refs.push(BoundReferenceRecord {
                digest,
                role: if req.has_edit_target && idx == 0 {
                    "edit".into()
                } else {
                    "reference".into()
                },
            });
        }

        let (eff_w, eff_h) =
            req.resolve_effective_dimensions(ref_decoded.first().map(|&(w, h, _)| (w, h)))?;
        if !eff_w.is_multiple_of(align) || !eff_h.is_multiple_of(align) {
            return Err(ModelError::InvalidInput(format!(
                "Qwen-Image 2.1 dimensions ({eff_w}x{eff_h}) must be multiples of {align}"
            )));
        }

        let mut ref_tensors = Vec::with_capacity(ref_decoded.len());
        let mut ref_grids = Vec::with_capacity(ref_decoded.len());
        let mut ref_rgb_for_vlm: Vec<(u32, u32, Vec<u8>)> = Vec::with_capacity(ref_decoded.len());
        let mut raw_edit_source: Option<SourceImage> = None;
        let mut outpaint_mask: Option<Vec<u8>> = None;

        for (idx, (w, h, rgba)) in ref_decoded.into_iter().enumerate() {
            let is_primary_edit =
                idx == 0 && !req.upscale && (req.has_edit_target || req.edit_frame.is_some());
            if is_primary_edit
                && let Some(ef) = req.edit_frame
                && (!ef.is_identity() || aspect_ratio_mismatches(w, h, eff_w, eff_h))
            {
                let rgb_white = composite_rgba8_over_white(&rgba);
                let full_rgb = prepare_edit_frame(&rgb_white, w, h, &ef, eff_w, eff_h)
                    .map_err(ModelError::InvalidInput)?;
                outpaint_mask = full_rgb.mask_gray;
                let full_rgba = prepare_edit_frame_rgba8(&rgba, w, h, &ef, eff_w, eff_h)
                    .map_err(ModelError::InvalidInput)?;
                if req.has_edit_target
                    && outpaint_paste_allowed(outpaint_mask.as_deref(), &ef, w, h, eff_w, eff_h)
                {
                    raw_edit_source = Some(
                        SourceImage::rgba8(eff_w as usize, eff_h as usize, full_rgba.clone())
                            .map_err(|e| ModelError::InvalidInput(e.to_string()))?,
                    );
                }
                let (rw, rh) = req.resolve_ref_dims(idx, w, h, eff_w, eff_h)?;
                let (vlm_rgb, vae_rgba) = if (rw, rh) == (eff_w, eff_h) {
                    (full_rgb.rgb, full_rgba)
                } else {
                    (
                        prepare_edit_frame(&rgb_white, w, h, &ef, rw, rh)
                            .map_err(ModelError::InvalidInput)?
                            .rgb,
                        prepare_edit_frame_rgba8(&rgba, w, h, &ef, rw, rh)
                            .map_err(ModelError::InvalidInput)?,
                    )
                };
                ref_rgb_for_vlm.push((rw, rh, vlm_rgb));
                ref_tensors.push(rgba8_to_vae_host_tensor(
                    &vae_rgba,
                    rw,
                    rh,
                    vae_cfg.in_channels,
                )?);
                ref_grids.push((rh / vae_scale, rw / vae_scale));
                continue;
            }
            let (tw, th) = req.resolve_ref_dims(idx, w, h, eff_w, eff_h)?;
            let (r_rgba, r_rgb) = resize_rgba8_and_rgb8(&rgba, w, h, tw, th)?;
            ref_rgb_for_vlm.push((tw, th, r_rgb));
            ref_tensors.push(rgba8_to_vae_host_tensor(
                &r_rgba,
                tw,
                th,
                vae_cfg.in_channels,
            )?);
            ref_grids.push((th / vae_scale, tw / vae_scale));
        }

        let target_grid = (eff_h / vae_scale, eff_w / vae_scale);
        let target_len = (target_grid.0 as usize) * (target_grid.1 as usize);
        let (use_int8_attn, exact_attn_layers) = resolve_dit_attention_policy(
            ctx,
            "qwen-image-2",
            dominant_lane,
            cfg.attention_head_dim as usize,
            target_len,
        )?;

        let sigmas_f64 = match pdd_plan.as_ref() {
            Some(plan) => plan.sigmas.clone(),
            None => build_qwen2_schedule(
                &QwenImage2SchedulerConfig::base_21(),
                req.steps.max(1),
                target_len,
            ),
        };
        let sigmas_f32: Vec<f32> = sigmas_f64.iter().map(|&s| s as f32).collect();
        let grid = Grid::sigmas(sigmas_f32, SigmaSpace::Flow)
            .map_err(|e| ModelError::Execution(e.to_string()))?;
        let sampler = Sampler::new(SamplerKind::Euler, grid, PredictionKind::Velocity)
            .map_err(|e| ModelError::Execution(e.to_string()))?;
        let actual_steps = sampler.num_steps().max(1);
        ctx.engine().set_planned_denoise_steps(Some(actual_steps));

        let effective_prompt = req.effective_prompt();
        let te_tpl = qwen_image_2_text_encode_request(
            &effective_prompt,
            Vec::new(),
            0,
            Some(cfg.context_in_dim as usize),
        );
        let bound_ref_digests = bound_ref_digests_from_refs(&bound_refs);
        let tap_enabled = ctx.tap_enabled();
        let pdd_steps = pdd_plan.as_ref().map(|p| p.steps);
        let in_c = cfg.packed_in_channels() as usize;

        let (run_out, vram_telemetry) = ctx
            .with_session_split(|sess_dyn, ctx| -> Result<_> {
                let sess = sess_dyn
                    .as_any_mut()
                    .downcast_mut::<QwenImage2Session>()
                    .ok_or_else(|| {
                        ModelError::Execution("attached session is not QwenImage2Session".into())
                    })?;
                if native_te_drop_prefix.is_none() {
                    sess.host.set_text_encode_template(Some(te_tpl));
                }
                // `S3`: RAII guard guarantees every temporary reference image is removed from the
                // warm `ArtifactStore` on normal completion, early error, AND cancellation!
                let mut ref_guard =
                    StagedRefArtifactsGuard::new(Arc::clone(sess.host.artifact_store()));
                let media_handles = ref_guard.stage_rgb8_references(ref_rgb_for_vlm)?;
                let env = RunRequestEnv {
                    cfg,
                    vae_cfg: vae_cfg.clone(),
                    prompt_text: effective_prompt.clone(),
                    native_te_drop_prefix,
                    media_handles,
                    bound_ref_digests,
                    ref_tensors,
                    ref_grids,
                    eff_w,
                    eff_h,
                    target_grid,
                    sigmas_f64,
                    sampler,
                    pdd_steps,
                    use_int8_attn,
                    exact_attn_layers,
                    seed: req.seed,
                    num_images: req.num_images,
                    tap_enabled,
                };
                let out = sess
                    .host
                    .run_request_with(ctx, actual_steps, &env, |r, e| {
                        Box::pin(run_qwen2_request(r, e))
                    })?;
                drop(ref_guard);
                let vram = sess.host.last_request_vram_telemetry();
                let st = sess.host.backend_stats();
                tracing::info!(
                    lane = ?sess.dominant_lane,
                    native_te = native_te_drop_prefix.is_some(),
                    steps = actual_steps,
                    cuda_graph_captures = st.cuda_graph_captures,
                    cuda_graph_replays = st.cuda_graph_replays,
                    cuda_graph_fallbacks = st.cuda_graph_fallbacks,
                    pinned_dma_bytes = st.pinned_dma_bytes_total,
                    pinned_uploaded_last = st.pinned_bytes_uploaded_last_run,
                    resident_pinned_bytes = st.resident_pinned_bytes,
                    peak_vram_bytes = vram.peak_vram_bytes,
                    end_residency_bytes = vram.end_residency_bytes,
                    vram_cap_bytes = vram.vram_cap_bytes,
                    vram_samples = vram.sample_count,
                    vram_source = vram.sample_source,
                    "Qwen-Image 2.1 request complete"
                );
                Ok((out, vram))
            })
            .ok_or_else(|| ModelError::Execution("missing QwenImage2Session".into()))??;

        if tap_enabled && let Some(ref tf32) = run_out.text_hidden_f32 {
            ctx.tap_f32("text.hidden", None, run_out.text_shape.clone(), tf32);
        }

        let peak_vram_bytes = vram_telemetry.peak_vram_bytes;
        let total_images = run_out.images.len();
        let mut artifacts = Vec::with_capacity(total_images);
        for (img_idx, img) in run_out.images.into_iter().enumerate() {
            if tap_enabled {
                if let Some(ref v0) = img.v0_f32 {
                    ctx.tap_f32("v.step0", Some(0), vec![target_len, in_c], v0);
                }
                if let Some(ref lf) = img.final_latent_f32 {
                    ctx.tap_f32("latent.final", None, vec![target_len, in_c], lf);
                }
                let tap_shape = [target_len, in_c];
                ctx.emit_standard_diffusion_taps(&StandardDiffusionTaps {
                    prompt_embeds: run_out.text_hidden_f32.as_deref().map(|vals| FloatTapView {
                        shape: &run_out.text_shape,
                        values: vals,
                        step: None,
                    }),
                    init_noise: img.init_noise_f32.as_deref().map(|vals| FloatTapView {
                        shape: &tap_shape,
                        values: vals,
                        step: Some(0),
                    }),
                    final_latent: img.final_latent_f32.as_deref().map(|vals| FloatTapView {
                        shape: &tap_shape,
                        values: vals,
                        step: None,
                    }),
                    decoded_rgb: None,
                })?;
            }

            let pixels_f32 = img
                .decoded_nchw
                .to_f32()
                .map_err(|e| ModelError::Execution(e.to_string()))?;
            let decoded = postprocess_decoded_nchw_f32(
                &pixels_f32,
                vae_cfg.out_channels,
                eff_h as usize,
                eff_w as usize,
            )
            .map_err(|e| ModelError::Execution(format!("Qwen-Image 2.1 VAE postprocess: {e}")))?;

            let (out_w, out_h) = (decoded.width, decoded.height);
            let mut rgba = decoded.into_rgba8();
            if req.has_edit_target
                && !req.upscale
                && let Some(mask) = outpaint_mask.as_deref()
                && let Some(src) = raw_edit_source.as_ref()
            {
                let (preserved, _) = preserve_unchanged_rgba8_masked(
                    src,
                    Some(mask),
                    rgba,
                    out_w as usize,
                    out_h as usize,
                    &KeepUnchangedConfig::default(),
                )
                .map_err(|e| ModelError::Execution(format!("edit preservation failed: {e}")))?;
                rgba = preserved;
            }

            let artifact = ctx.encode_image_artifact(
                DecodedImagePixels::Rgba8 {
                    bytes: &rgba,
                    keep_alpha: false,
                },
                out_w,
                out_h,
                req.output_format,
                Some(img.seed),
                Some(effective_prompt.clone()),
                ImageTaps::Every,
            )?;
            ctx.progress(img_idx + 1, total_images);
            artifacts.push(artifact);
        }

        let meta_mut = ctx.run_meta_mut();
        meta_mut.prompt = effective_prompt;
        meta_mut.width = eff_w;
        meta_mut.height = eff_h;
        meta_mut.echo_input("steps", actual_steps);
        meta_mut.seed = req.seed;
        meta_mut.format = req.output_format;
        meta_mut.references = bound_refs;
        meta_mut.peak_vram_bytes = peak_vram_bytes;
        if let Ok(vram_json) = serde_json::to_value(vram_telemetry) {
            meta_mut.extra_doc_fields.insert("vram_telemetry".into(), vram_json);
        }
        meta_mut.adjustments = req.adjustments;

        if artifacts.len() == 1 {
            Ok(ModelOutput::Image(artifacts.remove(0)))
        } else {
            Ok(ModelOutput::Multi {
                artifacts: artifacts.into_iter().map(OutputArtifact::Image).collect(),
            })
        }
    }
}

impl ModelPlugin for QwenImage2Plugin {
    type Inputs = GenerateInput;

    fn spec(&self) -> &'static ModelSpec {
        &QWEN_IMAGE_2_SPEC
    }
    fn manages_own_adapters(&self) -> bool {
        true
    }

    fn warm_session_key(
        &self,
        _prepared: &PreparedInvocation,
        weights: &WeightSlots,
        _profile: InferenceProfile,
    ) -> Option<WarmSessionKeySpec> {
        let primary = weights
            .checkpoint("transformer")
            .or_else(|| weights.checkpoint("model"))
            .or_else(|| weights.checkpoint("primary"))?;
        let vae = weights
            .checkpoint("vae")
            .filter(|ck| ck.header().component("vae").is_some())
            .or_else(|| {
                primary
                    .header()
                    .component("vae")
                    .is_some()
                    .then_some(primary)
            })
            .or_else(|| weights.checkpoint("vae"));
        let mut spec = WarmSessionKeySpec::new().with_primary_sha(primary.id().sha256.clone());
        if let Some(v) = vae {
            spec = spec.with_vae_tag(v.id().sha256.clone());
        }
        if let Some(te) = weights
            .checkpoint("text_encoder")
            .or_else(|| weights.checkpoint_by_leaf("text_encoder"))
        {
            spec = spec.with_flag("text_encoder", te.id().sha256.clone());
        }
        Some(spec)
    }

    fn load_session(
        &self,
        engine: Arc<Engine>,
        weights: &WeightSlots,
    ) -> Result<Box<dyn ModelSession>> {
        let active_dit = weights.checkpoint("transformer").ok_or_else(|| {
            ModelError::Weights("Qwen-Image 2.1 requires `transformer` checkpoint slot".into())
        })?;
        let vae_source = weights
            .checkpoint("vae")
            .filter(|ck| ck.header().component("vae").is_some())
            .or_else(|| {
                active_dit
                    .header()
                    .component("vae")
                    .is_some()
                    .then_some(active_dit)
            })
            .ok_or_else(|| {
                ModelError::Weights(
                    "Qwen-Image 2.1 requires `vae` component or companion slot".into(),
                )
            })?;

        let cfg = QwenImage2Config::from_component(
            active_dit
                .component("transformer")
                .map_err(|e| ModelError::Weights(e.to_string()))?,
        )
        .map_err(|e| ModelError::Weights(e.to_string()))?;
        let vae_cfg = QwenImage21VaeConfig::from_component(
            vae_source
                .component("vae")
                .map_err(|e| ModelError::Weights(e.to_string()))?,
        )
        .unwrap_or_else(|_| QwenImage21VaeConfig::qwen_image_21());

        let store = Arc::new(CheckpointWeightStore::new().with_strict_slots(true));
        store
            .mount_checkpoint(WeightSlot::DEFAULT, Arc::clone(active_dit), "transformer")
            .map_err(|e| ModelError::Weights(format!("Qwen-Image 2.1 DiT mount failed: {e}")))?;
        mount_qwen_image_vae_bf16(&store, QWEN2_VAE_SLOT, Arc::clone(vae_source), "vae")
            .map_err(|e| ModelError::Weights(format!("Qwen-Image 2.1 VAE mount failed: {e}")))?;

        let encodings = store.slot_weight_encodings(WeightSlot::DEFAULT);
        let dominant_lane = if encodings.contains_key(&WeightEncoding::Int8) {
            QuantLane::Int8ConvRot
        } else if encodings.contains_key(&WeightEncoding::Fp8) {
            QuantLane::Fp8Rowwise
        } else if encodings.contains_key(&WeightEncoding::NvFp4) {
            QuantLane::Nvfp4
        } else if encodings.contains_key(&WeightEncoding::F16) {
            QuantLane::Fp16
        } else {
            QuantLane::Bf16
        };

        let cap_hint = weights
            .resource::<u64>(VRAM_CAP_BYTES_RESOURCE_KEY)
            .map(|v| *v);
        let mut host = HostAuthorSession::open_for_engine(Arc::clone(&engine), cap_hint, store)?;
        // `P3`: Mount the qualified native `strassen-llm` Qwen3-VL text encoder directly onto this
        // `HostAuthorSession` so `Request::encode_text("text_encoder", ...)` runs 100% on-device
        // under the parent request grant with ZERO host D2H/H2D readback!
        let native_te_drop_prefix = host
            .try_mount_native_text_encoder_from_weights(weights, "text_encoder")?
            .map(|mounted| {
                mounted
                    .tokenizer
                    .encode_with_special_parsing(QWEN_IMAGE_2_SYS_PREFIX, true)
                    .len() as u32
            });

        Ok(Box::new(QwenImage2Session {
            host,
            cfg,
            vae_cfg,
            dominant_lane,
            native_te_drop_prefix,
            primary_checkpoint: Some(Arc::clone(active_dit)),
            primary_sha256: active_dit.id().sha256.clone(),
            active_adapters: Vec::new(),
            active_adapter_names: Vec::new(),
            active_pdd_plan: None,
            engine,
        }))
    }

    fn prepare(
        &self,
        entrypoint: &str,
        payload: Value,
        meta: &PrepareMeta,
    ) -> Result<PreparedInvocation> {
        let ep = match entrypoint {
            "" | "generate" => "generate",
            "generate_turbo" => "generate_turbo",
            "image" => "image",
            "upscale" => "upscale",
            other => {
                return Err(ModelError::InvalidInput(format!(
                    "plugin `{}` does not support entrypoint `{other}`",
                    QWEN_IMAGE_2_SPEC.id
                )));
            }
        };
        let mut norm = self.normalize_request(ep, payload)?;
        let mp_set = !norm["megapixels"].is_null();
        let req = match ep {
            "generate" => {
                let w =
                    strassen_model::prepare::take_wire_field(&mut norm, "generate", "width", &[])?;
                let h =
                    strassen_model::prepare::take_wire_field(&mut norm, "generate", "height", &[])?;
                let GenerateInputFields {
                    prompt,
                    aspect_ratio,
                    megapixels,
                    seed,
                    edit_frame,
                    transparent,
                } = GenerateInput::from_wire_value(norm)?.into_fields();
                normalize_qwen2(
                    ep,
                    CommonQwen2Fields {
                        prompt,
                        aspect_ratio,
                        megapixels: mp_set.then_some(megapixels),
                        width: w,
                        height: h,
                        seed,
                        steps: None,
                        turbo: false,
                        upscale: false,
                        upscale_image: None,
                        edit_frame,
                        transparent,
                    },
                )?
            }
            "generate_turbo" => {
                let steps = strassen_model::prepare::take_wire_field(
                    &mut norm,
                    "generate_turbo",
                    "steps",
                    &[],
                )?;
                let GenerateTurboInputFields {
                    prompt,
                    aspect_ratio,
                    megapixels,
                    seed,
                    edit_frame,
                    transparent,
                } = GenerateTurboInput::from_wire_value(norm)?.into_fields();
                normalize_qwen2(
                    ep,
                    CommonQwen2Fields {
                        prompt,
                        aspect_ratio,
                        megapixels: mp_set.then_some(megapixels),
                        width: None,
                        height: None,
                        seed,
                        steps,
                        turbo: true,
                        upscale: false,
                        upscale_image: None,
                        edit_frame,
                        transparent,
                    },
                )?
            }
            "image" => {
                let ImageInputFields {
                    prompt,
                    turbo,
                    aspect_ratio,
                    megapixels,
                    seed,
                    edit_frame,
                    transparent,
                } = ImageInput::from_wire_value(norm)?.into_fields();
                normalize_qwen2(
                    ep,
                    CommonQwen2Fields {
                        prompt,
                        aspect_ratio,
                        megapixels: mp_set.then_some(megapixels),
                        width: None,
                        height: None,
                        seed,
                        steps: None,
                        turbo,
                        upscale: false,
                        upscale_image: None,
                        edit_frame,
                        transparent,
                    },
                )?
            }
            "upscale" => {
                let UpscaleInputFields {
                    image,
                    prompt,
                    megapixels,
                    seed,
                } = UpscaleInput::from_wire_value(norm)?.into_fields();
                normalize_qwen2(
                    ep,
                    CommonQwen2Fields {
                        prompt,
                        aspect_ratio: None,
                        megapixels: Some(megapixels),
                        width: None,
                        height: None,
                        seed,
                        steps: None,
                        turbo: true,
                        upscale: true,
                        upscale_image: Some(image),
                        edit_frame: None,
                        transparent: false,
                    },
                )?
            }
            _ => unreachable!(),
        };

        let ref_tokens: u32 = req
            .references
            .iter()
            .enumerate()
            .map(|(idx, _)| {
                let (tw, th) = if idx == 0
                    && (req.upscale || req.has_edit_target || req.edit_frame.is_some())
                {
                    if u64::from(req.width) * u64::from(req.height) <= QWEN2_MAX_PIXELS {
                        (req.width, req.height)
                    } else {
                        resolve_qwen_image_2_size(req.width, req.height, 16.0)
                            .unwrap_or((req.width, req.height))
                    }
                } else {
                    (1024, 1024)
                };
                (tw / QWEN2_VAE_SCALE_FACTOR)
                    .max(1)
                    .saturating_mul((th / QWEN2_VAE_SCALE_FACTOR).max(1))
            })
            .fold(0u32, u32::saturating_add);
        let eff_prompt = req.effective_prompt();
        let geometry = DenoiseGeometry::image(req.width, req.height)
            .with_text_tokens(estimate_qwen2_text_tokens(&eff_prompt))
            .with_reference_tokens(ref_tokens);
        let text_pre_encode = req
            .references
            .is_empty()
            .then(|| qwen_image_2_text_encode_request(eff_prompt, Vec::new(), 0, None));

        let mut features = BTreeMap::new();
        features.insert("width".into(), Value::from(req.width));
        features.insert("height".into(), Value::from(req.height));
        features.insert("steps".into(), Value::from(req.steps));
        features.insert("seed".into(), Value::from(req.seed));
        features.insert("num_images".into(), Value::from(req.num_images));
        features.insert("turbo".into(), Value::from(req.turbo));
        features.insert("block_count".into(), Value::from(meta.block_count));
        if let Some(ref ar) = req.aspect_ratio {
            features.insert("aspect_ratio".into(), Value::from(ar.as_str()));
        }
        if let Some(ref mode) = meta.residency_mode {
            features.insert("residency_mode".into(), mode.clone());
        }
        features.insert(
            "output_format".into(),
            Value::from(req.output_format.as_str()),
        );
        features.insert("reference_count".into(), Value::from(req.references.len()));
        if req.has_edit_target && req.edit_frame.is_some_and(|f| f.has_outpaint()) {
            features.insert("edit_preserve".into(), Value::from(true));
        }
        if req.transparent {
            features.insert("transparent".into(), Value::from(true));
        }

        let (adjustments, turbo) = (req.adjustments.clone(), req.turbo);
        Ok(PreparedInvocation {
            features,
            geometry: Some(geometry),
            adjustments,
            text_pre_encode,
            turbo,
            ..PreparedInvocation::new(req.entrypoint.clone(), req)
        })
    }

    fn resolve_staged_prepared(
        &self,
        prepared: &mut PreparedInvocation,
        staged: &StagedInputs,
    ) -> Result<()> {
        prepared
            .request_mut::<NormalizedQwenImage2Request>()?
            .resolve_staged(staged)
    }

    fn run_prepared(
        &self,
        ctx: &mut RunCtx<'_>,
        prepared: PreparedInvocation,
    ) -> Result<ModelOutput> {
        self.execute_normalized(ctx, prepared.into_request::<NormalizedQwenImage2Request>()?)
    }

    fn run(&self, ctx: &mut RunCtx<'_>, inputs: Self::Inputs) -> Result<ModelOutput> {
        let GenerateInputFields {
            prompt,
            aspect_ratio,
            megapixels,
            seed,
            edit_frame,
            transparent,
        } = inputs.into_fields();
        let mut req = normalize_qwen2(
            "generate",
            CommonQwen2Fields {
                prompt,
                aspect_ratio,
                megapixels: Some(megapixels),
                width: None,
                height: None,
                seed,
                steps: None,
                turbo: false,
                upscale: false,
                upscale_image: None,
                edit_frame,
                transparent,
            },
        )?;
        req.resolve_staged(ctx.staged_inputs())?;
        self.execute_normalized(ctx, req)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use serde_json::json;
    use strassen::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta};
    use strassen::exec::WeightByteSource;
    use strassen::yield_gate::StepYieldGate;
    use strassen::{SmArch, WeightResolver};
    use strassen_model::{InvokeMeta, LocalRunHarness, VRAM_CAP_BYTES_RESOURCE_KEY};

    use super::*;
    use crate::read_pdd_plan;

    fn make_cpu_session_with_proj(
        cap: Option<u64>,
    ) -> (QwenImage2Session, Arc<CheckpointWeightStore>) {
        let engine = Engine::cpu(SmArch::Sm89);
        let store = Arc::new(CheckpointWeightStore::new().with_strict_slots(true));
        let mut eye = vec![0.0_f32; 16];
        for i in 0..4 {
            eye[i * 4 + i] = 1.0;
        }
        store
            .insert_f32(WeightSlot::DEFAULT, "proj.weight", [4, 4], &eye)
            .unwrap();
        let host = HostAuthorSession::open_for_cpu_test(Arc::clone(&engine), cap, Arc::clone(&store))
            .unwrap();
        let sess = QwenImage2Session {
            host,
            cfg: QwenImage2Config::base_21(),
            vae_cfg: QwenImage21VaeConfig::qwen_image_21(),
            dominant_lane: QuantLane::Bf16,
            native_te_drop_prefix: None,
            primary_checkpoint: None,
            primary_sha256: "fixture-sha".into(),
            active_adapters: Vec::new(),
            active_adapter_names: Vec::new(),
            active_pdd_plan: None,
            engine,
        };
        (sess, store)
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

    fn eval_proj(sess: &mut QwenImage2Session, ctx: &mut RunCtx<'_>) -> Vec<f32> {
        sess.host
            .run_request(ctx, 1, |req| {
                Box::pin(async move {
                    let x = req
                        .import(HostTensor::from_f32(&[1.0, 2.0, 3.0, 4.0], [1, 4])?)
                        .await?;
                    let y = req
                        .compute(&x, |ops, v| ops.linear("proj", v, 4))
                        .await?;
                    req.readback(&y).await
                })
            })
            .unwrap()
            .to_f32()
            .unwrap()
    }

    /// Claude `GEMINI-NEXT-9.md` §1.5: failed LoRA replacement MUST NOT corrupt the warm session
    /// or silently drop `LoRA A`.
    #[test]
    fn adapter_replacement_failure_keeps_active_state_and_cached_restore() {
        let (mut sess, _) = make_cpu_session_with_proj(None);
        let mut harness = LocalRunHarness::new();
        let mut ctx = harness.ctx().unwrap();

        let key = |sha: &str| {
            vec![ActiveQwen2AdapterKey {
                slot_name: "user".into(),
                sha256: sha.into(),
                kind: "standard_lora",
            }]
        };

        // Base unadapted output = identity([1, 2, 3, 4]).
        assert_eq!(eval_proj(&mut sess, &mut ctx), vec![1.0, 2.0, 3.0, 4.0]);

        // 1. Apply valid LoRA A (+1.0 on [0, 0]) -> output[0] becomes 2.0.
        let lora_a = make_proj_lora("lora_a", 4, 4, 1.0);
        sess.apply_adapter_stack_atomic(key("a"), None, vec![("user:a".into(), Arc::clone(&lora_a))])
            .unwrap();
        assert_eq!(sess.active_adapters, key("a"));
        assert_eq!(eval_proj(&mut sess, &mut ctx), vec![2.0, 2.0, 3.0, 4.0]);

        // 2. Attempt failing LoRA B (incompatible shape 8x8 != 4x4) -> MUST error AND leave LoRA A intact!
        let bad_lora_b = make_proj_lora("lora_b_bad", 8, 8, 5.0);
        let err = sess
            .apply_adapter_stack_atomic(key("b_bad"), None, vec![("user:b_bad".into(), bad_lora_b)])
            .unwrap_err();
        assert!(
            err.to_string().contains("shape")
                || err.to_string().contains("mismatch")
                || err.to_string().contains("compat")
                || !err.to_string().is_empty(),
            "unexpected error: {err}"
        );
        assert_eq!(
            sess.active_adapters,
            key("a"),
            "failed replacement must preserve active_adapters key"
        );
        assert_eq!(
            sess.active_adapter_names,
            vec!["user:a".to_owned()],
            "failed replacement must preserve active_adapter_names"
        );
        assert_eq!(
            eval_proj(&mut sess, &mut ctx),
            vec![2.0, 2.0, 3.0, 4.0],
            "warm session must STILL render WITH LoRA A after LoRA B fails!"
        );

        // 3. Apply valid LoRA B (+3.0 on [0, 0]) -> output[0] becomes 4.0, then restore LoRA A -> 2.0.
        let good_lora_b = make_proj_lora("lora_b", 4, 4, 3.0);
        sess.apply_adapter_stack_atomic(key("b"), None, vec![("user:b".into(), good_lora_b)])
            .unwrap();
        assert_eq!(eval_proj(&mut sess, &mut ctx), vec![4.0, 2.0, 3.0, 4.0]);
        sess.apply_adapter_stack_atomic(key("a"), None, vec![("user:a".into(), lora_a)])
            .unwrap();
        assert_eq!(eval_proj(&mut sess, &mut ctx), vec![2.0, 2.0, 3.0, 4.0]);
    }

    /// Root-cause regression test: T2I uses exact Diffusers `[0, 2, 1]` channel-major draw order
    /// (stream 0), while I2I uses a deterministic non-zero reference-conditioned stream so
    /// T2I(seed=S) -> I2I(seed=S) and multi-turn edits never collide into self-resonance.
    #[test]
    fn qwen2_noise_spec_matches_diffusers_t2i_and_prevents_i2i_self_resonance() {
        let t2i = qwen2_latent_noise_spec(42, 4096, 64, &[]);
        assert_eq!(t2i.key.seed, 42);
        assert_eq!(t2i.key.stream, 0);
        assert_eq!(t2i.draw_order.as_deref(), Some(&[0, 2, 1][..]));

        let ref_a = vec!["sha256:aaaa1111".to_owned()];
        let ref_b = vec!["sha256:bbbb2222".to_owned()];
        let i2i_a1 = qwen2_latent_noise_spec(42, 4096, 64, &ref_a);
        let i2i_a2 = qwen2_latent_noise_spec(42, 4096, 64, &ref_a);
        let i2i_b = qwen2_latent_noise_spec(42, 4096, 64, &ref_b);
        assert_eq!(i2i_a1, i2i_a2, "I2I noise stream must be deterministic");
        assert_ne!(i2i_a1.key.stream, 0, "I2I stream must never collide with T2I stream 0");
        assert_ne!(
            i2i_a1.key.stream, i2i_b.key.stream,
            "multi-turn edits on distinct reference digests must receive distinct noise streams"
        );
        assert_eq!(i2i_a1.draw_order.as_deref(), Some(&[0, 2, 1][..]));

        let ab = qwen2_latent_noise_spec(42, 4096, 64, &["sha256:aaaa".into(), "sha256:bbbb".into()]);
        let ba = qwen2_latent_noise_spec(42, 4096, 64, &["sha256:bbbb".into(), "sha256:aaaa".into()]);
        assert_ne!(ab.key.stream, ba.key.stream, "reference ordering must be reflected");
    }

    /// Essential real-behavior contracts (`§1.5`): sigma schedule, turbo PDD plan parsing,
    /// transparent & multimodal prompt wrapping, reference renumbering, and prepare validation.
    #[test]
    fn qwen2_schedule_turbo_pdd_plan_and_prompt_wrapping_contracts() {
        let sigmas = build_qwen2_schedule(&QwenImage2SchedulerConfig::base_21(), 40, 4096);
        assert_eq!(sigmas.len(), 41);
        assert!((sigmas[0] - 1.0).abs() < 1e-6);
        assert_eq!(sigmas[40], 0.0);
        for w in sigmas.windows(2) {
            assert!(w[0] > w[1], "sigmas must strictly decrease: {w:?}");
        }

        let valid_pdd = br#"{"pdd_num_steps":4,"pdd_block_size":1,"pdd_sigmas":[1.0,0.91,0.78,0.55,0.0]}"#;
        let plan = read_pdd_plan(valid_pdd).unwrap();
        assert_eq!(plan.steps, 4);
        assert_eq!(plan.sigmas.len(), 5);
        assert!(
            read_pdd_plan(br#"{"pdd_num_steps":4,"pdd_block_size":2,"pdd_sigmas":[1.0,0.5,0.2,0.1,0.0]}"#).is_err()
        );
        assert!(read_pdd_plan(br#"{"pdd_num_steps":4,"pdd_sigmas":[1.0,0.0]}"#).is_err());

        // Prompt wrapping (transparent + ChatML multimodal formatting).
        let wrapped = wrap_qwen_image_2_transparent_prompt("glass vase", true);
        assert!(wrapped.starts_with(QWEN2_TRANSPARENT_PROMPT_PREFIX));
        assert!(wrapped.ends_with(QWEN2_TRANSPARENT_PROMPT_SUFFIX.trim_start()));
        assert_eq!(wrap_qwen_image_2_transparent_prompt(&wrapped, true), wrapped);

        let f0 = format_qwen_image_2_prompt("a fox", 0);
        assert_eq!(
            f0,
            format!("{QWEN_IMAGE_2_SYS_PREFIX}<|im_start|>user\na fox<|im_end|>\n<|im_start|>assistant\n")
        );
        let f2 = format_qwen_image_2_prompt("Combine <image1> and <image2>", 2);
        assert!(f2.contains("<|im_start|>user\n<image1><__media__> <image2><__media__>Combine <image1> and <image2><|im_end|>\n<|im_start|>assistant\n"));

        // Prepare contracts: default steps, turbo toggle, seed default, retired `keep_unchanged` refusal.
        let plugin = QwenImage2Plugin::new();
        let meta = PrepareMeta::default();
        let prep = plugin
            .prepare("generate", json!({"prompt": "editorial photo"}), &meta)
            .unwrap();
        assert!(!prep.turbo);
        assert_eq!(prep.features["steps"], json!(40));
        assert_eq!(prep.features["seed"], json!(42));
        assert!(prep.text_pre_encode.is_some());

        let prep_turbo = plugin
            .prepare(
                "generate_turbo",
                json!({"prompt": "glass orb", "transparent": true}),
                &meta,
            )
            .unwrap();
        assert!(prep_turbo.turbo);
        assert_eq!(prep_turbo.features["steps"], json!(4));
        assert_eq!(
            calculate_qwen2_reference_dimensions(1500, 2000).unwrap(),
            (896, 1184)
        );
        assert!(
            plugin
                .prepare("generate", json!({"prompt": "hi", "keep_unchanged": true}), &meta)
                .is_err()
        );
    }

    /// `S3` stress control: repeated multi-ref edits, early errors, and cancellations MUST leave
    /// zero temporary staged reference images leaked in the warm `ArtifactStore` while retaining
    /// any explicitly exported artifacts!
    #[test]
    fn s3_staged_reference_guard_releases_on_success_early_error_and_cancellation() {
        let (mut sess, _) = make_cpu_session_with_proj(None);
        let store_arc = Arc::clone(sess.host.artifact_store());

        // Pre-seed one explicitly exported artifact; request guards must NEVER evict it.
        let exported = {
            let mut st = store_arc.lock().unwrap();
            st.register_text("exported-output".into()).unwrap()
        };
        let baseline_entries = store_arc.lock().unwrap().len();
        let baseline_bytes = store_arc.lock().unwrap().retained_bytes();
        assert_eq!(baseline_entries, 1);

        let mut harness = LocalRunHarness::new();
        let mut ctx = harness.ctx().unwrap();

        // 1. 50 repeated 2-ref edits (normal completion path).
        for iter in 0..50u8 {
            let mut guard = StagedRefArtifactsGuard::new(Arc::clone(&store_arc));
            let refs = guard
                .stage_rgb8_references(vec![
                    (16, 16, vec![iter; 16 * 16 * 3]),
                    (16, 16, vec![iter.wrapping_add(1); 16 * 16 * 3]),
                ])
                .unwrap();
            assert_eq!(refs.len(), 2);
            assert_eq!(store_arc.lock().unwrap().len(), baseline_entries + 2);
            let _ = eval_proj(&mut sess, &mut ctx);
            drop(guard);
            assert_eq!(store_arc.lock().unwrap().len(), baseline_entries);
            assert_eq!(store_arc.lock().unwrap().retained_bytes(), baseline_bytes);
        }

        // 2. Early error path mid-request.
        let err_res: Result<()> = (|| {
            let mut guard = StagedRefArtifactsGuard::new(Arc::clone(&store_arc));
            let _refs = guard.stage_rgb8_references(vec![(16, 16, vec![7u8; 16 * 16 * 3])])?;
            assert_eq!(store_arc.lock().unwrap().len(), baseline_entries + 1);
            let _: HostTensor = sess.host.run_request(&mut ctx, 1, |_req| {
                Box::pin(async move {
                    Err(AuthorError::InvalidOp {
                        op: "s3_early_error".into(),
                        detail: "simulated early failure".into(),
                    })
                })
            })?;
            Ok(())
        })();
        assert!(err_res.is_err());
        assert_eq!(store_arc.lock().unwrap().len(), baseline_entries);
        assert_eq!(store_arc.lock().unwrap().retained_bytes(), baseline_bytes);

        // 3. Cancellation path.
        harness.cancel.store(true, Ordering::Release);
        let mut cancel_ctx = harness.ctx().unwrap();
        let cancel_res: Result<()> = (|| {
            let mut guard = StagedRefArtifactsGuard::new(Arc::clone(&store_arc));
            let _refs = guard.stage_rgb8_references(vec![(16, 16, vec![9u8; 16 * 16 * 3])])?;
            let _: HostTensor = sess.host.run_request(&mut cancel_ctx, 1, |_req| {
                Box::pin(async move { unreachable!("cancelled before body") })
            })?;
            Ok(())
        })();
        assert!(matches!(cancel_res, Err(ModelError::Cancelled)));
        assert_eq!(store_arc.lock().unwrap().len(), baseline_entries);
        assert_eq!(store_arc.lock().unwrap().retained_bytes(), baseline_bytes);
        assert_eq!(
            store_arc.lock().unwrap().resolve_text(&exported).unwrap(),
            "exported-output"
        );
    }

    /// `S5` + `§2.3` + `§3.2`: verify peak/end/cap VRAM telemetry separation, `demote()` releasing
    /// resident weights to 0 bytes, and step yielding honoring `StepYieldGate` cleanly.
    #[test]
    fn s5_telemetry_demote_frees_weights_and_step_yield_honors_gate() {
        let cap = 32 * 1024 * 1024u64;
        let (mut sess, _) = make_cpu_session_with_proj(Some(cap));
        let mut harness = LocalRunHarness::new();
        harness
            .weights
            .insert_resource(VRAM_CAP_BYTES_RESOURCE_KEY, Arc::new(cap));
        let gate = Arc::new(StepYieldGate::new());
        let yielded_flag = Arc::new(AtomicBool::new(false));
        let gate_for_req = Arc::clone(&gate);
        let yielded_for_req = Arc::clone(&yielded_flag);
        harness.yield_gate = Some(Arc::clone(&gate));

        let mut ctx = harness.ctx().unwrap().with_invoke_meta(InvokeMeta {
            vram_cap_bytes: Some(cap),
            ..Default::default()
        });

        let out = sess
            .host
            .run_request(&mut ctx, 3, |req| {
                Box::pin(async move {
                    let x = req
                        .import(HostTensor::from_f32(&[1.0, 2.0, 3.0, 4.0], [1, 4])?)
                        .await?;
                    let mut st = req.state(x).await?;
                    for step_idx in 0..3 {
                        req.advance(&mut st, &(), |ops, v, ()| ops.linear("proj", v, 4))
                            .await?;
                        req.progress(step_idx + 1, 3, STAGE_DENOISING);
                        if step_idx == 0 {
                            // Request a cooperative yield and immediately release handle on a helper
                            // thread once yielded so we prove `maybe_yield` actually suspends & resumes!
                            let g_bg = Arc::clone(&gate_for_req);
                            let h = g_bg.request_yield();
                            let releaser = std::thread::spawn(move || {
                                let _ = h.wait_until_yielded();
                                drop(h);
                            });
                            let did_yield = req.maybe_yield(step_idx, 3)?;
                            releaser.join().unwrap();
                            if did_yield {
                                yielded_for_req.store(true, Ordering::Release);
                            }
                        }
                    }
                    let fin = st.finish();
                    req.readback(&fin).await
                })
            })
            .unwrap();
        assert_eq!(out.to_f32().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        assert!(
            yielded_flag.load(Ordering::Acquire),
            "§3.2: req.maybe_yield must cooperatively yield when StepYieldGate requests yield"
        );

        // S5: separate peak, end residency, cap, and non-empty source/interval metadata.
        let vram = sess.host.last_request_vram_telemetry();
        assert_eq!(vram.vram_cap_bytes, Some(cap));
        assert!(vram.peak_vram_bytes >= vram.end_residency_bytes);
        assert!(vram.peak_vram_bytes > 0);
        assert!(!vram.sample_source.is_empty());
        assert!(!vram.sample_interval.is_empty());

        // §2.3: after run, weight stays warm; after `demote()`, resident GPU weights drop to 0!
        assert!(sess.host.resident_pinned_weight_count() >= 1);
        assert!(sess.host.resident_gpu_bytes() > 0);
        sess.demote();
        assert_eq!(sess.host.resident_pinned_weight_count(), 0);
        assert_eq!(sess.host.resident_gpu_bytes(), 0);
    }

    /// Claude #4/#5 + Codex `AUDIT.md` #4: turbo PDD head overrides + adapter overlays + store
    /// revision must commit and roll back atomically — including on a failed FIRST activation
    /// when no prior PDD heads exist, on a failed replacement activation, on an invalid heads
    /// tensor, and on deactivation back to base mode.
    #[test]
    fn turbo_pdd_heads_rollback_atomically_on_failed_first_and_replacement_activation() {
        let (mut sess, store) = make_cpu_session_with_proj(None);
        let mut harness = LocalRunHarness::new();
        let mut ctx = harness.ctx().unwrap();

        let make_plan = |steps: usize| PddPlan {
            steps,
            sigmas: vec![1.0, 0.75, 0.5, 0.25, 0.0],
            heads_shape: [steps, 2, 2],
        };
        let make_heads = |val: f32| {
            HostTensor::from_f32(&vec![val; 4 * 2 * 2], [4, 2, 2]).unwrap()
        };
        let pdd_key = |sha: &str| {
            vec![ActiveQwen2AdapterKey {
                slot_name: "turbo_lora".into(),
                sha256: sha.into(),
                kind: "fun_acc_pdd",
            }]
        };

        // 1. Failed FIRST activation (no prior PDD heads): valid heads + incompatible 8x8 LoRA.
        //    Must leave store revision, overrides, slot table, active plan, and output untouched!
        let rev0 = store.revision();
        assert!(store.resolve(QWEN2_PDD_SLOT, "pdd_head.0.weight").is_err());
        let bad_first = LoadedPddOverlay {
            plan: make_plan(4),
            heads: make_heads(9.0),
            lora: make_proj_lora("pdd_bad_first", 8, 8, 5.0),
        };
        assert!(
            sess.apply_adapter_stack_atomic(
                pdd_key("bad_first"),
                Some(("turbo:bad_first".into(), bad_first)),
                Vec::new(),
            )
            .is_err()
        );
        assert_eq!(
            store.revision(),
            rev0,
            "failed first turbo activation must not bump store revision"
        );
        assert!(
            store.resolve(QWEN2_PDD_SLOT, "pdd_head.0.weight").is_err(),
            "failed first turbo activation must not leave leaked PDD head overrides"
        );
        assert!(sess.active_pdd_plan.is_none());
        assert!(sess.active_adapters.is_empty());
        assert_eq!(eval_proj(&mut sess, &mut ctx), vec![1.0, 2.0, 3.0, 4.0]);

        // 2. Valid Turbo PDD A activation -> heads=2.0, LoRA A (+1.0).
        let pdd_a = LoadedPddOverlay {
            plan: make_plan(4),
            heads: make_heads(2.0),
            lora: make_proj_lora("pdd_a", 4, 4, 1.0),
        };
        sess.apply_adapter_stack_atomic(
            pdd_key("pdd_a"),
            Some(("turbo:a".into(), pdd_a)),
            Vec::new(),
        )
        .unwrap();
        let rev_a = store.revision();
        assert!(rev_a > rev0);
        assert_eq!(sess.active_pdd_plan, Some(make_plan(4)));
        assert_eq!(eval_proj(&mut sess, &mut ctx), vec![2.0, 2.0, 3.0, 4.0]);
        let h0_a = store
            .load_weight_bytes(QWEN2_PDD_SLOT, "pdd_head.0.weight")
            .unwrap();
        let vals_a: Vec<f32> = h0_a
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(vals_a, vec![2.0; 4]);

        // 3. Failed REPLACEMENT activation (Turbo PDD B: heads=9.0 + incompatible 8x8 LoRA) ->
        //    must keep Turbo PDD A heads (2.0), revision, active plan, AND LoRA A output intact!
        let pdd_b_bad = LoadedPddOverlay {
            plan: make_plan(4),
            heads: make_heads(9.0),
            lora: make_proj_lora("pdd_b_bad", 8, 8, 7.0),
        };
        assert!(
            sess.apply_adapter_stack_atomic(
                pdd_key("pdd_b_bad"),
                Some(("turbo:b_bad".into(), pdd_b_bad)),
                Vec::new(),
            )
            .is_err()
        );
        assert_eq!(store.revision(), rev_a);
        assert_eq!(sess.active_pdd_plan, Some(make_plan(4)));
        assert_eq!(sess.active_adapters, pdd_key("pdd_a"));
        assert_eq!(eval_proj(&mut sess, &mut ctx), vec![2.0, 2.0, 3.0, 4.0]);
        let h0_after = store
            .load_weight_bytes(QWEN2_PDD_SLOT, "pdd_head.0.weight")
            .unwrap();
        let vals_after: Vec<f32> = h0_after
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(
            vals_after,
            vec![2.0; 4],
            "failed replacement must preserve previous PDD head weights"
        );

        // 4. Failed activation with invalid rank-1 heads tensor + valid LoRA B -> untouched A!
        let pdd_bad_heads = LoadedPddOverlay {
            plan: make_plan(4),
            heads: HostTensor::from_f32(&[3.0; 4], [4]).unwrap(),
            lora: make_proj_lora("pdd_good_lora", 4, 4, 3.0),
        };
        assert!(
            sess.apply_adapter_stack_atomic(
                pdd_key("bad_heads"),
                Some(("turbo:bad_heads".into(), pdd_bad_heads)),
                Vec::new(),
            )
            .is_err()
        );
        assert_eq!(store.revision(), rev_a);
        assert_eq!(eval_proj(&mut sess, &mut ctx), vec![2.0, 2.0, 3.0, 4.0]);

        // 5. Deactivate Turbo -> Base clears PDD overrides cleanly and restores identity output.
        sess.apply_adapter_stack_atomic(Vec::new(), None, Vec::new())
            .unwrap();
        assert!(sess.active_pdd_plan.is_none());
        assert!(store.resolve(QWEN2_PDD_SLOT, "pdd_head.0.weight").is_err());
        assert_eq!(eval_proj(&mut sess, &mut ctx), vec![1.0, 2.0, 3.0, 4.0]);
    }

    /// Claude #5: verify the plugin's bound-reference digest wiring (`bound_ref_digests_from_refs`
    /// -> `qwen2_latent_noise_spec` -> `Request::noise`) produces distinct initial noise for T2I,
    /// 1-ref A, 1-ref B, and reversed 2-ref edits at the same seed while keeping identical inputs
    /// bit-identical.
    #[test]
    fn plugin_wires_bound_ref_digests_into_request_noise() {
        let (mut sess, _) = make_cpu_session_with_proj(None);
        let mut harness = LocalRunHarness::new();
        let mut ctx = harness.ctx().unwrap();

        let sample_noise = |sess: &mut QwenImage2Session,
                            ctx: &mut RunCtx<'_>,
                            refs: &[BoundReferenceRecord]|
         -> Vec<f32> {
            let digests = bound_ref_digests_from_refs(refs);
            let spec = qwen2_latent_noise_spec(42, 8, 4, &digests);
            sess.host
                .run_request(ctx, 1, move |req| {
                    Box::pin(async move {
                        let t = req.noise(&spec)?;
                        req.readback(&t).await
                    })
                })
                .unwrap()
                .to_f32()
                .unwrap()
        };

        let ref_a = BoundReferenceRecord {
            digest: "sha256:1111aaaa".into(),
            role: "edit".into(),
        };
        let ref_b = BoundReferenceRecord {
            digest: "sha256:2222bbbb".into(),
            role: "reference".into(),
        };

        let n_t2i = sample_noise(&mut sess, &mut ctx, &[]);
        let n_ref_a1 = sample_noise(&mut sess, &mut ctx, std::slice::from_ref(&ref_a));
        let n_ref_a2 = sample_noise(&mut sess, &mut ctx, std::slice::from_ref(&ref_a));
        let n_ref_b = sample_noise(&mut sess, &mut ctx, std::slice::from_ref(&ref_b));
        let n_ab = sample_noise(&mut sess, &mut ctx, &[ref_a.clone(), ref_b.clone()]);
        let n_ba = sample_noise(&mut sess, &mut ctx, &[ref_b, ref_a]);

        assert_eq!(n_ref_a1, n_ref_a2, "same bound ref digest must be bit-identical");
        assert_ne!(n_t2i, n_ref_a1, "I2I noise must not collide with T2I noise at same seed");
        assert_ne!(n_ref_a1, n_ref_b, "distinct refs must yield distinct noise at same seed");
        assert_ne!(n_ab, n_ba, "reversing reference order must change noise stream");
    }
}
