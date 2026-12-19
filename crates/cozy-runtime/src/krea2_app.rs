//! Real prompt-conditioned `krea-2` (Raw & Turbo) handler (`xs-238` Tier 2).
//!
//! Wires `cozy-runtime`'s `ModelFamily::Krea2` execution to:
//! - Live `cozy-llama` IPC Qwen3-VL-4B 12-layer tapped hidden-state extraction
//!   (`KREA2_TEXT_LAYER_OUT_INDICES = [1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34]`,
//!   `hf_hidden_state_index = false`, `drop_idx = 34`, `max_length = 546`, Qwen-Image chat template)
//!   via [`crate::llm_client`] or precomputed `.safetensors` override (refusing silent fallback!).
//! - [`krea_2::Krea2Pipeline`] (12.8B single-stream GQA gated DiT with `Krea2TextFusion`,
//!   `Krea2ShiftSchedule`, Krea CFG, and 5 built-in control modes).
//! - Shared 194-tensor RGB 8× `AutoencoderKLQwenImage` ([`krea_2::Krea2Vae`]) + PNG / lossless WebP
//!   output encoding.

use std::any::Any;
use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;
#[cfg(test)]
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use krea_2::{
    KREA2_RAW_DEFAULT_GUIDANCE, KREA2_RAW_DEFAULT_STEPS, KREA2_TURBO_DEFAULT_GUIDANCE,
    KREA2_TURBO_DEFAULT_STEPS, Krea2BuiltinAdapter, Krea2ControlMode, Krea2ForwardConditioning,
    Krea2GenerateParams, Krea2ImgInOverride, Krea2Pipeline, Krea2RefSpec,
    build_krea2_rope_with_specs, pack_krea2_latents,
};
use serde::Deserialize;
use serde_json::{Value, json};
use strassen::adapter::{
    AttentionBackend, AttentionPolicy, InferenceProfile, LoraAdapter, LoraFormat, LoraLayerDelta,
    LoraSet, LoraTensorRole, QuantPolicy, parse_lora_key,
};
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use crate::dispatch::ModelFamily;
use strassen::scheduler::f32_to_bf16_bits;
use strassen::nn;
use strassen::tensor::{DType, Layout, Tensor};
use strassen::weights::{PinnedModule, WeightLoader};
use strassen::{DenoiseGeometry, Error, Result};
use strassen_components::fixture::convert_bytes_to_f32;
use strassen_components::rope::persist_rope;
use tensorfs::store::Checkpoint;

use crate::edit_frame::resolve_inherited_canvas_aspect;
use crate::llm_client::{
    ExtractedHiddenStates, LlmClientConfig, LlmHiddenStateQuery, LlmRgbImage, SharedLlmClientCache,
    resolve_hidden_states_cached,
};
use crate::media_io::{
    ImageFormat, ImageInputSource, StagedInputError, StagedInputs, encode_rgba_with_format,
    is_vram_oom_error, parse_reference_role_field, query_engine_free_vram,
    record_edit_reference_index, release_engine_ephemera_only,
};
use crate::model_app::{
    AppBinding, AppInfo, AppOutputs, EntrypointSchema, LoadCtx, ModelApp, PrepareMeta, RunCtx,
    Runner, strip_unconsumed_host_fields,
};
use crate::sdxl_app::deterministic_gaussian_f32;
use crate::server::{
    GeneratedImage, GenerationParams, OutputSchema, parse_generation_params, send_progress_frame,
};
use crate::warm_cache::{WarmAdapterKey, WarmRunnerKey};

#[cfg(feature = "cuda")]
use krea_2::{Krea2Config, Krea2Transformer2DModel, Krea2Vae, krea2_vae_config};
#[cfg(feature = "cuda")]
use qwen_image_2::QwenImage21VaeConfig;
#[cfg(feature = "cuda")]
use strassen::engine::EngineConfig;

/// Maximum reference image pixel area (1 MP = `1024 * 1024`) before Krea 2 VAE encoding so
/// 4K/multi-reference inputs never blow up `AutoencoderKLQwenImage` activation VRAM.
pub const KREA2_MAX_REF_PIXELS: u64 = 1024 * 1024;
/// Maximum number of Identity Edit references supported by `conradlocke/identity-edit@0.1.0`
/// (`krea_2/adapters.py::EDIT_PICTURES`).
pub const KREA2_EDIT_MAX_PICTURES: usize = 2;
/// Attention logit boost factor (`+ln(2.0)`) applied to target query rows attending to Identity
/// Edit's primary person reference (`krea_2/adapters.py::BOOST`).
pub const KREA2_EDIT_REF_BOOST: f32 = 2.0;
/// Maximum longest side for Krea 2 Identity Edit reference images fed to Qwen3-VL-4B.
const KREA2_VLM_EDIT_MAX_SIDE: u32 = 768;
/// Maximum longest side for Krea 2 ai-toolkit control maps fed to Qwen3-VL-4B.
const KREA2_VLM_CONTROL_MAX_SIDE: u32 = 384;
/// Default img2img denoise strength when `image` is supplied without explicit `denoise`.
pub const KREA2_DEFAULT_IMG2IMG_DENOISE: f64 = 0.7;
/// Default output megapixels for Krea 2 Raw (Owner decision 2026-12-18: 4 MP default).
pub const KREA2_RAW_DEFAULT_MEGAPIXELS: f64 = strassen_media::aspect::DEFAULT_IMAGE_MEGAPIXELS;
/// Default output megapixels for Krea 2 Turbo (Owner decision 2026-12-18: 4 MP default).
pub const KREA2_TURBO_DEFAULT_MEGAPIXELS: f64 = strassen_media::aspect::DEFAULT_IMAGE_MEGAPIXELS;
/// Maximum output megapixels when Krea 2's Identity Edit (`edit`) adapter is armed
/// (matching the `conradlocke/identity-edit` model card and Python port).
pub const KREA2_EDIT_MAX_MEGAPIXELS: f64 = 2.0;

fn krea2_edit_adapter_armed(extras: &Krea2RequestExtras) -> bool {
    !extras.reference_images.is_empty()
        || extras.control_mode == Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Edit)
}

/// Clamp `(width, height)` to Krea 2 Identity Edit's 2 MP ceiling (preserving aspect ratio on the
/// 16 px grid). Returns `Some((capped_w, capped_h))` only when the requested area exceeds the 2 MP
/// grid area for that aspect ratio.
fn clamp_krea2_edit_output_size(
    width: u32,
    height: u32,
) -> std::result::Result<Option<(u32, u32)>, String> {
    let (capped_w, capped_h) = resolve_krea2_size(width, height, KREA2_EDIT_MAX_MEGAPIXELS)?;
    if u64::from(width) * u64::from(height) > u64::from(capped_w) * u64::from(capped_h) {
        Ok(Some((capped_w, capped_h)))
    } else {
        Ok(None)
    }
}

/// Fit an aspect ratio `(aspect_w, aspect_h)` to `target_megapixels` (in `1024²` binary MiP units)
/// on Krea 2's 16-pixel stride within `256..=4096` px sides and `0.25..=4.0 MiP`
/// (`packages/krea-2/krea_2/__init__.py:27`).
pub fn resolve_krea2_size(
    aspect_w: u32,
    aspect_h: u32,
    target_megapixels: f64,
) -> std::result::Result<(u32, u32), String> {
    const MIN_SIDE: u32 = 256;
    const MAX_SIDE: u32 = 4096;
    const GRID: u32 = krea_2::KREA2_PIXEL_STRIDE;
    const MIN_PIXELS: u64 = (MIN_SIDE as u64) * (MIN_SIDE as u64);
    const MAX_PIXELS: u64 = 4 * 1024 * 1024;

    if aspect_w == 0 || aspect_h == 0 {
        return Err(format!(
            "Krea 2 aspect dimensions must be non-zero, got {aspect_w}x{aspect_h}"
        ));
    }
    if !target_megapixels.is_finite() || target_megapixels <= 0.0 {
        return Err(format!(
            "Krea 2 `megapixels` ({target_megapixels}) must be finite and positive"
        ));
    }
    let area = (target_megapixels * (1u64 << 20) as f64).clamp(MIN_PIXELS as f64, MAX_PIXELS as f64);
    let ratio = f64::from(aspect_w) / f64::from(aspect_h);
    let snap = |v: f64| -> u32 {
        let clamped = v.clamp(f64::from(MIN_SIDE), f64::from(MAX_SIDE));
        (((clamped / f64::from(GRID)).round() as u32) * GRID).clamp(MIN_SIDE, MAX_SIDE)
    };
    let mut w = snap((area * ratio).sqrt());
    let mut h = snap((area / ratio).sqrt());
    while u64::from(w) * u64::from(h) > MAX_PIXELS {
        if w >= h && w > MIN_SIDE {
            w -= GRID;
        } else if h > MIN_SIDE {
            h -= GRID;
        } else {
            break;
        }
    }
    Ok((w, h))
}

/// Classification of an active Krea 2 adapter checkpoint slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Krea2AdapterKind {
    /// Built-in Krea 2 adapter (`edit`, `depth`, `pose`, `lineart`, or `inpaint`).
    Builtin(Krea2BuiltinAdapter),
    /// User-supplied caller PEFT LoRA targeting Krea 2 `transformer`.
    CallerLora,
}

impl Krea2AdapterKind {
    fn tag(self) -> &'static str {
        match self {
            Self::Builtin(adapter) => adapter.as_str(),
            Self::CallerLora => "lora",
        }
    }
}

/// Active Krea 2 adapter / LoRA checkpoint selected for a single invoke.
#[derive(Debug, Clone)]
pub struct Krea2AdapterSlot {
    pub slot_name: String,
    pub kind: Krea2AdapterKind,
    pub checkpoint: Arc<Checkpoint>,
    pub sha256: String,
    pub strength: f32,
}

/// Krea 2 request extensions parsed alongside [`GenerationParams`].
#[derive(Debug, Clone)]
pub struct Krea2RequestExtras {
    pub control_mode: Krea2ControlMode,
    pub control_image: Option<ImageInputSource>,
    pub control_strength: f32,
    pub mask_image: Option<ImageInputSource>,
    pub init_image: Option<ImageInputSource>,
    pub denoise: Option<f64>,
    pub reference_images: Vec<ImageInputSource>,
    pub reference_keys: Vec<String>,
    /// `true` strictly when an `<edit:name>` (`role == "edit"`) reference is present.
    pub has_edit_target: bool,
    /// Optional target output area in binary megapixels (`1024²`).
    pub megapixels: Option<f64>,
    /// Whether the request explicitly provided `width`, `height`, or `aspect_ratio`.
    pub explicit_dimensions: bool,
    pub output_format: ImageFormat,
    pub profile: InferenceProfile,
    pub attention_backend: Option<AttentionBackend>,
}

impl Default for Krea2RequestExtras {
    fn default() -> Self {
        Self {
            control_mode: Krea2ControlMode::Base,
            control_image: None,
            control_strength: 1.0,
            mask_image: None,
            init_image: None,
            denoise: None,
            reference_images: Vec::new(),
            reference_keys: Vec::new(),
            has_edit_target: false,
            megapixels: None,
            explicit_dimensions: true,
            output_format: ImageFormat::Webp,
            profile: InferenceProfile::Quality,
            attention_backend: None,
        }
    }
}

fn parse_krea2_control_kind(kind: &str) -> std::result::Result<Krea2BuiltinAdapter, String> {
    match kind.trim().to_ascii_lowercase().as_str() {
        "depth" => Ok(Krea2BuiltinAdapter::Depth),
        "pose" => Ok(Krea2BuiltinAdapter::Pose),
        "lineart" => Ok(Krea2BuiltinAdapter::Lineart),
        "inpaint" => Ok(Krea2BuiltinAdapter::Inpaint),
        other => Err(format!(
            "unsupported Krea 2 `control[].kind` {other:?} (expected depth, pose, lineart, or inpaint)"
        )),
    }
}

fn parse_krea2_slot_builtin(slot_name: &str) -> Option<Krea2BuiltinAdapter> {
    let tail = slot_name
        .rsplit('.')
        .next()
        .unwrap_or(slot_name)
        .trim()
        .to_ascii_lowercase();
    match tail.as_str() {
        "edit" | "identity_edit" => Some(Krea2BuiltinAdapter::Edit),
        "depth" | "depth_control" => Some(Krea2BuiltinAdapter::Depth),
        "pose" | "pose_control" => Some(Krea2BuiltinAdapter::Pose),
        "lineart" | "lineart_edit" => Some(Krea2BuiltinAdapter::Lineart),
        "inpaint" | "inpaint_edit" => Some(Krea2BuiltinAdapter::Inpaint),
        _ => None,
    }
}

fn checkpoint_has_krea2_adapter_tensors(ck: &Checkpoint) -> bool {
    let Some(tf) = ck.header().component("transformer") else {
        return false;
    };
    tf.tensors.iter().any(|t| {
        parse_lora_key(&t.key).is_some()
            || t.key == "img_in.modules_to_save.weight"
            || t.key == "transformer.img_in.modules_to_save.weight"
    })
}

/// Extract active Krea 2 built-in adapter (`edit`, `depth`, `pose`, `lineart`, `inpaint`) and
/// caller PEFT LoRA checkpoint slots for this request.
///
/// Callers should filter unbound slots (`!is_slot_unbound(invoke, slot_name)`) before passing
/// `slots` here. Built-in adapter slots are activated strictly when required by `extras`:
/// - `edit` (`conradlocke/identity-edit`) when `!extras.reference_images.is_empty()` or
///   `extras.control_mode == Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Edit)`;
/// - `depth` / `pose` / `lineart` / `inpaint` when matching `extras.control_mode` and
///   `extras.control_strength > 0.0`;
/// - any other non-companion slot with PEFT LoRA tensors on `"transformer"` is included as
///   [`Krea2AdapterKind::CallerLora`].
pub fn extract_krea2_adapter_slots<'a>(
    primary_checkpoint: &Arc<Checkpoint>,
    slots: impl IntoIterator<Item = (&'a str, &'a Arc<Checkpoint>)>,
    extras: &Krea2RequestExtras,
) -> Vec<Krea2AdapterSlot> {
    let primary_sha = &primary_checkpoint.id().sha256;
    let wants_edit = !extras.reference_images.is_empty()
        || extras.control_mode == Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Edit);
    let active_control = match extras.control_mode {
        Krea2ControlMode::Builtin(
            adapter @ (Krea2BuiltinAdapter::Depth
            | Krea2BuiltinAdapter::Pose
            | Krea2BuiltinAdapter::Lineart
            | Krea2BuiltinAdapter::Inpaint),
        ) if extras.control_strength > 0.0 => Some((adapter, extras.control_strength)),
        _ => None,
    };

    let mut out = Vec::new();
    for (slot_name, ck) in slots {
        if Arc::ptr_eq(ck, primary_checkpoint) || &ck.id().sha256 == primary_sha {
            continue;
        }
        if !checkpoint_has_krea2_adapter_tensors(ck) {
            continue;
        }
        if let Some(builtin) = parse_krea2_slot_builtin(slot_name) {
            match builtin {
                Krea2BuiltinAdapter::Edit => {
                    if !wants_edit {
                        continue;
                    }
                    out.push(Krea2AdapterSlot {
                        slot_name: slot_name.to_owned(),
                        kind: Krea2AdapterKind::Builtin(Krea2BuiltinAdapter::Edit),
                        checkpoint: Arc::clone(ck),
                        sha256: ck.id().sha256.clone(),
                        strength: 1.0,
                    });
                }
                other => {
                    let Some((want_adapter, strength)) = active_control else {
                        continue;
                    };
                    if other != want_adapter {
                        continue;
                    }
                    out.push(Krea2AdapterSlot {
                        slot_name: slot_name.to_owned(),
                        kind: Krea2AdapterKind::Builtin(other),
                        checkpoint: Arc::clone(ck),
                        sha256: ck.id().sha256.clone(),
                        strength,
                    });
                }
            }
            continue;
        }

        if crate::server::is_optional_companion_slot(slot_name) {
            continue;
        }
        let tail = slot_name.rsplit('.').next().unwrap_or(slot_name);
        if matches!(tail, "model" | "full" | "vae" | "text_encoder") {
            continue;
        }
        out.push(Krea2AdapterSlot {
            slot_name: slot_name.to_owned(),
            kind: Krea2AdapterKind::CallerLora,
            checkpoint: Arc::clone(ck),
            sha256: ck.id().sha256.clone(),
            strength: 1.0,
        });
    }

    out.sort_by(|a, b| {
        a.slot_name
            .cmp(&b.slot_name)
            .then_with(|| a.sha256.cmp(&b.sha256))
    });
    out
}

/// Build deterministic warm-cache adapter keys for active Krea 2 adapter slots so
/// [`WarmKrea2Runner`] hot-swaps LoRAs and `img_in.modules_to_save` cleanly on cache hits.
pub fn krea2_adapter_keys(slots: &[Krea2AdapterSlot]) -> Vec<WarmAdapterKey> {
    slots
        .iter()
        .map(|s| WarmAdapterKey::new(&s.slot_name, &s.sha256, s.kind.tag(), s.strength))
        .collect()
}

/// Normalize a Krea 2 LoRA target module key to match `Krea2Transformer2DModel`'s `Linear`
/// weight names (stripping any leading `diffusion_model.` / `transformer.` / `model.` prefix).
fn normalize_krea2_lora_target(target: &str) -> String {
    let mut t = target;
    for prefix in [
        "diffusion_model.",
        "transformer.",
        "base_model.model.",
        "model.",
    ] {
        if let Some(stripped) = t.strip_prefix(prefix) {
            t = stripped;
        }
    }
    t.to_owned()
}

/// Load PEFT LoRA weights from a Krea 2 TensorFS adapter checkpoint (`transformer` component).
/// Returns `Ok(None)` if the checkpoint contains only `img_in.modules_to_save` weights with no
/// PEFT LoRA A/B pairs.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn load_krea2_lora_from_checkpoint(
    name: &str,
    ck: &Checkpoint,
    strength: f32,
) -> Result<Option<LoraAdapter>> {
    struct Partial {
        down: Option<(Vec<usize>, Vec<f32>)>,
        up: Option<(Vec<usize>, Vec<f32>)>,
        alpha: Option<f32>,
    }
    let mut partials: BTreeMap<String, Partial> = BTreeMap::new();
    let mut config_alpha: Option<f32> = None;

    for comp in ck.components() {
        let cfg_json: Value =
            serde_json::from_slice(&tensorfs::format::config_json(&comp.config))
                .unwrap_or(Value::Null);
        if config_alpha.is_none() {
            config_alpha = cfg_json
                .get("lora_alpha")
                .and_then(Value::as_f64)
                .map(|v| v as f32);
        }
        for t in &comp.tensors {
            let Some(parsed) = parse_lora_key(&t.key) else {
                continue;
            };
            let raw = ck.read(&comp.name, &t.key).map_err(|e| {
                strassen::internal::weights::describe_checkpoint_read_error(
                    ck,
                    &comp.name,
                    Some(&format!("Krea 2 LoRA {name}")),
                    Some(&t.key),
                    None,
                    e,
                )
            })?;
            let vals = convert_bytes_to_f32(t.dtype.name(), &raw)
                .map_err(|e| Error::Weights(format!("decode Krea 2 LoRA {}: {e}", t.key)))?;
            let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
            let target = normalize_krea2_lora_target(&parsed.target_module);
            let entry = partials.entry(target).or_insert(Partial {
                down: None,
                up: None,
                alpha: None,
            });
            match parsed.role {
                LoraTensorRole::Down => entry.down = Some((shape, vals)),
                LoraTensorRole::Up => entry.up = Some((shape, vals)),
                LoraTensorRole::Alpha if vals.len() == 1 => entry.alpha = Some(vals[0]),
                _ => {}
            }
        }
    }

    if partials.is_empty() {
        return Ok(None);
    }

    let mut layers = Vec::with_capacity(partials.len());
    for (target, p) in partials {
        let (down_shape, down) = p.down.ok_or_else(|| {
            Error::Weights(format!("Krea 2 LoRA {name:?} {target} missing lora_A"))
        })?;
        let (up_shape, up) = p.up.ok_or_else(|| {
            Error::Weights(format!("Krea 2 LoRA {name:?} {target} missing lora_B"))
        })?;
        if down_shape.len() != 2 || up_shape.len() != 2 || down_shape[0] != up_shape[1] {
            return Err(Error::Weights(format!(
                "Krea 2 LoRA {name:?} {target} invalid shapes down={down_shape:?} up={up_shape:?}"
            )));
        }
        let (rank, in_features) = (down_shape[0], down_shape[1]);
        let out_features = up_shape[0];
        let alpha = p.alpha.or(config_alpha).unwrap_or(rank as f32);
        layers.push(LoraLayerDelta::new(
            target,
            in_features,
            out_features,
            rank,
            alpha,
            down,
            up,
            None,
            LoraFormat::DiffusersLora,
        )?);
    }

    Ok(Some(LoraAdapter::from_layers(
        name,
        LoraFormat::DiffusersLora,
        strength,
        layers,
    )))
}

/// Load active Krea 2 LoRA set and optional widened `img_in.modules_to_save` control override
/// from the selected [`Krea2AdapterSlot`]s.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn load_krea2_adapters(
    engine: &Arc<Engine>,
    dim: usize,
    adapter_slots: &[Krea2AdapterSlot],
) -> Result<(Arc<LoraSet>, Option<PinnedModule<Krea2ImgInOverride>>)> {
    if adapter_slots.is_empty() {
        return Ok((LoraSet::empty_arc(), None));
    }

    let mut set = LoraSet::empty();
    let mut img_in_override: Option<PinnedModule<Krea2ImgInOverride>> = None;

    for slot in adapter_slots {
        let adapter_name = format!("{}:{}", slot.slot_name, slot.sha256);
        if let Some(lora) =
            load_krea2_lora_from_checkpoint(&adapter_name, &slot.checkpoint, slot.strength)?
        {
            set.push(lora);
        }

        if let Krea2AdapterKind::Builtin(adapter) = slot.kind
            && adapter.supports_img_in_modules_to_save()
            && let Some(tf) = slot.checkpoint.header().component("transformer")
            && let Some(weight_meta) = tf.tensors.iter().find(|t| {
                t.key == "img_in.modules_to_save.weight"
                    || t.key == "transformer.img_in.modules_to_save.weight"
            })
        {
            if weight_meta.shape.len() != 2 {
                return Err(Error::Weights(format!(
                    "Krea 2 adapter {:?} `{}` expected 2D shape, got {:?}",
                    slot.slot_name, weight_meta.key, weight_meta.shape
                )));
            }
            let is_prefixed = weight_meta.key.starts_with("transformer.");
            let control_in_channels = weight_meta.shape[1] as usize;
            #[cfg(feature = "cuda")]
            let ov_loader = {
                let loader = WeightLoader::from_checkpoint_live(
                    Arc::clone(engine),
                    Arc::clone(&slot.checkpoint),
                    "transformer",
                    QuantPolicy::force_bf16(),
                )?;
                if is_prefixed {
                    loader.pp("transformer")
                } else {
                    loader
                }
            };
            #[cfg(not(feature = "cuda"))]
            let ov_loader = {
                let _ = engine;
                let mut host_map = BTreeMap::new();
                for t in &tf.tensors {
                    let norm_key = if is_prefixed {
                        t.key.strip_prefix("transformer.")
                    } else {
                        Some(t.key.as_str())
                    };
                    if let Some(nk) = norm_key
                        && nk.starts_with("img_in.modules_to_save.")
                    {
                        let raw = slot.checkpoint.read("transformer", &t.key).map_err(|e| {
                            Error::Weights(format!("failed to read Krea 2 override `{}`: {e}", t.key))
                        })?;
                        let bf16_bytes = match &t.dtype {
                            tensorfs::format::Dtype::BF16 => raw,
                            tensorfs::format::Dtype::F32 => {
                                let mut out = Vec::with_capacity(raw.len() / 2);
                                for chunk in raw.chunks_exact(4) {
                                    let f = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                                    out.extend_from_slice(&f32_to_bf16_bits(f).to_le_bytes());
                                }
                                out
                            }
                            other => {
                                return Err(Error::Weights(format!(
                                    "unsupported CPU Krea 2 override dtype {other:?} for `{}`",
                                    t.key
                                )));
                            }
                        };
                        host_map.insert(nk.to_owned(), bf16_bytes);
                    }
                }
                WeightLoader::from_host_bytes_map(host_map, 0)
            };
            let ov = Krea2ImgInOverride::load(adapter, control_in_channels, dim, &ov_loader)?;
            img_in_override = Some(ov);
        }
    }

    Ok((Arc::new(set), img_in_override))
}

/// Cap reference image dimensions to at most [`KREA2_MAX_REF_PIXELS`] (`1024 * 1024` = 1 MP)
/// while preserving aspect ratio and snapping to positive multiples of `stride` (`16` canonically).
pub fn cap_krea2_reference_dimensions(rw: u32, rh: u32, stride: u32) -> (u32, u32) {
    let stride = stride.max(1);
    let rw = rw.max(1);
    let rh = rh.max(1);
    let area = u64::from(rw) * u64::from(rh);
    let (mut tw, mut th) = if area <= KREA2_MAX_REF_PIXELS {
        (
            snap_to_positive_stride(rw, stride),
            snap_to_positive_stride(rh, stride),
        )
    } else {
        let scale = (KREA2_MAX_REF_PIXELS as f64 / area as f64).sqrt();
        let sw = ((f64::from(rw) * scale) / f64::from(stride)).floor().max(1.0) as u32 * stride;
        let sh = ((f64::from(rh) * scale) / f64::from(stride)).floor().max(1.0) as u32 * stride;
        (sw, sh)
    };
    while u64::from(tw) * u64::from(th) > KREA2_MAX_REF_PIXELS && (tw > stride || th > stride) {
        if tw >= th && tw > stride {
            tw -= stride;
        } else if th > stride {
            th -= stride;
        } else {
            break;
        }
    }
    (tw.max(stride), th.max(stride))
}

/// Truncate a Krea 2 sigma schedule (`[1.0, ..., 0.0]`) at `denoise` for img2img execution:
/// `[denoise, *(s for s in full_sigmas if s < denoise)]`.
pub fn truncate_krea2_sigmas(full_sigmas: &[f64], denoise: f64) -> Vec<f64> {
    if denoise >= 1.0 || full_sigmas.len() < 2 {
        return full_sigmas.to_vec();
    }
    let mut out = vec![denoise];
    out.extend(full_sigmas.iter().copied().filter(|&s| s < denoise));
    if out.last().copied().unwrap_or(1.0) != 0.0 {
        out.push(0.0);
    }
    out
}

fn resize_for_vlm_max_side(rgb: &[u8], w: u32, h: u32, max_side: u32) -> Result<(u32, u32, Vec<u8>)> {
    let longest = w.max(h);
    if longest <= max_side {
        return Ok((w, h, rgb.to_vec()));
    }
    let scale = f64::from(max_side) / f64::from(longest);
    let tw = ((f64::from(w) * scale).round() as u32).max(1);
    let th = ((f64::from(h) * scale).round() as u32).max(1);
    let resized = strassen_media::resize::resize_lanczos3_rgb8(
        rgb,
        w as usize,
        h as usize,
        tw as usize,
        th as usize,
        strassen_media::resize::RoundingMode::HalfAwayFromZero,
    )
    .map_err(|e| Error::Config(e.to_string()))?;
    Ok((tw, th, resized))
}

impl Krea2RequestExtras {
    /// Parse Krea 2 extensions from a `PrepareRequest` / `Invoke` payload.
    pub fn from_payload(
        payload: &Value,
        entrypoint: &str,
        staged: &StagedInputs,
    ) -> std::result::Result<Self, String> {
        let ep_lower = entrypoint.to_ascii_lowercase();
        let (mut control_mode, mut explicit_control_mode) = if ep_lower.contains("depth") {
            (Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Depth), true)
        } else if ep_lower.contains("pose") {
            (Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Pose), true)
        } else if ep_lower.contains("lineart") {
            (
                Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Lineart),
                true,
            )
        } else if ep_lower.contains("inpaint") {
            (
                Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Inpaint),
                true,
            )
        } else if ep_lower.contains("edit") {
            (Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Edit), true)
        } else {
            (Krea2ControlMode::Base, false)
        };

        let Some(obj) = payload.as_object() else {
            return Ok(Self {
                control_mode,
                ..Self::default()
            });
        };

        if let Some(mode_str) = obj
            .get("control_mode")
            .or_else(|| obj.get("mode"))
            .and_then(Value::as_str)
        {
            control_mode = match mode_str.trim().to_ascii_lowercase().as_str() {
                "" | "base" | "generate" | "text_to_image" => Krea2ControlMode::Base,
                "edit" => Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Edit),
                "depth" => Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Depth),
                "pose" => Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Pose),
                "lineart" => Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Lineart),
                "inpaint" => Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Inpaint),
                other => {
                    return Err(format!(
                        "unsupported Krea 2 `control_mode` {other:?} (expected base, edit, depth, pose, lineart, or inpaint)"
                    ));
                }
            };
            explicit_control_mode = true;
        }

        let denoise = match obj.get("denoise").filter(|v| !v.is_null()) {
            Some(v) => {
                let d = v
                    .as_f64()
                    .ok_or_else(|| "`denoise` must be a number in (0.0, 1.0]".to_owned())?;
                if !d.is_finite() || d <= 0.0 || d > 1.0 {
                    return Err(format!(
                        "Krea 2 `denoise` ({d}) must be finite and in (0.0, 1.0]"
                    ));
                }
                Some(d)
            }
            None => None,
        };

        let mut control_image: Option<ImageInputSource> = None;
        let mut control_strength: f32 = 1.0;

        // Parse `krea-2.json` schema `control: [{image, kind, strength}]` (first active entry with
        // `strength > 0.0`, matching `packages/krea-2/krea_2/__init__.py::_control`).
        if let Some(ctrl_val) = obj.get("control").filter(|v| !v.is_null()) {
            let arr = ctrl_val
                .as_array()
                .ok_or_else(|| "Krea 2 `control` must be a JSON array".to_owned())?;
            let mut active_count = 0usize;
            for (idx, item) in arr.iter().enumerate() {
                let item_obj = item.as_object().ok_or_else(|| {
                    format!("Krea 2 `control[{idx}]` must be a JSON object")
                })?;
                let kind_str = item_obj
                    .get("kind")
                    .and_then(Value::as_str)
                    .ok_or_else(|| format!("Krea 2 `control[{idx}]` is missing `kind`"))?;
                let adapter = parse_krea2_control_kind(kind_str)?;
                let strength = match item_obj.get("strength").filter(|v| !v.is_null()) {
                    Some(v) => {
                        let s = v.as_f64().ok_or_else(|| {
                            format!("Krea 2 `control[{idx}].strength` must be a number")
                        })? as f32;
                        if !s.is_finite() || !(0.0..=2.0).contains(&s) {
                            return Err(format!(
                                "Krea 2 `control[{idx}].strength` ({s}) must be in [0.0, 2.0]"
                            ));
                        }
                        s
                    }
                    None => 1.0,
                };
                let img_val = item_obj
                    .get("image")
                    .filter(|v| !v.is_null())
                    .ok_or_else(|| format!("Krea 2 `control[{idx}]` is missing `image`"))?;
                let img_src = ImageInputSource::from_json(
                    img_val,
                    staged,
                    &format!("control[{idx}].image"),
                )?;
                if strength > 0.0 {
                    active_count += 1;
                    if active_count == 1 {
                        control_mode = Krea2ControlMode::Builtin(adapter);
                        control_image = Some(img_src);
                        control_strength = strength;
                        explicit_control_mode = true;
                    }
                }
            }
            if active_count > 1 {
                tracing::warn!(
                    active_controls = active_count,
                    "Krea 2 reads one active control map; using the first entry with strength > 0"
                );
            }
        }

        if control_image.is_none() {
            control_image = obj
                .get("control_image")
                .filter(|v| !v.is_null())
                .map(|v| ImageInputSource::from_json(v, staged, "control_image"))
                .transpose()?;
        }

        let mut init_image = obj
            .get("init_image")
            .filter(|v| !v.is_null())
            .map(|v| ImageInputSource::from_json(v, staged, "init_image"))
            .transpose()?;

        if let Some(img_val) = obj.get("image").filter(|v| !v.is_null()) {
            let img_src = ImageInputSource::from_json(img_val, staged, "image")?;
            // Preserve legacy callers passing `{"control_mode": "depth", "image": ...}` (no
            // `control` array, no `control_image`, no `denoise`), while routing `image` + `denoise`
            // or `control_mode = Base` to img2img `init_image`!
            if control_image.is_none()
                && explicit_control_mode
                && control_mode != Krea2ControlMode::Base
                && denoise.is_none()
            {
                control_image = Some(img_src);
            } else if init_image.is_none() {
                init_image = Some(img_src);
            }
        }

        let mask_image = obj
            .get("mask_image")
            .or_else(|| obj.get("inpaint_mask"))
            .or_else(|| obj.get("mask"))
            .filter(|v| !v.is_null())
            .map(|v| ImageInputSource::from_json(v, staged, "mask_image"))
            .transpose()?;

        let mut reference_images = Vec::new();
        let mut reference_keys = Vec::new();
        let mut edit_ref_index: Option<usize> = None;
        if let Some(arr_val) = obj
            .get("reference_images")
            .or_else(|| obj.get("references"))
            .or_else(|| obj.get("pictures"))
            .filter(|v| !v.is_null())
        {
            let arr = arr_val
                .as_array()
                .ok_or_else(|| "`reference_images` must be a JSON array".to_owned())?;
            if arr.len() > 8 {
                return Err(format!(
                    "Krea 2 supports at most 8 reference images (got {})",
                    arr.len()
                ));
            }
            for (i, item) in arr.iter().enumerate() {
                let role = parse_reference_role_field(item)?;
                let key = item
                    .as_object()
                    .and_then(|m| {
                        m.get("key")
                            .or_else(|| m.get("name"))
                            .and_then(Value::as_str)
                    })
                    .unwrap_or("")
                    .to_owned();
                let idx = reference_images.len();
                record_edit_reference_index(&mut edit_ref_index, idx, role)?;
                reference_images.push(ImageInputSource::from_json(
                    item,
                    staged,
                    &format!("reference_images[{i}]"),
                )?);
                reference_keys.push(key);
            }
            if let Some(idx) = edit_ref_index
                && idx > 0
            {
                let img = reference_images.remove(idx);
                let key = reference_keys.remove(idx);
                reference_images.insert(0, img);
                reference_keys.insert(0, key);
                edit_ref_index = Some(0);
            }
        }
        if reference_images.is_empty() {
            let mut extracted = crate::media_io::extract_prompt_and_references(obj, staged)?;
            if extracted.image_references.len() > 8 {
                return Err(format!(
                    "Krea 2 supports at most 8 reference images (got {})",
                    extracted.image_references.len()
                ));
            }
            if extracted.promote_edit_to_front() {
                edit_ref_index = Some(0);
            }
            for (key, src) in extracted.image_references {
                reference_keys.push(key);
                reference_images.push(src);
            }
        }
        let has_edit_target = edit_ref_index.is_some();

        let megapixels = match obj.get("megapixels").filter(|v| !v.is_null()) {
            None => None,
            Some(v) => {
                let mp = v
                    .as_f64()
                    .or_else(|| v.as_str().and_then(|s| s.trim().parse::<f64>().ok()))
                    .ok_or_else(|| "`megapixels` must be a positive number".to_owned())?;
                if !mp.is_finite() || mp <= 0.0 {
                    return Err(format!("`megapixels` ({mp}) must be finite and positive"));
                }
                Some(mp)
            }
        };
        let explicit_dimensions = obj.get("width").is_some_and(|v| !v.is_null())
            || obj.get("height").is_some_and(|v| !v.is_null())
            || obj
                .get("aspect_ratio")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.trim().is_empty());

        // Auto-select `Krea2ControlMode::Builtin(Edit)` when `reference_images` is non-empty and
        // `control_mode` was not explicitly set to a channel/control adapter.
        if !reference_images.is_empty()
            && control_mode == Krea2ControlMode::Base
            && !explicit_control_mode
        {
            control_mode = Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Edit);
        }

        let output_format = match obj.get("output_format").and_then(Value::as_str) {
            Some(s) => ImageFormat::parse(s)?,
            None => ImageFormat::Webp,
        };
        let (profile, attention_backend) = crate::parse_inference_profile_and_attention(obj)?;

        Ok(Self {
            control_mode,
            control_image,
            control_strength,
            mask_image,
            init_image,
            denoise,
            reference_images,
            reference_keys,
            has_edit_target,
            megapixels,
            explicit_dimensions,
            output_format,
            profile,
            attention_backend,
        })
    }

    pub fn resolve_attention_policy(&self, arch: strassen::SmArch) -> Result<AttentionPolicy> {
        self.resolve_attention_policy_for_lane(arch, strassen::QuantLane::Bf16)
    }

    pub fn resolve_attention_policy_for_lane(
        &self,
        arch: strassen::SmArch,
        quant_lane: strassen::QuantLane,
    ) -> Result<AttentionPolicy> {
        crate::resolve_image_attention_policy_for_lane(
            self.profile,
            self.attention_backend,
            arch,
            quant_lane,
        )
    }

    pub fn resolve_inputs(
        &mut self,
        staged: &StagedInputs,
    ) -> std::result::Result<(), StagedInputError> {
        if let Some(ref mut src) = self.control_image {
            src.resolve_inputs(staged)?;
        }
        if let Some(ref mut mask) = self.mask_image {
            mask.resolve_inputs(staged)?;
        }
        if let Some(ref mut init) = self.init_image {
            init.resolve_inputs(staged)?;
        }
        for r in &mut self.reference_images {
            r.resolve_inputs(staged)?;
        }
        Ok(())
    }

    pub fn default_steps(variant: &str, turbo: bool) -> usize {
        if turbo || variant.contains("turbo") {
            KREA2_TURBO_DEFAULT_STEPS
        } else {
            KREA2_RAW_DEFAULT_STEPS
        }
    }

    pub fn default_guidance(variant: &str, turbo: bool) -> f32 {
        if turbo || variant.contains("turbo") {
            KREA2_TURBO_DEFAULT_GUIDANCE
        } else {
            KREA2_RAW_DEFAULT_GUIDANCE
        }
    }
}

/// Fetch and validate real Krea 2 Qwen3-VL-4B 12-layer tapped hidden states (with optional
/// multimodal reference/control pictures) via `cozy-llama` IPC or precomputed `.safetensors`
/// override (refusing silent fallback!).
#[allow(clippy::too_many_arguments)]
pub fn prepare_krea2_conditioning_with_pictures_cached(
    prompt: &str,
    images: Vec<LlmRgbImage>,
    labels: bool,
    expected_concat_dim: usize,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
) -> Result<ExtractedHiddenStates> {
    let hs = resolve_hidden_states_cached(
        llm_cfg,
        llm_cache,
        precomputed_override,
        &LlmHiddenStateQuery::krea2_qwen3_vl_with_pictures(
            prompt,
            images,
            labels,
            Some(expected_concat_dim),
        ),
        "Krea 2 Qwen3-VL-4B hidden states",
    )?;
    if hs.hidden_dim != expected_concat_dim {
        return Err(Error::Config(format!(
            "Krea 2 Qwen3-VL concatenated hidden_dim ({}) != expected ({expected_concat_dim})",
            hs.hidden_dim
        )));
    }
    Ok(hs)
}

/// Fetch and validate real Krea 2 Qwen3-VL-4B 12-layer tapped hidden states via `cozy-llama` IPC
/// or precomputed `.safetensors` override (refusing silent fallback!).
pub fn prepare_krea2_conditioning_cached(
    prompt: &str,
    expected_concat_dim: usize,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
) -> Result<ExtractedHiddenStates> {
    prepare_krea2_conditioning_with_pictures_cached(
        prompt,
        Vec::new(),
        false,
        expected_concat_dim,
        llm_cfg,
        llm_cache,
        precomputed_override,
    )
}

/// Validate Krea 2 control/reference/mask inputs loudly (refusing silent drops or unconditioned
/// execution when a built-in control mode requires an input image).
pub fn validate_krea2_control_inputs(extras: &Krea2RequestExtras) -> Result<()> {
    if extras.mask_image.is_some()
        && extras.control_mode != Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Inpaint)
    {
        return Err(Error::Config(
            "Krea 2 `mask_image` is only supported with `control_mode = inpaint`".into(),
        ));
    }
    match extras.control_mode {
        Krea2ControlMode::Base => {
            if extras.control_image.is_some() {
                return Err(Error::Config(
                    "Krea 2 `control_mode = base` does not accept `control_image` (specify `control_mode` = `depth`, `pose`, `lineart`, `inpaint`, or `edit`)"
                        .into(),
                ));
            }
        }
        Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Edit) => {
            if extras.control_image.is_none() && extras.reference_images.is_empty() {
                return Err(Error::Config(
                    "Krea 2 `control_mode = edit` requires at least one reference image (`reference_images` or `control_image`/`image`)"
                        .into(),
                ));
            }
        }
        Krea2ControlMode::Builtin(
            adapter @ (Krea2BuiltinAdapter::Depth
            | Krea2BuiltinAdapter::Pose
            | Krea2BuiltinAdapter::Lineart
            | Krea2BuiltinAdapter::Inpaint),
        ) => {
            if extras.control_image.is_none() {
                return Err(Error::Config(format!(
                    "Krea 2 `control_mode = {}` requires a `control_image` (or `image`)",
                    adapter.as_str()
                )));
            }
        }
    }
    let edit_source_count =
        if extras.control_mode == Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Edit) {
            usize::from(extras.control_image.is_some()) + extras.reference_images.len()
        } else {
            extras.reference_images.len()
        };
    if edit_source_count > KREA2_EDIT_MAX_PICTURES {
        return Err(Error::Config(format!(
            "Krea 2 Identity Edit supports at most {KREA2_EDIT_MAX_PICTURES} reference pictures (got {edit_source_count})"
        )));
    }
    Ok(())
}

/// Upload RGB8 `[H, W, 3]` pixels normalized to `[-1.0, 1.0]` as `[1, 3, H, W]` BF16 NCHW,
/// optionally zeroing masked regions (`pixels * (1.0 - mask)` for inpainting).
fn upload_rgb8_nchw_bf16(
    ctx: &StepCtx,
    rgb: &[u8],
    width: usize,
    height: usize,
    inpaint_mask_01: Option<&[f32]>,
) -> Result<Tensor> {
    let hw = width * height;
    let mut nchw = vec![0.0f32; 3 * hw];
    for idx in 0..hw {
        let keep = inpaint_mask_01.map_or(1.0f32, |m| (1.0 - m[idx]).clamp(0.0, 1.0));
        let base = idx * 3;
        nchw[idx] = ((f32::from(rgb[base]) / 127.5) - 1.0) * keep;
        nchw[hw + idx] = ((f32::from(rgb[base + 1]) / 127.5) - 1.0) * keep;
        nchw[2 * hw + idx] = ((f32::from(rgb[base + 2]) / 127.5) - 1.0) * keep;
    }
    let t = ctx.from_host_f32_as_bf16(&nchw, [1, 3, height, width])?;
    Ok(t.with_layout(Layout::Nchw))
}

/// Copy a scratch-allocated tensor into a persistent buffer that survives `ctx.begin_step()`
/// across multi-image loops.
fn persist_krea2_tensor(ctx: &StepCtx, src: &Tensor) -> Result<Tensor> {
    let c = nn::contiguous(ctx, src)?;
    let mut dst = ctx.alloc_persistent(c.dim_vec(), c.dtype())?;
    nn::copy_into(ctx, &c, &mut dst)?;
    Ok(dst.with_layout(src.layout()))
}

fn snap_to_positive_stride(dim: u32, stride: u32) -> u32 {
    if dim > 0 && dim.is_multiple_of(stride) {
        dim
    } else {
        ((dim + stride / 2) / stride).max(1) * stride
    }
}

struct EncodedKrea2Conditioning {
    channel_control: Option<Tensor>,
    ref_latents: Option<Tensor>,
    ref_grid_shapes: Vec<(usize, usize)>,
    ref_specs: Vec<Krea2RefSpec>,
    isolate_after_refs: bool,
    after_refs_zero_timestep: bool,
    init_latents: Option<Tensor>,
    vlm_images: Vec<LlmRgbImage>,
    vlm_labels: bool,
}

/// Fit an Identity Edit reference image into the output `(out_w, out_h)` patch grid matching
/// `packages/krea-2/krea_2/adapters.py::fitted` (`_fit_encode_image` / `_fit_prep`):
/// - Within 8% of the output aspect ratio: minimal center-crop to cover and resize to `(out_w, out_h)`.
/// - Otherwise: fit inside `(out_w, out_h)` snapped down to positive multiples of `stride` (`16 px`),
///   center-cropped at the same scale so aspect ratio is preserved without stretching.
///
/// Returns `(new_w, new_h, resized_rgb, (origin_row, origin_col))` with centered fractional patch
/// origins inside the output grid.
pub fn fit_krea2_edit_image(
    rgb: &[u8],
    src_w: u32,
    src_h: u32,
    out_w: u32,
    out_h: u32,
    stride: u32,
) -> Result<(u32, u32, Vec<u8>, (f32, f32))> {
    let stride = stride.max(1);
    if src_w == 0 || src_h == 0 || out_w == 0 || out_h == 0 {
        return Err(Error::Config(format!(
            "fit_krea2_edit_image requires positive dims, got src={src_w}x{src_h}, out={out_w}x{out_h}"
        )));
    }
    let ih = f64::from(src_h);
    let iw = f64::from(src_w);
    let h = f64::from(out_h);
    let w = f64::from(out_w);
    let scale = (h / ih).min(w / iw);

    let (new_w, new_h, crop_w, crop_h) = if ih * scale >= h * 0.92 && iw * scale >= w * 0.92 {
        let cover = (h / ih).max(w / iw);
        let ch = ((h / cover).round_ties_even() as u32).clamp(1, src_h);
        let cw = ((w / cover).round_ties_even() as u32).clamp(1, src_w);
        (out_w, out_h, cw, ch)
    } else {
        let snap_down = |v: u32| (v / stride * stride).max(stride);
        let nh = snap_down((ih * scale).floor() as u32).min(snap_down(out_h));
        let nw = snap_down((iw * scale).floor() as u32).min(snap_down(out_w));
        let ch = ((f64::from(nh) / scale).round_ties_even() as u32).clamp(1, src_h);
        let cw = ((f64::from(nw) / scale).round_ties_even() as u32).clamp(1, src_w);
        (nw, nh, cw, ch)
    };

    let cropped = if crop_w == src_w && crop_h == src_h {
        rgb.to_vec()
    } else {
        strassen_media::resize::center_crop_rgb_u8(rgb, src_w, src_h, crop_w, crop_h)
            .map_err(|e| Error::Config(e.to_string()))?
    };
    let resized = if crop_w == new_w && crop_h == new_h {
        cropped
    } else {
        strassen_media::resize::resize_lanczos3_rgb8(
            &cropped,
            crop_w as usize,
            crop_h as usize,
            new_w as usize,
            new_h as usize,
            strassen_media::resize::RoundingMode::HalfAwayFromZero,
        )
        .map_err(|e| Error::Config(e.to_string()))?
    };
    let origin_row = ((f64::from(out_h) - f64::from(new_h)) / f64::from(stride) / 2.0).max(0.0) as f32;
    let origin_col = ((f64::from(out_w) - f64::from(new_w)) / f64::from(stride) / 2.0).max(0.0) as f32;
    Ok((new_w, new_h, resized, (origin_row, origin_col)))
}

/// Build Identity Edit V2 `Krea2RefSpec` entries matching `packages/krea-2/krea_2/adapters.py::edit_references`:
/// - All edit references are placed **before** target (`before_target = true`).
/// - 1 reference: `frame = 1`, `origin = (origin_row, target_grid_w)` when `free_layout` (control
///   map active) else `origin`, `boost = 2.0`.
/// - 2 references: ref 0 (`scene`) at `frame = 1, origin = o0, boost = 1.0`; ref 1 (`person`) at
///   `frame = 2, origin = (o1.0, target_grid_w)` (`beside` the canvas), `boost = 2.0`.
pub fn build_krea2_edit_ref_specs(
    grids_and_origins: &[((usize, usize), (f32, f32))],
    target_grid_w: usize,
    free_layout: bool,
) -> Vec<Krea2RefSpec> {
    match grids_and_origins {
        [] => Vec::new(),
        [((gh, gw), (or, oc))] => {
            let origin_col = if free_layout {
                target_grid_w as f32
            } else {
                *oc
            };
            vec![Krea2RefSpec::before(
                *gh,
                *gw,
                1.0,
                *or,
                origin_col,
                KREA2_EDIT_REF_BOOST,
            )]
        }
        [((gh0, gw0), (or0, oc0)), ((gh1, gw1), (or1, _oc1)), ..] => vec![
            Krea2RefSpec::before(*gh0, *gw0, 1.0, *or0, *oc0, 1.0),
            Krea2RefSpec::before(
                *gh1,
                *gw1,
                2.0,
                *or1,
                target_grid_w as f32,
                KREA2_EDIT_REF_BOOST,
            ),
        ],
    }
}

/// Zero transparent RGBA pixels (`alpha < 128`) to black RGB8 (matching Krea 2's inpaint-edit
/// alpha convention in `packages/krea-2/krea_2/__init__.py::blacked`).
fn blacked_rgba_to_rgb8(rgba: &[u8]) -> Vec<u8> {
    let mut rgb = Vec::with_capacity((rgba.len() / 4) * 3);
    for px in rgba.chunks_exact(4) {
        if px[3] < 128 {
            rgb.extend_from_slice(&[0, 0, 0]);
        } else {
            rgb.extend_from_slice(&px[..3]);
        }
    }
    rgb
}

/// Decode and VAE-encode Krea 2 `control_image` (plus optional inpaint `mask_image`),
/// `reference_images` (capped to 1 MP = `1024 * 1024` pixels and encoded inside `ctx.scope` so
/// multi-ref / 4K inputs never accumulate VAE activations in VRAM), optional img2img
/// `init_image`, and resized Qwen3-VL-4B grounding images.
fn encode_krea2_conditioning(
    ctx: &StepCtx,
    pipeline: &Krea2Pipeline,
    extras: &Krea2RequestExtras,
    width: u32,
    height: u32,
    stride: u32,
) -> Result<EncodedKrea2Conditioning> {
    validate_krea2_control_inputs(extras)?;

    let cfg = &pipeline.transformer.config;
    let patch_size = cfg.patch_size.max(1);
    let vae_scale = (stride as usize) / patch_size;

    // Determine whether the control image uses channel-concat (`img_in.modules_to_save`, e.g.
    // `depth` or explicit override/mask) or ai-toolkit sequence-concat (`pose`/`lineart`/`inpaint`
    // without `img_in_override`).
    let use_channel_control = match extras.control_mode {
        Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Depth) => true,
        Krea2ControlMode::Builtin(
            Krea2BuiltinAdapter::Pose
            | Krea2BuiltinAdapter::Lineart
            | Krea2BuiltinAdapter::Inpaint,
        ) => pipeline.transformer.img_in_override.is_some() || extras.mask_image.is_some(),
        Krea2ControlMode::Base | Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Edit) => false,
    };

    // 1. Channel-concat control latent (Depth, or Pose/Lineart/Inpaint with `img_in_override`).
    let channel_control = if use_channel_control {
        let ctrl_src = extras
            .control_image
            .as_ref()
            .expect("validated control_image");
        let (cw, ch, crgb) = ctrl_src.decode_rgb()?;
        let ctrl_rgb = if cw == width && ch == height {
            crgb
        } else {
            strassen_media::resize::resize_cover_crop_rgb8(
                &crgb,
                cw as usize,
                ch as usize,
                width as usize,
                height as usize,
                strassen_media::resize::RoundingMode::HalfAwayFromZero,
            )
            .map_err(|e| Error::Config(e.to_string()))?
        };

        let mask_01: Option<Vec<f32>> = match extras.mask_image {
            Some(ref mask_src) => {
                let (mw, mh, mrgb) = mask_src.decode_rgb()?;
                let mask_rgb = if mw == width && mh == height {
                    mrgb
                } else {
                    strassen_media::resize::resize_cover_crop_rgb8(
                        &mrgb,
                        mw as usize,
                        mh as usize,
                        width as usize,
                        height as usize,
                        strassen_media::resize::RoundingMode::HalfAwayFromZero,
                    )
                    .map_err(|e| Error::Config(e.to_string()))?
                };
                let hw = (width as usize) * (height as usize);
                let mut mask = Vec::with_capacity(hw);
                for i in 0..hw {
                    let b = i * 3;
                    let lum = (0.299 * f32::from(mask_rgb[b])
                        + 0.587 * f32::from(mask_rgb[b + 1])
                        + 0.114 * f32::from(mask_rgb[b + 2]))
                        / 255.0;
                    mask.push(lum.clamp(0.0, 1.0));
                }
                Some(mask)
            }
            None => None,
        };

        let p2 = patch_size * patch_size;
        let wants_mask_channels = pipeline
            .transformer
            .img_in_override
            .as_ref()
            .is_some_and(|ov| ov.control_in_channels == 2 * cfg.in_channels + p2);

        let persisted = ctx.scope(|s| {
            let pixels = upload_rgb8_nchw_bf16(
                s,
                &ctrl_rgb,
                width as usize,
                height as usize,
                mask_01.as_deref(),
            )?;
            let ctrl_latents = pipeline.encode_image_to_latents(s, &pixels)?;
            let combined_ctrl = if let (Some(mask), true) = (mask_01.as_deref(), wants_mask_channels)
            {
                let lat_h = (height as usize) / vae_scale;
                let lat_w = (width as usize) / vae_scale;
                let mask_lat = strassen_media::mask::downsample_mask_area_f32(
                    mask,
                    width as usize,
                    height as usize,
                    lat_w,
                    lat_h,
                )
                .map_err(|e| Error::Config(e.to_string()))?;
                let mask_nchw = s
                    .from_host_f32_as_bf16(&mask_lat, [1, 1, lat_h, lat_w])?
                    .with_layout(Layout::Nchw);
                let packed_mask = pack_krea2_latents(s, &mask_nchw, patch_size)?;
                nn::cat(s, &[&ctrl_latents, &packed_mask], -1)?
            } else {
                ctrl_latents
            };
            persist_krea2_tensor(s, &combined_ctrl)
        })?;
        Some(persisted)
    } else {
        None
    };

    // 2. Sequence-concatenated reference latents:
    //    - Identity Edit / `reference_images` go BEFORE target (`Branch.before`), capped to
    //      `KREA2_EDIT_MAX_PICTURES = 2`, fitted into the output patch grid via `fit_krea2_edit_image`
    //      with centered fractional RoPE origins, `beside` column placement, and `boost = 2.0`.
    //    - ai-toolkit context-concat control maps (Pose/Lineart/Inpaint without `img_in_override`)
    //      go AFTER target (`Branch.after`) with `t = 0.0` modulation and `-inf` isolation mask.
    let edit_sources: Vec<&ImageInputSource> =
        if extras.control_mode == Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Edit) {
            extras
                .control_image
                .iter()
                .chain(extras.reference_images.iter())
                .collect()
        } else {
            extras.reference_images.iter().collect()
        };
    if edit_sources.len() > KREA2_EDIT_MAX_PICTURES {
        return Err(Error::Config(format!(
            "Krea 2 Identity Edit supports at most {KREA2_EDIT_MAX_PICTURES} reference pictures (got {})",
            edit_sources.len()
        )));
    }

    let context_control_source: Option<(&ImageInputSource, Krea2BuiltinAdapter)> =
        match extras.control_mode {
            Krea2ControlMode::Builtin(
                adapter @ (Krea2BuiltinAdapter::Pose
                | Krea2BuiltinAdapter::Lineart
                | Krea2BuiltinAdapter::Inpaint),
            ) if !use_channel_control => extras.control_image.as_ref().map(|s| (s, adapter)),
            _ => None,
        };

    let target_grid_w = (width / stride) as usize;
    let has_control_map = channel_control.is_some() || context_control_source.is_some();

    let mut encoded_refs: Vec<Tensor> =
        Vec::with_capacity(edit_sources.len() + usize::from(context_control_source.is_some()));
    let mut grids: Vec<(usize, usize)> = Vec::with_capacity(encoded_refs.capacity());
    let mut edit_grids_and_origins: Vec<((usize, usize), (f32, f32))> =
        Vec::with_capacity(edit_sources.len());
    let mut edit_vlm_images: Vec<LlmRgbImage> = Vec::with_capacity(edit_sources.len());
    let mut control_vlm_images: Vec<LlmRgbImage> = Vec::new();

    for src in &edit_sources {
        let (rw, rh, rrgb) = src.decode_rgb()?;
        let (vw, vh, vrgb) = resize_for_vlm_max_side(&rrgb, rw, rh, KREA2_VLM_EDIT_MAX_SIDE)?;
        edit_vlm_images.push(LlmRgbImage::new(vw, vh, vrgb)?);

        let (tw, th, sized, origin) = fit_krea2_edit_image(&rrgb, rw, rh, width, height, stride)?;
        let lat = ctx.scope(|s| {
            let pixels = upload_rgb8_nchw_bf16(s, &sized, tw as usize, th as usize, None)?;
            let raw_lat = pipeline.encode_image_to_latents(s, &pixels)?;
            persist_krea2_tensor(s, &raw_lat)
        })?;
        let grid = ((th / stride) as usize, (tw / stride) as usize);
        grids.push(grid);
        edit_grids_and_origins.push((grid, origin));
        encoded_refs.push(lat);
    }

    let mut ref_specs =
        build_krea2_edit_ref_specs(&edit_grids_and_origins, target_grid_w, has_control_map);
    let mut isolate_after_refs = false;
    let mut after_refs_zero_timestep = false;

    if let Some((ctrl_src, adapter)) = context_control_source {
        let (rw, rh, rrgb) = if adapter == Krea2BuiltinAdapter::Inpaint {
            let (aw, ah, rgba) = ctrl_src.decode_rgba()?;
            (aw, ah, blacked_rgba_to_rgb8(&rgba))
        } else {
            ctrl_src.decode_rgb()?
        };
        let (vw, vh, vrgb) = resize_for_vlm_max_side(&rrgb, rw, rh, KREA2_VLM_CONTROL_MAX_SIDE)?;
        control_vlm_images.push(LlmRgbImage::new(vw, vh, vrgb)?);

        let (tw, th) = cap_krea2_reference_dimensions(rw, rh, stride);
        let sized = if tw == rw && th == rh {
            rrgb
        } else {
            strassen_media::resize::resize_cover_crop_rgb8(
                &rrgb,
                rw as usize,
                rh as usize,
                tw as usize,
                th as usize,
                strassen_media::resize::RoundingMode::HalfAwayFromZero,
            )
            .map_err(|e| Error::Config(e.to_string()))?
        };
        let lat = ctx.scope(|s| {
            let pixels = upload_rgb8_nchw_bf16(s, &sized, tw as usize, th as usize, None)?;
            let raw_lat = pipeline.encode_image_to_latents(s, &pixels)?;
            persist_krea2_tensor(s, &raw_lat)
        })?;
        let gh = (th / stride) as usize;
        let gw = (tw / stride) as usize;
        grids.push((gh, gw));
        ref_specs.push(Krea2RefSpec::after(
            gh,
            gw,
            (edit_grids_and_origins.len() + 1) as f32,
        ));
        isolate_after_refs = true;
        after_refs_zero_timestep = true;
        encoded_refs.push(lat);
    }

    let (ref_latents, ref_grid_shapes) = if encoded_refs.is_empty() {
        (None, Vec::new())
    } else if encoded_refs.len() == 1 {
        (Some(encoded_refs.pop().expect("len == 1")), grids)
    } else {
        let cat = ctx.scope(|s| {
            let slices: Vec<&Tensor> = encoded_refs.iter().collect();
            let c = nn::cat(s, &slices, 1)?;
            persist_krea2_tensor(s, &c)
        })?;
        (Some(cat), grids)
    };

    // 3. Optional img2img start image encoded at target `(width, height)` inside `ctx.scope`.
    let init_latents = match extras.init_image {
        Some(ref init_src) => {
            let (iw, ih, irgb) = init_src.decode_rgb()?;
            let sized = if iw == width && ih == height {
                irgb
            } else {
                strassen_media::resize::resize_cover_crop_rgb8(
                    &irgb,
                    iw as usize,
                    ih as usize,
                    width as usize,
                    height as usize,
                    strassen_media::resize::RoundingMode::HalfAwayFromZero,
                )
                .map_err(|e| Error::Config(e.to_string()))?
            };
            let lat = ctx.scope(|s| {
                let pixels =
                    upload_rgb8_nchw_bf16(s, &sized, width as usize, height as usize, None)?;
                let raw_lat = pipeline.encode_image_to_latents(s, &pixels)?;
                persist_krea2_tensor(s, &raw_lat)
            })?;
            Some(lat)
        }
        None => None,
    };

    // Grounded VLM pictures: Identity Edit pictures take precedence (`labels = false`); otherwise
    // ai-toolkit context-concat control maps (`labels = true`).
    let (vlm_images, vlm_labels) = if !edit_vlm_images.is_empty() {
        (edit_vlm_images, false)
    } else if !control_vlm_images.is_empty() {
        (control_vlm_images, true)
    } else {
        (Vec::new(), false)
    };

    Ok(EncodedKrea2Conditioning {
        channel_control,
        ref_latents,
        ref_grid_shapes,
        ref_specs,
        isolate_after_refs,
        after_refs_zero_timestep,
        init_latents,
        vlm_images,
        vlm_labels,
    })
}

/// Core Krea 2 execution helper supporting an optional caller-owned persistent denoising
/// [`StepCtx`] (cached on `WarmKrea2Runner`) so captured `StepGraph`s replay across warm
/// requests with matching geometry without VAE encode/decode ever resizing denoising scratch.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
fn execute_krea2_with_ctx<W: Write + Send + ?Sized>(
    request_id: &str,
    engine: Arc<Engine>,
    pipeline: &mut Krea2Pipeline,
    dit_lane: strassen::QuantLane,
    warm_denoise_ctx: Option<&mut StepCtx>,
    params: &GenerationParams,
    extras: &Krea2RequestExtras,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<(Vec<GeneratedImage>, bool, u64)> {
    // Fail loudly before any LLM or GPU work if required control/reference images are missing.
    validate_krea2_control_inputs(extras)?;

    let cfg = pipeline.transformer.config.clone();
    let expected_concat_dim = cfg.text_num_layers * cfg.text_dim;

    // Inherit the edit target's aspect ratio when `width`/`height`/`aspect_ratio` were omitted,
    // and enforce Krea 2 Identity Edit's 2 MP output ceiling whenever the `edit` adapter is armed.
    let edit_armed = krea2_edit_adapter_armed(extras);
    let max_mp = if edit_armed {
        KREA2_EDIT_MAX_MEGAPIXELS
    } else {
        4.0
    };
    let edit_target_dims = if !extras.explicit_dimensions
        && extras.has_edit_target
        && let Some(src) = extras.reference_images.first()
    {
        let (sw, sh, _rrgb) = src.decode_rgb()?;
        Some((sw, sh))
    } else {
        None
    };
    let (mut eff_w, mut eff_h) = if let Some((sw, sh)) = resolve_inherited_canvas_aspect(
        extras.explicit_dimensions,
        extras.has_edit_target,
        None,
        edit_target_dims,
    ) {
        let target_mp = extras
            .megapixels
            .unwrap_or(KREA2_RAW_DEFAULT_MEGAPIXELS)
            .min(max_mp);
        resolve_krea2_size(sw, sh, target_mp).map_err(Error::Config)?
    } else {
        (params.width, params.height)
    };
    if edit_armed
        && let Some((capped_w, capped_h)) =
            clamp_krea2_edit_output_size(eff_w, eff_h).map_err(Error::Config)?
    {
        tracing::warn!(
            requested_width = eff_w,
            requested_height = eff_h,
            applied_width = capped_w,
            applied_height = capped_h,
            "Krea 2 Identity Edit caps output resolution at 2 MP; clamped {eff_w}x{eff_h} to {capped_w}x{capped_h}"
        );
        eff_w = capped_w;
        eff_h = capped_h;
    }

    let krea_params = if params.turbo {
        Krea2GenerateParams::turbo(eff_w, eff_h)
    } else {
        Krea2GenerateParams::raw(eff_w, eff_h)
    }
    .with_steps(params.steps.max(1))
    .with_guidance(params.guidance_scale);

    let stride = pipeline.pixel_stride();
    krea_params.validate(stride)?;
    let (grid_h, grid_w) = krea_params.patch_grid(stride);
    let img_tokens = grid_h * grid_w;

    let attn_policy = extras.resolve_attention_policy_for_lane(engine.arch(), dit_lane)?;

    // Keep VAE encode/decode & input upload on a separate `vae_ctx` so VAE scratch growth
    // never reallocates the warm denoising `StepCtx` scratch slab (preserving captured graphs!).
    let vae_ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?
        .with_quant_policy(QuantPolicy::auto())
        .with_attn_policy(attn_policy.clone())
        .with_cancel(Arc::clone(&cancel_flag));

    // 1. Decode & VAE-encode reference/control/init images (each scoped in `vae_ctx.scope` with
    //    reference area capped to 1 MP) and prepare grounded Qwen3-VL-4B pictures.
    let encoded_cond =
        encode_krea2_conditioning(&vae_ctx, pipeline, extras, eff_w, eff_h, stride)?;

    // 2. Extract real Qwen3-VL-4B 12-layer conditioning (+ negative branch when Krea CFG active),
    //    passing grounded multimodal pictures when present (mentions already rendered by Calcifer, xs-253).
    let pos_hs = prepare_krea2_conditioning_with_pictures_cached(
        &params.prompt,
        encoded_cond.vlm_images.clone(),
        encoded_cond.vlm_labels,
        expected_concat_dim,
        llm_cfg,
        llm_cache,
        None,
    )?;
    let use_cfg = params.guidance_scale > 0.0;
    let neg_hs = if use_cfg {
        Some(prepare_krea2_conditioning_with_pictures_cached(
            &params.negative_prompt,
            encoded_cond.vlm_images,
            encoded_cond.vlm_labels,
            expected_concat_dim,
            llm_cfg,
            llm_cache,
            None,
        )?)
    } else {
        None
    };

    let mut local_denoise_ctx = if warm_denoise_ctx.is_none() {
        Some(
            StepCtx::with_engine(Arc::clone(&engine), 256 * 1024 * 1024)?
                .with_quant_policy(QuantPolicy::auto())
                .with_attn_policy(attn_policy.clone())
                .with_cancel(Arc::clone(&cancel_flag)),
        )
    } else {
        None
    };
    let denoise_ctx: &mut StepCtx = match warm_denoise_ctx {
        Some(c) => {
            if *c.attn_policy() != attn_policy {
                c.replace_attn_policy(attn_policy);
                pipeline.clear_graph_cache();
            }
            c
        }
        None => local_denoise_ctx.as_mut().expect("created above"),
    };

    // Upload `[1, S_txt, text_num_layers, text_dim]` BF16 tensors (exact row-major match with
    // concatenated `[S_txt, text_num_layers * text_dim]`).
    let pos_t = {
        let mut t = vae_ctx.alloc_persistent(
            [1, pos_hs.seq_len, cfg.text_num_layers, cfg.text_dim],
            DType::Bf16,
        )?;
        vae_ctx.upload_bf16_into(&mut t, &pos_hs.hidden_states_bf16)?;
        t
    };
    let neg_t = match neg_hs {
        Some(ref hs) => {
            let mut t = vae_ctx.alloc_persistent(
                [1, hs.seq_len, cfg.text_num_layers, cfg.text_dim],
                DType::Bf16,
            )?;
            vae_ctx.upload_bf16_into(&mut t, &hs.hidden_states_bf16)?;
            Some(t)
        }
        None => None,
    };

    let img2img_denoise = encoded_cond
        .init_latents
        .as_ref()
        .map(|_| extras.denoise.unwrap_or(KREA2_DEFAULT_IMG2IMG_DENOISE))
        .filter(|&d| d < 1.0);
    let img2img_sigmas = match img2img_denoise {
        Some(d) => {
            let full = pipeline.schedule(&krea_params)?;
            Some(truncate_krea2_sigmas(&full, d))
        }
        None => None,
    };
    let img2img_clean_f32: Option<Vec<f32>> = match (&encoded_cond.init_latents, img2img_denoise) {
        (Some(clean), Some(_)) => Some(clean.to_host_f32(&vae_ctx)?),
        _ => None,
    };

    let num_images = params.num_images.max(1);
    let planned_steps = match img2img_sigmas.as_ref() {
        Some(s) => s.len().saturating_sub(1).max(1),
        None => krea_params.steps.max(1),
    };
    engine.set_planned_denoise_steps(Some(planned_steps));
    let steps_per_img = planned_steps as u64;
    let total_steps_all = steps_per_img * u64::from(num_images);
    let mut images = Vec::with_capacity(num_images as usize);
    let mut peak_vram_bytes = 0u64;

    let cond = Krea2ForwardConditioning {
        mode: extras.control_mode,
        channel_control: encoded_cond.channel_control.as_ref(),
        ref_latents: encoded_cond.ref_latents.as_ref(),
        ref_grid_shapes: encoded_cond.ref_grid_shapes,
        ref_specs: encoded_cond.ref_specs,
        isolate_after_refs: encoded_cond.isolate_after_refs,
        after_refs_zero_timestep: encoded_cond.after_refs_zero_timestep,
        ..Krea2ForwardConditioning::default()
    };

    for img_idx in 0..num_images {
        if cancel_flag.load(Ordering::Acquire) {
            return Ok((Vec::new(), true, peak_vram_bytes));
        }
        let img_seed = params.seed.wrapping_add(u64::from(img_idx));
        let noise_f32 =
            deterministic_gaussian_f32(img_seed ^ 0x4b52_4541_3200_0001, img_tokens * cfg.in_channels);
        let start_f32: Vec<f32> = match (&img2img_clean_f32, img2img_sigmas.as_ref()) {
            (Some(clean), Some(sigmas)) => {
                let t0 = sigmas[0] as f32;
                let one_minus_t0 = 1.0 - t0;
                noise_f32
                    .iter()
                    .zip(clean.iter())
                    .map(|(&n, &c)| t0 * n + one_minus_t0 * c)
                    .collect()
            }
            _ => noise_f32,
        };
        let noise_bf16: Vec<u8> = start_f32
            .iter()
            .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
            .collect();
        let mut init_latents =
            vae_ctx.alloc_persistent([1, img_tokens, cfg.in_channels], DType::Bf16)?;
        vae_ctx.upload_bf16_into(&mut init_latents, &noise_bf16)?;

        let mut last_step_at = Instant::now();
        let mut io_err: Option<std::io::Error> = None;

        let final_latents = if let Some(ref sigmas) = img2img_sigmas {
            denoise_ctx.begin_step();
            let total_img_steps = sigmas.len().saturating_sub(1);
            let fused_pos = {
                let tmp = pipeline
                    .transformer
                    .fuse_text(denoise_ctx, &pos_t, cond.text_row_bias)?;
                persist_krea2_tensor(denoise_ctx, &tmp)?
            };
            let resolved_specs = cond.resolved_ref_specs();
            let rope_pos = {
                let tmp = build_krea2_rope_with_specs(
                    denoise_ctx,
                    &pipeline.transformer.config,
                    pos_t.dim(1)?,
                    grid_h,
                    grid_w,
                    &resolved_specs,
                )?;
                persist_rope(denoise_ctx, &tmp)?
            };
            let (fused_neg, rope_neg) = if let Some(ref neg_in) = neg_t {
                let f_tmp = pipeline
                    .transformer
                    .fuse_text(denoise_ctx, neg_in, cond.neg_text_row_bias)?;
                let f_neg = persist_krea2_tensor(denoise_ctx, &f_tmp)?;
                let r_tmp = build_krea2_rope_with_specs(
                    denoise_ctx,
                    &pipeline.transformer.config,
                    neg_in.dim(1)?,
                    grid_h,
                    grid_w,
                    &resolved_specs,
                )?;
                let r_neg = persist_rope(denoise_ctx, &r_tmp)?;
                (Some(f_neg), Some(r_neg))
            } else {
                (None, None)
            };
            let mut lat = persist_krea2_tensor(denoise_ctx, &init_latents)?;
            let mut v_cond_buf =
                denoise_ctx.alloc_persistent([1, img_tokens, cfg.out_channels], DType::Bf16)?;
            let mut v_uncond_buf = if use_cfg {
                Some(
                    denoise_ctx
                        .alloc_persistent([1, img_tokens, cfg.out_channels], DType::Bf16)?,
                )
            } else {
                None
            };
            for (step_idx, win) in sigmas.windows(2).enumerate() {
                if cancel_flag.load(Ordering::Acquire) {
                    return Ok((Vec::new(), true, peak_vram_bytes));
                }
                let step_cond = Krea2ForwardConditioning {
                    mode: cond.mode,
                    channel_control: cond.channel_control,
                    ref_latents: cond.ref_latents,
                    ref_grid_shapes: cond.ref_grid_shapes.clone(),
                    ref_specs: resolved_specs.clone(),
                    isolate_after_refs: cond.isolate_after_refs,
                    after_refs_zero_timestep: cond.after_refs_zero_timestep,
                    row_bias: cond.row_bias,
                    neg_row_bias: cond.neg_row_bias,
                    text_row_bias: cond.text_row_bias,
                    neg_text_row_bias: cond.neg_text_row_bias,
                    step_idx,
                    total_steps: total_img_steps,
                };
                pipeline.denoise_step(
                    denoise_ctx,
                    &mut lat,
                    &fused_pos,
                    fused_neg.as_ref(),
                    &rope_pos,
                    rope_neg.as_ref(),
                    win[0],
                    win[1],
                    krea_params.guidance,
                    &step_cond,
                    None,
                    &mut v_cond_buf,
                    v_uncond_buf.as_mut(),
                )?;
                let step_ms = last_step_at.elapsed().as_secs_f64() * 1000.0;
                last_step_at = Instant::now();
                let pos = u64::from(img_idx) * steps_per_img + (step_idx as u64) + 1;
                if let Err(err) = send_progress_frame(
                    writer,
                    request_id,
                    "denoising",
                    pos,
                    total_steps_all,
                    step_ms,
                    pos,
                ) {
                    return Err(Error::Io(err));
                }
            }
            lat
        } else {
            let denoise_res = pipeline.denoise(
                denoise_ctx,
                &init_latents,
                &pos_t,
                neg_t.as_ref(),
                &krea_params,
                &cond,
                |step_idx, _total, _sigma| {
                    if io_err.is_some() || cancel_flag.load(Ordering::Acquire) {
                        return;
                    }
                    let step_ms = last_step_at.elapsed().as_secs_f64() * 1000.0;
                    last_step_at = Instant::now();
                    let pos = u64::from(img_idx) * steps_per_img + (step_idx as u64) + 1;
                    if let Err(err) = send_progress_frame(
                        writer,
                        request_id,
                        "denoising",
                        pos,
                        total_steps_all,
                        step_ms,
                        pos,
                    ) {
                        io_err = Some(err);
                        cancel_flag.store(true, Ordering::Release);
                    }
                },
            );
            if let Some(e) = io_err {
                return Err(Error::Io(e));
            }
            if cancel_flag.load(Ordering::Acquire) {
                return Ok((Vec::new(), true, peak_vram_bytes));
            }
            denoise_res?.latents
        };

        if let Some((used, _)) = engine.mem_info() {
            peak_vram_bytes = peak_vram_bytes.max(used);
        }

        if pipeline.vae.is_none() {
            return Err(Error::Config(
                "Krea2Pipeline returned no decoded image (missing AutoencoderKLQwenImage VAE)"
                    .into(),
            ));
        }
        // Emit `"decoding"` before `decode_latents_image` so stage telemetry attributes VAE decode
        // time to `"decoding"` instead of trailing onto the final `"denoising"` step.
        if !cancel_flag.load(Ordering::Acquire) {
            send_progress_frame(
                writer,
                request_id,
                "decoding",
                u64::from(img_idx),
                u64::from(num_images),
                0.0,
                total_steps_all + u64::from(img_idx),
            )?;
        }
        let decode_t0 = Instant::now();
        let free_vram = query_engine_free_vram(&engine);
        let initial_strip = qwen_image_2::QwenImage21Vae::select_row_strip_config_for_free_vram(
            krea_params.width,
            krea_params.height,
            free_vram,
        );
        let run_decode_attempt = |strip: Option<&qwen_image_2::vae::RowStripConfig>| {
            let dec_ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)?;
            pipeline.decode_latents_image(
                &dec_ctx,
                &final_latents,
                krea_params.width,
                krea_params.height,
                strip,
            )
        };
        let decoded = match run_decode_attempt(initial_strip.as_ref()) {
            Ok(d) => d,
            Err(err) if initial_strip.is_none() && is_vram_oom_error(&err) => {
                tracing::warn!(
                    error = %err,
                    width = krea_params.width,
                    height = krea_params.height,
                    "krea-2 untiled VAE decode hit VRAM OOM; releasing ephemera and retrying with row-strip tiling"
                );
                release_engine_ephemera_only(&engine);
                let _ = engine.release_cudnn_scratch();
                let fallback_strip = qwen_image_2::vae::RowStripConfig::default();
                run_decode_attempt(Some(&fallback_strip))?
            }
            Err(err) => return Err(err),
        };
        let out_w = decoded.width;
        let out_h = decoded.height;
        let rgba = decoded.into_rgba8();
        let encoded = encode_rgba_with_format(&rgba, out_w, out_h, extras.output_format)?;
        let decode_ms = decode_t0.elapsed().as_secs_f64() * 1000.0;
        send_progress_frame(
            writer,
            request_id,
            "decoding",
            u64::from(img_idx) + 1,
            u64::from(num_images),
            decode_ms,
            total_steps_all + u64::from(img_idx) + 1,
        )?;
        images.push(GeneratedImage {
            png_bytes: encoded,
            width: out_w,
            height: out_h,
            seed: img_seed,
        });
    }

    Ok((images, false, peak_vram_bytes))
}

/// Build the exact [`WarmRunnerKey`] for Krea 2 (`Krea2Pipeline` + `Krea2Vae`).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn build_krea2_warm_key(
    device: i32,
    _vram_budget_bytes: u64,
    primary_sha256: &str,
    vae_sha256: &str,
    quant_policy: QuantPolicy,
) -> WarmRunnerKey {
    WarmRunnerKey::new(
        ModelFamily::Krea2,
        device,
        primary_sha256,
        vae_sha256,
        quant_policy,
    )
}

/// Resident GPU runner for `ModelFamily::Krea2` cached across warm invokes.
///
/// Field declaration order is safety-critical: `pipeline` (which owns the cached `StepGraph`
/// and persistent staging buffers) MUST drop before `denoise_ctx` (scratch arena) and `engine`.
#[cfg(feature = "cuda")]
pub struct WarmKrea2Runner {
    pipeline: Krea2Pipeline,
    denoise_ctx: StepCtx,
    dit_lane: strassen::QuantLane,
    active_adapters: Vec<WarmAdapterKey>,
    engine: Arc<Engine>,
}

#[cfg(not(feature = "cuda"))]
pub struct WarmKrea2Runner {
    _unused: (),
}

impl Runner for WarmKrea2Runner {
    fn engines(&self) -> Vec<Arc<Engine>> {
        #[cfg(feature = "cuda")]
        {
            vec![Arc::clone(&self.engine)]
        }
        #[cfg(not(feature = "cuda"))]
        {
            Vec::new()
        }
    }

    fn supports_host_ram_demotion(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            self.engines().iter().any(|e| e.use_vmm_streaming())
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    fn set_loras(&mut self, set: Option<Arc<LoraSet>>) -> Result<()> {
        #[cfg(feature = "cuda")]
        {
            self.denoise_ctx
                .set_loras(set.unwrap_or_else(LoraSet::empty_arc));
            self.pipeline.clear_graph_cache();
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = set;
        }
        Ok(())
    }

    fn release_scratch(&mut self) {
        #[cfg(feature = "cuda")]
        {
            let _ = self.engine.sync_compute();
            self.pipeline.clear_graph_cache();
            self.engine.release_ephemeral_buffers();
        }
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn into_any(self: Box<Self>) -> Box<dyn Any + Send> {
        self
    }
}

/// Strict serde wire schema for `krea2` (`#[serde(deny_unknown_fields)]`, `cr-362`).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct Krea2WireRequest {
    #[serde(default)]
    prompt: Option<Value>,
    #[serde(default)]
    instructions: Option<Value>,
    #[serde(default)]
    negative_prompt: Option<Value>,
    #[serde(default)]
    aspect_ratio: Option<Value>,
    #[serde(default)]
    megapixels: Option<Value>,
    #[serde(default)]
    width: Option<Value>,
    #[serde(default)]
    height: Option<Value>,
    #[serde(default)]
    seed: Option<Value>,
    #[serde(default)]
    steps: Option<Value>,
    #[serde(default)]
    num_inference_steps: Option<Value>,
    #[serde(default)]
    guidance: Option<Value>,
    #[serde(default)]
    guidance_scale: Option<Value>,
    #[serde(default)]
    turbo: Option<Value>,
    #[serde(default)]
    num_images: Option<Value>,
    #[serde(default)]
    batch_size: Option<Value>,
    #[serde(default)]
    image: Option<Value>,
    #[serde(default)]
    init_image: Option<Value>,
    #[serde(default)]
    denoise: Option<Value>,
    #[serde(default)]
    control: Option<Value>,
    #[serde(default)]
    control_mode: Option<Value>,
    #[serde(default)]
    mode: Option<Value>,
    #[serde(default)]
    control_image: Option<Value>,
    #[serde(default)]
    mask: Option<Value>,
    #[serde(default)]
    mask_image: Option<Value>,
    #[serde(default)]
    inpaint_mask: Option<Value>,
    #[serde(default)]
    reference_images: Option<Value>,
    #[serde(default)]
    references: Option<Value>,
    #[serde(default)]
    pictures: Option<Value>,
    #[serde(default)]
    output_format: Option<Value>,
    #[serde(default)]
    profile: Option<Value>,
    #[serde(default)]
    attention_backend: Option<Value>,
    #[serde(default)]
    attention_kernel: Option<Value>,
}

fn check_krea2_retired_fields(payload: &Value) -> std::result::Result<(), String> {
    if payload
        .as_object()
        .is_some_and(|o| o.contains_key("keep_unchanged"))
    {
        return Err(
            "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference."
                .to_owned(),
        );
    }
    Ok(())
}

/// Strongly-typed `krea2` request parsed and validated by [`Krea2App`].
#[derive(Debug, Clone)]
pub struct Krea2AppRequest {
    pub params: GenerationParams,
    pub extras: Krea2RequestExtras,
}

impl<'de> Deserialize<'de> for Krea2AppRequest {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = Value::deserialize(deserializer)?;
        let normalized = if raw.is_null() { json!({}) } else { raw };
        let sanitized = strip_unconsumed_host_fields(
            &normalized,
            &["profile", "attention_backend", "attention_kernel"],
        );
        check_krea2_retired_fields(&sanitized).map_err(serde::de::Error::custom)?;
        let _wire: Krea2WireRequest = serde_json::from_value(sanitized.clone())
            .map_err(serde::de::Error::custom)?;
        let extras =
            Krea2RequestExtras::from_payload(&sanitized, "generate", &StagedInputs::empty())
                .map_err(serde::de::Error::custom)?;
        let params =
            parse_generation_params(&sanitized, "generate", ModelFamily::Krea2, "krea-2")
                .map_err(serde::de::Error::custom)?;
        Ok(Self { params, extras })
    }
}

/// `ModelApp` implementation for `krea2` (`cr-362`).
pub struct Krea2App;

const KREA2_COMMON_FIELDS: &[&str] = &[
    "prompt",
    "instructions",
    "negative_prompt",
    "aspect_ratio",
    "megapixels",
    "width",
    "height",
    "seed",
    "steps",
    "num_inference_steps",
    "guidance",
    "guidance_scale",
    "turbo",
    "num_images",
    "batch_size",
    "image",
    "init_image",
    "denoise",
    "control",
    "control_mode",
    "mode",
    "control_image",
    "mask",
    "mask_image",
    "inpaint_mask",
    "reference_images",
    "references",
    "pictures",
    "output_format",
    "profile",
    "attention_backend",
    "attention_kernel",
];

const KREA2_ENTRYPOINTS: &[EntrypointSchema] = &[
    EntrypointSchema {
        name: "generate",
        aliases: &[""],
        fields: KREA2_COMMON_FIELDS,
    },
    EntrypointSchema {
        name: "generate_turbo",
        aliases: &[],
        fields: KREA2_COMMON_FIELDS,
    },
    EntrypointSchema {
        name: "image",
        aliases: &[],
        fields: KREA2_COMMON_FIELDS,
    },
];

impl ModelApp for Krea2App {
    const FAMILY: &'static str = "krea2";
    type Request = Krea2AppRequest;
    type Runner = WarmKrea2Runner;

    fn info() -> AppInfo {
        AppInfo {
            family: Self::FAMILY,
            entrypoints: KREA2_ENTRYPOINTS,
            supports_host_ram_demotion: true,
            parallel_degrees: &[1],
            latent_space: None,
        }
    }

    fn parse_request(
        entrypoint: &str,
        payload: &Value,
        staged: &StagedInputs,
        meta: &PrepareMeta<'_>,
    ) -> std::result::Result<(Self::Request, Vec<Value>, Option<LlmHiddenStateQuery>), String> {
        let normalized = if payload.is_null() {
            json!({})
        } else {
            payload.clone()
        };
        check_krea2_retired_fields(&normalized)?;
        let _wire: Krea2WireRequest = serde_json::from_value(normalized.clone())
            .map_err(|e| format!("invalid krea2 request: {e}"))?;
        let mut extras = Krea2RequestExtras::from_payload(&normalized, entrypoint, staged)?;
        let mut params = parse_generation_params(
            &normalized,
            entrypoint,
            ModelFamily::Krea2,
            meta.variant_name,
        )?;
        if matches!(meta.output_schema, Some(OutputSchema::Single(_))) && params.num_images > 1 {
            return Err(format!(
                "entrypoint {:?} declares a single-image output schema and cannot return num_images={}",
                entrypoint, params.num_images
            ));
        }
        let mut adjustments = params.adjustments.clone();
        if krea2_edit_adapter_armed(&extras) {
            if let Some(mp) = extras.megapixels
                && mp > KREA2_EDIT_MAX_MEGAPIXELS
            {
                extras.megapixels = Some(KREA2_EDIT_MAX_MEGAPIXELS);
            }
            if let Some((capped_w, capped_h)) =
                clamp_krea2_edit_output_size(params.width, params.height)?
            {
                let req_w = params.width;
                let req_h = params.height;
                let msg = format!(
                    "Krea 2 Identity Edit caps output resolution at 2 MP; clamped {req_w}x{req_h} to {capped_w}x{capped_h}"
                );
                tracing::warn!(
                    requested_width = req_w,
                    requested_height = req_h,
                    applied_width = capped_w,
                    applied_height = capped_h,
                    "{msg}"
                );
                adjustments.push(json!({
                    "field": "size",
                    "kind": "adjusted",
                    "requested": format!("{req_w}x{req_h}"),
                    "applied": format!("{capped_w}x{capped_h}"),
                    "reason": msg,
                }));
                params.width = capped_w;
                params.height = capped_h;
            }
        }
        let pre_encode_query = if extras.reference_images.is_empty()
            && extras.control_image.is_none()
            && extras.init_image.is_none()
        {
            Some(LlmHiddenStateQuery::krea2_qwen3_vl_with_pictures(
                &params.prompt,
                Vec::new(),
                false,
                None,
            ))
        } else {
            None
        };
        Ok((
            Krea2AppRequest { params, extras },
            adjustments,
            pre_encode_query,
        ))
    }

    fn resolve_inputs(
        req: &mut Self::Request,
        staged: &StagedInputs,
    ) -> std::result::Result<(), StagedInputError> {
        req.extras.resolve_inputs(staged)
    }

    fn denoise_geometry(req: &Self::Request) -> Option<DenoiseGeometry> {
        Some(
            DenoiseGeometry::image(req.params.width, req.params.height)
                .with_text_tokens(strassen_components::budgets::DEFAULT_TEXT_TOKEN_BUDGET)
                .with_reference_tokens(crate::server::estimate_reference_tokens(
                    req.params.width,
                    req.params.height,
                    req.extras.reference_images.len() as u32,
                )),
        )
    }

    fn summary_features(req: &Self::Request, meta: &PrepareMeta<'_>) -> BTreeMap<String, Value> {
        let mut features = BTreeMap::new();
        features.insert("width".into(), Value::from(req.params.width));
        features.insert("height".into(), Value::from(req.params.height));
        features.insert("steps".into(), Value::from(req.params.steps));
        features.insert(
            "guidance_scale".into(),
            Value::from(req.params.guidance_scale),
        );
        features.insert("seed".into(), Value::from(req.params.seed));
        features.insert("num_images".into(), Value::from(req.params.num_images));
        features.insert("turbo".into(), Value::from(req.params.turbo));
        features.insert("block_count".into(), Value::from(meta.block_count));
        if let Some(ref ar) = req.params.aspect_ratio {
            features.insert("aspect_ratio".into(), Value::from(ar.as_str()));
        }
        if let Some(ref mode) = meta.residency_mode {
            features.insert("residency_mode".into(), mode.clone());
        }
        features.insert(
            "output_format".into(),
            Value::from(req.extras.output_format.as_str()),
        );
        features.insert(
            "reference_count".into(),
            Value::from(req.extras.reference_images.len()),
        );
        if req.extras.has_edit_target {
            features.insert("edit_preserve".into(), Value::from(true));
        }
        features
    }

    fn key(bind: &AppBinding<'_>, req: &Self::Request, ctx: &LoadCtx<'_>) -> WarmRunnerKey {
        let (active_dit, active_vae) = bind.select_dit_and_vae(req.params.turbo);
        let vae_source = active_vae.unwrap_or_else(|| Arc::clone(&active_dit));
        build_krea2_warm_key(
            ctx.device,
            ctx.vram_budget_bytes,
            &active_dit.id().sha256,
            &vae_source.id().sha256,
            QuantPolicy::auto(),
        )
    }

    fn load(bind: &AppBinding<'_>, key: &WarmRunnerKey, ctx: &LoadCtx<'_>) -> Result<Self::Runner> {
        #[cfg(feature = "cuda")]
        {
            let active_dit = bind
                .find_checkpoint_by_sha(&key.primary_sha256)
                .unwrap_or_else(|| Arc::clone(&bind.primary_checkpoint));
            let vae_source = bind
                .find_checkpoint_by_sha(&key.vae_sha256)
                .filter(|ck| ck.header().component("vae").is_some())
                .or_else(|| {
                    active_dit
                        .header()
                        .component("vae")
                        .is_some()
                        .then(|| Arc::clone(&active_dit))
                })
                .or_else(|| {
                    bind.vae_checkpoint
                        .as_ref()
                        .filter(|ck| ck.header().component("vae").is_some())
                        .cloned()
                })
                .ok_or_else(|| {
                    Error::Config(
                        "Krea 2 checkpoint is missing required `vae` component and no companion VAE binding was provided in Load.models"
                            .into(),
                    )
                })?;

            let dit_comp = active_dit
                .component("transformer")
                .map_err(|e| Error::Weights(e.to_string()))?;
            let dit_cfg = Krea2Config::from_component(dit_comp)
                .map_err(|e| Error::Config(e.to_string()))?;
            let vae_comp = vae_source
                .component("vae")
                .map_err(|e| Error::Weights(e.to_string()))?;
            let vae_cfg = QwenImage21VaeConfig::from_component(vae_comp)
                .unwrap_or_else(|_| krea2_vae_config());

            let engine = Engine::cuda(
                EngineConfig::new()
                    .with_device(ctx.device)
                    .with_sidecar_path(ctx.sidecar_path)
                    .with_optional_vram_budget_bytes(ctx.vram_cap_bytes),
            )?;
            let dit_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                Arc::clone(&active_dit),
                "transformer",
                QuantPolicy::auto(),
            )?
            .with_vram_budget(engine.vram_budget_bytes(), 512 * 1024 * 1024);
            let transformer = Krea2Transformer2DModel::load(&dit_cfg, &dit_loader)?;
            let dit_lane = dit_loader.dominant_lane();

            let vae_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                vae_source,
                "vae",
                QuantPolicy::force_bf16(),
            )?;
            let vae = Krea2Vae::load(vae_cfg, &vae_loader)
                .map_err(|e| Error::Weights(format!("Krea 2 VAE load failed: {e}")))?;

            let pipeline = Krea2Pipeline::new(transformer, Some(vae));
            let init_attn_policy = crate::resolve_image_attention_policy_for_lane(
                InferenceProfile::Quality,
                None,
                engine.arch(),
                dit_lane,
            )?;
            let denoise_ctx = StepCtx::with_engine(Arc::clone(&engine), 256 * 1024 * 1024)?
                .with_quant_policy(QuantPolicy::auto())
                .with_attn_policy(init_attn_policy)
                .with_loras(LoraSet::empty_arc());
            Ok(WarmKrea2Runner {
                pipeline,
                denoise_ctx,
                dit_lane,
                active_adapters: Vec::new(),
                engine,
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (bind, key, ctx);
            Err(Error::Unsupported(
                "Krea 2 requires a CUDA build (`cozy-runtime --features cuda`)".into(),
            ))
        }
    }

    fn run(
        runner: &mut Self::Runner,
        req: Self::Request,
        ctx: &mut RunCtx<'_>,
    ) -> Result<AppOutputs> {
        #[cfg(feature = "cuda")]
        {
            let bind = ctx.binding();
            let (active_dit, _) = bind.select_dit_and_vae(req.params.turbo);
            let adapter_slots =
                extract_krea2_adapter_slots(&active_dit, bind.active_slots(), &req.extras);
            let requested_adapters = krea2_adapter_keys(&adapter_slots);
            if runner.active_adapters != requested_adapters {
                let dim = runner.pipeline.transformer.config.dim;
                let (lora_set, img_in_override) =
                    load_krea2_adapters(&runner.engine, dim, &adapter_slots)?;
                runner.denoise_ctx.set_loras(lora_set);
                runner
                    .pipeline
                    .transformer
                    .set_img_in_override(img_in_override)?;
                runner.pipeline.clear_graph_cache();
                runner.active_adapters = requested_adapters;
            }

            let cancel_flag = ctx.cancel_token();
            // Rebind the per-request cancellation token while preserving the exact same
            // `ScratchArena` (`arena_id` + scratch VA) so cached `StepGraph`s replay on Step 0!
            runner.denoise_ctx.set_cancel(Arc::clone(&cancel_flag));

            let llm_cfg = ctx
                .llm_cfg()
                .ok_or_else(|| Error::Config("Krea 2 RunCtx missing llm_cfg".into()))?
                .clone();
            let llm_cache = ctx.llm_cache();
            let _incoming_engine_guard = llm_cache
                .map(|cache| cache.register_incoming_engine_scoped(Arc::clone(&runner.engine)));

            let request_id = ctx.request_id().to_owned();
            let (images, cancelled, peak_vram_bytes) = execute_krea2_with_ctx(
                &request_id,
                Arc::clone(&runner.engine),
                &mut runner.pipeline,
                runner.dit_lane,
                Some(&mut runner.denoise_ctx),
                &req.params,
                &req.extras,
                &llm_cfg,
                llm_cache,
                cancel_flag,
                ctx.writer_mut(),
            )?;
            if cancelled {
                return Ok(AppOutputs::Cancelled { peak_vram_bytes });
            }
            let (out_w, out_h) = images
                .first()
                .map_or((req.params.width, req.params.height), |img| {
                    (img.width, img.height)
                });
            let references = crate::media_io::bound_references(&req.extras.reference_images, req.extras.has_edit_target)?;
            Ok(AppOutputs::GeneratedImages {
                images,
                format: req.extras.output_format,
                prompt: req.params.prompt,
                width: out_w,
                height: out_h,
                steps: req.params.steps,
                guidance_scale: req.params.guidance_scale,
                seed: req.params.seed,
                references,
                peak_vram_bytes,
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (runner, req, ctx);
            Err(Error::Unsupported(
                "Krea 2 requires a CUDA build (`cozy-runtime --features cuda`)".into(),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use strassen::engine::Engine;
    use strassen::SmArch;

    use super::*;

    #[test]
    fn krea2_request_validation_and_missing_conditioning_refusal() {
        let extras = Krea2RequestExtras::from_payload(
            &json!({"control_mode": "depth", "output_format": "webp"}),
            "generate",
            &StagedInputs::empty(),
        )
        .unwrap();
        assert_eq!(
            extras.control_mode,
            Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Depth)
        );
        assert_eq!(extras.output_format, ImageFormat::Webp);

        assert!(
            Krea2RequestExtras::from_payload(
                &json!({"control_mode": "unknown"}),
                "generate",
                &StagedInputs::empty()
            )
            .is_err()
        );

        // Refuses silent fallback when no cozy-llama socket or precomputed file is set.
        assert!(
            prepare_krea2_conditioning_cached(
                "missing llm",
                64,
                &LlmClientConfig::default(),
                None,
                None,
            )
            .is_err()
        );
    }

    #[test]
    fn krea2_validate_control_inputs_refuses_invalid_combinations() {
        // Missing required control_image / reference_images must fail loudly (never silently drop).
        for adapter in [
            Krea2BuiltinAdapter::Depth,
            Krea2BuiltinAdapter::Pose,
            Krea2BuiltinAdapter::Lineart,
            Krea2BuiltinAdapter::Inpaint,
            Krea2BuiltinAdapter::Edit,
        ] {
            let missing = Krea2RequestExtras {
                control_mode: Krea2ControlMode::Builtin(adapter),
                ..Krea2RequestExtras::default()
            };
            assert!(
                validate_krea2_control_inputs(&missing).is_err(),
                "mode {:?} without control/reference image must fail loudly",
                adapter
            );
        }

        // control_image on Base mode and mask_image on non-Inpaint mode must fail loudly.
        let dummy_src = ImageInputSource::Staged(PathBuf::from("dummy.png"));
        assert!(
            validate_krea2_control_inputs(&Krea2RequestExtras {
                control_mode: Krea2ControlMode::Base,
                control_image: Some(dummy_src.clone()),
                ..Krea2RequestExtras::default()
            })
            .is_err()
        );
        assert!(
            validate_krea2_control_inputs(&Krea2RequestExtras {
                control_mode: Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Depth),
                control_image: Some(dummy_src.clone()),
                mask_image: Some(dummy_src.clone()),
                ..Krea2RequestExtras::default()
            })
            .is_err()
        );
        // Exceeding `KREA2_EDIT_MAX_PICTURES` (2) must fail loudly instead of silently truncating.
        assert!(
            validate_krea2_control_inputs(&Krea2RequestExtras {
                control_mode: Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Edit),
                reference_images: vec![dummy_src.clone(), dummy_src.clone(), dummy_src.clone()],
                ..Krea2RequestExtras::default()
            })
            .is_err()
        );
        assert!(
            validate_krea2_control_inputs(&Krea2RequestExtras {
                control_mode: Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Edit),
                control_image: Some(dummy_src.clone()),
                reference_images: vec![dummy_src.clone(), dummy_src],
                ..Krea2RequestExtras::default()
            })
            .is_err()
        );
    }

    #[test]
    fn krea2_schema_parsing_auto_edit_mentions_cap_and_img2img_validation() {
        // 1. Prompt with single image reference auto-selects Edit and preserves key.
        let mut inputs = StagedInputs::empty();
        inputs.insert("in0", PathBuf::from("/tmp/portrait.png"));
        inputs.insert("in1", PathBuf::from("/tmp/bg.png"));
        let edit_single = Krea2RequestExtras::from_payload(
            &json!({
                "prompt": {
                    "text": "make <alice.1> smile in rain",
                    "references": [
                        {"key": "alice.1", "type": "image", "file": "in0"}
                    ]
                }
            }),
            "generate_turbo",
            &inputs,
        )
        .unwrap();
        assert_eq!(
            edit_single.control_mode,
            Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Edit)
        );
        assert_eq!(edit_single.reference_images.len(), 1);
        assert_eq!(edit_single.reference_keys, vec!["alice.1"]);

        // 2. Multi-ref edit payload selects Builtin Edit adapter.
        let edit_multi = Krea2RequestExtras::from_payload(
            &json!({
                "instructions": {
                    "text": "place image 1 inside image 2",
                    "references": [
                        {"key": "subject", "type": "image", "file": "in0"},
                        {"key": "scene.2", "type": "image", "file": "in1"}
                    ]
                }
            }),
            "image",
            &inputs,
        )
        .unwrap();
        assert_eq!(
            edit_multi.control_mode,
            Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Edit)
        );
        assert_eq!(edit_multi.reference_keys, vec!["subject", "scene.2"]);

        // 3. `control: [{image, kind, strength}]` skips strength 0 and selects first active entry.
        let ctrl = Krea2RequestExtras::from_payload(
            &json!({
                "control": [
                    {"image": {"file": "in0"}, "kind": "pose", "strength": 0.0},
                    {"image": {"file": "in1"}, "kind": "depth", "strength": 0.85}
                ],
                "image": {"file": "in0"},
                "denoise": 0.6
            }),
            "generate",
            &inputs,
        )
        .unwrap();
        assert_eq!(
            ctrl.control_mode,
            Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Depth)
        );
        assert!((ctrl.control_strength - 0.85).abs() < 1e-6);
        assert!(ctrl.control_image.is_some());
        assert!(ctrl.init_image.is_some());
        assert_eq!(ctrl.denoise, Some(0.6));
        assert!(validate_krea2_control_inputs(&ctrl).is_ok());

        // 4. `Base` + `image` + `denoise` routes to `init_image` and passes validation!
        let img2img = Krea2RequestExtras::from_payload(
            &json!({
                "image": {"file": "in0"},
                "denoise": 0.75
            }),
            "generate_turbo",
            &inputs,
        )
        .unwrap();
        assert_eq!(img2img.control_mode, Krea2ControlMode::Base);
        assert!(img2img.control_image.is_none());
        assert!(img2img.init_image.is_some());
        assert_eq!(img2img.denoise, Some(0.75));
        assert!(validate_krea2_control_inputs(&img2img).is_ok());

        // 5. 1 MP reference cap preserves aspect ratio on 16px grid and caps 4K refs <= 1024*1024.
        let (w4k, h4k) = cap_krea2_reference_dimensions(3840, 2160, 16);
        assert!(u64::from(w4k) * u64::from(h4k) <= KREA2_MAX_REF_PIXELS);
        assert_eq!(w4k % 16, 0);
        assert_eq!(h4k % 16, 0);
        assert!(w4k > h4k);
        let (w_small, h_small) = cap_krea2_reference_dimensions(512, 768, 16);
        assert_eq!((w_small, h_small), (512, 768));

        // 6. Truncate sigmas for img2img.
        let truncated = truncate_krea2_sigmas(&[1.0, 0.8, 0.6, 0.4, 0.2, 0.0], 0.65);
        assert_eq!(truncated, vec![0.65, 0.6, 0.4, 0.2, 0.0]);
    }

    #[test]
    fn krea2_extract_adapter_slots_selects_active_edit_control_and_caller_lora() {
        use tensorfs::format::{
            Body, ClassRef, Component, Config, Dtype as TfsDtype, Header, Location,
            Tensor as TfsTensor,
        };
        use tensorfs::store::Store;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();

        let make_ck = |tensors: Vec<(&str, Vec<u64>, Vec<u8>)>| -> Arc<Checkpoint> {
            let mut blobs = Vec::new();
            let mut entries = Vec::new();
            for (idx, (key, shape, bytes)) in tensors.into_iter().enumerate() {
                let len = bytes.len() as u64;
                let obj = store.put_bytes(&bytes).unwrap();
                blobs.push(obj);
                entries.push(TfsTensor {
                    key: key.to_owned(),
                    dtype: TfsDtype::F32,
                    shape,
                    body: Body::Data(Location {
                        chunk: idx as u64,
                        offset: 0,
                        length: len,
                    }),
                });
            }
            let header = Header::new(
                blobs,
                None,
                vec![Component {
                    name: "transformer".into(),
                    class: ClassRef::new("krea_2", "1", "Krea2Adapter"),
                    config: Config::new(),
                    tensors: entries,
                    assets: BTreeMap::new(),
                    config_file: None,
                }],
                BTreeMap::new(),
            )
            .unwrap();
            let hdr_ref = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
            Arc::new(store.checkpoint(&hdr_ref).unwrap())
        };

        let f32_bytes = |n: usize, v: f32| -> Vec<u8> {
            vec![v; n]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect()
        };

        let primary = make_ck(vec![("img_in.weight", vec![4, 4], f32_bytes(16, 0.1))]);
        let edit_ck = make_ck(vec![
            (
                "transformer_blocks.0.attn.to_q.lora_A.weight",
                vec![2, 4],
                f32_bytes(8, 0.25),
            ),
            (
                "transformer_blocks.0.attn.to_q.lora_B.weight",
                vec![4, 2],
                f32_bytes(8, 0.5),
            ),
        ]);
        let depth_ck = make_ck(vec![
            ("img_in.modules_to_save.weight", vec![4, 8], f32_bytes(32, 0.1)),
            ("img_in.modules_to_save.bias", vec![4], f32_bytes(4, 0.0)),
        ]);
        let pose_ck = make_ck(vec![
            (
                "transformer_blocks.0.attn.to_k.lora_A.weight",
                vec![2, 4],
                f32_bytes(8, 0.2),
            ),
            (
                "transformer_blocks.0.attn.to_k.lora_B.weight",
                vec![4, 2],
                f32_bytes(8, 0.3),
            ),
        ]);
        let caller_ck = make_ck(vec![
            (
                "transformer_blocks.0.ff.gate.lora_A.weight",
                vec![2, 4],
                f32_bytes(8, 0.4),
            ),
            (
                "transformer_blocks.0.ff.gate.lora_B.weight",
                vec![4, 2],
                f32_bytes(8, 0.6),
            ),
        ]);

        let all_slots: Vec<(&str, &Arc<Checkpoint>)> = vec![
            ("generate.models.edit", &edit_ck),
            ("generate.models.depth", &depth_ck),
            ("generate.models.pose", &pose_ck),
            ("custom_style", &caller_ck),
        ];

        // Base request: only caller LoRA is selected; built-in edit/depth/pose stay dormant.
        let base_slots =
            extract_krea2_adapter_slots(&primary, all_slots.clone(), &Krea2RequestExtras::default());
        assert_eq!(base_slots.len(), 1);
        assert_eq!(base_slots[0].slot_name, "custom_style");
        assert_eq!(base_slots[0].kind, Krea2AdapterKind::CallerLora);

        // Edit + Depth request: selects edit, depth (with strength 0.8), and caller LoRA, not pose!
        let active_extras = Krea2RequestExtras {
            control_mode: Krea2ControlMode::Builtin(Krea2BuiltinAdapter::Depth),
            control_image: Some(ImageInputSource::Staged(PathBuf::from("d.png"))),
            control_strength: 0.8,
            reference_images: vec![ImageInputSource::Staged(PathBuf::from("r.png"))],
            ..Krea2RequestExtras::default()
        };
        let active_slots = extract_krea2_adapter_slots(&primary, all_slots, &active_extras);
        let names: Vec<&str> = active_slots.iter().map(|s| s.slot_name.as_str()).collect();
        assert_eq!(
            names,
            vec!["custom_style", "generate.models.depth", "generate.models.edit"]
        );
        let depth_slot = active_slots
            .iter()
            .find(|s| s.kind == Krea2AdapterKind::Builtin(Krea2BuiltinAdapter::Depth))
            .unwrap();
        assert!((depth_slot.strength - 0.8).abs() < 1e-6);
        assert_eq!(krea2_adapter_keys(&active_slots).len(), 3);

        // Verify loading PEFT LoRAs + `img_in.modules_to_save` override end-to-end on CPU!
        let engine = Engine::cpu(SmArch::Sm120);
        let (lora_set, img_in_ov) = load_krea2_adapters(&engine, 4, &active_slots).unwrap();
        assert_eq!(lora_set.adapters().len(), 2); // custom_style + edit
        let ov = img_in_ov.expect("depth img_in.modules_to_save override loaded");
        assert_eq!(ov.adapter, Krea2BuiltinAdapter::Depth);
        assert_eq!(ov.control_in_channels, 8);

        // Also verify prefixed `transformer.img_in.modules_to_save.*` keys load cleanly.
        let prefixed_depth_ck = make_ck(vec![
            (
                "transformer.img_in.modules_to_save.weight",
                vec![4, 8],
                f32_bytes(32, 0.1),
            ),
            (
                "transformer.img_in.modules_to_save.bias",
                vec![4],
                f32_bytes(4, 0.0),
            ),
        ]);
        let prefixed_slots = extract_krea2_adapter_slots(
            &primary,
            vec![("generate.models.depth", &prefixed_depth_ck)],
            &active_extras,
        );
        let (_, prefixed_ov) = load_krea2_adapters(&engine, 4, &prefixed_slots).unwrap();
        let prefixed_ov = prefixed_ov.expect("prefixed transformer.img_in.modules_to_save loaded");
        assert_eq!(prefixed_ov.adapter, Krea2BuiltinAdapter::Depth);
        assert_eq!(prefixed_ov.control_in_channels, 8);
    }

    #[test]
    fn fit_krea2_edit_image_matches_python_fitted_protocol() {
        // 1. Within 8% of output aspect ratio (1040x1000 into 1024x1024) -> cover-crop to (1024, 1024), origin (0, 0).
        let sq_rgb = vec![120u8; 1040 * 1000 * 3];
        let (nw, nh, out, origin) =
            fit_krea2_edit_image(&sq_rgb, 1040, 1000, 1024, 1024, 16).unwrap();
        assert_eq!((nw, nh), (1024, 1024));
        assert_eq!(out.len(), 1024 * 1024 * 3);
        assert_eq!(origin, (0.0, 0.0));

        // 2. Portrait 3:4 (750x1000 into 1024x1024) -> fits inside at (768, 1024), centered origin (0.0, 8.0).
        let port_rgb = vec![90u8; 750 * 1000 * 3];
        let (nw, nh, out, origin) =
            fit_krea2_edit_image(&port_rgb, 750, 1000, 1024, 1024, 16).unwrap();
        assert_eq!((nw, nh), (768, 1024));
        assert_eq!(out.len(), 768 * 1024 * 3);
        assert_eq!(origin, (0.0, 8.0));

        // 3. Odd-patch portrait (500x900 into 1024x1024) -> 560x1024 (35 patches wide), fractional origin_col = 14.5!
        let odd_rgb = vec![64u8; 500 * 900 * 3];
        let (nw, nh, _, origin) =
            fit_krea2_edit_image(&odd_rgb, 500, 900, 1024, 1024, 16).unwrap();
        assert_eq!((nw, nh), (560, 1024));
        assert_eq!(origin, (0.0, 14.5));

        // 4. Landscape 16:9 (1600x900 into 1024x1024) -> fits inside at (1024, 576), centered origin (14.0, 0.0).
        let wide_rgb = vec![200u8; 1600 * 900 * 3];
        let (nw, nh, _, origin) =
            fit_krea2_edit_image(&wide_rgb, 1600, 900, 1024, 1024, 16).unwrap();
        assert_eq!((nw, nh), (1024, 576));
        assert_eq!(origin, (14.0, 0.0));
    }

    #[test]
    fn build_krea2_edit_ref_specs_matches_identity_edit_placement() {
        // 1 ref without control map -> aligned at origin, before_target=true, frame=1, boost=2.0.
        let one_aligned = build_krea2_edit_ref_specs(&[((64, 48), (0.0, 8.0))], 64, false);
        assert_eq!(
            one_aligned,
            vec![Krea2RefSpec::before(64, 48, 1.0, 0.0, 8.0, 2.0)]
        );

        // 1 ref WITH control map (`free_layout = true`) -> placed beside canvas at origin_col = 64.0, boost=2.0.
        let one_free = build_krea2_edit_ref_specs(&[((64, 48), (0.0, 8.0))], 64, true);
        assert_eq!(
            one_free,
            vec![Krea2RefSpec::before(64, 48, 1.0, 0.0, 64.0, 2.0)]
        );

        // 2 refs -> ref 0 (scene) pinned at frame=1, boost=1.0; ref 1 (person) beside at frame=2, origin_col=64.0, boost=2.0.
        let two = build_krea2_edit_ref_specs(
            &[((64, 64), (0.0, 0.0)), ((64, 48), (0.0, 8.0))],
            64,
            false,
        );
        assert_eq!(
            two,
            vec![
                Krea2RefSpec::before(64, 64, 1.0, 0.0, 0.0, 1.0),
                Krea2RefSpec::before(64, 48, 2.0, 0.0, 64.0, 2.0),
            ]
        );
    }

    #[test]
    fn krea2_megapixels_size_resolution_matches_python_sizes() {
        assert_eq!(resolve_krea2_size(1, 1, 1.0).unwrap(), (1024, 1024));
        assert_eq!(resolve_krea2_size(1, 1, 2.0).unwrap(), (1456, 1456));
        // Owner decision (2026-12-18): Krea 2 Raw & Turbo default to 4 MP (2048×2048 at 1:1).
        assert_eq!(
            resolve_krea2_size(1, 1, KREA2_RAW_DEFAULT_MEGAPIXELS).unwrap(),
            (2048, 2048)
        );
        assert_eq!(
            resolve_krea2_size(1, 1, KREA2_TURBO_DEFAULT_MEGAPIXELS).unwrap(),
            (2048, 2048)
        );
        assert_eq!(resolve_krea2_size(1, 1, 4.0).unwrap(), (2048, 2048));
        let (w16, h16) = resolve_krea2_size(16, 9, 4.0).unwrap();
        assert!(w16 > h16);
        assert_eq!(w16 % krea_2::KREA2_PIXEL_STRIDE, 0);
        assert_eq!(h16 % krea_2::KREA2_PIXEL_STRIDE, 0);
        assert!(u64::from(w16) * u64::from(h16) <= 4 * 1024 * 1024);
    }

    #[test]
    fn krea2_honors_profile_and_attention_backend_pin() {
        let extras = Krea2RequestExtras::from_payload(
            &serde_json::json!({
                "prompt": "editorial portrait",
                "profile": "fast",
                "attention_backend": "int8-mma"
            }),
            "generate",
            &StagedInputs::empty(),
        )
        .unwrap();
        assert_eq!(extras.profile, InferenceProfile::Fast);
        assert_eq!(extras.attention_backend, Some(AttentionBackend::Int8Mma));
        let pol = extras.resolve_attention_policy(strassen::SmArch::Sm120).unwrap();
        assert_eq!(pol.backend, AttentionBackend::Int8Mma);
        let def_extras = Krea2RequestExtras::from_payload(
            &serde_json::json!({"prompt": "editorial portrait"}),
            "generate",
            &StagedInputs::empty(),
        )
        .unwrap();
        assert_eq!(def_extras.profile, InferenceProfile::Quality);
        let q_int8 = def_extras
            .resolve_attention_policy_for_lane(
                strassen::SmArch::Sm120,
                strassen::QuantLane::Int8ConvRot,
            )
            .unwrap();
        assert_eq!(q_int8.backend, AttentionBackend::Int8Mma);
        assert_eq!(q_int8.outlier_layers, vec![0]);
        let q_bf16 = def_extras
            .resolve_attention_policy_for_lane(strassen::SmArch::Sm120, strassen::QuantLane::Bf16)
            .unwrap();
        assert_eq!(q_bf16.backend, AttentionBackend::Auto);
        let q_h100 = def_extras
            .resolve_attention_policy_for_lane(
                strassen::SmArch::Sm90,
                strassen::QuantLane::Int8ConvRot,
            )
            .unwrap();
        assert_eq!(q_h100.backend, AttentionBackend::Auto);
        assert!(
            Krea2RequestExtras::from_payload(
                &serde_json::json!({"prompt": "x", "attention_backend": "flash-attn3-fp8"}),
                "generate",
                &StagedInputs::empty(),
            )
            .is_err()
        );
    }
}
