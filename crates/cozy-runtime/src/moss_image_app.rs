//! Real prompt-conditioned `moss-image` handler (`xs-238` Tier 2).
//!
//! Wires `cozy-runtime`'s `ModelFamily::MossImage` execution to:
//! - Live `cozy-llama` IPC Qwen3.5-9B `FinalNorm` hidden-state extraction (chat template
//!   `<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n`, `max_length = 4096`)
//!   via [`crate::llm_client`] or precomputed `.safetensors` override (refusing silent fallback!).
//! - Optional structured layout compilation via [`moss_image::compile_layout_prompt`].
//! - [`moss_image::MossImagePipeline`] (42 single-stream SiTU DiT blocks, 2-block `TextProjection`,
//!   `t = 0` reference KV cache, `UNCOND_SKIP = {22}` CFG, `MossSnappedSchedule`).
//! - Shared asymmetric `[96, 192, 384, 384]` `AutoencoderKLFlux2` ([`moss_image::MossVae`]) +
//!   PNG / lossless WebP output encoding.

use std::any::Any;
use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use moss_image::{
    LayoutRegion, MOSS_CONTROL_DEFAULT_GUIDANCE, MOSS_CONTROL_DEFAULT_STEPS, MOSS_CONTROL_NEGATIVE,
    MOSS_CONTROL_VISION_MAX_PIXELS, MOSS_DEFAULT_GUIDANCE, MOSS_DEFAULT_STEPS,
    MOSS_EDIT_DEFAULT_GUIDANCE, MOSS_EDIT_DEFAULT_STEPS, MOSS_MAX_REFERENCES,
    MossImageGenerateRequest, MossImagePipeline, compile_layout_prompt,
    load_moss_loras_from_checkpoint, prepare_moss_control_rgb, resolve_moss_edit_dimensions,
    resolve_moss_lora_component,
};
use serde::Deserialize;
use serde_json::{Value, json};
use strassen::adapter::{AttentionBackend, InferenceProfile, LoraSet, QuantPolicy};
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::model::{ReferenceMedia, ReferenceRole, TaskKind};
use crate::dispatch::ModelFamily;
use strassen::tensor::DType;
use strassen::internal::weights::COMPOSED_ADAPTER_GRAPH_ASSET;
use strassen::{DenoiseGeometry, Error, Result};
use tensorfs::store::Checkpoint;

use crate::edit_frame::resolve_inherited_canvas_aspect;
use crate::llm_client::{
    CozyLlamaClient, ExtractedHiddenStates, LlmClientConfig, LlmHiddenStateQuery, LlmRgbImage,
    SharedLlmClientCache, resolve_hidden_states_cached, resolve_hidden_states_with_client,
};
use crate::media_io::{
    ImageFormat, ImageInputSource, IpcStepCallbacks, StagedInputError, StagedInputs,
    encode_rgba_with_format, parse_reference_role_field, record_edit_reference_index,
};
use crate::model_app::{
    AppBinding, AppInfo, AppOutputs, EntrypointSchema, LoadCtx, ModelApp, PrepareMeta, RunCtx,
    Runner, strip_unconsumed_host_fields,
};
use crate::server::{
    GeneratedImage, GenerationParams, OutputSchema, parse_generation_params, send_progress_frame,
};
use crate::warm_cache::{WarmAdapterKey, WarmRunnerKey, canonical_f32_bits};

#[cfg(feature = "cuda")]
use moss_image::{MOSSImageTransformer, MossImageConfig, MossVae};
#[cfg(feature = "cuda")]
use strassen::engine::EngineConfig;
#[cfg(feature = "cuda")]
use strassen::weights::WeightLoader;

/// Canonical MOSS-Image upscale prompt (`packages/moss-image/moss_image/__init__.py:334`).
pub const MOSS_UPSCALE_PROMPT: &str = "a high quality, highly detailed, sharp picture";
/// Default denoise strength for MOSS-Image `upscale` (`crates/api/builtins/moss-image.json`).
pub const MOSS_DEFAULT_UPSCALE_DENOISE: f64 = 0.4;
/// Default strength for MOSS-Image `image_to_image` (`crates/api/builtins/moss-image.json`).
pub const MOSS_DEFAULT_I2I_STRENGTH: f64 = 0.75;

/// Resolve effective MOSS-Image prompt text: substitutes [`MOSS_UPSCALE_PROMPT`] when invoked as
/// `upscale` with an empty prompt.
pub fn resolve_moss_effective_prompt(prompt: &str, extras: &MossImageRequestExtras) -> String {
    if extras.upscale && prompt.trim().is_empty() {
        MOSS_UPSCALE_PROMPT.to_owned()
    } else {
        prompt.to_owned()
    }
}

/// Fit an aspect ratio `(aspect_w, aspect_h)` to `target_megapixels` (in `1024²` binary MiP units)
/// on MOSS-Image's `16`-pixel patch grid (`resolve_moss_edit_dimensions`).
pub fn resolve_moss_size(
    aspect_w: u32,
    aspect_h: u32,
    target_megapixels: f64,
) -> std::result::Result<(u32, u32), String> {
    resolve_moss_edit_dimensions(aspect_w, aspect_h, Some(target_megapixels))
        .map_err(|e| e.to_string())
}

/// Supported MOSS-Image control map kinds (`moss-image.json` `control[].kind` + `mask`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MossControlKind {
    Canny,
    Depth,
    Lineart,
    Pose,
    Sketch,
    Mask,
}

impl MossControlKind {
    pub fn parse(raw: &str) -> std::result::Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "canny" => Ok(Self::Canny),
            "depth" => Ok(Self::Depth),
            "lineart" => Ok(Self::Lineart),
            "pose" => Ok(Self::Pose),
            "sketch" | "scribble" => Ok(Self::Sketch),
            "mask" | "plate_mask" => Ok(Self::Mask),
            other => Err(format!(
                "unsupported MOSS-Image control kind {other:?} (expected canny, depth, lineart, pose, sketch, or mask)"
            )),
        }
    }

    pub const fn slot_leaf(self) -> &'static str {
        match self {
            Self::Canny => "canny",
            Self::Depth => "depth",
            Self::Lineart => "lineart",
            Self::Pose => "pose",
            Self::Sketch => "sketch",
            Self::Mask => "mask",
        }
    }

    /// Map each MOSS control kind to its canonical [`ReferenceRole`] so
    /// [`MossImagePipeline::resolve_endpoint`] selects [`moss_image::MossEndpoint::Control`].
    pub const fn reference_role(self) -> ReferenceRole {
        match self {
            Self::Depth => ReferenceRole::Depth,
            Self::Canny | Self::Lineart | Self::Pose | Self::Sketch => ReferenceRole::Canny,
            Self::Mask => ReferenceRole::Mask,
        }
    }
}

/// Validated MOSS-Image control map entry parsed from `control[]` or control-roled `references[]`.
#[derive(Debug, Clone)]
pub struct MossControlInput {
    pub kind: MossControlKind,
    pub image: ImageInputSource,
    pub strength: f32,
}

/// MOSS-Image request extensions parsed alongside [`GenerationParams`].
#[derive(Debug, Clone)]
pub struct MossImageRequestExtras {
    /// Ordered `(key, source)` reference conditioning images (up to [`MOSS_MAX_REFERENCES`] = 10).
    /// Preserves each reference's `<key>` identifier for [`rewrite_moss_prompt_mentions`].
    pub references: Vec<(String, ImageInputSource)>,
    /// Active control map inputs (`strength > 0.0`) routed to `MossEndpoint::Control` + control LoRA slots.
    pub controls: Vec<MossControlInput>,
    /// `true` strictly when an `<edit:name>` (`role == "edit"`) reference is present on a
    /// non-`upscale` run.
    pub has_edit_target: bool,
    pub init_image: Option<ImageInputSource>,
    pub denoise: f64,
    pub upscale: bool,
    pub regions: Vec<LayoutRegion>,
    pub output_format: ImageFormat,
    pub profile: InferenceProfile,
    pub attention_backend: Option<AttentionBackend>,
    /// Optional target output area in binary megapixels (`1024²`, default `4.0`, Owner decision
    /// 2026-12-18) used when edit output dimensions are omitted.
    pub megapixels: Option<f64>,
    /// Whether the request explicitly provided `steps` / `num_inference_steps`.
    pub explicit_steps: bool,
    /// Whether the request explicitly provided `guidance` / `guidance_scale`.
    pub explicit_guidance: bool,
    /// Whether the request explicitly provided `width`, `height`, or `aspect_ratio`.
    pub explicit_dimensions: bool,
}

impl Default for MossImageRequestExtras {
    fn default() -> Self {
        Self {
            references: Vec::new(),
            controls: Vec::new(),
            has_edit_target: false,
            init_image: None,
            denoise: 1.0,
            upscale: false,
            regions: Vec::new(),
            output_format: ImageFormat::Webp,
            profile: InferenceProfile::Quality,
            attention_backend: None,
            megapixels: None,
            explicit_steps: true,
            explicit_guidance: true,
            explicit_dimensions: true,
        }
    }
}

impl MossImageRequestExtras {
    /// Parse MOSS-Image extensions from a `PrepareRequest` / `Invoke` payload.
    pub fn from_payload(
        payload: &Value,
        entrypoint: &str,
        staged: &StagedInputs,
    ) -> std::result::Result<Self, String> {
        let ep_lower = entrypoint.to_ascii_lowercase();
        let is_i2i = ep_lower == "image_to_image" || ep_lower == "img2img";
        let upscale = ep_lower.contains("upscale")
            || payload
                .as_object()
                .and_then(|o| o.get("upscale"))
                .and_then(Value::as_bool)
                .unwrap_or(false);
        let default_denoise = if upscale {
            MOSS_DEFAULT_UPSCALE_DENOISE
        } else if is_i2i {
            MOSS_DEFAULT_I2I_STRENGTH
        } else {
            1.0
        };
        let Some(obj) = payload.as_object() else {
            return Ok(Self {
                upscale,
                denoise: default_denoise,
                megapixels: upscale.then_some(4.0),
                explicit_steps: false,
                explicit_guidance: false,
                explicit_dimensions: false,
                ..Self::default()
            });
        };

        let mut references: Vec<(String, ImageInputSource)> = Vec::new();
        let mut controls: Vec<MossControlInput> = Vec::new();
        let mut edit_ref_index: Option<usize> = None;
        if let Some(arr_val) = obj
            .get("references")
            .or_else(|| obj.get("reference_images"))
            .or_else(|| obj.get("pictures"))
            .filter(|v| !v.is_null())
        {
            let arr = arr_val
                .as_array()
                .ok_or_else(|| "`references` must be a JSON array".to_owned())?;
            if arr.len() > MOSS_MAX_REFERENCES {
                return Err(format!(
                    "MOSS-Image supports at most {MOSS_MAX_REFERENCES} reference images (got {})",
                    arr.len()
                ));
            }
            for (i, item) in arr.iter().enumerate() {
                let raw_role = item
                    .as_object()
                    .and_then(|o| o.get("role"))
                    .and_then(Value::as_str)
                    .map(|s| s.trim().to_ascii_lowercase());
                let src_val = item
                    .as_object()
                    .and_then(|o| o.get("file").or_else(|| o.get("image")))
                    .filter(|v| !v.is_null())
                    .unwrap_or(item);
                let src =
                    ImageInputSource::from_json(src_val, staged, &format!("references[{i}]"))?;
                if let Some(ref role_str) = raw_role
                    && let Ok(ctrl_kind) = MossControlKind::parse(role_str)
                {
                    controls.push(MossControlInput {
                        kind: ctrl_kind,
                        image: src,
                        strength: 1.0,
                    });
                    continue;
                }
                let role = parse_reference_role_field(item)?;
                let key = item
                    .as_object()
                    .and_then(|o| o.get("key").or_else(|| o.get("name")))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("image_{}", i + 1));
                let idx = references.len();
                record_edit_reference_index(&mut edit_ref_index, idx, role)?;
                references.push((key, src));
            }
            if let Some(idx) = edit_ref_index
                && idx > 0
            {
                let entry = references.remove(idx);
                references.insert(0, entry);
                edit_ref_index = Some(0);
            }
        }
        if references.is_empty() {
            let mut extracted = crate::media_io::extract_prompt_and_references(obj, staged)?;
            if extracted.image_references.len() > MOSS_MAX_REFERENCES {
                return Err(format!(
                    "MOSS-Image supports at most {MOSS_MAX_REFERENCES} reference images (got {})",
                    extracted.image_references.len()
                ));
            }
            if extracted.promote_edit_to_front() {
                edit_ref_index = Some(0);
            }
            for (key, src) in extracted.image_references {
                references.push((key, src));
            }
        }

        if let Some(ctrl_val) = obj.get("control").filter(|v| !v.is_null()) {
            let arr = ctrl_val
                .as_array()
                .ok_or_else(|| "MOSS-Image `control` must be a JSON array".to_owned())?;
            for (i, item) in arr.iter().enumerate() {
                let cobj = item
                    .as_object()
                    .ok_or_else(|| format!("MOSS-Image `control[{i}]` must be a JSON object"))?;
                let kind_str = cobj
                    .get("kind")
                    .and_then(Value::as_str)
                    .ok_or_else(|| format!("MOSS-Image `control[{i}].kind` must be a string"))?;
                let kind = MossControlKind::parse(kind_str)?;
                let strength = match cobj.get("strength").filter(|v| !v.is_null()) {
                    None => 1.0_f32,
                    Some(v) => {
                        let s = v.as_f64().ok_or_else(|| {
                            format!("MOSS-Image `control[{i}].strength` must be a finite number in [0, 2]")
                        })? as f32;
                        if !s.is_finite() || !(0.0..=2.0).contains(&s) {
                            return Err(format!(
                                "MOSS-Image `control[{i}].strength` ({s}) must be finite and in [0.0, 2.0]"
                            ));
                        }
                        s
                    }
                };
                if strength == 0.0 {
                    continue;
                }
                let img_val = cobj
                    .get("image")
                    .or_else(|| cobj.get("file"))
                    .filter(|v| !v.is_null())
                    .ok_or_else(|| format!("MOSS-Image `control[{i}].image` is required"))?;
                let image =
                    ImageInputSource::from_json(img_val, staged, &format!("control[{i}].image"))?;
                controls.push(MossControlInput {
                    kind,
                    image,
                    strength,
                });
            }
        }
        if references.len() + controls.len() > MOSS_MAX_REFERENCES {
            return Err(format!(
                "MOSS-Image supports at most {MOSS_MAX_REFERENCES} combined reference and control images (got {})",
                references.len() + controls.len()
            ));
        }
        let has_edit_target = !upscale && edit_ref_index.is_some();

        let init_image = obj
            .get("init_image")
            .or_else(|| obj.get("image"))
            .filter(|v| !v.is_null())
            .map(|v| ImageInputSource::from_json(v, staged, "init_image"))
            .transpose()?;

        let denoise = match obj
            .get("denoise")
            .or_else(|| obj.get("strength"))
            .filter(|v| !v.is_null())
        {
            None => default_denoise,
            Some(v) => {
                let d = v
                    .as_f64()
                    .ok_or_else(|| "`denoise` must be a number in (0.0, 1.0]".to_owned())?;
                if !d.is_finite() || d <= 0.0 || d > 1.0 {
                    return Err(format!("`denoise` ({d}) must be finite and in (0.0, 1.0]"));
                }
                d
            }
        };

        let regions = match obj.get("regions").filter(|v| !v.is_null()) {
            None => Vec::new(),
            Some(v) => serde_json::from_value::<Vec<LayoutRegion>>(v.clone())
                .map_err(|e| format!("invalid MOSS-Image `regions`: {e}"))?,
        };

        let output_format = match obj.get("output_format").and_then(Value::as_str) {
            Some(s) => ImageFormat::parse(s)?,
            None => ImageFormat::Webp,
        };

        let megapixels = match obj.get("megapixels").filter(|v| !v.is_null()) {
            None => upscale.then_some(4.0),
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

        let explicit_steps = obj
            .get("num_inference_steps")
            .or_else(|| obj.get("steps"))
            .is_some_and(|v| !v.is_null());
        let explicit_guidance = obj
            .get("guidance_scale")
            .or_else(|| obj.get("guidance"))
            .is_some_and(|v| !v.is_null());
        let explicit_dimensions = obj.get("width").is_some_and(|v| !v.is_null())
            || obj.get("height").is_some_and(|v| !v.is_null())
            || obj
                .get("aspect_ratio")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.trim().is_empty());

        let (profile, attention_backend) = crate::parse_inference_profile_and_attention(obj)?;

        Ok(Self {
            references,
            controls,
            has_edit_target,
            init_image,
            denoise,
            upscale,
            regions,
            output_format,
            profile,
            attention_backend,
            megapixels,
            explicit_steps,
            explicit_guidance,
            explicit_dimensions,
        })
    }

    pub fn resolve_inputs(
        &mut self,
        staged: &StagedInputs,
    ) -> std::result::Result<(), StagedInputError> {
        for (_, r) in &mut self.references {
            r.resolve_inputs(staged)?;
        }
        for c in &mut self.controls {
            c.image.resolve_inputs(staged)?;
        }
        if let Some(ref mut src) = self.init_image {
            src.resolve_inputs(staged)?;
        }
        Ok(())
    }

    /// Returns `true` when this invocation carries active control map(s) (`MossEndpoint::Control`).
    #[inline]
    pub fn is_control(&self) -> bool {
        !self.controls.is_empty()
    }

    /// Returns `true` when this invocation carries reference images without active control maps
    /// (MOSS-Image-Edit mode, matching `moss-image.json`'s `edit_lora` rule).
    #[inline]
    pub fn is_edit(&self) -> bool {
        !self.references.is_empty() && self.controls.is_empty()
    }

    /// Default text-to-image step count (`50`).
    pub const fn default_steps() -> usize {
        MOSS_DEFAULT_STEPS
    }

    /// Default MOSS-Image-Edit step count (`30`).
    pub const fn default_edit_steps() -> usize {
        MOSS_EDIT_DEFAULT_STEPS
    }

    /// Default MOSS-Image control LoRA step count (`30`, thedeoxen's workflows).
    pub const fn default_control_steps() -> usize {
        MOSS_CONTROL_DEFAULT_STEPS
    }

    /// Mode-aware default step count (`30` for edit with references, `50` for text-to-image).
    pub const fn default_steps_for_mode(is_edit: bool) -> usize {
        if is_edit {
            MOSS_EDIT_DEFAULT_STEPS
        } else {
            MOSS_DEFAULT_STEPS
        }
    }

    /// Default text-to-image CFG guidance scale (`3.0`).
    pub const fn default_guidance() -> f32 {
        MOSS_DEFAULT_GUIDANCE
    }

    /// Default MOSS-Image-Edit CFG guidance scale (`4.0`).
    pub const fn default_edit_guidance() -> f32 {
        MOSS_EDIT_DEFAULT_GUIDANCE
    }

    /// Default MOSS-Image control LoRA CFG guidance scale (`4.0`, thedeoxen's workflows).
    pub const fn default_control_guidance() -> f32 {
        MOSS_CONTROL_DEFAULT_GUIDANCE
    }

    /// Default MOSS-Image control LoRA negative prompt when the user leaves `negative_prompt` empty.
    pub const fn default_control_negative() -> &'static str {
        MOSS_CONTROL_NEGATIVE
    }

    /// Mode-aware default CFG guidance scale (`4.0` for edit with references, `3.0` for T2I).
    pub const fn default_guidance_for_mode(is_edit: bool) -> f32 {
        if is_edit {
            MOSS_EDIT_DEFAULT_GUIDANCE
        } else {
            MOSS_DEFAULT_GUIDANCE
        }
    }

    /// Default step count for this request (`30` for edit or control, else `50`).
    pub fn resolved_default_steps(&self) -> usize {
        if self.is_control() {
            Self::default_control_steps()
        } else {
            Self::default_steps_for_mode(self.is_edit())
        }
    }

    /// Default CFG guidance scale for this request (`4.0` for edit or control, else `3.0`).
    pub fn resolved_default_guidance(&self) -> f32 {
        if self.is_control() {
            Self::default_control_guidance()
        } else {
            Self::default_guidance_for_mode(self.is_edit())
        }
    }

    /// Effective negative prompt for this request: defaults to [`MOSS_CONTROL_NEGATIVE`] when a
    /// control map is active and the caller did not supply a non-empty negative prompt.
    pub fn resolved_negative_prompt<'a>(&self, user_negative: &'a str) -> &'a str {
        if self.is_control() && user_negative.trim().is_empty() {
            MOSS_CONTROL_NEGATIVE
        } else {
            user_negative
        }
    }

    /// Fit the first reference image's aspect ratio `(ref0_w, ref0_h)` to `megapixels` (default
    /// `4.0` binary megapixels = `4 * 1024²`, Owner decision 2026-12-18) snapped onto MOSS-Image's
    /// `16`-pixel patch grid.
    pub fn resolve_edit_dimensions(
        ref0_w: u32,
        ref0_h: u32,
        megapixels: Option<f64>,
    ) -> Result<(u32, u32)> {
        resolve_moss_edit_dimensions(ref0_w, ref0_h, megapixels)
    }

    /// Resolve effective output canvas `(width, height)` for MOSS-Image (`xs-261`, Owner decision
    /// 2026-12-17):
    /// - Explicit `width`, `height`, or `aspect_ratio` stands verbatim.
    /// - Explicit `<edit:name>` (`has_edit_target`) inherits `first_ref_dims`.
    /// - Spatial control maps (`is_control()`) inherit `first_ctrl_dims`.
    /// - `init_image` / `upscale` inherits `init_dims` (`4.0` MP on `upscale`, else native area).
    /// - Plain reference-only generations (`is_edit() == true`, `has_edit_target == false`) and
    ///   pure T2I NEVER inherit reference 1's aspect ratio — they keep the neutral `params_w x
    ///   params_h` (`1:1`) aspect ratio (scaled to `megapixels` if explicitly requested).
    pub fn resolve_effective_dimensions(
        &self,
        params_w: u32,
        params_h: u32,
        first_ref_dims: Option<(u32, u32)>,
        first_ctrl_dims: Option<(u32, u32)>,
        init_dims: Option<(u32, u32)>,
    ) -> Result<(u32, u32)> {
        if let Some((fw, fh)) = resolve_inherited_canvas_aspect(
            self.explicit_dimensions,
            self.has_edit_target,
            None,
            first_ref_dims,
        ) {
            return Self::resolve_edit_dimensions(fw, fh, self.megapixels);
        }
        if let Some((cw, ch)) = resolve_inherited_canvas_aspect(
            self.explicit_dimensions,
            self.is_control(),
            None,
            first_ctrl_dims,
        ) {
            return Self::resolve_edit_dimensions(cw, ch, self.megapixels);
        }
        if let Some((iw, ih)) = resolve_inherited_canvas_aspect(
            self.explicit_dimensions,
            init_dims.is_some(),
            None,
            init_dims,
        ) {
            let target_mp = Some(
                self.megapixels
                    .unwrap_or(strassen_media::aspect::DEFAULT_IMAGE_MEGAPIXELS),
            );
            return Self::resolve_edit_dimensions(iw, ih, target_mp);
        }
        if !self.explicit_dimensions
            && let Some(mp) = self.megapixels
        {
            return Self::resolve_edit_dimensions(params_w, params_h, Some(mp));
        }
        Ok((params_w, params_h))
    }
}

#[inline]
fn normalized_slot_leaf(slot_name: &str) -> String {
    slot_name
        .rsplit('.')
        .next()
        .unwrap_or(slot_name)
        .trim()
        .to_ascii_lowercase()
        .replace('-', "_")
}

#[inline]
fn is_edit_lora_slot(slot_name: &str) -> bool {
    normalized_slot_leaf(slot_name) == "edit_lora"
}

fn match_active_control_slot(slot_name: &str, controls: &[MossControlInput]) -> Option<f32> {
    let leaf = normalized_slot_leaf(slot_name);
    let kind = match leaf.as_str() {
        "canny" | "control_canny" | "canny_control" => MossControlKind::Canny,
        "depth" | "control_depth" | "depth_control" => MossControlKind::Depth,
        "lineart" | "control_lineart" | "lineart_control" => MossControlKind::Lineart,
        "pose" | "control_pose" | "pose_control" => MossControlKind::Pose,
        "sketch" | "scribble" | "control_sketch" | "sketch_control" => MossControlKind::Sketch,
        _ => return None,
    };
    controls
        .iter()
        .find(|c| c.kind == kind && c.strength > 0.0)
        .map(|c| c.strength)
}

/// Extract active MOSS-Image LoRA checkpoint slots `(slot_name, checkpoint, strength)` for the
/// given request (`edit_lora` in edit mode, active control LoRA slots `depth`/`canny`/`pose`/
/// `lineart`/`sketch` with their requested `strength` when present in `extras.controls`, and any
/// caller LoRA / composed view).
pub fn extract_moss_image_lora_slots_for_request<'a>(
    primary_checkpoint: &Arc<Checkpoint>,
    extras: &MossImageRequestExtras,
    slots: impl IntoIterator<Item = (&'a str, &'a Arc<Checkpoint>)>,
) -> Vec<(String, Arc<Checkpoint>, f32)> {
    extract_moss_image_lora_slots_inner(
        primary_checkpoint,
        extras.is_edit(),
        &extras.controls,
        slots,
    )
}

/// Extract active MOSS-Image LoRA checkpoint slots `(slot_name, checkpoint, strength)` from
/// `primary_checkpoint` and bound `Load.models` slots (without active control maps).
pub fn extract_moss_image_lora_slots<'a>(
    primary_checkpoint: &Arc<Checkpoint>,
    is_edit: bool,
    slots: impl IntoIterator<Item = (&'a str, &'a Arc<Checkpoint>)>,
) -> Vec<(String, Arc<Checkpoint>, f32)> {
    extract_moss_image_lora_slots_inner(primary_checkpoint, is_edit, &[], slots)
}

fn extract_moss_image_lora_slots_inner<'a>(
    primary_checkpoint: &Arc<Checkpoint>,
    is_edit: bool,
    controls: &[MossControlInput],
    slots: impl IntoIterator<Item = (&'a str, &'a Arc<Checkpoint>)>,
) -> Vec<(String, Arc<Checkpoint>, f32)> {
    let primary_sha = &primary_checkpoint.id().sha256;
    let mut out: Vec<(String, Arc<Checkpoint>, f32)> = Vec::new();

    if resolve_moss_lora_component(primary_checkpoint)
        .is_some_and(|c| c.assets.contains_key(COMPOSED_ADAPTER_GRAPH_ASSET))
    {
        out.push((
            "__composed_view__".to_owned(),
            Arc::clone(primary_checkpoint),
            1.0,
        ));
    }

    for (slot_name, ck) in slots {
        if Arc::ptr_eq(ck, primary_checkpoint) || &ck.id().sha256 == primary_sha {
            continue;
        }
        let is_edit_slot = is_edit_lora_slot(slot_name);
        let control_strength = match_active_control_slot(slot_name, controls);
        let strength = if let Some(s) = control_strength {
            s
        } else if is_edit_slot {
            if !is_edit || !controls.is_empty() {
                continue;
            }
            1.0
        } else if crate::server::is_optional_companion_slot(slot_name) {
            continue;
        } else {
            1.0
        };

        let Some(_comp) = resolve_moss_lora_component(ck) else {
            if is_edit_slot || control_strength.is_some() {
                let comp_names: Vec<&str> = ck
                    .header()
                    .components()
                    .iter()
                    .map(|c| c.name.as_str())
                    .collect();
                tracing::warn!(
                    slot = slot_name,
                    sha256 = %ck.id().sha256,
                    components = ?comp_names,
                    "MOSS-Image companion LoRA slot has no recognized LoRA component (expected 'transformer' or 'model' with LoRA factors)"
                );
            }
            continue;
        };
        out.push((slot_name.to_owned(), Arc::clone(ck), strength));
    }

    out.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.id().sha256.cmp(&b.1.id().sha256))
            .then_with(|| canonical_f32_bits(a.2).cmp(&canonical_f32_bits(b.2)))
    });
    out
}

/// Build deterministic [`WarmAdapterKey`] fingerprints for hot-swapping `Arc<LoraSet>` on a warm
/// [`WarmMossImageRunner`] without invalidating base DiT / VAE weights.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn moss_image_adapter_keys(
    lora_slots: &[(String, Arc<Checkpoint>, f32)],
) -> Vec<WarmAdapterKey> {
    lora_slots
        .iter()
        .map(|(slot_name, ck, strength)| {
            WarmAdapterKey::new(slot_name.clone(), ck.id().sha256.clone(), "lora", *strength)
        })
        .collect()
}

/// Load all active MOSS-Image TensorFS LoRA slots (standalone PEFT/Diffusers LoRAs such as
/// `edit_lora` and/or Cozy `model_adapters.json` composed views) into a runtime `Arc<LoraSet>`.
pub fn load_moss_image_lora_set(
    lora_slots: &[(String, Arc<Checkpoint>, f32)],
) -> Result<Arc<LoraSet>> {
    if lora_slots.is_empty() {
        return Ok(LoraSet::empty_arc());
    }
    let mut set = LoraSet::empty();
    for (slot_name, ck, strength) in lora_slots {
        let sha = &ck.id().sha256;
        let adapters = load_moss_loras_from_checkpoint(ck, slot_name.as_str(), *strength)
            .map_err(|e| {
                Error::Weights(format!(
                    "failed to load MOSS-Image LoRA slot {slot_name:?} ({sha}): {e}"
                ))
            })?;
        for (idx, mut adapter) in adapters.into_iter().enumerate() {
            // Ensure every bound LoRA gets a globally distinct `adapter.name` so
            // `Engine::lora_cache` (keyed by `"{adapter_name}::{target_module}"`) never collides.
            adapter.name = if idx == 0 && !adapter.name.starts_with("composed:") {
                format!("{slot_name}:{sha}")
            } else {
                format!("{slot_name}:{sha}:{idx}:{}", adapter.name)
            };
            tracing::info!(
                slot = slot_name.as_str(),
                adapter = adapter.name.as_str(),
                layers = adapter.len(),
                strength = adapter.strength,
                "MOSS-Image loaded runtime LoRA adapter"
            );
            set.push(adapter);
        }
    }
    Ok(Arc::new(set))
}

/// Fetch and validate real MOSS-Image Qwen3.5-9B `FinalNorm` hidden states via `cozy-llama` IPC
/// or precomputed `.safetensors` override (refusing silent fallback!).
fn prepare_moss_image_query_with_client(
    query: &LlmHiddenStateQuery,
    expected_hidden_dim: usize,
    llm_cfg: &LlmClientConfig,
    client: &mut Option<CozyLlamaClient>,
    precomputed_override: Option<&Path>,
) -> Result<ExtractedHiddenStates> {
    let hs = resolve_hidden_states_with_client(
        llm_cfg,
        client,
        precomputed_override,
        query,
        "MOSS-Image Qwen3.5-9B hidden states",
    )?;
    if hs.hidden_dim != expected_hidden_dim {
        return Err(Error::Config(format!(
            "MOSS-Image Qwen3.5 hidden_dim ({}) != expected ({expected_hidden_dim})",
            hs.hidden_dim
        )));
    }
    Ok(hs)
}

pub fn prepare_moss_image_conditioning_cached(
    prompt: &str,
    expected_hidden_dim: usize,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
) -> Result<ExtractedHiddenStates> {
    let hs = resolve_hidden_states_cached(
        llm_cfg,
        llm_cache,
        precomputed_override,
        &LlmHiddenStateQuery::moss_image_qwen35(prompt, Some(expected_hidden_dim)),
        "MOSS-Image Qwen3.5-9B hidden states",
    )?;
    if hs.hidden_dim != expected_hidden_dim {
        return Err(Error::Config(format!(
            "MOSS-Image Qwen3.5 hidden_dim ({}) != expected ({expected_hidden_dim})",
            hs.hidden_dim
        )));
    }
    Ok(hs)
}

/// Execute MOSS-Image end-to-end against an already-constructed [`MossImagePipeline`]
/// (with wired [`moss_image::MossVae`]). Works identically on both CPU and CUDA engines.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn execute_moss_image_with_pipeline<W: Write + Send + ?Sized>(
    request_id: &str,
    engine: Arc<Engine>,
    pipeline: &mut MossImagePipeline,
    params: &GenerationParams,
    extras: &MossImageRequestExtras,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<(Vec<GeneratedImage>, Option<String>, bool, u64)> {
    let cfg = pipeline.transformer().config.clone();
    let expected_dim = cfg.text_dim;

    // 1. Decode optional StartFrame, reference images, and control maps first so edit/control
    //    dimension defaults can fit the first reference/control aspect ratio cleanly on the 16px grid.
    let mut ref_media: Vec<ReferenceMedia> = Vec::with_capacity(
        extras.references.len()
            + extras.controls.len()
            + usize::from(extras.init_image.is_some()),
    );
    let mut init_dims: Option<(u32, u32)> = None;
    if let Some(ref init_src) = extras.init_image {
        let (w, h, rgb) = init_src.decode_rgb()?;
        init_dims = Some((w, h));
        let mut media = ReferenceMedia::image(ReferenceRole::StartFrame, rgb, w, h);
        media.weight = extras.denoise as f32;
        ref_media.push(media);
    }
    let is_edit = extras.is_edit();
    let is_control = extras.is_control();
    let mut first_ref_dims: Option<(u32, u32)> = None;
    // Control adapters (thedeoxen's ai-toolkit LoRAs) lay out references differently from
    // `edit_lora` and read control maps only — never push mentioned subject references ahead of
    // control maps when a control map is active (`packages/moss-image` `control` vs `edit`).
    if !is_control {
        for (_, src) in &extras.references {
            let (w, h, rgb) = src.decode_rgb()?;
            if first_ref_dims.is_none() {
                first_ref_dims = Some((w, h));
            }
            ref_media.push(ReferenceMedia::image(ReferenceRole::Subject, rgb, w, h));
        }
    }
    let mut first_ctrl_dims: Option<(u32, u32)> = None;
    let mut decoded_controls: Vec<(&MossControlInput, u32, u32, Vec<u8>)> =
        Vec::with_capacity(extras.controls.len());
    for ctrl in &extras.controls {
        let (w, h, rgb) = ctrl.image.decode_rgb()?;
        if first_ctrl_dims.is_none() {
            first_ctrl_dims = Some((w, h));
        }
        decoded_controls.push((ctrl, w, h, rgb));
    }

    let (effective_width, effective_height) = extras.resolve_effective_dimensions(
        params.width,
        params.height,
        first_ref_dims,
        first_ctrl_dims,
        init_dims,
    )?;

    // Control maps (pose/depth/canny/lineart/sketch) are sized to the full output canvas (no 512 px
    // cap) for the t=0 reference KV cache, and area-resampled to at most 384² for Qwen3.5 vision
    // conditioning (`Picture N: <|vision_start|>...<|vision_end|>` in both positive and negative).
    let mut control_vlm_images: Vec<LlmRgbImage> = Vec::with_capacity(decoded_controls.len());
    for (ctrl, w, h, rgb) in decoded_controls {
        let sized_rgb =
            prepare_moss_control_rgb(&rgb, w, h, effective_width, effective_height)?;
        let (vrgb, vw, vh) = strassen_media::resize::downsample_rgb8_max_pixels(
            &sized_rgb,
            effective_width as usize,
            effective_height as usize,
            MOSS_CONTROL_VISION_MAX_PIXELS,
        )
        .map_err(|e| Error::Config(e.to_string()))?;
        control_vlm_images.push(LlmRgbImage::new(vw as u32, vh as u32, vrgb)?);
        let mut media = ReferenceMedia::image(
            ctrl.kind.reference_role(),
            sized_rgb,
            effective_width,
            effective_height,
        );
        media.weight = ctrl.strength;
        ref_media.push(media);
    }

    let effective_steps = if (is_edit || is_control) && !extras.explicit_steps {
        extras.resolved_default_steps()
    } else {
        params.steps
    };
    let effective_guidance = if (is_edit || is_control) && !extras.explicit_guidance {
        extras.resolved_default_guidance()
    } else {
        params.guidance_scale
    };
    let effective_negative = extras.resolved_negative_prompt(&params.negative_prompt);

    // 2. Substitute `MOSS_UPSCALE_PROMPT` when `upscale` has an empty prompt; in edit/control mode
    //    pass caption text directly (mentions are already rendered by Calcifer's binder, and control
    //    LoRAs read a caption rather than layout JSON), while T2I compiles layout JSON.
    let base_prompt = resolve_moss_effective_prompt(&params.prompt, extras);
    let compiled_prompt = if is_edit || is_control {
        base_prompt
    } else {
        compile_layout_prompt(
            &base_prompt,
            &extras.regions,
            effective_width,
            effective_height,
        )?
    };

    // 3. Extract positive (and optional negative for CFG) Qwen3.5-9B conditioning within ONE
    //    `SharedLlmClientCache` checkout so CFG runs encode both prompts in a single TE residency
    //    window without triggering post-TE VRAM reclaim between `pos_hs` and `neg_hs`.
    let use_cfg = effective_guidance > 1.0;
    let eff_llm_cfg = llm_cfg.with_env_defaults();
    let needs_live_llm = eff_llm_cfg.precomputed_safetensors.is_none()
        && (eff_llm_cfg.endpoint.is_some() || eff_llm_cfg.auto_spawn);
    let same_pos_neg = use_cfg && compiled_prompt == effective_negative;
    let pos_q = LlmHiddenStateQuery::moss_image_qwen35_with_pictures(
        &compiled_prompt,
        control_vlm_images.clone(),
        Some(expected_dim),
    );
    let neg_q = (use_cfg && !same_pos_neg).then(|| {
        LlmHiddenStateQuery::moss_image_qwen35_with_pictures(
            effective_negative,
            control_vlm_images,
            Some(expected_dim),
        )
    });

    // Check stage memoization BEFORE checking out `cozy-llama` / triggering VRAM relief so
    // repeated prompts / seed sweeps / edits return cached conditioning in 0 ms without waking TE.
    let (cached_pos, pos_pending) = if needs_live_llm
        && let Some(memo) = eff_llm_cfg.stage_memo.0.as_ref()
    {
        let (hit, pending) = memo.lookup_or_claim_bf16(&eff_llm_cfg, &pos_q);
        if let Some(ref hs) = hit {
            crate::stage_memo::check_memo_hidden_dim(hs, Some(expected_dim))?;
        }
        (hit, Some(pending))
    } else {
        (None, None)
    };
    let (cached_neg, neg_pending) = if let Some(ref nq) = neg_q
        && needs_live_llm
        && let Some(memo) = eff_llm_cfg.stage_memo.0.as_ref()
    {
        let (hit, pending) = memo.lookup_or_claim_bf16(&eff_llm_cfg, nq);
        if let Some(ref hs) = hit {
            crate::stage_memo::check_memo_hidden_dim(hs, Some(expected_dim))?;
        }
        (hit, Some(pending))
    } else {
        (None, None)
    };

    let can_skip_llm =
        cached_pos.is_some() && (!use_cfg || same_pos_neg || cached_neg.is_some());
    let (pos_hs, neg_hs) = if can_skip_llm {
        let pos = cached_pos.expect("checked Some above");
        let neg = if !use_cfg {
            None
        } else if same_pos_neg {
            Some(pos.clone())
        } else {
            cached_neg
        };
        (pos, neg)
    } else {
        let mut cached_pos_opt = cached_pos;
        let mut cached_neg_opt = cached_neg;
        let mut encode_pair = |client: &mut Option<CozyLlamaClient>,
                           active_llm_cfg: &LlmClientConfig|
         -> Result<(
            ExtractedHiddenStates,
            Option<ExtractedHiddenStates>,
            bool,
            bool,
        )> {
            let (pos, pos_computed) = match cached_pos_opt.take() {
                Some(hit) => (hit, false),
                None => (
                    prepare_moss_image_query_with_client(
                        &pos_q,
                        expected_dim,
                        active_llm_cfg,
                        client,
                        None,
                    )?,
                    true,
                ),
            };
            let (neg, neg_computed) = if !use_cfg {
                (None, false)
            } else if same_pos_neg {
                (Some(pos.clone()), false)
            } else {
                match cached_neg_opt.take() {
                    Some(hit) => (Some(hit), false),
                    None => (
                        Some(prepare_moss_image_query_with_client(
                            neg_q.as_ref().expect("neg_q built when use_cfg && !same_pos_neg"),
                            expected_dim,
                            active_llm_cfg,
                            client,
                            None,
                        )?),
                        true,
                    ),
                }
            };
            Ok((pos, neg, pos_computed, neg_computed))
        };
        let (pos, neg, pos_computed, neg_computed) = match (llm_cache, needs_live_llm) {
            (Some(cache), true) => cache.with_checked_out_routed(&eff_llm_cfg, encode_pair)?,
            (Some(cache), false) => cache.with_checked_out(|c| encode_pair(c, llm_cfg))?,
            (None, _) => {
                let mut local_client = None;
                encode_pair(&mut local_client, llm_cfg)?
            }
        };
        if pos_computed && let Some(pending) = pos_pending {
            pending.commit_bf16(&pos);
        }
        if neg_computed
            && let Some(ref neg_ref) = neg
            && let Some(pending) = neg_pending
        {
            pending.commit_bf16(neg_ref);
        }
        (pos, neg)
    };

    let task = if extras.upscale {
        TaskKind::Upscale
    } else if !extras.references.is_empty() || extras.init_image.is_some() {
        TaskKind::ImageEdit
    } else {
        TaskKind::TextToImage
    };

    let io_ctx = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024)?;
    let pos_t = {
        let mut t = io_ctx.alloc_persistent([pos_hs.seq_len, expected_dim], DType::Bf16)?;
        io_ctx.upload_bf16_into(&mut t, &pos_hs.hidden_states_bf16)?;
        t
    };
    let neg_t = match neg_hs {
        Some(ref hs) => {
            let mut t = io_ctx.alloc_persistent([hs.seq_len, expected_dim], DType::Bf16)?;
            io_ctx.upload_bf16_into(&mut t, &hs.hidden_states_bf16)?;
            Some(t)
        }
        None => None,
    };

    let num_images = params.num_images.max(1);
    let planned_steps = effective_steps.max(1);
    engine.set_planned_denoise_steps(Some(planned_steps));
    let steps_per_img = planned_steps as u64;
    let total_steps_all = steps_per_img * u64::from(num_images);
    let mut images = Vec::with_capacity(num_images as usize);
    let mut peak_vram_bytes = 0u64;

    for img_idx in 0..num_images {
        if cancel_flag.load(Ordering::Acquire) {
            return Ok((Vec::new(), None, true, peak_vram_bytes));
        }
        let img_seed = params.seed.wrapping_add(u64::from(img_idx));
        let mut gen_req = MossImageGenerateRequest::text_to_image(
            effective_width,
            effective_height,
            effective_steps.max(1),
        );
        gen_req.task = task;
        gen_req.prompt = Some(compiled_prompt.clone());
        gen_req.neg_prompt =
            (!effective_negative.is_empty()).then(|| effective_negative.to_owned());
        gen_req.guidance = effective_guidance.max(1.0);
        gen_req.seed = img_seed;
        gen_req.turbo = params.turbo;
        gen_req.references = ref_media.clone();
        gen_req.prompt_embeds = Some(pos_t.clone());
        gen_req.neg_prompt_embeds = neg_t.clone();
        gen_req.quant_policy = QuantPolicy::auto();
        let dit_lane = gen_req.quant_policy.resolve_lane(
            "",
            pipeline.transformer().manifest.dominant_lane(),
            engine.arch(),
        );
        gen_req.attn_policy = crate::resolve_image_attention_policy_for_lane(
            extras.profile,
            extras.attention_backend,
            engine.arch(),
            dit_lane,
        )?;

        let mut cbs = IpcStepCallbacks::new(
            request_id,
            "denoising",
            u64::from(img_idx) * steps_per_img,
            Some(total_steps_all),
            Arc::clone(&cancel_flag),
            writer,
        );
        let gen_res = pipeline.generate(&gen_req, &mut cbs);
        if let Some(io_err) = cbs.take_io_error() {
            return Err(Error::Io(io_err));
        }
        if cancel_flag.load(Ordering::Acquire) {
            return Ok((Vec::new(), None, true, peak_vram_bytes));
        }
        let out = gen_res?;
        peak_vram_bytes = peak_vram_bytes.max(out.telemetry.scratch_high_water_bytes as u64);
        if let Some((used, _)) = engine.mem_info() {
            peak_vram_bytes = peak_vram_bytes.max(used);
        }

        let decode_t0 = Instant::now();
        let img = out.images.first().ok_or_else(|| {
            Error::Config(
                "MossImagePipeline returned no decoded image (missing MossVae)".into(),
            )
        })?;
        let shape = img.shape();
        if shape.len() != 3 || shape[2] != 4 || img.dtype() != DType::U8 {
            return Err(Error::Config(format!(
                "MOSS-Image decoded tensor expected [H, W, 4] U8, got shape={shape:?} dtype={}",
                img.dtype()
            )));
        }
        let rgba = io_ctx.to_host_bytes(img)?;
        let out_h = shape[0] as u32;
        let out_w = shape[1] as u32;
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

    let rewritten_prompt = (compiled_prompt != params.prompt).then_some(compiled_prompt);
    Ok((images, rewritten_prompt, false, peak_vram_bytes))
}

/// Build the exact [`WarmRunnerKey`] for MOSS-Image (`MossImagePipeline` + `MossVae`).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn build_moss_image_warm_key(
    device: i32,
    _vram_budget_bytes: u64,
    primary_sha256: &str,
    vae_sha256: &str,
    quant_policy: QuantPolicy,
) -> WarmRunnerKey {
    WarmRunnerKey::new(
        ModelFamily::MossImage,
        device,
        primary_sha256,
        vae_sha256,
        quant_policy,
    )
}

/// Resident GPU runner for `ModelFamily::MossImage` cached across warm invokes.
///
/// Field declaration order is safety-critical: `pipeline` (which owns the cached `StepGraph`,
/// persistent `MossStepState`/`MossRefKvCache`, and `StepCtx`) drops BEFORE `engine`.
#[cfg(feature = "cuda")]
pub struct WarmMossImageRunner {
    pipeline: MossImagePipeline,
    active_adapters: Vec<WarmAdapterKey>,
    engine: Arc<Engine>,
}

#[cfg(not(feature = "cuda"))]
pub struct WarmMossImageRunner {
    _unused: (),
}

impl Runner for WarmMossImageRunner {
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
            self.pipeline
                .set_loras(set.unwrap_or_else(LoraSet::empty_arc));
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

/// Strict serde wire schema for `moss-image` (`#[serde(deny_unknown_fields)]`, `cr-362`).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct MossImageWireRequest {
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
    regions: Option<Value>,
    #[serde(default)]
    control: Option<Value>,
    #[serde(default)]
    image: Option<Value>,
    #[serde(default)]
    init_image: Option<Value>,
    #[serde(default)]
    references: Option<Value>,
    #[serde(default)]
    reference_images: Option<Value>,
    #[serde(default)]
    pictures: Option<Value>,
    #[serde(default)]
    strength: Option<Value>,
    #[serde(default)]
    denoise: Option<Value>,
    #[serde(default)]
    upscale: Option<Value>,
    #[serde(default)]
    output_format: Option<Value>,
    #[serde(default)]
    profile: Option<Value>,
    #[serde(default)]
    attention_backend: Option<Value>,
    #[serde(default)]
    attention_kernel: Option<Value>,
}

fn check_moss_image_retired_fields(payload: &Value) -> std::result::Result<(), String> {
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

/// Strongly-typed `moss-image` request parsed and validated by [`MossImageApp`].
#[derive(Debug, Clone)]
pub struct MossImageAppRequest {
    pub params: GenerationParams,
    pub extras: MossImageRequestExtras,
}

impl<'de> Deserialize<'de> for MossImageAppRequest {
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
        check_moss_image_retired_fields(&sanitized).map_err(serde::de::Error::custom)?;
        let _wire: MossImageWireRequest = serde_json::from_value(sanitized.clone())
            .map_err(serde::de::Error::custom)?;
        let extras =
            MossImageRequestExtras::from_payload(&sanitized, "generate", &StagedInputs::empty())
                .map_err(serde::de::Error::custom)?;
        let mut params = parse_generation_params(
            &sanitized,
            "generate",
            ModelFamily::MossImage,
            "moss-image",
        )
        .map_err(serde::de::Error::custom)?;
        if extras.is_edit() || extras.is_control() {
            if !extras.explicit_steps {
                params.steps = extras.resolved_default_steps();
            }
            if !extras.explicit_guidance {
                params.guidance_scale = extras.resolved_default_guidance();
            }
        }
        if extras.is_control() && params.negative_prompt.trim().is_empty() {
            params.negative_prompt = MOSS_CONTROL_NEGATIVE.to_owned();
        }
        Ok(Self { params, extras })
    }
}

/// `ModelApp` implementation for `moss-image` (`cr-362`).
pub struct MossImageApp;

const MOSS_IMAGE_COMMON_FIELDS: &[&str] = &[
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
    "regions",
    "control",
    "image",
    "init_image",
    "references",
    "reference_images",
    "pictures",
    "strength",
    "denoise",
    "upscale",
    "output_format",
    "profile",
    "attention_backend",
    "attention_kernel",
];

const MOSS_IMAGE_ENTRYPOINTS: &[EntrypointSchema] = &[
    EntrypointSchema {
        name: "generate",
        aliases: &[""],
        fields: MOSS_IMAGE_COMMON_FIELDS,
    },
    EntrypointSchema {
        name: "image",
        aliases: &[],
        fields: MOSS_IMAGE_COMMON_FIELDS,
    },
    EntrypointSchema {
        name: "text_to_image",
        aliases: &[],
        fields: MOSS_IMAGE_COMMON_FIELDS,
    },
    EntrypointSchema {
        name: "edit",
        aliases: &[],
        fields: MOSS_IMAGE_COMMON_FIELDS,
    },
    EntrypointSchema {
        name: "control",
        aliases: &[],
        fields: MOSS_IMAGE_COMMON_FIELDS,
    },
    EntrypointSchema {
        name: "image_to_image",
        aliases: &["img2img"],
        fields: MOSS_IMAGE_COMMON_FIELDS,
    },
    EntrypointSchema {
        name: "upscale",
        aliases: &[],
        fields: MOSS_IMAGE_COMMON_FIELDS,
    },
];

impl ModelApp for MossImageApp {
    const FAMILY: &'static str = "moss-image";
    type Request = MossImageAppRequest;
    type Runner = WarmMossImageRunner;

    fn info() -> AppInfo {
        AppInfo {
            family: Self::FAMILY,
            entrypoints: MOSS_IMAGE_ENTRYPOINTS,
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
        check_moss_image_retired_fields(&normalized)?;
        let _wire: MossImageWireRequest = serde_json::from_value(normalized.clone())
            .map_err(|e| format!("invalid moss-image request: {e}"))?;
        let extras = MossImageRequestExtras::from_payload(&normalized, entrypoint, staged)?;
        let mut params = parse_generation_params(
            &normalized,
            entrypoint,
            ModelFamily::MossImage,
            meta.variant_name,
        )?;
        if extras.is_edit() || extras.is_control() {
            if !extras.explicit_steps {
                params.steps = extras.resolved_default_steps();
            }
            if !extras.explicit_guidance {
                params.guidance_scale = extras.resolved_default_guidance();
            }
        }
        if extras.is_control() && params.negative_prompt.trim().is_empty() {
            params.negative_prompt = MOSS_CONTROL_NEGATIVE.to_owned();
        }
        if matches!(meta.output_schema, Some(OutputSchema::Single(_))) && params.num_images > 1 {
            return Err(format!(
                "entrypoint {:?} declares a single-image output schema and cannot return num_images={}",
                entrypoint, params.num_images
            ));
        }
        let adjustments = params.adjustments.clone();
        Ok((MossImageAppRequest { params, extras }, adjustments, None))
    }

    fn resolve_inputs(
        req: &mut Self::Request,
        staged: &StagedInputs,
    ) -> std::result::Result<(), StagedInputError> {
        req.extras.resolve_inputs(staged)
    }

    fn denoise_geometry(req: &Self::Request) -> Option<DenoiseGeometry> {
        let ref_count = (req.extras.references.len() + req.extras.controls.len()) as u32;
        Some(
            DenoiseGeometry::image(req.params.width, req.params.height)
                .with_text_tokens(flux_2::FLUX2_MAX_TEXT_TOKENS)
                .with_reference_tokens(crate::server::estimate_reference_tokens(
                    req.params.width,
                    req.params.height,
                    ref_count,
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
            Value::from(req.extras.references.len()),
        );
        if !req.extras.controls.is_empty() {
            features.insert(
                "control_count".into(),
                Value::from(req.extras.controls.len()),
            );
        }
        if !req.extras.regions.is_empty() {
            features.insert("region_count".into(), Value::from(req.extras.regions.len()));
        }
        if req.extras.has_edit_target {
            features.insert("edit_preserve".into(), Value::from(true));
        }
        features
    }

    fn key(bind: &AppBinding<'_>, _req: &Self::Request, ctx: &LoadCtx<'_>) -> WarmRunnerKey {
        let vae_source = bind
            .vae_checkpoint
            .as_ref()
            .or_else(|| {
                bind.primary_checkpoint
                    .header()
                    .component("vae")
                    .is_some()
                    .then_some(&bind.primary_checkpoint)
            })
            .unwrap_or(&bind.primary_checkpoint);
        build_moss_image_warm_key(
            ctx.device,
            ctx.vram_budget_bytes,
            &bind.primary_checkpoint.id().sha256,
            &vae_source.id().sha256,
            QuantPolicy::auto(),
        )
    }

    fn load(bind: &AppBinding<'_>, _key: &WarmRunnerKey, ctx: &LoadCtx<'_>) -> Result<Self::Runner> {
        #[cfg(feature = "cuda")]
        {
            let vae_source = bind
                .vae_checkpoint
                .clone()
                .or_else(|| {
                    bind.primary_checkpoint
                        .header()
                        .component("vae")
                        .is_some()
                        .then(|| Arc::clone(&bind.primary_checkpoint))
                })
                .ok_or_else(|| {
                    Error::Config(
                        "MOSS-Image checkpoint is missing required `vae` component and no companion VAE binding was provided in Load.models"
                            .into(),
                    )
                })?;

            let dit_comp = bind
                .primary_checkpoint
                .component("transformer")
                .map_err(|e| Error::Weights(e.to_string()))?;
            let dit_cfg = MossImageConfig::from_component(dit_comp)
                .map_err(|e| Error::Config(e.to_string()))?;

            let engine = Engine::cuda(
                EngineConfig::new()
                    .with_device(ctx.device)
                    .with_sidecar_path(ctx.sidecar_path)
                    .with_optional_vram_budget_bytes(ctx.vram_cap_bytes),
            )?;
            let dit_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                Arc::clone(&bind.primary_checkpoint),
                "transformer",
                QuantPolicy::auto(),
            )?
            .with_vram_budget(engine.vram_budget_bytes(), 512 * 1024 * 1024);
            let transformer = MOSSImageTransformer::load(dit_cfg, &dit_loader)?;
            let vae = MossVae::from_checkpoint(Arc::clone(&engine), vae_source)?;

            // Leave `start_denoise_override` unset so each request's `StartFrame`
            // `ReferenceMedia.weight` supplies its exact `extras.denoise` without leaking across
            // cached invocations.
            let pipeline =
                MossImagePipeline::new(Arc::clone(&engine), transformer, true).with_vae(vae);
            Ok(WarmMossImageRunner {
                pipeline,
                active_adapters: Vec::new(),
                engine,
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (bind, ctx);
            Err(Error::Unsupported(
                "MOSS-Image requires a CUDA build (`cozy-runtime --features cuda`)".into(),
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
            // `moss-image/generate` & `moss-image/image` declare `edit_lora` (and control LoRAs)
            // as `weights: true` (`Weights`) slots delivered per-invoke in `Invoke.sources`.
            let source_slots = bind.open_invoke_source_checkpoints()?;
            let lora_slots = extract_moss_image_lora_slots_for_request(
                &bind.primary_checkpoint,
                &req.extras,
                bind.active_slots()
                    .chain(source_slots.iter().map(|(k, ck)| (k.as_str(), ck))),
            );
            let request_id = ctx.request_id().to_owned();
            if req.extras.is_edit() && lora_slots.is_empty() {
                tracing::warn!(
                    request_id,
                    references = req.extras.references.len(),
                    "MOSS-Image edit mode running without an active edit_lora slot; reference conditioning requires chinoll/moss-image-edit"
                );
            }
            let requested_adapters = moss_image_adapter_keys(&lora_slots);
            if runner.active_adapters != requested_adapters {
                let t_swap = Instant::now();
                let lora_set = load_moss_image_lora_set(&lora_slots)?;
                runner.pipeline.set_loras(lora_set);
                runner.active_adapters = requested_adapters;
                tracing::info!(
                    lora_slots = lora_slots.len(),
                    swap_ms = t_swap.elapsed().as_secs_f64() * 1000.0,
                    "MOSS-Image hot-swapped runtime LoraSet on warm base runner (0 base weight reload)"
                );
            }

            let llm_cfg = ctx
                .llm_cfg()
                .ok_or_else(|| Error::Config("MOSS-Image RunCtx missing llm_cfg".into()))?
                .clone();
            let llm_cache = ctx.llm_cache();
            let _incoming_engine_guard = llm_cache
                .map(|cache| cache.register_incoming_engine_scoped(Arc::clone(&runner.engine)));

            let cancel_flag = ctx.cancel_token();
            let (images, rewritten_prompt, cancelled, peak_vram_bytes) =
                execute_moss_image_with_pipeline(
                    &request_id,
                    Arc::clone(&runner.engine),
                    &mut runner.pipeline,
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
            let final_prompt = rewritten_prompt.unwrap_or(req.params.prompt);
            let (out_w, out_h) = images
                .first()
                .map_or((req.params.width, req.params.height), |img| {
                    (img.width, img.height)
                });
            let references = crate::media_io::bound_references(req.extras.references.iter().map(|(_, src)| src), req.extras.has_edit_target)?;
            Ok(AppOutputs::GeneratedImages {
                images,
                format: req.extras.output_format,
                prompt: final_prompt,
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
                "MOSS-Image requires a CUDA build (`cozy-runtime --features cuda`)".into(),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use serde_json::json;

    use super::*;

    #[test]
    fn moss_image_request_validation_layout_and_missing_conditioning_refusal() {
        let extras = MossImageRequestExtras::from_payload(
            &json!({
                "regions": [{
                    "box_norm": [0.0, 0.0, 0.5, 0.5],
                    "prompt": "red lantern",
                    "text": null
                }],
                "output_format": "webp"
            }),
            "generate",
            &StagedInputs::empty(),
        )
        .unwrap();
        assert_eq!(extras.regions.len(), 1);
        assert_eq!(extras.output_format, ImageFormat::Webp);

        // Verify the exact `moss-image.json` wire key `"box"` also deserializes cleanly into
        // `LayoutRegion::box_norm` and compiles to valid MOSS layout JSON.
        let wire_extras = MossImageRequestExtras::from_payload(
            &json!({
                "regions": [{
                    "box": [0.1, 0.2, 0.8, 0.9],
                    "prompt": "cobalt vase",
                    "text": "MOSS"
                }]
            }),
            "image",
            &StagedInputs::empty(),
        )
        .unwrap();
        assert_eq!(wire_extras.regions.len(), 1);
        assert_eq!(wire_extras.regions[0].box_norm, [0.1, 0.2, 0.8, 0.9]);
        assert_eq!(wire_extras.regions[0].text.as_deref(), Some("MOSS"));
        let compiled_wire =
            compile_layout_prompt("Studio still life", &wire_extras.regions, 1024, 1024).unwrap();
        assert!(compiled_wire.contains("\"cobalt vase\""));
        assert!(compiled_wire.contains("\"MOSS\""));

        // Refuses silent fallback when no cozy-llama socket or precomputed file is set.
        assert!(
            prepare_moss_image_conditioning_cached(
                "missing llm",
                32,
                &LlmClientConfig::default(),
                None,
                None,
            )
            .is_err()
        );
    }

    #[test]
    fn extract_moss_image_lora_slots_handles_edit_lora_caller_lora_and_composed_views() {
        use strassen_components::fixture::f32_to_bf16_bytes;
        use tensorfs::format::{
            Body, ClassRef, Component, Config, Dtype as TfDtype, Header, Location, Metadata,
            Tensor as TfTensor,
        };
        use tensorfs::store::Store;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();

        let (d, r) = (8usize, 2usize);
        let mut chunk = Vec::new();
        let mut push_bf16 = |vals: &[f32]| -> (u64, u64) {
            let rem = chunk.len() % 4096;
            if rem != 0 {
                chunk.resize(chunk.len() + (4096 - rem), 0);
            }
            let off = chunk.len() as u64;
            let raw = f32_to_bf16_bytes(vals);
            chunk.extend_from_slice(&raw);
            (off, raw.len() as u64)
        };
        let (base_off, base_len) = push_bf16(&vec![0.1_f32; d * d]);
        let (a_off, a_len) = push_bf16(&vec![0.5_f32; r * d]);
        let (b_off, b_len) = push_bf16(&vec![-0.25_f32; d * r]);
        let obj = store.put_bytes(&chunk).unwrap();

        let make_ck = |comp: Component| -> Arc<Checkpoint> {
            let hdr = Header::new(vec![obj.clone()], None, vec![comp], Metadata::new()).unwrap();
            let r = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
            Arc::new(store.checkpoint_by_digest(&r.sha256).unwrap())
        };

        let primary_ck = make_ck(Component {
            name: "transformer".into(),
            class: ClassRef::new("moss.dit", "1", "MOSSImageTransformer"),
            config: Config::default(),
            tensors: vec![TfTensor {
                key: "layers.0.proj.q.weight".into(),
                dtype: TfDtype::BF16,
                shape: vec![d as u64, d as u64],
                body: Body::Data(Location {
                    chunk: 0,
                    offset: base_off,
                    length: base_len,
                }),
            }],
            assets: BTreeMap::new(),
            ..Default::default()
        });

        let mut edit_cfg = Config::new();
        edit_cfg.insert("lora_alpha".into(), json!(8.0));
        let edit_lora_ck = make_ck(Component {
            name: "transformer".into(),
            class: ClassRef::new("moss.lora", "1", "MossEditLora"),
            config: edit_cfg,
            tensors: vec![
                TfTensor {
                    key: "layers.0.proj.q.lora_A.weight".into(),
                    dtype: TfDtype::BF16,
                    shape: vec![r as u64, d as u64],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: a_off,
                        length: a_len,
                    }),
                },
                TfTensor {
                    key: "layers.0.proj.q.lora_B.weight".into(),
                    dtype: TfDtype::BF16,
                    shape: vec![d as u64, r as u64],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: b_off,
                        length: b_len,
                    }),
                },
            ],
            assets: BTreeMap::new(),
            ..Default::default()
        });

        let caller_lora_ck = make_ck(Component {
            name: "transformer".into(),
            class: ClassRef::new("moss.lora", "1", "CallerLora"),
            config: Config::default(),
            tensors: vec![
                TfTensor {
                    key: "layers.0.proj.k.lora_A.weight".into(),
                    dtype: TfDtype::BF16,
                    shape: vec![r as u64, d as u64],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: a_off,
                        length: a_len,
                    }),
                },
                TfTensor {
                    key: "layers.0.proj.k.lora_B.weight".into(),
                    dtype: TfDtype::BF16,
                    shape: vec![d as u64, r as u64],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: b_off,
                        length: b_len,
                    }),
                },
            ],
            assets: BTreeMap::new(),
            ..Default::default()
        });

        // Verify `is_optional_companion_slot("edit_lora")` is indeed `true`, and yet
        // `extract_moss_image_lora_slots` explicitly selects it ONLY when `is_edit == true`.
        assert!(crate::server::is_optional_companion_slot("edit_lora"));

        let bound = [
            ("model", &primary_ck),
            ("generate.models.edit_lora", &edit_lora_ck),
            ("style_lora", &caller_lora_ck),
            ("control_canny", &caller_lora_ck),
        ];

        // Plain T2I (`is_edit == false`): excludes `edit_lora` and `control_canny`, keeps `style_lora`.
        let t2i_slots = extract_moss_image_lora_slots(&primary_ck, false, bound);
        assert_eq!(t2i_slots.len(), 1);
        assert_eq!(t2i_slots[0].0, "style_lora");
        assert!((t2i_slots[0].2 - 1.0).abs() < 1e-6);

        // Edit mode (`is_edit == true`): includes BOTH `edit_lora` AND `style_lora`, skips `control_canny`.
        let edit_slots = extract_moss_image_lora_slots(&primary_ck, true, bound);
        assert_eq!(edit_slots.len(), 2);
        assert_eq!(edit_slots[0].0, "generate.models.edit_lora");
        assert_eq!(edit_slots[1].0, "style_lora");

        let edit_set = load_moss_image_lora_set(&edit_slots).unwrap();
        assert_eq!(edit_set.len(), 2);
        assert_eq!(edit_set.deltas_for("layers.0.proj.q").len(), 1);
        assert_eq!(edit_set.deltas_for("layers.0.proj.k").len(), 1);
        assert!(load_moss_image_lora_set(&[]).unwrap().is_empty());

        // Composed adapter view (`model_adapters.json`) on `primary_checkpoint` is detected too.
        let graph = json!({
            "adapters": [{"ref": "user/composed", "scale": 0.75, "component": "transformer"}],
            "layers": [{
                "component": "transformer",
                "target": "layers.0.proj.v",
                "adapter": "adapter_0",
                "rank": r,
                "alpha": 4.0,
                "strength": 0.75
            }]
        });
        let graph_obj = store.put_bytes(&serde_json::to_vec(&graph).unwrap()).unwrap();
        let mut comp_assets = BTreeMap::new();
        comp_assets.insert(COMPOSED_ADAPTER_GRAPH_ASSET.to_owned(), graph_obj);
        let composed_ck = make_ck(Component {
            name: "transformer".into(),
            class: ClassRef::new("moss.dit", "1", "MOSSImageTransformer"),
            config: Config::default(),
            tensors: vec![
                TfTensor {
                    key: "layers.0.proj.v.lora_A.adapter_0.weight".into(),
                    dtype: TfDtype::BF16,
                    shape: vec![r as u64, d as u64],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: a_off,
                        length: a_len,
                    }),
                },
                TfTensor {
                    key: "layers.0.proj.v.lora_B.adapter_0.weight".into(),
                    dtype: TfDtype::BF16,
                    shape: vec![d as u64, r as u64],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: b_off,
                        length: b_len,
                    }),
                },
            ],
            assets: comp_assets,
            ..Default::default()
        });
        let composed_slots = extract_moss_image_lora_slots(
            &composed_ck,
            true,
            [("model", &composed_ck), ("edit_lora", &edit_lora_ck)],
        );
        assert_eq!(composed_slots.len(), 2);
        assert_eq!(composed_slots[0].0, "__composed_view__");
        assert_eq!(composed_slots[1].0, "edit_lora");
        let composed_set = load_moss_image_lora_set(&composed_slots).unwrap();
        assert_eq!(composed_set.len(), 2);
        assert_eq!(composed_set.deltas_for("layers.0.proj.v").len(), 1);
        assert_eq!(composed_set.deltas_for("layers.0.proj.q").len(), 1);
    }

    #[test]
    fn moss_image_edit_extras_preserves_keys_defaults_and_max_references() {
        let extras = MossImageRequestExtras::from_payload(
            &json!({
                "prompt": {
                    "text": "Put <cat.1> on <sofa.2>",
                    "references": [
                        {"key": "cat.1", "type": "image", "file": "cat_ref"},
                        {"key": "sofa.2", "type": "image", "file": "sofa_ref"}
                    ]
                },
                "megapixels": "1.5"
            }),
            "generate",
            &StagedInputs::empty(),
        )
        .unwrap();
        assert!(extras.is_edit());
        assert_eq!(extras.references.len(), 2);
        assert_eq!(extras.references[0].0, "cat.1");
        assert_eq!(extras.references[1].0, "sofa.2");
        assert!(!extras.explicit_steps);
        assert!(!extras.explicit_guidance);
        assert!(!extras.explicit_dimensions);
        assert_eq!(extras.megapixels, Some(1.5));
        assert_eq!(extras.resolved_default_steps(), 30);
        assert_eq!(extras.resolved_default_guidance(), 4.0);
        // Owner decision (2026-12-18): MOSS-Image defaults to 4.0 MP (`2736×1536` for 16:9).
        assert_eq!(
            MossImageRequestExtras::resolve_edit_dimensions(1920, 1080, None).unwrap(),
            (2736, 1536)
        );
        assert_eq!(
            MossImageRequestExtras::resolve_edit_dimensions(1920, 1080, Some(1.0)).unwrap(),
            (1360, 768)
        );
        // Plain reference-only (`is_edit() == true`, `has_edit_target == false`) keeps neutral 1:1
        // aspect ratio rather than inheriting reference 1's 16:9 shape (Owner decision 2026-12-17).
        assert!(!extras.has_edit_target);
        let (pw, ph) = extras
            .resolve_effective_dimensions(1024, 1024, Some((1920, 1080)), None, None)
            .unwrap();
        assert_eq!(pw, ph, "plain reference-only must stay neutral 1:1, got {pw}x{ph}");

        // Explicit `<edit:name>` (`role: "edit"`) inherits the edit target's 16:9 aspect ratio.
        let edit_extras = MossImageRequestExtras::from_payload(
            &json!({
                "prompt": {
                    "text": "recolor image 1",
                    "references": [{"key": "cat.1", "type": "image", "file": "cat_ref", "role": "edit"}]
                }
            }),
            "generate",
            &StagedInputs::empty(),
        )
        .unwrap();
        assert!(edit_extras.has_edit_target);
        let (ew, eh) = edit_extras
            .resolve_effective_dimensions(1024, 1024, Some((1920, 1080)), None, None)
            .unwrap();
        assert!(ew > eh, "edit target must inherit 16:9 landscape, got {ew}x{eh}");

        // Exceeding MOSS_MAX_REFERENCES (10) is rejected loudly.
        let too_many_refs = json!({
            "references": ["r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10"]
        });
        assert!(
            MossImageRequestExtras::from_payload(&too_many_refs, "generate", &StagedInputs::empty()).is_err()
        );
    }

    #[test]
    fn extract_moss_image_lora_slots_selects_chinoll_edit_lora_in_model_component() {
        use strassen_components::fixture::f32_to_bf16_bytes;
        use tensorfs::format::{
            Body, ClassRef, Component, Config, Dtype as TfDtype, Header, Location, Metadata,
            Tensor as TfTensor,
        };
        use tensorfs::store::Store;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();

        let (d, r) = (8usize, 2usize);
        let mut chunk = Vec::new();
        let mut push_bf16 = |vals: &[f32]| -> (u64, u64) {
            let rem = chunk.len() % 4096;
            if rem != 0 {
                chunk.resize(chunk.len() + (4096 - rem), 0);
            }
            let off = chunk.len() as u64;
            let raw = f32_to_bf16_bytes(vals);
            chunk.extend_from_slice(&raw);
            (off, raw.len() as u64)
        };
        let (base_off, base_len) = push_bf16(&vec![0.1_f32; d * d]);
        let (a_off, a_len) = push_bf16(&vec![0.25_f32; r * d]);
        let (b_off, b_len) = push_bf16(&vec![-0.5_f32; d * r]);
        let obj = store.put_bytes(&chunk).unwrap();

        let make_ck = |comp: Component| -> Arc<Checkpoint> {
            let hdr = Header::new(vec![obj.clone()], None, vec![comp], Metadata::new()).unwrap();
            let rf = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
            Arc::new(store.checkpoint_by_digest(&rf.sha256).unwrap())
        };

        let primary_ck = make_ck(Component {
            name: "transformer".into(),
            class: ClassRef::new("moss.dit", "1", "MOSSImageTransformer"),
            config: Config::default(),
            tensors: vec![TfTensor {
                key: "layers.0.proj.q.weight".into(),
                dtype: TfDtype::BF16,
                shape: vec![d as u64, d as u64],
                body: Body::Data(Location {
                    chunk: 0,
                    offset: base_off,
                    length: base_len,
                }),
            }],
            assets: BTreeMap::new(),
            ..Default::default()
        });

        // Exact `chinoll/moss-image-edit@0.1.0` component shape: ONLY `"model"` (no `"transformer"`!).
        let mut edit_cfg = Config::new();
        edit_cfg.insert("format".into(), json!("moss-edit-lora"));
        edit_cfg.insert("lora_alpha".into(), json!(64.0));
        edit_cfg.insert("r".into(), json!(64));
        let chinoll_edit_lora_ck = make_ck(Component {
            name: "model".into(),
            class: ClassRef::new("", "", ""),
            config: edit_cfg,
            tensors: vec![
                TfTensor {
                    key: "layers.0.proj.q.lora_A.weight".into(),
                    dtype: TfDtype::BF16,
                    shape: vec![r as u64, d as u64],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: a_off,
                        length: a_len,
                    }),
                },
                TfTensor {
                    key: "layers.0.proj.q.lora_B.weight".into(),
                    dtype: TfDtype::BF16,
                    shape: vec![d as u64, r as u64],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: b_off,
                        length: b_len,
                    }),
                },
            ],
            assets: BTreeMap::new(),
            ..Default::default()
        });

        let bound = [
            ("image.models.model", &primary_ck),
            ("image.models.edit_lora", &chinoll_edit_lora_ck),
        ];

        // Edit mode MUST select `image.models.edit_lora` even when its tensors live in `"model"`.
        let edit_slots = extract_moss_image_lora_slots(&primary_ck, true, bound);
        assert_eq!(edit_slots.len(), 1);
        assert_eq!(edit_slots[0].0, "image.models.edit_lora");

        let lora_set = load_moss_image_lora_set(&edit_slots).unwrap();
        assert_eq!(lora_set.len(), 1);
        let deltas = lora_set.deltas_for("layers.0.proj.q");
        assert_eq!(deltas.len(), 1);
        assert!((deltas[0].effective_scale - (64.0 / r as f32)).abs() < 1e-5);

        // Plain T2I mode (`is_edit == false`) MUST still exclude `edit_lora`.
        assert!(extract_moss_image_lora_slots(&primary_ck, false, bound).is_empty());

        // Canvas `image` entrypoint payload with `instructions.references` parses keys and rewrites `<key>`.
        let canvas_payload = json!({
            "instructions": {
                "text": "<img_7312>  <img_7311> create a character sheet",
                "references": [
                    {"key": "img_7312", "type": "image", "file": "img_7312_ref"},
                    {"key": "img_7311", "type": "image", "file": "img_7311_ref"}
                ]
            },
            "seed": 1880017548
        });
        let extras = MossImageRequestExtras::from_payload(&canvas_payload, "image", &StagedInputs::empty())
            .expect("canvas image payload with instructions.references must parse");
        assert!(extras.is_edit());
        assert_eq!(extras.references.len(), 2);
        assert_eq!(extras.resolved_default_steps(), 30);
        assert_eq!(extras.resolved_default_guidance(), 4.0);
    }

    #[test]
    fn moss_image_upscale_i2i_denoise_megapixels_and_prompt_parity() {
        let empty = StagedInputs::empty();

        // 1. `upscale` entrypoint defaults `denoise = 0.4`, `megapixels = 4.0`, and `MOSS_UPSCALE_PROMPT`.
        let up = MossImageRequestExtras::from_payload(
            &json!({"image": "img_ref"}),
            "upscale",
            &empty,
        )
        .unwrap();
        assert!(up.upscale);
        assert!((up.denoise - MOSS_DEFAULT_UPSCALE_DENOISE).abs() < 1e-9);
        assert_eq!(up.megapixels, Some(4.0));
        assert_eq!(resolve_moss_effective_prompt("", &up), MOSS_UPSCALE_PROMPT);
        assert_eq!(resolve_moss_effective_prompt("custom detail", &up), "custom detail");

        // 2. `image_to_image` entrypoint defaults `denoise/strength = 0.75` and preserves `megapixels`.
        let i2i = MossImageRequestExtras::from_payload(
            &json!({"image": "img_ref", "megapixels": 2}),
            "image_to_image",
            &empty,
        )
        .unwrap();
        assert!(!i2i.upscale);
        assert!((i2i.denoise - MOSS_DEFAULT_I2I_STRENGTH).abs() < 1e-9);
        assert_eq!(i2i.megapixels, Some(2.0));

        // 3. Standard T2I keeps `denoise = 1.0` and honors `megapixels`.
        let t2i = MossImageRequestExtras::from_payload(
            &json!({"prompt": "ceramic vase", "megapixels": 2}),
            "generate",
            &empty,
        )
        .unwrap();
        assert!(!t2i.upscale);
        assert!((t2i.denoise - 1.0).abs() < 1e-9);
        assert_eq!(t2i.megapixels, Some(2.0));
        assert_eq!(resolve_moss_size(1, 1, 2.0).unwrap(), (1456, 1456));
        assert_eq!(resolve_moss_size(1, 1, 4.0).unwrap(), (2048, 2048));
    }

    #[test]
    fn moss_image_control_maps_route_to_control_endpoint_and_bind_control_lora_slots() {
        use moss_image::MossEndpoint;
        use strassen_components::fixture::f32_to_bf16_bytes;
        use tensorfs::format::{
            Body, ClassRef, Component, Config, Dtype as TfDtype, Header, Location, Metadata,
            Tensor as TfTensor,
        };
        use tensorfs::store::Store;

        let mut staged = StagedInputs::empty();
        staged.insert("control.0.image", PathBuf::from("/spool/depth.png"));

        // 1. Parse `control[]` depth map with strength 0.85; inactive strength=0 entry ignored.
        let extras = MossImageRequestExtras::from_payload(
            &json!({
                "prompt": "brutalist concrete gallery",
                "control": [
                    { "kind": "depth", "image": "control.0.image", "strength": 0.85 },
                    { "kind": "canny", "image": "control.0.image", "strength": 0.0 }
                ]
            }),
            "generate",
            &staged,
        )
        .unwrap();
        assert!(extras.is_control());
        assert!(!extras.is_edit());
        assert_eq!(extras.controls.len(), 1);
        assert_eq!(extras.controls[0].kind, MossControlKind::Depth);
        assert!((extras.controls[0].strength - 0.85).abs() < 1e-6);
        assert_eq!(extras.resolved_default_steps(), MOSS_CONTROL_DEFAULT_STEPS);
        assert!(
            (extras.resolved_default_guidance() - MOSS_CONTROL_DEFAULT_GUIDANCE).abs() < 1e-6
        );
        assert_eq!(extras.resolved_negative_prompt(""), MOSS_CONTROL_NEGATIVE);
        assert_eq!(extras.resolved_negative_prompt("   "), MOSS_CONTROL_NEGATIVE);
        assert_eq!(extras.resolved_negative_prompt("blurry"), "blurry");

        // Verify `MossImageApp::parse_request` populates control defaults (30 steps, CFG 4.0,
        // `MOSS_CONTROL_NEGATIVE`) and honors explicit overrides.
        let meta = PrepareMeta {
            application: "moss_image:app",
            variant_name: "moss-image",
            block_count: 1,
            residency_mode: None,
            output_schema: None,
        };
        let (ctrl_req, _, _) = MossImageApp::parse_request(
            "generate",
            &json!({
                "prompt": "brutalist concrete gallery",
                "control": [{ "kind": "pose", "image": "control.0.image" }]
            }),
            &staged,
            &meta,
        )
        .unwrap();
        assert_eq!(ctrl_req.params.steps, MOSS_CONTROL_DEFAULT_STEPS);
        assert!(
            (ctrl_req.params.guidance_scale - MOSS_CONTROL_DEFAULT_GUIDANCE).abs() < 1e-6
        );
        assert_eq!(ctrl_req.params.negative_prompt, MOSS_CONTROL_NEGATIVE);

        let (ctrl_override_req, _, _) = MossImageApp::parse_request(
            "generate",
            &json!({
                "prompt": "brutalist concrete gallery",
                "steps": 24,
                "guidance": 3.5,
                "negative_prompt": "custom neg",
                "control": [{ "kind": "pose", "image": "control.0.image" }]
            }),
            &staged,
            &meta,
        )
        .unwrap();
        assert_eq!(ctrl_override_req.params.steps, 24);
        assert!((ctrl_override_req.params.guidance_scale - 3.5).abs() < 1e-6);
        assert_eq!(ctrl_override_req.params.negative_prompt, "custom neg");

        // 2. Verify `MossImagePipeline::resolve_endpoint` chooses `MossEndpoint::Control`!
        let mut gen_req = MossImageGenerateRequest::text_to_image(1024, 1024, 30);
        gen_req.references.push(ReferenceMedia::image(
            extras.controls[0].kind.reference_role(),
            vec![0u8; 16 * 16 * 3],
            16,
            16,
        ));
        assert_eq!(
            MossImagePipeline::resolve_endpoint(&gen_req),
            MossEndpoint::Control
        );

        // 3. Verify `extract_moss_image_lora_slots_for_request` binds `depth` at strength 0.85,
        //    skips inactive `canny`, and excludes `edit_lora` while controls are active.
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();
        let (d, r) = (8usize, 2usize);
        let mut chunk = Vec::<u8>::new();
        let mut push_bf16 = |vals: &[f32]| -> (u64, u64) {
            let rem = chunk.len() % 4096;
            if rem != 0 {
                chunk.resize(chunk.len() + (4096 - rem), 0);
            }
            let off = chunk.len() as u64;
            let raw = f32_to_bf16_bytes(vals);
            chunk.extend_from_slice(&raw);
            (off, raw.len() as u64)
        };
        let (base_off, base_len) = push_bf16(&vec![0.0_f32; d * d]);
        let (a_off, a_len) = push_bf16(&vec![0.1_f32; r * d]);
        let (b_off, b_len) = push_bf16(&vec![0.2_f32; d * r]);
        let obj = store.put_bytes(&chunk).unwrap();
        let make_ck = |comp: Component| -> Arc<Checkpoint> {
            let hdr = Header::new(vec![obj.clone()], None, vec![comp], Metadata::new()).unwrap();
            let rf = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
            Arc::new(store.checkpoint_by_digest(&rf.sha256).unwrap())
        };
        let primary_ck = make_ck(Component {
            name: "transformer".into(),
            class: ClassRef::new("moss.dit", "1", "MOSSImageTransformer"),
            config: Config::default(),
            tensors: vec![TfTensor {
                key: "layers.0.proj.q.weight".into(),
                dtype: TfDtype::BF16,
                shape: vec![d as u64, d as u64],
                body: Body::Data(Location { chunk: 0, offset: base_off, length: base_len }),
            }],
            assets: BTreeMap::new(),
            ..Default::default()
        });
        let make_lora_ck = |tag: &str| {
            let mut cfg = Config::new();
            cfg.insert("format".into(), json!("moss-edit-lora"));
            cfg.insert("lora_alpha".into(), json!(4.0));
            cfg.insert("r".into(), json!(2));
            cfg.insert("tag".into(), json!(tag));
            make_ck(Component {
                name: "model".into(),
                class: ClassRef::new("", "", ""),
                config: cfg,
                tensors: vec![
                    TfTensor {
                        key: "layers.0.proj.q.lora_A.weight".into(),
                        dtype: TfDtype::BF16,
                        shape: vec![r as u64, d as u64],
                        body: Body::Data(Location { chunk: 0, offset: a_off, length: a_len }),
                    },
                    TfTensor {
                        key: "layers.0.proj.q.lora_B.weight".into(),
                        dtype: TfDtype::BF16,
                        shape: vec![d as u64, r as u64],
                        body: Body::Data(Location { chunk: 0, offset: b_off, length: b_len }),
                    },
                ],
                assets: BTreeMap::new(),
                ..Default::default()
            })
        };
        let depth_ck = make_lora_ck("depth");
        let canny_ck = make_lora_ck("canny");
        let edit_ck = make_lora_ck("edit");

        let bound = [
            ("generate.models.model", &primary_ck),
            ("generate.models.depth", &depth_ck),
            ("generate.models.canny", &canny_ck),
            ("generate.models.edit_lora", &edit_ck),
        ];
        let active = extract_moss_image_lora_slots_for_request(&primary_ck, &extras, bound);
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].0, "generate.models.depth");
        assert!((active[0].2 - 0.85).abs() < 1e-6);

        // 4. Unsupported control kind fails loudly.
        assert!(
            MossImageRequestExtras::from_payload(
                &json!({"control": [{"kind": "normal_map", "image": "control.0.image"}]}),
                "generate",
                &staged,
            )
            .is_err()
        );
    }
}
