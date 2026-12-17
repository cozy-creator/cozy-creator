//! Real prompt-conditioned FLUX.2 handler (`xs-238` Track E).
//!
//! Wires `cozy-runtime`'s `ModelFamily::Flux2` execution to:
//! - Live `cozy-llama` IPC hidden-state extraction via [`crate::llm_client`]
//!   (`Flux2EncoderProfile::Dev` -> Mistral-Small-3.2 `[9, 19, 29]` `[1, 512, 15360]`;
//!   `Flux2EncoderProfile::Klein9B` -> Qwen3 `[8, 17, 26]` `[1, 512, 12288]`;
//!   `Flux2EncoderProfile::Klein4B` -> Qwen3 `[8, 17, 26]` `[1, 512, 7680]`)
//!   or precomputed `.safetensors` override (refusing silent fallback to random embeddings!).
//! - [`sdxl::vae::VaeDecoder`] (`AutoencoderKLFlux2`) + [`sdxl::vae::check_finite_rgb`] integrity
//!   gate + [`sdxl::png::encode_png_rgb`].

use std::any::Any;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::Deserialize;
use strassen_media::image::{encode_png_rgba_auto, f32_chw_to_rgba_u8};
#[cfg(any(feature = "cuda", feature = "metal"))]
use sdxl::vae::VaeConfig;
use sdxl::vae::{VaeDecoder, VaeTileConfig, check_finite_rgb, flux2_unpatchify_bn_f32};
use strassen::adapter::{
    AttentionBackend, InferenceProfile, LoraSet, QuantPolicy, parse_lora_key,
};
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::internal::weights::COMPOSED_ADAPTER_GRAPH_ASSET;
use crate::dispatch::ModelFamily;
use strassen::{DenoiseGeometry, Error, Result};
use serde_json::{Value, json};
use tensorfs::store::Checkpoint;

use crate::edit_frame::{
    EditFrame, aspect_ratio_mismatches, prepare_edit_frame, resolve_effective_edit_frame,
};
use crate::llm_client::{
    ExtractedHiddenStates, Flux2EncoderProfile, LlmClientConfig, LlmHiddenStateQuery,
    SharedLlmClientCache, resolve_flux2_text_embeds_cached,
};
use crate::media_io::{
    ImageFormat, ImageInputSource, StagedInputError, StagedInputs, parse_reference_role_field,
    record_edit_reference_index,
};
#[cfg(any(feature = "cuda", feature = "metal"))]
use crate::media_io::{encode_rgba_with_format, maybe_preserve_edit_rgba8_masked};
use crate::model_app::{
    AppBinding, AppInfo, AppOutputs, EntrypointSchema, LoadCtx, ModelApp, PrepareMeta, RunCtx,
    Runner,
};
use crate::sdxl_app::upload_nchw_for_vae;
use crate::server::{GenerationParams, OutputSchema, parse_generation_params};
use crate::warm_cache::{SharedVaeKey, WarmAdapterKey, WarmRunnerKey};

#[cfg(any(feature = "cuda", feature = "metal"))]
use std::io::Write;
#[cfg(any(feature = "cuda", feature = "metal"))]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(any(feature = "cuda", feature = "metal"))]
use std::time::Instant;

#[cfg(any(feature = "cuda", feature = "metal"))]
use crate::server::{GeneratedImage, send_progress_frame};
#[cfg(any(feature = "cuda", feature = "metal"))]
use crate::warm_cache::{SharedFlux2VaeCache, SharedFlux2VaeEntry};

/// Fetch and validate real FLUX.2 prompt embeddings (`[512, 15360|12288|7680]` BF16) via
/// `cozy-llama` IPC (reusing `llm_cache` when provided) or precomputed `.safetensors` override.
pub fn prepare_flux2_conditioning_cached(
    variant_name: &str,
    prompt: &str,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
) -> Result<(Flux2EncoderProfile, ExtractedHiddenStates)> {
    let profile = Flux2EncoderProfile::from_variant_name(variant_name);
    let hs = resolve_flux2_text_embeds_cached(
        llm_cfg,
        llm_cache,
        precomputed_override,
        prompt,
        profile,
    )?;
    if hs.seq_len != profile.target_seq_len() || hs.hidden_dim != profile.hidden_dim() {
        return Err(Error::Config(format!(
            "FLUX.2 ({profile:?}) text embeddings shape [{}, {}] != expected [{}, {}]",
            hs.seq_len,
            hs.hidden_dim,
            profile.target_seq_len(),
            profile.hidden_dim()
        )));
    }
    Ok((profile, hs))
}

/// Convenience wrapper for [`prepare_flux2_conditioning_cached`] without a persistent client cache.
pub fn prepare_flux2_conditioning(
    variant_name: &str,
    prompt: &str,
    llm_cfg: &LlmClientConfig,
    precomputed_override: Option<&Path>,
) -> Result<(Flux2EncoderProfile, ExtractedHiddenStates)> {
    prepare_flux2_conditioning_cached(variant_name, prompt, llm_cfg, None, precomputed_override)
}

/// Default guidance scale for FLUX.2 variants via the authors' recipe table (`cm-003`):
/// - `[klein]` (`4b` / `9b`): `1.0`
/// - `[dev]` Turbo (`turbo == true`): `2.5` (`flux_2::FLUX2_TURBO_DEFAULT_GUIDANCE`)
/// - `[dev]` Base (`turbo == false`): `4.0` (`flux_2::FLUX2_DEV_DEFAULT_GUIDANCE`)
pub fn default_flux2_guidance(variant_name: &str, turbo: bool) -> f32 {
    flux_2::flux2_author_recipe(flux_2::Flux2Variant::from_variant_name(variant_name), turbo)
        .guidance
}

/// Resolve the effective `(turbo, steps, guidance)` for FLUX.2 execution given the bound LoRA
/// slots (`cm-003`):
/// - FLUX.2 Klein 9B/4B always uses its distilled 4-step recipe (`turbo = false`).
/// - FLUX.2 `[dev]` runs Turbo (8 steps, guidance 2.5) only when `turbo == true` AND a Turbo LoRA
///   (or composed adapter view) is bound; without the Turbo LoRA it falls back to the authors'
///   28-step / guidance 4.0 trade-off (never 50 steps and never un-adapted 8-step turbo sigmas).
pub(crate) fn resolve_flux2_effective_sampling(
    variant_name: &str,
    turbo: bool,
    steps: usize,
    guidance_scale: f32,
    lora_slots: &[Flux2LoraSlot],
) -> (bool, usize, f32) {
    let variant = flux_2::Flux2Variant::from_variant_name(variant_name);
    if variant.is_distilled_klein() {
        return (false, steps, guidance_scale);
    }
    let has_turbo_lora = lora_slots.iter().any(|s| {
        s.slot_name == "__composed_view__" || s.slot_name.to_ascii_lowercase().contains("turbo")
    });
    if turbo && !has_turbo_lora {
        let fallback = flux_2::flux2_author_recipe(variant, false);
        let eff_steps = if steps == flux_2::FLUX2_TURBO_DEFAULT_STEPS {
            fallback.steps
        } else {
            steps
        };
        let eff_guidance = if (guidance_scale - flux_2::FLUX2_TURBO_DEFAULT_GUIDANCE).abs() < 1e-6 {
            fallback.guidance
        } else {
            guidance_scale
        };
        tracing::warn!(
            variant = variant_name,
            requested_steps = steps,
            effective_steps = eff_steps,
            effective_guidance = eff_guidance,
            "FLUX.2 [dev] turbo requested without a bound turbo_lora slot; falling back to authors' 28-step non-turbo recipe"
        );
        return (false, eff_steps, eff_guidance);
    }
    (turbo, steps, guidance_scale)
}

/// FLUX.2 request extensions parsed alongside [`crate::server::GenerationParams`]
/// (multi-reference edit images `image`/`images`/`references`, preserved `reference_keys` for
/// `<key>` -> `image N` mention rewriting, `upscale`/`denoise`, and optional precomputed hidden states).
#[derive(Debug, Clone)]
pub struct Flux2RequestExtras {
    pub references: Vec<ImageInputSource>,
    pub reference_keys: Vec<String>,
    /// `true` strictly when an `<edit:name>` (`role == "edit"`) image reference is present on a
    /// non-`upscale` run.
    pub has_edit_target: bool,
    pub denoise: Option<f64>,
    pub upscale: bool,
    /// Optional target output area in binary megapixels (`1024²`), defaulting to `4.0` on `upscale`.
    pub megapixels: Option<f64>,
    /// Whether the request explicitly provided `width`, `height`, or `aspect_ratio`.
    pub explicit_dimensions: bool,
    /// Whether the request explicitly provided `guidance` or `guidance_scale`.
    pub explicit_guidance: bool,
    pub output_format: ImageFormat,
    /// Optional normalized crop/outpaint framing rectangle in source image coordinates.
    pub edit_frame: Option<EditFrame>,
    pub profile: InferenceProfile,
    pub attention_backend: Option<AttentionBackend>,
}

impl Default for Flux2RequestExtras {
    fn default() -> Self {
        Self {
            references: Vec::new(),
            reference_keys: Vec::new(),
            has_edit_target: false,
            denoise: None,
            upscale: false,
            megapixels: None,
            explicit_dimensions: true,
            explicit_guidance: false,
            output_format: ImageFormat::Webp,
            edit_frame: None,
            profile: InferenceProfile::Quality,
            attention_backend: None,
        }
    }
}

/// Resolve the effective `guidance` forwarded to [`flux_2::runner::Flux2BenchConfig`] (cr-356):
/// - FLUX.2 Klein distilled checkpoints have `guidance_embeds == false`: omit guidance (`None`)
///   when unrequested, and fail loudly if the caller explicitly passed a non-1.0 `guidance`.
/// - FLUX.2 `[dev]` (`guidance_embeds == true`) forwards `Some(guidance_scale)`.
pub fn resolve_flux2_guidance_for_variant(
    variant_name: &str,
    explicit_guidance: bool,
    guidance_scale: f32,
) -> std::result::Result<Option<f32>, String> {
    let variant = flux_2::Flux2Variant::from_variant_name(variant_name);
    if variant.is_distilled_klein() {
        if explicit_guidance && (guidance_scale - 1.0).abs() > 1e-6 {
            return Err(format!(
                "FLUX.2 Klein distilled ({variant_name}) has guidance_embeds=false and does not support `guidance`={guidance_scale} (use FLUX.2 [dev] for embedded guidance)"
            ));
        }
        return Ok(None);
    }
    Ok(Some(guidance_scale))
}

/// Preserve the input image's aspect ratio when `width`, `height`, and `aspect_ratio` were omitted:
/// - On `flux-2/upscale`, fits `megapixels` (default `4.0` MP).
/// - On `<edit:name>` edits (`has_edit_target == true`) or explicit `edit_frame`, fits the framed
///   aspect ratio at `megapixels` (defaulting to the framed target's binary megapixels clamped to
///   `1.0..=4.0` MP).
pub fn resolve_flux2_upscale_dimensions(
    params_w: u32,
    params_h: u32,
    extras: &Flux2RequestExtras,
    src_dims: Option<(u32, u32)>,
) -> std::result::Result<(u32, u32), String> {
    if !extras.explicit_dimensions
        && let Some((sw, sh)) = src_dims
    {
        if extras.upscale {
            let (w, h, _warns) = flux_2::fit_canvas_size(sw, sh, extras.megapixels.unwrap_or(4.0))
                .map_err(|e| e.to_string())?;
            return Ok((w, h));
        }
        if extras.has_edit_target || extras.edit_frame.is_some() {
            let (fw, fh) = extras
                .edit_frame
                .map_or((sw, sh), |f| f.framed_dimensions(sw, sh));
            let target_mp = extras.megapixels.unwrap_or_else(|| {
                (f64::from(fw) * f64::from(fh) / (1024.0 * 1024.0)).clamp(1.0, 4.0)
            });
            let (w, h, _warns) =
                flux_2::fit_canvas_size(fw, fh, target_mp).map_err(|e| e.to_string())?;
            return Ok((w, h));
        }
    }
    Ok((params_w, params_h))
}

/// Resolve the effective FLUX.2 prompt text:
/// - When `extras.upscale` is true and `prompt` is empty, substitutes [`flux_2::UPSCALE_PROMPT`].
/// - Otherwise returns `prompt` as already rendered by Calcifer's binder (`xs-253`).
pub fn resolve_flux2_effective_prompt(prompt: &str, extras: &Flux2RequestExtras) -> String {
    if extras.upscale && prompt.trim().is_empty() {
        return flux_2::UPSCALE_PROMPT.to_owned();
    }
    prompt.to_owned()
}

impl Flux2RequestExtras {
    /// Parse FLUX.2 edit references (`image`, `images`, `references`, `reference_images`,
    /// `pictures`) and `denoise` from a request payload.
    pub fn from_payload(
        payload: &Value,
        staged: &StagedInputs,
    ) -> std::result::Result<Self, String> {
        Self::from_payload_with_entrypoint(payload, "", staged)
    }

    /// Parse FLUX.2 extensions honoring the invoked entrypoint (`upscale` defaults `denoise` to
    /// [`flux_2::FLUX2_UPSCALE_DEFAULT_DENOISE`] and falls back to [`flux_2::UPSCALE_PROMPT`]).
    pub fn from_payload_with_entrypoint(
        payload: &Value,
        entrypoint: &str,
        staged: &StagedInputs,
    ) -> std::result::Result<Self, String> {
        let ep_upscale = entrypoint.to_ascii_lowercase().contains("upscale");
        let Some(obj) = payload.as_object() else {
            return Ok(Self {
                denoise: ep_upscale.then_some(flux_2::FLUX2_UPSCALE_DEFAULT_DENOISE),
                upscale: ep_upscale,
                megapixels: ep_upscale.then_some(4.0),
                explicit_dimensions: false,
                ..Self::default()
            });
        };
        let upscale = ep_upscale
            || obj
                .get("upscale")
                .and_then(Value::as_bool)
                .unwrap_or(false);
        let denoise = match obj
            .get("denoise")
            .or_else(|| obj.get("strength"))
            .filter(|v| !v.is_null())
        {
            Some(v) => {
                let d = v
                    .as_f64()
                    .ok_or_else(|| "FLUX.2 `denoise` must be a finite number in (0.0, 1.0]".to_owned())?;
                if !d.is_finite() || d <= 0.0 || d > 1.0 {
                    return Err(format!(
                        "FLUX.2 `denoise` ({d}) must be finite and in (0.0, 1.0]"
                    ));
                }
                Some(d)
            }
            None if upscale => Some(flux_2::FLUX2_UPSCALE_DEFAULT_DENOISE),
            None => None,
        };

        let mut references = Vec::new();
        let mut reference_keys = Vec::new();
        let mut edit_ref_index: Option<usize> = None;
        for key in ["images", "references", "reference_images", "pictures"] {
            if let Some(val) = obj.get(key).filter(|v| !v.is_null()) {
                let arr = val
                    .as_array()
                    .ok_or_else(|| format!("`{key}` must be a JSON array"))?;
                for (i, item) in arr.iter().enumerate() {
                    let role = parse_reference_role_field(item)?;
                    let ref_key = item
                        .as_object()
                        .and_then(|m| {
                            m.get("key")
                                .or_else(|| m.get("name"))
                                .and_then(Value::as_str)
                        })
                        .unwrap_or("")
                        .to_owned();
                    let idx = references.len();
                    record_edit_reference_index(&mut edit_ref_index, idx, role)?;
                    references.push(ImageInputSource::from_json(
                        item,
                        staged,
                        &format!("{key}[{i}]"),
                    )?);
                    reference_keys.push(ref_key);
                }
            }
        }
        if let Some(img_val) = obj.get("image").filter(|v| !v.is_null()) {
            if let Some(arr) = img_val.as_array() {
                for (i, item) in arr.iter().enumerate() {
                    let role = parse_reference_role_field(item)?;
                    let ref_key = item
                        .as_object()
                        .and_then(|m| {
                            m.get("key")
                                .or_else(|| m.get("name"))
                                .and_then(Value::as_str)
                        })
                        .unwrap_or("")
                        .to_owned();
                    let idx = references.len();
                    record_edit_reference_index(&mut edit_ref_index, idx, role)?;
                    references.push(ImageInputSource::from_json(
                        item,
                        staged,
                        &format!("image[{i}]"),
                    )?);
                    reference_keys.push(ref_key);
                }
            } else {
                let role = parse_reference_role_field(img_val)?;
                let idx = references.len();
                record_edit_reference_index(&mut edit_ref_index, idx, role)?;
                references.push(ImageInputSource::from_json(img_val, staged, "image")?);
                reference_keys.push(String::new());
            }
        }
        if let Some(idx) = edit_ref_index
            && idx > 0
        {
            let img = references.remove(idx);
            let key = reference_keys.remove(idx);
            references.insert(0, img);
            reference_keys.insert(0, key);
            edit_ref_index = Some(0);
        }
        if references.is_empty() {
            let mut extracted = crate::media_io::extract_prompt_and_references(obj, staged)?;
            if extracted.promote_edit_to_front() {
                edit_ref_index = Some(0);
            }
            for (k, src) in extracted.image_references {
                reference_keys.push(k);
                references.push(src);
            }
        }
        let has_edit_target = !upscale && edit_ref_index.is_some();
        if references.len() > flux_2::MAX_REFERENCES {
            return Err(format!(
                "FLUX.2 supports at most {} reference images (got {})",
                flux_2::MAX_REFERENCES,
                references.len()
            ));
        }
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
        let explicit_dimensions = obj.get("width").is_some_and(|v| !v.is_null())
            || obj.get("height").is_some_and(|v| !v.is_null())
            || obj
                .get("aspect_ratio")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.trim().is_empty());
        let explicit_guidance = obj
            .get("guidance")
            .or_else(|| obj.get("guidance_scale"))
            .is_some_and(|v| !v.is_null());

        let output_format = match obj.get("output_format").and_then(Value::as_str) {
            Some(s) => ImageFormat::parse(s)?,
            None => ImageFormat::Webp,
        };
        let edit_frame = EditFrame::parse_field(obj)?;
        let (profile, attention_backend) = crate::parse_inference_profile_and_attention(obj)?;
        if let Some(pu_val) = obj.get("prompt_upsampling").filter(|v| !v.is_null()) {
            let enabled = pu_val
                .as_bool()
                .ok_or_else(|| "FLUX.2 `prompt_upsampling` must be a boolean".to_owned())?;
            if enabled {
                return Err(
                    "FLUX.2 does not support built-in `prompt_upsampling: true`; \
                     use the universal prompt enhancer or omit `prompt_upsampling` (or pass `false`)"
                        .to_owned(),
                );
            }
        }
        Ok(Self {
            references,
            reference_keys,
            has_edit_target,
            denoise,
            upscale,
            megapixels,
            explicit_dimensions,
            explicit_guidance,
            output_format,
            edit_frame,
            profile,
            attention_backend,
        })
    }

    /// Resolve any reference asset paths against Engine's staged `Invoke.inputs`.
    pub fn resolve_inputs(
        &mut self,
        staged: &StagedInputs,
    ) -> std::result::Result<(), StagedInputError> {
        for r in &mut self.references {
            r.resolve_inputs(staged)?;
        }
        Ok(())
    }
}

/// Bound TensorFS PEFT LoRA slot resolved from `Load.models` for a FLUX.2 invocation.
#[derive(Debug, Clone)]
pub(crate) struct Flux2LoraSlot {
    pub(crate) slot_name: String,
    pub(crate) checkpoint: Arc<Checkpoint>,
    pub(crate) sha256: String,
}

/// Extract active FLUX.2 PEFT LoRA checkpoint slot(s) from bound `Load.models` slots.
///
/// Detects any non-primary checkpoint whose `"transformer"` or `"model"` component holds PEFT LoRA
/// factors (`*.lora_A.weight` / `*.lora_B.weight`, matching `packages/flux-2/flux_2/turbo.py:22`).
/// Slots whose name contains `"turbo"` (e.g. `"turbo_lora"`) are armed only when `turbo == true` on
/// FLUX.2 `[dev]` (skipped when `turbo == false` or on `[klein]`).
pub(crate) fn extract_flux2_lora_slots<'a>(
    variant_name: &str,
    turbo: bool,
    primary_checkpoint: &Arc<Checkpoint>,
    slots: impl IntoIterator<Item = (&'a str, &'a Arc<Checkpoint>)>,
) -> Vec<Flux2LoraSlot> {
    let is_klein = variant_name.contains("klein");
    let primary_sha = &primary_checkpoint.id().sha256;
    let mut out = Vec::new();
    if primary_checkpoint
        .header()
        .component("transformer")
        .is_some_and(|tf| tf.assets.contains_key(COMPOSED_ADAPTER_GRAPH_ASSET))
    {
        out.push(Flux2LoraSlot {
            slot_name: "__composed_view__".to_owned(),
            checkpoint: Arc::clone(primary_checkpoint),
            sha256: primary_sha.clone(),
        });
    }
    for (slot_name, ck) in slots {
        let leaf = slot_name.rsplit('.').next().unwrap_or(slot_name);
        if Arc::ptr_eq(ck, primary_checkpoint)
            || &ck.id().sha256 == primary_sha
            || matches!(leaf, "full" | "model")
            || crate::server::is_optional_companion_slot(slot_name)
        {
            continue;
        }
        let has_lora_tensors = ["transformer", "model"].into_iter().any(|comp_name| {
            ck.header().component(comp_name).is_some_and(|c| {
                (comp_name == "transformer" && c.assets.contains_key(COMPOSED_ADAPTER_GRAPH_ASSET))
                    || c.tensors.iter().any(|t| parse_lora_key(&t.key).is_some())
            })
        });
        if !has_lora_tensors {
            continue;
        }
        if slot_name.to_ascii_lowercase().contains("turbo") && (!turbo || is_klein) {
            continue;
        }
        out.push(Flux2LoraSlot {
            slot_name: slot_name.to_owned(),
            checkpoint: Arc::clone(ck),
            sha256: ck.id().sha256.clone(),
        });
    }
    out.sort_by(|a, b| {
        a.slot_name
            .cmp(&b.slot_name)
            .then_with(|| a.sha256.cmp(&b.sha256))
    });
    out
}

/// Build a deterministic cache key `(slot_name, sha256)` for [`WarmFlux2Runner`] so switching
/// between LoRA and non-LoRA (or different adapter digests) never reuses the wrong runner.
#[cfg(test)]
pub(crate) fn flux2_lora_cache_key(loras: &[Flux2LoraSlot]) -> Vec<(String, String)> {
    loras
        .iter()
        .map(|s| (s.slot_name.clone(), s.sha256.clone()))
        .collect()
}

/// Build the deterministic runtime adapter fingerprint list for hot-swapping `Arc<LoraSet>` on a
/// warm [`WarmFlux2Runner`] without invalidating base DiT weights.
#[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
pub(crate) fn flux2_adapter_keys(loras: &[Flux2LoraSlot]) -> Vec<WarmAdapterKey> {
    loras
        .iter()
        .map(|s| WarmAdapterKey::new(s.slot_name.clone(), s.sha256.clone(), "lora", 1.0))
        .collect()
}

/// Build the base-only [`WarmRunnerKey`] for FLUX.2 (`Flux2GpuRunner` + co-resident `Flux2Vae` /
/// `AutoencoderKlGpuDecoder`).
///
/// - Owner decision (2026-12-10, #4296): `loras` and `turbo` are intentionally excluded because
///   `Flux2GpuRunner` keeps base DiT weights immutable and hot-swaps runtime `Arc<LoraSet>` in
///   place (`<50 ms`, zero 10–32 GB base reload).
/// - #4537: `width`, `height`, and `txt_tokens` are also excluded because
///   `Flux2GpuRunner::ensure_geometry` dynamically reallocates `Flux2StepState`, rebuilds the 4D
///   RoPE table, and resets captured `StepGraph`s without reloading `Flux2Transformer` weights.
#[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_flux2_warm_key(
    device: i32,
    vram_budget_bytes: u64,
    variant_name: &str,
    primary_sha256: &str,
    vae_weights_fp: &str,
    _width: u32,
    _height: u32,
    _txt_tokens: usize,
    _turbo: bool,
    _loras: &[Flux2LoraSlot],
    quant_policy: QuantPolicy,
) -> WarmRunnerKey {
    WarmRunnerKey::new(
        ModelFamily::Flux2,
        device,
        vram_budget_bytes,
        primary_sha256,
        vae_weights_fp,
        quant_policy,
    )
    .with_flag("variant", variant_name)
}

/// Resident GPU runner for `ModelFamily::Flux2` cached across warm invokes, holding the
/// `Flux2GpuRunner` (DiT + captured `StepGraph` + hot-swappable `LoraSet`) and, when VRAM >= 20 GiB,
/// co-resident VAE decoder & shared reference `Flux2Vae` encoder so warm invokes skip VAE reloads too.
#[cfg(any(feature = "cuda", feature = "metal"))]
pub struct WarmFlux2Runner {
    pub(crate) runner: flux_2::runner::gpu::Flux2GpuRunner,
    pub(crate) active_adapters: Vec<WarmAdapterKey>,
    pub(crate) vae_engine: Option<Arc<Engine>>,
    pub(crate) vae_decoder: Option<sdxl::vae::gpu::AutoencoderKlGpuDecoder>,
    pub(crate) shared_vae: Option<SharedFlux2VaeEntry>,
}

#[cfg(not(any(feature = "cuda", feature = "metal")))]
pub struct WarmFlux2Runner {
    _unused: (),
}

#[cfg(any(feature = "cuda", feature = "metal"))]
impl WarmFlux2Runner {
    pub(crate) fn release_gpu_ephemera(&mut self) {
        // Destroy captured StepGraph + non-VMM persistent Flux2StepState DeviceBufs before
        // releasing ephemeral scratch and VMM weight pages.
        self.runner.clear_step_state();
        self.runner.engine().release_ephemeral_buffers();
        self.runner.engine().reclaim_own_vmm_weights();
        // Drop non-VMM `vae_decoder`/`vae_engine` and detach strong `shared_vae` Arc ref so
        // `Map(Level::Ram)` / `DemoteModelToHostRam` genuinely frees 100% of GPU VRAM (~677 MiB+);
        // the next invoke lazily re-attaches from `SharedFlux2VaeCache` or reloads the VAE.
        if let Some(vae_engine) = &self.vae_engine {
            vae_engine.release_ephemeral_buffers();
            let _ = vae_engine.reclaim_own_vmm_weights();
        }
        self.vae_decoder = None;
        self.vae_engine = None;
        if let Some(shared) = self.shared_vae.take() {
            shared.engine.release_ephemeral_buffers();
            drop(shared);
        }
    }

    pub(crate) fn engines(&self) -> Vec<Arc<Engine>> {
        let mut out = vec![Arc::clone(self.runner.engine())];
        if let Some(vae_engine) = &self.vae_engine {
            out.push(Arc::clone(vae_engine));
        }
        if let Some(shared) = &self.shared_vae {
            out.push(Arc::clone(&shared.engine));
        }
        out
    }
}

impl Runner for WarmFlux2Runner {
    fn engines(&self) -> Vec<Arc<Engine>> {
        #[cfg(any(feature = "cuda", feature = "metal"))]
        {
            WarmFlux2Runner::engines(self)
        }
        #[cfg(not(any(feature = "cuda", feature = "metal")))]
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
        #[cfg(any(feature = "cuda", feature = "metal"))]
        {
            self.runner.set_loras(set);
        }
        #[cfg(not(any(feature = "cuda", feature = "metal")))]
        {
            let _ = set;
        }
        Ok(())
    }

    fn release_ephemera(&mut self) {
        #[cfg(any(feature = "cuda", feature = "metal"))]
        {
            self.release_gpu_ephemera();
        }
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn into_any(self: Box<Self>) -> Box<dyn Any + Send> {
        self
    }
}

/// Strict serde wire schema for `flux2` (`#[serde(deny_unknown_fields)]`, `cr-362`).
///
/// Rejects any unknown internal Invoke/PrepareRequest field loudly while accepting every field
/// declared in `crates/api/builtins/flux-2.json` plus canonical runtime parameter aliases.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct Flux2WireRequest {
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
    prompt_upsampling: Option<Value>,
    #[serde(default)]
    edit_frame: Option<Value>,
    #[serde(default)]
    denoise: Option<Value>,
    #[serde(default)]
    strength: Option<Value>,
    #[serde(default)]
    upscale: Option<Value>,
    #[serde(default)]
    output_format: Option<Value>,
    #[serde(default)]
    image: Option<Value>,
    #[serde(default)]
    images: Option<Value>,
    #[serde(default)]
    references: Option<Value>,
    #[serde(default)]
    reference_images: Option<Value>,
    #[serde(default)]
    pictures: Option<Value>,
    #[serde(default)]
    profile: Option<Value>,
    #[serde(default)]
    attention_backend: Option<Value>,
    #[serde(default)]
    attention_kernel: Option<Value>,
    #[serde(default)]
    lora_mode: Option<Value>,
    #[serde(default)]
    face_identity: Option<Value>,
}

/// Strongly-typed `flux2` request parsed and validated by [`Flux2App`].
#[derive(Debug, Clone)]
pub struct Flux2AppRequest {
    pub params: GenerationParams,
    pub extras: Flux2RequestExtras,
}

impl<'de> Deserialize<'de> for Flux2AppRequest {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = Value::deserialize(deserializer)?;
        let normalized = if raw.is_null() { json!({}) } else { raw };
        let _wire: Flux2WireRequest = serde_json::from_value(normalized.clone())
            .map_err(serde::de::Error::custom)?;
        let extras = Flux2RequestExtras::from_payload_with_entrypoint(
            &normalized,
            "generate",
            &StagedInputs::empty(),
        )
        .map_err(serde::de::Error::custom)?;
        let params = parse_generation_params(
            &normalized,
            "generate",
            ModelFamily::Flux2,
            "flux-2-klein-9b",
        )
        .map_err(serde::de::Error::custom)?;
        Ok(Self { params, extras })
    }
}

/// `ModelApp` implementation for `flux2` (FLUX.2 Klein 9B/4B & FLUX.2 Dev, `cr-362`).
pub struct Flux2App;

const FLUX2_GENERATE_FIELDS: &[&str] = &[
    "prompt",
    "negative_prompt",
    "aspect_ratio",
    "megapixels",
    "width",
    "height",
    "seed",
    "guidance",
    "guidance_scale",
    "prompt_upsampling",
    "steps",
    "num_inference_steps",
    "turbo",
    "num_images",
    "batch_size",
    "edit_frame",
    "denoise",
    "strength",
    "output_format",
    "image",
    "images",
    "references",
    "reference_images",
    "pictures",
    "profile",
    "attention_backend",
    "attention_kernel",
];

const FLUX2_GENERATE_TURBO_FIELDS: &[&str] = &[
    "prompt",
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
    "prompt_upsampling",
    "num_images",
    "batch_size",
    "edit_frame",
    "denoise",
    "strength",
    "output_format",
    "image",
    "images",
    "references",
    "reference_images",
    "pictures",
    "profile",
    "attention_backend",
    "attention_kernel",
];

const FLUX2_IMAGE_FIELDS: &[&str] = &[
    "instructions",
    "prompt",
    "negative_prompt",
    "turbo",
    "aspect_ratio",
    "megapixels",
    "width",
    "height",
    "seed",
    "steps",
    "num_inference_steps",
    "guidance",
    "guidance_scale",
    "num_images",
    "batch_size",
    "prompt_upsampling",
    "edit_frame",
    "denoise",
    "strength",
    "output_format",
    "image",
    "images",
    "references",
    "reference_images",
    "pictures",
    "profile",
    "attention_backend",
    "attention_kernel",
];

const FLUX2_UPSCALE_FIELDS: &[&str] = &[
    "image",
    "images",
    "references",
    "reference_images",
    "pictures",
    "prompt",
    "instructions",
    "megapixels",
    "width",
    "height",
    "aspect_ratio",
    "denoise",
    "strength",
    "upscale",
    "seed",
    "steps",
    "num_inference_steps",
    "guidance",
    "guidance_scale",
    "turbo",
    "prompt_upsampling",
    "edit_frame",
    "output_format",
    "profile",
    "attention_backend",
    "attention_kernel",
];

const FLUX2_ENTRYPOINTS: &[EntrypointSchema] = &[
    EntrypointSchema {
        name: "generate",
        aliases: &[""],
        fields: FLUX2_GENERATE_FIELDS,
    },
    EntrypointSchema {
        name: "generate_turbo",
        aliases: &[],
        fields: FLUX2_GENERATE_TURBO_FIELDS,
    },
    EntrypointSchema {
        name: "image",
        aliases: &[],
        fields: FLUX2_IMAGE_FIELDS,
    },
    EntrypointSchema {
        name: "upscale",
        aliases: &[],
        fields: FLUX2_UPSCALE_FIELDS,
    },
];

impl ModelApp for Flux2App {
    const FAMILY: &'static str = "flux2";
    type Request = Flux2AppRequest;
    type Runner = WarmFlux2Runner;

    fn info() -> AppInfo {
        AppInfo {
            family: Self::FAMILY,
            entrypoints: FLUX2_ENTRYPOINTS,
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
        let _wire: Flux2WireRequest = serde_json::from_value(normalized.clone())
            .map_err(|e| format!("invalid flux2 request: {e}"))?;

        let extras =
            Flux2RequestExtras::from_payload_with_entrypoint(&normalized, entrypoint, staged)?;
        let params = parse_generation_params(
            &normalized,
            entrypoint,
            ModelFamily::Flux2,
            meta.variant_name,
        )?;
        if matches!(meta.output_schema, Some(OutputSchema::Single(_))) && params.num_images > 1 {
            return Err(format!(
                "entrypoint {:?} declares a single-image output schema and cannot return num_images={}",
                entrypoint, params.num_images
            ));
        }

        let profile = Flux2EncoderProfile::from_variant_name(meta.variant_name);
        let effective_prompt = resolve_flux2_effective_prompt(&params.prompt, &extras);
        let pre_encode_query = Some(LlmHiddenStateQuery::flux2(&effective_prompt, profile));
        let adjustments = params.adjustments.clone();

        Ok((Flux2AppRequest { params, extras }, adjustments, pre_encode_query))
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
                .with_text_tokens(flux_2::FLUX2_MAX_TEXT_TOKENS)
                .with_reference_tokens(crate::server::estimate_reference_tokens(
                    req.params.width,
                    req.params.height,
                    req.extras.references.len() as u32,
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
        if !req.extras.references.is_empty() {
            features.insert(
                "reference_count".into(),
                Value::from(req.extras.references.len()),
            );
        }
        if req.extras.has_edit_target {
            features.insert("edit_preserve".into(), Value::from(true));
        }
        features
    }

    fn key(bind: &AppBinding<'_>, req: &Self::Request, ctx: &LoadCtx<'_>) -> WarmRunnerKey {
        let (active_dit, active_vae) = bind.select_dit_and_vae(req.params.turbo);
        let vae_source_ck = active_vae.unwrap_or_else(|| Arc::clone(&active_dit));
        let vae_key = SharedVaeKey::from_flux2_vae_checkpoint(ctx.device, &vae_source_ck);
        let vae_warm_tag = vae_key.warm_key_tag();
        build_flux2_warm_key(
            ctx.device,
            ctx.vram_budget_bytes,
            bind.variant_name,
            &active_dit.id().sha256,
            &vae_warm_tag,
            req.params.width,
            req.params.height,
            flux_2::FLUX2_MAX_TEXT_TOKENS as usize,
            req.params.turbo,
            &[],
            QuantPolicy::auto(),
        )
    }

    fn load(bind: &AppBinding<'_>, key: &WarmRunnerKey, ctx: &LoadCtx<'_>) -> Result<Self::Runner> {
        #[cfg(any(feature = "cuda", feature = "metal"))]
        {
            use flux_2::runner::gpu::Flux2GpuRunner;
            use flux_2::runner::{AttnBackend, BenchWeightLane, Flux2BenchConfig, Flux2BenchVariant};

            let active_dit = bind
                .active_slots()
                .find(|(_, ck)| ck.id().sha256 == key.primary_sha256)
                .map(|(_, ck)| Arc::clone(ck))
                .unwrap_or_else(|| Arc::clone(&bind.primary_checkpoint));
            let bench_variant = match bind.variant_name {
                "flux-2-klein-4b" => Flux2BenchVariant::Klein4B,
                "flux-2-klein-9b" => Flux2BenchVariant::Klein9B,
                _ => Flux2BenchVariant::Dev,
            };
            let cfg = Flux2BenchConfig {
                variant: bench_variant,
                store_path: None,
                store_cache_path: None,
                synthetic: false,
                sidecar_path: ctx.sidecar_path.to_path_buf(),
                device: ctx.device,
                width: 1456,
                height: 1456,
                text_tokens: flux_2::FLUX2_MAX_TEXT_TOKENS,
                steps: 4,
                turbo: false,
                guidance: None,
                seed: 42,
                vram_limit_bytes: ctx.vram_cap_bytes,
                use_vmm: true,
                use_graphs: cfg!(feature = "cuda"),
                attn_backend: AttnBackend::Auto,
                weight_lane: BenchWeightLane::Auto,
                load_inputs: None,
                dump_latent: None,
            };
            let runner =
                Flux2GpuRunner::build_with_checkpoint(Some(Arc::clone(&active_dit)), &cfg)
                    .map_err(|e| Error::Config(e.to_string()))?;
            Ok(WarmFlux2Runner {
                runner,
                active_adapters: Vec::new(),
                vae_engine: None,
                vae_decoder: None,
                shared_vae: None,
            })
        }
        #[cfg(not(any(feature = "cuda", feature = "metal")))]
        {
            let _ = (bind, ctx);
            Err(Error::Unsupported(
                "FLUX.2 requires a CUDA or Metal build (`cozy-runtime --features cuda`)".into(),
            ))
        }
    }

    fn run(
        runner: &mut Self::Runner,
        req: Self::Request,
        ctx: &mut RunCtx<'_>,
    ) -> Result<AppOutputs> {
        #[cfg(any(feature = "cuda", feature = "metal"))]
        {
            let bind = ctx.binding();
            let variant_name = bind.variant_name.to_owned();
            let (active_dit, active_vae) = bind.select_dit_and_vae(req.params.turbo);
            let lora_slots = extract_flux2_lora_slots(
                &variant_name,
                req.params.turbo,
                &active_dit,
                bind.active_slots(),
            );
            let shared_flux2_vae = ctx.shared_flux2_vae().ok_or_else(|| {
                Error::Config("FLUX.2 RunCtx missing shared_flux2_vae cache".into())
            })?;
            let llm_cfg = ctx
                .llm_cfg()
                .ok_or_else(|| Error::Config("FLUX.2 RunCtx missing llm_cfg".into()))?;
            let llm_cache = ctx.llm_cache();
            let precomputed_override = ctx.precomputed_override();
            let policies = ctx.policies().clone();
            let request_id = ctx.request_id().to_owned();
            let cancel = ctx.cancel_token();
            let (images, cancelled, peak_vram_bytes) = run_flux2_on_warm_runner(
                runner,
                &request_id,
                &variant_name,
                active_dit,
                active_vae,
                &lora_slots,
                shared_flux2_vae,
                policies.device,
                policies.vram_budget_bytes,
                policies.vram_cap_bytes,
                &policies.sidecar_path,
                &req.params,
                &req.extras,
                llm_cfg,
                llm_cache,
                precomputed_override,
                &cancel,
                ctx.writer_mut(),
            )?;
            if cancelled {
                return Ok(AppOutputs::Cancelled { peak_vram_bytes });
            }
            let out_w = images.first().map_or(req.params.width, |i| i.width);
            let out_h = images.first().map_or(req.params.height, |i| i.height);
            Ok(AppOutputs::GeneratedImages {
                images,
                format: req.extras.output_format,
                prompt: req.params.prompt,
                width: out_w,
                height: out_h,
                steps: req.params.steps,
                guidance_scale: req.params.guidance_scale,
                seed: req.params.seed,
                peak_vram_bytes,
            })
        }
        #[cfg(not(any(feature = "cuda", feature = "metal")))]
        {
            let _ = (runner, req, ctx);
            Err(Error::Unsupported(
                "FLUX.2 requires a CUDA or Metal build (`cozy-runtime --features cuda`)".into(),
            ))
        }
    }
}

/// Load all active TensorFS PEFT FLUX.2 LoRA slots (both Cozy composed `model_adapters.json`
/// views and standalone PEFT LoRA checkpoints) into a runtime [`LoraSet`].
pub(crate) fn load_flux2_lora_set(loras: &[Flux2LoraSlot]) -> Result<Option<Arc<LoraSet>>> {
    if loras.is_empty() {
        return Ok(None);
    }
    let mut set = LoraSet::empty();
    for slot in loras {
        let is_composed = slot
            .checkpoint
            .header()
            .component("transformer")
            .is_some_and(|c| c.assets.contains_key(COMPOSED_ADAPTER_GRAPH_ASSET));
        if is_composed {
            let composed = crate::lora_slots::load_transformer_lora_set(
                "FLUX.2",
                &[(slot.slot_name.clone(), Arc::clone(&slot.checkpoint), 1.0)],
            )?;
            for adapter in composed.adapters() {
                set.push(adapter.clone());
            }
            continue;
        }
        let mut adapter = flux_2::load_flux2_turbo_lora_from_checkpoint(&slot.checkpoint, 1.0)
            .map_err(|e| {
                Error::Weights(format!(
                    "failed to load FLUX.2 LoRA slot {:?} ({}): {e}",
                    slot.slot_name, slot.sha256
                ))
            })?;
        // Ensure every bound LoRA slot gets a globally distinct `adapter.name` so
        // `Engine::lora_cache` (keyed by `"{adapter_name}::{target_module}"`) never collides
        // when multiple LoRA slots target the same layer.
        adapter.name = format!("{}:{}", slot.slot_name, slot.sha256);
        set.push(adapter);
    }
    if set.is_empty() {
        Ok(None)
    } else {
        Ok(Some(Arc::new(set)))
    }
}

/// Decode unpacked or packed FLUX.2 latents through `AutoencoderKLFlux2` (`sdxl::vae::VaeDecoder`)
/// with the [`check_finite_rgb`] NaN/Inf gate and encode PNG RGB bytes.
#[allow(clippy::too_many_arguments)]
pub fn decode_flux2_latent_with_check_finite_rgb(
    vae_decoder: &VaeDecoder,
    ctx: &StepCtx,
    packed_latent_f32: &[f32],
    width: u32,
    height: u32,
    bn_mean: &[f32],
    bn_var: &[f32],
    bn_eps: f32,
    tile: VaeTileConfig,
) -> Result<Vec<u8>> {
    let patch_px = flux_2::FLUX2_PATCH_PX as usize;
    let h_p = (height as usize) / patch_px;
    let w_p = (width as usize) / patch_px;
    let unpacked = flux2_unpatchify_bn_f32(
        packed_latent_f32,
        Some(bn_mean),
        Some(bn_var),
        h_p,
        w_p,
        vae_decoder.config.latent_channels as usize,
        bn_eps,
    );
    let h_lat = h_p * 2;
    let w_lat = w_p * 2;
    let z = upload_nchw_for_vae(
        ctx,
        &unpacked,
        [1, vae_decoder.config.latent_channels as usize, h_lat, w_lat],
    )?;
    let decoded_chw_f32 = vae_decoder.decode_tiled_to_host_f32(ctx, &z, false, tile)?;
    let out_c = vae_decoder.config.out_channels as usize;
    let (rgba_u8, _stats) = f32_chw_to_rgba_u8(&decoded_chw_f32, out_c, width, height)
        .map_err(|e| Error::Kernel(e.to_string()))?;
    encode_png_rgba_auto(&rgba_u8, width, height).map_err(|e| Error::Kernel(e.to_string()))
}

/// Minimum usable GPU VRAM required to keep the `FLUX.2` `AutoencoderKLFlux2` decoder co-resident
/// alongside the warm `Flux2GpuRunner` (`20 GiB`).
///
/// Every RTX 4090 (24 GB nominal) exposes ~23,058 MiB usable VRAM, which comfortably fits a
/// `DoubleBuffered` FLUX.2 Dev DiT alongside the 335 MB VAE decoder (falling back to targeted VMM
/// weight reclaim before decode only if live free VRAM drops below [`FLUX2_VAE_DECODE_MIN_FREE_BYTES`]).
pub(crate) const FLUX2_CORESIDENT_VAE_MIN_VRAM: u64 = 20 * 1024 * 1024 * 1024;

/// Minimum live free VRAM required before decoding with `AutoencoderKLFlux2` alongside a warm
/// `Flux2GpuRunner` (`2 GiB`); below this after ephemeral trim, DiT VMM weight pages are reclaimed
/// via `reclaim_own_vmm_weights()` while preserving pinned host slabs, LoRAs, and `StepGraph`s.
#[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
pub(crate) const FLUX2_VAE_DECODE_MIN_FREE_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Returns `true` when `vram_budget_bytes` can keep `AutoencoderKLFlux2` co-resident with the
/// warm `Flux2GpuRunner` (e.g. RTX 4090 ~23,058 MiB usable >= 20 GiB).
#[inline]
pub(crate) fn flux2_allows_coresident_vae(vram_budget_bytes: u64) -> bool {
    vram_budget_bytes >= FLUX2_CORESIDENT_VAE_MIN_VRAM
}

/// Decode `extras.references` to RGB8, resolve the effective FLUX.2 canvas dimensions, and apply
/// `prepare_edit_frame` crop/outpaint to the primary edit target once up front so both
/// `coresident_vae` (>= 20 GiB) and constrained-VRAM (`!coresident_vae`, < 20 GiB) execution paths
/// share the exact same prepared `decoded_refs` and `outpaint_mask`.
#[cfg_attr(not(any(test, feature = "cuda", feature = "metal")), allow(dead_code))]
pub(crate) fn prepare_flux2_decoded_references(
    params_w: u32,
    params_h: u32,
    extras: &Flux2RequestExtras,
) -> Result<(Vec<(u32, u32, Vec<u8>)>, u32, u32, Option<Vec<u8>>)> {
    let mut decoded_refs: Vec<(u32, u32, Vec<u8>)> = Vec::with_capacity(extras.references.len());
    for src in &extras.references {
        decoded_refs.push(src.decode_rgb()?);
    }
    let (eff_w, eff_h) = resolve_flux2_upscale_dimensions(
        params_w,
        params_h,
        extras,
        decoded_refs.first().map(|(w, h, _)| (*w, *h)),
    )
    .map_err(Error::Config)?;

    let mut outpaint_mask: Option<Vec<u8>> = None;
    if !extras.upscale
        && (extras.has_edit_target || extras.edit_frame.is_some())
        && let Some((w0, h0, rgb0)) = decoded_refs.first_mut()
    {
        let effective_frame =
            resolve_effective_edit_frame(extras.edit_frame, *w0, *h0, eff_w, eff_h);
        if !effective_frame.is_identity() || aspect_ratio_mismatches(*w0, *h0, eff_w, eff_h) {
            let prepared = prepare_edit_frame(rgb0, *w0, *h0, &effective_frame, eff_w, eff_h)
                .map_err(Error::Config)?;
            outpaint_mask = prepared.mask_gray;
            *w0 = prepared.width;
            *h0 = prepared.height;
            *rgb0 = prepared.rgb;
        }
    }
    Ok((decoded_refs, eff_w, eff_h, outpaint_mask))
}

/// Live CUDA/Metal GPU execution for `ModelFamily::Flux2` on a host-leased [`WarmFlux2Runner`]
/// wired to real `cozy-llama` hidden states + `AutoencoderKLFlux2` + `check_finite_rgb` (`cr-362`).
#[cfg(any(feature = "cuda", feature = "metal"))]
#[allow(clippy::too_many_arguments)]
fn run_flux2_on_warm_runner<W: Write + ?Sized>(
    warm: &mut WarmFlux2Runner,
    request_id: &str,
    variant_name: &str,
    primary_checkpoint: Arc<Checkpoint>,
    vae_checkpoint: Option<Arc<Checkpoint>>,
    lora_slots: &[Flux2LoraSlot],
    shared_flux2_vae: &SharedFlux2VaeCache,
    device: i32,
    vram_budget_bytes: u64,
    vram_cap_bytes: Option<u64>,
    sidecar_path: &Path,
    params: &GenerationParams,
    extras: &Flux2RequestExtras,
    llm_cfg: &LlmClientConfig,
    llm_cache: Option<&SharedLlmClientCache>,
    precomputed_override: Option<&Path>,
    cancel_flag: &AtomicBool,
    writer: &mut W,
) -> Result<(Vec<GeneratedImage>, bool, u64)> {
    use flux_2::runner::gpu::Flux2GpuRunner;
    use flux_2::runner::{AttnBackend, BenchWeightLane, Flux2BenchConfig, Flux2BenchVariant};
    use sdxl::vae::gpu::AutoencoderKlGpuDecoder;

    let vae_source_ck: Arc<Checkpoint> = if let Some(vck) = vae_checkpoint {
        vck
    } else if primary_checkpoint.header().component("vae").is_some() {
        Arc::clone(&primary_checkpoint)
    } else {
        return Err(Error::Config(
            "FLUX.2 checkpoint is missing required `vae` component and no companion VAE binding was provided in Load.models"
                .into(),
        ));
    };

    // Phase 0: Rewrite `<key>` prompt mentions (or apply canonical `UPSCALE_PROMPT` when invoked as
    // `upscale` with empty prompt).
    let effective_prompt = resolve_flux2_effective_prompt(&params.prompt, extras);

    let (decoded_refs, eff_w, eff_h, outpaint_mask) =
        prepare_flux2_decoded_references(params.width, params.height, extras)?;
    let (eff_turbo, eff_steps, eff_guidance) = resolve_flux2_effective_sampling(
        variant_name,
        params.turbo,
        params.steps,
        params.guidance_scale,
        lora_slots,
    );
    let mut effective_params = params.clone();
    effective_params.width = eff_w;
    effective_params.height = eff_h;
    effective_params.turbo = eff_turbo;
    effective_params.steps = eff_steps;
    effective_params.guidance_scale = eff_guidance;
    let params = &effective_params;
    let raw_edit_source = if extras.has_edit_target && !extras.upscale {
        decoded_refs
            .first()
            .map(|(w, h, rgb)| {
                qwen_image_2::SourceImage::from_rgb8(*w as usize, *h as usize, rgb.clone())
            })
            .transpose()
            .map_err(|e| Error::Config(e.to_string()))?
    } else {
        None
    };

    let mut peak_vram_bytes = 0u64;
    let num_images = params.num_images.max(1);
    let txt_tokens = flux_2::FLUX2_MAX_TEXT_TOKENS;
    let bench_variant = match variant_name {
        "flux-2-klein-4b" => Flux2BenchVariant::Klein4B,
        "flux-2-klein-9b" => Flux2BenchVariant::Klein9B,
        _ => Flux2BenchVariant::Dev,
    };
    let coresident_vae = flux2_allows_coresident_vae(vram_budget_bytes);

    let bench_guidance =
        resolve_flux2_guidance_for_variant(variant_name, extras.explicit_guidance, params.guidance_scale)
            .map_err(Error::Config)?;
    let make_bench_cfg = |img_seed: u64| Flux2BenchConfig {
        variant: bench_variant,
        store_path: None,
        store_cache_path: None,
        synthetic: false,
        sidecar_path: sidecar_path.to_path_buf(),
        device,
        width: params.width,
        height: params.height,
        text_tokens: txt_tokens,
        steps: params.steps,
        turbo: params.turbo,
        guidance: bench_guidance,
        seed: img_seed,
        vram_limit_bytes: vram_cap_bytes,
        use_vmm: true,
        use_graphs: cfg!(feature = "cuda"),
        attn_backend: AttnBackend::Auto,
        weight_lane: BenchWeightLane::Auto,
        load_inputs: None,
        dump_latent: None,
    };

    let active_denoise = extras.denoise.filter(|&d| d < 1.0);
    if active_denoise.is_some() && extras.references.is_empty() {
        return Err(Error::Config(
            "FLUX.2 `denoise < 1.0` (img2img / upscale) requires an input `image` or reference"
                .into(),
        ));
    }

    let encode_refs_with = |vae_engine: &Arc<Engine>,
                            flux2_vae: &flux_2::Flux2Vae,
                            decoded_refs: &[(u32, u32, Vec<u8>)],
                            peak: &mut u64|
     -> Result<(flux_2::EncodedReferences, Option<Vec<u8>>)> {
        let enc_ctx = StepCtx::with_engine(Arc::clone(vae_engine), 64 * 1024 * 1024)?;
        let ref_slices: Vec<(&[u8], u32, u32)> = decoded_refs
            .iter()
            .map(|(w, h, rgb)| (rgb.as_slice(), *w, *h))
            .collect();
        let encoded = flux2_vae
            .encode_references(&enc_ctx, &ref_slices, true)
            .map_err(|e| Error::Config(format!("FLUX.2 reference VAE encode: {e}")))?;
        let (_ref_f32, ref_stats) = strassen::internal::tensor::summarize_bf16_latent(&encoded.tokens_bf16);
        if ref_stats.non_finite > 0 {
            return Err(Error::Kernel(format!(
                "FLUX.2 reference latent contains {} non-finite values",
                ref_stats.non_finite
            )));
        }
        let start_latent_bf16 = if active_denoise.is_some() {
            let (rw, rh, ref0_rgb) = &decoded_refs[0];
            let canvas_rgb = if *rw == params.width && *rh == params.height {
                ref0_rgb.clone()
            } else {
                let effective_frame = resolve_effective_edit_frame(
                    extras.edit_frame,
                    *rw,
                    *rh,
                    params.width,
                    params.height,
                );
                prepare_edit_frame(
                    ref0_rgb,
                    *rw,
                    *rh,
                    &effective_frame,
                    params.width,
                    params.height,
                )
                .map_err(Error::Config)?
                .rgb
            };
            enc_ctx.begin_step();
            let (toks, _, _) = flux2_vae
                .encode_rgb8_to_tokens(&enc_ctx, &canvas_rgb, params.width, params.height)
                .map_err(|e| Error::Config(format!("FLUX.2 start-frame VAE encode: {e}")))?;
            Some(toks)
        } else {
            None
        };
        tracing::info!(
            num_refs = decoded_refs.len(),
            ref_tokens = encoded.total_tokens,
            grids = ?encoded.per_ref_grids,
            mean = ref_stats.mean,
            l2_norm = ref_stats.l2_norm,
            has_start_latent = start_latent_bf16.is_some(),
            "FLUX.2 encoded reference images"
        );
        if let Some((used, _)) = vae_engine.mem_info() {
            *peak = (*peak).max(used);
        }
        Ok((encoded, start_latent_bf16))
    };

    type DenoisedLatentBatch = (Vec<(u64, Vec<f32>)>, u64, bool);

    let run_denoise_batch = |runner: &mut Flux2GpuRunner,
                             text_hs: &crate::llm_client::ExtractedHiddenStates,
                             encoded_refs: Option<&flux_2::EncodedReferences>,
                             start_latent_bf16: Option<&[u8]>,
                             peak: &mut u64,
                             writer: &mut W|
     -> Result<DenoisedLatentBatch> {
        let attn_policy = crate::resolve_image_attention_policy_for_lane(
            extras.profile,
            extras.attention_backend,
            runner.engine().arch(),
            runner.dominant_lane(),
        )?;
        runner.set_attn_policy(attn_policy);
        let ref_grids: &[(u32, u32)] = encoded_refs.map_or(&[], |enc| enc.per_ref_grids.as_slice());
        let rebound = runner
            .ensure_geometry(params.width, params.height, txt_tokens as usize, ref_grids)
            .map_err(|e| Error::Config(e.to_string()))?;
        if rebound {
            tracing::info!(
                width = params.width,
                height = params.height,
                txt_tokens,
                ref_count = ref_grids.len(),
                "FLUX.2 rebound step state & RoPE on warm base runner (0 base weight reload)"
            );
        }
        let mut denoised_latents: Vec<(u64, Vec<f32>)> = Vec::with_capacity(num_images as usize);
        let mut actual_per_img_steps = params.steps.max(1) as u64;
        for img_idx in 0..num_images {
            if cancel_flag.load(Ordering::Acquire) {
                return Ok((Vec::new(), actual_per_img_steps, true));
            }
            let img_seed = params.seed.wrapping_add(u64::from(img_idx));
            let cfg = make_bench_cfg(img_seed);
            let (_, _, img_tokens, t_tokens, in_c, txt_c) = runner.dims();
            let expected_txt_bytes = t_tokens * (txt_c as usize) * 2;
            if text_hs.hidden_states_bf16.len() != expected_txt_bytes {
                return Err(Error::Config(format!(
                    "FLUX.2 text embedding bytes ({}) != runner expectation ({expected_txt_bytes})",
                    text_hs.hidden_states_bf16.len()
                )));
            }

            // Exact Box-Muller unit Gaussian `N(0, 1)` initial latent noise (blended with the
            // VAE-encoded start latent at `t = denoise` when `denoise < 1.0`).
            let noise_bf16 = deterministic_gaussian_bf16(
                img_seed ^ 0x464c_5558_3200_0001,
                img_tokens * (in_c as usize),
                1.0,
            );
            let latent_bf16 = match (active_denoise, start_latent_bf16) {
                (Some(d), Some(start_bf16)) => {
                    flux_2::noise_start_latent_bf16(start_bf16, &noise_bf16, d)
                        .map_err(|e| Error::Config(format!("FLUX.2 start-latent blend: {e}")))?
                }
                _ => noise_bf16,
            };
            if let Some(enc) = encoded_refs {
                runner
                    .set_inputs_with_references_bf16(
                        &latent_bf16,
                        &text_hs.hidden_states_bf16,
                        &enc.tokens_bf16,
                        &enc.per_ref_grids,
                    )
                    .map_err(|e| Error::Config(e.to_string()))?;
            } else {
                runner
                    .set_inputs_bf16(&latent_bf16, &text_hs.hidden_states_bf16)
                    .map_err(|e| Error::Config(e.to_string()))?;
            }

            let mut io_err: Option<std::io::Error> = None;
            let denoise = runner
                .run_with_progress_and_denoise(
                    &cfg,
                    active_denoise,
                    Some(cancel_flag),
                    |step, per_img_total, step_ms| {
                    actual_per_img_steps = per_img_total.max(1) as u64;
                    let total_steps_all = actual_per_img_steps * u64::from(num_images);
                    let global_step = u64::from(img_idx) * actual_per_img_steps + (step as u64);
                    if let Err(e) = send_progress_frame(
                        writer,
                        request_id,
                        "denoising",
                        global_step,
                        total_steps_all,
                        step_ms,
                        global_step,
                    ) {
                        io_err = Some(e);
                        return Ok(false);
                    }
                    Ok(!cancel_flag.load(Ordering::Acquire))
                })
                .map_err(|e| Error::Config(e.to_string()))?;

            if let Some(e) = io_err {
                return Err(Error::Io(e));
            }
            if denoise.cancelled {
                *peak = (*peak).max(denoise.report.peak_vram_bytes);
                return Ok((Vec::new(), actual_per_img_steps, true));
            }
            *peak = (*peak).max(denoise.report.peak_vram_bytes);
            denoised_latents.push((img_seed, denoise.latent_f32));
        }
        Ok((denoised_latents, actual_per_img_steps, false))
    };

    let decode_batch = |vae_decoder: &AutoencoderKlGpuDecoder,
                        denoised_latents: Vec<(u64, Vec<f32>)>,
                        actual_per_img_steps: u64,
                        tile_cfg: VaeTileConfig,
                        peak: &mut u64,
                        writer: &mut W|
     -> Result<(Vec<GeneratedImage>, bool)> {
        let mut images = Vec::with_capacity(denoised_latents.len());
        let total_steps_all = actual_per_img_steps * u64::from(num_images);
        for (img_idx, (img_seed, latent_f32)) in denoised_latents.into_iter().enumerate() {
            if cancel_flag.load(Ordering::Acquire) {
                return Ok((Vec::new(), true));
            }
            let decode_t0 = Instant::now();
            check_finite_rgb(&latent_f32)
                .map_err(|e| Error::Kernel(format!("FLUX.2 latent: {e}")))?;
            let (rgba, vrep) = vae_decoder
                .decode_host_f32_tiled_rgba(&latent_f32, params.width, params.height, tile_cfg)
                .map_err(|e| Error::Config(format!("FLUX.2 VAE decode: {e}")))?;
            *peak = (*peak).max(vrep.peak_vram_bytes);

            let rgba = maybe_preserve_edit_rgba8_masked(
                raw_edit_source.as_ref(),
                outpaint_mask.as_deref(),
                rgba,
                params.width,
                params.height,
                "flux-2",
            )?;
            let png_bytes =
                encode_rgba_with_format(&rgba, params.width, params.height, extras.output_format)?;
            let decode_ms = decode_t0.elapsed().as_secs_f64() * 1000.0;
            if cancel_flag.load(Ordering::Acquire) {
                return Ok((Vec::new(), true));
            }
            send_progress_frame(
                writer,
                request_id,
                "decoding",
                (img_idx as u64) + 1,
                u64::from(num_images),
                decode_ms,
                total_steps_all + (img_idx as u64) + 1,
            )?;
            images.push(GeneratedImage {
                png_bytes,
                width: params.width,
                height: params.height,
                seed: img_seed,
            });
        }
        Ok((images, false))
    };

    let vae_key = SharedVaeKey::from_flux2_vae_checkpoint(device, &vae_source_ck);
    let requested_adapters = flux2_adapter_keys(lora_slots);

    // Hot-swap runtime LoRAs on the host-leased warm runner only when the adapter set changed.
    if warm.active_adapters != requested_adapters {
        let t_swap = Instant::now();
        let lora_set = load_flux2_lora_set(lora_slots)?;
        warm.set_loras(lora_set)?;
        warm.active_adapters = requested_adapters;
        tracing::info!(
            lora_slots = lora_slots.len(),
            swap_ms = t_swap.elapsed().as_secs_f64() * 1000.0,
            "FLUX.2 hot-swapped runtime LoraSet on warm base runner (0 base weight reload)"
        );
    }

    if coresident_vae {
        // Register all active engines while leased so `ensure_vram_for_llm_load`
        // and `LlmClientCheckout::drop` account for live DiT/VAE VRAM across `cozy-llama` calls.
        let _incoming_engine_guard = llm_cache
            .map(|cache| cache.register_incoming_engine_scoped(Arc::clone(warm.runner.engine())));
        let _incoming_vae_guard = warm.vae_engine.as_ref().and_then(|ve| {
            llm_cache.map(|cache| cache.register_incoming_engine_scoped(Arc::clone(ve)))
        });

        // Encode real prompt conditioning AFTER registering `warm.runner.engine()` with
        // `llm_cache` (matching `minimax_h3_image_app` / `moss_image_app` / `qwen_image_2_app`)
        // so `LlmClientCheckout::drop` sees resident incoming VMM weights cleanly.
        let (_profile, text_hs) = prepare_flux2_conditioning_cached(
            variant_name,
            &effective_prompt,
            llm_cfg,
            llm_cache,
            precomputed_override,
        )?;

        // Phase 0b (flux2_edit): Reuse weight-hash-keyed shared `Flux2Vae` across
        // `flux-2`, `fibo-2`, and `flux-3-klein` (0s VAE reload when weights match).
        let (encoded_refs, start_latent_bf16) = if !decoded_refs.is_empty() {
            if warm.shared_vae.is_none() {
                let (entry, cache_hit) = shared_flux2_vae.get_or_try_insert_with(
                    vae_key.clone(),
                    || -> Result<SharedFlux2VaeEntry> {
                        let engine = crate::server::build_gpu_engine(
                            device,
                            sidecar_path,
                            None,
                        )?;
                        let vae = flux_2::Flux2Vae::from_checkpoint(
                            Arc::clone(&engine),
                            Arc::clone(&vae_source_ck),
                        )
                        .map_err(|e| Error::Config(format!("FLUX.2 shared VAE init: {e}")))?;
                        Ok(SharedFlux2VaeEntry {
                            vae: Arc::new(vae),
                            engine,
                        })
                    },
                )?;
                if cache_hit {
                    tracing::info!(
                        vae_weights_fp = %vae_key.weights_fingerprint,
                        vae_config_fp = %vae_key.config_fingerprint,
                        "FLUX.2 reused shared Flux2Vae by weight+config fingerprint (0s reload)"
                    );
                }
                warm.shared_vae = Some(entry);
            }
            let shared = warm
                .shared_vae
                .as_ref()
                .expect("FLUX.2 shared_vae initialized above");
            let (enc, start_lat) = encode_refs_with(
                &shared.engine,
                &shared.vae,
                &decoded_refs,
                &mut peak_vram_bytes,
            )?;
            (Some(enc), start_lat)
        } else {
            (None, None)
        };

        // Phase 1: Denoise all batch images on the warm `Flux2GpuRunner`.
        let (denoised_latents, actual_per_img_steps, cancelled) = run_denoise_batch(
            &mut warm.runner,
            &text_hs,
            encoded_refs.as_ref(),
            start_latent_bf16.as_deref(),
            &mut peak_vram_bytes,
            writer,
        )?;
        if cancelled || cancel_flag.load(Ordering::Acquire) {
            return Ok((Vec::new(), true, peak_vram_bytes));
        }

        // Phase 3: Lazily initialize & reuse co-resident `AutoencoderKlGpuDecoder`.
        const VAE_TIGHT_TILE_FREE_THRESHOLD_BYTES: u64 = 6 * 1024 * 1024 * 1024;
        let free_before_vae = warm
            .runner
            .engine()
            .mem_info()
            .map(|(used, total)| total.saturating_sub(used))
            .unwrap_or(u64::MAX);
        if warm.vae_engine.is_none()
            || free_before_vae < VAE_TIGHT_TILE_FREE_THRESHOLD_BYTES
        {
            crate::media_io::release_engine_ephemera_only(warm.runner.engine());
            let free_after_ephemera = warm
                .runner
                .engine()
                .mem_info()
                .map(|(used, total)| total.saturating_sub(used))
                .unwrap_or(u64::MAX);
            if free_after_ephemera < FLUX2_VAE_DECODE_MIN_FREE_BYTES {
                warm.runner.engine().reclaim_own_vmm_weights();
                crate::server::reclaim_gpu_idle(device);
            }
        }
        if warm.vae_engine.is_none() {
            warm.vae_engine = Some(crate::server::build_gpu_engine(
                device,
                sidecar_path,
                None,
            )?);
        }
        if warm.vae_decoder.is_none() {
            let vae_engine = warm
                .vae_engine
                .as_ref()
                .expect("FLUX.2 vae_engine initialized above");
            warm.vae_decoder = Some(
                AutoencoderKlGpuDecoder::from_checkpoint(
                    Arc::clone(vae_engine),
                    Arc::clone(&vae_source_ck),
                )
                .map_err(|e| Error::Config(format!("FLUX.2 VAE init: {e}")))?,
            );
        }
        let vae_decoder = warm
            .vae_decoder
            .as_ref()
            .expect("FLUX.2 vae_decoder initialized above");
        let mem_info = warm.runner.engine().mem_info();
        let total_vram_bytes = mem_info
            .map(|(_, total)| total)
            .unwrap_or_else(|| vae_decoder.vram_budget_bytes());
        let tile_cfg = if mem_info.is_some_and(|(used, total)| {
            total.saturating_sub(used) < VAE_TIGHT_TILE_FREE_THRESHOLD_BYTES
        }) {
            VaeTileConfig::for_vram(8 * 1024 * 1024 * 1024)
        } else {
            VaeTileConfig::for_vram(total_vram_bytes)
        };
        let (images, dec_cancelled) = decode_batch(
            vae_decoder,
            denoised_latents,
            actual_per_img_steps,
            tile_cfg,
            &mut peak_vram_bytes,
            writer,
        )?;
        let _ = VaeConfig::flux2();
        if dec_cancelled {
            return Ok((Vec::new(), true, peak_vram_bytes));
        }
        return Ok((images, false, peak_vram_bytes));
    }

    // Constrained-VRAM fallback (< 20 GiB): preserve `WarmFlux2Runner` in the host's warm lease
    // (never `drop(runner)`!), and reclaim ONLY its VMM weight pages via `reclaim_own_vmm_weights()`
    // before running the temporary VAE encoder/decoder so all 56 pinned host slabs, Turbo LoRA,
    // and captured `StepGraph`s survive across invokes while DiT and VAE never overlap in VRAM.
    let (encoded_refs, start_latent_bf16): (Option<flux_2::EncodedReferences>, Option<Vec<u8>>) =
        if !decoded_refs.is_empty() {
            warm.runner.engine().release_ephemeral_buffers();
            warm.runner.engine().reclaim_own_vmm_weights();
            crate::server::reclaim_gpu_idle(device);
            let vae_enc_engine =
                crate::server::build_gpu_engine(device, sidecar_path, None)?;
            let flux2_vae = flux_2::Flux2Vae::encoder_from_checkpoint(
                Arc::clone(&vae_enc_engine),
                Arc::clone(&vae_source_ck),
            )
            .map_err(|e| Error::Config(format!("FLUX.2 reference VAE encoder init: {e}")))?;
            let (encoded, start_lat) = encode_refs_with(
                &vae_enc_engine,
                &flux2_vae,
                &decoded_refs,
                &mut peak_vram_bytes,
            )?;
            drop(flux2_vae);
            drop(vae_enc_engine);
            crate::server::reclaim_gpu_idle(device);
            (Some(encoded), start_lat)
        } else {
            (None, None)
        };

    // Register the active engine while leased so `ensure_vram_for_llm_load`
    // and `LlmClientCheckout::drop` account for its live DiT VRAM across `cozy-llama` calls.
    let _incoming_engine_guard = llm_cache
        .map(|cache| cache.register_incoming_engine_scoped(Arc::clone(warm.runner.engine())));

    let (_profile, text_hs) = prepare_flux2_conditioning_cached(
        variant_name,
        &effective_prompt,
        llm_cfg,
        llm_cache,
        precomputed_override,
    )?;

    let (denoised_latents, actual_per_img_steps, cancelled) = run_denoise_batch(
        &mut warm.runner,
        &text_hs,
        encoded_refs.as_ref(),
        start_latent_bf16.as_deref(),
        &mut peak_vram_bytes,
        writer,
    )?;
    // Evict DiT VMM weight pages to pinned host RAM without dropping `warm.runner`,
    // preserving all 56 pinned host slabs, Turbo LoRA, and captured `StepGraph`s.
    warm.runner.engine().release_ephemeral_buffers();
    warm.runner.engine().reclaim_own_vmm_weights();
    crate::server::reclaim_gpu_idle(device);
    if cancelled || cancel_flag.load(Ordering::Acquire) {
        return Ok((Vec::new(), true, peak_vram_bytes));
    }

    let vae_engine = crate::server::build_gpu_engine(device, sidecar_path, None)?;
    let vae_decoder = AutoencoderKlGpuDecoder::from_checkpoint(vae_engine, vae_source_ck)
        .map_err(|e| Error::Config(format!("FLUX.2 VAE init: {e}")))?;
    let (images, dec_cancelled) = decode_batch(
        &vae_decoder,
        denoised_latents,
        actual_per_img_steps,
        VaeTileConfig::for_vram(vae_decoder.vram_budget_bytes()),
        &mut peak_vram_bytes,
        writer,
    )?;
    drop(vae_decoder);
    crate::server::reclaim_gpu_idle(device);
    let _ = VaeConfig::flux2();
    if dec_cancelled {
        return Ok((Vec::new(), true, peak_vram_bytes));
    }
    Ok((images, false, peak_vram_bytes))
}

#[cfg(any(feature = "cuda", feature = "metal"))]
fn deterministic_gaussian_bf16(seed: u64, count: usize, sigma: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(count * 2);
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    if state == 0 {
        state = 0x517c_c1b7_2722_0a95;
    }
    let mut next_u01 = || -> f64 {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let s = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
        (((s >> 11) as f64) + 0.5) / ((1u64 << 53) as f64)
    };
    let mut emitted = 0usize;
    while emitted < count {
        let u1 = next_u01();
        let u2 = next_u01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        let z0 = (r * theta.cos()) as f32 * sigma;
        let z1 = (r * theta.sin()) as f32 * sigma;
        out.extend_from_slice(&strassen::scheduler::f32_to_bf16_bits(z0).to_le_bytes());
        emitted += 1;
        if emitted < count {
            out.extend_from_slice(&strassen::scheduler::f32_to_bf16_bits(z1).to_le_bytes());
            emitted += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    #[test]
    fn flux2_refuses_missing_conditioning_endpoint_and_non_finite_rgb() {
        // Refuses silent fallback when no cozy-llama socket or precomputed file is set.
        assert!(
            prepare_flux2_conditioning(
                "flux-2-dev",
                "no endpoint",
                &LlmClientConfig::default(),
                None
            )
            .is_err()
        );

        // Verify `check_finite_rgb` rejects NaN / Inf cleanly.
        assert!(check_finite_rgb(&[0.1, f32::NAN, 0.2]).is_err());
        assert!(check_finite_rgb(&[0.1, f32::INFINITY, 0.2]).is_err());
    }

    #[test]
    fn flux2_default_guidance_request_extras_and_lora_slot_extraction() {
        use serde_json::json;
        use tensorfs::format::{
            Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata, Tensor,
        };

        // 1. Default guidance: Turbo Dev = 2.5, Base Dev = 4.0, Klein = 1.0.
        assert!((default_flux2_guidance("flux-2-dev", true) - 2.5).abs() < 1e-6);
        assert!((default_flux2_guidance("flux-2-dev", false) - 4.0).abs() < 1e-6);
        assert!((default_flux2_guidance("flux-2-klein-9b", true) - 1.0).abs() < 1e-6);
        assert!((default_flux2_guidance("flux-2-klein-4b", false) - 1.0).abs() < 1e-6);

        // 2. Flux2RequestExtras parses staged `images` / `image` and rejects data URIs.
        let dir = tempfile::tempdir().unwrap();
        let ref_b_path = dir.path().join("ref_b.ppm");
        let ppm = strassen_media::image::encode_ppm_rgb(&[255, 0, 0, 0, 255, 0], 2, 1).unwrap();
        std::fs::write(&ref_b_path, &ppm).unwrap();
        let mut inputs = StagedInputs::empty();
        inputs.insert("ref_key", PathBuf::from("/tmp/ref_a.png"));
        inputs.insert("ref_b", ref_b_path);
        let extras = Flux2RequestExtras::from_payload(
            &json!({
                "images": ["ref_key"],
                "image": "ref_b"
            }),
            &inputs,
        )
        .unwrap();
        assert_eq!(extras.references.len(), 2);
        assert_eq!(
            extras.references[0],
            ImageInputSource::Staged(PathBuf::from("/tmp/ref_a.png"))
        );
        let (dw, dh, drgb) = extras.references[1].decode_rgb().unwrap();
        assert_eq!((dw, dh), (2, 1));
        assert_eq!(drgb, vec![255, 0, 0, 0, 255, 0]);
        assert!(
            Flux2RequestExtras::from_payload(
                &json!({ "image": format!("data:image/x-portable-pixmap;base64,{}", encode_base64_for_test(&ppm)) }),
                &StagedInputs::empty(),
            )
            .is_err()
        );

        assert_eq!(extras.output_format, ImageFormat::Webp);
        let png_extras = Flux2RequestExtras::from_payload(
            &json!({ "output_format": "png" }),
            &StagedInputs::empty(),
        )
        .unwrap();
        assert_eq!(png_extras.output_format, ImageFormat::Png);

        // Reject > 10 references loudly.
        let too_many = vec!["a.png"; flux_2::MAX_REFERENCES + 1];
        assert!(
            Flux2RequestExtras::from_payload(&json!({ "references": too_many }), &StagedInputs::empty())
                .is_err()
        );

        // 3. TensorFS PEFT LoRA slot extraction, turbo gating, cache key, and `LoraSet` loading.
        let dir = tempfile::tempdir().unwrap();
        let store = tensorfs::store::Store::open(dir.path()).unwrap();

        let base_bytes = vec![0u8; 64];
        let base_obj = store.put_bytes(&base_bytes).unwrap();
        let base_comp = Component {
            name: "transformer".into(),
            class: ClassRef::new("flux2", "1", "Flux2Transformer2DModel"),
            config: Config::default(),
            tensors: vec![Tensor {
                key: "transformer_blocks.0.attn.to_q.weight".into(),
                dtype: Dtype::BF16,
                shape: vec![4, 8],
                body: Body::Data(Location {
                    chunk: 0,
                    offset: 0,
                    length: 64,
                }),
            }],
            assets: BTreeMap::new(),
            ..Default::default()
        };
        let base_hdr =
            Header::new(vec![base_obj], None, vec![base_comp], Metadata::new()).unwrap();
        let base_ref = store.put_bytes(&base_hdr.to_cbor().unwrap()).unwrap();
        let primary_ck = Arc::new(store.checkpoint_by_digest(&base_ref.sha256).unwrap());

        // Synthetic rank-2 PEFT LoRA checkpoint (`lora_A`: [2, 8], `lora_B`: [4, 2] in F32).
        let mut lora_chunk = vec![0u8; 8192];
        for i in 0..16 {
            let b = ((i as f32) * 0.05).to_le_bytes();
            lora_chunk[i * 4..i * 4 + 4].copy_from_slice(&b);
        }
        let b_off = 4096u64;
        for i in 0..8 {
            let b = ((i as f32) * 0.1).to_le_bytes();
            lora_chunk[4096 + i * 4..4096 + i * 4 + 4].copy_from_slice(&b);
        }
        let lora_obj = store.put_bytes(&lora_chunk).unwrap();
        let lora_comp = Component {
            name: "transformer".into(),
            class: ClassRef::new("flux2.lora", "1", "TurboGraph"),
            config: Config::default(),
            tensors: vec![
                Tensor {
                    key: "transformer.transformer_blocks.0.attn.to_q.lora_A.weight".into(),
                    dtype: Dtype::F32,
                    shape: vec![2, 8],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length: 64,
                    }),
                },
                Tensor {
                    key: "transformer.transformer_blocks.0.attn.to_q.lora_B.weight".into(),
                    dtype: Dtype::F32,
                    shape: vec![4, 2],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: b_off,
                        length: 32,
                    }),
                },
            ],
            assets: BTreeMap::new(),
            ..Default::default()
        };
        let lora_hdr =
            Header::new(vec![lora_obj], None, vec![lora_comp], Metadata::new()).unwrap();
        let lora_ref = store.put_bytes(&lora_hdr.to_cbor().unwrap()).unwrap();
        let lora_ck = Arc::new(store.checkpoint_by_digest(&lora_ref.sha256).unwrap());

        let slots_turbo = vec![
            ("model", &primary_ck),
            ("turbo_lora", &lora_ck),
        ];
        // Active on Dev + turbo=true
        let active = extract_flux2_lora_slots("flux-2-dev", true, &primary_ck, slots_turbo.clone());
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].slot_name, "turbo_lora");
        let key_with_lora = flux2_lora_cache_key(&active);
        assert_eq!(
            key_with_lora,
            vec![("turbo_lora".to_owned(), lora_ck.id().sha256.clone())]
        );
        let lora_set = load_flux2_lora_set(&active).unwrap().expect("non-empty LoraSet");
        assert_eq!(lora_set.len(), 1);

        // Gated off on Dev + turbo=false and Klein + turbo=true
        let inactive_base =
            extract_flux2_lora_slots("flux-2-dev", false, &primary_ck, slots_turbo.clone());
        assert!(inactive_base.is_empty());
        assert_ne!(flux2_lora_cache_key(&inactive_base), key_with_lora);

        let inactive_klein =
            extract_flux2_lora_slots("flux-2-klein-9b", true, &primary_ck, slots_turbo);
        assert!(inactive_klein.is_empty());

        // Generic `"lora"` slot stays active even when `turbo == false`.
        let slots_generic = vec![("model", &primary_ck), ("lora", &lora_ck)];
        let generic_active =
            extract_flux2_lora_slots("flux-2-dev", false, &primary_ck, slots_generic);
        assert_eq!(generic_active.len(), 1);
        assert_eq!(generic_active[0].slot_name, "lora");

        // Multiple simultaneously bound LoRA slots must receive distinct `adapter.name` values
        // so `Engine::lora_cache` never aliases GPU `(A, B)` buffers across adapters.
        let slots_multi = vec![
            ("model", &primary_ck),
            ("turbo_lora", &lora_ck),
            ("style_lora", &lora_ck),
        ];
        let multi_active = extract_flux2_lora_slots("flux-2-dev", true, &primary_ck, slots_multi);
        assert_eq!(multi_active.len(), 2);
        let multi_set = load_flux2_lora_set(&multi_active)
            .unwrap()
            .expect("multi LoraSet");
        assert_eq!(multi_set.len(), 2);
        let names: Vec<&str> = multi_set.adapters().iter().map(|a| a.name.as_str()).collect();
        assert_ne!(names[0], names[1]);
        assert_eq!(names[0], format!("style_lora:{}", lora_ck.id().sha256));
        assert_eq!(names[1], format!("turbo_lora:{}", lora_ck.id().sha256));
    }

    #[test]
    fn flux2_rewrites_prompt_mentions_and_handles_upscale_denoise() {
        use serde_json::json;

        let mut inputs = StagedInputs::empty();
        inputs.insert("in0", PathBuf::from("/tmp/cat.png"));
        inputs.insert("in1", PathBuf::from("/tmp/sofa.png"));

        // 1. Prompt references preserve keys and forward already-rendered prompt text (xs-253).
        let extras = Flux2RequestExtras::from_payload_with_entrypoint(
            &json!({
                "instructions": {
                    "text": "place image 1 sleeping on image 2",
                    "references": [
                        {"key": "cat.1", "type": "image", "file": "in0"},
                        {"key": "sofa", "type": "image", "file": "in1"}
                    ]
                }
            }),
            "image",
            &inputs,
        )
        .unwrap();
        assert_eq!(extras.reference_keys, vec!["cat.1", "sofa"]);
        assert_eq!(
            resolve_flux2_effective_prompt("place image 1 sleeping on image 2", &extras),
            "place image 1 sleeping on image 2"
        );

        // 2. `upscale` entrypoint defaults `denoise` to 0.6 and substitutes `UPSCALE_PROMPT` for empty prompt.
        let up_extras = Flux2RequestExtras::from_payload_with_entrypoint(
            &json!({"image": {"file": "in0"}}),
            "upscale",
            &inputs,
        )
        .unwrap();
        assert!(up_extras.upscale);
        assert_eq!(up_extras.denoise, Some(flux_2::FLUX2_UPSCALE_DEFAULT_DENOISE));
        assert_eq!(
            resolve_flux2_effective_prompt("", &up_extras),
            flux_2::UPSCALE_PROMPT
        );

        // 3. Explicit `denoise` overrides default and validates (0.0, 1.0].
        let up_custom = Flux2RequestExtras::from_payload_with_entrypoint(
            &json!({"image": {"file": "in0"}, "denoise": 0.45}),
            "upscale",
            &inputs,
        )
        .unwrap();
        assert_eq!(up_custom.denoise, Some(0.45));
        assert!(
            Flux2RequestExtras::from_payload_with_entrypoint(
                &json!({"denoise": 0.0}),
                "upscale",
                &inputs
            )
            .is_err()
        );

        // 4. `flux-2/upscale` preserves non-square input aspect ratio (16:9 and 3:4) at 4 MP
        //    when `width`/`height`/`aspect_ratio` are omitted.
        let (up_w16, up_h16) =
            resolve_flux2_upscale_dimensions(2048, 2048, &up_extras, Some((1280, 720))).unwrap();
        assert!(up_w16 > up_h16, "16:9 upscale must stay landscape, got {up_w16}x{up_h16}");
        assert_eq!(up_w16 % flux_2::FLUX2_PATCH_PX, 0);
        assert_eq!(up_h16 % flux_2::FLUX2_PATCH_PX, 0);
        assert!(u64::from(up_w16) * u64::from(up_h16) >= 3_800_000);

        let (up_w34, up_h34) =
            resolve_flux2_upscale_dimensions(2048, 2048, &up_extras, Some((600, 800))).unwrap();
        assert!(up_h34 > up_w34, "3:4 upscale must stay portrait, got {up_w34}x{up_h34}");
        assert_eq!(up_w34 % flux_2::FLUX2_PATCH_PX, 0);
        assert_eq!(up_h34 % flux_2::FLUX2_PATCH_PX, 0);

        let up_explicit = Flux2RequestExtras::from_payload_with_entrypoint(
            &json!({"image": {"file": "in0"}, "aspect_ratio": "1:1"}),
            "upscale",
            &inputs,
        )
        .unwrap();
        assert_eq!(
            resolve_flux2_upscale_dimensions(2048, 2048, &up_explicit, Some((1280, 720))).unwrap(),
            (2048, 2048)
        );

        // 5. `edit_frame` parses cleanly, validates bounds, and derives framed output aspect ratio.
        let framed = Flux2RequestExtras::from_payload(
            &json!({
                "prompt": {
                    "text": "extend <hero> left and right",
                    "references": [{"key": "hero", "type": "image", "file": "in0", "role": "edit"}]
                },
                "edit_frame": {"x": -0.5, "y": 0.0, "w": 2.0, "h": 1.0}
            }),
            &inputs,
        )
        .unwrap();
        assert_eq!(
            framed.edit_frame,
            Some(EditFrame {
                x: -0.5,
                y: 0.0,
                w: 2.0,
                h: 1.0,
            })
        );
        let (fw, fh) =
            resolve_flux2_upscale_dimensions(1024, 1024, &framed, Some((768, 1024))).unwrap();
        assert!(fw > fh, "2x horizontal outpaint of 3:4 must be landscape, got {fw}x{fh}");
        assert_eq!(fw % flux_2::FLUX2_PATCH_PX, 0);
        assert_eq!(fh % flux_2::FLUX2_PATCH_PX, 0);

        // 6. Small `<edit:...>` target (e.g. 480x576 ≈ 0.26 MP) floors at 1.0 MP preserving aspect ratio.
        let small_edit = Flux2RequestExtras::from_payload(
            &json!({
                "prompt": {
                    "text": "recolor <hero>",
                    "references": [{"key": "hero", "type": "image", "file": "in0", "role": "edit"}]
                }
            }),
            &inputs,
        )
        .unwrap();
        let (sw, sh) =
            resolve_flux2_upscale_dimensions(2048, 2048, &small_edit, Some((480, 576))).unwrap();
        assert!(
            sh > sw,
            "5:6 portrait edit must stay portrait, got {sw}x{sh}"
        );
        assert!(
            u64::from(sw) * u64::from(sh) >= 950_000,
            "small edit must floor at ~1.0 MP, got {sw}x{sh}"
        );
        assert!(
            Flux2RequestExtras::from_payload(
                &json!({"edit_frame": {"x": 0.0, "y": 0.0, "w": 0.0, "h": 1.0}}),
                &inputs,
            )
            .is_err()
        );
    }

    #[test]
    fn extract_and_load_flux2_turbo_lora_from_model_component() {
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
            class: ClassRef::new("flux2.dit", "1", "Flux2Transformer2DModel"),
            config: Config::default(),
            tensors: vec![TfTensor {
                key: "single_transformer_blocks.0.proj_mlp.weight".into(),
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

        // Legacy Python `packages/flux-2/flux_2/turbo.py:22` stores Turbo LoRA under `"model"`.
        let mut cfg = Config::new();
        cfg.insert("lora_alpha".into(), serde_json::json!(4.0));
        let turbo_model_ck = make_ck(Component {
            name: "model".into(),
            class: ClassRef::new("flux2.lora", "1", "Flux2TurboLoRA"),
            config: cfg,
            tensors: vec![
                TfTensor {
                    key: "transformer.single_transformer_blocks.0.proj_mlp.lora_A.weight".into(),
                    dtype: TfDtype::BF16,
                    shape: vec![r as u64, d as u64],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: a_off,
                        length: a_len,
                    }),
                },
                TfTensor {
                    key: "transformer.single_transformer_blocks.0.proj_mlp.lora_B.weight".into(),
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

        let slots = [
            ("image.models.model", &primary_ck),
            ("image.models.turbo_lora", &turbo_model_ck),
        ];
        let active = extract_flux2_lora_slots("flux-2-dev", true, &primary_ck, slots);
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].slot_name, "image.models.turbo_lora");

        let lora_set = load_flux2_lora_set(&active)
            .unwrap()
            .expect("model-component turbo_lora must load into LoraSet");
        assert_eq!(lora_set.len(), 1);
    }

    #[test]
    fn flux2_rtx_4090_usable_vram_enables_coresident_vae_and_preserves_warm_key() {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;
        let rtx_4090_usable = 23_058 * MIB;
        let rtx_4090_total = 24_082 * MIB;

        // Every RTX 4090 reports ~23,058 MiB usable (< 24 GiB = 24,576 MiB); lowering the
        // threshold to 20 GiB ensures 4090 takes the co-resident warm-runner path instead of
        // dropping all 56 pinned host slabs, Turbo LoRA, and StepGraphs on every invoke.
        assert_eq!(FLUX2_CORESIDENT_VAE_MIN_VRAM, 20 * GIB);
        assert!(
            flux2_allows_coresident_vae(rtx_4090_usable),
            "23,058 MiB RTX 4090 usable VRAM must select coresident_vae == true"
        );
        assert!(flux2_allows_coresident_vae(rtx_4090_total));
        assert!(flux2_allows_coresident_vae(20 * GIB));
        assert!(!flux2_allows_coresident_vae(20 * GIB - 1));
        assert!(!flux2_allows_coresident_vae(16 * GIB));

        // Warm cache key stays identical across invokes at 23,058 MiB usable VRAM so the warm
        // runner is preserved in `ConstructionWarmCache`.
        let k1 = build_flux2_warm_key(
            0,
            rtx_4090_usable,
            "flux-2-dev",
            "deadbeef",
            "vae-fp",
            1024,
            1024,
            512,
            true,
            &[],
            QuantPolicy::auto(),
        );
        let k2 = build_flux2_warm_key(
            0,
            rtx_4090_usable,
            "flux-2-dev",
            "deadbeef",
            "vae-fp",
            1024,
            1024,
            512,
            true,
            &[],
            QuantPolicy::auto(),
        );
        assert_eq!(k1, k2);

        // Aspect/resolution and `txt_tokens` changes also hit the same resident base key
        // (`Flux2GpuRunner::ensure_geometry` rebinds step state & RoPE without reloading DiT weights).
        let k_wide = build_flux2_warm_key(
            0,
            rtx_4090_usable,
            "flux-2-dev",
            "deadbeef",
            "vae-fp",
            1536,
            896,
            256,
            false,
            &[],
            QuantPolicy::auto(),
        );
        assert_eq!(k1, k_wide);
    }

    #[test]
    fn flux2_prepare_decoded_references_applies_edit_frame_and_rejects_prompt_upsampling_true() {
        use serde_json::json;

        // 1. `prompt_upsampling`: omitted, null, and false are accepted; true and non-boolean fail loudly.
        assert!(Flux2RequestExtras::from_payload(&json!({}), &StagedInputs::empty()).is_ok());
        assert!(
            Flux2RequestExtras::from_payload(
                &json!({"prompt_upsampling": null}),
                &StagedInputs::empty()
            )
            .is_ok()
        );
        assert!(
            Flux2RequestExtras::from_payload(
                &json!({"prompt_upsampling": false}),
                &StagedInputs::empty()
            )
            .is_ok()
        );
        let err_true = Flux2RequestExtras::from_payload(
            &json!({"prompt_upsampling": true}),
            &StagedInputs::empty(),
        )
        .unwrap_err();
        assert!(
            err_true.contains("prompt_upsampling"),
            "expected explicit prompt_upsampling refusal, got: {err_true}"
        );
        assert!(
            Flux2RequestExtras::from_payload(
                &json!({"prompt_upsampling": "yes"}),
                &StagedInputs::empty()
            )
            .is_err()
        );

        // 2. `prepare_flux2_decoded_references` applies `edit_frame` crop/outpaint once up front
        //    (shared by both `coresident_vae` and constrained-VRAM `!coresident_vae` paths so
        //    `< 20 GiB` GPUs never discard crop/outpaint via a shadowing re-decode!).
        // Build a 16x16 image whose left half is red (200, 10, 10) and right half is blue (10, 10, 200).
        let mut src_rgb = Vec::with_capacity(16 * 16 * 3);
        for _y in 0..16 {
            for x in 0..16 {
                if x < 8 {
                    src_rgb.extend_from_slice(&[200, 10, 10]);
                } else {
                    src_rgb.extend_from_slice(&[10, 10, 200]);
                }
            }
        }
        // Horizontal outpaint frame extending 2x wider (`x = -0.5, w = 2.0`) -> produces an
        // outpaint mask and resizes `decoded_refs[0]` to the target canvas dimensions.
        let extras = Flux2RequestExtras {
            references: vec![ImageInputSource::InlineRgb {
                width: 16,
                height: 16,
                rgb: src_rgb,
            }],
            has_edit_target: true,
            explicit_dimensions: true,
            edit_frame: Some(EditFrame {
                x: -0.5,
                y: 0.0,
                w: 2.0,
                h: 1.0,
            }),
            ..Flux2RequestExtras::default()
        };
        let (decoded_refs, eff_w, eff_h, outpaint_mask) =
            prepare_flux2_decoded_references(64, 32, &extras).unwrap();
        assert_eq!((eff_w, eff_h), (64, 32));
        assert_eq!(decoded_refs.len(), 1);
        assert_eq!(
            (decoded_refs[0].0, decoded_refs[0].1),
            (64, 32),
            "decoded_refs[0] must carry the prepared 64x32 outpaint frame, not raw 16x16"
        );
        let mask = outpaint_mask.expect("outpaint edit_frame must produce outpaint mask");
        assert_eq!(mask.len(), 64 * 32);
        assert!(mask.contains(&0), "source interior must be preserved (mask == 0)");
        assert!(mask.contains(&255), "outpainted wings must be marked editable (mask == 255)");
    }

    #[test]
    fn flux2_extracts_and_loads_composed_adapter_view_on_primary_checkpoint() {
        use tensorfs::format::{
            Body, ClassRef, Component, Config, Dtype as TfDtype, Header, Location, Metadata,
            Tensor as TfTensor,
        };
        use tensorfs::store::Store;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();

        let d = 8usize;
        let r = 2usize;
        let mut chunk = Vec::new();
        let mut push_f32 = |vals: &[f32]| -> (u64, u64) {
            let rem = chunk.len() % 4096;
            if rem != 0 {
                chunk.resize(chunk.len() + (4096 - rem), 0);
            }
            let off = chunk.len() as u64;
            for &v in vals {
                chunk.extend_from_slice(&v.to_le_bytes());
            }
            (off, (vals.len() * 4) as u64)
        };
        let (base_off, base_len) = push_f32(&vec![0.1f32; d * d]);
        let (a_off, a_len) = push_f32(&vec![0.25f32; r * d]);
        let (b_off, b_len) = push_f32(&vec![0.5f32; d * r]);
        let obj = store.put_bytes(&chunk).unwrap();
        let graph_json = serde_json::json!({
            "adapters": [{"ref": "user/flux2-style@0.1.0", "scale": 0.75, "component": "transformer"}],
            "layers": [{
                "component": "transformer",
                "target": "transformer_blocks.0.attn.to_q",
                "adapter": "adapter_0",
                "rank": r,
                "alpha": 4.0,
                "strength": 0.75
            }]
        });
        let graph_obj = store
            .put_bytes(&serde_json::to_vec(&graph_json).unwrap())
            .unwrap();
        let mut assets = BTreeMap::new();
        assets.insert(COMPOSED_ADAPTER_GRAPH_ASSET.to_owned(), graph_obj);

        let loc = |offset, length| Body::Data(Location { chunk: 0, offset, length });
        let comp = Component {
            name: "transformer".into(),
            class: ClassRef::new("flux2", "1", "Flux2Transformer2DModel"),
            config: Config::default(),
            tensors: vec![
                TfTensor {
                    key: "transformer_blocks.0.attn.to_q.base_layer.weight".into(),
                    dtype: TfDtype::F32,
                    shape: vec![d as u64, d as u64],
                    body: loc(base_off, base_len),
                },
                TfTensor {
                    key: "transformer_blocks.0.attn.to_q.lora_A.adapter_0.weight".into(),
                    dtype: TfDtype::F32,
                    shape: vec![r as u64, d as u64],
                    body: loc(a_off, a_len),
                },
                TfTensor {
                    key: "transformer_blocks.0.attn.to_q.lora_B.adapter_0.weight".into(),
                    dtype: TfDtype::F32,
                    shape: vec![d as u64, r as u64],
                    body: loc(b_off, b_len),
                },
            ],
            assets,
            ..Default::default()
        };
        let hdr = Header::new(vec![obj], None, vec![comp], Metadata::new()).unwrap();
        let r_ref = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
        let composed_ck = Arc::new(store.checkpoint_by_digest(&r_ref.sha256).unwrap());

        let extracted = extract_flux2_lora_slots(
            "flux-2-klein-9b",
            true,
            &composed_ck,
            [("image.models.model", &composed_ck)],
        );
        assert_eq!(extracted.len(), 1);
        assert_eq!(extracted[0].slot_name, "__composed_view__");

        let loaded = load_flux2_lora_set(&extracted)
            .unwrap()
            .expect("composed view must produce a non-empty LoraSet");
        assert_eq!(loaded.len(), 1);
        assert!((loaded.adapters()[0].strength - 0.75).abs() < 1e-6);

        // An inactive dual-slot `"image.models.full"` bundle carrying a composed adapter view
        // must never leak its adapter onto a plain active primary checkpoint.
        let plain_comp = Component {
            name: "transformer".into(),
            class: ClassRef::new("flux2", "1", "Flux2Transformer2DModel"),
            config: Config::default(),
            tensors: vec![TfTensor {
                key: "transformer_blocks.0.attn.to_q.weight".into(),
                dtype: TfDtype::F32,
                shape: vec![d as u64, d as u64],
                body: loc(base_off, base_len),
            }],
            assets: BTreeMap::new(),
            ..Default::default()
        };
        let plain_hdr = Header::new(
            vec![store.put_bytes(&chunk).unwrap()],
            None,
            vec![plain_comp],
            Metadata::new(),
        )
        .unwrap();
        let plain_ref = store.put_bytes(&plain_hdr.to_cbor().unwrap()).unwrap();
        let plain_ck = Arc::new(store.checkpoint_by_digest(&plain_ref.sha256).unwrap());
        let leaked = extract_flux2_lora_slots(
            "flux-2-klein-9b",
            true,
            &plain_ck,
            [
                ("image.models.model", &plain_ck),
                ("image.models.full", &composed_ck),
            ],
        );
        assert!(
            leaked.is_empty(),
            "inactive full/model DiT slots must never leak adapters onto active_dit"
        );
    }

    #[test]
    fn cm003_flux2_dev_falls_back_to_28_steps_without_turbo_lora_and_klein_stays_4_steps() {
        // [dev] without a bound turbo_lora slot falls back from 8-step turbo to 28-step / guidance 4.0 (never 50!).
        let (eff_turbo, eff_steps, eff_g) =
            resolve_flux2_effective_sampling("flux-2-dev", true, 8, 2.5, &[]);
        assert!(!eff_turbo);
        assert_eq!(eff_steps, 28);
        assert!((eff_g - 4.0).abs() < 1e-6);

        // [dev] with explicit turbo=false stays 28 steps / guidance 4.0.
        let (eff_turbo_b, eff_steps_b, eff_g_b) =
            resolve_flux2_effective_sampling("flux-2-dev", false, 28, 4.0, &[]);
        assert!(!eff_turbo_b);
        assert_eq!(eff_steps_b, 28);
        assert!((eff_g_b - 4.0).abs() < 1e-6);

        // Klein 9B & 4B stay at 4 distilled steps / guidance 1.0 regardless of turbo flag.
        for v in ["flux-2-klein-9b", "flux-2-klein-4b"] {
            let (kt, ks, kg) = resolve_flux2_effective_sampling(v, false, 4, 1.0, &[]);
            assert!(!kt);
            assert_eq!(ks, 4);
            assert!((kg - 1.0).abs() < 1e-6);
            // cr-356: distilled Klein takes no guidance when omitted, and refuses explicit non-1.0 guidance.
            assert_eq!(resolve_flux2_guidance_for_variant(v, false, 1.0).unwrap(), None);
            assert!(resolve_flux2_guidance_for_variant(v, true, 8.0).is_err());
        }
        // FLUX.2 [dev] forwards explicit embedded guidance cleanly (e.g. 1.0 vs 8.0).
        assert_eq!(
            resolve_flux2_guidance_for_variant("flux-2-dev", true, 1.0).unwrap(),
            Some(1.0)
        );
        assert_eq!(
            resolve_flux2_guidance_for_variant("flux-2-dev", true, 8.0).unwrap(),
            Some(8.0)
        );
    }

    #[test]
    fn flux2_model_app_enforces_2mp_default_author_recipes_and_deny_unknown_fields() {
        let meta_klein = PrepareMeta {
            application: "flux_2:app",
            variant_name: "flux-2-klein-9b",
            block_count: 24,
            residency_mode: None,
            output_schema: None,
        };
        let (klein_req, klein_adj, klein_pre) = Flux2App::parse_request(
            "image",
            &json!({"instructions": {"text": "a brass compass", "references": []}}),
            &StagedInputs::empty(),
            &meta_klein,
        )
        .unwrap();
        assert_eq!((klein_req.params.width, klein_req.params.height), (1456, 1456));
        assert_eq!(klein_req.params.steps, 4);
        assert!((klein_req.params.guidance_scale - 1.0).abs() < 1e-6);
        assert!(!klein_req.params.turbo);
        assert!(klein_adj.is_empty());
        assert!(klein_pre.is_some());

        let meta_dev = PrepareMeta {
            application: "flux_2:app",
            variant_name: "flux-2-dev",
            block_count: 57,
            residency_mode: None,
            output_schema: None,
        };
        let (dev_turbo, _, _) =
            Flux2App::parse_request("generate", &json!({"prompt": "a cabin"}), &StagedInputs::empty(), &meta_dev)
                .unwrap();
        assert_eq!((dev_turbo.params.width, dev_turbo.params.height), (1456, 1456));
        assert!(dev_turbo.params.turbo);
        assert_eq!(dev_turbo.params.steps, 8);
        assert!((dev_turbo.params.guidance_scale - 2.5).abs() < 1e-6);

        let (dev_base, _, _) = Flux2App::parse_request(
            "generate",
            &json!({"prompt": "a cabin", "turbo": false}),
            &StagedInputs::empty(),
            &meta_dev,
        )
        .unwrap();
        assert!(!dev_base.params.turbo);
        assert_eq!(dev_base.params.steps, 28);
        assert!((dev_base.params.guidance_scale - 4.0).abs() < 1e-6);

        // Unknown internal field is refused loudly via `deny_unknown_fields`.
        let err = Flux2App::parse_request(
            "generate",
            &json!({"prompt": "a cabin", "invented_knob": 99}),
            &StagedInputs::empty(),
            &meta_klein,
        )
        .unwrap_err();
        assert!(err.contains("invented_knob") || err.contains("unknown field"));

        // Manifest validation refuses fields absent from Flux2App's typed Request.
        let m_err = Flux2App::validate_manifest_fields(&["prompt".into(), "mystery_param".into()])
            .unwrap_err();
        assert!(m_err.contains("mystery_param"));
    }

    fn encode_base64_for_test(input: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
        for chunk in input.chunks(3) {
            let b0 = u32::from(chunk[0]);
            let b1 = if chunk.len() > 1 { u32::from(chunk[1]) } else { 0 };
            let b2 = if chunk.len() > 2 { u32::from(chunk[2]) } else { 0 };
            let n = (b0 << 16) | (b1 << 8) | b2;
            out.push(TABLE[((n >> 18) & 63) as usize] as char);
            out.push(TABLE[((n >> 12) & 63) as usize] as char);
            if chunk.len() > 1 {
                out.push(TABLE[((n >> 6) & 63) as usize] as char);
            } else {
                out.push('=');
            }
            if chunk.len() > 2 {
                out.push(TABLE[(n & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
        out
    }
}
