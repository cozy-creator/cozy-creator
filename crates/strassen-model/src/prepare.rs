//! Shared wire preparation, image-diffusion request planning, and checked access to
//! model-specific requests.
use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;

use cozy_plugin_spec::{AspectRatio, ModelSpec, PromptInput, StagedMedia};
use serde_json::Value;
use strassen::adapter::ModelWorkload;
use strassen_media::{character_picture_size, edit_frame::EditFrame, kept_size::{Fit, KeptSize}};

use crate::boundary::BoundaryWirePolicy;
use crate::ctx::BoundReferenceRecord;
use crate::entrypoint_pkg::{
    CustomSlotMountFn, EntrypointMountPlan, ImageDitPrepareSummary, StagedMediaRegistration,
    TypedEntrypointPackage,
};
use crate::geometry::{ImageCanvasSpec, author_edit_frame, validated_edit_frame};
use crate::staged_media::probe_staged_image_dims;
use crate::text_encoder::TextEncodeRequest;
use crate::{ModelError, Result};

pub fn check_retired_fields(spec: &ModelSpec, entrypoint: &str, payload: &Value) -> Result<()> {
    if let Some(fields) = payload.as_object() {
        for key in fields.keys() {
            spec.check_retired_field(Some(entrypoint), key)?;
        }
    }
    Ok(())
}

/// Canonicalize reference maps before typed parsing erases the distinction
/// between ordered lists and unordered maps. Array order is author-provided.
pub(crate) fn normalize_reference_maps(payload: &mut Value) {
    if let Some(refs) = payload.get_mut("prompt").and_then(|p| p.get_mut("references"))
        && let Some(map) = refs.as_object_mut()
    {
        map.sort_keys();
    }
    if let Some(Value::Object(map)) = payload.get_mut("references") {
        map.sort_keys();
    }
}

/// Normalize a raw wire payload against `spec` for `entrypoint`: refuse retired fields, turn
/// `null` into `{}`, and canonicalize reference maps deterministically.
pub(crate) fn normalize_request_for_spec(
    spec: &ModelSpec,
    entrypoint: &str,
    mut payload: Value,
) -> Result<Value> {
    check_retired_fields(spec, entrypoint, &payload)?;
    if payload.is_null() {
        payload = Value::Object(Default::default());
    }
    normalize_reference_maps(&mut payload);
    Ok(payload)
}

pub fn positive_steps(steps: Option<i64>, default: usize) -> Result<usize> {
    match steps {
        None => Ok(default),
        Some(s) if s > 0 => Ok(s as usize),
        Some(s) => Err(ModelError::InvalidInput(format!("`steps` must be >= 1, got {s}"))),
    }
}

/// Validate an optional image-to-image strength before applying the endpoint default.
pub fn denoise_strength(value: Option<f64>) -> Result<Option<f64>> {
    if let Some(d) = value && (!d.is_finite() || d <= 0.0 || d > 1.0) {
        return Err(ModelError::InvalidInput(format!(
            "`denoise` ({d}) must be finite and in (0.0, 1.0]"
        )));
    }
    Ok(value)
}

pub fn bounded_steps(value: Option<i64>, default: usize, max: i64) -> Result<usize> {
    match value {
        Some(s) if !(1..=max).contains(&s) => Err(ModelError::InvalidInput(format!(
            "`steps` ({s}) must be in 1..={max}"
        ))),
        Some(s) => Ok(s as usize),
        None => Ok(default),
    }
}

pub fn image_guidance(value: Option<f64>, default: f32) -> Result<f32> {
    match value {
        Some(g) if !g.is_finite() || !(0.0..=50.0).contains(&g) => Err(ModelError::InvalidInput(
            format!("`guidance` ({g}) must be finite and in 0.0..=50.0"),
        )),
        Some(g) => Ok(g as f32),
        None => Ok(default),
    }
}

/// Extract an optional runtime-only argument before parsing the catalog type.
/// Match ModelInputs alias handling, including null and duplicate keys.
pub fn take_wire_field<T: serde::de::DeserializeOwned>(
    payload: &mut Value,
    entrypoint: &'static str,
    field: &'static str,
    aliases: &[&'static str],
) -> Result<Option<T>> {
    let Some(map) = payload.as_object_mut() else {
        return Ok(None);
    };
    let raw = cozy_plugin_spec::__private::take_field_or_alias(entrypoint, map, field, aliases)?;
    raw.filter(|v| !v.is_null())
        .map(|v| cozy_plugin_spec::__private::deserialize_field(field, v))
        .transpose()
        .map_err(Into::into)
}

/// Immutable resolved image reference shared by admission geometry and execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedImageRef {
    pub artifact_id: String,
    pub digest: String,
    pub is_edit: bool,
    pub src_width: u32,
    pub src_height: u32,
    pub prep_width: u32,
    pub prep_height: u32,
    /// The body sheet of the Character whose face sheet this is: the model gets both as one picture (`join_character_sheets`).
    pub body_sheet: Option<ResolvedBodySheet>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedBodySheet {
    pub artifact_id: String,
    pub digest: String,
}

/// Immutable resolved image-diffusion layout shared by typed preparation & `req.prepared::<_>()`.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageDitResolvedLayout {
    pub effective_prompt: String,
    pub negative_prompt: String,
    pub width: u32,
    pub height: u32,
    pub rows: u32,
    pub cols: u32,
    pub steps: usize,
    pub guidance_scale: f32,
    pub seed: u64,
    pub turbo: bool,
    pub upscale: bool,
    pub denoise: f64,
    pub has_edit_target: bool,
    pub edit_frame: Option<EditFrame>,
    pub references: Vec<ResolvedImageRef>,
    pub init_artifact_id: Option<String>,
    pub init_digest: Option<String>,
    pub single_ref_crop_box: Option<(u32, u32, u32, u32)>,
    /// How the first reference comes in, and how the result goes back to its size (`ImageDitEditFinish`).
    pub kept_size: Option<KeptSize>,
    pub total_ref_tokens: u32,
}

impl ImageDitResolvedLayout {
    /// The layout of the `attempt`th try at an extension: from another seed.
    pub fn tried(&self, attempt: u64) -> Self {
        Self { seed: self.seed.wrapping_add(attempt), ..self.clone() }
    }

    pub fn edit_frame_parsed(&self, op: &str) -> strassen::prelude::Result<Option<EditFrame>> {
        author_edit_frame(self.edit_frame, op)
    }

    pub fn ref_digests(&self, include_init: bool, fallback_to_artifact_id: bool) -> Vec<String> {
        let extra = include_init
            .then(|| self.init_artifact_id.as_deref().map(|id| (id, self.init_digest.as_deref())))
            .flatten();
        resolved_ref_digests(&self.references, extra, fallback_to_artifact_id)
    }
}

/// Common typed request fields shared across standard image-diffusion entrypoints.
#[derive(Debug, Clone, Default)]
pub struct ImageDitRequestInput {
    pub prompt: PromptInput,
    pub aspect_ratio: Option<AspectRatio>,
    pub megapixels: Option<f64>,
    pub seed: Option<u64>,
    pub steps: Option<i64>,
    pub guidance: Option<f64>,
    pub negative_prompt: Option<String>,
    pub edit_frame: Option<EditFrame>,
    pub init_image: Option<StagedMedia>,
    pub turbo: bool,
    pub upscale: bool,
    pub denoise: Option<f64>,
    /// The body sheet of each reference that is a Character's face sheet, in the references' order (`join_character_sheets`).
    pub body_sheets: Vec<Option<StagedMedia>>,
    /// The result is as large as the edited picture, to the pixel.
    pub keep_size: bool,
}

impl ImageDitRequestInput {
    pub fn for_prompt(
        prompt: PromptInput,
        aspect_ratio: Option<AspectRatio>,
        megapixels: Option<f64>,
        seed: Option<u64>,
        turbo: bool,
        edit_frame: Option<EditFrame>,
    ) -> Self {
        Self { prompt, aspect_ratio, megapixels, seed, turbo, edit_frame, ..Default::default() }
    }
}

/// Model-specific geometry & staging policy configuring [`plan_image_dit_geometry`].
#[derive(Debug, Clone, Copy)]
pub struct ImageDitGeometryPolicy<'a> {
    pub model_name: &'a str,
    pub ref_id_prefix: &'a str,
    pub init_id_prefix: &'a str,
    pub canvas: ImageCanvasSpec,
    pub block_inheritance: bool,
    pub inherits_target: bool,
    pub has_edit_target: bool,
    pub fallback_ref_dims: Option<(u32, u32)>,
    /// How the original brings in a picture whose sides don't fit its steps.
    pub fit: Fit,
}

/// Model-specific derived values finalizing a [`PlannedImageDitGeometry`] into
/// `(ImageDitResolvedLayout, ImageDitPrepareSummary)`.
#[derive(Debug, Clone)]
pub struct ImageDitPlanExtras {
    pub effective_prompt: String,
    pub steps: usize,
    pub guidance_scale: Option<f32>,
    pub denoise: f64,
    pub upscale_denoise: Option<f64>,
    pub text_tokens: u32,
    pub edit_preserve: bool,
    pub single_ref_crop_box: Option<(u32, u32, u32, u32)>,
}

/// Resolved canvas, staged media registrations, bound digests, and reference token accounting.
#[derive(Debug, Clone)]
pub struct PlannedImageDitGeometry {
    pub width: u32,
    pub height: u32,
    pub patch_px: u32,
    pub has_edit_target: bool,
    pub explicit_dimensions: bool,
    pub adjustments: Vec<Value>,
    pub edit_frame: Option<EditFrame>,
    pub first_media_dims: Option<(u32, u32)>,
    pub references: Vec<ResolvedImageRef>,
    pub total_ref_tokens: u32,
    pub kept_size: Option<KeptSize>,
    pub staged_media: Vec<StagedMediaRegistration>,
    pub staged_media_digests: BTreeMap<String, String>,
    pub bound_references: Vec<BoundReferenceRecord>,
    pub init_artifact_id: Option<String>,
    pub init_digest: Option<String>,
}

impl PlannedImageDitGeometry {
    /// Finalize into `(ImageDitResolvedLayout, ImageDitPrepareSummary)` in one move with zero
    /// field-copying boilerplate across model crates.
    pub fn finish(
        self,
        input: ImageDitRequestInput,
        extras: ImageDitPlanExtras,
    ) -> (ImageDitResolvedLayout, ImageDitPrepareSummary) {
        let seed = input.seed.unwrap_or(42);
        let summary = ImageDitPrepareSummary {
            prompt: extras.effective_prompt.clone(),
            width: self.width, height: self.height, steps: extras.steps, seed, turbo: input.turbo,
            text_tokens: extras.text_tokens, reference_tokens: self.total_ref_tokens,
            reference_count: self.references.len(),
            aspect_ratio: input.aspect_ratio.map(|a| a.as_str().to_owned()),
            guidance_scale: extras.guidance_scale,
            upscale_denoise: extras.upscale_denoise, edit_preserve: extras.edit_preserve,
            transparent: false, adjustments: self.adjustments, staged_media: self.staged_media,
            staged_media_digests: self.staged_media_digests, bound_references: self.bound_references,
        };
        let stride = self.patch_px.max(1);
        let layout = ImageDitResolvedLayout {
            effective_prompt: extras.effective_prompt,
            negative_prompt: input.negative_prompt.unwrap_or_default(),
            width: self.width, height: self.height,
            rows: self.height / stride, cols: self.width / stride,
            steps: extras.steps, guidance_scale: extras.guidance_scale.unwrap_or(1.0), seed,
            turbo: input.turbo, upscale: input.upscale, denoise: extras.denoise,
            has_edit_target: self.has_edit_target,
            edit_frame: self.edit_frame,
            references: self.references, init_artifact_id: self.init_artifact_id,
            init_digest: self.init_digest, single_ref_crop_box: extras.single_ref_crop_box.filter(|_| self.kept_size.is_none()),
            kept_size: self.kept_size,
            total_ref_tokens: self.total_ref_tokens,
        };
        (layout, summary)
    }
}

/// Shared image-diffusion geometry, staged media registration, and reference token planner.
pub fn plan_image_dit_geometry<F>(
    policy: ImageDitGeometryPolicy<'_>,
    input: &ImageDitRequestInput,
    references: &[StagedMedia],
    overrides: (Option<u32>, Option<u32>),
    is_staged: bool,
    mut resolve_ref_dims: F,
) -> Result<PlannedImageDitGeometry>
where
    F: FnMut(usize, u32, u32, u32, u32, Option<EditFrame>) -> Result<(u32, u32)>,
{
    let edit_frame = validated_edit_frame(input.edit_frame)?;
    let base = policy.canvas.resolve_base_canvas(
        policy.model_name, input.aspect_ratio.as_ref(), input.megapixels, overrides,
    )?;

    let (mut staged_media, mut staged_media_digests, mut bound_references) =
        (Vec::new(), BTreeMap::new(), Vec::new());
    let (mut first_media_dims, mut init_artifact_id, mut init_digest) = (None, None, None);

    if is_staged {
        if let Some(ref init) = input.init_image {
            first_media_dims = probe_staged_image_dims(init);
            let sanitized = init.id().replace(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-', "_");
            let art_id = format!("{}_{sanitized}", policy.init_id_prefix);
            let (reg, dig) = StagedMediaRegistration::from_staged_image(art_id.clone(), init)?;
            if !dig.is_empty() {
                staged_media_digests.insert(art_id.clone(), dig.clone());
                init_digest = Some(dig);
            }
            staged_media.push(reg);
            init_artifact_id = Some(art_id);
        }
        if first_media_dims.is_none() {
            first_media_dims = references.iter().find_map(probe_staged_image_dims);
        }
    }

    // A size, a shape or a frame that the caller names goes first.
    let keeps = input.keep_size && !base.explicit_dimensions && edit_frame.is_none_or(|frame| frame.is_identity())
        && policy.has_edit_target && !policy.block_inheritance && !input.upscale && input.init_image.is_none();
    let kept_size = first_media_dims.filter(|_| keeps).and_then(|size| KeptSize::plan(size, &policy.canvas.makes(), input.megapixels.unwrap_or(0.0), policy.fit));
    let (width, height) = match kept_size {
        Some(kept) => kept.canvas,
        None => policy.canvas.apply_inherited_aspect(
            policy.model_name, &base, policy.block_inheritance, policy.inherits_target,
            if input.upscale { None } else { edit_frame }, first_media_dims,
        )?,
    };

    let default_src = policy.fallback_ref_dims.unwrap_or((width, height));
    let mut resolved_refs = Vec::with_capacity(references.len());
    let mut total_ref_tokens = 0u32;
    for (idx, media) in references.iter().enumerate() {
        let (mut src_w, mut src_h) = probe_staged_image_dims(media).unwrap_or(default_src);
        let body = input.body_sheets.get(idx).and_then(Option::as_ref);
        if let Some(body) = body {
            (src_w, src_h) = character_picture_size((src_w, src_h), probe_staged_image_dims(body).unwrap_or(default_src));
        }
        let (read_w, read_h) = kept_size.filter(|_| idx == 0).map_or((src_w, src_h), |kept| kept.given);
        let (prep_w, prep_h) = resolve_ref_dims(idx, read_w, read_h, width, height, edit_frame)?;
        total_ref_tokens = total_ref_tokens.saturating_add(policy.canvas.token_count(prep_w, prep_h));
        let art_id = format!("{}_{idx}", policy.ref_id_prefix);
        let is_edit = policy.has_edit_target && idx == 0;
        let mut stage = |art_id: &str, media: &StagedMedia| -> Result<String> {
            if !is_staged {
                return Ok(String::new());
            }
            let (reg, digest) = StagedMediaRegistration::from_staged_image(art_id.to_owned(), media)?;
            if !digest.is_empty() {
                staged_media_digests.insert(art_id.to_owned(), digest.clone());
            }
            staged_media.push(reg);
            bound_references.push(BoundReferenceRecord {
                digest: digest.clone(),
                role: if is_edit { "edit".into() } else { "reference".into() },
            });
            Ok(digest)
        };
        let digest = stage(&art_id, media)?;
        let body_sheet = match body {
            Some(body) => {
                let artifact_id = format!("{art_id}_body");
                Some(ResolvedBodySheet { digest: stage(&artifact_id, body)?, artifact_id })
            }
            None => None,
        };
        resolved_refs.push(ResolvedImageRef {
            artifact_id: art_id, digest, is_edit,
            src_width: src_w, src_height: src_h, prep_width: prep_w, prep_height: prep_h, body_sheet,
        });
    }

    Ok(PlannedImageDitGeometry {
        width, height, patch_px: policy.canvas.patch_px, has_edit_target: policy.has_edit_target,
        explicit_dimensions: base.explicit_dimensions, adjustments: base.adjustments, edit_frame,
        first_media_dims, references: resolved_refs, total_ref_tokens, kept_size, staged_media,
        staged_media_digests, bound_references, init_artifact_id, init_digest,
    })
}

/// Stage ordered reference images (`prefix_0`, `prefix_1`, ...) for a typed image-diffusion
/// prepare callback, reusing Engine's precomputed SHA-256 digests with zero disk I/O.
pub struct StagedImageReferenceBatch {
    pub resolved: Vec<ResolvedImageRef>,
    pub staged_media: Vec<StagedMediaRegistration>,
    pub staged_media_digests: BTreeMap<String, String>,
    pub bound_references: Vec<BoundReferenceRecord>,
}

/// Stage ordered [`StagedMedia`] references into a [`StagedImageReferenceBatch`].
pub fn stage_image_references(
    prefix: &str,
    references: &[StagedMedia],
    has_edit_target: bool,
    is_staged: bool,
) -> Result<StagedImageReferenceBatch> {
    let (mut resolved, mut staged_media, mut staged_media_digests, mut bound_references) = (
        Vec::with_capacity(references.len()),
        Vec::new(),
        BTreeMap::new(),
        Vec::new(),
    );
    for (idx, media) in references.iter().enumerate() {
        let artifact_id = format!("{prefix}_{idx}");
        let is_edit = has_edit_target && idx == 0;
        let (src_width, src_height) = probe_staged_image_dims(media).unwrap_or((0, 0));
        let mut digest = String::new();
        if is_staged {
            let (reg, dig) = StagedMediaRegistration::from_staged_image(artifact_id.clone(), media)?;
            if !dig.is_empty() {
                staged_media_digests.insert(artifact_id.clone(), dig.clone());
                digest = dig;
            } else {
                digest = media.id().to_owned();
            }
            staged_media.push(reg);
            bound_references.push(BoundReferenceRecord {
                digest: digest.clone(),
                role: if is_edit { "edit" } else { "reference" }.to_owned(),
            });
        }
        resolved.push(ResolvedImageRef {
            artifact_id,
            digest,
            is_edit,
            src_width,
            src_height,
            prep_width: src_width,
            prep_height: src_height,
            body_sheet: None,
        });
    }
    Ok(StagedImageReferenceBatch {
        resolved,
        staged_media,
        staged_media_digests,
        bound_references,
    })
}

/// Return a typed prepared layout attached by the runtime prepare hook, or build a fallback.
pub fn resolve_prepared_or<T: Any + Send + Sync + 'static>(
    req: &strassen::prelude::Request<'_>,
    op: &str,
    fallback: impl FnOnce() -> Result<T>,
) -> strassen::prelude::Result<Arc<T>> {
    if let Some(prepared) = req.prepared::<T>() {
        return Ok(prepared);
    }
    fallback().map(Arc::new).map_err(|e| strassen::prelude::AuthorError::InvalidOp {
        op: op.to_owned(),
        detail: e.to_string(),
    })
}

/// Collect ordered reference content digests for reference-conditioned latent noise streams.
pub(crate) fn resolved_ref_digests(
    refs: &[ResolvedImageRef],
    extra: Option<(&str, Option<&str>)>,
    fallback_to_artifact_id: bool,
) -> Vec<String> {
    let mut out: Vec<String> = refs
        .iter()
        .flat_map(|r| [Some((&r.artifact_id, &r.digest)), r.body_sheet.as_ref().map(|body| (&body.artifact_id, &body.digest))])
        .flatten()
        .map(|(artifact_id, digest)| if fallback_to_artifact_id && digest.is_empty() { artifact_id.clone() } else { digest.clone() })
        .collect();
    if let Some((art_id, digest)) = extra {
        let d = digest.filter(|s| !s.is_empty()).unwrap_or(if fallback_to_artifact_id { art_id } else { "" });
        out.push(d.to_owned());
    }
    out
}

/// Build a standard Image DiT [`TypedEntrypointPackage`] with `ModelWorkload::ImageDit`,
/// `wire_policy`, and declarative [`EntrypointMountPlan::image_dit`].
pub fn image_dit_package<C, E>(
    spec: &'static ModelSpec,
    wire_policy: BoundaryWirePolicy,
    vae_mount: CustomSlotMountFn,
    extract_dit_config: fn(&tensorfs::format::Component) -> std::result::Result<C, E>,
    te_max_layers: Option<usize>,
    te_fallback_template: Option<fn() -> TextEncodeRequest>,
    use_warm_key: bool,
) -> TypedEntrypointPackage
where
    C: serde::Serialize + 'static,
    E: std::fmt::Display + 'static,
{
    TypedEntrypointPackage::new(spec)
        .with_workload(ModelWorkload::ImageDit)
        .with_wire_policy(wire_policy)
        .with_mount_plan(move |weights, _| {
            let plan = EntrypointMountPlan::image_dit(
                std::sync::Arc::clone(&vae_mount),
                extract_dit_config,
                te_max_layers,
                te_fallback_template,
            );
            Ok(if use_warm_key { plan.with_image_dit_warm_key(weights) } else { plan })
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn explicit_sampling_values_keep_the_model_bounds_and_defaults() {
        assert_eq!(denoise_strength(None).unwrap(), None);
        assert_eq!(denoise_strength(Some(1.0)).unwrap(), Some(1.0));
        assert!(denoise_strength(Some(0.0)).is_err());
        assert_eq!(bounded_steps(None, 16, 50).unwrap(), 16);
        assert_eq!(bounded_steps(Some(50), 16, 50).unwrap(), 50);
        assert!(bounded_steps(Some(51), 16, 50).is_err());
        assert_eq!(image_guidance(Some(0.0), 3.5).unwrap(), 0.0);
        assert!(image_guidance(Some(f64::NAN), 3.5).is_err());
    }

    #[test]
    fn duplicate_runtime_alias_refused() {
        let take =
            |payload: &mut Value| take_wire_field::<u32>(payload, "generate", "steps", &["count"]);
        let mut raw = json!({"count":8,"seed":42});
        assert_eq!(take(&mut raw).unwrap(), Some(8));
        assert_eq!(raw, json!({"seed":42}));
        assert!(take(&mut json!({"steps":8,"count":8})).is_err());
        assert!(take(&mut json!({"steps":"bad"})).is_err());
        assert_eq!(take(&mut json!({"steps":null})).unwrap(), None);
    }

    /// An edited picture that keeps its size is brought in as its model's original does. A shape, a size or a frame that the caller names
    /// goes first, and without an edit there's nothing to keep.
    #[test]
    fn an_edit_keeps_its_size_unless_another_is_named() {
        use cozy_plugin_spec::{MediaKind, ResolvedStagedMedia, StagedInputs};

        let picture = |id: &str, width: u32, height: u32| {
            let mut item = ResolvedStagedMedia::from_path(id, MediaKind::Image, std::path::PathBuf::from("/virtual/a.png"));
            (item.width, item.height, item.sha256) = (Some(width), Some(height), Some("a".repeat(64)));
            let (mut staged, mut media) = (StagedInputs::new(), StagedMedia::new(id).unwrap());
            staged.insert(item);
            media.resolve(id, MediaKind::Image, &staged).unwrap();
            media
        };
        let canvas = ImageCanvasSpec { aspect_grid: 32, override_grid: 16, min_side: 64, max_side: 4096, override_max_side: 4096, max_pixels: 4 << 20, patch_px: 16 };
        let plan = |input: ImageDitRequestInput, has_edit_target: bool, size: (u32, u32), fit: Fit| {
            let policy = ImageDitGeometryPolicy {
                model_name: "Test", ref_id_prefix: "ref", init_id_prefix: "init", canvas, block_inheritance: false, inherits_target: has_edit_target, has_edit_target,
                fallback_ref_dims: None, fit,
            };
            let planned = plan_image_dit_geometry(policy, &input, &[picture("img0", size.0, size.1), picture("img1", 700, 500)], (None, None), true, |_, w, h, _, _, _| Ok((w, h))).unwrap();
            let reads: Vec<_> = planned.references.iter().map(|read| (read.prep_width, read.prep_height)).collect();
            (planned.kept_size, (planned.width, planned.height), reads)
        };
        let keep = || ImageDitRequestInput { keep_size: true, megapixels: Some(1.98), ..Default::default() };
        let kept = |given: (u32, u32)| Some(KeptSize { source: (1920, 1080), given, canvas: (1920, 1088) });
        assert_eq!(plan(keep(), true, (1920, 1080), Fit::Margin), (kept((1920, 1088)), (1920, 1088), vec![(1920, 1088), (700, 500)]));
        assert_eq!(plan(keep(), true, (1920, 1080), Fit::Stretch), (kept((1920, 1080)), (1920, 1088), vec![(1920, 1080), (700, 500)]));

        let square: AspectRatio = serde_json::from_value(json!("1:1")).unwrap();
        for (input, has_edit_target, size) in [
            (ImageDitRequestInput { keep_size: false, ..keep() }, true, (1920, 1080)),
            (keep(), false, (1920, 1080)),
            (ImageDitRequestInput { aspect_ratio: Some(square), ..keep() }, true, (1920, 1080)),
            (ImageDitRequestInput { edit_frame: Some(EditFrame::rect(-0.5, 0.0, 2.0, 1.0)), ..keep() }, true, (1920, 1080)),
            // Larger than the model makes.
            (keep(), true, (4000, 3000)),
        ] {
            let (kept, _, reads) = plan(input, has_edit_target, size, Fit::Margin);
            assert_eq!((kept, reads[0]), (None, size));
        }
    }

    #[test]
    fn plan_image_dit_geometry_stages_init_refs_tokens_and_finishes_layout() {
        use cozy_plugin_spec::{MediaKind, ResolvedStagedMedia, StagedInputs};

        let canvas = ImageCanvasSpec {
            aspect_grid: 32, override_grid: 16, min_side: 64, max_side: 4096,
            override_max_side: 4096, max_pixels: 4 * 1024 * 1024, patch_px: 16,
        };
        let make_resolved = |id: &str, w: u32, h: u32, hex_char: &str| {
            let mut m = StagedMedia::new(id).unwrap();
            let mut staged = StagedInputs::new();
            let mut item = ResolvedStagedMedia::from_path(
                id, MediaKind::Image, std::path::PathBuf::from(format!("/virtual/{id}.png")),
            );
            item.width = Some(w);
            item.height = Some(h);
            item.sha256 = Some(hex_char.repeat(64));
            staged.insert(item);
            m.resolve(id, MediaKind::Image, &staged).unwrap();
            m
        };

        let ref0 = make_resolved("img0", 1024, 512, "a");
        let ref1 = make_resolved("img1", 512, 512, "b");
        let init = make_resolved("init:0", 2048, 1024, "c");
        let input = ImageDitRequestInput {
            megapixels: Some(1.0), edit_frame: Some(EditFrame::rect(-0.5, 0.0, 2.0, 1.0)),
            init_image: Some(init), turbo: true, ..Default::default()
        };
        let policy = ImageDitGeometryPolicy {
            model_name: "TestModel", ref_id_prefix: "test_ref", init_id_prefix: "test_init",
            canvas, block_inheritance: false, inherits_target: true, has_edit_target: true,
            fallback_ref_dims: None, fit: Fit::Stretch,
        };

        let planned = plan_image_dit_geometry(
            policy, &input, &[ref0, ref1], (None, None), true,
            |_idx, sw, sh, _ew, _eh, _ef| Ok((sw, sh)),
        )
        .unwrap();
        let expected_dims = canvas.resolve_aspect_size("TestModel", 4096, 1024, 1.0).unwrap();
        let expected_tokens = canvas.token_count(1024, 512) + canvas.token_count(512, 512);
        let (layout, summary) = planned.finish(input, ImageDitPlanExtras {
            effective_prompt: "scene".into(), steps: 16, guidance_scale: Some(4.0),
            denoise: 1.0, upscale_denoise: None, text_tokens: 256, edit_preserve: true,
            single_ref_crop_box: None,
        });
        assert_eq!((layout.width, layout.height), expected_dims);
        assert_eq!((layout.rows, layout.cols), (expected_dims.1 / 16, expected_dims.0 / 16));
        assert_eq!(layout.init_artifact_id.as_deref(), Some("test_init_init_0"));
        assert_eq!(layout.total_ref_tokens, expected_tokens);
        assert!(layout.references[0].is_edit && !layout.references[1].is_edit);
        assert_eq!(
            layout.ref_digests(true, true),
            vec![
                format!("sha256:{}", "a".repeat(64)),
                format!("sha256:{}", "b".repeat(64)),
                format!("sha256:{}", "c".repeat(64)),
            ]
        );
        assert_eq!((summary.reference_count, summary.reference_tokens), (2, expected_tokens));
        assert_eq!((summary.staged_media.len(), summary.bound_references.len()), (3, 2));
        assert_eq!((summary.bound_references[0].role.as_str(), summary.bound_references[1].role.as_str()), ("edit", "reference"));
    }
}
