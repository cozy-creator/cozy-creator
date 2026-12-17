//! Composable 3-step Face Identity workflow orchestrated in Calcifer for both Canvas renders
//! and `cozy run` executions:
//!
//! 1. **Step 1 (Pre-step for `refine` and `lock` when image references are present):**
//!    Invoke `_/face-identity/extract_faces` to detect, crop, and upscale faces from reference
//!    images and attach the cropped face portraits to Step 2's inference request. Fail-soft:
//!    if the pre-step fails or detects zero faces, emit a non-fatal warning (on failure) and
//!    proceed directly to Step 2 with the original uncropped references.
//! 2. **Step 2 (Regular inference):**
//!    Run the target image model cleanly with `face_identity` stripped from its payload and zero
//!    face model slots or face code coupled into individual image models.
//! 3. **Step 3 (Post-step for `lock` only):**
//!    Invoke `_/face-identity/swap_face` against Step 2's generated image(s) and the reference
//!    portraits. Fail-soft: if face lock fails for any reason, preserve Step 2's generated image
//!    as the completed output and attach a clear non-fatal warning so the user never loses their
//!    base render.

use std::{
    collections::{HashMap, HashSet},
    io::Write as _,
    path::PathBuf,
    time::Duration,
};

use ::api::{
    calcifer::{Kind as RunKind, Progress, Warning},
    ids::Digest,
    machine as v1,
};
use futures_util::StreamExt as _;
use serde_json::{Map, Value, json};
use tokio::sync::Notify;
use tracing::warn;

use crate::{
    CARRIED_EACH, CARRIED_TOTAL, Calcifer, Lacking, RUN, Stop,
    link::{Link, LinkError},
    lock,
    store::{Batch, RunJournal as _, RunRow, Sent, State, now_ms},
    whole,
};

const FACE_IDENTITY_PACKAGE: &str = "_/face-identity";
const FACE_PRE_STEP_TIMEOUT: Duration = Duration::from_secs(120);
const FACE_LOCK_STEP_TIMEOUT: Duration = Duration::from_secs(180);
const TOP_LEVEL_REF_LISTS: [&str; 4] = ["pictures", "references", "reference_images", "images"];

/// Active face-identity workflow mode requested on a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FaceWorkflowMode {
    Refine,
    Lock,
}

/// A reference image attached to a run's `RunSpec`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ReferenceInput {
    pub(crate) digest: String,
    pub(crate) length: u64,
    pub(crate) media_type: String,
}

/// A cropped/upscaled face portrait returned by Step 1 (`face-identity/extract_faces`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ExtractedFaceArtifact {
    pub(crate) digest: String,
    pub(crate) length: u64,
    pub(crate) media_type: String,
    pub(crate) source_ref_index: Option<usize>,
}

/// Per-attempt state threaded from Step 1 -> Step 2 -> Step 3 inside `Calcifer::step`.
#[derive(Debug, Clone)]
pub(crate) struct FaceWorkflowState {
    pub(crate) mode: FaceWorkflowMode,
    pub(crate) original_refs: Vec<ReferenceInput>,
    pub(crate) extracted_crops: Vec<ExtractedFaceArtifact>,
    pub(crate) pre_subrun: Option<Sent>,
    pub(crate) pre_warnings: Vec<Warning>,
    pub(crate) canceled: bool,
}

impl FaceWorkflowState {
    pub(crate) fn for_reattach(mode: FaceWorkflowMode, original_refs: Vec<ReferenceInput>) -> Self {
        Self {
            mode,
            original_refs,
            extracted_crops: Vec::new(),
            pre_subrun: None,
            pre_warnings: Vec::new(),
            canceled: false,
        }
    }
}

/// Returns `true` when `run` already targets the standalone `_/face-identity` package.
pub(crate) fn is_face_identity_run(run: &RunRow) -> bool {
    let target = run.target.trim().to_ascii_lowercase();
    if target.starts_with("face-identity/")
        || target.starts_with("_/face-identity/")
        || target == "face-identity"
        || target == "_/face-identity"
    {
        return true;
    }
    matches!(
        run.spec.source.as_ref(),
        Some(v1::Source::Release(rel))
            if rel.package.eq_ignore_ascii_case(FACE_IDENTITY_PACKAGE)
                || rel.package.eq_ignore_ascii_case("face-identity")
    )
}

/// Inspects a recorded `RunRow` and returns the active [`FaceWorkflowMode`] (`Refine` or `Lock`)
/// if this is a non-`face-identity` call with at least one image reference attached.
pub(crate) fn requested_mode(run: &RunRow) -> Option<FaceWorkflowMode> {
    if run.kind != RunKind::Call || is_face_identity_run(run) {
        return None;
    }
    let payload_str = run.spec.payload.as_ref()?.get();
    let parsed: Value = serde_json::from_str(payload_str).ok()?;
    let mode_str = parsed
        .as_object()?
        .get("face_identity")?
        .as_str()?
        .trim()
        .to_ascii_lowercase();
    let mode = match mode_str.as_str() {
        "refine" => FaceWorkflowMode::Refine,
        "lock" => FaceWorkflowMode::Lock,
        _ => return None,
    };
    if extract_reference_images(&run.spec).is_empty() {
        return None;
    }
    Some(mode)
}

/// Strips the top-level `"face_identity"` field from `spec.payload` before Step 2 is delivered to
/// an individual generation model so diffusion runtimes never see or couple to `face_identity`.
pub(crate) fn strip_face_identity_from_spec(spec: &mut v1::RunSpec) {
    let Some(raw) = spec.payload.as_ref() else {
        return;
    };
    let Ok(mut value) = serde_json::from_str::<Value>(raw.get()) else {
        return;
    };
    let Some(obj) = value.as_object_mut() else {
        return;
    };
    if obj.remove("face_identity").is_some()
        && let Ok(encoded) = serde_json::to_string(&value)
        && let Ok(parsed) = v1::Json::parse(encoded)
    {
        spec.payload = Some(parsed);
    }
}

fn is_mask_or_control_field(field: &str) -> bool {
    let lower = field.to_ascii_lowercase();
    lower == "mask"
        || lower == "inpaint_mask"
        || lower == "mask_image"
        || lower == "control"
        || lower == "control_image"
        || lower.starts_with("control.")
        || lower.ends_with(".mask")
}

/// Extracts ordered, deduplicated reference image inputs from a `RunSpec`.
pub(crate) fn extract_reference_images(spec: &v1::RunSpec) -> Vec<ReferenceInput> {
    let mut by_digest: HashMap<&str, &v1::InputFile> = HashMap::new();
    for input in &spec.inputs {
        if input.media_type.starts_with("image/") {
            by_digest.entry(input.digest.as_str()).or_insert(input);
        }
    }

    let mut out = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    let mut push_digest = |digest: &str| {
        if digest.is_empty() || !seen.insert(digest.to_owned()) {
            return;
        }
        if let Some(input) = by_digest.get(digest) {
            out.push(ReferenceInput {
                digest: input.digest.clone(),
                length: input.length,
                media_type: input.media_type.clone(),
            });
        }
    };

    if let Some(raw) = spec.payload.as_ref()
        && let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(raw.get())
    {
        for list_key in TOP_LEVEL_REF_LISTS {
            if let Some(Value::Array(items)) = obj.get(list_key) {
                for item in items {
                    if let Some(s) = item.as_str() {
                        push_digest(s);
                    } else if let Some(item_obj) = item.as_object() {
                        let is_image = item_obj
                            .get("type")
                            .and_then(Value::as_str)
                            .is_none_or(|t| t.eq_ignore_ascii_case("image"));
                        if is_image
                            && let Some(file) = item_obj
                                .get("image")
                                .or_else(|| item_obj.get("file"))
                                .and_then(Value::as_str)
                        {
                            push_digest(file);
                        }
                    }
                }
            }
        }
        for prompt_key in ["prompt", "instructions"] {
            if let Some(refs) = obj
                .get(prompt_key)
                .and_then(Value::as_object)
                .and_then(|p| p.get("references"))
            {
                match refs {
                    Value::Array(items) => {
                        for item in items {
                            if let Some(s) = item.as_str() {
                                push_digest(s);
                            } else if let Some(item_obj) = item.as_object() {
                                let is_image = item_obj
                                    .get("type")
                                    .and_then(Value::as_str)
                                    .is_none_or(|t| t.eq_ignore_ascii_case("image"));
                                if is_image
                                    && let Some(file) = item_obj
                                        .get("file")
                                        .or_else(|| item_obj.get("image"))
                                        .and_then(Value::as_str)
                                {
                                    push_digest(file);
                                }
                            }
                        }
                    }
                    Value::Object(map) => {
                        for item in map.values() {
                            if let Some(s) = item.as_str() {
                                push_digest(s);
                            } else if let Some(item_obj) = item.as_object() {
                                let is_image = item_obj
                                    .get("type")
                                    .and_then(Value::as_str)
                                    .is_none_or(|t| t.eq_ignore_ascii_case("image"));
                                if is_image
                                    && let Some(file) = item_obj
                                        .get("file")
                                        .or_else(|| item_obj.get("image"))
                                        .and_then(Value::as_str)
                                {
                                    push_digest(file);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    for input in &spec.inputs {
        if input.media_type.starts_with("image/") && !is_mask_or_control_field(&input.field) {
            push_digest(&input.digest);
        }
    }

    out
}

fn canonical_model_package(spec: &v1::RunSpec, target: &str) -> Option<String> {
    if let Some(v1::Source::Release(rel)) = spec.source.as_ref() {
        let pkg = rel.package.trim();
        if !pkg.is_empty() {
            let base = pkg.rsplit('/').next().unwrap_or(pkg);
            let base = base.split('@').next().unwrap_or(base).trim();
            if !base.is_empty() {
                return Some(base.to_ascii_lowercase());
            }
        }
    }
    let t = target.trim();
    if t.is_empty() {
        return None;
    }
    let parts: Vec<&str> = t.split('/').filter(|s| !s.is_empty()).collect();
    let pkg = match parts.as_slice() {
        [_, pkg, _entrypoint, ..] => *pkg,
        [first, second] if *first == "_" => *second,
        [pkg, ..] => *pkg,
        [] => return None,
    };
    let base = pkg.split('@').next().unwrap_or(pkg).trim();
    (!base.is_empty()).then(|| base.to_ascii_lowercase())
}

/// Hard reference-image cap enforced by each built-in generation runtime so Step 1 face crops
/// never push Step 2 over a model's reference limit.
fn max_reference_images(
    spec: &v1::RunSpec,
    payload: &Map<String, Value>,
    target: &str,
) -> Option<usize> {
    let pkg = canonical_model_package(spec, target)?;
    let has_mask = payload.get("mask").is_some_and(|v| !v.is_null())
        || payload.get("inpaint_mask").is_some_and(|v| !v.is_null())
        || payload.get("mask_image").is_some_and(|v| !v.is_null())
        || spec.inputs.iter().any(|i| {
            let lower = i.field.to_ascii_lowercase();
            lower == "mask"
                || lower == "inpaint_mask"
                || lower == "mask_image"
                || lower.ends_with(".mask")
        });
    match pkg.as_str() {
        "hunyuan-image-3" => Some(3),
        "moss-image" => Some(4),
        "fibo-2" | "fibo2" => Some(if has_mask { 1 } else { 4 }),
        "krea-2" | "krea2" => Some(8),
        "p-h3-image" | "ph3-image" => Some(8),
        "sdxl" => Some(8),
        "flux-2" | "flux2" => Some(10),
        "flux.3-klein" | "flux-3-klein" | "flux3-klein" => Some(10),
        "hidream-o1" => Some(10),
        "qwen-image-2" | "qwen-image-2.1" => Some(10),
        "minimax-h3-image" => Some(16),
        "ideogram-4-6" => Some(16),
        _ => None,
    }
}

fn plan_face_crop_attachment(
    spec: &v1::RunSpec,
    payload: &Map<String, Value>,
    target: &str,
    fresh_count: usize,
    existing_container_refs: usize,
) -> (usize, Option<Warning>) {
    if fresh_count == 0 {
        return (0, None);
    }
    let Some(cap) = max_reference_images(spec, payload, target) else {
        return (fresh_count, None);
    };
    let current_refs = existing_container_refs.max(extract_reference_images(spec).len());
    let headroom = cap.saturating_sub(current_refs);
    if headroom == 0 {
        return (
            0,
            Some(Warning {
                code: "face_identity_crops_capped".into(),
                message: format!(
                    "Skipped attaching {fresh_count} face crop(s) because the request already uses all {cap} reference image slot(s) supported by this model — continuing with original references"
                ),
            }),
        );
    }
    if fresh_count > headroom {
        let omitted = fresh_count - headroom;
        return (
            headroom,
            Some(Warning {
                code: "face_identity_crops_capped".into(),
                message: format!(
                    "Attached {headroom} of {fresh_count} face crop(s) to stay within this model's {cap}-reference limit ({omitted} omitted)"
                ),
            }),
        );
    }
    (fresh_count, None)
}

/// Returns a map key prefix guaranteed to sort strictly AFTER every existing key in `map`
/// (`serde_json::Map` is a `BTreeMap`), preserving user `<Picture N>` / `<image_N>` indices.
fn trailing_crop_key_prefix(map: &Map<String, Value>) -> String {
    match map.keys().max() {
        Some(max_key) if max_key.as_str() >= "~face_crop_" => {
            format!("{max_key}~face_crop_")
        }
        _ => "~face_crop_".to_owned(),
    }
}

/// Appends cropped/upscaled face portrait references from Step 1 onto Step 2's `RunSpec`
/// (`spec.payload` + `spec.inputs`), keeping all original references intact and respecting the
/// target model's hard reference-image cap. Returns a non-fatal warning if crops had to be
/// omitted or truncated to fit within the cap.
pub(crate) fn attach_face_crops_to_spec(
    spec: &mut v1::RunSpec,
    target: &str,
    crops: &[ExtractedFaceArtifact],
) -> Option<Warning> {
    if crops.is_empty() {
        return None;
    }
    let raw = spec.payload.as_ref()?;
    let mut payload = serde_json::from_str::<Value>(raw.get()).ok()?;
    let obj = payload.as_object_mut()?;

    let existing_digests: HashSet<String> =
        spec.inputs.iter().map(|i| i.digest.clone()).collect();
    let mut fresh_crops: Vec<&ExtractedFaceArtifact> = crops
        .iter()
        .filter(|crop| !existing_digests.contains(&crop.digest))
        .collect();
    if fresh_crops.is_empty() {
        return None;
    }

    enum AttachTarget {
        TopLevelArray(&'static str, usize),
        PromptRefs(&'static str, usize),
        PromptFallback(&'static str),
    }

    let attach_target = TOP_LEVEL_REF_LISTS
        .iter()
        .find_map(|&list_key| {
            obj.get(list_key)
                .and_then(Value::as_array)
                .filter(|arr| !arr.is_empty())
                .map(|arr| AttachTarget::TopLevelArray(list_key, arr.len()))
        })
        .or_else(|| {
            ["prompt", "instructions"].into_iter().find_map(|prompt_key| {
                let refs = obj
                    .get(prompt_key)
                    .and_then(Value::as_object)
                    .and_then(|p| p.get("references"))?;
                match refs {
                    Value::Array(arr) => Some(AttachTarget::PromptRefs(prompt_key, arr.len())),
                    Value::Object(map) => Some(AttachTarget::PromptRefs(prompt_key, map.len())),
                    _ => None,
                }
            })
        })
        .or_else(|| {
            TOP_LEVEL_REF_LISTS.iter().find_map(|&list_key| {
                obj.get(list_key)
                    .and_then(Value::as_array)
                    .map(|arr| AttachTarget::TopLevelArray(list_key, arr.len()))
            })
        })
        .or_else(|| {
            ["prompt", "instructions"].into_iter().find_map(|prompt_key| {
                obj.get(prompt_key)
                    .is_some_and(|v| !v.is_null())
                    .then_some(AttachTarget::PromptFallback(prompt_key))
            })
        });

    let attach_target = attach_target?;
    let existing_container_refs = match attach_target {
        AttachTarget::TopLevelArray(_, len) | AttachTarget::PromptRefs(_, len) => len,
        AttachTarget::PromptFallback(_) => 0,
    };
    let (allowed, cap_warning) = plan_face_crop_attachment(
        spec,
        obj,
        target,
        fresh_crops.len(),
        existing_container_refs,
    );
    if allowed == 0 {
        return cap_warning;
    }
    fresh_crops.truncate(allowed);

    let mut attached = false;
    match attach_target {
        AttachTarget::TopLevelArray(list_key, _) => {
            if let Some(Value::Array(arr)) = obj.get_mut(list_key) {
                let uses_image_obj = arr
                    .iter()
                    .any(|v| v.as_object().is_some_and(|m| m.contains_key("image")));
                let uses_file_obj = !uses_image_obj
                    && arr
                        .iter()
                        .any(|v| v.as_object().is_some_and(|m| m.contains_key("file")));
                for (i, crop) in fresh_crops.iter().enumerate() {
                    let idx = arr.len();
                    let ref_key = format!("face_crop_{}", i + 1);
                    let field = if uses_image_obj {
                        arr.push(json!({
                            "name": ref_key,
                            "image": crop.digest,
                            "role": "reference",
                        }));
                        format!("{list_key}.{idx}.image")
                    } else if uses_file_obj {
                        arr.push(json!({
                            "key": ref_key,
                            "type": "image",
                            "file": crop.digest,
                            "role": "reference",
                        }));
                        format!("{list_key}.{idx}.file")
                    } else {
                        arr.push(Value::String(crop.digest.clone()));
                        format!("{list_key}.{idx}")
                    };
                    spec.inputs.push(v1::InputFile {
                        field,
                        digest: crop.digest.clone(),
                        length: crop.length,
                        media_type: crop.media_type.clone(),
                        order: idx as u32,
                    });
                }
                attached = true;
            }
        }
        AttachTarget::PromptRefs(key, _) | AttachTarget::PromptFallback(key) => {
            if let Some(entry) = obj.get_mut(key) {
                if let Some(text) = entry.as_str().map(str::to_owned) {
                    *entry = json!({
                        "text": text,
                        "references": [],
                    });
                }
                if let Some(prompt_obj) = entry.as_object_mut() {
                    let refs = prompt_obj
                        .entry("references".to_owned())
                        .or_insert_with(|| Value::Array(Vec::new()));
                    match refs {
                        Value::Array(arr) => {
                            for (i, crop) in fresh_crops.iter().enumerate() {
                                let idx = arr.len();
                                let ref_key = format!("face_crop_{}", i + 1);
                                arr.push(json!({
                                    "key": ref_key,
                                    "type": "image",
                                    "file": crop.digest,
                                    "description": "Tight cropped close-up reference portrait for face identity preservation",
                                    "role": "reference",
                                }));
                                spec.inputs.push(v1::InputFile {
                                    field: format!("{key}.references.{idx}.file"),
                                    digest: crop.digest.clone(),
                                    length: crop.length,
                                    media_type: crop.media_type.clone(),
                                    order: idx as u32,
                                });
                            }
                            attached = true;
                        }
                        Value::Object(map) => {
                            let prefix = trailing_crop_key_prefix(map);
                            let base_len = map.len();
                            for (i, crop) in fresh_crops.iter().enumerate() {
                                let ref_key = format!("{prefix}{:02}", i + 1);
                                map.insert(
                                    ref_key.clone(),
                                    json!({
                                        "type": "image",
                                        "file": crop.digest,
                                        "description": "Tight cropped close-up reference portrait for face identity preservation",
                                        "role": "reference",
                                    }),
                                );
                                spec.inputs.push(v1::InputFile {
                                    field: format!("{key}.references.{ref_key}.file"),
                                    digest: crop.digest.clone(),
                                    length: crop.length,
                                    media_type: crop.media_type.clone(),
                                    order: (base_len + i) as u32,
                                });
                            }
                            attached = true;
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    if attached
        && let Ok(encoded) = serde_json::to_string(&payload)
        && let Ok(parsed) = v1::Json::parse(encoded)
    {
        spec.payload = Some(parsed);
    }

    cap_warning
}

fn default_model_choices(callable: &::api::interface::Callable) -> Vec<v1::ModelChoice> {
    callable
        .models
        .iter()
        .filter_map(|slot| {
            let default_ref = slot.default.as_deref()?.trim();
            if default_ref.is_empty() {
                return None;
            }
            let (model, release) = default_ref
                .split_once('@')
                .map_or((default_ref, ""), |(m, r)| (m.trim(), r.trim()));
            Some(v1::ModelChoice {
                parameter: slot.param.clone(),
                model: model.to_owned(),
                release: release.to_owned(),
                lane: slot.lane.clone().unwrap_or_default(),
                ..Default::default()
            })
        })
        .collect()
}

/// Builds a `v1::RunSpec` targeting `_/face-identity/<entrypoint>` using the embedded built-in
/// interface (`crates/api/builtins/face-identity.json`), returning `(spec, card_digest, card_bytes)`.
pub(crate) fn build_face_identity_spec(
    entrypoint: &str,
    payload: Value,
    inputs: Vec<v1::InputFile>,
) -> Result<(v1::RunSpec, Digest, Vec<u8>), String> {
    let builtin = ::api::builtins::find("face-identity")
        .ok_or_else(|| "built-in `face-identity` package is unavailable".to_owned())?;
    let interface = builtin.interface();
    let callable = interface
        .callables
        .iter()
        .find(|c| c.name == entrypoint)
        .ok_or_else(|| format!("`face-identity` has no `{entrypoint}` entrypoint"))?;
    let card_doc = json!({
        "interface": builtin.interface_value(),
        "digest": "",
    });
    let card_bytes = serde_json::to_vec(&card_doc)
        .map_err(|e| format!("failed to encode face-identity install card: {e}"))?;
    let card_digest = Digest::of(&card_bytes);
    let models = default_model_choices(callable);
    let payload_json = v1::Json::parse(payload.to_string())
        .map_err(|e| format!("failed to serialize face-identity payload: {e}"))?;
    let spec = v1::RunSpec {
        kind: v1::RunKind::Call,
        source: Some(v1::Source::Release(v1::Release {
            package: builtin.package.to_owned(),
            release: builtin.release.to_owned(),
            digest: String::new(),
            card: card_digest.to_string(),
        })),
        entrypoint: entrypoint.to_owned(),
        payload: Some(payload_json),
        inputs,
        models,
        ..Default::default()
    };
    Ok((spec, card_digest, card_bytes))
}

fn parse_extracted_crops(outcome: &v1::Outcome) -> Vec<ExtractedFaceArtifact> {
    let source_indices: Vec<usize> = outcome
        .result
        .as_ref()
        .and_then(|json| serde_json::from_str::<Value>(json.0.get()).ok())
        .and_then(|val| {
            val.get("source_ref_indices")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_u64().and_then(|u| usize::try_from(u).ok()))
                        .collect()
                })
        })
        .unwrap_or_default();

    let mut image_products: Vec<&v1::Product> = outcome
        .outputs
        .iter()
        .filter(|p| p.media_type.starts_with("image/") && p.checkpoint.is_none() && !p.digest.is_empty())
        .collect();
    image_products.sort_by_key(|p| p.index);

    image_products
        .into_iter()
        .enumerate()
        .map(|(i, p)| ExtractedFaceArtifact {
            digest: p.digest.clone(),
            length: p.length,
            media_type: p.media_type.clone(),
            source_ref_index: source_indices.get(i).copied(),
        })
        .collect()
}

/// Builds the 1-per-subject reference portrait list for Step 3 (`swap_face`): uses Step 1's
/// cropped/upscaled face portrait(s) for each wide reference that yielded crops, while keeping
/// close-up original references that Step 1 left uncropped.
pub(crate) fn build_swap_references(
    original_refs: &[ReferenceInput],
    extracted_crops: &[ExtractedFaceArtifact],
) -> Vec<ReferenceInput> {
    if extracted_crops.is_empty() {
        return original_refs.to_vec();
    }
    let mut out = Vec::with_capacity(original_refs.len() + extracted_crops.len());
    let mut seen: HashSet<String> = HashSet::new();
    for (idx, orig) in original_refs.iter().enumerate() {
        let mut matched_crop = false;
        for crop in extracted_crops {
            if crop.source_ref_index == Some(idx) {
                matched_crop = true;
                if seen.insert(crop.digest.clone()) {
                    out.push(ReferenceInput {
                        digest: crop.digest.clone(),
                        length: crop.length,
                        media_type: crop.media_type.clone(),
                    });
                }
            }
        }
        if !matched_crop && seen.insert(orig.digest.clone()) {
            out.push(orig.clone());
        }
    }
    if out.is_empty() {
        return original_refs.to_vec();
    }
    out
}

fn update_result_image_metadata(
    outcome: &mut v1::Outcome,
    target_output: &str,
    target_index: u32,
    swapped_product: &v1::Product,
    swap_outcome: &v1::Outcome,
) {
    let Some(raw_result) = outcome.result.as_ref() else {
        return;
    };
    let Ok(mut doc) = serde_json::from_str::<Value>(raw_result.0.get()) else {
        return;
    };
    let swap_doc: Option<Value> = swap_outcome
        .result
        .as_ref()
        .and_then(|json| serde_json::from_str::<Value>(json.0.get()).ok());
    let swap_img = swap_doc.as_ref().and_then(|d| d.get("image")).and_then(Value::as_object);

    let update_entry = |entry: &mut Map<String, Value>| {
        entry.insert("digest".into(), Value::String(swapped_product.digest.clone()));
        entry.insert("length".into(), json!(swapped_product.length));
        entry.insert(
            "media_type".into(),
            Value::String(swapped_product.media_type.clone()),
        );
        if let Some(src) = swap_img {
            if let Some(w) = src.get("width") {
                entry.insert("width".into(), w.clone());
            }
            if let Some(h) = src.get("height") {
                entry.insert("height".into(), h.clone());
            }
        }
    };

    if let Some(root) = doc.as_object_mut() {
        match root.get_mut(target_output) {
            Some(Value::Object(entry)) => update_entry(entry),
            Some(Value::Array(items)) => {
                let idx = usize::try_from(target_index.saturating_sub(1)).unwrap_or(0);
                if let Some(Value::Object(entry)) = items.get_mut(idx) {
                    update_entry(entry);
                }
            }
            _ => {}
        }
        if let Some(src_doc) = swap_doc.as_ref().and_then(Value::as_object) {
            if let Some(det) = src_doc.get("faces_detected") {
                root.insert("faces_detected".into(), det.clone());
            }
            if let Some(swapped) = src_doc.get("faces_swapped") {
                root.insert("faces_swapped".into(), swapped.clone());
            }
        }
        if let Ok(encoded) = serde_json::to_string(&doc)
            && let Ok(parsed) = v1::Json::parse(encoded)
        {
            outcome.result = Some(parsed);
        }
    }
}

fn calm_outcome_reason(outcome: &v1::Outcome) -> String {
    outcome
        .reason
        .as_ref()
        .map(|r| {
            let msg = r.message.trim();
            if msg.is_empty() {
                r.code.clone()
            } else if r.code.is_empty() {
                msg.to_owned()
            } else {
                format!("{}: {msg}", r.code)
            }
        })
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| format!("status {}", outcome.status))
}

fn calm_stop_reason(stop: &Stop) -> String {
    match stop {
        Stop::Unreachable(m)
        | Stop::Unanswered(m)
        | Stop::Waiting(m)
        | Stop::Unauthorized(m)
        | Stop::Released(m) => m.clone(),
        Stop::Broken(code, m) => format!("{code}: {m}"),
        Stop::Refused(r) => {
            if r.message.is_empty() {
                r.code.clone()
            } else {
                r.message.clone()
            }
        }
        Stop::Lost => "machine lost the sub-run".to_owned(),
    }
}

enum SubrunResult {
    Outcome(v1::Outcome),
    Canceled,
}

impl Calcifer {
    fn is_parent_canceled(&self, run_id: &str) -> bool {
        if lock(&self.canceling).contains(run_id) {
            return true;
        }
        self.with_run_store(run_id, |store| store.run(run_id))
            .ok()
            .flatten()
            .is_none_or(|row| row.state == State::Settled || row.cancel_requested)
    }

    async fn ensure_face_subrun_objects(
        &self,
        link: &Link,
        machine: &str,
        parent: &RunRow,
        card_digest: Digest,
        card_bytes: Vec<u8>,
        local_refs: &[&ReferenceInput],
    ) -> Result<Vec<v1::CarriedObject>, String> {
        let carries = self
            .machines()
            .and_then(|machines| machines.live_frame(machine))
            .is_some_and(|frame| frame.node.has_capability(v1::node_cap::CARRIED_OBJECTS));
        let input_root = self.run_input_root(parent).ok();

        let mut carried = Vec::new();
        let mut to_check: Vec<(Digest, u64, PathBuf, String)> = Vec::new();
        let mut seen: HashSet<Digest> = HashSet::new();
        let mut _temp_card: Option<tempfile::NamedTempFile> = None;

        // 1. Built-in `face-identity` install card (~3 KiB).
        seen.insert(card_digest);
        let card_len = card_bytes.len() as u64;
        if carries && card_len > 0 && card_len <= CARRIED_EACH {
            carried.push(v1::CarriedObject {
                digest: card_digest.to_string(),
                data: card_bytes,
            });
        } else {
            let mut tmp = tempfile::NamedTempFile::new()
                .map_err(|e| format!("couldn't stage face-identity install card: {e}"))?;
            tmp.write_all(&card_bytes)
                .map_err(|e| format!("couldn't write face-identity install card: {e}"))?;
            let tmp_path = tmp.path().to_path_buf();
            _temp_card = Some(tmp);
            to_check.push((
                card_digest,
                card_len,
                tmp_path,
                "face-identity.card".to_owned(),
            ));
        }

        // 2. Reference images that have local staged copies in `parent`'s input root.
        //    (Machine-resident artifacts such as Step 1 crops or Step 2 outputs are already on `machine`.)
        if let Some(root) = input_root {
            for r in local_refs {
                let Ok(digest) = r.digest.parse::<Digest>() else {
                    continue;
                };
                if !seen.insert(digest) {
                    continue;
                }
                let path = root.join(hex::encode(digest.bytes()));
                if !path.is_file() {
                    continue;
                }
                let room = CARRIED_TOTAL.saturating_sub(
                    carried.iter().map(|obj| obj.data.len() as u64).sum::<u64>(),
                );
                let carried_bytes = if carries && r.length > 0 && r.length <= CARRIED_EACH.min(room)
                {
                    tokio::fs::read(&path)
                        .await
                        .ok()
                        .filter(|b| b.len() as u64 == r.length)
                } else {
                    None
                };
                match carried_bytes {
                    Some(data) => carried.push(v1::CarriedObject {
                        digest: digest.to_string(),
                        data,
                    }),
                    None => to_check.push((digest, r.length, path, "face_reference".to_owned())),
                }
            }
        }

        if to_check.is_empty() {
            return Ok(carried);
        }

        let digests: Vec<Digest> = to_check.iter().map(|(d, ..)| *d).collect();
        let held = link
            .held_many(&digests)
            .await
            .map_err(|e| e.to_string())?;
        let lacking: Vec<Lacking> = to_check
            .into_iter()
            .zip(held)
            .filter(|((_, length, ..), held)| !whole(held, *length))
            .map(|((digest, length, path, name), held)| Lacking {
                digest,
                length,
                path,
                name,
                held,
            })
            .collect();
        if !lacking.is_empty() {
            self.lacking_to(link, machine, lacking, parent.number, RUN, &|_| {})
                .await
                .map_err(|e| e.to_string())?;
        }
        Ok(carried)
    }

    async fn race_face_step<T>(
        &self,
        parent_id: &str,
        wake: &Notify,
        deadline: &mut std::pin::Pin<&mut tokio::time::Sleep>,
        timeout: Duration,
        fut: impl std::future::Future<Output = T>,
    ) -> Result<Option<T>, String> {
        if self.is_parent_canceled(parent_id) {
            return Ok(None);
        }
        tokio::pin!(fut);
        loop {
            tokio::select! {
                biased;
                () = &mut *deadline => {
                    return Err(format!("timed out after {}s", timeout.as_secs()));
                }
                () = wake.notified() => {
                    if self.is_parent_canceled(parent_id) {
                        return Ok(None);
                    }
                }
                res = &mut fut => return Ok(Some(res)),
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_face_subrun(
        &self,
        parent: &RunRow,
        machine: &str,
        link: &Link,
        wake: &Notify,
        sub_id: &Sent,
        mut spec: v1::RunSpec,
        card_digest: Digest,
        card_bytes: Vec<u8>,
        local_refs: &[&ReferenceInput],
        timeout: Duration,
    ) -> Result<SubrunResult, String> {
        let deadline = tokio::time::sleep(timeout);
        tokio::pin!(deadline);

        let Some(access_res) = self
            .race_face_step(
                parent.id.as_str(),
                wake,
                &mut deadline,
                timeout,
                self.access(parent, &spec),
            )
            .await?
        else {
            return Ok(SubrunResult::Canceled);
        };
        let access = access_res.map_err(|stop| calm_stop_reason(&stop))?;
        self.finish_spec(parent, &mut spec, access);

        let Some(carried_res) = self
            .race_face_step(
                parent.id.as_str(),
                wake,
                &mut deadline,
                timeout,
                self.ensure_face_subrun_objects(
                    link,
                    machine,
                    parent,
                    card_digest,
                    card_bytes,
                    local_refs,
                ),
            )
            .await?
        else {
            return Ok(SubrunResult::Canceled);
        };
        let carried = carried_res?;

        let admit_res = match self
            .race_face_step(
                parent.id.as_str(),
                wake,
                &mut deadline,
                timeout,
                link.admit(vec![(sub_id.clone(), spec)], sub_id, carried),
            )
            .await
        {
            Ok(Some(res)) => res,
            Ok(None) => {
                let _ = link.cancel(sub_id).await;
                return Ok(SubrunResult::Canceled);
            }
            Err(err) => {
                let _ = link.cancel(sub_id).await;
                return Err(err);
            }
        };
        let (answers, stream_opt) = admit_res.map_err(|e| e.to_string())?;
        let first = answers
            .into_iter()
            .next()
            .ok_or_else(|| format!("{machine} returned no admission answer for face-identity"))?;
        if let Err(err) = first {
            return Err(err.to_string());
        }

        let mut stream = match stream_opt {
            Some(stream) => stream,
            None => {
                let events_res = match self
                    .race_face_step(
                        parent.id.as_str(),
                        wake,
                        &mut deadline,
                        timeout,
                        link.events(sub_id, 0),
                    )
                    .await
                {
                    Ok(Some(res)) => res,
                    Ok(None) => {
                        let _ = link.cancel(sub_id).await;
                        return Ok(SubrunResult::Canceled);
                    }
                    Err(err) => {
                        let _ = link.cancel(sub_id).await;
                        return Err(err);
                    }
                };
                events_res.map_err(|e| e.to_string())?
            }
        };

        loop {
            if self.is_parent_canceled(parent.id.as_str()) {
                let _ = link.cancel(sub_id).await;
                return Ok(SubrunResult::Canceled);
            }
            let next = tokio::select! {
                biased;
                () = &mut deadline => {
                    let _ = link.cancel(sub_id).await;
                    return Err(format!("timed out after {}s", timeout.as_secs()));
                }
                () = wake.notified() => {
                    if self.is_parent_canceled(parent.id.as_str()) {
                        let _ = link.cancel(sub_id).await;
                        return Ok(SubrunResult::Canceled);
                    }
                    continue;
                }
                item = stream.next() => item,
            };
            match next {
                Some(Ok(frame)) => {
                    if let v1::Event::Outcome(outcome) = frame.event {
                        return Ok(SubrunResult::Outcome(outcome));
                    }
                }
                Some(Err(LinkError::NoRun | LinkError::NotFound)) => {
                    return Err(format!("{machine} lost the face-identity sub-run"));
                }
                Some(Err(err)) => return Err(err.to_string()),
                None => {
                    return Err(format!(
                        "{machine} closed the face-identity stream before reporting an outcome"
                    ));
                }
            }
        }
    }

    /// Step 1 (Pre-step for `refine` and `lock`): invokes `_/face-identity/extract_faces` on
    /// `link` to crop and upscale faces from the reference images.
    ///
    /// Always fail-soft: if extraction fails (e.g. missing weights, timeout, runtime error) or
    /// detects zero faces, records a non-fatal warning on failure and returns cleanly so Step 2
    /// proceeds with the original uncropped references.
    pub(crate) async fn run_face_extract_pre_step(
        &self,
        run: &RunRow,
        machine: &str,
        link: &Link,
        wake: &Notify,
        mode: FaceWorkflowMode,
    ) -> FaceWorkflowState {
        let original_refs = extract_reference_images(&run.spec);
        let mut state = FaceWorkflowState {
            mode,
            original_refs: original_refs.clone(),
            extracted_crops: Vec::new(),
            pre_subrun: None,
            pre_warnings: Vec::new(),
            canceled: false,
        };
        if original_refs.is_empty() {
            return state;
        }

        let stage = "cropping reference faces";
        let at_ms = now_ms();
        self.progress(
            &run.id,
            Progress {
                stage: stage.to_owned(),
                at_ms,
                ..Default::default()
            },
        );
        self.staged(&run.id, stage, at_ms);
        if let Ok(events) =
            self.with_run_store(run.id.as_str(), |store| store.note(run.id.as_str(), "stage", stage))
        {
            self.publish(&run.id, events);
        }

        let payload = json!({
            "references": original_refs.iter().map(|r| r.digest.as_str()).collect::<Vec<_>>(),
        });
        let inputs: Vec<v1::InputFile> = original_refs
            .iter()
            .enumerate()
            .map(|(idx, r)| v1::InputFile {
                field: format!("references.{idx}"),
                digest: r.digest.clone(),
                length: r.length,
                media_type: r.media_type.clone(),
                order: idx as u32,
            })
            .collect();

        let (spec, card_digest, card_bytes) =
            match build_face_identity_spec("extract_faces", payload, inputs) {
                Ok(built) => built,
                Err(why) => {
                    state.pre_warnings.push(Warning {
                        code: "face_identity_pre_step_skipped".into(),
                        message: format!(
                            "Face crop pre-step skipped ({why}) — continuing with original references"
                        ),
                    });
                    return state;
                }
            };

        let sub_id = run.sent_id().derived("face-pre");
        let ref_slices: Vec<&ReferenceInput> = original_refs.iter().collect();
        match self
            .run_face_subrun(
                run,
                machine,
                link,
                wake,
                &sub_id,
                spec,
                card_digest,
                card_bytes,
                &ref_slices,
                FACE_PRE_STEP_TIMEOUT,
            )
            .await
        {
            Ok(SubrunResult::Canceled) => {
                let _ = link.purge_artifacts(&sub_id).await;
                state.canceled = true;
            }
            Ok(SubrunResult::Outcome(outcome)) if outcome.status == "succeeded" => {
                let crops = parse_extracted_crops(&outcome);
                if crops.is_empty() {
                    let _ = link.purge_artifacts(&sub_id).await;
                } else {
                    let mut preview_spec = run.spec.clone();
                    let initial_inputs = preview_spec.inputs.len();
                    if let Some(cap_warning) =
                        attach_face_crops_to_spec(&mut preview_spec, &run.target, &crops)
                    {
                        state.pre_warnings.push(cap_warning);
                    }
                    let attached_any = preview_spec.inputs.len() > initial_inputs;
                    if !attached_any && mode == FaceWorkflowMode::Refine {
                        let _ = link.purge_artifacts(&sub_id).await;
                    } else {
                        state.extracted_crops = crops;
                        state.pre_subrun = Some(sub_id);
                    }
                }
            }
            Ok(SubrunResult::Outcome(outcome)) => {
                let why = calm_outcome_reason(&outcome);
                warn!(run = %run.id, machine, "face-identity extract_faces failed: {why}");
                let _ = link.purge_artifacts(&sub_id).await;
                state.pre_warnings.push(Warning {
                    code: "face_identity_pre_step_skipped".into(),
                    message: format!(
                        "Face crop pre-step skipped ({why}) — continuing with original references"
                    ),
                });
            }
            Err(why) => {
                warn!(run = %run.id, machine, "face-identity extract_faces errored: {why}");
                let _ = link.purge_artifacts(&sub_id).await;
                state.pre_warnings.push(Warning {
                    code: "face_identity_pre_step_skipped".into(),
                    message: format!(
                        "Face crop pre-step skipped ({why}) — continuing with original references"
                    ),
                });
            }
        }

        state
    }

    /// Step 3 (Post-step for `lock` only): invokes `_/face-identity/swap_face` on Step 2's
    /// generated image(s) before `run` settles.
    ///
    /// Always fail-soft: if face lock fails or cannot land, Step 2's generated image(s) remain
    /// untouched in `outcome` so the user receives their base render alongside a clear non-fatal
    /// warning.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn run_face_lock_post_step(
        &self,
        run: &RunRow,
        machine: &str,
        link: &Link,
        wake: &Notify,
        state: &FaceWorkflowState,
        outcome: &mut v1::Outcome,
        batch: &mut Batch,
    ) {
        if state.mode != FaceWorkflowMode::Lock || outcome.status != "succeeded" {
            return;
        }
        let image_positions: Vec<usize> = outcome
            .outputs
            .iter()
            .enumerate()
            .filter_map(|(pos, p)| {
                (p.media_type.starts_with("image/")
                    && p.checkpoint.is_none()
                    && !p.digest.is_empty())
                .then_some(pos)
            })
            .collect();
        if image_positions.is_empty() {
            let msg = "Face lock post-step applies to image outputs — kept base render".to_owned();
            batch.warnings.push(Warning {
                code: "face_identity_lock_skipped".into(),
                message: msg.clone(),
            });
            batch.logs.push((now_ms(), "warning".into(), msg));
            return;
        }

        let swap_refs = build_swap_references(&state.original_refs, &state.extracted_crops);
        if swap_refs.is_empty() {
            return;
        }

        let stage = "locking face identity";
        let at_ms = now_ms();
        self.progress(
            &run.id,
            Progress {
                stage: stage.to_owned(),
                at_ms,
                ..Default::default()
            },
        );
        self.staged(&run.id, stage, at_ms);
        batch.logs.push((at_ms, "stage".into(), stage.to_owned()));

        let push_lock_warning = |batch: &mut Batch, why: &str| {
            let message = format!("Face lock failed ({why}) — kept base render");
            batch.warnings.push(Warning {
                code: "face_identity_lock_failed".into(),
                message: message.clone(),
            });
            batch.logs.push((now_ms(), "warning".into(), message));
        };

        for (step_idx, pos) in image_positions.into_iter().enumerate() {
            let base = outcome.outputs[pos].clone();
            let payload = json!({
                "image": base.digest,
                "references": swap_refs.iter().map(|r| r.digest.as_str()).collect::<Vec<_>>(),
            });
            let mut inputs = Vec::with_capacity(1 + swap_refs.len());
            inputs.push(v1::InputFile {
                field: "image".to_owned(),
                digest: base.digest.clone(),
                length: base.length,
                media_type: base.media_type.clone(),
                order: 0,
            });
            for (ref_idx, r) in swap_refs.iter().enumerate() {
                inputs.push(v1::InputFile {
                    field: format!("references.{ref_idx}"),
                    digest: r.digest.clone(),
                    length: r.length,
                    media_type: r.media_type.clone(),
                    order: ref_idx as u32,
                });
            }

            let (spec, card_digest, card_bytes) =
                match build_face_identity_spec("swap_face", payload, inputs) {
                    Ok(built) => built,
                    Err(why) => {
                        push_lock_warning(batch, &why);
                        return;
                    }
                };

            let sub_id = if step_idx == 0 {
                run.sent_id().derived("face-lock")
            } else {
                run.sent_id().derived(&format!("face-lock-{step_idx}"))
            };
            let ref_slices: Vec<&ReferenceInput> = swap_refs.iter().collect();
            let res = self
                .run_face_subrun(
                    run,
                    machine,
                    link,
                    wake,
                    &sub_id,
                    spec,
                    card_digest,
                    card_bytes,
                    &ref_slices,
                    FACE_LOCK_STEP_TIMEOUT,
                )
                .await;

            match res {
                Ok(SubrunResult::Canceled) => {
                    let _ = link.purge_artifacts(&sub_id).await;
                    return;
                }
                Ok(SubrunResult::Outcome(swap_outcome)) if swap_outcome.status == "succeeded" => {
                    let Some(swap_product) = swap_outcome
                        .outputs
                        .iter()
                        .find(|p| {
                            p.media_type.starts_with("image/")
                                && p.checkpoint.is_none()
                                && !p.digest.is_empty()
                        })
                        .cloned()
                    else {
                        let _ = link.purge_artifacts(&sub_id).await;
                        push_lock_warning(batch, "swap_face produced no output image");
                        return;
                    };

                    let updated = v1::Product {
                        output: base.output.clone(),
                        checkpoint: None,
                        index: base.index,
                        rev: base.rev.saturating_add(1),
                        length: swap_product.length,
                        digest: swap_product.digest.clone(),
                        media_type: swap_product.media_type.clone(),
                        label: base.label.clone(),
                        duration_us: base.duration_us,
                        appended_from: None,
                    };
                    match self
                        .land_auxiliary_output(
                            run,
                            link,
                            &sub_id,
                            &swap_product.output,
                            swap_product.index,
                            swap_product.rev,
                            &updated,
                        )
                        .await
                    {
                        Ok(()) => {
                            let _ = link.purge_artifacts(&sub_id).await;
                            update_result_image_metadata(
                                outcome,
                                &base.output,
                                base.index,
                                &updated,
                                &swap_outcome,
                            );
                            outcome.outputs[pos] = updated;
                        }
                        Err(why) => {
                            warn!(
                                run = %run.id,
                                machine,
                                "face-identity swap_face export failed: {why}"
                            );
                            let _ = link.purge_artifacts(&sub_id).await;
                            push_lock_warning(batch, &why);
                            return;
                        }
                    }
                }
                Ok(SubrunResult::Outcome(swap_outcome)) => {
                    let why = calm_outcome_reason(&swap_outcome);
                    warn!(run = %run.id, machine, "face-identity swap_face failed: {why}");
                    let _ = link.purge_artifacts(&sub_id).await;
                    push_lock_warning(batch, &why);
                    return;
                }
                Err(why) => {
                    warn!(run = %run.id, machine, "face-identity swap_face errored: {why}");
                    let _ = link.purge_artifacts(&sub_id).await;
                    push_lock_warning(batch, &why);
                    return;
                }
            }
        }
    }

    /// Best-effort cleanup of Step 1's temporary `extract_faces` sub-run artifacts on `machine`.
    pub(crate) async fn cleanup_face_pre_subrun(link: &Link, state: &mut FaceWorkflowState) {
        if let Some(sub_id) = state.pre_subrun.take() {
            let _ = link.purge_artifacts(&sub_id).await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_spec(payload: Value, inputs: Vec<v1::InputFile>) -> v1::RunSpec {
        v1::RunSpec {
            kind: v1::RunKind::Call,
            source: Some(v1::Source::Release(v1::Release {
                package: "_/flux-2".into(),
                release: "0.1.0".into(),
                digest: String::new(),
                card: String::new(),
            })),
            entrypoint: "image".into(),
            payload: Some(v1::Json::parse(payload.to_string()).unwrap()),
            inputs,
            ..Default::default()
        }
    }

    #[test]
    fn strip_face_identity_removes_only_face_identity_key() {
        let mut spec = sample_spec(
            json!({
                "prompt": "portrait",
                "face_identity": "lock",
                "seed": 42
            }),
            vec![],
        );
        strip_face_identity_from_spec(&mut spec);
        let parsed: Value = serde_json::from_str(spec.payload.as_ref().unwrap().get()).unwrap();
        assert!(parsed.get("face_identity").is_none());
        assert_eq!(parsed["prompt"], json!("portrait"));
        assert_eq!(parsed["seed"], json!(42));
    }

    #[test]
    fn extract_and_attach_face_crops_preserve_originals_and_append_crops() {
        let orig_digest = format!("sha256:{}", "a".repeat(64));
        let crop_digest = format!("sha256:{}", "b".repeat(64));
        let mut spec = sample_spec(
            json!({
                "prompt": {
                    "text": "photo of <hero> in Paris",
                    "references": [
                        {
                            "key": "hero",
                            "type": "image",
                            "file": orig_digest,
                            "role": "reference"
                        }
                    ]
                },
                "face_identity": "refine"
            }),
            vec![v1::InputFile {
                field: "prompt.references.0.file".into(),
                digest: orig_digest.clone(),
                length: 1234,
                media_type: "image/png".into(),
                order: 0,
            }],
        );

        let refs = extract_reference_images(&spec);
        assert_eq!(refs.len(), 1);
        assert_eq!(refs[0].digest, orig_digest);

        let crops = vec![ExtractedFaceArtifact {
            digest: crop_digest.clone(),
            length: 567,
            media_type: "image/webp".into(),
            source_ref_index: Some(0),
        }];
        let warning = attach_face_crops_to_spec(&mut spec, "_/flux-2/image", &crops);
        assert!(warning.is_none());
        strip_face_identity_from_spec(&mut spec);

        let parsed: Value = serde_json::from_str(spec.payload.as_ref().unwrap().get()).unwrap();
        assert!(parsed.get("face_identity").is_none());
        let prompt_refs = parsed["prompt"]["references"].as_array().unwrap();
        assert_eq!(prompt_refs.len(), 2);
        assert_eq!(prompt_refs[0]["file"], json!(orig_digest));
        assert_eq!(prompt_refs[1]["file"], json!(crop_digest));
        assert_eq!(prompt_refs[1]["role"], json!("reference"));
        assert_eq!(spec.inputs.len(), 2);
        assert_eq!(spec.inputs[1].field, "prompt.references.1.file");
        assert_eq!(spec.inputs[1].digest, crop_digest);
    }

    #[test]
    fn attach_face_crops_respects_per_model_reference_caps() {
        let d1 = format!("sha256:{}", "1".repeat(64));
        let d2 = format!("sha256:{}", "2".repeat(64));
        let d3 = format!("sha256:{}", "3".repeat(64));
        let c1 = format!("sha256:{}", "a".repeat(64));
        let c2 = format!("sha256:{}", "b".repeat(64));
        let crops = vec![
            ExtractedFaceArtifact {
                digest: c1.clone(),
                length: 100,
                media_type: "image/webp".into(),
                source_ref_index: Some(0),
            },
            ExtractedFaceArtifact {
                digest: c2.clone(),
                length: 100,
                media_type: "image/webp".into(),
                source_ref_index: Some(1),
            },
        ];

        // Hunyuan-Image-3 allows at most 3 pictures: with 2 existing, only 1 crop fits.
        let mut spec_two = v1::RunSpec {
            kind: v1::RunKind::Call,
            source: Some(v1::Source::Release(v1::Release {
                package: "_/hunyuan-image-3".into(),
                release: "0.1.0".into(),
                digest: String::new(),
                card: String::new(),
            })),
            entrypoint: "image".into(),
            payload: Some(
                v1::Json::parse(
                    json!({
                        "prompt": "two friends",
                        "pictures": [d1, d2],
                    })
                    .to_string(),
                )
                .unwrap(),
            ),
            inputs: vec![
                v1::InputFile {
                    field: "pictures.0".into(),
                    digest: d1.clone(),
                    length: 10,
                    media_type: "image/png".into(),
                    order: 0,
                },
                v1::InputFile {
                    field: "pictures.1".into(),
                    digest: d2.clone(),
                    length: 10,
                    media_type: "image/png".into(),
                    order: 1,
                },
            ],
            ..Default::default()
        };
        let warn = attach_face_crops_to_spec(&mut spec_two, "_/hunyuan-image-3/image", &crops);
        assert!(warn.is_some());
        assert_eq!(warn.unwrap().code, "face_identity_crops_capped");
        let parsed: Value = serde_json::from_str(spec_two.payload.as_ref().unwrap().get()).unwrap();
        assert_eq!(parsed["prompt"], json!("two friends"));
        let pics = parsed["pictures"].as_array().unwrap();
        assert_eq!(pics.len(), 3);
        assert_eq!(pics[2], json!(c1));
        assert_eq!(spec_two.inputs.len(), 3);

        // With 3 existing pictures on Hunyuan-Image-3, 0 crops fit and payload stays untouched.
        let mut spec_full = spec_two.clone();
        spec_full.inputs[2].digest = d3.clone();
        spec_full.payload = Some(
            v1::Json::parse(
                json!({
                    "prompt": "three friends",
                    "pictures": [d1, d2, d3],
                })
                .to_string(),
            )
            .unwrap(),
        );
        let warn_full =
            attach_face_crops_to_spec(&mut spec_full, "_/hunyuan-image-3/image", &crops);
        assert!(warn_full.is_some());
        let parsed_full: Value =
            serde_json::from_str(spec_full.payload.as_ref().unwrap().get()).unwrap();
        assert_eq!(parsed_full["pictures"].as_array().unwrap().len(), 3);
        assert_eq!(spec_full.inputs.len(), 3);
    }

    #[test]
    fn attach_face_crops_sorts_after_existing_map_reference_keys() {
        let d_hero = format!("sha256:{}", "1".repeat(64));
        let d_zebra = format!("sha256:{}", "2".repeat(64));
        let d_crop = format!("sha256:{}", "c".repeat(64));
        let mut spec = sample_spec(
            json!({
                "prompt": {
                    "text": "photo of <hero> and <zebra>",
                    "references": {
                        "hero": { "type": "image", "file": d_hero },
                        "zebra": { "type": "image", "file": d_zebra }
                    }
                }
            }),
            vec![
                v1::InputFile {
                    field: "prompt.references.hero.file".into(),
                    digest: d_hero,
                    length: 10,
                    media_type: "image/png".into(),
                    order: 0,
                },
                v1::InputFile {
                    field: "prompt.references.zebra.file".into(),
                    digest: d_zebra,
                    length: 10,
                    media_type: "image/png".into(),
                    order: 1,
                },
            ],
        );
        let crops = vec![ExtractedFaceArtifact {
            digest: d_crop,
            length: 100,
            media_type: "image/webp".into(),
            source_ref_index: Some(0),
        }];
        let warning = attach_face_crops_to_spec(&mut spec, "_/flux-2/image", &crops);
        assert!(warning.is_none());
        let parsed: Value = serde_json::from_str(spec.payload.as_ref().unwrap().get()).unwrap();
        let keys: Vec<&String> = parsed["prompt"]["references"]
            .as_object()
            .unwrap()
            .keys()
            .collect();
        assert_eq!(keys.len(), 3);
        assert_eq!(keys[0], "hero");
        assert_eq!(keys[1], "zebra");
        assert!(keys[2].as_str() > keys[1].as_str());
    }

    #[test]
    fn attach_face_crops_supports_pictures_objects_without_rewriting_string_prompt() {
        let d_orig = format!("sha256:{}", "4".repeat(64));
        let d_crop = format!("sha256:{}", "5".repeat(64));
        let mut spec = v1::RunSpec {
            kind: v1::RunKind::Call,
            source: Some(v1::Source::Release(v1::Release {
                package: "_/hidream-o1".into(),
                release: "0.1.0".into(),
                digest: String::new(),
                card: String::new(),
            })),
            entrypoint: "image".into(),
            payload: Some(
                v1::Json::parse(
                    json!({
                        "prompt": "portrait of hero in Kyoto",
                        "pictures": [
                            { "name": "hero", "image": d_orig, "role": "reference" }
                        ]
                    })
                    .to_string(),
                )
                .unwrap(),
            ),
            inputs: vec![v1::InputFile {
                field: "pictures.0.image".into(),
                digest: d_orig.clone(),
                length: 123,
                media_type: "image/png".into(),
                order: 0,
            }],
            ..Default::default()
        };

        let refs = extract_reference_images(&spec);
        assert_eq!(refs.len(), 1);
        assert_eq!(refs[0].digest, d_orig);

        let crops = vec![ExtractedFaceArtifact {
            digest: d_crop.clone(),
            length: 456,
            media_type: "image/webp".into(),
            source_ref_index: Some(0),
        }];
        let warning = attach_face_crops_to_spec(&mut spec, "_/hidream-o1/image", &crops);
        assert!(warning.is_none());

        let parsed: Value = serde_json::from_str(spec.payload.as_ref().unwrap().get()).unwrap();
        assert_eq!(parsed["prompt"], json!("portrait of hero in Kyoto"));
        let pics = parsed["pictures"].as_array().unwrap();
        assert_eq!(pics.len(), 2);
        assert_eq!(pics[1]["image"], json!(d_crop));
        assert_eq!(pics[1]["role"], json!("reference"));
        assert_eq!(spec.inputs.len(), 2);
        assert_eq!(spec.inputs[1].field, "pictures.1.image");
    }

    #[test]
    fn build_swap_references_replaces_wide_refs_with_crops_and_keeps_closeups() {
        let orig_wide = ReferenceInput {
            digest: format!("sha256:{}", "1".repeat(64)),
            length: 100,
            media_type: "image/png".into(),
        };
        let orig_closeup = ReferenceInput {
            digest: format!("sha256:{}", "2".repeat(64)),
            length: 200,
            media_type: "image/png".into(),
        };
        let crop_wide = ExtractedFaceArtifact {
            digest: format!("sha256:{}", "3".repeat(64)),
            length: 150,
            media_type: "image/webp".into(),
            source_ref_index: Some(0),
        };
        let swap_refs = build_swap_references(&[orig_wide, orig_closeup.clone()], &[crop_wide.clone()]);
        assert_eq!(swap_refs.len(), 2);
        assert_eq!(swap_refs[0].digest, crop_wide.digest);
        assert_eq!(swap_refs[1].digest, orig_closeup.digest);
    }

    #[test]
    fn build_face_identity_spec_uses_only_builtin_models() {
        let (extract_spec, ..) = build_face_identity_spec(
            "extract_faces",
            json!({ "references": [] }),
            vec![],
        )
        .unwrap();
        assert_eq!(extract_spec.entrypoint, "extract_faces");
        assert_eq!(extract_spec.models.len(), 1);
        assert_eq!(extract_spec.models[0].parameter, "face_detector");

        let (swap_spec, ..) = build_face_identity_spec(
            "swap_face",
            json!({ "image": "sha256:aaa", "references": ["sha256:bbb"] }),
            vec![],
        )
        .unwrap();
        assert_eq!(swap_spec.entrypoint, "swap_face");
        assert_eq!(swap_spec.models.len(), 3);
        let params: Vec<&str> = swap_spec.models.iter().map(|m| m.parameter.as_str()).collect();
        assert_eq!(params, vec!["face_detector", "face_embedder", "face_swapper"]);
    }
}
