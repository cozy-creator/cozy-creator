//! An output is reusable only when its canonical render inputs and its bytes
//! both match (and, for live resume, its runtime environment matches too).
//! Persist the receipt alongside the ordinary flat run metadata. Old metadata
//! remains readable, but cannot establish a cache hit.
use crate::{
    EvalError, Result,
    manifest::{EvalTrack, ModelModality, ModelSpec, PromptStyle, ReferenceStyle},
};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    io::{self, Read},
    path::Path,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ProvenanceKey {
    /// Canonical render-affecting inputs only (no host paths, no git commit,
    /// no machine/cozy_bin/rewriter runtime environment, no judge-only rubric fields).
    pub(crate) input_key: String,
    /// Live-render runtime environment key (`api::version()`, `api::commit()`, `git_sha`,
    /// `machine`, `cozy_bin`, and Arm 3 Calcifer/rewriter identity).
    pub(crate) runtime_key: String,
}

/// Canonical render-affecting projection of [`ModelSpec`] excluding display/judge metadata
/// (`primary`, `notes`).
#[derive(Serialize)]
pub(crate) struct CanonicalModelRenderSpec<'a> {
    pub(crate) name: &'a str,
    pub(crate) target: &'a str,
    pub(crate) modality: ModelModality,
    pub(crate) prompt_style: PromptStyle,
    pub(crate) prompt_field: &'a str,
    pub(crate) reference_style: ReferenceStyle,
    pub(crate) requires_reference: bool,
    pub(crate) supports_audio: bool,
    pub(crate) supports_duration_s: bool,
    pub(crate) default_duration_s: Option<u32>,
    pub(crate) model_overrides: &'a BTreeMap<String, String>,
    pub(crate) lora_overrides: &'a [String],
    pub(crate) extra_inputs: &'a BTreeMap<String, serde_json::Value>,
    pub(crate) track_overrides: &'a BTreeMap<EvalTrack, BTreeMap<String, serde_json::Value>>,
    pub(crate) supports_edit: bool,
    pub(crate) edit_use_img2img: bool,
    pub(crate) edit_strength: f32,
    pub(crate) supports_seed: bool,
    pub(crate) supports_aspect_ratio: bool,
    pub(crate) supports_megapixels: bool,
    pub(crate) megapixels_min: Option<f32>,
    pub(crate) megapixels_max: Option<f32>,
}

impl<'a> From<&'a ModelSpec> for CanonicalModelRenderSpec<'a> {
    fn from(spec: &'a ModelSpec) -> Self {
        Self {
            name: &spec.name,
            target: &spec.target,
            modality: spec.modality,
            prompt_style: spec.prompt_style,
            prompt_field: &spec.prompt_field,
            reference_style: spec.reference_style,
            requires_reference: spec.requires_reference,
            supports_audio: spec.supports_audio,
            supports_duration_s: spec.supports_duration_s,
            default_duration_s: spec.default_duration_s,
            model_overrides: &spec.model_overrides,
            lora_overrides: &spec.lora_overrides,
            extra_inputs: &spec.extra_inputs,
            track_overrides: &spec.track_overrides,
            supports_edit: spec.supports_edit,
            edit_use_img2img: spec.edit_use_img2img,
            edit_strength: spec.edit_strength,
            supports_seed: spec.supports_seed,
            supports_aspect_ratio: spec.supports_aspect_ratio,
            supports_megapixels: spec.supports_megapixels,
            megapixels_min: spec.megapixels_min,
            megapixels_max: spec.megapixels_max,
        }
    }
}

/// Content-addressed media reference stripped of host directory prefixes.
#[derive(Serialize)]
pub(crate) struct CanonicalMediaRef {
    pub(crate) slot: String,
    pub(crate) filename: String,
    pub(crate) sha256: String,
}

#[derive(Serialize, Deserialize)]
struct Saved<T> {
    render_key: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    runtime_key: Option<String>,
    output_sha256: String,
    #[serde(flatten)]
    record: T,
}

pub(crate) fn content_sha256(path: &Path) -> Result<String> {
    let mut file = fs::File::open(path)?;
    let mut hash = Sha256::new();
    let mut buffer = [0; 64 * 1024];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hash.update(&buffer[..n]);
    }
    Ok(hex::encode(hash.finalize()))
}

pub(crate) fn media_ref(slot: impl Into<String>, path: &Path) -> Result<CanonicalMediaRef> {
    let filename = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_owned();
    Ok(CanonicalMediaRef {
        slot: slot.into(),
        filename,
        sha256: content_sha256(path)?,
    })
}

pub(crate) fn input_key(canonical_inputs: impl Serialize) -> Result<String> {
    let bytes = serde_json::to_vec(&("render-input-v2", canonical_inputs))?;
    Ok(hex::encode(Sha256::digest(bytes)))
}

pub(crate) fn runtime_key(runtime_env: impl Serialize) -> Result<String> {
    let bytes = serde_json::to_vec(&("render-runtime-v1", api::version(), api::commit(), runtime_env))?;
    Ok(hex::encode(Sha256::digest(bytes)))
}

pub(crate) fn load<T: DeserializeOwned>(
    meta: &Path,
    media: &Path,
    expected: &ProvenanceKey,
    score_only: bool,
) -> Result<Option<T>> {
    let cached = match fs::read(meta) {
        Ok(bytes) => serde_json::from_slice::<Saved<T>>(&bytes).ok(),
        Err(e) if e.kind() == io::ErrorKind::NotFound => None,
        Err(e) => return Err(e.into()),
    };
    if let Some(saved) = cached
        && saved.render_key == expected.input_key
        && (score_only || saved.runtime_key.as_deref() == Some(expected.runtime_key.as_str()))
        && saved.output_sha256 == content_sha256(media)?
    {
        return Ok(Some(saved.record));
    }
    if score_only {
        return Err(EvalError::Manifest(format!(
            "Cannot verify provenance for {}. Restore matching media and metadata or render again before scoring.",
            media.display()
        )));
    }
    Ok(None)
}

pub(crate) fn save(
    meta: &Path,
    media: &Path,
    key: &ProvenanceKey,
    record: &impl Serialize,
    rendered: bool,
) -> Result<()> {
    let json = if rendered {
        serde_json::to_string_pretty(&Saved {
            render_key: key.input_key.clone(),
            runtime_key: Some(key.runtime_key.clone()),
            output_sha256: content_sha256(media)?,
            record,
        })?
    } else {
        serde_json::to_string_pretty(record)?
    };
    fs::write(meta, json + "\n")?;
    Ok(())
}

/// Verify that `media` on disk matches `output_sha256` when present in `meta`.
/// Missing metadata or minimal test fixtures without `output_sha256` are allowed.
pub(crate) fn verify_output_digest_if_present(meta: &Path, media: &Path) -> Result<()> {
    let raw = match fs::read(meta) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e.into()),
    };
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(&raw) else {
        return Ok(());
    };
    let Some(expected_val) = val.as_object().and_then(|obj| obj.get("output_sha256")) else {
        return Ok(());
    };
    let Some(expected) = expected_val.as_str() else {
        return Err(EvalError::Manifest(format!(
            "Invalid output_sha256 provenance field in {} for {}.",
            meta.display(),
            media.display()
        )));
    };
    let actual = content_sha256(media)?;
    if actual != expected {
        return Err(EvalError::Manifest(format!(
            "Output provenance mismatch for {}: metadata recorded sha256 {expected}, found {actual}. Restore matching media and metadata or render again before scoring.",
            media.display()
        )));
    }
    Ok(())
}
