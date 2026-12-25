//! Pure-Rust `cozy run` benchmark orchestrator (`std::process::Command`).
//!
//! Executes real consumer `cozy run <target> --input <req.json> -o <export_dir> -y [--on <machine>]`
//! commands inside an isolated scratch Cozy project, supporting:
//! - Safe project-path guard (refuses protected user directories).
//! - Resume-on-existing valid PNG outputs.
//! - Multi-checkpoint / LoRA sweep targets (`CheckpointTarget`).
//! - Lossless canonical PNG archival and structured `RunRecord` / `RunLog` persistence.

use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use jiff::Timestamp;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use strassen_media::{decode_image_file_rgb, write_image_rgb};

use crate::manifest::{EvalItem, EvalTrack, ModelModality, ModelSpec, PromptStyle, ReferenceStyle};
use crate::metrics::video::probe_video_file;
use crate::{EvalError, Result};

/// Protected substrings refused for benchmark scratch project paths.
const FORBIDDEN_PROJECT_SUBSTRINGS: &[&str] = &["documents", "desktop"];

/// Named model or fine-tune/training checkpoint to execute across a suite.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckpointTarget {
    /// Output folder label (e.g. `"flux-3-klein"`, `"base"`, `"step_500"`, `"lora_v2"`).
    pub label: String,
    /// Optional training step associated with this checkpoint (for trajectory analysis).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<u64>,
    /// Underlying Cozy CLI model specification (may include LoRA/checkpoint `--model` overrides).
    pub model: ModelSpec,
}

impl CheckpointTarget {
    /// Wrap a standard catalog [`ModelSpec`] as a runnable target.
    pub fn from_model(model: ModelSpec) -> Self {
        let label = model.name.clone();
        Self {
            label,
            step: None,
            model,
        }
    }
}

/// Configuration for [`run_suite`].
#[derive(Debug, Clone)]
pub struct RunnerConfig {
    /// Path or binary name for the `cozy` CLI (`"cozy"` by default).
    pub cozy_bin: String,
    /// Isolated scratch Cozy project directory (e.g. `/tmp/cozy_eval_proj`).
    pub project_dir: PathBuf,
    /// Base directory for resolving relative dataset reference paths.
    pub datasets_dir: PathBuf,
    /// Root output directory where `<label>/<track>/<item_id>.png` and `.meta.json` are stored.
    pub results_dir: PathBuf,
    /// Optional Cozy machine name forwarded via `--on <machine>`.
    pub machine: Option<String>,
    /// Optional precision lane forwarded via `--lane <lane>`.
    pub lane: Option<String>,
    /// Default deterministic RNG seed when an item does not specify one.
    pub seed: u64,
    /// Optional megapixels override (clamped per model constraints).
    pub megapixels_override: Option<f32>,
    /// Per-invocation timeout in seconds.
    pub timeout_secs: u64,
    /// Re-run items even if a valid output PNG already exists.
    pub overwrite: bool,
    /// Build payloads and CLI invocations without executing `cozy run`.
    pub dry_run: bool,
    /// Enable strict live StepVerifier qualification mode (`--verify-plan`) and fail whenever
    /// `plan_verification_mismatches > 0`, `plan_verification_checked_steps == 0`, or verification
    /// telemetry is absent.
    pub verify_plan: bool,
    /// Extra `--model slot=ref` overrides applied to every executed target.
    pub extra_model_overrides: BTreeMap<String, String>,
    /// Extra `--lora <spec>` overrides applied to every executed target.
    pub extra_lora_overrides: Vec<String>,
}

impl Default for RunnerConfig {
    fn default() -> Self {
        Self {
            cozy_bin: "cozy".to_owned(),
            project_dir: std::env::temp_dir().join("cozy_eval_proj"),
            datasets_dir: PathBuf::from("."),
            results_dir: PathBuf::from("eval_results"),
            machine: None,
            lane: None,
            seed: 42,
            megapixels_override: None,
            timeout_secs: 600,
            overwrite: false,
            dry_run: false,
            verify_plan: false,
            extra_model_overrides: BTreeMap::new(),
            extra_lora_overrides: Vec::new(),
        }
    }
}

/// Execution outcome of a single `(target, item)` run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunStatus {
    Ok,
    SkippedExisting,
    DryRun,
    Failed,
    Timeout,
    NoOutputImage,
    NoOutputVideo,
}

impl RunStatus {
    /// Whether an output image is available for downstream scoring.
    pub fn has_output(self) -> bool {
        matches!(self, Self::Ok | Self::SkippedExisting)
    }
}

/// Persisted execution metadata for one `(target, item)` run (`<item_id>.meta.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunRecord {
    pub model: String,
    pub target: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<u64>,
    pub track: EvalTrack,
    pub item_id: String,
    pub status: RunStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elapsed_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub machine: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lane: Option<String>,
    pub seed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_image: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_video: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_size: Option<[u32; 2]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cmd: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request: Option<Value>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub stdout_tail: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub stderr_tail: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan_verification_mismatches: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan_verification_checked_steps: Option<u64>,
}

/// Aggregate run log written to `<results_dir>/run_log.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunLog {
    pub timestamp_utc: String,
    pub machine: Option<String>,
    pub lane: Option<String>,
    pub seed: u64,
    pub models: Vec<String>,
    pub tracks: Vec<EvalTrack>,
    pub total: usize,
    pub ok: usize,
    pub skipped_existing: usize,
    pub failed: usize,
    pub records: Vec<RunRecord>,
}

/// Resolve a path to an absolute, canonical-ancestor-normalized path even when the leaf directory
/// does not exist yet (prevents bypassing protected-path checks via relative paths or symlinks).
pub(crate) fn resolve_canonical_with_missing_tail(path: &Path) -> Result<PathBuf> {
    let abs = std::path::absolute(path)?;
    if let Ok(canon) = abs.canonicalize() {
        return Ok(canon);
    }
    let mut existing = abs.as_path();
    let mut missing_parts = Vec::new();
    while !existing.exists() {
        if let Some(name) = existing.file_name() {
            missing_parts.push(name.to_os_string());
        }
        match existing.parent() {
            Some(parent) if !parent.as_os_str().is_empty() && parent != existing => {
                existing = parent;
            }
            _ => break,
        }
    }
    let mut resolved = existing
        .canonicalize()
        .unwrap_or_else(|_| existing.to_path_buf());
    for part in missing_parts.into_iter().rev() {
        resolved.push(part);
    }
    Ok(resolved)
}

/// Resolve `cozy_bin` to an absolute path when it contains a path separator (e.g. `./target/debug/cozy`),
/// while preserving bare PATH-resolved executable names like `"cozy"`.
pub(crate) fn resolve_cozy_bin(cozy_bin: &str) -> Result<String> {
    let p = Path::new(cozy_bin);
    let has_separator = cozy_bin.contains('/') || cozy_bin.contains('\\') || p.components().count() > 1;
    if has_separator && p.is_relative() {
        let abs = std::path::absolute(p)?;
        Ok(abs.to_string_lossy().into_owned())
    } else {
        Ok(cozy_bin.to_owned())
    }
}

/// Reject empty labels, path separators, and `..` traversal components in target/checkpoint labels.
pub fn validate_target_label(label: &str) -> Result<()> {
    let trimmed = label.trim();
    if trimmed.is_empty() {
        return Err(EvalError::Config("target label must not be empty".into()));
    }
    if trimmed.contains('/') || trimmed.contains('\\') {
        return Err(EvalError::Config(format!(
            "target label `{label}` must not contain path separators"
        )));
    }
    let mut comps = Path::new(trimmed).components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => Ok(()),
        _ => Err(EvalError::Config(format!(
            "target label `{label}` must be a single safe path segment"
        ))),
    }
}

/// Verify that `project_dir` is not inside a protected user directory and initialize an
/// unencrypted scratch Cozy project there when absent.
pub fn ensure_isolated_project(project_dir: &Path, cozy_bin: &str, dry_run: bool) -> Result<()> {
    let resolved = resolve_canonical_with_missing_tail(project_dir)?;
    let resolved_str = resolved.to_string_lossy().to_ascii_lowercase();
    let raw_str = project_dir.to_string_lossy().to_ascii_lowercase();
    for bad in FORBIDDEN_PROJECT_SUBSTRINGS {
        if resolved_str.contains(bad) || raw_str.contains(bad) {
            return Err(EvalError::ProtectedProjectPath(format!(
                "{} (resolved: {}, matches protected substring `{bad}`; use an isolated scratch directory)",
                project_dir.display(),
                resolved.display()
            )));
        }
    }
    if project_dir.join("project.db").exists() || project_dir.join(".cozy").exists() {
        return Ok(());
    }
    if dry_run {
        return Ok(());
    }
    let resolved_bin = resolve_cozy_bin(cozy_bin)?;
    fs::create_dir_all(project_dir)?;
    let output = Command::new(&resolved_bin)
        .args(["new", "--unencrypted", "--no-open", "-y"])
        .arg(project_dir)
        .output()
        .map_err(|e| EvalError::Runner(format!("failed to invoke `{resolved_bin} new`: {e}")))?;
    if !output.status.success() {
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(EvalError::Runner(format!(
            "`{resolved_bin} new` failed with {:?}\nSTDOUT: {stdout}\nSTDERR: {stderr}",
            output.status.code()
        )));
    }
    Ok(())
}

/// Construct the exact JSON input payload passed to `cozy run --input <request.json>`.
pub fn build_request_payload(
    spec: &ModelSpec,
    item: &EvalItem,
    datasets_dir: &Path,
    default_seed: u64,
    megapixels_override: Option<f32>,
) -> Result<Value> {
    let mut payload = Map::new();
    let seed = item.seed.unwrap_or(default_seed);

    let effective_duration = item.duration_s.or(spec.default_duration_s).unwrap_or(5);

    match spec.prompt_style {
        PromptStyle::Field => {
            if !spec.prompt_field.is_empty() {
                let mut prompt_text = item.prompt.clone();
                if spec.target.starts_with("minimax-h3/")
                    && let Some(ref soundscape) = item.audio_prompt
                    && !soundscape.trim().is_empty()
                    && !prompt_text.to_ascii_lowercase().contains("overall_soundscape:")
                {
                    prompt_text.push_str("\noverall_soundscape: ");
                    prompt_text.push_str(soundscape.trim());
                }
                payload.insert(spec.prompt_field.clone(), Value::String(prompt_text));
            }
        }
        PromptStyle::None => {}
    }

    if spec.supports_seed {
        payload.insert("seed".to_owned(), json!(seed));
    }

    if spec.supports_duration_s {
        let dur = if spec.target.starts_with("minimax-h3/") {
            effective_duration.clamp(5, 15)
        } else {
            effective_duration
        };
        payload.insert("duration_s".to_owned(), json!(dur));
    }

    if spec.supports_aspect_ratio
        && let Some(ar) = &item.aspect_ratio
        && !ar.is_empty()
    {
        payload.insert("aspect_ratio".to_owned(), Value::String(ar.clone()));
    }

    if let Some(mut mp) = megapixels_override
        && spec.supports_megapixels
    {
        if let Some(min_mp) = spec.megapixels_min {
            mp = mp.max(min_mp);
        }
        if let Some(max_mp) = spec.megapixels_max {
            mp = mp.min(max_mp);
        }
        payload.insert("megapixels".to_owned(), json!(mp));
    }

    for (k, v) in &spec.extra_inputs {
        payload.insert(k.clone(), v.clone());
    }
    if let Some(track_map) = spec.track_overrides.get(&item.track) {
        for (k, v) in track_map {
            payload.insert(k.clone(), v.clone());
        }
    }

    match spec.reference_style {
        ReferenceStyle::ImageInput => {
            let Some(ref_rel) = item.reference_path() else {
                return Err(EvalError::Config(format!(
                    "model `{}` requires an input image, which item `{}` does not provide",
                    spec.name, item.id
                )));
            };
            let abs_str = resolve_media_path(ref_rel, datasets_dir);
            payload.insert("image".to_owned(), Value::String(abs_str));
        }
        ReferenceStyle::ImagesList => {
            let ref_paths = item.all_reference_paths();
            if !ref_paths.is_empty() {
                let imgs: Vec<Value> = ref_paths
                    .iter()
                    .map(|rel| Value::String(resolve_media_path(rel, datasets_dir)))
                    .collect();
                payload.insert("images".to_owned(), Value::Array(imgs));
            } else if spec.requires_reference {
                return Err(EvalError::Config(format!(
                    "model `{}` requires at least one input image, which item `{}` does not provide",
                    spec.name, item.id
                )));
            }
        }
        ReferenceStyle::VideoInput => {
            let Some(vid_rel) = item.video_path() else {
                return Err(EvalError::Config(format!(
                    "model `{}` requires an input video (`input_video`), which item `{}` does not provide",
                    spec.name, item.id
                )));
            };
            let abs_str = resolve_media_path(vid_rel, datasets_dir);
            payload.insert("video".to_owned(), Value::String(abs_str));
        }
        ReferenceStyle::Pictures => {
            let ref_paths = item.all_reference_paths();
            if !ref_paths.is_empty() {
                // Plain `Type::Str` + `pictures` models do not parse `<edit:...>` or `"role": "edit"`;
                // normalize any `<edit:refN>` tokens back to `<refN>` and bind `<ref1>`..`<refN>`.
                let pics: Vec<Value> = ref_paths
                    .iter()
                    .enumerate()
                    .map(|(idx, rel)| {
                        let abs_str = resolve_media_path(rel, datasets_dir);
                        json!({ "name": format!("ref{}", idx + 1), "image": abs_str })
                    })
                    .collect();
                payload.insert("pictures".to_owned(), Value::Array(pics));
                if spec.prompt_style == PromptStyle::Field && !spec.prompt_field.is_empty() {
                    let bound_prompt =
                        bind_reference_tags(&item.prompt, ref_paths.len(), false, true);
                    payload.insert(spec.prompt_field.clone(), Value::String(bound_prompt));
                }
            }
        }
        ReferenceStyle::FirstFrame => {
            if let Some(ref_rel) = item.reference_path() {
                let abs_str = resolve_media_path(ref_rel, datasets_dir);
                payload.insert("first_frame".to_owned(), Value::String(abs_str.clone()));
                if spec.target.starts_with("minimax-h3/") && item.prompt.contains("<ref1>") {
                    payload.insert(
                        "references".to_owned(),
                        json!([{ "name": "ref1", "image": abs_str }]),
                    );
                }
            }
        }
        ReferenceStyle::InlineReferences => {
            let ref_paths = item.all_reference_paths();
            if let Some(&first_rel) = ref_paths.first() {
                let first_abs = resolve_media_path(first_rel, datasets_dir);
                let is_edit_track = item.track == EvalTrack::ImageEdit;
                if spec.prompt_style == PromptStyle::Field && !spec.prompt_field.is_empty() {
                    let bound_prompt =
                        bind_reference_tags(&item.prompt, ref_paths.len(), is_edit_track, false);
                    payload.insert(spec.prompt_field.clone(), Value::String(bound_prompt));
                }
                let refs_arr: Vec<Value> = ref_paths
                    .iter()
                    .enumerate()
                    .map(|(idx, rel)| {
                        let abs_str = if idx == 0 {
                            first_abs.clone()
                        } else {
                            resolve_media_path(rel, datasets_dir)
                        };
                        let name = format!("ref{}", idx + 1);
                        if idx == 0 && is_edit_track {
                            json!({ "name": name, "image": abs_str, "role": "edit" })
                        } else {
                            json!({ "name": name, "image": abs_str })
                        }
                    })
                    .collect();
                payload.insert("references".to_owned(), Value::Array(refs_arr));
                if is_edit_track && spec.edit_use_img2img {
                    payload.insert("image".to_owned(), Value::String(first_abs));
                    payload.insert("denoise".to_owned(), json!(spec.edit_strength));
                }
            } else if spec.requires_reference {
                return Err(EvalError::Config(format!(
                    "model `{}` requires a reference image, which item `{}` does not provide",
                    spec.name, item.id
                )));
            }
        }
        ReferenceStyle::Img2Img => {
            if let Some(ref_rel) = item.reference_path() {
                let abs_str = resolve_media_path(ref_rel, datasets_dir);
                if spec.prompt_style == PromptStyle::Field && !spec.prompt_field.is_empty() {
                    payload.insert(
                        spec.prompt_field.clone(),
                        Value::String(item.effective_prompt_plain().to_owned()),
                    );
                }
                if item.track == EvalTrack::ImageEdit && spec.edit_use_img2img {
                    payload.insert("image".to_owned(), Value::String(abs_str));
                    payload.insert("denoise".to_owned(), json!(spec.edit_strength));
                }
            } else if spec.requires_reference {
                return Err(EvalError::Config(format!(
                    "model `{}` requires a reference image, which item `{}` does not provide",
                    spec.name, item.id
                )));
            }
        }
    }

    Ok(Value::Object(payload))
}

/// Normalize and prepend any missing `<ref1>` / `<edit:ref1>`, `<ref2>`, `<ref3>`, ... tokens
/// required to bind all `ref_count` reference images into a prompt.
pub(crate) fn bind_reference_tags(
    prompt: &str,
    ref_count: usize,
    use_edit_ref1: bool,
    strip_edit_tags: bool,
) -> String {
    if ref_count == 0 {
        return prompt.to_owned();
    }
    let mut body = if strip_edit_tags {
        let mut s = prompt.to_owned();
        for idx in 0..ref_count {
            let slot = idx + 1;
            let edit_tag = format!("<edit:ref{slot}>");
            if s.contains(&edit_tag) {
                s = s.replace(&edit_tag, &format!("<ref{slot}>"));
            }
        }
        s
    } else if use_edit_ref1 {
        if prompt.contains("<edit:ref1>") {
            prompt.to_owned()
        } else if prompt.contains("<ref1>") {
            prompt.replace("<ref1>", "<edit:ref1>")
        } else {
            prompt.to_owned()
        }
    } else {
        prompt.to_owned()
    };

    let mut missing = Vec::new();
    for idx in 0..ref_count {
        let slot = idx + 1;
        let ref_tag = format!("<ref{slot}>");
        let edit_tag = format!("<edit:ref{slot}>");
        if idx == 0 {
            if use_edit_ref1 {
                if !body.contains("<edit:ref1>") {
                    missing.push("<edit:ref1>".to_owned());
                }
            } else if strip_edit_tags {
                if !body.contains("<ref1>") {
                    missing.push("<ref1>".to_owned());
                }
            } else if !body.contains("<ref1>") && !body.contains("<edit:ref1>") {
                missing.push("<ref1>".to_owned());
            }
        } else {
            if strip_edit_tags && body.contains(&edit_tag) {
                body = body.replace(&edit_tag, &ref_tag);
            }
            if !body.contains(&ref_tag) && !body.contains(&edit_tag) {
                missing.push(ref_tag);
            }
        }
    }

    if missing.is_empty() {
        body
    } else {
        format!("{} {}", missing.join(" "), body)
    }
}

fn resolve_media_path(rel_or_abs: &str, datasets_dir: &Path) -> String {
    let candidate = Path::new(rel_or_abs);
    let full = if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        datasets_dir.join(candidate)
    };
    let abs = full.canonicalize().unwrap_or(full);
    abs.to_string_lossy().into_owned()
}

/// Build the exact `cozy run ...` argv vector for a request.
#[allow(clippy::too_many_arguments)]
pub fn build_cozy_command(
    cozy_bin: &str,
    spec: &ModelSpec,
    request_path: &Path,
    export_dir: &Path,
    machine: Option<&str>,
    lane: Option<&str>,
    extra_model_overrides: &BTreeMap<String, String>,
    extra_lora_overrides: &[String],
) -> Vec<String> {
    let mut cmd = vec![
        cozy_bin.to_owned(),
        "run".to_owned(),
        spec.target.clone(),
        "--input".to_owned(),
        request_path.to_string_lossy().into_owned(),
        "-o".to_owned(),
        export_dir.to_string_lossy().into_owned(),
        "-y".to_owned(),
    ];
    if let Some(m) = machine
        && !m.trim().is_empty()
    {
        cmd.push("--on".to_owned());
        cmd.push(m.to_owned());
    }
    if let Some(l) = lane
        && !l.trim().is_empty()
    {
        cmd.push("--lane".to_owned());
        cmd.push(l.to_owned());
    }
    let mut merged = spec.model_overrides.clone();
    for (slot, reference) in extra_model_overrides {
        merged.insert(slot.clone(), reference.clone());
    }
    for (slot, reference) in merged {
        cmd.push("--model".to_owned());
        cmd.push(format!("{slot}={reference}"));
    }
    for lora in spec.lora_overrides.iter().chain(extra_lora_overrides.iter()) {
        if !lora.trim().is_empty() {
            cmd.push("--lora".to_owned());
            cmd.push(lora.clone());
        }
    }
    cmd
}

/// Check whether `path` exists and decodes cleanly as a non-empty RGB image.
pub fn is_valid_image_file(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if meta.len() < 64 {
        return false;
    }
    decode_image_file_rgb(path).is_ok()
}

/// Check whether `path` exists and looks like a non-empty valid MP4/MOV/WebM video container.
pub fn is_valid_video_file(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if meta.len() < 128 {
        return false;
    }
    let Ok(mut f) = fs::File::open(path) else {
        return false;
    };
    let mut hdr = [0u8; 12];
    if f.read_exact(&mut hdr).is_err() {
        return false;
    }
    // ISO BMFF / MP4 / MOV box header (`ftyp`, `moov`, `mdat`, `free`, `wide`) or WebM/MKV EBML.
    matches!(
        &hdr[4..8],
        b"ftyp" | b"moov" | b"mdat" | b"free" | b"wide"
    ) || hdr.starts_with(&[0x1A, 0x45, 0xDF, 0xA3])
}

/// Find the largest exported image file (`.png`, `.webp`, `.jpg`, `.jpeg`, `.ppm`) under `dir`.
pub(crate) fn find_exported_image(dir: &Path) -> Option<PathBuf> {
    find_exported_by_ext(dir, &["png", "webp", "jpg", "jpeg", "ppm"])
}

/// Find the largest exported video file (`.mp4`, `.mov`, `.webm`, `.mkv`) under `dir`.
pub(crate) fn find_exported_video(dir: &Path) -> Option<PathBuf> {
    find_exported_by_ext(dir, &["mp4", "mov", "webm", "mkv"])
}

fn find_exported_by_ext(dir: &Path, exts: &[&str]) -> Option<PathBuf> {
    let mut candidates: Vec<(u64, PathBuf)> = Vec::new();
    collect_files_recursive(dir, exts, &mut candidates);
    candidates.sort_by_key(|a| std::cmp::Reverse(a.0));
    candidates.into_iter().next().map(|(_, p)| p)
}

fn collect_files_recursive(dir: &Path, exts: &[&str], out: &mut Vec<(u64, PathBuf)>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_symlink() {
            continue;
        }
        let path = entry.path();
        if ft.is_dir() {
            collect_files_recursive(&path, exts, out);
        } else if ft.is_file() {
            let ext = path
                .extension()
                .and_then(|s| s.to_str())
                .map(str::to_ascii_lowercase);
            if ext.as_deref().is_some_and(|e| exts.contains(&e))
                && let Ok(meta) = entry.metadata()
                && meta.len() > 0
            {
                out.push((meta.len(), path));
            }
        }
    }
}

pub(crate) fn tail_string(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        s.to_owned()
    } else {
        s.chars().skip(count - max_chars).collect()
    }
}

/// Run a child process with a wall-clock timeout while concurrently draining stdout and stderr on
/// dedicated reader threads (preventing OS pipe-buffer deadlocks on large outputs and avoiding
/// hangs on orphaned grandchild pipe handles after timeout).
pub(crate) fn run_command_with_timeout(
    argv: &[String],
    cwd: &Path,
    timeout: Duration,
) -> Result<(Option<i32>, String, String, bool)> {
    let (program, args) = argv
        .split_first()
        .ok_or_else(|| EvalError::Runner("empty command argv".into()))?;

    let mut child = Command::new(program)
        .args(args)
        .current_dir(cwd)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| EvalError::Runner(format!("failed to spawn `{program}`: {e}")))?;

    let (tx_out, rx_out) = mpsc::channel();
    if let Some(mut pipe) = child.stdout.take() {
        thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = pipe.read_to_end(&mut buf);
            let _ = tx_out.send(buf);
        });
    } else {
        let _ = tx_out.send(Vec::new());
    }

    let (tx_err, rx_err) = mpsc::channel();
    if let Some(mut pipe) = child.stderr.take() {
        thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = pipe.read_to_end(&mut buf);
            let _ = tx_err.send(buf);
        });
    } else {
        let _ = tx_err.send(Vec::new());
    }

    let start = Instant::now();
    loop {
        match child.try_wait()? {
            Some(status) => {
                let out_bytes = rx_out
                    .recv_timeout(Duration::from_secs(2))
                    .unwrap_or_default();
                let err_bytes = rx_err
                    .recv_timeout(Duration::from_secs(2))
                    .unwrap_or_default();
                return Ok((
                    status.code(),
                    String::from_utf8_lossy(&out_bytes).into_owned(),
                    String::from_utf8_lossy(&err_bytes).into_owned(),
                    false,
                ));
            }
            None => {
                if start.elapsed() >= timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    // Bounded drain so orphaned grandchild processes holding pipes cannot stall us.
                    let out_bytes = rx_out
                        .recv_timeout(Duration::from_millis(250))
                        .unwrap_or_default();
                    let err_bytes = rx_err
                        .recv_timeout(Duration::from_millis(250))
                        .unwrap_or_default();
                    return Ok((
                        None,
                        String::from_utf8_lossy(&out_bytes).into_owned(),
                        String::from_utf8_lossy(&err_bytes).into_owned(),
                        true,
                    ));
                }
                thread::sleep(Duration::from_millis(25));
            }
        }
    }
}

fn hash_payload_media_field(path_str: &str) -> Result<Value> {
    let p = Path::new(path_str);
    let filename = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let sha256 = crate::render_cache::content_sha256(p)?;
    Ok(json!({ "filename": filename, "sha256": sha256 }))
}

fn normalize_payload_for_provenance(payload: &Value) -> Result<Value> {
    let mut normalized = payload.clone();
    if let Some(map) = normalized.as_object_mut() {
        for key in ["image", "first_frame", "video"] {
            if let Some(path_str) = map.get(key).and_then(Value::as_str).map(str::to_owned) {
                map.insert(key.to_owned(), hash_payload_media_field(&path_str)?);
            }
        }
        for key in ["pictures", "references"] {
            if let Some(Value::Array(items)) = map.get_mut(key) {
                for entry in items.iter_mut() {
                    if let Some(obj) = entry.as_object_mut()
                        && let Some(path_str) =
                            obj.get("image").and_then(Value::as_str).map(str::to_owned)
                    {
                        obj.insert("image".to_owned(), hash_payload_media_field(&path_str)?);
                    }
                }
            }
        }
    }
    Ok(normalized)
}

#[derive(Serialize)]
struct CanonicalRunnerInput<'a> {
    label: &'a str,
    step: Option<u64>,
    model: crate::render_cache::CanonicalModelRenderSpec<'a>,
    payload: Value,
    references: Vec<crate::render_cache::CanonicalMediaRef>,
    lane: Option<&'a str>,
    extra_model_overrides: &'a BTreeMap<String, String>,
    extra_lora_overrides: &'a [String],
}

pub(crate) fn render_key(
    target: &CheckpointTarget,
    item: &EvalItem,
    cfg: &RunnerConfig,
    payload: &Value,
) -> Result<crate::render_cache::ProvenanceKey> {
    let normalized_payload = normalize_payload_for_provenance(payload)?;
    let mut references = Vec::new();
    for (idx, rel) in item.all_reference_paths().into_iter().enumerate() {
        let resolved = cfg.datasets_dir.join(rel);
        references.push(crate::render_cache::media_ref(
            format!("ref{}", idx + 1),
            &resolved,
        )?);
    }
    if let Some(vid) = item.video_path() {
        let resolved = cfg.datasets_dir.join(vid);
        references.push(crate::render_cache::media_ref("video", &resolved)?);
    }
    let input_key = crate::render_cache::input_key(CanonicalRunnerInput {
        label: &target.label,
        step: target.step,
        model: crate::render_cache::CanonicalModelRenderSpec::from(&target.model),
        payload: normalized_payload,
        references,
        lane: cfg.lane.as_deref(),
        extra_model_overrides: &cfg.extra_model_overrides,
        extra_lora_overrides: &cfg.extra_lora_overrides,
    })?;
    let runtime_key = crate::render_cache::runtime_key((&cfg.machine, &cfg.cozy_bin))?;
    Ok(crate::render_cache::ProvenanceKey {
        input_key,
        runtime_key,
    })
}

/// Verify that `media` matches `output_sha256` when recorded in `meta`.
pub fn verify_cached_output_digest(meta: &Path, media: &Path) -> Result<()> {
    crate::render_cache::verify_output_digest_if_present(meta, media)
}

/// Execute one `(target, item)` pair via `cozy run` (or resume/dry-run).
pub fn run_one(
    target: &CheckpointTarget,
    item: &EvalItem,
    cfg: &RunnerConfig,
) -> Result<RunRecord> {
    validate_target_label(&target.label)?;
    if target.model.modality == ModelModality::Text {
        return Err(EvalError::Config(format!(
            "text/LLM model `{}` is not supported by image/video `cozy-eval run`",
            target.model.name
        )));
    }
    let track = item.track;
    let is_video = target.model.modality == ModelModality::Video;
    let ext = target.model.output_extension();
    let out_dir = cfg.results_dir.join(&target.label).join(track.as_str());
    let out_media = out_dir.join(format!("{}.{ext}", item.id));
    let meta_path = out_dir.join(format!("{}.meta.json", item.id));
    let req_path = out_dir.join(format!("{}.request.json", item.id));
    let seed = item.seed.unwrap_or(cfg.seed);

    let payload = build_request_payload(
        &target.model,
        item,
        &cfg.datasets_dir,
        cfg.seed,
        cfg.megapixels_override,
    )?;
    let resolved_bin = resolve_cozy_bin(&cfg.cozy_bin)?;

    if cfg.dry_run {
        let abs_req_path = std::path::absolute(&req_path)?;
        let fake_export =
            std::env::temp_dir().join(format!("cozy_eval_export_{}_{}", target.label, item.id));
        let mut cmd = build_cozy_command(
            &resolved_bin,
            &target.model,
            &abs_req_path,
            &fake_export,
            cfg.machine.as_deref(),
            cfg.lane.as_deref(),
            &cfg.extra_model_overrides,
            &cfg.extra_lora_overrides,
        );
        if cfg.verify_plan {
            cmd.push("--verify-plan".to_owned());
            cmd.push("--json".to_owned());
        }
        return Ok(RunRecord {
            model: target.label.clone(),
            target: target.model.target.clone(),
            step: target.step,
            track,
            item_id: item.id.clone(),
            status: RunStatus::DryRun,
            exit_code: None,
            elapsed_s: None,
            machine: cfg.machine.clone(),
            lane: cfg.lane.clone(),
            seed,
            output_image: None,
            output_video: None,
            output_size: None,
            cmd,
            request: Some(payload),
            stdout_tail: String::new(),
            stderr_tail: String::new(),
            plan_verification_mismatches: None,
            plan_verification_checked_steps: None,
        });
    }

    let key = render_key(target, item, cfg, &payload)?;
    if !cfg.overwrite && !cfg.verify_plan && out_media.is_file()
        && let Some(mut previous) = crate::render_cache::load::<RunRecord>(&meta_path, &out_media, &key, false)?
        && previous.status == RunStatus::Ok
        && if is_video { is_valid_video_file(&out_media) } else { is_valid_image_file(&out_media) }
    {
        let path = out_media.to_string_lossy().into_owned();
        previous.status = RunStatus::SkippedExisting;
        previous.output_image = (!is_video).then(|| path.clone());
        previous.output_video = is_video.then_some(path);
        return Ok(previous);
    }

    fs::create_dir_all(&out_dir)?;
    fs::write(&req_path, serde_json::to_string_pretty(&payload)? + "\n")?;
    let abs_req_path = req_path
        .canonicalize()
        .unwrap_or(std::path::absolute(&req_path)?);

    let tmp_export = tempfile::Builder::new()
        .prefix(&format!("cozy_eval_{}_", target.label))
        .tempdir()?;
    let mut cmd = build_cozy_command(
        &resolved_bin,
        &target.model,
        &abs_req_path,
        tmp_export.path(),
        cfg.machine.as_deref(),
        cfg.lane.as_deref(),
        &cfg.extra_model_overrides,
        &cfg.extra_lora_overrides,
    );
    if cfg.verify_plan {
        cmd.push("--verify-plan".to_owned());
        cmd.push("--json".to_owned());
    }

    let t0 = Instant::now();
    let (exit_code, stdout, mut stderr, timed_out) =
        run_command_with_timeout(&cmd, &cfg.project_dir, Duration::from_secs(cfg.timeout_secs))?;
    let elapsed_s = (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0;

    let mut status = RunStatus::Ok;
    let mut output_size = None;
    let mut plan_verification_mismatches = None;
    let mut plan_verification_checked_steps = None;
    if timed_out {
        status = RunStatus::Timeout;
    } else if exit_code != Some(0) {
        status = RunStatus::Failed;
    } else {
        if cfg.verify_plan {
            match inspect_plan_verification(&resolved_bin, &cfg.project_dir, &stdout) {
                Ok((mismatches, checked_steps)) => {
                    plan_verification_mismatches = Some(mismatches);
                    plan_verification_checked_steps = Some(checked_steps);
                }
                Err((raw_mismatches, raw_checked_steps, why)) => {
                    plan_verification_mismatches = raw_mismatches;
                    plan_verification_checked_steps = raw_checked_steps;
                    status = RunStatus::Failed;
                    stderr.push_str(&format!("\n{why}\n"));
                }
            }
        }
        if status == RunStatus::Ok {
            if is_video {
                if let Some(exported) = find_exported_video(tmp_export.path()) {
                    fs::copy(&exported, &out_media)?;
                    if !is_valid_video_file(&out_media) {
                        status = RunStatus::NoOutputVideo;
                    } else {
                        output_size = probe_video_file(&out_media, 10)
                            .ok()
                            .flatten()
                            .map(|p| [p.width, p.height]);
                    }
                } else {
                    status = RunStatus::NoOutputVideo;
                }
            } else if let Some(exported) = find_exported_image(tmp_export.path()) {
                let (w, h, rgb) = decode_image_file_rgb(&exported)?;
                write_image_rgb(&out_media, &rgb, w, h)?;
                output_size = Some([w, h]);
            } else {
                status = RunStatus::NoOutputImage;
            }
        }
    }

    let out_str = out_media.to_string_lossy().into_owned();
    let record = RunRecord {
        model: target.label.clone(),
        target: target.model.target.clone(),
        step: target.step,
        track,
        item_id: item.id.clone(),
        status,
        exit_code,
        elapsed_s: Some(elapsed_s),
        machine: cfg.machine.clone(),
        lane: cfg.lane.clone(),
        seed,
        output_image: (status == RunStatus::Ok && !is_video).then(|| out_str.clone()),
        output_video: (status == RunStatus::Ok && is_video).then_some(out_str),
        output_size,
        cmd,
        request: Some(payload),
        stdout_tail: tail_string(&stdout, 2000),
        stderr_tail: tail_string(&stderr, 2000),
        plan_verification_mismatches,
        plan_verification_checked_steps,
    };
    crate::render_cache::save(&meta_path, &out_media, &key, &record, status == RunStatus::Ok)?;
    Ok(record)
}

/// Run a list of targets across filtered benchmark items and persist `<results_dir>/run_log.json`.
pub fn run_suite(
    targets: &[CheckpointTarget],
    items: &[&EvalItem],
    cfg: &RunnerConfig,
) -> Result<RunLog> {
    for target in targets {
        validate_target_label(&target.label)?;
    }
    ensure_isolated_project(&cfg.project_dir, &cfg.cozy_bin, cfg.dry_run)?;

    let mut records = Vec::with_capacity(targets.len() * items.len());
    let mut tracks_set = std::collections::BTreeSet::new();

    for target in targets {
        for item in items {
            if !target.model.supports_item(item) {
                continue;
            }
            tracks_set.insert(item.track);
            let rec = run_one(target, item, cfg)?;
            records.push(rec);
        }
    }

    let ok = records.iter().filter(|r| r.status == RunStatus::Ok).count();
    let skipped_existing = records
        .iter()
        .filter(|r| r.status == RunStatus::SkippedExisting)
        .count();
    let failed = records
        .iter()
        .filter(|r| {
            !matches!(
                r.status,
                RunStatus::Ok | RunStatus::SkippedExisting | RunStatus::DryRun
            )
        })
        .count();

    let log = RunLog {
        timestamp_utc: Timestamp::now().to_string(),
        machine: cfg.machine.clone(),
        lane: cfg.lane.clone(),
        seed: cfg.seed,
        models: targets.iter().map(|t| t.label.clone()).collect(),
        tracks: tracks_set.into_iter().collect(),
        total: records.len(),
        ok,
        skipped_existing,
        failed,
        records,
    };

    if !cfg.dry_run {
        fs::create_dir_all(&cfg.results_dir)?;
        let log_path = cfg.results_dir.join("run_log.json");
        fs::write(&log_path, serde_json::to_string_pretty(&log)? + "\n")?;
    }

    Ok(log)
}

/// Validate `--verify-plan` telemetry from `cozy run show <id> --full --json`.
/// Requires both `plan_verification_mismatches` and `plan_verification_checked_steps`,
/// enforcing `plan_verification_checked_steps >= 1` and `plan_verification_mismatches == 0`.
pub(crate) fn validate_plan_verification_measurements(show: &Value, run_id: &str) -> std::result::Result<(u64, u64), String> {
    let mismatches = show.pointer("/measurements/plan_verification_mismatches").and_then(Value::as_u64)
        .ok_or_else(|| format!("--verify-plan requested for run {run_id}, but run measurements omitted plan_verification_mismatches"))?;
    let checked_steps = show.pointer("/measurements/plan_verification_checked_steps").and_then(Value::as_u64)
        .ok_or_else(|| format!("--verify-plan requested for run {run_id}, but run measurements omitted plan_verification_checked_steps"))?;
    if checked_steps == 0 {
        return Err(format!("--verify-plan failed for run {run_id}: plan_verification_checked_steps=0 (no steps verified; plan_verification_mismatches={mismatches})"));
    }
    if mismatches > 0 {
        return Err(format!("--verify-plan failed for run {run_id}: plan_verification_mismatches={mismatches} (plan_verification_checked_steps={checked_steps})"));
    }
    Ok((mismatches, checked_steps))
}

fn inspect_plan_verification(cozy_bin: &str, project_dir: &Path, stdout: &str) -> std::result::Result<(u64, u64), (Option<u64>, Option<u64>, String)> {
    let run_id = stdout.lines().rev().find_map(|line| {
        let ev: Value = serde_json::from_str(line).ok()?;
        (ev.get("type").and_then(Value::as_str) == Some("run.completed"))
            .then(|| ev.pointer("/run/id").and_then(Value::as_str).map(str::to_owned)).flatten()
    }).ok_or_else(|| (None, None, "--verify-plan failed: cozy run --json did not emit run.completed with run.id".to_owned()))?;
    let out = Command::new(cozy_bin).current_dir(project_dir).args(["run", "show", &run_id, "--full", "--json"]).output()
        .map_err(|e| (None, None, format!("--verify-plan failed: failed to run `cozy run show {run_id}`: {e}")))?;
    if !out.status.success() {
        return Err((None, None, format!("--verify-plan failed: `cozy run show {run_id}` exited {:?}", out.status.code())));
    }
    let show: Value = serde_json::from_slice(&out.stdout)
        .map_err(|e| (None, None, format!("--verify-plan failed: invalid JSON from `cozy run show {run_id}`: {e}")))?;
    let raw_mismatches = show.pointer("/measurements/plan_verification_mismatches").and_then(Value::as_u64);
    let raw_checked = show.pointer("/measurements/plan_verification_checked_steps").and_then(Value::as_u64);
    validate_plan_verification_measurements(&show, &run_id).map_err(|why| (raw_mismatches, raw_checked, why))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_plan_verification_measurements_enforces_checked_steps_and_zero_mismatches() {
        let ok = json!({ "measurements": { "plan_verification_mismatches": 0, "plan_verification_checked_steps": 4 } });
        assert_eq!(validate_plan_verification_measurements(&ok, "run-ok").expect("positive control"), (0, 4));
        let zero = json!({ "measurements": { "plan_verification_mismatches": 0, "plan_verification_checked_steps": 0 } });
        assert!(validate_plan_verification_measurements(&zero, "run-zero").unwrap_err().contains("plan_verification_checked_steps=0"));
        let missing_checked = json!({ "measurements": { "plan_verification_mismatches": 0 } });
        assert!(validate_plan_verification_measurements(&missing_checked, "run-mc").unwrap_err().contains("plan_verification_checked_steps"));
        let missing_mm = json!({ "measurements": { "plan_verification_checked_steps": 4 } });
        assert!(validate_plan_verification_measurements(&missing_mm, "run-mm0").unwrap_err().contains("plan_verification_mismatches"));
        let nonzero = json!({ "measurements": { "plan_verification_mismatches": 1, "plan_verification_checked_steps": 4 } });
        assert!(validate_plan_verification_measurements(&nonzero, "run-mm1").unwrap_err().contains("plan_verification_mismatches=1"));
    }
}
