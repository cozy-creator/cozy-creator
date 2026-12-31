//! Benchmark runners:
//! - [`CozyRunner`]: executes real `cozy run` jobs with `COZY_HOME` unset on disposable scratch
//!   projects, parses `cozy run show <id> --full --json` for [`KernelTelemetry`], and records
//!   cold + N warm latencies.
//! - [`PromptRewriter`]: has Calcifer rewrite a box's prompt (`"qwen4"` or `"native"`, the Official PE), measuring
//!   rewrite latency.
//! - [`FalRunner`]: calls `https://fal.run/{endpoint}` using `FAL_API_KEY` from the environment
//!   or an explicit `--fal-key-file` (never printed or logged), handling HTTP 410 cleanly.
//! - [`PodManager`] & [`RentedPod`]: safe GPU rental lifecycle via `cozy machine rent --json`
//!   availability probe, pre-rent announcement, graceful `"unavailable"` handling, background
//!   `cozy machine keepalive` thread, and guaranteed RAII `Drop` teardown (`cozy machine end <pod> -y`).
//! - [`ComfyRunner`]: probes ComfyUI git SHA + `custom_nodes` + `comfy_kitchen` + `torch` via
//!   `cozy machine ssh` FIRST, skips execution on cache hit, and tries its low-memory settings
//!   under a memory limit and where a 12–16 GiB GPU runs out.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use base64::Engine as _;
use jiff::Timestamp;
use serde_json::{Map, Value, json};
use strassen_media::decode_image_file_rgb;

use super::cache::{BenchCache, cozy_kernel_cache_key, fal_cache_key};
use super::words;
use super::schema::{
    CacheRecord, KernelTelemetry, ModelBenchSpec, PromptCase, compare_semver_versions,
    find_kernel_setting, gpu_profile, normalize_gpu_id, normalize_kernel_setting_id,
};
use crate::calcifer::{CalciferProject, discover_calcifer_holder, run_async};
use crate::runner::{
    find_exported_image, find_exported_video,
};
use crate::{EvalError, Result};

/// Default consecutive failure cutoff for abort-early guards (`0` disables abort-early).
pub const DEFAULT_MAX_CONSECUTIVE_FAILURES: usize = 2;

/// Abort-early consecutive failure guard (`ev-025` Owner Standing Rule).
///
/// Tracks consecutive failed cells in `CozyRunner`, `ComfyRunner`, and `FalRunner` loops and
/// aborts immediately once `consecutive_failures >= max_consecutive_failures` (when `max > 0`),
/// preventing runaway GPU spend through a broken matrix.
#[derive(Debug, Clone)]
pub struct ConsecutiveFailureGuard {
    runner_label: String,
    max_consecutive: usize,
    consecutive: usize,
    total_failures: usize,
}

impl ConsecutiveFailureGuard {
    pub fn new(max_consecutive: usize, runner_label: impl Into<String>) -> Self {
        Self {
            runner_label: runner_label.into(),
            max_consecutive,
            consecutive: 0,
            total_failures: 0,
        }
    }

    /// Reset the consecutive failure counter after a passing / cached / skipped-permanently cell.
    pub fn record_success(&mut self) {
        self.consecutive = 0;
    }

    /// Record a failed cell and abort immediately if `max_consecutive > 0` and
    /// `consecutive >= max_consecutive`.
    pub fn record_failure(&mut self, cell_label: &str, reason: &str) -> Result<()> {
        self.consecutive += 1;
        self.total_failures += 1;
        if self.max_consecutive > 0 && self.consecutive >= self.max_consecutive {
            return Err(EvalError::Runner(format!(
                "aborting `{}` after {} consecutive failure(s) (limit: `--max-consecutive-failures {}`); last failure on `{cell_label}`: {reason}",
                self.runner_label, self.consecutive, self.max_consecutive
            )));
        }
        Ok(())
    }

    /// Current consecutive failure streak.
    pub fn consecutive_failures(&self) -> usize {
        self.consecutive
    }

    /// Total failures observed across this guard's lifetime.
    pub fn total_failures(&self) -> usize {
        self.total_failures
    }
}

/// Returns `true` if `err` represents a fatal preflight error (e.g. non-idle GPU before ComfyUI,
/// missing reference assets, or protected project path) that must abort immediately regardless of
/// `--max-consecutive-failures`.
pub fn is_fatal_preflight_error(err: &EvalError) -> bool {
    match err {
        EvalError::Manifest(_) | EvalError::ProtectedProjectPath(_) => true,
        EvalError::Runner(msg) | EvalError::Config(msg) => {
            msg.contains("FATAL PREFLIGHT")
                || msg.contains("reference image missing on disk")
                || msg.contains("reference file missing on disk")
                || msg.contains("requires reference images")
        }
        _ => false,
    }
}

/// Build a `cozy` CLI `Command` with `COZY_HOME` strictly unset so user/dev state is never mixed.
fn cozy_cmd(cozy_bin: &Path) -> Command {
    let mut cmd = Command::new(cozy_bin);
    cmd.env_remove("COZY_HOME");
    cmd
}

/// Guard against ever mutating user or owner Cozy projects (`~/cozy_v2/projects/*`, Documents, Desktop).
fn assert_scratch_project_path(project_dir: &Path) -> Result<()> {
    let s = project_dir.to_string_lossy().to_ascii_lowercase();
    for bad in ["documents", "desktop", "/cozy_v2/projects", "\\cozy_v2\\projects"] {
        if s.contains(bad) {
            return Err(EvalError::ProtectedProjectPath(format!(
                "{} matches protected substring `{bad}`; benchmarks must use disposable temp dirs",
                project_dir.display()
            )));
        }
    }
    Ok(())
}

/// Initialize an isolated unencrypted scratch Cozy project with `COZY_HOME` unset.
fn init_scratch_project(cozy_bin: &Path, project_dir: &Path) -> Result<()> {
    assert_scratch_project_path(project_dir)?;
    if project_dir.join("project.db").exists() || project_dir.join(".cozy").exists() {
        return Ok(());
    }
    fs::create_dir_all(project_dir)?;
    let out = cozy_cmd(cozy_bin)
        .args(["new", "--unencrypted", "--no-open", "-y"])
        .arg(project_dir)
        .output()
        .map_err(|e| {
            EvalError::Runner(format!(
                "failed to initialize scratch project with `{}`: {e}",
                cozy_bin.display()
            ))
        })?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(EvalError::Runner(format!(
            "`cozy new` failed for scratch project {}: {}",
            project_dir.display(),
            stderr.trim()
        )));
    }
    Ok(())
}

/// Compute the median of a non-empty slice of finite seconds.
fn median_f64(values: &[f64]) -> Option<f64> {
    let mut v: Vec<f64> = values.iter().copied().filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return None;
    }
    v.sort_by(f64::total_cmp);
    let mid = v.len() / 2;
    if v.len().is_multiple_of(2) {
        Some((v[mid - 1] + v[mid]) / 2.0)
    } else {
        Some(v[mid])
    }
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

// ---------------------------------------------------------------------------
// PromptRewriter (Calcifer's own rewriter, in a scratch project)
// ---------------------------------------------------------------------------

/// Result of a Calcifer prompt rewrite call.
#[derive(Debug, Clone)]
pub struct RewriteOutcome {
    pub rewritten_prompt: String,
    pub rewrite_s: f64,
}

/// Rewrites prompts with Calcifer's own rewriter, in boxes of a disposable project.
#[derive(Debug, Clone)]
pub struct PromptRewriter {
    project: CalciferProject,
    _scratch_dir: Arc<tempfile::TempDir>,
}

impl PromptRewriter {
    /// Connect to a running Calcifer instance (explicit `base_url` or auto-discovered from lockfile)
    /// and open an isolated disposable scratch project (never touching user projects).
    pub fn connect(
        base_url: Option<String>,
        bearer_token: Option<String>,
        timeout_secs: u64,
    ) -> Result<Self> {
        let (resolved_url, resolved_token) = match base_url {
            Some(url) => (url.trim_end_matches('/').to_owned(), bearer_token),
            None => {
                if let Ok(env_url) = std::env::var("CALCIFER_URL")
                    && !env_url.trim().is_empty()
                {
                    (
                        env_url.trim().trim_end_matches('/').to_owned(),
                        bearer_token.or_else(|| std::env::var("CALCIFER_TOKEN").ok()),
                    )
                } else if let Some(holder) = discover_calcifer_holder() {
                    (
                        format!("http://{}", holder.address),
                        bearer_token.or(Some(holder.token)),
                    )
                } else {
                    return Err(EvalError::Runner(
                        "no running Calcifer instance found for prompt rewriting (start Calcifer or set CALCIFER_URL)"
                            .into(),
                    ));
                }
            }
        };

        let scratch_dir = tempfile::Builder::new()
            .prefix("cozy_bench_rewrite_")
            .tempdir()?;
        let scratch_path = scratch_dir.path().to_path_buf();
        assert_scratch_project_path(&scratch_path)?;

        Ok(Self {
            project: CalciferProject::open(&resolved_url, resolved_token.as_deref(), scratch_path, Duration::from_secs(timeout_secs.max(30)))?,
            _scratch_dir: Arc::new(scratch_dir),
        })
    }

    /// Rewrite `case`'s prompt for `model` using `rewriter_mode` (`"qwen4"` or `"native"` for Official PE) on `machine`, measuring
    /// `rewrite_s`. The rewriter sees each picture the prompt mentions, and numbers them as Calcifer does: the one it edits first, then
    /// as they're mentioned. A case that lists them in another order is refused, as the run attaches them in the case's.
    pub fn rewrite(&self, model: &ModelBenchSpec, case: &PromptCase, rewriter_mode: &str, machine: Option<&str>, cache: &BenchCache) -> Result<RewriteOutcome> {
        let target = model.cozy_target_for_case(case);
        let prompt = case.cozy_prompt.as_deref().unwrap_or(&case.prompt);
        let mut mentioned: Vec<(bool, usize, usize)> = (1..=case.ref_paths.len())
            .filter_map(|nth| {
                let edited = prompt.find(&format!("<edit:ref{nth}>"));
                let at = edited.or_else(|| prompt.find(&format!("<ref{nth}>")))?;
                Some((edited.is_none(), at, nth))
            })
            .collect();
        mentioned.sort_unstable();
        if mentioned.iter().map(|(_, _, nth)| *nth).ne(1..=mentioned.len()) {
            return Err(EvalError::Manifest(format!("case `{}` lists its pictures in another order than its prompt mentions them", case.id)));
        }
        for (path, nth) in case.ref_paths.iter().zip(1..=mentioned.len()) {
            self.project.stage_picture(&format!("ref{nth}"), &cache.blob_abs_path(path))?;
        }
        let mut fields = Map::from_iter([(primary_prompt_field_for_target(target).to_owned(), json!(prompt))]);
        if let Some(aspect_ratio) = &case.aspect_ratio
            && lookup_builtin_callable(target).is_none_or(|callable| callable.field("aspect_ratio").is_some())
        {
            fields.insert("aspect_ratio".to_owned(), json!(aspect_ratio));
        }
        let rewrite = self.project.rewrite_in_box("rewrite", target, fields, rewriter_mode, machine);
        let deleted = self.project.delete("rewrite");
        let rewrite = rewrite?;
        deleted?;
        Ok(RewriteOutcome { rewritten_prompt: rewrite.prompt, rewrite_s: round3(rewrite.latency.as_secs_f64()) })
    }
}

// ---------------------------------------------------------------------------
// CozyRunner (disposable project, env_remove("COZY_HOME"), kernel telemetry)
// ---------------------------------------------------------------------------

/// Configuration for [`CozyRunner`].
#[derive(Debug, Clone)]
pub struct CozyRunnerConfig {
    pub cozy_bin: PathBuf,
    pub cozy_version: String,
    pub worker_sha: Option<String>,
    pub machine: Option<String>,
    pub gpu_sku: Option<String>,
    /// What [`gpu_memory_limit`] says of `machine`.
    pub gpu_memory_limit: Option<u64>,
    pub lane: Option<String>,
    /// Optional explicit kernel setting ID (e.g. `"cudnn"`, `"flash-attention"`, `"int8-mma"`, `"int8-fp8-wgmma"`).
    /// Passed strictly via `cozy run --attention-kernel <kernel>` — zero env vars.
    pub kernel_setting: Option<String>,
    pub warm_runs: usize,
    pub refresh: bool,
    pub dry_run: bool,
}

impl Default for CozyRunnerConfig {
    fn default() -> Self {
        Self {
            cozy_bin: PathBuf::from("cozy"),
            cozy_version: "current".to_owned(),
            worker_sha: None,
            machine: None,
            gpu_sku: None,
            gpu_memory_limit: None,
            lane: None,
            kernel_setting: None,
            warm_runs: 1,
            refresh: false,
            dry_run: false,
        }
    }
}

/// Runs real `cozy run` jobs inside isolated `tempfile::tempdir()` projects with `COZY_HOME`
/// explicitly removed, extracting [`KernelTelemetry`] via `cozy run show <id> --full --json`.
#[derive(Debug, Clone)]
pub struct CozyRunner {
    cfg: CozyRunnerConfig,
}

impl CozyRunner {
    pub fn new(cfg: CozyRunnerConfig) -> Self {
        Self { cfg }
    }

    /// Execute (or return cached) a Cozy benchmark run for `(model, case, arm)`.
    ///
    /// Supported arms: `"raw"`, `"official"`, `"qwen4"`.
    pub fn run_case(
        &self,
        cache: &BenchCache,
        model: &ModelBenchSpec,
        case: &PromptCase,
        arm: &str,
        rewriter: Option<&PromptRewriter>,
    ) -> Result<CacheRecord> {
        let base_prompt = case.cozy_prompt.as_deref().unwrap_or(&case.prompt);
        if case.requires_references() && case.ref_paths.is_empty() {
            return Err(EvalError::Manifest(format!(
                "FATAL PREFLIGHT: case `{}` (category `{}`) requires reference images, but `ref_paths` is empty — pass `--dataset <org/name[@rev]>` or `--suite <path>` so references are never silently dropped",
                case.id, case.category
            )));
        }
        for p in &case.ref_paths {
            let abs = cache.blob_abs_path(p);
            if !abs.exists() {
                return Err(EvalError::Manifest(format!(
                    "FATAL PREFLIGHT: case `{}` reference image missing on disk: `{}`",
                    case.id,
                    abs.display()
                )));
            }
        }
        let ref_sha256s: Vec<String> = case
            .ref_paths
            .iter()
            .map(|p| BenchCache::file_sha256(&cache.blob_abs_path(p)))
            .collect();

        let mut prompt_sent = base_prompt.to_owned();
        let mut rewrite_s: Option<f64> = None;
        let mode = match arm {
            "qwen4" => Some("qwen4"),
            "official" => Some("native"),
            _ => None,
        };
        // No rewrite fails the arm: a raw prompt is never scored as this one.
        if let Some(mode) = mode.filter(|_| !self.cfg.dry_run) {
            let rewriter = rewriter.ok_or_else(|| EvalError::Runner(format!("arm `{arm}` needs Calcifer to rewrite its prompt")))?;
            let out = rewriter.rewrite(model, case, mode, self.cfg.machine.as_deref(), cache)?;
            prompt_sent = out.rewritten_prompt;
            rewrite_s = Some(out.rewrite_s);
        }

        let gpu_norm = self.cfg.gpu_sku.as_deref().map(normalize_gpu_id);
        let requested_lane = self
            .cfg
            .lane
            .clone()
            .or_else(|| model.resolved_cozy_lane(gpu_norm.as_deref()));
        let fp8_arch_fallback = self.cfg.lane.is_none()
            && model
                .target_lane
                .as_deref()
                .is_some_and(|l| l.eq_ignore_ascii_case("fp8"))
            && requested_lane.as_deref() == Some("bf16");
        let kernel_setting_norm = self
            .cfg
            .kernel_setting
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(normalize_kernel_setting_id);
        let kernel_spec = kernel_setting_norm
            .as_deref()
            .and_then(find_kernel_setting);

        let cache_key = cozy_kernel_cache_key(
            &self.cfg.cozy_version,
            self.cfg.worker_sha.as_deref(),
            &model.id,
            &case.id,
            arm,
            gpu_norm.as_deref(),
            requested_lane.as_deref(),
            None,
            kernel_setting_norm.as_deref(),
            &prompt_sent,
            &ref_sha256s,
            Some(case.seed),
            model.default_steps,
            case.width,
            case.height,
        )?;

        let roles = if kernel_setting_norm.is_some() && !case.media_kind.eq_ignore_ascii_case("video") {
            case.edit_roles()
        } else {
            Vec::new()
        };
        let cache_key = super::cache::with_edit_roles(cache_key, &roles)?;
        let cache_key = super::cache::with_gpu_memory_limit(cache_key, self.cfg.gpu_memory_limit)?;
        let expected_steps = model.default_steps;
        let fits = |hit: &CacheRecord| {
            hit.status == "ok"
                && words::of(hit).is_some()
                && words::all_new(hit)
                && (roles.is_empty() || hit.metadata.get("edit_roles") == Some(&json!(roles)))
                // Require cached records for models with a declared step schedule to carry a
                // matching observed receipt step count rather than trusting requested steps (#5077).
                && cached_metadata_matches_expected_steps(&hit.metadata, expected_steps)
        };
        if !self.cfg.refresh
            && let Some(hit) = cache.find_cozy(&cache_key, fits)?
        {
            return Ok(hit);
        }

        let now = Timestamp::now().to_string();
        if self.cfg.dry_run {
            let mut metadata = BTreeMap::new();
            if !roles.is_empty() {
                metadata.insert("edit_roles".into(), json!(roles));
            }
            if let Some(ref lane) = requested_lane {
                metadata.insert("requested_lane".to_owned(), Value::String(lane.clone()));
            }
            if fp8_arch_fallback {
                metadata.insert("precision_fallback".to_owned(), Value::Bool(true));
                metadata.insert(
                    "precision_fallback_reason".to_owned(),
                    Value::String("gpu does not support fp8; fell back to bf16".to_owned()),
                );
            }
            return Ok(CacheRecord {
                arm: arm.to_owned(),
                cache_key,
                case_id: case.id.clone(),
                cold_s: None,
                comfy_fingerprint: BTreeMap::new(),
                cozy_version: Some(self.cfg.cozy_version.clone()),
                created_at: now,
                error: None,
                execution_s: None,
                fal_endpoint: None,
                gpu_sku: gpu_norm,
                gpu_memory_limit: self.cfg.gpu_memory_limit,
                height: case.height,
                kernel_setting: kernel_setting_norm,
                lane: requested_lane,
                media_kind: case.media_kind.clone(),
                metadata,
                model: model.id.clone(),
                notes: "dry-run".to_owned(),
                output_blob: None,
                output_sha256: None,
                precision: None,
                prompt_original: case.prompt.clone(),
                prompt_sent,
                ref_paths: case.ref_paths.clone(),
                ref_sha256s,
                rewrite_s,
                run_id: None,
                seed: Some(case.seed),
                source: "dry_run".to_owned(),
                status: "dry_run".to_owned(),
                steps: model.default_steps,
                telemetry: KernelTelemetry::default(),
                track: "cozy".to_owned(),
                wall_s: None,
                warm_median_s: None,
                warm_times_s: Vec::new(),
                width: case.width,
                worker_sha: self.cfg.worker_sha.clone(),
            });
        }

        let scratch_proj = tempfile::Builder::new()
            .prefix("cozy_bench_proj_")
            .tempdir()?;
        init_scratch_project(&self.cfg.cozy_bin, scratch_proj.path())?;

        // Build request payload JSON and matching `--file NAME=PATH` attachments.
        let file_args = build_cozy_bench_file_args(model, case, &prompt_sent, cache);
        let req_path = scratch_proj.path().join("request.json");

        let total_iters = 1 + self.cfg.warm_runs;
        let mut cold_s: Option<f64> = None;
        let mut warm_times_s: Vec<f64> = Vec::new();
        let mut warm_exec_times_s: Vec<f64> = Vec::new();
        let mut pictures: Vec<Value> = Vec::new();
        let mut kept_run_id: Option<String> = None;
        let mut kept_show: Option<Value> = None;
        let mut output_blob: Option<String> = None;
        let mut output_sha: Option<String> = None;
        let mut width = case.width;
        let mut height = case.height;
        let mut last_telemetry = KernelTelemetry::default();
        let mut last_exec_s: Option<f64> = None;
        let mut last_worker_sha = self.cfg.worker_sha.clone();
        let mut last_precision: Option<String> = None;
        let mut last_lane: Option<String> = requested_lane.clone();
        let mut active_cli_lane: Option<String> = requested_lane.clone();
        let mut fallback_reason: Option<String> = fp8_arch_fallback
            .then(|| "gpu does not support fp8; fell back to bf16".to_owned());
        let mut last_steps: Option<u32> = None;
        let mut observed_steps: Option<u32> = None;
        let mut last_err: Option<String> = None;

        let cli_attention_pin: Option<String> = kernel_setting_norm.as_ref().map(|ks| {
            kernel_spec
                .and_then(|s| s.cli_pin_arg())
                .unwrap_or_else(|| ks.clone())
        });

        for iter in 0..total_iters {
            let export_dir = scratch_proj.path().join(format!("export_{iter}"));
            fs::create_dir_all(&export_dir)?;
            // Each run computes everything: the same request again is answered from the machine's memory, and the same words' encoding is too.
            // ComfyUI's runs have the same words and seeds.
            let (words, seed) = (words::of_run(&prompt_sent, iter), case.seed + iter as u64);
            let mut payload = build_cozy_bench_payload(model, case, &words);
            if let Some(field) = payload.get_mut("seed") {
                *field = json!(seed);
            }
            fs::write(&req_path, serde_json::to_string_pretty(&payload)?)?;

            let run_once = |lane_opt: Option<&str>| -> Result<(std::process::Output, f64)> {
                let mut cmd = cozy_cmd(&self.cfg.cozy_bin);
                cmd.current_dir(scratch_proj.path())
                    .arg("run")
                    .arg(model.cozy_target_for_case(case))
                    .arg("--json")
                    .arg("--input")
                    .arg(&req_path)
                    .arg("--no-enhance")
                    .arg("-o")
                    .arg(&export_dir)
                    .arg("-y");
                for file_arg in &file_args {
                    cmd.arg("--file").arg(file_arg);
                }
                if let Some(ref m) = self.cfg.machine {
                    cmd.arg("--on").arg(m);
                }
                if let Some(lane) = lane_opt {
                    cmd.arg("--lane").arg(lane);
                }
                if let Some(ref pin) = cli_attention_pin {
                    cmd.arg("--attention-kernel").arg(pin);
                }
                let t0 = Instant::now();
                let output = cmd.output().map_err(|e| {
                    EvalError::Runner(format!(
                        "failed to spawn `{}`: {e}",
                        self.cfg.cozy_bin.display()
                    ))
                })?;
                Ok((output, round3(t0.elapsed().as_secs_f64())))
            };

            let (mut output, mut elapsed) = run_once(active_cli_lane.as_deref())?;
            let mut stdout = String::from_utf8_lossy(&output.stdout).into_owned();
            let mut stderr = String::from_utf8_lossy(&output.stderr).into_owned();
            let mut combined_diag = combine_run_diagnostics(&stdout, &stderr);

            // If a matched-precision `--lane` (e.g. `fp8` for FLUX.2) is unavailable on the
            // checkpoint, fall back once to the checkpoint's default lane and record it loudly.
            if !output.status.success()
                && iter == 0
                && let Some(req_lane) = active_cli_lane.clone()
                && is_unavailable_lane_error(&combined_diag)
            {
                let reason = format!(
                    "requested lane `{req_lane}` unavailable ({}); fell back to default lane",
                    tail_chars(&combined_diag, 220)
                );
                eprintln!("[cozy] {}/{}: {reason}", model.id, case.id);
                fallback_reason = Some(reason);
                active_cli_lane = None;
                last_lane = None;
                let (retry_out, retry_elapsed) = run_once(None)?;
                output = retry_out;
                elapsed = retry_elapsed;
                stdout = String::from_utf8_lossy(&output.stdout).into_owned();
                stderr = String::from_utf8_lossy(&output.stderr).into_owned();
                combined_diag = combine_run_diagnostics(&stdout, &stderr);
            }
            if !output.status.success() {
                last_err = Some(format!(
                    "cozy run exited {:?}: {}",
                    output.status.code(),
                    tail_chars(&combined_diag, 600)
                ));
                break;
            }

            if iter == 0 {
                cold_s = Some(elapsed);
            } else {
                warm_times_s.push(elapsed);
            }

            observed_steps = None;
            let mut last_show_val: Option<Value> = None;
            if let Some(run_id) = completion_id(&stdout).or_else(|| extract_run_id(&stderr)) {
                kept_run_id.get_or_insert_with(|| run_id.clone());
                let shown = self.fetch_run_show_in(&run_id, Some(scratch_proj.path()));
                if let Err(err) = &shown {
                    last_err = Some(format!("nobody can tell whether {} was rendered anew: {err}", model.id));
                    break;
                }
                if let Ok(show_val) = shown {
                    observed_steps = receipt_steps(&show_val);
                    if let Err(err) = verify_fresh_completed_receipt(&model.id, &run_id, &show_val)
                    {
                        last_err = Some(err);
                        break;
                    }
                    if observed_steps.is_some() {
                        last_steps = observed_steps;
                    }
                    last_telemetry = KernelTelemetry::extract_from_run_show(&show_val);
                    // ComfyUI is timed on the machine. The whole time here also has the way there and the result's way back.
                    let on_machine = show_val["settled_at_ms"].as_f64().zip(show_val["started_at_ms"].as_f64()).map(|(end, start)| round3((end - start) / 1000.0));
                    pictures.push(json!({
                        "prompt": words, "seed": seed, "e2e_s": elapsed, "on_machine_s": on_machine,
                        "text_encoded_s": last_telemetry.stages_ms.get("encoding prompt").map(|ms| round3(ms / 1000.0)),
                    }));
                    if let Some(ms) = show_val
                        .get("execution_ms")
                        .and_then(Value::as_f64)
                        .or_else(|| {
                            show_val
                                .get("execution")
                                .and_then(|e| e.get("duration_ms"))
                                .and_then(Value::as_f64)
                        })
                    {
                        let exec_s = round3(ms / 1000.0);
                        last_exec_s = Some(exec_s);
                        if iter > 0 {
                            warm_exec_times_s.push(exec_s);
                        }
                    }
                    if let Some(sha) = show_val.pointer("/measurements/software/engine_commit")
                        .or_else(|| show_val.pointer("/software/engine")).and_then(Value::as_str)
                        .or_else(|| show_val.get("worker").and_then(Value::as_str))
                    {
                        last_worker_sha = Some(sha.to_owned());
                    }
                    if let Some(prec) = show_val
                        .get("worker_metadata")
                        .and_then(|m| m.get("precision"))
                        .and_then(Value::as_str)
                        .or_else(|| {
                            show_val
                                .get("metadata")
                                .and_then(|m| m.get("precision"))
                                .and_then(Value::as_str)
                        })
                        .or_else(|| show_val.get("precision").and_then(Value::as_str))
                    {
                        last_precision = Some(prec.to_owned());
                    }
                    if let Some(models_arr) = show_val.pointer("/measurements/models")
                        .or_else(|| show_val.get("models")).and_then(Value::as_array)
                        && let Some(primary) = models_arr
                            .iter()
                            .find(|m| m.get("slot").and_then(Value::as_str) == Some("model"))
                            .or_else(|| models_arr.first())
                    {
                        if let Some(l) = primary.get("lane").and_then(Value::as_str)
                            && !l.is_empty()
                        {
                            last_lane = Some(l.to_owned());
                        }
                        if last_precision.is_none()
                            && let Some(p) = primary.get("precision").and_then(Value::as_str)
                            && !p.is_empty()
                        {
                            last_precision = Some(p.to_owned());
                        }
                    }
                    if iter == 0 {
                        kept_show = Some(show_val.clone());
                    }
                    last_show_val = Some(show_val);
                }
            } else {
                last_err = Some(format!("nobody can tell whether {} was rendered anew: the run gave no id", model.id));
                break;
            }
            if let Err(err) = verify_observed_steps(&model.id, expected_steps, observed_steps) {
                last_err = Some(err);
                break;
            }

            // Kept is what the first run made, the one with the case's own seed.
            let is_text = model.media_kind.eq_ignore_ascii_case("text")
                || case.media_kind.eq_ignore_ascii_case("text");
            if is_text {
                if let Some(text) = extract_text_output(last_show_val.as_ref(), &export_dir) {
                    if iter == 0 {
                        let (sha, rel) = cache.put_blob_bytes(text.as_bytes(), "txt")?;
                        output_sha = Some(sha);
                        output_blob = Some(rel);
                    }
                } else {
                    last_err = Some(format!(
                        "text/LLM run for `{}/{}` produced no text output in receipt or export dir",
                        model.id, case.id
                    ));
                    break;
                }
            } else if iter == 0 {
                let exported = if case.media_kind.eq_ignore_ascii_case("video") {
                    find_exported_video(&export_dir)
                } else {
                    find_exported_image(&export_dir)
                };
                if let Some(media_path) = exported {
                    if !case.media_kind.eq_ignore_ascii_case("video")
                        && let Ok((w, h, _)) = decode_image_file_rgb(&media_path)
                    {
                        (width, height) = (Some(w), Some(h));
                    }
                    let (sha, rel) = cache.put_blob_file(&media_path)?;
                    output_sha = Some(sha);
                    output_blob = Some(rel);
                }
            }
        }

        let warm_median_s = median_f64(&warm_times_s).map(round3);
        let execution_median_s = median_f64(&warm_exec_times_s)
            .map(round3)
            .or(last_exec_s);
        let wall_s = warm_median_s.or(cold_s);
        let status = if last_err.is_some() {
            "failed".to_owned()
        } else {
            "ok".to_owned()
        };
        let mut metadata = BTreeMap::from([(words::PICTURES.to_owned(), Value::Array(pictures))]);
        if !roles.is_empty() {
            metadata.insert("edit_roles".into(), json!(roles));
        }
        if let Some(steps) = observed_steps {
            metadata.insert("observed_steps".into(), json!(steps));
        }
        if let Some(ref req_lane) = requested_lane {
            metadata.insert("requested_lane".to_owned(), Value::String(req_lane.clone()));
        }
        if let Some(ref eff_lane) = last_lane {
            metadata.insert("effective_lane".to_owned(), Value::String(eff_lane.clone()));
        }
        let mut notes = String::new();
        if let Some(ref reason) = fallback_reason {
            metadata.insert("precision_fallback".to_owned(), Value::Bool(true));
            metadata.insert(
                "precision_fallback_reason".to_owned(),
                Value::String(reason.clone()),
            );
            notes = format!("Precision fallback: {reason}");
        }

        let final_cache_key = if last_lane != requested_lane {
            let effective = cozy_kernel_cache_key(
                &self.cfg.cozy_version,
                last_worker_sha.as_deref(),
                &model.id,
                &case.id,
                arm,
                gpu_norm.as_deref(),
                last_lane.as_deref(),
                last_precision.as_deref(),
                kernel_setting_norm.as_deref(),
                &prompt_sent,
                &ref_sha256s,
                Some(case.seed),
                last_steps,
                width,
                height,
            )?;
            super::cache::with_gpu_memory_limit(super::cache::with_edit_roles(effective, &roles)?, self.cfg.gpu_memory_limit)?
        } else {
            cache_key.clone()
        };

        let read = kept_show.map(|show| words::keep(&mut metadata, model.cozy_target_for_case(case), &prompt_sent, &show));
        let final_cache_key = match read.filter(|read| *read != prompt_sent) {
            Some(read) => super::cache::with_words(final_cache_key, &read)?,
            None => final_cache_key,
        };
        if final_cache_key != cache_key {
            metadata.insert(super::cache::ASKED.into(), json!(cache_key));
        }

        if !warm_exec_times_s.is_empty() {
            metadata.insert("warm_exec_times_s".to_owned(), json!(warm_exec_times_s));
        }
        if status == "ok"
            && let Some(spec) = kernel_spec
        {
            metadata.insert("is_lossy".to_owned(), Value::Bool(spec.is_lossy));
            if !last_telemetry.pin_matches_setting(spec) {
                let observed = last_telemetry.observed_attention_kernels();
                let obs_label = if observed.is_empty() {
                    "none reported".to_owned()
                } else {
                    observed.join(", ")
                };
                let warn = format!(
                    "unapplied_pin: requested attention kernel `{}` did not match observed Strassen telemetry ({obs_label})",
                    spec.id
                );
                eprintln!(
                    "warning: [kernel-sweep] {}/{} ({}) {}",
                    model.id, case.id, spec.id, warn
                );
                if !last_telemetry.warnings.iter().any(|w| w == &warn) {
                    last_telemetry.warnings.push(warn);
                }
                metadata.insert("unapplied_pin".to_owned(), Value::Bool(true));
            } else {
                metadata.insert("unapplied_pin".to_owned(), Value::Bool(false));
            }
        }

        let rec = CacheRecord {
            arm: arm.to_owned(),
            cache_key: final_cache_key,
            case_id: case.id.clone(),
            cold_s,
            comfy_fingerprint: BTreeMap::new(),
            cozy_version: Some(self.cfg.cozy_version.clone()),
            created_at: now,
            error: last_err,
            execution_s: execution_median_s,
            fal_endpoint: None,
            gpu_sku: gpu_norm,
            gpu_memory_limit: self.cfg.gpu_memory_limit,
            height,
            kernel_setting: kernel_setting_norm,
            lane: last_lane,
            media_kind: case.media_kind.clone(),
            metadata,
            model: model.id.clone(),
            notes,
            output_blob,
            output_sha256: output_sha,
            precision: last_precision,
            prompt_original: case.prompt.clone(),
            prompt_sent,
            ref_paths: case.ref_paths.clone(),
            ref_sha256s,
            rewrite_s,
            run_id: kept_run_id,
            seed: Some(case.seed),
            source: "live".to_owned(),
            status,
            steps: last_steps,
            telemetry: last_telemetry,
            track: "cozy".to_owned(),
            wall_s,
            warm_median_s,
            warm_times_s,
            width,
            worker_sha: last_worker_sha,
        };
        cache.put_record(&rec)?;
        Ok(rec)
    }

    fn fetch_run_show_in(&self, run_id: &str, dir: Option<&Path>) -> Result<Value> {
        show_run(&self.cfg.cozy_bin, run_id, dir)
    }
}

/// A run's whole record, by its name, or by its number or id in the project of `dir`. One that didn't complete is an error.
pub(super) fn show_run(cozy_bin: &Path, run: &str, dir: Option<&Path>) -> Result<Value> {
    let mut cmd = cozy_cmd(cozy_bin);
    if let Some(path) = dir {
        cmd.current_dir(path);
    }
    let out = cmd
        .args(["run", "show", run, "--full", "--json"])
        .output()
        .map_err(|e| EvalError::Runner(format!("cozy run show failed: {e}")))?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let said = serde_json::from_str::<Value>(stdout.trim());
    if !out.status.success() {
        // It says why on stdout, or gives the record of a run that failed or was canceled. That has the prompt in it, so it's never quoted.
        let said = said.unwrap_or_default();
        let why = match (said["error"]["message"].as_str(), said["status"].as_str()) {
            (Some(why), _) => why.to_owned(),
            (None, Some(status)) => format!("{status}: {}", said["reason"]["message"].as_str().unwrap_or_default()),
            (None, None) => format!("exited {:?}. {}", out.status.code(), tail_chars(&String::from_utf8_lossy(&out.stderr), 300)),
        };
        return Err(EvalError::Runner(format!("cozy run show {run}: {}", why.trim_end_matches([' ', ':']))));
    }
    said.map_err(EvalError::Json)
}

fn receipt_steps(show: &Value) -> Option<u32> {
    show.pointer("/result/steps")
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
}

fn cached_metadata_matches_expected_steps(
    metadata: &BTreeMap<String, Value>,
    expected_steps: Option<u32>,
) -> bool {
    expected_steps.is_none_or(|exp| metadata.get("observed_steps") == Some(&json!(exp)))
}

fn verify_fresh_completed_receipt(
    model_id: &str,
    run_id: &str,
    show_val: &Value,
) -> std::result::Result<(), String> {
    if show_val["id"] != run_id
        || show_val["status"] != "completed"
        || show_val.pointer("/memo/memoized") == Some(&Value::Bool(true))
    {
        return Err(format!("expected a fresh completed {model_id} run"));
    }
    Ok(())
}

fn verify_observed_steps(
    model_id: &str,
    expected_steps: Option<u32>,
    observed_steps: Option<u32>,
) -> std::result::Result<(), String> {
    if let Some(exp) = expected_steps
        && observed_steps != Some(exp)
    {
        return Err(format!(
            "{model_id} benchmark needs a {exp}-step receipt, observed {observed_steps:?}"
        ));
    }
    Ok(())
}

fn completion_id(stdout: &str) -> Option<String> {
    // A tool invocation may contain several child runs. Trust the final
    // completion event before falling back to the older text protocol.
    stdout.lines().rev().find_map(|line| {
        let event: Value = serde_json::from_str(line).ok()?;
        if event.get("type")? != "run.completed" { return None; }
        event.pointer("/run/id")?.as_str().map(str::to_owned)
    }).or_else(|| extract_run_id(stdout))
}

pub(super) fn lookup_builtin_callable(target: &str) -> Option<api::interface::Callable> {
    let (pkg, fn_name) = target.split_once('/')?;
    let builtin = api::builtins::find(pkg)?;
    builtin
        .interface()
        .callables
        .into_iter()
        .find(|c| c.name == fn_name)
}

fn callable_has_prompt_type(callable: &api::interface::Callable) -> bool {
    use api::interface::Type;
    callable.request.fields.iter().any(|f| match f.ty.plain() {
        Type::Prompt(_) => true,
        Type::List(inner) => matches!(
            inner.plain(),
            Type::Struct(s)
                if s.fields
                    .iter()
                    .any(|sub| matches!(sub.ty.plain(), Type::Prompt(_)))
        ),
        _ => false,
    })
}

fn extract_text_output(show_val: Option<&Value>, export_dir: &Path) -> Option<String> {
    if let Some(val) = show_val {
        for ptr in ["/result/text", "/output/text", "/text"] {
            if let Some(s) = val.pointer(ptr).and_then(Value::as_str)
                && !s.trim().is_empty()
            {
                return Some(s.to_owned());
            }
        }
        for ptr in ["/result/texts", "/output/texts", "/texts"] {
            if let Some(arr) = val.pointer(ptr).and_then(Value::as_array) {
                let parts: Vec<&str> = arr
                    .iter()
                    .filter_map(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .collect();
                if !parts.is_empty() {
                    return Some(parts.join("\n"));
                }
            }
        }
        for ptr in ["/result/prompt", "/output/prompt"] {
            if let Some(s) = val.pointer(ptr).and_then(Value::as_str)
                && !s.trim().is_empty()
            {
                return Some(s.to_owned());
            }
        }
    }
    let entries = fs::read_dir(export_dir).ok()?;
    let mut files: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "txt" | "md" | "json"))
        })
        .collect();
    files.sort();
    for path in files {
        if let Ok(content) = fs::read_to_string(&path)
            && !content.trim().is_empty()
        {
            return Some(content);
        }
    }
    None
}

fn primary_prompt_field_for_target(_target: &str) -> &'static str {
    "prompt"
}

fn resolve_megapixels_value(
    target: &str,
    mp_field: &api::interface::Field,
    width: u32,
    height: u32,
) -> Option<Value> {
    use api::interface::Type;
    // As the models count them: 2048 x 2048 is 4.
    let raw_mp = (f64::from(width) * f64::from(height)) / strassen_media::BINARY_MEGAPIXEL;
    if !raw_mp.is_finite() || raw_mp <= 0.0 {
        return None;
    }
    if let Type::Literal(lits) = mp_field.ty.plain() {
        return lits
            .iter()
            .filter_map(|lit| {
                let num = lit
                    .as_f64()
                    .or_else(|| lit.as_str().and_then(|s| s.parse::<f64>().ok()))?;
                Some((lit, (num - raw_mp).abs()))
            })
            .min_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(lit, _)| lit.clone());
    }
    let mut mp = raw_mp.max(0.25);
    if let Some(ge) = mp_field.constraints.ge {
        mp = mp.max(ge);
    }
    if let Some(gt) = mp_field.constraints.gt
        && mp <= gt
    {
        mp = gt + 0.25;
    }
    if let Some(le) = mp_field.constraints.le {
        mp = mp.min(le);
    }
    if let Some(lt) = mp_field.constraints.lt
        && mp >= lt
    {
        mp = (lt - 0.25).max(0.25);
    }
    if let Some(canvas) = target
        .split('/')
        .next()
        .and_then(api::builtins::find)
        .and_then(|b| b.spec.canvas)
    {
        mp = mp.min(canvas.max_mp);
    }
    let rounded = (mp * 100.0).round() / 100.0;
    Some(json!(rounded))
}

/// `case` at the size that our arm makes of it: a model has a least and a most number of pixels, so it can be another than was asked for.
pub(crate) fn at_our_size(model: &ModelBenchSpec, case: &PromptCase) -> PromptCase {
    let mut case = case.clone();
    let target = model.cozy_target_for_case(&case);
    let callable = lookup_builtin_callable(target);
    let canvas = target.split('/').next().and_then(api::builtins::find).and_then(|b| b.spec.canvas);
    if let (Some(w), Some(h), Some(canvas)) = (case.width, case.height, canvas)
        && let Some(sent) = callable
            .as_ref()
            .and_then(|c| resolve_megapixels_value(target, c.field("megapixels")?, w, h)?.as_f64())
    {
        let asked = f64::from(w) * f64::from(h) / strassen_media::BINARY_MEGAPIXEL;
        // It's sent in hundredths.
        if (sent - asked).abs() > 0.01 {
            let grid = f64::from(canvas.grid);
            let side = |px: u32| ((f64::from(px) * (sent / asked).sqrt() / grid).round().max(1.0) * grid) as u32;
            (case.width, case.height) = (Some(side(w)), Some(side(h)));
        }
    }
    case
}

fn uses_inline_prompt_references(
    callable: Option<&api::interface::Callable>,
    case: &PromptCase,
    prompt_sent: &str,
) -> bool {
    if case.ref_paths.is_empty() {
        return false;
    }
    let Some(c) = callable else {
        return false;
    };
    let has_video_input = c.field("video").is_some_and(|f| {
        matches!(
            f.ty.plain(),
            api::interface::Type::Asset(k) | api::interface::Type::Media { kind: k, .. }
                if k == "video"
        )
    });
    if has_video_input || c.field("pictures").is_some() || !callable_has_prompt_type(c) {
        return false;
    }
    let mentions_ref = prompt_sent.contains("<ref1>") || prompt_sent.contains("<edit:ref1>");
    !(c.field("first_frame").is_some()
        && case.media_kind.eq_ignore_ascii_case("video")
        && !mentions_ref)
}

pub(crate) fn build_cozy_bench_file_args(
    model: &ModelBenchSpec,
    case: &PromptCase,
    prompt_sent: &str,
    cache: &BenchCache,
) -> Vec<String> {
    if case.ref_paths.is_empty() {
        return Vec::new();
    }
    let target = model.cozy_target_for_case(case);
    let callable = lookup_builtin_callable(target);
    if uses_inline_prompt_references(callable.as_ref(), case, prompt_sent) {
        return case
            .ref_paths
            .iter()
            .enumerate()
            .map(|(idx, p)| {
                let abs = cache.blob_abs_path(p);
                format!("ref{}={}", idx + 1, abs.display())
            })
            .collect();
    }
    Vec::new()
}

pub(crate) fn build_cozy_bench_payload(
    model: &ModelBenchSpec,
    case: &PromptCase,
    prompt_sent: &str,
) -> Value {
    let target = model.cozy_target_for_case(case);
    let callable = lookup_builtin_callable(target);
    let has_field = |name: &str| callable.as_ref().is_some_and(|c| c.field(name).is_some());
    let inline_prompt_refs = uses_inline_prompt_references(callable.as_ref(), case, prompt_sent);

    let prompt_value = if inline_prompt_refs {
        let refs: Vec<Value> = case
            .ref_paths
            .iter()
            .enumerate()
            .map(|(idx, _)| {
                let name = format!("ref{}", idx + 1);
                json!({
                    "key": name,
                    "type": "image",
                    "file": name,
                    "role": if case.is_edit_reference(idx) { "edit" } else { "reference" },
                })
            })
            .collect();
        json!({
            "text": prompt_sent,
            "references": refs,
        })
    } else {
        Value::String(prompt_sent.to_owned())
    };

    let mut map = Map::new();

    // 1. Primary prompt field matching the builtin schema.
    if callable.as_ref().is_none_or(|c| c.field("prompt").is_some()) {
        map.insert("prompt".to_owned(), prompt_value);
    }

    // 2. Seed (only when declared, or for unknown external targets).
    if callable.is_none() || has_field("seed") {
        map.insert("seed".to_owned(), json!(case.seed));
    }

    // 3. Sizing: emit `aspect_ratio` + `megapixels` when declared; only emit `width`/`height`
    //    when explicitly declared by the callable (never on `*/image` or `*/generate` builtins
    //    that size via `aspect_ratio` + `megapixels`).
    if has_field("width")
        && let Some(w) = case.width
    {
        map.insert("width".to_owned(), json!(w));
    }
    if has_field("height")
        && let Some(h) = case.height
    {
        map.insert("height".to_owned(), json!(h));
    }
    if let Some(ref ar) = case.aspect_ratio
        && !ar.is_empty()
        && (callable.is_none() || has_field("aspect_ratio"))
    {
        map.insert("aspect_ratio".to_owned(), Value::String(ar.clone()));
    }
    if let Some(mp_field) = callable.as_ref().and_then(|c| c.field("megapixels"))
        && let (Some(w), Some(h)) = (case.width, case.height)
        && let Some(mp_val) = resolve_megapixels_value(target, mp_field, w, h)
    {
        map.insert("megapixels".to_owned(), mp_val);
    }

    // 4. Steps & duration: only emit when declared on the target callable.
    if let Some(steps) = model.default_steps
        && (callable.is_none() || has_field("steps"))
    {
        map.insert("steps".to_owned(), json!(steps));
    }
    if let Some(dur) = case.duration_s {
        if has_field("duration_s") {
            let rounded = dur.round().max(1.0) as u32;
            let val = if target.starts_with("minimax-h3/") {
                rounded.clamp(5, 15)
            } else {
                rounded
            };
            map.insert("duration_s".to_owned(), json!(val));
        } else if callable.is_none() || has_field("duration") {
            map.insert("duration".to_owned(), json!(dur));
        }
    }

    // 5. Extra model-specific fields (e.g. `turbo`), filtered against declared fields when known.
    for (k, v) in &model.extra_cozy_fields {
        if callable.is_none() || has_field(k) {
            map.insert(k.clone(), v.clone());
        }
    }

    // 6. Non-prompt reference media inputs (`video`, `pictures`, `first_frame`, or `image`).
    //    Prompt-type callables bind references inline inside the prompt object and attach the
    //    backing files via `--file refN=<path>` on the `cozy run` CLI.
    if !case.ref_paths.is_empty() && !inline_prompt_refs {
        if let Some(ref c) = callable {
            let has_video_input = c.field("video").is_some_and(|f| {
                matches!(
                    f.ty.plain(),
                    api::interface::Type::Asset(k) | api::interface::Type::Media { kind: k, .. }
                        if k == "video"
                )
            });
            if has_video_input {
                map.insert("video".to_owned(), Value::String(case.ref_paths[0].clone()));
            } else if c.field("pictures").is_some() {
                let pics: Vec<Value> = case
                    .ref_paths
                    .iter()
                    .enumerate()
                    .map(|(idx, p)| json!({ "name": format!("ref{}", idx + 1), "image": p }))
                    .collect();
                map.insert("pictures".to_owned(), Value::Array(pics));
            } else if c.field("first_frame").is_some() && case.media_kind.eq_ignore_ascii_case("video") {
                map.insert(
                    "first_frame".to_owned(),
                    Value::String(case.ref_paths[0].clone()),
                );
            } else if c.field("image").is_some() {
                map.insert("image".to_owned(), Value::String(case.ref_paths[0].clone()));
            } else if c.field("images").is_some() {
                let refs: Vec<Value> = case
                    .ref_paths
                    .iter()
                    .map(|p| Value::String(p.clone()))
                    .collect();
                map.insert("images".to_owned(), Value::Array(refs));
            }
        } else {
            let refs: Vec<Value> = case
                .ref_paths
                .iter()
                .map(|p| Value::String(p.clone()))
                .collect();
            if refs.len() == 1 {
                map.insert("image".to_owned(), refs[0].clone());
            }
            map.insert("images".to_owned(), Value::Array(refs));
        }
    }

    Value::Object(map)
}

fn extract_run_id(text: &str) -> Option<String> {
    for token in text.split(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | ',' | '{' | '}' | ':' | '(' | ')')) {
        if let Some(rest) = token.strip_prefix("run-")
            && rest.len() >= 8
            && rest.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        {
            return Some(token.to_owned());
        }
    }
    None
}

// ---------------------------------------------------------------------------
// FalRunner (https://fal.run/{endpoint}, secret-safe key resolution, 410 handling)
// ---------------------------------------------------------------------------

/// Client for running and permanently caching fal.ai reference/oracle benchmarks.
#[derive(Debug, Clone)]
pub struct FalRunner {
    api_key: Option<String>,
    timeout_secs: u64,
    refresh: bool,
    dry_run: bool,
}

impl FalRunner {
    /// Construct a [`FalRunner`], reading `FAL_API_KEY` (or `FAL_KEY`) from the environment or
    /// an explicit `--fal-key-file` path. Never reads sibling repositories or `.env` files, and
    /// never logs, prints, or serializes the key (LE-6).
    pub fn new(
        key_file: Option<&Path>,
        timeout_secs: u64,
        refresh: bool,
        dry_run: bool,
    ) -> Result<Self> {
        let api_key = resolve_fal_api_key(key_file)?;
        Ok(Self {
            api_key,
            timeout_secs: timeout_secs.max(30),
            refresh,
            dry_run,
        })
    }

    /// Whether a fal.ai API key is available.
    pub fn has_api_key(&self) -> bool {
        self.api_key.as_deref().is_some_and(|k| !k.is_empty())
    }

    /// Run (or return permanently cached) fal.ai inference for `(model, case)`.
    pub fn run_case(
        &self,
        cache: &BenchCache,
        model: &ModelBenchSpec,
        case: &PromptCase,
    ) -> Result<Option<CacheRecord>> {
        let Some(endpoint) = model.fal_endpoint_for_case(case) else {
            return Ok(None);
        };
        let ref_sha256s: Vec<String> = case
            .ref_paths
            .iter()
            .map(|p| BenchCache::file_sha256(&cache.blob_abs_path(p)))
            .collect();
        let cache_key = fal_cache_key(
            &model.id,
            &case.id,
            endpoint,
            &case.prompt,
            &ref_sha256s,
            Some(case.seed),
            case.width,
            case.height,
        )?;

        if !self.refresh
            && let Some(hit) = cache.get_record("fal", &cache_key)?
            && (hit.status == "ok" || hit.status == "gone_410")
        {
            return Ok(Some(hit));
        }

        let now = Timestamp::now().to_string();
        if self.dry_run {
            return Ok(Some(CacheRecord {
                arm: "fal".to_owned(),
                cache_key,
                case_id: case.id.clone(),
                cold_s: None,
                comfy_fingerprint: BTreeMap::new(),
                cozy_version: None,
                created_at: now,
                error: None,
                execution_s: None,
                fal_endpoint: Some(endpoint.to_owned()),
                gpu_sku: None,
                gpu_memory_limit: None,
                height: case.height,
                kernel_setting: None,
                lane: None,
                media_kind: case.media_kind.clone(),
                metadata: BTreeMap::new(),
                model: model.id.clone(),
                notes: "dry-run".to_owned(),
                output_blob: None,
                output_sha256: None,
                precision: None,
                prompt_original: case.prompt.clone(),
                prompt_sent: case.prompt.clone(),
                ref_paths: case.ref_paths.clone(),
                ref_sha256s,
                rewrite_s: None,
                run_id: None,
                seed: Some(case.seed),
                source: "dry_run".to_owned(),
                status: "dry_run".to_owned(),
                steps: None,
                telemetry: KernelTelemetry::default(),
                track: "fal".to_owned(),
                wall_s: None,
                warm_median_s: None,
                warm_times_s: Vec::new(),
                width: case.width,
                worker_sha: None,
            }));
        }

        let Some(ref api_key) = self.api_key else {
            return Err(EvalError::Config(
                "FAL_API_KEY not found; set FAL_API_KEY in the environment or pass --fal-key-file <path>"
                    .into(),
            ));
        };

        let mut body = Map::new();
        body.insert("prompt".to_owned(), Value::String(case.prompt.clone()));
        body.insert("seed".to_owned(), json!(case.seed));
        if let (Some(w), Some(h)) = (case.width, case.height) {
            body.insert("image_size".to_owned(), json!({ "width": w, "height": h }));
        }
        if !case.ref_paths.is_empty() {
            let mut data_uris = Vec::new();
            for p in &case.ref_paths {
                let bytes = fs::read(p)?;
                let mime = if p.to_ascii_lowercase().ends_with(".png") {
                    "image/png"
                } else if p.to_ascii_lowercase().ends_with(".webp") {
                    "image/webp"
                } else {
                    "image/jpeg"
                };
                let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
                data_uris.push(Value::String(format!("data:{mime};base64,{b64}")));
            }
            if data_uris.len() == 1 {
                body.insert("image_url".to_owned(), data_uris[0].clone());
            }
            body.insert("image_urls".to_owned(), Value::Array(data_uris));
        }

        let url = format!("https://fal.run/{}", endpoint.trim_start_matches('/'));
        let auth_header = format!("Key {api_key}");
        let timeout = Duration::from_secs(self.timeout_secs);
        let payload = Value::Object(body);

        let t0 = Instant::now();
        let (http_status, resp_body) = run_async(async move {
            let client = reqwest::Client::builder()
                .timeout(timeout)
                .build()
                .map_err(|e| EvalError::Runner(format!("fal HTTP client init failed: {e}")))?;
            let resp = client
                .post(&url)
                .header(reqwest::header::AUTHORIZATION, auth_header)
                .json(&payload)
                .send()
                .await
                .map_err(|e| EvalError::Runner(format!("fal request failed: {e}")))?;
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            Ok((status.as_u16(), text))
        })?;
        let wall_s = round3(t0.elapsed().as_secs_f64());

        if http_status == 410 {
            let rec = CacheRecord {
                arm: "fal".to_owned(),
                cache_key,
                case_id: case.id.clone(),
                cold_s: None,
                comfy_fingerprint: BTreeMap::new(),
                cozy_version: None,
                created_at: now,
                error: Some("HTTP 410 Gone (endpoint retired on fal.ai)".to_owned()),
                execution_s: None,
                fal_endpoint: Some(endpoint.to_owned()),
                gpu_sku: None,
                gpu_memory_limit: None,
                height: case.height,
                kernel_setting: None,
                lane: None,
                media_kind: case.media_kind.clone(),
                metadata: BTreeMap::new(),
                model: model.id.clone(),
                notes: "HTTP 410 Gone".to_owned(),
                output_blob: None,
                output_sha256: None,
                precision: None,
                prompt_original: case.prompt.clone(),
                prompt_sent: case.prompt.clone(),
                ref_paths: case.ref_paths.clone(),
                ref_sha256s,
                rewrite_s: None,
                run_id: None,
                seed: Some(case.seed),
                source: "live".to_owned(),
                status: "gone_410".to_owned(),
                steps: None,
                telemetry: KernelTelemetry::default(),
                track: "fal".to_owned(),
                wall_s: Some(wall_s),
                warm_median_s: None,
                warm_times_s: Vec::new(),
                width: case.width,
                worker_sha: None,
            };
            cache.put_record(&rec)?;
            return Ok(Some(rec));
        }

        if !(200..300).contains(&http_status) {
            let snippet: String = resp_body.trim().chars().take(300).collect();
            let rec = CacheRecord {
                arm: "fal".to_owned(),
                cache_key,
                case_id: case.id.clone(),
                cold_s: None,
                comfy_fingerprint: BTreeMap::new(),
                cozy_version: None,
                created_at: now,
                error: Some(format!("HTTP {http_status}: {snippet}")),
                execution_s: None,
                fal_endpoint: Some(endpoint.to_owned()),
                gpu_sku: None,
                gpu_memory_limit: None,
                height: case.height,
                kernel_setting: None,
                lane: None,
                media_kind: case.media_kind.clone(),
                metadata: BTreeMap::new(),
                model: model.id.clone(),
                notes: String::new(),
                output_blob: None,
                output_sha256: None,
                precision: None,
                prompt_original: case.prompt.clone(),
                prompt_sent: case.prompt.clone(),
                ref_paths: case.ref_paths.clone(),
                ref_sha256s,
                rewrite_s: None,
                run_id: None,
                seed: Some(case.seed),
                source: "live".to_owned(),
                status: "failed".to_owned(),
                steps: None,
                telemetry: KernelTelemetry::default(),
                track: "fal".to_owned(),
                wall_s: Some(wall_s),
                warm_median_s: None,
                warm_times_s: Vec::new(),
                width: case.width,
                worker_sha: None,
            };
            cache.put_record(&rec)?;
            return Ok(Some(rec));
        }

        let val: Value = serde_json::from_str(&resp_body)?;
        let media_url = extract_fal_media_url(&val).ok_or_else(|| {
            EvalError::Runner(format!(
                "fal.ai response for `{endpoint}` contained no output image/video URL"
            ))
        })?;

        let dl_url = media_url.clone();
        let dl_timeout = Duration::from_secs(self.timeout_secs);
        let (bytes, ext) = run_async(async move {
            let client = reqwest::Client::builder()
                .timeout(dl_timeout)
                .build()
                .map_err(|e| EvalError::Runner(format!("fal download client failed: {e}")))?;
            let resp = client
                .get(&dl_url)
                .send()
                .await
                .map_err(|e| EvalError::Runner(format!("fal media download failed: {e}")))?;
            let ct = resp
                .headers()
                .get(reqwest::header::CONTENT_TYPE)
                .and_then(|h| h.to_str().ok())
                .unwrap_or("")
                .to_ascii_lowercase();
            let raw = resp
                .bytes()
                .await
                .map_err(|e| EvalError::Runner(format!("fal media bytes read failed: {e}")))?;
            let ext = if ct.contains("mp4") || dl_url.contains(".mp4") {
                "mp4"
            } else if ct.contains("webp") || dl_url.contains(".webp") {
                "webp"
            } else if ct.contains("jpeg") || ct.contains("jpg") || dl_url.contains(".jpg") {
                "jpg"
            } else {
                "png"
            };
            Ok((raw.to_vec(), ext.to_owned()))
        })?;

        let (sha, rel) = cache.put_blob_bytes(&bytes, &ext)?;
        let mut width = case.width;
        let mut height = case.height;
        if ext != "mp4"
            && let Ok((w, h, _)) = decode_image_file_rgb(&cache.blob_abs_path(&rel))
        {
            width = Some(w);
            height = Some(h);
        }

        let rec = CacheRecord {
            arm: "fal".to_owned(),
            cache_key,
            case_id: case.id.clone(),
            cold_s: None,
            comfy_fingerprint: BTreeMap::new(),
            cozy_version: None,
            created_at: now,
            error: None,
            execution_s: None,
            fal_endpoint: Some(endpoint.to_owned()),
            gpu_sku: None,
            gpu_memory_limit: None,
            height,
            kernel_setting: None,
            lane: None,
            media_kind: if ext == "mp4" {
                "video".to_owned()
            } else {
                case.media_kind.clone()
            },
            metadata: BTreeMap::new(),
            model: model.id.clone(),
            notes: String::new(),
            output_blob: Some(rel),
            output_sha256: Some(sha),
            precision: None,
            prompt_original: case.prompt.clone(),
            prompt_sent: case.prompt.clone(),
            ref_paths: case.ref_paths.clone(),
            ref_sha256s,
            rewrite_s: None,
            run_id: None,
            seed: Some(case.seed),
            source: "live".to_owned(),
            status: "ok".to_owned(),
            steps: None,
            telemetry: KernelTelemetry::default(),
            track: "fal".to_owned(),
            wall_s: Some(wall_s),
            warm_median_s: None,
            warm_times_s: Vec::new(),
            width,
            worker_sha: None,
        };
        cache.put_record(&rec)?;
        Ok(Some(rec))
    }
}

fn resolve_fal_api_key(key_file: Option<&Path>) -> Result<Option<String>> {
    for var in ["FAL_API_KEY", "FAL_KEY"] {
        if let Ok(val) = std::env::var(var) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Ok(Some(trimmed.to_owned()));
            }
        }
    }
    if let Some(path) = key_file {
        let raw = fs::read_to_string(path).map_err(|e| {
            EvalError::Config(format!(
                "failed to read --fal-key-file {}: {e}",
                path.display()
            ))
        })?;
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return Ok(Some(trimmed.to_owned()));
        }
        return Err(EvalError::Config(format!(
            "--fal-key-file {} is empty",
            path.display()
        )));
    }
    Ok(None)
}

fn extract_fal_media_url(val: &Value) -> Option<String> {
    if let Some(url) = val
        .get("images")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(|obj| obj.get("url").and_then(Value::as_str))
    {
        return Some(url.to_owned());
    }
    if let Some(url) = val
        .get("image")
        .and_then(|obj| obj.get("url").and_then(Value::as_str))
    {
        return Some(url.to_owned());
    }
    if let Some(url) = val
        .get("video")
        .and_then(|obj| obj.get("url").and_then(Value::as_str))
    {
        return Some(url.to_owned());
    }
    val.get("url").and_then(Value::as_str).map(str::to_owned)
}

// ---------------------------------------------------------------------------
// PodManager & RentedPod (safe rent + keepalive + guaranteed RAII Drop teardown)
// ---------------------------------------------------------------------------

/// Outcome of attempting to rent a GPU pod via [`PodManager`].
#[derive(Debug)]
pub enum PodRentOutcome {
    /// Successfully rented a live pod (automatically torn down on [`Drop`]).
    Rented(RentedPod),
    /// Requested GPU SKU (and all fallbacks) is currently out of stock / unavailable.
    Unavailable {
        requested_gpu: String,
        reason: String,
    },
}

/// RAII handle to a rented Cozy GPU pod with background `cozy machine keepalive` thread and
/// guaranteed teardown via `cozy machine end <pod> -y` on drop.
#[derive(Debug)]
pub struct RentedPod {
    cozy_bin: PathBuf,
    pod_name: String,
    rented_sku: String,
    stop_keepalive: Arc<AtomicBool>,
    keepalive_handle: Option<JoinHandle<()>>,
    ended: bool,
}

impl RentedPod {
    /// Cozy machine/pod name (`--on <name>` / `cozy machine ssh <name>`).
    pub fn name(&self) -> &str {
        &self.pod_name
    }

    /// Explicitly tear down the pod now (idempotent; also called automatically on `Drop`).
    pub fn teardown(&mut self) -> Result<()> {
        if self.ended {
            return Ok(());
        }
        self.ended = true;
        self.stop_keepalive.store(true, Ordering::SeqCst);
        if let Some(handle) = self.keepalive_handle.take() {
            let _ = handle.join();
        }
        eprintln!(
            "[pod] Ending rented pod `{}` (gpu={}) via `cozy machine end {} -y`",
            self.pod_name, self.rented_sku, self.pod_name
        );
        let out = cozy_cmd(&self.cozy_bin)
            .args(["machine", "end", &self.pod_name, "-y"])
            .output()
            .map_err(|e| EvalError::Runner(format!("cozy machine end failed: {e}")))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            return Err(EvalError::Runner(format!(
                "cozy machine end {} failed: {}",
                self.pod_name,
                stderr.trim()
            )));
        }
        // LE-13: verify teardown via `cozy machine show <pod> --json` until the rental reports
        // ended/closed (or is gone), because `end` can return 0 before billing stops.
        verify_pod_ended(&self.cozy_bin, &self.pod_name)?;
        Ok(())
    }
}

impl Drop for RentedPod {
    fn drop(&mut self) {
        if let Err(err) = self.teardown() {
            eprintln!(
                "warning: failed to tear down rented pod `{}` on drop: {err}",
                self.pod_name
            );
        }
    }
}

/// Safe GPU rental manager wrapping `cozy machine rent --json`, `keepalive`, and `end -y`.
#[derive(Debug, Clone)]
pub struct PodManager {
    cozy_bin: PathBuf,
    keepalive_interval_secs: u64,
}

impl PodManager {
    pub fn new(cozy_bin: PathBuf) -> Self {
        Self {
            cozy_bin,
            keepalive_interval_secs: 60,
        }
    }

    /// Check GPU availability via `cozy machine rent --json` (returning available candidate SKUs).
    pub fn check_available_skus(&self) -> Result<Vec<String>> {
        let out = cozy_cmd(&self.cozy_bin)
            .args(["machine", "rent", "--json"])
            .output()
            .map_err(|e| EvalError::Runner(format!("cozy machine rent --json failed: {e}")))?;
        if !out.status.success() {
            return Ok(Vec::new());
        }
        let stdout = String::from_utf8_lossy(&out.stdout);
        let Ok(val) = serde_json::from_str::<Value>(stdout.trim()) else {
            return Ok(Vec::new());
        };
        let mut skus = Vec::new();
        let items = val
            .as_array()
            .or_else(|| val.get("gpus").and_then(Value::as_array))
            .or_else(|| val.get("offers").and_then(Value::as_array))
            .or_else(|| val.get("machines").and_then(Value::as_array));
        if let Some(arr) = items {
            for item in arr {
                let avail = item
                    .get("available")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                if !avail {
                    continue;
                }
                if let Some(sku) = item
                    .get("gpu")
                    .or_else(|| item.get("sku"))
                    .or_else(|| item.get("id"))
                    .and_then(Value::as_str)
                {
                    skus.push(sku.to_ascii_lowercase());
                }
            }
        }
        Ok(skus)
    }

    /// Probe availability, announce rental explicitly on stderr, rent a GPU pod matching `gpu_id`
    /// (with configured fallbacks such as `h100-nvl` / `h100-pcie`), and start background keepalive.
    pub fn rent_gpu(&self, gpu_id: &str) -> Result<PodRentOutcome> {
        let canonical = normalize_gpu_id(gpu_id);
        let candidates: Vec<String> = match gpu_profile(&canonical) {
            Some(p) => p.rent_candidates.iter().map(|s| (*s).to_owned()).collect(),
            None => vec![canonical.clone()],
        };

        let available = self.check_available_skus().unwrap_or_default();
        let ordered_candidates: Vec<String> = if available.is_empty() {
            candidates
        } else {
            let matching: Vec<String> = candidates
                .iter()
                .filter(|c| available.iter().any(|a| a == c.as_str()))
                .cloned()
                .collect();
            if matching.is_empty() {
                return Ok(PodRentOutcome::Unavailable {
                    requested_gpu: canonical,
                    reason: format!(
                        "no matching SKU in stock (checked {}; available pool has {} SKUs)",
                        candidates.join(", "),
                        available.len()
                    ),
                });
            }
            matching
        };

        let mut last_reason = String::new();
        for sku in ordered_candidates {
            eprintln!(
                "[pod] Renting GPU pod for `{canonical}` (candidate SKU `{sku}`) — will auto-teardown via `cozy machine end -y` on completion"
            );
            let out = cozy_cmd(&self.cozy_bin)
                .args(["machine", "rent", &sku, "-y", "--json"])
                .output()
                .map_err(|e| EvalError::Runner(format!("cozy machine rent {sku} failed: {e}")))?;
            let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
            let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
            // LE-13: parse the rental handle from `rental.accepted` (or ready record) BEFORE
            // checking exit status or spawning keepalive, and wrap in `RentedPod` immediately so
            // any subsequent error or non-zero exit (e.g. unfollowed boot) still tears down the
            // billing rental via `RentedPod::drop`.
            let accepted_pod = extract_rented_pod_name(&stdout);
            if !out.status.success() {
                if let Some(leaked_name) = accepted_pod {
                    let mut guard = RentedPod {
                        cozy_bin: self.cozy_bin.clone(),
                        pod_name: leaked_name,
                        rented_sku: sku.clone(),
                        stop_keepalive: Arc::new(AtomicBool::new(true)),
                        keepalive_handle: None,
                        ended: false,
                    };
                    let _ = guard.teardown();
                }
                let msg = stderr.trim().to_owned();
                let lower = msg.to_ascii_lowercase();
                if lower.contains("unavailable")
                    || lower.contains("out of stock")
                    || lower.contains("no capacity")
                    || lower.contains("not available")
                {
                    last_reason = msg;
                    continue;
                }
                last_reason = format!("exit {:?}: {msg}", out.status.code());
                continue;
            }

            let pod_name = accepted_pod.ok_or_else(|| {
                EvalError::Runner(format!(
                    "could not parse rented pod name from `cozy machine rent {sku} -y --json` output"
                ))
            })?;

            let stop_flag = Arc::new(AtomicBool::new(false));
            // Wrap in `RentedPod` immediately before spawning keepalive so Drop owns teardown
            // even if thread spawning or later setup fails (LE-13).
            let mut rented = RentedPod {
                cozy_bin: self.cozy_bin.clone(),
                pod_name: pod_name.clone(),
                rented_sku: sku.clone(),
                stop_keepalive: Arc::clone(&stop_flag),
                keepalive_handle: None,
                ended: false,
            };

            let stop_clone = Arc::clone(&stop_flag);
            let bin_clone = self.cozy_bin.clone();
            let name_clone = pod_name.clone();
            let interval = self.keepalive_interval_secs.max(15);

            let handle = thread::spawn(move || {
                while !stop_clone.load(Ordering::SeqCst) {
                    for _ in 0..interval {
                        if stop_clone.load(Ordering::SeqCst) {
                            return;
                        }
                        thread::sleep(Duration::from_secs(1));
                    }
                    if stop_clone.load(Ordering::SeqCst) {
                        return;
                    }
                    let _ = cozy_cmd(&bin_clone)
                        .args(["machine", "keepalive", &name_clone])
                        .stdout(Stdio::null())
                        .stderr(Stdio::null())
                        .status();
                }
            });
            rented.keepalive_handle = Some(handle);

            eprintln!("[pod] Rented `{pod_name}` (SKU `{sku}`) with keepalive active.");
            return Ok(PodRentOutcome::Rented(rented));
        }

        Ok(PodRentOutcome::Unavailable {
            requested_gpu: canonical,
            reason: if last_reason.is_empty() {
                "all GPU rent candidates unavailable".to_owned()
            } else {
                last_reason
            },
        })
    }
}

/// Hardware and software metadata parsed from `cozy machine show <pod> --json`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MachineBuildInfo {
    /// Canonical GPU SKU slug (e.g. `"h100-sxm5-80gb"`, `"rtx-5090"`).
    pub gpu_sku: Option<String>,
    /// Worker binary version from `status.version` (e.g. `"0.29.0-dev+gd3a30e9e"`, `"0.29.0-rc.1"`, `"0.29.0"`).
    pub version: Option<String>,
    /// Worker build commit SHA from `status.commit` (e.g. `"d3a30e9e..."`).
    pub commit: Option<String>,
}

/// Auto-detect GPU SKU, worker version, and worker commit SHA for a Cozy machine/pod by calling
/// `cozy machine show <pod> --json`.
pub fn detect_machine_info(cozy_bin: &Path, pod_name: &str) -> Option<MachineBuildInfo> {
    let out = cozy_cmd(cozy_bin)
        .args(["machine", "show", pod_name, "--json"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let val: Value = serde_json::from_slice(&out.stdout).ok()?;
    Some(extract_machine_info_from_json(&val))
}

/// How much of a GPU's memory the runs on `machine` may use (`cozy machine update --gpu-memory-limit`), in bytes; `None` for all
/// of it. Without a `machine` Cozy picks one for each run, so then none of them may have a limit.
pub fn gpu_memory_limit(cozy_bin: &Path, machine: Option<&str>) -> Result<Option<u64>> {
    let unread = |why: &str| EvalError::Runner(format!("the GPU memory limit of `{}` can't be read: {why}", machine.unwrap_or("any machine")));
    let mut asked = cozy_cmd(cozy_bin);
    match machine {
        Some(name) => asked.args(["machine", "show", name, "--json"]),
        // Without `--full` the list leaves limits out.
        None => asked.args(["machine", "ls", "--json", "--full"]),
    };
    let out = asked.output().map_err(|e| unread(&e.to_string()))?;
    if !out.status.success() {
        let said = combine_run_diagnostics(&String::from_utf8_lossy(&out.stdout), &String::from_utf8_lossy(&out.stderr));
        return Err(unread(&said));
    }
    let shown: Value = serde_json::from_slice(&out.stdout)?;
    let gpus = |machine: &Value| machine.pointer("/status/gpus").and_then(Value::as_array).cloned().unwrap_or_default();
    let limit = |gpus: &[Value]| gpus.iter().filter_map(|gpu| gpu.get("memory_limit_bytes")?.as_u64()).find(|&limit| limit > 0);
    if machine.is_some() {
        let gpus = gpus(&shown);
        return if gpus.is_empty() { Err(unread("it reports no GPU")) } else { Ok(limit(&gpus)) };
    }
    let machines = shown.get("machines").and_then(Value::as_array).ok_or_else(|| unread("no list of machines"))?;
    match machines.iter().find(|&machine| limit(&gpus(machine)).is_some()) {
        Some(one) => Err(EvalError::Config(format!("{} has a GPU memory limit, and Cozy picks the machine: name one with --machine", one["name"]))),
        None => Ok(None),
    }
}

fn extract_sha_from_build_metadata(version: &str) -> Option<String> {
    let (_, build) = version.split_once('+')?;
    let rest = build
        .strip_prefix("dev.g")
        .or_else(|| build.strip_prefix('g'))
        .unwrap_or(build);
    let hex: String = rest.chars().take_while(|c| c.is_ascii_hexdigit()).collect();
    if hex.len() >= 7 {
        Some(hex.to_ascii_lowercase())
    } else {
        None
    }
}

fn short_commit_sha(commit: &str) -> Option<String> {
    let hex: String = commit
        .trim()
        .chars()
        .take_while(|c| c.is_ascii_hexdigit())
        .take(8)
        .collect();
    if hex.len() >= 7 {
        Some(hex.to_ascii_lowercase())
    } else {
        None
    }
}

fn extract_machine_info_from_json(val: &Value) -> MachineBuildInfo {
    let gpu_sku = extract_gpu_sku_from_machine_json(val);
    let version = val
        .pointer("/status/version")
        .or_else(|| val.pointer("/version"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let commit = val
        .pointer("/status/commit")
        .or_else(|| val.pointer("/commit"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| {
            version
                .as_deref()
                .and_then(extract_sha_from_build_metadata)
        });
    MachineBuildInfo {
        gpu_sku,
        version,
        commit,
    }
}

fn is_semver_rc_tag(tag: &str) -> bool {
    let s = tag.strip_prefix('v').unwrap_or(tag);
    let Some((core, rc_num)) = s.split_once("-rc.") else {
        return false;
    };
    let mut parts = core.split('.');
    let core_ok = matches!(
        (parts.next(), parts.next(), parts.next(), parts.next()),
        (Some(a), Some(b), Some(c), None)
            if !a.is_empty()
                && !b.is_empty()
                && !c.is_empty()
                && a.bytes().all(|x| x.is_ascii_digit())
                && b.bytes().all(|x| x.is_ascii_digit())
                && c.bytes().all(|x| x.is_ascii_digit())
    );
    core_ok && !rc_num.is_empty() && rc_num.bytes().all(|x| x.is_ascii_digit())
}

/// Look up the highest SemVer RC tag (`v<x.y.z>-rc.<N>` or `<x.y.z>-rc.<N>`) pointing at `commit`
/// in the local git repository, if available.
pub fn detect_git_rc_tag(commit: &str) -> Option<String> {
    let trimmed = commit.trim();
    if trimmed.is_empty() {
        return None;
    }
    let out = Command::new("git")
        .args(["tag", "--points-at", trimmed])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut rc_tags: Vec<String> = stdout
        .lines()
        .map(str::trim)
        .filter(|t| is_semver_rc_tag(t))
        .map(str::to_owned)
        .collect();
    rc_tags.sort_by(|a, b| compare_semver_versions(a, b));
    rc_tags.pop()
}

fn attach_semver_build_sha(raw_ver: &str, commit: Option<&str>) -> String {
    let trimmed = raw_ver.trim();
    let normalized = trimmed
        .strip_prefix('v')
        .or_else(|| trimmed.strip_prefix('V'))
        .filter(|rest| rest.as_bytes().first().is_some_and(u8::is_ascii_digit))
        .unwrap_or(trimmed);
    if normalized.contains('+') {
        return normalized.to_owned();
    }
    if normalized.contains('-')
        && let Some(sha8) = commit.and_then(short_commit_sha)
    {
        return format!("{normalized}+{sha8}");
    }
    normalized.to_owned()
}

/// Resolve the canonical SemVer version label for `bench rc`:
/// - When `explicit_version` is passed (e.g. `0.29.0-rc.1`, `0.29.0-rc.1+d3a30e9e`, `0.29.0`),
///   normalizes any leading `v` and appends `+<sha8>` for prereleases when `commit` is known and
///   no `+build` metadata is already present.
/// - Otherwise prefers a matching SemVer RC git tag (`v<x.y.z>-rc.<N>`) pointing at `commit`
///   (formatted as `<x.y.z>-rc.<N>+<sha8>`), falling back to the pod's `status.version`.
pub fn resolve_rc_version(
    explicit_version: Option<&str>,
    machine_info: Option<&MachineBuildInfo>,
    commit: Option<&str>,
    git_rc_tag: Option<&str>,
) -> Option<String> {
    let effective_commit = commit.or_else(|| machine_info.and_then(|m| m.commit.as_deref()));
    if let Some(explicit) = explicit_version.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(attach_semver_build_sha(explicit, effective_commit));
    }
    if let Some(tag) = git_rc_tag.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(attach_semver_build_sha(tag, effective_commit));
    }
    if let Some(pod_ver) = machine_info
        .and_then(|m| m.version.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Some(attach_semver_build_sha(pod_ver, effective_commit));
    }
    None
}

fn extract_gpu_sku_from_machine_json(val: &Value) -> Option<String> {
    let candidates = [
        val.pointer("/rental/sku").and_then(Value::as_str),
        val.pointer("/rental/accelerator").and_then(Value::as_str),
        val.pointer("/status/gpus/0/name").and_then(Value::as_str),
        val.pointer("/gpu").and_then(Value::as_str),
    ];
    for raw in candidates.into_iter().flatten() {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let norm = normalize_gpu_id(trimmed);
        if gpu_profile(&norm).is_some() {
            return Some(norm);
        }
    }
    candidates
        .into_iter()
        .flatten()
        .map(str::trim)
        .find(|s| !s.is_empty())
        .map(normalize_gpu_id)
}

fn verify_pod_ended(cozy_bin: &Path, pod_name: &str) -> Result<()> {
    const MAX_ATTEMPTS: usize = 12;
    let mut last_state = String::new();
    for attempt in 0..MAX_ATTEMPTS {
        let out = cozy_cmd(cozy_bin)
            .args(["machine", "show", pod_name, "--json"])
            .output()
            .map_err(|e| {
                EvalError::Runner(format!("cozy machine show {pod_name} --json failed: {e}"))
            })?;
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        if !out.status.success() {
            let lower = stderr.to_ascii_lowercase();
            if lower.contains("not found")
                || lower.contains("no machine")
                || lower.contains("unknown machine")
                || lower.contains("ended")
            {
                return Ok(());
            }
            last_state = format!("exit {:?}: {}", out.status.code(), stderr.trim());
        } else if let Ok(val) = serde_json::from_str::<Value>(stdout.trim()) {
            let state = val
                .get("state")
                .or_else(|| val.get("status"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            if state == "ended"
                || state.starts_with("ended")
                || state == "closed"
                || state == "stopped"
                || state == "terminated"
            {
                return Ok(());
            }
            last_state = state;
        }
        if attempt + 1 < MAX_ATTEMPTS {
            thread::sleep(Duration::from_secs(2));
        }
    }
    Err(EvalError::Runner(format!(
        "pod `{pod_name}` did not confirm ended via `cozy machine show {pod_name} --json` (last state: {last_state}); check `cozy machine ls` to confirm billing stopped"
    )))
}

fn extract_pod_handle_from_json(val: &Value) -> Option<String> {
    val.get("name")
        .or_else(|| val.get("machine"))
        .or_else(|| val.get("rental_id"))
        .or_else(|| val.get("id"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

fn extract_rented_pod_name(stdout: &str) -> Option<String> {
    // Prefer the authoritative `rental.accepted` NDJSON record printed as soon as the Hub accepts
    // the order (so even a later boot/unfollow failure still yields the billing handle).
    for line in stdout.lines() {
        if let Ok(val) = serde_json::from_str::<Value>(line.trim())
            && val.get("type").and_then(Value::as_str) == Some("rental.accepted")
            && let Some(name) = extract_pod_handle_from_json(&val)
        {
            return Some(name);
        }
    }
    if let Ok(val) = serde_json::from_str::<Value>(stdout.trim())
        && let Some(name) = extract_pod_handle_from_json(&val)
    {
        return Some(name);
    }
    for line in stdout.lines().rev() {
        if let Ok(val) = serde_json::from_str::<Value>(line.trim())
            && let Some(name) = extract_pod_handle_from_json(&val)
        {
            return Some(name);
        }
    }
    None
}

fn combine_run_diagnostics(stdout: &str, stderr: &str) -> String {
    let out = stdout.trim();
    let err = stderr.trim();
    match (out.is_empty(), err.is_empty()) {
        (true, true) => String::new(),
        (false, true) => out.to_owned(),
        (true, false) => err.to_owned(),
        (false, false) => format!("{out}\n{err}"),
    }
}

fn tail_chars(s: &str, max_chars: usize) -> String {
    let trimmed = s.trim();
    let count = trimmed.chars().count();
    if count <= max_chars {
        trimmed.to_owned()
    } else {
        trimmed.chars().skip(count - max_chars).collect()
    }
}

fn is_unavailable_lane_error(diag: &str) -> bool {
    let lower = diag.to_ascii_lowercase();
    lower.contains("lane")
        && (lower.contains("has no lane")
            || lower.contains("not available")
            || lower.contains("unavailable")
            || lower.contains("not found")
            || lower.contains("not_found")
            || lower.contains("no matching")
            || lower.contains("unsupported")
            || lower.contains("unknown lane"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::schema::{default_model_specs, find_model_spec};

    /// A limit that isn't known would file a limited run as one with the whole GPU, or answer it with that one's record.
    #[test]
    fn a_memory_limit_is_read_or_refused() {
        let dir = tempfile::tempdir().unwrap();
        let answer = |shown: Value| {
            fs::write(dir.path().join("shown.json"), shown.to_string()).unwrap();
            let script = format!("#!/bin/sh\ncase \"$*\" in \"machine show \"*|*--full*) cat '{}/shown.json' ;; *) echo '{{\"machines\": []}}' ;; esac\n", dir.path().display());
            fs::write(dir.path().join("cozy.sh"), script).unwrap();
            let cozy = dir.path().join("cozy");
            // `install` writes it, so no process forked here meanwhile holds it open.
            assert!(Command::new("install").args(["-m", "755"]).arg(dir.path().join("cozy.sh")).arg(&cozy).status().unwrap().success());
            cozy
        };
        let machine = |gpu: Value| json!({"name": "small", "status": {"gpus": [gpu]}});
        let (whole, limited) = (machine(json!({"index": 0})), machine(json!({"index": 0, "memory_limit_bytes": 6442450944u64})));
        assert_eq!(gpu_memory_limit(&answer(whole.clone()), Some("small")).unwrap(), None);
        assert_eq!(gpu_memory_limit(&answer(limited.clone()), Some("small")).unwrap(), Some(6 << 30));
        assert!(gpu_memory_limit(&answer(json!({"name": "small", "state": "stopped"})), Some("small")).is_err());
        assert!(gpu_memory_limit(&dir.path().join("no-cozy"), Some("small")).is_err());
        // Cozy picks the machine.
        assert_eq!(gpu_memory_limit(&answer(json!({"machines": [whole.clone()]})), None).unwrap(), None);
        assert!(gpu_memory_limit(&answer(json!({"machines": [whole, limited]})), None).is_err());
    }

    /// A rewritten arm runs the rewrite Calcifer made with the case's pictures in front of it. One nothing rewrote fails: it runs
    /// nothing and saves nothing, never the raw prompt as that arm's. `cozy` here is a script that keeps the request it's given.
    #[test]
    fn a_rewritten_arm_runs_its_rewrite_or_fails() {
        use std::sync::Mutex;

        const REWRITTEN: &str = "Relight the mug in image 1 at dusk.";
        let dir = tempfile::tempdir().unwrap();
        let cache = BenchCache::open(dir.path().join("cache")).unwrap();
        let png = strassen_media::encode_png_rgb(&[90; 32 * 32 * 3], 32, 32).unwrap();
        let mut case = synthetic_test_cases().into_iter().find(|case| case.id == "edit").unwrap();
        case.ref_paths = vec![cache.put_blob_bytes(&png, "png").unwrap().1];
        let mut model = find_model_spec("flux.3-klein").unwrap();
        model.default_steps = None;
        assert!(model.has_official_pe(&case));

        fs::write(dir.path().join("out.png"), &png).unwrap();
        let sent = dir.path().join("sent.json");
        fs::write(
            dir.path().join("cozy.sh"),
            format!(
                r#"#!/bin/sh
cd "{}" || exit 1
case "$1 $2" in
  "run show") echo '{{"id": "R-1", "status": "completed"}}' ;;
  "run "*)
    while [ $# -gt 0 ]; do
      case "$1" in --input) cp "$2" sent.json ;; -o) cp out.png "$2/out.png" ;; esac
      shift
    done
    echo '{{"type": "run.completed", "run": {{"id": "R-1"}}}}' ;;
esac
"#,
                dir.path().display()
            ),
        )
        .unwrap();
        let cozy_bin = dir.path().join("cozy");
        // `install` writes it, so no process forked here meanwhile holds it open.
        assert!(Command::new("install").args(["-m", "755"]).arg(dir.path().join("cozy.sh")).arg(&cozy_bin).status().unwrap().success());

        // The mode it was asked for, and what it answers: by default a rewrite, as long as it has the picture.
        let (modes, note, staged) = (Arc::new(Mutex::new(Vec::new())), Arc::new(Mutex::new(None::<&str>)), Arc::new(Mutex::new(false)));
        let (modes_srv, note_srv) = (Arc::clone(&modes), Arc::clone(&note));
        let calcifer = LoopbackServer::start(Arc::new(move |req: &Asked| {
            let body: Value = serde_json::from_slice(&req.body).unwrap_or_default();
            let mut staged = staged.lock().unwrap();
            let said = match (req.method.as_str(), req.target.as_str()) {
                ("POST", "/v1/projects") => json!({"id": "p", "path": body["path"], "name": "p"}),
                ("PUT", _) => json!({"digest": "sha256:0", "length": 1, "media_type": "image/png"}),
                ("POST", "/v1/projects/p/imports") => {
                    *staged = body["name"] == "ref1";
                    json!({"name": body["name"], "sha256": body["source"], "field": "image", "path": "files/ref1.png"})
                }
                ("POST", "/v1/projects/p/assets") => json!({"name": body["name"], "etag": "1"}),
                ("POST", "/v1/projects/p/assets/rewrite/enhance") => {
                    modes_srv.lock().unwrap().push(body["mode"].as_str().unwrap().to_owned());
                    match note_srv.lock().unwrap().or((!*staged).then_some("it has no picture")) {
                        Some(note) => json!({"status": "skipped", "prompt": "edit <edit:ref1>", "note": note}),
                        None => json!({"status": "enhanced", "prompt": REWRITTEN}),
                    }
                }
                _ => return (404, "application/json", br#"{"code": "asset_unknown", "message": "no such asset"}"#.to_vec()),
            };
            (200, "application/json", said.to_string().into_bytes())
        }));
        let rewriter = PromptRewriter::connect(Some(calcifer.url.clone()), None, 30).unwrap();
        let bench = CozyRunner::new(CozyRunnerConfig { cozy_bin, warm_runs: 0, ..Default::default() });

        for arm in ["official", "qwen4"] {
            assert!(bench.run_case(&cache, &model, &case, arm, None).unwrap_err().to_string().contains("needs Calcifer"));
            *note.lock().unwrap() = Some("no machine has its enhancer");
            let failed = bench.run_case(&cache, &model, &case, arm, Some(&rewriter)).unwrap_err().to_string();
            assert!(failed.contains("no machine has its enhancer"), "{failed}");
            assert!(!sent.exists() && cache.list_records("cozy").unwrap().is_empty());
        }
        *note.lock().unwrap() = None;
        for arm in ["official", "qwen4"] {
            let saved = bench.run_case(&cache, &model, &case, arm, Some(&rewriter)).unwrap();
            assert_eq!((saved.status.as_str(), saved.prompt_sent.as_str(), saved.rewrite_s.is_some()), ("ok", REWRITTEN, true), "{:?}", saved.error);
            let request: Value = serde_json::from_slice(&fs::read(&sent).unwrap()).unwrap();
            assert_eq!(request["prompt"]["text"], REWRITTEN, "{request}");
            fs::remove_file(&sent).unwrap();
        }
        assert_eq!(*modes.lock().unwrap(), ["native", "qwen4", "native", "qwen4"]);

        // The rewrite would call the second picture image 1, and the run attaches the first as that.
        case.ref_paths = vec![case.ref_paths[0].clone(); 2];
        case.cozy_prompt = Some("Put the mug of <ref1> in <edit:ref2>".to_owned());
        assert!(rewriter.rewrite(&model, &case, "qwen4", None, &cache).unwrap_err().to_string().contains("another order"));
    }

    /// The seed counts up from run to run, so none is answered from memory, and the picture kept is that of the case's own seed.
    #[test]
    fn each_warm_run_has_its_own_seed_and_the_first_picture_is_kept() {
        let dir = tempfile::tempdir().unwrap();
        let cache = BenchCache::open(dir.path().join("cache")).unwrap();
        let case = synthetic_test_cases().into_iter().find(|case| case.id == "t2i").unwrap();
        let mut model = find_model_spec("flux.3-klein").unwrap();
        model.default_steps = None;
        // Each run writes a picture of its own grey and size.
        for run in 0..3u32 {
            let side = 32 + 32 * run;
            let png = strassen_media::encode_png_rgb(&vec![90 + run as u8; (side * side * 3) as usize], side, side).unwrap();
            fs::write(dir.path().join(format!("out-{run}.png")), png).unwrap();
        }
        let script = format!(
            r#"#!/bin/sh
cd "{}" || exit 1
case "$1 $2" in
  "run show") [ -e no-record ] && exit 4; echo "{{\"id\": \"$3\", \"status\": \"completed\", \"started_at_ms\": 1000, \"settled_at_ms\": 3500, \"measurements\": {{\"attribution\": {{\"stages\": {{\"encoding prompt\": {{\"total_ms\": 1250.0}}}}}}}}}}" ;;
  "run "*)
    n=$(ls sent-*.json 2>/dev/null | wc -l | tr -d ' ')
    while [ $# -gt 0 ]; do
      case "$1" in --input) cp "$2" "sent-$n.json" ;; -o) cp "out-$n.png" "$2/out.png" ;; esac
      shift
    done
    echo "{{\"type\": \"run.completed\", \"run\": {{\"id\": \"R-$n\"}}}}" ;;
esac
"#,
            dir.path().display()
        );
        fs::write(dir.path().join("cozy.sh"), script).unwrap();
        let cozy_bin = dir.path().join("cozy");
        // `install` writes it, so no process forked here meanwhile holds it open.
        assert!(Command::new("install").args(["-m", "755"]).arg(dir.path().join("cozy.sh")).arg(&cozy_bin).status().unwrap().success());

        let bench = CozyRunner::new(CozyRunnerConfig { cozy_bin, warm_runs: 2, ..Default::default() });
        let saved = bench.run_case(&cache, &model, &case, "raw", None).unwrap();
        assert_eq!((saved.status.as_str(), saved.warm_times_s.len()), ("ok", 2), "{:?}", saved.error);
        let sent = |run: u32| serde_json::from_slice::<Value>(&fs::read(dir.path().join(format!("sent-{run}.json"))).unwrap()).unwrap();
        assert_eq!([0, 1, 2].map(|run| sent(run)["seed"].as_u64().unwrap()), [case.seed, case.seed + 1, case.seed + 2]);
        let prompts = [0, 1, 2].map(|run| sent(run)["prompt"].clone());
        assert_eq!(prompts, [0, 1, 2].map(|run| json!(words::of_run(&case.prompt, run))));
        let kept = saved.metadata[words::PICTURES].as_array().unwrap().iter().map(|picture| (picture["prompt"].clone(), picture["on_machine_s"].as_f64(), picture["text_encoded_s"].as_f64()));
        assert_eq!(kept.collect::<Vec<_>>(), prompts.map(|prompt| (prompt, Some(2.5), Some(1.25))));
        assert_eq!((saved.seed, saved.run_id.as_deref(), saved.width, saved.height), (Some(case.seed), Some("R-0"), Some(32), Some(32)));
        let kept = cache.blob_abs_path(saved.output_blob.as_deref().unwrap());
        assert_eq!(fs::read(kept).unwrap(), fs::read(dir.path().join("out-0.png")).unwrap());

        // Without its record a run could be an answer from memory.
        fs::write(dir.path().join("no-record"), "").unwrap();
        let bench = CozyRunner::new(CozyRunnerConfig { refresh: true, ..bench.cfg.clone() });
        let failed = bench.run_case(&cache, &model, &case, "raw", None).unwrap();
        assert_eq!(failed.status, "failed");
        assert!(failed.error.as_deref().unwrap().contains("rendered anew"), "{:?}", failed.error);
    }

    /// The Calcifer that sends a run writes the labels, so one machine's rows can hold either: `cozy` here reads the words as typed until there's a
    /// file `labels`. A row with names isn't found again, and one with labels is, each under a key of its own. The run says in which lane it ran,
    /// which nobody asked for.
    #[test]
    fn a_row_keeps_what_its_model_read_and_one_with_names_isnt_found_again() {
        let dir = tempfile::tempdir().unwrap();
        let cache = BenchCache::open(dir.path().join("cache")).unwrap();
        let png = strassen_media::encode_png_rgb(&[90; 32 * 32 * 3], 32, 32).unwrap();
        fs::write(dir.path().join("out.png"), &png).unwrap();
        let mut case = synthetic_test_cases().into_iter().find(|case| case.id == "edit").unwrap();
        case.ref_paths = vec![cache.put_blob_bytes(&png, "png").unwrap().1];
        case.cozy_prompt = Some("Edit <edit:ref1>: a red scarf".to_owned());
        let mut model = find_model_spec("flux.3-klein").unwrap();
        model.default_steps = None;
        let script = format!(
            r#"#!/bin/sh
cd "{}" || exit 1
case "$1 $2" in
  "run show") read='Edit <edit:ref1>: a red scarf'; [ -e labels ] && read='Edit image 1: a red scarf'
    echo "{{\"id\": \"$3\", \"status\": \"completed\", \"result\": {{\"prompt\": \"$read\"}}, \"measurements\": {{\"models\": [{{\"slot\": \"model\", \"lane\": \"int8\"}}]}}}}" ;;
  "run "*)
    echo >> runs
    while [ $# -gt 0 ]; do
      case "$1" in -o) cp out.png "$2/out.png" ;; esac
      shift
    done
    echo '{{"type": "run.completed", "run": {{"id": "R-1"}}}}' ;;
esac
"#,
            dir.path().display()
        );
        fs::write(dir.path().join("cozy.sh"), script).unwrap();
        let cozy_bin = dir.path().join("cozy");
        // `install` writes it, so no process forked here meanwhile holds it open.
        assert!(Command::new("install").args(["-m", "755"]).arg(dir.path().join("cozy.sh")).arg(&cozy_bin).status().unwrap().success());
        let bench = CozyRunner::new(CozyRunnerConfig { cozy_bin, warm_runs: 0, ..Default::default() });
        let row = || bench.run_case(&cache, &model, &case, "raw", None).unwrap();
        let runs = || fs::read_to_string(dir.path().join("runs")).unwrap().lines().count();

        let typed = row();
        assert_eq!((typed.status.as_str(), typed.metadata["prompt_read"].as_str(), words::of(&typed)), ("ok", Some("Edit <edit:ref1>: a red scarf"), None), "{:?}", typed.error);
        fs::write(dir.path().join("labels"), "").unwrap();
        let labelled = row();
        assert_eq!((words::of(&labelled), labelled.lane.as_deref(), runs()), (Some("Edit image 1: a red scarf"), Some("int8"), 2));
        assert_eq!((row().cache_key == labelled.cache_key, runs()), (true, 2), "found again");
        assert_eq!(cache.list_records("cozy").unwrap().len(), 2, "the old row stays");
        assert_eq!(cache.status().unwrap().apart, 1);
    }

    struct Asked {
        method: String,
        target: String,
        body: Vec<u8>,
    }

    type Answers = Arc<dyn Fn(&Asked) -> (u16, &'static str, Vec<u8>) + Send + Sync>;

    /// A Calcifer's side of HTTP: one answer for each connection.
    struct LoopbackServer {
        url: String,
        stop: Arc<AtomicBool>,
        serving: Option<JoinHandle<()>>,
    }

    impl LoopbackServer {
        fn start(answers: Answers) -> Self {
            use std::io::{BufRead as _, BufReader, Read as _, Write as _};

            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            let stop = Arc::new(AtomicBool::new(false));
            let stopped = Arc::clone(&stop);
            let serving = thread::spawn(move || {
                for stream in listener.incoming().map_while(std::result::Result::ok) {
                    if stopped.load(Ordering::Acquire) {
                        break;
                    }
                    let mut reader = BufReader::new(stream);
                    let mut head = Vec::new();
                    while !head.ends_with(b"\r\n\r\n") && reader.read_until(b'\n', &mut head).is_ok_and(|n| n > 0) {}
                    let head = String::from_utf8(head).unwrap();
                    let mut words = head.split_whitespace().map(str::to_owned);
                    let (Some(method), Some(target)) = (words.next(), words.next()) else { continue };
                    let length = head.lines().filter_map(|line| line.split_once(':')).find(|(name, _)| name.eq_ignore_ascii_case("content-length"));
                    let mut body = vec![0; length.map_or(0, |(_, length)| length.trim().parse().unwrap())];
                    reader.read_exact(&mut body).unwrap();
                    let (status, kind, said) = answers(&Asked { method, target, body });
                    let head = format!("HTTP/1.1 {status} -\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", said.len());
                    let mut stream = reader.into_inner();
                    stream.write_all(head.as_bytes()).and_then(|()| stream.write_all(&said)).unwrap();
                }
            });
            Self { url, stop, serving: Some(serving) }
        }
    }

    impl Drop for LoopbackServer {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Release);
            let _ = std::net::TcpStream::connect(self.url.trim_start_matches("http://"));
            let _ = self.serving.take().map(JoinHandle::join);
        }
    }

    fn synthetic_test_cases() -> Vec<PromptCase> {
        vec![
            PromptCase {
                id: "t2i".to_owned(),
                title: "Synthetic T2I".to_owned(),
                category: "t2i".to_owned(),
                media_kind: "image".to_owned(),
                prompt: "synthetic test image prompt".to_owned(),
                cozy_prompt: None,
                ref_paths: Vec::new(),
                ref_roles: Vec::new(),
                seed: 42,
                width: Some(1024),
                height: Some(1024),
                aspect_ratio: Some("1:1".to_owned()),
                duration_s: None,
                expect_audio: false,
                is_human: false,
                expect_scene_change: false,
                expected_text: Vec::new(),
                expected_outputs: Vec::new(),
                item: None,
            },
            PromptCase {
                id: "poster".to_owned(),
                title: "Synthetic OCR".to_owned(),
                category: "ocr".to_owned(),
                media_kind: "image".to_owned(),
                prompt: "synthetic test poster with HELLO text".to_owned(),
                cozy_prompt: None,
                ref_paths: Vec::new(),
                ref_roles: Vec::new(),
                seed: 42,
                width: Some(1024),
                height: Some(1024),
                aspect_ratio: Some("1:1".to_owned()),
                duration_s: None,
                expect_audio: false,
                is_human: false,
                expect_scene_change: false,
                expected_text: vec!["HELLO".to_owned()],
                expected_outputs: Vec::new(),
                item: None,
            },
            PromptCase {
                id: "edit".to_owned(),
                title: "Synthetic 1-Ref Edit".to_owned(),
                category: "edit".to_owned(),
                media_kind: "image".to_owned(),
                prompt: "edit the input image".to_owned(),
                cozy_prompt: Some("edit <edit:ref1>".to_owned()),
                ref_paths: vec!["/tmp/synthetic_ref1.jpg".to_owned()],
                ref_roles: vec!["edit".to_owned()],
                seed: 42,
                width: Some(1248),
                height: Some(832),
                aspect_ratio: Some("3:2".to_owned()),
                duration_s: None,
                expect_audio: false,
                is_human: true,
                expect_scene_change: true,
                expected_text: Vec::new(),
                expected_outputs: Vec::new(),
                item: None,
            },
            PromptCase {
                id: "multi_char".to_owned(),
                title: "Synthetic 2-Ref Multi-Character".to_owned(),
                category: "multi_ref".to_owned(),
                media_kind: "image".to_owned(),
                prompt: "combine two synthetic subjects".to_owned(),
                cozy_prompt: Some("combine <ref1> and <ref2>".to_owned()),
                ref_paths: vec![
                    "/tmp/synthetic_multi1.jpg".to_owned(),
                    "/tmp/synthetic_multi2.jpg".to_owned(),
                ],
                ref_roles: vec!["ref".to_owned(), "ref".to_owned()],
                seed: 42,
                width: Some(832),
                height: Some(1248),
                aspect_ratio: Some("2:3".to_owned()),
                duration_s: None,
                expect_audio: false,
                is_human: true,
                expect_scene_change: true,
                expected_text: Vec::new(),
                expected_outputs: Vec::new(),
                item: None,
            },
            PromptCase {
                id: "same_subject".to_owned(),
                title: "Synthetic 1-Ref Character Sheet".to_owned(),
                category: "character_sheet".to_owned(),
                media_kind: "image".to_owned(),
                prompt: "character sheet of the subject".to_owned(),
                cozy_prompt: Some("character sheet of <ref1>".to_owned()),
                ref_paths: vec!["/tmp/synthetic_char1.jpg".to_owned()],
                ref_roles: vec!["ref".to_owned()],
                seed: 42,
                width: Some(896),
                height: Some(1200),
                aspect_ratio: Some("3:4".to_owned()),
                duration_s: None,
                expect_audio: false,
                is_human: true,
                expect_scene_change: true,
                expected_text: Vec::new(),
                expected_outputs: Vec::new(),
                item: None,
            },
            PromptCase {
                id: "h3_turbo_15s".to_owned(),
                title: "Synthetic 15s Video".to_owned(),
                category: "video".to_owned(),
                media_kind: "video".to_owned(),
                prompt: "synthetic test 15s video prompt".to_owned(),
                cozy_prompt: None,
                ref_paths: Vec::new(),
                ref_roles: Vec::new(),
                seed: 42,
                width: Some(1280),
                height: Some(720),
                aspect_ratio: Some("16:9".to_owned()),
                duration_s: Some(15.0),
                expect_audio: true,
                is_human: false,
                expect_scene_change: false,
                expected_text: Vec::new(),
                expected_outputs: Vec::new(),
                item: None,
            },
        ]
    }

    fn load_builtin_entrypoint(target: &str) -> Value {
        let (pkg, ep_name) = target
            .split_once('/')
            .unwrap_or_else(|| panic!("target `{target}` missing `<pkg>/<entrypoint>`"));
        let builtin = api::builtins::find(pkg).unwrap_or_else(|| {
            panic!("api::builtins::find({pkg:?}) returned None for target `{target}`")
        });
        let doc = builtin.interface_value();
        api::interface::entrypoint(&doc, ep_name)
            .unwrap_or_else(|| {
                panic!(
                    "entrypoint `{ep_name}` not found in builtin `{pkg}` for target `{target}`"
                )
            })
            .clone()
    }

    #[test]
    fn default_model_specs_and_payloads_match_api_builtin_schemas() {

        let cases = synthetic_test_cases();
        let t2i_case = cases.iter().find(|c| c.id == "t2i").unwrap();
        let poster_case = cases.iter().find(|c| c.id == "poster").unwrap();
        let edit_case = cases.iter().find(|c| c.id == "edit").unwrap();
        let multi_case = cases.iter().find(|c| c.id == "multi_char").unwrap();
        let same_subject_case = cases.iter().find(|c| c.id == "same_subject").unwrap();
        let h3_case = cases.iter().find(|c| c.id == "h3_turbo_15s").unwrap();
        let orbit_case = PromptCase {
            id: "orbit".to_owned(),
            title: "Orbit 360".to_owned(),
            category: "video".to_owned(),
            media_kind: "video".to_owned(),
            prompt: "Clockwise 360 orbit around <ref1>.".to_owned(),
            cozy_prompt: Some("Clockwise 360 orbit around <ref1>.".to_owned()),
            ref_paths: vec!["/tmp/synthetic_ref.png".to_owned()],
            ref_roles: vec!["ref".to_owned()],
            seed: 42,
            width: None,
            height: None,
            aspect_ratio: Some("16:9".to_owned()),
            duration_s: None,
            expect_audio: false,
            is_human: false,
            expect_scene_change: false,
            expected_text: Vec::new(),
            expected_outputs: Vec::new(),
            item: None,
        };
        let video_case = PromptCase {
            id: "upscale_video".to_owned(),
            ref_paths: vec!["/tmp/synthetic.mp4".to_owned()],
            ..orbit_case.clone()
        };
        let ask_case = PromptCase {
            id: "ask".to_owned(),
            title: "LLM Ask".to_owned(),
            category: "text".to_owned(),
            media_kind: "text".to_owned(),
            prompt: "Summarize the scene in one sentence.".to_owned(),
            cozy_prompt: None,
            ref_paths: Vec::new(),
            ref_roles: Vec::new(),
            seed: 42,
            width: None,
            height: None,
            aspect_ratio: None,
            duration_s: None,
            expect_audio: false,
            is_human: false,
            expect_scene_change: false,
            expected_text: Vec::new(),
            expected_outputs: Vec::new(),
            item: None,
        };

        let expected_servable: Vec<String> = api::builtins::all()
            .iter()
            .filter(|b| b.servable().is_ok() && !b.spec.slots.is_empty() && !b.tools().is_empty())
            .map(api::builtins::BuiltinPackage::shown)
            .collect();
        let specs = default_model_specs();
        let spec_ids: Vec<String> = specs.iter().map(|s| s.id.clone()).collect();
        assert_eq!(
            spec_ids, expected_servable,
            "default_model_specs must match active servable model packages 1-to-1"
        );

        for spec in specs {
            // 1. Every declared target (`cozy_target` and optional `cozy_edit_target`) must map
            //    to an active servable `api::builtins` package and entrypoint with matching
            //    result modality and valid `extra_cozy_fields`.
            let mut targets = vec![spec.cozy_target.as_str()];
            if let Some(ref edit) = spec.cozy_edit_target
                && edit != &spec.cozy_target
            {
                targets.push(edit.as_str());
            }

            for target in targets {
                let ep = load_builtin_entrypoint(target);
                let res_fields: Vec<&str> = ep["result"]["fields"]
                    .as_array()
                    .expect("result.fields")
                    .iter()
                    .filter_map(|f| f["name"].as_str())
                    .collect();
                match spec.media_kind.as_str() {
                    "image" => assert!(
                        res_fields.contains(&"image"),
                        "image model `{}` target `{target}` missing `image` result field: {res_fields:?}",
                        spec.id
                    ),
                    "video" => assert!(
                        res_fields.contains(&"video"),
                        "video model `{}` target `{target}` missing `video` result field: {res_fields:?}",
                        spec.id
                    ),
                    "text" => assert!(
                        res_fields.contains(&"text")
                            || res_fields.contains(&"texts")
                            || res_fields.contains(&"prompt"),
                        "text model `{}` target `{target}` missing `text`/`texts`/`prompt` result field: {res_fields:?}",
                        spec.id
                    ),
                    other => panic!("unexpected media_kind `{other}` on model `{}`", spec.id),
                }

                let allowed_fields: Vec<&str> = ep["request"]["fields"]
                    .as_array()
                    .expect("request.fields")
                    .iter()
                    .filter_map(|f| f["name"].as_str())
                    .collect();
                for extra_key in spec.extra_cozy_fields.keys() {
                    assert!(
                        allowed_fields.contains(&extra_key.as_str()),
                        "model `{}` (`{target}`) extra_cozy_fields key `{extra_key}` not in builtin schema {allowed_fields:?}",
                        spec.id
                    );
                }
            }

            // 2. Build representative payloads across all canonical cases & arms, validating
            //    every emitted key, every required field, prompt placement, reference binding,
            //    and literal/range constraints.
            let sample_cases: Vec<&PromptCase> = match (spec.media_kind.as_str(), spec.supports_qwen4_pe) {
                ("text", _) => vec![&ask_case],
                ("video", _) if spec.id == "orbit" => vec![&orbit_case],
                ("video", false) => vec![&video_case],
                ("video", _) => vec![h3_case],
                ("image", false) => vec![edit_case],
                ("image", true) if spec.cozy_edit_target.is_some() => {
                    vec![t2i_case, poster_case, edit_case, multi_case, same_subject_case]
                }
                _ => vec![t2i_case, poster_case],
            };

            for case in &sample_cases {
                let target = spec.cozy_target_for_case(case);
                let ep = load_builtin_entrypoint(target);
                let req_fields_json = ep["request"]["fields"].as_array().expect("request.fields");
                let allowed_fields: Vec<&str> = req_fields_json
                    .iter()
                    .filter_map(|f| f["name"].as_str())
                    .collect();
                let required_fields: Vec<&str> = req_fields_json
                    .iter()
                    .filter(|f| !matches!(f["wire"].as_str(), Some("optional" | "omissible")))
                    .filter_map(|f| f["name"].as_str())
                    .collect();
                let has_prompt_type = req_fields_json.iter().any(|f| {
                    f["type"].get("prompt").is_some()
                        || f["type"]
                            .pointer("/list/fields")
                            .and_then(Value::as_array)
                            .is_some_and(|subs| {
                                subs.iter().any(|s| s["type"].get("prompt").is_some())
                            })
                });
                let mp_literals = req_fields_json
                    .iter()
                    .find(|f| f["name"].as_str() == Some("megapixels"))
                    .and_then(|f| f["type"].get("literal"))
                    .and_then(Value::as_array);

                let prompt_sent = case.cozy_prompt.as_deref().unwrap_or(&case.prompt);
                for arm in ["raw", "official", "qwen4"] {
                    let payload = build_cozy_bench_payload(&spec, case, prompt_sent);
                    let obj = payload.as_object().expect("payload object");

                    for &req in &required_fields {
                        assert!(
                            obj.contains_key(req),
                            "model `{}` (`{target}`) arm `{arm}` case `{}` missing required field `{req}`: {payload}",
                            spec.id,
                            case.id
                        );
                    }

                    for key in obj.keys() {
                        assert!(
                            allowed_fields.contains(&key.as_str()),
                            "model `{}` (`{target}`) arm `{arm}` case `{}` emitted undeclared field `{key}` not in {allowed_fields:?}: {payload}",
                            spec.id,
                            case.id
                        );
                    }

                    // Helper to extract the prompt text & optional inline references from either a
                    // plain string prompt or a structured `{ text, references }` prompt object.
                    fn extract_prompt(val: Option<&Value>) -> (Option<&str>, Option<&Vec<Value>>) {
                        match val {
                            Some(Value::String(s)) => (Some(s.as_str()), None),
                            Some(Value::Object(m)) => (
                                m.get("text").and_then(Value::as_str),
                                m.get("references").and_then(Value::as_array),
                            ),
                            _ => (None, None),
                        }
                    }

                    for retired in ["instructions", "summary", "beats", "soundscape", "music"] {
                        assert!(
                            !obj.contains_key(retired),
                            "model `{}` (`{target}`) must NOT emit retired field `{retired}`: {payload}",
                            spec.id
                        );
                    }

                    // Verify prompt text is ALWAYS placed into the callable's declared `prompt` field.
                    let prompt_refs = if allowed_fields.contains(&"prompt") {
                        let (txt, refs) = extract_prompt(obj.get("prompt"));
                        assert_eq!(
                            txt,
                            Some(prompt_sent),
                            "model `{}` (`{target}`) must place prompt into `prompt`",
                            spec.id
                        );
                        refs
                    } else {
                        None
                    };

                    // Verify reference images are bound inline inside the structured prompt object
                    // for edit / multi_char / same_subject cases (paired with `--file refN=<path>`).
                    if !case.ref_paths.is_empty() && has_prompt_type {
                        let refs = prompt_refs.unwrap_or_else(|| {
                            panic!(
                                "model `{}` (`{target}`) case `{}` missing inline prompt `references`: {payload}",
                                spec.id, case.id
                            )
                        });
                        assert_eq!(
                            refs.len(),
                            case.ref_paths.len(),
                            "model `{}` (`{target}`) case `{}` reference count mismatch",
                            spec.id,
                            case.id
                        );
                        for idx in 0..case.ref_paths.len() {
                            let expected_key = format!("ref{}", idx + 1);
                            assert_eq!(refs[idx]["key"].as_str(), Some(expected_key.as_str()));
                            assert_eq!(refs[idx]["type"].as_str(), Some("image"));
                            assert_eq!(refs[idx]["file"].as_str(), Some(expected_key.as_str()));
                        }
                    }

                    if let (Some(lits), Some(mp_val)) = (mp_literals, obj.get("megapixels")) {
                        assert!(
                            lits.contains(mp_val),
                            "model `{}` (`{target}`) emitted megapixels={mp_val} not in schema literal {lits:?}",
                            spec.id
                        );
                    }
                    if spec.id == "minimax-h3-image"
                        && let Some(mp) = obj.get("megapixels").and_then(Value::as_f64)
                    {
                        assert!(
                            (4.0..=20.0).contains(&mp),
                            "minimax-h3-image megapixels={mp} must be in [4.0, 20.0]"
                        );
                    }
                    if spec.id == "p-h3-image"
                        && let Some(mp) = obj.get("megapixels").and_then(Value::as_f64)
                    {
                        assert!(
                            (1.0..=16.0).contains(&mp),
                            "p-h3-image megapixels={mp} must be in [1.0, 16.0]"
                        );
                    }
                }
            }

            // Guard against silent empty-prompt collapse across distinct cases (`t2i` vs `poster`).
            if spec.media_kind == "image" && spec.supports_qwen4_pe {
                let p_t2i = build_cozy_bench_payload(&spec, t2i_case, &t2i_case.prompt);
                let p_poster =
                    build_cozy_bench_payload(&spec, poster_case, &poster_case.prompt);
                assert_ne!(
                    p_t2i, p_poster,
                    "model `{}` must emit distinct payloads for `t2i` vs `poster`",
                    spec.id
                );
            }
        }
    }

    #[test]
    fn qwen_image_bench_reads_terminal_identity_and_actual_steps() {
        let events = concat!(
            "{\"type\":\"run.log\",\"text\":\"run-00000000\"}\n",
            "{\"type\":\"run.completed\",\"run\":{\"id\":\"run-11223344\"}}\n"
        );
        assert_eq!(completion_id(events).as_deref(), Some("run-11223344"));
        assert_eq!(receipt_steps(&json!({"metadata":{"steps":40},"result":{"steps":4}})), Some(4));
        assert_eq!(receipt_steps(&json!({"request":{"steps":40},"metadata":{"steps":40}})), None);
        let report = json!({"measurements":{"memory":{"driver":[
            {"peak_bytes":1048576},{"peak_bytes":3145728}
        ]}}});
        assert_eq!(KernelTelemetry::extract_from_run_show(&report).peak_vram_mib, Some(3.0));
        assert_eq!(receipt_steps(&json!({"result":{"steps":4294967297u64}})), None);
    }

    #[test]
    fn qwen_image_bench_selects_the_same_base_schedule_as_comfy() {
        let spec = find_model_spec("qwen-image-2").unwrap();
        assert_eq!(spec.default_steps, Some(40));
        for case in synthetic_test_cases().iter().filter(|c| c.id == "t2i" || c.id == "edit") {
            let request = build_cozy_bench_payload(&spec, case, &case.prompt);
            assert_eq!(request["turbo"], json!(false), "must override the public turbo default");
            assert!(request.get("steps").is_none(), "the public tool selects steps by preset");
        }
    }

    #[test]
    fn all_diffusion_models_enforce_observed_receipt_steps_and_fresh_non_memoized_runs() {
        for (model_id, expected, wrong) in [
            ("qwen-image-2", 40, 4),
            ("flux.3-klein", 16, 4),
            ("minimax-h3-image", 6, 40),
            ("p-h3-image", 8, 6),
        ] {
            let spec = find_model_spec(model_id).unwrap();
            assert_eq!(spec.default_steps, Some(expected));

            // Matching receipt steps pass; mismatched or missing receipt steps fail loudly.
            assert!(verify_observed_steps(model_id, spec.default_steps, Some(expected)).is_ok());
            let err_wrong =
                verify_observed_steps(model_id, spec.default_steps, Some(wrong)).unwrap_err();
            assert!(
                err_wrong.contains(model_id) && err_wrong.contains(&format!("{expected}-step")),
                "unexpected mismatch error: {err_wrong}"
            );
            assert!(verify_observed_steps(model_id, spec.default_steps, None).is_err());

            // Cache rows lacking observed_steps or recording mismatched steps are invalidated.
            let empty_meta = BTreeMap::new();
            assert!(!cached_metadata_matches_expected_steps(
                &empty_meta,
                spec.default_steps
            ));
            let wrong_meta = BTreeMap::from([("observed_steps".into(), json!(wrong))]);
            assert!(!cached_metadata_matches_expected_steps(
                &wrong_meta,
                spec.default_steps
            ));
            let ok_meta = BTreeMap::from([("observed_steps".into(), json!(expected))]);
            assert!(cached_metadata_matches_expected_steps(
                &ok_meta,
                spec.default_steps
            ));

            // Memoized, mismatched-id, or incomplete receipts are rejected for every model.
            assert!(
                verify_fresh_completed_receipt(
                    model_id,
                    "run-1",
                    &json!({"id": "run-1", "status": "completed", "memo": {"memoized": false}})
                )
                .is_ok()
            );
            assert!(
                verify_fresh_completed_receipt(
                    model_id,
                    "run-1",
                    &json!({"id": "run-1", "status": "completed", "memo": {"memoized": true}})
                )
                .is_err()
            );
            assert!(
                verify_fresh_completed_receipt(
                    model_id,
                    "run-1",
                    &json!({"id": "run-other", "status": "completed"})
                )
                .is_err()
            );
            assert!(
                verify_fresh_completed_receipt(
                    model_id,
                    "run-1",
                    &json!({"id": "run-1", "status": "failed"})
                )
                .is_err()
            );
        }

        // Non-fixed-step models (default_steps == None) remain allowed without forcing a fixed count.
        let h3 = find_model_spec("minimax-h3").unwrap();
        assert_eq!(h3.default_steps, None);
        assert!(verify_observed_steps(&h3.id, h3.default_steps, None).is_ok());
        assert!(verify_observed_steps(&h3.id, h3.default_steps, Some(8)).is_ok());
        assert!(cached_metadata_matches_expected_steps(&BTreeMap::new(), h3.default_steps));
    }

    #[test]
    fn live_benchmark_targets_and_payloads_match_builtins() {
        let cases = synthetic_test_cases();
        let t2i = cases.iter().find(|c| c.id == "t2i").unwrap();
        let edit = cases.iter().find(|c| c.id == "edit").unwrap();
        let h3_case = cases.iter().find(|c| c.id == "h3_turbo_15s").unwrap();

        // 1. minimax-h3-image & p-h3-image resolve to their dedicated packages and use `prompt`.
        let h3_img = find_model_spec("minimax-h3-image").unwrap();
        assert_eq!(h3_img.cozy_target, "minimax-h3-image/generate");
        assert_eq!(
            h3_img.cozy_edit_target.as_deref(),
            Some("minimax-h3-image/generate")
        );
        let h3_img_payload = build_cozy_bench_payload(&h3_img, t2i, &t2i.prompt);
        assert_eq!(h3_img_payload["prompt"], json!(t2i.prompt));
        assert!(h3_img_payload.get("instructions").is_none());
        assert!(h3_img_payload.get("width").is_none());
        assert!(h3_img_payload.get("height").is_none());
        assert!(h3_img_payload.get("steps").is_none());
        assert_eq!(h3_img_payload["megapixels"], json!(4.0));

        let ph3 = find_model_spec("p-h3-image").unwrap();
        assert_eq!(ph3.cozy_target, "p-h3-image/generate");
        assert_eq!(ph3.cozy_edit_target.as_deref(), Some("p-h3-image/generate"));
        let ph3_payload = build_cozy_bench_payload(&ph3, t2i, &t2i.prompt);
        assert_eq!(ph3_payload["prompt"], json!(t2i.prompt));
        assert!(ph3_payload.get("instructions").is_none());

        // 2. flux.3-klein (via both canonical ID and alias) uses `prompt` + inline references + `aspect_ratio` + literal `megapixels`.
        let klein = find_model_spec("flux-3-klein").unwrap();
        assert_eq!(klein.id, "flux.3-klein");
        assert_eq!(klein.default_steps, Some(16));
        let klein_payload = build_cozy_bench_payload(&klein, edit, edit.cozy_prompt.as_deref().unwrap());
        assert_eq!(
            klein_payload["prompt"]["text"],
            json!(edit.cozy_prompt.as_deref().unwrap())
        );
        assert_eq!(klein_payload["prompt"]["references"][0]["key"], json!("ref1"));
        assert_eq!(klein_payload["prompt"]["references"][0]["file"], json!("ref1"));
        assert_eq!(klein_payload["prompt"]["references"][0]["type"], json!("image"));
        assert_eq!(klein_payload["prompt"]["references"][0]["role"], json!("edit"));
        assert!(klein_payload.get("references").is_none());
        assert_eq!(klein_payload["aspect_ratio"], json!("3:2"));
        assert_eq!(klein_payload["megapixels"], json!(1));
        assert!(klein_payload.get("instructions").is_none());
        assert!(klein_payload.get("width").is_none());
        assert!(klein_payload.get("height").is_none());
        assert!(klein_payload.get("steps").is_none());
        assert!(klein_payload.get("prompt_upsampling").is_none());
        assert!(klein_payload.get("image").is_none());
        assert!(klein_payload.get("images").is_none());
        assert!(is_unavailable_lane_error(
            "Run X failed [model_resolution_failed]: REF_NOT_FOUND: POST https://tensorhub.com/v1/models/grants: not_found: black-forest-labs/flux-3-klein@0.1.0 has no lane fp8"
        ));

        // 3. minimax-h3 resolves to `minimax-h3/generate` with single-field `prompt` + `duration_s` + `aspect_ratio` + `seed`.
        let h3_vid = find_model_spec("minimax-h3").unwrap();
        assert_eq!(h3_vid.cozy_target, "minimax-h3/generate");
        let h3_vid_payload = build_cozy_bench_payload(&h3_vid, h3_case, &h3_case.prompt);
        assert_eq!(h3_vid_payload["prompt"], json!(h3_case.prompt));
        assert_eq!(h3_vid_payload["duration_s"], json!(15));
        assert_eq!(h3_vid_payload["aspect_ratio"], json!("16:9"));
        assert_eq!(h3_vid_payload["seed"], json!(42));
        assert_eq!(h3_vid_payload["turbo"], json!(true));
        assert!(h3_vid_payload.get("summary").is_none());
        assert!(h3_vid_payload.get("beats").is_none());
        assert!(h3_vid_payload.get("soundscape").is_none());
        assert!(h3_vid_payload.get("music").is_none());
        assert!(h3_vid_payload.get("instructions").is_none());
        assert!(h3_vid_payload.get("duration").is_none());
        assert!(h3_vid_payload.get("width").is_none());
        assert!(h3_vid_payload.get("height").is_none());

        // 4. The utility image tool (`birefnet`) emits only `image`
        //    (no prompt/seed) and never declares `cozy_edit_target`.
        let birefnet = find_model_spec("birefnet").unwrap();
        assert!(birefnet.cozy_edit_target.is_none());
        let biref_payload = build_cozy_bench_payload(&birefnet, edit, "");
        assert_eq!(biref_payload, json!({ "image": edit.ref_paths[0] }));

        // Promptless video restoration utilities (`relayvsr`, `seedvr2`) resolve via aliases and
        // emit `video` without `prompt`.
        let vsr_case = PromptCase {
            id: "vsr".to_owned(),
            title: "Video Upscale".to_owned(),
            category: "video".to_owned(),
            media_kind: "video".to_owned(),
            prompt: String::new(),
            cozy_prompt: None,
            ref_paths: vec!["/tmp/synthetic_video.mp4".to_owned()],
            ref_roles: Vec::new(),
            seed: 42,
            width: None,
            height: None,
            aspect_ratio: Some("16:9".to_owned()),
            duration_s: None,
            expect_audio: false,
            is_human: false,
            expect_scene_change: false,
            expected_text: Vec::new(),
            expected_outputs: Vec::new(),
            item: None,
        };
        for (alias, canonical, expected_target) in [
            ("relay-vsr", "relayvsr", "relayvsr/upscale"),
            ("seedvr2-7b", "seedvr2", "seedvr2/upscale"),
        ] {
            let vsr = find_model_spec(alias).unwrap();
            assert_eq!(vsr.id, canonical);
            assert_eq!(vsr.cozy_target, expected_target);
            assert!(!vsr.supports_qwen4_pe);
            let vsr_payload = build_cozy_bench_payload(&vsr, &vsr_case, "");
            assert_eq!(vsr_payload["video"], json!("/tmp/synthetic_video.mp4"));
            assert!(vsr_payload.get("prompt").is_none());
        }

        // 5. Active LLM models (`qwen3`, `qwen3.5`, `qwen4`) resolve and emit valid `ask` payloads
        //    for both text-only and image-bearing cases (`images`, never `references`).
        for llm_id in ["qwen3", "qwen3.5", "qwen4", "qwen-4"] {
            let llm = find_model_spec(llm_id).unwrap();
            assert_eq!(llm.media_kind, "text");
            let llm_payload = build_cozy_bench_payload(&llm, t2i, &t2i.prompt);
            assert_eq!(llm_payload["prompt"], json!(t2i.prompt));
            assert_eq!(llm_payload["seed"], json!(42));
            assert!(llm_payload.get("megapixels").is_none());

            let llm_img_payload = build_cozy_bench_payload(&llm, edit, "Describe this image.");
            assert_eq!(llm_img_payload["prompt"], json!("Describe this image."));
            assert_eq!(llm_img_payload["images"], json!(edit.ref_paths));
            assert!(llm_img_payload.get("references").is_none());
        }

        // 6. 8-bit vs 8-bit parity & ComfyUI cell gating (T2I-only recipes never accept edit/ref cases).
        for int8_id in ["qwen-image-2", "minimax-h3-image", "p-h3-image", "minimax-h3"] {
            let m = find_model_spec(int8_id).unwrap();
            assert_eq!(m.target_lane.as_deref(), Some("int8"), "{int8_id} target_lane");
            assert_eq!(
                m.comfy_weight_dtype.as_deref(),
                Some("int8_convrot"),
                "{int8_id} comfy_weight_dtype"
            );
        }
        assert!(ph3.supports_comfyui_case("t2i"));
        assert!(ph3.supports_comfyui_case("perf_p_h3_image"));
        assert!(!ph3.supports_comfyui_case("edit"));
        assert!(!ph3.supports_comfyui_case("multi_char"));
        assert!(!ph3.supports_comfyui_case("same_subject"));
        assert!(h3_img.supports_comfyui_case("t2i"));
        assert!(!h3_img.supports_comfyui_case("edit"));
        assert!(klein.comfyui_cells.is_empty());

        // 7. Our arm makes the size that the case asks of ComfyUI, up to the model's own limit.
        for (id, asked, sent) in [
            ("qwen-image-2", (1024, 1024), 1.0),
            ("qwen-image-2", (2048, 2048), 4.0),
            ("qwen-image-2", (4096, 4096), 16.0),
            ("qwen-image-2", (8192, 8192), 16.0),
            ("minimax-h3-image", (2048, 2048), 4.0),
            ("p-h3-image", (2048, 2048), 4.0),
        ] {
            let case = PromptCase { width: Some(asked.0), height: Some(asked.1), ..t2i.clone() };
            let payload = build_cozy_bench_payload(&find_model_spec(id).unwrap(), &case, &case.prompt);
            assert_eq!(payload["megapixels"], json!(sent), "{id} {asked:?}");
        }
        // What ComfyUI is asked for. H3-Image makes no less than 4 MP; these are the sizes of pictures it made of such cases.
        for (id, asked, made) in [
            ("minimax-h3-image", (1024, 1024), (2048, 2048)),
            ("minimax-h3-image", (1248, 832), (2496, 1664)),
            ("minimax-h3-image", (832, 1248), (1664, 2496)),
            ("minimax-h3-image", (896, 1200), (1760, 2368)),
            ("minimax-h3-image", (2048, 2048), (2048, 2048)),
            ("p-h3-image", (1024, 1024), (1024, 1024)),
            ("qwen-image-2", (1024, 1024), (1024, 1024)),
            ("qwen-image-2", (896, 1200), (896, 1200)),
        ] {
            let case = PromptCase { width: Some(asked.0), height: Some(asked.1), ..t2i.clone() };
            let ours = at_our_size(&find_model_spec(id).unwrap(), &case);
            assert_eq!((ours.width, ours.height), (Some(made.0), Some(made.1)), "{id} {asked:?}");
        }
        // Of all models only that one can't make the usual square.
        let square = PromptCase { width: Some(1024), height: Some(1024), ..t2i.clone() };
        let others: Vec<_> = default_model_specs().into_iter().filter(|model| at_our_size(model, &square).width != Some(1024)).map(|model| model.id).collect();
        assert_eq!(others, ["minimax-h3-image"]);

        // 8. Text receipt output extraction handles `result.texts`, `result.text`, `result.prompt`,
        //    and export files without mistaking echoed top-level input `prompt` for output.
        let tmp_txt = tempfile::tempdir().unwrap();
        assert_eq!(
            extract_text_output(Some(&json!({"result": {"texts": ["hello", "world"]}})), tmp_txt.path()).as_deref(),
            Some("hello\nworld")
        );
        assert_eq!(
            extract_text_output(Some(&json!({"result": {"text": "answer"}})), tmp_txt.path()).as_deref(),
            Some("answer")
        );
        assert_eq!(
            extract_text_output(
                Some(&json!({"prompt": "input", "result": {"texts": ["answer"]}})),
                tmp_txt.path()
            )
            .as_deref(),
            Some("answer")
        );
        assert_eq!(
            extract_text_output(
                Some(&json!({"result": {"prompt": "enhanced prompt"}})),
                tmp_txt.path()
            )
            .as_deref(),
            Some("enhanced prompt")
        );
        assert!(
            extract_text_output(Some(&json!({"prompt": "input"})), tmp_txt.path()).is_none(),
            "bare top-level echoed input prompt must not be treated as text output"
        );
        assert!(extract_text_output(None, tmp_txt.path()).is_none());

        // 9. Rewrite target field lookup matches builtin schemas.
        assert_eq!(primary_prompt_field_for_target("flux.3-klein/image"), "prompt");
        assert_eq!(primary_prompt_field_for_target("qwen-image-2/image"), "prompt");
        assert_eq!(
            primary_prompt_field_for_target("minimax-h3-image/generate"),
            "prompt"
        );
        assert_eq!(
            primary_prompt_field_for_target("p-h3-image/generate"),
            "prompt"
        );
        assert_eq!(
            primary_prompt_field_for_target("minimax-h3/generate"),
            "prompt"
        );
    }

    #[test]
    fn extract_gpu_sku_from_machine_show_json() {
        assert_eq!(
            extract_gpu_sku_from_machine_json(&json!({
                "rental": { "sku": "h100-sxm5-80gb", "accelerator": "H100" }
            })),
            Some("h100-sxm5-80gb".to_owned())
        );
        assert_eq!(
            extract_gpu_sku_from_machine_json(&json!({
                "status": { "gpus": [{ "name": "NVIDIA GeForce RTX 5090" }] }
            })),
            Some("rtx-5090".to_owned())
        );
        assert_eq!(
            extract_gpu_sku_from_machine_json(&json!({
                "status": { "gpus": [{ "name": "NVIDIA H100 80GB HBM3" }] }
            })),
            Some("h100-sxm5-80gb".to_owned())
        );
        assert_eq!(
            extract_gpu_sku_from_machine_json(&json!({
                "rental": { "accelerator": "NVIDIA B200" }
            })),
            Some("b200".to_owned())
        );
    }

    #[test]
    fn extract_machine_info_and_resolve_rc_version_handles_semver_tags_and_build_shas() {
        let info = extract_machine_info_from_json(&json!({
            "rental": { "sku": "h100-sxm5-80gb" },
            "status": {
                "version": "0.29.0-dev+gd3a30e9e",
                "commit": "d3a30e9e11223344556677889900aabbccddeeff",
                "gpus": [{ "name": "NVIDIA H100 80GB HBM3" }]
            }
        }));
        assert_eq!(info.gpu_sku.as_deref(), Some("h100-sxm5-80gb"));
        assert_eq!(info.version.as_deref(), Some("0.29.0-dev+gd3a30e9e"));
        assert_eq!(
            info.commit.as_deref(),
            Some("d3a30e9e11223344556677889900aabbccddeeff")
        );

        // Auto-detect with matching git RC tag produces `0.29.0-rc.1+<sha8>`.
        assert_eq!(
            resolve_rc_version(None, Some(&info), None, Some("v0.29.0-rc.1")),
            Some("0.29.0-rc.1+d3a30e9e".to_owned())
        );
        // Auto-detect without git tag preserves pod's `0.29.0-dev+gd3a30e9e`.
        assert_eq!(
            resolve_rc_version(None, Some(&info), None, None),
            Some("0.29.0-dev+gd3a30e9e".to_owned())
        );
        // Explicit `--version 0.29.0-rc.1` with pod commit attaches `+<sha8>`.
        assert_eq!(
            resolve_rc_version(Some("0.29.0-rc.1"), Some(&info), None, None),
            Some("0.29.0-rc.1+d3a30e9e".to_owned())
        );
        // Explicit `--version 0.29.0-rc.1+d3a30e9e` stays verbatim.
        assert_eq!(
            resolve_rc_version(Some("0.29.0-rc.1+d3a30e9e"), Some(&info), None, None),
            Some("0.29.0-rc.1+d3a30e9e".to_owned())
        );
        // Explicit final release `--version 0.29.0` does not append `+<sha8>`.
        assert_eq!(
            resolve_rc_version(Some("0.29.0"), Some(&info), None, None),
            Some("0.29.0".to_owned())
        );
        // Pod missing `status.commit` still extracts short SHA from `+gedbeb60e`.
        let info_no_commit = extract_machine_info_from_json(&json!({
            "status": { "version": "0.29.0-dev+gedbeb60e" }
        }));
        assert_eq!(info_no_commit.commit.as_deref(), Some("edbeb60e"));
        assert_eq!(
            resolve_rc_version(None, Some(&info_no_commit), None, None),
            Some("0.29.0-dev+gedbeb60e".to_owned())
        );
        // Bare prerelease `0.29.0-dev` + commit attaches `+<sha8>`.
        let info_bare_dev = extract_machine_info_from_json(&json!({
            "status": { "version": "0.29.0-dev", "commit": "edbeb60e99887766" }
        }));
        assert_eq!(
            resolve_rc_version(None, Some(&info_bare_dev), None, None),
            Some("0.29.0-dev+edbeb60e".to_owned())
        );
    }

    #[test]
    fn consecutive_failure_guard_aborts_at_threshold_resets_on_success_and_honors_zero_disable() {
        // Default threshold = 2: first failure allowed, second consecutive failure aborts with exact reason
        let mut guard = ConsecutiveFailureGuard::new(DEFAULT_MAX_CONSECUTIVE_FAILURES, "cozy");
        assert!(guard.record_failure("fibo-2/t2i", "timeout").is_ok());
        assert_eq!(guard.consecutive_failures(), 1);
        // Success resets streak
        guard.record_success();
        assert_eq!(guard.consecutive_failures(), 0);
        // Two consecutive failures trigger abort
        assert!(guard.record_failure("flux-2/t2i", "cuda error").is_ok());
        let err = guard
            .record_failure("qwen-image-2/edit", "missing checkpoint")
            .expect_err("2nd consecutive failure must abort");
        let msg = err.to_string();
        assert!(msg.contains("cozy") && msg.contains("2 consecutive failure"));
        assert!(msg.contains("qwen-image-2/edit") && msg.contains("missing checkpoint"));
        assert_eq!(guard.total_failures(), 3);

        // `0` disables abort-early
        let mut disabled = ConsecutiveFailureGuard::new(0, "comfyui");
        for i in 0..10 {
            assert!(disabled.record_failure(&format!("cell_{i}"), "boom").is_ok());
        }
        assert_eq!(disabled.consecutive_failures(), 10);

        // Fatal preflight errors are always flagged
        assert!(is_fatal_preflight_error(&EvalError::Manifest(
            "missing ref".into()
        )));
        assert!(is_fatal_preflight_error(&EvalError::Runner(
            "FATAL PREFLIGHT: GPU not idle".into()
        )));
        assert!(!is_fatal_preflight_error(&EvalError::Runner(
            "transient timeout".into()
        )));
    }
}
