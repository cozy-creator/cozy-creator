//! Benchmark runners:
//! - [`CozyRunner`]: executes real `cozy run` jobs with `COZY_HOME` unset on disposable scratch
//!   projects, parses `cozy run show <id> --full --json` for [`KernelTelemetry`], and records
//!   cold + N warm latencies.
//! - [`PromptRewriter`]: calls Calcifer `POST /v1/projects/{id}/rewrite` (SSE) for `"default"`
//!   (Qwen-4) and `"native"` (Official PE), measuring rewrite latency.
//! - [`FalRunner`]: calls `https://fal.run/{endpoint}` using `FAL_API_KEY` from the environment
//!   or an explicit `--fal-key-file` (never printed or logged), handling HTTP 410 cleanly.
//! - [`PodManager`] & [`RentedPod`]: safe GPU rental lifecycle via `cozy machine rent --json`
//!   availability probe, pre-rent announcement, graceful `"unavailable"` handling, background
//!   `cozy machine keepalive` thread, and guaranteed RAII `Drop` teardown (`cozy machine end <pod> -y`).
//! - [`ComfyRunner`]: probes ComfyUI git SHA + `custom_nodes` + `comfy_kitchen` + `torch` via
//!   `cozy machine ssh` FIRST, skips execution on cache hit, and retries `--lowvram` / `--novram`
//!   on OOM for 12–16 GiB GPUs.

use std::collections::BTreeMap;
use std::fs;
use std::future::Future;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use api::calcifer::{
    PROCESS_HEADER as CALCIFER_PROCESS_HEADER,
    project::{Open as CalciferProjectOpen, Opened as CalciferProjectOpened},
};
use base64::Engine as _;
use jiff::Timestamp;
use serde_json::{Map, Value, json};
use strassen_media::decode_image_file_rgb;

use super::cache::{BenchCache, comfy_cache_key, cozy_kernel_cache_key, fal_cache_key};
use super::schema::{
    CacheRecord, GpuProfile, KernelTelemetry, ModelBenchSpec, PromptCase, compare_semver_versions,
    find_kernel_setting, gpu_profile, normalize_gpu_id, normalize_kernel_setting_id,
};
use crate::prompt_expander::{
    discover_calcifer_holder, parse_calcifer_rewrite_sse_detailed, percent_encode_path_segment,
};
use crate::runner::{find_exported_image, find_exported_video};
use crate::{EvalError, Result};

/// Default ComfyUI installation path on rented GPU pods.
pub const DEFAULT_POD_COMFY_DIR: &str = "/var/tmp/cozy-bench-comfy";

/// Run an async future synchronously without panicking if already inside a Tokio runtime.
fn run_async<F, T>(fut: F) -> Result<T>
where
    F: Future<Output = Result<T>> + Send + 'static,
    T: Send + 'static,
{
    let exec = || -> Result<T> {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| EvalError::Runner(format!("tokio runtime init failed: {e}")))?;
        rt.block_on(fut)
    };
    if tokio::runtime::Handle::try_current().is_ok() {
        thread::spawn(exec)
            .join()
            .map_err(|_| EvalError::Runner("async worker thread panicked".into()))?
    } else {
        exec()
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
// PromptRewriter (Calcifer POST /v1/projects/{id}/rewrite SSE)
// ---------------------------------------------------------------------------

/// Result of a Calcifer prompt rewrite call.
#[derive(Debug, Clone)]
pub struct RewriteOutcome {
    pub rewritten_prompt: String,
    pub negative_prompt: Option<String>,
    pub profile_id: Option<String>,
    pub rewrite_s: f64,
}

/// Client for Calcifer's `POST /v1/projects/{id}/rewrite` SSE endpoint (`"default"` = Qwen-4,
/// `"native"` = Official PE).
#[derive(Debug, Clone)]
pub struct PromptRewriter {
    base_url: String,
    bearer_token: Option<String>,
    project_id: String,
    timeout_secs: u64,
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

        let url_clone = resolved_url.clone();
        let tok_clone = resolved_token.clone();
        let timeout = Duration::from_secs(timeout_secs.max(15));
        let project_id = run_async(async move {
            let client = reqwest::Client::builder()
                .no_proxy()
                .timeout(timeout)
                .build()
                .map_err(|e| EvalError::Runner(format!("Calcifer HTTP client init failed: {e}")))?;
            let open_url = format!("{url_clone}/v1/projects");
            let open_body = CalciferProjectOpen {
                path: scratch_path,
                starter: false,
                unencrypted: true,
                passphrase: None,
            };
            let mut req = client
                .post(&open_url)
                .header(CALCIFER_PROCESS_HEADER, std::process::id().to_string())
                .json(&open_body);
            if let Some(ref tok) = tok_clone
                && !tok.trim().is_empty()
            {
                req = req.bearer_auth(tok.trim());
            }
            let resp = req
                .send()
                .await
                .map_err(|e| EvalError::Runner(format!("Calcifer POST {open_url} failed: {e}")))?;
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            if !status.is_success() {
                return Err(EvalError::Runner(format!(
                    "Calcifer POST {open_url} returned {status}: {text}"
                )));
            }
            let opened: CalciferProjectOpened = serde_json::from_str(&text).map_err(|e| {
                EvalError::Runner(format!("invalid Calcifer Opened JSON: {e}"))
            })?;
            Ok(opened.id)
        })?;

        Ok(Self {
            base_url: resolved_url,
            bearer_token: resolved_token,
            project_id,
            timeout_secs: timeout_secs.max(30),
            _scratch_dir: Arc::new(scratch_dir),
        })
    }

    /// Rewrite `prompt` for `model` using `rewriter_mode` (`"default"` for Qwen-4 or `"native"`
    /// for Official PE), streaming SSE until completion and measuring `rewrite_s`.
    pub fn rewrite(
        &self,
        model: &ModelBenchSpec,
        case: &PromptCase,
        rewriter_mode: &str,
        machine: Option<&str>,
    ) -> Result<RewriteOutcome> {
        let proj = percent_encode_path_segment(&self.project_id);
        let url = format!("{}/v1/projects/{proj}/rewrite", self.base_url);
        let target = model.cozy_target_for_case(case);
        let field = primary_prompt_field_for_target(target);
        let raw_prompt = case.cozy_prompt.as_deref().unwrap_or(&case.prompt);
        let mut body = json!({
            "tool": target,
            "field": field,
            "prompt": raw_prompt,
            "mode": "auto",
            "rewriter": rewriter_mode,
            "aspect_ratio": case.aspect_ratio,
            "include_images": !case.ref_paths.is_empty(),
        });
        if let Some(m) = machine
            && let Some(obj) = body.as_object_mut()
        {
            obj.insert("machine".to_owned(), Value::String(m.to_owned()));
        }

        let token = self.bearer_token.clone();
        let timeout = Duration::from_secs(self.timeout_secs);
        let t0 = Instant::now();
        let raw_sse = run_async(async move {
            let client = reqwest::Client::builder()
                .no_proxy()
                .timeout(timeout)
                .build()
                .map_err(|e| EvalError::Runner(format!("Calcifer HTTP client init failed: {e}")))?;
            let mut req = client
                .post(&url)
                .header(CALCIFER_PROCESS_HEADER, std::process::id().to_string())
                .header(reqwest::header::ACCEPT, "text/event-stream")
                .json(&body);
            if let Some(ref tok) = token
                && !tok.trim().is_empty()
            {
                req = req.bearer_auth(tok.trim());
            }
            let resp = req
                .send()
                .await
                .map_err(|e| EvalError::Runner(format!("Calcifer rewrite POST {url} failed: {e}")))?;
            let status = resp.status();
            if !status.is_success() {
                let text = resp.text().await.unwrap_or_default();
                return Err(EvalError::Runner(format!(
                    "Calcifer rewrite returned {status}: {text}"
                )));
            }
            let mut resp = resp;
            let mut raw = Vec::new();
            while let Some(chunk) = resp.chunk().await.map_err(|e| {
                EvalError::Runner(format!("failed reading Calcifer rewrite SSE stream: {e}"))
            })? {
                raw.extend_from_slice(&chunk);
            }
            Ok(String::from_utf8_lossy(&raw).into_owned())
        })?;

        let rewrite_s = round3(t0.elapsed().as_secs_f64());
        let done = parse_calcifer_rewrite_sse_detailed(&raw_sse)?;
        Ok(RewriteOutcome {
            rewritten_prompt: done.rewritten_prompt,
            negative_prompt: done.negative_prompt,
            profile_id: done.profile_id,
            rewrite_s,
        })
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
    pub lane: Option<String>,
    /// Optional explicit kernel setting ID (e.g. `"cudnn"`, `"flash-attention"`, `"int8-mma"`, `"int8-fp8-wgmma"`).
    /// Passed strictly via `cozy run --attention-kernel <kernel>` — zero env vars.
    pub kernel_setting: Option<String>,
    pub warm_runs: usize,
    pub timeout_secs: u64,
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
            lane: None,
            kernel_setting: None,
            warm_runs: 1,
            timeout_secs: 600,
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
            return Err(EvalError::Runner(format!(
                "case `{}` (category `{}`) requires reference images, but `ref_paths` is empty — pass `--dataset <org/name[@rev]>` or `--suite <path>` so references are never silently dropped",
                case.id, case.category
            )));
        }
        for p in &case.ref_paths {
            let abs = cache.blob_abs_path(p);
            if !abs.exists() {
                return Err(EvalError::Runner(format!(
                    "case `{}` reference image missing on disk: `{}`",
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

        if arm == "qwen4" {
            if let Some(rw) = rewriter {
                match rw.rewrite(model, case, "qwen4", self.cfg.machine.as_deref()) {
                    Ok(out) => {
                        prompt_sent = out.rewritten_prompt;
                        rewrite_s = Some(out.rewrite_s);
                    }
                    Err(err) => {
                        eprintln!(
                            "warning: Qwen-4 rewrite failed for {}/{}: {err}",
                            model.id, case.id
                        );
                    }
                }
            }
        } else if arm == "official"
            && model.supports_official_pe
            && (model.official_pe_mode.as_deref() == Some("native")
                || api::builtins::tool_of(model.cozy_target_for_case(case))
                    .and_then(|t| t.native_rewriter)
                    .is_some())
            && let Some(rw) = rewriter
        {
            match rw.rewrite(model, case, "native", self.cfg.machine.as_deref()) {
                Ok(out) => {
                    prompt_sent = out.rewritten_prompt;
                    rewrite_s = Some(out.rewrite_s);
                }
                Err(err) => {
                    eprintln!(
                        "warning: Native PE rewrite failed for {}/{}: {err}",
                        model.id, case.id
                    );
                }
            }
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

        if !self.cfg.refresh
            && let Some(hit) = cache.get_record("cozy", &cache_key)?
            && hit.status == "ok"
        {
            return Ok(hit);
        }

        let now = Timestamp::now().to_string();
        if self.cfg.dry_run {
            let mut metadata = BTreeMap::new();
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
        let payload = build_cozy_bench_payload(model, case, arm, &prompt_sent);
        let file_args = build_cozy_bench_file_args(model, case, &prompt_sent, cache);
        let req_path = scratch_proj.path().join("request.json");
        fs::write(&req_path, serde_json::to_string_pretty(&payload)?)?;

        let total_iters = 1 + self.cfg.warm_runs;
        let mut cold_s: Option<f64> = None;
        let mut warm_times_s: Vec<f64> = Vec::new();
        let mut warm_exec_times_s: Vec<f64> = Vec::new();
        let mut last_run_id: Option<String> = None;
        let mut last_output_blob: Option<String> = None;
        let mut last_output_sha: Option<String> = None;
        let mut last_width = case.width;
        let mut last_height = case.height;
        let mut last_telemetry = KernelTelemetry::default();
        let mut last_exec_s: Option<f64> = None;
        let mut last_worker_sha = self.cfg.worker_sha.clone();
        let mut last_precision: Option<String> = None;
        let mut last_lane: Option<String> = requested_lane.clone();
        let mut active_cli_lane: Option<String> = requested_lane.clone();
        let mut fallback_reason: Option<String> = fp8_arch_fallback
            .then(|| "gpu does not support fp8; fell back to bf16".to_owned());
        let mut last_steps = model.default_steps;
        let mut last_err: Option<String> = None;

        let cli_attention_pin: Option<String> = kernel_setting_norm.as_ref().map(|ks| {
            kernel_spec
                .and_then(|s| s.cli_pin_arg())
                .unwrap_or_else(|| ks.clone())
        });

        for iter in 0..total_iters {
            let export_dir = scratch_proj.path().join(format!("export_{iter}"));
            fs::create_dir_all(&export_dir)?;

            let run_once = |lane_opt: Option<&str>| -> Result<(std::process::Output, f64)> {
                let mut cmd = cozy_cmd(&self.cfg.cozy_bin);
                cmd.current_dir(scratch_proj.path())
                    .arg("run")
                    .arg(model.cozy_target_for_case(case))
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

            if let Some(run_id) = extract_run_id(&stdout).or_else(|| extract_run_id(&stderr)) {
                last_run_id = Some(run_id.clone());
                if let Ok(show_val) = self.fetch_run_show_json(&run_id) {
                    last_telemetry = KernelTelemetry::extract_from_run_show(&show_val);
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
                    if let Some(sha) = show_val
                        .get("software")
                        .and_then(|s| s.get("engine"))
                        .and_then(Value::as_str)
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
                    if let Some(models_arr) = show_val.get("models").and_then(Value::as_array)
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
                    if let Some(st) = show_val
                        .get("metadata")
                        .and_then(|m| m.get("steps"))
                        .and_then(Value::as_u64)
                    {
                        last_steps = Some(st as u32);
                    }
                }
            }

            // Capture exported media blob.
            let exported = if case.media_kind.eq_ignore_ascii_case("video") {
                find_exported_video(&export_dir)
            } else {
                find_exported_image(&export_dir)
            };
            if let Some(media_path) = exported {
                if !case.media_kind.eq_ignore_ascii_case("video")
                    && let Ok((w, h, _)) = decode_image_file_rgb(&media_path)
                {
                    last_width = Some(w);
                    last_height = Some(h);
                }
                let (sha, rel) = cache.put_blob_file(&media_path)?;
                last_output_sha = Some(sha);
                last_output_blob = Some(rel);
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
        let mut metadata = BTreeMap::new();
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
            cozy_kernel_cache_key(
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
                last_width,
                last_height,
            )?
        } else {
            cache_key
        };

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
            height: last_height,
            kernel_setting: kernel_setting_norm,
            lane: last_lane,
            media_kind: case.media_kind.clone(),
            metadata,
            model: model.id.clone(),
            notes,
            output_blob: last_output_blob,
            output_sha256: last_output_sha,
            precision: last_precision,
            prompt_original: case.prompt.clone(),
            prompt_sent,
            ref_paths: case.ref_paths.clone(),
            ref_sha256s,
            rewrite_s,
            run_id: last_run_id,
            seed: Some(case.seed),
            source: "live".to_owned(),
            status,
            steps: last_steps,
            telemetry: last_telemetry,
            track: "cozy".to_owned(),
            wall_s,
            warm_median_s,
            warm_times_s,
            width: last_width,
            worker_sha: last_worker_sha,
        };
        cache.put_record(&rec)?;
        Ok(rec)
    }

    /// Query `cozy run show <run_id> --full --json` (with `COZY_HOME` removed) and parse JSON.
    pub fn fetch_run_show_json(&self, run_id: &str) -> Result<Value> {
        let out = cozy_cmd(&self.cfg.cozy_bin)
            .args(["run", "show", run_id, "--full", "--json"])
            .output()
            .map_err(|e| EvalError::Runner(format!("cozy run show failed: {e}")))?;
        if !out.status.success() {
            return Err(EvalError::Runner(format!(
                "cozy run show {run_id} exited {:?}",
                out.status.code()
            )));
        }
        let stdout = String::from_utf8_lossy(&out.stdout);
        serde_json::from_str::<Value>(stdout.trim()).map_err(EvalError::Json)
    }
}

fn lookup_builtin_callable(target: &str) -> Option<api::interface::Callable> {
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

fn primary_prompt_field_for_target(target: &str) -> &'static str {
    if let Some(callable) = lookup_builtin_callable(target) {
        if callable.field("instructions").is_some() {
            return "instructions";
        }
        if callable.field("beats").is_some() && callable.field("summary").is_some() {
            return "summary";
        }
        if callable.field("prompt").is_some() {
            return "prompt";
        }
    }
    if target.ends_with("/image")
        || target.starts_with("minimax-h3-image/")
        || target.starts_with("p-h3-image/")
    {
        "instructions"
    } else {
        "prompt"
    }
}

fn resolve_megapixels_value(
    target: &str,
    mp_field: &api::interface::Field,
    width: u32,
    height: u32,
) -> Option<Value> {
    use api::interface::Type;
    let raw_mp = (f64::from(width) * f64::from(height)) / 1_000_000.0;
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
    let pkg = target.split_once('/').map_or(target, |(p, _)| p);
    let mut mp = match pkg {
        "minimax-h3-image" => raw_mp.clamp(4.0, 20.0),
        "p-h3-image" => raw_mp.clamp(1.0, 16.0),
        "qwen-image-2" => {
            let discrete = [1.0_f64, 2.0, 4.0];
            discrete
                .into_iter()
                .min_by(|a, b| (a - raw_mp).abs().total_cmp(&(b - raw_mp).abs()))
                .unwrap_or(1.0)
        }
        _ => raw_mp.max(0.25),
    };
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
    let rounded = (mp * 100.0).round() / 100.0;
    Some(json!(rounded))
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
    arm: &str,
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
                let is_edit = case
                    .ref_roles
                    .get(idx)
                    .is_some_and(|r| r.eq_ignore_ascii_case("edit"))
                    || (idx == 0 && case.category.eq_ignore_ascii_case("edit"));
                json!({
                    "key": name,
                    "type": "image",
                    "file": name,
                    "role": if is_edit { "edit" } else { "reference" },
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

    // 1. Primary prompt / structured timeline fields matching the builtin schema.
    if let Some(ref c) = callable {
        if c.field("instructions").is_some() {
            map.insert("instructions".to_owned(), prompt_value);
        } else if c.field("beats").is_some() {
            if c.field("summary").is_some() {
                map.insert("summary".to_owned(), prompt_value.clone());
            }
            let beat_dur = case
                .duration_s
                .map_or(15, |d| d.round().max(1.0) as i64)
                .clamp(1, 15);
            map.insert(
                "beats".to_owned(),
                json!([{
                    "duration": beat_dur,
                    "description": prompt_value,
                }]),
            );
        } else if c.field("prompt").is_some() {
            map.insert("prompt".to_owned(), prompt_value);
        }
    } else {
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
            map.insert("duration_s".to_owned(), json!(dur.round().max(1.0) as u32));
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

    // 7. Official PE flags: only emit when declared on the target callable (modern Cozy builtins
    //    drive Official PE via Calcifer's `native` rewriter instead of removed model-side toggles).
    match model.official_pe_mode.as_deref() {
        Some("prompt_upsampling") if has_field("prompt_upsampling") => {
            map.insert("prompt_upsampling".to_owned(), Value::Bool(arm == "official"));
        }
        Some("magic_prompt") if has_field("magic_prompt") => {
            map.insert("magic_prompt".to_owned(), Value::Bool(arm == "official"));
        }
        _ => {}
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
    gpu_sku: String,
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

    /// Canonical [`GpuProfile::id`] this pod represents.
    pub fn gpu_sku(&self) -> &str {
        &self.gpu_sku
    }

    /// Concrete GPU SKU rented (may be a fallback such as `h100-nvl`).
    pub fn rented_sku(&self) -> &str {
        &self.rented_sku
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
                        gpu_sku: canonical.clone(),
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
                gpu_sku: canonical.clone(),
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

/// Auto-detect the canonical GPU SKU slug for a Cozy machine/pod by calling
/// `cozy machine show <pod> --json` and inspecting `rental.sku`, `rental.accelerator`,
/// and `status.gpus[0].name`.
pub fn detect_machine_gpu(cozy_bin: &Path, pod_name: &str) -> Option<String> {
    detect_machine_info(cozy_bin, pod_name).and_then(|info| info.gpu_sku)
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

// ---------------------------------------------------------------------------
// ComfyRunner (POSIX shell probe + cache-first + --lowvram/--novram OOM retry)
// ---------------------------------------------------------------------------

/// Runs and caches ComfyUI benchmarks on a rented GPU pod via `cozy machine ssh` using a minimal
/// POSIX shell wrapper targeting `/var/tmp/cozy-bench-comfy` (zero Python files in `cozy-creator`).
#[derive(Debug, Clone)]
pub struct ComfyRunner {
    cozy_bin: PathBuf,
    comfy_dir: String,
    warm_runs: usize,
    refresh: bool,
    dry_run: bool,
}

impl ComfyRunner {
    pub fn new(cozy_bin: PathBuf, warm_runs: usize, refresh: bool, dry_run: bool) -> Self {
        Self {
            cozy_bin,
            comfy_dir: DEFAULT_POD_COMFY_DIR.to_owned(),
            warm_runs,
            refresh,
            dry_run,
        }
    }

    /// Override the ComfyUI installation directory on the remote pod.
    pub fn with_comfy_dir(mut self, dir: impl Into<String>) -> Self {
        self.comfy_dir = dir.into();
        self
    }

    /// Probe ComfyUI git SHA, `custom_nodes`, `comfy-kitchen` version, and `torch` version on
    /// `pod_name` via `cozy machine ssh` BEFORE executing any workload.
    pub fn probe_fingerprint(&self, pod_name: &str, gpu_sku: &str) -> Result<BTreeMap<String, Value>> {
        let dir = &self.comfy_dir;
        let script = format!(
            "set -eu\n\
             DIR='{dir}'\n\
             SHA=$(git -C \"$DIR\" rev-parse --short HEAD 2>/dev/null || echo 'missing')\n\
             NODES=$(if [ -d \"$DIR/custom_nodes\" ]; then for d in \"$DIR/custom_nodes\"/*; do [ -d \"$d/.git\" ] && printf '%s@%s,' \"$(basename \"$d\")\" \"$(git -C \"$d\" rev-parse --short HEAD 2>/dev/null || echo '?')\"; done; fi)\n\
             PY=\"$DIR/.venv/bin/python\"\n\
             [ -x \"$PY\" ] || PY=\"$(command -v python3 || echo python3)\"\n\
             KITCHEN=$(\"$PY\" -c 'import importlib.metadata as m; print(m.version(\"comfy-kitchen\"))' 2>/dev/null || echo 'none')\n\
             TORCH=$(\"$PY\" -c 'import torch; print(torch.__version__)' 2>/dev/null || echo 'none')\n\
             printf 'comfyui_sha=%s\\ncustom_nodes=%s\\ncomfy_kitchen=%s\\ntorch=%s\\n' \"$SHA\" \"$NODES\" \"$KITCHEN\" \"$TORCH\"\n"
        );

        let stdout = run_pod_shell(&self.cozy_bin, pod_name, &script)?;
        let mut fp = BTreeMap::new();
        fp.insert("gpu_sku".to_owned(), Value::String(normalize_gpu_id(gpu_sku)));
        for line in stdout.lines() {
            if let Some((k, v)) = line.split_once('=') {
                fp.insert(k.trim().to_owned(), Value::String(v.trim().to_owned()));
            }
        }
        Ok(fp)
    }

    /// Run (or skip on cache hit!) a ComfyUI benchmark cell on `pod_name` for `(model, case, gpu_sku)`.
    ///
    /// For 12–16 GiB cards (`rtx-5070-ti`, `rtx-3060`, i.e., `GpuProfile::lowvram_retry`), retries
    /// automatically with `--lowvram` then `--novram` if CUDA OOM is encountered.
    pub fn run_case(
        &self,
        cache: &BenchCache,
        pod_name: &str,
        gpu_sku: &str,
        model: &ModelBenchSpec,
        case: &PromptCase,
        base_fingerprint: &BTreeMap<String, Value>,
    ) -> Result<CacheRecord> {
        let gpu_norm = normalize_gpu_id(gpu_sku);
        let profile: Option<&GpuProfile> = gpu_profile(&gpu_norm);
        let ref_sha256s: Vec<String> = case
            .ref_paths
            .iter()
            .map(|p| BenchCache::file_sha256(&cache.blob_abs_path(p)))
            .collect();

        let (matched_weight_dtype, model_precision_flags, fp8_fallback) =
            model.resolved_comfy_precision(&gpu_norm);
        let matched_lane = matched_weight_dtype
            .as_deref()
            .map(normalize_comfy_lane_label);

        let retry_flag_tiers: &[&str] = if profile.is_some_and(|p| p.lowvram_retry) {
            &["", "--lowvram", "--novram"]
        } else {
            &[""]
        };

        let build_fp_and_flags = |tier_flag: &str| -> (BTreeMap<String, Value>, String) {
            let mut fp = base_fingerprint.clone();
            if let Some(ref dt) = matched_weight_dtype {
                fp.insert("weight_dtype".to_owned(), Value::String(dt.clone()));
            }
            if !model.comfy_recipe_flags.is_empty() {
                fp.insert(
                    "recipe_flags".to_owned(),
                    Value::String(model.comfy_recipe_flags.join(" ")),
                );
            }
            let combined_flags = model_precision_flags
                .iter()
                .map(String::as_str)
                .chain(std::iter::once(tier_flag))
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join(" ");
            if !combined_flags.is_empty() {
                fp.insert("flags".to_owned(), Value::String(combined_flags.clone()));
            }
            (fp, combined_flags)
        };

        // Check cache FIRST across flag tiers before touching the pod GPU!
        if !self.refresh {
            for flags in retry_flag_tiers {
                let (fp, _) = build_fp_and_flags(flags);
                let key = comfy_cache_key(
                    &model.id,
                    &case.id,
                    &gpu_norm,
                    &fp,
                    &case.prompt,
                    &ref_sha256s,
                    Some(case.seed),
                    model.default_steps,
                    case.width,
                    case.height,
                )?;
                if let Some(hit) = cache.get_record("comfyui", &key)?
                    && hit.status == "ok"
                {
                    return Ok(hit);
                }
            }
        }

        let now = Timestamp::now().to_string();
        if self.dry_run {
            let (fp, _) = build_fp_and_flags("");
            let key = comfy_cache_key(
                &model.id,
                &case.id,
                &gpu_norm,
                &fp,
                &case.prompt,
                &ref_sha256s,
                Some(case.seed),
                model.default_steps,
                case.width,
                case.height,
            )?;
            let mut metadata = BTreeMap::new();
            if let Some(ref dt) = matched_weight_dtype {
                metadata.insert("weight_dtype".to_owned(), Value::String(dt.clone()));
            }
            if fp8_fallback {
                metadata.insert("precision_fallback".to_owned(), Value::Bool(true));
                metadata.insert(
                    "precision_fallback_reason".to_owned(),
                    Value::String("gpu does not support fp8; fell back to bf16".to_owned()),
                );
            }
            return Ok(CacheRecord {
                arm: "comfyui".to_owned(),
                cache_key: key,
                case_id: case.id.clone(),
                cold_s: None,
                comfy_fingerprint: fp,
                cozy_version: None,
                created_at: now,
                error: None,
                execution_s: None,
                fal_endpoint: None,
                gpu_sku: Some(gpu_norm),
                height: case.height,
                kernel_setting: None,
                lane: matched_lane,
                media_kind: case.media_kind.clone(),
                metadata,
                model: model.id.clone(),
                notes: "dry-run".to_owned(),
                output_blob: None,
                output_sha256: None,
                precision: matched_weight_dtype,
                prompt_original: case.prompt.clone(),
                prompt_sent: case.prompt.clone(),
                ref_paths: case.ref_paths.clone(),
                ref_sha256s,
                rewrite_s: None,
                run_id: None,
                seed: Some(case.seed),
                source: "dry_run".to_owned(),
                status: "dry_run".to_owned(),
                steps: model.default_steps,
                telemetry: KernelTelemetry::default(),
                track: "comfyui".to_owned(),
                wall_s: None,
                warm_median_s: None,
                warm_times_s: Vec::new(),
                width: case.width,
                worker_sha: None,
            });
        }

        let mut last_err: Option<String> = None;
        let mut final_flags = "";
        let mut cold_s: Option<f64> = None;
        let mut warm_times_s: Vec<f64> = Vec::new();
        let mut status = "failed".to_owned();

        for flags in retry_flag_tiers {
            final_flags = flags;
            let (_, combined_flags) = build_fp_and_flags(flags);

            let dir = &self.comfy_dir;
            let model_slug = shell_safe(&model.id);
            let case_slug = shell_safe(&case.id);
            let iters = 1 + self.warm_runs;
            let script = format!(
                "set -eu\n\
                 DIR='{dir}'\n\
                 if [ ! -x \"$DIR/run-bench-cell.sh\" ]; then\n\
                   echo 'COMFY_RUNNER_MISSING: expected /var/tmp/cozy-bench-comfy/run-bench-cell.sh' >&2\n\
                   exit 2\n\
                 fi\n\
                 \"$DIR/run-bench-cell.sh\" --model '{model_slug}' --case '{case_slug}' --iters '{iters}' --flags '{combined_flags}'\n"
            );

            match run_pod_shell(&self.cozy_bin, pod_name, &script) {
                Ok(stdout) => {
                    let parsed = parse_comfy_timing_stdout(&stdout);
                    cold_s = parsed.0;
                    warm_times_s = parsed.1;
                    status = "ok".to_owned();
                    last_err = None;
                    break;
                }
                Err(err) => {
                    let msg = err.to_string();
                    let lower = msg.to_ascii_lowercase();
                    let is_oom = lower.contains("out of memory")
                        || lower.contains("cudaerrormemoryallocation")
                        || lower.contains("oom");
                    last_err = Some(msg);
                    if is_oom {
                        eprintln!(
                            "[comfy] OOM on {gpu_norm} for {}/{} with flags `{combined_flags}`; retrying next VRAM tier",
                            model.id, case.id
                        );
                        continue;
                    }
                    break;
                }
            }
        }

        let (fp, all_flags) = build_fp_and_flags(final_flags);

        let cache_key = comfy_cache_key(
            &model.id,
            &case.id,
            &gpu_norm,
            &fp,
            &case.prompt,
            &ref_sha256s,
            Some(case.seed),
            model.default_steps,
            case.width,
            case.height,
        )?;
        let warm_median_s = median_f64(&warm_times_s).map(round3);
        let wall_s = warm_median_s.or(cold_s);
        let mut metadata = BTreeMap::new();
        if let Some(ref dt) = matched_weight_dtype {
            metadata.insert("weight_dtype".to_owned(), Value::String(dt.clone()));
        }
        if !model.comfy_recipe_flags.is_empty() {
            metadata.insert(
                "recipe_flags".to_owned(),
                Value::String(model.comfy_recipe_flags.join(" ")),
            );
        }
        if fp8_fallback {
            metadata.insert("precision_fallback".to_owned(), Value::Bool(true));
            metadata.insert(
                "precision_fallback_reason".to_owned(),
                Value::String("gpu does not support fp8; fell back to bf16".to_owned()),
            );
        }
        let notes = if all_flags.is_empty() {
            format!("ComfyUI run on pod {pod_name}")
        } else {
            format!("ComfyUI run on pod {pod_name} (flags: {all_flags})")
        };

        let rec = CacheRecord {
            arm: "comfyui".to_owned(),
            cache_key,
            case_id: case.id.clone(),
            cold_s,
            comfy_fingerprint: fp,
            cozy_version: None,
            created_at: now,
            error: last_err,
            execution_s: None,
            fal_endpoint: None,
            gpu_sku: Some(gpu_norm),
            height: case.height,
            kernel_setting: None,
            lane: matched_lane,
            media_kind: case.media_kind.clone(),
            metadata,
            model: model.id.clone(),
            notes,
            output_blob: None,
            output_sha256: None,
            precision: matched_weight_dtype,
            prompt_original: case.prompt.clone(),
            prompt_sent: case.prompt.clone(),
            ref_paths: case.ref_paths.clone(),
            ref_sha256s,
            rewrite_s: None,
            run_id: None,
            seed: Some(case.seed),
            source: "live".to_owned(),
            status,
            steps: model.default_steps,
            telemetry: KernelTelemetry::default(),
            track: "comfyui".to_owned(),
            wall_s,
            warm_median_s,
            warm_times_s,
            width: case.width,
            worker_sha: None,
        };
        cache.put_record(&rec)?;
        Ok(rec)
    }
}

fn run_pod_shell(cozy_bin: &Path, pod_name: &str, script: &str) -> Result<String> {
    let mut child = cozy_cmd(cozy_bin)
        .args(["machine", "ssh", pod_name, "--", "sh", "-s"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| EvalError::Runner(format!("cozy machine ssh {pod_name} failed to spawn: {e}")))?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(script.as_bytes())?;
    }
    let out = child.wait_with_output()?;
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    if !out.status.success() {
        return Err(EvalError::Runner(format!(
            "pod `{pod_name}` shell exited {:?}: {}",
            out.status.code(),
            stderr.trim().chars().take(400).collect::<String>()
        )));
    }
    Ok(stdout)
}

fn shell_safe(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        .collect()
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

fn normalize_comfy_lane_label(weight_dtype: &str) -> String {
    let lower = weight_dtype.trim().to_ascii_lowercase();
    if lower.starts_with("fp8") {
        "fp8".to_owned()
    } else if lower.starts_with("int8") {
        "int8".to_owned()
    } else if lower.starts_with("bf16") {
        "bf16".to_owned()
    } else if lower.starts_with("fp16") {
        "fp16".to_owned()
    } else {
        lower
    }
}

fn parse_comfy_timing_stdout(stdout: &str) -> (Option<f64>, Vec<f64>) {
    let mut cold = None;
    let mut warms = Vec::new();
    for line in stdout.lines() {
        let trimmed = line.trim();
        if let Some(val) = trimmed.strip_prefix("cold_s=")
            && let Ok(s) = val.trim().parse::<f64>()
        {
            cold = Some(round3(s));
        } else if let Some(val) = trimmed.strip_prefix("warm_s=")
            && let Ok(s) = val.trim().parse::<f64>()
        {
            warms.push(round3(s));
        }
    }
    (cold, warms)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::schema::{default_model_specs, find_model_spec};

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
            },
        ]
    }

    fn load_builtin_entrypoint(builtins_dir: &Path, target: &str) -> Value {
        let (pkg, ep_name) = target
            .split_once('/')
            .unwrap_or_else(|| panic!("target `{target}` missing `<pkg>/<entrypoint>`"));
        let builtin_path = builtins_dir.join(format!("{pkg}.json"));
        let raw = fs::read_to_string(&builtin_path).unwrap_or_else(|e| {
            panic!(
                "missing builtin schema {} for target `{target}`: {e}",
                builtin_path.display()
            )
        });
        let doc: Value = serde_json::from_str(&raw).unwrap_or_else(|e| {
            panic!("invalid JSON in {}: {e}", builtin_path.display())
        });
        assert!(
            api::builtins::find(pkg).is_some(),
            "api::builtins::find({pkg:?}) returned None for target `{target}`"
        );
        api::interface::entrypoint(&doc, ep_name)
            .unwrap_or_else(|| {
                panic!(
                    "entrypoint `{ep_name}` not found in {} for target `{target}`",
                    builtin_path.display()
                )
            })
            .clone()
    }

    #[test]
    fn default_model_specs_and_payloads_match_api_builtin_schemas() {
        let builtins_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../api/builtins");
        assert!(
            builtins_dir.is_dir(),
            "expected crates/api/builtins at {}",
            builtins_dir.display()
        );

        let cases = synthetic_test_cases();
        let t2i_case = cases.iter().find(|c| c.id == "t2i").unwrap();
        let poster_case = cases.iter().find(|c| c.id == "poster").unwrap();
        let edit_case = cases.iter().find(|c| c.id == "edit").unwrap();
        let multi_case = cases.iter().find(|c| c.id == "multi_char").unwrap();
        let same_subject_case = cases.iter().find(|c| c.id == "same_subject").unwrap();
        let h3_case = cases.iter().find(|c| c.id == "h3_turbo_15s").unwrap();
        let vsr_case = PromptCase {
            id: "perf_relay_vsr".to_owned(),
            title: "RelayVSR 4x Video Upscale".to_owned(),
            category: "video".to_owned(),
            media_kind: "video".to_owned(),
            prompt: String::new(),
            cozy_prompt: None,
            ref_paths: vec!["/tmp/synthetic_input.mp4".to_owned()],
            ref_roles: vec!["video".to_owned()],
            seed: 42,
            width: Some(1920),
            height: Some(1080),
            aspect_ratio: Some("16:9".to_owned()),
            duration_s: Some(5.0),
            expect_audio: false,
            is_human: false,
            expect_scene_change: false,
            expected_text: Vec::new(),
            expected_outputs: Vec::new(),
        };

        for spec in default_model_specs() {
            // 1. Every declared target (`cozy_target` and optional `cozy_edit_target`) must map
            //    to an exact `crates/api/builtins/<pkg>.json` file and entrypoint with matching
            //    result modality and valid `extra_cozy_fields`.
            let mut targets = vec![spec.cozy_target.as_str()];
            if let Some(ref edit) = spec.cozy_edit_target
                && edit != &spec.cozy_target
            {
                targets.push(edit.as_str());
            }

            for target in targets {
                let ep = load_builtin_entrypoint(&builtins_dir, target);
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

            // 2. Build representative payloads across all 6 canonical cases & arms, validating
            //    every emitted key, every required field, prompt placement, reference binding,
            //    and literal/range constraints.
            let sample_cases: Vec<&PromptCase> = if spec.id == "relay-vsr" {
                vec![&vsr_case]
            } else if spec.media_kind == "video" {
                vec![h3_case]
            } else if spec.cozy_edit_target.is_some() {
                vec![t2i_case, poster_case, edit_case, multi_case, same_subject_case]
            } else {
                vec![t2i_case, poster_case]
            };

            for case in &sample_cases {
                let target = spec.cozy_target_for_case(case);
                let ep = load_builtin_entrypoint(&builtins_dir, target);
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
                    let payload = build_cozy_bench_payload(&spec, case, arm, prompt_sent);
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

                    // Verify prompt text is ALWAYS placed into the callable's declared prompt field.
                    let prompt_refs = if allowed_fields.contains(&"instructions") {
                        let (txt, refs) = extract_prompt(obj.get("instructions"));
                        assert_eq!(
                            txt,
                            Some(prompt_sent),
                            "model `{}` (`{target}`) must place prompt into `instructions`",
                            spec.id
                        );
                        assert!(
                            !obj.contains_key("prompt"),
                            "model `{}` (`{target}`) must NOT emit undeclared `prompt`",
                            spec.id
                        );
                        refs
                    } else if allowed_fields.contains(&"beats") {
                        let (sum_txt, sum_refs) = extract_prompt(obj.get("summary"));
                        assert_eq!(
                            sum_txt,
                            Some(prompt_sent),
                            "model `{}` (`{target}`) must place prompt into `summary`",
                            spec.id
                        );
                        let (beat_txt, _) = extract_prompt(
                            obj.get("beats")
                                .and_then(Value::as_array)
                                .and_then(|arr| arr.first())
                                .and_then(|b| b.get("description")),
                        );
                        assert_eq!(
                            beat_txt,
                            Some(prompt_sent),
                            "model `{}` (`{target}`) must place prompt into `beats[0].description`",
                            spec.id
                        );
                        sum_refs
                    } else if allowed_fields.contains(&"prompt") {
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
            if spec.media_kind == "image" {
                let p_t2i = build_cozy_bench_payload(&spec, t2i_case, "raw", &t2i_case.prompt);
                let p_poster =
                    build_cozy_bench_payload(&spec, poster_case, "raw", &poster_case.prompt);
                assert_ne!(
                    p_t2i, p_poster,
                    "model `{}` must emit distinct payloads for `t2i` vs `poster`",
                    spec.id
                );
            }
        }
    }

    #[test]
    fn live_benchmark_targets_and_payloads_match_builtins() {
        let cases = synthetic_test_cases();
        let t2i = cases.iter().find(|c| c.id == "t2i").unwrap();
        let edit = cases.iter().find(|c| c.id == "edit").unwrap();
        let h3_case = cases.iter().find(|c| c.id == "h3_turbo_15s").unwrap();

        // 1. minimax-h3-image & p-h3-image resolve to their dedicated packages and use `instructions`.
        let h3_img = find_model_spec("minimax-h3-image").unwrap();
        assert_eq!(h3_img.cozy_target, "minimax-h3-image/generate");
        assert_eq!(
            h3_img.cozy_edit_target.as_deref(),
            Some("minimax-h3-image/generate")
        );
        let h3_img_payload = build_cozy_bench_payload(&h3_img, t2i, "raw", &t2i.prompt);
        assert_eq!(h3_img_payload["instructions"], json!(t2i.prompt));
        assert!(h3_img_payload.get("prompt").is_none());
        assert!(h3_img_payload.get("width").is_none());
        assert!(h3_img_payload.get("height").is_none());
        assert!(h3_img_payload.get("steps").is_none());
        assert_eq!(h3_img_payload["megapixels"], json!(4.0));

        let ph3 = find_model_spec("p-h3-image").unwrap();
        assert_eq!(ph3.cozy_target, "p-h3-image/generate");
        assert_eq!(ph3.cozy_edit_target.as_deref(), Some("p-h3-image/generate"));
        let ph3_payload = build_cozy_bench_payload(&ph3, t2i, "raw", &t2i.prompt);
        assert_eq!(ph3_payload["instructions"], json!(t2i.prompt));
        assert!(ph3_payload.get("prompt").is_none());

        // 2. flux-2 & fibo-2 use `instructions` + `aspect_ratio` + `megapixels` (never `prompt`/`width`/`height`/`steps`).
        let flux2 = find_model_spec("flux-2").unwrap();
        let flux2_payload = build_cozy_bench_payload(&flux2, edit, "raw", edit.cozy_prompt.as_deref().unwrap());
        assert_eq!(
            flux2_payload["instructions"]["text"],
            json!(edit.cozy_prompt.as_deref().unwrap())
        );
        assert_eq!(flux2_payload["instructions"]["references"][0]["key"], json!("ref1"));
        assert_eq!(flux2_payload["instructions"]["references"][0]["file"], json!("ref1"));
        assert_eq!(flux2_payload["instructions"]["references"][0]["type"], json!("image"));
        assert_eq!(flux2_payload["instructions"]["references"][0]["role"], json!("edit"));
        assert!(flux2_payload.get("references").is_none());
        assert_eq!(flux2_payload["turbo"], json!(true));
        assert_eq!(flux2_payload["aspect_ratio"], json!("3:2"));
        assert_eq!(flux2_payload["megapixels"], json!(1));
        assert!(flux2_payload.get("prompt").is_none());
        assert!(flux2_payload.get("width").is_none());
        assert!(flux2_payload.get("height").is_none());
        assert!(flux2_payload.get("steps").is_none());
        assert!(flux2_payload.get("prompt_upsampling").is_none());
        assert!(flux2_payload.get("image").is_none());
        assert!(flux2_payload.get("images").is_none());
        assert!(is_unavailable_lane_error(
            "Run X failed [model_resolution_failed]: REF_NOT_FOUND: POST https://tensorhub.com/v1/models/grants: not_found: black-forest-labs/flux-2-klein-9b@0.1.0 has no lane fp8"
        ));

        let fibo2 = find_model_spec("fibo-2").unwrap();
        let fibo2_payload = build_cozy_bench_payload(&fibo2, t2i, "raw", &t2i.prompt);
        assert_eq!(fibo2_payload["instructions"], json!(t2i.prompt));
        assert_eq!(fibo2_payload["turbo"], json!(false));
        assert!(fibo2_payload.get("prompt").is_none());
        assert!(fibo2_payload.get("steps").is_none());

        let fibo2_turbo = find_model_spec("fibo-2-turbo").unwrap();
        let fibo2_turbo_payload = build_cozy_bench_payload(&fibo2_turbo, t2i, "raw", &t2i.prompt);
        assert_eq!(fibo2_turbo_payload["turbo"], json!(true));

        // 3. minimax-h3 resolves to `minimax-h3/generate` with `summary` + `beats` + `aspect_ratio` + `seed`.
        let h3_vid = find_model_spec("minimax-h3").unwrap();
        assert_eq!(h3_vid.cozy_target, "minimax-h3/generate");
        let h3_vid_payload = build_cozy_bench_payload(&h3_vid, h3_case, "raw", &h3_case.prompt);
        assert_eq!(h3_vid_payload["summary"], json!(h3_case.prompt));
        assert_eq!(h3_vid_payload["beats"][0]["duration"], json!(15));
        assert_eq!(h3_vid_payload["beats"][0]["description"], json!(h3_case.prompt));
        assert_eq!(h3_vid_payload["aspect_ratio"], json!("16:9"));
        assert_eq!(h3_vid_payload["seed"], json!(42));
        assert_eq!(h3_vid_payload["turbo"], json!(true));
        assert!(h3_vid_payload.get("prompt").is_none());
        assert!(h3_vid_payload.get("duration").is_none());
        assert!(h3_vid_payload.get("width").is_none());
        assert!(h3_vid_payload.get("height").is_none());

        // 4. SDXL 4K snaps `megapixels` to 16.
        let sdxl = find_model_spec("sdxl").unwrap();
        let mut sdxl_4k = t2i.clone();
        sdxl_4k.width = Some(4096);
        sdxl_4k.height = Some(4096);
        let sdxl_payload = build_cozy_bench_payload(&sdxl, &sdxl_4k, "raw", &sdxl_4k.prompt);
        assert_eq!(sdxl_payload["megapixels"], json!(16));
        assert_eq!(sdxl_payload["instructions"], json!(sdxl_4k.prompt));

        // 5. `anima/image` uses `instructions`, string-literal `megapixels`, and img2img `image`.
        let mut anima = sdxl.clone();
        anima.id = "anima".to_owned();
        anima.cozy_target = "anima/image".to_owned();
        anima.cozy_edit_target = Some("anima/image".to_owned());
        let anima_payload = build_cozy_bench_payload(&anima, edit, "raw", &edit.prompt);
        assert_eq!(anima_payload["instructions"], json!(edit.prompt));
        assert_eq!(anima_payload["megapixels"], json!("1"));
        assert_eq!(anima_payload["image"], json!(edit.ref_paths[0]));
        assert!(anima_payload.get("prompt").is_none());
        assert!(anima_payload.get("references").is_none());

        // 6. Rewrite target field lookup matches builtin schemas.
        assert_eq!(primary_prompt_field_for_target("flux-2/image"), "instructions");
        assert_eq!(primary_prompt_field_for_target("anima/image"), "instructions");
        assert_eq!(
            primary_prompt_field_for_target("minimax-h3-image/generate"),
            "instructions"
        );
        assert_eq!(
            primary_prompt_field_for_target("p-h3-image/generate"),
            "instructions"
        );
        assert_eq!(
            primary_prompt_field_for_target("minimax-h3/generate"),
            "summary"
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
}
