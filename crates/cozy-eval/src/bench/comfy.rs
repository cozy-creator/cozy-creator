//! First-class native Rust ComfyUI benchmark backend (`cozy-eval bench`).
//!
//! Executes ComfyUI inside its own isolated venv on a rented GPU pod via `cozy machine ssh`
//! (zero standalone Python files in `cozy-creator`), enforcing:
//! 1. **Idle-GPU preflight check**: runs `nvidia-smi --query-compute-apps=...` before ComfyUI
//!    starts and aborts immediately if `> 1024 MiB` is in use (e.g. a resident Cozy worker).
//! 2. **Pinned isolated dependencies**: installs pinned `torch`, `comfy-kitchen`, `comfy-aimdo`,
//!    `huggingface_hub`, and `transformers` into `<comfy_dir>/.venv`.
//! 3. **Full traceback capture**: never swallows `str(e)` or tracebacks — full Python tracebacks
//!    and ComfyUI server logs are saved verbatim into `CacheRecord.error` and printed to stderr.
//! 4. **Real output blob storage**: pulls the rendered `.png`/`.webp`/`.mp4` back from the pod,
//!    stores it in `cache/blobs/<sha256>.<ext>` via [`BenchCache::store_blob`], and populates
//!    `output_blob`, `output_sha256`, `width`, `height`, `cold_s`, `warm_times_s`, `warm_median_s`,
//!    and `comfy_fingerprint` on `CacheRecord` in `cache/comfyui/`.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use jiff::Timestamp;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use strassen_media::decode_image_file_rgb;

use super::cache::{BenchCache, comfy_cache_key};
use super::schema::{
    CacheRecord, GpuProfile, KernelTelemetry, ModelBenchSpec, PromptCase, gpu_profile,
    normalize_gpu_id,
};
use crate::{EvalError, Result};

/// Default ComfyUI installation path on rented GPU pods.
pub const DEFAULT_POD_COMFY_DIR: &str = "/var/tmp/cozy-bench-comfy";

/// Maximum GPU memory (MiB) permitted in use before ComfyUI starts.
/// Exceeding this threshold aborts immediately so residual Cozy worker allocations
/// never corrupt ComfyUI VRAM / latency measurements.
pub const IDLE_GPU_MAX_USED_MIB: u64 = 1024;

/// Pinned upstream ComfyUI GitHub repo and commit SHA.
pub const COMFY_UPSTREAM_REPO: &str = "Comfy-Org/ComfyUI";
pub const COMFY_UPSTREAM_SHA: &str = "08915eed4d82ef3503c78de6613f2e82faa5a8c0";

/// PyTorch wheel index URL for CUDA 13.0 builds.
pub const COMFY_PYTORCH_INDEX_URL: &str = "https://download.pytorch.org/whl/cu130";

/// Pinned ComfyUI Python dependencies installed inside the pod's isolated `.venv`.
/// Verified end-to-end on `ev-025` smoke pod (`tonton`, RTX PRO 4500 Blackwell 32 GiB, CUDA 13.0).
pub const COMFY_PINNED_DEPS: &[&str] = &[
    "torch==2.14.1+cu130",
    "torchvision==0.29.2",
    "torchaudio==2.11.1",
    "comfy-kitchen==0.2.44",
    "comfy-aimdo==0.6.2",
    "huggingface-hub[hf_xet]==2.8.0",
    "transformers==5.27.1",
    "spandrel==0.4.2",
    "av==19.1.0",
    "timm==1.0.32",
    "einops==0.8.2",
    "kornia==0.9.2",
    "accelerate==1.16.0",
    "websocket-client==1.9.2",
    "setuptools",
    "ninja==1.13.2",
];

/// The maker's `uv` release for a pod without one, with its archive's sha256.
const UV_VERSION: &str = "0.14.0";
const UV_SHA256: &str = "5ef099434875a9c9178db4c6d058b829f9b0619aaf9258ee38dec848acc216b9";

/// Pinned custom node archives `(subdir, github_repo, commit_sha)`.
const COMFY_CUSTOM_NODES: &[(&str, &str, &str)] = &[
    (
        "pdd-acc",
        "Jalen-Brunson/ComfyUI-MiniMax-H3-PDD-Acc",
        "311a65dd53832d8a5f8177a9d5fb923c09e35a90",
    ),
    (
        "multistream",
        "martonsagi/Comfy-H3-MultiStream",
        "f2a39fa5406163c30424831664b2d607c211357a",
    ),
];

/// Structured marker emitted on stdout by the remote ComfyUI cell runner.
pub const COMFY_RESULT_MARKER: &str = "COZY_COMFY_RESULT_JSON=";

/// What ComfyUI is tried with where memory is short, as a person would: as it comes, with its older estimates and the text encoder
/// on the processor, and with as little as it can on the GPU. `--lowvram` alone changes nothing while its dynamic memory is on.
const LOW_MEMORY_TRIES: [&str; 3] = ["", "--disable-dynamic-vram --lowvram", "--novram"];

/// Models that ComfyUI has a workflow for here.
pub const COMFY_SUPPORTED_MODELS: &[&str] = &[
    "qwen-image-2",
    "minimax-h3-image",
    "p-h3-image",
    "minimax-h3",
];

/// Returns `true` if `model_id` has a ComfyUI workflow here.
pub fn comfy_model_supported(model_id: &str) -> bool {
    let norm = model_id.trim().to_ascii_lowercase();
    COMFY_SUPPORTED_MODELS.iter().any(|&m| m == norm)
}

/// One GPU compute process entry parsed from `nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuComputeApp {
    pub pid: u32,
    pub process_name: String,
    pub used_mib: u64,
}

/// Parse CSV lines emitted by
/// `nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader`.
pub fn parse_nvidia_smi_compute_apps(stdout: &str) -> Vec<GpuComputeApp> {
    let mut apps = Vec::new();
    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with("pid,") {
            continue;
        }
        let parts: Vec<&str> = trimmed.split(',').map(str::trim).collect();
        if parts.len() < 3 {
            continue;
        }
        let Ok(pid) = parts[0].parse::<u32>() else {
            continue;
        };
        let process_name = parts[1].to_owned();
        let mem_raw = parts[2..]
            .join(",")
            .trim()
            .trim_end_matches("MiB")
            .trim_end_matches("MB")
            .trim()
            .to_owned();
        let used_mib = mem_raw
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite() && *v >= 0.0)
            .map(|v| v.round() as u64)
            .unwrap_or(0);
        apps.push(GpuComputeApp {
            pid,
            process_name,
            used_mib,
        });
    }
    apps
}

/// Validate that GPU memory used by active compute apps does not exceed `max_mib` (default 1024 MiB).
///
/// Returns `Ok(total_used_mib)` when idle, or `Err(EvalError::Runner(...))` listing every active
/// `pid`, `process_name`, and `used_mib` so the operator immediately sees e.g. a resident Cozy worker.
pub fn validate_gpu_idle(
    pod_name: &str,
    apps: &[GpuComputeApp],
    max_mib: u64,
) -> Result<u64> {
    let total_used_mib: u64 = apps.iter().map(|a| a.used_mib).sum();
    if total_used_mib > max_mib {
        let details: Vec<String> = apps
            .iter()
            .map(|a| format!("pid={} process={} used={} MiB", a.pid, a.process_name, a.used_mib))
            .collect();
        return Err(EvalError::Runner(format!(
            "FATAL PREFLIGHT: GPU on pod `{pod_name}` is not idle before ComfyUI ({total_used_mib} MiB > {max_mib} MiB limit in use): [{}]. Stop active GPU processes (e.g. a resident Cozy worker) before running ComfyUI.",
            details.join("; ")
        )));
    }
    Ok(total_used_mib)
}

/// Structured result emitted by the remote ComfyUI cell driver.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ComfyCellOutput {
    pub status: String,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub cold_s: Option<f64>,
    #[serde(default)]
    pub warm_times_s: Vec<f64>,
    #[serde(default)]
    pub warm_median_s: Option<f64>,
    #[serde(default)]
    pub peak_vram_mib: Option<f64>,
    #[serde(default)]
    pub output_path: Option<String>,
    #[serde(default)]
    pub output_ext: Option<String>,
    #[serde(default)]
    pub width: Option<u32>,
    #[serde(default)]
    pub height: Option<u32>,
    #[serde(default)]
    pub stages_s: BTreeMap<String, f64>,
    #[serde(default)]
    pub steps_ms: Vec<f64>,
    /// Each run's words and seed, how long it took, and how long its text took to encode.
    #[serde(default)]
    pub pictures: Vec<Value>,
    #[serde(default)]
    pub comfy_fingerprint: BTreeMap<String, Value>,
    /// How each of [`LOW_MEMORY_TRIES`] ended, if there was more than one.
    #[serde(default)]
    pub tries: Vec<Value>,
}

fn outcome(flags: &str, output: &ComfyCellOutput) -> Value {
    json!({ "flags": flags, "status": output.status, "warm_median_s": output.warm_median_s, "error": output.error.as_deref().and_then(|error| error.trim().lines().last()) })
}

/// Whether a saved record stands for a new run. One under a memory limit only if all of [`LOW_MEMORY_TRIES`] had their turn.
fn still_counts(record: &CacheRecord) -> bool {
    record.status == "ok" && record.output_blob.is_some() && super::words::all_new(record) && (record.gpu_memory_limit.is_none() || record.metadata.contains_key("low_memory_tries"))
}

/// A try's status if it says nothing about ComfyUI: something else was on the GPU, or a text came from the cache.
const SPOILED: &str = "spoiled";

/// The try that finished fastest, or the first one if none did, as that's how ComfyUI comes. A spoiled one goes before all others, as it could
/// have been the fastest: then the case has no time.
fn best_try(mut tries: Vec<(&str, ComfyCellOutput)>) -> (&str, ComfyCellOutput) {
    if let Some(spoiled) = tries.iter().position(|(_, output)| output.status == SPOILED) {
        return tries.swap_remove(spoiled);
    }
    let time = |output: &ComfyCellOutput| (output.status == "ok").then(|| output.warm_median_s.or(output.cold_s)).flatten().unwrap_or(f64::INFINITY);
    tries.into_iter().reduce(|best, next| if time(&next.1) < time(&best.1) { next } else { best }).unwrap_or_default()
}

/// Parse the structured `COZY_COMFY_RESULT_JSON=...` payload (and fallback stderr/tracebacks)
/// emitted by a remote ComfyUI cell invocation. Never truncates or discards tracebacks.
pub fn parse_comfy_cell_output(stdout: &str, stderr: &str) -> ComfyCellOutput {
    for line in stdout.lines().rev() {
        let trimmed = line.trim();
        if let Some(json_str) = trimmed.strip_prefix(COMFY_RESULT_MARKER)
            && let Ok(mut parsed) = serde_json::from_str::<ComfyCellOutput>(json_str)
        {
            if parsed.status != "ok" {
                let stderr_trim = stderr.trim();
                match (&mut parsed.error, stderr_trim.is_empty()) {
                    (None, false) => {
                        parsed.error = Some(stderr_trim.to_owned());
                    }
                    (Some(existing), false)
                        if !existing.contains(stderr_trim) && !stderr_trim.contains(existing.as_str()) =>
                    {
                        existing.push_str("\n--- stderr ---\n");
                        existing.push_str(stderr_trim);
                    }
                    _ => {}
                }
            }
            if parsed.warm_median_s.is_none() {
                parsed.warm_median_s = median_f64(&parsed.warm_times_s).map(round3);
            }
            return parsed;
        }
    }

    // Legacy / raw crash fallback: capture full stdout+stderr so tracebacks are never lost.
    let combined = combine_diagnostics(stdout, stderr);
    let lower = combined.to_ascii_lowercase();
    let status = if is_oom_text(&lower) {
        "oom".to_owned()
    } else {
        "error".to_owned()
    };
    ComfyCellOutput {
        status,
        error: Some(if combined.is_empty() {
            "ComfyUI remote cell exited without emitting COZY_COMFY_RESULT_JSON".to_owned()
        } else {
            combined
        }),
        ..ComfyCellOutput::default()
    }
}

/// First-class ComfyUI benchmark runner executing real ComfyUI workflows on a
/// rented GPU pod over `cozy machine ssh` inside ComfyUI's own isolated venv.
#[derive(Debug, Clone)]
pub struct ComfyRunner {
    cozy_bin: PathBuf,
    comfy_dir: String,
    gpu_memory_limit: Option<u64>,
    warm_runs: usize,
    refresh: bool,
    dry_run: bool,
}

impl ComfyRunner {
    pub fn new(cozy_bin: PathBuf, warm_runs: usize, refresh: bool, dry_run: bool) -> Self {
        Self {
            cozy_bin,
            comfy_dir: DEFAULT_POD_COMFY_DIR.to_owned(),
            gpu_memory_limit: None,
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

    /// ComfyUI has no such limit: another process holds the rest of the GPU's memory while a case runs, as if the GPU were smaller.
    pub fn with_gpu_memory_limit(mut self, limit: Option<u64>) -> Self {
        self.gpu_memory_limit = limit;
        self
    }

    /// Ask Cozy to evict idle GPU residency and pause speculative `ahead` prewarm on `pod_name`
    /// (`cozy machine evict <pod>`) so Cozy never holds VRAM during ComfyUI execution.
    pub fn evict_cozy_gpu(&self, pod_name: &str) {
        if self.dry_run {
            return;
        }
        let mut cmd = Command::new(&self.cozy_bin);
        cmd.env_remove("COZY_HOME")
            .args(["machine", "evict", pod_name]);
        match cmd.output() {
            Ok(out) if out.status.success() => {
                println!("[comfy] evicted Cozy idle GPU residency & paused prewarm on `{pod_name}`");
            }
            Ok(out) => {
                let msg = combine_diagnostics(
                    &String::from_utf8_lossy(&out.stdout),
                    &String::from_utf8_lossy(&out.stderr),
                );
                eprintln!(
                    "warning: [comfy] `cozy machine evict {pod_name}` returned non-zero (older pod/CLI?): {msg}"
                );
            }
            Err(err) => {
                eprintln!("warning: [comfy] failed to invoke `cozy machine evict {pod_name}`: {err}");
            }
        }
    }

    /// Re-enable speculative `ahead` prewarm on `pod_name` (`cozy machine evict <pod> --resume`)
    /// after ComfyUI completes and before Cozy benchmarks run.
    pub fn resume_cozy_prewarm(&self, pod_name: &str) {
        if self.dry_run {
            return;
        }
        let mut cmd = Command::new(&self.cozy_bin);
        cmd.env_remove("COZY_HOME")
            .args(["machine", "evict", pod_name, "--resume"]);
        let _ = cmd.output();
    }

    /// Purge downloaded ComfyUI HuggingFace model weights (`<comfy_dir>/hf/hub`, `<comfy_dir>/hf/xet`)
    /// and dangling symlinks under `<comfy_dir>/ComfyUI/models` on `pod_name`.
    ///
    /// Called after each model's case group completes (and before Cozy starts on the same pod) so
    /// multi-model ComfyUI matrices never accumulate 150+ GiB of HF cache and trigger
    /// `machine_disk_full` on 200–300 GiB GPU pods (`ev-025`).
    pub fn cleanup_hf_cache(&self, pod_name: &str) {
        if self.dry_run {
            return;
        }
        let script = build_cleanup_hf_cache_script(&self.comfy_dir);
        match run_pod_shell_raw(&self.cozy_bin, pod_name, &script) {
            Ok((true, _, _)) => {
                println!(
                    "[comfy] purged ComfyUI HF weight cache under `{}/hf` on `{pod_name}`",
                    self.comfy_dir
                );
            }
            Ok((false, stdout, stderr)) => {
                let msg = combine_diagnostics(&stdout, &stderr);
                eprintln!(
                    "warning: [comfy] failed to purge HF cache under `{}/hf` on `{pod_name}`: {msg}",
                    self.comfy_dir
                );
            }
            Err(err) => {
                eprintln!(
                    "warning: [comfy] failed invoking HF cache cleanup on `{pod_name}`: {err}"
                );
            }
        }
    }

    /// Idle-GPU preflight check: evicts idle Cozy residency / pauses speculative prewarm, then runs
    /// `nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader`
    /// on `pod_name` and aborts immediately if `> 1024 MiB` remains in use.
    pub fn ensure_idle_gpu(&self, pod_name: &str) -> Result<u64> {
        if self.dry_run {
            return Ok(0);
        }
        self.evict_cozy_gpu(pod_name);
        let script = "nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader\n";
        let mut last_err = None;
        for attempt in 0..4 {
            let (ok, stdout, stderr) = run_pod_shell_raw(&self.cozy_bin, pod_name, script)?;
            if !ok {
                return Err(EvalError::Runner(format!(
                    "FATAL PREFLIGHT: failed to query GPU idle state via nvidia-smi on pod `{pod_name}`: {}",
                    combine_diagnostics(&stdout, &stderr)
                )));
            }
            let apps = parse_nvidia_smi_compute_apps(&stdout);
            match validate_gpu_idle(pod_name, &apps, IDLE_GPU_MAX_USED_MIB) {
                Ok(used) => return Ok(used),
                Err(err) => {
                    last_err = Some(err);
                    if attempt < 3 {
                        std::thread::sleep(std::time::Duration::from_secs(2));
                    }
                }
            }
        }
        Err(last_err.unwrap_or_else(|| {
            EvalError::Runner(format!("FATAL PREFLIGHT: GPU not idle on pod `{pod_name}`"))
        }))
    }

    /// Bootstrap isolated ComfyUI venv, pinned upstream source, custom nodes, and
    /// [`COMFY_PINNED_DEPS`] on `pod_name` if not already installed under `comfy_dir`.
    pub fn ensure_installed(&self, pod_name: &str, models: &[ModelBenchSpec]) -> Result<()> {
        if self.dry_run {
            return Ok(());
        }
        let need_h3 = models.iter().any(|m| m.id == "minimax-h3");
        let script = build_bootstrap_shell_script(&self.comfy_dir, need_h3);
        let (ok, stdout, stderr) = run_pod_shell_raw(&self.cozy_bin, pod_name, &script)?;
        if !ok {
            let diag = combine_diagnostics(&stdout, &stderr);
            eprintln!("[comfy] bootstrap failed on `{pod_name}`:\n{diag}");
            return Err(EvalError::Runner(format!(
                "FATAL PREFLIGHT: ComfyUI bootstrap failed on pod `{pod_name}`:\n{diag}"
            )));
        }
        Ok(())
    }

    /// Probe ComfyUI git SHA, `custom_nodes`, `comfy-kitchen`, `torch`, `transformers`, and
    /// `gpu_sku` on `pod_name` via `cozy machine ssh` BEFORE executing any workload.
    pub fn probe_fingerprint(&self, pod_name: &str, gpu_sku: &str) -> Result<BTreeMap<String, Value>> {
        let dir = &self.comfy_dir;
        let script = format!(
            "set -eu\n\
             DIR='{dir}'\n\
             COMFY_SRC=\"$DIR/ComfyUI\"\n\
             [ -d \"$COMFY_SRC\" ] || COMFY_SRC=\"$DIR\"\n\
             SHA=$(git -C \"$COMFY_SRC\" rev-parse --short HEAD 2>/dev/null || cat \"$DIR/.comfyui_sha\" 2>/dev/null || echo 'missing')\n\
             NODES=$(if [ -d \"$COMFY_SRC/custom_nodes\" ]; then for d in \"$COMFY_SRC/custom_nodes\"/*; do [ -d \"$d\" ] || continue; b=$(basename \"$d\"); s=$(git -C \"$d\" rev-parse --short HEAD 2>/dev/null || cat \"$d/.node_sha\" 2>/dev/null || echo ''); [ -n \"$s\" ] && printf '%s@%s,' \"$b\" \"$s\"; done; fi)\n\
             PY=\"$DIR/.venv/bin/python\"\n\
             [ -x \"$PY\" ] || PY=\"$(command -v python3 || echo python3)\"\n\
             KITCHEN=$(\"$PY\" -c 'import importlib.metadata as m; print(m.version(\"comfy-kitchen\"))' 2>/dev/null || echo 'none')\n\
             TORCH=$(\"$PY\" -c 'import torch; print(torch.__version__)' 2>/dev/null || echo 'none')\n\
             TRANSFORMERS=$(\"$PY\" -c 'import importlib.metadata as m; print(m.version(\"transformers\"))' 2>/dev/null || echo 'none')\n\
             printf 'comfyui_sha=%s\\ncustom_nodes=%s\\ncomfy_kitchen=%s\\ntorch=%s\\ntransformers=%s\\n' \"$SHA\" \"$NODES\" \"$KITCHEN\" \"$TORCH\" \"$TRANSFORMERS\"\n"
        );

        let (ok, stdout, stderr) = run_pod_shell_raw(&self.cozy_bin, pod_name, &script)?;
        if !ok {
            return Err(EvalError::Runner(format!(
                "pod `{pod_name}` ComfyUI fingerprint probe failed:\n{}",
                combine_diagnostics(&stdout, &stderr)
            )));
        }
        let mut fp = BTreeMap::new();
        fp.insert("gpu_sku".to_owned(), Value::String(normalize_gpu_id(gpu_sku)));
        for line in stdout.lines() {
            if let Some((k, v)) = line.split_once('=') {
                fp.insert(k.trim().to_owned(), Value::String(v.trim().to_owned()));
            }
        }
        Ok(fp)
    }

    /// Run (or return cached) a real ComfyUI benchmark cell on `pod_name` for `(model, case, gpu_sku)`.
    ///
    /// - Uploads any reference images/videos to `<comfy_dir>/inputs/`.
    /// - Runs the pinned ComfyUI workflow on ComfyUI's own server, started by `<comfy_dir>/.venv/bin/python`.
    /// - Under a memory limit it's tried in each of [`LOW_MEMORY_TRIES`], and the fastest that finishes is the record. On 12 and
    ///   16 GB cards (`GpuProfile::lowvram_retry`) the next one follows only where memory ran out.
    /// - Pulls the rendered `.png`/`.webp`/`.mp4` back from the pod and stores it in
    ///   `cache/blobs/<sha256>.<ext>` via [`BenchCache::store_blob`].
    /// - On failure, prints the FULL traceback to stderr immediately and records it verbatim in
    ///   `CacheRecord.error`.
    pub fn run_case(
        &self,
        cache: &BenchCache,
        pod_name: &str,
        gpu_sku: &str,
        model: &ModelBenchSpec,
        case: &PromptCase,
        base_fingerprint: &BTreeMap<String, Value>,
    ) -> Result<CacheRecord> {
        let case = &super::runners::at_our_size(model, case);
        let gpu_norm = normalize_gpu_id(gpu_sku);
        let profile: Option<&GpuProfile> = gpu_profile(&gpu_norm);

        if case.requires_references() && case.ref_paths.is_empty() {
            return Err(EvalError::Manifest(format!(
                "FATAL PREFLIGHT: case `{}` (category `{}`) requires reference images, but `ref_paths` is empty",
                case.id, case.category
            )));
        }
        for p in &case.ref_paths {
            let abs = cache.blob_abs_path(p);
            if !abs.is_file() {
                return Err(EvalError::Manifest(format!(
                    "FATAL PREFLIGHT: case `{}` reference file missing on disk: `{}`",
                    case.id,
                    abs.display()
                )));
            }
        }
        if !comfy_model_supported(&model.id) {
            return Err(EvalError::Config(format!(
                "ComfyUI runner has no recipe for model `{}` (supported: {})",
                model.id,
                COMFY_SUPPORTED_MODELS.join(", ")
            )));
        }
        if !case.ref_paths.is_empty()
            && matches!(model.id.as_str(), "p-h3-image" | "minimax-h3-image")
        {
            return Err(EvalError::Config(format!(
                "the ComfyUI workflow for `{}` is T2I-only and cannot accept reference images for case `{}`",
                model.id, case.id
            )));
        }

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

        let lowvram_retry = self.gpu_memory_limit.is_some() || profile.is_some_and(|p| p.lowvram_retry);
        let retry_flag_tiers = if lowvram_retry { &LOW_MEMORY_TRIES[..] } else { &LOW_MEMORY_TRIES[..1] };

        let build_fp_and_flags = |tier_flag: &str| -> (BTreeMap<String, Value>, Vec<String>) {
            let mut fp = base_fingerprint.clone();
            fp.entry("gpu_sku".to_owned())
                .or_insert_with(|| Value::String(gpu_norm.clone()));
            // These two ran beside ComfyUI's server until 27 December 2026, so without its dynamic memory. Records of that don't count.
            if matches!(model.id.as_str(), "p-h3-image" | "minimax-h3-image") {
                fp.insert("run_by".to_owned(), Value::String("server".to_owned()));
            }
            if let Some(ref dt) = matched_weight_dtype {
                fp.insert("weight_dtype".to_owned(), Value::String(dt.clone()));
            }
            if !model.comfy_recipe_flags.is_empty() {
                fp.insert(
                    "recipe_flags".to_owned(),
                    Value::String(model.comfy_recipe_flags.join(" ")),
                );
            }
            let mut flag_vec = Vec::new();
            for f in &model_precision_flags {
                for tok in f.split_whitespace() {
                    flag_vec.push(tok.to_owned());
                }
            }
            flag_vec.extend(tier_flag.split_whitespace().map(str::to_owned));
            if !flag_vec.is_empty() {
                fp.insert("flags".to_owned(), Value::String(flag_vec.join(" ")));
            }
            (fp, flag_vec)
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
                let key = super::cache::with_gpu_memory_limit(key, self.gpu_memory_limit)?;
                if let Some(hit) = cache.get_record("comfyui", &key)?
                    && still_counts(&hit)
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
            let key = super::cache::with_gpu_memory_limit(key, self.gpu_memory_limit)?;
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
                gpu_memory_limit: self.gpu_memory_limit,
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

        // Upload any reference files to `<comfy_dir>/inputs/` on the pod.
        let mut remote_ref_paths = Vec::with_capacity(case.ref_paths.len());
        for (idx, p) in case.ref_paths.iter().enumerate() {
            let local_abs = cache.blob_abs_path(p);
            let ext = local_abs
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("png");
            let sha_prefix: String = ref_sha256s
                .get(idx)
                .map(|s| s.chars().take(12).collect())
                .unwrap_or_else(|| format!("ref{idx}"));
            let remote_path = format!(
                "{}/inputs/{}_{}_{}.{}",
                self.comfy_dir,
                shell_safe(&case.id),
                idx,
                shell_safe(&sha_prefix),
                shell_safe(ext)
            );
            upload_pod_file(&self.cozy_bin, pod_name, &local_abs, &remote_path)?;
            remote_ref_paths.push(remote_path);
        }

        let mut tries: Vec<(&str, ComfyCellOutput)> = Vec::new();
        for &tier_flag in retry_flag_tiers {
            let (_, flag_vec) = build_fp_and_flags(tier_flag);
            let comfy_flags = filter_comfy_server_flags(&flag_vec);

            let job_json = json!({
                "comfy_dir": self.comfy_dir,
                "model": model.id,
                "case_id": case.id,
                "category": case.category,
                "media_kind": case.media_kind,
                "pictures": (0..=self.warm_runs).map(|run| json!({"prompt": super::words::of_run(&case.prompt, run), "seed": case.seed + run as u64})).collect::<Vec<_>>(),
                "width": case.width,
                "height": case.height,
                "steps": model.default_steps,
                "flags": comfy_flags,
                "ref_paths": remote_ref_paths,
                "gpu_sku": gpu_norm,
                "gpu_memory_limit": self.gpu_memory_limit,
                "idle_gpu_max_mib": IDLE_GPU_MAX_USED_MIB,
            });

            let job_slug = format!("{}_{}", shell_safe(&model.id), shell_safe(&case.id));
            let remote_job_path = format!("{}/results/job_{job_slug}.json", self.comfy_dir);
            upload_pod_bytes(
                &self.cozy_bin,
                pod_name,
                serde_json::to_string_pretty(&job_json)?.as_bytes(),
                &remote_job_path,
            )?;

            let runner_cmd = build_remote_cell_shell_script(&self.comfy_dir, &remote_job_path);
            let (ok, stdout, stderr) = run_pod_shell_raw(&self.cozy_bin, pod_name, &runner_cmd)?;
            let parsed = parse_comfy_cell_output(&stdout, &stderr);

            let works = ok && parsed.status == "ok";
            if !works {
                let err_text = parsed
                    .error
                    .clone()
                    .unwrap_or_else(|| combine_diagnostics(&stdout, &stderr));
                eprintln!(
                    "[comfy] {}/{} on {pod_name} ({gpu_norm}) with `{tier_flag}` failed (status={}):\n{err_text}",
                    model.id, case.id, parsed.status
                );
            }
            let short = parsed.status == "oom" || parsed.error.as_deref().is_some_and(|error| is_oom_text(&error.to_ascii_lowercase()));
            let spoiled = parsed.status == SPOILED;
            tries.push((tier_flag, parsed));
            if spoiled {
                break;
            }
            // Under a limit all are tried, as the first that finishes may be the slowest.
            if self.gpu_memory_limit.is_none() && (works || !short) {
                break;
            }
        }
        let outcomes = (tries.len() > 1).then(|| tries.iter().map(|(flags, output)| outcome(flags, output)).collect());
        let (final_tier_flag, mut last_parsed) = best_try(tries);
        last_parsed.tries = outcomes.unwrap_or_default();

        // Pull the rendered media blob back from the pod if execution succeeded.
        let mut downloaded_blob: Option<(Vec<u8>, String)> = None;
        if last_parsed.status == "ok" {
            if let Some(ref remote_out) = last_parsed.output_path {
                match download_pod_file(&self.cozy_bin, pod_name, remote_out) {
                    Ok(bytes) if !bytes.is_empty() => {
                        let ext = last_parsed
                            .output_ext
                            .clone()
                            .or_else(|| {
                                Path::new(remote_out)
                                    .extension()
                                    .and_then(|s| s.to_str())
                                    .map(str::to_owned)
                            })
                            .unwrap_or_else(|| {
                                if case.media_kind.eq_ignore_ascii_case("video") {
                                    "mp4".to_owned()
                                } else {
                                    "png".to_owned()
                                }
                            });
                        downloaded_blob = Some((bytes, ext));
                    }
                    Ok(_) => {
                        let msg = format!(
                            "ComfyUI rendered empty output file at `{remote_out}` on pod `{pod_name}`"
                        );
                        eprintln!("[comfy] ERROR: {msg}");
                        last_parsed.status = "error".to_owned();
                        last_parsed.error = Some(msg);
                    }
                    Err(err) => {
                        let msg = format!(
                            "failed to download ComfyUI output blob `{remote_out}` from pod `{pod_name}`: {err}"
                        );
                        eprintln!("[comfy] ERROR: {msg}");
                        last_parsed.status = "error".to_owned();
                        last_parsed.error = Some(msg);
                    }
                }
            } else {
                let msg = format!(
                    "ComfyUI cell {}/{} reported status=ok but returned no output_path",
                    model.id, case.id
                );
                eprintln!("[comfy] ERROR: {msg}");
                last_parsed.status = "error".to_owned();
                last_parsed.error = Some(msg);
            }
        }

        let (mut fp, all_flags) = build_fp_and_flags(final_tier_flag);
        // Merge live runtime fingerprint fields reported by the cell driver (comfyui_sha,
        // comfy_kitchen, torch, transformers, custom_nodes) while keeping `gpu_sku`.
        for (k, v) in &last_parsed.comfy_fingerprint {
            fp.insert(k.clone(), v.clone());
        }
        fp.insert("gpu_sku".to_owned(), Value::String(gpu_norm.clone()));

        materialize_comfy_record(
            cache,
            pod_name,
            &gpu_norm,
            self.gpu_memory_limit,
            model,
            case,
            &ref_sha256s,
            fp,
            &all_flags,
            matched_lane,
            matched_weight_dtype,
            fp8_fallback,
            &last_parsed,
            downloaded_blob.as_ref().map(|(b, e)| (b.as_slice(), e.as_str())),
        )
    }
}

/// Persist a [`ComfyCellOutput`] and optional downloaded media bytes into [`BenchCache`]
/// (`cache/blobs/<sha256>.<ext>` via [`BenchCache::store_blob`] + `cache/comfyui/<key>.json`).
#[allow(clippy::too_many_arguments)]
pub fn materialize_comfy_record(
    cache: &BenchCache,
    pod_name: &str,
    gpu_norm: &str,
    gpu_memory_limit: Option<u64>,
    model: &ModelBenchSpec,
    case: &PromptCase,
    ref_sha256s: &[String],
    fp: BTreeMap<String, Value>,
    all_flags: &[String],
    matched_lane: Option<String>,
    matched_weight_dtype: Option<String>,
    fp8_fallback: bool,
    parsed: &ComfyCellOutput,
    blob: Option<(&[u8], &str)>,
) -> Result<CacheRecord> {
    let now = Timestamp::now().to_string();
    let mut output_blob = None;
    let mut output_sha256 = None;
    let mut width = parsed.width.or(case.width);
    let mut height = parsed.height.or(case.height);
    let mut media_kind = case.media_kind.clone();

    if let Some((bytes, ext)) = blob {
        let (sha, rel) = cache.store_blob(bytes, ext)?;
        let ext_lower = ext.trim_start_matches('.').to_ascii_lowercase();
        if ext_lower == "mp4" || ext_lower == "webm" || ext_lower == "mov" {
            media_kind = "video".to_owned();
        } else if let Ok((w, h, _)) = decode_image_file_rgb(&cache.blob_abs_path(&rel)) {
            width = Some(w);
            height = Some(h);
        }
        output_sha256 = Some(sha);
        output_blob = Some(rel);
    }

    let cache_key = comfy_cache_key(
        &model.id,
        &case.id,
        gpu_norm,
        &fp,
        &case.prompt,
        ref_sha256s,
        Some(case.seed),
        model.default_steps,
        case.width,
        case.height,
    )?;
    let cache_key = super::cache::with_gpu_memory_limit(cache_key, gpu_memory_limit)?;

    let warm_median_s = parsed
        .warm_median_s
        .or_else(|| median_f64(&parsed.warm_times_s))
        .map(round3);
    let cold_s = parsed.cold_s.map(round3);
    let wall_s = warm_median_s.or(cold_s);
    let status = if parsed.status == "ok" && output_blob.is_some() {
        "ok".to_owned()
    } else if parsed.status == "oom" {
        "oom".to_owned()
    } else {
        "failed".to_owned()
    };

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
    if !parsed.pictures.is_empty() {
        metadata.insert(super::words::PICTURES.to_owned(), Value::Array(parsed.pictures.clone()));
    }
    if !parsed.stages_s.is_empty() {
        metadata.insert("stages_s".to_owned(), serde_json::to_value(&parsed.stages_s)?);
    }
    if !parsed.tries.is_empty() {
        metadata.insert("low_memory_tries".to_owned(), Value::Array(parsed.tries.clone()));
    }

    let mut telemetry = KernelTelemetry {
        peak_vram_mib: parsed.peak_vram_mib,
        step_ms: parsed.steps_ms.clone(),
        ..KernelTelemetry::default()
    };
    for (stage, secs) in &parsed.stages_s {
        telemetry.stages_ms.insert(stage.clone(), round3(secs * 1000.0));
    }

    let flags_joined = all_flags.join(" ");
    let notes = if flags_joined.is_empty() {
        format!("ComfyUI run on pod {pod_name}")
    } else {
        format!("ComfyUI run on pod {pod_name} (flags: {flags_joined})")
    };

    let rec = CacheRecord {
        arm: "comfyui".to_owned(),
        cache_key,
        case_id: case.id.clone(),
        cold_s,
        comfy_fingerprint: fp,
        cozy_version: None,
        created_at: now,
        error: parsed.error.clone(),
        execution_s: warm_median_s.or(cold_s),
        fal_endpoint: None,
        gpu_sku: Some(gpu_norm.to_owned()),
        gpu_memory_limit,
        height,
        kernel_setting: None,
        lane: matched_lane,
        media_kind,
        metadata,
        model: model.id.clone(),
        notes,
        output_blob,
        output_sha256,
        precision: matched_weight_dtype,
        prompt_original: case.prompt.clone(),
        prompt_sent: case.prompt.clone(),
        ref_paths: case.ref_paths.clone(),
        ref_sha256s: ref_sha256s.to_vec(),
        rewrite_s: None,
        run_id: None,
        seed: Some(case.seed),
        source: "live".to_owned(),
        status,
        steps: model.default_steps,
        telemetry,
        track: "comfyui".to_owned(),
        wall_s,
        warm_median_s,
        warm_times_s: parsed.warm_times_s.iter().copied().map(round3).collect(),
        width,
        worker_sha: None,
    };
    cache.put_record(&rec)?;
    Ok(rec)
}

// ---------------------------------------------------------------------------
// Pod SSH transport & embedded remote ComfyUI driver
// ---------------------------------------------------------------------------

fn cozy_cmd(cozy_bin: &Path) -> Command {
    let mut cmd = Command::new(cozy_bin);
    cmd.env_remove("COZY_HOME");
    cmd
}

fn run_pod_shell_raw(cozy_bin: &Path, pod_name: &str, script: &str) -> Result<(bool, String, String)> {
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
    Ok((out.status.success(), stdout, stderr))
}

fn upload_pod_bytes(cozy_bin: &Path, pod_name: &str, bytes: &[u8], remote_path: &str) -> Result<()> {
    let remote_dir = Path::new(remote_path)
        .parent()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|| "/tmp".to_owned());
    let cmd_str = format!(
        "mkdir -p '{}' && cat > '{}'",
        shell_escape_single(&remote_dir),
        shell_escape_single(remote_path)
    );
    let mut child = cozy_cmd(cozy_bin)
        .args(["machine", "ssh", pod_name, &cmd_str])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| {
            EvalError::Runner(format!(
                "cozy machine ssh {pod_name} upload `{remote_path}` failed to spawn: {e}"
            ))
        })?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(bytes)?;
    }
    let out = child.wait_with_output()?;
    if !out.status.success() {
        return Err(EvalError::Runner(format!(
            "upload `{remote_path}` to pod `{pod_name}` failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        )));
    }
    Ok(())
}

fn upload_pod_file(cozy_bin: &Path, pod_name: &str, local_path: &Path, remote_path: &str) -> Result<()> {
    let bytes = std::fs::read(local_path)?;
    upload_pod_bytes(cozy_bin, pod_name, &bytes, remote_path)
}

fn download_pod_file(cozy_bin: &Path, pod_name: &str, remote_path: &str) -> Result<Vec<u8>> {
    let cmd_str = format!("cat '{}'", shell_escape_single(remote_path));
    let out = cozy_cmd(cozy_bin)
        .args(["machine", "ssh", pod_name, &cmd_str])
        .output()
        .map_err(|e| {
            EvalError::Runner(format!(
                "cozy machine ssh {pod_name} download `{remote_path}` failed to spawn: {e}"
            ))
        })?;
    if !out.status.success() {
        return Err(EvalError::Runner(format!(
            "download `{remote_path}` from pod `{pod_name}` failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        )));
    }
    Ok(out.stdout)
}

fn shell_escape_single(s: &str) -> String {
    s.replace('\'', "'\\''")
}

fn shell_safe(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        .collect()
}

fn is_oom_text(lower: &str) -> bool {
    lower.contains("out of memory")
        || lower.contains("cudaerrormemoryallocation")
        || lower.contains("cuda out of memory")
        || lower.contains("torch.outofmemoryerror")
        || lower.contains("vram grow failed")
}

fn filter_comfy_server_flags(flags: &[String]) -> Vec<String> {
    // Only forward real ComfyUI CLI flags (`--lowvram`, `--novram`, `--force-fp16`, `--fast ...`,
    // `--fp8_e4m3fn-unet`, `--fp8_e4m3fn-text-enc`). Drop synthetic marker flags like `--weight-dtype`.
    let mut out = Vec::new();
    let mut idx = 0;
    while idx < flags.len() {
        let tok = flags[idx].as_str();
        if tok == "--weight-dtype" || tok == "--hidiffusion-recipe" {
            idx += 2;
            continue;
        }
        out.push(flags[idx].clone());
        idx += 1;
    }
    out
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

fn combine_diagnostics(stdout: &str, stderr: &str) -> String {
    let out = stdout.trim();
    let err = stderr.trim();
    match (out.is_empty(), err.is_empty()) {
        (true, true) => String::new(),
        (false, true) => out.to_owned(),
        (true, false) => err.to_owned(),
        (false, false) => format!("{out}\n{err}"),
    }
}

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

/// Build the POSIX shell script that purges downloaded HuggingFace weight caches under
/// `<comfy_dir>/hf/{hub,xet}` and removes dangling symlinks under `<comfy_dir>/ComfyUI/models`,
/// while keeping the isolated `.venv`, upstream ComfyUI source, and custom nodes intact.
fn build_cleanup_hf_cache_script(comfy_dir: &str) -> String {
    let dir_esc = shell_escape_single(comfy_dir);
    format!(
        "set -eu\n\
         DIR='{dir_esc}'\n\
         rm -rf \"$DIR/hf/hub\" \"$DIR/hf/xet\"\n\
         if [ -d \"$DIR/ComfyUI/models\" ]; then\n\
           find \"$DIR/ComfyUI/models\" -type l ! -exec test -e {{}} \\; -delete 2>/dev/null || true\n\
         fi\n"
    )
}

/// Build the POSIX shell script that ensures ComfyUI, custom nodes, and [`COMFY_PINNED_DEPS`]
/// are installed inside `<comfy_dir>/.venv` on the rented pod (idempotent).
fn build_bootstrap_shell_script(comfy_dir: &str, need_h3: bool) -> String {
    let dir_esc = shell_escape_single(comfy_dir);
    let deps_json = serde_json::to_string(COMFY_PINNED_DEPS).unwrap_or_else(|_| "[]".to_owned());
    let mut nodes = Vec::new();
    for &(subdir, repo, sha) in COMFY_CUSTOM_NODES {
        if need_h3 && (subdir == "pdd-acc" || subdir == "multistream") {
            nodes.push(json!([subdir, repo, sha]));
        }
    }
    let nodes_json = serde_json::to_string(&nodes).unwrap_or_else(|_| "[]".to_owned());
    format!(
        r#"set -eu
DIR='{dir_esc}'
mkdir -p "$DIR/home" "$DIR/cache" "$DIR/hf" "$DIR/uvcache" "$DIR/python" "$DIR/results" "$DIR/inputs"
export PATH="$DIR:$PATH"
export HOME="$DIR/home" XDG_CACHE_HOME="$DIR/cache" HF_HOME="$DIR/hf" UV_CACHE_DIR="$DIR/uvcache"
export UV_PYTHON_INSTALL_DIR="$DIR/python" HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
export UV_HTTP_TIMEOUT=300
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HUGGINGFACE_HUB_CACHE HF_HUB_CACHE HF_TOKEN_PATH
# Triton JIT (PyTorch 2.14+ _bmm_outer_product_kernel for Qwen/Llama text encoders) compiles
# driver.c via gcc + libc6-dev, and curl fetches uv; slim Cozy worker containers omit all three (ev-025).
if ! command -v gcc >/dev/null 2>&1 || [ ! -f /usr/include/stdio.h ] || ! command -v curl >/dev/null 2>&1; then
  apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends gcc libc6-dev curl
fi
cd "$DIR"
if ! command -v uv >/dev/null 2>&1; then
  curl -fsSL --retry 3 -o uv.tar.gz "https://github.com/astral-sh/uv/releases/download/{UV_VERSION}/uv-x86_64-unknown-linux-gnu.tar.gz"
  echo "{UV_SHA256}  uv.tar.gz" | sha256sum -c -
  tar -xzOf uv.tar.gz uv-x86_64-unknown-linux-gnu/uv > uv.tmp
  chmod +x uv.tmp
  mv -f uv.tmp uv
  rm uv.tar.gz
fi
if [ ! -x "$DIR/.venv/bin/python" ]; then
  uv venv --python 3.12 "$DIR/.venv"
fi
PY="$DIR/.venv/bin/python"
"$PY" - <<'PY'
import json, os, re, subprocess, sys, tarfile, urllib.request
from pathlib import Path

comfy_dir = Path.cwd()
comfy_src = comfy_dir / "ComfyUI"
sha_marker = comfy_dir / ".comfyui_sha"
want_sha = "{COMFY_UPSTREAM_SHA}"

def extract_github(dst: Path, repo: str, sha: str):
    dst.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"https://codeload.github.com/{{repo}}/tar.gz/{{sha}}") as r:
        with tarfile.open(fileobj=r, mode="r|gz") as t:
            for item in t:
                if not item.isfile():
                    continue
                folder, item.name = item.name.split("/", 1)
                if not folder.endswith(sha):
                    raise ValueError(f"unverified archive folder {{folder}} != {{sha}}")
                t.extract(item, dst, filter="data")

if not (comfy_src / "main.py").is_file() or (sha_marker.is_file() and sha_marker.read_text().strip() != want_sha[:12]):
    extract_github(comfy_src, "{COMFY_UPSTREAM_REPO}", want_sha)
    sha_marker.write_text(want_sha[:12] + "\n")

for subdir, repo, sha in json.loads('{nodes_json}'):
    dst = comfy_src / "custom_nodes" / subdir
    if not (dst / ".node_sha").is_file():
        extract_github(dst, repo, sha)
        (dst / ".node_sha").write_text(sha[:12] + "\n")

deps_marker = comfy_dir / ".deps_installed"
pinned = json.loads('{deps_json}')
pin_sig = json.dumps(pinned)
if not deps_marker.is_file() or deps_marker.read_text().strip() != pin_sig:
    torch_pkgs = [p for p in pinned if re.match(r'^torch(vision|audio)?(\b|==)', p)]
    other_pkgs = [p for p in pinned if p not in torch_pkgs]
    if torch_pkgs:
        subprocess.check_call([
            "uv", "pip", "install", "--python", sys.executable,
            "--extra-index-url", "{COMFY_PYTORCH_INDEX_URL}",
            "--index-strategy", "unsafe-best-match",
            *torch_pkgs,
        ])
    req_lines = (comfy_src / "requirements.txt").read_text().splitlines()
    filtered = [r for r in req_lines if not re.match(r'^torch(vision|audio)?\b', r)]
    (comfy_dir / "req.txt").write_text("\n".join(filtered) + "\n")
    subprocess.check_call([
        "uv", "pip", "install", "--python", sys.executable,
        "-r", str(comfy_dir / "req.txt"),
        *other_pkgs,
    ])
    deps_marker.write_text(pin_sig + "\n")
PY
"#
    )
}

/// Build the POSIX shell command that launches the embedded ComfyUI cell driver inside
/// `<comfy_dir>/.venv/bin/python` for `remote_job_path`.
fn build_remote_cell_shell_script(comfy_dir: &str, remote_job_path: &str) -> String {
    let dir_esc = shell_escape_single(comfy_dir);
    let job_esc = shell_escape_single(remote_job_path);
    format!(
        r#"set -eu
DIR='{dir_esc}'
export HOME="$DIR/home" XDG_CACHE_HOME="$DIR/cache" HF_HOME="$DIR/hf" UV_CACHE_DIR="$DIR/uvcache"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 HF_XET_HIGH_PERFORMANCE=1 PYTHONUNBUFFERED=1
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HUGGINGFACE_HUB_CACHE HF_HUB_CACHE HF_TOKEN_PATH
mkdir -p "$DIR/home" "$DIR/cache" "$DIR/hf" "$DIR/results" "$DIR/inputs"
PY="$DIR/.venv/bin/python"
if [ ! -x "$PY" ]; then
  echo "COMFY_VENV_MISSING: $PY not found — bootstrap ComfyUI first" >&2
  exit 2
fi
exec "$PY" - '{job_esc}' <<'COZY_COMFY_DRIVER_EOF'
{COMFY_REMOTE_DRIVER_SRC}
COZY_COMFY_DRIVER_EOF
"#
    )
}

/// Embedded ComfyUI cell runner executed ONLY inside ComfyUI's own isolated pod venv.
/// Never swallows exceptions or tracebacks (`traceback.format_exc()` always emitted + returned).
const COMFY_REMOTE_DRIVER_SRC: &str = r#"
import atexit
import glob
import importlib.metadata as md
import json
import os
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
import uuid
from pathlib import Path

JOB = json.loads(Path(sys.argv[1]).read_text())
WORK = Path(JOB["comfy_dir"])
COMFY_DIR = WORK / "ComfyUI"
MODELS_DIR = COMFY_DIR / "models"
OUT_DIR = WORK / "results"
VENV_PY = WORK / ".venv/bin/python"
MARKER = "COZY_COMFY_RESULT_JSON="


def emit(payload: dict) -> None:
    print(MARKER + json.dumps(payload), flush=True)


def collect_fingerprint() -> dict:
    fp = {"gpu_sku": JOB.get("gpu_sku", "unknown")}
    sha_file = WORK / ".comfyui_sha"
    if sha_file.is_file():
        fp["comfyui_sha"] = sha_file.read_text().strip()
    else:
        try:
            fp["comfyui_sha"] = subprocess.check_output(
                ["git", "-C", str(COMFY_DIR), "rev-parse", "--short", "HEAD"],
                text=True, stderr=subprocess.DEVNULL,
            ).strip()
        except Exception:
            fp["comfyui_sha"] = "unknown"
    for key, pkg in [
        ("comfy_kitchen", "comfy-kitchen"),
        ("torch", "torch"),
        ("transformers", "transformers"),
    ]:
        try:
            fp[key] = md.version(pkg)
        except Exception:
            fp[key] = "none"
    nodes = []
    cn_dir = COMFY_DIR / "custom_nodes"
    if cn_dir.is_dir():
        for d in sorted(cn_dir.iterdir()):
            if not d.is_dir():
                continue
            nf = d / ".node_sha"
            if nf.is_file():
                nodes.append(f"{d.name}@{nf.read_text().strip()}")
    fp["custom_nodes"] = ",".join(nodes)
    return fp


def used_mib() -> float:
    out = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True, timeout=10,
    )
    return float(out.splitlines()[0].strip())


def gpu_processes() -> dict:
    """Each process on the GPU with its memory in MiB."""
    out = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"], text=True, timeout=10)
    rows = [line.split(",") for line in out.splitlines() if "," in line]
    return {pid.strip(): float(mib) if mib.strip().isdigit() else 0.0 for pid, mib in rows}


class Spoiled(RuntimeError):
    """This run says nothing about how fast ComfyUI is."""


# Cozy's own executor may stay on the GPU, idle and with little memory.
IDLE = gpu_processes()


class RestOfTheGpu:
    """Another process that holds the GPU's memory but for `limit` bytes, until this one ends."""
    HOLD = (
        "import sys, torch\n"
        "free = torch.cuda.mem_get_info()[0]\n"
        "held = torch.empty(max(free - int(sys.argv[1]), 0), dtype=torch.uint8, device='cuda')\n"
        "print(torch.cuda.mem_get_info()[0], flush=True)\n"
        "sys.stdin.read()\n"
    )
    held_mib = 0.0
    processes = 0

    def __init__(self, limit: int):
        before = used_mib()
        self.proc = subprocess.Popen([str(VENV_PY), "-c", self.HOLD, str(limit)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        atexit.register(self.stop)
        free = self.proc.stdout.readline().strip()
        if not free or int(free) > limit + (64 << 20):
            raise RuntimeError(f"at most {limit} bytes of the GPU should be free, but it's {free or 'unknown'}")
        RestOfTheGpu.held_mib = used_mib() - before
        RestOfTheGpu.processes = 1

    def stop(self) -> None:
        self.proc.stdin.close()
        self.proc.wait(timeout=30)


class NvmlPeak:
    """The most of the GPU's memory that ComfyUI had, and whether anything else ran on the GPU meanwhile."""
    def __init__(self, interval: float = 0.15):
        self.interval = interval
        self.peak_mib = 0.0
        self.shared = False
        self.seen = False
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._t.start()

    def stop(self) -> float:
        self._stop.set()
        self._t.join(timeout=2.0)
        return max(self.peak_mib - RestOfTheGpu.held_mib, 0.0)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.peak_mib = max(self.peak_mib, used_mib())
                now = gpu_processes()
                new = len(now.keys() - IDLE.keys())
                self.seen |= new > RestOfTheGpu.processes
                self.shared |= new > 1 + RestOfTheGpu.processes or any(now.get(pid, 0.0) > mib + 64 for pid, mib in IDLE.items())
            except Exception:
                pass
            self._stop.wait(self.interval)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def dl_file(repo: str, path: str, folder: str, target_name: str | None = None) -> Path:
    from huggingface_hub import hf_hub_download
    dst_dir = MODELS_DIR / folder
    dst_dir.mkdir(parents=True, exist_ok=True)
    name = target_name or Path(path).name
    dst = dst_dir / name
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    cached = hf_hub_download(repo_id=repo, filename=path, token=False)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(cached, dst)
    return dst


def tail_file(path: Path, max_chars: int = 4000) -> str:
    try:
        txt = path.read_text(errors="replace")
        return txt[-max_chars:]
    except Exception:
        return ""


class ComfyServer:
    def __init__(self, flags: list[str], log_path: Path):
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.log_path = log_path
        self.cmd = [
            str(VENV_PY), str(COMFY_DIR / "main.py"),
            "--listen", "127.0.0.1", "--port", str(self.port),
            "--disable-auto-launch", "--disable-metadata", "--output-directory", str(OUT_DIR),
            *flags,
        ]
        self.proc = None
        self._log_f = None

    def start(self, timeout_s: float = 180.0) -> None:
        self._log_f = open(self.log_path, "w", encoding="utf-8", errors="replace")
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        self.proc = subprocess.Popen(
            self.cmd, cwd=str(COMFY_DIR), stdout=self._log_f, stderr=subprocess.STDOUT,
            text=True, env=env, preexec_fn=os.setsid,
        )
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if self.proc.poll() is not None:
                self._log_f.flush()
                log_tail = tail_file(self.log_path)
                raise RuntimeError(
                    f"ComfyUI server exited early (rc={self.proc.returncode}):\n{log_tail}"
                )
            try:
                with urllib.request.urlopen(f"{self.url}/system_stats", timeout=2) as r:
                    if r.status == 200:
                        return
            except Exception:
                time.sleep(0.5)
        self._log_f.flush()
        raise TimeoutError(
            f"ComfyUI server did not become ready within {timeout_s}s:\n{tail_file(self.log_path)}"
        )

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
                self.proc.wait(timeout=15)
            except Exception:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except Exception:
                    pass
            self.proc = None
        if self._log_f is not None:
            try:
                self._log_f.close()
            except Exception:
                pass

    def run_graph(self, graph: dict, prefix: str) -> dict:
        import websocket
        client_id = str(uuid.uuid4())
        ws = websocket.create_connection(f"ws://127.0.0.1:{self.port}/ws?clientId={client_id}", timeout=600)
        ws.settimeout(600)
        mon = NvmlPeak(0.15)
        mon.start()
        t0 = time.perf_counter()
        try:
            body = json.dumps({"prompt": graph, "client_id": client_id}).encode()
            req = urllib.request.Request(f"{self.url}/prompt", data=body, headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    pid = json.loads(resp.read().decode())["prompt_id"]
            except urllib.error.HTTPError as e:
                err_body = e.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"ComfyUI /prompt HTTP {e.code}: {err_body}")

            cur_node = None
            cur_t0 = t0
            stages = {}
            steps_ms = []
            last_step_t = None
            last_step_val = 0

            while True:
                raw = ws.recv()
                now = time.perf_counter()
                if isinstance(raw, bytes):
                    continue
                msg = json.loads(raw)
                mtype = msg.get("type")
                data = msg.get("data") or {}
                if data.get("prompt_id") and data.get("prompt_id") != pid:
                    continue
                if mtype == "executing":
                    nid = data.get("node")
                    if cur_node is not None:
                        cls = graph.get(cur_node, {}).get("class_type", cur_node)
                        stages[cls] = round(stages.get(cls, 0.0) + (now - cur_t0), 3)
                    cur_node = nid
                    cur_t0 = now
                    if nid is None:
                        break
                    cls = graph.get(nid, {}).get("class_type", "")
                    last_step_t = now if cls in ("KSampler", "SamplerCustomAdvanced", "SamplerCustom") else None
                    last_step_val = 0
                elif mtype == "progress":
                    if data.get("node") is not None and str(data["node"]) != str(cur_node):
                        continue
                    val = int(data.get("value") or 0)
                    if last_step_t is not None and val > last_step_val:
                        dt = now - last_step_t
                        for _ in range(val - last_step_val):
                            steps_ms.append(round((dt / (val - last_step_val)) * 1000.0, 2))
                        last_step_t = now
                        last_step_val = val
                elif mtype == "execution_error":
                    exc_type = data.get("exception_type", "ExecutionError")
                    exc_msg = data.get("exception_message", "")
                    tb_lines = data.get("traceback") or []
                    tb_text = "".join(tb_lines) if isinstance(tb_lines, list) else str(tb_lines)
                    full_err = f"{exc_type}: {exc_msg}\n{tb_text}\n--- server log ---\n{tail_file(self.log_path, 2000)}"
                    raise RuntimeError(full_err)
                elif mtype == "execution_interrupted":
                    raise RuntimeError(f"execution_interrupted\n{tail_file(self.log_path, 2000)}")

            e2e_s = round(time.perf_counter() - t0, 3)
            peak_mib = mon.stop()
            ws.close()
            if mon.shared:
                raise Spoiled("something else ran on the GPU meanwhile, so this time doesn't count")

            # Locate the rendered output artifact via /history/<pid> or prefix glob.
            out_path = None
            try:
                with urllib.request.urlopen(f"{self.url}/history/{pid}", timeout=10) as r:
                    hist = json.loads(r.read().decode()).get(pid, {})
                    for node_out in (hist.get("outputs") or {}).values():
                        for key in ("images", "videos", "gifs"):
                            for item in node_out.get(key) or []:
                                fn = item.get("filename")
                                sub = item.get("subfolder") or ""
                                if fn:
                                    cand = (OUT_DIR / sub / fn) if sub else (OUT_DIR / fn)
                                    if cand.is_file():
                                        out_path = cand
                                        break
                            if out_path:
                                break
                        if out_path:
                            break
            except Exception:
                pass
            if out_path is None:
                cands = sorted(
                    (Path(p) for p in glob.glob(str(OUT_DIR / f"{prefix}*")) if Path(p).is_file()),
                    key=lambda p: p.stat().st_mtime,
                )
                if cands:
                    out_path = cands[-1]
            if out_path is None:
                raise RuntimeError(f"ComfyUI graph finished without writing output matching prefix `{prefix}` under {OUT_DIR}")

            return {
                "e2e_s": e2e_s,
                "alone_on_gpu": mon.seen or None,
                "peak_vram_mib": peak_mib,
                "stages_s": stages,
                "steps_ms": steps_ms,
                "output_path": str(out_path),
            }
        except Exception as exc:
            mon.stop()
            if mon.shared and not isinstance(exc, Spoiled):
                exc = Spoiled(f"something else ran on the GPU as ComfyUI failed: {exc}")
            try:
                ws.close()
            except Exception:
                pass
            raise exc


def render_graph(tmpl: dict, vals: dict) -> dict:
    out = {}
    for nid, node in tmpl.items():
        inp = {}
        for k, v in node["inputs"].items():
            if isinstance(v, str) and v.startswith("$"):
                inp[k] = vals[v[1:]]
            else:
                inp[k] = v
        out[nid] = {"class_type": node["class_type"], "inputs": inp}
    return out


GRAPHS = {
    "qwen-image-2": {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "qwen_image_2.1_int8_convrot.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "QwenImage21Cache", "inputs": {"model": ["1", 0], "device": "auto", "dtype": "default"}},
        "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_8b_int8_convrot.safetensors", "type": "qwen_image", "device": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_2.1_vae_bf16.safetensors"}},
        "5": {"class_type": "TextEncodeQwenImage21", "inputs": {"clip": ["3", 0], "prompt": "$prompt", "negative_prompt": "", "resolution": 1024}},
        "6": {"class_type": "EmptyLatentImage", "inputs": {"width": "$width", "height": "$height", "batch_size": 1}},
        "7": {"class_type": "KSampler", "inputs": {"model": ["2", 0], "seed": "$seed", "steps": "$steps", "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "positive": ["5", 0], "negative": ["5", 1], "latent_image": ["6", 0], "denoise": 1.0}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["4", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "$prefix"}},
    },
    "minimax-h3": {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "minimax_h3_fl2va_pruned_int8_convrot.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "type": "minimax", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_int8_convrot.safetensors"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
        "5": {"class_type": "MiniMaxH3SigmaShift", "inputs": {"model": ["1", 0], "shift_video": 12.0, "shift_audio": 3.0}},
        "6": {"class_type": "ModelAttentionBackend", "inputs": {"model": ["18", 0], "attention": "comfy kitchen attention"}},
        "7": {"class_type": "BlockSparseAttention", "inputs": {"model": ["6", 0], "selection": "sol-attn", "selection.tau": 1.0, "start_percent": 0.4434782451819378, "end_percent": 1.0, "dense_blocks": "0,1", "min_tokens": 0, "extra_tokens": 0, "sink_conditioning": "exact_kv_and_rows", "verbose": False}},
        "22": {"class_type": "H3MSTextEncoderCache", "inputs": {"clip": ["2", 0], "enabled": True, "weight_cache": False, "cond_cache_entries": 0, "cache_ram_reserve_gb": 12.0}},
        "8": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {"clip": ["22", 0], "vae": ["3", 0], "prompt": "$prompt", "width": 1344, "height": 768, "length": 362}},
        "9": {"class_type": "BasicGuider", "inputs": {"model": ["7", 0], "conditioning": ["8", 0]}},
        "10": {"class_type": "RandomNoise", "inputs": {"noise_seed": "$seed"}},
        "11": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "13": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["10", 0], "guider": ["9", 0], "sampler": ["11", 0], "sigmas": ["18", 1], "latent_image": ["8", 1]}},
        "14": {"class_type": "VAEDecode", "inputs": {"samples": ["13", 0], "vae": ["3", 0]}},
        "15": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["13", 0], "vae": ["4", 0]}},
        "16": {"class_type": "CreateVideo", "inputs": {"images": ["14", 0], "audio": ["15", 0], "fps": 24.0, "bit_depth": 8}},
        "17": {"class_type": "SaveVideo", "inputs": {"video": ["16", 0], "filename_prefix": "$prefix", "format": "mp4", "format.codec": "h264"}},
        "18": {"class_type": "MiniMaxH3PDDAccApply", "inputs": {"model": ["5", 0], "pdd_file": "MiniMax-H3-FL2VA-Acc-8Step.safetensors", "nfe": "8", "lora_strength": 1.0, "head_strength": 1.0, "on_off_grid": "error", "partition": "", "enabled": True, "partition_check": "error"}},
    },
}


GRAPHS["minimax-h3-image"] = {
    "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "minimax_h3_image_pruned_int8_convrot.safetensors", "weight_dtype": "default"}},
    "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "type": "minimax", "device": "default"}},
    "3": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_image_vae_fp16.safetensors"}},
    "4": {"class_type": "MiniMaxH3ImageConditioning", "inputs": {"clip": ["2", 0], "vae": ["3", 0], "prompt": "$prompt", "width": "$width", "height": "$height"}},
    "5": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}},
    "6": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "seed": "$seed", "steps": "$steps", "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["4", 1], "denoise": 1.0}},
    "7": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["3", 0]}},
    "8": {"class_type": "SaveImage", "inputs": {"images": ["7", 0], "filename_prefix": "$prefix"}},
}
GRAPHS["p-h3-image"] = {
    "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "p-h3-image_int8_convrot.safetensors", "weight_dtype": "default"}},
    "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "p-h3-image_text_encoder_int8_convrot.safetensors", "type": "minimax", "device": "default"}},
    "3": {"class_type": "VAELoader", "inputs": {"vae_name": "p-h3-image_vae_bf16.safetensors"}},
    "4": {"class_type": "MiniMaxH3SigmaShift", "inputs": {"model": ["1", 0], "shift_video": 1.0, "shift_audio": 1.0}},
    "5": {"class_type": "PH3ImageConditioning", "inputs": {"clip": ["2", 0], "vae": ["3", 0], "prompt": "$prompt", "width": "$width", "height": "$height"}},
    "6": {"class_type": "BasicGuider", "inputs": {"model": ["4", 0], "conditioning": ["5", 0]}},
    "7": {"class_type": "RandomNoise", "inputs": {"noise_seed": "$seed"}},
    "8": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
    "9": {"class_type": "ManualSigmas", "inputs": {"sigmas": "1.0, 0.984753, 0.967905, 0.951688, 0.925372, 0.881923, 0.810083, 0.528718, 0.0"}},
    "10": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["7", 0], "guider": ["6", 0], "sampler": ["8", 0], "sigmas": ["9", 0], "latent_image": ["5", 1]}},
    "11": {"class_type": "VAEDecode", "inputs": {"samples": ["10", 0], "vae": ["3", 0]}},
    "12": {"class_type": "SaveImage", "inputs": {"images": ["11", 0], "filename_prefix": "$prefix"}},
}


def run_server_model(model: str, graph_key: str, flags: list[str], base_vals: dict) -> dict:
    case_id = JOB["case_id"]
    srv = ComfyServer(flags, OUT_DIR / f"comfy_{model}_{case_id}.log")
    cold_s = None
    warm_times_s = []
    peak_mib = 0.0
    first_out = None
    last_stages = {}
    last_steps = []
    pictures = []
    encoder = next(node["class_type"] for node in GRAPHS[graph_key].values() if "$prompt" in node["inputs"].values())
    try:
        srv.start()
        for it, picture in enumerate(JOB["pictures"]):
            tier = "cold" if it == 0 else f"w{it}"
            prefix = f"comfy_{model}_{case_id}_{tier}"
            vals = dict(base_vals, prompt=picture["prompt"], seed=picture["seed"], prefix=prefix)
            g = render_graph(GRAPHS[graph_key], vals)
            res = srv.run_graph(g, prefix)
            if it == 0:
                cold_s = res["e2e_s"]
            else:
                warm_times_s.append(res["e2e_s"])
            peak_mib = max(peak_mib, float(res.get("peak_vram_mib") or 0.0))
            first_out = first_out or res["output_path"]
            last_stages = res.get("stages_s") or {}
            last_steps = res.get("steps_ms") or []
            if encoder not in last_stages:
                raise Spoiled(f"ComfyUI had the text of `{tier}` in its cache, so its time doesn't count")
            pictures.append(dict(picture, e2e_s=res["e2e_s"], alone_on_gpu=res["alone_on_gpu"], text_encoded_s=last_stages[encoder]))
    finally:
        srv.stop()
    return {
        "cold_s": cold_s,
        "warm_times_s": warm_times_s,
        "warm_median_s": round(statistics.median(warm_times_s), 3) if warm_times_s else cold_s,
        "peak_vram_mib": peak_mib,
        "output_path": first_out,
        "stages_s": last_stages,
        "steps_ms": last_steps,
        "pictures": pictures,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if sum(IDLE.values()) > JOB["idle_gpu_max_mib"]:
        raise Spoiled(f"something else is on the GPU already, with MiB by process: {IDLE}")
    model = JOB["model"]
    flags = list(JOB.get("flags") or [])
    w = int(JOB.get("width") or 1024)
    h = int(JOB.get("height") or 1024)
    steps = JOB.get("steps")
    if JOB.get("gpu_memory_limit"):
        RestOfTheGpu(int(JOB["gpu_memory_limit"]))

    if model == "p-h3-image":
        dl_file("PrunaAI/P-H3-Image-comfy", "diffusion_models/p-h3-image_int8_convrot.safetensors", "diffusion_models")
        dl_file("PrunaAI/P-H3-Image-comfy", "text_encoders/p-h3-image_text_encoder_int8_convrot.safetensors", "text_encoders")
        dl_file("PrunaAI/P-H3-Image-comfy", "vae/p-h3-image_vae_bf16.safetensors", "vae")
        res = run_server_model(model, model, flags, {"width": w, "height": h})
    elif model == "minimax-h3-image":
        dl_file("Comfy-Org/MiniMax-H3", "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "text_encoders")
        dl_file("Comfy-Org/MiniMax-H3-Image", "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors", "diffusion_models")
        dl_file("Comfy-Org/MiniMax-H3-Image", "vae/minimax_h3_image_vae_fp16.safetensors", "vae")
        res = run_server_model(model, model, flags, {"width": int(JOB.get("width") or 2048), "height": int(JOB.get("height") or 2048), "steps": int(steps or 6)})
    elif model == "qwen-image-2":
        dl_file("Comfy-Org/Qwen-Image-2.1", "text_encoders/qwen3vl_8b_int8_convrot.safetensors", "text_encoders")
        dl_file("Comfy-Org/Qwen-Image-2.1", "diffusion_models/qwen_image_2.1_int8_convrot.safetensors", "diffusion_models")
        dl_file("Comfy-Org/Qwen-Image-2.1", "vae/qwen_image_2.1_vae_bf16.safetensors", "vae")
        res = run_server_model(model, "qwen-image-2", flags, {"width": w, "height": h, "steps": int(steps or 40)})
    elif model == "minimax-h3":
        dl_file("Comfy-Org/MiniMax-H3", "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "text_encoders")
        dl_file("Comfy-Org/MiniMax-H3", "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors", "diffusion_models")
        dl_file("Comfy-Org/MiniMax-H3", "vae/minimax_h3_video_vae_int8_convrot.safetensors", "vae")
        dl_file("Comfy-Org/MiniMax-H3", "vae/minimax_h3_audio_vae_fp32.safetensors", "vae")
        dl_file("alibaba-pai/MiniMax-H3-Acc-LoRAs", "MiniMax-H3-FL2VA-Acc-8Step.safetensors", "pdd_acc")
        res = run_server_model(model, "minimax-h3", flags, {})
    else:
        raise ValueError(f"unsupported ComfyUI model: {model}")

    out_p = res.get("output_path")
    out_ext = Path(out_p).suffix.lstrip(".").lower() if out_p else None
    emit({
        "status": "ok",
        "error": None,
        "cold_s": res.get("cold_s"),
        "warm_times_s": res.get("warm_times_s") or [],
        "warm_median_s": res.get("warm_median_s"),
        "peak_vram_mib": res.get("peak_vram_mib"),
        "output_path": out_p,
        "output_ext": out_ext,
        "width": res.get("width") or w,
        "height": res.get("height") or h,
        "stages_s": res.get("stages_s") or {},
        "steps_ms": res.get("steps_ms") or [],
        "pictures": res["pictures"],
        "comfy_fingerprint": collect_fingerprint(),
    })


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        tb = traceback.format_exc()
        sys.stderr.write(tb + "\n")
        sys.stderr.flush()
        lower = tb.lower()
        st = "spoiled" if isinstance(exc, Spoiled) else "oom" if any(short in lower for short in ("out of memory", "cudaerrormemoryallocation", "vram grow failed")) else "error"
        emit({
            "status": st,
            "error": tb,
            "cold_s": None,
            "warm_times_s": [],
            "warm_median_s": None,
            "peak_vram_mib": None,
            "output_path": None,
            "output_ext": None,
            "width": None,
            "height": None,
            "stages_s": {},
            "steps_ms": [],
            "comfy_fingerprint": collect_fingerprint(),
        })
        sys.exit(1)
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::schema::find_model_spec;

    #[test]
    fn idle_gpu_preflight_parser_and_validator() {
        // 1. Empty output -> idle (0 MiB)
        let apps_empty = parse_nvidia_smi_compute_apps("");
        assert!(apps_empty.is_empty());
        assert_eq!(validate_gpu_idle("pod-a", &apps_empty, IDLE_GPU_MAX_USED_MIB).unwrap(), 0);

        // 2. Small desktop/driver allocation <= 1024 MiB -> allowed
        let small = "4201, /usr/lib/xorg/Xorg, 256 MiB\n4202, /usr/bin/monitor, 128 MiB\n";
        let apps_small = parse_nvidia_smi_compute_apps(small);
        assert_eq!(apps_small.len(), 2);
        assert_eq!(apps_small[0].pid, 4201);
        assert_eq!(apps_small[0].process_name, "/usr/lib/xorg/Xorg");
        assert_eq!(apps_small[0].used_mib, 256);
        assert_eq!(validate_gpu_idle("pod-a", &apps_small, IDLE_GPU_MAX_USED_MIB).unwrap(), 384);

        // 3. Resident Cozy worker using 18432 MiB -> FATAL PREFLIGHT abort with exact PID/process/MiB
        let busy = "9123, /usr/local/bin/cozy, 18432 MiB\n";
        let apps_busy = parse_nvidia_smi_compute_apps(busy);
        assert_eq!(apps_busy.len(), 1);
        let err = validate_gpu_idle("h100-pod", &apps_busy, IDLE_GPU_MAX_USED_MIB)
            .expect_err("must abort when > 1024 MiB is in use");
        let msg = err.to_string();
        assert!(msg.contains("FATAL PREFLIGHT"), "got: {msg}");
        assert!(msg.contains("9123"), "must report exact PID, got: {msg}");
        assert!(
            msg.contains("process=/usr/local/bin/cozy "),
            "must report exact process name, got: {msg}"
        );
        assert!(msg.contains("18432 MiB"), "must report exact MiB, got: {msg}");

        // 4. Multiple processes individually < 1024 MiB whose sum > 1024 MiB -> abort
        let multi = "100, python3, 700 MiB\n101, worker, 500 MiB\n";
        let apps_multi = parse_nvidia_smi_compute_apps(multi);
        let err_multi = validate_gpu_idle("pod-m", &apps_multi, IDLE_GPU_MAX_USED_MIB).unwrap_err();
        assert!(err_multi.to_string().contains("1200 MiB"));

        // 5. `[N/A]` memory column doesn't panic
        let na = "555, /usr/bin/probe, [N/A]\n";
        let apps_na = parse_nvidia_smi_compute_apps(na);
        assert_eq!(apps_na.len(), 1);
        assert_eq!(apps_na[0].used_mib, 0);
    }

    #[test]
    fn parse_comfy_cell_output_captures_blob_timings_fingerprint_and_full_tracebacks() {
        // 1. Success JSON with blob path, cold/warm timings, and fingerprint
        let ok_stdout = concat!(
            "loading model...\n",
            "COZY_COMFY_RESULT_JSON={\"status\":\"ok\",\"error\":null,\"cold_s\":14.231,\"warm_times_s\":[2.411,2.389],\"warm_median_s\":2.4,\"peak_vram_mib\":24576.0,\"output_path\":\"/var/tmp/cozy-bench-comfy/results/comfy_fibo2_t2i_w2.png\",\"output_ext\":\"png\",\"width\":1024,\"height\":1024,\"stages_s\":{\"denoise\":1.9},\"steps_ms\":[620.0,410.0],\"comfy_fingerprint\":{\"comfyui_sha\":\"08915eed4d82\",\"comfy_kitchen\":\"0.2.44\",\"torch\":\"2.14.1+cu130\",\"transformers\":\"4.52.0\"}}\n"
        );
        let parsed = parse_comfy_cell_output(ok_stdout, "");
        assert_eq!(parsed.status, "ok");
        assert!(parsed.error.is_none());
        assert_eq!(parsed.cold_s, Some(14.231));
        assert_eq!(parsed.warm_times_s, vec![2.411, 2.389]);
        assert_eq!(parsed.warm_median_s, Some(2.4));
        assert_eq!(
            parsed.output_path.as_deref(),
            Some("/var/tmp/cozy-bench-comfy/results/comfy_fibo2_t2i_w2.png")
        );
        assert_eq!(
            parsed.comfy_fingerprint.get("comfy_kitchen").and_then(Value::as_str),
            Some("0.2.44")
        );

        // 2. Full traceback capture on Python exception (NEVER swallowed to just exception name!)
        let tb = "Traceback (most recent call last):\n  File \"<stdin>\", line 412, in main\n  File \"comfy/sd.py\", line 88, in load_clip\nRuntimeError: missing key 'text_model.weight' in checkpoint\n";
        let err_json = serde_json::to_string(&json!({
            "status": "error",
            "error": tb,
            "cold_s": null,
            "warm_times_s": [],
            "warm_median_s": null,
            "comfy_fingerprint": {"comfyui_sha": "08915eed4d82", "torch": "2.14.1+cu130"}
        }))
        .unwrap();
        let err_stdout = format!("COZY_COMFY_RESULT_JSON={err_json}\n");
        let parsed_err = parse_comfy_cell_output(&err_stdout, "");
        assert_eq!(parsed_err.status, "error");
        let saved_err = parsed_err.error.as_deref().unwrap();
        assert!(saved_err.contains("Traceback (most recent call last):"));
        assert!(saved_err.contains("missing key 'text_model.weight'"));

        // 3. Process crash without marker preserves full stderr traceback and detects OOM
        let oom_stderr = "Traceback (most recent call last):\n  File \"main.py\", line 12\ntorch.OutOfMemoryError: CUDA out of memory. Tried to allocate 4.00 GiB\n";
        let parsed_oom = parse_comfy_cell_output("", oom_stderr);
        assert_eq!(parsed_oom.status, "oom");
        assert!(parsed_oom.error.as_deref().unwrap().contains("CUDA out of memory"));
    }

    #[test]
    fn materialize_comfy_record_stores_real_blob_and_preserves_traceback() {
        let dir = tempfile::tempdir().unwrap();
        let cache = BenchCache::open(dir.path()).unwrap();
        let model = find_model_spec("qwen-image-2").unwrap();
        let case = PromptCase {
            id: "t2i".to_owned(),
            title: "T2I".to_owned(),
            category: "t2i".to_owned(),
            media_kind: "image".to_owned(),
            prompt: "a brass lantern on cobblestone".to_owned(),
            cozy_prompt: None,
            ref_paths: Vec::new(),
            ref_roles: Vec::new(),
            seed: 42,
            width: Some(16),
            height: Some(12),
            aspect_ratio: Some("4:3".to_owned()),
            duration_s: None,
            expect_audio: false,
            is_human: false,
            expect_scene_change: false,
            expected_text: Vec::new(),
            expected_outputs: Vec::new(),
            item: None,
        };

        // 1. Success path stores real PNG bytes in `cache/blobs/<sha256>.png` and populates record
        let rgb = vec![120u8; 16 * 12 * 3];
        let png_bytes = strassen_media::encode_png_rgb(&rgb, 16, 12).unwrap();
        let mut fp = BTreeMap::new();
        fp.insert("comfyui_sha".to_owned(), Value::String("08915eed4d82".to_owned()));
        fp.insert("comfy_kitchen".to_owned(), Value::String("0.2.44".to_owned()));
        fp.insert("torch".to_owned(), Value::String("2.14.1+cu130".to_owned()));
        fp.insert("transformers".to_owned(), Value::String("4.52.0".to_owned()));
        fp.insert("gpu_sku".to_owned(), Value::String("h100-sxm5-80gb".to_owned()));

        let ok_out = ComfyCellOutput {
            status: "ok".to_owned(),
            error: None,
            cold_s: Some(9.512),
            warm_times_s: vec![1.822, 1.798],
            warm_median_s: Some(1.81),
            peak_vram_mib: Some(16384.0),
            output_path: Some("/var/tmp/cozy-bench-comfy/results/out.png".to_owned()),
            output_ext: Some("png".to_owned()),
            width: Some(16),
            height: Some(12),
            stages_s: BTreeMap::new(),
            steps_ms: vec![450.0, 310.0],
            pictures: vec![json!({"prompt": "a fox", "seed": 1}), json!({"prompt": "Take 2: a fox", "seed": 2}), json!({"prompt": "Take 3: a fox", "seed": 3})],
            comfy_fingerprint: fp.clone(),
            tries: Vec::new(),
        };

        let rec = materialize_comfy_record(
            &cache,
            "h100-pod",
            "h100-sxm5-80gb",
            None,
            &model,
            &case,
            &[],
            fp.clone(),
            &[],
            Some("int8".to_owned()),
            Some("int8_convrot".to_owned()),
            false,
            &ok_out,
            Some((&png_bytes, "png")),
        )
        .unwrap();

        assert!(still_counts(&rec));
        let mut same_words = rec.clone();
        same_words.metadata.remove(super::super::words::PICTURES);
        assert!(!still_counts(&same_words));
        // Under a limit, one from before the three tries doesn't.
        let mut limited = CacheRecord { gpu_memory_limit: Some(6 << 30), ..rec.clone() };
        assert!(!still_counts(&limited));
        limited.metadata.insert("low_memory_tries".to_owned(), Value::Array(Vec::new()));
        assert!(still_counts(&limited));

        assert_eq!(rec.status, "ok");
        assert_eq!(rec.track, "comfyui");
        assert!(rec.output_blob.as_deref().unwrap().starts_with("blobs/"));
        assert!(rec.output_blob.as_deref().unwrap().ends_with(".png"));
        assert!(rec.output_sha256.is_some());
        assert!(cache.blob_abs_path(rec.output_blob.as_deref().unwrap()).is_file());
        assert_eq!(rec.width, Some(16));
        assert_eq!(rec.height, Some(12));
        assert_eq!(rec.cold_s, Some(9.512));
        assert_eq!(rec.warm_times_s, vec![1.822, 1.798]);
        assert_eq!(rec.warm_median_s, Some(1.81));
        assert_eq!(
            rec.comfy_fingerprint.get("transformers").and_then(Value::as_str),
            Some("4.52.0")
        );
        // Persisted cleanly in `cache/comfyui/`
        let reloaded = cache.get_record("comfyui", &rec.cache_key).unwrap().unwrap();
        assert_eq!(reloaded.output_sha256, rec.output_sha256);

        // 2. Error path preserves full traceback verbatim in `CacheRecord.error`
        let err_tb = "Traceback (most recent call last):\n  File \"<stdin>\", line 99\nValueError: bad tensor shape [1, 16, 64, 64]\n";
        let err_out = ComfyCellOutput {
            status: "error".to_owned(),
            error: Some(err_tb.to_owned()),
            ..ComfyCellOutput::default()
        };
        let mut fp_err = fp;
        fp_err.insert("flags".to_owned(), Value::String("--lowvram".to_owned()));
        let err_rec = materialize_comfy_record(
            &cache,
            "h100-pod",
            "h100-sxm5-80gb",
            None,
            &model,
            &case,
            &[],
            fp_err,
            &["--lowvram".to_owned()],
            Some("int8".to_owned()),
            Some("int8_convrot".to_owned()),
            false,
            &err_out,
            None,
        )
        .unwrap();
        assert_eq!(err_rec.status, "failed");
        assert!(err_rec.output_blob.is_none());
        assert_eq!(err_rec.error.as_deref(), Some(err_tb));
    }

    #[test]
    fn the_fastest_low_memory_try_that_finishes_counts() {
        let ended = |status: &str, warm: Option<f64>, error: Option<&str>| ComfyCellOutput { status: status.to_owned(), warm_median_s: warm, error: error.map(str::to_owned), ..ComfyCellOutput::default() };
        let [as_it_comes, estimates, novram] = LOW_MEMORY_TRIES;
        let slow_first = vec![(as_it_comes, ended("ok", Some(90.0), None)), (estimates, ended("oom", None, Some("CUDA out of memory"))), (novram, ended("ok", Some(60.0), None))];
        assert_eq!(best_try(slow_first).0, novram);
        let spoiled_first = vec![(as_it_comes, ended(SPOILED, None, Some("something else ran on the GPU"))), (novram, ended("ok", Some(23.9), None))];
        assert_eq!(best_try(spoiled_first).1.status, SPOILED);
        assert!(COMFY_REMOTE_DRIVER_SRC.contains(&format!("st = \"{SPOILED}\" if")));
        let none = vec![(as_it_comes, ended("oom", None, Some("first"))), (novram, ended("oom", None, Some("last")))];
        assert_eq!(best_try(none).1.error.as_deref(), Some("first"));
        assert_eq!(outcome(novram, &ended("oom", None, Some("Traceback\nRuntimeError: VRAM grow failed: 404404224 bytes\n")))["error"], "RuntimeError: VRAM grow failed: 404404224 bytes");
        assert!(is_oom_text("runtimeerror: vram grow failed: 404404224 bytes"));
        assert_eq!(filter_comfy_server_flags(&estimates.split_whitespace().map(str::to_owned).collect::<Vec<_>>()), ["--disable-dynamic-vram", "--lowvram"]);
    }

    /// ComfyUI turns its dynamic memory on in `main.py`, so a model that isn't run on its server is run without it.
    #[test]
    fn every_model_runs_on_comfyuis_own_server() {
        for model in COMFY_SUPPORTED_MODELS {
            assert!(COMFY_REMOTE_DRIVER_SRC.contains(&format!("\"{model}\"")) && !COMFY_REMOTE_DRIVER_SRC.contains("import comfy"), "{model}");
        }
    }

    #[test]
    fn comfy_supported_models_cover_all_required_catalog_models() {
        for required in [
            "p-h3-image",
            "minimax-h3-image",
            "qwen-image-2",
            "minimax-h3",
        ] {
            assert!(
                comfy_model_supported(required),
                "expected ComfyUI support for `{required}`"
            );
        }

        // T2I-only ComfyUI workflows must refuse reference-bearing cases loudly instead of
        // silently dropping refs.
        let dir = tempfile::tempdir().unwrap();
        let cache = BenchCache::open(dir.path().join("cache")).unwrap();
        let (_, ref_blob) = cache.put_blob_bytes(&[1u8; 32], "png").unwrap();
        let edit_case = PromptCase {
            id: "edit".to_owned(),
            title: "Edit".to_owned(),
            category: "edit".to_owned(),
            media_kind: "image".to_owned(),
            prompt: "recolor".to_owned(),
            cozy_prompt: None,
            ref_paths: vec![ref_blob],
            ref_roles: vec!["edit".to_owned()],
            seed: 42,
            width: Some(1024),
            height: Some(1024),
            aspect_ratio: Some("1:1".to_owned()),
            duration_s: None,
            expect_audio: false,
            is_human: false,
            expect_scene_change: true,
            expected_text: Vec::new(),
            expected_outputs: Vec::new(),
            item: None,
        };
        let runner = ComfyRunner::new(PathBuf::from("cozy"), 1, false, true);
        for t2i_only in ["p-h3-image", "minimax-h3-image"] {
            let model = crate::bench::schema::find_model_spec(t2i_only).unwrap();
            let err = runner
                .run_case(&cache, "pod", "h100-sxm5-80gb", &model, &edit_case, &BTreeMap::new())
                .expect_err("a T2I-only ComfyUI workflow must reject ref_paths");
            assert!(
                err.to_string().contains("T2I-only"),
                "expected T2I-only error for {t2i_only}, got: {err}"
            );
        }
    }

    #[test]
    fn cleanup_hf_cache_script_is_posix_and_preserves_venv() {
        let script = build_cleanup_hf_cache_script("/var/tmp/cozy-bench-comfy");
        assert!(script.starts_with("set -eu\n"));
        assert!(!script.contains("pipefail"));
        assert!(script.contains("rm -rf \"$DIR/hf/hub\" \"$DIR/hf/xet\""));
        assert!(script.contains("find \"$DIR/ComfyUI/models\" -type l"));
        assert!(!script.contains(".venv"));
    }
}
