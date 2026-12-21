//! `cozy-eval bench` CLI subcommand (`rc`, `seed-cache`, `status`, `run`, `kernel-sweep`, `report`, `serve`).

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Args, Subcommand};

use cozy_eval::bench::{
    BenchCache, BenchReportConfig, BenchScorers, ComfyRunner, ConsecutiveFailureGuard, CozyRunner,
    CozyRunnerConfig, DEFAULT_BENCH_DATASET, DEFAULT_MAX_CONSECUTIVE_FAILURES,
    DEFAULT_POD_COMFY_DIR, EXACT_KERNEL_MIN_SSIM, EXACT_REF_KERNEL_ID, FalRunner, GPU_PROFILES,
    KERNEL_SETTINGS, KernelSettingSpec, ModelBenchSpec, PodManager, PodRentOutcome, PromptCase,
    PromptRewriter, TARGET_GPU_IDS, comfy_model_supported, compute_kernel_ref_comparison,
    default_model_specs, detect_git_rc_tag, detect_machine_info, find_kernel_setting,
    find_model_spec, generate_report, gpu_profile, is_fatal_preflight_error,
    kernel_settings_for_arch, load_prompt_suite, normalize_gpu_id, resolve_hub_bench_suite,
    resolve_rc_version, score_record_if_needed, serve_reports, validate_prompt_suite_assets,
};
use cozy_eval::metrics::vlm_judge::{
    CozyLlamaJudge, DEFAULT_COZY_VLM_BATCH_SIZE, DEFAULT_COZY_VLM_TARGET, MAX_COZY_RUN_BATCH_SIZE,
    VieScoreJudge, VlmRubricPreset, validate_vlm_machine, validate_vlm_target,
};
use cozy_eval::{EvalError, Result};

use super::{NativeScorerArgs, VlmBackendArgs, load_optional_face_id_scorer, parse_csv_list};

const DEFAULT_CACHE_DIR: &str = "benchmarks/cache";
const DEFAULT_FALLBACK_GPU: &str = "h100-sxm5-80gb";

#[derive(Debug, Args)]
struct BenchSuiteArgs {
    /// TensorHub benchmark dataset (`<org>/<name>[@<rev>]`) containing `suite.json` and reference assets.
    #[arg(long, default_value = DEFAULT_BENCH_DATASET, value_name = "ORG/NAME[@REV]")]
    dataset: String,
    /// Optional local JSON prompt suite override (`PromptCase[]` or `{ "cases": [...] }`), bypassing `--dataset`.
    #[arg(long)]
    suite: Option<PathBuf>,
    /// Retired flag (fails loudly: use `--dataset <org/name[@rev]>` or `--suite <path.json>`).
    #[arg(long, hide = true)]
    refs_dir: Option<PathBuf>,
}

impl BenchSuiteArgs {
    fn load(&self) -> Result<Vec<PromptCase>> {
        if self.refs_dir.is_some() {
            return Err(EvalError::Config(format!(
                "`--refs-dir` has been retired: benchmark prompts and reference images are loaded from Cozy datasets (zero hardcoded refs). Use `--dataset <org/name[@rev]>` (default: `{DEFAULT_BENCH_DATASET}`) or `--suite <path.json>`."
            )));
        }
        if let Some(path) = self.suite.as_deref() {
            let cases = load_prompt_suite(path)?;
            validate_prompt_suite_assets(&cases)?;
            return Ok(cases);
        }
        let (cases, dir, pulled) = resolve_hub_bench_suite(&self.dataset, None)?;
        eprintln!(
            "Dataset {}{} ({}) materialized at {} ({} files, {} downloaded, {} cached)",
            pulled.dataset,
            pulled
                .release
                .as_deref()
                .map(|r| format!("@{r}"))
                .unwrap_or_default(),
            pulled.snapshot,
            dir.display(),
            pulled.total_files,
            pulled.downloaded_objects,
            pulled.cached_objects,
        );
        Ok(cases)
    }
}

#[derive(Debug, Args)]
pub(crate) struct BenchArgs {
    #[command(subcommand)]
    command: BenchCommand,
}

#[derive(Debug, Subcommand)]
#[allow(clippy::large_enum_variant)]
enum BenchCommand {
    /// All-in-one RC benchmark: pull dataset, run Cozy on a pod, judge all outputs via VLM, and build the HTML report.
    Rc(BenchRcArgs),
    /// Import verified v0.1.0 live outputs into the persistent content-addressed cache.
    SeedCache(SeedCacheArgs),
    /// Inspect cached benchmark counts, Cozy versions, ComfyUI SHAs, and covered GPUs.
    Status(StatusArgs),
    /// Run cached benchmarks across `fal`, `regression` (Old Cozy + 3-arm PE), and `comfyui` (7 GPUs).
    Run(BenchRunArgs),
    /// Sweep exact & lossy attention kernel settings for speed × quality (SSIM/MS-SSIM/PSNR + VIEScore vs `cudnn`).
    KernelSweep(KernelSweepArgs),
    /// Score cached outputs via `cozy-eval` and build a self-contained 5-tab interactive HTML report.
    Report(BenchReportArgs),
    /// Serve generated benchmark reports dynamically with a pure-Rust Tokio HTTP server.
    Serve(BenchServeArgs),
}

#[derive(Debug, Args)]
struct BenchRcArgs {
    /// Cozy GPU machine/pod name to run benchmarks and VLM judging on (`--on <machine>`).
    #[arg(long)]
    machine: String,
    /// Cozy SemVer 2.0.0 release/RC version label stamped onto new cache records
    /// (e.g. `0.29.0-rc.1`, `0.29.0-rc.2`, `0.29.0`). Auto-detected from
    /// `cozy machine show <machine> --json` if omitted.
    #[arg(long)]
    version: Option<String>,
    /// Output directory for `index.html`, `report-data.json`, and `assets/` (defaults to `reports/benchmark-<version>`).
    #[arg(long)]
    out: Option<PathBuf>,
    /// Persistent benchmark cache directory.
    #[arg(long, default_value = DEFAULT_CACHE_DIR)]
    cache_dir: PathBuf,
    /// Target GPU SKU override (auto-detected via `cozy machine show <machine>` if omitted).
    #[arg(long)]
    gpu: Option<String>,
    /// Optional Cozy baseline version ("Old Cozy") compared in Tab 3 (e.g. `0.29.0-rc.1`, `0.28.0`).
    /// Defaults to the immediately preceding SemVer version in cache.
    #[arg(long)]
    old_version: Option<String>,
    /// Optional comma-separated model IDs (defaults to built-in model catalog).
    #[arg(long)]
    models: Option<String>,
    /// Optional comma-separated case IDs (defaults to all cases in `--dataset` / `--suite`).
    #[arg(long)]
    cases: Option<String>,
    #[command(flatten)]
    suite_args: BenchSuiteArgs,
    /// Comma-separated regression/PE arms (`raw`, `official`, `qwen4`).
    #[arg(long, default_value = "raw")]
    arms: String,
    /// Optional Calcifer HTTP base URL for `official`/`qwen4` prompt rewriting.
    #[arg(long)]
    calcifer_url: Option<String>,
    /// Path to the `cozy` CLI binary.
    #[arg(long, default_value = "cozy")]
    cozy_bin: PathBuf,
    /// Optional Cozy worker/engine SHA override.
    #[arg(long)]
    worker_sha: Option<String>,
    /// Optional execution/precision lane forwarded via `--lane <lane>`.
    #[arg(long)]
    lane: Option<String>,
    /// Number of warm runs executed after the initial cold run.
    #[arg(long, default_value_t = 2)]
    warm_runs: usize,
    /// Per-invocation timeout in seconds.
    #[arg(long, default_value_t = 600)]
    timeout_secs: u64,
    /// Optional Cozy machine override for VLM judging (defaults to `--machine`).
    #[arg(long)]
    vlm_machine: Option<String>,
    /// Built-in Cozy VLM entrypoint used for automatic VLM judging.
    #[arg(long, default_value = DEFAULT_COZY_VLM_TARGET)]
    vlm_target: String,
    /// Prompts packed per `cozy run <vlm-target>` judging batch (clamped `1..=16`).
    #[arg(long, default_value_t = DEFAULT_COZY_VLM_BATCH_SIZE)]
    vlm_batch_size: usize,
    /// VLM evaluation rubric preset (`viescore`, `vlm-reward-rubric`, `vlm-aesthetic-rubric`).
    #[arg(long, default_value = "viescore")]
    vlm_preset: String,
    /// Isolated scratch Cozy project directory for VLM judging.
    #[arg(long)]
    project_dir: Option<PathBuf>,
    /// Ignore cached Cozy records and re-run Cozy jobs.
    #[arg(long)]
    refresh: bool,
    /// Recompute `cozy-eval` scores even when already cached in `cache/eval/`.
    #[arg(long)]
    rescore: bool,
    /// Run ComfyUI FIRST (on an idle GPU) before Cozy, then VLM-judge both Cozy and ComfyUI blobs into the 5-tab report.
    #[arg(long)]
    with_comfyui: bool,
    /// ComfyUI installation directory on the GPU pod (used with `--with-comfyui`).
    #[arg(long, default_value = DEFAULT_POD_COMFY_DIR)]
    comfy_dir: String,
    /// Ignore cached ComfyUI records and re-run ComfyUI cells (used with `--with-comfyui`).
    #[arg(long)]
    refresh_comfyui: bool,
    /// Abort immediately after N consecutive failed cells (`0` disables abort-early).
    #[arg(long, default_value_t = DEFAULT_MAX_CONSECUTIVE_FAILURES)]
    max_consecutive_failures: usize,
    /// Plan runs without executing remote GPU jobs or VLM judging.
    #[arg(long)]
    dry_run: bool,
    /// Enable strict live StepVerifier qualification mode (`cozy run --verify-plan`) and fail
    /// whenever `plan_verification_mismatches > 0`.
    #[arg(long = "verify-plan")]
    verify_plan: bool,
}

#[derive(Debug, Args)]
struct SeedCacheArgs {
    /// Persistent benchmark cache directory.
    #[arg(long, default_value = DEFAULT_CACHE_DIR)]
    cache_dir: PathBuf,
    /// Directory containing verified v0.1.0 `{live/contract.json,perf/live-tables.md}`.
    #[arg(long)]
    v010_dir: PathBuf,
    /// Also import text-only `NO_BLOB` rows from `perf/live-tables.md` (disabled by default).
    #[arg(long)]
    include_text_only_perf: bool,
}

#[derive(Debug, Args)]
struct StatusArgs {
    /// Persistent benchmark cache directory.
    #[arg(long, default_value = DEFAULT_CACHE_DIR)]
    cache_dir: PathBuf,
    /// Emit machine-readable JSON.
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Args)]
struct BenchRunArgs {
    /// Comma-separated benchmark tracks (`fal`, `regression`, `comfyui`).
    #[arg(long, default_value = "fal,regression,comfyui")]
    tracks: String,
    /// Comma-separated target GPUs (default: all 7 mandatory GPUs).
    #[arg(
        long,
        default_value = "b200,h100-sxm5-80gb,rtx-5090,rtx-4090,rtx-5070-ti,rtx-3090,rtx-3060"
    )]
    gpus: String,
    /// Optional comma-separated model IDs (defaults to built-in model catalog).
    #[arg(long)]
    models: Option<String>,
    /// Optional comma-separated case IDs (defaults to all cases in `--dataset` / `--suite`).
    #[arg(long)]
    cases: Option<String>,
    #[command(flatten)]
    suite_args: BenchSuiteArgs,
    /// Optional path to a file containing the fal.ai API key (used if `FAL_API_KEY` is unset).
    #[arg(long)]
    fal_key_file: Option<PathBuf>,
    /// Persistent benchmark cache directory.
    #[arg(long, default_value = DEFAULT_CACHE_DIR)]
    cache_dir: PathBuf,
    /// Path to the `cozy` CLI binary.
    #[arg(long, default_value = "cozy")]
    cozy_bin: PathBuf,
    /// Cozy SemVer 2.0.0 version label stamped onto new Cozy cache records
    /// (e.g. `0.29.0-rc.1`, `0.29.0-rc.2`, `0.29.0`).
    #[arg(long, default_value = "current")]
    cozy_version: String,
    /// Optional Cozy worker/engine SHA override.
    #[arg(long)]
    worker_sha: Option<String>,
    /// Existing Cozy machine/pod name to execute on (`--on <machine>`).
    #[arg(long)]
    machine: Option<String>,
    /// Rent ephemeral GPU pods automatically via `cozy machine rent` (with RAII `end -y` teardown).
    #[arg(long)]
    rent_pods: bool,
    /// Optional execution/precision lane forwarded via `--lane <lane>`.
    #[arg(long)]
    lane: Option<String>,
    /// Number of warm runs executed after the initial cold run.
    #[arg(long, default_value_t = 2)]
    warm_runs: usize,
    /// Per-invocation timeout in seconds.
    #[arg(long, default_value_t = 600)]
    timeout_secs: u64,
    /// Comma-separated regression/PE arms (`raw`, `official`, `qwen4`).
    #[arg(long, default_value = "raw,official,qwen4")]
    arms: String,
    /// Optional Calcifer HTTP base URL for `official`/`qwen4` prompt rewriting.
    #[arg(long)]
    calcifer_url: Option<String>,
    /// ComfyUI installation directory on rented GPU pods.
    #[arg(long, default_value = DEFAULT_POD_COMFY_DIR)]
    comfy_dir: String,
    /// Ignore cached fal.ai records and re-query fal.ai endpoints.
    #[arg(long)]
    refresh_fal: bool,
    /// Ignore cached Cozy records and re-run Cozy jobs.
    #[arg(long)]
    refresh_cozy: bool,
    /// Ignore cached ComfyUI records and re-run ComfyUI cells.
    #[arg(long)]
    refresh_comfyui: bool,
    /// Abort immediately after N consecutive failed cells per runner (`0` disables abort-early).
    #[arg(long, default_value_t = DEFAULT_MAX_CONSECUTIVE_FAILURES)]
    max_consecutive_failures: usize,
    /// Plan runs and check cache hits without executing remote APIs or GPU jobs.
    #[arg(long)]
    dry_run: bool,
    /// Enable strict live StepVerifier qualification mode (`cozy run --verify-plan`) and fail
    /// whenever `plan_verification_mismatches > 0`.
    #[arg(long = "verify-plan")]
    verify_plan: bool,
}

#[derive(Debug, Args)]
struct KernelSweepArgs {
    /// Persistent benchmark cache directory.
    #[arg(long, default_value = DEFAULT_CACHE_DIR)]
    cache_dir: PathBuf,
    /// Existing Cozy machine/pod name to execute on (`--on <machine>`).
    #[arg(long)]
    machine: Option<String>,
    /// Target GPU SKU slug or alias (e.g. `b200`, `h100-sxm5-80gb`, `rtx-5090`, `rtx-4090`, `rtx-3090`).
    #[arg(long)]
    gpu: String,
    /// Optional comma-separated model IDs (defaults to built-in model catalog).
    #[arg(long)]
    models: Option<String>,
    /// Optional comma-separated case IDs (defaults to all cases in `--dataset` / `--suite`).
    #[arg(long)]
    cases: Option<String>,
    #[command(flatten)]
    suite_args: BenchSuiteArgs,
    /// Optional comma-separated kernel setting IDs (defaults to all settings supported on target GPU arch).
    #[arg(long)]
    kernels: Option<String>,
    /// Number of warm repeats executed after the initial cold run.
    #[arg(long, default_value_t = 2)]
    warm_repeats: usize,
    /// Ignore cached kernel-sweep records and re-run all selected kernels.
    #[arg(long)]
    force: bool,
    /// Cozy SemVer 2.0.0 version label stamped onto new kernel-sweep cache records
    /// (e.g. `0.29.0-rc.1`, `0.29.0-rc.2`, `0.29.0`).
    #[arg(long, default_value = "current")]
    cozy_version: String,
    /// Optional Cozy worker/engine SHA override.
    #[arg(long)]
    worker_sha: Option<String>,
    /// Path to the `cozy` CLI binary.
    #[arg(long, default_value = "cozy")]
    cozy_bin: PathBuf,
    /// Optional execution/precision lane forwarded via `--lane <lane>`.
    #[arg(long)]
    lane: Option<String>,
    /// Per-invocation timeout in seconds.
    #[arg(long, default_value_t = 600)]
    timeout_secs: u64,
    /// Abort immediately after N consecutive failed cells (`0` disables abort-early).
    #[arg(long, default_value_t = DEFAULT_MAX_CONSECUTIVE_FAILURES)]
    max_consecutive_failures: usize,
    /// Plan kernel sweep and check cache hits without executing remote GPU jobs.
    #[arg(long)]
    dry_run: bool,
    /// Enable strict live StepVerifier qualification mode (`cozy run --verify-plan`) and fail
    /// whenever `plan_verification_mismatches > 0`.
    #[arg(long = "verify-plan")]
    verify_plan: bool,
    #[command(flatten)]
    vlm: VlmBackendArgs,
    /// Isolated scratch Cozy project directory for `--vlm-machine`.
    #[arg(long)]
    project_dir: Option<PathBuf>,
    /// Model name sent to `--vlm-url`.
    #[arg(long, default_value = "Qwen/Qwen2.5-VL-7B-Instruct")]
    vlm_model: String,
    /// Optional output directory to generate the 5-tab HTML report immediately after the sweep.
    #[arg(long)]
    out: Option<PathBuf>,
}

#[derive(Debug, Args)]
struct BenchReportArgs {
    /// Output directory for `index.html`, `report-data.json`, and `assets/` (defaults to `reports/benchmark-<version>`).
    #[arg(long)]
    out: Option<PathBuf>,
    /// Persistent benchmark cache directory.
    #[arg(long, default_value = DEFAULT_CACHE_DIR)]
    cache_dir: PathBuf,
    #[command(flatten)]
    suite_args: BenchSuiteArgs,
    /// Cozy SemVer 2.0.0 version treated as the current candidate in report comparisons
    /// (e.g. `0.29.0-rc.2`, `0.29.0`). Defaults to the highest SemVer version in cache.
    #[arg(long)]
    current_version: Option<String>,
    /// Optional Cozy baseline version ("Old Cozy") in Tab 3 (e.g. `0.29.0-rc.1`, `0.28.0`).
    /// Defaults to the immediately preceding SemVer version in cache.
    #[arg(long)]
    old_version: Option<String>,
    /// Report page title.
    #[arg(
        long,
        default_value = "Cozy Creator — Benchmark & Quality Checking Report"
    )]
    title: String,
    /// Skip running `cozy-eval` scoring during report generation.
    #[arg(long)]
    skip_eval: bool,
    /// Recompute `cozy-eval` scores even when already cached in `cache/eval/`.
    #[arg(long)]
    rescore: bool,
    #[command(flatten)]
    vlm: VlmBackendArgs,
    /// Path to the `cozy` binary (used with `--vlm-machine`).
    #[arg(long, default_value = "cozy")]
    cozy_bin: PathBuf,
    /// Isolated scratch Cozy project directory for `--vlm-machine`.
    #[arg(long)]
    project_dir: Option<PathBuf>,
    /// Model name sent to `--vlm-url`.
    #[arg(long, default_value = "Qwen/Qwen2.5-VL-7B-Instruct")]
    vlm_model: String,
    #[command(flatten)]
    native_scorers: NativeScorerArgs,
    /// Path to native Strassen YuNet face detector `.safetensors` weights.
    #[arg(long)]
    yunet_model: Option<PathBuf>,
    /// Path to native Strassen ArcFace embedder `.safetensors` weights.
    #[arg(long)]
    arcface_model: Option<PathBuf>,
    /// Directory containing `yunet*.safetensors` and `arcface*.safetensors` for auto-discovery.
    #[arg(long)]
    face_id_dir: Option<PathBuf>,
}

#[derive(Debug, Args)]
struct BenchServeArgs {
    /// TCP port to listen on.
    #[arg(long, default_value_t = 8791)]
    port: u16,
    /// Bind address (`127.0.0.1` by default).
    #[arg(long, default_value = "127.0.0.1")]
    bind: String,
    /// Directory containing generated benchmark reports.
    #[arg(long)]
    reports_dir: PathBuf,
}

impl BenchArgs {
    pub(crate) fn run(self) -> Result<ExitCode> {
        match self.command {
            BenchCommand::Rc(args) => args.run(),
            BenchCommand::SeedCache(args) => args.run(),
            BenchCommand::Status(args) => args.run(),
            BenchCommand::Run(args) => args.run(),
            BenchCommand::KernelSweep(args) => args.run(),
            BenchCommand::Report(args) => args.run(),
            BenchCommand::Serve(args) => args.run(),
        }
    }
}

impl BenchRcArgs {
    fn run(self) -> Result<ExitCode> {
        let parsed_preset: VlmRubricPreset = self.vlm_preset.parse()?;
        let vlm_machine = self.vlm_machine.unwrap_or_else(|| self.machine.clone());
        validate_vlm_machine(&vlm_machine)?;
        validate_vlm_target(&self.vlm_target)?;

        let all_cases = self.suite_args.load()?;
        let cases = filter_cases(all_cases, self.cases.as_deref())?;
        let models = resolve_bench_models(self.models.as_deref())?;
        let arms: Vec<String> = parse_csv_list(&self.arms)
            .into_iter()
            .map(|a| a.to_ascii_lowercase())
            .collect();

        let machine_info = detect_machine_info(&self.cozy_bin, &self.machine);

        let gpu_sku = match self.gpu {
            Some(explicit) => normalize_gpu_id(&explicit),
            None => match machine_info.as_ref().and_then(|m| m.gpu_sku.clone()) {
                Some(detected) => {
                    println!(
                        "[bench rc] Auto-detected GPU `{detected}` on machine `{}`",
                        self.machine
                    );
                    detected
                }
                None => {
                    eprintln!(
                        "warning: could not auto-detect GPU from `cozy machine show {} --json`; defaulting to `{DEFAULT_FALLBACK_GPU}` (override with `--gpu`)",
                        self.machine
                    );
                    DEFAULT_FALLBACK_GPU.to_owned()
                }
            },
        };

        let worker_sha = self
            .worker_sha
            .clone()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                let detected = machine_info.as_ref().and_then(|m| m.commit.clone());
                if let Some(ref sha) = detected {
                    println!(
                        "[bench rc] Auto-detected worker SHA `{sha}` on machine `{}`",
                        self.machine
                    );
                }
                detected
            });

        let git_rc_tag = if self.version.is_none() {
            worker_sha.as_deref().and_then(detect_git_rc_tag)
        } else {
            None
        };
        let version = resolve_rc_version(
            self.version.as_deref(),
            machine_info.as_ref(),
            worker_sha.as_deref(),
            git_rc_tag.as_deref(),
        )
        .ok_or_else(|| {
            EvalError::Config(format!(
                "could not auto-detect Cozy version from `cozy machine show {} --json`; pass `--version <semver>` (e.g. `0.29.0-rc.1`, `0.29.0-rc.2`, `0.29.0`)",
                self.machine
            ))
        })?;
        if self.version.is_none() {
            println!(
                "[bench rc] Auto-detected version `{version}` on machine `{}`",
                self.machine
            );
        }

        let out_dir = self
            .out
            .unwrap_or_else(|| default_report_out_dir(Some(&version)));
        let cache = BenchCache::open(&self.cache_dir)?;

        let needs_rewriter = arms.iter().any(|a| a == "qwen4" || a == "official");
        let rewriter = if needs_rewriter && !self.dry_run {
            match PromptRewriter::connect(self.calcifer_url.clone(), None, self.timeout_secs) {
                Ok(rw) => Some(rw),
                Err(err) => {
                    eprintln!(
                        "warning: Calcifer rewriter unavailable ({err}); proceeding with raw prompts"
                    );
                    None
                }
            }
        } else {
            None
        };

        let mut comfy_done = 0usize;
        if self.with_comfyui {
            let comfy = ComfyRunner::new(
                self.cozy_bin.clone(),
                self.warm_runs,
                self.refresh_comfyui,
                self.dry_run,
            )
            .with_comfy_dir(self.comfy_dir.clone());

            let comfy_models: Vec<ModelBenchSpec> = models
                .iter()
                .filter(|m| comfy_model_supported(&m.id))
                .cloned()
                .collect();

            if !self.dry_run {
                let used_mib = comfy.ensure_idle_gpu(&self.machine)?;
                println!(
                    "[rc:comfyui] Idle-GPU preflight OK on `{}` ({used_mib} MiB in use)",
                    self.machine
                );
                comfy.ensure_installed(&self.machine, &comfy_models)?;
            }

            let fingerprint = if self.dry_run {
                std::collections::BTreeMap::new()
            } else {
                comfy.probe_fingerprint(&self.machine, &gpu_sku)?
            };

            let mut comfy_guard =
                ConsecutiveFailureGuard::new(self.max_consecutive_failures, "rc:comfyui");
            for model in &comfy_models {
                let mut ran_model_cell = false;
                for case in &cases {
                    if !model.supports_case(&case.id) {
                        continue;
                    }
                    ran_model_cell = true;
                    let cell_label = format!("{}/{}", model.id, case.id);
                    match comfy.run_case(&cache, &self.machine, &gpu_sku, model, case, &fingerprint) {
                        Ok(rec) => {
                            if rec.status == "ok" || rec.status == "dry_run" {
                                comfy_guard.record_success();
                                comfy_done += 1;
                                println!(
                                    "[rc:comfyui] {cell_label} ({gpu_sku}) -> status={} key={} warm_median={:?} blob={:?}",
                                    rec.status, rec.cache_key, rec.warm_median_s, rec.output_blob
                                );
                            } else {
                                let reason = rec
                                    .error
                                    .as_deref()
                                    .unwrap_or(rec.status.as_str());
                                eprintln!("warning: rc:comfyui {cell_label} failed: {reason}");
                                if let Err(abort) = comfy_guard.record_failure(&cell_label, reason) {
                                    comfy.cleanup_hf_cache(&self.machine);
                                    comfy.resume_cozy_prewarm(&self.machine);
                                    return Err(abort);
                                }
                            }
                        }
                        Err(err) => {
                            if is_fatal_preflight_error(&err) {
                                comfy.cleanup_hf_cache(&self.machine);
                                comfy.resume_cozy_prewarm(&self.machine);
                                return Err(err);
                            }
                            let reason = err.to_string();
                            eprintln!("warning: rc:comfyui {cell_label} errored: {reason}");
                            if let Err(abort) = comfy_guard.record_failure(&cell_label, &reason) {
                                comfy.cleanup_hf_cache(&self.machine);
                                comfy.resume_cozy_prewarm(&self.machine);
                                return Err(abort);
                            }
                        }
                    }
                }
                if ran_model_cell {
                    comfy.cleanup_hf_cache(&self.machine);
                }
            }
            comfy.cleanup_hf_cache(&self.machine);
            comfy.resume_cozy_prewarm(&self.machine);
        }

        let cozy = CozyRunner::new(CozyRunnerConfig {
            cozy_bin: self.cozy_bin.clone(),
            cozy_version: version.clone(),
            worker_sha,
            machine: Some(self.machine.clone()),
            gpu_sku: Some(gpu_sku.clone()),
            lane: self.lane.clone(),
            kernel_setting: None,
            warm_runs: self.warm_runs,
            timeout_secs: self.timeout_secs,
            refresh: self.refresh,
            dry_run: self.dry_run,
            verify_plan: self.verify_plan,
        });

        let mut cozy_done = 0usize;
        let mut cozy_guard = ConsecutiveFailureGuard::new(self.max_consecutive_failures, "rc:cozy");
        for model in &models {
            for case in &cases {
                if !model.supports_case(&case.id) {
                    continue;
                }
                for arm in &arms {
                    if arm == "official" && !model.supports_official_pe {
                        continue;
                    }
                    if arm == "qwen4" && !model.supports_qwen4_pe {
                        continue;
                    }
                    let cell_label = format!("{}/{}/{arm}", model.id, case.id);
                    match cozy.run_case(&cache, model, case, arm, rewriter.as_ref()) {
                        Ok(rec) => {
                            if rec.status == "ok" || rec.status == "dry_run" {
                                cozy_guard.record_success();
                                cozy_done += 1;
                                println!(
                                    "[rc:{arm}] {}/{} ({gpu_sku}) -> status={} key={} warm_median={:?}",
                                    model.id, case.id, rec.status, rec.cache_key, rec.warm_median_s
                                );
                            } else {
                                let reason = rec
                                    .error
                                    .as_deref()
                                    .unwrap_or(rec.status.as_str());
                                eprintln!("warning: rc {cell_label} failed: {reason}");
                                cozy_guard.record_failure(&cell_label, reason)?;
                            }
                        }
                        Err(err) => {
                            if is_fatal_preflight_error(&err) {
                                return Err(err);
                            }
                            let reason = err.to_string();
                            eprintln!("warning: rc {cell_label} failed: {reason}");
                            cozy_guard.record_failure(&cell_label, &reason)?;
                        }
                    }
                }
            }
        }

        let scorers = if self.dry_run {
            BenchScorers::none()
        } else {
            let proj_dir = self
                .project_dir
                .unwrap_or_else(|| std::env::temp_dir().join("cozy_eval_vlm_proj"));
            let batch_size = self.vlm_batch_size.clamp(1, MAX_COZY_RUN_BATCH_SIZE);
            let backend = CozyLlamaJudge::from_cozy_run(
                self.cozy_bin.clone(),
                vlm_machine,
                self.vlm_target.clone(),
                proj_dir,
            )
            .with_batch_size(batch_size);
            BenchScorers {
                vlm_judge: Some(VieScoreJudge::new(backend).with_preset(parsed_preset)),
                face_id: None,
                clip: None,
                dinov2: None,
            }
        };

        let cfg = BenchReportConfig {
            title: format!("Cozy Creator {version} — Release Benchmark Report"),
            current_version: Some(version.clone()),
            old_version: self.old_version,
            skip_eval: self.dry_run,
            rescore: self.rescore,
            cases,
        };
        let summary = generate_report(&cache, &out_dir, &cfg, &scorers)?;
        println!(
            "RC benchmark complete | version={} gpu={} cozy_runs={} comfyui_runs={} report={} evals_computed={} assets={} integrity_warnings={}",
            version,
            gpu_sku,
            cozy_done,
            comfy_done,
            summary.index_html.display(),
            summary.evals_computed,
            summary.assets_copied,
            summary.integrity_warnings.len(),
        );
        Ok(ExitCode::SUCCESS)
    }
}

impl SeedCacheArgs {
    fn run(self) -> Result<ExitCode> {
        let cache = BenchCache::open(&self.cache_dir)?;
        let summary = cache.seed_from_v010(&self.v010_dir, self.include_text_only_perf)?;
        println!(
            "Seeded cache at {} from {} | +{} fal, +{} cozy, +{} comfyui, +{} blobs ({} updated, {} skipped existing)",
            cache.root().display(),
            self.v010_dir.display(),
            summary.fal_added,
            summary.cozy_added,
            summary.comfyui_added,
            summary.blobs_written,
            summary.updated_existing,
            summary.skipped_existing,
        );
        Ok(ExitCode::SUCCESS)
    }
}

impl StatusArgs {
    fn run(self) -> Result<ExitCode> {
        let cache = BenchCache::open(&self.cache_dir)?;
        let st = cache.status()?;
        if self.json {
            println!("{}", serde_json::to_string_pretty(&st)?);
        } else {
            println!("Cache dir:     {}", st.cache_dir);
            println!(
                "Counts:        fal={} cozy={} comfyui={} eval={} blobs={}",
                st.counts.fal, st.counts.cozy, st.counts.comfyui, st.counts.eval, st.counts.blobs
            );
            println!("Cozy versions: {}", join_or_dash(&st.cozy_versions));
            println!("ComfyUI SHAs:  {}", join_or_dash(&st.comfy_shas));
            let covered = TARGET_GPU_IDS
                .iter()
                .filter(|id| st.gpu_skus.iter().any(|g| g == **id))
                .count();
            println!("GPU SKUs:      {}", join_or_dash(&st.gpu_skus));
            println!(
                "Target GPUs:   {}/{} ({})",
                covered,
                TARGET_GPU_IDS.len(),
                TARGET_GPU_IDS.join(", ")
            );
            println!("Models:        {}", join_or_dash(&st.models));
            if !st.kernel_settings.is_empty() {
                println!("Kernels:       {}", join_or_dash(&st.kernel_settings));
            }
        }
        Ok(ExitCode::SUCCESS)
    }
}

impl BenchRunArgs {
    fn run(self) -> Result<ExitCode> {
        let cache = BenchCache::open(&self.cache_dir)?;
        let tracks: Vec<String> = parse_csv_list(&self.tracks)
            .into_iter()
            .map(|t| t.to_ascii_lowercase())
            .collect();
        let gpus: Vec<String> = parse_csv_list(&self.gpus)
            .into_iter()
            .map(|g| normalize_gpu_id(&g))
            .collect();
        let arms: Vec<String> = parse_csv_list(&self.arms)
            .into_iter()
            .map(|a| a.to_ascii_lowercase())
            .collect();

        let all_cases = self.suite_args.load()?;
        let cases = filter_cases(all_cases, self.cases.as_deref())?;
        let models = resolve_bench_models(self.models.as_deref())?;

        let mut fal_done = 0usize;
        let mut cozy_done = 0usize;
        let mut comfy_done = 0usize;
        let mut unavailable_gpus: Vec<String> = Vec::new();

        // Track 1: fal.ai reference/oracle track (permanently cached unless --refresh-fal).
        if tracks.iter().any(|t| t == "fal") {
            let fal = FalRunner::new(
                self.fal_key_file.as_deref(),
                self.timeout_secs,
                self.refresh_fal,
                self.dry_run,
            )?;
            if !self.dry_run && !fal.has_api_key() {
                eprintln!(
                    "warning: FAL_API_KEY unavailable (set FAL_API_KEY or pass --fal-key-file); fal.ai cache misses will be skipped"
                );
            }
            let mut fal_guard =
                ConsecutiveFailureGuard::new(self.max_consecutive_failures, "fal");
            for model in &models {
                for case in &cases {
                    if !model.supports_case(&case.id) {
                        continue;
                    }
                    let cell_label = format!("{}/{}", model.id, case.id);
                    match fal.run_case(&cache, model, case) {
                        Ok(Some(rec)) => {
                            if matches!(rec.status.as_str(), "ok" | "dry_run" | "gone_410") {
                                fal_guard.record_success();
                                fal_done += 1;
                                println!(
                                    "[fal] {cell_label} -> status={} key={} time={:?}",
                                    rec.status, rec.cache_key, rec.wall_s
                                );
                            } else {
                                let reason = rec.error.as_deref().unwrap_or(rec.status.as_str());
                                eprintln!("warning: fal {cell_label} failed: {reason}");
                                fal_guard.record_failure(&cell_label, reason)?;
                            }
                        }
                        Ok(None) => {}
                        Err(err) => {
                            if is_fatal_preflight_error(&err) {
                                return Err(err);
                            }
                            let reason = err.to_string();
                            eprintln!("warning: fal {cell_label} failed: {reason}");
                            fal_guard.record_failure(&cell_label, &reason)?;
                        }
                    }
                }
            }
        }

        // Track 2: Cozy regression + 3-Arm Prompt Enhancer (`raw`, `official`, `qwen4`).
        if tracks.iter().any(|t| t == "regression" || t == "cozy") {
            let needs_rewriter = arms.iter().any(|a| a == "qwen4" || a == "official");
            let rewriter = if needs_rewriter && !self.dry_run {
                match PromptRewriter::connect(self.calcifer_url.clone(), None, self.timeout_secs) {
                    Ok(rw) => Some(rw),
                    Err(err) => {
                        eprintln!("warning: Calcifer rewriter unavailable ({err}); proceeding with raw prompts");
                        None
                    }
                }
            } else {
                None
            };

            let primary_gpu = gpus.first().cloned();
            let cozy = CozyRunner::new(CozyRunnerConfig {
                cozy_bin: self.cozy_bin.clone(),
                cozy_version: self.cozy_version.clone(),
                worker_sha: self.worker_sha.clone(),
                machine: self.machine.clone(),
                gpu_sku: primary_gpu,
                lane: self.lane.clone(),
                kernel_setting: None,
                warm_runs: self.warm_runs,
                timeout_secs: self.timeout_secs,
                refresh: self.refresh_cozy,
                dry_run: self.dry_run,
                verify_plan: self.verify_plan,
            });

            let mut cozy_guard =
                ConsecutiveFailureGuard::new(self.max_consecutive_failures, "cozy");
            for model in &models {
                for case in &cases {
                    if !model.supports_case(&case.id) {
                        continue;
                    }
                    for arm in &arms {
                        if arm == "official" && !model.supports_official_pe {
                            continue;
                        }
                        if arm == "qwen4" && !model.supports_qwen4_pe {
                            continue;
                        }
                        let cell_label = format!("{}/{}/{arm}", model.id, case.id);
                        match cozy.run_case(&cache, model, case, arm, rewriter.as_ref()) {
                            Ok(rec) => {
                                if rec.status == "ok" || rec.status == "dry_run" {
                                    cozy_guard.record_success();
                                    cozy_done += 1;
                                    println!(
                                        "[cozy:{arm}] {}/{} -> status={} key={} warm_median={:?}",
                                        model.id, case.id, rec.status, rec.cache_key, rec.warm_median_s
                                    );
                                } else {
                                    let reason =
                                        rec.error.as_deref().unwrap_or(rec.status.as_str());
                                    eprintln!("warning: cozy {cell_label} failed: {reason}");
                                    cozy_guard.record_failure(&cell_label, reason)?;
                                }
                            }
                            Err(err) => {
                                if is_fatal_preflight_error(&err) {
                                    return Err(err);
                                }
                                let reason = err.to_string();
                                eprintln!("warning: cozy {cell_label} failed: {reason}");
                                cozy_guard.record_failure(&cell_label, &reason)?;
                            }
                        }
                    }
                }
            }
        }

        // Track 3: Cozy vs ComfyUI across target GPUs (7-GPU matrix).
        if tracks.iter().any(|t| t == "comfyui" || t == "comfy") {
            let pod_mgr = PodManager::new(self.cozy_bin.clone());
            let comfy = ComfyRunner::new(
                self.cozy_bin.clone(),
                self.warm_runs,
                self.refresh_comfyui,
                self.dry_run,
            )
            .with_comfy_dir(self.comfy_dir.clone());

            for gpu_sku in &gpus {
                let mut rented_guard = None;
                let pod_name = if let Some(ref existing) = self.machine {
                    existing.clone()
                } else if self.dry_run {
                    format!("dry-run-{gpu_sku}")
                } else if self.rent_pods {
                    match pod_mgr.rent_gpu(gpu_sku)? {
                        PodRentOutcome::Rented(pod) => {
                            let name = pod.name().to_owned();
                            rented_guard = Some(pod);
                            name
                        }
                        PodRentOutcome::Unavailable {
                            requested_gpu,
                            reason,
                        } => {
                            eprintln!(
                                "[pod] GPU `{requested_gpu}` unavailable ({reason}); skipping cleanly"
                            );
                            unavailable_gpus.push(requested_gpu);
                            continue;
                        }
                    }
                } else {
                    eprintln!(
                        "warning: skipping live ComfyUI run on `{gpu_sku}` (pass `--machine <pod>` or `--rent-pods`)"
                    );
                    continue;
                };

                let comfy_models: Vec<ModelBenchSpec> = models
                    .iter()
                    .filter(|m| comfy_model_supported(&m.id))
                    .cloned()
                    .collect();

                if !self.dry_run {
                    let used_mib = comfy.ensure_idle_gpu(&pod_name)?;
                    println!(
                        "[comfyui:{gpu_sku}] Idle-GPU preflight OK on `{pod_name}` ({used_mib} MiB in use)"
                    );
                    comfy.ensure_installed(&pod_name, &comfy_models)?;
                }

                let fingerprint = if self.dry_run {
                    std::collections::BTreeMap::new()
                } else {
                    comfy.probe_fingerprint(&pod_name, gpu_sku)?
                };

                // Run ComfyUI FIRST while the GPU is clean/idle, then run Cozy on the same pod.
                let mut comfy_guard = ConsecutiveFailureGuard::new(
                    self.max_consecutive_failures,
                    format!("comfyui:{gpu_sku}"),
                );
                for model in &comfy_models {
                    let mut ran_model_cell = false;
                    for case in &cases {
                        if !model.supports_case(&case.id) {
                            continue;
                        }
                        ran_model_cell = true;
                        let cell_label = format!("{}/{}", model.id, case.id);
                        match comfy.run_case(&cache, &pod_name, gpu_sku, model, case, &fingerprint) {
                            Ok(rec) => {
                                if rec.status == "ok" || rec.status == "dry_run" {
                                    comfy_guard.record_success();
                                    comfy_done += 1;
                                    println!(
                                        "[comfyui:{gpu_sku}] {cell_label} -> status={} time={:?} blob={:?}",
                                        rec.status,
                                        rec.primary_time_s(),
                                        rec.output_blob
                                    );
                                } else {
                                    let reason =
                                        rec.error.as_deref().unwrap_or(rec.status.as_str());
                                    eprintln!(
                                        "warning: comfyui {gpu_sku} {cell_label} failed: {reason}"
                                    );
                                    if let Err(abort) = comfy_guard.record_failure(&cell_label, reason) {
                                        comfy.cleanup_hf_cache(&pod_name);
                                        comfy.resume_cozy_prewarm(&pod_name);
                                        return Err(abort);
                                    }
                                }
                            }
                            Err(err) => {
                                if is_fatal_preflight_error(&err) {
                                    comfy.cleanup_hf_cache(&pod_name);
                                    comfy.resume_cozy_prewarm(&pod_name);
                                    return Err(err);
                                }
                                let reason = err.to_string();
                                eprintln!(
                                    "warning: comfyui {gpu_sku} {cell_label} failed: {reason}"
                                );
                                if let Err(abort) = comfy_guard.record_failure(&cell_label, &reason) {
                                    comfy.cleanup_hf_cache(&pod_name);
                                    comfy.resume_cozy_prewarm(&pod_name);
                                    return Err(abort);
                                }
                            }
                        }
                    }
                    if ran_model_cell {
                        comfy.cleanup_hf_cache(&pod_name);
                    }
                }
                comfy.cleanup_hf_cache(&pod_name);
                comfy.resume_cozy_prewarm(&pod_name);

                let gpu_cozy = CozyRunner::new(CozyRunnerConfig {
                    cozy_bin: self.cozy_bin.clone(),
                    cozy_version: self.cozy_version.clone(),
                    worker_sha: self.worker_sha.clone(),
                    machine: Some(pod_name.clone()),
                    gpu_sku: Some(gpu_sku.clone()),
                    lane: self.lane.clone(),
                    kernel_setting: None,
                    warm_runs: self.warm_runs,
                    timeout_secs: self.timeout_secs,
                    refresh: self.refresh_cozy,
                    dry_run: self.dry_run,
                    verify_plan: self.verify_plan,
                });

                let mut gpu_cozy_guard = ConsecutiveFailureGuard::new(
                    self.max_consecutive_failures,
                    format!("cozy:{gpu_sku}"),
                );
                for model in &models {
                    for case in &cases {
                        if !model.supports_case(&case.id) {
                            continue;
                        }
                        let cell_label = format!("{}/{}", model.id, case.id);
                        match gpu_cozy.run_case(&cache, model, case, "raw", None) {
                            Ok(rec) => {
                                if rec.status == "ok" || rec.status == "dry_run" {
                                    gpu_cozy_guard.record_success();
                                    cozy_done += 1;
                                    println!(
                                        "[cozy:{gpu_sku}] {cell_label} -> status={} time={:?}",
                                        rec.status,
                                        rec.primary_time_s()
                                    );
                                } else {
                                    let reason =
                                        rec.error.as_deref().unwrap_or(rec.status.as_str());
                                    eprintln!(
                                        "warning: cozy {gpu_sku} {cell_label} failed: {reason}"
                                    );
                                    gpu_cozy_guard.record_failure(&cell_label, reason)?;
                                }
                            }
                            Err(err) => {
                                if is_fatal_preflight_error(&err) {
                                    return Err(err);
                                }
                                let reason = err.to_string();
                                eprintln!("warning: cozy {gpu_sku} {cell_label} failed: {reason}");
                                gpu_cozy_guard.record_failure(&cell_label, &reason)?;
                            }
                        }
                    }
                }

                if let Some(mut pod) = rented_guard {
                    let _ = pod.teardown();
                }
            }
        }

        println!(
            "Bench run complete | fal={} cozy={} comfyui={} unavailable_gpus={}",
            fal_done,
            cozy_done,
            comfy_done,
            join_or_dash(&unavailable_gpus),
        );
        Ok(ExitCode::SUCCESS)
    }
}

impl KernelSweepArgs {
    fn run(self) -> Result<ExitCode> {
        let parsed_preset = self.vlm.parse_preset()?;
        self.vlm.validate_retired_flags()?;

        let gpu_sku = normalize_gpu_id(&self.gpu);
        let profile = gpu_profile(&gpu_sku).ok_or_else(|| {
            let valid: Vec<&str> = GPU_PROFILES.iter().map(|g| g.id).collect();
            EvalError::Config(format!(
                "unknown target GPU `{}` (normalized `{gpu_sku}`); supported GPUs: {}",
                self.gpu,
                valid.join(", ")
            ))
        })?;
        let arch = profile.arch;

        let mut selected_kernels: Vec<&'static KernelSettingSpec> = match self.kernels.as_deref() {
            Some(csv) => {
                let mut out = Vec::new();
                for raw in parse_csv_list(csv) {
                    let spec = find_kernel_setting(&raw).ok_or_else(|| {
                        let valid: Vec<&str> = KERNEL_SETTINGS.iter().map(|k| k.id).collect();
                        EvalError::Config(format!(
                            "unknown kernel setting `{raw}`; valid kernel settings: {}",
                            valid.join(", ")
                        ))
                    })?;
                    if !spec.supports_arch(arch) {
                        eprintln!(
                            "warning: skipping kernel `{}` on {} ({arch}); supported arches: {}",
                            spec.id,
                            profile.name,
                            spec.supported_arches.join(", ")
                        );
                        continue;
                    }
                    if !out.iter().any(|existing: &&KernelSettingSpec| existing.id == spec.id) {
                        out.push(spec);
                    }
                }
                out
            }
            None => kernel_settings_for_arch(arch),
        };
        if selected_kernels.is_empty() {
            return Err(EvalError::Config(format!(
                "no kernel settings matched for {} ({arch})",
                profile.name
            )));
        }
        // Always execute the exact `cudnn9` baseline first if included so every subsequent kernel
        // can immediately compute paired SSIM/MS-SSIM/PSNR + VIEScore delta against it.
        if let Some(pos) = selected_kernels
            .iter()
            .position(|k| k.id == EXACT_REF_KERNEL_ID)
            && pos > 0
        {
            let ref_spec = selected_kernels.remove(pos);
            selected_kernels.insert(0, ref_spec);
        }

        let all_cases = self.suite_args.load()?;
        let cases = filter_cases(all_cases, self.cases.as_deref())?;
        let models = resolve_bench_models(self.models.as_deref())?;

        let cache = BenchCache::open(&self.cache_dir)?;

        let scorers = if self.dry_run {
            BenchScorers::none()
        } else {
            let vlm_backend = self.vlm.connect(
                self.cozy_bin.clone(),
                self.project_dir.clone(),
                self.vlm_model.clone(),
                None,
            )?;
            let vlm_judge = vlm_backend.map(|b| VieScoreJudge::new(b).with_preset(parsed_preset));
            BenchScorers {
                vlm_judge,
                face_id: None,
                clip: None,
                dinov2: None,
            }
        };

        let kernel_ids: Vec<&str> = selected_kernels.iter().map(|k| k.id).collect();
        println!(
            "[kernel-sweep] gpu={} ({arch}) machine={} version={} warm_repeats={} force={} kernels=[{}]",
            profile.id,
            self.machine.as_deref().unwrap_or("default"),
            self.cozy_version,
            self.warm_repeats,
            self.force,
            kernel_ids.join(", "),
        );

        let mut total_runs = 0usize;
        let mut unapplied_pins = 0usize;
        let mut exact_drifts = 0usize;
        let mut lossy_floor_pass = 0usize;
        let mut lossy_floor_fail = 0usize;

        let includes_cudnn9 = selected_kernels.iter().any(|k| k.id == EXACT_REF_KERNEL_ID);
        let existing_cozy = cache.list_records("cozy")?;
        let mut sweep_guard =
            ConsecutiveFailureGuard::new(self.max_consecutive_failures, "kernel-sweep");

        for model in &models {
            for case in &cases {
                if !model.supports_case(&case.id) {
                    continue;
                }

                // Locate or run the exact `cudnn9` baseline if user omitted `cudnn9` from `--kernels`.
                let mut ref_record = if includes_cudnn9 {
                    None
                } else {
                    existing_cozy
                        .iter()
                        .find(|r| {
                            r.status == "ok"
                                && r.model == model.id
                                && r.case_id == case.id
                                && r.kernel_setting.as_deref() == Some(EXACT_REF_KERNEL_ID)
                                && r.gpu_sku
                                    .as_deref()
                                    .map(normalize_gpu_id)
                                    .as_deref()
                                    == Some(gpu_sku.as_str())
                                && r.cozy_version.as_deref() == Some(self.cozy_version.as_str())
                        })
                        .cloned()
                };

                if !includes_cudnn9
                    && ref_record.is_none()
                    && !self.dry_run
                    && let Some(ref_spec) = find_kernel_setting(EXACT_REF_KERNEL_ID)
                    && ref_spec.supports_arch(arch)
                {
                    println!(
                        "[kernel-sweep] ensuring exact reference `{EXACT_REF_KERNEL_ID}` for {}/{} on {}",
                        model.id, case.id, profile.id
                    );
                    let ref_runner = CozyRunner::new(CozyRunnerConfig {
                        cozy_bin: self.cozy_bin.clone(),
                        cozy_version: self.cozy_version.clone(),
                        worker_sha: self.worker_sha.clone(),
                        machine: self.machine.clone(),
                        gpu_sku: Some(gpu_sku.clone()),
                        lane: self.lane.clone(),
                        kernel_setting: Some(EXACT_REF_KERNEL_ID.to_owned()),
                        warm_runs: self.warm_repeats,
                        timeout_secs: self.timeout_secs,
                        refresh: self.force,
                        dry_run: false,
                        verify_plan: self.verify_plan,
                    });
                    let ref_cell = format!("{}/{}/{EXACT_REF_KERNEL_ID}", model.id, case.id);
                    match ref_runner.run_case(&cache, model, case, "raw", None) {
                        Ok(rec) if rec.status == "ok" => {
                            sweep_guard.record_success();
                            total_runs += 1;
                            ref_record = Some(rec);
                        }
                        Ok(rec) => {
                            let reason = rec.error.as_deref().unwrap_or(rec.status.as_str());
                            eprintln!(
                                "warning: exact reference `{EXACT_REF_KERNEL_ID}` failed for {}/{}: {reason}",
                                model.id, case.id
                            );
                            sweep_guard.record_failure(&ref_cell, reason)?;
                        }
                        Err(err) => {
                            if is_fatal_preflight_error(&err) {
                                return Err(err);
                            }
                            let reason = err.to_string();
                            eprintln!(
                                "warning: exact reference `{EXACT_REF_KERNEL_ID}` errored for {}/{}: {reason}",
                                model.id, case.id
                            );
                            sweep_guard.record_failure(&ref_cell, &reason)?;
                        }
                    }
                }

                let mut ref_eval = if !self.dry_run
                    && let Some(ref rrec) = ref_record
                {
                    score_record_if_needed(&cache, rrec, Some(case), &scorers, self.force)
                        .ok()
                        .flatten()
                        .map(|(s, _)| s)
                } else {
                    None
                };

                for &spec in &selected_kernels {
                    let runner = CozyRunner::new(CozyRunnerConfig {
                        cozy_bin: self.cozy_bin.clone(),
                        cozy_version: self.cozy_version.clone(),
                        worker_sha: self.worker_sha.clone(),
                        machine: self.machine.clone(),
                        gpu_sku: Some(gpu_sku.clone()),
                        lane: self.lane.clone(),
                        kernel_setting: Some(spec.id.to_owned()),
                        warm_runs: self.warm_repeats,
                        timeout_secs: self.timeout_secs,
                        refresh: self.force,
                        dry_run: self.dry_run,
                        verify_plan: self.verify_plan,
                    });

                    let cell_label = format!("{}/{}/{}", model.id, case.id, spec.id);
                    let rec = match runner.run_case(&cache, model, case, "raw", None) {
                        Ok(r) => r,
                        Err(err) => {
                            if is_fatal_preflight_error(&err) {
                                return Err(err);
                            }
                            let reason = err.to_string();
                            eprintln!("warning: [kernel-sweep] {cell_label} failed: {reason}");
                            sweep_guard.record_failure(&cell_label, &reason)?;
                            continue;
                        }
                    };
                    if rec.status == "ok" || rec.status == "dry_run" {
                        sweep_guard.record_success();
                    } else {
                        let reason = rec.error.as_deref().unwrap_or(rec.status.as_str());
                        eprintln!("warning: [kernel-sweep] {cell_label} failed: {reason}");
                        sweep_guard.record_failure(&cell_label, reason)?;
                    }
                    total_runs += 1;

                    let unapplied = rec
                        .metadata
                        .get("unapplied_pin")
                        .and_then(serde_json::Value::as_bool)
                        .unwrap_or(false);
                    if unapplied {
                        unapplied_pins += 1;
                    }

                    let cand_eval = if !self.dry_run && rec.status == "ok" {
                        score_record_if_needed(&cache, &rec, Some(case), &scorers, self.force)
                            .ok()
                            .flatten()
                            .map(|(s, _)| s)
                    } else {
                        None
                    };

                    if spec.id == EXACT_REF_KERNEL_ID {
                        println!(
                            "[kernel-sweep] {}/{}/{} [{} exact-ref] status={} exec={:?} e2e={:?} pin={}",
                            profile.id,
                            model.id,
                            case.id,
                            spec.id,
                            rec.status,
                            rec.execution_s,
                            rec.warm_median_s.or(rec.wall_s),
                            if unapplied { "UNAPPLIED" } else { "ok" },
                        );
                        if rec.status == "ok" {
                            ref_record = Some(rec);
                            ref_eval = cand_eval;
                        }
                        continue;
                    }

                    let ref_cmp = if !self.dry_run
                        && rec.status == "ok"
                        && let Some(ref rrec) = ref_record
                    {
                        compute_kernel_ref_comparison(
                            &cache,
                            rrec,
                            &rec,
                            Some(spec),
                            ref_eval.as_ref(),
                            cand_eval.as_ref(),
                            self.force,
                        )
                        .ok()
                        .flatten()
                    } else {
                        None
                    };

                    let speedup_str = match (
                        ref_record
                            .as_ref()
                            .and_then(|r| r.execution_s.or_else(|| r.primary_time_s())),
                        rec.execution_s.or_else(|| rec.primary_time_s()),
                    ) {
                        (Some(rt), Some(ct)) if rt > 0.0 && ct > 0.0 => {
                            format!("{:.2}x", rt / ct)
                        }
                        _ => "—".to_owned(),
                    };

                    let mut quality_summary = String::new();
                    if let Some(ref cmp) = ref_cmp {
                        if let Some(s) = cmp.ssim {
                            quality_summary.push_str(&format!(" ssim={s:.4}"));
                        }
                        if let Some(ms) = cmp.ms_ssim {
                            quality_summary.push_str(&format!(" ms_ssim={ms:.4}"));
                        }
                        if let Some(psnr) = cmp.psnr_db {
                            quality_summary.push_str(&format!(" psnr={psnr:.1}dB"));
                        }
                        if let Some(vd) = cmp.viescore_o_delta {
                            quality_summary.push_str(&format!(" vie_delta={vd:+.2}"));
                        }
                        if let Some(od) = cmp.ocr_exact_delta {
                            quality_summary.push_str(&format!(" ocr_delta={:+.1}pp", od * 100.0));
                        }
                        if cmp.exact_drift_flagged {
                            exact_drifts += 1;
                            eprintln!(
                                "warning: [kernel-sweep] EXACT DRIFT on {}/{} ({}): SSIM={:.4} < {:.3} vs {EXACT_REF_KERNEL_ID}",
                                model.id,
                                case.id,
                                spec.id,
                                cmp.ssim.unwrap_or(0.0),
                                EXACT_KERNEL_MIN_SSIM,
                            );
                        }
                        if spec.is_lossy {
                            if cmp.meets_quality_floor {
                                lossy_floor_pass += 1;
                                quality_summary.push_str(" floor=PASS");
                            } else {
                                lossy_floor_fail += 1;
                                quality_summary.push_str(" floor=FAIL");
                            }
                        }
                    }

                    println!(
                        "[kernel-sweep] {}/{}/{} [{} {}] status={} exec={:?} e2e={:?} speedup={} pin={}{}",
                        profile.id,
                        model.id,
                        case.id,
                        spec.id,
                        if spec.is_lossy { "lossy" } else { "exact" },
                        rec.status,
                        rec.execution_s,
                        rec.warm_median_s.or(rec.wall_s),
                        speedup_str,
                        if unapplied { "UNAPPLIED" } else { "ok" },
                        quality_summary,
                    );
                }
            }
        }

        if let Some(ref out_dir) = self.out {
            let cfg = BenchReportConfig {
                title: format!(
                    "Cozy Creator — Kernel Matrix Speed × Quality ({})",
                    profile.name
                ),
                current_version: Some(self.cozy_version.clone()),
                old_version: None,
                skip_eval: self.dry_run,
                rescore: false,
                cases,
            };
            let summary = generate_report(&cache, out_dir, &cfg, &scorers)?;
            println!(
                "Generated 5-tab benchmark report at {} | kernel_groups={} kernel_runs={} alerts={} assets={}",
                summary.index_html.display(),
                summary.kernel_sweep_groups,
                summary.kernel_sweep_runs,
                summary.kernel_alerts,
                summary.assets_copied,
            );
        }

        println!(
            "Kernel sweep complete | runs={} unapplied_pins={} exact_drifts={} lossy_floor_pass={} lossy_floor_fail={}",
            total_runs, unapplied_pins, exact_drifts, lossy_floor_pass, lossy_floor_fail,
        );
        Ok(ExitCode::SUCCESS)
    }
}

impl BenchReportArgs {
    fn run(self) -> Result<ExitCode> {
        self.native_scorers.validate_retired_flags()?;
        let parsed_preset = self.vlm.parse_preset()?;
        let cache = BenchCache::open(&self.cache_dir)?;

        let cases = self.suite_args.load()?;
        let out_dir = self
            .out
            .unwrap_or_else(|| default_report_out_dir(self.current_version.as_deref()));

        let scorers = if self.skip_eval {
            BenchScorers::none()
        } else {
            let vlm_backend =
                self.vlm
                    .connect(self.cozy_bin, self.project_dir, self.vlm_model, None)?;
            let vlm_judge = vlm_backend.map(|b| VieScoreJudge::new(b).with_preset(parsed_preset));
            let mut shared_engine = None;
            let face_id = load_optional_face_id_scorer(
                self.yunet_model.as_deref(),
                self.arcface_model.as_deref(),
                self.face_id_dir.as_deref(),
                &mut shared_engine,
            )?;
            let native = self.native_scorers.load(&mut shared_engine)?;
            BenchScorers {
                vlm_judge,
                face_id,
                clip: native.clip,
                dinov2: native.dinov2,
            }
        };

        let cfg = BenchReportConfig {
            title: self.title,
            current_version: self.current_version,
            old_version: self.old_version,
            skip_eval: self.skip_eval,
            rescore: self.rescore,
            cases,
        };

        let summary = generate_report(&cache, &out_dir, &cfg, &scorers)?;
        println!(
            "Generated benchmark report at {} | fal_pairs={} reg_cases={} comfy_cells={} (wins={} losses={}) kernel_groups={} kernel_runs={} alerts={} integrity_warnings={} evals_computed={} assets={}",
            summary.index_html.display(),
            summary.fal_pairs,
            summary.regression_cases,
            summary.comfy_cells,
            summary.comfy_speed_wins,
            summary.comfy_speed_losses,
            summary.kernel_sweep_groups,
            summary.kernel_sweep_runs,
            summary.kernel_alerts,
            summary.integrity_warnings.len(),
            summary.evals_computed,
            summary.assets_copied,
        );
        Ok(ExitCode::SUCCESS)
    }
}

impl BenchServeArgs {
    fn run(self) -> Result<ExitCode> {
        serve_reports(&self.reports_dir, &self.bind, self.port)?;
        Ok(ExitCode::SUCCESS)
    }
}

fn filter_cases(all_cases: Vec<PromptCase>, cases_csv: Option<&str>) -> Result<Vec<PromptCase>> {
    let cases: Vec<PromptCase> = match cases_csv {
        Some(csv) => {
            let wanted = parse_csv_list(csv);
            all_cases
                .into_iter()
                .filter(|c| wanted.iter().any(|w| w == &c.id))
                .collect()
        }
        None => all_cases,
    };
    if cases.is_empty() {
        return Err(EvalError::Config(
            "no benchmark cases matched `--cases` / `--dataset` / `--suite`".into(),
        ));
    }
    Ok(cases)
}

fn resolve_bench_models(models_csv: Option<&str>) -> Result<Vec<ModelBenchSpec>> {
    match models_csv {
        Some(csv) => {
            let mut out = Vec::new();
            for name in parse_csv_list(csv) {
                let spec = find_model_spec(&name)
                    .ok_or_else(|| EvalError::Config(format!("unknown benchmark model `{name}`")))?;
                out.push(spec);
            }
            Ok(out)
        }
        None => Ok(default_model_specs()),
    }
}

fn default_report_out_dir(version: Option<&str>) -> PathBuf {
    let suffix = version
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.replace(['/', '\\', ' '], "-"))
        .unwrap_or_else(|| "report".to_owned());
    PathBuf::from(format!("reports/benchmark-{suffix}"))
}

fn join_or_dash(items: &[String]) -> String {
    if items.is_empty() {
        "—".to_owned()
    } else {
        items.join(", ")
    }
}
