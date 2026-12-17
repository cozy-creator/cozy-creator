//! `cozy-eval bench` CLI subcommand (`seed-cache`, `status`, `run`, `report`, `serve`).

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Args, Subcommand};

use cozy_eval::bench::{
    BenchCache, BenchReportConfig, BenchScorers, ComfyRunner, CozyRunner, CozyRunnerConfig,
    DEFAULT_CACHE_DIR, DEFAULT_POD_COMFY_DIR, DEFAULT_REPORTS_DIR, DEFAULT_V010_DIR, FalRunner,
    ModelBenchSpec, PodManager, PodRentOutcome, PromptCase, PromptRewriter, TARGET_GPU_IDS,
    default_model_specs, default_prompt_cases, find_model_spec, generate_report, load_prompt_suite,
    normalize_gpu_id, serve_reports,
};
use cozy_eval::metrics::vlm_judge::VieScoreJudge;
use cozy_eval::{EvalError, Result};

use super::{NativeScorerArgs, VlmBackendArgs, load_optional_face_id_scorer, parse_csv_list};

#[derive(Debug, Args)]
pub(crate) struct BenchArgs {
    #[command(subcommand)]
    command: BenchCommand,
}

#[derive(Debug, Subcommand)]
#[allow(clippy::large_enum_variant)]
enum BenchCommand {
    /// Import verified v0.1.0 live & perf outputs into the persistent content-addressed cache.
    SeedCache(SeedCacheArgs),
    /// Inspect cached benchmark counts, Cozy versions, ComfyUI SHAs, and covered GPUs.
    Status(StatusArgs),
    /// Run cached benchmarks across `fal`, `regression` (Old Cozy + 3-arm PE), and `comfyui` (7 GPUs).
    Run(BenchRunArgs),
    /// Score cached outputs via `cozy-eval` and build a self-contained 4-tab interactive HTML report.
    Report(BenchReportArgs),
    /// Serve `/home/fidika/cozy_v2/reports/` dynamically with a pure-Rust Tokio HTTP server.
    Serve(BenchServeArgs),
}

#[derive(Debug, Args)]
struct SeedCacheArgs {
    /// Persistent benchmark cache directory.
    #[arg(long, default_value = DEFAULT_CACHE_DIR)]
    cache_dir: PathBuf,
    /// Directory containing verified v0.1.0 `{live/contract.json,perf/live-tables.md}`.
    #[arg(long, default_value = DEFAULT_V010_DIR)]
    v010_dir: PathBuf,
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
    /// Optional comma-separated case IDs (defaults to canonical suite or `--suite`).
    #[arg(long)]
    cases: Option<String>,
    /// Optional path to a custom JSON prompt suite (`PromptCase[]` or `{ "cases": [...] }`).
    #[arg(long)]
    suite: Option<PathBuf>,
    /// Persistent benchmark cache directory.
    #[arg(long, default_value = DEFAULT_CACHE_DIR)]
    cache_dir: PathBuf,
    /// Path to the `cozy` CLI binary.
    #[arg(long, default_value = "cozy")]
    cozy_bin: PathBuf,
    /// Cozy version label stamped onto new Cozy cache records.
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
    /// Plan runs and check cache hits without executing remote APIs or GPU jobs.
    #[arg(long)]
    dry_run: bool,
}

#[derive(Debug, Args)]
struct BenchReportArgs {
    /// Output directory for `index.html`, `report-data.json`, and `assets/`.
    #[arg(long)]
    out: PathBuf,
    /// Persistent benchmark cache directory.
    #[arg(long, default_value = DEFAULT_CACHE_DIR)]
    cache_dir: PathBuf,
    /// Optional custom prompt suite JSON for case titles, references, and OCR targets.
    #[arg(long)]
    suite: Option<PathBuf>,
    /// Cozy version treated as the current candidate in report comparisons.
    #[arg(long)]
    current_version: Option<String>,
    /// Cozy version treated as the baseline ("Old Cozy") in Tab 3.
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
    #[arg(long, default_value = DEFAULT_REPORTS_DIR)]
    reports_dir: PathBuf,
}

impl BenchArgs {
    pub(crate) fn run(self) -> Result<ExitCode> {
        match self.command {
            BenchCommand::SeedCache(args) => args.run(),
            BenchCommand::Status(args) => args.run(),
            BenchCommand::Run(args) => args.run(),
            BenchCommand::Report(args) => args.run(),
            BenchCommand::Serve(args) => args.run(),
        }
    }
}

impl SeedCacheArgs {
    fn run(self) -> Result<ExitCode> {
        let cache = BenchCache::open(&self.cache_dir)?;
        let summary = cache.seed_from_v010(&self.v010_dir)?;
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

        let all_cases: Vec<PromptCase> = match self.suite.as_deref() {
            Some(path) => load_prompt_suite(path)?,
            None => default_prompt_cases(),
        };
        let cases: Vec<PromptCase> = match self.cases.as_deref() {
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
                "no benchmark cases matched `--cases` / `--suite`".into(),
            ));
        }

        let models: Vec<ModelBenchSpec> = match self.models.as_deref() {
            Some(csv) => {
                let mut out = Vec::new();
                for name in parse_csv_list(csv) {
                    let spec = find_model_spec(&name).ok_or_else(|| {
                        EvalError::Config(format!("unknown benchmark model `{name}`"))
                    })?;
                    out.push(spec);
                }
                out
            }
            None => default_model_specs(),
        };

        let mut fal_done = 0usize;
        let mut cozy_done = 0usize;
        let mut comfy_done = 0usize;
        let mut unavailable_gpus: Vec<String> = Vec::new();

        // Track 1: fal.ai reference/oracle track (permanently cached unless --refresh-fal).
        if tracks.iter().any(|t| t == "fal") {
            let fal = FalRunner::from_env(self.timeout_secs, self.refresh_fal, self.dry_run);
            if !self.dry_run && !fal.has_api_key() {
                eprintln!(
                    "warning: FAL_API_KEY unavailable; fal.ai cache misses will be skipped"
                );
            }
            for model in &models {
                for case in &cases {
                    if !model.supports_case(&case.id) {
                        continue;
                    }
                    match fal.run_case(&cache, model, case) {
                        Ok(Some(rec)) => {
                            fal_done += 1;
                            println!(
                                "[fal] {}/{} -> status={} key={} time={:?}",
                                model.id, case.id, rec.status, rec.cache_key, rec.wall_s
                            );
                        }
                        Ok(None) => {}
                        Err(err) => {
                            eprintln!("warning: fal {}/{} failed: {err}", model.id, case.id);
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
                warm_runs: self.warm_runs,
                timeout_secs: self.timeout_secs,
                refresh: self.refresh_cozy,
                dry_run: self.dry_run,
            });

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
                        match cozy.run_case(&cache, model, case, arm, rewriter.as_ref()) {
                            Ok(rec) => {
                                cozy_done += 1;
                                println!(
                                    "[cozy:{arm}] {}/{} -> status={} key={} warm_median={:?}",
                                    model.id, case.id, rec.status, rec.cache_key, rec.warm_median_s
                                );
                            }
                            Err(err) => {
                                eprintln!(
                                    "warning: cozy {}/{}/{} failed: {err}",
                                    model.id, case.id, arm
                                );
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

                let fingerprint = if self.dry_run {
                    std::collections::BTreeMap::new()
                } else {
                    match comfy.probe_fingerprint(&pod_name, gpu_sku) {
                        Ok(fp) => fp,
                        Err(err) => {
                            eprintln!(
                                "warning: failed to probe ComfyUI on `{pod_name}` ({gpu_sku}): {err}"
                            );
                            continue;
                        }
                    }
                };

                let gpu_cozy = CozyRunner::new(CozyRunnerConfig {
                    cozy_bin: self.cozy_bin.clone(),
                    cozy_version: self.cozy_version.clone(),
                    worker_sha: self.worker_sha.clone(),
                    machine: Some(pod_name.clone()),
                    gpu_sku: Some(gpu_sku.clone()),
                    lane: self.lane.clone(),
                    warm_runs: self.warm_runs,
                    timeout_secs: self.timeout_secs,
                    refresh: self.refresh_cozy,
                    dry_run: self.dry_run,
                });

                for model in &models {
                    for case in &cases {
                        if !model.supports_case(&case.id) {
                            continue;
                        }
                        if let Ok(rec) = gpu_cozy.run_case(&cache, model, case, "raw", None) {
                            cozy_done += 1;
                            println!(
                                "[cozy:{gpu_sku}] {}/{} -> status={} time={:?}",
                                model.id, case.id, rec.status, rec.primary_time_s()
                            );
                        }
                        match comfy.run_case(&cache, &pod_name, gpu_sku, model, case, &fingerprint) {
                            Ok(rec) => {
                                comfy_done += 1;
                                println!(
                                    "[comfyui:{gpu_sku}] {}/{} -> status={} time={:?}",
                                    model.id, case.id, rec.status, rec.primary_time_s()
                                );
                            }
                            Err(err) => {
                                eprintln!(
                                    "warning: comfyui {gpu_sku} {}/{} failed: {err}",
                                    model.id, case.id
                                );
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

impl BenchReportArgs {
    fn run(self) -> Result<ExitCode> {
        self.native_scorers.validate_retired_flags()?;
        let parsed_preset = self.vlm.parse_preset()?;
        let cache = BenchCache::open(&self.cache_dir)?;

        let cases = match self.suite.as_deref() {
            Some(path) => load_prompt_suite(path)?,
            None => default_prompt_cases(),
        };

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

        let summary = generate_report(&cache, &self.out, &cfg, &scorers)?;
        println!(
            "Generated benchmark report at {} | fal_pairs={} reg_cases={} comfy_cells={} (wins={} losses={}) alerts={} evals_computed={} assets={}",
            summary.index_html.display(),
            summary.fal_pairs,
            summary.regression_cases,
            summary.comfy_cells,
            summary.comfy_speed_wins,
            summary.comfy_speed_losses,
            summary.kernel_alerts,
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

fn join_or_dash(items: &[String]) -> String {
    if items.is_empty() {
        "—".to_owned()
    } else {
        items.join(", ")
    }
}
