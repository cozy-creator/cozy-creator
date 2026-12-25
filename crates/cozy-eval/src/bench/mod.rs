//! Pure-Rust general-purpose cached benchmark & checking system (`cozy-eval bench`).
//!
//! Covers:
//! - Persistent content-addressed caching (`fal`, `cozy`, `comfyui`, `eval`, `blobs`) with
//!   idempotent seeding from verified v0.1.0 live & perf runs ([`cache`]).
//! - 7-GPU target matrix (`B200`, `H100`, `RTX 5090`, `RTX 4090`, `RTX 5070 Ti`, `RTX 3090`,
//!   `RTX 3060`) plus `RTX PRO 6000`, manifest-driven active model benchmark specs + data-only
//!   external oracle overlays, TensorHub dataset suite resolution ([`resolve_hub_bench_suite`]),
//!   [`KernelTelemetry`], and [`BenchEvalScore`] ([`schema`]).
//! - Real isolated `cozy run` execution (`COZY_HOME` unset, disposable scratch projects), Calcifer
//!   SSE prompt rewriting (`"default"` Qwen-4 & `"native"` Official PE), secret-safe fal.ai runner
//!   with HTTP 410 handling, safe RAII GPU pod rental (`PodManager` / `RentedPod`), and
//!   cache-first ComfyUI SSH runner with `--lowvram` / `--novram` OOM retries ([`runners`]).
//! - Self-contained 5-tab dark-mode HTML report generator wired directly into `cozy-eval`'s own
//!   scoring pipeline, including Tab 5 (`Kernel Matrix: Speed × Quality`) ([`report`]).
//! - Pure-Rust Tokio HTTP/1.1 static report server with dynamic auto-discovery ([`serve`]).

mod arms;
pub mod cache;
pub mod comfy;
mod kept;
pub mod report;
pub mod runners;
pub mod schema;
pub mod serve;

pub use cache::{
    BenchCache, CacheCounts, CacheStatus, SeedSummary, comfy_cache_key, cozy_cache_key,
    cozy_kernel_cache_key, eval_cache_key, fal_cache_key, kernel_ref_cache_key,
};
pub use comfy::{
    COMFY_PINNED_DEPS, COMFY_RESULT_MARKER, COMFY_SUPPORTED_MODELS, COMFY_UPSTREAM_REPO,
    COMFY_UPSTREAM_SHA, ComfyCellOutput, ComfyRunner, DEFAULT_POD_COMFY_DIR, GpuComputeApp,
    IDLE_GPU_MAX_USED_MIB, comfy_model_supported, materialize_comfy_record,
    parse_comfy_cell_output, parse_nvidia_smi_compute_apps, validate_gpu_idle,
};
pub use report::{
    BenchReportConfig, BenchScorers, GeneratedReportSummary, compute_kernel_ref_comparison,
    generate_report, resolve_record_ref_paths, score_record_if_needed,
};
pub use runners::{
    ConsecutiveFailureGuard, CozyRunner, CozyRunnerConfig, DEFAULT_MAX_CONSECUTIVE_FAILURES,
    FalRunner, MachineBuildInfo, PodManager, PodRentOutcome, PromptRewriter, RentedPod,
    RewriteOutcome, detect_git_rc_tag, detect_machine_gpu, detect_machine_info,
    is_fatal_preflight_error, resolve_rc_version,
};
pub use schema::{
    BenchEvalScore, CacheRecord, DEFAULT_BENCH_DATASET, EXACT_KERNEL_MIN_SSIM, EXACT_REF_KERNEL_ID,
    GPU_PROFILES, GpuProfile, KERNEL_SETTINGS, KernelRefComparison, KernelSettingSpec,
    KernelTelemetry, LOSSY_QUALITY_FLOOR_SSIM, LOSSY_QUALITY_FLOOR_VIE_DELTA, ModelBenchSpec,
    PromptCase, TARGET_GPU_IDS, compare_semver_versions, default_model_specs, find_kernel_setting,
    find_model_spec, gpu_profile, kernel_settings_for_arch, load_prompt_suite, normalize_gpu_id,
    normalize_kernel_setting_id, resolve_hub_bench_suite, resolve_hub_bench_suite_with_calcifer,
    validate_prompt_suite_assets,
};
pub use serve::{DiscoveredReport, discover_reports, serve_reports};
