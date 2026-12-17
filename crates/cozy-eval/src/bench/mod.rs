//! Pure-Rust general-purpose cached benchmark & checking system (`cozy-eval bench`).
//!
//! Covers:
//! - Persistent content-addressed caching (`fal`, `cozy`, `comfyui`, `eval`, `blobs`) with
//!   idempotent seeding from verified v0.1.0 live & perf runs ([`cache`]).
//! - 7-GPU target matrix (`B200`, `H100`, `RTX 5090`, `RTX 4090`, `RTX 5070 Ti`, `RTX 3090`,
//!   `RTX 3060`) plus `RTX PRO 6000`, 14 model benchmark specs, canonical 5 hard image scenes +
//!   `h3_turbo_15s` video+audio scene, [`KernelTelemetry`], and [`BenchEvalScore`] ([`schema`]).
//! - Real isolated `cozy run` execution (`COZY_HOME` unset, disposable scratch projects), Calcifer
//!   SSE prompt rewriting (`"default"` Qwen-4 & `"native"` Official PE), secret-safe fal.ai runner
//!   with HTTP 410 handling, safe RAII GPU pod rental (`PodManager` / `RentedPod`), and
//!   cache-first ComfyUI SSH runner with `--lowvram` / `--novram` OOM retries ([`runners`]).
//! - Self-contained 5-tab dark-mode HTML report generator wired directly into `cozy-eval`'s own
//!   scoring pipeline, including Tab 5 (`Kernel Matrix: Speed × Quality`) ([`report`]).
//! - Pure-Rust Tokio HTTP/1.1 static report server with dynamic auto-discovery ([`serve`]).

pub mod cache;
pub mod report;
pub mod runners;
pub mod schema;
pub mod serve;

pub use cache::{
    BenchCache, CacheCounts, CacheStatus, DEFAULT_CACHE_DIR, DEFAULT_V010_DIR, SeedSummary,
    comfy_cache_key, cozy_cache_key, cozy_kernel_cache_key, eval_cache_key, fal_cache_key,
    kernel_ref_cache_key,
};
pub use report::{
    BenchReportConfig, BenchScorers, GeneratedReportSummary, compute_kernel_ref_comparison,
    generate_report, resolve_record_ref_paths, score_record_if_needed,
};
pub use runners::{
    ComfyRunner, CozyRunner, CozyRunnerConfig, DEFAULT_FAL_ENV_PATH, DEFAULT_POD_COMFY_DIR,
    FalRunner, PodManager, PodRentOutcome, PromptRewriter, RentedPod, RewriteOutcome,
};
pub use schema::{
    BenchEvalScore, CacheRecord, DEFAULT_REFS_DIR, EXACT_KERNEL_MIN_SSIM, EXACT_REF_KERNEL_ID,
    GPU_PROFILES, GpuProfile, KERNEL_SETTINGS, KernelRefComparison, KernelSettingSpec,
    KernelTelemetry, LOSSY_QUALITY_FLOOR_SSIM, LOSSY_QUALITY_FLOOR_VIE_DELTA, ModelBenchSpec,
    PromptCase, TARGET_GPU_IDS, default_model_specs, default_prompt_cases,
    fallback_ref_paths_for_case, find_kernel_setting, find_model_spec, gpu_profile,
    kernel_settings_for_arch, load_prompt_suite, normalize_gpu_id, normalize_kernel_setting_id,
};
pub use serve::{DEFAULT_REPORTS_DIR, DiscoveredReport, discover_reports, serve_reports};
