//! `cozy-eval` CLI binary — zero-Python native Rust quality benchmark runner, scorer,
//! contact-sheet generator, regression comparator, and fine-tune/training trajectory analyzer.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use clap::{Parser, Subcommand};
use strassen::SmArch;
use strassen::engine::Engine;
#[cfg(feature = "cuda")]
use strassen::engine::EngineConfig;
use strassen_media::{RgbImage, decode_image_file_rgb};

use cozy_eval::arena::{ArenaConfig, render_arena_markdown, run_arena, save_arena_report};
use cozy_eval::manifest::{
    BenchmarkSuite, ChangeKind, EvalItem, EvalLane, EvalTrack, ModelModality, ModelSpec,
    default_benchmark_suite, default_full_benchmark_suite, default_model_catalog,
    default_video_benchmark_suite, resolve_hub_dataset, resolve_models,
};
use cozy_eval::metrics::clip::NativeClipScorer;
use cozy_eval::metrics::dinov2::NativeDinov2Scorer;
use cozy_eval::metrics::face_id::{NativeFaceIdScorer, discover_face_id_weights};
use cozy_eval::metrics::fid::{
    DEFAULT_KID_NUM_SUBSETS, DEFAULT_KID_SUBSET_SIZE, DistributionReport,
};
use cozy_eval::metrics::similarity::{
    ColorHistogramScorer, SubjectSimilarityScorer, compute_set_diversity,
};
use cozy_eval::metrics::ssim::{
    CopyPasteConfig, compute_copy_paste_report, compute_image_signal_stats,
};
use cozy_eval::metrics::video::{
    DEFAULT_VIDEO_KEYFRAMES, VideoEvalConfig, compute_video_face_id_consistency,
    evaluate_video_file, save_filmstrip_png,
};
use cozy_eval::metrics::vlm_judge::{
    CozyLlamaJudge, DEFAULT_COZY_VLM_BATCH_SIZE, DEFAULT_COZY_VLM_TARGET, DEFAULT_VLM_MAX_SIDE,
    MAX_COZY_RUN_BATCH_SIZE, VieScoreJudge, VlmBatchItem, VlmBatchMedia, VlmRubricPreset,
    validate_vlm_machine, validate_vlm_target,
};
use cozy_eval::metrics::MetricRegistry;
use cozy_eval::pe_corpus::{apply_item_shard, parse_shard_spec, resolve_corpus_preset};
use cozy_eval::prompt_expander::{
    CalciferRewriteHttpClient, PromptExpanderConfig, PromptExpanderCorpus, PromptExpanderScorers,
    prompt_expander_model_catalog, render_prompt_expander_html, render_prompt_expander_markdown,
    resolve_prompt_expander_models, run_prompt_expander_benchmark_with_scorers,
    save_prompt_expander_json,
};
use cozy_eval::protocols::{
    EvalProtocolMode, compute_protocol_reports, grade_dpg_item, grade_geneval_item, grade_ocr_item,
    parse_protocol_modes,
};
use cozy_eval::report::{
    EvalReport, load_json_report, render_comparison_markdown, render_distribution_markdown,
    render_markdown_scorecard, render_null_control_markdown, render_trajectory_markdown,
    save_json_report,
};
use cozy_eval::runner::{
    CheckpointTarget, RunRecord, RunnerConfig, is_valid_video_file, run_suite,
    validate_target_label,
};
use cozy_eval::sheet::{ContactSheetConfig, generate_all_contact_sheets};
use cozy_eval::validity::{
    CheckpointPoint, ComparisonConfig, EvalProtocol, EvalSeries, GateThresholds, ItemEvalScore,
    NullControlReport, Verdict, aggregate_report, analyze_trajectory, compare_reports,
    evaluate_gate, measure_null_control,
};
use cozy_eval::{EvalError, Result};

#[derive(Debug, Parser)]
#[command(
    name = "cozy-eval",
    version,
    about = "Native Rust model quality evaluation harness for Cozy (sanity gates, LoRA/fine-tune sweeps, training trajectories)"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
#[allow(clippy::large_enum_variant)]
enum Commands {
    /// List supported Cozy image and video models in the built-in benchmark catalog.
    ListModels {
        /// Include non-primary turbo/base and 80 GB class variant aliases.
        #[arg(long)]
        all: bool,
        /// Optional modality filter (`image` or `video`).
        #[arg(long)]
        modality: Option<String>,
        /// Emit machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
    /// Execute real `cozy run` jobs across models/checkpoints and benchmark tracks.
    Run {
        /// Optional path to a benchmark manifest JSON (overrides built-in suite).
        #[arg(long)]
        manifest: Option<PathBuf>,
        /// Built-in benchmark suite selector (`image`, `video`, or `all`).
        #[arg(long)]
        suite: Option<String>,
        /// Comma-separated model names, `all` (primary for selected tracks), `all-image`, `all-video`, or `all-variants`.
        #[arg(long, default_value = "all")]
        models: String,
        /// Comma-separated tracks (`t2i,ref,edit,video`). Defaults to `video` when `--suite video`, else `t2i,ref,edit`.
        #[arg(long)]
        tracks: Option<String>,
        /// Optional comma-separated item IDs to run.
        #[arg(long)]
        items: Option<String>,
        /// Target Cozy machine (`cozy run --on <machine>`).
        #[arg(long)]
        machine: Option<String>,
        /// Precision lane override (`bf16`, `fp8`, `int8`).
        #[arg(long)]
        lane: Option<String>,
        /// Deterministic RNG seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Optional megapixels override (clamped per model).
        #[arg(long)]
        megapixels: Option<f32>,
        /// Per-invocation timeout in seconds.
        #[arg(long, default_value_t = 600)]
        timeout: u64,
        /// Isolated scratch Cozy project directory (defaults to `<temp_dir>/cozy_eval_proj`).
        #[arg(long)]
        project_dir: Option<PathBuf>,
        /// Base directory for resolving relative dataset reference paths.
        #[arg(long, conflicts_with = "dataset")]
        datasets_dir: Option<PathBuf>,
        /// TensorHub dataset reference (`<org>/<name>[@<release|sha256:...>]`) to pull, verify, and materialize into the local cache.
        #[arg(long, value_name = "ORG/NAME[@REV]", conflicts_with = "datasets_dir")]
        dataset: Option<String>,
        /// Output directory for generated images and `.meta.json` records.
        #[arg(long, default_value = "eval_results")]
        results_dir: PathBuf,
        /// Path to the `cozy` binary.
        #[arg(long, default_value = "cozy")]
        cozy_bin: String,
        /// Repeatable `--model-override slot=ref` forwarded to `cozy run`.
        #[arg(long = "model-override")]
        model_overrides: Vec<String>,
        /// Repeatable `--lora <spec>` forwarded to `cozy run` (e.g. LoRA/fine-tune sweeps).
        #[arg(long = "lora")]
        lora_overrides: Vec<String>,
        /// Optional custom output label (requires exactly 1 selected model, e.g. `step_1000`).
        #[arg(long)]
        label: Option<String>,
        /// Optional training step number recorded in `.meta.json`.
        #[arg(long)]
        step: Option<u64>,
        /// Re-run even if a valid output PNG already exists.
        #[arg(long)]
        overwrite: bool,
        /// Print exact commands and payloads without executing `cozy run`.
        #[arg(long)]
        dry_run: bool,
    },
    /// Score rendered outputs (signal integrity, SSIM/MS-SSIM, verbatim-copy guard, video/audio
    /// quality, optional native FaceID, optional VLM judge) and emit JSON + Markdown scorecard +
    /// optional PNG contact sheets.
    Score {
        /// Optional path to a benchmark manifest JSON (overrides built-in suite).
        #[arg(long)]
        manifest: Option<PathBuf>,
        /// Built-in benchmark suite selector (`image`, `video`, or `all`).
        #[arg(long)]
        suite: Option<String>,
        /// Base directory for resolving relative dataset reference paths.
        #[arg(long, conflicts_with = "dataset")]
        datasets_dir: Option<PathBuf>,
        /// TensorHub dataset reference (`<org>/<name>[@<release|sha256:...>]`) to pull, verify, and materialize into the local cache.
        #[arg(long, value_name = "ORG/NAME[@REV]", conflicts_with = "datasets_dir")]
        dataset: Option<String>,
        /// Directory containing `<model>/<track>/<item_id>.{png,mp4}` results.
        #[arg(long, default_value = "eval_results")]
        results_dir: PathBuf,
        /// Output directory for `scores.json`, `scorecard.md`, and `contact_sheets/`.
        #[arg(long, default_value = "eval_reports")]
        out_dir: PathBuf,
        /// Evaluation lane (`quality-benchmark`, `paired-parity`, `training-trajectory`).
        #[arg(long, default_value = "quality-benchmark")]
        eval_lane: String,
        /// Optional comma-separated models to score (defaults to all subdirs in `--results-dir`).
        #[arg(long)]
        models: Option<String>,
        /// Comma-separated tracks to score (`t2i,ref,edit,video`). Defaults to `video` when `--suite video`, else `t2i,ref,edit`.
        #[arg(long)]
        tracks: Option<String>,
        /// Target Cozy machine for native batched `cozy run qwen3.6/ask` VLM judging (e.g. `kakeru`, `local`).
        #[arg(long)]
        vlm_machine: Option<String>,
        /// Built-in Cozy VLM entrypoint used with `--vlm-machine` (`qwen3.6/ask`, `qwen3.5/ask`, `qwen3/ask`, or future `qwen4/ask`).
        #[arg(long, default_value = DEFAULT_COZY_VLM_TARGET)]
        vlm_target: String,
        /// VLM evaluation rubric preset (`viescore`, `unified-reward`, `hpsv3`).
        #[arg(long, default_value = "viescore")]
        vlm_preset: String,
        /// Prompts packed per `cozy run <vlm-target>` call when using `--vlm-machine` (clamped `1..=16`).
        #[arg(long, default_value_t = DEFAULT_COZY_VLM_BATCH_SIZE)]
        vlm_batch_size: usize,
        /// Path to the `cozy` binary (used with `--vlm-machine`).
        #[arg(long, default_value = "cozy")]
        cozy_bin: PathBuf,
        /// Isolated scratch Cozy project directory for `--vlm-machine` (defaults to `<temp_dir>/cozy_eval_vlm_proj`).
        #[arg(long)]
        project_dir: Option<PathBuf>,
        /// Native `cozy-llama` IPC socket path for VIEScore VLM judging (e.g. Qwen3.5-9B / Qwen2.5-VL-7B).
        #[arg(long)]
        vlm_socket: Option<PathBuf>,
        /// Checkpoint snapshot path or TensorFS digest (`sha256:...`) loaded onto `--vlm-socket` (`cozy-llama` IPC).
        #[arg(long, value_name = "PATH_OR_DIGEST")]
        vlm_snapshot: Option<PathBuf>,
        /// Optional TensorFS store directory (e.g. `/var/lib/tensorfs`) used with `--vlm-snapshot`.
        #[arg(long, value_name = "PATH")]
        vlm_store: Option<PathBuf>,
        /// Optional checkpoint component name (e.g. `model`) used with `--vlm-snapshot`.
        #[arg(long, value_name = "NAME")]
        vlm_component: Option<String>,
        /// Device spec passed to `cozy-llama` IPC (`cuda:0` or `cpu`).
        #[arg(long, default_value = "cuda:0")]
        vlm_devices: String,
        /// OpenAI-compatible HTTP base URL for VIEScore VLM judging (e.g. `http://127.0.0.1:8080/v1`).
        #[arg(long)]
        vlm_url: Option<String>,
        /// Model name sent to `--vlm-url`.
        #[arg(long, default_value = "Qwen/Qwen2.5-VL-7B-Instruct")]
        vlm_model: String,
        /// Optional API key for `--vlm-url` (falls back to `COZY_EVAL_VLM_API_KEY`).
        #[arg(long)]
        vlm_api_key: Option<String>,
        /// Path to native Strassen CLIP vision `.safetensors` weights (enables CLIP-I, and CLIP-T with text+tokenizer).
        #[arg(long)]
        clip_vision_model: Option<PathBuf>,
        /// Optional path to separate CLIP text `.safetensors` weights (omit if combined in `--clip-vision-model`).
        #[arg(long)]
        clip_text_model: Option<PathBuf>,
        /// Path to CLIP tokenizer (`tokenizer.json` file, or directory with `tokenizer.json` or `vocab.json` + `merges.txt`).
        #[arg(long)]
        clip_tokenizer: Option<PathBuf>,
        /// Path to native Strassen PickScore_v1 (CLIP-ViT-H/14) `.safetensors` weights.
        #[arg(long)]
        pickscore_model: Option<PathBuf>,
        /// Optional path to PickScore tokenizer (falls back to sibling tokenizer or `--clip-tokenizer`).
        #[arg(long)]
        pickscore_tokenizer: Option<PathBuf>,
        /// Path to native Strassen DINOv2 `.safetensors` weights (enables DINOv2-I subject similarity and video subject consistency).
        #[arg(long)]
        dinov2_weights: Option<PathBuf>,
        /// Comma-separated canonical benchmark protocol graders to enable (`dpg,ocr,geneval,gedit,vbench2,all`).
        #[arg(long)]
        protocol: Option<String>,
        /// Path to native Strassen YuNet face detector `.safetensors` weights.
        #[arg(long)]
        yunet_model: Option<PathBuf>,
        /// Path to native Strassen ArcFace embedder `.safetensors` weights.
        #[arg(long)]
        arcface_model: Option<PathBuf>,
        /// Directory containing `yunet*.safetensors` and `arcface*.safetensors` for auto-discovery.
        #[arg(long)]
        face_id_dir: Option<PathBuf>,
        /// Number of evenly spaced keyframes sampled per video clip (1..=32).
        #[arg(long, default_value_t = DEFAULT_VIDEO_KEYFRAMES)]
        video_keyframes: usize,
        /// Optional path to a `NullControlReport` JSON file to apply to the release gate.
        #[arg(long)]
        null_control: Option<PathBuf>,
        /// Skip generating PNG contact sheets.
        #[arg(long)]
        no_sheets: bool,
        /// Protocol metadata: git SHA.
        #[arg(long, default_value = "unknown")]
        git_sha: String,
        /// Protocol metadata: machine name.
        #[arg(long, default_value = "local")]
        machine: String,
        /// Protocol metadata: GPU model.
        #[arg(long, default_value = "unknown")]
        gpu: String,
        /// Protocol metadata: RNG seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Generate paired PNG contact sheets (and video filmstrip sheets) from a results directory
    /// and optional `scores.json`.
    Sheet {
        /// Optional path to a benchmark manifest JSON (overrides built-in suite).
        #[arg(long)]
        manifest: Option<PathBuf>,
        /// Built-in benchmark suite selector (`image`, `video`, or `all`).
        #[arg(long)]
        suite: Option<String>,
        /// Base directory for resolving relative dataset reference paths.
        #[arg(long, conflicts_with = "dataset")]
        datasets_dir: Option<PathBuf>,
        /// TensorHub dataset reference (`<org>/<name>[@<release|sha256:...>]`) to pull, verify, and materialize into the local cache.
        #[arg(long, value_name = "ORG/NAME[@REV]", conflicts_with = "datasets_dir")]
        dataset: Option<String>,
        /// Directory containing `<model>/<track>/<item_id>.png` results.
        #[arg(long, default_value = "eval_results")]
        results_dir: PathBuf,
        /// Optional path to `scores.json` for metric badge overlays.
        #[arg(long)]
        scores: Option<PathBuf>,
        /// Output directory for generated PNG contact sheets.
        #[arg(long, default_value = "eval_reports/contact_sheets")]
        out_dir: PathBuf,
        /// Optional comma-separated models to render.
        #[arg(long)]
        models: Option<String>,
    },
    /// Compare a baseline and candidate `scores.json` report for regressions & CI release gates.
    Compare {
        /// Path to baseline `scores.json`.
        #[arg(long)]
        baseline: PathBuf,
        /// Path to candidate `scores.json`.
        #[arg(long)]
        candidate: PathBuf,
        /// Optional output path for Markdown diff report.
        #[arg(long)]
        out_md: Option<PathBuf>,
        /// Optional output path for JSON diff report.
        #[arg(long)]
        out_json: Option<PathBuf>,
        /// Maximum tolerated VIEScore O drop before failing.
        #[arg(long, default_value_t = 0.5)]
        max_drop: f64,
        /// Allow comparing reports with mismatched suite or lane (emits warning instead of error).
        #[arg(long)]
        allow_protocol_mismatch: bool,
        /// Exit with non-zero code when the comparison verdict is `FAIL`.
        #[arg(long)]
        fail_on_regression: bool,
    },
    /// Measure a zero-change (`seed-only`) null control across two same-weight, different-seed
    /// `scores.json` reports and emit JSON + Markdown noise-budget summary.
    NullControl {
        /// Path to Arm A `scores.json` (seed A).
        #[arg(long)]
        arm_a: PathBuf,
        /// Path to Arm B `scores.json` (seed B).
        #[arg(long)]
        arm_b: PathBuf,
        /// Maximum tolerated VIEScore O seed-only delta before disregarding `vlm_overall`.
        #[arg(long, default_value_t = 0.5)]
        max_vlm_noise: f64,
        /// Maximum tolerated FaceID seed-only delta before disregarding `face_id`.
        #[arg(long, default_value_t = 0.05)]
        max_face_noise: f64,
        /// Optional output path for Markdown null-control summary.
        #[arg(long)]
        out_md: Option<PathBuf>,
        /// Optional output path for JSON null-control report.
        #[arg(long)]
        out_json: Option<PathBuf>,
    },
    /// Analyze a multi-checkpoint fine-tuning / LoRA / training series for Pareto frontier and
    /// overfitting / mode-collapse alerts.
    Trajectory {
        /// Name of the training/fine-tune series.
        #[arg(long, default_value = "checkpoint-sweep")]
        name: String,
        /// Repeatable `<label>:<step>:<scores.json>` entries (e.g. `base:0:base.json`, `step_500:500:s500.json`).
        #[arg(long = "checkpoint", required = true)]
        checkpoints: Vec<String>,
        /// Optional model key inside each `scores.json` (defaults to the first model in each file).
        #[arg(long)]
        model: Option<String>,
        /// Optional output path for Markdown trajectory report.
        #[arg(long)]
        out_md: Option<PathBuf>,
        /// Optional output path for JSON trajectory report.
        #[arg(long)]
        out_json: Option<PathBuf>,
    },
    /// Blind A/B pairwise arena comparing 2+ models/checkpoints with position-swap de-biasing and
    /// deterministic Bradley-Terry Elo ratings (`arena.json` + `arena.md`).
    Arena {
        /// Comma-separated model names to compare (minimum 2; defaults to all subdirs in `--results-dir`).
        #[arg(long)]
        models: Option<String>,
        /// Directory containing `<model>/<track>/<item_id>.{png,mp4}` results.
        #[arg(long, default_value = "eval_results")]
        results_dir: PathBuf,
        /// Output directory for `arena.json`, `arena.md`, and optional `strips/`.
        #[arg(long, default_value = "eval_arena")]
        out_dir: PathBuf,
        /// Optional path to a benchmark manifest JSON (overrides built-in suite).
        #[arg(long)]
        manifest: Option<PathBuf>,
        /// Built-in benchmark suite selector (`image`, `video`, or `all`).
        #[arg(long)]
        suite: Option<String>,
        /// Base directory for resolving relative dataset reference paths.
        #[arg(long, conflicts_with = "dataset")]
        datasets_dir: Option<PathBuf>,
        /// TensorHub dataset reference (`<org>/<name>[@<release|sha256:...>]`).
        #[arg(long, value_name = "ORG/NAME[@REV]", conflicts_with = "datasets_dir")]
        dataset: Option<String>,
        /// Comma-separated tracks to compare (`t2i,ref,edit,video`).
        #[arg(long)]
        tracks: Option<String>,
        /// Optional comma-separated item IDs to compare.
        #[arg(long)]
        items: Option<String>,
        /// Target Cozy machine for native batched `cozy run qwen3.6/ask` pairwise judging.
        #[arg(long)]
        vlm_machine: Option<String>,
        /// Built-in Cozy VLM entrypoint used with `--vlm-machine` (default `qwen3.6/ask`).
        #[arg(long, default_value = DEFAULT_COZY_VLM_TARGET)]
        vlm_target: String,
        /// VLM pairwise rubric preset (`viescore`, `unified-reward`, `hpsv3`).
        #[arg(long, default_value = "viescore")]
        vlm_preset: String,
        /// Prompts packed per `cozy run <vlm-target>` call when using `--vlm-machine` (clamped `1..=16`).
        #[arg(long, default_value_t = DEFAULT_COZY_VLM_BATCH_SIZE)]
        vlm_batch_size: usize,
        /// Path to the `cozy` binary (used with `--vlm-machine`).
        #[arg(long, default_value = "cozy")]
        cozy_bin: PathBuf,
        /// Isolated scratch Cozy project directory for `--vlm-machine`.
        #[arg(long)]
        project_dir: Option<PathBuf>,
        /// Native `cozy-llama` IPC socket path for blind pairwise VLM judging.
        #[arg(long)]
        vlm_socket: Option<PathBuf>,
        /// Checkpoint snapshot path or TensorFS digest (`sha256:...`) loaded onto `--vlm-socket`.
        #[arg(long, value_name = "PATH_OR_DIGEST")]
        vlm_snapshot: Option<PathBuf>,
        /// Optional TensorFS store directory used with `--vlm-snapshot`.
        #[arg(long, value_name = "PATH")]
        vlm_store: Option<PathBuf>,
        /// Optional checkpoint component name used with `--vlm-snapshot`.
        #[arg(long, value_name = "NAME")]
        vlm_component: Option<String>,
        /// Device spec passed to `cozy-llama` IPC (`cuda:0` or `cpu`).
        #[arg(long, default_value = "cuda:0")]
        vlm_devices: String,
        /// OpenAI-compatible HTTP base URL for blind pairwise VLM judging.
        #[arg(long)]
        vlm_url: Option<String>,
        /// Model name sent to `--vlm-url`.
        #[arg(long, default_value = "Qwen/Qwen2.5-VL-7B-Instruct")]
        vlm_model: String,
        /// Optional API key for `--vlm-url` (falls back to `COZY_EVAL_VLM_API_KEY`).
        #[arg(long)]
        vlm_api_key: Option<String>,
        /// Disable position-swap `(A,B)` + `(B,A)` de-biasing (not recommended; default is ON).
        #[arg(long)]
        no_swap: bool,
        /// Emit blind side-by-side comparison strip PNGs under `<out-dir>/strips/`.
        #[arg(long)]
        strips: bool,
        /// Number of evenly spaced keyframes sampled per video clip (1..=32).
        #[arg(long, default_value_t = DEFAULT_VIDEO_KEYFRAMES)]
        video_keyframes: usize,
    },
    /// Compute pure-Rust Clean-FID / DINOv2-FID & unbiased polynomial-kernel KID between two
    /// directories of real and generated images.
    #[command(visible_alias = "fid")]
    Distribution {
        /// Directory of real / reference images.
        #[arg(long)]
        real_dir: PathBuf,
        /// Directory of generated / candidate images.
        #[arg(long)]
        gen_dir: PathBuf,
        /// Path to native Strassen DINOv2 `.safetensors` weights (computes DINOv2-FID & DINOv2-KID).
        #[arg(long)]
        dinov2_weights: Option<PathBuf>,
        /// Path to native Strassen CLIP vision `.safetensors` weights (computes CLIP-FID & CLIP-KID).
        #[arg(long)]
        clip_weights: Option<PathBuf>,
        /// Number of deterministic random subsets for KID estimation.
        #[arg(long, default_value_t = DEFAULT_KID_NUM_SUBSETS)]
        num_subsets: usize,
        /// Subset size per KID draw (clamped to `min(n_real, n_gen)`).
        #[arg(long, default_value_t = DEFAULT_KID_SUBSET_SIZE)]
        subset_size: usize,
        /// Optional output path for structured JSON `DistributionReport`.
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// 3-Arm Prompt-Expander Benchmark (#4457, #4543): compare Arm 1 (Raw draft) vs Arm 2 (Official PE)
    /// vs Arm 3 (4-bit Qwen4-35B + `rewrite.rs` profiles) across Track 1 (T2I), Track 2 (Image-Edit),
    /// and Track 3 (Image-Reference), emitting JSON + side-by-side HTML + Markdown reports with
    /// GenEval, DPG-Bench (presence + absence), OCR, GEdit-Bench, PickScore/CLIP-T/DINOv2-I, and
    /// position-swap de-biased Bradley-Terry Elo (95% bootstrap CIs).
    #[command(name = "prompt-expander", visible_alias = "pe-bench")]
    PromptExpander {
        /// Comma-separated model names or presets (`pe-core`, `pe-large-n`, `pe-models`, `all-pe`).
        #[arg(long, default_value = "pe-core")]
        models: String,
        /// Built-in corpus preset (`default` = 21 curated items; `large-n` = 144 real-benchmark items across t2i/edit/ref).
        #[arg(long, default_value = "default")]
        corpus_preset: String,
        /// Optional path to a custom `PromptExpanderCorpus` JSON manifest (overrides `--corpus-preset`).
        #[arg(long)]
        corpus: Option<PathBuf>,
        /// Export the selected `--corpus-preset` corpus to JSON and exit without running.
        #[arg(long)]
        dump_corpus: Option<PathBuf>,
        /// Optional comma-separated category filter (e.g. `geneval,dpg_presence_absence,ocr_typography,aesthetic_sdxl_dialect,image_edit,reference_identity`).
        #[arg(long)]
        categories: Option<String>,
        /// Optional comma-separated corpus item IDs to run.
        #[arg(long)]
        items: Option<String>,
        /// Optional 1-indexed deterministic item shard (`INDEX/TOTAL`, e.g. `1/4`) for parallel GPU pods.
        #[arg(long, value_name = "INDEX/TOTAL")]
        shard: Option<String>,
        /// Target Cozy machine (`cozy run --on <machine>`) for rendering (and default for rewriter & VLM judge).
        #[arg(long)]
        machine: Option<String>,
        /// Optional target model precision lane (`bf16`, `fp8`, `int8`).
        #[arg(long)]
        lane: Option<String>,
        /// Optional global seed override (by default each corpus item uses its deterministic fixed seed).
        #[arg(long)]
        seed_override: Option<u64>,
        /// Optional megapixels override (clamped per model).
        #[arg(long)]
        megapixels: Option<f32>,
        /// Per-invocation timeout in seconds.
        #[arg(long, default_value_t = 600)]
        timeout: u64,
        /// Isolated scratch Cozy project directory (defaults to a unique temporary directory removed on exit).
        #[arg(long)]
        project_dir: Option<PathBuf>,
        /// Base directory for resolving relative dataset reference paths.
        #[arg(long, conflicts_with = "dataset")]
        datasets_dir: Option<PathBuf>,
        /// TensorHub dataset reference (`<org>/<name>[@<release|sha256:...>]`) to materialize for ref/edit items.
        #[arg(long, value_name = "ORG/NAME[@REV]", conflicts_with = "datasets_dir")]
        dataset: Option<String>,
        /// Output directory for rendered per-arm media and `.meta.json` caches.
        #[arg(long, default_value = "eval_prompt_expander_results")]
        results_dir: PathBuf,
        /// Output directory for `prompt_expander_report.{json,html,md}` and optional `blind_sheets/`.
        #[arg(long, default_value = "eval_prompt_expander_report")]
        out_dir: PathBuf,
        /// Path to the `cozy` binary.
        #[arg(long, default_value = "cozy")]
        cozy_bin: String,
        /// Live Calcifer HTTP base URL (e.g. `http://127.0.0.1:8881`; auto-discovered from `calcifer.lock` when omitted).
        #[arg(long)]
        calcifer_url: Option<String>,
        /// Optional Calcifer project ID, code, or name (defaults to resolving/opening `--project-dir` on Calcifer).
        #[arg(long)]
        calcifer_project: Option<String>,
        /// Optional Calcifer loopback bearer token (auto-matched from `calcifer.lock.holder` or `COZY_CALCIFER_TOKEN` when omitted).
        #[arg(long)]
        calcifer_token: Option<String>,
        /// Retired bypass flag (fails loudly: Arm 3 now runs exclusively via Calcifer `/rewrite` + project-box runs).
        #[arg(long, hide = true)]
        rewriter_machine: Option<String>,
        /// Retired bypass flag (fails loudly: Arm 3 now runs exclusively via Calcifer `/rewrite` + project-box runs).
        #[arg(long, hide = true)]
        rewriter_target: Option<String>,
        /// Retired bypass flag (fails loudly: Arm 3 now runs exclusively via Calcifer `/rewrite` + project-box runs).
        #[arg(long, hide = true)]
        rewriter_model: Option<String>,
        /// Retired bypass flag (fails loudly: Arm 3 now runs exclusively via Calcifer `/rewrite` + project-box runs).
        #[arg(long, hide = true)]
        rewriter_lane: Option<String>,
        /// Retired bypass flag (fails loudly: Arm 3 now runs exclusively via Calcifer `/rewrite` + project-box runs).
        #[arg(long, hide = true)]
        rewriter_url: Option<String>,
        /// Retired bypass flag (fails loudly: Arm 3 now runs exclusively via Calcifer `/rewrite` + project-box runs).
        #[arg(long, hide = true)]
        rewriter_api_key: Option<String>,
        /// Retired bypass flag (fails loudly: prompt rules live exclusively in Calcifer `crates/calcifer/src/rewrite.rs`).
        #[arg(long, hide = true)]
        profile_overrides: Option<PathBuf>,
        /// Target Cozy machine for VLM judging (defaults to `--machine` unless `--skip-judge`, `--vlm-url`, or `--vlm-socket` is set).
        #[arg(long)]
        vlm_machine: Option<String>,
        /// Built-in Cozy VLM entrypoint for judging (default `qwen3.6/ask` to avoid Qwen4 self-judging; prefer an independent non-Qwen judge via `--vlm-url`).
        #[arg(long, default_value = DEFAULT_COZY_VLM_TARGET)]
        vlm_target: String,
        /// VLM evaluation rubric preset (`viescore`, `unified-reward`, `hpsv3`).
        #[arg(long, default_value = "viescore")]
        vlm_preset: String,
        /// Maximum image side in pixels sent to VLM judge calls.
        #[arg(long, default_value_t = DEFAULT_VLM_MAX_SIDE)]
        vlm_max_side: usize,
        /// Prompts packed per batched VLM judge call (clamped `1..=16`).
        #[arg(long, default_value_t = DEFAULT_COZY_VLM_BATCH_SIZE)]
        vlm_batch_size: usize,
        /// Native `cozy-llama` IPC socket path for VLM judging.
        #[arg(long)]
        vlm_socket: Option<PathBuf>,
        /// Checkpoint snapshot path or TensorFS digest loaded onto `--vlm-socket`.
        #[arg(long, value_name = "PATH_OR_DIGEST")]
        vlm_snapshot: Option<PathBuf>,
        /// Optional TensorFS store directory used with `--vlm-snapshot`.
        #[arg(long, value_name = "PATH")]
        vlm_store: Option<PathBuf>,
        /// Optional checkpoint component name used with `--vlm-snapshot`.
        #[arg(long, value_name = "NAME")]
        vlm_component: Option<String>,
        /// Device spec passed to `cozy-llama` IPC (`cuda:0` or `cpu`).
        #[arg(long, default_value = "cuda:0")]
        vlm_devices: String,
        /// OpenAI-compatible HTTP base URL for VLM judging (e.g. Gemma-4 / Gemini / Claude / GPT proxy).
        #[arg(long)]
        vlm_url: Option<String>,
        /// Model name sent to `--vlm-url`.
        #[arg(long, default_value = "google/gemma-4-31b-it")]
        vlm_model: String,
        /// Optional API key for `--vlm-url` (falls back to `COZY_EVAL_VLM_API_KEY`).
        #[arg(long)]
        vlm_api_key: Option<String>,
        /// Path to native Strassen PickScore_v1 (CLIP-ViT-H/14) `.safetensors` weights (zero-VLM aesthetic preference reward).
        #[arg(long)]
        pickscore_model: Option<PathBuf>,
        /// Optional path to PickScore tokenizer (falls back to sibling tokenizer or `--clip-tokenizer`).
        #[arg(long)]
        pickscore_tokenizer: Option<PathBuf>,
        /// Path to native Strassen CLIP vision `.safetensors` weights (enables CLIP-T with text+tokenizer).
        #[arg(long)]
        clip_vision_model: Option<PathBuf>,
        /// Optional path to separate CLIP text `.safetensors` weights (omit if combined in `--clip-vision-model`).
        #[arg(long)]
        clip_text_model: Option<PathBuf>,
        /// Path to CLIP tokenizer (`tokenizer.json` file, or directory with `tokenizer.json` or `vocab.json` + `merges.txt`).
        #[arg(long)]
        clip_tokenizer: Option<PathBuf>,
        /// Path to native Strassen DINOv2 `.safetensors` weights (enables Track 3 `DINOv2-I` subject preservation; no FaceID).
        #[arg(long)]
        dinov2_weights: Option<PathBuf>,
        /// Score existing cached rendered media under `--results-dir` without invoking any renders or rewrites.
        #[arg(long)]
        score_only: bool,
        /// Skip automated VLM pointwise & pairwise judging (still renders all 3 arms & local metrics).
        #[arg(long)]
        skip_judge: bool,
        /// Skip blind pairwise head-to-head arena matches (keep pointwise VLM, GenEval, DPG, Absence, OCR).
        #[arg(long)]
        skip_pairwise: bool,
        /// Disable position-swap `(A,B)` + `(B,A)` de-biasing in pairwise matches (default is ON).
        #[arg(long)]
        no_swap: bool,
        /// Render anonymized shuffled A/B/C PNG contact strips under `<out-dir>/blind_sheets/`.
        #[arg(long)]
        blind_sheets: bool,
        /// Fail loudly if a ref/edit item's reference image file is missing on disk.
        #[arg(long)]
        strict_refs: bool,
        /// Number of evenly spaced keyframes sampled per video clip (1..=32).
        #[arg(long, default_value_t = DEFAULT_VIDEO_KEYFRAMES)]
        video_keyframes: usize,
        /// Re-run items even if valid cached outputs already exist.
        #[arg(long)]
        overwrite: bool,
        /// Validate models, corpus, PE flags, and rewrite profiles without running any GPU jobs.
        #[arg(long)]
        dry_run: bool,
        /// Protocol metadata: git SHA.
        #[arg(long, default_value = "unknown")]
        git_sha: String,
        /// Protocol metadata: GPU model.
        #[arg(long, default_value = "unknown")]
        gpu: String,
    },
}

fn main() -> ExitCode {
    match run_cli() {
        Ok(code) => code,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn load_suite_and_datasets_dir(
    manifest: Option<&Path>,
    suite_selector: Option<&str>,
    tracks_hint: Option<&[EvalTrack]>,
    datasets_dir: Option<&Path>,
    dataset: Option<&str>,
) -> Result<(BenchmarkSuite, PathBuf)> {
    if let Some(spec) = dataset {
        let (suite, dir, pulled) = resolve_hub_dataset(spec, manifest)?;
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
        return Ok((suite, dir));
    }
    match manifest {
        Some(path) => {
            let suite = BenchmarkSuite::load_from_path(path)?;
            let dir = datasets_dir.map(Path::to_path_buf).unwrap_or_else(|| {
                path.parent()
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| PathBuf::from("."))
            });
            Ok((suite, dir))
        }
        None => {
            let suite = match suite_selector.map(|s| s.trim().to_ascii_lowercase()) {
                Some(ref s) if s == "video" => default_video_benchmark_suite(),
                Some(ref s) if s == "all" || s == "full" => default_full_benchmark_suite(),
                Some(ref s) if s == "image" || s.is_empty() => default_benchmark_suite(),
                Some(other) => {
                    return Err(EvalError::Config(format!(
                        "unknown --suite `{other}` (expected: image, video, all)"
                    )));
                }
                None => match tracks_hint {
                    Some(ts) => {
                        let has_video = ts.contains(&EvalTrack::VideoGeneration);
                        let has_image = ts.iter().any(|t| *t != EvalTrack::VideoGeneration);
                        if has_video && has_image {
                            default_full_benchmark_suite()
                        } else if has_video {
                            default_video_benchmark_suite()
                        } else {
                            default_benchmark_suite()
                        }
                    }
                    None => default_benchmark_suite(),
                },
            };
            Ok((
                suite,
                datasets_dir
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| PathBuf::from(".")),
            ))
        }
    }
}

fn default_tracks_for_suite(suite_selector: Option<&str>) -> &'static str {
    match suite_selector.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("video") => "video",
        Some("all" | "full") => "t2i,ref,edit,video",
        _ => "t2i,ref,edit",
    }
}

fn default_strassen_engine() -> Arc<Engine> {
    #[cfg(feature = "cuda")]
    {
        let cfg = EngineConfig::new().with_device(0).with_vmm_streaming(false);
        match Engine::cuda(cfg) {
            Ok(engine) => return engine,
            Err(err) => {
                eprintln!(
                    "warning: failed to initialize CUDA Strassen engine on device 0 ({err}); falling back to CPU"
                );
            }
        }
    }
    Engine::cpu(SmArch::Sm89)
}

fn load_optional_face_id_scorer(
    yunet_model: Option<&Path>,
    arcface_model: Option<&Path>,
    face_id_dir: Option<&Path>,
    shared_engine: &mut Option<Arc<Engine>>,
) -> Result<Option<NativeFaceIdScorer>> {
    let (yunet_path, arcface_path) = match (yunet_model, arcface_model, face_id_dir) {
        (None, None, None) => return Ok(None),
        (Some(y), Some(a), _) => (y.to_path_buf(), a.to_path_buf()),
        (y_opt, a_opt, Some(dir)) => {
            let (disc_y, disc_a) = discover_face_id_weights(dir)?;
            (
                y_opt.map(Path::to_path_buf).unwrap_or(disc_y),
                a_opt.map(Path::to_path_buf).unwrap_or(disc_a),
            )
        }
        (Some(_), None, None) => {
            return Err(EvalError::Config(
                "--yunet-model requires --arcface-model (or --face-id-dir)".into(),
            ));
        }
        (None, Some(_), None) => {
            return Err(EvalError::Config(
                "--arcface-model requires --yunet-model (or --face-id-dir)".into(),
            ));
        }
    };
    let engine = shared_engine
        .get_or_insert_with(default_strassen_engine)
        .clone();
    let scorer = NativeFaceIdScorer::from_safetensors_files(&yunet_path, &arcface_path, engine)?;
    Ok(Some(scorer))
}

fn load_optional_clip_scorer(
    clip_vision_model: Option<&Path>,
    clip_text_model: Option<&Path>,
    clip_tokenizer: Option<&Path>,
    shared_engine: &mut Option<Arc<Engine>>,
) -> Result<Option<NativeClipScorer>> {
    match (clip_vision_model, clip_text_model, clip_tokenizer) {
        (None, None, None) => Ok(None),
        (None, Some(_), _) | (None, _, Some(_)) => Err(EvalError::Config(
            "--clip-text-model and --clip-tokenizer require --clip-vision-model".into(),
        )),
        (Some(vision_path), text_opt, tok_opt) => {
            let engine = shared_engine
                .get_or_insert_with(default_strassen_engine)
                .clone();
            let scorer = NativeClipScorer::from_safetensors_files(
                vision_path,
                text_opt,
                tok_opt,
                engine,
            )?;
            Ok(Some(scorer))
        }
    }
}

fn load_optional_pickscore_scorer(
    pickscore_model: Option<&Path>,
    pickscore_tokenizer: Option<&Path>,
    fallback_clip_tokenizer: Option<&Path>,
    shared_engine: &mut Option<Arc<Engine>>,
) -> Result<Option<NativeClipScorer>> {
    let Some(model_path) = pickscore_model else {
        if pickscore_tokenizer.is_some() {
            return Err(EvalError::Config(
                "--pickscore-tokenizer requires --pickscore-model".into(),
            ));
        }
        return Ok(None);
    };
    let tok_path = if let Some(tp) = pickscore_tokenizer {
        tp.to_path_buf()
    } else if let Some(parent) = model_path.parent()
        && (parent.join("tokenizer.json").is_file()
            || (parent.join("vocab.json").is_file() && parent.join("merges.txt").is_file()))
    {
        parent.to_path_buf()
    } else if let Some(fallback) = fallback_clip_tokenizer {
        fallback.to_path_buf()
    } else {
        return Err(EvalError::Config(
            "--pickscore-model requires --pickscore-tokenizer (or a sibling tokenizer.json / vocab.json+merges.txt)".into(),
        ));
    };
    let engine = shared_engine
        .get_or_insert_with(default_strassen_engine)
        .clone();
    let scorer = NativeClipScorer::from_pickscore_files(model_path, &tok_path, engine)?;
    Ok(Some(scorer))
}

fn load_optional_dinov2_scorer(
    dinov2_weights: Option<&Path>,
    shared_engine: &mut Option<Arc<Engine>>,
) -> Result<Option<NativeDinov2Scorer>> {
    let Some(weights_path) = dinov2_weights else {
        return Ok(None);
    };
    let engine = shared_engine
        .get_or_insert_with(default_strassen_engine)
        .clone();
    let scorer = NativeDinov2Scorer::from_safetensors_file(weights_path, engine)?;
    Ok(Some(scorer))
}

fn is_supported_image_path(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    if name.starts_with('.') || name.ends_with(".filmstrip.png") {
        return false;
    }
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "png" | "jpg" | "jpeg" | "webp" | "bmp" | "tif" | "tiff"
    )
}

fn collect_sorted_image_paths(dir: &Path) -> Result<Vec<PathBuf>> {
    if !dir.is_dir() {
        return Err(EvalError::Config(format!(
            "image directory `{}` does not exist or is not a directory",
            dir.display()
        )));
    }
    let mut stack = vec![dir.to_path_buf()];
    let mut images = Vec::new();
    while let Some(cur) = stack.pop() {
        let mut entries: Vec<PathBuf> = fs::read_dir(&cur)?
            .filter_map(|e| e.ok().map(|de| de.path()))
            .collect();
        entries.sort();
        for p in entries {
            let Ok(meta) = fs::symlink_metadata(&p) else {
                continue;
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            if meta.is_dir() {
                let is_hidden = p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with('.'));
                if !is_hidden {
                    stack.push(p);
                }
            } else if meta.is_file() && is_supported_image_path(&p) {
                images.push(p);
            }
        }
    }
    images.sort();
    Ok(images)
}

#[allow(clippy::too_many_arguments)]
fn build_optional_vlm_backend(
    vlm_machine: Option<String>,
    vlm_target: String,
    vlm_batch_size: usize,
    cozy_bin: PathBuf,
    project_dir: Option<PathBuf>,
    vlm_socket: Option<PathBuf>,
    vlm_snapshot: Option<PathBuf>,
    vlm_store: Option<PathBuf>,
    vlm_component: Option<String>,
    vlm_devices: String,
    vlm_url: Option<String>,
    vlm_model: String,
    vlm_api_key: Option<String>,
) -> Result<Option<CozyLlamaJudge>> {
    let vlm_backend_count = usize::from(vlm_machine.is_some())
        + usize::from(vlm_socket.is_some())
        + usize::from(vlm_url.is_some());
    if vlm_backend_count > 1 {
        return Err(EvalError::Config(
            "specify at most one of --vlm-machine, --vlm-socket, or --vlm-url".into(),
        ));
    }
    if vlm_socket.is_none()
        && (vlm_snapshot.is_some() || vlm_store.is_some() || vlm_component.is_some())
    {
        return Err(EvalError::Config(
            "--vlm-snapshot, --vlm-store, and --vlm-component require --vlm-socket".into(),
        ));
    }
    if vlm_snapshot.is_none() && (vlm_store.is_some() || vlm_component.is_some()) {
        return Err(EvalError::Config(
            "--vlm-store and --vlm-component require --vlm-snapshot".into(),
        ));
    }
    if let Some(ref snap) = vlm_snapshot
        && snap.as_os_str().to_string_lossy().trim().is_empty()
    {
        return Err(EvalError::Config(
            "--vlm-snapshot must not be empty".into(),
        ));
    }

    let clamped_vlm_batch = vlm_batch_size.clamp(1, MAX_COZY_RUN_BATCH_SIZE);
    if let Some(vlm_mach) = vlm_machine {
        validate_vlm_machine(&vlm_mach)?;
        validate_vlm_target(&vlm_target)?;
        let proj_dir =
            project_dir.unwrap_or_else(|| std::env::temp_dir().join("cozy_eval_vlm_proj"));
        Ok(Some(
            CozyLlamaJudge::from_cozy_run(cozy_bin, vlm_mach, vlm_target, proj_dir)
                .with_batch_size(clamped_vlm_batch),
        ))
    } else if let Some(sock) = vlm_socket {
        Ok(Some(
            CozyLlamaJudge::from_ipc(sock, vlm_devices).with_ipc_model(
                vlm_snapshot,
                vlm_store,
                vlm_component,
            ),
        ))
    } else if let Some(url) = vlm_url {
        let key = vlm_api_key.or_else(|| std::env::var("COZY_EVAL_VLM_API_KEY").ok());
        Ok(Some(CozyLlamaJudge::from_openai_http(url, vlm_model, key)))
    } else {
        Ok(None)
    }
}

enum PendingVlmMedia {
    Image(RgbImage),
    VideoFrames(Vec<RgbImage>),
    VideoFile(PathBuf),
}

struct PendingVlmJob<'a> {
    row_idx: usize,
    item: &'a EvalItem,
    media: PendingVlmMedia,
    reference: Option<RgbImage>,
}

fn flush_vlm_batch(
    judge: &VieScoreJudge<CozyLlamaJudge>,
    pending: &mut Vec<PendingVlmJob<'_>>,
    rows: &mut [ItemEvalScore],
    thresholds: &GateThresholds,
) -> Result<()> {
    if pending.is_empty() {
        return Ok(());
    }
    let batch_items: Vec<VlmBatchItem<'_>> = pending
        .iter()
        .map(|job| VlmBatchItem {
            item: job.item,
            media: match &job.media {
                PendingVlmMedia::Image(img) => VlmBatchMedia::Image(img),
                PendingVlmMedia::VideoFrames(frames) => VlmBatchMedia::VideoFrames(frames),
                PendingVlmMedia::VideoFile(path) => VlmBatchMedia::VideoFile(path),
            },
            reference: job.reference.as_ref(),
        })
        .collect();
    let outcomes = judge.judge_batch_results_with_components(&batch_items)?;
    for (job, outcome) in pending.drain(..).zip(outcomes) {
        match outcome {
            Ok((score, components)) => {
                rows[job.row_idx].vlm = Some(score);
                rows[job.row_idx].extra_metrics.extend(components);
                rows[job.row_idx].compute_failure_flags(thresholds);
            }
            Err(err) => {
                let row = &rows[job.row_idx];
                eprintln!(
                    "warning: skipping VLM score for `{}/{}/{}`: {err}",
                    row.model, row.track, row.item_id
                );
            }
        }
    }
    Ok(())
}

fn parse_tracks(csv: &str) -> Result<Vec<EvalTrack>> {
    let mut out = Vec::new();
    for part in csv.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let track: EvalTrack = part.parse()?;
        if !out.contains(&track) {
            out.push(track);
        }
    }
    if out.is_empty() {
        return Err(EvalError::Config("at least one track must be specified".into()));
    }
    Ok(out)
}

fn parse_csv_list(csv: &str) -> Vec<String> {
    csv.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
}

fn parse_model_overrides(raw: &[String]) -> Result<BTreeMap<String, String>> {
    let mut map = BTreeMap::new();
    for entry in raw {
        let Some((k, v)) = entry.split_once('=') else {
            return Err(EvalError::Config(format!(
                "invalid --model-override `{entry}` (expected `slot=ref`)"
            )));
        };
        map.insert(k.trim().to_owned(), v.trim().to_owned());
    }
    Ok(map)
}

fn discover_models(results_dir: &Path) -> Vec<String> {
    let Ok(entries) = fs::read_dir(results_dir) else {
        return Vec::new();
    };
    let mut names: Vec<String> = entries
        .flatten()
        .filter(|e| e.path().is_dir())
        .filter_map(|e| e.file_name().into_string().ok())
        .collect();
    names.sort();
    names
}

fn run_cli() -> Result<ExitCode> {
    run_cli_with(Cli::parse())
}

fn create_unique_temp_project_dir(shard: Option<&str>) -> Result<tempfile::TempDir> {
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let shard_tag = shard
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| format!("_s{}", s.replace('/', "of")))
        .unwrap_or_default();
    let prefix = format!("cozy_eval_pe_{ts}_p{}{shard_tag}_", std::process::id());
    tempfile::Builder::new()
        .prefix(&prefix)
        .tempdir()
        .map_err(EvalError::Io)
}

fn run_cli_with(cli: Cli) -> Result<ExitCode> {

    match cli.command {
        Commands::ListModels {
            all,
            modality,
            json,
        } => {
            let modality_filter = match modality.as_deref().map(str::trim) {
                None | Some("") => None,
                Some(m) if m.eq_ignore_ascii_case("image") => Some(ModelModality::Image),
                Some(m) if m.eq_ignore_ascii_case("video") => Some(ModelModality::Video),
                Some(other) => {
                    return Err(EvalError::Config(format!(
                        "unknown --modality `{other}` (expected: image, video)"
                    )));
                }
            };
            let catalog: Vec<_> = default_model_catalog()
                .into_iter()
                .filter(|m| all || m.primary)
                .filter(|m| modality_filter.is_none_or(|f| m.modality == f))
                .collect();
            if json {
                println!("{}", serde_json::to_string_pretty(&catalog)?);
            } else {
                println!(
                    "{:<20} {:<8} {:<30} {:<12} Notes",
                    "Model", "Modality", "Target", "PromptField"
                );
                println!("{}", "-".repeat(102));
                for m in &catalog {
                    let pf = if m.prompt_field.is_empty() {
                        "—"
                    } else {
                        m.prompt_field.as_str()
                    };
                    println!(
                        "{:<20} {:<8} {:<30} {:<12} {}",
                        m.name, m.modality, m.target, pf, m.notes
                    );
                }
            }
            Ok(ExitCode::SUCCESS)
        }

        Commands::Run {
            manifest,
            suite: suite_selector,
            models,
            tracks,
            items,
            machine,
            lane,
            seed,
            megapixels,
            timeout,
            project_dir,
            datasets_dir,
            dataset,
            results_dir,
            cozy_bin,
            model_overrides,
            lora_overrides,
            label,
            step,
            overwrite,
            dry_run,
        } => {
            let tracks_csv = tracks
                .as_deref()
                .unwrap_or_else(|| default_tracks_for_suite(suite_selector.as_deref()));
            let parsed_tracks = parse_tracks(tracks_csv)?;
            let (suite, ds_dir) = load_suite_and_datasets_dir(
                manifest.as_deref(),
                suite_selector.as_deref(),
                Some(&parsed_tracks),
                datasets_dir.as_deref(),
                dataset.as_deref(),
            )?;
            let catalog = suite.model_catalog();
            let mut selected_models = resolve_models(&models, &catalog)?;
            if models.trim().eq_ignore_ascii_case("all") {
                let wanted_modalities: BTreeSet<ModelModality> =
                    parsed_tracks.iter().map(|t| t.modality()).collect();
                selected_models.retain(|m| wanted_modalities.contains(&m.modality));
            }
            if label.is_some() && selected_models.len() > 1 {
                return Err(EvalError::Config(
                    "--label can only be used when running a single model (otherwise outputs would collide)".into(),
                ));
            }
            let item_ids = items.as_deref().map(parse_csv_list);
            let filtered = suite.filter_items(Some(&parsed_tracks), item_ids.as_deref());
            if filtered.is_empty() {
                return Err(EvalError::Config("no benchmark items matched filters".into()));
            }
            let extra_overrides = parse_model_overrides(&model_overrides)?;
            let targets: Vec<CheckpointTarget> = selected_models
                .into_iter()
                .map(|m| CheckpointTarget {
                    label: label.clone().unwrap_or_else(|| m.name.clone()),
                    step,
                    model: m,
                })
                .collect();

            let cfg = RunnerConfig {
                cozy_bin,
                project_dir: project_dir
                    .unwrap_or_else(|| std::env::temp_dir().join("cozy_eval_proj")),
                datasets_dir: ds_dir,
                results_dir: results_dir.clone(),
                machine,
                lane,
                seed,
                megapixels_override: megapixels,
                timeout_secs: timeout,
                overwrite,
                dry_run,
                extra_model_overrides: extra_overrides,
                extra_lora_overrides: lora_overrides,
            };

            let log = run_suite(&targets, &filtered, &cfg)?;
            if dry_run {
                println!(
                    "Dry-run verified {} jobs across {} target(s) and {} item(s).",
                    log.total,
                    log.models.len(),
                    filtered.len()
                );
                for rec in log.records.iter().take(6) {
                    println!("  {} | {}/{} -> {}", rec.model, rec.track, rec.item_id, rec.cmd.join(" "));
                }
            } else {
                println!(
                    "Run complete: total={} ok={} skipped={} failed={} (log: {})",
                    log.total,
                    log.ok,
                    log.skipped_existing,
                    log.failed,
                    results_dir.join("run_log.json").display()
                );
            }
            Ok(ExitCode::SUCCESS)
        }

        Commands::Score {
            manifest,
            suite: suite_selector,
            datasets_dir,
            dataset,
            results_dir,
            out_dir,
            eval_lane,
            models,
            tracks,
            vlm_machine,
            vlm_target,
            vlm_preset,
            vlm_batch_size,
            cozy_bin,
            project_dir,
            vlm_socket,
            vlm_snapshot,
            vlm_store,
            vlm_component,
            vlm_devices,
            vlm_url,
            vlm_model,
            vlm_api_key,
            clip_vision_model,
            clip_text_model,
            clip_tokenizer,
            pickscore_model,
            pickscore_tokenizer,
            dinov2_weights,
            protocol: protocol_csv,
            yunet_model,
            arcface_model,
            face_id_dir,
            video_keyframes,
            null_control,
            no_sheets,
            git_sha,
            machine,
            gpu,
            seed,
        } => {
            let parsed_vlm_preset: VlmRubricPreset = vlm_preset.parse()?;
            let active_protocols: Vec<EvalProtocolMode> = match protocol_csv.as_deref() {
                Some(csv) => parse_protocol_modes(csv)?,
                None => Vec::new(),
            };
            let vlm_backend = build_optional_vlm_backend(
                vlm_machine,
                vlm_target,
                vlm_batch_size,
                cozy_bin,
                project_dir,
                vlm_socket,
                vlm_snapshot,
                vlm_store,
                vlm_component,
                vlm_devices,
                vlm_url,
                vlm_model,
                vlm_api_key,
            )?;
            let clamped_vlm_batch = vlm_batch_size.clamp(1, MAX_COZY_RUN_BATCH_SIZE);
            let vlm_judge =
                vlm_backend.map(|b| VieScoreJudge::new(b).with_preset(parsed_vlm_preset));
            let tracks_csv = tracks
                .as_deref()
                .unwrap_or_else(|| default_tracks_for_suite(suite_selector.as_deref()));
            let parsed_tracks = parse_tracks(tracks_csv)?;
            let (suite, ds_dir) = load_suite_and_datasets_dir(
                manifest.as_deref(),
                suite_selector.as_deref(),
                Some(&parsed_tracks),
                datasets_dir.as_deref(),
                dataset.as_deref(),
            )?;
            let lane: EvalLane = eval_lane.parse()?;
            let filtered = suite.filter_items(Some(&parsed_tracks), None);
            let selected_models = match models {
                Some(csv) => parse_csv_list(&csv),
                None => discover_models(&results_dir),
            };
            if selected_models.is_empty() {
                return Err(EvalError::Config(format!(
                    "no model result directories found in {}",
                    results_dir.display()
                )));
            }
            for model in &selected_models {
                validate_target_label(model)?;
            }
            let catalog_by_name: BTreeMap<String, ModelSpec> = suite
                .model_catalog()
                .into_iter()
                .map(|spec| (spec.name.clone(), spec))
                .collect();

            let vlm_flush_chunk = if vlm_judge
                .as_ref()
                .is_some_and(|j| j.supports_native_video())
            {
                clamped_vlm_batch
            } else {
                1
            };

            let mut strassen_engine = None;
            let face_scorer = load_optional_face_id_scorer(
                yunet_model.as_deref(),
                arcface_model.as_deref(),
                face_id_dir.as_deref(),
                &mut strassen_engine,
            )?;
            let clip_scorer = load_optional_clip_scorer(
                clip_vision_model.as_deref(),
                clip_text_model.as_deref(),
                clip_tokenizer.as_deref(),
                &mut strassen_engine,
            )?;
            let pickscore_scorer = load_optional_pickscore_scorer(
                pickscore_model.as_deref(),
                pickscore_tokenizer.as_deref(),
                clip_tokenizer.as_deref(),
                &mut strassen_engine,
            )?;
            let dinov2_scorer =
                load_optional_dinov2_scorer(dinov2_weights.as_deref(), &mut strassen_engine)?;

            let null_ctrl_report: Option<NullControlReport> = match null_control {
                Some(ref p) => {
                    let raw = fs::read_to_string(p)?;
                    Some(serde_json::from_str(&raw)?)
                }
                None => None,
            };

            let registry = MetricRegistry::with_builtin_cpu_metrics();
            let cp_cfg = CopyPasteConfig::default();
            let video_cfg = VideoEvalConfig {
                keyframe_count: video_keyframes.clamp(1, 32),
                ..VideoEvalConfig::default()
            };
            let thresholds = GateThresholds::default();
            let hist_scorer = ColorHistogramScorer::default();
            let mut warned_missing_ffmpeg = false;

            let mut rows = Vec::new();
            let mut decoded_outputs_by_model: BTreeMap<String, Vec<RgbImage>> = BTreeMap::new();
            let mut pending_vlm: Vec<PendingVlmJob<'_>> = Vec::new();

            for model in &selected_models {
                let mut current_track: Option<EvalTrack> = None;
                for &item in &filtered {
                    if current_track.is_some_and(|t| t != item.track)
                        && let Some(ref judge) = vlm_judge
                    {
                        flush_vlm_batch(judge, &mut pending_vlm, &mut rows, &thresholds)?;
                    }
                    current_track = Some(item.track);

                    let item_dir = results_dir.join(model).join(item.track.as_str());
                    let is_video_track = item.track == EvalTrack::VideoGeneration;
                    let out_png = item_dir.join(format!("{}.png", item.id));
                    let out_mp4 = item_dir.join(format!("{}.mp4", item.id));
                    let meta_json = item_dir.join(format!("{}.meta.json", item.id));
                    let run_meta: Option<RunRecord> = fs::read_to_string(&meta_json)
                        .ok()
                        .and_then(|s| serde_json::from_str(&s).ok());
                    let ref_path = item.reference_path().map(|rel| ds_dir.join(rel));

                    let media_present = if is_video_track {
                        is_valid_video_file(&out_mp4)
                    } else {
                        out_png.is_file()
                    };

                    if !media_present
                        && catalog_by_name
                            .get(model)
                            .is_some_and(|spec| !spec.supports_item(item))
                    {
                        continue;
                    }

                    let mut row = ItemEvalScore {
                        model: model.clone(),
                        track: item.track,
                        item_id: item.id.clone(),
                        category: item.category.clone(),
                        is_human: item.is_human,
                        expect_scene_change: item.expect_scene_change,
                        status: if media_present {
                            "ok".to_owned()
                        } else {
                            run_meta
                                .as_ref()
                                .map(|m| format!("{:?}", m.status).to_ascii_lowercase())
                                .unwrap_or_else(|| "missing".to_owned())
                        },
                        elapsed_s: run_meta.and_then(|m| m.elapsed_s),
                        output_image: (!is_video_track && out_png.is_file())
                            .then(|| out_png.to_string_lossy().into_owned()),
                        output_video: (is_video_track && media_present)
                            .then(|| out_mp4.to_string_lossy().into_owned()),
                        input_image: ref_path
                            .as_ref()
                            .map(|p| p.to_string_lossy().into_owned()),
                        signal: None,
                        video: None,
                        copy_paste: None,
                        face_id: None,
                        vlm: None,
                        subject_sim: None,
                        image_text_sim: None,
                        clip_i_sim: None,
                        clip_t_sim: None,
                        pick_score: None,
                        dinov2_i: None,
                        dinov2_subject_consistency: None,
                        dpg: None,
                        ocr: None,
                        geneval: None,
                        extra_metrics: BTreeMap::new(),
                        failure_flags: Vec::new(),
                    };

                    let mut vlm_media_for_row: Option<(PendingVlmMedia, Option<RgbImage>)> = None;

                    if row.status == "ok" {
                        let ref_img = match ref_path.as_deref() {
                            Some(rp) if rp.is_file() => {
                                let (rw, rh, rdata) = decode_image_file_rgb(rp)?;
                                Some(RgbImage::new(rw as usize, rh as usize, rdata)?)
                            }
                            _ => None,
                        };

                        if is_video_track {
                            match evaluate_video_file(&out_mp4, &video_cfg) {
                                Ok(Some((mut vmetrics, keyframes))) => {
                                    if let Some(first) = keyframes.first() {
                                        row.signal = Some(compute_image_signal_stats(first)?);
                                    }
                                    if let Some(ref scorer) = face_scorer {
                                        vmetrics.face_id_consistency =
                                            compute_video_face_id_consistency(
                                                &keyframes,
                                                ref_img.as_ref(),
                                                scorer,
                                            );
                                        if let (Some(r_img), Some(first)) =
                                            (ref_img.as_ref(), keyframes.first())
                                        {
                                            row.face_id = Some(scorer.score_pair(r_img, first));
                                        }
                                    }
                                    if let (Some(r_img), Some(first)) =
                                        (ref_img.as_ref(), keyframes.first())
                                    {
                                        row.subject_sim =
                                            Some(hist_scorer.score_subject_pair(r_img, first)?);
                                        if let Some(ref clip) = clip_scorer {
                                            row.clip_i_sim =
                                                Some(clip.clip_image_similarity(r_img, first)?);
                                        }
                                        if let Some(ref dinov2) = dinov2_scorer {
                                            row.dinov2_i = Some(dinov2.dinov2_i(r_img, first)?);
                                        }
                                    }
                                    if let Some(ref dinov2) = dinov2_scorer
                                        && !keyframes.is_empty()
                                    {
                                        let cons = dinov2.dinov2_video_consistency(&keyframes)?;
                                        vmetrics.dinov2_subject_consistency = Some(cons);
                                        row.dinov2_subject_consistency = Some(cons);
                                    }
                                    if let Some(ref clip) = clip_scorer
                                        && clip.has_text_encoder()
                                        && let Some(mid) = keyframes.get(keyframes.len() / 2)
                                    {
                                        let sim = clip.clip_text_similarity(
                                            item.effective_prompt_plain(),
                                            mid,
                                        )?;
                                        row.clip_t_sim = Some(sim);
                                        row.image_text_sim = Some(sim);
                                    }
                                    if let Some(ref ps) = pickscore_scorer
                                        && let Some(mid) = keyframes.get(keyframes.len() / 2)
                                    {
                                        row.pick_score = Some(ps.pick_score(
                                            item.effective_prompt_plain(),
                                            mid,
                                        )?);
                                    }
                                    // Cache horizontal filmstrip PNG for contact sheets & auditability.
                                    let strip_path = item_dir.join(format!("{}.filmstrip.png", item.id));
                                    let _ = save_filmstrip_png(&keyframes, 192, 0, 4, &strip_path);

                                    if let Some(ref judge) = vlm_judge {
                                        if judge.supports_native_video() {
                                            vlm_media_for_row = Some((
                                                PendingVlmMedia::VideoFile(out_mp4.clone()),
                                                ref_img,
                                            ));
                                        } else {
                                            vlm_media_for_row = Some((
                                                PendingVlmMedia::VideoFrames(keyframes),
                                                ref_img,
                                            ));
                                        }
                                    }
                                    row.video = Some(vmetrics);
                                }
                                Ok(None) => {
                                    if !warned_missing_ffmpeg {
                                        eprintln!(
                                            "warning: ffmpeg/ffprobe not found on PATH; skipping video frame/audio metric decoding"
                                        );
                                        warned_missing_ffmpeg = true;
                                    }
                                    if let Some(ref judge) = vlm_judge
                                        && judge.supports_native_video()
                                    {
                                        vlm_media_for_row = Some((
                                            PendingVlmMedia::VideoFile(out_mp4.clone()),
                                            ref_img,
                                        ));
                                    }
                                }
                                Err(_) => {
                                    row.status = "decode_error".to_owned();
                                }
                            }
                        } else {
                            match decode_image_file_rgb(&out_png) {
                                Ok((ow, oh, odata)) => {
                                    let out_img = RgbImage::new(ow as usize, oh as usize, odata)?;
                                    row.signal = Some(compute_image_signal_stats(&out_img)?);

                                    if let Some(ref r_img) = ref_img {
                                        row.copy_paste = Some(compute_copy_paste_report(
                                            r_img,
                                            &out_img,
                                            item.track,
                                            item.expect_scene_change,
                                            &cp_cfg,
                                        )?);
                                        row.subject_sim =
                                            Some(hist_scorer.score_subject_pair(r_img, &out_img)?);
                                        if let Some(ref scorer) = face_scorer {
                                            row.face_id = Some(scorer.score_pair(r_img, &out_img));
                                        }
                                        if let Some(ref clip) = clip_scorer {
                                            row.clip_i_sim =
                                                Some(clip.clip_image_similarity(r_img, &out_img)?);
                                        }
                                        if let Some(ref dinov2) = dinov2_scorer {
                                            row.dinov2_i =
                                                Some(dinov2.dinov2_i(r_img, &out_img)?);
                                        }
                                    }
                                    if let Some(ref clip) = clip_scorer
                                        && clip.has_text_encoder()
                                    {
                                        let sim = clip.clip_text_similarity(
                                            item.effective_prompt_plain(),
                                            &out_img,
                                        )?;
                                        row.clip_t_sim = Some(sim);
                                        row.image_text_sim = Some(sim);
                                    }
                                    if let Some(ref ps) = pickscore_scorer {
                                        row.pick_score = Some(ps.pick_score(
                                            item.effective_prompt_plain(),
                                            &out_img,
                                        )?);
                                    }

                                    if let Some(ref judge) = vlm_judge {
                                        if active_protocols.contains(&EvalProtocolMode::Dpg) {
                                            match grade_dpg_item(
                                                judge.backend(),
                                                item,
                                                &out_img,
                                                judge.max_side(),
                                            ) {
                                                Ok(res) => row.dpg = res,
                                                Err(err) => eprintln!(
                                                    "warning: DPG-Bench grading failed for `{}/{}`: {err}",
                                                    model, item.id
                                                ),
                                            }
                                        }
                                        let run_ocr = active_protocols
                                            .contains(&EvalProtocolMode::Ocr)
                                            || !item.expected_text.is_empty();
                                        if run_ocr {
                                            match grade_ocr_item(
                                                judge.backend(),
                                                item,
                                                &out_img,
                                                active_protocols.contains(&EvalProtocolMode::Ocr),
                                                judge.max_side(),
                                            ) {
                                                Ok(res) => row.ocr = res,
                                                Err(err) => eprintln!(
                                                    "warning: OCR grading failed for `{}/{}`: {err}",
                                                    model, item.id
                                                ),
                                            }
                                        }
                                        if active_protocols.contains(&EvalProtocolMode::GenEval) {
                                            match grade_geneval_item(
                                                judge.backend(),
                                                item,
                                                &out_img,
                                                judge.max_side(),
                                            ) {
                                                Ok(res) => row.geneval = res,
                                                Err(err) => eprintln!(
                                                    "warning: GenEval grading failed for `{}/{}`: {err}",
                                                    model, item.id
                                                ),
                                            }
                                        }
                                    }

                                    if vlm_judge.is_some() {
                                        vlm_media_for_row = Some((
                                            PendingVlmMedia::Image(out_img.clone()),
                                            ref_img,
                                        ));
                                    }

                                    decoded_outputs_by_model
                                        .entry(model.clone())
                                        .or_default()
                                        .push(out_img);
                                }
                                Err(_) => {
                                    row.status = "decode_error".to_owned();
                                }
                            }
                        }
                    }

                    row.compute_failure_flags(&thresholds);
                    let row_idx = rows.len();
                    rows.push(row);

                    if let (Some(judge), Some((media, reference))) =
                        (vlm_judge.as_ref(), vlm_media_for_row)
                    {
                        pending_vlm.push(PendingVlmJob {
                            row_idx,
                            item,
                            media,
                            reference,
                        });
                        if pending_vlm.len() >= vlm_flush_chunk {
                            flush_vlm_batch(judge, &mut pending_vlm, &mut rows, &thresholds)?;
                        }
                    }
                }
                if let Some(ref judge) = vlm_judge {
                    flush_vlm_batch(judge, &mut pending_vlm, &mut rows, &thresholds)?;
                }
            }

            let mut diversity_by_model = BTreeMap::new();
            for (model, imgs) in &decoded_outputs_by_model {
                if imgs.len() >= 2 {
                    let refs: Vec<&RgbImage> = imgs.iter().collect();
                    diversity_by_model.insert(model.clone(), compute_set_diversity(&refs)?);
                }
            }

            let changes = match lane {
                EvalLane::PairedParity => vec![ChangeKind::PostLatent],
                EvalLane::QualityBenchmark => vec![ChangeKind::NewWeights],
                EvalLane::TrainingTrajectory => vec![ChangeKind::LoraOrFinetune],
            };
            let mut protocol = EvalProtocol::new(&suite.suite_name, lane, changes, seed);
            protocol.git_sha = git_sha;
            protocol.machine = machine;
            protocol.gpu_model = gpu;
            protocol.vlm_judge = vlm_judge
                .as_ref()
                .map(|j| j.backend_name().to_owned())
                .unwrap_or_else(|| "disabled".to_owned());
            if vlm_judge.is_some() {
                protocol.vlm_preset = parsed_vlm_preset.as_str().to_owned();
            }
            protocol.face_id_backend = if face_scorer.is_some() {
                "native-strassen-yunet-arcface".to_owned()
            } else {
                "disabled".to_owned()
            };
            protocol.clip_backend = clip_scorer
                .as_ref()
                .map(|c| c.backend_label().to_owned())
                .unwrap_or_else(|| "disabled".to_owned());
            if let Some(ref ps) = pickscore_scorer {
                protocol.pickscore_backend = ps.backend_label().to_owned();
            }
            if let Some(ref dinov2) = dinov2_scorer {
                protocol.dinov2_backend = dinov2.backend_label().to_owned();
            }
            protocol.metric_impls = registry.impl_versions();

            let aggregates = aggregate_report(&rows, &selected_models, &diversity_by_model);
            let gate = evaluate_gate(&protocol, &aggregates, &thresholds, null_ctrl_report.as_ref())?;
            let protocol_reports =
                compute_protocol_reports(&active_protocols, &rows, &selected_models);
            let report = EvalReport::build(
                protocol,
                selected_models.clone(),
                parsed_tracks,
                aggregates,
                gate,
                rows,
            )?
            .with_protocols(protocol_reports);

            fs::create_dir_all(&out_dir)?;
            let scores_path = out_dir.join("scores.json");
            let scorecard_path = out_dir.join("scorecard.md");
            save_json_report(&report, &scores_path)?;
            fs::write(&scorecard_path, render_markdown_scorecard(&report))?;

            let mut sheet_count = 0usize;
            if !no_sheets {
                let sheets = generate_all_contact_sheets(
                    &suite.items,
                    &selected_models,
                    &ds_dir,
                    &results_dir,
                    &report.items,
                    &out_dir.join("contact_sheets"),
                    &ContactSheetConfig::default(),
                )?;
                sheet_count = sheets.len();
            }

            println!(
                "Scored {} model(s) ({} items) | verdict={:?} | wrote {}, {} (+{} contact sheets)",
                report.models.len(),
                report.items.len(),
                report.gate.verdict,
                scores_path.display(),
                scorecard_path.display(),
                sheet_count
            );
            Ok(ExitCode::SUCCESS)
        }

        Commands::Sheet {
            manifest,
            suite: suite_selector,
            datasets_dir,
            dataset,
            results_dir,
            scores,
            out_dir,
            models,
        } => {
            let (suite, ds_dir) = load_suite_and_datasets_dir(
                manifest.as_deref(),
                suite_selector.as_deref(),
                None,
                datasets_dir.as_deref(),
                dataset.as_deref(),
            )?;
            let eval_rows = match scores {
                Some(ref p) if p.is_file() => {
                    let loaded = load_json_report(p)?.items;
                    for r in &loaded {
                        validate_target_label(&r.model)?;
                        validate_target_label(&r.item_id)?;
                    }
                    loaded
                }
                _ => Vec::new(),
            };
            let selected_models = match models {
                Some(csv) => parse_csv_list(&csv),
                None => {
                    let from_scores: BTreeSet<String> =
                        eval_rows.iter().map(|r| r.model.clone()).collect();
                    if !from_scores.is_empty() {
                        from_scores.into_iter().collect()
                    } else {
                        discover_models(&results_dir)
                    }
                }
            };
            for model in &selected_models {
                validate_target_label(model)?;
            }
            let written = generate_all_contact_sheets(
                &suite.items,
                &selected_models,
                &ds_dir,
                &results_dir,
                &eval_rows,
                &out_dir,
                &ContactSheetConfig::default(),
            )?;
            println!(
                "Generated {} contact sheet PNG(s) in {}",
                written.len(),
                out_dir.display()
            );
            Ok(ExitCode::SUCCESS)
        }

        Commands::Compare {
            baseline,
            candidate,
            out_md,
            out_json,
            max_drop,
            allow_protocol_mismatch,
            fail_on_regression,
        } => {
            let base = load_json_report(&baseline)?;
            let cand = load_json_report(&candidate)?;
            let cfg = ComparisonConfig {
                max_vlm_overall_drop: max_drop,
                strict_protocol_match: !allow_protocol_mismatch,
                ..ComparisonConfig::default()
            };
            let cmp = compare_reports(&base, &cand, &cfg)?;
            let md = render_comparison_markdown(&cmp);
            if let Some(p) = out_md {
                if let Some(parent) = p.parent()
                    && !parent.as_os_str().is_empty()
                {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&p, &md)?;
            }
            if let Some(p) = out_json {
                if let Some(parent) = p.parent()
                    && !parent.as_os_str().is_empty()
                {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&p, serde_json::to_string_pretty(&cmp)? + "\n")?;
            }
            print!("{md}");
            if fail_on_regression && cmp.verdict == Verdict::Fail {
                Ok(ExitCode::FAILURE)
            } else {
                Ok(ExitCode::SUCCESS)
            }
        }

        Commands::NullControl {
            arm_a,
            arm_b,
            max_vlm_noise,
            max_face_noise,
            out_md,
            out_json,
        } => {
            let rep_a = load_json_report(&arm_a)?;
            let rep_b = load_json_report(&arm_b)?;
            if rep_a.protocol.suite_name != rep_b.protocol.suite_name {
                eprintln!(
                    "warning: null-control arm suites differ (`{}` vs `{}`)",
                    rep_a.protocol.suite_name, rep_b.protocol.suite_name
                );
            }
            let mut proto = rep_a.protocol.clone();
            proto.changes = vec![ChangeKind::SeedOnly];
            let nc = measure_null_control(
                &rep_a.items,
                &rep_b.items,
                &proto,
                max_vlm_noise,
                max_face_noise,
            )?;
            let md = render_null_control_markdown(&nc, max_vlm_noise, max_face_noise);
            if let Some(p) = out_md {
                if let Some(parent) = p.parent()
                    && !parent.as_os_str().is_empty()
                {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&p, &md)?;
            }
            if let Some(p) = out_json {
                if let Some(parent) = p.parent()
                    && !parent.as_os_str().is_empty()
                {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&p, serde_json::to_string_pretty(&nc)? + "\n")?;
            }
            print!("{md}");
            Ok(ExitCode::SUCCESS)
        }

        Commands::Trajectory {
            name,
            checkpoints,
            model,
            out_md,
            out_json,
        } => {
            let mut points = Vec::new();
            for spec in checkpoints {
                let mut parts = spec.splitn(3, ':');
                let label = parts
                    .next()
                    .ok_or_else(|| EvalError::Config(format!("invalid --checkpoint `{spec}`")))?;
                let step_str = parts
                    .next()
                    .ok_or_else(|| EvalError::Config(format!("invalid --checkpoint `{spec}`")))?;
                let path_str = parts
                    .next()
                    .ok_or_else(|| EvalError::Config(format!("invalid --checkpoint `{spec}`")))?;
                let step: u64 = step_str.parse().map_err(|_| {
                    EvalError::Config(format!("invalid step `{step_str}` in `{spec}`"))
                })?;
                let report = load_json_report(Path::new(path_str))?;
                let agg = match &model {
                    Some(m) => report.aggregates.get(m).ok_or_else(|| {
                        EvalError::Config(format!("model `{m}` not found in `{path_str}`"))
                    })?,
                    None => report.aggregates.values().next().ok_or_else(|| {
                        EvalError::Config(format!("report `{path_str}` has no model aggregates"))
                    })?,
                };
                points.push(CheckpointPoint::from_aggregate(label, step, agg));
            }

            let series = EvalSeries {
                series_name: name,
                checkpoints: points,
            };
            let traj = analyze_trajectory(&series);
            let md = render_trajectory_markdown(&traj);
            if let Some(p) = out_md {
                if let Some(parent) = p.parent()
                    && !parent.as_os_str().is_empty()
                {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&p, &md)?;
            }
            if let Some(p) = out_json {
                if let Some(parent) = p.parent()
                    && !parent.as_os_str().is_empty()
                {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&p, serde_json::to_string_pretty(&traj)? + "\n")?;
            }
            print!("{md}");
            Ok(ExitCode::SUCCESS)
        }

        Commands::Arena {
            models,
            results_dir,
            out_dir,
            manifest,
            suite: suite_selector,
            datasets_dir,
            dataset,
            tracks,
            items,
            vlm_machine,
            vlm_target,
            vlm_preset,
            vlm_batch_size,
            cozy_bin,
            project_dir,
            vlm_socket,
            vlm_snapshot,
            vlm_store,
            vlm_component,
            vlm_devices,
            vlm_url,
            vlm_model,
            vlm_api_key,
            no_swap,
            strips,
            video_keyframes,
        } => {
            let parsed_vlm_preset: VlmRubricPreset = vlm_preset.parse()?;
            let vlm_backend = build_optional_vlm_backend(
                vlm_machine,
                vlm_target,
                vlm_batch_size,
                cozy_bin,
                project_dir,
                vlm_socket,
                vlm_snapshot,
                vlm_store,
                vlm_component,
                vlm_devices,
                vlm_url,
                vlm_model,
                vlm_api_key,
            )?
            .ok_or_else(|| {
                EvalError::Config(
                    "arena requires a VLM judge backend (--vlm-machine, --vlm-socket, or --vlm-url)"
                        .into(),
                )
            })?;

            let tracks_csv = tracks
                .as_deref()
                .unwrap_or_else(|| default_tracks_for_suite(suite_selector.as_deref()));
            let parsed_tracks = parse_tracks(tracks_csv)?;
            let (suite, ds_dir) = load_suite_and_datasets_dir(
                manifest.as_deref(),
                suite_selector.as_deref(),
                Some(&parsed_tracks),
                datasets_dir.as_deref(),
                dataset.as_deref(),
            )?;
            let item_ids = items.as_deref().map(parse_csv_list);
            let filtered = suite.filter_items(Some(&parsed_tracks), item_ids.as_deref());
            if filtered.is_empty() {
                return Err(EvalError::Config("no benchmark items matched filters".into()));
            }
            let selected_models = match models {
                Some(csv) => parse_csv_list(&csv),
                None => discover_models(&results_dir),
            };
            if selected_models.len() < 2 {
                return Err(EvalError::Config(
                    "arena requires at least 2 models to compare (pass --models a,b[,c...])".into(),
                ));
            }
            for model in &selected_models {
                validate_target_label(model)?;
            }

            let arena_cfg = ArenaConfig {
                suite_name: suite.suite_name.clone(),
                preset: parsed_vlm_preset,
                swap_debiasing: !no_swap,
                batch_size: vlm_batch_size.clamp(1, MAX_COZY_RUN_BATCH_SIZE),
                render_strips: strips,
                video_cfg: VideoEvalConfig {
                    keyframe_count: video_keyframes.clamp(1, 32),
                    ..VideoEvalConfig::default()
                },
                ..ArenaConfig::default()
            };
            let strips_dir = strips.then(|| out_dir.join("strips"));
            let report = run_arena(
                &vlm_backend,
                &selected_models,
                &filtered,
                &results_dir,
                &ds_dir,
                strips_dir.as_deref(),
                &arena_cfg,
            )?;

            fs::create_dir_all(&out_dir)?;
            let arena_json = out_dir.join("arena.json");
            let arena_md = out_dir.join("arena.md");
            save_arena_report(&report, &arena_json)?;
            let md = render_arena_markdown(&report);
            fs::write(&arena_md, &md)?;
            println!(
                "Arena complete: {} model(s), {} match(es), pos_bias={:.1}% | wrote {}, {}",
                report.models.len(),
                report.total_matches,
                report.position_bias_rate * 100.0,
                arena_json.display(),
                arena_md.display()
            );
            Ok(ExitCode::SUCCESS)
        }

        Commands::Distribution {
            real_dir,
            gen_dir,
            dinov2_weights,
            clip_weights,
            num_subsets,
            subset_size,
            out,
        } => {
            if dinov2_weights.is_some() && clip_weights.is_some() {
                return Err(EvalError::Config(
                    "specify either --dinov2-weights or --clip-weights, not both".into(),
                ));
            }
            if dinov2_weights.is_none() && clip_weights.is_none() {
                return Err(EvalError::Config(
                    "distribution requires either --dinov2-weights or --clip-weights".into(),
                ));
            }
            if num_subsets == 0 {
                return Err(EvalError::Config(
                    "--num-subsets must be >= 1".into(),
                ));
            }
            if subset_size < 2 {
                return Err(EvalError::Config(format!(
                    "--subset-size must be >= 2, got {subset_size}"
                )));
            }

            let real_paths = collect_sorted_image_paths(&real_dir)?;
            let gen_paths = collect_sorted_image_paths(&gen_dir)?;
            if real_paths.len() < 2 {
                return Err(EvalError::Config(format!(
                    "--real-dir `{}` must contain at least 2 images, found {}",
                    real_dir.display(),
                    real_paths.len()
                )));
            }
            if gen_paths.len() < 2 {
                return Err(EvalError::Config(format!(
                    "--gen-dir `{}` must contain at least 2 images, found {}",
                    gen_dir.display(),
                    gen_paths.len()
                )));
            }

            let load_rgb = |p: &Path| -> Result<RgbImage> {
                let (w, h, data) = decode_image_file_rgb(p)?;
                Ok(RgbImage::new(w as usize, h as usize, data)?)
            };

            let engine = default_strassen_engine();
            let report = if let Some(ref weights) = dinov2_weights {
                let scorer = NativeDinov2Scorer::from_safetensors_file(weights, engine)?;
                let ctx = scorer.new_step_ctx()?;
                let mut real_feats = Vec::with_capacity(real_paths.len());
                for p in &real_paths {
                    let img = load_rgb(p)?;
                    real_feats.push(scorer.extract_features_with_ctx(&ctx, &img)?);
                }
                let mut gen_feats = Vec::with_capacity(gen_paths.len());
                for p in &gen_paths {
                    let img = load_rgb(p)?;
                    gen_feats.push(scorer.extract_features_with_ctx(&ctx, &img)?);
                }
                DistributionReport::from_features_f32(
                    scorer.backend_label(),
                    &real_feats,
                    &gen_feats,
                    num_subsets,
                    subset_size,
                )?
            } else if let Some(ref weights) = clip_weights {
                let scorer =
                    NativeClipScorer::from_safetensors_files(weights, None, None, engine)?;
                let mut real_feats = Vec::with_capacity(real_paths.len());
                for p in &real_paths {
                    let img = load_rgb(p)?;
                    real_feats.push(scorer.extract_image_features(&img)?);
                }
                let mut gen_feats = Vec::with_capacity(gen_paths.len());
                for p in &gen_paths {
                    let img = load_rgb(p)?;
                    gen_feats.push(scorer.extract_image_features(&img)?);
                }
                DistributionReport::from_features(
                    scorer.backend_label(),
                    &real_feats,
                    &gen_feats,
                    num_subsets,
                    subset_size,
                )?
            } else {
                unreachable!("validated above")
            };

            if let Some(ref out_path) = out {
                if let Some(parent) = out_path.parent()
                    && !parent.as_os_str().is_empty()
                {
                    fs::create_dir_all(parent)?;
                }
                fs::write(out_path, serde_json::to_string_pretty(&report)? + "\n")?;
            }
            print!("{}", render_distribution_markdown(&report));
            Ok(ExitCode::SUCCESS)
        }

        Commands::PromptExpander {
            models,
            corpus_preset,
            corpus,
            dump_corpus,
            categories,
            items,
            shard,
            machine,
            lane,
            seed_override,
            megapixels,
            timeout,
            project_dir,
            datasets_dir,
            dataset,
            results_dir,
            out_dir,
            cozy_bin,
            calcifer_url,
            calcifer_project,
            calcifer_token,
            rewriter_machine,
            rewriter_target,
            rewriter_model,
            rewriter_lane,
            rewriter_url,
            rewriter_api_key,
            profile_overrides,
            vlm_machine,
            vlm_target,
            vlm_preset,
            vlm_max_side,
            vlm_batch_size,
            vlm_socket,
            vlm_snapshot,
            vlm_store,
            vlm_component,
            vlm_devices,
            vlm_url,
            vlm_model,
            vlm_api_key,
            pickscore_model,
            pickscore_tokenizer,
            clip_vision_model,
            clip_text_model,
            clip_tokenizer,
            dinov2_weights,
            score_only,
            skip_judge,
            skip_pairwise,
            no_swap,
            blind_sheets,
            strict_refs,
            video_keyframes,
            overwrite,
            dry_run,
            git_sha,
            gpu,
        } => {
            if let Some(ref dump_path) = dump_corpus {
                let preset_corpus = resolve_corpus_preset(&corpus_preset)?;
                preset_corpus.save_to_path(dump_path)?;
                println!(
                    "Exported {} prompt-expander items ({}) to {}",
                    preset_corpus.items.len(),
                    preset_corpus.corpus_name,
                    dump_path.display()
                );
                return Ok(ExitCode::SUCCESS);
            }

            for (flag, is_set) in [
                ("--rewriter-url", rewriter_url.is_some()),
                ("--rewriter-api-key", rewriter_api_key.is_some()),
                ("--rewriter-machine", rewriter_machine.is_some()),
                ("--rewriter-target", rewriter_target.is_some()),
                ("--rewriter-model", rewriter_model.is_some()),
                ("--rewriter-lane", rewriter_lane.is_some()),
                ("--profile-overrides", profile_overrides.is_some()),
            ] {
                if is_set {
                    return Err(EvalError::Config(format!(
                        "`{flag}` has been retired: `cozy-eval prompt-expander` Arm 3 now exercises Calcifer's real `POST /v1/projects/{{id}}/rewrite` and project-box pipeline (`--calcifer-url` / `--calcifer-project` / `--calcifer-token` or local `calcifer.lock`) instead of bypassing Calcifer."
                    )));
                }
            }

            let loaded_corpus = match corpus.as_deref() {
                Some(path) => PromptExpanderCorpus::load_from_path(path)?,
                None => resolve_corpus_preset(&corpus_preset)?,
            };

            let ds_dir = if let Some(ref spec) = dataset {
                let (_suite, dir, pulled) = resolve_hub_dataset(spec, None)?;
                eprintln!(
                    "Dataset {} ({}) materialized at {}",
                    pulled.dataset,
                    pulled.snapshot,
                    dir.display()
                );
                dir
            } else {
                datasets_dir.unwrap_or_else(|| {
                    corpus
                        .as_deref()
                        .and_then(Path::parent)
                        .filter(|p| !p.as_os_str().is_empty())
                        .map(Path::to_path_buf)
                        .unwrap_or_else(|| PathBuf::from("."))
                })
            };

            let catalog = prompt_expander_model_catalog();
            let selected_models = resolve_prompt_expander_models(&models, &catalog)?;
            let cat_filter = categories.as_deref().map(parse_csv_list);
            let item_filter = items.as_deref().map(parse_csv_list);
            let mut filtered_items =
                loaded_corpus.filter_items(cat_filter.as_deref(), item_filter.as_deref());
            if let Some(ref shard_spec) = shard {
                let (shard_idx, shard_total) = parse_shard_spec(shard_spec)?;
                filtered_items = apply_item_shard(&filtered_items, Some((shard_idx, shard_total)));
            }
            if filtered_items.is_empty() {
                return Err(EvalError::Config(
                    "no prompt-expander corpus items matched filters".into(),
                ));
            }

            let (_tmp_proj_guard, proj_dir) = match project_dir {
                Some(dir) => (None, dir),
                None => {
                    let guard = create_unique_temp_project_dir(shard.as_deref())?;
                    let path = guard.path().to_path_buf();
                    (Some(guard), path)
                }
            };
            let parsed_vlm_preset: VlmRubricPreset = vlm_preset.parse()?;

            // Connect to live Calcifer (`--calcifer-url` or local `calcifer.lock.holder`) and resolve/open
            // the project before any Arm 1 / Arm 2 GPU renders run.
            let calcifer_client: Option<CalciferRewriteHttpClient> = if dry_run || score_only {
                None
            } else {
                Some(CalciferRewriteHttpClient::connect(
                    calcifer_url.as_deref(),
                    calcifer_project.as_deref(),
                    calcifer_token.as_deref(),
                    &proj_dir,
                    &cozy_bin,
                    timeout,
                )?)
            };

            // Build optional VLM judge backend (defaults to `--machine` unless `--skip-judge` or `--dry-run`).
            let vlm_backend = if skip_judge || dry_run {
                None
            } else {
                let effective_vlm_machine = if vlm_machine.is_none()
                    && vlm_socket.is_none()
                    && vlm_url.is_none()
                {
                    machine.clone()
                } else {
                    vlm_machine
                };
                build_optional_vlm_backend(
                    effective_vlm_machine,
                    vlm_target,
                    vlm_batch_size,
                    PathBuf::from(&cozy_bin),
                    Some(proj_dir.clone()),
                    vlm_socket,
                    vlm_snapshot,
                    vlm_store,
                    vlm_component,
                    vlm_devices,
                    vlm_url,
                    vlm_model,
                    vlm_api_key,
                )?
            };

            // Load optional native Strassen scorers (PickScore_v1, CLIP-T, DINOv2-I; zero FaceID).
            let mut strassen_engine = None;
            let (clip_scorer, pickscore_scorer, dinov2_scorer) = if dry_run {
                (None, None, None)
            } else {
                let clip = load_optional_clip_scorer(
                    clip_vision_model.as_deref(),
                    clip_text_model.as_deref(),
                    clip_tokenizer.as_deref(),
                    &mut strassen_engine,
                )?;
                let pick = load_optional_pickscore_scorer(
                    pickscore_model.as_deref(),
                    pickscore_tokenizer.as_deref(),
                    clip_tokenizer.as_deref(),
                    &mut strassen_engine,
                )?;
                let dino =
                    load_optional_dinov2_scorer(dinov2_weights.as_deref(), &mut strassen_engine)?;
                (clip, pick, dino)
            };
            let scorers = PromptExpanderScorers {
                pickscore: pickscore_scorer.as_ref(),
                clip: clip_scorer.as_ref(),
                dinov2: dinov2_scorer.as_ref(),
            };

            let pe_cfg = PromptExpanderConfig {
                cozy_bin,
                project_dir: proj_dir,
                datasets_dir: ds_dir,
                results_dir,
                out_dir: out_dir.clone(),
                machine,
                lane,
                seed_override,
                megapixels_override: megapixels,
                timeout_secs: timeout,
                overwrite,
                dry_run,
                score_only,
                strict_refs,
                skip_pairwise,
                swap_debiasing: !no_swap,
                render_blind_sheets: blind_sheets,
                vlm_preset: parsed_vlm_preset,
                vlm_max_side,
                vlm_batch_size: vlm_batch_size.clamp(1, MAX_COZY_RUN_BATCH_SIZE),
                video_cfg: VideoEvalConfig {
                    keyframe_count: video_keyframes.clamp(1, 32),
                    ..VideoEvalConfig::default()
                },
                calcifer_client: calcifer_client.clone(),
                git_sha,
                gpu_model: gpu,
            };

            let report = run_prompt_expander_benchmark_with_scorers(
                &selected_models,
                &filtered_items,
                &loaded_corpus.corpus_name,
                calcifer_client.as_ref(),
                vlm_backend.as_ref(),
                &scorers,
                &pe_cfg,
            )?;

            if let Some(ref warn) = report.self_judge_warning {
                eprintln!("warning: {warn}");
            }

            fs::create_dir_all(&out_dir)?;
            let json_path = out_dir.join("prompt_expander_report.json");
            let html_path = out_dir.join("prompt_expander_report.html");
            let md_path = out_dir.join("prompt_expander_report.md");

            save_prompt_expander_json(&report, &json_path)?;
            let md = render_prompt_expander_markdown(&report);
            fs::write(&md_path, &md)?;
            let html = render_prompt_expander_html(&report, &out_dir);
            fs::write(&html_path, html)?;

            println!(
                "Prompt-Expander Benchmark ({}) complete: {} model(s), {} item comparison(s) | verdict={} | wrote {}, {}, {}",
                if dry_run {
                    "dry-run"
                } else if score_only {
                    "score-only"
                } else {
                    "live"
                },
                report.models.len(),
                report.records.len(),
                report.overall_ordering_verdict.as_str(),
                json_path.display(),
                html_path.display(),
                md_path.display(),
            );
            Ok(ExitCode::SUCCESS)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_expander_retired_bypass_flags_fail_loudly() {
        let dir = tempfile::tempdir().unwrap();
        let results = dir.path().join("results");
        let out = dir.path().join("out");
        let override_file = dir.path().join("profiles.json");
        fs::write(&override_file, "{}").unwrap();
        let override_str = override_file.to_string_lossy().into_owned();

        let retired_cases = [
            ("--rewriter-url", "http://127.0.0.1:9999"),
            ("--rewriter-api-key", "secret"),
            ("--rewriter-machine", "gpu-pod"),
            ("--rewriter-target", "qwen4/ask"),
            ("--rewriter-model", "some/model@0.1.0"),
            ("--rewriter-lane", "q4_k_m"),
            ("--profile-overrides", override_str.as_str()),
        ];

        for (flag, val) in retired_cases {
            let cli = Cli::try_parse_from([
                "cozy-eval",
                "prompt-expander",
                "--dry-run",
                "--models",
                "qwen-image-2",
                "--results-dir",
                results.to_str().unwrap(),
                "--out-dir",
                out.to_str().unwrap(),
                flag,
                val,
            ])
            .unwrap_or_else(|e| panic!("expected retired flag {flag} to parse: {e}"));

            let Err(err) = run_cli_with(cli) else {
                panic!("{flag} must fail loudly");
            };
            let msg = err.to_string();
            assert!(
                msg.contains(flag) && msg.contains("retired"),
                "unexpected error for {flag}: {msg}"
            );
        }
    }

    #[test]
    fn prompt_expander_omitted_project_dir_uses_unique_temp_dir_with_raii_cleanup() {
        let dir = tempfile::tempdir().unwrap();
        let results = dir.path().join("results");
        let out = dir.path().join("out");

        let g1 = create_unique_temp_project_dir(Some("1/4")).unwrap();
        let p1 = g1.path().to_path_buf();
        assert!(p1.is_dir());
        assert!(p1.file_name().unwrap().to_string_lossy().contains("_s1of4_"));
        let g2 = create_unique_temp_project_dir(Some("2/4")).unwrap();
        assert_ne!(p1, g2.path());
        drop(g1);
        drop(g2);
        assert!(!p1.exists(), "TempDir guard must clean up scratch dir on drop");

        let cli = Cli::try_parse_from([
            "cozy-eval",
            "prompt-expander",
            "--dry-run",
            "--skip-judge",
            "--models",
            "qwen-image-2",
            "--items",
            "pe_terse_01_ramen_shop",
            "--results-dir",
            results.to_str().unwrap(),
            "--out-dir",
            out.to_str().unwrap(),
        ])
        .unwrap();
        run_cli_with(cli).unwrap();
        assert!(out.join("prompt_expander_report.json").is_file());
    }
}
