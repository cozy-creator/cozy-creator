//! Native zero-Python Rust model quality evaluation harness for Cozy (`crates/cozy-eval`).
//!
//! Designed from first principles around three core workflows:
//! 1. **Sanity checking & release qualification**: catching broken pipelines, missing edit/control
//!    LoRAs, prompt-following collapse, verbatim-copy collapse, and runtime/quantization regressions.
//! 2. **Fine-tuning & LoRA evaluation**: comparing base vs. candidate LoRA/fine-tune checkpoints
//!    and multi-step checkpoint sweeps (`step_500`, `step_1000`, `step_2000`, ...) to measure
//!    identity/style gain against prompt adherence and diversity (Pareto / overfitting / collapse).
//! 3. **Training new models**: checkpoint-series trajectory analysis ([`EvalSeries`]), strict lane
//!    separation ([`EvalLane::PairedParity`] vs. [`EvalLane::QualityBenchmark`] vs.
//!    [`EvalLane::TrainingTrajectory`]), immutable protocol stamping ([`EvalProtocol`]), null
//!    controls, and an extensible [`Metric`] / [`MetricRegistry`] surface.
//!
//! Strictly `#![forbid(unsafe_code)]` and `#![deny(unreachable_pub)]`.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

pub mod manifest;
pub mod metrics;
pub mod report;
pub mod runner;
pub mod sheet;
pub mod validity;

#[cfg(test)]
mod tests;

use thiserror::Error;

/// Unified error type for `cozy-eval`.
#[derive(Debug, Error)]
pub enum EvalError {
    /// Refusal when a metric or comparison violates lane/trajectory validity rules.
    #[error("evaluation lane violation ({lane}): metric `{metric}` is inadmissible: {reason}")]
    LaneViolation {
        lane: manifest::EvalLane,
        metric: String,
        reason: String,
    },
    /// Refusal when two reports cannot be validly compared due to protocol mismatch.
    #[error("protocol mismatch on `{field}`: baseline={baseline}, candidate={candidate}")]
    ProtocolMismatch {
        field: String,
        baseline: String,
        candidate: String,
    },
    /// Refusal when a benchmark runner points at a protected user/production Cozy project path.
    #[error("refusing to run benchmarks inside protected project path: {0}")]
    ProtectedProjectPath(String),
    /// Invalid configuration or CLI parameter.
    #[error("evaluation config error: {0}")]
    Config(String),
    /// Benchmark manifest or dataset verification failure.
    #[error("manifest error: {0}")]
    Manifest(String),
    /// Subprocess execution or output collection failure.
    #[error("runner error: {0}")]
    Runner(String),
    /// Metric evaluation error.
    #[error("metric error: {0}")]
    Metric(String),
    /// VLM judge transport or response parsing error.
    #[error("vlm judge error: {0}")]
    Judge(String),
    /// Contact sheet rendering error.
    #[error("contact sheet error: {0}")]
    Sheet(String),
    /// Filesystem or OS I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// JSON serialization/deserialization error.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    /// Pure-Rust media codec/resize error from `strassen-media`.
    #[error("media error: {0}")]
    Media(#[from] strassen_media::MediaError),
    /// Face detector / matcher error from `face-detailer`.
    #[error("face-detailer error: {0}")]
    FaceDetailer(#[from] face_detailer::FaceDetailerError),
    /// Face alignment / ArcFace embedder error from `face-swap`.
    #[error("face-swap error: {0}")]
    FaceSwap(#[from] face_swap::FaceSwapError),
}

/// Convenience result alias for `cozy-eval`.
pub type Result<T> = std::result::Result<T, EvalError>;

pub use manifest::{
    BenchmarkSuite, ChangeKind, DpgQuestion, EvalItem, EvalLane, EvalTrack, ModelModality,
    ModelSpec, PromptStyle, ReferenceAsset, ReferenceStyle, default_benchmark_suite,
    default_full_benchmark_suite, default_model_catalog, default_video_benchmark_suite,
    primary_image_model_names, primary_model_names, primary_video_model_names, resolve_hub_dataset,
    resolve_hub_dataset_with, verify_file_sha256, verify_suite_references,
};
pub use metrics::clip::{
    CLIP_BOS_TOKEN_ID, CLIP_EOS_TOKEN_ID, CLIP_IMAGE_MEAN, CLIP_IMAGE_STD,
    CLIP_LAYER_NORM_EPS, CLIP_MAX_SEQUENCE_LENGTH, ClipActivation, ClipTextConfig, ClipTokenizer,
    ClipVisionConfig, MAX_CLIP_SAFETENSORS_BYTES, NativeClipScorer, argmax_token_pos,
    clip_cosine_similarity, clip_shortest_edge_resize_hw, l2_normalize_f64,
    preprocess_clip_image_rgb_u8,
};
pub use metrics::face_id::{
    FaceIdScore, FaceIdScorer, FaceIdStatus, MatchedFacePair, NativeFaceIdScorer,
    PreAlignedArcFaceEmbedder, discover_face_id_weights, select_primary_face,
};
pub use metrics::similarity::{
    ColorHistogramScorer, DistributionScorer, ImageTextScorer, PairwiseDiversityReport,
    SubjectSimilarityScorer, compute_set_diversity, cosine_similarity_f64, dhash_64,
    perceptual_hash_similarity, rgb_histogram_similarity,
};
pub use metrics::ssim::{
    CopyPasteConfig, CopyPasteReport, ImageSignalMetric, ImageSignalStats, SsimMetric,
    VerbatimCopyMetric, compute_copy_paste_report, compute_image_signal_stats,
    compute_ms_ssim_luma, compute_psnr, compute_ssim_luma, compute_ssim_rgb,
    edge_preservation_diff,
};
pub use metrics::video::{
    AudioQualityMetrics, DEFAULT_VIDEO_KEYFRAMES, ExtractedVideoData, VideoEvalConfig,
    VideoExtractionOutcome, VideoProbeInfo, VideoQualityMetrics, compute_audio_metrics,
    compute_video_face_id_consistency, compute_video_frame_metrics, evaluate_video_file,
    extract_video_data, probe_video_file, render_filmstrip, save_filmstrip_png,
};
pub use metrics::vlm_judge::{
    CozyLlamaJudge, CozyLlamaTransport, CozyRunPromptInput, DEFAULT_COZY_VLM_BATCH_SIZE,
    DEFAULT_COZY_VLM_TARGET, DEFAULT_VLM_MAX_SIDE, DEFAULT_VLM_MAX_TOKENS,
    MAX_COZY_RUN_BATCH_SIZE, VieScore, VieScoreJudge, VlmBackend, VlmBatchItem, VlmBatchMedia,
    VlmImage, VlmJudgeBackend, VlmRequest, build_cozy_run_ask_payload,
    build_cozy_run_vlm_command, build_viescore_prompt, format_ipc_vlm_chat_prompt,
    parse_cozy_run_texts, parse_viescore_response, strip_think_blocks, validate_vlm_machine,
    validate_vlm_target,
};
pub use metrics::{
    Metric, MetricCostClass, MetricInput, MetricOutput, MetricRegistry, MetricScope, MetricSpec,
};
pub use report::{
    EvalReport, load_json_report, render_comparison_markdown, render_markdown_scorecard,
    render_null_control_markdown, render_trajectory_markdown, save_json_report,
};
pub use runner::{
    CheckpointTarget, RunLog, RunRecord, RunStatus, RunnerConfig, build_cozy_command,
    build_request_payload, ensure_isolated_project, is_valid_image_file, is_valid_video_file,
    run_suite, validate_target_label,
};
pub use sheet::{
    ContactSheetConfig, SheetTileScore, generate_all_contact_sheets, render_item_comparison_sheet,
    render_model_track_sheet,
};
pub use validity::{
    CheckpointPoint, ComparisonConfig, ComparisonReport, EvalProtocol, EvalSeries, FailureFlag,
    GateThresholds, GateVerdict, ItemEvalScore, MetricDelta, MetricStats, ModelAggregate,
    NullControlReport, TrackAggregate, TrajectoryAlert, TrajectoryReport, Verdict,
    aggregate_report, analyze_trajectory, compare_reports, evaluate_gate, measure_null_control,
    validate_lane_for_changes,
};
