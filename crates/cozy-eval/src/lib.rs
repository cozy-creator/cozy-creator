//! Native zero-Python Rust model quality evaluation harness for Cozy (`crates/cozy-eval`).
//!
//! Catches broken pipelines, ignored edits, prompt-following collapse and runtime or quantization
//! regressions, and compares base with candidate checkpoints: every report carries its
//! [`EvalProtocol`] and one lane ([`EvalLane::PairedParity`], [`EvalLane::QualityBenchmark`] or
//! [`EvalLane::TrainingTrajectory`]), so unlike runs are not compared as equals.
//!
//! Strictly `#![forbid(unsafe_code)]` and `#![deny(unreachable_pub)]`.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

pub mod arena;
pub mod bench;
mod calcifer;
pub mod manifest;
pub mod metrics;
pub mod protocols;
mod render_cache;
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
}

/// Convenience result alias for `cozy-eval`.
pub type Result<T> = std::result::Result<T, EvalError>;

pub use arena::{
    ARENA_ELO_ANCHOR, ArenaBiasDiagnostics, ArenaConfig, ArenaMatchRecord, ArenaModelRating,
    ArenaOutcome, ArenaReport, DEFAULT_BOOTSTRAP_RESAMPLES, DEFAULT_BOOTSTRAP_SEED, PairwiseStats,
    binomial_two_sided_p_value, bootstrap_bradley_terry_elo_ci, bootstrap_pairwise_win_rate_ci,
    build_arena_report, compute_arena_bias_diagnostics, compute_bradley_terry_elo,
    render_arena_markdown, render_blind_comparison_strip, resolve_single_outcome,
    resolve_swapped_outcome, run_arena, save_arena_report,
};
pub use manifest::{
    BenchmarkSuite, ChangeKind, DpgQuestion, EvalItem, EvalLane, EvalTrack, GenEvalConstraint,
    ModelModality, ModelSpec, PromptStyle, ReferenceAsset, ReferenceStyle, canonical_model_name,
    default_model_catalog, primary_image_model_names, primary_model_names, primary_text_model_names,
    primary_video_model_names, resolve_hub_dataset, resolve_hub_dataset_with_calcifer,
    verify_file_sha256, verify_suite_references,
};
pub use metrics::CPU_METRIC_IMPLS;
pub use metrics::clip::{
    CLIP_IMAGE_MEAN, CLIP_IMAGE_STD, CLIP_LAYER_NORM_EPS, ClipActivation, ClipVisionConfig,
    MAX_CLIP_SAFETENSORS_BYTES, NativeClipScorer, clip_cosine_similarity,
    clip_shortest_edge_resize_hw, l2_normalize_f64, preprocess_clip_image_rgb_u8,
};
pub use metrics::dinov2::{
    DEFAULT_DINOV2_IMAGE_SIZE, DEFAULT_DINOV2_RESIZE_SHORTEST_EDGE, DINOV2_IMAGE_MEAN,
    DINOV2_IMAGE_STD, DINOV2_LAYER_NORM_EPS, Dinov2Config, MAX_DINOV2_SAFETENSORS_BYTES,
    NativeDinov2Scorer, dinov2_shortest_edge_resize_hw, interpolate_dinov2_pos_embeddings,
    preprocess_dinov2_image_rgb_u8,
};
pub use metrics::edit_probe::{cie76_delta_e, srgb_u8_to_cie_lab, verbatim_input_copy};
pub use metrics::face_id::{
    FaceIdScore, FaceIdScorer, FaceIdStatus, MatchedFacePair, NativeFaceIdScorer,
    PreAlignedArcFaceEmbedder, discover_face_id_weights, select_primary_face,
};
pub use metrics::similarity::{
    ColorHistogramScorer, PairwiseDiversityReport, SubjectSimilarityScorer, cosine_similarity_f64,
    dhash_64, perceptual_hash_similarity, rgb_histogram_similarity,
};
pub use metrics::ssim::{
    CopyPasteConfig, CopyPasteReport, DEFAULT_SSIM_SIGMA, DEFAULT_SSIM_WINDOW, ImageSignalStats,
    compute_copy_paste_report, compute_image_signal_stats, compute_ms_ssim_luma, compute_psnr,
    compute_ssim_luma, compute_ssim_rgb, edge_preservation_diff,
};
pub use metrics::video::{
    AudioQualityMetrics, DEFAULT_VIDEO_KEYFRAMES, ExtractedVideoData, STATIC_VIDEO_MOTION_THRESHOLD,
    VIDEO_IDENTITY_PROTOCOL_FRAMES, VideoEvalConfig, VideoExtractionOutcome, VideoFaceIdReport,
    VideoMotionMetrics, VideoProbeInfo, VideoQualityMetrics, compute_audio_metrics_with_channels,
    compute_video_face_id_report_multi_ref, compute_video_frame_metrics,
    compute_video_motion_amplitude, evaluate_video_file, extract_video_data, probe_video_file,
    render_filmstrip, save_filmstrip_png,
};
pub use metrics::vlm_judge::{
    DEFAULT_VLM_BATCH_SIZE, DEFAULT_VLM_MAX_RETRIES, DEFAULT_VLM_MAX_SIDE, DEFAULT_VLM_MAX_TOKENS,
    HttpVlmJudge, MAX_VLM_BATCH_SIZE, PairwiseChoice, PairwiseVerdict, ScoredWithComponents,
    VLM_JUDGE_UNAVAILABLE, VieScore, VieScoreJudge, VlmAestheticRubricScore, VlmBatchItem,
    VlmBatchMedia, VlmImage, VlmJudgeBackend, VlmRequest, VlmRewardRubricScore, VlmRubricPreset,
    build_pairwise_prompt_with_refs, build_rubric_prompt_with_refs, build_viescore_prompt_with_refs,
    build_vlm_aesthetic_rubric_prompt_with_refs, build_vlm_reward_rubric_prompt_with_refs,
    is_scene_reference_item, normalize_pair_for_arena, parse_pairwise_verdict,
    parse_rubric_response_with_components, parse_viescore_response,
    parse_vlm_aesthetic_rubric_response, parse_vlm_reward_rubric_response, strip_think_blocks,
};
pub use protocols::{
    DpgItemResult, DpgNodeResult, DpgProtocolSummary, EvalProtocolMode, GEditCategoryScore,
    GEditProtocolSummary, GEDIT_OFFICIAL_CATEGORIES, GenEvalCategoryStats, GenEvalConstraintResult,
    GenEvalItemResult, GenEvalProtocolSummary, MAX_OCR_CHARS, MAX_OCR_WORDS, OcrItemResult,
    OcrProtocolSummary, OcrTargetScore, ProtocolReports, VBENCH2_PROXY_PROTOCOL_NOTE,
    VBench2ProtocolSummary, aggregate_dpg_protocol, aggregate_gedit_protocol,
    aggregate_geneval_protocol, aggregate_ocr_protocol, aggregate_vbench2_protocol,
    build_dpg_vqa_prompt, build_geneval_prompt, build_ocr_prompt, compute_protocol_reports,
    dpg_expected_count, dpg_expected_yes, effective_expected_text, evaluate_dpg_dependency_graph,
    evaluate_geneval_results, extract_quoted_text, format_dpg_question_for_vqa, grade_dpg_item,
    grade_geneval_item, grade_ocr_item, grade_ocr_with_targets, is_counting_dpg_question,
    levenshtein_distance, normalize_ocr_text, parse_dpg_vqa_response, parse_expected_count,
    parse_geneval_response, parse_ocr_response, parse_protocol_modes, resolve_dpg_questions,
    score_ocr_targets,
};
pub use report::{
    EvalReport, load_json_report, render_comparison_markdown, render_markdown_scorecard,
    save_json_report,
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
    ComparisonConfig, ComparisonReport, EvalProtocol, FailureFlag, GateThresholds, GateVerdict,
    ItemEvalScore, MAX_BLANK_FRAME_RATIO, MetricDelta, MetricStats, ModelAggregate,
    PRESERVATION_GATE_MIN_VLM_SC, TrackAggregate, Verdict, aggregate_report, compare_reports,
    evaluate_gate, passes_preservation_gate, validate_lane_for_changes,
};
