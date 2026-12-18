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

pub mod arena;
pub mod bench;
pub mod manifest;
pub mod metrics;
pub mod prompt_expander;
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
    /// Face detector / matcher error from `face-detailer`.
    #[error("face-detailer error: {0}")]
    FaceDetailer(#[from] face_detailer::FaceDetailerError),
    /// Face alignment / ArcFace embedder error from `face-swap`.
    #[error("face-swap error: {0}")]
    FaceSwap(#[from] face_swap::FaceSwapError),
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
    ModelModality, ModelSpec, PromptStyle, ReferenceAsset, ReferenceStyle, default_model_catalog,
    primary_image_model_names, primary_model_names, primary_video_model_names, resolve_hub_dataset,
    resolve_hub_dataset_with_calcifer, verify_file_sha256, verify_suite_references,
};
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
pub use metrics::edit_probe::{
    AlignmentEstimate, BLUR_SHARPNESS_RATIO_THRESHOLD, COPY_PASTE_DELTA_E_THRESHOLD,
    COPY_PASTE_SSIM_THRESHOLD, CopyPasteCheckSummary, DEFAULT_COARSE_MAX_SIDE,
    DEFAULT_PROBE_MAX_SIDE, EditProbeConfig, EditProbeReport, ReferenceComparison, SharpnessReport,
    UNCHANGED_DELTA_E_THRESHOLD, UnchangedRegionStats, cie76_delta_e, compute_lab_delta_e_stats,
    estimate_global_alignment, probe_copy_paste_against_refs, render_edit_probe_markdown,
    run_edit_probe, srgb_u8_to_cie_lab, warp_output_to_source_grid,
};
pub use metrics::face_id::{
    FaceIdScore, FaceIdScorer, FaceIdStatus, MatchedFacePair, NativeFaceIdScorer,
    PreAlignedArcFaceEmbedder, discover_face_id_weights, select_primary_face,
};
pub use metrics::fid::{
    DEFAULT_KID_NUM_SUBSETS, DEFAULT_KID_SUBSET_SIZE, Dinov2DistributionScorer, DistributionReport,
    compute_mean_and_covariance, frechet_distance, frechet_distance_f32,
    frechet_distance_from_stats, kernel_inception_distance, kernel_inception_distance_f32,
    symmetric_eigendecomposition, symmetric_eigenvalues,
};
pub use metrics::identity_probe::{
    DEFAULT_IDENTITY_THRESHOLDS, IdentityAnchor, IdentityEmbeddingBundle, IdentityEmbeddingSample,
    IdentityProbeReport, IdentitySampleScore, MatchRateCurve, MatchRatePoint,
    build_identity_anchor, compute_match_rate_curve, l2_normalize, render_identity_probe_markdown,
    score_identity_embedding_bundle, score_identity_images, score_identity_video,
};
pub use metrics::similarity::{
    ColorHistogramScorer, DistributionScorer, ImageTextScorer, PairwiseDiversityReport,
    SubjectSimilarityScorer, compute_set_diversity, cosine_similarity_f64, dhash_64,
    perceptual_hash_similarity, rgb_histogram_similarity,
};
pub use metrics::ssim::{
    CopyPasteConfig, CopyPasteReport, DEFAULT_SSIM_SIGMA, DEFAULT_SSIM_WINDOW, ImageSignalMetric,
    ImageSignalStats, SsimMetric, compute_copy_paste_report, compute_image_signal_stats,
    compute_ms_ssim_luma, compute_psnr, compute_ssim_luma, compute_ssim_rgb,
    edge_preservation_diff,
};
pub use metrics::video::{
    AudioQualityMetrics, DEFAULT_VIDEO_KEYFRAMES, ExtractedVideoData,
    STATIC_VIDEO_MOTION_THRESHOLD, VIDEO_IDENTITY_PROTOCOL_FRAMES, VideoEvalConfig,
    VideoExtractionOutcome, VideoFaceIdReport, VideoMotionMetrics, VideoProbeInfo,
    VideoQualityMetrics, compute_audio_metrics, compute_audio_metrics_with_channels,
    compute_video_face_id_consistency, compute_video_face_id_consistency_multi_ref,
    compute_video_face_id_report, compute_video_face_id_report_multi_ref,
    compute_video_frame_metrics, compute_video_motion_amplitude, evaluate_video_file,
    extract_video_data, probe_video_file, render_filmstrip, save_filmstrip_png,
};
pub use metrics::vlm_judge::{
    CozyLlamaJudge, CozyLlamaTransport, CozyRunPromptInput, DEFAULT_COZY_VLM_BATCH_SIZE,
    DEFAULT_COZY_VLM_TARGET, DEFAULT_VLM_MAX_RETRIES, DEFAULT_VLM_MAX_SIDE,
    DEFAULT_VLM_MAX_TOKENS, MAX_COZY_RUN_BATCH_SIZE, PairwiseChoice, PairwiseVerdict,
    ScoredWithComponents, VieScore, VieScoreJudge, VlmAestheticRubricScore, VlmBackend,
    VlmBatchItem, VlmBatchMedia, VlmImage, VlmJudgeBackend, VlmRequest, VlmRewardRubricScore,
    VlmRubricPreset,
    build_cozy_run_ask_payload, build_cozy_run_vlm_command, build_pairwise_prompt,
    build_pairwise_prompt_with_refs, build_rubric_prompt, build_rubric_prompt_with_refs,
    build_viescore_prompt, build_viescore_prompt_with_refs, build_vlm_aesthetic_rubric_prompt,
    build_vlm_aesthetic_rubric_prompt_with_refs, build_vlm_reward_rubric_prompt,
    build_vlm_reward_rubric_prompt_with_refs, is_scene_reference_item, normalize_pair_for_arena,
    parse_cozy_run_texts, parse_pairwise_verdict, parse_rubric_response,
    parse_rubric_response_with_components, parse_viescore_response,
    parse_vlm_aesthetic_rubric_response, parse_vlm_reward_rubric_response, strip_think_blocks,
    validate_vlm_machine, validate_vlm_target,
};
pub use metrics::{
    Metric, MetricCostClass, MetricInput, MetricOutput, MetricRegistry, MetricScope, MetricSpec,
};
pub use prompt_expander::{
    ArmOutcome, ArmRunStatus, ArmSummaryStats, BlindSlotMapping, CalciferRewriteHttpClient,
    CalciferRewriteSseDone, ItemComparisonRecord, ModelComparisonSummary, OfficialPeConfig,
    OrderingVerdict, PROMPT_EXPANDER_SCHEMA_VERSION, PromptContractChecks, PromptExpanderArm,
    PromptExpanderConfig, PromptExpanderCorpus, PromptExpanderItem, PromptExpanderReport,
    PromptExpanderScorers, PromptRewriterBackend, RewriteCallOutput, RewriteCallRequest,
    TrackComparisonSummary, apply_item_shard, arm_calcifer_runs_rewriter, arm_cli_rewriter_args,
    build_arm_calcifer_runs_request, build_arm_cozy_command, build_arm_request_payload,
    build_arm_request_payload_with_negative, build_calcifer_arm3_box_fields,
    build_calcifer_arm3_box_fields_with_ref_names, build_calcifer_rewrite_request_body,
    build_prompt_expander_report, calcifer_model_key, check_prompt_contracts, clean_rewritten_prompt,
    clean_rewritten_prompt_for_profile, detect_self_judge_warning, deterministic_blind_order,
    discover_calcifer_holder, evaluate_ordering_verdict, extract_cozy_run_result_prompt,
    extract_mention_tokens, find_live_calcifer_holder_in_paths, infer_dry_run_profile_id,
    normalize_raw_prompt_for_model, official_pe_config_for, official_pe_for_model,
    parse_calcifer_rewrite_sse,
    parse_calcifer_rewrite_sse_detailed, parse_calcifer_rewrite_sse_full,
    parse_minimax_h3_rewritten_prompt, parse_shard_spec, parse_split_rewrite_output,
    percent_encode_path_segment, profile_preserves_angle_mentions, prompt_expander_model_catalog,
    render_blind_abc_strip, render_prompt_expander_html, render_prompt_expander_markdown,
    resolve_hub_prompt_expander_corpus, resolve_hub_prompt_expander_corpus_with_calcifer,
    resolve_prompt_field_for_box, resolve_prompt_expander_models, resolve_token_for_calcifer_url,
    run_prompt_expander_benchmark, run_prompt_expander_benchmark_with_scorers,
    save_prompt_expander_json, scope_prompt_ref_mentions, scoped_arm3_box_name, scoped_item_hash,
    scoped_ref_asset_name, select_best_arm_for_track, supports_negative_for_tool,
    verify_calcifer_bound_call, verify_corpus_references, verify_preserved_mentions,
};
pub use protocols::{
    AbsenceCheckResult, AbsenceItemResult, DpgItemResult, DpgNodeResult, DpgProtocolSummary,
    EvalProtocolMode, GEditCategoryScore, GEditProtocolSummary, GEDIT_OFFICIAL_CATEGORIES,
    GenEvalCategoryStats, GenEvalConstraintResult, GenEvalItemResult, GenEvalProtocolSummary,
    MAX_OCR_CHARS, MAX_OCR_WORDS, OcrItemResult, OcrProtocolSummary, OcrTargetScore,
    ProtocolReports, VBENCH2_PROXY_PROTOCOL_NOTE, VBench2ProtocolSummary, aggregate_dpg_protocol,
    aggregate_gedit_protocol,
    aggregate_geneval_protocol, aggregate_ocr_protocol, aggregate_vbench2_protocol,
    build_absence_prompt, build_dpg_vqa_prompt, build_geneval_prompt, build_ocr_prompt,
    compute_protocol_reports, dpg_expected_count, dpg_expected_yes, effective_expected_text,
    evaluate_absence_results, evaluate_dpg_dependency_graph, evaluate_geneval_results,
    extract_quoted_text, format_dpg_question_for_vqa, grade_absence_item, grade_dpg_item,
    grade_geneval_item, grade_ocr_item, grade_ocr_with_targets, is_counting_dpg_question,
    levenshtein_distance, normalize_ocr_text, normalized_levenshtein_similarity,
    parse_absence_response, parse_dpg_vqa_response, parse_expected_count, parse_geneval_response,
    parse_ocr_response, parse_protocol_modes, resolve_dpg_questions, score_ocr_targets,
};
pub use report::{
    EvalReport, load_json_report, render_comparison_markdown, render_distribution_markdown,
    render_markdown_scorecard, render_null_control_markdown, render_trajectory_markdown,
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
    CheckpointPoint, ComparisonConfig, ComparisonReport, EvalProtocol, EvalSeries, FailureFlag,
    GateThresholds, GateVerdict, ItemEvalScore, MAX_BLANK_FRAME_RATIO, MetricDelta, MetricStats,
    ModelAggregate, NullControlReport, PRESERVATION_GATE_MIN_VLM_SC, TrackAggregate,
    TrajectoryAlert,
    TrajectoryReport, Verdict, aggregate_report, analyze_trajectory, compare_reports,
    evaluate_gate, measure_null_control, passes_preservation_gate, validate_lane_for_changes,
};
