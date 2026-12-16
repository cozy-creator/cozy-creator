use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use face_detailer::{DetectedFace, FaceDetector, YuNetConfig};
use face_swap::{ArcFaceConfig, ArcFaceEmbedder, ArcFaceResNet};
use serde_json::json;
use sha2::{Digest, Sha256};
use strassen::{QuantLane, SmArch};
use strassen::engine::Engine;
use strassen::weights::WeightLoader;
use strassen_media::{RgbImage, decode_image_file_rgb, write_image_rgb};

use crate::manifest::{
    BenchmarkSuite, ChangeKind, DpgQuestion, EvalItem, EvalLane, EvalTrack, ModelModality,
    PromptStyle, ReferenceAsset, ReferenceStyle, default_model_catalog, primary_image_model_names,
    primary_model_names, primary_video_model_names, resolve_models, verify_file_sha256,
};
use crate::metrics::clip::{
    ClipActivation, ClipTextConfig, ClipTokenizer, ClipVisionConfig, NativeClipScorer,
    clip_cosine_similarity, clip_shortest_edge_resize_hw, l2_normalize_f64,
    preprocess_clip_image_rgb_u8,
};
use crate::metrics::face_id::{
    FaceIdScorer, FaceIdStatus, NativeFaceIdScorer, discover_face_id_weights,
};
use crate::metrics::similarity::{
    ColorHistogramScorer, SubjectSimilarityScorer, compute_set_diversity, cosine_similarity_f64,
    dhash_64, perceptual_hash_similarity, rgb_histogram_similarity,
};
use crate::metrics::ssim::{
    CopyPasteConfig, compute_copy_paste_report, compute_image_signal_stats, compute_ms_ssim_luma,
    compute_psnr, compute_ssim_luma, compute_ssim_rgb, edge_preservation_diff,
};
use crate::metrics::video::{
    AudioQualityMetrics, SILENCE_DBFS_FLOOR, VideoEvalConfig, compute_audio_metrics,
    compute_video_face_id_consistency, compute_video_frame_metrics, render_filmstrip,
    save_filmstrip_png,
};
use crate::metrics::vlm_judge::{
    CozyLlamaJudge, CozyRunPromptInput, MAX_COZY_RUN_BATCH_SIZE, VieScore, VieScoreJudge,
    VlmBackend, VlmBatchItem, VlmBatchMedia, VlmJudgeBackend, VlmRequest,
    build_cozy_run_ask_payload, build_cozy_run_vlm_command, build_viescore_prompt,
    format_ipc_vlm_chat_prompt, parse_cozy_run_texts, parse_viescore_response, read_reply,
    strip_think_blocks,
    validate_vlm_machine, validate_vlm_target,
};
use crate::metrics::{MetricInput, MetricRegistry};
use crate::report::{
    EvalReport, load_json_report, render_comparison_markdown, render_markdown_scorecard,
    render_null_control_markdown, render_trajectory_markdown, save_json_report,
};
use crate::runner::{
    CheckpointTarget, RunStatus, RunnerConfig, build_cozy_command, build_request_payload,
    ensure_isolated_project, is_valid_video_file, run_command_with_timeout, run_suite,
    validate_target_label,
};
use crate::sheet::{ContactSheetConfig, generate_all_contact_sheets};
use crate::validity::{
    CheckpointPoint, ComparisonConfig, EvalProtocol, EvalSeries, FailureFlag, GateThresholds,
    ItemEvalScore, MetricStats, Verdict, aggregate_report, analyze_trajectory, compare_reports,
    evaluate_gate, measure_null_control, validate_lane_for_changes,
};
use crate::EvalError;

// ============================================================================
// Synthetic Test Fixtures
// ============================================================================

fn gradient_image(w: usize, h: usize, shift: u8) -> RgbImage {
    let mut data = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            let r = (((x * 220) / w.max(1)) as u8).wrapping_add(shift);
            let g = (((y * 220) / h.max(1)) as u8).wrapping_add(shift / 2);
            let b = ((((x ^ y) * 180) / (w.max(h)).max(1)) as u8).wrapping_add(30);
            data.extend_from_slice(&[r, g, b]);
        }
    }
    RgbImage::new(w, h, data).expect("valid gradient image")
}

fn checkerboard_image(w: usize, h: usize, cell: usize, c1: [u8; 3], c2: [u8; 3]) -> RgbImage {
    let mut data = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            let pick = ((x / cell.max(1)) + (y / cell.max(1))).is_multiple_of(2);
            data.extend_from_slice(if pick { &c1 } else { &c2 });
        }
    }
    RgbImage::new(w, h, data).expect("valid checkerboard image")
}

fn solid_image(w: usize, h: usize, rgb: [u8; 3]) -> RgbImage {
    let mut data = Vec::with_capacity(w * h * 3);
    for _ in 0..(w * h) {
        data.extend_from_slice(&rgb);
    }
    RgbImage::new(w, h, data).expect("valid solid image")
}

fn make_face(cx: f32, cy: f32, w: f32, h: f32, score: f32) -> DetectedFace {
    let x1 = cx - 0.5 * w;
    let y1 = cy - 0.5 * h;
    let x2 = cx + 0.5 * w;
    let y2 = cy + 0.5 * h;
    DetectedFace {
        bbox: [x1, y1, x2, y2],
        score,
        landmarks: [
            [x1 + 0.30 * w, y1 + 0.38 * h],
            [x1 + 0.70 * w, y1 + 0.38 * h],
            [x1 + 0.50 * w, y1 + 0.56 * h],
            [x1 + 0.34 * w, y1 + 0.76 * h],
            [x1 + 0.66 * w, y1 + 0.76 * h],
        ],
    }
}

struct ScriptedDetector {
    responses: Vec<Vec<DetectedFace>>,
    cursor: AtomicUsize,
}

impl ScriptedDetector {
    fn new(responses: Vec<Vec<DetectedFace>>) -> Self {
        Self {
            responses,
            cursor: AtomicUsize::new(0),
        }
    }
}

impl FaceDetector for ScriptedDetector {
    fn detect(&self, _image: &RgbImage) -> face_detailer::Result<Vec<DetectedFace>> {
        let idx = self.cursor.fetch_add(1, Ordering::Relaxed);
        let slot = idx.min(self.responses.len().saturating_sub(1));
        Ok(self.responses[slot].clone())
    }
}

struct MockVlmBackend {
    response: String,
    seen_image_counts: std::sync::Mutex<Vec<usize>>,
    seen_temperatures: std::sync::Mutex<Vec<f32>>,
}

impl MockVlmBackend {
    fn new(response: impl Into<String>) -> Self {
        Self {
            response: response.into(),
            seen_image_counts: std::sync::Mutex::new(Vec::new()),
            seen_temperatures: std::sync::Mutex::new(Vec::new()),
        }
    }
}

impl VlmJudgeBackend for MockVlmBackend {
    fn name(&self) -> &str {
        "mock-qwen2.5-vl-7b"
    }

    fn complete(&self, request: &VlmRequest) -> crate::Result<String> {
        self.seen_image_counts
            .lock()
            .unwrap()
            .push(request.images.len());
        self.seen_temperatures
            .lock()
            .unwrap()
            .push(request.temperature);
        Ok(self.response.clone())
    }
}

// ============================================================================
// Minimal Inline Test Fixtures (No Baked-In Production Corpora)
// ============================================================================

fn sample_image_suite() -> BenchmarkSuite {
    BenchmarkSuite {
        schema_version: 1,
        suite_name: "test_image_suite_v1".to_owned(),
        description: "Minimal inline unit-test image fixture (1 t2i + 1 ref + 1 edit)".to_owned(),
        sources: vec!["test/inline".to_owned()],
        models: Vec::new(),
        items: vec![
            EvalItem {
                id: "test_t2i_01".to_owned(),
                track: EvalTrack::TextToImage,
                category: "counting".to_owned(),
                prompt: "A large blue box with three small yellow boxes on top.".to_owned(),
                prompt_plain: "A large blue box with three small yellow boxes on top.".to_owned(),
                reference: None,
                extra_references: Vec::new(),
                input_image: None,
                input_video: None,
                aspect_ratio: Some("1:1".to_owned()),
                duration_s: None,
                expect_audio: false,
                audio_prompt: None,
                seed: None,
                is_human: false,
                expect_scene_change: false,
                diagnostic_priority: false,
                expected_checks: vec!["1 blue box".to_owned(), "3 yellow boxes".to_owned()],
                dpg_questions: Vec::new(),
                vqa_questions: Vec::new(),
                expected_text: Vec::new(),
                geneval_constraints: Vec::new(),
                source_dataset: "test/inline".to_owned(),
                source_id: "t2i_1".to_owned(),
            },
            EvalItem {
                id: "test_ref_01".to_owned(),
                track: EvalTrack::ReferenceIdentity,
                category: "human_scene".to_owned(),
                prompt: "<ref1> standing in a sunlit desert canyon at golden hour".to_owned(),
                prompt_plain: "The reference person standing in a sunlit desert canyon.".to_owned(),
                reference: Some(ReferenceAsset {
                    path: Some("images/ref/sample_ref.png".to_owned()),
                    url: None,
                    sha256: None,
                    width: None,
                    height: None,
                }),
                extra_references: Vec::new(),
                input_image: Some("images/ref/sample_ref.png".to_owned()),
                input_video: None,
                aspect_ratio: Some("3:4".to_owned()),
                duration_s: None,
                expect_audio: false,
                audio_prompt: None,
                seed: None,
                is_human: true,
                expect_scene_change: true,
                diagnostic_priority: false,
                expected_checks: vec!["sunlit canyon".to_owned()],
                dpg_questions: Vec::new(),
                vqa_questions: Vec::new(),
                expected_text: Vec::new(),
                geneval_constraints: Vec::new(),
                source_dataset: "test/inline".to_owned(),
                source_id: "ref_1".to_owned(),
            },
            EvalItem {
                id: "test_edit_01".to_owned(),
                track: EvalTrack::ImageEdit,
                category: "object_add".to_owned(),
                prompt: "Add a small red hat on <ref1> while keeping everything else unchanged."
                    .to_owned(),
                prompt_plain: "Add a small red hat on the subject without changing the background."
                    .to_owned(),
                reference: Some(ReferenceAsset {
                    path: Some("images/ref/sample_ref.png".to_owned()),
                    url: None,
                    sha256: None,
                    width: None,
                    height: None,
                }),
                extra_references: Vec::new(),
                input_image: Some("images/ref/sample_ref.png".to_owned()),
                input_video: None,
                aspect_ratio: Some("1:1".to_owned()),
                duration_s: None,
                expect_audio: false,
                audio_prompt: None,
                seed: None,
                is_human: false,
                expect_scene_change: false,
                diagnostic_priority: false,
                expected_checks: vec!["red hat added".to_owned()],
                dpg_questions: Vec::new(),
                vqa_questions: Vec::new(),
                expected_text: Vec::new(),
                geneval_constraints: Vec::new(),
                source_dataset: "test/inline".to_owned(),
                source_id: "edit_1".to_owned(),
            },
        ],
    }
}

fn sample_video_suite() -> BenchmarkSuite {
    BenchmarkSuite {
        schema_version: 1,
        suite_name: "test_video_suite_v1".to_owned(),
        description: "Minimal inline unit-test video fixture (AV + I2V + VSR)".to_owned(),
        sources: vec!["test/inline".to_owned()],
        models: Vec::new(),
        items: vec![
            EvalItem {
                id: "test_video_av_01".to_owned(),
                track: EvalTrack::VideoGeneration,
                category: "video_av".to_owned(),
                prompt: "A clear glass pitcher pours sparkling water on a wooden table.".to_owned(),
                prompt_plain: "Sparkling water pouring from a glass pitcher onto a wooden table."
                    .to_owned(),
                reference: None,
                extra_references: Vec::new(),
                input_image: None,
                input_video: None,
                aspect_ratio: Some("16:9".to_owned()),
                duration_s: Some(5),
                expect_audio: true,
                audio_prompt: Some("Crisp liquid pouring and fizzy bubbles.".to_owned()),
                seed: None,
                is_human: false,
                expect_scene_change: false,
                diagnostic_priority: false,
                expected_checks: vec!["pouring physics".to_owned()],
                dpg_questions: Vec::new(),
                vqa_questions: Vec::new(),
                expected_text: Vec::new(),
                geneval_constraints: Vec::new(),
                source_dataset: "test/inline".to_owned(),
                source_id: "vid_av_1".to_owned(),
            },
            EvalItem {
                id: "test_video_i2v_notag".to_owned(),
                track: EvalTrack::VideoGeneration,
                category: "video_i2v".to_owned(),
                prompt: "Gentle desert wind blowing across the foreground.".to_owned(),
                prompt_plain: "Gentle desert wind blowing across the scene.".to_owned(),
                reference: Some(ReferenceAsset {
                    path: Some("images/ref/sample_ref.png".to_owned()),
                    url: None,
                    sha256: None,
                    width: None,
                    height: None,
                }),
                extra_references: Vec::new(),
                input_image: Some("images/ref/sample_ref.png".to_owned()),
                input_video: None,
                aspect_ratio: Some("16:9".to_owned()),
                duration_s: Some(5),
                expect_audio: false,
                audio_prompt: None,
                seed: None,
                is_human: true,
                expect_scene_change: false,
                diagnostic_priority: false,
                expected_checks: vec!["wind motion".to_owned()],
                dpg_questions: Vec::new(),
                vqa_questions: Vec::new(),
                expected_text: Vec::new(),
                geneval_constraints: Vec::new(),
                source_dataset: "test/inline".to_owned(),
                source_id: "vid_i2v_1".to_owned(),
            },
            EvalItem {
                id: "test_video_i2v_tag".to_owned(),
                track: EvalTrack::VideoGeneration,
                category: "video_i2v".to_owned(),
                prompt: "Smooth 360-degree camera orbit around <ref1> on a wooden bench."
                    .to_owned(),
                prompt_plain: "Smooth 360-degree camera orbit around the subject.".to_owned(),
                reference: Some(ReferenceAsset {
                    path: Some("images/ref/sample_ref.png".to_owned()),
                    url: None,
                    sha256: None,
                    width: None,
                    height: None,
                }),
                extra_references: Vec::new(),
                input_image: Some("images/ref/sample_ref.png".to_owned()),
                input_video: None,
                aspect_ratio: Some("16:9".to_owned()),
                duration_s: Some(5),
                expect_audio: false,
                audio_prompt: None,
                seed: None,
                is_human: false,
                expect_scene_change: false,
                diagnostic_priority: false,
                expected_checks: vec!["360 orbit".to_owned()],
                dpg_questions: Vec::new(),
                vqa_questions: Vec::new(),
                expected_text: Vec::new(),
                geneval_constraints: Vec::new(),
                source_dataset: "test/inline".to_owned(),
                source_id: "vid_i2v_2".to_owned(),
            },
            EvalItem {
                id: "test_video_vsr_01".to_owned(),
                track: EvalTrack::VideoGeneration,
                category: "video_vsr".to_owned(),
                prompt: "Upscale street clip.".to_owned(),
                prompt_plain: "Upscale street clip cleanly.".to_owned(),
                reference: None,
                extra_references: Vec::new(),
                input_image: None,
                input_video: Some("videos/sample_lr.mp4".to_owned()),
                aspect_ratio: Some("16:9".to_owned()),
                duration_s: Some(3),
                expect_audio: false,
                audio_prompt: None,
                seed: None,
                is_human: false,
                expect_scene_change: false,
                diagnostic_priority: false,
                expected_checks: vec!["crisp upscale".to_owned()],
                dpg_questions: Vec::new(),
                vqa_questions: Vec::new(),
                expected_text: Vec::new(),
                geneval_constraints: Vec::new(),
                source_dataset: "test/inline".to_owned(),
                source_id: "vid_vsr_1".to_owned(),
            },
        ],
    }
}

// ============================================================================
// 1. Manifest & Catalog Tests
// ============================================================================

#[test]
fn default_catalog_and_benchmark_suite_match_cozy_specs() {
    let catalog = default_model_catalog();
    let primaries = primary_model_names();
    let primary_images = primary_image_model_names();
    let primary_videos = primary_video_model_names();
    assert_eq!(primary_images.len(), 12, "expected 12 primary Cozy image models (11 + hidream-o1)");
    assert_eq!(primary_videos.len(), 6, "expected 6 primary Cozy video/AV/world/VSR models");
    assert_eq!(primaries.len(), 18, "expected 18 total primary Cozy models");
    assert!(catalog.len() >= 26, "expected 18 primary + 8 variant/80GB aliases");

    let hidream = catalog
        .iter()
        .find(|m| m.name == "hidream-o1")
        .expect("hidream-o1 in catalog");
    assert!(hidream.primary);
    assert_eq!(hidream.target, "hidream-o1/generate");
    assert_eq!(hidream.reference_style, ReferenceStyle::Pictures);

    let hidream_turbo = catalog
        .iter()
        .find(|m| m.name == "hidream-o1-turbo")
        .expect("hidream-o1-turbo in catalog");
    assert!(!hidream_turbo.primary);
    assert_eq!(hidream_turbo.target, "hidream-o1/generate_turbo");
    assert_eq!(hidream_turbo.reference_style, ReferenceStyle::Pictures);

    let hunyuan3 = catalog
        .iter()
        .find(|m| m.name == "hunyuan-image-3")
        .expect("hunyuan-image-3 in catalog");
    assert!(!hunyuan3.primary, "hunyuan-image-3 must be non-default (80 GB class)");
    assert_eq!(hunyuan3.target, "hunyuan-image-3/generate_turbo");
    assert_eq!(hunyuan3.reference_style, ReferenceStyle::Pictures);
    assert!(!hunyuan3.supports_megapixels);

    let minimax = catalog
        .iter()
        .find(|m| m.name == "minimax-h3-image")
        .expect("minimax-h3-image in catalog");
    assert_eq!(minimax.prompt_field, "instructions");
    assert_eq!(minimax.megapixels_min, Some(4.0));

    for qwen_name in ["qwen-image-2", "qwen-image-2-turbo"] {
        let qwen = catalog
            .iter()
            .find(|m| m.name == qwen_name)
            .unwrap_or_else(|| panic!("{qwen_name} in catalog"));
        assert!(
            qwen.track_overrides.is_empty(),
            "{qwen_name} must not emit retired keep_unchanged track_overrides"
        );
    }

    let suite = sample_image_suite();
    suite.validate().expect("sample suite validates cleanly");
    assert_eq!(suite.items.len(), 3);
    let counts = suite.counts_by_track();
    assert_eq!(counts[&EvalTrack::TextToImage], 1);
    assert_eq!(counts[&EvalTrack::ReferenceIdentity], 1);
    assert_eq!(counts[&EvalTrack::ImageEdit], 1);

    let video_suite = sample_video_suite();
    video_suite
        .validate()
        .expect("sample video suite validates cleanly");
    assert_eq!(video_suite.items.len(), 4);
    assert_eq!(video_suite.counts_by_track()[&EvalTrack::VideoGeneration], 4);

    // Round-trip save/load and SHA-256 verification
    let dir = tempfile::tempdir().unwrap();
    let manifest_path = dir.path().join("suite.json");
    suite.save_to_path(&manifest_path).unwrap();
    let loaded = BenchmarkSuite::load_from_path(&manifest_path).unwrap();
    assert_eq!(loaded.items.len(), 3);

    let raw_bytes = std::fs::read(&manifest_path).unwrap();
    let expected_hex = hex::encode(Sha256::digest(&raw_bytes));
    verify_file_sha256(&manifest_path, &format!("sha256:{expected_hex}")).unwrap();
    assert!(verify_file_sha256(&manifest_path, "deadbeef").is_err());

    // Model selector resolution
    assert_eq!(resolve_models("all", &catalog).unwrap().len(), 18);
    assert_eq!(resolve_models("all-image", &catalog).unwrap().len(), 12);
    assert_eq!(resolve_models("all-video", &catalog).unwrap().len(), 6);
    assert_eq!(resolve_models("all-variants", &catalog).unwrap().len(), catalog.len());
    assert_eq!(
        resolve_models("qwen-image-2,flux-3-klein", &catalog)
            .unwrap()
            .len(),
        2
    );
    assert!(resolve_models("nonexistent-model", &catalog).is_err());
}

// ============================================================================
// 2. Runner Payload, Command, Guard & Resume Tests
// ============================================================================

#[test]
fn runner_enforces_isolated_project_builds_payloads_and_dry_runs() {
    // Protected path guard
    let bad_err = ensure_isolated_project(Path::new("/home/user/Documents/prod"), "cozy", true)
        .expect_err("Documents must be refused");
    assert!(matches!(bad_err, EvalError::ProtectedProjectPath(_)));

    let dir = tempfile::tempdir().unwrap();
    let ref_img_path = dir.path().join("images/ref/sample_ref.png");
    std::fs::create_dir_all(ref_img_path.parent().unwrap()).unwrap();
    let ref_img = gradient_image(64, 64, 10);
    write_image_rgb(&ref_img_path, &ref_img.data, 64, 64).unwrap();

    let suite = sample_image_suite();
    let ref_item = suite
        .items
        .iter()
        .find(|i| i.track == EvalTrack::ReferenceIdentity)
        .unwrap();
    let edit_item = suite
        .items
        .iter()
        .find(|i| i.track == EvalTrack::ImageEdit)
        .unwrap();
    let catalog = default_model_catalog();

    // MiniMax uses `instructions` and clamps megapixels to >= 4; ReferenceIdentity keeps plain `<ref1>`
    let minimax = catalog.iter().find(|m| m.name == "minimax-h3-image").unwrap();
    let payload = build_request_payload(minimax, ref_item, dir.path(), 42, Some(1.0)).unwrap();
    assert!(payload.get("instructions").is_some());
    assert!(payload.get("prompt").is_none());
    assert_eq!(payload["megapixels"], json!(4.0));
    assert_eq!(payload["references"][0]["name"], json!("ref1"));
    assert!(payload["references"][0].get("role").is_none());

    // Qwen-Image 2.1: ReferenceIdentity emits plain `<ref1>` (no retired `keep_unchanged`), while
    // ImageEdit emits `<edit:ref1>` + `"role": "edit"`.
    let qwen = catalog.iter().find(|m| m.name == "qwen-image-2").unwrap();
    let qwen_ref = build_request_payload(qwen, ref_item, dir.path(), 42, Some(2.0)).unwrap();
    assert!(qwen_ref.get("keep_unchanged").is_none());
    assert!(qwen_ref["prompt"].as_str().unwrap().contains("<ref1>"));
    assert!(!qwen_ref["prompt"].as_str().unwrap().contains("<edit:ref1>"));
    assert!(qwen_ref["references"][0].get("role").is_none());

    let qwen_edit = build_request_payload(qwen, edit_item, dir.path(), 42, Some(2.0)).unwrap();
    assert!(qwen_edit.get("keep_unchanged").is_none());
    assert!(qwen_edit["prompt"].as_str().unwrap().contains("<edit:ref1>"));
    assert_eq!(qwen_edit["references"][0]["role"], json!("edit"));

    // Img2img edit models (`anima`) add img2img `image` + `strength` and emit `<edit:ref1>` + `"role": "edit"`
    let anima = catalog.iter().find(|m| m.name == "anima").unwrap();
    let edit_payload = build_request_payload(anima, edit_item, dir.path(), 99, None).unwrap();
    assert!(edit_payload.get("image").is_some());
    assert_eq!(edit_payload["strength"], json!(0.75));
    assert!(edit_payload["prompt"].as_str().unwrap().contains("<edit:ref1>"));
    assert_eq!(edit_payload["references"][0]["role"], json!("edit"));

    // Base SDXL does not support instruction-based ImageEdit, while still supporting T2I and Ref
    let sdxl = catalog.iter().find(|m| m.name == "sdxl").unwrap();
    assert!(!sdxl.supports_edit);
    assert!(sdxl.supports_item(&suite.items[0]));
    assert!(sdxl.supports_item(ref_item));
    assert!(!sdxl.supports_item(edit_item));
    let sdxl_dry_cfg = RunnerConfig {
        project_dir: dir.path().join("scratch_sdxl"),
        datasets_dir: dir.path().to_path_buf(),
        results_dir: dir.path().join("sdxl_results"),
        dry_run: true,
        ..RunnerConfig::default()
    };
    let all_items: Vec<&EvalItem> = suite.items.iter().collect();
    let sdxl_log = run_suite(
        &[CheckpointTarget::from_model(sdxl.clone())],
        &all_items,
        &sdxl_dry_cfg,
    )
    .unwrap();
    assert_eq!(sdxl_log.total, 2);
    assert!(
        sdxl_log
            .records
            .iter()
            .all(|r| r.track != EvalTrack::ImageEdit),
        "sdxl must skip ImageEdit items cleanly"
    );

    // Plain `Type::Str` models (`hunyuan-image-3`, `hidream-o1`) do NOT parse `<edit:...>` or
    // `"role": "edit"`, so Track 3 ImageEdit must leave `<ref1>` intact without injecting `role`.
    let hy3 = catalog.iter().find(|m| m.name == "hunyuan-image-3").unwrap();
    let hy3_edit = build_request_payload(hy3, edit_item, dir.path(), 99, None).unwrap();
    assert!(!hy3_edit["prompt"].as_str().unwrap().contains("<edit:ref1>"));
    assert!(hy3_edit["pictures"][0].get("role").is_none());

    let hidream = catalog.iter().find(|m| m.name == "hidream-o1").unwrap();
    let hidream_edit = build_request_payload(hidream, edit_item, dir.path(), 99, None).unwrap();
    assert!(hidream_edit["prompt"].as_str().unwrap().contains("<ref1>"));
    assert!(!hidream_edit["prompt"].as_str().unwrap().contains("<edit:ref1>"));
    assert!(hidream_edit["pictures"].is_array());
    assert!(hidream_edit.get("references").is_none());
    assert!(hidream_edit["pictures"][0].get("role").is_none());

    // Command building with --on, --lane, --model, and --lora overrides
    let extra_models = BTreeMap::from([("vae".to_owned(), "org/custom-vae@1.0".to_owned())]);
    let extra_loras = vec!["org/my-lora@step1000:0.8".to_owned()];
    let flux2 = catalog
        .iter()
        .find(|m| m.name == "flux-2-klein-4b")
        .unwrap()
        .clone()
        .with_lora_override("org/style-lora@1.0");
    let cmd = build_cozy_command(
        "cozy",
        &flux2,
        Path::new("/tmp/req.json"),
        Path::new("/tmp/out"),
        Some("h100-pod"),
        Some("fp8"),
        &extra_models,
        &extra_loras,
    );
    assert!(cmd.windows(2).any(|w| w == ["--on", "h100-pod"]));
    assert!(cmd.windows(2).any(|w| w == ["--lane", "fp8"]));
    assert!(cmd.windows(2).any(|w| w == ["--model", "vae=org/custom-vae@1.0"]));
    assert!(cmd
        .windows(2)
        .any(|w| w == ["--model", "model=black-forest-labs/flux-2-klein-4b@0.1.0"]));
    assert!(cmd.windows(2).any(|w| w == ["--lora", "org/style-lora@1.0"]));
    assert!(cmd
        .windows(2)
        .any(|w| w == ["--lora", "org/my-lora@step1000:0.8"]));

    // Target label validation rejects traversal / separators
    assert!(validate_target_label("step_1000").is_ok());
    assert!(validate_target_label("../escape").is_err());
    assert!(validate_target_label("a/b").is_err());
    assert!(validate_target_label("").is_err());

    // Dry-run suite execution with relative results_dir & relative cozy_bin produces absolute paths
    let targets = vec![CheckpointTarget::from_model(flux2)];
    let cfg = RunnerConfig {
        cozy_bin: "./bin/cozy".to_owned(),
        project_dir: dir.path().join("scratch_proj"),
        datasets_dir: dir.path().to_path_buf(),
        results_dir: std::path::PathBuf::from("rel_eval_results"),
        dry_run: true,
        ..RunnerConfig::default()
    };
    let log = run_suite(&targets, &[ref_item], &cfg).unwrap();
    assert_eq!(log.total, 1);
    assert_eq!(log.records[0].status, RunStatus::DryRun);
    assert!(
        Path::new(&log.records[0].cmd[0]).is_absolute(),
        "relative cozy_bin with separator must be absolutized: {:?}",
        log.records[0].cmd[0]
    );
    let input_idx = log.records[0]
        .cmd
        .iter()
        .position(|a| a == "--input")
        .unwrap();
    assert!(
        Path::new(&log.records[0].cmd[input_idx + 1]).is_absolute(),
        "relative req_path must be absolutized before --input: {:?}",
        log.records[0].cmd[input_idx + 1]
    );
}

#[cfg(unix)]
#[test]
fn runner_drains_large_stdout_and_stderr_without_pipe_deadlock_and_guards_missing_protected_leaf() {
    use std::time::Duration;

    // 1. >128 KiB stdout + >128 KiB stderr simultaneously must complete cleanly without deadlock
    let dir = tempfile::tempdir().unwrap();
    let argv = vec![
        "sh".to_owned(),
        "-c".to_owned(),
        "head -c 163840 /dev/zero | tr '\\0' 'A'; head -c 163840 /dev/zero | tr '\\0' 'B' >&2"
            .to_owned(),
    ];
    let (code, stdout, stderr, timed_out) =
        run_command_with_timeout(&argv, dir.path(), Duration::from_secs(10)).unwrap();
    assert!(!timed_out);
    assert_eq!(code, Some(0));
    assert_eq!(stdout.len(), 163_840);
    assert_eq!(stderr.len(), 163_840);

    // 2. Non-existent nested leaf under a symlink pointing to a protected directory must be refused
    let protected_real = dir.path().join("Documents");
    std::fs::create_dir_all(&protected_real).unwrap();
    let link = dir.path().join("innocent_alias");
    std::os::unix::fs::symlink(&protected_real, &link).unwrap();
    let missing_leaf = link.join("new_sub/proj");
    let err = ensure_isolated_project(&missing_leaf, "cozy", true)
        .expect_err("symlinked non-existent leaf inside Documents must be refused");
    assert!(matches!(err, EvalError::ProtectedProjectPath(_)));
}

// ============================================================================
// 3. SSIM, MS-SSIM, Verbatim-Copy Detector & MetricRegistry Lane Tests
// ============================================================================

#[test]
fn ssim_ms_ssim_and_verbatim_copy_detector_catch_collapse_and_allow_genuine_scenes() {
    let ref_img = checkerboard_image(128, 128, 4, [235, 55, 35], [20, 45, 110]);
    let same = ref_img.clone();
    let distinct = gradient_image(128, 128, 77);

    // Identical images
    assert!((compute_ssim_luma(&ref_img, &same, 8).unwrap() - 1.0).abs() < 1e-6);
    assert!((compute_ssim_rgb(&ref_img, &same, 8).unwrap() - 1.0).abs() < 1e-6);
    assert!((compute_ms_ssim_luma(&ref_img, &same, 8).unwrap() - 1.0).abs() < 1e-6);
    assert!((compute_psnr(&ref_img, &same).unwrap() - 99.0).abs() < 1e-6);
    assert!(edge_preservation_diff(&ref_img, &same).unwrap() < 1e-6);

    // Distinct images
    assert!(compute_ssim_luma(&ref_img, &distinct, 8).unwrap() < 0.35);
    assert!(edge_preservation_diff(&ref_img, &distinct).unwrap() > 0.30);

    let cfg = CopyPasteConfig {
        compare_size: 128,
        ..CopyPasteConfig::default()
    };

    // Exact copy -> SSIM ~1.0, frac_changed == 0.0
    let cp_exact = compute_copy_paste_report(&ref_img, &same, &cfg).unwrap();
    assert!(cp_exact.ssim_luma > 0.999);
    assert_eq!(cp_exact.frac_changed, 0.0);

    // Slightly shifted brightness copy -> still very high SSIM, small norm_l1
    let mut slight = ref_img.clone();
    for px in &mut slight.data {
        *px = px.saturating_add(4);
    }
    let cp_slight = compute_copy_paste_report(&ref_img, &slight, &cfg).unwrap();
    assert!(cp_slight.ssim_luma > 0.95);
    assert!(cp_slight.norm_l1 < 0.03);

    // Genuinely new scene -> low SSIM, high frac_changed
    let cp_distinct = compute_copy_paste_report(&ref_img, &distinct, &cfg).unwrap();
    assert!(cp_distinct.ssim_luma < 0.35);
    assert!(cp_distinct.frac_changed > 0.50);

    // Local edit prompt + modified top-left patch (~15% pixels changed)
    let mut edited = ref_img.clone();
    for y in 0..50 {
        for x in 0..50 {
            let i = (y * 128 + x) * 3;
            edited.data[i] = 240;
            edited.data[i + 1] = 240;
            edited.data[i + 2] = 20;
        }
    }
    let edit_ok = compute_copy_paste_report(&ref_img, &edited, &cfg).unwrap();
    assert!(edit_ok.frac_changed > 0.05 && edit_ok.frac_changed < 0.30);

    // Degenerate blank frame detection
    let blank = solid_image(64, 64, [0, 0, 0]);
    let blank_stats = compute_image_signal_stats(&blank).unwrap();
    assert!(blank_stats.is_degenerate);
    let healthy_stats = compute_image_signal_stats(&ref_img).unwrap();
    assert!(!healthy_stats.is_degenerate);

    // MetricRegistry lane enforcement: ssim_parity allowed in PairedParity, refused in QualityBenchmark!
    let reg = MetricRegistry::with_builtin_cpu_metrics();
    let suite = sample_image_suite();
    let item = &suite.items[1]; // ref_01
    let parity_in = MetricInput {
        item,
        output: &same,
        reference: Some(&ref_img),
        lane: EvalLane::PairedParity,
        output_path: None,
        reference_path: None,
    };
    let ssim_out = reg
        .evaluate_named("ssim_parity", &parity_in)
        .unwrap()
        .expect("ssim_parity returns output in PairedParity");
    assert!((ssim_out.value - 1.0).abs() < 1e-4);

    let quality_in = MetricInput {
        lane: EvalLane::QualityBenchmark,
        ..parity_in
    };
    let err = reg
        .evaluate_named("ssim_parity", &quality_in)
        .expect_err("ssim_parity MUST be refused in QualityBenchmark lane");
    assert!(matches!(err, EvalError::LaneViolation { .. }));
}

// ============================================================================
// 4. Native FaceID Pipeline Tests (YuNet + Umeyama + ArcFace on Strassen CPU)
// ============================================================================

#[test]
fn native_face_id_pipeline_detect_align_embed_cosine_end_to_end() {
    let engine = Engine::cpu(SmArch::Sm90);
    let yunet_cfg = YuNetConfig::yunet_n();
    let arcface_cfg = ArcFaceConfig::tiny();
    let align_size = arcface_cfg.input_size;

    // 1. Verify full NativeFaceIdScorer (real YuNet + real Umeyama + real ArcFaceResNet) loads
    //    and runs cleanly on CPU with synthetic Strassen weights (zero downloads needed).
    let yunet_wl = WeightLoader::synthetic_on(engine.clone(), QuantLane::Bf16, 11);
    let arcface_wl = WeightLoader::synthetic_on(engine.clone(), QuantLane::Bf16, 22);
    let native_scorer = NativeFaceIdScorer::from_strassen_weights(
        &yunet_wl,
        yunet_cfg,
        &arcface_wl,
        arcface_cfg.clone(),
        engine.clone(),
    )
    .expect("construct NativeFaceIdScorer from synthetic Strassen weights");

    let img_a = gradient_image(128, 128, 15);
    let native_res = native_scorer.score_pair(&img_a, &img_a);
    assert!(
        matches!(
            native_res.status,
            FaceIdStatus::Scored
                | FaceIdStatus::MissingFaceInRef
                | FaceIdStatus::MissingFaceInOutput
        ),
        "native YuNet+ArcFace pipeline must run without error, got {:?}",
        native_res.status
    );

    // 2. Verify exact detect -> Umeyama 5-point warp -> Strassen ArcFace embed -> cosine score
    //    using real ArcFaceEmbedder + ScriptedDetector so detections are deterministic.
    let arcface_model =
        ArcFaceResNet::from_loader(&arcface_wl, arcface_cfg).expect("build tiny ArcFace");
    let arcface_embedder = ArcFaceEmbedder::new(arcface_model, engine);
    let face = make_face(64.0, 64.0, 60.0, 72.0, 0.99);

    let det_same = ScriptedDetector::new(vec![vec![face.clone()], vec![face.clone()]]);
    let scorer_same = FaceIdScorer::new(det_same, arcface_embedder.clone()).with_align_size(align_size);
    let score_same = scorer_same.score_pair(&img_a, &img_a);
    assert_eq!(score_same.status, FaceIdStatus::Scored);
    assert!(
        score_same.similarity.unwrap() > 0.999,
        "identical face must yield cosine ~1.0, got {:?}",
        score_same.similarity
    );

    // Missing face in output -> FaceIdStatus::MissingFaceInOutput
    let det_missing = ScriptedDetector::new(vec![vec![face.clone()], vec![]]);
    let scorer_missing =
        FaceIdScorer::new(det_missing, arcface_embedder.clone()).with_align_size(align_size);
    let score_missing = scorer_missing.score_pair(&img_a, &img_a);
    assert_eq!(score_missing.status, FaceIdStatus::MissingFaceInOutput);
    assert!(score_missing.similarity.is_none());

    // Multi-face Hungarian matching path (2 faces in ref & 2 faces in out)
    let f1 = make_face(36.0, 64.0, 44.0, 52.0, 0.98);
    let f2 = make_face(92.0, 64.0, 44.0, 52.0, 0.96);
    let det_multi = ScriptedDetector::new(vec![vec![f1.clone(), f2.clone()], vec![f2, f1]]);
    let scorer_multi = FaceIdScorer::new(det_multi, arcface_embedder).with_align_size(align_size);
    let score_multi = scorer_multi.score_pair(&img_a, &img_a);
    assert_eq!(score_multi.status, FaceIdStatus::Scored);
    assert_eq!(score_multi.ref_faces_detected, 2);
    assert_eq!(score_multi.out_faces_detected, 2);
    assert_eq!(score_multi.matched_pairs.len(), 2);
    assert!(score_multi.similarity.unwrap() > 0.99);

    // Multi-face dimension mismatch / NaN embedding returns FaceIdStatus::Error (never Scored(0.0))
    struct BadEmbedder {
        call: AtomicUsize,
    }
    impl face_detailer::FaceEmbedder for BadEmbedder {
        fn embed(
            &self,
            _crop: &RgbImage,
            _face: &DetectedFace,
        ) -> face_detailer::Result<Vec<f32>> {
            let n = self.call.fetch_add(1, Ordering::Relaxed);
            if n < 2 {
                Ok(vec![1.0, 0.0, 0.0])
            } else {
                Ok(vec![1.0, 0.0]) // mismatched dimension -> matcher error!
            }
        }
    }
    let f1 = make_face(36.0, 64.0, 44.0, 52.0, 0.98);
    let f2 = make_face(92.0, 64.0, 44.0, 52.0, 0.96);
    let det_bad = ScriptedDetector::new(vec![vec![f1.clone(), f2.clone()], vec![f1, f2]]);
    let scorer_bad = FaceIdScorer::new(
        det_bad,
        BadEmbedder {
            call: AtomicUsize::new(0),
        },
    );
    let score_bad = scorer_bad.score_pair(&img_a, &img_a);
    assert!(
        matches!(score_bad.status, FaceIdStatus::Error(_)),
        "mismatched multi-face embeddings must return FaceIdStatus::Error, got {:?}",
        score_bad.status
    );
    assert!(score_bad.similarity.is_none());
}

// ============================================================================
// 5. VIEScore VLM Judge, `<think>`/JSON Parser & Live `cozy-llama` IPC Tests
// ============================================================================

#[test]
fn viescore_rubrics_think_stripping_json_parsing_and_mock_backend() {
    // 1. Prompt rubrics across all 4 tracks
    let suite = sample_image_suite();
    let mut t2i = suite.items[0].clone();
    t2i.dpg_questions.push(DpgQuestion {
        id: "q1".to_owned(),
        question: "Are there three small yellow boxes?".to_owned(),
        parent_ids: Vec::new(),
        expected: Some("yes".to_owned()),
    });
    let p_t2i = build_viescore_prompt(&t2i);
    assert!(p_t2i.contains("Are there three small yellow boxes?"));
    assert!(p_t2i.contains("VIEScore rubric"));

    let ref_item = &suite.items[1];
    let p_ref = build_viescore_prompt(ref_item);
    assert!(p_ref.contains("CRITICAL FAILURE RULE"));
    assert!(p_ref.contains("Image 1: The INPUT REFERENCE"));

    let edit_item = &suite.items[2];
    let p_edit = build_viescore_prompt(edit_item);
    assert!(p_edit.contains("Image 2: The EDITED output"));

    let video_item = EvalItem {
        track: EvalTrack::VideoGeneration,
        ..t2i.clone()
    };
    assert!(build_viescore_prompt(&video_item).contains("video-generation evaluator"));

    // 2. `<think>...</think>` stripping (even with fake braces inside `<think>`!)
    let raw_think = "<think>Let me analyze {not: valid json} carefully... SC=2? No, looks great.</think>\n\
        ```json\n{\"SC\": 9, \"PQ\": 8.5, \"copy_paste_detected\": false, \"rationale\": \"Exact match.\"}\n```";
    assert!(!strip_think_blocks(raw_think).contains("<think>"));
    let parsed = parse_viescore_response(raw_think).unwrap();
    assert_eq!(parsed.sc, 9.0);
    assert_eq!(parsed.pq, Some(8.5));
    assert_eq!(parsed.overall, 9.0);
    assert!(!parsed.copy_paste_detected);
    assert_eq!(parsed.rationale, "Exact match.");

    // 3. Clamping & copy-paste detection flag
    let clamped = parse_viescore_response(
        r#"{"SC": 12.5, "PQ": -3.0, "copy_paste_detected": true, "rationale": "Copied."}"#,
    )
    .unwrap();
    assert_eq!(clamped.sc, 10.0);
    assert_eq!(clamped.pq, Some(0.0));
    assert_eq!(clamped.overall, 10.0);
    assert!(clamped.copy_paste_detected);

    // 4. Invalid payload returns error; preamble with `{ref1}` before valid JSON succeeds!
    assert!(parse_viescore_response("no json here at all").is_err());
    let preamble = r#"Evaluating subject {ref1} against target prompt: {"SC": 7.5, "PQ": 8.0, "copy_paste_detected": false, "rationale": "Good subject match."}"#;
    let parsed_preamble = parse_viescore_response(preamble).unwrap();
    assert_eq!(parsed_preamble.sc, 7.5);
    assert_eq!(parsed_preamble.pq, Some(8.0));
    assert_eq!(parsed_preamble.rationale, "Good subject match.");

    // 4b. `read_reply` fails immediately on `{"reply":"","ok":false}` error frame instead of hanging
    let mut err_buf = Vec::new();
    executor_api::write_frame(
        &mut err_buf,
        &json!({ "reply": "", "ok": false, "code": "protocol_error", "detail": "bad frame" }),
    )
    .unwrap();
    let mut cursor = std::io::Cursor::new(err_buf);
    let reply_err = read_reply(&mut cursor, "hello").expect_err("empty-reply error frame must fail");
    assert!(reply_err.to_string().contains("protocol_error"));

    // 5. VieScoreJudge deterministic temperature=0.0 and 2-image ordering on Ref track
    let mock = MockVlmBackend::new(
        r#"{"SC": 8.5, "PQ": 9.0, "copy_paste_detected": false, "rationale": "Strong identity and desert scene."}"#,
    );
    let judge = VieScoreJudge::new(mock);
    let img1 = gradient_image(64, 64, 1);
    let img2 = gradient_image(64, 64, 50);
    let score = judge.judge_item(ref_item, &img2, Some(&img1)).unwrap();
    assert_eq!(score.sc, 8.5);
    assert_eq!(score.pq, Some(9.0));
}

#[cfg(unix)]
#[test]
fn cozy_llama_ipc_judge_speaks_executor_api_multimodal_protocol() {
    use std::io::BufReader;
    use std::os::unix::net::UnixListener;
    use std::thread;

    use executor_api::{Command, Frame, read_frame, write_frame};

    use crate::metrics::vlm_judge::CozyLlamaJudge;

    let dir = tempfile::tempdir().unwrap();
    let sock_path = dir.path().join("mock_llama.sock");
    let listener = UnixListener::bind(&sock_path).expect("bind mock cozy-llama IPC listener");

    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept client");
        let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));

        let recv_cmd = |r: &mut BufReader<_>| -> Command {
            let raw = read_frame(r).unwrap().expect("command frame");
            Command::decode(&raw).expect("decode command")
        };

        let hello = recv_cmd(&mut reader);
        assert!(matches!(hello, Command::Hello));
        write_frame(
            &mut stream,
            &Frame {
                reply: "hello".into(),
                ok: true,
                ..Frame::default()
            },
        )
        .unwrap();

        let start = recv_cmd(&mut reader);
        assert!(matches!(start, Command::Start(_)));
        write_frame(
            &mut stream,
            &Frame {
                reply: "start".into(),
                ok: true,
                ..Frame::default()
            },
        )
        .unwrap();

        let prep = recv_cmd(&mut reader);
        let Command::PrepareRequest(pr) = prep else {
            panic!("expected PrepareRequest");
        };
        assert_eq!(pr.entrypoint, "generate");
        assert_eq!(pr.payload.0["temperature"], json!(0.0));
        assert_eq!(pr.payload.0["seed"], json!(0));
        assert_eq!(pr.payload.0["images"].as_array().unwrap().len(), 2);
        let prompt_str = pr.payload.0["prompt"].as_str().unwrap();
        assert!(
            prompt_str.starts_with("<|im_start|>user\n<__media__><__media__>"),
            "expected ChatML user turn with 2 <__media__> markers, got: {prompt_str}"
        );
        assert!(
            prompt_str.ends_with("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"),
            "expected ChatML non-thinking assistant suffix, got: {prompt_str}"
        );
        assert_eq!(
            pr.payload.0["stop"],
            json!(["<|im_end|>", "<|endoftext|>"])
        );
        write_frame(
            &mut stream,
            &Frame {
                reply: "prepare_request".into(),
                ok: true,
                request_id: pr.request_id,
                ..Frame::default()
            },
        )
        .unwrap();

        let invoke = recv_cmd(&mut reader);
        let Command::Invoke(inv) = invoke else {
            panic!("expected Invoke");
        };
        // Stream exact `crates/llm/src/server.rs::send_text_delta` wire JSON!
        write_frame(
            &mut stream,
            &json!({
                "event": "progress",
                "request_id": inv.request_id,
                "kind": "text",
                "text": {
                    "output": "text",
                    "index": 0,
                    "delta": r#"<think>checking</think>{"SC": 8.0, "PQ": 9.0, "copy_paste_detected": false, "rationale": "IPC ok"}"#,
                }
            }),
        )
        .unwrap();
        write_frame(
            &mut stream,
            &Frame {
                reply: "invoke".into(),
                ok: true,
                request_id: inv.request_id,
                ..Frame::default()
            },
        )
        .unwrap();
    });

    let judge = VieScoreJudge::new(CozyLlamaJudge::from_ipc(&sock_path, "cpu"));
    let ref_item = &sample_image_suite().items[1];
    let img = gradient_image(32, 32, 7);
    let score = judge.judge_item(ref_item, &img, Some(&img)).unwrap();
    server.join().unwrap();

    assert_eq!(score.sc, 8.0);
    assert_eq!(score.pq, Some(9.0));
    assert_eq!(score.rationale, "IPC ok");
}

#[cfg(unix)]
#[test]
fn vlm_judge_ipc_loads_snapshot_accepts_reused_and_reads_result_document() {
    use std::io::BufReader;
    use std::os::unix::net::UnixListener;
    use std::thread;

    use executor_api::{Command, Frame, RESULT_DOCUMENT, read_frame, write_frame};

    let dir = tempfile::tempdir().unwrap();
    let sock_path = dir.path().join("mock_llama_snapshot.sock");
    let listener = UnixListener::bind(&sock_path).expect("bind mock cozy-llama IPC listener");

    let expected_snapshot = "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let expected_store = "/var/lib/tensorfs";
    let expected_component = "model";

    let server = thread::spawn(move || {
        // Serve 2 sequential connections:
        // 1) Load returns `reused: false` and invokes via `<spool>/result.canonical` (no deltas).
        // 2) Load returns `reused: true, weights_reused: true` and fails invoke via `outcome`.
        for attempt in 0..2 {
            let (mut stream, _) = listener.accept().expect("accept client");
            let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));

            let recv_cmd = |r: &mut BufReader<_>| -> Command {
                let raw = read_frame(r).unwrap().expect("command frame");
                Command::decode(&raw).expect("decode command")
            };

            assert!(matches!(recv_cmd(&mut reader), Command::Hello));
            write_frame(
                &mut stream,
                &json!({"reply": "hello", "ok": true}),
            )
            .unwrap();

            assert!(matches!(recv_cmd(&mut reader), Command::Start(_)));
            write_frame(
                &mut stream,
                &json!({"reply": "start", "ok": true}),
            )
            .unwrap();

            let Command::Load(load) = recv_cmd(&mut reader) else {
                panic!("expected Load on attempt {attempt}");
            };
            assert_eq!(load.construction, "default");
            assert_eq!(load.devices, "cuda:0");
            assert_eq!(load.models.len(), 1);
            assert_eq!(load.models[0].model_class, "CozyLlama");
            assert_eq!(load.models[0].snapshot, expected_snapshot);
            assert_eq!(load.models[0].store, expected_store);
            assert_eq!(load.models[0].components, vec![expected_component.to_owned()]);
            write_frame(
                &mut stream,
                &json!({
                    "reply": "load",
                    "ok": true,
                    "reused": attempt == 1,
                    "weights_reused": attempt == 1,
                    "weights_fingerprint": "sha256:deadbeef",
                }),
            )
            .unwrap();

            let Command::PrepareRequest(pr) = recv_cmd(&mut reader) else {
                panic!("expected PrepareRequest on attempt {attempt}");
            };
            assert_eq!(pr.entrypoint, "generate");
            assert_eq!(pr.payload.0["mode"], json!("generate"));
            assert_eq!(pr.payload.0["images"].as_array().unwrap().len(), 1);
            assert_eq!(pr.payload.0["images"][0]["id"], json!("output"));
            assert_eq!(pr.payload.0["images"][0]["width"], json!(32));
            assert_eq!(pr.payload.0["images"][0]["height"], json!(32));
            assert!(
                pr.payload.0["prompt"]
                    .as_str()
                    .unwrap()
                    .starts_with("<|im_start|>user\n<__media__>")
            );
            write_frame(
                &mut stream,
                &Frame {
                    reply: "prepare_request".into(),
                    ok: true,
                    request_id: pr.request_id,
                    ..Frame::default()
                },
            )
            .unwrap();

            let Command::Invoke(inv) = recv_cmd(&mut reader) else {
                panic!("expected Invoke on attempt {attempt}");
            };
            if attempt == 0 {
                // Write canonical result document without emitting text deltas.
                std::fs::write(
                    inv.spool.join(RESULT_DOCUMENT),
                    serde_json::to_vec(&json!({
                        "text": r#"{"SC": 9.5, "PQ": 8.5, "copy_paste_detected": false, "rationale": "from result.canonical"}"#,
                        "finish_reason": "stop",
                    }))
                    .unwrap(),
                )
                .unwrap();
                write_frame(
                    &mut stream,
                    &json!({
                        "reply": "invoke",
                        "ok": true,
                        "request_id": inv.request_id,
                        "quiescent": true,
                        "outcome": { "terminal": "succeeded" },
                    }),
                )
                .unwrap();
            } else {
                // Simulate exact `crates/llm/src/server.rs::invoke_failure` envelope.
                write_frame(
                    &mut stream,
                    &json!({
                        "reply": "invoke",
                        "ok": false,
                        "request_id": inv.request_id,
                        "quiescent": true,
                        "outcome": {
                            "terminal": "failed",
                            "origin": "runtime",
                            "code": "llama_generate_failed",
                            "message": "context limit exceeded",
                        },
                    }),
                )
                .unwrap();
            }
        }
    });

    let judge = VieScoreJudge::new(CozyLlamaJudge::from_ipc(&sock_path, "cuda:0").with_ipc_model(
        Some(PathBuf::from(expected_snapshot)),
        Some(PathBuf::from(expected_store)),
        Some(expected_component.to_owned()),
    ));
    let t2i_item = &sample_image_suite().items[0];
    let img = gradient_image(32, 32, 3);

    // Attempt 1: Load (`reused: false`) + `result.canonical` fallback succeeds.
    let score = judge.judge_item(t2i_item, &img, None).unwrap();
    assert_eq!(score.sc, 9.5);
    assert_eq!(score.pq, Some(8.5));
    assert_eq!(score.rationale, "from result.canonical");

    // Attempt 2: Load (`reused: true`) succeeds, and invoke `outcome` error details surface cleanly.
    let err = judge.judge_item(t2i_item, &img, None).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("llama_generate_failed") && msg.contains("context limit exceeded"),
        "expected outcome code & message in error, got: {msg}"
    );

    server.join().unwrap();
}

#[test]
fn format_ipc_vlm_chat_prompt_wraps_plain_and_preserves_preformatted() {
    let wrapped = format_ipc_vlm_chat_prompt("Score this <__media__> image", 2);
    assert_eq!(
        wrapped,
        "<|im_start|>user\n<__media__><__media__>Score this  image<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );
    assert_eq!(wrapped.matches("<__media__>").count(), 2);

    let custom = "<|im_start|>user\n<__media__>custom<|im_end|>\n<|im_start|>assistant\n";
    assert_eq!(format_ipc_vlm_chat_prompt(custom, 1), custom);
}

// ============================================================================
// 6. Similarity & Mode-Collapse Diversity Tests
// ============================================================================

#[test]
fn similarity_metrics_and_mode_collapse_diversity_detection() {
    assert!((cosine_similarity_f64(&[1.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-9);
    assert!(cosine_similarity_f64(&[1.0, 0.0], &[0.0, 1.0]).abs() < 1e-9);
    // NaN / Inf / overflow inputs return 0.0 safely instead of propagating NaN
    assert_eq!(cosine_similarity_f64(&[f64::NAN, 1.0], &[1.0, 1.0]), 0.0);
    assert_eq!(
        cosine_similarity_f64(&[f64::INFINITY, 1.0], &[1.0, 1.0]),
        0.0
    );
    assert_eq!(cosine_similarity_f64(&[1e308, 1e308], &[1e308, 1e308]), 0.0);

    let a = gradient_image(64, 64, 0);
    let b = checkerboard_image(64, 64, 8, [240, 20, 20], [10, 220, 40]);
    let c = checkerboard_image(64, 64, 16, [20, 30, 240], [230, 220, 30]);

    assert!((rgb_histogram_similarity(&a, &a, 32) - 1.0).abs() < 1e-9);
    assert_eq!(dhash_64(&a).unwrap(), dhash_64(&a).unwrap());
    assert!((perceptual_hash_similarity(&a, &a).unwrap() - 1.0).abs() < 1e-9);

    let scorer = ColorHistogramScorer::default();
    assert!((scorer.score_subject_pair(&a, &a).unwrap() - 1.0).abs() < 1e-4);

    // Identical images -> mode collapse suspected!
    let collapsed = compute_set_diversity(&[&a, &a, &a]).unwrap();
    assert!(collapsed.mode_collapse_suspected);
    assert!(collapsed.diversity_score < 0.01);

    // Visually distinct images -> healthy diversity!
    let diverse = compute_set_diversity(&[&a, &b, &c]).unwrap();
    assert!(!diverse.mode_collapse_suspected);
    assert!(diverse.diversity_score > 0.25);
}

// ============================================================================
// 7. Validity Gating, Null Controls, Regression Compare & Trajectory Tests
// ============================================================================

fn make_scored_item(
    model: &str,
    track: EvalTrack,
    id: &str,
    sc: f64,
    pq: f64,
    face_sim: Option<f64>,
    copy_paste: bool,
) -> ItemEvalScore {
    let mut row = ItemEvalScore {
        model: model.to_owned(),
        track,
        item_id: id.to_owned(),
        category: "test".to_owned(),
        is_human: face_sim.is_some(),
        expect_scene_change: track == EvalTrack::ReferenceIdentity,
        status: "ok".to_owned(),
        elapsed_s: Some(3.2),
        output_image: None,
        output_video: None,
        input_image: None,
        signal: None,
        video: None,
        copy_paste: None,
        face_id: face_sim.map(|s| crate::metrics::face_id::FaceIdScore {
            similarity: Some(s),
            ref_faces_detected: 1,
            out_faces_detected: 1,
            status: FaceIdStatus::Scored,
            matched_pairs: Vec::new(),
        }),
        vlm: Some(VieScore {
            sc,
            pq: Some(pq),
            overall: ((sc * pq).sqrt() * 100.0).round() / 100.0,
            copy_paste_detected: copy_paste,
            rationale: "test".to_owned(),
            raw_response: String::new(),
        }),
        subject_sim: Some(0.82),
        image_text_sim: Some(0.31),
        clip_i_sim: None,
        dinov2_i: None,
        dinov2_subject_consistency: None,
        dpg: None,
        ocr: None,
        geneval: None,
        extra_metrics: BTreeMap::new(),
        failure_flags: Vec::new(),
    };
    row.compute_failure_flags(&GateThresholds::default());
    row
}

#[test]
fn validity_gating_null_controls_regression_compare_and_training_trajectory() {
    // Lane refusal on trajectory-perturbing changes
    assert!(validate_lane_for_changes(EvalLane::PairedParity, &[ChangeKind::PostLatent]).is_ok());
    assert!(matches!(
        validate_lane_for_changes(EvalLane::PairedParity, &[ChangeKind::WeightQuantization]),
        Err(EvalError::LaneViolation { .. })
    ));
    assert!(
        validate_lane_for_changes(EvalLane::QualityBenchmark, &[ChangeKind::WeightQuantization])
            .is_ok()
    );

    // MetricStats
    let stats = MetricStats::from_values(&[1.0, 2.0, 3.0, 4.0, 10.0]).unwrap();
    assert_eq!(stats.count, 5);
    assert_eq!(stats.median, 3.0);
    assert_eq!(stats.mean, 4.0);
    assert_eq!(stats.min, 1.0);
    assert_eq!(stats.max, 10.0);

    // Protocol digest determinism
    let mut p_base = EvalProtocol::new(
        "suite_v1",
        EvalLane::QualityBenchmark,
        vec![ChangeKind::NewWeights],
        42,
    );
    p_base.git_sha = "abc1234".to_owned();
    let d1 = p_base.canonical_digest().unwrap();
    let d2 = p_base.canonical_digest().unwrap();
    assert_eq!(d1, d2);
    assert!(d1.starts_with("sha256:"));

    // Build baseline (healthy) and candidate (regressed with verbatim copy)
    let base_items = vec![
        make_scored_item("flux-3-klein", EvalTrack::TextToImage, "t2i_01", 8.5, 9.0, None, false),
        make_scored_item("flux-3-klein", EvalTrack::ReferenceIdentity, "ref_01", 8.0, 8.5, Some(0.78), false),
    ];
    let cand_items = vec![
        make_scored_item("flux-3-klein", EvalTrack::TextToImage, "t2i_01", 6.5, 7.0, None, false),
        make_scored_item("flux-3-klein", EvalTrack::ReferenceIdentity, "ref_01", 1.0, 8.0, Some(0.60), true),
    ];

    let models = vec!["flux-3-klein".to_owned()];
    let tracks = vec![EvalTrack::TextToImage, EvalTrack::ReferenceIdentity];
    let thresholds = GateThresholds::default();

    let base_agg = aggregate_report(&base_items, &models, &BTreeMap::new());
    let base_gate = evaluate_gate(&p_base, &base_agg, &thresholds, None).unwrap();
    assert_eq!(base_gate.verdict, Verdict::Pass);

    let cand_agg = aggregate_report(&cand_items, &models, &BTreeMap::new());
    let cand_gate = evaluate_gate(&p_base, &cand_agg, &thresholds, None).unwrap();
    assert_eq!(cand_gate.verdict, Verdict::Fail);

    // Null control caps verdict at INDETERMINATE when zero-change noise exceeds budget
    let nc_proto = EvalProtocol::new("suite_v1", EvalLane::QualityBenchmark, vec![ChangeKind::SeedOnly], 42);
    let nc = measure_null_control(&base_items, &cand_items, &nc_proto, 0.5, 0.05).unwrap();
    assert!(nc.disregarded_checks.contains(&"vlm_overall".to_owned()));
    let capped_gate = evaluate_gate(&p_base, &base_agg, &thresholds, Some(&nc)).unwrap();
    assert_eq!(capped_gate.verdict, Verdict::Indeterminate);

    // Empty null control (0 matched items) MUST cap verdict at INDETERMINATE (never vacuous PASS)
    let empty_nc = measure_null_control(&[], &[], &nc_proto, 0.5, 0.05).unwrap();
    assert_eq!(empty_nc.sample_count, 0);
    let empty_nc_gate = evaluate_gate(&p_base, &base_agg, &thresholds, Some(&empty_nc)).unwrap();
    assert_eq!(empty_nc_gate.verdict, Verdict::Indeterminate);

    // Non-finite (NaN) null-control score MUST be refused explicitly
    let mut nan_items = base_items.clone();
    nan_items[0].vlm.as_mut().unwrap().overall = f64::NAN;
    assert!(measure_null_control(&base_items, &nan_items, &nc_proto, 0.5, 0.05).is_err());

    // Baseline vs candidate report comparison + protocol drift warning + JSON persistence + Markdown rendering
    let base_report = EvalReport::build(
        p_base.clone(),
        models.clone(),
        tracks.clone(),
        base_agg,
        base_gate,
        base_items,
    )
    .unwrap();
    let mut p_cand = p_base;
    p_cand.vlm_judge = "http:other-judge".to_owned();
    let cand_report = EvalReport::build(
        p_cand,
        models,
        tracks,
        cand_agg,
        cand_gate,
        cand_items,
    )
    .unwrap();

    let cmp = compare_reports(&base_report, &cand_report, &ComparisonConfig::default()).unwrap();
    assert_eq!(cmp.verdict, Verdict::Fail);
    assert!(!cmp.regressions.is_empty());
    assert!(
        cmp.warnings.iter().any(|w| w.contains("VLM judge drift")),
        "expected VLM judge drift warning, got {:?}",
        cmp.warnings
    );

    let dir = tempfile::tempdir().unwrap();
    let report_path = dir.path().join("scores.json");
    save_json_report(&cand_report, &report_path).unwrap();
    let reloaded = load_json_report(&report_path).unwrap();
    assert_eq!(reloaded.protocol_digest, cand_report.protocol_digest);

    let md_scorecard = render_markdown_scorecard(&cand_report);
    assert!(md_scorecard.contains("Overall Leaderboard"));
    assert!(md_scorecard.contains("Verbatim-Copy / Ignored-Edit Warnings"));
    assert!(md_scorecard.contains("ref_01"));

    let md_cmp = render_comparison_markdown(&cmp);
    assert!(md_cmp.contains("Regressions"));
    assert!(md_cmp.contains("FAIL") || md_cmp.contains("Fail"));

    // Multi-checkpoint fine-tuning / LoRA trajectory analysis (Pareto + overfitting + mode collapse)
    let series = EvalSeries {
        series_name: "character-lora-v1".to_owned(),
        checkpoints: vec![
            CheckpointPoint {
                label: "base".to_owned(),
                step: 0,
                identity_score: Some(0.55),
                adherence_sc: Some(8.6),
                overall_o: Some(8.65),
                diversity_score: Some(0.48),
                copy_paste_flags: 0,
                pass_rate: 1.0,
            },
            CheckpointPoint {
                label: "step_500".to_owned(),
                step: 500,
                identity_score: Some(0.76),
                adherence_sc: Some(8.4),
                overall_o: Some(8.55),
                diversity_score: Some(0.44),
                copy_paste_flags: 0,
                pass_rate: 1.0,
            },
            CheckpointPoint {
                label: "step_1000".to_owned(),
                step: 1000,
                identity_score: Some(0.86),
                adherence_sc: Some(8.3),
                overall_o: Some(8.55),
                diversity_score: Some(0.41),
                copy_paste_flags: 0,
                pass_rate: 1.0,
            },
            CheckpointPoint {
                label: "step_2000_overfit".to_owned(),
                step: 2000,
                identity_score: Some(0.92),
                adherence_sc: Some(6.2),
                overall_o: Some(7.09),
                diversity_score: Some(0.09),
                copy_paste_flags: 2,
                pass_rate: 0.5,
            },
        ],
    };
    let traj = analyze_trajectory(&series);
    assert!(traj.pareto_frontier.contains(&"step_1000".to_owned()));
    assert_eq!(traj.recommended_checkpoint.as_deref(), Some("step_1000"));
    assert!(traj
        .alerts
        .iter()
        .any(|a| a.checkpoint == "step_2000_overfit" && a.kind == "overfitting_adherence_drop"));
    assert!(traj
        .alerts
        .iter()
        .any(|a| a.checkpoint == "step_2000_overfit" && a.kind == "mode_collapse_diversity"));

    let traj_md = render_trajectory_markdown(&traj);
    assert!(traj_md.contains("Recommended Checkpoint:** `step_1000`"));
    assert!(traj_md.contains("Overfitting & Mode-Collapse Alerts"));
}

// ============================================================================
// 8. Pure-Rust Contact Sheet PNG Generator Tests
// ============================================================================

#[test]
fn pure_rust_contact_sheet_generator_writes_valid_decodable_pngs() {
    let dir = tempfile::tempdir().unwrap();
    let ds_dir = dir.path().join("datasets");
    let res_dir = dir.path().join("results");
    let out_dir = dir.path().join("sheets");

    let suite = sample_image_suite();
    let items = vec![suite.items[0].clone(), suite.items[1].clone()]; // 1 t2i + 1 ref

    // Write reference image & two model outputs
    let ref_rel = items[1].reference_path().unwrap();
    let ref_path = ds_dir.join(ref_rel);
    std::fs::create_dir_all(ref_path.parent().unwrap()).unwrap();
    let ref_img = checkerboard_image(96, 96, 12, [200, 120, 60], [40, 70, 140]);
    write_image_rgb(&ref_path, &ref_img.data, 96, 96).unwrap();

    for (model, out_img) in [
        ("model-clean", gradient_image(96, 96, 30)),
        ("model-copypaste", ref_img.clone()),
    ] {
        for item in &items {
            let p = res_dir
                .join(model)
                .join(item.track.as_str())
                .join(format!("{}.png", item.id));
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            write_image_rgb(&p, &out_img.data, 96, 96).unwrap();
        }
    }

    let scores = vec![
        make_scored_item("model-clean", EvalTrack::TextToImage, &items[0].id, 8.8, 9.0, None, false),
        make_scored_item("model-clean", EvalTrack::ReferenceIdentity, &items[1].id, 8.5, 8.7, Some(0.81), false),
        make_scored_item("model-copypaste", EvalTrack::TextToImage, &items[0].id, 7.5, 8.0, None, false),
        make_scored_item("model-copypaste", EvalTrack::ReferenceIdentity, &items[1].id, 1.0, 8.5, Some(0.99), true),
    ];

    let models = vec!["model-clean".to_owned(), "model-copypaste".to_owned()];
    let cfg = ContactSheetConfig {
        paired_tile_size: 96,
        single_tile_size: 112,
        compare_tile_size: 96,
        padding: 8,
    };
    let written = generate_all_contact_sheets(
        &items,
        &models,
        &ds_dir,
        &res_dir,
        &scores,
        &out_dir,
        &cfg,
    )
    .unwrap();

    // 2 models x 2 tracks + 2 cross-model comparisons = 6 PNGs
    assert_eq!(written.len(), 6);
    for path in &written {
        assert!(path.is_file(), "missing contact sheet {}", path.display());
        let (w, h, rgb) = decode_image_file_rgb(path).expect("generated PNG must decode cleanly");
        assert!(w >= 120 && h >= 120, "unexpected sheet size {w}x{h}");
        assert_eq!(rgb.len(), (w as usize) * (h as usize) * 3);
    }

    // Verify `FailureFlag::VerbatimCopy` was set on the collapsed model
    assert!(scores[3].failure_flags.contains(&FailureFlag::VerbatimCopy));

    // Verify tiny/zero tile config does not underflow or panic
    let tiny_cfg = ContactSheetConfig {
        paired_tile_size: 0,
        single_tile_size: 2,
        compare_tile_size: 4,
        padding: 0,
    };
    let tiny_out = dir.path().join("tiny_sheets");
    let tiny_written = generate_all_contact_sheets(
        &items,
        &models,
        &ds_dir,
        &res_dir,
        &scores,
        &tiny_out,
        &tiny_cfg,
    )
    .unwrap();
    assert_eq!(tiny_written.len(), 6);
    for path in &tiny_written {
        assert!(decode_image_file_rgb(path).is_ok());
    }
}

#[test]
fn markdown_table_escapes_pipes_and_newlines_cleanly() {
    let proto = EvalProtocol::new("suite_v1", EvalLane::QualityBenchmark, vec![ChangeKind::NewWeights], 42);
    let mut row = make_scored_item("mod|pipe\nname", EvalTrack::ReferenceIdentity, "item|1\nid", 1.0, 8.0, Some(0.5), true);
    row.vlm.as_mut().unwrap().rationale = "bad | reason\nline2".to_owned();
    row.copy_paste = Some(crate::metrics::ssim::CopyPasteReport {
        ssim_luma: 0.99,
        ssim_rgb: 0.99,
        ms_ssim: 0.99,
        norm_l1: 0.001,
        mse: 0.0,
        psnr_db: 99.0,
        frac_changed: 0.0,
        edge_diff: 0.0,
        hist_sim: 1.0,
    });
    let models = vec!["mod|pipe\nname".to_owned()];
    let agg = aggregate_report(&[row.clone()], &models, &BTreeMap::new());
    let gate = evaluate_gate(&proto, &agg, &GateThresholds::default(), None).unwrap();
    let report = EvalReport::build(proto, models, vec![EvalTrack::ReferenceIdentity], agg, gate, vec![row]).unwrap();
    let md = render_markdown_scorecard(&report);
    assert!(md.contains("mod\\|pipe name"));
    assert!(md.contains("bad \\| reason line2"));
}

// ============================================================================
// TensorHub Datasets (`--dataset`) Pull, Materialization & SHA-256 Verification
// ============================================================================

#[tokio::test]
async fn hub_dataset_pull_loads_manifest_and_verifies_reference_sha256() {
    use crate::{resolve_hub_dataset_with, verify_suite_references};
    use api::hub::datasets::{DatasetTree, DatasetTreeFile, LocalDatasetCas};
    use api::hub::{Client, Credential};
    use sha2::{Digest as _, Sha256};
    use std::io::{BufRead as _, Read as _, Write as _};
    use std::net::TcpListener;

    let ref_bytes = b"SYNTHETIC-PNG-REF-ASSET-BYTES";
    let ref_sha = hex::encode(Sha256::digest(ref_bytes));

    let suite = BenchmarkSuite {
        schema_version: 1,
        suite_name: "hub_eval_suite_v1".to_owned(),
        description: "Mock TensorHub dataset benchmark".to_owned(),
        sources: vec!["acme/eval-bench".to_owned()],
        items: vec![EvalItem {
            id: "ref_01_hero".to_owned(),
            track: EvalTrack::ReferenceIdentity,
            category: "identity".to_owned(),
            prompt: "A portrait of <ref1> in a neon studio".to_owned(),
            prompt_plain: "A portrait of the subject in a neon studio".to_owned(),
            reference: Some(ReferenceAsset {
                path: Some("images/ref/hero.png".to_owned()),
                url: None,
                sha256: Some(ref_sha.clone()),
                width: Some(64),
                height: Some(64),
            }),
            extra_references: Vec::new(),
            input_image: None,
            input_video: None,
            aspect_ratio: Some("1:1".to_owned()),
            duration_s: None,
            expect_audio: false,
            audio_prompt: None,
            seed: Some(42),
            is_human: true,
            expect_scene_change: true,
            diagnostic_priority: false,
            expected_checks: vec![],
            dpg_questions: vec![],
            vqa_questions: vec![],
            expected_text: vec![],
            geneval_constraints: vec![],
            source_dataset: "acme/eval-bench".to_owned(),
            source_id: "001".to_owned(),
        }],
        models: vec![],
    };
    let manifest_bytes = serde_json::to_vec_pretty(&suite).unwrap();
    let manifest_sha = hex::encode(Sha256::digest(&manifest_bytes));

    let mut files = BTreeMap::new();
    files.insert(
        "manifest.json".to_owned(),
        DatasetTreeFile {
            sha256: manifest_sha.clone(),
            length: manifest_bytes.len() as i64,
            media_type: Some("application/json".to_owned()),
        },
    );
    files.insert(
        "images/ref/hero.png".to_owned(),
        DatasetTreeFile {
            sha256: ref_sha.clone(),
            length: ref_bytes.len() as i64,
            media_type: Some("image/png".to_owned()),
        },
    );
    let tree = DatasetTree::new(files);
    let (tree_sha, tree_bytes) = tree.digest_and_bytes().unwrap();

    let mut blobs = BTreeMap::new();
    blobs.insert(tree_sha.clone(), tree_bytes.clone());
    blobs.insert(manifest_sha.clone(), manifest_bytes.clone());
    blobs.insert(ref_sha.clone(), ref_bytes.to_vec());

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let origin = format!("http://{addr}");
    let origin_srv = origin.clone();
    let tree_sha_srv = tree_sha.clone();
    let tree_len_srv = tree_bytes.len();
    let manifest_sha_srv = manifest_sha.clone();
    let manifest_len_srv = manifest_bytes.len();
    let ref_sha_srv = ref_sha.clone();
    let ref_len_srv = ref_bytes.len();

    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let mut stream = stream;
            let mut reader = std::io::BufReader::new(stream.try_clone().unwrap());
            let mut req_line = String::new();
            if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
                continue;
            }
            let mut content_len = 0usize;
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                    break;
                }
                if let Some((k, v)) = line.split_once(':')
                    && k.eq_ignore_ascii_case("content-length")
                {
                    content_len = v.trim().parse().unwrap_or(0);
                }
            }
            if content_len > 0 {
                let mut discard = vec![0u8; content_len];
                let _ = reader.read_exact(&mut discard);
            }
            let path = req_line.split_whitespace().nth(1).unwrap_or("");
            if path == "/v1/datasets/grants" {
                let body = serde_json::json!({
                    "expires_at": "2026-12-13T00:00:00Z",
                    "max_objects": 10000,
                    "objects": [
                        {"digest": format!("sha256:{tree_sha_srv}"), "size": tree_len_srv, "kind": "tree", "url": format!("{origin_srv}/blob/{tree_sha_srv}")},
                        {"digest": format!("sha256:{manifest_sha_srv}"), "size": manifest_len_srv, "kind": "file", "url": format!("{origin_srv}/blob/{manifest_sha_srv}")},
                        {"digest": format!("sha256:{ref_sha_srv}"), "size": ref_len_srv, "kind": "file", "url": format!("{origin_srv}/blob/{ref_sha_srv}")},
                    ],
                    "resolved": [{
                        "want": 0,
                        "dataset": "acme/eval-bench",
                        "release": "1.0.0",
                        "snapshot": {"sha256": tree_sha_srv, "length": tree_len_srv}
                    }],
                    "refused": [],
                    "next": null
                })
                .to_string();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
            } else if let Some(sha) = path.strip_prefix("/blob/") {
                if let Some(data) = blobs.get(sha) {
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        data.len()
                    );
                    let _ = stream.write_all(hdr.as_bytes());
                    let _ = stream.write_all(data);
                } else {
                    let _ = stream.write_all(
                        b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    );
                }
            }
        }
    });

    let cache_dir = tempfile::tempdir().unwrap();
    let cas = LocalDatasetCas::new(cache_dir.path());
    let client = Client::connect(&origin, reqwest::Client::new(), Credential::Anonymous);

    let (loaded_suite, mat_dir, pulled) =
        resolve_hub_dataset_with(&client, &cas, "acme/eval-bench@1.0.0", None)
            .await
            .unwrap();

    assert_eq!(loaded_suite.suite_name, "hub_eval_suite_v1");
    assert_eq!(loaded_suite.items.len(), 1);
    assert_eq!(pulled.release.as_deref(), Some("1.0.0"));
    assert_eq!(
        mat_dir,
        cache_dir
            .path()
            .join("datasets/acme/eval-bench")
            .join(&tree_sha)
    );
    assert_eq!(
        std::fs::read(mat_dir.join("images/ref/hero.png")).unwrap(),
        ref_bytes
    );

    // Tampered expected sha256 must fail verify_suite_references loudly.
    let mut tampered = loaded_suite.clone();
    tampered.items[0].reference.as_mut().unwrap().sha256 = Some("0".repeat(64));
    let err = verify_suite_references(&tampered, &mat_dir).unwrap_err();
    assert!(
        err.to_string().contains("SHA-256 mismatch"),
        "unexpected error: {err}"
    );

    // Regression (#7): untrusted manifests with absolute or traversal paths MUST be rejected
    // even when `sha256` is `None` (both `reference.path` and legacy `input_image`).
    for bad_path in ["/etc/passwd", "../../../secret.png", r"images\..\secret.png"] {
        let mut bad_ref = loaded_suite.clone();
        bad_ref.items[0].reference = Some(ReferenceAsset {
            path: Some(bad_path.to_owned()),
            url: None,
            sha256: None,
            width: None,
            height: None,
        });
        let err = verify_suite_references(&bad_ref, &mat_dir).unwrap_err();
        assert!(
            err.to_string().contains("unsafe reference path"),
            "expected unsafe path refusal for {bad_path:?}, got: {err}"
        );

        let mut bad_legacy = loaded_suite.clone();
        bad_legacy.items[0].reference = None;
        bad_legacy.items[0].input_image = Some(bad_path.to_owned());
        let err2 = verify_suite_references(&bad_legacy, &mat_dir).unwrap_err();
        assert!(
            err2.to_string().contains("unsafe reference path"),
            "expected unsafe legacy input_image refusal for {bad_path:?}, got: {err2}"
        );
    }
}

#[tokio::test]
async fn hub_prompt_expander_corpus_resolution_fallback_verification_and_missing_manifest_refusal() {
    use crate::prompt_expander::{
        PROMPT_EXPANDER_SCHEMA_VERSION, PromptExpanderCorpus, PromptExpanderItem,
        resolve_hub_prompt_expander_corpus_with, verify_corpus_references,
    };
    use crate::resolve_hub_dataset_with;
    use api::hub::datasets::{DatasetTree, DatasetTreeFile, LocalDatasetCas};
    use api::hub::{Client, Credential};
    use std::io::{BufRead as _, Read as _, Write as _};
    use std::net::TcpListener;

    fn spawn_mock_hub(
        dataset: &str,
        release: &str,
        entries: Vec<(&str, Vec<u8>)>,
    ) -> (String, String) {
        let mut files = BTreeMap::new();
        let mut blobs = BTreeMap::new();
        for (rel, bytes) in entries {
            let sha = hex::encode(Sha256::digest(&bytes));
            files.insert(
                rel.to_owned(),
                DatasetTreeFile {
                    sha256: sha.clone(),
                    length: bytes.len() as i64,
                    media_type: Some(if rel.ends_with(".json") {
                        "application/json".to_owned()
                    } else {
                        "image/png".to_owned()
                    }),
                },
            );
            blobs.insert(sha, bytes);
        }
        let tree = DatasetTree::new(files);
        let (tree_sha, tree_bytes) = tree.digest_and_bytes().unwrap();
        let tree_len = tree_bytes.len();
        blobs.insert(tree_sha.clone(), tree_bytes);

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let origin = format!("http://{addr}");
        let origin_srv = origin.clone();
        let tree_sha_srv = tree_sha.clone();
        let ds_owned = dataset.to_owned();
        let rel_owned = release.to_owned();

        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let mut stream = stream;
                let mut reader = std::io::BufReader::new(stream.try_clone().unwrap());
                let mut req_line = String::new();
                if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
                    continue;
                }
                let mut content_len = 0usize;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                        break;
                    }
                    if let Some((k, v)) = line.split_once(':')
                        && k.eq_ignore_ascii_case("content-length")
                    {
                        content_len = v.trim().parse().unwrap_or(0);
                    }
                }
                if content_len > 0 {
                    let mut discard = vec![0u8; content_len];
                    let _ = reader.read_exact(&mut discard);
                }
                let path = req_line.split_whitespace().nth(1).unwrap_or("");
                if path == "/v1/datasets/grants" {
                    let objects: Vec<serde_json::Value> = blobs
                        .iter()
                        .map(|(sha, data)| {
                            json!({
                                "digest": format!("sha256:{sha}"),
                                "size": data.len(),
                                "kind": if sha == &tree_sha_srv { "tree" } else { "file" },
                                "url": format!("{origin_srv}/blob/{sha}"),
                            })
                        })
                        .collect();
                    let body = json!({
                        "expires_at": "2026-12-31T00:00:00Z",
                        "max_objects": 10000,
                        "objects": objects,
                        "resolved": [{
                            "want": 0,
                            "dataset": ds_owned,
                            "release": rel_owned,
                            "snapshot": {"sha256": tree_sha_srv, "length": tree_len}
                        }],
                        "refused": [],
                        "next": null
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                } else if let Some(sha) = path.strip_prefix("/blob/") {
                    if let Some(data) = blobs.get(sha) {
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            data.len()
                        );
                        let _ = stream.write_all(hdr.as_bytes());
                        let _ = stream.write_all(data);
                    } else {
                        let _ = stream.write_all(
                            b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                        );
                    }
                }
            }
        });
        (origin, tree_sha)
    }

    let r1_bytes = b"SYNTHETIC-REF-1-BYTES".to_vec();
    let r2_bytes = b"SYNTHETIC-REF-2-BYTES".to_vec();
    let r1_sha = hex::encode(Sha256::digest(&r1_bytes));
    let r2_sha = hex::encode(Sha256::digest(&r2_bytes));

    // (a) Dataset with `corpus.json` + reference + extra_references SHA-256 verification
    let pe_corpus = PromptExpanderCorpus {
        schema_version: PROMPT_EXPANDER_SCHEMA_VERSION,
        corpus_name: "acme/omnicontext-mini".to_owned(),
        description: "Multi-image test corpus".to_owned(),
        items: vec![PromptExpanderItem {
            id: "omni_01".to_owned(),
            track: EvalTrack::ReferenceIdentity,
            category: "multi_subject".to_owned(),
            draft_prompt: "Place <ref1> holding <ref2> on a wooden bench".to_owned(),
            intent_plain: "Subject 1 holding subject 2 on a wooden bench.".to_owned(),
            reference: Some(ReferenceAsset {
                path: Some("images/ref/r1.png".to_owned()),
                url: None,
                sha256: Some(r1_sha.clone()),
                width: Some(64),
                height: Some(64),
            }),
            extra_references: vec![ReferenceAsset {
                path: Some("images/ref/r2.png".to_owned()),
                url: None,
                sha256: Some(r2_sha.clone()),
                width: Some(64),
                height: Some(64),
            }],
            aspect_ratio: Some("1:1".to_owned()),
            duration_s: None,
            expect_audio: false,
            seed: 4201,
            is_human: true,
            expect_scene_change: true,
            expected_text: Vec::new(),
            expected_checks: Vec::new(),
            dialect_tags: Vec::new(),
            dpg_questions: Vec::new(),
            geneval_constraints: Vec::new(),
            absence_checks: Vec::new(),
            forbid_unsolicited_text: false,
        }],
    };
    let (origin_a, _) = spawn_mock_hub(
        "acme/pe-corpus",
        "1.0.0",
        vec![
            ("corpus.json", serde_json::to_vec_pretty(&pe_corpus).unwrap()),
            ("images/ref/r1.png", r1_bytes.clone()),
            ("images/ref/r2.png", r2_bytes.clone()),
        ],
    );
    let cache_a = tempfile::tempdir().unwrap();
    let cas_a = LocalDatasetCas::new(cache_a.path());
    let client_a = Client::connect(&origin_a, reqwest::Client::new(), Credential::Anonymous);
    let (loaded_corpus, mat_a, _) =
        resolve_hub_prompt_expander_corpus_with(&client_a, &cas_a, "acme/pe-corpus@1.0.0", None)
            .await
            .unwrap();
    assert_eq!(loaded_corpus.corpus_name, "acme/omnicontext-mini");
    assert_eq!(loaded_corpus.items[0].all_reference_paths().len(), 2);
    assert_eq!(verify_corpus_references(&loaded_corpus, &mat_a).unwrap(), 2);

    // Tampered sha256 on extra_references must fail verify_corpus_references loudly
    let mut bad_sha = loaded_corpus.clone();
    bad_sha.items[0].extra_references[0].sha256 = Some("0".repeat(64));
    assert!(
        verify_corpus_references(&bad_sha, &mat_a)
            .unwrap_err()
            .to_string()
            .contains("SHA-256 mismatch")
    );

    // Traversal path in reference or extra_references must fail verify_corpus_references loudly
    let mut bad_path = loaded_corpus.clone();
    bad_path.items[0].extra_references[0].path = Some("../../../etc/passwd".to_owned());
    bad_path.items[0].extra_references[0].sha256 = None;
    assert!(
        verify_corpus_references(&bad_path, &mat_a)
            .unwrap_err()
            .to_string()
            .contains("unsafe reference path")
    );

    // (b) Dataset with only `manifest.json` falls back via PromptExpanderCorpus::from_benchmark_suite
    let mut suite = sample_image_suite();
    suite.suite_name = "acme/manifest-only-suite".to_owned();
    suite.items.truncate(2);
    suite.items[1].reference = Some(ReferenceAsset {
        path: Some("images/ref/r1.png".to_owned()),
        url: None,
        sha256: Some(r1_sha),
        width: None,
        height: None,
    });
    suite.items[1].input_image = None;
    suite.items[1].extra_references = vec![ReferenceAsset {
        path: Some("images/ref/r2.png".to_owned()),
        url: None,
        sha256: Some(r2_sha),
        width: None,
        height: None,
    }];
    let (origin_b, _) = spawn_mock_hub(
        "acme/manifest-only",
        "1.0.0",
        vec![
            ("manifest.json", serde_json::to_vec_pretty(&suite).unwrap()),
            ("images/ref/r1.png", r1_bytes.clone()),
            ("images/ref/r2.png", r2_bytes),
        ],
    );
    let cache_b = tempfile::tempdir().unwrap();
    let cas_b = LocalDatasetCas::new(cache_b.path());
    let client_b = Client::connect(&origin_b, reqwest::Client::new(), Credential::Anonymous);
    let (converted_corpus, mat_b, _) =
        resolve_hub_prompt_expander_corpus_with(&client_b, &cas_b, "acme/manifest-only@1.0.0", None)
            .await
            .unwrap();
    assert_eq!(converted_corpus.corpus_name, "acme/manifest-only-suite");
    assert_eq!(converted_corpus.items.len(), 2);
    assert_eq!(converted_corpus.items[1].extra_references.len(), 1);
    assert_eq!(
        verify_corpus_references(&converted_corpus, &mat_b).unwrap(),
        2
    );

    // (c) Dataset missing both `corpus.json` and `manifest.json` must fail loudly in both loaders
    let (origin_c, _) = spawn_mock_hub(
        "acme/no-manifest",
        "1.0.0",
        vec![("images/ref/r1.png", r1_bytes)],
    );
    let cache_c = tempfile::tempdir().unwrap();
    let cas_c = LocalDatasetCas::new(cache_c.path());
    let client_c = Client::connect(&origin_c, reqwest::Client::new(), Credential::Anonymous);
    let suite_err = resolve_hub_dataset_with(&client_c, &cas_c, "acme/no-manifest@1.0.0", None)
        .await
        .unwrap_err();
    assert!(
        suite_err.to_string().contains("manifest.json"),
        "expected missing manifest.json refusal, got: {suite_err}"
    );
    let pe_err =
        resolve_hub_prompt_expander_corpus_with(&client_c, &cas_c, "acme/no-manifest@1.0.0", None)
            .await
            .unwrap_err();
    assert!(
        pe_err.to_string().contains("corpus.json") && pe_err.to_string().contains("manifest.json"),
        "expected missing corpus.json/manifest.json refusal, got: {pe_err}"
    );
}

#[test]
fn multi_image_extra_references_bind_ref2_and_ref3_in_payloads_and_calcifer_boxes() {
    use crate::prompt_expander::{
        PromptExpanderConfig, PromptExpanderCorpus, PromptExpanderScorers,
        build_calcifer_arm3_box_fields, normalize_raw_prompt_for_model,
        run_prompt_expander_benchmark_with_scorers,
    };

    let dir = tempfile::tempdir().unwrap();
    let mut suite = sample_image_suite();
    let mut multi = suite.items.remove(1);
    multi.prompt = "Combine <ref1> with <ref2> inside <ref3>".to_owned();
    multi.reference = Some(ReferenceAsset {
        path: Some("images/r1.png".to_owned()),
        url: None,
        sha256: None,
        width: None,
        height: None,
    });
    multi.input_image = None;
    multi.extra_references = vec![
        ReferenceAsset {
            path: Some("images/r2.png".to_owned()),
            url: None,
            sha256: None,
            width: None,
            height: None,
        },
        ReferenceAsset {
            path: Some("images/r3.png".to_owned()),
            url: None,
            sha256: None,
            width: None,
            height: None,
        },
    ];
    assert_eq!(
        multi.all_reference_paths(),
        vec!["images/r1.png", "images/r2.png", "images/r3.png"]
    );

    let catalog = default_model_catalog();
    let qwen = catalog.iter().find(|m| m.name == "qwen-image-2").unwrap();
    let qwen_payload = build_request_payload(qwen, &multi, dir.path(), 42, Some(1.0)).unwrap();
    let refs = qwen_payload["references"].as_array().unwrap();
    assert_eq!(refs.len(), 3);
    assert_eq!(refs[0]["name"], json!("ref1"));
    assert_eq!(refs[1]["name"], json!("ref2"));
    assert_eq!(refs[2]["name"], json!("ref3"));
    assert_eq!(
        qwen_payload["prompt"],
        json!("Combine <ref1> with <ref2> inside <ref3>")
    );

    let hidream = catalog.iter().find(|m| m.name == "hidream-o1").unwrap();
    let hidream_payload =
        build_request_payload(hidream, &multi, dir.path(), 42, Some(1.0)).unwrap();
    let pics = hidream_payload["pictures"].as_array().unwrap();
    assert_eq!(pics.len(), 3);
    assert_eq!(pics[0]["name"], json!("ref1"));
    assert_eq!(pics[1]["name"], json!("ref2"));
    assert_eq!(pics[2]["name"], json!("ref3"));

    // Tagless 3-image OmniContext prompt (`"They go shopping together."`) must prepend
    // `<ref1> <ref2> <ref3>` in both runner payloads and Calcifer Arm 3 normalization.
    let mut tagless = multi.clone();
    tagless.prompt = "They go shopping together.".to_owned();
    let qwen_tagless = build_request_payload(qwen, &tagless, dir.path(), 42, Some(1.0)).unwrap();
    assert_eq!(
        qwen_tagless["prompt"],
        json!("<ref1> <ref2> <ref3> They go shopping together.")
    );
    let hidream_tagless =
        build_request_payload(hidream, &tagless, dir.path(), 42, Some(1.0)).unwrap();
    assert_eq!(
        hidream_tagless["prompt"],
        json!("<ref1> <ref2> <ref3> They go shopping together.")
    );

    // Tagless 2-image ImageEdit prompt prepends `<edit:ref1> <ref2>` on InlineReferences models.
    let mut tagless_edit = tagless.clone();
    tagless_edit.track = EvalTrack::ImageEdit;
    tagless_edit.extra_references.truncate(1);
    tagless_edit.prompt = "Put the hat on the person.".to_owned();
    let qwen_edit_tagless =
        build_request_payload(qwen, &tagless_edit, dir.path(), 42, Some(1.0)).unwrap();
    assert_eq!(
        qwen_edit_tagless["prompt"],
        json!("<edit:ref1> <ref2> Put the hat on the person.")
    );
    assert_eq!(qwen_edit_tagless["references"][0]["role"], json!("edit"));
    assert!(qwen_edit_tagless["references"][1].get("role").is_none());

    suite.items = vec![tagless];
    let pe_corpus = PromptExpanderCorpus::from_benchmark_suite(&suite);
    let pe_item = &pe_corpus.items[0];
    assert_eq!(
        normalize_raw_prompt_for_model(qwen, pe_item),
        "<ref1> <ref2> <ref3> They go shopping together."
    );
    assert_eq!(
        normalize_raw_prompt_for_model(hidream, pe_item),
        "<ref1> <ref2> <ref3> They go shopping together."
    );
    let box_fields = build_calcifer_arm3_box_fields(
        hidream,
        pe_item,
        &normalize_raw_prompt_for_model(hidream, pe_item),
        "Expanded prompt with <ref1>, <ref2>, and <ref3>",
        None,
        "hidream-o1/generate",
        42,
        Some(1.0),
    )
    .unwrap();
    assert_eq!(
        box_fields["pictures"],
        json!([
            { "name": "ref1", "image": "<ref1>" },
            { "name": "ref2", "image": "<ref2>" },
            { "name": "ref3", "image": "<ref3>" }
        ])
    );

    // `--strict-refs` must fail loudly when `ref1` exists but `ref2` (`extra_references[0]`) is missing.
    let r1_disk = dir.path().join("images/r1.png");
    std::fs::create_dir_all(r1_disk.parent().unwrap()).unwrap();
    let img = gradient_image(16, 16, 0);
    write_image_rgb(&r1_disk, &img.data, 16, 16).unwrap();
    let strict_cfg = PromptExpanderConfig {
        datasets_dir: dir.path().to_path_buf(),
        results_dir: dir.path().join("res"),
        out_dir: dir.path().join("out"),
        score_only: true,
        strict_refs: true,
        skip_pairwise: true,
        ..PromptExpanderConfig::default()
    };
    let strict_err = run_prompt_expander_benchmark_with_scorers::<
        crate::prompt_expander::CalciferRewriteHttpClient,
        CozyLlamaJudge,
    >(
        std::slice::from_ref(qwen),
        &[pe_item],
        &pe_corpus.corpus_name,
        None,
        None,
        &PromptExpanderScorers::default(),
        &strict_cfg,
    )
    .unwrap_err();
    assert!(
        strict_err.to_string().contains("ref2"),
        "expected strict-refs refusal naming missing ref2, got: {strict_err}"
    );
}

// ============================================================================
// 9. Native Video & Audio Quality Metrics, Filmstrip & Schema Validation Tests
// ============================================================================

/// Generate a synthetic scene with a bright textured block moving smoothly across a gradient
/// background (consistent luminance, real spatial motion, high subject color consistency).
fn moving_object_frame(w: usize, h: usize, step: usize) -> RgbImage {
    let mut data = Vec::with_capacity(w * h * 3);
    let box_x = (step * 6) % (w.saturating_sub(24).max(1));
    let box_y = h / 3;
    for y in 0..h {
        for x in 0..w {
            let in_box = x >= box_x && x < box_x + 24 && y >= box_y && y < box_y + 24;
            if in_box {
                let r = 220u8;
                let g = ((x.wrapping_sub(box_x) * 8) % 180 + 40) as u8;
                let b = 60u8;
                data.extend_from_slice(&[r, g, b]);
            } else {
                let r = (30 + (x * 100) / w.max(1)) as u8;
                let g = (50 + (y * 100) / h.max(1)) as u8;
                let b = (90 + ((x + y) * 60) / (w + h).max(1)) as u8;
                data.extend_from_slice(&[r, g, b]);
            }
        }
    }
    RgbImage::new(w, h, data).expect("valid moving frame")
}

/// Generate a flickering frame sequence alternating dim and bright luminance frames.
fn flickering_frame(w: usize, h: usize, bright: bool) -> RgbImage {
    let base = moving_object_frame(w, h, 0);
    let data: Vec<u8> = base
        .data
        .iter()
        .map(|&v| {
            if bright {
                v.saturating_add(110)
            } else {
                v / 3
            }
        })
        .collect();
    RgbImage::new(w, h, data).expect("valid flickering frame")
}

#[test]
fn video_frame_metrics_distinguish_moving_frozen_flickering_and_blank_sequences() {
    let cfg = VideoEvalConfig::default();

    // 1. Smoothly moving sequence (8 frames)
    let moving: Vec<RgbImage> = (0..8).map(|i| moving_object_frame(96, 64, i)).collect();
    let m_moving = compute_video_frame_metrics(&moving, Some(5.0), Some((1280, 720)), &cfg).unwrap();
    assert_eq!(m_moving.frame_count, 8);
    assert_eq!(m_moving.width, 1280);
    assert_eq!(m_moving.height, 720);
    assert_eq!(m_moving.video_duration_s, Some(5.0));
    assert_eq!(m_moving.blank_frame_ratio, 0.0);
    assert_eq!(m_moving.frozen_frame_ratio, 0.0);
    assert!(
        m_moving.motion_energy > 0.01 && m_moving.motion_energy < 0.5,
        "moving video should have moderate motion energy, got {}",
        m_moving.motion_energy
    );
    assert!(
        m_moving.mean_temporal_ssim > 0.5 && m_moving.mean_temporal_ssim < 0.99,
        "moving video should have healthy temporal SSIM, got {}",
        m_moving.mean_temporal_ssim
    );
    assert!(
        m_moving.temporal_flicker < 0.02,
        "smoothly moving video should have near-zero luminance flicker, got {}",
        m_moving.temporal_flicker
    );
    assert!(
        m_moving.subject_consistency > 0.90,
        "same subject moving should keep high histogram consistency, got {}",
        m_moving.subject_consistency
    );

    // 2. Frozen sequence (identical frames repeated)
    let frozen: Vec<RgbImage> = vec![moving[0].clone(); 8];
    let m_frozen = compute_video_frame_metrics(&frozen, Some(5.0), None, &cfg).unwrap();
    assert_eq!(m_frozen.blank_frame_ratio, 0.0);
    assert_eq!(m_frozen.frozen_frame_ratio, 1.0);
    assert_eq!(m_frozen.motion_energy, 0.0);
    assert!((m_frozen.mean_temporal_ssim - 1.0).abs() < 1e-4);
    assert_eq!(m_frozen.temporal_flicker, 0.0);
    assert!((m_frozen.subject_consistency - 1.0).abs() < 1e-4);

    // 3. Flickering sequence (alternating bright/dark)
    let flickering: Vec<RgbImage> = (0..8).map(|i| flickering_frame(96, 64, i % 2 == 0)).collect();
    let m_flicker = compute_video_frame_metrics(&flickering, Some(5.0), None, &cfg).unwrap();
    assert_eq!(m_flicker.blank_frame_ratio, 0.0);
    assert_eq!(m_flicker.frozen_frame_ratio, 0.0);
    assert!(
        m_flicker.temporal_flicker > 0.35,
        "alternating bright/dark frames must produce high temporal_flicker, got {}",
        m_flicker.temporal_flicker
    );
    assert!(
        m_flicker.temporal_flicker > m_moving.temporal_flicker * 10.0,
        "flicker ordering violated: flicker={} vs moving={}",
        m_flicker.temporal_flicker,
        m_moving.temporal_flicker
    );
    assert!(
        m_flicker.mean_temporal_ssim < m_moving.mean_temporal_ssim,
        "flicker temporal SSIM ({}) must be lower than smooth motion ({})",
        m_flicker.mean_temporal_ssim,
        m_moving.mean_temporal_ssim
    );

    // 4. Blank/black sequence (all degenerate)
    let blank: Vec<RgbImage> = vec![solid_image(96, 64, [0, 0, 0]); 8];
    let m_blank = compute_video_frame_metrics(&blank, Some(5.0), None, &cfg).unwrap();
    assert_eq!(m_blank.blank_frame_ratio, 1.0);
    assert_eq!(m_blank.frozen_frame_ratio, 1.0);

    // 5. Partial blank sequence (half blank, half moving)
    let mut mixed = moving[..4].to_vec();
    mixed.extend(vec![solid_image(96, 64, [255, 255, 255]); 4]);
    let m_mixed = compute_video_frame_metrics(&mixed, Some(5.0), None, &cfg).unwrap();
    assert!((m_mixed.blank_frame_ratio - 0.5).abs() < 1e-4);

    // Exact motion ordering: frozen < moving
    assert!(m_frozen.motion_energy < m_moving.motion_energy);
    assert!(m_frozen.frozen_frame_ratio > m_moving.frozen_frame_ratio);
}

#[test]
fn audio_metrics_distinguish_clean_sine_silence_and_hard_clipping() {
    let cfg = VideoEvalConfig::default();
    let sr = 16_000u32;
    let duration_s = 2.0_f64;
    let n = (sr as f64 * duration_s) as usize;

    // 1. Clean 440 Hz sine wave at amplitude 0.5 (-6.02 dBFS peak, -9.03 dBFS RMS)
    let sine: Vec<f32> = (0..n)
        .map(|i| {
            let t = (i as f64) / (sr as f64);
            (0.5 * (2.0 * std::f64::consts::PI * 440.0 * t).sin()) as f32
        })
        .collect();
    let m_sine = compute_audio_metrics(&sine, sr, Some(2.0), None, &cfg);
    assert!(m_sine.has_audio);
    assert_eq!(m_sine.audio_duration_s, Some(2.0));
    assert_eq!(m_sine.av_duration_delta_s, Some(0.0));
    assert!(
        (m_sine.peak_dbfs.unwrap() - (-6.0206)).abs() < 0.05,
        "expected peak ~ -6.02 dBFS, got {:?}",
        m_sine.peak_dbfs
    );
    assert!(
        (m_sine.rms_dbfs.unwrap() - (-9.0309)).abs() < 0.05,
        "expected rms ~ -9.03 dBFS, got {:?}",
        m_sine.rms_dbfs
    );
    assert_eq!(m_sine.clipping_ratio, Some(0.0));
    assert_eq!(m_sine.silence_ratio, Some(0.0));

    // 2. Pure silence
    let silence = vec![0.0_f32; n];
    let m_silent = compute_audio_metrics(&silence, sr, Some(2.5), None, &cfg);
    assert!(m_silent.has_audio);
    assert_eq!(m_silent.av_duration_delta_s, Some(0.5));
    assert_eq!(m_silent.rms_dbfs, Some(SILENCE_DBFS_FLOOR));
    assert_eq!(m_silent.peak_dbfs, Some(SILENCE_DBFS_FLOOR));
    assert_eq!(m_silent.clipping_ratio, Some(0.0));
    assert_eq!(m_silent.silence_ratio, Some(1.0));

    // 3. Hard-clipped overdriven wave (amplitude 2.0 clamped to [-1.0, 1.0])
    let clipped: Vec<f32> = (0..n)
        .map(|i| {
            let t = (i as f64) / (sr as f64);
            (2.0 * (2.0 * std::f64::consts::PI * 440.0 * t).sin()).clamp(-1.0, 1.0) as f32
        })
        .collect();
    let m_clip = compute_audio_metrics(&clipped, sr, Some(2.0), None, &cfg);
    assert!(m_clip.has_audio);
    assert!(
        m_clip.peak_dbfs.unwrap() > -0.05,
        "hard-clipped peak should be ~0.0 dBFS, got {:?}",
        m_clip.peak_dbfs
    );
    assert!(
        m_clip.clipping_ratio.unwrap() > 0.5,
        "2x overdriven sine should clip >50% of samples, got {:?}",
        m_clip.clipping_ratio
    );
    assert_eq!(m_clip.silence_ratio, Some(0.0));
    assert!(m_clip.rms_dbfs.unwrap() > m_sine.rms_dbfs.unwrap());
    assert!(m_sine.rms_dbfs.unwrap() > m_silent.rms_dbfs.unwrap());

    // 4. Absent audio
    let absent = compute_audio_metrics(&[], sr, Some(2.0), None, &cfg);
    assert!(!absent.has_audio);
    assert!(absent.rms_dbfs.is_none());
}

#[test]
fn filmstrip_rendering_vlm_judge_and_video_contact_sheet() {
    let frames: Vec<RgbImage> = (0..6).map(|i| moving_object_frame(160, 90, i)).collect();
    let strip = render_filmstrip(&frames, 128, 72, 4).unwrap();
    // Exact horizontal dimensions: 6 * 128 + 5 * 4 = 788, height = 72
    assert_eq!(strip.width, 6 * 128 + 5 * 4);
    assert_eq!(strip.height, 72);
    assert!(
        strip.data.iter().any(|&b| b > 100),
        "filmstrip must contain non-empty rendered pixels"
    );

    // Auto-height preserves aspect ratio (160x90 -> 128x72)
    let auto_strip = render_filmstrip(&frames, 128, 0, 4).unwrap();
    assert_eq!(auto_strip.width, 6 * 128 + 5 * 4);
    assert_eq!(auto_strip.height, 72);

    // Save PNG round-trip
    let dir = tempfile::tempdir().unwrap();
    let video_suite = sample_video_suite();
    let video_item = &video_suite.items[0];
    let strip_png = dir
        .path()
        .join(format!("results/ltx-2.5/video/{}.filmstrip.png", video_item.id));
    save_filmstrip_png(&frames, 128, 0, 4, &strip_png).unwrap();
    let (dw, dh, _) = decode_image_file_rgb(&strip_png).unwrap();
    assert_eq!(dw as usize, auto_strip.width);
    assert_eq!(dh as usize, auto_strip.height);

    // VieScoreJudge::judge_video_frames sends the filmstrip to the VLM backend
    let mock = MockVlmBackend::new(
        r#"{"SC": 8.5, "PQ": 8.0, "copy_paste_detected": false, "rationale": "Smooth liquid pouring physics across all frames."}"#,
    );
    let judge = VieScoreJudge::new(mock);
    let score = judge.judge_video_frames(video_item, &frames, None).unwrap();
    assert_eq!(score.sc, 8.5);
    assert_eq!(score.pq, Some(8.0));
    assert_eq!(score.overall, 8.5);

    // Contact sheet generator renders video track & comparison sheets from cached filmstrip
    let video_metrics =
        compute_video_frame_metrics(&frames, Some(5.0), Some((1280, 720)), &VideoEvalConfig::default())
            .unwrap();
    let row = ItemEvalScore {
        model: "ltx-2.5".to_owned(),
        track: EvalTrack::VideoGeneration,
        item_id: video_item.id.clone(),
        category: video_item.category.clone(),
        is_human: false,
        expect_scene_change: false,
        status: "ok".to_owned(),
        elapsed_s: Some(12.4),
        output_image: None,
        output_video: Some("clip.mp4".to_owned()),
        input_image: None,
        signal: None,
        video: Some(video_metrics),
        copy_paste: None,
        face_id: None,
        vlm: Some(score),
        subject_sim: None,
        image_text_sim: None,
        clip_i_sim: None,
        dinov2_i: None,
        dinov2_subject_consistency: None,
        dpg: None,
        ocr: None,
        geneval: None,
        extra_metrics: BTreeMap::new(),
        failure_flags: Vec::new(),
    };
    let sheet_dir = dir.path().join("sheets");
    let written = generate_all_contact_sheets(
        std::slice::from_ref(video_item),
        &["ltx-2.5".to_owned()],
        dir.path(),
        &dir.path().join("results"),
        &[row],
        &sheet_dir,
        &ContactSheetConfig::default(),
    )
    .unwrap();
    assert!(
        written.len() >= 2,
        "expected per-model video sheet + comparison sheet, got {}",
        written.len()
    );
    for p in &written {
        assert!(p.is_file(), "expected contact sheet at {}", p.display());
        let (sw, sh, _) = decode_image_file_rgb(p).unwrap();
        assert!(sw > 200 && sh > 100);
    }
}

#[test]
fn catalog_matches_api_builtin_schemas_for_all_image_and_video_models() {
    let builtins_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../api/builtins");
    assert!(
        builtins_dir.is_dir(),
        "expected crates/api/builtins at {}",
        builtins_dir.display()
    );

    let catalog = default_model_catalog();
    let image_suite = sample_image_suite();
    let video_suite = sample_video_suite();
    let ref_img_item = image_suite
        .items
        .iter()
        .find(|i| i.track == EvalTrack::ReferenceIdentity)
        .unwrap();
    let edit_img_item = image_suite
        .items
        .iter()
        .find(|i| i.track == EvalTrack::ImageEdit)
        .unwrap();
    let t2v_item = video_suite
        .items
        .iter()
        .find(|i| i.category == "video_av")
        .unwrap();
    let i2v_item = video_suite
        .items
        .iter()
        .find(|i| i.id == "test_video_i2v_tag")
        .unwrap();
    let vsr_item = video_suite
        .items
        .iter()
        .find(|i| i.category == "video_vsr")
        .unwrap();

    let tmp = tempfile::tempdir().unwrap();

    for spec in &catalog {
        let (pkg, ep_name) = spec.target.split_once('/').unwrap_or_else(|| {
            panic!("model `{}` target `{}` missing pkg/entrypoint", spec.name, spec.target)
        });
        let builtin_path = builtins_dir.join(format!("{pkg}.json"));
        let raw = std::fs::read_to_string(&builtin_path).unwrap_or_else(|e| {
            panic!(
                "missing builtin schema {} for model `{}`: {e}",
                builtin_path.display(),
                spec.name
            )
        });
        let doc: serde_json::Value = serde_json::from_str(&raw).unwrap();
        let ep = doc["entrypoints"]
            .as_array()
            .expect("entrypoints array")
            .iter()
            .find(|e| e["name"].as_str() == Some(ep_name))
            .unwrap_or_else(|| {
                panic!(
                    "entrypoint `{ep_name}` not found in {} for model `{}`",
                    builtin_path.display(),
                    spec.name
                )
            });

        // 1. Verify result modality (`image` vs `video`)
        let res_fields: Vec<&str> = ep["result"]["fields"]
            .as_array()
            .expect("result.fields")
            .iter()
            .filter_map(|f| f["name"].as_str())
            .collect();
        match spec.modality {
            ModelModality::Image => assert!(
                res_fields.contains(&"image"),
                "image model `{}` target `{}` missing `image` result field: {res_fields:?}",
                spec.name,
                spec.target
            ),
            ModelModality::Video => assert!(
                res_fields.contains(&"video"),
                "video model `{}` target `{}` missing `video` result field: {res_fields:?}",
                spec.name,
                spec.target
            ),
        }

        // 2. Collect schema request fields & required fields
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
                    .and_then(|v| v.as_array())
                    .is_some_and(|subs| subs.iter().any(|s| s["type"].get("prompt").is_some()))
        });

        // 3. Pick representative benchmark items and verify every emitted payload key & required field
        let sample_items: Vec<&EvalItem> = match spec.modality {
            ModelModality::Image => [ref_img_item, edit_img_item]
                .into_iter()
                .filter(|item| spec.supports_item(item))
                .collect(),
            ModelModality::Video => match spec.reference_style {
                ReferenceStyle::VideoInput => vec![vsr_item],
                _ if spec.requires_reference => vec![i2v_item],
                _ => vec![t2v_item, i2v_item],
            },
        };

        for item in sample_items {
            let payload =
                build_request_payload(spec, item, tmp.path(), 42, Some(2.0)).unwrap_or_else(|e| {
                    panic!(
                        "build_request_payload failed for model `{}` on `{}`: {e}",
                        spec.name, item.id
                    )
                });
            let obj = payload.as_object().expect("payload object");

            for &req in &required_fields {
                assert!(
                    obj.contains_key(req),
                    "model `{}` (`{}`) payload missing required field `{req}` on item `{}`: {payload}",
                    spec.name,
                    spec.target,
                    item.id
                );
            }

            for key in obj.keys() {
                if key == "references" && has_prompt_type {
                    // Calcifer binds top-level `references` into `Type::Prompt` fields.
                    continue;
                }
                assert!(
                    allowed_fields.contains(&key.as_str()),
                    "model `{}` (`{}`) emitted unknown field `{key}` not in builtin schema {allowed_fields:?}",
                    spec.name,
                    spec.target
                );
            }
        }
    }

    // Spot-check specific schemas: hidream-o1, hunyuan-image-3, minimax-h3, relayvsr, orbit
    let hidream = catalog.iter().find(|m| m.name == "hidream-o1").unwrap();
    let p_hidream = build_request_payload(hidream, ref_img_item, tmp.path(), 42, Some(1.0)).unwrap();
    assert!(p_hidream["pictures"].is_array());
    assert!(p_hidream.get("references").is_none());

    let hidream_turbo = catalog.iter().find(|m| m.name == "hidream-o1-turbo").unwrap();
    let p_hidream_turbo =
        build_request_payload(hidream_turbo, ref_img_item, tmp.path(), 42, Some(1.0)).unwrap();
    assert!(p_hidream_turbo["pictures"].is_array());
    assert!(p_hidream_turbo.get("references").is_none());

    let hunyuan3 = catalog.iter().find(|m| m.name == "hunyuan-image-3").unwrap();
    let p_hy3 = build_request_payload(hunyuan3, ref_img_item, tmp.path(), 42, Some(2.0)).unwrap();
    assert!(p_hy3["pictures"].is_array());
    assert!(p_hy3.get("megapixels").is_none());

    let minimax_h3 = catalog.iter().find(|m| m.name == "minimax-h3").unwrap();
    assert_eq!(minimax_h3.prompt_style, PromptStyle::Beats);
    let p_h3 = build_request_payload(minimax_h3, t2v_item, tmp.path(), 42, None).unwrap();
    assert!(p_h3["beats"].is_array());
    assert!(p_h3["soundscape"].is_string());

    let relayvsr = catalog.iter().find(|m| m.name == "relayvsr").unwrap();
    assert_eq!(relayvsr.prompt_style, PromptStyle::None);
    let p_vsr = build_request_payload(relayvsr, vsr_item, tmp.path(), 42, None).unwrap();
    assert!(p_vsr["video"].is_string());
    assert!(p_vsr.get("prompt").is_none());
}

#[test]
fn video_runner_mp4_validation_resume_and_scorecard_rendering() {
    let dir = tempfile::tempdir().unwrap();
    let bad_file = dir.path().join("bad.mp4");
    std::fs::write(&bad_file, b"not a real mp4 file").unwrap();
    assert!(!is_valid_video_file(&bad_file));

    // Minimal valid ISO BMFF ftyp header >= 128 bytes
    let mut mp4_bytes = vec![0u8; 256];
    mp4_bytes[3] = 24;
    mp4_bytes[4..8].copy_from_slice(b"ftyp");
    mp4_bytes[8..12].copy_from_slice(b"isom");

    let results_dir = dir.path().join("results");
    let video_suite = sample_video_suite();
    let item = &video_suite.items[0];
    let existing_mp4 = results_dir
        .join("ltx-2.5")
        .join("video")
        .join(format!("{}.mp4", item.id));
    std::fs::create_dir_all(existing_mp4.parent().unwrap()).unwrap();
    std::fs::write(&existing_mp4, &mp4_bytes).unwrap();
    assert!(is_valid_video_file(&existing_mp4));

    let catalog = default_model_catalog();
    let ltx = catalog.into_iter().find(|m| m.name == "ltx-2.5").unwrap();
    let proj_dir = dir.path().join("scratch_proj");
    std::fs::create_dir_all(&proj_dir).unwrap();
    std::fs::write(proj_dir.join("project.db"), b"").unwrap();

    let cfg = RunnerConfig {
        project_dir: proj_dir,
        datasets_dir: dir.path().to_path_buf(),
        results_dir: results_dir.clone(),
        dry_run: false,
        overwrite: false,
        ..RunnerConfig::default()
    };
    let target = CheckpointTarget::from_model(ltx);
    let mut prior = crate::runner::run_one(&target, item, &RunnerConfig {
        dry_run: true, ..cfg.clone()
    }).unwrap();
    prior.status = RunStatus::Ok;
    let key = crate::runner::render_key(&target, item, &cfg, prior.request.as_ref().unwrap()).unwrap();
    crate::render_cache::save(&existing_mp4.with_extension("meta.json"), &existing_mp4, &key, &prior, true).unwrap();
    let log = run_suite(&[target], &[item], &cfg).unwrap();
    assert_eq!(log.total, 1);
    assert_eq!(log.skipped_existing, 1);
    assert_eq!(log.records[0].status, RunStatus::SkippedExisting);
    assert!(log.records[0].output_video.is_some());
    assert!(log.records[0].output_image.is_none());

    // Render video + audio scorecard and null-control markdown
    let frames: Vec<RgbImage> = (0..4).map(|i| moving_object_frame(64, 48, i)).collect();
    let mut vmetrics = compute_video_frame_metrics(
        &frames,
        Some(5.0),
        Some((1280, 720)),
        &VideoEvalConfig::default(),
    )
    .unwrap();
    vmetrics.audio = Some(AudioQualityMetrics {
        has_audio: true,
        audio_duration_s: Some(5.0),
        av_duration_delta_s: Some(0.02),
        rms_dbfs: Some(-14.2),
        peak_dbfs: Some(-2.1),
        clipping_ratio: Some(0.0),
        silence_ratio: Some(0.05),
    });

    let mut row = ItemEvalScore {
        model: "ltx-2.5".to_owned(),
        track: EvalTrack::VideoGeneration,
        item_id: item.id.clone(),
        category: item.category.clone(),
        is_human: false,
        expect_scene_change: false,
        status: "ok".to_owned(),
        elapsed_s: Some(18.5),
        output_image: None,
        output_video: Some(existing_mp4.to_string_lossy().into_owned()),
        input_image: None,
        signal: None,
        video: Some(vmetrics),
        copy_paste: None,
        face_id: None,
        vlm: Some(VieScore {
            sc: 8.5,
            pq: Some(8.0),
            overall: 8.5,
            copy_paste_detected: false,
            rationale: "Good motion and audio.".to_owned(),
            raw_response: String::new(),
        }),
        subject_sim: None,
        image_text_sim: None,
        clip_i_sim: None,
        dinov2_i: None,
        dinov2_subject_consistency: None,
        dpg: None,
        ocr: None,
        geneval: None,
        extra_metrics: BTreeMap::new(),
        failure_flags: Vec::new(),
    };
    row.compute_failure_flags(&GateThresholds::default());

    let proto = EvalProtocol::new(
        "cozy_video_quality_benchmark_v1",
        EvalLane::QualityBenchmark,
        vec![ChangeKind::NewWeights],
        42,
    );
    let models = vec!["ltx-2.5".to_owned()];
    let agg = aggregate_report(std::slice::from_ref(&row), &models, &BTreeMap::new());
    let gate = evaluate_gate(&proto, &agg, &GateThresholds::default(), None).unwrap();
    let report = EvalReport::build(
        proto.clone(),
        models,
        vec![EvalTrack::VideoGeneration],
        agg,
        gate,
        vec![row.clone()],
    )
    .unwrap();
    let md = render_markdown_scorecard(&report);
    assert!(md.contains("Track 4 - Video Generation"), "missing video section:\n{md}");
    assert!(md.contains("Audio RMS (dBFS)"), "missing audio column:\n{md}");
    assert!(md.contains("-14.2"), "missing audio RMS value:\n{md}");
    assert!(md.contains("T-SSIM"), "missing temporal SSIM column:\n{md}");

    let mut nc_proto = proto;
    nc_proto.changes = vec![ChangeKind::SeedOnly];
    let nc = measure_null_control(
        std::slice::from_ref(&row),
        std::slice::from_ref(&row),
        &nc_proto,
        0.5,
        0.05,
    )
    .unwrap();
    let nc_md = render_null_control_markdown(&nc, 0.5, 0.05);
    assert!(nc_md.contains("TRANSFERABLE"));
    assert!(nc_md.contains("vlm_overall"));
}

#[test]
fn face_id_weight_discovery_and_video_keyframe_consistency() {
    let dir = tempfile::tempdir().unwrap();
    // Missing weights error clearly
    assert!(discover_face_id_weights(dir.path()).is_err());

    let yunet_path = dir.path().join("yunet_n_2023mar.safetensors");
    let arcface_path = dir.path().join("arcface_ir_se50.safetensors");
    std::fs::write(&yunet_path, b"stub").unwrap();
    std::fs::write(&arcface_path, b"stub").unwrap();

    let (found_y, found_a) = discover_face_id_weights(dir.path()).unwrap();
    assert_eq!(found_y, yunet_path);
    assert_eq!(found_a, arcface_path);

    // Truncated safetensors file fails cleanly with EvalError::Config
    let engine = Engine::cpu(SmArch::Sm89);
    assert!(NativeFaceIdScorer::from_safetensors_files(&yunet_path, &arcface_path, engine.clone()).is_err());

    // Video keyframe FaceID consistency with scripted detector + tiny ArcFace embedder
    let arc_wl = WeightLoader::synthetic_on(engine.clone(), QuantLane::Bf16, 99);
    let arc = ArcFaceResNet::from_loader(&arc_wl, ArcFaceConfig::tiny()).unwrap();
    let embedder = crate::metrics::face_id::PreAlignedArcFaceEmbedder(ArcFaceEmbedder::new(arc, engine));
    let face = make_face(64.0, 64.0, 48.0, 56.0, 0.99);
    let detector = ScriptedDetector::new(vec![vec![face.clone()]; 12]);
    let scorer = FaceIdScorer::new(detector, embedder);

    let frames = vec![gradient_image(128, 128, 10); 4];
    let sim = compute_video_face_id_consistency(&frames, None, &scorer).unwrap();
    assert!(
        sim > 0.99,
        "identical portrait keyframes must have FaceID consistency ~1.0, got {sim}"
    );
}

#[test]
fn real_ffmpeg_mp4_extraction_and_av_scoring_roundtrip() {
    use std::process::Command;

    let dir = tempfile::tempdir().unwrap();
    let mp4_path = dir.path().join("synthetic_av.mp4");
    let synth_out = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-nostdin",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x90:rate=10:duration=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=16000:duration=2",
            "-c:v",
            "mpeg4",
            "-c:a",
            "aac",
            "-shortest",
        ])
        .arg(&mp4_path)
        .output();

    let Ok(out) = synth_out else {
        // ffmpeg not installed in environment; graceful skip verified.
        return;
    };
    if !out.status.success() {
        return;
    }

    assert!(is_valid_video_file(&mp4_path));
    let cfg = VideoEvalConfig {
        keyframe_count: 6,
        ..VideoEvalConfig::default()
    };
    let (metrics, keyframes) = crate::metrics::video::evaluate_video_file(&mp4_path, &cfg)
        .unwrap()
        .expect("ffmpeg is installed so evaluate_video_file must return Some");

    assert_eq!(metrics.width, 160);
    assert_eq!(metrics.height, 90);
    assert!(
        keyframes.len() >= 4 && keyframes.len() <= 6,
        "expected 4..=6 keyframes, got {}",
        keyframes.len()
    );
    assert_eq!(metrics.blank_frame_ratio, 0.0);
    assert!(
        metrics.motion_energy > 0.01,
        "testsrc2 moving counter should have motion_energy > 0.01, got {}",
        metrics.motion_energy
    );
    let audio = metrics.audio.expect("audio metrics present");
    assert!(audio.has_audio);
    // ffmpeg's lavfi `sine` defaults to amplitude 0.125 (-18.06 dBFS peak, ~-21.07 dBFS RMS).
    assert!(
        audio.rms_dbfs.unwrap() > -25.0 && audio.rms_dbfs.unwrap() < -15.0,
        "expected lavfi sine RMS near -21 dBFS, got {:?}",
        audio.rms_dbfs
    );
    assert!(
        audio.silence_ratio.unwrap() < 0.2,
        "continuous sine wave should have low silence_ratio, got {:?}",
        audio.silence_ratio
    );
    assert!(
        audio.av_duration_delta_s.unwrap() < 0.25,
        "expected tight AV sync delta, got {:?}",
        audio.av_duration_delta_s
    );
}

// ============================================================================
// 10. Adversarial Hardening & Regression Tests
// ============================================================================

#[test]
fn path_traversal_and_symlink_escape_rejected_across_manifest_and_sheets() {
    use crate::manifest::verify_suite_references;

    // 1. BenchmarkSuite::validate rejects path-traversal item IDs
    let mut bad_suite = sample_video_suite();
    bad_suite.items[0].id = "../../etc/passwd".to_owned();
    let err = bad_suite.validate().unwrap_err();
    assert!(
        err.to_string().contains("invalid item id"),
        "expected invalid item id refusal, got: {err}"
    );

    // 2. Contact sheet generator rejects path-traversal model labels
    let dir = tempfile::tempdir().unwrap();
    let valid_suite = sample_video_suite();
    let sheet_err = generate_all_contact_sheets(
        &valid_suite.items[..1],
        &["../escape".to_owned()],
        dir.path(),
        dir.path(),
        &[],
        &dir.path().join("sheets"),
        &ContactSheetConfig::default(),
    )
    .unwrap_err();
    assert!(
        sheet_err.to_string().contains("path separators"),
        "expected model traversal refusal, got: {sheet_err}"
    );

    // 3. Symlink escape outside datasets_dir is rejected by verify_suite_references
    #[cfg(unix)]
    {
        let ds_dir = dir.path().join("datasets");
        let outside = dir.path().join("outside_secret.png");
        std::fs::create_dir_all(ds_dir.join("images")).unwrap();
        std::fs::write(&outside, b"secret-bytes").unwrap();
        let link = ds_dir.join("images/leak.png");
        std::os::unix::fs::symlink(&outside, &link).unwrap();

        let mut sym_suite = sample_video_suite();
        sym_suite.items.truncate(1);
        sym_suite.items[0].reference = Some(ReferenceAsset {
            path: Some("images/leak.png".to_owned()),
            url: None,
            sha256: None,
            width: None,
            height: None,
        });
        sym_suite.items[0].input_image = None;
        let sym_err = verify_suite_references(&sym_suite, &ds_dir).unwrap_err();
        assert!(
            sym_err.to_string().contains("escapes datasets_dir"),
            "expected symlink escape refusal, got: {sym_err}"
        );
    }
}

#[test]
fn safetensors_parser_rejects_overlapping_offsets_duplicates_and_size_mismatch() {
    fn write_st(path: &Path, header: serde_json::Value, payload: &[u8]) {
        let hdr_bytes = serde_json::to_vec(&header).unwrap();
        let mut out = Vec::new();
        out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&hdr_bytes);
        out.extend_from_slice(payload);
        std::fs::write(path, out).unwrap();
    }

    let dir = tempfile::tempdir().unwrap();
    let engine = Engine::cpu(SmArch::Sm89);
    let dummy_arc = dir.path().join("arcface.safetensors");
    write_st(
        &dummy_arc,
        json!({ "conv1.weight": { "dtype": "F32", "shape": [2], "data_offsets": [0, 8] } }),
        &[0u8; 8],
    );

    // 1. Overlapping data_offsets rejected
    let overlap_path = dir.path().join("yunet_overlap.safetensors");
    write_st(
        &overlap_path,
        json!({
            "a": { "dtype": "F32", "shape": [2], "data_offsets": [0, 8] },
            "b": { "dtype": "F32", "shape": [2], "data_offsets": [4, 12] }
        }),
        &[0u8; 12],
    );
    let err = NativeFaceIdScorer::from_safetensors_files(&overlap_path, &dummy_arc, engine.clone())
        .err()
        .expect("overlapping offsets must be rejected");
    assert!(
        err.to_string().contains("overlapping data_offsets"),
        "unexpected error: {err}"
    );

    // 2. Duplicate stripped key (`a` and `yunet.a`) rejected
    let dup_path = dir.path().join("yunet_dup.safetensors");
    write_st(
        &dup_path,
        json!({
            "a": { "dtype": "F32", "shape": [2], "data_offsets": [0, 8] },
            "yunet.a": { "dtype": "F32", "shape": [2], "data_offsets": [8, 16] }
        }),
        &[0u8; 16],
    );
    let err2 = NativeFaceIdScorer::from_safetensors_files(&dup_path, &dummy_arc, engine.clone())
        .err()
        .expect("duplicate stripped keys must be rejected");
    assert!(
        err2.to_string().contains("duplicate tensor key"),
        "unexpected error: {err2}"
    );

    // 3. Slice length != shape * dtype rejected
    let mismatch_path = dir.path().join("yunet_mismatch.safetensors");
    write_st(
        &mismatch_path,
        json!({
            "a": { "dtype": "F32", "shape": [4], "data_offsets": [0, 8] }
        }),
        &[0u8; 8],
    );
    let err3 = NativeFaceIdScorer::from_safetensors_files(&mismatch_path, &dummy_arc, engine)
        .err()
        .expect("shape/slice byte mismatch must be rejected");
    assert!(
        err3.to_string().contains("does not match expected"),
        "unexpected error: {err3}"
    );
}

#[test]
fn orbit_payload_always_binds_ref1_and_references() {
    let dir = tempfile::tempdir().unwrap();
    let catalog = default_model_catalog();
    let orbit = catalog.iter().find(|m| m.name == "orbit").unwrap();
    let video_suite = sample_video_suite();

    // Item whose prompt does NOT contain `<ref1>` must have `<ref1> ` automatically prepended
    let i2v_no_tag = video_suite
        .items
        .iter()
        .find(|i| i.id == "test_video_i2v_notag")
        .unwrap();
    assert!(!i2v_no_tag.prompt.contains("<ref1>"));
    let p1 = build_request_payload(orbit, i2v_no_tag, dir.path(), 42, None).unwrap();
    assert!(
        p1["instructions"]
            .as_str()
            .unwrap()
            .starts_with("<ref1> "),
        "orbit payload must bind `<ref1>` in instructions, got: {p1}"
    );
    assert_eq!(p1["references"][0]["name"], json!("ref1"));

    // Item whose prompt already contains `<ref1>` must not duplicate it
    let i2v_with_tag = video_suite
        .items
        .iter()
        .find(|i| i.id == "test_video_i2v_tag")
        .unwrap();
    let p2 = build_request_payload(orbit, i2v_with_tag, dir.path(), 42, None).unwrap();
    assert!(p2["instructions"].as_str().unwrap().contains("<ref1>"));
    assert!(!p2["instructions"].as_str().unwrap().starts_with("<ref1> "));
    assert_eq!(p2["references"][0]["name"], json!("ref1"));
}

#[test]
fn fade_in_video_with_black_first_frame_is_not_flagged_degenerate() {
    let cfg = VideoEvalConfig::default();
    let mut frames = vec![solid_image(64, 48, [0, 0, 0])];
    for i in 1..8 {
        frames.push(moving_object_frame(64, 48, i));
    }
    let first_signal = compute_image_signal_stats(&frames[0]).unwrap();
    assert!(first_signal.is_degenerate, "frame 0 is pure black fade-in");
    let vmetrics = compute_video_frame_metrics(&frames, Some(5.0), None, &cfg).unwrap();
    assert!(vmetrics.blank_frame_ratio < 0.2);

    let mut fade_row = ItemEvalScore {
        model: "ltx-2.5".to_owned(),
        track: EvalTrack::VideoGeneration,
        item_id: "video_fade_in".to_owned(),
        category: "video_t2v".to_owned(),
        is_human: false,
        expect_scene_change: false,
        status: "ok".to_owned(),
        elapsed_s: Some(5.0),
        output_image: None,
        output_video: Some("fade.mp4".to_owned()),
        input_image: None,
        signal: Some(first_signal),
        video: Some(vmetrics),
        copy_paste: None,
        face_id: None,
        vlm: None,
        subject_sim: None,
        image_text_sim: None,
        clip_i_sim: None,
        dinov2_i: None,
        dinov2_subject_consistency: None,
        dpg: None,
        ocr: None,
        geneval: None,
        extra_metrics: BTreeMap::new(),
        failure_flags: Vec::new(),
    };
    fade_row.compute_failure_flags(&GateThresholds::default());
    assert!(
        !fade_row.failure_flags.contains(&FailureFlag::DegenerateOutput),
        "fade-in video with 1/8 black frame must not be flagged DegenerateOutput: {:?}",
        fade_row.failure_flags
    );

    // All-blank video IS still flagged DegenerateOutput
    let all_blank = compute_video_frame_metrics(&vec![solid_image(64, 48, [0, 0, 0]); 8], Some(5.0), None, &cfg).unwrap();
    fade_row.video = Some(all_blank);
    fade_row.compute_failure_flags(&GateThresholds::default());
    assert!(fade_row.failure_flags.contains(&FailureFlag::DegenerateOutput));
}

#[test]
fn audio_metrics_handle_empty_nan_and_inf_pcm_cleanly() {
    let cfg = VideoEvalConfig::default();

    // 1. Empty samples with probed duration -> None loudness/silence/clipping
    let empty_with_dur = compute_audio_metrics(&[], 16_000, Some(2.0), Some(2.0), &cfg);
    assert!(empty_with_dur.has_audio);
    assert!(empty_with_dur.rms_dbfs.is_none());
    assert!(empty_with_dur.peak_dbfs.is_none());
    assert!(empty_with_dur.silence_ratio.is_none());
    assert!(empty_with_dur.clipping_ratio.is_none());

    // 2. All NaN -> None loudness/silence, 0.0 clipping
    let all_nan = compute_audio_metrics(&[f32::NAN; 100], 16_000, Some(1.0), None, &cfg);
    assert!(all_nan.rms_dbfs.is_none());
    assert!(all_nan.peak_dbfs.is_none());
    assert!(all_nan.silence_ratio.is_none());
    assert_eq!(all_nan.clipping_ratio, Some(0.0));

    // 3. All ±Inf -> None loudness/silence, 1.0 clipping
    let all_inf = compute_audio_metrics(
        &[f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY],
        16_000,
        Some(1.0),
        None,
        &cfg,
    );
    assert!(all_inf.rms_dbfs.is_none());
    assert!(all_inf.peak_dbfs.is_none());
    assert!(all_inf.silence_ratio.is_none());
    assert_eq!(all_inf.clipping_ratio, Some(1.0));

    // 4. Mixed finite + NaN + Inf: RMS computed strictly over finite samples, Inf counted as clipped
    let mixed = vec![0.5_f32, -0.5, f32::NAN, f32::INFINITY];
    let m = compute_audio_metrics(&mixed, 16_000, Some(1.0), None, &cfg);
    assert!(
        (m.rms_dbfs.unwrap() - (-6.0206)).abs() < 0.05,
        "RMS over [0.5, -0.5] should be -6.02 dBFS, got {:?}",
        m.rms_dbfs
    );
    assert_eq!(m.clipping_ratio, Some(0.25));
    assert_eq!(m.silence_ratio, Some(0.0));
}

#[test]
fn compare_reports_detects_video_and_audio_regressions_and_face_id_consistency() {
    let make_video_report = |temporal_ssim: f64,
                             temporal_flicker: f64,
                             motion_energy: f64,
                             audio_rms: f64,
                             face_cons: f64| {
        let mut row = ItemEvalScore {
            model: "ltx-2.5".to_owned(),
            track: EvalTrack::VideoGeneration,
            item_id: "video_av_01".to_owned(),
            category: "video_av".to_owned(),
            is_human: true,
            expect_scene_change: false,
            status: "ok".to_owned(),
            elapsed_s: Some(15.0),
            output_image: None,
            output_video: Some("clip.mp4".to_owned()),
            input_image: None,
            signal: None,
            video: Some(crate::metrics::video::VideoQualityMetrics {
                frame_count: 8,
                video_duration_s: Some(5.0),
                width: 1280,
                height: 720,
                blank_frame_ratio: 0.0,
                frozen_frame_ratio: 0.0,
                motion_energy,
                mean_temporal_ssim: temporal_ssim,
                temporal_flicker,
                subject_consistency: 0.95,
                face_id_consistency: Some(face_cons),
                dinov2_subject_consistency: None,
                audio: Some(AudioQualityMetrics {
                    has_audio: true,
                    audio_duration_s: Some(5.0),
                    av_duration_delta_s: Some(0.01),
                    rms_dbfs: Some(audio_rms),
                    peak_dbfs: Some(-1.0),
                    clipping_ratio: Some(0.0),
                    silence_ratio: Some(0.0),
                }),
            }),
            copy_paste: None,
            face_id: None,
            vlm: Some(VieScore {
                sc: 8.5,
                pq: Some(8.5),
                overall: 8.5,
                copy_paste_detected: false,
                rationale: "ok".to_owned(),
                raw_response: String::new(),
            }),
            subject_sim: None,
            image_text_sim: None,
            clip_i_sim: None,
            dinov2_i: None,
            dinov2_subject_consistency: None,
            dpg: None,
            ocr: None,
            geneval: None,
            extra_metrics: BTreeMap::new(),
            failure_flags: Vec::new(),
        };
        row.compute_failure_flags(&GateThresholds::default());
        let proto = EvalProtocol::new(
            "cozy_video_quality_benchmark_v1",
            EvalLane::QualityBenchmark,
            vec![ChangeKind::NewWeights],
            42,
        );
        let models = vec!["ltx-2.5".to_owned()];
        let agg = aggregate_report(std::slice::from_ref(&row), &models, &BTreeMap::new());
        let gate = evaluate_gate(&proto, &agg, &GateThresholds::default(), None).unwrap();
        EvalReport::build(
            proto,
            models,
            vec![EvalTrack::VideoGeneration],
            agg,
            gate,
            vec![row],
        )
        .unwrap()
    };

    let base = make_video_report(0.92, 0.01, 0.12, -12.0, 0.85);
    let cand = make_video_report(0.75, 0.09, 0.05, -24.0, 0.65);

    assert_eq!(base.aggregates["ltx-2.5"].face_id_consistency.as_ref().unwrap().mean, 0.85);
    let scorecard_md = render_markdown_scorecard(&base);
    assert!(scorecard_md.contains("FaceID Cons."), "expected FaceID Cons. column:\n{scorecard_md}");

    let cmp = compare_reports(&base, &cand, &ComparisonConfig::default()).unwrap();
    assert_eq!(cmp.verdict, Verdict::Fail);
    assert!(cmp.regressions.iter().any(|r| r.contains("temporal SSIM")));
    assert!(cmp.regressions.iter().any(|r| r.contains("temporal flicker")));
    assert!(cmp.regressions.iter().any(|r| r.contains("motion energy")));
    assert!(cmp.regressions.iter().any(|r| r.contains("audio RMS")));
    assert!(cmp.regressions.iter().any(|r| r.contains("video FaceID consistency")));

    let cmp_md = render_comparison_markdown(&cmp);
    assert!(cmp_md.contains("T-SSIM Δ"), "expected video columns in comparison markdown:\n{cmp_md}");
    assert!(cmp_md.contains("Audio RMS Δ"), "expected audio column in comparison markdown:\n{cmp_md}");
}

// ============================================================================
// Native Batched `cozy run qwen3.5/ask` VLM Judge (`VlmBackend::CozyRun`)
// ============================================================================

#[test]
fn cozy_run_vlm_payload_bounds_and_command_format() {
    // Empty batch refused
    assert!(build_cozy_run_ask_payload(&[], "", 512, 0.0, 0).is_err());

    // Over 16 prompts refused
    let too_many: Vec<CozyRunPromptInput> = (0..=MAX_COZY_RUN_BATCH_SIZE)
        .map(|i| CozyRunPromptInput {
            text: format!("prompt {i}"),
            images: vec![],
            videos: vec![],
        })
        .collect();
    assert!(build_cozy_run_ask_payload(&too_many, "", 512, 0.0, 0).is_err());

    // Empty prompt text refused
    assert!(
        build_cozy_run_ask_payload(
            &[CozyRunPromptInput {
                text: "   ".to_owned(),
                images: vec![],
                videos: vec![],
            }],
            "",
            512,
            0.0,
            0,
        )
        .is_err()
    );

    // >4 videos in one prompt refused
    assert!(
        build_cozy_run_ask_payload(
            &[CozyRunPromptInput {
                text: "score".to_owned(),
                images: vec![],
                videos: (0..5).map(|i| std::path::PathBuf::from(format!("/tmp/v{i}.mp4"))).collect(),
            }],
            "",
            512,
            0.0,
            0,
        )
        .is_err()
    );

    // Valid mixed batch (image + native video)
    let prompts = vec![
        CozyRunPromptInput {
            text: "Score image 1".to_owned(),
            images: vec![
                std::path::PathBuf::from("/tmp/ref.png"),
                std::path::PathBuf::from("/tmp/out.png"),
            ],
            videos: vec![],
        },
        CozyRunPromptInput {
            text: "Score video 1".to_owned(),
            images: vec![],
            videos: vec![std::path::PathBuf::from("/tmp/clip.mp4")],
        },
    ];
    let payload = build_cozy_run_ask_payload(&prompts, "strict json", 512, 0.0, 0).unwrap();
    assert_eq!(payload["thinking"], json!(false));
    assert_eq!(payload["temperature"], json!(0.0));
    assert_eq!(payload["seed"], json!(0));
    assert_eq!(payload["max_tokens"], json!(512));
    assert_eq!(payload["system"], json!("strict json"));
    assert_eq!(payload["prompts"].as_array().unwrap().len(), 2);
    assert_eq!(
        payload["prompts"][0]["images"],
        json!(["/tmp/ref.png", "/tmp/out.png"])
    );
    assert_eq!(payload["prompts"][1]["videos"], json!(["/tmp/clip.mp4"]));

    // Command construction for qwen3.5/ask, qwen3/ask, qwen3.6/ask
    let argv = build_cozy_run_vlm_command(
        "cozy",
        "qwen3.5/ask",
        Path::new("/tmp/req.json"),
        "kakeru",
    );
    assert_eq!(
        argv,
        vec![
            "cozy",
            "run",
            "qwen3.5/ask",
            "--input",
            "/tmp/req.json",
            "--json",
            "-y",
            "--on",
            "kakeru"
        ]
    );
    let argv_36 = build_cozy_run_vlm_command("cozy", "qwen3.6/ask", Path::new("/tmp/r.json"), "");
    assert!(!argv_36.iter().any(|a| a == "--on"));
    assert_eq!(argv_36[2], "qwen3.6/ask");
}

#[test]
fn cozy_run_vlm_ndjson_parsing_and_reasoning_alias() {
    let ndjson = concat!(
        "{\"type\":\"run.created\",\"sequence_number\":1,\"run\":{\"status\":\"queued\"}}\n",
        "{\"type\":\"run.in_progress\",\"sequence_number\":2,\"run\":{\"status\":\"in_progress\"}}\n",
        "{\"type\":\"run.completed\",\"sequence_number\":3,\"run\":{\"status\":\"completed\",\"result\":{\"texts\":[\"<think>checking</think>```json\\n{\\\"SC\\\": 9, \\\"PQ\\\": 8.5, \\\"reasoning\\\": \\\"crisp match\\\"}\\n```\",\"{\\\"SC\\\": 4, \\\"PQ\\\": 9, \\\"copy_paste_detected\\\": true, \\\"rationale\\\": \\\"copied input\\\"}\"]}}}\n",
    );
    let texts = parse_cozy_run_texts(ndjson, 2).unwrap();
    assert_eq!(texts.len(), 2);

    let v0 = parse_viescore_response(&texts[0]).unwrap();
    assert_eq!(v0.sc, 9.0);
    assert_eq!(v0.pq, Some(8.5));
    assert_eq!(v0.rationale, "crisp match");
    assert!(!v0.copy_paste_detected);

    let v1 = parse_viescore_response(&texts[1]).unwrap();
    assert_eq!(v1.sc, 4.0);
    assert_eq!(v1.pq, Some(9.0));
    assert!(v1.copy_paste_detected);
    assert_eq!(v1.rationale, "copied input");

    // Wrong count is rejected cleanly
    assert!(parse_cozy_run_texts(ndjson, 3).is_err());

    // Failed run surfaces structured reason
    let failed = "{\"type\":\"run.failed\",\"sequence_number\":2,\"run\":{\"status\":\"failed\",\"reason\":{\"code\":\"oom\",\"message\":\"GPU OOM on worker\"}}}\n";
    let err = parse_cozy_run_texts(failed, 1).unwrap_err();
    assert!(err.to_string().contains("GPU OOM on worker"));
}

#[test]
fn cozy_run_vlm_rejects_forbidden_project_dirs() {
    for bad in ["/tmp/Desktop/vlm_proj", "/tmp/Documents/eval", "/tmp/my_documents/run"] {
        let judge = CozyLlamaJudge::from_cozy_run(
            "cozy",
            "local",
            "qwen3.5/ask",
            bad,
        );
        assert!(matches!(judge.backend(), VlmBackend::CozyRun { .. }));
        let req = VlmRequest {
            prompt: "score".to_owned(),
            images: vec![],
            videos: vec![],
            max_tokens: 128,
            temperature: 0.0,
            seed: 0,
        };
        let err = judge.complete(&req).unwrap_err();
        assert!(
            matches!(err, EvalError::ProtectedProjectPath(_)),
            "expected ProtectedProjectPath for {bad}, got {err:?}"
        );
    }
}

#[cfg(unix)]
#[test]
fn cozy_run_vlm_batched_execution_chunks_images_and_native_video() {
    use std::os::unix::fs::PermissionsExt;

    let tmp = tempfile::tempdir().unwrap();
    let proj_dir = tmp.path().join("vlm_scratch_proj");
    std::fs::create_dir_all(&proj_dir).unwrap();
    // Pre-mark as initialized scratch project so fake binary only receives `cozy run`.
    std::fs::write(proj_dir.join("project.db"), b"scratch").unwrap();

    let call_log = tmp.path().join("calls.log");
    let fake_cozy = tmp.path().join("fake_cozy.sh");
    let script = format!(
        r#"#!/usr/bin/env bash
set -euo pipefail
REQ=""
TARGET="${{2:-}}"
shift 1 || true
while [[ $# -gt 0 ]]; do
  case "$1" in
    --input) REQ="$2"; shift 2 ;;
    *) shift 1 ;;
  esac
done
# Count prompts in request JSON by counting occurrences of '"text":'
COUNT=$(grep -c '"text":' "$REQ")
HAS_VID=$(grep -c '\.mp4' "$REQ" || true)
echo "$TARGET count=$COUNT has_vid=$HAS_VID" >> "{log}"
TEXTS=""
for ((i=0; i<COUNT; i++)); do
  ENTRY="\"{{\\\"SC\\\": 8.5, \\\"PQ\\\": 9.0, \\\"copy_paste_detected\\\": false, \\\"reasoning\\\": \\\"batch item $i\\\"}}\""
  if [[ -n "$TEXTS" ]]; then TEXTS="$TEXTS,$ENTRY"; else TEXTS="$ENTRY"; fi
done
printf '{{"type":"run.created","sequence_number":1,"run":{{"status":"queued"}}}}\n'
printf '{{"type":"run.completed","sequence_number":2,"run":{{"status":"completed","result":{{"texts":[%s]}}}}}}\n' "$TEXTS"
"#,
        log = call_log.display()
    );
    std::fs::write(&fake_cozy, script).unwrap();
    let mut perms = std::fs::metadata(&fake_cozy).unwrap().permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&fake_cozy, perms).unwrap();

    let backend = CozyLlamaJudge::from_cozy_run(&fake_cozy, "kakeru", "qwen3.5/ask", &proj_dir)
        .with_batch_size(2);
    assert_eq!(backend.batch_size(), 2);
    let judge = VieScoreJudge::new(backend);
    assert!(judge.supports_native_video());

    let img_a = gradient_image(32, 32, 0);
    let img_b = gradient_image(32, 32, 40);
    let fake_mp4 = tmp.path().join("clip.mp4");
    let mut mp4_bytes = vec![0u8; 256];
    mp4_bytes[4..8].copy_from_slice(b"ftyp");
    std::fs::write(&fake_mp4, &mp4_bytes).unwrap();

    let suite = sample_image_suite();
    let t2i_item = &suite.items[0];
    let ref_item = suite
        .items
        .iter()
        .find(|it| it.track == EvalTrack::ReferenceIdentity)
        .unwrap();
    let vid_suite = sample_video_suite();
    let vid_item = &vid_suite.items[0];

    // 5 items with batch_size=2 -> 3 cozy run calls (2 + 2 + 1)
    let batch = vec![
        VlmBatchItem {
            item: t2i_item,
            media: VlmBatchMedia::Image(&img_a),
            references: vec![],
        },
        VlmBatchItem {
            item: ref_item,
            media: VlmBatchMedia::Image(&img_b),
            references: vec![&img_a],
        },
        VlmBatchItem {
            item: t2i_item,
            media: VlmBatchMedia::Image(&img_b),
            references: vec![],
        },
        VlmBatchItem {
            item: ref_item,
            media: VlmBatchMedia::Image(&img_a),
            references: vec![&img_b],
        },
        VlmBatchItem {
            item: vid_item,
            media: VlmBatchMedia::VideoFile(&fake_mp4),
            references: vec![],
        },
    ];
    let scores = judge.judge_batch(&batch).unwrap();
    assert_eq!(scores.len(), 5);
    for s in &scores {
        assert_eq!(s.sc, 8.5);
        assert_eq!(s.pq, Some(9.0));
        assert_eq!(s.overall, 8.5);
    }

    let log_text = std::fs::read_to_string(&call_log).unwrap();
    let lines: Vec<&str> = log_text.lines().collect();
    assert_eq!(lines.len(), 3, "expected 3 batched calls (2+2+1), got:\n{log_text}");
    assert!(lines[0].contains("qwen3.5/ask count=2 has_vid=0"));
    assert!(lines[1].contains("qwen3.5/ask count=2 has_vid=0"));
    assert!(lines[2].contains("qwen3.5/ask count=1 has_vid=1"));

    // Also verify single-item judge_video_file & judge_image convenience methods
    let single_vid = judge.judge_video_file(vid_item, &fake_mp4, None).unwrap();
    assert_eq!(single_vid.sc, 8.5);
    let single_img = judge.judge_image(t2i_item, &img_a, None).unwrap();
    assert_eq!(single_img.pq, Some(9.0));
}

// ============================================================================
// Native Pure-Rust Strassen CLIP-I & CLIP-T Scorer (`metrics::clip`)
// ============================================================================

#[test]
fn clip_cosine_and_l2_normalize_math_and_bounds() {
    // Identical & scaled vectors -> 1.0
    assert_eq!(clip_cosine_similarity(&[1.0, 2.0, 3.0], &[2.0, 4.0, 6.0]).unwrap(), 1.0);
    // Orthogonal vectors -> 0.0
    assert_eq!(clip_cosine_similarity(&[1.0, 0.0, 0.0], &[0.0, 1.0, 0.0]).unwrap(), 0.0);
    // Opposite vectors -> -1.0
    assert_eq!(clip_cosine_similarity(&[3.0, -4.0], &[-3.0, 4.0]).unwrap(), -1.0);

    // L2 unit norm property
    let u = l2_normalize_f64(&[3.0, 4.0]).unwrap();
    assert!((u[0] - 0.6).abs() < 1e-12);
    assert!((u[1] - 0.8).abs() < 1e-12);

    // Error bounds: empty, dim mismatch, zero norm, NaN/Inf
    assert!(l2_normalize_f64(&[]).is_err());
    assert!(l2_normalize_f64(&[0.0, 0.0]).is_err());
    assert!(l2_normalize_f64(&[1.0, f64::NAN]).is_err());
    assert!(l2_normalize_f64(&[f64::INFINITY, 1.0]).is_err());
    assert!(clip_cosine_similarity(&[1.0, 2.0], &[1.0]).is_err());
    assert!(clip_cosine_similarity(&[], &[]).is_err());
}

#[test]
fn clip_config_validation_and_preprocessing_bounds() {
    assert!(ClipVisionConfig::openai_vit_b_32().validate().is_ok());
    assert!(ClipVisionConfig::openai_vit_l_14().validate().is_ok());
    assert!(ClipVisionConfig::openclip_vit_h_14().validate().is_ok());
    assert!(ClipTextConfig::openai_vit_b_32().validate().is_ok());
    assert!(ClipTextConfig::openai_vit_l_14().validate().is_ok());
    assert!(ClipTextConfig::openclip_vit_h_14().validate().is_ok());

    let mut bad_v = ClipVisionConfig::tiny_test();
    bad_v.patch_size = 7; // does not divide image_size=16
    assert!(bad_v.validate().is_err());

    let mut bad_v2 = ClipVisionConfig::tiny_test();
    bad_v2.projection_dim = 0; // invalid when with_projection=true
    assert!(bad_v2.validate().is_err());

    let mut bad_t = ClipTextConfig::tiny_test();
    bad_t.num_attention_heads = 3; // does not divide hidden_size=16
    assert!(bad_t.validate().is_err());

    // Shortest-edge resize aspect ratio preservation
    assert_eq!(clip_shortest_edge_resize_hw(100, 200, 224).unwrap(), (448, 224));
    assert_eq!(clip_shortest_edge_resize_hw(200, 100, 224).unwrap(), (224, 448));
    assert_eq!(clip_shortest_edge_resize_hw(64, 64, 16).unwrap(), (16, 16));
    assert!(clip_shortest_edge_resize_hw(0, 64, 16).is_err());

    // Preprocessor shape & buffer validation
    let img = gradient_image(24, 16, 0);
    let chw = preprocess_clip_image_rgb_u8(&img.data, img.width, img.height, 16).unwrap();
    assert_eq!(chw.len(), 3 * 16 * 16);
    assert!(chw.iter().all(|v| v.is_finite()));
    assert!(preprocess_clip_image_rgb_u8(&[0u8; 10], 24, 16, 16).is_err());
}

fn build_tiny_clip_tokenizer() -> ClipTokenizer {
    let mut vocab = serde_json::Map::new();
    vocab.insert("!".to_owned(), json!(0));
    vocab.insert("red</w>".to_owned(), json!(1));
    vocab.insert("blue</w>".to_owned(), json!(2));
    vocab.insert("fox</w>".to_owned(), json!(3));
    vocab.insert("cat</w>".to_owned(), json!(4));
    vocab.insert("<|startoftext|>".to_owned(), json!(62));
    vocab.insert("<|endoftext|>".to_owned(), json!(63));
    let vocab_bytes = serde_json::to_vec(&serde_json::Value::Object(vocab)).unwrap();
    let merges_bytes = b"#version: 0.2\n";
    ClipTokenizer::from_vocab_and_merges(&vocab_bytes, merges_bytes, 16).unwrap()
}

fn write_synthetic_safetensors(
    path: &Path,
    tensors: &[(&str, Vec<usize>, Vec<f32>)],
) {
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, shape, vals) in tensors {
        let start = payload.len();
        for &v in vals {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let end = payload.len();
        header.insert(
            (*name).to_owned(),
            json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&header_bytes);
    file_bytes.extend_from_slice(&payload);
    std::fs::write(path, file_bytes).unwrap();
}

fn deterministic_f32_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((s >> 33) as f32) / (u32::MAX as f32 * 0.5) - 1.0;
        out.push(u * scale);
    }
    out
}

#[test]
fn native_strassen_clip_end_to_end_safetensors_clip_i_and_clip_t_and_scorecard() {
    let vcfg = ClipVisionConfig::tiny_test();
    let tcfg = ClipTextConfig::tiny_test();
    let h = vcfg.hidden_size;
    let inter = vcfg.intermediate_size;
    let proj = vcfg.projection_dim;
    let n_tokens = vcfg.num_tokens();

    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let add = |out: &mut Vec<(String, Vec<usize>, Vec<f32>)>,
               name: String,
               shape: Vec<usize>,
               seed: u64,
               scale: f32| {
        let numel: usize = shape.iter().product();
        out.push((name, shape, deterministic_f32_vec(seed, numel, scale)));
    };
    let add_ones = |out: &mut Vec<(String, Vec<usize>, Vec<f32>)>, name: String, len: usize| {
        out.push((name, vec![len], vec![1.0_f32; len]));
    };
    let add_zeros = |out: &mut Vec<(String, Vec<usize>, Vec<f32>)>, name: String, len: usize| {
        out.push((name, vec![len], vec![0.0_f32; len]));
    };

    // Vision tower weights (Xavier-scale ~1/sqrt(h) so attention & MLP mix patch tokens into CLS)
    add(&mut tensors, "vision_model.embeddings.class_embedding".into(), vec![h], 1, 0.25);
    add(
        &mut tensors,
        "vision_model.embeddings.patch_embedding.weight".into(),
        vec![h, 3, vcfg.patch_size, vcfg.patch_size],
        2,
        0.5,
    );
    add(
        &mut tensors,
        "vision_model.embeddings.position_embedding.weight".into(),
        vec![n_tokens, h],
        3,
        0.2,
    );
    add_ones(&mut tensors, "vision_model.pre_layrnorm.weight".into(), h);
    add_zeros(&mut tensors, "vision_model.pre_layrnorm.bias".into(), h);
    for l in 0..vcfg.num_hidden_layers {
        let p = format!("vision_model.encoder.layers.{l}");
        add_ones(&mut tensors, format!("{p}.layer_norm1.weight"), h);
        add_zeros(&mut tensors, format!("{p}.layer_norm1.bias"), h);
        for (k, sd) in [("q_proj", 10), ("k_proj", 11), ("v_proj", 12), ("out_proj", 13)] {
            add(&mut tensors, format!("{p}.self_attn.{k}.weight"), vec![h, h], (l as u64 + 1) * 100 + sd, 0.6);
            add_zeros(&mut tensors, format!("{p}.self_attn.{k}.bias"), h);
        }
        add_ones(&mut tensors, format!("{p}.layer_norm2.weight"), h);
        add_zeros(&mut tensors, format!("{p}.layer_norm2.bias"), h);
        add(&mut tensors, format!("{p}.mlp.fc1.weight"), vec![inter, h], (l as u64 + 1) * 100 + 20, 0.5);
        add_zeros(&mut tensors, format!("{p}.mlp.fc1.bias"), inter);
        add(&mut tensors, format!("{p}.mlp.fc2.weight"), vec![h, inter], (l as u64 + 1) * 100 + 21, 0.5);
        add_zeros(&mut tensors, format!("{p}.mlp.fc2.bias"), h);
    }
    add_ones(&mut tensors, "vision_model.post_layernorm.weight".into(), h);
    add_zeros(&mut tensors, "vision_model.post_layernorm.bias".into(), h);
    add(&mut tensors, "visual_projection.weight".into(), vec![proj, h], 99, 0.5);

    // Text tower weights (combined in the same safetensors file!)
    add(
        &mut tensors,
        "text_model.embeddings.token_embedding.weight".into(),
        vec![tcfg.vocab_size, tcfg.hidden_size],
        201,
        0.2,
    );
    add(
        &mut tensors,
        "text_model.embeddings.position_embedding.weight".into(),
        vec![tcfg.max_position_embeddings, tcfg.hidden_size],
        202,
        0.1,
    );
    for l in 0..tcfg.num_hidden_layers {
        let p = format!("text_model.encoder.layers.{l}");
        add_ones(&mut tensors, format!("{p}.layer_norm1.weight"), tcfg.hidden_size);
        add_zeros(&mut tensors, format!("{p}.layer_norm1.bias"), tcfg.hidden_size);
        for (k, sd) in [("q_proj", 30), ("k_proj", 31), ("v_proj", 32), ("out_proj", 33)] {
            add(
                &mut tensors,
                format!("{p}.self_attn.{k}.weight"),
                vec![tcfg.hidden_size, tcfg.hidden_size],
                (l as u64 + 1) * 200 + sd,
                0.1,
            );
            add_zeros(&mut tensors, format!("{p}.self_attn.{k}.bias"), tcfg.hidden_size);
        }
        add_ones(&mut tensors, format!("{p}.layer_norm2.weight"), tcfg.hidden_size);
        add_zeros(&mut tensors, format!("{p}.layer_norm2.bias"), tcfg.hidden_size);
        add(
            &mut tensors,
            format!("{p}.mlp.fc1.weight"),
            vec![tcfg.intermediate_size, tcfg.hidden_size],
            (l as u64 + 1) * 200 + 40,
            0.1,
        );
        add_zeros(&mut tensors, format!("{p}.mlp.fc1.bias"), tcfg.intermediate_size);
        add(
            &mut tensors,
            format!("{p}.mlp.fc2.weight"),
            vec![tcfg.hidden_size, tcfg.intermediate_size],
            (l as u64 + 1) * 200 + 41,
            0.1,
        );
        add_zeros(&mut tensors, format!("{p}.mlp.fc2.bias"), tcfg.hidden_size);
    }
    add_ones(&mut tensors, "text_model.final_layer_norm.weight".into(), tcfg.hidden_size);
    add_zeros(&mut tensors, "text_model.final_layer_norm.bias".into(), tcfg.hidden_size);
    add(&mut tensors, "text_projection.weight".into(), vec![tcfg.projection_dim, tcfg.hidden_size], 299, 0.2);
    tensors.push(("logit_scale".to_owned(), vec![1], vec![80.0_f32.ln()]));

    let tmp = tempfile::tempdir().unwrap();
    let weights_path = tmp.path().join("clip_tiny.safetensors");
    let refs: Vec<(&str, Vec<usize>, Vec<f32>)> = tensors
        .iter()
        .map(|(k, s, v)| (k.as_str(), s.clone(), v.clone()))
        .collect();
    write_synthetic_safetensors(&weights_path, &refs);

    // Write matching vocab.json + merges.txt directory for tokenizer loading
    let tok_dir = tmp.path().join("tokenizer");
    std::fs::create_dir_all(&tok_dir).unwrap();
    let _ = build_tiny_clip_tokenizer();
    std::fs::write(
        tok_dir.join("vocab.json"),
        serde_json::to_vec(&json!({
            "!": 0,
            "red</w>": 1,
            "blue</w>": 2,
            "fox</w>": 3,
            "cat</w>": 4,
            "<|startoftext|>": 62,
            "<|endoftext|>": 63
        }))
        .unwrap(),
    )
    .unwrap();
    std::fs::write(tok_dir.join("merges.txt"), b"#version: 0.2\n").unwrap();

    // Load combined vision+text checkpoint from safetensors + tokenizer dir
    let engine = Engine::cpu(SmArch::Sm89);
    let scorer = NativeClipScorer::from_safetensors_files(
        &weights_path,
        None,
        Some(&tok_dir),
        engine.clone(),
    )
    .unwrap();
    assert!(scorer.has_text_encoder());
    assert_eq!(scorer.vision_config().image_size, 16);
    assert_eq!(scorer.vision_config().patch_size, 8);
    assert_eq!(scorer.vision_config().activation, ClipActivation::QuickGelu);
    assert_eq!(scorer.text_config().unwrap().projection_dim, 12);

    let img_grad = gradient_image(24, 24, 0);
    let img_checker = checkerboard_image(24, 24, 4, [240, 20, 20], [10, 220, 240]);

    // CLIP-I: self-similarity must be 1.0; distinct image must be finite and < 1.0
    let self_sim = scorer.clip_image_similarity(&img_grad, &img_grad).unwrap();
    assert!(
        (self_sim - 1.0).abs() < 1e-4,
        "expected CLIP-I self-similarity 1.0, got {self_sim}"
    );
    let diff_sim = scorer.clip_image_similarity(&img_grad, &img_checker).unwrap();
    assert!((-1.0..=1.0).contains(&diff_sim));
    assert!(diff_sim < 0.9999, "expected distinct images to have CLIP-I < 1.0, got {diff_sim}");

    // CLIP-T: deterministic & in [-1.0, 1.0]
    let t_sim_1 = scorer.clip_text_similarity("red fox", &img_grad).unwrap();
    let t_sim_2 = scorer.clip_text_similarity("red fox", &img_grad).unwrap();
    assert!((-1.0..=1.0).contains(&t_sim_1));
    assert_eq!(t_sim_1, t_sim_2);

    // PickScore preset: reads checkpoint `logit_scale` (~80.0) and scales cosine accurately
    let pick_scorer =
        NativeClipScorer::from_pickscore_files(&weights_path, &tok_dir, engine.clone()).unwrap();
    assert!(pick_scorer.backend_label().starts_with("strassen:pickscore("));
    assert!((pick_scorer.logit_scale() - 80.0).abs() < 1e-2);
    let ps = pick_scorer.pick_score("red fox", &img_grad).unwrap();
    assert!((ps - t_sim_1 * 80.0).abs() < 0.05, "ps={ps}, t_sim_1={t_sim_1}");

    // Vision-only mode (no tokenizer) scores CLIP-I cleanly and refuses CLIP-T
    let vision_only =
        NativeClipScorer::from_safetensors_files(&weights_path, None, None, engine).unwrap();
    assert!(!vision_only.has_text_encoder());
    assert!((vision_only.clip_image_similarity(&img_grad, &img_grad).unwrap() - 1.0).abs() < 1e-4);
    assert!(vision_only.clip_text_similarity("red fox", &img_grad).is_err());

    // Aggregate & scorecard rendering include CLIP-I (and omit retired CLIP-T/PickScore)
    let mut row = ItemEvalScore {
        model: "flux-3".to_owned(),
        track: EvalTrack::ReferenceIdentity,
        item_id: "ref_clip_01".to_owned(),
        category: "subject".to_owned(),
        is_human: false,
        expect_scene_change: true,
        status: "ok".to_owned(),
        elapsed_s: Some(4.2),
        output_image: None,
        output_video: None,
        input_image: None,
        signal: None,
        video: None,
        copy_paste: None,
        face_id: None,
        vlm: Some(VieScore {
            sc: 8.5,
            pq: Some(9.0),
            overall: 8.5,
            copy_paste_detected: false,
            rationale: "good".to_owned(),
            raw_response: String::new(),
        }),
        subject_sim: Some(0.81),
        image_text_sim: Some(t_sim_1),
        clip_i_sim: Some(diff_sim),
        dinov2_i: None,
        dinov2_subject_consistency: None,
        dpg: None,
        ocr: None,
        geneval: None,
        extra_metrics: BTreeMap::new(),
        failure_flags: Vec::new(),
    };
    row.compute_failure_flags(&GateThresholds::default());
    let models = vec!["flux-3".to_owned()];
    let agg = aggregate_report(&[row.clone()], &models, &BTreeMap::new());
    assert_eq!(agg["flux-3"].clip_i_sim.as_ref().unwrap().mean, diff_sim);
    assert_eq!(
        agg["flux-3"].tracks[&EvalTrack::ReferenceIdentity]
            .clip_i_sim
            .as_ref()
            .unwrap()
            .mean,
        diff_sim
    );

    let mut proto = EvalProtocol::new(
        "clip-test",
        EvalLane::QualityBenchmark,
        vec![ChangeKind::NewWeights],
        42,
    );
    proto.clip_backend = scorer.backend_label().to_owned();
    let gate = evaluate_gate(&proto, &agg, &GateThresholds::default(), None).unwrap();
    let report = EvalReport::build(
        proto,
        models,
        vec![EvalTrack::ReferenceIdentity],
        agg,
        gate,
        vec![row],
    )
    .unwrap();
    let md = render_markdown_scorecard(&report);
    assert!(md.contains("CLIP-I"), "expected CLIP-I column in scorecard:\n{md}");
    assert!(!md.contains("CLIP-T"), "CLIP-T must be omitted from primary scorecard:\n{md}");
    assert!(md.contains("**CLIP:** `strassen:clip-i+t"), "expected CLIP backend header:\n{md}");

    // Verify CLIP-I matches projected image embeddings
    let proj_a = scorer.encode_image_projected(&img_grad).unwrap();
    let proj_b = scorer.encode_image_projected(&img_checker).unwrap();
    let expected_proj_sim = clip_cosine_similarity(&proj_a, &proj_b).unwrap();
    assert_eq!(diff_sim, expected_proj_sim);
}

#[test]
fn cozy_run_vlm_ignores_run_log_text_and_fails_on_run_failed() {
    // Regression test [P0]: `run.log` carries top-level `"text"`, which MUST NOT be treated as a
    // single-item result when `expected_count == 1` and the run subsequently fails.
    let ndjson = concat!(
        "{\"type\":\"run.created\",\"sequence_number\":1,\"run\":{\"status\":\"queued\"}}\n",
        "{\"type\":\"run.log\",\"sequence_number\":2,\"at_ms\":1000,\"level\":\"info\",\"text\":\"loading qwen3.5 weights\"}\n",
        "{\"type\":\"run.failed\",\"sequence_number\":3,\"run\":{\"status\":\"failed\",\"reason\":{\"code\":\"oom\",\"message\":\"worker ran out of VRAM\"}}}\n",
    );
    let err = parse_cozy_run_texts(ndjson, 1).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("worker ran out of VRAM"),
        "expected failure reason, got: {msg}"
    );
    assert!(
        !msg.contains("loading qwen3.5 weights"),
        "must not leak run.log text as result: {msg}"
    );

    // Even if only `run.log` appeared without `run.completed`, it must return Err.
    let log_only = "{\"type\":\"run.log\",\"sequence_number\":1,\"at_ms\":1,\"level\":\"info\",\"text\":\"still running\"}\n";
    assert!(parse_cozy_run_texts(log_only, 1).is_err());

    // A `run.completed` followed by `run.failed` must still fail loudly.
    let completed_then_failed = concat!(
        "{\"type\":\"run.completed\",\"sequence_number\":1,\"run\":{\"status\":\"completed\",\"result\":{\"texts\":[\"{\\\"SC\\\":9,\\\"PQ\\\":9}\"]}}}\n",
        "{\"type\":\"run.failed\",\"sequence_number\":2,\"run\":{\"status\":\"failed\",\"reason\":{\"code\":\"export\",\"message\":\"post-run failure\"}}}\n",
    );
    let err2 = parse_cozy_run_texts(completed_then_failed, 1).unwrap_err();
    assert!(err2.to_string().contains("post-run failure"));
}

#[test]
fn vlm_target_and_machine_validation_rejects_flags_empty_and_whitespace() {
    assert!(validate_vlm_target("qwen3.5/ask").is_ok());
    assert!(validate_vlm_target("qwen3/ask").is_ok());
    assert!(validate_vlm_target("qwen3.6/ask").is_ok());
    assert!(validate_vlm_machine("kakeru").is_ok());
    assert!(validate_vlm_machine("local").is_ok());

    for bad in ["", "   ", "-x", "--on=evil", "qwen3.5/ask --extra", "kakeru\nfoo", "a\tb", "bad\x00x"] {
        assert!(validate_vlm_target(bad).is_err(), "target `{bad:?}` should be rejected");
        assert!(validate_vlm_machine(bad).is_err(), "machine `{bad:?}` should be rejected");
    }

    // Complete refuses empty/flag-like machine before spawning anything
    let tmp = tempfile::tempdir().unwrap();
    let bad_judge = CozyLlamaJudge::from_cozy_run("cozy", "--evil", "qwen3.5/ask", tmp.path().join("proj"));
    let req = VlmRequest {
        prompt: "score".to_owned(),
        images: vec![],
        videos: vec![],
        max_tokens: 128,
        temperature: 0.0,
        seed: 0,
    };
    assert!(bad_judge.complete(&req).is_err());
}

#[test]
fn judge_batch_results_isolates_per_item_parse_failures_with_item_context() {
    struct BatchScriptedBackend(Vec<String>);
    impl VlmJudgeBackend for BatchScriptedBackend {
        fn name(&self) -> &str {
            "mock-batch"
        }
        fn complete(&self, _req: &VlmRequest) -> crate::Result<String> {
            Ok(self.0[0].clone())
        }
        fn complete_batch(&self, _reqs: &[VlmRequest]) -> crate::Result<Vec<String>> {
            Ok(self.0.clone())
        }
    }

    let judge = VieScoreJudge::new(BatchScriptedBackend(vec![
        r#"{"SC": 9.0, "PQ": 8.0, "rationale": "ok 0"}"#.to_owned(),
        "NOT VALID JSON AT ALL".to_owned(),
        r#"{"SC": 7.5, "PQ": 8.5, "reasoning": "ok 2"}"#.to_owned(),
    ]));
    let suite = sample_image_suite();
    let img = gradient_image(16, 16, 0);
    let batch = vec![
        VlmBatchItem { item: &suite.items[0], media: VlmBatchMedia::Image(&img), references: vec![] },
        VlmBatchItem { item: &suite.items[1], media: VlmBatchMedia::Image(&img), references: vec![] },
        VlmBatchItem { item: &suite.items[2], media: VlmBatchMedia::Image(&img), references: vec![] },
    ];

    let results = judge.judge_batch_results(&batch).unwrap();
    assert_eq!(results.len(), 3);
    assert_eq!(results[0].as_ref().unwrap().sc, 9.0);
    let err_msg = results[1].as_ref().unwrap_err().to_string();
    assert!(err_msg.contains("batch[1]"), "expected batch index in error: {err_msg}");
    assert!(
        err_msg.contains(&suite.items[1].id),
        "expected item id `{}` in error: {err_msg}",
        suite.items[1].id
    );
    assert_eq!(results[2].as_ref().unwrap().sc, 7.5);
    assert_eq!(results[2].as_ref().unwrap().rationale, "ok 2");
}

#[test]
fn clip_tensor_shapes_are_authoritative_over_conflicting_sibling_config_json() {
    use strassen::tensor::{DType, DimVec};

    let mut vision_map = BTreeMap::new();
    let dummy = |dims: &[usize]| {
        let shape = DimVec::from_slice(dims).unwrap();
        let bytes = vec![0u8; shape.byte_len(DType::Bf16).unwrap()];
        (bytes, shape, DType::Bf16)
    };
    vision_map.insert(
        "vision_model.embeddings.patch_embedding.weight".to_owned(),
        dummy(&[1024, 3, 14, 14]),
    );
    vision_map.insert(
        "vision_model.embeddings.position_embedding.weight".to_owned(),
        dummy(&[257, 1024]),
    );
    vision_map.insert(
        "vision_model.encoder.layers.0.mlp.fc1.weight".to_owned(),
        dummy(&[4096, 1024]),
    );
    vision_map.insert(
        "vision_model.encoder.layers.23.mlp.fc1.weight".to_owned(),
        dummy(&[4096, 1024]),
    );
    vision_map.insert(
        "visual_projection.weight".to_owned(),
        dummy(&[768, 1024]),
    );

    // Conflicting sibling config.json claims projection_dim=512, hidden_size=512, patch_size=32,
    // image_size=336, num_hidden_layers=12 — ALL must be ignored in favor of actual tensor shapes,
    // while non-shape hyperparams (`num_attention_heads`, `hidden_act`, `layer_norm_eps`) apply.
    let conflicting_cfg = json!({
        "vision_config": {
            "projection_dim": 512,
            "hidden_size": 512,
            "intermediate_size": 2048,
            "patch_size": 32,
            "image_size": 336,
            "num_hidden_layers": 12,
            "num_attention_heads": 16,
            "layer_norm_eps": 1e-6,
            "hidden_act": "gelu"
        }
    });
    let vcfg = ClipVisionConfig::infer_from_tensors(&vision_map, Some(&conflicting_cfg)).unwrap();
    assert_eq!(vcfg.projection_dim, 768);
    assert_eq!(vcfg.hidden_size, 1024);
    assert_eq!(vcfg.intermediate_size, 4096);
    assert_eq!(vcfg.patch_size, 14);
    assert_eq!(vcfg.image_size, 224);
    assert_eq!(vcfg.num_hidden_layers, 24);
    assert_eq!(vcfg.num_attention_heads, 16);
    assert_eq!(vcfg.activation, ClipActivation::GeluErf);
    assert!((vcfg.layer_norm_eps - 1e-6).abs() < 1e-12);
}

#[test]
fn compare_reports_tracks_clip_backend_drift_deltas_and_video_clip_columns() {
    let make_report = |clip_backend: &str, clip_i: f64, clip_t: f64| {
        let mut row = ItemEvalScore {
            model: "ltx-2.5".to_owned(),
            track: EvalTrack::VideoGeneration,
            item_id: "vid_clip_01".to_owned(),
            category: "i2v".to_owned(),
            is_human: false,
            expect_scene_change: false,
            status: "ok".to_owned(),
            elapsed_s: Some(10.0),
            output_image: None,
            output_video: Some("out.mp4".to_owned()),
            input_image: Some("ref.png".to_owned()),
            signal: None,
            video: None,
            copy_paste: None,
            face_id: None,
            vlm: Some(VieScore {
                sc: 8.5,
                pq: Some(8.5),
                overall: 8.5,
                copy_paste_detected: false,
                rationale: "good".to_owned(),
                raw_response: String::new(),
            }),
            subject_sim: Some(0.80),
            image_text_sim: Some(clip_t),
            clip_i_sim: Some(clip_i),
            dinov2_i: None,
            dinov2_subject_consistency: None,
            dpg: None,
            ocr: None,
            geneval: None,
            extra_metrics: BTreeMap::new(),
            failure_flags: Vec::new(),
        };
        row.compute_failure_flags(&GateThresholds::default());
        let mut proto = EvalProtocol::new(
            "video-clip",
            EvalLane::QualityBenchmark,
            vec![ChangeKind::NewWeights],
            42,
        );
        proto.clip_backend = clip_backend.to_owned();
        let models = vec!["ltx-2.5".to_owned()];
        let agg = aggregate_report(&[row.clone()], &models, &BTreeMap::new());
        let gate = evaluate_gate(&proto, &agg, &GateThresholds::default(), None).unwrap();
        EvalReport::build(proto, models, vec![EvalTrack::VideoGeneration], agg, gate, vec![row])
            .unwrap()
    };

    let base = make_report("strassen:clip-i+t(vit-p14-h1024)", 0.85, 0.32);
    let cand = make_report("strassen:clip-i+t(vit-p32-h768)", 0.88, 0.35);

    // VideoGeneration scorecard includes VLM SC & CLIP-I (and omits retired PQ/O/CLIP-T)
    let sc_md = render_markdown_scorecard(&base);
    assert!(
        sc_md.contains("| Model | Pass | VLM SC | CLIP-I | Motion |"),
        "missing video CLIP-I columns:\n{sc_md}"
    );
    assert!(!sc_md.contains("CLIP-T"), "retired CLIP-T must be omitted:\n{sc_md}");

    // Comparison warns on CLIP backend drift and reports CLIP-I delta
    let cmp = compare_reports(&base, &cand, &ComparisonConfig::default()).unwrap();
    assert!(
        cmp.warnings.iter().any(|w| w.contains("CLIP backend drift")),
        "expected CLIP backend drift warning, got: {:?}",
        cmp.warnings
    );
    let m = &cmp.models[0];
    assert_eq!(m.clip_i_sim.as_ref().unwrap().delta, 0.03);

    let cmp_md = render_comparison_markdown(&cmp);
    assert!(cmp_md.contains("CLIP-I Δ"), "missing CLIP-I Δ column:\n{cmp_md}");
    assert!(!cmp_md.contains("CLIP-T Δ"), "retired CLIP-T Δ must be omitted:\n{cmp_md}");
}


// ============================================================================
// cozy-eval v2 Core Tests: Arena, Frontier Presets & PickScore,
// Official Canonical Benchmark Protocol Graders (DPG, OCR, GenEval, GEdit, VBench2)
// ============================================================================

use crate::manifest::GenEvalConstraint;
use crate::metrics::vlm_judge::VlmRubricPreset;

struct SequenceMockVlm {
    responses: std::sync::Mutex<std::collections::VecDeque<String>>,
    seen_prompts: std::sync::Mutex<Vec<String>>,
}

impl SequenceMockVlm {
    fn new(responses: Vec<&str>) -> Self {
        Self {
            responses: std::sync::Mutex::new(responses.into_iter().map(str::to_owned).collect()),
            seen_prompts: std::sync::Mutex::new(Vec::new()),
        }
    }

    fn prompts(&self) -> Vec<String> {
        self.seen_prompts.lock().unwrap().clone()
    }
}

impl VlmJudgeBackend for SequenceMockVlm {
    fn name(&self) -> &str {
        "mock-sequence-vlm"
    }

    fn complete(&self, request: &VlmRequest) -> crate::Result<String> {
        self.seen_prompts.lock().unwrap().push(request.prompt.clone());
        self.responses
            .lock()
            .unwrap()
            .pop_front()
            .ok_or_else(|| EvalError::Judge("mock VLM exhausted".into()))
    }
}

#[test]
fn arena_position_swap_bias_detection_bradley_terry_elo_and_security() {
    use crate::arena::{
        ARENA_ELO_ANCHOR, ArenaConfig, ArenaMatchRecord, ArenaOutcome, build_arena_report,
        compute_bradley_terry_elo, render_arena_markdown, resolve_swapped_outcome, run_arena,
    };
    use crate::metrics::vlm_judge::PairwiseChoice;

    // 1. Position-swap de-biasing resolution truth table
    assert_eq!(
        resolve_swapped_outcome(PairwiseChoice::First, PairwiseChoice::Second),
        ArenaOutcome::WinA
    );
    assert_eq!(
        resolve_swapped_outcome(PairwiseChoice::Second, PairwiseChoice::First),
        ArenaOutcome::WinB
    );
    assert_eq!(
        resolve_swapped_outcome(PairwiseChoice::Tie, PairwiseChoice::Tie),
        ArenaOutcome::Tie
    );
    assert_eq!(
        resolve_swapped_outcome(PairwiseChoice::First, PairwiseChoice::First),
        ArenaOutcome::PositionBiasTie
    );
    assert_eq!(
        resolve_swapped_outcome(PairwiseChoice::Second, PairwiseChoice::Second),
        ArenaOutcome::PositionBiasTie
    );
    assert_eq!(
        resolve_swapped_outcome(PairwiseChoice::First, PairwiseChoice::Tie),
        ArenaOutcome::PositionBiasTie
    );

    // 2. Bradley-Terry Elo ordering: A beats B beats C -> Elo(A) > Elo(B) > Elo(C), mean == 1000.0
    let models = vec![
        "model_a".to_owned(),
        "model_b".to_owned(),
        "model_c".to_owned(),
    ];
    let make_match = |id: &str, a: &str, b: &str, outcome: ArenaOutcome| ArenaMatchRecord {
        item_id: id.to_owned(),
        track: EvalTrack::TextToImage,
        model_a: a.to_owned(),
        model_b: b.to_owned(),
        forward_choice: PairwiseChoice::First,
        swapped_choice: Some(PairwiseChoice::Second),
        outcome,
        forward_rationale: String::new(),
        swapped_rationale: String::new(),
        strip_path: None,
    };
    let matches = vec![
        make_match("i1", "model_a", "model_b", ArenaOutcome::WinA),
        make_match("i2", "model_a", "model_b", ArenaOutcome::WinA),
        make_match("i3", "model_a", "model_c", ArenaOutcome::WinA),
        make_match("i4", "model_a", "model_c", ArenaOutcome::WinA),
        make_match("i5", "model_b", "model_c", ArenaOutcome::WinA),
        make_match("i6", "model_b", "model_c", ArenaOutcome::WinA),
        make_match("i7", "model_b", "model_c", ArenaOutcome::PositionBiasTie),
    ];

    let elos = compute_bradley_terry_elo(&models, &matches).unwrap();
    let elo_a = elos["model_a"];
    let elo_b = elos["model_b"];
    let elo_c = elos["model_c"];
    assert!(elo_a > elo_b && elo_b > elo_c, "expected A > B > C, got {elos:?}");
    let mean_elo = (elo_a + elo_b + elo_c) / 3.0;
    assert!(
        (mean_elo - ARENA_ELO_ANCHOR).abs() < 0.05,
        "mean Elo must be anchored at 1000.0, got {mean_elo}"
    );
    // Deterministic repeat call produces bitwise identical ratings
    assert_eq!(elos, compute_bradley_terry_elo(&models, &matches).unwrap());

    let report = build_arena_report(
        "suite_v2",
        "mock-judge",
        VlmRubricPreset::UnifiedReward,
        true,
        &models,
        matches,
        vec![],
    )
    .unwrap();
    assert_eq!(report.ratings[0].model, "model_a");
    assert_eq!(report.ratings[1].model, "model_b");
    assert_eq!(report.ratings[2].model, "model_c");
    assert_eq!(report.position_bias_ties, 1);
    assert!((report.position_bias_rate - (1.0 / 7.0)).abs() < 1e-3);
    let md = render_arena_markdown(&report);
    assert!(md.contains("Bradley-Terry Elo Leaderboard"));
    assert!(md.contains("Pairwise Win-Rate Matrix"));
    assert!(md.contains("model_a"));

    // 3. Path traversal rejection on model labels
    assert!(
        compute_bradley_terry_elo(&["../escape".to_owned(), "ok".to_owned()], &[]).is_err()
    );
    assert!(
        build_arena_report(
            "s",
            "j",
            VlmRubricPreset::VieScore,
            true,
            &["good".to_owned(), "a/b".to_owned()],
            vec![],
            vec![],
        )
        .is_err()
    );

    // 4. End-to-end `run_arena` verifies blind prompting (zero model name leakage), swap calls,
    //    and blind comparison strip rendering.
    let dir = tempfile::tempdir().unwrap();
    let results_dir = dir.path().join("results");
    let strips_dir = dir.path().join("strips");
    let suite = sample_image_suite();
    let item = &suite.items[0];
    for (m, shift) in [("secret_alpha", 10u8), ("secret_beta", 120u8)] {
        let p = results_dir.join(m).join("t2i").join(format!("{}.png", item.id));
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        let img = gradient_image(32, 32, shift);
        let png = strassen_media::encode_png_rgb(&img.data, 32, 32).unwrap();
        std::fs::write(&p, png).unwrap();
    }
    // Forward says 1 wins, swapped says 2 wins -> consistent WinA for secret_alpha!
    let mock = SequenceMockVlm::new(vec![
        r#"{"winner": 1, "rationale": "Image 1 is sharper"}"#,
        r#"{"winner": 2, "rationale": "Image 2 is sharper"}"#,
    ]);
    let cfg = ArenaConfig {
        suite_name: "arena_test".to_owned(),
        preset: VlmRubricPreset::UnifiedReward,
        swap_debiasing: true,
        render_strips: true,
        strip_tile_size: 64,
        ..ArenaConfig::default()
    };
    let arena_rep = run_arena(
        &mock,
        &["secret_alpha".to_owned(), "secret_beta".to_owned()],
        &[item],
        &results_dir,
        dir.path(),
        Some(&strips_dir),
        &cfg,
    )
    .unwrap();
    assert_eq!(arena_rep.total_matches, 1);
    assert_eq!(arena_rep.matches[0].outcome, ArenaOutcome::WinA);
    assert_eq!(arena_rep.ratings[0].model, "secret_alpha");
    assert_eq!(arena_rep.strips.len(), 1);
    assert!(Path::new(&arena_rep.strips[0]).is_file());
    // Ensure model names were NEVER leaked into VLM prompts
    let prompts = mock.prompts();
    assert_eq!(prompts.len(), 2);
    for p in &prompts {
        assert!(!p.contains("secret_alpha"), "model name leaked into blind prompt!");
        assert!(!p.contains("secret_beta"), "model name leaked into blind prompt!");
        assert!(p.contains("Image 1") && p.contains("Image 2"));
    }
}

#[test]
fn frontier_vlm_presets_and_pickscore_calculation_and_aggregation() {
    use crate::metrics::clip::{DEFAULT_PICKSCORE_LOGIT_SCALE, compute_pick_score};
    use crate::metrics::vlm_judge::{
        DEFAULT_COZY_VLM_TARGET, PairwiseChoice, VlmRubricPreset, build_hpsv3_prompt,
        build_pairwise_prompt, build_unified_reward_prompt, parse_hpsv3_response,
        parse_pairwise_verdict, parse_rubric_response_with_components,
        parse_unified_reward_response,
    };

    // Default VLM target updated to qwen3.6/ask while accepting qwen3.5/ask & future qwen4/ask
    assert_eq!(DEFAULT_COZY_VLM_TARGET, "qwen3.6/ask");
    assert!(validate_vlm_target("qwen3.6/ask").is_ok());
    assert!(validate_vlm_target("qwen3.5/ask").is_ok());
    assert!(validate_vlm_target("qwen4/ask").is_ok());

    // Preset CLI parsing
    assert_eq!("viescore".parse::<VlmRubricPreset>().unwrap(), VlmRubricPreset::VieScore);
    assert_eq!(
        "unified-reward".parse::<VlmRubricPreset>().unwrap(),
        VlmRubricPreset::UnifiedReward
    );
    assert_eq!("hpsv3".parse::<VlmRubricPreset>().unwrap(), VlmRubricPreset::HpsV3);
    assert!("invalid-preset".parse::<VlmRubricPreset>().is_err());

    let item = &sample_image_suite().items[0];
    let ur_prompt = build_unified_reward_prompt(item);
    assert!(ur_prompt.contains("UnifiedReward-2.0"));
    assert!(ur_prompt.contains("alignment") && ur_prompt.contains("coherence") && ur_prompt.contains("style"));

    let ur_raw = r#"<think>Thinking...</think>
```json
{"alignment": 9.0, "coherence": 8.5, "style": 8.0, "overall": 8.6, "copy_paste_detected": false, "rationale": "Clean composition."}
```"#;
    let ur = parse_unified_reward_response(ur_raw).unwrap();
    assert_eq!(ur.alignment, 9.0);
    assert_eq!(ur.coherence, 8.5);
    assert_eq!(ur.style, 8.0);
    assert_eq!(ur.overall, 8.6);
    let (ur_vie, ur_comps) =
        parse_rubric_response_with_components(ur_raw, VlmRubricPreset::UnifiedReward).unwrap();
    assert_eq!(ur_vie.sc, 9.0);
    assert_eq!(ur_vie.pq, Some(8.25));
    assert_eq!(ur_vie.overall, 8.6);
    assert_eq!(ur_comps["unified_reward.style"], 8.0);

    let hps_prompt = build_hpsv3_prompt(item);
    assert!(hps_prompt.contains("HPSv3"));
    assert!(hps_prompt.contains("preference_score") && hps_prompt.contains("artifact_free"));
    let hps_raw = r#"{"preference_score": 8.8, "aesthetic": 9.0, "alignment": 8.5, "artifact_free": 9.5, "copy_paste_detected": false, "rationale": "Publication quality."}"#;
    let hps = parse_hpsv3_response(hps_raw).unwrap();
    assert_eq!(hps.preference_score, 8.8);
    assert_eq!(hps.artifact_free, 9.5);
    let (hps_vie, hps_comps) =
        parse_rubric_response_with_components(hps_raw, VlmRubricPreset::HpsV3).unwrap();
    assert_eq!(hps_vie.overall, 8.8);
    assert_eq!(hps_vie.sc, 8.5);
    assert_eq!(hps_vie.pq, Some(9.25));
    assert_eq!(hps_comps["hpsv3.preference_score"], 8.8);

    // Pairwise verdict parsing
    let pw_prompt = build_pairwise_prompt(item, VlmRubricPreset::UnifiedReward, false, false);
    assert!(pw_prompt.contains("Image 1") && pw_prompt.contains("Image 2"));
    assert_eq!(
        parse_pairwise_verdict(r#"{"winner": 1, "rationale": "better"}"#)
            .unwrap()
            .winner,
        PairwiseChoice::First
    );
    assert_eq!(
        parse_pairwise_verdict(r#"{"winner": "2", "rationale": "sharper"}"#)
            .unwrap()
            .winner,
        PairwiseChoice::Second
    );
    assert_eq!(
        parse_pairwise_verdict(r#"{"winner": "tie", "rationale": "equal"}"#)
            .unwrap()
            .winner,
        PairwiseChoice::Tie
    );

    // PickScore math helper remains valid, while primary scoreboards omit PickScore/CLIP-T/VLM PQ
    assert_eq!(DEFAULT_PICKSCORE_LOGIT_SCALE, 100.0);
    assert!((compute_pick_score(0.225, 100.0).unwrap() - 22.5).abs() < 1e-4);
    assert!((compute_pick_score(0.21, 95.5).unwrap() - 20.055).abs() < 1e-4);
    assert!(compute_pick_score(f64::NAN, 100.0).is_err());
    assert!(compute_pick_score(0.2, 0.0).is_err());

    let row_base = make_scored_item("flux-3", EvalTrack::TextToImage, "t1", 8.5, 8.5, None, false);
    let row_cand = make_scored_item("flux-3", EvalTrack::TextToImage, "t1", 8.7, 8.6, None, false);

    let models = vec!["flux-3".to_owned()];
    let agg_b = aggregate_report(&[row_base.clone()], &models, &BTreeMap::new());
    let agg_c = aggregate_report(&[row_cand.clone()], &models, &BTreeMap::new());

    let proto = EvalProtocol::new(
        "clean_signal_suite",
        EvalLane::QualityBenchmark,
        vec![ChangeKind::NewWeights],
        42,
    );
    let gate_b = evaluate_gate(&proto, &agg_b, &GateThresholds::default(), None).unwrap();
    let gate_c = evaluate_gate(&proto, &agg_c, &GateThresholds::default(), None).unwrap();
    let rep_b = EvalReport::build(
        proto.clone(),
        models.clone(),
        vec![EvalTrack::TextToImage],
        agg_b,
        gate_b,
        vec![row_base],
    )
    .unwrap();
    let rep_c = EvalReport::build(
        proto,
        models,
        vec![EvalTrack::TextToImage],
        agg_c,
        gate_c,
        vec![row_cand],
    )
    .unwrap();

    let sc_md = render_markdown_scorecard(&rep_b);
    assert!(sc_md.contains("VLM SC"), "expected VLM SC column:\n{sc_md}");
    assert!(!sc_md.contains("PickScore"), "PickScore must be omitted:\n{sc_md}");
    assert!(!sc_md.contains("CLIP-T"), "CLIP-T must be omitted:\n{sc_md}");
    assert!(!sc_md.contains("VLM PQ"), "VLM PQ must be omitted:\n{sc_md}");

    let cmp = compare_reports(&rep_b, &rep_c, &ComparisonConfig::default()).unwrap();
    assert!((cmp.models[0].vlm_sc.as_ref().unwrap().delta - 0.2).abs() < 1e-6);
    let cmp_md = render_comparison_markdown(&cmp);
    assert!(cmp_md.contains("VLM SC Δ"), "expected VLM SC Δ column:\n{cmp_md}");
    assert!(!cmp_md.contains("PickScore Δ"), "PickScore Δ must be omitted:\n{cmp_md}");
}

#[test]
fn dpg_bench_dependency_graph_propagation_cycle_safety_and_vqa_fallback() {
    use crate::protocols::{
        evaluate_dpg_dependency_graph, parse_dpg_vqa_response, resolve_dpg_questions,
    };

    // 1. Parent `No` zeroes child AND transitive grandchild even when both answered `Yes`!
    let questions = vec![
        DpgQuestion {
            id: "q1".to_owned(),
            question: "Is there a cat?".to_owned(),
            parent_ids: vec![],
            expected: None,
        },
        DpgQuestion {
            id: "q2".to_owned(),
            question: "Is the cat wearing a red hat?".to_owned(),
            parent_ids: vec!["q1".to_owned()],
            expected: None,
        },
        DpgQuestion {
            id: "q3".to_owned(),
            question: "Does the red hat have a feather?".to_owned(),
            parent_ids: vec!["q2".to_owned()],
            expected: None,
        },
        DpgQuestion {
            id: "q4".to_owned(),
            question: "Is there a wooden table?".to_owned(),
            parent_ids: vec![],
            expected: None,
        },
    ];
    let raw = parse_dpg_vqa_response(
        r#"{"answers": {"q1": false, "q2": true, "q3": true, "q4": true}}"#,
        &questions,
    )
    .unwrap();
    let res = evaluate_dpg_dependency_graph(&questions, &raw);
    assert_eq!(res.nodes_total, 4);
    assert_eq!(res.raw_yes_rate, 0.75);
    assert_eq!(res.nodes_passed, 1, "only independent root q4 should survive");
    assert_eq!(res.nodes_zeroed_by_parent, 2, "q2 and q3 must be zeroed by parent q1=false");
    assert_eq!(res.item_score, 0.25);
    assert_eq!(res.nodes[1].effective_score, 0.0);
    assert!(res.nodes[1].zeroed_by_parent);
    assert_eq!(res.nodes[2].effective_score, 0.0);
    assert!(res.nodes[2].zeroed_by_parent);
    assert_eq!(res.nodes[3].effective_score, 1.0);

    // 2. Cycle safety: mutual cycle A <-> B and self-loop C -> C terminate cleanly
    let cyclic = vec![
        DpgQuestion {
            id: "a".to_owned(),
            question: "A".to_owned(),
            parent_ids: vec!["b".to_owned()],
            expected: None,
        },
        DpgQuestion {
            id: "b".to_owned(),
            question: "B".to_owned(),
            parent_ids: vec!["a".to_owned()],
            expected: None,
        },
        DpgQuestion {
            id: "c".to_owned(),
            question: "C".to_owned(),
            parent_ids: vec!["c".to_owned()],
            expected: None,
        },
    ];
    let mut ans = BTreeMap::new();
    ans.insert("a".to_owned(), false);
    ans.insert("b".to_owned(), true);
    ans.insert("c".to_owned(), true);
    let cyc_res = evaluate_dpg_dependency_graph(&cyclic, &ans);
    assert_eq!(cyc_res.nodes[0].effective_score, 0.0);
    assert_eq!(cyc_res.nodes[1].effective_score, 0.0);
    assert!(cyc_res.nodes[1].zeroed_by_parent);
    assert_eq!(cyc_res.nodes[2].effective_score, 1.0);

    // 3. Flat `vqa_questions` fallback when `dpg_questions` is empty
    let mut item = sample_image_suite().items[0].clone();
    item.dpg_questions.clear();
    item.vqa_questions = vec!["Is it daytime?".to_owned(), "Are boxes visible?".to_owned()];
    let resolved = resolve_dpg_questions(&item);
    assert_eq!(resolved.len(), 2);
    assert_eq!(resolved[0].id, "q1");
    assert_eq!(resolved[1].id, "q2");
    assert!(resolved[0].parent_ids.is_empty());
}

#[test]
fn ocr_levenshtein_unicode_quoted_extraction_and_word_accuracy() {
    use crate::protocols::{
        effective_expected_text, extract_quoted_text, levenshtein_distance,
        normalized_levenshtein_similarity, score_ocr_targets,
    };

    // Exact match + case/whitespace normalization
    assert_eq!(levenshtein_distance("hello", "hello"), 0);
    assert_eq!(normalized_levenshtein_similarity("OPEN  24 HOURS", "open 24 hours"), 1.0);

    // 1-char typo
    assert_eq!(levenshtein_distance("open 24 hours", "open 24 hourz"), 1);
    let sim = normalized_levenshtein_similarity("OPEN 24 HOURS", "OPEN 24 HOURZ");
    assert!((sim - (1.0 - 1.0 / 13.0)).abs() < 1e-3, "got {sim}");

    // Empty cases
    assert_eq!(normalized_levenshtein_similarity("", ""), 1.0);
    assert_eq!(normalized_levenshtein_similarity("HELLO", ""), 0.0);

    // Unicode
    assert_eq!(normalized_levenshtein_similarity("CAFÉ 東京", "café   東京"), 1.0);
    assert_eq!(levenshtein_distance("café 東京", "cafe 東京"), 1);
    let uni_sim = normalized_levenshtein_similarity("CAFÉ 東京", "cafe 東京");
    assert!((uni_sim - (1.0 - 1.0 / 7.0)).abs() < 1e-3, "got {uni_sim}");

    // Quoted string extraction ignores contractions
    let extracted = extract_quoted_text(
        "Bob's diner doesn't close; a neon sign reads \"OPEN 24 HOURS\" above 'FRESH COFFEE'.",
    );
    assert_eq!(extracted, vec!["OPEN 24 HOURS".to_owned(), "FRESH COFFEE".to_owned()]);

    // Auto-extract for text_rendering items when expected_text is omitted
    let mut text_item = sample_image_suite().items[0].clone();
    text_item.category = "text_rendering".to_owned();
    text_item.prompt_plain = "A brass plaque reading \"COZY STUDIO\" in serif letters.".to_owned();
    assert_eq!(
        effective_expected_text(&text_item, false),
        vec!["COZY STUDIO".to_owned()]
    );

    // Multi-target scoring: exact + 1 typo
    let ocr = score_ocr_targets(
        &["OPEN 24 HOURS".to_owned(), "FRESH COFFEE".to_owned()],
        "OPEN 24 HOURS FRESH COFFE",
    );
    assert_eq!(ocr.exact_match_accuracy, 0.5);
    assert!(ocr.normalized_levenshtein > 0.94);
    assert_eq!(ocr.word_accuracy, 0.8); // 4 of 5 words matched exactly
}

#[test]
fn geneval_gedit_vbench2_aggregators_and_scorecard_protocol_sections() {
    use crate::protocols::{
        EvalProtocolMode, compute_protocol_reports, evaluate_geneval_results,
        parse_geneval_response, parse_protocol_modes,
    };

    assert_eq!(parse_protocol_modes("all").unwrap().len(), 5);
    assert_eq!(
        parse_protocol_modes("dpg,ocr,geneval,gedit,vbench2").unwrap(),
        EvalProtocolMode::all()
    );

    // 1. GenEval strict-AND + per-category breakdown
    let c1 = vec![
        GenEvalConstraint::Counting {
            object: "apple".to_owned(),
            count: 3,
        },
        GenEvalConstraint::Position {
            object_a: "cat".to_owned(),
            object_b: "chair".to_owned(),
            relation: "on".to_owned(),
        },
    ];
    let v1 = parse_geneval_response(
        r#"{"results": [{"index": 0, "passed": true, "detail": "3 apples"}, {"index": 1, "passed": false, "detail": "under chair"}]}"#,
        &c1,
    )
    .unwrap();
    let ge_fail = evaluate_geneval_results(&c1, &v1);
    assert!(!ge_fail.strict_pass);
    assert_eq!(ge_fail.item_score, 0.0);
    assert_eq!(ge_fail.constraint_pass_rate, 0.5);

    let c2 = vec![GenEvalConstraint::Counting {
        object: "dog".to_owned(),
        count: 2,
    }];
    let ge_pass = evaluate_geneval_results(&c2, &[(true, "2 dogs".to_owned())]);
    assert!(ge_pass.strict_pass);
    assert_eq!(ge_pass.item_score, 1.0);

    let mut r_t2i_1 = make_scored_item("m1", EvalTrack::TextToImage, "t1", 8.5, 8.5, None, false);
    r_t2i_1.geneval = Some(ge_fail);
    let mut r_t2i_2 = make_scored_item("m1", EvalTrack::TextToImage, "t2", 9.0, 9.0, None, false);
    r_t2i_2.geneval = Some(ge_pass);

    // 2. GEdit-Bench items across categories
    let mut r_edit_1 = make_scored_item("m1", EvalTrack::ImageEdit, "e1", 9.0, 9.0, None, false);
    r_edit_1.category = "background_replace".to_owned();
    let mut r_edit_2 = make_scored_item("m1", EvalTrack::ImageEdit, "e2", 4.0, 9.0, None, false);
    r_edit_2.category = "text_edit".to_owned();

    // 3. VBench-2.0 video item with native video + audio + FaceID + VLM
    let mut r_vid = make_scored_item("m1", EvalTrack::VideoGeneration, "v1", 8.0, 8.0, Some(0.85), false);
    r_vid.video = Some(crate::metrics::video::VideoQualityMetrics {
        frame_count: 8,
        video_duration_s: Some(5.0),
        width: 1280,
        height: 720,
        blank_frame_ratio: 0.0,
        frozen_frame_ratio: 0.0,
        motion_energy: 0.10,
        mean_temporal_ssim: 0.90,
        temporal_flicker: 0.01,
        subject_consistency: 0.92,
        face_id_consistency: Some(0.88),
        dinov2_subject_consistency: None,
        audio: Some(AudioQualityMetrics {
            has_audio: true,
            audio_duration_s: Some(5.0),
            av_duration_delta_s: Some(0.05),
            rms_dbfs: Some(-18.0),
            peak_dbfs: Some(-2.0),
            clipping_ratio: Some(0.0),
            silence_ratio: Some(0.05),
        }),
    });

    let rows = vec![r_t2i_1, r_t2i_2, r_edit_1, r_edit_2, r_vid];
    let models = vec!["m1".to_owned()];
    let protos = compute_protocol_reports(EvalProtocolMode::all(), &rows, &models);

    // Verify GenEval aggregation: counting 2/2 (100%), position 0/1 (0%) -> overall 0.5
    let ge_sum = &protos.geneval["m1"];
    assert_eq!(ge_sum.items_evaluated, 2);
    assert_eq!(ge_sum.strict_item_pass_rate, 0.5);
    assert_eq!(ge_sum.by_category["counting"].accuracy, 1.0);
    assert_eq!(ge_sum.by_category["position"].accuracy, 0.0);
    assert_eq!(ge_sum.overall_score, 0.5);

    // Verify GEdit-Bench: text_edit G_SC=4, G_PQ=9 -> G_O = sqrt(36) = 6.0;
    // official Step1X-Edit per-item G_O mean = (9.0 + 6.0) / 2 = 7.50 (NOT biased Jensen sqrt(58.5) = 7.65)
    let gedit_sum = &protos.gedit["m1"];
    assert_eq!(gedit_sum.items_evaluated, 2);
    assert_eq!(gedit_sum.categories["background_replace"].g_o, 9.0);
    assert_eq!(gedit_sum.categories["text_edit"].g_o, 6.0);
    assert_eq!(gedit_sum.overall_g_sc, 6.5);
    assert_eq!(gedit_sum.overall_g_pq, 9.0);
    assert_eq!(gedit_sum.overall_g_o, 7.5);

    // Verify VBench-2.0 5-pillar rollup
    let vb = &protos.vbench2["m1"];
    assert_eq!(vb.items_evaluated, 1);
    assert!(vb.human_fidelity.unwrap() > 0.8);
    assert!(vb.controllability.unwrap() > 0.7);
    assert!(vb.creativity.unwrap() > 0.8);
    assert!(vb.physics.unwrap() > 0.85);
    assert!(vb.commonsense.unwrap() > 0.85);
    assert!(vb.total_score.unwrap() > 0.8);

    // Verify scorecard.md renders all protocol sections cleanly
    let proto = EvalProtocol::new(
        "canonical_suite",
        EvalLane::QualityBenchmark,
        vec![ChangeKind::NewWeights],
        42,
    );
    let agg = aggregate_report(&rows, &models, &BTreeMap::new());
    let gate = evaluate_gate(&proto, &agg, &GateThresholds::default(), None).unwrap();
    let report = EvalReport::build(
        proto,
        models,
        vec![
            EvalTrack::TextToImage,
            EvalTrack::ImageEdit,
            EvalTrack::VideoGeneration,
        ],
        agg,
        gate,
        rows,
    )
    .unwrap()
    .with_protocols(protos);

    let md = render_markdown_scorecard(&report);
    assert!(md.contains("## GenEval Structured Constraints"), "missing GenEval section:\n{md}");
    assert!(md.contains("## GEdit-Bench Official Edit Aggregation"), "missing GEdit section:\n{md}");
    assert!(md.contains("## VBench-2.0 5-Pillar Rollup"), "missing VBench-2.0 section:\n{md}");
}

struct NativeVideoMockVlm {
    seen_video_paths: std::sync::Mutex<Vec<PathBuf>>,
    responses: std::sync::Mutex<std::collections::VecDeque<String>>,
}

impl VlmJudgeBackend for NativeVideoMockVlm {
    fn name(&self) -> &str {
        "mock-native-video-vlm"
    }

    fn supports_native_video(&self) -> bool {
        true
    }

    fn complete(&self, request: &VlmRequest) -> crate::Result<String> {
        self.seen_video_paths
            .lock()
            .unwrap()
            .extend(request.videos.iter().cloned());
        self.responses
            .lock()
            .unwrap()
            .pop_front()
            .ok_or_else(|| EvalError::Judge("mock native video VLM exhausted".into()))
    }
}

#[test]
fn v2_adversarial_fixes_dpg_ocr_gedit_arena_and_preset_drift() {
    use crate::arena::{
        ArenaConfig, ArenaMatchRecord, ArenaOutcome, build_arena_report, compute_bradley_terry_elo,
        run_arena,
    };
    use crate::metrics::vlm_judge::PairwiseChoice;
    use crate::protocols::{
        MAX_OCR_CHARS, aggregate_dpg_protocol, aggregate_gedit_protocol, aggregate_ocr_protocol,
        extract_quoted_text, levenshtein_distance, parse_dpg_vqa_response, score_ocr_targets,
    };

    // 1. DPG-Bench VQA parser rejects partial answers and accepts case-insensitive IDs
    let dpg_qs = vec![
        DpgQuestion {
            id: "q1".to_owned(),
            question: "Has cat?".to_owned(),
            parent_ids: vec![],
            expected: None,
        },
        DpgQuestion {
            id: "q2".to_owned(),
            question: "Cat is orange?".to_owned(),
            parent_ids: vec!["q1".to_owned()],
            expected: None,
        },
    ];
    assert!(
        parse_dpg_vqa_response(r#"{"answers": {"q1": true}}"#, &dpg_qs).is_err(),
        "partial DPG response missing q2 must be rejected"
    );
    let case_ok =
        parse_dpg_vqa_response(r#"{"answers": {" Q1 ": true, "Q2": "no"}}"#, &dpg_qs).unwrap();
    assert_eq!(case_ok.get("q1"), Some(&true));
    assert_eq!(case_ok.get("q2"), Some(&false));
    let punct_ok =
        parse_dpg_vqa_response(r#"{"answers": {"q1": "Yes.", "q2": "No!"}}"#, &dpg_qs).unwrap();
    assert_eq!(punct_ok.get("q1"), Some(&true));
    assert_eq!(punct_ok.get("q2"), Some(&false));
    assert!(
        parse_dpg_vqa_response(r#"{"answers": {"q1": "3", "q2": true}}"#, &dpg_qs).is_err(),
        "non-boolean count string \"3\" must be rejected rather than coerced"
    );
    assert!(
        parse_dpg_vqa_response(r#"{"answers": {"q1": 3, "q2": true}}"#, &dpg_qs).is_err(),
        "non-boolean numeric count 3 must be rejected rather than coerced to true"
    );
    let dpg_prompt = crate::protocols::build_dpg_vqa_prompt(&sample_image_suite().items[0], &dpg_qs);
    assert!(dpg_prompt.contains("strict JSON boolean (`true` or `false`)"));

    // 2. OCR word-boundary exact match ("CAT" vs "SCATTERED"), punctuation-aware word accuracy
    //    ("HELLO" vs "HELLO, WORLD!"), leading apostrophes ('90s / 'til) + escaped \" quotes,
    //    and bounded MAX_OCR_CHARS Levenshtein.
    let cat_vs_scattered = score_ocr_targets(&["CAT".to_owned()], "SCATTERED");
    assert_eq!(
        cat_vs_scattered.exact_match_accuracy, 0.0,
        "CAT must not falsely exact-match substring inside SCATTERED"
    );
    assert_eq!(cat_vs_scattered.word_accuracy, 0.0);

    let hello_punct = score_ocr_targets(&["HELLO".to_owned()], "HELLO, WORLD!");
    assert_eq!(hello_punct.exact_match_accuracy, 1.0);
    assert_eq!(hello_punct.word_accuracy, 1.0);
    assert_eq!(hello_punct.normalized_levenshtein, 1.0);

    let quotes_90s = extract_quoted_text(
        "A '90s arcade poster open 'til dawn reading \"SAY \\\"HI\\\"\" and 'GAME ON'.",
    );
    assert_eq!(
        quotes_90s,
        vec!["SAY \"HI\"".to_owned(), "GAME ON".to_owned()]
    );

    let long_a = "a".repeat(MAX_OCR_CHARS + 500);
    let long_b = "b".repeat(MAX_OCR_CHARS + 500);
    assert_eq!(levenshtein_distance(&long_a, &long_b), MAX_OCR_CHARS);

    // 3. GEdit-Bench per-item G_O (anti-Jensen) + non-finite filtering across GEdit, DPG, OCR
    let mut g1 = make_scored_item("m1", EvalTrack::ImageEdit, "e1", 10.0, 0.0, None, false);
    g1.category = "relighting".to_owned();
    let mut g2 = make_scored_item("m1", EvalTrack::ImageEdit, "e2", 0.0, 10.0, None, false);
    g2.category = "relighting".to_owned();
    let mut g_nan = make_scored_item("m1", EvalTrack::ImageEdit, "e3", 8.0, 8.0, None, false);
    g_nan.category = "relighting".to_owned();
    g_nan.vlm.as_mut().unwrap().sc = f64::NAN;
    let gedit_res = aggregate_gedit_protocol(&[g1, g2, g_nan], &["m1".to_owned()]);
    let gs = &gedit_res["m1"];
    assert_eq!(gs.items_evaluated, 2, "NaN item must be excluded");
    assert_eq!(gs.overall_g_sc, 5.0);
    assert_eq!(gs.overall_g_pq, 5.0);
    assert_eq!(
        gs.overall_g_o, 0.0,
        "per-item G_O = mean(sqrt(10*0), sqrt(0*10)) = 0.0, NOT sqrt(5*5) = 5.0"
    );
    assert_eq!(gs.categories["relighting"].g_o, 0.0);

    let mut dpg_nan = make_scored_item("m1", EvalTrack::TextToImage, "d1", 8.0, 8.0, None, false);
    dpg_nan.dpg = Some(crate::protocols::DpgItemResult {
        item_score: f64::NAN,
        raw_yes_rate: 1.0,
        nodes_total: 1,
        nodes_passed: 1,
        nodes_zeroed_by_parent: 0,
        nodes: vec![],
    });
    assert!(aggregate_dpg_protocol(&[dpg_nan], &["m1".to_owned()]).is_empty());

    let mut ocr_inf = make_scored_item("m1", EvalTrack::TextToImage, "o1", 8.0, 8.0, None, false);
    ocr_inf.ocr = Some(crate::protocols::OcrItemResult {
        expected_targets: vec!["A".to_owned()],
        extracted_text: "A".to_owned(),
        normalized_levenshtein: f64::INFINITY,
        exact_match_accuracy: 1.0,
        word_accuracy: 1.0,
        unsolicited_word_count: 0,
        word_precision: 1.0,
        per_target: vec![],
    });
    assert!(aggregate_ocr_protocol(&[ocr_inf], &["m1".to_owned()]).is_empty());

    // 4. Arena deduplicates models in compute_bradley_terry_elo, filters invalid/self matches in
    //    build_arena_report, and anonymizes native video paths in run_arena.
    let dup_elos = compute_bradley_terry_elo(
        &["m_a".to_owned(), "m_a".to_owned(), "m_b".to_owned()],
        &[],
    )
    .unwrap();
    assert_eq!(dup_elos.len(), 2);
    assert_eq!(dup_elos["m_a"], 1000.0);
    assert_eq!(dup_elos["m_b"], 1000.0);

    let noisy_matches = vec![
        ArenaMatchRecord {
            item_id: "i1".to_owned(),
            track: EvalTrack::TextToImage,
            model_a: "m_a".to_owned(),
            model_b: "m_b".to_owned(),
            forward_choice: PairwiseChoice::First,
            swapped_choice: Some(PairwiseChoice::Second),
            outcome: ArenaOutcome::WinA,
            forward_rationale: String::new(),
            swapped_rationale: String::new(),
            strip_path: None,
        },
        // Self-match should be ignored
        ArenaMatchRecord {
            item_id: "i2".to_owned(),
            track: EvalTrack::TextToImage,
            model_a: "m_a".to_owned(),
            model_b: "m_a".to_owned(),
            forward_choice: PairwiseChoice::First,
            swapped_choice: Some(PairwiseChoice::First),
            outcome: ArenaOutcome::PositionBiasTie,
            forward_rationale: String::new(),
            swapped_rationale: String::new(),
            strip_path: None,
        },
        // Unknown model should be ignored
        ArenaMatchRecord {
            item_id: "i3".to_owned(),
            track: EvalTrack::TextToImage,
            model_a: "m_a".to_owned(),
            model_b: "outsider".to_owned(),
            forward_choice: PairwiseChoice::First,
            swapped_choice: Some(PairwiseChoice::First),
            outcome: ArenaOutcome::PositionBiasTie,
            forward_rationale: String::new(),
            swapped_rationale: String::new(),
            strip_path: None,
        },
    ];
    let clean_rep = build_arena_report(
        "s",
        "j",
        VlmRubricPreset::VieScore,
        true,
        &["m_a".to_owned(), "m_b".to_owned()],
        noisy_matches,
        vec![],
    )
    .unwrap();
    assert_eq!(clean_rep.total_matches, 1);
    assert_eq!(clean_rep.position_bias_ties, 0);
    assert_eq!(clean_rep.position_bias_rate, 0.0);

    // Anonymized native video paths in run_arena
    let dir = tempfile::tempdir().unwrap();
    let res_dir = dir.path().join("results");
    let vid_suite = sample_video_suite();
    let vid_item = &vid_suite.items[0];
    let mut mp4_bytes = vec![0u8; 256];
    mp4_bytes[4..8].copy_from_slice(b"ftyp");
    for m in ["secret_vid_alpha", "secret_vid_beta"] {
        let p = res_dir.join(m).join("video").join(format!("{}.mp4", vid_item.id));
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, &mp4_bytes).unwrap();
    }
    let vid_mock = NativeVideoMockVlm {
        seen_video_paths: std::sync::Mutex::new(Vec::new()),
        responses: std::sync::Mutex::new(
            vec![
                r#"{"winner": 1, "rationale": "v1"}"#.to_owned(),
                r#"{"winner": 2, "rationale": "v2"}"#.to_owned(),
            ]
            .into(),
        ),
    };
    let vid_arena = run_arena(
        &vid_mock,
        &["secret_vid_alpha".to_owned(), "secret_vid_beta".to_owned()],
        &[vid_item],
        &res_dir,
        dir.path(),
        None,
        &ArenaConfig::default(),
    )
    .unwrap();
    assert_eq!(vid_arena.total_matches, 1);
    let seen = vid_mock.seen_video_paths.lock().unwrap();
    assert_eq!(seen.len(), 4);
    for vp in seen.iter() {
        let s = vp.to_string_lossy();
        assert!(
            !s.contains("secret_vid_alpha") && !s.contains("secret_vid_beta"),
            "arena leaked model name in native video path: {s}"
        );
    }

    // 6. compare_reports emits VLM rubric preset drift warning
    let make_preset_report = |preset: &str| {
        let row = make_scored_item("m1", EvalTrack::TextToImage, "t1", 8.5, 8.5, None, false);
        let mut proto = EvalProtocol::new(
            "preset_suite",
            EvalLane::QualityBenchmark,
            vec![ChangeKind::NewWeights],
            42,
        );
        proto.vlm_judge = "cozy-run:qwen3.6/ask@kakeru".to_owned();
        proto.vlm_preset = preset.to_owned();
        let models = vec!["m1".to_owned()];
        let agg = aggregate_report(std::slice::from_ref(&row), &models, &BTreeMap::new());
        let gate = evaluate_gate(&proto, &agg, &GateThresholds::default(), None).unwrap();
        EvalReport::build(proto, models, vec![EvalTrack::TextToImage], agg, gate, vec![row])
            .unwrap()
    };
    let rep_vie = make_preset_report("viescore");
    let rep_ur = make_preset_report("unified-reward");
    let cmp = compare_reports(&rep_vie, &rep_ur, &ComparisonConfig::default()).unwrap();
    assert!(
        cmp.warnings
            .iter()
            .any(|w| w.contains("VLM rubric preset drift")),
        "expected VLM rubric preset drift warning, got: {:?}",
        cmp.warnings
    );
}

// ============================================================================
// Native Strassen DINOv2 & Pure-Rust Clean-FID / KID Tests
// ============================================================================

fn write_synthetic_dinov2_safetensors(
    path: &Path,
    cfg: &crate::metrics::dinov2::Dinov2Config,
    src_pos_grid: usize,
    prefix: &str,
    use_w12_aliases: bool,
) {
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let add = |out: &mut Vec<(String, Vec<usize>, Vec<f32>)>,
               key: String,
               shape: Vec<usize>,
               seed: u64,
               scale: f32| {
        let numel: usize = shape.iter().product();
        let mut vals = Vec::with_capacity(numel);
        let mut state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        for _ in 0..numel {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            let u = ((state >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            vals.push(u * scale);
        }
        out.push((key, shape, vals));
    };
    let add_const = |out: &mut Vec<(String, Vec<usize>, Vec<f32>)>,
                     key: String,
                     shape: Vec<usize>,
                     val: f32| {
        let numel: usize = shape.iter().product();
        out.push((key, shape, vec![val; numel]));
    };

    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let p = cfg.patch_size;
    let n_pos = 1 + src_pos_grid * src_pos_grid;

    add(&mut tensors, format!("{prefix}embeddings.cls_token"), vec![1, 1, h], 11, 0.2);
    if cfg.num_register_tokens > 0 {
        add(
            &mut tensors,
            format!("{prefix}embeddings.register_tokens"),
            vec![1, cfg.num_register_tokens, h],
            12,
            0.2,
        );
    }
    // Include an unused mask_token to ensure key normalizer strips it cleanly.
    add_const(&mut tensors, format!("{prefix}embeddings.mask_token"), vec![1, h], 0.0);
    add(
        &mut tensors,
        format!("{prefix}embeddings.patch_embeddings.projection.weight"),
        vec![h, cfg.num_channels, p, p],
        13,
        0.5,
    );
    if cfg.patch_bias {
        add_const(
            &mut tensors,
            format!("{prefix}embeddings.patch_embeddings.projection.bias"),
            vec![h],
            0.0,
        );
    }
    add(
        &mut tensors,
        format!("{prefix}embeddings.position_embeddings"),
        vec![1, n_pos, h],
        14,
        0.25,
    );

    for l in 0..cfg.num_hidden_layers {
        let lp = format!("{prefix}encoder.layer.{l}");
        add_const(&mut tensors, format!("{lp}.norm1.weight"), vec![h], 1.0);
        add_const(&mut tensors, format!("{lp}.norm1.bias"), vec![h], 0.0);
        for (qkv, sd) in [("query", 20), ("key", 21), ("value", 22)] {
            add(
                &mut tensors,
                format!("{lp}.attention.attention.{qkv}.weight"),
                vec![h, h],
                (l as u64 + 1) * 100 + sd,
                0.5,
            );
            if cfg.qkv_bias {
                add_const(
                    &mut tensors,
                    format!("{lp}.attention.attention.{qkv}.bias"),
                    vec![h],
                    0.0,
                );
            }
        }
        add(
            &mut tensors,
            format!("{lp}.attention.output.dense.weight"),
            vec![h, h],
            (l as u64 + 1) * 100 + 23,
            0.5,
        );
        add_const(
            &mut tensors,
            format!("{lp}.attention.output.dense.bias"),
            vec![h],
            0.0,
        );
        add_const(
            &mut tensors,
            format!("{lp}.layer_scale1.lambda1"),
            vec![h],
            0.25,
        );

        add_const(&mut tensors, format!("{lp}.norm2.weight"), vec![h], 1.0);
        add_const(&mut tensors, format!("{lp}.norm2.bias"), vec![h], 0.0);
        if cfg.use_swiglu_ffn {
            let (in_name, out_name) = if use_w12_aliases {
                ("w12", "w3")
            } else {
                ("weights_in", "weights_out")
            };
            add(
                &mut tensors,
                format!("{lp}.mlp.{in_name}.weight"),
                vec![2 * inter, h],
                (l as u64 + 1) * 100 + 30,
                0.4,
            );
            add_const(
                &mut tensors,
                format!("{lp}.mlp.{in_name}.bias"),
                vec![2 * inter],
                0.0,
            );
            add(
                &mut tensors,
                format!("{lp}.mlp.{out_name}.weight"),
                vec![h, inter],
                (l as u64 + 1) * 100 + 31,
                0.4,
            );
            add_const(
                &mut tensors,
                format!("{lp}.mlp.{out_name}.bias"),
                vec![h],
                0.0,
            );
        } else {
            add(
                &mut tensors,
                format!("{lp}.mlp.fc1.weight"),
                vec![inter, h],
                (l as u64 + 1) * 100 + 30,
                0.4,
            );
            add_const(&mut tensors, format!("{lp}.mlp.fc1.bias"), vec![inter], 0.0);
            add(
                &mut tensors,
                format!("{lp}.mlp.fc2.weight"),
                vec![h, inter],
                (l as u64 + 1) * 100 + 31,
                0.4,
            );
            add_const(&mut tensors, format!("{lp}.mlp.fc2.bias"), vec![h], 0.0);
        }
        add_const(
            &mut tensors,
            format!("{lp}.layer_scale2.lambda1"),
            vec![h],
            0.25,
        );
    }

    add_const(&mut tensors, format!("{prefix}layernorm.weight"), vec![h], 1.0);
    add_const(&mut tensors, format!("{prefix}layernorm.bias"), vec![h], 0.0);

    let refs: Vec<(&str, Vec<usize>, Vec<f32>)> = tensors
        .iter()
        .map(|(k, s, v)| (k.as_str(), s.clone(), v.clone()))
        .collect();
    write_synthetic_safetensors(path, &refs);
}

#[test]
fn dinov2_preprocessor_and_2d_pos_embed_interpolation_invariants() {
    use crate::metrics::dinov2::{
        DINOV2_IMAGE_MEAN, DINOV2_IMAGE_STD, dinov2_shortest_edge_resize_hw,
        interpolate_dinov2_pos_embeddings, preprocess_dinov2_image_rgb_u8,
    };

    // 1. Shortest-edge aspect-preserving resize geometry
    assert_eq!(dinov2_shortest_edge_resize_hw(640, 320, 256).unwrap(), (256, 512));
    assert_eq!(dinov2_shortest_edge_resize_hw(320, 640, 256).unwrap(), (512, 256));
    assert_eq!(dinov2_shortest_edge_resize_hw(224, 224, 256).unwrap(), (256, 256));
    assert!(dinov2_shortest_edge_resize_hw(0, 100, 256).is_err());
    assert!(dinov2_shortest_edge_resize_hw(100, 100, 0).is_err());

    // 2. Constant RGB image -> exact ImageNet normalized planar NCHW values
    let rgb = vec![128u8; 32 * 48 * 3];
    let chw = preprocess_dinov2_image_rgb_u8(&rgb, 48, 32, 20, 16).unwrap();
    assert_eq!(chw.len(), 3 * 16 * 16);
    let v = 128.0_f32 / 255.0;
    for ch in 0..3 {
        let expected = (v - DINOV2_IMAGE_MEAN[ch]) / DINOV2_IMAGE_STD[ch];
        for px in 0..(16 * 16) {
            let got = chw[ch * 256 + px];
            assert!(
                (got - expected).abs() < 1e-4,
                "ch={ch} px={px}: got {got} != expected {expected}"
            );
        }
    }
    assert!(preprocess_dinov2_image_rgb_u8(&rgb, 48, 32, 12, 16).is_err());
    assert!(preprocess_dinov2_image_rgb_u8(&rgb[..10], 48, 32, 20, 16).is_err());

    // 3. 2D position-embedding interpolation: 37x37 (518^2) -> 16x16 (224^2)
    let hidden = 8;
    let src_grid = 37;
    let dst_grid = 16;
    let mut src_pos = vec![0.0_f32; (1 + src_grid * src_grid) * hidden];
    // Distinct CLS vector (with negative entries to verify unclamped preservation)
    for (c, slot) in src_pos.iter_mut().enumerate().take(hidden) {
        *slot = -2.5 + (c as f32) * 0.7;
    }
    // Channel 0: constant -3.25; channel 1: smooth X ramp in [-1.0, 1.0]; channel 2: smooth Y ramp
    for y in 0..src_grid {
        for x in 0..src_grid {
            let base = (1 + y * src_grid + x) * hidden;
            src_pos[base] = -3.25;
            src_pos[base + 1] = -1.0 + 2.0 * (x as f32) / ((src_grid - 1) as f32);
            src_pos[base + 2] = -1.0 + 2.0 * (y as f32) / ((src_grid - 1) as f32);
            for c in 3..hidden {
                src_pos[base + c] = 0.5 * ((x + y + c) as f32 / 40.0);
            }
        }
    }

    // Exact identity when src_grid == dst_grid
    let same = interpolate_dinov2_pos_embeddings(&src_pos, src_grid, src_grid, hidden).unwrap();
    assert_eq!(same, src_pos);

    // Downsample 37x37 -> 16x16
    let interp = interpolate_dinov2_pos_embeddings(&src_pos, src_grid, dst_grid, hidden).unwrap();
    assert_eq!(interp.len(), (1 + dst_grid * dst_grid) * hidden);
    // CLS token preserved verbatim
    assert_eq!(&interp[..hidden], &src_pos[..hidden]);
    // Constant negative channel stays constant (unclamped!)
    for idx in 0..(dst_grid * dst_grid) {
        let val = interp[(1 + idx) * hidden];
        assert!(
            (val - (-3.25)).abs() < 1e-4,
            "constant pos-embed channel drifted at patch {idx}: {val}"
        );
    }
    // Smooth X ramp remains strictly increasing across every row and includes negative values
    for y in 0..dst_grid {
        let first_x = interp[(1 + y * dst_grid) * hidden + 1];
        assert!(first_x < -0.5, "expected negative left-edge pos embed, got {first_x}");
        for x in 1..dst_grid {
            let prev = interp[(1 + y * dst_grid + (x - 1)) * hidden + 1];
            let cur = interp[(1 + y * dst_grid + x) * hidden + 1];
            assert!(
                cur > prev,
                "expected strictly increasing X pos embed at row {y} col {x}: {prev} -> {cur}"
            );
        }
    }
    // Smooth Y ramp remains strictly increasing down every column
    for x in 0..dst_grid {
        for y in 1..dst_grid {
            let prev = interp[(1 + (y - 1) * dst_grid + x) * hidden + 2];
            let cur = interp[(1 + y * dst_grid + x) * hidden + 2];
            assert!(
                cur > prev,
                "expected strictly increasing Y pos embed at col {x} row {y}: {prev} -> {cur}"
            );
        }
    }

    // Upsample 4x4 -> 8x8 preserves CLS and constant channel
    let small_grid = 4;
    let mut small = vec![1.75_f32; (1 + small_grid * small_grid) * 4];
    small[0..4].copy_from_slice(&[-1.0, 2.0, -3.0, 4.0]);
    let up = interpolate_dinov2_pos_embeddings(&small, small_grid, 8, 4).unwrap();
    assert_eq!(up.len(), (1 + 64) * 4);
    assert_eq!(&up[0..4], &[-1.0, 2.0, -3.0, 4.0]);
    for &v in &up[4..] {
        assert!((v - 1.75).abs() < 1e-4, "upsampled constant drifted: {v}");
    }

    // Rejects invalid dims / lengths
    assert!(interpolate_dinov2_pos_embeddings(&small, 0, 4, 4).is_err());
    assert!(interpolate_dinov2_pos_embeddings(&small, 4, 0, 4).is_err());
    assert!(interpolate_dinov2_pos_embeddings(&small[..10], 4, 8, 4).is_err());
}

#[test]
fn native_strassen_dinov2_safetensors_standard_registers_swiglu_and_interp_roundtrip() {
    use std::sync::Arc as StdArc;

    use crate::metrics::dinov2::{Dinov2Config, NativeDinov2Scorer};
    use crate::metrics::fid::Dinov2DistributionScorer;
    use crate::metrics::similarity::DistributionScorer;
    use crate::report::render_distribution_markdown;

    let tmp = tempfile::tempdir().unwrap();
    let engine = Engine::cpu(SmArch::Sm89);
    let img_grad = gradient_image(24, 24, 0);
    let img_grad2 = gradient_image(24, 24, 60);
    let img_checker = checkerboard_image(24, 24, 4, [240, 20, 20], [10, 220, 240]);

    // 1. Standard ViT (0 registers, GELU MLP, native 4x4 pos grid)
    let std_cfg = Dinov2Config::tiny_test(0, false);
    let std_path = tmp.path().join("dinov2_std.safetensors");
    write_synthetic_dinov2_safetensors(&std_path, &std_cfg, 4, "", false);
    let std_scorer = NativeDinov2Scorer::from_safetensors_file(&std_path, engine.clone()).unwrap();
    assert_eq!(std_scorer.config().hidden_size, 16);
    assert_eq!(std_scorer.config().num_hidden_layers, 2);
    assert_eq!(std_scorer.config().num_register_tokens, 0);
    assert!(!std_scorer.config().use_swiglu_ffn);
    assert_eq!(std_scorer.backend_label(), "strassen:dinov2(vit-p4-h16-l2)");

    // Deterministic raw features + unit-norm embed_image
    let f1 = std_scorer.extract_features(&img_grad).unwrap();
    let f2 = std_scorer.extract_features(&img_grad).unwrap();
    assert_eq!(f1.len(), 16);
    assert_eq!(f1, f2);
    assert!(f1.iter().all(|v| v.is_finite()));

    let emb = std_scorer.embed_image(&img_grad).unwrap();
    let norm: f64 = emb.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt();
    assert!((norm - 1.0).abs() < 1e-4, "expected unit-norm DINOv2 embedding, got {norm}");

    // DINOv2-I self-similarity == 1.0; distinct image < 1.0
    let self_sim = std_scorer.dinov2_i(&img_grad, &img_grad).unwrap();
    assert!((self_sim - 1.0).abs() < 1e-4, "expected DINOv2-I self-sim 1.0, got {self_sim}");
    let diff_sim = std_scorer.dinov2_i(&img_grad, &img_checker).unwrap();
    assert!((-1.0..=1.0).contains(&diff_sim));
    assert!(diff_sim < 0.9999, "expected distinct image DINOv2-I < 1.0, got {diff_sim}");
    assert_eq!(
        std_scorer.score_subject_pair(&img_grad, &img_checker).unwrap(),
        diff_sim
    );

    // DINOv2 video subject consistency
    assert!(std_scorer.dinov2_video_consistency(&[]).is_err());
    assert_eq!(
        std_scorer
            .dinov2_video_consistency(std::slice::from_ref(&img_grad))
            .unwrap(),
        1.0
    );
    let identical_frames = vec![img_grad.clone(), img_grad.clone(), img_grad.clone()];
    let cons_same = std_scorer.dinov2_video_consistency(&identical_frames).unwrap();
    assert!((cons_same - 1.0).abs() < 1e-4, "identical video frames cons={cons_same}");
    let mixed_frames = vec![img_grad.clone(), img_checker.clone(), img_grad2.clone()];
    let cons_mixed = std_scorer.dinov2_video_consistency(&mixed_frames).unwrap();
    assert!((-1.0..=1.0).contains(&cons_mixed));
    assert!(cons_mixed < 0.9999, "expected mixed frames cons < 1.0, got {cons_mixed}");

    // 2. With-registers ViT (4 registers) + 2D pos-embedding interpolation (6x6 -> 4x4)
    let reg_cfg = Dinov2Config::tiny_test(4, false);
    let reg_path = tmp.path().join("dinov2_reg_interp.safetensors");
    write_synthetic_dinov2_safetensors(&reg_path, &reg_cfg, 6, "dinov2.", false);
    let reg_scorer = NativeDinov2Scorer::from_safetensors_file_with_image_size(
        &reg_path,
        Some(16),
        engine.clone(),
    )
    .unwrap();
    assert_eq!(reg_scorer.config().num_register_tokens, 4);
    assert_eq!(reg_scorer.config().image_size, 16);
    assert_eq!(reg_scorer.config().pos_grid_size, 4);
    assert_eq!(
        reg_scorer.backend_label(),
        "strassen:dinov2(vit-p4-h16-l2-reg4)"
    );
    let reg_emb = reg_scorer.embed_image(&img_grad).unwrap();
    let reg_norm: f64 = reg_emb
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt();
    assert!((reg_norm - 1.0).abs() < 1e-4);
    assert!((reg_scorer.dinov2_i(&img_grad, &img_grad).unwrap() - 1.0).abs() < 1e-4);

    // 3. SwiGLU variant with timm/DINOv2 `w12`/`w3` aliases + 2 registers
    let swiglu_cfg = Dinov2Config::tiny_test(2, true);
    let swiglu_path = tmp.path().join("dinov2_swiglu.safetensors");
    write_synthetic_dinov2_safetensors(&swiglu_path, &swiglu_cfg, 4, "model.", true);
    let swiglu_scorer =
        NativeDinov2Scorer::from_safetensors_file(&swiglu_path, engine.clone()).unwrap();
    assert!(swiglu_scorer.config().use_swiglu_ffn);
    assert_eq!(swiglu_scorer.config().num_register_tokens, 2);
    let sw_emb = swiglu_scorer.embed_image(&img_checker).unwrap();
    let sw_norm: f64 = sw_emb
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt();
    assert!((sw_norm - 1.0).abs() < 1e-4);

    // 4. Dinov2DistributionScorer (identical sets -> FID ~ 0; shifted sets -> FID > 0)
    let std_arc = StdArc::new(std_scorer);
    let dist_scorer = Dinov2DistributionScorer::new(std_arc.clone()).with_kid_params(4, 3);
    let set_a = [&img_grad, &img_grad2, &img_checker];
    let set_b = [
        &img_checker,
        &checkerboard_image(24, 24, 2, [20, 200, 30], [200, 30, 200]),
        &checkerboard_image(24, 24, 6, [10, 10, 240], [240, 240, 10]),
    ];
    let rep_same = dist_scorer.compute_report(&set_a, &set_a).unwrap();
    assert_eq!(rep_same.n_real, 3);
    assert_eq!(rep_same.n_gen, 3);
    assert_eq!(rep_same.feature_dim, 16);
    assert!(rep_same.fid.abs() < 1e-5, "identical sets FID={}", rep_same.fid);
    let fid_diff = dist_scorer.score_distribution(&set_a, &set_b).unwrap();
    assert!(fid_diff > 1e-4, "distinct sets expected FID > 0, got {fid_diff}");
    let dist_md = render_distribution_markdown(&rep_same);
    assert!(dist_md.contains("Cozy Distribution Drift Report"));
    assert!(dist_md.contains("strassen:dinov2(vit-p4-h16-l2)"));

    // 5. EvalReport aggregation, scorecard rendering, and compare_reports DINOv2 backend drift
    let make_dinov2_report = |backend: &str, dinov2_i_val: f64, dinov2_cons_val: f64| {
        let mut row = make_scored_item("m1", EvalTrack::VideoGeneration, "vid_01", 8.5, 8.5, None, false);
        row.dinov2_i = Some(dinov2_i_val);
        row.dinov2_subject_consistency = Some(dinov2_cons_val);
        row.video = Some(crate::metrics::video::VideoQualityMetrics {
            frame_count: 3,
            width: 24,
            height: 24,
            video_duration_s: Some(1.0),
            motion_energy: 0.12,
            mean_temporal_ssim: 0.91,
            temporal_flicker: 0.01,
            frozen_frame_ratio: 0.0,
            blank_frame_ratio: 0.0,
            subject_consistency: 0.90,
            face_id_consistency: None,
            dinov2_subject_consistency: Some(dinov2_cons_val),
            audio: None,
        });
        let mut proto = EvalProtocol::new(
            "dinov2_suite",
            EvalLane::QualityBenchmark,
            vec![ChangeKind::NewWeights],
            42,
        );
        proto.dinov2_backend = backend.to_owned();
        let models = vec!["m1".to_owned()];
        let agg = aggregate_report(std::slice::from_ref(&row), &models, &BTreeMap::new());
        let gate = evaluate_gate(&proto, &agg, &GateThresholds::default(), None).unwrap();
        EvalReport::build(
            proto,
            models,
            vec![EvalTrack::VideoGeneration],
            agg,
            gate,
            vec![row],
        )
        .unwrap()
    };

    let rep1 = make_dinov2_report(std_arc.backend_label(), 0.72, 0.85);
    let rep2 = make_dinov2_report(reg_scorer.backend_label(), 0.84, 0.91);
    let md = render_markdown_scorecard(&rep1);
    assert!(md.contains("**DINOv2:** `strassen:dinov2(vit-p4-h16-l2)`"), "{md}");
    assert!(md.contains("DINOv2-I"), "{md}");
    assert!(md.contains("DINOv2 Cons."), "{md}");

    let cmp = compare_reports(&rep1, &rep2, &ComparisonConfig::default()).unwrap();
    assert!(
        cmp.warnings
            .iter()
            .any(|w| w.contains("DINOv2 backend drift")),
        "expected DINOv2 backend drift warning, got {:?}",
        cmp.warnings
    );
    let delta_i = cmp.models[0].dinov2_i.as_ref().unwrap();
    assert!((delta_i.delta - 0.12).abs() < 1e-6);
    let delta_c = cmp.models[0].dinov2_subject_consistency.as_ref().unwrap();
    assert!((delta_c.delta - 0.06).abs() < 1e-6);
    let cmp_md = render_comparison_markdown(&cmp);
    assert!(cmp_md.contains("DINOv2-I Δ"), "{cmp_md}");
    assert!(cmp_md.contains("DINOv2 Cons. Δ"), "{cmp_md}");

    // 6. Key collision & hidden_size mismatch rejection
    let dup_path = tmp.path().join("dinov2_collision.safetensors");
    write_synthetic_safetensors(
        &dup_path,
        &[
            ("embeddings.cls_token", vec![1, 1, 16], vec![0.0; 16]),
            ("dinov2.embeddings.cls_token", vec![1, 1, 16], vec![0.0; 16]),
        ],
    );
    let dup_err = NativeDinov2Scorer::from_safetensors_file(&dup_path, engine.clone())
        .unwrap_err()
        .to_string();
    assert!(
        dup_err.contains("collision"),
        "expected key collision error, got: {dup_err}"
    );

    let mismatch_path = tmp.path().join("dinov2_hidden_mismatch.safetensors");
    write_synthetic_safetensors(
        &mismatch_path,
        &[
            (
                "embeddings.patch_embeddings.projection.weight",
                vec![16, 3, 4, 4],
                vec![0.1; 16 * 3 * 4 * 4],
            ),
            ("embeddings.position_embeddings", vec![1, 17, 32], vec![0.1; 17 * 32]),
            ("encoder.layer.0.mlp.fc1.weight", vec![32, 16], vec![0.1; 32 * 16]),
        ],
    );
    let mismatch_err = NativeDinov2Scorer::from_safetensors_file(&mismatch_path, engine)
        .unwrap_err()
        .to_string();
    assert!(
        mismatch_err.contains("hidden_size mismatch"),
        "expected hidden_size mismatch error, got: {mismatch_err}"
    );
}

#[test]
fn frechet_distance_and_kid_mathematical_ground_truth_and_edge_cases() {
    use crate::metrics::fid::{
        DistributionReport, compute_mean_and_covariance, frechet_distance,
        frechet_distance_from_stats, kernel_inception_distance, symmetric_eigendecomposition,
        symmetric_eigenvalues,
    };

    // 1. Symmetric eigendecomposition reconstruction & orthonormality on dense 5x5 symmetric matrix
    let dim5 = 5;
    let a5: Vec<f64> = vec![
        6.0, 2.0, -1.0, 0.5, 1.2,
        2.0, 5.0, 1.5, -0.8, 0.3,
        -1.0, 1.5, 4.0, 1.1, -0.4,
        0.5, -0.8, 1.1, 3.5, 0.9,
        1.2, 0.3, -0.4, 0.9, 2.8,
    ];
    let (evals5, qt5) = symmetric_eigendecomposition(&a5, dim5).unwrap();
    let evals5_only = symmetric_eigenvalues(&a5, dim5).unwrap();
    let mut s1 = evals5.clone();
    let mut s2 = evals5_only.clone();
    s1.sort_by(f64::total_cmp);
    s2.sort_by(f64::total_cmp);
    for (x, y) in s1.iter().zip(s2.iter()) {
        assert!((x - y).abs() < 1e-11, "eigenvalue mismatch: {x} vs {y}");
    }
    // Check Q^T Q = I and Q diag(evals) Q^T = A
    for i in 0..dim5 {
        for j in 0..dim5 {
            let mut dot = 0.0;
            let mut recon = 0.0;
            for k in 0..dim5 {
                dot += qt5[i * dim5 + k] * qt5[j * dim5 + k];
                recon += qt5[k * dim5 + i] * evals5[k] * qt5[k * dim5 + j];
            }
            let expected_eye = if i == j { 1.0 } else { 0.0 };
            assert!((dot - expected_eye).abs() < 1e-11, "Q not orthonormal at ({i},{j}): {dot}");
            assert!(
                (recon - a5[i * dim5 + j]).abs() < 1e-10,
                "A reconstruction mismatch at ({i},{j}): {recon} vs {}",
                a5[i * dim5 + j]
            );
        }
    }
    assert!(symmetric_eigenvalues(&[1.0, f64::NAN, f64::NAN, 1.0], 2).is_err());
    assert!(symmetric_eigendecomposition(&[1.0, f64::INFINITY, f64::INFINITY, 1.0], 2).is_err());

    // 2. Closed-form 1D Gaussian FID = (mu1 - mu2)^2 + (sigma1 - sigma2)^2
    let fid_1d = frechet_distance_from_stats(&[1.5], &[4.0], &[-0.5], &[9.0]).unwrap();
    // (1.5 - (-0.5))^2 + (2 - 3)^2 = 4 + 1 = 5.0
    assert!((fid_1d - 5.0).abs() < 1e-11, "1D FID={fid_1d}");

    // 3. Closed-form 2D diagonal Gaussian FID
    let fid_2d_diag = frechet_distance_from_stats(
        &[1.0, 2.0],
        &[4.0, 0.0, 0.0, 9.0],
        &[4.0, -2.0],
        &[1.0, 0.0, 0.0, 16.0],
    )
    .unwrap();
    // ||dmu||^2 = 9 + 16 = 25; (2 - 1)^2 + (3 - 4)^2 = 1 + 1 = 2; total = 27.0
    assert!((fid_2d_diag - 27.0).abs() < 1e-10, "2D diag FID={fid_2d_diag}");

    // 4. Non-commuting 2D SPD Gaussians (Sigma_r * Sigma_g != Sigma_g * Sigma_r):
    //    For any 2x2 SPD A, B: Tr((AB)^{1/2}) = sqrt(Tr(AB) + 2*sqrt(det(A)*det(B))).
    let mu_r: [f64; 2] = [0.5, -1.25];
    let mu_g: [f64; 2] = [-1.0, 0.75];
    let cov_r: [f64; 4] = [4.0, 1.5, 1.5, 2.0];
    let cov_g: [f64; 4] = [3.0, -1.2, -1.2, 5.0];
    // Verify non-commutativity: (cov_r * cov_g)[0,1] != (cov_g * cov_r)[0,1]
    assert!(((4.0_f64 * (-1.2) + 1.5 * 5.0) - (3.0 * 1.5 + (-1.2) * 2.0)).abs() > 0.1);
    let tr_ab: f64 = 4.0 * 3.0 + 2.0 * (1.5 * (-1.2)) + 2.0 * 5.0;
    let det_a: f64 = 4.0 * 2.0 - 1.5 * 1.5;
    let det_b: f64 = 3.0 * 5.0 - (-1.2) * (-1.2);
    let exact_tr_sqrt = (tr_ab + 2.0 * (det_a * det_b).sqrt()).sqrt();
    let exact_fid_2d = (mu_r[0] - mu_g[0]).powi(2)
        + (mu_r[1] - mu_g[1]).powi(2)
        + (4.0 + 2.0)
        + (3.0 + 5.0)
        - 2.0 * exact_tr_sqrt;
    let got_fid_2d = frechet_distance_from_stats(&mu_r, &cov_r, &mu_g, &cov_g).unwrap();
    assert!(
        (got_fid_2d - exact_fid_2d).abs() < 1e-10,
        "non-commuting 2D FID mismatch: got={got_fid_2d}, exact={exact_fid_2d}"
    );
    // Symmetry: FID(P, Q) == FID(Q, P)
    let got_fid_2d_rev = frechet_distance_from_stats(&mu_g, &cov_g, &mu_r, &cov_r).unwrap();
    assert!((got_fid_2d - got_fid_2d_rev).abs() < 1e-10);

    // 5. Tiny negative numerical eigenvalue (> -1e-7) clamped to 0.0; strongly indefinite rejected
    let cov_tiny_neg = [1.0, 0.0, 0.0, -5e-8];
    let fid_clamped =
        frechet_distance_from_stats(&[0.0, 0.0], &cov_tiny_neg, &[0.0, 0.0], &[1.0, 0.0, 0.0, 0.0])
            .unwrap();
    assert!(fid_clamped.abs() < 1e-6, "expected clamped FID ~0, got {fid_clamped}");
    assert!(
        frechet_distance_from_stats(
            &[0.0, 0.0],
            &[1.0, 0.0, 0.0, -1e-2],
            &[0.0, 0.0],
            &[1.0, 0.0, 0.0, 1.0]
        )
        .is_err()
    );

    // 6. Feature-set FID: identical -> 0, pure shift -> ||delta||^2, low-rank (N < D)
    let mut real_feats = Vec::new();
    let mut state = 0x1234_5678_9ABC_DEF0_u64;
    let mut next_f = || {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        ((state >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
    };
    for _ in 0..8 {
        real_feats.push((0..16).map(|_| next_f()).collect::<Vec<f64>>());
    }
    let fid_ident = frechet_distance(&real_feats, &real_feats).unwrap();
    assert!(fid_ident.abs() < 1e-9, "identical feature sets FID={fid_ident}");

    let delta: Vec<f64> = (0..16).map(|i| 0.25 * (i as f64 + 1.0)).collect();
    let delta_norm_sq: f64 = delta.iter().map(|d| d * d).sum();
    let shifted_feats: Vec<Vec<f64>> = real_feats
        .iter()
        .map(|row| row.iter().zip(delta.iter()).map(|(&x, &d)| x + d).collect())
        .collect();
    let fid_shift = frechet_distance(&real_feats, &shifted_feats).unwrap();
    assert!(
        (fid_shift - delta_norm_sq).abs() < 1e-8,
        "shifted FID={fid_shift} != ||delta||^2={delta_norm_sq}"
    );
    let (mu_check, cov_check) = compute_mean_and_covariance(&real_feats).unwrap();
    assert_eq!(mu_check.len(), 16);
    assert_eq!(cov_check.len(), 16 * 16);

    // 7. D = 128 SPD accuracy & speed test using orthogonal Householder rotation Q = I - 2 u u^T
    let d128 = 128usize;
    let mut u = vec![0.0_f64; d128];
    let mut u_norm_sq = 0.0_f64;
    for (i, slot) in u.iter_mut().enumerate() {
        let v = ((i as f64 * 0.37).sin()) + 0.25;
        *slot = v;
        u_norm_sq += v * v;
    }
    let inv_u = 1.0 / u_norm_sq.sqrt();
    for slot in &mut u {
        *slot *= inv_u;
    }
    // Build Q * diag(lam_a) * Q^T and Q * diag(lam_b) * Q^T (dense SPD, known analytical FID)
    let mut q = vec![0.0_f64; d128 * d128];
    for i in 0..d128 {
        for j in 0..d128 {
            q[i * d128 + j] = (if i == j { 1.0 } else { 0.0 }) - 2.0 * u[i] * u[j];
        }
    }
    let lam_a: Vec<f64> = (0..d128).map(|i| 0.5 + 0.05 * (i as f64)).collect();
    let lam_b: Vec<f64> = (0..d128).map(|i| 1.2 + 0.03 * ((d128 - i) as f64)).collect();
    let mut cov_a = vec![0.0_f64; d128 * d128];
    let mut cov_b = vec![0.0_f64; d128 * d128];
    for i in 0..d128 {
        for j in i..d128 {
            let mut sa = 0.0;
            let mut sb = 0.0;
            for k in 0..d128 {
                let qik_qjk = q[i * d128 + k] * q[j * d128 + k];
                sa += lam_a[k] * qik_qjk;
                sb += lam_b[k] * qik_qjk;
            }
            cov_a[i * d128 + j] = sa;
            cov_a[j * d128 + i] = sa;
            cov_b[i * d128 + j] = sb;
            cov_b[j * d128 + i] = sb;
        }
    }
    let mu_a: Vec<f64> = (0..d128).map(|i| (i as f64) * 0.01).collect();
    let mu_b: Vec<f64> = (0..d128).map(|i| (i as f64) * 0.01 + 0.1).collect();
    let exact_128 = (d128 as f64) * 0.01
        + lam_a
            .iter()
            .zip(lam_b.iter())
            .map(|(&a, &b)| (a.sqrt() - b.sqrt()).powi(2))
            .sum::<f64>();
    let got_128 = frechet_distance_from_stats(&mu_a, &cov_a, &mu_b, &cov_b).unwrap();
    assert!(
        (got_128 - exact_128).abs() < 1e-6,
        "D=128 SPD FID mismatch: got={got_128}, exact={exact_128}"
    );

    // 7b. Rank-deficient N << D (N = 16, D = 256 -> >= 241 exact zero eigenvalues):
    //     must converge quickly without QL stall and yield exact identical (~0) & shifted (||delta||^2) FID.
    let mut low_rank_real = Vec::with_capacity(16);
    for _ in 0..16 {
        low_rank_real.push((0..256).map(|_| next_f()).collect::<Vec<f64>>());
    }
    let fid_lr_ident = frechet_distance(&low_rank_real, &low_rank_real).unwrap();
    assert!(
        fid_lr_ident.abs() < 1e-7,
        "rank-deficient N=16, D=256 identical FID={fid_lr_ident}"
    );
    let lr_delta: Vec<f64> = (0..256).map(|i| 0.05 * ((i % 7) as f64 - 3.0)).collect();
    let lr_delta_sq: f64 = lr_delta.iter().map(|d| d * d).sum();
    let low_rank_shifted: Vec<Vec<f64>> = low_rank_real
        .iter()
        .map(|row| row.iter().zip(lr_delta.iter()).map(|(&x, &d)| x + d).collect())
        .collect();
    let fid_lr_shift = frechet_distance(&low_rank_real, &low_rank_shifted).unwrap();
    assert!(
        (fid_lr_shift - lr_delta_sq).abs() < 1e-6,
        "rank-deficient N=16, D=256 shifted FID={fid_lr_shift} != ||delta||^2={lr_delta_sq}"
    );

    // 8. Unbiased Polynomial-Kernel KID: identical -> ~0, shifted -> positive, deterministic
    let const_set = vec![vec![1.0, -0.5, 0.25, 0.75]; 10];
    let (kid_const_m, kid_const_s) =
        kernel_inception_distance(&const_set, &const_set, 10, 10).unwrap();
    assert!(kid_const_m.abs() < 1e-12, "identical const KID mean={kid_const_m}");
    assert_eq!(kid_const_s, 0.0);

    // Two independent draws from the same uniform [-1, 1]^8 distribution -> KID close to 0
    let mut draw_a = Vec::with_capacity(40);
    let mut draw_b = Vec::with_capacity(40);
    for _ in 0..40 {
        draw_a.push((0..8).map(|_| next_f()).collect::<Vec<f64>>());
        draw_b.push((0..8).map(|_| next_f()).collect::<Vec<f64>>());
    }
    let (kid_same_1, kid_same_std_1) = kernel_inception_distance(&draw_a, &draw_b, 20, 20).unwrap();
    let (kid_same_2, kid_same_std_2) = kernel_inception_distance(&draw_a, &draw_b, 20, 20).unwrap();
    assert_eq!(kid_same_1, kid_same_2);
    assert_eq!(kid_same_std_1, kid_same_std_2);
    assert!(
        kid_same_1.abs() < 0.05,
        "expected same-distribution KID ~0, got {kid_same_1}"
    );
    assert!(kid_same_std_1 >= 0.0);

    // Shifted distribution -> strictly positive KID
    let draw_shifted: Vec<Vec<f64>> = draw_b
        .iter()
        .map(|row| row.iter().map(|&v| v + 1.5).collect())
        .collect();
    let (kid_shift, kid_shift_std) =
        kernel_inception_distance(&draw_a, &draw_shifted, 20, 20).unwrap();
    assert!(
        kid_shift > 0.2,
        "expected shifted distribution KID > 0.2, got {kid_shift}"
    );
    assert!(kid_shift_std.is_finite() && kid_shift_std >= 0.0);

    let rep = DistributionReport::from_features("test-backbone", &draw_a, &draw_shifted, 10, 20)
        .unwrap();
    assert_eq!(rep.n_real, 40);
    assert_eq!(rep.n_gen, 40);
    assert_eq!(rep.feature_dim, 8);
    assert!(rep.fid > 10.0);
    assert!(rep.kid_mean > 0.2);

    // 9. Error handling on invalid inputs
    let one_sample = vec![vec![1.0, 2.0]];
    let two_samples = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
    let wrong_dim = vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]];
    let with_nan = vec![vec![1.0, f64::NAN], vec![3.0, 4.0]];
    let with_inf = vec![vec![1.0, f64::INFINITY], vec![3.0, 4.0]];
    assert!(frechet_distance(&one_sample, &two_samples).is_err());
    assert!(frechet_distance(&two_samples, &one_sample).is_err());
    assert!(frechet_distance(&two_samples, &wrong_dim).is_err());
    assert!(frechet_distance(&with_nan, &two_samples).is_err());
    assert!(frechet_distance(&two_samples, &with_inf).is_err());
    assert!(kernel_inception_distance(&one_sample, &two_samples, 5, 2).is_err());
    assert!(kernel_inception_distance(&two_samples, &wrong_dim, 5, 2).is_err());
    assert!(kernel_inception_distance(&with_nan, &two_samples, 5, 2).is_err());
    assert!(kernel_inception_distance(&two_samples, &with_inf, 5, 2).is_err());
    assert!(kernel_inception_distance(&two_samples, &two_samples, 0, 2).is_err());
    assert!(kernel_inception_distance(&two_samples, &two_samples, 5, 1).is_err());
}

#[test]
fn protocols_dpg_absence_nodes_explicit_absence_and_ocr_unsolicited_words() {
    use crate::manifest::DpgQuestion;
    use crate::protocols::{
        dpg_expected_yes, evaluate_absence_results, evaluate_dpg_dependency_graph,
        parse_absence_response, score_ocr_targets,
    };

    // 1. DPG-Bench negative / absence node (`expected: Some("no")`) passes iff VLM answers `false`
    let qs = vec![
        DpgQuestion {
            id: "q1".to_owned(),
            question: "Is there a brass kettle on the stove?".to_owned(),
            parent_ids: Vec::new(),
            expected: None,
        },
        DpgQuestion {
            id: "q2".to_owned(),
            question: "Are there any people visible?".to_owned(),
            parent_ids: vec!["q1".to_owned()],
            expected: Some("no".to_owned()),
        },
    ];
    assert!(dpg_expected_yes(&qs[0]));
    assert!(!dpg_expected_yes(&qs[1]));

    let mut good_ans = BTreeMap::new();
    good_ans.insert("q1".to_owned(), true);
    good_ans.insert("q2".to_owned(), false);
    let res_good = evaluate_dpg_dependency_graph(&qs, &good_ans);
    assert_eq!(res_good.item_score, 1.0);
    assert_eq!(res_good.nodes_passed, 2);

    // If a person appeared (`q2 = true`), the absence node fails (`item_score = 0.5`).
    let mut bad_ans = BTreeMap::new();
    bad_ans.insert("q1".to_owned(), true);
    bad_ans.insert("q2".to_owned(), true);
    let res_bad = evaluate_dpg_dependency_graph(&qs, &bad_ans);
    assert_eq!(res_bad.item_score, 0.5);
    assert_eq!(res_bad.nodes_passed, 1);

    // 2. Explicit absence constraint parser + evaluator
    let constraints = vec!["watermark or logo".to_owned(), "any people".to_owned()];
    let parsed = parse_absence_response(
        r#"{"results": [{"index": 0, "absent": true, "detail": "clean"}, {"index": 1, "present": true, "detail": "person in corner"}]}"#,
        &constraints,
    )
    .unwrap();
    let abs_res = evaluate_absence_results(&constraints, &parsed);
    assert_eq!(abs_res.checks_total, 2);
    assert_eq!(abs_res.checks_passed, 1);
    assert!(!abs_res.strict_pass);
    assert_eq!(abs_res.pass_rate, 0.5);

    // 3. OCR unsolicited word count & precision
    let clean = score_ocr_targets(&["OPEN 24 HOURS".to_owned()], "OPEN 24 HOURS");
    assert_eq!(clean.exact_match_accuracy, 1.0);
    assert_eq!(clean.unsolicited_word_count, 0);
    assert_eq!(clean.word_precision, 1.0);

    let hallucinated = score_ocr_targets(
        &["OPEN 24 HOURS".to_owned()],
        "OPEN 24 HOURS XQZRT SALE BONUS",
    );
    assert_eq!(hallucinated.exact_match_accuracy, 1.0);
    assert_eq!(hallucinated.unsolicited_word_count, 3);
    assert!((hallucinated.word_precision - 0.5).abs() < 1e-4);

    // Empty expected targets (pure unsolicited-text guard)
    let no_text_clean = score_ocr_targets(&[], "");
    assert_eq!(no_text_clean.unsolicited_word_count, 0);
    assert_eq!(no_text_clean.word_precision, 1.0);

    let no_text_dirty = score_ocr_targets(&[], "RANDOM SIGNAGE");
    assert_eq!(no_text_dirty.unsolicited_word_count, 2);
    assert_eq!(no_text_dirty.word_precision, 0.0);
}

#[test]
fn arena_bootstrap_elo_ci_pairwise_wr_ci_and_binomial_p_value_invariants() {
    use crate::arena::{
        ArenaMatchRecord, ArenaOutcome, DEFAULT_BOOTSTRAP_RESAMPLES, DEFAULT_BOOTSTRAP_SEED,
        binomial_two_sided_p_value, bootstrap_bradley_terry_elo_ci,
        bootstrap_pairwise_win_rate_ci,
    };
    use crate::metrics::vlm_judge::PairwiseChoice;

    // 1. Exact two-sided binomial p-value
    assert_eq!(binomial_two_sided_p_value(0, 0), None);
    let p_even = binomial_two_sided_p_value(5, 5).unwrap();
    assert!((p_even - 1.0).abs() < 1e-6);
    let p_strong = binomial_two_sided_p_value(20, 2).unwrap();
    assert!(p_strong < 0.001, "expected p < 0.001 for 20-2, got {p_strong}");
    // Large N must not overflow
    let p_large = binomial_two_sided_p_value(80, 40).unwrap();
    assert!(p_large.is_finite() && p_large < 0.001);

    // 2. Pairwise win-rate 95% bootstrap CI
    assert_eq!(bootstrap_pairwise_win_rate_ci(0, 0, 0, 200, 42), None);
    let (wr_lo, wr_hi) = bootstrap_pairwise_win_rate_ci(30, 10, 0, 500, 42).unwrap();
    assert!(wr_lo > 0.5 && wr_lo <= 0.75 && wr_hi >= 0.75 && wr_hi <= 1.0);

    // 3. Bradley-Terry Elo 95% bootstrap CI is deterministic and brackets strong winner above 1000
    let models = vec!["arm_a".to_owned(), "arm_b".to_owned()];
    let mut matches = Vec::new();
    for i in 0..24 {
        let outcome = if i < 20 {
            ArenaOutcome::WinA
        } else {
            ArenaOutcome::WinB
        };
        matches.push(ArenaMatchRecord {
            item_id: format!("item_{i}"),
            track: EvalTrack::TextToImage,
            model_a: "arm_a".to_owned(),
            model_b: "arm_b".to_owned(),
            forward_choice: PairwiseChoice::First,
            swapped_choice: Some(PairwiseChoice::Second),
            outcome,
            forward_rationale: String::new(),
            swapped_rationale: String::new(),
            strip_path: None,
        });
    }
    let ci1 = bootstrap_bradley_terry_elo_ci(
        &models,
        &matches,
        DEFAULT_BOOTSTRAP_RESAMPLES,
        DEFAULT_BOOTSTRAP_SEED,
    )
    .unwrap();
    let ci2 = bootstrap_bradley_terry_elo_ci(
        &models,
        &matches,
        DEFAULT_BOOTSTRAP_RESAMPLES,
        DEFAULT_BOOTSTRAP_SEED,
    )
    .unwrap();
    assert_eq!(ci1, ci2);
    let (a_lo, a_hi) = ci1["arm_a"];
    let (b_lo, b_hi) = ci1["arm_b"];
    assert!(a_lo > 1000.0 && a_hi >= a_lo);
    assert!(b_hi < 1000.0 && b_hi >= b_lo);
}

#[test]
fn multi_ref_vlm_judge_scene_reference_rule_and_sc_only_parsing() {
    use std::sync::Mutex;

    use crate::metrics::vlm_judge::{
        build_pairwise_prompt_with_refs, build_viescore_prompt_with_refs, is_scene_reference_item,
    };

    struct CaptureVlmBackend {
        captured: Mutex<Vec<VlmRequest>>,
        response: String,
    }
    impl VlmJudgeBackend for CaptureVlmBackend {
        fn name(&self) -> &str {
            "capture-vlm"
        }
        fn complete(&self, req: &VlmRequest) -> crate::Result<String> {
            self.captured.lock().unwrap().push(req.clone());
            Ok(self.response.clone())
        }
    }

    // 1. Multi-ref scene-reference item (OmniContext pattern) triggers SCENE-REFERENCE RULE
    let mut scene_ref_item = sample_image_suite().items[1].clone();
    scene_ref_item.id = "oc_scene_character_0251".to_owned();
    scene_ref_item.category = "scene_character".to_owned();
    scene_ref_item.expect_scene_change = true;
    scene_ref_item.extra_references = vec![
        ReferenceAsset {
            path: Some("refs/scene_kitchen.png".to_owned()),
            url: None,
            sha256: None,
            width: None,
            height: None,
        },
        ReferenceAsset {
            path: Some("refs/mug.png".to_owned()),
            url: None,
            sha256: None,
            width: None,
            height: None,
        },
    ];
    assert!(is_scene_reference_item(&scene_ref_item));

    // Single-ref human_scene_action_paul_diag MUST NOT trigger scene-reference exemption
    let mut non_scene_ref = sample_image_suite().items[1].clone();
    non_scene_ref.id = "human_scene_action_paul_diag".to_owned();
    non_scene_ref.category = "human_scene_action".to_owned();
    non_scene_ref.expect_scene_change = true;
    non_scene_ref.extra_references.clear();
    assert!(!is_scene_reference_item(&non_scene_ref));

    // Explicit !expect_scene_change on Ref track DOES trigger scene-reference exemption
    let mut static_scene_ref = non_scene_ref.clone();
    static_scene_ref.expect_scene_change = false;
    assert!(is_scene_reference_item(&static_scene_ref));

    // 2. Multi-ref prompt clearly labels Image 1..3 INPUT REFERENCES + Image 4 GENERATED OUTPUT,
    //    applies SCENE-REFERENCE RULE, and drops pointwise PQ from the JSON schema.
    let multi_prompt = build_viescore_prompt_with_refs(&scene_ref_item, 3);
    assert!(multi_prompt.contains("Image 1..Image 3: INPUT REFERENCES"));
    assert!(multi_prompt.contains("Image 4: The GENERATED OUTPUT"));
    assert!(multi_prompt.contains("SCENE-REFERENCE RULE"));
    assert!(!multi_prompt.contains("\"PQ\""));

    let normal_prompt = build_viescore_prompt_with_refs(&non_scene_ref, 1);
    assert!(normal_prompt.contains("CRITICAL FAILURE RULE"));
    assert!(!normal_prompt.contains("SCENE-REFERENCE RULE"));

    // 3. Pairwise prompt for 3 references labels Images 1..3 INPUT REFERENCES, Image 4 Candidate A, Image 5 Candidate B
    let pw_multi = build_pairwise_prompt_with_refs(&scene_ref_item, VlmRubricPreset::VieScore, 3, false);
    assert!(pw_multi.contains("Images 1..3: INPUT REFERENCES"));
    assert!(pw_multi.contains("Image 4 (CANDIDATE A"));
    assert!(pw_multi.contains("Image 5 (CANDIDATE B"));
    assert!(pw_multi.contains("ANTI-BIAS PROTOCOL"));

    // 4. VieScoreJudge::judge_item_with_refs forwards ALL 3 references + 1 output = 4 images
    //    and parses SC-only JSON (pq = None, overall = sc)
    let backend = CaptureVlmBackend {
        captured: Mutex::new(Vec::new()),
        response: r#"{"SC": 8.5, "copy_paste_detected": false, "rationale": "All 3 refs integrated cleanly."}"#.to_owned(),
    };
    let judge = VieScoreJudge::new(backend);
    let r1 = gradient_image(32, 32, 1);
    let r2 = gradient_image(32, 32, 20);
    let r3 = gradient_image(32, 32, 40);
    let out = gradient_image(32, 32, 80);
    let score = judge
        .judge_item_with_refs(&scene_ref_item, &out, &[&r1, &r2, &r3])
        .unwrap();
    assert_eq!(score.sc, 8.5);
    assert_eq!(score.pq, None);
    assert_eq!(score.overall, 8.5);
    let reqs = judge.backend().captured.lock().unwrap();
    assert_eq!(reqs.len(), 1);
    assert_eq!(reqs[0].images.len(), 4);
    assert_eq!(reqs[0].images[0].id, "ref_1");
    assert_eq!(reqs[0].images[1].id, "ref_2");
    assert_eq!(reqs[0].images[2].id, "ref_3");
    assert_eq!(reqs[0].images[3].id, "output");
}

#[test]
fn dpg_geneval2_counting_nodes_rewrite_and_parse_counts_and_parent_ids() {
    use crate::protocols::{
        build_dpg_vqa_prompt, dpg_expected_count, evaluate_dpg_dependency_graph,
        format_dpg_question_for_vqa, is_counting_dpg_question, parse_dpg_vqa_response,
    };

    let q_count1 = DpgQuestion {
        id: "q1".to_owned(),
        question: "How many backpacks are in the image?".to_owned(),
        parent_ids: vec![],
        expected: Some("one".to_owned()),
    };
    let q_count7 = DpgQuestion {
        id: "q2".to_owned(),
        question: "How many croissants are in the image?".to_owned(),
        parent_ids: vec!["1".to_owned()],
        expected: Some("seven".to_owned()),
    };
    let q_count0 = DpgQuestion {
        id: "q3".to_owned(),
        question: "How many bicycles are in the image?".to_owned(),
        parent_ids: vec![],
        expected: Some("0".to_owned()),
    };
    let q_bool = DpgQuestion {
        id: "q4".to_owned(),
        question: "Is the backpack red?".to_owned(),
        parent_ids: vec!["q1".to_owned()],
        expected: Some("Yes".to_owned()),
    };

    assert!(is_counting_dpg_question(&q_count1));
    assert_eq!(dpg_expected_count(&q_count1), Some(1));
    assert_eq!(dpg_expected_count(&q_count7), Some(7));
    assert_eq!(dpg_expected_count(&q_count0), Some(0));
    assert!(!is_counting_dpg_question(&q_bool));

    // Rewrites open-ended counting question to explicit yes/no exact-count check
    assert_eq!(
        format_dpg_question_for_vqa(&q_count1),
        "Are there exactly 1 backpacks in the image?"
    );
    assert_eq!(
        format_dpg_question_for_vqa(&q_count7),
        "Are there exactly 7 croissants in the image?"
    );
    assert_eq!(
        format_dpg_question_for_vqa(&q_count0),
        "Are there exactly 0 bicycles in the image?"
    );
    assert_eq!(format_dpg_question_for_vqa(&q_bool), "Is the backpack red?");

    // Prompt builder emits rewritten yes/no count questions
    let item = &sample_image_suite().items[0];
    let questions = vec![q_count1.clone(), q_count7.clone(), q_count0.clone(), q_bool.clone()];
    let prompt = build_dpg_vqa_prompt(item, &questions);
    assert!(prompt.contains("Are there exactly 1 backpacks in the image?"));
    assert!(prompt.contains("Are there exactly 7 croissants in the image?"));

    // Parser accepts both booleans AND integer / number-word counts on counting nodes
    let raw_mixed = r#"{"answers": {"q1": true, "q2": 7, "q3": "zero", "q4": "yes"}}"#;
    let parsed = parse_dpg_vqa_response(raw_mixed, &questions).unwrap();
    assert_eq!(parsed["q1"], true);
    assert_eq!(parsed["q2"], true);
    assert_eq!(parsed["q3"], true);
    assert_eq!(parsed["q4"], true);

    // Count mismatch evaluates to false, and parent "1" <-> "q1" zeroing propagates to child q2 & q4
    let raw_mismatch = r#"{"answers": {"q1": 2, "q2": "seven", "q3": true, "q4": true}}"#;
    let parsed_bad = parse_dpg_vqa_response(raw_mismatch, &questions).unwrap();
    assert_eq!(parsed_bad["q1"], false);
    assert_eq!(parsed_bad["q2"], true);
    let eval = evaluate_dpg_dependency_graph(&questions, &parsed_bad);
    assert_eq!(eval.nodes[0].effective_score, 0.0); // q1 failed (2 != 1)
    assert!(eval.nodes[1].zeroed_by_parent); // q2 had parent_ids: ["1"] -> matched "q1"
    assert_eq!(eval.nodes[1].effective_score, 0.0);
    assert_eq!(eval.nodes[2].effective_score, 1.0); // q3 independent
    assert!(eval.nodes[3].zeroed_by_parent); // q4 had parent_ids: ["q1"]
    assert_eq!(eval.nodes[3].effective_score, 0.0);

    // Non-counting boolean node still rejects numeric values strictly
    let raw_bad_bool = r#"{"answers": {"q1": true, "q2": true, "q3": true, "q4": 3}}"#;
    assert!(parse_dpg_vqa_response(raw_bad_bool, &questions).is_err());
}

#[test]
fn preservation_and_identity_gating_excludes_noops_copypastes_and_non_humans() {
    use crate::validity::{PRESERVATION_GATE_MIN_VLM_SC, passes_preservation_gate};

    assert_eq!(PRESERVATION_GATE_MIN_VLM_SC, 8.0);
    assert!(passes_preservation_gate(None, false));
    assert!(!passes_preservation_gate(None, true));

    // Item 1: succeeded human Ref (SC=8.5, !cp, is_human=true) -> INCLUDED in FaceID, DINOv2-I, SSIM
    let mut ok_human = make_scored_item("m1", EvalTrack::ReferenceIdentity, "ref_ok", 8.5, 9.0, Some(0.72), false);
    ok_human.is_human = true;
    ok_human.dinov2_i = Some(0.80);
    ok_human.copy_paste = Some(crate::metrics::ssim::CopyPasteReport {
        ssim_luma: 0.70,
        ssim_rgb: 0.70,
        ms_ssim: 0.70,
        norm_l1: 0.10,
        mse: 0.02,
        psnr_db: 17.0,
        frac_changed: 0.40,
        edge_diff: 0.15,
        hist_sim: 0.80,
    });

    // Item 2: ignored no-op Edit (SC=2.0, !cp) with SSIM=0.99, DINOv2=0.99 -> MUST BE EXCLUDED!
    let mut noop_edit = make_scored_item("m1", EvalTrack::ImageEdit, "edit_noop", 2.0, 9.0, None, false);
    noop_edit.dinov2_i = Some(0.99);
    noop_edit.copy_paste = Some(crate::metrics::ssim::CopyPasteReport {
        ssim_luma: 0.99,
        ssim_rgb: 0.99,
        ms_ssim: 0.99,
        norm_l1: 0.001,
        mse: 0.0001,
        psnr_db: 40.0,
        frac_changed: 0.01,
        edge_diff: 0.01,
        hist_sim: 0.99,
    });

    // Item 3: copy-paste Ref (SC=9.0, cp=true, is_human=true) with FaceID=0.99 -> MUST BE EXCLUDED!
    let mut cp_human = make_scored_item("m1", EvalTrack::ReferenceIdentity, "ref_cp", 9.0, 9.0, Some(0.99), true);
    cp_human.is_human = true;
    cp_human.dinov2_i = Some(0.99);

    // Item 4: non-human object with accidental face_id populated (is_human=false, SC=9.0) -> FaceID EXCLUDED!
    let mut lego_obj = make_scored_item("m1", EvalTrack::ReferenceIdentity, "ref_lego", 9.0, 9.0, Some(0.15), false);
    lego_obj.is_human = false;
    lego_obj.dinov2_i = Some(0.90);

    let models = vec!["m1".to_owned()];
    let agg = aggregate_report(&[ok_human, noop_edit, cp_human, lego_obj], &models, &BTreeMap::new());
    let m1 = &agg["m1"];

    // FaceID only includes ok_human (0.72), excluding cp_human (0.99) and lego_obj (is_human=false)
    assert_eq!(m1.face_id.as_ref().unwrap().count, 1);
    assert!((m1.face_id.as_ref().unwrap().mean - 0.72).abs() < 1e-6);

    // DINOv2-I only includes ok_human (0.80) and lego_obj (0.90) -> mean 0.85 (excludes noop 0.99 & cp 0.99)
    assert_eq!(m1.dinov2_i.as_ref().unwrap().count, 2);
    assert!((m1.dinov2_i.as_ref().unwrap().mean - 0.85).abs() < 1e-6);

    // Track-level SSIM only includes ok_human (0.70), excluding noop_edit (0.99)
    let ref_ssim = m1.tracks[&EvalTrack::ReferenceIdentity].ssim_luma.as_ref().unwrap();
    assert_eq!(ref_ssim.count, 1);
    assert!((ref_ssim.mean - 0.70).abs() < 1e-6);
    assert!(m1.tracks[&EvalTrack::ImageEdit].ssim_luma.is_none());
}

#[test]
fn arena_resolution_normalization_multi_ref_bias_diagnostics_and_per_track_best_arm() {
    use std::sync::Mutex;

    use crate::arena::{
        ArenaConfig, ArenaMatchRecord, ArenaOutcome, compute_arena_bias_diagnostics,
        render_arena_markdown, run_arena,
    };
    use crate::metrics::vlm_judge::{PairwiseChoice, normalize_pair_for_arena};
    use crate::prompt_expander::{
        ArmOutcome, ArmRunStatus, BlindSlotMapping, ItemComparisonRecord, PromptExpanderArm,
        build_prompt_expander_report, render_prompt_expander_markdown,
    };

    // 1. Resolution normalization equalizes asymmetric candidates (2048x2048 vs 1024x1024 -> both 1024x1024)
    let hi_res = gradient_image(2048, 2048, 5);
    let lo_res = gradient_image(1024, 1024, 25);
    let (norm_a, norm_b) = normalize_pair_for_arena(&hi_res, &lo_res, 1024).unwrap();
    assert_eq!((norm_a.width, norm_a.height), (1024, 1024));
    assert_eq!((norm_b.width, norm_b.height), (1024, 1024));

    // Also caps both symmetrically when max_side < min candidate edge
    let (cap_a, cap_b) = normalize_pair_for_arena(&hi_res, &lo_res, 512).unwrap();
    assert_eq!((cap_a.width, cap_a.height), (512, 512));
    assert_eq!((cap_b.width, cap_b.height), (512, 512));

    // 2. Multi-ref Arena forwards ALL reference images + normalizes candidate resolutions
    let dir = tempfile::tempdir().unwrap();
    let ds_dir = dir.path().join("datasets");
    let res_dir = dir.path().join("results");
    let mut multi_item = sample_image_suite().items[1].clone();
    multi_item.id = "oc_scene_multi_01".to_owned();
    multi_item.category = "scene_character".to_owned();
    multi_item.extra_references = vec![ReferenceAsset {
        path: Some("refs/scene_bg.png".to_owned()),
        url: None,
        sha256: None,
        width: None,
        height: None,
    }];
    let ref1_path = ds_dir.join(multi_item.reference_path().unwrap());
    let ref2_path = ds_dir.join("refs/scene_bg.png");
    std::fs::create_dir_all(ref1_path.parent().unwrap()).unwrap();
    std::fs::create_dir_all(ref2_path.parent().unwrap()).unwrap();
    let ref_img = gradient_image(64, 64, 10);
    write_image_rgb(&ref1_path, &ref_img.data, 64, 64).unwrap();
    write_image_rgb(&ref2_path, &ref_img.data, 64, 64).unwrap();

    // Model A renders at 256x256, Model B renders at 128x128
    let out_a_path = res_dir.join("model-a/ref/oc_scene_multi_01.png");
    let out_b_path = res_dir.join("model-b/ref/oc_scene_multi_01.png");
    std::fs::create_dir_all(out_a_path.parent().unwrap()).unwrap();
    std::fs::create_dir_all(out_b_path.parent().unwrap()).unwrap();
    let img_256 = gradient_image(256, 256, 30);
    let img_128 = gradient_image(128, 128, 60);
    write_image_rgb(&out_a_path, &img_256.data, 256, 256).unwrap();
    write_image_rgb(&out_b_path, &img_128.data, 128, 128).unwrap();

    struct ArenaCaptureBackend(Mutex<Vec<VlmRequest>>);
    impl VlmJudgeBackend for ArenaCaptureBackend {
        fn name(&self) -> &str {
            "arena-capture"
        }
        fn complete(&self, req: &VlmRequest) -> crate::Result<String> {
            let mut guard = self.0.lock().unwrap();
            let idx = guard.len();
            guard.push(req.clone());
            // Forward chooses 1, swapped chooses 2 -> consistent WinA
            if idx % 2 == 0 {
                Ok(r#"{"winner": 1, "rationale": "Candidate A cleaner"}"#.to_owned())
            } else {
                Ok(r#"{"winner": 2, "rationale": "Candidate B cleaner"}"#.to_owned())
            }
        }
    }

    let capture = ArenaCaptureBackend(Mutex::new(Vec::new()));
    let models = vec!["model-a".to_owned(), "model-b".to_owned()];
    let report = run_arena(
        &capture,
        &models,
        &[&multi_item],
        &res_dir,
        &ds_dir,
        None,
        &ArenaConfig::default(),
    )
    .unwrap();
    let captured_reqs = capture.0.lock().unwrap();
    assert_eq!(captured_reqs.len(), 2); // forward + swapped
    for req in captured_reqs.iter() {
        // 2 references + 2 candidates = 4 images
        assert_eq!(req.images.len(), 4);
        assert_eq!(req.images[0].id, "ref_1");
        assert_eq!(req.images[1].id, "ref_2");
        assert_eq!(req.images[2].id, "cand_1");
        assert_eq!(req.images[3].id, "cand_2");
        assert!(req.prompt.contains("Images 1..2: INPUT REFERENCES"));
        // Both candidate images normalized to matching 128x128 dimensions
        assert_eq!((req.images[2].image.width, req.images[2].image.height), (128, 128));
        assert_eq!((req.images[3].image.width, req.images[3].image.height), (128, 128));
    }
    assert_eq!(report.bias_diagnostics.swap_evaluated_matches, 1);
    assert_eq!(report.bias_diagnostics.swap_agreed_matches, 1);
    assert_eq!(report.bias_diagnostics.swap_agreement_rate, 1.0);
    let arena_md = render_arena_markdown(&report);
    assert!(arena_md.contains("Swap-Agreement & Bias Diagnostics:"));

    // 3. Bias diagnostics count pos1 bias, pos2 bias, and one-sided ties accurately
    let diag = compute_arena_bias_diagnostics(&[
        ArenaMatchRecord {
            item_id: "i1".to_owned(),
            track: EvalTrack::ImageEdit,
            model_a: "a".to_owned(),
            model_b: "b".to_owned(),
            forward_choice: PairwiseChoice::Second,
            swapped_choice: Some(PairwiseChoice::Second),
            outcome: ArenaOutcome::PositionBiasTie,
            forward_rationale: String::new(),
            swapped_rationale: String::new(),
            strip_path: None,
        },
        ArenaMatchRecord {
            item_id: "i2".to_owned(),
            track: EvalTrack::ImageEdit,
            model_a: "a".to_owned(),
            model_b: "b".to_owned(),
            forward_choice: PairwiseChoice::First,
            swapped_choice: Some(PairwiseChoice::First),
            outcome: ArenaOutcome::PositionBiasTie,
            forward_rationale: String::new(),
            swapped_rationale: String::new(),
            strip_path: None,
        },
        ArenaMatchRecord {
            item_id: "i3".to_owned(),
            track: EvalTrack::ImageEdit,
            model_a: "a".to_owned(),
            model_b: "b".to_owned(),
            forward_choice: PairwiseChoice::First,
            swapped_choice: Some(PairwiseChoice::Tie),
            outcome: ArenaOutcome::PositionBiasTie,
            forward_rationale: String::new(),
            swapped_rationale: String::new(),
            strip_path: None,
        },
        ArenaMatchRecord {
            item_id: "i4".to_owned(),
            track: EvalTrack::ImageEdit,
            model_a: "a".to_owned(),
            model_b: "b".to_owned(),
            forward_choice: PairwiseChoice::First,
            swapped_choice: Some(PairwiseChoice::Second),
            outcome: ArenaOutcome::WinA,
            forward_rationale: String::new(),
            swapped_rationale: String::new(),
            strip_path: None,
        },
    ]);
    assert_eq!(diag.swap_evaluated_matches, 4);
    assert_eq!(diag.swap_agreed_matches, 1);
    assert_eq!(diag.pos1_bias_count, 1);
    assert_eq!(diag.pos2_bias_count, 1);
    assert_eq!(diag.one_sided_tie_count, 1);
    assert!((diag.swap_agreement_rate - 0.25).abs() < 1e-6);

    // 4. Per-(model, track) BEST_ARM selects independently on T2I vs ImageEdit
    let make_pe_arm = |arm: PromptExpanderArm, sc: f64, ssim: Option<f64>| ArmOutcome {
        arm,
        status: ArmRunStatus::Ok,
        prompt_sent: "p".to_owned(),
        negative_prompt_sent: None,
        expanded_prompt: Some("p".to_owned()),
        expander_label: Some(arm.short_label().to_owned()),
        rewrite_latency_ms: Some(100),
        render_elapsed_s: Some(2.0),
        output_image: Some("out.png".to_owned()),
        output_video: None,
        output_size: Some([1024, 1024]),
        contracts: None,
        signal: None,
        copy_paste: ssim.map(|s| crate::metrics::ssim::CopyPasteReport {
            ssim_luma: s,
            ssim_rgb: s,
            ms_ssim: s,
            norm_l1: 0.05,
            mse: 0.01,
            psnr_db: 20.0,
            frac_changed: 0.2,
            edge_diff: 0.1,
            hist_sim: 0.9,
        }),
        video: None,
        vlm: Some(VieScore {
            sc,
            pq: None,
            overall: sc,
            copy_paste_detected: false,
            rationale: "ok".to_owned(),
            raw_response: String::new(),
        }),
        vlm_components: BTreeMap::new(),
        ocr: None,
        geneval: None,
        dpg: None,
        absence: None,
        dinov2_i: None,
        error: String::new(),
    };

    // On T2I, UniversalQwen4 wins (SC=9.2 vs Raw 6.5); on ImageEdit, Raw wins (SC=9.0 vs UniversalQwen4 5.0).
    let t2i_rec = ItemComparisonRecord {
        model: "flux-2-klein-9b".to_owned(),
        target: "flux-2-klein-9b/generate".to_owned(),
        item_id: "t2i_1".to_owned(),
        track: EvalTrack::TextToImage,
        category: "terse".to_owned(),
        seed: 1,
        raw_draft: "fox".to_owned(),
        intent_plain: "fox".to_owned(),
        reference_image: None,
        extra_reference_images: vec![],
        has_official_pe: false,
        arm1_raw: make_pe_arm(PromptExpanderArm::Raw, 6.5, None),
        arm2_official_pe: make_pe_arm(PromptExpanderArm::OfficialPe, 0.0, None),
        arm3_universal_qwen4: make_pe_arm(PromptExpanderArm::UniversalQwen4, 9.2, None),
        blind_mapping: BlindSlotMapping {
            slot_a: PromptExpanderArm::Raw,
            slot_b: PromptExpanderArm::UniversalQwen4,
            slot_c: None,
        },
        blind_strip_path: None,
        pairwise_matches: vec![ArenaMatchRecord {
            item_id: "t2i_1".to_owned(),
            track: EvalTrack::TextToImage,
            model_a: PromptExpanderArm::UniversalQwen4.as_str().to_owned(),
            model_b: PromptExpanderArm::Raw.as_str().to_owned(),
            forward_choice: PairwiseChoice::First,
            swapped_choice: Some(PairwiseChoice::Second),
            outcome: ArenaOutcome::WinA,
            forward_rationale: String::new(),
            swapped_rationale: String::new(),
            strip_path: None,
        }],
    };
    let edit_rec = ItemComparisonRecord {
        model: "flux-2-klein-9b".to_owned(),
        target: "flux-2-klein-9b/generate".to_owned(),
        item_id: "edit_1".to_owned(),
        track: EvalTrack::ImageEdit,
        category: "edit".to_owned(),
        seed: 2,
        raw_draft: "change hat to red".to_owned(),
        intent_plain: "change hat to red".to_owned(),
        reference_image: Some("ref.png".to_owned()),
        extra_reference_images: vec![],
        has_official_pe: false,
        arm1_raw: make_pe_arm(PromptExpanderArm::Raw, 9.0, Some(0.84)),
        arm2_official_pe: make_pe_arm(PromptExpanderArm::OfficialPe, 0.0, None),
        // Failed edit with SC=5.0 and SSIM=0.99 must be gated out of mean_edit_ssim!
        arm3_universal_qwen4: make_pe_arm(PromptExpanderArm::UniversalQwen4, 5.0, Some(0.99)),
        blind_mapping: BlindSlotMapping {
            slot_a: PromptExpanderArm::Raw,
            slot_b: PromptExpanderArm::UniversalQwen4,
            slot_c: None,
        },
        blind_strip_path: None,
        pairwise_matches: vec![ArenaMatchRecord {
            item_id: "edit_1".to_owned(),
            track: EvalTrack::ImageEdit,
            model_a: PromptExpanderArm::UniversalQwen4.as_str().to_owned(),
            model_b: PromptExpanderArm::Raw.as_str().to_owned(),
            forward_choice: PairwiseChoice::Second,
            swapped_choice: Some(PairwiseChoice::First),
            outcome: ArenaOutcome::WinB,
            forward_rationale: String::new(),
            swapped_rationale: String::new(),
            strip_path: None,
        }],
    };
    let pe_report = build_prompt_expander_report(
        "track-test",
        "sha",
        "pod",
        "H100",
        "rewriter",
        "judge",
        VlmRubricPreset::VieScore,
        true,
        vec![t2i_rec, edit_rec],
    )
    .unwrap();
    let best_by_track = &pe_report.models[0].best_arm_by_track;
    assert_eq!(best_by_track.get("t2i").map(String::as_str), Some("arm3_universal_qwen4"));
    assert_eq!(best_by_track.get("edit").map(String::as_str), Some("arm1_raw"));
    // Gated Edit SSIM: arm1_raw (SC=9.0) has Some(0.84); arm3_universal_qwen4 (SC=5.0) is gated out -> None!
    assert_eq!(pe_report.models[0].arm_stats["arm1_raw"].mean_edit_ssim, Some(0.84));
    assert_eq!(pe_report.models[0].arm_stats["arm3_universal_qwen4"].mean_edit_ssim, None);
    let pe_md = render_prompt_expander_markdown(&pe_report);
    assert!(pe_md.contains("Best Arm"));
    assert!(!pe_md.contains("PickScore"));
    assert!(!pe_md.contains("CLIP-T"));
}

#[test]
fn ocr_exact_match_handles_outer_sentence_punctuation_and_fullwidth_chars() {
    use crate::protocols::{normalize_ocr_text, score_ocr_targets};

    // Trailing period inside American-style quote matches clean rendered sign
    let res1 = score_ocr_targets(
        &["WHISPERING PINES RETREAT.".to_owned()],
        "whispering pines retreat",
    );
    assert_eq!(res1.exact_match_accuracy, 1.0);
    assert_eq!(res1.word_accuracy, 1.0);

    // Trailing comma / exclamation / quotes stripped on outer boundary
    let res2 = score_ocr_targets(
        &["SILENCE BEYOND THIS POINT,".to_owned()],
        "SILENCE BEYOND THIS POINT",
    );
    assert_eq!(res2.exact_match_accuracy, 1.0);

    // Fullwidth CJK punctuation + optional spacing/newlines around punctuation normalized to ASCII
    assert_eq!(normalize_ocr_text("Hello，world！"), "hello, world!");
    let res3 = score_ocr_targets(
        &["你好，世界！".to_owned()],
        "你好,世界",
    );
    assert_eq!(res3.exact_match_accuracy, 1.0);
    assert_eq!(res3.word_accuracy, 1.0);
    let res4 = score_ocr_targets(
        &["OPEN， 24 HOURS！".to_owned()],
        "OPEN, 24 HOURS",
    );
    assert_eq!(res4.exact_match_accuracy, 1.0);
    assert_eq!(res4.word_accuracy, 1.0);
    let res5 = score_ocr_targets(
        &["OPEN，24 HOURS！".to_owned()],
        "OPEN, 24 HOURS",
    );
    assert_eq!(res5.exact_match_accuracy, 1.0);
    assert_eq!(res5.word_accuracy, 1.0);

    // Real sota_hard_bench Chinese fullwidth-comma + space/newline OCR regression
    let cn_expected = vec!["人生靠自己，三分天注定七分靠打拼".to_owned()];
    let cn_ascii_space = score_ocr_targets(&cn_expected, "人生靠自己, 三分天注定七分靠打拼");
    assert_eq!(cn_ascii_space.exact_match_accuracy, 1.0);
    assert_eq!(cn_ascii_space.word_accuracy, 1.0);
    assert_eq!(cn_ascii_space.normalized_levenshtein, 1.0);

    let cn_newline = score_ocr_targets(&cn_expected, "人生靠自己，\n三分天注定七分靠打拼");
    assert_eq!(cn_newline.exact_match_accuracy, 1.0);
    assert_eq!(cn_newline.word_accuracy, 1.0);
    assert_eq!(cn_newline.normalized_levenshtein, 1.0);

    // Still rejects genuinely different words & substrings (no false positive on CAT vs SCATTERED)
    let res_neg = score_ocr_targets(&["CAT".to_owned()], "SCATTERED");
    assert_eq!(res_neg.exact_match_accuracy, 0.0);
    assert_eq!(res_neg.word_accuracy, 0.0);
}

#[test]
fn compare_requires_matching_samples_with_no_duplicates() {
    let report = |ids: &[&str]| {
        let protocol = EvalProtocol::new("suite", EvalLane::QualityBenchmark, vec![], 42);
        let rows: Vec<_> = ids.iter()
            .map(|id| make_scored_item("sdxl", EvalTrack::TextToImage, id, 9., 9., None, false))
            .collect();
        let models = vec!["sdxl".to_owned()];
        let agg = aggregate_report(&rows, &models, &BTreeMap::new());
        let gate = evaluate_gate(&protocol, &agg, &GateThresholds::default(), None).unwrap();
        EvalReport::build(protocol, models, vec![EvalTrack::TextToImage], agg, gate, rows).unwrap()
    };
    let base = report(&["a", "b"]);
    for ids in [&["c", "d"][..], &["a"], &["a", "b", "b"], &["b", "c"]] {
        let cmp = compare_reports(&base, &report(ids), &ComparisonConfig::default()).unwrap();
        assert_eq!(cmp.verdict, Verdict::Indeterminate, "{ids:?}");
        assert!(!cmp.warnings.is_empty());
        assert!(cmp.models.is_empty());
    }
    let matched = compare_reports(&base, &report(&["b", "a"]), &ComparisonConfig::default()).unwrap();
    assert_eq!(matched.verdict, Verdict::Pass);
    assert_eq!(matched.models.len(), 1);

    let mut bad_total = report(&["a", "b"]);
    bad_total.aggregates.get_mut("sdxl").unwrap().total = 99;
    let cmp_total = compare_reports(&base, &bad_total, &ComparisonConfig::default()).unwrap();
    assert_eq!(cmp_total.verdict, Verdict::Indeterminate);
    assert!(
        cmp_total
            .warnings
            .iter()
            .any(|w| w.contains("aggregate total mismatch")),
        "expected aggregate total mismatch warning, got: {:?}",
        cmp_total.warnings
    );
}

#[test]
fn render_cache_binds_request_reference_bytes_and_output() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    let model = default_model_catalog().into_iter().find(|m| m.name == "sdxl").unwrap();
    let mut target = CheckpointTarget::from_model(model);
    target.step = Some(50);
    let mut item = sample_image_suite().items.remove(0);
    item.input_image = Some("ref.png".to_owned());
    let mut cfg = RunnerConfig {
        results_dir: dir.join("results"),
        datasets_dir: dir.to_path_buf(),
        lane: Some("bf16".to_owned()),
        cozy_bin: dir.join("never-executed").to_string_lossy().into_owned(),
        ..Default::default()
    };
    let path = cfg.results_dir.join(&target.label).join(item.track.as_str())
        .join(format!("{}.png", item.id));
    let meta = path.with_extension("meta.json");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    write_image_rgb(&path, &gradient_image(128, 128, 0).data, 128, 128).unwrap();
    std::fs::write(dir.join("ref.png"), b"reference").unwrap();
    let make_key = |t: &CheckpointTarget, i: &EvalItem, c: &RunnerConfig| {
        let request = build_request_payload(&t.model, i, dir, c.seed, c.megapixels_override).unwrap();
        crate::runner::render_key(t, i, c, &request).unwrap()
    };
    let key = make_key(&target, &item, &cfg);
    let mut record = crate::runner::run_one(&target, &item, &RunnerConfig {
        dry_run: true, ..cfg.clone()
    }).unwrap();
    record.status = RunStatus::Ok;
    crate::render_cache::save(&meta, &path, &key, &record, true).unwrap();
    let hit = crate::runner::run_one(&target, &item, &cfg).unwrap();
    assert_eq!(hit.status, RunStatus::SkippedExisting);
    assert_eq!(hit.request, record.request);
    cfg.seed = 999;
    assert_ne!(key.input_key, make_key(&target, &item, &cfg).input_key);
    assert!(crate::runner::run_one(&target, &item, &cfg).is_err());
    cfg.seed = 42;
    cfg.lane = Some("int8".into());
    assert_ne!(key.input_key, make_key(&target, &item, &cfg).input_key);
    cfg.lane = Some("bf16".into());
    target.step = Some(900);
    assert_ne!(key.input_key, make_key(&target, &item, &cfg).input_key);
    target.step = Some(50);
    cfg.extra_lora_overrides.push("changed".into());
    assert_ne!(key.input_key, make_key(&target, &item, &cfg).input_key);
    cfg.extra_lora_overrides.clear();
    item.prompt.push('!');
    assert_ne!(key.input_key, make_key(&target, &item, &cfg).input_key);
    item.prompt.pop();
    std::fs::write(dir.join("ref.png"), b"changed").unwrap();
    assert_ne!(key.input_key, make_key(&target, &item, &cfg).input_key);
    write_image_rgb(&path, &gradient_image(128, 128, 9).data, 128, 128).unwrap();
    assert!(crate::render_cache::load::<serde_json::Value>(&meta, &path, &key, false).unwrap().is_none());
    assert!(crate::render_cache::load::<serde_json::Value>(&meta, &path, &key, true).is_err());
}

#[test]
fn runner_cross_pod_resume_survives_relocated_datasets_dir_with_identical_ref_bytes() {
    let temp = tempfile::tempdir().unwrap();
    let pod_a_datasets = temp.path().join("pod_a/datasets");
    let pod_b_datasets = temp.path().join("pod_b/datasets");
    std::fs::create_dir_all(&pod_a_datasets).unwrap();
    std::fs::create_dir_all(&pod_b_datasets).unwrap();
    std::fs::write(pod_a_datasets.join("ref.png"), b"identical-reference-bytes").unwrap();
    std::fs::write(pod_b_datasets.join("ref.png"), b"identical-reference-bytes").unwrap();

    let model = default_model_catalog()
        .into_iter()
        .find(|m| m.name == "qwen-image-2")
        .unwrap();
    let target = CheckpointTarget::from_model(model);
    let mut item = sample_image_suite().items.remove(0);
    item.track = EvalTrack::ImageEdit;
    item.input_image = Some("ref.png".to_owned());

    let cfg_a = RunnerConfig {
        results_dir: temp.path().join("results"),
        datasets_dir: pod_a_datasets.clone(),
        lane: Some("bf16".to_owned()),
        cozy_bin: temp.path().join("never-executed").to_string_lossy().into_owned(),
        ..Default::default()
    };
    let path = cfg_a
        .results_dir
        .join(&target.label)
        .join(item.track.as_str())
        .join(format!("{}.png", item.id));
    let meta = path.with_extension("meta.json");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    write_image_rgb(&path, &gradient_image(64, 64, 3).data, 64, 64).unwrap();

    let payload_a =
        build_request_payload(&target.model, &item, &pod_a_datasets, cfg_a.seed, None).unwrap();
    let key_a = crate::runner::render_key(&target, &item, &cfg_a, &payload_a).unwrap();
    let mut record = crate::runner::run_one(
        &target,
        &item,
        &RunnerConfig {
            dry_run: true,
            ..cfg_a.clone()
        },
    )
    .unwrap();
    record.status = RunStatus::Ok;
    crate::render_cache::save(&meta, &path, &key_a, &record, true).unwrap();

    // Relocate datasets_dir to pod_b with identical bytes: live resume must hit!
    let mut cfg_b = RunnerConfig {
        datasets_dir: pod_b_datasets.clone(),
        ..cfg_a
    };
    let payload_b =
        build_request_payload(&target.model, &item, &pod_b_datasets, cfg_b.seed, None).unwrap();
    let key_b = crate::runner::render_key(&target, &item, &cfg_b, &payload_b).unwrap();
    assert_eq!(key_a.input_key, key_b.input_key);
    assert_eq!(key_a.runtime_key, key_b.runtime_key);
    let resumed = crate::runner::run_one(&target, &item, &cfg_b).unwrap();
    assert_eq!(resumed.status, RunStatus::SkippedExisting);

    // Switching --machine in live mode must invalidate runtime_key and attempt fresh render.
    cfg_b.machine = Some("gpu-pod-2".to_owned());
    let key_other_machine = crate::runner::render_key(&target, &item, &cfg_b, &payload_b).unwrap();
    assert_eq!(key_a.input_key, key_other_machine.input_key);
    assert_ne!(key_a.runtime_key, key_other_machine.runtime_key);
    assert!(crate::runner::run_one(&target, &item, &cfg_b).is_err());
}

#[test]
fn score_only_allows_rubric_and_git_sha_changes_but_rejects_render_input_or_media_changes() {
    use crate::prompt_expander::{
        ArmOutcome, ArmRunStatus, PromptExpanderArm, PromptExpanderConfig, PromptExpanderItem,
        arm_key, cached_arm, prompt_expander_model_catalog,
    };

    let dir = tempfile::tempdir().unwrap();
    let mut model = prompt_expander_model_catalog()
        .into_iter()
        .find(|spec| spec.name == "qwen-image-2")
        .unwrap();
    let mut item = PromptExpanderItem {
        id: "test_edit_01".to_owned(),
        track: EvalTrack::ImageEdit,
        category: "image_edit".to_owned(),
        draft_prompt: "give <edit:ref1> a blue wool beanie".to_owned(),
        intent_plain: "Original intent statement".to_owned(),
        reference: Some(ReferenceAsset {
            path: Some("ref.png".to_owned()),
            url: None,
            sha256: None,
            width: None,
            height: None,
        }),
        extra_references: Vec::new(),
        aspect_ratio: Some("1:1".to_owned()),
        duration_s: None,
        expect_audio: false,
        seed: 4201,
        is_human: true,
        expect_scene_change: false,
        expected_text: Vec::new(),
        expected_checks: vec!["beanie present".to_owned()],
        dialect_tags: Vec::new(),
        dpg_questions: Vec::new(),
        geneval_constraints: Vec::new(),
        absence_checks: Vec::new(),
        forbid_unsolicited_text: false,
    };
    std::fs::write(dir.path().join("ref.png"), b"ref-bytes-v1").unwrap();

    let media = dir.path().join("out.png");
    let meta = dir.path().join("out.meta.json");
    write_image_rgb(&media, &gradient_image(64, 64, 5).data, 64, 64).unwrap();

    let render_cfg = PromptExpanderConfig {
        datasets_dir: dir.path().to_owned(),
        git_sha: "aaaa1111".to_owned(),
        machine: Some("pod-a".to_owned()),
        cozy_bin: "/opt/pod-a/cozy".to_owned(),
        lane: Some("bf16".to_owned()),
        score_only: false,
        ..Default::default()
    };
    let rendered_key = arm_key(
        &model,
        &item,
        PromptExpanderArm::UniversalQwen4,
        item.seed,
        &render_cfg,
        Some("rewriter=qwen4-v1|calcifer=http://127.0.0.1:4100/projects/p1"),
    )
    .unwrap();
    let record = ArmOutcome {
        arm: PromptExpanderArm::UniversalQwen4,
        status: ArmRunStatus::Ok,
        prompt_sent: "rewritten prompt preserved".to_owned(),
        negative_prompt_sent: None,
        expanded_prompt: Some("rewritten prompt preserved".to_owned()),
        expander_label: Some("calcifer:qwen-image-2-edit".to_owned()),
        rewrite_latency_ms: Some(120),
        render_elapsed_s: Some(4.5),
        output_image: Some(media.to_string_lossy().into_owned()),
        output_video: None,
        output_size: Some([64, 64]),
        contracts: None,
        signal: None,
        copy_paste: None,
        video: None,
        vlm: None,
        vlm_components: BTreeMap::new(),
        ocr: None,
        geneval: None,
        dpg: None,
        absence: None,
        dinov2_i: None,
        error: String::new(),
    };
    crate::render_cache::save(&meta, &media, &rendered_key, &record, true).unwrap();

    // Mutate judge-only fields, display-only ModelSpec fields, git_sha, machine, cozy_bin, and Arm 3 rewriter.
    model.notes = "updated operational note".to_owned();
    model.primary = !model.primary;
    item.intent_plain = "updated plain intent for judge".to_owned();
    item.expected_checks.push("new rubric check".to_owned());
    item.dpg_questions.push(DpgQuestion {
        id: "q_new".to_owned(),
        question: "Is the hat blue?".to_owned(),
        parent_ids: Vec::new(),
        expected: None,
    });
    item.geneval_constraints.push(GenEvalConstraint::Colors {
        object: "hat".to_owned(),
        color: "blue".to_owned(),
    });
    item.absence_checks.push("no watermark".to_owned());
    item.expected_text.push("HELLO".to_owned());
    item.forbid_unsolicited_text = !item.forbid_unsolicited_text;
    item.is_human = !item.is_human;
    item.expect_scene_change = !item.expect_scene_change;

    let score_cfg = PromptExpanderConfig {
        datasets_dir: dir.path().to_owned(),
        git_sha: "bbbb2222".to_owned(),
        machine: Some("pod-b".to_owned()),
        cozy_bin: "/usr/local/bin/cozy".to_owned(),
        lane: Some("bf16".to_owned()),
        score_only: true,
        ..Default::default()
    };
    let score_key = arm_key(
        &model,
        &item,
        PromptExpanderArm::UniversalQwen4,
        item.seed,
        &score_cfg,
        None,
    )
    .unwrap();
    assert_eq!(rendered_key.input_key, score_key.input_key);
    assert_ne!(rendered_key.runtime_key, score_key.runtime_key);

    // `--score-only` must succeed and preserve the original cached metadata!
    let hit = cached_arm(&media, &meta, &score_key, false, &score_cfg)
        .unwrap()
        .expect("score-only hit expected");
    assert_eq!(hit.prompt_sent, "rewritten prompt preserved");
    assert_eq!(hit.expander_label.as_deref(), Some("calcifer:qwen-image-2-edit"));

    // Live resume mode (`score_only = false`) must invalidate when machine OR Arm 3 rewriter identity changes!
    let live_other_machine = PromptExpanderConfig {
        machine: Some("pod-other".to_owned()),
        ..render_cfg.clone()
    };
    let key_other_machine = arm_key(
        &model,
        &item,
        PromptExpanderArm::UniversalQwen4,
        item.seed,
        &live_other_machine,
        Some("rewriter=qwen4-v1|calcifer=http://127.0.0.1:4100/projects/p1"),
    )
    .unwrap();
    assert!(
        cached_arm(&media, &meta, &key_other_machine, false, &live_other_machine)
            .unwrap()
            .is_none()
    );

    let key_other_rewriter = arm_key(
        &model,
        &item,
        PromptExpanderArm::UniversalQwen4,
        item.seed,
        &render_cfg,
        Some("rewriter=qwen4-v2|calcifer=http://127.0.0.1:4100/projects/p1"),
    )
    .unwrap();
    assert!(
        cached_arm(&media, &meta, &key_other_rewriter, false, &render_cfg)
            .unwrap()
            .is_none()
    );

    // `--score-only` must still reject prompt, seed, lane, or output byte changes!
    let mut prompt_changed = item.clone();
    prompt_changed.draft_prompt.push_str(" extra");
    let bad_prompt_key = arm_key(
        &model,
        &prompt_changed,
        PromptExpanderArm::UniversalQwen4,
        item.seed,
        &score_cfg,
        None,
    )
    .unwrap();
    assert!(cached_arm(&media, &meta, &bad_prompt_key, false, &score_cfg).is_err());

    let bad_seed_key = arm_key(
        &model,
        &item,
        PromptExpanderArm::UniversalQwen4,
        item.seed + 1,
        &score_cfg,
        None,
    )
    .unwrap();
    assert!(cached_arm(&media, &meta, &bad_seed_key, false, &score_cfg).is_err());

    let bad_lane_cfg = PromptExpanderConfig {
        lane: Some("fp8".to_owned()),
        ..score_cfg.clone()
    };
    let bad_lane_key = arm_key(
        &model,
        &item,
        PromptExpanderArm::UniversalQwen4,
        item.seed,
        &bad_lane_cfg,
        None,
    )
    .unwrap();
    assert!(cached_arm(&media, &meta, &bad_lane_key, false, &bad_lane_cfg).is_err());

    // Tamper output bytes -> `--score-only` and `verify_cached_output_digest` must reject!
    write_image_rgb(&media, &gradient_image(64, 64, 99).data, 64, 64).unwrap();
    assert!(cached_arm(&media, &meta, &score_key, false, &score_cfg).is_err());
    assert!(crate::runner::verify_cached_output_digest(&meta, &media).is_err());
}
