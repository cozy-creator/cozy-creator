use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use face_detailer::{DetectedFace, FaceDetector, YuNetConfig};
use face_swap::{ArcFaceConfig, ArcFaceEmbedder, ArcFaceResNet};
use serde_json::json;
use sha2::{Digest, Sha256};
use strassen::kernels::{QuantLane, SmArch};
use strassen::v1::engine::Engine;
use strassen::v1::weights::WeightLoader;
use strassen_media::{RgbImage, decode_image_file_rgb, write_image_rgb};

use crate::manifest::{
    BenchmarkSuite, ChangeKind, DpgQuestion, EvalItem, EvalLane, EvalTrack,
    default_benchmark_suite, default_model_catalog, primary_model_names, resolve_models,
    verify_file_sha256,
};
use crate::metrics::face_id::{FaceIdScorer, FaceIdStatus, NativeFaceIdScorer};
use crate::metrics::similarity::{
    ColorHistogramScorer, SubjectSimilarityScorer, compute_set_diversity, cosine_similarity_f64,
    dhash_64, perceptual_hash_similarity, rgb_histogram_similarity,
};
use crate::metrics::ssim::{
    CopyPasteConfig, compute_copy_paste_report, compute_image_signal_stats, compute_ms_ssim_luma,
    compute_psnr, compute_ssim_luma, compute_ssim_rgb, edge_preservation_diff,
};
use crate::metrics::vlm_judge::{
    VieScore, VieScoreJudge, VlmJudgeBackend, VlmRequest, build_viescore_prompt,
    parse_viescore_response, read_reply, strip_think_blocks,
};
use crate::metrics::{MetricInput, MetricRegistry};
use crate::report::{
    EvalReport, load_json_report, render_comparison_markdown, render_markdown_scorecard,
    render_trajectory_markdown, save_json_report,
};
use crate::runner::{
    CheckpointTarget, RunStatus, RunnerConfig, build_cozy_command, build_request_payload,
    ensure_isolated_project, run_command_with_timeout, run_suite, validate_target_label,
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
// 1. Manifest & Catalog Tests
// ============================================================================

#[test]
fn default_catalog_and_benchmark_suite_match_cozy_specs() {
    let catalog = default_model_catalog();
    let primaries = primary_model_names();
    assert_eq!(primaries.len(), 11, "expected 11 primary Cozy image models");
    assert!(catalog.len() >= 16, "expected 11 primary + 5 variant aliases");

    let minimax = catalog
        .iter()
        .find(|m| m.name == "minimax-h3-image")
        .expect("minimax-h3-image in catalog");
    assert_eq!(minimax.prompt_field, "instructions");
    assert_eq!(minimax.megapixels_min, Some(4.0));

    let qwen = catalog
        .iter()
        .find(|m| m.name == "qwen-image-2")
        .expect("qwen-image-2 in catalog");
    assert_eq!(
        qwen.track_overrides[&EvalTrack::ReferenceIdentity]["keep_unchanged"],
        json!(false)
    );
    assert_eq!(
        qwen.track_overrides[&EvalTrack::ImageEdit]["keep_unchanged"],
        json!(true)
    );

    let suite = default_benchmark_suite();
    suite.validate().expect("built-in suite validates cleanly");
    assert_eq!(suite.items.len(), 32);
    let counts = suite.counts_by_track();
    assert_eq!(counts[&EvalTrack::TextToImage], 12);
    assert_eq!(counts[&EvalTrack::ReferenceIdentity], 10);
    assert_eq!(counts[&EvalTrack::ImageEdit], 10);

    // Round-trip save/load and SHA-256 verification
    let dir = tempfile::tempdir().unwrap();
    let manifest_path = dir.path().join("suite.json");
    suite.save_to_path(&manifest_path).unwrap();
    let loaded = BenchmarkSuite::load_from_path(&manifest_path).unwrap();
    assert_eq!(loaded.items.len(), 32);

    let raw_bytes = std::fs::read(&manifest_path).unwrap();
    let expected_hex = hex::encode(Sha256::digest(&raw_bytes));
    verify_file_sha256(&manifest_path, &format!("sha256:{expected_hex}")).unwrap();
    assert!(verify_file_sha256(&manifest_path, "deadbeef").is_err());

    // Model selector resolution
    assert_eq!(resolve_models("all", &catalog).unwrap().len(), 11);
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
    let ref_img_path = dir.path().join("images/ref/ref_01_human_woman_desert_sword.png");
    std::fs::create_dir_all(ref_img_path.parent().unwrap()).unwrap();
    let ref_img = gradient_image(64, 64, 10);
    write_image_rgb(&ref_img_path, &ref_img.data, 64, 64).unwrap();

    let suite = default_benchmark_suite();
    let ref_item = suite
        .items
        .iter()
        .find(|i| i.id == "ref_01_human_woman_desert_sword")
        .unwrap();
    let edit_item = suite
        .items
        .iter()
        .find(|i| i.id == "edit_03_add_tophat")
        .unwrap();
    let catalog = default_model_catalog();

    // MiniMax uses `instructions` and clamps megapixels to >= 4
    let minimax = catalog.iter().find(|m| m.name == "minimax-h3-image").unwrap();
    let payload = build_request_payload(minimax, ref_item, dir.path(), 42, Some(1.0)).unwrap();
    assert!(payload.get("instructions").is_some());
    assert!(payload.get("prompt").is_none());
    assert_eq!(payload["megapixels"], json!(4.0));
    assert_eq!(payload["references"][0]["name"], json!("ref1"));

    // SDXL edit adds img2img `image` + `strength`
    let sdxl = catalog.iter().find(|m| m.name == "sdxl").unwrap();
    let edit_payload = build_request_payload(sdxl, edit_item, dir.path(), 99, None).unwrap();
    assert!(edit_payload.get("image").is_some());
    assert_eq!(edit_payload["strength"], json!(0.75));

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

    // Scene-change prompt + exact copy -> MUST flag verbatim copy!
    let cp_exact = compute_copy_paste_report(
        &ref_img,
        &same,
        EvalTrack::ReferenceIdentity,
        true,
        &cfg,
    )
    .unwrap();
    assert!(cp_exact.verbatim_copy_suspected);
    assert!(cp_exact.reason.is_some());

    // Scene-change prompt + slightly shifted brightness copy -> MUST still flag verbatim copy!
    let mut slight = ref_img.clone();
    for px in &mut slight.data {
        *px = px.saturating_add(4);
    }
    let cp_slight = compute_copy_paste_report(
        &ref_img,
        &slight,
        EvalTrack::ReferenceIdentity,
        true,
        &cfg,
    )
    .unwrap();
    assert!(cp_slight.verbatim_copy_suspected);

    // Scene-change prompt + genuinely new scene -> MUST NOT flag verbatim copy!
    let cp_distinct = compute_copy_paste_report(
        &ref_img,
        &distinct,
        EvalTrack::ReferenceIdentity,
        true,
        &cfg,
    )
    .unwrap();
    assert!(!cp_distinct.verbatim_copy_suspected);

    // Local edit prompt + unchanged image -> MUST flag ignored edit!
    let edit_unchanged =
        compute_copy_paste_report(&ref_img, &same, EvalTrack::ImageEdit, false, &cfg).unwrap();
    assert!(edit_unchanged.verbatim_copy_suspected);

    // Local edit prompt + modified top-left patch (15% pixels changed) -> MUST NOT flag!
    let mut edited = ref_img.clone();
    for y in 0..50 {
        for x in 0..50 {
            let i = (y * 128 + x) * 3;
            edited.data[i] = 240;
            edited.data[i + 1] = 240;
            edited.data[i + 2] = 20;
        }
    }
    let edit_ok =
        compute_copy_paste_report(&ref_img, &edited, EvalTrack::ImageEdit, false, &cfg).unwrap();
    assert!(!edit_ok.verbatim_copy_suspected);

    // Degenerate blank frame detection
    let blank = solid_image(64, 64, [0, 0, 0]);
    let blank_stats = compute_image_signal_stats(&blank).unwrap();
    assert!(blank_stats.is_degenerate);
    let healthy_stats = compute_image_signal_stats(&ref_img).unwrap();
    assert!(!healthy_stats.is_degenerate);

    // MetricRegistry lane enforcement: ssim_parity allowed in PairedParity, refused in QualityBenchmark!
    let reg = MetricRegistry::with_builtin_cpu_metrics();
    let suite = default_benchmark_suite();
    let item = &suite.items[12]; // ref_01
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
    let mut t2i = default_benchmark_suite().items[0].clone();
    t2i.dpg_questions.push(DpgQuestion {
        question: "Are there three small yellow boxes?".to_owned(),
        expected: Some("yes".to_owned()),
    });
    let p_t2i = build_viescore_prompt(&t2i);
    assert!(p_t2i.contains("Are there three small yellow boxes?"));
    assert!(p_t2i.contains("VIEScore rubric"));

    let ref_item = &default_benchmark_suite().items[12];
    let p_ref = build_viescore_prompt(ref_item);
    assert!(p_ref.contains("CRITICAL FAILURE RULE"));
    assert!(p_ref.contains("Image 1: The INPUT REFERENCE"));

    let edit_item = &default_benchmark_suite().items[22];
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
    assert_eq!(parsed.pq, 8.5);
    assert!((parsed.overall - (9.0_f64 * 8.5).sqrt()).abs() < 0.02);
    assert!(!parsed.copy_paste_detected);
    assert_eq!(parsed.rationale, "Exact match.");

    // 3. Clamping & copy-paste detection flag
    let clamped = parse_viescore_response(
        r#"{"SC": 12.5, "PQ": -3.0, "copy_paste_detected": true, "rationale": "Copied."}"#,
    )
    .unwrap();
    assert_eq!(clamped.sc, 10.0);
    assert_eq!(clamped.pq, 0.0);
    assert_eq!(clamped.overall, 0.0);
    assert!(clamped.copy_paste_detected);

    // 4. Invalid payload returns error; preamble with `{ref1}` before valid JSON succeeds!
    assert!(parse_viescore_response("no json here at all").is_err());
    let preamble = r#"Evaluating subject {ref1} against target prompt: {"SC": 7.5, "PQ": 8.0, "copy_paste_detected": false, "rationale": "Good subject match."}"#;
    let parsed_preamble = parse_viescore_response(preamble).unwrap();
    assert_eq!(parsed_preamble.sc, 7.5);
    assert_eq!(parsed_preamble.pq, 8.0);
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
    assert_eq!(score.pq, 9.0);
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
        assert_eq!(pr.payload.0["images"].as_array().unwrap().len(), 2);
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
    let ref_item = &default_benchmark_suite().items[12];
    let img = gradient_image(32, 32, 7);
    let score = judge.judge_item(ref_item, &img, Some(&img)).unwrap();
    server.join().unwrap();

    assert_eq!(score.sc, 8.0);
    assert_eq!(score.pq, 9.0);
    assert_eq!(score.rationale, "IPC ok");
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
        input_image: None,
        signal: None,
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
            pq,
            overall: ((sc * pq).sqrt() * 100.0).round() / 100.0,
            copy_paste_detected: copy_paste,
            rationale: "test".to_owned(),
            raw_response: String::new(),
        }),
        subject_sim: Some(0.82),
        image_text_sim: Some(0.31),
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
                quality_pq: Some(8.7),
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
                quality_pq: Some(8.7),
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
                quality_pq: Some(8.8),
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
                quality_pq: Some(8.1),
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

    let suite = default_benchmark_suite();
    let items = vec![suite.items[0].clone(), suite.items[12].clone()]; // 1 t2i + 1 ref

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
        verbatim_copy_suspected: true,
        reason: Some("bad | reason\nline2".to_owned()),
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
    use crate::{ReferenceAsset, resolve_hub_dataset_with, verify_suite_references};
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
            input_image: None,
            aspect_ratio: Some("1:1".to_owned()),
            seed: Some(42),
            is_human: true,
            expect_scene_change: true,
            diagnostic_priority: false,
            expected_checks: vec![],
            dpg_questions: vec![],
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
                if let Some((k, v)) = line.split_once(':') {
                    if k.eq_ignore_ascii_case("content-length") {
                        content_len = v.trim().parse().unwrap_or(0);
                    }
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
