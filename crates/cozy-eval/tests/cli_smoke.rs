//! Integration tests for the compiled `cozy-eval` CLI binary covering bare-filename outputs,
//! `--lora` forwarding, and multi-model `--label` refusal.

use std::process::Command;

use cozy_eval::manifest::{
    BenchmarkSuite, ChangeKind, EvalItem, EvalLane, EvalTrack, ReferenceAsset,
};
use cozy_eval::prompt_expander::{
    PROMPT_EXPANDER_SCHEMA_VERSION, PromptExpanderCorpus, PromptExpanderItem,
};
use cozy_eval::report::{EvalReport, save_json_report};
use cozy_eval::validity::{
    EvalProtocol, GateThresholds, ItemEvalScore, aggregate_report, evaluate_gate,
};

fn sample_image_suite() -> BenchmarkSuite {
    BenchmarkSuite {
        schema_version: 1,
        suite_name: "cli_smoke_image_suite".to_owned(),
        description: "Minimal inline CLI smoke test image suite".to_owned(),
        sources: vec!["test/cli-smoke".to_owned()],
        models: Vec::new(),
        items: vec![
            EvalItem {
                id: "t2i_01_smoke".to_owned(),
                track: EvalTrack::TextToImage,
                category: "counting".to_owned(),
                prompt: "A blue box with three small yellow boxes on top.".to_owned(),
                prompt_plain: "A blue box with three small yellow boxes on top.".to_owned(),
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
                expected_checks: vec!["1 blue box".to_owned()],
                dpg_questions: Vec::new(),
                vqa_questions: Vec::new(),
                expected_text: Vec::new(),
                geneval_constraints: Vec::new(),
                source_dataset: "test/cli-smoke".to_owned(),
                source_id: "t2i_1".to_owned(),
            },
            EvalItem {
                id: "ref_01_smoke".to_owned(),
                track: EvalTrack::ReferenceIdentity,
                category: "subject".to_owned(),
                prompt: "<ref1> standing on a sunny terrace.".to_owned(),
                prompt_plain: "The reference subject standing on a sunny terrace.".to_owned(),
                reference: Some(ReferenceAsset {
                    path: Some("ref_input.png".to_owned()),
                    url: None,
                    sha256: None,
                    width: None,
                    height: None,
                }),
                extra_references: Vec::new(),
                input_image: Some("ref_input.png".to_owned()),
                input_video: None,
                aspect_ratio: Some("1:1".to_owned()),
                duration_s: None,
                expect_audio: false,
                audio_prompt: None,
                seed: None,
                is_human: false,
                expect_scene_change: true,
                diagnostic_priority: false,
                expected_checks: vec!["sunny terrace".to_owned()],
                dpg_questions: Vec::new(),
                vqa_questions: Vec::new(),
                expected_text: Vec::new(),
                geneval_constraints: Vec::new(),
                source_dataset: "test/cli-smoke".to_owned(),
                source_id: "ref_1".to_owned(),
            },
        ],
    }
}

fn sample_video_suite() -> BenchmarkSuite {
    BenchmarkSuite {
        schema_version: 1,
        suite_name: "cli_smoke_video_suite".to_owned(),
        description: "Minimal inline CLI smoke test video suite".to_owned(),
        sources: vec!["test/cli-smoke".to_owned()],
        models: Vec::new(),
        items: vec![
            EvalItem {
                id: "video_t2v_01_smoke".to_owned(),
                track: EvalTrack::VideoGeneration,
                category: "video_t2v".to_owned(),
                prompt: "Water pouring smoothly from a glass pitcher onto a wooden table."
                    .to_owned(),
                prompt_plain: "Water pouring smoothly from a glass pitcher.".to_owned(),
                reference: None,
                extra_references: Vec::new(),
                input_image: None,
                input_video: None,
                aspect_ratio: Some("16:9".to_owned()),
                duration_s: Some(5),
                expect_audio: false,
                audio_prompt: None,
                seed: None,
                is_human: false,
                expect_scene_change: false,
                diagnostic_priority: false,
                expected_checks: vec!["smooth pour".to_owned()],
                dpg_questions: Vec::new(),
                vqa_questions: Vec::new(),
                expected_text: Vec::new(),
                geneval_constraints: Vec::new(),
                source_dataset: "test/cli-smoke".to_owned(),
                source_id: "vid_t2v_1".to_owned(),
            },
            EvalItem {
                id: "video_vsr_01_upscale_street".to_owned(),
                track: EvalTrack::VideoGeneration,
                category: "video_vsr".to_owned(),
                prompt: "Upscale low-res street clip.".to_owned(),
                prompt_plain: "Upscale low-res street clip.".to_owned(),
                reference: None,
                extra_references: Vec::new(),
                input_image: None,
                input_video: Some("videos/street_lr.mp4".to_owned()),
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
                source_dataset: "test/cli-smoke".to_owned(),
                source_id: "vid_vsr_1".to_owned(),
            },
        ],
    }
}

fn sample_pe_corpus() -> PromptExpanderCorpus {
    let ref_asset = |rel: &str| {
        Some(ReferenceAsset {
            path: Some(rel.to_owned()),
            url: None,
            sha256: None,
            width: None,
            height: None,
        })
    };
    PromptExpanderCorpus {
        schema_version: PROMPT_EXPANDER_SCHEMA_VERSION,
        corpus_name: "cli-smoke-pe-corpus".to_owned(),
        description: "Minimal inline CLI smoke prompt-expander fixture".to_owned(),
        items: vec![
            PromptExpanderItem {
                id: "pe_t2i_01".to_owned(),
                track: EvalTrack::TextToImage,
                category: "terse_draft".to_owned(),
                draft_prompt: "rainy neon ramen alley at night".to_owned(),
                intent_plain: "A rainy neon ramen alley at night.".to_owned(),
                reference: None,
                extra_references: Vec::new(),
                aspect_ratio: Some("1:1".to_owned()),
                duration_s: None,
                expect_audio: false,
                seed: 4201,
                is_human: false,
                expect_scene_change: false,
                expected_text: Vec::new(),
                expected_checks: vec!["rainy alley".to_owned()],
                dialect_tags: Vec::new(),
                dpg_questions: Vec::new(),
                geneval_constraints: Vec::new(),
                absence_checks: Vec::new(),
                forbid_unsolicited_text: false,
            },
            PromptExpanderItem {
                id: "pe_edit_01".to_owned(),
                track: EvalTrack::ImageEdit,
                category: "image_edit".to_owned(),
                draft_prompt: "replace background of <edit:ref1> with a sunset beach".to_owned(),
                intent_plain: "Replace background with a sunset beach.".to_owned(),
                reference: ref_asset("images/ref/sample.png"),
                extra_references: Vec::new(),
                aspect_ratio: Some("3:4".to_owned()),
                duration_s: None,
                expect_audio: false,
                seed: 4202,
                is_human: false,
                expect_scene_change: true,
                expected_text: Vec::new(),
                expected_checks: vec!["sunset beach".to_owned()],
                dialect_tags: Vec::new(),
                dpg_questions: Vec::new(),
                geneval_constraints: Vec::new(),
                absence_checks: Vec::new(),
                forbid_unsolicited_text: false,
            },
            PromptExpanderItem {
                id: "pe_ref_01".to_owned(),
                track: EvalTrack::ReferenceIdentity,
                category: "reference_identity".to_owned(),
                draft_prompt: "<ref1> reading in a sunlit cafe".to_owned(),
                intent_plain: "Reference subject reading in a sunlit cafe.".to_owned(),
                reference: ref_asset("images/ref/sample.png"),
                extra_references: Vec::new(),
                aspect_ratio: Some("3:4".to_owned()),
                duration_s: None,
                expect_audio: false,
                seed: 4203,
                is_human: true,
                expect_scene_change: true,
                expected_text: Vec::new(),
                expected_checks: vec!["sunlit cafe".to_owned()],
                dialect_tags: Vec::new(),
                dpg_questions: Vec::new(),
                geneval_constraints: Vec::new(),
                absence_checks: Vec::new(),
                forbid_unsolicited_text: false,
            },
            PromptExpanderItem {
                id: "pe_vid_01".to_owned(),
                track: EvalTrack::VideoGeneration,
                category: "video_motion_audio".to_owned(),
                draft_prompt: "steam train crossing a stone viaduct at dawn".to_owned(),
                intent_plain: "A steam train crossing a stone viaduct at dawn.".to_owned(),
                reference: None,
                extra_references: Vec::new(),
                aspect_ratio: Some("16:9".to_owned()),
                duration_s: Some(5),
                expect_audio: true,
                seed: 4204,
                is_human: false,
                expect_scene_change: false,
                expected_text: Vec::new(),
                expected_checks: vec!["steam train".to_owned()],
                dialect_tags: Vec::new(),
                dpg_questions: Vec::new(),
                geneval_constraints: Vec::new(),
                absence_checks: Vec::new(),
                forbid_unsolicited_text: false,
            },
        ],
    }
}

#[test]
fn cli_bare_filenames_lora_forwarding_and_multi_model_label_refusal() {
    let bin = env!("CARGO_BIN_EXE_cozy-eval");
    let dir = tempfile::tempdir().unwrap();

    // 0. `run` without --dataset or --manifest must fail loudly telling the user to pass --dataset
    let missing_ds = Command::new(bin)
        .current_dir(dir.path())
        .args(["run", "--models", "flux-3-klein", "--dry-run"])
        .output()
        .expect("run cozy-eval without dataset");
    assert!(!missing_ds.status.success());
    let missing_stderr = String::from_utf8_lossy(&missing_ds.stderr);
    assert!(
        missing_stderr.contains("--dataset") && missing_stderr.contains("--manifest"),
        "expected dataset requirement error, got: {missing_stderr}"
    );

    let manifest_path = dir.path().join("image_suite.json");
    sample_image_suite().save_to_path(&manifest_path).unwrap();

    // 1. Multi-model + --label must fail cleanly rather than colliding outputs
    let bad_label = Command::new(bin)
        .current_dir(dir.path())
        .args([
            "run",
            "--manifest",
            manifest_path.to_str().unwrap(),
            "--models",
            "qwen-image-2,fibo-2",
            "--tracks",
            "t2i",
            "--label",
            "shared_label",
            "--dry-run",
        ])
        .output()
        .expect("run cozy-eval");
    assert!(!bad_label.status.success());
    let stderr = String::from_utf8_lossy(&bad_label.stderr);
    assert!(stderr.contains("--label"), "expected --label refusal, got: {stderr}");

    // 2. Single model + --label + --lora forwards `--lora` in dry-run argv
    let ok_lora = Command::new(bin)
        .current_dir(dir.path())
        .args([
            "run",
            "--manifest",
            manifest_path.to_str().unwrap(),
            "--models",
            "flux-3-klein",
            "--tracks",
            "t2i",
            "--items",
            "t2i_01_smoke",
            "--label",
            "step_500",
            "--lora",
            "org/char-lora@step500:0.8",
            "--dry-run",
        ])
        .output()
        .expect("run cozy-eval with --lora");
    assert!(
        ok_lora.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&ok_lora.stderr)
    );
    let stdout = String::from_utf8_lossy(&ok_lora.stdout);
    assert!(
        stdout.contains("--lora org/char-lora@step500:0.8"),
        "expected --lora in dry-run output, got:\n{stdout}"
    );

    // 3. Bare filenames for `compare --out-md diff.md --out-json diff.json` succeed (no create_dir_all(""))
    let proto = EvalProtocol::new(
        "suite_v1",
        EvalLane::QualityBenchmark,
        vec![ChangeKind::NewWeights],
        42,
    );
    let row = ItemEvalScore {
        model: "flux-3-klein".to_owned(),
        track: EvalTrack::TextToImage,
        item_id: "t2i_01".to_owned(),
        category: "counting".to_owned(),
        is_human: false,
        expect_scene_change: false,
        status: "ok".to_owned(),
        elapsed_s: Some(1.5),
        output_image: None,
        output_video: None,
        input_image: None,
        signal: None,
        video: None,
        copy_paste: None,
        paired_parity: None,
        face_id: None,
        vlm: None,
        vlm_error: None,
        protocol_errors: Default::default(),
        subject_sim: None,
        image_text_sim: None,
        clip_i_sim: None,
        dinov2_i: None,
        dinov2_subject_consistency: None,
        dpg: None,
        ocr: None,
        geneval: None,
        extra_metrics: Default::default(),
        failure_flags: Vec::new(),
    };
    let models = vec!["flux-3-klein".to_owned()];
    let agg = aggregate_report(std::slice::from_ref(&row), &models, &Default::default());
    let gate = evaluate_gate(&proto, &agg, &GateThresholds::default(), None).unwrap();
    let report = EvalReport::build(
        proto,
        models,
        vec![EvalTrack::TextToImage],
        agg,
        gate,
        vec![row],
    )
    .unwrap();
    save_json_report(&report, &dir.path().join("base.json")).unwrap();
    save_json_report(&report, &dir.path().join("cand.json")).unwrap();

    let cmp = Command::new(bin)
        .current_dir(dir.path())
        .args([
            "compare",
            "--baseline",
            "base.json",
            "--candidate",
            "cand.json",
            "--out-md",
            "diff.md",
            "--out-json",
            "diff.json",
        ])
        .output()
        .expect("run cozy-eval compare");
    assert!(
        cmp.status.success(),
        "bare-filename compare failed: {}",
        String::from_utf8_lossy(&cmp.stderr)
    );
    assert!(dir.path().join("diff.md").is_file());
    assert!(dir.path().join("diff.json").is_file());
}

#[test]
fn cli_list_models_null_control_and_video_dry_run_smoke() {
    let bin = env!("CARGO_BIN_EXE_cozy-eval");
    let dir = tempfile::tempdir().unwrap();

    // 1. `list-models` shows both image (including hidream-o1) and video models
    let list = Command::new(bin)
        .current_dir(dir.path())
        .args(["list-models"])
        .output()
        .expect("run cozy-eval list-models");
    assert!(
        list.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&list.stderr)
    );
    let list_out = String::from_utf8_lossy(&list.stdout);
    for expected in [
        "qwen-image-2",
        "hidream-o1",
        "minimax-h3",
        "ltx-2.5",
        "kandinsky-6",
        "hy-nomas",
        "orbit",
        "relayvsr",
    ] {
        assert!(
            list_out.contains(expected),
            "expected `{expected}` in `list-models` output:\n{list_out}"
        );
    }
    assert!(
        !list_out.contains("hunyuan-image-3"),
        "80 GB non-default hunyuan-image-3 should only appear with --all"
    );

    // `list-models --all` includes hunyuan-image-3
    let list_all = Command::new(bin)
        .current_dir(dir.path())
        .args(["list-models", "--all"])
        .output()
        .expect("run cozy-eval list-models --all");
    assert!(list_all.status.success());
    let list_all_out = String::from_utf8_lossy(&list_all.stdout);
    assert!(
        list_all_out.contains("hunyuan-image-3"),
        "expected `hunyuan-image-3` in `list-models --all`:\n{list_all_out}"
    );

    // 2. `--dry-run` on video models (`ltx-2.5`, `relayvsr`) using local --manifest
    let video_manifest = dir.path().join("video_suite.json");
    sample_video_suite().save_to_path(&video_manifest).unwrap();

    let video_dry = Command::new(bin)
        .current_dir(dir.path())
        .args([
            "run",
            "--manifest",
            video_manifest.to_str().unwrap(),
            "--models",
            "ltx-2.5",
            "--dry-run",
        ])
        .output()
        .expect("run cozy-eval video dry-run");
    assert!(
        video_dry.status.success(),
        "video dry-run failed: {}",
        String::from_utf8_lossy(&video_dry.stderr)
    );
    let dry_out = String::from_utf8_lossy(&video_dry.stdout);
    assert!(
        dry_out.contains("ltx-2.5/generate"),
        "expected `ltx-2.5/generate` in dry-run output:\n{dry_out}"
    );
    assert!(
        dry_out.contains("Dry-run verified 1 jobs"),
        "expected 1 compatible T2V job for ltx-2.5 (skipping VSR):\n{dry_out}"
    );

    let vsr_dry = Command::new(bin)
        .current_dir(dir.path())
        .args([
            "run",
            "--manifest",
            video_manifest.to_str().unwrap(),
            "--tracks",
            "video",
            "--models",
            "relayvsr",
            "--dry-run",
        ])
        .output()
        .expect("run cozy-eval relayvsr dry-run");
    assert!(
        vsr_dry.status.success(),
        "relayvsr dry-run failed: {}",
        String::from_utf8_lossy(&vsr_dry.stderr)
    );
    let vsr_out = String::from_utf8_lossy(&vsr_dry.stdout);
    assert!(
        vsr_out.contains("relayvsr/upscale"),
        "expected `relayvsr/upscale` in dry-run output:\n{vsr_out}"
    );

    // 3. `null-control` CLI subcommand outputting JSON + Markdown summary
    let proto_a = EvalProtocol::new(
        "suite_v1",
        EvalLane::QualityBenchmark,
        vec![ChangeKind::NewWeights],
        42,
    );
    let mut proto_b = proto_a.clone();
    proto_b.seed = 43;

    let make_row = |vlm_o: f64| ItemEvalScore {
        model: "ltx-2.5".to_owned(),
        track: EvalTrack::VideoGeneration,
        item_id: "video_t2v_01".to_owned(),
        category: "video_t2v".to_owned(),
        is_human: false,
        expect_scene_change: false,
        status: "ok".to_owned(),
        elapsed_s: Some(12.0),
        output_image: None,
        output_video: Some("clip.mp4".to_owned()),
        input_image: None,
        signal: None,
        video: None,
        copy_paste: None,
        paired_parity: None,
        face_id: None,
        vlm: Some(cozy_eval::VieScore {
            sc: vlm_o,
            pq: None,
            overall: vlm_o,
            copy_paste_detected: false,
            rationale: "ok".to_owned(),
            raw_response: String::new(),
        }),
        vlm_error: None,
        protocol_errors: Default::default(),
        subject_sim: None,
        image_text_sim: None,
        clip_i_sim: None,
        dinov2_i: None,
        dinov2_subject_consistency: None,
        dpg: None,
        ocr: None,
        geneval: None,
        extra_metrics: Default::default(),
        failure_flags: Vec::new(),
    };
    let models = vec!["ltx-2.5".to_owned()];
    let row_a = make_row(8.2);
    let row_b = make_row(8.0);
    let agg_a = aggregate_report(std::slice::from_ref(&row_a), &models, &Default::default());
    let agg_b = aggregate_report(std::slice::from_ref(&row_b), &models, &Default::default());
    let gate_a = evaluate_gate(&proto_a, &agg_a, &GateThresholds::default(), None).unwrap();
    let gate_b = evaluate_gate(&proto_b, &agg_b, &GateThresholds::default(), None).unwrap();
    let rep_a = EvalReport::build(
        proto_a,
        models.clone(),
        vec![EvalTrack::VideoGeneration],
        agg_a,
        gate_a,
        vec![row_a],
    )
    .unwrap();
    let rep_b = EvalReport::build(
        proto_b,
        models,
        vec![EvalTrack::VideoGeneration],
        agg_b,
        gate_b,
        vec![row_b],
    )
    .unwrap();
    save_json_report(&rep_a, &dir.path().join("seed42.json")).unwrap();
    save_json_report(&rep_b, &dir.path().join("seed43.json")).unwrap();

    let nc = Command::new(bin)
        .current_dir(dir.path())
        .args([
            "null-control",
            "--arm-a",
            "seed42.json",
            "--arm-b",
            "seed43.json",
            "--max-vlm-noise",
            "0.5",
            "--out-md",
            "nc.md",
            "--out-json",
            "nc.json",
        ])
        .output()
        .expect("run cozy-eval null-control");
    assert!(
        nc.status.success(),
        "null-control failed: {}",
        String::from_utf8_lossy(&nc.stderr)
    );
    let nc_stdout = String::from_utf8_lossy(&nc.stdout);
    assert!(
        nc_stdout.contains("TRANSFERABLE"),
        "expected TRANSFERABLE in null-control stdout:\n{nc_stdout}"
    );
    assert!(dir.path().join("nc.md").is_file());
    assert!(dir.path().join("nc.json").is_file());
    let nc_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.path().join("nc.json")).unwrap())
            .unwrap();
    assert_eq!(nc_json["sample_count"], 1);
    assert!((nc_json["vlm_overall_delta_max"].as_f64().unwrap() - 0.2).abs() < 1e-4);

    // 4. `score` rejects path-traversal model label
    let bad_score = Command::new(bin)
        .current_dir(dir.path())
        .args([
            "score",
            "--manifest",
            video_manifest.to_str().unwrap(),
            "--models",
            "../escape",
            "--results-dir",
            "results",
            "--out-dir",
            "out_bad",
            "--no-sheets",
        ])
        .output()
        .expect("run cozy-eval score bad model");
    assert!(!bad_score.status.success());

    // 5. `score` respects `ModelSpec::supports_item`: relayvsr with only its VSR clip skips the
    //    non-VSR video item instead of marking it missing/Fail.
    let vsr_mp4 = dir
        .path()
        .join("results_vsr/relayvsr/video/video_vsr_01_upscale_street.mp4");
    std::fs::create_dir_all(vsr_mp4.parent().unwrap()).unwrap();
    let synth = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-nostdin",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x90:rate=10:duration=1",
            "-c:v",
            "mpeg4",
        ])
        .arg(&vsr_mp4)
        .output();
    if synth.is_ok_and(|o| o.status.success()) {
        let score_vsr = Command::new(bin)
            .current_dir(dir.path())
            .args([
                "score",
                "--manifest",
                video_manifest.to_str().unwrap(),
                "--models",
                "relayvsr",
                "--results-dir",
                "results_vsr",
                "--out-dir",
                "out_vsr",
            ])
            .output()
            .expect("run cozy-eval score relayvsr");
        assert!(
            score_vsr.status.success(),
            "score relayvsr failed: {}",
            String::from_utf8_lossy(&score_vsr.stderr)
        );
        let vsr_report: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(dir.path().join("out_vsr/scores.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            vsr_report["items"].as_array().unwrap().len(),
            1,
            "relayvsr should score only its 1 supported VSR item, skipping unsupported items"
        );
        assert_eq!(vsr_report["gate"]["verdict"], "PASS");
    }
}

#[test]
fn cli_retired_vlm_socket_and_dishonest_rubric_presets_fail_loudly() {
    let bin = env!("CARGO_BIN_EXE_cozy-eval");
    let dir = tempfile::tempdir().unwrap();

    for (flag, val) in [
        ("--vlm-socket", "/tmp/cozy-llama.sock"),
        ("--vlm-snapshot", "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"),
        ("--vlm-store", "/var/lib/tensorfs"),
        ("--vlm-component", "model"),
        ("--vlm-devices", "cpu"),
    ] {
        let out = Command::new(bin)
            .current_dir(dir.path())
            .args(["score", flag, val, "--no-sheets"])
            .output()
            .expect("run cozy-eval score with retired IPC flag");
        assert!(!out.status.success(), "{flag} must fail loudly");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("retired") && stderr.contains(flag),
            "expected retired refusal for {flag}, got: {stderr}"
        );
    }

    for dishonest in ["unified-reward", "hpsv3"] {
        let out = Command::new(bin)
            .current_dir(dir.path())
            .args(["score", "--vlm-preset", dishonest, "--no-sheets"])
            .output()
            .expect("run cozy-eval score with retired dishonest preset");
        assert!(!out.status.success(), "--vlm-preset {dishonest} must fail loudly");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("renamed"),
            "expected rename notice for {dishonest}, got: {stderr}"
        );
    }
}

#[test]
fn cli_ev020_compare_indeterminate_paired_parity_and_uninspectable_video_fail_closed() {
    use cozy_eval::{
        EvalLane, EvalProtocol, EvalReport, EvalTrack, GateThresholds, ItemEvalScore, Verdict,
        VieScore, aggregate_report, evaluate_gate, save_json_report,
    };

    let bin = env!("CARGO_BIN_EXE_cozy-eval");
    let dir = tempfile::tempdir().unwrap();

    // 1. `compare --fail-on-regression` MUST exit non-zero on INDETERMINATE (no overlapping models,
    //    dropped models, vanished metrics).
    let make_report = |models: &[&str], with_vlm: bool| {
        let proto = EvalProtocol::new("ev020_suite", EvalLane::QualityBenchmark, vec![], 42);
        let rows: Vec<ItemEvalScore> = models
            .iter()
            .map(|&m| ItemEvalScore {
                model: m.to_owned(),
                track: EvalTrack::TextToImage,
                item_id: "item_01".to_owned(),
                category: "cat".to_owned(),
                is_human: false,
                expect_scene_change: false,
                status: "ok".to_owned(),
                elapsed_s: Some(1.0),
                output_image: None,
                output_video: None,
                input_image: None,
                signal: None,
                video: None,
                copy_paste: None,
                paired_parity: None,
                face_id: None,
                vlm: with_vlm.then(|| VieScore {
                    sc: 8.5,
                    pq: None,
                    overall: 8.5,
                    copy_paste_detected: false,
                    rationale: "ok".to_owned(),
                    raw_response: String::new(),
                }),
                vlm_error: None,
                protocol_errors: std::collections::BTreeMap::new(),
                subject_sim: None,
                image_text_sim: None,
                clip_i_sim: None,
                dinov2_i: None,
                dinov2_subject_consistency: None,
                dpg: None,
                ocr: None,
                geneval: None,
                extra_metrics: std::collections::BTreeMap::new(),
                failure_flags: Vec::new(),
            })
            .collect();
        let model_names: Vec<String> = models.iter().map(|s| (*s).to_owned()).collect();
        let agg = aggregate_report(&rows, &model_names, &std::collections::BTreeMap::new());
        let gate = evaluate_gate(&proto, &agg, &GateThresholds::default(), None).unwrap();
        EvalReport::build(proto, model_names, vec![EvalTrack::TextToImage], agg, gate, rows).unwrap()
    };

    let base_two = dir.path().join("base_two.json");
    let cand_one = dir.path().join("cand_one.json");
    let cand_disjoint = dir.path().join("cand_disjoint.json");
    let cand_vanished = dir.path().join("cand_vanished.json");
    save_json_report(&make_report(&["sdxl", "flux-2"], true), &base_two).unwrap();
    save_json_report(&make_report(&["sdxl"], true), &cand_one).unwrap();
    save_json_report(&make_report(&["other-model"], true), &cand_disjoint).unwrap();
    save_json_report(&make_report(&["sdxl", "flux-2"], false), &cand_vanished).unwrap();

    for (label, cand_path) in [
        ("dropped-model", &cand_one),
        ("no-overlap", &cand_disjoint),
        ("vanished-metric", &cand_vanished),
    ] {
        let out = Command::new(bin)
            .current_dir(dir.path())
            .args([
                "compare",
                "--baseline",
                base_two.to_str().unwrap(),
                "--candidate",
                cand_path.to_str().unwrap(),
                "--fail-on-regression",
            ])
            .output()
            .expect("run cozy-eval compare");
        assert!(
            !out.status.success(),
            "compare --fail-on-regression MUST exit non-zero for {label}; stdout: {}",
            String::from_utf8_lossy(&out.stdout)
        );
    }

    // 2. `score --eval-lane paired-parity` requires `--baseline-results-dir` and compares candidate
    //    output against baseline output (NOT input reference!).
    let mut suite = sample_image_suite();
    // Pick a reference-bearing item so we prove paired-parity compares
    // candidate output against baseline output, not the input reference.
    suite.items.retain(|it| it.reference_path().is_some());
    suite.items.truncate(1);
    let edit_item = &suite.items[0];
    let track_dir = edit_item.track.as_str();
    let manifest_path = dir.path().join("parity_suite.json");
    std::fs::write(&manifest_path, serde_json::to_string_pretty(&suite).unwrap()).unwrap();
    if let Some(rel_ref) = edit_item.reference_path() {
        let ref_full = dir.path().join(rel_ref);
        std::fs::create_dir_all(ref_full.parent().unwrap()).unwrap();
        // Make input reference totally different (dark blue) from baseline/candidate outputs (bright orange)
        let mut ref_rgb = vec![0u8; 32 * 32 * 3];
        for px in ref_rgb.chunks_exact_mut(3) {
            px[0] = 10;
            px[1] = 20;
            px[2] = 220;
        }
        let ref_png = strassen_media::encode_png_rgb(&ref_rgb, 32, 32).unwrap();
        std::fs::write(&ref_full, ref_png).unwrap();
    }

    let mut out_rgb = vec![0u8; 32 * 32 * 3];
    for (idx, px) in out_rgb.chunks_exact_mut(3).enumerate() {
        let v = ((idx * 7) % 200) as u8;
        px[0] = 220;
        px[1] = v;
        px[2] = 40;
    }
    let out_png = strassen_media::encode_png_rgb(&out_rgb, 32, 32).unwrap();
    let cand_img = dir.path().join(format!("cand_res/sdxl/{track_dir}/{}.png", edit_item.id));
    let base_img = dir.path().join(format!("base_res/sdxl/{track_dir}/{}.png", edit_item.id));
    std::fs::create_dir_all(cand_img.parent().unwrap()).unwrap();
    std::fs::create_dir_all(base_img.parent().unwrap()).unwrap();
    std::fs::write(&cand_img, &out_png).unwrap();
    std::fs::write(&base_img, &out_png).unwrap();

    // Missing --baseline-results-dir must fail closed.
    let no_base = Command::new(bin)
        .current_dir(dir.path())
        .args([
            "score",
            "--manifest",
            manifest_path.to_str().unwrap(),
            "--eval-lane",
            "paired-parity",
            "--results-dir",
            "cand_res",
            "--out-dir",
            "parity_no_base",
            "--no-sheets",
        ])
        .output()
        .expect("run paired-parity without baseline dir");
    assert!(!no_base.status.success());

    // With matching baseline output (even though input ref is completely different), paired-parity PASSES!
    let ok_parity = Command::new(bin)
        .current_dir(dir.path())
        .args([
            "score",
            "--manifest",
            manifest_path.to_str().unwrap(),
            "--eval-lane",
            "paired-parity",
            "--results-dir",
            "cand_res",
            "--baseline-results-dir",
            "base_res",
            "--out-dir",
            "parity_ok",
            "--no-sheets",
        ])
        .output()
        .expect("run paired-parity with baseline dir");
    assert!(
        ok_parity.status.success(),
        "paired-parity failed: {}",
        String::from_utf8_lossy(&ok_parity.stderr)
    );
    let parity_rep: EvalReport = serde_json::from_str(
        &std::fs::read_to_string(dir.path().join("parity_ok/scores.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(parity_rep.gate.verdict, Verdict::Pass);
    assert!(parity_rep.items[0].paired_parity.as_ref().unwrap().psnr_db > 40.0);

    // 3. Uninspectable video (empty PATH -> no ffmpeg/ffprobe) MUST fail closed, never pass!
    let mut vid_suite = sample_video_suite();
    vid_suite.items.truncate(1);
    let vid_id = vid_suite.items[0].id.clone();
    let vid_manifest = dir.path().join("vid_suite.json");
    std::fs::write(&vid_manifest, serde_json::to_string_pretty(&vid_suite).unwrap()).unwrap();
    let vid_path = dir.path().join(format!("vid_res/minimax-h3/video/{vid_id}.mp4"));
    std::fs::create_dir_all(vid_path.parent().unwrap()).unwrap();
    // Valid ftyp header (>= 128 bytes) so `is_valid_video_file` returns true, then ffmpeg/ffprobe missing on PATH.
    let mut fake_mp4 = vec![0u8; 256];
    fake_mp4[3] = 24;
    fake_mp4[4..8].copy_from_slice(b"ftyp");
    fake_mp4[8..12].copy_from_slice(b"isom");
    std::fs::write(&vid_path, fake_mp4).unwrap();

    let empty_bin = dir.path().join("empty_path");
    std::fs::create_dir_all(&empty_bin).unwrap();
    let vid_out = Command::new(bin)
        .current_dir(dir.path())
        .env("PATH", &empty_bin)
        .args([
            "score",
            "--manifest",
            vid_manifest.to_str().unwrap(),
            "--tracks",
            "video",
            "--results-dir",
            "vid_res",
            "--out-dir",
            "vid_out",
            "--no-sheets",
        ])
        .output()
        .expect("run video score without ffmpeg");
    assert!(vid_out.status.success());
    let vid_rep: EvalReport = serde_json::from_str(
        &std::fs::read_to_string(dir.path().join("vid_out/scores.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(vid_rep.items[0].status, "video_uninspectable");
    assert_eq!(vid_rep.gate.verdict, Verdict::Fail);
}

#[test]
fn cli_v2_arena_and_score_help_flags_and_path_traversal_rejection() {
    let bin = env!("CARGO_BIN_EXE_cozy-eval");
    let dir = tempfile::tempdir().unwrap();

    // 1. `cozy-eval arena --help` advertises v2 arena flags and default qwen3.6/ask
    let arena_help = Command::new(bin)
        .current_dir(dir.path())
        .args(["arena", "--help"])
        .output()
        .expect("run cozy-eval arena --help");
    assert!(
        arena_help.status.success(),
        "arena --help failed: {}",
        String::from_utf8_lossy(&arena_help.stderr)
    );
    let arena_out = String::from_utf8_lossy(&arena_help.stdout);
    for flag in [
        "--models",
        "--results-dir",
        "--out-dir",
        "--vlm-preset",
        "--vlm-target",
        "--no-swap",
        "--strips",
        "qwen3.6/ask",
    ] {
        assert!(
            arena_out.contains(flag),
            "expected `{flag}` in `cozy-eval arena --help`:\n{arena_out}"
        );
    }

    // 2. `cozy-eval score --help` advertises --protocol, --vlm-preset, --dinov2-weights, qwen3.6/ask
    //    and hides retired --pickscore-model / --pickscore-tokenizer flags
    let score_help = Command::new(bin)
        .current_dir(dir.path())
        .args(["score", "--help"])
        .output()
        .expect("run cozy-eval score --help");
    assert!(
        score_help.status.success(),
        "score --help failed: {}",
        String::from_utf8_lossy(&score_help.stderr)
    );
    let score_out = String::from_utf8_lossy(&score_help.stdout);
    for flag in [
        "--protocol",
        "--vlm-preset",
        "--dinov2-weights",
        "qwen3.6/ask",
    ] {
        assert!(
            score_out.contains(flag),
            "expected `{flag}` in `cozy-eval score --help`:\n{score_out}"
        );
    }
    for retired in [
        "--pickscore-model",
        "--pickscore-tokenizer",
        "--clip-text-model",
    ] {
        assert!(
            !score_out.contains(retired),
            "retired flag `{retired}` should be hidden from `cozy-eval score --help`:\n{score_out}"
        );
    }

    // 3. `cozy-eval arena` rejects path traversal in `--models`
    let bad_arena = Command::new(bin)
        .current_dir(dir.path())
        .args([
            "arena",
            "--models",
            "../escape,good_model",
            "--vlm-url",
            "http://127.0.0.1:9/v1",
        ])
        .output()
        .expect("run cozy-eval arena bad model");
    assert!(!bad_arena.status.success());
}

fn write_tiny_dinov2_safetensors_for_cli(path: &std::path::Path) {
    use serde_json::json;

    let h = 16usize;
    let inter = 32usize;
    let p = 4usize;
    let n_pos = 1 + 4 * 4;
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
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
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

    add(&mut tensors, "embeddings.cls_token".into(), vec![1, 1, h], 1, 0.2);
    add(
        &mut tensors,
        "embeddings.patch_embeddings.projection.weight".into(),
        vec![h, 3, p, p],
        2,
        0.5,
    );
    add_const(
        &mut tensors,
        "embeddings.patch_embeddings.projection.bias".into(),
        vec![h],
        0.0,
    );
    add(
        &mut tensors,
        "embeddings.position_embeddings".into(),
        vec![1, n_pos, h],
        3,
        0.2,
    );
    for l in 0..2usize {
        let lp = format!("encoder.layer.{l}");
        add_const(&mut tensors, format!("{lp}.norm1.weight"), vec![h], 1.0);
        add_const(&mut tensors, format!("{lp}.norm1.bias"), vec![h], 0.0);
        for (qkv, sd) in [("query", 10), ("key", 11), ("value", 12)] {
            add(
                &mut tensors,
                format!("{lp}.attention.attention.{qkv}.weight"),
                vec![h, h],
                (l as u64 + 1) * 100 + sd,
                0.5,
            );
            add_const(
                &mut tensors,
                format!("{lp}.attention.attention.{qkv}.bias"),
                vec![h],
                0.0,
            );
        }
        add(
            &mut tensors,
            format!("{lp}.attention.output.dense.weight"),
            vec![h, h],
            (l as u64 + 1) * 100 + 13,
            0.5,
        );
        add_const(
            &mut tensors,
            format!("{lp}.attention.output.dense.bias"),
            vec![h],
            0.0,
        );
        add_const(&mut tensors, format!("{lp}.layer_scale1.lambda1"), vec![h], 0.25);
        add_const(&mut tensors, format!("{lp}.norm2.weight"), vec![h], 1.0);
        add_const(&mut tensors, format!("{lp}.norm2.bias"), vec![h], 0.0);
        add(
            &mut tensors,
            format!("{lp}.mlp.fc1.weight"),
            vec![inter, h],
            (l as u64 + 1) * 100 + 20,
            0.4,
        );
        add_const(&mut tensors, format!("{lp}.mlp.fc1.bias"), vec![inter], 0.0);
        add(
            &mut tensors,
            format!("{lp}.mlp.fc2.weight"),
            vec![h, inter],
            (l as u64 + 1) * 100 + 21,
            0.4,
        );
        add_const(&mut tensors, format!("{lp}.mlp.fc2.bias"), vec![h], 0.0);
        add_const(&mut tensors, format!("{lp}.layer_scale2.lambda1"), vec![h], 0.25);
    }
    add_const(&mut tensors, "layernorm.weight".into(), vec![h], 1.0);
    add_const(&mut tensors, "layernorm.bias".into(), vec![h], 0.0);

    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, shape, vals) in &tensors {
        let start = payload.len();
        for &v in vals {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let end = payload.len();
        header.insert(
            name.clone(),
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

#[test]
fn cli_distribution_fid_and_score_dinov2_weights_roundtrip() {
    let bin = env!("CARGO_BIN_EXE_cozy-eval");
    let dir = tempfile::tempdir().unwrap();

    // 1. `cozy-eval distribution --help`, alias `fid --help`, and `score --help`
    for sub in ["distribution", "fid"] {
        let help = Command::new(bin)
            .current_dir(dir.path())
            .args([sub, "--help"])
            .output()
            .expect("run distribution/fid --help");
        assert!(
            help.status.success(),
            "`{sub} --help` failed: {}",
            String::from_utf8_lossy(&help.stderr)
        );
        let stdout = String::from_utf8_lossy(&help.stdout);
        for flag in [
            "--real-dir",
            "--gen-dir",
            "--dinov2-weights",
            "--clip-weights",
            "--num-subsets",
            "--subset-size",
            "--out",
        ] {
            assert!(stdout.contains(flag), "missing `{flag}` in `{sub} --help`:\n{stdout}");
        }
    }
    let score_help = Command::new(bin)
        .current_dir(dir.path())
        .args(["score", "--help"])
        .output()
        .expect("run score --help");
    assert!(score_help.status.success());
    assert!(
        String::from_utf8_lossy(&score_help.stdout).contains("--dinov2-weights"),
        "expected `--dinov2-weights` in `cozy-eval score --help`"
    );

    // 2. Write synthetic tiny DINOv2 weights + real & gen PNG directories
    let weights_path = dir.path().join("dinov2_tiny.safetensors");
    write_tiny_dinov2_safetensors_for_cli(&weights_path);

    let real_dir = dir.path().join("real");
    let gen_dir = dir.path().join("gen");
    std::fs::create_dir_all(&real_dir).unwrap();
    std::fs::create_dir_all(&gen_dir).unwrap();

    let make_png = |path: &std::path::Path, base_r: u8, base_g: u8, base_b: u8, stripe: usize| {
        let (w, h) = (24usize, 24usize);
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) * 3;
                let alt = ((x / stripe) + (y / stripe)).is_multiple_of(2);
                rgb[idx] = if alt { base_r } else { base_r.wrapping_add(80) };
                rgb[idx + 1] = if alt { base_g } else { base_g.wrapping_add(50) };
                rgb[idx + 2] = if alt { base_b } else { base_b.wrapping_add(110) };
            }
        }
        std::fs::write(path, strassen_media::encode_png_rgb(&rgb, w as u32, h as u32).unwrap())
            .unwrap();
    };
    make_png(&real_dir.join("r0.png"), 30, 60, 180, 4);
    make_png(&real_dir.join("r1.png"), 50, 90, 200, 6);
    make_png(&real_dir.join("r2.png"), 70, 110, 220, 3);
    // Hidden subdirectory inside real_dir must be skipped (e.g. .cache, .git, .thumbnails).
    let hidden_subdir = real_dir.join(".cache");
    std::fs::create_dir_all(&hidden_subdir).unwrap();
    make_png(&hidden_subdir.join("ignored.png"), 255, 0, 255, 2);

    make_png(&gen_dir.join("g0.png"), 200, 30, 40, 2);
    make_png(&gen_dir.join("g1.png"), 220, 80, 20, 5);
    make_png(&gen_dir.join("g2.png"), 180, 150, 10, 8);

    // Validation errors: neither weight flag, both weight flags, invalid KID subset flags
    let no_weights = Command::new(bin)
        .current_dir(dir.path())
        .args(["distribution", "--real-dir", "real", "--gen-dir", "gen"])
        .output()
        .expect("run distribution without weights");
    assert!(!no_weights.status.success());

    let both_weights = Command::new(bin)
        .current_dir(dir.path())
        .args([
            "distribution",
            "--real-dir",
            "real",
            "--gen-dir",
            "gen",
            "--dinov2-weights",
            weights_path.to_str().unwrap(),
            "--clip-weights",
            weights_path.to_str().unwrap(),
        ])
        .output()
        .expect("run distribution with both weights");
    assert!(!both_weights.status.success());

    let bad_subsets = Command::new(bin)
        .current_dir(dir.path())
        .args([
            "distribution",
            "--real-dir",
            "real",
            "--gen-dir",
            "gen",
            "--dinov2-weights",
            weights_path.to_str().unwrap(),
            "--num-subsets",
            "0",
        ])
        .output()
        .expect("run distribution with num_subsets=0");
    assert!(!bad_subsets.status.success());

    let bad_subset_size = Command::new(bin)
        .current_dir(dir.path())
        .args([
            "distribution",
            "--real-dir",
            "real",
            "--gen-dir",
            "gen",
            "--dinov2-weights",
            weights_path.to_str().unwrap(),
            "--subset-size",
            "1",
        ])
        .output()
        .expect("run distribution with subset_size=1");
    assert!(!bad_subset_size.status.success());

    // 3. End-to-end `cozy-eval distribution` (identical dirs -> FID ~0; distinct dirs -> FID > 0)
    let out_same = dir.path().join("dist_same.json");
    let run_same = Command::new(bin)
        .current_dir(dir.path())
        .args([
            "fid",
            "--real-dir",
            "real",
            "--gen-dir",
            "real",
            "--dinov2-weights",
            weights_path.to_str().unwrap(),
            "--num-subsets",
            "4",
            "--subset-size",
            "3",
            "--out",
            out_same.to_str().unwrap(),
        ])
        .output()
        .expect("run cozy-eval fid identical");
    assert!(
        run_same.status.success(),
        "cozy-eval fid identical failed: {}",
        String::from_utf8_lossy(&run_same.stderr)
    );
    let md_same = String::from_utf8_lossy(&run_same.stdout);
    assert!(md_same.contains("Cozy Distribution Drift Report"), "{md_same}");
    let rep_same: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&out_same).unwrap()).unwrap();
    assert_eq!(rep_same["n_real"], 3);
    assert_eq!(rep_same["n_gen"], 3);
    assert_eq!(rep_same["feature_dim"], 16);
    assert!(rep_same["fid"].as_f64().unwrap().abs() < 1e-5);

    let out_diff = dir.path().join("dist_diff.json");
    let run_diff = Command::new(bin)
        .current_dir(dir.path())
        .args([
            "distribution",
            "--real-dir",
            "real",
            "--gen-dir",
            "gen",
            "--dinov2-weights",
            weights_path.to_str().unwrap(),
            "--num-subsets",
            "4",
            "--subset-size",
            "3",
            "--out",
            out_diff.to_str().unwrap(),
        ])
        .output()
        .expect("run cozy-eval distribution distinct");
    assert!(
        run_diff.status.success(),
        "cozy-eval distribution distinct failed: {}",
        String::from_utf8_lossy(&run_diff.stderr)
    );
    let rep_diff: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&out_diff).unwrap()).unwrap();
    assert!(
        rep_diff["fid"].as_f64().unwrap() > 1e-4,
        "expected distinct dirs FID > 0, got {}",
        rep_diff["fid"]
    );

    // 4. End-to-end `cozy-eval score --dinov2-weights` on a 1-item ref_id suite
    let mut mini_suite = sample_image_suite();
    let mut ref_item = mini_suite
        .items
        .into_iter()
        .find(|it| it.track == EvalTrack::ReferenceIdentity)
        .expect("default suite has a ref_id item");
    let ref_img_path = dir.path().join("ref_input.png");
    make_png(&ref_img_path, 40, 80, 190, 4);
    ref_item.reference = None;
    ref_item.input_image = Some("ref_input.png".to_owned());
    mini_suite.suite_name = "dinov2_cli_smoke".to_owned();
    mini_suite.items = vec![ref_item.clone()];
    let manifest_path = dir.path().join("dinov2_suite.json");
    std::fs::write(
        &manifest_path,
        serde_json::to_string_pretty(&mini_suite).unwrap(),
    )
    .unwrap();
    let out_img_path = dir
        .path()
        .join(format!("results/qwen-image-2/ref/{}.png", ref_item.id));
    std::fs::create_dir_all(out_img_path.parent().unwrap()).unwrap();
    make_png(&out_img_path, 190, 50, 40, 3);

    let score_out = Command::new(bin)
        .current_dir(dir.path())
        .args([
            "score",
            "--manifest",
            manifest_path.to_str().unwrap(),
            "--datasets-dir",
            ".",
            "--tracks",
            "ref",
            "--models",
            "qwen-image-2",
            "--results-dir",
            "results",
            "--out-dir",
            "out_dinov2",
            "--dinov2-weights",
            weights_path.to_str().unwrap(),
            "--no-sheets",
        ])
        .output()
        .expect("run cozy-eval score --dinov2-weights");
    assert!(
        score_out.status.success(),
        "cozy-eval score --dinov2-weights failed: {}",
        String::from_utf8_lossy(&score_out.stderr)
    );
    let scores_json: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.path().join("out_dinov2/scores.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        scores_json["protocol"]["dinov2_backend"],
        "strassen:dinov2(vit-p4-h16-l2)"
    );
    let item_dinov2_i = scores_json["items"][0]["dinov2_i"]
        .as_f64()
        .expect("expected dinov2_i on ref_id item");
    assert!((-1.0..=1.0).contains(&item_dinov2_i));
    let agg_dinov2_i = scores_json["aggregates"]["qwen-image-2"]["dinov2_i"]["mean"]
        .as_f64()
        .expect("expected aggregate dinov2_i mean");
    assert!((agg_dinov2_i - item_dinov2_i).abs() < 1e-6);
    let scorecard_md =
        std::fs::read_to_string(dir.path().join("out_dinov2/scorecard.md")).unwrap();
    assert!(scorecard_md.contains("DINOv2-I"), "{scorecard_md}");
    assert!(
        scorecard_md.contains("**DINOv2:** `strassen:dinov2(vit-p4-h16-l2)`"),
        "{scorecard_md}"
    );
}

#[test]
fn cli_prompt_expander_requires_dataset_and_supports_corpus_file_and_sharding() {
    let bin = env!("CARGO_BIN_EXE_cozy-eval");
    let dir = tempfile::tempdir().unwrap();

    // 1. Invoking `prompt-expander` without `--dataset` or `--corpus-file` must fail cleanly.
    let missing = Command::new(bin)
        .current_dir(dir.path())
        .args(["prompt-expander", "--dry-run"])
        .output()
        .expect("run cozy-eval prompt-expander without dataset");
    assert!(!missing.status.success());
    let missing_err = String::from_utf8_lossy(&missing.stderr);
    assert!(
        missing_err.contains("--dataset") && missing_err.contains("--corpus-file"),
        "expected dataset requirement error, got: {missing_err}"
    );

    // 2. Removed `--corpus-preset` flag must be rejected cleanly.
    let removed_preset = Command::new(bin)
        .current_dir(dir.path())
        .args(["prompt-expander", "--corpus-preset", "large-n", "--dry-run"])
        .output()
        .expect("run cozy-eval prompt-expander with removed --corpus-preset");
    assert!(!removed_preset.status.success());

    // 3. Offline `--dry-run` using `--corpus-file` across 3-arm official-PE, video, and SDXL models
    let corpus_path = dir.path().join("corpus.json");
    sample_pe_corpus().save_to_path(&corpus_path).unwrap();

    let out_dir = dir.path().join("pe_report");
    let dry = Command::new(bin)
        .current_dir(dir.path())
        .args([
            "prompt-expander",
            "--corpus-file",
            corpus_path.to_str().unwrap(),
            "--models",
            "qwen-image-2,ideogram-4-6,fibo-2,minimax-h3,sdxl-pony",
            "--out-dir",
            out_dir.to_str().unwrap(),
            "--dry-run",
        ])
        .output()
        .expect("run cozy-eval prompt-expander --dry-run");
    assert!(
        dry.status.success(),
        "prompt-expander --dry-run failed: {}",
        String::from_utf8_lossy(&dry.stderr)
    );

    let report_json_path = out_dir.join("prompt_expander_report.json");
    let report_html_path = out_dir.join("prompt_expander_report.html");
    let report_md_path = out_dir.join("prompt_expander_report.md");
    assert!(report_json_path.is_file());
    assert!(report_html_path.is_file());
    assert!(report_md_path.is_file());

    let report: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&report_json_path).unwrap()).unwrap();
    assert_eq!(report["models"].as_array().unwrap().len(), 5);
    assert_eq!(report["overall_ordering_verdict"], "unjudged");

    let html = std::fs::read_to_string(&report_html_path).unwrap();
    assert!(html.contains("Enter Blind A/B/C Mode"));
    assert!(html.contains("qwen-image-2"));
    assert!(html.contains("minimax-h3"));
    assert!(html.contains("sdxl-pony"));

    let md = std::fs::read_to_string(&report_md_path).unwrap();
    assert!(md.contains("Prompt-Expander 3-Arm Benchmark Scorecard"));

    // 4. Offline sharded `--dry-run` with `--corpus` alias and `pe-large-n` model preset
    let shard_out = dir.path().join("pe_shard_report");
    let dry_shard = Command::new(bin)
        .current_dir(dir.path())
        .args([
            "prompt-expander",
            "--corpus",
            corpus_path.to_str().unwrap(),
            "--models",
            "pe-large-n",
            "--shard",
            "1/4",
            "--out-dir",
            shard_out.to_str().unwrap(),
            "--dry-run",
        ])
        .output()
        .expect("run cozy-eval prompt-expander --corpus --shard 1/4 --dry-run");
    assert!(
        dry_shard.status.success(),
        "sharded dry-run failed: {}",
        String::from_utf8_lossy(&dry_shard.stderr)
    );
    let shard_report: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(shard_out.join("prompt_expander_report.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(shard_report["models"].as_array().unwrap().len(), 7);
    assert_eq!(shard_report["corpus_name"], "cli-smoke-pe-corpus");
    assert!(shard_report["by_track"].is_object());
}

#[test]
fn cli_retired_pickscore_and_clip_text_flags_fail_loudly() {
    let bin = env!("CARGO_BIN_EXE_cozy-eval");
    let dir = tempfile::tempdir().unwrap();
    let results_dir = dir.path().join("results");
    let out_dir = dir.path().join("out");
    std::fs::create_dir_all(&results_dir).unwrap();

    for (flag, val, expected_substr) in [
        ("--pickscore-model", "/tmp/pickscore.safetensors", "--pickscore-model"),
        ("--clip-text-model", "/tmp/clip_text.safetensors", "--clip-text-model"),
    ] {
        let out = Command::new(bin)
            .current_dir(dir.path())
            .args([
                "score",
                "--models",
                "flux-3-klein",
                "--results-dir",
                results_dir.to_str().unwrap(),
                "--out-dir",
                out_dir.to_str().unwrap(),
                "--no-sheets",
                flag,
                val,
            ])
            .output()
            .expect("run cozy-eval score with retired flag");
        assert!(
            !out.status.success(),
            "retired flag {flag} must fail loudly, stdout={}, stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("retired") && stderr.contains(expected_substr),
            "expected explicit retirement refusal for {flag}, got:\n{stderr}"
        );
    }
}

#[test]
fn cli_bench_rc_help_defaults_and_retired_refs_dir_refusal() {
    let bin = env!("CARGO_BIN_EXE_cozy-eval");
    let dir = tempfile::tempdir().unwrap();

    // 1. `cozy-eval bench rc --help` advertises dataset + cache defaults and hides `--refs-dir`.
    let rc_help = Command::new(bin)
        .current_dir(dir.path())
        .args(["bench", "rc", "--help"])
        .output()
        .expect("run cozy-eval bench rc --help");
    assert!(
        rc_help.status.success(),
        "bench rc --help failed: {}",
        String::from_utf8_lossy(&rc_help.stderr)
    );
    let rc_out = String::from_utf8_lossy(&rc_help.stdout);
    for expected in [
        "--machine",
        "--version",
        "--old-version",
        "--dataset",
        "fidika/cozy-bench-suite@1.0.0",
        "benchmarks/cache",
        "0.29.0-rc.1",
        "0.29.0-rc.2",
        "0.29.0",
        "qwen3.6/ask",
    ] {
        assert!(
            rc_out.contains(expected),
            "expected `{expected}` in `cozy-eval bench rc --help`:\n{rc_out}"
        );
    }
    assert!(
        !rc_out.contains("v0.1.0"),
        "hardcoded `v0.1.0` default must not appear in `cozy-eval bench rc --help`:\n{rc_out}"
    );
    assert!(
        !rc_out.contains("--refs-dir"),
        "retired `--refs-dir` must be hidden from `cozy-eval bench rc --help`:\n{rc_out}"
    );

    // 2. Passing retired `--refs-dir` fails loudly across `bench rc`, `bench run`, `bench report`, `bench kernel-sweep`.
    for argv in [
        vec!["bench", "rc", "--machine", "test-pod", "--version", "0.29.0-rc.1", "--refs-dir", "/tmp/old-refs"],
        vec!["bench", "run", "--refs-dir", "/tmp/old-refs", "--dry-run"],
        vec!["bench", "report", "--refs-dir", "/tmp/old-refs", "--skip-eval"],
        vec!["bench", "kernel-sweep", "--gpu", "h100", "--refs-dir", "/tmp/old-refs", "--dry-run"],
    ] {
        let out = Command::new(bin)
            .current_dir(dir.path())
            .args(&argv)
            .output()
            .expect("run cozy-eval bench with retired --refs-dir");
        assert!(
            !out.status.success(),
            "retired `--refs-dir` must fail loudly for {argv:?}"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("retired") && stderr.contains("--dataset"),
            "expected retired `--refs-dir` refusal pointing to `--dataset` for {argv:?}, got:\n{stderr}"
        );
    }
}
