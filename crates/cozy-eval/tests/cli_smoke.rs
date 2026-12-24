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
            "qwen-image-2,flux.3-klein",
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
        expect_audio: false,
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
fn cli_list_models_and_video_dry_run_smoke() {
    let bin = env!("CARGO_BIN_EXE_cozy-eval");
    let dir = tempfile::tempdir().unwrap();

    // 1. `list-models` shows active image, video, and text models from `api::builtins`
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
        "flux.3-klein",
        "minimax-h3-image",
        "p-h3-image",
        "birefnet",
        "upscale-models",
        "minimax-h3",
        "orbit",
        "qwen3",
        "qwen3.5",
        "qwen4",
    ] {
        assert!(
            list_out.contains(expected),
            "expected `{expected}` in `list-models` output:\n{list_out}"
        );
    }
    assert!(
        !list_out.contains("flux.3-klein-base"),
        "secondary non-default variant flux.3-klein-base should only appear with --all"
    );

    // `list-models --all` includes secondary variants (`flux.3-klein-base`, `qwen-image-2-turbo`)
    let list_all = Command::new(bin)
        .current_dir(dir.path())
        .args(["list-models", "--all"])
        .output()
        .expect("run cozy-eval list-models --all");
    assert!(list_all.status.success());
    let list_all_out = String::from_utf8_lossy(&list_all.stdout);
    for expected_variant in ["flux.3-klein-base", "qwen-image-2-turbo"] {
        assert!(
            list_all_out.contains(expected_variant),
            "expected `{expected_variant}` in `list-models --all`:\n{list_all_out}"
        );
    }

    // 2. `--dry-run` on video model (`minimax-h3`) using local --manifest (skips VSR item)
    let video_manifest = dir.path().join("video_suite.json");
    sample_video_suite().save_to_path(&video_manifest).unwrap();

    let video_dry = Command::new(bin)
        .current_dir(dir.path())
        .args([
            "run",
            "--manifest",
            video_manifest.to_str().unwrap(),
            "--models",
            "minimax-h3",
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
        dry_out.contains("minimax-h3/generate"),
        "expected `minimax-h3/generate` in dry-run output:\n{dry_out}"
    );
    assert!(
        dry_out.contains("Dry-run verified 1 jobs"),
        "expected 1 compatible T2V job for minimax-h3 (skipping VSR):\n{dry_out}"
    );

    // Alias resolution (`upscale-dat2` -> `upscale-models/upscale_image`) on image suite skips T2I
    let image_manifest = dir.path().join("image_suite_alias.json");
    sample_image_suite().save_to_path(&image_manifest).unwrap();
    let upscale_dry = Command::new(bin)
        .current_dir(dir.path())
        .args([
            "run",
            "--manifest",
            image_manifest.to_str().unwrap(),
            "--models",
            "upscale-dat2",
            "--dry-run",
        ])
        .output()
        .expect("run cozy-eval upscale-dat2 dry-run");
    assert!(
        upscale_dry.status.success(),
        "upscale-dat2 dry-run failed: {}",
        String::from_utf8_lossy(&upscale_dry.stderr)
    );
    let upscale_out = String::from_utf8_lossy(&upscale_dry.stdout);
    assert!(
        upscale_out.contains("upscale-models/upscale_image"),
        "expected `upscale-models/upscale_image` in dry-run output:\n{upscale_out}"
    );

    // 3. `score` rejects path-traversal model label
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

    // 5. `score` respects `ModelSpec::supports_item`: minimax-h3 with only its T2V clip skips the
    //    unsupported VSR video item instead of marking it missing/Fail.
    let t2v_mp4 = dir
        .path()
        .join("results_vid/minimax-h3/video/video_t2v_01_smoke.mp4");
    std::fs::create_dir_all(t2v_mp4.parent().unwrap()).unwrap();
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
        .arg(&t2v_mp4)
        .output();
    if synth.is_ok_and(|o| o.status.success()) {
        let score_vid = Command::new(bin)
            .current_dir(dir.path())
            .args([
                "score",
                "--manifest",
                video_manifest.to_str().unwrap(),
                "--models",
                "minimax-h3",
                "--results-dir",
                "results_vid",
                "--out-dir",
                "out_vid",
            ])
            .output()
            .expect("run cozy-eval score minimax-h3");
        assert!(
            score_vid.status.success(),
            "score minimax-h3 failed: {}",
            String::from_utf8_lossy(&score_vid.stderr)
        );
        let vid_report: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(dir.path().join("out_vid/scores.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            vid_report["items"].as_array().unwrap().len(),
            1,
            "minimax-h3 should score only its 1 supported T2V item, skipping unsupported VSR items"
        );
        // Without a VLM judge the quality verdict is unavailable, never a pass.
        assert_eq!(vid_report["gate"]["verdict"], "INDETERMINATE");
        assert!(
            vid_report["gate"]["reasons"]
                .as_array()
                .unwrap()
                .iter()
                .any(|r| r
                    .as_str()
                    .unwrap()
                    .contains("judge-based quality metrics unavailable")),
            "expected judge-unavailable gate reason: {}",
            vid_report["gate"]
        );
    }
}

#[test]
fn cli_vlm_judge_requests_and_dishonest_rubric_presets_fail_loudly() {
    let bin = env!("CARGO_BIN_EXE_cozy-eval");
    let dir = tempfile::tempdir().unwrap();

    // Judge-by-default runs without `--vlm-url` refuse before any work.
    for argv in [
        vec![
            "bench",
            "rc",
            "--machine",
            "test-pod",
            "--version",
            "0.30.0-rc.1",
        ],
        vec!["prompt-expander", "--machine", "test-pod"],
    ] {
        let out = Command::new(bin)
            .current_dir(dir.path())
            .args(&argv)
            .output()
            .expect("run cozy-eval with a VLM judge request");
        assert!(!out.status.success(), "{argv:?} must fail loudly");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("VLM judge unavailable: cozy-llama removed; native judge pending"),
            "expected judge-unavailable refusal for {argv:?}, got: {stderr}"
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
                expect_audio: false,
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
    let cand_img = dir.path().join(format!("cand_res/flux.3-klein/{track_dir}/{}.png", edit_item.id));
    let base_img = dir.path().join(format!("base_res/flux.3-klein/{track_dir}/{}.png", edit_item.id));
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
            "--change",
            "post-latent",
            "--machine",
            "pod-a",
            "--baseline-machine",
            "pod-a",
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
fn cli_score_help_flags_and_hidden_retired_flags() {
    let bin = env!("CARGO_BIN_EXE_cozy-eval");
    let dir = tempfile::tempdir().unwrap();

    // `cozy-eval score --help` advertises --protocol, --vlm-preset, --dinov2-weights
    // and hides retired --pickscore-model / --pickscore-tokenizer / --clip-text-model flags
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
    for flag in ["--protocol", "--vlm-preset", "--dinov2-weights"] {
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
fn cli_score_dinov2_weights_roundtrip() {
    let bin = env!("CARGO_BIN_EXE_cozy-eval");
    let dir = tempfile::tempdir().unwrap();

    // 1. `cozy-eval score --help` advertises `--dinov2-weights`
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

    // 2. Write synthetic tiny DINOv2 weights + test images
    let weights_path = dir.path().join("dinov2_tiny.safetensors");
    write_tiny_dinov2_safetensors_for_cli(&weights_path);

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

    // 3. End-to-end `cozy-eval score --dinov2-weights` on a 1-item ref_id suite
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
            "qwen-image-2,flux.3-klein,minimax-h3-image,p-h3-image,minimax-h3",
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
    assert!(html.contains("flux.3-klein"));
    assert!(html.contains("minimax-h3"));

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
    assert_eq!(shard_report["models"].as_array().unwrap().len(), 4);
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
        vec!["bench", "rc", "--machine", "test-pod", "--version", "0.29.0-rc.1", "--refs-dir", "/tmp/old-refs", "--dry-run"],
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

#[test]
fn cli_ev025_pruned_subcommands_abort_early_flags_and_bench_rc_with_comfyui_dry_run() {
    let bin = env!("CARGO_BIN_EXE_cozy-eval");
    let dir = tempfile::tempdir().unwrap();

    // 1. Top-level `--help` keeps release-gate + bench commands and drops pruned diagnostic commands.
    let top_help = Command::new(bin)
        .current_dir(dir.path())
        .args(["--help"])
        .output()
        .expect("run cozy-eval --help");
    assert!(top_help.status.success());
    let top_out = String::from_utf8_lossy(&top_help.stdout);
    for kept in ["run", "score", "compare", "list-models", "prompt-expander", "bench"] {
        assert!(top_out.contains(kept), "expected kept subcommand `{kept}` in --help:\n{top_out}");
    }
    for pruned in [
        "arena",
        "sheet",
        "edit-probe",
        "identity-probe",
        "null-control",
        "distribution",
        "trajectory",
    ] {
        let cmd_entry = format!("\n  {pruned} ");
        assert!(
            !top_out.contains(&cmd_entry),
            "pruned subcommand `{pruned}` should not appear in --help:\n{top_out}"
        );
    }

    // 2. `--max-consecutive-failures` is exposed on `bench rc`, `bench run`, and `bench kernel-sweep`;
    //    `--with-comfyui` is exposed on `bench rc`.
    for sub in ["rc", "run", "kernel-sweep"] {
        let help = Command::new(bin)
            .current_dir(dir.path())
            .args(["bench", sub, "--help"])
            .output()
            .expect("run cozy-eval bench sub --help");
        assert!(help.status.success());
        let out = String::from_utf8_lossy(&help.stdout);
        assert!(
            out.contains("--max-consecutive-failures"),
            "expected `--max-consecutive-failures` in `bench {sub} --help`:\n{out}"
        );
        if sub == "rc" {
            assert!(
                out.contains("--with-comfyui"),
                "expected `--with-comfyui` in `bench rc --help`:\n{out}"
            );
        }
    }

    // 3. `bench rc --with-comfyui --dry-run` plans both ComfyUI and Cozy runs and generates report.
    let suite_path = dir.path().join("mini_bench_suite.json");
    std::fs::write(
        &suite_path,
        serde_json::json!([
            {
                "id": "t2i",
                "title": "Synthetic T2I",
                "category": "t2i",
                "media_kind": "image",
                "prompt": "a red ceramic mug on oak table",
                "seed": 42,
                "width": 1024,
                "height": 1024,
                "aspect_ratio": "1:1"
            }
        ])
        .to_string(),
    )
    .unwrap();
    let cache_dir = dir.path().join("cache");
    let out_dir = dir.path().join("report_out");
    let dry = Command::new(bin)
        .current_dir(dir.path())
        .args([
            "bench",
            "rc",
            "--machine",
            "dummy-pod",
            "--version",
            "0.29.0-rc.1",
            "--gpu",
            "h100-sxm5-80gb",
            "--suite",
            suite_path.to_str().unwrap(),
            "--models",
            "qwen-image-2",
            "--cases",
            "t2i",
            "--cache-dir",
            cache_dir.to_str().unwrap(),
            "--out",
            out_dir.to_str().unwrap(),
            "--with-comfyui",
            "--dry-run",
        ])
        // The installed `cozy` would start Calcifer, and leave it running, to look for this pod.
        .arg("--cozy-bin")
        .arg(dir.path().join("no-cozy"))
        .output()
        .expect("run cozy-eval bench rc --with-comfyui --dry-run");
    assert!(
        dry.status.success(),
        "bench rc --with-comfyui --dry-run failed: {}",
        String::from_utf8_lossy(&dry.stderr)
    );
    let stdout = String::from_utf8_lossy(&dry.stdout);
    assert!(stdout.contains("[rc:comfyui] qwen-image-2/t2i"), "stdout:\n{stdout}");
    assert!(stdout.contains("[rc:raw] qwen-image-2/t2i"), "stdout:\n{stdout}");
    assert!(stdout.contains("cozy_runs=1 comfyui_runs=1"), "stdout:\n{stdout}");
    assert!(out_dir.join("index.html").is_file());
}

#[test]
fn cli_bench_rc_no_vlm_conflicts_and_native_scorer_coverage() {
    use cozy_eval::bench::{BenchCache, CozyRunner, CozyRunnerConfig, PromptCase, find_model_spec};
    use serde_json::{Value, json};

    let bin = env!("CARGO_BIN_EXE_cozy-eval");
    let dir = tempfile::tempdir().unwrap();

    // 1. `bench rc` exposes `--no-vlm` and the same native weight options as `bench report`.
    for sub in ["rc", "report"] {
        let help = Command::new(bin).args(["bench", sub, "--help"]).output().unwrap();
        assert!(help.status.success());
        let text = String::from_utf8_lossy(&help.stdout);
        for flag in ["--yunet-model", "--arcface-model", "--face-id-dir", "--clip-vision-model", "--dinov2-weights"] {
            assert!(text.contains(flag), "bench {sub} missing {flag}");
        }
        if sub == "rc" {
            assert!(text.contains("--no-vlm"), "bench rc missing --no-vlm");
        }
    }

    // 2. `--no-vlm` is mutually exclusive with explicit VLM flags on `VlmBackendArgs` / `BenchRcArgs`.
    for conflict in [
        vec!["--vlm-url", "http://127.0.0.1:8080/v1"],
        vec!["--vlm-api-key", "secret"],
        vec!["--vlm-model", "qwen"],
        vec!["--vlm-preset", "viescore"],
        vec!["--vlm-batch-size", "2"],
    ] {
        let out = Command::new(bin)
            .args(["bench", "rc", "--machine", "pod", "--version", "0.30.0-rc.1", "--no-vlm", "--dry-run"])
            .args(&conflict)
            .output()
            .unwrap();
        assert!(!out.status.success(), "--no-vlm accepted {conflict:?}");
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(err.contains("--no-vlm") && err.contains(conflict[0]), "{err}");
    }

    // 3. Invalid/empty native weight flags fail before touching cache or remote work.
    let empty_file = dir.path().join("empty.safetensors");
    std::fs::write(&empty_file, []).unwrap();
    for (flag, val, expected) in [
        ("--yunet-model", empty_file.to_str().unwrap(), "requires --arcface-model"),
        ("--arcface-model", empty_file.to_str().unwrap(), "requires --yunet-model"),
        ("--face-id-dir", dir.path().join("missing-dir").to_str().unwrap(), "does not exist"),
        ("--dinov2-weights", empty_file.to_str().unwrap(), "non-empty"),
        ("--clip-text-model", empty_file.to_str().unwrap(), "retired"),
    ] {
        let out = Command::new(bin)
            .current_dir(dir.path())
            .args(["bench", "rc", "--machine", "pod", "--version", "0.30.0-rc.1", "--no-vlm", "--cache-dir", "no-cache", flag, val])
            .output()
            .unwrap();
        assert!(!out.status.success(), "bench rc accepted {flag}={val}");
        assert!(String::from_utf8_lossy(&out.stderr).contains(expected));
        assert!(!dir.path().join("no-cache").exists());
    }

    // 4. Pre-populate a cached edit record and verify `bench rc --no-vlm` + `bench report`
    //    compute deterministic SSIM + native DINOv2-I and record transparent `scoring` coverage.
    let cache_dir = dir.path().join("cache");
    let cache = BenchCache::open(&cache_dir).unwrap();
    let make_png = |seed: u8| {
        let mut rgb = vec![0u8; 24 * 24 * 3];
        for (i, px) in rgb.chunks_exact_mut(3).enumerate() {
            px[0] = seed.wrapping_add((i % 199) as u8);
            px[1] = seed.wrapping_add(((i * 5) % 199) as u8);
            px[2] = seed.wrapping_add(((i * 11) % 199) as u8);
        }
        strassen_media::encode_png_rgb(&rgb, 24, 24).unwrap()
    };
    let (ref_sha, ref_blob) = cache.put_blob_bytes(&make_png(20), "png").unwrap();
    let (out_sha, out_blob) = cache.put_blob_bytes(&make_png(90), "png").unwrap();
    let ref_abs = cache.blob_abs_path(&ref_blob);
    let suite_path = dir.path().join("suite.json");
    let case: PromptCase = serde_json::from_value(json!({
        "id": "edit", "title": "Edit fixture", "category": "edit",
        "prompt": "recolor background", "ref_paths": [ref_abs.to_str().unwrap()],
        "seed": 42, "width": 24, "height": 24
    }))
    .unwrap();
    std::fs::write(&suite_path, serde_json::to_string(&[&case]).unwrap()).unwrap();

    let model = find_model_spec("flux.3-klein").unwrap();
    let runner = CozyRunner::new(CozyRunnerConfig {
        cozy_version: "0.30.0-rc.1".into(),
        gpu_sku: Some("h100-sxm5-80gb".into()),
        dry_run: true,
        ..Default::default()
    });
    let mut rec = runner.run_case(&cache, &model, &case, "raw", None).unwrap();
    rec.status = "ok".into();
    rec.output_blob = Some(out_blob);
    rec.output_sha256 = Some(out_sha);
    rec.ref_paths = vec![ref_blob];
    rec.ref_sha256s = vec![ref_sha];
    rec.metadata.insert("observed_steps".into(), json!(model.default_steps));
    cache.put_record(&rec).unwrap();

    let dino_weights = dir.path().join("dinov2_tiny.safetensors");
    write_tiny_dinov2_safetensors_for_cli(&dino_weights);

    let read_scoring = |out_dir: &std::path::Path| -> Value {
        let doc: Value = serde_json::from_slice(&std::fs::read(out_dir.join("report-data.json")).unwrap()).unwrap();
        doc["scoring"].clone()
    };

    // 4a. `bench rc --no-vlm --dry-run` skips scoring without loading weights.
    let dry_out = dir.path().join("rep_dry");
    let dry = Command::new(bin)
        .args(["bench", "rc", "--machine", "unused", "--version", "0.30.0-rc.1", "--gpu", "h100-sxm5-80gb",
            "--suite", suite_path.to_str().unwrap(), "--models", "flux.3-klein", "--cases", "edit",
            "--cache-dir", cache_dir.to_str().unwrap(), "--out", dry_out.to_str().unwrap(),
            "--cozy-bin", dir.path().join("no-cozy").to_str().unwrap(),
            "--no-vlm", "--dry-run", "--face-id-dir", "./missing"])
        .output()
        .unwrap();
    assert!(dry.status.success(), "{}", String::from_utf8_lossy(&dry.stderr));
    let dry_sc = read_scoring(&dry_out);
    assert_eq!(dry_sc["skipped"], true);
    assert_eq!(dry_sc["vlm_enabled"], false);
    assert_eq!(dry_sc["ssim"], json!({"configured": false, "measured_records": 0}));
    assert_eq!(dry_sc["face_id"], json!({"configured": false, "measured_records": 0}));

    // 4b. `bench report` without native weights records SSIM only (`vlm_enabled: false`, no fake FaceID/DINOv2).
    let rep_ssim = dir.path().join("rep_ssim");
    let ssim_run = Command::new(bin)
        .args(["bench", "report", "--suite", suite_path.to_str().unwrap(),
            "--cache-dir", cache_dir.to_str().unwrap(), "--out", rep_ssim.to_str().unwrap(),
            "--current-version", "0.30.0-rc.1"])
        .output()
        .unwrap();
    assert!(ssim_run.status.success(), "{}", String::from_utf8_lossy(&ssim_run.stderr));
    let ssim_sc = read_scoring(&rep_ssim);
    assert_eq!(ssim_sc["skipped"], false);
    assert_eq!(ssim_sc["vlm_enabled"], false);
    assert_eq!(ssim_sc["native_device"], Value::Null);
    assert_eq!(ssim_sc["native_input_sha256s"], json!([]));
    assert_eq!(ssim_sc["ssim"], json!({"configured": true, "measured_records": 1}));
    assert_eq!(ssim_sc["face_id"], json!({"configured": false, "measured_records": 0}));
    assert_eq!(ssim_sc["dinov2_i"], json!({"configured": false, "measured_records": 0}));

    // 4c. Live (non-dry-run) `bench rc --no-vlm --dinov2-weights` hits cache, skips VLM, and runs SSIM + DINOv2-I.
    let rep_rc = dir.path().join("rep_rc_no_vlm");
    let rc_run = Command::new(bin)
        .args(["bench", "rc", "--machine", "unused", "--version", "0.30.0-rc.1", "--gpu", "h100-sxm5-80gb",
            "--suite", suite_path.to_str().unwrap(), "--models", "flux.3-klein", "--cases", "edit",
            "--cache-dir", cache_dir.to_str().unwrap(), "--out", rep_rc.to_str().unwrap(),
            "--cozy-bin", dir.path().join("no-cozy").to_str().unwrap(),
            "--no-vlm", "--dinov2-weights", dino_weights.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(rc_run.status.success(), "{}", String::from_utf8_lossy(&rc_run.stderr));
    let rc_sc = read_scoring(&rep_rc);
    assert_eq!(rc_sc["skipped"], false);
    assert_eq!(rc_sc["vlm_enabled"], false);
    assert!(rc_sc["native_device"].is_string(), "{rc_sc}");
    assert_eq!(rc_sc["native_input_sha256s"].as_array().unwrap().len(), 1);
    assert_eq!(rc_sc["ssim"], json!({"configured": true, "measured_records": 1}));
    assert_eq!(rc_sc["dinov2_i"], json!({"configured": true, "measured_records": 1}));
    assert_eq!(rc_sc["face_id"], json!({"configured": false, "measured_records": 0}));
    assert_eq!(rc_sc["clip_i"], json!({"configured": false, "measured_records": 0}));
}
