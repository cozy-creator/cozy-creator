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
        face_id: None,
        vlm: Some(cozy_eval::VieScore {
            sc: vlm_o,
            pq: None,
            overall: vlm_o,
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

#[cfg(unix)]
#[test]
fn cli_score_vlm_ipc_snapshot_flags_validation_and_roundtrip() {
    use std::io::BufReader;
    use std::os::unix::net::UnixListener;
    use std::thread;

    use executor_api::{Command as ExecCmd, read_frame, write_frame};
    use serde_json::json;

    let bin = env!("CARGO_BIN_EXE_cozy-eval");
    let dir = tempfile::tempdir().unwrap();

    // 1. --vlm-snapshot without --vlm-socket must be refused cleanly.
    let no_sock = Command::new(bin)
        .current_dir(dir.path())
        .args([
            "score",
            "--vlm-snapshot",
            "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            "--no-sheets",
        ])
        .output()
        .expect("run cozy-eval score --vlm-snapshot without socket");
    assert!(!no_sock.status.success());
    let stderr = String::from_utf8_lossy(&no_sock.stderr);
    assert!(
        stderr.contains("--vlm-socket"),
        "expected --vlm-socket refusal, got: {stderr}"
    );

    // 2. --vlm-store / --vlm-component without --vlm-snapshot must be refused cleanly.
    let sock_path = dir.path().join("mock_cli_vlm.sock");
    let no_snap = Command::new(bin)
        .current_dir(dir.path())
        .args([
            "score",
            "--vlm-socket",
            sock_path.to_str().unwrap(),
            "--vlm-store",
            "/var/lib/tensorfs",
            "--vlm-component",
            "model",
            "--no-sheets",
        ])
        .output()
        .expect("run cozy-eval score --vlm-store without snapshot");
    assert!(!no_snap.status.success());
    let stderr2 = String::from_utf8_lossy(&no_snap.stderr);
    assert!(
        stderr2.contains("--vlm-snapshot"),
        "expected --vlm-snapshot refusal, got: {stderr2}"
    );

    // 3. Full end-to-end `cozy-eval score` with `--vlm-socket`, `--vlm-snapshot`, `--vlm-store`,
    //    and `--vlm-component` against a mock `cozy-llama` IPC listener.
    let mut mini_suite = sample_image_suite();
    mini_suite.items.truncate(1);
    let item_id = mini_suite.items[0].id.clone();
    let manifest_path = dir.path().join("mini_suite.json");
    std::fs::write(
        &manifest_path,
        serde_json::to_string_pretty(&mini_suite).unwrap(),
    )
    .unwrap();

    let img_path = dir
        .path()
        .join(format!("results/qwen-image-2/t2i/{item_id}.png"));
    std::fs::create_dir_all(img_path.parent().unwrap()).unwrap();
    let rgb = vec![120u8; 32 * 32 * 3];
    let png = strassen_media::encode_png_rgb(&rgb, 32, 32).unwrap();
    std::fs::write(&img_path, png).unwrap();

    let expected_snapshot = "sha256:abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789";
    let expected_store = "/var/lib/tensorfs";
    let expected_component = "model";

    let listener = UnixListener::bind(&sock_path).expect("bind mock IPC socket");
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept CLI client");
        let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));

        let recv_cmd = |r: &mut BufReader<_>| -> ExecCmd {
            let raw = read_frame(r).unwrap().expect("command frame");
            ExecCmd::decode(&raw).expect("decode command")
        };

        assert!(matches!(recv_cmd(&mut reader), ExecCmd::Hello));
        write_frame(&mut stream, &json!({"reply": "hello", "ok": true})).unwrap();

        assert!(matches!(recv_cmd(&mut reader), ExecCmd::Start(_)));
        write_frame(&mut stream, &json!({"reply": "start", "ok": true})).unwrap();

        let ExecCmd::Load(load) = recv_cmd(&mut reader) else {
            panic!("expected Load");
        };
        assert_eq!(load.devices, "cpu");
        assert_eq!(load.models.len(), 1);
        assert_eq!(load.models[0].snapshot, expected_snapshot);
        assert_eq!(load.models[0].store, expected_store);
        assert_eq!(
            load.models[0].components,
            vec![expected_component.to_owned()]
        );
        write_frame(
            &mut stream,
            &json!({
                "reply": "load",
                "ok": true,
                "reused": true,
                "weights_reused": true,
            }),
        )
        .unwrap();

        let ExecCmd::PrepareRequest(pr) = recv_cmd(&mut reader) else {
            panic!("expected PrepareRequest");
        };
        assert_eq!(pr.entrypoint, "generate");
        assert_eq!(pr.payload.0["images"].as_array().unwrap().len(), 1);
        write_frame(
            &mut stream,
            &json!({
                "reply": "prepare_request",
                "ok": true,
                "request_id": pr.request_id,
            }),
        )
        .unwrap();

        let ExecCmd::Invoke(inv) = recv_cmd(&mut reader) else {
            panic!("expected Invoke");
        };
        write_frame(
            &mut stream,
            &json!({
                "event": "progress",
                "request_id": inv.request_id,
                "kind": "text",
                "text": {
                    "output": "text",
                    "index": 0,
                    "delta": r#"{"SC": 9.0, "PQ": 8.0, "copy_paste_detected": false, "rationale": "cli ipc ok"}"#,
                }
            }),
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
    });

    let score_out = Command::new(bin)
        .current_dir(dir.path())
        .args([
            "score",
            "--manifest",
            manifest_path.to_str().unwrap(),
            "--tracks",
            "t2i",
            "--models",
            "qwen-image-2",
            "--results-dir",
            "results",
            "--out-dir",
            "out_ipc",
            "--vlm-socket",
            sock_path.to_str().unwrap(),
            "--vlm-snapshot",
            expected_snapshot,
            "--vlm-store",
            expected_store,
            "--vlm-component",
            expected_component,
            "--vlm-devices",
            "cpu",
            "--no-sheets",
        ])
        .output()
        .expect("run cozy-eval score with --vlm-snapshot");
    assert!(
        score_out.status.success(),
        "score with --vlm-snapshot failed: {}",
        String::from_utf8_lossy(&score_out.stderr)
    );
    server.join().unwrap();
    let report: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.path().join("out_ipc/scores.json")).unwrap(),
    )
    .unwrap();
    let vlm = &report["items"][0]["vlm"];
    assert_eq!(vlm["sc"], json!(9.0));
    assert_eq!(vlm["pq"], json!(8.0));
    assert_eq!(vlm["rationale"], json!("cli ipc ok"));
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
        "--vlm-snapshot",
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

#[cfg(unix)]
#[test]
fn cli_arena_ipc_swap_debiasing_end_to_end() {
    use std::io::BufReader;
    use std::os::unix::net::UnixListener;
    use std::thread;

    use executor_api::{Command as ExecCmd, read_frame, write_frame};
    use serde_json::json;

    let bin = env!("CARGO_BIN_EXE_cozy-eval");
    let dir = tempfile::tempdir().unwrap();

    let mut mini_suite = sample_image_suite();
    mini_suite.items.truncate(1);
    let item_id = mini_suite.items[0].id.clone();
    let manifest_path = dir.path().join("arena_suite.json");
    std::fs::write(
        &manifest_path,
        serde_json::to_string_pretty(&mini_suite).unwrap(),
    )
    .unwrap();

    for (model, shade) in [("ckpt_a", 60u8), ("ckpt_b", 200u8)] {
        let p = dir
            .path()
            .join(format!("results/{model}/t2i/{item_id}.png"));
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        let rgb = vec![shade; 32 * 32 * 3];
        let png = strassen_media::encode_png_rgb(&rgb, 32, 32).unwrap();
        std::fs::write(&p, png).unwrap();
    }

    let sock_path = dir.path().join("mock_arena_vlm.sock");
    let listener = UnixListener::bind(&sock_path).expect("bind mock arena socket");
    let server = thread::spawn(move || {
        // Position-swap de-biasing sends 2 requests: forward `(A, B)` -> winner 1, swapped `(B, A)` -> winner 2
        let replies = [
            r#"{"winner": 1, "rationale": "Image 1 better"}"#,
            r#"{"winner": 2, "rationale": "Image 2 better"}"#,
        ];
        for reply in replies {
            let (mut stream, _) = listener.accept().expect("accept arena client");
            let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));
            let recv_cmd = |r: &mut BufReader<_>| -> ExecCmd {
                let raw = read_frame(r).unwrap().expect("command frame");
                ExecCmd::decode(&raw).expect("decode command")
            };
            assert!(matches!(recv_cmd(&mut reader), ExecCmd::Hello));
            write_frame(&mut stream, &json!({"reply": "hello", "ok": true})).unwrap();
            assert!(matches!(recv_cmd(&mut reader), ExecCmd::Start(_)));
            write_frame(&mut stream, &json!({"reply": "start", "ok": true})).unwrap();
            let ExecCmd::PrepareRequest(pr) = recv_cmd(&mut reader) else {
                panic!("expected PrepareRequest");
            };
            let prompt_str = pr.payload.0["prompt"].as_str().unwrap_or("");
            assert!(!prompt_str.contains("ckpt_a"), "blind arena leaked ckpt_a");
            assert!(!prompt_str.contains("ckpt_b"), "blind arena leaked ckpt_b");
            write_frame(
                &mut stream,
                &json!({"reply": "prepare_request", "ok": true, "request_id": pr.request_id}),
            )
            .unwrap();
            let ExecCmd::Invoke(inv) = recv_cmd(&mut reader) else {
                panic!("expected Invoke");
            };
            write_frame(
                &mut stream,
                &json!({
                    "event": "progress",
                    "request_id": inv.request_id,
                    "kind": "text",
                    "text": {"output": "text", "index": 0, "delta": reply}
                }),
            )
            .unwrap();
            write_frame(
                &mut stream,
                &json!({
                    "reply": "invoke",
                    "ok": true,
                    "request_id": inv.request_id,
                    "quiescent": true,
                    "outcome": {"terminal": "succeeded"}
                }),
            )
            .unwrap();
        }
    });

    let out = Command::new(bin)
        .current_dir(dir.path())
        .args([
            "arena",
            "--manifest",
            manifest_path.to_str().unwrap(),
            "--tracks",
            "t2i",
            "--models",
            "ckpt_a,ckpt_b",
            "--results-dir",
            "results",
            "--out-dir",
            "arena_out",
            "--vlm-socket",
            sock_path.to_str().unwrap(),
            "--vlm-devices",
            "cpu",
            "--vlm-preset",
            "unified-reward",
            "--strips",
        ])
        .output()
        .expect("run cozy-eval arena");
    assert!(
        out.status.success(),
        "cozy-eval arena failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    server.join().unwrap();

    let arena_json: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.path().join("arena_out/arena.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(arena_json["swap_debiasing"], json!(true));
    assert_eq!(arena_json["total_matches"], json!(1));
    assert_eq!(arena_json["position_bias_ties"], json!(0));
    assert_eq!(arena_json["ratings"][0]["model"], json!("ckpt_a"));
    assert!(dir.path().join("arena_out/arena.md").is_file());
    assert_eq!(arena_json["strips"].as_array().unwrap().len(), 1);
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
