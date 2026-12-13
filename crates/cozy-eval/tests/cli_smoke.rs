//! Integration tests for the compiled `cozy-eval` CLI binary covering bare-filename outputs,
//! `--lora` forwarding, and multi-model `--label` refusal.

use std::process::Command;

use cozy_eval::manifest::{ChangeKind, EvalLane, EvalTrack};
use cozy_eval::report::{EvalReport, save_json_report};
use cozy_eval::validity::{
    EvalProtocol, GateThresholds, ItemEvalScore, aggregate_report, evaluate_gate,
};

#[test]
fn cli_bare_filenames_lora_forwarding_and_multi_model_label_refusal() {
    let bin = env!("CARGO_BIN_EXE_cozy-eval");
    let dir = tempfile::tempdir().unwrap();

    // 1. Multi-model + --label must fail cleanly rather than colliding outputs
    let bad_label = Command::new(bin)
        .current_dir(dir.path())
        .args([
            "run",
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
            "--models",
            "flux-3-klein",
            "--tracks",
            "t2i",
            "--items",
            "t2i_01_counting_boxes",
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
        clip_t_sim: None,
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

    // 2. `--dry-run` on video models (`ltx-2.5`, `minimax-h3`, `relayvsr`)
    let video_dry = Command::new(bin)
        .current_dir(dir.path())
        .args([
            "run",
            "--suite",
            "video",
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
        dry_out.contains("Dry-run verified 9 jobs"),
        "expected 9 compatible T2V/AV/I2V jobs for ltx-2.5 (skipping VSR):\n{dry_out}"
    );

    let vsr_dry = Command::new(bin)
        .current_dir(dir.path())
        .args([
            "run",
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
            pq: vlm_o,
            overall: vlm_o,
            copy_paste_detected: false,
            rationale: "ok".to_owned(),
            raw_response: String::new(),
        }),
        subject_sim: None,
        image_text_sim: None,
        clip_i_sim: None,
        clip_t_sim: None,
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
            "--suite",
            "video",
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
    //    9 non-VSR video items instead of marking them missing/Fail.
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
                "--suite",
                "video",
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
            "relayvsr should score only its 1 supported VSR item, skipping 9 unsupported items"
        );
        assert_eq!(vsr_report["gate"]["verdict"], "PASS");
    }
}
