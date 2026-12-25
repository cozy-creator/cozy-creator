use super::*;
use crate::metrics::vlm_judge::VlmRequest;

/// Judge that refuses every request, as an unreachable backend would.
struct RefusingJudge;

impl VlmJudgeBackend for RefusingJudge {
    fn name(&self) -> &str {
        "refusing"
    }

    fn complete(&self, _request: &VlmRequest) -> Result<String> {
        Err(EvalError::Judge("refused".into()))
    }
}

fn refusing_judge() -> VieScoreJudge<Box<dyn VlmJudgeBackend>> {
    VieScoreJudge::new(Box::new(RefusingJudge))
}

fn kernel_record(cache: &BenchCache, id: &str, version: &str) -> CacheRecord {
    let (sha, path) = cache.put_blob_bytes(&make_test_png(17), "png").unwrap();
    let mut rec = base_record(&format!("cozy-{id}"), "case", version);
    rec.output_sha256 = Some(sha);
    rec.output_blob = Some(path);
    rec.kernel_setting = Some(id.into());
    rec.worker_sha = Some("abcd1234".into());
    rec.gpu_sku = Some("rtx-5090".into());
    rec.steps = Some(20);
    rec.lane = Some("bf16".into());
    rec.telemetry.observability_complete = true;
    rec.telemetry.attention_selected.insert(id.into(), 2);
    rec.metadata
        .insert("warm_exec_times_s".into(), json!([1.0]));
    rec
}

fn kernel_group(cache: &BenchCache, dir: &Path, version: &str) -> Value {
    let cfg = BenchReportConfig {
        current_version: Some(version.into()),
        ..BenchReportConfig::default()
    };
    let report = generate_report(cache, dir, &cfg, &BenchScorers::none()).unwrap();
    let data: Value = serde_json::from_str(&fs::read_to_string(report.data_json).unwrap()).unwrap();
    data["kernel_rows"][0].clone()
}

#[test]
fn ev027_expected_and_observed_text_invalidate_cache() {
    let tmp = tempfile::tempdir().unwrap();
    let cache = BenchCache::open(tmp.path()).unwrap();
    let mut rec = kernel_record(&cache, "cudnn", "0.30.0-rc.1");
    let mut case: PromptCase = serde_json::from_value(json!({
        "id": "case", "category": "ocr", "title": "OCR",
        "prompt": rec.prompt_original, "expected_text": ["SALE"]
    }))
    .unwrap();
    let scorers = BenchScorers::none();
    let score = |r: &CacheRecord, c: &PromptCase| {
        let (s, fresh) = score_record_if_needed(&cache, r, Some(c), &scorers, false)
            .unwrap()
            .unwrap();
        (s.ocr_exact, fresh)
    };
    rec.metadata.insert("v010_ocr_text".into(), json!("SALE"));
    assert_eq!(score(&rec, &case), (Some(1.0), true));
    assert_eq!(score(&rec, &case), (Some(1.0), false));
    case.expected_text = vec!["BUY".into()];
    assert_eq!(score(&rec, &case), (Some(0.0), true));
    rec.metadata.insert("v010_ocr_text".into(), json!("BUY"));
    assert_eq!(score(&rec, &case), (Some(1.0), true));
}

#[test]
fn ev027_rubrics_have_distinct_score_keys() {
    use crate::metrics::vlm_judge::VlmRubricPreset;
    let mut scorers = BenchScorers::none();
    scorers.vlm_judge = Some(refusing_judge());
    let first = scorers.judge_tag();
    scorers.vlm_judge = Some(refusing_judge().with_preset(VlmRubricPreset::VlmAestheticRubric));
    assert_ne!(first, scorers.judge_tag());
}

#[test]
fn ev027_failed_requested_judge_leaves_no_cache_hit() {
    let tmp = tempfile::tempdir().unwrap();
    let cache = BenchCache::open(tmp.path()).unwrap();
    let rec = kernel_record(&cache, "cudnn", "0.30.0-rc.1");
    let mut scorers = BenchScorers::none();
    scorers.vlm_judge = Some(refusing_judge());
    for _ in 0..2 {
        assert!(score_record_if_needed(&cache, &rec, None, &scorers, false).is_err());
        assert!(cache.list_evals().unwrap().is_empty());
    }
}

#[test]
fn ev027_structural_only_result_is_not_quality_evidence() {
    let tmp = tempfile::tempdir().unwrap();
    let cache = BenchCache::open(tmp.path()).unwrap();
    let version = "0.30.0-rc.1";
    let reference = kernel_record(&cache, "cudnn", version);
    let candidate = kernel_record(&cache, "int8-mma", version);
    let spec = find_kernel_setting("int8-mma");
    let compare = |r: &CacheRecord, c: &CacheRecord, base, cand| {
        compute_kernel_ref_comparison(&cache, r, c, spec, base, cand, false)
            .unwrap()
            .unwrap()
    };
    let full = BenchEvalScore {
        viescore_o: Some(8.0),
        viescore_sc: Some(8.0),
        ..Default::default()
    };
    let diagnostic = compare(&reference, &candidate, None, None);
    assert_eq!(diagnostic.ssim, Some(1.0));
    assert!(!diagnostic.meets_quality_floor);
    assert!(!compare(&reference, &candidate, Some(&full), None).meets_quality_floor);
    assert!(compare(&reference, &candidate, Some(&full), Some(&full)).meets_quality_floor);
    let mut wrong_pin = candidate.clone();
    wrong_pin
        .metadata
        .insert("unapplied_pin".into(), json!(true));
    assert!(!compare(&reference, &wrong_pin, Some(&full), Some(&full)).meets_quality_floor);
    let mut unknown = reference.clone();
    unknown.telemetry = KernelTelemetry::default();
    assert!(!compare(&unknown, &candidate, Some(&full), Some(&full)).meets_quality_floor);
}

#[test]
fn ev027_winner_requires_current_reference_and_positive_pin_evidence() {
    let tmp = tempfile::tempdir().unwrap();
    let cache = BenchCache::open(tmp.path()).unwrap();
    let version = "0.30.0-rc.2";
    let mut cand = kernel_record(&cache, "flash-attention", version);
    cand.execution_s = Some(0.25);
    cache.put_record(&cand).unwrap();
    let group = || kernel_group(&cache, tmp.path(), version);
    assert_eq!(group()["winner_exact_kernel"], Value::Null);
    let mut reference = kernel_record(&cache, "cudnn", "0.30.0-rc.1");
    cache.put_record(&reference).unwrap();
    assert_eq!(group()["winner_exact_kernel"], Value::Null);
    reference.cozy_version = Some(version.into());
    cache.put_record(&reference).unwrap();
    assert_eq!(group()["winner_exact_kernel"], "flash-attention");
    let mut unsupported = cand.clone();
    unsupported.gpu_sku = Some("h100-sxm5-80gb".into());
    assert!(!unsupported.verified_pin());
    cand.telemetry.attention_selected.clear();
    cand.telemetry.attention_applied = vec!["applied".into()];
    cache.put_record(&cand).unwrap();
    assert_eq!(group()["winner_exact_kernel"], "cudnn");
}

#[test]
fn ev027_no_speedup_from_mixed_clocks_or_mismatched_workloads() {
    let tmp = tempfile::tempdir().unwrap();
    let cache = BenchCache::open(tmp.path()).unwrap();
    let version = "0.30.0-rc.2";
    let mut reference = kernel_record(&cache, "cudnn", version);
    reference.warm_median_s = None;
    reference.wall_s = None;
    cache.put_record(&reference).unwrap();
    let mut cand = kernel_record(&cache, "flash-attention", version);
    cand.execution_s = None;
    cand.warm_median_s = Some(0.1);
    cache.put_record(&cand).unwrap();
    let group = kernel_group(&cache, tmp.path(), version);
    assert_eq!(group["winner_exact_kernel"], "cudnn");
    assert_eq!(group["entries"][1]["speedup_vs_cudnn9"], Value::Null);
    cand.execution_s = Some(0.1);
    cand.seed = Some(123);
    cache.put_record(&cand).unwrap();
    let group = kernel_group(&cache, tmp.path(), version);
    assert_eq!(group["winner_exact_kernel"], "cudnn");
    assert_eq!(group["entries"][1]["speedup_vs_cudnn9"], Value::Null);
}

#[test]
fn ev027_actual_media_geometry_is_checked_before_resize() {
    let tmp = tempfile::tempdir().unwrap();
    let cache = BenchCache::open(tmp.path()).unwrap();
    let r = kernel_record(&cache, "cudnn", "0.30.0-rc.1");
    let mut c = kernel_record(&cache, "flash-attention", "0.30.0-rc.1");
    let bytes = strassen_media::encode_png_rgb(&[0; 16 * 16 * 3], 16, 16).unwrap();
    let (sha, path) = cache.put_blob_bytes(&bytes, "png").unwrap();
    c.output_blob = Some(path);
    c.output_sha256 = Some(sha);
    let spec = find_kernel_setting("flash-attention");
    assert!(
        compute_kernel_ref_comparison(&cache, &r, &c, spec, None, None, false)
            .unwrap()
            .is_none()
    );
}

#[test]
fn ev027_native_input_keys_track_content_in_place() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("weights");
    let tag = || {
        BenchScorers::none()
            .with_native(None, None, None, &[&path], false)
            .unwrap()
            .judge_tag()
    };
    fs::write(&path, b"first").unwrap();
    let first = tag();
    fs::write(&path, b"other").unwrap();
    assert_ne!(first, tag());
}

#[test]
fn ev027_exact_winner_requires_valid_edits_fresh_and_cached() {
    let mut verdicts = Vec::new();
    for (reference, candidate) in [
        ("edit", "edit"),
        ("copy", "copy"),
        ("blank", "blank"),
        ("edit", "copy"),
        ("copy", "edit"),
        ("edit", "blank"),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let cache = BenchCache::open(dir.path().join("cache")).unwrap();
        let version = "0.30.0-rc.2";
        let original = make_test_png(17);
        let (input_sha, input_path) = cache.put_blob_bytes(&original, "png").unwrap();
        let case: PromptCase = serde_json::from_value(json!({
            "id":"case", "title":"local edit", "category":"edit",
            "prompt":"Lighten the corner.", "ref_paths":[input_path],
        }))
        .unwrap();
        let (_, _, mut pixels) = decode_image_file_rgb(&cache.blob_abs_path(&input_path)).unwrap();
        // Small genuine change. Both sides of the copy-vs-edit pair should clear the SSIM floor.
        pixels[0..3].fill(32);
        let edited = strassen_media::encode_png_rgb(&pixels, 32, 32).unwrap();
        let blank = strassen_media::encode_png_rgb(&[0; 32 * 32 * 3], 32, 32).unwrap();
        for (id, seconds, kind) in [
            ("cudnn", 1.0, reference),
            ("flash-attention", 0.25, candidate),
        ] {
            let output = match kind {
                "edit" => &edited,
                "copy" => &original,
                "blank" => &blank,
                _ => unreachable!(),
            };
            let (sha, path) = cache.put_blob_bytes(output, "png").unwrap();
            let mut rec = kernel_record(&cache, id, version);
            rec.ref_paths = vec![input_path.clone()];
            rec.ref_sha256s = vec![input_sha.clone()];
            rec.metadata.insert("edit_roles".into(), json!([true]));
            rec.output_sha256 = Some(sha);
            rec.output_blob = Some(path);
            rec.prompt_original = case.prompt.clone();
            rec.prompt_sent = case.prompt.clone();
            rec.execution_s = Some(seconds);
            rec.metadata.insert("warm_exec_times_s".into(), json!([seconds]));
            cache.put_record(&rec).unwrap();
        }
        let cfg = BenchReportConfig {
            current_version: Some(version.into()),
            cases: vec![case],
            ..Default::default()
        };
        for pass in 1..=2 {
            let summary = generate_report(
                &cache,
                &dir.path().join(format!("pass-{pass}")),
                &cfg,
                &BenchScorers::none(),
            )
            .unwrap();
            assert_eq!(summary.evals_computed == 0, pass == 2);
            let doc: Value = serde_json::from_slice(&fs::read(summary.data_json).unwrap()).unwrap();
            let row = &doc["kernel_rows"][0];
            let entries = row["entries"].as_array().unwrap();
            assert_eq!(entries.len(), 2);
            for (entry, kind) in entries.iter().zip([reference, candidate]) {
                let flags = &entry["record"]["eval"]["failure_flags"];
                match kind {
                    "copy" => assert_eq!(flags, &json!(["copy_paste_detected"])),
                    "blank" => assert_eq!(flags, &json!(["degenerate_signal"])),
                    _ => assert_eq!(flags, &json!([])),
                }
            }
            if (reference == "blank") == (candidate == "blank") {
                assert!(entries[1]["ref_comparison"]["ssim"].as_f64().unwrap() >= EXACT_KERNEL_MIN_SSIM);
            }
            // An invalid candidate against a valid reference raises the drift alert.
            let alerted = reference == "edit" && candidate != "edit";
            assert_eq!(summary.kernel_alerts, usize::from(alerted), "{reference}/{candidate}");
            let winner = &row["winner_exact_kernel"];
            let expected = match (reference, candidate) {
                ("edit", "edit") => json!("flash-attention"),
                ("edit", _) => json!("cudnn"),
                _ => Value::Null,
            };
            if *winner != expected {
                verdicts.push((reference, candidate, pass, winner.clone(), expected));
            }
        }
    }
    assert!(verdicts.is_empty(), "incorrect kernel awards: {verdicts:?}");
}

#[test]
fn ev027_hard_failures_disqualify_lossy_pairs() {
    let tmp = tempfile::tempdir().unwrap();
    let cache = BenchCache::open(tmp.path()).unwrap();
    let version = "0.30.0-rc.1";
    let reference = kernel_record(&cache, "cudnn", version);
    let candidate = kernel_record(&cache, "int8-mma", version);
    let compare = |r, c| {
        compute_kernel_ref_comparison(
            &cache,
            &reference,
            &candidate,
            find_kernel_setting("int8-mma"),
            Some(r),
            Some(c),
            false,
        )
        .unwrap()
        .unwrap()
    };
    let valid = BenchEvalScore {
        viescore_o: Some(8.0),
        viescore_sc: Some(8.0),
        ..Default::default()
    };
    let mut faceless = valid.clone();
    faceless.failure_flags.push("missing_face".into());
    let mut blank = valid.clone();
    blank.failure_flags.push("degenerate_signal".into());
    // A candidate that lost the reference's face, or rendered blank, fails outright.
    for c in [&faceless, &blank] {
        let cmp = compare(&valid, c);
        assert_eq!(cmp.ssim, Some(1.0));
        assert!(cmp.candidate_invalid && !cmp.meets_quality_floor);
        assert!(cmp.incomplete_reason.is_none());
    }
    // A face the detector also missed in the reference is not the kernel's fault.
    for c in [&faceless, &valid] {
        let cmp = compare(&faceless, c);
        assert!(!cmp.candidate_invalid && cmp.meets_quality_floor);
    }
    // A blank reference leaves nothing to compare against.
    let cmp = compare(&blank, &valid);
    assert!(!cmp.meets_quality_floor);
    assert_eq!(cmp.incomplete_reason.as_deref(), Some("invalid reference output"));
    // The same media pair with diagnostic signals only remains eligible.
    let advisory = BenchEvalScore {
        copy_paste_detected: Some(true),
        failure_flags: vec!["copy_paste_detected".into(), "static_video".into()],
        ..valid.clone()
    };
    assert!(compare(&valid, &advisory).meets_quality_floor);
}

#[test]
fn ev027_skip_eval_awards_nothing_but_alerts_exact_drift() {
    let tmp = tempfile::tempdir().unwrap();
    let cache = BenchCache::open(tmp.path().join("cache")).unwrap();
    let version = "0.30.0-rc.1";
    cache.put_record(&kernel_record(&cache, "cudnn", version)).unwrap();
    // A blank exact render drifts structurally, and that needs no score.
    let mut drifted = kernel_record(&cache, "flash-attention", version);
    let blank = strassen_media::encode_png_rgb(&[0; 32 * 32 * 3], 32, 32).unwrap();
    let (sha, path) = cache.put_blob_bytes(&blank, "png").unwrap();
    drifted.output_sha256 = Some(sha);
    drifted.output_blob = Some(path);
    cache.put_record(&drifted).unwrap();
    let cfg = BenchReportConfig {
        current_version: Some(version.into()),
        skip_eval: true,
        ..BenchReportConfig::default()
    };
    for pass in 1..=2 {
        let out = tmp.path().join(format!("pass-{pass}"));
        let report = generate_report(&cache, &out, &cfg, &BenchScorers::none()).unwrap();
        assert_eq!(report.kernel_alerts, 1, "pass {pass}");
        let doc: Value = serde_json::from_slice(&fs::read(report.data_json).unwrap()).unwrap();
        assert!(doc["kernel_alerts"][0]["message"].as_str().unwrap().contains("drifted"));
        let row = &doc["kernel_rows"][0];
        assert!(row["winner_exact_kernel"].is_null());
        assert!(row["entries"][0]["ranked_s"].is_number());
        assert_eq!(row["entries"][0]["group_exclusion"], "scoring skipped");
        assert_eq!(row["entries"][1]["ref_comparison"]["exact_drift_flagged"], true);
    }
}

#[test]
fn ev027_verbatim_copy_of_any_input_role_cannot_win_fresh_and_cached() {
    use crate::bench::{runners::build_cozy_bench_payload, schema::find_model_spec};

    let dir = tempfile::tempdir().unwrap();
    let cache = BenchCache::open(dir.path().join("cache")).unwrap();
    let version = "0.30.0-rc.2";
    let model = find_model_spec("flux.3-klein").unwrap();
    let (a, first) = cache.put_blob_bytes(&make_test_png(55), "png").unwrap();
    let copy = make_test_png(17);
    let (b, second) = cache.put_blob_bytes(&copy, "png").unwrap();
    // cudnn renders a small genuine change within the exact SSIM floor. The faster
    // flash-attention returns the second input verbatim. Change only that input's role.
    let (_, _, mut pixels) = decode_image_file_rgb(&cache.blob_abs_path(&second)).unwrap();
    pixels[0..3].fill(32);
    let edited = strassen_media::encode_png_rgb(&pixels, 32, 32).unwrap();
    for (role, wire_role) in [("ref", "reference"), ("EDIT", "edit")] {
        let case: PromptCase = serde_json::from_value(json!({
            "id":"case", "title":"role check", "category":"multi_ref", "prompt":"synthetic prompt",
            "ref_paths":[first, second], "ref_roles":["ref", role]
        }))
        .unwrap();
        for (id, seconds, output) in [("cudnn", 1.0, &edited), ("flash-attention", 0.25, &copy)] {
            let mut rec = kernel_record(&cache, id, version);
            let (sha, path) = cache.put_blob_bytes(output, "png").unwrap();
            rec.output_sha256 = Some(sha);
            rec.output_blob = Some(path);
            rec.ref_paths = vec![first.clone(), second.clone()];
            rec.ref_sha256s = vec![a.clone(), b.clone()];
            rec.metadata.insert("edit_roles".into(), json!([false, wire_role == "edit"]));
            rec.execution_s = Some(seconds);
            rec.metadata.insert("warm_exec_times_s".into(), json!([seconds]));
            cache.put_record(&rec).unwrap();
            if id == "flash-attention" && role == "ref" {
                // A later sweep changed the second input's role. Returning to
                // the original suite must still select the matching record.
                rec.cache_key = "later-edit".into();
                rec.created_at = "2026-12-20T00:00:00Z".into();
                rec.metadata.insert("edit_roles".into(), json!([false, true]));
                cache.put_record(&rec).unwrap();
            }
        }
        let payload = build_cozy_bench_payload(&model, &case, &case.prompt);
        assert_eq!(payload["prompt"]["references"][1]["role"], wire_role);
        let cfg = BenchReportConfig {
            current_version: Some(version.into()),
            cases: vec![case],
            ..Default::default()
        };
        for pass in 1..=2 {
            let out = dir.path().join(format!("{role}-{pass}"));
            let summary = generate_report(&cache, &out, &cfg, &BenchScorers::none()).unwrap();
            assert_eq!(summary.evals_computed == 0, pass == 2);
            let doc: Value = serde_json::from_slice(&fs::read(summary.data_json).unwrap()).unwrap();
            let row = &doc["kernel_rows"][0];
            // The copy is invalid against a valid reference: flagged, alerted, never awarded.
            assert_eq!(row["winner_exact_kernel"], "cudnn", "{role} pass {pass}");
            assert_eq!(summary.kernel_alerts, 1, "{role} pass {pass}");
            let eval = |i: usize| row["entries"][i]["record"]["eval"]["failure_flags"].clone();
            assert_eq!((eval(0), eval(1)), (json!([]), json!(["copy_paste_detected"])));
            assert_eq!(row["entries"][1]["ref_comparison"]["candidate_invalid"], true);
            assert!(row["entries"][1]["ranked_s"].is_number());
        }
    }
    let row = kernel_group(&cache, &dir.path().join("filtered"), version);
    assert!(row["winner_exact_kernel"].is_null(), "missing case resurrected a copied winner");
}

#[test]
fn ev027_render_cache_tracks_edit_roles_and_selection() {
    use crate::bench::{runners::{CozyRunner, CozyRunnerConfig}, schema::find_model_spec};

    let dir = tempfile::tempdir().unwrap();
    let cache = BenchCache::open(dir.path().join("cache")).unwrap();
    let (sha, path) = cache.put_blob_bytes(&make_test_png(17), "png").unwrap();
    let model = find_model_spec("flux.3-klein").unwrap();
    let mut case: PromptCase = serde_json::from_value(json!({
        "id":"case", "title":"cache check", "category":"multi_ref",
        "prompt":"synthetic prompt", "ref_paths":[path], "ref_roles":["ref"]
    })).unwrap();
    let runner = CozyRunner::new(CozyRunnerConfig {
        dry_run: true,
        kernel_setting: Some("flash-attention".into()),
        ..Default::default()
    });
    let run = |case: &PromptCase| runner.run_case(&cache, &model, case, "raw", None).unwrap();
    let mut original = run(&case);
    let key = original.cache_key.clone();
    original.status = "ok".into();
    original.metadata.insert("observed_steps".into(), json!(model.default_steps));
    cache.put_record(&original).unwrap();
    assert_eq!(run(&case).status, "ok");
    case.ref_roles[0] = "edit".into();
    let changed = run(&case);
    assert_ne!(key, changed.cache_key);
    assert_eq!(changed.status, "dry_run");
    case.ref_roles[0] = "EDIT".into();
    assert_eq!(changed.cache_key, run(&case).cache_key);
    assert_eq!(changed.ref_sha256s, [sha]);
}

#[test]
fn ev027_missing_image_scores_keep_structural_exact_drift() {
    let dir = tempfile::tempdir().unwrap();
    let cache = BenchCache::open(dir.path()).unwrap();
    let version = "0.30.0-rc.2";
    let reference = kernel_record(&cache, "cudnn", version);
    let valid = BenchEvalScore::default();
    let faceless = BenchEvalScore {
        failure_flags: vec!["missing_face".into()],
        ..Default::default()
    };
    let blank = strassen_media::encode_png_rgb(&[0; 32 * 32 * 3], 32, 32).unwrap();
    let (blank_sha, blank_path) = cache.put_blob_bytes(&blank, "png").unwrap();
    for id in ["flash-attention", "int8-mma"] {
        for blank_output in [false, true] {
            let mut candidate = kernel_record(&cache, id, version);
            if blank_output {
                candidate.output_sha256 = Some(blank_sha.clone());
                candidate.output_blob = Some(blank_path.clone());
            }
            // An exact kernel below the SSIM floor drifted whatever the scores say. A missing
            // score never makes the candidate invalid. The first call measures SSIM, the rest
            // read the structural cache.
            let drift = blank_output && id == "flash-attention";
            for (r, c) in [(None, Some(&faceless)), (Some(&valid), None), (None, None)] {
                let cmp = compute_kernel_ref_comparison(
                    &cache, &reference, &candidate, find_kernel_setting(id), r, c, false,
                )
                .unwrap()
                .unwrap();
                assert_eq!(cmp.ssim == Some(1.0), !blank_output);
                assert!(cmp.ssim.unwrap() < EXACT_KERNEL_MIN_SSIM || !blank_output);
                assert_eq!(cmp.exact_drift_flagged, drift, "{id} {cmp:?}");
                assert_eq!(cmp.incomplete_reason.is_none(), drift, "{id} {cmp:?}");
                assert!(!cmp.candidate_invalid && !cmp.meets_quality_floor);
            }
        }
    }
}
