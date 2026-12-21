use super::*;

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
    let backend = CozyLlamaJudge::from_cozy_run("cozy", "machine", "qwen3.6/ask", ".");
    let mut scorers = BenchScorers::none();
    scorers.vlm_judge = Some(VieScoreJudge::new(backend.clone()));
    let first = scorers.judge_tag();
    scorers.vlm_judge =
        Some(VieScoreJudge::new(backend).with_preset(VlmRubricPreset::VlmAestheticRubric));
    assert_ne!(first, scorers.judge_tag());
}

#[test]
fn ev027_failed_requested_judge_leaves_no_cache_hit() {
    let tmp = tempfile::tempdir().unwrap();
    let cache = BenchCache::open(tmp.path()).unwrap();
    let rec = kernel_record(&cache, "cudnn", "0.30.0-rc.1");
    let mut scorers = BenchScorers::none();
    // Invalid target fails before any launch. No process or model is needed.
    let backend = CozyLlamaJudge::from_cozy_run(
        tmp.path().join("absent"),
        "machine",
        "invalid/target/format",
        tmp.path(),
    )
    .with_max_retries(1);
    scorers.vlm_judge = Some(VieScoreJudge::new(backend));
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
