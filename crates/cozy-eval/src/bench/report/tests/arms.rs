use sha2::{Digest as _, Sha256};

use super::*;
use crate::bench::schema::load_prompt_suite;
use crate::metrics::vlm_judge::VlmRequest;

/// Finds what was asked for in every picture but the raw arm's dark ones, where it only answers the first of DPG-Bench's questions with yes.
struct Judge;

impl VlmJudgeBackend for Judge {
    fn name(&self) -> &str {
        "scripted"
    }

    fn complete(&self, asked: &VlmRequest) -> Result<String> {
        let found = asked.images.last().unwrap().image.data[0] > 100;
        Ok(match &asked.prompt {
            asks if asks.contains("GenEval") => json!({"results": [{"index": 0, "passed": found}]}),
            asks if asks.contains("DPG-Bench") => json!({"answers": {"q1": true, "q2": found}}),
            _ => json!({"SC": 8, "PQ": 8, "copy_paste_detected": false, "rationale": "fine"}),
        }
        .to_string())
    }
}

#[test]
fn a_public_datasets_arms_are_graded_averaged_and_shown_blind() {
    let tmp = tempfile::tempdir().unwrap();
    let manifest = tmp.path().join("manifest.json");
    let item = |id: &str, asks: &str, questions: Value| {
        let mut item = json!({"id": id, "track": "t2i", "category": "single_object", "prompt": format!("a photo of {id}"), "prompt_plain": format!("a photo of {id}")});
        item[asks] = questions;
        item
    };
    let bench = || json!([{"type": "single_object", "object": "bench"}]);
    let questions = json!([{"id": "q1", "question": "Is there a man?", "parent_ids": []}, {"id": "q2", "question": "Is he tall?", "parent_ids": ["q1"]}]);
    let mut man = item("a man", "dpg_questions", questions);
    man["prompt"] = json!("a photo of a man with a sign \"HI\"");
    man["prompt_plain"] = man["prompt"].clone();
    let items = [item("a bench", "geneval_constraints", bench()), man, item("a second bench", "geneval_constraints", bench())];
    fs::write(&manifest, json!({"schema_version": 1, "suite_name": "geneval", "items": items}).to_string()).unwrap();
    let cases = load_prompt_suite(&manifest).unwrap();
    let models = default_model_specs();
    let runs = |model: &str| models.iter().find(|spec| spec.id == model).unwrap().supports_case(&cases[0]);
    assert!(runs("qwen-image-2") && !runs("minimax-h3"));

    let cache = BenchCache::open(tmp.path().join("cache")).unwrap();
    for (at, case) in cases.iter().enumerate() {
        for (arm, shade, rewrite_s) in [("raw", 10, None), ("official", 120, Some(2.0)), ("qwen4", 220, Some(4.0))] {
            let mut rec = base_record(&format!("cozy-{at}-{arm}"), &case.id, "0.30.0-rc.1");
            let (sha, blob) = cache.put_blob_bytes(&make_test_png(shade + at as u8), "png").unwrap();
            (rec.model, rec.arm, rec.rewrite_s) = ("qwen-image-2".into(), arm.into(), rewrite_s);
            rec.prompt_original = case.prompt.clone();
            rec.prompt_sent = if arm == "qwen4" { "A tall man, photographed.".into() } else { case.prompt.clone() };
            (rec.output_sha256, rec.output_blob) = (Some(sha), Some(blob));
            if (at, arm) == (2, "official") {
                (rec.status, rec.output_sha256, rec.output_blob) = ("failed".into(), None, None);
            }
            cache.put_record(&rec).unwrap();
            if at == 0 {
                (rec.cache_key, rec.case_id) = (format!("other-{arm}"), "another dataset's".into());
                cache.put_record(&rec).unwrap();
                (rec.cache_key, rec.case_id, rec.status) = (format!("a-failed-try-{arm}"), case.id.clone(), "failed".into());
                cache.put_record(&rec).unwrap();
            }
        }
    }

    let out = tmp.path().join("report");
    let cfg = BenchReportConfig { blind: true, cases, ..BenchReportConfig::default() };
    let summary = generate_report(&cache, &out, &cfg, &BenchScorers::new(Some(VieScoreJudge::new(Box::new(Judge))))).unwrap();
    let data: Value = serde_json::from_str(&fs::read_to_string(summary.data_json).unwrap()).unwrap();
    let averages = &data["arm_averages"][0];
    assert_eq!(averages["cases"], 2, "neither one an arm failed nor another dataset's: {averages}");
    assert_eq!(averages["arms"].as_array().unwrap().iter().map(|arm| arm["finished"].as_u64().unwrap()).collect::<Vec<_>>(), [3, 2, 3]);
    let score = |name: &str| averages["scores"].as_array().unwrap().iter().find(|score| score["name"] == name).unwrap();
    assert_eq!((&score("GenEval, items passed")["means"], &score("GenEval, items passed")["cases"]), (&json!([0.0, 1.0, 1.0]), &json!(1)));
    assert_eq!((&score("DPG-Bench")["means"], &score("DPG-Bench")["cases"]), (&json!([0.5, 1.0, 1.0]), &json!(1)));
    assert_eq!((&score("Rewrite (s)")["means"], &score("Rewrite (s)")["cases"]), (&json!([0.0, 2.0, 4.0]), &json!(2)));

    let lost = score("Rewrites that lost something");
    assert_eq!((&lost["counts"], &lost["cases"]), (&json!([0.0, 0.0, 1.0]), &json!(1)), "only the sign had to be kept");
    let row = data["reg_rows"].as_array().unwrap().iter().find(|row| row["case_id"] == "a man").unwrap();
    assert_eq!((&row["official_kept"], &row["qwen4_kept"]), (&json!({"asked": 1, "lost": []}), &json!({"asked": 1, "lost": ["\"HI\""]})));

    let page = fs::read_to_string(out.join("blind/index.html")).unwrap();
    assert!(page.contains("a photo of a man") && !page.contains("a second bench"));
    for told in ["raw", "official", "qwen", "Qwen", "PE", "GenEval"] {
        assert!(!page.contains(told), "the page names `{told}`");
    }
    let mut files: Vec<String> = fs::read_dir(out.join("blind")).unwrap().map(|file| file.unwrap().file_name().into_string().unwrap()).collect();
    files.sort();
    assert_eq!(files, ["0001-A.png", "0001-B.png", "0001-C.png", "0002-A.png", "0002-B.png", "0002-C.png", "index.html"]);
    let key: Value = serde_json::from_str(&fs::read_to_string(out.join("blind-key.json")).unwrap()).unwrap();
    let records = cache.list_records("cozy").unwrap();
    for case in key.as_array().unwrap() {
        for (letter, arm) in case["arms"].as_object().unwrap() {
            let shown = fs::read(out.join(format!("blind/{:04}-{letter}.png", case["case"].as_u64().unwrap()))).unwrap();
            let rec = records.iter().find(|rec| rec.case_id == case["case_id"] && rec.arm == *arm).unwrap();
            assert_eq!(rec.output_sha256, Some(hex::encode(Sha256::digest(shown))));
        }
    }
}
