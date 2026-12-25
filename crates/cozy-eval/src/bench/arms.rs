//! A model's prompt rewriting arms against each other: their averages over the cases every arm finished, and a page of those cases that
//! doesn't say which arm made what.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};

use super::cache::BenchCache;
use super::kept::Kept;
use super::report::{escape_html_text, round4};
use super::schema::{BenchEvalScore, CacheRecord};
use crate::Result;

const LABELS: [&str; 3] = ["Raw", "Official / Native PE", "Qwen-4 PE (Cozy Custom)"];

type Score = fn(&CacheRecord, Option<&BenchEvalScore>) -> Option<f64>;
const SCORES: [(&str, Score); 9] = [
    ("VIEScore, overall (0–10)", |_, score| score?.viescore_o),
    ("VIEScore, follows the prompt (0–10)", |_, score| score?.viescore_sc),
    ("GenEval, items passed", |_, score| score?.geneval),
    ("DPG-Bench", |_, score| score?.dpg),
    ("Exact text", |_, score| score?.ocr_exact),
    ("FaceID", |_, score| score?.face_id),
    ("DINOv2-I", |_, score| score?.dinov2_i),
    ("CLIP-I", |_, score| score?.clip_i),
    ("Rewrite (s)", |rec, _| if rec.arm == "raw" { Some(0.0) } else { rec.rewrite_s }),
];

/// A model's results of one case.
pub(super) struct ArmsCase<'a> {
    pub(super) model: &'a str,
    pub(super) case_id: &'a str,
    pub(super) prompt: &'a str,
    pub(super) refs: Vec<PathBuf>,
    /// Raw, official and qwen4, each if it finished.
    pub(super) arms: [Option<&'a CacheRecord>; 3],
    pub(super) kept: [Option<Kept>; 3],
}

/// One model's cases, by the arms it has results of. A case counts once every one of them finished it, from the same words, pictures and
/// seed: what one arm failed says nothing of the others.
struct Compared<'a, 'c> {
    model: &'a str,
    arms: Vec<usize>,
    finished: Vec<usize>,
    cases: Vec<&'c ArmsCase<'a>>,
}

fn compared<'a, 'c>(cases: &'c [ArmsCase<'a>]) -> Vec<Compared<'a, 'c>> {
    let mut models: BTreeMap<&str, Vec<&ArmsCase<'a>>> = BTreeMap::new();
    for case in cases {
        models.entry(case.model).or_default().push(case);
    }
    let asked = |rec: &'a CacheRecord| (&rec.prompt_original, rec.seed, &rec.ref_sha256s);
    models
        .into_iter()
        .filter_map(|(model, mut cases)| {
            let count = |arm: usize| cases.iter().filter(|case| case.arms[arm].is_some()).count();
            let (arms, finished): (Vec<usize>, Vec<usize>) = (0..LABELS.len()).map(|arm| (arm, count(arm))).filter(|(_, n)| *n > 0).unzip();
            if arms.len() < 2 {
                return None;
            }
            cases.retain(|case| {
                let first = case.arms[arms[0]].map(asked);
                first.is_some() && arms.iter().all(|&arm| case.arms[arm].map(asked) == first)
            });
            Some(Compared { model, arms, finished, cases })
        })
        .collect()
}

/// Each score's average per arm, over the cases it was given for every arm, and how many those are. Then in how many cases a rewrite lost
/// something, of those with something to keep.
pub(super) fn averages(cases: &[ArmsCase<'_>], scores: &BTreeMap<String, BenchEvalScore>) -> Vec<Value> {
    let sums = |of: &Compared<'_, '_>, value: &dyn Fn(&ArmsCase<'_>, usize) -> Option<f64>| {
        let rows: Vec<Vec<f64>> = of.cases.iter().filter_map(|&case| of.arms.iter().map(|&arm| value(case, arm)).collect()).collect();
        let sum = |at: usize| rows.iter().map(|row| row[at]).sum::<f64>();
        (!rows.is_empty()).then(|| (rows.len(), (0..of.arms.len()).map(sum).collect::<Vec<f64>>()))
    };
    let lost = |case: &ArmsCase<'_>, arm: usize| match &case.kept[arm] {
        _ if arm == 0 => Some(0.0),
        Some(kept) if kept.asked > 0 => Some(if kept.lost.is_empty() { 0.0 } else { 1.0 }),
        _ => None,
    };
    compared(cases)
        .iter()
        .map(|of| {
            let mean = |(name, score): &(&str, Score)| {
                let value = |case: &ArmsCase<'_>, arm: usize| case.arms[arm].and_then(|rec| score(rec, scores.get(&rec.cache_key))).filter(|value| value.is_finite());
                let (cases, sums) = sums(of, &value)?;
                let means: Vec<f64> = sums.iter().map(|sum| round4(sum / cases as f64)).collect();
                Some(json!({"name": name, "cases": cases, "means": means}))
            };
            let mut given: Vec<Value> = SCORES.iter().filter_map(mean).collect();
            given.extend(sums(of, &lost).map(|(cases, sums)| json!({"name": "Rewrites that lost something", "cases": cases, "counts": sums})));
            let none: Vec<&str> = (0..LABELS.len()).filter(|arm| !of.arms.contains(arm)).map(|arm| LABELS[arm]).collect();
            let arms: Vec<Value> = of.arms.iter().zip(&of.finished).map(|(&arm, finished)| json!({"label": LABELS[arm], "finished": finished})).collect();
            json!({"model": of.model, "cases": of.cases.len(), "arms": arms, "none": none, "scores": given})
        })
        .collect()
}

/// Writes `<out_dir>/blind/`: each compared case under a number, its arms' results under letters, in the order of their content's hash.
/// Which is which is only in `<out_dir>/blind-key.json`, outside that folder.
pub(super) fn write_blind(cache: &BenchCache, out_dir: &Path, cases: &[ArmsCase<'_>]) -> Result<usize> {
    let dir = out_dir.join("blind");
    fs::create_dir_all(&dir)?;
    let put = |from: &Path, name: String| -> Result<String> {
        let ending = from.extension().unwrap_or_default().to_string_lossy();
        let name = format!("{name}.{ending}");
        fs::copy(from, dir.join(&name))?;
        Ok(match &*ending {
            "mp4" | "webm" => format!("<video controls loop src=\"{name}\"></video>"),
            _ => format!("<a href=\"{name}\"><img src=\"{name}\" loading=\"lazy\"></a>"),
        })
    };
    let (mut key, mut body) = (Vec::new(), String::new());
    for of in compared(cases) {
        for case in of.cases {
            let number = key.len() + 1;
            let mut results: Vec<&CacheRecord> = case.arms.iter().flatten().copied().collect();
            results.sort_by(|a, b| a.output_sha256.cmp(&b.output_sha256));
            let (mut letters, mut refs, mut shown) = (Map::new(), String::new(), String::new());
            for (at, path) in case.refs.iter().enumerate() {
                refs += &put(path, format!("{number:04}-given-{}", at + 1))?;
            }
            for (letter, rec) in ('A'..).zip(results) {
                let result = put(&cache.blob_abs_path(rec.output_blob.as_deref().unwrap_or_default()), format!("{number:04}-{letter}"))?;
                let _ = write!(shown, "<figure><figcaption>{letter}</figcaption>{result}</figure>");
                letters.insert(letter.to_string(), json!(rec.arm));
            }
            let _ = writeln!(
                body,
                "<section><h2>{number}</h2><p>{}</p><div class=\"given\">{refs}</div><div class=\"results\">{shown}</div></section>",
                escape_html_text(case.prompt)
            );
            key.push(json!({"case": number, "model": case.model, "case_id": case.case_id, "arms": letters}));
        }
    }
    fs::write(dir.join("index.html"), BLIND_PAGE.replace("__CASES__", &body))?;
    fs::write(out_dir.join("blind-key.json"), serde_json::to_string_pretty(&key)? + "\n")?;
    Ok(key.len())
}

const BLIND_PAGE: &str = r#"<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width">
<title>Which is best?</title>
<style>
  body { margin: 0 auto; max-width: 1600px; padding: 24px; background: #0f1115; color: #e6e8ec; font: 15px/1.5 system-ui, sans-serif; }
  section { border-top: 1px solid #2a2f3a; padding: 12px 0 28px; }
  p { max-width: 90ch; white-space: pre-wrap; }
  .given img { height: 160px; margin-right: 8px; }
  .results { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 12px; }
  figure { margin: 0; }
  figcaption { font-weight: 700; }
  .results img, .results video { width: 100%; }
</style>
<h1>Which is best?</h1>
__CASES__</html>
"#;
