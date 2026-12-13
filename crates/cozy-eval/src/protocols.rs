//! Official canonical benchmark protocol graders & aggregators (`--protocol` on `cozy-eval score`).
//!
//! Zero-Python, deterministic pure-Rust implementations of:
//! 1. **DPG-Bench** VQA Dependency Graph (`--protocol dpg`): official ancestor-zeroing propagation
//!    rule (if any parent question answers `No`, all descendant questions automatically score `0.0`),
//!    with cycle-safe fixpoint convergence and flat `vqa_questions` fallback.
//! 2. **OCR Exact-Text Verifier** (`--protocol ocr` / auto-enabled when `expected_text` is present):
//!    VLM verbatim text transcription + pure-Rust Unicode Levenshtein similarity and exact word-match
//!    accuracy, with automatic quoted-string extraction for `text_rendering` / `text_edit` items.
//! 3. **GenEval** Structured Constraint Grader (`--protocol geneval`): structured VLM verification
//!    over `SingleObject`, `TwoObject`, `Counting`, `Colors`, `Position`, `ColorAttr` with official
//!    strict-AND item scoring (`1.0` only if all constraints pass) and per-category breakdown.
//! 4. **GEdit-Bench** Official Aggregator (`--protocol gedit`): per-edit-category `G_SC`, `G_PQ`,
//!    `G_O = sqrt(G_SC * G_PQ)` and overall mean.
//! 5. **VBench-2.0** Official 5-Pillar Rollup (`--protocol vbench2`): `Human Fidelity`,
//!    `Controllability`, `Creativity`, `Physics`, and `Commonsense` combining native temporal,
//!    motion, flicker, subject, FaceID, audio metrics, and VLM dimension scores.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use strassen_media::RgbImage;

use crate::manifest::{DpgQuestion, EvalItem, EvalTrack, GenEvalConstraint};
use crate::metrics::vlm_judge::{
    DEFAULT_VLM_MAX_TOKENS, VlmImage, VlmJudgeBackend, VlmRequest, collect_json_candidates,
    resize_for_vlm, strip_think_blocks, truncate_chars,
};
use crate::validity::{FailureFlag, ItemEvalScore};
use crate::{EvalError, Result};

/// Official GEdit-Bench edit categories.
pub const GEDIT_OFFICIAL_CATEGORIES: &[&str] = &[
    "background_replace",
    "object_add",
    "object_remove",
    "outfit_change",
    "relighting",
    "style_transfer",
    "text_edit",
];

/// Canonical benchmark protocol mode enabled via `--protocol` on `cozy-eval score`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EvalProtocolMode {
    /// DPG-Bench VQA dependency-graph evaluation.
    Dpg,
    /// OCR verbatim text extraction + Levenshtein / exact-word accuracy.
    Ocr,
    /// GenEval structured constraint strict-AND evaluation.
    GenEval,
    /// GEdit-Bench per-category `G_SC`, `G_PQ`, `G_O = sqrt(G_SC * G_PQ)` aggregation.
    GEdit,
    /// VBench-2.0 5-pillar video quality rollup.
    VBench2,
}

impl EvalProtocolMode {
    /// Canonical lowercase CLI slug.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Dpg => "dpg",
            Self::Ocr => "ocr",
            Self::GenEval => "geneval",
            Self::GEdit => "gedit",
            Self::VBench2 => "vbench2",
        }
    }

    /// All supported canonical protocol modes in stable order.
    pub fn all() -> &'static [Self] {
        &[
            Self::Dpg,
            Self::Ocr,
            Self::GenEval,
            Self::GEdit,
            Self::VBench2,
        ]
    }
}

impl fmt::Display for EvalProtocolMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for EvalProtocolMode {
    type Err = EvalError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "dpg" | "dpg-bench" | "dpg_bench" => Ok(Self::Dpg),
            "ocr" | "text" | "ocr-exact" => Ok(Self::Ocr),
            "geneval" | "gen-eval" | "gen_eval" => Ok(Self::GenEval),
            "gedit" | "gedit-bench" | "gedit_bench" => Ok(Self::GEdit),
            "vbench2" | "vbench-2" | "vbench-2.0" | "vbench_2" => Ok(Self::VBench2),
            other => Err(EvalError::Config(format!(
                "unknown --protocol `{other}` (expected: dpg, ocr, geneval, gedit, vbench2, all)"
            ))),
        }
    }
}

/// Parse a comma-separated `--protocol` list (supporting `"all"`).
pub fn parse_protocol_modes(csv: &str) -> Result<Vec<EvalProtocolMode>> {
    let mut out = Vec::new();
    for token in csv.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        if token.eq_ignore_ascii_case("all") {
            for &m in EvalProtocolMode::all() {
                if !out.contains(&m) {
                    out.push(m);
                }
            }
            continue;
        }
        let mode: EvalProtocolMode = token.parse()?;
        if !out.contains(&mode) {
            out.push(mode);
        }
    }
    if out.is_empty() {
        return Err(EvalError::Config(
            "--protocol must specify at least one protocol (dpg, ocr, geneval, gedit, vbench2, all)"
                .into(),
        ));
    }
    Ok(out)
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn mean_opt(values: &[f64]) -> Option<f64> {
    let finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        None
    } else {
        Some(round4(finite.iter().sum::<f64>() / (finite.len() as f64)))
    }
}

fn parse_bool_like(val: &Value) -> Option<bool> {
    match val {
        Value::Bool(b) => Some(*b),
        Value::Number(n) => n.as_i64().map(|i| i != 0),
        Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
            "yes" | "true" | "1" | "pass" | "passed" | "y" => Some(true),
            "no" | "false" | "0" | "fail" | "failed" | "n" => Some(false),
            _ => None,
        },
        _ => None,
    }
}

// ============================================================================
// 1. DPG-Bench VQA Dependency Graph (`--protocol dpg`)
// ============================================================================

/// Per-node verdict in a DPG-Bench VQA dependency graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DpgNodeResult {
    pub id: String,
    pub question: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parent_ids: Vec<String>,
    pub raw_answer: bool,
    pub effective_score: f64,
    pub zeroed_by_parent: bool,
}

/// Complete DPG-Bench dependency-graph result for one evaluated item.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DpgItemResult {
    /// Official DPG-Bench item score: mean of `effective_score` across all graph nodes in `[0, 1]`.
    pub item_score: f64,
    /// Unpropagated raw VLM `Yes` rate across all graph nodes in `[0, 1]`.
    pub raw_yes_rate: f64,
    pub nodes_total: usize,
    pub nodes_passed: usize,
    pub nodes_zeroed_by_parent: usize,
    pub nodes: Vec<DpgNodeResult>,
}

/// Model-level DPG-Bench protocol summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DpgProtocolSummary {
    pub model: String,
    pub items_evaluated: usize,
    pub mean_score: f64,
    pub mean_raw_yes_rate: f64,
    pub total_nodes: usize,
    pub total_zeroed_by_parent: usize,
}

/// Resolve normalized DPG-Bench graph questions for `item`.
///
/// Uses `item.dpg_questions` (assigning deterministic fallback IDs `"q1"`, `"q2"`, ... when
/// `id` is empty), or falls back to `item.vqa_questions` as flat root questions when
/// `dpg_questions` is empty.
pub fn resolve_dpg_questions(item: &EvalItem) -> Vec<DpgQuestion> {
    if !item.dpg_questions.is_empty() {
        return item
            .dpg_questions
            .iter()
            .enumerate()
            .map(|(idx, q)| {
                let id = if q.id.trim().is_empty() {
                    format!("q{}", idx + 1)
                } else {
                    q.id.trim().to_owned()
                };
                DpgQuestion {
                    id,
                    question: q.question.clone(),
                    parent_ids: q.parent_ids.clone(),
                    expected: q.expected.clone(),
                }
            })
            .collect();
    }
    item.vqa_questions
        .iter()
        .enumerate()
        .filter(|(_, q)| !q.trim().is_empty())
        .map(|(idx, q)| DpgQuestion {
            id: format!("q{}", idx + 1),
            question: q.trim().to_owned(),
            parent_ids: Vec::new(),
            expected: None,
        })
        .collect()
}

/// Evaluate the official DPG-Bench VQA dependency graph over `questions` and raw VLM `Yes`/`No`
/// answers.
///
/// Official DPG-Bench rule: if ANY parent (or transitive ancestor) question answers `No` (`false`),
/// all descendant questions automatically score `0.0` regardless of their own raw VLM answer.
///
/// Uses a non-recursive iterative fixpoint solver bounded by `questions.len()` iterations, making
/// it 100% cycle-safe (cycles and self-loops terminate deterministically without stack overflow).
pub fn evaluate_dpg_dependency_graph(
    questions: &[DpgQuestion],
    raw_answers: &BTreeMap<String, bool>,
) -> DpgItemResult {
    if questions.is_empty() {
        return DpgItemResult {
            item_score: 0.0,
            raw_yes_rate: 0.0,
            nodes_total: 0,
            nodes_passed: 0,
            nodes_zeroed_by_parent: 0,
            nodes: Vec::new(),
        };
    }

    let ids: Vec<String> = questions
        .iter()
        .enumerate()
        .map(|(idx, q)| {
            if q.id.trim().is_empty() {
                format!("q{}", idx + 1)
            } else {
                q.id.trim().to_owned()
            }
        })
        .collect();

    let id_to_idx: BTreeMap<&str, usize> = ids
        .iter()
        .enumerate()
        .map(|(i, id)| (id.as_str(), i))
        .collect();

    let raw_flags: Vec<bool> = ids
        .iter()
        .map(|id| raw_answers.get(id).copied().unwrap_or(false))
        .collect();

    // Iterative monotonic fixpoint propagation (at most N passes; handles arbitrary cycles safely).
    let mut effective = raw_flags.clone();
    let n = questions.len();
    for _ in 0..n {
        let mut changed = false;
        for (i, q) in questions.iter().enumerate() {
            if !effective[i] {
                continue;
            }
            let parent_failed = q.parent_ids.iter().any(|pid| {
                id_to_idx
                    .get(pid.trim())
                    .is_some_and(|&p_idx| !effective[p_idx])
            });
            if parent_failed {
                effective[i] = false;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut nodes = Vec::with_capacity(n);
    let mut raw_yes = 0usize;
    let mut passed = 0usize;
    let mut zeroed_by_parent = 0usize;

    for (i, q) in questions.iter().enumerate() {
        if raw_flags[i] {
            raw_yes += 1;
        }
        if effective[i] {
            passed += 1;
        }
        let zeroed = raw_flags[i] && !effective[i];
        if zeroed {
            zeroed_by_parent += 1;
        }
        nodes.push(DpgNodeResult {
            id: ids[i].clone(),
            question: q.question.clone(),
            parent_ids: q.parent_ids.clone(),
            raw_answer: raw_flags[i],
            effective_score: if effective[i] { 1.0 } else { 0.0 },
            zeroed_by_parent: zeroed,
        });
    }

    DpgItemResult {
        item_score: round4((passed as f64) / (n as f64)),
        raw_yes_rate: round4((raw_yes as f64) / (n as f64)),
        nodes_total: n,
        nodes_passed: passed,
        nodes_zeroed_by_parent: zeroed_by_parent,
        nodes,
    }
}

/// Build the structured VLM prompt for DPG-Bench VQA dependency-graph verification.
pub fn build_dpg_vqa_prompt(item: &EvalItem, questions: &[DpgQuestion]) -> String {
    let mut list = String::new();
    for (idx, q) in questions.iter().enumerate() {
        let id = if q.id.trim().is_empty() {
            format!("q{}", idx + 1)
        } else {
            q.id.trim().to_owned()
        };
        list.push_str(&format!("  - \"{id}\": {}\n", q.question));
    }
    format!(
        "You are an exact visual question answering (VQA) grader for DPG-Bench.\n\
         Inspect the generated image carefully against the prompt and answer EVERY binary Yes/No question below.\n\
         Prompt: {}\n\n\
         Questions:\n{list}\n\
         Respond ONLY with a valid JSON object mapping every question id to true (Yes) or false (No):\n\
         {{\"answers\": {{\"q1\": true, \"q2\": false}}}}",
        item.effective_prompt_plain()
    )
}

/// Parse a VLM DPG-Bench VQA response into a map of `question_id -> bool`.
pub fn parse_dpg_vqa_response(raw: &str, questions: &[DpgQuestion]) -> Result<BTreeMap<String, bool>> {
    let cleaned = strip_think_blocks(raw);
    let candidates = collect_json_candidates(&cleaned);
    if candidates.is_empty() {
        return Err(EvalError::Judge(format!(
            "DPG VQA response contained no JSON object: {}",
            truncate_chars(&cleaned, 240)
        )));
    }
    let ids: Vec<String> = questions
        .iter()
        .enumerate()
        .map(|(i, q)| {
            if q.id.trim().is_empty() {
                format!("q{}", i + 1)
            } else {
                q.id.trim().to_owned()
            }
        })
        .collect();

    for candidate in candidates {
        let Ok(val) = serde_json::from_str::<Value>(candidate) else {
            continue;
        };
        let Some(obj) = val.as_object() else {
            continue;
        };

        // Case 1: {"answers": {"q1": true, ...}} or flat {"q1": true, ...}
        let ans_map = obj
            .get("answers")
            .and_then(Value::as_object)
            .unwrap_or(obj);
        let mut parsed = BTreeMap::new();
        for id in &ids {
            if let Some(v) = ans_map.get(id)
                && let Some(b) = parse_bool_like(v)
            {
                parsed.insert(id.clone(), b);
            }
        }
        if !parsed.is_empty() {
            return Ok(parsed);
        }

        // Case 2: {"answers": [true, false, ...]}
        if let Some(arr) = obj.get("answers").and_then(Value::as_array)
            && arr.len() == ids.len()
        {
            for (id, v) in ids.iter().zip(arr.iter()) {
                if let Some(b) = parse_bool_like(v) {
                    parsed.insert(id.clone(), b);
                }
            }
            if parsed.len() == ids.len() {
                return Ok(parsed);
            }
        }
    }

    Err(EvalError::Judge(format!(
        "DPG VQA response missing valid boolean answers for expected question IDs: {}",
        truncate_chars(&cleaned, 240)
    )))
}

/// Run DPG-Bench VQA dependency-graph grading for one item using `backend`.
/// Returns `Ok(None)` when `item` has neither `dpg_questions` nor `vqa_questions`.
pub fn grade_dpg_item<B: VlmJudgeBackend>(
    backend: &B,
    item: &EvalItem,
    output: &RgbImage,
    max_side: usize,
) -> Result<Option<DpgItemResult>> {
    let questions = resolve_dpg_questions(item);
    if questions.is_empty() {
        return Ok(None);
    }
    let req = VlmRequest {
        prompt: build_dpg_vqa_prompt(item, &questions),
        images: vec![VlmImage {
            id: "output".to_owned(),
            image: resize_for_vlm(output, max_side)?,
        }],
        videos: Vec::new(),
        max_tokens: DEFAULT_VLM_MAX_TOKENS.max(768),
        temperature: 0.0,
        seed: 0,
    };
    let raw = backend.complete(&req)?;
    let answers = parse_dpg_vqa_response(&raw, &questions)?;
    Ok(Some(evaluate_dpg_dependency_graph(&questions, &answers)))
}

/// Aggregate per-model DPG-Bench protocol results from evaluated item rows.
pub fn aggregate_dpg_protocol(
    items: &[ItemEvalScore],
    models: &[String],
) -> BTreeMap<String, DpgProtocolSummary> {
    let mut out = BTreeMap::new();
    for model in models {
        let dpgs: Vec<&DpgItemResult> = items
            .iter()
            .filter(|r| &r.model == model && r.status == "ok")
            .filter_map(|r| r.dpg.as_ref())
            .collect();
        if dpgs.is_empty() {
            continue;
        }
        let n = dpgs.len();
        let mean_score = round4(dpgs.iter().map(|d| d.item_score).sum::<f64>() / (n as f64));
        let mean_raw_yes_rate =
            round4(dpgs.iter().map(|d| d.raw_yes_rate).sum::<f64>() / (n as f64));
        let total_nodes = dpgs.iter().map(|d| d.nodes_total).sum();
        let total_zeroed_by_parent = dpgs.iter().map(|d| d.nodes_zeroed_by_parent).sum();
        out.insert(
            model.clone(),
            DpgProtocolSummary {
                model: model.clone(),
                items_evaluated: n,
                mean_score,
                mean_raw_yes_rate,
                total_nodes,
                total_zeroed_by_parent,
            },
        );
    }
    out
}

// ============================================================================
// 2. OCR Exact-Text Verifier (`--protocol ocr` / auto when `expected_text` present)
// ============================================================================

/// Per-target OCR verification breakdown.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OcrTargetScore {
    pub expected: String,
    pub best_match: String,
    pub edit_distance: usize,
    pub normalized_levenshtein: f64,
    pub exact_match: bool,
}

/// Complete OCR exact-text verification result for one evaluated item.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OcrItemResult {
    pub expected_targets: Vec<String>,
    pub extracted_text: String,
    /// Mean normalized Levenshtein similarity across expected targets in `[0.0, 1.0]`.
    pub normalized_levenshtein: f64,
    /// Fraction of expected targets matched verbatim (case-insensitive, normalized whitespace).
    pub exact_match_accuracy: f64,
    /// Exact word-level recall accuracy across all expected words (multiset-aware) in `[0.0, 1.0]`.
    pub word_accuracy: f64,
    pub per_target: Vec<OcrTargetScore>,
}

/// Model-level OCR protocol summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OcrProtocolSummary {
    pub model: String,
    pub items_evaluated: usize,
    pub mean_normalized_levenshtein: f64,
    pub mean_exact_match_accuracy: f64,
    pub mean_word_accuracy: f64,
}

/// Normalize text for OCR comparison: Unicode lowercase and collapse whitespace runs to single
/// ASCII space.
pub fn normalize_ocr_text(s: &str) -> String {
    s.split_whitespace()
        .map(str::to_lowercase)
        .collect::<Vec<_>>()
        .join(" ")
}

/// Compute exact Unicode scalar (`char`) Levenshtein edit distance between `a` and `b`.
pub fn levenshtein_distance(a: &str, b: &str) -> usize {
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    if a_chars.is_empty() {
        return b_chars.len();
    }
    if b_chars.is_empty() {
        return a_chars.len();
    }
    // Ensure `b_chars` is the shorter row for O(min(|a|, |b|)) space.
    let (long, short) = if a_chars.len() >= b_chars.len() {
        (&a_chars, &b_chars)
    } else {
        (&b_chars, &a_chars)
    };
    let m = short.len();
    let mut prev: Vec<usize> = (0..=m).collect();
    let mut curr = vec![0usize; m + 1];

    for (i, &ac) in long.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &bc) in short.iter().enumerate() {
            let cost = usize::from(ac != bc);
            let del = prev[j + 1] + 1;
            let ins = curr[j] + 1;
            let sub = prev[j] + cost;
            curr[j + 1] = del.min(ins).min(sub);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[m]
}

/// Pure-Rust normalized Levenshtein similarity (`1.0 - edit_dist / max_len`) after case-insensitive
/// whitespace normalization. Returns `1.0` when both strings normalize to empty.
pub fn normalized_levenshtein_similarity(expected: &str, observed: &str) -> f64 {
    let a = normalize_ocr_text(expected);
    let b = normalize_ocr_text(observed);
    let max_len = a.chars().count().max(b.chars().count());
    if max_len == 0 {
        return 1.0;
    }
    let dist = levenshtein_distance(&a, &b);
    round4((1.0 - (dist as f64) / (max_len as f64)).clamp(0.0, 1.0))
}

/// Extract quoted text targets from a prompt (supports `"..."`, curly `“...”`, and single-quoted
/// `'...'` phrases while ignoring English contractions such as `don't` or `dog's`).
pub fn extract_quoted_text(prompt: &str) -> Vec<String> {
    let mut out = Vec::new();
    let chars: Vec<char> = prompt.chars().collect();
    let n = chars.len();
    let mut i = 0usize;

    while i < n {
        let ch = chars[i];
        let close = match ch {
            '"' => Some('"'),
            '“' => Some('”'),
            '\'' => {
                // Skip apostrophes inside contractions/possessives (`don't`, `Bob's`).
                let prev_alnum = i > 0 && chars[i - 1].is_alphanumeric();
                if prev_alnum { None } else { Some('\'') }
            }
            _ => None,
        };
        if let Some(closing) = close {
            let mut j = i + 1;
            let mut found = None;
            while j < n {
                if chars[j] == closing {
                    if closing == '\''
                        && j + 1 < n
                        && chars[j + 1].is_alphanumeric()
                        && chars[j - 1].is_alphanumeric()
                    {
                        j += 1;
                        continue;
                    }
                    found = Some(j);
                    break;
                }
                j += 1;
            }
            if let Some(end) = found {
                let candidate: String = chars[i + 1..end].iter().collect();
                let trimmed = candidate.trim();
                if !trimmed.is_empty() && !out.iter().any(|x| x == trimmed) {
                    out.push(trimmed.to_owned());
                }
                i = end + 1;
                continue;
            }
        }
        i += 1;
    }
    out
}

/// Resolve expected OCR strings for `item`: uses `item.expected_text` when present, or auto-extracts
/// quoted strings for `text_rendering` / `text_edit` items (or any item when `allow_prompt_extraction`
/// is true under `--protocol ocr`).
pub fn effective_expected_text(item: &EvalItem, allow_prompt_extraction: bool) -> Vec<String> {
    if !item.expected_text.is_empty() {
        return item
            .expected_text
            .iter()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .collect();
    }
    let cat_lower = item.category.to_ascii_lowercase();
    let is_text_item = cat_lower.contains("text_rendering")
        || cat_lower.contains("text_edit")
        || cat_lower.contains("signage")
        || cat_lower == "text";
    if is_text_item || allow_prompt_extraction {
        extract_quoted_text(item.effective_prompt_plain())
    } else {
        Vec::new()
    }
}

/// Score extracted OCR text against `expected_targets` using case-insensitive normalized
/// Levenshtein similarity, exact substring/verbatim match, and multiset exact word accuracy.
pub fn score_ocr_targets(expected_targets: &[String], extracted_text: &str) -> OcrItemResult {
    let obs_norm = normalize_ocr_text(extracted_text);
    let obs_words: Vec<&str> = obs_norm.split_whitespace().collect();

    if expected_targets.is_empty() {
        return OcrItemResult {
            expected_targets: Vec::new(),
            extracted_text: extracted_text.trim().to_owned(),
            normalized_levenshtein: 1.0,
            exact_match_accuracy: 1.0,
            word_accuracy: 1.0,
            per_target: Vec::new(),
        };
    }

    let mut per_target = Vec::with_capacity(expected_targets.len());
    let mut sum_lev = 0.0_f64;
    let mut exact_hits = 0usize;

    // Build multiset of observed words for exact word accuracy.
    let mut obs_word_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for &w in &obs_words {
        *obs_word_counts.entry(w).or_insert(0) += 1;
    }
    let mut total_expected_words = 0usize;
    let mut matched_expected_words = 0usize;

    for target in expected_targets {
        let exp_norm = normalize_ocr_text(target);
        let exp_words: Vec<&str> = exp_norm.split_whitespace().collect();

        for &w in &exp_words {
            total_expected_words += 1;
            if let Some(cnt) = obs_word_counts.get_mut(w)
                && *cnt > 0
            {
                *cnt -= 1;
                matched_expected_words += 1;
            }
        }

        if exp_norm.is_empty() {
            per_target.push(OcrTargetScore {
                expected: target.clone(),
                best_match: String::new(),
                edit_distance: 0,
                normalized_levenshtein: 1.0,
                exact_match: true,
            });
            sum_lev += 1.0;
            exact_hits += 1;
            continue;
        }

        // Exact match check (whole text or clean substring).
        if obs_norm == exp_norm || obs_norm.contains(&exp_norm) {
            per_target.push(OcrTargetScore {
                expected: target.clone(),
                best_match: exp_norm.clone(),
                edit_distance: 0,
                normalized_levenshtein: 1.0,
                exact_match: true,
            });
            sum_lev += 1.0;
            exact_hits += 1;
            continue;
        }

        // Evaluate full observed text and sliding word windows of length `exp_words.len() +/- 1`
        // so unrelated background signage doesn't artificially tank Levenshtein distance.
        let mut best_match = obs_norm.clone();
        let mut best_dist = levenshtein_distance(&exp_norm, &obs_norm);
        let mut best_sim = normalized_levenshtein_similarity(&exp_norm, &obs_norm);

        let k = exp_words.len().max(1);
        let min_win = k.saturating_sub(1).max(1);
        let max_win = (k + 1).min(obs_words.len());
        if !obs_words.is_empty() {
            for win_len in min_win..=max_win {
                for start in 0..=obs_words.len().saturating_sub(win_len) {
                    let window = obs_words[start..start + win_len].join(" ");
                    let dist = levenshtein_distance(&exp_norm, &window);
                    let sim = normalized_levenshtein_similarity(&exp_norm, &window);
                    if sim > best_sim || (sim == best_sim && dist < best_dist) {
                        best_sim = sim;
                        best_dist = dist;
                        best_match = window;
                    }
                }
            }
        }

        sum_lev += best_sim;
        per_target.push(OcrTargetScore {
            expected: target.clone(),
            best_match,
            edit_distance: best_dist,
            normalized_levenshtein: best_sim,
            exact_match: false,
        });
    }

    let n = expected_targets.len() as f64;
    let word_accuracy = if total_expected_words > 0 {
        round4((matched_expected_words as f64) / (total_expected_words as f64))
    } else {
        1.0
    };

    OcrItemResult {
        expected_targets: expected_targets.to_vec(),
        extracted_text: extracted_text.trim().to_owned(),
        normalized_levenshtein: round4(sum_lev / n),
        exact_match_accuracy: round4((exact_hits as f64) / n),
        word_accuracy,
        per_target,
    }
}

/// Build the VLM OCR transcription prompt.
pub fn build_ocr_prompt(_item: &EvalItem) -> String {
    "You are an exact optical character recognition (OCR) transcriber.\n\
     Transcribe ALL visible text in this image verbatim, preserving exact spelling and characters.\n\
     Do NOT auto-correct misspellings, missing letters, or garbled characters — report exactly what is rendered.\n\
     If no legible text appears in the image, return an empty string.\n\n\
     Respond ONLY with a valid JSON object:\n\
     {\"text\": \"<all visible text joined by spaces>\", \"lines\": [\"<line 1>\", \"<line 2>\"]}"
        .to_owned()
}

/// Parse a VLM OCR response JSON (`{"text": "...", "lines": [...]}`), falling back cleanly to
/// trimmed plain text if the VLM replied without JSON.
pub fn parse_ocr_response(raw: &str) -> Result<String> {
    let cleaned = strip_think_blocks(raw);
    for candidate in collect_json_candidates(&cleaned) {
        let Ok(val) = serde_json::from_str::<Value>(candidate) else {
            continue;
        };
        let Some(obj) = val.as_object() else {
            continue;
        };
        if let Some(txt) = obj
            .get("text")
            .or_else(|| obj.get("extracted_text"))
            .or_else(|| obj.get("transcription"))
            .and_then(Value::as_str)
        {
            return Ok(txt.trim().to_owned());
        }
        if let Some(lines) = obj.get("lines").and_then(Value::as_array) {
            let joined = lines
                .iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join(" ");
            return Ok(joined);
        }
    }
    Ok(cleaned)
}

/// Run OCR exact-text verification for one item using `backend`.
/// Returns `Ok(None)` when `item` has no expected OCR targets.
pub fn grade_ocr_item<B: VlmJudgeBackend>(
    backend: &B,
    item: &EvalItem,
    output: &RgbImage,
    allow_prompt_extraction: bool,
    max_side: usize,
) -> Result<Option<OcrItemResult>> {
    let targets = effective_expected_text(item, allow_prompt_extraction);
    if targets.is_empty() {
        return Ok(None);
    }
    let req = VlmRequest {
        prompt: build_ocr_prompt(item),
        images: vec![VlmImage {
            id: "output".to_owned(),
            image: resize_for_vlm(output, max_side.max(1024))?,
        }],
        videos: Vec::new(),
        max_tokens: DEFAULT_VLM_MAX_TOKENS,
        temperature: 0.0,
        seed: 0,
    };
    let raw = backend.complete(&req)?;
    let extracted = parse_ocr_response(&raw)?;
    Ok(Some(score_ocr_targets(&targets, &extracted)))
}

/// Aggregate per-model OCR protocol results from evaluated item rows.
pub fn aggregate_ocr_protocol(
    items: &[ItemEvalScore],
    models: &[String],
) -> BTreeMap<String, OcrProtocolSummary> {
    let mut out = BTreeMap::new();
    for model in models {
        let ocrs: Vec<&OcrItemResult> = items
            .iter()
            .filter(|r| &r.model == model && r.status == "ok")
            .filter_map(|r| r.ocr.as_ref())
            .collect();
        if ocrs.is_empty() {
            continue;
        }
        let n = ocrs.len() as f64;
        out.insert(
            model.clone(),
            OcrProtocolSummary {
                model: model.clone(),
                items_evaluated: ocrs.len(),
                mean_normalized_levenshtein: round4(
                    ocrs.iter().map(|o| o.normalized_levenshtein).sum::<f64>() / n,
                ),
                mean_exact_match_accuracy: round4(
                    ocrs.iter().map(|o| o.exact_match_accuracy).sum::<f64>() / n,
                ),
                mean_word_accuracy: round4(ocrs.iter().map(|o| o.word_accuracy).sum::<f64>() / n),
            },
        );
    }
    out
}

// ============================================================================
// 3. GenEval Structured Constraint Grader (`--protocol geneval`)
// ============================================================================

/// Verification verdict for one structured [`GenEvalConstraint`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GenEvalConstraintResult {
    pub category: String,
    pub description: String,
    pub passed: bool,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub detail: String,
}

/// Official GenEval strict-AND evaluation result for one item.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenEvalItemResult {
    /// Strict-AND pass (`true` only when every constraint on the item passed).
    pub strict_pass: bool,
    /// Official GenEval item score (`1.0` if `strict_pass`, else `0.0`).
    pub item_score: f64,
    /// Fraction of individual constraints satisfied (`passed / total`).
    pub constraint_pass_rate: f64,
    pub constraints: Vec<GenEvalConstraintResult>,
}

/// Per-category accuracy entry in a GenEval summary table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenEvalCategoryStats {
    pub category: String,
    pub total: usize,
    pub passed: usize,
    pub accuracy: f64,
}

/// Model-level GenEval protocol summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenEvalProtocolSummary {
    pub model: String,
    pub items_evaluated: usize,
    /// Official GenEval overall score: unweighted mean of per-category accuracies.
    pub overall_score: f64,
    /// Fraction of evaluated items passing strict-AND across all constraints.
    pub strict_item_pass_rate: f64,
    pub by_category: BTreeMap<String, GenEvalCategoryStats>,
}

/// Compute official GenEval strict-AND score from constraint definitions and per-constraint verdicts.
pub fn evaluate_geneval_results(
    constraints: &[GenEvalConstraint],
    verdicts: &[(bool, String)],
) -> GenEvalItemResult {
    if constraints.is_empty() {
        return GenEvalItemResult {
            strict_pass: false,
            item_score: 0.0,
            constraint_pass_rate: 0.0,
            constraints: Vec::new(),
        };
    }
    let mut results = Vec::with_capacity(constraints.len());
    let mut passed_count = 0usize;
    for (idx, c) in constraints.iter().enumerate() {
        let (passed, detail) = verdicts
            .get(idx)
            .cloned()
            .unwrap_or_else(|| (false, "missing verdict".to_owned()));
        if passed {
            passed_count += 1;
        }
        results.push(GenEvalConstraintResult {
            category: c.category_name().to_owned(),
            description: c.describe(),
            passed,
            detail,
        });
    }
    let strict_pass = passed_count == constraints.len();
    GenEvalItemResult {
        strict_pass,
        item_score: if strict_pass { 1.0 } else { 0.0 },
        constraint_pass_rate: round4((passed_count as f64) / (constraints.len() as f64)),
        constraints: results,
    }
}

/// Build the structured GenEval constraint verification prompt.
pub fn build_geneval_prompt(item: &EvalItem, constraints: &[GenEvalConstraint]) -> String {
    let mut list = String::new();
    for (idx, c) in constraints.iter().enumerate() {
        list.push_str(&format!(
            "  {idx}. [{}] {}\n",
            c.category_name(),
            c.describe()
        ));
    }
    format!(
        "You are a strict GenEval compositional constraint verifier.\n\
         Inspect the generated image carefully and verify EVERY numbered constraint independently.\n\
         Be strict on exact counts, exact colors without bleed, and exact spatial positions.\n\
         Prompt: {}\n\n\
         Constraints:\n{list}\n\
         Respond ONLY with a valid JSON object containing one entry per constraint index:\n\
         {{\"results\": [{{\"index\": 0, \"passed\": true, \"detail\": \"<brief observation>\"}}]}}",
        item.effective_prompt_plain()
    )
}

/// Parse a VLM GenEval verification response into per-constraint `(passed, detail)` tuples.
pub fn parse_geneval_response(
    raw: &str,
    constraints: &[GenEvalConstraint],
) -> Result<Vec<(bool, String)>> {
    let cleaned = strip_think_blocks(raw);
    let candidates = collect_json_candidates(&cleaned);
    if candidates.is_empty() {
        return Err(EvalError::Judge(format!(
            "GenEval response contained no JSON object: {}",
            truncate_chars(&cleaned, 240)
        )));
    }
    let n = constraints.len();
    for candidate in candidates {
        let Ok(val) = serde_json::from_str::<Value>(candidate) else {
            continue;
        };
        let Some(obj) = val.as_object() else {
            continue;
        };
        let Some(arr) = obj
            .get("results")
            .or_else(|| obj.get("constraints"))
            .and_then(Value::as_array)
        else {
            continue;
        };
        let mut out: Vec<Option<(bool, String)>> = vec![None; n];
        for (pos, entry) in arr.iter().enumerate() {
            if let Some(b) = parse_bool_like(entry) {
                if pos < n {
                    out[pos] = Some((b, String::new()));
                }
                continue;
            }
            if let Some(eobj) = entry.as_object() {
                let idx = eobj
                    .get("index")
                    .and_then(Value::as_u64)
                    .map(|v| v as usize)
                    .unwrap_or(pos);
                let passed = eobj
                    .get("passed")
                    .or_else(|| eobj.get("pass"))
                    .or_else(|| eobj.get("satisfied"))
                    .and_then(parse_bool_like);
                if let Some(p) = passed
                    && idx < n
                {
                    let detail = eobj
                        .get("detail")
                        .or_else(|| eobj.get("reason"))
                        .and_then(Value::as_str)
                        .map(|s| truncate_chars(s.trim(), 200))
                        .unwrap_or_default();
                    out[idx] = Some((p, detail));
                }
            }
        }
        if out.iter().all(Option::is_some) {
            return Ok(out.into_iter().map(|x| x.unwrap()).collect());
        }
    }

    Err(EvalError::Judge(format!(
        "GenEval response missing valid boolean results for all {n} constraint(s): {}",
        truncate_chars(&cleaned, 240)
    )))
}

/// Run GenEval structured constraint verification for one item using `backend`.
/// Returns `Ok(None)` when `item.geneval_constraints` is empty.
pub fn grade_geneval_item<B: VlmJudgeBackend>(
    backend: &B,
    item: &EvalItem,
    output: &RgbImage,
    max_side: usize,
) -> Result<Option<GenEvalItemResult>> {
    if item.geneval_constraints.is_empty() {
        return Ok(None);
    }
    let req = VlmRequest {
        prompt: build_geneval_prompt(item, &item.geneval_constraints),
        images: vec![VlmImage {
            id: "output".to_owned(),
            image: resize_for_vlm(output, max_side)?,
        }],
        videos: Vec::new(),
        max_tokens: DEFAULT_VLM_MAX_TOKENS.max(768),
        temperature: 0.0,
        seed: 0,
    };
    let raw = backend.complete(&req)?;
    let verdicts = parse_geneval_response(&raw, &item.geneval_constraints)?;
    Ok(Some(evaluate_geneval_results(
        &item.geneval_constraints,
        &verdicts,
    )))
}

/// Aggregate per-model GenEval strict-AND scores and per-category breakdown.
pub fn aggregate_geneval_protocol(
    items: &[ItemEvalScore],
    models: &[String],
) -> BTreeMap<String, GenEvalProtocolSummary> {
    let mut out = BTreeMap::new();
    for model in models {
        let evals: Vec<&GenEvalItemResult> = items
            .iter()
            .filter(|r| &r.model == model && r.status == "ok")
            .filter_map(|r| r.geneval.as_ref())
            .collect();
        if evals.is_empty() {
            continue;
        }
        let mut cat_counts: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        let mut items_passed = 0usize;
        for ge in &evals {
            if ge.strict_pass {
                items_passed += 1;
            }
            // Per-item category membership: each distinct constraint category present on the item
            // passes for that item iff all constraints of that category on the item passed.
            let mut item_cats: BTreeMap<&str, bool> = BTreeMap::new();
            for c in &ge.constraints {
                let entry = item_cats.entry(c.category.as_str()).or_insert(true);
                *entry = *entry && c.passed;
            }
            for (cat, ok) in item_cats {
                let slot = cat_counts.entry(cat.to_owned()).or_insert((0, 0));
                slot.0 += 1;
                if ok {
                    slot.1 += 1;
                }
            }
        }
        let mut by_category = BTreeMap::new();
        for (cat, (total, passed)) in cat_counts {
            let accuracy = if total > 0 {
                round4((passed as f64) / (total as f64))
            } else {
                0.0
            };
            by_category.insert(
                cat.clone(),
                GenEvalCategoryStats {
                    category: cat,
                    total,
                    passed,
                    accuracy,
                },
            );
        }
        let overall_score = if !by_category.is_empty() {
            round4(
                by_category.values().map(|c| c.accuracy).sum::<f64>() / (by_category.len() as f64),
            )
        } else {
            0.0
        };
        let strict_item_pass_rate = round4((items_passed as f64) / (evals.len() as f64));
        out.insert(
            model.clone(),
            GenEvalProtocolSummary {
                model: model.clone(),
                items_evaluated: evals.len(),
                overall_score,
                strict_item_pass_rate,
                by_category,
            },
        );
    }
    out
}

// ============================================================================
// 4. GEdit-Bench Official Aggregator (`--protocol gedit`)
// ============================================================================

/// Per-edit-category GEdit-Bench statistics (`G_SC`, `G_PQ`, `G_O = sqrt(G_SC * G_PQ)`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GEditCategoryScore {
    pub category: String,
    pub count: usize,
    pub g_sc: f64,
    pub g_pq: f64,
    pub g_o: f64,
    pub copy_paste_count: usize,
}

/// Model-level GEdit-Bench official aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GEditProtocolSummary {
    pub model: String,
    pub items_evaluated: usize,
    pub overall_g_sc: f64,
    pub overall_g_pq: f64,
    pub overall_g_o: f64,
    pub categories: BTreeMap<String, GEditCategoryScore>,
}

/// Normalize a manifest edit category into canonical GEdit-Bench category buckets when matching.
fn canonical_gedit_category(raw: &str) -> String {
    let lower = raw.trim().to_ascii_lowercase().replace('-', "_");
    for &official in GEDIT_OFFICIAL_CATEGORIES {
        if lower == official || lower.starts_with(&format!("{official}_")) {
            return official.to_owned();
        }
    }
    if lower.is_empty() {
        "uncategorized".to_owned()
    } else {
        lower
    }
}

/// Aggregate official GEdit-Bench `G_SC`, `G_PQ`, `G_O = sqrt(G_SC * G_PQ)` per edit category
/// and overall mean.
pub fn aggregate_gedit_protocol(
    items: &[ItemEvalScore],
    models: &[String],
) -> BTreeMap<String, GEditProtocolSummary> {
    let mut out = BTreeMap::new();
    for model in models {
        let edit_rows: Vec<&ItemEvalScore> = items
            .iter()
            .filter(|r| {
                &r.model == model
                    && r.track == EvalTrack::ImageEdit
                    && r.status == "ok"
                    && r.vlm.is_some()
            })
            .collect();
        if edit_rows.is_empty() {
            continue;
        }
        let mut by_cat: BTreeMap<String, Vec<&ItemEvalScore>> = BTreeMap::new();
        for row in &edit_rows {
            by_cat
                .entry(canonical_gedit_category(&row.category))
                .or_default()
                .push(*row);
        }
        let mut categories = BTreeMap::new();
        for (cat, rows) in by_cat {
            let n = rows.len() as f64;
            let g_sc = round2(
                rows.iter()
                    .filter_map(|r| r.vlm.as_ref().map(|v| v.sc))
                    .sum::<f64>()
                    / n,
            );
            let g_pq = round2(
                rows.iter()
                    .filter_map(|r| r.vlm.as_ref().map(|v| v.pq))
                    .sum::<f64>()
                    / n,
            );
            let g_o = round2((g_sc.max(0.0) * g_pq.max(0.0)).sqrt());
            let copy_paste_count = rows
                .iter()
                .filter(|r| r.failure_flags.contains(&FailureFlag::VerbatimCopy))
                .count();
            categories.insert(
                cat.clone(),
                GEditCategoryScore {
                    category: cat,
                    count: rows.len(),
                    g_sc,
                    g_pq,
                    g_o,
                    copy_paste_count,
                },
            );
        }

        let n_all = edit_rows.len() as f64;
        let overall_g_sc = round2(
            edit_rows
                .iter()
                .filter_map(|r| r.vlm.as_ref().map(|v| v.sc))
                .sum::<f64>()
                / n_all,
        );
        let overall_g_pq = round2(
            edit_rows
                .iter()
                .filter_map(|r| r.vlm.as_ref().map(|v| v.pq))
                .sum::<f64>()
                / n_all,
        );
        let overall_g_o = round2((overall_g_sc.max(0.0) * overall_g_pq.max(0.0)).sqrt());

        out.insert(
            model.clone(),
            GEditProtocolSummary {
                model: model.clone(),
                items_evaluated: edit_rows.len(),
                overall_g_sc,
                overall_g_pq,
                overall_g_o,
                categories,
            },
        );
    }
    out
}

// ============================================================================
// 5. VBench-2.0 Official 5-Pillar Rollup (`--protocol vbench2`)
// ============================================================================

/// Model-level VBench-2.0 5-pillar video evaluation rollup (all pillar scores in `[0.0, 1.0]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VBench2ProtocolSummary {
    pub model: String,
    pub items_evaluated: usize,
    /// Pillar 1: Human Fidelity (FaceID, keyframe FaceID consistency, subject consistency, anatomy PQ).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub human_fidelity: Option<f64>,
    /// Pillar 2: Controllability (VLM SC, CLIP-T text alignment, A/V duration sync when audio present).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub controllability: Option<f64>,
    /// Pillar 3: Creativity (VLM overall, dynamic motion energy, non-frozen progression).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub creativity: Option<f64>,
    /// Pillar 4: Physics (temporal SSIM, low flicker, non-blank frames, physical plausibility PQ).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub physics: Option<f64>,
    /// Pillar 5: Commonsense (semantic & perceptual coherence, zero degenerate/copy flags, clean audio).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub commonsense: Option<f64>,
    /// Unweighted mean across all populated VBench-2.0 pillars in `[0.0, 1.0]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_score: Option<f64>,
}

/// Aggregate VBench-2.0 5-pillar scores over `EvalTrack::VideoGeneration` rows.
pub fn aggregate_vbench2_protocol(
    items: &[ItemEvalScore],
    models: &[String],
) -> BTreeMap<String, VBench2ProtocolSummary> {
    let mut out = BTreeMap::new();
    for model in models {
        let vid_rows: Vec<&ItemEvalScore> = items
            .iter()
            .filter(|r| {
                &r.model == model
                    && r.track == EvalTrack::VideoGeneration
                    && r.status == "ok"
                    && (r.video.is_some() || r.vlm.is_some())
            })
            .collect();
        if vid_rows.is_empty() {
            continue;
        }

        let mut human_signals = Vec::new();
        let mut control_signals = Vec::new();
        let mut creativity_signals = Vec::new();
        let mut physics_signals = Vec::new();
        let mut commonsense_signals = Vec::new();

        for r in &vid_rows {
            // 1. Human Fidelity
            let mut h_parts = Vec::new();
            if let Some(sim) = r.face_id.as_ref().and_then(|f| f.similarity) {
                h_parts.push(sim.clamp(0.0, 1.0));
            }
            if let Some(ref v) = r.video {
                if let Some(fc) = v.face_id_consistency {
                    h_parts.push(fc.clamp(0.0, 1.0));
                }
                h_parts.push(v.subject_consistency.clamp(0.0, 1.0));
            }
            if r.is_human
                && let Some(ref vlm) = r.vlm
            {
                h_parts.push((vlm.pq / 10.0).clamp(0.0, 1.0));
            }
            if let Some(m) = mean_opt(&h_parts) {
                human_signals.push(m);
            }

            // 2. Controllability
            let mut c_parts = Vec::new();
            if let Some(ref vlm) = r.vlm {
                c_parts.push((vlm.sc / 10.0).clamp(0.0, 1.0));
            }
            if let Some(ct) = r.clip_t_sim {
                c_parts.push(((ct.clamp(-1.0, 1.0) + 1.0) * 0.5).clamp(0.0, 1.0));
            }
            if let Some(ref v) = r.video
                && let Some(ref aud) = v.audio
                && aud.has_audio
                && let Some(delta) = aud.av_duration_delta_s
            {
                // Full credit at 0s drift, linear decay to 0.0 at >= 1.0s A/V drift.
                c_parts.push((1.0 - delta.abs()).clamp(0.0, 1.0));
            }
            if let Some(m) = mean_opt(&c_parts) {
                control_signals.push(m);
            }

            // 3. Creativity
            let mut cr_parts = Vec::new();
            if let Some(ref vlm) = r.vlm {
                cr_parts.push((vlm.overall / 10.0).clamp(0.0, 1.0));
            }
            if let Some(ref v) = r.video {
                // Smooth dynamic degree score: peaks around healthy motion energy (~0.08..0.25),
                // gently saturates at 1.0.
                let motion_norm = (v.motion_energy / 0.12).clamp(0.0, 1.0);
                cr_parts.push(motion_norm);
                cr_parts.push((1.0 - v.frozen_frame_ratio).clamp(0.0, 1.0));
            }
            if let Some(m) = mean_opt(&cr_parts) {
                creativity_signals.push(m);
            }

            // 4. Physics
            let mut p_parts = Vec::new();
            if let Some(ref v) = r.video {
                p_parts.push(v.mean_temporal_ssim.clamp(0.0, 1.0));
                p_parts.push((1.0 - v.temporal_flicker * 4.0).clamp(0.0, 1.0));
                p_parts.push((1.0 - v.blank_frame_ratio).clamp(0.0, 1.0));
            }
            if let Some(ref vlm) = r.vlm {
                p_parts.push((vlm.pq / 10.0).clamp(0.0, 1.0));
            }
            if let Some(m) = mean_opt(&p_parts) {
                physics_signals.push(m);
            }

            // 5. Commonsense
            let mut cs_parts = Vec::new();
            if let Some(ref vlm) = r.vlm {
                cs_parts.push(((vlm.sc + vlm.pq) / 20.0).clamp(0.0, 1.0));
            }
            let compliance = if r.failure_flags.contains(&FailureFlag::DegenerateOutput)
                || r.failure_flags.contains(&FailureFlag::VerbatimCopy)
            {
                0.0
            } else {
                1.0
            };
            cs_parts.push(compliance);
            if let Some(ref v) = r.video
                && let Some(ref aud) = v.audio
                && aud.has_audio
            {
                if let Some(clip) = aud.clipping_ratio {
                    cs_parts.push((1.0 - clip * 10.0).clamp(0.0, 1.0));
                }
                if let Some(sil) = aud.silence_ratio {
                    cs_parts.push((1.0 - sil).clamp(0.0, 1.0));
                }
            }
            if let Some(m) = mean_opt(&cs_parts) {
                commonsense_signals.push(m);
            }
        }

        let human_fidelity = mean_opt(&human_signals);
        let controllability = mean_opt(&control_signals);
        let creativity = mean_opt(&creativity_signals);
        let physics = mean_opt(&physics_signals);
        let commonsense = mean_opt(&commonsense_signals);
        let pillar_vals: Vec<f64> = [
            human_fidelity,
            controllability,
            creativity,
            physics,
            commonsense,
        ]
        .into_iter()
        .flatten()
        .collect();
        let total_score = mean_opt(&pillar_vals);

        out.insert(
            model.clone(),
            VBench2ProtocolSummary {
                model: model.clone(),
                items_evaluated: vid_rows.len(),
                human_fidelity,
                controllability,
                creativity,
                physics,
                commonsense,
                total_score,
            },
        );
    }
    out
}

// ============================================================================
// Unified ProtocolReports Container
// ============================================================================

/// Aggregated canonical benchmark protocol summaries attached to [`crate::report::EvalReport`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ProtocolReports {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub active_protocols: Vec<EvalProtocolMode>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub dpg: BTreeMap<String, DpgProtocolSummary>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub ocr: BTreeMap<String, OcrProtocolSummary>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub geneval: BTreeMap<String, GenEvalProtocolSummary>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub gedit: BTreeMap<String, GEditProtocolSummary>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub vbench2: BTreeMap<String, VBench2ProtocolSummary>,
}

impl ProtocolReports {
    /// Returns `true` if no protocol summaries were populated.
    pub fn is_empty(&self) -> bool {
        self.dpg.is_empty()
            && self.ocr.is_empty()
            && self.geneval.is_empty()
            && self.gedit.is_empty()
            && self.vbench2.is_empty()
    }
}

/// Compute all requested (and auto-populated) canonical benchmark protocol summaries for a report.
pub fn compute_protocol_reports(
    modes: &[EvalProtocolMode],
    items: &[ItemEvalScore],
    models: &[String],
) -> ProtocolReports {
    let mut active: BTreeSet<EvalProtocolMode> = modes.iter().copied().collect();
    if items.iter().any(|r| r.dpg.is_some()) {
        active.insert(EvalProtocolMode::Dpg);
    }
    if items.iter().any(|r| r.ocr.is_some()) {
        active.insert(EvalProtocolMode::Ocr);
    }
    if items.iter().any(|r| r.geneval.is_some()) {
        active.insert(EvalProtocolMode::GenEval);
    }

    let dpg = if active.contains(&EvalProtocolMode::Dpg) {
        aggregate_dpg_protocol(items, models)
    } else {
        BTreeMap::new()
    };
    let ocr = if active.contains(&EvalProtocolMode::Ocr) {
        aggregate_ocr_protocol(items, models)
    } else {
        BTreeMap::new()
    };
    let geneval = if active.contains(&EvalProtocolMode::GenEval) {
        aggregate_geneval_protocol(items, models)
    } else {
        BTreeMap::new()
    };
    let gedit = if active.contains(&EvalProtocolMode::GEdit) {
        aggregate_gedit_protocol(items, models)
    } else {
        BTreeMap::new()
    };
    let vbench2 = if active.contains(&EvalProtocolMode::VBench2) {
        aggregate_vbench2_protocol(items, models)
    } else {
        BTreeMap::new()
    };

    ProtocolReports {
        active_protocols: active.into_iter().collect(),
        dpg,
        ocr,
        geneval,
        gedit,
        vbench2,
    }
}
