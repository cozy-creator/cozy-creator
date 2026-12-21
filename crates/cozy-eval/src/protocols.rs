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
//! 5. **Cozy Video Heuristic Proxy Rollup** (`--protocol vbench2`, legacy CLI slug; NOT official
//!    VBench-2.0): heuristic 5-pillar rollup (`Human Fidelity`, `Controllability`, `Creativity`,
//!    `Physics`, and `Commonsense`) combining native temporal, motion, flicker, subject, FaceID,
//!    audio metrics, and VLM dimension scores.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use strassen_media::RgbImage;

use crate::manifest::{DpgQuestion, EvalItem, EvalTrack, GenEvalConstraint};
use crate::metrics::vlm_judge::{
    DEFAULT_VLM_MAX_TOKENS, VlmImage, VlmJudgeBackend, VlmRequest, collect_json_candidates,
    complete_and_parse_with_retry, resize_for_vlm, strip_think_blocks, truncate_chars,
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

/// Hardened upper bound on characters processed per string in OCR Levenshtein DP.
pub const MAX_OCR_CHARS: usize = 4096;

/// Hardened upper bound on whitespace-delimited words scanned in OCR sliding windows.
pub const MAX_OCR_WORDS: usize = 512;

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
    /// Cozy Video Heuristic Proxy Rollup (not official VBench-2.0; legacy `vbench2` CLI slug).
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
        Value::Number(n) => match n.as_i64() {
            Some(1) => Some(true),
            Some(0) => Some(false),
            _ => None,
        },
        Value::String(s) => match s
            .trim()
            .trim_end_matches(['.', '!', ','])
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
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

/// Parse a non-negative integer count from digits (`"0"`..`"100"`) or English number words
/// (`"zero"`, `"none"`, `"one"`..`"twenty"`, `"single"`, `"pair"`, `"couple"`, `"dozen"`).
///
/// Intentionally excludes `"no"` so boolean `"No"` answers are never misread as count `0`.
pub fn parse_expected_count(s: &str) -> Option<u32> {
    let cleaned = s
        .trim()
        .trim_end_matches(['.', ',', '!', '?'])
        .trim()
        .to_ascii_lowercase();
    if let Ok(n) = cleaned.parse::<u32>() {
        return Some(n);
    }
    match cleaned.as_str() {
        "zero" | "none" => Some(0),
        "one" | "a" | "an" | "single" => Some(1),
        "two" | "pair" | "couple" => Some(2),
        "three" => Some(3),
        "four" => Some(4),
        "five" => Some(5),
        "six" => Some(6),
        "seven" => Some(7),
        "eight" => Some(8),
        "nine" => Some(9),
        "ten" => Some(10),
        "eleven" => Some(11),
        "twelve" | "dozen" => Some(12),
        "thirteen" => Some(13),
        "fourteen" => Some(14),
        "fifteen" => Some(15),
        "sixteen" => Some(16),
        "seventeen" => Some(17),
        "eighteen" => Some(18),
        "nineteen" => Some(19),
        "twenty" => Some(20),
        _ => None,
    }
}

/// Return `true` when `q` is an open-ended counting question (`"How many ..."`).
pub fn is_counting_dpg_question(q: &DpgQuestion) -> bool {
    let lower = q.question.trim().to_ascii_lowercase();
    lower.starts_with("how many ") || lower.contains(" how many ")
}

/// Return the expected integer count for a counting [`DpgQuestion`], if present.
pub fn dpg_expected_count(q: &DpgQuestion) -> Option<u32> {
    if !is_counting_dpg_question(q) {
        return None;
    }
    q.expected.as_deref().and_then(parse_expected_count)
}

/// Rewrite open-ended `"How many <X> are in the image?"` GenEval2/DPG counting questions into
/// explicit boolean count checks (`"Are there exactly {N} <X> in the image?"`) whenever an
/// expected count is present, leaving binary Yes/No questions unchanged.
pub fn format_dpg_question_for_vqa(q: &DpgQuestion) -> String {
    let Some(expected_n) = dpg_expected_count(q) else {
        return q.question.clone();
    };
    let trimmed = q.question.trim();
    let lower = trimmed.to_ascii_lowercase();
    if let Some(pos) = lower.find("how many ") {
        let after = trimmed[pos + "how many ".len()..].trim();
        let body = after.trim_end_matches('?').trim();
        let body_lower = body.to_ascii_lowercase();
        if let Some(are_pos) = body_lower.find(" are ") {
            let subj = body[..are_pos].trim();
            let tail = body[are_pos + " are ".len()..].trim();
            if tail.eq_ignore_ascii_case("there") {
                return format!("Are there exactly {expected_n} {subj}?");
            }
            return format!("Are there exactly {expected_n} {subj} {tail}?");
        }
        return format!("Are there exactly {expected_n} {body}?");
    }
    format!("Are there exactly {expected_n} ({trimmed})?")
}

fn parse_dpg_answer_for_question(val: &Value, q: &DpgQuestion) -> Option<bool> {
    if let Some(expected_n) = dpg_expected_count(q) {
        return match val {
            Value::Bool(b) => Some(*b),
            Value::Number(n) => n.as_u64().map(|c| c == u64::from(expected_n)),
            Value::String(s) => {
                if let Some(c) = parse_expected_count(s) {
                    Some(c == expected_n)
                } else {
                    parse_bool_like(val)
                }
            }
            _ => None,
        };
    }
    parse_bool_like(val)
}

/// Return whether a [`DpgQuestion`] expects a `Yes` (`true`, default) or `No` (`false`,
/// absence/negative-constraint check when `expected` is `"no"`, `"false"`, `"absent"`, or `"0"`).
///
/// Counting nodes (`dpg_expected_count(q).is_some()`) always expect `true` because the rewritten
/// count check already evaluates exact equality against the expected count (including `0`).
pub fn dpg_expected_yes(q: &DpgQuestion) -> bool {
    if dpg_expected_count(q).is_some() {
        return true;
    }
    !matches!(
        q.expected
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref(),
        Some("no" | "false" | "absent" | "0")
    )
}

/// Evaluate the official DPG-Bench VQA dependency graph over `questions` and raw VLM `Yes`/`No`
/// answers (supporting both presence nodes and negative/absence nodes with `expected: Some("no")`).
///
/// Official DPG-Bench rule: if ANY parent (or transitive ancestor) question fails its expected
/// answer, all descendant questions automatically score `0.0` regardless of their own raw VLM answer.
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

    let id_to_idx: BTreeMap<String, usize> = ids
        .iter()
        .enumerate()
        .map(|(i, id)| (id.to_ascii_lowercase(), i))
        .collect();
    let resolve_parent_idx = |pid: &str| -> Option<usize> {
        let trimmed = pid.trim().to_ascii_lowercase();
        if let Some(&idx) = id_to_idx.get(&trimmed) {
            return Some(idx);
        }
        if let Some(stripped) = trimmed.strip_prefix('q') {
            if let Some(&idx) = id_to_idx.get(stripped) {
                return Some(idx);
            }
        } else {
            let with_q = format!("q{trimmed}");
            if let Some(&idx) = id_to_idx.get(&with_q) {
                return Some(idx);
            }
        }
        None
    };

    let raw_flags: Vec<bool> = ids
        .iter()
        .map(|id| raw_answers.get(id).copied().unwrap_or(false))
        .collect();

    let raw_satisfied: Vec<bool> = questions
        .iter()
        .enumerate()
        .map(|(i, q)| {
            if let Some(&ans) = raw_answers.get(&ids[i]) {
                ans == dpg_expected_yes(q)
            } else {
                false
            }
        })
        .collect();

    // Iterative monotonic fixpoint propagation (at most N passes; handles arbitrary cycles safely).
    let mut effective = raw_satisfied.clone();
    let n = questions.len();
    for _ in 0..n {
        let mut changed = false;
        for (i, q) in questions.iter().enumerate() {
            if !effective[i] {
                continue;
            }
            let parent_failed = q
                .parent_ids
                .iter()
                .any(|pid| resolve_parent_idx(pid).is_some_and(|p_idx| !effective[p_idx]));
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
        if raw_satisfied[i] {
            raw_yes += 1;
        }
        if effective[i] {
            passed += 1;
        }
        let zeroed = raw_satisfied[i] && !effective[i];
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
        let formatted_q = format_dpg_question_for_vqa(q);
        list.push_str(&format!("  - \"{id}\": {formatted_q}\n"));
    }
    format!(
        "You are an exact visual question answering (VQA) grader for DPG-Bench.\n\
         Inspect the generated image carefully against the prompt and answer EVERY binary Yes/No question below.\n\
         Every answer value MUST be a strict JSON boolean (`true` or `false`) — NEVER a count, number, or text string (for exact-count questions, answer `true` only if the exact stated count holds and `false` otherwise).\n\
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
    let expected_unique_ids: BTreeSet<&str> = ids.iter().map(String::as_str).collect();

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
        let lower_map: BTreeMap<String, &Value> = ans_map
            .iter()
            .map(|(k, v)| (k.trim().to_ascii_lowercase(), v))
            .collect();
        let mut parsed = BTreeMap::new();
        for (id, q) in ids.iter().zip(questions.iter()) {
            let val_opt = ans_map
                .get(id)
                .or_else(|| lower_map.get(&id.to_ascii_lowercase()).copied());
            if let Some(v) = val_opt
                && let Some(b) = parse_dpg_answer_for_question(v, q)
            {
                parsed.insert(id.clone(), b);
            }
        }
        if !expected_unique_ids.is_empty() && parsed.len() == expected_unique_ids.len() {
            return Ok(parsed);
        }

        // Case 2: {"answers": [true, false, ...]}
        if let Some(arr) = obj.get("answers").and_then(Value::as_array)
            && arr.len() == ids.len()
        {
            parsed.clear();
            for ((id, q), v) in ids.iter().zip(questions.iter()).zip(arr.iter()) {
                if let Some(b) = parse_dpg_answer_for_question(v, q) {
                    parsed.insert(id.clone(), b);
                }
            }
            if parsed.len() == expected_unique_ids.len() {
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
    let answers = complete_and_parse_with_retry(backend, &req, |raw| {
        parse_dpg_vqa_response(raw, &questions)
    })?;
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
            .filter(|d| d.item_score.is_finite() && d.raw_yes_rate.is_finite())
            .collect();
        if dpgs.is_empty() {
            continue;
        }
        let n = dpgs.len();
        let mean_score = mean_opt(&dpgs.iter().map(|d| d.item_score).collect::<Vec<_>>())
            .unwrap_or(0.0);
        let mean_raw_yes_rate =
            mean_opt(&dpgs.iter().map(|d| d.raw_yes_rate).collect::<Vec<_>>()).unwrap_or(0.0);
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
    /// Count of extra observed OCR words that did NOT match any expected target word (hallucinated
    /// extra taglines, unsolicited signage, or gibberish lettering).
    #[serde(default)]
    pub unsolicited_word_count: usize,
    /// Exact word-level precision (`matched_expected_words / observed_words`) in `[0.0, 1.0]`.
    #[serde(default)]
    pub word_precision: f64,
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

fn normalize_ocr_punctuation(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        let mapped = match ch {
            '\u{FF0C}' | '\u{3001}' => ',',
            '\u{FF0E}' | '\u{3002}' => '.',
            '\u{FF1B}' => ';',
            '\u{FF1A}' => ':',
            '\u{FF01}' => '!',
            '\u{FF1F}' => '?',
            '\u{201C}' | '\u{201D}' | '\u{FF02}' => '"',
            '\u{2018}' | '\u{2019}' | '\u{FF07}' => '\'',
            '\u{FF08}' => '(',
            '\u{FF09}' => ')',
            '\u{FF0D}' | '\u{2013}' | '\u{2014}' => '-',
            '\u{3000}' => ' ',
            other => other,
        };
        out.push(mapped);
    }
    out
}

fn is_outer_sentence_punct(c: char) -> bool {
    matches!(c, '.' | ',' | ';' | ':' | '!' | '?' | '"' | '\'')
}

fn strip_outer_sentence_punct(s: &str) -> &str {
    let trimmed = s
        .trim()
        .trim_matches(is_outer_sentence_punct)
        .trim();
    if trimmed.is_empty() {
        s.trim()
    } else {
        trimmed
    }
}

/// Normalize text for OCR comparison:
/// 1. Map fullwidth/typographic punctuation (e.g. `，`, `！`, `。`, curly quotes) to ASCII.
/// 2. Unicode lowercase and collapse whitespace runs to a single ASCII space.
/// 3. Canonicalize optional whitespace around clause punctuation (`,`, `;`, `:`, `!`, `?`, and
///    non-ASCII-adjacent `.`): drop stray space immediately before clause punctuation and insert a
///    single space after it when followed by an alphanumeric character (preserving numeric
///    literals like `1,000`, `12:30`, `3.14` and ASCII domains like `cozy.ai`).
pub fn normalize_ocr_text(s: &str) -> String {
    let punct_norm = normalize_ocr_punctuation(s);
    let collapsed = punct_norm
        .split_whitespace()
        .map(str::to_lowercase)
        .collect::<Vec<_>>()
        .join(" ");
    let chars: Vec<char> = collapsed.chars().collect();
    let mut out = String::with_capacity(collapsed.len() + 8);
    for (idx, &ch) in chars.iter().enumerate() {
        let prev = idx.checked_sub(1).map(|i| chars[i]);
        let next = chars.get(idx + 1).copied();
        if matches!(ch, '·' | '•' | '・') {
            if !out.is_empty() && !out.ends_with(' ') {
                out.push(' ');
            }
            out.push('·');
            if next.is_some_and(|n| !n.is_whitespace()) {
                out.push(' ');
            }
            continue;
        }
        let is_clause_punct = match ch {
            ',' | ':' => !(prev.is_some_and(|p| p.is_ascii_digit())
                && next.is_some_and(|n| n.is_ascii_digit())),
            ';' | '!' | '?' => true,
            '.' => {
                out.trim_end()
                    .chars()
                    .next_back()
                    .is_some_and(|p| !p.is_ascii())
                    || next.is_some_and(|n| !n.is_ascii())
            }
            _ => false,
        };
        if is_clause_punct && out.ends_with(' ') {
            out.pop();
        }
        out.push(ch);
        if is_clause_punct && next.is_some_and(char::is_alphanumeric) {
            out.push(' ');
        }
    }
    out
}

/// Compute exact Unicode scalar (`char`) Levenshtein edit distance between `a` and `b`
/// (bounded to [`MAX_OCR_CHARS`] characters per string to prevent quadratic blowup).
pub fn levenshtein_distance(a: &str, b: &str) -> usize {
    let a_chars: Vec<char> = a.chars().take(MAX_OCR_CHARS).collect();
    let b_chars: Vec<char> = b.chars().take(MAX_OCR_CHARS).collect();
    if a_chars.is_empty() {
        return b_chars.len();
    }
    if b_chars.is_empty() {
        return a_chars.len();
    }
    // Ensure `short` is the shorter row for O(min(|a|, |b|)) space.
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

fn similarity_from_distance(dist: usize, len_a: usize, len_b: usize) -> f64 {
    let max_len = len_a.min(MAX_OCR_CHARS).max(len_b.min(MAX_OCR_CHARS));
    if max_len == 0 {
        return 1.0;
    }
    round4((1.0 - (dist as f64) / (max_len as f64)).clamp(0.0, 1.0))
}

/// Pure-Rust normalized Levenshtein similarity (`1.0 - edit_dist / max_len`) after case-insensitive
/// whitespace normalization. Returns `1.0` when both strings normalize to empty.
pub fn normalized_levenshtein_similarity(expected: &str, observed: &str) -> f64 {
    let a = normalize_ocr_text(expected);
    let b = normalize_ocr_text(observed);
    let a_len = a.chars().count();
    let b_len = b.chars().count();
    if a_len == 0 && b_len == 0 {
        return 1.0;
    }
    let dist = levenshtein_distance(&a, &b);
    similarity_from_distance(dist, a_len, b_len)
}

fn is_leading_apostrophe_elision(chars: &[char], quote_idx: usize) -> bool {
    let next_idx = quote_idx + 1;
    if next_idx >= chars.len() {
        return true;
    }
    // Skip decade/year elisions such as `'90s`, `'00s`, `'24`.
    if chars[next_idx].is_ascii_digit() {
        return true;
    }
    // Extract the immediately following ASCII alphabetic word to detect common English elisions.
    let mut end = next_idx;
    while end < chars.len() && chars[end].is_ascii_alphabetic() {
        end += 1;
    }
    let word: String = chars[next_idx..end]
        .iter()
        .map(char::to_ascii_lowercase)
        .collect();
    matches!(
        word.as_str(),
        "tis" | "twas" | "cause" | "em" | "til" | "round" | "neath" | "n"
    )
}

/// Extract quoted text targets from a prompt (supports `"..."` with `\"` escapes, curly `“...”`,
/// and single-quoted `'...'` phrases while ignoring English contractions such as `don't`/`Bob's`
/// and leading-apostrophe elisions such as `'90s`/`'til`).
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
                // Skip apostrophes inside contractions/possessives (`don't`, `Bob's`)
                // and leading elisions (`'90s`, `'til`, `'cause`).
                let prev_alnum = i > 0 && chars[i - 1].is_alphanumeric();
                if prev_alnum || is_leading_apostrophe_elision(&chars, i) {
                    None
                } else {
                    Some('\'')
                }
            }
            _ => None,
        };
        if let Some(closing) = close {
            let mut j = i + 1;
            let mut found = None;
            let mut buf = String::new();
            while j < n {
                if closing == '"' && chars[j] == '\\' && j + 1 < n {
                    let esc = chars[j + 1];
                    if esc == '"' || esc == '\\' {
                        buf.push(esc);
                        j += 2;
                        continue;
                    }
                }
                if chars[j] == closing {
                    if closing == '\''
                        && j + 1 < n
                        && chars[j + 1].is_alphanumeric()
                        && chars[j - 1].is_alphanumeric()
                    {
                        buf.push(chars[j]);
                        j += 1;
                        continue;
                    }
                    found = Some(j);
                    break;
                }
                buf.push(chars[j]);
                j += 1;
            }
            if let Some(end) = found {
                let trimmed = buf.trim();
                if !trimmed.is_empty() {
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

fn strip_outer_punct(tok: &str) -> &str {
    let trimmed = tok.trim_matches(|c: char| !c.is_alphanumeric());
    if trimmed.is_empty() { tok } else { trimmed }
}

fn token_has_punct(tok: &str) -> bool {
    tok.chars().any(|c| !c.is_alphanumeric())
}

fn ocr_token_matches(obs_tok: &str, exp_tok: &str) -> bool {
    if obs_tok == exp_tok {
        return true;
    }
    let obs_s = strip_outer_sentence_punct(obs_tok);
    let exp_s = strip_outer_sentence_punct(exp_tok);
    if obs_s == exp_s {
        return true;
    }
    if !token_has_punct(exp_s) {
        return strip_outer_punct(obs_tok) == exp_s;
    }
    false
}

/// Reserve each observed span once. Prefer longer phrases before their substrings,
/// then earlier targets, preserving the original report order. A target beyond
/// the bounded OCR window may not earn an exact hit from a truncated prefix.
fn exact_ocr_spans(targets: &[String], words: &[&str]) -> Vec<bool> {
    let mut order: Vec<_> = targets.iter().enumerate().collect();
    order.sort_by_key(|(_, target)| std::cmp::Reverse(target.split_whitespace().count()));
    let mut exact = vec![false; targets.len()];
    let mut used = vec![false; words.len()];
    for (i, target) in order {
        let phrase = normalize_ocr_text(target);
        let phrase = strip_outer_sentence_punct(&phrase);
        let wanted: Vec<_> = phrase.split_whitespace().collect();
        let n = wanted.len();
        if n == 0 || n > words.len() || phrase.chars().count() > MAX_OCR_CHARS {
            continue;
        }
        for (start, window) in words.windows(n).enumerate() {
            let reservation = &mut used[start..start+n];
            if !reservation.contains(&true) && window.iter().zip(&wanted)
                .all(|(word, expected)| ocr_token_matches(word, expected))
            {
                reservation.fill(true);
                exact[i] = true;
                break;
            }
        }
    }
    exact
}

/// Score extracted OCR text against `expected_targets` using case-insensitive normalized
/// Levenshtein similarity, word-boundary exact phrase match, and punctuation-aware multiset
/// exact word accuracy.
pub fn score_ocr_targets(expected_targets: &[String], extracted_text: &str) -> OcrItemResult {
    let obs_norm_full = normalize_ocr_text(extracted_text);
    let obs_norm: String = obs_norm_full.chars().take(MAX_OCR_CHARS).collect();
    let obs_norm_len = obs_norm.chars().count();
    let obs_words: Vec<&str> = obs_norm.split_whitespace().take(MAX_OCR_WORDS).collect();

    if expected_targets.is_empty() {
        let unsolicited_word_count = obs_words.len();
        let word_precision = if unsolicited_word_count == 0 { 1.0 } else { 0.0 };
        return OcrItemResult {
            expected_targets: Vec::new(),
            extracted_text: extracted_text.trim().to_owned(),
            normalized_levenshtein: 1.0,
            exact_match_accuracy: 1.0,
            word_accuracy: 1.0,
            unsolicited_word_count,
            word_precision,
            per_target: Vec::new(),
        };
    }

    let mut per_target = Vec::with_capacity(expected_targets.len());
    let mut sum_lev = 0.0_f64;
    let mut exact_hits = 0usize;

    // Pool of observed words (marked consumed once matched) for exact multiset word accuracy.
    let mut obs_word_used = vec![false; obs_words.len()];
    let mut total_expected_words = 0usize;
    let mut matched_expected_words = 0usize;

    let exact = exact_ocr_spans(expected_targets, &obs_words);
    for (target, hit) in expected_targets.iter().zip(exact) {
        let exp_norm_raw = normalize_ocr_text(target);
        let exp_norm_stripped = strip_outer_sentence_punct(&exp_norm_raw).to_owned();
        let exp_norm: String = exp_norm_stripped.chars().take(MAX_OCR_CHARS).collect();
        let exp_norm_len = exp_norm.chars().count();
        let exp_words: Vec<&str> = exp_norm.split_whitespace().take(MAX_OCR_WORDS).collect();

        for &w in &exp_words {
            total_expected_words += 1;
            // Prefer exact raw token match; fall back to outer sentence-punctuation-stripped match
            // so `'WHISPERING PINES RETREAT.'` matches `'whispering pines retreat'`.
            let exact_idx = obs_words
                .iter()
                .enumerate()
                .find(|(idx, obs)| !obs_word_used[*idx] && **obs == w)
                .map(|(idx, _)| idx);
            let matched_idx = exact_idx.or_else(|| {
                obs_words
                    .iter()
                    .enumerate()
                    .find(|(idx, obs)| !obs_word_used[*idx] && ocr_token_matches(obs, w))
                    .map(|(idx, _)| idx)
            });
            if let Some(idx) = matched_idx {
                obs_word_used[idx] = true;
                matched_expected_words += 1;
            }
        }

        if hit {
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

        // Evaluate full observed text and bounded sliding word windows of length `exp_words.len() +/- 1`
        // computing similarity directly from `dist` (single DP pass per candidate!).
        let mut best_match = obs_norm.clone();
        let mut best_dist = levenshtein_distance(&exp_norm, &obs_norm);
        let mut best_sim = similarity_from_distance(best_dist, exp_norm_len, obs_norm_len);

        let k = exp_words.len().max(1);
        let min_win = k.saturating_sub(1).max(1);
        let max_win = (k + 1).min(obs_words.len());
        let strip_obs_punct = exp_words.iter().all(|w| !token_has_punct(w));
        if !obs_words.is_empty() {
            for win_len in min_win..=max_win {
                for start in 0..=obs_words.len().saturating_sub(win_len) {
                    let window = if strip_obs_punct {
                        obs_words[start..start + win_len]
                            .iter()
                            .map(|w| strip_outer_punct(w))
                            .collect::<Vec<_>>()
                            .join(" ")
                    } else {
                        obs_words[start..start + win_len].join(" ")
                    };
                    let win_len_chars = window.chars().count();
                    let dist = levenshtein_distance(&exp_norm, &window);
                    let sim = similarity_from_distance(dist, exp_norm_len, win_len_chars);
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
    let unsolicited_word_count = obs_words.len().saturating_sub(matched_expected_words);
    let word_precision = if obs_words.is_empty() {
        if total_expected_words == 0 { 1.0 } else { 0.0 }
    } else {
        round4((matched_expected_words as f64) / (obs_words.len() as f64))
    };

    OcrItemResult {
        expected_targets: expected_targets.to_vec(),
        extracted_text: extracted_text.trim().to_owned(),
        normalized_levenshtein: round4(sum_lev / n),
        exact_match_accuracy: round4((exact_hits as f64) / n),
        word_accuracy,
        unsolicited_word_count,
        word_precision,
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

/// Strictly parse a VLM OCR response JSON (`{"text": "...", "lines": [...]}`).
///
/// Fails closed with [`EvalError::Judge`] if no valid JSON object containing a `text`,
/// `extracted_text`, `transcription`, or `lines` field can be extracted, preventing raw VLM
/// refusals or conversational prose from being scored as transcribed image text.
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
    Err(EvalError::Judge(format!(
        "OCR response contained no valid JSON object with `text`/`lines` field: {}",
        truncate_chars(&cleaned, 240)
    )))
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
    grade_ocr_with_targets(backend, item, &targets, output, max_side).map(Some)
}

/// Run OCR transcription and score against `targets` (including empty `targets` when checking for
/// unsolicited hallucinated text / gibberish signage on non-text prompts).
pub fn grade_ocr_with_targets<B: VlmJudgeBackend>(
    backend: &B,
    item: &EvalItem,
    targets: &[String],
    output: &RgbImage,
    max_side: usize,
) -> Result<OcrItemResult> {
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
    let extracted = complete_and_parse_with_retry(backend, &req, parse_ocr_response)?;
    Ok(score_ocr_targets(targets, &extracted))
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
            .filter(|o| {
                o.normalized_levenshtein.is_finite()
                    && o.exact_match_accuracy.is_finite()
                    && o.word_accuracy.is_finite()
            })
            .collect();
        if ocrs.is_empty() {
            continue;
        }
        out.insert(
            model.clone(),
            OcrProtocolSummary {
                model: model.clone(),
                items_evaluated: ocrs.len(),
                mean_normalized_levenshtein: mean_opt(
                    &ocrs
                        .iter()
                        .map(|o| o.normalized_levenshtein)
                        .collect::<Vec<_>>(),
                )
                .unwrap_or(0.0),
                mean_exact_match_accuracy: mean_opt(
                    &ocrs
                        .iter()
                        .map(|o| o.exact_match_accuracy)
                        .collect::<Vec<_>>(),
                )
                .unwrap_or(0.0),
                mean_word_accuracy: mean_opt(
                    &ocrs.iter().map(|o| o.word_accuracy).collect::<Vec<_>>(),
                )
                .unwrap_or(0.0),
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
    let verdicts = complete_and_parse_with_retry(backend, &req, |raw| {
        parse_geneval_response(raw, &item.geneval_constraints)
    })?;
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

/// Per-edit-category GEdit-Bench statistics (`G_SC`, optional `G_PQ`, optional `G_O = sqrt(G_SC * G_PQ)`).
///
/// When `vlm.pq` is absent (e.g. SC-only VIEScore), `g_pq` and `g_o` remain `None` rather than
/// silently collapsing to `g_sc`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GEditCategoryScore {
    pub category: String,
    pub count: usize,
    pub g_sc: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub g_pq: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub g_o: Option<f64>,
    pub copy_paste_count: usize,
}

/// Model-level GEdit-Bench official aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GEditProtocolSummary {
    pub model: String,
    pub items_evaluated: usize,
    pub overall_g_sc: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overall_g_pq: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overall_g_o: Option<f64>,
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
///
/// Leaves `g_pq` / `g_o` (and `overall_g_pq` / `overall_g_o`) as `None` whenever `vlm.pq` was not
/// scored on the evaluated rows rather than silently fabricating PQ from SC.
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
                    && r.vlm
                        .as_ref()
                        .is_some_and(|v| v.sc.is_finite() && v.pq.is_none_or(f64::is_finite))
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
            let all_have_pq = rows
                .iter()
                .all(|r| r.vlm.as_ref().is_some_and(|v| v.pq.is_some()));
            let (g_pq, g_o) = if all_have_pq {
                let pq_mean = round2(
                    rows.iter()
                        .filter_map(|r| r.vlm.as_ref().and_then(|v| v.pq))
                        .sum::<f64>()
                        / n,
                );
                // Official Step1X-Edit GEdit-Bench: mean of per-item geometric mean `sqrt(SC * PQ)`.
                let o_mean = round2(
                    rows.iter()
                        .filter_map(|r| {
                            r.vlm.as_ref().and_then(|v| {
                                v.pq.map(|pq| (v.sc.max(0.0) * pq.max(0.0)).sqrt())
                            })
                        })
                        .sum::<f64>()
                        / n,
                );
                (Some(pq_mean), Some(o_mean))
            } else {
                (None, None)
            };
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
        let all_edit_have_pq = edit_rows
            .iter()
            .all(|r| r.vlm.as_ref().is_some_and(|v| v.pq.is_some()));
        let (overall_g_pq, overall_g_o) = if all_edit_have_pq {
            let pq_mean = round2(
                edit_rows
                    .iter()
                    .filter_map(|r| r.vlm.as_ref().and_then(|v| v.pq))
                    .sum::<f64>()
                    / n_all,
            );
            let o_mean = round2(
                edit_rows
                    .iter()
                    .filter_map(|r| {
                        r.vlm
                            .as_ref()
                            .and_then(|v| v.pq.map(|pq| (v.sc.max(0.0) * pq.max(0.0)).sqrt()))
                    })
                    .sum::<f64>()
                    / n_all,
            );
            (Some(pq_mean), Some(o_mean))
        } else {
            (None, None)
        };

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
// 5. Cozy Video Heuristic Proxy Rollup (not official VBench-2.0; legacy --protocol vbench2)
// ============================================================================

/// Explicit provenance note attached to [`VBench2ProtocolSummary`] clarifying that this rollup is
/// Cozy's heuristic video proxy rather than the official VBench-2.0 benchmark suite.
pub const VBENCH2_PROXY_PROTOCOL_NOTE: &str = "heuristic_proxy_not_official_vbench2";

fn default_vbench2_protocol_note() -> String {
    VBENCH2_PROXY_PROTOCOL_NOTE.to_owned()
}

/// Model-level Cozy Video Heuristic Proxy Rollup (not official VBench-2.0; all pillar proxy scores
/// in `[0.0, 1.0]`).
///
/// Struct name and JSON field keys are retained for backwards compatibility with downstream report
/// parsers; [`Self::protocol_note`] explicitly marks this summary as
/// `"heuristic_proxy_not_official_vbench2"`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VBench2ProtocolSummary {
    pub model: String,
    pub items_evaluated: usize,
    /// Explicit provenance marker (`"heuristic_proxy_not_official_vbench2"`).
    #[serde(default = "default_vbench2_protocol_note")]
    pub protocol_note: String,
    /// Pillar 1 proxy: Human Fidelity (FaceID, keyframe FaceID consistency, subject consistency,
    /// and optional VLM PQ when scored).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub human_fidelity: Option<f64>,
    /// Pillar 2 proxy: Controllability (VLM SC, container audio-video duration delta
    /// `av_duration_delta_s` when audio present — not onset sync).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub controllability: Option<f64>,
    /// Pillar 3 proxy: Creativity (VLM overall, dynamic motion energy, non-frozen progression).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub creativity: Option<f64>,
    /// Pillar 4 proxy: Physics (temporal SSIM, low flicker, non-blank frames, and optional VLM PQ
    /// when scored).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub physics: Option<f64>,
    /// Pillar 5 proxy: Commonsense (VLM semantic/perceptual coherence when scored, zero
    /// degenerate/copy flags, clean audio).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub commonsense: Option<f64>,
    /// Unweighted mean across all populated heuristic proxy pillars in `[0.0, 1.0]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_score: Option<f64>,
}

/// Aggregate Cozy Video Heuristic Proxy Rollup (not official VBench-2.0) over
/// `EvalTrack::VideoGeneration` rows.
///
/// Never fabricates `vlm.pq` from `vlm.sc`: when `vlm.pq` is `None`, PQ sub-signals are omitted
/// rather than collapsed to SC.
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
            // 1. Human Fidelity proxy
            let mut h_parts = Vec::new();
            if let Some(sim) = r.face_id.as_ref().and_then(|f| f.similarity) {
                h_parts.push(sim.clamp(0.0, 1.0));
            }
            if let Some(ref v) = r.video {
                if let Some(fc) = v.face_id_consistency {
                    h_parts.push(fc.clamp(0.0, 1.0));
                }
                if let Some(dc) = r
                    .dinov2_subject_consistency
                    .or(v.dinov2_subject_consistency)
                {
                    h_parts.push(dc.clamp(0.0, 1.0));
                }
                h_parts.push(v.subject_consistency.clamp(0.0, 1.0));
            }
            if r.is_human
                && let Some(pq) = r.vlm.as_ref().and_then(|vlm| vlm.pq)
                && pq.is_finite()
            {
                h_parts.push((pq / 10.0).clamp(0.0, 1.0));
            }
            if let Some(m) = mean_opt(&h_parts) {
                human_signals.push(m);
            }

            // 2. Controllability proxy
            let mut c_parts = Vec::new();
            if let Some(ref vlm) = r.vlm
                && vlm.sc.is_finite()
            {
                c_parts.push((vlm.sc / 10.0).clamp(0.0, 1.0));
            }
            if let Some(ref v) = r.video
                && let Some(ref aud) = v.audio
                && aud.has_audio
                && let Some(delta) = aud.av_duration_delta_s
            {
                // Container duration parity proxy (not onset sync): full credit at 0s delta,
                // linear decay to 0.0 at >= 1.0s container duration delta.
                c_parts.push((1.0 - delta.abs()).clamp(0.0, 1.0));
            }
            if let Some(m) = mean_opt(&c_parts) {
                control_signals.push(m);
            }

            // 3. Creativity proxy
            let mut cr_parts = Vec::new();
            if let Some(ref vlm) = r.vlm
                && vlm.overall.is_finite()
            {
                cr_parts.push((vlm.overall / 10.0).clamp(0.0, 1.0));
            }
            if let Some(ref v) = r.video {
                // Smooth dynamic degree proxy: peaks around healthy motion energy (~0.08..0.25),
                // gently saturates at 1.0.
                let motion_norm = (v.motion_energy / 0.12).clamp(0.0, 1.0);
                cr_parts.push(motion_norm);
                cr_parts.push((1.0 - v.frozen_frame_ratio).clamp(0.0, 1.0));
            }
            if let Some(m) = mean_opt(&cr_parts) {
                creativity_signals.push(m);
            }

            // 4. Physics proxy
            let mut p_parts = Vec::new();
            if let Some(ref v) = r.video {
                p_parts.push(v.mean_temporal_ssim.clamp(0.0, 1.0));
                p_parts.push((1.0 - v.temporal_flicker * 4.0).clamp(0.0, 1.0));
                p_parts.push((1.0 - v.blank_frame_ratio).clamp(0.0, 1.0));
            }
            if let Some(pq) = r.vlm.as_ref().and_then(|vlm| vlm.pq)
                && pq.is_finite()
            {
                p_parts.push((pq / 10.0).clamp(0.0, 1.0));
            }
            if let Some(m) = mean_opt(&p_parts) {
                physics_signals.push(m);
            }

            // 5. Commonsense proxy
            let mut cs_parts = Vec::new();
            if let Some(ref vlm) = r.vlm
                && vlm.sc.is_finite()
            {
                if let Some(pq) = vlm.pq.filter(|p| p.is_finite()) {
                    cs_parts.push(((vlm.sc + pq) / 20.0).clamp(0.0, 1.0));
                } else {
                    cs_parts.push((vlm.sc / 10.0).clamp(0.0, 1.0));
                }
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
                protocol_note: default_vbench2_protocol_note(),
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
// 6. Explicit Absence / Negative-Constraint Verifier
// ============================================================================

/// Verification verdict for one forbidden / omitted element.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AbsenceCheckResult {
    pub constraint: String,
    /// `true` when the forbidden element is genuinely ABSENT from the image (pass).
    pub absent: bool,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub detail: String,
}

/// Complete absence / negative-constraint verification result for one evaluated item.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AbsenceItemResult {
    pub checks_total: usize,
    pub checks_passed: usize,
    /// `true` only when every negative/omission constraint was satisfied (all forbidden items absent).
    pub strict_pass: bool,
    /// Fraction of negative constraints satisfied (`checks_passed / checks_total`) in `[0.0, 1.0]`.
    pub pass_rate: f64,
    pub checks: Vec<AbsenceCheckResult>,
}

/// Compute absence / negative-constraint scores from constraints and `(absent, detail)` verdicts.
pub fn evaluate_absence_results(
    constraints: &[String],
    verdicts: &[(bool, String)],
) -> AbsenceItemResult {
    if constraints.is_empty() {
        return AbsenceItemResult {
            checks_total: 0,
            checks_passed: 0,
            strict_pass: true,
            pass_rate: 1.0,
            checks: Vec::new(),
        };
    }
    let mut checks = Vec::with_capacity(constraints.len());
    let mut passed = 0usize;
    for (idx, c) in constraints.iter().enumerate() {
        let (absent, detail) = verdicts
            .get(idx)
            .cloned()
            .unwrap_or_else(|| (false, "missing verdict".to_owned()));
        if absent {
            passed += 1;
        }
        checks.push(AbsenceCheckResult {
            constraint: c.clone(),
            absent,
            detail,
        });
    }
    let total = constraints.len();
    AbsenceItemResult {
        checks_total: total,
        checks_passed: passed,
        strict_pass: passed == total,
        pass_rate: round4((passed as f64) / (total as f64)),
        checks,
    }
}

/// Build the structured VLM prompt for explicit absence / negative-constraint verification.
pub fn build_absence_prompt(item: &EvalItem, constraints: &[String]) -> String {
    let mut list = String::new();
    for (idx, c) in constraints.iter().enumerate() {
        list.push_str(&format!("  {idx}. Must NOT appear in the image: {c}\n"));
    }
    format!(
        "You are a strict visual absence & negative-constraint verifier.\n\
         Inspect the generated image carefully and check EVERY numbered forbidden element below.\n\
         Set `absent: true` ONLY if the forbidden element is completely absent from the image.\n\
         Set `absent: false` if the forbidden element appears anywhere in the image (even partially, small, or in the background).\n\
         Original user intent: {}\n\n\
         Forbidden elements:\n{list}\n\
         Respond ONLY with a valid JSON object containing one entry per index:\n\
         {{\"results\": [{{\"index\": 0, \"absent\": true, \"detail\": \"<brief observation>\"}}]}}",
        item.effective_prompt_plain()
    )
}

/// Parse a VLM absence-check JSON response into `(absent, detail)` tuples.
pub fn parse_absence_response(raw: &str, constraints: &[String]) -> Result<Vec<(bool, String)>> {
    let cleaned = strip_think_blocks(raw);
    let candidates = collect_json_candidates(&cleaned);
    if candidates.is_empty() {
        return Err(EvalError::Judge(format!(
            "absence response contained no JSON object: {}",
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
            .or_else(|| obj.get("checks"))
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
                let absent = eobj
                    .get("absent")
                    .or_else(|| eobj.get("passed"))
                    .or_else(|| eobj.get("omitted"))
                    .and_then(parse_bool_like)
                    .or_else(|| {
                        eobj.get("present")
                            .and_then(parse_bool_like)
                            .map(|present| !present)
                    });
                if let Some(a) = absent
                    && idx < n
                {
                    let detail = eobj
                        .get("detail")
                        .or_else(|| eobj.get("reason"))
                        .and_then(Value::as_str)
                        .map(|s| truncate_chars(s.trim(), 200))
                        .unwrap_or_default();
                    out[idx] = Some((a, detail));
                }
            }
        }
        if out.iter().all(Option::is_some) {
            return Ok(out.into_iter().map(|x| x.unwrap()).collect());
        }
    }
    Err(EvalError::Judge(format!(
        "absence response missing valid boolean results for all {n} constraint(s): {}",
        truncate_chars(&cleaned, 240)
    )))
}

/// Run explicit absence / negative-constraint grading for one item using `backend`.
/// Returns `Ok(None)` when `constraints` is empty.
pub fn grade_absence_item<B: VlmJudgeBackend>(
    backend: &B,
    item: &EvalItem,
    constraints: &[String],
    output: &RgbImage,
    max_side: usize,
) -> Result<Option<AbsenceItemResult>> {
    if constraints.is_empty() {
        return Ok(None);
    }
    let req = VlmRequest {
        prompt: build_absence_prompt(item, constraints),
        images: vec![VlmImage {
            id: "output".to_owned(),
            image: resize_for_vlm(output, max_side)?,
        }],
        videos: Vec::new(),
        max_tokens: DEFAULT_VLM_MAX_TOKENS.max(768),
        temperature: 0.0,
        seed: 0,
    };
    let verdicts = complete_and_parse_with_retry(backend, &req, |raw| {
        parse_absence_response(raw, constraints)
    })?;
    Ok(Some(evaluate_absence_results(constraints, &verdicts)))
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
