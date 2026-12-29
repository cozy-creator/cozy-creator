//! Pure-Rust benchmark ledger recorder, 10% warm-latency regression judge, and `rc/*`
//! branch version resolver (`xs-279`, preserving `release-gate/ledger.py` & `perf_judge.py`
//! coverage before `release-gate/` is retired).
use std::{
    cmp::Ordering,
    collections::BTreeMap,
    fs::OpenOptions,
    io::Write as _,
    path::{Path, PathBuf},
    process::ExitCode,
};

use clap::Args;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    harness::utc_stamp,
    report::{Receipt, SuiteSummary},
};

/// Schema identifier for benchmark ledger rows emitted by `cozy-journeys bench-record`.
pub const BENCH_LEDGER_SCHEMA: &str = "cozy.bench-ledger/1";
/// Schema identifier for verdicts emitted by `cozy-journeys bench-judge`.
pub const BENCH_JUDGE_SCHEMA: &str = "cozy.bench-judge/1";
/// The verdict on rows that nothing was compared with, as the ledger holds none for their card.
pub const FIRST_ENTRY: &str = "FIRST_ENTRY";
/// Default fail-loud warm latency regression ceiling (10%, matching `release-gate/perf_judge.py`).
pub const DEFAULT_MAX_REGRESSION_PCT: f64 = 10.0;
/// Default rolling baseline window (10 clean runs per SKU, matching `ROLLING_WINDOW`).
pub const DEFAULT_ROLLING_WINDOW: usize = 10;

/// CLI arguments for `cozy-journeys bench-record`.
#[derive(Args, Debug, Clone)]
pub struct BenchRecordArgs {
    /// Candidate artifacts directory (containing `summary.json`/`receipt.json` or `cli/summary.json`).
    #[arg(long, value_name = "DIR")]
    pub candidate: PathBuf,

    /// Output JSONL path (or directory, in which case `<dir>/<sku>/<YYYY-MM>.jsonl` is written).
    #[arg(long, value_name = "PATH")]
    pub out: PathBuf,

    /// Optional GPU SKU tag (e.g. `rtx-pro-6000-blackwell`); overrides `candidate.json`.
    #[arg(long, value_name = "SKU")]
    pub sku: Option<String>,

    /// Append rows to an existing JSONL file instead of overwriting it.
    #[arg(long)]
    pub append: bool,
}

/// CLI arguments for `cozy-journeys bench-judge`.
#[derive(Args, Debug, Clone)]
pub struct BenchJudgeArgs {
    /// Path to the benchmark ledger: a `.jsonl` file, a directory of `.jsonl` files
    /// (`benchmarks/<sku>/*.jsonl`), or a baseline `.json` file.
    #[arg(long, value_name = "PATH")]
    pub ledger: PathBuf,

    /// Candidate artifacts directory (or candidate `.jsonl`/`.json` file).
    #[arg(long, value_name = "PATH")]
    pub candidate: PathBuf,

    /// Optional GPU SKU filter (e.g. `rtx-pro-6000-blackwell`).
    #[arg(long, value_name = "SKU")]
    pub sku: Option<String>,

    /// Maximum allowed warm latency regression percent over rolling baseline median (default: `10.0`).
    #[arg(long, default_value_t = DEFAULT_MAX_REGRESSION_PCT)]
    pub max_regression_pct: f64,

    /// Rolling window of recent clean non-throttled baseline runs per `(sku, cell)` (default: `10`).
    #[arg(long, default_value_t = DEFAULT_ROLLING_WINDOW)]
    pub rolling_window: usize,

    /// Minimum absolute millisecond rise required before flagging a percentage regression (default: `0.0`).
    #[arg(long, default_value_t = 0.0)]
    pub floor_ms: f64,

    /// Allow bootstrapping a genuinely new SKU with zero prior baseline rows in the ledger
    /// (still fails closed on empty candidate files, failed/OOMed rows, or missing/non-positive
    /// timing measurements).
    #[arg(long, visible_alias = "bootstrap-new-sku")]
    pub allow_empty_ledger: bool,

    /// Optional output path to write the structured JSON verdict (`bench-judge.json`).
    #[arg(long, value_name = "FILE")]
    pub out: Option<PathBuf>,
}

/// One append-only benchmark ledger observation recorded from a real journey run.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct LedgerRow {
    #[serde(default = "default_ledger_schema")]
    pub schema: String,
    pub timestamp_utc: String,
    pub sku: String,
    pub cell: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_sha: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tested_binary_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sidecar_schema_hash: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steady_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warm_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sm_mhz: Option<f64>,
    #[serde(default)]
    pub capped: bool,
    #[serde(default)]
    pub throttled: bool,
    #[serde(default = "default_true")]
    pub passed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub stages: BTreeMap<String, f64>,
}

fn default_ledger_schema() -> String {
    BENCH_LEDGER_SCHEMA.to_owned()
}

fn default_true() -> bool {
    true
}

impl LedgerRow {
    /// Primary warm latency metric in milliseconds, preferring steady/warm over execution/total.
    pub fn primary_warm_ms(&self) -> Option<(&'static str, f64)> {
        for (name, val) in [
            ("steady_ms", self.steady_ms),
            ("warm_ms", self.warm_ms),
            ("execution_ms", self.execution_ms),
            ("total_ms", self.total_ms),
        ] {
            if let Some(v) = val
                && v.is_finite()
                && v > 0.0
            {
                return Some((name, v));
            }
        }
        None
    }

    /// Look up a specific timing metric key on this row.
    pub fn metric_by_name(&self, key: &str) -> Option<f64> {
        let val = match key {
            "steady_ms" => self.steady_ms,
            "warm_ms" => self.warm_ms,
            "execution_ms" => self.execution_ms,
            "total_ms" => self.total_ms,
            _ => None,
        };
        val.filter(|v| v.is_finite() && *v > 0.0)
    }

    /// Return the first timing field explicitly present with a non-finite or non-positive value.
    pub fn invalid_timing_field(&self) -> Option<(&'static str, f64)> {
        for (name, val) in [
            ("steady_ms", self.steady_ms),
            ("warm_ms", self.warm_ms),
            ("execution_ms", self.execution_ms),
            ("total_ms", self.total_ms),
        ] {
            if let Some(v) = val
                && (!v.is_finite() || v <= 0.0)
            {
                return Some((name, v));
            }
        }
        None
    }

    /// True if this row is clean enough to serve in a rolling baseline window.
    pub fn is_clean_baseline(&self) -> bool {
        self.passed
            && !self.throttled
            && self.error.is_none()
            && normalize_cell_key(&self.cell).is_some()
            && self.invalid_timing_field().is_none()
            && self.primary_warm_ms().is_some()
    }
}

/// Normalize a benchmark workload/cell key for strict exact matching.
///
/// Canonical journey runs ([`extract_ledger_rows`] / `rows_from_summary`) key cells by journey ID
/// (`J3`, `J6a`, `J6a:dit_2`, ...), whereas legacy `release-gate/ledger.py` rows without a `cell`
/// field derive `<workload.package>/<workload.function>`. Keys are trimmed and validated as
/// non-empty (and `<package>/<function>` keys require non-empty segments on both sides), while
/// distinct key namespaces are NEVER silently skipped or aliased across each other.
pub fn normalize_cell_key(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some((pkg, func)) = trimmed.split_once('/') {
        let pkg = pkg.trim();
        let func = func.trim();
        if pkg.is_empty() || func.is_empty() {
            return None;
        }
        return Some(format!("{pkg}/{func}"));
    }
    Some(trimmed.to_owned())
}

/// Per-stage latency delta between baseline and candidate in milliseconds.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct StageDiff {
    pub stage: String,
    pub baseline_ms: f64,
    pub candidate_ms: f64,
    pub delta_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pct: Option<f64>,
}

/// Outcome of judging one candidate cell against its rolling ledger baseline.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CellJudgeOutcome {
    pub cell: String,
    pub metric: String,
    pub passed: bool,
    pub baseline_median_ms: f64,
    pub baseline_samples: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub candidate_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub raw_regression_pct: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub calibrated_regression_pct: Option<f64>,
    pub clock_scaled: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reasons: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stage_diffs: Vec<StageDiff>,
}

/// Structured verdict emitted by `cozy-journeys bench-judge`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BenchJudgeReport {
    pub schema: String,
    pub verdict: String,
    pub passed: bool,
    pub sku: String,
    pub max_regression_pct: f64,
    pub rolling_window: usize,
    pub evaluated_cells: usize,
    pub passed_cells: usize,
    pub failed_cells: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failures: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cells: Vec<CellJudgeOutcome>,
    pub summary: String,
}

/// Parse `git ls-remote --heads origin 'rc/*'` stdout and return the highest version-sorted
/// `rc/*` branch name (never relying on paged GitHub REST branch listings).
pub fn resolve_latest_rc_branch(ls_remote_output: &str) -> Option<String> {
    let mut branches: Vec<String> = Vec::new();
    for line in ls_remote_output.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let ref_name = trimmed.split_whitespace().nth(1).unwrap_or(trimmed);
        let Some(branch) = ref_name.strip_prefix("refs/heads/") else {
            continue;
        };
        if !branch.starts_with("rc/") || branch.len() <= 3 {
            continue;
        }
        branches.push(branch.to_owned());
    }
    branches.sort_by(|a, b| compare_version_str(a, b));
    branches.dedup();
    branches.pop()
}

/// Natural version comparison matching GNU `sort -V` on `rc/<major>.<minor>.<patch>...` names.
pub fn compare_version_str(a: &str, b: &str) -> Ordering {
    let mut ia = version_tokens(a);
    let mut ib = version_tokens(b);
    loop {
        match (ia.next(), ib.next()) {
            (None, None) => return a.cmp(b),
            (None, Some(_)) => return Ordering::Less,
            (Some(_), None) => return Ordering::Greater,
            (Some(ta), Some(tb)) => {
                let ord = match (ta, tb) {
                    (VerTok::Num(na), VerTok::Num(nb)) => na.cmp(&nb),
                    (VerTok::Text(sa), VerTok::Text(sb)) => sa.cmp(sb),
                    (VerTok::Num(_), VerTok::Text(_)) => Ordering::Greater,
                    (VerTok::Text(_), VerTok::Num(_)) => Ordering::Less,
                };
                if ord != Ordering::Equal {
                    return ord;
                }
            }
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum VerTok<'a> {
    Num(u128),
    Text(&'a str),
}

fn version_tokens(s: &str) -> impl Iterator<Item = VerTok<'_>> {
    let bytes = s.as_bytes();
    let mut pos = 0usize;
    std::iter::from_fn(move || {
        if pos >= bytes.len() {
            return None;
        }
        let start = pos;
        if bytes[pos].is_ascii_digit() {
            while pos < bytes.len() && bytes[pos].is_ascii_digit() {
                pos += 1;
            }
            let num = s[start..pos].parse::<u128>().unwrap_or(0);
            Some(VerTok::Num(num))
        } else {
            while pos < bytes.len() && !bytes[pos].is_ascii_digit() {
                pos += 1;
            }
            Some(VerTok::Text(&s[start..pos]))
        }
    })
}

/// Compute exact median of a non-empty slice of finite values.
pub fn median(vals: &[f64]) -> Option<f64> {
    let mut clean: Vec<f64> = vals.iter().copied().filter(|v| v.is_finite()).collect();
    if clean.is_empty() {
        return None;
    }
    clean.sort_by(|a, b| a.total_cmp(b));
    let mid = clean.len() / 2;
    if clean.len().is_multiple_of(2) {
        Some((clean[mid - 1] + clean[mid]) / 2.0)
    } else {
        Some(clean[mid])
    }
}

/// Raw and SM-clock-calibrated latency ratios (`cand / base`), matching `perf_judge.py:clock_scale_ratio`.
pub fn clock_scale_ratio(
    cand_val: f64,
    base_val: f64,
    cand_mhz: Option<f64>,
    base_mhz: Option<f64>,
    capped: bool,
) -> (f64, f64, bool) {
    if base_val <= 0.0 || !base_val.is_finite() || !cand_val.is_finite() {
        return (1.0, 1.0, false);
    }
    let raw = cand_val / base_val;
    match (capped, cand_mhz, base_mhz) {
        (false, Some(cm), Some(bm)) if cm > 0.0 && bm > 0.0 => {
            let cal = (cand_val * (cm / bm)) / base_val;
            (raw, cal, true)
        }
        _ => (raw, raw, false),
    }
}

/// Compute per-stage deltas sorted by absolute latency impact descending.
pub fn compute_stage_diffs(
    base_stages: &BTreeMap<String, f64>,
    cand_stages: &BTreeMap<String, f64>,
) -> Vec<StageDiff> {
    let mut keys: Vec<&String> = base_stages.keys().chain(cand_stages.keys()).collect();
    keys.sort();
    keys.dedup();
    let mut diffs: Vec<StageDiff> = keys
        .into_iter()
        .map(|stage| {
            let b = base_stages.get(stage).copied().unwrap_or(0.0);
            let c = cand_stages.get(stage).copied().unwrap_or(0.0);
            let delta = c - b;
            let pct = (b > 0.0).then_some(delta / b);
            StageDiff {
                stage: stage.clone(),
                baseline_ms: b,
                candidate_ms: c,
                delta_ms: delta,
                pct,
            }
        })
        .collect();
    diffs.sort_by(|a, b| {
        b.delta_ms
            .abs()
            .total_cmp(&a.delta_ms.abs())
            .then_with(|| a.stage.cmp(&b.stage))
    });
    diffs
}

/// Extract benchmark ledger rows from a candidate artifacts directory (or direct `.jsonl`/`.json` file).
pub fn extract_ledger_rows(
    candidate_path: &Path,
    sku_override: Option<&str>,
) -> Result<Vec<LedgerRow>, String> {
    if candidate_path.is_file() {
        let ext = candidate_path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default();
        if ext.eq_ignore_ascii_case("jsonl") {
            return parse_ledger_jsonl_file(candidate_path, sku_override);
        }
        if ext.eq_ignore_ascii_case("json") {
            let raw = std::fs::read_to_string(candidate_path)
                .map_err(|e| format!("failed to read {}: {e}", candidate_path.display()))?;
            if let Ok(rows) = serde_json::from_str::<Vec<LedgerRow>>(&raw) {
                return Ok(apply_sku_override(rows, sku_override));
            }
            if let Ok(summary) = serde_json::from_str::<SuiteSummary>(&raw) {
                let sku = sku_override.unwrap_or("unknown");
                return Ok(rows_from_summary(&summary, None, sku));
            }
            let val: Value = serde_json::from_str(&raw)
                .map_err(|e| format!("invalid JSON in {}: {e}", candidate_path.display()))?;
            if let Some(rows) = parse_baseline_cells_json(&val, sku_override.unwrap_or("unknown")) {
                return Ok(rows);
            }
            return Err(format!(
                "unsupported candidate JSON format in {}",
                candidate_path.display()
            ));
        }
    }

    if !candidate_path.is_dir() {
        return Err(format!(
            "candidate path {} does not exist or is neither file nor directory",
            candidate_path.display()
        ));
    }

    // Resolve SKU from explicit flag, candidate.json, or fallback "unknown".
    let detected_sku = sku_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| read_sku_from_candidate_json(candidate_path))
        .unwrap_or_else(|| "unknown".to_owned());

    let mut rows = Vec::new();
    let mut found_summary = false;

    for sub in [candidate_path.to_path_buf(), candidate_path.join("cli")] {
        let summary_path = sub.join("summary.json");
        if summary_path.is_file() {
            found_summary = true;
            let summary_raw = std::fs::read_to_string(&summary_path)
                .map_err(|e| format!("failed to read {}: {e}", summary_path.display()))?;
            let summary: SuiteSummary = serde_json::from_str(&summary_raw)
                .map_err(|e| format!("invalid summary.json at {}: {e}", summary_path.display()))?;
            let receipt_path = sub.join("receipt.json");
            let receipt: Option<Receipt> = if receipt_path.is_file() {
                std::fs::read_to_string(&receipt_path)
                    .ok()
                    .and_then(|s| serde_json::from_str(&s).ok())
            } else {
                None
            };
            rows.extend(rows_from_summary(&summary, receipt.as_ref(), &detected_sku));
        }
    }

    if !found_summary {
        let direct_jsonl = candidate_path.join("ledger.jsonl");
        if direct_jsonl.is_file() {
            rows.extend(parse_ledger_jsonl_file(&direct_jsonl, sku_override)?);
        }
    }

    if rows.is_empty() {
        return Err(format!(
            "no journey summary.json or ledger.jsonl rows found under {}",
            candidate_path.display()
        ));
    }
    Ok(rows)
}

fn read_sku_from_candidate_json(dir: &Path) -> Option<String> {
    let p = dir.join("candidate.json");
    let raw = std::fs::read_to_string(p).ok()?;
    let val: Value = serde_json::from_str(&raw).ok()?;
    val.get("sku")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

fn apply_sku_override(mut rows: Vec<LedgerRow>, sku_override: Option<&str>) -> Vec<LedgerRow> {
    if let Some(sku) = sku_override.map(str::trim).filter(|s| !s.is_empty()) {
        for r in &mut rows {
            r.sku = sku.to_owned();
        }
    }
    rows
}

fn rows_from_summary(
    summary: &SuiteSummary,
    receipt: Option<&Receipt>,
    sku: &str,
) -> Vec<LedgerRow> {
    let ts = if !summary.started_utc.is_empty() {
        summary.started_utc.clone()
    } else {
        utc_stamp()
    };
    let git_sha = receipt.map(|r| r.git_sha.clone());
    let tested_binary_sha256 = receipt.map(|r| r.tested_binary_sha256.clone());
    let engine_version = receipt
        .and_then(|r| r.pod_engine_version.clone())
        .or_else(|| Some(summary.version.clone()));
    let sidecar_schema_hash = receipt.and_then(|r| {
        r.pod_sidecar_schema_hash
            .clone()
            .or_else(|| r.sidecar_schema_hash.clone())
            .or_else(|| r.kernel_schema_hash.clone())
    });

    let mut out = Vec::new();
    for j in &summary.journeys {
        let mut stages = BTreeMap::new();
        if let Some(obj) = j.metrics.get("stages").and_then(Value::as_object) {
            for (k, v) in obj {
                if let Some(ms) = v.as_f64() {
                    stages.insert(k.clone(), ms);
                }
            }
        }
        if stages.is_empty() {
            for step in &j.steps {
                if step.duration_ms > 0 {
                    *stages.entry(step.label.clone()).or_insert(0.0) += step.duration_ms as f64;
                }
            }
        }

        let steady_ms = json_f64(&j.metrics, "steady_ms");
        let warm_ms = json_f64(&j.metrics, "warm_ms")
            .or_else(|| json_f64(&j.metrics, "warm_execution_ms"))
            .or_else(|| {
                j.metrics
                    .pointer("/runs/dit_2/execution_ms")
                    .and_then(Value::as_f64)
            });
        let execution_ms = json_f64(&j.metrics, "execution_ms")
            .or_else(|| json_f64(&j.metrics, "dit_first_ms"))
            .or_else(|| (j.duration_ms > 0).then_some(j.duration_ms as f64));
        let total_ms = (j.duration_ms > 0).then_some(j.duration_ms as f64);
        let sm_mhz = json_f64(&j.metrics, "sm_mhz").or_else(|| json_f64(&j.metrics, "sm_mhz_mean"));
        let capped = j.id == "J6a" || j.metrics.get("gpu_limit_bytes").is_some();
        let throttled = j
            .metrics
            .get("throttled")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        // Canonical journey benchmark cell key (`J3`, `J6a`, ...). Legacy `release-gate/ledger.py`
        // rows without an explicit `cell` field derive `<workload.package>/<workload.function>` in
        // `parse_single_ledger_value`; `judge_warm_regression` enforces complete exact key-set
        // coverage and fails closed if namespaces diverge.
        let canonical_cell = normalize_cell_key(&j.id).unwrap_or_else(|| j.id.clone());

        out.push(LedgerRow {
            schema: BENCH_LEDGER_SCHEMA.to_owned(),
            timestamp_utc: ts.clone(),
            sku: sku.to_owned(),
            cell: canonical_cell.clone(),
            git_sha: git_sha.clone(),
            tested_binary_sha256: tested_binary_sha256.clone(),
            engine_version: engine_version.clone(),
            sidecar_schema_hash: sidecar_schema_hash.clone(),
            steady_ms,
            warm_ms,
            execution_ms,
            total_ms,
            sm_mhz,
            capped,
            throttled,
            passed: j.passed,
            error: j.error.clone(),
            stages,
        });

        // Emit sub-cell rows when a journey exposes individual sub-run execution timings (e.g., J6a).
        if let Some(runs) = j.metrics.get("runs").and_then(Value::as_object) {
            for (sub_name, sub_val) in runs {
                if let Some(exec_ms) = sub_val.get("execution_ms").and_then(Value::as_f64)
                    && exec_ms > 0.0
                {
                    out.push(LedgerRow {
                        schema: BENCH_LEDGER_SCHEMA.to_owned(),
                        timestamp_utc: ts.clone(),
                        sku: sku.to_owned(),
                        cell: format!("{canonical_cell}:{sub_name}"),
                        git_sha: git_sha.clone(),
                        tested_binary_sha256: tested_binary_sha256.clone(),
                        engine_version: engine_version.clone(),
                        sidecar_schema_hash: sidecar_schema_hash.clone(),
                        steady_ms: None,
                        warm_ms: Some(exec_ms),
                        execution_ms: Some(exec_ms),
                        total_ms: Some(exec_ms),
                        sm_mhz,
                        capped,
                        throttled,
                        passed: j.passed,
                        error: j.error.clone(),
                        stages: BTreeMap::new(),
                    });
                }
            }
        }
    }
    out
}

fn json_f64(val: &Value, key: &str) -> Option<f64> {
    val.get(key)
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite() && *v > 0.0)
}

/// Write ledger rows as JSONL (one JSON object per line).
pub fn write_ledger_rows(out_path: &Path, rows: &[LedgerRow], append: bool) -> Result<PathBuf, String> {
    let target = if out_path.is_dir() {
        let sku = rows.first().map_or("unknown", |r| r.sku.as_str());
        let ym = current_year_month();
        out_path.join(sku).join(format!("{ym}.jsonl"))
    } else {
        out_path.to_path_buf()
    };
    if let Some(parent) = target.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create directory {}: {e}", parent.display()))?;
    }
    let mut file = OpenOptions::new()
        .create(true)
        .write(true)
        .append(append)
        .truncate(!append)
        .open(&target)
        .map_err(|e| format!("failed to open {} for writing: {e}", target.display()))?;
    for row in rows {
        let line = serde_json::to_string(row)
            .map_err(|e| format!("failed to serialize ledger row: {e}"))?;
        writeln!(file, "{line}")
            .map_err(|e| format!("failed to write ledger row to {}: {e}", target.display()))?;
    }
    Ok(target)
}

fn current_year_month() -> String {
    jiff::Timestamp::now().strftime("%Y-%m").to_string()
}

/// Load baseline rows from a `.jsonl` file, a directory of `.jsonl` files, or a baseline `.json` file.
pub fn load_baseline_ledger(
    ledger_path: &Path,
    sku_filter: Option<&str>,
) -> Result<Vec<LedgerRow>, String> {
    if !ledger_path.exists() {
        return Err(format!(
            "benchmark ledger path {} does not exist",
            ledger_path.display()
        ));
    }
    let mut rows = Vec::new();
    if ledger_path.is_file() {
        let ext = ledger_path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default();
        if ext.eq_ignore_ascii_case("json") {
            let raw = std::fs::read_to_string(ledger_path)
                .map_err(|e| format!("failed to read {}: {e}", ledger_path.display()))?;
            let val: Value = serde_json::from_str(&raw)
                .map_err(|e| format!("invalid JSON in {}: {e}", ledger_path.display()))?;
            if let Ok(parsed) = serde_json::from_value::<Vec<LedgerRow>>(val.clone()) {
                rows.extend(parsed);
            } else if let Some(parsed) = parse_baseline_cells_json(&val, sku_filter.unwrap_or("unknown")) {
                rows.extend(parsed);
            } else {
                return Err(format!(
                    "unrecognized baseline JSON schema in {}",
                    ledger_path.display()
                ));
            }
        } else {
            rows.extend(parse_ledger_jsonl_file(ledger_path, None)?);
        }
    } else if ledger_path.is_dir() {
        let mut files = Vec::new();
        collect_jsonl_files(ledger_path, &mut files)?;
        files.sort();
        for f in files {
            rows.extend(parse_ledger_jsonl_file(&f, None)?);
        }
    }

    if let Some(sku) = sku_filter.map(str::trim).filter(|s| !s.is_empty()) {
        rows.retain(|r| r.sku.is_empty() || r.sku.eq_ignore_ascii_case(sku));
    }
    Ok(rows)
}

fn collect_jsonl_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries = std::fs::read_dir(dir)
        .map_err(|e| format!("failed to read ledger directory {}: {e}", dir.display()))?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            collect_jsonl_files(&p, out)?;
        } else if p.extension().and_then(|e| e.to_str()) == Some("jsonl") {
            out.push(p);
        }
    }
    Ok(())
}

fn parse_ledger_jsonl_file(
    path: &Path,
    sku_override: Option<&str>,
) -> Result<Vec<LedgerRow>, String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let inferred_sku = path
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .filter(|n| !n.is_empty() && *n != "benchmarks")
        .unwrap_or("unknown");

    let mut rows = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let val: Value = serde_json::from_str(trimmed)
            .map_err(|e| format!("{}:{}: invalid JSONL: {e}", path.display(), idx + 1))?;
        if let Some(mut row) = parse_single_ledger_value(&val, inferred_sku) {
            if let Some(sku) = sku_override.map(str::trim).filter(|s| !s.is_empty()) {
                row.sku = sku.to_owned();
            }
            rows.push(row);
        }
    }
    Ok(rows)
}

/// Parse either a native `cozy.bench-ledger/1` row OR a legacy `release-gate/ledger.py` row.
///
/// Workload key resolution:
/// - Native journey rows provide `cell` (e.g. `"J3"`, `"J6a"`, `"J6a:dit_2"`).
/// - Legacy `release-gate/ledger.py` rows omit `cell` and instead encode
///   `/workload/package` + `/workload/function`, normalized as `"<package>/<function>"`.
fn parse_single_ledger_value(val: &Value, default_sku: &str) -> Option<LedgerRow> {
    if val.get("schema").and_then(Value::as_str) == Some(BENCH_LEDGER_SCHEMA)
        && let Ok(mut row) = serde_json::from_value::<LedgerRow>(val.clone())
    {
        if let Some(norm) = normalize_cell_key(&row.cell) {
            row.cell = norm;
        }
        return Some(row);
    }

    let cell = val
        .get("cell")
        .and_then(Value::as_str)
        .and_then(normalize_cell_key)
        .or_else(|| {
            let pkg = val.pointer("/workload/package").and_then(Value::as_str)?.trim();
            let func = val.pointer("/workload/function").and_then(Value::as_str)?.trim();
            if pkg.is_empty() || func.is_empty() {
                return None;
            }
            normalize_cell_key(&format!("{pkg}/{func}"))
        })?;
    let sku = val
        .get("sku")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(default_sku)
        .to_owned();
    let timestamp_utc = val
        .get("timestamp_utc")
        .or_else(|| val.get("at"))
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();

    // Support both millisecond fields and legacy `release-gate/ledger.py` `phases.*_s` fields.
    let steady_ms = json_f64(val, "steady_ms").or_else(|| {
        val.pointer("/phases/steady_s")
            .and_then(Value::as_f64)
            .map(|s| s * 1000.0)
            .filter(|v| v.is_finite() && *v > 0.0)
    });
    let warm_ms = json_f64(val, "warm_ms").or_else(|| {
        val.pointer("/warm/warm_ms")
            .and_then(Value::as_f64)
            .or_else(|| val.pointer("/warm/steady_ms").and_then(Value::as_f64))
            .filter(|v| v.is_finite() && *v > 0.0)
    });
    let execution_ms = json_f64(val, "execution_ms").or_else(|| {
        val.pointer("/phases/execution_s")
            .and_then(Value::as_f64)
            .map(|s| s * 1000.0)
            .filter(|v| v.is_finite() && *v > 0.0)
    });
    let total_ms = json_f64(val, "total_ms").or_else(|| {
        val.pointer("/phases/total_s")
            .and_then(Value::as_f64)
            .map(|s| s * 1000.0)
            .filter(|v| v.is_finite() && *v > 0.0)
    });
    let sm_mhz = json_f64(val, "sm_mhz")
        .or_else(|| val.pointer("/host/sm_mhz_mean").and_then(Value::as_f64))
        .or_else(|| json_f64(val, "clock_mhz"));
    let capped = val
        .get("capped")
        .and_then(Value::as_bool)
        .unwrap_or_else(|| val.pointer("/workload/cap").and_then(Value::as_str).is_some());
    let throttled = match val.get("throttled") {
        Some(Value::Bool(b)) => *b,
        Some(Value::String(s)) => !s.trim().is_empty(),
        _ => false,
    };
    let verdict_ok = val
        .get("verdict")
        .and_then(Value::as_str)
        .is_none_or(|v| !v.eq_ignore_ascii_case("FAIL"));
    let passed = val.get("passed").and_then(Value::as_bool).unwrap_or(verdict_ok);
    let error = val
        .get("error")
        .or_else(|| val.get("reason"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);

    let mut stages = BTreeMap::new();
    if let Some(obj) = val.get("stages").and_then(Value::as_object) {
        for (k, v) in obj {
            if let Some(ms) = v.as_f64() {
                stages.insert(k.clone(), ms);
            }
        }
    } else if let Some(obj) = val.pointer("/phases/stages").and_then(Value::as_object) {
        for (k, v) in obj {
            if let Some(sec) = v.as_f64() {
                stages.insert(k.clone(), sec * 1000.0);
            }
        }
    }

    Some(LedgerRow {
        schema: BENCH_LEDGER_SCHEMA.to_owned(),
        timestamp_utc,
        sku,
        cell,
        git_sha: val.get("git_sha").and_then(Value::as_str).map(str::to_owned),
        tested_binary_sha256: val
            .get("tested_binary_sha256")
            .and_then(Value::as_str)
            .map(str::to_owned),
        engine_version: val
            .get("engine_version")
            .and_then(Value::as_str)
            .map(str::to_owned),
        sidecar_schema_hash: val
            .get("sidecar_schema_hash")
            .and_then(Value::as_str)
            .map(str::to_owned),
        steady_ms,
        warm_ms,
        execution_ms,
        total_ms,
        sm_mhz,
        capped,
        throttled,
        passed,
        error,
        stages,
    })
}

/// Parse a `perf_judge.py`-style baseline JSON document (`{"cells": {"<name>": {...}}}`).
fn parse_baseline_cells_json(val: &Value, default_sku: &str) -> Option<Vec<LedgerRow>> {
    let cells = val.get("cells")?.as_object()?;
    let sku = val
        .get("sku")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(default_sku);
    let mut rows = Vec::new();
    for (cell_name, entry) in cells {
        if let Some(good) = entry.get("good").and_then(Value::as_array) {
            for item in good {
                let mut cloned = item.clone();
                if let Some(obj) = cloned.as_object_mut() {
                    obj.entry("cell".to_owned())
                        .or_insert_with(|| Value::String(cell_name.clone()));
                    obj.entry("sku".to_owned())
                        .or_insert_with(|| Value::String(sku.to_owned()));
                }
                if let Some(row) = parse_single_ledger_value(&cloned, sku) {
                    rows.push(row);
                }
            }
        } else {
            let mut cloned = entry.clone();
            if let Some(obj) = cloned.as_object_mut() {
                obj.entry("cell".to_owned())
                    .or_insert_with(|| Value::String(cell_name.clone()));
                obj.entry("sku".to_owned())
                    .or_insert_with(|| Value::String(sku.to_owned()));
            }
            if let Some(row) = parse_single_ledger_value(&cloned, sku) {
                rows.push(row);
            }
        }
    }
    Some(rows)
}

/// Judge candidate benchmark rows against historical baseline ledger rows using the rolling
/// median window and fail-closed warm latency regression ceiling (default `10.0%`).
///
/// Fail-closed coverage & bootstrap contract:
/// - Empty candidate inputs ALWAYS fail — even when `allow_empty_ledger` (`--bootstrap-new-sku`)
///   is enabled.
/// - Every candidate row MUST carry a valid non-empty cell key, `passed == true`, zero OOM errors,
///   and a valid positive finite latency measurement.
/// - [`FIRST_ENTRY`] is permitted ONLY when `allow_empty_ledger == true` AND the ledger contains ZERO
///   prior clean journey rows for `sku` AND all candidate rows are valid. Nothing was compared, so it isn't `passed`.
/// - Whenever the ledger already has clean baseline rows for `sku`, complete coverage is enforced
///   in BOTH directions: any expected baseline cell missing from the candidate AND any candidate
///   cell without a matching baseline entry (e.g., renamed cell) fails closed rather than silently skipping or bootstrapping.
pub fn judge_warm_regression(
    baseline_rows: &[LedgerRow],
    candidate_rows: &[LedgerRow],
    sku: &str,
    max_regression_pct: f64,
    rolling_window: usize,
    floor_ms: f64,
    allow_empty_ledger: bool,
) -> BenchJudgeReport {
    let window = rolling_window.max(1);
    let limit_pct = if max_regression_pct.is_finite() && max_regression_pct >= 0.0 {
        max_regression_pct
    } else {
        DEFAULT_MAX_REGRESSION_PCT
    };
    let filter_sku = sku.trim();
    let sku_matches = |row_sku: &str| {
        filter_sku.is_empty()
            || filter_sku.eq_ignore_ascii_case("unknown")
            || row_sku.trim().is_empty()
            || row_sku.trim().eq_ignore_ascii_case(filter_sku)
    };

    // Group clean baseline rows for this SKU by normalized cell key preserving chronological order.
    let mut base_by_cell: BTreeMap<String, Vec<&LedgerRow>> = BTreeMap::new();
    for row in baseline_rows {
        if !sku_matches(&row.sku) || !row.is_clean_baseline() {
            continue;
        }
        // `<package>/<function>` rows are the Python release gate's, which is gone: no journey has such a key.
        if let Some(cell) = normalize_cell_key(&row.cell).filter(|cell| !cell.contains('/')) {
            base_by_cell.entry(cell).or_default().push(row);
        }
    }

    let mut failures = Vec::new();
    let mut outcomes = Vec::new();

    // Empty candidate inputs ALWAYS fail closed, even under `--allow-empty-ledger` / `--bootstrap-new-sku`.
    if candidate_rows.is_empty() {
        let msg = format!(
            "candidate contains 0 benchmark rows for sku={sku} (empty candidate cannot pass or bootstrap)"
        );
        return BenchJudgeReport {
            schema: BENCH_JUDGE_SCHEMA.to_owned(),
            verdict: "FAIL".to_owned(),
            passed: false,
            sku: sku.to_owned(),
            max_regression_pct: limit_pct,
            rolling_window: window,
            evaluated_cells: 0,
            passed_cells: 0,
            failed_cells: 0,
            summary: format!("bench-judge FAILED: {msg}"),
            failures: vec![msg],
            cells: outcomes,
        };
    }

    // Validate EVERY candidate row (valid cell key, passed/no-OOM, valid positive finite timing)
    // and index by normalized cell key (latest row wins if duplicate cell names exist).
    let mut cand_by_cell: BTreeMap<String, &LedgerRow> = BTreeMap::new();
    for (idx, row) in candidate_rows.iter().enumerate() {
        let cell_label = match normalize_cell_key(&row.cell) {
            Some(norm) => {
                cand_by_cell.insert(norm.clone(), row);
                norm
            }
            None => {
                failures.push(format!(
                    "candidate row #{idx}: empty or invalid workload/cell key {:?}",
                    row.cell
                ));
                format!("<invalid-row-{idx}>")
            }
        };
        if !row.passed || is_oom_error(row.error.as_deref()) {
            failures.push(format!(
                "{cell_label}: candidate cell failed/OOMed ({})",
                row.error.as_deref().unwrap_or("passed=false")
            ));
        }
        if let Some((field, bad_val)) = row.invalid_timing_field() {
            failures.push(format!(
                "{cell_label}: candidate cell has invalid non-positive timing `{field}`={bad_val}"
            ));
        } else if row.primary_warm_ms().is_none() {
            failures.push(format!(
                "{cell_label}: candidate cell missing a valid positive timing measurement"
            ));
        }
    }

    // Genuinely empty baseline for this SKU: allow a first entry ONLY when explicitly requested AND
    // all candidate rows are valid positive passing measurements.
    if base_by_cell.is_empty() {
        if !failures.is_empty() {
            return BenchJudgeReport {
                schema: BENCH_JUDGE_SCHEMA.to_owned(),
                verdict: "FAIL".to_owned(),
                passed: false,
                sku: sku.to_owned(),
                max_regression_pct: limit_pct,
                rolling_window: window,
                evaluated_cells: 0,
                passed_cells: 0,
                failed_cells: 0,
                summary: format!(
                    "bench-judge FAILED: {} candidate failure(s) with zero baseline rows",
                    failures.len()
                ),
                failures,
                cells: outcomes,
            };
        }
        if allow_empty_ledger {
            return BenchJudgeReport {
                schema: BENCH_JUDGE_SCHEMA.to_owned(),
                verdict: FIRST_ENTRY.to_owned(),
                passed: false,
                sku: sku.to_owned(),
                max_regression_pct: limit_pct,
                rolling_window: window,
                evaluated_cells: 0,
                passed_cells: 0,
                failed_cells: 0,
                failures: vec![],
                cells: outcomes,
                summary: format!(
                    "bench-judge: first entry, not compared: the ledger has no journey's row for sku={sku}; {} candidate row(s) taken",
                    candidate_rows.len()
                ),
            };
        }
        let msg = format!(
            "no comparable baseline rows found in ledger for sku={sku} (pass --allow-empty-ledger / --bootstrap-new-sku only when bootstrapping a new SKU)"
        );
        return BenchJudgeReport {
            schema: BENCH_JUDGE_SCHEMA.to_owned(),
            verdict: "FAIL".to_owned(),
            passed: false,
            sku: sku.to_owned(),
            max_regression_pct: limit_pct,
            rolling_window: window,
            evaluated_cells: 0,
            passed_cells: 0,
            failed_cells: 0,
            summary: format!("bench-judge FAILED: {msg}"),
            failures: vec![msg],
            cells: outcomes,
        };
    }

    // Complete expected coverage enforcement for SKUs with existing baseline history:
    // NEVER silently skip missing expected baseline cells or renamed/unmatched candidate cells,
    // and NEVER fall back to a first entry when the SKU already has baseline rows in the ledger!
    let missing_baseline_cells: Vec<&String> = base_by_cell
        .keys()
        .filter(|cell| !cand_by_cell.contains_key(*cell))
        .collect();
    const MAX_LISTED_MISSING: usize = 10;
    for cell in missing_baseline_cells.iter().take(MAX_LISTED_MISSING) {
        failures.push(format!(
            "{cell}: expected baseline cell missing from candidate (incomplete coverage for sku={sku})"
        ));
    }
    if missing_baseline_cells.len() > MAX_LISTED_MISSING {
        failures.push(format!(
            "{} additional baseline cell(s) missing from candidate for sku={sku} (check workload key compatibility: journey IDs vs legacy <package>/<function>)",
            missing_baseline_cells.len() - MAX_LISTED_MISSING
        ));
    }
    for cell in cand_by_cell.keys() {
        if !base_by_cell.contains_key(cell) {
            failures.push(format!(
                "{cell}: candidate cell has no matching baseline in ledger for sku={sku} (renamed cell or incompatible workload key namespace)"
            ));
        }
    }

    // Evaluate every candidate cell that matches a clean historical baseline cell.
    for (cell, cand) in &cand_by_cell {
        let Some(history) = base_by_cell.get(cell) else {
            continue;
        };
        let recent_start = history.len().saturating_sub(window);
        let recent = &history[recent_start..];
        if recent.is_empty() {
            continue;
        }

        // Pick the highest-priority timing metric available in both baseline window and candidate.
        let metric_choice = ["steady_ms", "warm_ms", "execution_ms", "total_ms"]
            .into_iter()
            .find_map(|key| {
                let b_vals: Vec<f64> = recent.iter().filter_map(|r| r.metric_by_name(key)).collect();
                if b_vals.is_empty() {
                    return None;
                }
                Some((key, b_vals, cand.metric_by_name(key)))
            });

        let Some((metric_name, base_vals, cand_val_opt)) = metric_choice else {
            continue;
        };
        let Some(base_median) = median(&base_vals) else {
            continue;
        };

        let base_clocks: Vec<f64> = recent.iter().filter_map(|r| r.sm_mhz).collect();
        let base_mhz = median(&base_clocks);
        let base_stages = recent
            .iter()
            .rev()
            .find(|r| !r.stages.is_empty())
            .map(|r| &r.stages);
        let empty_stages = BTreeMap::new();
        let stage_diffs = compute_stage_diffs(base_stages.unwrap_or(&empty_stages), &cand.stages);

        let mut cell_reasons = Vec::new();
        if !cand.passed || is_oom_error(cand.error.as_deref()) {
            cell_reasons.push(format!(
                "{cell}: candidate failed where baseline passed ({})",
                cand.error.as_deref().unwrap_or("passed=false")
            ));
        }

        let (raw_pct, cal_pct, clock_scaled) = match cand_val_opt {
            Some(cand_val) => {
                let (raw, cal, scaled) = clock_scale_ratio(
                    cand_val,
                    base_median,
                    cand.sm_mhz,
                    base_mhz,
                    cand.capped,
                );
                let raw_p = (raw - 1.0) * 100.0;
                let cal_p = (cal - 1.0) * 100.0;
                // Strictly > max_regression_pct (with tiny FP tolerance so exact 10.0% passes green).
                if cal_p > limit_pct + 1e-9 && (cand_val - base_median) > floor_ms {
                    let stage_note = format_top_stage_diffs(&stage_diffs, 4);
                    let cal_note = if scaled {
                        format!(" (clock-cal {cal_p:+.1}%, raw {raw_p:+.1}%)")
                    } else {
                        format!(" ({cal_p:+.1}%)")
                    };
                    let mut msg = format!(
                        "{cell}: {metric_name} regressed {base_median:.1}->{cand_val:.1}ms{cal_note}, exceeds +{limit_pct:.1}% ceiling"
                    );
                    if !stage_note.is_empty() {
                        msg.push_str(&format!(" [{stage_note}]"));
                    }
                    cell_reasons.push(msg);
                }
                (Some(raw_p), Some(cal_p), scaled)
            }
            None => {
                cell_reasons.push(format!(
                    "{cell}: candidate missing timing metric `{metric_name}` (baseline median {base_median:.1}ms)"
                ));
                (None, None, false)
            }
        };

        let passed = cell_reasons.is_empty();
        for r in &cell_reasons {
            if !failures.contains(r) {
                failures.push(r.clone());
            }
        }
        outcomes.push(CellJudgeOutcome {
            cell: cell.clone(),
            metric: metric_name.to_owned(),
            passed,
            baseline_median_ms: base_median,
            baseline_samples: base_vals.len(),
            candidate_ms: cand_val_opt,
            raw_regression_pct: raw_pct,
            calibrated_regression_pct: cal_pct,
            clock_scaled,
            reasons: cell_reasons,
            stage_diffs,
        });
    }

    let evaluated_cells = outcomes.len();
    let passed_cells = outcomes.iter().filter(|o| o.passed).count();
    let failed_cells = evaluated_cells - passed_cells;

    if evaluated_cells == 0 && failures.is_empty() {
        failures.push(format!(
            "0 benchmark cells were evaluated against baseline ledger for sku={sku}"
        ));
    }

    let overall_passed = failures.is_empty() && evaluated_cells > 0;
    let verdict = if overall_passed { "PASS" } else { "FAIL" }.to_owned();
    let summary = if overall_passed {
        format!(
            "bench-judge PASS: {passed_cells}/{evaluated_cells} cell(s) within +{limit_pct:.1}% warm latency ceiling (sku={sku})"
        )
    } else {
        format!(
            "bench-judge FAIL: {} regression/failure(s) over +{limit_pct:.1}% warm latency ceiling ({passed_cells}/{evaluated_cells} passed, sku={sku})",
            failures.len()
        )
    };

    BenchJudgeReport {
        schema: BENCH_JUDGE_SCHEMA.to_owned(),
        verdict,
        passed: overall_passed,
        sku: sku.to_owned(),
        max_regression_pct: limit_pct,
        rolling_window: window,
        evaluated_cells,
        passed_cells,
        failed_cells,
        failures,
        cells: outcomes,
        summary,
    }
}

fn is_oom_error(err: Option<&str>) -> bool {
    let Some(msg) = err else {
        return false;
    };
    let lower = msg.to_ascii_lowercase();
    lower.contains("oom")
        || lower.contains("out of memory")
        || lower.contains("out_of_memory")
        || lower.contains("memory_exhausted")
}

fn format_top_stage_diffs(diffs: &[StageDiff], max_stages: usize) -> String {
    if diffs.is_empty() {
        return String::new();
    }
    let mut parts = Vec::new();
    for d in diffs.iter().take(max_stages) {
        let pct_s = d
            .pct
            .map(|p| format!(", {:+.1}%", p * 100.0))
            .unwrap_or_default();
        parts.push(format!(
            "{} {:.0}->{:.0}ms ({:+.0}ms{pct_s})",
            d.stage, d.baseline_ms, d.candidate_ms, d.delta_ms
        ));
    }
    format!("stages: {}", parts.join(", "))
}

/// CLI entrypoint for `cozy-journeys bench-record`.
pub fn run_bench_record(args: &BenchRecordArgs) -> ExitCode {
    let rows = match extract_ledger_rows(&args.candidate, args.sku.as_deref()) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("cozy-journeys bench-record: {err}");
            return ExitCode::FAILURE;
        }
    };
    let written = match write_ledger_rows(&args.out, &rows, args.append) {
        Ok(p) => p,
        Err(err) => {
            eprintln!("cozy-journeys bench-record: {err}");
            return ExitCode::FAILURE;
        }
    };
    println!(
        "cozy-journeys bench-record: wrote {} ledger row(s) to {}",
        rows.len(),
        written.display()
    );
    ExitCode::SUCCESS
}

/// CLI entrypoint for `cozy-journeys bench-judge`.
pub fn run_bench_judge(args: &BenchJudgeArgs) -> ExitCode {
    let candidate_rows = match extract_ledger_rows(&args.candidate, args.sku.as_deref()) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("cozy-journeys bench-judge: failed to load candidate: {err}");
            return ExitCode::FAILURE;
        }
    };
    let effective_sku = args
        .sku
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| candidate_rows.first().map(|r| r.sku.clone()))
        .unwrap_or_else(|| "unknown".to_owned());

    let report = if args.ledger.exists() {
        let baseline_rows = match load_baseline_ledger(&args.ledger, Some(&effective_sku)) {
            Ok(r) => r,
            Err(err) => {
                eprintln!("cozy-journeys bench-judge: failed to load ledger: {err}");
                return ExitCode::FAILURE;
            }
        };
        judge_warm_regression(
            &baseline_rows,
            &candidate_rows,
            &effective_sku,
            args.max_regression_pct,
            args.rolling_window,
            args.floor_ms,
            args.allow_empty_ledger,
        )
    } else if args.allow_empty_ledger {
        judge_warm_regression(
            &[],
            &candidate_rows,
            &effective_sku,
            args.max_regression_pct,
            args.rolling_window,
            args.floor_ms,
            true,
        )
    } else {
        let limit_pct = if args.max_regression_pct.is_finite() && args.max_regression_pct >= 0.0 {
            args.max_regression_pct
        } else {
            DEFAULT_MAX_REGRESSION_PCT
        };
        let msg = format!(
            "benchmark ledger {} does not exist (pass --allow-empty-ledger only when bootstrapping a new SKU)",
            args.ledger.display()
        );
        BenchJudgeReport {
            schema: BENCH_JUDGE_SCHEMA.to_owned(),
            verdict: "FAIL".to_owned(),
            passed: false,
            sku: effective_sku,
            max_regression_pct: limit_pct,
            rolling_window: args.rolling_window.max(1),
            evaluated_cells: 0,
            passed_cells: 0,
            failed_cells: 0,
            summary: format!("bench-judge FAILED: {msg}"),
            failures: vec![msg],
            cells: Vec::new(),
        }
    };

    if let Some(out_path) = &args.out {
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
            && let Err(err) = std::fs::create_dir_all(parent)
        {
            eprintln!(
                "cozy-journeys bench-judge: failed to create output dir {}: {err}",
                parent.display()
            );
            return ExitCode::FAILURE;
        }
        match serde_json::to_vec_pretty(&report) {
            Ok(bytes) => {
                if let Err(err) = std::fs::write(out_path, bytes) {
                    eprintln!(
                        "cozy-journeys bench-judge: failed to write {}: {err}",
                        out_path.display()
                    );
                    return ExitCode::FAILURE;
                }
            }
            Err(err) => {
                eprintln!("cozy-journeys bench-judge: failed to serialize report: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

    println!("{}", report.summary);
    for failure in &report.failures {
        eprintln!("  FAIL: {failure}");
    }
    if report.passed || report.verdict == FIRST_ENTRY {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::report::{JourneyReport, ReceiptContext, write_suite_summary};
    use serde_json::json;

    fn make_row(cell: &str, warm_ms: f64) -> LedgerRow {
        LedgerRow {
            schema: BENCH_LEDGER_SCHEMA.to_owned(),
            timestamp_utc: "20261218T120000Z".to_owned(),
            sku: "rtx-pro-6000-blackwell".to_owned(),
            cell: cell.to_owned(),
            git_sha: Some("5dc496dd06".to_owned()),
            tested_binary_sha256: Some("a".repeat(64)),
            engine_version: Some("0.29.0-dev+g5dc496dd".to_owned()),
            sidecar_schema_hash: Some("0123456789abcdef".to_owned()),
            steady_ms: None,
            warm_ms: Some(warm_ms),
            execution_ms: Some(warm_ms),
            total_ms: Some(warm_ms),
            sm_mhz: None,
            capped: false,
            throttled: false,
            passed: true,
            error: None,
            stages: BTreeMap::new(),
        }
    }

    #[test]
    fn warm_regression_over_10_pct_fails_red() {
        let mut base = make_row("J3", 1000.0);
        base.stages.insert("render base".into(), 600.0);
        base.stages.insert("render edit".into(), 400.0);

        let mut cand_10_1 = make_row("J3", 1101.0);
        cand_10_1.stages.insert("render base".into(), 681.0);
        cand_10_1.stages.insert("render edit".into(), 420.0);

        let report = judge_warm_regression(
            &[base.clone()],
            &[cand_10_1],
            "rtx-pro-6000-blackwell",
            10.0,
            10,
            0.0,
            false,
        );
        assert!(!report.passed, "10.1% warm regression MUST fail red");
        assert_eq!(report.verdict, "FAIL");
        assert_eq!(report.failed_cells, 1);
        assert!(
            report.failures[0].contains("exceeds +10.0% ceiling"),
            "unexpected failure message: {:?}",
            report.failures
        );
        assert!(
            report.failures[0].contains("render base 600->681ms"),
            "expected per-stage diff in failure message: {:?}",
            report.failures
        );

        let cand_20 = make_row("J3", 1200.0);
        let report_20 = judge_warm_regression(
            &[base],
            &[cand_20],
            "rtx-pro-6000-blackwell",
            10.0,
            10,
            0.0,
            false,
        );
        assert!(!report_20.passed, "20% warm regression MUST fail red");
    }

    #[test]
    fn warm_regression_at_or_under_10_pct_passes_green() {
        let base = vec![make_row("J3", 1000.0), make_row("J5", 2000.0)];

        // Exact +10.0% boundary on J3 and +9.9% on J5 must pass green.
        let cand_boundary = vec![make_row("J3", 1100.0), make_row("J5", 2198.0)];
        let report = judge_warm_regression(
            &base,
            &cand_boundary,
            "rtx-pro-6000-blackwell",
            10.0,
            10,
            0.0,
            false,
        );
        assert!(
            report.passed,
            "<= 10.0% warm delta must pass green, got: {:?}",
            report.failures
        );
        assert_eq!(report.verdict, "PASS");
        assert_eq!(report.passed_cells, 2);

        // Speedup (-15%) must pass green.
        let cand_fast = vec![make_row("J3", 850.0), make_row("J5", 1700.0)];
        let report_fast = judge_warm_regression(
            &base,
            &cand_fast,
            "rtx-pro-6000-blackwell",
            10.0,
            10,
            0.0,
            false,
        );
        assert!(report_fast.passed);
        assert_eq!(report_fast.verdict, "PASS");
    }

    #[test]
    fn rolling_window_ignores_throttled_and_uses_last_10_clean_rows() {
        let mut baseline = Vec::new();
        // 5 old slow runs (2000ms) outside rolling window of 10.
        for _ in 0..5 {
            baseline.push(make_row("J3", 2000.0));
        }
        // 10 recent clean runs around 1000ms.
        for _ in 0..10 {
            baseline.push(make_row("J3", 1000.0));
        }
        // Plus throttled spike & failed run that MUST be excluded from baseline.
        let mut throttled = make_row("J3", 5000.0);
        throttled.throttled = true;
        baseline.push(throttled);

        let mut failed = make_row("J3", 5000.0);
        failed.passed = false;
        baseline.push(failed);

        // Candidate at 1120ms (+12% vs recent 1000ms median) MUST fail red!
        let cand = vec![make_row("J3", 1120.0)];
        let report = judge_warm_regression(
            &baseline,
            &cand,
            "rtx-pro-6000-blackwell",
            10.0,
            10,
            0.0,
            false,
        );
        assert!(!report.passed);
        assert_eq!(report.cells[0].baseline_samples, 10);
        assert!((report.cells[0].baseline_median_ms - 1000.0).abs() < 1e-6);
    }

    #[test]
    fn candidate_failure_or_oom_fails_red_even_if_fast() {
        let base = vec![make_row("J6a", 5000.0)];
        let mut cand = make_row("J6a", 500.0);
        cand.passed = false;
        cand.error = Some("CUDA_ERROR_OUT_OF_MEMORY".into());

        let report = judge_warm_regression(
            &base,
            &[cand],
            "rtx-pro-6000-blackwell",
            10.0,
            10,
            0.0,
            false,
        );
        assert!(!report.passed);
        assert_eq!(report.verdict, "FAIL");
    }

    #[test]
    fn sm_clock_normalization_calibrates_cross_pod_clocks() {
        let mut base = make_row("J3", 1000.0);
        base.sm_mhz = Some(2500.0);

        // Candidate ran 12% slower raw (1120ms), but on a 10% slower GPU clock (2250 MHz):
        // calibrated = 1120 * (2250 / 2500) = 1008ms (+0.8% -> PASS).
        let mut cand_slow_pod = make_row("J3", 1120.0);
        cand_slow_pod.sm_mhz = Some(2250.0);
        let ok = judge_warm_regression(
            &[base.clone()],
            &[cand_slow_pod],
            "rtx-pro-6000-blackwell",
            10.0,
            10,
            0.0,
            false,
        );
        assert!(ok.passed, "clock-calibrated +0.8% should pass: {:?}", ok.failures);
        assert!(ok.cells[0].clock_scaled);

        // Candidate ran 5% slower raw (1050ms), on a 10% FASTER GPU clock (2750 MHz):
        // calibrated = 1050 * (2750 / 2500) = 1155ms (+15.5% -> FAIL).
        let mut cand_fast_pod_regressed = make_row("J3", 1050.0);
        cand_fast_pod_regressed.sm_mhz = Some(2750.0);
        let bad = judge_warm_regression(
            &[base],
            &[cand_fast_pod_regressed],
            "rtx-pro-6000-blackwell",
            10.0,
            10,
            0.0,
            false,
        );
        assert!(!bad.passed, "clock-calibrated +15.5% regression MUST fail red");
    }

    #[test]
    fn ledger_record_and_judge_roundtrip_on_disk() {
        let tmp = tempfile::tempdir().unwrap();
        let fake_bin = tmp.path().join("fake-cozy");
        std::fs::write(&fake_bin, b"fake-cozy-binary").unwrap();

        let make_artifacts = |dir: &Path, j3_ms: u64, dit2_ms: u64| {
            let summary = SuiteSummary {
                verdict: "PASS".into(),
                version: "0.29.0-dev+g5dc496dd".into(),
                started_utc: "20261218T120000Z".into(),
                duration_ms: j3_ms + dit2_ms,
                total: 2,
                passed: 2,
                failed: 0,
                pod_verification: None,
                journeys: vec![
                    JourneyReport {
                        id: "J3".into(),
                        title: "Image Chain".into(),
                        tier: "gpu".into(),
                        passed: true,
                        duration_ms: j3_ms,
                        error: None,
                        metrics: json!({ "warm_ms": j3_ms }),
                        steps: vec![],
                    },
                    JourneyReport {
                        id: "J6a".into(),
                        title: "6 GiB VRAM Cap".into(),
                        tier: "gpu".into(),
                        passed: true,
                        duration_ms: dit2_ms,
                        error: None,
                        metrics: json!({
                            "gpu_limit_bytes": 6_442_450_944u64,
                            "runs": {
                                "dit_2": { "execution_ms": dit2_ms }
                            }
                        }),
                        steps: vec![],
                    },
                ],
            };
            let ctx = ReceiptContext {
                cozy_bin: fake_bin.clone(),
                tested_binary_sha256: crate::report::hash_executable_sha256(&fake_bin).unwrap(),
                scope: "gpu".into(),
                filtered: false,
                git_sha: Some("5dc496dd06".into()),
                pod_verification: None,
            };
            write_suite_summary(dir, &summary, &ctx).unwrap();
        };

        let base_dir = tmp.path().join("base-artifacts");
        make_artifacts(&base_dir, 4000, 3000);
        let ledger_file = tmp.path().join("benchmarks/rtx-pro-6000-blackwell/2026-12.jsonl");
        let base_rows = extract_ledger_rows(&base_dir, Some("rtx-pro-6000-blackwell")).unwrap();
        write_ledger_rows(&ledger_file, &base_rows, false).unwrap();

        let loaded =
            load_baseline_ledger(&tmp.path().join("benchmarks"), Some("rtx-pro-6000-blackwell"))
                .unwrap();
        assert!(loaded.iter().any(|r| r.cell == "J3"));
        assert!(loaded.iter().any(|r| r.cell == "J6a:dit_2"));

        // Green candidate (+5% on J3, +8% on J6a:dit_2).
        let green_dir = tmp.path().join("green-artifacts");
        make_artifacts(&green_dir, 4200, 3240);
        let green_rows = extract_ledger_rows(&green_dir, Some("rtx-pro-6000-blackwell")).unwrap();
        let green_report = judge_warm_regression(
            &loaded,
            &green_rows,
            "rtx-pro-6000-blackwell",
            10.0,
            10,
            0.0,
            false,
        );
        assert!(green_report.passed, "expected green: {:?}", green_report.failures);

        // Red candidate (+15% on J6a:dit_2).
        let red_dir = tmp.path().join("red-artifacts");
        make_artifacts(&red_dir, 4100, 3450);
        let red_rows = extract_ledger_rows(&red_dir, Some("rtx-pro-6000-blackwell")).unwrap();
        let red_report = judge_warm_regression(
            &loaded,
            &red_rows,
            "rtx-pro-6000-blackwell",
            10.0,
            10,
            0.0,
            false,
        );
        assert!(!red_report.passed, "expected red on +15% J6a:dit_2 regression");
        assert!(red_report.failures.iter().any(|f| f.contains("J6a:dit_2")));
    }

    #[test]
    fn legacy_release_gate_ledger_jsonl_and_baseline_json_compat() {
        let tmp = tempfile::tempdir().unwrap();
        let legacy_jsonl = tmp.path().join("2026-12.jsonl");
        std::fs::write(
            &legacy_jsonl,
            concat!(
                r#"{"sku":"h200","cell":"J3","phases":{"steady_s":2.5,"execution_s":3.0},"throttled":"","verdict":"PASS"}"#,
                "\n"
            ),
        )
        .unwrap();

        let rows = load_baseline_ledger(&legacy_jsonl, Some("h200")).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].steady_ms, Some(2500.0));

        // Legacy perf_judge baseline JSON format.
        let baseline_json = tmp.path().join("baseline.json");
        std::fs::write(
            &baseline_json,
            r#"{"sku":"h200","cells":{"J3":{"warm_ms":2500,"status":"completed"}}}"#,
        )
        .unwrap();
        let json_rows = load_baseline_ledger(&baseline_json, Some("h200")).unwrap();
        assert_eq!(json_rows.len(), 1);
        assert_eq!(json_rows[0].warm_ms, Some(2500.0));
    }

    #[test]
    fn empty_ledger_fail_closed_by_default_and_bootstraps_when_allowed() {
        let cand = vec![make_row("J3", 1000.0)];
        let closed = judge_warm_regression(&[], &cand, "rtx-pro-6000-blackwell", 10.0, 10, 0.0, false);
        assert!(!closed.passed);
        assert_eq!(closed.verdict, "FAIL");

        let boot = judge_warm_regression(&[], &cand, "rtx-pro-6000-blackwell", 10.0, 10, 0.0, true);
        assert!(!boot.passed);
        assert_eq!(boot.verdict, FIRST_ENTRY);
    }

    #[test]
    fn run_bench_judge_missing_or_empty_ledger_fails_closed_unless_explicitly_allowed() {
        let tmp = tempfile::tempdir().unwrap();
        let cand_file = tmp.path().join("candidate.jsonl");
        write_ledger_rows(&cand_file, &[make_row("J3", 1000.0)], false).unwrap();

        let missing_ledger = tmp.path().join("does-not-exist");
        let missing_out = tmp.path().join("missing-judge.json");
        let missing_code = run_bench_judge(&BenchJudgeArgs {
            ledger: missing_ledger.clone(),
            candidate: cand_file.clone(),
            sku: Some("rtx-pro-6000-blackwell".into()),
            max_regression_pct: 10.0,
            rolling_window: 10,
            floor_ms: 0.0,
            allow_empty_ledger: false,
            out: Some(missing_out.clone()),
        });
        assert_eq!(missing_code, ExitCode::FAILURE);
        let missing_report: BenchJudgeReport =
            serde_json::from_slice(&std::fs::read(&missing_out).unwrap()).unwrap();
        assert!(!missing_report.passed);
        assert_eq!(missing_report.verdict, "FAIL");
        assert!(
            missing_report.failures.iter().any(|f| f.contains("does not exist")),
            "expected missing ledger reason, got: {:?}",
            missing_report.failures
        );

        let empty_dir = tmp.path().join("empty-benchmarks");
        std::fs::create_dir_all(&empty_dir).unwrap();
        let empty_out = tmp.path().join("empty-judge.json");
        let empty_code = run_bench_judge(&BenchJudgeArgs {
            ledger: empty_dir,
            candidate: cand_file.clone(),
            sku: Some("rtx-pro-6000-blackwell".into()),
            max_regression_pct: 10.0,
            rolling_window: 10,
            floor_ms: 0.0,
            allow_empty_ledger: false,
            out: Some(empty_out.clone()),
        });
        assert_eq!(empty_code, ExitCode::FAILURE);
        let empty_report: BenchJudgeReport =
            serde_json::from_slice(&std::fs::read(&empty_out).unwrap()).unwrap();
        assert!(!empty_report.passed);
        assert_eq!(empty_report.verdict, "FAIL");

        let boot_out = tmp.path().join("boot-judge.json");
        let boot_code = run_bench_judge(&BenchJudgeArgs {
            ledger: missing_ledger,
            candidate: cand_file,
            sku: Some("rtx-pro-6000-blackwell".into()),
            max_regression_pct: 10.0,
            rolling_window: 10,
            floor_ms: 0.0,
            allow_empty_ledger: true,
            out: Some(boot_out.clone()),
        });
        assert_eq!(boot_code, ExitCode::SUCCESS);
        let boot_report: BenchJudgeReport =
            serde_json::from_slice(&std::fs::read(&boot_out).unwrap()).unwrap();
        assert!(!boot_report.passed);
        assert_eq!(boot_report.verdict, FIRST_ENTRY);
    }

    #[test]
    fn resolve_latest_rc_branch_handles_over_250_branches_and_version_sort() {
        let mut lines = String::new();
        for i in 0..260 {
            lines.push_str(&format!(
                "0123456789abcdef0123456789abcdef01234567\trefs/heads/feat/branch-{i:03}\n"
            ));
        }
        lines.push_str("1111111111111111111111111111111111111111\trefs/heads/rc/0.9.0\n");
        lines.push_str("2222222222222222222222222222222222222222\trefs/heads/rc/0.10.0\n");
        lines.push_str("3333333333333333333333333333333333333333\trefs/heads/rc/0.29.0\n");
        lines.push_str("4444444444444444444444444444444444444444\trefs/heads/rc/0.30.0\n");
        lines.push_str("5555555555555555555555555555555555555555\trefs/tags/rc/9.9.9\n");

        assert_eq!(
            resolve_latest_rc_branch(&lines).as_deref(),
            Some("rc/0.30.0")
        );

        // Verify 0.10.0 beats 0.9.0 (version sort, not lexicographic!).
        let two = concat!(
            "aaaa\trefs/heads/rc/0.9.0\n",
            "bbbb\trefs/heads/rc/0.10.0\n"
        );
        assert_eq!(resolve_latest_rc_branch(two).as_deref(), Some("rc/0.10.0"));

        // Verify None when no rc/* heads exist.
        assert_eq!(
            resolve_latest_rc_branch("aaaa\trefs/heads/master\nbbbb\trefs/tags/rc/0.29.0\n"),
            None
        );
    }

    #[test]
    fn renamed_missing_cell_empty_candidate_and_invalid_timing_fail_closed() {
        let mut h_j3 = make_row("J3", 100.0);
        h_j3.sku = "rtx-5090".into();
        let mut h_j6a = make_row("J6a", 100.0);
        h_j6a.sku = "rtx-5090".into();
        let history = vec![h_j3.clone(), h_j6a];

        // 1. 25% slowdown on matched J6a -> FAIL.
        let mut c_j6a_slow = make_row("J6a", 125.0);
        c_j6a_slow.sku = "rtx-5090".into();
        let matched = judge_warm_regression(
            &history,
            &[h_j3.clone(), c_j6a_slow],
            "rtx-5090",
            10.0,
            10,
            0.0,
            false,
        );
        assert!(!matched.passed);
        assert_eq!(matched.verdict, "FAIL");
        assert_eq!(matched.evaluated_cells, 2);
        assert_eq!(matched.failed_cells, 1);

        // 2. Renaming the regressed cell (`J6a` -> `J6a-renamed`) MUST FAIL (complete coverage!).
        let mut c_j6a_renamed = make_row("J6a-renamed", 125.0);
        c_j6a_renamed.sku = "rtx-5090".into();
        let partial = judge_warm_regression(
            &history,
            &[h_j3.clone(), c_j6a_renamed.clone()],
            "rtx-5090",
            10.0,
            10,
            0.0,
            false,
        );
        assert!(!partial.passed, "renamed/missing cell must never silently PASS");
        assert_eq!(partial.verdict, "FAIL");
        assert!(
            partial.failures.iter().any(|f| f.contains("J6a") && f.contains("missing")),
            "expected missing baseline cell failure, got: {:?}",
            partial.failures
        );
        assert!(
            partial
                .failures
                .iter()
                .any(|f| f.contains("J6a-renamed") && f.contains("no matching baseline")),
            "expected unmatched candidate cell failure, got: {:?}",
            partial.failures
        );

        // 3. Disjoint candidate against non-empty SKU history MUST FAIL even with bootstrap enabled!
        let disjoint_boot = judge_warm_regression(
            &history,
            &[c_j6a_renamed],
            "rtx-5090",
            10.0,
            10,
            0.0,
            true,
        );
        assert!(
            !disjoint_boot.passed,
            "existing SKU with non-empty baseline must not silently bootstrap on renamed cells"
        );
        assert_eq!(disjoint_boot.verdict, "FAIL");

        // 4. A ledger with only the Python gate's `<package>/<function>` rows for `rtx-5090` holds no journey's: nothing to compare
        //    with, so it fails unless a first entry is allowed, which says that it compared nothing. Beside journeys' rows they count for nothing.
        let mut legacy_row = make_row("qwen-image-2/image", 1200.0);
        legacy_row.sku = "rtx-5090".into();
        let judged = |rows: &[LedgerRow], candidate: &[LedgerRow], first| judge_warm_regression(rows, candidate, "rtx-5090", 10.0, 10, 0.0, first);
        let old = std::slice::from_ref(&legacy_row);
        assert_eq!(judged(old, &[h_j3.clone()], false).verdict, "FAIL");
        let first = judged(old, &[h_j3.clone()], true);
        assert!(first.verdict == FIRST_ENTRY && !first.passed && first.summary.contains("not compared"), "{first:?}");
        let both = judged(&[legacy_row.clone(), h_j3.clone()], &[h_j3.clone()], false);
        assert_eq!((both.verdict.as_str(), both.evaluated_cells), ("PASS", 1), "{both:?}");

        // 5. Empty candidate (`[]`) MUST ALWAYS FAIL — even with `--bootstrap-new-sku` /
        //    `--allow-empty-ledger` on both non-empty and empty ledgers!
        let empty_with_history =
            judge_warm_regression(&history, &[], "rtx-5090", 10.0, 10, 0.0, true);
        assert!(!empty_with_history.passed);
        assert_eq!(empty_with_history.verdict, "FAIL");

        let empty_with_empty_ledger =
            judge_warm_regression(&[], &[], "b300-new", 10.0, 10, 0.0, true);
        assert!(!empty_with_empty_ledger.passed);
        assert_eq!(empty_with_empty_ledger.verdict, "FAIL");
        assert!(
            empty_with_empty_ledger
                .failures
                .iter()
                .any(|f| f.contains("0 benchmark rows")),
            "got: {:?}",
            empty_with_empty_ledger.failures
        );

        // 6. Invalid / non-positive timing rows MUST FAIL even during bootstrap!
        let mut zero_timing = make_row("J3", 100.0);
        zero_timing.sku = "b300-new".into();
        zero_timing.warm_ms = Some(0.0);
        zero_timing.execution_ms = None;
        zero_timing.total_ms = None;
        let bad_boot = judge_warm_regression(&[], &[zero_timing], "b300-new", 10.0, 10, 0.0, true);
        assert!(!bad_boot.passed);
        assert_eq!(bad_boot.verdict, "FAIL");

        // 7. Genuinely new SKU (no prior baseline rows for `b300-new`, even if ledger holds
        //    rows for `rtx-5090`) with valid positive candidate rows -> a first entry!
        let mut valid_new_sku = make_row("J3", 95.0);
        valid_new_sku.sku = "b300-new".into();
        let valid_boot =
            judge_warm_regression(&history, &[valid_new_sku], "b300-new", 10.0, 10, 0.0, true);
        assert!(!valid_boot.passed && valid_boot.failures.is_empty(), "got: {:?}", valid_boot.failures);
        assert_eq!(valid_boot.verdict, FIRST_ENTRY);

        // 8. CLI round-trip with empty candidate JSON `[]` and `--allow-empty-ledger` -> EXIT FAILURE + FAIL verdict file!
        let tmp = tempfile::tempdir().unwrap();
        let empty_cand_path = tmp.path().join("empty.json");
        std::fs::write(&empty_cand_path, "[]").unwrap();
        let history_path = tmp.path().join("history.json");
        std::fs::write(&history_path, serde_json::to_string(&history).unwrap()).unwrap();
        let empty_out = tmp.path().join("empty-verdict.json");
        let empty_code = run_bench_judge(&BenchJudgeArgs {
            ledger: history_path,
            candidate: empty_cand_path,
            sku: Some("rtx-5090".into()),
            max_regression_pct: 10.0,
            rolling_window: 10,
            floor_ms: 0.0,
            allow_empty_ledger: true,
            out: Some(empty_out.clone()),
        });
        assert_eq!(empty_code, ExitCode::FAILURE);
        let empty_rep: BenchJudgeReport =
            serde_json::from_slice(&std::fs::read(&empty_out).unwrap()).unwrap();
        assert!(!empty_rep.passed);
        assert_eq!(empty_rep.verdict, "FAIL");

        // 9. Workload key normalization trims whitespace and rejects empty/malformed keys.
        assert_eq!(normalize_cell_key("  J3  ").as_deref(), Some("J3"));
        assert_eq!(
            normalize_cell_key(" qwen-image-2 / image ").as_deref(),
            Some("qwen-image-2/image")
        );
        assert_eq!(normalize_cell_key("   "), None);
        assert_eq!(normalize_cell_key("/image"), None);
        assert_eq!(normalize_cell_key("qwen-image-2/"), None);
    }
}
