//! Structured journey reports, step transcripts, `verdict.txt`, and canonical `receipt.json` output.
use std::{
    path::{Path, PathBuf},
    process::Command,
};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// One executed `cozy` CLI step captured by the journey harness.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StepRecord {
    pub label: String,
    pub argv: Vec<String>,
    pub cwd: String,
    pub exit_code: i32,
    pub duration_ms: u64,
    pub stdout: String,
    pub stderr: String,
}

/// Outcome of one real end-to-end journey.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JourneyReport {
    pub id: String,
    pub title: String,
    pub tier: String,
    pub passed: bool,
    pub duration_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default)]
    pub metrics: serde_json::Value,
    pub steps: Vec<StepRecord>,
}

/// Aggregate summary across all selected journeys in one invocation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SuiteSummary {
    pub verdict: String,
    pub version: String,
    pub started_utc: String,
    pub duration_ms: u64,
    pub total: usize,
    pub passed: usize,
    pub failed: usize,
    pub journeys: Vec<JourneyReport>,
}

/// Canonical release-qualification receipt binding journey results to the exact tested binary,
/// source revision, kernel pins (when available), scope, filter state, and passing cell list.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Receipt {
    pub schema: String,
    pub verdict: String,
    pub version: String,
    pub started_utc: String,
    pub git_sha: String,
    pub tested_binary_sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kernel_schema_hash: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kernel_input_hash: Option<String>,
    pub scope: String,
    pub filtered: bool,
    pub completed_cells: Vec<String>,
}

/// Metadata inputs needed to construct a canonical [`Receipt`].
#[derive(Clone, Debug)]
pub struct ReceiptContext {
    pub cozy_bin: PathBuf,
    pub scope: String,
    pub filtered: bool,
    pub git_sha: Option<String>,
}

/// Resolve an executable path (searching `PATH` when `bin` has no path separators) and compute
/// its lowercase SHA-256 hex digest.
pub fn hash_executable_sha256(bin: &Path) -> std::io::Result<String> {
    let resolved = resolve_executable(bin)?;
    let bytes = std::fs::read(&resolved)?;
    Ok(hex::encode(Sha256::digest(&bytes)))
}

fn resolve_executable(bin: &Path) -> std::io::Result<PathBuf> {
    if bin.components().count() > 1 || bin.is_absolute() {
        return std::fs::canonicalize(bin);
    }
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let candidate = dir.join(bin);
            if candidate.is_file() {
                return std::fs::canonicalize(&candidate).or(Ok(candidate));
            }
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::NotFound,
        format!("could not resolve executable {} on PATH", bin.display()),
    ))
}

fn detect_git_sha(explicit: Option<&str>) -> String {
    if let Some(sha) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        return sha.to_owned();
    }
    if let Ok(sha) = std::env::var("GITHUB_SHA") {
        let trimmed = sha.trim();
        if !trimmed.is_empty() {
            return trimmed.to_owned();
        }
    }
    if let Ok(output) = Command::new("git").args(["rev-parse", "HEAD"]).output()
        && output.status.success()
    {
        let sha = String::from_utf8_lossy(&output.stdout).trim().to_owned();
        if !sha.is_empty() {
            return sha;
        }
    }
    "unknown".to_owned()
}

/// Best-effort probe of `<cozy> __cozy_runtime --print-kernel-pins` to capture kernel pin hashes
/// when supported by the tested binary.
fn probe_kernel_pins(cozy_bin: &Path) -> (Option<String>, Option<String>) {
    let Ok(output) = Command::new(cozy_bin)
        .args(["__cozy_runtime", "--print-kernel-pins"])
        .env_remove("COZY_HOME")
        .output()
    else {
        return (None, None);
    };
    if !output.status.success() {
        return (None, None);
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return (None, None);
    }
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
        let schema = val
            .get("kernel_schema_hash")
            .or_else(|| val.get("schema_hash"))
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let input = val
            .get("kernel_input_hash")
            .or_else(|| val.get("input_hash"))
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        return (schema, input);
    }
    let mut schema = None;
    let mut input = None;
    for line in trimmed.lines() {
        if let Some((k, v)) = line.split_once('=') {
            let key = k.trim();
            let val = v.trim();
            if val.is_empty() {
                continue;
            }
            if matches!(key, "kernel_schema_hash" | "schema_hash") {
                schema = Some(val.to_owned());
            } else if matches!(key, "kernel_input_hash" | "input_hash") {
                input = Some(val.to_owned());
            }
        }
    }
    (schema, input)
}

/// Build a canonical [`Receipt`] from the finished [`SuiteSummary`] and [`ReceiptContext`].
pub fn build_receipt(summary: &SuiteSummary, ctx: &ReceiptContext) -> std::io::Result<Receipt> {
    let tested_binary_sha256 = hash_executable_sha256(&ctx.cozy_bin)?;
    let git_sha = detect_git_sha(ctx.git_sha.as_deref());
    let (kernel_schema_hash, kernel_input_hash) = probe_kernel_pins(&ctx.cozy_bin);
    let completed_cells: Vec<String> = summary
        .journeys
        .iter()
        .filter(|j| j.passed)
        .map(|j| j.id.clone())
        .collect();
    Ok(Receipt {
        schema: "cozy.journey-receipt/1".to_owned(),
        verdict: summary.verdict.clone(),
        version: summary.version.clone(),
        started_utc: summary.started_utc.clone(),
        git_sha,
        tested_binary_sha256,
        kernel_schema_hash,
        kernel_input_hash,
        scope: ctx.scope.clone(),
        filtered: ctx.filtered,
        completed_cells,
    })
}

/// Write per-journey JSON files, `summary.json`, `verdict.txt`, and `receipt.json` into `artifacts_dir`.
pub fn write_suite_summary(
    artifacts_dir: &Path,
    summary: &SuiteSummary,
    receipt_ctx: &ReceiptContext,
) -> std::io::Result<Receipt> {
    std::fs::create_dir_all(artifacts_dir)?;
    for report in &summary.journeys {
        let file = artifacts_dir.join(format!("{}.json", report.id.to_ascii_lowercase()));
        let bytes = serde_json::to_vec_pretty(report).map_err(std::io::Error::other)?;
        std::fs::write(file, bytes)?;
    }
    let summary_bytes = serde_json::to_vec_pretty(summary).map_err(std::io::Error::other)?;
    std::fs::write(artifacts_dir.join("summary.json"), summary_bytes)?;
    std::fs::write(artifacts_dir.join("verdict.txt"), format!("{}\n", summary.verdict))?;
    let receipt = build_receipt(summary, receipt_ctx)?;
    let receipt_bytes = serde_json::to_vec_pretty(&receipt).map_err(std::io::Error::other)?;
    std::fs::write(artifacts_dir.join("receipt.json"), receipt_bytes)?;
    Ok(receipt)
}
