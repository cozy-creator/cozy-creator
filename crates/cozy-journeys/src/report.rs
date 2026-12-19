//! Structured journey reports, step transcripts, and `verdict.txt` output.
use std::path::Path;

use serde::{Deserialize, Serialize};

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

/// Write per-journey JSON files, `summary.json`, and `verdict.txt` into `artifacts_dir`.
pub fn write_suite_summary(artifacts_dir: &Path, summary: &SuiteSummary) -> std::io::Result<()> {
    std::fs::create_dir_all(artifacts_dir)?;
    for report in &summary.journeys {
        let file = artifacts_dir.join(format!("{}.json", report.id.to_ascii_lowercase()));
        let bytes = serde_json::to_vec_pretty(report).map_err(std::io::Error::other)?;
        std::fs::write(file, bytes)?;
    }
    let summary_bytes = serde_json::to_vec_pretty(summary).map_err(std::io::Error::other)?;
    std::fs::write(artifacts_dir.join("summary.json"), summary_bytes)?;
    std::fs::write(artifacts_dir.join("verdict.txt"), format!("{}\n", summary.verdict))?;
    Ok(())
}
