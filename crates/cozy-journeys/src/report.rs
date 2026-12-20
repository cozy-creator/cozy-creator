//! Structured journey reports, step transcripts, `verdict.txt`, and canonical `receipt.json` output.
use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
    process::Command,
};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::harness::{
    JourneyError, PodCandidateVerification, git_sha_matches, probe_executable_kernel_pins,
};

/// Canonical complete cell matrix required by `.github/workflows/cozy-promote.yaml` before a
/// release candidate can be promoted to Latest (`M17`).
pub const REQUIRED_PROMOTION_CELLS: &[&str] = &[
    "J1", "J2", "J3", "J4", "J5", "J6a", "J6b", "J7a", "J7b", "UI-1", "UI-2", "UI-3", "UI-4",
    "UI-5",
];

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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pod_verification: Option<PodCandidateVerification>,
    pub journeys: Vec<JourneyReport>,
}

/// Canonical release-qualification receipt binding journey results to the exact tested binary,
/// source revision, kernel pins (when available), verified pod candidate identity, scope,
/// filter state, and passing cell list.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Receipt {
    pub schema: String,
    pub verdict: String,
    pub version: String,
    pub started_utc: String,
    pub git_sha: String,
    pub tested_binary_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sidecar_schema_hash: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernel_schema_hash: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernel_input_hash: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pod_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pod_engine_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pod_git_sha: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pod_engine_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pod_executor_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pod_sidecar_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pod_sidecar_schema_hash: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pod_sidecar_abi_version: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pod_candidate_verified: Option<bool>,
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
    pub pod_verification: Option<PodCandidateVerification>,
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

/// Build a canonical [`Receipt`] from the finished [`SuiteSummary`] and [`ReceiptContext`].
pub fn build_receipt(summary: &SuiteSummary, ctx: &ReceiptContext) -> std::io::Result<Receipt> {
    let tested_binary_sha256 = hash_executable_sha256(&ctx.cozy_bin)?;
    let git_sha = detect_git_sha(ctx.git_sha.as_deref());
    let pins = probe_executable_kernel_pins(&ctx.cozy_bin);
    let pod = ctx
        .pod_verification
        .as_ref()
        .or(summary.pod_verification.as_ref());
    let sidecar_schema_hash = pod
        .and_then(|p| p.sidecar_schema_hash.clone())
        .or_else(|| pins.schema_hash.clone());
    let kernel_schema_hash = pins.schema_hash.or_else(|| sidecar_schema_hash.clone());
    let kernel_input_hash = pins.input_hash;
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
        sidecar_schema_hash,
        kernel_schema_hash,
        kernel_input_hash,
        pod_name: pod.map(|p| p.pod_name.clone()),
        pod_engine_version: pod.and_then(|p| p.engine_version.clone()),
        pod_git_sha: pod.and_then(|p| p.git_sha.clone()),
        pod_engine_sha256: pod.and_then(|p| p.engine_sha256.clone()),
        pod_executor_sha256: pod.and_then(|p| p.executor_sha256.clone()),
        pod_sidecar_sha256: pod.and_then(|p| p.sidecar_sha256.clone()),
        pod_sidecar_schema_hash: pod.and_then(|p| p.sidecar_schema_hash.clone()),
        pod_sidecar_abi_version: pod.and_then(|p| p.sidecar_abi_version),
        pod_candidate_verified: pod.map(|p| p.verified),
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

/// Candidate identity & coverage rules enforced by `.github/workflows/cozy-promote.yaml` (`M17`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PromotionCandidateSpec {
    pub tag: String,
    pub source_sha: String,
    pub candidate_binary_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernel_pins_digest: Option<String>,
    pub required_cells: Vec<String>,
}

impl PromotionCandidateSpec {
    /// Construct a candidate spec requiring the full canonical `J1–J7b` + `UI-1–UI-5` matrix.
    pub fn canonical(
        tag: impl Into<String>,
        source_sha: impl Into<String>,
        candidate_binary_sha256: impl Into<String>,
        kernel_pins_digest: Option<String>,
    ) -> Self {
        Self {
            tag: tag.into(),
            source_sha: source_sha.into(),
            candidate_binary_sha256: candidate_binary_sha256.into(),
            kernel_pins_digest,
            required_cells: REQUIRED_PROMOTION_CELLS
                .iter()
                .map(|c| (*c).to_owned())
                .collect(),
        }
    }
}

/// Verified promotion summary returned by [`validate_promotion_receipts`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PromotionVerificationSummary {
    pub tag: String,
    pub total_receipts: usize,
    pub gpu_receipts: usize,
    pub verified_cells: Vec<String>,
}

/// Validate canonical `receipt.json` artifacts against a release candidate (`M17`), enforcing the
/// exact fail-closed rules of `.github/workflows/cozy-promote.yaml`:
/// - `schema == "cozy.journey-receipt/1"`, `verdict == "PASS"`, `filtered == false`
/// - Exact `tested_binary_sha256 == candidate_binary_sha256` and `git_sha == source_sha`
/// - Exact `kernel_pins_digest` match (and required on GPU receipts when specified)
/// - GPU receipts require `pod_candidate_verified == true`, matching `pod_git_sha`, and matching `pod_engine_sha256`
/// - Union of `completed_cells` covers ALL required cells (`J1–J7b`, `UI-1–UI-5`).
pub fn validate_promotion_receipts(
    expected: &PromotionCandidateSpec,
    receipts: &[Receipt],
) -> Result<PromotionVerificationSummary, JourneyError> {
    if receipts.is_empty() {
        return Err(JourneyError::Assertion(format!(
            "promotion check for `{}` failed: no canonical receipt.json artifacts supplied",
            expected.tag
        )));
    }
    if expected.candidate_binary_sha256.trim().is_empty() || expected.source_sha.trim().is_empty() {
        return Err(JourneyError::Assertion(format!(
            "promotion spec for `{}` missing candidate_binary_sha256 or source_sha",
            expected.tag
        )));
    }

    let mut verified_cells: BTreeSet<String> = BTreeSet::new();
    let mut gpu_receipts = 0usize;

    for (idx, r) in receipts.iter().enumerate() {
        if r.schema != "cozy.journey-receipt/1" {
            return Err(JourneyError::Assertion(format!(
                "promotion receipt #{idx} unexpected schema {:?} != \"cozy.journey-receipt/1\"",
                r.schema
            )));
        }
        if r.verdict != "PASS" {
            return Err(JourneyError::Assertion(format!(
                "promotion receipt #{idx} verdict is {:?} != \"PASS\"",
                r.verdict
            )));
        }
        if r.filtered {
            return Err(JourneyError::Assertion(format!(
                "promotion receipt #{idx} (scope={}) was filtered (filtered=true); promotion requires unfiltered runs",
                r.scope
            )));
        }
        if !r
            .tested_binary_sha256
            .trim()
            .eq_ignore_ascii_case(expected.candidate_binary_sha256.trim())
        {
            return Err(JourneyError::Assertion(format!(
                "promotion receipt #{idx} tested_binary_sha256 ({}) != candidate `{}` binary SHA-256 ({}) [different release candidate]",
                r.tested_binary_sha256, expected.tag, expected.candidate_binary_sha256
            )));
        }
        if !r
            .git_sha
            .trim()
            .eq_ignore_ascii_case(expected.source_sha.trim())
        {
            return Err(JourneyError::Assertion(format!(
                "promotion receipt #{idx} git_sha ({}) != candidate `{}` source_sha ({}) [different release candidate]",
                r.git_sha, expected.tag, expected.source_sha
            )));
        }

        let scope = r.scope.trim().to_ascii_lowercase();
        let is_gpu = scope == "gpu" || scope == "all";

        if let Some(exp_pin) = expected.kernel_pins_digest.as_deref() {
            let reported_pins: Vec<(&str, &str)> = [
                ("sidecar_schema_hash", r.sidecar_schema_hash.as_deref()),
                ("kernel_schema_hash", r.kernel_schema_hash.as_deref()),
                ("kernel_input_hash", r.kernel_input_hash.as_deref()),
                (
                    "pod_sidecar_schema_hash",
                    r.pod_sidecar_schema_hash.as_deref(),
                ),
            ]
            .into_iter()
            .filter_map(|(k, v)| v.map(str::trim).filter(|s| !s.is_empty()).map(|s| (k, s)))
            .collect();

            if is_gpu && reported_pins.is_empty() {
                return Err(JourneyError::Assertion(format!(
                    "promotion GPU receipt #{idx} omitted kernel_pins_digest (expected {exp_pin:?})"
                )));
            }
            for (field, val) in reported_pins {
                if !val.eq_ignore_ascii_case(exp_pin) {
                    return Err(JourneyError::Assertion(format!(
                        "promotion receipt #{idx} {field} ({val}) != candidate `{}` kernel_pins_digest ({exp_pin}) [different release candidate]",
                        expected.tag
                    )));
                }
            }
        }

        if is_gpu {
            gpu_receipts += 1;
            if r.pod_candidate_verified != Some(true) {
                return Err(JourneyError::Assertion(format!(
                    "promotion GPU receipt #{idx} missing pod_candidate_verified=true"
                )));
            }
            let Some(pod_sha) = r.pod_git_sha.as_deref().map(str::trim).filter(|s| !s.is_empty())
            else {
                return Err(JourneyError::Assertion(format!(
                    "promotion GPU receipt #{idx} missing pod_git_sha"
                )));
            };
            if !git_sha_matches(&expected.source_sha, pod_sha) {
                return Err(JourneyError::Assertion(format!(
                    "promotion GPU receipt #{idx} pod_git_sha ({pod_sha}) != candidate `{}` source_sha ({})",
                    expected.tag, expected.source_sha
                )));
            }
            if let Some(pod_bin) = r
                .pod_engine_sha256
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                && !pod_bin.eq_ignore_ascii_case(expected.candidate_binary_sha256.trim())
            {
                return Err(JourneyError::Assertion(format!(
                    "promotion GPU receipt #{idx} pod_engine_sha256 ({pod_bin}) != candidate `{}` binary SHA-256 ({})",
                    expected.tag, expected.candidate_binary_sha256
                )));
            }
        }

        for cell in &r.completed_cells {
            if !cell.trim().is_empty() {
                verified_cells.insert(cell.trim().to_owned());
            }
        }
    }

    if gpu_receipts == 0 {
        return Err(JourneyError::Assertion(format!(
            "promotion check for `{}` failed: no verified GPU journey receipts found",
            expected.tag
        )));
    }

    let missing: Vec<&str> = expected
        .required_cells
        .iter()
        .map(String::as_str)
        .filter(|cell| !verified_cells.contains(*cell))
        .collect();
    if !missing.is_empty() {
        return Err(JourneyError::Assertion(format!(
            "incomplete journey coverage for `{}`: missing required cell(s): {}",
            expected.tag,
            missing.join(", ")
        )));
    }

    Ok(PromotionVerificationSummary {
        tag: expected.tag.clone(),
        total_receipts: receipts.len(),
        gpu_receipts,
        verified_cells: verified_cells.into_iter().collect(),
    })
}
