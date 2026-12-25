//! J6 (`gpu`) — Hard 6 GiB VRAM Cap Never-OOM Streaming (`J6a`) & Interactive LLM Preemption (`J6b`).
//!
//! - **J6a (`M06`, `M10`):** Captures the machine's prior GPU memory limit via RAII `GpuLimitGuard`
//!   (restoring the exact prior limit and failing loudly if restoration fails), sets
//!   `--gpu-memory-limit 6GiB`, runs a heavy DiT generation + interleaved LLM call + second
//!   DiT take ALL THE WAY through VAE decode, and verifies real execution + measured peak & transient
//!   VRAM telemetry (`<= cap_bytes`, zero OOM counters) + varena fill integrity + non-blank media.
//! - **J6b (`M07`, `M08`, `M09`, `M14`):** Aligns with the unified GPU scheduler (`cr-497`,
//!   Owner decision 2026-12-23): launches a detached background video render (`--action-id j6b_bg`),
//!   polls live run status until it enters denoising (`step >= 1`), fires 3 concurrent foreground
//!   **interactive priority** calls (`cozy route` -> `POST /v1/prompts/route` ->
//!   `RequestPriority::Interactive`), asserts target contended machine placement (`M08`), elevated
//!   interactive effective priority (`M07`), cooperative pause/shrink -> interactive -> resume on
//!   saturated targets (both 1-GPU and multi-GPU gangs), durable single-take idempotency (`M14`),
//!   and multi-GPU nonzero-rank fault isolation (`M09`).
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{
    harness::{
        CozyRunner, DurableRenderObservation, GpuLimitGuard, HarnessConfig, JourneyError,
        ScratchProject, parse_last_json, random_hex, validate_durable_render_idempotency, validate_run_varena_fills,
    },
    journeys::{fetch_run_full, require_gpu_machine, resolve_take_details, run_record},
    media::{VideoVerifyOptions, verify_image, verify_mp4},
};

/// Measured per-run GPU execution & peak VRAM telemetry inspected by `J6a` (`M06`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RunVramTelemetry {
    pub run_ref: String,
    pub execution_ms: u64,
    pub peak_vram_bytes: Option<u64>,
    pub oom_count: u64,
}

impl RunVramTelemetry {
    pub fn as_json(&self) -> Value {
        json!({
            "run": self.run_ref,
            "execution_ms": self.execution_ms,
            "peak_vram_bytes": self.peak_vram_bytes,
            "oom_count": self.oom_count,
        })
    }
}

/// Trace of one foreground interactive request during `J6b` preemption (`M07`, `M08`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InteractiveRequestTrace {
    pub label: String,
    /// Machine where this interactive request actually executed (`M08`).
    pub executed_machine: String,
    /// Priority requested by the client (e.g. `"interactive"`).
    pub requested_priority: String,
    /// Effective priority enforced by the scheduler (MUST be `"interactive"`, `M07`).
    pub effective_priority: String,
    /// Observed latency in milliseconds.
    pub latency_ms: u64,
    /// Non-empty routed model identifier returned by the interactive endpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub routed_model: Option<String>,
}

/// Full observation of `J6b` interactive contention over a live background video render
/// (`M07`, `M08`, `#5151`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct J6bPreemptionObservation {
    /// Target contended machine where background video was running.
    pub target_machine: String,
    pub gpu_count: usize,
    /// Number of GPUs occupied by the background video job (`1..=gpu_count`).
    /// On multi-GPU nodes (`gpu_count >= 2`), `0`/omitted fails closed rather than defaulting to `gpu_count`.
    #[serde(default)]
    pub bg_gpu_width: usize,
    /// Identifier of the background video job/run being observed (`M07`).
    #[serde(default)]
    pub bg_job_id: String,
    /// RFC3339 UTC timestamp recorded immediately before the interactive burst started.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interactive_burst_started_utc: Option<String>,
    /// Denoising step observed on the background video job BEFORE the interactive burst fired.
    pub bg_denoise_step_before_burst: u64,
    /// True ONLY if a correlated pause/stop event for `bg_job_id` occurred at/after burst start
    /// (`M07`).
    pub bg_job_paused_or_preempted: bool,
    /// True ONLY if a correlated permit/VRAM release event for `bg_job_id` occurred at/after
    /// pause and burst start (`M07`).
    #[serde(default)]
    pub bg_job_released: bool,
    /// True ONLY if a correlated resume event for `bg_job_id` occurred at/after pause & release
    /// (`M07`).
    #[serde(default)]
    pub bg_job_resumed: bool,
    /// Count of correlated post-burst preemption lifecycle events observed for `bg_job_id`.
    pub preemption_events: u64,
    pub interactive_sla_ms: u64,
    pub interactive_burst_ms: u64,
    pub interactive_requests: Vec<InteractiveRequestTrace>,
}

/// Observation of multi-GPU nonzero NCCL rank termination & fault isolation (`M09`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MultiGpuFaultIsolationObservation {
    pub affected_gang_id: String,
    pub affected_gpus: Vec<u32>,
    /// Rank terminated inside the affected gang (MUST be `> 0` for nonzero-rank fault test).
    pub terminated_rank: u32,
    pub affected_gang_aborted: bool,
    pub affected_gang_status: String,
    pub abort_nccl_sent_to_affected_survivors: bool,
    pub zombie_ranks_remaining: u32,
    pub affected_gang_resumed_after_fault: bool,
    pub failed_generation: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recovered_generation: Option<u64>,
    pub disjoint_job_id: String,
    pub disjoint_gpus: Vec<u32>,
    pub disjoint_job_survived: bool,
    pub disjoint_job_status: String,
    pub abort_nccl_sent_to_disjoint: bool,
}

/// Validate a single settled GPU run's peak & transient VRAM telemetry against `cap_bytes` (`M06`).
///
/// Checks ALL reported high-water sources (driver peak, time-series transient samples, varena
/// resident/peak observations, and report measured peaks) so even a brief transient spike above
/// `cap_bytes` fails loudly! Also checks varena async-fill integrity (`M10`).
pub fn validate_run_vram_telemetry(
    full: &Value,
    run_ref: &str,
    label: &str,
    cap_bytes: u64,
) -> Result<RunVramTelemetry, JourneyError> {
    if cap_bytes == 0 {
        return Err(JourneyError::Assertion(
            "J6a requires a positive VRAM cap in bytes".into(),
        ));
    }
    let status = full.get("status").and_then(Value::as_str).unwrap_or_default();
    if status != "completed" {
        return Err(JourneyError::Assertion(format!(
            "J6a {label} (run {run_ref}) status={status:?} != completed"
        )));
    }
    if full.pointer("/memo/memoized").and_then(Value::as_bool) == Some(true) {
        return Err(JourneyError::Assertion(format!(
            "J6a {label} (run {run_ref}) was answered from memoization rather than executing on GPU"
        )));
    }
    let execution_ms = full
        .get("execution_ms")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    if execution_ms == 0 {
        return Err(JourneyError::Assertion(format!(
            "J6a {label} (run {run_ref}) reported execution_ms=0 (no real GPU execution proof)"
        )));
    }

    validate_run_varena_fills(full, run_ref)?;

    // Collect peak VRAM from EVERY high-water and transient-sample telemetry path so a brief
    // spike above cap_bytes can NEVER hide behind a lower steady-state or post-run reading.
    let driver_peak = full
        .pointer("/measurements/memory/driver")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|gpu| {
            gpu.get("peak_bytes")
                .or_else(|| gpu.get("high_water_bytes"))
                .or_else(|| gpu.get("peak_allocated_bytes"))
                .and_then(Value::as_u64)
        })
        .max();
    let sample_peak = full
        .pointer("/measurements/memory/samples")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|s| {
            let a = s.get("peak_bytes").and_then(Value::as_u64);
            let b = s.get("used_bytes").and_then(Value::as_u64);
            let c = s.get("allocated_bytes").and_then(Value::as_u64);
            [a, b, c].into_iter().flatten().max()
        })
        .max();
    let direct_peak = [
        full.pointer("/measurements/memory/peak_bytes")
            .and_then(Value::as_u64),
        full.pointer("/measurements/memory/stats/peak_bytes")
            .and_then(Value::as_u64),
    ]
    .into_iter()
    .flatten()
    .max();
    let report_peak = full
        .pointer("/report/measured")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .flat_map(|m| {
            m.get("memory")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
        })
        .filter_map(|mem| mem.get("peak").and_then(Value::as_u64))
        .max();
    let varena_peak = full
        .pointer("/measurements/observations")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|row| row.get("name").and_then(Value::as_str) == Some("kernel.varena"))
        .filter_map(|row| {
            let fields = row.get("fields")?;
            let p = fields.get("peak_bytes").and_then(Value::as_u64);
            let r = fields.get("resident_bytes").and_then(Value::as_u64);
            [p, r].into_iter().flatten().max()
        })
        .max();

    let peak_vram_bytes = [driver_peak, sample_peak, direct_peak, report_peak, varena_peak]
        .into_iter()
        .flatten()
        .max();

    let working_ooms = full
        .pointer("/measurements/memory/stats/working_allocator/ooms")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let swallowed_ooms = full
        .pointer("/measurements/memory/stats/swallowed_ooms")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let oom_count = working_ooms.saturating_add(swallowed_ooms);
    if oom_count > 0 {
        return Err(JourneyError::Assertion(format!(
            "J6a {label} (run {run_ref}) recorded {oom_count} allocator OOM event(s) (working={working_ooms}, swallowed={swallowed_ooms})"
        )));
    }
    if let Some(peak) = peak_vram_bytes
        && peak > cap_bytes
    {
        return Err(JourneyError::Assertion(format!(
            "J6a {label} (run {run_ref}) peak VRAM {peak} bytes exceeded cap {cap_bytes} bytes (transient or sustained spike)"
        )));
    }

    Ok(RunVramTelemetry {
        run_ref: run_ref.to_owned(),
        execution_ms,
        peak_vram_bytes,
        oom_count,
    })
}

/// Validate aggregate `J6a` VRAM suite telemetry across all runs, live NVML readings, and machine
/// logs (`M06`).
pub fn validate_j6a_vram_suite(
    runs: &[RunVramTelemetry],
    live_gpu_used_bytes: Option<u64>,
    logs_text: &str,
    cap_bytes: u64,
    limit_label: &str,
) -> Result<u64, JourneyError> {
    let max_measured_peak_bytes = runs
        .iter()
        .filter_map(|r| r.peak_vram_bytes)
        .max()
        .ok_or_else(|| {
            JourneyError::Assertion(
                "J6a failed: no peak VRAM telemetry (measurements.memory.driver[].peak_bytes, samples, or report.measured[].memory[].peak) was reported by any run".into(),
            )
        })?;
    if max_measured_peak_bytes == 0 {
        return Err(JourneyError::Assertion(
            "J6a failed: measured peak VRAM was 0 bytes (expected real GPU execution under cap)"
                .into(),
        ));
    }
    if max_measured_peak_bytes > cap_bytes {
        return Err(JourneyError::Assertion(format!(
            "J6a peak VRAM exceeded cap: measured {max_measured_peak_bytes} bytes > cap {cap_bytes} bytes ({limit_label})"
        )));
    }
    if let Some(used) = live_gpu_used_bytes
        && used > cap_bytes
    {
        return Err(JourneyError::Assertion(format!(
            "live NVML memory_used_bytes ({used}) exceeded cap ({cap_bytes})"
        )));
    }
    let lower_logs = logs_text.to_ascii_lowercase();
    if logs_text.contains("CUDA_ERROR_OUT_OF_MEMORY") || lower_logs.contains("out of memory") {
        return Err(JourneyError::Assertion(
            "detected OOM string in machine logs during capped VRAM run".into(),
        ));
    }
    Ok(max_measured_peak_bytes)
}

/// Validate `J6b` interactive priority (`M07`), target machine placement (`M08`), and unified
/// cooperative yield/preemption (`cr-497`, Owner decision 2026-12-23): when background work
/// saturates all GPUs (`bg_width == gpu_count`, whether 1-GPU or multi-GPU gang), require
/// correlated pause/release/resume proof + SLA; when free GPUs exist (`bg_width < gpu_count`),
/// enforce SLA and validate any observed preemption lifecycle cleanly.
pub fn validate_j6b_preemption(obs: &J6bPreemptionObservation) -> Result<(), JourneyError> {
    if obs.gpu_count == 0 {
        return Err(JourneyError::Assertion(format!("J6b requires >= 1 GPU on `{}`, found 0", obs.target_machine)));
    }
    let bg_width = if obs.bg_gpu_width > 0 {
        obs.bg_gpu_width
    } else if obs.gpu_count == 1 {
        1
    } else {
        return Err(JourneyError::Assertion(format!(
            "J6b placement width proof missing (M07 / #5180): background job `{}` on {}-GPU machine `{}` did not report `gpu_width` (refusing to default to gpu_count={})",
            obs.bg_job_id, obs.gpu_count, obs.target_machine, obs.gpu_count
        )));
    };
    if bg_width > obs.gpu_count {
        return Err(JourneyError::Assertion(format!(
            "J6b placement width invalid (M07 / #5180): background job `{}` reported gpu_width={bg_width} > gpu_count={} on `{}`",
            obs.bg_job_id, obs.gpu_count, obs.target_machine
        )));
    }
    if obs.bg_denoise_step_before_burst < 1 {
        return Err(JourneyError::Assertion(format!(
            "J6b background video render on `{}` had not entered denoising (step={} < 1) before interactive burst",
            obs.target_machine, obs.bg_denoise_step_before_burst
        )));
    }
    if obs.interactive_requests.is_empty() {
        return Err(JourneyError::Assertion(
            "J6b requires at least one interactive request during active background denoising"
                .into(),
        ));
    }

    let mut max_call_ms = 0u64;
    for req in &obs.interactive_requests {
        if req
            .routed_model
            .as_deref()
            .is_none_or(|s| s.trim().is_empty())
        {
            return Err(JourneyError::Assertion(format!(
                "J6b interactive request `{}` returned no routed model",
                req.label
            )));
        }
        // M08: interactive request MUST report observed placement on the target contended machine
        // (missing placement fails closed; never fabricate target_machine).
        let exec_machine = req.executed_machine.trim();
        if exec_machine.is_empty() {
            return Err(JourneyError::Assertion(format!(
                "J6b placement proof missing (M08): interactive request `{}` did not report an observed executed_machine (expected target contended machine {:?})",
                req.label, obs.target_machine
            )));
        }
        if exec_machine != obs.target_machine.trim() {
            return Err(JourneyError::Assertion(format!(
                "J6b placement violation (M08): interactive request `{}` executed on machine {:?} instead of target contended machine {:?}",
                req.label, req.executed_machine, obs.target_machine
            )));
        }
        // M07: interactive effective priority MUST be explicitly observed as `"interactive"`.
        let eff = req.effective_priority.trim().to_ascii_lowercase();
        if eff.is_empty() {
            return Err(JourneyError::Assertion(format!(
                "J6b interactive priority proof missing (M07): request `{}` did not report an observed effective_priority (requested {:?}, expected \"interactive\")",
                req.label, req.requested_priority
            )));
        }
        if eff != "interactive" {
            return Err(JourneyError::Assertion(format!(
                "J6b interactive priority disabled (M07): request `{}` ran with effective_priority={:?} (requested {:?}, expected \"interactive\")",
                req.label, req.effective_priority, req.requested_priority
            )));
        }
        max_call_ms = max_call_ms.max(req.latency_ms);
    }

    // M07: require a concrete background job id and a valid burst start timestamp.
    if obs.bg_job_id.trim().is_empty() {
        return Err(JourneyError::Assertion(format!(
            "J6b background correlation missing (M07): background video job id on `{}` is empty (cannot correlate preemption events)",
            obs.target_machine
        )));
    }
    let burst_ts_valid = obs
        .interactive_burst_started_utc
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .is_some_and(|s| s.parse::<jiff::Timestamp>().is_ok());
    if !burst_ts_valid {
        return Err(JourneyError::Assertion(format!(
            "J6b timing proof missing (M07): interactive_burst_started_utc on `{}` is missing or invalid (cannot prove preemption occurred after burst started)",
            obs.target_machine
        )));
    }

    let any_preempt = obs.bg_job_paused_or_preempted || obs.bg_job_released || obs.bg_job_resumed || obs.preemption_events > 0;
    let complete_preempt = obs.bg_job_paused_or_preempted && obs.bg_job_released && obs.bg_job_resumed && obs.preemption_events > 0;
    let saturated = bg_width >= obs.gpu_count;

    if (saturated && !complete_preempt) || (any_preempt && !complete_preempt) {
        return Err(JourneyError::Assertion(format!(
            "J6b preemption regression (M07): {bg_width}-GPU job `{}` on {}-GPU `{}` lacked correlated pause/release/resume proof (paused={}, released={}, resumed={}, events={})",
            obs.bg_job_id, obs.gpu_count, obs.target_machine, obs.bg_job_paused_or_preempted, obs.bg_job_released, obs.bg_job_resumed, obs.preemption_events
        )));
    }

    if obs.interactive_burst_ms > obs.interactive_sla_ms || max_call_ms > obs.interactive_sla_ms {
        return Err(JourneyError::Assertion(format!(
            "J6b interactive preemption latency SLA exceeded: burst={}ms, max_call={}ms, SLA={}ms",
            obs.interactive_burst_ms, max_call_ms, obs.interactive_sla_ms
        )));
    }
    Ok(())
}

/// Validate multi-GPU nonzero NCCL rank fault isolation (`M09`):
/// affected gang aborts cleanly with zero zombie ranks while a disjoint healthy job survives
/// untouched and never receives an NCCL abort.
pub fn validate_multigpu_fault_isolation(
    obs: &MultiGpuFaultIsolationObservation,
) -> Result<(), JourneyError> {
    if obs.terminated_rank == 0 {
        return Err(JourneyError::Assertion(format!(
            "M09 fault-isolation check requires terminating a nonzero NCCL rank (got rank 0 on gang `{}`)",
            obs.affected_gang_id
        )));
    }
    if obs.affected_gpus.len() < 2 {
        return Err(JourneyError::Assertion(format!(
            "M09 fault-isolation check requires a multi-GPU affected gang (gang `{}` has {:?})",
            obs.affected_gang_id, obs.affected_gpus
        )));
    }
    if obs.disjoint_gpus.is_empty()
        || obs
            .disjoint_gpus
            .iter()
            .any(|g| obs.affected_gpus.contains(g))
    {
        return Err(JourneyError::Assertion(format!(
            "M09 fault-isolation check requires disjoint GPU sets (affected={:?}, disjoint={:?})",
            obs.affected_gpus, obs.disjoint_gpus
        )));
    }

    if !obs.affected_gang_aborted
        || !matches!(
            obs.affected_gang_status.as_str(),
            "aborted" | "failed_cleanly" | "failed" | "canceled"
        )
    {
        return Err(JourneyError::Assertion(format!(
            "M09 nonzero rank {} termination failed to abort affected gang `{}` cleanly (aborted={}, status={:?})",
            obs.terminated_rank,
            obs.affected_gang_id,
            obs.affected_gang_aborted,
            obs.affected_gang_status
        )));
    }
    if !obs.abort_nccl_sent_to_affected_survivors {
        return Err(JourneyError::Assertion(format!(
            "M09 affected gang `{}` surviving rank(s) did not receive AbortNcclComm after rank {} death (risk of NCCL collective hang)",
            obs.affected_gang_id, obs.terminated_rank
        )));
    }
    if obs.zombie_ranks_remaining > 0 {
        return Err(JourneyError::Assertion(format!(
            "M09 affected gang `{}` leaked {} zombie rank(s) after rank {} termination",
            obs.affected_gang_id, obs.zombie_ranks_remaining, obs.terminated_rank
        )));
    }
    if obs.affected_gang_resumed_after_fault {
        return Err(JourneyError::Assertion(format!(
            "M09 affected gang `{}` illegally resumed surviving rank(s) after rank {} death",
            obs.affected_gang_id, obs.terminated_rank
        )));
    }
    if let Some(rec_gen) = obs.recovered_generation
        && rec_gen <= obs.failed_generation
    {
        return Err(JourneyError::Assertion(format!(
            "M09 communicator recovery reused stale generation {rec_gen} <= failed generation {}",
            obs.failed_generation
        )));
    }

    if obs.abort_nccl_sent_to_disjoint {
        return Err(JourneyError::Assertion(format!(
            "M09 fault-isolation breach: AbortNcclComm leaked to disjoint healthy job `{}` on GPUs {:?}",
            obs.disjoint_job_id, obs.disjoint_gpus
        )));
    }
    if !obs.disjoint_job_survived
        || !matches!(
            obs.disjoint_job_status.as_str(),
            "completed" | "succeeded" | "running"
        )
    {
        return Err(JourneyError::Assertion(format!(
            "M09 fault-isolation breach: disjoint healthy job `{}` on GPUs {:?} did not survive rank {} termination on gang `{}` (survived={}, status={:?})",
            obs.disjoint_job_id,
            obs.disjoint_gpus,
            obs.terminated_rank,
            obs.affected_gang_id,
            obs.disjoint_job_survived,
            obs.disjoint_job_status
        )));
    }
    Ok(())
}

/// Inputs used to construct a live [`J6bPreemptionObservation`] from `cozy` CLI outputs.
pub struct J6bExtractInput<'a> {
    pub target_machine: &'a str,
    pub gpu_count: usize,
    pub bg_denoise: &'a Value,
    pub route_results: &'a [(&'a str, &'a Value, u64)],
    pub interactive_burst_ms: u64,
    pub interactive_sla_ms: u64,
    pub machine_show: &'a Value,
    pub machine_logs: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PreemptionPhase {
    Pause,
    Release,
    Resume,
}

fn parse_timestamp_value(val: &Value) -> Option<jiff::Timestamp> {
    if let Some(s) = val.as_str() {
        return s.trim().parse::<jiff::Timestamp>().ok();
    }
    val.as_i64()
        .and_then(|ms| jiff::Timestamp::from_millisecond(ms).ok())
}

fn parse_burst_start(bg_denoise: &Value) -> (Option<jiff::Timestamp>, Option<String>) {
    for key in ["burst_started_utc", "burst_started_at", "burst_started_ms"] {
        if let Some(v) = bg_denoise.get(key)
            && let Some(ts) = parse_timestamp_value(v)
        {
            return (Some(ts), Some(ts.to_string()));
        }
    }
    (None, None)
}

fn classify_phase_token(raw: &str) -> Option<PreemptionPhase> {
    let norm = raw
        .trim()
        .trim_matches(|c: char| matches!(c, '"' | '\'' | ',' | ';' | ')' | ']' | '}'))
        .to_ascii_lowercase();
    match norm.as_str() {
        "pause"
        | "paused"
        | "gang_step_stopped"
        | "suspend_gang"
        | "job_paused"
        | "bg_paused"
        | "preempt_pause"
        | "preempt_paused"
        | "tier2_yield_paused" => Some(PreemptionPhase::Pause),
        "release"
        | "released"
        | "ack_yielded"
        | "yield_lender_vram"
        | "permit_released"
        | "vram_released"
        | "job_released"
        | "bg_released"
        | "preempt_released"
        | "tier2_yield_released" => Some(PreemptionPhase::Release),
        "resume"
        | "resumed"
        | "gang_resumed"
        | "lender_restored"
        | "restore_lender"
        | "permit_restored"
        | "job_resumed"
        | "bg_resumed"
        | "preempt_resumed"
        | "tier2_yield_resumed" => Some(PreemptionPhase::Resume),
        _ => None,
    }
}

fn extract_json_preemption_event(
    obj: &serde_json::Map<String, Value>,
    bg_job_id: &str,
) -> Option<(jiff::Timestamp, PreemptionPhase)> {
    let matched_job = [
        "run_id",
        "job_id",
        "bg_run_id",
        "bg_job_id",
        "lender_job_id",
        "victim_job_id",
        "job",
        "run",
    ]
    .into_iter()
    .filter_map(|k| obj.get(k).and_then(Value::as_str))
    .any(|v| v.trim() == bg_job_id);
    if !matched_job {
        return None;
    }
    let ts = [
        "timestamp_utc",
        "timestamp",
        "at",
        "time",
        "ts_ms",
        "timestamp_ms",
    ]
    .into_iter()
    .filter_map(|k| obj.get(k))
    .find_map(parse_timestamp_value)?;
    let phase = ["phase", "event", "kind", "state", "action"]
        .into_iter()
        .filter_map(|k| obj.get(k).and_then(Value::as_str))
        .find_map(classify_phase_token)?;
    Some((ts, phase))
}

fn extract_log_line_timestamp(line: &str) -> Option<jiff::Timestamp> {
    for raw_tok in line.split_whitespace() {
        let cleaned = raw_tok.trim_matches(|c: char| matches!(c, '[' | ']' | '(' | ')' | ',' | ';'));
        if let Ok(ts) = cleaned.parse::<jiff::Timestamp>() {
            return Some(ts);
        }
        if let Some((k, v)) = cleaned.split_once('=')
            && matches!(
                k.to_ascii_lowercase().as_str(),
                "ts" | "time" | "timestamp" | "timestamp_utc" | "at"
            )
        {
            let v_clean = v.trim_matches(|c: char| matches!(c, '"' | '\''));
            if let Ok(ts) = v_clean.parse::<jiff::Timestamp>() {
                return Some(ts);
            }
        }
    }
    None
}

fn log_line_matches_job_id(line: &str, bg_job_id: &str) -> bool {
    for raw_tok in line.split_whitespace() {
        let cleaned = raw_tok
            .trim_matches(|c: char| matches!(c, ',' | ';' | '(' | ')' | '[' | ']' | '{' | '}'));
        let Some((k, v)) = cleaned.split_once('=') else {
            continue;
        };
        let key = k.to_ascii_lowercase();
        if matches!(
            key.as_str(),
            "job"
                | "job_id"
                | "run"
                | "run_id"
                | "bg_job"
                | "bg_job_id"
                | "bg_run"
                | "bg_run_id"
                | "lender_job"
                | "lender_job_id"
                | "victim_job"
                | "victim_job_id"
        ) {
            let val = v.trim_matches(|c: char| matches!(c, '"' | '\''));
            if val == bg_job_id {
                return true;
            }
        }
    }
    false
}

fn extract_log_line_phase(line: &str) -> Option<PreemptionPhase> {
    for raw_tok in line.split_whitespace() {
        let cleaned = raw_tok
            .trim_matches(|c: char| matches!(c, ',' | ';' | '(' | ')' | '[' | ']' | '{' | '}'));
        if let Some((k, v)) = cleaned.split_once('=')
            && matches!(
                k.to_ascii_lowercase().as_str(),
                "phase" | "event" | "kind" | "state" | "action"
            )
            && let Some(phase) = classify_phase_token(v)
        {
            return Some(phase);
        }
    }
    for raw_tok in line.split_whitespace() {
        if raw_tok.contains('=') {
            continue;
        }
        if let Some(phase) = classify_phase_token(raw_tok) {
            return Some(phase);
        }
    }
    None
}

fn extract_log_line_preemption_event(
    line: &str,
    bg_job_id: &str,
) -> Option<(jiff::Timestamp, PreemptionPhase)> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.starts_with('{')
        && let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(trimmed)
    {
        return extract_json_preemption_event(&obj, bg_job_id);
    }
    if !log_line_matches_job_id(trimmed, bg_job_id) {
        return None;
    }
    let ts = extract_log_line_timestamp(trimmed)?;
    let phase = extract_log_line_phase(trimmed)?;
    Some((ts, phase))
}

/// Extract a live [`J6bPreemptionObservation`] from `cozy route` responses, machine status/logs,
/// and the background denoising snapshot.
///
/// Strictly fail-closed:
/// - NEVER fabricates `executed_machine` or `effective_priority` when omitted from responses.
/// - NEVER accepts uncorrelated/stale log strings or `tier2_yield_eta_ms` ETA-only estimates as
///   preemption proof; requires timestamped pause -> release -> resume events for `bg_job_id`
///   occurring at/after `bg_denoise.burst_started_utc`.
pub fn extract_j6b_preemption_observation(input: &J6bExtractInput<'_>) -> J6bPreemptionObservation {
    let bg_job_id = input
        .bg_denoise
        .get("run_id")
        .or_else(|| input.bg_denoise.get("job_id"))
        .or_else(|| input.bg_denoise.get("bg_run_id"))
        .or_else(|| input.bg_denoise.get("bg_job_id"))
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or_default()
        .to_owned();
    let (burst_started_ts, interactive_burst_started_utc) = parse_burst_start(input.bg_denoise);

    let mut correlated_events: Vec<(jiff::Timestamp, PreemptionPhase)> = Vec::new();
    if !bg_job_id.is_empty()
        && let Some(burst_ts) = burst_started_ts
    {
        for line in input.machine_logs.lines() {
            if let Some((ts, phase)) = extract_log_line_preemption_event(line, &bg_job_id)
                && ts >= burst_ts
            {
                correlated_events.push((ts, phase));
            }
        }
        // Structured scheduler preemption event streams (never GPU yield-ETA estimates or
        // uncorrelated `preempted`/`preempting` booleans).
        for ptr in ["/status/preemption_events", "/preemption_events"] {
            if let Some(arr) = input.machine_show.pointer(ptr).and_then(Value::as_array) {
                for item in arr {
                    if let Some(obj) = item.as_object()
                        && let Some((ts, phase)) = extract_json_preemption_event(obj, &bg_job_id)
                        && ts >= burst_ts
                    {
                        correlated_events.push((ts, phase));
                    }
                }
            }
        }
    }

    // Require causal lifecycle ordering at/after burst start: Pause <= Release <= Resume.
    let earliest_pause = correlated_events
        .iter()
        .filter(|(_, p)| *p == PreemptionPhase::Pause)
        .map(|(ts, _)| *ts)
        .min();
    let earliest_release_after_pause = earliest_pause.and_then(|pause_ts| {
        correlated_events
            .iter()
            .filter(|(ts, p)| *p == PreemptionPhase::Release && *ts >= pause_ts)
            .map(|(ts, _)| *ts)
            .min()
    });
    let resumed_after_release = earliest_release_after_pause.is_some_and(|release_ts| {
        correlated_events
            .iter()
            .any(|(ts, p)| *p == PreemptionPhase::Resume && *ts >= release_ts)
    });

    let bg_step = input
        .bg_denoise
        .get("step")
        .and_then(Value::as_u64)
        .unwrap_or(0);

    let interactive_requests = input
        .route_results
        .iter()
        .map(|(label, doc, ms)| {
            let routed_model = doc
                .get("model")
                .or_else(|| doc.get("model_key"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            // Only accept observed execution placement — NEVER fabricate `input.target_machine`.
            let executed_machine = [
                doc.get("executed_machine"),
                doc.get("machine"),
                doc.get("executed_on"),
                doc.get("routed_machine"),
                doc.pointer("/scheduler/executed_machine"),
                doc.pointer("/scheduler/machine"),
                doc.pointer("/execution/machine"),
            ]
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(str::trim)
            .find(|s| !s.is_empty())
            .unwrap_or_default()
            .to_owned();
            // Only accept observed scheduler effective priority — NEVER fabricate `"interactive"`.
            let effective_priority = [
                doc.get("effective_priority"),
                doc.get("scheduler_priority"),
                doc.pointer("/scheduler/effective_priority"),
                doc.pointer("/execution/effective_priority"),
            ]
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(str::trim)
            .find(|s| !s.is_empty())
            .unwrap_or_default()
            .to_owned();
            InteractiveRequestTrace {
                label: (*label).to_owned(),
                executed_machine,
                requested_priority: "interactive".to_owned(),
                effective_priority,
                latency_ms: *ms,
                routed_model,
            }
        })
        .collect();

    let bg_gpu_width = input
        .bg_denoise
        .get("gpu_width")
        .or_else(|| input.bg_denoise.get("width"))
        .or_else(|| input.bg_denoise.get("gpus"))
        .and_then(Value::as_u64)
        .filter(|&w| w > 0)
        .map(|w| w as usize)
        .unwrap_or(usize::from(input.gpu_count == 1));

    J6bPreemptionObservation {
        target_machine: input.target_machine.to_owned(),
        gpu_count: input.gpu_count,
        bg_gpu_width,
        bg_job_id,
        interactive_burst_started_utc,
        bg_denoise_step_before_burst: bg_step,
        bg_job_paused_or_preempted: earliest_pause.is_some(),
        bg_job_released: earliest_release_after_pause.is_some(),
        bg_job_resumed: resumed_after_release,
        preemption_events: correlated_events.len() as u64,
        interactive_sla_ms: input.interactive_sla_ms,
        interactive_burst_ms: input.interactive_burst_ms,
        interactive_requests,
    }
}

pub async fn run_j6a(config: &HarnessConfig, runner: &CozyRunner) -> Result<Value, JourneyError> {
    let machine = require_gpu_machine(config);
    let cap_bytes = api::config::parse_size(&config.gpu_limit).map_err(|e| {
        JourneyError::Assertion(format!("invalid --gpu-limit {:?}: {e}", config.gpu_limit))
    })?;
    if cap_bytes == 0 {
        return Err(JourneyError::Assertion(
            "J6a requires a positive --gpu-limit (e.g. 6GiB)".into(),
        ));
    }

    let mut scratch = ScratchProject::allocate(
        "j6a_vram_cap",
        runner.env().clone(),
        config.keep_on_failure,
    )?;
    let proj_str = scratch.path.to_string_lossy().into_owned();
    let pass = scratch.write_support_file("pass.txt", &format!("cozy-j6a-{}", random_hex(8)))?;

    runner.run_json(
        "create encrypted project for J6a",
        &[
            "new",
            &proj_str,
            "--passphrase-file",
            &pass.to_string_lossy(),
            "--no-open",
            "--json",
        ],
        &scratch.support_dir,
    )?;

    // RAII guard captures the machine's EXACT prior GPU memory limit, verifies the new cap took
    // effect, and restores the exact prior limit on explicit `restore()` (or Drop fallback).
    let limit_guard = GpuLimitGuard::set(runner, &machine, &config.gpu_limit, &scratch.path)?;
    let prior_limit_bytes = limit_guard.prior_limit_bytes();
    let prior_limit_arg = limit_guard.prior_limit_arg().to_owned();

    let img_yaml = format!(
        "capped_dit:\n  kind: image\n  {}:\n    prompt: \"A detailed alpine glacier valley at dawn with dramatic clouds and crisp pine reflections in an emerald lake\"\n    aspect_ratio: \"16:9\"\n    megapixels: 1\n    turbo: true\n    seed: 601\n",
        config.image_tool
    );
    runner.run_ok_stdin(
        "apply J6a capped DiT node",
        &["apply", "-f", "-"],
        &scratch.path,
        &img_yaml,
    )?;

    // 1. Run DiT all the way through VAE decode under 6 GiB cap.
    let dit_start = Instant::now();
    runner.run_ok(
        "render capped_dit under VRAM cap",
        &["render", "capped_dit", "--on", &machine, "--json"],
        &scratch.path,
    )?;
    let dit_ms = dit_start.elapsed().as_millis() as u64;

    // 2. Interleave a 35B MoE LLM call under the SAME 6 GiB VRAM cap.
    let llm_start = Instant::now();
    let llm_out = runner.run_json(
        "qwen4/ask interleaved under VRAM cap",
        &[
            "run",
            "qwen4/ask",
            "--on",
            &machine,
            "prompt=Reply with the single word: READY",
            "thinking:=false",
            "max_tokens=16",
            "--json",
        ],
        &scratch.path,
    )?;
    let llm_ms = llm_start.elapsed().as_millis() as u64;
    let llm_run_ref = run_ref_of(&llm_out, "qwen4/ask")?;

    // 3. Re-render a second DiT take to verify clean swap-back without OOM or wedge.
    runner.run_ok(
        "render second capped_dit take after LLM",
        &[
            "render",
            "capped_dit",
            "--on",
            &machine,
            "--seed",
            "602",
            "--json",
        ],
        &scratch.path,
    )?;

    // Verify decoded media is genuinely non-blank (all the way through VAE decode!).
    let take1 = resolve_take_details(runner, &scratch.path, "capped_dit", 1)?;
    let take2 = resolve_take_details(runner, &scratch.path, "capped_dit", 2)?;
    let (_, m1) = verify_image(&take1.path, 256, 256, 5.0).map_err(JourneyError::Assertion)?;
    let (_, m2) = verify_image(&take2.path, 256, 256, 5.0).map_err(JourneyError::Assertion)?;

    let run1_ref = take1
        .run_number
        .map(|n| n.to_string())
        .ok_or_else(|| JourneyError::Assertion("capped_dit.1 missing run number".into()))?;
    let run2_ref = take2
        .run_number
        .map(|n| n.to_string())
        .ok_or_else(|| JourneyError::Assertion("capped_dit.2 missing run number".into()))?;

    // Inspect real run telemetry (execution proof, peak/transient NVML/allocator VRAM, and OOM counters).
    let run1_telemetry = inspect_run_vram_telemetry(
        runner,
        &scratch.path,
        &run1_ref,
        "capped_dit.1",
        cap_bytes,
    )?;
    let llm_telemetry = inspect_run_vram_telemetry(
        runner,
        &scratch.path,
        &llm_run_ref,
        "qwen4/ask",
        cap_bytes,
    )?;
    let run2_telemetry = inspect_run_vram_telemetry(
        runner,
        &scratch.path,
        &run2_ref,
        "capped_dit.2",
        cap_bytes,
    )?;

    // Inspect live machine status & NVML GPU readings while still under the cap.
    let shown = runner.run_json(
        "machine show after J6a",
        &["machine", "show", &machine, "--json"],
        &scratch.path,
    )?;
    let live_gpu_used_bytes = shown
        .pointer("/gpu_use/gpus")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|g| g.get("memory_used_bytes").and_then(Value::as_u64))
        .max();

    let logs = runner.run_raw(
        "machine logs after J6a",
        &["machine", "logs", &machine, "--lines", "120"],
        &scratch.path,
    )?;

    let max_measured_peak_bytes = validate_j6a_vram_suite(
        &[
            run1_telemetry.clone(),
            llm_telemetry.clone(),
            run2_telemetry.clone(),
        ],
        live_gpu_used_bytes,
        &logs.stdout,
        cap_bytes,
        &config.gpu_limit,
    )?;

    // Explicitly restore the EXACT prior GPU memory limit and surface any restoration failure!
    limit_guard.restore(runner)?;
    let edits = edits_at_card_sizes(config, runner, &scratch, &machine)?;
    scratch.mark_succeeded();
    Ok(json!({
        "machine": machine,
        "edits": edits,
        "gpu_limit": config.gpu_limit,
        "gpu_limit_bytes": cap_bytes,
        "prior_limit_bytes": prior_limit_bytes,
        "prior_limit_restored": prior_limit_arg,
        "max_measured_peak_vram_bytes": max_measured_peak_bytes,
        "live_gpu_used_bytes": live_gpu_used_bytes,
        "dit_first_ms": dit_ms,
        "llm_interleaved_ms": llm_ms,
        "runs": {
            "dit_1": run1_telemetry.as_json(),
            "llm": llm_telemetry.as_json(),
            "dit_2": run2_telemetry.as_json(),
        },
        "take1": m1,
        "take2": m2,
        "machine_state": shown.get("state"),
    }))
}

fn run_ref_of(out: &Value, label: &str) -> Result<String, JourneyError> {
    let run = run_record(out);
    let id = run.get("id").and_then(Value::as_str).map(str::to_owned);
    id.or_else(|| run.get("number").and_then(Value::as_u64).map(|n| n.to_string())).ok_or_else(|| {
        JourneyError::Assertion(format!("{label} output missing run id/number for VRAM telemetry check: {out}"))
    })
}

/// Edits at 4 megapixels with the memory of common cards: of one picture, and with a person from a second one. The
/// references' keys and values are most of what an edit takes. One that can't fit has to say so before it starts.
fn edits_at_card_sizes(
    config: &HarnessConfig,
    runner: &CozyRunner,
    scratch: &ScratchProject,
    machine: &str,
) -> Result<Value, JourneyError> {
    let picture = |name: &str, prompt: &str| {
        let yaml = format!(
            "{name}:\n  kind: image\n  {}:\n    prompt: \"{prompt}\"\n    aspect_ratio: \"1:1\"\n    megapixels: 1\n    turbo: true\n    seed: 611\n",
            config.image_tool
        );
        runner.run_ok_stdin("apply J6a picture to edit", &["apply", "-f", "-"], &scratch.path, &yaml)?;
        runner.run_ok("render J6a picture to edit", &["render", name, "--on", machine, "--json"], &scratch.path)?;
        resolve_take_details(runner, &scratch.path, name, 1)
    };
    let scene = picture("scene", "A woman in a yellow raincoat stands on a harbour wall, fishing boats behind her")?;
    let person = picture("person", "Studio portrait of an old man with a white beard and a blue wool cap, grey background")?;

    let shown = runner.run_json("card of J6a", &["machine", "show", machine, "--json"], &scratch.path)?;
    let card_bytes = shown.pointer("/status/gpus/0/memory_bytes").and_then(Value::as_u64).unwrap_or(u64::MAX);
    let mut done = Vec::new();
    for (limit, swap_fits) in [("12GiB", false), ("16GiB", true), ("24GiB", true)] {
        let cap_bytes = api::config::parse_size(limit)
            .map_err(|e| JourneyError::Assertion(format!("invalid limit {limit:?}: {e}")))?;
        // A card of 24 GB has a little less than 24 GiB.
        if cap_bytes > card_bytes.saturating_add(1 << 30) {
            done.push(json!({"limit": limit, "skipped": "the card has less"}));
            continue;
        }
        let guard = GpuLimitGuard::set(runner, machine, limit, &scratch.path)?;
        for (label, words, second, fits) in [
            ("edit", "The same picture at night, in the rain, a lamp lit behind her.", None, true),
            ("person_swap", "Replace the woman in <a> with the man from <b>. Keep the place, the light and the pose.", Some(&person), swap_fits),
        ] {
            let mut references = vec![json!({"key": "a", "type": "image", "role": "edit"})];
            let mut files = vec!["--file".to_owned(), format!("prompt.references.0.file={}", scene.path.display())];
            if let Some(second) = second {
                references.push(json!({"key": "b", "type": "image"}));
                files.extend(["--file".to_owned(), format!("prompt.references.1.file={}", second.path.display())]);
            }
            let prompt = format!("prompt:={}", json!({"text": words, "references": references}));
            let mut args = vec!["run", config.edit_tool.as_str(), "--on", machine, "--no-enhance", &prompt];
            args.extend(files.iter().map(String::as_str));
            args.extend(["megapixels=4", "turbo:=true", "seed=612", "--json", "-y"]);
            let label = format!("{label} at {limit}");
            if !fits {
                let refused = runner.run_expect_fail(&label, &args, &scratch.path)?;
                let ended = parse_last_json(&refused.stdout)?;
                let why = run_record(&ended).pointer("/reason/message").and_then(Value::as_str).unwrap_or_default();
                if !why.contains("smaller references") {
                    return Err(JourneyError::Assertion(format!("{label} doesn't fit and has to say what would: {ended}")));
                }
                done.push(json!({"run": label, "refused": true}));
                continue;
            }
            let out = runner.run_json(&label, &args, &scratch.path)?;
            let telemetry =
                inspect_run_vram_telemetry(runner, &scratch.path, &run_ref_of(&out, &label)?, &label, cap_bytes)?;
            done.push(json!({"run": label, "telemetry": telemetry.as_json()}));
        }
        guard.restore(runner)?;
    }
    Ok(Value::Array(done))
}

fn inspect_run_vram_telemetry(
    runner: &CozyRunner,
    project_dir: &std::path::Path,
    run_ref: &str,
    label: &str,
    cap_bytes: u64,
) -> Result<RunVramTelemetry, JourneyError> {
    let full = fetch_run_full(runner, project_dir, run_ref)?;
    validate_run_vram_telemetry(&full, run_ref, label, cap_bytes)
}

pub async fn run_j6b(config: &HarnessConfig, runner: &CozyRunner) -> Result<Value, JourneyError> {
    let machine = require_gpu_machine(config);
    let mut scratch = ScratchProject::allocate(
        "j6b_preempt",
        runner.env().clone(),
        config.keep_on_failure,
    )?;
    let proj_str = scratch.path.to_string_lossy().into_owned();
    let pass = scratch.write_support_file("pass.txt", &format!("cozy-j6b-{}", random_hex(8)))?;

    runner.run_json(
        "create encrypted project for J6b",
        &[
            "new",
            &proj_str,
            "--passphrase-file",
            &pass.to_string_lossy(),
            "--no-open",
            "--json",
        ],
        &scratch.support_dir,
    )?;
    // Pin project to `&machine` so `cozy route` (`POST /v1/prompts/route` -> RequestPriority::Interactive)
    // routes directly onto the same multi-GPU machine running the background video render.
    runner.run_ok(
        "pin machine for J6b",
        &["machine", "use", &machine],
        &scratch.path,
    )?;

    // Inspect GPU count: 1-GPU targets verify single-GPU pause -> interactive -> resume; multi-GPU
    // gang targets verify the gang is NEVER suspended/paused for an interactive request (`#5151`).
    let machine_info = runner.run_json(
        "verify GPU topology for J6b",
        &["machine", "show", &machine, "--json"],
        &scratch.path,
    )?;
    let gpu_count = machine_info
        .pointer("/status/gpus")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    if gpu_count == 0 {
        return Err(JourneyError::Assertion(format!(
            "J6b interactive contention check requires >= 1 GPU on `{machine}`, found 0"
        )));
    }

    let vid_yaml = crate::journeys::j5_video_edit::build_video_shot_yaml(
        "bg_video",
        &config.video_tool,
        "A steam locomotive crossing a stone viaduct through misty pine mountains, sweeping tracking camera, rhythmic steam chug",
        4,
        610,
        false,
    );
    runner.run_ok_stdin(
        "apply J6b background video node",
        &["apply", "-f", "-"],
        &scratch.path,
        &vid_yaml,
    )?;

    // 1. Submit background video render detached so we can preempt it while actively denoising.
    let receipt = runner.run_json(
        "submit detached bg_video render",
        &[
            "render",
            "bg_video",
            "--on",
            &machine,
            "--detach",
            "--action-id",
            "j6b_bg",
            "--json",
        ],
        &scratch.path,
    )?;
    let wait_handle = receipt
        .get("handle")
        .and_then(Value::as_str)
        .unwrap_or("render:j6b_bg")
        .to_owned();

    // 2. Poll live run/machine status until the background video job has ACTUALLY entered
    //    denoising steps (`step >= 1`) BEFORE firing foreground interactive requests!
    let mut bg_denoise = wait_for_bg_denoising_step(runner, &scratch.path, &machine, &config.video_tool).await?;
    // 3. Fire 3 concurrent foreground **interactive priority** requests via `cozy route`
    //    (`POST /v1/prompts/route` -> Calcifer `router::route_extended` -> `RequestPriority::Interactive`),
    //    using distinct unique prompts so every call executes live on the pinned machine.
    let salt = random_hex(4);
    let prompt_1 = format!("minimalist ceramic vase in warm morning sunlight [{salt}-1]");
    let prompt_2 = format!("rain-slicked neon Tokyo ramen alley at midnight [{salt}-2]");
    let prompt_3 = format!("vintage brass sextant on weathered nautical chart [{salt}-3]");

    let burst_started_utc = jiff::Timestamp::now().to_string();
    if let Some(obj) = bg_denoise.as_object_mut() {
        obj.insert("burst_started_utc".to_owned(), json!(burst_started_utc));
    }

    let interactive_start = Instant::now();
    let p1 = scratch.path.clone();
    let p2 = scratch.path.clone();
    let p3 = scratch.path.clone();
    let r1 = runner.clone();
    let r2 = runner.clone();
    let r3 = runner.clone();

    let (c1, c2, c3) = tokio::join!(
        tokio::task::spawn_blocking(move || {
            let t = Instant::now();
            let v = r1.run_json(
                "interactive route #1 (RequestPriority::Interactive)",
                &["route", "--kind", "image", "--json", &prompt_1],
                &p1,
            )?;
            Ok::<(Value, u64), JourneyError>((v, t.elapsed().as_millis() as u64))
        }),
        tokio::task::spawn_blocking(move || {
            let t = Instant::now();
            let v = r2.run_json(
                "interactive route #2 (RequestPriority::Interactive)",
                &["route", "--kind", "image", "--json", &prompt_2],
                &p2,
            )?;
            Ok::<(Value, u64), JourneyError>((v, t.elapsed().as_millis() as u64))
        }),
        tokio::task::spawn_blocking(move || {
            let t = Instant::now();
            let v = r3.run_json(
                "interactive route #3 (RequestPriority::Interactive)",
                &["route", "--kind", "image", "--json", &prompt_3],
                &p3,
            )?;
            Ok::<(Value, u64), JourneyError>((v, t.elapsed().as_millis() as u64))
        }),
    );
    let interactive_burst_ms = interactive_start.elapsed().as_millis() as u64;
    let (res1, ms1) = c1.map_err(|e| JourneyError::Assertion(format!("route #1 join error: {e}")))??;
    let (res2, ms2) = c2.map_err(|e| JourneyError::Assertion(format!("route #2 join error: {e}")))??;
    let (res3, ms3) = c3.map_err(|e| JourneyError::Assertion(format!("route #3 join error: {e}")))??;

    // Capture machine status immediately after the interactive burst.
    let post_burst_show = runner
        .run_json(
            "machine show after interactive burst",
            &["machine", "show", &machine, "--json"],
            &scratch.path,
        )
        .unwrap_or_else(|_| json!({}));

    // 4. Wait for background video render to resume and complete cleanly without corruption before
    //    collecting post-burst logs so correlated pause -> release -> resume events are all present.
    runner.run_ok(
        "wait for background video completion",
        &["run", "wait", &wait_handle, "--json"],
        &scratch.path,
    )?;

    let post_burst_logs = runner
        .run_raw(
            "machine logs after interactive burst and bg completion",
            &["machine", "logs", &machine, "--lines", "500"],
            &scratch.path,
        )
        .map(|r| format!("{}\n{}", r.stdout, r.stderr))
        .unwrap_or_default();

    let preemption_obs = extract_j6b_preemption_observation(&J6bExtractInput {
        target_machine: &machine,
        gpu_count,
        bg_denoise: &bg_denoise,
        route_results: &[
            ("route #1", &res1, ms1),
            ("route #2", &res2, ms2),
            ("route #3", &res3, ms3),
        ],
        interactive_burst_ms,
        interactive_sla_ms: config.interactive_sla_ms,
        machine_show: &post_burst_show,
        machine_logs: &post_burst_logs,
    });
    validate_j6b_preemption(&preemption_obs)?;
    let vid1 = resolve_take_details(runner, &scratch.path, "bg_video", 1)?;
    let bg_board_doc = runner.run_json(
        "verify bg_video durable single-take idempotency",
        &["get", "bg_video", "--full", "--json"],
        &scratch.path,
    )?;
    let bg_run_id = bg_denoise
        .get("run_id")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .or_else(|| vid1.run_number.map(|n| n.to_string()))
        .unwrap_or_else(|| "j6b_bg".to_owned());
    validate_durable_render_idempotency(&DurableRenderObservation {
        action_id: "j6b_bg".into(),
        node_name: "bg_video".into(),
        resolved_run_ids: vec![bg_run_id],
        final_run_status: "completed".into(),
        board_nodes_doc: bg_board_doc,
        baseline_take_numbers: vec![],
    })?;
    let vid_metrics = verify_mp4(
        &vid1.path,
        VideoVerifyOptions {
            min_frames: 24,
            expected_frames: None,
            require_motion: true,
            require_non_silent_audio: false,
        },
    )
    .map_err(JourneyError::Assertion)?;

    scratch.mark_succeeded();
    Ok(json!({
        "machine": machine,
        "gpu_count": gpu_count,
        "bg_denoise_observed": bg_denoise,
        "preemption_observation": preemption_obs,
        "interactive_priority_endpoint": "POST /v1/prompts/route (cozy route)",
        "interactive_sla_ms": config.interactive_sla_ms,
        "interactive_burst_ms": interactive_burst_ms,
        "interactive_call_ms": [ms1, ms2, ms3],
        "bg_video_sha256": vid1.sha256,
        "bg_video_metrics": vid_metrics,
    }))
}

/// Calcifer sets "stalled" from the worker's liveness meters. Confirm the same
/// verdict on a second sample in case the heartbeat arrived ahead of the next
/// machine status frame. Time estimates, poll counts and run age are not evidence.
#[derive(Default)]
struct DenoiseWatch {
    stalled: Option<StallSample>,
}

#[derive(PartialEq)]
struct StallSample {
    run: String,
    since_ms: i64,
    stage: String,
    heartbeat_ms: i64,
    completed: u64,
    bytes: u64,
    stage_fraction: Option<f64>,
}

impl DenoiseWatch {
    fn observe(&mut self, run: &Value, machine: &str, tool: &str) -> Result<Option<Value>, JourneyError> {
        let id = run["id"].as_str().filter(|s| !s.is_empty()).ok_or_else(|| {
            JourneyError::Assertion("background video run is missing its id".into())
        })?;
        let status = run["status"].as_str().unwrap_or_default();
        // The optional prompt enhancer can finish in this project before
        // Calcifer submits the video. Its completion is not the video's.
        let target = run["target"].as_str().unwrap_or_default();
        let bare_target = target.split('@').next().unwrap_or_default();
        let is_video = bare_target.trim_start_matches("_/") == tool.trim_start_matches("_/");
        if !is_video && status == "completed" {
            self.stalled = None;
            return Ok(None);
        }
        if matches!(status, "failed" | "canceled" | "completed") {
            return Err(JourneyError::Assertion(format!(
                "background video render {id} ended with status={status} before J6b observed active denoising"
            )));
        }

        let progress = run.get("progress").filter(|v| !v.is_null()).cloned()
            .map(serde_json::from_value::<api::calcifer::Progress>)
            .transpose()
            .map_err(|e| JourneyError::Assertion(format!("invalid progress for {id}: {e}")))?
            .unwrap_or_default();
        if let Some(since) = run.pointer("/stalled/since_ms").and_then(Value::as_i64)
            && run.pointer("/stalled/machine").and_then(Value::as_str) == Some(machine)
        {
            let sample = StallSample {
                run: id.to_owned(),
                since_ms: since,
                stage: progress.stage.clone(),
                heartbeat_ms: progress.at_ms,
                completed: progress.completed,
                bytes: progress.bytes_done,
                stage_fraction: progress.stage_fraction,
            };
            if self.stalled.as_ref() == Some(&sample) {
                return Err(JourneyError::Assertion(format!(
                    "background video render {id} on {machine} stalled since {since} ms in {:?} (last heartbeat {}, completed {}, bytes {})",
                    progress.stage, progress.at_ms, progress.completed, progress.bytes_done
                )));
            }
            self.stalled = Some(sample);
            return Ok(None);
        }
        self.stalled = None;
        if is_video && status == "in_progress"
            && matches!(progress.own_stage(), "denoise" | "denoising")
            && progress.completed >= 1 && progress.total >= 2 && progress.unit.is_empty()
        {
            let mut out = json!({ "source": "run.progress", "run_id": id, "stage": progress.stage, "step": progress.completed, "steps": progress.total });
            let width = run
                .get("gpu_width")
                .or_else(|| run.get("gpus"))
                .or_else(|| run.get("width"))
                .and_then(Value::as_u64)
                .or_else(|| {
                    run.get("gpus")
                        .or_else(|| run.pointer("/placement/gpus"))
                        .and_then(Value::as_array)
                        .map(|a| a.len() as u64)
                });
            if let Some(w) = width.filter(|&w| w > 0) { out["gpu_width"] = json!(w); }
            return Ok(Some(out));
        }
        Ok(None)
    }
}

/// Follow project runs on the target machine. Machine activity lists shared
/// downloads and installations rather than denoising steps.
async fn wait_for_bg_denoising_step(
    runner: &CozyRunner,
    project_dir: &std::path::Path,
    machine: &str,
    video_tool: &str,
) -> Result<Value, JourneyError> {
    let started = Instant::now();
    let mut watch = DenoiseWatch::default();
    loop {
        let runs = runner.run_json(
            "poll bg_video run progress",
            &["run", "ls", "--on", machine, "--limit", "1", "--json"],
            project_dir,
        )?;
        if let Some(bg) = runs.pointer("/runs/0")
            && let Some(mut observed) = watch.observe(bg, machine, video_tool)?
        {
            observed["wait_ms"] = json!(started.elapsed().as_millis() as u64);
            return Ok(observed);
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn j6b_progress_and_heartbeats_outlive_the_old_deadline() {
        let mut watch = DenoiseWatch::default();
        let mut run = json!({
            "id":"bg", "target":"_/ltx-2.5/generate@0.4.0", "status":"in_progress",
            "progress":{"stage":"load", "at_ms":1, "bytes_done":100},
            "stalled":{"machine":"pod", "since_ms":1}
        });
        for at in [1, 121_000, 242_000, 363_000] {
            run["progress"]["at_ms"] = json!(at);
            assert!(watch.observe(&run, "pod", "ltx-2.5/generate").unwrap().is_none());
        }
        run["progress"]["bytes_done"] = json!(200);
        assert!(watch.observe(&run, "pod", "ltx-2.5/generate").unwrap().is_none());
        run["stalled"] = Value::Null;
        run["progress"] = json!({"stage":"denoising","completed":1,"total":12});
        let result = watch.observe(&run, "pod", "ltx-2.5/generate").unwrap().unwrap();
        assert_eq!(result["run_id"], "bg");
        assert_eq!(result["step"], 1);
    }

    #[test]
    fn j6b_does_not_treat_enhancement_or_loading_as_denoising() {
        let mut watch = DenoiseWatch::default();
        let mut run = json!({"id":"pe", "target":"_/qwen4/ask@1", "status":"completed"});
        assert!(watch.observe(&run, "pod", "ltx-2.5/generate").unwrap().is_none());
        run["status"] = json!("in_progress");
        run["progress"] = json!({"stage":"loading","completed":1,"total":2});
        run["target"] = json!("_/ltx-2.5/generate@0.4.0");
        assert!(watch.observe(&run, "pod", "ltx-2.5/generate").unwrap().is_none());
    }

    #[test]
    fn j6b_requires_confirmed_worker_stall_or_terminal_status() {
        let mut watch = DenoiseWatch::default();
        let mut run = json!({"id":"bg", "target":"_/ltx-2.5/generate@0.4.0", "status":"in_progress"});
        for _ in 0..500 {
            assert!(watch.observe(&run, "pod", "ltx-2.5/generate").unwrap().is_none());
        }
        run["stalled"] = json!({"machine":"pod", "since_ms":42});
        assert!(watch.observe(&run, "pod", "ltx-2.5/generate").unwrap().is_none());
        run["id"] = json!("retry");
        assert!(watch.observe(&run, "pod", "ltx-2.5/generate").unwrap().is_none());
        assert!(watch.observe(&run, "pod", "ltx-2.5/generate").unwrap_err().to_string().contains("stalled"));
        for status in ["failed", "canceled", "completed"] {
            run["status"] = json!(status);
            assert!(watch.observe(&run, "pod", "ltx-2.5/generate").unwrap_err().to_string().contains(status));
        }
    }

    fn observed_route_response(machine: &str, effective_priority: &str) -> Value {
        json!({
            "model": "sdxl/image",
            "tool": "sdxl/image",
            "model_key": "sdxl/image",
            "positive_prompt": "probe",
            "machine": machine,
            "effective_priority": effective_priority,
        })
    }

    #[test]
    fn j6b_rejects_missing_placement_missing_priority_and_unrelated_old_log_event() {
        // Reproduces Codex `j6b_probe.rs`: router reply omits `machine` and `effective_priority`.
        let mut bare_response = json!({
            "model": "sdxl/image",
            "tool": "sdxl/image",
            "model_key": "sdxl/image",
            "positive_prompt": "probe",
        });

        // 1. No evidence + missing placement/priority -> MUST fail closed with empty observed fields.
        let obs_none = extract_j6b_preemption_observation(&J6bExtractInput {
            target_machine: "test-pod",
            gpu_count: 1,
            bg_denoise: &json!({ "step": 1, "run_id": "new" }),
            route_results: &[
                ("request1", &bare_response, 15),
                ("request2", &bare_response, 20),
                ("request3", &bare_response, 10),
            ],
            interactive_burst_ms: 25,
            interactive_sla_ms: 1000,
            machine_show: &json!({}),
            machine_logs: "",
        });
        assert!(obs_none.interactive_requests[0].executed_machine.is_empty());
        assert!(obs_none.interactive_requests[0].effective_priority.is_empty());
        assert_eq!(obs_none.preemption_events, 0);
        let err_none = validate_j6b_preemption(&obs_none).unwrap_err().to_string();
        assert!(err_none.contains("placement proof missing"), "got: {err_none}");

        // 2. Unrelated old log text `old job=unrelated ack_yielded` -> MUST fail closed.
        let obs_unrelated = extract_j6b_preemption_observation(&J6bExtractInput {
            target_machine: "test-pod",
            gpu_count: 1,
            bg_denoise: &json!({
                "step": 1,
                "run_id": "new",
                "burst_started_utc": "2026-12-19T12:00:00Z",
            }),
            route_results: &[
                ("request1", &bare_response, 15),
                ("request2", &bare_response, 20),
                ("request3", &bare_response, 10),
            ],
            interactive_burst_ms: 25,
            interactive_sla_ms: 1000,
            machine_show: &json!({}),
            machine_logs: "old job=unrelated ack_yielded",
        });
        assert_eq!(obs_unrelated.preemption_events, 0);
        assert!(!obs_unrelated.bg_job_paused_or_preempted);
        assert!(validate_j6b_preemption(&obs_unrelated).is_err());

        // Even WITH valid observed placement & effective_priority, `old job=unrelated ack_yielded`
        // MUST still fail closed on a 1-GPU target!
        let valid_resp = observed_route_response("test-pod", "interactive");
        let obs_unrelated_only = extract_j6b_preemption_observation(&J6bExtractInput {
            target_machine: "test-pod",
            gpu_count: 1,
            bg_denoise: &json!({
                "step": 1,
                "run_id": "new",
                "burst_started_utc": "2026-12-19T12:00:00Z",
            }),
            route_results: &[
                ("request1", &valid_resp, 15),
                ("request2", &valid_resp, 20),
                ("request3", &valid_resp, 10),
            ],
            interactive_burst_ms: 25,
            interactive_sla_ms: 1000,
            machine_show: &json!({}),
            machine_logs: "old job=unrelated ack_yielded\n2026-12-19T12:00:02Z job=unrelated gang_step_stopped\n2026-12-19T12:00:03Z job=unrelated ack_yielded\n2026-12-19T12:00:04Z job=unrelated gang_resumed",
        });
        assert_eq!(obs_unrelated_only.preemption_events, 0);
        let err_unrel = validate_j6b_preemption(&obs_unrelated_only)
            .unwrap_err()
            .to_string();
        assert!(err_unrel.contains("preemption regression"), "got: {err_unrel}");

        // 3. Explicit wrong machine -> MUST fail with placement violation.
        bare_response["machine"] = json!("other");
        let obs_wrong_machine = extract_j6b_preemption_observation(&J6bExtractInput {
            target_machine: "test-pod",
            gpu_count: 1,
            bg_denoise: &json!({ "step": 1, "run_id": "new" }),
            route_results: &[
                ("request1", &bare_response, 15),
                ("request2", &bare_response, 20),
                ("request3", &bare_response, 10),
            ],
            interactive_burst_ms: 25,
            interactive_sla_ms: 1000,
            machine_show: &json!({}),
            machine_logs: "old job=unrelated ack_yielded",
        });
        assert_eq!(obs_wrong_machine.interactive_requests[0].executed_machine, "other");
        let err_wrong = validate_j6b_preemption(&obs_wrong_machine)
            .unwrap_err()
            .to_string();
        assert!(err_wrong.contains("placement violation"), "got: {err_wrong}");

        // 4. Matching machine but missing effective_priority -> MUST fail closed.
        let missing_prio_resp = json!({
            "model": "sdxl/image",
            "machine": "test-pod",
        });
        let full_post_burst_logs = concat!(
            "2026-12-19T12:00:01Z INFO run_id=new event=gang_step_stopped step=2\n",
            "2026-12-19T12:00:02Z INFO run_id=new event=ack_yielded freed_bytes=4294967296\n",
            "2026-12-19T12:00:04Z INFO run_id=new event=gang_resumed step=2\n",
        );
        let obs_no_prio = extract_j6b_preemption_observation(&J6bExtractInput {
            target_machine: "test-pod",
            gpu_count: 1,
            bg_denoise: &json!({
                "step": 2,
                "run_id": "new",
                "burst_started_utc": "2026-12-19T12:00:00Z",
            }),
            route_results: &[("request1", &missing_prio_resp, 15)],
            interactive_burst_ms: 25,
            interactive_sla_ms: 1000,
            machine_show: &json!({}),
            machine_logs: full_post_burst_logs,
        });
        assert!(obs_no_prio.interactive_requests[0].effective_priority.is_empty());
        let err_prio = validate_j6b_preemption(&obs_no_prio)
            .unwrap_err()
            .to_string();
        assert!(
            err_prio.contains("interactive priority proof missing"),
            "got: {err_prio}"
        );
    }

    #[test]
    fn j6b_rejects_eta_only_stale_pre_burst_and_incomplete_lifecycle_events() {
        let valid_resp = observed_route_response("test-pod", "interactive");
        let bg_denoise = json!({
            "step": 2,
            "run_id": "bg-video-42",
            "burst_started_utc": "2026-12-19T12:00:10Z",
        });

        // 1. ETA-only / uncorrelated GPU booleans in `machine_show` -> MUST fail closed.
        let obs_eta_only = extract_j6b_preemption_observation(&J6bExtractInput {
            target_machine: "test-pod",
            gpu_count: 1,
            bg_denoise: &bg_denoise,
            route_results: &[("request1", &valid_resp, 15)],
            interactive_burst_ms: 25,
            interactive_sla_ms: 1000,
            machine_show: &json!({
                "status": {
                    "gpus": [
                        { "tier2_yield_eta_ms": 800, "preempted": true, "preempting": true }
                    ]
                }
            }),
            machine_logs: "2026-12-19T12:00:11Z INFO run_id=bg-video-42 tier2_yield_eta_ms=800",
        });
        assert_eq!(obs_eta_only.preemption_events, 0);
        assert!(!obs_eta_only.bg_job_paused_or_preempted);
        assert!(validate_j6b_preemption(&obs_eta_only).is_err());

        // 2. Correlated events with timestamps BEFORE `burst_started_utc` (stale) -> MUST fail closed.
        let stale_logs = concat!(
            "2026-12-19T12:00:05Z INFO run_id=bg-video-42 event=gang_step_stopped step=1\n",
            "2026-12-19T12:00:06Z INFO run_id=bg-video-42 event=ack_yielded\n",
            "2026-12-19T12:00:09Z INFO run_id=bg-video-42 event=gang_resumed step=1\n",
        );
        let obs_stale = extract_j6b_preemption_observation(&J6bExtractInput {
            target_machine: "test-pod",
            gpu_count: 1,
            bg_denoise: &bg_denoise,
            route_results: &[("request1", &valid_resp, 15)],
            interactive_burst_ms: 25,
            interactive_sla_ms: 1000,
            machine_show: &json!({}),
            machine_logs: stale_logs,
        });
        assert_eq!(obs_stale.preemption_events, 0);
        assert!(validate_j6b_preemption(&obs_stale).is_err());

        // 3. Pause + release WITHOUT resume -> MUST fail closed.
        let no_resume_logs = concat!(
            "2026-12-19T12:00:11Z INFO run_id=bg-video-42 event=gang_step_stopped step=2\n",
            "2026-12-19T12:00:12Z INFO run_id=bg-video-42 event=ack_yielded\n",
        );
        let obs_no_resume = extract_j6b_preemption_observation(&J6bExtractInput {
            target_machine: "test-pod",
            gpu_count: 1,
            bg_denoise: &bg_denoise,
            route_results: &[("request1", &valid_resp, 15)],
            interactive_burst_ms: 25,
            interactive_sla_ms: 1000,
            machine_show: &json!({}),
            machine_logs: no_resume_logs,
        });
        assert!(obs_no_resume.bg_job_paused_or_preempted);
        assert!(obs_no_resume.bg_job_released);
        assert!(!obs_no_resume.bg_job_resumed);
        assert!(validate_j6b_preemption(&obs_no_resume).is_err());

        // 4. Out-of-order (resume before pause/release) -> MUST fail closed.
        let bad_order_logs = concat!(
            "2026-12-19T12:00:11Z INFO run_id=bg-video-42 event=gang_resumed step=2\n",
            "2026-12-19T12:00:12Z INFO run_id=bg-video-42 event=gang_step_stopped step=2\n",
            "2026-12-19T12:00:13Z INFO run_id=bg-video-42 event=ack_yielded\n",
        );
        let obs_bad_order = extract_j6b_preemption_observation(&J6bExtractInput {
            target_machine: "test-pod",
            gpu_count: 1,
            bg_denoise: &bg_denoise,
            route_results: &[("request1", &valid_resp, 15)],
            interactive_burst_ms: 25,
            interactive_sla_ms: 1000,
            machine_show: &json!({}),
            machine_logs: bad_order_logs,
        });
        assert!(!obs_bad_order.bg_job_resumed);
        assert!(validate_j6b_preemption(&obs_bad_order).is_err());
    }

    #[test]
    fn j6b_passes_with_observed_placement_priority_and_correlated_post_burst_pause_release_resume() {
        let valid_resp = observed_route_response("test-pod", "interactive");
        let bg_denoise = json!({
            "step": 3,
            "run_id": "bg-video-42",
            "burst_started_utc": "2026-12-19T12:00:10Z",
        });
        let logs = concat!(
            "2026-12-19T12:00:09Z INFO run_id=unrelated event=ack_yielded\n",
            "2026-12-19T12:00:10.100Z INFO run_id=bg-video-42 event=gang_step_stopped step=3\n",
            "2026-12-19T12:00:10.250Z INFO run_id=bg-video-42 event=ack_yielded freed_bytes=4294967296\n",
            "2026-12-19T12:00:11.000Z INFO run_id=bg-video-42 event=gang_resumed step=3\n",
        );

        // 1-GPU target: single-GPU background render pauses -> interactive completes -> resumes.
        let obs = extract_j6b_preemption_observation(&J6bExtractInput {
            target_machine: "test-pod",
            gpu_count: 1,
            bg_denoise: &bg_denoise,
            route_results: &[
                ("request1", &valid_resp, 150),
                ("request2", &valid_resp, 200),
                ("request3", &valid_resp, 120),
            ],
            interactive_burst_ms: 250,
            interactive_sla_ms: 1000,
            machine_show: &json!({}),
            machine_logs: logs,
        });
        assert_eq!((obs.bg_job_id.as_str(), obs.bg_gpu_width), ("bg-video-42", 1));
        assert!(obs.bg_job_paused_or_preempted);
        assert!(obs.bg_job_released);
        assert!(obs.bg_job_resumed);
        assert_eq!(obs.preemption_events, 3);
        assert_eq!(obs.interactive_requests[0].executed_machine, "test-pod");
        assert_eq!(obs.interactive_requests[0].effective_priority, "interactive");
        validate_j6b_preemption(&obs).expect("1-GPU correlated post-burst pause/release/resume must pass");

        // Also verify structured `machine_show` `/status/preemption_events` path passes on 1-GPU.
        let obs_structured = extract_j6b_preemption_observation(&J6bExtractInput {
            target_machine: "test-pod",
            gpu_count: 1,
            bg_denoise: &bg_denoise,
            route_results: &[("request1", &valid_resp, 150)],
            interactive_burst_ms: 150,
            interactive_sla_ms: 1000,
            machine_show: &json!({
                "status": {
                    "preemption_events": [
                        { "run_id": "bg-video-42", "phase": "pause", "timestamp_utc": "2026-12-19T12:00:10.200Z" },
                        { "run_id": "bg-video-42", "phase": "release", "timestamp_utc": "2026-12-19T12:00:10.400Z" },
                        { "run_id": "bg-video-42", "phase": "resume", "timestamp_utc": "2026-12-19T12:00:10.900Z" }
                    ]
                }
            }),
            machine_logs: "",
        });
        assert_eq!(obs_structured.preemption_events, 3);
        validate_j6b_preemption(&obs_structured)
            .expect("structured 1-GPU post-burst pause/release/resume must pass");
    }

    #[test]
    fn j6b_unified_scheduler_yields_saturated_multi_gpu_gang_and_uses_free_gpus_on_4gpu() {
        let valid_resp = observed_route_response("gang-pod", "interactive");
        let bg = json!({ "step": 3, "run_id": "bg-gang-99", "gpu_width": 2, "burst_started_utc": "2026-12-23T12:00:10Z" });
        let mk = |gpu_count, ms, logs| extract_j6b_preemption_observation(&J6bExtractInput {
            target_machine: "gang-pod", gpu_count, bg_denoise: &bg, route_results: &[("r1", &valid_resp, ms)],
            interactive_burst_ms: ms, interactive_sla_ms: 10_000, machine_show: &json!({}), machine_logs: logs,
        });
        // 1. Saturated 2-GPU gang that yields/shrinks/resumes within SLA passes (`cr-497`).
        let yield_logs = "2026-12-23T12:00:10.100Z INFO run_id=bg-gang-99 event=job_paused next_step=3\n2026-12-23T12:00:10.101Z INFO run_id=bg-gang-99 event=job_released next_step=3\n2026-12-23T12:00:10.800Z INFO run_id=bg-gang-99 event=job_resumed next_step=3\n";
        let sat = mk(2, 250, yield_logs);
        assert_eq!((sat.bg_gpu_width, sat.preemption_events), (2, 3));
        validate_j6b_preemption(&sat).expect("saturated 2-GPU gang yielding cleanly within SLA must pass");
        // 2. 2-GPU gang on 4-GPU node: interactive uses free GPU within SLA, 0 preemption events.
        validate_j6b_preemption(&mk(4, 250, "")).expect("free-GPU interactive alongside 2-GPU gang must pass");
        // 3. Saturated 2-GPU gang that fails to yield (0 preemption events) -> MUST fail loudly (`M07`).
        let err = validate_j6b_preemption(&mk(2, 45_000, "")).unwrap_err().to_string();
        assert!(err.contains("preemption regression"), "got: {err}");
    }

    #[test]
    fn j6b_reads_real_gpu_width_from_calcifer_run_and_fails_closed_when_unknown_on_multi_gpu() {
        let valid_resp = observed_route_response("pod-2gpu", "interactive");
        let observe_run = |id: &str, gpu_width: Option<u32>| {
            let mut run = json!({
                "id": id, "target": "_/ltx-2.5/generate@0.4.0", "status": "in_progress",
                "progress": { "stage": "denoising", "completed": 2, "total": 12 }
            });
            if let Some(w) = gpu_width { run["gpu_width"] = json!(w); }
            let mut watch = DenoiseWatch::default();
            let mut obs = watch.observe(&run, "pod-2gpu", "ltx-2.5/generate").unwrap().unwrap();
            obs["burst_started_utc"] = json!("2026-12-23T12:00:10Z");
            obs
        };
        let extract = |bg: &Value, ms: u64, logs: &str| extract_j6b_preemption_observation(&J6bExtractInput {
            target_machine: "pod-2gpu", gpu_count: 2, bg_denoise: bg, route_results: &[("r1", &valid_resp, ms)],
            interactive_burst_ms: ms, interactive_sla_ms: 10_000, machine_show: &json!({}), machine_logs: logs,
        });

        // 1. 1-GPU bg on 2-GPU node reports real width 1 (NOT 2): SLA runs and valid preemption passes.
        let bg_1gpu = observe_run("bg-1gpu", Some(1));
        assert_eq!(bg_1gpu["gpu_width"], 1);
        let fast = extract(&bg_1gpu, 250, "");
        assert_eq!(fast.bg_gpu_width, 1);
        validate_j6b_preemption(&fast).expect("fast free-GPU interactive alongside 1-GPU bg must pass");
        assert!(validate_j6b_preemption(&extract(&bg_1gpu, 45_000, "")).unwrap_err().to_string().contains("SLA exceeded"));
        let preempt = "2026-12-23T12:00:10.100Z INFO run_id=bg-1gpu event=job_paused next_step=2\n2026-12-23T12:00:10.105Z INFO run_id=bg-1gpu event=job_released next_step=2\n2026-12-23T12:00:11.000Z INFO run_id=bg-1gpu event=job_resumed next_step=2\n";
        validate_j6b_preemption(&extract(&bg_1gpu, 250, preempt)).expect("valid preemption of 1-GPU bg on 2-GPU node must pass");

        // 2. 2-GPU gang saturating 2-GPU node reports real width 2: requires correlated yield/resume within SLA (`cr-497`).
        let bg_2gpu = observe_run("bg-2gpu", Some(2));
        assert_eq!(bg_2gpu["gpu_width"], 2);
        let gang_logs = "2026-12-23T12:00:10.100Z INFO run_id=bg-2gpu event=job_paused next_step=2\n2026-12-23T12:00:10.105Z INFO run_id=bg-2gpu event=job_released next_step=2\n2026-12-23T12:00:11.000Z INFO run_id=bg-2gpu event=job_resumed next_step=2\n";
        let gang_ok = extract(&bg_2gpu, 250, gang_logs);
        assert_eq!(gang_ok.bg_gpu_width, 2);
        validate_j6b_preemption(&gang_ok).expect("saturated 2-GPU gang yielding cleanly must pass");
        assert!(validate_j6b_preemption(&extract(&bg_2gpu, 45_000, "")).unwrap_err().to_string().contains("preemption regression"));

        // 3. Missing/unknown `gpu_width` on a multi-GPU node fails closed (NEVER defaults to `gpu_count`).
        let bg_unknown = observe_run("bg-unknown", None);
        assert!(bg_unknown.get("gpu_width").is_none());
        let unknown = extract(&bg_unknown, 250, "");
        assert_eq!(unknown.bg_gpu_width, 0);
        let err = validate_j6b_preemption(&unknown).unwrap_err().to_string();
        assert!(err.contains("placement width proof missing") && err.contains("gpu_width"), "got: {err}");
    }
}
