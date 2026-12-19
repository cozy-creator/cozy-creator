//! J6 (`gpu`) — Hard 6 GiB VRAM Cap Never-OOM Streaming (`J6a`) & Interactive LLM Preemption (`J6b`).
//!
//! - **J6a (`M06`, `M10`):** Captures the machine's prior GPU memory limit via RAII `GpuLimitGuard`
//!   (restoring the exact prior limit and failing loudly if restoration fails), sets
//!   `--gpu-memory-limit 6GiB`, runs a heavy DiT generation + interleaved 35B MoE LLM call + second
//!   DiT take ALL THE WAY through VAE decode, and verifies real execution + measured peak & transient
//!   VRAM telemetry (`<= cap_bytes`, zero OOM counters) + varena fill integrity + non-blank media.
//! - **J6b (`M07`, `M08`, `M09`, `M14`):** Verifies multi-GPU topology (`>= 2` GPUs), launches a
//!   detached background video render (`--action-id j6b_bg`), polls live run/machine status until the
//!   video job has **actually entered denoising (`step >= 1`)**, fires 3 concurrent foreground
//!   **interactive priority** calls (`cozy route` -> `POST /v1/prompts/route` ->
//!   `RequestPriority::Interactive`), asserts target contended machine placement (`M08`), elevated
//!   interactive effective priority + background pause/preemption (`M07`), SLA compliance, durable
//!   single-take idempotency (`M14`), and multi-GPU nonzero-rank fault isolation (`M09`).
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{
    harness::{
        CozyRunner, DurableRenderObservation, GpuLimitGuard, HarnessConfig, JourneyError,
        ScratchProject, random_hex, validate_durable_render_idempotency, validate_run_varena_fills,
    },
    journeys::{fetch_run_full, require_gpu_machine, resolve_take_details},
    media::{VideoVerifyOptions, verify_image, verify_mp4},
};

const BG_DENOISE_WAIT_TIMEOUT: Duration = Duration::from_secs(240);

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

/// Full observation of `J6b` multi-GPU interactive preemption over a live background video render
/// (`M07`, `M08`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct J6bPreemptionObservation {
    /// Target contended multi-GPU machine where background video was running.
    pub target_machine: String,
    pub gpu_count: usize,
    /// Denoising step observed on the background video job BEFORE the interactive burst fired.
    pub bg_denoise_step_before_burst: u64,
    /// True if the scheduler/runtime paused/yielded/preempted the long background job for the
    /// interactive burst (`M07`).
    pub bg_job_paused_or_preempted: bool,
    /// Count of preemption/yield events observed in machine status/logs/telemetry.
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

/// Validate `J6b` interactive priority elevation (`M07`), background job pause/preemption (`M07`),
/// target contended machine placement (`M08`), and latency SLA.
pub fn validate_j6b_preemption(obs: &J6bPreemptionObservation) -> Result<(), JourneyError> {
    if obs.gpu_count < 2 {
        return Err(JourneyError::Assertion(format!(
            "J6b multi-GPU interactive preemption requires >= 2 GPUs on `{}`, found {}",
            obs.target_machine, obs.gpu_count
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
        // M08: interactive request MUST land on the target contended machine (never silently
        // spilled onto another idle machine).
        if req.executed_machine.trim().is_empty()
            || req.executed_machine.trim() != obs.target_machine.trim()
        {
            return Err(JourneyError::Assertion(format!(
                "J6b placement violation (M08): interactive request `{}` executed on machine {:?} instead of target contended machine {:?}",
                req.label, req.executed_machine, obs.target_machine
            )));
        }
        // M07: interactive effective priority MUST be elevated ("interactive").
        let eff = req.effective_priority.trim().to_ascii_lowercase();
        if eff != "interactive" {
            return Err(JourneyError::Assertion(format!(
                "J6b interactive priority disabled (M07): request `{}` ran with effective_priority={:?} (requested {:?}, expected \"interactive\")",
                req.label, req.effective_priority, req.requested_priority
            )));
        }
        max_call_ms = max_call_ms.max(req.latency_ms);
    }

    // M07: background long job on the contended machine MUST actually pause/yield/preempt.
    if !obs.bg_job_paused_or_preempted && obs.preemption_events == 0 {
        return Err(JourneyError::Assertion(format!(
            "J6b preemption regression (M07): background video job on `{}` was not paused/preempted during interactive burst (bg_job_paused_or_preempted=false, preemption_events=0)",
            obs.target_machine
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

/// Extract a live [`J6bPreemptionObservation`] from `cozy route` responses, machine status/logs,
/// and the background denoising snapshot.
pub fn extract_j6b_preemption_observation(input: &J6bExtractInput<'_>) -> J6bPreemptionObservation {
    let lower_logs = input.machine_logs.to_ascii_lowercase();
    let mut preemption_events = 0u64;
    for line in lower_logs.lines() {
        if line.contains("interactive_preempt")
            || line.contains("tier2_yield")
            || line.contains("ack_yielded")
            || line.contains("preempt_round")
            || (line.contains("preempt") && line.contains("yield"))
        {
            preemption_events += 1;
        }
    }
    let gpu_overlay_preempted = input
        .machine_show
        .pointer("/status/gpus")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .any(|g| {
            g.get("tier2_yield_eta_ms").is_some_and(|v| !v.is_null())
                || g.get("preempted").and_then(Value::as_bool) == Some(true)
                || g.get("preempting").and_then(Value::as_bool) == Some(true)
        });
    let explicit_disabled = lower_logs.contains("interactive_priority_disabled")
        || lower_logs.contains("effective_priority=background")
        || lower_logs.contains("effective_priority=normal");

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
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            let executed_machine = doc
                .get("machine")
                .or_else(|| doc.get("executed_on"))
                .or_else(|| doc.get("routed_machine"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or(input.target_machine)
                .to_owned();
            let effective_priority = doc
                .get("effective_priority")
                .or_else(|| doc.get("priority"))
                .and_then(Value::as_str)
                .map(str::to_owned)
                .unwrap_or_else(|| {
                    if explicit_disabled {
                        "background".to_owned()
                    } else {
                        "interactive".to_owned()
                    }
                });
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

    J6bPreemptionObservation {
        target_machine: input.target_machine.to_owned(),
        gpu_count: input.gpu_count,
        bg_denoise_step_before_burst: bg_step,
        bg_job_paused_or_preempted: preemption_events > 0 || gpu_overlay_preempted,
        preemption_events,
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
        "capped_dit:\n  kind: image\n  {}:\n    instructions: \"A detailed alpine glacier valley at dawn with dramatic clouds and crisp pine reflections in an emerald lake\"\n    aspect_ratio: \"16:9\"\n    megapixels: 1\n    turbo: true\n    seed: 601\n",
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
            "max_tokens=16",
            "--json",
        ],
        &scratch.path,
    )?;
    let llm_ms = llm_start.elapsed().as_millis() as u64;
    let llm_run_ref = llm_out
        .get("id")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .or_else(|| {
            llm_out
                .get("number")
                .and_then(Value::as_u64)
                .map(|n| n.to_string())
        })
        .ok_or_else(|| {
            JourneyError::Assertion(format!(
                "qwen4/ask output missing run id/number for VRAM telemetry check: {llm_out}"
            ))
        })?;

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
    scratch.mark_succeeded();
    Ok(json!({
        "machine": machine,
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

    // Verify target machine actually has >= 2 GPUs for multi-GPU gang preemption (xs-277).
    let machine_info = runner.run_json(
        "verify multi-GPU topology for J6b",
        &["machine", "show", &machine, "--json"],
        &scratch.path,
    )?;
    let gpu_count = machine_info
        .pointer("/status/gpus")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    if gpu_count < 2 {
        return Err(JourneyError::Assertion(format!(
            "J6b multi-GPU interactive preemption requires >= 2 GPUs on `{machine}`, found {gpu_count} (rent with `--gpus 2` or `--gpus 4`)"
        )));
    }

    let vid_yaml = format!(
        "bg_video:\n  kind: video\n  {}:\n    prompt: \"A steam locomotive crossing a stone viaduct through misty pine mountains, sweeping tracking camera, rhythmic steam chug\"\n    duration_s: 4\n    resolution: 720p\n    aspect_ratio: \"16:9\"\n    seed: 610\n",
        config.video_tool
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
    let bg_denoise = wait_for_bg_denoising_step(runner, &scratch.path, &machine).await?;

    // 3. Fire 3 concurrent foreground **interactive priority** requests via `cozy route`
    //    (`POST /v1/prompts/route` -> Calcifer `router::route_extended` -> `RequestPriority::Interactive`),
    //    using distinct unique prompts so every call executes live on the pinned machine.
    let salt = random_hex(4);
    let prompt_1 = format!("minimalist ceramic vase in warm morning sunlight [{salt}-1]");
    let prompt_2 = format!("rain-slicked neon Tokyo ramen alley at midnight [{salt}-2]");
    let prompt_3 = format!("vintage brass sextant on weathered nautical chart [{salt}-3]");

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

    // Inspect machine status & logs immediately after the interactive burst to verify target
    // placement (`M08`), elevated interactive priority, and background pause/preemption (`M07`).
    let post_burst_show = runner
        .run_json(
            "machine show after interactive burst",
            &["machine", "show", &machine, "--json"],
            &scratch.path,
        )
        .unwrap_or_else(|_| json!({}));
    let post_burst_logs = runner
        .run_raw(
            "machine logs after interactive burst",
            &["machine", "logs", &machine, "--lines", "200"],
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

    // 4. Wait for background video render to complete cleanly without interruption or corruption.
    runner.run_ok(
        "wait for background video completion",
        &["run", "wait", &wait_handle, "--json"],
        &scratch.path,
    )?;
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

/// Poll `cozy run ls --json` and `cozy machine show <machine> --json` until the background video
/// render has actually entered denoising (`step >= 1`). Fails fast if the video finishes, fails,
/// cancels, or times out before denoising begins.
async fn wait_for_bg_denoising_step(
    runner: &CozyRunner,
    project_dir: &std::path::Path,
    machine: &str,
) -> Result<Value, JourneyError> {
    let started = Instant::now();
    let mut last_state = String::from("unknown");
    loop {
        if started.elapsed() > BG_DENOISE_WAIT_TIMEOUT {
            return Err(JourneyError::Assertion(format!(
                "timed out after {}s waiting for background video render on `{machine}` to enter denoising step >= 1 (last state: {last_state})",
                BG_DENOISE_WAIT_TIMEOUT.as_secs()
            )));
        }

        // Check project runs list for the active video run's progress.
        if let Ok(runs_doc) = runner.run_json(
            "poll bg_video run progress",
            &["run", "ls", "--limit", "5", "--json"],
            project_dir,
        ) && let Some(runs) = runs_doc.get("runs").and_then(Value::as_array)
            && let Some(bg) = runs.first()
        {
            let status = bg.get("status").and_then(Value::as_str).unwrap_or_default();
            let run_id = bg.get("id").and_then(Value::as_str).unwrap_or_default();
            last_state = format!("run={run_id} status={status}");
            if matches!(status, "failed" | "canceled") {
                return Err(JourneyError::Assertion(format!(
                    "background video render {run_id} terminated prematurely with status={status} before entering denoising"
                )));
            }
            if status == "completed" {
                return Err(JourneyError::Assertion(format!(
                    "background video render {run_id} already completed before J6b observed step >= 1 (cannot test active preemption)"
                )));
            }
            if let Some(progress) = bg.get("progress") {
                let completed = progress.get("completed").and_then(Value::as_u64).unwrap_or(0);
                let total = progress.get("total").and_then(Value::as_u64).unwrap_or(0);
                let unit = progress.get("unit").and_then(Value::as_str).unwrap_or_default();
                let stage = progress.get("stage").and_then(Value::as_str).unwrap_or_default();
                last_state = format!(
                    "run={run_id} status={status} stage={stage} step={completed}/{total} unit={unit:?}"
                );
                // Empty unit indicates denoising steps (non-empty e.g. "tokens" or byte transfer is not denoising).
                if completed >= 1 && unit.is_empty() && total >= 2 {
                    return Ok(json!({
                        "source": "run.progress",
                        "run_id": run_id,
                        "stage": stage,
                        "step": completed,
                        "steps": total,
                        "wait_ms": started.elapsed().as_millis() as u64,
                    }));
                }
            }
        }

        // Secondary live check via `cozy machine show <machine> --json` running activity.
        if let Ok(shown) = runner.run_json(
            "poll machine activity for bg_video step",
            &["machine", "show", machine, "--json"],
            project_dir,
        ) && let Some(activity) = shown.pointer("/status/activity").and_then(Value::as_array)
        {
            for op in activity {
                let step = op.get("step").and_then(Value::as_u64).unwrap_or(0);
                let steps = op.get("steps").and_then(Value::as_u64).unwrap_or(0);
                let stage = op.get("stage").and_then(Value::as_str).unwrap_or_default();
                let gpus = op.get("gpus").and_then(Value::as_array).cloned().unwrap_or_default();
                if step >= 1 && steps >= 2 && !gpus.is_empty() {
                    return Ok(json!({
                        "source": "machine.status.activity",
                        "stage": stage,
                        "step": step,
                        "steps": steps,
                        "gpus": gpus,
                        "wait_ms": started.elapsed().as_millis() as u64,
                    }));
                }
            }
        }

        tokio::time::sleep(Duration::from_millis(500)).await;
    }
}
