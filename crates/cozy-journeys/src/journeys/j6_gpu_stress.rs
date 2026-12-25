//! J6 (`gpu`) — Hard 6 GiB VRAM Cap Never-OOM Streaming (`J6a`) & Interactive LLM Preemption (`J6b`).
//!
//! - **J6a (`M06`):** Captures the machine's prior GPU memory limit via RAII `GpuLimitGuard`
//!   (restoring the exact prior limit and failing loudly if restoration fails), sets
//!   `--gpu-memory-limit 6GiB`, runs a heavy DiT generation + interleaved LLM call + second
//!   DiT take ALL THE WAY through VAE decode, and verifies real execution + measured peak & transient
//!   VRAM telemetry (`<= cap_bytes`) + non-blank media. No run may end for want of memory.
//! - **J6b (`M07`, `M08`, `M14`):** Renders a video in the background and, once it counts its denoising
//!   steps, asks three chats at once (`cozy route`, interactive priority). They must be answered by the same
//!   machine (`M08`), at that priority and in time. The video must have all of the machine's GPUs, and its
//!   own progress (`cozy run watch --json`) must show that it stopped for them and went on at the next step
//!   (`M07`). It ends as one take with a sound file (`M14`). `M09` is checked by the mutation gate only.
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{
    harness::{
        CozyRunner, DurableRenderObservation, GpuLimitGuard, HarnessConfig, JourneyError,
        ScratchProject, parse_last_json, random_hex, validate_durable_render_idempotency,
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
}

impl RunVramTelemetry {
    pub fn as_json(&self) -> Value {
        json!({
            "run": self.run_ref,
            "execution_ms": self.execution_ms,
            "peak_vram_bytes": self.peak_vram_bytes,
        })
    }
}

/// One chat asked during the video, as `cozy route --json` answered it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InteractiveRequestTrace {
    pub label: String,
    /// The machine that ran it (`M08`); empty when the answer doesn't say.
    pub executed_machine: String,
    /// The priority it ran at (`M07`); empty when the answer doesn't say.
    pub effective_priority: String,
    pub latency_ms: u64,
    pub routed_model: String,
}

impl InteractiveRequestTrace {
    fn read(label: &str, answer: &Value, latency_ms: u64) -> Self {
        let said = |key: &str| answer[key].as_str().unwrap_or_default().trim().to_owned();
        Self {
            label: label.to_owned(),
            executed_machine: said("executed_machine"),
            effective_priority: said("effective_priority"),
            latency_ms,
            routed_model: said("model"),
        }
    }
}

/// What the video's progress showed at one moment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShownStep {
    /// Milliseconds since the chats were asked, by this computer's clock; negative before.
    pub at_ms: i64,
    pub step: u64,
    /// 0 in a stage that counts no steps, such as loading.
    pub steps: u64,
}

/// A time the video left its steps and came back to them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Pause {
    pub after: ShownStep,
    pub next: ShownStep,
}

/// An undisturbed video counts its steps one after another. A paused one is loaded again before it
/// goes on, and loading counts nothing.
pub fn pauses(shown: &[ShownStep]) -> Vec<Pause> {
    let mut found = Vec::new();
    let (mut last, mut left) = (None::<ShownStep>, false);
    for &now in shown {
        if now.steps < 2 {
            left = last.is_some();
            continue;
        }
        if let Some(after) = last.filter(|_| left) {
            found.push(Pause { after, next: now });
        }
        left = false;
        if last.is_none_or(|l| l.step != now.step) {
            last = Some(now);
        }
    }
    found
}

/// What `J6b` saw of the chats and of the video they were asked during.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct J6bPreemptionObservation {
    pub target_machine: String,
    pub gpu_count: usize,
    /// How many of them the video had when the chats were asked; 0 when its record doesn't say.
    pub video_gpus: usize,
    pub video_run: String,
    pub video_progress: Vec<ShownStep>,
    pub interactive_sla_ms: u64,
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
/// `cap_bytes` fails loudly!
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
            "J6a {label} (run {run_ref}) status={status:?} != completed: {}",
            full.pointer("/reason/code").and_then(Value::as_str).unwrap_or("it says no reason")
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
    })
}

/// Validate aggregate `J6a` VRAM suite telemetry across all runs and live NVML readings (`M06`).
pub fn validate_j6a_vram_suite(
    runs: &[RunVramTelemetry],
    live_gpu_used_bytes: Option<u64>,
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
    Ok(max_measured_peak_bytes)
}

/// The chats' machine (`M08`), priority and time, and the video's pause for them (`M07`). A video that
/// left a GPU free needn't pause, and so shows nothing.
pub fn validate_j6b_preemption(obs: &J6bPreemptionObservation) -> Result<(), JourneyError> {
    let wrong = |why: String| Err(JourneyError::Assertion(format!("J6b on `{}`: {why}", obs.target_machine)));
    if obs.gpu_count == 0 || obs.video_gpus != obs.gpu_count {
        return wrong(format!("the video {} had {} of {} GPUs, so no chat needs its pause (M07)", obs.video_run, obs.video_gpus, obs.gpu_count));
    }
    if !obs.video_progress.iter().any(|s| s.at_ms <= 0 && s.steps > 1 && s.step >= 1) {
        return wrong(format!("the video {} had counted no step when the chats were asked", obs.video_run));
    }
    let Some(first_answer_ms) = obs.interactive_requests.iter().map(|chat| chat.latency_ms).min() else {
        return wrong("no chat was asked".into());
    };
    for chat in &obs.interactive_requests {
        let label = &chat.label;
        if chat.routed_model.is_empty() {
            return wrong(format!("{label} was answered without a model"));
        }
        if chat.executed_machine != obs.target_machine {
            return wrong(format!("{label} ran on {:?}, not on the video's machine (M08)", chat.executed_machine));
        }
        if chat.effective_priority != "interactive" {
            return wrong(format!("{label} ran at priority {:?}, not \"interactive\" (M07)", chat.effective_priority));
        }
        if chat.latency_ms > obs.interactive_sla_ms {
            return wrong(format!("{label} took {} ms, more than {} ms", chat.latency_ms, obs.interactive_sla_ms));
        }
    }

    let pauses = pauses(&obs.video_progress);
    if let Some(Pause { after, next }) = pauses.iter().find(|p| p.next.step != p.after.step + 1) {
        return wrong(format!("the video stopped after step {} of {} and went on at step {} (M07)", after.step, after.steps, next.step));
    }
    let for_chats = |p: &Pause| p.next.at_ms > 0 && p.after.at_ms <= first_answer_ms as i64;
    if !pauses.iter().any(for_chats) {
        return wrong(format!(
            "the video's progress shows no pause that began before the first answer at {first_answer_ms} ms and went on (M07): {:?}",
            obs.video_progress
        ));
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
            crate::tools::ASK,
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

    // Inspect real run telemetry (execution proof, peak/transient NVML/allocator VRAM).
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

    let max_measured_peak_bytes = validate_j6a_vram_suite(
        &[
            run1_telemetry.clone(),
            llm_telemetry.clone(),
            run2_telemetry.clone(),
        ],
        live_gpu_used_bytes,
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
    // `cozy route` goes to the project's machine.
    runner.run_ok(
        "pin machine for J6b",
        &["machine", "use", &machine],
        &scratch.path,
    )?;
    let machine_info = runner.run_json(
        "count GPUs for J6b",
        &["machine", "show", &machine, "--json"],
        &scratch.path,
    )?;
    let gpu_count = machine_info
        .pointer("/status/gpus")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);

    let vid_yaml = crate::journeys::j5_video_edit::build_video_shot_yaml(
        "bg_video",
        &config.video_tool,
        "A steam locomotive crossing a stone viaduct through misty pine mountains, sweeping tracking camera, rhythmic steam chug",
        610,
    );
    runner.run_ok_stdin(
        "apply J6b background video node",
        &["apply", "-f", "-"],
        &scratch.path,
        &vid_yaml,
    )?;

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

    let video = wait_for_bg_denoising_step(runner, &scratch.path, &machine, &config.video_tool).await?;
    let video_run = video["run_id"].as_str().unwrap_or_default().to_owned();

    // Follow the video to its end, and ask the chats once its first progress is here.
    let (seen, shown) = std::sync::mpsc::channel();
    let watching = {
        let (runner, dir, run) = (runner.clone(), scratch.path.clone(), video_run.clone());
        tokio::task::spawn_blocking(move || {
            runner.run_lines("follow bg_video", &["run", "watch", &run, "--json"], &dir, |line| {
                if let Ok(api::calcifer::Event::Progress { progress }) = serde_json::from_str(line) {
                    let _ = seen.send((Instant::now(), progress));
                }
            })
        })
    };
    let (shown, first) = tokio::task::spawn_blocking(move || {
        let first = shown.recv();
        (shown, first)
    })
    .await
    .map_err(|e| JourneyError::Assertion(format!("follow bg_video: {e}")))?;
    let Ok(first) = first else {
        watching.await.map_err(|e| JourneyError::Assertion(format!("follow bg_video: {e}")))??;
        return Err(JourneyError::Assertion(format!("`cozy run watch {video_run}` showed no progress")));
    };

    let salt = random_hex(4);
    let asked = Instant::now();
    let chats = [
        "minimalist ceramic vase in warm morning sunlight",
        "rain-slicked neon Tokyo ramen alley at midnight",
        "vintage brass sextant on weathered nautical chart",
    ]
    .into_iter()
    .enumerate()
    .map(|(n, words)| {
        let (runner, dir) = (runner.clone(), scratch.path.clone());
        let (label, prompt) = (format!("chat {}", n + 1), format!("{words} [{salt}-{n}]"));
        tokio::task::spawn_blocking(move || {
            let answer = runner.run_json(&label, &["route", "--kind", "image", "--json", &prompt], &dir)?;
            Ok::<_, JourneyError>(InteractiveRequestTrace::read(&label, &answer, asked.elapsed().as_millis() as u64))
        })
    })
    .collect::<Vec<_>>();
    let mut interactive_requests = Vec::new();
    for chat in chats {
        interactive_requests.push(chat.await.map_err(|e| JourneyError::Assertion(format!("chat: {e}")))??);
    }

    watching.await.map_err(|e| JourneyError::Assertion(format!("follow bg_video: {e}")))??;
    runner.run_ok(
        "wait for bg_video's take",
        &["run", "wait", &wait_handle, "--json"],
        &scratch.path,
    )?;

    let mut video_progress = std::iter::once(first)
        .chain(shown.try_iter())
        .map(|(at, progress)| ShownStep {
            at_ms: match at.checked_duration_since(asked) {
                Some(after) => after.as_millis() as i64,
                None => -(asked.duration_since(at).as_millis() as i64),
            },
            step: progress.completed,
            steps: if progress.unit.is_empty() { progress.total } else { 0 },
        })
        .collect::<Vec<_>>();
    video_progress.dedup_by_key(|s| (s.step, s.steps));
    let preemption_obs = J6bPreemptionObservation {
        target_machine: machine.clone(),
        gpu_count,
        video_gpus: video["gpu_width"].as_u64().unwrap_or_default() as usize,
        video_run: video_run.clone(),
        video_progress,
        interactive_sla_ms: config.interactive_sla_ms,
        interactive_requests,
    };
    validate_j6b_preemption(&preemption_obs)?;
    let vid1 = resolve_take_details(runner, &scratch.path, "bg_video", 1)?;
    let bg_board_doc = runner.run_json(
        "verify bg_video durable single-take idempotency",
        &["get", "bg_video", "--full", "--json"],
        &scratch.path,
    )?;
    validate_durable_render_idempotency(&DurableRenderObservation {
        action_id: "j6b_bg".into(),
        node_name: "bg_video".into(),
        resolved_run_ids: vec![video_run],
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
        "bg_denoise_observed": video,
        "pauses": pauses(&preemption_obs.video_progress),
        "preemption_observation": preemption_obs,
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
    use crate::tools::{ASK, VIDEO};

    #[test]
    fn j6b_progress_and_heartbeats_outlive_the_old_deadline() {
        let mut watch = DenoiseWatch::default();
        let mut run = json!({
            "id":"bg", "target":format!("_/{VIDEO}@0.30.0"), "status":"in_progress",
            "progress":{"stage":"load", "at_ms":1, "bytes_done":100},
            "stalled":{"machine":"pod", "since_ms":1}
        });
        for at in [1, 121_000, 242_000, 363_000] {
            run["progress"]["at_ms"] = json!(at);
            assert!(watch.observe(&run, "pod", VIDEO).unwrap().is_none());
        }
        run["progress"]["bytes_done"] = json!(200);
        assert!(watch.observe(&run, "pod", VIDEO).unwrap().is_none());
        run["stalled"] = Value::Null;
        run["progress"] = json!({"stage":"denoising","completed":1,"total":12});
        let result = watch.observe(&run, "pod", VIDEO).unwrap().unwrap();
        assert_eq!(result["run_id"], "bg");
        assert_eq!(result["step"], 1);
    }

    #[test]
    fn j6b_does_not_treat_enhancement_or_loading_as_denoising() {
        let mut watch = DenoiseWatch::default();
        let mut run = json!({"id":"pe", "target":format!("_/{ASK}@1"), "status":"completed"});
        assert!(watch.observe(&run, "pod", VIDEO).unwrap().is_none());
        run["status"] = json!("in_progress");
        run["progress"] = json!({"stage":"loading","completed":1,"total":2});
        run["target"] = json!(format!("_/{VIDEO}@0.30.0"));
        assert!(watch.observe(&run, "pod", VIDEO).unwrap().is_none());
    }

    #[test]
    fn j6b_requires_confirmed_worker_stall_or_terminal_status() {
        let mut watch = DenoiseWatch::default();
        let mut run = json!({"id":"bg", "target":format!("_/{VIDEO}@0.30.0"), "status":"in_progress"});
        for _ in 0..500 {
            assert!(watch.observe(&run, "pod", VIDEO).unwrap().is_none());
        }
        run["stalled"] = json!({"machine":"pod", "since_ms":42});
        assert!(watch.observe(&run, "pod", VIDEO).unwrap().is_none());
        run["id"] = json!("retry");
        assert!(watch.observe(&run, "pod", VIDEO).unwrap().is_none());
        assert!(watch.observe(&run, "pod", VIDEO).unwrap_err().to_string().contains("stalled"));
        for status in ["failed", "canceled", "completed"] {
            run["status"] = json!(status);
            assert!(watch.observe(&run, "pod", VIDEO).unwrap_err().to_string().contains(status));
        }
    }

    /// Three H3 videos of 8 steps on two GPUs, each with a chat asked after its second step (2026-12-25):
    /// what `cozy run watch --json` showed, and when the chat and its picture were done.
    fn recorded(video_progress: &[(i64, u64, u64)], answered_ms: u64) -> J6bPreemptionObservation {
        J6bPreemptionObservation {
            target_machine: "pod".into(),
            gpu_count: 2,
            video_gpus: 2,
            video_run: "run-1".into(),
            video_progress: video_progress.iter().map(|&(at_ms, step, steps)| ShownStep { at_ms, step, steps }).collect(),
            interactive_sla_ms: 120_000,
            interactive_requests: vec![InteractiveRequestTrace::read(
                "chat 1",
                &json!({"model": "m", "executed_machine": "pod", "effective_priority": "interactive"}),
                answered_ms,
            )],
        }
    }

    const PAUSED: &[(i64, u64, u64)] = &[
        (-30_626, 0, 0), (-11_244, 1, 8), (-160, 2, 8), (10_737, 3, 8), (10_828, 0, 0), (30_989, 4, 8),
        (42_197, 5, 8), (53_214, 6, 8), (64_250, 7, 8), (75_285, 8, 8), (75_307, 0, 0),
    ];

    fn refused(obs: &J6bPreemptionObservation) -> String {
        validate_j6b_preemption(obs).unwrap_err().to_string()
    }

    #[test]
    fn j6b_sees_a_pause_and_where_the_video_went_on() {
        let paused = recorded(PAUSED, 44_899);
        validate_j6b_preemption(&paused).unwrap();
        let [pause] = pauses(&paused.video_progress)[..] else { panic!("one pause") };
        assert_eq!((pause.after.step, pause.next.step), (3, 4));

        // The same, but the count went on at step 6, as before cr-592's second part.
        let jumped = recorded(
            &[(-11_167, 1, 8), (-239, 2, 8), (10_715, 3, 8), (10_800, 0, 0), (54_025, 6, 8), (65_136, 7, 8), (76_241, 8, 8), (76_265, 0, 0)],
            44_236,
        );
        assert!(refused(&jumped).contains("after step 3 of 8 and went on at step 6"));

        // The chat waited for the whole video.
        let waited = recorded(
            &[(-12_125, 1, 8), (-305, 2, 8), (11_549, 3, 8), (23_427, 4, 8), (33_032, 5, 8), (40_060, 6, 8), (47_090, 7, 8), (54_117, 8, 8), (54_167, 0, 0)],
            100_415,
        );
        assert!(refused(&waited).contains("shows no pause"));
        // Beside a free GPU a chat needs no pause, so that proves none.
        assert!(refused(&J6bPreemptionObservation { gpu_count: 4, ..recorded(PAUSED, 44_899) }).contains("had 2 of 4 GPUs"));
    }

    #[test]
    fn j6b_refuses_a_pause_that_was_not_for_the_chats_or_never_ended() {
        let earlier = PAUSED.iter().map(|&(at, step, steps)| (at - 40_000, step, steps)).collect::<Vec<_>>();
        assert!(refused(&recorded(&earlier, 4_000)).contains("shows no pause"));
        assert!(refused(&recorded(PAUSED, 9_000)).contains("shows no pause"), "answered before the video stopped");
        assert!(refused(&recorded(&PAUSED[..5], 44_899)).contains("shows no pause"), "it never went on");
        assert!(refused(&recorded(&PAUSED[3..], 44_899)).contains("no step when the chats were asked"));
    }

    #[test]
    fn j6b_refuses_what_the_answers_do_not_say() {
        let paused = recorded(PAUSED, 44_899);
        let with = |answer: Value| J6bPreemptionObservation {
            interactive_requests: vec![InteractiveRequestTrace::read("chat 1", &answer, 44_899)],
            ..paused.clone()
        };
        assert!(refused(&with(json!({"model": "m", "effective_priority": "interactive"}))).contains("M08"));
        assert!(refused(&with(json!({"model": "m", "executed_machine": "pod"}))).contains("M07"));
        assert!(refused(&with(json!({"executed_machine": "pod", "effective_priority": "interactive"}))).contains("without a model"));
        assert!(refused(&J6bPreemptionObservation { interactive_sla_ms: 30_000, ..paused.clone() }).contains("more than 30000 ms"));
        assert!(refused(&J6bPreemptionObservation { video_gpus: 0, ..paused }).contains("had 0 of 2 GPUs"));
    }
}
