//! J6 (`gpu`) — Hard 6 GiB VRAM Cap Never-OOM Streaming (`J6a`) & Interactive LLM Preemption (`J6b`).
//!
//! - **J6a:** Captures the machine's prior GPU memory limit via RAII `GpuLimitGuard` (restoring the
//!   exact prior limit and failing loudly if restoration fails), sets `--gpu-memory-limit 6GiB`,
//!   runs a heavy DiT generation + interleaved 35B MoE LLM call + second DiT take ALL THE WAY
//!   through VAE decode, and verifies real execution + measured peak VRAM telemetry (`<= cap_bytes`,
//!   zero OOM counters) + non-blank decoded media.
//! - **J6b:** Verifies multi-GPU topology (`>= 2` GPUs), launches a detached background video render,
//!   polls live run/machine status until the video job has **actually entered denoising (`step >= 1`)**,
//!   fires 3 concurrent foreground **interactive priority** calls (`cozy route` -> `POST /v1/prompts/route`
//!   -> `RequestPriority::Interactive`), enforces an explicit latency SLA, and verifies the background
//!   video finishes cleanly with full-clip media integrity.
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::{
    harness::{CozyRunner, GpuLimitGuard, HarnessConfig, JourneyError, ScratchProject, random_hex},
    journeys::{fetch_run_full, require_gpu_machine, resolve_take_details},
    media::{VideoVerifyOptions, verify_image, verify_mp4},
};

const BG_DENOISE_WAIT_TIMEOUT: Duration = Duration::from_secs(240);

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

    // Inspect real run telemetry (execution proof, peak NVML/allocator VRAM, and OOM counters).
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

    let max_measured_peak_bytes = [
        run1_telemetry.peak_vram_bytes,
        llm_telemetry.peak_vram_bytes,
        run2_telemetry.peak_vram_bytes,
    ]
    .into_iter()
    .flatten()
    .max()
    .ok_or_else(|| {
        JourneyError::Assertion(
            "J6a failed: no peak VRAM telemetry (measurements.memory.driver[].peak_bytes or report.measured[].memory[].peak) was reported by any run".into(),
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
            "J6a peak VRAM exceeded cap: measured {max_measured_peak_bytes} bytes > cap {cap_bytes} bytes ({})",
            config.gpu_limit
        )));
    }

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
    if let Some(used) = live_gpu_used_bytes
        && used > cap_bytes
    {
        return Err(JourneyError::Assertion(format!(
            "machine {machine} live NVML memory_used_bytes ({used}) exceeded cap ({cap_bytes})"
        )));
    }

    let logs = runner.run_raw(
        "machine logs after J6a",
        &["machine", "logs", &machine, "--lines", "120"],
        &scratch.path,
    )?;
    if logs.stdout.contains("CUDA_ERROR_OUT_OF_MEMORY")
        || logs.stdout.contains("out of memory")
    {
        return Err(JourneyError::Assertion(
            "detected OOM string in machine logs during 6 GiB capped run".into(),
        ));
    }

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

struct RunVramTelemetry {
    run_ref: String,
    execution_ms: u64,
    peak_vram_bytes: Option<u64>,
    oom_count: u64,
}

impl RunVramTelemetry {
    fn as_json(&self) -> Value {
        json!({
            "run": self.run_ref,
            "execution_ms": self.execution_ms,
            "peak_vram_bytes": self.peak_vram_bytes,
            "oom_count": self.oom_count,
        })
    }
}

fn inspect_run_vram_telemetry(
    runner: &CozyRunner,
    project_dir: &std::path::Path,
    run_ref: &str,
    label: &str,
    cap_bytes: u64,
) -> Result<RunVramTelemetry, JourneyError> {
    let full = fetch_run_full(runner, project_dir, run_ref)?;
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

    // Collect peak VRAM from `measurements.memory.driver[].peak_bytes` and `report.measured[].memory[].peak`.
    let driver_peak = full
        .pointer("/measurements/memory/driver")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|gpu| gpu.get("peak_bytes").and_then(Value::as_u64))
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
    let peak_vram_bytes = match (driver_peak, report_peak) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };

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
            "J6a {label} (run {run_ref}) peak VRAM {peak} bytes exceeded cap {cap_bytes} bytes"
        )));
    }

    Ok(RunVramTelemetry {
        run_ref: run_ref.to_owned(),
        execution_ms,
        peak_vram_bytes,
        oom_count,
    })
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

    for (idx, doc) in [(1, &res1), (2, &res2), (3, &res3)] {
        let model = doc
            .get("model")
            .or_else(|| doc.get("model_key"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty());
        if model.is_none() {
            return Err(JourneyError::Assertion(format!(
                "interactive route #{idx} returned no routed model: {doc}"
            )));
        }
    }

    let max_call_ms = ms1.max(ms2).max(ms3);
    if interactive_burst_ms > config.interactive_sla_ms || max_call_ms > config.interactive_sla_ms {
        return Err(JourneyError::Assertion(format!(
            "J6b interactive preemption latency SLA exceeded: burst={interactive_burst_ms}ms, calls=[{ms1}ms, {ms2}ms, {ms3}ms], SLA={}ms",
            config.interactive_sla_ms
        )));
    }

    // 4. Wait for background video render to complete cleanly without interruption or corruption.
    runner.run_ok(
        "wait for background video completion",
        &["run", "wait", &wait_handle, "--json"],
        &scratch.path,
    )?;
    let vid1 = resolve_take_details(runner, &scratch.path, "bg_video", 1)?;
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
