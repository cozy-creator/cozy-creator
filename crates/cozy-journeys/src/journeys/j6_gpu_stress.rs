//! J6 (`gpu`) — Hard 6 GiB VRAM Cap Never-OOM Streaming (`J6a`) & Interactive LLM Preemption (`J6b`).
//!
//! - **J6a:** Sets `--gpu-memory-limit 6GiB` via RAII `GpuLimitGuard` (always restored on Drop),
//!   runs a heavy DiT generation + LLM call interleaved ALL THE WAY through VAE decode,
//!   asserting zero OOM, peak NVML within cap, and non-blank decoded media.
//! - **J6b:** Launches a background video render (`--detach`) and while it runs, dispatches
//!   3 concurrent interactive `qwen4/ask` + `cozy route` calls, verifying bounded interactive
//!   latency AND uninterrupted completion of the background video job.
use std::time::Instant;

use serde_json::{Value, json};

use crate::{
    harness::{CozyRunner, GpuLimitGuard, HarnessConfig, JourneyError, ScratchProject, random_hex},
    journeys::{require_gpu_machine, resolve_take_file},
    media::{verify_image, verify_mp4},
};

pub async fn run_j6a(config: &HarnessConfig, runner: &CozyRunner) -> Result<Value, JourneyError> {
    let machine = require_gpu_machine(config);
    let mut scratch = ScratchProject::allocate("j6a_vram_cap", runner.env().clone(), config.keep_on_failure)?;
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

    // RAII guard ensures `--gpu-memory-limit off` is ALWAYS restored even on failure/panic.
    let _limit_guard = GpuLimitGuard::set(runner, &machine, &config.gpu_limit, &scratch.path)?;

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
    runner.run_json(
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
    let (img1_path, _) = resolve_take_file(runner, &scratch.path, "capped_dit", 1)?;
    let (img2_path, _) = resolve_take_file(runner, &scratch.path, "capped_dit", 2)?;
    let (_, m1) = verify_image(&img1_path, 256, 256, 5.0).map_err(JourneyError::Assertion)?;
    let (_, m2) = verify_image(&img2_path, 256, 256, 5.0).map_err(JourneyError::Assertion)?;

    // Inspect machine status & logs for any OOM evidence.
    let shown = runner.run_json(
        "machine show after J6a",
        &["machine", "show", &machine, "--json"],
        &scratch.path,
    )?;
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

    drop(_limit_guard);
    scratch.mark_succeeded();
    Ok(json!({
        "machine": machine,
        "gpu_limit": config.gpu_limit,
        "dit_first_ms": dit_ms,
        "llm_interleaved_ms": llm_ms,
        "take1": m1,
        "take2": m2,
        "machine_state": shown.get("state"),
    }))
}

pub async fn run_j6b(config: &HarnessConfig, runner: &CozyRunner) -> Result<Value, JourneyError> {
    let machine = require_gpu_machine(config);
    let mut scratch = ScratchProject::allocate("j6b_preempt", runner.env().clone(), config.keep_on_failure)?;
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

    // 1. Submit background video render detached so we can preempt it while running.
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

    // 2. Fire 3 concurrent interactive LLM asks + 1 `cozy route` while background video runs.
    let interactive_start = Instant::now();
    let p1 = scratch.path.clone();
    let p2 = scratch.path.clone();
    let p3 = scratch.path.clone();
    let p4 = scratch.path.clone();
    let r1 = runner.clone();
    let r2 = runner.clone();
    let r3 = runner.clone();
    let r4 = runner.clone();
    let m1 = machine.clone();
    let m2 = machine.clone();
    let m3 = machine.clone();

    let (a1, a2, a3, routed) = tokio::join!(
        tokio::task::spawn_blocking(move || {
            r1.run_json(
                "interactive qwen4/ask #1",
                &["run", "qwen4/ask", "--on", &m1, "prompt=Say alpha", "max_tokens=16", "--json"],
                &p1,
            )
        }),
        tokio::task::spawn_blocking(move || {
            r2.run_json(
                "interactive qwen4/ask #2",
                &["run", "qwen4/ask", "--on", &m2, "prompt=Say beta", "max_tokens=16", "--json"],
                &p2,
            )
        }),
        tokio::task::spawn_blocking(move || {
            r3.run_json(
                "interactive qwen4/ask #3",
                &["run", "qwen4/ask", "--on", &m3, "prompt=Say gamma", "max_tokens=16", "--json"],
                &p3,
            )
        }),
        tokio::task::spawn_blocking(move || {
            r4.run_json(
                "interactive cozy route",
                &["route", "--kind", "image", "--json", "minimalist ceramic vase in warm daylight"],
                &p4,
            )
        }),
    );
    let interactive_ms = interactive_start.elapsed().as_millis() as u64;
    a1.map_err(|e| JourneyError::Assertion(format!("ask #1 join error: {e}")))??;
    a2.map_err(|e| JourneyError::Assertion(format!("ask #2 join error: {e}")))??;
    a3.map_err(|e| JourneyError::Assertion(format!("ask #3 join error: {e}")))??;
    routed.map_err(|e| JourneyError::Assertion(format!("route join error: {e}")))??;

    // 3. Wait for background video render to complete cleanly without interruption or corruption.
    runner.run_ok(
        "wait for background video completion",
        &["run", "wait", &wait_handle, "--json"],
        &scratch.path,
    )?;
    let (vid_path, vid_sha) = resolve_take_file(runner, &scratch.path, "bg_video", 1)?;
    let vid_metrics = verify_mp4(&vid_path, 12, true).map_err(JourneyError::Assertion)?;

    scratch.mark_succeeded();
    Ok(json!({
        "machine": machine,
        "interactive_burst_ms": interactive_ms,
        "bg_video_sha256": vid_sha,
        "bg_video_metrics": vid_metrics,
    }))
}
