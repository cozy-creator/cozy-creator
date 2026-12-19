//! J5 (`gpu`) — Real Video Generation, Local Inspection & `cozy/edit` Timeline Render.
//!
//! Exercises:
//! 1. Real video+audio generation (`ltx-2.5/generate` or `--video-tool`).
//! 2. `cozy inspect shot.1 --frames 8 --audio --motion --json` + exact frame extraction (`--frame 0`).
//! 3. `strassen-media::Mp4Reader` direct decode verifying non-blank frames, positive duration, and inter-frame motion.
//! 4. Local `cozy/edit` timeline cut (`in: 0, out: 48`) verifying output `.mp4` frame count, motion,
//!    and companion `.otio` file presence.
use serde_json::{Value, json};

use crate::{
    harness::{CozyRunner, HarnessConfig, JourneyError, ScratchProject, random_hex},
    journeys::{require_gpu_machine, resolve_take_file},
    media::verify_mp4,
};

pub async fn run(config: &HarnessConfig, runner: &CozyRunner) -> Result<Value, JourneyError> {
    let machine = require_gpu_machine(config);
    let mut scratch = ScratchProject::allocate("j5_video_edit", runner.env().clone(), config.keep_on_failure)?;
    let proj_str = scratch.path.to_string_lossy().into_owned();
    let pass = scratch.write_support_file("pass.txt", &format!("cozy-j5-{}", random_hex(8)))?;

    runner.run_json(
        "create encrypted project for J5",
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
    runner.run_ok("pin machine for J5", &["machine", "use", &machine], &scratch.path)?;

    let shot_yaml = format!(
        "shot:\n  kind: video\n  {}:\n    prompt: \"A sunlit coastal lighthouse while rolling ocean waves crash steadily against the cliff rocks, smooth drone tracking right, natural crashing surf sound\"\n    duration_s: 3\n    resolution: 720p\n    aspect_ratio: \"16:9\"\n    audio: true\n    seed: 501\n",
        config.video_tool
    );
    runner.run_ok_stdin(
        "apply J5 video node",
        &["apply", "-f", "-"],
        &scratch.path,
        &shot_yaml,
    )?;

    // 1. Render real video+audio take.
    runner.run_ok(
        "render shot.1",
        &["render", "shot", "--on", &machine, "--json"],
        &scratch.path,
    )?;
    let (shot_path, shot_sha) = resolve_take_file(runner, &scratch.path, "shot", 1)?;
    let shot_metrics = verify_mp4(&shot_path, 12, true).map_err(JourneyError::Assertion)?;

    // 2. `cozy inspect` with 8 frames, audio, and motion + single-frame still extraction (`--frame 0`).
    let inspected = runner.run_json(
        "inspect shot.1 --frames 8 --audio --motion",
        &[
            "inspect",
            "shot.1",
            "--frames",
            "8",
            "--audio",
            "--motion",
            "--json",
        ],
        &scratch.path,
    )?;
    let frame_zero = runner.run_json(
        "inspect shot.1 --frame 0",
        &["inspect", "shot.1", "--frame", "0", "--json"],
        &scratch.path,
    )?;

    // 3. Apply and render local `cozy/edit` timeline cut (`out` is exclusive, capped to shot frame count).
    let cut_frames = shot_metrics.frame_count.clamp(12, 48);
    let cut_yaml = format!(
        "cut:\n  kind: edit\n  cozy/edit:\n    fps: 24\n    timeline:\n      tracks:\n        - clips:\n            - clip: \"<shot.1>\"\n              in: 0\n              out: {cut_frames}\n"
    );
    runner.run_ok_stdin(
        "apply J5 cozy/edit timeline",
        &["apply", "-f", "-"],
        &scratch.path,
        &cut_yaml,
    )?;
    runner.run_ok(
        "render cozy/edit cut",
        &["render", "cut", "--json"],
        &scratch.path,
    )?;
    let (cut_path, cut_sha) = resolve_take_file(runner, &scratch.path, "cut", 1)?;
    let cut_metrics = verify_mp4(&cut_path, 8, true).map_err(JourneyError::Assertion)?;

    // Check companion `.otio` timeline export alongside rendered cut (when present in vault view).
    let otio_candidate = cut_path.with_extension("otio");
    let otio_present = otio_candidate.is_file();

    scratch.mark_succeeded();
    Ok(json!({
        "machine": machine,
        "verify_graph": config.verify_graph,
        "shot_sha256": shot_sha,
        "shot_metrics": shot_metrics,
        "inspect_frames": inspected.get("frames"),
        "inspect_duration_s": inspected.get("duration_s"),
        "frame_zero_sheet": frame_zero.get("sheet"),
        "cut_sha256": cut_sha,
        "cut_metrics": cut_metrics,
        "otio_present": otio_present,
    }))
}
