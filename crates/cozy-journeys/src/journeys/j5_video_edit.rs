//! J5 (`gpu`) — Real Video Generation, Local Inspection & `cozy/edit` Timeline Render.
//!
//! Exercises:
//! 1. Real video+audio generation (`ltx-2.5/generate` or `--video-tool`).
//! 2. `cozy inspect shot.1 --frames 8 --audio --motion --json` + exact frame extraction (`--frame 0`)
//!    verifying the extracted frame image is a real non-blank still.
//! 3. `strassen-media::Mp4Reader` full-clip decode verifying non-blank frames across start/middle/end
//!    (median & min stddev), positive duration, inter-frame motion, and required non-silent audio on AV output.
//! 4. Local `cozy/edit` timeline cut verifying tight output `.mp4` frame count + duration parity
//!    with requested frames/FPS AND verifying companion `.otio` OpenTimelineIO artifact presence & validity.
//! 5. When `--verify-graph` is requested, inspects real run telemetry and machine logs for CUDA graph
//!    parity verification evidence and fails closed if absent or mismatched.
use std::path::PathBuf;

use serde_json::{Value, json};

use crate::{
    harness::{
        CozyRunner, HarnessConfig, JourneyError, ScratchProject, random_hex,
        verify_graph_parity_evidence, verify_plan_evidence,
    },
    journeys::{require_gpu_machine, resolve_take_details},
    media::{VideoMetrics, VideoVerifyOptions, verify_image, verify_mp4},
};

const EDIT_FPS: f64 = 24.0;

/// Build canvas YAML for a video generation node using single-field `prompt` + `duration_s`.
/// For `minimax-h3/*`, clamps `duration_s` to `[5, 15]` and emits `turbo: true` (never retired
/// `beats`, `summary`, `soundscape`, `music`, or `instructions`).
pub(crate) fn build_video_shot_yaml(
    node_name: &str,
    video_tool: &str,
    prompt: &str,
    duration_s: u32,
    seed: u64,
    with_audio_flag: bool,
) -> String {
    let escaped = serde_json::to_string(prompt).unwrap_or_else(|_| format!("\"{prompt}\""));
    if video_tool.starts_with("minimax-h3/") {
        let clamped_s = duration_s.clamp(5, 15);
        format!(
            "{node_name}:\n  kind: video\n  {video_tool}:\n    prompt: {escaped}\n    duration_s: {clamped_s}\n    aspect_ratio: \"16:9\"\n    turbo: true\n    seed: {seed}\n"
        )
    } else if with_audio_flag {
        format!(
            "{node_name}:\n  kind: video\n  {video_tool}:\n    prompt: {escaped}\n    duration_s: {duration_s}\n    resolution: 720p\n    aspect_ratio: \"16:9\"\n    audio: true\n    seed: {seed}\n"
        )
    } else {
        format!(
            "{node_name}:\n  kind: video\n  {video_tool}:\n    prompt: {escaped}\n    duration_s: {duration_s}\n    resolution: 720p\n    aspect_ratio: \"16:9\"\n    seed: {seed}\n"
        )
    }
}

/// Verified companion `.otio` OpenTimelineIO timeline artifact (`M12`).
#[derive(Clone, Debug)]
pub struct ValidatedOtio {
    pub path: PathBuf,
    pub schema: String,
    pub track_count: usize,
    pub doc: Value,
}

/// Validate that a `cozy/edit` output's duration matches the requested frame count and FPS (`M11`).
pub fn validate_cut_duration_parity(
    metrics: &VideoMetrics,
    requested_frames: usize,
    fps: f64,
    max_duration_delta_s: f64,
) -> Result<(), JourneyError> {
    if requested_frames == 0 || !fps.is_finite() || fps <= 0.0 {
        return Err(JourneyError::Assertion(format!(
            "invalid cut parity target: requested_frames={requested_frames}, fps={fps}"
        )));
    }
    let expected_cut_s = requested_frames as f64 / fps;
    if (metrics.duration_s - expected_cut_s).abs() > max_duration_delta_s {
        return Err(JourneyError::Assertion(format!(
            "cozy/edit cut duration {:.3}s mismatches requested {requested_frames} frames @ {fps} fps ({expected_cut_s:.3}s, max delta {max_duration_delta_s:.3}s)",
            metrics.duration_s
        )));
    }
    Ok(())
}

/// Validate companion `.otio` OpenTimelineIO artifact presence, JSON parseability, `OTIO_SCHEMA`
/// (`Timeline.*`), and non-empty tracks stack (`M12`).
pub fn validate_otio_companion(candidates: &[PathBuf]) -> Result<ValidatedOtio, JourneyError> {
    let otio_path = candidates
        .iter()
        .find(|p| p.is_file())
        .cloned()
        .ok_or_else(|| {
            JourneyError::Assertion(format!(
                "missing required companion .otio timeline artifact for cozy/edit cut (checked {:?})",
                candidates
            ))
        })?;
    let otio_raw = std::fs::read_to_string(&otio_path)?;
    if otio_raw.trim().is_empty() {
        return Err(JourneyError::Assertion(format!(
            "companion .otio file {} is empty",
            otio_path.display()
        )));
    }
    let otio_doc: Value = serde_json::from_str(&otio_raw).map_err(|e| {
        JourneyError::Assertion(format!(
            "companion .otio file {} is not valid JSON: {e}",
            otio_path.display()
        ))
    })?;
    let schema = otio_doc
        .get("OTIO_SCHEMA")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            JourneyError::Assertion(format!(
                "companion .otio file {} missing OTIO_SCHEMA field",
                otio_path.display()
            ))
        })?
        .to_owned();
    if !schema.starts_with("Timeline.") {
        return Err(JourneyError::Assertion(format!(
            "companion .otio file {} has unexpected OTIO_SCHEMA {schema:?} (expected Timeline.*)",
            otio_path.display()
        )));
    }
    let track_count = otio_doc
        .pointer("/tracks/children")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    if track_count == 0 {
        return Err(JourneyError::Assertion(format!(
            "companion .otio file {} missing non-empty tracks.children timeline stack",
            otio_path.display()
        )));
    }
    Ok(ValidatedOtio {
        path: otio_path,
        schema,
        track_count,
        doc: otio_doc,
    })
}

pub async fn run(config: &HarnessConfig, runner: &CozyRunner) -> Result<Value, JourneyError> {
    let machine = require_gpu_machine(config);
    let mut scratch = ScratchProject::allocate(
        "j5_video_edit",
        runner.env().clone(),
        config.keep_on_failure,
    )?;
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
    runner.run_ok(
        "pin machine for J5",
        &["machine", "use", &machine],
        &scratch.path,
    )?;

    let shot_yaml = build_video_shot_yaml(
        "shot",
        &config.video_tool,
        "A sunlit coastal lighthouse while rolling ocean waves crash steadily against the cliff rocks, smooth drone tracking right, natural crashing surf sound",
        3,
        501,
        true,
    );
    runner.run_ok_stdin(
        "apply J5 video node",
        &["apply", "-f", "-"],
        &scratch.path,
        &shot_yaml,
    )?;

    // 1. Render real video+audio take and inspect full clip + non-silent audio track.
    let mut shot_render_args = vec!["render", "shot", "--on", &machine, "--json"];
    if config.verify_plan {
        shot_render_args.push("--verify-plan");
    }
    runner.run_ok("render shot.1", &shot_render_args, &scratch.path)?;
    let shot1 = resolve_take_details(runner, &scratch.path, "shot", 1)?;
    let shot_metrics = verify_mp4(
        &shot1.path,
        VideoVerifyOptions {
            min_frames: 24,
            expected_frames: None,
            require_motion: true,
            require_non_silent_audio: true,
        },
    )
    .map_err(JourneyError::Assertion)?;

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
    let frame_zero_path = frame_zero
        .get("sheet")
        .or_else(|| frame_zero.get("file"))
        .or_else(|| frame_zero.get("image"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .ok_or_else(|| {
            JourneyError::Assertion(format!(
                "inspect shot.1 --frame 0 did not return an extracted image path: {frame_zero}"
            ))
        })?;
    let (_, frame_zero_metrics) =
        verify_image(&frame_zero_path, 64, 64, 3.0).map_err(JourneyError::Assertion)?;

    // 3. Apply and render local `cozy/edit` timeline cut (`out` is exclusive) and require exact
    //    frame-count/duration parity + companion `.otio` timeline artifact!
    let cut_frames = shot_metrics.frame_count.clamp(24, 48);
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
    let cut1 = resolve_take_details(runner, &scratch.path, "cut", 1)?;
    let cut_metrics = verify_mp4(
        &cut1.path,
        VideoVerifyOptions {
            min_frames: cut_frames.saturating_sub(2),
            expected_frames: Some((cut_frames, 2)),
            require_motion: true,
            require_non_silent_audio: true,
        },
    )
    .map_err(JourneyError::Assertion)?;
    validate_cut_duration_parity(&cut_metrics, cut_frames, EDIT_FPS, 0.15)?;

    // Require companion `.otio` timeline artifact (written at project/view root as `cut.otio` or beside `cut.mp4`).
    let otio_candidates = [
        cut1.path.with_extension("otio"),
        cut1.view_root.join("cut.otio"),
        scratch.path.join("cut.otio"),
    ];
    let otio = validate_otio_companion(&otio_candidates)?;

    // 4. Real CUDA graph parity verification (fails closed when requested without real telemetry).
    let run_numbers: Vec<u64> = shot1.run_number.into_iter().collect();
    let graph_parity = verify_graph_parity_evidence(
        runner,
        &scratch.path,
        &machine,
        &run_numbers,
        config.verify_graph,
    )?;
    let plan_verification = verify_plan_evidence(
        runner,
        &scratch.path,
        &machine,
        &run_numbers,
        config.verify_plan,
    )?;

    scratch.mark_succeeded();
    Ok(json!({
        "machine": machine,
        "verify_graph": graph_parity,
        "verify_plan": plan_verification,
        "shot_sha256": shot1.sha256,
        "shot_metrics": shot_metrics,
        "inspect_frames": inspected.get("frames"),
        "inspect_duration_s": inspected.get("duration_s"),
        "frame_zero_path": frame_zero_path.display().to_string(),
        "frame_zero_metrics": frame_zero_metrics,
        "cut_requested_frames": cut_frames,
        "cut_sha256": cut1.sha256,
        "cut_metrics": cut_metrics,
        "otio_path": otio.path.display().to_string(),
        "otio_schema": otio.schema,
        "otio_track_count": otio.track_count,
    }))
}

#[cfg(test)]
mod tests {
    use super::build_video_shot_yaml;

    #[test]
    fn minimax_h3_video_yaml_uses_single_prompt_and_duration_s() {
        let yaml = build_video_shot_yaml(
            "shot",
            "minimax-h3/generate",
            "Waves crashing against a sunlit cliff lighthouse",
            3,
            501,
            true,
        );
        assert!(yaml.contains("prompt: \"Waves crashing against a sunlit cliff lighthouse\""));
        assert!(yaml.contains("duration_s: 5"));
        assert!(yaml.contains("turbo: true"));
        for retired in ["instructions:", "summary:", "beats:", "soundscape:", "music:"] {
            assert!(
                !yaml.contains(retired),
                "minimax-h3 YAML must not emit retired key `{retired}`:\n{yaml}"
            );
        }
    }

    #[test]
    fn ltx_video_yaml_preserves_prompt_duration_resolution_and_audio() {
        let yaml = build_video_shot_yaml(
            "shot",
            "ltx-2.5/generate",
            "Coastal lighthouse in surf",
            3,
            501,
            true,
        );
        assert!(yaml.contains("prompt: \"Coastal lighthouse in surf\""));
        assert!(yaml.contains("duration_s: 3"));
        assert!(yaml.contains("resolution: 720p"));
        assert!(yaml.contains("audio: true"));
    }
}
