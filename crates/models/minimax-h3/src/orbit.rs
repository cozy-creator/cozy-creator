//! Pure-orchestration `orbit` (`orb360`) 360-degree clockwise looping turntable over MiniMax-H3
//! (`Ref2VA` + 8-step PDD-8 Turbo + `matlowai/orb360@0.1.1` LoRA — zero new model weights!).
//!
//! Exact Rust port of `packages/orbit/orbit/__init__.py`:
//! - Deterministic 4%-rim backdrop classifier (`classify_backdrop`: `""` / `"plain"` / `"white"`).
//! - Exact 15 s (`362` generated frames -> drop last frame -> `361` looping frames) 4-milestone
//!   (`0, 120, 240, 361` -> `0°, 120°, 240°, 360°`) `ORB360_CW` 6-section caption builder
//!   (`build_orbit_caption`).
//! - The seam: how close the last frame, which is the first one again, comes to it, as PSNR on 96×54 greyscale
//!   (`compute_seam_psnr_db`).
//! - Silent all-intra (`keyframe_interval = 1`) BT.709 MP4 configuration with exact
//!   `{"orbit": {"degrees": 360, "direction": "cw", "loops": true}}` container metadata JSON.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use strassen_media::mux::{Mp4StreamWriterConfig, VideoColorRange};
use crate::plates::{
    H3_ORB360_ALIGNED_FRAMES, H3_ORB360_DEFAULT_REF, H3_ORB360_DURATION_S, H3_ORB360_TRIGGER,
    Orb360Spec,
};
use crate::{H3_FPS, MinimaxH3Error, MinimaxH3Variant, Result};

/// Default MATLOWAI ORB360 LoRA Hub reference (`matlowai/orb360@0.1.1`).
pub const ORBIT_LORA_REF: &str = H3_ORB360_DEFAULT_REF;
/// Exact-case trained prompt trigger (`ORB360_CW`).
pub const ORBIT_TRIGGER: &str = H3_ORB360_TRIGGER;
/// Canonical orbit shot duration in seconds (`15` s).
pub const ORBIT_DURATION_S: u32 = H3_ORB360_DURATION_S;
/// Aligned H3 generated frame count for 15 s (`17 * 21 + 5 = 362` frames).
pub const ORBIT_GENERATED_FRAMES: u32 = H3_ORB360_ALIGNED_FRAMES;
/// Final emitted looping frame count (`362 - 1 = 361`; last frame duplicates frame 0 and is dropped).
pub const ORBIT_LOOP_FRAMES: u32 = ORBIT_GENERATED_FRAMES - 1;
/// Every frame is an I-frame (`GOP = 1`) so interactive scrubbers jump to any angle immediately.
pub const ORBIT_KEYFRAME_INTERVAL: u32 = 1;
/// Thumbnail dimensions used for seam PSNR (`96 × 54` greyscale, matching `loopcut.py`).
pub const ORBIT_THUMB_WIDTH: usize = 96;
pub const ORBIT_THUMB_HEIGHT: usize = 54;

// ============================================================================
// Deterministic 4%-Rim Backdrop Classifier (`strassen_media::image_ops`)
// ============================================================================

/// Backdrop classification emitted by [`classify_backdrop`] (`""`, `"plain"`, or `"white"`).
pub use strassen_media::image_ops::RimBackdrop as OrbitBackdrop;

/// Deterministic 4%-rim backdrop classifier matching `packages/orbit/orbit/__init__.py::backdrop`.
pub fn classify_backdrop(rgb8: &[u8], width: usize, height: usize) -> Result<OrbitBackdrop> {
    Ok(strassen_media::image_ops::classify_rim_backdrop(rgb8, width, height)?)
}

// ============================================================================
// Exact 4-Milestone `ORB360_CW` 6-Section Prompt Builder
// ============================================================================

/// One azimuth milestone in the 4-milestone (`0°, 120°, 240°, 360°`) orbit schedule.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OrbitMilestone {
    pub index: usize,
    pub frame: u32,
    pub seconds: f64,
    pub degrees: u32,
    pub corresponds_to_picture_1: bool,
}

/// Compute the 4 azimuth milestones (`0°, 120°, 240°, 360°`) over `frames` generated frames.
///
/// For canonical 15 s (`frames = 362`): `last = 361`, yielding zero-based frames
/// `[0, 120, 240, 361]` at `[0.000000, 5.000000, 10.000000, 15.041667]` seconds.
pub fn orbit_milestones(frames: u32) -> Result<[OrbitMilestone; 4]> {
    if frames < 4 {
        return Err(MinimaxH3Error::Geometry(format!(
            "orbit_milestones requires frames >= 4 (got {frames})"
        )));
    }
    let last = frames - 1;
    let mut out = [OrbitMilestone {
        index: 0,
        frame: 0,
        seconds: 0.0,
        degrees: 0,
        corresponds_to_picture_1: true,
    }; 4];
    for (k, slot) in out.iter_mut().enumerate() {
        let ku = k as u32;
        let frame = (last * ku) / 3;
        *slot = OrbitMilestone {
            index: k,
            frame,
            seconds: f64::from(frame) / f64::from(H3_FPS),
            degrees: 120 * ku,
            corresponds_to_picture_1: k == 0 || k == 3,
        };
    }
    Ok(out)
}

/// Extract extra user prompt text beyond `<mention>` placeholders, matching `orbit/__init__.py::said`.
///
/// Returns trimmed `prompt` if any alphanumeric character exists outside `<...>` mentions;
/// otherwise returns an empty string.
pub fn extract_orbit_extra_words(prompt: &str) -> String {
    let trimmed = prompt.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    // Strip `<[^<>\n]+>` mentions without regex dependencies.
    let bytes = trimmed.as_bytes();
    let mut i = 0usize;
    let mut stripped = String::with_capacity(trimmed.len());
    while i < bytes.len() {
        if bytes[i] == b'<' {
            let mut j = i + 1;
            let mut found_end = None;
            while j < bytes.len() {
                if bytes[j] == b'>' {
                    if j > i + 1 {
                        found_end = Some(j);
                    }
                    break;
                }
                if bytes[j] == b'<' || bytes[j] == b'\n' {
                    break;
                }
                j += 1;
            }
            if let Some(end_idx) = found_end {
                i = end_idx + 1;
                continue;
            }
        }
        let ch = trimmed[i..].chars().next().unwrap();
        stripped.push(ch);
        i += ch.len_utf8();
    }
    if stripped.chars().any(char::is_alphanumeric) {
        trimmed.to_owned()
    } else {
        String::new()
    }
}

/// Build the exact 6-section `ORB360_CW` trained caption matching `packages/orbit/orbit/__init__.py::caption`:
/// `subject_definitions:`, `summary:`, `retention_analysis:`, `detailed_description:` (with the
/// 4 azimuth milestones and frozen-scene directive), `overall_soundscape:\nN/A`, and
/// `non_diegetic_music:\nN/A`.
pub fn build_orbit_caption(
    subject: &str,
    extra_words: &str,
    frames: u32,
    backdrop: OrbitBackdrop,
) -> Result<String> {
    let subject = subject.trim();
    if subject.is_empty() {
        return Err(MinimaxH3Error::InvalidRequest(
            "Orbit turns around a picture: mention it in the prompt, like <picture>.".into(),
        ));
    }
    let milestones = orbit_milestones(frames)?;
    let s = format!("<{subject}>");
    let (where_clause, kept_clause, scene) = match backdrop {
        OrbitBackdrop::White | OrbitBackdrop::Plain => {
            let backdrop_words = if backdrop == OrbitBackdrop::White {
                "plain white"
            } else {
                "plain"
            };
            let empty_words = if backdrop == OrbitBackdrop::White {
                "plain, empty white"
            } else {
                "plain and empty"
            };
            let where_clause = format!("against the {backdrop_words} background shown in <Picture 1>");
            let kept_clause = format!("its {backdrop_words} background and light");
            let scene = format!(
                "The shot begins from <Picture 1>, with its {backdrop_words} background and studio light. \
                 The camera performs exactly one smooth clockwise 360-degree orbit around the completely \
                 stationary {s}, at constant radius, constant elevation, constant focal length, constant \
                 speed, and constant framing, ending at the starting viewpoint. The subject remains \
                 perfectly rigid and stationary. The background stays the same {empty_words} all the way \
                 around, with no ground, sky, landscape or weather. Everything is frozen in time: hair, \
                 clothing and loose parts do not move."
            );
            (where_clause, kept_clause, scene)
        }
        OrbitBackdrop::Scene => {
            let where_clause = "in the real environment shown in <Picture 1>".to_owned();
            let kept_clause = "its environment, weather and light".to_owned();
            let scene = format!(
                "The shot begins from <Picture 1>, with its exact environment, ground, background, \
                 weather and light. The camera performs exactly one smooth clockwise 360-degree orbit \
                 around the completely stationary {s}, at constant radius, constant elevation, constant \
                 focal length, constant speed, and constant framing, ending at the starting viewpoint. \
                 The subject remains perfectly rigid and stationary. The surrounding real scene stays in \
                 place in the world and is revealed consistently as the camera circles, continuing the \
                 same location, terrain and sky seen in <Picture 1>. Everything in the scene is frozen in \
                 time: falling snow, rain, dust and particles hang motionless in mid-air; fur, hair, \
                 feathers, grass, leaves, water and clouds do not move."
            );
            (where_clause, kept_clause, scene)
        }
    };

    let milestone_lines: Vec<String> = milestones
        .iter()
        .map(|m| {
            let view = if m.corresponds_to_picture_1 {
                "; the viewpoint corresponds to <Picture 1>"
            } else {
                ""
            };
            format!(
                "At {:.6} seconds (zero-based frame {}), the camera has advanced {} degrees clockwise from its starting azimuth{view}.",
                m.seconds, m.frame, m.degrees
            )
        })
        .collect();

    let mut lines = vec![
        "subject_definitions:".to_owned(),
        format!(
            "{s} is the exact same rigid subject shown in <Picture 1>. Its geometry, proportions, materials, colors, markings, and surface details remain unchanged."
        ),
        "<Picture 1> is the first-frame viewpoint of [Shot 1].".to_owned(),
        String::new(),
        "summary:".to_owned(),
        format!(
            "{ORBIT_TRIGGER}. A frozen-moment 360-degree orbit of {s} {where_clause}, like a single instant stopped in time."
        ),
        String::new(),
        "retention_analysis:".to_owned(),
        format!(
            "{s} (appears in [Shot 1]): fully_preserved - its geometry, proportions, materials, colors, markings and surface details are retained, and it stays completely frozen."
        ),
        format!(
            "<Picture 1> ([Shot 1] first frame and last frame): fully_preserved - the orbit starts and ends on this view, including {kept_clause}."
        ),
        String::new(),
        "detailed_description:".to_owned(),
        format!(
            "[Shot 1] {scene} No articulation, deformation, secondary motion, wind, zoom, dolly, camera roll, cuts, lighting changes, or scene changes."
        ),
    ];

    if !extra_words.is_empty() {
        lines.push(extra_words.to_owned());
    }

    lines.push(String::new());
    lines.push(
        "All four milestones below belong to the same uninterrupted [Shot 1], not separate shots. \
         The video runs at 24 fps. Angles describe camera motion clockwise as viewed from above, \
         relative to the starting camera azimuth; the subject itself does not rotate. The camera \
         moves continuously at constant angular speed between these milestones, without pausing, \
         reversing or completing extra turns."
            .to_owned(),
    );
    lines.extend(milestone_lines);
    lines.push(String::new());
    lines.push(
        "The entire subject is a single frozen three-dimensional scene throughout the shot. Every \
         visible eyelid keeps its reference position: no blinking. Each eye keeps a fixed gaze \
         relative to the head and never tracks the moving camera. Facial expression, mouth, head, \
         hands, feet and body pose remain unchanged. Hair strands, clothing, ribbons, accessories \
         and loose parts are rigidly fixed in the same positions. There is no breathing, sway, \
         settling or secondary motion. Only the camera changes position. Camera radius, elevation, \
         focal length and look-at point stay fixed. Lighting stays fixed in world space; normal \
         viewpoint-dependent shading and reflections remain physically consistent."
            .to_owned(),
    );
    lines.push(String::new());
    lines.push("overall_soundscape:".to_owned());
    lines.push("N/A".to_owned());
    lines.push(String::new());
    lines.push("non_diegetic_music:".to_owned());
    lines.push("N/A".to_owned());

    Ok(lines.join("\n"))
}

// ============================================================================
// The Seam: 96×54 Greyscale PSNR (`strassen_media::image_ops`)
// ============================================================================

/// Compute loop-seam PSNR in dB between two RGB8 frames on `96 × 54` greyscale thumbnails
/// (matching `orbit/__init__.py::grey` + `psnr`; returns `99.0` dB for identical frames).
pub fn compute_seam_psnr_db(
    frame_a_rgb8: &[u8],
    frame_b_rgb8: &[u8],
    width: usize,
    height: usize,
) -> Result<f64> {
    Ok(strassen_media::image_ops::thumb_psnr_db(
        frame_a_rgb8,
        frame_b_rgb8,
        width,
        height,
        ORBIT_THUMB_WIDTH,
        ORBIT_THUMB_HEIGHT,
    )?)
}

// ============================================================================
// Silent GOP=1 MP4 Metadata JSON & End-to-End Orbit Orchestration Plan
// ============================================================================

/// Viewer metadata payload embedded in silent GOP=1 orbit MP4 outputs:
/// `{"orbit": {"degrees": 360, "direction": "cw", "loops": true}}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OrbitMetadata {
    pub degrees: u32,
    pub direction: String,
    pub loops: bool,
}

impl Default for OrbitMetadata {
    fn default() -> Self {
        Self {
            degrees: 360,
            direction: "cw".to_owned(),
            loops: true,
        }
    }
}

/// Return the exact container metadata JSON object expected by Cozy's interactive orbit viewer:
/// `{"orbit": {"degrees": 360, "direction": "cw", "loops": true}}`.
pub fn orbit_metadata_json() -> serde_json::Value {
    serde_json::json!({
        "orbit": {
            "degrees": 360,
            "direction": "cw",
            "loops": true
        }
    })
}

/// Build an all-intra (`keyframe_interval = 1`) 24 fps BT.709 [`Mp4StreamWriterConfig`]
/// with the exact `{"orbit": {"degrees": 360, "direction": "cw", "loops": true}}` metadata JSON
/// attached in the MP4 `"comment"` container tag.
pub fn orbit_mp4_config(
    output_path: impl Into<PathBuf>,
    width: u32,
    height: u32,
) -> Mp4StreamWriterConfig {
    let json_str = orbit_metadata_json().to_string();
    Mp4StreamWriterConfig::all_intra(output_path, width, height)
        .with_color_range(VideoColorRange::Limited)
        .with_metadata_tag("comment", json_str)
}

/// Complete zero-new-weights orchestration plan for one `orbit` generation over MiniMax-H3
/// (`Ref2VA` + 8-step PDD-8 Turbo + `matlowai/orb360@0.1.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrbitOrchestrationPlan {
    /// Always `MinimaxH3Variant::Ref2va` (`transformer_ref`).
    pub trunk: MinimaxH3Variant,
    /// Always `true` (8-step PDD-8 Turbo overlay).
    pub turbo: bool,
    /// `matlowai/orb360@0.1.1` adapter specification.
    pub orb360: Orb360Spec,
    /// Classified backdrop (`Scene`, `Plain`, or `White`).
    pub backdrop: OrbitBackdrop,
    /// Target duration (`15` s) and H3 frame counts (`362` generated -> `361` emitted).
    pub duration_s: u32,
    pub generated_frames: u32,
    pub loop_frames: u32,
    /// Exact 4-milestone azimuth schedule (`0, 120, 240, 361`).
    pub milestones: [OrbitMilestone; 4],
    /// Exact 6-section `ORB360_CW` prompt passed to H3 `Ref2VA`.
    pub caption: String,
    /// Exact MP4 container metadata JSON (`{"orbit": {"degrees": 360, "direction": "cw", "loops": true}}`).
    pub metadata_json: serde_json::Value,
    /// Always `1` (all-intra GOP=1 for instant canvas angle scrubbing).
    pub keyframe_interval: u32,
    /// Always `true` (silent video with zero audio stream).
    pub silent: bool,
}

/// Build the complete deterministic [`OrbitOrchestrationPlan`] from the subject mention name,
/// raw user prompt and subject RGB8 pixels.
pub fn plan_orbit_turn(
    subject_mention: &str,
    prompt: &str,
    subject_rgb8: &[u8],
    width: usize,
    height: usize,
) -> Result<OrbitOrchestrationPlan> {
    let backdrop = classify_backdrop(subject_rgb8, width, height)?;
    let extra_words = extract_orbit_extra_words(prompt);
    let milestones = orbit_milestones(ORBIT_GENERATED_FRAMES)?;
    let caption = build_orbit_caption(subject_mention, &extra_words, ORBIT_GENERATED_FRAMES, backdrop)?;
    let orb360 = Orb360Spec::default();
    Ok(OrbitOrchestrationPlan {
        trunk: MinimaxH3Variant::Ref2va,
        turbo: true,
        orb360,
        backdrop,
        duration_s: ORBIT_DURATION_S,
        generated_frames: ORBIT_GENERATED_FRAMES,
        loop_frames: ORBIT_LOOP_FRAMES,
        milestones,
        caption,
        metadata_json: orbit_metadata_json(),
        keyframe_interval: ORBIT_KEYFRAME_INTERVAL,
        silent: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orbit_backdrop_seam_psnr_and_plan_delegate_with_exact_semantics() {
        let white = vec![240u8; 64 * 64 * 3];
        let plain = vec![120u8; 64 * 64 * 3];
        let scene: Vec<u8> = (0..64 * 64 * 3).map(|i| ((i * 73) % 256) as u8).collect();
        assert_eq!(classify_backdrop(&white, 64, 64).unwrap(), OrbitBackdrop::White);
        assert_eq!(classify_backdrop(&plain, 64, 64).unwrap(), OrbitBackdrop::Plain);
        assert_eq!(classify_backdrop(&scene, 64, 64).unwrap(), OrbitBackdrop::Scene);
        assert_eq!(compute_seam_psnr_db(&white, &white, 64, 64).unwrap(), 99.0);
        assert!(compute_seam_psnr_db(&white, &plain, 64, 64).unwrap() < 15.0);

        let plan = plan_orbit_turn("figurine", "<figurine>", &white, 64, 64).unwrap();
        assert_eq!((plan.backdrop, plan.generated_frames, plan.loop_frames), (OrbitBackdrop::White, 362, 361));
        assert!(plan.caption.contains(ORBIT_TRIGGER));
    }
}

