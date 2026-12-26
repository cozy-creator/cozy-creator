//! Pure-orchestration `orbit` (`orb360`) 360-degree clockwise looping turntable over MiniMax-H3
//! (`Ref2VA` + 8-step PDD-8 Turbo + `matlowai/orb360@0.1.1` LoRA — zero new model weights!).
//!
//! Exact Rust port of `packages/orbit/orbit/__init__.py`:
//! - Deterministic 4%-rim backdrop classifier (`classify_backdrop`: `""` / `"plain"` / `"white"`).
//! - Exact 15 s (`362` generated frames -> drop last frame -> `361` looping frames) 4-milestone
//!   (`0, 120, 240, 361` -> `0°, 120°, 240°, 360°`) `ORB360_CW` 6-section caption builder
//!   (`build_orbit_caption`).
//! - Loop closure planner (`OrbitLoopMode::{Pinned, Bridged}`) with 96×54 greyscale seam PSNR
//!   (`compute_seam_psnr_db`) and 5 s FL2VA bridge prompt/resampling for `Bridged`.
//! - Silent all-intra (`keyframe_interval = 1`) BT.709 MP4 configuration with exact
//!   `{"orbit": {"degrees": 360, "direction": "cw", "loops": true}}` container metadata JSON.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use strassen_media::mux::Mp4StreamWriterConfig;
use crate::plates::{
    H3_ORB360_ALIGNED_FRAMES, H3_ORB360_DEFAULT_REF, H3_ORB360_DURATION_S, H3_ORB360_TRIGGER,
    Orb360Spec,
};
use crate::{H3_FPS, H3_MIN_DURATION_S, MinimaxH3Error, MinimaxH3Variant, Result};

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
/// Share of the turn redrawn in `OrbitLoopMode::Bridged` (`1/12` ≈ 30° from ~330° to 360°).
pub const ORBIT_JOIN_FRACTION: f64 = 1.0 / 12.0;
/// Duration of the FL2VA loop-bridge shot in `OrbitLoopMode::Bridged` (`5` s).
pub const ORBIT_BRIDGE_DURATION_S: u32 = H3_MIN_DURATION_S;
/// Every frame is an I-frame (`GOP = 1`) so interactive scrubbers jump to any angle immediately.
pub const ORBIT_KEYFRAME_INTERVAL: u32 = 1;
/// Thumbnail dimensions used for seam PSNR (`96 × 54` greyscale, matching `loopcut.py`).
pub const ORBIT_THUMB_WIDTH: usize = 96;
pub const ORBIT_THUMB_HEIGHT: usize = 54;
/// Maximum pixel budget read by the 4%-rim backdrop classifier (`1 << 16 = 65536`).
pub const ORBIT_BACKDROP_MAX_PIXELS: usize = 1 << 16;
/// Rim thickness fraction (`4%` of shorter side, minimum `2` px).
pub const ORBIT_BACKDROP_RIM_FRACTION: f64 = 0.04;
/// Maximum per-channel absolute deviation from rim median to count as an inlier (`< 16`).
pub const ORBIT_BACKDROP_TOLERANCE: f64 = 16.0;
/// Minimum fraction of rim pixels within tolerance to classify as a uniform backdrop (`>= 0.85`).
pub const ORBIT_BACKDROP_INLIER_RATIO: f64 = 0.85;
/// Minimum median RGB channel value to classify a uniform backdrop as `"white"` (`> 200`).
pub const ORBIT_WHITE_THRESHOLD: f64 = 200.0;

// ============================================================================
// Deterministic 4%-Rim Backdrop Classifier
// ============================================================================

/// Backdrop classification emitted by [`classify_backdrop`] (`""`, `"plain"`, or `"white"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OrbitBackdrop {
    /// Real/textured scene backdrop (`""` in `orbit/__init__.py`).
    Scene,
    /// Uniform non-white studio/flat backdrop (`"plain"`).
    Plain,
    /// Uniform bright white studio backdrop (`"white"`, `min(median_rgb) > 200`).
    White,
}

impl OrbitBackdrop {
    /// Exact string label matching `orbit/__init__.py::backdrop` (`""` | `"plain"` | `"white"`).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Scene => "",
            Self::Plain => "plain",
            Self::White => "white",
        }
    }

    /// True if the image has a uniform plain/white backdrop rather than a full scene.
    #[inline]
    pub const fn is_plain(self) -> bool {
        !matches!(self, Self::Scene)
    }
}

fn validate_rgb8_buffer(rgb8: &[u8], width: usize, height: usize, label: &str) -> Result<()> {
    if width == 0 || height == 0 {
        return Err(MinimaxH3Error::Geometry(format!(
            "{label}: image dimensions ({width}x{height}) must be positive"
        )));
    }
    let expected = width
        .checked_mul(height)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| MinimaxH3Error::Geometry(format!("{label}: image size overflow")))?;
    if rgb8.len() != expected {
        return Err(MinimaxH3Error::Geometry(format!(
            "{label}: RGB8 buffer len {} != expected {expected} ({width}x{height}x3)",
            rgb8.len()
        )));
    }
    Ok(())
}

/// Downsample an RGB8 image proportionally so `w * h <= max_pixels` using area/box averaging.
fn downsample_rgb8_max_pixels(
    rgb8: &[u8],
    width: usize,
    height: usize,
    max_pixels: usize,
) -> Result<(Vec<u8>, usize, usize)> {
    Ok(strassen_media::resize::downsample_rgb8_max_pixels(
        rgb8, width, height, max_pixels,
    )?)
}

fn median_i16(mut values: Vec<i16>) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_unstable();
    let mid = values.len() / 2;
    if values.len().is_multiple_of(2) {
        0.5 * (f64::from(values[mid - 1]) + f64::from(values[mid]))
    } else {
        f64::from(values[mid])
    }
}

/// Deterministic 4%-rim backdrop classifier matching `packages/orbit/orbit/__init__.py::backdrop`:
///
/// 1. Bounds image area to `<= 65536` (`1 << 16`) pixels.
/// 2. Takes all pixels within the outer `edge = max(2, round(min(H, W) * 0.04))` rim on top,
///    bottom, left, and right edges (concatenated in the exact NumPy order).
/// 3. Computes per-channel median `middle = [med_r, med_g, med_b]`.
/// 4. Computes fraction of rim pixels with `max(|px - middle|) < 16`.
/// 5. If `< 0.85` -> [`OrbitBackdrop::Scene`] (`""`); else if `min(middle) > 200` ->
///    [`OrbitBackdrop::White`] (`"white"`); else [`OrbitBackdrop::Plain`] (`"plain"`).
pub fn classify_backdrop(rgb8: &[u8], width: usize, height: usize) -> Result<OrbitBackdrop> {
    validate_rgb8_buffer(rgb8, width, height, "classify_backdrop")?;
    let (pixels, w, h) =
        downsample_rgb8_max_pixels(rgb8, width, height, ORBIT_BACKDROP_MAX_PIXELS)?;
    let min_side = w.min(h);
    let edge = ((min_side as f64) * ORBIT_BACKDROP_RIM_FRACTION)
        .round_ties_even()
        .max(2.0) as usize;
    let edge = edge.min(min_side);

    let total_rim = 2 * edge * w + 2 * h * edge;
    let mut rs = Vec::with_capacity(total_rim);
    let mut gs = Vec::with_capacity(total_rim);
    let mut bs = Vec::with_capacity(total_rim);

    let mut push_px = |y: usize, x: usize| {
        let off = (y * w + x) * 3;
        rs.push(i16::from(pixels[off]));
        gs.push(i16::from(pixels[off + 1]));
        bs.push(i16::from(pixels[off + 2]));
    };

    // Exact NumPy rim concatenation order: top, bottom, left, right.
    for y in 0..edge {
        for x in 0..w {
            push_px(y, x);
        }
    }
    for y in (h - edge)..h {
        for x in 0..w {
            push_px(y, x);
        }
    }
    for y in 0..h {
        for x in 0..edge {
            push_px(y, x);
        }
    }
    for y in 0..h {
        for x in (w - edge)..w {
            push_px(y, x);
        }
    }

    let med_r = median_i16(rs.clone());
    let med_g = median_i16(gs.clone());
    let med_b = median_i16(bs.clone());

    let mut inliers = 0usize;
    for i in 0..rs.len() {
        let dr = (f64::from(rs[i]) - med_r).abs();
        let dg = (f64::from(gs[i]) - med_g).abs();
        let db = (f64::from(bs[i]) - med_b).abs();
        let max_diff = dr.max(dg).max(db);
        if max_diff < ORBIT_BACKDROP_TOLERANCE {
            inliers += 1;
        }
    }

    let ratio = (inliers as f64) / (rs.len() as f64);
    if ratio < ORBIT_BACKDROP_INLIER_RATIO {
        return Ok(OrbitBackdrop::Scene);
    }
    if med_r.min(med_g).min(med_b) > ORBIT_WHITE_THRESHOLD {
        Ok(OrbitBackdrop::White)
    } else {
        Ok(OrbitBackdrop::Plain)
    }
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
// Loop Closure Planner (`Pinned` & `Bridged`) + 96×54 Greyscale Seam PSNR
// ============================================================================

/// Loop closure strategy for `orbit` (`Pinned` is the production default).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OrbitLoopMode {
    /// Single Ref2VA shot with `first_frame = last_frame = subject`; drops the final duplicate frame
    /// (`362 -> 361` frames).
    #[default]
    Pinned,
    /// Unpinned Ref2VA turn cut where tail comes closest to frame 0, with its final `1/12` redrawn
    /// by a 5 s FL2VA bridge shot without ORB360 LoRA and resampled into that span.
    Bridged,
}

/// Convert an RGB8 frame to a `96 × 54` (`ORBIT_THUMB_WIDTH × ORBIT_THUMB_HEIGHT`) `f32` luma
/// thumbnail (ITU-R 601 `0.299 R + 0.587 G + 0.114 B`, matching `PIL.Image.convert("L").resize((96, 54))`).
pub fn rgb8_to_grey_thumb_96x54(rgb8: &[u8], width: usize, height: usize) -> Result<Vec<f32>> {
    validate_rgb8_buffer(rgb8, width, height, "rgb8_to_grey_thumb_96x54")?;
    let mut out = vec![0.0f32; ORBIT_THUMB_WIDTH * ORBIT_THUMB_HEIGHT];
    let sx_scale = (width as f64) / (ORBIT_THUMB_WIDTH as f64);
    let sy_scale = (height as f64) / (ORBIT_THUMB_HEIGHT as f64);

    for dy in 0..ORBIT_THUMB_HEIGHT {
        let fy = (((dy as f64) + 0.5) * sy_scale - 0.5).clamp(0.0, (height - 1) as f64);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(height - 1);
        let wy = fy - (y0 as f64);
        for dx in 0..ORBIT_THUMB_WIDTH {
            let fx = (((dx as f64) + 0.5) * sx_scale - 0.5).clamp(0.0, (width - 1) as f64);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(width - 1);
            let wx = fx - (x0 as f64);

            let luma = |y: usize, x: usize| -> f64 {
                let off = (y * width + x) * 3;
                (0.299 * f64::from(rgb8[off])
                    + 0.587 * f64::from(rgb8[off + 1])
                    + 0.114 * f64::from(rgb8[off + 2]))
                .round()
                .clamp(0.0, 255.0)
            };
            let top = luma(y0, x0) * (1.0 - wx) + luma(y0, x1) * wx;
            let bot = luma(y1, x0) * (1.0 - wx) + luma(y1, x1) * wx;
            out[dy * ORBIT_THUMB_WIDTH + dx] = (top * (1.0 - wy) + bot * wy) as f32;
        }
    }
    Ok(out)
}

/// Compute PSNR in dB between two equal-length `f32` greyscale thumbnails (`99.0` dB if exact match).
pub fn grey_thumb_psnr_db(a: &[f32], b: &[f32]) -> Result<f64> {
    if a.is_empty() || a.len() != b.len() {
        return Err(MinimaxH3Error::Geometry(format!(
            "grey_thumb_psnr_db expects equal non-empty slices, got {} vs {}",
            a.len(),
            b.len()
        )));
    }
    let mse = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = f64::from(x) - f64::from(y);
            d * d
        })
        .sum::<f64>()
        / (a.len() as f64);
    if mse == 0.0 {
        Ok(99.0)
    } else {
        Ok(10.0 * ((255.0 * 255.0) / mse).log10())
    }
}

/// Compute loop-seam PSNR in dB between two RGB8 frames on `96 × 54` greyscale thumbnails
/// (matching `orbit/__init__.py::grey` + `psnr`; returns `99.0` dB for identical frames).
pub fn compute_seam_psnr_db(
    frame_a_rgb8: &[u8],
    frame_b_rgb8: &[u8],
    width: usize,
    height: usize,
) -> Result<f64> {
    let a = rgb8_to_grey_thumb_96x54(frame_a_rgb8, width, height)?;
    let b = rgb8_to_grey_thumb_96x54(frame_b_rgb8, width, height)?;
    grey_thumb_psnr_db(&a, &b)
}

/// Loop closure plan for [`OrbitLoopMode::Pinned`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrbitPinnedLoopPlan {
    /// Total frames produced by H3 (`362` for canonical 15 s).
    pub generated_frames: usize,
    /// Emitted frame indices (`0..generated_frames - 1`, i.e. `361` frames dropping the last).
    pub keep_frames: usize,
    /// Seam PSNR (dB) between the dropped closing frame (`generated_frames - 1`) and frame `0`.
    pub seam_psnr_db: f64,
}

/// Plan pinned loop closure: keeps `0..total_frames - 1` (drops the last frame) and measures
/// seam PSNR between `last_frame_rgb8` and `first_frame_rgb8`.
pub fn plan_pinned_loop(
    total_frames: usize,
    first_frame_rgb8: &[u8],
    last_frame_rgb8: &[u8],
    width: usize,
    height: usize,
) -> Result<OrbitPinnedLoopPlan> {
    if total_frames < 2 {
        return Err(MinimaxH3Error::Geometry(format!(
            "plan_pinned_loop requires total_frames >= 2 (got {total_frames})"
        )));
    }
    let seam_psnr_db = compute_seam_psnr_db(last_frame_rgb8, first_frame_rgb8, width, height)?;
    Ok(OrbitPinnedLoopPlan {
        generated_frames: total_frames,
        keep_frames: total_frames - 1,
        seam_psnr_db,
    })
}

/// Build the 5 s silent Ref2VA `[keyframe completion]` bridge prompt used in
/// [`OrbitLoopMode::Bridged`] (executed on the mounted `transformer_ref` trunk without ORB360 LoRA).
pub fn build_orbit_bridge_prompt(arc_degrees: u32) -> String {
    format!(
        "subject_definitions:\n\
         The completely stationary rigid subject and surrounding scene shown in the first frame \
         and last frame of [Shot 1].\n\n\
         summary:\n\
         [keyframe completion] A slow, smooth clockwise orbit continuing from the first frame to \
         the last frame over about {arc_degrees} degrees of arc, frozen in time.\n\n\
         retention_analysis:\n\
         First frame and last frame of [Shot 1]: fully_preserved - the rigid subject, geometry, \
         materials, colors, lighting, and surrounding scene remain unchanged between the two keyframes.\n\n\
         detailed_description:\n\
         [Shot 1] The camera continues a slow, smooth clockwise orbit around the completely \
         stationary subject, moving from the first frame's viewpoint to the last frame's viewpoint: \
         about {arc_degrees} degrees of arc over the whole shot, at constant angular speed, constant \
         radius, constant elevation and constant focal length, without pausing or reversing. The \
         subject and the whole scene stay frozen in time and perfectly rigid. No zoom, dolly, \
         camera roll, cuts, lighting changes or scene changes.\n\n\
         overall_soundscape:\n\
         N/A\n\n\
         non_diegetic_music:\n\
         N/A"
    )
}

/// Resample `bridge_frames` into `span` output slots using the exact midpoint integer formula from
/// `orbit/__init__.py::bridged`: `((i * (bridge_frames - 1) * 2 + span) / (2 * span))`.
pub fn bridged_frame_picks(span: usize, bridge_frames: usize) -> Result<Vec<usize>> {
    if span == 0 || bridge_frames == 0 {
        return Err(MinimaxH3Error::Geometry(format!(
            "bridged_frame_picks requires positive span ({span}) and bridge_frames ({bridge_frames})"
        )));
    }
    let last = bridge_frames - 1;
    Ok((0..span)
        .map(|i| (i * last * 2 + span) / (2 * span))
        .collect())
}

/// Loop closure plan for [`OrbitLoopMode::Bridged`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrbitBridgedLoopPlan {
    /// Index in the final 16 frames with peak PSNR against frame `0`.
    pub turn_frame: usize,
    /// First frame index replaced by the 5 s FL2VA bridge (`turn_frame - max(1, round(turn_frame / 12))`).
    pub bridge_start_frame: usize,
    /// Number of output frames filled by the bridge (`turn_frame - bridge_start_frame`).
    pub bridge_span_frames: usize,
    /// Estimated clockwise arc (degrees) bridged by the 5 s FL2VA shot.
    pub arc_degrees: u32,
    /// Pre-bridge tail seam PSNR (dB) at `turn_frame` against frame `0`.
    pub tail_psnr_db: f64,
    /// Exact 5 s FL2VA bridge prompt (run WITHOUT `orb360` LoRA).
    pub bridge_prompt: String,
    /// Duration of the FL2VA bridge shot in seconds (`5` s).
    pub bridge_duration_s: u32,
}

/// Plan bridged loop closure over an unpinned Ref2VA turn's RGB8 frames.
pub fn plan_bridged_loop(
    frames_rgb8: &[&[u8]],
    width: usize,
    height: usize,
) -> Result<OrbitBridgedLoopPlan> {
    let n = frames_rgb8.len();
    if n < 2 {
        return Err(MinimaxH3Error::Geometry(format!(
            "plan_bridged_loop requires at least 2 frames (got {n})"
        )));
    }
    let mut thumbs = Vec::with_capacity(n);
    for f in frames_rgb8 {
        thumbs.push(rgb8_to_grey_thumb_96x54(f, width, height)?);
    }
    let tail_start = n.saturating_sub(16).max(1);
    let mut best_turn = tail_start;
    let mut best_psnr = f64::NEG_INFINITY;
    for (idx, thumb) in thumbs.iter().enumerate().skip(tail_start) {
        let p = grey_thumb_psnr_db(&thumbs[0], thumb)?;
        if p > best_psnr {
            best_psnr = p;
            best_turn = idx;
        }
    }
    let joined = ((best_turn as f64) * ORBIT_JOIN_FRACTION)
        .round_ties_even()
        .max(1.0) as usize;
    let start = best_turn.saturating_sub(joined);
    let span = best_turn - start;
    let arc_degrees =
        ((360.0 * (span as f64)) / (best_turn as f64)).round_ties_even() as u32;
    Ok(OrbitBridgedLoopPlan {
        turn_frame: best_turn,
        bridge_start_frame: start,
        bridge_span_frames: span,
        arc_degrees,
        tail_psnr_db: best_psnr,
        bridge_prompt: build_orbit_bridge_prompt(arc_degrees),
        bridge_duration_s: ORBIT_BRIDGE_DURATION_S,
    })
}

/// Splice the unpinned turn's raw RGB8 frames (`0..plan.bridge_start_frame`) with resampled
/// 5 s FL2VA bridge frames (`bridged_frame_picks(plan.bridge_span_frames, bridge_frames)`),
/// dropping the duplicate closing endpoint frame and returning
/// `(spliced_rgb8, output_frame_count, seam_psnr_db)` matching `orbit/__init__.py:180-182`.
pub fn splice_bridged_rgb8_frames(
    turn_rgb8: &[u8],
    turn_frames: usize,
    bridge_rgb8: &[u8],
    bridge_frames: usize,
    width: usize,
    height: usize,
    plan: &OrbitBridgedLoopPlan,
) -> Result<(Vec<u8>, usize, f64)> {
    if width == 0 || height == 0 {
        return Err(MinimaxH3Error::Geometry(format!(
            "splice_bridged_rgb8_frames: image dimensions ({width}x{height}) must be positive"
        )));
    }
    let frame_bytes = width
        .checked_mul(height)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| MinimaxH3Error::Geometry("splice_bridged_rgb8_frames: frame size overflow".into()))?;
    if turn_frames < 2 || bridge_frames < 2 {
        return Err(MinimaxH3Error::Geometry(format!(
            "splice_bridged_rgb8_frames requires turn_frames ({turn_frames}) >= 2 and bridge_frames ({bridge_frames}) >= 2"
        )));
    }
    let expected_turn = turn_frames
        .checked_mul(frame_bytes)
        .ok_or_else(|| MinimaxH3Error::Geometry("splice_bridged_rgb8_frames: turn buffer overflow".into()))?;
    let expected_bridge = bridge_frames
        .checked_mul(frame_bytes)
        .ok_or_else(|| MinimaxH3Error::Geometry("splice_bridged_rgb8_frames: bridge buffer overflow".into()))?;
    if turn_rgb8.len() != expected_turn {
        return Err(MinimaxH3Error::Geometry(format!(
            "splice_bridged_rgb8_frames: turn_rgb8 len {} != expected {expected_turn}",
            turn_rgb8.len()
        )));
    }
    if bridge_rgb8.len() != expected_bridge {
        return Err(MinimaxH3Error::Geometry(format!(
            "splice_bridged_rgb8_frames: bridge_rgb8 len {} != expected {expected_bridge}",
            bridge_rgb8.len()
        )));
    }
    if plan.bridge_start_frame >= plan.turn_frame || plan.turn_frame >= turn_frames {
        return Err(MinimaxH3Error::Geometry(format!(
            "splice_bridged_rgb8_frames: invalid plan start={} turn={} for turn_frames={turn_frames}",
            plan.bridge_start_frame, plan.turn_frame
        )));
    }
    let span = plan.turn_frame - plan.bridge_start_frame;
    if span != plan.bridge_span_frames {
        return Err(MinimaxH3Error::Geometry(format!(
            "splice_bridged_rgb8_frames: plan span {} != turn - start ({span})",
            plan.bridge_span_frames
        )));
    }

    let picks = bridged_frame_picks(span, bridge_frames)?;
    let out_frames = plan.bridge_start_frame + picks.len();
    let mut out = Vec::with_capacity(out_frames * frame_bytes);
    out.extend_from_slice(&turn_rgb8[..plan.bridge_start_frame * frame_bytes]);
    for &pick in &picks {
        let lo = pick * frame_bytes;
        out.extend_from_slice(&bridge_rgb8[lo..lo + frame_bytes]);
    }
    let bridge_last = &bridge_rgb8[(bridge_frames - 1) * frame_bytes..bridge_frames * frame_bytes];
    let turn_first = &turn_rgb8[..frame_bytes];
    let seam_psnr_db = compute_seam_psnr_db(bridge_last, turn_first, width, height)?;
    Ok((out, out_frames, seam_psnr_db))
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
    /// Loop closure mode (`Pinned` default or `Bridged`).
    pub loop_mode: OrbitLoopMode,
    /// Whether the subject picture is pinned as both `first_frame` and `last_frame`.
    pub pin_first_and_last_frame: bool,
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
/// raw user prompt, subject RGB8 pixels, and chosen [`OrbitLoopMode`].
pub fn plan_orbit_turn(
    subject_mention: &str,
    prompt: &str,
    subject_rgb8: &[u8],
    width: usize,
    height: usize,
    loop_mode: OrbitLoopMode,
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
        loop_mode,
        pin_first_and_last_frame: loop_mode == OrbitLoopMode::Pinned,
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

