//! Fast zero-extra-ML non-destructive layered VFX video compositing (`xs-293` Phase 1).
//!
//! Preserves the untouched native-resolution (1080p / 4K) source video plate underneath localized
//! generative video edits (e.g. `_/minimax-h3/edit`), while eliminating global VAE darkening /
//! contrast drift and local boundary seams:
//!
//! 1. **Pass 1 — Sliding-Window Measurement Analysis (`<= 384 px` long edge, Rayon parallel):**
//!    - Computes robust median-centered per-frame affine RGB color/exposure grade `(gain, bias)`
//!      between `gen(t)` and `orig(t)` so unintentional generative darkening/contrast drift never
//!      triggers false-positive edit masks on untouched pixels.
//!    - Evaluates post-grade CIE76 Lab ΔE, edge correlation, and global-edit / relight / framing
//!      auto-bypass gates across the full clip (cleanly auto-bypassing in `Auto` mode when a scene
//!      is globally replaced, relit, restyled, or reframed).
//!    - Applies symmetric bidirectional (`±2..±4` frames) noise-cleaned max-pool + EMA temporal
//!      mask smoothing BEFORE isotropic L2 closing, exact 2D Felzenszwalb-Huttenlocher L2 EDT, and
//!      compact-support C¹ cubic smoothstep feathering (`edit_preserve.rs`).
//!    - Measures interquartile-trimmed CIE-Lab `(ΔL*, Δa*, Δb*)` in the genuinely still annular
//!      ring immediately outside the dilated edit matte and applies bidirectional `±4`-frame EMA
//!      smoothing so exposure and white balance never flicker across frames.
//! 2. **Pass 2 — Bounded-Memory Native-Resolution Streaming Composite:**
//!    - Streams native-resolution source frames and Lanczos-upscaled generated frames in adaptive
//!      bounded chunks (`<= 64 MiB` per buffer, keeping peak RAM well under 512 MiB even at 4K).
//!    - Copies untouched native pixels (`α == 0.0`, including untouched `CoverCrop` outer margins)
//!      **100% bit-exact** (`0` max diff) and composites edited pixels (`α > 0.0`) in linear light
//!      using exact D65 CIE-Lab boundary-ring color matching (extending color-matched interior edge
//!      pixels across narrow `CoverCrop` margins when an edited subject crosses the crop border).

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

use std::collections::VecDeque;
use std::ops::Range;
#[cfg(feature = "ffmpeg")]
use std::path::PathBuf;
#[cfg(feature = "ffmpeg")]
use std::sync::Arc;
use std::sync::OnceLock;
#[cfg(feature = "ffmpeg")]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(feature = "ffmpeg")]
use std::sync::mpsc::{self, SyncSender};
#[cfg(feature = "ffmpeg")]
use std::thread::{self, JoinHandle};
use std::time::Instant;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::edit_preserve::{
    OWN_COLOUR_DELTA_E, Rim, SAME_DELTA_E, SAME_STRUCTURE, apart, edge_map, euclidean_distance_transform_sq,
    fades, gaussian_blur_chw, goes_on, goes_over, in_gaps, linear_to_srgb, match_edges, mean_rgb_gray, srgb_to_linear,
    structures,
};
#[cfg(feature = "ffmpeg")]
use crate::mux::{
    Mp4FrameStreamReader, Mp4Probe, Mp4Reader, Mp4StreamWriter, Mp4StreamWriterConfig,
    VideoColorRange, comparable_path_key, mp4_writer_bytes, reject_if_symlink,
    validate_local_path_no_nul,
};
use crate::resize::{
    CropRegion, Lanczos3Plan, RoundingMode, cover_crop_region, crop_rgb_u8,
};
use crate::{MediaError, Result};

/// Default longest measurement grid side in pixels (`<= 384 px` per frame).
pub const VIDEO_COMPOSITE_MEASURE_SIDE: usize = 384;
/// Default bidirectional temporal mask smoothing half-window (`±2` frames = 5-frame window).
pub const VIDEO_COMPOSITE_TEMPORAL_MASK_RADIUS: usize = 2;
/// Default bidirectional temporal EMA half-window for global grade & annular ring color (`±4` frames).
pub const VIDEO_COMPOSITE_COLOR_EMA_RADIUS: usize = 4;
/// Default CIE76 Lab ΔE threshold above which a blurred post-grade pixel counts as edited.
pub const VIDEO_COMPOSITE_CHANGED_DELTA_E: f32 = 10.0;
/// Default CIE76 Lab ΔE threshold below which a pixel counts as genuinely still.
pub const VIDEO_COMPOSITE_STILL_DELTA_E: f32 = 6.0;
/// Default median changed-pixel fraction above which `Auto` mode bypasses as a global edit.
pub const VIDEO_COMPOSITE_GLOBAL_CHANGED_FRACTION: f64 = 0.68;
/// Default max feathered edit-matte coverage fraction before `Auto` mode bypasses (`0.85`).
pub const VIDEO_COMPOSITE_MAX_EDITED_MATTE_FRACTION: f64 = 0.85;
/// Default minimum median still-pixel fraction required for `Auto` mode compositing.
pub const VIDEO_COMPOSITE_MIN_STILL_FRACTION: f64 = 0.15;
/// Default median global Lab shift (ΔE) above which `Auto` mode bypasses as an intentional relight.
pub const VIDEO_COMPOSITE_GLOBAL_RELIGHT_DELTA_E: f64 = 18.0;
/// Default median global Lab chroma shift (`hypot(Δa*, Δb*)`) above which `Auto` mode bypasses as a relight.
pub const VIDEO_COMPOSITE_GLOBAL_RELIGHT_CHROMA: f64 = 11.0;
/// Default max mean residual Lab ΔE on the stillest 50% of pixels after global grade removal.
pub const VIDEO_COMPOSITE_MAX_STILL_HALF_RESIDUAL_DE: f64 = 10.0;
/// Default minimum normalized edge correlation before `Auto` mode bypasses as framing/camera change.
pub const VIDEO_COMPOSITE_MIN_EDGE_CORR: f64 = 0.20;
/// Default maximum relative aspect-ratio delta before framing counts as changed.
pub const VIDEO_COMPOSITE_RATIO_TOLERANCE: f64 = 0.06;
/// Default maximum linear scale (`sqrt(gen_area / src_area)`) before `Auto` mode refuses downgrading.
pub const VIDEO_COMPOSITE_MAX_UPSCALE_TO_GEN: f64 = 1.50;
/// Default L2 EDT half-feather reach as a fraction of longest measurement side (`2 * 0.015 = 3%`).
pub const VIDEO_COMPOSITE_GROW_FRACTION: f64 = 0.015;
/// Default pre-Lab Gaussian blur sigma on the measurement grid.
pub const VIDEO_COMPOSITE_BLUR_SIGMA: f32 = 1.5;
/// Default per-stream chunk buffer cap (`64 MiB`) for Pass 2 native-res streaming.
pub const VIDEO_COMPOSITE_MAX_CHUNK_BYTES: usize = 64 * 1024 * 1024;

/// Maximum relative aspect-ratio difference (`<= 3.5%`) where a 32 px-snapped video canvas
/// (such as `1344×768` for 16:9 `1920×1080` / `3840×2160` [1.59%], `1280×704` for 720p
/// `1280×720` [2.22%], or `832×480` for 480p `854×480` [2.64%]) uses full-frame
/// [`VideoSourceAlignment::Stretch`] so zero pixels are cropped or smeared at frame borders.
pub const VIDEO_COMPOSITE_NEAR_MATCH_STRETCH_TOLERANCE: f64 = 0.035;

/// Bounded incoming chunk queue capacity for [`StreamingVideoCompositor`]: deep enough to
/// absorb momentary CPU jitter on large edits without stalling GPU VAE frame decode.
#[cfg(feature = "ffmpeg")]
const STREAMING_CHANNEL_CAPACITY: usize = 6;

const PASS1_BATCH_FRAMES: usize = 32;
const MIN_RING_PIXELS: usize = 16;
const MAX_RING_LAB_CHANNEL_SHIFT: f32 = VIDEO_COMPOSITE_STILL_DELTA_E;
const MIN_COMPONENT_AREA: usize = 4;
/// Maximum sum of per-channel RGB8 absolute diffs (`<= 12` mean L1 per channel) for a source
/// plate pixel to count as temporally stationary across neighboring frames.
const SOURCE_STABLE_RGB_L1_SUM: u16 = 36;
const LINEAR_TO_SRGB_LUT_LEN: usize = 4096;

/// Select [`VideoSourceAlignment::Stretch`] when `|src_ar / gen_ar - 1.0| <= 0.035` (preventing
/// border crop/smearing on 16:9 / 9:16 32 px-snapped 4K/1440p/1080p/720p/480p canvases) and
/// [`VideoSourceAlignment::CoverCrop`] for larger aspect-ratio differences (`cr-710`, `cr-731`).
#[inline]
pub fn recommended_source_alignment(
    src_dims: (u32, u32),
    gen_dims: (u32, u32),
) -> VideoSourceAlignment {
    if src_dims.0 == 0 || src_dims.1 == 0 || gen_dims.0 == 0 || gen_dims.1 == 0 {
        return VideoSourceAlignment::CoverCrop;
    }
    let src_ar = f64::from(src_dims.0) / f64::from(src_dims.1);
    let gen_ar = f64::from(gen_dims.0) / f64::from(gen_dims.1);
    if (src_ar / gen_ar - 1.0).abs() <= VIDEO_COMPOSITE_NEAR_MATCH_STRETCH_TOLERANCE {
        VideoSourceAlignment::Stretch
    } else {
        VideoSourceAlignment::CoverCrop
    }
}

/// Coarse per-pixel-frame active-edit spacetime mask derived from final-latent `z_gen` vs `z_src`
/// (`M_dit(t, y, x)`, `cr-768`). It says where an edit begins: what touches none of its cells stays the
/// source's, and an edit goes on past them as far as the picture differs from the source (`cr-815`).
/// Untouched frames and scanlines need no Lab/Lanczos CPU work.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DitActiveSpacetimeMask {
    /// Number of pixel frames (`active.len() == num_frames * grid_h * grid_w`).
    pub num_frames: usize,
    /// Coarse latent/token grid height.
    pub grid_h: usize,
    /// Coarse latent/token grid width.
    pub grid_w: usize,
    /// Row-major `[num_frames, grid_h, grid_w]` boolean active flags (`true` = active).
    pub active: Vec<bool>,
    /// Optional decoded spatial ROI `[y0, y1, x0, x1]` in grid coordinates when the VAE only
    /// decoded a padded bounding box around `active` and left outside pixels zero-filled.
    pub decoded_roi: Option<[usize; 4]>,
}

impl DitActiveSpacetimeMask {
    /// Expand a coarse latent-frame boolean grid `[f_lat, grid_h, grid_w]` into a per-pixel-frame
    /// [`DitActiveSpacetimeMask`] using the VAE's exact latent-to-pixel frame ranges.
    pub fn from_latent_grid(
        latent_active: &[bool],
        f_lat: usize,
        grid_h: usize,
        grid_w: usize,
        latent_pixel_ranges: &[Range<usize>],
        num_pixel_frames: usize,
    ) -> Result<Self> {
        let cells_per_frame = grid_h
            .checked_mul(grid_w)
            .ok_or_else(|| MediaError::Geometry("DiT active grid spatial dims overflow".into()))?;
        let expected_latent = f_lat
            .checked_mul(cells_per_frame)
            .ok_or_else(|| MediaError::Geometry("DiT active grid latent dims overflow".into()))?;
        if cells_per_frame == 0 || f_lat == 0 || num_pixel_frames == 0 {
            return Err(MediaError::Geometry(format!(
                "DitActiveSpacetimeMask requires non-empty dims: f_lat={f_lat}, grid={grid_h}x{grid_w}, frames={num_pixel_frames}"
            )));
        }
        if latent_active.len() != expected_latent {
            return Err(MediaError::Geometry(format!(
                "latent_active len {} != f_lat*grid_h*grid_w ({expected_latent})",
                latent_active.len()
            )));
        }
        if latent_pixel_ranges.len() != f_lat {
            return Err(MediaError::Geometry(format!(
                "latent_pixel_ranges len {} != f_lat ({f_lat})",
                latent_pixel_ranges.len()
            )));
        }

        let mut active = vec![false; num_pixel_frames * cells_per_frame];
        let mut frame_covered = vec![false; num_pixel_frames];
        for (t_l, range) in latent_pixel_ranges.iter().enumerate() {
            let src = &latent_active[t_l * cells_per_frame..(t_l + 1) * cells_per_frame];
            let lo = range.start.min(num_pixel_frames);
            let hi = range.end.min(num_pixel_frames);
            for f in lo..hi {
                frame_covered[f] = true;
                let dst = &mut active[f * cells_per_frame..(f + 1) * cells_per_frame];
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d |= s;
                }
            }
        }
        // Any uncovered trailing pixel frame inherits the last latent frame conservatively.
        let last_src = &latent_active[(f_lat - 1) * cells_per_frame..];
        for (f, &covered) in frame_covered.iter().enumerate() {
            if !covered {
                active[f * cells_per_frame..(f + 1) * cells_per_frame].copy_from_slice(last_src);
            }
        }

        Ok(Self {
            num_frames: num_pixel_frames,
            grid_h,
            grid_w,
            active,
            decoded_roi: None,
        })
    }

    /// Attach an optional spatial ROI `[y0, y1, x0, x1]` (in grid coordinates) indicating the
    /// sub-rectangle of generated frames actually decoded by a spatial ROI-bbox VAE pass.
    pub fn with_decoded_roi(mut self, roi: Option<[usize; 4]>) -> Result<Self> {
        if let Some([y0, y1, x0, x1]) = roi
            && (y0 >= y1 || y1 > self.grid_h || x0 >= x1 || x1 > self.grid_w)
        {
            return Err(MediaError::Geometry(format!(
                "DitActiveSpacetimeMask decoded_roi [{y0}..{y1}, {x0}..{x1}] out of bounds for {}x{}",
                self.grid_h, self.grid_w
            )));
        }
        self.decoded_roi = roi;
        Ok(self)
    }

    /// Returns `true` if `frame_idx` contains at least one active cell in `M_dit`.
    #[inline]
    pub fn frame_has_any_active(&self, frame_idx: usize) -> bool {
        if self.num_frames == 0 {
            return false;
        }
        let f = frame_idx.min(self.num_frames - 1);
        let cells = self.grid_h * self.grid_w;
        self.active[f * cells..(f + 1) * cells].iter().any(|&v| v)
    }

    fn expand_frame_to_measurement(&self, frame_idx: usize, mw: usize, mh: usize) -> Vec<bool> {
        let f = frame_idx.min(self.num_frames.saturating_sub(1));
        let cells = self.grid_h * self.grid_w;
        let src = &self.active[f * cells..(f + 1) * cells];
        let mut out = vec![false; mw * mh];
        for my in 0..mh {
            let gy = ((my * self.grid_h) / mh).min(self.grid_h - 1);
            let src_row = gy * self.grid_w;
            let dst_row = my * mw;
            for mx in 0..mw {
                let gx = ((mx * self.grid_w) / mw).min(self.grid_w - 1);
                out[dst_row + mx] = src[src_row + gx];
            }
        }
        out
    }

    /// Map `decoded_roi` onto the measurement grid `(mw, mh)`, rounding strictly inward and
    /// insetting interior crop edges by 2 px to guard against H.264 4:2:0 / area-downscale
    /// bleed at ROI borders. Never falls back to [`MeasurementDecodedRoi::FullFrame`] for a
    /// cropped ROI even when the inset rectangle collapses to empty.
    fn safe_decoded_roi_in_measurement(&self, mw: usize, mh: usize) -> MeasurementDecodedRoi {
        let Some([ry0, ry1, rx0, rx1]) = self.decoded_roi else {
            return MeasurementDecodedRoi::FullFrame;
        };
        if ry0 == 0 && ry1 == self.grid_h && rx0 == 0 && rx1 == self.grid_w {
            return MeasurementDecodedRoi::FullFrame;
        }
        // Round strictly inward (`div_ceil` on min, floor on max) so measurement never touches
        // undecoded zero-fill pixels on non-divisible ratios.
        let mut my0 = (ry0 * mh).div_ceil(self.grid_h).min(mh);
        let mut my1 = ((ry1 * mh) / self.grid_h).min(mh);
        let mut mx0 = (rx0 * mw).div_ceil(self.grid_w).min(mw);
        let mut mx1 = ((rx1 * mw) / self.grid_w).min(mw);
        if my1 < my0 {
            my1 = my0;
        }
        if mx1 < mx0 {
            mx1 = mx0;
        }
        const EDGE_GUARD: usize = 2;
        if ry0 > 0 {
            my0 = (my0 + EDGE_GUARD).min(my1);
        }
        if ry1 < self.grid_h {
            my1 = my1.saturating_sub(EDGE_GUARD).max(my0);
        }
        if rx0 > 0 {
            mx0 = (mx0 + EDGE_GUARD).min(mx1);
        }
        if rx1 < self.grid_w {
            mx1 = mx1.saturating_sub(EDGE_GUARD).max(mx0);
        }
        MeasurementDecodedRoi::Cropped([my0, my1, mx0, mx1])
    }
}

/// Decoded spatial coverage mapped onto the `(mw, mh)` measurement grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MeasurementDecodedRoi {
    /// Full frame was decoded (no zero-filled border outside any ROI).
    FullFrame,
    /// Only `[y0..y1, x0..x1]` is safely inside the decoded ROI; outside pixels may be zero-filled
    /// and must never enter blur/Lab/grade/edge measurements. Empty (`y0 == y1 || x0 == x1`) means
    /// no safe interior measurement pixels exist (never misinterpreted as `FullFrame`).
    Cropped([usize; 4]),
}

impl MeasurementDecodedRoi {
    /// How far a place lies from what wasn't decoded.
    fn to_border(self, x: usize, y: usize, mw: usize, mh: usize) -> f32 {
        let Self::Cropped([y0, y1, x0, x1]) = self else { return f32::INFINITY };
        let [x, y] = [x, y].map(|v| v as f32);
        let sides = [(x0 > 0, x + 1.0 - x0 as f32), (x1 < mw, x1 as f32 - x), (y0 > 0, y + 1.0 - y0 as f32), (y1 < mh, y1 as f32 - y)];
        sides.iter().filter(|side| side.0).fold(f32::INFINITY, |least, side| least.min(side.1.max(0.0)))
    }

    #[inline]
    fn contains(self, x: usize, y: usize) -> bool {
        match self {
            Self::FullFrame => true,
            Self::Cropped([y0, y1, x0, x1]) => y >= y0 && y < y1 && x >= x0 && x < x1,
        }
    }

    #[inline]
    fn bounds(self, mw: usize, mh: usize) -> [usize; 4] {
        match self {
            Self::FullFrame => [0, mh, 0, mw],
            Self::Cropped(r) => r,
        }
    }
}

/// How the generated video's canvas maps back onto the native-resolution source plate.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VideoSourceAlignment {
    /// Matches `FrameFit::Cover` (`cover_crop_region`): uniform scale + centered overlap inside
    /// the native source frame. Untouched outer margins (`α == 0.0` at the interior edge) copy
    /// native source 100% bit-exact, while edited regions crossing the crop border extend the
    /// color-matched generated edge so old subject pixels never bleed out behind the edit.
    #[default]
    CoverCrop,
    /// Full-frame stretch mapping `gen` onto the entire native source frame.
    Stretch,
}

/// Configuration for Phase 1 non-destructive layered VFX video compositing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VideoCompositeConfig {
    /// Longest measurement grid side in pixels (clamped `>= 32`).
    pub measure_side: usize,
    /// When `true` (`Auto` mode), bypass cleanly on global edits, relights, style transfers, or
    /// camera/framing changes. When `false` (`On` mode), force compositing.
    pub auto_bypass: bool,
    /// Spatial mapping between native source frames and generated frames.
    pub source_alignment: VideoSourceAlignment,
    /// Half-window (`±R` frames) for symmetric temporal mask smoothing before L2 EDT feathering.
    pub temporal_mask_radius: usize,
    /// Half-window (`±R` frames) for symmetric EMA smoothing of global grade and annular ring Lab.
    pub color_ema_radius: usize,
    /// CIE76 Lab ΔE threshold above which a blurred post-grade pixel counts as edited.
    pub changed_delta_e: f32,
    /// CIE76 Lab ΔE threshold below which a pixel counts as genuinely still.
    pub still_delta_e: f32,
    /// Median changed-pixel fraction above which `Auto` mode bypasses.
    pub global_changed_fraction: f64,
    /// Mean feathered edit-matte coverage fraction above which `Auto` mode bypasses.
    pub max_edited_matte_fraction: f64,
    /// Minimum median still-pixel fraction required in `Auto` mode.
    pub min_still_fraction: f64,
    /// Median global Lab shift (ΔE) above which `Auto` mode bypasses as a relight.
    pub global_relight_delta_e: f64,
    /// Median global Lab chroma shift above which `Auto` mode bypasses as a relight.
    pub global_relight_chroma: f64,
    /// Max mean residual ΔE on the stillest 50% of pixels after global affine grade removal.
    pub max_still_half_residual_de: f64,
    /// Minimum normalized edge correlation in `Auto` mode when still regions carry edge energy.
    pub min_edge_corr: f64,
    /// Maximum relative aspect-ratio mismatch before `Auto` mode bypasses.
    pub ratio_tolerance: f64,
    /// Maximum `sqrt(gen_area / src_area)` upscale factor before `Auto` mode bypasses.
    pub max_upscale_to_gen: f64,
    /// L2 EDT half-feather scale as a fraction of longest measurement side (`total_reach = 2 * grow`).
    pub grow_fraction: f64,
    /// Gaussian blur sigma applied on the measurement grid before Lab ΔE calculation.
    pub blur_sigma: f32,
    /// Bounded per-stream working chunk size in bytes for Pass 2 (default `64 MiB`).
    pub max_chunk_bytes: usize,
}

impl Default for VideoCompositeConfig {
    fn default() -> Self {
        Self::auto()
    }
}

impl VideoCompositeConfig {
    /// Automatic localized compositing with global-edit, relight, and framing auto-bypass.
    pub const fn auto() -> Self {
        Self {
            measure_side: VIDEO_COMPOSITE_MEASURE_SIDE,
            auto_bypass: true,
            source_alignment: VideoSourceAlignment::CoverCrop,
            temporal_mask_radius: VIDEO_COMPOSITE_TEMPORAL_MASK_RADIUS,
            color_ema_radius: VIDEO_COMPOSITE_COLOR_EMA_RADIUS,
            changed_delta_e: VIDEO_COMPOSITE_CHANGED_DELTA_E,
            still_delta_e: VIDEO_COMPOSITE_STILL_DELTA_E,
            global_changed_fraction: VIDEO_COMPOSITE_GLOBAL_CHANGED_FRACTION,
            max_edited_matte_fraction: VIDEO_COMPOSITE_MAX_EDITED_MATTE_FRACTION,
            min_still_fraction: VIDEO_COMPOSITE_MIN_STILL_FRACTION,
            global_relight_delta_e: VIDEO_COMPOSITE_GLOBAL_RELIGHT_DELTA_E,
            global_relight_chroma: VIDEO_COMPOSITE_GLOBAL_RELIGHT_CHROMA,
            max_still_half_residual_de: VIDEO_COMPOSITE_MAX_STILL_HALF_RESIDUAL_DE,
            min_edge_corr: VIDEO_COMPOSITE_MIN_EDGE_CORR,
            ratio_tolerance: VIDEO_COMPOSITE_RATIO_TOLERANCE,
            max_upscale_to_gen: VIDEO_COMPOSITE_MAX_UPSCALE_TO_GEN,
            grow_fraction: VIDEO_COMPOSITE_GROW_FRACTION,
            blur_sigma: VIDEO_COMPOSITE_BLUR_SIGMA,
            max_chunk_bytes: VIDEO_COMPOSITE_MAX_CHUNK_BYTES,
        }
    }

    /// Forced compositing (`On` mode) bypassing global-edit / relight / framing auto-bypass gates.
    pub const fn forced() -> Self {
        Self {
            auto_bypass: false,
            ..Self::auto()
        }
    }
}

/// Summary report returned by all Phase 1 video composite entrypoints.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct VideoCompositeReport {
    /// `true` when compositing was bypassed (generated video left 100% untouched).
    pub bypassed: bool,
    /// Why, as the end of a sentence for a person: "the edit isn't laid over the source video, as …".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bypass_reason: Option<String>,
    /// Number of video frames analyzed (and composited when `!bypassed`).
    pub frames_processed: usize,
    /// Native source video dimensions `(width, height)`.
    pub input_src_dims: (u32, u32),
    /// Generated video dimensions `(width, height)`.
    pub input_gen_dims: (u32, u32),
    /// Delivered output dimensions `(width, height)` (`input_gen_dims` if bypassed, native if composited).
    pub output_dims: (u32, u32),
    /// Measurement grid dimensions `(mw, mh)` used in Pass 1.
    pub measure_dims: (usize, usize),
    /// Active overlap rectangle inside `input_src_dims` corresponding to `input_gen_dims`.
    pub active_region: CropRegion,
    /// Mean composited edit-matte coverage fraction across all frames (`0.0` when bypassed).
    pub mean_edited_fraction: f64,
    /// Clip-wide median per-frame post-grade changed-pixel fraction.
    pub median_changed_fraction: f64,
    /// Clip-wide median per-frame post-grade still-pixel fraction.
    pub median_still_fraction: f64,
    /// Clip-wide median global Lab shift (ΔE) before grade restoration.
    pub median_global_lab_shift: f64,
    /// Clip-wide median global Lab chroma shift (`hypot(Δa*, Δb*)`) before grade restoration.
    pub median_global_chroma_shift: f64,
    /// Clip-wide median mean residual Lab ΔE on the stillest 50% of pixels.
    pub median_still_half_residual_de: f64,
    /// Clip-wide median normalized edge correlation between source and generated frames.
    pub median_edge_corr: f64,
    /// Mean smoothed annular CIE-Lab boundary-ring color correction `[ΔL*, Δa*, Δb*]`.
    pub mean_ring_lab_shift: [f32; 3],
    /// Maximum single-stream frame chunk size in bytes used during Pass 2 (`0` when bypassed).
    pub peak_frame_chunk_bytes: usize,
    /// Total wall-clock compositing runtime in milliseconds.
    pub elapsed_ms: u64,
}

/// Adaptive bounded chunk size (in frames) for Pass 2 native-resolution streaming.
///
/// Guarantees a single stream's chunk buffer stays `<= max_chunk_bytes` (default `64 MiB`)
/// whenever a single frame fits within the cap, and clamps to `1..=16` frames.
#[inline]
pub fn choose_composite_chunk_frames(native_frame_bytes: usize, max_chunk_bytes: usize) -> usize {
    if native_frame_bytes == 0 {
        return 1;
    }
    let budget = max_chunk_bytes.max(native_frame_bytes);
    (budget / native_frame_bytes).clamp(1, 16)
}

// ============================================================================
// Fast Exact D65 CIE-Lab & Linear-Light LUT Helpers
// ============================================================================

fn srgb_u8_to_linear_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| std::array::from_fn(|v| srgb_to_linear(v as f32 / 255.0)))
}

fn linear_to_srgb_lut() -> &'static [f32; LINEAR_TO_SRGB_LUT_LEN + 1] {
    static LUT: OnceLock<[f32; LINEAR_TO_SRGB_LUT_LEN + 1]> = OnceLock::new();
    LUT.get_or_init(|| {
        std::array::from_fn(|i| linear_to_srgb(i as f32 / LINEAR_TO_SRGB_LUT_LEN as f32))
    })
}

#[inline]
fn fast_linear_to_srgb(c: f32) -> f32 {
    if c <= 0.0 {
        return 0.0;
    }
    if c >= 1.0 {
        return 1.0;
    }
    if c <= 0.003_130_8 {
        return 12.92 * c;
    }
    let lut = linear_to_srgb_lut();
    let scaled = c * (LINEAR_TO_SRGB_LUT_LEN as f32);
    let idx = (scaled as usize).min(LINEAR_TO_SRGB_LUT_LEN - 1);
    let frac = scaled - (idx as f32);
    (lut[idx] + (lut[idx + 1] - lut[idx]) * frac).clamp(0.0, 1.0)
}

#[inline]
fn linear_to_srgb_u8(c: f32) -> u8 {
    (fast_linear_to_srgb(c) * 255.0 + 0.5) as u8
}

#[inline]
fn linear_rgb_to_lab(lin: [f32; 3]) -> [f32; 3] {
    const DELTA: f32 = 6.0 / 29.0;
    const DELTA3: f32 = DELTA * DELTA * DELTA;
    const INV_3DELTA2: f32 = 1.0 / (3.0 * DELTA * DELTA);
    let [r, g, b] = lin;
    let x = (0.412_456_4 * r + 0.357_576_1 * g + 0.180_437_5 * b) / 0.95047;
    let y = 0.212_672_9 * r + 0.715_152_2 * g + 0.072_175_0 * b;
    let z = (0.019_333_9 * r + 0.119_192 * g + 0.950_304_1 * b) / 1.08883;
    let f = |t: f32| -> f32 {
        if t > DELTA3 {
            t.max(1e-12).cbrt()
        } else {
            INV_3DELTA2 * t + 4.0 / 29.0
        }
    };
    let fx = f(x);
    let fy = f(y);
    let fz = f(z);
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

#[inline]
fn lab_to_linear_rgb(lab: [f32; 3]) -> [f32; 3] {
    const DELTA: f32 = 6.0 / 29.0;
    const THREE_DELTA2: f32 = 3.0 * DELTA * DELTA;
    let f_inv = |t: f32| -> f32 {
        if t > DELTA {
            t * t * t
        } else {
            THREE_DELTA2 * (t - 4.0 / 29.0)
        }
    };
    let fy = (lab[0] + 16.0) / 116.0;
    let fx = fy + lab[1] / 500.0;
    let fz = fy - lab[2] / 200.0;

    let x = f_inv(fx) * 0.95047;
    let y = f_inv(fy);
    let z = f_inv(fz) * 1.08883;

    #[allow(clippy::excessive_precision)]
    let rl = 3.240_454_2 * x - 1.537_138_5 * y - 0.498_531_4 * z;
    #[allow(clippy::excessive_precision)]
    let gl = -0.969_266_0 * x + 1.876_010_8 * y + 0.041_556_0 * z;
    #[allow(clippy::excessive_precision)]
    let bl = 0.055_643_4 * x - 0.204_025_9 * y + 1.057_225_2 * z;

    [rl.clamp(0.0, 1.0), gl.clamp(0.0, 1.0), bl.clamp(0.0, 1.0)]
}

#[inline]
fn rgb_to_lab_chw_serial(rgb: &[f32], h: usize, w: usize) -> Vec<f32> {
    let hw = h * w;
    let mut lab = vec![0.0_f32; 3 * hw];
    for i in 0..hw {
        let lin = [
            srgb_to_linear(rgb[i]),
            srgb_to_linear(rgb[hw + i]),
            srgb_to_linear(rgb[2 * hw + i]),
        ];
        let p = linear_rgb_to_lab(lin);
        lab[i] = p[0];
        lab[hw + i] = p[1];
        lab[2 * hw + i] = p[2];
    }
    lab
}

// ============================================================================
// Geometry, Stats & Morphological Helpers
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct CompositeGeometry {
    src_w: usize,
    src_h: usize,
    gen_w: usize,
    gen_h: usize,
    region: CropRegion,
    mw: usize,
    mh: usize,
}

fn resolve_geometry(
    src_dims: (u32, u32),
    gen_dims: (u32, u32),
    cfg: &VideoCompositeConfig,
) -> Result<CompositeGeometry> {
    let (src_w, src_h) = (src_dims.0 as usize, src_dims.1 as usize);
    let (gen_w, gen_h) = (gen_dims.0 as usize, gen_dims.1 as usize);
    if src_w == 0 || src_h == 0 || gen_w == 0 || gen_h == 0 {
        return Err(MediaError::Geometry(format!(
            "video composite requires positive dimensions: src={}x{}, gen={}x{}",
            src_dims.0, src_dims.1, gen_dims.0, gen_dims.1
        )));
    }
    let region = match cfg.source_alignment {
        VideoSourceAlignment::CoverCrop => cover_crop_region(src_w, src_h, gen_w, gen_h)?,
        VideoSourceAlignment::Stretch => CropRegion {
            x: 0,
            y: 0,
            width: src_w,
            height: src_h,
        },
    };
    let measure_cap = cfg.measure_side.max(32);
    let long = region.width.max(region.height);
    let (mw, mh) = if long <= measure_cap {
        (region.width.max(8), region.height.max(8))
    } else {
        let s = (measure_cap as f64) / (long as f64);
        (
            ((region.width as f64 * s).round() as usize).max(8),
            ((region.height as f64 * s).round() as usize).max(8),
        )
    };
    Ok(CompositeGeometry {
        src_w,
        src_h,
        gen_w,
        gen_h,
        region,
        mw,
        mh,
    })
}

fn check_pre_guards(geom: &CompositeGeometry, cfg: &VideoCompositeConfig) -> Option<String> {
    if !cfg.auto_bypass {
        return None;
    }
    let src_ar = geom.src_w as f64 / geom.src_h as f64;
    let gen_ar = geom.gen_w as f64 / geom.gen_h as f64;
    if (src_ar / gen_ar - 1.0).abs() > cfg.ratio_tolerance {
        return Some("the two have different shapes".into());
    }
    let gen_to_src_scale = ((geom.gen_w as f64 * geom.gen_h as f64)
        / (geom.src_w as f64 * geom.src_h as f64))
        .sqrt();
    if gen_to_src_scale > cfg.max_upscale_to_gen {
        return Some("the source is much smaller than the edit".into());
    }
    None
}

#[derive(Debug, Clone, Copy)]
struct FrameGrade {
    gain: [f32; 3],
    bias: [f32; 3],
}

impl FrameGrade {
    const IDENTITY: Self = Self {
        gain: [1.0, 1.0, 1.0],
        bias: [0.0, 0.0, 0.0],
    };

    #[inline]
    fn is_near_identity(&self) -> bool {
        (0..3).all(|c| (self.gain[c] - 1.0).abs() < 1e-4 && self.bias[c].abs() < 1e-4)
    }

    #[inline]
    fn build_linear_luts(&self) -> [[f32; 256]; 3] {
        std::array::from_fn(|c| {
            let g = self.gain[c];
            let b = self.bias[c];
            std::array::from_fn(|v| {
                let s = ((v as f32 / 255.0) * g + b).clamp(0.0, 1.0);
                srgb_to_linear(s)
            })
        })
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct FrameStats {
    changed_fraction: f64,
    still_fraction: f64,
    still_half_mean_de: f64,
    global_lab_shift_de: f64,
    global_chroma_shift: f64,
    edge_corr: f64,
    src_edge_energy: f64,
    still_edge_corr: f64,
    still_edge_energy: f64,
    skipped_by_dit: bool,
}

struct PerFrameRaw {
    orig_rgb: Vec<u8>,
    gen_rgb: Vec<u8>,
    raw_grade: FrameGrade,
    raw_soft: Vec<f32>,
    cleaned_core: Vec<bool>,
    de_corr: Vec<f32>,
    /// Where an edit goes on without a break as far as the picture differs from the source, also past the latent mask's cells ([`goes_on_from`]).
    reach: Vec<bool>,
    /// `[3, h, w]` each (Lab): the source, and the generated picture without the grade's part of its drift.
    labs: [Vec<f32>; 2],
    dit_active: Option<Vec<bool>>,
    safe_roi: MeasurementDecodedRoi,
    stats: FrameStats,
}

/// What a frame needs to take the drift out of its generated picture, for each place: how much of it goes into the source's light, whatever its pixels are; how
/// much if the pixel says so; and the generated picture's colour around it (Lab, by [`packed`]), of what goes there.
type DriftMap = Vec<[u8; 5]>;

fn packed(lab: [f32; 3]) -> [u8; 3] {
    [lab[0] * 2.55, lab[1] + 128.0, lab[2] + 128.0].map(|v| (v + 0.5) as u8)
}

/// The part of a frame's small picture in which the edit lies, and a little around it. Nothing else is composited.
#[derive(Clone, Copy)]
struct Around { x: usize, y: usize, w: usize, h: usize, of: usize }

impl Around {
    fn edit(alpha: &[u8], w: usize, h: usize) -> Option<Self> {
        /// Enough for the blurs, and for some of the ground that's kept on each side.
        const BESIDE: usize = 12;
        let (x0, x1, y0, y1) = active_alpha_bounds(alpha, w, h)?;
        let ([x0, y0], [x1, y1]) = ([x0, y0].map(|v| v.saturating_sub(BESIDE)), [(x1 + BESIDE + 1).min(w), (y1 + BESIDE + 1).min(h)]);
        Some(Self { x: x0, y: y0, w: x1 - x0, h: y1 - y0, of: w })
    }

    /// Where in the whole small picture place `i` of this part lies.
    fn whole(self, i: usize) -> usize {
        (self.y + i / self.w) * self.of + self.x + i % self.w
    }

    /// This part of `[3, h, w]`.
    fn cut(self, planes: &[f32]) -> Vec<f32> {
        let hw = planes.len() / 3;
        (0..3).flat_map(|c| (self.y..self.y + self.h).flat_map(move |y| &planes[c * hw + y * self.of + self.x..][..self.w])).copied().collect()
    }
}

/// How much of each place goes into the source's light, as for pictures ([`Rim`]): the drift goes out beside the edit, of the ground that goes on from there, and
/// of gaps in a new thing. What was painted anew keeps the colour that was asked for.
fn drift_goes(frame: &PerFrameRaw, alpha: &[u8], reach: f32, w: usize, h: usize) -> Vec<f32> {
    let mut goes = vec![1.0; w * h];
    let Some(part) = Around::edit(alpha, w, h) else { return goes };
    let [source, moved] = [0, 1].map(|k| part.cut(&frame.labs[k]));
    let hw = part.w * part.h;
    let colour = |of: &[f32], i: usize| [0, 1, 2].map(|c| of[c * hw + i]);
    let off: Vec<f32> = (0..hw).map(|i| frame.de_corr[part.whole(i)]).collect();
    // Beyond what was decoded there's nothing of the model's to go on from.
    let within: Vec<bool> = (0..hw).map(|i| frame.safe_roi.contains(part.whole(i) % w, part.whole(i) / w)).collect();
    let within = |i: usize| within[i];
    let new: Vec<bool> = (0..hw).map(|i| alpha[part.whole(i)] == 255).collect();
    let still = |i: usize| !new[i] && off[i] < VIDEO_COMPOSITE_STILL_DELTA_E && within(i);
    let painted = |i: usize| new[i] && within(i);
    let linear = srgb_u8_to_linear_lut();
    let brightness = |rgb: &[u8]| -> Vec<f64> { (0..hw).map(|i| { let at = part.whole(i) * 3; f64::from(linear_rgb_to_lab([0, 1, 2].map(|c| linear[usize::from(rgb[at + c])]))[0]) }).collect() };
    let structure = structures(&brightness(&frame.orig_rgb), &brightness(&frame.gen_rgb), part.h, part.w);
    let its = |i: usize| painted(i) && off[i] < VIDEO_COMPOSITE_STILL_DELTA_E;
    let gaps = in_gaps(&source, &moved, its, |i| structure[i].is_some_and(|alike| alike > SAME_STRUCTURE), still, painted, part.h, part.w, h.max(w));
    let ground = goes_on(|i| colour(&moved, i), |i| colour(&source, i), still, within, part.h, part.w);
    let over = goes_over(|i| colour(&moved, i), |i| off[i] <= VIDEO_COMPOSITE_CHANGED_DELTA_E, |i| if still(i) { 1.0 } else { gaps[i] }, within, [0.25 * reach, 3.0 * reach], part.h, part.w);
    for (i, (ground, over)) in ground.iter().zip(&over).enumerate() { goes[part.whole(i)] = ground.0.max(*over); }
    goes
}

/// `goes` follows the frame before slowly wherever the picture stays as it was, or has moved by a place, so that a gap that's just too small in one frame doesn't
/// blink.
fn steady(goes: &mut [f32], alpha: &[u8], frame: &PerFrameRaw, before: &[f32], frame_before: &PerFrameRaw, w: usize, h: usize) {
    /// So much of the frame before stays: half of a change is through after three frames.
    const STAYS: f32 = 0.8;
    let hw = w * h;
    let Some(part) = Around::edit(alpha, w, h) else { return };
    if frame.labs[1].len() != 3 * hw || frame_before.labs[1].len() != 3 * hw || before.len() != hw || cut_between(frame_before, frame) { return; }
    let colour = |of: &PerFrameRaw, i: usize| [0, 1, 2].map(|c| of.labs[1][c * hw + i]);
    goes[part.y * w..(part.y + part.h) * w].par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let y = part.y + y;
        for x in part.x..part.x + part.w {
            let is = colour(frame, y * w + x);
            let mut best = (apart(is, colour(frame_before, y * w + x)), before[y * w + x]);
            if best.0 > SAME_DELTA_E {
                for k in (y.saturating_sub(1)..(y + 2).min(h)).flat_map(|y| (x.saturating_sub(1)..(x + 2).min(w)).map(move |x| y * w + x)) {
                    let off = apart(is, colour(frame_before, k));
                    if off < best.0 { best = (off, before[k]); }
                }
            }
            row[x] += (best.1 - row[x]) * STAYS * fades(best.0, SAME_DELTA_E, VIDEO_COMPOSITE_CHANGED_DELTA_E);
        }
    });
}

/// Where neither the source nor the generated picture has changed since the frame before, the edit doesn't come or go at once either: a light whose strength lies just
/// at the limit would blink (`cr-815`).
fn settle(alpha: &mut [u8], frame: &PerFrameRaw, before: &[u8], frame_before: &PerFrameRaw) {
    /// So much of the way at most in one frame.
    const STEP: f32 = 255.0 / 8.0;
    let hw = alpha.len();
    if frame.labs[1].len() != 3 * hw || frame_before.labs[1].len() != 3 * hw || before.len() != hw || cut_between(frame_before, frame) { return; }
    alpha.par_iter_mut().zip(before).enumerate().filter(|(_, (alpha, before))| f32::from(alpha.abs_diff(**before)) > STEP).for_each(|(i, (alpha, &before))| {
        let moved = [0, 1].map(|k| apart([0, 1, 2].map(|c| frame.labs[k][c * hw + i]), [0, 1, 2].map(|c| frame_before.labs[k][c * hw + i])));
        let step = STEP + (255.0 - STEP) * (1.0 - fades(moved[0].max(moved[1]), SAME_DELTA_E, VIDEO_COMPOSITE_CHANGED_DELTA_E));
        *alpha = (f32::from(before) + (f32::from(*alpha) - f32::from(before)).clamp(-step, step)).round() as u8;
    });
}

/// Whether another shot begins with `frame`: most of the source has another colour at once.
fn cut_between(before: &PerFrameRaw, frame: &PerFrameRaw) -> bool {
    let hw = frame.labs[0].len() / 3;
    let colour = |of: &PerFrameRaw, i: usize| [0, 1, 2].map(|c| of.labs[0][c * hw + i]);
    let other = (0..hw).step_by(7).filter(|&i| apart(colour(before, i), colour(frame, i)) > VIDEO_COMPOSITE_CHANGED_DELTA_E).count();
    2 * other > hw.div_ceil(7)
}

fn drift_map(frame: &PerFrameRaw, alpha: &[u8], goes: &[f32], w: usize, h: usize) -> Result<DriftMap> {
    let mut map = vec![[0; 5]; w * h];
    let Some(part) = Around::edit(alpha, w, h) else { return Ok(map) };
    let hw = part.w * part.h;
    let goes: Vec<f32> = (0..hw).map(|i| goes[part.whole(i)]).collect();
    let rim = Rim::of(&goes, &part.cut(&frame.labs[1]), part.h, part.w, h.max(w))?;
    for i in 0..hw {
        let [l, a, b] = packed([0, 1, 2].map(|c| rim.beside[c * hw + i]));
        map[part.whole(i)] = [(rim.whole[i] * 255.0 + 0.5) as u8, (rim.asked[i] * 255.0 + 0.5) as u8, l, a, b];
    }
    Ok(map)
}

#[inline]
fn smoothstep01(x: f32) -> f32 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn percentile_f32(vals: &[f32], q: f64) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut tmp = vals.to_vec();
    let idx = (((tmp.len() - 1) as f64) * q.clamp(0.0, 1.0)).round() as usize;
    let (_, nth, _) = tmp.select_nth_unstable_by(idx, f32::total_cmp);
    *nth
}

fn median_f64(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut tmp = vals.to_vec();
    let mid = tmp.len() / 2;
    let (_, nth, _) = tmp.select_nth_unstable_by(mid, f64::total_cmp);
    *nth
}

fn interquartile_mean_f32(vals: &mut [f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_unstable_by(f32::total_cmp);
    let n = vals.len();
    let lo = n / 4;
    let hi = (n - lo).max(lo + 1).min(n);
    let sum: f64 = vals[lo..hi].iter().map(|&v| f64::from(v)).sum();
    (sum / (hi - lo) as f64) as f32
}

/// Prune isolated 8-connected binary specks with pixel area `< min_area` (`area <= 3` by default),
/// preserving thin 1–2 px high-aspect-ratio structures (hair wisps, blades, sparks, VFX strands)
/// that 3×3 morphological opening would erase (`cr-710`).
fn prune_small_components(src: &[bool], w: usize, h: usize, min_area: usize) -> Vec<bool> {
    let hw = w * h;
    if min_area <= 1 {
        return src.to_vec();
    }
    let mut out = vec![false; hw];
    let mut visited = vec![false; hw];
    let mut stack: Vec<usize> = Vec::with_capacity(64);
    let mut component: Vec<usize> = Vec::with_capacity(64);

    for start in 0..hw {
        if !src[start] || visited[start] {
            continue;
        }
        visited[start] = true;
        stack.clear();
        component.clear();
        stack.push(start);
        while let Some(idx) = stack.pop() {
            component.push(idx);
            let y = idx / w;
            let x = idx % w;
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            for yy in y0..=y1 {
                let row = yy * w;
                for xx in x0..=x1 {
                    let nb = row + xx;
                    if src[nb] && !visited[nb] {
                        visited[nb] = true;
                        stack.push(nb);
                    }
                }
            }
        }
        if component.len() >= min_area {
            for &idx in &component {
                out[idx] = true;
            }
        }
    }
    out
}

/// What one gets to from `edit` without leaving where the picture differs from the source by more than `still` (`cr-815`).
fn goes_on_from(edit: impl Fn(usize) -> bool, delta_e: &[f32], still: f32, roi: MeasurementDecodedRoi, w: usize, h: usize) -> Vec<bool> {
    let mut reach = vec![false; w * h];
    let mut next: Vec<usize> = (0..w * h).filter(|&i| edit(i)).collect();
    next.iter().for_each(|&i| reach[i] = true);
    while let Some(i) = next.pop() {
        let (x, y) = (i % w, i / w);
        for yy in y.saturating_sub(1)..=(y + 1).min(h - 1) {
            for xx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                let n = yy * w + xx;
                if !reach[n] && delta_e[n] > still && roi.contains(xx, yy) {
                    reach[n] = true;
                    next.push(n);
                }
            }
        }
    }
    reach
}

#[inline]
fn source_pixel_is_stable(orig_a: &[u8], orig_b: &[u8], px_idx: usize) -> bool {
    let p = px_idx * 3;
    let sum = u16::from(orig_a[p].abs_diff(orig_b[p]))
        + u16::from(orig_a[p + 1].abs_diff(orig_b[p + 1]))
        + u16::from(orig_a[p + 2].abs_diff(orig_b[p + 2]));
    sum <= SOURCE_STABLE_RGB_L1_SUM
}

#[allow(clippy::too_many_arguments)]
fn masked_edge_corr_and_energy(
    a: &[f32],
    b: &[f32],
    de_corr: Option<&[f32]>,
    threshold: f32,
    exclude_mask: Option<&[bool]>,
    h: usize,
    w: usize,
    roi: MeasurementDecodedRoi,
) -> (f64, f64) {
    let raw_m = ((0.04 * (h.max(w) as f64)).round() as usize).max(1);
    let m = raw_m.min((h.min(w).saturating_sub(1)) / 2);
    let (y_lo, y_hi, x_lo, x_hi) = match roi {
        MeasurementDecodedRoi::Cropped([ry0, ry1, rx0, rx1]) => (
            (ry0 + 1).min(ry1),
            ry1.saturating_sub(1).max(ry0),
            (rx0 + 1).min(rx1),
            rx1.saturating_sub(1).max(rx0),
        ),
        MeasurementDecodedRoi::FullFrame => (m, h - m, m, w - m),
    };
    let include = |i: usize| {
        de_corr.is_none_or(|d| d[i] < threshold) && exclude_mask.is_none_or(|mask| !mask[i])
    };
    let mut count = 0usize;
    let mut sum_a = 0.0_f64;
    let mut sum_b = 0.0_f64;
    for y in y_lo..y_hi {
        let row = y * w;
        for x in x_lo..x_hi {
            let i = row + x;
            if include(i) {
                sum_a += f64::from(a[i]);
                sum_b += f64::from(b[i]);
                count += 1;
            }
        }
    }
    if count < 16 {
        return (0.0, 0.0);
    }
    let mean_a = sum_a / count as f64;
    let mean_b = sum_b / count as f64;
    let mut dot = 0.0_f64;
    let mut na2 = 0.0_f64;
    let mut nb2 = 0.0_f64;
    for y in y_lo..y_hi {
        let row = y * w;
        for x in x_lo..x_hi {
            let i = row + x;
            if include(i) {
                let da = f64::from(a[i]) - mean_a;
                let db = f64::from(b[i]) - mean_b;
                dot += da * db;
                na2 += da * da;
                nb2 += db * db;
            }
        }
    }
    let denom = (na2.sqrt() * nb2.sqrt()).max(1e-9);
    (dot / denom, mean_a)
}

fn fit_robust_rgb_grade(
    orig_chw: &[f32],
    gen_chw: &[f32],
    inliers: &[usize],
    hw: usize,
    sample_total: usize,
) -> FrameGrade {
    let min_inliers = (sample_total / 20).max(8);
    if inliers.len() < min_inliers {
        return FrameGrade::IDENTITY;
    }
    let n = inliers.len() as f64;
    let mut gain = [1.0_f32; 3];
    let mut bias = [0.0_f32; 3];
    for c in 0..3 {
        let base = c * hw;
        let (mut mx, mut my) = (0.0_f64, 0.0_f64);
        for &i in inliers {
            mx += f64::from(gen_chw[base + i]);
            my += f64::from(orig_chw[base + i]);
        }
        mx /= n;
        my /= n;
        let (mut cov, mut vx, mut vy) = (0.0_f64, 0.0_f64, 0.0_f64);
        for &i in inliers {
            let dx = f64::from(gen_chw[base + i]) - mx;
            let dy = f64::from(orig_chw[base + i]) - my;
            cov += dx * dy;
            vx += dx * dx;
            vy += dy * dy;
        }
        vx /= n;
        vy /= n;
        cov /= n;
        // C¹ smoothstep confidence ramp over variance [1e-4, 1e-3] and correlation [0.25, 0.55]
        // so per-frame gain blends smoothly toward 1.0 with zero step cliff at corr=0.35 / vx=1e-4.
        let w_var = smoothstep01(((vx - 1e-4) / 9e-4) as f32);
        let corr = if vx > 1e-12 && vy > 1e-12 {
            cov / (vx * vy).sqrt()
        } else {
            0.0
        };
        let w_corr = smoothstep01(((corr - 0.25) / 0.30) as f32);
        let w = f64::from(w_var * w_corr);
        let raw_g = if vx > 1e-12 {
            (cov / vx).clamp(0.72, 1.35)
        } else {
            1.0
        };
        let g = 1.0 + w * (raw_g - 1.0);
        gain[c] = g as f32;
        bias[c] = (my - g * mx).clamp(-0.35, 0.35) as f32;
    }
    FrameGrade { gain, bias }
}

fn rgb8_to_chw_f32(rgb: &[u8], w: usize, h: usize) -> Vec<f32> {
    let hw = w * h;
    let mut out = vec![0.0_f32; 3 * hw];
    for (i, px) in rgb.as_chunks::<3>().0.iter().enumerate() {
        out[i] = f32::from(px[0]) / 255.0;
        out[hw + i] = f32::from(px[1]) / 255.0;
        out[2 * hw + i] = f32::from(px[2]) / 255.0;
    }
    out
}

/// Fast zero-intermediate exact integer box/area downsample from packed RGB8 (optionally cropped
/// to `crop`) directly to packed `(mw, mh)` RGB8. Matches `resize_area_chw_f32` box bounds without
/// allocating an intermediate full-frame planar `f32` buffer.
fn downsample_rgb8_to_measurement(
    rgb: &[u8],
    src_w: usize,
    src_h: usize,
    crop: Option<CropRegion>,
    mw: usize,
    mh: usize,
) -> Result<Vec<u8>> {
    let expected = src_w
        .checked_mul(src_h)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| MediaError::Geometry("downsample_rgb8_to_measurement src overflow".into()))?;
    if src_w == 0 || src_h == 0 || mw == 0 || mh == 0 || rgb.len() != expected {
        return Err(MediaError::Geometry(format!(
            "downsample_rgb8_to_measurement invalid args: src={src_w}x{src_h} (len={}), dst={mw}x{mh}",
            rgb.len()
        )));
    }
    let (cx, cy, cw, ch) = match crop {
        Some(r) => {
            if r.width == 0
                || r.height == 0
                || r.x.saturating_add(r.width) > src_w
                || r.y.saturating_add(r.height) > src_h
            {
                return Err(MediaError::Geometry(format!(
                    "downsample_rgb8_to_measurement crop {r:?} out of bounds for {src_w}x{src_h}"
                )));
            }
            (r.x, r.y, r.width, r.height)
        }
        None => (0, 0, src_w, src_h),
    };
    if cw == mw && ch == mh {
        if cx == 0 && cy == 0 && cw == src_w && ch == src_h {
            return Ok(rgb.to_vec());
        }
        return crop_rgb_u8(
            rgb,
            src_w,
            src_h,
            CropRegion {
                x: cx,
                y: cy,
                width: cw,
                height: ch,
            },
        );
    }

    let x_bounds: Vec<(usize, usize)> = (0..mw)
        .map(|dx| {
            let x0 = (dx * cw) / mw;
            let x1 = ((dx + 1) * cw).div_ceil(mw).max(x0 + 1).min(cw);
            (cx + x0, cx + x1)
        })
        .collect();
    let mut out = vec![0u8; mw * mh * 3];
    let src_row_bytes = src_w * 3;
    for dy in 0..mh {
        let y0_rel = (dy * ch) / mh;
        let y1_rel = ((dy + 1) * ch).div_ceil(mh).max(y0_rel + 1).min(ch);
        let y0 = cy + y0_rel;
        let y1 = cy + y1_rel;
        let row_count = (y1 - y0) as u64;
        let out_row = &mut out[dy * mw * 3..(dy + 1) * mw * 3];
        for (dx, &(x0, x1)) in x_bounds.iter().enumerate() {
            let mut sr = 0u64;
            let mut sg = 0u64;
            let mut sb = 0u64;
            for sy in y0..y1 {
                let row_base = sy * src_row_bytes;
                for px in rgb[row_base + x0 * 3..row_base + x1 * 3].as_chunks::<3>().0 {
                    sr += u64::from(px[0]);
                    sg += u64::from(px[1]);
                    sb += u64::from(px[2]);
                }
            }
            let area = row_count * (x1 - x0) as u64;
            let half = area / 2;
            let dp = dx * 3;
            out_row[dp] = ((sr + half) / area) as u8;
            out_row[dp + 1] = ((sg + half) / area) as u8;
            out_row[dp + 2] = ((sb + half) / area) as u8;
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn analyze_measurement_frame(
    orig_rgb: Vec<u8>,
    mut gen_rgb: Vec<u8>,
    mw: usize,
    mh: usize,
    cfg: &VideoCompositeConfig,
    dit_active: Option<Vec<bool>>,
    safe_roi: MeasurementDecodedRoi,
    frame_skipped_by_dit: bool,
) -> Result<PerFrameRaw> {
    let hw = mw * mh;
    // Fast-path skip Lab/blur/edge work completely on untouched frames where M_dit == 0 (`cr-768`).
    if frame_skipped_by_dit {
        return Ok(PerFrameRaw {
            orig_rgb,
            gen_rgb,
            raw_grade: FrameGrade::IDENTITY,
            raw_soft: vec![0.0_f32; hw],
            cleaned_core: vec![false; hw],
            de_corr: vec![0.0_f32; hw],
            reach: vec![false; hw],
            labs: [Vec::new(), Vec::new()],
            dit_active,
            safe_roi,
            stats: FrameStats {
                changed_fraction: 0.0,
                still_fraction: 1.0,
                still_half_mean_de: 0.0,
                global_lab_shift_de: 0.0,
                global_chroma_shift: 0.0,
                edge_corr: 1.0,
                src_edge_energy: 0.0,
                still_edge_corr: 1.0,
                still_edge_energy: 0.0,
                skipped_by_dit: true,
            },
        });
    }

    // When the VAE decoded only a spatial ROI-bbox, replace zero-filled outside pixels with
    // `orig_rgb` BEFORE Gaussian blur so zero artificial black-border edge ever bleeds inward.
    if let MeasurementDecodedRoi::Cropped([sy0, sy1, sx0, sx1]) = safe_roi {
        for y in 0..mh {
            let row_off = y * mw * 3;
            if y < sy0 || y >= sy1 || sx0 >= sx1 {
                gen_rgb[row_off..row_off + mw * 3]
                    .copy_from_slice(&orig_rgb[row_off..row_off + mw * 3]);
            } else {
                if sx0 > 0 {
                    gen_rgb[row_off..row_off + sx0 * 3]
                        .copy_from_slice(&orig_rgb[row_off..row_off + sx0 * 3]);
                }
                if sx1 < mw {
                    gen_rgb[row_off + sx1 * 3..row_off + mw * 3]
                        .copy_from_slice(&orig_rgb[row_off + sx1 * 3..row_off + mw * 3]);
                }
            }
        }
    }

    let orig_chw = rgb8_to_chw_f32(&orig_rgb, mw, mh);
    let gen_chw = rgb8_to_chw_f32(&gen_rgb, mw, mh);

    let eff_sigma = cfg
        .blur_sigma
        .min((mw.min(mh) as f32) * 0.08)
        .max(0.5);
    let orig_blur = gaussian_blur_chw(&orig_chw, 3, mh, mw, eff_sigma)?;
    let gen_blur = gaussian_blur_chw(&gen_chw, 3, mh, mw, eff_sigma)?;

    let orig_lab = rgb_to_lab_chw_serial(&orig_blur, mh, mw);
    let gen_lab = rgb_to_lab_chw_serial(&gen_blur, mh, mw);

    // 1. Median-centered Lab deviation restricted to genuinely decoded background halo pixels
    //    (`in_roi && !dit_active[i]`, falling back to all `in_roi` only if `< 16` background
    //    pixels exist) so edited subjects occupying >50–65% of a tight spatial ROI never hijack
    //    affine grade fitting or inflate `still_half_mean_de` into a false `Auto` bypass.
    let mut dl_vec = vec![0.0_f32; hw];
    let mut da_vec = vec![0.0_f32; hw];
    let mut db_vec = vec![0.0_f32; hw];
    for i in 0..hw {
        dl_vec[i] = gen_lab[i] - orig_lab[i];
        da_vec[i] = gen_lab[hw + i] - orig_lab[hw + i];
        db_vec[i] = gen_lab[2 * hw + i] - orig_lab[2 * hw + i];
    }

    let [sy0, sy1, sx0, sx1] = safe_roi.bounds(mw, mh);
    let roi_area = sy1.saturating_sub(sy0).saturating_mul(sx1.saturating_sub(sx0));
    let mut used_bg_halo = false;
    let sample_indices: Option<Vec<usize>> = if dit_active.is_some()
        || !matches!(safe_roi, MeasurementDecodedRoi::FullFrame)
    {
        let mut bg = Vec::with_capacity(roi_area);
        if let Some(ref dit) = dit_active {
            for y in sy0..sy1 {
                let row = y * mw;
                for x in sx0..sx1 {
                    let i = row + x;
                    if !dit[i] {
                        bg.push(i);
                    }
                }
            }
        }
        if bg.len() >= MIN_RING_PIXELS {
            used_bg_halo = true;
            Some(bg)
        } else {
            bg.clear();
            for y in sy0..sy1 {
                let row = y * mw;
                for x in sx0..sx1 {
                    bg.push(row + x);
                }
            }
            Some(bg)
        }
    } else {
        None
    };

    let (med_dl, med_da, med_db, sample_total) = if let Some(ref indices) = sample_indices {
        let mut rdl = Vec::with_capacity(indices.len());
        let mut rda = Vec::with_capacity(indices.len());
        let mut rdb = Vec::with_capacity(indices.len());
        for &i in indices {
            rdl.push(dl_vec[i]);
            rda.push(da_vec[i]);
            rdb.push(db_vec[i]);
        }
        (
            percentile_f32(&rdl, 0.5),
            percentile_f32(&rda, 0.5),
            percentile_f32(&rdb, 0.5),
            indices.len(),
        )
    } else {
        (
            percentile_f32(&dl_vec, 0.5),
            percentile_f32(&da_vec, 0.5),
            percentile_f32(&db_vec, 0.5),
            hw,
        )
    };

    let mut dev = vec![0.0_f32; hw];
    for i in 0..hw {
        let ddl = dl_vec[i] - med_dl;
        let dda = da_vec[i] - med_da;
        let ddb = db_vec[i] - med_db;
        dev[i] = (ddl * ddl + dda * dda + ddb * ddb).sqrt();
    }
    let p55_dev = if let Some(ref indices) = sample_indices {
        let sample_dev: Vec<f32> = indices.iter().map(|&i| dev[i]).collect();
        percentile_f32(&sample_dev, 0.55)
    } else {
        percentile_f32(&dev, 0.55)
    };
    let inlier_cutoff = p55_dev.max(cfg.still_delta_e).min(14.0);
    let mut inliers = Vec::with_capacity(sample_total);
    if let Some(ref indices) = sample_indices {
        for &i in indices {
            if dev[i] <= inlier_cutoff {
                inliers.push(i);
            }
        }
    } else {
        for (i, &d) in dev.iter().enumerate() {
            if d <= inlier_cutoff {
                inliers.push(i);
            }
        }
    }

    // 2. Fit robust per-channel RGB affine grade (gain, bias) on untouched inliers.
    let raw_grade = fit_robust_rgb_grade(&orig_chw, &gen_chw, &inliers, hw, sample_total.max(1));
    let mut gen_corr_chw = vec![0.0_f32; 3 * hw];
    for c in 0..3 {
        let base = c * hw;
        let g = raw_grade.gain[c];
        let b = raw_grade.bias[c];
        for i in 0..hw {
            gen_corr_chw[base + i] = (gen_chw[base + i] * g + b).clamp(0.0, 1.0);
        }
    }
    let corr_blur = gaussian_blur_chw(&gen_corr_chw, 3, mh, mw, eff_sigma)?;
    let corr_lab = rgb_to_lab_chw_serial(&corr_blur, mh, mw);

    // 3. Post-grade residual Lab ΔE, changed/still fractions, and global relight diagnostics.
    let mut de_corr = vec![0.0_f32; hw];
    let mut changed_count = 0usize;
    let mut still_count = 0usize;
    let mut still_roi_count = 0usize;
    let (mut sum_still_dl, mut sum_still_da, mut sum_still_db) = (0.0_f64, 0.0_f64, 0.0_f64);
    let mut sum_still_grade_drift = 0.0_f64;

    for y in 0..mh {
        let row = y * mw;
        for x in 0..mw {
            let i = row + x;
            let dl = corr_lab[i] - orig_lab[i];
            let da = corr_lab[hw + i] - orig_lab[hw + i];
            let db = corr_lab[2 * hw + i] - orig_lab[2 * hw + i];
            let de = (dl * dl + da * da + db * db).sqrt();
            de_corr[i] = de;
            let in_roi = safe_roi.contains(x, y);
            let in_dit = in_roi && dit_active.as_ref().is_none_or(|m| m[i]);
            if in_dit && de > cfg.changed_delta_e {
                changed_count += 1;
            }
            if !in_dit || de < cfg.still_delta_e {
                still_count += 1;
                if in_roi && (!in_dit || de < cfg.still_delta_e) {
                    still_roi_count += 1;
                    sum_still_dl += f64::from(dl_vec[i]);
                    sum_still_da += f64::from(da_vec[i]);
                    sum_still_db += f64::from(db_vec[i]);
                    let gdl = f64::from(corr_lab[i] - gen_lab[i]);
                    let gda = f64::from(corr_lab[hw + i] - gen_lab[hw + i]);
                    let gdb = f64::from(corr_lab[2 * hw + i] - gen_lab[2 * hw + i]);
                    sum_still_grade_drift += (gdl * gdl + gda * gda + gdb * gdb).sqrt();
                }
            }
        }
    }

    let (global_lab_shift_de, global_chroma_shift) = if still_roi_count >= 16 {
        let inv = 1.0 / still_roi_count as f64;
        let mdl = sum_still_dl * inv;
        let mda = sum_still_da * inv;
        let mdb = sum_still_db * inv;
        let mean_de = (mdl * mdl + mda * mda + mdb * mdb).sqrt();
        let mean_chroma = (mda * mda + mdb * mdb).sqrt();
        let pixel_drift = sum_still_grade_drift * inv;
        (mean_de.max(pixel_drift), mean_chroma)
    } else {
        let mean_de = (f64::from(med_dl).powi(2)
            + f64::from(med_da).powi(2)
            + f64::from(med_db).powi(2))
        .sqrt();
        let mean_chroma = (f64::from(med_da).powi(2) + f64::from(med_db).powi(2)).sqrt();
        (mean_de, mean_chroma)
    };

    // Mean residual Lab ΔE over the stillest 50% of decoded background pixels (catches
    // non-uniform relights without being inflated by edited pixels inside a tight spatial ROI).
    let mut de_tmp: Vec<f32> = if let Some(ref indices) = sample_indices {
        indices.iter().map(|&i| de_corr[i]).collect()
    } else {
        de_corr.clone()
    };
    let still_half_mean_de = if de_tmp.is_empty() {
        0.0
    } else {
        let half_n = (de_tmp.len() / 2).max(1);
        de_tmp.select_nth_unstable_by(half_n - 1, f32::total_cmp);
        de_tmp[..half_n].iter().map(|&v| f64::from(v)).sum::<f64>() / half_n as f64
    };

    // 4. Normalized edge correlation on original vs generated (framing / camera shift guard).
    let orig_gray = mean_rgb_gray(&orig_chw, mh, mw);
    let gen_gray = mean_rgb_gray(&gen_chw, mh, mw);
    let orig_edges = edge_map(&orig_gray, mh, mw, false, &[], &[]);
    let gen_edges = edge_map(&gen_gray, mh, mw, false, &[], &[]);
    let (edge_corr, src_edge_energy) = match safe_roi {
        MeasurementDecodedRoi::Cropped(_) => masked_edge_corr_and_energy(
            &orig_edges,
            &gen_edges,
            None,
            0.0,
            if used_bg_halo {
                dit_active.as_deref()
            } else {
                None
            },
            mh,
            mw,
            safe_roi,
        ),
        MeasurementDecodedRoi::FullFrame => (
            match_edges(&orig_edges, &gen_edges, mh, mw),
            orig_edges.iter().map(|&v| f64::from(v)).sum::<f64>() / hw as f64,
        ),
    };
    let (still_edge_corr, still_edge_energy) = masked_edge_corr_and_energy(
        &orig_edges,
        &gen_edges,
        Some(&de_corr),
        cfg.changed_delta_e,
        None,
        mh,
        mw,
        safe_roi,
    );

    // 5. Soft edit confidence + noise-cleaned core for temporal mask smoothing. M_dit says where an edit begins; the pixels say where it ends (`cr-815`).
    let delta_span = (cfg.changed_delta_e - cfg.still_delta_e).max(1.0);
    let low_de = cfg.still_delta_e + 0.35 * delta_span;
    let high_de = cfg.changed_delta_e + 0.35 * delta_span;
    let clean = |core: Vec<bool>| if mw.max(mh) >= 64 { prune_small_components(&core, mw, mh, MIN_COMPONENT_AREA) } else { core };
    let changed = clean((0..hw).map(|i| de_corr[i] > cfg.changed_delta_e && safe_roi.contains(i % mw, i / mw)).collect());
    let reach = goes_on_from(|i| changed[i] && dit_active.as_ref().is_none_or(|m| m[i]), &de_corr, cfg.still_delta_e, safe_roi, mw, mh);
    let dit_active = dit_active.map(|m| m.iter().zip(&reach).map(|(&active, &on)| active || on).collect::<Vec<bool>>());
    let inv_span = 1.0 / (high_de - low_de).max(1e-3);
    let mut raw_soft = vec![0.0_f32; hw];
    for y in 0..mh {
        let row = y * mw;
        for x in 0..mw {
            let i = row + x;
            if !safe_roi.contains(x, y) || dit_active.as_ref().is_some_and(|m| !m[i]) {
                continue;
            }
            let d = de_corr[i];
            raw_soft[i] = smoothstep01((d - low_de) * inv_span);
        }
    }
    let cleaned_core = clean((0..hw).map(|i| changed[i] && dit_active.as_ref().is_none_or(|m| m[i])).collect());

    Ok(PerFrameRaw {
        orig_rgb,
        gen_rgb,
        raw_grade,
        raw_soft,
        cleaned_core,
        de_corr,
        reach,
        labs: [orig_lab, corr_lab],
        dit_active,
        safe_roi,
        stats: FrameStats {
            changed_fraction: changed_count as f64 / hw as f64,
            still_fraction: still_count as f64 / hw as f64,
            still_half_mean_de,
            global_lab_shift_de,
            global_chroma_shift,
            edge_corr,
            src_edge_energy,
            still_edge_corr,
            still_edge_energy,
            skipped_by_dit: false,
        },
    })
}

fn smooth_grade_window(
    window: &[PerFrameRaw],
    center: usize,
    radius: usize,
) -> FrameGrade {
    let n = window.len();
    let lo = center.saturating_sub(radius);
    let hi = center.saturating_add(radius).min(n - 1);
    let mut gain = [0.0_f64; 3];
    let mut bias = [0.0_f64; 3];
    let mut wsum = 0.0_f64;
    for (k, item) in window.iter().enumerate().take(hi + 1).skip(lo) {
        if item.stats.skipped_by_dit {
            continue;
        }
        let dist = k.abs_diff(center) as i32;
        let w = 0.72_f64.powi(dist);
        for c in 0..3 {
            gain[c] += w * f64::from(item.raw_grade.gain[c]);
            bias[c] += w * f64::from(item.raw_grade.bias[c]);
        }
        wsum += w;
    }
    if wsum <= 0.0 {
        return window[center].raw_grade;
    }
    let inv = 1.0 / wsum.max(1e-9);
    FrameGrade {
        gain: [
            (gain[0] * inv) as f32,
            (gain[1] * inv) as f32,
            (gain[2] * inv) as f32,
        ],
        bias: [
            (bias[0] * inv) as f32,
            (bias[1] * inv) as f32,
            (bias[2] * inv) as f32,
        ],
    }
}

/// Produce one frame's compact smoothstep alpha (`u8`, `0` = exact untouched native source,
/// `255` = full edit) and raw annular CIE-Lab boundary-ring color correction from its local
/// temporal sliding window.
fn finalize_window_frame(
    window: &[PerFrameRaw],
    center: usize,
    mw: usize,
    mh: usize,
    cfg: &VideoCompositeConfig,
) -> (Vec<u8>, Vec<f32>, FrameGrade, Option<[f32; 3]>, f64) {
    let hw = mw * mh;
    let n = window.len();
    let r_mask = cfg.temporal_mask_radius;
    let m_lo = center.saturating_sub(r_mask);
    let m_hi = center.saturating_add(r_mask).min(n - 1);

    // 1. Source-stability-gated bidirectional temporal consensus BEFORE L2 EDT feathering:
    //    - Keeps frame `center`'s own area-pruned edit detections verbatim.
    //    - Only promotes a pixel missed on frame `center` when neighboring frames share a stable
    //      source plate pixel (`source_pixel_is_stable`) AND either form a bracketed `>= 2`-frame
    //      consensus across `center` (bridging 1-frame dropouts without trailing/leading halos)
    //      or confirm a partial edit (`raw_soft >= 0.25`) via stable EMA >= 0.5 (`cr-710`).
    let mut ema_weights = Vec::with_capacity(m_hi - m_lo + 1);
    for k in m_lo..=m_hi {
        let d = k.abs_diff(center) as i32;
        ema_weights.push(0.65_f32.powi(d));
    }

    let cur = &window[center];
    let smoothed_grade = smooth_grade_window(window, center, cfg.color_ema_radius);
    if cur.stats.skipped_by_dit {
        return (vec![0u8; hw], vec![1.0; hw], smoothed_grade, None, 0.0);
    }

    let mut core = vec![false; hw];
    let mut core_count = 0usize;
    for i in 0..hw {
        if cur.dit_active.as_ref().is_some_and(|m| !m[i]) {
            continue;
        }
        if cur.cleaned_core[i] {
            core[i] = true;
            core_count += 1;
            continue;
        }
        let cur_soft = cur.raw_soft[i];
        let mut ema_acc = cur_soft;
        let mut ema_wsum = 1.0_f32;
        let mut has_stable_prev = false;
        let mut has_stable_next = false;
        let mut stable_clean_neighbors = 0usize;
        for (off, k) in (m_lo..=m_hi).enumerate() {
            if k == center {
                continue;
            }
            let f = &window[k];
            if !source_pixel_is_stable(&cur.orig_rgb, &f.orig_rgb, i) {
                continue;
            }
            let ew = ema_weights[off];
            ema_acc += ew * f.raw_soft[i];
            ema_wsum += ew;
            if f.cleaned_core[i] {
                stable_clean_neighbors += 1;
                if k < center {
                    has_stable_prev = true;
                } else {
                    has_stable_next = true;
                }
            }
        }
        let bracketed_consensus =
            has_stable_prev && has_stable_next && stable_clean_neighbors >= 2;
        let soft_confirmed = cur_soft >= 0.25 && (ema_acc / ema_wsum) >= 0.5;
        if bracketed_consensus || soft_confirmed {
            core[i] = true;
            core_count += 1;
        }
    }

    if core_count == 0 {
        return (vec![0u8; hw], vec![1.0; hw], smoothed_grade, None, 0.0);
    }

    // 2. Gentle isotropic L2 morphological closing (fills interior holes inside edited subjects
    //    without expanding outer silhouettes onto untouched bystanders).
    let long_meas = mw.max(mh) as f32;
    if long_meas >= 64.0 {
        let close_r = (0.012 * long_meas).clamp(1.0, 6.0);
        let close_r_sq = close_r * close_r;
        let d_out = euclidean_distance_transform_sq(&core, mw, mh);
        let mut inv_dilated = vec![false; hw];
        let mut any_bg = false;
        for i in 0..hw {
            if d_out[i] > close_r_sq {
                inv_dilated[i] = true;
                any_bg = true;
            }
        }
        if any_bg {
            let d_in = euclidean_distance_transform_sq(&inv_dilated, mw, mh);
            for i in 0..hw {
                core[i] = d_in[i] > close_r_sq && cur.dit_active.as_ref().is_none_or(|m| m[i]);
            }
        }
    }

    // 3. Exact 2D L2 EDT + compact-support C¹ cubic smoothstep feather (`cr-667` math).
    //    When `M_dit` is present, `alpha == 0` outside of it and of what goes on from it (`reach`), and a feather
    //    that gets to that border fades out over `border_taper`. What goes on past the mask's cells has no
    //    border there: it ends as its change does, and fades only before what wasn't decoded.
    let dist_sq = euclidean_distance_transform_sq(&core, mw, mh);
    let total_reach = (2.0 * cfg.grow_fraction.max(0.0) * f64::from(long_meas)) as f32;
    let core_pad = total_reach * 0.25;
    let feather = (total_reach - core_pad).max(0.0);
    let core_pad_sq = core_pad * core_pad;
    let total_reach_sq = total_reach * total_reach;

    let dit_border_dist_sq = cur.dit_active.as_ref().and_then(|dit| {
        if dit.iter().any(|&v| !v) {
            let inv_dit: Vec<bool> = dit.iter().map(|&v| !v).collect();
            Some(euclidean_distance_transform_sq(&inv_dit, mw, mh))
        } else {
            None
        }
    });
    let border_taper = (feather * 0.5).clamp(1.0, 6.0);

    let mut alpha_u8 = vec![0u8; hw];
    let mut alpha_sum = 0.0_f64;
    if total_reach > 0.0 && feather > 0.0 {
        let inv_feather = 1.0 / feather;
        let delta_span = (cfg.changed_delta_e - cfg.still_delta_e).max(1.0);
        for i in 0..hw {
            if cur.dit_active.as_ref().is_some_and(|m| !m[i]) {
                continue;
            }
            let mut a = if core[i] || dist_sq[i] <= core_pad_sq {
                1.0_f32
            } else if dist_sq[i] < total_reach_sq {
                let d = dist_sq[i].sqrt();
                let t = (1.0 - (d - core_pad) * inv_feather).clamp(0.0, 1.0);
                t * t * (3.0 - 2.0 * t)
            } else {
                0.0_f32
            };
            let border = if cur.reach[i] {
                a = a.max(smoothstep01((cur.de_corr[i] - cfg.still_delta_e) / delta_span));
                cur.safe_roi.to_border(i % mw, i / mw, mw, mh)
            } else {
                dit_border_dist_sq.as_ref().map_or(f32::INFINITY, |d| d[i].sqrt())
            };
            if a > 0.0 && border < border_taper {
                a *= smoothstep01(border / border_taper);
            }
            alpha_u8[i] = (a * 255.0 + 0.5) as u8;
            alpha_sum += f64::from(a);
        }
    } else {
        for i in 0..hw {
            if core[i] && cur.dit_active.as_ref().is_none_or(|m| m[i]) {
                alpha_u8[i] = 255;
                alpha_sum += 1.0;
            }
        }
    }
    let edited_frac = alpha_sum / hw as f64;

    // 4. Guarded & bounded annular CIE-Lab boundary-ring color match immediately outside the
    //    dilated edit matte: averages ONLY genuinely still ring pixels (`de_corr < still_delta_e`
    //    = `6.0`, requiring `>= MIN_RING_PIXELS = 16` still pixels), applies a C¹ smoothstep
    //    confidence ramp over `16..=48` pixels (preventing a step cliff at 15 vs 16 px), and
    //    clamps per-channel Lab shifts to `[-6.0, 6.0]` (matching `snapback.rs`, `cr-710`).
    let outer_r = total_reach + (0.025 * long_meas).max(4.0);
    let outer_r_sq = outer_r * outer_r;
    let srgb_lin = srgb_u8_to_linear_lut();
    let gen_lin_luts = smoothed_grade.build_linear_luts();
    let channel_cap = MAX_RING_LAB_CHANNEL_SHIFT.min(cfg.still_delta_e.max(1.0));

    let collect_ring = |min_r_sq: f32, max_r_sq: f32| -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut dls = Vec::new();
        let mut das = Vec::new();
        let mut dbs = Vec::new();
        for y in 0..mh {
            let row = y * mw;
            for x in 0..mw {
                if !cur.safe_roi.contains(x, y) {
                    continue;
                }
                let i = row + x;
                if core[i]
                    || dist_sq[i] <= min_r_sq
                    || dist_sq[i] > max_r_sq
                    || cur.de_corr[i] >= cfg.still_delta_e
                {
                    continue;
                }
                let p = i * 3;
                let o_lab = linear_rgb_to_lab([
                    srgb_lin[usize::from(cur.orig_rgb[p])],
                    srgb_lin[usize::from(cur.orig_rgb[p + 1])],
                    srgb_lin[usize::from(cur.orig_rgb[p + 2])],
                ]);
                let g_lab = linear_rgb_to_lab([
                    gen_lin_luts[0][usize::from(cur.gen_rgb[p])],
                    gen_lin_luts[1][usize::from(cur.gen_rgb[p + 1])],
                    gen_lin_luts[2][usize::from(cur.gen_rgb[p + 2])],
                ]);
                dls.push(o_lab[0] - g_lab[0]);
                das.push(o_lab[1] - g_lab[1]);
                dbs.push(o_lab[2] - g_lab[2]);
            }
        }
        (dls, das, dbs)
    };

    let (mut p_dls, mut p_das, mut p_dbs) = collect_ring(core_pad_sq, outer_r_sq);
    let primary_len = p_dls.len();
    let full_ring_pixels = 3 * MIN_RING_PIXELS;
    let ring_ramp = |count: usize| {
        smoothstep01(count.saturating_sub(MIN_RING_PIXELS) as f32 / ((2 * MIN_RING_PIXELS) as f32))
    };
    let clamped_iqm = |dls: &mut [f32], das: &mut [f32], dbs: &mut [f32], scale: f32| {
        [
            (interquartile_mean_f32(dls) * scale).clamp(-channel_cap, channel_cap),
            (interquartile_mean_f32(das) * scale).clamp(-channel_cap, channel_cap),
            (interquartile_mean_f32(dbs) * scale).clamp(-channel_cap, channel_cap),
        ]
    };

    // Smoothly blend between the widened fallback ring and the primary boundary ring over
    // `MIN_RING_PIXELS..3*MIN_RING_PIXELS` (`16..48` still pixels) so there is zero step
    // discontinuity at `15 -> 16` or `47 -> 48` pixels (`cr-710`).
    let raw_ring = if primary_len >= full_ring_pixels {
        Some(clamped_iqm(&mut p_dls, &mut p_das, &mut p_dbs, 1.0))
    } else {
        let widened_r = (outer_r * 1.5).max(outer_r + 8.0);
        let (mut w_dls, mut w_das, mut w_dbs) = collect_ring(0.0, widened_r * widened_r);
        let widened_len = w_dls.len();
        if widened_len < MIN_RING_PIXELS {
            None
        } else {
            let w_lab = clamped_iqm(&mut w_dls, &mut w_das, &mut w_dbs, ring_ramp(widened_len));
            if primary_len >= MIN_RING_PIXELS {
                let t = ring_ramp(primary_len);
                let p_lab = clamped_iqm(&mut p_dls, &mut p_das, &mut p_dbs, 1.0);
                Some([
                    w_lab[0] * (1.0 - t) + p_lab[0] * t,
                    w_lab[1] * (1.0 - t) + p_lab[1] * t,
                    w_lab[2] * (1.0 - t) + p_lab[2] * t,
                ])
            } else {
                Some(w_lab)
            }
        }
    };

    let part = drift_goes(cur, &alpha_u8, total_reach.max(1.0), mw, mh);
    (alpha_u8, part, smoothed_grade, raw_ring, edited_frac)
}

/// Compute frame `t`'s exact bidirectional `±radius` EMA-smoothed annular Lab boundary-ring
/// correction. Shared identically by batch Pass 1 (`smooth_ring_lab_sequence`) and single-pass
/// [`StreamingVideoCompositor`] once `raw.len() > t + radius` (or at EOF).
fn smooth_ring_lab_at(
    raw: &[Option<[f32; 3]>],
    t: usize,
    radius: usize,
) -> Option<[f32; 3]> {
    let n = raw.len();
    if t >= n {
        return None;
    }
    let lo = t.saturating_sub(radius);
    let hi = t.saturating_add(radius).min(n - 1);
    let (mut sdl, mut sda, mut sdb) = (0.0_f64, 0.0_f64, 0.0_f64);
    let mut wsum = 0.0_f64;
    for (k, entry) in raw.iter().enumerate().take(hi + 1).skip(lo) {
        let w = 0.72_f64.powi(k.abs_diff(t) as i32);
        if let Some([dl, da, db]) = *entry {
            sdl += w * f64::from(dl);
            sda += w * f64::from(da);
            sdb += w * f64::from(db);
        }
        wsum += w;
    }
    if wsum > 0.0 {
        let dl = (sdl / wsum) as f32;
        let da = (sda / wsum) as f32;
        let db = (sdb / wsum) as f32;
        if dl.abs() >= 0.05 || da.abs() >= 0.05 || db.abs() >= 0.05 {
            Some([dl, da, db])
        } else {
            None
        }
    } else {
        None
    }
}

fn smooth_ring_lab_sequence(raw: &[Option<[f32; 3]>], radius: usize) -> Vec<Option<[f32; 3]>> {
    (0..raw.len())
        .map(|t| smooth_ring_lab_at(raw, t, radius))
        .collect()
}

// ============================================================================
// Pass 1 Sliding-Window State Machine
// ============================================================================

struct Pass1Result {
    alpha_maps: Vec<Vec<u8>>,
    drift_maps: Vec<DriftMap>,
    grades: Vec<FrameGrade>,
    ring_labs: Vec<Option<[f32; 3]>>,
    stats: Vec<FrameStats>,
    mean_edited_fraction: f64,
}

struct Pass1Runner<'a> {
    mw: usize,
    mh: usize,
    cfg: VideoCompositeConfig,
    dit_mask: Option<&'a DitActiveSpacetimeMask>,
    safe_roi: MeasurementDecodedRoi,
    pushed_frames: usize,
    win_radius: usize,
    window: VecDeque<PerFrameRaw>,
    /// Index inside `window` of the next frame waiting to be finalized.
    next_to_finalize: usize,
    /// [`drift_goes`] of the frame before that, held [`steady`].
    part_before: Vec<f32>,
    alpha_maps: Vec<Vec<u8>>,
    drift_maps: Vec<DriftMap>,
    grades: Vec<FrameGrade>,
    raw_rings: Vec<Option<[f32; 3]>>,
    stats: Vec<FrameStats>,
    edited_frac_sum: f64,
}

impl<'a> Pass1Runner<'a> {
    fn new(
        mw: usize,
        mh: usize,
        cfg: VideoCompositeConfig,
        dit_mask: Option<&'a DitActiveSpacetimeMask>,
    ) -> Self {
        let win_radius = cfg.temporal_mask_radius.max(cfg.color_ema_radius);
        let cap = PASS1_BATCH_FRAMES
            .saturating_add(win_radius.saturating_mul(2))
            .saturating_add(2)
            .min(4096);
        let safe_roi = dit_mask.map_or(MeasurementDecodedRoi::FullFrame, |m| {
            m.safe_decoded_roi_in_measurement(mw, mh)
        });
        Self {
            mw,
            mh,
            cfg,
            dit_mask,
            safe_roi,
            pushed_frames: 0,
            win_radius,
            window: VecDeque::with_capacity(cap),
            next_to_finalize: 0,
            part_before: Vec::new(),
            alpha_maps: Vec::new(),
            drift_maps: Vec::new(),
            grades: Vec::new(),
            raw_rings: Vec::new(),
            stats: Vec::new(),
            edited_frac_sum: 0.0,
        }
    }

    fn push_measurement_batch(&mut self, pairs: Vec<(Vec<u8>, Vec<u8>)>) -> Result<()> {
        if pairs.is_empty() {
            return Ok(());
        }
        let mw = self.mw;
        let mh = self.mh;
        let cfg = self.cfg;
        let dit_mask = self.dit_mask;
        let safe_roi = self.safe_roi;
        let base_idx = self.pushed_frames;
        self.pushed_frames += pairs.len();
        let analyzed: Result<Vec<PerFrameRaw>> = pairs
            .into_par_iter()
            .enumerate()
            .map(|(offset, (orig_rgb, gen_rgb))| {
                let frame_idx = base_idx + offset;
                let frame_skipped = dit_mask.is_some_and(|m| !m.frame_has_any_active(frame_idx));
                let dit_frame = if frame_skipped {
                    Some(vec![false; mw * mh])
                } else {
                    dit_mask.map(|m| m.expand_frame_to_measurement(frame_idx, mw, mh))
                };
                analyze_measurement_frame(
                    orig_rgb,
                    gen_rgb,
                    mw,
                    mh,
                    &cfg,
                    dit_frame,
                    safe_roi,
                    frame_skipped,
                )
            })
            .collect();
        for item in analyzed? {
            self.stats.push(item.stats);
            self.window.push_back(item);
        }
        self.drain_ready(false)
    }

    fn drain_ready(&mut self, flush_all: bool) -> Result<()> {
        let ready_end = if flush_all {
            self.window.len()
        } else {
            self.window.len().saturating_sub(self.win_radius)
        };
        if ready_end <= self.next_to_finalize {
            return Ok(());
        }
        let slice = self.window.make_contiguous();
        let mw = self.mw;
        let mh = self.mh;
        let cfg = self.cfg;
        let first = self.next_to_finalize;
        let results: Vec<_> = (first..ready_end).into_par_iter().map(|center| finalize_window_frame(slice, center, mw, mh, &cfg)).collect();
        let mut parts = Vec::with_capacity(results.len());
        for (center, (mut alpha, mut part, grade, ring, efrac)) in (first..).zip(results) {
            if let Some(before) = self.alpha_maps.last().filter(|_| center > 0) { settle(&mut alpha, &slice[center], before, &slice[center - 1]); }
            if center > 0 { steady(&mut part, &alpha, &slice[center], &self.part_before, &slice[center - 1], mw, mh); }
            self.part_before.clone_from(&part);
            parts.push(part);
            self.alpha_maps.push(alpha);
            self.grades.push(grade);
            self.raw_rings.push(ring);
            self.edited_frac_sum += efrac;
        }
        let maps: Result<Vec<DriftMap>> = parts.par_iter().zip(first..ready_end).zip(&self.alpha_maps[self.drift_maps.len()..]).map(|((part, center), alpha)| drift_map(&slice[center], alpha, part, mw, mh)).collect();
        self.drift_maps.extend(maps?);
        self.next_to_finalize = ready_end;

        let keep_from = self.next_to_finalize.saturating_sub(self.win_radius);
        if keep_from > 0 {
            self.window.drain(..keep_from);
            self.next_to_finalize -= keep_from;
        }
        Ok(())
    }

    fn finish(mut self) -> Result<Pass1Result> {
        self.drain_ready(true)?;
        self.window.clear();
        let n = self.alpha_maps.len();
        let ring_labs = smooth_ring_lab_sequence(&self.raw_rings, self.cfg.color_ema_radius);
        let mean_edited_fraction = if n > 0 {
            self.edited_frac_sum / n as f64
        } else {
            0.0
        };
        Ok(Pass1Result {
            alpha_maps: self.alpha_maps,
            drift_maps: self.drift_maps,
            grades: self.grades,
            ring_labs,
            stats: self.stats,
            mean_edited_fraction,
        })
    }
}

struct ClipBypassSummary {
    bypass_reason: Option<String>,
    median_changed_fraction: f64,
    median_still_fraction: f64,
    median_global_lab_shift: f64,
    median_global_chroma_shift: f64,
    median_still_half_residual_de: f64,
    median_edge_corr: f64,
}

fn evaluate_clip_bypass(
    stats: &[FrameStats],
    mean_edited_fraction: f64,
    cfg: &VideoCompositeConfig,
) -> ClipBypassSummary {
    let changed: Vec<f64> = stats.iter().map(|s| s.changed_fraction).collect();
    let still: Vec<f64> = stats.iter().map(|s| s.still_fraction).collect();
    let active_stats: Vec<&FrameStats> = stats.iter().filter(|s| !s.skipped_by_dit).collect();

    let med_changed = median_f64(&changed);
    let med_still = median_f64(&still);
    let (
        med_still_half,
        med_global_de,
        med_global_chroma,
        med_edge_corr,
        med_src_energy,
        med_still_edge_corr,
        med_still_energy,
    ) = if active_stats.is_empty() {
        (0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0)
    } else {
        let still_half: Vec<f64> = active_stats.iter().map(|s| s.still_half_mean_de).collect();
        let global_de: Vec<f64> = active_stats.iter().map(|s| s.global_lab_shift_de).collect();
        let global_chroma: Vec<f64> = active_stats.iter().map(|s| s.global_chroma_shift).collect();
        let edge_corrs: Vec<f64> = active_stats.iter().map(|s| s.edge_corr).collect();
        let src_energies: Vec<f64> = active_stats.iter().map(|s| s.src_edge_energy).collect();
        let still_edge_corrs: Vec<f64> = active_stats.iter().map(|s| s.still_edge_corr).collect();
        let still_energies: Vec<f64> = active_stats.iter().map(|s| s.still_edge_energy).collect();
        (
            median_f64(&still_half),
            median_f64(&global_de),
            median_f64(&global_chroma),
            median_f64(&edge_corrs),
            median_f64(&src_energies),
            median_f64(&still_edge_corrs),
            median_f64(&still_energies),
        )
    };

    let bypass_reason = if !cfg.auto_bypass {
        None
    } else if med_changed > cfg.global_changed_fraction || mean_edited_fraction > cfg.max_edited_matte_fraction {
        Some("most of the picture changed".to_owned())
    } else if med_still < cfg.min_still_fraction {
        Some("too little of the picture stayed as it was".to_owned())
    } else if med_global_de > cfg.global_relight_delta_e
        || med_global_chroma > cfg.global_relight_chroma
        || med_still_half > cfg.max_still_half_residual_de
    {
        Some("the light or colour of the whole picture changed".to_owned())
    } else if med_src_energy > 0.015
        && med_edge_corr < cfg.min_edge_corr
        && (med_changed > 0.30
            || (med_still_energy > 0.015 && med_still_edge_corr < cfg.min_edge_corr))
    {
        Some("the camera or the framing changed".to_owned())
    } else {
        None
    };

    ClipBypassSummary {
        bypass_reason,
        median_changed_fraction: med_changed,
        median_still_fraction: med_still,
        median_global_lab_shift: med_global_de,
        median_global_chroma_shift: med_global_chroma,
        median_still_half_residual_de: med_still_half,
        median_edge_corr: med_edge_corr,
    }
}

// ============================================================================
// Pass 2 Native-Resolution Per-Frame Composite Kernel
// ============================================================================

struct BilinearAxisLut {
    i0: Vec<usize>,
    i1: Vec<usize>,
    w: Vec<f32>,
}

impl BilinearAxisLut {
    fn new(src_len: usize, dst_len: usize) -> Self {
        let mut i0 = Vec::with_capacity(dst_len);
        let mut i1 = Vec::with_capacity(dst_len);
        let mut w = Vec::with_capacity(dst_len);
        let scale = src_len as f64 / dst_len as f64;
        let max_f = (src_len - 1) as f64;
        for d in 0..dst_len {
            let f = (((d as f64 + 0.5) * scale) - 0.5).clamp(0.0, max_f);
            let a = f.floor() as usize;
            let b = (a + 1).min(src_len - 1);
            i0.push(a);
            i1.push(b);
            w.push((f - a as f64) as f32);
        }
        Self { i0, i1, w }
    }
}

struct CompositeLuts {
    x_lut: BilinearAxisLut,
    y_lut: BilinearAxisLut,
}

impl CompositeLuts {
    fn new(geom: &CompositeGeometry) -> Self {
        let r = geom.region;
        Self {
            x_lut: BilinearAxisLut::new(geom.mw, r.width),
            y_lut: BilinearAxisLut::new(geom.mh, r.height),
        }
    }
}

/// Reusable per-worker scratch buffers for ROI-only Lanczos-3 compositing (zero per-frame allocs).
#[derive(Default)]
struct RoiCompositeScratch {
    horiz: Vec<f64>,
    gen_roi: Vec<u8>,
}

/// Find tight inclusive `(min_mx, max_mx, min_my, max_my)` bounding box of non-zero alpha entries
/// on the `(mw, mh)` measurement grid, or `None` if the frame is 100% untouched (`alpha == 0`).
fn active_alpha_bounds(
    alpha_small: &[u8],
    mw: usize,
    mh: usize,
) -> Option<(usize, usize, usize, usize)> {
    let mut min_mx = mw;
    let mut max_mx = 0usize;
    let mut min_my = mh;
    let mut max_my = 0usize;
    let mut any = false;
    for my in 0..mh {
        let row = &alpha_small[my * mw..(my + 1) * mw];
        if let Some(first_x) = row.iter().position(|&v| v != 0) {
            let last_x = row.iter().rposition(|&v| v != 0).expect("first_x exists");
            if !any {
                min_my = my;
                any = true;
            }
            max_my = my;
            min_mx = min_mx.min(first_x);
            max_mx = max_mx.max(last_x);
        }
    }
    any.then_some((min_mx, max_mx, min_my, max_my))
}

#[inline]
fn copy_orig_to_out(
    orig_rgb: &[u8],
    src_w: usize,
    out_w: usize,
    out_h: usize,
    out_rgb: &mut [u8],
) {
    let out_row_bytes = out_w * 3;
    if out_w == src_w {
        out_rgb.copy_from_slice(&orig_rgb[..out_h * out_row_bytes]);
    } else {
        let src_row_bytes = src_w * 3;
        for y in 0..out_h {
            out_rgb[y * out_row_bytes..(y + 1) * out_row_bytes]
                .copy_from_slice(&orig_rgb[y * src_row_bytes..y * src_row_bytes + out_row_bytes]);
        }
    }
}

/// Composite one native-resolution RGB8 frame (`out_w <= src_w, out_h <= src_h`) using ROI-only
/// separable Lanczos-3 upscaling and fast bulk `copy_from_slice` on untouched (`α == 0.0`) pixels.
///
/// - When `lanczos_plan` is `Some(plan)`, `gen_rgb` is at native generated dims `(geom.gen_w, geom.gen_h)`
///   and ONLY the tight active `α > 0` bounding box (plus any 3-px inward border needed for
///   `CoverCrop` edge extension) is Lanczos-3 resampled into `scratch.gen_roi` — bit-for-bit
///   identical to upscaling the entire frame with `resize_lanczos3_rgb8`.
/// - When `lanczos_plan` is `None`, `gen_rgb` is already at `(geom.region.width, geom.region.height)`.
/// - When `alpha_small` is all-zero, copies `orig_rgb` verbatim in a single `copy_from_slice`
///   with zero Lanczos or CIE-Lab work.
#[allow(clippy::too_many_arguments)]
fn composite_single_frame_native_roi(
    orig_rgb: &[u8],
    gen_rgb: &[u8],
    alpha_small: &[u8],
    drift_small: &[[u8; 5]],
    grade: FrameGrade,
    lab_shift: Option<[f32; 3]>,
    geom: &CompositeGeometry,
    luts: &CompositeLuts,
    lanczos_plan: Option<&Lanczos3Plan>,
    out_w: usize,
    out_h: usize,
    out_rgb: &mut [u8],
    scratch: &mut RoiCompositeScratch,
    parallel_roi_resize: bool,
) -> Result<()> {
    // 1. Bulk-copy 100% of untouched native pixels up front (single SIMD memcpy when out_w == src_w).
    copy_orig_to_out(orig_rgb, geom.src_w, out_w, out_h, out_rgb);

    // 2. All-zero-alpha fast path: zero Lanczos, zero Lab, zero per-pixel loop.
    let Some((min_mx, max_mx, min_my, max_my)) = active_alpha_bounds(alpha_small, geom.mw, geom.mh)
    else {
        return Ok(());
    };

    let r = geom.region;
    let rx0 = luts.x_lut.i1.partition_point(|&i1| i1 < min_mx);
    let rx1 = luts.x_lut.i0.partition_point(|&i0| i0 <= max_mx);
    let ry0 = luts.y_lut.i1.partition_point(|&i1| i1 < min_my);
    let ry1 = luts.y_lut.i0.partition_point(|&i0| i0 <= max_my);
    if rx0 >= rx1 || ry0 >= ry1 {
        return Ok(());
    }

    let rx_end = r.x + r.width;
    let ry_end = r.y + r.height;
    let touches_top = ry0 == 0 && r.y > 0;
    let touches_bottom = ry1 == r.height && ry_end < out_h;
    let touches_left = rx0 == 0 && r.x > 0;
    let touches_right = rx1 == r.width && rx_end < out_w;

    let out_y0 = if touches_top { 0 } else { (r.y + ry0).min(out_h) };
    let out_y1 = if touches_bottom { out_h } else { (r.y + ry1).min(out_h) };
    let out_x0 = if touches_left { 0 } else { (r.x + rx0).min(out_w) };
    let out_x1 = if touches_right { out_w } else { (r.x + rx1).min(out_w) };
    if out_x0 >= out_x1 || out_y0 >= out_y1 {
        return Ok(());
    }

    // Expand the Lanczos ROI inward by up to 3 px along any active CoverCrop border so the
    // 3-pixel edge-normal average reads exact Lanczos-upscaled interior border pixels.
    let gen_ry0 = if touches_bottom {
        ry0.min(r.height.saturating_sub(3))
    } else {
        ry0
    };
    let gen_ry1 = if touches_top {
        ry1.max(3.min(r.height))
    } else {
        ry1
    };
    let gen_rx0 = if touches_right {
        rx0.min(r.width.saturating_sub(3))
    } else {
        rx0
    };
    let gen_rx1 = if touches_left {
        rx1.max(3.min(r.width))
    } else {
        rx1
    };

    let (gen_buf, gen_x_off, gen_y_off, gen_stride_w): (&[u8], usize, usize, usize) =
        if let Some(plan) = lanczos_plan {
            let gen_roi = CropRegion {
                x: gen_rx0,
                y: gen_ry0,
                width: gen_rx1 - gen_rx0,
                height: gen_ry1 - gen_ry0,
            };
            if parallel_roi_resize {
                plan.resize_roi_rgb8_par_into(
                    gen_rgb,
                    gen_roi,
                    RoundingMode::HalfAwayFromZero,
                    &mut scratch.horiz,
                    &mut scratch.gen_roi,
                )?;
            } else {
                plan.resize_roi_rgb8_into(
                    gen_rgb,
                    gen_roi,
                    RoundingMode::HalfAwayFromZero,
                    &mut scratch.horiz,
                    &mut scratch.gen_roi,
                )?;
            }
            (&scratch.gen_roi, gen_roi.x, gen_roi.y, gen_roi.width)
        } else {
            (gen_rgb, 0, 0, r.width)
        };

    let src_row_bytes = geom.src_w * 3;
    let out_row_bytes = out_w * 3;
    let gen_row_bytes = gen_stride_w * 3;
    let mw = geom.mw;

    let srgb_lin = srgb_u8_to_linear_lut();
    let gen_lin_luts = grade.build_linear_luts();
    let identity_color = grade.is_near_identity() && lab_shift.is_none();
    let inv_255 = 1.0_f32 / 255.0_f32;


    let max_rx = r.width - 1;
    let max_ry = r.height - 1;

    for y in out_y0..out_y1 {
        let in_y = y >= r.y && y < ry_end;
        let ry = y.saturating_sub(r.y).min(max_ry);
        let my0 = luts.y_lut.i0[ry];
        let my1 = luts.y_lut.i1[ry];
        let a_row0 = &alpha_small[my0 * mw..(my0 + 1) * mw];
        let a_row1 = &alpha_small[my1 * mw..(my1 + 1) * mw];

        // Fast row skip for empty gaps inside a non-convex active bounding box.
        if a_row0[min_mx..=max_mx].iter().all(|&v| v == 0)
            && a_row1[min_mx..=max_mx].iter().all(|&v| v == 0)
        {
            continue;
        }

        let wy = luts.y_lut.w[ry];
        let orig_row = &orig_rgb[y * src_row_bytes..y * src_row_bytes + out_row_bytes];
        let out_row = &mut out_rgb[y * out_row_bytes..(y + 1) * out_row_bytes];
        let gen_row =
            &gen_buf[(ry - gen_y_off) * gen_row_bytes..(ry - gen_y_off + 1) * gen_row_bytes];
        let (sy_start, sy_end) = if y < r.y {
            (0usize, 3usize.min(r.height))
        } else if y >= ry_end {
            (r.height.saturating_sub(3), r.height)
        } else {
            (ry, ry + 1)
        };

        for x in out_x0..out_x1 {
            let rx = x.saturating_sub(r.x).min(max_rx);
            let mx0 = luts.x_lut.i0[rx];
            let mx1 = luts.x_lut.i1[rx];
            let a00 = a_row0[mx0];
            let a01 = a_row0[mx1];
            let a10 = a_row1[mx0];
            let a11 = a_row1[mx1];

            // Untouched pixels already contain bit-exact native `orig_row` from `copy_orig_to_out`.
            if (a00 | a01 | a10 | a11) == 0 {
                continue;
            }

            let wx = luts.x_lut.w[rx];
            let top = f32::from(a00) + (f32::from(a01) - f32::from(a00)) * wx;
            let bot = f32::from(a10) + (f32::from(a11) - f32::from(a10)) * wx;
            let alpha = ((top + (bot - top) * wy) * inv_255).clamp(0.0, 1.0);
            if alpha <= 0.0 {
                continue;
            }

            let op = x * 3;
            let in_x = x >= r.x && x < rx_end;
            let corners = [my0 * mw + mx0, my0 * mw + mx1, my1 * mw + mx0, my1 * mw + mx1];
            let has_drift = !identity_color && corners.iter().any(|&i| drift_small[i][1] > 0);
            // The model's own colour in linear light, and the same without the grade's part of the drift.
            let (mut gen_lin, graded) = if in_x && in_y {
                let gp = (rx - gen_x_off) * 3;
                let px = [gen_row[gp], gen_row[gp + 1], gen_row[gp + 2]];
                if alpha >= 1.0 && !has_drift {
                    out_row[op..op + 3].copy_from_slice(&px);
                    continue;
                }
                (px.map(|v| srgb_lin[usize::from(v)]), std::array::from_fn(|c| gen_lin_luts[c][usize::from(px[c])]))
            } else {
                // Outer CoverCrop strip where an edited subject crosses the crop boundary:
                // average 2–3 innermost border pixels along the edge normal in linear light
                // so replaced-subject pixels never bleed out and 1 px noise never streaks.
                let (sx_start, sx_end) = if x < r.x {
                    (0usize, 3usize.min(r.width))
                } else if x >= rx_end {
                    (r.width.saturating_sub(3), r.width)
                } else {
                    (rx, rx + 1)
                };
                let (mut own, mut graded) = ([0.0_f32; 3], [0.0_f32; 3]);
                let mut cnt = 0usize;
                for sy in sy_start..sy_end {
                    let row_base = (sy - gen_y_off) * gen_row_bytes;
                    for sx in sx_start..sx_end {
                        let gp = row_base + (sx - gen_x_off) * 3;
                        for c in 0..3 {
                            own[c] += srgb_lin[usize::from(gen_buf[gp + c])];
                            graded[c] += gen_lin_luts[c][usize::from(gen_buf[gp + c])];
                        }
                        cnt += 1;
                    }
                }
                let inv_cnt = 1.0 / (cnt.max(1) as f32);
                (own.map(|v| v * inv_cnt), graded.map(|v| v * inv_cnt))
            };

            // The drift goes out of what is still the source's and of the ground that goes on from it. What was painted anew keeps
            // the model's colour: it's the one that was asked for.
            if has_drift {
                let here = |k: usize| {
                    let [v00, v01, v10, v11] = corners.map(|i| f32::from(drift_small[i][k]));
                    let (top, bot) = (v00 + (v01 - v00) * wx, v10 + (v11 - v10) * wx);
                    top + (bot - top) * wy
                };
                let mut without = linear_rgb_to_lab(graded);
                let (mut part, asked) = (here(0) * inv_255, here(1) * inv_255);
                let beside = [here(2) / 2.55, here(3) - 128.0, here(4) - 128.0];
                let like_beside = if asked > part { fades(apart(without, beside), SAME_DELTA_E, VIDEO_COMPOSITE_CHANGED_DELTA_E) } else { 0.0 };
                if let Some(shift) = lab_shift {
                    for c in 0..3 { without[c] += shift[c]; }
                }
                if asked > part {
                    let source = linear_rgb_to_lab(std::array::from_fn(|c| srgb_lin[usize::from(orig_row[op + c])]));
                    let still_its = fades(apart(without, source), VIDEO_COMPOSITE_CHANGED_DELTA_E, OWN_COLOUR_DELTA_E);
                    part = part.max(asked * still_its.max(like_beside));
                }
                if part >= 1.0 {
                    gen_lin = lab_to_linear_rgb(without);
                } else if part > 0.0 {
                    let own = linear_rgb_to_lab(gen_lin);
                    gen_lin = lab_to_linear_rgb(std::array::from_fn(|c| own[c] + (without[c] - own[c]) * part));
                }
            }

            let out_lin = if alpha >= 1.0 {
                gen_lin
            } else {
                let inv = 1.0 - alpha;
                [
                    gen_lin[0] * alpha + srgb_lin[usize::from(orig_row[op])] * inv,
                    gen_lin[1] * alpha + srgb_lin[usize::from(orig_row[op + 1])] * inv,
                    gen_lin[2] * alpha + srgb_lin[usize::from(orig_row[op + 2])] * inv,
                ]
            };
            out_row[op] = linear_to_srgb_u8(out_lin[0]);
            out_row[op + 1] = linear_to_srgb_u8(out_lin[1]);
            out_row[op + 2] = linear_to_srgb_u8(out_lin[2]);
        }
    }
    Ok(())
}

fn mean_ring_lab_shift(ring_labs: &[Option<[f32; 3]>]) -> [f32; 3] {
    let mut cnt = 0usize;
    let (mut sl, mut sa, mut sb) = (0.0_f64, 0.0_f64, 0.0_f64);
    for entry in ring_labs.iter().flatten() {
        sl += f64::from(entry[0]);
        sa += f64::from(entry[1]);
        sb += f64::from(entry[2]);
        cnt += 1;
    }
    if cnt == 0 {
        [0.0, 0.0, 0.0]
    } else {
        let inv = 1.0 / cnt as f64;
        [(sl * inv) as f32, (sa * inv) as f32, (sb * inv) as f32]
    }
}

// ============================================================================
// Public Pure-Rust In-Memory & Streaming APIs (No FFmpeg Required)
// ============================================================================

/// Composite an in-memory sequence of native-resolution RGB8 source frames and generated RGB8
/// frames (which may be at a different resolution such as 768p over 1080p).
///
/// Returns `(None, report)` when `cfg.auto_bypass == true` and a global-edit / relight / framing
/// guard bypassed compositing (the caller should keep `gen_frames` untouched). Otherwise returns
/// `(Some(composited_native_frames), report)` at exact `orig_dims`.
pub fn composite_video_rgb8_frames(
    orig_frames: &[&[u8]],
    orig_dims: (u32, u32),
    gen_frames: &[&[u8]],
    gen_dims: (u32, u32),
    cfg: &VideoCompositeConfig,
) -> Result<(Option<Vec<Vec<u8>>>, VideoCompositeReport)> {
    composite_video_rgb8_frames_with_dit_mask(orig_frames, orig_dims, gen_frames, gen_dims, cfg, None)
}

/// Variant of [`composite_video_rgb8_frames`] accepting an optional 3D latent active spacetime
/// mask (`M_dit(t, y, x)`, `cr-768`, [`DitActiveSpacetimeMask`]).
pub fn composite_video_rgb8_frames_with_dit_mask(
    orig_frames: &[&[u8]],
    orig_dims: (u32, u32),
    gen_frames: &[&[u8]],
    gen_dims: (u32, u32),
    cfg: &VideoCompositeConfig,
    dit_mask: Option<&DitActiveSpacetimeMask>,
) -> Result<(Option<Vec<Vec<u8>>>, VideoCompositeReport)> {
    let started = Instant::now();
    if orig_frames.len() != gen_frames.len() {
        return Err(MediaError::Geometry(format!(
            "video composite frame count mismatch: orig={} vs gen={}",
            orig_frames.len(),
            gen_frames.len()
        )));
    }
    let geom = resolve_geometry(orig_dims, gen_dims, cfg)?;
    let num_frames = orig_frames.len();
    let orig_frame_bytes = geom
        .src_w
        .checked_mul(geom.src_h)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| MediaError::Geometry("orig RGB8 frame byte size overflow".into()))?;
    let gen_frame_bytes = geom
        .gen_w
        .checked_mul(geom.gen_h)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| MediaError::Geometry("gen RGB8 frame byte size overflow".into()))?;
    for (idx, (of, gf)) in orig_frames.iter().zip(gen_frames.iter()).enumerate() {
        if of.len() != orig_frame_bytes {
            return Err(MediaError::Geometry(format!(
                "orig frame {idx} len {} != {} ({}x{}x3)",
                of.len(),
                orig_frame_bytes,
                geom.src_w,
                geom.src_h
            )));
        }
        if gf.len() != gen_frame_bytes {
            return Err(MediaError::Geometry(format!(
                "gen frame {idx} len {} != {} ({}x{}x3)",
                gf.len(),
                gen_frame_bytes,
                geom.gen_w,
                geom.gen_h
            )));
        }
    }

    if num_frames == 0 {
        return Ok((
            None,
            VideoCompositeReport {
                bypassed: true,
                bypass_reason: Some("empty video clip".into()),
                frames_processed: 0,
                input_src_dims: orig_dims,
                input_gen_dims: gen_dims,
                output_dims: gen_dims,
                measure_dims: (geom.mw, geom.mh),
                active_region: geom.region,
                mean_edited_fraction: 0.0,
                median_changed_fraction: 0.0,
                median_still_fraction: 0.0,
                median_global_lab_shift: 0.0,
                median_global_chroma_shift: 0.0,
                median_still_half_residual_de: 0.0,
                median_edge_corr: 0.0,
                mean_ring_lab_shift: [0.0; 3],
                peak_frame_chunk_bytes: 0,
                elapsed_ms: started.elapsed().as_millis() as u64,
            },
        ));
    }

    if let Some(reason) = check_pre_guards(&geom, cfg) {
        return Ok((
            None,
            VideoCompositeReport {
                bypassed: true,
                bypass_reason: Some(reason),
                frames_processed: num_frames,
                input_src_dims: orig_dims,
                input_gen_dims: gen_dims,
                output_dims: gen_dims,
                measure_dims: (geom.mw, geom.mh),
                active_region: geom.region,
                mean_edited_fraction: 0.0,
                median_changed_fraction: 0.0,
                median_still_fraction: 0.0,
                median_global_lab_shift: 0.0,
                median_global_chroma_shift: 0.0,
                median_still_half_residual_de: 0.0,
                median_edge_corr: 0.0,
                mean_ring_lab_shift: [0.0; 3],
                peak_frame_chunk_bytes: 0,
                elapsed_ms: started.elapsed().as_millis() as u64,
            },
        ));
    }

    // Pass 1: sliding-window measurement analysis in bounded batches.
    let mut pass1 = Pass1Runner::new(geom.mw, geom.mh, *cfg, dit_mask);
    for chunk_start in (0..num_frames).step_by(PASS1_BATCH_FRAMES) {
        let chunk_end = (chunk_start + PASS1_BATCH_FRAMES).min(num_frames);
        let batch: Result<Vec<(Vec<u8>, Vec<u8>)>> = (chunk_start..chunk_end)
            .into_par_iter()
            .map(|t| {
                let om = downsample_rgb8_to_measurement(
                    orig_frames[t],
                    geom.src_w,
                    geom.src_h,
                    Some(geom.region),
                    geom.mw,
                    geom.mh,
                )?;
                let gm = downsample_rgb8_to_measurement(
                    gen_frames[t],
                    geom.gen_w,
                    geom.gen_h,
                    None,
                    geom.mw,
                    geom.mh,
                )?;
                Ok((om, gm))
            })
            .collect();
        pass1.push_measurement_batch(batch?)?;
    }
    let p1 = pass1.finish()?;
    let bypass = evaluate_clip_bypass(&p1.stats, p1.mean_edited_fraction, cfg);
    if let Some(reason) = bypass.bypass_reason {
        return Ok((
            None,
            VideoCompositeReport {
                bypassed: true,
                bypass_reason: Some(reason),
                frames_processed: num_frames,
                input_src_dims: orig_dims,
                input_gen_dims: gen_dims,
                output_dims: gen_dims,
                measure_dims: (geom.mw, geom.mh),
                active_region: geom.region,
                mean_edited_fraction: 0.0,
                median_changed_fraction: bypass.median_changed_fraction,
                median_still_fraction: bypass.median_still_fraction,
                median_global_lab_shift: bypass.median_global_lab_shift,
                median_global_chroma_shift: bypass.median_global_chroma_shift,
                median_still_half_residual_de: bypass.median_still_half_residual_de,
                median_edge_corr: bypass.median_edge_corr,
                mean_ring_lab_shift: [0.0; 3],
                peak_frame_chunk_bytes: 0,
                elapsed_ms: started.elapsed().as_millis() as u64,
            },
        ));
    }

    // Pass 2: bounded-chunk ROI-only Lanczos-3 native-resolution composite.
    let luts = CompositeLuts::new(&geom);
    let chunk_frames = choose_composite_chunk_frames(orig_frame_bytes, cfg.max_chunk_bytes);
    let peak_frame_chunk_bytes = chunk_frames.min(num_frames) * orig_frame_bytes;
    let lanczos_plan = (geom.gen_w != geom.region.width || geom.gen_h != geom.region.height)
        .then(|| Lanczos3Plan::new(geom.gen_w, geom.gen_h, geom.region.width, geom.region.height))
        .transpose()?;

    let mut out_frames = Vec::with_capacity(num_frames);
    for chunk_start in (0..num_frames).step_by(chunk_frames) {
        let chunk_end = (chunk_start + chunk_frames).min(num_frames);
        let chunk_len = chunk_end - chunk_start;
        let parallel_roi = chunk_len == 1;
        let chunk_out: Result<Vec<Vec<u8>>> = (chunk_start..chunk_end)
            .into_par_iter()
            .map_init(RoiCompositeScratch::default, |scratch, t| {
                let mut dst = vec![0u8; orig_frame_bytes];
                composite_single_frame_native_roi(
                    orig_frames[t],
                    gen_frames[t],
                    &p1.alpha_maps[t],
                    &p1.drift_maps[t],
                    p1.grades[t],
                    p1.ring_labs[t],
                    &geom,
                    &luts,
                    lanczos_plan.as_ref(),
                    geom.src_w,
                    geom.src_h,
                    &mut dst,
                    scratch,
                    parallel_roi,
                )?;
                Ok(dst)
            })
            .collect();
        out_frames.extend(chunk_out?);
    }

    let report = VideoCompositeReport {
        bypassed: false,
        bypass_reason: None,
        frames_processed: num_frames,
        input_src_dims: orig_dims,
        input_gen_dims: gen_dims,
        output_dims: orig_dims,
        measure_dims: (geom.mw, geom.mh),
        active_region: geom.region,
        mean_edited_fraction: p1.mean_edited_fraction,
        median_changed_fraction: bypass.median_changed_fraction,
        median_still_fraction: bypass.median_still_fraction,
        median_global_lab_shift: bypass.median_global_lab_shift,
        median_global_chroma_shift: bypass.median_global_chroma_shift,
        median_still_half_residual_de: bypass.median_still_half_residual_de,
        median_edge_corr: bypass.median_edge_corr,
        mean_ring_lab_shift: mean_ring_lab_shift(&p1.ring_labs),
        peak_frame_chunk_bytes,
        elapsed_ms: started.elapsed().as_millis() as u64,
    };
    Ok((Some(out_frames), report))
}

// ============================================================================
// Streaming Bounded-Memory MP4 File-to-File & Single-Pass Compositors (`feature = "ffmpeg"`)
// ============================================================================

#[cfg(feature = "ffmpeg")]
fn check_pre_guards_with_probe(
    geom: &CompositeGeometry,
    orig_probe: &Mp4Probe,
    cfg: &VideoCompositeConfig,
) -> Option<String> {
    if !cfg.auto_bypass {
        return None;
    }
    if orig_probe.is_hdr() {
        return Some("the source video uses HDR colorimetry".into());
    }
    check_pre_guards(geom, cfg)
}

/// On-the-fly source-frame clock matching `crate::video::frames_shown` for arbitrary tick counts.
#[cfg(feature = "ffmpeg")]
#[derive(Clone)]
struct StreamingSourceClock {
    times: Vec<f64>,
    half_frame: f64,
    target_fps: f64,
    from_s: f64,
}

#[cfg(feature = "ffmpeg")]
impl StreamingSourceClock {
    fn new(times: Vec<f64>, src_fps: f64, target_fps: f64, from_s: f64) -> Self {
        let half_frame = if src_fps.is_finite() && src_fps > 0.0 {
            0.5 / src_fps
        } else {
            0.0
        };
        Self {
            times,
            half_frame,
            target_fps,
            from_s,
        }
    }

    #[inline]
    fn src_index_for_tick(&self, tick: usize) -> Option<usize> {
        if self.times.is_empty() {
            return None;
        }
        let until = self.from_s + tick as f64 / self.target_fps + self.half_frame + 2e-5;
        Some(self.times.partition_point(|&time| time <= until).saturating_sub(1))
    }
}

#[cfg(feature = "ffmpeg")]
struct ResampledSourceStream {
    reader: Mp4FrameStreamReader,
    clock: StreamingSourceClock,
    current_src_idx: Option<usize>,
    read_buf: Vec<u8>,
    cached_frame: Option<Arc<Vec<u8>>>,
    eof: bool,
}

#[cfg(feature = "ffmpeg")]
impl ResampledSourceStream {
    fn new(reader: Mp4FrameStreamReader, clock: StreamingSourceClock) -> Self {
        Self {
            reader,
            clock,
            current_src_idx: None,
            read_buf: Vec::new(),
            cached_frame: None,
            eof: false,
        }
    }

    fn advance_to_tick(&mut self, tick: usize) -> Result<bool> {
        let Some(want) = self.clock.src_index_for_tick(tick) else {
            return Ok(false);
        };
        let mut advanced = false;
        while !self.eof && self.current_src_idx.is_none_or(|cur| cur < want) {
            if self.reader.read_next_frame_into(&mut self.read_buf)? {
                self.current_src_idx = Some(self.current_src_idx.map_or(0, |c| c + 1));
                advanced = true;
            } else {
                self.eof = true;
                break;
            }
        }
        // Catch truncated or corrupted source streams that hit EOF well before the packet
        // timestamps declared in the container header (allowing a 1-frame edit-list slack).
        if self.eof && self.current_src_idx.is_none_or(|cur| cur + 1 < want) {
            let decoded = self.current_src_idx.map_or(0, |c| c + 1);
            return Err(MediaError::Runtime(format!(
                "source video ended early after {decoded} frames (needed frame {})",
                want + 1
            )));
        }
        if advanced {
            if let Some(cached) = self.cached_frame.as_mut().and_then(Arc::get_mut) {
                std::mem::swap(cached, &mut self.read_buf);
            } else {
                let cap = self.read_buf.len();
                let frame = std::mem::replace(&mut self.read_buf, Vec::with_capacity(cap));
                self.cached_frame = Some(Arc::new(frame));
            }
        }
        Ok(self.cached_frame.is_some())
    }

    /// Zero-copy shared handle to the source frame aligned with output tick `tick`.
    fn read_arc_for_tick(&mut self, tick: usize) -> Result<Option<Arc<Vec<u8>>>> {
        if self.advance_to_tick(tick)? {
            Ok(self.cached_frame.clone())
        } else {
            Ok(None)
        }
    }
}

// ============================================================================
// Single-Pass Overlapped Streaming Video Compositor (`cr-738`)
// ============================================================================

/// Configuration for [`StreamingVideoCompositor`], which overlaps Pass-1 sliding-window analysis,
/// ROI-only Lanczos-3 compositing, and final `libx264` MP4 encoding concurrently with GPU VAE
/// frame decoding (zero intermediate CRF 8 MP4 and single-pass `orig` decode).
#[cfg(feature = "ffmpeg")]
#[derive(Debug, Clone)]
pub struct StreamingCompositeConfig {
    /// Native-resolution original source video plate.
    pub orig_video_path: PathBuf,
    /// Generated video frame dimensions `(width, height)`.
    pub gen_dims: (u32, u32),
    /// Generated video frame rate (fps).
    pub gen_fps: f64,
    /// Destination path for the composited native-resolution MP4 when `!report.bypassed`.
    pub composited_out_path: PathBuf,
    /// Destination path for the uncomposited `for_keeping()` MP4 when `report.bypassed` or when
    /// compositing falls back after a source-decode or composited-writer failure.
    pub bypass_out_path: PathBuf,
    /// Compositing algorithm parameters (`auto()` vs `forced()`, thresholds, alignment, etc.).
    pub composite: VideoCompositeConfig,
    /// When `true`, sets `composite.source_alignment` via [`recommended_source_alignment`] from
    /// the probed `orig_video_path` dimensions and `gen_dims` without a redundant `ffprobe`.
    pub auto_source_alignment: bool,
    /// Base [`Mp4StreamWriterConfig`] (`for_keeping()`, fps, color range, audio config, metadata)
    /// used both for `bypass_out_path` and as the template for `composited_out_path`.
    pub writer_template: Mp4StreamWriterConfig,
}

/// Completed delivery returned by [`StreamingVideoCompositor::finish`].
#[cfg(feature = "ffmpeg")]
#[derive(Debug, Clone)]
pub struct StreamingCompositeOutput {
    /// Delivered MP4 path (`composited_out_path` when `!report.bypassed`, else `bypass_out_path`).
    pub output_path: PathBuf,
    /// Summary report matching [`composite_video_rgb8_frames`]'s metrics and bypass decisions.
    pub report: VideoCompositeReport,
    /// Exact number of video frames written to `output_path`.
    pub frames_written: usize,
    /// Set when compositing fell back to the compact `for_keeping()` H3 MP4 after a source-decode
    /// or composited-writer error in either `Auto` or `On` mode.
    pub source_error: Option<String>,
}

#[cfg(feature = "ffmpeg")]
struct UnfinishedPath(Option<PathBuf>);

#[cfg(feature = "ffmpeg")]
impl UnfinishedPath {
    fn new(path: PathBuf) -> Self {
        Self(Some(path))
    }

    fn disarm(&mut self) {
        self.0 = None;
    }

    fn remove_now(&mut self) {
        if let Some(path) = self.0.take() {
            let _ = std::fs::remove_file(path);
        }
    }
}

#[cfg(feature = "ffmpeg")]
impl Drop for UnfinishedPath {
    fn drop(&mut self) {
        self.remove_now();
    }
}

/// Internal sink receiving pre-encode composited native RGB8 chunks from the streaming worker
/// (backed by [`Mp4StreamWriter`] in production and an in-memory frame collector in parity tests).
#[cfg(feature = "ffmpeg")]
trait CompositedChunkSink {
    fn push_chunk(&mut self, rgb8: Vec<u8>, frame_count: usize) -> Result<()>;
    fn finish_verified(self, expected_frames: usize) -> Result<usize>;
}

#[cfg(feature = "ffmpeg")]
impl CompositedChunkSink for Mp4StreamWriter {
    fn push_chunk(&mut self, rgb8: Vec<u8>, frame_count: usize) -> Result<()> {
        self.push_rgb8_chunk_owned(rgb8, frame_count)
    }

    fn finish_verified(self, expected_frames: usize) -> Result<usize> {
        Ok(Mp4StreamWriter::finish_verified(self, expected_frames)?.frames_written)
    }
}

#[cfg(feature = "ffmpeg")]
enum WorkerOutcome {
    Empty {
        report: VideoCompositeReport,
    },
    Composited {
        report: VideoCompositeReport,
        frames_written: usize,
    },
    Bypassed {
        report: VideoCompositeReport,
    },
}

#[cfg(feature = "ffmpeg")]
enum StreamingCompositorMode {
    PreBypassed {
        /// Dropped before `unfinished_bypass` so ffmpeg terminates before any partial file removal.
        writer: Option<Mp4StreamWriter>,
        unfinished_bypass: UnfinishedPath,
        bypass_out_path: PathBuf,
        orig_dims: (u32, u32),
        gen_dims: (u32, u32),
        geom: CompositeGeometry,
        bypass_reason: String,
        frames_pushed: usize,
        started: Instant,
    },
    Overlapped {
        /// Dropped first (after setting `cancelled` on abort) so the worker thread exits cleanly.
        chunk_tx: Option<SyncSender<(Vec<u8>, usize)>>,
        cancelled: Arc<AtomicBool>,
        worker: Option<JoinHandle<Result<WorkerOutcome>>>,
        unfinished_composited: UnfinishedPath,
        /// Compact `for_keeping()` H3 edit MP4 encoded concurrently alongside the live compositor
        /// (~10 MB for 15 s) so BOTH `Auto` and `On` modes always recover gracefully without raw
        /// RGB scratch files. Omitted (`None`) when `partial_decode` is active because zero-filled
        /// partial chunks cannot be delivered on bypass (caller runs full-frame fallback decode).
        fallback_writer: Option<Mp4StreamWriter>,
        fallback_error: Option<String>,
        unfinished_bypass: UnfinishedPath,
        partial_decode: bool,
        compositor_error: Option<String>,
        composited_out_path: PathBuf,
        bypass_out_path: PathBuf,
        orig_dims: (u32, u32),
        gen_dims: (u32, u32),
        geom: CompositeGeometry,
        frames_pushed: usize,
        started: Instant,
    },
}

/// Single-pass overlapped streaming video compositor (`cr-738`).
///
/// Accepts raw RGB8 generated frame chunks incrementally (e.g. directly as each GPU Video VAE
/// temporal window finishes decoding) and runs Pass-1 measurement analysis, ROI-only Lanczos-3
/// upscaling, linear-light CIE-Lab compositing, and final `libx264` MP4 encoding concurrently on
/// background CPU threads.
///
/// - **Exact sliding-window latency:** Emits frame `t` as soon as frame
///   `t + max(temporal_mask_radius, color_ema_radius) + color_ema_radius` (`t + 8` frames by
///   default) arrives, keeping at most `~10–16` native frames in RAM while producing pixel-identical
///   (exact `0` max abs diff pre-encode) composited RGB8 frames compared to 2-pass compositing.
/// - **Compact fallback MP4 (zero 1.1 GB raw scratch):** On pre-bypass (HDR / aspect / scale),
///   streams directly to `bypass_out_path` with zero compositor work. During overlapped compositing,
///   streams H3's 768p edit into a compact `for_keeping()` fallback MP4 alongside the compositor so
///   both `Auto` and `On` modes always deliver H3's finished MP4 if compositing bypasses at EOF,
///   source decoding ends early, or the composited writer fails.
#[cfg(feature = "ffmpeg")]
pub struct StreamingVideoCompositor {
    gen_frame_bytes: usize,
    estimated_host_ram_bytes: u64,
    mode: Option<StreamingCompositorMode>,
}

#[cfg(feature = "ffmpeg")]
impl StreamingVideoCompositor {
    /// Start a streaming video compositor session. Validates paths, probes `orig_video_path` once,
    /// evaluates fast pre-bypass gates (HDR / aspect / scale), and opens `orig` + writers on the
    /// calling thread (preserving `Sign::of_this_run()` liveness accounting).
    pub fn start(
        cfg: StreamingCompositeConfig,
        audio: Option<(&[f32], &[f32])>,
    ) -> Result<Self> {
        Self::start_with_dit_mask(cfg, audio, None, false)
    }

    /// Variant of [`Self::start`] accepting an optional 3D latent active spacetime mask
    /// (`M_dit(t, y, x)`, `cr-768`) and `partial_decode` flag (when `true`, omits the concurrent
    /// fallback MP4 writer during overlapped compositing so the caller triggers a clean full-frame
    /// VAE fallback decode if `Auto` bypasses or a source/writer error occurs).
    pub fn start_with_dit_mask(
        cfg: StreamingCompositeConfig,
        audio: Option<(&[f32], &[f32])>,
        dit_mask: Option<Arc<DitActiveSpacetimeMask>>,
        partial_decode: bool,
    ) -> Result<Self> {
        let started = Instant::now();
        validate_local_path_no_nul(&cfg.orig_video_path)?;
        validate_local_path_no_nul(&cfg.composited_out_path)?;
        validate_local_path_no_nul(&cfg.bypass_out_path)?;
        reject_if_symlink(&cfg.orig_video_path)?;
        reject_if_symlink(&cfg.composited_out_path)?;
        reject_if_symlink(&cfg.bypass_out_path)?;

        let orig_key = comparable_path_key(&cfg.orig_video_path)?;
        let comp_key = comparable_path_key(&cfg.composited_out_path)?;
        let bypass_key = comparable_path_key(&cfg.bypass_out_path)?;
        if comp_key == orig_key || bypass_key == orig_key {
            return Err(MediaError::Config(
                "streaming video composite cannot overwrite its source video".into(),
            ));
        }
        if comp_key == bypass_key {
            return Err(MediaError::Config(
                "streaming video composite requires distinct composited_out_path and bypass_out_path".into(),
            ));
        }
        if !cfg.gen_fps.is_finite() || cfg.gen_fps <= 0.0 {
            return Err(MediaError::Config(format!(
                "streaming video composite gen_fps ({}) must be finite and positive",
                cfg.gen_fps
            )));
        }

        let (gen_w, gen_h) = cfg.gen_dims;
        let gen_frame_bytes = (gen_w as usize)
            .checked_mul(gen_h as usize)
            .and_then(|p| p.checked_mul(3))
            .ok_or_else(|| MediaError::Geometry("gen RGB8 frame byte size overflow".into()))?;
        if gen_frame_bytes == 0 || !gen_w.is_multiple_of(2) || !gen_h.is_multiple_of(2) {
            return Err(MediaError::Geometry(format!(
                "streaming video composite requires positive even gen dims, got {gen_w}x{gen_h}"
            )));
        }

        let (orig_probe, orig_times) = Mp4Reader::probe_frame_times(&cfg.orig_video_path)?;
        let orig_dims = (orig_probe.width, orig_probe.height);
        let composite_cfg = if cfg.auto_source_alignment {
            VideoCompositeConfig {
                source_alignment: recommended_source_alignment(orig_dims, cfg.gen_dims),
                ..cfg.composite
            }
        } else {
            cfg.composite
        };
        let geom = resolve_geometry(orig_dims, cfg.gen_dims, &composite_cfg)?;

        let out_w = (orig_probe.width & !1).max(2);
        let out_h = (orig_probe.height & !1).max(2);
        if orig_probe.width < 2 || orig_probe.height < 2 {
            return Err(MediaError::Geometry(format!(
                "source video {}x{} too small for H.264 yuv420p composite",
                orig_probe.width, orig_probe.height
            )));
        }

        let mut bypass_writer_cfg = cfg.writer_template.clone();
        bypass_writer_cfg.output_path = cfg.bypass_out_path.clone();
        bypass_writer_cfg.width = gen_w;
        bypass_writer_cfg.height = gen_h;

        // Upfront fast-bypass check BEFORE spawning `orig` decoder or composited writer.
        let pre_bypass_reason = if orig_times.is_empty() {
            Some("there are no frames to compare".to_owned())
        } else {
            check_pre_guards_with_probe(&geom, &orig_probe, &composite_cfg)
        };
        if let Some(reason) = pre_bypass_reason {
            let estimated_host_ram_bytes =
                mp4_writer_bytes(gen_w as usize, gen_h as usize, 16) as u64;
            let writer = Mp4StreamWriter::start(bypass_writer_cfg, audio)?;
            return Ok(Self {
                gen_frame_bytes,
                estimated_host_ram_bytes,
                mode: Some(StreamingCompositorMode::PreBypassed {
                    writer: Some(writer),
                    unfinished_bypass: UnfinishedPath::new(cfg.bypass_out_path.clone()),
                    bypass_out_path: cfg.bypass_out_path,
                    orig_dims,
                    gen_dims: cfg.gen_dims,
                    geom,
                    bypass_reason: reason,
                    frames_pushed: 0,
                    started,
                }),
            });
        }

        let inherited_color_range = match orig_probe.color_range.as_deref() {
            Some("pc") => VideoColorRange::Full,
            _ => VideoColorRange::Limited,
        };
        let mut composited_writer_cfg = cfg.writer_template.clone();
        composited_writer_cfg.output_path = cfg.composited_out_path.clone();
        composited_writer_cfg.width = out_w;
        composited_writer_cfg.height = out_h;
        composited_writer_cfg.color_range = inherited_color_range;

        let orig_frame_bytes = geom
            .src_w
            .checked_mul(geom.src_h)
            .and_then(|p| p.checked_mul(3))
            .ok_or_else(|| {
                MediaError::Geometry("native source RGB8 frame byte size overflow".into())
            })?;
        let out_frame_bytes = (out_w as usize)
            .checked_mul(out_h as usize)
            .and_then(|p| p.checked_mul(3))
            .ok_or_else(|| {
                MediaError::Geometry("native output RGB8 frame byte size overflow".into())
            })?;
        let lanczos_plan = (geom.gen_w != geom.region.width || geom.gen_h != geom.region.height)
            .then(|| {
                Lanczos3Plan::new(
                    geom.gen_w,
                    geom.gen_h,
                    geom.region.width,
                    geom.region.height,
                )
            })
            .transpose()?;

        // Start the compact `for_keeping()` fallback MP4 writer on the calling thread unless
        // `partial_decode` is active (zero-filled partial frames are never delivered on bypass).
        let unfinished_bypass = UnfinishedPath::new(cfg.bypass_out_path.clone());
        let fallback_writer = if partial_decode {
            None
        } else {
            Some(Mp4StreamWriter::start(bypass_writer_cfg, audio)?)
        };

        let chunk_frames =
            choose_composite_chunk_frames(out_frame_bytes, composite_cfg.max_chunk_bytes);
        let gen_chunk_frames =
            choose_composite_chunk_frames(gen_frame_bytes, composite_cfg.max_chunk_bytes).min(16);
        let ingest_step = chunk_frames.clamp(1, 8);
        let win_radius = composite_cfg
            .temporal_mask_radius
            .max(composite_cfg.color_ema_radius);
        let ring_frames = win_radius
            .saturating_add(composite_cfg.color_ema_radius)
            .saturating_add(ingest_step);
        let fallback_writer_ram = if partial_decode {
            0
        } else {
            mp4_writer_bytes(gen_w as usize, gen_h as usize, gen_chunk_frames)
        };
        let estimated_host_ram_bytes = (mp4_writer_bytes(out_w as usize, out_h as usize, chunk_frames)
            .saturating_add(fallback_writer_ram)
            .saturating_add(ring_frames.saturating_mul(orig_frame_bytes.saturating_add(gen_frame_bytes)))
            .saturating_add(chunk_frames.saturating_mul(out_frame_bytes))
            .saturating_add(
                STREAMING_CHANNEL_CAPACITY
                    .saturating_mul(16)
                    .saturating_mul(gen_frame_bytes),
            )) as u64;

        // Guard `composited_out_path` BEFORE starting ffmpeg so a failed startup or thread spawn
        // cleans up any partial composited MP4 and degrades cleanly to `fallback_writer`.
        let mut unfinished_composited = UnfinishedPath::new(cfg.composited_out_path.clone());
        let cancelled = Arc::new(AtomicBool::new(false));
        let start_compositor = || -> Result<(
            SyncSender<(Vec<u8>, usize)>,
            JoinHandle<Result<WorkerOutcome>>,
        )> {
            // Open `orig` reader + `composited_writer` on the calling thread so both ffmpeg
            // children inherit `Sign::of_this_run()` liveness accounting.
            let orig_reader = Mp4FrameStreamReader::open(&cfg.orig_video_path, None, None, None)?;
            let clock = StreamingSourceClock::new(orig_times, orig_probe.fps(), cfg.gen_fps, 0.0);
            let orig_stream = ResampledSourceStream::new(orig_reader, clock);
            let composited_writer = Mp4StreamWriter::start(composited_writer_cfg, audio)?;

            let (chunk_tx, chunk_rx) =
                mpsc::sync_channel::<(Vec<u8>, usize)>(STREAMING_CHANNEL_CAPACITY);
            let worker_cancelled = Arc::clone(&cancelled);
            let worker_dit_mask = dit_mask.clone();
            let worker = thread::Builder::new()
                .name("strassen-video-composite".into())
                .spawn(move || -> Result<WorkerOutcome> {
                    run_streaming_composite_worker(
                        chunk_rx,
                        worker_cancelled,
                        orig_stream,
                        composited_writer,
                        geom,
                        orig_dims,
                        cfg.gen_dims,
                        (out_w, out_h),
                        orig_frame_bytes,
                        gen_frame_bytes,
                        out_frame_bytes,
                        composite_cfg,
                        lanczos_plan,
                        worker_dit_mask,
                    )
                })
                .map_err(|e| {
                    MediaError::Runtime(format!(
                        "failed to spawn streaming video compositor thread: {e}"
                    ))
                })?;
            Ok((chunk_tx, worker))
        };

        let (chunk_tx, worker, compositor_error) = match start_compositor() {
            Ok((tx, handle)) => (Some(tx), Some(handle), None),
            Err(err) if partial_decode => {
                unfinished_composited.remove_now();
                return Err(err);
            }
            Err(err) => {
                unfinished_composited.remove_now();
                (None, None, Some(err.to_string()))
            }
        };

        Ok(Self {
            gen_frame_bytes,
            estimated_host_ram_bytes,
            mode: Some(StreamingCompositorMode::Overlapped {
                chunk_tx,
                cancelled,
                worker,
                unfinished_composited,
                fallback_writer,
                fallback_error: None,
                unfinished_bypass,
                partial_decode,
                compositor_error,
                composited_out_path: cfg.composited_out_path,
                bypass_out_path: cfg.bypass_out_path,
                orig_dims,
                gen_dims: cfg.gen_dims,
                geom,
                frames_pushed: 0,
                started,
            }),
        })
    }

    /// Returns `true` when overlapped compositing is actively running (not pre-bypassed and not
    /// already degraded to fallback-only).
    #[inline]
    pub fn will_composite_overlapped(&self) -> bool {
        matches!(
            self.mode,
            Some(StreamingCompositorMode::Overlapped {
                chunk_tx: Some(_),
                ..
            })
        )
    }

    /// Returns `true` when overlapped compositing is running in `partial_decode` mode (no
    /// concurrent fallback MP4 writer; caller handles full-frame fallback on bypass).
    #[inline]
    pub fn is_partial_decode_overlapped(&self) -> bool {
        matches!(
            self.mode,
            Some(StreamingCompositorMode::Overlapped {
                partial_decode: true,
                ..
            })
        )
    }

    /// Estimated peak host RAM in bytes for both active `Mp4StreamWriter`s, sliding-window frame
    /// ring buffer, and bounded channel (for `MemoryPhase::NeedsRam` budgeting).
    #[inline]
    pub fn estimated_host_ram_bytes(&self) -> u64 {
        self.estimated_host_ram_bytes
    }

    /// Zero-copy ingestion taking ownership of an `RGB8` frame chunk directly from GPU VAE decode.
    pub fn push_gen_rgb8_chunk_owned(
        &mut self,
        rgb8: Vec<u8>,
        frame_count: usize,
    ) -> Result<()> {
        self.validate_chunk(rgb8.len(), frame_count)?;
        if frame_count == 0 {
            return Ok(());
        }
        let Some(mode) = self.mode.as_mut() else {
            return Err(MediaError::Runtime(
                "streaming video compositor already finished".into(),
            ));
        };
        match mode {
            StreamingCompositorMode::PreBypassed {
                writer,
                frames_pushed,
                ..
            } => {
                writer
                    .as_mut()
                    .ok_or_else(|| MediaError::Runtime("pre-bypass MP4 writer closed".into()))?
                    .push_rgb8_chunk_owned(rgb8, frame_count)?;
                *frames_pushed += frame_count;
                Ok(())
            }
            StreamingCompositorMode::Overlapped {
                chunk_tx,
                worker,
                unfinished_composited,
                fallback_writer,
                fallback_error,
                unfinished_bypass,
                partial_decode,
                compositor_error,
                frames_pushed,
                ..
            } => {
                // Feed the compact `for_keeping()` fallback writer alongside the live compositor.
                // If fallback writing alone fails, clean up its partial file and let a healthy
                // compositor keep running; if the compositor fails, keep streaming into fallback.
                let fb_err = fallback_writer
                    .as_mut()
                    .and_then(|fb| fb.push_rgb8_chunk(&rgb8, frame_count).err());
                if let Some(err) = fb_err {
                    *fallback_error = Some(err.to_string());
                    drop(fallback_writer.take());
                    unfinished_bypass.remove_now();
                }

                let send_failed = chunk_tx
                    .as_ref()
                    .is_some_and(|tx| tx.send((rgb8, frame_count)).is_err());
                if send_failed {
                    chunk_tx.take();
                    let err_msg = match worker.take() {
                        Some(handle) => match handle.join() {
                            Ok(Err(err)) => err.to_string(),
                            Ok(Ok(_)) => "streaming video compositor worker exited early".into(),
                            Err(_) => "streaming video compositor worker panicked".into(),
                        },
                        None => "streaming video compositor worker exited early".into(),
                    };
                    if compositor_error.is_none() {
                        *compositor_error = Some(err_msg);
                    }
                    unfinished_composited.remove_now();
                }

                if !*partial_decode && fallback_writer.is_none() && chunk_tx.is_none() {
                    let detail = fallback_error
                        .as_deref()
                        .or(compositor_error.as_deref())
                        .unwrap_or("both composited and fallback MP4 writers failed");
                    return Err(MediaError::Runtime(detail.to_owned()));
                }
                *frames_pushed += frame_count;
                Ok(())
            }
        }
    }

    fn validate_chunk(&self, byte_len: usize, frame_count: usize) -> Result<()> {
        let expected = self
            .gen_frame_bytes
            .checked_mul(frame_count)
            .ok_or_else(|| MediaError::Geometry("gen RGB8 chunk byte size overflow".into()))?;
        if byte_len != expected {
            return Err(MediaError::Geometry(format!(
                "gen RGB8 chunk byte len {byte_len} != {frame_count} frames * {} B = {expected}",
                self.gen_frame_bytes
            )));
        }
        Ok(())
    }

    /// Flush the remaining sliding-window tail (`<= 8` frames), evaluate clip-wide bypass gates,
    /// and finalize the delivered MP4. On EOF bypass or any source-decode / composited-writer
    /// failure in either `Auto` or `On` mode, removes the partial composited file and finalizes
    /// the compact `for_keeping()` fallback MP4 cleanly.
    pub fn finish(mut self) -> Result<StreamingCompositeOutput> {
        let Some(mode) = self.mode.take() else {
            return Err(MediaError::Runtime(
                "streaming video compositor already finished".into(),
            ));
        };
        match mode {
            StreamingCompositorMode::PreBypassed {
                mut writer,
                mut unfinished_bypass,
                bypass_out_path,
                orig_dims,
                gen_dims,
                geom,
                bypass_reason,
                frames_pushed,
                started,
            } => {
                if frames_pushed == 0 {
                    drop(writer.take());
                    unfinished_bypass.remove_now();
                    return Ok(StreamingCompositeOutput {
                        output_path: bypass_out_path,
                        report: VideoCompositeReport {
                            bypassed: true,
                            bypass_reason: Some(bypass_reason),
                            frames_processed: 0,
                            input_src_dims: orig_dims,
                            input_gen_dims: gen_dims,
                            output_dims: gen_dims,
                            measure_dims: (geom.mw, geom.mh),
                            active_region: geom.region,
                            elapsed_ms: started.elapsed().as_millis() as u64,
                            ..Default::default()
                        },
                        frames_written: 0,
                        source_error: None,
                    });
                }
                let summary = writer
                    .take()
                    .ok_or_else(|| MediaError::Runtime("pre-bypass MP4 writer missing".into()))?
                    .finish_verified(frames_pushed)?;
                unfinished_bypass.disarm();
                Ok(StreamingCompositeOutput {
                    output_path: bypass_out_path,
                    report: VideoCompositeReport {
                        bypassed: true,
                        bypass_reason: Some(bypass_reason),
                        frames_processed: frames_pushed,
                        input_src_dims: orig_dims,
                        input_gen_dims: gen_dims,
                        output_dims: gen_dims,
                        measure_dims: (geom.mw, geom.mh),
                        active_region: geom.region,
                        elapsed_ms: started.elapsed().as_millis() as u64,
                        ..Default::default()
                    },
                    frames_written: summary.frames_written,
                    source_error: None,
                })
            }
            StreamingCompositorMode::Overlapped {
                mut chunk_tx,
                mut worker,
                mut unfinished_composited,
                mut fallback_writer,
                fallback_error,
                mut unfinished_bypass,
                partial_decode,
                compositor_error,
                composited_out_path,
                bypass_out_path,
                orig_dims,
                gen_dims,
                geom,
                frames_pushed,
                started,
                ..
            } => {
                drop(chunk_tx.take());
                let worker_res: Option<std::result::Result<WorkerOutcome, String>> =
                    worker.take().map(|handle| match handle.join() {
                        Ok(Ok(outcome)) => Ok(outcome),
                        Ok(Err(err)) => Err(err.to_string()),
                        Err(_) => Err("streaming video compositor worker panicked".into()),
                    });

                if frames_pushed == 0 {
                    drop(fallback_writer.take());
                    unfinished_composited.remove_now();
                    unfinished_bypass.remove_now();
                    return Ok(StreamingCompositeOutput {
                        output_path: bypass_out_path,
                        report: VideoCompositeReport {
                            bypassed: true,
                            bypass_reason: Some("there are no frames to compare".into()),
                            frames_processed: 0,
                            input_src_dims: orig_dims,
                            input_gen_dims: gen_dims,
                            output_dims: gen_dims,
                            measure_dims: (geom.mw, geom.mh),
                            active_region: geom.region,
                            elapsed_ms: started.elapsed().as_millis() as u64,
                            ..Default::default()
                        },
                        frames_written: 0,
                        source_error: None,
                    });
                }

                let make_fallback_report = |reason: String| VideoCompositeReport {
                    bypassed: true,
                    bypass_reason: Some(reason),
                    frames_processed: frames_pushed,
                    input_src_dims: orig_dims,
                    input_gen_dims: gen_dims,
                    output_dims: gen_dims,
                    measure_dims: (geom.mw, geom.mh),
                    active_region: geom.region,
                    ..Default::default()
                };
                let (deliver_composited, fallback_info) = if let Some(err_str) = compositor_error {
                    (None, Some((make_fallback_report(err_str.clone()), Some(err_str))))
                } else {
                    match worker_res {
                        Some(Ok(WorkerOutcome::Composited {
                            report,
                            frames_written,
                        })) if frames_written == frames_pushed => {
                            (Some((report, frames_written)), None)
                        }
                        Some(Ok(WorkerOutcome::Composited { frames_written, .. })) => {
                            let err_str = format!(
                                "streaming video composite wrote {frames_written} frames, expected {frames_pushed}"
                            );
                            (None, Some((make_fallback_report(err_str.clone()), Some(err_str))))
                        }
                        Some(Ok(WorkerOutcome::Empty { report }))
                        | Some(Ok(WorkerOutcome::Bypassed { report })) => {
                            (None, Some((report, None)))
                        }
                        Some(Err(err_str)) => {
                            (None, Some((make_fallback_report(err_str.clone()), Some(err_str))))
                        }
                        None => {
                            let err_str = "streaming video compositor worker missing".to_owned();
                            (None, Some((make_fallback_report(err_str.clone()), Some(err_str))))
                        }
                    }
                };

                if let Some((mut report, frames_written)) = deliver_composited {
                    unfinished_composited.disarm();
                    drop(fallback_writer.take());
                    unfinished_bypass.remove_now();
                    report.elapsed_ms = started.elapsed().as_millis() as u64;
                    return Ok(StreamingCompositeOutput {
                        output_path: composited_out_path,
                        report,
                        frames_written,
                        source_error: None,
                    });
                }

                let (mut report, source_error) =
                    fallback_info.expect("finish produces either composited or fallback outcome");
                unfinished_composited.remove_now();
                if partial_decode {
                    drop(fallback_writer.take());
                    unfinished_bypass.remove_now();
                    report.elapsed_ms = started.elapsed().as_millis() as u64;
                    return Ok(StreamingCompositeOutput {
                        output_path: bypass_out_path,
                        report,
                        frames_written: 0,
                        source_error,
                    });
                }
                let fb = fallback_writer.take().ok_or_else(|| {
                    MediaError::Runtime(format!(
                        "fallback H3 MP4 writer unavailable ({})",
                        fallback_error
                            .as_deref()
                            .or(source_error.as_deref())
                            .unwrap_or("writer closed")
                    ))
                })?;
                let summary = fb.finish_verified(frames_pushed)?;
                unfinished_bypass.disarm();
                report.elapsed_ms = started.elapsed().as_millis() as u64;
                Ok(StreamingCompositeOutput {
                    output_path: bypass_out_path,
                    report,
                    frames_written: summary.frames_written,
                    source_error,
                })
            }
        }
    }

    /// Finalize and verify `expected_frames > 0` and exact `frames_written`.
    pub fn finish_verified(self, expected_frames: usize) -> Result<StreamingCompositeOutput> {
        let out = self.finish()?;
        if expected_frames == 0 || out.frames_written != expected_frames {
            return Err(MediaError::Runtime(format!(
                "incomplete streaming video composite: wrote {}/{expected_frames} frames",
                out.frames_written
            )));
        }
        Ok(out)
    }
}

#[cfg(feature = "ffmpeg")]
impl Drop for StreamingVideoCompositor {
    fn drop(&mut self) {
        let Some(mode) = self.mode.take() else {
            return;
        };
        match mode {
            StreamingCompositorMode::PreBypassed {
                mut writer,
                unfinished_bypass,
                ..
            } => {
                drop(writer.take());
                drop(unfinished_bypass);
            }
            StreamingCompositorMode::Overlapped {
                mut chunk_tx,
                cancelled,
                mut worker,
                unfinished_composited,
                mut fallback_writer,
                unfinished_bypass,
                ..
            } => {
                cancelled.store(true, Ordering::Release);
                drop(chunk_tx.take());
                if let Some(handle) = worker.take() {
                    let _ = handle.join();
                }
                drop(unfinished_composited);
                drop(fallback_writer.take());
                drop(unfinished_bypass);
            }
        }
    }
}

#[cfg(feature = "ffmpeg")]
#[allow(clippy::too_many_arguments)]
fn run_streaming_composite_worker<S: CompositedChunkSink>(
    chunk_rx: mpsc::Receiver<(Vec<u8>, usize)>,
    cancelled: Arc<AtomicBool>,
    mut orig_stream: ResampledSourceStream,
    mut composited_sink: S,
    geom: CompositeGeometry,
    orig_dims: (u32, u32),
    gen_dims: (u32, u32),
    out_dims: (u32, u32),
    orig_frame_bytes: usize,
    gen_frame_bytes: usize,
    out_frame_bytes: usize,
    cfg: VideoCompositeConfig,
    lanczos_plan: Option<Lanczos3Plan>,
    dit_mask: Option<Arc<DitActiveSpacetimeMask>>,
) -> Result<WorkerOutcome> {
    let (out_w, out_h) = (out_dims.0 as usize, out_dims.1 as usize);
    let luts = CompositeLuts::new(&geom);
    let chunk_frames = choose_composite_chunk_frames(out_frame_bytes, cfg.max_chunk_bytes);
    let ingest_step = chunk_frames.clamp(1, 8);
    let color_ema_radius = cfg.color_ema_radius;

    struct ReadyCompositeFrame {
        orig: Arc<Vec<u8>>,
        gen_rgb: Vec<u8>,
        alpha: Vec<u8>,
        drift: DriftMap,
        grade: FrameGrade,
        ring_lab: Option<[f32; 3]>,
    }

    let mut pass1 = Pass1Runner::new(geom.mw, geom.mh, cfg, dit_mask.as_deref());
    let mut pending_native: VecDeque<(Arc<Vec<u8>>, Vec<u8>)> =
        VecDeque::with_capacity(pass1.win_radius + color_ema_radius + ingest_step + 2);
    let mut smoothed_ring_labs: Vec<Option<[f32; 3]>> = Vec::new();
    let mut next_emit = 0usize;
    let mut total_frames = 0usize;
    let mut peak_frame_chunk_bytes = 0usize;

    let emit_ready = |pass1: &mut Pass1Runner<'_>,
                      pending: &mut VecDeque<(Arc<Vec<u8>>, Vec<u8>)>,
                      smoothed_ring_labs: &mut Vec<Option<[f32; 3]>>,
                      next_emit: &mut usize,
                      ready_limit: usize,
                      sink: &mut S,
                      peak_bytes: &mut usize|
     -> Result<()> {
        while *next_emit < ready_limit {
            let batch_end = (*next_emit + chunk_frames).min(ready_limit);
            let n = batch_end - *next_emit;
            let mut batch_inputs: Vec<ReadyCompositeFrame> = Vec::with_capacity(n);
            for t in *next_emit..batch_end {
                let (orig, gen_rgb) = pending.pop_front().ok_or_else(|| {
                    MediaError::Runtime(format!(
                        "streaming video composite missing buffered native frame {t}"
                    ))
                })?;
                let alpha = std::mem::take(&mut pass1.alpha_maps[t]);
                let drift = std::mem::take(&mut pass1.drift_maps[t]);
                let grade = pass1.grades[t];
                let ring_lab = smooth_ring_lab_at(&pass1.raw_rings, t, color_ema_radius);
                smoothed_ring_labs.push(ring_lab);
                batch_inputs.push(ReadyCompositeFrame {
                    orig,
                    gen_rgb,
                    alpha,
                    drift,
                    grade,
                    ring_lab,
                });
            }
            let packed_bytes = n * out_frame_bytes;
            *peak_bytes = (*peak_bytes).max(packed_bytes);
            let mut out_chunk = vec![0u8; packed_bytes];
            let parallel_roi = n == 1;
            out_chunk
                .par_chunks_exact_mut(out_frame_bytes)
                .enumerate()
                .try_for_each_init(RoiCompositeScratch::default, |scratch, (slot, dst_frame)| {
                    let item = &batch_inputs[slot];
                    composite_single_frame_native_roi(
                        &item.orig,
                        &item.gen_rgb,
                        &item.alpha,
                        &item.drift,
                        item.grade,
                        item.ring_lab,
                        &geom,
                        &luts,
                        lanczos_plan.as_ref(),
                        out_w,
                        out_h,
                        dst_frame,
                        scratch,
                        parallel_roi,
                    )
                })?;
            sink.push_chunk(out_chunk, n)?;
            *next_emit = batch_end;
        }
        Ok(())
    };

    while let Ok((gen_chunk_rgb, chunk_num_frames)) = chunk_rx.recv() {
        if cancelled.load(Ordering::Acquire) {
            return Err(MediaError::Runtime(
                "streaming video composite cancelled".into(),
            ));
        }
        if chunk_num_frames == 0 {
            continue;
        }
        let chunk_start_tick = total_frames;
        total_frames += chunk_num_frames;

        // Process the incoming VAE chunk in bounded sub-batches to keep `pending_native` tight.
        let mut sub_start = 0usize;
        while sub_start < chunk_num_frames {
            if cancelled.load(Ordering::Acquire) {
                return Err(MediaError::Runtime(
                    "streaming video composite cancelled".into(),
                ));
            }
            let sub_end = (sub_start + ingest_step).min(chunk_num_frames);
            let sub_n = sub_end - sub_start;
            let mut sub_pairs: Vec<(Arc<Vec<u8>>, Vec<u8>)> = Vec::with_capacity(sub_n);

            for local_idx in sub_start..sub_end {
                let tick = chunk_start_tick + local_idx;
                let orig_arc = orig_stream.read_arc_for_tick(tick)?.ok_or_else(|| {
                    MediaError::Runtime("source video decoded 0 frames".into())
                })?;
                if orig_arc.len() != orig_frame_bytes {
                    return Err(MediaError::Geometry(format!(
                        "streaming video composite orig frame {tick} len {} != expected {orig_frame_bytes} ({}x{}x3)",
                        orig_arc.len(),
                        geom.src_w,
                        geom.src_h
                    )));
                }
                let lo = local_idx * gen_frame_bytes;
                let gen_frame = gen_chunk_rgb[lo..lo + gen_frame_bytes].to_vec();
                sub_pairs.push((orig_arc, gen_frame));
            }

            let sub_base_tick = chunk_start_tick + sub_start;
            let meas_pairs: Result<Vec<(Vec<u8>, Vec<u8>)>> = sub_pairs
                .par_iter()
                .enumerate()
                .map(|(offset, (orig_arc, gen_frame))| {
                    let tick = sub_base_tick + offset;
                    let om = downsample_rgb8_to_measurement(
                        orig_arc,
                        geom.src_w,
                        geom.src_h,
                        Some(geom.region),
                        geom.mw,
                        geom.mh,
                    )?;
                    let gm = if dit_mask
                        .as_deref()
                        .is_some_and(|m| !m.frame_has_any_active(tick))
                    {
                        vec![0u8; geom.mw * geom.mh * 3]
                    } else {
                        downsample_rgb8_to_measurement(
                            gen_frame,
                            geom.gen_w,
                            geom.gen_h,
                            None,
                            geom.mw,
                            geom.mh,
                        )?
                    };
                    Ok((om, gm))
                })
                .collect();
            let meas_pairs = meas_pairs?;

            for pair in sub_pairs {
                pending_native.push_back(pair);
            }
            pass1.push_measurement_batch(meas_pairs)?;

            let ready_limit = pass1.raw_rings.len().saturating_sub(color_ema_radius);
            if next_emit < ready_limit {
                emit_ready(
                    &mut pass1,
                    &mut pending_native,
                    &mut smoothed_ring_labs,
                    &mut next_emit,
                    ready_limit,
                    &mut composited_sink,
                    &mut peak_frame_chunk_bytes,
                )?;
            }
            sub_start = sub_end;
        }
    }

    if cancelled.load(Ordering::Acquire) {
        return Err(MediaError::Runtime(
            "streaming video composite cancelled".into(),
        ));
    }

    drop(orig_stream);

    if total_frames == 0 {
        drop(composited_sink);
        return Ok(WorkerOutcome::Empty {
            report: VideoCompositeReport {
                bypassed: true,
                bypass_reason: Some("there are no frames to compare".into()),
                frames_processed: 0,
                input_src_dims: orig_dims,
                input_gen_dims: gen_dims,
                output_dims: gen_dims,
                measure_dims: (geom.mw, geom.mh),
                active_region: geom.region,
                ..Default::default()
            },
        });
    }

    // Flush the remaining Pass 1 tail (`<= win_radius = 4` frames) and evaluate the clip-wide
    // bypass gate BEFORE emitting the final frames so Auto-bypassed clips skip tail compositing.
    pass1.drain_ready(true)?;
    let mean_edited_fraction = pass1.edited_frac_sum / total_frames as f64;
    let bypass = evaluate_clip_bypass(&pass1.stats, mean_edited_fraction, &cfg);

    if let Some(reason) = bypass.bypass_reason {
        // Clip-wide Auto bypass tripped: drop speculative composited sink without waiting for
        // slow faststart finalization; `finish()` delivers the already-encoded fallback MP4.
        drop(composited_sink);
        return Ok(WorkerOutcome::Bypassed {
            report: VideoCompositeReport {
                bypassed: true,
                bypass_reason: Some(reason),
                frames_processed: total_frames,
                input_src_dims: orig_dims,
                input_gen_dims: gen_dims,
                output_dims: gen_dims,
                measure_dims: (geom.mw, geom.mh),
                active_region: geom.region,
                mean_edited_fraction: 0.0,
                median_changed_fraction: bypass.median_changed_fraction,
                median_still_fraction: bypass.median_still_fraction,
                median_global_lab_shift: bypass.median_global_lab_shift,
                median_global_chroma_shift: bypass.median_global_chroma_shift,
                median_still_half_residual_de: bypass.median_still_half_residual_de,
                median_edge_corr: bypass.median_edge_corr,
                mean_ring_lab_shift: [0.0; 3],
                peak_frame_chunk_bytes: 0,
                elapsed_ms: 0,
            },
        });
    }

    // Localized edit (common case): flush the remaining <= 8 tail frames into the already-streaming
    // composited sink and finalize.
    emit_ready(
        &mut pass1,
        &mut pending_native,
        &mut smoothed_ring_labs,
        &mut next_emit,
        total_frames,
        &mut composited_sink,
        &mut peak_frame_chunk_bytes,
    )?;
    let frames_written = composited_sink.finish_verified(total_frames)?;
    Ok(WorkerOutcome::Composited {
        report: VideoCompositeReport {
            bypassed: false,
            bypass_reason: None,
            frames_processed: total_frames,
            input_src_dims: orig_dims,
            input_gen_dims: gen_dims,
            output_dims: out_dims,
            measure_dims: (geom.mw, geom.mh),
            active_region: geom.region,
            mean_edited_fraction,
            median_changed_fraction: bypass.median_changed_fraction,
            median_still_fraction: bypass.median_still_fraction,
            median_global_lab_shift: bypass.median_global_lab_shift,
            median_global_chroma_shift: bypass.median_global_chroma_shift,
            median_still_half_residual_de: bypass.median_still_half_residual_de,
            median_edge_corr: bypass.median_edge_corr,
            mean_ring_lab_shift: mean_ring_lab_shift(&smoothed_ring_labs),
            peak_frame_chunk_bytes,
            elapsed_ms: 0,
        },
        frames_written,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edit_preserve::{lab_pixel_to_rgb, rgb_pixel_to_lab};
    use crate::resize::{resize_cover_crop_rgb8, resize_lanczos3_rgb8};
    #[cfg(feature = "ffmpeg")]
    use crate::video::frames_shown;

    fn make_textured_scene_frame(w: usize, h: usize, frame_idx: usize) -> Vec<u8> {
        let mut buf = vec![0u8; w * h * 3];
        let phase = (frame_idx as f64) * 0.15;
        for y in 0..h {
            let fy = y as f64 / h as f64;
            for x in 0..w {
                let fx = x as f64 / w as f64;
                // Rich multi-frequency outdoor/bridge background + bystander block on left.
                let stripe = (((fx * 24.0 + fy * 10.0).sin() * 0.5 + 0.5) * 42.0) as i32;
                let fine = if ((x / 6) + (y / 6)) % 2 == 0 { 16 } else { -12 };
                let r = (75.0 + fx * 110.0 + stripe as f64 + fine as f64)
                    .clamp(28.0, 230.0) as u8;
                let g = (85.0 + fy * 95.0 + (stripe as f64 * 0.7) + fine as f64)
                    .clamp(28.0, 230.0) as u8;
                let b = (95.0 + (1.0 - fx) * 85.0 + ((phase.sin() * 2.0) as f64))
                    .clamp(28.0, 230.0) as u8;
                let p = (y * w + x) * 3;
                buf[p] = r;
                buf[p + 1] = g;
                buf[p + 2] = b;
            }
        }
        // Untouched bystander badge on the left (x in 6%..18%, y in 25%..75%).
        let bx0 = (w * 6) / 100;
        let bx1 = (w * 18) / 100;
        let by0 = (h * 25) / 100;
        let by1 = (h * 75) / 100;
        for y in by0..by1 {
            for x in bx0..bx1 {
                let p = (y * w + x) * 3;
                let grid = if ((x + y) / 4) % 2 == 0 { 22 } else { 0 };
                buf[p] = (170 + grid).min(255) as u8;
                buf[p + 1] = (120 + grid).min(255) as u8;
                buf[p + 2] = (92 + grid).min(255) as u8;
            }
        }
        buf
    }

    fn apply_h3_dark_contrast_and_local_edit(
        orig_native: &[u8],
        native_w: usize,
        native_h: usize,
        gen_w: usize,
        gen_h: usize,
        edit_cx_frac: f64,
        edit_cy_frac: f64,
        edit_rx_frac: f64,
        edit_ry_frac: f64,
        local_ring_l_shift: f32,
    ) -> Vec<u8> {
        let mut gen_native = orig_native.to_vec();
        // 1. Paint vivid localized edit (e.g. swapped character jacket) inside ellipse.
        let cx = edit_cx_frac * native_w as f64;
        let cy = edit_cy_frac * native_h as f64;
        let rx = (edit_rx_frac * native_w as f64).max(1.0);
        let ry = (edit_ry_frac * native_h as f64).max(1.0);
        let halo_rx = rx * 2.4;
        let halo_ry = ry * 2.4;

        for y in 0..native_h {
            let dy = y as f64 - cy;
            for x in 0..native_w {
                let dx = x as f64 - cx;
                let norm2 = (dx / rx).powi(2) + (dy / ry).powi(2);
                let p = (y * native_w + x) * 3;
                if norm2 <= 1.0 {
                    // Bright crimson/gold replacement subject with texture.
                    let tex = if ((x / 5) ^ (y / 5)) & 1 == 0 { 18 } else { 0 };
                    gen_native[p] = (218 + tex).min(255) as u8;
                    gen_native[p + 1] = (54 + tex).min(255) as u8;
                    gen_native[p + 2] = (46 + tex / 2).min(255) as u8;
                } else if local_ring_l_shift.abs() > 0.01 {
                    let hnorm2 = (dx / halo_rx).powi(2) + (dy / halo_ry).powi(2);
                    if hnorm2 <= 1.0 {
                        let lab = rgb_pixel_to_lab([
                            f32::from(gen_native[p]) / 255.0,
                            f32::from(gen_native[p + 1]) / 255.0,
                            f32::from(gen_native[p + 2]) / 255.0,
                        ]);
                        let shifted = lab_pixel_to_rgb([
                            (lab[0] + local_ring_l_shift).clamp(0.0, 100.0),
                            lab[1],
                            lab[2],
                        ]);
                        gen_native[p] = (shifted[0] * 255.0).round() as u8;
                        gen_native[p + 1] = (shifted[1] * 255.0).round() as u8;
                        gen_native[p + 2] = (shifted[2] * 255.0).round() as u8;
                    }
                }
                // 2. Simulate MiniMax-H3's darker / higher-contrast global grade shift.
                for c in 0..3 {
                    let v = f32::from(gen_native[p + c]);
                    let shifted = (v * 1.12 - 20.0).clamp(0.0, 255.0);
                    gen_native[p + c] = shifted.round() as u8;
                }
            }
        }
        if gen_w == native_w && gen_h == native_h {
            gen_native
        } else {
            resize_cover_crop_rgb8(
                &gen_native,
                native_w,
                native_h,
                gen_w,
                gen_h,
                RoundingMode::HalfAwayFromZero,
            )
            .expect("cover crop resize to gen dims")
        }
    }

    #[test]
    fn fast_linear_srgb_lut_matches_exact_powf_within_sub_lsb() {
        for i in 0..=10_000 {
            let x = i as f32 / 10_000.0;
            let exact = linear_to_srgb(x).clamp(0.0, 1.0);
            let approx = fast_linear_to_srgb(x);
            assert!(
                (exact - approx).abs() < 1e-4,
                "LUT drift at x={x}: exact={exact} approx={approx}"
            );
        }
        // Round-trip every u8 sRGB value cleanly.
        let s2l = srgb_u8_to_linear_lut();
        for v in 0..=255u8 {
            let rt = linear_to_srgb_u8(s2l[usize::from(v)]);
            assert_eq!(rt, v, "sRGB round-trip mismatch at {v}");
        }
    }

    #[test]
    fn localized_edit_768p_over_1080p_native_is_bit_exact_on_untouched_and_matches_ring_color() {
        // Scaled-down 16:9 native (640x360) vs 7:4 gen (448x256, exact 1920x1080 -> 1344x768 ratio!)
        let (src_w, src_h) = (640usize, 360usize);
        let (gen_w, gen_h) = (448usize, 256usize);
        let n_frames = 7usize;

        let orig_owned: Vec<Vec<u8>> = (0..n_frames)
            .map(|t| make_textured_scene_frame(src_w, src_h, t))
            .collect();
        let gen_owned: Vec<Vec<u8>> = (0..n_frames)
            .map(|t| {
                let cx = 0.62 + (t as f64) * 0.01;
                apply_h3_dark_contrast_and_local_edit(
                    &orig_owned[t],
                    src_w,
                    src_h,
                    gen_w,
                    gen_h,
                    cx,
                    0.50,
                    0.09,
                    0.20,
                    -5.0,
                )
            })
            .collect();

        let orig_refs: Vec<&[u8]> = orig_owned.iter().map(Vec::as_slice).collect();
        let gen_refs: Vec<&[u8]> = gen_owned.iter().map(Vec::as_slice).collect();

        let (out_opt, report) = composite_video_rgb8_frames(
            &orig_refs,
            (src_w as u32, src_h as u32),
            &gen_refs,
            (gen_w as u32, gen_h as u32),
            &VideoCompositeConfig::auto(),
        )
        .expect("composite localized 768p-ratio over 1080p-ratio");

        assert!(!report.bypassed, "unexpected bypass: {:?}", report.bypass_reason);
        assert_eq!(report.output_dims, (src_w as u32, src_h as u32));
        assert_eq!(report.frames_processed, n_frames);
        assert!(
            report.active_region.x > 0 && report.active_region.width < src_w,
            "expected cover-crop alignment margin for 16:9 vs 7:4: {:?}",
            report.active_region
        );
        assert!(
            report.mean_edited_fraction > 0.03 && report.mean_edited_fraction < 0.35,
            "unexpected edited matte fraction: {}",
            report.mean_edited_fraction
        );
        let out_frames = out_opt.expect("composited native frames");
        assert_eq!(out_frames.len(), n_frames);

        // 1. Untouched native bystander badge & outer margins must be 100% BIT-EXACT (0 max diff)!
        let bx0 = (src_w * 6) / 100;
        let bx1 = (src_w * 18) / 100;
        let by0 = (src_h * 25) / 100;
        let by1 = (src_h * 75) / 100;
        let mut max_untouched_diff = 0u8;
        for t in 0..n_frames {
            for y in by0..by1 {
                for x in bx0..bx1 {
                    let p = (y * src_w + x) * 3;
                    for c in 0..3 {
                        let d = out_frames[t][p + c].abs_diff(orig_owned[t][p + c]);
                        max_untouched_diff = max_untouched_diff.max(d);
                    }
                }
            }
            // Left/right cover-crop margins must also be 100% bit-exact native source.
            for y in 0..src_h {
                for x in 0..report.active_region.x {
                    let p = (y * src_w + x) * 3;
                    assert_eq!(&out_frames[t][p..p + 3], &orig_owned[t][p..p + 3]);
                }
            }
        }
        assert_eq!(
            max_untouched_diff, 0,
            "untouched bystander must be 100% bit-exact (got max diff {max_untouched_diff})"
        );

        // 2. Center of the swapped subject must carry the crimson edit (R >> B), color-restored.
        let mid = n_frames / 2;
        let cx = ((0.62 + (mid as f64) * 0.01) * src_w as f64) as usize;
        let cy = src_h / 2;
        let cp = (cy * src_w + cx) * 3;
        let out_px = &out_frames[mid][cp..cp + 3];
        assert!(
            out_px[0] > 180 && out_px[1] < 100 && out_px[2] < 100,
            "edited subject center missing expected crimson edit: {out_px:?}"
        );

        // 3. Annular Lab ring correction should detect and lift the local -5 L* boundary darkening.
        assert!(
            report.mean_ring_lab_shift[0] > 1.5,
            "expected positive ring ΔL* compensation for local -5 L* halo, got {:?}",
            report.mean_ring_lab_shift
        );
    }

    /// The model darkens the whole picture. A square was painted in red, another thing was taken away.
    #[test]
    fn what_was_asked_for_keeps_the_models_colour_and_the_ground_gets_the_sources() {
        let (w, h, frames) = (384usize, 224usize, 7usize);
        let ground = |x: usize, y: usize| [150 + (x * 30 / w) as u8, 140 + (y * 20 / h) as u8, 120];
        let within = |x: usize, y: usize, [x0, x1, y0, y1]: [usize; 4]| (x0..x1).contains(&x) && (y0..y1).contains(&y);
        let (dress, gone) = ([60, 130, 60, 170], [240, 300, 70, 160]);
        let picture = |of: &dyn Fn(usize, usize) -> [u8; 3]| -> Vec<u8> { (0..w * h).flat_map(|i| of(i % w, i / w)).collect() };
        let source = picture(&|x, y| if within(x, y, dress) { [40, 60, 120] } else if within(x, y, gone) { [20, 60, 40] } else { ground(x, y) });
        let red = [190, 24, 30];
        let made = picture(&|x, y| if within(x, y, dress) { red } else { ground(x, y).map(|v| (f32::from(v) * 1.05 - 18.0) as u8) });
        let (sources, mades) = (vec![source.as_slice(); frames], vec![made.as_slice(); frames]);
        let dims = (w as u32, h as u32);
        let (out, report) = composite_video_rgb8_frames(&sources, dims, &mades, dims, &VideoCompositeConfig::auto()).unwrap();
        let out = out.unwrap_or_else(|| panic!("{:?}", report.bypass_reason));
        let off = |x: usize, y: usize, from: [u8; 3]| (0..3).map(|c| out[3][(y * w + x) * 3 + c].abs_diff(from[c])).max().unwrap();
        for (x, y) in [(64, 64), (95, 115), (126, 166)] {
            assert_eq!(off(x, y, red), 0, "the red at {x}, {y}");
        }
        for (x, y) in [(56, 115), (134, 115), (244, 74), (270, 115), (296, 156)] {
            assert!(off(x, y, ground(x, y)) <= 3, "the ground at {x}, {y} is {} off", off(x, y, ground(x, y)));
        }
    }

    #[test]
    fn the_sources_picture_doesnt_show_in_what_was_painted_over_it() {
        let (w, h, frames) = (768usize, 448usize, 5usize);
        let within = |x: usize, y: usize, [x0, x1, y0, y1]: [usize; 4]| (x0..x1).contains(&x) && (y0..y1).contains(&y);
        let ground = |x: usize, y: usize| [150 + (x * 30 / w) as u8, 140 + (y * 20 / h) as u8, 120];
        // Grey shorts with a stripe and a light print, 10 to 60 dE from the dark red trousers over them.
        let source_at = |x: usize, y: usize| match (within(x, y, [260, 500, 120, 340]), within(x, y, [300, 460, 160, 280]), (x / 12 + y / 20) % 3 == 0) {
            (false, ..) => ground(x, y),
            (_, false, _) => [58, 40, 44],
            (.., true) => [150, 150, 148],
            _ => [66, 62, 56],
        };
        let red = [64, 14, 20];
        let picture = |of: &dyn Fn(usize, usize) -> [u8; 3]| -> Vec<u8> { (0..w * h).flat_map(|i| of(i % w, i / w)).collect() };
        let source = picture(&source_at);
        let made = picture(&|x, y| if within(x, y, [240, 520, 100, 360]) { red } else { ground(x, y).map(|v| (f32::from(v) * 1.05 - 18.0) as u8) });
        let dims = (w as u32, h as u32);
        let (out, report) = composite_video_rgb8_frames(&vec![source.as_slice(); frames], dims, &vec![made.as_slice(); frames], dims, &VideoCompositeConfig::forced()).unwrap();
        let out = out.unwrap_or_else(|| panic!("{:?}", report.bypass_reason));
        let inside = (100..360).flat_map(|y| (240..520).map(move |x| (y * w + x) * 3));
        assert_eq!(inside.filter(|&at| out[2][at..at + 3] != red).count(), 0, "pixels of the red that aren't");
    }

    /// A black dress over a white shirt and black trousers: below it's so much like the source that the source comes back. Above it goes on from there without a line.
    #[test]
    fn a_new_thing_that_partly_looks_like_the_source_has_no_line_across() {
        let (w, h, frames) = (768usize, 448usize, 5usize);
        let worn = |x: usize| (300..460).contains(&x);
        let ground = |x: usize, y: usize| [150 + (x * 30 / w) as u8, 140 + (y * 20 / h) as u8, 120];
        let light = |rgb: [u8; 3]| rgb.map(|v| (f32::from(v) * 1.05 + 9.0) as u8);
        let picture = |of: &dyn Fn(usize, usize) -> [u8; 3]| -> Vec<u8> { (0..w * h).flat_map(|i| of(i % w, i / w)).collect() };
        let source = picture(&|x, y| match (worn(x), y) { (true, 60..220) => [225, 225, 220], (true, 220..400) => [34, 34, 38], _ => ground(x, y) });
        let made = picture(&|x, y| if worn(x) && (60..400).contains(&y) { light([32, 33, 36]) } else { light(ground(x, y)) });
        let dims = (w as u32, h as u32);
        let (out, report) = composite_video_rgb8_frames(&vec![source.as_slice(); frames], dims, &vec![made.as_slice(); frames], dims, &VideoCompositeConfig::forced()).unwrap();
        let out = out.unwrap_or_else(|| panic!("{:?}", report.bypass_reason));
        let brightness = |y: usize| i32::from(out[2][(y * w + 380) * 3 + 1]);
        assert!((70..390).all(|y| (brightness(y) - brightness(y + 1)).abs() <= 2), "a line across the dress");
    }

    /// In the first shot somebody new wears nearly the colour of the wall and gets the source's light with it, in the second the wall is blue. From the cut on
    /// what they wear has the colour that was asked for.
    #[test]
    fn nothing_is_held_over_a_cut() {
        let (w, h, cut) = (384usize, 224usize, 8usize);
        let worn = |i: usize| (150..240).contains(&(i % w)) && (60..180).contains(&(i / w));
        let asked = [150u8, 144, 130];
        let wall = |t: usize, i: usize| if t < cut { [168 + (i % w / 48) as u8, 163, 152] } else { [60 + (i % w / 48) as u8, 90, 150] };
        let picture = |of: &dyn Fn(usize) -> [u8; 3]| -> Vec<u8> { (0..w * h).flat_map(of).collect() };
        let sources: Vec<Vec<u8>> = (0..16).map(|t| picture(&|i| if worn(i) { [30, 90, 40] } else { wall(t, i) })).collect();
        let mades: Vec<Vec<u8>> = (0..16).map(|t| picture(&|i| if worn(i) { asked } else { wall(t, i).map(|v| v - 16) })).collect();
        let (sources, mades): (Vec<&[u8]>, Vec<&[u8]>) = (sources.iter().map(Vec::as_slice).collect(), mades.iter().map(Vec::as_slice).collect());
        let dims = (w as u32, h as u32);
        let (out, report) = composite_video_rgb8_frames(&sources, dims, &mades, dims, &VideoCompositeConfig::forced()).unwrap();
        let out = out.unwrap_or_else(|| panic!("{:?}", report.bypass_reason));
        let off = |t: usize| { let at = (120 * w + 195) * 3; (0..3).map(|c| out[t][at + c].abs_diff(asked[c])).max().unwrap() };
        assert!(off(cut - 1) > 5, "the first shot shows nothing here: {}", off(cut - 1));
        assert!((cut..16).all(|t| off(t) <= 1), "after the cut it's off by {:?}", (cut..16).map(off).collect::<Vec<_>>());
    }

    #[test]
    fn a_moving_subject_stays_steady_while_the_light_around_it_jumps() {
        let (w, h) = (320usize, 180usize);
        let n_frames = 11usize;
        let orig_owned: Vec<Vec<u8>> = (0..n_frames)
            .map(|t| make_textured_scene_frame(w, h, t))
            .collect();
        // Alternating +/-5.5 L* exposure chatter across the boundary ring (while the subject interior
        // is steady crimson), simulating per-frame diffusion exposure jitter at the matte seam.
        let gen_owned: Vec<Vec<u8>> = (0..n_frames)
            .map(|t| {
                let jitter = if t % 2 == 0 { -5.5_f32 } else { 5.5_f32 };
                let cx = 0.40 + (t as f64) * 0.025;
                let mut frame = apply_h3_dark_contrast_and_local_edit(
                    &orig_owned[t],
                    w,
                    h,
                    w,
                    h,
                    cx,
                    0.50,
                    0.08,
                    0.18,
                    jitter,
                );
                // Keep a clean uniform patch right at the moving subject center to measure ring EMA cleanly.
                let px_c = (cx * w as f64) as usize;
                let py_c = h / 2;
                for y in py_c.saturating_sub(6)..=(py_c + 6).min(h - 1) {
                    for x in px_c.saturating_sub(6)..=(px_c + 6).min(w - 1) {
                        let p = (y * w + x) * 3;
                        frame[p] = 200;
                        frame[p + 1] = 52;
                        frame[p + 2] = 44;
                    }
                }
                frame
            })
            .collect();

        let orig_refs: Vec<&[u8]> = orig_owned.iter().map(Vec::as_slice).collect();
        let gen_refs: Vec<&[u8]> = gen_owned.iter().map(Vec::as_slice).collect();

        let (out, report) = composite_video_rgb8_frames(
            &orig_refs,
            (w as u32, h as u32),
            &gen_refs,
            (w as u32, h as u32),
            &VideoCompositeConfig::auto(),
        )
        .unwrap();
        assert!(!report.bypassed);
        let out = out.unwrap();

        // Measure frame-to-frame luminance delta averaged over a 7x7 patch at the moving subject center.
        let subject_luma = |frames: &[Vec<u8>]| -> Vec<f64> {
            (0..n_frames)
                .map(|t| {
                    let cx = ((0.40 + (t as f64) * 0.025) * w as f64) as usize;
                    let cy = h / 2;
                    let mut sum = 0.0_f64;
                    let mut cnt = 0usize;
                    for y in cy.saturating_sub(3)..=(cy + 3).min(h - 1) {
                        for x in cx.saturating_sub(3)..=(cx + 3).min(w - 1) {
                            let p = (y * w + x) * 3;
                            sum += 0.2126 * f64::from(frames[t][p])
                                + 0.7152 * f64::from(frames[t][p + 1])
                                + 0.0722 * f64::from(frames[t][p + 2]);
                            cnt += 1;
                        }
                    }
                    sum / cnt as f64
                })
                .collect()
        };
        let (given, made) = (subject_luma(&gen_owned), subject_luma(&out));
        assert!(given.iter().zip(&made).all(|(given, made)| (given - made).abs() < 0.5), "{given:?} became {made:?}");
        // What the ground's light is corrected by is steadier than it jumps.
        let jumps: Vec<_> = (0..n_frames).map(|t| Some([if t % 2 == 0 { 5.5 } else { -5.5 }, 0.0, 0.0])).collect();
        let steady = smooth_ring_lab_sequence(&jumps, VIDEO_COMPOSITE_COLOR_EMA_RADIUS);
        assert!(steady.windows(2).all(|pair| (pair[0].unwrap_or_default()[0] - pair[1].unwrap_or_default()[0]).abs() < 0.45 * 11.0), "{steady:?}");
    }

    #[test]
    fn global_scene_replacement_relight_and_framing_shift_auto_bypass_cleanly() {
        let (w, h) = (320usize, 180usize);
        let n_frames = 5usize;
        let orig_owned: Vec<Vec<u8>> = (0..n_frames)
            .map(|t| make_textured_scene_frame(w, h, t))
            .collect();
        let orig_refs: Vec<&[u8]> = orig_owned.iter().map(Vec::as_slice).collect();

        // 1. Global scene replacement (e.g. Dungeon / totally different scene).
        let dungeon_owned: Vec<Vec<u8>> = (0..n_frames)
            .map(|t| {
                let mut f = vec![0u8; w * h * 3];
                for y in 0..h {
                    for x in 0..w {
                        let p = (y * w + x) * 3;
                        let brick = if ((x + t * 7) / 16 + y / 10) % 2 == 0 { 52 } else { 24 };
                        f[p] = (brick + 45) as u8;
                        f[p + 1] = (brick + 10) as u8;
                        f[p + 2] = (brick + 90) as u8;
                    }
                }
                f
            })
            .collect();
        let dungeon_refs: Vec<&[u8]> = dungeon_owned.iter().map(Vec::as_slice).collect();
        let (out_opt, rep) = composite_video_rgb8_frames(
            &orig_refs,
            (w as u32, h as u32),
            &dungeon_refs,
            (w as u32, h as u32),
            &VideoCompositeConfig::auto(),
        )
        .unwrap();
        assert!(out_opt.is_none() && rep.bypassed, "global replacement must bypass: {rep:?}");
        assert_eq!(rep.mean_edited_fraction, 0.0);

        // 2. Intentional heavy chromatic/exposure global relight (daylight -> deep blue moonlight).
        let relit_owned: Vec<Vec<u8>> = orig_owned
            .iter()
            .map(|frame| {
                let mut f = vec![0u8; frame.len()];
                for (dst, src) in f.as_chunks_mut::<3>().0.iter_mut().zip(frame.as_chunks::<3>().0) {
                    dst[0] = (f32::from(src[0]) * 0.45) as u8;
                    dst[1] = (f32::from(src[1]) * 0.58) as u8;
                    dst[2] = (f32::from(src[2]) * 1.10 + 35.0).min(255.0) as u8;
                }
                f
            })
            .collect();
        let relit_refs: Vec<&[u8]> = relit_owned.iter().map(Vec::as_slice).collect();
        let (out_opt, rep) = composite_video_rgb8_frames(
            &orig_refs,
            (w as u32, h as u32),
            &relit_refs,
            (w as u32, h as u32),
            &VideoCompositeConfig::auto(),
        )
        .unwrap();
        assert!(out_opt.is_none() && rep.bypassed, "global relight must bypass: {rep:?}");

        // 3. Spatially split zero-mean relight (left pink, right cyan).
        let split_owned: Vec<Vec<u8>> = orig_owned
            .iter()
            .map(|frame| {
                let mut f = frame.clone();
                for y in 0..h {
                    for x in 0..w {
                        let p = (y * w + x) * 3;
                        if x < w / 2 {
                            f[p] = f[p].saturating_add(55);
                            f[p + 1] = f[p + 1].saturating_sub(35);
                            f[p + 2] = f[p + 2].saturating_add(25);
                        } else {
                            f[p] = f[p].saturating_sub(55);
                            f[p + 1] = f[p + 1].saturating_add(35);
                            f[p + 2] = f[p + 2].saturating_add(40);
                        }
                    }
                }
                f
            })
            .collect();
        let split_refs: Vec<&[u8]> = split_owned.iter().map(Vec::as_slice).collect();
        let (out_opt, rep) = composite_video_rgb8_frames(
            &orig_refs,
            (w as u32, h as u32),
            &split_refs,
            (w as u32, h as u32),
            &VideoCompositeConfig::auto(),
        )
        .unwrap();
        assert!(out_opt.is_none() && rep.bypassed, "split relight must bypass: {rep:?}");

        // 4. Camera framing pan/shift (non-periodic 43 px horizontal camera pan).
        let panned_owned: Vec<Vec<u8>> = orig_owned
            .iter()
            .map(|frame| {
                let mut f = vec![0u8; frame.len()];
                let shift = 43usize;
                for y in 0..h {
                    for x in 0..w {
                        let sx = (x + shift) % w;
                        let dst = (y * w + x) * 3;
                        let src = (y * w + sx) * 3;
                        f[dst..dst + 3].copy_from_slice(&frame[src..src + 3]);
                    }
                }
                f
            })
            .collect();
        let panned_refs: Vec<&[u8]> = panned_owned.iter().map(Vec::as_slice).collect();
        let (out_opt, rep) = composite_video_rgb8_frames(
            &orig_refs,
            (w as u32, h as u32),
            &panned_refs,
            (w as u32, h as u32),
            &VideoCompositeConfig::auto(),
        )
        .unwrap();
        assert!(out_opt.is_none() && rep.bypassed, "camera pan must bypass: {rep:?}");

        // 5. Forced mode (`On`, auto_bypass = false) overrides bypass gates when explicitly requested.
        let (forced_out, forced_rep) = composite_video_rgb8_frames(
            &orig_refs,
            (w as u32, h as u32),
            &relit_refs,
            (w as u32, h as u32),
            &VideoCompositeConfig::forced(),
        )
        .unwrap();
        assert!(forced_out.is_some() && !forced_rep.bypassed);
    }

    #[test]
    fn bounded_chunk_sizing_keeps_4k_working_set_strictly_capped() {
        let bytes_1080p = 1920 * 1080 * 3;
        let bytes_4k = 3840 * 2160 * 3;
        let c_1080p = choose_composite_chunk_frames(bytes_1080p, VIDEO_COMPOSITE_MAX_CHUNK_BYTES);
        let c_4k = choose_composite_chunk_frames(bytes_4k, VIDEO_COMPOSITE_MAX_CHUNK_BYTES);
        assert!(c_1080p >= 1 && c_1080p * bytes_1080p <= VIDEO_COMPOSITE_MAX_CHUNK_BYTES);
        assert!(c_4k >= 1 && c_4k * bytes_4k <= VIDEO_COMPOSITE_MAX_CHUNK_BYTES);
        // Combined 3-buffer working set (orig + gen + out) at 4K stays well under 256 MiB.
        assert!(c_4k * bytes_4k * 3 < 256 * 1024 * 1024);
    }

    #[cfg(feature = "ffmpeg")]
    #[test]
    fn streaming_mp4_composite_aligns_30fps_native_and_768p_24fps_gen_and_bypasses_global() {
        if !crate::mux::ffmpeg_available() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let orig_path = dir.path().join("orig_native_30fps.mp4");
        let out_path = dir.path().join("composited_native.mp4");
        let loc_bypass_path = dir.path().join("loc_bypass_should_not_exist.mp4");
        let global_comp_path = dir.path().join("global_comp_should_not_exist.mp4");
        let global_bypass_path = dir.path().join("global_bypass.mp4");

        // Native 640x360 @ 30 fps (15 frames = 0.5 s) vs generated 448x256 @ 24 fps (12 frames = 0.5 s).
        let (src_w, src_h) = (640u32, 360u32);
        let (gen_w, gen_h) = (448u32, 256u32);
        let orig_n = 15usize;
        let gen_n = 12usize;

        let orig_frames: Vec<Vec<u8>> = (0..orig_n)
            .map(|t| make_textured_scene_frame(src_w as usize, src_h as usize, t))
            .collect();

        // Write native 30 fps MP4 (near-lossless CRF 6 so pixel checks stay crisp).
        let mut ow = Mp4StreamWriter::start(
            Mp4StreamWriterConfig::new(&orig_path, src_w, src_h)
                .with_fps(30)
                .with_crf(6)
                .with_preset("ultrafast"),
            None,
        )
        .unwrap();
        for f in &orig_frames {
            ow.push_rgb8_chunk(f, 1).unwrap();
        }
        ow.finish().unwrap();

        // Resample source to 24 fps identically to H3's guide pipeline, then apply localized edit + H3 grade shift.
        let orig_times = Mp4Reader::video_frame_times(&orig_path).unwrap();
        let shown = frames_shown(&orig_times, 30.0, 24.0, 0.0, gen_n);
        let mut gen_frames = Vec::with_capacity(gen_n);
        let mut global_frames = Vec::with_capacity(gen_n);
        for (t, &src_idx) in shown.iter().enumerate() {
            let gen_f = apply_h3_dark_contrast_and_local_edit(
                &orig_frames[src_idx],
                src_w as usize,
                src_h as usize,
                gen_w as usize,
                gen_h as usize,
                0.62 + (t as f64) * 0.008,
                0.50,
                0.09,
                0.20,
                -4.0,
            );
            let global_f: Vec<u8> = gen_f
                .chunks_exact(3)
                .flat_map(|px| {
                    [
                        (f32::from(px[2]) * 0.4) as u8,
                        (f32::from(px[0]) * 0.4) as u8,
                        (f32::from(px[1]) * 1.2 + 70.0).min(255.0) as u8,
                    ]
                })
                .collect();
            gen_frames.push(gen_f);
            global_frames.push(global_f);
        }

        // 1. Localized edit composites cleanly at native 640x360 with exact 12 frames @ 24 fps!
        let audio_len = 16_000usize; // 0.5 s @ 32 kHz
        let tone: Vec<f32> = (0..audio_len)
            .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 32_000.0).sin())
            .collect();
        let tpl = Mp4StreamWriterConfig::new(&loc_bypass_path, gen_w, gen_h)
            .with_fps(24)
            .with_preset("ultrafast");
        let mut comp = StreamingVideoCompositor::start(
            StreamingCompositeConfig {
                orig_video_path: orig_path.clone(),
                gen_dims: (gen_w, gen_h),
                gen_fps: 24.0,
                composited_out_path: out_path.clone(),
                bypass_out_path: loc_bypass_path.clone(),
                composite: VideoCompositeConfig::auto(),
                auto_source_alignment: false,
                writer_template: tpl.clone(),
            },
            Some((&tone, &tone)),
        )
        .unwrap();
        for chunk in gen_frames.chunks(4) {
            let mut packed = Vec::with_capacity(chunk.len() * gen_w as usize * gen_h as usize * 3);
            for f in chunk {
                packed.extend_from_slice(f);
            }
            comp.push_gen_rgb8_chunk_owned(packed, chunk.len()).unwrap();
        }
        let out = comp.finish_verified(gen_n).unwrap();
        assert!(!out.report.bypassed, "expected localized composite, got {:?}", out.report);
        assert_eq!(out.output_path, out_path);
        assert!(!loc_bypass_path.exists(), "successful composite must remove fallback MP4");
        assert_eq!(out.report.output_dims, (src_w, src_h));
        assert_eq!(out.report.frames_processed, gen_n);
        assert!(out.report.peak_frame_chunk_bytes <= VIDEO_COMPOSITE_MAX_CHUNK_BYTES);

        let probed = Mp4Reader::probe(&out_path).unwrap();
        assert_eq!((probed.width, probed.height), (src_w, src_h));
        assert_eq!(probed.frame_count, Some(gen_n as u64));
        assert!(probed.has_audio, "audio must be preserved on composited MP4");

        // 2. Global edit auto-bypasses cleanly, deleting speculative composited MP4 and delivering fallback.
        let mut byp = StreamingVideoCompositor::start(
            StreamingCompositeConfig {
                orig_video_path: orig_path,
                gen_dims: (gen_w, gen_h),
                gen_fps: 24.0,
                composited_out_path: global_comp_path.clone(),
                bypass_out_path: global_bypass_path.clone(),
                composite: VideoCompositeConfig::auto(),
                auto_source_alignment: false,
                writer_template: tpl,
            },
            None,
        )
        .unwrap();
        for chunk in global_frames.chunks(4) {
            let mut packed = Vec::with_capacity(chunk.len() * gen_w as usize * gen_h as usize * 3);
            for f in chunk {
                packed.extend_from_slice(f);
            }
            byp.push_gen_rgb8_chunk_owned(packed, chunk.len()).unwrap();
        }
        let byp_out = byp.finish_verified(gen_n).unwrap();
        assert!(byp_out.report.bypassed, "global edit must auto-bypass: {:?}", byp_out.report);
        assert_eq!(byp_out.output_path, global_bypass_path);
        assert!(!global_comp_path.exists(), "auto-bypass must remove speculative composited MP4");
        assert_eq!(Mp4Reader::probe(&global_bypass_path).unwrap().frame_count, Some(gen_n as u64));
    }

    #[cfg(feature = "ffmpeg")]
    #[test]
    fn streaming_video_compositor_rejects_path_aliasing_and_preserves_audio() {
        if !crate::mux::ffmpeg_available() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let orig_path = dir.path().join("orig.mp4");
        let comp_path = dir.path().join("out_preserved_audio.mp4");
        let bypass_path = dir.path().join("bypass_unused.mp4");

        let (src_w, src_h) = (320u32, 180u32);
        let n_frames = 6usize;
        let orig_frames: Vec<Vec<u8>> = (0..n_frames)
            .map(|t| make_textured_scene_frame(src_w as usize, src_h as usize, t))
            .collect();

        let mut ow = Mp4StreamWriter::start(
            Mp4StreamWriterConfig::new(&orig_path, src_w, src_h)
                .with_fps(24)
                .with_crf(8)
                .with_preset("ultrafast"),
            None,
        )
        .unwrap();
        for f in &orig_frames {
            ow.push_rgb8_chunk(f, 1).unwrap();
        }
        ow.finish().unwrap();

        let audio_len = 8_000usize; // 0.25 s @ 32 kHz
        let tone: Vec<f32> = (0..audio_len)
            .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 32_000.0).sin())
            .collect();
        let gen_frames: Vec<Vec<u8>> = orig_frames
            .iter()
            .enumerate()
            .map(|(t, orig_f)| {
                apply_h3_dark_contrast_and_local_edit(
                    orig_f,
                    src_w as usize,
                    src_h as usize,
                    src_w as usize,
                    src_h as usize,
                    0.62 + (t as f64) * 0.008,
                    0.50,
                    0.09,
                    0.20,
                    -4.0,
                )
            })
            .collect();
        let tpl = Mp4StreamWriterConfig::new(&bypass_path, src_w, src_h)
            .with_fps(24)
            .with_preset("ultrafast");

        // 1. Path-aliasing guards reject overwriting the source or sharing composited/bypass paths.
        let alias_comp_orig = StreamingVideoCompositor::start(
            StreamingCompositeConfig {
                orig_video_path: orig_path.clone(),
                gen_dims: (src_w, src_h),
                gen_fps: 24.0,
                composited_out_path: orig_path.clone(),
                bypass_out_path: bypass_path.clone(),
                composite: VideoCompositeConfig::auto(),
                auto_source_alignment: false,
                writer_template: tpl.clone(),
            },
            None,
        )
        .err()
        .expect("composited_out_path == orig_video_path must fail");
        assert!(
            matches!(alias_comp_orig, MediaError::Config(ref msg) if msg.contains("overwrite its source")),
            "expected Config aliasing error for composited == orig, got {alias_comp_orig:?}"
        );
        let alias_bypass_orig = StreamingVideoCompositor::start(
            StreamingCompositeConfig {
                orig_video_path: orig_path.clone(),
                gen_dims: (src_w, src_h),
                gen_fps: 24.0,
                composited_out_path: comp_path.clone(),
                bypass_out_path: orig_path.clone(),
                composite: VideoCompositeConfig::auto(),
                auto_source_alignment: false,
                writer_template: tpl.clone(),
            },
            None,
        )
        .err()
        .expect("bypass_out_path == orig_video_path must fail");
        assert!(
            matches!(alias_bypass_orig, MediaError::Config(ref msg) if msg.contains("overwrite its source")),
            "expected Config aliasing error for bypass == orig, got {alias_bypass_orig:?}"
        );
        let alias_same_out = StreamingVideoCompositor::start(
            StreamingCompositeConfig {
                orig_video_path: orig_path.clone(),
                gen_dims: (src_w, src_h),
                gen_fps: 24.0,
                composited_out_path: comp_path.clone(),
                bypass_out_path: comp_path.clone(),
                composite: VideoCompositeConfig::auto(),
                auto_source_alignment: false,
                writer_template: tpl.clone(),
            },
            None,
        )
        .err()
        .expect("composited_out_path == bypass_out_path must fail");
        assert!(
            matches!(alias_same_out, MediaError::Config(ref msg) if msg.contains("distinct")),
            "expected Config aliasing error for composited == bypass, got {alias_same_out:?}"
        );

        // 2. Streaming compositor preserves the supplied audio track cleanly.
        let mut comp = StreamingVideoCompositor::start(
            StreamingCompositeConfig {
                orig_video_path: orig_path,
                gen_dims: (src_w, src_h),
                gen_fps: 24.0,
                composited_out_path: comp_path.clone(),
                bypass_out_path: bypass_path.clone(),
                composite: VideoCompositeConfig::auto(),
                auto_source_alignment: false,
                writer_template: tpl,
            },
            Some((&tone, &tone)),
        )
        .unwrap();
        let mut packed = Vec::with_capacity(n_frames * src_w as usize * src_h as usize * 3);
        for f in &gen_frames {
            packed.extend_from_slice(f);
        }
        comp.push_gen_rgb8_chunk_owned(packed, n_frames).unwrap();
        let out = comp.finish_verified(n_frames).unwrap();
        assert!(!out.report.bypassed, "expected localized composite, got {:?}", out.report);
        assert_eq!(out.report.frames_processed, n_frames);
        assert_eq!(out.output_path, comp_path);
        assert!(!bypass_path.exists());
        let probed = Mp4Reader::probe(&comp_path).unwrap();
        assert_eq!((probed.width, probed.height), (src_w, src_h));
        assert_eq!(probed.frame_count, Some(n_frames as u64));
        assert!(probed.has_audio, "streaming compositor must preserve audio");
        let decoded_audio = Mp4Reader::read_audio_stereo_f32(&comp_path, 32_000, None, None).unwrap();
        assert!(!decoded_audio.left.is_empty());
        let rms = (decoded_audio.left.iter().map(|v| v * v).sum::<f32>()
            / decoded_audio.left.len() as f32)
            .sqrt();
        assert!(rms > 0.05, "preserved audio unexpectedly silent (rms={rms})");
    }

    #[test]
    fn cover_crop_outer_margins_keep_untouched_bit_exact_and_extend_edited_subject_edges() {
        // Case A: Studio-style vertical CoverCrop strips (640x360 -> 640x352 => top/bottom 4 px
        // strips outside active_region) with a swapped dark green sweater crossing the bottom edge
        // over a bright white/blue original shirt.
        let (src_w, src_h) = (640usize, 360usize);
        let (gen_w_v, gen_h_v) = (640usize, 352usize);
        let n_frames = 3usize;

        let mut orig_v: Vec<Vec<u8>> = (0..n_frames)
            .map(|t| make_textured_scene_frame(src_w, src_h, t))
            .collect();
        // Paint bright white/blue original shirt across x=360..480, y=240..360 (crossing bottom crop!).
        for frame in &mut orig_v {
            for y in 240..src_h {
                for x in 360..480 {
                    let p = (y * src_w + x) * 3;
                    frame[p] = 242;
                    frame[p + 1] = 246;
                    frame[p + 2] = 250;
                }
            }
        }
        let gen_v: Vec<Vec<u8>> = orig_v
            .iter()
            .map(|orig| {
                let mut edited = orig.clone();
                // Replace the bright shirt with a dark forest-green sweater all the way to the bottom!
                for y in 240..src_h {
                    for x in 360..480 {
                        let p = (y * src_w + x) * 3;
                        edited[p] = 26;
                        edited[p + 1] = 74;
                        edited[p + 2] = 44;
                    }
                }
                // Apply H3-like global darkening/contrast shift.
                for b in &mut edited {
                    *b = (f32::from(*b) * 1.10 - 16.0).clamp(0.0, 255.0).round() as u8;
                }
                resize_cover_crop_rgb8(
                    &edited,
                    src_w,
                    src_h,
                    gen_w_v,
                    gen_h_v,
                    RoundingMode::HalfAwayFromZero,
                )
                .unwrap()
            })
            .collect();

        let orig_v_refs: Vec<&[u8]> = orig_v.iter().map(Vec::as_slice).collect();
        let gen_v_refs: Vec<&[u8]> = gen_v.iter().map(Vec::as_slice).collect();
        let (out_v_opt, rep_v) = composite_video_rgb8_frames(
            &orig_v_refs,
            (src_w as u32, src_h as u32),
            &gen_v_refs,
            (gen_w_v as u32, gen_h_v as u32),
            &VideoCompositeConfig::auto(),
        )
        .unwrap();
        assert!(!rep_v.bypassed, "unexpected vertical bypass: {rep_v:?}");
        assert!(
            rep_v.active_region.y > 0 && rep_v.active_region.y + rep_v.active_region.height < src_h,
            "expected top/bottom CoverCrop strips: {:?}",
            rep_v.active_region
        );
        let out_v = out_v_opt.unwrap();
        let bottom_strip_y0 = rep_v.active_region.y + rep_v.active_region.height;

        // 1. Untouched top strip (entire row) and untouched left side of bottom strip stay 100% BIT-EXACT!
        for t in 0..n_frames {
            for y in 0..rep_v.active_region.y {
                let row = y * src_w * 3;
                assert_eq!(
                    &out_v[t][row..row + src_w * 3],
                    &orig_v[t][row..row + src_w * 3],
                    "untouched top CoverCrop strip must stay 100% bit-exact"
                );
            }
            for y in bottom_strip_y0..src_h {
                for x in 0..200 {
                    let p = (y * src_w + x) * 3;
                    assert_eq!(
                        &out_v[t][p..p + 3],
                        &orig_v[t][p..p + 3],
                        "untouched bottom CoverCrop strip at ({x},{y}) must stay 100% bit-exact"
                    );
                }
            }
            // 2. Edited bottom strip under dark green sweater (x=385..455) must extend dark green,
            //    NEVER bleeding the bright white/blue original shirt (RGB ~245)!
            for y in bottom_strip_y0..src_h {
                for x in 385..455 {
                    let p = (y * src_w + x) * 3;
                    let px = &out_v[t][p..p + 3];
                    assert!(
                        px[0] < 70 && px[1] > px[0] && px[1] < 120 && px[2] < 85,
                        "old bright shirt bled into bottom CoverCrop strip at ({x},{y}): {px:?}"
                    );
                }
            }
        }

        // Case B: Bridge-style horizontal CoverCrop strips (640x360 -> 448x256 => left/right 5 px
        // strips outside active_region) with a swapped dark green sleeve exiting the right edge
        // over a bright tan forearm.
        let (gen_w_h, gen_h_h) = (448usize, 256usize);
        let mut orig_h = orig_v;
        for frame in &mut orig_h {
            // Paint bright tan forearm on right border x=560..640, y=130..230.
            for y in 130..230 {
                for x in 560..src_w {
                    let p = (y * src_w + x) * 3;
                    frame[p] = 228;
                    frame[p + 1] = 176;
                    frame[p + 2] = 138;
                }
            }
        }
        let gen_h: Vec<Vec<u8>> = orig_h
            .iter()
            .map(|orig| {
                let mut edited = orig.clone();
                // Replace the tan forearm with a dark green sleeve exiting the right border!
                for y in 130..230 {
                    for x in 560..src_w {
                        let p = (y * src_w + x) * 3;
                        edited[p] = 24;
                        edited[p + 1] = 72;
                        edited[p + 2] = 40;
                    }
                }
                for b in &mut edited {
                    *b = (f32::from(*b) * 1.10 - 16.0).clamp(0.0, 255.0).round() as u8;
                }
                resize_cover_crop_rgb8(
                    &edited,
                    src_w,
                    src_h,
                    gen_w_h,
                    gen_h_h,
                    RoundingMode::HalfAwayFromZero,
                )
                .unwrap()
            })
            .collect();

        let orig_h_refs: Vec<&[u8]> = orig_h.iter().map(Vec::as_slice).collect();
        let gen_h_refs: Vec<&[u8]> = gen_h.iter().map(Vec::as_slice).collect();
        let (out_h_opt, rep_h) = composite_video_rgb8_frames(
            &orig_h_refs,
            (src_w as u32, src_h as u32),
            &gen_h_refs,
            (gen_w_h as u32, gen_h_h as u32),
            &VideoCompositeConfig::auto(),
        )
        .unwrap();
        assert!(!rep_h.bypassed, "unexpected horizontal bypass: {rep_h:?}");
        assert!(
            rep_h.active_region.x > 0 && rep_h.active_region.x + rep_h.active_region.width < src_w,
            "expected left/right CoverCrop strips: {:?}",
            rep_h.active_region
        );
        let out_h = out_h_opt.unwrap();
        let right_strip_x0 = rep_h.active_region.x + rep_h.active_region.width;

        for t in 0..n_frames {
            // Untouched left strip and untouched top portion of right strip stay 100% BIT-EXACT.
            for y in 0..src_h {
                for x in 0..rep_h.active_region.x {
                    let p = (y * src_w + x) * 3;
                    assert_eq!(&out_h[t][p..p + 3], &orig_h[t][p..p + 3]);
                }
            }
            for y in 0..70 {
                for x in right_strip_x0..src_w {
                    let p = (y * src_w + x) * 3;
                    assert_eq!(&out_h[t][p..p + 3], &orig_h[t][p..p + 3]);
                }
            }
            // Right strip where dark green sleeve exits (y=155..205) extends dark green,
            // NEVER protruding the bright tan forearm (R ~228)!
            for y in 155..205 {
                for x in right_strip_x0..src_w {
                    let p = (y * src_w + x) * 3;
                    let px = &out_h[t][p..p + 3];
                    assert!(
                        px[0] < 70 && px[1] > px[0] && px[1] < 120 && px[2] < 85,
                        "old tan forearm bled into right CoverCrop strip at ({x},{y}): {px:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn grade_fit_smoothstep_eliminates_corr_035_and_variance_step_cliffs() {
        // Sweep correlation continuously across the former 0.35 cliff with strong target slope (1.30)
        // and verify per-step gain jumps stay tiny (C¹ smooth, never popping abruptly).
        let hw = 1024usize;
        let inliers: Vec<usize> = (0..hw).collect();
        let x: Vec<f32> = (0..hw)
            .map(|i| 0.5 + 0.15 * ((i as f32) * 0.11).sin())
            .collect();
        // Orthogonal zero-mean wave for blending correlation continuously from 0.10 to 0.80.
        let z: Vec<f32> = (0..hw)
            .map(|i| 0.15 * ((i as f32) * 0.29 + 0.7).cos())
            .collect();
        let mut prev_gain = None::<f32>;
        let mut max_step = 0.0_f32;
        let mut gains = Vec::new();
        for step in 0..=40 {
            let mix = 0.05 + (step as f32) * 0.02;
            let noise = (1.0 - mix * mix).max(0.0).sqrt();
            let mut gen_chw = vec![0.0_f32; 3 * hw];
            let mut orig_chw = vec![0.0_f32; 3 * hw];
            for i in 0..hw {
                let gx = x[i].clamp(0.0, 1.0);
                // Slope > 1.0 when correlated: y = 0.5 + 1.3 * (mix * (x - 0.5) + noise * z)
                let oy = (0.5 + 1.3 * (mix * (gx - 0.5) + noise * z[i])).clamp(0.0, 1.0);
                for c in 0..3 {
                    gen_chw[c * hw + i] = gx;
                    orig_chw[c * hw + i] = oy;
                }
            }
            let grade = fit_robust_rgb_grade(&orig_chw, &gen_chw, &inliers, hw, hw);
            let g = grade.gain[0];
            if let Some(pg) = prev_gain {
                max_step = max_step.max((g - pg).abs());
            }
            prev_gain = Some(g);
            gains.push(g);
        }
        assert!(
            max_step < 0.04,
            "smoothstep grade must not have a cliff across corr=0.35 (max step {max_step:.4}, gains={gains:?})"
        );
        assert!(
            (*gains.first().unwrap() - 1.0).abs() < 1e-5,
            "low-correlation frame must stay near gain=1.0, got {}",
            gains[0]
        );
        assert!(
            *gains.last().unwrap() > 1.05,
            "high-correlation frame must still recover slope > 1.0, got {}",
            gains.last().unwrap()
        );
    }

    #[test]
    fn area_pruning_preserves_1px_hair_strands_and_drops_specks() {
        let (w, h) = (64usize, 64usize);
        let mut mask = vec![false; w * h];
        // 1. Isolated 1-px, 2-px, and 3-px specks (area <= 3) -> must be pruned.
        mask[5 * w + 5] = true;
        mask[10 * w + 10] = true;
        mask[10 * w + 11] = true;
        mask[15 * w + 15] = true;
        mask[15 * w + 16] = true;
        mask[16 * w + 15] = true;
        // 2. Thin 1-px wide diagonal hair/VFX strand of length 12 (8-connected) -> must survive!
        for k in 0..12 {
            mask[(25 + k) * w + (20 + k)] = true;
        }
        // 3. Thin 1-px vertical blade of length 8 -> must survive!
        for k in 0..8 {
            mask[(30 + k) * w + 50] = true;
        }

        let cleaned = prune_small_components(&mask, w, h, MIN_COMPONENT_AREA);
        assert!(!cleaned[5 * w + 5], "1-px speck must be pruned");
        assert!(!cleaned[10 * w + 10] && !cleaned[10 * w + 11], "2-px speck must be pruned");
        assert!(!cleaned[15 * w + 15], "3-px speck must be pruned");
        for k in 0..12 {
            assert!(
                cleaned[(25 + k) * w + (20 + k)],
                "1-px diagonal hair strand pixel {k} must survive area pruning"
            );
        }
        for k in 0..8 {
            assert!(
                cleaned[(30 + k) * w + 50],
                "1-px vertical strand pixel {k} must survive area pruning"
            );
        }
    }

    #[test]
    fn moving_subject_has_no_5frame_motion_halo_and_stationary_dropout_bridges() {
        let (w, h) = (192usize, 108usize);
        let n_frames = 7usize;
        let orig_owned: Vec<Vec<u8>> = (0..n_frames)
            .map(|t| make_textured_scene_frame(w, h, t))
            .collect();

        // Fast-moving edited disk jumping 24 px/frame horizontally (`x = 24, 48, 72, 96, 120, 144, 168`)
        // so at center frame t=3 (x=96), the old t-2 position (x=48) and t-1 position (x=72) are
        // strictly untouched native background!
        let mut gen_owned: Vec<Vec<u8>> = Vec::with_capacity(n_frames);
        for t in 0..n_frames {
            let cx = 24 + t * 24;
            let cy = h / 2;
            let mut f = orig_owned[t].clone();
            for y in cy.saturating_sub(7)..=(cy + 7).min(h - 1) {
                for x in cx.saturating_sub(7)..=(cx + 7).min(w - 1) {
                    let dx = x as isize - cx as isize;
                    let dy = y as isize - cy as isize;
                    if dx * dx + dy * dy <= 49 {
                        let p = (y * w + x) * 3;
                        f[p] = 235;
                        f[p + 1] = 35;
                        f[p + 2] = 35;
                    }
                }
            }
            // Stationary edited badge at (x=160, y=22) present on all frames EXCEPT a 1-frame
            // dropout on frame t=3 (must be bridged by bracketed consensus!).
            if t != 3 {
                for y in 16..28 {
                    for x in 154..166 {
                        let p = (y * w + x) * 3;
                        f[p] = 230;
                        f[p + 1] = 210;
                        f[p + 2] = 30;
                    }
                }
            }
            gen_owned.push(f);
        }

        let orig_refs: Vec<&[u8]> = orig_owned.iter().map(Vec::as_slice).collect();
        let gen_refs: Vec<&[u8]> = gen_owned.iter().map(Vec::as_slice).collect();
        let mut cfg = VideoCompositeConfig::auto();
        cfg.grow_fraction = 0.005; // tight feather (~1 px) to isolate temporal mask core behavior
        let (out_opt, rep) =
            composite_video_rgb8_frames(&orig_refs, (w as u32, h as u32), &gen_refs, (w as u32, h as u32), &cfg)
                .unwrap();
        assert!(!rep.bypassed, "unexpected bypass: {rep:?}");
        let out = out_opt.unwrap();

        // 1. At frame t=3, prior moving-subject sites (x=48 from t=1, x=72 from t=2) and future
        //    sites (x=120 from t=4, x=144 from t=5) MUST remain 100% bit-exact untouched source!
        for stale_x in [48usize, 72, 120, 144] {
            let p = ((h / 2) * w + stale_x) * 3;
            assert_eq!(
                &out[3][p..p + 3],
                &orig_owned[3][p..p + 3],
                "moving subject left motion halo at stale x={stale_x} on frame 3"
            );
        }
        // 2. Current moving-subject center (x=96) on frame t=3 MUST retain the crimson edit.
        let p_cur = ((h / 2) * w + 96) * 3;
        assert!(
            out[3][p_cur] > 200 && out[3][p_cur + 1] < 60,
            "current subject center lost on frame 3: {:?}",
            &out[3][p_cur..p_cur + 3]
        );
        // 3. Stationary dropout site at frame t=3 (bridged by t=1,2 and t=4,5 on stable source)
        //    is covered by core (`alpha = 255`) in Pass 1 even when t=3 missed detection!
        let mut p1 = Pass1Runner::new(w, h, cfg, None);
        p1.push_measurement_batch(
            orig_owned.iter().cloned().zip(gen_owned.iter().cloned()).collect(),
        )
        .unwrap();
        let p1_res = p1.finish().unwrap();
        assert_eq!(
            p1_res.alpha_maps[3][22 * w + 160],
            255,
            "1-frame stationary dropout must be bridged by bracketed temporal consensus"
        );
        assert_eq!(
            p1_res.alpha_maps[3][(h / 2) * w + 48],
            0,
            "t-2 moving subject site must have alpha=0 (zero motion halo)"
        );
        assert_eq!(
            p1_res.alpha_maps[3][(h / 2) * w + 72],
            0,
            "t-1 moving subject site must have alpha=0 (zero motion halo)"
        );
    }

    #[test]
    fn ring_lab_guard_rejects_non_still_halo_clamps_to_6_and_ramps_smoothly() {
        let (w, h) = (128usize, 128usize);
        let orig = make_textured_scene_frame(w, h, 0);
        // Strong blue glow halo (`de >> 6.0`) covering the entire annular ring around a neutral gray
        // edited square -> must NOT produce a large opposite-tint ring shift!
        let mut gen_halo = orig.clone();
        for y in 24..104 {
            for x in 24..104 {
                let p = (y * w + x) * 3;
                if (44..84).contains(&y) && (44..84).contains(&x) {
                    gen_halo[p] = 180;
                    gen_halo[p + 1] = 180;
                    gen_halo[p + 2] = 180;
                } else {
                    // Bright blue halo (`de > 15`) immediately surrounding the square.
                    gen_halo[p] = orig[p].saturating_sub(15);
                    gen_halo[p + 1] = orig[p + 1].saturating_sub(15);
                    gen_halo[p + 2] = orig[p + 2].saturating_add(70);
                }
            }
        }
        let cfg = VideoCompositeConfig::forced();
        let mut p1 = Pass1Runner::new(w, h, cfg, None);
        p1.push_measurement_batch(vec![(orig.clone(), gen_halo)]).unwrap();
        let res = p1.finish().unwrap();
        if let Some([dl, da, db]) = res.ring_labs[0] {
            assert!(
                dl.abs() <= MAX_RING_LAB_CHANNEL_SHIFT + 1e-4
                    && da.abs() <= MAX_RING_LAB_CHANNEL_SHIFT + 1e-4
                    && db.abs() <= MAX_RING_LAB_CHANNEL_SHIFT + 1e-4,
                "ring Lab shift exceeded ±6.0 channel cap: {:?}",
                [dl, da, db]
            );
            // Because blue-halo pixels have `de >= 6.0`, they are excluded from the still ring.
            assert!(
                db.abs() < 2.0,
                "non-still blue glow halo should not bias ring Δb*: got {db:.2}"
            );
        }

        // Verify `smooth_ring_lab_sequence` decays smoothly into `None` without popping.
        let raw = vec![
            Some([4.0, 0.0, 0.0]),
            Some([4.0, 0.0, 0.0]),
            Some([4.0, 0.0, 0.0]),
            None,
            None,
            None,
            None,
            None,
        ];
        let smoothed = smooth_ring_lab_sequence(&raw, 4);
        let vals: Vec<f32> = smoothed.iter().map(|e| e.map_or(0.0, |v| v[0])).collect();
        for pair in vals.windows(2) {
            assert!(
                pair[1] <= pair[0] + 1e-4 && (pair[0] - pair[1]).abs() < 1.5,
                "ring EMA must decay monotonically without popping into None: {vals:?}"
            );
        }
    }

    #[test]
    fn recommended_source_alignment_uses_stretch_for_16_9_and_9_16_within_3_5_pct() {
        // 16:9 1080p / 1440p / 4K vs H3 1344x768 (`1.59% <= 3.5%`) -> Stretch (zero border crop/smear!).
        assert_eq!(recommended_source_alignment((1920, 1080), (1344, 768)), VideoSourceAlignment::Stretch);
        assert_eq!(recommended_source_alignment((2560, 1440), (1344, 768)), VideoSourceAlignment::Stretch);
        assert_eq!(recommended_source_alignment((3840, 2160), (1344, 768)), VideoSourceAlignment::Stretch);
        // 32-px-snapped 720p (`1280x720 -> 1280x704`, 2.22%) and 480p (`854x480 -> 832x480`, 2.64%) -> Stretch.
        assert_eq!(recommended_source_alignment((1280, 720), (1280, 704)), VideoSourceAlignment::Stretch);
        assert_eq!(recommended_source_alignment((854, 480), (832, 480)), VideoSourceAlignment::Stretch);
        // 9:16 portrait 1080x1920 / 2160x3840 / 720x1280 vs H3 canvases -> Stretch.
        assert_eq!(recommended_source_alignment((1080, 1920), (768, 1344)), VideoSourceAlignment::Stretch);
        assert_eq!(recommended_source_alignment((2160, 3840), (768, 1344)), VideoSourceAlignment::Stretch);
        assert_eq!(recommended_source_alignment((720, 1280), (704, 1280)), VideoSourceAlignment::Stretch);
        // Larger mismatches (`> 3.5%`, e.g. 4% square mismatch, 16:10, or 4:3 vs 16:9) -> CoverCrop.
        assert_eq!(recommended_source_alignment((1040, 1000), (1000, 1000)), VideoSourceAlignment::CoverCrop);
        assert_eq!(recommended_source_alignment((1920, 1200), (1344, 768)), VideoSourceAlignment::CoverCrop);
        assert_eq!(recommended_source_alignment((1600, 1200), (1344, 768)), VideoSourceAlignment::CoverCrop);
    }

    #[cfg(feature = "ffmpeg")]
    #[test]
    fn streaming_video_compositor_inherits_limited_tv_color_range_from_source_plate() {
        if !crate::mux::ffmpeg_available() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let orig_tv = dir.path().join("orig_tv.mp4");
        let out_path = dir.path().join("composited_tv.mp4");
        let bypass_path = dir.path().join("bypass_tv.mp4");

        let (w, h) = (320u32, 180u32);
        let n_frames = 4usize;
        let orig_frames: Vec<Vec<u8>> = (0..n_frames)
            .map(|t| make_textured_scene_frame(w as usize, h as usize, t))
            .collect();

        // Source plate written in standard broadcast Limited (`tv`) range.
        let mut ow = Mp4StreamWriter::start(
            Mp4StreamWriterConfig::new(&orig_tv, w, h)
                .with_fps(24)
                .with_crf(8)
                .with_preset("ultrafast")
                .with_color_range(VideoColorRange::Limited),
            None,
        )
        .unwrap();
        for f in &orig_frames {
            ow.push_rgb8_chunk(f, 1).unwrap();
        }
        ow.finish().unwrap();
        assert_eq!(Mp4Reader::probe(&orig_tv).unwrap().color_range.as_deref(), Some("tv"));

        let mut packed_gen = Vec::with_capacity(n_frames * w as usize * h as usize * 3);
        for orig_f in &orig_frames {
            let gen_f = apply_h3_dark_contrast_and_local_edit(
                orig_f, w as usize, h as usize, w as usize, h as usize,
                0.62, 0.50, 0.09, 0.20, -4.0,
            );
            packed_gen.extend_from_slice(&gen_f);
        }

        let template_pc = Mp4StreamWriterConfig::new(&bypass_path, w, h)
            .for_keeping()
            .with_color_range(VideoColorRange::Full);
        let mut comp = StreamingVideoCompositor::start(
            StreamingCompositeConfig {
                orig_video_path: orig_tv,
                gen_dims: (w, h),
                gen_fps: 24.0,
                composited_out_path: out_path.clone(),
                bypass_out_path: bypass_path.clone(),
                composite: VideoCompositeConfig::auto(),
                auto_source_alignment: false,
                writer_template: template_pc,
            },
            None,
        )
        .unwrap();
        comp.push_gen_rgb8_chunk_owned(packed_gen, n_frames).unwrap();
        let out = comp.finish_verified(n_frames).unwrap();
        assert!(!out.report.bypassed, "expected localized composite, got {:?}", out.report);
        assert_eq!(out.output_path, out_path);
        assert!(!bypass_path.exists());
        assert_eq!(
            Mp4Reader::probe(&out_path).unwrap().color_range.as_deref(),
            Some("tv"),
            "composited MP4 must inherit Limited (tv) color range from source plate"
        );
    }

    #[test]
    fn roi_lanczos_composite_is_bit_exact_vs_full_frame_across_stretch_cover_crop_and_zero_alpha() {
        let cases = [
            ("stretch_localized", (640u32, 360u32), (448u32, 256u32), VideoSourceAlignment::Stretch, (180usize, 260usize, 70usize, 150usize)),
            ("cover_crop_bottom_border", (640, 360), (640, 352), VideoSourceAlignment::CoverCrop, (210, 290, 170, 211)),
            ("cover_crop_right_border", (640, 360), (448, 256), VideoSourceAlignment::CoverCrop, (340, 383, 80, 160)),
            ("cover_crop_top_left_corner", (640, 360), (448, 256), VideoSourceAlignment::CoverCrop, (0, 42, 0, 40)),
            ("odd_dims_stretch_641x361", (641, 361), (448, 256), VideoSourceAlignment::Stretch, (160, 240, 80, 140)),
            ("single_px_roi", (640, 360), (448, 256), VideoSourceAlignment::Stretch, (192, 192, 108, 108)),
        ];

        for (label, src_dims, gen_dims, alignment, (ax0, ax1, ay0, ay1)) in cases {
            let mut cfg = VideoCompositeConfig::auto();
            cfg.source_alignment = alignment;
            let geom = resolve_geometry(src_dims, gen_dims, &cfg).unwrap();
            let out_w = (geom.src_w & !1).max(2);
            let out_h = (geom.src_h & !1).max(2);
            let out_bytes = out_w * out_h * 3;
            let luts = CompositeLuts::new(&geom);
            let plan = Lanczos3Plan::new(
                geom.gen_w,
                geom.gen_h,
                geom.region.width,
                geom.region.height,
            )
            .unwrap();

            let orig = make_textured_scene_frame(geom.src_w, geom.src_h, 2);
            let gen_native = apply_h3_dark_contrast_and_local_edit(
                &orig,
                geom.src_w,
                geom.src_h,
                geom.gen_w,
                geom.gen_h,
                0.62,
                0.55,
                0.15,
                0.22,
                -4.0,
            );
            let gen_full = resize_lanczos3_rgb8(
                &gen_native,
                geom.gen_w,
                geom.gen_h,
                geom.region.width,
                geom.region.height,
                RoundingMode::HalfAwayFromZero,
            )
            .unwrap();

            let mut alpha = vec![0u8; geom.mw * geom.mh];
            let x_end = ax1.min(geom.mw.saturating_sub(1));
            let y_end = ay1.min(geom.mh.saturating_sub(1));
            for my in ay0.min(y_end)..=y_end {
                for mx in ax0.min(x_end)..=x_end {
                    let edge = my == ay0 || my == y_end || mx == ax0 || mx == x_end;
                    alpha[my * geom.mw + mx] = if edge { 112 } else { 255 };
                }
            }
            let drift: DriftMap = (0..geom.mw * geom.mh).map(|i| [[0; 5], [0, 90, 120, 128, 128], [128, 200, 150, 140, 120], [255; 5]][(i / 7 + i / geom.mw / 5) % 4]).collect();
            let grade = FrameGrade {
                gain: [0.91, 0.94, 0.96],
                bias: [0.05, 0.03, 0.02],
            };
            let lab_shift = Some([2.5, -1.2, 0.8]);

            let mut full_out = vec![0u8; out_bytes];
            let mut roi_serial = vec![0u8; out_bytes];
            let mut roi_par = vec![0u8; out_bytes];
            let mut scratch = RoiCompositeScratch::default();

            composite_single_frame_native_roi(
                &orig,
                &gen_full,
                &alpha,
                &drift,
                grade,
                lab_shift,
                &geom,
                &luts,
                None,
                out_w,
                out_h,
                &mut full_out,
                &mut scratch,
                false,
            )
            .unwrap();
            composite_single_frame_native_roi(
                &orig,
                &gen_native,
                &alpha,
                &drift,
                grade,
                lab_shift,
                &geom,
                &luts,
                Some(&plan),
                out_w,
                out_h,
                &mut roi_serial,
                &mut scratch,
                false,
            )
            .unwrap();
            composite_single_frame_native_roi(
                &orig,
                &gen_native,
                &alpha,
                &drift,
                grade,
                lab_shift,
                &geom,
                &luts,
                Some(&plan),
                out_w,
                out_h,
                &mut roi_par,
                &mut scratch,
                true,
            )
            .unwrap();

            assert_eq!(
                roi_serial, full_out,
                "case {label}: ROI-only serial Lanczos composite must be 100% bit-exact vs full-frame"
            );
            assert_eq!(
                roi_par, full_out,
                "case {label}: ROI-only parallel Lanczos composite must be 100% bit-exact vs full-frame"
            );

            // All-zero alpha frame fast path must return 100% bit-exact untouched native source.
            let zero_alpha = vec![0u8; geom.mw * geom.mh];
            let mut zero_out = vec![0u8; out_bytes];
            let mut expected_zero = vec![0u8; out_bytes];
            copy_orig_to_out(&orig, geom.src_w, out_w, out_h, &mut expected_zero);
            composite_single_frame_native_roi(
                &orig,
                &gen_native,
                &zero_alpha,
                &drift,
                grade,
                lab_shift,
                &geom,
                &luts,
                Some(&plan),
                out_w,
                out_h,
                &mut zero_out,
                &mut scratch,
                false,
            )
            .unwrap();
            assert_eq!(
                zero_out, expected_zero,
                "case {label}: all-zero alpha fast path must copy native source bit-exact"
            );
        }
    }

    #[cfg(feature = "ffmpeg")]
    struct CapturePreEncodeSink {
        frame_bytes: usize,
        frames: Vec<Vec<u8>>,
        captured: Arc<std::sync::Mutex<Vec<Vec<u8>>>>,
    }

    #[cfg(feature = "ffmpeg")]
    impl CompositedChunkSink for CapturePreEncodeSink {
        fn push_chunk(&mut self, rgb8: Vec<u8>, frame_count: usize) -> Result<()> {
            assert_eq!(rgb8.len(), frame_count * self.frame_bytes);
            for frame in rgb8.chunks_exact(self.frame_bytes) {
                self.frames.push(frame.to_vec());
            }
            Ok(())
        }

        fn finish_verified(self, expected_frames: usize) -> Result<usize> {
            let written = self.frames.len();
            assert_eq!(written, expected_frames);
            *self.captured.lock().unwrap() = self.frames;
            Ok(written)
        }
    }

    #[cfg(feature = "ffmpeg")]
    #[test]
    fn streaming_video_compositor_matches_two_pass_and_handles_auto_bypass_and_hdr() {
        if !crate::mux::ffmpeg_available() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let orig_path = dir.path().join("orig_16x9.mp4");
        let stream_out = dir.path().join("stream_out.mp4");
        let stream_bypass = dir.path().join("stream_bypass.mp4");

        // 16 frames > win_radius(4) + color_ema_radius(4) = 8 so streaming emits mid-flight AND
        // flushes the tail at EOF! Include an untouched frame at t=0 and localized edit on t>=1.
        let (src_w, src_h) = (640u32, 360u32);
        let (gen_w, gen_h) = (448u32, 256u32);
        let n_frames = 16usize;
        let orig_frame_bytes = src_w as usize * src_h as usize * 3;
        let gen_frame_bytes = gen_w as usize * gen_h as usize * 3;
        let orig_frames: Vec<Vec<u8>> = (0..n_frames)
            .map(|t| make_textured_scene_frame(src_w as usize, src_h as usize, t))
            .collect();

        let mut ow = Mp4StreamWriter::start(
            Mp4StreamWriterConfig::new(&orig_path, src_w, src_h)
                .with_fps(24)
                .with_crf(6)
                .with_preset("ultrafast")
                .with_color_range(VideoColorRange::Limited),
            None,
        )
        .unwrap();
        for f in &orig_frames {
            ow.push_rgb8_chunk(f, 1).unwrap();
        }
        ow.finish().unwrap();

        // Decode the exact source RGB8 frames that `Mp4FrameStreamReader` delivers so both the
        // two-pass reference (`composite_video_rgb8_frames`) and `run_streaming_composite_worker`
        // receive identical pre-encode inputs.
        let decoded_orig = Mp4Reader::read_video_frames_rgb8(&orig_path, 0, None).unwrap();
        assert_eq!(decoded_orig.frame_count, n_frames);
        let orig_decoded_refs: Vec<&[u8]> = (0..n_frames)
            .map(|t| &decoded_orig.data[t * orig_frame_bytes..(t + 1) * orig_frame_bytes])
            .collect();

        let audio_len = n_frames * 32_000 / 24;
        let tone: Vec<f32> = (0..audio_len)
            .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 32_000.0).sin())
            .collect();

        let gen_frames: Vec<Vec<u8>> = orig_frames
            .iter()
            .enumerate()
            .map(|(t, orig_f)| {
                if t == 0 {
                    // Untouched frame at t=0 exercises zero-alpha / minimal-alpha fast path too.
                    resize_cover_crop_rgb8(
                        orig_f,
                        src_w as usize,
                        src_h as usize,
                        gen_w as usize,
                        gen_h as usize,
                        RoundingMode::HalfAwayFromZero,
                    )
                    .unwrap()
                } else {
                    apply_h3_dark_contrast_and_local_edit(
                        orig_f,
                        src_w as usize,
                        src_h as usize,
                        gen_w as usize,
                        gen_h as usize,
                        0.58 + (t as f64) * 0.006,
                        0.50,
                        0.09,
                        0.20,
                        -4.0,
                    )
                }
            })
            .collect();

        // 1. Localized edit: verify pixel-identical (exact `0` max abs diff pre-encode!) output
        //    between two-pass `composite_video_rgb8_frames` and single-pass
        //    `run_streaming_composite_worker` across BOTH `CoverCrop` and `Stretch`, then verify
        //    full end-to-end `StreamingVideoCompositor` MP4 delivery.
        for alignment in [VideoSourceAlignment::CoverCrop, VideoSourceAlignment::Stretch] {
            let mut cfg = VideoCompositeConfig::auto();
            cfg.source_alignment = alignment;
            let aligned_gen_frames: Vec<Vec<u8>> = if alignment == VideoSourceAlignment::CoverCrop {
                gen_frames.clone()
            } else {
                orig_frames
                    .iter()
                    .enumerate()
                    .map(|(t, orig_f)| {
                        let native_edited = if t == 0 {
                            orig_f.clone()
                        } else {
                            apply_h3_dark_contrast_and_local_edit(
                                orig_f,
                                src_w as usize,
                                src_h as usize,
                                src_w as usize,
                                src_h as usize,
                                0.58 + (t as f64) * 0.006,
                                0.50,
                                0.09,
                                0.20,
                                -4.0,
                            )
                        };
                        resize_lanczos3_rgb8(
                            &native_edited,
                            src_w as usize,
                            src_h as usize,
                            gen_w as usize,
                            gen_h as usize,
                            RoundingMode::HalfAwayFromZero,
                        )
                        .unwrap()
                    })
                    .collect()
            };

            let gen_refs: Vec<&[u8]> = aligned_gen_frames.iter().map(Vec::as_slice).collect();
            let (two_pass_frames_opt, rep_two) = composite_video_rgb8_frames(
                &orig_decoded_refs,
                (src_w, src_h),
                &gen_refs,
                (gen_w, gen_h),
                &cfg,
            )
            .unwrap();
            let two_pass_frames =
                two_pass_frames_opt.expect("two-pass localized edit must composite");
            assert!(!rep_two.bypassed, "{alignment:?}: two={rep_two:?}");

            // Capture the exact pre-encode RGB8 frames emitted by `run_streaming_composite_worker`
            // fed in 5-frame GPU VAE chunks (5 + 5 + 5 + 1 = 16) and assert exact `0` max abs diff!
            let (orig_probe, orig_times) = Mp4Reader::probe_frame_times(&orig_path).unwrap();
            let geom = resolve_geometry((src_w, src_h), (gen_w, gen_h), &cfg).unwrap();
            let orig_reader = Mp4FrameStreamReader::open(&orig_path, None, None, None).unwrap();
            let clock = StreamingSourceClock::new(orig_times, orig_probe.fps(), 24.0, 0.0);
            let orig_stream = ResampledSourceStream::new(orig_reader, clock);
            let lanczos_plan = (geom.gen_w != geom.region.width || geom.gen_h != geom.region.height)
                .then(|| {
                    Lanczos3Plan::new(
                        geom.gen_w,
                        geom.gen_h,
                        geom.region.width,
                        geom.region.height,
                    )
                })
                .transpose()
                .unwrap();
            let captured = Arc::new(std::sync::Mutex::new(Vec::new()));
            let capture_sink = CapturePreEncodeSink {
                frame_bytes: orig_frame_bytes,
                frames: Vec::new(),
                captured: Arc::clone(&captured),
            };
            let (tx, rx) = mpsc::sync_channel::<(Vec<u8>, usize)>(STREAMING_CHANNEL_CAPACITY);
            let cancelled = Arc::new(AtomicBool::new(false));
            let worker_handle = thread::spawn(move || {
                run_streaming_composite_worker(
                    rx,
                    cancelled,
                    orig_stream,
                    capture_sink,
                    geom,
                    (src_w, src_h),
                    (gen_w, gen_h),
                    (src_w, src_h),
                    orig_frame_bytes,
                    gen_frame_bytes,
                    orig_frame_bytes,
                    cfg,
                    lanczos_plan,
                    None,
                )
            });
            for chunk in aligned_gen_frames.chunks(5) {
                let mut packed = Vec::with_capacity(chunk.len() * gen_frame_bytes);
                for f in chunk {
                    packed.extend_from_slice(f);
                }
                tx.send((packed, chunk.len())).unwrap();
            }
            drop(tx);
            let WorkerOutcome::Composited {
                report: rep_worker,
                frames_written,
            } = worker_handle.join().unwrap().unwrap()
            else {
                panic!("{alignment:?}: expected WorkerOutcome::Composited");
            };
            assert_eq!(frames_written, n_frames);
            let streamed_pre_encode = captured.lock().unwrap().clone();
            assert_eq!(streamed_pre_encode.len(), two_pass_frames.len());
            let mut max_abs_diff = 0u8;
            for (t, (sf, tf)) in streamed_pre_encode
                .iter()
                .zip(two_pass_frames.iter())
                .enumerate()
            {
                assert_eq!(sf.len(), tf.len(), "{alignment:?}: frame {t} len mismatch");
                for (&a, &b) in sf.iter().zip(tf.iter()) {
                    max_abs_diff = max_abs_diff.max(a.abs_diff(b));
                }
                assert_eq!(
                    sf, tf,
                    "{alignment:?}: pre-encode composited frame {t} must be pixel-identical (0 max abs diff)"
                );
            }
            assert_eq!(max_abs_diff, 0);
            assert_eq!(
                rep_worker.mean_edited_fraction.to_bits(),
                rep_two.mean_edited_fraction.to_bits()
            );
            assert_eq!(
                rep_worker.median_changed_fraction.to_bits(),
                rep_two.median_changed_fraction.to_bits()
            );
            assert_eq!(
                rep_worker.median_still_half_residual_de.to_bits(),
                rep_two.median_still_half_residual_de.to_bits()
            );
            assert_eq!(rep_worker.mean_ring_lab_shift, rep_two.mean_ring_lab_shift);

            // End-to-end `StreamingVideoCompositor` MP4 encode check.
            let tpl = Mp4StreamWriterConfig::new(&stream_bypass, gen_w, gen_h)
                .with_fps(24)
                .with_color_range(VideoColorRange::Limited)
                .for_keeping();
            let s_comp_path = dir.path().join(format!("stream_comp_{alignment:?}.mp4"));
            let s_byp_path = dir.path().join(format!("stream_byp_{alignment:?}.mp4"));

            let mut compositor = StreamingVideoCompositor::start(
                StreamingCompositeConfig {
                    orig_video_path: orig_path.clone(),
                    gen_dims: (gen_w, gen_h),
                    gen_fps: 24.0,
                    composited_out_path: s_comp_path.clone(),
                    bypass_out_path: s_byp_path.clone(),
                    composite: cfg,
                    auto_source_alignment: false,
                    writer_template: tpl,
                },
                Some((&tone, &tone)),
            )
            .unwrap();
            for chunk in aligned_gen_frames.chunks(5) {
                let mut packed = Vec::with_capacity(chunk.len() * gen_frame_bytes);
                for f in chunk {
                    packed.extend_from_slice(f);
                }
                compositor.push_gen_rgb8_chunk_owned(packed, chunk.len()).unwrap();
            }
            let out = compositor.finish_verified(n_frames).unwrap();

            assert!(!out.report.bypassed, "{alignment:?}: stream={:?}", out.report);
            assert_eq!(out.output_path, s_comp_path);
            assert!(!s_byp_path.exists(), "localized edit must not leave fallback MP4 behind");
            assert_eq!(out.report.output_dims, rep_two.output_dims);
            assert_eq!(out.report.frames_processed, rep_two.frames_processed);
            assert_eq!(out.report.active_region, rep_two.active_region);
            assert_eq!(
                out.report.mean_edited_fraction.to_bits(),
                rep_two.mean_edited_fraction.to_bits()
            );
            assert_eq!(out.report.mean_ring_lab_shift, rep_two.mean_ring_lab_shift);
            let probe = Mp4Reader::probe(&out.output_path).unwrap();
            assert_eq!(
                (probe.width, probe.height, probe.frame_count),
                (src_w, src_h, Some(n_frames as u64))
            );
            assert!(probe.has_audio, "streaming composited MP4 must carry audio");
            assert_eq!(probe.color_range.as_deref(), Some("tv"));
        }

        // 2. Global relight in Auto mode: EOF bypass delivers the compact `for_keeping()` fallback
        //    MP4 encoded alongside the compositor, deletes speculative `composited_out_path`, and
        //    stays `splice::WRITTEN`-compatible!
        let global_frames: Vec<Vec<u8>> = gen_frames
            .iter()
            .map(|f| {
                f.chunks_exact(3)
                    .flat_map(|px| {
                        [
                            (f32::from(px[2]) * 0.4) as u8,
                            (f32::from(px[0]) * 0.4) as u8,
                            (f32::from(px[1]) * 1.2 + 70.0).min(255.0) as u8,
                        ]
                    })
                    .collect()
            })
            .collect();
        let keeping_tpl = Mp4StreamWriterConfig::new(&stream_bypass, gen_w, gen_h)
            .with_fps(24)
            .with_color_range(VideoColorRange::Limited)
            .for_keeping();
        let mut byp_comp = StreamingVideoCompositor::start(
            StreamingCompositeConfig {
                orig_video_path: orig_path.clone(),
                gen_dims: (gen_w, gen_h),
                gen_fps: 24.0,
                composited_out_path: stream_out.clone(),
                bypass_out_path: stream_bypass.clone(),
                composite: VideoCompositeConfig::auto(),
                auto_source_alignment: true,
                writer_template: keeping_tpl,
            },
            Some((&tone, &tone)),
        )
        .unwrap();
        for chunk in global_frames.chunks(4) {
            let mut packed = Vec::with_capacity(chunk.len() * gen_frame_bytes);
            for f in chunk {
                packed.extend_from_slice(f);
            }
            byp_comp.push_gen_rgb8_chunk_owned(packed, chunk.len()).unwrap();
        }
        let byp_out = byp_comp.finish_verified(n_frames).unwrap();
        assert!(byp_out.report.bypassed, "global relight must Auto-bypass: {:?}", byp_out.report);
        assert_eq!(byp_out.output_path, stream_bypass);
        assert!(!stream_out.exists(), "speculative composited MP4 must be removed on Auto bypass");
        assert!(byp_out.source_error.is_none());
        let byp_probe = Mp4Reader::probe(&stream_bypass).unwrap();
        assert_eq!(
            (byp_probe.width, byp_probe.height, byp_probe.frame_count),
            (gen_w, gen_h, Some(n_frames as u64))
        );
        assert!(byp_probe.has_audio);

        // Verify bypassed `for_keeping()` MP4 is directly `splice::WRITTEN`-compatible!
        // Use a >= 2 s part (`49` frames = 2.04 s @ 24 fps, matching `tests/splice.rs`): FFmpeg
        // 6.1's `acrossfade` emits 0 audio frames for parts shorter than 2 s.
        let part_path = dir.path().join("join_part.mp4");
        let part_frames = 49usize;
        let part_audio = vec![0.1f32; part_frames * 32_000 / 24];
        let mut pw = Mp4StreamWriter::start(
            Mp4StreamWriterConfig::new(&part_path, gen_w, gen_h)
                .with_fps(24)
                .with_color_range(VideoColorRange::Limited)
                .for_splicing(),
            Some((&part_audio, &part_audio)),
        )
        .unwrap();
        pw.push_rgb8_chunk(&vec![128u8; part_frames * gen_frame_bytes], part_frames).unwrap();
        pw.finish().unwrap();
        let spliced = crate::splice::splice_video(
            &stream_bypass,
            &part_path,
            &dir.path().join("spliced_bypass.mp4"),
            crate::splice::SpliceAt {
                start_s: n_frames as f64 / 24.0,
                end_s: None,
                overlap_s: 1.0 / 24.0,
            },
        )
        .unwrap();
        assert_eq!(
            spliced.encoded_again, None,
            "Auto-bypassed streaming composite MP4 must stay splice::WRITTEN-compatible"
        );

        // 3. HDR pre-bypass (`smpte2084` / PQ transfer characteristic): Auto mode pre-bypasses
        //    immediately before opening `orig` frame decode; forced mode still composites.
        let hdr_orig = dir.path().join("orig_hdr_pq.mp4");
        assert!(
            std::process::Command::new("ffmpeg")
                .args([
                    "-y", "-loglevel", "error",
                    "-f", "lavfi", "-i", "testsrc2=s=320x192:r=24:d=0.5",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    "-colorspace", "bt2020nc", "-color_primaries", "bt2020",
                    "-color_trc", "smpte2084", "-color_range", "tv",
                ])
                .arg(&hdr_orig)
                .status()
                .unwrap()
                .success()
        );
        let hdr_probe = Mp4Reader::probe(&hdr_orig).unwrap();
        assert!(hdr_probe.is_hdr(), "expected PQ HDR probe, got {:?}", hdr_probe.color_transfer);

        let hdr_comp_path = dir.path().join("hdr_should_not_exist.mp4");
        let hdr_byp_path = dir.path().join("hdr_bypass.mp4");
        let hdr_tpl = Mp4StreamWriterConfig::new(&hdr_byp_path, 320, 192)
            .with_fps(24)
            .with_color_range(VideoColorRange::Limited)
            .for_keeping();
        let mut hdr_stream = StreamingVideoCompositor::start(
            StreamingCompositeConfig {
                orig_video_path: hdr_orig.clone(),
                gen_dims: (320, 192),
                gen_fps: 24.0,
                composited_out_path: hdr_comp_path.clone(),
                bypass_out_path: hdr_byp_path.clone(),
                composite: VideoCompositeConfig::auto(),
                auto_source_alignment: true,
                writer_template: hdr_tpl.clone(),
            },
            None,
        )
        .unwrap();
        hdr_stream
            .push_gen_rgb8_chunk_owned(vec![96u8; 12 * 320 * 192 * 3], 12)
            .unwrap();
        let hdr_out = hdr_stream.finish_verified(12).unwrap();
        assert!(hdr_out.report.bypassed, "HDR source must pre-bypass in Auto mode");
        assert_eq!(
            hdr_out.report.bypass_reason.as_deref(),
            Some("the source video uses HDR colorimetry")
        );
        assert_eq!(hdr_out.output_path, hdr_byp_path);
        assert!(!hdr_comp_path.exists(), "HDR pre-bypass must never create composited MP4");

        // Forced (`On`) mode still honors explicit caller override on HDR plates.
        let hdr_forced_comp = dir.path().join("hdr_forced_comp.mp4");
        let hdr_forced_byp = dir.path().join("hdr_forced_byp.mp4");
        let mut hdr_forced = StreamingVideoCompositor::start(
            StreamingCompositeConfig {
                orig_video_path: hdr_orig,
                gen_dims: (320, 192),
                gen_fps: 24.0,
                composited_out_path: hdr_forced_comp.clone(),
                bypass_out_path: hdr_forced_byp.clone(),
                composite: VideoCompositeConfig::forced(),
                auto_source_alignment: true,
                writer_template: hdr_tpl,
            },
            None,
        )
        .unwrap();
        hdr_forced
            .push_gen_rgb8_chunk_owned(vec![96u8; 12 * 320 * 192 * 3], 12)
            .unwrap();
        let hdr_forced_out = hdr_forced.finish_verified(12).unwrap();
        assert!(!hdr_forced_out.report.bypassed, "forced() must not auto-bypass HDR plate");
        assert_eq!(hdr_forced_out.output_path, hdr_forced_comp);
        assert!(hdr_forced_comp.exists());
        assert!(!hdr_forced_byp.exists());

        // Verify `Mp4Probe::is_hdr()` parity across transfer/primaries/space tags (case-insensitive).
        let sdr_probe = Mp4Reader::probe(&orig_path).unwrap();
        assert!(!sdr_probe.is_hdr(), "BT.709 SDR clip must not be flagged HDR");
        let mut p_bt2020_prim = sdr_probe.clone();
        p_bt2020_prim.color_primaries = Some(" BT2020 ".into());
        assert!(p_bt2020_prim.is_hdr());
        let mut p_bt2020_nc = sdr_probe.clone();
        p_bt2020_nc.color_space = Some("bt2020nc".into());
        assert!(p_bt2020_nc.is_hdr());
        let mut p_bt2020_c = sdr_probe.clone();
        p_bt2020_c.color_space = Some("BT2020C".into());
        assert!(p_bt2020_c.is_hdr());
        let mut p_hlg = sdr_probe.clone();
        p_hlg.color_transfer = Some(" ARIB-STD-B67 ".into());
        assert!(p_hlg.is_hdr());

        // 4. Short-clip sliding-window boundaries (`n = 1, 8, 9` around `win_radius + color_ema_radius = 8`).
        for short_n in [1usize, 8, 9] {
            let short_comp = dir.path().join(format!("short_{short_n}_comp.mp4"));
            let short_byp = dir.path().join(format!("short_{short_n}_byp.mp4"));
            let short_tpl = Mp4StreamWriterConfig::new(&short_byp, gen_w, gen_h)
                .with_fps(24)
                .with_color_range(VideoColorRange::Limited)
                .for_keeping();
            let mut sc = StreamingVideoCompositor::start(
                StreamingCompositeConfig {
                    orig_video_path: orig_path.clone(),
                    gen_dims: (gen_w, gen_h),
                    gen_fps: 24.0,
                    composited_out_path: short_comp.clone(),
                    bypass_out_path: short_byp.clone(),
                    composite: VideoCompositeConfig::auto(),
                    auto_source_alignment: false,
                    writer_template: short_tpl,
                },
                None,
            )
            .unwrap();
            // Start from `t = 1` (localized edit frames) so n=1 still has an active localized edit.
            for chunk in gen_frames[1..1 + short_n].chunks(3) {
                let mut packed = Vec::with_capacity(chunk.len() * gen_frame_bytes);
                for f in chunk {
                    packed.extend_from_slice(f);
                }
                sc.push_gen_rgb8_chunk_owned(packed, chunk.len()).unwrap();
            }
            let out = sc.finish_verified(short_n).unwrap();
            assert!(!out.report.bypassed, "short_n={short_n} should composite: {:?}", out.report);
            assert_eq!(out.output_path, short_comp);
            assert_eq!(out.frames_written, short_n);
            assert_eq!(
                Mp4Reader::probe(&short_comp).unwrap().frame_count,
                Some(short_n as u64)
            );
        }

        // 5. Mismatched FPS (`30 fps` orig vs `24 fps` gen): `StreamingSourceClock` aligns cleanly.
        let orig_30fps = dir.path().join("orig_30fps.mp4");
        let fps30_n = 15usize; // 0.5 s @ 30 fps
        let fps24_n = 12usize; // 0.5 s @ 24 fps
        let orig_30_frames: Vec<Vec<u8>> = (0..fps30_n)
            .map(|t| make_textured_scene_frame(src_w as usize, src_h as usize, t))
            .collect();
        let mut ow30 = Mp4StreamWriter::start(
            Mp4StreamWriterConfig::new(&orig_30fps, src_w, src_h)
                .with_fps(30)
                .with_crf(6)
                .with_preset("ultrafast")
                .with_color_range(VideoColorRange::Limited),
            None,
        )
        .unwrap();
        for f in &orig_30_frames {
            ow30.push_rgb8_chunk(f, 1).unwrap();
        }
        ow30.finish().unwrap();

        let orig_30_times = Mp4Reader::video_frame_times(&orig_30fps).unwrap();
        let shown_24 = frames_shown(&orig_30_times, 30.0, 24.0, 0.0, fps24_n);
        let gen_24_frames: Vec<Vec<u8>> = shown_24
            .iter()
            .enumerate()
            .map(|(t, &src_idx)| {
                apply_h3_dark_contrast_and_local_edit(
                    &orig_30_frames[src_idx],
                    src_w as usize,
                    src_h as usize,
                    gen_w as usize,
                    gen_h as usize,
                    0.60 + (t as f64) * 0.006,
                    0.50,
                    0.09,
                    0.20,
                    -4.0,
                )
            })
            .collect();
        let fps_comp = dir.path().join("fps_mismatch_comp.mp4");
        let fps_byp = dir.path().join("fps_mismatch_byp.mp4");
        let fps_tpl = Mp4StreamWriterConfig::new(&fps_byp, gen_w, gen_h)
            .with_fps(24)
            .with_color_range(VideoColorRange::Limited)
            .for_keeping();
        let mut fc = StreamingVideoCompositor::start(
            StreamingCompositeConfig {
                orig_video_path: orig_30fps,
                gen_dims: (gen_w, gen_h),
                gen_fps: 24.0,
                composited_out_path: fps_comp.clone(),
                bypass_out_path: fps_byp,
                composite: VideoCompositeConfig::auto(),
                auto_source_alignment: false,
                writer_template: fps_tpl,
            },
            None,
        )
        .unwrap();
        for chunk in gen_24_frames.chunks(4) {
            let mut packed = Vec::with_capacity(chunk.len() * gen_frame_bytes);
            for f in chunk {
                packed.extend_from_slice(f);
            }
            fc.push_gen_rgb8_chunk_owned(packed, chunk.len()).unwrap();
        }
        let fps_out = fc.finish_verified(fps24_n).unwrap();
        assert!(!fps_out.report.bypassed, "30fps->24fps localized edit must composite: {:?}", fps_out.report);
        assert_eq!(fps_out.output_path, fps_comp);
        assert_eq!(
            Mp4Reader::probe(&fps_comp).unwrap().frame_count,
            Some(fps24_n as u64)
        );
    }

    #[cfg(feature = "ffmpeg")]
    #[test]
    fn streaming_video_compositor_falls_back_cleanly_on_truncated_source_and_broken_writer_in_auto_and_on() {
        if !crate::mux::ffmpeg_available() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let orig_good = dir.path().join("orig_good.mp4");
        let orig_corrupt = dir.path().join("orig_corrupt_midstream.mp4");
        let (w, h) = (320u32, 192u32);
        let n_frames = 24usize;
        let frame_bytes = w as usize * h as usize * 3;

        let orig_frames: Vec<Vec<u8>> = (0..n_frames)
            .map(|t| make_textured_scene_frame(w as usize, h as usize, t))
            .collect();
        let mut ow = Mp4StreamWriter::start(
            Mp4StreamWriterConfig::new(&orig_good, w, h)
                .with_fps(24)
                .with_crf(12)
                .with_preset("ultrafast")
                .with_color_range(VideoColorRange::Limited),
            None,
        )
        .unwrap();
        for f in &orig_frames {
            ow.push_rgb8_chunk(f, 1).unwrap();
        }
        ow.finish().unwrap();

        // Corrupt the last 40% of `mdat` while keeping the `+faststart` `moov` header intact so
        // `probe_frame_times` succeeds with all 24 timestamps and source decode ends early mid-stream!
        let mut corrupt_bytes = std::fs::read(&orig_good).unwrap();
        let corrupt_from = (corrupt_bytes.len() * 60) / 100;
        corrupt_bytes[corrupt_from..].fill(0xFF);
        std::fs::write(&orig_corrupt, &corrupt_bytes).unwrap();
        assert_eq!(
            Mp4Reader::probe_frame_times(&orig_corrupt).unwrap().1.len(),
            n_frames,
            "corrupt faststart fixture must retain all frame timestamps in moov"
        );

        let gen_frames: Vec<Vec<u8>> = orig_frames
            .iter()
            .enumerate()
            .map(|(t, orig_f)| {
                apply_h3_dark_contrast_and_local_edit(
                    orig_f,
                    w as usize,
                    h as usize,
                    w as usize,
                    h as usize,
                    0.58 + (t as f64) * 0.004,
                    0.50,
                    0.09,
                    0.20,
                    -4.0,
                )
            })
            .collect();
        let audio_len = n_frames * 32_000 / 24;
        let tone: Vec<f32> = (0..audio_len)
            .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 32_000.0).sin())
            .collect();

        let feed_all = |comp: &mut StreamingVideoCompositor| {
            for chunk in gen_frames.chunks(6) {
                let mut packed = Vec::with_capacity(chunk.len() * frame_bytes);
                for f in chunk {
                    packed.extend_from_slice(f);
                }
                comp.push_gen_rgb8_chunk_owned(packed, chunk.len()).unwrap();
            }
        };

        // 1. Mid-stream truncated/corrupted source recovers cleanly in BOTH `Auto` and `On` modes!
        for (label, composite_cfg) in [
            ("auto", VideoCompositeConfig::auto()),
            ("on", VideoCompositeConfig::forced()),
        ] {
            let comp_path = dir.path().join(format!("trunc_{label}_comp.mp4"));
            let byp_path = dir.path().join(format!("trunc_{label}_byp.mp4"));
            let tpl = Mp4StreamWriterConfig::new(&byp_path, w, h)
                .with_fps(24)
                .with_color_range(VideoColorRange::Limited)
                .for_keeping();
            let mut comp = StreamingVideoCompositor::start(
                StreamingCompositeConfig {
                    orig_video_path: orig_corrupt.clone(),
                    gen_dims: (w, h),
                    gen_fps: 24.0,
                    composited_out_path: comp_path.clone(),
                    bypass_out_path: byp_path.clone(),
                    composite: composite_cfg,
                    auto_source_alignment: false,
                    writer_template: tpl,
                },
                Some((&tone, &tone)),
            )
            .unwrap();
            feed_all(&mut comp);
            let out = comp.finish_verified(n_frames).unwrap();
            assert!(out.report.bypassed, "trunc {label} must fall back: {:?}", out.report);
            assert!(out.source_error.is_some(), "trunc {label} must record source_error");
            assert_eq!(out.output_path, byp_path);
            assert!(!comp_path.exists(), "trunc {label} must clean up partial composited MP4");
            let probe = Mp4Reader::probe(&byp_path).unwrap();
            assert_eq!((probe.width, probe.height, probe.frame_count), (w, h, Some(n_frames as u64)));
            assert!(probe.has_audio, "trunc {label} fallback MP4 must preserve audio");
        }

        // 2. Startup composited-writer failure (nonexistent output folder) recovers cleanly in
        //    BOTH `Auto` and `On` modes!
        for (label, composite_cfg) in [
            ("auto", VideoCompositeConfig::auto()),
            ("on", VideoCompositeConfig::forced()),
        ] {
            let missing_comp = dir
                .path()
                .join(format!("missing_{label}_dir"))
                .join("comp.mp4");
            let byp_path = dir.path().join(format!("startup_fail_{label}_byp.mp4"));
            let tpl = Mp4StreamWriterConfig::new(&byp_path, w, h)
                .with_fps(24)
                .with_color_range(VideoColorRange::Limited)
                .for_keeping();
            let mut comp = StreamingVideoCompositor::start(
                StreamingCompositeConfig {
                    orig_video_path: orig_good.clone(),
                    gen_dims: (w, h),
                    gen_fps: 24.0,
                    composited_out_path: missing_comp,
                    bypass_out_path: byp_path.clone(),
                    composite: composite_cfg,
                    auto_source_alignment: false,
                    writer_template: tpl,
                },
                Some((&tone, &tone)),
            )
            .unwrap();
            feed_all(&mut comp);
            let out = comp.finish_verified(n_frames).unwrap();
            assert!(out.report.bypassed, "startup writer fail {label} must fall back");
            assert!(out.source_error.is_some());
            assert_eq!(out.output_path, byp_path);
            let probe = Mp4Reader::probe(&byp_path).unwrap();
            assert_eq!((probe.width, probe.height, probe.frame_count), (w, h, Some(n_frames as u64)));
            assert!(probe.has_audio);
        }

        // 3. Mid-stream composited FFmpeg early exit / write failure recovers cleanly in BOTH
        //    `Auto` and `On` modes without losing the finished H3 fallback MP4!
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let fake_ffmpeg = dir.path().join("fail_composited_ffmpeg.sh");
            std::fs::write(
                &fake_ffmpeg,
                "#!/bin/sh\n\
                 for arg in \"$@\"; do\n\
                     case \"$arg\" in\n\
                         *composited_fail.mp4*)\n\
                             dd bs=1024 count=1 >/dev/null 2>&1\n\
                             echo \"simulated disk full\" >&2\n\
                             exit 1\n\
                             ;;\n\
                     esac\n\
                 done\n\
                 exec ffmpeg \"$@\"\n",
            )
            .unwrap();
            let mut perms = std::fs::metadata(&fake_ffmpeg).unwrap().permissions();
            perms.set_mode(0o755);
            std::fs::set_permissions(&fake_ffmpeg, perms).unwrap();

            for (label, composite_cfg) in [
                ("auto", VideoCompositeConfig::auto()),
                ("on", VideoCompositeConfig::forced()),
            ] {
                let comp_path = dir.path().join(format!("{label}_composited_fail.mp4"));
                let byp_path = dir.path().join(format!("midwrite_fail_{label}_byp.mp4"));
                let mut tpl = Mp4StreamWriterConfig::new(&byp_path, w, h)
                    .with_fps(24)
                    .with_color_range(VideoColorRange::Limited)
                    .for_keeping();
                tpl.ffmpeg_bin = Some(fake_ffmpeg.clone());
                let mut comp = StreamingVideoCompositor::start(
                    StreamingCompositeConfig {
                        orig_video_path: orig_good.clone(),
                        gen_dims: (w, h),
                        gen_fps: 24.0,
                        composited_out_path: comp_path.clone(),
                        bypass_out_path: byp_path.clone(),
                        composite: composite_cfg,
                        auto_source_alignment: false,
                        writer_template: tpl,
                    },
                    Some((&tone, &tone)),
                )
                .unwrap();
                feed_all(&mut comp);
                let out = comp.finish_verified(n_frames).unwrap();
                assert!(out.report.bypassed, "mid-write fail {label} must fall back: {:?}", out.report);
                assert!(out.source_error.is_some(), "mid-write fail {label} must record error");
                assert_eq!(out.output_path, byp_path);
                assert!(!comp_path.exists(), "mid-write fail {label} must delete partial composited MP4");
                let probe = Mp4Reader::probe(&byp_path).unwrap();
                assert_eq!(
                    (probe.width, probe.height, probe.frame_count),
                    (w, h, Some(n_frames as u64))
                );
                assert!(probe.has_audio, "mid-write fail {label} fallback MP4 must preserve audio");
            }
        }
    }

    #[test]
    fn dit_active_spacetime_mask_forces_zero_alpha_outside_roi_and_preserves_inside() {
        let (w, h) = (128usize, 64usize);
        let num_frames = 5usize;
        let orig_owned: Vec<Vec<u8>> = (0..num_frames)
            .map(|t| make_textured_scene_frame(w, h, t))
            .collect();
        // Paint BOTH a true edit on the right half (x in 72..108) AND spurious grain/flicker on
        // the far left (x in 4..28) which lies strictly outside M_dit(t, y, x).
        let mut gen_owned: Vec<Vec<u8>> = Vec::with_capacity(num_frames);
        for orig in &orig_owned {
            let mut g = orig.clone();
            for y in 16..48 {
                for x in 72..108 {
                    let p = (y * w + x) * 3;
                    g[p] = 235;
                    g[p + 1] = 45;
                    g[p + 2] = 40;
                }
                for x in 4..28 {
                    let p = (y * w + x) * 3;
                    g[p] = g[p].saturating_add(55);
                    g[p + 1] = g[p + 1].saturating_sub(45);
                }
            }
            gen_owned.push(g);
        }

        // Coarse grid 2×4 (32×32 px per cell): ONLY right columns gx in {2, 3} are active!
        let (f_lat, gh, gw) = (2usize, 2usize, 4usize);
        let mut latent_active = vec![false; f_lat * gh * gw];
        for fl in 0..f_lat {
            for gy in 0..gh {
                for gx in 2..gw {
                    latent_active[(fl * gh + gy) * gw + gx] = true;
                }
            }
        }
        let ranges = vec![0..1, 1..5];
        let dit_mask =
            DitActiveSpacetimeMask::from_latent_grid(&latent_active, f_lat, gh, gw, &ranges, num_frames)
                .unwrap();

        let orig_refs: Vec<&[u8]> = orig_owned.iter().map(Vec::as_slice).collect();
        let gen_refs: Vec<&[u8]> = gen_owned.iter().map(Vec::as_slice).collect();
        let (out_opt, rep) = composite_video_rgb8_frames_with_dit_mask(
            &orig_refs,
            (w as u32, h as u32),
            &gen_refs,
            (w as u32, h as u32),
            &VideoCompositeConfig::auto(),
            Some(&dit_mask),
        )
        .unwrap();
        assert!(!rep.bypassed);
        let out_frames = out_opt.expect("composited frames");

        for f in 0..num_frames {
            // Far left spurious flicker region (x in 4..28, strictly outside M_dit) MUST be
            // 100% bit-exact to untouched native source (alpha == 0 guaranteed)!
            for y in 16..48 {
                for x in 4..28 {
                    let p = (y * w + x) * 3;
                    assert_eq!(
                        &out_frames[f][p..p + 3],
                        &orig_owned[f][p..p + 3],
                        "frame {f} ({x},{y}) outside M_dit must stay bit-exact to native source"
                    );
                }
            }
            // Right-half edited center (x=90, y=32, inside M_dit) must carry the crimson edit!
            let p_ed = (32 * w + 90) * 3;
            assert!(
                out_frames[f][p_ed] > 200 && out_frames[f][p_ed + 1] < 80,
                "frame {f} inside M_dit must preserve edited pixels, got {:?}",
                &out_frames[f][p_ed..p_ed + 3]
            );
        }
    }

    /// `cr-815`: the latent mask misses the upper part of a new thing before a wall that stays. All of it is the edit's, up to its outline.
    #[test]
    fn a_new_thing_that_the_mask_found_in_part_is_whole() {
        let (w, h, n) = (384usize, 192usize, 3usize);
        let wall = vec![150u8; w * h * 3];
        let mut with = wall.clone();
        for i in (0..w * h).filter(|i| (140..240).contains(&(i % w)) && i / w >= 60) { with[i * 3..i * 3 + 3].copy_from_slice(&[120, 25, 30]); }
        let (gh, gw) = (h / 16, w / 16);
        let cells: Vec<bool> = (0..gh * gw).map(|i| i / gw >= 6 && (8..16).contains(&(i % gw))).collect();
        let mask = DitActiveSpacetimeMask::from_latent_grid(&cells, 1, gh, gw, std::slice::from_ref(&(0..n)), n).unwrap();
        let (source, generated) = (vec![wall.as_slice(); n], vec![with.as_slice(); n]);
        let dims = (w as u32, h as u32);
        let out = composite_video_rgb8_frames_with_dit_mask(&source, dims, &generated, dims, &VideoCompositeConfig::forced(), Some(&mask)).unwrap().0.unwrap();
        for (x, y) in [(142, 62), (190, 61), (238, 62), (190, 90)] {
            assert_eq!(out[1][(y * w + x) * 3..][..3], [120, 25, 30], "at {x}, {y}");
        }
        assert_eq!(out[1][(20 * w + 20) * 3], 150);
    }

    /// `cr-815`: the latent mask finds a light only from the fifth frame on, though it has been there all the time. It comes slowly, not at once.
    #[test]
    fn a_light_that_the_mask_finds_late_comes_slowly() {
        let (w, h, n) = (384usize, 192usize, 16usize);
        let wall = vec![120u8; w * h * 3];
        let light = |x: usize| 40.0 * smoothstep01((x as f32 - 200.0) / 100.0);
        let mut lit: Vec<u8> = (0..w * h * 3).map(|i| (120.0 + light(i / 3 % w)).round() as u8).collect();
        for i in (0..w * h).filter(|i| (30..80).contains(&(i % w)) && (60..120).contains(&(i / w))) { lit[i * 3..i * 3 + 3].copy_from_slice(&[150, 30, 30]); }
        let (gh, gw) = (h / 16, w / 16);
        let cells: Vec<bool> = (0..2 * gh * gw).map(|i| i % gw < 6 || (i >= gh * gw && i % gw >= 16)).collect();
        let mask = DitActiveSpacetimeMask::from_latent_grid(&cells, 2, gh, gw, &[0..4, 4..n], n).unwrap();
        let (source, generated) = (vec![wall.as_slice(); n], vec![lit.as_slice(); n]);
        let dims = (w as u32, h as u32);
        let out = composite_video_rgb8_frames_with_dit_mask(&source, dims, &generated, dims, &VideoCompositeConfig::forced(), Some(&mask)).unwrap().0.unwrap();
        let there: Vec<i32> = out.iter().map(|frame| i32::from(frame[(h / 2 * w + 350) * 3])).collect();
        assert_eq!((there[3], there[n - 1]), (120, 160), "{there:?}");
        assert!(there.windows(2).all(|two| (two[1] - two[0]).abs() <= 8), "{there:?}");
        assert!(out.iter().all(|frame| frame[(90 * w + 55) * 3] == 150), "what was asked for is there from the first frame on");
    }

    /// `cr-815`: H3 lights a wall; the light ends softly, far beyond the last cell that the latent mask found.
    #[test]
    fn a_new_light_that_ends_softly_has_no_step_at_the_masks_edge() {
        let (w, h, n) = (384usize, 192usize, 3usize);
        let wall = vec![120u8; w * h * 3];
        let light = |x: usize| 45.0 * smoothstep01((x as f32 - 200.0) / 130.0);
        let lit: Vec<u8> = (0..w * h * 3).map(|i| (120.0 + light(i / 3 % w)).round() as u8).collect();
        let (gh, gw) = (h / 16, w / 16);
        let cells: Vec<bool> = (0..gh * gw).map(|i| i % gw >= 18).collect();
        let mask = DitActiveSpacetimeMask::from_latent_grid(&cells, 1, gh, gw, std::slice::from_ref(&(0..n)), n).unwrap();
        let (source, generated) = (vec![wall.as_slice(); n], vec![lit.as_slice(); n]);
        let dims = (w as u32, h as u32);
        let (out, report) = composite_video_rgb8_frames_with_dit_mask(&source, dims, &generated, dims, &VideoCompositeConfig::forced(), Some(&mask)).unwrap();
        assert!(!report.bypassed);
        let row = &out.unwrap()[1][h / 2 * w * 3..][..w * 3];
        let step = (0..w - 8).map(|x| (i32::from(row[(x + 8) * 3]) - i32::from(row[x * 3])).abs()).max().unwrap();
        assert!(step <= 16, "a step of {step} within 8 px; the light itself has 4");
        assert_eq!((row[100 * 3], row[350 * 3]), (120, 165), "the wall beside it is the source's, the light H3's");
    }

    #[test]
    fn dit_active_spacetime_mask_handles_skipped_frames_and_roi_zero_fill() {
        let (w, h) = (192usize, 128usize);
        let num_frames = 6usize;
        let orig_owned: Vec<Vec<u8>> = (0..num_frames)
            .map(|t| make_textured_scene_frame(w, h, t))
            .collect();
        // Latent grid: 2 latent frames × 8 × 12 (16×16 px per cell).
        // Latent 0 (frames 0..2): 100% untouched (temporal chunk skipped -> all-zero gen frames!).
        // Latent 1 (frames 2..6): localized edit at gx in 7..9, gy in 3..5; spatial ROI decoded at
        // gx in 4..12, gy in 0..8 (left columns gx in 0..4 are all-zero outside ROI!).
        let (f_lat, gh, gw) = (2usize, 8usize, 12usize);
        let mut latent_active = vec![false; f_lat * gh * gw];
        for gy in 3..5 {
            for gx in 7..9 {
                latent_active[(gh + gy) * gw + gx] = true;
            }
        }
        let dit_mask = DitActiveSpacetimeMask::from_latent_grid(
            &latent_active,
            f_lat,
            gh,
            gw,
            &[0..2, 2..6],
            num_frames,
        )
        .unwrap()
        .with_decoded_roi(Some([0, 8, 4, 12]))
        .unwrap();

        let mut gen_owned = Vec::with_capacity(num_frames);
        for (f, orig) in orig_owned.iter().enumerate() {
            if f < 2 {
                // Skipped temporal chunk: all-zero placeholder frame.
                gen_owned.push(vec![0u8; w * h * 3]);
            } else {
                let mut g = vec![0u8; w * h * 3];
                for y in 0..h {
                    for x in 64..w {
                        let p = (y * w + x) * 3;
                        // Simulate mild VAE darkening (-6 RGB) inside decoded ROI + crimson edit.
                        g[p] = orig[p].saturating_sub(6);
                        g[p + 1] = orig[p + 1].saturating_sub(6);
                        g[p + 2] = orig[p + 2].saturating_sub(6);
                    }
                }
                for y in 48..80 {
                    for x in 112..144 {
                        let p = (y * w + x) * 3;
                        g[p] = 230;
                        g[p + 1] = 40;
                        g[p + 2] = 35;
                    }
                }
                gen_owned.push(g);
            }
        }

        let orig_refs: Vec<&[u8]> = orig_owned.iter().map(Vec::as_slice).collect();
        let gen_refs: Vec<&[u8]> = gen_owned.iter().map(Vec::as_slice).collect();
        let (out_opt, rep) = composite_video_rgb8_frames_with_dit_mask(
            &orig_refs,
            (w as u32, h as u32),
            &gen_refs,
            (w as u32, h as u32),
            &VideoCompositeConfig::auto(),
            Some(&dit_mask),
        )
        .unwrap();
        assert!(!rep.bypassed, "ROI/chunk-skip composite must not bypass: {rep:?}");
        let out_frames = out_opt.unwrap();

        // Skipped frames 0..2 must be 100% bit-exact untouched native source!
        for f in 0..2 {
            assert_eq!(out_frames[f], orig_owned[f], "skipped frame {f} must stay bit-exact");
        }
        // Active frames 2..6: left side outside ROI (x in 0..64) must stay 100% bit-exact source,
        // and edited center (x=128, y=64) must carry the crimson edit!
        for f in 2..num_frames {
            for y in 0..h {
                for x in 0..64 {
                    let p = (y * w + x) * 3;
                    assert_eq!(&out_frames[f][p..p + 3], &orig_owned[f][p..p + 3]);
                }
            }
            let p_ed = (64 * w + 128) * 3;
            assert!(
                out_frames[f][p_ed] > 200 && out_frames[f][p_ed + 1] < 80,
                "active frame {f} must preserve crimson edit inside ROI, got {:?}",
                &out_frames[f][p_ed..p_ed + 3]
            );
        }
    }

    #[test]
    fn dit_roi_over_60pct_edited_stays_active_and_recovers_background_grade() {
        // Bottom-right localized edit occupying 62.2% of `decoded_roi` (~66% of inset `safe_roi`)
        // with genuine VAE contrast/darkening drift on the decoded background halo.
        // Without background-halo-only (`in_roi && !dit_active`) grade & `still_half_mean_de`,
        // edited pixels hijack median/inliers and push `still_half_mean_de` > 10 into Auto bypass!
        let (w, h) = (256usize, 192usize);
        let num_frames = 4usize;
        let orig_owned: Vec<Vec<u8>> = (0..num_frames)
            .map(|t| make_textured_scene_frame(w, h, t))
            .collect();

        // 12×16 coarse grid (16×16 px per cell).
        // `decoded_roi` = [3..12, 6..16] (9×10 = 90 cells = 46.9% of frame).
        // `dit_active`  = [5..12, 8..16] (7×8 = 56 cells = 62.2% of decoded_roi, 29.2% of frame).
        let (f_lat, gh, gw) = (1usize, 12usize, 16usize);
        let mut latent_active = vec![false; f_lat * gh * gw];
        for gy in 5..12 {
            for gx in 8..16 {
                latent_active[gy * gw + gx] = true;
            }
        }
        let dit_mask = DitActiveSpacetimeMask::from_latent_grid(
            &latent_active,
            f_lat,
            gh,
            gw,
            &[0..num_frames],
            num_frames,
        )
        .unwrap()
        .with_decoded_roi(Some([3, 12, 6, 16]))
        .unwrap();

        let mut gen_owned = Vec::with_capacity(num_frames);
        for orig in &orig_owned {
            let mut g = vec![0u8; w * h * 3];
            // Decoded ROI pixels: y in 48..192, x in 96..256.
            for y in 48..h {
                for x in 96..w {
                    let p = (y * w + x) * 3;
                    if y >= 80 && x >= 128 {
                        // Strongly edited subject (>60% of decoded ROI, ΔE >> 50).
                        g[p] = 235;
                        g[p + 1] = 30;
                        g[p + 2] = 190;
                    } else {
                        // Decoded background halo with realistic VAE darkening (`gain=0.86, bias=-6`).
                        for c in 0..3 {
                            g[p + c] =
                                ((f32::from(orig[p + c]) * 0.86 - 6.0).clamp(0.0, 255.0)) as u8;
                        }
                    }
                }
            }
            gen_owned.push(g);
        }

        let cfg = VideoCompositeConfig::auto();
        let orig_refs: Vec<&[u8]> = orig_owned.iter().map(Vec::as_slice).collect();
        let gen_refs: Vec<&[u8]> = gen_owned.iter().map(Vec::as_slice).collect();
        let (out_opt, rep) = composite_video_rgb8_frames_with_dit_mask(
            &orig_refs,
            (w as u32, h as u32),
            &gen_refs,
            (w as u32, h as u32),
            &cfg,
            Some(&dit_mask),
        )
        .unwrap();
        assert!(
            !rep.bypassed,
            ">60%-edited decoded ROI must NOT false-bypass Auto compositing: {rep:?}"
        );
        assert!(
            rep.median_still_half_residual_de < 4.0,
            "still_half_mean_de must stay low on decoded background halo, got {:.2}",
            rep.median_still_half_residual_de
        );

        // Verify fitted affine grade cleanly recovers inverse of 0.86 darkening on the halo
        // rather than getting skewed by the magenta edited subject.
        let mut p1 = Pass1Runner::new(w, h, cfg, Some(&dit_mask));
        p1.push_measurement_batch(
            orig_owned.iter().cloned().zip(gen_owned.iter().cloned()).collect(),
        )
        .unwrap();
        let p1_res = p1.finish().unwrap();
        for c in 0..3 {
            let g = p1_res.grades[1].gain[c];
            assert!(
                (1.08..=1.28).contains(&g),
                "channel {c} grade gain should recover inverse ~1.16 of 0.86 darkening, got {g:.3}"
            );
        }

        let out_frames = out_opt.unwrap();
        // Outside ROI (top-left) stays 100% bit-exact to untouched source.
        for y in 0..48 {
            for x in 0..96 {
                let p = (y * w + x) * 3;
                assert_eq!(&out_frames[1][p..p + 3], &orig_owned[1][p..p + 3]);
            }
        }
        // Inside edited subject center carries the magenta edit (not cancelled out by bad grade!).
        let p_ed = (136 * w + 192) * 3;
        assert!(
            out_frames[1][p_ed] > 200 && out_frames[1][p_ed + 1] < 80 && out_frames[1][p_ed + 2] > 160,
            "edited subject center corrupted: {:?}",
            &out_frames[1][p_ed..p_ed + 3]
        );
    }

    #[test]
    fn safe_decoded_roi_rounds_inward_and_narrow_roi_never_reads_zero_fill() {
        // Non-divisible ratio (48×84 grid mapped to 219×384 measurement grid).
        let (gh, gw) = (48usize, 84usize);
        let mask = DitActiveSpacetimeMask::from_latent_grid(
            &vec![true; gh * gw],
            1,
            gh,
            gw,
            &[0..2],
            2,
        )
        .unwrap()
        .with_decoded_roi(Some([10, 38, 20, 60]))
        .unwrap();
        let safe = mask.safe_decoded_roi_in_measurement(384, 219);
        assert_eq!(
            safe,
            MeasurementDecodedRoi::Cropped([
                (10 * 219usize).div_ceil(48) + 2,
                (38 * 219usize) / 48 - 2,
                (20 * 384usize).div_ceil(84) + 2,
                (60 * 384usize) / 84 - 2,
            ]),
            "safe ROI must round strictly inward + inset 2 px on interior crop edges"
        );

        // Narrow ROI collapsing under EDGE_GUARD MUST remain `Cropped` (empty), NEVER `FullFrame`!
        let narrow = DitActiveSpacetimeMask::from_latent_grid(
            &vec![true; gh * gw],
            1,
            gh,
            gw,
            &[0..2],
            2,
        )
        .unwrap()
        .with_decoded_roi(Some([10, 11, 20, 21]))
        .unwrap();
        let narrow_safe = narrow.safe_decoded_roi_in_measurement(64, 36);
        match narrow_safe {
            MeasurementDecodedRoi::Cropped([y0, y1, x0, x1]) => {
                assert!(y0 == y1 || x0 == x1, "narrow ROI expected empty interior, got {narrow_safe:?}");
            }
            MeasurementDecodedRoi::FullFrame => {
                panic!("narrow cropped ROI must NEVER fall back to FullFrame");
            }
        }

        // End-to-end check: all-zero outside pixels with a collapsed narrow ROI must neither panic
        // nor trigger a false relight/framing bypass from reading zero-filled undecoded pixels.
        let (w, h) = (64usize, 36usize);
        let orig = vec![
            make_textured_scene_frame(w, h, 0),
            make_textured_scene_frame(w, h, 1),
        ];
        let gen_zeros = vec![vec![0u8; w * h * 3]; 2];
        let orig_refs: Vec<&[u8]> = orig.iter().map(Vec::as_slice).collect();
        let gen_refs: Vec<&[u8]> = gen_zeros.iter().map(Vec::as_slice).collect();
        let (out_opt, rep) = composite_video_rgb8_frames_with_dit_mask(
            &orig_refs,
            (w as u32, h as u32),
            &gen_refs,
            (w as u32, h as u32),
            &VideoCompositeConfig::auto(),
            Some(&narrow),
        )
        .unwrap();
        assert!(!rep.bypassed, "narrow ROI with zero-fill outside must not false-bypass: {rep:?}");
        assert_eq!(out_opt.unwrap(), orig, "collapsed narrow ROI must preserve native source bit-exact");
    }
}
