//! Shared pure-Rust `keep_unchanged` edit-preservation post-processing across image edit models.
//!
//! Mirrors `packages/qwen-image-2/qwen_image_2/keep.py` (`se-153`):
//! - **Opaque-only & framing guards:** skips transparently when either the source picture or
//!   decoded canvas has transparency (`mean(alpha < 0.5) > 0.001`), aspect ratio differs by
//!   `> 0.04` (`KEEP_RATIO_TOLERANCE`).
//! - **An original much smaller than the result** (`KEEP_MAX_UPSCALE`): scaled down to its own size, what's kept is the original. Only what's finer
//!   comes from the model, and only where the two agree.
//! - **Where the original lies in the result** ([`crate::place`]): a few pixels off are drift and taken back. A result that lies farther off
//!   (`KEEP_MAX_MOVE`), or whose place can't be told, was framed anew or painted over: it's left as the model made it.
//! - **Drift or wish:** an edit always asks for something. What changed evenly, all over, is a slight change of each channel (Lab), fitted where the
//!   structure is the same. If nothing in particular has changed beside it (`KEEP_IN_PARTICULAR`), or it's larger than drift gets
//!   (`KEEP_EVEN_DELTA_E`), it *is* the edit, and the result stays. So it does if the change fades from its strongest place
//!   over the picture, as a vignette or a low sun does. Else it's drift, and what hasn't changed in particular is the original's.
//! - **Exact 2D L2 EDT Smoothstep Feather & CIE-Lab Ring Shade-Match (`cr-667`):** replaces square
//!   box dilation + Gaussian blur with an exact `O(W·H)` Felzenszwalb-Huttenlocher 2D L2 Euclidean
//!   distance transform + cubic smoothstep feather (`t * t * (3 - 2*t)`) on the measurement grid
//!   (auto-scaling cleanly from 1 MP → 4 MP → 16 MP at `~3%` of longest side: ~30 px at 1K,
//!   ~60 px at 2K, ~120 px at 4K), an optional shade match in CIE-Lab ([`Shade`])
//!   (eliminating localized exposure/contrast steps at the edit boundary), and an optional
//!   lightweight 2-band frequency blend that keeps original high-frequency skin/fabric/hair detail
//!   razor-sharp across the outer feather ring while blending low-frequency tone/shadow smoothly.

use std::collections::VecDeque;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::place::{Lies, Pixels, Sums, place_of};
use crate::{MediaError, Result};

/// [`Kept::skipped`] where the model did nearly nothing of what was asked.
pub const NEXT_TO_NOTHING: &str = "the model changed next to nothing";
/// The whole moved by less, which hardly anybody sees side by side. The unchanged pictures of cr-771 had moved by 1 to 2.
const NOTHING_DELTA_E: f32 = 2.3;

/// Maximum relative aspect-ratio difference before framing counts as changed (`keep.py::RATIO_TOLERANCE`).
pub const KEEP_RATIO_TOLERANCE: f64 = 0.04;
/// An original that's enlarged more than this many times is softer than what a model paints beside it ([`with_finer_detail`]).
pub const KEEP_MAX_UPSCALE: f64 = 1.25;
/// Canonical longest measurement side for alignment and change detection (`keep.py::MEASURE_SIDE`).
pub const KEEP_MEASURE_SIDE: usize = 512;
/// How far a result's farthest corner may lie from its original's, each direction as a part of its own side, and still count as drift. Edits whose
/// framing stays lie within 1.3 %, ones framed anew begin at 2.7 % (cr-667: 184 results of all image models, each with its original). Move it only
/// with new measurements.
pub const KEEP_MAX_MOVE: f64 = 0.02;
/// How much of the picture has to have changed in particular for an even change beside it to be drift. Of 44 local edits the least is 0.23 %, a pair
/// of glasses; wishes for the whole picture that are smaller than [`KEEP_EVEN_DELTA_E`] had none, but those were only two (cr-667).
pub const KEEP_IN_PARTICULAR: f64 = 0.001;
/// An even change larger than this, in ΔE (the median), is no drift: the models' own reaches 6.2 in 132 results (cr-667).
pub const KEEP_EVEN_DELTA_E: f32 = 7.0;
/// What's kept lies at most this far off the original, in ΔE (the median, without the even change). After 44 local edits it's up to 2.5, in a scene
/// that became winter 3.6 and 3.7: there the sky and the water only look as if nothing had happened to them (cr-667).
pub const KEEP_FITS_DELTA_E: f32 = 3.0;
/// Beside what changed in particular the rest is at most this far off, in ΔE (the median, without the even change). In some 120 local edits it was up to
/// 4.6, after a low sun, a light from one side or a vignette 5.7 to 13: there the original would show in patches (cr-667).
const FADES_DELTA_E: f32 = 5.3;
/// So far off, in ΔE, a colour is still the ground's. From here up to [`KEEP_CHANGED_DELTA_E`] the ground's light fades out.
pub(crate) const SAME_DELTA_E: f32 = 3.0;
/// A colour this far, in ΔE, from what the even change makes of the original's is one of its own: something was painted.
pub(crate) const OWN_COLOUR_DELTA_E: f32 = 16.0;
/// CIE76 ΔE threshold above which a blurred region counts as edited (`keep.py::CHANGED_DELTA_E`).
pub const KEEP_CHANGED_DELTA_E: f32 = 10.0;
/// CIE76 ΔE threshold below which a pixel fits colour-drift correction (`keep.py::STILL_DELTA_E`).
pub const KEEP_STILL_DELTA_E: f32 = 6.0;
/// Changed-canvas fraction above which an edit is global and bypassed (`keep.py::GLOBAL_FRACTION`).
pub const KEEP_GLOBAL_FRACTION: f64 = 0.85;
/// Fraction of pixels with opacity `< 0.5` above which an image counts as transparent (`keep.py::TRANSPARENT`).
pub const KEEP_TRANSPARENT_THRESHOLD: f64 = 0.001;
/// Change-mask half-feather scale as a fraction of longest measurement side (`keep.py::GROW`).
/// Total L2 EDT reach (`core_pad + smoothstep_feather`) is `2 * grow_fraction` = `~3%` of longest
/// side (~30 px at 1024 px, ~61 px at 2048 px, ~123 px at 4096 px).
pub const KEEP_GROW_FRACTION: f64 = 0.015;
/// Canonical total L2 EDT smoothstep reach as a fraction of longest measurement side (`2 * GROW`).
pub const KEEP_FEATHER_FRACTION: f64 = 2.0 * KEEP_GROW_FRACTION;
/// Blur sigma applied before CIE76 Lab ΔE measurement (`keep.py`, `sigma = 2.0`).
pub const KEEP_BLUR_SIGMA: f32 = 2.0;
/// Low-pass Gaussian sigma (in measurement-grid pixels) used by 2-band frequency blending.
const KEEP_TWO_BAND_LOWPASS_SIGMA: f32 = 1.5;
/// High-frequency transition width as a fraction of the smoothstep feather radius (`~16 px` at 2K).
const KEEP_HIGH_BAND_FEATHER_RATIO: f32 = 0.35;

/// Source picture passed to [`keep_unchanged`] (interleaved HWC `u8`, 3=RGB8 or 4=RGBA8).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceImage {
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub pixels: Vec<u8>,
}

impl SourceImage {
    pub fn rgb8(width: usize, height: usize, pixels: Vec<u8>) -> Result<Self> {
        let expected = width
            .checked_mul(height)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| MediaError::Config("SourceImage RGB8 size overflow".into()))?;
        if width == 0 || height == 0 || pixels.len() != expected {
            return Err(MediaError::Config(format!(
                "invalid SourceImage RGB8 {width}x{height}: got {} bytes, expected {expected}",
                pixels.len()
            )));
        }
        Ok(Self {
            width,
            height,
            channels: 3,
            pixels,
        })
    }

    pub fn rgba8(width: usize, height: usize, pixels: Vec<u8>) -> Result<Self> {
        let expected = width
            .checked_mul(height)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| MediaError::Config("SourceImage RGBA8 size overflow".into()))?;
        if width == 0 || height == 0 || pixels.len() != expected {
            return Err(MediaError::Config(format!(
                "invalid SourceImage RGBA8 {width}x{height}: got {} bytes, expected {expected}",
                pixels.len()
            )));
        }
        Ok(Self {
            width,
            height,
            channels: 4,
            pixels,
        })
    }

    pub fn from_rgb8(width: usize, height: usize, pixels: Vec<u8>) -> Result<Self> {
        Self::rgb8(width, height, pixels)
    }

    pub fn from_rgba8(width: usize, height: usize, pixels: Vec<u8>) -> Result<Self> {
        Self::rgba8(width, height, pixels)
    }
}

/// Summary report returned by [`keep_unchanged`] (matches `keep.py::Kept`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Kept {
    /// Fraction of the canvas filled with the source picture's own pixels (`0.0..=1.0`).
    pub fraction: f64,
    /// Geometric mean alignment scale `sqrt(sx * sy)`.
    pub scale: f64,
    /// Alignment translation in full-canvas pixels `(dx_px, dy_px)`.
    pub shift: (f64, f64),
    /// Non-empty bypass reason when `keep_unchanged` left `decoded` untouched.
    pub skipped: Option<String>,
}

/// Tunable configuration for [`keep_unchanged_with_config`] (`Default` preserves `keep.py`
/// single-band exact-foreground semantics; [`KeepUnchangedConfig::snapback`] also takes the drift
/// out of the model's own pixels and blends in two bands).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeepUnchangedConfig {
    pub ratio_tolerance: f64,
    pub max_upscale: f64,
    pub measure_side: usize,
    pub max_move: f64,
    pub changed_delta_e: f32,
    pub still_delta_e: f32,
    pub global_fraction: f64,
    pub in_particular: f64,
    pub even_delta_e: f32,
    pub fits_delta_e: f32,
    pub transparent_threshold: f64,
    pub grow_fraction: f64,
    pub blur_sigma: f32,
    /// Put the model's own pixels into the original's light ([`Shade`]).
    pub shade_match: bool,
    /// Enable lightweight 2-band frequency blending (wide low-frequency smoothstep + tight
    /// high-frequency cutover so outer feather bands never soften fine skin/fabric texture).
    pub two_band_blend: bool,
}

impl Default for KeepUnchangedConfig {
    fn default() -> Self {
        Self {
            ratio_tolerance: KEEP_RATIO_TOLERANCE,
            max_upscale: KEEP_MAX_UPSCALE,
            measure_side: KEEP_MEASURE_SIDE,
            max_move: KEEP_MAX_MOVE,
            changed_delta_e: KEEP_CHANGED_DELTA_E,
            still_delta_e: KEEP_STILL_DELTA_E,
            global_fraction: KEEP_GLOBAL_FRACTION,
            in_particular: KEEP_IN_PARTICULAR,
            even_delta_e: KEEP_EVEN_DELTA_E,
            fits_delta_e: KEEP_FITS_DELTA_E,
            transparent_threshold: KEEP_TRANSPARENT_THRESHOLD,
            grow_fraction: KEEP_GROW_FRACTION,
            blur_sigma: KEEP_BLUR_SIGMA,
            shade_match: false,
            two_band_blend: false,
        }
    }
}

impl KeepUnchangedConfig {
    /// Canonical drift-less localized edit snapback configuration (`cr-667`):
    /// alignment + global/even/framing/upscale/alpha auto-bypass + exact 2D L2
    /// EDT smoothstep feather (`~3%` of longest side) + CIE-Lab (D65) boundary-ring shade-matching
    /// + 2-band high-frequency-preserving feather blend.
    pub fn snapback() -> Self {
        Self {
            shade_match: true,
            two_band_blend: true,
            ..Self::default()
        }
    }
}

/// Returns `true` when more than `KEEP_TRANSPARENT_THRESHOLD` (`0.001`) of pixels have opacity
/// strictly below `0.5` (`keep.py::transparent`).
pub fn is_transparent(opacity: &[f32]) -> bool {
    is_transparent_with_threshold(opacity, KEEP_TRANSPARENT_THRESHOLD)
}

fn is_transparent_with_threshold(opacity: &[f32], threshold: f64) -> bool {
    if opacity.is_empty() {
        return false;
    }
    let under_half = opacity.iter().filter(|&&a| a < 0.5).count();
    (under_half as f64 / opacity.len() as f64) > threshold
}

/// Preserve `picture`'s own pixels wherever `decoded` (`[C, H, W]` F32 in `[-1, 1]`, `C = 3` or
/// `4`) left the picture unchanged, using the canonical `keep.py` parameters (`MEASURE_SIDE = 512`).
pub fn keep_unchanged(
    picture: &SourceImage,
    decoded_chw: &[f32],
    channels: usize,
    height: usize,
    width: usize,
) -> Result<(Vec<f32>, Kept)> {
    keep_unchanged_with_config(
        picture,
        decoded_chw,
        channels,
        height,
        width,
        &KeepUnchangedConfig::default(),
    )
}

enum KeepPlan {
    Bypass {
        reason: String,
        scale: f64,
        shift: (f64, f64),
    },
    KeepAllSource {
        source: Vec<f32>,
        scale: f64,
        shift: (f64, f64),
    },
    Blend {
        source: Vec<f32>,
        warped_full: Option<Vec<f32>>,
        mask_full: Vec<f32>,
        mask_high_full: Option<Vec<f32>>,
        low_diff_small: Option<(Vec<f32>, usize, usize)>,
        shade: Option<Shade>,
        scale: f64,
        shift: (f64, f64),
        aligned_identity: bool,
        fraction: f64,
    },
}

fn validate_source_image(picture: &SourceImage) -> Result<()> {
    if picture.width == 0
        || picture.height == 0
        || (picture.channels != 3 && picture.channels != 4)
        || picture
            .width
            .checked_mul(picture.height)
            .and_then(|p| p.checked_mul(picture.channels))
            != Some(picture.pixels.len())
    {
        return Err(MediaError::Config(format!(
            "keep_unchanged invalid SourceImage {}x{}x{} ({} bytes)",
            picture.width,
            picture.height,
            picture.channels,
            picture.pixels.len()
        )));
    }
    Ok(())
}

fn compute_keep_plan(
    picture: &SourceImage,
    output: &[f32],
    height: usize,
    width: usize,
    outpaint_mask: Option<&[u8]>,
    cfg: &KeepUnchangedConfig,
) -> Result<KeepPlan> {
    let hw = height * width;
    let valid_full_count = if let Some(mask) = outpaint_mask {
        if mask.len() != hw {
            return Err(MediaError::Geometry(format!(
                "keep_unchanged outpaint_mask len {} != {width}x{height} ({hw})",
                mask.len()
            )));
        }
        let cnt = mask.iter().filter(|&&m| m == 0).count();
        if cnt == 0 {
            return Ok(KeepPlan::Bypass {
                reason: "the outpaint mask has no valid interior overlap".into(),
                scale: 1.0,
                shift: (0.0, 0.0),
            });
        }
        cnt
    } else {
        hw
    };

    // 1. Opaque-only source guard.
    if picture.channels == 4 {
        let (alpha_under, denom) =
            if let Some(mask) = outpaint_mask && picture.width == width && picture.height == height {
                let under = picture
                    .pixels
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(mask.iter())
                    .filter(|&(px, &m)| m == 0 && (f32::from(px[3]) / 255.0) < 0.5)
                    .count();
                (under, valid_full_count)
            } else {
                let under = picture
                    .pixels
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .filter(|px| (f32::from(px[3]) / 255.0) < 0.5)
                    .count();
                (under, picture.width * picture.height)
            };
        if (alpha_under as f64 / denom as f64) > cfg.transparent_threshold {
            return Ok(KeepPlan::Bypass {
                reason: "the picture has transparency".into(),
                scale: 1.0,
                shift: (0.0, 0.0),
            });
        }
    }

    // 2. Framing / aspect ratio & max upscale guards.
    let pic_ratio = picture.width as f64 / picture.height as f64;
    let out_ratio = width as f64 / height as f64;
    if (pic_ratio / out_ratio - 1.0).abs() > cfg.ratio_tolerance {
        return Ok(KeepPlan::Bypass {
            reason: "the framing changed".into(),
            scale: 1.0,
            shift: (0.0, 0.0),
        });
    }
    // 3. Composite source over white -> zero-stretch cover-crop Lanczos-3 resize to (width, height) -> [3, H, W] in [0, 1].
    let src_rgb_orig = composite_over_white_chw(picture);
    let source = if picture.width == width && picture.height == height {
        src_rgb_orig
    } else {
        crate::resize::resize_cover_crop_lanczos3_chw_f32(
            &src_rgb_orig,
            3,
            picture.height,
            picture.width,
            height,
            width,
        )?
    };

    // 4. Downsample to measurement resolution (max side = cfg.measure_side).
    let (sh, sw) = measurement_dims(height, width, cfg.measure_side);
    let small_source = crate::resize::resize_area_chw_f32(&source, 3, height, width, sh, sw)?;
    let small_output = crate::resize::resize_area_chw_f32(output, 3, height, width, sh, sw)?;
    let shw = sh * sw;
    let valid_small =
        outpaint_mask.map(|mask| downsample_valid_interior_mask(mask, height, width, sh, sw));
    let valid_count = match valid_small.as_deref() {
        Some(valid) => {
            let cnt = valid.iter().filter(|&&v| v).count();
            if cnt == 0 {
                return Ok(KeepPlan::Bypass {
                    reason: "the outpaint mask has no valid interior overlap".into(),
                    scale: 1.0,
                    shift: (0.0, 0.0),
                });
            }
            cnt
        }
        None => shw,
    };
    let is_valid = |i: usize| -> bool { valid_small.as_deref().is_none_or(|v| v[i]) };

    // 5. Where the original lies in the result. A picture as large as the result, so nothing has to be known of its margins: they don't agree with
    //    anything, and that does no harm.
    let bytes = |chw: &[f32]| (0..hw).into_par_iter().flat_map_iter(|i| (0..3).map(move |c| (chw[c * hw + i].clamp(0.0, 1.0) * 255.0).round() as u8)).collect::<Vec<u8>>();
    let (original, painted) = (bytes(&source), bytes(output));
    let pixels = |data| Pixels { data, width, height, channels: 3 };
    let place = place_of(pixels(&original), pixels(&painted), [0.0; 2]);
    let lies = place.lies([width, height], [0.0; 2], cfg.max_move);
    // An outpaint's original comes back in any case, so if it isn't found, where it was put is the best guess.
    let there = lies == Lies::There || (lies == Lies::NotThere && outpaint_mask.is_none());
    let (sx, sy, tx, ty) = if !there || place.off([width, height], [0.0; 2]).iter().all(|px| *px <= 0.5) {
        (1.0, 1.0, 0.0, 0.0)
    } else {
        let [tx, ty] = [(0, width), (1, height)].map(|(c, side)| 2.0 * place.shift[c] / side as f64 + place.scale[c] - 1.0);
        (place.scale[0], place.scale[1], tx, ty)
    };
    let aligned_identity = sx == 1.0 && sy == 1.0 && tx == 0.0 && ty == 0.0;
    let scale = (sx * sy).sqrt();
    let shift = (tx * (width as f64) * 0.5, ty * (height as f64) * 0.5);
    let left_alone = |reason: &str| Ok(KeepPlan::Bypass { reason: reason.into(), scale, shift });
    match lies {
        Lies::NotThere if outpaint_mask.is_none() => return left_alone("the framing changed"),
        Lies::AboutThere if outpaint_mask.is_none() => return left_alone("the edit changed most of the picture"),
        _ => {}
    }

    // 6. What changed evenly, and what in particular.
    let lab_source = rgb_to_lab_chw(
        &gaussian_blur_chw_masked(
            &small_source,
            3,
            sh,
            sw,
            cfg.blur_sigma,
            valid_small.as_deref(),
        )?,
        sh,
        sw,
    );
    let moved = warp_chw(
        &small_output,
        3,
        sh,
        sw,
        sx,
        sy,
        tx,
        ty,
        WarpMode::Bilinear,
    );
    let lab_moved = rgb_to_lab_chw(
        &gaussian_blur_chw_masked(&moved, 3, sh, sw, cfg.blur_sigma, valid_small.as_deref())?,
        sh,
        sw,
    );

    // What the shift uncovers at an edge has nothing to compare: it goes with the nearest that has.
    let covered = |n: usize, scale: f64, shift: f64| -> Vec<usize> {
        let inside = |i: usize| (-1e-6..=(n - 1) as f64 + 1e-6).contains(&read_at_free(i, n, scale, shift));
        let (first, last) = ((0..n).find(|&i| inside(i)).unwrap_or(0), (0..n).rfind(|&i| inside(i)).unwrap_or(n - 1));
        (0..n).map(|i| i.clamp(first, last)).collect()
    };
    let (rows, columns) = (covered(sh, sy, ty), covered(sw, sx, tx));
    let nearest = |i: usize| rows[i / sw] * sw + columns[i % sw];

    // Beyond an outpaint's mask everything is new, and that's no difference of the original's rim.
    let within: Vec<f32> = moved.iter().zip(&small_source).enumerate().map(|(i, (new, own))| if is_valid(i % shw) { *new } else { *own }).collect();
    let structure = structures(&brightness(&small_source), &brightness(&within), sh, sw);
    let restructured: Vec<bool> = structure.iter().map(|alike| alike.is_some_and(|alike| alike < 0.35)).collect();
    let compared = |i: usize| is_valid(i) && nearest(i) == i && !restructured[i];
    let off = |line: [[f32; 2]; 3], most: f32| -> Vec<f32> {
        let at = |v: &[f32], i: usize| [0, 1, 2].map(|c| v[nearest(i) + c * shw]);
        (0..shw)
            .into_par_iter()
            .map(|i| {
                apart(at(&lab_moved, i), with_even(line, at(&lab_source, i), most))
            })
            .collect()
    };
    let (even, whole) = even_change(&lab_source, &lab_moved, compared, 0.8, 4.0);
    let de_corr = off(even, KEEP_EVEN_DELTA_E);
    // A wish may take the colours to nothing, as in black and white. No more than that: a light wall that became white would be explained too.
    let wished = off(even_change(&lab_source, &lab_moved, compared, 0.0, 8.0).0, f32::INFINITY);
    let particular = mostly(sh, sw, |i| is_valid(i) && (restructured[nearest(i)] || wished[i] > OWN_COLOUR_DELTA_E));
    // An outpaint asks for the margin, so nothing within has to have changed.
    let total_reach = (2.0 * cfg.grow_fraction.max(0.0) * sh.max(sw) as f64) as f32;
    let core_pad = total_reach * 0.25;
    if outpaint_mask.is_none() {
        if whole > cfg.even_delta_e || (particular.iter().filter(|p| **p).count() as f64 / valid_count as f64) < cfg.in_particular {
            let idle = whole < NOTHING_DELTA_E && handed_back(&source, output, height, width, even)?;
            return left_alone(if idle { NEXT_TO_NOTHING } else { "nothing changed but the whole picture evenly" });
        }
        // An edit ends where it ends, a new light fades over the picture. Looked at from beyond the blur on.
        let Some(particular) = without_gaps(&particular, 2.0 * total_reach, sh, sw) else { return left_alone("the edit changed most of the picture") };
        let from = euclidean_distance_transform_sq(&particular, sw, sh);
        let near = core_pad.max(2.0 * cfg.blur_sigma);
        let mut beside: Vec<f32> = (0..shw).filter(|&i| (near * near..(near + total_reach - core_pad).powi(2)).contains(&from[i])).map(|i| de_corr[i]).collect();
        let middle = beside.len() / 2;
        if !beside.is_empty() && *beside.select_nth_unstable_by(middle, f32::total_cmp).1 > FADES_DELTA_E {
            return left_alone("a new light over the whole picture");
        }
    }
    let restructured = mostly(sh, sw, |i| restructured[nearest(i)]);

    let mut core = vec![false; shw];
    let mut changed_count = 0usize;
    for i in 0..shw {
        if !is_valid(i) {
            continue;
        }
        if restructured[i] || de_corr[i] > cfg.changed_delta_e {
            core[i] = true;
            changed_count += 1;
        }
    }
    // What's kept is an area, not an island: a gap between changed parts that no disc twice as wide as the seam fits into goes with them. Else a new
    // season would show the old water in round blotches.
    if outpaint_mask.is_none() && changed_count > 0 {
        let Some(area) = without_gaps(&core, 2.0 * total_reach, sh, sw) else { return left_alone("the edit changed most of the picture") };
        core = area;
        changed_count = core.iter().filter(|c| **c).count();
        let mut off: Vec<f32> = core.iter().zip(&de_corr).filter(|(core, _)| !**core).map(|(_, off)| *off).collect();
        let middle = off.len() / 2;
        if *off.select_nth_unstable_by(middle, f32::total_cmp).1 > cfg.fits_delta_e {
            return left_alone("the edit changed most of the picture");
        }
    }
    if (changed_count as f64 / valid_count as f64) > cfg.global_fraction {
        return Ok(KeepPlan::Bypass {
            reason: "the edit changed most of the picture".into(),
            scale,
            shift,
        });
    }

    // Fast path: nothing inside the valid interior exceeded `changed_delta_e` -> preserve 100%
    // of original interior pixels!
    if changed_count == 0 {
        return Ok(KeepPlan::KeepAllSource {
            source,
            scale,
            shift,
        });
    }

    // 7. Exact 2D Felzenszwalb-Huttenlocher L2 EDT + cubic smoothstep feather on measurement grid.
    //    Total reach = `2 * grow_fraction` of the longest side (~3%: ~30 px @ 1K,
    //    ~61 px @ 2K, ~123 px @ 4K): inner 25% is isotropic L2 `core_pad` (alpha = 1.0, protecting
    //    tight object edges & cast shadows), outer 75% is C¹ cubic smoothstep `t*t*(3 - 2*t)`
    //    with compact support (exact 0.0 outside `total_reach` -> bit-exact source copy!).
    let dist_sq = euclidean_distance_transform_sq(&core, sw, sh);
    let feather = (total_reach - core_pad).max(0.0);

    let mut alpha_low_small = vec![0.0_f32; shw];
    if total_reach > 0.0 && feather > 0.0 {
        let inv_feather = 1.0 / feather;
        for i in 0..shw {
            if core[i] {
                alpha_low_small[i] = 1.0;
            } else {
                let d = dist_sq[i].sqrt();
                if d <= core_pad {
                    alpha_low_small[i] = 1.0;
                } else if d < total_reach {
                    let t = (1.0 - (d - core_pad) * inv_feather).clamp(0.0, 1.0);
                    alpha_low_small[i] = t * t * (3.0 - 2.0 * t);
                }
            }
        }
    } else {
        for i in 0..shw {
            alpha_low_small[i] = if core[i] { 1.0 } else { 0.0 };
        }
    }

    // 8. What the model painted over what is still the original's goes into the original's light.
    let shade = cfg.shade_match.then(|| {
        let still = |i: usize| !core[i] && is_valid(i) && de_corr[i] < cfg.still_delta_e;
        let its = |i: usize| core[i] && is_valid(i) && de_corr[i] < cfg.still_delta_e;
        let gaps = in_gaps(&lab_source, &lab_moved, its, |i| structure[nearest(i)].is_some_and(|alike| alike > SAME_STRUCTURE), still, |i| core[i] && is_valid(i), sh, sw, sh.max(sw));
        Shade::of(&lab_source, &lab_moved, even, &de_corr, still, |i| gaps[i], is_valid, total_reach, sh, sw)
    }).transpose()?;

    // 9. Optional 2-band frequency blend inputs (compact 512 px low-pass residual + tight
    //    high-frequency smoothstep mask so outer feather pixels preserve 100% of original
    //    skin/hair/fabric high-frequency sharpness without any softening halo).
    let (mask_high_full, low_diff_small) = if cfg.two_band_blend && feather > 0.0 {
        let high_feather = (feather * KEEP_HIGH_BAND_FEATHER_RATIO).max(0.5);
        let high_reach = core_pad + high_feather;
        let inv_high_feather = 1.0 / high_feather;
        let mut alpha_high_small = vec![0.0_f32; shw];
        for i in 0..shw {
            if core[i] {
                alpha_high_small[i] = 1.0;
            } else {
                let d = dist_sq[i].sqrt();
                if d <= core_pad {
                    alpha_high_small[i] = 1.0;
                } else if d < high_reach {
                    let t = (1.0 - (d - core_pad) * inv_high_feather).clamp(0.0, 1.0);
                    alpha_high_small[i] = t * t * (3.0 - 2.0 * t);
                }
            }
        }
        let mask_high = crate::resize::bilinear_interpolate_planes_f32(
            &alpha_high_small,
            1,
            sh,
            sw,
            height,
            width,
            false,
        )?;
        let small = |v: &[f32], i: usize| [v[i], v[shw + i], v[2 * shw + i]];
        let diff: Vec<[f32; 3]> = (0..shw)
            .into_par_iter()
            .map(|i| {
                if !is_valid(i) {
                    return [0.0; 3];
                }
                let own = small(&small_source, i);
                let painted = match &shade {
                    Some(shade) => shade.without(small(&moved, i), own, std::array::from_fn(|c| shade.near[c * shw + i]), || std::array::from_fn(|c| shade.beside[c * shw + i])),
                    None => small(&moved, i),
                };
                [0, 1, 2].map(|c| painted[c] - own[c])
            })
            .collect();
        let diff_small: Vec<f32> = (0..3).flat_map(|c| diff.iter().map(move |d| d[c])).collect();
        let low_diff = gaussian_blur_chw_masked(
            &diff_small,
            3,
            sh,
            sw,
            KEEP_TWO_BAND_LOWPASS_SIGMA,
            valid_small.as_deref(),
        )?;
        (Some(mask_high), Some((low_diff, sh, sw)))
    } else {
        (None, None)
    };

    let mask_full = crate::resize::bilinear_interpolate_planes_f32(
        &alpha_low_small,
        1,
        sh,
        sw,
        height,
        width,
        false,
    )?;

    let warped_full = if aligned_identity {
        None
    } else {
        Some(warp_chw(
            output,
            3,
            height,
            width,
            sx,
            sy,
            tx,
            ty,
            WarpMode::Bicubic,
        ))
    };
    // How often the original has to be enlarged to cover the result.
    let enlarged = (width as f64 / picture.width as f64).max(height as f64 / picture.height as f64);
    let source = if enlarged > cfg.max_upscale {
        let own = [height, width].map(|side| ((side as f64 / enlarged).round() as usize).max(1));
        with_finer_detail(&source, warped_full.as_deref().unwrap_or(output), [height, width], own)?
    } else {
        source
    };
    let mean_changed: f64 = if let Some(mask) = outpaint_mask {
        mask_full
            .iter()
            .zip(mask.iter())
            .filter(|&(_, &m)| m == 0)
            .map(|(&v, _)| f64::from(v))
            .sum::<f64>()
            / valid_full_count as f64
    } else {
        mask_full.iter().map(|&v| f64::from(v)).sum::<f64>() / hw as f64
    };
    Ok(KeepPlan::Blend {
        source,
        warped_full,
        mask_full,
        mask_high_full,
        low_diff_small,
        shade,
        scale,
        shift,
        aligned_identity,
        fraction: (1.0 - mean_changed).clamp(0.0, 1.0),
    })
}

/// Preserve unchanged pixels with an explicit [`KeepUnchangedConfig`].
pub fn keep_unchanged_with_config(
    picture: &SourceImage,
    decoded_chw: &[f32],
    channels: usize,
    height: usize,
    width: usize,
    cfg: &KeepUnchangedConfig,
) -> Result<(Vec<f32>, Kept)> {
    validate_source_image(picture)?;
    if channels != 3 && channels != 4 {
        return Err(MediaError::Config(format!(
            "keep_unchanged expects 3 or 4 channels, got {channels}"
        )));
    }
    if height == 0 || width == 0 {
        return Err(MediaError::Config(format!(
            "keep_unchanged expects non-zero canvas, got {width}x{height}"
        )));
    }
    let expected = channels
        .checked_mul(height)
        .and_then(|v| v.checked_mul(width))
        .ok_or_else(|| MediaError::Config("keep_unchanged canvas size overflow".into()))?;
    if decoded_chw.len() != expected {
        return Err(MediaError::Config(format!(
            "keep_unchanged decoded len {} != [{channels}, {height}, {width}] ({expected})",
            decoded_chw.len()
        )));
    }

    let hw = height * width;
    if channels > 3 {
        let dec_alpha = &decoded_chw[3 * hw..4 * hw];
        let alpha_under = dec_alpha
            .iter()
            .filter(|&&v| (v * 0.5 + 0.5) < 0.5)
            .count();
        if (alpha_under as f64 / hw as f64) > cfg.transparent_threshold {
            return Ok((
                decoded_chw.to_vec(),
                Kept {
                    fraction: 0.0,
                    scale: 1.0,
                    shift: (0.0, 0.0),
                    skipped: Some("the edit made the picture transparent".into()),
                },
            ));
        }
    }

    let mut output = vec![0.0_f32; 3 * hw];
    for i in 0..(3 * hw) {
        output[i] = (decoded_chw[i] * 0.5 + 0.5).clamp(0.0, 1.0);
    }

    match compute_keep_plan(picture, &output, height, width, None, cfg)? {
        KeepPlan::Bypass {
            reason,
            scale,
            shift,
        } => Ok((
            decoded_chw.to_vec(),
            Kept {
                fraction: 0.0,
                scale,
                shift,
                skipped: Some(reason),
            },
        )),
        KeepPlan::KeepAllSource {
            source,
            scale,
            shift,
        } => {
            let mut out_decoded = vec![0.0_f32; channels * hw];
            for c in 0..3 {
                let base = c * hw;
                for i in 0..hw {
                    out_decoded[base + i] = source[base + i] * 2.0 - 1.0;
                }
            }
            if channels > 3 {
                out_decoded[3 * hw..4 * hw].copy_from_slice(&decoded_chw[3 * hw..4 * hw]);
            }
            Ok((
                out_decoded,
                Kept {
                    fraction: 1.0,
                    scale,
                    shift,
                    skipped: None,
                },
            ))
        }
        KeepPlan::Blend {
            source,
            warped_full,
            mask_full,
            mask_high_full,
            low_diff_small,
            shade,
            scale,
            shift,
            aligned_identity: _,
            fraction,
        } => {
            let warped = warped_full.as_deref().unwrap_or(&output);
            let mut out_decoded = vec![0.0_f32; channels * hw];
            for y in 0..height {
                let row = y * width;
                for x in 0..width {
                    let i = row + x;
                    let m_low = mask_full[i].clamp(0.0, 1.0);
                    let blended = if m_low <= 0.0 {
                        [source[i], source[hw + i], source[2 * hw + i]]
                    } else {
                        let m_high = mask_high_full
                            .as_deref()
                            .map_or(m_low, |mh| mh[i].clamp(0.0, m_low));
                        blend_pixel_rgb01(
                            &source,
                            warped,
                            hw,
                            i,
                            y,
                            x,
                            height,
                            width,
                            m_low,
                            m_high,
                            shade.as_ref(),
                            low_diff_small.as_ref(),
                        )
                    };
                    out_decoded[i] = blended[0] * 2.0 - 1.0;
                    out_decoded[hw + i] = blended[1] * 2.0 - 1.0;
                    out_decoded[2 * hw + i] = blended[2] * 2.0 - 1.0;
                }
            }
            if channels > 3 {
                out_decoded[3 * hw..4 * hw].copy_from_slice(&decoded_chw[3 * hw..4 * hw]);
            }
            Ok((
                out_decoded,
                Kept {
                    fraction,
                    scale,
                    shift,
                    skipped: None,
                },
            ))
        }
    }
}

/// [`keep_unchanged_with_config`] for RGB8, by the same rules. Where nothing was changed and the sizes match, `picture.pixels` are copied bit for bit.
pub fn preserve_unchanged_rgb8(
    picture: &SourceImage,
    output_rgb: &[u8],
    width: usize,
    height: usize,
    cfg: &KeepUnchangedConfig,
) -> Result<(Vec<u8>, Kept)> {
    preserve_unchanged_rgb8_inner(picture, None, output_rgb, width, height, cfg)
}

fn preserve_unchanged_rgb8_inner(
    picture: &SourceImage,
    outpaint_mask: Option<&[u8]>,
    output_rgb: &[u8],
    width: usize,
    height: usize,
    cfg: &KeepUnchangedConfig,
) -> Result<(Vec<u8>, Kept)> {
    validate_source_image(picture)?;
    if height == 0 || width == 0 {
        return Err(MediaError::Config(format!(
            "preserve_unchanged_rgb8 expects non-zero canvas, got {width}x{height}"
        )));
    }
    let hw = width
        .checked_mul(height)
        .ok_or_else(|| MediaError::Config("preserve_unchanged_rgb8 canvas size overflow".into()))?;
    let expected = hw
        .checked_mul(3)
        .ok_or_else(|| MediaError::Config("preserve_unchanged_rgb8 RGB8 size overflow".into()))?;
    if output_rgb.len() != expected {
        return Err(MediaError::Config(format!(
            "preserve_unchanged_rgb8 output len {} != {width}x{height}x3 ({expected})",
            output_rgb.len()
        )));
    }

    let mut output_chw = vec![0.0_f32; 3 * hw];
    for (i, px) in output_rgb.as_chunks::<3>().0.iter().enumerate() {
        output_chw[i] = f32::from(px[0]) / 255.0;
        output_chw[hw + i] = f32::from(px[1]) / 255.0;
        output_chw[2 * hw + i] = f32::from(px[2]) / 255.0;
    }

    match compute_keep_plan(picture, &output_chw, height, width, outpaint_mask, cfg)? {
        KeepPlan::Bypass {
            reason,
            scale,
            shift,
        } => Ok((
            output_rgb.to_vec(),
            Kept {
                fraction: 0.0,
                scale,
                shift,
                skipped: Some(reason),
            },
        )),
        KeepPlan::KeepAllSource {
            source,
            scale,
            shift,
        } => {
            let same_dims = picture.width == width && picture.height == height;
            let mut out = vec![0u8; expected];
            if same_dims && picture.channels == 3 {
                out.copy_from_slice(&picture.pixels);
            } else {
                out.par_chunks_exact_mut(width * 3)
                    .enumerate()
                    .for_each(|(y, dst_row)| {
                        let row = y * width;
                        for x in 0..width {
                            let i = row + x;
                            let dst = &mut dst_row[x * 3..x * 3 + 3];
                            if same_dims {
                                copy_source_pixel_rgb8(picture, i, dst);
                            } else {
                                dst[0] = (source[i].clamp(0.0, 1.0) * 255.0).round() as u8;
                                dst[1] = (source[hw + i].clamp(0.0, 1.0) * 255.0).round() as u8;
                                dst[2] = (source[2 * hw + i].clamp(0.0, 1.0) * 255.0).round() as u8;
                            }
                        }
                    });
            }
            Ok((
                out,
                Kept {
                    fraction: 1.0,
                    scale,
                    shift,
                    skipped: None,
                },
            ))
        }
        KeepPlan::Blend {
            source,
            warped_full,
            mask_full,
            mask_high_full,
            low_diff_small,
            shade,
            scale,
            shift,
            aligned_identity,
            fraction,
        } => {
            let same_dims = picture.width == width && picture.height == height;
            let warped = warped_full.as_deref().unwrap_or(&output_chw);
            let mut out = vec![0u8; expected];
            out.par_chunks_exact_mut(width * 3)
                .enumerate()
                .for_each(|(y, dst_row)| {
                    let row = y * width;
                    for x in 0..width {
                        let i = row + x;
                        let m_low = mask_full[i].clamp(0.0, 1.0);
                        let dst = &mut dst_row[x * 3..x * 3 + 3];
                        if m_low <= 0.0 {
                            if same_dims {
                                copy_source_pixel_rgb8(picture, i, dst);
                            } else {
                                dst[0] = (source[i].clamp(0.0, 1.0) * 255.0).round() as u8;
                                dst[1] = (source[hw + i].clamp(0.0, 1.0) * 255.0).round() as u8;
                                dst[2] = (source[2 * hw + i].clamp(0.0, 1.0) * 255.0).round() as u8;
                            }
                            continue;
                        }
                        let m_high = match mask_high_full.as_deref() {
                            Some(mh) => mh[i].clamp(0.0, m_low),
                            None => m_low,
                        };
                        if m_high >= 1.0 && aligned_identity && shade.is_none() {
                            dst.copy_from_slice(&output_rgb[i * 3..i * 3 + 3]);
                            continue;
                        }
                        let blended = blend_pixel_rgb01(
                            &source,
                            warped,
                            hw,
                            i,
                            y,
                            x,
                            height,
                            width,
                            m_low,
                            m_high,
                            shade.as_ref(),
                            low_diff_small.as_ref(),
                        );
                        dst[0] = (blended[0] * 255.0).round() as u8;
                        dst[1] = (blended[1] * 255.0).round() as u8;
                        dst[2] = (blended[2] * 255.0).round() as u8;
                    }
                });
            Ok((
                out,
                Kept {
                    fraction,
                    scale,
                    shift,
                    skipped: None,
                },
            ))
        }
    }
}

/// Blend `preserved_rgb` (inside original overlap, `mask == 0`) with freshly generated
/// `generated_rgb` (in outpaint margins, `mask == 255`) so pixel preservation never overwrites
/// newly outpainted margins with synthetic edge fill.
pub fn blend_outpaint_mask_rgb8(
    preserved_rgb: &[u8],
    generated_rgb: &[u8],
    outpaint_mask: &[u8],
) -> Result<Vec<u8>> {
    let expected = outpaint_mask
        .len()
        .checked_mul(3)
        .ok_or_else(|| MediaError::Geometry("outpaint mask RGB byte length overflow".into()))?;
    if preserved_rgb.len() != expected || generated_rgb.len() != expected {
        return Err(MediaError::Geometry(format!(
            "outpaint mask length ({} pixels -> {expected} RGB bytes) does not match buffers ({} / {})",
            outpaint_mask.len(),
            preserved_rgb.len(),
            generated_rgb.len()
        )));
    }
    let mut out = Vec::with_capacity(expected);
    for (idx, &m) in outpaint_mask.iter().enumerate() {
        let base = idx * 3;
        if m == 0 {
            out.extend_from_slice(&preserved_rgb[base..base + 3]);
        } else if m == 255 {
            out.extend_from_slice(&generated_rgb[base..base + 3]);
        } else {
            let keep = u16::from(255 - m);
            let gen_w = u16::from(m);
            for c in 0..3 {
                let blended = (keep * u16::from(preserved_rgb[base + c])
                    + gen_w * u16::from(generated_rgb[base + c])
                    + 127)
                    / 255;
                out.push(blended as u8);
            }
        }
    }
    Ok(out)
}

/// Apply [`preserve_unchanged_rgb8`] scoped strictly to the original overlap when `outpaint_mask`
/// (`0` = keep original overlap, `255` = outpaint margin) is present, excluding synthetic outpaint
/// margins from alignment, Lab blur, drift gates, change-mask EDT dilation, and shade-matching
/// (`cr-709`).
pub fn preserve_unchanged_rgb8_masked(
    picture: &SourceImage,
    outpaint_mask: Option<&[u8]>,
    output_rgb: &[u8],
    width: usize,
    height: usize,
    cfg: &KeepUnchangedConfig,
) -> Result<(Vec<u8>, Kept)> {
    let (preserved, kept) =
        preserve_unchanged_rgb8_inner(picture, outpaint_mask, output_rgb, width, height, cfg)?;
    let Some(mask) = outpaint_mask else {
        return Ok((preserved, kept));
    };
    let blended = blend_outpaint_mask_rgb8(&preserved, output_rgb, mask)?;
    Ok((blended, kept))
}

/// Apply [`preserve_unchanged_rgb8_masked`] to interleaved RGBA8 pixels while preserving exact
/// 8-bit alpha values verbatim (and bypassing cleanly when the decoded output itself carries
/// transparency, matching [`keep_unchanged_with_config`]).
pub fn preserve_unchanged_rgba8_masked(
    picture: &SourceImage,
    outpaint_mask: Option<&[u8]>,
    mut output_rgba: Vec<u8>,
    width: usize,
    height: usize,
    cfg: &KeepUnchangedConfig,
) -> Result<(Vec<u8>, Kept)> {
    validate_source_image(picture)?;
    if height == 0 || width == 0 {
        return Err(MediaError::Config(format!(
            "preserve_unchanged_rgba8_masked expects non-zero canvas, got {width}x{height}"
        )));
    }
    let hw = width
        .checked_mul(height)
        .ok_or_else(|| MediaError::Config("preserve_unchanged_rgba8_masked size overflow".into()))?;
    let expected = hw
        .checked_mul(4)
        .ok_or_else(|| MediaError::Config("preserve_unchanged_rgba8_masked RGBA8 overflow".into()))?;
    if output_rgba.len() != expected {
        return Err(MediaError::Config(format!(
            "preserve_unchanged_rgba8_masked output len {} != {width}x{height}x4 ({expected})",
            output_rgba.len()
        )));
    }
    let alpha_under = output_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| (f32::from(px[3]) / 255.0) < 0.5)
        .count();
    if (alpha_under as f64 / hw as f64) > cfg.transparent_threshold {
        return Ok((
            output_rgba,
            Kept {
                fraction: 0.0,
                scale: 1.0,
                shift: (0.0, 0.0),
                skipped: Some("the edit made the picture transparent".into()),
            },
        ));
    }
    let rgb = crate::image::rgba8_to_rgb8(&output_rgba);
    let (processed, kept) =
        preserve_unchanged_rgb8_masked(picture, outpaint_mask, &rgb, width, height, cfg)?;
    for (dst, src) in output_rgba
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(processed.as_chunks::<3>().0)
    {
        dst[0] = src[0];
        dst[1] = src[1];
        dst[2] = src[2];
    }
    Ok((output_rgba, kept))
}

/// Left, top, right and bottom of the original on its canvas; `mask` is 255 on the added sides.
pub(crate) fn place_of_original(mask: &[u8], width: usize) -> Option<[usize; 4]> {
    let (first, last) = (mask.iter().position(|&m| m < 255)?, mask.iter().rposition(|&m| m < 255)?);
    Some([first % width, first / width, last % width + 1, last / width + 1])
}

/// Puts the original back into its place on a picture painted around it (cr-629). `canvas` holds the source at its place, `mask` is 255 on
/// the added sides. The whole painted picture first gets the original's colour: mean and spread of each channel, measured where both exist.
/// What still differs along the source's edge runs out over the added sides, so that no step shows. Without `paste` the colour is all.
/// Pixels of the original that aren't opaque stay as painted.
pub fn paste_original_rgba8(painted: &mut [u8], canvas: &SourceImage, mask: &[u8], paste: bool) -> Result<()> {
    const BLOCK: usize = 32;
    const SOFT_EDGE: usize = 16;
    /// A larger difference is another shape, not another colour.
    const COLOUR: f32 = 24.0;
    validate_source_image(canvas)?;
    let (width, height, channels) = (canvas.width, canvas.height, canvas.channels);
    if mask.len() != width * height || painted.len() != mask.len() * 4 {
        return Err(MediaError::Geometry(format!(
            "paste_original: {width}x{height} canvas, {} mask and {} RGBA bytes",
            mask.len(),
            painted.len()
        )));
    }
    let Some([x0, y0, x1, y1]) = place_of_original(mask, width) else { return Ok(()) };
    let original = |i: usize| -> Option<[f32; 3]> {
        let px = &canvas.pixels[i * channels..][..channels];
        (channels == 3 || px[3] == 255).then(|| [0, 1, 2].map(|c| f32::from(px[c])))
    };
    let inside = || (y0..y1).flat_map(move |y| (x0..x1).map(move |x| (x, y)));

    let (mut count, mut sums) = (0.0_f64, [[0.0_f64; 4]; 3]);
    for (x, y) in inside() {
        let i = y * width + x;
        let Some(o) = original(i) else { continue };
        count += 1.0;
        for c in 0..3 {
            let (p, o) = (f64::from(painted[i * 4 + c]), f64::from(o[c]));
            for (sum, v) in sums[c].iter_mut().zip([p, p * p, o, o * o]) {
                *sum += v;
            }
        }
    }
    if count == 0.0 {
        return Ok(());
    }
    let tables: [[u8; 256]; 3] = std::array::from_fn(|c| {
        let [p, pp, o, oo] = sums[c].map(|s| s / count);
        let gain = ((oo - o * o + 1.0) / (pp - p * p + 1.0)).max(0.0).sqrt().clamp(0.8, 1.25);
        std::array::from_fn(|v| (gain * (v as f64 - p) + o).round().clamp(0.0, 255.0) as u8)
    });
    for px in painted.as_chunks_mut::<4>().0 {
        for c in 0..3 {
            px[c] = tables[c][usize::from(px[c])];
        }
    }
    if !paste {
        return Ok(());
    }

    let (cols, rows) = ((x1 - x0).div_ceil(BLOCK), (y1 - y0).div_ceil(BLOCK));
    let mut left = vec![[(0.0_f32, 0.0_f32); 3]; cols * rows];
    for (x, y) in inside() {
        let i = y * width + x;
        let Some(o) = original(i) else { continue };
        for c in 0..3 {
            let d = o[c] - f32::from(painted[i * 4 + c]);
            if d.abs() < COLOUR {
                let sum = &mut left[(y - y0) / BLOCK * cols + (x - x0) / BLOCK][c];
                *sum = (sum.0 + d, sum.1 + 1.0);
            }
        }
    }
    let left: Vec<[f32; 3]> = left.iter().map(|b| b.map(|(sum, n)| sum / n.max(1.0))).collect();
    // The two blocks around a place inside the source and the second one's weight.
    let between = |at: usize, n: usize| {
        let f = ((at as f32 + 0.5) / BLOCK as f32 - 0.5).clamp(0.0, (n - 1) as f32);
        (f as usize, (f as usize + 1).min(n - 1), f.fract())
    };
    // How far outside the source, as a part of that side; and how far inside its open edges.
    let beyond = |at: usize, lo: usize, hi: usize, end: usize| match at {
        _ if at < lo => (lo - at) as f32 / lo as f32,
        _ if at >= hi => (at + 1 - hi) as f32 / (end - hi) as f32,
        _ => 0.0,
    };
    let depth = |at: usize, lo: usize, hi: usize, end: usize| {
        let soft = SOFT_EDGE.min((hi - lo) / 4).max(1) as f32;
        let from = |open: bool, d: usize| if open { ((d as f32 + 0.5) / soft).min(1.0) } else { 1.0 };
        from(lo > 0, at - lo).min(from(hi < end, hi - 1 - at))
    };
    for y in 0..height {
        let (r0, r1, fy) = between(y.clamp(y0, y1 - 1) - y0, rows);
        let (out_y, in_y) = (beyond(y, y0, y1, height), (y0..y1).contains(&y));
        for x in 0..width {
            let i = y * width + x;
            let px = &mut painted[i * 4..i * 4 + 4];
            let source = if in_y && (x0..x1).contains(&x) { original(i) } else { None };
            let keep = if source.is_some() { depth(x, x0, x1, width).min(depth(y, y0, y1, height)) } else { 0.0 };
            px[3] = (f32::from(px[3]) + keep * f32::from(255 - px[3])).round() as u8;
            if keep >= 1.0 {
                px[..3].copy_from_slice(&canvas.pixels[i * channels..][..3]);
                continue;
            }
            let (c0, c1, fx) = between(x.clamp(x0, x1 - 1) - x0, cols);
            let fade = (1.0 - beyond(x, x0, x1, width)) * (1.0 - out_y);
            for c in 0..3 {
                let row = |r: usize| left[r * cols + c0][c] * (1.0 - fx) + left[r * cols + c1][c] * fx;
                let p = f32::from(px[c]) + fade * (row(r0) * (1.0 - fy) + row(r1) * fy);
                px[c] = (p + source.map_or(0.0, |o| keep * (o[c] - p))).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    Ok(())
}

/// What an edit in place didn't ask to change is the original's again (`cr-667`); how is said at the top of this file.
pub fn snapback_localized_edit_rgb8(
    picture: &SourceImage,
    output_rgb: &[u8],
    width: usize,
    height: usize,
) -> Result<(Vec<u8>, Kept)> {
    preserve_unchanged_rgb8(
        picture,
        output_rgb,
        width,
        height,
        &KeepUnchangedConfig::snapback(),
    )
}

/// Automatic drift-less localized edit snapback on RGBA8 outputs (`cr-667`), preserving exact
/// 8-bit alpha values verbatim and bypassing cleanly when either input or output has transparency.
pub fn snapback_localized_edit_rgba8(
    picture: &SourceImage,
    output_rgba: Vec<u8>,
    width: usize,
    height: usize,
) -> Result<(Vec<u8>, Kept)> {
    preserve_unchanged_rgba8_masked(
        picture,
        None,
        output_rgba,
        width,
        height,
        &KeepUnchangedConfig::snapback(),
    )
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn blend_pixel_rgb01(
    source: &[f32],
    warped: &[f32],
    hw: usize,
    i: usize,
    y: usize,
    x: usize,
    height: usize,
    width: usize,
    m_low: f32,
    m_high: f32,
    shade: Option<&Shade>,
    low_diff_small: Option<&(Vec<f32>, usize, usize)>,
) -> [f32; 3] {
    let mut wv = [
        warped[i].clamp(0.0, 1.0),
        warped[hw + i].clamp(0.0, 1.0),
        warped[2 * hw + i].clamp(0.0, 1.0),
    ];
    if let Some(shade) = shade {
        let near = sample_bilinear_chw(&shade.near, shade.h, shade.w, y, x, height, width);
        wv = shade.without(wv, [source[i], source[hw + i], source[2 * hw + i]], near, || sample_bilinear_chw(&shade.beside, shade.h, shade.w, y, x, height, width));
    }
    if m_high >= 1.0 {
        return wv;
    }
    if let Some((ld_buf, sh, sw)) = low_diff_small {
        let w_low = (m_low - m_high).max(0.0);
        let ld = if w_low > 0.0 {
            sample_bilinear_chw(ld_buf, *sh, *sw, y, x, height, width)
        } else {
            [0.0; 3]
        };
        [
            (source[i] * (1.0 - m_high) + wv[0] * m_high + w_low * ld[0]).clamp(0.0, 1.0),
            (source[hw + i] * (1.0 - m_high) + wv[1] * m_high + w_low * ld[1]).clamp(0.0, 1.0),
            (source[2 * hw + i] * (1.0 - m_high) + wv[2] * m_high + w_low * ld[2]).clamp(0.0, 1.0),
        ]
    } else {
        [
            (source[i] * (1.0 - m_low) + wv[0] * m_low).clamp(0.0, 1.0),
            (source[hw + i] * (1.0 - m_low) + wv[1] * m_low).clamp(0.0, 1.0),
            (source[2 * hw + i] * (1.0 - m_low) + wv[2] * m_low).clamp(0.0, 1.0),
        ]
    }
}

#[inline]
fn copy_source_pixel_rgb8(picture: &SourceImage, i: usize, dst: &mut [u8]) {
    if picture.channels == 3 {
        dst.copy_from_slice(&picture.pixels[i * 3..i * 3 + 3]);
    } else {
        let px = &picture.pixels[i * 4..i * 4 + 4];
        let a = u16::from(px[3]);
        if a == 255 {
            dst.copy_from_slice(&px[..3]);
        } else {
            let inv = 255 - a;
            dst[0] = ((u16::from(px[0]) * a + 255 * inv + 127) / 255) as u8;
            dst[1] = ((u16::from(px[1]) * a + 255 * inv + 127) / 255) as u8;
            dst[2] = ((u16::from(px[2]) * a + 255 * inv + 127) / 255) as u8;
        }
    }
}

// ============================================================================
// Image Resampling, Warping, Blur, Lab & Edge Correlation Helpers
// ============================================================================

fn measurement_dims(height: usize, width: usize, measure_side: usize) -> (usize, usize) {
    let long = height.max(width).max(1) as f64;
    let s = (measure_side.max(8) as f64) / long;
    let sh = ((height as f64 * s).round() as usize).max(8);
    let sw = ((width as f64 * s).round() as usize).max(8);
    (sh, sw)
}

fn composite_over_white_chw(pic: &SourceImage) -> Vec<f32> {
    let hw = pic.width * pic.height;
    let mut out = vec![0.0_f32; 3 * hw];
    if pic.channels == 3 {
        for (i, px) in pic.pixels.as_chunks::<3>().0.iter().enumerate() {
            out[i] = f32::from(px[0]) / 255.0;
            out[hw + i] = f32::from(px[1]) / 255.0;
            out[2 * hw + i] = f32::from(px[2]) / 255.0;
        }
    } else {
        for (i, px) in pic.pixels.as_chunks::<4>().0.iter().enumerate() {
            let a = f32::from(px[3]) / 255.0;
            let inv_a = 1.0 - a;
            out[i] = (f32::from(px[0]) / 255.0) * a + inv_a;
            out[hw + i] = (f32::from(px[1]) / 255.0) * a + inv_a;
            out[2 * hw + i] = (f32::from(px[2]) / 255.0) * a + inv_a;
        }
    }
    out
}

#[derive(Clone, Copy)]
enum WarpMode {
    /// For comparing.
    Bilinear,
    /// For showing: no row or column of the edge repeats ([`read_at`]).
    Bicubic,
}

/// Where pixel `i` of a side of `n` is read as the picture is scaled and moved; beyond its edges too.
#[inline]
fn read_at_free(i: usize, n: usize, scale: f64, shift: f64) -> f64 {
    let side = n as f64;
    (scale * (2.0 * (i as f64 + 0.5) / side - 1.0) + shift + 1.0) * side * 0.5 - 0.5
}

/// The same within the picture: beyond an edge `mirror` turns back, so that no row or column repeats there; else the last one does.
#[inline]
fn read_at(i: usize, n: usize, scale: f64, shift: f64, mirror: bool) -> f64 {
    let (at, end) = (read_at_free(i, n, scale, shift), (n - 1) as f64);
    let read = if !mirror { at } else if at < 0.0 { -at } else if at > end { 2.0 * end - at } else { at };
    read.clamp(0.0, end)
}

#[inline]
fn cubic_weight(t: f32) -> f32 {
    // Keys cubic with a = -0.75 (exact PyTorch `F.grid_sample(..., mode="bicubic")`).
    let a = -0.75_f32;
    let x = t.abs();
    if x <= 1.0 {
        ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a
    } else {
        0.0
    }
}

/// Affine warp matching `F.affine_grid([[sx, 0, tx], [0, sy, ty]])` +
/// `F.grid_sample(..., padding_mode="border", align_corners=False)`, but for the edges ([`read_at`]).
#[allow(clippy::too_many_arguments)]
fn warp_chw(
    x: &[f32],
    channels: usize,
    h: usize,
    w: usize,
    sx: f64,
    sy: f64,
    tx: f64,
    ty: f64,
    mode: WarpMode,
) -> Vec<f32> {
    if sx == 1.0 && sy == 1.0 && tx == 0.0 && ty == 0.0 {
        return x.to_vec();
    }
    let hw = h * w;
    let mut out = vec![0.0_f32; channels * hw];
    let max_y = (h - 1) as isize;
    let max_x = (w - 1) as isize;
    let mirror = matches!(mode, WarpMode::Bicubic);

    match mode {
        WarpMode::Bilinear => {
            let mut x_lut = Vec::with_capacity(w);
            for ix in 0..w {
                let fx = read_at(ix, w, sx, tx, mirror);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(w - 1);
                let wx = (fx - x0 as f64) as f32;
                x_lut.push((x0, x1, wx));
            }
            for iy in 0..h {
                let fy = read_at(iy, h, sy, ty, mirror);
                let y0 = fy.floor() as usize;
                let y1 = (y0 + 1).min(h - 1);
                let wy = (fy - y0 as f64) as f32;
                for c in 0..channels {
                    let base = c * hw;
                    let r0 = &x[base + y0 * w..base + (y0 + 1) * w];
                    let r1 = &x[base + y1 * w..base + (y1 + 1) * w];
                    let dst_row = &mut out[base + iy * w..base + (iy + 1) * w];
                    for (dst, &(x0, x1, wx)) in dst_row.iter_mut().zip(x_lut.iter()) {
                        let v00 = r0[x0];
                        let v01 = r0[x1];
                        let v10 = r1[x0];
                        let v11 = r1[x1];
                        let top = v00 + (v01 - v00) * wx;
                        let bot = v10 + (v11 - v10) * wx;
                        *dst = top + (bot - top) * wy;
                    }
                }
            }
        }
        WarpMode::Bicubic => {
            let mut x_lut = Vec::with_capacity(w);
            for ix in 0..w {
                let fx = read_at(ix, w, sx, tx, mirror);
                let x_base = fx.floor() as isize;
                let dx = (fx - x_base as f64) as f32;
                let wx = [
                    cubic_weight(dx + 1.0),
                    cubic_weight(dx),
                    cubic_weight(1.0 - dx),
                    cubic_weight(2.0 - dx),
                ];
                let xs = [
                    (x_base - 1).clamp(0, max_x) as usize,
                    x_base.clamp(0, max_x) as usize,
                    (x_base + 1).clamp(0, max_x) as usize,
                    (x_base + 2).clamp(0, max_x) as usize,
                ];
                x_lut.push((xs, wx));
            }
            for c in 0..channels {
                let src_plane = &x[c * hw..(c + 1) * hw];
                let dst_plane = &mut out[c * hw..(c + 1) * hw];
                dst_plane
                    .par_chunks_exact_mut(w)
                    .enumerate()
                    .for_each(|(iy, dst_row)| {
                        let fy = read_at(iy, h, sy, ty, mirror);
                        let y_base = fy.floor() as isize;
                        let dy = (fy - y_base as f64) as f32;
                        let wy = [
                            cubic_weight(dy + 1.0),
                            cubic_weight(dy),
                            cubic_weight(1.0 - dy),
                            cubic_weight(2.0 - dy),
                        ];
                        let ys = [
                            (y_base - 1).clamp(0, max_y) as usize,
                            y_base.clamp(0, max_y) as usize,
                            (y_base + 1).clamp(0, max_y) as usize,
                            (y_base + 2).clamp(0, max_y) as usize,
                        ];
                        let r0 = &src_plane[ys[0] * w..(ys[0] + 1) * w];
                        let r1 = &src_plane[ys[1] * w..(ys[1] + 1) * w];
                        let r2 = &src_plane[ys[2] * w..(ys[2] + 1) * w];
                        let r3 = &src_plane[ys[3] * w..(ys[3] + 1) * w];
                        for (dst, &(xs, wx)) in dst_row.iter_mut().zip(x_lut.iter()) {
                            let v0 = r0[xs[0]] * wx[0]
                                + r0[xs[1]] * wx[1]
                                + r0[xs[2]] * wx[2]
                                + r0[xs[3]] * wx[3];
                            let v1 = r1[xs[0]] * wx[0]
                                + r1[xs[1]] * wx[1]
                                + r1[xs[2]] * wx[2]
                                + r1[xs[3]] * wx[3];
                            let v2 = r2[xs[0]] * wx[0]
                                + r2[xs[1]] * wx[1]
                                + r2[xs[2]] * wx[2]
                                + r2[xs[3]] * wx[3];
                            let v3 = r3[xs[0]] * wx[0]
                                + r3[xs[1]] * wx[1]
                                + r3[xs[2]] * wx[2]
                                + r3[xs[3]] * wx[3];
                            *dst = v0 * wy[0] + v1 * wy[1] + v2 * wy[2] + v3 * wy[3];
                        }
                    });
            }
        }
    }
    out
}

/// Separable Gaussian blur over `[C, H, W]` with edge replication (`keep.py::_blur`,
/// delegated per channel to unclamped [`crate::mask::gaussian_blur_plane_unclamped_f32`] so
/// signed residuals in `[-1.0, 1.0]` are preserved without `[0.0, 1.0]` clamping).
pub(crate) fn gaussian_blur_chw(
    x: &[f32],
    channels: usize,
    h: usize,
    w: usize,
    sigma: f32,
) -> Result<Vec<f32>> {
    let planes = x[..channels * h * w].par_chunks_exact(h * w).map(|plane| crate::mask::gaussian_blur_plane_unclamped_f32(plane, w, h, sigma));
    Ok(planes.collect::<std::result::Result<Vec<_>, _>>()?.concat())
}

/// Normalized-convolution Gaussian blur scoped strictly to `valid == true` pixels so synthetic
/// outpaint margins (`valid == false`) contribute exact `0.0` weight and never bleed across the
/// interior boundary (`cr-709`), while keeping signed signal channels unclamped.
fn gaussian_blur_chw_masked(
    x: &[f32],
    channels: usize,
    h: usize,
    w: usize,
    sigma: f32,
    valid: Option<&[bool]>,
) -> Result<Vec<f32>> {
    let Some(valid) = valid else {
        return gaussian_blur_chw(x, channels, h, w, sigma);
    };
    let hw = h * w;
    if sigma <= 0.0 {
        let mut out = vec![0.0_f32; channels * hw];
        for c in 0..channels {
            let base = c * hw;
            for i in 0..hw {
                if valid[i] {
                    out[base + i] = x[base + i];
                }
            }
        }
        return Ok(out);
    }
    let w_mask: Vec<f32> = valid.iter().map(|&v| if v { 1.0_f32 } else { 0.0_f32 }).collect();
    let w_blur = crate::mask::gaussian_blur_mask_separable_f32(&w_mask, w, h, sigma)?;
    let mut masked_plane = vec![0.0_f32; hw];
    let mut out = vec![0.0_f32; channels * hw];
    for c in 0..channels {
        let base = c * hw;
        for i in 0..hw {
            masked_plane[i] = if valid[i] { x[base + i] } else { 0.0_f32 };
        }
        let blurred = crate::mask::gaussian_blur_plane_unclamped_f32(&masked_plane, w, h, sigma)?;
        for i in 0..hw {
            if valid[i] {
                out[base + i] = blurred[i] / w_blur[i].max(1e-6);
            }
        }
    }
    Ok(out)
}

/// Conservatively downsample `outpaint_mask` (`0` = valid interior overlap, `> 0` = feather/margin)
/// onto the `(sh, sw)` measurement grid using the exact area footprints of
/// [`crate::resize::resize_area_chw_f32`] so no measurement pixel marked `true` ever mixes
/// synthetic outpaint fill (`White` / `EdgeSmear`) into the interior (`cr-709`).
fn downsample_valid_interior_mask(
    mask: &[u8],
    height: usize,
    width: usize,
    sh: usize,
    sw: usize,
) -> Vec<bool> {
    if height == sh && width == sw {
        return mask.iter().map(|&m| m == 0).collect();
    }
    let y_bounds: Vec<(usize, usize)> = (0..sh)
        .map(|dy| {
            let y0 = (dy * height) / sh;
            let y1 = ((dy + 1) * height).div_ceil(sh).max(y0 + 1).min(height);
            (y0, y1)
        })
        .collect();
    let x_bounds: Vec<(usize, usize)> = (0..sw)
        .map(|dx| {
            let x0 = (dx * width) / sw;
            let x1 = ((dx + 1) * width).div_ceil(sw).max(x0 + 1).min(width);
            (x0, x1)
        })
        .collect();
    let mut valid = vec![false; sh * sw];
    let mut any_valid = false;
    for (dy, &(y0, y1)) in y_bounds.iter().enumerate() {
        for (dx, &(x0, x1)) in x_bounds.iter().enumerate() {
            let mut all_interior = true;
            'cell: for sy in y0..y1 {
                let row = &mask[sy * width..sy * width + width];
                for &m in &row[x0..x1] {
                    if m != 0 {
                        all_interior = false;
                        break 'cell;
                    }
                }
            }
            if all_interior {
                valid[dy * sw + dx] = true;
                any_valid = true;
            }
        }
    }
    if any_valid {
        return valid;
    }
    // Fallback for extremely thin valid strips: sample each measurement cell's center pixel.
    for (dy, &(y0, y1)) in y_bounds.iter().enumerate() {
        let cy = (y0 + y1) / 2;
        for (dx, &(x0, x1)) in x_bounds.iter().enumerate() {
            let cx = (x0 + x1) / 2;
            valid[dy * sw + dx] = mask[cy * width + cx] == 0;
        }
    }
    valid
}

#[inline]
pub(crate) fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).max(0.0).powf(2.4)
    }
}

#[inline]
pub(crate) fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.0031308 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// sRGB `[0, 1]` pixel to CIE Lab (D65), matching IEC 61966-2-1 & `keep.py::_lab`.
#[inline]
pub(crate) fn rgb_pixel_to_lab(rgb: [f32; 3]) -> [f32; 3] {
    const DELTA: f32 = 6.0 / 29.0;
    const DELTA3: f32 = DELTA * DELTA * DELTA;
    const INV_3DELTA2: f32 = 1.0 / (3.0 * DELTA * DELTA);
    let r = srgb_to_linear(rgb[0]);
    let g = srgb_to_linear(rgb[1]);
    let b = srgb_to_linear(rgb[2]);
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

/// Exact inverse of [`rgb_pixel_to_lab`] returning clamped sRGB `[0, 1]`.
#[inline]
pub(crate) fn lab_pixel_to_rgb(lab: [f32; 3]) -> [f32; 3] {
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

    [
        linear_to_srgb(rl.clamp(0.0, 1.0)).clamp(0.0, 1.0),
        linear_to_srgb(gl.clamp(0.0, 1.0)).clamp(0.0, 1.0),
        linear_to_srgb(bl.clamp(0.0, 1.0)).clamp(0.0, 1.0),
    ]
}

/// 1D exact squared Euclidean distance transform (Felzenszwalb & Huttenlocher 2012, `O(n)`).
/// Uses `f32::INFINITY` sentinel so there is zero large-constant cancellation error.
fn edt_1d_sq(f: &[f32], out: &mut [f32], v: &mut [usize], z: &mut [f32]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;

    for q in 1..n {
        let fq = f[q];
        if !fq.is_finite() {
            continue;
        }
        let qf = q as f32;
        loop {
            let vk = v[k];
            let fvk = f[vk];
            let s = if !fvk.is_finite() {
                f32::NEG_INFINITY
            } else {
                let vkf = vk as f32;
                ((fq + qf * qf) - (fvk + vkf * vkf)) / (2.0 * (qf - vkf))
            };
            if s <= z[k] {
                if k == 0 {
                    v[0] = q;
                    z[0] = f32::NEG_INFINITY;
                    z[1] = f32::INFINITY;
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f32::INFINITY;
                break;
            }
        }
    }

    let mut idx = 0usize;
    for (q, slot) in out.iter_mut().enumerate() {
        let qf = q as f32;
        while z[idx + 1] < qf {
            idx += 1;
        }
        let vk = v[idx];
        let fvk = f[vk];
        if !fvk.is_finite() {
            *slot = f32::INFINITY;
        } else {
            let d = qf - (vk as f32);
            *slot = d * d + fvk;
        }
    }
}

/// Exact 2D squared Euclidean distance transform (`O(W·H)`): `0.0` on `core == true`, squared L2
/// distance in pixels to the nearest `core == true` pixel outside (`f32::INFINITY` if empty).
pub(crate) fn euclidean_distance_transform_sq(core: &[bool], w: usize, h: usize) -> Vec<f32> {
    let mut tmp = vec![0.0_f32; w * h];
    let max_dim = w.max(h).max(1);
    let mut f_buf = vec![0.0_f32; max_dim];
    let mut out_buf = vec![0.0_f32; max_dim];
    let mut v_buf = vec![0usize; max_dim];
    let mut z_buf = vec![0.0_f32; max_dim + 1];

    // Pass 1: along columns (Y).
    for x in 0..w {
        for y in 0..h {
            f_buf[y] = if core[y * w + x] { 0.0 } else { f32::INFINITY };
        }
        edt_1d_sq(
            &f_buf[..h],
            &mut out_buf[..h],
            &mut v_buf[..h],
            &mut z_buf[..=h],
        );
        for y in 0..h {
            tmp[y * w + x] = out_buf[y];
        }
    }

    // Pass 2: along rows (X).
    let mut dist_sq = vec![0.0_f32; w * h];
    for y in 0..h {
        let row = y * w;
        f_buf[..w].copy_from_slice(&tmp[row..row + w]);
        edt_1d_sq(
            &f_buf[..w],
            &mut dist_sq[row..row + w],
            &mut v_buf[..w],
            &mut z_buf[..=w],
        );
    }
    dist_sq
}

/// On-the-fly half-pixel bilinear sample of a compact `[3, sh, sw]` plane at full-canvas `(y, x)`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn sample_bilinear_chw<const C: usize>(
    planes: &[f32],
    sh: usize,
    sw: usize,
    oy: usize,
    ox: usize,
    out_h: usize,
    out_w: usize,
) -> [f32; C] {
    let shw = sh * sw;
    let fy = (((oy as f64 + 0.5) * (sh as f64 / out_h as f64)) - 0.5).clamp(0.0, (sh - 1) as f64);
    let fx = (((ox as f64 + 0.5) * (sw as f64 / out_w as f64)) - 0.5).clamp(0.0, (sw - 1) as f64);
    let y0 = fy.floor() as usize;
    let x0 = fx.floor() as usize;
    let y1 = (y0 + 1).min(sh - 1);
    let x1 = (x0 + 1).min(sw - 1);
    let wy = (fy - y0 as f64) as f32;
    let wx = (fx - x0 as f64) as f32;
    let i00 = y0 * sw + x0;
    let i01 = y0 * sw + x1;
    let i10 = y1 * sw + x0;
    let i11 = y1 * sw + x1;
    let mut out = [0.0_f32; C];
    for c in 0..C {
        let base = c * shw;
        let top = planes[base + i00] + (planes[base + i01] - planes[base + i00]) * wx;
        let bot = planes[base + i10] + (planes[base + i11] - planes[base + i10]) * wx;
        out[c] = top + (bot - top) * wy;
    }
    out
}

pub(crate) fn rgb_to_lab_chw(rgb: &[f32], h: usize, w: usize) -> Vec<f32> {
    let hw = h * w;
    let mut lab = vec![0.0_f32; 3 * hw];
    let (l_plane, ab) = lab.split_at_mut(hw);
    let (a_plane, b_plane) = ab.split_at_mut(hw);
    let r_plane = &rgb[0..hw];
    let g_plane = &rgb[hw..2 * hw];
    let b_src = &rgb[2 * hw..3 * hw];
    l_plane
        .par_iter_mut()
        .zip(a_plane.par_iter_mut())
        .zip(b_plane.par_iter_mut())
        .enumerate()
        .for_each(|(i, ((l, a), b))| {
            let p = rgb_pixel_to_lab([r_plane[i], g_plane[i], b_src[i]]);
            *l = p[0];
            *a = p[1];
            *b = p[2];
        });
    lab
}

pub(crate) fn mean_rgb_gray(rgb: &[f32], h: usize, w: usize) -> Vec<f32> {
    let hw = h * w;
    let mut gray = vec![0.0_f32; hw];
    for i in 0..hw {
        gray[i] = (rgb[i] + rgb[hw + i] + rgb[2 * hw + i]) * (1.0 / 3.0);
    }
    gray
}

/// Gradient magnitude, optionally Hann-windowed (`keep.py::_edges`).
pub(crate) fn edge_map(gray: &[f32], h: usize, w: usize, window: bool, hann_h: &[f32], hann_w: &[f32]) -> Vec<f32> {
    let hw = h * w;
    let mut e = vec![0.0_f32; hw];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let gx = if x + 1 < w {
                gray[row + x + 1] - gray[row + x]
            } else {
                0.0
            };
            let gy = if y + 1 < h {
                gray[(y + 1) * w + x] - gray[row + x]
            } else {
                0.0
            };
            e[row + x] = (gx * gx + gy * gy).sqrt();
        }
    }
    if !window {
        return e;
    }
    let mean = (e.iter().map(|&v| f64::from(v)).sum::<f64>() / hw as f64) as f32;
    for (y, &hh) in hann_h.iter().enumerate().take(h) {
        let row = y * w;
        for (x, &hw_v) in hann_w.iter().enumerate().take(w) {
            e[row + x] = (e[row + x] - mean) * hh * hw_v;
        }
    }
    e
}

/// Normalized Pearson correlation of two edge maps inside a 4% border margin (`keep.py::_match`).
pub(crate) fn match_edges(a: &[f32], b: &[f32], h: usize, w: usize) -> f64 {
    let raw_m = ((0.04 * (h.max(w) as f64)).round() as usize).max(1);
    let m = raw_m.min((h.min(w).saturating_sub(1)) / 2);
    let mut count = 0usize;
    let mut sum_a = 0.0_f64;
    let mut sum_b = 0.0_f64;
    for y in m..(h - m) {
        let row = y * w;
        for x in m..(w - m) {
            sum_a += f64::from(a[row + x]);
            sum_b += f64::from(b[row + x]);
            count += 1;
        }
    }
    if count == 0 {
        return 0.0;
    }
    let mean_a = sum_a / count as f64;
    let mean_b = sum_b / count as f64;
    let mut dot = 0.0_f64;
    let mut na2 = 0.0_f64;
    let mut nb2 = 0.0_f64;
    for y in m..(h - m) {
        let row = y * w;
        for x in m..(w - m) {
            let da = f64::from(a[row + x]) - mean_a;
            let db = f64::from(b[row + x]) - mean_b;
            dot += da * db;
            na2 += da * da;
            nb2 += db * db;
        }
    }
    let denom = (na2.sqrt() * nb2.sqrt()).max(1e-9);
    dot / denom
}

/// What the model's drift did to the light, to be taken out of its own pixels: what changed evenly, and near what's kept also the rest of the
/// difference there. One shift for all wouldn't do: a wall that got lighter would shine around a jacket that didn't. Only what is still the original's
/// is changed, and the ground that goes on from it where a thing was taken away: a new white background stays white.
///
/// How far, the small picture says. A pixel is only asked by itself where a new thing begins: farther in, the original's own picture, a print or a stripe,
/// would show in what was painted over it.
struct Shade {
    even: [[f32; 2]; 3],
    /// `[9, h, w]`: the rest (Lab), how much of a place goes into the original's light, the colour of the ground around it (Lab), in the
    /// model's light, how much ground there is, and how much of the place goes there if its pixel says so.
    near: Vec<f32>,
    /// `[3, h, w]`: the model's colour (Lab) around a place, of what goes there.
    beside: Vec<f32>,
    h: usize,
    w: usize,
}

impl Shade {
    /// `still` is what's kept and hardly moved, `between` how far a place is the original's all the same. `reach` is how far the seam goes.
    #[allow(clippy::too_many_arguments)]
    fn of(source: &[f32], moved: &[f32], even: [[f32; 2]; 3], off: &[f32], still: impl Fn(usize) -> bool, between: impl Fn(usize) -> f32, within: impl Fn(usize) -> bool, reach: f32, h: usize, w: usize) -> Result<Self> {
        /// So little of what's kept around it, and the even change alone counts.
        const LITTLE: f32 = 0.02;
        let hw = h * w;
        let lab = |v: &[f32], i: usize| [0, 1, 2].map(|c| v[c * hw + i]);
        let mut planes = vec![0.0_f32; 8 * hw];
        for i in (0..hw).filter(|&i| still(i)) {
            let back = without_even(even, lab(moved, i));
            for c in 0..3 {
                planes[c * hw + i] = (source[c * hw + i] - back[c]).clamp(-KEEP_STILL_DELTA_E, KEEP_STILL_DELTA_E);
            }
            planes[3 * hw + i] = 1.0;
        }
        let was = |i: usize| with_even(even, lab(source, i), KEEP_EVEN_DELTA_E);
        let ground = goes_on(|i| lab(moved, i), was, &still, &within, h, w);
        for (i, &(much, from)) in ground.iter().enumerate() {
            for c in 0..3 {
                planes[(4 + c) * hw + i] = was(from)[c] * much;
            }
            planes[7 * hw + i] = much;
        }
        let mut near = gaussian_blur_chw(&planes, 8, h, w, (reach * 0.5).max(0.5))?;
        let beside = goes_over(|i| lab(moved, i), |i| off[i] <= KEEP_CHANGED_DELTA_E, |i| if still(i) { 1.0 } else { between(i) }, within, [0.25 * reach, 3.0 * reach], h, w);
        for i in 0..hw {
            for c in 0..3 {
                near[c * hw + i] /= near[3 * hw + i] + LITTLE;
                near[(4 + c) * hw + i] /= near[7 * hw + i].max(1e-6);
            }
        }
        let part: Vec<f32> = ground.iter().zip(&beside).map(|(ground, beside)| ground.0.max(*beside)).collect();
        let rim = Rim::of(&part, moved, h, w, h.max(w))?;
        near[3 * hw..4 * hw].copy_from_slice(&rim.whole);
        near.extend(rim.asked);
        Ok(Self { even, near, beside: rim.beside, h, w })
    }

    /// `rgb` lies over `source` and has `near` and `beside` around it. It goes into the original's light as far as its place does; where a new thing begins,
    /// if it is still the original's or has the colour of what goes there; and if it has the colour of the ground beside it, as the sky between hairs.
    fn without(&self, rgb: [f32; 3], source: [f32; 3], near: [f32; 9], beside: impl FnOnce() -> [f32; 3]) -> [f32; 3] {
        let ground_here = (near[7] * 5.0).min(1.0);
        if near[3].max(near[8]).max(ground_here) <= 0.0 { return rgb; }
        let like = |lab: [f32; 3], other: [f32; 3]| fades(apart(lab, other), SAME_DELTA_E, KEEP_CHANGED_DELTA_E);
        let lab = rgb_pixel_to_lab(rgb);
        let even = without_even(self.even, lab);
        let back: [f32; 3] = std::array::from_fn(|c| even[c] + near[c]);
        let mut part = near[3];
        if ground_here > part { part = part.max(ground_here * like(lab, [near[4], near[5], near[6]])); }
        if near[8] > part {
            let still_its = fades(apart(back, rgb_pixel_to_lab(source)), KEEP_CHANGED_DELTA_E, OWN_COLOUR_DELTA_E);
            part = part.max(near[8] * still_its.max(like(lab, beside())));
        }
        if part <= 0.0 { rgb } else { lab_pixel_to_rgb(std::array::from_fn(|c| lab[c] + (back[c] - lab[c]) * part)) }
    }
}

pub(crate) fn apart(a: [f32; 3], b: [f32; 3]) -> f32 {
    (0..3).map(|c| (a[c] - b[c]).powi(2)).sum::<f32>().sqrt()
}

/// `lab` with the even change `line`, which moves it by at most `most`.
fn with_even(line: [[f32; 2]; 3], lab: [f32; 3], most: f32) -> [f32; 3] {
    let by = at_most(std::array::from_fn(|c| line[c][0] * lab[c] + line[c][1] - lab[c]), most);
    std::array::from_fn(|c| lab[c] + by[c])
}

/// `lab` without the even change `line`.
fn without_even(line: [[f32; 2]; 3], lab: [f32; 3]) -> [f32; 3] {
    let by = at_most(std::array::from_fn(|c| (lab[c] - line[c][1]) / line[c][0] - lab[c]), KEEP_EVEN_DELTA_E);
    std::array::from_fn(|c| lab[c] + by[c])
}

/// `by`, but no longer than `most`. Far from the colours it was fitted on an even change says nothing: after a dark thing alone, white would become grey.
fn at_most(by: [f32; 3], most: f32) -> [f32; 3] {
    let long = apart(by, [0.0; 3]);
    if long <= most { by } else { by.map(|v| v * most / long) }
}

/// 1 up to `from`, 0 at `to`.
pub(crate) fn fades(off: f32, from: f32, to: f32) -> f32 {
    ((to - off) / (to - from)).clamp(0.0, 1.0)
}

/// Where a picture is `still` the original's, and what goes on from there without an edge and in much the same colour: the wall behind a thing that was
/// taken away. `is` is a place's colour, `was` the one it would have had without the edit. Only `within` is looked at. It's 1 there and fades to 0 as the
/// colour gets another one, else a new thing's soft shadow would get an edge. With each comes the place it goes on from.
pub(crate) fn goes_on(is: impl Fn(usize) -> [f32; 3], was: impl Fn(usize) -> [f32; 3], still: impl Fn(usize) -> bool, within: impl Fn(usize) -> bool, h: usize, w: usize) -> Vec<(f32, usize)> {
    let as_from = |k: usize, from: usize| fades(apart(is(k), was(from)), SAME_DELTA_E, KEEP_CHANGED_DELTA_E);
    let mut ground: Vec<(f32, usize)> = (0..h * w).map(|i| (if still(i) { as_from(i, i) } else { 0.0 }, i)).collect();
    let mut next: VecDeque<usize> = (0..h * w).filter(|&i| ground[i].0 > 0.0).collect();
    while let Some(i) = next.pop_front() {
        let (x, y, from) = (i % w, i / w, ground[i].1);
        for (inside, k) in [(x > 0, i.wrapping_sub(1)), (x + 1 < w, i + 1), (y > 0, i.wrapping_sub(w)), (y + 1 < h, i + w)] {
            if inside && ground[k].0 == 0.0 && within(k) && apart(is(i), is(k)) < EDGE_DELTA_E && as_from(k, from) > 0.0 {
                ground[k] = (as_from(k, from), from);
                next.push_back(k);
            }
        }
    }
    ground
}

/// So far, in pixels of a small picture of 512, from where a new thing begins the full picture's pixels are asked one by one.
const RIM: usize = 3;

/// How much of each place goes into the original's light, where a new thing begins: there the small picture gives way to the pixels, softly.
pub(crate) struct Rim {
    /// How much of a place goes there, whatever its pixels are. It ends before the new thing.
    pub(crate) whole: Vec<f32>,
    /// How much of it goes there if the pixel says so. It ends a little within.
    pub(crate) asked: Vec<f32>,
    /// `[3, h, w]`: the model's colour (Lab) around a place, of what goes there.
    pub(crate) beside: Vec<f32>,
}

impl Rim {
    /// `part` is how much of each place goes there, `moved` the model's picture (Lab), `side` the longer side of the whole small picture.
    pub(crate) fn of(part: &[f32], moved: &[f32], h: usize, w: usize, side: usize) -> Result<Self> {
        let (hw, rim) = (h * w, (RIM * side / 512).max(1));
        let nearby = |pick: fn(f32, f32) -> f32| {
            let over = |of: &[f32], line: &dyn Fn(usize) -> (usize, usize, usize, usize)| -> Vec<f32> {
                (0..hw).map(|i| { let (at, n, first, by) = line(i); let [from, to] = around(at, n, rim); (from..to).map(|k| of[first + k * by]).reduce(pick).unwrap_or(0.0) }).collect()
            };
            gaussian_blur_chw(&over(&over(part, &|i| (i % w, w, i / w * w, 1)), &|i| (i / w, h, i % w, w)), 1, h, w, 0.5 * rim as f32)
        };
        let colours: Vec<f32> = (0..4 * hw).map(|i| part[i % hw] * if i < hw { 1.0 } else { moved[i - hw] }).collect();
        let colours = gaussian_blur_chw(&colours, 4, h, w, rim as f32)?;
        let beside = (hw..4 * hw).map(|i| colours[i] / colours[i % hw].max(1e-6)).collect();
        Ok(Self { whole: nearby(f32::min)?, asked: nearby(f32::max)?, beside })
    }
}

/// So alike, from -1 to 1, is the structure of a place that's still the original's.
pub(crate) const SAME_STRUCTURE: f64 = 0.8;

/// How far each place within what was `painted` is the original's all the same (`its`): between the legs of somebody new there's still the original's floor. It
/// has the `same_structure`, so it's no new thing that only looks like it; or it's like the original's up to its edges, as a plain wall is, or like what's
/// `kept` beside it. `side` is the longer side of the whole small picture.
#[allow(clippy::too_many_arguments)]
pub(crate) fn in_gaps(source: &[f32], moved: &[f32], its: impl Fn(usize) -> bool, same_structure: impl Fn(usize) -> bool, kept: impl Fn(usize) -> bool, painted: impl Fn(usize) -> bool, h: usize, w: usize, side: usize) -> Vec<f32> {
    let colour = |of: &[f32], i: usize| [0, 1, 2].map(|c| of[c * h * w + i]);
    let mut gaps = whole_gaps(|i| colour(moved, i), |i| colour(source, i), &its, kept, painted, h, w, side);
    (0..h * w).filter(|&i| its(i) && same_structure(i)).for_each(|i| gaps[i] = 1.0);
    gaps
}

/// An edge of 10 ΔE rises by so much from pixel to pixel, as soft as the small picture is.
const EDGE_DELTA_E: f32 = 2.0;

/// How far each place is in a gap of a new thing. That's an area, up to where the model's picture has an edge, which has the colour of what's `kept` to its left
/// or right, above or below: the wall behind somebody new, also where somebody else stood before it. Or one gets anywhere in it from what's `alike` in the
/// original without an edge there (`was`) either, also into a shadow. A new thing of which a part happens to look like what was there has the original's edges
/// under it.
#[allow(clippy::too_many_arguments)]
fn whole_gaps(is: impl Fn(usize) -> [f32; 3], was: impl Fn(usize) -> [f32; 3], alike: impl Fn(usize) -> bool, kept: impl Fn(usize) -> bool, within: impl Fn(usize) -> bool, h: usize, w: usize, side: usize) -> Vec<f32> {
    // Anything smaller stands for nothing: 5 pixels by 5 of 512.
    let least = (5 * side / 512).pow(2);
    let beside = |i: usize| [(i % w > 0, i.wrapping_sub(1)), (i % w + 1 < w, i + 1), (i >= w, i.wrapping_sub(w)), (i + w < h * w, i + w)].into_iter().filter(|(inside, _)| *inside).map(|(_, k)| k);
    // Everything one gets to from `area` by the steps that `goes` allows.
    let all = |mut area: Vec<usize>, seen: &mut [bool], goes: &dyn Fn(usize, usize) -> bool| -> Vec<usize> {
        let mut at = 0;
        while let Some(&i) = area.get(at) {
            for k in beside(i) {
                if !seen[k] && goes(i, k) {
                    seen[k] = true;
                    area.push(k);
                }
            }
            at += 1;
        }
        area
    };
    let no_edge = |i: usize, k: usize| within(k) && apart(is(i), is(k)) < EDGE_DELTA_E;
    // The next place that's kept, to each side.
    let next = |back: bool, by: usize| -> Vec<usize> {
        let mut next = vec![usize::MAX; h * w];
        for at in 0..h * w {
            let i = if back { h * w - 1 - at } else { at };
            let before = match (back, by) { (false, 1) => i % w > 0, (true, 1) => i % w + 1 < w, (false, _) => i >= w, (true, _) => i + w < h * w };
            next[i] = if kept(i) { i } else if before { next[if back { i + by } else { i - by }] } else { usize::MAX };
        }
        next
    };
    let sides = [next(false, 1), next(true, 1), next(false, w), next(true, w)];
    let like_kept = |i: usize| sides.iter().filter(|side| side[i] != usize::MAX).map(|side| fades(apart(is(i), is(side[i])), SAME_DELTA_E, KEEP_STILL_DELTA_E)).fold(0.0, f32::max);
    let (mut seen, mut reached, mut gaps) = (vec![false; h * w], vec![false; h * w], vec![0.0; h * w]);
    for first in (0..h * w).filter(|&i| within(i)) {
        if seen[first] { continue; }
        seen[first] = true;
        let area = all(vec![first], &mut seen, &no_edge);
        if area.len() < least { continue; }
        // From half of an area on it counts, from three quarters on in full.
        let much = |of: f32| 1.0 - fades(of / area.len() as f32, 0.5, 0.75);
        let ground = much(area.iter().map(|&i| like_kept(i)).sum());
        let its: Vec<usize> = area.iter().copied().filter(|&i| alike(i)).collect();
        its.iter().for_each(|&i| reached[i] = true);
        let part = much(all(its.clone(), &mut reached, &|i, k| no_edge(i, k) && apart(was(i), was(k)) < EDGE_DELTA_E).len() as f32);
        area.iter().for_each(|&i| gaps[i] = ground);
        its.into_iter().for_each(|i| gaps[i] = part.max(ground));
    }
    gaps
}

/// How near a place is to what's `still` the original's: 1 up to `fade[0]` from where it is in full, and nothing from `fade[1]` on. A way costs its pixels,
/// and three for each ΔE that the model's colour changes on it, unless both places are `alike` in the original. So what's taken back ends at a new thing, and
/// in the light around a lamp it fades more slowly than the light does: no ring.
pub(crate) fn goes_over(is: impl Fn(usize) -> [f32; 3], alike: impl Fn(usize) -> bool, still: impl Fn(usize) -> f32, within: impl Fn(usize) -> bool, fade: [f32; 2], h: usize, w: usize) -> Vec<f32> {
    let mut far: Vec<f32> = (0..h * w).map(|i| match still(i) { 1.0 => 0.0, much => fade[1] - much * (fade[1] - fade[0]) }).collect();
    let step = |i: usize, k: usize| if !within(k) { f32::INFINITY } else if alike(i) && alike(k) { 1.0 } else { 1.0 + 3.0 * apart(is(i), is(k)) };
    for _ in 0..2 {
        for i in 0..h * w {
            for (inside, k) in [(i % w > 0, i.wrapping_sub(1)), (i >= w, i.wrapping_sub(w))] {
                if inside && far[k] < fade[1] { far[i] = far[i].min(far[k] + step(k, i)); }
            }
        }
        for i in (0..h * w).rev() {
            for (inside, k) in [(i % w + 1 < w, i + 1), (i + w < h * w, i + w)] {
                if inside && far[k] < fade[1] { far[i] = far[i].min(far[k] + step(k, i)); }
            }
        }
    }
    far.iter().map(|&far| fades(far, fade[0], fade[1])).collect()
}

/// `is`, and with it every gap that no disc of `radius` fits into. Nothing if one fits nowhere.
fn without_gaps(is: &[bool], radius: f32, h: usize, w: usize) -> Option<Vec<bool>> {
    let deep: Vec<bool> = euclidean_distance_transform_sq(is, w, h).iter().map(|d| *d >= radius * radius).collect();
    deep.contains(&true).then(|| euclidean_distance_transform_sq(&deep, w, h).iter().zip(is).map(|(d, is)| *is || *d > radius * radius).collect())
}

/// Where most of the 5 by 5 pixels around one are so. A single one that is stands for nothing.
fn mostly(h: usize, w: usize, is: impl Fn(usize) -> bool) -> Vec<bool> {
    let sums = Sums::of(w, h, |i| f64::from(u8::from(is(i))));
    (0..w * h)
        .map(|i| {
            let ([x0, x1], [y0, y1]) = (around(i % w, w, 2), around(i / w, h, 2));
            sums.within(x0, y0, x1, y1) > 0.6 * ((x1 - x0) * (y1 - y0)) as f64
        })
        .collect()
}

/// The pixels up to `reach` from `at` on a side of `n`, from the first to beyond the last.
fn around(at: usize, n: usize, reach: usize) -> [usize; 2] {
    [at.saturating_sub(reach), (at + reach + 1).min(n)]
}

/// Around each pixel, up to `reach` away: how much the brighter-structured of two planes varies, and how alike the two run, from -1 to 1, whatever
/// light they're in.
fn alike(a: &[f64], b: &[f64], h: usize, w: usize, reach: usize) -> Vec<(f64, f64)> {
    let sums: Vec<Sums> = (0..5).into_par_iter().map(|k| Sums::of(w, h, |i| match k { 0 => a[i], 1 => b[i], 2 => a[i] * a[i], 3 => b[i] * b[i], _ => a[i] * b[i] })).collect();
    (0..h * w)
        .into_par_iter()
        .map(|i| {
            let ([x0, x1], [y0, y1]) = (around(i % w, w, reach), around(i / w, h, reach));
            let mean = |k: usize| sums[k].within(x0, y0, x1, y1) / ((x1 - x0) * (y1 - y0)) as f64;
            let (of_a, of_b) = (mean(2) - mean(0) * mean(0), mean(3) - mean(1) * mean(1));
            (of_a.max(of_b), (mean(4) - mean(0) * mean(1)) / (of_a.max(1e-3) * of_b.max(1e-3)).sqrt())
        })
        .collect()
}

/// The brightness (L*) of `[3, n]` sRGB.
fn brightness(rgb: &[f32]) -> Vec<f64> {
    let n = rgb.len() / 3;
    (0..n).into_par_iter().map(|i| f64::from(rgb_pixel_to_lab([rgb[i], rgb[n + i], rgb[2 * n + i]])[0])).collect()
}

/// Whether a model gave the picture `own` back as `made` (`[3, h, w]` sRGB, at full size) but for the even change `line`: no place has another colour, be
/// it as small as an earring or broad and faint, and quiet places have as much fine detail as before. Sharper, softer, more grain or less would show there.
fn handed_back(own: &[f32], made: &[f32], h: usize, w: usize, line: [[f32; 2]; 3]) -> Result<bool> {
    const PATCH: usize = 16;
    if h.min(w) < PATCH {
        return Ok(false);
    }
    // How far the mean colour of squares so wide may be off. The unchanged pictures of cr-771 reach 14, 6 and 4: such noise averages out.
    for (side, most) in [(4, OWN_COLOUR_DELTA_E), (h.max(w) / 32, 7.0), (h.max(w) / 16, 5.0)] {
        let side = side.clamp(1, h.min(w));
        let mean = |v: &[f32], y: usize, x: usize| {
            let sum = |c: usize| (0..side * side).map(|i| v[(c * h + y * side + i / side) * w + x * side + i % side]).sum::<f32>();
            rgb_pixel_to_lab([sum(0), sum(1), sum(2)].map(|sum| sum / (side * side) as f32))
        };
        let same = |y: usize, x: usize| apart(mean(made, y, x), with_even(line, mean(own, y, x), KEEP_EVEN_DELTA_E)) <= most;
        if !(0..h / side).into_par_iter().all(|y| (0..w / side).all(|x| same(y, x))) {
            return Ok(false);
        }
    }
    let detail = |v: &[f32]| -> Result<Vec<f32>> {
        let light: Vec<f32> = (0..h * w).map(|i| 0.299 * v[i] + 0.587 * v[h * w + i] + 0.114 * v[2 * h * w + i]).collect();
        let blurred = gaussian_blur_chw(&light, 1, h, w, 1.5)?;
        let of = |y: usize, x: usize| (0..PATCH * PATCH).map(|i| (y * PATCH + i / PATCH) * w + x * PATCH + i % PATCH).map(|i| (light[i] - blurred[i]).powi(2)).sum::<f32>();
        Ok((0..h / PATCH).flat_map(|y| (0..w / PATCH).map(move |x| (y, x))).map(|(y, x)| of(y, x).sqrt() / PATCH as f32).collect())
    };
    let (before, after) = (detail(own)?, detail(made)?);
    let mut quiet: Vec<usize> = (0..before.len()).collect();
    quiet.sort_unstable_by(|a, b| before[*a].total_cmp(&before[*b]));
    quiet.truncate((before.len() * 3 / 10).max(1));
    // Half a step of 8 bits is no detail.
    let middle = |v: &[f32]| { let mut v: Vec<f32> = quiet.iter().map(|&at| v[at]).collect(); let at = v.len() / 2; v.select_nth_unstable_by(at, f32::total_cmp).1.max(0.5 / 255.0) };
    Ok((0.6..1.4).contains(&(middle(&after) / middle(&before))))
}

/// How alike light and dark (L*) lie in two pictures around each pixel, from -1 to 1, whatever light each is in. Nothing where neither
/// has any structure, as on a wall or in a sky.
pub(crate) fn structures(a: &[f64], b: &[f64], h: usize, w: usize) -> Vec<Option<f64>> {
    /// The least that brightness has to vary to be a structure.
    const STRUCTURE: f64 = 9.0;
    alike(a, b, h, w, 6).into_iter().map(|(varies, alike)| (varies > STRUCTURE).then_some(alike)).collect()
}

/// `enlarged` (`[3, h, w]` sRGB) is an original enlarged from the size `own`. Scaled down to that again it stays the original; what's finer comes from
/// `painted`, as far as the two agree: a model that painted its own letters doesn't get them in.
fn with_finer_detail(enlarged: &[f32], painted: &[f32], [h, w]: [usize; 2], own: [usize; 2]) -> Result<Vec<f32>> {
    let down = |v: &[f32]| crate::resize::resize_area_chw_f32(v, v.len() / (h * w), h, w, own[0], own[1]);
    let up = |v: &[f32]| crate::resize::bilinear_interpolate_planes_f32(v, 1, own[0], own[1], h, w, false);
    let coarse = down(enlarged)?;
    let agrees: Vec<f32> = alike(&brightness(&coarse), &brightness(&down(painted)?), own[0], own[1], 2)
        .into_iter()
        .map(|(varies, alike)| if varies < 2.5 { 1.0 } else { ((alike - 0.6) / 0.3).clamp(0.0, 1.0) as f32 })
        .collect();
    let agrees = up(&agrees)?;
    let mut out = enlarged.to_vec();
    for ((out, painted), coarse) in out.chunks_exact_mut(h * w).zip(painted.chunks_exact(h * w)).zip(coarse.chunks_exact(own[0] * own[1])) {
        let mut finer = painted.to_vec();
        for _ in 0..3 {
            let missing: Vec<f32> = coarse.iter().zip(down(&finer)?).map(|(is, now)| is - now).collect();
            finer.par_iter_mut().zip(up(&missing)?).for_each(|(v, by)| *v = (*v + by).clamp(0.0, 1.0));
        }
        out.par_iter_mut().zip(finer).zip(&agrees).for_each(|((out, finer), agrees)| *out += (finer - *out) * agrees);
    }
    Ok(out)
}

/// What was done to all of a picture alike (Lab, `[3, n]`), over the pixels that `counts` names: each channel times and plus something. Only a slight
/// change is one, but the colours may go down to `colours` times what they were. What fits it worse counts less, and half at `half` ΔE: else a marker that
/// went from yellow to blue, the only yellow thing, would be explained by it. And how far the pixels moved, in ΔE, the median.
fn even_change(from: &[f32], to: &[f32], counts: impl Fn(usize) -> bool, colours: f64, half: f64) -> ([[f32; 2]; 3], f32) {
    let n = from.len() / 3;
    let counted: Vec<usize> = (0..n).filter(|&i| counts(i)).collect();
    let mut line = [[1.0_f32, 0.0]; 3];
    let off = |line: &[[f32; 2]; 3], i: usize| (0..3).map(|c| (to[c * n + i] - line[c][0] * from[c * n + i] - line[c][1]).powi(2)).sum::<f32>().sqrt();
    let mut moved: Vec<f32> = counted.iter().map(|&i| off(&line, i)).collect();
    let middle = moved.len() / 2;
    let Some(whole) = (!moved.is_empty()).then(|| *moved.select_nth_unstable_by(middle, f32::total_cmp).1) else { return (line, 0.0) };
    for _ in 0..8 {
        let weight: Vec<f64> = counted.iter().map(|&i| 1.0 / (1.0 + (f64::from(off(&line, i)) / half).powi(2))).collect();
        let all: f64 = weight.iter().sum();
        for (c, line) in line.iter_mut().enumerate() {
            let mean = |v: &dyn Fn(usize) -> f64| counted.iter().zip(&weight).map(|(&i, w)| w * v(c * n + i)).sum::<f64>() / all;
            let (x, y) = (mean(&|i| f64::from(from[i])), mean(&|i| f64::from(to[i])));
            let (xy, xx) = (mean(&|i| (f64::from(from[i]) - x) * (f64::from(to[i]) - y)), mean(&|i| (f64::from(from[i]) - x).powi(2)));
            // The 1.0 keeps a picture of a single brightness at "times one".
            let times = ((xy + 1.0) / (xx + 1.0)).clamp(if c == 0 { 0.8 } else { colours }, 1.25);
            *line = [times as f32, (y - times * x) as f32];
        }
    }
    (line, whole)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A wall that gets lighter from left to right with a dark bar across it, painted warmer than it is, and more so on the left (cr-629).
    #[test]
    fn the_original_returns_into_the_painted_picture_without_a_step() {
        let (w, h, x0, x1) = (640usize, 256usize, 160usize, 480usize);
        let truth = |x: usize, y: usize, c: usize| {
            let wall = 90.0 + x as f32 * 0.1 + (y * 7 % 5) as f32;
            if (100..130).contains(&y) { 40.0 + c as f32 * 5.0 } else { wall }
        };
        let warm = |v: f32, x: usize, c: usize| v * 1.1 + [9.0, 0.0, -9.0][c] + 6.0 * (1.0 - x as f32 / w as f32);
        let (mut canvas, mut painted, mut mask) = (Vec::new(), Vec::new(), Vec::new());
        for y in 0..h {
            for x in 0..w {
                let inside = (x0..x1).contains(&x);
                canvas.extend((0..3).map(|c| if inside { truth(x, y, c).round() as u8 } else { 0 }));
                painted.extend((0..3).map(|c| warm(truth(x, y, c), x, c).round() as u8).chain([255]));
                mask.push(if inside { 0 } else { 255u8 });
            }
        }
        let canvas = SourceImage::rgb8(w, h, canvas).unwrap();
        let off = |painted: &[u8], x: usize| {
            let sum: f32 = (0..h).flat_map(|y| (0..3).map(move |c| (y, c))).map(|(y, c)| f32::from(painted[(y * w + x) * 4 + c]) - truth(x, y, c)).sum();
            (sum / (3 * h) as f32).abs()
        };
        let mut coloured = painted.clone();
        paste_original_rgba8(&mut coloured, &canvas, &mask, false).unwrap();
        paste_original_rgba8(&mut painted, &canvas, &mask, true).unwrap();
        for y in 0..h {
            for x in x0 + 16..x1 - 16 {
                assert_eq!(painted[(y * w + x) * 4..][..3], canvas.pixels[(y * w + x) * 3..][..3], "{x},{y}");
            }
        }
        for x in [x0 - 1, x0, x1 - 1, x1] {
            assert!(off(&painted, x) < 0.8, "a step of {} at {x}", off(&painted, x));
        }
        assert!(off(&painted, 4) < 3.0 && off(&coloured, 4) < 3.0 && off(&coloured, w / 2) < 1.0);
    }

    fn synthetic_textured_picture(w: usize, h: usize) -> SourceImage {
        let mut pixels = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                // Rich multi-frequency geometric pattern (checker + rings + gradient) for sharp edges.
                let cx = (x as f64 - w as f64 * 0.5) / (w as f64);
                let cy = (y as f64 - h as f64 * 0.5) / (h as f64);
                let ring = (((cx * cx + cy * cy).sqrt() * 28.0).sin() * 0.5 + 0.5) * 140.0;
                let checker = if ((x / 8) + (y / 8)) % 2 == 0 { 65.0 } else { 15.0 };
                let r = (ring + checker).clamp(0.0, 255.0) as u8;
                let g = ((x * 220 / w.max(1)) as f64 * 0.6 + checker).clamp(0.0, 255.0) as u8;
                let b = ((y * 220 / h.max(1)) as f64 * 0.6 + 50.0).clamp(0.0, 255.0) as u8;
                pixels.extend_from_slice(&[r, g, b]);
            }
        }
        SourceImage::rgb8(w, h, pixels).unwrap()
    }

    fn source_to_decoded_chw(src: &SourceImage) -> Vec<f32> {
        let hw = src.width * src.height;
        let mut out = vec![0.0_f32; 3 * hw];
        for (i, px) in src.pixels.chunks_exact(src.channels).enumerate() {
            out[i] = (f32::from(px[0]) / 255.0) * 2.0 - 1.0;
            out[hw + i] = (f32::from(px[1]) / 255.0) * 2.0 - 1.0;
            out[2 * hw + i] = (f32::from(px[2]) / 255.0) * 2.0 - 1.0;
        }
        out
    }

    fn fast_test_cfg() -> KeepUnchangedConfig {
        KeepUnchangedConfig {
            measure_side: 64,
            ..KeepUnchangedConfig::default()
        }
    }

    #[test]
    fn identical_image_stays_100_percent_preserved() {
        let pic = synthetic_textured_picture(64, 64);
        let dec = source_to_decoded_chw(&pic);
        let (out, kept) = keep_unchanged_with_config(&pic, &dec, 3, 64, 64, &fast_test_cfg()).unwrap();
        assert!(kept.skipped.is_some(), "nothing changed, so there's nothing to put back: {kept:?}");
        assert_eq!(out, dec);
    }

    #[test]
    fn localized_edit_preserves_background_and_keeps_edited_patch() {
        let (w, h) = (96usize, 96usize);
        let pic = synthetic_textured_picture(w, h);
        let orig = source_to_decoded_chw(&pic);
        let mut edited = orig.clone();
        let hw = w * h;
        // Simulate slight global model resampling softening on background (+0.01) + strong bright-red edit in [32..64, 32..64].
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if (32..64).contains(&y) && (32..64).contains(&x) {
                    edited[idx] = 1.0; // R = 1.0
                    edited[hw + idx] = -1.0; // G = 0.0
                    edited[2 * hw + idx] = -1.0; // B = 0.0
                } else {
                    edited[idx] = (orig[idx] + 0.015).clamp(-1.0, 1.0);
                    edited[hw + idx] = (orig[hw + idx] - 0.015).clamp(-1.0, 1.0);
                }
            }
        }
        let cfg = KeepUnchangedConfig {
            measure_side: 96,
            ..KeepUnchangedConfig::default()
        };
        let (out, kept) = keep_unchanged_with_config(&pic, &edited, 3, h, w, &cfg).unwrap();
        assert!(kept.skipped.is_none(), "unexpected skip: {:?}", kept.skipped);
        assert!(
            kept.fraction > 0.55 && kept.fraction < 0.92,
            "expected partial keep fraction, got {}",
            kept.fraction
        );
        // Far background corner (4, 4) must be preserved back to the original picture's exact pixels!
        let bg_idx = 4 * w + 4;
        assert!(
            (out[bg_idx] - orig[bg_idx]).abs() < 1e-3,
            "background not restored: got {} vs orig {} (edited {})",
            out[bg_idx],
            orig[bg_idx],
            edited[bg_idx]
        );
        // Center of edited patch (48, 48) must keep the edited red pixels!
        let fg_idx = 48 * w + 48;
        assert!((out[fg_idx] - 1.0).abs() < 1e-3, "edited R lost: {}", out[fg_idx]);
        assert!((out[hw + fg_idx] - (-1.0)).abs() < 1e-3, "edited G lost: {}", out[hw + fg_idx]);
    }

    #[test]
    fn transparent_aspect_ratio_upscale_and_global_shift_bypass_cleanly() {
        // 1. Transparent source picture bypasses cleanly.
        let mut rgba = vec![200u8; 64 * 64 * 4];
        for px in rgba.as_chunks_mut::<4>().0.iter_mut().take(100) {
            px[3] = 0; // > 0.1% transparent
        }
        let pic_trans = SourceImage::rgba8(64, 64, rgba).unwrap();
        let dec = vec![0.0_f32; 3 * 64 * 64];
        let (out, kept) = keep_unchanged_with_config(&pic_trans, &dec, 3, 64, 64, &fast_test_cfg()).unwrap();
        assert_eq!(out, dec);
        assert_eq!(kept.skipped.as_deref(), Some("the picture has transparency"));

        // 2. Transparent decoded RGBA canvas bypasses cleanly.
        let pic = synthetic_textured_picture(64, 64);
        let mut dec_rgba = vec![0.0_f32; 4 * 64 * 64];
        for v in dec_rgba[3 * 64 * 64..].iter_mut().take(100) {
            *v = -1.0; // opacity 0.0
        }
        let (_out, kept) =
            keep_unchanged_with_config(&pic, &dec_rgba, 4, 64, 64, &fast_test_cfg()).unwrap();
        assert_eq!(kept.skipped.as_deref(), Some("the edit made the picture transparent"));

        // 3. Aspect-ratio mismatch (> 4%) bypasses cleanly.
        let dec_wide = vec![0.0_f32; 3 * 64 * 96];
        let (_out, kept) =
            keep_unchanged_with_config(&pic, &dec_wide, 3, 64, 96, &fast_test_cfg()).unwrap();
        assert_eq!(kept.skipped.as_deref(), Some("the framing changed"));

        // 5. Global color shift (heavy tint / relight > 8 ΔE) bypasses cleanly.
        let orig = source_to_decoded_chw(&pic);
        let mut shifted = orig.clone();
        let hw = 64 * 64;
        for i in 0..hw {
            shifted[i] = (orig[i] + 0.65).clamp(-1.0, 1.0);
            shifted[hw + i] = (orig[hw + i] - 0.55).clamp(-1.0, 1.0);
            shifted[2 * hw + i] = (orig[2 * hw + i] - 0.55).clamp(-1.0, 1.0);
        }
        let (out_shift, kept_shift) =
            keep_unchanged_with_config(&pic, &shifted, 3, 64, 64, &fast_test_cfg()).unwrap();
        assert_eq!(out_shift, shifted);
        assert!(
            kept_shift.skipped.is_some(),
            "expected global color shift bypass, got {:?}",
            kept_shift
        );

        // 6. Malformed SourceImage (struct literal with bad channels/bytes/zero dims) fails loudly.
        let bad_pic = SourceImage {
            width: 64,
            height: 64,
            channels: 3,
            pixels: vec![0u8; 10],
        };
        assert!(keep_unchanged_with_config(&bad_pic, &orig, 3, 64, 64, &fast_test_cfg()).is_err());
        let zero_pic = SourceImage {
            width: 0,
            height: 64,
            channels: 3,
            pixels: Vec::new(),
        };
        assert!(keep_unchanged_with_config(&zero_pic, &orig, 3, 64, 64, &fast_test_cfg()).is_err());
    }

    /// A scene without repeats, as RGB8, seen through a window of `w` by `h` that begins at `x0`, `y0` and is `zoom` times as near.
    fn seen(w: usize, h: usize, x0: f64, y0: f64, zoom: f64) -> Vec<u8> {
        let hash = |x: f64, y: f64, c: i64| (((x as i64).wrapping_mul(73_856_093) ^ (y as i64).wrapping_mul(19_349_663) ^ c.wrapping_mul(83_492_791)).rem_euclid(9973) % 200) as f64;
        let mut rgb = Vec::with_capacity(w * h * 3);
        for (y, x) in (0..h).flat_map(|y| (0..w).map(move |x| (y, x))) {
            let (x, y) = (x0 + x as f64 / zoom, y0 + y as f64 / zoom);
            for c in 0..3 {
                // Hills between random heights, `side` pixels apart: no two neighbours are alike.
                let of = |side: f64| {
                    let (i, j, c) = ((x / side).floor(), (y / side).floor(), c + side as i64);
                    let (u, v) = (x / side - i, y / side - j);
                    (hash(i, j, c) * (1.0 - u) + hash(i + 1.0, j, c) * u) * (1.0 - v) + (hash(i, j + 1.0, c) * (1.0 - u) + hash(i + 1.0, j + 1.0, c) * u) * v
                };
                rgb.push((0.5 * of(47.0) + 0.3 * of(19.0) + 0.2 * of(7.0) + 25.0) as u8);
            }
        }
        rgb
    }

    fn measured_small() -> KeepUnchangedConfig { KeepUnchangedConfig { measure_side: 128, ..KeepUnchangedConfig::snapback() } }

    /// cr-667: a result that shows another part of the scene, or shows it nearer, is no edit in place. It's left as it was made, whatever it shares.
    #[test]
    fn a_result_framed_anew_is_left_as_it_was_made() {
        for (what, (w, h), x, y, zoom) in [
            ("13 % to the side and 16 % down", (512usize, 384usize), 34.0, 38.0, 1.0),
            ("a quarter to the side", (512, 384), 228.0, 100.0, 1.0),
            ("2.7 % to the side", (512, 384), 114.0, 100.0, 1.0),
            ("nearer", (512, 384), 111.5, 108.6, 1.03),
            ("7 % down, of a wide picture", (1024, 256), 100.0, 118.0, 1.0),
        ] {
            let original = SourceImage::rgb8(w, h, seen(w, h, 100.0, 100.0, 1.0)).unwrap();
            let result = seen(w, h, x, y, zoom);
            let (out, kept) = preserve_unchanged_rgb8(&original, &result, w, h, &measured_small()).unwrap();
            assert_eq!((kept.skipped.as_deref(), kept.fraction), (Some("the framing changed"), 0.0), "{what}: {kept:?}");
            assert!(out == result, "{what}");
        }
    }

    /// One that lies a few pixels off is put back into its place. What that uncovers at an edge is never filled by the last row or column again and
    /// again, though the edit reaches that edge; and what wasn't edited is the original's.
    #[test]
    fn a_drift_is_taken_back_without_repeating_an_edge() {
        let (w, h) = (512usize, 384usize);
        let original = SourceImage::rgb8(w, h, seen(w, h, 100.0, 100.0, 1.0)).unwrap();
        for (dx, dy) in [(6.0, 0.0), (-6.0, 0.0), (0.0, 5.0), (0.0, -5.0), (-5.0, 4.0)] {
            // Everything within 60 px of an edge is edited.
            let mut result = seen(w, h, 100.0 + dx, 100.0 + dy, 1.0);
            let edited = |x: usize, y: usize| x < 60 || y < 60 || x >= w - 60 || y >= h - 60;
            for i in (0..w * h).filter(|i| edited(i % w, i / w)) { result[i * 3] = 255 - result[i * 3]; result[i * 3 + 2] = 255 - result[i * 3 + 2]; }
            let (out, kept) = preserve_unchanged_rgb8(&original, &result, w, h, &measured_small()).unwrap();
            assert!(kept.skipped.is_none() && (kept.shift.0 + dx).abs() < 1.0 && (kept.shift.1 + dy).abs() < 1.0, "{dx},{dy}: {kept:?}");
            let off = |a: usize, b: usize| (0..3).map(|c| out[a * 3 + c].abs_diff(out[b * 3 + c]) as f64).sum::<f64>();
            let (row, column) = (|y: usize, to: usize| (0..w).map(|x| off(y * w + x, to * w + x)).sum::<f64>() / w as f64, |x: usize, to: usize| (0..h).map(|y| off(y * w + x, y * w + to)).sum::<f64>() / h as f64);
            for i in 0..12 {
                let four = [row(i, i + 1), row(h - 2 - i, h - 1 - i), column(i, i + 1), column(w - 2 - i, w - 1 - i)];
                assert!(four.iter().all(|off| *off > 0.5), "{dx},{dy}: a row or column repeats, {i} from the edge: {four:?}");
            }
            // And from where the gap ends the edit is in its right place, as well as the search finds it.
            let right = seen(w, h, 100.0, 100.0, 1.0);
            let beside = |x: usize, y: usize, kx: isize, ky: isize| {
                let i = (y.wrapping_add_signed(ky) * w + x.wrapping_add_signed(kx)) * 3;
                out[(y * w + x) * 3].abs_diff(255 - right[i]) as u64 + out[(y * w + x) * 3 + 1].abs_diff(right[i + 1]) as u64
            };
            let across = |xs: std::ops::Range<usize>| (-8..=8).min_by_key(|&k| xs.clone().flat_map(|x| (20..h - 20).map(move |y| (x, y))).map(|(x, y)| beside(x, y, k, 0)).sum::<u64>()).unwrap();
            let down = |ys: std::ops::Range<usize>| (-8..=8).min_by_key(|&k| ys.clone().flat_map(|y| (20..w - 20).map(move |x| (x, y))).map(|(x, y)| beside(x, y, 0, k)).sum::<u64>()).unwrap();
            let moved = [across(8..18), across(w - 18..w - 8), down(8..18), down(h - 18..h - 8)];
            assert!(moved.iter().all(|k| k.abs() <= 2), "{dx},{dy}: the edit lies beside its place at left, right, top, bottom: {moved:?}");
            for (x, y) in [(256usize, 192usize), (150, 120), (380, 270)] { assert_eq!(out[(y * w + x) * 3..][..3], original.pixels[(y * w + x) * 3..][..3], "{dx},{dy} at {x},{y}"); }
        }
    }

    /// Red, green and blue each times and plus something, as a wish for the whole picture or a model's drift does it.
    fn tinted(rgb: &[u8], times: [f32; 3], plus: [f32; 3]) -> Vec<u8> {
        rgb.iter().enumerate().map(|(i, v)| (f32::from(*v) * times[i % 3] + plus[i % 3]).round().clamp(0.0, 255.0) as u8).collect()
    }

    const EVENLY: [(&str, [f32; 3], [f32; 3]); 4] = [
        ("a touch warmer", [1.02, 1.0, 0.97], [2.0, 0.0, -2.0]),
        ("slightly brighter", [1.04, 1.04, 1.04], [5.0, 5.0, 5.0]),
        ("a little darker", [0.94, 0.94, 0.94], [0.0; 3]),
        ("more contrast", [1.08, 1.08, 1.08], [-10.0; 3]),
    ];

    /// cr-667: nothing in particular has changed, so what changed evenly was the wish. However small, it isn't taken back.
    #[test]
    fn a_wish_for_the_whole_picture_comes_through() {
        let (w, h) = (512usize, 384usize);
        let original = SourceImage::rgb8(w, h, seen(w, h, 100.0, 100.0, 1.0)).unwrap();
        for (what, times, plus) in EVENLY {
            let result = tinted(&original.pixels, times, plus);
            let (out, kept) = snapback_localized_edit_rgb8(&original, &result, w, h).unwrap();
            assert!(kept.skipped.is_some() && kept.fraction == 0.0, "{what}: {kept:?}");
            assert!(out == result, "{what}");
        }
    }

    /// The very same changes beside something that was painted are the model's drift: away from it everything is the original's.
    #[test]
    fn an_even_change_beside_an_edit_is_taken_back() {
        let (w, h) = (512usize, 384usize);
        let original = SourceImage::rgb8(w, h, seen(w, h, 100.0, 100.0, 1.0)).unwrap();
        for (what, times, plus) in EVENLY {
            let mut result = tinted(&original.pixels, times, plus);
            for i in (0..w * h).filter(|i| (i % w).abs_diff(256).pow(2) + (i / w).abs_diff(192).pow(2) < 14 * 14) { result[i * 3..][..3].copy_from_slice(&[30, 220, 60]); }
            let (out, kept) = snapback_localized_edit_rgb8(&original, &result, w, h).unwrap();
            assert!(kept.skipped.is_none() && kept.fraction > 0.9, "{what}: {kept:?}");
            for (x, y) in [(10usize, 10usize), (500, 370), (256, 120), (150, 192)] { assert_eq!(out[(y * w + x) * 3..][..3], original.pixels[(y * w + x) * 3..][..3], "{what} at {x},{y}"); }
            let green = &out[(192 * w + 256) * 3..][..3];
            assert!(green[1] > 180 && green[0] < 70, "{what}: {green:?}");
        }
    }

    /// The only yellow thing becomes blue. It's no even change "yellow to blue", and it doesn't stay yellow within a blue rim.
    #[test]
    fn a_thing_with_a_colour_of_its_own_is_recoloured_whole() {
        let (w, h) = (512usize, 384usize);
        let paint = |to: [f32; 3]| {
            let mut rgb: Vec<u8> = seen(w, h, 100.0, 100.0, 1.0).as_chunks::<3>().0.iter().flat_map(|p| [(f32::from(p[1]) * 0.98) as u8, p[1], (f32::from(p[1]) * 0.9) as u8]).collect();
            for i in (0..w * h).filter(|i| (180..330).contains(&(i % w)) && (90..300).contains(&(i / w))) {
                let light = 0.8 + 0.2 * f32::from(rgb[i * 3 + 1]) / 255.0;
                for c in 0..3 { rgb[i * 3 + c] = (to[c] * light) as u8; }
            }
            rgb
        };
        let (original, result) = (SourceImage::rgb8(w, h, paint([235.0, 230.0, 60.0])).unwrap(), paint([20.0, 80.0, 210.0]));
        let (out, kept) = snapback_localized_edit_rgb8(&original, &result, w, h).unwrap();
        assert!(kept.skipped.is_none() && kept.fraction > 0.5, "{kept:?}");
        for (y, x) in (92..298).flat_map(|y| (182..328).map(move |x| (y, x))) {
            let p = &out[(y * w + x) * 3..][..3];
            assert!(p[2] > 120 && p[0] < 90, "at {x},{y}: {p:?}");
        }
        assert_eq!(out[..3], original.pixels[..3]);
    }

    /// The mean distance of two pictures (RGB8) over the pixels that `counts` names.
    fn apart(a: &[u8], b: &[u8], w: usize, counts: impl Fn(usize, usize) -> bool) -> f64 {
        let (sum, n) = a.iter().zip(b).enumerate().filter(|(i, _)| counts(i / 3 % w, i / 3 / w)).fold((0_u64, 0_u64), |(sum, n), (_, (a, b))| (sum + u64::from(a.abs_diff(*b)), n + 1));
        sum as f64 / n as f64
    }

    /// An original half as wide and high as the result: scaled down, what wasn't edited is the original again, without the model's drift. And it's
    /// nearer to the real scene than the original enlarged.
    #[test]
    fn a_small_original_comes_back_with_the_models_finer_detail() {
        let (w, h) = (1024usize, 768usize);
        let (small, real) = (seen(w / 2, h / 2, 100.25, 100.25, 1.0), seen(w, h, 100.0, 100.0, 2.0));
        let mut result = tinted(&real, [1.03, 1.0, 0.96], [4.0, 1.0, -3.0]);
        let edited = |x: usize, y: usize| x.abs_diff(512).pow(2) + y.abs_diff(384).pow(2) < 60 * 60;
        for i in (0..w * h).filter(|i| edited(i % w, i / w)) { result[i * 3..][..3].copy_from_slice(&[30, 220, 60]); }
        let (out, kept) = snapback_localized_edit_rgb8(&SourceImage::rgb8(w / 2, h / 2, small.clone()).unwrap(), &result, w, h).unwrap();
        assert!(kept.skipped.is_none() && kept.fraction > 0.85, "{kept:?}");
        let halved = |v: &[u8]| (0..w * h / 4 * 3).map(|i| { let (x, y, c) = (i / 3 % (w / 2) * 2, i / 3 / (w / 2) * 2, i % 3); ([0, 1].map(|dy| [0, 1].map(|dx| u32::from(v[((y + dy) * w + x + dx) * 3 + c])).iter().sum::<u32>()).iter().sum::<u32>() / 4) as u8 }).collect::<Vec<u8>>();
        let away = |x: usize, y: usize| x.abs_diff(512).max(y.abs_diff(384)) > 130;
        let (now, model) = (apart(&halved(&out), &small, w / 2, |x, y| away(2 * x, 2 * y)), apart(&halved(&result), &small, w / 2, |x, y| away(2 * x, 2 * y)));
        assert!(now < 1.2 && model > 3.0, "scaled down {now:.2} off the original, the model's own {model:.2}");
        let enlarged = crate::resize::resize_lanczos3_rgb8(&small, w / 2, h / 2, w, h, crate::resize::RoundingMode::HalfAwayFromZero).unwrap();
        let (out, enlarged) = (apart(&out, &real, w, away), apart(&enlarged, &real, w, away));
        assert!(out < enlarged, "{out:.2} off the real scene, the original enlarged {enlarged:.2}");
    }

    /// Where the model painted letters of its own over the original's, none of them comes in.
    #[test]
    fn finer_detail_that_disagrees_with_the_original_stays_out() {
        let (w, h) = (512usize, 384usize);
        let chw = |rgb: &[u8]| (0..3).flat_map(|c| rgb.iter().skip(c).step_by(3).map(|v| f32::from(*v) / 255.0).collect::<Vec<f32>>()).collect::<Vec<f32>>();
        let rgb = |chw: &[f32]| (0..w * h * 3).map(|i| (chw[i % 3 * w * h + i / 3] * 255.0).round() as u8).collect::<Vec<u8>>();
        let own = seen(w / 2, h / 2, 100.25, 100.25, 1.0);
        let enlarged = crate::resize::resize_lanczos3_rgb8(&own, w / 2, h / 2, w, h, crate::resize::RoundingMode::HalfAwayFromZero).unwrap();
        let mut painted = seen(w, h, 100.0, 100.0, 2.0);
        let garbled = |x: usize, y: usize| (100..200).contains(&x) && (100..180).contains(&y);
        for i in (0..w * h).filter(|i| garbled(i % w, i / w) && (i % w / 4 + i / w / 4) % 2 == 0) { for c in 0..3 { painted[i * 3 + c] = painted[i * 3 + c].saturating_sub(90); } }
        let out = rgb(&with_finer_detail(&chw(&enlarged), &chw(&painted), [h, w], [h / 2, w / 2]).unwrap());
        let inside = |x: usize, y: usize| (112..188).contains(&x) && (112..168).contains(&y);
        let (now, model) = (apart(&out, &enlarged, w, inside), apart(&painted, &enlarged, w, inside));
        assert!(now < 4.0 && model > 20.0, "{now:.2} off the original, the model's {model:.2}");
    }

    /// Winter comes: the trees are new, and the water below only looks as if nothing had happened to it. Its light has changed too, here more, there
    /// less, so the old water doesn't go under the new trees.
    #[test]
    fn a_rest_that_doesnt_fit_the_original_isnt_put_back() {
        let (w, h) = (512usize, 384usize);
        let original = SourceImage::rgb8(w, h, seen(w, h, 100.0, 100.0, 1.0)).unwrap();
        let other = seen(w, h, 5000.0, 7000.0, 1.0);
        let result: Vec<u8> = original.pixels.iter().enumerate().map(|(i, v)| {
            let (x, y) = (i / 3 % w, i / 3 / w);
            let cold = if i % 3 == 2 { 9.0 * (x as f32 / 40.0).sin() } else { 0.0 };
            if y < h / 2 { other[i] } else { (f32::from(*v) + cold).clamp(0.0, 255.0) as u8 }
        }).collect();
        let (out, kept) = snapback_localized_edit_rgb8(&original, &result, w, h).unwrap();
        assert_eq!(kept.skipped.as_deref(), Some("the edit changed most of the picture"), "{kept:?}");
        assert!(out == result);
    }

    /// The model lightened the wall a little, not the scene above it, and set a dark disc before it. The wall is the original's again right up to the disc, without a light rim;
    /// the disc, and a new white field, keep the very colours the model gave them.
    #[test]
    fn a_new_thing_keeps_its_colour_and_has_no_rim() {
        let (w, h) = (512usize, 384usize);
        // A wall with slight stains, and a scene above it.
        let mut original = seen(w, h, 100.0, 100.0, 1.0);
        let wall = 240;
        for i in (0..w * h).filter(|i| i / w >= wall) { for c in 0..3 { original[i * 3 + c] = [150, 146, 132][c] + original[i * 3 + c] / 24; } }
        let mut result = tinted(&original, [1.0; 3], [9.0; 3]);
        result[..wall * w * 3].copy_from_slice(&original[..wall * w * 3]);
        let from_disc = |x: usize, y: usize| ((x as f64 - 160.0).powi(2) + (y as f64 - 312.0).powi(2)).sqrt();
        for (y, x) in (0..h).flat_map(|y| (0..w).map(move |x| (y, x))) {
            let i = (y * w + x) * 3;
            if from_disc(x, y) < 40.0 { result[i..i + 3].copy_from_slice(&[40, 30, 90]); }
            if (330..470).contains(&x) && (270..360).contains(&y) { result[i..i + 3].copy_from_slice(&[255; 3]); }
        }
        let source = SourceImage::rgb8(w, h, original.clone()).unwrap();
        let (out, kept) = snapback_localized_edit_rgb8(&source, &result, w, h).unwrap();
        assert!(kept.skipped.is_none(), "{kept:?}");
        let rim = apart(&out, &original, w, |x, y| (42.0..49.0).contains(&from_disc(x, y)));
        assert!(rim < 1.0, "around the disc the wall is {rim:.2} off the original's, the model's is 9");
        for (x, y) in [(160usize, 312usize), (130, 312), (400, 310), (340, 280), (465, 355)] {
            let (is, new) = (&out[(y * w + x) * 3..][..3], &result[(y * w + x) * 3..][..3]);
            assert!(is.iter().zip(new).all(|(a, b)| a.abs_diff(*b) <= 1), "at {x},{y}: {is:?}, painted {new:?}");
        }
    }

    /// A large dark thing before a wall becomes a small one, and the model darkened everything a little. The wall that was behind it has the light of the
    /// wall around it: the old thing's outline doesn't show.
    #[test]
    fn where_a_thing_was_taken_away_its_outline_doesnt_stay() {
        let (w, h) = (512usize, 384usize);
        let mut wall = seen(w, h, 100.0, 100.0, 1.0);
        for i in (0..w * h).filter(|i| i / w >= 140) { for c in 0..3 { wall[i * 3 + c] = [178, 176, 170][c] + wall[i * 3 + c] / 24; } }
        let off_middle = |x: usize, y: usize| ((x as f64 - 256.0).powi(2) + (y as f64 - 262.0).powi(2)).sqrt();
        let with = |mut rgb: Vec<u8>, r: f64, colour: [u8; 3]| { for i in (0..w * h).filter(|i| off_middle(i % w, i / w) < r) { rgb[i * 3..][..3].copy_from_slice(&colour); } rgb };
        let original = SourceImage::rgb8(w, h, with(wall.clone(), 90.0, [38, 34, 30])).unwrap();
        let mut result = with(tinted(&wall, [1.0; 3], [-9.0; 3]), 25.0, [190, 60, 20]);
        // Hairs stand out from it, and between them there's wall.
        let turn = |i: usize| ((i / w) as f64 - 262.0).atan2((i % w) as f64 - 256.0) / std::f64::consts::TAU * 29.0;
        let hair = |i: usize| (25.0..31.0).contains(&off_middle(i % w, i / w)) && turn(i).rem_euclid(1.0) < 0.5;
        for i in (0..w * h).filter(|&i| hair(i)) { result[i * 3..][..3].copy_from_slice(&[190, 60, 20]); }
        let (out, kept) = snapback_localized_edit_rgb8(&original, &result, w, h).unwrap();
        assert!(kept.skipped.is_none(), "{kept:?}");
        let light = |v: &[u8], from: f64, to: f64| { let of: Vec<f64> = (0..w * h).filter(|i| (from..to).contains(&off_middle(i % w, i / w))).map(|i| f64::from(v[i * 3 + 1])).collect(); of.iter().sum::<f64>() / of.len() as f64 };
        let between: Vec<f64> = (0..w * h).filter(|&i| (26.0..31.0).contains(&off_middle(i % w, i / w)) && !hair(i)).map(|i| f64::from(wall[i * 3 + 1]) - f64::from(out[i * 3 + 1])).collect();
        assert!(between.iter().sum::<f64>() / (between.len() as f64) < 4.0, "between the hairs the wall is as dark as the model made it");
        for r in [34.0, 50.0, 70.0, 80.0, 88.0, 100.0] {
            let (is, was) = (light(&out, r, r + 6.0), light(&wall, r, r + 6.0));
            assert!((is - was).abs() < 1.5, "{r} from the middle the wall is at {is:.1}, it was at {was:.1}, the model's is 9 darker");
        }
    }

    /// Where a large dark thing stood there's now a small one with a soft shadow, and the model darkened everything a little. What's taken back of that
    /// goes into the shadow without an edge.
    #[test]
    fn a_new_things_soft_shadow_gets_no_edge() {
        let (w, h) = (512usize, 384usize);
        let mut wall = seen(w, h, 100.0, 100.0, 1.0);
        for i in (0..w * h).filter(|i| i / w >= 110) { wall[i * 3..][..3].copy_from_slice(&[178, 176, 170]); }
        let off_middle = |i: usize| ((i % w) as f64 - 256.0).hypot((i / w) as f64 - 250.0);
        let mut original = wall.clone();
        for i in (0..w * h).filter(|&i| off_middle(i) < 110.0) { original[i * 3..][..3].copy_from_slice(&[38, 34, 30]); }
        let mut result = tinted(&wall, [1.0; 3], [-9.0; 3]);
        for i in (0..w * h).filter(|&i| off_middle(i) < 100.0) {
            let shadow = 70.0 * (1.0 - off_middle(i) / 100.0).powi(2) * 1.8;
            for c in 0..3 { result[i * 3 + c] = if off_middle(i) < 20.0 { [190, 60, 20][c] } else { (f64::from(result[i * 3 + c]) - shadow).round() as u8 }; }
        }
        let (out, kept) = snapback_localized_edit_rgb8(&SourceImage::rgb8(w, h, original).unwrap(), &result, w, h).unwrap();
        assert!(kept.skipped.is_none(), "{kept:?}");
        let taken_back = |r: f64| { let of: Vec<f64> = (0..w * h).filter(|&i| (r..r + 2.0).contains(&off_middle(i))).map(|i| f64::from(out[i * 3 + 1]) - f64::from(result[i * 3 + 1])).collect(); of.iter().sum::<f64>() / of.len() as f64 };
        let steps: Vec<f64> = (15..52).map(|r| taken_back(2.0 * f64::from(r))).collect();
        assert!(steps[36] > 7.0, "{steps:.1?}");
        // The shadow itself changes by 2.5 there.
        assert!(steps.windows(2).all(|s| (s[0] - s[1]).abs() < 2.5), "an edge in the shadow: {steps:.1?}");
    }

    /// A wall turns redder from left to right, so softly that there's no edge. The ground doesn't go on into the red, however red the place is that it
    /// goes on from, and it ends gradually.
    #[test]
    fn the_ground_ends_where_its_colour_does() {
        let (w, h) = (300usize, 8usize);
        let ground = goes_on(|i| [60.0, (i % w) as f32 * 0.15, 0.0], |_| [60.0, 0.0, 0.0], |i| i % w < 40, |_| true, h, w);
        let (last, red) = (ground[..w].iter().rposition(|g| g.0 > 0.0).unwrap(), (KEEP_CHANGED_DELTA_E / 0.15) as usize);
        assert!((red - 3..=red + 1).contains(&last), "the ground reaches {last}, its colour ends at {red}");
        assert!(ground[..w].windows(2).all(|g| (0.0..0.1).contains(&(g[0].0 - g[1].0))), "{:?}", &ground[..90]);
    }

    /// A cloth gets broad blue stripes, and between them it becomes only a little bluer. That's one edit with an edge around it: beside a stripe the
    /// change doesn't fade as a new light would.
    #[test]
    fn an_edit_with_paler_parts_is_no_new_light() {
        let (w, h) = (512usize, 384usize);
        let scene = seen(w, h, 100.0, 100.0, 1.0);
        let cloth = |i: usize| (150..360).contains(&(i % w)) && (100..290).contains(&(i / w));
        let striped = |stripe: [u8; 3], between: [u8; 3]| (0..w * h).flat_map(|i| if !cloth(i) { [scene[i * 3], scene[i * 3 + 1], scene[i * 3 + 2]] } else if (i % w - 150) % 42 < 14 { stripe } else { between }).collect::<Vec<u8>>();
        let (original, result) = (SourceImage::rgb8(w, h, striped([150; 3], [150; 3])).unwrap(), striped([40, 60, 190], [140, 146, 172]));
        let (out, kept) = snapback_localized_edit_rgb8(&original, &result, w, h).unwrap();
        assert!(kept.skipped.is_none(), "{kept:?}");
        assert_eq!(out[..3], original.pixels[..3]);
    }

    /// A picture handed back as it was is told from a slight wish, an earring, and one that's sharper, softer or has more grain (cr-771).
    #[test]
    fn a_picture_handed_back_as_it_was_says_so() {
        let (w, h) = (512usize, 384usize);
        // Fine paper over the scene, so that there's detail to lose, and other paper for a repainted one.
        let paper = |v: u8, i: usize, seed: usize, by: f32| (f32::from(v).clamp(20.0, 235.0) + by * (((i / 3 * 7919 + seed) % 101) as f32 / 50.0 - 1.0)).round() as u8;
        let plain = seen(w, h, 100.0, 100.0, 1.0);
        let on_paper = |seed: usize, by: f32| plain.iter().enumerate().map(|(i, v)| paper(*v, i, seed, by)).collect::<Vec<u8>>();
        let scene = on_paper(0, 6.0);
        let original = SourceImage::rgb8(w, h, scene.clone()).unwrap();
        let brighter = |by: u8| scene.iter().map(|v| v + by).collect::<Vec<u8>>();
        let mut earring = scene.clone();
        for i in (0..w * h).filter(|i| (250..255).contains(&(i % w)) && (200..205).contains(&(i / w))) { earring[i * 3..i * 3 + 3].copy_from_slice(&[250, 20, 20]); }
        // A fifth of the picture's width, off by 12: no single spot counts by itself.
        let mut bluer = scene.clone();
        for i in (0..w * h).filter(|i| (200..302).contains(&(i % w)) && (150..252).contains(&(i / w))) { bluer[i * 3 + 2] = bluer[i * 3 + 2].saturating_add(24); }
        let cases = [("a bluer patch", bluer, false), ("the same", scene.clone(), true), ("repainted", on_paper(37, 6.0), true), ("a trace brighter", brighter(2), true), ("slightly brighter", brighter(10), false), ("an earring", earring, false), ("softer", on_paper(0, 1.0), false), ("more grain", on_paper(37, 12.0), false)];
        for (what, result, idle) in cases {
            let (out, kept) = snapback_localized_edit_rgb8(&original, &result, w, h).unwrap();
            assert_eq!(kept.skipped.as_deref() == Some(NEXT_TO_NOTHING), idle, "{what}: {kept:?}");
            assert!(out == result || kept.skipped.is_none());
        }
    }

    /// Black and white, and a low sun in a corner: wishes for the whole picture, though something in particular looks changed after them. No part of the
    /// original comes back into them.
    #[test]
    fn a_wish_for_the_whole_picture_isnt_undone_in_patches() {
        let (w, h) = (512usize, 384usize);
        let greyish = |[r, g, b]: [u8; 3]| { let light = (f32::from(r) + f32::from(g) + f32::from(b)) / 3.0; [r, g, b].map(|v| (light + (f32::from(v) - light) * 0.1).round() as u8) };
        let mut scene: Vec<u8> = seen(w, h, 100.0, 100.0, 1.0).as_chunks::<3>().0.iter().flat_map(|px| greyish(*px)).collect();
        for i in (0..w * h).filter(|i| (330..470).contains(&(i % w)) && (200..340).contains(&(i / w))) { for c in 0..3 { scene[i * 3 + c] = [190, 30, 30][c] + scene[i * 3 + c] / 8; } }
        let original = SourceImage::rgb8(w, h, scene.clone()).unwrap();
        let grey: Vec<u8> = scene.as_chunks::<3>().0.iter().flat_map(|[r, g, b]| [(0.299 * f32::from(*r) + 0.587 * f32::from(*g) + 0.114 * f32::from(*b)).round() as u8; 3]).collect();
        let sun: Vec<u8> = scene.iter().enumerate().map(|(i, v)| {
            let far = ((i / 3 % w) as f32).hypot((i / 3 / w) as f32);
            (f32::from(*v) + [120.0, 95.0, 50.0][i % 3] * (-(far / 170.0).powi(2)).exp()).clamp(0.0, 255.0) as u8
        }).collect();
        for (result, why) in [(grey, "nothing changed but the whole picture evenly"), (sun, "a new light over the whole picture")] {
            let (out, kept) = snapback_localized_edit_rgb8(&original, &result, w, h).unwrap();
            assert_eq!(kept.skipped.as_deref(), Some(why), "{kept:?}");
            assert!(out == result);
        }
    }

    /// Something dark before a light wall gets a new white background, and the model darkened the thing a little. That's an edit of the wall, not a wish
    /// for more contrast: the thing is the original's again, and the white stays all but white.
    #[test]
    fn a_new_background_is_an_edit() {
        let (w, h) = (512usize, 384usize);
        let scene = seen(w, h, 100.0, 100.0, 1.0);
        let thing = |i: usize| (80..432).contains(&(i % w)) && i / w >= 30;
        let paint = |wall: u8, by: i16| (0..w * h * 3).map(|i| if thing(i / 3) { (i16::from(scene[i] / 3) + by).clamp(0, 255) as u8 } else { wall }).collect::<Vec<u8>>();
        let (original, result) = (SourceImage::rgb8(w, h, paint(165, 0)).unwrap(), paint(255, -8));
        let (out, kept) = snapback_localized_edit_rgb8(&original, &result, w, h).unwrap();
        assert!(kept.skipped.is_none(), "{kept:?}");
        let inner = |x: usize, y: usize| (110..400).contains(&x) && y >= 60;
        assert_eq!(apart(&out, &original.pixels, w, inner), 0.0);
        assert!(apart(&out, &result, w, |x, y| x < 70 || y < 20) < 6.0, "the white background isn't white any more");
    }

    /// A lamp is lit before a sky that the model darkened. Its glow gets darker with each step away from it: no ring where the sky begins to be the
    /// original's.
    #[test]
    fn a_glow_fades_into_the_original_without_a_ring() {
        let (h, w) = (200usize, 200usize);
        for wide in [40.0_f32, 60.0, 90.0] {
            let glow = |i: usize| 40.0 * (1.0 - ((i % w) as f32 - 100.0).hypot((i / w) as f32 - 100.0) / wide).max(0.0).powi(2);
            let plane = |light: &dyn Fn(usize) -> f32| -> Vec<f32> { (0..3 * h * w).map(|i| match i / (h * w) { 0 => light(i), 1 => 0.0, _ => 4.0 }).collect() };
            let (sky, moved) = (plane(&|_| 55.0), plane(&|i| 55.0 - KEEP_EVEN_DELTA_E + glow(i)));
            let off: Vec<f32> = (0..h * w).map(glow).collect();
            let even = [[1.0, -KEEP_EVEN_DELTA_E], [1.0, 0.0], [1.0, 0.0]];
            let shade = Shade::of(&sky, &moved, even, &off, |i| glow(i) < KEEP_STILL_DELTA_E, |_| 0.0, |_| true, 0.03 * 512.0, h, w).unwrap();
            let light = |x: usize| {
                let i = 100 * w + x;
                let lab = |v: &[f32]| lab_pixel_to_rgb([v[i], v[h * w + i], v[2 * h * w + i]]);
                rgb_pixel_to_lab(shade.without(lab(&moved), lab(&sky), std::array::from_fn(|c| shade.near[c * h * w + i]), || std::array::from_fn(|c| shade.beside[c * h * w + i])))[0]
            };
            assert!((light(199) - 55.0).abs() < 0.1 && light(100) > 87.0, "{} without a glow, {} in the middle of it", light(199), light(100));
            for x in 100..199 { assert!(light(x) > 54.0 && light(x + 1) < light(x) + 0.1, "{wide} wide: {} from the lamp it's {}, one farther {}", x - 100, light(x), light(x + 1)); }
        }
    }

    /// Something even and dark is painted over a grey panel with a print, stripes and a sign, and the model darkens everything a little. Nothing of the
    /// panel shows in it, up to its rim.
    #[test]
    fn the_original_doesnt_show_in_what_was_painted_over_it() {
        let (w, h) = (1024usize, 768usize);
        let mut original = seen(w, h, 100.0, 100.0, 2.0);
        for (y, x) in (200..600).flat_map(|y| (300..700).map(move |x| (y, x))) {
            let colour = match () { _ if (x / 9 + y / 13) % 5 == 0 => [170, 170, 165], _ if y % 24 < 5 => [80, 74, 66], _ if x + y > 1050 => [58, 40, 44], _ => [66, 62, 56] };
            original[(y * w + x) * 3..][..3].copy_from_slice(&colour);
        }
        let source = SourceImage::rgb8(w, h, original.clone()).unwrap();
        for colour in [[64u8, 14, 20], [24, 48, 30], [24, 28, 60], [84, 56, 40]] {
            let mut result = tinted(&original, [1.05; 3], [-14.0; 3]);
            for (y, x) in (180..620).flat_map(|y| (280..720).map(move |x| (y, x))) { result[(y * w + x) * 3..][..3].copy_from_slice(&colour); }
            let (out, kept) = snapback_localized_edit_rgb8(&source, &result, w, h).unwrap();
            assert!(kept.skipped.is_none(), "{kept:?}");
            let off = |[from, to]: [usize; 2]| (180 + from..620 - from).flat_map(|y| (280 + from..720 - from).map(move |x| (y, x))).filter(|&(y, x)| to == 0 || !(180 + to..620 - to).contains(&y) || !(280 + to..720 - to).contains(&x)).flat_map(|(y, x)| (0..3).map(move |c| (y * w + x) * 3 + c).zip(colour)).map(|(at, asked)| out[at].abs_diff(asked)).max().unwrap();
            let (within, rim) = (off([16, 0]), off([0, 16]));
            assert!(within <= 1 && rim <= 2, "{colour:?} is off by {within} of 255 within, by {rim} at its rim");
        }
    }

    /// Before a plain wall that the model darkened stands somebody new with a hand on the hip. The wall seen through the arm is as light as the wall around, and where
    /// the arm throws a soft shadow it's as light as that lets it be.
    #[test]
    fn a_plain_wall_seen_through_a_new_thing_has_the_originals_light() {
        let (w, h) = (1024usize, 1024usize);
        let picture = |of: &dyn Fn(usize, usize) -> [u8; 3]| -> Vec<u8> { (0..w * h).flat_map(|i| of(i % w, i / w)).collect() };
        let wall = |x: usize, y: usize| [172 + (x * 18 / w) as u8 - (y * 6 / h) as u8, 168 + (x * 16 / w) as u8, 160 + (x * 14 / w) as u8];
        let body = |x: usize, y: usize| (620..800).contains(&x) && (300..1000).contains(&y);
        let original = picture(&|x, y| if body(x, y) { [40, 60, 120] } else { wall(x, y) });
        for (gap, arm, shadow) in [(60.0_f64, 70.0_f64, 0.0), (90.0, 100.0, 0.0), (110.0, 120.0, 0.0), (60.0, 70.0, 60.0), (110.0, 120.0, 60.0)] {
            let from_gap = |x: usize, y: usize| (x as f64 - 620.0 + gap / 2.0).hypot(y as f64 - 520.0);
            let result = picture(&|x, y| match from_gap(x, y) {
                _ if body(x, y) => [150, 40, 40],
                r if (gap / 2.0..gap / 2.0 + arm).contains(&r) => [150, 40, 40],
                r => {
                    let dark = if r < gap / 2.0 { shadow * ((y as f64 - 520.0) / gap + 0.5) } else { 0.0 } as u8;
                    let [r, g, b] = wall(x, y);
                    [r - 16 - dark, g - 17 - dark, b - 20 - dark]
                }
            });
            let (out, kept) = snapback_localized_edit_rgb8(&SourceImage::rgb8(w, h, original.clone()).unwrap(), &result, w, h).unwrap();
            assert!(kept.skipped.is_none(), "{kept:?}");
            let inside = |i: usize| from_gap(i % w, i / w) < gap / 2.0 - 6.0 && !body(i % w, i / w) && (shadow == 0.0 || (i / w) as f64 <= 520.0 - gap / 4.0);
            let taken_back = (0..w * h).filter(|&i| inside(i)).map(|i| out[i * 3 + 1].abs_diff(result[i * 3 + 1])).min().unwrap();
            assert!(taken_back >= if shadow == 0.0 { 15 } else { 9 }, "in a gap of {gap} px, with a shadow of {shadow}, {taken_back} of 17 are taken back");
        }
    }

    /// A marker is the only yellow thing, and it became blue. That's no even change "yellow becomes blue", however well it would fit.
    #[test]
    fn an_even_change_is_a_slight_one() {
        let n = 1000;
        let thing = |i: usize| i < 300;
        let lab = |of: &dyn Fn(usize) -> [f32; 3]| { let px: Vec<[f32; 3]> = (0..n).map(of).collect(); (0..3).flat_map(|c| px.iter().map(move |p| p[c])).collect::<Vec<f32>>() };
        let grey = |i: usize, up: f32| [58.0 + (i % 9) as f32 * 0.5 + up, 0.0, (i % 5) as f32 * 0.15];
        let was = lab(&|i| if thing(i) { [80.0, 0.0, 80.0] } else { grey(i, 0.0) });
        let is = lab(&|i| if thing(i) { [40.0, 0.0, -60.0] } else { grey(i, 2.0) });
        let (even, whole) = even_change(&was, &is, |_| true, 0.8, 4.0);
        assert!((1.9..2.1).contains(&whole), "{whole}");
        let blue = even[2][0] * 80.0 + even[2][1];
        assert!(blue > 50.0, "yellow (80) becomes {blue}: {even:?}");
        let wished = even_change(&was, &is, |_| true, 0.0, 8.0).0;
        let blue = wished[2][0] * 80.0 + wished[2][1];
        assert!(blue > OWN_COLOUR_DELTA_E - 60.0, "nor as a wish: yellow (80) becomes {blue}: {wished:?}");
    }

    /// Snow falls into a part of the picture. The old ground doesn't show between the flakes in round blotches: all of that part is the model's.
    #[test]
    fn no_old_ground_shows_between_new_snowflakes() {
        let (w, h) = (512usize, 384usize);
        let original = SourceImage::rgb8(w, h, seen(w, h, 100.0, 100.0, 1.0)).unwrap();
        // The model paints everything anew, a little rougher; a flake every 48 pixels in the left half, so far apart that the seams don't meet.
        let mut result: Vec<u8> = original.pixels.iter().enumerate().map(|(i, v)| if (i / 3 % w + i / 3 / w) % 2 == 0 { v.saturating_add(3) } else { v.saturating_sub(3) }).collect();
        for i in (0..w * h).filter(|i| i % w < 260 && i % w % 48 < 7 && i / w % 48 < 7) { result[i * 3..][..3].copy_from_slice(&[250; 3]); }
        let (out, kept) = snapback_localized_edit_rgb8(&original, &result, w, h).unwrap();
        assert!(kept.skipped.is_none() && kept.fraction > 0.3, "{kept:?}");
        let old = (30..310).flat_map(|y| (30..200).map(move |x| (y * w + x) * 3)).filter(|&i| out[i..i + 3] == original.pixels[i..i + 3]).count();
        assert!(old < 48, "{old} of 47600 pixels among the flakes are the original's");
    }

    /// Stripes that ran down now run across, in the same two greys: another thing, though not a colour has changed.
    #[test]
    fn what_was_built_anew_in_the_same_colours_isnt_kept() {
        let (w, h) = (512usize, 384usize);
        let scene = seen(w, h, 100.0, 100.0, 1.0);
        let inside = |x: usize, y: usize| (192..312).contains(&x) && (144..240).contains(&y);
        let striped = |across: bool| (0..w * h * 3).map(|i| { let (x, y) = (i / 3 % w, i / 3 / w); if !inside(x, y) { scene[i] } else if (if across { y } else { x }) / 4 % 2 == 0 { 105 } else { 150 } }).collect::<Vec<u8>>();
        let (original, result) = (SourceImage::rgb8(w, h, striped(false)).unwrap(), striped(true));
        let (out, kept) = snapback_localized_edit_rgb8(&original, &result, w, h).unwrap();
        assert!(kept.skipped.is_none(), "{kept:?}");
        let middle = |x: usize, y: usize| (200..304).contains(&x) && (152..232).contains(&y);
        assert!(apart(&out, &result, w, middle) < 1.5, "{:.1} off what was built", apart(&out, &result, w, middle));
        assert_eq!(out[(40 * w + 40) * 3..][..3], original.pixels[(40 * w + 40) * 3..][..3]);
    }

    /// Everything got much lighter, and a disc was painted too: no drift is that large, so it was asked for and stays.
    #[test]
    fn a_large_even_change_beside_an_edit_stays() {
        let (w, h) = (512usize, 384usize);
        let original = SourceImage::rgb8(w, h, seen(w, h, 100.0, 100.0, 1.0)).unwrap();
        let mut result = tinted(&original.pixels, [1.0; 3], [28.0; 3]);
        for i in (0..w * h).filter(|i| (i % w).abs_diff(256).pow(2) + (i / w).abs_diff(192).pow(2) < 30 * 30) { result[i * 3..][..3].copy_from_slice(&[30, 220, 60]); }
        let (out, kept) = snapback_localized_edit_rgb8(&original, &result, w, h).unwrap();
        assert!(kept.skipped.is_some() && out == result, "{kept:?}");
    }

    #[test]
    fn preserve_unchanged_rgb8_bit_exact_on_local_edit_and_bypasses_global_edits() {
        let (w, h) = (96usize, 96usize);
        let pic = synthetic_textured_picture(w, h);
        let pic_from_rgb8 = SourceImage::from_rgb8(w, h, pic.pixels.clone()).unwrap();
        assert_eq!(pic_from_rgb8, pic);

        // 1. Local edit with subtle background drift (+2/-2 per channel):
        //    far untouched pixels MUST be restored BIT-EXACT (zero ±1 rounding drift) while the
        //    edited bright-red patch in [36..60, 36..60] is preserved!
        let mut local_edit = pic.pixels.clone();
        for y in 0..h {
            for x in 0..w {
                let off = (y * w + x) * 3;
                if (36..60).contains(&y) && (36..60).contains(&x) {
                    local_edit[off] = 255;
                    local_edit[off + 1] = 0;
                    local_edit[off + 2] = 0;
                } else {
                    local_edit[off] = local_edit[off].saturating_add(2);
                    local_edit[off + 1] = local_edit[off + 1].saturating_sub(2);
                }
            }
        }
        let cfg = KeepUnchangedConfig {
            measure_side: 96,
            ..KeepUnchangedConfig::default()
        };
        let (preserved, kept) =
            preserve_unchanged_rgb8(&pic_from_rgb8, &local_edit, w, h, &cfg).unwrap();
        assert!(kept.skipped.is_none(), "unexpected skip: {:?}", kept.skipped);
        assert!(kept.fraction > 0.55 && kept.fraction < 0.95);
        // Far untouched corners must match source pixels bit-for-bit!
        for &(tx, ty) in &[(2, 2), (4, 8), (w - 3, 3), (3, h - 3), (w - 4, h - 4)] {
            let off = (ty * w + tx) * 3;
            assert_eq!(
                &preserved[off..off + 3],
                &pic.pixels[off..off + 3],
                "untouched pixel ({tx},{ty}) drifted from source"
            );
        }
        // Center of edited patch stays edited bright red!
        let fg_off = (48 * w + 48) * 3;
        assert_eq!(&preserved[fg_off..fg_off + 3], &[255, 0, 0]);

        // 2. Day -> night global darkening shift: auto-bypasses and returns output_rgb bit-exact!
        let night_rgb: Vec<u8> = pic
            .pixels
            .chunks_exact(3)
            .flat_map(|px| [px[0] / 4, px[1] / 4, (px[2] / 2).saturating_add(15)])
            .collect();
        let (out_night, kept_night) =
            preserve_unchanged_rgb8(&pic, &night_rgb, w, h, &fast_test_cfg()).unwrap();
        assert_eq!(out_night, night_rgb);
        assert!(
            kept_night.skipped.is_some(),
            "day->night edit must auto-bypass, got {kept_night:?}"
        );

        // 3. Global warm relight (> 8.0 mean Lab ΔE): auto-bypasses cleanly.
        let relit_rgb: Vec<u8> = pic
            .pixels
            .chunks_exact(3)
            .flat_map(|px| {
                [
                    px[0].saturating_add(70),
                    px[1].saturating_sub(50),
                    px[2].saturating_sub(60),
                ]
            })
            .collect();
        let (out_relit, kept_relit) =
            preserve_unchanged_rgb8(&pic, &relit_rgb, w, h, &fast_test_cfg()).unwrap();
        assert_eq!(out_relit, relit_rgb);
        assert!(kept_relit.skipped.is_some());

        // 4. Aspect-ratio crop (> 4%): auto-bypasses cleanly.
        let cropped_rgb = vec![128u8; 96 * 64 * 3];
        let (out_crop, kept_crop) =
            preserve_unchanged_rgb8(&pic, &cropped_rgb, 96, 64, &fast_test_cfg()).unwrap();
        assert_eq!(out_crop, cropped_rgb);
        assert_eq!(kept_crop.skipped.as_deref(), Some("the framing changed"));

        // 6. Transparent source picture (> 0.1% alpha < 0.5): auto-bypasses cleanly.
        let mut rgba = vec![180u8; 64 * 64 * 4];
        for px in rgba.as_chunks_mut::<4>().0.iter_mut().take(32) {
            px[3] = 0;
        }
        let pic_alpha = SourceImage::from_rgba8(64, 64, rgba).unwrap();
        let out_in = vec![90u8; 64 * 64 * 3];
        let (out_a, kept_a) =
            preserve_unchanged_rgb8(&pic_alpha, &out_in, 64, 64, &fast_test_cfg()).unwrap();
        assert_eq!(out_a, out_in);
        assert_eq!(
            kept_a.skipped.as_deref(),
            Some("the picture has transparency")
        );

        // 7. `preserve_unchanged_rgba8_masked` preserves exact alpha on transparent source AND
        //    bypasses cleanly when the decoded output introduces transparency.
        let mut trans_out = vec![120u8; 64 * 64 * 4];
        for px in trans_out.as_chunks_mut::<4>().0.iter_mut().take(64) {
            *px = [10, 20, 30, 0];
        }
        let opaque_pic = SourceImage::from_rgba8(64, 64, vec![200u8; 64 * 64 * 4]).unwrap();
        let (kept_trans_out, kept_info) = preserve_unchanged_rgba8_masked(
            &opaque_pic,
            None,
            trans_out.clone(),
            64,
            64,
            &fast_test_cfg(),
        )
        .unwrap();
        assert_eq!(kept_trans_out, trans_out);
        assert_eq!(
            kept_info.skipped.as_deref(),
            Some("the edit made the picture transparent")
        );
    }

    #[test]
    fn exact_l2_edt_and_srgb_lab_roundtrip_match_reference() {
        // 1. Exact O(W*H) Felzenszwalb-Huttenlocher 2D L2 EDT vs brute-force O(W^2*H^2).
        let (w, h) = (29usize, 23usize);
        let mut core = vec![false; w * h];
        // Isolated pixels + empty columns + corner + small disk.
        core[0] = true;
        core[11 * w + 14] = true;
        core[11 * w + 15] = true;
        core[12 * w + 14] = true;
        core[20 * w + 25] = true;
        let edt = euclidean_distance_transform_sq(&core, w, h);
        for y in 0..h {
            for x in 0..w {
                let mut best = f32::INFINITY;
                for cy in 0..h {
                    for cx in 0..w {
                        if core[cy * w + cx] {
                            let dx = x as f32 - cx as f32;
                            let dy = y as f32 - cy as f32;
                            best = best.min(dx * dx + dy * dy);
                        }
                    }
                }
                assert!(
                    (edt[y * w + x] - best).abs() < 1e-5,
                    "EDT mismatch at ({x},{y}): got {} expected {best}",
                    edt[y * w + x]
                );
            }
        }
        // Empty core returns INFINITY everywhere cleanly (zero NaN/cancellation).
        let empty = vec![false; 16 * 12];
        assert!(euclidean_distance_transform_sq(&empty, 16, 12)
            .iter()
            .all(|v| v.is_infinite() && v.is_sign_positive()));

        // 2. sRGB <-> CIE-Lab D65 roundtrip parity across full [0, 1]^3 cube.
        for &r in &[0.0_f32, 0.01, 0.04, 0.25, 0.5, 0.85, 1.0] {
            for &g in &[0.0_f32, 0.02, 0.3, 0.7, 1.0] {
                for &b in &[0.0_f32, 0.05, 0.4, 0.9, 1.0] {
                    let lab = rgb_pixel_to_lab([r, g, b]);
                    let rec = lab_pixel_to_rgb(lab);
                    assert!(
                        (r - rec[0]).abs() < 1e-4
                            && (g - rec[1]).abs() < 1e-4
                            && (b - rec[2]).abs() < 1e-4,
                        "sRGB<->Lab roundtrip error for [{r},{g},{b}] -> {lab:?} -> {rec:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn snapback_cie_lab_ring_shade_match_and_two_band_eliminate_seam_and_halo() {
        // High-frequency textured portrait/fabric background + localized edit + DiT exposure shift
        // (+12 u8 ≈ +5 L* brightening across the whole DiT output) + mild DiT softening.
        // Every pore has its own place: a regular checker lies just as well two pixels further.
        let pores = |x: usize, y: usize| ((x / 2).wrapping_mul(7919) ^ (y / 2).wrapping_mul(104_729)).wrapping_mul(2_654_435_761) >> 13 & 1 == 0;
        let (w, h) = (256usize, 256usize);
        let mut src_pixels = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                // Fine 2-px skin/fabric micro-texture on warm mid-tone surface.
                let pore = if pores(x, y) { 14 } else { -14 };
                let grad_x = (x as i32 - 128) / 8;
                let grad_y = (y as i32 - 128) / 8;
                let r = (145 + pore + grad_x).clamp(20, 220) as u8;
                let g = (120 + pore + grad_y).clamp(20, 220) as u8;
                let b = (105 + pore).clamp(20, 220) as u8;
                src_pixels.extend_from_slice(&[r, g, b]);
            }
        }
        let pic = SourceImage::rgb8(w, h, src_pixels.clone()).unwrap();

        // Simulate DiT output:
        // - Global +12 u8 exposure shift (within global_shift=8 ΔE guard, typical of minimax-h3-image)
        // - Mild VAE softening on background (micro-texture amplitude halved)
        // - Localized circular dark-blue object edited in center (radius 24 around (128, 128)),
        //   also brightened by the same +12 u8 DiT exposure offset.
        let mut dit_out = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                let dx = x as f32 - 128.0;
                let dy = y as f32 - 128.0;
                let dist = (dx * dx + dy * dy).sqrt();
                if dist <= 24.0 {
                    // Edited deep-blue patch shifted by +12 exposure from target (30, 55, 155).
                    dit_out.extend_from_slice(&[42, 67, 167]);
                } else {
                    let pore_soft = if pores(x, y) { 6 } else { -6 };
                    let grad_x = (x as i32 - 128) / 8;
                    let grad_y = (y as i32 - 128) / 8;
                    let r = (145 + 12 + pore_soft + grad_x).clamp(0, 255) as u8;
                    let g = (120 + 12 + pore_soft + grad_y).clamp(0, 255) as u8;
                    let b = (105 + 12 + pore_soft).clamp(0, 255) as u8;
                    dit_out.extend_from_slice(&[r, g, b]);
                }
            }
        }

        let cfg_snap = KeepUnchangedConfig {
            measure_side: 256,
            ..KeepUnchangedConfig::snapback()
        };
        let cfg_no_sm = KeepUnchangedConfig {
            measure_side: 256,
            shade_match: false,
            two_band_blend: false,
            ..KeepUnchangedConfig::default()
        };

        let (snapped, kept_sm) = preserve_unchanged_rgb8(&pic, &dit_out, w, h, &cfg_snap).unwrap();
        let (plain, kept_plain) = preserve_unchanged_rgb8(&pic, &dit_out, w, h, &cfg_no_sm).unwrap();
        assert!(kept_sm.skipped.is_none(), "unexpected skip: {:?}", kept_sm.skipped);
        assert!(kept_plain.skipped.is_none());

        // 1. Far untouched pixels are 100% bit-exact in `snapped`.
        for &(tx, ty) in &[(8, 8), (240, 12), (10, 240), (244, 244)] {
            let off = (ty * w + tx) * 3;
            assert_eq!(&snapped[off..off + 3], &src_pixels[off..off + 3]);
        }

        // 2. CIE-Lab ring shade-matching eliminates the +12 u8 exposure step on the boundary ring
        //    (distance 26..34 from center, just outside edited circle): on the average it is as bright as the original there.
        let ring_luma_err = |buf: &[u8]| -> f64 {
            let ring = |i: &usize| (27.0..=32.0).contains(&((i % w) as f64 - 128.0).hypot((i / w) as f64 - 128.0));
            let rgb = |i: usize| (0..3).map(|c| f64::from(buf[i * 3 + c]) - f64::from(src_pixels[i * 3 + c])).sum::<f64>() / 3.0;
            let (sum, n) = (0..w * h).filter(ring).fold((0.0, 0.0), |(sum, n), i| (sum + rgb(i), n + 1.0));
            (sum / n).abs()
        };
        let err_sm = ring_luma_err(&snapped);
        let err_plain = ring_luma_err(&plain);
        assert!(
            err_sm < err_plain * 0.25 && err_sm < 3.0,
            "CIE-Lab ring shade-match failed to remove exposure step: err_sm={err_sm:.2} vs err_plain={err_plain:.2}"
        );

        // 3. 2-band frequency blend preserves original high-frequency micro-texture in the outer
        //    feather ring (no 60 px softening halo!) compared to single-band alpha blend.
        let cfg_single_band = KeepUnchangedConfig {
            two_band_blend: false,
            ..cfg_snap
        };
        let (single_band, _) =
            preserve_unchanged_rgb8(&pic, &dit_out, w, h, &cfg_single_band).unwrap();
        let hf_energy = |buf: &[u8]| -> f64 {
            let mut sum = 0.0_f64;
            let mut cnt = 0usize;
            for y in 2..(h - 2) {
                for x in 2..(w - 2) {
                    let d = ((x as f32 - 128.0).hypot(y as f32 - 128.0)) as f64;
                    if (35.0..=39.0).contains(&d) {
                        let c = f64::from(buf[(y * w + x) * 3]);
                        let r = f64::from(buf[(y * w + x + 2) * 3]);
                        sum += (c - r).abs();
                        cnt += 1;
                    }
                }
            }
            sum / cnt.max(1) as f64
        };
        let hf_orig = hf_energy(&src_pixels);
        let hf_two = hf_energy(&snapped);
        let hf_one = hf_energy(&single_band);
        assert!(
            hf_two > hf_one && hf_two > hf_orig * 0.90,
            "2-band blend should preserve HF sharpness in outer feather ring: orig={hf_orig:.2} two_band={hf_two:.2} single_band={hf_one:.2}"
        );
    }

    #[test]
    fn five_turn_chained_edits_keep_untouched_pixels_bit_exact_and_all_edits_intact() {
        let (w, h) = (192usize, 192usize);
        let turn0 = synthetic_textured_picture(w, h);
        let cfg = KeepUnchangedConfig {
            measure_side: 192,
            ..KeepUnchangedConfig::snapback()
        };

        // 5 distinct localized edit regions (simulating eyeglasses, jacket, lapel pin, hat, mug).
        let edits: &[((usize, usize, usize, usize), [u8; 3])] = &[
            ((24, 24, 48, 44), [240, 190, 20]),   // Turn 1: gold glasses
            ((120, 24, 152, 52), [130, 15, 45]),  // Turn 2: burgundy accent
            ((24, 128, 48, 152), [235, 240, 248]), // Turn 3: silver lapel pin
            ((128, 124, 160, 156), [20, 110, 45]), // Turn 4: dark green fedora
            ((82, 82, 110, 110), [210, 95, 35]),  // Turn 5: ceramic mug
        ];

        let mut current = turn0.clone();
        for (turn_idx, &((x0, y0, x1, y1), color)) in edits.iter().enumerate() {
            // Simulate realistic per-turn DiT VAE drift (+3/-2/+1 channel bias across whole frame)
            // plus the newly generated localized edit patch.
            let mut dit_rgb = current.pixels.clone();
            for y in 0..h {
                for x in 0..w {
                    let off = (y * w + x) * 3;
                    if (x0..x1).contains(&x) && (y0..y1).contains(&y) {
                        dit_rgb[off] = color[0];
                        dit_rgb[off + 1] = color[1];
                        dit_rgb[off + 2] = color[2];
                    } else {
                        dit_rgb[off] = dit_rgb[off].saturating_add(3);
                        dit_rgb[off + 1] = dit_rgb[off + 1].saturating_sub(2);
                        dit_rgb[off + 2] = dit_rgb[off + 2].saturating_add(1);
                    }
                }
            }
            let (snapped, kept) = preserve_unchanged_rgb8(&current, &dit_rgb, w, h, &cfg).unwrap();
            assert!(
                kept.skipped.is_none(),
                "turn {} unexpectedly skipped: {:?}",
                turn_idx + 1,
                kept.skipped
            );
            current = SourceImage::rgb8(w, h, snapped).unwrap();
        }

        // After 5 chained edits, untouched background regions MUST be 100% BIT-EXACT to Turn 0!
        for &(tx, ty) in &[(4, 4), (96, 8), (184, 8), (8, 96), (184, 96), (6, 184), (96, 184), (184, 184)] {
            let off = (ty * w + tx) * 3;
            assert_eq!(
                &current.pixels[off..off + 3],
                &turn0.pixels[off..off + 3],
                "untouched pixel ({tx},{ty}) drifted after 5 chained edits"
            );
        }

        // All 5 localized edits MUST still be present (earlier turns never erased by later turns!).
        for (idx, &((x0, y0, x1, y1), expected_color)) in edits.iter().enumerate() {
            let cx = (x0 + x1) / 2;
            let cy = (y0 + y1) / 2;
            let off = (cy * w + cx) * 3;
            let got = &current.pixels[off..off + 3];
            // Allow small shade-match adjustment (~15 u8) while verifying dominant edit color stayed!
            for c in 0..3 {
                let diff = (i32::from(got[c]) - i32::from(expected_color[c])).abs();
                assert!(
                    diff < 20,
                    "turn {} edit at ({cx},{cy}) channel {c} lost: got {got:?} expected {expected_color:?}",
                    idx + 1
                );
            }
        }
    }

    #[test]
    fn snapback_global_bg_swap_and_neon_relight_bypass_while_bg_only_swap_keeps_new_bg() {
        let (w, h) = (128usize, 128usize);
        let pic = synthetic_textured_picture(w, h);
        let cfg = KeepUnchangedConfig {
            measure_side: 128,
            ..KeepUnchangedConfig::snapback()
        };

        // 1. Global background swap + subject change (dark medieval dungeon everywhere, ~95% changed):
        //    MUST auto-bypass cleanly and return raw output bit-exact!
        let mut dungeon = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let off = (y * w + x) * 3;
                let torch = if (50..78).contains(&x) && (40..68).contains(&y) { 180 } else { 0 };
                dungeon[off] = (18 + torch).min(255) as u8;
                dungeon[off + 1] = (14 + torch / 2).min(255) as u8;
                dungeon[off + 2] = 22;
            }
        }
        let (out_dungeon, kept_dungeon) =
            preserve_unchanged_rgb8(&pic, &dungeon, w, h, &cfg).unwrap();
        assert!(
            kept_dungeon.skipped.is_some(),
            "global dungeon swap must auto-bypass, got {kept_dungeon:?}"
        );
        assert_eq!(out_dungeon, dungeon);

        // 2. Global opposite-hue neon cyberpunk pink/cyan rim lighting at night:
        //    MUST auto-bypass cleanly and NEVER freeze original daylight background!
        let mut cyberpunk = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let off = (y * w + x) * 3;
                if x < w / 2 {
                    cyberpunk[off] = (pic.pixels[off] / 2).saturating_add(120);
                    cyberpunk[off + 1] = pic.pixels[off + 1] / 5;
                    cyberpunk[off + 2] = (pic.pixels[off + 2] / 2).saturating_add(90);
                } else {
                    cyberpunk[off] = pic.pixels[off] / 5;
                    cyberpunk[off + 1] = (pic.pixels[off + 1] / 2).saturating_add(110);
                    cyberpunk[off + 2] = (pic.pixels[off + 2] / 2).saturating_add(125);
                }
            }
        }
        let (out_cyber, kept_cyber) =
            preserve_unchanged_rgb8(&pic, &cyberpunk, w, h, &cfg).unwrap();
        assert!(
            kept_cyber.skipped.is_some(),
            "neon cyberpunk relight must auto-bypass, got {kept_cyber:?}"
        );
        assert_eq!(out_cyber, cyberpunk);

        // 3. Background-only replacement (~65% dark dungeon background, untouched 35% central
        //    subject): fresh dark dungeon background stays 100% dark dungeon (NOT frozen back to
        //    original!) while untouched central subject is preserved bit-exact!
        let mut bg_only = pic.pixels.clone();
        for y in 0..h {
            for x in 0..w {
                let in_subject = (28..100).contains(&x) && (28..100).contains(&y); // 72*72 / 128^2 = 31.6%
                if !in_subject {
                    let off = (y * w + x) * 3;
                    bg_only[off] = 16;
                    bg_only[off + 1] = 12;
                    bg_only[off + 2] = 20;
                }
            }
        }
        let (out_bg_only, kept_bg_only) =
            preserve_unchanged_rgb8(&pic, &bg_only, w, h, &cfg).unwrap();
        assert!(kept_bg_only.skipped.is_none());
        // Corner of new dark dungeon background stays dark dungeon (NOT frozen old studio)!
        let corner = &out_bg_only[(4 * w + 4) * 3..][..3];
        assert!(corner.iter().zip([16_u8, 12, 20]).all(|(is, new)| is.abs_diff(new) <= 3), "{corner:?}");
        // Center of untouched subject stays bit-exact to original!
        let mid_off = (64 * w + 64) * 3;
        assert_eq!(&out_bg_only[mid_off..mid_off + 3], &pic.pixels[mid_off..mid_off + 3]);
    }

    #[test]
    fn snapback_preserves_full_res_nyquist_detail_without_measurement_downscale_loss() {
        // Simulates 16 MP (full-res >> 512 px measurement grid): 1-pixel Nyquist pattern on a
        // 1024x1024 image with `measure_side = 256` (4x scale factor, identical ratio to 2048->512
        // and same downscale-free path as 4096->512 at 16 MP).
        let (w, h) = (1024usize, 1024usize);
        let mut src = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                // Sharp 1-pixel alternating micro-detail + macro rings.
                let fine = if (x ^ y) & 1 == 0 { 22u8 } else { 0u8 };
                let r = ((x / 8) % 200) as u8 + fine;
                let g = ((y / 8) % 200) as u8 + fine;
                let b = (((x + y) / 16) % 180) as u8 + fine;
                src.extend_from_slice(&[r, g, b]);
            }
        }
        let pic = SourceImage::rgb8(w, h, src.clone()).unwrap();

        // Simulate DiT that blurred away 1-pixel Nyquist detail globally AND painted a 128x128 edit.
        let mut dit = src.clone();
        for y in 0..h {
            for x in 0..w {
                let off = (y * w + x) * 3;
                if (448..576).contains(&x) && (448..576).contains(&y) {
                    dit[off] = 245;
                    dit[off + 1] = 40;
                    dit[off + 2] = 30;
                } else {
                    // Destroy 1-px Nyquist detail (simulating 2048->4096 VAE softening).
                    dit[off] = ((x / 8) % 200) as u8 + 11;
                    dit[off + 1] = ((y / 8) % 200) as u8 + 11;
                    dit[off + 2] = (((x + y) / 16) % 180) as u8 + 11;
                }
            }
        }
        let cfg = KeepUnchangedConfig {
            measure_side: 256,
            ..KeepUnchangedConfig::snapback()
        };
        let (snapped, kept) = preserve_unchanged_rgb8(&pic, &dit, w, h, &cfg).unwrap();
        assert!(kept.skipped.is_none(), "unexpected skip: {:?}", kept.skipped);
        assert!(kept.fraction > 0.85, "expected >85% preserved, got {}", kept.fraction);
        // Every single 1-pixel Nyquist sample outside the edit MUST match the raw full-res source
        // BIT-EXACT (proving zero 512/2048 downscale loss!).
        for &(tx, ty) in &[(11, 12), (12, 12), (100, 101), (900, 901), (1010, 1011)] {
            let off = (ty * w + tx) * 3;
            assert_eq!(
                &snapped[off..off + 3],
                &src[off..off + 3],
                "full-res Nyquist pixel ({tx},{ty}) lost sharpness"
            );
        }
        // Center of edited patch stays bright red!
        let fg = (512 * w + 512) * 3;
        assert!(snapped[fg] > 220 && snapped[fg + 1] < 60 && snapped[fg + 2] < 60);
    }

    #[test]
    fn preserve_unchanged_rgb8_masked_dark_wide_outpaint_preserves_full_interior_without_erosion_or_bypass() {
        use crate::edit_frame::{EditFrame, OutpaintFill, prepare_edit_frame_with_options};

        // 1. Wide dark outpaint (>90% margin) against `OutpaintFill::White`:
        //    64x64 dark textured interior centered in 256x256 canvas (93.75% outpaint margin >
        //    KEEP_GLOBAL_FRACTION = 0.85!). Previously unmasked `compute_keep_plan` saw 94% White
        //    vs dark margin disagreement, marked the margin `core=true`, tripped `KeepPlan::Bypass`,
        //    and eroded 30-123 px inward from the rim.
        let (sw, sh) = (64u32, 64u32);
        let mut dark_src = Vec::with_capacity((sw * sh * 3) as usize);
        for y in 0..sh {
            for x in 0..sw {
                let tex = if ((x / 4) + (y / 4)) % 2 == 0 { 10u8 } else { 0u8 };
                dark_src.extend_from_slice(&[14 + tex, 18 + tex, 26 + tex]);
            }
        }
        let (cw, ch) = (256u32, 256u32);
        let wide_frame = EditFrame::rect(-1.5, -1.5, 4.0, 4.0);
        let prepared = prepare_edit_frame_with_options(
            &dark_src, sw, sh, &wide_frame, cw, ch, 4, OutpaintFill::White,
        )
        .unwrap();
        let mask = prepared.mask_gray.as_ref().expect("outpaint mask");
        let pic = SourceImage::rgb8(cw as usize, ch as usize, prepared.rgb.clone()).unwrap();

        // Generated output: dark starry night across the entire 93.75% margin + mild ±2 VAE drift
        // inside the original interior.
        let mut gen_rgb = vec![0u8; (cw * ch * 3) as usize];
        for y in 0..(ch as usize) {
            for x in 0..(cw as usize) {
                let i = y * (cw as usize) + x;
                let off = i * 3;
                if mask[i] == 0 {
                    gen_rgb[off] = pic.pixels[off].saturating_add(2);
                    gen_rgb[off + 1] = pic.pixels[off + 1].saturating_sub(2);
                    gen_rgb[off + 2] = pic.pixels[off + 2].saturating_add(1);
                } else {
                    gen_rgb[off] = 10;
                    gen_rgb[off + 1] = 14;
                    gen_rgb[off + 2] = 24;
                }
            }
        }
        let cfg = KeepUnchangedConfig {
            measure_side: 256,
            ..KeepUnchangedConfig::default()
        };
        let (out, kept) =
            preserve_unchanged_rgb8_masked(&pic, Some(mask), &gen_rgb, cw as usize, ch as usize, &cfg)
                .unwrap();
        assert!(
            kept.skipped.is_none(),
            "wide dark outpaint must NEVER trip spurious bypass: {kept:?}"
        );
        assert_eq!(kept.fraction, 1.0, "100% of interior overlap must be preserved");

        // EVERY single pixel strictly inside `mask == 0` (right up to the 4 px feather seam —
        // ZERO 30-123 px rim erosion!) MUST match `pic.pixels` bit-exact!
        let mut interior_checked = 0usize;
        for i in 0..(cw as usize * ch as usize) {
            let off = i * 3;
            if mask[i] == 0 {
                assert_eq!(
                    &out[off..off + 3],
                    &pic.pixels[off..off + 3],
                    "interior pixel ({},{}) eroded instead of staying bit-exact",
                    i % (cw as usize),
                    i / (cw as usize)
                );
                interior_checked += 1;
            } else if mask[i] == 255 {
                assert_eq!(
                    &out[off..off + 3],
                    &gen_rgb[off..off + 3],
                    "outpaint margin pixel overwritten"
                );
            }
        }
        assert!(interior_checked > 2500, "expected full interior verified, got {interior_checked}");

        // 2. Outpaint + localized interior edit against White margins:
        //    Interior rim right next to the 4 px feather seam stays bit-exact (ZERO EDT dilation
        //    from synthetic White margins!), while the localized center edit stays intact.
        let (sw2, sh2) = (160u32, 160u32);
        let dark_pic2 = synthetic_textured_picture(sw2 as usize, sh2 as usize);
        let mid_frame = EditFrame::rect(-0.3, -0.3, 1.6, 1.6);
        let prep2 = prepare_edit_frame_with_options(
            &dark_pic2.pixels, sw2, sh2, &mid_frame, cw, ch, 4, OutpaintFill::White,
        )
        .unwrap();
        let mask2 = prep2.mask_gray.as_ref().expect("outpaint mask2");
        let pic2 = SourceImage::rgb8(cw as usize, ch as usize, prep2.rgb.clone()).unwrap();
        let mut gen2 = pic2.pixels.clone();
        for y in 0..(ch as usize) {
            for x in 0..(cw as usize) {
                let i = y * (cw as usize) + x;
                let off = i * 3;
                if mask2[i] > 0 {
                    gen2[off] = 20;
                    gen2[off + 1] = 30;
                    gen2[off + 2] = 45;
                } else if (118..138).contains(&x) && (118..138).contains(&y) {
                    gen2[off] = 245;
                    gen2[off + 1] = 20;
                    gen2[off + 2] = 20;
                } else {
                    gen2[off] = gen2[off].saturating_add(2);
                }
            }
        }
        let (out2, kept2) =
            preserve_unchanged_rgb8_masked(&pic2, Some(mask2), &gen2, cw as usize, ch as usize, &cfg)
                .unwrap();
        assert!(kept2.skipped.is_none(), "unexpected skip: {kept2:?}");
        // Rim pixels right inside `mask2 == 0` (1 px past the 4 px outpaint feather) stay bit-exact!
        let (ox, oy, ow, oh) = prep2.overlap_rect;
        for &(rx, ry) in &[
            (ox as usize + 5, oy as usize + 5),
            ((ox + ow) as usize - 6, oy as usize + 5),
            (ox as usize + 5, (oy + oh) as usize - 6),
            ((ox + ow) as usize - 6, (oy + oh) as usize - 6),
        ] {
            let idx = ry * (cw as usize) + rx;
            assert_eq!(mask2[idx], 0, "rim probe ({rx},{ry}) should be inside mask==0");
            assert_eq!(
                &out2[idx * 3..idx * 3 + 3],
                &pic2.pixels[idx * 3..idx * 3 + 3],
                "rim pixel ({rx},{ry}) suffered EDT erosion from outpaint margin"
            );
        }
        // Center red edit stays red and far margin stays dark generated sky!
        let center_off = (128 * (cw as usize) + 128) * 3;
        assert!(out2[center_off] > 220 && out2[center_off + 1] < 40);
        assert_eq!(&out2[0..3], &[20, 30, 45]);
    }

    #[test]
    fn snapback_lab_shade_match_skips_non_still_shadow_halo_and_clamps_channel_shift() {
        let (w, h) = (128usize, 128usize);
        let pic = SourceImage::rgb8(w, h, vec![128u8; w * h * 3]).unwrap();

        // 1. Localized bright neutral subject (r <= 12) surrounded by a colored blue glow halo
        //    on one side (12 < r <= 26, `[122, 125, 141]` vs `[128, 128, 128]` -> `de_corr ≈ 7.3 ΔE` strictly
        //    between `still_delta_e = 6.0` and `changed_delta_e = 10.0`), covering the ENTIRE
        //    outer shade-match ring (`total_reach = 0.03 * 128 = 3.84 px`) so `< 16` genuinely
        //    still ring pixels exist. Previously `accumulate_ring(false)` fell back to averaging
        //    the blue halo and inverted the neutral subject into yellow!
        let mut halo_out = vec![128u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let d = ((x as f32 - 64.0).hypot(y as f32 - 64.0)) as f64;
                let off = (y * w + x) * 3;
                if d <= 12.0 {
                    halo_out[off] = 210;
                    halo_out[off + 1] = 210;
                    halo_out[off + 2] = 210;
                } else if d <= 26.0 && x > 64 && y > 64 {
                    // Blue halo (~7.3 ΔE after drift fit: well above still=6.0, below changed=10.0).
                    halo_out[off] = 122;
                    halo_out[off + 1] = 125;
                    halo_out[off + 2] = 141;
                }
            }
        }
        let cfg = KeepUnchangedConfig {
            measure_side: 128,
            blur_sigma: 0.0,
            ..KeepUnchangedConfig::snapback()
        };
        let (snapped, kept) = preserve_unchanged_rgb8(&pic, &halo_out, w, h, &cfg).unwrap();
        assert!(kept.skipped.is_none(), "unexpected skip: {:?}", kept.skipped);
        let c = (64 * w + 64) * 3;
        assert_eq!(
            &snapped[c..c + 3],
            &[210, 210, 210],
            "non-still blue glow halo must skip Lab shade-match instead of inverting neutral subject tint"
        );

        // 2. When `>= 16` genuinely still ring pixels exist with a large local residual
        //    (+14 u8 global background offset so `still_indices` passes `< 6.0` ΔE + +22 u8
        //    around the ring so `de_corr ≈ 3.1 < 6.0` while raw `rlab - olab ≈ -8.5 L*`).
        let mut shifted_out = vec![142u8; w * h * 3]; // +14 u8 (~5.3 L* < still=6.0)
        for y in 0..h {
            for x in 0..w {
                let d = ((x as f32 - 64.0).hypot(y as f32 - 64.0)) as f64;
                let off = (y * w + x) * 3;
                if d <= 12.0 {
                    shifted_out[off] = 210;
                    shifted_out[off + 1] = 210;
                    shifted_out[off + 2] = 210;
                } else if d <= 24.0 {
                    // Ring has +22 u8 raw shift (~8.5 L* > 6.0), yet only +8 u8 (~3.1 ΔE < 6.0)
                    // after the global +14 u8 drift fit!
                    shifted_out[off] = 150;
                    shifted_out[off + 1] = 150;
                    shifted_out[off + 2] = 150;
                }
            }
        }
        let (clamped, kept_clamped) =
            preserve_unchanged_rgb8(&pic, &shifted_out, w, h, &cfg).unwrap();
        assert!(kept_clamped.skipped.is_none(), "unexpected skip: {:?}", kept_clamped.skipped);
        let orig_lab = rgb_pixel_to_lab([210.0 / 255.0; 3]);
        let got_lab = rgb_pixel_to_lab([
            f32::from(clamped[c]) / 255.0,
            f32::from(clamped[c + 1]) / 255.0,
            f32::from(clamped[c + 2]) / 255.0,
        ]);
        let dl = orig_lab[0] - got_lab[0];
        assert!(
            dl.abs() < 2.0,
            "what the model painted anew all but keeps its colour, 8.5 L* off its surroundings' drift: {dl:.2}"
        );
    }

    #[test]
    fn two_band_snapback_preserves_negative_darkening_shadow_residuals() {
        // 1. Direct unclamped signed-residual check for both unmasked and masked Gaussian blur.
        let (bw, bh) = (32usize, 32usize);
        let neg = vec![-0.25_f32; 3 * bw * bh];
        let blurred_unmasked = gaussian_blur_chw(&neg, 3, bh, bw, 1.5).unwrap();
        assert!(
            blurred_unmasked.iter().all(|&v| (v - (-0.25)).abs() < 1e-5),
            "unmasked gaussian_blur_chw must preserve negative signed residuals"
        );
        let valid: Vec<bool> = (0..bh)
            .flat_map(|y| (0..bw).map(move |x| (6..26).contains(&x) && (6..26).contains(&y)))
            .collect();
        let blurred_masked =
            gaussian_blur_chw_masked(&neg, 3, bh, bw, 1.5, Some(&valid)).unwrap();
        for (i, &is_v) in valid.iter().enumerate() {
            let v = blurred_masked[i];
            if is_v {
                assert!(
                    (v - (-0.25)).abs() < 1e-5,
                    "masked gaussian_blur_chw_masked must preserve negative signed residual at {i}, got {v}"
                );
            } else {
                assert_eq!(v, 0.0);
            }
        }

        // 2. End-to-end 2-band snapback with a darkening cast shadow (-18 u8) in the outer feather
        //    ring (`m_high == 0.0, m_low > 0.0`): negative `low_diff_small` MUST survive blurring
        //    and smoothly darken the outer feather ring while keeping fine source micro-texture!
        let (w, h) = (256usize, 256usize);
        let mut src_pixels = Vec::with_capacity(w * h * 3);
        let mut dit_pixels = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                let pore = if ((x / 2) + (y / 2)) % 2 == 0 { 10i32 } else { -10i32 };
                let s = (200 + pore) as u8;
                src_pixels.extend_from_slice(&[s, s, s]);
                let d = (x as f32 - 128.0).hypot(y as f32 - 128.0);
                if d <= 24.0 {
                    // Localized dark edited subject (`core`).
                    dit_pixels.extend_from_slice(&[30, 30, 30]);
                } else if d <= 36.0 && x > 128 && y > 128 {
                    // Soft darkening cast shadow to one side (-22 u8, ~8.0 ΔE: strictly inside [6.0, 10.0) on
                    // every pore pixel so `lab_shift` skips it while 2-band outer feather ring
                    // `d in 28.5..=31.0` (`m_high == 0, m_low > 0`) transfers the negative residual).
                    let o = (178 + pore) as u8;
                    dit_pixels.extend_from_slice(&[o, o, o]);
                } else {
                    dit_pixels.extend_from_slice(&[s, s, s]);
                }
            }
        }
        let pic = SourceImage::rgb8(w, h, src_pixels.clone()).unwrap();
        let cfg = KeepUnchangedConfig {
            measure_side: 256,
            blur_sigma: 0.0,
            ..KeepUnchangedConfig::snapback()
        };
        let (snapped, kept) = preserve_unchanged_rgb8(&pic, &dit_pixels, w, h, &cfg).unwrap();
        assert!(kept.skipped.is_none(), "unexpected skip: {:?}", kept.skipped);

        // Measure mean luminance delta (`snapped - source`) in the pure outer low-band ring
        // (`28.5 <= d <= 31.0`, strictly outside `high_reach ≈ 24 + 3.94` and inside
        // `total_reach ≈ 24 + 7.68`): must be strictly negative (darkened by cast shadow)!
        let mut sum_delta = 0.0_f64;
        let mut cnt = 0usize;
        for y in 0..h {
            for x in 0..w {
                let d = (x as f32 - 128.0).hypot(y as f32 - 128.0);
                if (28.5..=31.0).contains(&d) && x > 131 && y > 131 {
                    let off = (y * w + x) * 3;
                    sum_delta += f64::from(snapped[off]) - f64::from(src_pixels[off]);
                    cnt += 1;
                }
            }
        }
        let mean_delta = sum_delta / cnt.max(1) as f64;
        assert!(
            mean_delta < -2.0,
            "outer 2-band feather ring must darken smoothly under negative cast-shadow residual, got mean_delta={mean_delta:.2}"
        );
    }
}
