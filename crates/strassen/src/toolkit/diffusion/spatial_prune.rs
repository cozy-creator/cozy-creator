//! Modular post-VAE spatial (non-temporal) reference-image token compressor
//! (`strassen::diffusion::spatial_prune`, `cr-612`).
//!
//! Pure, model-agnostic, training-free Spatial-PCRG + 2×2 centroid pooling over contiguous
//! `[height, width, patch_dim]` reference-image latent grids. Unlike target image latents
//! (which must be unmerged cleanly for VAE decoding), reference-image conditioning tokens act
//! strictly as read-only Key/Value context, allowing:
//!
//! 1. **100% 1×1 full-resolution preservation** on high-frequency detail patches (faces, eyes,
//!    hands, edges, typography) and explicit `roi_mask` regions at exact integer `(y, x)` RoPE
//!    coordinates.
//! 2. **Uniform / blank-margin dropping** on redundant solid/studio background patches detected
//!    from the dominant smooth border mode, while preserving sparse perimeter anchors
//!    (`border_anchor_stride`) so framing and studio lighting context stay intact.
//! 3. **2×2 spatial centroid pooling** on remaining smooth non-uniform regions (sky, walls, soft
//!    bokeh) with exact `(y + 0.5, x + 0.5)` centroid RoPE coordinates and area weight `4`.
//! 4. **Deterministic `min_keep_ratio` / `max_keep_ratio` bounds** with NaN/Inf safety (non-finite
//!    patches are never dropped and never averaged into neighbors).

#![forbid(unsafe_code)]

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::{Error, Result};

/// Minimum L2 norm denominator preventing division-by-zero on all-zero reference patches.
const REL_L2_NORM_EPS: f64 = 1e-6;
/// Maximum evenly-spaced smooth border samples evaluated for dominant background mode detection.
const MAX_BORDER_MODE_SAMPLES: usize = 64;

/// Configuration for [`compress_spatial_ref_tokens`] and
/// [`compress_spatial_ref_tokens_with_rgb_guide`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpatialRefPruneConfig {
    /// Relative L2 threshold classifying low-gradient border-matching patches as redundant
    /// uniform/blank margins (e.g. white or solid studio background on character sheets) when
    /// scoring post-VAE latents directly (used when `rgb_guide` is `None`).
    /// Set to `0.0` to disable uniform-margin dropping.
    pub uniform_drop_threshold: f32,
    /// Relative L2 threshold for 2×2 spatial centroid pooling of smooth non-uniform regions when
    /// scoring post-VAE latents directly (used when `rgb_guide` is `None`).
    /// Patches with local 4-neighbor gradient energy strictly exceeding `pool_2x2_threshold`
    /// are treated as high-frequency detail and kept 100% at full 1×1 resolution.
    /// Set to `0.0` to disable 2×2 pooling.
    pub pool_2x2_threshold: f32,
    /// Normalized Euclidean sRGB threshold in `[0.0, 1.0]` classifying low-detail border-matching
    /// patches as redundant uniform/blank margins when a [`SpatialRgbGuide`] is supplied.
    /// Set to `0.0` to disable uniform-margin dropping.
    #[serde(default = "default_rgb_uniform_drop_threshold")]
    pub rgb_uniform_drop_threshold: f32,
    /// Normalized Euclidean sRGB threshold in `[0.0, 1.0]` for 2×2 spatial centroid pooling of
    /// smooth non-uniform regions when a [`SpatialRgbGuide`] is supplied. Patches with RGB detail
    /// energy strictly exceeding `rgb_pool_2x2_threshold` are kept 100% at full 1×1 resolution.
    /// Set to `0.0` to disable 2×2 pooling.
    #[serde(default = "default_rgb_pool_2x2_threshold")]
    pub rgb_pool_2x2_threshold: f32,
    /// Minimum fraction of input tokens in `[0.0, 1.0]` that MUST be emitted.
    pub min_keep_ratio: f32,
    /// Upper bound on emitted token fraction in `[0.0, 1.0]` (defaults to `1.0` = no cap).
    /// Protected patches (`roi_mask`, non-finite patches, and kept perimeter anchors) are never
    /// dropped even if they exceed `max_keep_ratio`.
    #[serde(default = "default_one")]
    pub max_keep_ratio: f32,
    /// Sparse perimeter anchor stride along the 4 image borders (`>= 1` preserves corners and
    /// every `border_anchor_stride`-th uniform border patch so framing & lighting remain anchored;
    /// `0` disables forced border anchors).
    pub border_anchor_stride: usize,
}

const fn default_one() -> f32 {
    1.0
}

const fn default_rgb_uniform_drop_threshold() -> f32 {
    0.035
}

const fn default_rgb_pool_2x2_threshold() -> f32 {
    0.050
}

impl Default for SpatialRefPruneConfig {
    fn default() -> Self {
        Self {
            uniform_drop_threshold: 0.08,
            pool_2x2_threshold: 0.16,
            rgb_uniform_drop_threshold: 0.035,
            rgb_pool_2x2_threshold: 0.050,
            min_keep_ratio: 0.25,
            max_keep_ratio: 1.0,
            border_anchor_stride: 8,
        }
    }
}

impl SpatialRefPruneConfig {
    /// Conservative profile preserving finer subtle textures (`Quality`-grade).
    pub fn conservative() -> Self {
        Self {
            uniform_drop_threshold: 0.05,
            pool_2x2_threshold: 0.10,
            rgb_uniform_drop_threshold: 0.025,
            rgb_pool_2x2_threshold: 0.035,
            min_keep_ratio: 0.35,
            max_keep_ratio: 1.0,
            border_anchor_stride: 6,
        }
    }

    /// Tighter multi-reference compression profile capping busy real-world photos cleanly.
    pub fn aggressive() -> Self {
        Self {
            uniform_drop_threshold: 0.10,
            pool_2x2_threshold: 0.20,
            rgb_uniform_drop_threshold: 0.050,
            rgb_pool_2x2_threshold: 0.070,
            min_keep_ratio: 0.20,
            max_keep_ratio: 0.65,
            border_anchor_stride: 8,
        }
    }

    /// Resolve the default spatial reference-token compression configuration for an
    /// [`crate::adapter::InferenceProfile`]:
    /// - `Exact` and `Quality`: `None`. Thinned even by [`Self::conservative`], a plain wall changed its colour and once took on
    ///   another reference's pattern (`cr-612`).
    /// - `Fast`: `Some(Self::default())`.
    /// - `Aggressive`: `Some(Self::aggressive())`.
    pub fn for_profile(profile: crate::adapter::InferenceProfile) -> Option<Self> {
        use crate::adapter::InferenceProfile;
        match profile {
            InferenceProfile::Exact | InferenceProfile::Quality => None,
            InferenceProfile::Fast => Some(Self::default()),
            InferenceProfile::Aggressive => Some(Self::aggressive()),
        }
    }
}

/// Compact per-patch RGB (and optional alpha) pixel statistics guiding
/// [`compress_spatial_ref_tokens_with_rgb_guide`] cleanly across VAEs whose post-VAE latents
/// exhibit high unit-variance neighbor noise even on flat studio margins (`cr-612`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpatialRgbGuide {
    /// Patch grid height (matches `height` passed to [`compress_spatial_ref_tokens_with_rgb_guide`]).
    pub height: usize,
    /// Patch grid width (matches `width` passed to [`compress_spatial_ref_tokens_with_rgb_guide`]).
    pub width: usize,
    /// Per-patch mean normalized sRGB `[r, g, b]` in `[0.0, 1.0]`, length `height * width`.
    pub mean_rgb: Vec<[f32; 3]>,
    /// Optional per-patch mean normalized alpha in `[0.0, 1.0]`, length `height * width`.
    /// Populated when straight 4-channel RGBA input contains non-opaque pixels (`a < 255`) so
    /// opacity silhouettes (e.g. an opaque white subject on a transparent canvas) are scored
    /// alongside sRGB; `None` for 3-channel RGB, white-composited RGBA, or fully opaque RGBA.
    #[serde(default)]
    pub mean_alpha: Option<Vec<f32>>,
    /// Per-patch intra-patch detail energy in `[0.0, 1.0]`: `rms_dev.max(0.5 * max_dev)` where
    /// per-pixel deviation is normalized Euclidean sRGB distance `sqrt((dr^2 + dg^2 + db^2) / 3.0)`
    /// (maxed with `|a - mean_a|` for non-opaque straight RGBA).
    /// Catches thin eyelashes, eye specular highlights, nose studs, text strokes, hair strands,
    /// and silhouette edges even inside a single 16×16 / 32×32 patch!
    pub intra_detail: Vec<f32>,
}

impl SpatialRgbGuide {
    /// Compute per-patch normalized sRGB mean and intra-patch detail energy from packed RGB8
    /// (`channels == 3`) or straight RGBA8 (`channels == 4`) pixel bytes over an arbitrary
    /// `grid_h × grid_w` token grid.
    pub fn from_pixels(
        pixels: &[u8],
        img_w: usize,
        img_h: usize,
        channels: usize,
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Self> {
        Self::from_pixels_impl(pixels, img_w, img_h, channels, grid_h, grid_w, false)
    }

    /// Convenience constructor for packed RGB8 (`3` bytes per pixel).
    pub fn from_rgb8(
        rgb: &[u8],
        img_w: usize,
        img_h: usize,
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Self> {
        Self::from_pixels_impl(rgb, img_w, img_h, 3, grid_h, grid_w, false)
    }

    /// Convenience constructor for packed straight RGBA8 (`4` bytes per pixel).
    /// Tracks alpha transitions alongside sRGB whenever any pixel has `alpha < 255`.
    pub fn from_rgba8(
        rgba: &[u8],
        img_w: usize,
        img_h: usize,
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Self> {
        Self::from_pixels_impl(rgba, img_w, img_h, 4, grid_h, grid_w, false)
    }

    /// Construct from packed straight RGBA8 composited over pure white (`#FFFFFF`), matching
    /// 3-channel VAE input preprocessing (`rgb_or_rgba_bytes_to_planar_bf16_neg1_pos1(..., 4, 3)`).
    pub fn from_rgba8_over_white(
        rgba: &[u8],
        img_w: usize,
        img_h: usize,
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Self> {
        Self::from_pixels_impl(rgba, img_w, img_h, 4, grid_h, grid_w, true)
    }

    /// Construct from packed straight RGBA8 matching exact VAE input channel semantics:
    /// - `vae_in_channels == 3`: composites over white (matching 3-channel RGB VAEs).
    /// - `vae_in_channels == 4`: scores straight RGBA including alpha transitions (matching
    ///   4-channel RGBA VAEs such as Qwen-Image-2).
    pub fn from_rgba8_for_vae(
        rgba: &[u8],
        img_w: usize,
        img_h: usize,
        vae_in_channels: usize,
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Self> {
        match vae_in_channels {
            3 => Self::from_rgba8_over_white(rgba, img_w, img_h, grid_h, grid_w),
            4 => Self::from_rgba8(rgba, img_w, img_h, grid_h, grid_w),
            _ => Err(Error::Config(format!(
                "SpatialRgbGuide::from_rgba8_for_vae expects vae_in_channels in {{3, 4}}, got {vae_in_channels}"
            ))),
        }
    }

    fn from_pixels_impl(
        pixels: &[u8],
        img_w: usize,
        img_h: usize,
        channels: usize,
        grid_h: usize,
        grid_w: usize,
        composite_over_white: bool,
    ) -> Result<Self> {
        if !matches!(channels, 3 | 4) {
            return Err(Error::Config(format!(
                "SpatialRgbGuide::from_pixels expects channels in {{3, 4}}, got {channels}"
            )));
        }
        if img_w == 0 || img_h == 0 || grid_h == 0 || grid_w == 0 {
            return Err(Error::Config(format!(
                "SpatialRgbGuide::from_pixels requires positive image ({img_w}x{img_h}) and grid ({grid_h}x{grid_w}) dims"
            )));
        }
        let expected = img_w
            .checked_mul(img_h)
            .and_then(|n| n.checked_mul(channels))
            .ok_or_else(|| Error::Config("SpatialRgbGuide pixel buffer size overflow".into()))?;
        if pixels.len() != expected {
            return Err(Error::Config(format!(
                "SpatialRgbGuide::from_pixels expects {expected} bytes ({img_w}x{img_h}x{channels}), got {}",
                pixels.len()
            )));
        }
        let total = grid_h
            .checked_mul(grid_w)
            .ok_or_else(|| Error::Config("SpatialRgbGuide grid_h * grid_w overflows usize".into()))?;

        const INV_255: f64 = 1.0_f64 / 255.0_f64;
        const INV_3: f64 = 1.0_f64 / 3.0_f64;

        let track_alpha = channels == 4 && !composite_over_white;
        let composite_rgba = channels == 4 && composite_over_white;
        let mut mean_rgb = Vec::with_capacity(total);
        let mut mean_alpha_vec = if track_alpha {
            Vec::with_capacity(total)
        } else {
            Vec::new()
        };
        let mut intra_detail = Vec::with_capacity(total);
        let mut any_non_opaque = false;

        for gy in 0..grid_h {
            let y0 = ((gy as u128 * img_h as u128) / grid_h as u128) as usize;
            let y1 = ((((gy + 1) as u128 * img_h as u128) / grid_h as u128) as usize)
                .max(y0 + 1)
                .min(img_h);
            for gx in 0..grid_w {
                let x0 = ((gx as u128 * img_w as u128) / grid_w as u128) as usize;
                let x1 = ((((gx + 1) as u128 * img_w as u128) / grid_w as u128) as usize)
                    .max(x0 + 1)
                    .min(img_w);
                let count = (y1 - y0) * (x1 - x0);

                let (mut sum_r, mut sum_g, mut sum_b, mut sum_a) = (0u64, 0u64, 0u64, 0u64);
                let mut patch_non_opaque = false;
                for y in y0..y1 {
                    let row_off = y * img_w * channels;
                    for x in x0..x1 {
                        let off = row_off + x * channels;
                        let (r, g, b, a) = if composite_rgba {
                            let a = pixels[off + 3];
                            (
                                strassen_media::image::composite_channel_over_white(pixels[off], a),
                                strassen_media::image::composite_channel_over_white(
                                    pixels[off + 1],
                                    a,
                                ),
                                strassen_media::image::composite_channel_over_white(
                                    pixels[off + 2],
                                    a,
                                ),
                                255u8,
                            )
                        } else if track_alpha {
                            let a = pixels[off + 3];
                            if a != 255 {
                                patch_non_opaque = true;
                            }
                            (pixels[off], pixels[off + 1], pixels[off + 2], a)
                        } else {
                            (pixels[off], pixels[off + 1], pixels[off + 2], 255u8)
                        };
                        sum_r += u64::from(r);
                        sum_g += u64::from(g);
                        sum_b += u64::from(b);
                        sum_a += u64::from(a);
                    }
                }
                any_non_opaque |= patch_non_opaque;

                let inv_count_255 = INV_255 / (count as f64);
                let mr = (sum_r as f64) * inv_count_255;
                let mg = (sum_g as f64) * inv_count_255;
                let mb = (sum_b as f64) * inv_count_255;
                let ma = (sum_a as f64) * inv_count_255;

                let mut sum_dev_sq = 0.0_f64;
                let mut max_dev = 0.0_f64;
                for y in y0..y1 {
                    let row_off = y * img_w * channels;
                    for x in x0..x1 {
                        let off = row_off + x * channels;
                        let (r, g, b, a) = if composite_rgba {
                            let a = pixels[off + 3];
                            (
                                strassen_media::image::composite_channel_over_white(pixels[off], a),
                                strassen_media::image::composite_channel_over_white(
                                    pixels[off + 1],
                                    a,
                                ),
                                strassen_media::image::composite_channel_over_white(
                                    pixels[off + 2],
                                    a,
                                ),
                                255u8,
                            )
                        } else if track_alpha {
                            (pixels[off], pixels[off + 1], pixels[off + 2], pixels[off + 3])
                        } else {
                            (pixels[off], pixels[off + 1], pixels[off + 2], 255u8)
                        };
                        let dr = f64::from(r) * INV_255 - mr;
                        let dg = f64::from(g) * INV_255 - mg;
                        let db = f64::from(b) * INV_255 - mb;
                        let rgb_dev = ((dr * dr + dg * dg + db * db) * INV_3).sqrt();
                        let dev = if patch_non_opaque {
                            rgb_dev.max((f64::from(a) * INV_255 - ma).abs())
                        } else {
                            rgb_dev
                        };
                        sum_dev_sq += dev * dev;
                        if dev > max_dev {
                            max_dev = dev;
                        }
                    }
                }

                let rms_dev = (sum_dev_sq / (count as f64)).sqrt();
                let intra = rms_dev.max(0.5 * max_dev);
                mean_rgb.push([mr as f32, mg as f32, mb as f32]);
                if track_alpha {
                    mean_alpha_vec.push(ma as f32);
                }
                intra_detail.push(intra as f32);
            }
        }

        Ok(Self {
            height: grid_h,
            width: grid_w,
            mean_rgb,
            mean_alpha: (track_alpha && any_non_opaque).then_some(mean_alpha_vec),
            intra_detail,
        })
    }
}

/// Optional spatially compressed `(y, x)` patch coordinates for a single reference image (`None` =
/// uncompressed full integer grid; `Some(coords)` = compressed 1×1 / 2×2 centroid coords in
/// `[0, grid_h) × [0, grid_w)`).
pub type CompressedRefCoords = Option<Vec<(f32, f32)>>;

/// Aggregated spatial reference-token compression statistics across all reference images in a run.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpatialRefPruneStats {
    pub refs_compressed: usize,
    pub tokens_before: usize,
    pub tokens_after: usize,
    pub full_res_tokens: usize,
    pub pooled_2x2_tokens: usize,
    pub dropped_uniform_tokens: usize,
}

impl SpatialRefPruneStats {
    /// Record an uncompressed reference image contributing `orig_tokens` full-resolution tokens.
    #[inline]
    pub fn record_uncompressed(&mut self, orig_tokens: usize) {
        self.tokens_before = self.tokens_before.saturating_add(orig_tokens);
        self.tokens_after = self.tokens_after.saturating_add(orig_tokens);
        self.full_res_tokens = self.full_res_tokens.saturating_add(orig_tokens);
    }

    /// Record the result of [`compress_spatial_ref_tokens`] for one reference image, returning
    /// `true` iff the reference was strictly compressed (`0 < kept_tokens < total_tokens`).
    #[inline]
    pub fn record_result(&mut self, res: &SpatialRefCompressResult) -> bool {
        self.tokens_before = self.tokens_before.saturating_add(res.total_tokens);
        self.tokens_after = self.tokens_after.saturating_add(res.kept_tokens);
        self.full_res_tokens = self.full_res_tokens.saturating_add(res.full_res_tokens);
        self.pooled_2x2_tokens = self.pooled_2x2_tokens.saturating_add(res.pooled_2x2_tokens);
        self.dropped_uniform_tokens = self
            .dropped_uniform_tokens
            .saturating_add(res.dropped_uniform_tokens);
        let compressed = res.kept_tokens > 0 && res.kept_tokens < res.total_tokens;
        if compressed {
            self.refs_compressed += 1;
        }
        compressed
    }
}

/// Validate per-reference [`CompressedRefCoords`] against `ref_grids` (latent/token `(height, width)`
/// divided by `grid_divisor` — e.g. `1` for already-patched token grids like FLUX.3 Klein and
/// Qwen-Image-2, `2` for 2×2-patched latent grids like MiniMax-H3-Image) and return the exact
/// total emitted reference token count.
pub fn validate_compressed_ref_coords(
    ref_grids: &[(u32, u32)],
    compressed: &[CompressedRefCoords],
    grid_divisor: u32,
) -> Result<usize> {
    if grid_divisor == 0 {
        return Err(Error::Config(
            "validate_compressed_ref_coords grid_divisor must be >= 1".into(),
        ));
    }
    if compressed.len() != ref_grids.len() {
        return Err(Error::Config(format!(
            "ref_compressed_coords len ({}) != ref_grids len ({})",
            compressed.len(),
            ref_grids.len()
        )));
    }
    let mut total = 0usize;
    for (idx, (&(rh, rw), coords_opt)) in ref_grids.iter().zip(compressed.iter()).enumerate() {
        if rh == 0
            || rw == 0
            || !rh.is_multiple_of(grid_divisor)
            || !rw.is_multiple_of(grid_divisor)
        {
            return Err(Error::Config(format!(
                "ref_grid {idx} ({rh}x{rw}) must be positive and divisible by {grid_divisor}"
            )));
        }
        let (gh, gw) = (rh / grid_divisor, rw / grid_divisor);
        let orig = (gh as usize)
            .checked_mul(gw as usize)
            .ok_or_else(|| Error::Config(format!("ref_grid {idx} ({gh}x{gw}) overflows usize")))?;
        let count = match coords_opt.as_deref() {
            Some(coords) => {
                if coords.is_empty() || coords.len() > orig {
                    return Err(Error::Config(format!(
                        "compressed ref {idx} token count {} out of range 1..={orig}",
                        coords.len()
                    )));
                }
                let (gh_f, gw_f) = (gh as f32, gw as f32);
                for &(y, x) in coords {
                    if !y.is_finite()
                        || !x.is_finite()
                        || y < 0.0
                        || x < 0.0
                        || y >= gh_f
                        || x >= gw_f
                    {
                        return Err(Error::Config(format!(
                            "compressed ref {idx} coord ({y}, {x}) out of [0, {gh})×[0, {gw})"
                        )));
                    }
                }
                coords.len()
            }
            None => orig,
        };
        total = total
            .checked_add(count)
            .ok_or_else(|| Error::Config("compressed reference token count overflow".into()))?;
    }
    Ok(total)
}

/// Flat, zero-per-token-allocation output of [`compress_spatial_ref_tokens`].
///
/// Exact token conservation invariant:
/// - `kept_tokens == full_res_tokens + pooled_2x2_tokens`
/// - `full_res_tokens + 4 * pooled_2x2_tokens + dropped_uniform_tokens == total_tokens`
/// - `latents_f32.len() == kept_tokens * patch_dim`
/// - `coords_yx.len() == kept_tokens` and `weights.len() == kept_tokens`
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpatialRefCompressResult {
    /// Packed compressed latent vectors: contiguous `[kept_tokens, patch_dim]` row-major `f32`.
    pub latents_f32: Vec<f32>,
    /// Exact `(y, x)` coordinates in `[0.0, height) × [0.0, width)` per emitted token:
    /// exact integer `(y as f32, x as f32)` for 1×1 full-res patches and exact centroid
    /// `(y as f32 + 0.5, x as f32 + 0.5)` for 2×2 pooled tokens.
    pub coords_yx: Vec<(f32, f32)>,
    /// Spatial patch weight per emitted token (`1` for full-res 1×1, `4` for pooled 2×2).
    pub weights: Vec<u16>,
    /// Input latent grid height (`H`).
    pub height: usize,
    /// Input latent grid width (`W`).
    pub width: usize,
    /// Patch feature dimension (`D`).
    pub patch_dim: usize,
    /// Total input tokens (`height * width`).
    pub total_tokens: usize,
    /// Total emitted tokens (`full_res_tokens + pooled_2x2_tokens`).
    pub kept_tokens: usize,
    /// Number of emitted full-resolution 1×1 tokens.
    pub full_res_tokens: usize,
    /// Number of emitted 2×2 pooled centroid tokens.
    pub pooled_2x2_tokens: usize,
    /// Number of input patches dropped as redundant uniform margins (or trimmed by `max_keep_ratio`).
    pub dropped_uniform_tokens: usize,
    /// Fraction of input tokens emitted (`kept_tokens / total_tokens`, or `1.0` when `total_tokens == 0`).
    pub kept_ratio: f32,
}

/// Symmetric relative L2 distance between two patch vectors in `f64`:
/// `||a - b||_2 / max(||a||_2, ||b||_2, 1e-6)`.
///
/// Any non-finite element returns `f64::INFINITY` so corrupted patches are never silently
/// dropped or pooled into clean neighbors.
#[inline]
fn symmetric_rel_l2(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut diff_sq = 0.0_f64;
    let mut a_sq = 0.0_f64;
    let mut b_sq = 0.0_f64;
    for (&av, &bv) in a.iter().zip(b.iter()) {
        if !av.is_finite() || !bv.is_finite() {
            return f64::INFINITY;
        }
        let af = f64::from(av);
        let bf = f64::from(bv);
        let d = af - bf;
        diff_sq += d * d;
        a_sq += af * af;
        b_sq += bf * bf;
    }
    if diff_sq == 0.0 {
        return 0.0;
    }
    let denom = a_sq.sqrt().max(b_sq.sqrt()).max(REL_L2_NORM_EPS);
    diff_sq.sqrt() / denom
}

#[inline]
fn patch_slice(latents: &[f32], idx: usize, patch_dim: usize) -> &[f32] {
    let off = idx * patch_dim;
    &latents[off..off + patch_dim]
}

#[inline]
fn is_border_cell(y: usize, x: usize, height: usize, width: usize) -> bool {
    y == 0 || y + 1 == height || x == 0 || x + 1 == width
}

#[inline]
fn is_border_anchor(y: usize, x: usize, height: usize, width: usize, stride: usize) -> bool {
    if stride == 0 || !is_border_cell(y, x, height, width) {
        return false;
    }
    let top_or_bottom = y == 0 || y + 1 == height;
    let left_or_right = x == 0 || x + 1 == width;
    if top_or_bottom && left_or_right {
        return true;
    }
    (top_or_bottom && x.is_multiple_of(stride)) || (left_or_right && y.is_multiple_of(stride))
}

#[inline]
fn ratio_to_count(total_tokens: usize, ratio: f32) -> usize {
    if ratio <= 0.0 {
        0
    } else if ratio >= 1.0 {
        total_tokens
    } else {
        let raw = (total_tokens as f64) * f64::from(ratio);
        let nearest = raw.round();
        let snapped =
            if raw > nearest && (raw - nearest) <= f64::from(f32::EPSILON) * nearest.max(1.0) {
                nearest
            } else {
                raw
            };
        snapped.ceil().clamp(0.0, total_tokens as f64) as usize
    }
}

/// Normalized Euclidean sRGB distance in `[0.0, 1.0]`: `sqrt((dr^2 + dg^2 + db^2) / 3.0)`.
/// Works identically across pure white (`#FFFFFF`), pure black (`#000000`), and neutral grey
/// backdrops without near-zero norm blowup. Non-finite elements return `f64::INFINITY`.
#[inline]
fn rgb_color_dist(a: [f32; 3], b: [f32; 3]) -> f64 {
    if !a[0].is_finite()
        || !a[1].is_finite()
        || !a[2].is_finite()
        || !b[0].is_finite()
        || !b[1].is_finite()
        || !b[2].is_finite()
    {
        return f64::INFINITY;
    }
    let dr = f64::from(a[0]) - f64::from(b[0]);
    let dg = f64::from(a[1]) - f64::from(b[1]);
    let db = f64::from(a[2]) - f64::from(b[2]);
    ((dr * dr + dg * dg + db * db) / 3.0).sqrt()
}

/// Pairwise distance between two patches in a [`SpatialRgbGuide`] (max of sRGB Euclidean
/// distance and alpha difference when straight RGBA alpha is present).
#[inline]
fn guide_patch_dist(guide: &SpatialRgbGuide, idx_a: usize, idx_b: usize) -> f64 {
    let d = rgb_color_dist(guide.mean_rgb[idx_a], guide.mean_rgb[idx_b]);
    if let Some(ref alpha) = guide.mean_alpha {
        let aa = alpha[idx_a];
        let ab = alpha[idx_b];
        if !aa.is_finite() || !ab.is_finite() {
            return f64::INFINITY;
        }
        d.max((f64::from(aa) - f64::from(ab)).abs())
    } else {
        d
    }
}

#[derive(Debug, Clone)]
enum BorderBgPrototype {
    Latent(Vec<f32>),
    Rgb { rgb: [f32; 3], alpha: Option<f32> },
}

/// Detect the dominant smooth border background prototype (e.g. solid white/black/grey studio
/// canvas on a character sheet) deterministically without letting a foreground object touching
/// part of the border pull the background mean.
///
/// Requires `>= 35%` of the perimeter to be smooth and match the winning cluster across `>= 2`
/// distinct edges (requiring `>= 2` matching cells per edge so a 1-row sky/shadow strip whose
/// corners touch adjacent edges never falsely counts as 3 edges).
#[allow(clippy::too_many_arguments)]
fn detect_border_background_prototype(
    latents_f32: &[f32],
    rgb_guide: Option<&SpatialRgbGuide>,
    height: usize,
    width: usize,
    patch_dim: usize,
    energy: &[f64],
    non_finite: &[bool],
    roi_mask: Option<&[bool]>,
    uniform_thresh: f64,
) -> Option<BorderBgPrototype> {
    if uniform_thresh <= 0.0 || height < 2 || width < 2 {
        return None;
    }
    let mut border_total = 0usize;
    let mut smooth_border = Vec::new();
    for y in 0..height {
        for x in 0..width {
            if !is_border_cell(y, x, height, width) {
                continue;
            }
            border_total += 1;
            let idx = y * width + x;
            let is_roi = roi_mask.is_some_and(|m| m[idx]);
            if !non_finite[idx] && !is_roi && energy[idx] <= uniform_thresh {
                smooth_border.push(idx);
            }
        }
    }
    let min_cluster = (border_total.saturating_mul(35)).div_ceil(100).max(4);
    if smooth_border.len() < min_cluster {
        return None;
    }

    let pair_dist = |a_idx: usize, b_idx: usize| -> f64 {
        match rgb_guide {
            Some(guide) => guide_patch_dist(guide, a_idx, b_idx),
            None => symmetric_rel_l2(
                patch_slice(latents_f32, a_idx, patch_dim),
                patch_slice(latents_f32, b_idx, patch_dim),
            ),
        }
    };

    let sample_count = smooth_border.len().min(MAX_BORDER_MODE_SAMPLES);
    let mut best: Option<(usize, f64, usize)> = None; // (cluster_count, dist_sum, candidate_idx)
    for k in 0..sample_count {
        let c_idx = if sample_count == smooth_border.len() {
            smooth_border[k]
        } else {
            smooth_border[(k * smooth_border.len()) / sample_count]
        };
        let mut count = 0usize;
        let mut dist_sum = 0.0_f64;
        let mut edge_counts = [0usize; 4]; // [top, bottom, left, right]
        for &b_idx in &smooth_border {
            let d = pair_dist(c_idx, b_idx);
            if d <= uniform_thresh {
                count += 1;
                dist_sum += d;
                let by = b_idx / width;
                let bx = b_idx % width;
                if by == 0 {
                    edge_counts[0] += 1;
                }
                if by + 1 == height {
                    edge_counts[1] += 1;
                }
                if bx == 0 {
                    edge_counts[2] += 1;
                }
                if bx + 1 == width {
                    edge_counts[3] += 1;
                }
            }
        }
        let distinct_edges = edge_counts.iter().filter(|&&n| n >= 2).count();
        if count < min_cluster || distinct_edges < 2 {
            continue;
        }
        let better = match best {
            None => true,
            Some((bc, bd, bi)) => {
                count > bc
                    || (count == bc
                        && (dist_sum.total_cmp(&bd).is_lt()
                            || (dist_sum.total_cmp(&bd).is_eq() && c_idx < bi)))
            }
        };
        if better {
            best = Some((count, dist_sum, c_idx));
        }
    }

    let (_, _, best_c_idx) = best?;
    match rgb_guide {
        Some(guide) => {
            let mut sum_rgb = [0.0_f64; 3];
            let mut sum_a = 0.0_f64;
            let mut members = 0usize;
            for &b_idx in &smooth_border {
                if guide_patch_dist(guide, best_c_idx, b_idx) <= uniform_thresh {
                    let c = guide.mean_rgb[b_idx];
                    sum_rgb[0] += f64::from(c[0]);
                    sum_rgb[1] += f64::from(c[1]);
                    sum_rgb[2] += f64::from(c[2]);
                    if let Some(ref alpha) = guide.mean_alpha {
                        sum_a += f64::from(alpha[b_idx]);
                    }
                    members += 1;
                }
            }
            if members < min_cluster {
                return None;
            }
            let inv = 1.0_f64 / (members as f64);
            Some(BorderBgPrototype::Rgb {
                rgb: [
                    (sum_rgb[0] * inv) as f32,
                    (sum_rgb[1] * inv) as f32,
                    (sum_rgb[2] * inv) as f32,
                ],
                alpha: guide.mean_alpha.as_ref().map(|_| (sum_a * inv) as f32),
            })
        }
        None => {
            let c_vec = patch_slice(latents_f32, best_c_idx, patch_dim);
            let mut accum = vec![0.0_f64; patch_dim];
            let mut members = 0usize;
            for &b_idx in &smooth_border {
                let b_vec = patch_slice(latents_f32, b_idx, patch_dim);
                if symmetric_rel_l2(c_vec, b_vec) <= uniform_thresh {
                    for (acc, &v) in accum.iter_mut().zip(b_vec.iter()) {
                        *acc += f64::from(v);
                    }
                    members += 1;
                }
            }
            if members < min_cluster {
                return None;
            }
            let inv = 1.0_f64 / (members as f64);
            Some(BorderBgPrototype::Latent(
                accum.into_iter().map(|s| (s * inv) as f32).collect(),
            ))
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CellClass {
    /// Protected 1×1 full-res (`roi_mask`, non-finite, or uniform perimeter anchor).
    ProtectedFull,
    /// High-frequency detail 1×1 full-res (exact integer `(y, x)`).
    DetailFull,
    /// Dropped redundant uniform/blank background patch (candidate for `min_keep_ratio` promotion).
    UniformDropped,
    /// Smooth non-uniform patch eligible for 2×2 centroid pooling.
    SmoothCandidate,
}

#[derive(Debug, Clone)]
enum EmittedToken {
    Full {
        idx: usize,
        y: usize,
        x: usize,
        energy: f64,
        protected: bool,
    },
    Pooled2x2 {
        y: usize,
        x: usize,
        cells: [usize; 4],
        energy: f64,
    },
}

impl EmittedToken {
    #[inline]
    fn row_major_key(&self, width: usize) -> usize {
        match *self {
            Self::Full { idx, .. } => idx,
            Self::Pooled2x2 { y, x, .. } => y * width + x,
        }
    }

    #[inline]
    fn energy(&self) -> f64 {
        match *self {
            Self::Full { energy, .. } | Self::Pooled2x2 { energy, .. } => energy,
        }
    }

    #[inline]
    fn is_protected(&self) -> bool {
        match *self {
            Self::Full { protected, .. } => protected,
            Self::Pooled2x2 { .. } => false,
        }
    }

    #[inline]
    fn coord_yx(&self) -> (f32, f32) {
        match *self {
            Self::Full { y, x, .. } => (y as f32, x as f32),
            Self::Pooled2x2 { y, x, .. } => (y as f32 + 0.5, x as f32 + 0.5),
        }
    }
}

/// Compress a single reference image's spatial latent grid `[height, width, patch_dim]` via
/// training-free Spatial-PCRG + 2×2 centroid pooling while preserving exact 2D RoPE coordinates.
///
/// Delegates to [`compress_spatial_ref_tokens_with_rgb_guide`] with `rgb_guide = None` (latent-
/// space relative L2 scoring).
pub fn compress_spatial_ref_tokens(
    latents_f32: &[f32],
    height: usize,
    width: usize,
    patch_dim: usize,
    roi_mask: Option<&[bool]>,
    cfg: &SpatialRefPruneConfig,
) -> Result<SpatialRefCompressResult> {
    compress_spatial_ref_tokens_with_rgb_guide(
        latents_f32,
        height,
        width,
        patch_dim,
        roi_mask,
        None,
        cfg,
    )
}

/// Compress a single reference image's spatial latent grid `[height, width, patch_dim]` via
/// training-free Spatial-PCRG + 2×2 centroid pooling while preserving exact 2D RoPE coordinates.
///
/// When `rgb_guide` is `Some(guide)`, patch detail energy, dominant border background detection,
/// and 2×2 homogeneity checks run in clean normalized sRGB space (using
/// `cfg.rgb_uniform_drop_threshold` / `cfg.rgb_pool_2x2_threshold`), separating flat studio
/// margins from fine foreground detail cleanly across all VAEs while emitting the exact post-VAE
/// 1×1 latent vectors and F64-averaged 2×2 pooled latent vectors.
///
/// # Layout
/// - `latents_f32`: contiguous `[height, width, patch_dim]` row-major `f32` patch vectors.
/// - `roi_mask`: optional `[height * width]` row-major mask marking foreground / face / region-of-
///   interest patches that MUST be kept 100% at full 1×1 resolution with exact integer `(y, x)`.
/// - `rgb_guide`: optional [`SpatialRgbGuide`] aligned to `[height, width]`.
pub fn compress_spatial_ref_tokens_with_rgb_guide(
    latents_f32: &[f32],
    height: usize,
    width: usize,
    patch_dim: usize,
    roi_mask: Option<&[bool]>,
    rgb_guide: Option<&SpatialRgbGuide>,
    cfg: &SpatialRefPruneConfig,
) -> Result<SpatialRefCompressResult> {
    if !cfg.uniform_drop_threshold.is_finite() || cfg.uniform_drop_threshold < 0.0 {
        return Err(Error::Config(format!(
            "SpatialRefPruneConfig.uniform_drop_threshold must be finite and >= 0.0, got {}",
            cfg.uniform_drop_threshold
        )));
    }
    if !cfg.pool_2x2_threshold.is_finite() || cfg.pool_2x2_threshold < 0.0 {
        return Err(Error::Config(format!(
            "SpatialRefPruneConfig.pool_2x2_threshold must be finite and >= 0.0, got {}",
            cfg.pool_2x2_threshold
        )));
    }
    if !cfg.rgb_uniform_drop_threshold.is_finite() || cfg.rgb_uniform_drop_threshold < 0.0 {
        return Err(Error::Config(format!(
            "SpatialRefPruneConfig.rgb_uniform_drop_threshold must be finite and >= 0.0, got {}",
            cfg.rgb_uniform_drop_threshold
        )));
    }
    if !cfg.rgb_pool_2x2_threshold.is_finite() || cfg.rgb_pool_2x2_threshold < 0.0 {
        return Err(Error::Config(format!(
            "SpatialRefPruneConfig.rgb_pool_2x2_threshold must be finite and >= 0.0, got {}",
            cfg.rgb_pool_2x2_threshold
        )));
    }
    if !cfg.min_keep_ratio.is_finite() || !(0.0..=1.0).contains(&cfg.min_keep_ratio) {
        return Err(Error::Config(format!(
            "SpatialRefPruneConfig.min_keep_ratio must be finite and in [0.0, 1.0], got {}",
            cfg.min_keep_ratio
        )));
    }
    if !cfg.max_keep_ratio.is_finite() || !(0.0..=1.0).contains(&cfg.max_keep_ratio) {
        return Err(Error::Config(format!(
            "SpatialRefPruneConfig.max_keep_ratio must be finite and in [0.0, 1.0], got {}",
            cfg.max_keep_ratio
        )));
    }
    if cfg.max_keep_ratio < cfg.min_keep_ratio {
        return Err(Error::Config(format!(
            "SpatialRefPruneConfig.max_keep_ratio ({}) must be >= min_keep_ratio ({})",
            cfg.max_keep_ratio, cfg.min_keep_ratio
        )));
    }
    if patch_dim == 0 {
        return Err(Error::Config(
            "patch_dim must be >= 1 for compress_spatial_ref_tokens".into(),
        ));
    }

    let total_tokens = height
        .checked_mul(width)
        .ok_or_else(|| Error::Config("height * width overflows usize".into()))?;
    let expected_floats = total_tokens
        .checked_mul(patch_dim)
        .ok_or_else(|| Error::Config("total_tokens * patch_dim overflows usize".into()))?;
    if latents_f32.len() != expected_floats {
        return Err(Error::Config(format!(
            "latents_f32 length {} != expected height({height}) * width({width}) * patch_dim({patch_dim}) = {expected_floats}",
            latents_f32.len()
        )));
    }
    if let Some(mask) = roi_mask
        && mask.len() != total_tokens
    {
        return Err(Error::Config(format!(
            "roi_mask length {} != total_tokens ({total_tokens})",
            mask.len()
        )));
    }
    if let Some(guide) = rgb_guide {
        if guide.height != height || guide.width != width {
            return Err(Error::Config(format!(
                "SpatialRgbGuide dims ({}x{}) != latent grid ({height}x{width})",
                guide.height, guide.width
            )));
        }
        if guide.mean_rgb.len() != total_tokens {
            return Err(Error::Config(format!(
                "SpatialRgbGuide.mean_rgb len {} != total_tokens ({total_tokens})",
                guide.mean_rgb.len()
            )));
        }
        if guide.intra_detail.len() != total_tokens {
            return Err(Error::Config(format!(
                "SpatialRgbGuide.intra_detail len {} != total_tokens ({total_tokens})",
                guide.intra_detail.len()
            )));
        }
        if let Some(ref alpha) = guide.mean_alpha
            && alpha.len() != total_tokens
        {
            return Err(Error::Config(format!(
                "SpatialRgbGuide.mean_alpha len {} != total_tokens ({total_tokens})",
                alpha.len()
            )));
        }
    }

    if total_tokens == 0 {
        return Ok(SpatialRefCompressResult {
            latents_f32: Vec::new(),
            coords_yx: Vec::new(),
            weights: Vec::new(),
            height,
            width,
            patch_dim,
            total_tokens: 0,
            kept_tokens: 0,
            full_res_tokens: 0,
            pooled_2x2_tokens: 0,
            dropped_uniform_tokens: 0,
            kept_ratio: 1.0,
        });
    }

    // 1. Detect non-finite patches (both latent vectors and optional RGB guide entries) and
    //    compute per-patch local gradient / detail energy.
    let mut non_finite = vec![false; total_tokens];
    for (idx, flag) in non_finite.iter_mut().enumerate() {
        let latent_bad = patch_slice(latents_f32, idx, patch_dim)
            .iter()
            .any(|v| !v.is_finite());
        let guide_bad = rgb_guide.is_some_and(|g| {
            let c = g.mean_rgb[idx];
            !c[0].is_finite()
                || !c[1].is_finite()
                || !c[2].is_finite()
                || !g.intra_detail[idx].is_finite()
                || g.mean_alpha.as_ref().is_some_and(|a| !a[idx].is_finite())
        });
        if latent_bad || guide_bad {
            *flag = true;
        }
    }

    let mut energy = vec![0.0_f64; total_tokens];
    match rgb_guide {
        Some(guide) => {
            for y in 0..height {
                for x in 0..width {
                    let idx = y * width + x;
                    if non_finite[idx] {
                        energy[idx] = f64::INFINITY;
                        continue;
                    }
                    let mut max_d = f64::from(guide.intra_detail[idx]).max(0.0);
                    if y > 0 {
                        max_d = max_d.max(guide_patch_dist(guide, idx, idx - width));
                    }
                    if y + 1 < height {
                        max_d = max_d.max(guide_patch_dist(guide, idx, idx + width));
                    }
                    if x > 0 {
                        max_d = max_d.max(guide_patch_dist(guide, idx, idx - 1));
                    }
                    if x + 1 < width {
                        max_d = max_d.max(guide_patch_dist(guide, idx, idx + 1));
                    }
                    energy[idx] = max_d;
                }
            }
        }
        None => {
            for y in 0..height {
                for x in 0..width {
                    let idx = y * width + x;
                    if non_finite[idx] {
                        energy[idx] = f64::INFINITY;
                        continue;
                    }
                    let cur = patch_slice(latents_f32, idx, patch_dim);
                    let mut max_d = 0.0_f64;
                    if y > 0 {
                        max_d = max_d.max(symmetric_rel_l2(
                            cur,
                            patch_slice(latents_f32, idx - width, patch_dim),
                        ));
                    }
                    if y + 1 < height {
                        max_d = max_d.max(symmetric_rel_l2(
                            cur,
                            patch_slice(latents_f32, idx + width, patch_dim),
                        ));
                    }
                    if x > 0 {
                        max_d = max_d.max(symmetric_rel_l2(
                            cur,
                            patch_slice(latents_f32, idx - 1, patch_dim),
                        ));
                    }
                    if x + 1 < width {
                        max_d = max_d.max(symmetric_rel_l2(
                            cur,
                            patch_slice(latents_f32, idx + 1, patch_dim),
                        ));
                    }
                    energy[idx] = max_d;
                }
            }
        }
    }

    let (uniform_thresh, pool_thresh) = match rgb_guide {
        Some(_) => (
            f64::from(cfg.rgb_uniform_drop_threshold),
            f64::from(cfg.rgb_pool_2x2_threshold),
        ),
        None => (
            f64::from(cfg.uniform_drop_threshold),
            f64::from(cfg.pool_2x2_threshold),
        ),
    };

    // 2. Detect dominant border background prototype for blank/uniform margin dropping.
    let bg_proto = detect_border_background_prototype(
        latents_f32,
        rgb_guide,
        height,
        width,
        patch_dim,
        &energy,
        &non_finite,
        roi_mask,
        uniform_thresh,
    );

    // 3. Classify every patch into ProtectedFull / DetailFull / UniformDropped / SmoothCandidate.
    //    `UniformDropped` is determined strictly via 4-connected BFS flood-fill starting from
    //    border cells matching `bg_proto`, so disconnected interior regions of the same color
    //    (e.g. a white shirt on a white character sheet) are NEVER dropped!
    let mut classes = vec![CellClass::SmoothCandidate; total_tokens];
    let mut matches_bg = vec![false; total_tokens];
    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            let is_roi = roi_mask.is_some_and(|m| m[idx]);
            if is_roi || non_finite[idx] {
                classes[idx] = CellClass::ProtectedFull;
                continue;
            }
            let e = energy[idx];
            let is_detail = (pool_thresh > 0.0 && e > pool_thresh)
                || (pool_thresh == 0.0 && uniform_thresh > 0.0 && e > uniform_thresh);
            if is_detail {
                classes[idx] = CellClass::DetailFull;
                continue;
            }
            if let Some(ref bg) = bg_proto
                && e <= uniform_thresh
            {
                let bg_d = match (bg, rgb_guide) {
                    (BorderBgPrototype::Rgb { rgb, alpha }, Some(guide)) => {
                        let d = rgb_color_dist(guide.mean_rgb[idx], *rgb);
                        if let (Some(a_proto), Some(a_vec)) = (*alpha, guide.mean_alpha.as_deref()) {
                            let av = a_vec[idx];
                            if !av.is_finite() {
                                f64::INFINITY
                            } else {
                                d.max((f64::from(av) - f64::from(a_proto)).abs())
                            }
                        } else {
                            d
                        }
                    }
                    (BorderBgPrototype::Latent(bg_vec), None) => {
                        symmetric_rel_l2(patch_slice(latents_f32, idx, patch_dim), bg_vec)
                    }
                    _ => f64::INFINITY,
                };
                if bg_d <= uniform_thresh {
                    matches_bg[idx] = true;
                }
            }
        }
    }

    let mut border_connected_bg = vec![false; total_tokens];
    if bg_proto.is_some() {
        let mut queue = VecDeque::new();
        for y in 0..height {
            for x in 0..width {
                if !is_border_cell(y, x, height, width) {
                    continue;
                }
                let idx = y * width + x;
                if matches_bg[idx] && !border_connected_bg[idx] {
                    border_connected_bg[idx] = true;
                    queue.push_back((y, x));
                }
            }
        }
        while let Some((cy, cx)) = queue.pop_front() {
            let neighbors = [
                (cy > 0).then(|| (cy - 1, cx)),
                (cy + 1 < height).then(|| (cy + 1, cx)),
                (cx > 0).then(|| (cy, cx - 1)),
                (cx + 1 < width).then(|| (cy, cx + 1)),
            ];
            for (ny, nx) in neighbors.into_iter().flatten() {
                let n_idx = ny * width + nx;
                if matches_bg[n_idx] && !border_connected_bg[n_idx] {
                    border_connected_bg[n_idx] = true;
                    queue.push_back((ny, nx));
                }
            }
        }
    }

    let mut dropped_uniform_candidates: Vec<(usize, f64)> = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            if !border_connected_bg[idx] {
                continue;
            }
            if is_border_anchor(y, x, height, width, cfg.border_anchor_stride) {
                classes[idx] = CellClass::ProtectedFull;
            } else {
                classes[idx] = CellClass::UniformDropped;
                dropped_uniform_candidates.push((idx, energy[idx]));
            }
        }
    }

    // 4. Form 2×2 centroid pooled tokens over eligible smooth non-uniform 2×2 blocks.
    let mut consumed = vec![false; total_tokens];
    let mut emitted: Vec<EmittedToken> = Vec::new();

    if pool_thresh > 0.0 {
        for by in 0..(height / 2) {
            let y0 = by * 2;
            for bx in 0..(width / 2) {
                let x0 = bx * 2;
                let c00 = y0 * width + x0;
                let c01 = c00 + 1;
                let c10 = c00 + width;
                let c11 = c10 + 1;
                let cells = [c00, c01, c10, c11];
                if !cells.iter().all(|&c| classes[c] == CellClass::SmoothCandidate) {
                    continue;
                }
                let mut max_pair = 0.0_f64;
                'pairs: for i in 0..4 {
                    for j in (i + 1)..4 {
                        let d = match rgb_guide {
                            Some(guide) => guide_patch_dist(guide, cells[i], cells[j]),
                            None => symmetric_rel_l2(
                                patch_slice(latents_f32, cells[i], patch_dim),
                                patch_slice(latents_f32, cells[j], patch_dim),
                            ),
                        };
                        max_pair = max_pair.max(d);
                        if max_pair > pool_thresh {
                            break 'pairs;
                        }
                    }
                }
                if max_pair <= pool_thresh {
                    for &c in &cells {
                        consumed[c] = true;
                    }
                    let blk_energy = cells
                        .iter()
                        .map(|&c| energy[c])
                        .fold(0.0_f64, f64::max);
                    emitted.push(EmittedToken::Pooled2x2 {
                        y: y0,
                        x: x0,
                        cells,
                        energy: blk_energy,
                    });
                }
            }
        }
    }

    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            if consumed[idx] || classes[idx] == CellClass::UniformDropped {
                continue;
            }
            emitted.push(EmittedToken::Full {
                idx,
                y,
                x,
                energy: energy[idx],
                protected: classes[idx] == CellClass::ProtectedFull,
            });
        }
    }

    // 5. Enforce deterministic `max_keep_ratio` and `min_keep_ratio` bounds.
    let min_keep = ratio_to_count(total_tokens, cfg.min_keep_ratio);
    let max_keep = ratio_to_count(total_tokens, cfg.max_keep_ratio).max(min_keep);
    let mut dropped_uniform_tokens = dropped_uniform_candidates.len();

    if emitted.len() > max_keep {
        // Phase 5a (zero-hole compaction): greedily 2×2-pool remaining lowest-delta aligned 2×2
        // blocks of non-protected 1×1 tokens first (saving 3 tokens per merge with zero holes!)
        // before ever dropping tokens under `max_keep_ratio`.
        let mut full_pos: Vec<Option<usize>> = vec![None; total_tokens];
        for (pos, tok) in emitted.iter().enumerate() {
            if let EmittedToken::Full {
                idx,
                protected: false,
                ..
            } = *tok
            {
                full_pos[idx] = Some(pos);
            }
        }
        struct MergeBlockCandidate {
            max_pair: f64,
            blk_energy: f64,
            key: usize,
            y0: usize,
            x0: usize,
            cells: [usize; 4],
        }
        let mut merge_candidates: Vec<MergeBlockCandidate> = Vec::new();
        for by in 0..(height / 2) {
            let y0 = by * 2;
            for bx in 0..(width / 2) {
                let x0 = bx * 2;
                let c00 = y0 * width + x0;
                let cells = [c00, c00 + 1, c00 + width, c00 + width + 1];
                if !cells.iter().all(|&c| full_pos[c].is_some()) {
                    continue;
                }
                let mut max_pair = 0.0_f64;
                for i in 0..4 {
                    for j in (i + 1)..4 {
                        let d = match rgb_guide {
                            Some(guide) => guide_patch_dist(guide, cells[i], cells[j]),
                            None => symmetric_rel_l2(
                                patch_slice(latents_f32, cells[i], patch_dim),
                                patch_slice(latents_f32, cells[j], patch_dim),
                            ),
                        };
                        max_pair = max_pair.max(d);
                    }
                }
                if let Some(guide) = rgb_guide {
                    // Prevent fine-textured blocks whose 4 patch means happen to match (e.g.
                    // hair/text/plaid) from being pooled ahead of smooth gradients under
                    // `max_keep_ratio < 1.0`.
                    for &c in &cells {
                        max_pair = max_pair.max(f64::from(guide.intra_detail[c]).max(0.0));
                    }
                }
                if !max_pair.is_finite() {
                    continue;
                }
                let blk_energy = cells
                    .iter()
                    .map(|&c| energy[c])
                    .fold(0.0_f64, f64::max);
                merge_candidates.push(MergeBlockCandidate {
                    max_pair,
                    blk_energy,
                    key: c00,
                    y0,
                    x0,
                    cells,
                });
            }
        }
        merge_candidates.sort_by(|a, b| {
            a.max_pair
                .total_cmp(&b.max_pair)
                .then_with(|| a.blk_energy.total_cmp(&b.blk_energy))
                .then_with(|| b.key.cmp(&a.key))
        });

        let mut merged_flags = vec![false; emitted.len()];
        let mut newly_pooled: Vec<EmittedToken> = Vec::new();
        let mut cur_kept = emitted.len();
        for cand in &merge_candidates {
            if cur_kept <= max_keep || cur_kept.saturating_sub(3) < min_keep {
                break;
            }
            for c in cand.cells {
                if let Some(pos) = full_pos[c] {
                    merged_flags[pos] = true;
                }
            }
            newly_pooled.push(EmittedToken::Pooled2x2 {
                y: cand.y0,
                x: cand.x0,
                cells: cand.cells,
                energy: cand.blk_energy,
            });
            cur_kept -= 3;
        }
        if !newly_pooled.is_empty() {
            let mut m_idx = 0usize;
            emitted.retain(|_| {
                let keep = !merged_flags[m_idx];
                m_idx += 1;
                keep
            });
            emitted.extend(newly_pooled);
        }
    }

    if emitted.len() > max_keep {
        // Phase 5b (fallback): only after zero-hole 2×2 pooling is exhausted, drop lowest-energy
        // non-protected tokens (descending row-major key tie-break preserves earlier tokens).
        let mut droppable: Vec<(usize, f64, usize)> = emitted
            .iter()
            .enumerate()
            .filter_map(|(pos, tok)| {
                (!tok.is_protected()).then_some((pos, tok.energy(), tok.row_major_key(width)))
            })
            .collect();
        droppable.sort_by(|&(_, ea, ka), &(_, eb, kb)| {
            ea.total_cmp(&eb).then_with(|| kb.cmp(&ka))
        });
        let drop_n = (emitted.len() - max_keep).min(droppable.len());
        let mut drop_flags = vec![false; emitted.len()];
        for &(pos, _, _) in &droppable[..drop_n] {
            drop_flags[pos] = true;
            dropped_uniform_tokens += match emitted[pos] {
                EmittedToken::Full { .. } => 1,
                EmittedToken::Pooled2x2 { .. } => 4,
            };
        }
        let mut keep_idx = 0usize;
        emitted.retain(|_| {
            let keep = !drop_flags[keep_idx];
            keep_idx += 1;
            keep
        });
    }

    if emitted.len() < min_keep && !dropped_uniform_candidates.is_empty() {
        // Highest energy first; deterministic ascending row-major index tie-break.
        dropped_uniform_candidates.sort_by(|&(idx_a, ea), &(idx_b, eb)| {
            eb.total_cmp(&ea).then_with(|| idx_a.cmp(&idx_b))
        });
        let need = (min_keep - emitted.len()).min(dropped_uniform_candidates.len());
        for &(idx, e) in &dropped_uniform_candidates[..need] {
            emitted.push(EmittedToken::Full {
                idx,
                y: idx / width,
                x: idx % width,
                energy: e,
                protected: false,
            });
            dropped_uniform_tokens -= 1;
        }
    }

    if emitted.len() < min_keep {
        // Still below `min_keep` due to 2×2 pooling: un-pool highest-energy 2×2 blocks first
        // with deterministic ascending row-major tie-break.
        let mut pooled_positions: Vec<(usize, f64, usize)> = emitted
            .iter()
            .enumerate()
            .filter_map(|(pos, tok)| match *tok {
                EmittedToken::Pooled2x2 { y, x, energy: e, .. } => {
                    Some((pos, e, y * width + x))
                }
                EmittedToken::Full { .. } => None,
            })
            .collect();
        pooled_positions.sort_by(|&(_, ea, ka), &(_, eb, kb)| {
            eb.total_cmp(&ea).then_with(|| ka.cmp(&kb))
        });

        let mut replace_flags = vec![false; emitted.len()];
        let mut promoted_full: Vec<EmittedToken> = Vec::new();
        let mut cur_kept = emitted.len();
        for &(pos, _, _) in &pooled_positions {
            if cur_kept >= min_keep {
                break;
            }
            let EmittedToken::Pooled2x2 { cells, .. } = emitted[pos] else {
                continue;
            };
            replace_flags[pos] = true;
            if cur_kept + 3 <= max_keep {
                for c in cells {
                    promoted_full.push(EmittedToken::Full {
                        idx: c,
                        y: c / width,
                        x: c % width,
                        energy: energy[c],
                        protected: false,
                    });
                }
                cur_kept += 3;
            } else {
                let mut sorted_cells: Vec<(usize, f64)> =
                    cells.into_iter().map(|c| (c, energy[c])).collect();
                sorted_cells.sort_by(|&(ia, ea), &(ib, eb)| {
                    eb.total_cmp(&ea).then_with(|| ia.cmp(&ib))
                });
                let take_n = (min_keep - (cur_kept - 1)).clamp(1, 4);
                for &(c, e) in &sorted_cells[..take_n] {
                    promoted_full.push(EmittedToken::Full {
                        idx: c,
                        y: c / width,
                        x: c % width,
                        energy: e,
                        protected: false,
                    });
                }
                dropped_uniform_tokens += 4 - take_n;
                cur_kept = cur_kept - 1 + take_n;
            }
        }
        let mut r_idx = 0usize;
        emitted.retain(|_| {
            let keep = !replace_flags[r_idx];
            r_idx += 1;
            keep
        });
        emitted.extend(promoted_full);
    }

    // 6. Sort deterministically in row-major `(y, x)` order and pack contiguous output arrays.
    emitted.sort_by(|a, b| {
        let (ay, ax) = a.coord_yx();
        let (by, bx) = b.coord_yx();
        ay.total_cmp(&by).then_with(|| ax.total_cmp(&bx))
    });

    let kept_tokens = emitted.len();
    let mut out_latents = Vec::with_capacity(kept_tokens * patch_dim);
    let mut coords_yx = Vec::with_capacity(kept_tokens);
    let mut weights = Vec::with_capacity(kept_tokens);
    let mut full_res_tokens = 0usize;
    let mut pooled_2x2_tokens = 0usize;

    for tok in &emitted {
        match *tok {
            EmittedToken::Full { idx, y, x, .. } => {
                out_latents.extend_from_slice(patch_slice(latents_f32, idx, patch_dim));
                coords_yx.push((y as f32, x as f32));
                weights.push(1);
                full_res_tokens += 1;
            }
            EmittedToken::Pooled2x2 { y, x, cells, .. } => {
                let p0 = patch_slice(latents_f32, cells[0], patch_dim);
                let p1 = patch_slice(latents_f32, cells[1], patch_dim);
                let p2 = patch_slice(latents_f32, cells[2], patch_dim);
                let p3 = patch_slice(latents_f32, cells[3], patch_dim);
                for d in 0..patch_dim {
                    let avg = (f64::from(p0[d])
                        + f64::from(p1[d])
                        + f64::from(p2[d])
                        + f64::from(p3[d]))
                        * 0.25;
                    out_latents.push(avg as f32);
                }
                coords_yx.push((y as f32 + 0.5, x as f32 + 0.5));
                weights.push(4);
                pooled_2x2_tokens += 1;
            }
        }
    }

    debug_assert_eq!(kept_tokens, full_res_tokens + pooled_2x2_tokens);
    debug_assert_eq!(
        full_res_tokens + 4 * pooled_2x2_tokens + dropped_uniform_tokens,
        total_tokens
    );

    let kept_ratio = (kept_tokens as f64 / total_tokens as f64) as f32;
    Ok(SpatialRefCompressResult {
        latents_f32: out_latents,
        coords_yx,
        weights,
        height,
        width,
        patch_dim,
        total_tokens,
        kept_tokens,
        full_res_tokens,
        pooled_2x2_tokens,
        dropped_uniform_tokens,
        kept_ratio,
    })
}

/// Configuration for targeted post-VAE border-connected pure-white studio-margin token pruning
/// on character references (`cr-677`).
///
/// Unlike general [`SpatialRefPruneConfig`], this pruner:
/// - Activates ONLY on pure-white studio-backed sheets where at least
///   [`Self::min_border_white_fraction`] (default `25%`) of patches are 4-connected to the outer
///   image border with near-pure-white RGB and low intra-patch texture — leaving normal outdoor,
///   room, and colored-wall scenes (`PR #6025`) 100% untouched.
/// - Never touches interior white clothing/teeth/eyes (isolated from the outer border by the
///   subject outline), nor white clothing that runs out at the bottom edge.
/// - Preserves a full 8-connected safety halo ([`Self::halo_radius`], default `1` = `3×3`) around
///   every foreground patch at exact 1×1 integer `(y, x)` RoPE coordinates (no 2×2 pooling).
/// - Defaults to `border_anchor_stride = 0` so no blank pure-white border ring survives to bias
///   attention toward white backgrounds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WhiteMarginPruneConfig {
    /// Minimum per-patch mean RGB channel (`min(R, G, B)` on `[0, 255]`) for a candidate
    /// flat-white margin patch (default `240`).
    pub min_channel_u8: u8,
    /// Minimum per-patch mean RGB brightness (`(R + G + B) / 3` on `[0, 255]`) for a candidate
    /// flat-white margin patch (default `242`).
    pub min_mean_u8: u8,
    /// Maximum per-patch RGB channel spread (`max(R, G, B) - min(R, G, B)` on `[0, 255]`) so
    /// tinted walls, pale skies, and warm/cool surfaces are rejected (default `12`).
    pub max_channel_spread_u8: u8,
    /// Maximum normalized intra-patch detail energy (`SpatialRgbGuide.intra_detail`) allowed for
    /// a candidate flat-white margin patch (default `0.02`).
    pub max_intra_detail: f32,
    /// Minimum fraction of total patches in `[0.0, 1.0]` that must be 4-connected border-white
    /// before pruning activates (default `0.25`).
    pub min_border_white_fraction: f32,
    /// 8-connected dilation radius around every non-border-white patch (default `1` = `3×3`
    /// safety halo preserving fine hair strands, pale skin rims, and light clothing outlines).
    pub halo_radius: usize,
    /// Sparse perimeter anchor stride (`0` disables blank-white border anchors; default `0`).
    pub border_anchor_stride: usize,
}

impl Default for WhiteMarginPruneConfig {
    fn default() -> Self {
        Self {
            min_channel_u8: 240,
            min_mean_u8: 242,
            max_channel_spread_u8: 12,
            max_intra_detail: 0.02,
            min_border_white_fraction: 0.25,
            halo_radius: 1,
            border_anchor_stride: 0,
        }
    }
}

impl WhiteMarginPruneConfig {
    /// Resolve the default character-reference white-margin pruning policy for an
    /// [`crate::adapter::InferenceProfile`]:
    /// - `Exact`: `None` (exact unpruned baseline control).
    /// - `Quality`, `Fast`, `Aggressive`: `Some(Self::default())` (activates strictly on
    ///   pure-white studio sheets with `>= 25%` border-connected white margin; normal scenes are
    ///   100% untouched).
    pub fn for_profile(profile: crate::adapter::InferenceProfile) -> Option<Self> {
        use crate::adapter::InferenceProfile;
        match profile {
            InferenceProfile::Exact => None,
            InferenceProfile::Quality
            | InferenceProfile::Fast
            | InferenceProfile::Aggressive => Some(Self::default()),
        }
    }
}

/// Output of [`prune_white_margin_tokens_guide`] and [`prune_white_margin_tokens_rgb`].
///
/// Exact invariants:
/// - `total_tokens == height * width`
/// - `kept_mask.len() == total_tokens`
/// - `kept_coords_yx.len() == kept_tokens`
/// - `kept_tokens + dropped_tokens == total_tokens`
/// - When `!activated`, `kept_tokens == total_tokens` and `dropped_tokens == 0`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WhiteMarginPruneResult {
    /// DiT patch grid height (`grid_h`).
    pub height: usize,
    /// DiT patch grid width (`grid_w`).
    pub width: usize,
    /// Total patches (`height * width`).
    pub total_tokens: usize,
    /// Number of 4-connected border-white patches detected before safety-halo dilation.
    pub border_white_tokens: usize,
    /// Row-major keep mask (`true` = retain patch at exact 1×1 integer RoPE `(y, x)`).
    pub kept_mask: Vec<bool>,
    /// Exact integer `(y as f32, x as f32)` RoPE coordinates of every kept token in row-major order.
    pub kept_coords_yx: Vec<(f32, f32)>,
    /// Number of kept tokens.
    pub kept_tokens: usize,
    /// Number of dropped border-connected white-margin tokens.
    pub dropped_tokens: usize,
    /// `true` iff the pure-white sheet detector triggered and strictly pruned `>= 1` token.
    pub activated: bool,
}

impl WhiteMarginPruneResult {
    /// Fraction of total patches classified as 4-connected border-white (`0.0` if empty).
    #[inline]
    pub fn border_white_fraction(&self) -> f32 {
        if self.total_tokens == 0 {
            0.0
        } else {
            (self.border_white_tokens as f64 / self.total_tokens as f64) as f32
        }
    }

    /// Fraction of total patches dropped (`0.0` if empty or not activated).
    #[inline]
    pub fn dropped_fraction(&self) -> f32 {
        if self.total_tokens == 0 {
            0.0
        } else {
            (self.dropped_tokens as f64 / self.total_tokens as f64) as f32
        }
    }

    /// Flat row-major patch indices (`y * width + x`) of all kept tokens.
    pub fn kept_indices(&self) -> Vec<usize> {
        self.kept_mask
            .iter()
            .enumerate()
            .filter_map(|(i, &k)| k.then_some(i))
            .collect()
    }

    /// Compact a contiguous `[height * width, patch_dim]` row-major latent slice down to the
    /// `[kept_tokens, patch_dim]` rows retained by [`Self::kept_mask`] without altering kept values.
    pub fn filter_patch_rows(&self, patched: &[f32], patch_dim: usize) -> Result<Vec<f32>> {
        if patch_dim == 0 {
            return Err(Error::Config(
                "WhiteMarginPruneResult::filter_patch_rows requires patch_dim >= 1".into(),
            ));
        }
        let expected = self
            .total_tokens
            .checked_mul(patch_dim)
            .ok_or_else(|| Error::Config("filter_patch_rows total_tokens * patch_dim overflow".into()))?;
        if patched.len() != expected {
            return Err(Error::Config(format!(
                "filter_patch_rows len {} != expected total_tokens({}) * patch_dim({patch_dim}) = {expected}",
                patched.len(),
                self.total_tokens
            )));
        }
        let mut out = Vec::with_capacity(self.kept_tokens * patch_dim);
        for (idx, &keep) in self.kept_mask.iter().enumerate() {
            if keep {
                let off = idx * patch_dim;
                out.extend_from_slice(&patched[off..off + patch_dim]);
            }
        }
        Ok(out)
    }
}

/// Detect and prune border-connected flat-white studio margins on a precomputed
/// [`SpatialRgbGuide`] while keeping 100% of foreground patches, interior white clothing, and an
/// 8-connected safety halo at exact original integer `(y, x)` RoPE coordinates (`cr-677`).
pub fn prune_white_margin_tokens_guide(
    guide: &SpatialRgbGuide,
    cfg: &WhiteMarginPruneConfig,
) -> Result<WhiteMarginPruneResult> {
    if !cfg.max_intra_detail.is_finite() || cfg.max_intra_detail < 0.0 {
        return Err(Error::Config(format!(
            "WhiteMarginPruneConfig.max_intra_detail must be finite and >= 0.0, got {}",
            cfg.max_intra_detail
        )));
    }
    if !cfg.min_border_white_fraction.is_finite()
        || !(0.0..=1.0).contains(&cfg.min_border_white_fraction)
    {
        return Err(Error::Config(format!(
            "WhiteMarginPruneConfig.min_border_white_fraction must be finite and in [0.0, 1.0], got {}",
            cfg.min_border_white_fraction
        )));
    }
    let height = guide.height;
    let width = guide.width;
    let total_tokens = height
        .checked_mul(width)
        .ok_or_else(|| Error::Config("SpatialRgbGuide height * width overflows usize".into()))?;
    if guide.mean_rgb.len() != total_tokens || guide.intra_detail.len() != total_tokens {
        return Err(Error::Config(format!(
            "SpatialRgbGuide lengths ({}/{}) != height({height}) * width({width}) = {total_tokens}",
            guide.mean_rgb.len(),
            guide.intra_detail.len()
        )));
    }
    if let Some(ref alpha) = guide.mean_alpha
        && alpha.len() != total_tokens
    {
        return Err(Error::Config(format!(
            "SpatialRgbGuide.mean_alpha len ({}) != total_tokens ({total_tokens})",
            alpha.len()
        )));
    }

    let make_unpruned = |border_white_tokens: usize| -> WhiteMarginPruneResult {
        let mut kept_coords_yx = Vec::with_capacity(total_tokens);
        for y in 0..height {
            for x in 0..width {
                kept_coords_yx.push((y as f32, x as f32));
            }
        }
        WhiteMarginPruneResult {
            height,
            width,
            total_tokens,
            border_white_tokens,
            kept_mask: vec![true; total_tokens],
            kept_coords_yx,
            kept_tokens: total_tokens,
            dropped_tokens: 0,
            activated: false,
        }
    };

    if total_tokens == 0 {
        return Ok(make_unpruned(0));
    }

    // 1. Classify candidate flat-white patches strictly in normalized sRGB + intra-patch detail.
    const WHITE_EPS: f32 = 1e-5;
    let min_ch_thresh = f32::from(cfg.min_channel_u8) / 255.0 - WHITE_EPS;
    let min_mean_thresh = f32::from(cfg.min_mean_u8) / 255.0 - WHITE_EPS;
    let max_spread_thresh = f32::from(cfg.max_channel_spread_u8) / 255.0 + WHITE_EPS;

    let mut candidate_white = vec![false; total_tokens];
    for idx in 0..total_tokens {
        let [r, g, b] = guide.mean_rgb[idx];
        let intra = guide.intra_detail[idx];
        if !r.is_finite() || !g.is_finite() || !b.is_finite() || !intra.is_finite() {
            continue;
        }
        if let Some(ref alpha) = guide.mean_alpha {
            let a = alpha[idx];
            if !a.is_finite() || a < 0.98 {
                continue;
            }
        }
        let min_ch = r.min(g).min(b);
        let max_ch = r.max(g).max(b);
        let mean_ch = (r + g + b) / 3.0;
        if min_ch >= min_ch_thresh
            && mean_ch >= min_mean_thresh
            && (max_ch - min_ch) <= max_spread_thresh
            && intra < cfg.max_intra_detail
        {
            candidate_white[idx] = true;
        }
    }

    // 2. Every 4-connected white region that touches the picture's edge is margin, so white clothing, teeth, hats or eyes inside a visible
    //    outline aren't. Nor is a region that reaches the bottom edge and no edge of the upper half: that's white clothes running out of
    //    the picture. The margin round a person reaches the upper half, or in a lower row of portraits ends at the shoulders.
    let mut border_white = vec![false; total_tokens];
    let mut border_white_tokens = 0;
    let mut seen = vec![false; total_tokens];
    for start in 0..total_tokens {
        if seen[start] || !candidate_white[start] || !is_border_cell(start / width, start % width, height, width) {
            continue;
        }
        seen[start] = true;
        let mut region = vec![start];
        let (mut upper, mut bottom) = (false, false);
        let mut next = 0;
        while let Some(&idx) = region.get(next) {
            next += 1;
            let (y, x) = (idx / width, idx % width);
            upper |= y < height.div_ceil(2) && is_border_cell(y, x, height, width);
            bottom |= y + 1 == height;
            let neighbors = [
                (y > 0).then(|| idx - width),
                (y + 1 < height).then(|| idx + width),
                (x > 0).then(|| idx - 1),
                (x + 1 < width).then(|| idx + 1),
            ];
            for n_idx in neighbors.into_iter().flatten() {
                if candidate_white[n_idx] && !seen[n_idx] {
                    seen[n_idx] = true;
                    region.push(n_idx);
                }
            }
        }
        if upper || !bottom {
            border_white_tokens += region.len();
            for idx in region {
                border_white[idx] = true;
            }
        }
    }

    // 3. Require sufficient border-connected white studio coverage AND non-empty foreground.
    let border_white_frac = (border_white_tokens as f64) / (total_tokens as f64);
    if border_white_frac < f64::from(cfg.min_border_white_fraction)
        || border_white_tokens == total_tokens
    {
        return Ok(make_unpruned(border_white_tokens));
    }

    // 4. Dilate the foreground (`!border_white`) by an 8-connected safety halo (`3×3` when
    //    `halo_radius == 1`) so fine hair strands, pale skin rims, and light clothing outlines
    //    keep 100% intact neighboring context.
    let mut kept_mask = vec![false; total_tokens];
    let r = cfg.halo_radius;
    for y in 0..height {
        for x in 0..width {
            if !border_white[y * width + x] {
                let y0 = y.saturating_sub(r);
                let y1 = y.saturating_add(r).min(height - 1);
                let x0 = x.saturating_sub(r);
                let x1 = x.saturating_add(r).min(width - 1);
                for ny in y0..=y1 {
                    let row = ny * width;
                    for nx in x0..=x1 {
                        kept_mask[row + nx] = true;
                    }
                }
            }
        }
    }
    if cfg.border_anchor_stride > 0 {
        for y in 0..height {
            for x in 0..width {
                if is_border_anchor(y, x, height, width, cfg.border_anchor_stride) {
                    kept_mask[y * width + x] = true;
                }
            }
        }
    }

    let mut kept_coords_yx = Vec::with_capacity(total_tokens);
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            if kept_mask[row + x] {
                kept_coords_yx.push((y as f32, x as f32));
            }
        }
    }
    let kept_tokens = kept_coords_yx.len();
    let dropped_tokens = total_tokens - kept_tokens;
    let activated = dropped_tokens > 0 && kept_tokens > 0;
    if !activated {
        return Ok(make_unpruned(border_white_tokens));
    }
    Ok(WhiteMarginPruneResult {
        height,
        width,
        total_tokens,
        border_white_tokens,
        kept_mask,
        kept_coords_yx,
        kept_tokens,
        dropped_tokens,
        activated: true,
    })
}

/// Detect and prune border-connected flat-white studio margins directly from packed RGB8 pixels
/// mapped onto a `(grid_h, grid_w)` DiT patch grid (`cr-677`).
pub fn prune_white_margin_tokens_rgb(
    rgb: &[u8],
    img_w: usize,
    img_h: usize,
    grid_h: usize,
    grid_w: usize,
    cfg: &WhiteMarginPruneConfig,
) -> Result<WhiteMarginPruneResult> {
    let guide = SpatialRgbGuide::from_rgb8(rgb, img_w, img_h, grid_h, grid_w)?;
    prune_white_margin_tokens_guide(&guide, cfg)
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    fn make_grid(
        height: usize,
        width: usize,
        patch_dim: usize,
        mut f: impl FnMut(usize, usize, usize) -> f32,
    ) -> Vec<f32> {
        let mut out = Vec::with_capacity(height * width * patch_dim);
        for y in 0..height {
            for x in 0..width {
                for d in 0..patch_dim {
                    out.push(f(y, x, d));
                }
            }
        }
        out
    }

    fn assert_conservation(res: &SpatialRefCompressResult) {
        assert_eq!(res.kept_tokens, res.full_res_tokens + res.pooled_2x2_tokens);
        assert_eq!(
            res.full_res_tokens + 4 * res.pooled_2x2_tokens + res.dropped_uniform_tokens,
            res.total_tokens
        );
        assert_eq!(res.latents_f32.len(), res.kept_tokens * res.patch_dim);
        assert_eq!(res.coords_yx.len(), res.kept_tokens);
        assert_eq!(res.weights.len(), res.kept_tokens);
        let weight_sum: usize = res.weights.iter().map(|&w| w as usize).sum();
        assert_eq!(weight_sum + res.dropped_uniform_tokens, res.total_tokens);
    }

    #[test]
    fn character_sheet_white_canvas_drops_over_half_and_preserves_all_sharp_foreground() {
        // 24×24 = 576 patches: outer blank white studio canvas (~75% area) + sharp central
        // 12×12 face/figure (`y in 6..18, x in 6..18`, 144 patches = 25% area) with high-frequency
        // spatial detail (eyes, contours, wardrobe seams).
        let (h, w, dim) = (24usize, 24usize, 8usize);
        let is_fg = |y: usize, x: usize| (6..18).contains(&y) && (6..18).contains(&x);
        let latents = make_grid(h, w, dim, |y, x, d| {
            if is_fg(y, x) {
                // Alternating high-frequency detail pattern so every foreground patch has strong
                // local neighbor gradient energy.
                let sign = if (y + x + d).is_multiple_of(2) {
                    1.0
                } else {
                    -1.0
                };
                sign * (1.2 + 0.1 * ((y * 3 + x * 5 + d) % 7) as f32)
            } else {
                // Uniform studio white canvas with tiny VAE ripple (< 0.01 relative L2).
                2.0 + 0.005 * (((y + x + d) % 3) as f32 - 1.0)
            }
        });

        let cfg = SpatialRefPruneConfig {
            uniform_drop_threshold: 0.08,
            pool_2x2_threshold: 0.16,
            min_keep_ratio: 0.25,
            max_keep_ratio: 1.0,
            border_anchor_stride: 8,
            ..SpatialRefPruneConfig::default()
        };
        let res = compress_spatial_ref_tokens(&latents, h, w, dim, None, &cfg).unwrap();
        assert_conservation(&res);

        // Must drop >= 50% of input tokens!
        assert!(
            res.kept_ratio <= 0.50,
            "expected >=50% token reduction on white-canvas sheet, got kept_ratio={}",
            res.kept_ratio
        );
        assert!(res.dropped_uniform_tokens >= h * w / 2);

        // 100% of sharp foreground patches MUST be kept at exact integer (y, x) with weight == 1
        // and unmodified latent values!
        let mut kept_full: HashSet<(usize, usize)> = HashSet::new();
        for (i, (&(cy, cx), &wt)) in res.coords_yx.iter().zip(&res.weights).enumerate() {
            if wt == 1 {
                let (yi, xi) = (cy as usize, cx as usize);
                assert_eq!(cy, yi as f32);
                assert_eq!(cx, xi as f32);
                let orig = &latents[(yi * w + xi) * dim..(yi * w + xi + 1) * dim];
                let got = &res.latents_f32[i * dim..(i + 1) * dim];
                assert_eq!(got, orig);
                kept_full.insert((yi, xi));
            }
        }
        for y in 6..18 {
            for x in 6..18 {
                assert!(
                    kept_full.contains(&(y, x)),
                    "foreground detail patch ({y}, {x}) was lost!"
                );
            }
        }
        // Corners MUST be preserved as sparse perimeter anchors.
        for corner in [(0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1)] {
            assert!(
                kept_full.contains(&corner),
                "perimeter anchor corner {corner:?} must be retained"
            );
        }
    }

    #[test]
    fn roi_mask_is_100_percent_preserved_at_full_1x1_even_inside_uniform_or_capped_regions() {
        let (h, w, dim) = (12usize, 12usize, 4usize);
        // Entire image is completely flat uniform white — normally dropped except anchors!
        let latents = make_grid(h, w, dim, |_, _, _| 1.5_f32);
        let mut roi = vec![false; h * w];
        // Mark an arbitrary interior face box `(4..7, 5..8)` (9 patches) as ROI.
        for y in 4..7 {
            for x in 5..8 {
                roi[y * w + x] = true;
            }
        }
        let cfg = SpatialRefPruneConfig {
            uniform_drop_threshold: 0.10,
            pool_2x2_threshold: 0.20,
            min_keep_ratio: 0.0,
            max_keep_ratio: 0.05, // tighter than ROI + anchors! Protected tokens must STILL survive.
            border_anchor_stride: 6,
            ..SpatialRefPruneConfig::default()
        };
        let res = compress_spatial_ref_tokens(&latents, h, w, dim, Some(&roi), &cfg).unwrap();
        assert_conservation(&res);

        let kept_full: HashSet<(usize, usize)> = res
            .coords_yx
            .iter()
            .zip(&res.weights)
            .filter_map(|(&(cy, cx), &wt)| (wt == 1).then_some((cy as usize, cx as usize)))
            .collect();
        for y in 4..7 {
            for x in 5..8 {
                assert!(
                    kept_full.contains(&(y, x)),
                    "ROI patch ({y}, {x}) must ALWAYS be preserved at 1×1"
                );
            }
        }
    }

    #[test]
    fn smooth_non_blank_gradient_triggers_2x2_pooling_with_exact_half_centroids() {
        // 8×8 smooth non-blank 2D color ramp: adjacent relative L2 delta is ~0.07–0.12
        // (above uniform_drop_threshold = 0.03, well below pool_2x2_threshold = 0.30).
        let (h, w, dim) = (8usize, 8usize, 4usize);
        let latents = make_grid(h, w, dim, |y, x, d| match d {
            0 => 1.0 + 0.12 * (y as f32),
            1 => 1.0 + 0.12 * (x as f32),
            2 => 0.5 + 0.06 * ((y + x) as f32),
            _ => 0.25,
        });
        let cfg = SpatialRefPruneConfig {
            uniform_drop_threshold: 0.03,
            pool_2x2_threshold: 0.30,
            min_keep_ratio: 0.0,
            max_keep_ratio: 1.0,
            border_anchor_stride: 8,
            ..SpatialRefPruneConfig::default()
        };
        let res = compress_spatial_ref_tokens(&latents, h, w, dim, None, &cfg).unwrap();
        assert_conservation(&res);

        assert_eq!(res.total_tokens, 64);
        assert_eq!(res.full_res_tokens, 0);
        assert_eq!(res.dropped_uniform_tokens, 0);
        assert_eq!(res.pooled_2x2_tokens, 16);
        assert_eq!(res.kept_tokens, 16);
        assert_eq!(res.weights, vec![4u16; 16]);

        // Verify exact `(y + 0.5, x + 0.5)` centroid coordinates AND exact mean latent values!
        let mut tok = 0usize;
        for by in 0..(h / 2) {
            for bx in 0..(w / 2) {
                let (y0, x0) = (by * 2, bx * 2);
                assert_eq!(res.coords_yx[tok], (y0 as f32 + 0.5, x0 as f32 + 0.5));
                for d in 0..dim {
                    let expected = (f64::from(latents[(y0 * w + x0) * dim + d])
                        + f64::from(latents[(y0 * w + x0 + 1) * dim + d])
                        + f64::from(latents[((y0 + 1) * w + x0) * dim + d])
                        + f64::from(latents[((y0 + 1) * w + x0 + 1) * dim + d]))
                        * 0.25;
                    let got = res.latents_f32[tok * dim + d];
                    assert!(
                        (got - expected as f32).abs() < 1e-6,
                        "2×2 mean mismatch at block ({by}, {bx}) dim {d}: got={got}, expected={expected}"
                    );
                }
                tok += 1;
            }
        }
    }

    #[test]
    fn nan_inf_safety_and_deterministic_tie_breaking() {
        // 1. Non-finite patches (NaN and +Inf) are preserved at 1×1 and NEVER averaged into 2×2
        //    neighbors!
        let (h, w, dim) = (4usize, 4usize, 2usize);
        let mut latents = make_grid(h, w, dim, |_, _, _| 1.0_f32);
        // Poison patch (1, 1) with NaN and patch (2, 3) with +Inf.
        latents[(w + 1) * dim] = f32::NAN;
        latents[(2 * w + 3) * dim + 1] = f32::INFINITY;

        let cfg = SpatialRefPruneConfig {
            uniform_drop_threshold: 0.10,
            pool_2x2_threshold: 0.20,
            min_keep_ratio: 0.0,
            max_keep_ratio: 0.10,
            border_anchor_stride: 0,
            ..SpatialRefPruneConfig::default()
        };
        let res = compress_spatial_ref_tokens(&latents, h, w, dim, None, &cfg).unwrap();
        assert_conservation(&res);

        let nan_pos = res
            .coords_yx
            .iter()
            .position(|&c| c == (1.0, 1.0))
            .expect("NaN patch (1, 1) must be kept at 1×1");
        assert_eq!(res.weights[nan_pos], 1);
        assert!(res.latents_f32[nan_pos * dim].is_nan());

        let inf_pos = res
            .coords_yx
            .iter()
            .position(|&c| c == (2.0, 3.0))
            .expect("+Inf patch (2, 3) must be kept at 1×1");
        assert_eq!(res.weights[inf_pos], 1);
        assert!(res.latents_f32[inf_pos * dim + 1].is_infinite());

        // Zero other emitted tokens may be poisoned with NaN or Inf!
        for i in 0..res.kept_tokens {
            if i == nan_pos || i == inf_pos {
                continue;
            }
            for d in 0..dim {
                assert!(
                    res.latents_f32[i * dim + d].is_finite(),
                    "clean token {:?} must never be poisoned by non-finite neighbor",
                    res.coords_yx[i]
                );
            }
        }

        // 2. Deterministic tie-breaking under `min_keep_ratio` promotion on completely identical
        //    uniform grid (every interior patch has exact energy 0.0!).
        let flat = vec![1.0_f32; 4 * 4 * 2];
        let cfg_tie = SpatialRefPruneConfig {
            uniform_drop_threshold: 0.05,
            pool_2x2_threshold: 0.0,
            min_keep_ratio: 0.25, // 4 of 16 tokens; stride=0 -> promotes first 4 in row-major order!
            max_keep_ratio: 1.0,
            border_anchor_stride: 0,
            ..SpatialRefPruneConfig::default()
        };
        let r1 = compress_spatial_ref_tokens(&flat, 4, 4, 2, None, &cfg_tie).unwrap();
        let r2 = compress_spatial_ref_tokens(&flat, 4, 4, 2, None, &cfg_tie).unwrap();
        assert_conservation(&r1);
        assert_eq!(r1, r2);
        assert_eq!(
            r1.coords_yx,
            vec![(0.0, 0.0), (0.0, 1.0), (0.0, 2.0), (0.0, 3.0)]
        );
    }

    #[test]
    fn min_keep_unpools_smooth_blocks_and_validates_degenerate_inputs() {
        // 1. Odd grid (5×7) + `min_keep_ratio` exceeding 2×2 pooled count triggers deterministic
        //    un-pooling while upholding exact token conservation.
        let (h, w, dim) = (5usize, 7usize, 2usize);
        let latents = make_grid(h, w, dim, |y, x, d| {
            1.0 + 0.08 * (y as f32) + 0.05 * (x as f32) + 0.1 * (d as f32)
        });
        let cfg = SpatialRefPruneConfig {
            uniform_drop_threshold: 0.01,
            pool_2x2_threshold: 0.30,
            min_keep_ratio: 0.70, // ceil(35 * 0.70) = 25
            max_keep_ratio: 0.75, // ceil(35 * 0.75) = 27
            border_anchor_stride: 0,
            ..SpatialRefPruneConfig::default()
        };
        let res = compress_spatial_ref_tokens(&latents, h, w, dim, None, &cfg).unwrap();
        assert_conservation(&res);
        assert!(res.kept_tokens >= 25 && res.kept_tokens <= 27);

        // 2. Empty and 1×1 grids + invalid configs fail loudly.
        let def = SpatialRefPruneConfig::default();
        let empty = compress_spatial_ref_tokens(&[], 0, 4, 4, None, &def).unwrap();
        assert_eq!(empty.total_tokens, 0);
        assert_eq!(empty.kept_tokens, 0);
        assert!((empty.kept_ratio - 1.0).abs() < 1e-6);

        let one = compress_spatial_ref_tokens(&[1.0, 2.0], 1, 1, 2, None, &def).unwrap();
        assert_conservation(&one);
        assert_eq!(one.kept_tokens, 1);
        assert_eq!(one.coords_yx, vec![(0.0, 0.0)]);

        assert!(compress_spatial_ref_tokens(&[], 1, 1, 0, None, &def).is_err());
        assert!(compress_spatial_ref_tokens(&[0.0; 3], 1, 2, 2, None, &def).is_err());
        assert!(compress_spatial_ref_tokens(&[0.0; 4], 1, 2, 2, Some(&[true]), &def).is_err());
        assert!(
            compress_spatial_ref_tokens(
                &[0.0; 4],
                1,
                2,
                2,
                None,
                &SpatialRefPruneConfig {
                    uniform_drop_threshold: -0.1,
                    ..def.clone()
                }
            )
            .is_err()
        );
        assert!(
            compress_spatial_ref_tokens(
                &[0.0; 4],
                1,
                2,
                2,
                None,
                &SpatialRefPruneConfig {
                    min_keep_ratio: 0.8,
                    max_keep_ratio: 0.5,
                    ..def
                }
            )
            .is_err()
        );
    }

    #[test]
    fn interior_white_shirt_inside_white_character_sheet_is_never_dropped() {
        // 24×24 white studio character sheet with a sharp character outline ring (`6..18 × 6..18`)
        // enclosing an interior solid white shirt (`9..15 × 9..15`) whose latent vector is
        // IDENTICAL to the outer white studio canvas (`[2.0; dim]`)!
        let (h, w, dim) = (24usize, 24usize, 8usize);
        let in_char = |y: usize, x: usize| (6..18).contains(&y) && (6..18).contains(&x);
        let in_shirt = |y: usize, x: usize| (9..15).contains(&y) && (9..15).contains(&x);
        let latents = make_grid(h, w, dim, |y, x, d| {
            if in_char(y, x) && !in_shirt(y, x) {
                let sign = if (y + x + d).is_multiple_of(2) { 1.0 } else { -1.0 };
                sign * 1.8
            } else {
                2.0_f32
            }
        });

        let cfg = SpatialRefPruneConfig {
            uniform_drop_threshold: 0.08,
            pool_2x2_threshold: 0.16,
            min_keep_ratio: 0.10,
            max_keep_ratio: 1.0,
            border_anchor_stride: 8,
            ..SpatialRefPruneConfig::default()
        };
        let res = compress_spatial_ref_tokens(&latents, h, w, dim, None, &cfg).unwrap();
        assert_conservation(&res);

        // Exterior white studio margins MUST still drop cleanly!
        assert!(
            res.dropped_uniform_tokens >= 300,
            "expected outer studio canvas to drop, got dropped={}",
            res.dropped_uniform_tokens
        );

        // Build exact spatial coverage map: every patch of the interior white shirt MUST be
        // covered either by a 1×1 token OR a 2×2 pooled centroid token (ZERO holes!).
        let mut covered = vec![false; h * w];
        for (&(cy, cx), &wt) in res.coords_yx.iter().zip(&res.weights) {
            if wt == 1 {
                covered[(cy as usize) * w + (cx as usize)] = true;
            } else if wt == 4 {
                let y0 = (cy - 0.5) as usize;
                let x0 = (cx - 0.5) as usize;
                for dy in 0..2 {
                    for dx in 0..2 {
                        covered[(y0 + dy) * w + (x0 + dx)] = true;
                    }
                }
            }
        }
        for y in 9..15 {
            for x in 9..15 {
                assert!(
                    covered[y * w + x],
                    "disconnected interior white shirt patch ({y}, {x}) was wrongly dropped!"
                );
            }
        }
    }

    #[test]
    fn single_edge_sky_or_shadow_border_does_not_trigger_blank_margin_dropping() {
        // 12×12 photo with a uniform solid top sky strip (`y == 0` touching top-left & top-right
        // corners, plus `y == 1` still < 35% of perimeter) above a textured landscape scene.
        let (h, w, dim) = (12usize, 12usize, 4usize);
        for sky_rows in [1usize, 2usize] {
            let latents = make_grid(h, w, dim, |y, x, d| {
                if y < sky_rows {
                    1.5_f32
                } else {
                    0.5 + 0.25 * (y as f32) + 0.18 * (x as f32) + 0.1 * (d as f32)
                }
            });
            let cfg = SpatialRefPruneConfig {
                uniform_drop_threshold: 0.08,
                pool_2x2_threshold: 0.25,
                min_keep_ratio: 0.0,
                max_keep_ratio: 1.0,
                border_anchor_stride: 4,
                ..SpatialRefPruneConfig::default()
            };
            let res = compress_spatial_ref_tokens(&latents, h, w, dim, None, &cfg).unwrap();
            assert_conservation(&res);
            assert_eq!(
                res.dropped_uniform_tokens, 0,
                "single-edge sky strip (rows={sky_rows}) must NOT trigger blank-margin dropping"
            );
        }
    }

    #[test]
    fn tight_max_keep_ratio_pools_2x2_before_dropping_tokens() {
        // 8×8 smooth non-blank gradient with adjacent relative delta ~0.08–0.12.
        // Set `pool_2x2_threshold = 0.04` so the initial pass keeps all 64 patches at 1×1, then
        // cap via `max_keep_ratio = 0.40` (26 tokens): Phase 5a must compact via zero-hole 2×2
        // pooling instead of punching holes by dropping tokens!
        let (h, w, dim) = (8usize, 8usize, 4usize);
        let latents = make_grid(h, w, dim, |y, x, d| match d {
            0 => 1.0 + 0.12 * (y as f32),
            1 => 1.0 + 0.12 * (x as f32),
            2 => 0.5 + 0.05 * ((y + x) as f32),
            _ => 0.3,
        });
        let cfg = SpatialRefPruneConfig {
            uniform_drop_threshold: 0.0,
            pool_2x2_threshold: 0.04,
            min_keep_ratio: 0.0,
            max_keep_ratio: 0.40,
            border_anchor_stride: 0,
            ..SpatialRefPruneConfig::default()
        };
        let res = compress_spatial_ref_tokens(&latents, h, w, dim, None, &cfg).unwrap();
        assert_conservation(&res);
        assert!(res.kept_tokens <= 26, "kept_tokens={} exceeded max_keep=26", res.kept_tokens);
        assert_eq!(
            res.dropped_uniform_tokens, 0,
            "tight max_keep_ratio must pool 2×2 blocks cleanly before punching holes"
        );
        assert!(res.pooled_2x2_tokens >= 13);
    }

    #[test]
    fn profile_mapping_and_coord_validation_invariants() {
        use crate::adapter::InferenceProfile;

        assert!(SpatialRefPruneConfig::for_profile(InferenceProfile::Exact).is_none());
        assert!(SpatialRefPruneConfig::for_profile(InferenceProfile::Quality).is_none(), "by default every reference stays whole");
        assert_eq!(
            SpatialRefPruneConfig::for_profile(InferenceProfile::Fast),
            Some(SpatialRefPruneConfig::default())
        );
        assert_eq!(
            SpatialRefPruneConfig::for_profile(InferenceProfile::Aggressive),
            Some(SpatialRefPruneConfig::aggressive())
        );

        // `grid_divisor = 1` (FLUX.3 Klein / Qwen-Image-2) and `grid_divisor = 2` (H3 latent grid).
        let comp = vec![Some(vec![(0.0, 0.0), (0.5, 1.5)]), None];
        assert_eq!(validate_compressed_ref_coords(&[(4, 4), (2, 3)], &comp, 1).unwrap(), 2 + 6);
        assert_eq!(validate_compressed_ref_coords(&[(4, 4), (4, 6)], &comp, 2).unwrap(), 2 + 6);
        assert!(validate_compressed_ref_coords(&[(4, 4)], &[Some(vec![(2.0, 0.0)])], 2).is_err());
        assert!(validate_compressed_ref_coords(&[(4, 4)], &[Some(vec![(f32::NAN, 0.0)])], 1).is_err());
        assert!(validate_compressed_ref_coords(&[(4, 4)], &[Some(vec![])], 1).is_err());
        assert!(validate_compressed_ref_coords(&[(4, 4)], &comp, 0).is_err());
    }

    fn make_noisy_vae_latents(h: usize, w: usize, dim: usize) -> Vec<f32> {
        // Simulate real unit-variance VAE latents (`H3VaeEncoder` / `Klein VAE` / `Qwen2 VAE`)
        // whose adjacent patches have `rel_l2 ≈ 0.50–0.85` even over flat pure-white margins!
        make_grid(h, w, dim, |y, x, d| {
            let mut z = ((y as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                ^ ((x as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9))
                ^ ((d as u64).wrapping_mul(0x94d0_49bb_1331_11eb));
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            ((z & 0xffff) as f32 / 32768.0) - 1.0
        })
    }

    #[test]
    fn rgb_guided_noisy_vae_character_sheet_drops_margins_protects_shirt_and_face_detail() {
        // 24×24 patch grid × 16px = 384×384 synthetic character sheet:
        // - Outer pure-white studio canvas (`#FCFCFC` ±1 ripple): 432 patches (75% area).
        // - Character outline / face / hair / plaid ring (`(6..18, 6..18) \ (9..15, 9..15)`): 108 patches.
        // - Disconnected interior pure-white shirt (`9..15 × 9..15`): 36 patches (IDENTICAL white
        //   to the outer margin — MUST survive via 4-connected BFS!).
        let (gh, gw, patch_px, dim) = (24usize, 24usize, 16usize, 8usize);
        let (img_h, img_w) = (gh * patch_px, gw * patch_px);
        let mut rgb = vec![252u8; img_w * img_h * 3];
        let in_char = |gy: usize, gx: usize| (6..18).contains(&gy) && (6..18).contains(&gx);
        let in_shirt = |gy: usize, gx: usize| (9..15).contains(&gy) && (9..15).contains(&gx);

        for py in 0..img_h {
            let gy = py / patch_px;
            for px in 0..img_w {
                let gx = px / patch_px;
                let off = (py * img_w + px) * 3;
                if in_char(gy, gx) && !in_shirt(gy, gx) {
                    // High-contrast face/hair/plaid detail in every ring patch.
                    let stripe = ((px + py) % 4) < 2;
                    rgb[off] = if stripe { 220 } else { 35 };
                    rgb[off + 1] = if stripe { 150 } else { 45 };
                    rgb[off + 2] = if stripe { 110 } else { 90 };
                } else {
                    // Pure white studio canvas / white interior shirt with tiny ±1 JPEG ripple.
                    let ripple = ((px + py) % 3) as u8;
                    rgb[off] = 251 + ripple;
                    rgb[off + 1] = 251 + ripple;
                    rgb[off + 2] = 251 + ripple;
                }
            }
        }

        let latents = make_noisy_vae_latents(gh, gw, dim);
        let cfg = SpatialRefPruneConfig::conservative();

        // Latent-only drops 0 tokens because noisy VAE latents exceed latent thresholds everywhere.
        let latent_only = compress_spatial_ref_tokens(&latents, gh, gw, dim, None, &cfg).unwrap();
        assert_eq!(latent_only.dropped_uniform_tokens, 0);
        assert_eq!(latent_only.kept_tokens, gh * gw);

        // RGB-guided cleanly drops > 70% of outer pure-white margins while preserving 100% of
        // face/outline detail at exact 1×1 integer RoPE and NEVER dropping the interior white shirt!
        let guide = SpatialRgbGuide::from_rgb8(&rgb, img_w, img_h, gh, gw).unwrap();
        let res = compress_spatial_ref_tokens_with_rgb_guide(
            &latents,
            gh,
            gw,
            dim,
            None,
            Some(&guide),
            &cfg,
        )
        .unwrap();
        assert_conservation(&res);

        let outer_margin_patches = gh * gw - 12 * 12; // 432
        assert!(
            res.dropped_uniform_tokens > (outer_margin_patches * 70) / 100,
            "expected >70% of outer white margin ({outer_margin_patches}) dropped, got {}",
            res.dropped_uniform_tokens
        );

        let mut kept_full: HashSet<(usize, usize)> = HashSet::new();
        let mut covered = vec![false; gh * gw];
        for (i, (&(cy, cx), &wt)) in res.coords_yx.iter().zip(&res.weights).enumerate() {
            if wt == 1 {
                let (yi, xi) = (cy as usize, cx as usize);
                assert_eq!(cy, yi as f32);
                assert_eq!(cx, xi as f32);
                let orig = &latents[(yi * gw + xi) * dim..(yi * gw + xi + 1) * dim];
                let got = &res.latents_f32[i * dim..(i + 1) * dim];
                assert_eq!(got, orig, "1×1 kept token ({yi},{xi}) must preserve exact post-VAE latent");
                kept_full.insert((yi, xi));
                covered[yi * gw + xi] = true;
            } else if wt == 4 {
                let y0 = (cy - 0.5) as usize;
                let x0 = (cx - 0.5) as usize;
                for dy in 0..2 {
                    for dx in 0..2 {
                        covered[(y0 + dy) * gw + (x0 + dx)] = true;
                    }
                }
            }
        }
        // 100% of character ring / face / hair patches MUST stay 1×1.
        for gy in 6..18 {
            for gx in 6..18 {
                if !in_shirt(gy, gx) {
                    assert!(
                        kept_full.contains(&(gy, gx)),
                        "foreground detail patch ({gy},{gx}) was lost!"
                    );
                } else {
                    assert!(
                        covered[gy * gw + gx],
                        "interior white shirt patch ({gy},{gx}) was wrongly dropped!"
                    );
                }
            }
        }
        // Perimeter corners MUST remain anchored at 1×1.
        for corner in [(0, 0), (0, gw - 1), (gh - 1, 0), (gh - 1, gw - 1)] {
            assert!(kept_full.contains(&corner), "corner anchor {corner:?} missing");
        }
    }

    #[test]
    fn rgb_guided_dark_studio_backdrop_drops_near_black_margin_cleanly() {
        // 16×16 patch grid × 16px = 256×256: near-black `#080808` studio backdrop (±1 noise)
        // enclosing a bright central subject (`4..12 × 4..12`). Normalized Euclidean sRGB distance
        // has ZERO near-zero norm blowup!
        let (gh, gw, patch_px, dim) = (16usize, 16usize, 16usize, 4usize);
        let (img_h, img_w) = (gh * patch_px, gw * patch_px);
        let mut rgb = vec![8u8; img_w * img_h * 3];
        for py in 0..img_h {
            let gy = py / patch_px;
            for px in 0..img_w {
                let gx = px / patch_px;
                let off = (py * img_w + px) * 3;
                if (4..12).contains(&gy) && (4..12).contains(&gx) {
                    rgb[off] = 210u8.wrapping_sub(((px * 7 + py * 3) % 90) as u8);
                    rgb[off + 1] = 175u8.wrapping_sub(((px * 5 + py * 11) % 80) as u8);
                    rgb[off + 2] = 140u8.wrapping_add(((px * 3 + py * 7) % 90) as u8);
                } else {
                    let n = ((px + py) % 3) as u8; // 7, 8, 9 -> near-black
                    rgb[off] = 7 + n;
                    rgb[off + 1] = 7 + n;
                    rgb[off + 2] = 7 + n;
                }
            }
        }

        let latents = make_noisy_vae_latents(gh, gw, dim);
        let guide = SpatialRgbGuide::from_rgb8(&rgb, img_w, img_h, gh, gw).unwrap();
        let cfg = SpatialRefPruneConfig::conservative();
        let res = compress_spatial_ref_tokens_with_rgb_guide(
            &latents,
            gh,
            gw,
            dim,
            None,
            Some(&guide),
            &cfg,
        )
        .unwrap();
        assert_conservation(&res);

        let dark_margin_patches = gh * gw - 8 * 8; // 192
        assert!(
            res.dropped_uniform_tokens >= (dark_margin_patches * 70) / 100,
            "expected >=70% of dark studio margin ({dark_margin_patches}) dropped, got {}",
            res.dropped_uniform_tokens
        );
        let kept_full: HashSet<(usize, usize)> = res
            .coords_yx
            .iter()
            .zip(&res.weights)
            .filter_map(|(&(cy, cx), &wt)| (wt == 1).then_some((cy as usize, cx as usize)))
            .collect();
        for gy in 4..12 {
            for gx in 4..12 {
                assert!(kept_full.contains(&(gy, gx)), "bright subject patch ({gy},{gx}) lost!");
            }
        }
    }

    #[test]
    fn rgb_guided_busy_textured_photo_drops_zero_and_keeps_over_90_percent_1x1_in_quality() {
        // 16×16 patch grid × 16px = 256×256 busy real-world textured outdoor photo with rich
        // local pixel variation across the entire frame.
        let (gh, gw, patch_px, dim) = (16usize, 16usize, 16usize, 4usize);
        let (img_h, img_w) = (gh * patch_px, gw * patch_px);
        let mut rgb = vec![0u8; img_w * img_h * 3];
        for py in 0..img_h {
            for px in 0..img_w {
                let off = (py * img_w + px) * 3;
                // Multi-frequency outdoor texture (foliage/bricks/fabric) with strong intra-patch contrast.
                let fine = if ((px / 2) + (py / 2)).is_multiple_of(2) { 42i32 } else { -42i32 };
                rgb[off] = ((60 + (px * 150 / img_w) as i32 + fine).clamp(0, 255)) as u8;
                rgb[off + 1] = ((80 + (py * 130 / img_h) as i32 - fine).clamp(0, 255)) as u8;
                rgb[off + 2] = ((100 + (((px ^ py) * 3) % 90) as i32 + fine / 2).clamp(0, 255)) as u8;
            }
        }

        let latents = make_noisy_vae_latents(gh, gw, dim);
        let guide = SpatialRgbGuide::from_rgb8(&rgb, img_w, img_h, gh, gw).unwrap();
        let cfg = SpatialRefPruneConfig::conservative(); // Quality
        let res = compress_spatial_ref_tokens_with_rgb_guide(
            &latents,
            gh,
            gw,
            dim,
            None,
            Some(&guide),
            &cfg,
        )
        .unwrap();
        assert_conservation(&res);
        assert_eq!(res.dropped_uniform_tokens, 0, "Quality must drop 0 tokens on busy photo");
        assert!(
            res.full_res_tokens > (gh * gw * 90) / 100,
            "Quality must keep >90% of busy photo at 1×1, got {}/{}",
            res.full_res_tokens,
            gh * gw
        );
    }

    #[test]
    fn rgb_guided_sub_patch_detail_and_rgba_alpha_silhouettes_are_protected_at_1x1() {
        // 1. Sub-patch detail test: pure white 12×12 patch grid (192×192 px), EXCEPT:
        //    - patch (5, 5) has a tiny 2×2 black pupil (only 4/256 = 1.56% of patch, so its mean
        //      RGB is 0.984 — within 0.016 < 0.025 of white — ONLY `intra_detail` catches it!).
        //    - patch (6, 7) has a 1-px-thin dark eyelash/text stroke (1×10 px).
        let (gh, gw, patch_px, dim) = (12usize, 12usize, 16usize, 4usize);
        let (img_h, img_w) = (gh * patch_px, gw * patch_px);
        let mut rgb = vec![255u8; img_w * img_h * 3];
        for dy in 7..9 {
            for dx in 7..9 {
                let off = ((5 * patch_px + dy) * img_w + (5 * patch_px + dx)) * 3;
                rgb[off..off + 3].copy_from_slice(&[8, 8, 8]);
            }
        }
        for dx in 3..13 {
            let off = ((6 * patch_px + 8) * img_w + (7 * patch_px + dx)) * 3;
            rgb[off..off + 3].copy_from_slice(&[24, 24, 24]);
        }

        let latents = make_noisy_vae_latents(gh, gw, dim);
        let guide = SpatialRgbGuide::from_rgb8(&rgb, img_w, img_h, gh, gw).unwrap();
        assert!(guide.intra_detail[5 * gw + 5] > 0.40);
        assert!(guide.intra_detail[6 * gw + 7] > 0.40);
        let res = compress_spatial_ref_tokens_with_rgb_guide(
            &latents,
            gh,
            gw,
            dim,
            None,
            Some(&guide),
            &SpatialRefPruneConfig::conservative(),
        )
        .unwrap();
        assert_conservation(&res);
        assert!(res.dropped_uniform_tokens > 80);
        let kept_full: HashSet<(usize, usize)> = res
            .coords_yx
            .iter()
            .zip(&res.weights)
            .filter_map(|(&(cy, cx), &wt)| (wt == 1).then_some((cy as usize, cx as usize)))
            .collect();
        assert!(kept_full.contains(&(5, 5)), "tiny 2×2 pupil inside white patch must stay 1×1!");
        assert!(kept_full.contains(&(6, 7)), "1px thin stroke inside white patch must stay 1×1!");

        // 2. Straight 4-ch RGBA VAE (`vae_in_channels == 4`): opaque white subject touching the
        //    bottom border (`gy in 6..12, gx in 4..8`, RGB=255, A=255) on a transparent white
        //    canvas (`RGB=255, A=0`) MUST NOT be dropped despite identical RGB!
        let mut rgba = vec![0u8; img_w * img_h * 4];
        for py in 0..img_h {
            let gy = py / patch_px;
            for px in 0..img_w {
                let gx = px / patch_px;
                let off = (py * img_w + px) * 4;
                let opaque_subject = gy >= 6 && (4..8).contains(&gx);
                rgba[off] = 255;
                rgba[off + 1] = 255;
                rgba[off + 2] = 255;
                rgba[off + 3] = if opaque_subject { 255 } else { 0 };
            }
        }
        let guide_4ch = SpatialRgbGuide::from_rgba8_for_vae(&rgba, img_w, img_h, 4, gh, gw).unwrap();
        assert!(guide_4ch.mean_alpha.is_some());
        let res_4ch = compress_spatial_ref_tokens_with_rgb_guide(
            &latents,
            gh,
            gw,
            dim,
            None,
            Some(&guide_4ch),
            &SpatialRefPruneConfig::conservative(),
        )
        .unwrap();
        assert_conservation(&res_4ch);
        assert!(res_4ch.dropped_uniform_tokens > 60);
        let mut covered = vec![false; gh * gw];
        for (&(cy, cx), &wt) in res_4ch.coords_yx.iter().zip(&res_4ch.weights) {
            if wt == 1 {
                covered[(cy as usize) * gw + (cx as usize)] = true;
            } else {
                let (y0, x0) = ((cy - 0.5) as usize, (cx - 0.5) as usize);
                for dy in 0..2 {
                    for dx in 0..2 {
                        covered[(y0 + dy) * gw + (x0 + dx)] = true;
                    }
                }
            }
        }
        for gy in 6..12 {
            for gx in 4..8 {
                assert!(
                    covered[gy * gw + gx],
                    "opaque white RGBA subject patch ({gy},{gx}) touching border must not be dropped!"
                );
            }
        }

        // 3. 3-ch RGB VAE (`vae_in_channels == 3`): transparent pixels with arbitrary hidden RGB
        //    behind `a == 0` composite cleanly over white and drop as uniform white margin!
        let mut rgba_hidden = vec![0u8; img_w * img_h * 4];
        for py in 0..img_h {
            let gy = py / patch_px;
            for px in 0..img_w {
                let gx = px / patch_px;
                let off = (py * img_w + px) * 4;
                if (4..8).contains(&gy) && (4..8).contains(&gx) {
                    rgba_hidden[off..off + 4].copy_from_slice(&[20, 80, 200, 255]);
                } else {
                    // Hidden noisy RGB behind alpha == 0!
                    rgba_hidden[off] = ((px * 37) % 256) as u8;
                    rgba_hidden[off + 1] = ((py * 53) % 256) as u8;
                    rgba_hidden[off + 2] = (((px ^ py) * 19) % 256) as u8;
                    rgba_hidden[off + 3] = 0;
                }
            }
        }
        let guide_3ch =
            SpatialRgbGuide::from_rgba8_for_vae(&rgba_hidden, img_w, img_h, 3, gh, gw).unwrap();
        assert!(guide_3ch.mean_alpha.is_none());
        let res_3ch = compress_spatial_ref_tokens_with_rgb_guide(
            &latents,
            gh,
            gw,
            dim,
            None,
            Some(&guide_3ch),
            &SpatialRefPruneConfig::conservative(),
        )
        .unwrap();
        assert_conservation(&res_3ch);
        assert!(
            res_3ch.dropped_uniform_tokens > 80,
            "3-ch white-composited transparent margin must drop despite hidden RGB, got {}",
            res_3ch.dropped_uniform_tokens
        );
    }

    #[test]
    fn rgb_guided_non_finite_safety_serde_compat_and_validation() {
        let (gh, gw, dim) = (6usize, 6usize, 4usize);
        let mut latents = make_noisy_vae_latents(gh, gw, dim);
        let rgb = vec![255u8; (gh * 8) * (gw * 8) * 3];
        let mut guide = SpatialRgbGuide::from_rgb8(&rgb, gw * 8, gh * 8, gh, gw).unwrap();

        // Poison latent at (1, 1) with NaN and RGB guide at (2, 3) with +Inf.
        latents[(gw + 1) * dim] = f32::NAN;
        guide.intra_detail[2 * gw + 3] = f32::INFINITY;

        let cfg = SpatialRefPruneConfig {
            min_keep_ratio: 0.0,
            max_keep_ratio: 0.10,
            border_anchor_stride: 0,
            ..SpatialRefPruneConfig::default()
        };
        let res = compress_spatial_ref_tokens_with_rgb_guide(
            &latents,
            gh,
            gw,
            dim,
            None,
            Some(&guide),
            &cfg,
        )
        .unwrap();
        assert_conservation(&res);

        let nan_pos = res
            .coords_yx
            .iter()
            .position(|&c| c == (1.0, 1.0))
            .expect("NaN latent patch (1,1) must be protected 1×1");
        assert_eq!(res.weights[nan_pos], 1);
        assert!(res.latents_f32[nan_pos * dim].is_nan());

        let inf_pos = res
            .coords_yx
            .iter()
            .position(|&c| c == (2.0, 3.0))
            .expect("+Inf guide patch (2,3) must be protected 1×1");
        assert_eq!(res.weights[inf_pos], 1);

        // Clean emitted tokens must never be poisoned by non-finite neighbors.
        for i in 0..res.kept_tokens {
            if i == nan_pos {
                continue;
            }
            for d in 0..dim {
                assert!(res.latents_f32[i * dim + d].is_finite());
            }
        }

        // Legacy serde JSON (without `rgb_*` fields) deserializes cleanly with defaults!
        let legacy_json = r#"{
            "uniform_drop_threshold": 0.08,
            "pool_2x2_threshold": 0.16,
            "min_keep_ratio": 0.25,
            "border_anchor_stride": 8
        }"#;
        let parsed: SpatialRefPruneConfig = serde_json::from_str(legacy_json).unwrap();
        assert_eq!(parsed, SpatialRefPruneConfig::default());

        // Validation rejects mismatched guide dims, invalid pixel channels, and negative RGB thresholds.
        assert!(SpatialRgbGuide::from_pixels(&rgb, gw * 8, gh * 8, 2, gh, gw).is_err());
        assert!(SpatialRgbGuide::from_rgb8(&rgb[..10], gw * 8, gh * 8, gh, gw).is_err());
        assert!(SpatialRgbGuide::from_rgba8_for_vae(&[0u8; 16], 2, 2, 5, 1, 1).is_err());
        let bad_guide = SpatialRgbGuide::from_rgb8(&rgb, gw * 8, gh * 8, gh - 1, gw).unwrap();
        assert!(
            compress_spatial_ref_tokens_with_rgb_guide(
                &latents,
                gh,
                gw,
                dim,
                None,
                Some(&bad_guide),
                &SpatialRefPruneConfig::default(),
            )
            .is_err()
        );
        assert!(
            compress_spatial_ref_tokens_with_rgb_guide(
                &latents,
                gh,
                gw,
                dim,
                None,
                Some(&guide),
                &SpatialRefPruneConfig {
                    rgb_uniform_drop_threshold: -0.01,
                    ..SpatialRefPruneConfig::default()
                },
            )
            .is_err()
        );
    }

    #[test]
    fn white_margin_prune_preserves_interior_white_shirt_and_1_token_halo_with_zero_border_anchors() {
        // 24×24 patch grid × 16px = 384×384 character sheet on pure white (`#FCFCFC`):
        // - Subject silhouette: `y in 6..18, x in 7..17` (dark jacket/outline ring)
        // - Interior pure-white shirt: `y in 9..15, x in 9..15` (`#FFFFFF`, IDENTICAL to backdrop!)
        let (gh, gw, p) = (24usize, 24usize, 16usize);
        let (img_h, img_w) = (gh * p, gw * p);
        let mut rgb = vec![252u8; img_w * img_h * 3];
        let in_subject = |gy: usize, gx: usize| (6..18).contains(&gy) && (7..17).contains(&gx);
        let in_shirt = |gy: usize, gx: usize| (9..15).contains(&gy) && (9..15).contains(&gx);

        for py in 0..img_h {
            let gy = py / p;
            for px in 0..img_w {
                let gx = px / p;
                let off = (py * img_w + px) * 3;
                if in_subject(gy, gx) && !in_shirt(gy, gx) {
                    rgb[off..off + 3].copy_from_slice(&[28, 65, 50]); // dark green sweater/outline
                } else if in_shirt(gy, gx) {
                    rgb[off..off + 3].copy_from_slice(&[255, 255, 255]); // pure white interior shirt
                }
            }
        }

        let cfg = WhiteMarginPruneConfig::default();
        assert_eq!(cfg.border_anchor_stride, 0);
        assert_eq!(cfg.halo_radius, 1);
        let res = prune_white_margin_tokens_rgb(&rgb, img_w, img_h, gh, gw, &cfg).unwrap();
        assert!(res.activated);
        assert_eq!(res.kept_tokens + res.dropped_tokens, gh * gw);
        assert_eq!(res.kept_coords_yx.len(), res.kept_tokens);

        // 1. Exterior pure-white border corners MUST be dropped (`border_anchor_stride = 0`).
        for &(y, x) in &[(0, 0), (0, gw - 1), (gh - 1, 0), (gh - 1, gw - 1)] {
            assert!(
                !res.kept_mask[y * gw + x],
                "blank white border corner ({y},{x}) must NOT be anchored when border_anchor_stride == 0"
            );
        }

        // 2. 100% of the subject AND 100% of the interior white shirt AND the full 8-connected
        //    1-token halo (`5..19 × 6..18`, including all 4 diagonal halo corners!) MUST be kept.
        for gy in 0..gh {
            for gx in 0..gw {
                let expected_kept = (5..19).contains(&gy) && (6..18).contains(&gx);
                assert_eq!(
                    res.kept_mask[gy * gw + gx],
                    expected_kept,
                    "unexpected keep state at ({gy},{gx})"
                );
            }
        }
        assert_eq!(res.kept_tokens, 14 * 12);
        assert_eq!(res.dropped_tokens, 24 * 24 - 14 * 12);

        // 3. Exact original integer `(y, x)` RoPE coordinates & exact `filter_patch_rows` values.
        let dim = 4usize;
        let latents = make_noisy_vae_latents(gh, gw, dim);
        let filtered = res.filter_patch_rows(&latents, dim).unwrap();
        assert_eq!(filtered.len(), res.kept_tokens * dim);
        for (out_i, &(cy, cx)) in res.kept_coords_yx.iter().enumerate() {
            let (yi, xi) = (cy as usize, cx as usize);
            assert_eq!((cy, cx), (yi as f32, xi as f32));
            let orig = &latents[(yi * gw + xi) * dim..(yi * gw + xi + 1) * dim];
            let got = &filtered[out_i * dim..(out_i + 1) * dim];
            assert_eq!(got, orig);
        }
    }

    /// Draws a sheet, white but for `dark`, and checks that all is cut but the `person` and one patch round them.
    fn only_the_margin_goes(gh: usize, gw: usize, person: impl Fn(usize, usize) -> bool, dark: impl Fn(usize, usize) -> bool) {
        const P: usize = 16;
        let mut rgb = vec![252u8; gh * gw * P * P * 3];
        for (i, pixel) in rgb.chunks_exact_mut(3).enumerate() {
            if dark(i / (gw * P) / P, i % (gw * P) / P) {
                pixel.fill(60);
            }
        }
        let res = prune_white_margin_tokens_rgb(&rgb, gw * P, gh * P, gh, gw, &WhiteMarginPruneConfig::default()).unwrap();
        for y in 0..gh {
            for x in 0..gw {
                let near = (y.saturating_sub(1)..gh.min(y + 2)).any(|y| (x.saturating_sub(1)..gw.min(x + 2)).any(|x| person(y, x)));
                assert_eq!(res.kept_mask[y * gw + x], near, "({y},{x})");
            }
        }
    }

    #[test]
    fn white_clothes_that_run_out_at_the_bottom_are_kept_and_the_margin_goes() {
        // Two portraits side by side, as on a face sheet: a dark head, and a white coat with a dark outline that runs out at the bottom.
        let head = |y: usize, x: usize| (3..11).contains(&y) && (9..15).contains(&(x % 24));
        let coat = |y: usize, x: usize| y >= 11 && (3..21).contains(&(x % 24));
        let outline = |y: usize, x: usize| coat(y, x) && (y == 11 || matches!(x % 24, 3 | 20));
        only_the_margin_goes(24, 48, |y, x| head(y, x) || coat(y, x), |y, x| head(y, x) || outline(y, x));
    }

    #[test]
    fn the_margin_of_a_lower_row_of_portraits_goes() {
        // Two rows of two in dark clothes. Shoulders as wide as their panel shut the lower row's margin off from the upper half.
        let person = |y: usize, x: usize| y % 24 >= 14 || (4..14).contains(&(y % 24)) && (8..16).contains(&(x % 24));
        only_the_margin_goes(48, 48, person, person);
    }

    #[test]
    fn a_margin_white_only_lower_down_still_goes() {
        // A backdrop that's grey above and white from a third of the height down, a person standing in it, and the floor white to both corners.
        let (gh, gw, p) = (24usize, 24usize, 16usize);
        let person = |y: usize, x: usize| (4..21).contains(&y) && (9..15).contains(&x);
        let mut rgb = vec![252u8; gh * gw * p * p * 3];
        for (i, pixel) in rgb.chunks_exact_mut(3).enumerate() {
            let (y, x) = (i / (gw * p) / p, i % (gw * p) / p);
            if y < 8 {
                pixel.fill(230);
            }
            if person(y, x) {
                pixel.fill(60);
            }
        }
        let res = prune_white_margin_tokens_rgb(&rgb, gw * p, gh * p, gh, gw, &WhiteMarginPruneConfig::default()).unwrap();
        assert!(res.activated);
        assert!(!res.kept_mask[(gh - 1) * gw] && !res.kept_mask[gh * gw - 1] && !res.kept_mask[(gh - 1) * gw + gw / 2]);
        assert!((0..gh).all(|y| (0..gw).all(|x| !person(y, x) || res.kept_mask[y * gw + x])));
    }

    #[test]
    fn white_margin_prune_leaves_non_white_scenes_100_percent_untouched() {
        let (gh, gw, p) = (16usize, 16usize, 16usize);
        let (img_h, img_w) = (gh * p, gw * p);
        let cfg = WhiteMarginPruneConfig::default();

        // 1. PR #6025 regression guard: solid sage-green wall (`#B8C8B4`) around a central subject.
        let mut sage = vec![0u8; img_w * img_h * 3];
        for px in sage.chunks_exact_mut(3) {
            px.copy_from_slice(&[184, 200, 180]);
        }
        for py in (5 * p)..(11 * p) {
            for px in (5 * p)..(11 * p) {
                let off = (py * img_w + px) * 3;
                sage[off..off + 3].copy_from_slice(&[90, 65, 55]);
            }
        }
        let r_sage = prune_white_margin_tokens_rgb(&sage, img_w, img_h, gh, gw, &cfg).unwrap();
        assert!(!r_sage.activated, "sage-green wall must NEVER activate white-margin pruning");
        assert_eq!(r_sage.kept_tokens, gh * gw);
        assert_eq!(r_sage.dropped_tokens, 0);

        // 2. Pale blue sky (`#D2E6FA`, high brightness but blue channel spread > 12).
        let mut sky = vec![0u8; img_w * img_h * 3];
        for px in sky.chunks_exact_mut(3) {
            px.copy_from_slice(&[210, 230, 250]);
        }
        let r_sky = prune_white_margin_tokens_rgb(&sky, img_w, img_h, gh, gw, &cfg).unwrap();
        assert!(!r_sky.activated, "pale blue sky must NEVER activate white-margin pruning");
        assert_eq!(r_sky.kept_tokens, gh * gw);

        // 3. Warm cream indoor wall (`#F5EFE0`, spread = 21 > 12, min_ch = 224 < 240).
        let mut room = vec![0u8; img_w * img_h * 3];
        for px in room.chunks_exact_mut(3) {
            px.copy_from_slice(&[245, 239, 224]);
        }
        let r_room = prune_white_margin_tokens_rgb(&room, img_w, img_h, gh, gw, &cfg).unwrap();
        assert!(!r_room.activated, "warm cream room wall must NEVER activate white-margin pruning");
        assert_eq!(r_room.kept_tokens, gh * gw);

        // 4. Overcast white top sky strip covering 18.75% (`3/16` rows < 25% threshold).
        let mut partial_sky = vec![0u8; img_w * img_h * 3];
        for py in 0..img_h {
            let gy = py / p;
            for px in 0..img_w {
                let off = (py * img_w + px) * 3;
                if gy < 3 {
                    partial_sky[off..off + 3].copy_from_slice(&[250, 250, 250]);
                } else {
                    partial_sky[off..off + 3].copy_from_slice(&[65, 95, 55]);
                }
            }
        }
        let r_partial =
            prune_white_margin_tokens_rgb(&partial_sky, img_w, img_h, gh, gw, &cfg).unwrap();
        assert!(
            !r_partial.activated,
            "scene with <25% border-white ({:.1}%) must remain 100% unpruned",
            r_partial.border_white_fraction() * 100.0
        );
        assert_eq!(r_partial.kept_tokens, gh * gw);

        // 5. Pathological 100%-blank pure-white canvas safely stays unpruned (never emits 0 tokens).
        let all_white = vec![255u8; img_w * img_h * 3];
        let r_blank =
            prune_white_margin_tokens_rgb(&all_white, img_w, img_h, gh, gw, &cfg).unwrap();
        assert!(!r_blank.activated);
        assert_eq!(r_blank.kept_tokens, gh * gw);
    }

    #[test]
    fn white_margin_prune_character_sheet_80_pct_white_drops_55_to_65_pct_and_profile_gate() {
        use crate::adapter::InferenceProfile;

        // Real Video H3 body-sheet patch grid geometry (`32×48 = 1,536` tokens for `1536×1024`),
        // with two standing front/back figures covering ~20% of the canvas (~80% white studio).
        let (gh, gw, p) = (32usize, 48usize, 8usize);
        let (img_h, img_w) = (gh * p, gw * p);
        let mut rgb = vec![252u8; img_w * img_h * 3];
        // Two ~6×26 standing figures = 2 * 156 = 312 foreground patches (20.3% fg, 79.7% white).
        let in_figures = |gy: usize, gx: usize| {
            (3..29).contains(&gy) && ((9..15).contains(&gx) || (33..39).contains(&gx))
        };
        for py in 0..img_h {
            let gy = py / p;
            for px in 0..img_w {
                let gx = px / p;
                if in_figures(gy, gx) {
                    let off = (py * img_w + px) * 3;
                    rgb[off..off + 3].copy_from_slice(&[40, 75, 55]);
                }
            }
        }

        let res = prune_white_margin_tokens_rgb(
            &rgb,
            img_w,
            img_h,
            gh,
            gw,
            &WhiteMarginPruneConfig::default(),
        )
        .unwrap();
        assert!(res.activated);
        // With 1-token halo each 6×26 figure becomes 8×28 = 224 -> 448 kept / 1536 total = 70.8%
        // dropped (realistic curved silhouettes drop ~55–65%, rectangular dual figures ~70.8%).
        assert!(
            res.dropped_fraction() >= 0.55 && res.dropped_fraction() <= 0.75,
            "expected ~55–75% token drop on 80%-white dual-figure sheet, got {:.1}%",
            res.dropped_fraction() * 100.0
        );
        // Every kept coord must remain strictly in bounds `[0, gh) × [0, gw)`.
        assert_eq!(
            validate_compressed_ref_coords(
                &[(gh as u32, gw as u32)],
                &[Some(res.kept_coords_yx.clone())],
                1,
            )
            .unwrap(),
            res.kept_tokens
        );

        // Profile gate: disabled ONLY on `Exact`; active on `Quality`/`Fast`/`Aggressive`.
        assert!(WhiteMarginPruneConfig::for_profile(InferenceProfile::Exact).is_none());
        assert!(WhiteMarginPruneConfig::for_profile(InferenceProfile::Quality).is_some());
        assert!(WhiteMarginPruneConfig::for_profile(InferenceProfile::Fast).is_some());
        assert!(WhiteMarginPruneConfig::for_profile(InferenceProfile::Aggressive).is_some());
    }
}
