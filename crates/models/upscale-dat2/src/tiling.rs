//! Exact DAT2 resolution planning, overlap tiling, linear ramp blending, min-16 replicate padding,
//! RGB8 `[0, 1]` F32 conversion, and Lanczos-3 final resize + alpha channel pass-through.
//!
//! Shared media primitives delegate to [`strassen_media`] while preserving DAT2's exact
//! `RoundingMode::TiesToEven`, open-interval `(i + 1) / (edge + 1)` tile ramps, and
//! `strassen::Result` public API signatures.

use std::ops::{Deref, DerefMut};

use strassen::{Error, Result};
use strassen_media::resize::RoundingMode;

pub use strassen_media::aspect::ResolutionTier as Resolution;
pub use strassen_media::image::plane_extrema_u8;
pub use strassen_media::tiling::{
    UniformTileAxisPlan as TileAxisPlan, UniformTileGridPlan as TilePlan,
};

/// Maximum tile side in input pixels (`upscale_models/model.py`).
pub const TILE: usize = 512;

/// Overlap between adjacent tiles in input pixels (`upscale_models/model.py`).
pub const OVERLAP: usize = 32;

/// Alignment granularity of interior tile dimensions (`upscale_models/model.py`).
pub const ALIGN: usize = 32;

/// Minimum spatial side supported by DAT (`SizeRequirements(minimum=16)`).
pub const MIN_SIDE: usize = 16;

/// Canonical DAT RGB channel mean subtracted before `conv_first` and re-added after reconstruction.
pub const DAT_RGB_MEAN: [f32; 3] = [0.4488, 0.4371, 0.4040];

#[inline]
fn media_err(err: strassen_media::MediaError) -> Error {
    Error::Config(err.to_string())
}

/// Output `(width, height)` preserving aspect ratio with short side at `resolution`'s edge,
/// capped to the pixel area of that resolution's 16:9 canvas (e.g., 21:9 at 2160p -> `4399 × 1885`).
pub fn picture_size(width: usize, height: usize, resolution: Resolution) -> Result<(usize, usize)> {
    strassen_media::aspect::picture_size(width, height, resolution).map_err(media_err)
}

/// Number of network passes required before final Lanczos-3 resize (`upscale_models.passes`).
///
/// Returns `0` when the source already meets or exceeds `target` on both axes (passthrough,
/// avoiding a wasteful upscale + downscale that shrinks the image); otherwise at least 1 pass,
/// plus one additional pass while `2 * current_short <= target_short`.
pub fn passes(
    width: usize,
    height: usize,
    target: (usize, usize),
    net_scale: usize,
) -> Result<usize> {
    if width == 0 || height == 0 || target.0 == 0 || target.1 == 0 {
        return Err(Error::Config(format!(
            "passes requires positive source ({width}x{height}) and target ({}x{}) dimensions",
            target.0, target.1
        )));
    }
    if net_scale == 0 {
        return Err(Error::Config("passes requires net_scale >= 1".into()));
    }
    if width >= target.0 && height >= target.1 {
        return Ok(0);
    }
    if net_scale == 1 {
        return Ok(1);
    }
    let target_short = target.0.min(target.1);
    let mut count = 1usize;
    let mut short = width.min(height).saturating_mul(net_scale);
    while short <= target_short / 2 {
        count += 1;
        short = short.saturating_mul(net_scale);
    }
    Ok(count)
}

/// Plan the fewest uniform-sized tiles (multiple of [`ALIGN`], capped at [`TILE`]) covering `side`
/// with at least [`OVERLAP`] overlap between neighbors (`upscale_models/model.py::_tiles`).
pub fn plan_tiles(side: usize) -> TileAxisPlan {
    plan_tiles_with(side, TILE, OVERLAP, ALIGN)
}

/// Generalized [`plan_tiles`] with explicit `(tile, overlap, align)` parameters (useful for tests).
pub fn plan_tiles_with(side: usize, tile: usize, overlap: usize, align: usize) -> TileAxisPlan {
    assert!(tile > overlap, "tile ({tile}) must exceed overlap ({overlap})");
    assert!(align > 0, "align must be >= 1");
    strassen_media::tiling::plan_uniform_tiles(side, tile, overlap, align)
        .expect("validated plan_uniform_tiles invariants")
}

/// Plan a 2D tile grid for padded height `h` and width `w`.
pub fn plan_tiles_2d(h: usize, w: usize) -> TilePlan {
    TilePlan {
        rows: plan_tiles(h),
        cols: plan_tiles(w),
    }
}

/// Compute a tile's `[oh * ow]` separable linear blending weight ramp (`upscale_models/model.py::_ramp`).
///
/// Weight is `1.0` inside and rises linearly from `1 / (edge + 1)` to `edge / (edge + 1)` across
/// every overlap edge shared with a neighboring tile, where `edge = OVERLAP * scale`.
pub fn linear_ramp(
    oh: usize,
    ow: usize,
    has_top: bool,
    has_left: bool,
    has_bottom: bool,
    has_right: bool,
    scale: usize,
) -> Vec<f32> {
    linear_ramp_with_overlap(oh, ow, has_top, has_left, has_bottom, has_right, scale, OVERLAP)
}

/// Generalized [`linear_ramp`] with explicit input `overlap` in pixels.
#[allow(clippy::too_many_arguments)]
pub fn linear_ramp_with_overlap(
    oh: usize,
    ow: usize,
    has_top: bool,
    has_left: bool,
    has_bottom: bool,
    has_right: bool,
    scale: usize,
    overlap: usize,
) -> Vec<f32> {
    strassen_media::tiling::open_linear_ramp_2d(
        oh, ow, has_top, has_left, has_bottom, has_right, scale, overlap,
    )
}

/// Replicate-pad an NCHW `[1, C, H, W]` buffer on the bottom/right whenever `H < 16 || W < 16`.
///
/// Returns `(padded_nchw, padded_h, padded_w)`. Matches `F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")`.
pub fn replicate_pad_min16(
    nchw: &[f32],
    channels: usize,
    height: usize,
    width: usize,
) -> Result<(Vec<f32>, usize, usize)> {
    strassen_media::resize::replicate_pad_nchw_f32(nchw, channels, height, width, MIN_SIDE)
        .map_err(media_err)
}

/// Convert packed RGB8 `[H, W, 3]` pixels into NCHW `[1, 3, H, W]` `f32` normalized to `[0, 1]`.
pub fn rgb8_to_nchw_f32(rgb: &[u8], width: usize, height: usize) -> Result<Vec<f32>> {
    strassen_media::image::rgb8_to_nchw_f32(rgb, width, height).map_err(media_err)
}

/// Convert NCHW `[1, 3, H, W]` `f32` in `[0, 1]` back into packed RGB8 (`clamp(0,1)*255 -> round`).
pub fn nchw_f32_to_rgb8(nchw: &[f32], width: usize, height: usize) -> Result<Vec<u8>> {
    strassen_media::image::nchw_f32_to_rgb8(nchw, width, height).map_err(media_err)
}

/// Packed RGB8 image buffer (delegated to [`strassen_media::RgbImage`] with `strassen::Result` API).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbImage(pub strassen_media::RgbImage);

impl RgbImage {
    pub fn new(width: usize, height: usize, data: Vec<u8>) -> Result<Self> {
        strassen_media::RgbImage::new(width, height, data)
            .map(Self)
            .map_err(media_err)
    }
}

impl Deref for RgbImage {
    type Target = strassen_media::RgbImage;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for RgbImage {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

/// Packed RGBA8 image buffer (delegated to [`strassen_media::RgbaImage`] with `strassen::Result` API).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbaImage(pub strassen_media::RgbaImage);

impl RgbaImage {
    pub fn new(width: usize, height: usize, data: Vec<u8>) -> Result<Self> {
        strassen_media::RgbaImage::new(width, height, data)
            .map(Self)
            .map_err(media_err)
    }

    /// Split packed RGBA8 into an [`RgbImage`] and a single-channel alpha plane (`width * height`).
    pub fn split_rgb_alpha(&self) -> (RgbImage, Vec<u8>) {
        let (rgb, alpha) = self.0.split_rgb_alpha();
        (RgbImage(rgb), alpha)
    }
}

impl Deref for RgbaImage {
    type Target = strassen_media::RgbaImage;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for RgbaImage {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

/// Result of [`upscale_rgba_with_fn`] / end-to-end DAT2 upscaling.
///
/// Mirrors `upscale_models/__init__.py`: `alpha` is `Some(...)` if and only if the source alpha
/// channel's extrema are not `(255, 255)` (i.e. the input contains transparency).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpscaleOutput {
    pub width: usize,
    pub height: usize,
    pub passes: usize,
    pub rgb: Vec<u8>,
    pub alpha: Option<Vec<u8>>,
}

impl UpscaleOutput {
    /// Merge RGB (and optional alpha, defaulting to opaque `255`) into packed RGBA8 bytes.
    pub fn to_rgba8(&self) -> Vec<u8> {
        let pixels = self.width * self.height;
        let mut out = Vec::with_capacity(pixels * 4);
        match &self.alpha {
            Some(a) => {
                for (i, px) in self.rgb.as_chunks::<3>().0.iter().enumerate() {
                    out.extend_from_slice(px);
                    out.push(a[i]);
                }
            }
            None => {
                for px in self.rgb.as_chunks::<3>().0 {
                    out.extend_from_slice(px);
                    out.push(255);
                }
            }
        }
        out
    }
}

/// Separable Lanczos-3 resize (`a = 3`, matching PIL `Image.Resampling.LANCZOS`) for a single `u8` plane.
pub fn resize_lanczos3_plane_u8(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Result<Vec<u8>> {
    strassen_media::resize::resize_lanczos3_plane_u8(
        src,
        src_w,
        src_h,
        dst_w,
        dst_h,
        RoundingMode::TiesToEven,
    )
    .map_err(media_err)
}

/// Separable Lanczos-3 resize (`a = 3`, matching PIL `Image.Resampling.LANCZOS`) for packed RGB8.
pub fn resize_lanczos3_rgb8(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Result<Vec<u8>> {
    strassen_media::resize::resize_lanczos3_rgb8(
        src,
        src_w,
        src_h,
        dst_w,
        dst_h,
        RoundingMode::TiesToEven,
    )
    .map_err(media_err)
}

/// Full `upscale_image` orchestration over any RGB pass closure: multi-pass upscale + Lanczos-3
/// resize to `picture_size(resolution)` + alpha pass-through when `extrema != (255, 255)`.
///
/// When the input image already meets or exceeds `picture_size(resolution)` on both axes (e.g.,
/// `>= 8.3 MP` inputs targeting `2160p`), returns the input unchanged with `passes = 0` instead of
/// running a wasteful `net_scale` pass and shrinking it below source resolution.
pub fn upscale_rgba_with_fn(
    input: &RgbaImage,
    resolution: Resolution,
    net_scale: usize,
    mut run_rgb_pass: impl FnMut(&RgbImage) -> Result<RgbImage>,
) -> Result<UpscaleOutput> {
    let (target_w, target_h) = picture_size(input.width, input.height, resolution)?;
    let num_passes = passes(input.width, input.height, (target_w, target_h), net_scale)?;
    let (mut made, alpha) = input.split_rgb_alpha();
    if num_passes == 0 {
        let passthrough_alpha = match plane_extrema_u8(&alpha) {
            Some((255, 255)) | None => None,
            Some(_) => Some(alpha),
        };
        return Ok(UpscaleOutput {
            width: input.width,
            height: input.height,
            passes: 0,
            rgb: made.0.data,
            alpha: passthrough_alpha,
        });
    }
    for _ in 0..num_passes {
        made = run_rgb_pass(&made)?;
    }
    let resized_rgb = resize_lanczos3_rgb8(&made.data, made.width, made.height, target_w, target_h)?;
    let resized_alpha = match plane_extrema_u8(&alpha) {
        Some((255, 255)) | None => None,
        Some(_) => Some(resize_lanczos3_plane_u8(
            &alpha,
            input.width,
            input.height,
            target_w,
            target_h,
        )?),
    };
    Ok(UpscaleOutput {
        width: target_w,
        height: target_h,
        passes: num_passes,
        rgb: resized_rgb,
        alpha: resized_alpha,
    })
}
