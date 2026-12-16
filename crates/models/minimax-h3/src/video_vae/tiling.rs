//! Shared spatial tiling, temporal windowing, ImageNet pixel normalization, latent
//! normalization, IEEE-754 FP16 round-trip, and deterministic posterior sampling for
//! the 4-for-1 MiniMax-H3 Video/Image VAE (`minimax-h3`, `minimax-h3-image`,
//! `p-h3-image`, and `orbit` / Regenerate-2K).
//!
//! Strictly `#![forbid(unsafe_code)]`, using only `strassen::v1::*` primitives.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use strassen::ctx::StepCtx;
use strassen::nn::{cat, copy_into, gate_residual_in_place, scale_in_place};
use strassen::tensor::{DType, Tensor};
pub use strassen_components::fixture::{
    DeterministicNormalRng, f16_bits_to_f32, f32_to_f16_bits,
};

use crate::{MinimaxH3Error, Result};

// ============================================================================
// Canonical Constants (100% Parity with Diffusers `AutoencoderKLMiniMaxH3`)
// ============================================================================

/// ImageNet RGB channel mean used by MiniMax-H3 VAE pixel normalization.
pub const PIXEL_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
/// ImageNet RGB channel standard deviation used by MiniMax-H3 VAE pixel normalization.
pub const PIXEL_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Default spatial tile size in pixel space (`256 × 256`).
pub const TILE_SIZE: usize = 256;
/// Minimum spatial overlap between neighboring tiles in pixel space (`64` px).
pub const MIN_OVERLAP: usize = 64;

/// Spatial tiling plan for [`super::decoder::H3ViTDecoder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum H3SpatialDecodePlan {
    /// Decode the full latent spatial frame in a single tile batch without spatial stitching.
    ///
    /// Valid for production frames ONLY when `pix_h <= cfg.tile_size && pix_w <= cfg.tile_size`
    /// (`<= 256 × 256`). Decoding larger frames untiled on `H3ViTDecoder` triggers severe uniform
    /// `16 × 16` pixel checkerboard grid artifacts because the ViT decoder was trained strictly on
    /// canonical `256 × 256` spatial tiles.
    Untiled,
    /// Tile spatially with `(tile_size, min_overlap)` and linear ramp stitching (canonical
    /// production default is `tile_size = 256, min_overlap = 64` across all `H3DecoderMode`s).
    Tiled {
        tile_size: usize,
        min_overlap: usize,
    },
}

impl H3SpatialDecodePlan {
    /// Canonical conservative `256 × 256` spatial tiling with `64` px minimum overlap.
    #[inline]
    pub const fn canonical() -> Self {
        Self::Tiled {
            tile_size: TILE_SIZE,
            min_overlap: MIN_OVERLAP,
        }
    }

    /// Returns `true` when this plan tiles spatially rather than decoding full-frame untiled.
    #[inline]
    pub const fn is_tiled(self) -> bool {
        matches!(self, Self::Tiled { .. })
    }
}
/// Spatial compression ratio (`2 * 2 * 2 * 2 = 16`).
pub const SPATIAL_RATIO: usize = 16;
/// Temporal compression ratio for 3D video VAE (`1 * 2 * 2 * 1 * 1 * 1 = 4`).
pub const TEMPORAL_RATIO: usize = 4;

/// Pixel frames per encoder clip (`17`).
pub const CLIP_LENGTH: usize = 17;
/// Latent frames stepped per temporal decode chunk (`ceil(17 / 4) = 5`).
pub const TOKENS_CHUNK_SIZE: usize = 5;
/// Trailing latent frames dropped per video encode (`3`).
pub const TOKEN_DROP: usize = 3;
/// Latent overlap between adjacent temporal decode windows (`(-3) mod 5 = 2`).
pub const TOKEN_OVERLAP: usize = 2;
/// Latent frames per temporal decode window (`5 + 2 = 7`).
pub const TEMPORAL_WINDOW_TOKENS: usize = TOKENS_CHUNK_SIZE + TOKEN_OVERLAP;
/// Leading pixel frames trimmed from each decoded temporal chunk (`(-17) mod 4 = 3`).
pub const FRAME_PRE_PADDING: usize = 3;
/// Pixel frames linearly cross-faded between adjacent decoded `17`-frame windows (`2 * 4 - 3 = 5`).
pub const FRAME_OVERLAP: usize = 5;

/// Default latent channel count for MiniMax-H3 Video/Image VAE.
pub const DEFAULT_LATENT_CHANNELS: usize = 24;
/// Fixed deterministic seed used by Diffusers `encode_vae_condition` posterior sampling.
pub const CONDITION_POSTERIOR_SEED: u64 = 42;

/// Official per-channel `latents_mean` (24 channels) from `MiniMax-H3` `vae/config.json`.
pub const H3_VIDEO_LATENTS_MEAN: [f32; 24] = [
    0.858_090_34,
    -0.960_659_15,
    1.066_164,
    -0.509_032_55,
    -0.272_758_2,
    -1.367_541_4,
    -0.255_325_5,
    -0.269_075_54,
    -0.537_684_1,
    -0.046_409_73,
    0.665_737_03,
    0.196_901_28,
    -0.546_060_8,
    -0.403_534_2,
    -0.236_830_25,
    0.259_284_53,
    -0.301_339_45,
    0.211_341_99,
    -1.120_684_9,
    0.358_193_34,
    -0.042_251_438,
    0.260_483,
    0.228_640_93,
    0.705_603_2,
];

/// Official per-channel `latents_std` (24 channels) from `MiniMax-H3` `vae/config.json`.
pub const H3_VIDEO_LATENTS_STD: [f32; 24] = [
    1.222_377_4,
    1.276_726_4,
    1.683_177_5,
    1.754_945_5,
    1.563_621_6,
    2.194_143_5,
    0.965_313_8,
    1.056_988_6,
    0.841_948_9,
    0.772_995_3,
    1.895_593_8,
    0.946_841_84,
    0.799_680_95,
    0.449_889,
    0.719_74,
    0.693_629_3,
    2.961_095,
    2.769_42,
    3.049_618_5,
    2.108_805_4,
    3.276_226_3,
    3.162_735_7,
    2.281_681_3,
    2.612_784_4,
];

// ============================================================================
// Spatial Tiling (`_split_tiles` & `_stitch_tiles`)
// ============================================================================

pub use strassen_media::tiling::{
    CausalTemporalEncodePlan as TemporalEncodePlan, CausalTemporalWindow as TemporalWindow,
    TileGridPlan, TilePlan, linear_blend_weights,
};

/// Lay `TILE_SIZE` (`256`) tiles over `length` pixels with overlaps `>= MIN_OVERLAP` (`64`),
/// distributing excess slack round-robin in steps of `align` (default `16`).
///
/// Exact Rust port of Diffusers `AutoencoderKLMiniMaxH3._split_tiles`.
pub fn split_tiles(length: usize, align: usize) -> Result<TilePlan> {
    split_tiles_with(length, TILE_SIZE, MIN_OVERLAP, align)
}

/// Parameterized version of [`split_tiles`] accepting custom `tile_size` and `min_overlap`
/// (useful for both canonical `256/64/16` geometry and tiny synthetic unit tests).
pub fn split_tiles_with(
    length: usize,
    tile_size: usize,
    min_overlap: usize,
    align: usize,
) -> Result<TilePlan> {
    Ok(strassen_media::tiling::split_tiles_aligned(
        length,
        tile_size,
        min_overlap,
        align,
    )?)
}

/// Linearly blend the trailing `blend_extent` slices of `a` into the leading `blend_extent`
/// slices of `b` along `dim`, returning `cat([blended, b[blend_extent:]], dim)` — exact match
/// for Diffusers `AutoencoderKLMiniMaxH3._blend`.
pub fn blend_tensors(
    ctx: &StepCtx,
    a: &Tensor,
    b: &Tensor,
    blend_extent: usize,
    dim: isize,
) -> Result<Tensor> {
    let ndim = a.ndim();
    if ndim != b.ndim() {
        return Err(MinimaxH3Error::Geometry(format!(
            "blend_tensors rank mismatch: a={:?}, b={:?}",
            a.shape(),
            b.shape()
        )));
    }
    let axis = resolve_axis(dim, ndim)?;
    for ax in 0..ndim {
        if ax != axis && a.shape()[ax] != b.shape()[ax] {
            return Err(MinimaxH3Error::Geometry(format!(
                "blend_tensors non-blend axis {ax} mismatch: a={:?}, b={:?}",
                a.shape(),
                b.shape()
            )));
        }
    }

    let a_len = a.shape()[axis];
    let b_len = b.shape()[axis];
    let extent = blend_extent.min(a_len).min(b_len);
    if extent == 0 {
        return Ok(b.clone());
    }

    let a_tail = a.narrow(axis as isize, a_len - extent, extent)?;
    let b_head = b.narrow(axis as isize, 0, extent)?;

    let outer: usize = a.shape()[..axis].iter().copied().product();
    let inner: usize = a.shape()[axis + 1..].iter().copied().product();
    let (wa, wb) = linear_blend_weights(extent);
    let mut blend_shape = a.shape().to_vec();
    blend_shape[axis] = extent;

    // GPU-native BF16 linear ramp blend via `gate_residual_in_place` (zero GPU<->CPU syncs!).
    if ctx.engine().is_cuda() && a.dtype() == DType::Bf16 && b.dtype() == DType::Bf16 {
        let blended_t = ctx.scoped_out(blend_shape.as_slice(), DType::Bf16, |s, out| {
            let wa_t = s.from_host_f32_as_bf16(&wa, [extent])?;
            let wb_t = s.from_host_f32_as_bf16(&wb, [extent])?;
            if inner == 1 {
                let a_2d = a_tail.contiguous(s)?.view([outer, extent])?;
                let b_2d = b_head.contiguous(s)?.view([outer, extent])?;
                let mut acc = s.alloc([outer, extent], DType::Bf16)?;
                copy_into(s, &a_2d, &mut acc)?;
                scale_in_place(s, &mut acc, 0.0)?;
                gate_residual_in_place(s, &mut acc, &a_2d, Some(&wa_t))?;
                gate_residual_in_place(s, &mut acc, &b_2d, Some(&wb_t))?;
                let reshaped = acc.view(blend_shape.as_slice())?;
                copy_into(s, &reshaped, out)
            } else {
                let a_2d = a_tail
                    .contiguous(s)?
                    .view([outer, extent, inner])?
                    .permute(&[0, 2, 1])?
                    .contiguous(s)?
                    .view([outer * inner, extent])?;
                let b_2d = b_head
                    .contiguous(s)?
                    .view([outer, extent, inner])?
                    .permute(&[0, 2, 1])?
                    .contiguous(s)?
                    .view([outer * inner, extent])?;
                let mut acc = s.alloc([outer * inner, extent], DType::Bf16)?;
                copy_into(s, &a_2d, &mut acc)?;
                scale_in_place(s, &mut acc, 0.0)?;
                gate_residual_in_place(s, &mut acc, &a_2d, Some(&wa_t))?;
                gate_residual_in_place(s, &mut acc, &b_2d, Some(&wb_t))?;
                let restored = acc
                    .view([outer, inner, extent])?
                    .permute(&[0, 2, 1])?
                    .contiguous(s)?
                    .view(blend_shape.as_slice())?;
                copy_into(s, &restored, out)
            }
        })?;
        if extent == b_len {
            return Ok(blended_t);
        }
        let b_rest = b.narrow(axis as isize, extent, b_len - extent)?;
        return Ok(cat(ctx, &[&blended_t, &b_rest], axis as isize)?);
    }

    let a_vals = ctx.to_host_f32(&a_tail.contiguous(ctx)?)?;
    let b_vals = ctx.to_host_f32(&b_head.contiguous(ctx)?)?;

    let mut blended = vec![0.0f32; outer * extent * inner];
    for o in 0..outer {
        for pos in 0..extent {
            let w_a = wa[pos];
            let w_b = wb[pos];
            let base = (o * extent + pos) * inner;
            for k in 0..inner {
                let idx = base + k;
                blended[idx] = a_vals[idx] * w_a + b_vals[idx] * w_b;
            }
        }
    }

    let blended_t = upload_tensor_matching_dtype(ctx, &blended, &blend_shape, b.dtype())?;
    if extent == b_len {
        return Ok(blended_t);
    }
    let b_rest = b.narrow(axis as isize, extent, b_len - extent)?;
    Ok(cat(ctx, &[&blended_t, &b_rest], axis as isize)?)
}

/// Stitch a 2-D grid of tiles (`rows × cols`) along height (`dim = -2`) then width (`dim = -1`)
/// using linear ramp blending over `height_overlaps` and `width_overlaps`.
///
/// Supports both 4-D `[N, C, H, W]` and 5-D `[N, C, T, H, W]` tensors, matching Diffusers
/// `AutoencoderKLMiniMaxH3._stitch_tiles` byte-for-byte.
pub fn stitch_tiles(
    ctx: &StepCtx,
    tiles: &[Vec<Tensor>],
    height_overlaps: &[usize],
    width_overlaps: &[usize],
) -> Result<Tensor> {
    if tiles.is_empty() || tiles[0].is_empty() {
        return Err(MinimaxH3Error::Geometry(
            "stitch_tiles requires a non-empty tile grid".into(),
        ));
    }
    let num_rows = tiles.len();
    let num_cols = tiles[0].len();
    if height_overlaps.len() + 1 != num_rows {
        return Err(MinimaxH3Error::Geometry(format!(
            "stitch_tiles height_overlaps len {} != num_rows - 1 ({})",
            height_overlaps.len(),
            num_rows - 1
        )));
    }
    if width_overlaps.len() + 1 != num_cols {
        return Err(MinimaxH3Error::Geometry(format!(
            "stitch_tiles width_overlaps len {} != num_cols - 1 ({})",
            width_overlaps.len(),
            num_cols - 1
        )));
    }
    for (r, row) in tiles.iter().enumerate() {
        if row.len() != num_cols {
            return Err(MinimaxH3Error::Geometry(format!(
                "stitch_tiles row {r} has {} cols, expected {num_cols}",
                row.len()
            )));
        }
    }

    let mut result_rows = Vec::with_capacity(num_rows);
    for i in 0..num_rows {
        let mut result_row = Vec::with_capacity(num_cols);
        for j in 0..num_cols {
            let mut tile = tiles[i][j].clone();
            if i > 0 {
                tile = blend_tensors(ctx, &tiles[i - 1][j], &tile, height_overlaps[i - 1], -2)?;
            }
            if j > 0 {
                tile = blend_tensors(ctx, &tiles[i][j - 1], &tile, width_overlaps[j - 1], -1)?;
            }
            if i + 1 < num_rows {
                let h = tile.dim(-2)?;
                let trim = height_overlaps[i];
                if trim >= h {
                    return Err(MinimaxH3Error::Geometry(format!(
                        "stitch_tiles height overlap {trim} >= tile height {h}"
                    )));
                }
                tile = tile.narrow(-2, 0, h - trim)?;
            }
            if j + 1 < num_cols {
                let w = tile.dim(-1)?;
                let trim = width_overlaps[j];
                if trim >= w {
                    return Err(MinimaxH3Error::Geometry(format!(
                        "stitch_tiles width overlap {trim} >= tile width {w}"
                    )));
                }
                tile = tile.narrow(-1, 0, w - trim)?;
            }
            result_row.push(tile);
        }
        let row_refs: Vec<&Tensor> = result_row.iter().collect();
        let row_cat = if row_refs.len() == 1 {
            result_row.into_iter().next().unwrap()
        } else {
            cat(ctx, &row_refs, -1)?
        };
        result_rows.push(row_cat);
    }

    let rows_refs: Vec<&Tensor> = result_rows.iter().collect();
    if rows_refs.len() == 1 {
        Ok(result_rows.into_iter().next().unwrap())
    } else {
        Ok(cat(ctx, &rows_refs, -2)?)
    }
}

// ============================================================================
// Streaming Temporal Window Plan (1/4/4/4/4 Phase, 7->5 Latents, 17<->5 Blend)
// ============================================================================

/// Complete deterministic streaming temporal decode plan matching Diffusers
/// `AutoencoderKLMiniMaxH3._decode` and `packages/minimax-h3/vae_tiles.py`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct TemporalDecodePlan(pub strassen_media::tiling::CausalTemporalDecodePlan);

impl std::ops::Deref for TemporalDecodePlan {
    type Target = strassen_media::tiling::CausalTemporalDecodePlan;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl TemporalDecodePlan {
    /// Build the canonical MiniMax-H3 temporal decode plan (`clip_length=17`,
    /// `temporal_ratio=4`, `token_drop=3` -> `7`-latent windows stepping by `5`,
    /// `5`-frame linear crossfade between `17`-frame windows).
    pub fn canonical(num_latents: usize) -> Result<Self> {
        Self::with_params(num_latents, CLIP_LENGTH, TEMPORAL_RATIO, TOKEN_DROP)
    }

    /// Build a parameterized temporal decode plan.
    pub fn with_params(
        num_latents: usize,
        clip_length: usize,
        temporal_ratio: usize,
        token_drop: usize,
    ) -> Result<Self> {
        Ok(Self(
            strassen_media::tiling::CausalTemporalDecodePlan::with_params(
                num_latents,
                clip_length,
                temporal_ratio,
                token_drop,
            )?,
        ))
    }
}

// ============================================================================
// Latent Normalization, Pixel Normalization, FP16 Round-Trip & Posterior Sample
// ============================================================================

/// Per-channel latent mean/std statistics for `(z - mean) / std` and `z * std + mean`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LatentStats {
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
}

impl LatentStats {
    /// Canonical 24-channel MiniMax-H3 video VAE statistics.
    pub fn h3_video() -> Self {
        Self {
            mean: H3_VIDEO_LATENTS_MEAN.to_vec(),
            std: H3_VIDEO_LATENTS_STD.to_vec(),
        }
    }

    /// Identity statistics (`mean = 0`, `std = 1`) for synthetic / custom channel counts.
    pub fn identity(channels: usize) -> Self {
        Self {
            mean: vec![0.0; channels],
            std: vec![1.0; channels],
        }
    }

    pub fn new(mean: Vec<f32>, std: Vec<f32>) -> Result<Self> {
        if mean.is_empty() || mean.len() != std.len() {
            return Err(MinimaxH3Error::Config(format!(
                "LatentStats mean len ({}) must be positive and equal to std len ({})",
                mean.len(),
                std.len()
            )));
        }
        if std.iter().any(|&s| !s.is_finite() || s <= 0.0) {
            return Err(MinimaxH3Error::Config(
                "LatentStats std entries must all be finite and strictly positive".into(),
            ));
        }
        Ok(Self { mean, std })
    }

    #[inline]
    pub fn channels(&self) -> usize {
        self.mean.len()
    }

    /// Normalize channel-first `[B, C, ...]` values in-place: `(z - mean[c]) / std[c]`.
    pub fn normalize_slice_in_place(&self, data: &mut [f32], batch: usize) -> Result<()> {
        let c = self.channels();
        let bc = batch.checked_mul(c).ok_or_else(|| {
            MinimaxH3Error::Geometry("LatentStats normalize batch*channels overflow".into())
        })?;
        if bc == 0 || !data.len().is_multiple_of(bc) {
            return Err(MinimaxH3Error::Geometry(format!(
                "LatentStats normalize len {} not divisible by batch({batch}) * channels({c})",
                data.len()
            )));
        }
        let inner = data.len() / bc;
        for b in 0..batch {
            for ch in 0..c {
                let m = self.mean[ch];
                let inv_s = 1.0 / self.std[ch];
                let base = (b * c + ch) * inner;
                for v in &mut data[base..base + inner] {
                    *v = (*v - m) * inv_s;
                }
            }
        }
        Ok(())
    }

    /// Denormalize channel-first `[B, C, ...]` values in-place: `z * std[c] + mean[c]`.
    pub fn denormalize_slice_in_place(&self, data: &mut [f32], batch: usize) -> Result<()> {
        let c = self.channels();
        let bc = batch.checked_mul(c).ok_or_else(|| {
            MinimaxH3Error::Geometry("LatentStats denormalize batch*channels overflow".into())
        })?;
        if bc == 0 || !data.len().is_multiple_of(bc) {
            return Err(MinimaxH3Error::Geometry(format!(
                "LatentStats denormalize len {} not divisible by batch({batch}) * channels({c})",
                data.len()
            )));
        }
        let inner = data.len() / bc;
        for b in 0..batch {
            for ch in 0..c {
                let m = self.mean[ch];
                let s = self.std[ch];
                let base = (b * c + ch) * inner;
                for v in &mut data[base..base + inner] {
                    *v = (*v) * s + m;
                }
            }
        }
        Ok(())
    }

    /// Normalize a 4-D `[B, C, H, W]` or 5-D `[B, C, T, H, W]` latent tensor: `(z - mean) / std`.
    pub fn normalize_tensor(&self, ctx: &StepCtx, z: &Tensor) -> Result<Tensor> {
        validate_channel_first_latent(z, self.channels())?;
        let mut vals = ctx.to_host_f32(&z.contiguous(ctx)?)?;
        self.normalize_slice_in_place(&mut vals, z.dim(0)?)?;
        upload_tensor_matching_dtype(ctx, &vals, z.shape(), z.dtype())
    }

    /// Denormalize a 4-D `[B, C, H, W]` or 5-D `[B, C, T, H, W]` latent tensor: `z * std + mean`.
    pub fn denormalize_tensor(&self, ctx: &StepCtx, z: &Tensor) -> Result<Tensor> {
        validate_channel_first_latent(z, self.channels())?;
        let mut vals = ctx.to_host_f32(&z.contiguous(ctx)?)?;
        self.denormalize_slice_in_place(&mut vals, z.dim(0)?)?;
        upload_tensor_matching_dtype(ctx, &vals, z.shape(), z.dtype())
    }
}

fn validate_channel_first_latent(z: &Tensor, expected_c: usize) -> Result<()> {
    if z.ndim() != 4 && z.ndim() != 5 {
        return Err(MinimaxH3Error::Geometry(format!(
            "latent tensor must be 4D [B,C,H,W] or 5D [B,C,T,H,W], got {:?}",
            z.shape()
        )));
    }
    let c = z.dim(1)?;
    if c != expected_c {
        return Err(MinimaxH3Error::Geometry(format!(
            "latent channels {c} != expected {expected_c}"
        )));
    }
    Ok(())
}

/// Convert interleaved `RGB8` frames (`[T, H, W, 3]`) into ImageNet-normalized FP32 channel-first
/// `[1, 3, T, H, W]` values: `(rgb / 255.0 - PIXEL_MEAN[c]) / PIXEL_STD[c]`.
pub fn normalize_rgb8_frames_to_ncthw(
    rgb8: &[u8],
    frames: usize,
    height: usize,
    width: usize,
) -> Result<Vec<f32>> {
    let expected = frames
        .checked_mul(height)
        .and_then(|n| n.checked_mul(width))
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| MinimaxH3Error::Geometry("RGB8 frame buffer size overflow".into()))?;
    if rgb8.len() != expected {
        return Err(MinimaxH3Error::Geometry(format!(
            "RGB8 buffer len {} != expected {} ({frames}x{height}x{width}x3)",
            rgb8.len(),
            expected
        )));
    }
    let thw = frames * height * width;
    let mut out = vec![0.0f32; 3 * thw];
    let hw = height * width;
    for t in 0..frames {
        for y in 0..height {
            for x in 0..width {
                let src = ((t * height + y) * width + x) * 3;
                let dst_spatial = t * hw + y * width + x;
                for c in 0..3 {
                    let v = f32::from(rgb8[src + c]) / 255.0;
                    out[c * thw + dst_spatial] = (v - PIXEL_MEAN[c]) / PIXEL_STD[c];
                }
            }
        }
    }
    Ok(out)
}

/// Convert ImageNet-normalized FP32 `[1, 3, T, H, W]` (or `[3, T, H, W]`) values back to
/// interleaved `RGB8` (`[T, H, W, 3]`):
/// `((val * PIXEL_STD[c] + PIXEL_MEAN[c]).clamp(0, 1) * 255.0).round().clamp(0, 255) as u8`.
pub fn denormalize_ncthw_to_rgb8_frames(
    ncthw: &[f32],
    frames: usize,
    height: usize,
    width: usize,
) -> Result<Vec<u8>> {
    let thw = frames
        .checked_mul(height)
        .and_then(|n| n.checked_mul(width))
        .ok_or_else(|| MinimaxH3Error::Geometry("pixel frame dimensions overflow".into()))?;
    let expected = thw
        .checked_mul(3)
        .ok_or_else(|| MinimaxH3Error::Geometry("pixel buffer size overflow".into()))?;
    if ncthw.len() != expected {
        return Err(MinimaxH3Error::Geometry(format!(
            "NCTHW pixel buffer len {} != expected {} (3x{frames}x{height}x{width})",
            ncthw.len(),
            expected
        )));
    }
    let mut out = vec![0u8; expected];
    if expected == 0 {
        return Ok(out);
    }
    let hw = height * width;
    let frame_rgb_bytes = hw * 3;
    let r_plane = &ncthw[0..thw];
    let g_plane = &ncthw[thw..2 * thw];
    let b_plane = &ncthw[2 * thw..3 * thw];
    out.par_chunks_mut(frame_rgb_bytes)
        .enumerate()
        .for_each(|(t, frame_out)| {
            let t_off = t * hw;
            for p in 0..hw {
                let idx = t_off + p;
                let dst = p * 3;
                let r = (r_plane[idx] * PIXEL_STD[0] + PIXEL_MEAN[0]).clamp(0.0, 1.0);
                let g = (g_plane[idx] * PIXEL_STD[1] + PIXEL_MEAN[1]).clamp(0.0, 1.0);
                let b = (b_plane[idx] * PIXEL_STD[2] + PIXEL_MEAN[2]).clamp(0.0, 1.0);
                frame_out[dst] = (r * 255.0).round().clamp(0.0, 255.0) as u8;
                frame_out[dst + 1] = (g * 255.0).round().clamp(0.0, 255.0) as u8;
                frame_out[dst + 2] = (b * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        });
    Ok(out)
}

/// Round-trip an `f32` value through IEEE-754 FP16 (`x.to(torch.float16).float()`).
#[inline]
pub fn round_trip_f16_f32(val: f32) -> f32 {
    f16_bits_to_f32(f32_to_f16_bits(val))
}

/// Apply IEEE-754 FP16 round-trip in-place across a slice (used by condition encoding).
pub fn round_trip_f16_slice(values: &mut [f32]) {
    for v in values {
        *v = round_trip_f16_f32(*v);
    }
}

/// Apply IEEE-754 FP16 round-trip to a tensor (`to(fp16).to(fp32)`), preserving tensor dtype.
pub fn round_trip_f16_tensor(ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
    let mut vals = ctx.to_host_f32(&x.contiguous(ctx)?)?;
    round_trip_f16_slice(&mut vals);
    upload_tensor_matching_dtype(ctx, &vals, x.shape(), x.dtype())
}

/// Sample from a diagonal Gaussian posterior `[B, 2*C, ...]` using deterministic `seed`
/// (`CONDITION_POSTERIOR_SEED = 42` for reference encoding):
/// `z = mu + exp(0.5 * clamp(logvar, -30.0, 20.0)) * eps`.
pub fn sample_posterior_f32(
    moments: &[f32],
    batch: usize,
    latent_channels: usize,
    inner_elems: usize,
    seed: u64,
) -> Result<Vec<f32>> {
    let expected = batch
        .checked_mul(2 * latent_channels)
        .and_then(|n| n.checked_mul(inner_elems))
        .ok_or_else(|| MinimaxH3Error::Geometry("posterior moments size overflow".into()))?;
    if moments.len() != expected {
        return Err(MinimaxH3Error::Geometry(format!(
            "posterior moments len {} != expected {} ({batch}x{}x{inner_elems})",
            moments.len(),
            expected,
            2 * latent_channels
        )));
    }
    let plane = latent_channels * inner_elems;
    let mut out = vec![0.0f32; batch * plane];
    let mut rng = DeterministicNormalRng::new(seed);
    for b in 0..batch {
        let mu_base = b * 2 * plane;
        let lv_base = mu_base + plane;
        let dst_base = b * plane;
        for i in 0..plane {
            let mu = moments[mu_base + i];
            let lv = moments[lv_base + i].clamp(-30.0, 20.0);
            let std = (0.5 * lv).exp();
            let eps = rng.next_f32();
            out[dst_base + i] = mu + std * eps;
        }
    }
    Ok(out)
}

/// Sample a `[B, C, ...]` latent tensor from `[B, 2*C, ...]` `moments` using `seed`.
pub fn sample_posterior_tensor(
    ctx: &StepCtx,
    moments: &Tensor,
    seed: u64,
) -> Result<Tensor> {
    if moments.ndim() < 3 {
        return Err(MinimaxH3Error::Geometry(format!(
            "moments must have rank >= 3 [B, 2*C, ...], got {:?}",
            moments.shape()
        )));
    }
    let batch = moments.dim(0)?;
    let two_c = moments.dim(1)?;
    if two_c == 0 || !two_c.is_multiple_of(2) {
        return Err(MinimaxH3Error::Geometry(format!(
            "moments channel dim {two_c} must be positive and even"
        )));
    }
    let latent_c = two_c / 2;
    let inner: usize = moments.shape()[2..].iter().copied().product();
    let vals = ctx.to_host_f32(&moments.contiguous(ctx)?)?;
    let sampled = sample_posterior_f32(&vals, batch, latent_c, inner, seed)?;
    let mut out_shape = moments.shape().to_vec();
    out_shape[1] = latent_c;
    upload_tensor_matching_dtype(ctx, &sampled, &out_shape, moments.dtype())
}

/// Extract posterior mean (`.mode()`) `[B, C, ...]` from `[B, 2*C, ...]` `moments`.
pub fn posterior_mode_tensor(ctx: &StepCtx, moments: &Tensor) -> Result<Tensor> {
    if moments.ndim() < 3 {
        return Err(MinimaxH3Error::Geometry(format!(
            "moments must have rank >= 3 [B, 2*C, ...], got {:?}",
            moments.shape()
        )));
    }
    let two_c = moments.dim(1)?;
    if two_c == 0 || !two_c.is_multiple_of(2) {
        return Err(MinimaxH3Error::Geometry(format!(
            "moments channel dim {two_c} must be positive and even"
        )));
    }
    let mean = moments.narrow(1, 0, two_c / 2)?;
    Ok(mean.contiguous(ctx)?)
}

/// Upload an `f32` buffer into a `Tensor` matching target `dtype` (`F32` or `Bf16`).
pub(crate) fn upload_tensor_matching_dtype(
    ctx: &StepCtx,
    data: &[f32],
    shape: &[usize],
    dtype: DType,
) -> Result<Tensor> {
    match dtype {
        DType::F32 => Ok(ctx.from_host_f32(data, shape)?),
        DType::Bf16 => Ok(ctx.from_host_f32_as_bf16(data, shape)?),
        other => Err(MinimaxH3Error::Runtime(format!(
            "unsupported VAE tensor dtype {other}; expected f32 or bf16"
        ))),
    }
}

fn resolve_axis(dim: isize, ndim: usize) -> Result<usize> {
    let idx = if dim < 0 { dim + ndim as isize } else { dim };
    if idx < 0 || idx >= ndim as isize {
        return Err(MinimaxH3Error::Geometry(format!(
            "axis {dim} out of bounds for rank {ndim}"
        )));
    }
    Ok(idx as usize)
}
