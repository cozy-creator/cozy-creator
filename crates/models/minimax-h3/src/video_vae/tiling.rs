//! Shared spatial tiling, temporal windowing, ImageNet pixel normalization, latent
//! normalization, IEEE-754 FP16 round-trip, and deterministic posterior sampling for
//! the 4-for-1 MiniMax-H3 Video/Image VAE (`minimax-h3`, `minimax-h3-image`,
//! `p-h3-image`, and `orbit` / Regenerate-2K).
//!
//! Strictly `#![forbid(unsafe_code)]`, using only `strassen::v1::*` primitives.

use serde::{Deserialize, Serialize};
use strassen::v1::ctx::StepCtx;
use strassen::v1::nn::cat;
use strassen::v1::tensor::{DType, Tensor};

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

/// 1-D spatial tile decomposition returned by [`split_tiles`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TilePlan {
    /// Start coordinate (in pixels) of each tile along the axis.
    pub starts: Vec<usize>,
    /// Length (in pixels) of each tile along the axis.
    pub lengths: Vec<usize>,
    /// Overlap (in pixels) between tile `i` and tile `i + 1` (`len == starts.len() - 1`).
    pub overlaps: Vec<usize>,
}

impl TilePlan {
    #[inline]
    pub fn num_tiles(&self) -> usize {
        self.starts.len()
    }

    /// True if every tile along this axis has identical length.
    #[inline]
    pub fn uniform_lengths(&self) -> bool {
        self.lengths
            .first()
            .is_none_or(|&first| self.lengths.iter().all(|&l| l == first))
    }

    /// Divide all pixel-space overlaps by `spatial_ratio` to obtain latent-space overlaps.
    pub fn latent_overlaps(&self, spatial_ratio: usize) -> Result<Vec<usize>> {
        if spatial_ratio == 0 {
            return Err(MinimaxH3Error::Geometry(
                "spatial_ratio must be positive".into(),
            ));
        }
        for &ov in &self.overlaps {
            if !ov.is_multiple_of(spatial_ratio) {
                return Err(MinimaxH3Error::Geometry(format!(
                    "tile overlap {ov} is not divisible by spatial_ratio {spatial_ratio}"
                )));
            }
        }
        Ok(self.overlaps.iter().map(|&ov| ov / spatial_ratio).collect())
    }
}

/// 2-D spatial tile grid plan across height and width.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TileGridPlan {
    pub y: TilePlan,
    pub x: TilePlan,
}

impl TileGridPlan {
    pub fn build(
        height: usize,
        width: usize,
        tile_size: usize,
        min_overlap: usize,
        align: usize,
    ) -> Result<Self> {
        Ok(Self {
            y: split_tiles_with(height, tile_size, min_overlap, align)?,
            x: split_tiles_with(width, tile_size, min_overlap, align)?,
        })
    }

    #[inline]
    pub fn num_rows(&self) -> usize {
        self.y.num_tiles()
    }

    #[inline]
    pub fn num_cols(&self) -> usize {
        self.x.num_tiles()
    }

    #[inline]
    pub fn num_tiles(&self) -> usize {
        self.num_rows() * self.num_cols()
    }

    #[inline]
    pub fn all_tiles_same_size(&self) -> bool {
        self.y.uniform_lengths() && self.x.uniform_lengths()
    }
}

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
    if length == 0 {
        return Err(MinimaxH3Error::Geometry(
            "split_tiles length must be positive".into(),
        ));
    }
    if tile_size == 0 || align == 0 {
        return Err(MinimaxH3Error::Geometry(format!(
            "split_tiles tile_size ({tile_size}) and align ({align}) must be positive"
        )));
    }
    if min_overlap >= tile_size {
        return Err(MinimaxH3Error::Geometry(format!(
            "split_tiles min_overlap ({min_overlap}) must be strictly less than tile_size ({tile_size})"
        )));
    }
    if !length.is_multiple_of(align) {
        return Err(MinimaxH3Error::Geometry(format!(
            "split_tiles length ({length}) must be a multiple of align ({align})"
        )));
    }
    if tile_size >= length {
        return Ok(TilePlan {
            starts: vec![0],
            lengths: vec![length],
            overlaps: Vec::new(),
        });
    }
    if !tile_size.is_multiple_of(align) || !min_overlap.is_multiple_of(align) {
        return Err(MinimaxH3Error::Geometry(format!(
            "split_tiles tile_size ({tile_size}) and min_overlap ({min_overlap}) must be multiples of align ({align}) when length ({length}) > tile_size"
        )));
    }

    let mut num_tiles = length.div_ceil(tile_size);
    while tile_size * num_tiles < min_overlap * (num_tiles - 1) + length {
        num_tiles += 1;
    }

    let num_gaps = num_tiles - 1;
    let mut overlaps = vec![min_overlap; num_gaps];
    let total_overlap: usize = overlaps.iter().sum();
    let remaining = tile_size * num_tiles - total_overlap - length;
    let steps = remaining / align;
    for i in 0..steps {
        overlaps[i % num_gaps] += align;
    }

    let mut starts = Vec::with_capacity(num_tiles);
    starts.push(0);
    for &ov in &overlaps {
        let prev = *starts.last().unwrap_or(&0);
        starts.push(prev + tile_size - ov);
    }

    Ok(TilePlan {
        starts,
        lengths: vec![tile_size; num_tiles],
        overlaps,
    })
}

/// Linear cross-fade weights `(weight_a, weight_b)` of length `extent`:
/// `weight_a[i] = 1 - i / extent`, `weight_b[i] = i / extent` (`weight_a[i] + weight_b[i] == 1.0`).
pub fn linear_blend_weights(extent: usize) -> (Vec<f32>, Vec<f32>) {
    let mut wa = Vec::with_capacity(extent);
    let mut wb = Vec::with_capacity(extent);
    let denom = extent as f32;
    for i in 0..extent {
        let b = (i as f32) / denom;
        wa.push(1.0 - b);
        wb.push(b);
    }
    (wa, wb)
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

    let a_vals = ctx.to_host_f32(&a_tail.contiguous(ctx)?)?;
    let b_vals = ctx.to_host_f32(&b_head.contiguous(ctx)?)?;

    let outer: usize = a.shape()[..axis].iter().copied().product();
    let inner: usize = a.shape()[axis + 1..].iter().copied().product();
    let (wa, wb) = linear_blend_weights(extent);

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

    let mut blend_shape = a.shape().to_vec();
    blend_shape[axis] = extent;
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

/// One temporal latent slice decoded into a `clip` window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TemporalWindow {
    pub chunk_index: usize,
    pub latent_start: usize,
    pub latent_end: usize,
}

impl TemporalWindow {
    #[inline]
    pub fn latent_len(&self) -> usize {
        self.latent_end - self.latent_start
    }
}

/// Complete deterministic streaming temporal decode plan matching Diffusers
/// `AutoencoderKLMiniMaxH3._decode` and `packages/minimax-h3/vae_tiles.py`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TemporalDecodePlan {
    pub clip_length: usize,
    pub temporal_ratio: usize,
    pub token_drop: usize,
    pub tokens_chunk_size: usize,
    pub token_overlap: usize,
    pub frame_pre_padding: usize,
    pub frame_overlap: usize,
    pub chunk_num_frames: usize,
    pub input_latents: usize,
    pub pad_tokens: usize,
    pub pad_frames: usize,
    pub windows: Vec<TemporalWindow>,
    pub output_frames: usize,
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
        if num_latents == 0 {
            return Err(MinimaxH3Error::Geometry(
                "TemporalDecodePlan requires num_latents >= 1".into(),
            ));
        }
        if clip_length == 0 || temporal_ratio == 0 {
            return Err(MinimaxH3Error::Geometry(format!(
                "clip_length ({clip_length}) and temporal_ratio ({temporal_ratio}) must be positive"
            )));
        }

        let frame_pre_padding = (temporal_ratio - (clip_length % temporal_ratio)) % temporal_ratio;
        let tokens_chunk_size = clip_length.div_ceil(temporal_ratio);
        if token_drop >= tokens_chunk_size {
            return Err(MinimaxH3Error::Geometry(format!(
                "TemporalDecodePlan token_drop ({token_drop}) must be strictly less than tokens_chunk_size ({tokens_chunk_size})"
            )));
        }
        let token_overlap =
            (tokens_chunk_size - (token_drop % tokens_chunk_size)) % tokens_chunk_size;
        let frame_overlap = (token_overlap * temporal_ratio).saturating_sub(frame_pre_padding);
        let chunk_num_frames = tokens_chunk_size * temporal_ratio;

        let num_tokens = num_latents + token_drop;
        let mut pad_tokens =
            (tokens_chunk_size - (num_tokens % tokens_chunk_size)) % tokens_chunk_size;
        let min_total_tokens = tokens_chunk_size * (1 + usize::from(token_drop > 0));
        if num_tokens + pad_tokens < min_total_tokens {
            pad_tokens = min_total_tokens - num_tokens;
        }
        let total_padded_tokens = num_tokens + pad_tokens;
        let num_chunks = total_padded_tokens / tokens_chunk_size - usize::from(token_drop > 0);

        let window_len = tokens_chunk_size + token_overlap;
        let mut windows = Vec::with_capacity(num_chunks);
        for i in 0..num_chunks {
            let start = i * tokens_chunk_size;
            windows.push(TemporalWindow {
                chunk_index: i,
                latent_start: start,
                latent_end: start + window_len,
            });
        }

        let intra_tail = clip_length % temporal_ratio;
        let mut pad_frames = 0usize;
        for k in 0..pad_tokens {
            if intra_tail != 0 && (num_latents + k).is_multiple_of(tokens_chunk_size) {
                pad_frames += intra_tail;
            } else {
                pad_frames += temporal_ratio;
            }
        }

        // Each chunk emits `clip_length` frames (`chunk_num_frames - frame_pre_padding`), and when
        // `token_drop > 0`, the final trailing overlap adds `frame_overlap` frames.
        let uncropped_frames =
            num_chunks * clip_length + usize::from(token_drop > 0) * frame_overlap;
        let output_frames = uncropped_frames.saturating_sub(pad_frames);

        Ok(Self {
            clip_length,
            temporal_ratio,
            token_drop,
            tokens_chunk_size,
            token_overlap,
            frame_pre_padding,
            frame_overlap,
            chunk_num_frames,
            input_latents: num_latents,
            pad_tokens,
            pad_frames,
            windows,
            output_frames,
        })
    }

    /// Number of pixel frames produced by each latent slot `k` in a `1/4/4/4/4` VAE phase.
    pub fn latent_frame_span(&self, latent_index: usize) -> usize {
        let intra_tail = self.clip_length % self.temporal_ratio;
        if intra_tail != 0 && latent_index.is_multiple_of(self.tokens_chunk_size) {
            intra_tail
        } else {
            self.temporal_ratio
        }
    }
}

/// Temporal clip plan for causal 3D video encoding (`T == 1` image fast-path vs `17`-frame clips).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TemporalEncodePlan {
    pub input_frames: usize,
    pub clip_length: usize,
    pub pad_frames: usize,
    pub num_clips: usize,
    pub token_drop: usize,
    pub single_frame: bool,
}

impl TemporalEncodePlan {
    pub fn build(input_frames: usize, clip_length: usize, token_drop: usize) -> Result<Self> {
        if input_frames == 0 {
            return Err(MinimaxH3Error::Geometry(
                "TemporalEncodePlan requires input_frames >= 1".into(),
            ));
        }
        if clip_length == 0 {
            return Err(MinimaxH3Error::Geometry(
                "TemporalEncodePlan requires clip_length >= 1".into(),
            ));
        }
        if input_frames == 1 {
            return Ok(Self {
                input_frames: 1,
                clip_length,
                pad_frames: 0,
                num_clips: 1,
                token_drop: 0,
                single_frame: true,
            });
        }
        let pad_frames = (clip_length - (input_frames % clip_length)) % clip_length;
        let num_clips = (input_frames + pad_frames) / clip_length;
        Ok(Self {
            input_frames,
            clip_length,
            pad_frames,
            num_clips,
            token_drop,
            single_frame: false,
        })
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
    let hw = height * width;
    for t in 0..frames {
        for y in 0..height {
            for x in 0..width {
                let src_spatial = t * hw + y * width + x;
                let dst = ((t * height + y) * width + x) * 3;
                for c in 0..3 {
                    let unnorm = (ncthw[c * thw + src_spatial] * PIXEL_STD[c] + PIXEL_MEAN[c])
                        .clamp(0.0, 1.0);
                    out[dst + c] = (unnorm * 255.0).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
    Ok(out)
}

/// Exact IEEE-754 binary32 -> binary16 (round-to-nearest-even) conversion in safe Rust.
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        // Inf or NaN.
        if mant == 0 {
            return sign | 0x7C00;
        }
        let payload = ((mant >> 13) as u16) | 0x0200;
        return sign | 0x7C00 | payload;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00; // Overflow -> Inf
    }
    if unbiased < -25 {
        return sign; // Strictly below half the smallest subnormal (2^-25) -> signed zero
    }
    if unbiased < -14 {
        // Subnormal binary16.
        let shift = (-14 - unbiased) as u32;
        let full_mant = mant | 0x0080_0000;
        let total_shift = shift + 13;
        let half_mant = full_mant >> total_shift;
        let rem_mask = (1u32 << total_shift) - 1;
        let rem = full_mant & rem_mask;
        let halfway = 1u32 << (total_shift - 1);
        let rounded = if rem > halfway || (rem == halfway && (half_mant & 1) != 0) {
            half_mant + 1
        } else {
            half_mant
        };
        return sign | (rounded as u16);
    }

    // Normal binary16.
    let f16_exp = (unbiased + 15) as u32;
    let half_mant = mant >> 13;
    let rem = mant & 0x1FFF;
    let mut combined = (f16_exp << 10) | half_mant;
    if rem > 0x1000 || (rem == 0x1000 && (half_mant & 1) != 0) {
        combined += 1;
    }
    sign | (combined as u16)
}

/// Exact IEEE-754 binary16 -> binary32 conversion in safe Rust.
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);

    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal -> normalize.
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            let f32_exp = ((e + 127) as u32) << 23;
            sign | f32_exp | (m << 13)
        }
    } else if exp == 31 {
        if mant == 0 {
            sign | 0x7F80_0000
        } else {
            sign | 0x7FC0_0000 | (mant << 13)
        }
    } else {
        let f32_exp = (exp + 112) << 23;
        sign | f32_exp | (mant << 13)
    };
    f32::from_bits(f32_bits)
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

/// Deterministic standard-normal `N(0, 1)` stream driven by SplitMix64 + Box-Muller.
#[derive(Debug, Clone)]
pub struct DeterministicNormalRng {
    state: u64,
    spare: Option<f64>,
}

impl DeterministicNormalRng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed,
            spare: None,
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_open_unit(&mut self) -> f64 {
        // Uniform in (0, 1) with 53-bit precision, guaranteed strictly positive for `ln`.
        let u = (self.next_u64() >> 11) as f64;
        (u + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Draw one `N(0, 1)` variate.
    pub fn next_f32(&mut self) -> f32 {
        if let Some(s) = self.spare.take() {
            return s as f32;
        }
        let u1 = self.next_open_unit();
        let u2 = self.next_open_unit();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        self.spare = Some(r * theta.sin());
        (r * theta.cos()) as f32
    }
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
