//! Shared spatial tiling, temporal windowing, ImageNet pixel normalization, latent
//! normalization, IEEE-754 FP16 round-trip, and deterministic posterior sampling for
//! the 4-for-1 MiniMax-H3 Video/Image VAE (`minimax-h3`, `minimax-h3-image`,
//! `p-h3-image`, and `orbit` / Regenerate-2K).

use std::sync::OnceLock;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
pub use strassen_components::fixture::{
    DeterministicNormalRng, f16_bits_to_f32, f32_to_f16_bits,
};
pub use strassen_media::tiling::{
    CausalTemporalEncodePlan as TemporalEncodePlan, CausalTemporalWindow as TemporalWindow,
    TileGridPlan, TilePlan, linear_blend_weights,
};

use crate::{MinimaxH3Error, Result};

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
    0.858_090_34, -0.960_659_15, 1.066_164, -0.509_032_55, -0.272_758_2, -1.367_541_4,
    -0.255_325_5, -0.269_075_54, -0.537_684_1, -0.046_409_73, 0.665_737_03, 0.196_901_28,
    -0.546_060_8, -0.403_534_2, -0.236_830_25, 0.259_284_53, -0.301_339_45, 0.211_341_99,
    -1.120_684_9, 0.358_193_34, -0.042_251_438, 0.260_483, 0.228_640_93, 0.705_603_2,
];

/// Official per-channel `latents_std` (24 channels) from `MiniMax-H3` `vae/config.json`.
pub const H3_VIDEO_LATENTS_STD: [f32; 24] = [
    1.222_377_4, 1.276_726_4, 1.683_177_5, 1.754_945_5, 1.563_621_6, 2.194_143_5, 0.965_313_8,
    1.056_988_6, 0.841_948_9, 0.772_995_3, 1.895_593_8, 0.946_841_84, 0.799_680_95, 0.449_889,
    0.719_74, 0.693_629_3, 2.961_095, 2.769_42, 3.049_618_5, 2.108_805_4, 3.276_226_3, 3.162_735_7,
    2.281_681_3, 2.612_784_4,
];

/// Spatial tiling plan for the MiniMax-H3 ViT decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum H3SpatialDecodePlan {
    /// Valid ONLY when `pix_h <= cfg.tile_size && pix_w <= cfg.tile_size` (`<= 256 × 256`).
    Untiled,
    /// Canonical `256 × 256` spatial tiling with linear ramp stitching (`min_overlap = 64`).
    Tiled { tile_size: usize, min_overlap: usize },
}

impl H3SpatialDecodePlan {
    #[inline]
    pub const fn canonical() -> Self {
        Self::Tiled {
            tile_size: TILE_SIZE,
            min_overlap: MIN_OVERLAP,
        }
    }

    #[inline]
    pub const fn is_tiled(self) -> bool {
        matches!(self, Self::Tiled { .. })
    }
}

pub fn split_tiles(length: usize, align: usize) -> Result<TilePlan> {
    split_tiles_with(length, TILE_SIZE, MIN_OVERLAP, align)
}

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

fn resolve_axis(dim: isize, ndim: usize) -> Result<usize> {
    let idx = if dim < 0 { dim + ndim as isize } else { dim };
    if idx < 0 || idx >= ndim as isize {
        return Err(MinimaxH3Error::Geometry(format!(
            "axis {dim} out of bounds for rank {ndim}"
        )));
    }
    Ok(idx as usize)
}

/// Extract a contiguous sub-slice `[start .. start + len]` along `axis` from an N-D `f32` buffer.
pub fn slice_axis_f32(
    data: &[f32],
    shape: &[usize],
    dim: isize,
    start: usize,
    len: usize,
) -> Result<(Vec<f32>, Vec<usize>)> {
    let axis = resolve_axis(dim, shape.len())?;
    let axis_len = shape[axis];
    if start + len > axis_len {
        return Err(MinimaxH3Error::Geometry(format!(
            "slice_axis_f32 range {start}..{} out of bounds for axis {axis} len {axis_len}",
            start + len
        )));
    }
    let outer: usize = shape[..axis].iter().copied().product();
    let inner: usize = shape[axis + 1..].iter().copied().product();
    let mut out = vec![0.0f32; outer * len * inner];
    let src_stride = axis_len * inner;
    let dst_stride = len * inner;
    if outer >= 2 && out.len() >= 1_000_000 {
        out.par_chunks_mut(dst_stride).enumerate().for_each(|(o, dst)| {
            let src_off = o * src_stride + start * inner;
            dst.copy_from_slice(&data[src_off..src_off + dst_stride]);
        });
    } else {
        for o in 0..outer {
            let src_off = o * src_stride + start * inner;
            let dst_off = o * dst_stride;
            out[dst_off..dst_off + dst_stride]
                .copy_from_slice(&data[src_off..src_off + dst_stride]);
        }
    }
    let mut out_shape = shape.to_vec();
    out_shape[axis] = len;
    Ok((out, out_shape))
}

/// Concatenate N-D `f32` buffers along `dim`.
pub fn concat_axis_f32(
    parts: &[(&[f32], &[usize])],
    dim: isize,
) -> Result<(Vec<f32>, Vec<usize>)> {
    if parts.is_empty() {
        return Err(MinimaxH3Error::Geometry("concat_axis_f32 requires >= 1 input".into()));
    }
    let ndim = parts[0].1.len();
    let axis = resolve_axis(dim, ndim)?;
    let mut total_axis = 0usize;
    for (_, sh) in parts {
        if sh.len() != ndim {
            return Err(MinimaxH3Error::Geometry("concat_axis_f32 rank mismatch".into()));
        }
        for ax in 0..ndim {
            if ax != axis && sh[ax] != parts[0].1[ax] {
                return Err(MinimaxH3Error::Geometry(format!(
                    "concat_axis_f32 non-concat axis {ax} mismatch: {:?} vs {:?}",
                    sh, parts[0].1
                )));
            }
        }
        total_axis += sh[axis];
    }
    let outer: usize = parts[0].1[..axis].iter().copied().product();
    let inner: usize = parts[0].1[axis + 1..].iter().copied().product();
    let mut out_shape = parts[0].1.to_vec();
    out_shape[axis] = total_axis;
    let mut out = vec![0.0f32; outer * total_axis * inner];
    let dst_stride = total_axis * inner;
    for o in 0..outer {
        let mut cursor = 0usize;
        for (buf, sh) in parts {
            let chunk = sh[axis] * inner;
            let src_off = o * chunk;
            let dst_off = o * dst_stride + cursor;
            out[dst_off..dst_off + chunk].copy_from_slice(&buf[src_off..src_off + chunk]);
            cursor += chunk;
        }
    }
    Ok((out, out_shape))
}

/// Linearly blend trailing `blend_extent` slices of `a` into leading `blend_extent` slices of `b`
/// along `dim`, returning `cat([blended, b[blend_extent:]], dim)`.
pub fn blend_f32(
    a: &[f32],
    a_shape: &[usize],
    b: &[f32],
    b_shape: &[usize],
    blend_extent: usize,
    dim: isize,
) -> Result<(Vec<f32>, Vec<usize>)> {
    if a_shape.len() != b_shape.len() {
        return Err(MinimaxH3Error::Geometry(format!(
            "blend_f32 rank mismatch: a={a_shape:?}, b={b_shape:?}"
        )));
    }
    let axis = resolve_axis(dim, a_shape.len())?;
    for ax in 0..a_shape.len() {
        if ax != axis && a_shape[ax] != b_shape[ax] {
            return Err(MinimaxH3Error::Geometry(format!(
                "blend_f32 axis {ax} mismatch: a={a_shape:?}, b={b_shape:?}"
            )));
        }
    }
    let a_len = a_shape[axis];
    let b_len = b_shape[axis];
    let extent = blend_extent.min(a_len).min(b_len);
    if extent == 0 {
        return Ok((b.to_vec(), b_shape.to_vec()));
    }
    let outer: usize = a_shape[..axis].iter().copied().product();
    let inner: usize = a_shape[axis + 1..].iter().copied().product();
    let (wa, wb) = linear_blend_weights(extent);
    let mut out = b.to_vec();
    let a_stride = a_len * inner;
    let b_stride = b_len * inner;
    if outer >= 2 && out.len() >= 1_000_000 {
        out.par_chunks_mut(b_stride).enumerate().for_each(|(o, dst_o)| {
            for pos in 0..extent {
                let (w_a, w_b) = (wa[pos], wb[pos]);
                let a_off = o * a_stride + (a_len - extent + pos) * inner;
                let b_off = pos * inner;
                for k in 0..inner {
                    dst_o[b_off + k] = a[a_off + k] * w_a + dst_o[b_off + k] * w_b;
                }
            }
        });
    } else {
        for o in 0..outer {
            for pos in 0..extent {
                let (w_a, w_b) = (wa[pos], wb[pos]);
                let a_off = o * a_stride + (a_len - extent + pos) * inner;
                let b_off = o * b_stride + pos * inner;
                for k in 0..inner {
                    out[b_off + k] = a[a_off + k] * w_a + b[b_off + k] * w_b;
                }
            }
        }
    }
    Ok((out, b_shape.to_vec()))
}

/// Stitch a 2-D grid of `f32` tiles (`rows × cols`) along height (`dim = -2`) then width
/// (`dim = -1`) using linear ramp blending over `height_overlaps` and `width_overlaps`.
pub fn stitch_tiles_f32(
    tiles: &[Vec<(Vec<f32>, Vec<usize>)>],
    height_overlaps: &[usize],
    width_overlaps: &[usize],
) -> Result<(Vec<f32>, Vec<usize>)> {
    if tiles.is_empty() || tiles[0].is_empty() {
        return Err(MinimaxH3Error::Geometry(
            "stitch_tiles_f32 requires a non-empty tile grid".into(),
        ));
    }
    let num_rows = tiles.len();
    let num_cols = tiles[0].len();
    if height_overlaps.len() + 1 != num_rows || width_overlaps.len() + 1 != num_cols {
        return Err(MinimaxH3Error::Geometry(format!(
            "stitch_tiles_f32 overlap counts ({}, {}) != ({}, {})",
            height_overlaps.len(),
            width_overlaps.len(),
            num_rows - 1,
            num_cols - 1
        )));
    }
    let mut result_rows: Vec<(Vec<f32>, Vec<usize>)> = Vec::with_capacity(num_rows);
    for i in 0..num_rows {
        let mut result_row: Vec<(Vec<f32>, Vec<usize>)> = Vec::with_capacity(num_cols);
        for j in 0..num_cols {
            let mut tile = tiles[i][j].clone();
            if i > 0 {
                let (prev_buf, prev_sh) = &tiles[i - 1][j];
                tile = blend_f32(prev_buf, prev_sh, &tile.0, &tile.1, height_overlaps[i - 1], -2)?;
            }
            if j > 0 {
                let (prev_buf, prev_sh) = &tiles[i][j - 1];
                tile = blend_f32(prev_buf, prev_sh, &tile.0, &tile.1, width_overlaps[j - 1], -1)?;
            }
            if i + 1 < num_rows {
                let h = tile.1[tile.1.len() - 2];
                let trim = height_overlaps[i];
                if trim >= h {
                    return Err(MinimaxH3Error::Geometry(format!(
                        "stitch_tiles_f32 height overlap {trim} >= tile height {h}"
                    )));
                }
                tile = slice_axis_f32(&tile.0, &tile.1, -2, 0, h - trim)?;
            }
            if j + 1 < num_cols {
                let w = tile.1[tile.1.len() - 1];
                let trim = width_overlaps[j];
                if trim >= w {
                    return Err(MinimaxH3Error::Geometry(format!(
                        "stitch_tiles_f32 width overlap {trim} >= tile width {w}"
                    )));
                }
                tile = slice_axis_f32(&tile.0, &tile.1, -1, 0, w - trim)?;
            }
            result_row.push(tile);
        }
        let row_cat = if result_row.len() == 1 {
            result_row.into_iter().next().unwrap()
        } else {
            let refs: Vec<(&[f32], &[usize])> =
                result_row.iter().map(|(d, s)| (d.as_slice(), s.as_slice())).collect();
            concat_axis_f32(&refs, -1)?
        };
        result_rows.push(row_cat);
    }
    if result_rows.len() == 1 {
        Ok(result_rows.into_iter().next().unwrap())
    } else {
        let refs: Vec<(&[f32], &[usize])> =
            result_rows.iter().map(|(d, s)| (d.as_slice(), s.as_slice())).collect();
        concat_axis_f32(&refs, -2)
    }
}

/// Cached 65,536-entry IEEE-754 binary16 -> binary32 lookup table for branchless Fp16 tile reads.
fn f16_to_f32_lut() -> &'static [f32] {
    static LUT: OnceLock<Vec<f32>> = OnceLock::new();
    LUT.get_or_init(|| (0..65_536u32).map(|b| f16_bits_to_f32(b as u16)).collect())
}

/// Zero-copy single-pass Rayon spatial tile stitch directly from batched raw 16-bit (`BF16` or
/// `FP16`) bytes (`[num_rows * num_cols, C, T, th, tw]` for 5D video or `[num_rows * num_cols, C, th, tw]`
/// for 4D image) into a contiguous `f32` `[1, C, T, pix_h, pix_w]` / `[1, C, pix_h, pix_w]` buffer.
///
/// Mathematically identical to [`stitch_tiles_f32`] while eliminating `to_f32()`, per-tile
/// `slice_axis_f32()`, and intermediate row/column `blend_f32()`/`concat_axis_f32()` allocations.
pub fn stitch_batched_tiles_16bit_to_ncthw_f32(
    raw_16bit: &[u8],
    is_fp16: bool,
    tile_batch_shape: &[usize],
    num_rows: usize,
    num_cols: usize,
    height_overlaps: &[usize],
    width_overlaps: &[usize],
) -> Result<(Vec<f32>, Vec<usize>)> {
    let ndim = tile_batch_shape.len();
    if ndim != 4 && ndim != 5 {
        return Err(MinimaxH3Error::Geometry(format!(
            "stitch_batched_tiles_16bit_to_ncthw_f32 expects 4D or 5D shape, got {tile_batch_shape:?}"
        )));
    }
    let num_tiles = num_rows * num_cols;
    if tile_batch_shape[0] != num_tiles {
        return Err(MinimaxH3Error::Geometry(format!(
            "batched tile count {} != {num_rows}x{num_cols}",
            tile_batch_shape[0]
        )));
    }
    if height_overlaps.len() + 1 != num_rows || width_overlaps.len() + 1 != num_cols {
        return Err(MinimaxH3Error::Geometry(format!(
            "stitch_batched_tiles_16bit overlap counts ({}, {}) != ({}, {})",
            height_overlaps.len(),
            width_overlaps.len(),
            num_rows - 1,
            num_cols - 1
        )));
    }
    let th = tile_batch_shape[ndim - 2];
    let tw = tile_batch_shape[ndim - 1];
    let planes: usize = tile_batch_shape[1..ndim - 2].iter().copied().product();
    let tile_hw = th * tw;
    let tile_stride = planes * tile_hw;
    let expected_bytes = num_tiles * tile_stride * 2;
    if raw_16bit.len() != expected_bytes {
        return Err(MinimaxH3Error::Geometry(format!(
            "16-bit tile buffer len {} != expected {expected_bytes}",
            raw_16bit.len()
        )));
    }

    let mut row_eff = Vec::with_capacity(num_rows);
    let mut row_base = Vec::with_capacity(num_rows);
    let mut pix_h = 0usize;
    for r in 0..num_rows {
        let trim = if r + 1 < num_rows { height_overlaps[r] } else { 0 };
        if trim >= th {
            return Err(MinimaxH3Error::Geometry(format!(
                "height overlap {trim} >= tile height {th}"
            )));
        }
        row_base.push(pix_h);
        let eff = th - trim;
        row_eff.push(eff);
        pix_h += eff;
    }

    let mut col_eff = Vec::with_capacity(num_cols);
    let mut col_base = Vec::with_capacity(num_cols);
    let mut pix_w = 0usize;
    for c in 0..num_cols {
        let trim = if c + 1 < num_cols { width_overlaps[c] } else { 0 };
        if trim >= tw {
            return Err(MinimaxH3Error::Geometry(format!(
                "width overlap {trim} >= tile width {tw}"
            )));
        }
        col_base.push(pix_w);
        let eff = tw - trim;
        col_eff.push(eff);
        pix_w += eff;
    }

    let y_weights: Vec<(Vec<f32>, Vec<f32>)> = height_overlaps
        .iter()
        .map(|&ov| linear_blend_weights(ov))
        .collect();
    let x_weights: Vec<(Vec<f32>, Vec<f32>)> = width_overlaps
        .iter()
        .map(|&ov| linear_blend_weights(ov))
        .collect();

    let f16_lut = is_fp16.then(f16_to_f32_lut);
    let read_val = |elem_idx: usize| -> f32 {
        let b = elem_idx * 2;
        let bits = u16::from_le_bytes([raw_16bit[b], raw_16bit[b + 1]]);
        match f16_lut {
            Some(lut) => lut[bits as usize],
            None => f32::from_bits(u32::from(bits) << 16),
        }
    };

    let out_plane = pix_h * pix_w;
    let mut out = vec![0.0f32; planes * out_plane];
    out.par_chunks_mut(out_plane).enumerate().for_each(|(p, dst_plane)| {
        let p_off = p * tile_hw;
        for r in 0..num_rows {
            let ov_y = if r > 0 { height_overlaps[r - 1] } else { 0 };
            let y0_out = row_base[r];
            for ly in 0..row_eff[r] {
                let dst_row = &mut dst_plane[(y0_out + ly) * pix_w..(y0_out + ly + 1) * pix_w];
                let blend_y = r > 0 && ly < ov_y;
                let (wy_a, wy_b) = if blend_y {
                    (y_weights[r - 1].0[ly], y_weights[r - 1].1[ly])
                } else {
                    (0.0, 1.0)
                };
                let prev_ly = if blend_y { th - ov_y + ly } else { 0 };
                for c in 0..num_cols {
                    let ov_x = if c > 0 { width_overlaps[c - 1] } else { 0 };
                    let x0_out = col_base[c];
                    let tile_cur_row = (r * num_cols + c) * tile_stride + p_off + ly * tw;
                    let tile_up_row = if blend_y {
                        ((r - 1) * num_cols + c) * tile_stride + p_off + prev_ly * tw
                    } else {
                        0
                    };
                    let tile_left_row = if c > 0 {
                        (r * num_cols + (c - 1)) * tile_stride + p_off + ly * tw + (tw - ov_x)
                    } else {
                        0
                    };
                    let dst_seg = &mut dst_row[x0_out..x0_out + col_eff[c]];
                    if !blend_y && c == 0 {
                        for lx in 0..col_eff[c] {
                            dst_seg[lx] = read_val(tile_cur_row + lx);
                        }
                    } else if !blend_y {
                        let (wx_a, wx_b) = (&x_weights[c - 1].0, &x_weights[c - 1].1);
                        let ov_len = ov_x.min(col_eff[c]);
                        for lx in 0..ov_len {
                            let cur = read_val(tile_cur_row + lx);
                            let left = read_val(tile_left_row + lx);
                            dst_seg[lx] = left * wx_a[lx] + cur * wx_b[lx];
                        }
                        for lx in ov_len..col_eff[c] {
                            dst_seg[lx] = read_val(tile_cur_row + lx);
                        }
                    } else if c == 0 {
                        for lx in 0..col_eff[c] {
                            let cur = read_val(tile_cur_row + lx);
                            let up = read_val(tile_up_row + lx);
                            dst_seg[lx] = up * wy_a + cur * wy_b;
                        }
                    } else {
                        let (wx_a, wx_b) = (&x_weights[c - 1].0, &x_weights[c - 1].1);
                        let ov_len = ov_x.min(col_eff[c]);
                        for lx in 0..ov_len {
                            let cur = read_val(tile_cur_row + lx);
                            let up = read_val(tile_up_row + lx);
                            let v = up * wy_a + cur * wy_b;
                            let left = read_val(tile_left_row + lx);
                            dst_seg[lx] = left * wx_a[lx] + v * wx_b[lx];
                        }
                        for lx in ov_len..col_eff[c] {
                            let cur = read_val(tile_cur_row + lx);
                            let up = read_val(tile_up_row + lx);
                            dst_seg[lx] = up * wy_a + cur * wy_b;
                        }
                    }
                }
            }
        }
    });

    let mut out_shape = tile_batch_shape.to_vec();
    out_shape[0] = 1;
    out_shape[ndim - 2] = pix_h;
    out_shape[ndim - 1] = pix_w;
    Ok((out, out_shape))
}

/// Complete deterministic streaming temporal decode plan matching Diffusers
/// `AutoencoderKLMiniMaxH3._decode`.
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
    pub fn canonical(num_latents: usize) -> Result<Self> {
        Self::with_params(num_latents, CLIP_LENGTH, TEMPORAL_RATIO, TOKEN_DROP)
    }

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

/// Per-channel latent mean/std statistics for `(z - mean) / std` and `z * std + mean`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LatentStats {
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
}

impl LatentStats {
    pub fn h3_video() -> Self {
        Self {
            mean: H3_VIDEO_LATENTS_MEAN.to_vec(),
            std: H3_VIDEO_LATENTS_STD.to_vec(),
        }
    }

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

    pub fn normalize_slice_in_place(&self, data: &mut [f32], batch: usize) -> Result<()> {
        let c = self.channels();
        let bc = batch
            .checked_mul(c)
            .ok_or_else(|| MinimaxH3Error::Geometry("LatentStats batch*channels overflow".into()))?;
        if bc == 0 || !data.len().is_multiple_of(bc) {
            return Err(MinimaxH3Error::Geometry(format!(
                "LatentStats normalize len {} not divisible by batch({batch}) * channels({c})",
                data.len()
            )));
        }
        let inner = data.len() / bc;
        for b in 0..batch {
            for ch in 0..c {
                let (m, inv_s) = (self.mean[ch], 1.0 / self.std[ch]);
                let base = (b * c + ch) * inner;
                for v in &mut data[base..base + inner] {
                    *v = (*v - m) * inv_s;
                }
            }
        }
        Ok(())
    }

    pub fn denormalize_slice_in_place(&self, data: &mut [f32], batch: usize) -> Result<()> {
        let c = self.channels();
        let bc = batch
            .checked_mul(c)
            .ok_or_else(|| MinimaxH3Error::Geometry("LatentStats batch*channels overflow".into()))?;
        if bc == 0 || !data.len().is_multiple_of(bc) {
            return Err(MinimaxH3Error::Geometry(format!(
                "LatentStats denormalize len {} not divisible by batch({batch}) * channels({c})",
                data.len()
            )));
        }
        let inner = data.len() / bc;
        for b in 0..batch {
            for ch in 0..c {
                let (m, s) = (self.mean[ch], self.std[ch]);
                let base = (b * c + ch) * inner;
                for v in &mut data[base..base + inner] {
                    *v = (*v) * s + m;
                }
            }
        }
        Ok(())
    }
}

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
    let hw = height * width;
    let mut out = vec![0.0f32; 3 * thw];
    if expected == 0 {
        return Ok(out);
    }
    let (r_plane, gb_planes) = out.split_at_mut(thw);
    let (g_plane, b_plane) = gb_planes.split_at_mut(thw);
    let inv_std = [1.0 / PIXEL_STD[0], 1.0 / PIXEL_STD[1], 1.0 / PIXEL_STD[2]];
    r_plane
        .par_chunks_mut(hw)
        .zip(g_plane.par_chunks_mut(hw))
        .zip(b_plane.par_chunks_mut(hw))
        .enumerate()
        .for_each(|(t, ((rf, gf), bf))| {
            let src_frame = &rgb8[t * hw * 3..(t + 1) * hw * 3];
            for p in 0..hw {
                let s = p * 3;
                rf[p] = (f32::from(src_frame[s]) / 255.0 - PIXEL_MEAN[0]) * inv_std[0];
                gf[p] = (f32::from(src_frame[s + 1]) / 255.0 - PIXEL_MEAN[1]) * inv_std[1];
                bf[p] = (f32::from(src_frame[s + 2]) / 255.0 - PIXEL_MEAN[2]) * inv_std[2];
            }
        });
    Ok(out)
}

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
    let (r_p, g_p, b_p) = (&ncthw[0..thw], &ncthw[thw..2 * thw], &ncthw[2 * thw..3 * thw]);
    out.par_chunks_mut(hw * 3).enumerate().for_each(|(t, frame_out)| {
        let t_off = t * hw;
        for p in 0..hw {
            let (idx, dst) = (t_off + p, p * 3);
            let r = (r_p[idx] * PIXEL_STD[0] + PIXEL_MEAN[0]).clamp(0.0, 1.0);
            let g = (g_p[idx] * PIXEL_STD[1] + PIXEL_MEAN[1]).clamp(0.0, 1.0);
            let b = (b_p[idx] * PIXEL_STD[2] + PIXEL_MEAN[2]).clamp(0.0, 1.0);
            frame_out[dst] = (r * 255.0).round().clamp(0.0, 255.0) as u8;
            frame_out[dst + 1] = (g * 255.0).round().clamp(0.0, 255.0) as u8;
            frame_out[dst + 2] = (b * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    });
    Ok(out)
}

fn bf16_imagenet_to_rgb8_lut() -> &'static [u8] {
    static LUT: OnceLock<Vec<u8>> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = vec![0u8; 3 * 65_536];
        for c in 0..3 {
            let (std_c, mean_c) = (PIXEL_STD[c], PIXEL_MEAN[c]);
            let row = &mut table[c * 65_536..(c + 1) * 65_536];
            for (bits, slot) in row.iter_mut().enumerate() {
                let v = f32::from_bits((bits as u32) << 16);
                let norm = (v * std_c + mean_c).clamp(0.0, 1.0);
                *slot = (norm * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
        table
    })
}

/// Fast Rayon 3×65,536 LUT conversion of contiguous BF16 `[1, 3, T, H, W]` bytes to `RGB8`.
pub fn denormalize_bf16_ncthw_bytes_to_rgb8_frames(
    raw_bf16: &[u8],
    frames: usize,
    height: usize,
    width: usize,
) -> Result<Vec<u8>> {
    let thw = frames
        .checked_mul(height)
        .and_then(|n| n.checked_mul(width))
        .ok_or_else(|| MinimaxH3Error::Geometry("pixel frame dimensions overflow".into()))?;
    let expected_elems = thw
        .checked_mul(3)
        .ok_or_else(|| MinimaxH3Error::Geometry("pixel buffer size overflow".into()))?;
    let expected_bytes = expected_elems
        .checked_mul(2)
        .ok_or_else(|| MinimaxH3Error::Geometry("BF16 pixel buffer byte size overflow".into()))?;
    if raw_bf16.len() != expected_bytes {
        return Err(MinimaxH3Error::Geometry(format!(
            "BF16 NCTHW pixel buffer len {} != expected {expected_bytes}",
            raw_bf16.len()
        )));
    }
    let mut out = vec![0u8; expected_elems];
    if expected_elems == 0 {
        return Ok(out);
    }
    let lut = bf16_imagenet_to_rgb8_lut();
    let (r_lut, g_lut, b_lut) = (&lut[0..65_536], &lut[65_536..131_072], &lut[131_072..196_608]);
    let (plane_bytes, hw) = (thw * 2, height * width);
    let (r_p, g_p, b_p) = (
        &raw_bf16[0..plane_bytes],
        &raw_bf16[plane_bytes..2 * plane_bytes],
        &raw_bf16[2 * plane_bytes..],
    );
    out.par_chunks_mut(hw * 3).enumerate().for_each(|(t, frame_out)| {
        let t_off = t * hw * 2;
        let (rf, gf, bf) = (
            &r_p[t_off..t_off + hw * 2],
            &g_p[t_off..t_off + hw * 2],
            &b_p[t_off..t_off + hw * 2],
        );
        for p in 0..hw {
            let (boff, dst) = (p * 2, p * 3);
            frame_out[dst] = r_lut[u16::from_le_bytes([rf[boff], rf[boff + 1]]) as usize];
            frame_out[dst + 1] = g_lut[u16::from_le_bytes([gf[boff], gf[boff + 1]]) as usize];
            frame_out[dst + 2] = b_lut[u16::from_le_bytes([bf[boff], bf[boff + 1]]) as usize];
        }
    });
    Ok(out)
}

#[inline]
pub fn round_trip_f16_f32(val: f32) -> f32 {
    f16_bits_to_f32(f32_to_f16_bits(val))
}

pub fn round_trip_f16_slice(values: &mut [f32]) {
    for v in values {
        *v = round_trip_f16_f32(*v);
    }
}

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
            out[dst_base + i] = mu + (0.5 * lv).exp() * rng.next_f32();
        }
    }
    Ok(out)
}
