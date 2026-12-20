//! 1D RoPE, partial/proportional RoPE, and 3D M-RoPE (`Contiguous` & `Interleaved`) builders
//! on Strassen (`cr-401`, `cr-418`).

#![forbid(unsafe_code)]

use strassen::ctx::StepCtx;
use strassen::nn::{RopeLayout, RopeTable};
use strassen::{Error, Result};

use crate::config::MropeLayout;

/// Build standard 1D or 3D M-RoPE `[pos_t, pos_h, pos_w]` coordinates for a sequence containing
/// optional vision `<|image_pad|>` runs aligned to post-merge `(grid_t, grid_h, grid_w)` grids.
///
/// For pure text (`merged_grids.is_empty()`), all three axes equal `[0, 1, ..., seq_len - 1]`.
pub fn build_mrope_positions(
    token_ids: &[u32],
    image_pad_id: Option<u32>,
    merged_grids: &[(usize, usize, usize)],
) -> Result<[Vec<i64>; 3]> {
    let seq_len = token_ids.len();
    if merged_grids.is_empty() || image_pad_id.is_none() {
        let ramp: Vec<i64> = (0..seq_len as i64).collect();
        return Ok([ramp.clone(), ramp.clone(), ramp]);
    }
    let pad_id = image_pad_id.expect("checked above");
    let mut pos_t = Vec::with_capacity(seq_len);
    let mut pos_h = Vec::with_capacity(seq_len);
    let mut pos_w = Vec::with_capacity(seq_len);

    let mut cur_idx = 0usize;
    let mut grid_idx = 0usize;
    let mut next_pos = 0i64;

    while cur_idx < seq_len {
        if token_ids[cur_idx] == pad_id && grid_idx < merged_grids.len() {
            let (gt, gh, gw) = merged_grids[grid_idx];
            let n_vis = gt * gh * gw;
            if cur_idx + n_vis > seq_len
                || !token_ids[cur_idx..cur_idx + n_vis]
                    .iter()
                    .all(|&id| id == pad_id)
            {
                return Err(Error::Config(format!(
                    "M-RoPE grid #{grid_idx} ({gt}x{gh}x{gw}={n_vis}) does not match contiguous image_pad run at offset {cur_idx}"
                )));
            }
            for t in 0..gt {
                for h in 0..gh {
                    for w in 0..gw {
                        pos_t.push(next_pos + t as i64);
                        pos_h.push(next_pos + h as i64);
                        pos_w.push(next_pos + w as i64);
                    }
                }
            }
            let span = gt.max(gh).max(gw) as i64;
            next_pos += span;
            cur_idx += n_vis;
            grid_idx += 1;
        } else {
            pos_t.push(next_pos);
            pos_h.push(next_pos);
            pos_w.push(next_pos);
            next_pos += 1;
            cur_idx += 1;
        }
    }

    if grid_idx != merged_grids.len() {
        return Err(Error::Config(format!(
            "M-RoPE consumed {grid_idx} vision grids, expected {}",
            merged_grids.len()
        )));
    }
    Ok([pos_t, pos_h, pos_w])
}

/// Gemma-4 proportional RoPE `freq_factors` (`[1.0; rotary_dim/2] + [1e30; tail]`).
pub fn build_proportional_rope_freqs_f32(head_dim: usize, rotary_dim: usize) -> Vec<f32> {
    let half = head_dim / 2;
    let mut freqs = vec![1.0_f32; (rotary_dim / 2).min(half)];
    freqs.resize(half, 1e30_f32);
    freqs
}

/// Build a [`RopeTable`] (`RopeLayout::SplitHalf`) for a decoder attention layer.
#[allow(clippy::too_many_arguments)]
pub fn build_layer_rope_table(
    ctx: &StepCtx, seq_len: usize, head_dim: usize, rotary_dim: usize, rope_theta: f64,
    proportional_rope: bool, mrope_layout: MropeLayout, mrope_section: [usize; 3],
    positions_3d: Option<&[Vec<i64>; 3]>,
) -> Result<RopeTable> {
    build_layer_rope_table_with_layout(
        ctx, seq_len, head_dim, rotary_dim, rope_theta, proportional_rope,
        mrope_layout, mrope_section, positions_3d, RopeLayout::SplitHalf,
    )
}

/// Variant of [`build_layer_rope_table`] with explicit [`RopeLayout`] (`SplitHalf` vs `Interleaved`).
#[allow(clippy::too_many_arguments)]
pub fn build_layer_rope_table_with_layout(
    ctx: &StepCtx, seq_len: usize, head_dim: usize, rotary_dim: usize, rope_theta: f64,
    proportional_rope: bool, mrope_layout: MropeLayout, mrope_section: [usize; 3],
    positions_3d: Option<&[Vec<i64>; 3]>, rope_layout: RopeLayout,
) -> Result<RopeTable> {
    if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) || rotary_dim > head_dim {
        return Err(Error::Config(format!(
            "build_layer_rope_table: invalid rotary_dim={rotary_dim} for head_dim={head_dim}"
        )));
    }

    if proportional_rope {
        // Gemma4 full-attention proportional RoPE: base frequencies span full `head_dim`,
        // keeping the first `rotary_dim / 2` pairs active and suppressing the tail (`angle = 0`).
        let half = head_dim / 2;
        let active_pairs = (rotary_dim / 2).min(half);
        let mut cos_vals = Vec::with_capacity(seq_len * half);
        let mut sin_vals = Vec::with_capacity(seq_len * half);
        let inv_freq: Vec<f64> = (0..half)
            .map(|i| {
                if i < active_pairs {
                    1.0 / rope_theta.powf((2 * i) as f64 / (head_dim as f64))
                } else {
                    0.0
                }
            })
            .collect();
        for pos in 0..seq_len {
            let p = positions_3d.map_or(pos as f64, |p3| p3[0][pos] as f64);
            for &freq in &inv_freq {
                let angle = p * freq;
                cos_vals.push(angle.cos() as f32);
                sin_vals.push(angle.sin() as f32);
            }
        }
        let cos = ctx.from_host_f32(&cos_vals, [seq_len, half])?;
        let sin = ctx.from_host_f32(&sin_vals, [seq_len, half])?;
        return RopeTable::from_cos_sin(cos, sin, head_dim, rope_layout);
    }

    let half = rotary_dim / 2;
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| 1.0 / rope_theta.powf((2 * i) as f64 / (rotary_dim as f64)))
        .collect();

    let mut cos_vals = Vec::with_capacity(seq_len * half);
    let mut sin_vals = Vec::with_capacity(seq_len * half);

    match (mrope_layout, positions_3d) {
        (MropeLayout::None, None) => {
            return RopeTable::from_1d(ctx, seq_len, rotary_dim, rope_theta, rope_layout);
        }
        (MropeLayout::None, Some(pos3)) => {
            if pos3[0].len() != seq_len {
                return Err(Error::Config(format!(
                    "RoPE positions len {} != seq_len {seq_len}",
                    pos3[0].len()
                )));
            }
            for &pos in &pos3[0] {
                let p = pos as f64;
                for &freq in &inv_freq {
                    let angle = p * freq;
                    cos_vals.push(angle.cos() as f32);
                    sin_vals.push(angle.sin() as f32);
                }
            }
        }
        (MropeLayout::Contiguous, Some(pos3)) => {
            validate_pos3(pos3, seq_len)?;
            let t_end = mrope_section[0].min(half);
            let h_end = (t_end + mrope_section[1]).min(half);
            for ((&raw0, &raw1), &raw2) in pos3[0].iter().zip(&pos3[1]).zip(&pos3[2]) {
                let p0 = raw0 as f64;
                let p1 = raw1 as f64;
                let p2 = raw2 as f64;
                for (i, &freq) in inv_freq.iter().enumerate() {
                    let p = if i < t_end {
                        p0
                    } else if i < h_end {
                        p1
                    } else {
                        p2
                    };
                    let angle = p * freq;
                    cos_vals.push(angle.cos() as f32);
                    sin_vals.push(angle.sin() as f32);
                }
            }
        }
        (MropeLayout::Interleaved, Some(pos3)) => {
            validate_pos3(pos3, seq_len)?;
            let h_limit = mrope_section[1] * 3;
            let w_limit = mrope_section[2] * 3;
            for ((&raw0, &raw1), &raw2) in pos3[0].iter().zip(&pos3[1]).zip(&pos3[2]) {
                let p0 = raw0 as f64;
                let p1 = raw1 as f64;
                let p2 = raw2 as f64;
                for (i, &freq) in inv_freq.iter().enumerate() {
                    let p = if i % 3 == 1 && i < h_limit {
                        p1
                    } else if i % 3 == 2 && i < w_limit {
                        p2
                    } else {
                        p0
                    };
                    let angle = p * freq;
                    cos_vals.push(angle.cos() as f32);
                    sin_vals.push(angle.sin() as f32);
                }
            }
        }
        (MropeLayout::Contiguous | MropeLayout::Interleaved, None) => {
            // Pure-text default where t == h == w == 0..seq_len reduces identically to 1D RoPE.
            return RopeTable::from_1d(ctx, seq_len, rotary_dim, rope_theta, rope_layout);
        }
    }

    let cos = ctx.from_host_f32(&cos_vals, [seq_len, half])?;
    let sin = ctx.from_host_f32(&sin_vals, [seq_len, half])?;
    RopeTable::from_cos_sin(cos, sin, rotary_dim, rope_layout)
}

fn validate_pos3(pos3: &[Vec<i64>; 3], seq_len: usize) -> Result<()> {
    if pos3[0].len() != seq_len || pos3[1].len() != seq_len || pos3[2].len() != seq_len {
        return Err(Error::Config(format!(
            "3D M-RoPE position axis lengths [{}, {}, {}] do not match seq_len={seq_len}",
            pos3[0].len(),
            pos3[1].len(),
            pos3[2].len()
        )));
    }
    Ok(())
}
