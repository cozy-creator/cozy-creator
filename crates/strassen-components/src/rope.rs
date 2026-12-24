//! Shared 3D/4D RoPE position builders, persistent [`RopeTable`] cloning, and aliasing checks.

use strassen::ctx::StepCtx;
use strassen::nn::{self, RopeLayout, RopeTable};
use strassen::tensor::{StorageRef, Tensor};

use crate::{Error, Result};

/// Build row-major 3D `(t, y, x)` RoPE coordinate vectors for `frames × (0..height) × (0..width)`.
pub fn grid_3d_positions(frames: &[f32], height: usize, width: usize) -> Result<Vec<Vec<f32>>> {
    let total = frames
        .len()
        .checked_mul(height)
        .and_then(|n| n.checked_mul(width))
        .ok_or_else(|| Error::Config("grid_3d_positions token count overflow".into()))?;
    let mut positions = Vec::with_capacity(total);
    for &t in frames {
        for y in 0..height {
            let yf = y as f32;
            for x in 0..width {
                positions.push(vec![t, yf, x as f32]);
            }
        }
    }
    Ok(positions)
}

/// Build a 3D `(t, y, x)` multi-axis [`RopeTable`] over `frames × (0..height) × (0..width)`.
pub fn build_3d_grid_rope(
    ctx: &StepCtx,
    frames: &[f32],
    height: usize,
    width: usize,
    axes_dims: [usize; 3],
    theta: f64,
    layout: RopeLayout,
) -> Result<RopeTable> {
    let positions = grid_3d_positions(frames, height, width)?;
    RopeTable::from_nd_axes(ctx, &positions, &axes_dims, theta, layout)
}

/// FLUX.2 4D RoPE position IDs `(t, h, w, l)` for a packed image latent grid: `[time, r, c, 0]`.
pub fn flux2_grid_positions(rows: u32, cols: u32, time: u32) -> Vec<[u32; 4]> {
    let mut ids = Vec::with_capacity((rows as usize) * (cols as usize));
    for r in 0..rows {
        for c in 0..cols {
            ids.push([time, r, c, 0]);
        }
    }
    ids
}

/// FLUX.2 4D RoPE position IDs `(0, 0, 0, l)` for text conditioning tokens.
pub fn flux2_text_positions(length: u32) -> Vec<[u32; 4]> {
    (0..length).map(|l| [0, 0, 0, l]).collect()
}

/// FLUX.2 joint 4D RoPE position IDs in `[text, target_image, ref_0, ref_1, ...]` order,
/// placing target tokens at `t = 0` and each reference `i` at `t = ref_time_step * (1 + i)`.
pub fn flux2_4d_positions(
    img_rows: u32,
    img_cols: u32,
    txt_len: u32,
    ref_grids: &[(u32, u32)],
    ref_time_step: u32,
) -> Vec<[u32; 4]> {
    let ref_tokens: usize = ref_grids
        .iter()
        .map(|&(r, c)| (r as usize) * (c as usize))
        .sum();
    let mut ids =
        Vec::with_capacity((txt_len as usize) + (img_rows as usize) * (img_cols as usize) + ref_tokens);
    ids.extend(flux2_text_positions(txt_len));
    ids.extend(flux2_grid_positions(img_rows, img_cols, 0));
    for (idx, &(r, c)) in ref_grids.iter().enumerate() {
        let t = ref_time_step * (1 + idx as u32);
        ids.extend(flux2_grid_positions(r, c, t));
    }
    ids
}

/// FLUX.3 Klein 4D RoPE position IDs `(0, scale * r, scale * c, 0)` for the target image grid.
pub fn flux3_image_positions(rows: u32, cols: u32, scale: f32) -> Vec<[f32; 4]> {
    let mut ids = Vec::with_capacity((rows as usize) * (cols as usize));
    for r in 0..rows {
        let h = (r as f32) * scale;
        for c in 0..cols {
            let w = (c as f32) * scale;
            ids.push([0.0, h, w, 0.0]);
        }
    }
    ids
}

/// FLUX.3 Klein 4D RoPE position IDs `(0, scale * (r + row_off), scale * (c + col_off), -(1 + ref_idx))`.
pub fn flux3_reference_positions_with_offset(
    rows: u32,
    cols: u32,
    row_offset: u32,
    col_offset: u32,
    ref_idx: usize,
    scale: f32,
) -> Vec<[f32; 4]> {
    let layer = -((1 + ref_idx) as f32);
    let mut ids = Vec::with_capacity((rows as usize) * (cols as usize));
    for r in 0..rows {
        let h = ((r + row_offset) as f32) * scale;
        for c in 0..cols {
            let w = ((c + col_offset) as f32) * scale;
            ids.push([0.0, h, w, layer]);
        }
    }
    ids
}

/// FLUX.3 Klein 4D RoPE position IDs `(0, scale * r, scale * c, -(1 + ref_idx))` for a reference grid.
pub fn flux3_reference_positions(
    rows: u32,
    cols: u32,
    ref_idx: usize,
    scale: f32,
) -> Vec<[f32; 4]> {
    flux3_reference_positions_with_offset(rows, cols, 0, 0, ref_idx, scale)
}

/// FLUX.3 Klein 4D RoPE position IDs `(0, 0, 0, k)` for text tokens.
pub fn flux3_text_positions(length: usize) -> Vec<[f32; 4]> {
    (0..length).map(|k| [0.0, 0.0, 0.0, k as f32]).collect()
}

/// FLUX.3 Klein joint 4D RoPE coordinates in `[image, text, ref_0, ref_1, ...]` order where each
/// reference entry is `(rows, cols, row_offset, col_offset)`.
pub fn flux3_4d_positions_with_offsets(
    img_rows: u32,
    img_cols: u32,
    txt_tokens: usize,
    ref_specs: &[(u32, u32, u32, u32)],
    scale: f32,
) -> Vec<Vec<f32>> {
    let ref_total: usize = ref_specs
        .iter()
        .map(|&(r, c, _, _)| (r as usize) * (c as usize))
        .sum();
    let mut positions =
        Vec::with_capacity((img_rows as usize) * (img_cols as usize) + txt_tokens + ref_total);
    for p in flux3_image_positions(img_rows, img_cols, scale) {
        positions.push(p.to_vec());
    }
    for p in flux3_text_positions(txt_tokens) {
        positions.push(p.to_vec());
    }
    for (idx, &(r, c, ro, co)) in ref_specs.iter().enumerate() {
        for p in flux3_reference_positions_with_offset(r, c, ro, co, idx, scale) {
            positions.push(p.to_vec());
        }
    }
    positions
}

/// FLUX.3 Klein joint 4D RoPE coordinate list in `[image, text, ref_0, ref_1, ...]` order.
pub fn flux3_4d_positions(
    img_rows: u32,
    img_cols: u32,
    txt_tokens: usize,
    ref_grids: &[(u32, u32)],
    scale: f32,
) -> Vec<Vec<f32>> {
    let specs: Vec<(u32, u32, u32, u32)> = ref_grids.iter().map(|&(r, c)| (r, c, 0, 0)).collect();
    flux3_4d_positions_with_offsets(img_rows, img_cols, txt_tokens, &specs, scale)
}

/// MOSS-Image 4D `(r, f, h, w)` RoPE coordinates for `text_len` text tokens shifted by `f_offset`
/// on the `f` axis: `[0, (0..text_len) + f_offset, 0, 0]`.
///
/// - `f_offset = 0` (`Moss-Image-Edit` / T2I): text occupies `0..text_len`.
/// - `f_offset = -(text_len as i64)` (`ai-toolkit` / `index_timestep_zero_isolated` control LoRAs):
///   text occupies `-text_len..0` so the target image sits at `f = 0` beside its `t = 0` references.
pub fn moss_text_positions_with_offset(text_len: usize, f_offset: i64) -> Vec<[f32; 4]> {
    (0..text_len)
        .map(|f| [0.0, (f as i64 + f_offset) as f32, 0.0, 0.0])
        .collect()
}

/// MOSS-Image 4D `(r, f, h, w)` RoPE coordinates for `text_len` text tokens: `[0, 0..text_len, 0, 0]`.
pub fn moss_text_positions(text_len: usize) -> Vec<[f32; 4]> {
    moss_text_positions_with_offset(text_len, 0)
}

/// MOSS-Image 4D `(r, f, h, w)` RoPE coordinates for a centered target image grid with
/// `r = 0, f = text_len + f_offset`.
pub fn moss_image_positions_with_offset(
    rows: usize,
    cols: usize,
    text_len: usize,
    f_offset: i64,
) -> Vec<[f32; 4]> {
    let mut out = Vec::with_capacity(rows * cols);
    let h_center = if rows > 0 {
        (rows - 1) as f32 * 0.5
    } else {
        0.0
    };
    let w_center = if cols > 0 {
        (cols - 1) as f32 * 0.5
    } else {
        0.0
    };
    let f_val = (text_len as i64 + f_offset) as f32;
    for r in 0..rows {
        let h = (r as f32) - h_center;
        for c in 0..cols {
            let w = (c as f32) - w_center;
            out.push([0.0, f_val, h, w]);
        }
    }
    out
}

/// MOSS-Image 4D `(r, f, h, w)` RoPE coordinates for a centered target image grid with `r = 0, f = text_len`.
pub fn moss_image_positions(rows: usize, cols: usize, text_len: usize) -> Vec<[f32; 4]> {
    moss_image_positions_with_offset(rows, cols, text_len, 0)
}

/// MOSS-Image joint 4D `(r, f, h, w)` coordinates in `[image, text]` single-stream order shifted
/// by `f_offset` on the `f` axis (`-(text_len as i64)` for `ai-toolkit` control LoRAs, `0` for
/// `Moss-Image-Edit` / T2I).
pub fn moss_4d_positions_with_offset(
    rows: usize,
    cols: usize,
    text_len: usize,
    f_offset: i64,
) -> Vec<[f32; 4]> {
    let mut out = moss_image_positions_with_offset(rows, cols, text_len, f_offset);
    out.extend(moss_text_positions_with_offset(text_len, f_offset));
    out
}

/// MOSS-Image joint 4D `(r, f, h, w)` coordinates in `[image, text]` single-stream order.
pub fn moss_4d_positions(rows: usize, cols: usize, text_len: usize) -> Vec<[f32; 4]> {
    moss_4d_positions_with_offset(rows, cols, text_len, 0)
}

/// MOSS-Image 4D `(r, f, h, w)` coordinates for reference image grids (`r = 1 + i`, `f = 0`, centered `(h, w)`).
pub fn moss_reference_positions(ref_grids: &[(usize, usize)]) -> Vec<[f32; 4]> {
    let total: usize = ref_grids.iter().map(|&(r, c)| r * c).sum();
    let mut out = Vec::with_capacity(total);
    for (ref_idx, &(rows, cols)) in ref_grids.iter().enumerate() {
        let r_axis = (ref_idx + 1) as f32;
        let h_center = if rows > 0 {
            (rows - 1) as f32 * 0.5
        } else {
            0.0
        };
        let w_center = if cols > 0 {
            (cols - 1) as f32 * 0.5
        } else {
            0.0
        };
        for row in 0..rows {
            let h = (row as f32) - h_center;
            for col in 0..cols {
                let w = (col as f32) - w_center;
                out.push([r_axis, 0.0, h, w]);
            }
        }
    }
    out
}

/// Copy a scratch-allocated tensor into a persistent buffer that survives `ctx.begin_step()`.
pub fn persist_tensor(ctx: &StepCtx, src: &Tensor) -> Result<Tensor> {
    src.validate_live()?;
    let src_c = nn::contiguous(ctx, src)?;
    let mut dst = ctx.alloc_persistent(src_c.dim_vec(), src_c.dtype())?;
    nn::copy_into(ctx, &src_c, &mut dst)?;
    Ok(dst.with_layout(src.layout()))
}

/// Copy a scratch-allocated [`RopeTable`] into persistent buffers that survive `ctx.begin_step()`.
pub fn persist_rope(ctx: &StepCtx, rope: &RopeTable) -> Result<RopeTable> {
    let cos_p = persist_tensor(ctx, rope.cos())?;
    let sin_p = persist_tensor(ctx, rope.sin())?;
    RopeTable::from_cos_sin(cos_p, sin_p, rope.rotary_dim(), rope.layout())
}

fn persistent_tensors_alias(a: &Tensor, b: &Tensor) -> bool {
    if a.shape() != b.shape()
        || a.strides() != b.strides()
        || a.dtype() != b.dtype()
        || a.view_byte_offset() != b.view_byte_offset()
    {
        return false;
    }
    match (a.storage(), b.storage()) {
        (StorageRef::Persistent(ha), StorageRef::Persistent(hb)) => ha.id() == hb.id(),
        _ => false,
    }
}

/// Return `true` iff `a` and `b` alias the exact same persistent `cos` and `sin` storage buffers.
pub fn rope_tables_alias(a: &RopeTable, b: &RopeTable) -> bool {
    a.seq_len() == b.seq_len()
        && a.rotary_dim() == b.rotary_dim()
        && a.layout() == b.layout()
        && persistent_tensors_alias(a.cos(), b.cos())
        && persistent_tensors_alias(a.sin(), b.sin())
}

#[cfg(test)]
mod tests {
    use strassen::SmArch;
    use strassen::engine::Engine;

    use super::*;

    #[test]
    fn grid_3d_and_named_4d_position_builders_match_exact_layouts() {
        let g3 = grid_3d_positions(&[-1.0, 0.0], 2, 2).unwrap();
        assert_eq!(g3.len(), 8);
        assert_eq!(g3[0], vec![-1.0, 0.0, 0.0]);
        assert_eq!(g3[3], vec![-1.0, 1.0, 1.0]);
        assert_eq!(g3[4], vec![0.0, 0.0, 0.0]);

        let f2 = flux2_4d_positions(2, 2, 3, &[(1, 2)], 10);
        assert_eq!(f2.len(), 3 + 4 + 2);
        assert_eq!(f2[2], [0, 0, 0, 2]);
        assert_eq!(f2[3], [0, 0, 0, 0]);
        assert_eq!(f2[7], [10, 0, 0, 0]);

        let f3 = flux3_4d_positions(2, 2, 2, &[(1, 1)], 0.5);
        assert_eq!(f3.len(), 4 + 2 + 1);
        assert_eq!(f3[3], vec![0.0, 0.5, 0.5, 0.0]);
        assert_eq!(f3[5], vec![0.0, 0.0, 0.0, 1.0]);
        assert_eq!(f3[6], vec![0.0, 0.0, 0.0, -1.0]);

        let f3_sh = flux3_4d_positions_with_offsets(4, 4, 2, &[(2, 2, 1, 2)], 0.5);
        assert_eq!(f3_sh[16 + 2], vec![0.0, 0.5, 1.0, -1.0]);
        assert_eq!(f3_sh[16 + 2 + 3], vec![0.0, 1.0, 1.5, -1.0]);

        let moss = moss_4d_positions(2, 2, 3);
        assert_eq!(moss.len(), 7);
        assert_eq!(moss[0], [0.0, 3.0, -0.5, -0.5]);
        assert_eq!(moss[4], [0.0, 0.0, 0.0, 0.0]);
        assert_eq!(moss[6], [0.0, 2.0, 0.0, 0.0]);
        let moss_ctrl = moss_4d_positions_with_offset(2, 2, 3, -3);
        assert_eq!(moss_ctrl.len(), 7);
        assert_eq!(moss_ctrl[0], [0.0, 0.0, -0.5, -0.5]);
        assert_eq!(moss_ctrl[3], [0.0, 0.0, 0.5, 0.5]);
        assert_eq!(moss_ctrl[4], [0.0, -3.0, 0.0, 0.0]);
        assert_eq!(moss_ctrl[6], [0.0, -1.0, 0.0, 0.0]);
        let moss_ref = moss_reference_positions(&[(1, 3)]);
        assert_eq!(moss_ref[0], [1.0, 0.0, 0.0, -1.0]);
        assert_eq!(moss_ref[2], [1.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn build_3d_grid_rope_persist_and_alias_round_trip() {
        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(engine, 4 * 1024 * 1024).unwrap();
        let scratch = build_3d_grid_rope(
            &ctx,
            &[0.0, 1.0],
            2,
            2,
            [16, 24, 24],
            10_000.0,
            RopeLayout::Interleaved,
        )
        .unwrap();
        assert_eq!(scratch.seq_len(), 8);
        assert_eq!(scratch.rotary_dim(), 64);

        let p1 = persist_rope(&ctx, &scratch).unwrap();
        let p2 = p1.clone();
        let p3 = persist_rope(&ctx, &scratch).unwrap();
        assert!(rope_tables_alias(&p1, &p2));
        assert!(!rope_tables_alias(&p1, &p3));
        assert!(!rope_tables_alias(&scratch, &p1));

        // Persistent table survives begin_step().
        ctx.begin_step();
        assert_eq!(ctx.to_host_f32(p1.cos()).unwrap().len(), 8 * 32);
    }
}
