//! Model-declared tiling policies & deterministic tile maps (`TilePolicy`, `TilePlan`, `Tile`,
//! `Region`, `Window`, `Accum`) (`API-REVISION.md` A12).
//!
//! Geometry is fixed per request and NEVER altered silently by memory pressure; if a declared plan
//! cannot fit under the active grant, the runtime returns a typed refusal.
//! Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use cozy_plugin_spec::{InputFieldSchema, SchemaError};
use serde::{Deserialize, Serialize};

use crate::author::net::{AuthorError, AuthorResult};
use crate::exec::graph::TensorDesc;

/// Overlap blending window family (`API-REVISION.md` A12).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Blend {
    #[default]
    Ramp,
    Hann,
    RaisedCosine,
    None,
}

/// Caller-selectable tiling policy exposed as a `ModelInputs` field (`API-REVISION.md` A12).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum TilePolicy {
    #[default]
    Exact,
    Approximate {
        tile: [u32; 3],
        overlap: [u32; 3],
        blend: Blend,
    },
}

impl InputFieldSchema for TilePolicy {
    fn field_type_json() -> serde_json::Value {
        serde_json::json!({
            "name": "TilePolicy",
            "modes": ["exact", "approximate"]
        })
    }

    fn parse_wire_field(field: &str, value: serde_json::Value) -> Result<Self, SchemaError> {
        let p: Self = serde_json::from_value(value).map_err(|e| SchemaError::InvalidType {
            field: field.to_owned(),
            message: e.to_string(),
        })?;
        p.validate_field(field)?;
        Ok(p)
    }

    fn validate_field(&self, field: &str) -> Result<(), SchemaError> {
        if let Self::Approximate { tile, overlap, .. } = *self {
            for axis in 0..3 {
                if tile[axis] == 0 {
                    return Err(SchemaError::Custom {
                        field: field.to_owned(),
                        message: format!("TilePolicy::Approximate tile[{axis}] must be > 0"),
                    });
                }
                if overlap[axis] >= tile[axis] {
                    return Err(SchemaError::Custom {
                        field: field.to_owned(),
                        message: format!(
                            "TilePolicy::Approximate overlap[{axis}] ({}) must be < tile[{axis}] ({})",
                            overlap[axis], tile[axis]
                        ),
                    });
                }
            }
        }
        Ok(())
    }
}

/// Per-tile spatial window weighting curve (`API-REVISION.md` A12).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Window {
    #[default]
    Ramp,
    Hann,
    RaisedCosine,
    None,
}

/// Tile blending accumulation precision (`API-REVISION.md` A12 — e.g. `Accum::F64` for DAT2 `_tiles`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Accum {
    #[default]
    F32,
    F64,
}

/// Axis-aligned spatial region (`origin` and `extent` over trailing spatial axes, e.g. `[y, x]` / `[h, w]`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Region {
    pub origin: Vec<usize>,
    pub extent: Vec<usize>,
}

impl Region {
    pub fn new(origin: impl Into<Vec<usize>>, extent: impl Into<Vec<usize>>) -> Self {
        Self {
            origin: origin.into(),
            extent: extent.into(),
        }
    }

    /// Convenience constructor for a 2D `[y, x]` / `[h, w]` tile region.
    pub fn rect_2d(y: usize, x: usize, height: usize, width: usize) -> Self {
        Self {
            origin: vec![y, x],
            extent: vec![height, width],
        }
    }

    /// Convenience constructor for a 3D `[t, y, x]` / `[frames, h, w]` tile region.
    pub fn rect_3d(
        t: usize,
        y: usize,
        x: usize,
        frames: usize,
        height: usize,
        width: usize,
    ) -> Self {
        Self {
            origin: vec![t, y, x],
            extent: vec![frames, height, width],
        }
    }

    #[inline]
    pub fn rank(&self) -> usize {
        self.origin.len()
    }

    pub fn validate(&self, op: &str) -> AuthorResult<()> {
        if self.origin.is_empty() || self.origin.len() != self.extent.len() {
            return Err(AuthorError::InvalidShape {
                op: op.into(),
                detail: format!(
                    "region origin {:?} and extent {:?} must be non-empty and same rank",
                    self.origin, self.extent
                ),
            });
        }
        if self.extent.contains(&0) {
            return Err(AuthorError::InvalidShape {
                op: op.into(),
                detail: format!(
                    "region extent {:?} must be positive on every axis",
                    self.extent
                ),
            });
        }
        Ok(())
    }

    pub fn end(&self, axis: usize) -> AuthorResult<usize> {
        self.origin[axis]
            .checked_add(self.extent[axis])
            .ok_or_else(|| AuthorError::InvalidShape {
                op: "Region::end".into(),
                detail: "region extent overflow".into(),
            })
    }
}

/// Single declared tile mapping from `src` region in the input tensor to `dst` region in the output.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Tile {
    pub src: Region,
    pub dst: Region,
    pub window: Window,
    /// Optional per-axis overlap ramp edge width in output pixels (`len == dst.rank()`).
    ///
    /// When `Some(edges)`, interior tile edges taper across `edges[axis]` pixels via the open
    /// ramp `(d + 1) / (edge + 1)` while non-overlapping interior pixels and outer image
    /// boundaries stay flat `1.0` (e.g. `edge = overlap * scale` for DAT2).
    /// When `None`, defaults to `(dst.extent[axis] / 2).max(1)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ramp_edge: Option<Vec<usize>>,
}

impl Tile {
    pub fn new(src: Region, dst: Region, window: Window) -> Self {
        Self {
            src,
            dst,
            window,
            ramp_edge: None,
        }
    }

    /// Attach explicit per-axis overlap ramp edge widths (in output pixels) to this tile.
    pub fn with_ramp_edge(mut self, edge: impl Into<Vec<usize>>) -> Self {
        self.ramp_edge = Some(edge.into());
        self
    }
}

/// Partition an axis of length `side` into the fewest equal tiles of at most `tile` pixels
/// (rounded up to a multiple of `align`, capped at `tile`) overlapping by at least `overlap`
/// pixels, with origins evenly spaced via IEEE-754 `round_ties_even` and the final tile flush
/// with `side`.
///
/// Matches upstream DAT2 `_tiles` (`TILE = 512`, `OVERLAP = 32`, `ALIGN = 32`):
/// - If `side <= tile`, returns `(vec![0], side)` (single tile).
/// - Otherwise, returns `(origins, tile_size)` with `origins.len() >= 2`, `origins[0] == 0`,
///   `origins.last() + tile_size == side`, and every adjacent overlap `>= overlap`.
pub fn plan_tile_axis(
    side: usize,
    tile: usize,
    overlap: usize,
    align: usize,
) -> AuthorResult<(Vec<usize>, usize)> {
    if side == 0 || tile == 0 || align == 0 {
        return Err(AuthorError::InvalidShape {
            op: "plan_tile_axis".into(),
            detail: format!(
                "side ({side}), tile ({tile}), and align ({align}) must all be positive"
            ),
        });
    }
    if overlap >= tile {
        return Err(AuthorError::InvalidShape {
            op: "plan_tile_axis".into(),
            detail: format!("overlap ({overlap}) must be strictly less than tile ({tile})"),
        });
    }
    if side <= tile {
        return Ok((vec![0], side));
    }
    let stride = tile - overlap;
    let count = (side - overlap).div_ceil(stride);
    let extra = (count - 1)
        .checked_mul(overlap)
        .and_then(|v| side.checked_add(v))
        .ok_or_else(|| AuthorError::InvalidShape {
            op: "plan_tile_axis".into(),
            detail: "tile span arithmetic overflow".into(),
        })?;
    let span = extra.div_ceil(count);
    let aligned_span = span
        .div_ceil(align)
        .checked_mul(align)
        .ok_or_else(|| AuthorError::InvalidShape {
            op: "plan_tile_axis".into(),
            detail: "aligned tile size overflow".into(),
        })?;
    let size = tile.min(aligned_span);
    let step = ((side - size) as f64) / ((count - 1) as f64);
    let mut origins = Vec::with_capacity(count);
    for i in 0..count {
        let origin = if i == 0 {
            0
        } else if i + 1 == count {
            side - size
        } else {
            ((i as f64) * step).round_ties_even() as usize
        };
        origins.push(origin);
    }
    Ok((origins, size))
}

/// Pure model-declared tile geometry executed by `req.tile_map(&x, &plan, f)` (`API-REVISION.md` A12).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TilePlan {
    pub name: &'static str,
    pub tiles: Vec<Tile>,
    pub accum: Accum,
}

impl TilePlan {
    pub fn new(name: &'static str, tiles: Vec<Tile>, accum: Accum) -> Self {
        Self { name, tiles, accum }
    }

    pub fn approximate(name: &'static str, tiles: Vec<Tile>, accum: Accum) -> Self {
        Self { name, tiles, accum }
    }

    /// Apply identical explicit per-axis overlap ramp edge widths (in output pixels) to all tiles.
    pub fn with_ramp_edge(mut self, edge: impl Into<Vec<usize>>) -> Self {
        let edge = edge.into();
        for tile in &mut self.tiles {
            tile.ramp_edge = Some(edge.clone());
        }
        self
    }

    /// Construct a 2D scaled overlapping [`TilePlan`] using [`plan_tile_axis`] on both spatial
    /// axes with explicit output-space open-ramp edges `edge = overlap * scale`.
    #[allow(clippy::too_many_arguments)]
    pub fn grid_2d_aligned(
        name: &'static str,
        height: usize,
        width: usize,
        tile: usize,
        overlap: usize,
        align: usize,
        scale: usize,
        window: Window,
        accum: Accum,
    ) -> AuthorResult<Self> {
        if scale == 0 {
            return Err(AuthorError::InvalidShape {
                op: "TilePlan::grid_2d_aligned".into(),
                detail: "scale must be positive".into(),
            });
        }
        let (rows, th) = plan_tile_axis(height, tile, overlap, align)?;
        let (cols, tw) = plan_tile_axis(width, tile, overlap, align)?;
        let edge = overlap
            .checked_mul(scale)
            .ok_or_else(|| AuthorError::InvalidShape {
                op: "TilePlan::grid_2d_aligned".into(),
                detail: "overlap * scale overflow".into(),
            })?;
        let dst_th = th.checked_mul(scale).ok_or_else(|| AuthorError::InvalidShape {
            op: "TilePlan::grid_2d_aligned".into(),
            detail: "tile height * scale overflow".into(),
        })?;
        let dst_tw = tw.checked_mul(scale).ok_or_else(|| AuthorError::InvalidShape {
            op: "TilePlan::grid_2d_aligned".into(),
            detail: "tile width * scale overflow".into(),
        })?;
        let mut tiles = Vec::with_capacity(rows.len() * cols.len());
        for &top in &rows {
            let dst_top = top.checked_mul(scale).ok_or_else(|| AuthorError::InvalidShape {
                op: "TilePlan::grid_2d_aligned".into(),
                detail: "tile y origin * scale overflow".into(),
            })?;
            for &left in &cols {
                let dst_left = left
                    .checked_mul(scale)
                    .ok_or_else(|| AuthorError::InvalidShape {
                        op: "TilePlan::grid_2d_aligned".into(),
                        detail: "tile x origin * scale overflow".into(),
                    })?;
                tiles.push(
                    Tile::new(
                        Region::rect_2d(top, left, th, tw),
                        Region::rect_2d(dst_top, dst_left, dst_th, dst_tw),
                        window,
                    )
                    .with_ramp_edge(vec![edge, edge]),
                );
            }
        }
        Ok(Self::new(name, tiles, accum))
    }

    /// Validate all tiles against an ND tensor `input_desc` whose trailing `spatial_rank` axes
    /// match every tile's `src`/`dst` region rank (e.g. 2D `[H, W]` on `[B, C, H, W]` or 3D
    /// `[T, H, W]` on `[B, C, T, H, W]`), returning inferred output spatial extents.
    pub fn validate_nd(&self, input_desc: &TensorDesc) -> AuthorResult<Vec<usize>> {
        if self.tiles.is_empty() {
            return Err(AuthorError::InvalidOp {
                op: "Request::tile_map".into(),
                detail: format!("TilePlan '{}' has zero tiles", self.name),
            });
        }
        let spatial_rank = self.tiles[0].src.rank();
        if spatial_rank == 0 || spatial_rank > input_desc.shape.len() {
            return Err(AuthorError::InvalidShape {
                op: "Request::tile_map".into(),
                detail: format!(
                    "TilePlan '{}' spatial rank {spatial_rank} invalid for input shape {:?}",
                    self.name, input_desc.shape
                ),
            });
        }
        let leading_rank = input_desc.shape.len() - spatial_rank;
        let in_spatial = &input_desc.shape[leading_rank..];
        let mut out_spatial = vec![0usize; spatial_rank];
        for (idx, tile) in self.tiles.iter().enumerate() {
            tile.src.validate("TilePlan::src")?;
            tile.dst.validate("TilePlan::dst")?;
            if tile.src.rank() != spatial_rank || tile.dst.rank() != spatial_rank {
                return Err(AuthorError::InvalidShape {
                    op: "Request::tile_map".into(),
                    detail: format!(
                        "TilePlan '{}' tile[{idx}] rank (src={}, dst={}) must equal spatial rank {spatial_rank}",
                        self.name,
                        tile.src.rank(),
                        tile.dst.rank()
                    ),
                });
            }
            if let Some(ref edges) = tile.ramp_edge
                && edges.len() != spatial_rank
            {
                return Err(AuthorError::InvalidShape {
                    op: "Request::tile_map".into(),
                    detail: format!(
                        "TilePlan '{}' tile[{idx}] ramp_edge len {} must equal spatial rank {spatial_rank}",
                        self.name,
                        edges.len()
                    ),
                });
            }
            for a in 0..spatial_rank {
                let src_end = tile.src.end(a)?;
                if src_end > in_spatial[a] {
                    return Err(AuthorError::InvalidShape {
                        op: "Request::tile_map".into(),
                        detail: format!(
                            "tile[{idx}] src axis {a} ({}..{src_end}) exceeds input extent {}",
                            tile.src.origin[a], in_spatial[a]
                        ),
                    });
                }
                out_spatial[a] = out_spatial[a].max(tile.dst.end(a)?);
            }
        }
        Ok(out_spatial)
    }

    /// Validate all tiles against `input_desc` (`[B, C, H, W]`) and return inferred `(out_h, out_w)`.
    pub fn validate_2d(&self, input_desc: &TensorDesc) -> AuthorResult<(usize, usize)> {
        if self.tiles.is_empty() {
            return Err(AuthorError::InvalidOp {
                op: "Request::tile_map".into(),
                detail: format!("TilePlan '{}' has zero tiles", self.name),
            });
        }
        if input_desc.shape.len() != 4 {
            return Err(AuthorError::InvalidShape {
                op: "Request::tile_map".into(),
                detail: format!(
                    "expected 4D NCHW input [B, C, H, W] for 2D TilePlan '{}', got {:?}",
                    self.name, input_desc.shape
                ),
            });
        }
        let (in_h, in_w) = (input_desc.shape[2], input_desc.shape[3]);
        let mut out_h = 0usize;
        let mut out_w = 0usize;
        for (idx, tile) in self.tiles.iter().enumerate() {
            tile.src.validate("TilePlan::src")?;
            tile.dst.validate("TilePlan::dst")?;
            if tile.src.rank() != 2 || tile.dst.rank() != 2 {
                return Err(AuthorError::InvalidShape {
                    op: "Request::tile_map".into(),
                    detail: format!(
                        "TilePlan '{}' tile[{idx}] must use 2D spatial regions",
                        self.name
                    ),
                });
            }
            if let Some(ref edges) = tile.ramp_edge
                && edges.len() != 2
            {
                return Err(AuthorError::InvalidShape {
                    op: "Request::tile_map".into(),
                    detail: format!(
                        "TilePlan '{}' tile[{idx}] ramp_edge len {} must equal 2",
                        self.name,
                        edges.len()
                    ),
                });
            }
            let src_y1 = tile.src.end(0)?;
            let src_x1 = tile.src.end(1)?;
            if src_y1 > in_h || src_x1 > in_w {
                return Err(AuthorError::InvalidShape {
                    op: "Request::tile_map".into(),
                    detail: format!(
                        "tile[{idx}] src ({}..{}, {}..{}) exceeds input spatial {in_h}x{in_w}",
                        tile.src.origin[0], src_y1, tile.src.origin[1], src_x1
                    ),
                });
            }
            out_h = out_h.max(tile.dst.end(0)?);
            out_w = out_w.max(tile.dst.end(1)?);
        }
        Ok((out_h, out_w))
    }
}

/// 1D window weight at coordinate `pos` within `[0..len)` for blending tile overlaps.
///
/// When `edge` is `Some(w)`:
/// - Interior tile edges (`!touch_start` / `!touch_end`) apply the open ramp
///   `(d + 1) / (w + 1)` across `d in 0..w` (`w == 0` yields flat `1.0`).
/// - Non-overlapping interior pixels (`d >= w`) and outer image boundaries
///   (`touch_start` / `touch_end`) stay flat `1.0`.
///
/// When `edge` is `None`, defaults to `(len / 2).max(1)` for backwards compatibility with
/// callers that do not specify an explicit overlap edge width.
pub(crate) fn window_weight_1d(
    pos: usize,
    len: usize,
    touch_start: bool,
    touch_end: bool,
    window: Window,
    edge: Option<usize>,
) -> f64 {
    if len <= 1 || matches!(window, Window::None) {
        return 1.0;
    }
    let ramp_width = match edge {
        Some(0) => return 1.0,
        Some(e) => e,
        None => (len / 2).max(1),
    };
    let dist_start = pos;
    let dist_end = len - 1 - pos;
    let ramp = |d: usize, w: usize| -> f64 {
        let t = ((d + 1) as f64 / (w + 1) as f64).clamp(0.0, 1.0);
        match window {
            Window::None => 1.0,
            Window::Ramp => t,
            Window::Hann | Window::RaisedCosine => 0.5 - 0.5 * (std::f64::consts::PI * t).cos(),
        }
    };
    let w_start = if touch_start || dist_start >= ramp_width {
        1.0
    } else {
        ramp(dist_start, ramp_width)
    };
    let w_end = if touch_end || dist_end >= ramp_width {
        1.0
    } else {
        ramp(dist_end, ramp_width)
    };
    w_start.min(w_end)
}

/// Compute separable ND tile window weights `[dst.extent...]` as `Vec<f32>` for device-resident
/// `Accum::F32` blending (`review-5400-delta` A15).
pub(crate) fn tile_window_nd_f32(
    dst: &Region,
    out_spatial: &[usize],
    window: Window,
    ramp_edge: Option<&[usize]>,
) -> Vec<f32> {
    let rank = dst.rank();
    let per_axis: Vec<Vec<f64>> = (0..rank)
        .map(|a| {
            let len = dst.extent[a];
            let touch_start = dst.origin[a] == 0;
            let touch_end = dst.origin[a] + len >= out_spatial[a];
            let edge = ramp_edge.and_then(|e| e.get(a).copied());
            (0..len)
                .map(|p| window_weight_1d(p, len, touch_start, touch_end, window, edge))
                .collect()
        })
        .collect();
    let total: usize = dst.extent.iter().product();
    let mut out = vec![0.0_f32; total];
    let mut coords = vec![0usize; rank];
    for slot in &mut out {
        let mut w = 1.0_f64;
        for a in 0..rank {
            w *= per_axis[a][coords[a]];
        }
        *slot = w as f32;
        for a in (0..rank).rev() {
            coords[a] += 1;
            if coords[a] < dst.extent[a] {
                break;
            }
            coords[a] = 0;
        }
    }
    out
}

/// Compute exact per-voxel inverse weight sum `1.0 / sum_w` across all ND tiles in `[out_spatial...]`
/// for device-resident normalization (`review-5400-delta` A15).
pub(crate) fn tile_inv_weight_sum_nd_f32(tiles: &[Tile], out_spatial: &[usize]) -> Vec<f32> {
    let rank = out_spatial.len();
    let total: usize = out_spatial.iter().product();
    let mut strides = vec![1usize; rank];
    for a in (0..rank.saturating_sub(1)).rev() {
        strides[a] = strides[a + 1] * out_spatial[a + 1];
    }
    let mut sum = vec![0.0_f64; total];
    for tile in tiles {
        let w = tile_window_nd_f32(&tile.dst, out_spatial, tile.window, tile.ramp_edge.as_deref());
        let mut coords = vec![0usize; rank];
        for &wv in &w {
            let mut out_idx = 0usize;
            for a in 0..rank {
                out_idx += (tile.dst.origin[a] + coords[a]) * strides[a];
            }
            sum[out_idx] += f64::from(wv);
            for a in (0..rank).rev() {
                coords[a] += 1;
                if coords[a] < tile.dst.extent[a] {
                    break;
                }
                coords[a] = 0;
            }
        }
    }
    sum.into_iter()
        .map(|s| {
            if s > 0.0 {
                (1.0_f64 / s) as f32
            } else {
                0.0_f32
            }
        })
        .collect()
}

/// Accumulate an ND tile `[leading_elems, dst.extent...]` into `f64` buffers (`Accum::F64`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn accumulate_nd_tile_f64(
    acc: &mut [f64],
    weight_sum: &mut [f64],
    tile_vals: &[f32],
    leading_elems: usize,
    out_spatial: &[usize],
    dst: &Region,
    window: Window,
    ramp_edge: Option<&[usize]>,
) {
    let rank = out_spatial.len();
    let out_vol: usize = out_spatial.iter().product();
    let tile_vol: usize = dst.extent.iter().product();
    let mut out_strides = vec![1usize; rank];
    for a in (0..rank.saturating_sub(1)).rev() {
        out_strides[a] = out_strides[a + 1] * out_spatial[a + 1];
    }
    let per_axis: Vec<Vec<f64>> = (0..rank)
        .map(|a| {
            let len = dst.extent[a];
            let touch_start = dst.origin[a] == 0;
            let touch_end = dst.origin[a] + len >= out_spatial[a];
            let edge = ramp_edge.and_then(|e| e.get(a).copied());
            (0..len)
                .map(|p| window_weight_1d(p, len, touch_start, touch_end, window, edge))
                .collect()
        })
        .collect();
    let mut coords = vec![0usize; rank];
    for tile_pix in 0..tile_vol {
        let mut w = 1.0_f64;
        let mut out_pix = 0usize;
        for a in 0..rank {
            w *= per_axis[a][coords[a]];
            out_pix += (dst.origin[a] + coords[a]) * out_strides[a];
        }
        weight_sum[out_pix] += w;
        for lead in 0..leading_elems {
            let v = f64::from(tile_vals[lead * tile_vol + tile_pix]);
            acc[lead * out_vol + out_pix] += v * w;
        }
        for a in (0..rank).rev() {
            coords[a] += 1;
            if coords[a] < dst.extent[a] {
                break;
            }
            coords[a] = 0;
        }
    }
}

/// Normalize ND `f64` accumulated tile values by `weight_sum` into final `Vec<f32>`.
pub(crate) fn normalize_nd_tiles(
    acc: &[f64],
    weight_sum: &[f64],
    leading_elems: usize,
    out_vol: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; leading_elems * out_vol];
    for lead in 0..leading_elems {
        let base = lead * out_vol;
        for pix in 0..out_vol {
            let ws = weight_sum[pix];
            out[base + pix] = if ws > 0.0 {
                (acc[base + pix] / ws) as f32
            } else {
                0.0
            };
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_weight_1d_explicit_edge_keeps_interior_flat_and_ramps_overlap_only() {
        // 512 px DAT2 tile at 4x scale -> len=2048, overlap=32 -> edge=128.
        let len = 2048usize;
        let edge = 128usize;

        // Middle tile (interior on both sides): open ramp on [0..128) and [1920..2048),
        // strictly 1.0 across the entire non-overlapping interior [128..1920).
        for pos in 0..edge {
            let got = window_weight_1d(pos, len, false, false, Window::Ramp, Some(edge));
            let exp = (pos + 1) as f64 / (edge + 1) as f64;
            assert!((got - exp).abs() < 1e-12, "start ramp pos={pos}: {got} vs {exp}");
        }
        for pos in edge..(len - edge) {
            let got = window_weight_1d(pos, len, false, false, Window::Ramp, Some(edge));
            assert_eq!(got, 1.0, "interior pixel pos={pos} must stay flat 1.0 (no len/2 bleed)");
        }
        for d in 0..edge {
            let pos = len - 1 - d;
            let got = window_weight_1d(pos, len, false, false, Window::Ramp, Some(edge));
            let exp = (d + 1) as f64 / (edge + 1) as f64;
            assert!((got - exp).abs() < 1e-12, "end ramp pos={pos}: {got} vs {exp}");
        }

        // Outer image boundaries keep flat 1.0.
        assert_eq!(window_weight_1d(0, len, true, false, Window::Ramp, Some(edge)), 1.0);
        assert_eq!(window_weight_1d(len - 1, len, false, true, Window::Ramp, Some(edge)), 1.0);
        assert_eq!(window_weight_1d(0, len, false, false, Window::Ramp, Some(0)), 1.0);

        // Exact overlap of width `edge`: complementary ramps sum to exactly 1.0 everywhere.
        for k in 0..edge {
            let w_left = window_weight_1d(len - edge + k, len, true, false, Window::Ramp, Some(edge));
            let w_right = window_weight_1d(k, len, false, true, Window::Ramp, Some(edge));
            assert!(
                (w_left + w_right - 1.0).abs() < 1e-12,
                "overlap k={k}: w_left({w_left}) + w_right({w_right}) != 1.0"
            );
        }

        // Default `edge: None` preserves legacy half-tile ramp for existing callers.
        let legacy_mid = window_weight_1d(512, len, false, false, Window::Ramp, None);
        assert!((legacy_mid - 513.0 / 1025.0).abs() < 1e-12);
    }

    #[test]
    fn plan_tile_axis_produces_fewest_aligned_equal_tiles_with_bankers_rounding() {
        // Fits in one tile.
        assert_eq!(plan_tile_axis(512, 512, 32, 32).unwrap(), (vec![0], 512));
        assert_eq!(plan_tile_axis(300, 512, 32, 32).unwrap(), (vec![0], 300));

        // Upstream DAT2 example: 1024 px takes three 384-px tiles (not 512s at 0, 480, 512).
        assert_eq!(
            plan_tile_axis(1024, 512, 32, 32).unwrap(),
            (vec![0, 320, 640], 384)
        );

        // Exact IEEE-754 round_ties_even (banker's rounding): step = (1001 - 384) / 2 = 308.5 -> 308.
        assert_eq!(
            plan_tile_axis(1001, 512, 32, 32).unwrap(),
            (vec![0, 308, 617], 384)
        );

        // Sweep varied sizes to verify coverage, flush end, alignment, and >= overlap invariants.
        for side in [513usize, 600, 768, 960, 1024, 1080, 1920, 2049] {
            let (origins, size) = plan_tile_axis(side, 512, 32, 32).unwrap();
            assert!(origins.len() >= 2);
            assert_eq!(origins[0], 0);
            assert_eq!(origins.last().unwrap() + size, side);
            assert!(size <= 512 && size.is_multiple_of(32));
            for w in origins.windows(2) {
                let ov = (w[0] + size).saturating_sub(w[1]);
                assert!(ov >= 32, "side={side}: overlap {ov} < 32 between {w:?}");
            }
        }

        assert!(plan_tile_axis(0, 512, 32, 32).is_err());
        assert!(plan_tile_axis(100, 0, 0, 32).is_err());
        assert!(plan_tile_axis(100, 32, 32, 32).is_err());
        assert!(plan_tile_axis(100, 512, 32, 0).is_err());
    }

    #[test]
    fn grid_2d_aligned_f64_accum_blends_smoothly_without_interior_distortion() {
        let plan = TilePlan::grid_2d_aligned(
            "dat2_test",
            24,
            20,
            16,
            4,
            16,
            2,
            Window::Ramp,
            Accum::F64,
        )
        .unwrap();
        assert_eq!(plan.tiles.len(), 4);
        assert_eq!(plan.accum, Accum::F64);
        for t in &plan.tiles {
            assert_eq!(t.ramp_edge.as_deref(), Some(&[8, 8][..]));
            assert_eq!(t.src.extent, vec![16, 16]);
            assert_eq!(t.dst.extent, vec![32, 32]);
        }

        // Accumulate a known spatial function f(y, x) = 0.01 * y + 0.003 * x in f64 across tiles:
        // every pixel must reconstruct identically to < 1e-6 with weight_sum >= 1.0 everywhere.
        let out_spatial = [48usize, 40usize];
        let mut acc = vec![0.0_f64; 48 * 40];
        let mut ws = vec![0.0_f64; 48 * 40];
        for t in &plan.tiles {
            let mut vals = Vec::with_capacity(32 * 32);
            for dy in 0..32 {
                for dx in 0..32 {
                    let y = t.dst.origin[0] + dy;
                    let x = t.dst.origin[1] + dx;
                    vals.push(0.01 * y as f32 + 0.003 * x as f32);
                }
            }
            accumulate_nd_tile_f64(
                &mut acc,
                &mut ws,
                &vals,
                1,
                &out_spatial,
                &t.dst,
                t.window,
                t.ramp_edge.as_deref(),
            );
        }
        assert!(ws.iter().all(|&w| w >= 1.0 - 1e-12));
        // Outer corner (0, 0) has weight exactly 1.0 (only tile 0, both outer edges).
        assert_eq!(ws[0], 1.0);
        // Deep interior pixel inside tile 0 outside overlap (y=5, x=5) has weight exactly 1.0.
        assert_eq!(ws[5 * 40 + 5], 1.0);

        let out = normalize_nd_tiles(&acc, &ws, 1, 48 * 40);
        for y in 0..48 {
            for x in 0..40 {
                let exp = 0.01 * y as f32 + 0.003 * x as f32;
                assert!(
                    (out[y * 40 + x] - exp).abs() < 1e-6,
                    "mismatch at ({y},{x}): got {}, exp {exp}",
                    out[y * 40 + x]
                );
            }
        }
    }
}

/// Extract a `[B, C, src_h, src_w]` sub-tile from an NCHW `f32` buffer.
#[allow(dead_code)]
pub(crate) fn extract_nchw_tile_f32(
    src: &[f32],
    batch: usize,
    channels: usize,
    in_h: usize,
    in_w: usize,
    region: &Region,
) -> Vec<f32> {
    let (y0, x0) = (region.origin[0], region.origin[1]);
    let (th, tw) = (region.extent[0], region.extent[1]);
    let mut out = vec![0.0_f32; batch * channels * th * tw];
    let in_hw = in_h * in_w;
    let out_hw = th * tw;
    for b in 0..batch {
        for c in 0..channels {
            let src_plane = (b * channels + c) * in_hw;
            let dst_plane = (b * channels + c) * out_hw;
            for dy in 0..th {
                let sy = y0 + dy;
                let s_row = src_plane + sy * in_w + x0;
                let d_row = dst_plane + dy * tw;
                out[d_row..d_row + tw].copy_from_slice(&src[s_row..s_row + tw]);
            }
        }
    }
    out
}

/// Accumulate a `[B, C, dst_h, dst_w]` tile into an `f64` (or `f32`) accumulator + weight sum.
#[allow(clippy::too_many_arguments, dead_code)]
pub(crate) fn accumulate_nchw_tile_f64(
    acc: &mut [f64],
    weight_sum: &mut [f64],
    tile_vals: &[f32],
    batch: usize,
    channels: usize,
    out_h: usize,
    out_w: usize,
    dst: &Region,
    window: Window,
    quantize_f32: bool,
) {
    let (y0, x0) = (dst.origin[0], dst.origin[1]);
    let (th, tw) = (dst.extent[0], dst.extent[1]);
    let touch_top = y0 == 0;
    let touch_bottom = y0 + th >= out_h;
    let touch_left = x0 == 0;
    let touch_right = x0 + tw >= out_w;

    let wy: Vec<f64> = (0..th)
        .map(|dy| window_weight_1d(dy, th, touch_top, touch_bottom, window, None))
        .collect();
    let wx: Vec<f64> = (0..tw)
        .map(|dx| window_weight_1d(dx, tw, touch_left, touch_right, window, None))
        .collect();

    let out_hw = out_h * out_w;
    let tile_hw = th * tw;
    for dy in 0..th {
        let oy = y0 + dy;
        for dx in 0..tw {
            let ox = x0 + dx;
            let w = if quantize_f32 {
                f64::from((wy[dy] * wx[dx]) as f32)
            } else {
                wy[dy] * wx[dx]
            };
            let out_pix = oy * out_w + ox;
            weight_sum[out_pix] += w;
            let tile_pix = dy * tw + dx;
            for b in 0..batch {
                for c in 0..channels {
                    let v = f64::from(tile_vals[(b * channels + c) * tile_hw + tile_pix]);
                    let idx = (b * channels + c) * out_hw + out_pix;
                    if quantize_f32 {
                        acc[idx] = f64::from((acc[idx] as f32) + ((v * w) as f32));
                    } else {
                        acc[idx] += v * w;
                    }
                }
            }
        }
    }
}

/// Normalize accumulated tile values by `weight_sum` into final `Vec<f32>`.
#[allow(dead_code)]
pub(crate) fn normalize_nchw_tiles(
    acc: &[f64],
    weight_sum: &[f64],
    batch: usize,
    channels: usize,
    out_h: usize,
    out_w: usize,
) -> Vec<f32> {
    let out_hw = out_h * out_w;
    let mut out = vec![0.0_f32; batch * channels * out_hw];
    for b in 0..batch {
        for c in 0..channels {
            let base = (b * channels + c) * out_hw;
            for pix in 0..out_hw {
                let ws = weight_sum[pix];
                out[base + pix] = if ws > 0.0 {
                    (acc[base + pix] / ws) as f32
                } else {
                    0.0
                };
            }
        }
    }
    out
}
