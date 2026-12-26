//! Model-declared tiling policies & deterministic tile maps (`TilePolicy`, `TilePlan`, `Tile`,
//! `Region`, `Window`) (`API-REVISION.md` A12).
//!
//! Geometry is fixed per request and NEVER altered silently by memory pressure; if a declared plan
//! cannot fit under the active grant, the runtime returns a typed refusal.
//! Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use cozy_plugin_spec::{InputFieldSchema, SchemaError};
use serde::{Deserialize, Serialize};

use crate::author::net::{AuthorError, AuthorResult};
use crate::exec::graph::TensorDesc;

/// The one line for an encode or decode that ran out of memory and goes on in smaller tiles, or fewer at once. `prev` and
/// `next` are the tiles at once and their size in pixels, `None` for the whole picture; the same twice is another try with
/// more memory free.
pub fn log_tile_step_down(
    rank: usize,
    distributed: bool,
    attempt: usize,
    prev: (usize, Option<usize>),
    next: (usize, Option<usize>),
    error: &AuthorError,
) {
    tracing::warn!(rank, attempt, distributed, prev_batch = prev.0, prev_px = ?prev.1, next_batch = next.0, next_px = ?next.1, error = %error, "tiled_vae OOM; stepping down and retrying");
}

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
}

impl Tile {
    pub fn new(src: Region, dst: Region, window: Window) -> Self {
        Self {
            src,
            dst,
            window,
        }
    }
}

/// Pure model-declared tile geometry executed by `req.tile_map(&x, &plan, f)` (`API-REVISION.md` A12).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TilePlan {
    pub name: &'static str,
    pub tiles: Vec<Tile>,
}

impl TilePlan {
    pub fn new(name: &'static str, tiles: Vec<Tile>) -> Self {
        Self { name, tiles }
    }

    pub fn approximate(name: &'static str, tiles: Vec<Tile>) -> Self {
        Self { name, tiles }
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
}

/// 1D window weight at `pos` in `[0..len)`: an open ramp across half the tile from every edge
/// that isn't the output's own.
pub(crate) fn window_weight_1d(
    pos: usize,
    len: usize,
    touch_start: bool,
    touch_end: bool,
    window: Window,
) -> f64 {
    if len <= 1 || matches!(window, Window::None) {
        return 1.0;
    }
    let half = (len / 2).max(1);
    let dist_start = pos;
    let dist_end = len - 1 - pos;
    let ramp = |d: usize| -> f64 {
        let t = ((d + 1) as f64 / (half + 1) as f64).clamp(0.0, 1.0);
        match window {
            Window::None => 1.0,
            Window::Ramp => t,
            Window::Hann | Window::RaisedCosine => 0.5 - 0.5 * (std::f64::consts::PI * t).cos(),
        }
    };
    let w_start = if touch_start || dist_start >= half { 1.0 } else { ramp(dist_start) };
    let w_end = if touch_end || dist_end >= half { 1.0 } else { ramp(dist_end) };
    w_start.min(w_end)
}

/// Compute separable ND tile window weights `[dst.extent...]` as `Vec<f32>` for device-resident
/// blending (`review-5400-delta` A15).
pub(crate) fn tile_window_nd_f32(
    dst: &Region,
    out_spatial: &[usize],
    window: Window,
) -> Vec<f32> {
    let rank = dst.rank();
    let per_axis: Vec<Vec<f64>> = (0..rank)
        .map(|a| {
            let len = dst.extent[a];
            let touch_start = dst.origin[a] == 0;
            let touch_end = dst.origin[a] + len >= out_spatial[a];
            (0..len)
                .map(|p| window_weight_1d(p, len, touch_start, touch_end, window))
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
        let w = tile_window_nd_f32(&tile.dst, out_spatial, tile.window);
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
