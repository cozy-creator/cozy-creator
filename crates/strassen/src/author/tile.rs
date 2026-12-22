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
        Self { src, dst, window }
    }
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
    let ramp = |d: usize, edge: usize| -> f64 {
        let t = ((d + 1) as f64 / (edge + 1) as f64).clamp(0.0, 1.0);
        match window {
            Window::None => 1.0,
            Window::Ramp => t,
            Window::Hann | Window::RaisedCosine => 0.5 - 0.5 * (std::f64::consts::PI * t).cos(),
        }
    };
    let w_start = if touch_start || dist_start >= half {
        1.0
    } else {
        ramp(dist_start, half)
    };
    let w_end = if touch_end || dist_end >= half {
        1.0
    } else {
        ramp(dist_end, half)
    };
    w_start.min(w_end)
}

/// Extract a `[B, C, src_h, src_w]` sub-tile from an NCHW `f32` buffer.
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
#[allow(clippy::too_many_arguments)]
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
        .map(|dy| window_weight_1d(dy, th, touch_top, touch_bottom, window))
        .collect();
    let wx: Vec<f64> = (0..tw)
        .map(|dx| window_weight_1d(dx, tw, touch_left, touch_right, window))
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
