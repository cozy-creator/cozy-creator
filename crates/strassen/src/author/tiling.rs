//! Canonical 2D/3D overlapping tile grid geometry, linear feather seam blending, and
//! OOM-step-down tile halving re-exported from [`strassen_media::tiling`] (`cr-437` single
//! tiling authority).
//!
//! Strictly `#![forbid(unsafe_code)]`, zero GPU/CUDA dependencies, zero model-specific logic.

#![forbid(unsafe_code)]

pub use strassen_media::tiling::{
    TileGrid2d, TileGrid3d, TileRect2d, TileRect3d, accumulate_tile_nchw_f32,
    extract_tile_nchw_f32, feather_ramp_1d, feather_weights_2d, feather_weights_3d,
    normalize_accumulated_nchw_f32, tile_spans_1d,
};
