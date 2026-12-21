//! Exact 2D windowed and local grouped-query attention for RelayVSR (`WanVSR` & `FlashVSR`)
//! authored purely on `strassen::author::Net` + `strassen::exec::CudaExecBackend`.
//!
//! Every emitted `OpGraph` node stays strictly inside `strassen::exec::cuda_bind`'s `kernel_domain`
//! (`Reshape`, `Slice`, `Concat`, `Attention(Dense, kv_heads == heads)`) with zero `Permute`,
//! zero implicit broadcasting, and zero `StepCtx`:
//! - [`window_attention_net`] (`WanVSR`, `D = 128`): every query `(qy, qx)` attends to a
//!   `window = (wh, ww)` rectangle in every cached keyframe, centered on `(qy, qx)` and shifted
//!   inward at image borders (`top = clamp(qy - wh/2, 0, height - wh)`,
//!   `left = clamp(qx - ww/2, 0, width - ww)`).
//! - [`local_attention_net`] (`FlashVSR`, GQA `8Q/2KV`, `D = 64`): every query `(qy, qx)` attends
//!   jointly across key planes `0..P`, where plane `p` has half-open truncated window
//!   `[max(0, qy - wh_p/2), min(height, qy + wh_p/2)) × [max(0, qx - ww_p/2), min(width, qx + ww_p/2))`,
//!   with explicit `repeat_axis` K/V head expansion (`kv_heads -> heads`) so every `OpKind::Attention`
//!   node satisfies `cuda_bind`'s `kv_heads == heads` invariant.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use strassen::author::{
    AuthorError, AuthorResult, MemoryWeightResolver, Net, Value, compile_plan_for,
    decode_f32_slice, encode_f32_slice,
};
use strassen::engine::Engine;
use strassen::exec::{
    AttentionMask, AttentionParams, CudaExecBackend, HardwareBudget, OomStepDownRunner, TensorDesc,
    ValId,
};
use strassen::tensor::DType;
use strassen::{Error, Result, SmArch};

/// Spatial 2D attention window `(rows, cols)`.
pub type SpatialWindow = [usize; 2];

/// Maximum exact `(y_groups * x_groups)` tile count before CUDA switches to bounded spatial
/// macro-tiling (keeps small grids / CPU unit tests 100% exact while avoiding `H * W` per-pixel
/// launches on full video frames).
pub(crate) const CUDA_EXACT_TILE_LIMIT: usize = 64;

/// Upper bound on coalesced spatial query tiles per axis on CUDA (`<= 16 * 16 = 256` tiles).
const CUDA_MAX_AXIS_TILES: usize = 16;

/// Replicate `x` along `axis` `count` times via `O(log2(count))` `Concat` so all downstream
/// elementwise ops operate on exact equal shapes (no implicit broadcasting, `#5324`).
pub(crate) fn repeat_axis<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    axis: usize,
    count: usize,
) -> AuthorResult<Value<'p>> {
    if count <= 1 {
        return Ok(x);
    }
    let (mut parts, mut cur, mut rem) = (Vec::new(), x, count);
    while rem > 0 {
        if rem & 1 == 1 {
            parts.push(cur);
        }
        rem >>= 1;
        if rem > 0 {
            cur = net.concat(&[cur, cur], axis)?;
        }
    }
    if parts.len() == 1 {
        Ok(parts[0])
    } else {
        net.concat(&parts, axis)
    }
}

/// Broadcast a `[1, D]` vector to `[B, N, D]` using `Reshape` + `repeat_axis`.
pub(crate) fn broadcast_1d_to_bnd<'p>(
    net: &Net<'p>,
    row_1d: Value<'p>,
    batch: usize,
    tokens: usize,
) -> AuthorResult<Value<'p>> {
    let d = net.shape(row_1d)?[1];
    let r = net.reshape(row_1d, [1, 1, d])?;
    let rb = repeat_axis(net, r, 0, batch)?;
    repeat_axis(net, rb, 1, tokens)
}

/// Expand grouped K/V heads `[B, S, kv_heads, D] -> [B, S, heads, D]` via `Reshape` + `repeat_axis`
/// so every `OpKind::Attention` node obeys `cuda_bind`'s `kv_heads == heads` invariant.
pub(crate) fn expand_kv_heads_net<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    heads: usize,
    kv_heads: usize,
) -> AuthorResult<Value<'p>> {
    if heads == kv_heads {
        return Ok(x);
    }
    let shape = net.shape(x)?;
    let (b, s, d) = (shape[0], shape[1], shape[3]);
    let group = heads / kv_heads;
    let r = net.reshape(x, [b, s, kv_heads, 1, d])?;
    let rep = repeat_axis(net, r, 3, group)?;
    net.reshape(rep, [b, s, heads, d])
}

/// Build row-major 3D interleaved RoPE `(cos, sin)` tables (`[frames * height * width, head_dim/2]`,
/// FP32) matching `RopeTable::from_nd_axes(..., RopeLayout::Interleaved)` bit-for-bit.
pub(crate) fn compute_3d_grid_rope_cos_sin(
    rope_spans: [usize; 3],
    theta: f64,
    height: usize,
    width: usize,
    frames: &[f32],
) -> Result<(Vec<f32>, Vec<f32>)> {
    if !theta.is_finite() || theta <= 0.0 {
        return Err(Error::Config(format!(
            "3D RoPE theta must be positive and finite, got {theta}"
        )));
    }
    for (ax, &d) in rope_spans.iter().enumerate() {
        if d == 0 || !d.is_multiple_of(2) {
            return Err(Error::Config(format!(
                "3D RoPE rope_spans[{ax}] = {d} must be positive and even"
            )));
        }
    }
    let half: usize = rope_spans.iter().sum::<usize>() / 2;
    let seq_len = frames
        .len()
        .checked_mul(height)
        .and_then(|v| v.checked_mul(width))
        .ok_or_else(|| Error::Config("3D RoPE seq_len overflow".into()))?;
    let axis_freqs: [Vec<f64>; 3] = std::array::from_fn(|ax| {
        let d = rope_spans[ax];
        (0..d / 2)
            .map(|i| 1.0 / theta.powf((2 * i) as f64 / (d as f64)))
            .collect()
    });

    let mut cos_vals = Vec::with_capacity(seq_len * half);
    let mut sin_vals = Vec::with_capacity(seq_len * half);
    for &t in frames {
        let tf = f64::from(t);
        for y in 0..height {
            let yf = y as f64;
            for x in 0..width {
                let xf = x as f64;
                for (ax, coord) in [(0usize, tf), (1, yf), (2, xf)] {
                    for &freq in &axis_freqs[ax] {
                        let angle = coord * freq;
                        cos_vals.push(angle.cos() as f32);
                        sin_vals.push(angle.sin() as f32);
                    }
                }
            }
        }
    }
    Ok((cos_vals, sin_vals))
}

/// Group consecutive query indices `0..len` that share identical shifted-inward window origin
/// `origin(q) = clamp(q - win/2, 0, len - win)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ShiftedAxisGroup {
    pub(crate) q_start: usize,
    pub(crate) q_len: usize,
    pub(crate) k_start: usize,
    pub(crate) k_len: usize,
}

fn shifted_axis_groups(len: usize, win: usize) -> Vec<ShiftedAxisGroup> {
    let half = win / 2;
    let max_origin = len - win;
    let mut groups: Vec<ShiftedAxisGroup> = Vec::new();
    for q in 0..len {
        let k_start = q.saturating_sub(half).min(max_origin);
        if let Some(last) = groups.last_mut()
            && last.k_start == k_start
        {
            last.q_len += 1;
            continue;
        }
        groups.push(ShiftedAxisGroup {
            q_start: q,
            q_len: 1,
            k_start,
            k_len: win,
        });
    }
    groups
}

/// Coalesce a 1D query axis `[0..len)` into bounded spatial macro-tiles for CUDA execution so
/// `window_attention_net` emits `O((H/tile) * (W/tile))` saturated attention ops instead of
/// `O(H * W)` single-pixel ops.
pub(crate) fn coalesce_shifted_axis_groups(len: usize, win: usize) -> Vec<ShiftedAxisGroup> {
    let half = win / 2;
    let max_origin = len - win;
    let min_tile_for_cap = len.div_ceil(CUDA_MAX_AXIS_TILES);
    let tile = (win / 3).clamp(4, 16).max(min_tile_for_cap).min(len);
    let mut groups = Vec::with_capacity(len.div_ceil(tile));
    let mut q_start = 0;
    while q_start < len {
        let q_end = (q_start + tile).min(len);
        let q_mid = q_start + (q_end - q_start) / 2;
        let base_start = q_mid.saturating_sub(half).min(max_origin);
        let k_start = base_start.min(q_start);
        let k_end = (base_start + win).max(q_end).min(len);
        groups.push(ShiftedAxisGroup {
            q_start,
            q_len: q_end - q_start,
            k_start,
            k_len: k_end - k_start,
        });
        q_start = q_end;
    }
    groups
}

/// Exact shifted-inward 2D windowed self-attention (`WanVSR`) authored purely on [`Net`].
///
/// - `q`: `[B, height * width, heads, head_dim]`
/// - `k`, `v`: `[B, frames * height * width, heads, head_dim]` (`frames >= 1`)
/// - `window`: `[wh, ww]` (clamped to `[wh.min(height), ww.min(width)]`)
///
/// Returns `[B, height * width, heads, head_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn window_attention_net<'p>(
    net: &Net<'p>,
    q: Value<'p>,
    k: Value<'p>,
    v: Value<'p>,
    height: usize,
    width: usize,
    window: SpatialWindow,
    use_macro_tiling: bool,
) -> AuthorResult<Value<'p>> {
    if height == 0 || width == 0 {
        return Err(AuthorError::InvalidShape {
            op: "window_attention".to_owned(),
            detail: format!("requires positive spatial grid, got ({height}, {width})"),
        });
    }
    if window[0] == 0 || window[1] == 0 {
        return Err(AuthorError::InvalidShape {
            op: "window_attention".to_owned(),
            detail: format!("requires positive window size, got {window:?}"),
        });
    }
    let q_desc = net.desc(q)?;
    let k_desc = net.desc(k)?;
    let v_desc = net.desc(v)?;
    if q_desc.shape.len() != 4 || k_desc.shape.len() != 4 || v_desc.shape.len() != 4 {
        return Err(AuthorError::InvalidShape {
            op: "window_attention".to_owned(),
            detail: format!(
                "expects 4D [B, S, H, D] tensors, got q={:?}, k={:?}, v={:?}",
                q_desc.shape, k_desc.shape, v_desc.shape
            ),
        });
    }
    let hw = height
        .checked_mul(width)
        .ok_or_else(|| AuthorError::InvalidShape {
            op: "window_attention".to_owned(),
            detail: "height * width overflow".to_owned(),
        })?;
    let [batch, s_q, heads, head_dim] = [
        q_desc.shape[0],
        q_desc.shape[1],
        q_desc.shape[2],
        q_desc.shape[3],
    ];
    let [bk, s_k, hk, dk] = [
        k_desc.shape[0],
        k_desc.shape[1],
        k_desc.shape[2],
        k_desc.shape[3],
    ];
    if batch == 0 || heads == 0 || head_dim == 0 || s_q != hw {
        return Err(AuthorError::InvalidShape {
            op: "window_attention".to_owned(),
            detail: format!("invalid q shape {:?} for grid ({height}, {width})", q_desc.shape),
        });
    }
    if k_desc.shape != v_desc.shape || bk != batch || hk != heads || dk != head_dim {
        return Err(AuthorError::InvalidShape {
            op: "window_attention".to_owned(),
            detail: format!(
                "q/k/v shape mismatch: q={:?}, k={:?}, v={:?}",
                q_desc.shape, k_desc.shape, v_desc.shape
            ),
        });
    }
    if s_k == 0 || !s_k.is_multiple_of(hw) {
        return Err(AuthorError::InvalidShape {
            op: "window_attention".to_owned(),
            detail: format!("k seq len {s_k} must be a positive multiple of {hw}"),
        });
    }
    if q_desc.dtype != k_desc.dtype || q_desc.dtype != v_desc.dtype {
        return Err(AuthorError::InvalidOp {
            op: "window_attention".to_owned(),
            detail: format!(
                "dtype mismatch: q={}, k={}, v={}",
                q_desc.dtype, k_desc.dtype, v_desc.dtype
            ),
        });
    }

    let frames = s_k / hw;
    let eff_wh = window[0].min(height);
    let eff_ww = window[1].min(width);
    let params = AttentionParams {
        heads,
        kv_heads: heads,
        head_dim,
        mask: AttentionMask::Dense,
        scale: None,
    };

    // Full-frame fast path: single dense SDPA op.
    if eff_wh == height && eff_ww == width {
        return net.attention(q, k, v, params);
    }

    let mut y_groups = shifted_axis_groups(height, eff_wh);
    let mut x_groups = shifted_axis_groups(width, eff_ww);
    if use_macro_tiling && y_groups.len().saturating_mul(x_groups.len()) > CUDA_EXACT_TILE_LIMIT {
        y_groups = coalesce_shifted_axis_groups(height, eff_wh);
        x_groups = coalesce_shifted_axis_groups(width, eff_ww);
    }

    let q_5d = net.reshape(q, [batch, height, width, heads, head_dim])?;
    let k_6d = net.reshape(k, [batch, frames, height, width, heads, head_dim])?;
    let v_6d = net.reshape(v, [batch, frames, height, width, heads, head_dim])?;

    let mut buckets: BTreeMap<(usize, usize), Vec<(usize, usize)>> = BTreeMap::new();
    for (yi, yg) in y_groups.iter().enumerate() {
        for (xi, xg) in x_groups.iter().enumerate() {
            let q_tokens = yg.q_len * xg.q_len;
            let k_tokens = frames * yg.k_len * xg.k_len;
            buckets.entry((q_tokens, k_tokens)).or_default().push((yi, xi));
        }
    }

    let mut grid_cells: Vec<Vec<Option<Value<'p>>>> =
        vec![vec![None; x_groups.len()]; y_groups.len()];

    for ((q_tokens, k_tokens), coords) in buckets {
        let mut q_list = Vec::with_capacity(coords.len());
        let mut k_list = Vec::with_capacity(coords.len());
        let mut v_list = Vec::with_capacity(coords.len());

        for &(yi, xi) in &coords {
            let yg = &y_groups[yi];
            let xg = &x_groups[xi];
            let q_y = net.slice(q_5d, 1, yg.q_start, yg.q_len)?;
            let q_yx = net.slice(q_y, 2, xg.q_start, xg.q_len)?;
            q_list.push(net.reshape(q_yx, [batch, q_tokens, heads, head_dim])?);

            let k_y = net.slice(k_6d, 2, yg.k_start, yg.k_len)?;
            let k_yx = net.slice(k_y, 3, xg.k_start, xg.k_len)?;
            k_list.push(net.reshape(k_yx, [batch, k_tokens, heads, head_dim])?);

            let v_y = net.slice(v_6d, 2, yg.k_start, yg.k_len)?;
            let v_yx = net.slice(v_y, 3, xg.k_start, xg.k_len)?;
            v_list.push(net.reshape(v_yx, [batch, k_tokens, heads, head_dim])?);
        }

        let (q_b, k_b, v_b) = if coords.len() == 1 {
            (q_list[0], k_list[0], v_list[0])
        } else {
            (
                net.concat(&q_list, 0)?,
                net.concat(&k_list, 0)?,
                net.concat(&v_list, 0)?,
            )
        };
        let y_b = net.attention(q_b, k_b, v_b, params.clone())?;

        for (t_idx, &(yi, xi)) in coords.iter().enumerate() {
            let yg = &y_groups[yi];
            let xg = &x_groups[xi];
            let tile = if coords.len() == 1 {
                y_b
            } else {
                net.slice(y_b, 0, t_idx * batch, batch)?
            };
            grid_cells[yi][xi] = Some(net.reshape(
                tile,
                [batch, yg.q_len, xg.q_len, heads, head_dim],
            )?);
        }
    }

    let mut row_bands = Vec::with_capacity(y_groups.len());
    for row in grid_cells {
        let cells: Vec<Value<'p>> = row.into_iter().map(|c| c.expect("tile cell filled")).collect();
        let band = if cells.len() == 1 {
            cells[0]
        } else {
            net.concat(&cells, 2)?
        };
        row_bands.push(band);
    }
    let full = if row_bands.len() == 1 {
        row_bands[0]
    } else {
        net.concat(&row_bands, 1)?
    };
    net.reshape(full, [batch, hw, heads, head_dim])
}

/// Contiguous run of planes sharing an identical `(wh, ww)` half-open truncated window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PlaneWindowRun {
    plane_start: usize,
    plane_count: usize,
    wh: usize,
    ww: usize,
}

fn coalesce_plane_runs(windows: &[SpatialWindow]) -> Vec<PlaneWindowRun> {
    let mut runs: Vec<PlaneWindowRun> = Vec::new();
    for (idx, &[wh, ww]) in windows.iter().enumerate() {
        if let Some(last) = runs.last_mut()
            && last.wh == wh
            && last.ww == ww
        {
            last.plane_count += 1;
            continue;
        }
        runs.push(PlaneWindowRun {
            plane_start: idx,
            plane_count: 1,
            wh,
            ww,
        });
    }
    runs
}

/// Group consecutive query coordinates along one axis that have the exact same truncated
/// half-open `[lo, hi)` bounds across every plane run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TruncatedAxisGroup {
    pub(crate) q_start: usize,
    pub(crate) q_len: usize,
    /// Per-run `(start, len)` slices along this spatial axis.
    pub(crate) run_ranges: Vec<(usize, usize)>,
}

fn truncated_axis_groups(len: usize, run_wins: &[usize]) -> Vec<TruncatedAxisGroup> {
    let mut groups: Vec<TruncatedAxisGroup> = Vec::new();
    for q in 0..len {
        let ranges: Vec<(usize, usize)> = run_wins
            .iter()
            .map(|&win| {
                let half = win / 2;
                let lo = q.saturating_sub(half);
                let hi = q.saturating_add(half).min(len);
                (lo, hi - lo)
            })
            .collect();
        if let Some(last) = groups.last_mut()
            && last.run_ranges == ranges
        {
            last.q_len += 1;
            continue;
        }
        groups.push(TruncatedAxisGroup {
            q_start: q,
            q_len: 1,
            run_ranges: ranges,
        });
    }
    groups
}

/// Coalesce a 1D query axis `[0..len)` into bounded spatial macro-tiles for CUDA `local_attention_net`.
pub(crate) fn coalesce_truncated_axis_groups(
    len: usize,
    run_wins: &[usize],
) -> Vec<TruncatedAxisGroup> {
    let min_win = run_wins.iter().copied().min().unwrap_or(len).max(1);
    let min_tile_for_cap = len.div_ceil(CUDA_MAX_AXIS_TILES);
    let tile = (min_win / 3).clamp(4, 16).max(min_tile_for_cap).min(len);
    let mut groups = Vec::with_capacity(len.div_ceil(tile));
    let mut q_start = 0;
    while q_start < len {
        let q_end = (q_start + tile).min(len);
        let q_mid = q_start + (q_end - q_start) / 2;
        let run_ranges = run_wins
            .iter()
            .map(|&win| {
                let half = win / 2;
                let lo = q_mid.saturating_sub(half).min(q_start);
                let hi = q_mid.saturating_add(half).max(q_end).min(len);
                (lo, hi - lo)
            })
            .collect();
        groups.push(TruncatedAxisGroup {
            q_start,
            q_len: q_end - q_start,
            run_ranges,
        });
        q_start = q_end;
    }
    groups
}

/// Exact half-open truncated 2D grouped-query local attention (`FlashVSR`) authored purely on [`Net`].
///
/// Expands grouped K/V heads (`hk -> hq`) inside `Net` via `repeat_axis` so every emitted
/// `OpKind::Attention` node obeys `cuda_bind`'s `kv_heads == heads` invariant.
#[allow(clippy::too_many_arguments)]
pub fn local_attention_net<'p>(
    net: &Net<'p>,
    q: Value<'p>,
    k: Value<'p>,
    v: Value<'p>,
    height: usize,
    width: usize,
    windows: &[SpatialWindow],
    use_macro_tiling: bool,
) -> AuthorResult<Value<'p>> {
    if height == 0 || width == 0 {
        return Err(AuthorError::InvalidShape {
            op: "local_attention".to_owned(),
            detail: format!("requires positive spatial grid, got ({height}, {width})"),
        });
    }
    if windows.is_empty() {
        return Err(AuthorError::InvalidShape {
            op: "local_attention".to_owned(),
            detail: "requires at least one plane window".to_owned(),
        });
    }
    for (p, &[wh, ww]) in windows.iter().enumerate() {
        if wh < 2 || ww < 2 || !wh.is_multiple_of(2) || !ww.is_multiple_of(2) {
            return Err(AuthorError::InvalidShape {
                op: "local_attention".to_owned(),
                detail: format!("plane {p} window [{wh}, {ww}] must have even dimensions >= 2"),
            });
        }
    }
    let q_desc = net.desc(q)?;
    let k_desc = net.desc(k)?;
    let v_desc = net.desc(v)?;
    if q_desc.shape.len() != 4 || k_desc.shape.len() != 4 || v_desc.shape.len() != 4 {
        return Err(AuthorError::InvalidShape {
            op: "local_attention".to_owned(),
            detail: format!(
                "expects 4D [B, S, H, D] tensors, got q={:?}, k={:?}, v={:?}",
                q_desc.shape, k_desc.shape, v_desc.shape
            ),
        });
    }
    let hw = height
        .checked_mul(width)
        .ok_or_else(|| AuthorError::InvalidShape {
            op: "local_attention".to_owned(),
            detail: "height * width overflow".to_owned(),
        })?;
    let planes = windows.len();
    let expected_sk = planes
        .checked_mul(hw)
        .ok_or_else(|| AuthorError::InvalidShape {
            op: "local_attention".to_owned(),
            detail: "planes * height * width overflow".to_owned(),
        })?;
    let [batch, s_q, hq, head_dim] = [
        q_desc.shape[0],
        q_desc.shape[1],
        q_desc.shape[2],
        q_desc.shape[3],
    ];
    let [bk, s_k, hk, dk] = [
        k_desc.shape[0],
        k_desc.shape[1],
        k_desc.shape[2],
        k_desc.shape[3],
    ];
    if batch == 0 || hq == 0 || hk == 0 || head_dim == 0 || s_q != hw {
        return Err(AuthorError::InvalidShape {
            op: "local_attention".to_owned(),
            detail: format!("invalid q shape {:?} for grid ({height}, {width})", q_desc.shape),
        });
    }
    if k_desc.shape != v_desc.shape || bk != batch || s_k != expected_sk || dk != head_dim {
        return Err(AuthorError::InvalidShape {
            op: "local_attention".to_owned(),
            detail: format!(
                "k/v shape mismatch: q={:?}, k={:?}, v={:?} (expected seq {expected_sk})",
                q_desc.shape, k_desc.shape, v_desc.shape
            ),
        });
    }
    if q_desc.dtype != k_desc.dtype || q_desc.dtype != v_desc.dtype {
        return Err(AuthorError::InvalidOp {
            op: "local_attention".to_owned(),
            detail: format!(
                "dtype mismatch: q={}, k={}, v={}",
                q_desc.dtype, k_desc.dtype, v_desc.dtype
            ),
        });
    }
    if !hq.is_multiple_of(hk) {
        return Err(AuthorError::InvalidShape {
            op: "local_attention".to_owned(),
            detail: format!("heads {hq} must be divisible by kv_heads {hk}"),
        });
    }

    let runs = coalesce_plane_runs(windows);
    let params = AttentionParams {
        heads: hq,
        kv_heads: hq,
        head_dim,
        mask: AttentionMask::Dense,
        scale: None,
    };

    // Fast path: every query sees the full spatial extent of every plane.
    if runs.iter().all(|r| r.wh / 2 >= height && r.ww / 2 >= width) {
        let k_exp = expand_kv_heads_net(net, k, hq, hk)?;
        let v_exp = expand_kv_heads_net(net, v, hq, hk)?;
        return net.attention(q, k_exp, v_exp, params);
    }

    let run_wh: Vec<usize> = runs.iter().map(|r| r.wh).collect();
    let run_ww: Vec<usize> = runs.iter().map(|r| r.ww).collect();
    let mut y_groups = truncated_axis_groups(height, &run_wh);
    let mut x_groups = truncated_axis_groups(width, &run_ww);
    if use_macro_tiling && y_groups.len().saturating_mul(x_groups.len()) > CUDA_EXACT_TILE_LIMIT {
        y_groups = coalesce_truncated_axis_groups(height, &run_wh);
        x_groups = coalesce_truncated_axis_groups(width, &run_ww);
    }

    let q_5d = net.reshape(q, [batch, height, width, hq, head_dim])?;
    let k_6d = net.reshape(k, [batch, planes, height, width, hk, head_dim])?;
    let v_6d = net.reshape(v, [batch, planes, height, width, hk, head_dim])?;

    let mut run_kv = Vec::with_capacity(runs.len());
    for r in &runs {
        if runs.len() == 1 {
            run_kv.push((k_6d, v_6d));
        } else {
            run_kv.push((
                net.slice(k_6d, 1, r.plane_start, r.plane_count)?,
                net.slice(v_6d, 1, r.plane_start, r.plane_count)?,
            ));
        }
    }

    let mut buckets: BTreeMap<(usize, usize), Vec<(usize, usize)>> = BTreeMap::new();
    for (yi, yg) in y_groups.iter().enumerate() {
        for (xi, xg) in x_groups.iter().enumerate() {
            let q_tokens = yg.q_len * xg.q_len;
            let mut total_k = 0usize;
            for (run_idx, r) in runs.iter().enumerate() {
                let (_, y_len) = yg.run_ranges[run_idx];
                let (_, x_len) = xg.run_ranges[run_idx];
                total_k += r.plane_count * y_len * x_len;
            }
            buckets.entry((q_tokens, total_k)).or_default().push((yi, xi));
        }
    }

    let mut grid_cells: Vec<Vec<Option<Value<'p>>>> =
        vec![vec![None; x_groups.len()]; y_groups.len()];

    for ((q_tokens, _total_k), coords) in buckets {
        let mut q_list = Vec::with_capacity(coords.len());
        let mut k_list = Vec::with_capacity(coords.len());
        let mut v_list = Vec::with_capacity(coords.len());

        for &(yi, xi) in &coords {
            let yg = &y_groups[yi];
            let xg = &x_groups[xi];
            let q_y = net.slice(q_5d, 1, yg.q_start, yg.q_len)?;
            let q_yx = net.slice(q_y, 2, xg.q_start, xg.q_len)?;
            q_list.push(net.reshape(q_yx, [batch, q_tokens, hq, head_dim])?);

            let mut k_parts = Vec::with_capacity(runs.len());
            let mut v_parts = Vec::with_capacity(runs.len());
            for (run_idx, r) in runs.iter().enumerate() {
                let (y_start, y_len) = yg.run_ranges[run_idx];
                let (x_start, x_len) = xg.run_ranges[run_idx];
                let run_tokens = r.plane_count * y_len * x_len;
                let (kr, vr) = run_kv[run_idx];
                let ky = net.slice(kr, 2, y_start, y_len)?;
                let kyx = net.slice(ky, 3, x_start, x_len)?;
                k_parts.push(net.reshape(kyx, [batch, run_tokens, hk, head_dim])?);

                let vy = net.slice(vr, 2, y_start, y_len)?;
                let vyx = net.slice(vy, 3, x_start, x_len)?;
                v_parts.push(net.reshape(vyx, [batch, run_tokens, hk, head_dim])?);
            }
            let k_tile = if k_parts.len() == 1 {
                k_parts[0]
            } else {
                net.concat(&k_parts, 1)?
            };
            let v_tile = if v_parts.len() == 1 {
                v_parts[0]
            } else {
                net.concat(&v_parts, 1)?
            };
            k_list.push(k_tile);
            v_list.push(v_tile);
        }

        let (q_b, k_b_hk, v_b_hk) = if coords.len() == 1 {
            (q_list[0], k_list[0], v_list[0])
        } else {
            (
                net.concat(&q_list, 0)?,
                net.concat(&k_list, 0)?,
                net.concat(&v_list, 0)?,
            )
        };
        let k_b = expand_kv_heads_net(net, k_b_hk, hq, hk)?;
        let v_b = expand_kv_heads_net(net, v_b_hk, hq, hk)?;
        let y_b = net.attention(q_b, k_b, v_b, params.clone())?;

        for (t_idx, &(yi, xi)) in coords.iter().enumerate() {
            let yg = &y_groups[yi];
            let xg = &x_groups[xi];
            let tile = if coords.len() == 1 {
                y_b
            } else {
                net.slice(y_b, 0, t_idx * batch, batch)?
            };
            grid_cells[yi][xi] = Some(net.reshape(
                tile,
                [batch, yg.q_len, xg.q_len, hq, head_dim],
            )?);
        }
    }

    let mut row_bands = Vec::with_capacity(y_groups.len());
    for row in grid_cells {
        let cells: Vec<Value<'p>> = row.into_iter().map(|c| c.expect("tile cell filled")).collect();
        let band = if cells.len() == 1 {
            cells[0]
        } else {
            net.concat(&cells, 2)?
        };
        row_bands.push(band);
    }
    let full = if row_bands.len() == 1 {
        row_bands[0]
    } else {
        net.concat(&row_bands, 1)?
    };
    net.reshape(full, [batch, hw, hq, head_dim])
}

/// Standalone host wrapper executing [`window_attention_net`] through `Net::record` +
/// `compile_plan_for` + `CudaExecBackend` (`OomStepDownRunner`) in `dtype` (`F32` or `Bf16`).
#[allow(clippy::too_many_arguments)]
pub fn window_attention(
    q_f32: &[f32],
    k_f32: &[f32],
    v_f32: &[f32],
    q_shape: [usize; 4],
    k_shape: [usize; 4],
    height: usize,
    width: usize,
    window: SpatialWindow,
    dtype: DType,
) -> Result<Vec<f32>> {
    let q_numel: usize = q_shape.iter().product();
    let k_numel: usize = k_shape.iter().product();
    if q_f32.len() != q_numel || k_f32.len() != k_numel || v_f32.len() != k_numel {
        return Err(Error::Config(format!(
            "window_attention buffer length mismatch: q={} ({q_shape:?}), k={} ({k_shape:?}), v={}",
            q_f32.len(),
            k_f32.len(),
            v_f32.len()
        )));
    }
    let resolver = MemoryWeightResolver::new();
    let descs = [
        ("q", TensorDesc::contiguous(q_shape.to_vec(), dtype)),
        ("k", TensorDesc::contiguous(k_shape.to_vec(), dtype)),
        ("v", TensorDesc::contiguous(k_shape.to_vec(), dtype)),
    ];
    let graph = Net::record(&descs, &resolver, |net, ins| {
        window_attention_net(net, ins[0], ins[1], ins[2], height, width, window, false)
    })
    .map_err(|e| Error::Config(e.to_string()))?;

    let mut backend = CudaExecBackend::new(Engine::cpu(SmArch::Sm120));
    let budget = HardwareBudget {
        usable_vram_bytes: 2 * 1024 * 1024 * 1024,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 1.0,
    };
    let ladder = compile_plan_for(&graph, &backend, &budget)
        .map_err(|e| Error::Schedule(e.to_string()))?;
    let mut inputs: BTreeMap<ValId, Vec<u8>> = BTreeMap::new();
    inputs.insert(
        graph.inputs[0],
        encode_f32_slice(q_f32, dtype).map_err(|e| Error::Config(e.to_string()))?,
    );
    inputs.insert(
        graph.inputs[1],
        encode_f32_slice(k_f32, dtype).map_err(|e| Error::Config(e.to_string()))?,
    );
    inputs.insert(
        graph.inputs[2],
        encode_f32_slice(v_f32, dtype).map_err(|e| Error::Config(e.to_string()))?,
    );
    let (out, _) = OomStepDownRunner::run(&graph, &ladder, &mut backend, &inputs)
        .map_err(|e| Error::Kernel(e.to_string()))?;
    let bytes = out
        .outputs
        .get(&graph.outputs[0])
        .ok_or_else(|| Error::Kernel("window_attention missing output".into()))?;
    decode_f32_slice(bytes, dtype).map_err(|e| Error::Config(e.to_string()))
}

/// Standalone host wrapper executing [`local_attention_net`] through `Net::record` +
/// `compile_plan_for` + `CudaExecBackend` (`OomStepDownRunner`) in `dtype` (`F32` or `Bf16`).
#[allow(clippy::too_many_arguments)]
pub fn local_attention(
    q_f32: &[f32],
    k_f32: &[f32],
    v_f32: &[f32],
    q_shape: [usize; 4],
    k_shape: [usize; 4],
    height: usize,
    width: usize,
    windows: &[SpatialWindow],
    dtype: DType,
) -> Result<Vec<f32>> {
    let q_numel: usize = q_shape.iter().product();
    let k_numel: usize = k_shape.iter().product();
    if q_f32.len() != q_numel || k_f32.len() != k_numel || v_f32.len() != k_numel {
        return Err(Error::Config(format!(
            "local_attention buffer length mismatch: q={} ({q_shape:?}), k={} ({k_shape:?}), v={}",
            q_f32.len(),
            k_f32.len(),
            v_f32.len()
        )));
    }
    let resolver = MemoryWeightResolver::new();
    let descs = [
        ("q", TensorDesc::contiguous(q_shape.to_vec(), dtype)),
        ("k", TensorDesc::contiguous(k_shape.to_vec(), dtype)),
        ("v", TensorDesc::contiguous(k_shape.to_vec(), dtype)),
    ];
    let graph = Net::record(&descs, &resolver, |net, ins| {
        local_attention_net(net, ins[0], ins[1], ins[2], height, width, windows, false)
    })
    .map_err(|e| Error::Config(e.to_string()))?;

    let mut backend = CudaExecBackend::new(Engine::cpu(SmArch::Sm120));
    let budget = HardwareBudget {
        usable_vram_bytes: 2 * 1024 * 1024 * 1024,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 1.0,
    };
    let ladder = compile_plan_for(&graph, &backend, &budget)
        .map_err(|e| Error::Schedule(e.to_string()))?;
    let mut inputs: BTreeMap<ValId, Vec<u8>> = BTreeMap::new();
    inputs.insert(
        graph.inputs[0],
        encode_f32_slice(q_f32, dtype).map_err(|e| Error::Config(e.to_string()))?,
    );
    inputs.insert(
        graph.inputs[1],
        encode_f32_slice(k_f32, dtype).map_err(|e| Error::Config(e.to_string()))?,
    );
    inputs.insert(
        graph.inputs[2],
        encode_f32_slice(v_f32, dtype).map_err(|e| Error::Config(e.to_string()))?,
    );
    let (out, _) = OomStepDownRunner::run(&graph, &ladder, &mut backend, &inputs)
        .map_err(|e| Error::Kernel(e.to_string()))?;
    let bytes = out
        .outputs
        .get(&graph.outputs[0])
        .ok_or_else(|| Error::Kernel("local_attention missing output".into()))?;
    decode_f32_slice(bytes, dtype).map_err(|e| Error::Config(e.to_string()))
}
