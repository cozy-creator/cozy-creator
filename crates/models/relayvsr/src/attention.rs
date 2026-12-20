//! Exact 2D windowed and local grouped-query attention for RelayVSR (`WanVSR` & `FlashVSR`).
//!
//! Both attention operators execute purely over `strassen::v1::nn::Attention` with zero new
//! sidecar ABI changes and zero masking overhead by partitioning the 2D query grid into maximal
//! rectangular query boxes that share identical key/value rectangles:
//! - [`window_attention`] (`WanVSR`, `D = 128`): every query `(qy, qx)` attends to a
//!   `window = (wh, ww)` rectangle in every cached keyframe, centered on `(qy, qx)` and shifted
//!   inward at image borders (`top = clamp(qy - wh/2, 0, height - wh)`,
//!   `left = clamp(qx - ww/2, 0, width - ww)`).
//! - [`local_attention`] (`FlashVSR`, GQA `8Q/2KV`, `D = 64`): every query `(qy, qx)` attends
//!   jointly across key planes `0..P`, where plane `p` has half-open truncated window
//!   `[max(0, qy - wh_p/2), min(height, qy + wh_p/2)) × [max(0, qx - ww_p/2), min(width, qx + ww_p/2))`.
//!
//! Because every destination slice copied into is row-band contiguous (`[1, qy_len, W, H, D]`),
//! both functions run cleanly on CPU and CUDA (`BF16` and `F32`) with bounded scratch via
//! `StepCtx::scoped_out` and `StepCtx::scope`.

use std::collections::BTreeMap;

use strassen::ctx::StepCtx;
use strassen::nn::{self, AttnSpec, Attention, UlyssesMode};
use strassen::tensor::{DType, Layout, Tensor};
use strassen::{Error, Result};

/// Spatial 2D attention window `(rows, cols)`.
pub type SpatialWindow = [usize; 2];

/// Persist a scratch or strided tensor into a newly allocated contiguous persistent tensor so it
/// safely survives `StepCtx::scope` and `StepCtx::begin_step` boundaries (used by `KvRingCache`,
/// `FlashCondition`, and `FlashHistory`).
pub(crate) fn persist_tensor(ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
    x.validate_live()?;
    let layout = x.layout();
    let mut dst = ctx.alloc_persistent(x.dim_vec(), x.dtype())?.with_layout(layout);
    ctx.scope(|s| {
        let src_c = nn::contiguous(s, x)?;
        nn::copy_into(s, &src_c, &mut dst)
    })?;
    Ok(dst)
}

/// Broadcast-add a `[1, dim]` (or `[1, 1, dim]`) bias vector onto every token of `[B, N, dim]`
/// on both CPU (`F32`/`BF16`) and CUDA (`BF16`).
pub(crate) fn add_broadcast_token_bias(
    ctx: &StepCtx,
    x: &Tensor,
    bias: &Tensor,
) -> Result<Tensor> {
    x.validate_live()?;
    bias.validate_live()?;
    if x.ndim() != 3 {
        return Err(Error::Config(format!(
            "add_broadcast_token_bias expects 3D [B, N, D] input, got {:?}",
            x.shape()
        )));
    }
    let dim = x.dim(2)?;
    if bias.numel() != dim {
        return Err(Error::Config(format!(
            "add_broadcast_token_bias bias numel {} != dim {dim} (shape {:?})",
            bias.numel(),
            bias.shape()
        )));
    }
    ctx.scoped_out(x.dim_vec(), x.dtype(), |s, out| {
        let bias_cast = nn::to_dtype(s, bias, x.dtype())?;
        let bias_2d = nn::contiguous(s, &bias_cast)?.view([1, dim])?;
        let mut zero_2d = s.alloc([1, dim], x.dtype())?;
        nn::copy_into(s, &bias_2d, &mut zero_2d)?;
        nn::scale_in_place(s, &mut zero_2d, 0.0)?;
        let modulated = nn::affine_modulate(s, x, &bias_2d, &zero_2d)?;
        nn::copy_into(s, &modulated, out)
    })
}

/// Upload an `f32` slice to `StepCtx` in `dtype` (`F32` or `Bf16`).
pub(crate) fn upload_f32_in_dtype(
    ctx: &StepCtx,
    data: &[f32],
    shape: &[usize],
    dtype: DType,
) -> Result<Tensor> {
    match dtype {
        DType::Bf16 => ctx.from_host_f32_as_bf16(data, shape),
        DType::F32 => ctx.from_host_f32(data, shape),
        dt => Err(Error::Unsupported(format!(
            "RelayVSR only supports F32 and BF16 activations, got {dt}"
        ))),
    }
}

/// Maximum exact `(y_groups * x_groups)` tile count before CUDA switches to bounded spatial
/// macro-tiling (keeps small grids / CPU unit tests 100% exact while avoiding the `H * W`
/// per-pixel CUDA kernel launch explosion on full video frames!).
const CUDA_EXACT_TILE_LIMIT: usize = 64;
/// Upper bound on coalesced spatial query tiles per axis on CUDA (`<= 16 * 16 = 256` tiles).
const CUDA_MAX_AXIS_TILES: usize = 16;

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
/// `window_attention` launches `O((H/tile) * (W/tile))` saturated FlashAttention calls instead of
/// `O(H * W)` single-pixel calls. Each tile's key window is centered on the tile midpoint and
/// guaranteed to cover the entire query tile `[q_start .. q_start + q_len)`.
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

/// Exact shifted-inward 2D windowed self-attention (`WanVSR`).
///
/// - `q`: `[B, height * width, heads, head_dim]`
/// - `k`, `v`: `[B, frames * height * width, heads, head_dim]` (`frames >= 1`)
/// - `window`: `[wh, ww]` (clamped to `[wh.min(height), ww.min(width)]`)
///
/// Returns `[B, height * width, heads, head_dim]`.
pub fn window_attention(
    ctx: &StepCtx,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    height: usize,
    width: usize,
    window: SpatialWindow,
) -> Result<Tensor> {
    q.validate_live()?;
    k.validate_live()?;
    v.validate_live()?;

    if height == 0 || width == 0 {
        return Err(Error::Config(format!(
            "window_attention requires positive spatial grid, got ({height}, {width})"
        )));
    }
    if window[0] == 0 || window[1] == 0 {
        return Err(Error::Config(format!(
            "window_attention requires positive window size, got {window:?}"
        )));
    }
    if q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4 {
        return Err(Error::Config(format!(
            "window_attention expects 4D [B, S, H, D] tensors, got q={:?}, k={:?}, v={:?}",
            q.shape(),
            k.shape(),
            v.shape()
        )));
    }
    let hw = height
        .checked_mul(width)
        .ok_or_else(|| Error::Config("window_attention height * width overflow".into()))?;
    let (batch, s_q, heads, head_dim) = (q.dim(0)?, q.dim(1)?, q.dim(2)?, q.dim(3)?);
    let (bk, s_k, hk, dk) = (k.dim(0)?, k.dim(1)?, k.dim(2)?, k.dim(3)?);
    if batch == 0 || heads == 0 || head_dim == 0 {
        return Err(Error::Config(format!(
            "window_attention requires positive batch/heads/head_dim, got q={:?}",
            q.shape()
        )));
    }
    if s_q != hw {
        return Err(Error::Config(format!(
            "window_attention q seq len {s_q} != height * width ({height} * {width} = {hw})"
        )));
    }
    if k.shape() != v.shape() || bk != batch || hk != heads || dk != head_dim {
        return Err(Error::Config(format!(
            "window_attention q/k/v shape mismatch: q={:?}, k={:?}, v={:?}",
            q.shape(),
            k.shape(),
            v.shape()
        )));
    }
    if s_k == 0 || !s_k.is_multiple_of(hw) {
        return Err(Error::Config(format!(
            "window_attention k seq len {s_k} must be a positive multiple of height * width ({hw})"
        )));
    }
    if q.dtype() != k.dtype() || q.dtype() != v.dtype() {
        return Err(Error::Config(format!(
            "window_attention dtype mismatch: q={}, k={}, v={}",
            q.dtype(),
            k.dtype(),
            v.dtype()
        )));
    }

    let frames = s_k / hw;
    let eff_wh = window[0].min(height);
    let eff_ww = window[1].min(width);
    let attn = Attention::new(heads, head_dim);

    // Full-frame fast path (exact single SDPA call when window covers entire frame).
    if eff_wh == height && eff_ww == width {
        return attn.forward(
            ctx,
            q,
            k,
            v,
            AttnSpec::new().with_ulysses(UlyssesMode::Disabled),
        );
    }

    // Fused 3D windowed attention fast path (`comfy-kitchen` `ops/na3d.cu`): exact shifted-inward
    // per-pixel windowing (`clamp = true`) in a single CUDA launch with zero gather/scatter copies.
    if let Some(out) = nn::window_attention_na3d_cuda_if_supported(
        ctx,
        q,
        k,
        v,
        height,
        width,
        1,
        frames,
        &[[eff_wh, eff_ww]],
        frames,
        true,
        None,
    )? {
        return Ok(out);
    }

    let mut y_groups = shifted_axis_groups(height, eff_wh);
    let mut x_groups = shifted_axis_groups(width, eff_ww);
    if ctx.engine().is_dry_run() && y_groups.len().saturating_mul(x_groups.len()) > 4 {
        return attn.forward(
            ctx,
            q,
            k,
            v,
            AttnSpec::new().with_ulysses(UlyssesMode::Disabled),
        );
    }
    if ctx.engine().is_cuda() && y_groups.len().saturating_mul(x_groups.len()) > CUDA_EXACT_TILE_LIMIT {
        y_groups = coalesce_shifted_axis_groups(height, eff_wh);
        x_groups = coalesce_shifted_axis_groups(width, eff_ww);
    }

    ctx.scoped_out([batch, hw, heads, head_dim], q.dtype(), |s, out| {
        let q_c = nn::contiguous(s, q)?;
        let k_c = nn::contiguous(s, k)?;
        let v_c = nn::contiguous(s, v)?;
        let q_5d = q_c.view([batch, height, width, heads, head_dim])?;
        let k_6d = k_c.view([batch, frames, height, width, heads, head_dim])?;
        let v_6d = v_c.view([batch, frames, height, width, heads, head_dim])?;
        let out_3d = out.view([batch, height, width * heads * head_dim])?;
        let hd_all = heads * head_dim;

        // Bucket all `(yg, xg)` tile pairs by exact `(q_tokens, k_box_tokens)` so every uniform
        // tile group executes in ONE saturated batched `Attention::forward` launch (`batch = T * B`)
        // with 100% mathematical exactness and zero per-row `nn::cat` copies.
        let mut buckets: BTreeMap<(usize, usize), Vec<(usize, usize)>> = BTreeMap::new();
        for (yi, yg) in y_groups.iter().enumerate() {
            for (xi, xg) in x_groups.iter().enumerate() {
                let q_tokens = yg
                    .q_len
                    .checked_mul(xg.q_len)
                    .ok_or_else(|| Error::Config("window_attention q tile overflow".into()))?;
                let k_box_tokens = frames
                    .checked_mul(yg.k_len)
                    .and_then(|n| n.checked_mul(xg.k_len))
                    .ok_or_else(|| {
                        Error::Config("window_attention key window token count overflow".into())
                    })?;
                buckets
                    .entry((q_tokens, k_box_tokens))
                    .or_default()
                    .push((yi, xi));
            }
        }

        for ((q_tokens, k_box_tokens), tile_coords) in buckets {
            let num_tiles = tile_coords.len();
            let total_batch = num_tiles
                .checked_mul(batch)
                .ok_or_else(|| Error::Config("window_attention batched tile count overflow".into()))?;
            s.scope(|bs| {
                let q_batch = bs.alloc([total_batch, q_tokens, heads, head_dim], q.dtype())?;
                let k_batch = bs.alloc([total_batch, k_box_tokens, heads, head_dim], q.dtype())?;
                let v_batch = bs.alloc([total_batch, k_box_tokens, heads, head_dim], q.dtype())?;

                for (t_idx, &(yi, xi)) in tile_coords.iter().enumerate() {
                    let yg = &y_groups[yi];
                    let xg = &x_groups[xi];
                    bs.scope(|ts| {
                        let q_tile = q_5d
                            .narrow(1, yg.q_start, yg.q_len)?
                            .narrow(2, xg.q_start, xg.q_len)?;
                        let k_tile = k_6d
                            .narrow(2, yg.k_start, yg.k_len)?
                            .narrow(3, xg.k_start, xg.k_len)?;
                        let v_tile = v_6d
                            .narrow(2, yg.k_start, yg.k_len)?
                            .narrow(3, xg.k_start, xg.k_len)?;
                        let q_flat = nn::contiguous(ts, &q_tile)?
                            .view([batch, q_tokens, heads, head_dim])?;
                        let k_flat = nn::contiguous(ts, &k_tile)?
                            .view([batch, k_box_tokens, heads, head_dim])?;
                        let v_flat = nn::contiguous(ts, &v_tile)?
                            .view([batch, k_box_tokens, heads, head_dim])?;
                        let mut q_dst = q_batch.narrow(0, t_idx * batch, batch)?;
                        let mut k_dst = k_batch.narrow(0, t_idx * batch, batch)?;
                        let mut v_dst = v_batch.narrow(0, t_idx * batch, batch)?;
                        nn::copy_into(ts, &q_flat, &mut q_dst)?;
                        nn::copy_into(ts, &k_flat, &mut k_dst)?;
                        nn::copy_into(ts, &v_flat, &mut v_dst)
                    })?;
                }

                let y_batch = attn.forward(
                    bs,
                    &q_batch,
                    &k_batch,
                    &v_batch,
                    AttnSpec::new().with_ulysses(UlyssesMode::Disabled),
                )?;

                for (t_idx, &(yi, xi)) in tile_coords.iter().enumerate() {
                    let yg = &y_groups[yi];
                    let xg = &x_groups[xi];
                    let col_off = xg.q_start * hd_all;
                    let col_len = xg.q_len * hd_all;
                    for b in 0..batch {
                        let y_src = y_batch
                            .narrow(0, t_idx * batch + b, 1)?
                            .view([yg.q_len, col_len])?;
                        let mut y_dst = out_3d
                            .narrow(0, b, 1)?
                            .view([height, width * hd_all])?
                            .narrow(0, yg.q_start, yg.q_len)?
                            .narrow(1, col_off, col_len)?;
                        nn::copy_into(bs, &y_src, &mut y_dst)?;
                    }
                }
                Ok(())
            })?;
        }
        Ok(())
    })
    .map(|t| t.with_layout(Layout::Bshd))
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

/// Coalesce a 1D query axis `[0..len)` into bounded spatial macro-tiles for CUDA `local_attention`
/// so full video frames launch `O((H/tile) * (W/tile))` saturated FlashAttention calls (~24-96 per
/// layer) instead of `H * W` (~6,144) single-pixel launches that stall CPU+GPU for minutes!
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

/// Exact half-open truncated 2D grouped-query local attention (`FlashVSR`).
///
/// - `q`: `[B, height * width, hq, head_dim]`
/// - `k`, `v`: `[B, planes * height * width, hk, head_dim]` where `planes == windows.len()` and
///   `hq` is a positive multiple of `hk`
/// - `windows`: per-plane `[wh, ww]`, each dimension positive and even (`>= 2`) so the half-open
///   query-centered window `[q - w/2, q + w/2)` matches upstream `relayvsr` verbatim and is always
///   non-empty
///
/// Returns `[B, height * width, hq, head_dim]`.
pub fn local_attention(
    ctx: &StepCtx,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    height: usize,
    width: usize,
    windows: &[SpatialWindow],
) -> Result<Tensor> {
    q.validate_live()?;
    k.validate_live()?;
    v.validate_live()?;

    if height == 0 || width == 0 {
        return Err(Error::Config(format!(
            "local_attention requires positive spatial grid, got ({height}, {width})"
        )));
    }
    if windows.is_empty() {
        return Err(Error::Config(
            "local_attention requires at least one plane window".into(),
        ));
    }
    for (p, &[wh, ww]) in windows.iter().enumerate() {
        if wh < 2 || ww < 2 || !wh.is_multiple_of(2) || !ww.is_multiple_of(2) {
            return Err(Error::Config(format!(
                "local_attention plane {p} window [{wh}, {ww}] must have even dimensions >= 2"
            )));
        }
    }
    if q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4 {
        return Err(Error::Config(format!(
            "local_attention expects 4D [B, S, H, D] tensors, got q={:?}, k={:?}, v={:?}",
            q.shape(),
            k.shape(),
            v.shape()
        )));
    }
    let hw = height
        .checked_mul(width)
        .ok_or_else(|| Error::Config("local_attention height * width overflow".into()))?;
    let planes = windows.len();
    let expected_sk = planes
        .checked_mul(hw)
        .ok_or_else(|| Error::Config("local_attention planes * height * width overflow".into()))?;
    let (batch, s_q, hq, head_dim) = (q.dim(0)?, q.dim(1)?, q.dim(2)?, q.dim(3)?);
    let (bk, s_k, hk, dk) = (k.dim(0)?, k.dim(1)?, k.dim(2)?, k.dim(3)?);
    if batch == 0 || hq == 0 || hk == 0 || head_dim == 0 {
        return Err(Error::Config(format!(
            "local_attention requires positive batch/heads/head_dim, got q={:?}, k={:?}",
            q.shape(),
            k.shape()
        )));
    }
    if s_q != hw {
        return Err(Error::Config(format!(
            "local_attention q seq len {s_q} != height * width ({height} * {width} = {hw})"
        )));
    }
    if k.shape() != v.shape() || bk != batch || s_k != expected_sk || dk != head_dim {
        return Err(Error::Config(format!(
            "local_attention k/v shape mismatch: q={:?}, k={:?}, v={:?} (expected seq {expected_sk}, head_dim {head_dim})",
            q.shape(),
            k.shape(),
            v.shape()
        )));
    }
    if q.dtype() != k.dtype() || q.dtype() != v.dtype() {
        return Err(Error::Config(format!(
            "local_attention dtype mismatch: q={}, k={}, v={}",
            q.dtype(),
            k.dtype(),
            v.dtype()
        )));
    }

    if !hq.is_multiple_of(hk) {
        return Err(Error::Config(format!(
            "local_attention heads {hq} must be divisible by kv_heads {hk}"
        )));
    }

    let attn = Attention::gqa(hq, hk, head_dim)?;
    let runs = coalesce_plane_runs(windows);

    // Fast path: every query sees the full spatial extent of every plane (native GQA SDPA).
    if runs.iter().all(|r| r.wh / 2 >= height && r.ww / 2 >= width) {
        return attn.forward(
            ctx,
            q,
            k,
            v,
            AttnSpec::new().with_ulysses(UlyssesMode::Disabled),
        );
    }

    // Fused local GQA attention fast path (`comfy-kitchen` `ops/na3d.cu`): exact half-open
    // per-plane windowing (`clamp = false`) with native GQA in a single CUDA launch.
    if let Some(out) = nn::window_attention_na3d_cuda_if_supported(
        ctx,
        q,
        k,
        v,
        height,
        width,
        1,
        planes,
        windows,
        planes,
        false,
        None,
    )? {
        return Ok(out);
    }

    let run_wh: Vec<usize> = runs.iter().map(|r| r.wh).collect();
    let run_ww: Vec<usize> = runs.iter().map(|r| r.ww).collect();
    let mut y_groups = truncated_axis_groups(height, &run_wh);
    let mut x_groups = truncated_axis_groups(width, &run_ww);
    if ctx.engine().is_dry_run() && y_groups.len().saturating_mul(x_groups.len()) > 4 {
        return attn.forward(
            ctx,
            q,
            k,
            v,
            AttnSpec::new().with_ulysses(UlyssesMode::Disabled),
        );
    }
    if ctx.engine().is_cuda() && y_groups.len().saturating_mul(x_groups.len()) > CUDA_EXACT_TILE_LIMIT {
        y_groups = coalesce_truncated_axis_groups(height, &run_wh);
        x_groups = coalesce_truncated_axis_groups(width, &run_ww);
    }

    ctx.scoped_out([batch, hw, hq, head_dim], q.dtype(), |s, out| {
        let q_c = nn::contiguous(s, q)?;
        // Keep compact native GQA K/V (`hk` heads, e.g. 2 instead of 8 — 4x less gather traffic
        // and native cuDNN 9 GQA SDPA inside `Attention::gqa`).
        let k_c = nn::contiguous(s, k)?;
        let v_c = nn::contiguous(s, v)?;
        let q_5d = q_c.view([batch, height, width, hq, head_dim])?;
        let k_6d = k_c.view([batch, planes, height, width, hk, head_dim])?;
        let v_6d = v_c.view([batch, planes, height, width, hk, head_dim])?;
        let out_3d = out.view([batch, height, width * hq * head_dim])?;
        let hd_all = hq * head_dim;

        // Pre-narrow per-run plane slices (zero-copy).
        let run_kv: Vec<(Tensor, Tensor)> = runs
            .iter()
            .map(|r| {
                Ok((
                    k_6d.narrow(1, r.plane_start, r.plane_count)?,
                    v_6d.narrow(1, r.plane_start, r.plane_count)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;

        // Bucket all `(yg, xg)` tiles by `(q_tokens, total_k_tokens)` so uniform tiles execute in
        // a single batched `Attention::gqa` call (`batch = T * B`) instead of 135+ tiny launches.
        let mut buckets: BTreeMap<(usize, usize), Vec<(usize, usize)>> = BTreeMap::new();
        for (yi, yg) in y_groups.iter().enumerate() {
            for (xi, xg) in x_groups.iter().enumerate() {
                let q_tokens = yg
                    .q_len
                    .checked_mul(xg.q_len)
                    .ok_or_else(|| Error::Config("local_attention q tile overflow".into()))?;
                let mut total_k = 0usize;
                for (run_idx, r) in runs.iter().enumerate() {
                    let (_, y_len) = yg.run_ranges[run_idx];
                    let (_, x_len) = xg.run_ranges[run_idx];
                    let run_tokens = r
                        .plane_count
                        .checked_mul(y_len)
                        .and_then(|n| n.checked_mul(x_len))
                        .ok_or_else(|| Error::Config("local_attention key tile overflow".into()))?;
                    total_k = total_k
                        .checked_add(run_tokens)
                        .ok_or_else(|| Error::Config("local_attention key tile sum overflow".into()))?;
                }
                buckets
                    .entry((q_tokens, total_k))
                    .or_default()
                    .push((yi, xi));
            }
        }

        for ((q_tokens, total_k), tile_coords) in buckets {
            let num_tiles = tile_coords.len();
            let total_batch = num_tiles
                .checked_mul(batch)
                .ok_or_else(|| Error::Config("local_attention batched tile count overflow".into()))?;
            s.scope(|bs| {
                let q_batch = bs.alloc([total_batch, q_tokens, hq, head_dim], q.dtype())?;
                let k_batch = bs.alloc([total_batch, total_k, hk, head_dim], q.dtype())?;
                let v_batch = bs.alloc([total_batch, total_k, hk, head_dim], q.dtype())?;

                for (t_idx, &(yi, xi)) in tile_coords.iter().enumerate() {
                    let yg = &y_groups[yi];
                    let xg = &x_groups[xi];
                    bs.scope(|ts| {
                        let q_tile = q_5d
                            .narrow(1, yg.q_start, yg.q_len)?
                            .narrow(2, xg.q_start, xg.q_len)?;
                        let q_flat = nn::contiguous(ts, &q_tile)?
                            .view([batch, q_tokens, hq, head_dim])?;
                        let mut q_dst = q_batch.narrow(0, t_idx * batch, batch)?;
                        nn::copy_into(ts, &q_flat, &mut q_dst)?;

                        let mut k_offset = 0usize;
                        for (run_idx, r) in runs.iter().enumerate() {
                            let (y_start, y_len) = yg.run_ranges[run_idx];
                            let (x_start, x_len) = xg.run_ranges[run_idx];
                            let run_tokens = r.plane_count * y_len * x_len;
                            let (ref kr, ref vr) = run_kv[run_idx];
                            let kb = nn::contiguous(
                                ts,
                                &kr.narrow(2, y_start, y_len)?.narrow(3, x_start, x_len)?,
                            )?
                            .view([batch, run_tokens, hk, head_dim])?;
                            let vb = nn::contiguous(
                                ts,
                                &vr.narrow(2, y_start, y_len)?.narrow(3, x_start, x_len)?,
                            )?
                            .view([batch, run_tokens, hk, head_dim])?;

                            if runs.len() == 1 {
                                let mut k_dst = k_batch.narrow(0, t_idx * batch, batch)?;
                                let mut v_dst = v_batch.narrow(0, t_idx * batch, batch)?;
                                nn::copy_into(ts, &kb, &mut k_dst)?;
                                nn::copy_into(ts, &vb, &mut v_dst)?;
                            } else {
                                for b in 0..batch {
                                    let kb_b = kb.narrow(0, b, 1)?;
                                    let vb_b = vb.narrow(0, b, 1)?;
                                    let mut k_dst = k_batch
                                        .narrow(0, t_idx * batch + b, 1)?
                                        .narrow(1, k_offset, run_tokens)?;
                                    let mut v_dst = v_batch
                                        .narrow(0, t_idx * batch + b, 1)?
                                        .narrow(1, k_offset, run_tokens)?;
                                    nn::copy_into(ts, &kb_b, &mut k_dst)?;
                                    nn::copy_into(ts, &vb_b, &mut v_dst)?;
                                }
                            }
                            k_offset += run_tokens;
                        }
                        Ok(())
                    })?;
                }

                let y_batch = attn.forward(
                    bs,
                    &q_batch,
                    &k_batch,
                    &v_batch,
                    AttnSpec::new().with_ulysses(UlyssesMode::Disabled),
                )?;

                for (t_idx, &(yi, xi)) in tile_coords.iter().enumerate() {
                    let yg = &y_groups[yi];
                    let xg = &x_groups[xi];
                    let col_off = xg.q_start * hd_all;
                    let col_len = xg.q_len * hd_all;
                    for b in 0..batch {
                        let y_src = y_batch
                            .narrow(0, t_idx * batch + b, 1)?
                            .view([yg.q_len, col_len])?;
                        let mut y_dst = out_3d
                            .narrow(0, b, 1)?
                            .view([height, width * hd_all])?
                            .narrow(0, yg.q_start, yg.q_len)?
                            .narrow(1, col_off, col_len)?;
                        nn::copy_into(bs, &y_src, &mut y_dst)?;
                    }
                }
                Ok(())
            })?;
        }
        Ok(())
    })
    .map(|t| t.with_layout(Layout::Bshd))
}
