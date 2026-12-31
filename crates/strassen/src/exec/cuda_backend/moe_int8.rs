//! A mixture of experts whose weights are in 8 bits, or in 4 and unpacked to 8 first. The router and the sorting of its picks are ggml's; one
//! product then multiplies the rows of all experts, so nothing here waits for the host.
//!
//! The rows go through in parts, as each token's picks take several times its room.

use super::*;
use crate::cuda_ffi::{MoeGemmInt8, StreamHandle};

/// Rows an expert gets in a part on average: enough to fill its tiles.
const ROWS_AN_EXPERT: usize = 896;
/// For ggml's plan of tiles, which the product doesn't read.
const TILE: usize = 128;
/// `moe_gemm_int8_mma`'s own.
const WORKSPACE_AN_EXPERT: usize = 64;

pub(crate) struct Shape {
    pub tokens: usize,
    pub experts: usize,
    pub top_k: usize,
    pub dim: usize,
    pub hidden: usize,
}

/// Where everything lies in the workspace, in bytes from its start.
#[derive(Default)]
pub(crate) struct Rooms {
    pub(crate) tokens: usize,
    pub(crate) router: u64,
    pub(crate) gate_up: u64,
    pub(crate) down: u64,
    pub(crate) router_bias: u64,
    pub(crate) pick_bias: u64,
    pub(crate) x: u64,
    pub(crate) logits: u64,
    pub(crate) pick_weights: u64,
    pub(crate) picks: u64,
    pub(crate) row_token: u64,
    pub(crate) row_place: u64,
    pub(crate) tiles: u64,
    pub(crate) x_int8: u64,
    pub(crate) x_scales: u64,
    pub(crate) sorted: u64,
    pub(crate) mid: u64,
    pub(crate) mid_int8: u64,
    pub(crate) mid_scales: u64,
    pub(crate) out: u64,
    pub(crate) sum: u64,
    pub(crate) groups: u64,
    pub(crate) bytes: u64,
}

impl Rooms {
    pub(crate) fn of(s: &Shape, down_is_packed: bool) -> Option<Self> {
        let tokens = s.tokens.min((s.experts * ROWS_AN_EXPERT).div_ceil(s.top_k));
        let rows = tokens.checked_mul(s.top_k)?;
        let mut r = Self { tokens, ..Self::default() };
        let mut next = |parts: &[usize]| {
            let at = r.bytes;
            let bytes = parts.iter().try_fold(1_u64, |all, &n| all.checked_mul(n as u64))?;
            r.bytes = at.checked_add(bytes)?.checked_next_multiple_of(256)?;
            Some(at)
        };
        let router = next(&[s.experts, s.dim, 4])?;
        let gate_up = next(&[s.experts, 2, s.hidden, s.dim])?;
        let down = next(&[usize::from(down_is_packed), s.experts, s.hidden, s.dim])?;
        let router_bias = next(&[s.experts, 4])?;
        let pick_bias = next(&[s.experts, 4])?;
        let x = next(&[tokens, s.dim, 4])?;
        let logits = next(&[tokens, s.experts, 4])?;
        let pick_weights = next(&[rows, 4])?;
        let picks = next(&[tokens, s.experts, 4])?;
        let row_token = next(&[rows, 4])?;
        let row_place = next(&[rows + TILE, 4])?;
        let tiles = next(&[rows.div_ceil(TILE) + s.experts, GGML_MMID_TILE_SPEC_BYTES])?;
        let x_int8 = next(&[tokens, s.dim])?;
        let x_scales = next(&[tokens, 4])?;
        let sorted = next(&[rows, s.dim])?;
        let mid = next(&[rows, s.hidden, 2])?;
        let mid_int8 = next(&[rows, s.hidden])?;
        let mid_scales = next(&[rows, 4])?;
        let out = next(&[rows, s.dim, 4])?;
        let sum = next(&[tokens, s.dim, 4])?;
        let groups = next(&[s.experts, WORKSPACE_AN_EXPERT])?;
        Some(Self {
            router, gate_up, down, router_bias, pick_bias, x, logits, pick_weights, picks, row_token, row_place, tiles, x_int8, x_scales, sorted, mid, mid_int8, mid_scales, out, sum,
            groups, ..r
        })
    }
}

pub(crate) fn workspace_bytes(shape: &Shape, experts: &MoeExpertWeights) -> Option<u64> {
    Rooms::of(shape, experts.down_proj.encoding == WeightEncoding::W4a8).map(|r| r.bytes)
}

pub(crate) struct Inputs<'a> {
    pub x: CuDevicePtr,
    pub out: CuDevicePtr,
    pub workspace: (CuDevicePtr, u64),
    pub router: &'a Router,
    pub router_weight: &'a WeightRef,
    pub router_bias: Option<&'a WeightRef>,
    pub pick_bias: Option<&'a WeightRef>,
    pub experts: &'a MoeExpertWeights,
    pub weight_slot: Option<SlotRef>,
}

/// The weights as the launches read them: INT8 values, and F32 for the rest.
pub(crate) struct Weights {
    /// `[experts, 2 * hidden, dim]`, gate and up in turns.
    pub(crate) gate_up: CuDevicePtr,
    pub(crate) gate_scales: CuDevicePtr,
    pub(crate) up_scales: CuDevicePtr,
    /// `[experts, dim, hidden]`
    pub(crate) down: CuDevicePtr,
    pub(crate) down_scales: CuDevicePtr,
    pub(crate) router: CuDevicePtr,
    pub(crate) router_bias: Option<CuDevicePtr>,
    pub(crate) pick_bias: Option<CuDevicePtr>,
}

/// `x` and `out` are BF16.
pub(crate) fn launch(
    cuda: &CudaEngineInner,
    state: &CudaExecState,
    name: &str,
    s: &Shape,
    inputs: &Inputs<'_>,
    sms: i32,
    stream: StreamHandle,
) -> Result<(), ExecError> {
    let backend = |detail: &str| ExecError::Backend { context: name.to_owned(), detail: detail.to_owned() };
    let failed = |e| map_strassen_err(name, 0, e);
    let w = inputs.experts;
    let gate = w.gate_proj.as_ref().ok_or_else(|| backend("the activation needs a gate"))?;
    let rooms = Rooms::of(s, w.down_proj.encoding == WeightEncoding::W4a8).ok_or_else(|| backend("the workspace overflows"))?;
    let (base, given) = inputs.workspace;
    if given < rooms.bytes {
        return Err(backend(&format!("a workspace of {given} B, {} B needed", rooms.bytes)));
    }
    let ops = cuda.ops();

    // The values and the scales of a weight: unpacked to `to`, `step` rows apart, or where they lie already.
    let values = |weight: &WeightRef, rows: usize, cols: usize, to: CuDevicePtr, step: usize| -> Result<(CuDevicePtr, CuDevicePtr), ExecError> {
        let from = stored_weight_ptr(state, weight, inputs.weight_slot)?;
        let layout = weight.encoding.quant_layout(&[s.experts, rows, cols]).ok_or_else(|| backend("experts neither in 8 bits nor in 4"))?;
        let part = |role| layout.offset(role).map(|at| from + at).ok_or_else(|| backend("a part of the weight is missing"));
        let (codes, scales, rows) = (part("weight")?, part("scale")?, s.experts * rows);
        match weight.encoding {
            WeightEncoding::W4a8 => {
                let (n, k, step) = (int(rows).map_err(failed)?, int(cols).map_err(failed)?, int(step).map_err(failed)?);
                ops.w4a8_unpack(codes, part("group_scale")?, part("codebook")?, to, n, k, step, sms, stream).map_err(failed)?;
            }
            _ if step == 1 => return Ok((codes, scales)),
            _ => cuda.driver_arc().memcpy_2d_dtod_on_stream(to, step * cols, 0, codes, cols, 0, cols, rows, stream).map_err(failed)?,
        }
        Ok((to, scales))
    };
    let wide = |weight: &WeightRef, numbers: usize, room: u64| -> Result<CuDevicePtr, ExecError> {
        let (from, dtype) = (resolve_cuda_weight_ptr(state, weight, inputs.weight_slot)?, weight_dtype(weight)?);
        if dtype == DType::F32 {
            return Ok(from);
        }
        ops.cast_dtype(from, base + room, numbers as i64, dtype_to_cast_code(dtype)?, 0, stream).map_err(failed)?;
        Ok(base + room)
    };
    let gate_up = base + rooms.gate_up;
    let (_, gate_scales) = values(gate, s.hidden, s.dim, gate_up, 2)?;
    let (_, up_scales) = values(&w.up_proj, s.hidden, s.dim, gate_up + s.dim as u64, 2)?;
    let (down, down_scales) = values(&w.down_proj, s.dim, s.hidden, base + rooms.down, 1)?;
    let weights = Weights {
        gate_up,
        gate_scales,
        up_scales,
        down,
        down_scales,
        router: wide(inputs.router_weight, s.experts * s.dim, rooms.router)?,
        router_bias: inputs.router_bias.map(|bias| wide(bias, s.experts, rooms.router_bias)).transpose()?,
        pick_bias: inputs.pick_bias.map(|bias| wide(bias, s.experts, rooms.pick_bias)).transpose()?,
    };
    multiply(cuda, s, &rooms, base, &weights, inputs.router, (inputs.x, inputs.out), sms, stream).map_err(failed)
}

fn int(n: usize) -> Result<i32, Error> {
    i32::try_from(n).map_err(|_| Error::Config(format!("{n} is too many for a 32-bit count")))
}

/// Routes the rows and multiplies them, part after part.
#[allow(clippy::too_many_arguments)]
pub(crate) fn multiply(
    cuda: &CudaEngineInner,
    s: &Shape,
    rooms: &Rooms,
    base: CuDevicePtr,
    w: &Weights,
    router: &Router,
    (x, out): (CuDevicePtr, CuDevicePtr),
    sms: i32,
    stream: StreamHandle,
) -> Result<(), Error> {
    let at = |room: u64| base + room;
    let ops = cuda.ops();
    let (experts, top_k, dim, hidden) = (int(s.experts)?, int(s.top_k)?, int(s.dim)?, int(s.hidden)?);
    // Codes of `cast_dtype`.
    let (f32, bf16) = (0, 1);
    for first in (0..s.tokens).step_by(rooms.tokens) {
        let count = rooms.tokens.min(s.tokens - first);
        let (tokens, rows, offset) = (int(count)?, int(count * s.top_k)?, (first * s.dim * 2) as u64);
        let x = x + offset;

        ops.cast_dtype(x, at(rooms.x), (count * s.dim) as i64, bf16, f32, stream)?;
        cuda.cublas().linear_f32(at(rooms.x), w.router, at(rooms.logits), count, s.experts, s.dim, cuda.cublas_workspace(), stream)?;
        if let Some(bias) = w.router_bias {
            add_bias_f32_any(cuda, at(rooms.logits), bias, count, s.experts, stream)?;
        }
        let picks = GgmlTopkMoeLaunch {
            logits: at(rooms.logits),
            bias: w.pick_bias,
            weights_out: at(rooms.pick_weights),
            ids_out: at(rooms.picks),
            n_rows: tokens,
            n_experts: experts,
            n_expert_used: top_k,
            use_sigmoid: router.score == RouterScore::Sigmoid,
            use_sqrt_softplus: false,
            with_norm: router.renorm,
            delayed_softmax: false,
            n_groups: 0,
            n_group_used: 0,
            clamp_val: 0.0,
            norm_bias: 0.0,
            scale_val: router.scale.to_f32(),
        };
        ops.ggml_topk_moe(&picks, stream)?;
        let (ids, row_token, row_place) = (at(rooms.picks), at(rooms.row_token), at(rooms.row_place));
        ops.ggml_mmid_plan(ids, row_token, row_place, at(rooms.tiles), experts, tokens, top_k, 1, TILE as i32, experts, 1, false, None, 0, 0, 0, stream)?;

        ops.int8_rotate_quantize(x, at(rooms.x_int8), at(rooms.x_scales), tokens, dim, None, stream)?;
        // Whole rows, so their numbers go two at a time.
        ops.gather_rows_bf16(at(rooms.x_int8), row_token, at(rooms.sorted), i64::from(rows), dim / 2, stream)?;
        let gate_up = MoeGemmInt8 {
            x: at(rooms.sorted),
            x_scales: at(rooms.x_scales),
            row_token: Some(row_token),
            weight: w.gate_up,
            scales: w.gate_scales,
            up_scales: Some(w.up_scales),
            ids,
            row_place,
            out: at(rooms.mid),
            rows,
            experts,
            top_k,
            ids_stride: experts,
            n: hidden,
            k: dim,
            workspace: at(rooms.groups),
            workspace_bytes: s.experts * WORKSPACE_AN_EXPERT,
        };
        ops.moe_gemm_int8(&gate_up, sms, stream)?;
        ops.int8_rotate_quantize(at(rooms.mid), at(rooms.mid_int8), at(rooms.mid_scales), rows, hidden, None, stream)?;
        let down = MoeGemmInt8 {
            x: at(rooms.mid_int8),
            x_scales: at(rooms.mid_scales),
            row_token: None,
            weight: w.down,
            scales: w.down_scales,
            up_scales: None,
            out: at(rooms.out),
            n: dim,
            k: hidden,
            ..gate_up
        };
        ops.moe_gemm_int8(&down, sms, stream)?;
        ops.moe_weighted_sum_f32(at(rooms.out), at(rooms.pick_weights), at(rooms.sum), tokens, top_k, dim, false, stream)?;
        ops.cast_dtype(at(rooms.sum), out + offset, (count * s.dim) as i64, f32, bf16, stream)?;
    }
    Ok(())
}
