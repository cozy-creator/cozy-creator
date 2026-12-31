//! A mixture of experts whose weights are in 8 bits, or in 4 and unpacked to 8 first. The router and the sorting of its picks are ggml's; one
//! product then multiplies the rows of all experts, so nothing here waits for the host.
//!
//! The rows go through in parts, as each token's picks take several times its room.

use super::*;
use crate::cuda_ffi::{MoeGemmInt8, StreamHandle};
use crate::exec::graph::QuantLayout;

/// Rows an expert gets in a part on average: enough to fill its tiles.
const ROWS_AN_EXPERT: usize = 896;
/// For ggml's plan of tiles, which the product doesn't read.
const TILE: usize = 128;
/// `moe_gemm_int8_mma`'s own.
const WORKSPACE_AN_EXPERT: usize = 64;

pub(super) struct Shape {
    pub tokens: usize,
    pub experts: usize,
    pub top_k: usize,
    pub dim: usize,
    pub hidden: usize,
}

/// Where everything lies in the workspace, in bytes from its start.
#[derive(Default)]
struct Rooms {
    tokens: usize,
    router: u64,
    gate_up: u64,
    down: u64,
    x: u64,
    logits: u64,
    pick_weights: u64,
    picks: u64,
    row_token: u64,
    row_place: u64,
    tiles: u64,
    x_int8: u64,
    x_scales: u64,
    sorted: u64,
    mid: u64,
    mid_int8: u64,
    mid_scales: u64,
    out: u64,
    sum: u64,
    groups: u64,
    bytes: u64,
}

impl Rooms {
    fn of(s: &Shape, down_is_packed: bool) -> Option<Self> {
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
        // Also the room where a bias that isn't in 32 bits is widened.
        let sum = next(&[(tokens * s.dim).max(s.experts), 4])?;
        let groups = next(&[s.experts, WORKSPACE_AN_EXPERT])?;
        Some(Self {
            router, gate_up, down, x, logits, pick_weights, picks, row_token, row_place, tiles, x_int8, x_scales, sorted, mid, mid_int8, mid_scales, out, sum,
            groups, ..r
        })
    }
}

pub(super) fn workspace_bytes(shape: &Shape, experts: &MoeExpertWeights) -> Option<u64> {
    Rooms::of(shape, experts.down_proj.encoding == WeightEncoding::W4a8).map(|r| r.bytes)
}

pub(super) struct Inputs<'a> {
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

/// `x` and `out` are BF16.
pub(super) fn launch(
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
    let int = |n: usize| i32::try_from(n).map_err(|_| backend("too many rows for a 32-bit count"));
    let w = inputs.experts;
    let gate = w.gate_proj.as_ref().ok_or_else(|| backend("the activation needs a gate"))?;
    let rooms = Rooms::of(s, w.down_proj.encoding == WeightEncoding::W4a8).ok_or_else(|| backend("the workspace overflows"))?;
    let (base, given) = inputs.workspace;
    if given < rooms.bytes {
        return Err(backend(&format!("a workspace of {given} B, {} B needed", rooms.bytes)));
    }
    let at = |room: u64| base + room;
    let ops = cuda.ops();
    let (experts, top_k, dim, hidden) = (int(s.experts)?, int(s.top_k)?, int(s.dim)?, int(s.hidden)?);

    // The weights: the values of each row, and where its scales are.
    let stored = |weight: &WeightRef| stored_weight_ptr(state, weight, inputs.weight_slot);
    let layout = |weight: &WeightRef, rows: usize, cols: usize| -> Result<QuantLayout, ExecError> {
        weight.encoding.quant_layout(&[s.experts * rows, cols]).ok_or_else(|| backend("experts neither in 8 bits nor in 4"))
    };
    // To `to` with `step - 1` rows left free after each, or where it lies already.
    let values = |weight: &WeightRef, rows: usize, cols: usize, to: CuDevicePtr, step: usize| -> Result<(CuDevicePtr, CuDevicePtr), ExecError> {
        let (from, layout) = (stored(weight)?, layout(weight, rows, cols)?);
        let part = |role| layout.offset(role).map(|at| from + at).ok_or_else(|| backend("a part of the weight is missing"));
        let (codes, scales) = (part("weight")?, part("scale")?);
        let all = s.experts * rows;
        match weight.encoding {
            WeightEncoding::W4a8 => {
                ops.w4a8_unpack(codes, part("group_scale")?, part("codebook")?, to, int(all)?, int(cols)?, int(step)?, sms, stream).map_err(failed)?;
            }
            _ if step == 1 => return Ok((codes, scales)),
            _ => cuda.driver_arc().memcpy_2d_dtod_on_stream(to, step * cols, 0, codes, cols, 0, cols, all, stream).map_err(failed)?,
        }
        Ok((to, scales))
    };
    let gate_up = at(rooms.gate_up);
    let (_, gate_scales) = values(gate, s.hidden, s.dim, gate_up, 2)?;
    let (_, up_scales) = values(&w.up_proj, s.hidden, s.dim, gate_up + s.dim as u64, 2)?;
    let (down, down_scales) = values(&w.down_proj, s.dim, s.hidden, at(rooms.down), 1)?;

    let wide = |weight: &WeightRef, numbers: usize, room: u64| -> Result<CuDevicePtr, ExecError> {
        let (from, dtype) = (resolve_cuda_weight_ptr(state, weight, inputs.weight_slot)?, weight_dtype(weight)?);
        if dtype == DType::F32 {
            return Ok(from);
        }
        ops.cast_dtype(from, at(room), numbers as i64, dtype_to_cast_code(dtype)?, 0, stream).map_err(failed)?;
        Ok(at(room))
    };
    let router_weight = wide(inputs.router_weight, s.experts * s.dim, rooms.router)?;
    let bf16 = dtype_to_cast_code(DType::Bf16)?;

    for first in (0..s.tokens).step_by(rooms.tokens) {
        let count = rooms.tokens.min(s.tokens - first);
        let (tokens, rows, offset) = (int(count)?, count * s.top_k, (first * s.dim * 2) as u64);
        let x = inputs.x + offset;

        ops.cast_dtype(x, at(rooms.x), (count * s.dim) as i64, bf16, 0, stream).map_err(failed)?;
        cuda.cublas()
            .linear_f32(at(rooms.x), router_weight, at(rooms.logits), count, s.experts, s.dim, cuda.cublas_workspace(), stream)
            .map_err(failed)?;
        if let Some(bias) = inputs.router_bias {
            add_bias_f32_any(cuda, at(rooms.logits), wide(bias, s.experts, rooms.sum)?, count, s.experts, stream).map_err(failed)?;
        }
        let picks = GgmlTopkMoeLaunch {
            logits: at(rooms.logits),
            bias: inputs.pick_bias.map(|bias| wide(bias, s.experts, rooms.sum)).transpose()?,
            weights_out: at(rooms.pick_weights),
            ids_out: at(rooms.picks),
            n_rows: tokens,
            n_experts: experts,
            n_expert_used: top_k,
            use_sigmoid: inputs.router.score == RouterScore::Sigmoid,
            use_sqrt_softplus: false,
            with_norm: inputs.router.renorm,
            delayed_softmax: false,
            n_groups: 0,
            n_group_used: 0,
            clamp_val: 0.0,
            norm_bias: 0.0,
            scale_val: inputs.router.scale.to_f32(),
        };
        ops.ggml_topk_moe(&picks, stream).map_err(failed)?;
        ops.ggml_mmid_plan(
            at(rooms.picks), at(rooms.row_token), at(rooms.row_place), at(rooms.tiles), experts, tokens, top_k, 1, TILE as i32, experts, 1, false, None, 0, 0, 0, stream,
        )
        .map_err(failed)?;

        ops.int8_rotate_quantize(x, at(rooms.x_int8), at(rooms.x_scales), tokens, dim, None, stream).map_err(failed)?;
        // Whole rows, so their numbers go two at a time.
        ops.gather_rows_bf16(at(rooms.x_int8), at(rooms.row_token), at(rooms.sorted), rows as i64, dim / 2, stream).map_err(failed)?;
        let product = MoeGemmInt8 {
            x: at(rooms.sorted),
            x_scales: at(rooms.x_scales),
            row_token: Some(at(rooms.row_token)),
            weight: gate_up,
            scales: gate_scales,
            up_scales: Some(up_scales),
            ids: at(rooms.picks),
            row_place: at(rooms.row_place),
            out: at(rooms.mid),
            rows: int(rows)?,
            experts,
            top_k,
            ids_stride: experts,
            n: hidden,
            k: dim,
            workspace: at(rooms.groups),
            workspace_bytes: s.experts * WORKSPACE_AN_EXPERT,
        };
        ops.moe_gemm_int8(&product, sms, stream).map_err(failed)?;
        ops.int8_rotate_quantize(at(rooms.mid), at(rooms.mid_int8), at(rooms.mid_scales), int(rows)?, hidden, None, stream).map_err(failed)?;
        let product = MoeGemmInt8 {
            x: at(rooms.mid_int8),
            x_scales: at(rooms.mid_scales),
            row_token: None,
            weight: down,
            scales: down_scales,
            up_scales: None,
            out: at(rooms.out),
            n: dim,
            k: hidden,
            ..product
        };
        ops.moe_gemm_int8(&product, sms, stream).map_err(failed)?;
        ops.moe_weighted_sum_f32(at(rooms.out), at(rooms.pick_weights), at(rooms.sum), tokens, top_k, dim, false, stream).map_err(failed)?;
        ops.cast_dtype(at(rooms.sum), inputs.out + offset, (count * s.dim) as i64, 0, bf16, stream).map_err(failed)?;
    }
    Ok(())
}
