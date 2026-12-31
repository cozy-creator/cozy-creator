//! A mixture of experts whose weights are in 8 bits, or in 4 and unpacked to 8 first. The router is ggml's. Its picks are sorted by expert, and
//! two products then multiply the rows of all experts, so nothing here waits for the host.
//!
//! The rows go through in parts, as each token's picks take several times its room.

use super::*;
use crate::cuda_ffi::{MoeDownInt8, MoeGateUpInt8, MoeRows, StreamHandle};

/// Rows an expert gets in a part on average: enough to fill its tiles.
const ROWS_AN_EXPERT: usize = 896;
/// The products' own.
const WORKSPACE_AN_EXPERT: usize = 16;
/// Columns of the middle that share a scale in each row.
const GROUP: usize = 256;

pub(super) struct Shape {
    pub tokens: usize,
    pub experts: usize,
    pub top_k: usize,
    pub dim: usize,
    pub hidden: usize,
}

/// Where everything lies in the workspace, in bytes from its start. What never lives at the same time shares its room.
#[derive(Default)]
struct Rooms {
    tokens: usize,
    router: u64,
    gate_up: u64,
    down: u64,
    router_bias: u64,
    pick_bias: u64,
    /// `x` in F32 for the router, later the sums.
    x: u64,
    logits: u64,
    pick_weights: u64,
    picks: u64,
    row_token: u64,
    row_pick: u64,
    row_expert: u64,
    sort: u64,
    sort_bytes: u64,
    x_int8: u64,
    x_scales: u64,
    rows_int8: u64,
    middle: u64,
    middle_scales: u64,
    /// Each pick's result.
    out: u64,
    groups: u64,
    bytes: u64,
}

impl Rooms {
    /// The most tokens that go through at once.
    fn tokens(s: &Shape) -> usize {
        s.tokens.min((s.experts * ROWS_AN_EXPERT).div_ceil(s.top_k))
    }

    /// `sort_bytes`: what sorting so many tokens' picks needs.
    fn of(s: &Shape, down_is_packed: bool, sort_bytes: usize) -> Option<Self> {
        let tokens = Self::tokens(s);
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
        let row_pick = next(&[rows, 4])?;
        let row_expert = next(&[rows, 2])?;
        let x_int8 = next(&[tokens, s.dim])?;
        let x_scales = next(&[tokens, 4])?;
        // Sorting is done before the first product writes.
        let middle = next(&[(rows * s.hidden).max(sort_bytes)])?;
        let rows_int8 = next(&[rows, s.dim])?;
        let middle_scales = next(&[rows, s.hidden / GROUP, 4])?;
        let out = next(&[rows, s.dim, 4])?;
        let groups = next(&[s.experts, WORKSPACE_AN_EXPERT])?;
        Some(Self {
            router, gate_up, down, router_bias, pick_bias, x, logits, pick_weights, picks, row_token, row_pick, row_expert, sort: middle,
            sort_bytes: sort_bytes as u64, x_int8, x_scales, rows_int8, middle, middle_scales, out, groups,
            ..r
        })
    }
}

fn rooms(cuda: &CudaEngineInner, s: &Shape, experts: &MoeExpertWeights) -> Result<Rooms, Error> {
    let sort_bytes = cuda.ops().moe_sort_picks_workspace_bytes(int(Rooms::tokens(s) * s.top_k)?, int(s.experts)?)?;
    Rooms::of(s, experts.down_proj.encoding == WeightEncoding::W4a8, sort_bytes).ok_or_else(|| Error::Config("the moe's workspace overflows".into()))
}

pub(super) fn workspace_bytes(cuda: &CudaEngineInner, shape: &Shape, experts: &MoeExpertWeights) -> Result<u64, Error> {
    Ok(rooms(cuda, shape, experts)?.bytes)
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

/// The weights as the launches read them: INT8 values, and F32 for the rest.
struct Weights {
    /// `[experts, 2 * hidden, dim]`, gate and up in turns.
    gate_up: CuDevicePtr,
    gate_scales: CuDevicePtr,
    up_scales: CuDevicePtr,
    /// `[experts, dim, hidden]`
    down: CuDevicePtr,
    down_scales: CuDevicePtr,
    router: CuDevicePtr,
    router_bias: Option<CuDevicePtr>,
    pick_bias: Option<CuDevicePtr>,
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
    let w = inputs.experts;
    let gate = w.gate_proj.as_ref().ok_or_else(|| backend("the activation needs a gate"))?;
    let rooms = rooms(cuda, s, w).map_err(failed)?;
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

/// Check branch only: waits after each launch and adds up the time by name.
pub static LAPS: std::sync::Mutex<Vec<(&'static str, f64)>> = std::sync::Mutex::new(Vec::new());
fn lap(cuda: &CudaEngineInner, stream: StreamHandle, since: &mut std::time::Instant, name: &'static str) {
    if std::env::var_os("MOE_STAGES").is_none() {
        return;
    }
    cuda.driver_arc().synchronize_stream(stream).unwrap();
    let ms = since.elapsed().as_secs_f64() * 1e3;
    let mut laps = LAPS.lock().unwrap();
    match laps.iter_mut().find(|l| l.0 == name) {
        Some(l) => l.1 += ms,
        None => laps.push((name, ms)),
    }
    *since = std::time::Instant::now();
}

/// Routes the rows and multiplies them, part after part.
#[allow(clippy::too_many_arguments)]
fn multiply(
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
    let mut since = std::time::Instant::now();
    lap(cuda, stream, &mut since, "unpacking");
    for first in (0..s.tokens).step_by(rooms.tokens) {
        let count = rooms.tokens.min(s.tokens - first);
        let (tokens, rows, offset) = (int(count)?, int(count * s.top_k)?, (first * s.dim * 2) as u64);
        let x = x + offset;

        ops.cast_dtype(x, at(rooms.x), (count * s.dim) as i64, bf16, f32, stream)?;
        lap(cuda, stream, &mut since, "input to F32");
        cuda.cublas().linear_f32(at(rooms.x), w.router, at(rooms.logits), count, s.experts, s.dim, cuda.cublas_workspace(), stream)?;
        lap(cuda, stream, &mut since, "router product");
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
        lap(cuda, stream, &mut since, "picking");
        let sorted = MoeRows { expert: at(rooms.row_expert), pick: at(rooms.row_pick), token: at(rooms.row_token) };
        ops.moe_sort_picks(at(rooms.picks), experts, top_k, rows, experts, &sorted, (at(rooms.sort), rooms.sort_bytes as usize), stream)?;
        lap(cuda, stream, &mut since, "sorting");

        ops.int8_rotate_quantize(x, at(rooms.x_int8), at(rooms.x_scales), tokens, dim, None, stream)?;
        lap(cuda, stream, &mut since, "input to INT8");
        // Whole rows, so their numbers go two at a time.
        ops.gather_rows_bf16(at(rooms.x_int8), sorted.token, at(rooms.rows_int8), i64::from(rows), dim / 2, stream)?;
        lap(cuda, stream, &mut since, "gathering rows");
        let workspace = (at(rooms.groups), s.experts * WORKSPACE_AN_EXPERT);
        let (middle, middle_scales) = (at(rooms.middle), at(rooms.middle_scales));
        let gate_up = MoeGateUpInt8 {
            sorted,
            x: at(rooms.rows_int8),
            x_scales: at(rooms.x_scales),
            gate_up: w.gate_up,
            gate_scales: w.gate_scales,
            up_scales: w.up_scales,
            middle,
            middle_scales,
            rows,
            experts,
            dim,
            hidden,
            workspace,
        };
        ops.moe_gate_up_int8(&gate_up, sms, stream)?;
        lap(cuda, stream, &mut since, "gate and up, to the middle in INT8");
        let down = MoeDownInt8 { sorted, middle, middle_scales, down: w.down, scales: w.down_scales, out: at(rooms.out), rows, experts, dim, hidden, workspace };
        ops.moe_down_int8(&down, sms, stream)?;
        lap(cuda, stream, &mut since, "down");
        ops.moe_weighted_sum_f32(at(rooms.out), at(rooms.pick_weights), at(rooms.x), tokens, top_k, dim, false, stream)?;
        lap(cuda, stream, &mut since, "summing");
        ops.cast_dtype(at(rooms.x), out + offset, (count * s.dim) as i64, f32, bf16, stream)?;
        lap(cuda, stream, &mut since, "result to BF16");
    }
    Ok(())
}
