//! C-ABI parameter descriptors, kernel entrypoint function-pointer signatures, and dynamic
//! sidecar loader for Cozy's precompiled CUDA kernel bundles (`cozy-runtime/kernels/csrc/`).

#![allow(unsafe_code)]

use std::ffi::{c_int, c_void};

#[cfg(any(feature = "cuda", test))]
use std::path::Path;

#[cfg(feature = "cuda")]
use libloading::Library;

#[cfg(any(feature = "cuda", test))]
use crate::{Error, Result};

/// Current C-ABI version expected from precompiled `libstrassen_kernels_sm{arch}.so` sidecars.
pub const SIDECAR_ABI_VERSION: u32 = 1;

/// C-ABI version probe exported by `strassen_elementwise.cu` (`cozy_kernels_abi_version`).
pub type FnCozyKernelsAbiVersion = unsafe extern "C" fn() -> u32;

/// CUDA Driver result code (`0 == CUDA_SUCCESS`).
pub type CuResult = c_int;
/// Opaque CUDA stream handle (`CUstream`).
pub type CuStream = *mut c_void;
/// Opaque CUDA module handle (`CUmodule`).
pub type CuModule = *mut c_void;
/// Opaque CUDA function handle (`CUfunction`).
pub type CuFunction = *mut c_void;

/// C-ABI prologue descriptor matching `cozy_int8::Prologue` in `cozy-runtime/kernels/csrc/gemm/int8.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CozyInt8Prologue {
    pub scale: *const c_void,
    pub shift: *const c_void,
    pub scale_stride: i64,
    pub shift_stride: i64,
    pub rows_per_entry: c_int,
    /// `0 = none`, `1 = layer`, `2 = rms`.
    pub norm: c_int,
    pub eps: f32,
    /// `0 = none`, `1 = gelu`, `2 = gelu_tanh`, `3 = situ`, `4 = swiglu`.
    pub activation: c_int,
    pub up: *const c_void,
}

impl CozyInt8Prologue {
    pub const NORM_NONE: c_int = 0;
    pub const NORM_LAYER: c_int = 1;
    pub const NORM_RMS: c_int = 2;

    pub const ACT_NONE: c_int = 0;
    pub const ACT_GELU: c_int = 1;
    pub const ACT_GELU_TANH: c_int = 2;
    pub const ACT_SITU: c_int = 3;
    pub const ACT_SWIGLU: c_int = 4;
}

impl Default for CozyInt8Prologue {
    fn default() -> Self {
        Self {
            scale: std::ptr::null(),
            shift: std::ptr::null(),
            scale_stride: 0,
            shift_stride: 0,
            rows_per_entry: 1,
            norm: 0,
            eps: 0.0,
            activation: 0,
            up: std::ptr::null(),
        }
    }
}

/// C-ABI attention call descriptor matching `cozy::attn4::Call` in `cozy-runtime/kernels/csrc/attn4/attn4.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CozyAttn4Call {
    pub q: *const c_void,
    pub k: *const c_void,
    pub v: *const c_void,
    pub out: *mut c_void,
    pub q4: *mut c_void,
    pub k4: *mut c_void,
    pub v8: *mut c_void,
    pub q_scale: *mut f32,
    pub k_scale: *mut f32,
    pub v_scale: *mut f32,
    pub k_sum: *mut i64,
    pub batch: c_int,
    pub heads: c_int,
    pub heads_k: c_int,
    pub len_q: c_int,
    pub len_k: c_int,
    pub cta_k: c_int,
    pub bf16: bool,
    pub scale: f32,
    pub q_strides: [i64; 3],
    pub k_strides: [i64; 3],
    pub v_strides: [i64; 3],
    pub out_strides: [i64; 3],
}

/// C-ABI function signatures exported by the precompiled native kernel sidecar library
/// (compiled from `cozy-runtime/kernels/csrc/` without nanobind/Python/PyTorch).
pub type FnCozyInt8RotateQuantize = unsafe extern "C" fn(
    x: *const c_void,
    x_half: bool,
    q: *mut i8,
    scales: *mut f32,
    m: c_int,
    k: c_int,
    prologue: *const CozyInt8Prologue,
    stream: CuStream,
) -> CuResult;

pub type FnCozyFp8Quantize = unsafe extern "C" fn(
    x: *const c_void,
    x_half: bool,
    q: *mut c_void,
    scales: *mut f32,
    m: c_int,
    k: c_int,
    prologue: *const CozyInt8Prologue,
    stream: CuStream,
) -> CuResult;

pub type FnCozySvdqQuantize = unsafe extern "C" fn(
    x: *const c_void,
    x_half: bool,
    p: *const f32,
    g: *const f32,
    down: *const c_void,
    act: *mut c_void,
    ascales: *mut c_void,
    la: *mut c_void,
    m: c_int,
    k: c_int,
    r: c_int,
    stream: CuStream,
) -> CuResult;

pub type FnCozySvdqGemm = unsafe extern "C" fn(
    act: *const c_void,
    ascales: *const c_void,
    w: *const c_void,
    wscales: *const c_void,
    gx: *const f32,
    gw: *const f32,
    c: *const f32,
    la: *const c_void,
    up: *const c_void,
    bias: *const c_void,
    out: *mut c_void,
    out_half: bool,
    m: c_int,
    n: c_int,
    k: c_int,
    r: c_int,
    stream: CuStream,
) -> CuResult;

/// xs-238: Group-16 W4A8 ConvRot-256 `mma.sync` GEMM (`strassen_w4a8_gemm` / `cozy_w4a8_gemm`,
/// wrapping `cozy_int8::w4a8_gemm` from `gemm/w4a8.cu`).
pub type FnStrassenW4A8Gemm = unsafe extern "C" fn(
    q: *const i8,
    w: *const u8,
    s: *const u8,
    codebook: *const f32,
    scales: *const f32,
    w_scale: *const f32,
    bias: *const c_void,
    out: *mut c_void,
    out_half: bool,
    m: c_int,
    n: c_int,
    k: c_int,
    config: c_int,
    stream: CuStream,
) -> CuResult;

/// Category A parity (#4305): Unpack group-16 W4A8 ConvRot-256 weights to INT8 `[N, K]`
/// (`strassen_w4a8_unpack` / `cozy_w4a8_unpack`, wrapping `cozy_int8::w4a8_unpack`) so large-M
/// projections can run the family's native INT8 GEMM (`WGMMA`/`tcgen05`/`mma.sync`).
pub type FnStrassenW4A8Unpack = unsafe extern "C" fn(
    w: *const u8,
    s: *const u8,
    codebook: *const f32,
    out: *mut i8,
    n: c_int,
    k: c_int,
    sms: c_int,
    stream: CuStream,
) -> CuResult;

/// xs-238: Block-scaled plain NVFP4 GEMM (`strassen_nvfp4_gemm` / `cozy_nvfp4_gemm`, optional
/// sidecar entrypoint for plain `nvfp4` weights without SVDQ low-rank factors).
pub type FnStrassenNvfp4Gemm = unsafe extern "C" fn(
    x: *const c_void,
    x_half: bool,
    w: *const u8,
    w_scale: *const u8,
    w_scale_2: *const f32,
    bias: *const c_void,
    out: *mut c_void,
    out_half: bool,
    m: c_int,
    n: c_int,
    k: c_int,
    stream: CuStream,
) -> CuResult;

/// Native CUTLASS v4.9.0 `sm_100a`/`sm_103a` `tcgen05` NVFP4 availability probe
/// (`strassen_nvfp4_sm100_available`): returns 1 iff compiled for SM100a/SM103a and live GPU matches.
pub type FnStrassenNvfp4Sm100Available = unsafe extern "C" fn() -> c_int;

/// Native CUTLASS v4.9.0 `sm_100a`/`sm_103a` `tcgen05` NVFP4 workspace query
/// (`strassen_nvfp4_sm100_workspace_bytes`): returns 256B-aligned `varena` scratch bytes.
pub type FnStrassenNvfp4Sm100WorkspaceBytes =
    unsafe extern "C" fn(m: c_int, n: c_int, k: c_int, out_bytes: *mut usize) -> CuResult;

/// Pre-swizzled `128x4` `SfAtom` weight-scale buffer byte-size query
/// (`strassen_nvfp4_sm100_swizzled_scale_bytes`).
pub type FnStrassenNvfp4Sm100SwizzledScaleBytes =
    unsafe extern "C" fn(rows: c_int, k: c_int, out_bytes: *mut usize) -> CuResult;

/// One-time or async weight scale-factor `128x4` `SfAtom` swizzle helper
/// (`strassen_nvfp4_sm100_swizzle_scales`).
pub type FnStrassenNvfp4Sm100SwizzleScales = unsafe extern "C" fn(
    src_linear: *const u8,
    dst_swizzled: *mut u8,
    rows: c_int,
    k: c_int,
    stream: CuStream,
) -> CuResult;

/// Native CUTLASS v4.9.0 `sm_100a`/`sm_103a` `tcgen05.mma.cta_group::1.kind::mxf4nvf4` GEMM
/// (`strassen_nvfp4_sm100_gemm`) using caller-supplied `varena` workspace.
pub type FnStrassenNvfp4Sm100Gemm = unsafe extern "C" fn(
    x: *const c_void,
    x_half: bool,
    w: *const u8,
    w_scale: *const u8,
    w_scale_2: *const f32,
    bias: *const c_void,
    out: *mut c_void,
    out_half: bool,
    w_scale_preswizzled: bool,
    m: c_int,
    n: c_int,
    k: c_int,
    workspace: *mut c_void,
    workspace_bytes: usize,
    stream: CuStream,
) -> CuResult;

/// C-ABI delta descriptor matching `StrassenLoraBakeDelta` in
/// `crates/strassen/csrc/strassen_lora_bake.cu`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StrassenLoraBakeDelta {
    /// Low-rank LoRA `up` matrix `[rows, rank]` FP32 (null when `rank == 0`).
    pub up: *const f32,
    /// Low-rank LoRA `down` matrix `[rank, cols]` FP32 (null when `rank == 0`).
    pub down: *const f32,
    pub rank: i32,
    pub alpha: f32,

    /// Optional additive LoKr factor `w1` `[lokr_w1_rows, lokr_w1_cols]` FP32.
    pub lokr_w1: *const f32,
    /// Optional additive LoKr factor `w2` `[lokr_w2_rows, lokr_w2_cols]` FP32.
    pub lokr_w2: *const f32,
    /// Optional `[rows]` row index map for split LoKr targets (null = identity `0..rows`).
    pub lokr_row_idx: *const i32,
    pub lokr_w1_rows: i32,
    pub lokr_w1_cols: i32,
    pub lokr_w2_rows: i32,
    pub lokr_w2_cols: i32,
    pub lokr_scale: f32,

    /// Optional additive dense delta chunk `[rows, cols]` (`BF16` if `dense_delta_is_bf16 != 0`, else `FP32`).
    pub dense_delta: *const c_void,
    pub dense_delta_is_bf16: i32,
    pub dense_scale: f32,

    /// Optional DoRA per-row gain `[rows]` FP32 (multiplies base weight row before adding delta).
    pub row_gain: *const f32,

    /// `0 = NEAREST`, `1 = FEEDBACK` (32-col / 16-elem error feedback), `2 = STOCHASTIC`.
    pub rounding_mode: i32,
    /// `0 = REFIT`, `1 = KEEP`.
    pub grid_mode: i32,
    /// Deterministic counter-PRNG seed used when `rounding_mode == ROUND_STOCHASTIC`.
    pub seed: u32,
}

impl StrassenLoraBakeDelta {
    pub const ROUND_NEAREST: i32 = 0;
    pub const ROUND_FEEDBACK: i32 = 1;
    pub const ROUND_STOCHASTIC: i32 = 2;

    pub const GRID_REFIT: i32 = 0;
    pub const GRID_KEEP: i32 = 1;
}

impl Default for StrassenLoraBakeDelta {
    fn default() -> Self {
        Self {
            up: std::ptr::null(),
            down: std::ptr::null(),
            rank: 0,
            alpha: 1.0,
            lokr_w1: std::ptr::null(),
            lokr_w2: std::ptr::null(),
            lokr_row_idx: std::ptr::null(),
            lokr_w1_rows: 0,
            lokr_w1_cols: 0,
            lokr_w2_rows: 0,
            lokr_w2_cols: 0,
            lokr_scale: 1.0,
            dense_delta: std::ptr::null(),
            dense_delta_is_bf16: 0,
            dense_scale: 1.0,
            row_gain: std::ptr::null(),
            rounding_mode: Self::ROUND_FEEDBACK,
            grid_mode: Self::GRID_REFIT,
            seed: 0,
        }
    }
}

/// Native CUDA C++20 quantized-lane LoRA/LoKr bake for `fp8.rowwise` (`strassen_lora_bake.cu`).
pub type FnStrassenLoraBakeFp8Rowwise = unsafe extern "C" fn(
    src_weight: *const u8,
    src_scale: *const f32,
    dst_weight: *mut u8,
    dst_scale: *mut f32,
    rows: i32,
    cols: i32,
    delta: *const StrassenLoraBakeDelta,
    stream: CuStream,
) -> CuResult;

/// Native CUDA C++20 quantized-lane LoRA/LoKr bake for `int8.convrot` in rotated regular
/// Hadamard-256 (`H4^⊗4 / 16`) basis (`strassen_lora_bake.cu`).
pub type FnStrassenLoraBakeInt8Convrot = unsafe extern "C" fn(
    src_weight: *const i8,
    src_scale: *const f32,
    dst_weight: *mut i8,
    dst_scale: *mut f32,
    rows: i32,
    cols: i32,
    delta: *const StrassenLoraBakeDelta,
    stream: CuStream,
) -> CuResult;

/// Native CUDA C++20 quantized-lane LoRA/LoKr bake for canonical `nvfp4` (`low_first` E2M1 +
/// row-major E4M3 block scales + global `scale_2`, `strassen_lora_bake.cu`).
pub type FnStrassenLoraBakeNvfp4 = unsafe extern "C" fn(
    src_weight: *const u8,
    src_scale: *const u8,
    src_scale_2: *const f32,
    dst_weight: *mut u8,
    dst_scale: *mut u8,
    dst_scale_2: *mut f32,
    global_amax_scratch: *mut f32,
    rows: i32,
    cols: i32,
    delta: *const StrassenLoraBakeDelta,
    stream: CuStream,
) -> CuResult;

/// Chunked LoKr Kronecker delta expander (`scale * kron(w1, w2)` -> BF16/FP32 chunk, `strassen_lora_bake.cu`).
pub type FnStrassenLokrExpandChunk = unsafe extern "C" fn(
    w1: *const f32,
    w2: *const f32,
    row_indices: *const i32,
    out: *mut c_void,
    out_is_bf16: i32,
    accumulate: i32,
    row_start: i32,
    chunk_rows: i32,
    w1_rows: i32,
    w1_cols: i32,
    w2_rows: i32,
    w2_cols: i32,
    scale: f32,
    stream: CuStream,
) -> CuResult;

pub type FnCozyInt8MmaSyncGemm = unsafe extern "C" fn(
    q: *const i8,
    w: *const i8,
    scales: *const f32,
    w_scale: *const f32,
    bias: *const c_void,
    out: *mut c_void,
    ldo: i64,
    out_half: bool,
    m: c_int,
    n: c_int,
    k: c_int,
    sms: c_int,
    config: c_int,
    workspace: *mut c_void,
    workspace_bytes: usize,
    stream: CuStream,
) -> CuResult;

pub type FnCozyInt8Gemv = unsafe extern "C" fn(
    x: *const c_void,
    x_half: bool,
    w: *const i8,
    w_scale: *const f32,
    bias: *const c_void,
    out: *mut c_void,
    out_half: bool,
    m: c_int,
    n: c_int,
    k: c_int,
    sms: c_int,
    stream: CuStream,
) -> CuResult;

/// xs-234 Slice 3: FP8 rowwise Tensor Core GEMM (`strassen_fp8_gemm`, wrapping
/// `cozy_int8::{wgmma,tcgen05,mma_sync}::fp8_gemm` from `gemm/gemm_fp8.cu`).
pub type FnStrassenFp8Gemm = unsafe extern "C" fn(
    q: *const c_void,
    w: *const c_void,
    scales: *const f32,
    w_scale: *const f32,
    bias: *const c_void,
    out: *mut c_void,
    ldo: i64,
    out_half: bool,
    m: c_int,
    n: c_int,
    k: c_int,
    sms: c_int,
    config: c_int,
    stream: CuStream,
) -> CuResult;

/// cr-371: Deterministic workspace byte sizing for `strassen_cutlass_evt_sm120.cu` (`varena` / CUDA Graph safe).
pub type FnStrassenCutlassFp8GemmEvtWorkspaceBytes = unsafe extern "C" fn(
    m: c_int,
    n: c_int,
    k: c_int,
    out_half: bool,
    has_residual: bool,
    tanh_gate: bool,
    out_bytes: *mut usize,
) -> CuResult;

/// cr-371: Native CUTLASS 4.x `sm_120a` TMA warp-specialized FP8 E4M3 rowwise GEMM with fused
/// `Sm90TreeVisitor` EVT residual + gate epilogue (`strassen_cutlass_evt_sm120.cu`).
pub type FnStrassenCutlassFp8GemmEvtResGateSm120 = unsafe extern "C" fn(
    a_fp8: *const c_void,
    b_fp8: *const c_void,
    scale_a: *const f32,
    scale_b: *const f32,
    bias: *const c_void,
    gate: *const c_void,
    residual: *const c_void,
    out: *mut c_void,
    ldr: i64,
    ldo: i64,
    out_half: bool,
    tanh_gate: bool,
    m: c_int,
    n: c_int,
    k: c_int,
    sms: c_int,
    workspace: *mut c_void,
    workspace_bytes: usize,
    stream: CuStream,
) -> CuResult;

/// xs-234 Slice 3: TMA INT8 Tensor Core GEMM (`strassen_int8_tma_gemm`, wrapping
/// `cozy_int8::{wgmma,tcgen05}::gemm` from `gemm/gemm_tma.cu` for `sm_90a`/`sm_100a`).
pub type FnStrassenInt8TmaGemm = unsafe extern "C" fn(
    q: *const i8,
    w: *const i8,
    scales: *const f32,
    w_scale: *const f32,
    bias: *const c_void,
    out: *mut c_void,
    ldo: i64,
    out_half: bool,
    m: c_int,
    n: c_int,
    k: c_int,
    sms: c_int,
    config: c_int,
    workspace: *mut c_void,
    workspace_bytes: usize,
    stream: CuStream,
) -> CuResult;

/// xs-234 Slice 3: NDHWC INT8 ConvRot 3D convolution (`strassen_conv8`, wrapping `conv/conv8.cu`).
pub type FnStrassenConv8 = unsafe extern "C" fn(
    x: *const i8,
    xs: *const f32,
    w: *const i8,
    ws: *const f32,
    bias: *const f32,
    res: *const c_void,
    out: *mut c_void,
    n: c_int,
    d: c_int,
    h: c_int,
    wd: c_int,
    c: c_int,
    k: c_int,
    t: c_int,
    r: c_int,
    s: c_int,
    pt: c_int,
    pr: c_int,
    ps: c_int,
    z: c_int,
    p: c_int,
    q: c_int,
    ws_tap: bool,
    half: bool,
    config: c_int,
    stream: CuStream,
) -> CuResult;

/// xs-234 Slice 3: Fused GroupNorm affine + SiLU + Hadamard-256 + INT8 quantizer for `conv8`
/// (`strassen_conv8_quant`, wrapping `conv/conv8.cu`).
pub type FnStrassenConv8Quant = unsafe extern "C" fn(
    x: *const c_void,
    a: *const f32,
    b: *const f32,
    q: *mut i8,
    qs: *mut f32,
    voxels: i64,
    per_n: i64,
    silu: bool,
    half: bool,
    sms: c_int,
    stream: CuStream,
) -> CuResult;

/// Unified C-ABI descriptor matching `StrassenAttnDesc` in `crates/strassen/csrc/attn/strassen_attn.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StrassenAttnDesc {
    pub q: *const c_void,
    pub k: *const c_void,
    pub v: *const c_void,
    pub out: *mut c_void,
    pub lse_out: *mut f32,
    pub prev_k_mean: *const f32,
    pub next_k_mean: *mut f32,
    pub batch: i32,
    pub heads: i32,
    pub seq_q: i32,
    pub seq_k: i32,
    pub head_dim: i32,
    /// `0 = INT8_DENSE`, `1 = SOL_INT8`, `2 = SAGE2_FP8`, `3 = SOL_WGMMA`,
    /// `4 = FP8_DENSE`, `5 = SOL_FP8`.
    pub mode: i32,
    pub q_start_row: i32,
    pub sink_q_tokens: i32,
    pub sink_k_tokens: i32,
    pub q_seq_stride: i64,
    pub k_seq_stride: i64,
    pub v_seq_stride: i64,
    pub o_seq_stride: i64,
    pub scale: f32,
    pub tau: f32,
}

impl StrassenAttnDesc {
    pub const MODE_INT8_DENSE: i32 = 0;
    pub const MODE_SOL_INT8: i32 = 1;
    pub const MODE_SAGE2_FP8: i32 = 2;
    pub const MODE_SOL_WGMMA: i32 = 3;
    pub const MODE_FP8_DENSE: i32 = 4;
    pub const MODE_SOL_FP8: i32 = 5;
}

/// Unified deterministic workspace byte sizing (`crates/strassen/csrc/attn/attn_int8_sm80.cu`).
pub type FnStrassenAttnWorkspaceBytes =
    unsafe extern "C" fn(desc: *const StrassenAttnDesc, out_bytes: *mut usize) -> CuResult;

/// Unified Class-A INT8 dense & Sol block-sparse attention forward (`crates/strassen/csrc/attn/attn_int8_sm80.cu`).
pub type FnStrassenAttnFwd = unsafe extern "C" fn(
    desc: *const StrassenAttnDesc,
    workspace: *mut c_void,
    workspace_bytes: usize,
    stream: CuStream,
) -> CuResult;

/// Category B: Deterministic workspace byte sizing for `crates/strassen/csrc/attn/` (`ScratchArena` / CUDA Graph safe).
pub type FnStrassenAttnSolWorkspaceBytes = unsafe extern "C" fn(
    batch: c_int,
    heads: c_int,
    seq_q: c_int,
    seq_k: c_int,
    head_dim: c_int,
    sparse_mode: c_int,
    reserved_int8_pv: c_int,
    return_lse: c_int,
    out_bytes: *mut usize,
) -> CuResult;

/// Category B: Dense INT8 QK^T and INT8 PV MMA attention (`strassen_attn_sol.cu`).
pub type FnStrassenAttnInt8DenseBf16 = unsafe extern "C" fn(
    q: *const c_void,
    k: *const c_void,
    v: *const c_void,
    out: *mut c_void,
    lse_out: *mut f32,
    workspace: *mut c_void,
    workspace_bytes: usize,
    batch: c_int,
    heads: c_int,
    seq_q: c_int,
    seq_k: c_int,
    head_dim: c_int,
    q_seq_stride: i64,
    k_seq_stride: i64,
    v_seq_stride: i64,
    o_seq_stride: i64,
    scale: f32,
    reserved_int8_pv: c_int,
    prev_k_mean: *const f32,
    next_k_mean: *mut f32,
    stream: CuStream,
) -> CuResult;

/// Category B: Sol block-sparse (64x64 exact FP32 threshold + fused approx K_c/V_m branch) MMA attention.
pub type FnStrassenAttnSolBf16 = unsafe extern "C" fn(
    q: *const c_void,
    k: *const c_void,
    v: *const c_void,
    out: *mut c_void,
    lse_out: *mut f32,
    workspace: *mut c_void,
    workspace_bytes: usize,
    batch: c_int,
    heads: c_int,
    seq_q: c_int,
    seq_k: c_int,
    head_dim: c_int,
    q_seq_stride: i64,
    k_seq_stride: i64,
    v_seq_stride: i64,
    o_seq_stride: i64,
    scale: f32,
    tau: f32,
    sink_q_tokens: c_int,
    sink_k_tokens: c_int,
    reserved_int8_pv: c_int,
    prev_k_mean: *const f32,
    next_k_mean: *mut f32,
    stream: CuStream,
) -> CuResult;

/// Fused 3D neighborhood attention (`comfy-kitchen` `ops/na3d.cu`, NATTEN na3d semantics).
pub type FnStrassenNa3d = unsafe extern "C" fn(
    q: *const c_void,
    k: *const c_void,
    v: *const c_void,
    out: *mut c_void,
    batch: c_int,
    t_size: c_int,
    h_size: c_int,
    w_size: c_int,
    num_heads: c_int,
    head_dim: c_int,
    kt: c_int,
    kh: c_int,
    kw: c_int,
    causal_t: c_int,
    causal_h: c_int,
    causal_w: c_int,
    scale: f32,
    dtype_code: c_int,
    stream: CuStream,
) -> CuResult;

/// Fused windowed / local grouped-query attention over stacked key planes (`comfy-kitchen`
/// `ops/na3d.cu`: shifted-inward `clamp = 1` for WanVSR, half-open `clamp = 0` for FlashVSR).
pub type FnStrassenWindowAttentionNa3d = unsafe extern "C" fn(
    q: *const c_void,
    k: *const c_void,
    v: *const c_void,
    out: *mut c_void,
    batch: c_int,
    tq: c_int,
    tk: c_int,
    h_size: c_int,
    w_size: c_int,
    num_heads: c_int,
    kv_heads: c_int,
    head_dim: c_int,
    kh: *const c_int,
    kw: *const c_int,
    n_windows: c_int,
    temporal_window: c_int,
    clamp: c_int,
    scale: f32,
    dtype_code: c_int,
    stream: CuStream,
) -> CuResult;

/// Deterministic workspace byte sizing for `comfy-kitchen v0.2.44` SageAttention INT8 dense kernel
/// supporting compact GQA (`heads % kv_heads == 0`).
pub type FnStrassenComfyKitchenSageWorkspaceBytes = unsafe extern "C" fn(
    batch: c_int,
    heads: c_int,
    kv_heads: c_int,
    seq_q: c_int,
    seq_k: c_int,
    head_dim: c_int,
    out_bytes: *mut usize,
) -> CuResult;

/// Execute `comfy-kitchen v0.2.44` SageAttention INT8 dense attention over BF16 BSHD tensors
/// supporting compact GQA (`heads % kv_heads == 0`) with caller-supplied workspace.
pub type FnStrassenComfyKitchenSageInt8Bf16 = unsafe extern "C" fn(
    q: *const c_void,
    k: *const c_void,
    v: *const c_void,
    out: *mut c_void,
    workspace: *mut c_void,
    workspace_bytes: usize,
    batch: c_int,
    heads: c_int,
    kv_heads: c_int,
    seq_q: c_int,
    seq_k: c_int,
    head_dim: c_int,
    q_start_row: c_int,
    q_seq_stride: i64,
    k_seq_stride: i64,
    v_seq_stride: i64,
    o_seq_stride: i64,
    scale: f32,
    stream: CuStream,
) -> CuResult;

/// Fused BF16 LayerNorm / RMSNorm AdaLN (`comfy-kitchen v0.2.44` `ops/adaln.cu`).
pub type FnStrassenCkAdalnBf16 = unsafe extern "C" fn(
    x: *const c_void,
    scale: *const c_void,
    shift: *const c_void,
    out: *mut c_void,
    n_rows: i64,
    dim: i64,
    scale_group: i64,
    shift_group: i64,
    eps: f32,
    stream: CuStream,
) -> CuResult;

/// Deterministic workspace byte sizing for `comfy-kitchen v0.2.44` `ops/group_norm_pad3d.cu`.
pub type FnStrassenCkGroupNormPad3dWorkspaceBytes = unsafe extern "C" fn(
    batch: c_int,
    channels: c_int,
    t_in: c_int,
    h_in: c_int,
    w_in: c_int,
    groups: c_int,
    out_bytes: *mut usize,
) -> CuResult;

/// Per-frame 3D GroupNorm statistics (`comfy-kitchen v0.2.44` `ops/group_norm_pad3d.cu`).
pub type FnStrassenCkGroupNormStats3d = unsafe extern "C" fn(
    x: *const c_void,
    workspace: *mut c_void,
    workspace_bytes: usize,
    stats: *mut c_void,
    batch: c_int,
    channels: c_int,
    t_in: c_int,
    h_in: c_int,
    w_in: c_int,
    groups: c_int,
    eps: f32,
    row_stride: i64,
    dtype_code: c_int,
    stream: CuStream,
) -> CuResult;

/// Fused per-frame 3D GroupNorm + optional SiLU + causal 3D pad (`comfy-kitchen v0.2.44` `ops/group_norm_pad3d.cu`).
pub type FnStrassenCkGroupNormPad3d = unsafe extern "C" fn(
    x: *const c_void,
    gamma: *const c_void,
    beta: *const c_void,
    out: *mut c_void,
    workspace: *mut c_void,
    workspace_bytes: usize,
    stats_in: *const c_void,
    batch: c_int,
    channels: c_int,
    t_in: c_int,
    h_in: c_int,
    w_in: c_int,
    groups: c_int,
    eps: f32,
    pad_left: c_int,
    pad_right: c_int,
    pad_top: c_int,
    pad_bottom: c_int,
    pad_front: c_int,
    silu: c_int,
    zero_pad: c_int,
    row_stride: i64,
    dtype_code: c_int,
    stream: CuStream,
) -> CuResult;

/// CUTLASS FP16 NDHWC 3D convolution with fused bias & optional residual (`comfy-kitchen v0.2.44` `ops/cutlass_conv3d_fp16.cu`).
pub type FnStrassenCkCutlassConv3dFp16 = unsafe extern "C" fn(
    x: *const c_void,
    w: *const c_void,
    bias: *const c_void,
    resid: *const c_void,
    resid_full: c_int,
    out: *mut c_void,
    n: c_int,
    d: c_int,
    h: c_int,
    w_in: c_int,
    c: c_int,
    k: c_int,
    t: c_int,
    r: c_int,
    s: c_int,
    z: c_int,
    p: c_int,
    q: c_int,
    sd: c_int,
    sh: c_int,
    sw: c_int,
    config: c_int,
    xs_w: c_int,
    xs_h: c_int,
    xs_d: c_int,
    xs_n: c_int,
    os_w: c_int,
    os_h: c_int,
    os_d: c_int,
    os_n: c_int,
    stream: CuStream,
) -> CuResult;

/// CUTLASS SM80+ INT8 EVT GEMM with #351 L2 `prefer_bands`/`cache_band` swizzle (`comfy-kitchen v0.2.44` `ops/cutlass_gemm_int8.cu`).
pub type FnStrassenCkInt8Gemm = unsafe extern "C" fn(
    q: *const i8,
    w: *const i8,
    scales: *const f32,
    w_scale: *const f32,
    bias: *const c_void,
    out: *mut c_void,
    ldo: i64,
    out_half: bool,
    m: c_int,
    n: c_int,
    k: c_int,
    config: c_int,
    stream: CuStream,
) -> CuResult;

/// Category B: Optional `cozy::attn4` INT4 QK^T attention (`sm_80`/`sm_86`/`sm_89`).
pub type FnStrassenAttn4Fwd = unsafe extern "C" fn(
    device: c_int,
    q: *const c_void,
    k: *const c_void,
    v: *const c_void,
    out: *mut c_void,
    q4: *mut c_void,
    k4: *mut c_void,
    v8: *mut c_void,
    q_scale: *mut f32,
    k_scale: *mut f32,
    v_scale: *mut f32,
    k_sum: *mut i64,
    batch: c_int,
    heads: c_int,
    heads_k: c_int,
    len_q: c_int,
    len_k: c_int,
    cta_k: c_int,
    bf16: bool,
    scale: f32,
    q_strides: *const i64,
    k_strides: *const i64,
    v_strides: *const i64,
    out_strides: *const i64,
    stream: CuStream,
) -> CuResult;

/// Pure CUDA Runtime BF16 elementwise / norm / 4D RoPE / tiled online-softmax SDPA / Euler
/// entrypoints exported by `strassen_elementwise.cu` in `libstrassen_kernels_sm{arch}.so`.
pub type FnStrassenRmsNormBf16 = unsafe extern "C" fn(
    x: *const c_void,
    weight: *const c_void,
    out: *mut c_void,
    rows: i64,
    dim: c_int,
    eps: f32,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenQkRmsNormBf16 = unsafe extern "C" fn(
    x: *const c_void,
    weight: *const c_void,
    out: *mut c_void,
    tokens: i64,
    heads: c_int,
    head_dim: c_int,
    token_stride: i64,
    eps: f32,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenAdalnModulateBf16 = unsafe extern "C" fn(
    x: *const c_void,
    shift: *const c_void,
    scale: *const c_void,
    out: *mut c_void,
    rows: i64,
    dim: c_int,
    rows_per_batch: i64,
    eps: f32,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenGatedResidualBf16 = unsafe extern "C" fn(
    x: *mut c_void,
    sub: *const c_void,
    gate: *const c_void,
    rows: i64,
    dim: c_int,
    rows_per_batch: i64,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenSiluBf16 = unsafe extern "C" fn(
    x: *const c_void,
    out: *mut c_void,
    count: i64,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenSiluMulBf16 = unsafe extern "C" fn(
    gate_up: *const c_void,
    up: *const c_void,
    out: *mut c_void,
    rows: i64,
    inner_dim: c_int,
    in_row_stride: i64,
    out_row_stride: i64,
    gate_first: c_int,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenRope4dBf16 = unsafe extern "C" fn(
    q: *mut c_void,
    k: *mut c_void,
    cos_table: *const f32,
    sin_table: *const f32,
    batch: c_int,
    seq: c_int,
    heads: c_int,
    head_dim: c_int,
    q_seq_stride: i64,
    k_seq_stride: i64,
    interleaved: c_int,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenFlashSdpaBf16 = unsafe extern "C" fn(
    q: *const c_void,
    k: *const c_void,
    v: *const c_void,
    out: *mut c_void,
    batch: c_int,
    heads: c_int,
    seq_q: c_int,
    seq_k: c_int,
    head_dim: c_int,
    q_seq_stride: i64,
    k_seq_stride: i64,
    v_seq_stride: i64,
    o_seq_stride: i64,
    scale: f32,
    stream: CuStream,
) -> CuResult;

/// Extended cuDNN 9 Composite Flash SDPA supporting GQA (`h_q % h_kv == 0`), custom batch strides,
/// optional additive logit `row_bias` (`F32` or `BF16`), and optional caller workspace (`cr-360`).
pub type FnStrassenCudnnSdpaBf16Ex = unsafe extern "C" fn(
    q: *const c_void,
    k: *const c_void,
    v: *const c_void,
    out: *mut c_void,
    batch: c_int,
    h_q: c_int,
    h_kv: c_int,
    seq_q: c_int,
    seq_k: c_int,
    head_dim: c_int,
    q_batch_stride: i64,
    q_seq_stride: i64,
    k_batch_stride: i64,
    k_seq_stride: i64,
    v_batch_stride: i64,
    v_seq_stride: i64,
    o_batch_stride: i64,
    o_seq_stride: i64,
    scale: f32,
    causal: c_int,
    bias: *const c_void,
    bias_b: c_int,
    bias_h: c_int,
    bias_q: c_int,
    bias_k: c_int,
    bias_is_f32: c_int,
    workspace: *mut c_void,
    workspace_bytes: usize,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenEulerStepBf16 = unsafe extern "C" fn(
    x: *mut c_void,
    pred: *const c_void,
    dt: f32,
    count: i64,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenAddBiasBf16 = unsafe extern "C" fn(
    y: *mut c_void,
    bias: *const c_void,
    rows: i64,
    dim: c_int,
    stream: CuStream,
) -> CuResult;

/// Runtime-loaded cuDNN 9 Flash SDPA / Conv2d availability probe (`1` = ready, `0` = unavailable).
pub type FnStrassenCudnnAvailable = unsafe extern "C" fn() -> c_int;

/// Monotonic cuDNN workspace / NHWC scratch reallocation generation counter for `device`.
pub type FnStrassenCudnnScratchGeneration = unsafe extern "C" fn(device: c_int) -> u64;

/// Release persistent cuDNN workspace and NHWC scratch allocations on `device` (freeing VRAM
/// under pressure and incrementing `scratch_generation` so captured graphs recapture cleanly).
pub type FnStrassenCudnnReleaseScratch = unsafe extern "C" fn(device: c_int) -> CuResult;

/// Bind caller-owned `varena`-backed workspace & NHWC transpose scratch pointers into `strassen_cudnn.cu`.
pub type FnStrassenCudnnSetExternalWorkspace = unsafe extern "C" fn(
    device: c_int,
    workspace: *mut c_void,
    workspace_bytes: usize,
    conv_scratch: *mut c_void,
    conv_scratch_bytes: usize,
) -> CuResult;

/// Build/lookup a cuDNN 9 Composite SDPA execution plan and return required workspace bytes (`-1` if unsupported).
pub type FnStrassenCudnnSdpaWorkspaceBytes = unsafe extern "C" fn(
    batch: c_int,
    heads: c_int,
    seq_q: c_int,
    seq_k: c_int,
    head_dim: c_int,
    q_seq_stride: i64,
    k_seq_stride: i64,
    v_seq_stride: i64,
    o_seq_stride: i64,
    causal: c_int,
) -> i64;

/// Build/lookup a cuDNN 9 NHWC Graph Conv2d plan and return required workspace bytes (`-1` if unsupported),
/// writing required NHWC layout-transpose scratch bytes to `out_nhwc_scratch_bytes` when `is_nhwc == 0`.
pub type FnStrassenCudnnConv2dWorkspaceBytes = unsafe extern "C" fn(
    n: c_int,
    c_in: c_int,
    h_in: c_int,
    w_in: c_int,
    c_out: c_int,
    kh: c_int,
    kw: c_int,
    stride_h: c_int,
    stride_w: c_int,
    pad_h: c_int,
    pad_w: c_int,
    dilation_h: c_int,
    dilation_w: c_int,
    is_nhwc: c_int,
    out_nhwc_scratch_bytes: *mut usize,
) -> i64;

/// cuDNN 9 NHWC Graph / Tensor Core BF16 NCHW Conv2d with explicit caller-supplied NHWC transpose scratch.
pub type FnStrassenCudnnConv2dBf16Ex = unsafe extern "C" fn(
    x: *const c_void,
    w: *const c_void,
    y: *mut c_void,
    n: c_int,
    c_in: c_int,
    h_in: c_int,
    w_in: c_int,
    c_out: c_int,
    kh: c_int,
    kw: c_int,
    stride_h: c_int,
    stride_w: c_int,
    pad_h: c_int,
    pad_w: c_int,
    dilation_h: c_int,
    dilation_w: c_int,
    nhwc_scratch: *mut c_void,
    nhwc_scratch_bytes: usize,
    workspace: *mut c_void,
    workspace_bytes: usize,
    stream: CuStream,
) -> CuResult;

/// Pre-build and cache a cuDNN 9 Composite SDPA execution plan outside CUDA Graph capture.
pub type FnStrassenCudnnSdpaPrepare = unsafe extern "C" fn(
    batch: c_int,
    heads: c_int,
    seq_q: c_int,
    seq_k: c_int,
    head_dim: c_int,
    q_seq_stride: i64,
    k_seq_stride: i64,
    v_seq_stride: i64,
    o_seq_stride: i64,
) -> CuResult;

/// Pre-build and cache a cuDNN 9 NHWC Graph Conv2d execution plan outside CUDA Graph capture.
pub type FnStrassenCudnnConv2dPrepare = unsafe extern "C" fn(
    n: c_int,
    c_in: c_int,
    h_in: c_int,
    w_in: c_int,
    c_out: c_int,
    kh: c_int,
    kw: c_int,
    stride_h: c_int,
    stride_w: c_int,
    pad_h: c_int,
    pad_w: c_int,
    dilation_h: c_int,
    dilation_w: c_int,
) -> CuResult;

/// cuDNN 9 NHWC Graph / Tensor Core BF16 Conv2d forward (`strassen_cudnn.cu`).
pub type FnStrassenCudnnConv2dBf16 = unsafe extern "C" fn(
    x: *const c_void,
    w: *const c_void,
    y: *mut c_void,
    n: c_int,
    c_in: c_int,
    h_in: c_int,
    w_in: c_int,
    c_out: c_int,
    kh: c_int,
    kw: c_int,
    stride_h: c_int,
    stride_w: c_int,
    pad_h: c_int,
    pad_w: c_int,
    dilation_h: c_int,
    dilation_w: c_int,
    workspace: *mut c_void,
    workspace_bytes: usize,
    stream: CuStream,
) -> CuResult;

/// Query required cuDNN 9 5D Conv3d Graph workspace bytes (and NDHWC transpose scratch bytes when
/// `is_ndhwc == 0`) with zero GPU allocations (`strassen_cudnn.cu`). Returns `< 0` when unsupported.
pub type FnStrassenCudnnConv3dWorkspaceBytes = unsafe extern "C" fn(
    n: c_int,
    c_in: c_int,
    d_in: c_int,
    h_in: c_int,
    w_in: c_int,
    c_out: c_int,
    kt: c_int,
    kh: c_int,
    kw: c_int,
    stride_t: c_int,
    stride_h: c_int,
    stride_w: c_int,
    pad_t_left: c_int,
    pad_t_right: c_int,
    pad_h: c_int,
    pad_w: c_int,
    dilation_t: c_int,
    dilation_h: c_int,
    dilation_w: c_int,
    is_f32: c_int,
    is_ndhwc: c_int,
    out_ndhwc_scratch_bytes: *mut usize,
) -> i64;

/// cuDNN 9 Graph 5D NDHWC Conv3d forward (`strassen_cudnn_conv3d_ndhwc_{bf16,f32}`).
pub type FnStrassenCudnnConv3dNdhwc = unsafe extern "C" fn(
    x_ndhwc: *const c_void,
    w_ndhwc: *const c_void,
    y_ndhwc: *mut c_void,
    n: c_int,
    c_in: c_int,
    d_in: c_int,
    h_in: c_int,
    w_in: c_int,
    c_out: c_int,
    kt: c_int,
    kh: c_int,
    kw: c_int,
    stride_t: c_int,
    stride_h: c_int,
    stride_w: c_int,
    pad_t_left: c_int,
    pad_t_right: c_int,
    pad_h: c_int,
    pad_w: c_int,
    dilation_t: c_int,
    dilation_h: c_int,
    dilation_w: c_int,
    workspace: *mut c_void,
    workspace_bytes: usize,
    stream: CuStream,
) -> CuResult;

/// cuDNN 9 Graph 5D NCDHW Conv3d forward with explicit caller-supplied NDHWC transpose scratch
/// (`strassen_cudnn_conv3d_{bf16,f32}_ex`).
pub type FnStrassenCudnnConv3dEx = unsafe extern "C" fn(
    x: *const c_void,
    w: *const c_void,
    y: *mut c_void,
    n: c_int,
    c_in: c_int,
    d_in: c_int,
    h_in: c_int,
    w_in: c_int,
    c_out: c_int,
    kt: c_int,
    kh: c_int,
    kw: c_int,
    stride_t: c_int,
    stride_h: c_int,
    stride_w: c_int,
    pad_t_left: c_int,
    pad_t_right: c_int,
    pad_h: c_int,
    pad_w: c_int,
    dilation_t: c_int,
    dilation_h: c_int,
    dilation_w: c_int,
    ndhwc_scratch: *mut c_void,
    ndhwc_scratch_bytes: usize,
    workspace: *mut c_void,
    workspace_bytes: usize,
    stream: CuStream,
) -> CuResult;

/// xs-234 Slice 1: single-pass fused pre/post DiT epilogue kernels (`strassen_elementwise.cu`).
pub type FnStrassenFusedAdalnRmsNormBf16 = unsafe extern "C" fn(
    out: *mut c_void,
    x: *const c_void,
    weight_opt: *const c_void,
    shift: *const c_void,
    scale: *const c_void,
    rows: i64,
    cols: c_int,
    rows_per_mod: i64,
    eps: f32,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenFusedAdalnLayerNormBf16 = unsafe extern "C" fn(
    out: *mut c_void,
    x: *const c_void,
    weight_opt: *const c_void,
    bias_opt: *const c_void,
    shift: *const c_void,
    scale: *const c_void,
    rows: i64,
    cols: c_int,
    rows_per_mod: i64,
    eps: f32,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenFusedGateResidualBf16 = unsafe extern "C" fn(
    out: *mut c_void,
    residual: *const c_void,
    x: *const c_void,
    gate: *const c_void,
    rows: i64,
    cols: c_int,
    rows_per_gate: i64,
    stream: CuStream,
) -> CuResult;

/// xs-234 Slice 4: Qwen-Image-2 `GateMode::Tanh` fused residual
/// (`out = residual + tanh(gate) * x`, exported by `strassen_elementwise.cu`).
pub type FnStrassenFusedTanhGateResidualBf16 = unsafe extern "C" fn(
    out: *mut c_void,
    residual: *const c_void,
    x: *const c_void,
    gate: *const c_void,
    rows: i64,
    cols: c_int,
    rows_per_gate: i64,
    stream: CuStream,
) -> CuResult;

/// xs-234 Slice 4 / xs-238: 4-for-1 MiniMax-H3 Video/Image VAE kernels (`strassen_vae_3d.cu`).
pub type FnStrassenCausalPad3dBf16F32 = unsafe extern "C" fn(
    src: *const c_void,
    dst: *mut c_void,
    n: c_int,
    c: c_int,
    t_in: c_int,
    h_in: c_int,
    w_in: c_int,
    pad_t_left: c_int,
    pad_l: c_int,
    pad_r: c_int,
    pad_t: c_int,
    pad_b: c_int,
    is_fp32: c_int,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenRmsNormFp32 = unsafe extern "C" fn(
    x: *const f32,
    weight: *const f32,
    out: *mut f32,
    rows: i64,
    dim: c_int,
    eps: f32,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenLayerScaleResidualBf16F32 = unsafe extern "C" fn(
    x: *mut c_void,
    y: *const c_void,
    scale: *const f32,
    rows: i64,
    dim: c_int,
    act_is_fp32: c_int,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenLayerScaleResidualF16F32 = unsafe extern "C" fn(
    x: *mut c_void,
    y: *const c_void,
    scale: *const f32,
    rows: i64,
    dim: c_int,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenVitRopeNdF32Bf16 = unsafe extern "C" fn(
    q: *mut c_void,
    k: *mut c_void,
    cos_table: *const f32,
    sin_table: *const f32,
    batch: c_int,
    seq: c_int,
    num_suffix_tokens: c_int,
    heads: c_int,
    head_dim: c_int,
    rot_dim: c_int,
    q_seq_stride: i64,
    k_seq_stride: i64,
    interleaved: c_int,
    is_fp32: c_int,
    stream: CuStream,
) -> CuResult;

/// xs-238: Elementwise dtype cast across F32 (`0`), BF16 (`1`), FP16 (`2`) (`strassen_vae_3d.cu`).
pub type FnStrassenCastDtype = unsafe extern "C" fn(
    src: *const c_void,
    dst: *mut c_void,
    count: i64,
    src_dtype: c_int,
    dst_dtype: c_int,
    stream: CuStream,
) -> CuResult;

/// xs-238: General ND strided-to-contiguous copy up to 6D (`1`/`2`/`4`/`8`-byte elements, `strassen_vae_3d.cu`).
pub type FnStrassenCopyStrided = unsafe extern "C" fn(
    src: *const c_void,
    dst: *mut c_void,
    ndim: c_int,
    shape: *const i64,
    strides: *const i64,
    elem_bytes: c_int,
    stream: CuStream,
) -> CuResult;

/// xs-238: Dense NCDHW FP32 3D convolution (`strassen_vae_3d.cu`).
pub type FnStrassenConv3dF32 = unsafe extern "C" fn(
    x: *const f32,
    weight: *const f32,
    bias: *const f32,
    out: *mut f32,
    n: c_int,
    c_in: c_int,
    t_in: c_int,
    h_in: c_int,
    w_in: c_int,
    c_out: c_int,
    kt: c_int,
    kh: c_int,
    kw: c_int,
    stride_t: c_int,
    stride_h: c_int,
    stride_w: c_int,
    pad_t_left: c_int,
    pad_t_right: c_int,
    pad_h: c_int,
    pad_w: c_int,
    stream: CuStream,
) -> CuResult;

/// xs-238: Dense NCDHW BF16 3D convolution with FP32 accumulation (`strassen_vae_3d.cu`).
pub type FnStrassenConv3dBf16 = unsafe extern "C" fn(
    x: *const c_void,
    weight: *const c_void,
    bias: *const c_void,
    out: *mut c_void,
    n: c_int,
    c_in: c_int,
    t_in: c_int,
    h_in: c_int,
    w_in: c_int,
    c_out: c_int,
    kt: c_int,
    kh: c_int,
    kw: c_int,
    stride_t: c_int,
    stride_h: c_int,
    stride_w: c_int,
    pad_t_left: c_int,
    pad_t_right: c_int,
    pad_h: c_int,
    pad_w: c_int,
    stream: CuStream,
) -> CuResult;

/// xs-238: Single-pass zero-center FP32 RMSNorm `(1 + weight) * rms_norm(x)` (`strassen_vae_3d.cu`).
pub type FnStrassenZeroCenterRmsNormF32 = unsafe extern "C" fn(
    x: *const f32,
    weight: *const f32,
    out: *mut f32,
    rows: i64,
    dim: c_int,
    eps: f32,
    stream: CuStream,
) -> CuResult;

/// xs-238: Strict-FP32 Audio VAE / Vocoder elementwise & resampling kernels (`strassen_audio_f32.cu`).
pub type FnStrassenAddF32Inplace = unsafe extern "C" fn(
    x: *mut f32,
    y: *const f32,
    count: i64,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenScaleF32Inplace = unsafe extern "C" fn(
    x: *mut f32,
    scale: f32,
    count: i64,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenClampF32Inplace = unsafe extern "C" fn(
    x: *mut f32,
    min_val: f32,
    max_val: f32,
    count: i64,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenSiluF32 = unsafe extern "C" fn(
    x: *const f32,
    out: *mut f32,
    count: i64,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenPad1dReplicate = unsafe extern "C" fn(
    src: *const c_void,
    dst: *mut c_void,
    batch: c_int,
    channels: c_int,
    l_in: c_int,
    pad_left: c_int,
    pad_right: c_int,
    elem_bytes: c_int,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenKaiserSincResample1dF32 = unsafe extern "C" fn(
    x: *const f32,
    filter: *const f32,
    out: *mut f32,
    batch: c_int,
    channels: c_int,
    l_in: c_int,
    filter_len: c_int,
    ratio: c_int,
    upsample: c_int,
    stream: CuStream,
) -> CuResult;

/// xs-238: BF16 clamp, single-pass zero-center RMSNorm, SiTU, and SigmoidMul (`strassen_elementwise.cu`).
pub type FnStrassenClampBf16Inplace = unsafe extern "C" fn(
    x: *mut c_void,
    min_val: f32,
    max_val: f32,
    count: i64,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenZeroCenterRmsNormBf16 = unsafe extern "C" fn(
    x: *const c_void,
    weight: *const c_void,
    out: *mut c_void,
    rows: i64,
    dim: c_int,
    eps: f32,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenSituBf16 = unsafe extern "C" fn(
    gate_up: *const c_void,
    up: *const c_void,
    out: *mut c_void,
    rows: i64,
    inner_dim: c_int,
    in_row_stride: i64,
    out_row_stride: i64,
    gate_first: c_int,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenSigmoidMulBf16 = unsafe extern "C" fn(
    x: *const c_void,
    gate: *const c_void,
    out: *mut c_void,
    count: i64,
    stream: CuStream,
) -> CuResult;

/// In-place exact FP32 row-wise softmax over contiguous BF16 `[rows, cols]` (`strassen_elementwise.cu`).
pub type FnStrassenRowSoftmaxBf16 = unsafe extern "C" fn(
    data: *mut c_void,
    rows: i64,
    cols: c_int,
    stream: CuStream,
) -> CuResult;

/// Single-launch BF16 row gather (`out[i] = src[indices[i]]`, `strassen_elementwise.cu`).
pub type FnStrassenGatherRowsBf16 = unsafe extern "C" fn(
    src: *const c_void,
    indices: *const i32,
    out: *mut c_void,
    num_out_rows: i64,
    cols: c_int,
    stream: CuStream,
) -> CuResult;

/// Single-launch MoE weighted combine with exact FP32 accumulation and zero atomics (`strassen_elementwise.cu`).
pub type FnStrassenMoeCombineBf16 = unsafe extern "C" fn(
    expert_out: *const c_void,
    tok_pos: *const i32,
    tok_weight: *const f32,
    out: *mut c_void,
    num_tokens: i64,
    top_k: c_int,
    cols: c_int,
    stream: CuStream,
) -> CuResult;

/// GPU-native FP32 softmax + deterministic lowest-index tie-broken top-K MoE router (`strassen_moe.cu`).
pub type FnStrassenMoeRouteTopkF32 = unsafe extern "C" fn(
    logits: *const f32,
    topk_indices: *mut i32,
    topk_weights: *mut f32,
    expert_counts: *mut i32,
    num_tokens: c_int,
    num_experts: c_int,
    top_k: c_int,
    stream: CuStream,
) -> CuResult;

/// GPU-native exclusive prefix sum (`expert_offsets[E+1]`) + deterministic stable token permutation (`strassen_moe.cu`).
pub type FnStrassenMoePermuteIndicesI32 = unsafe extern "C" fn(
    topk_indices: *const i32,
    topk_weights: *const f32,
    expert_counts: *const i32,
    expert_offsets: *mut i32,
    sorted_token_indices: *mut i32,
    sorted_weights: *mut f32,
    inv_pos: *mut i32,
    num_tokens: c_int,
    num_experts: c_int,
    top_k: c_int,
    stream: CuStream,
) -> CuResult;

/// Persistent Tensor Core (`mma.sync.aligned.m16n8k16`) BF16 Grouped GEMM reading `expert_offsets`
/// from device memory (`strassen_moe.cu`).
pub type FnStrassenMoeGroupedGemmBf16 = unsafe extern "C" fn(
    x_sorted: *const c_void,
    weights_stacked: *const c_void,
    weight_ptrs: *const *const c_void,
    biases_stacked: *const c_void,
    bias_ptrs: *const *const c_void,
    expert_offsets: *const i32,
    y_sorted: *mut c_void,
    num_experts: c_int,
    total_tokens: c_int,
    n_out: c_int,
    k_in: c_int,
    stream: CuStream,
) -> CuResult;

/// cr-372: Persistent Tensor Core BF16 Grouped GEMM with fused exact IEEE FP32 SwiGLU epilogue
/// (`gate_first=0`: Hunyuan Image 3 `[up|gate]`, `gate_first=1`: standard `[gate|up]`, `strassen_moe.cu`).
pub type FnStrassenMoeGroupedGemmSwigluBf16 = unsafe extern "C" fn(
    x_sorted: *const c_void,
    weights_stacked: *const c_void,
    weight_ptrs: *const *const c_void,
    biases_stacked: *const c_void,
    bias_ptrs: *const *const c_void,
    expert_offsets: *const i32,
    y_sorted: *mut c_void,
    num_experts: c_int,
    total_tokens: c_int,
    inter_dim: c_int,
    k_in: c_int,
    gate_first: c_int,
    stream: CuStream,
) -> CuResult;

/// xs-234 Slice 4 / xs-238: strict-FP32 Audio VAE / Vocoder kernels (`strassen_audio_f32.cu`).
pub type FnStrassenSnake1dF32 = unsafe extern "C" fn(
    x: *const f32,
    alpha: *const f32,
    out: *mut f32,
    batch: c_int,
    channels: c_int,
    length: i64,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenSnakeBetaF32 = unsafe extern "C" fn(
    x: *const f32,
    alpha: *const f32,
    beta: *const f32,
    out: *mut f32,
    batch: c_int,
    channels: c_int,
    length: i64,
    alpha_logscale: c_int,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenConv1dF32 = unsafe extern "C" fn(
    x: *const f32,
    weight: *const f32,
    bias: *const f32,
    out: *mut f32,
    batch: c_int,
    c_in: c_int,
    l_in: c_int,
    c_out: c_int,
    kernel: c_int,
    stride: c_int,
    pad_left: c_int,
    pad_right: c_int,
    dilation: c_int,
    groups: c_int,
    pad_mode: c_int,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenConvTranspose1dF32 = unsafe extern "C" fn(
    x: *const f32,
    weight: *const f32,
    bias: *const f32,
    out: *mut f32,
    batch: c_int,
    c_in: c_int,
    l_in: c_int,
    c_out: c_int,
    kernel: c_int,
    stride: c_int,
    padding: c_int,
    output_padding: c_int,
    dilation: c_int,
    groups: c_int,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenIm2Col1dF32 = unsafe extern "C" fn(
    x: *const f32,
    col: *mut f32,
    c_in: c_int,
    l_in: c_int,
    batch_idx: c_int,
    c_in_start: c_int,
    cin_g: c_int,
    ox_start: c_int,
    l_tile: c_int,
    kernel: c_int,
    stride: c_int,
    pad_left: c_int,
    dilation: c_int,
    pad_mode: c_int,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenTransposeAddBias1dF32 = unsafe extern "C" fn(
    y_t: *const f32,
    bias: *const f32,
    out: *mut f32,
    c_out: c_int,
    l_out: c_int,
    batch_idx: c_int,
    c_out_start: c_int,
    cout_g: c_int,
    ox_start: c_int,
    l_tile: c_int,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenTransposePack1dF32 = unsafe extern "C" fn(
    x: *const f32,
    x_t: *mut f32,
    c_in: c_int,
    l_in: c_int,
    batch_idx: c_int,
    c_in_start: c_int,
    cin_g: c_int,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenCol2Im1dF32 = unsafe extern "C" fn(
    col: *const f32,
    bias: *const f32,
    out: *mut f32,
    c_out: c_int,
    l_in: c_int,
    l_out: c_int,
    batch_idx: c_int,
    c_out_start: c_int,
    cout_g: c_int,
    kernel: c_int,
    stride: c_int,
    padding: c_int,
    dilation: c_int,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenConv1dDepthwiseF32 = unsafe extern "C" fn(
    x: *const f32,
    weight: *const f32,
    bias: *const f32,
    out: *mut f32,
    batch: c_int,
    channels: c_int,
    l_in: c_int,
    kernel: c_int,
    stride: c_int,
    pad_left: c_int,
    pad_right: c_int,
    dilation: c_int,
    pad_mode: c_int,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenAddBiasF32 = unsafe extern "C" fn(
    y: *mut f32,
    bias: *const f32,
    rows: i64,
    cols: c_int,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenAddNchwBiasF32 = unsafe extern "C" fn(
    y: *mut f32,
    bias: *const f32,
    batch: c_int,
    channels: c_int,
    spatial: i64,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenFusedQkRmsNormRopeBf16 = unsafe extern "C" fn(
    q: *mut c_void,
    k: *mut c_void,
    q_weight: *const c_void,
    k_weight: *const c_void,
    cos_table: *const f32,
    sin_table: *const f32,
    batch: c_int,
    seq: c_int,
    heads: c_int,
    head_dim: c_int,
    rotary_dim: c_int,
    q_seq_stride: i64,
    k_seq_stride: i64,
    interleaved: c_int,
    eps: f32,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenFusedRmsNormRopeSplitPerHeadBf16 = unsafe extern "C" fn(
    q: *mut c_void,
    k: *mut c_void,
    q_weight: *const c_void,
    k_weight: *const c_void,
    cos_table: *const f32,
    sin_table: *const f32,
    batch: c_int,
    seq: c_int,
    heads: c_int,
    head_dim: c_int,
    q_seq_stride: i64,
    k_seq_stride: i64,
    eps: f32,
    stream: CuStream,
) -> CuResult;

/// cr-369 / cr-370: Deterministic workspace byte query for `strassen_fused_blocks.cu` (always 0).
pub type FnStrassenFusedBlocksWorkspaceBytes = unsafe extern "C" fn(
    op_kind: c_int,
    batch: c_int,
    seq: c_int,
    heads_q: c_int,
    heads_kv: c_int,
    head_dim: c_int,
    cols: c_int,
    out_bytes: *mut usize,
) -> CuResult;

/// cr-369: Single-pass packed QKV split + per-head QK-RMSNorm + RoPE -> contiguous BF16 Q/K/V
/// (`strassen_fused_blocks.cu`).
pub type FnStrassenFusedQkvNormRopeBf16 = unsafe extern "C" fn(
    qkv: *const c_void,
    q_norm_w: *const c_void,
    k_norm_w: *const c_void,
    cos_table: *const f32,
    sin_table: *const f32,
    q_out: *mut c_void,
    k_out: *mut c_void,
    v_out: *mut c_void,
    batch: c_int,
    seq: c_int,
    heads_q: c_int,
    heads_kv: c_int,
    head_dim: c_int,
    rotary_dim: c_int,
    qkv_seq_stride: i64,
    norm_mode: c_int,
    interleaved: c_int,
    eps: f32,
    stream: CuStream,
) -> CuResult;

/// cr-369 (INT8): Single-pass packed QKV split + per-head QK-RMSNorm + RoPE + blockwise INT8
/// Q/K quantization + BF16 V copy (`strassen_fused_blocks.cu`).
pub type FnStrassenFusedQkvNormRopeQuantInt8 = unsafe extern "C" fn(
    qkv: *const c_void,
    q_norm_w: *const c_void,
    k_norm_w: *const c_void,
    cos_table: *const f32,
    sin_table: *const f32,
    k_mean: *const f32,
    q_i8_out: *mut i8,
    q_scale_out: *mut f32,
    k_i8_out: *mut i8,
    k_scale_out: *mut f32,
    v_out: *mut c_void,
    batch: c_int,
    seq: c_int,
    heads_q: c_int,
    heads_kv: c_int,
    head_dim: c_int,
    rotary_dim: c_int,
    qkv_seq_stride: i64,
    norm_mode: c_int,
    interleaved: c_int,
    eps: f32,
    stream: CuStream,
) -> CuResult;

/// cr-370: Single-pass gated residual + exact FP32 RMSNorm + AdaLN modulation (BF16)
/// (`strassen_fused_blocks.cu`).
pub type FnStrassenFusedResidualRmsNormAdalnBf16 = unsafe extern "C" fn(
    updated_res_out: *mut c_void,
    out: *mut c_void,
    residual: *const c_void,
    x: *const c_void,
    gate: *const c_void,
    weight: *const c_void,
    shift: *const c_void,
    scale: *const c_void,
    rows: i64,
    cols: c_int,
    rows_per_gate: i64,
    rows_per_mod: i64,
    gate_mode: c_int,
    zero_center: c_int,
    eps: f32,
    stream: CuStream,
) -> CuResult;

/// cr-370 (FP8): Single-pass gated residual + exact FP32 RMSNorm + AdaLN + rowwise FP8 E4M3fn
/// quantization + optional BF16 output (`strassen_fused_blocks.cu`).
pub type FnStrassenFusedResidualRmsNormAdalnFp8 = unsafe extern "C" fn(
    updated_res_out: *mut c_void,
    fp8_out: *mut c_void,
    row_scales_out: *mut f32,
    bf16_out_opt: *mut c_void,
    residual: *const c_void,
    x: *const c_void,
    gate: *const c_void,
    weight: *const c_void,
    shift: *const c_void,
    scale: *const c_void,
    rows: i64,
    cols: c_int,
    rows_per_gate: i64,
    rows_per_mod: i64,
    gate_mode: c_int,
    zero_center: c_int,
    eps: f32,
    stream: CuStream,
) -> CuResult;

/// Additional BF16 modulation/RoPE/gating/GELU kernels used by dual-stream
/// video+audio DiTs (`ltx-2-5`) exported by `strassen_elementwise.cu`.
pub type FnStrassenAddTableModBf16 = unsafe extern "C" fn(
    temb: *const c_void,
    table: *const c_void,
    out: *mut c_void,
    frames: i64,
    num_params: c_int,
    dim: c_int,
    broadcast_temb: c_int,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenRmsAdalnModulateBf16 = unsafe extern "C" fn(
    x: *const c_void,
    shift: *const c_void,
    scale: *const c_void,
    out: *mut c_void,
    rows: i64,
    dim: c_int,
    rows_per_frame: i64,
    eps: f32,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenAffineModulateBf16 = unsafe extern "C" fn(
    x: *const c_void,
    shift: *const c_void,
    scale: *const c_void,
    out: *mut c_void,
    rows: i64,
    dim: c_int,
    rows_per_frame: i64,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenRopeSplitPerHeadBf16 = unsafe extern "C" fn(
    q: *mut c_void,
    k: *mut c_void,
    cos_table: *const f32,
    sin_table: *const f32,
    batch: c_int,
    seq: c_int,
    heads: c_int,
    head_dim: c_int,
    q_seq_stride: i64,
    k_seq_stride: i64,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenAttnHeadGateBf16 = unsafe extern "C" fn(
    attn_out: *mut c_void,
    gate_logits: *const c_void,
    tokens: i64,
    heads: c_int,
    head_dim: c_int,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenGeluTanhBf16 = unsafe extern "C" fn(
    x: *const c_void,
    out: *mut c_void,
    count: i64,
    stream: CuStream,
) -> CuResult;

/// Optional LTX-2.5 BF16 kernel bundle resolved from `libstrassen_kernels_sm{arch}.so`.
///
/// Deliberately neither `Clone` nor `Copy` and held privately inside [`KernelSidecarBundle`]
/// so resolved function pointers can never outlive the loaded `Library`.
#[cfg(feature = "cuda")]
pub(crate) struct StrassenLtxOpsBundle {
    pub(crate) add_table_mod_bf16: FnStrassenAddTableModBf16,
    pub(crate) rms_adaln_modulate_bf16: FnStrassenRmsAdalnModulateBf16,
    pub(crate) affine_modulate_bf16: FnStrassenAffineModulateBf16,
    pub(crate) rope_split_per_head_bf16: FnStrassenRopeSplitPerHeadBf16,
    pub(crate) attn_head_gate_bf16: FnStrassenAttnHeadGateBf16,
    pub(crate) gelu_tanh_bf16: FnStrassenGeluTanhBf16,
}

#[cfg(feature = "cuda")]
impl StrassenLtxOpsBundle {
    fn try_from_library(lib: &Library) -> Option<Self> {
        // SAFETY: All symbols match the exact `extern "C"` signatures in `strassen_elementwise.cu`.
        unsafe {
            Some(Self {
                add_table_mod_bf16: *lib
                    .get::<FnStrassenAddTableModBf16>(b"strassen_add_table_mod_bf16\0")
                    .ok()?,
                rms_adaln_modulate_bf16: *lib
                    .get::<FnStrassenRmsAdalnModulateBf16>(b"strassen_rms_adaln_modulate_bf16\0")
                    .ok()?,
                affine_modulate_bf16: *lib
                    .get::<FnStrassenAffineModulateBf16>(b"strassen_affine_modulate_bf16\0")
                    .ok()?,
                rope_split_per_head_bf16: *lib
                    .get::<FnStrassenRopeSplitPerHeadBf16>(b"strassen_rope_split_per_head_bf16\0")
                    .ok()?,
                attn_head_gate_bf16: *lib
                    .get::<FnStrassenAttnHeadGateBf16>(b"strassen_attn_head_gate_bf16\0")
                    .ok()?,
                gelu_tanh_bf16: *lib
                    .get::<FnStrassenGeluTanhBf16>(b"strassen_gelu_tanh_bf16\0")
                    .ok()?,
            })
        }
    }
}

/// Pure CUDA Runtime BF16 Conv2d/GroupNorm/LayerNorm/GEGLU/Upsample/VAE entrypoints exported
/// by `strassen_conv_vae.cu` in `libstrassen_kernels_sm{arch}.so`.
pub type FnStrassenGroupNormBf16 = unsafe extern "C" fn(
    x: *const c_void,
    weight: *const c_void,
    bias: *const c_void,
    out: *mut c_void,
    batch: c_int,
    channels: c_int,
    hw: i64,
    groups: c_int,
    eps: f32,
    apply_silu: c_int,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenIm2ColNchwStripBf16 = unsafe extern "C" fn(
    x: *const c_void,
    col: *mut c_void,
    batch: c_int,
    c_in: c_int,
    h_in: c_int,
    w_in: c_int,
    k_h: c_int,
    k_w: c_int,
    pad_h: c_int,
    pad_w: c_int,
    stride_h: c_int,
    stride_w: c_int,
    h_out_start: c_int,
    strip_h: c_int,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenBiasNhwcToNchwStripBf16 = unsafe extern "C" fn(
    src_nhwc: *const c_void,
    bias: *const c_void,
    dst_nchw: *mut c_void,
    batch: c_int,
    c_out: c_int,
    h_out: c_int,
    w_out: c_int,
    h_out_start: c_int,
    strip_h: c_int,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenLayoutPermuteBf16 = unsafe extern "C" fn(
    src: *const c_void,
    dst: *mut c_void,
    batch: c_int,
    channels: c_int,
    hw: i64,
    stream: CuStream,
) -> CuResult;

/// In-place NCHW channel-broadcast bias add: `y[b, c, hw] += bias[c]`.
pub type FnStrassenAddNchwBiasBf16 = unsafe extern "C" fn(
    y: *mut c_void,
    bias: *const c_void,
    batch: c_int,
    channels: c_int,
    hw: i64,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenLayerNormAffineBf16 = unsafe extern "C" fn(
    x: *const c_void,
    weight: *const c_void,
    bias: *const c_void,
    out: *mut c_void,
    rows: i64,
    dim: c_int,
    eps: f32,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenGegluBf16 = unsafe extern "C" fn(
    proj: *const c_void,
    out: *mut c_void,
    rows: i64,
    inner_dim: c_int,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenBroadcastTimeEmbAddBf16 = unsafe extern "C" fn(
    x: *mut c_void,
    temb: *const c_void,
    batch: c_int,
    channels: c_int,
    hw: i64,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenUpsampleNearest2xBf16 = unsafe extern "C" fn(
    src: *const c_void,
    dst: *mut c_void,
    batch: c_int,
    channels: c_int,
    h_in: c_int,
    w_in: c_int,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenChannelConcatBf16 = unsafe extern "C" fn(
    a: *const c_void,
    b: *const c_void,
    out: *mut c_void,
    batch: c_int,
    c_a: c_int,
    c_b: c_int,
    hw: i64,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenAddResidualBf16 = unsafe extern "C" fn(
    dst: *mut c_void,
    a: *const c_void,
    b: *const c_void,
    count: i64,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenScaleBf16 = unsafe extern "C" fn(
    src: *const c_void,
    dst: *mut c_void,
    scale: f32,
    count: i64,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenCfgBlendBf16 = unsafe extern "C" fn(
    uncond: *const c_void,
    cond: *const c_void,
    out: *mut c_void,
    guidance: f32,
    count: i64,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenFlashSdpaHd512Bf16 = unsafe extern "C" fn(
    q: *const c_void,
    k: *const c_void,
    v: *const c_void,
    out: *mut c_void,
    batch: c_int,
    heads: c_int,
    seq_q: c_int,
    seq_k: c_int,
    head_dim: c_int,
    scale: f32,
    stream: CuStream,
) -> CuResult;

pub type FnStrassenFlux2UnpatchifyBnBf16 = unsafe extern "C" fn(
    tokens_bf16: *const c_void,
    running_mean_f32: *const f32,
    running_var_f32: *const f32,
    out_nchw_bf16: *mut c_void,
    rows: c_int,
    cols: c_int,
    z_channels: c_int,
    bn_eps: f32,
    stream: CuStream,
) -> CuResult;

/// Strict-FP32 affine LayerNorm: `out = ((x - mean) / sqrt(var + eps)) * weight + bias`.
pub type FnStrassenLayerNormAffineF32 = unsafe extern "C" fn(
    x: *const c_void,
    weight: *const c_void,
    bias: *const c_void,
    out: *mut c_void,
    rows: i64,
    dim: c_int,
    eps: f32,
    stream: CuStream,
) -> CuResult;

/// Strict-FP32 strip-tiled NCHW im2col with arbitrary dilation.
pub type FnStrassenIm2ColNchwStripF32 = unsafe extern "C" fn(
    x: *const c_void,
    col: *mut c_void,
    batch: c_int,
    c_in: c_int,
    h_in: c_int,
    w_in: c_int,
    k_h: c_int,
    k_w: c_int,
    pad_h: c_int,
    pad_w: c_int,
    stride_h: c_int,
    stride_w: c_int,
    dil_h: c_int,
    dil_w: c_int,
    h_out_start: c_int,
    strip_h: c_int,
    stream: CuStream,
) -> CuResult;

/// Strict-FP32 fused bias add + NHWC strip -> NCHW scatter.
pub type FnStrassenBiasNhwcToNchwStripF32 = unsafe extern "C" fn(
    src_nhwc: *const c_void,
    bias: *const c_void,
    dst_nchw: *mut c_void,
    batch: c_int,
    c_out: c_int,
    h_out: c_int,
    w_out: c_int,
    h_out_start: c_int,
    strip_h: c_int,
    stream: CuStream,
) -> CuResult;

/// Direct depthwise 2D convolution (`groups == c_in == c_out`, BF16 or F32).
pub type FnStrassenDepthwiseConv2d = unsafe extern "C" fn(
    x: *const c_void,
    weight: *const c_void,
    bias: *const c_void,
    out: *mut c_void,
    batch: c_int,
    channels: c_int,
    h_in: c_int,
    w_in: c_int,
    k_h: c_int,
    k_w: c_int,
    pad_h: c_int,
    pad_w: c_int,
    stride_h: c_int,
    stride_w: c_int,
    dil_h: c_int,
    dil_w: c_int,
    stream: CuStream,
) -> CuResult;

/// Strip-tiled modulated deformable im2col (`DCNv2`, BF16 or F32).
pub type FnStrassenDeformIm2Col = unsafe extern "C" fn(
    input: *const c_void,
    offset: *const c_void,
    mask: *const c_void,
    col: *mut c_void,
    batch: c_int,
    c_in: c_int,
    h_in: c_int,
    w_in: c_int,
    k_h: c_int,
    k_w: c_int,
    pad_h: c_int,
    pad_w: c_int,
    stride_h: c_int,
    stride_w: c_int,
    dil_h: c_int,
    dil_w: c_int,
    offset_groups: c_int,
    h_out: c_int,
    w_out: c_int,
    h_out_start: c_int,
    strip_h: c_int,
    stream: CuStream,
) -> CuResult;

/// Fused windowed multi-head self-attention with on-the-fly RPB lookup and cyclic shift mask.
pub type FnStrassenWindowAttn = unsafe extern "C" fn(
    qkv: *const c_void,
    rpb_table: *const f32,
    out: *mut c_void,
    b_win: c_int,
    num_heads: c_int,
    head_dim: c_int,
    h_sp: c_int,
    w_sp: c_int,
    hp: c_int,
    wp: c_int,
    shift_h: c_int,
    shift_w: c_int,
    scale: f32,
    stream: CuStream,
) -> CuResult;

/// Fused zero-pad + cyclic roll + window partition (and inverse unpartition + unshift + crop).
pub type FnStrassenWindowPartitionShift = unsafe extern "C" fn(
    src: *const c_void,
    dst: *mut c_void,
    batch: c_int,
    h: c_int,
    w: c_int,
    hp: c_int,
    wp: c_int,
    c: c_int,
    h_sp: c_int,
    w_sp: c_int,
    shift_h: c_int,
    shift_w: c_int,
    stream: CuStream,
) -> CuResult;

/// Unary elementwise op (`0=ReLU, 1=GELU_erf, 2=Sigmoid, 3=TwoSigmoid, 4=LeakyReLU(param)`).
pub type FnStrassenUnary = unsafe extern "C" fn(
    src: *const c_void,
    dst: *mut c_void,
    op: c_int,
    param: f32,
    count: i64,
    stream: CuStream,
) -> CuResult;

/// Eval-mode BatchNorm2d on NCHW `[B, C, H, W]` with FP32 parameters.
pub type FnStrassenBatchNormEvalNchw = unsafe extern "C" fn(
    x: *const c_void,
    weight: *const f32,
    bias: *const f32,
    running_mean: *const f32,
    running_var: *const f32,
    out: *mut c_void,
    batch: c_int,
    channels: c_int,
    hw: i64,
    eps: f32,
    abs_var: c_int,
    stream: CuStream,
) -> CuResult;

/// PyTorch-exact bilinear/bicubic interpolation on NCHW `[B, C, H_in, W_in] -> [B, C, out_h, out_w]`.
pub type FnStrassenBilinearInterpolateNchw = unsafe extern "C" fn(
    src: *const c_void,
    dst: *mut c_void,
    batch: c_int,
    channels: c_int,
    in_h: c_int,
    in_w: c_int,
    out_h: c_int,
    out_w: c_int,
    align_corners: c_int,
    stream: CuStream,
) -> CuResult;

/// Convert NCHW `[B, 3, H, W]` in `[-1, 1]` directly to packed RGB8 `[B, H, W, 3]`.
pub type FnStrassenNchwToRgb8 = unsafe extern "C" fn(
    src: *const c_void,
    dst: *mut c_void,
    batch: c_int,
    hw: i64,
    stream: CuStream,
) -> CuResult;

/// Broadcast spatial gate multiply: `out[b, c, hw] = x[b, c, hw] * gate[b, 0, hw]`.
pub type FnStrassenMulSpatialGateNchw = unsafe extern "C" fn(
    x: *const c_void,
    gate: *const c_void,
    out: *mut c_void,
    batch: c_int,
    channels: c_int,
    hw: i64,
    stream: CuStream,
) -> CuResult;

/// Global average pool `AdaptiveAvgPool2d((1, 1))` on NCHW `[B, C, HW] -> [B, C, 1, 1]`.
pub type FnStrassenAdaptiveAvgPool2d1x1 = unsafe extern "C" fn(
    x: *const c_void,
    out: *mut c_void,
    batch: c_int,
    channels: c_int,
    hw: i64,
    stream: CuStream,
) -> CuResult;

/// Elementwise multiply: `out[i] = a[i] * b[i]`.
pub type FnStrassenMul = unsafe extern "C" fn(
    a: *const c_void,
    b: *const c_void,
    out: *mut c_void,
    count: i64,
    stream: CuStream,
) -> CuResult;

/// Strict-FP32 row-wise L2 normalization (`eps = 1e-12`).
pub type FnStrassenL2NormalizeRowsF32 = unsafe extern "C" fn(
    src: *const c_void,
    dst: *mut c_void,
    rows: i64,
    cols: c_int,
    eps: f32,
    stream: CuStream,
) -> CuResult;

/// Strict-FP32 per-head temperature scaling + row softmax in-place.
pub type FnStrassenScaleSoftmaxRowsF32 = unsafe extern "C" fn(
    x: *mut c_void,
    scales: *const f32,
    batch: c_int,
    num_heads: c_int,
    rows_per_head: c_int,
    cols: c_int,
    stream: CuStream,
) -> CuResult;

/// Strict-FP32 DAT2 AIM dual-gate fusion (`attened_blc * gate_a + conv_nchw * gate_c -> out_blc`).
pub type FnStrassenAimGateFuseF32 = unsafe extern "C" fn(
    attened_blc: *const c_void,
    conv_nchw: *const c_void,
    c_map: *const c_void,
    s_map: *const c_void,
    out_blc: *mut c_void,
    batch: c_int,
    channels: c_int,
    hw: i64,
    swapped: c_int,
    stream: CuStream,
) -> CuResult;

/// Resolved function-pointer table for BF16 Conv2d / GroupNorm / GEGLU / Upsample / VAE
/// kernels compiled from `crates/strassen/csrc/strassen_conv_vae.cu` (plus shared `strassen_add_bias_bf16`
/// exported once from `strassen_elementwise.cu`).
///
/// Deliberately neither `Clone` nor `Copy` and held privately inside [`KernelSidecarBundle`]
/// so resolved function pointers can never outlive the loaded `Library`.
#[cfg(feature = "cuda")]
pub(crate) struct StrassenConvVaeBundle {
    pub(crate) group_norm_bf16: FnStrassenGroupNormBf16,
    pub(crate) im2col_nchw_strip_bf16: FnStrassenIm2ColNchwStripBf16,
    pub(crate) bias_nhwc_to_nchw_strip_bf16: FnStrassenBiasNhwcToNchwStripBf16,
    pub(crate) nchw_to_nhwc_bf16: FnStrassenLayoutPermuteBf16,
    pub(crate) nhwc_to_nchw_bf16: FnStrassenLayoutPermuteBf16,
    pub(crate) add_bias_bf16: FnStrassenAddBiasBf16,
    pub(crate) add_nchw_bias_bf16: Option<FnStrassenAddNchwBiasBf16>,
    pub(crate) layer_norm_affine_bf16: FnStrassenLayerNormAffineBf16,
    pub(crate) geglu_bf16: FnStrassenGegluBf16,
    pub(crate) broadcast_time_emb_add_bf16: FnStrassenBroadcastTimeEmbAddBf16,
    pub(crate) upsample_nearest_2x_bf16: FnStrassenUpsampleNearest2xBf16,
    pub(crate) channel_concat_bf16: FnStrassenChannelConcatBf16,
    pub(crate) add_residual_bf16: FnStrassenAddResidualBf16,
    pub(crate) scale_bf16: FnStrassenScaleBf16,
    pub(crate) cfg_blend_bf16: FnStrassenCfgBlendBf16,
    pub(crate) flash_sdpa_hd512_bf16: FnStrassenFlashSdpaHd512Bf16,
    pub(crate) flux2_unpatchify_bn_bf16: FnStrassenFlux2UnpatchifyBnBf16,
    // Optional vision & strict-FP32 ops (BiRefNet BF16 + DAT2 FP32); graceful degradation on older sidecars.
    pub(crate) add_bias_f32: Option<FnStrassenAddBiasF32>,
    pub(crate) layer_norm_affine_f32: Option<FnStrassenLayerNormAffineF32>,
    pub(crate) im2col_nchw_strip_f32: Option<FnStrassenIm2ColNchwStripF32>,
    pub(crate) bias_nhwc_to_nchw_strip_f32: Option<FnStrassenBiasNhwcToNchwStripF32>,
    pub(crate) depthwise_conv2d_bf16: Option<FnStrassenDepthwiseConv2d>,
    pub(crate) depthwise_conv2d_f32: Option<FnStrassenDepthwiseConv2d>,
    pub(crate) deform_im2col_bf16: Option<FnStrassenDeformIm2Col>,
    pub(crate) deform_im2col_f32: Option<FnStrassenDeformIm2Col>,
    pub(crate) window_attn_bf16: Option<FnStrassenWindowAttn>,
    pub(crate) window_attn_f32: Option<FnStrassenWindowAttn>,
    pub(crate) window_partition_shift_bf16: Option<FnStrassenWindowPartitionShift>,
    pub(crate) window_partition_shift_f32: Option<FnStrassenWindowPartitionShift>,
    pub(crate) window_unpartition_unshift_bf16: Option<FnStrassenWindowPartitionShift>,
    pub(crate) window_unpartition_unshift_f32: Option<FnStrassenWindowPartitionShift>,
    pub(crate) unary_bf16: Option<FnStrassenUnary>,
    pub(crate) unary_f32: Option<FnStrassenUnary>,
    pub(crate) batch_norm_eval_nchw_bf16: Option<FnStrassenBatchNormEvalNchw>,
    pub(crate) batch_norm_eval_nchw_f32: Option<FnStrassenBatchNormEvalNchw>,
    pub(crate) bilinear_interpolate_nchw_bf16: Option<FnStrassenBilinearInterpolateNchw>,
    pub(crate) bilinear_interpolate_nchw_f32: Option<FnStrassenBilinearInterpolateNchw>,
    pub(crate) bicubic_interpolate_nchw_bf16: Option<FnStrassenBilinearInterpolateNchw>,
    pub(crate) bicubic_interpolate_nchw_f32: Option<FnStrassenBilinearInterpolateNchw>,
    pub(crate) nchw_to_rgb8_bf16: Option<FnStrassenNchwToRgb8>,
    pub(crate) nchw_to_rgb8_f32: Option<FnStrassenNchwToRgb8>,
    pub(crate) mul_spatial_gate_nchw_bf16: Option<FnStrassenMulSpatialGateNchw>,
    pub(crate) mul_spatial_gate_nchw_f32: Option<FnStrassenMulSpatialGateNchw>,
    pub(crate) adaptive_avg_pool2d_1x1_bf16: Option<FnStrassenAdaptiveAvgPool2d1x1>,
    pub(crate) adaptive_avg_pool2d_1x1_f32: Option<FnStrassenAdaptiveAvgPool2d1x1>,
    pub(crate) mul_bf16: Option<FnStrassenMul>,
    pub(crate) mul_f32: Option<FnStrassenMul>,
    pub(crate) l2_normalize_rows_f32: Option<FnStrassenL2NormalizeRowsF32>,
    pub(crate) scale_softmax_rows_f32: Option<FnStrassenScaleSoftmaxRowsF32>,
    pub(crate) aim_gate_fuse_f32: Option<FnStrassenAimGateFuseF32>,
    // Optional native FP16 VAE & Conv2d ops (graceful degradation on older sidecars).
    pub(crate) group_norm_f16: Option<FnStrassenGroupNormBf16>,
    pub(crate) im2col_nchw_strip_f16: Option<FnStrassenIm2ColNchwStripBf16>,
    pub(crate) bias_nhwc_to_nchw_strip_f16: Option<FnStrassenBiasNhwcToNchwStripBf16>,
    pub(crate) add_bias_f16: Option<FnStrassenAddBiasBf16>,
    pub(crate) add_nchw_bias_f16: Option<FnStrassenAddNchwBiasBf16>,
    pub(crate) layer_norm_affine_f16: Option<FnStrassenLayerNormAffineBf16>,
    pub(crate) add_residual_f16: Option<FnStrassenAddResidualBf16>,
    pub(crate) scale_f16: Option<FnStrassenScaleBf16>,
    pub(crate) flash_sdpa_hd512_f16: Option<FnStrassenFlashSdpaHd512Bf16>,
    pub(crate) depthwise_conv2d_f16: Option<FnStrassenDepthwiseConv2d>,
    pub(crate) unary_f16: Option<FnStrassenUnary>,
    pub(crate) batch_norm_eval_nchw_f16: Option<FnStrassenBatchNormEvalNchw>,
    pub(crate) bilinear_interpolate_nchw_f16: Option<FnStrassenBilinearInterpolateNchw>,
    pub(crate) bicubic_interpolate_nchw_f16: Option<FnStrassenBilinearInterpolateNchw>,
    pub(crate) nchw_to_rgb8_f16: Option<FnStrassenNchwToRgb8>,
    pub(crate) mul_spatial_gate_nchw_f16: Option<FnStrassenMulSpatialGateNchw>,
    pub(crate) adaptive_avg_pool2d_1x1_f16: Option<FnStrassenAdaptiveAvgPool2d1x1>,
    pub(crate) mul_f16: Option<FnStrassenMul>,
}

#[cfg(feature = "cuda")]
impl StrassenConvVaeBundle {
    fn try_from_library(lib: &Library) -> Option<Self> {
        // SAFETY: All symbols match the exact `extern "C"` signatures in `strassen_conv_vae.cu`
        // and `strassen_elementwise.cu`.
        unsafe {
            Some(Self {
                group_norm_bf16: *lib
                    .get::<FnStrassenGroupNormBf16>(b"strassen_group_norm_bf16\0")
                    .ok()?,
                im2col_nchw_strip_bf16: *lib
                    .get::<FnStrassenIm2ColNchwStripBf16>(b"strassen_im2col_nchw_strip_bf16\0")
                    .ok()?,
                bias_nhwc_to_nchw_strip_bf16: *lib
                    .get::<FnStrassenBiasNhwcToNchwStripBf16>(b"strassen_bias_nhwc_to_nchw_strip_bf16\0")
                    .ok()?,
                nchw_to_nhwc_bf16: *lib
                    .get::<FnStrassenLayoutPermuteBf16>(b"strassen_nchw_to_nhwc_bf16\0")
                    .ok()?,
                nhwc_to_nchw_bf16: *lib
                    .get::<FnStrassenLayoutPermuteBf16>(b"strassen_nhwc_to_nchw_bf16\0")
                    .ok()?,
                add_bias_bf16: *lib
                    .get::<FnStrassenAddBiasBf16>(b"strassen_add_bias_bf16\0")
                    .ok()?,
                add_nchw_bias_bf16: lib
                    .get::<FnStrassenAddNchwBiasBf16>(b"strassen_add_nchw_bias_bf16\0")
                    .ok()
                    .map(|s| *s),
                layer_norm_affine_bf16: *lib
                    .get::<FnStrassenLayerNormAffineBf16>(b"strassen_layer_norm_affine_bf16\0")
                    .ok()?,
                geglu_bf16: *lib.get::<FnStrassenGegluBf16>(b"strassen_geglu_bf16\0").ok()?,
                broadcast_time_emb_add_bf16: *lib
                    .get::<FnStrassenBroadcastTimeEmbAddBf16>(b"strassen_broadcast_time_emb_add_bf16\0")
                    .ok()?,
                upsample_nearest_2x_bf16: *lib
                    .get::<FnStrassenUpsampleNearest2xBf16>(b"strassen_upsample_nearest_2x_bf16\0")
                    .ok()?,
                channel_concat_bf16: *lib
                    .get::<FnStrassenChannelConcatBf16>(b"strassen_channel_concat_bf16\0")
                    .ok()?,
                add_residual_bf16: *lib
                    .get::<FnStrassenAddResidualBf16>(b"strassen_add_residual_bf16\0")
                    .ok()?,
                scale_bf16: *lib.get::<FnStrassenScaleBf16>(b"strassen_scale_bf16\0").ok()?,
                cfg_blend_bf16: *lib
                    .get::<FnStrassenCfgBlendBf16>(b"strassen_cfg_blend_bf16\0")
                    .ok()?,
                flash_sdpa_hd512_bf16: *lib
                    .get::<FnStrassenFlashSdpaHd512Bf16>(b"strassen_flash_sdpa_hd512_bf16\0")
                    .ok()?,
                flux2_unpatchify_bn_bf16: *lib
                    .get::<FnStrassenFlux2UnpatchifyBnBf16>(b"strassen_flux2_unpatchify_bn_bf16\0")
                    .ok()?,
                add_bias_f32: lib
                    .get::<FnStrassenAddBiasF32>(b"strassen_add_bias_f32\0")
                    .ok()
                    .map(|s| *s),
                layer_norm_affine_f32: lib
                    .get::<FnStrassenLayerNormAffineF32>(b"strassen_layer_norm_affine_f32\0")
                    .ok()
                    .map(|s| *s),
                im2col_nchw_strip_f32: lib
                    .get::<FnStrassenIm2ColNchwStripF32>(b"strassen_im2col_nchw_strip_f32\0")
                    .ok()
                    .map(|s| *s),
                bias_nhwc_to_nchw_strip_f32: lib
                    .get::<FnStrassenBiasNhwcToNchwStripF32>(b"strassen_bias_nhwc_to_nchw_strip_f32\0")
                    .ok()
                    .map(|s| *s),
                depthwise_conv2d_bf16: lib
                    .get::<FnStrassenDepthwiseConv2d>(b"strassen_depthwise_conv2d_bf16\0")
                    .ok()
                    .map(|s| *s),
                depthwise_conv2d_f32: lib
                    .get::<FnStrassenDepthwiseConv2d>(b"strassen_depthwise_conv2d_f32\0")
                    .ok()
                    .map(|s| *s),
                deform_im2col_bf16: lib
                    .get::<FnStrassenDeformIm2Col>(b"strassen_deform_im2col_bf16\0")
                    .ok()
                    .map(|s| *s),
                deform_im2col_f32: lib
                    .get::<FnStrassenDeformIm2Col>(b"strassen_deform_im2col_f32\0")
                    .ok()
                    .map(|s| *s),
                window_attn_bf16: lib
                    .get::<FnStrassenWindowAttn>(b"strassen_window_attn_bf16\0")
                    .ok()
                    .map(|s| *s),
                window_attn_f32: lib
                    .get::<FnStrassenWindowAttn>(b"strassen_window_attn_f32\0")
                    .ok()
                    .map(|s| *s),
                window_partition_shift_bf16: lib
                    .get::<FnStrassenWindowPartitionShift>(b"strassen_window_partition_shift_bf16\0")
                    .ok()
                    .map(|s| *s),
                window_partition_shift_f32: lib
                    .get::<FnStrassenWindowPartitionShift>(b"strassen_window_partition_shift_f32\0")
                    .ok()
                    .map(|s| *s),
                window_unpartition_unshift_bf16: lib
                    .get::<FnStrassenWindowPartitionShift>(
                        b"strassen_window_unpartition_unshift_bf16\0",
                    )
                    .ok()
                    .map(|s| *s),
                window_unpartition_unshift_f32: lib
                    .get::<FnStrassenWindowPartitionShift>(
                        b"strassen_window_unpartition_unshift_f32\0",
                    )
                    .ok()
                    .map(|s| *s),
                unary_bf16: lib
                    .get::<FnStrassenUnary>(b"strassen_unary_bf16\0")
                    .ok()
                    .map(|s| *s),
                unary_f32: lib
                    .get::<FnStrassenUnary>(b"strassen_unary_f32\0")
                    .ok()
                    .map(|s| *s),
                batch_norm_eval_nchw_bf16: lib
                    .get::<FnStrassenBatchNormEvalNchw>(b"strassen_batch_norm_eval_nchw_bf16\0")
                    .ok()
                    .map(|s| *s),
                batch_norm_eval_nchw_f32: lib
                    .get::<FnStrassenBatchNormEvalNchw>(b"strassen_batch_norm_eval_nchw_f32\0")
                    .ok()
                    .map(|s| *s),
                bilinear_interpolate_nchw_bf16: lib
                    .get::<FnStrassenBilinearInterpolateNchw>(
                        b"strassen_bilinear_interpolate_nchw_bf16\0",
                    )
                    .ok()
                    .map(|s| *s),
                bilinear_interpolate_nchw_f32: lib
                    .get::<FnStrassenBilinearInterpolateNchw>(
                        b"strassen_bilinear_interpolate_nchw_f32\0",
                    )
                    .ok()
                    .map(|s| *s),
                bicubic_interpolate_nchw_bf16: lib
                    .get::<FnStrassenBilinearInterpolateNchw>(
                        b"strassen_bicubic_interpolate_nchw_bf16\0",
                    )
                    .ok()
                    .map(|s| *s),
                bicubic_interpolate_nchw_f32: lib
                    .get::<FnStrassenBilinearInterpolateNchw>(
                        b"strassen_bicubic_interpolate_nchw_f32\0",
                    )
                    .ok()
                    .map(|s| *s),
                nchw_to_rgb8_bf16: lib
                    .get::<FnStrassenNchwToRgb8>(b"strassen_nchw_to_rgb8_bf16\0")
                    .ok()
                    .map(|s| *s),
                nchw_to_rgb8_f32: lib
                    .get::<FnStrassenNchwToRgb8>(b"strassen_nchw_to_rgb8_f32\0")
                    .ok()
                    .map(|s| *s),
                mul_spatial_gate_nchw_bf16: lib
                    .get::<FnStrassenMulSpatialGateNchw>(b"strassen_mul_spatial_gate_nchw_bf16\0")
                    .ok()
                    .map(|s| *s),
                mul_spatial_gate_nchw_f32: lib
                    .get::<FnStrassenMulSpatialGateNchw>(b"strassen_mul_spatial_gate_nchw_f32\0")
                    .ok()
                    .map(|s| *s),
                adaptive_avg_pool2d_1x1_bf16: lib
                    .get::<FnStrassenAdaptiveAvgPool2d1x1>(
                        b"strassen_adaptive_avg_pool2d_1x1_bf16\0",
                    )
                    .ok()
                    .map(|s| *s),
                adaptive_avg_pool2d_1x1_f32: lib
                    .get::<FnStrassenAdaptiveAvgPool2d1x1>(
                        b"strassen_adaptive_avg_pool2d_1x1_f32\0",
                    )
                    .ok()
                    .map(|s| *s),
                mul_bf16: lib
                    .get::<FnStrassenMul>(b"strassen_mul_bf16\0")
                    .ok()
                    .map(|s| *s),
                mul_f32: lib
                    .get::<FnStrassenMul>(b"strassen_mul_f32\0")
                    .ok()
                    .map(|s| *s),
                l2_normalize_rows_f32: lib
                    .get::<FnStrassenL2NormalizeRowsF32>(b"strassen_l2_normalize_rows_f32\0")
                    .ok()
                    .map(|s| *s),
                scale_softmax_rows_f32: lib
                    .get::<FnStrassenScaleSoftmaxRowsF32>(b"strassen_scale_softmax_rows_f32\0")
                    .ok()
                    .map(|s| *s),
                aim_gate_fuse_f32: lib
                    .get::<FnStrassenAimGateFuseF32>(b"strassen_aim_gate_fuse_f32\0")
                    .ok()
                    .map(|s| *s),
                group_norm_f16: lib
                    .get::<FnStrassenGroupNormBf16>(b"strassen_group_norm_f16\0")
                    .ok()
                    .map(|s| *s),
                im2col_nchw_strip_f16: lib
                    .get::<FnStrassenIm2ColNchwStripBf16>(b"strassen_im2col_nchw_strip_f16\0")
                    .ok()
                    .map(|s| *s),
                bias_nhwc_to_nchw_strip_f16: lib
                    .get::<FnStrassenBiasNhwcToNchwStripBf16>(
                        b"strassen_bias_nhwc_to_nchw_strip_f16\0",
                    )
                    .ok()
                    .map(|s| *s),
                add_bias_f16: lib
                    .get::<FnStrassenAddBiasBf16>(b"strassen_add_bias_f16\0")
                    .ok()
                    .map(|s| *s),
                add_nchw_bias_f16: lib
                    .get::<FnStrassenAddNchwBiasBf16>(b"strassen_add_nchw_bias_f16\0")
                    .ok()
                    .map(|s| *s),
                layer_norm_affine_f16: lib
                    .get::<FnStrassenLayerNormAffineBf16>(b"strassen_layer_norm_affine_f16\0")
                    .ok()
                    .map(|s| *s),
                add_residual_f16: lib
                    .get::<FnStrassenAddResidualBf16>(b"strassen_add_residual_f16\0")
                    .ok()
                    .map(|s| *s),
                scale_f16: lib
                    .get::<FnStrassenScaleBf16>(b"strassen_scale_f16\0")
                    .ok()
                    .map(|s| *s),
                flash_sdpa_hd512_f16: lib
                    .get::<FnStrassenFlashSdpaHd512Bf16>(b"strassen_flash_sdpa_hd512_f16\0")
                    .ok()
                    .map(|s| *s),
                depthwise_conv2d_f16: lib
                    .get::<FnStrassenDepthwiseConv2d>(b"strassen_depthwise_conv2d_f16\0")
                    .ok()
                    .map(|s| *s),
                unary_f16: lib
                    .get::<FnStrassenUnary>(b"strassen_unary_f16\0")
                    .ok()
                    .map(|s| *s),
                batch_norm_eval_nchw_f16: lib
                    .get::<FnStrassenBatchNormEvalNchw>(b"strassen_batch_norm_eval_nchw_f16\0")
                    .ok()
                    .map(|s| *s),
                bilinear_interpolate_nchw_f16: lib
                    .get::<FnStrassenBilinearInterpolateNchw>(
                        b"strassen_bilinear_interpolate_nchw_f16\0",
                    )
                    .ok()
                    .map(|s| *s),
                bicubic_interpolate_nchw_f16: lib
                    .get::<FnStrassenBilinearInterpolateNchw>(
                        b"strassen_bicubic_interpolate_nchw_f16\0",
                    )
                    .ok()
                    .map(|s| *s),
                nchw_to_rgb8_f16: lib
                    .get::<FnStrassenNchwToRgb8>(b"strassen_nchw_to_rgb8_f16\0")
                    .ok()
                    .map(|s| *s),
                mul_spatial_gate_nchw_f16: lib
                    .get::<FnStrassenMulSpatialGateNchw>(b"strassen_mul_spatial_gate_nchw_f16\0")
                    .ok()
                    .map(|s| *s),
                adaptive_avg_pool2d_1x1_f16: lib
                    .get::<FnStrassenAdaptiveAvgPool2d1x1>(
                        b"strassen_adaptive_avg_pool2d_1x1_f16\0",
                    )
                    .ok()
                    .map(|s| *s),
                mul_f16: lib
                    .get::<FnStrassenMul>(b"strassen_mul_f16\0")
                    .ok()
                    .map(|s| *s),
            })
        }
    }
}

/// Resolved function-pointer table for the BF16 elementwise / norm / RoPE / SDPA / Euler
/// kernels compiled from `crates/strassen/csrc/strassen_elementwise.cu`.
///
/// Deliberately neither `Clone` nor `Copy` and held privately inside [`KernelSidecarBundle`]
/// so resolved function pointers can never outlive the loaded `Library`.
#[cfg(feature = "cuda")]
pub(crate) struct StrassenElementwiseBundle {
    pub(crate) rms_norm_bf16: FnStrassenRmsNormBf16,
    pub(crate) qk_rms_norm_bf16: FnStrassenQkRmsNormBf16,
    pub(crate) adaln_modulate_bf16: FnStrassenAdalnModulateBf16,
    pub(crate) gated_residual_bf16: FnStrassenGatedResidualBf16,
    pub(crate) silu_bf16: FnStrassenSiluBf16,
    pub(crate) silu_mul_bf16: FnStrassenSiluMulBf16,
    pub(crate) rope_4d_bf16: FnStrassenRope4dBf16,
    pub(crate) flash_sdpa_bf16: FnStrassenFlashSdpaBf16,
    pub(crate) flash_sdpa_bf16_scalar: Option<FnStrassenFlashSdpaBf16>,
    /// Optional consumer GeForce FP16-accum FlashAttention-2 (`attn/flash_sdpa_fp16acc.cu`).
    pub(crate) flash_sdpa_bf16_fp16acc: Option<FnStrassenFlashSdpaBf16>,
    pub(crate) euler_step_bf16: FnStrassenEulerStepBf16,
    pub(crate) add_bias_bf16: Option<FnStrassenAddBiasBf16>,
    // Optional xs-234 Slice 1 single-pass fused pre/post epilogue kernels (graceful fallback if absent).
    pub(crate) fused_adaln_rmsnorm_bf16: Option<FnStrassenFusedAdalnRmsNormBf16>,
    pub(crate) fused_adaln_layernorm_bf16: Option<FnStrassenFusedAdalnLayerNormBf16>,
    // Optional `comfy-kitchen v0.2.44` `ops/adaln.cu` fused LayerNorm/RMSNorm AdaLN (#349).
    pub(crate) ck_adaln_bf16: Option<FnStrassenCkAdalnBf16>,
    pub(crate) ck_rms_adaln_bf16: Option<FnStrassenCkAdalnBf16>,
    pub(crate) fused_gate_residual_bf16: Option<FnStrassenFusedGateResidualBf16>,
    pub(crate) fused_tanh_gate_residual_bf16: Option<FnStrassenFusedTanhGateResidualBf16>,
    pub(crate) fused_qk_rmsnorm_rope_bf16: Option<FnStrassenFusedQkRmsNormRopeBf16>,
    pub(crate) fused_rmsnorm_rope_split_per_head_bf16:
        Option<FnStrassenFusedRmsNormRopeSplitPerHeadBf16>,
    // Optional xs-238 Tier 1/2 BF16 ops (graceful fallback if older sidecar loaded).
    pub(crate) clamp_bf16_inplace: Option<FnStrassenClampBf16Inplace>,
    pub(crate) zero_center_rms_norm_bf16: Option<FnStrassenZeroCenterRmsNormBf16>,
    pub(crate) situ_bf16: Option<FnStrassenSituBf16>,
    pub(crate) sigmoid_mul_bf16: Option<FnStrassenSigmoidMulBf16>,
    pub(crate) row_softmax_bf16: Option<FnStrassenRowSoftmaxBf16>,
    // Optional MoE gather/combine & GPU-native routing / Grouped GEMM kernels.
    pub(crate) gather_rows_bf16: Option<FnStrassenGatherRowsBf16>,
    pub(crate) moe_combine_bf16: Option<FnStrassenMoeCombineBf16>,
    pub(crate) moe_route_topk_f32: Option<FnStrassenMoeRouteTopkF32>,
    pub(crate) moe_permute_indices_i32: Option<FnStrassenMoePermuteIndicesI32>,
    pub(crate) moe_grouped_gemm_bf16: Option<FnStrassenMoeGroupedGemmBf16>,
    pub(crate) moe_grouped_gemm_swiglu_bf16: Option<FnStrassenMoeGroupedGemmSwigluBf16>,
    // Optional cr-369 / cr-370 CUDA C++20 fused block kernels (`strassen_fused_blocks.cu`).
    pub(crate) fused_blocks_workspace_bytes: Option<FnStrassenFusedBlocksWorkspaceBytes>,
    pub(crate) fused_qkv_norm_rope_bf16: Option<FnStrassenFusedQkvNormRopeBf16>,
    pub(crate) fused_qkv_norm_rope_quant_int8: Option<FnStrassenFusedQkvNormRopeQuantInt8>,
    pub(crate) fused_residual_rmsnorm_adaln_bf16: Option<FnStrassenFusedResidualRmsNormAdalnBf16>,
    pub(crate) fused_residual_rmsnorm_adaln_fp8: Option<FnStrassenFusedResidualRmsNormAdalnFp8>,
    // Optional native FP16 elementwise / norm / SDPA ops (graceful fallback on older sidecars).
    pub(crate) rms_norm_f16: Option<FnStrassenRmsNormBf16>,
    pub(crate) gated_residual_f16: Option<FnStrassenGatedResidualBf16>,
    pub(crate) silu_f16: Option<FnStrassenSiluBf16>,
    pub(crate) flash_sdpa_f16_scalar: Option<FnStrassenFlashSdpaBf16>,
    pub(crate) add_bias_f16: Option<FnStrassenAddBiasBf16>,
    pub(crate) affine_modulate_f16: Option<FnStrassenAffineModulateBf16>,
    pub(crate) attn_head_gate_f16: Option<FnStrassenAttnHeadGateBf16>,
    pub(crate) fused_adaln_rmsnorm_f16: Option<FnStrassenFusedAdalnRmsNormBf16>,
    pub(crate) fused_adaln_layernorm_f16: Option<FnStrassenFusedAdalnLayerNormBf16>,
    pub(crate) fused_gate_residual_f16: Option<FnStrassenFusedGateResidualBf16>,
    pub(crate) fused_tanh_gate_residual_f16: Option<FnStrassenFusedTanhGateResidualBf16>,
    pub(crate) clamp_f16_inplace: Option<FnStrassenClampBf16Inplace>,
    pub(crate) zero_center_rms_norm_f16: Option<FnStrassenZeroCenterRmsNormBf16>,
    pub(crate) row_softmax_f16: Option<FnStrassenRowSoftmaxBf16>,
}

#[cfg(feature = "cuda")]
impl StrassenElementwiseBundle {
    fn try_from_library(lib: &Library) -> Option<Self> {
        // SAFETY: All symbols match the exact `extern "C"` signatures in `strassen_elementwise.cu`.
        unsafe {
            Some(Self {
                rms_norm_bf16: *lib.get::<FnStrassenRmsNormBf16>(b"strassen_rms_norm_bf16\0").ok()?,
                qk_rms_norm_bf16: *lib
                    .get::<FnStrassenQkRmsNormBf16>(b"strassen_qk_rms_norm_bf16\0")
                    .ok()?,
                adaln_modulate_bf16: *lib
                    .get::<FnStrassenAdalnModulateBf16>(b"strassen_adaln_modulate_bf16\0")
                    .ok()?,
                gated_residual_bf16: *lib
                    .get::<FnStrassenGatedResidualBf16>(b"strassen_gated_residual_bf16\0")
                    .ok()?,
                silu_bf16: *lib.get::<FnStrassenSiluBf16>(b"strassen_silu_bf16\0").ok()?,
                silu_mul_bf16: *lib
                    .get::<FnStrassenSiluMulBf16>(b"strassen_silu_mul_bf16\0")
                    .ok()?,
                rope_4d_bf16: *lib
                    .get::<FnStrassenRope4dBf16>(b"strassen_rope_4d_bf16\0")
                    .ok()?,
                flash_sdpa_bf16: *lib
                    .get::<FnStrassenFlashSdpaBf16>(b"strassen_flash_sdpa_bf16\0")
                    .ok()?,
                flash_sdpa_bf16_scalar: lib
                    .get::<FnStrassenFlashSdpaBf16>(b"strassen_flash_sdpa_bf16_scalar\0")
                    .ok()
                    .map(|s| *s),
                flash_sdpa_bf16_fp16acc: lib
                    .get::<FnStrassenFlashSdpaBf16>(b"strassen_flash_sdpa_bf16_fp16acc\0")
                    .ok()
                    .map(|s| *s),
                euler_step_bf16: *lib
                    .get::<FnStrassenEulerStepBf16>(b"strassen_euler_step_bf16\0")
                    .ok()?,
                add_bias_bf16: lib
                    .get::<FnStrassenAddBiasBf16>(b"strassen_add_bias_bf16\0")
                    .ok()
                    .map(|s| *s),
                fused_adaln_rmsnorm_bf16: lib
                    .get::<FnStrassenFusedAdalnRmsNormBf16>(b"strassen_fused_adaln_rmsnorm_bf16\0")
                    .ok()
                    .map(|s| *s),
                fused_adaln_layernorm_bf16: lib
                    .get::<FnStrassenFusedAdalnLayerNormBf16>(b"strassen_fused_adaln_layernorm_bf16\0")
                    .ok()
                    .map(|s| *s),
                ck_adaln_bf16: lib
                    .get::<FnStrassenCkAdalnBf16>(b"strassen_ck_adaln_bf16\0")
                    .ok()
                    .map(|s| *s),
                ck_rms_adaln_bf16: lib
                    .get::<FnStrassenCkAdalnBf16>(b"strassen_ck_rms_adaln_bf16\0")
                    .ok()
                    .map(|s| *s),
                fused_gate_residual_bf16: lib
                    .get::<FnStrassenFusedGateResidualBf16>(b"strassen_fused_gate_residual_bf16\0")
                    .ok()
                    .map(|s| *s),
                fused_tanh_gate_residual_bf16: lib
                    .get::<FnStrassenFusedTanhGateResidualBf16>(
                        b"strassen_fused_tanh_gate_residual_bf16\0",
                    )
                    .ok()
                    .map(|s| *s),
                fused_qk_rmsnorm_rope_bf16: lib
                    .get::<FnStrassenFusedQkRmsNormRopeBf16>(b"strassen_fused_qk_rmsnorm_rope_bf16\0")
                    .ok()
                    .map(|s| *s),
                fused_rmsnorm_rope_split_per_head_bf16: lib
                    .get::<FnStrassenFusedRmsNormRopeSplitPerHeadBf16>(
                        b"strassen_fused_rmsnorm_rope_split_per_head_bf16\0",
                    )
                    .ok()
                    .map(|s| *s),
                clamp_bf16_inplace: lib
                    .get::<FnStrassenClampBf16Inplace>(b"strassen_clamp_bf16_inplace\0")
                    .ok()
                    .map(|s| *s),
                zero_center_rms_norm_bf16: lib
                    .get::<FnStrassenZeroCenterRmsNormBf16>(b"strassen_zero_center_rms_norm_bf16\0")
                    .ok()
                    .map(|s| *s),
                situ_bf16: lib
                    .get::<FnStrassenSituBf16>(b"strassen_situ_bf16\0")
                    .ok()
                    .map(|s| *s),
                sigmoid_mul_bf16: lib
                    .get::<FnStrassenSigmoidMulBf16>(b"strassen_sigmoid_mul_bf16\0")
                    .ok()
                    .map(|s| *s),
                row_softmax_bf16: lib
                    .get::<FnStrassenRowSoftmaxBf16>(b"strassen_row_softmax_bf16\0")
                    .ok()
                    .map(|s| *s),
                gather_rows_bf16: lib
                    .get::<FnStrassenGatherRowsBf16>(b"strassen_gather_rows_bf16\0")
                    .ok()
                    .map(|s| *s),
                moe_combine_bf16: lib
                    .get::<FnStrassenMoeCombineBf16>(b"strassen_moe_combine_bf16\0")
                    .ok()
                    .map(|s| *s),
                moe_route_topk_f32: lib
                    .get::<FnStrassenMoeRouteTopkF32>(b"strassen_moe_route_topk_f32\0")
                    .ok()
                    .map(|s| *s),
                moe_permute_indices_i32: lib
                    .get::<FnStrassenMoePermuteIndicesI32>(b"strassen_moe_permute_indices_i32\0")
                    .ok()
                    .map(|s| *s),
                moe_grouped_gemm_bf16: lib
                    .get::<FnStrassenMoeGroupedGemmBf16>(b"strassen_moe_grouped_gemm_bf16\0")
                    .ok()
                    .map(|s| *s),
                moe_grouped_gemm_swiglu_bf16: lib
                    .get::<FnStrassenMoeGroupedGemmSwigluBf16>(
                        b"strassen_moe_grouped_gemm_swiglu_bf16\0",
                    )
                    .ok()
                    .map(|s| *s),
                fused_blocks_workspace_bytes: lib
                    .get::<FnStrassenFusedBlocksWorkspaceBytes>(
                        b"strassen_fused_blocks_workspace_bytes\0",
                    )
                    .ok()
                    .map(|s| *s),
                fused_qkv_norm_rope_bf16: lib
                    .get::<FnStrassenFusedQkvNormRopeBf16>(b"strassen_fused_qkv_norm_rope_bf16\0")
                    .ok()
                    .map(|s| *s),
                fused_qkv_norm_rope_quant_int8: lib
                    .get::<FnStrassenFusedQkvNormRopeQuantInt8>(
                        b"strassen_fused_qkv_norm_rope_quant_int8\0",
                    )
                    .ok()
                    .map(|s| *s),
                fused_residual_rmsnorm_adaln_bf16: lib
                    .get::<FnStrassenFusedResidualRmsNormAdalnBf16>(
                        b"strassen_fused_residual_rmsnorm_adaln_bf16\0",
                    )
                    .ok()
                    .map(|s| *s),
                fused_residual_rmsnorm_adaln_fp8: lib
                    .get::<FnStrassenFusedResidualRmsNormAdalnFp8>(
                        b"strassen_fused_residual_rmsnorm_adaln_fp8\0",
                    )
                    .ok()
                    .map(|s| *s),
                rms_norm_f16: lib
                    .get::<FnStrassenRmsNormBf16>(b"strassen_rms_norm_f16\0")
                    .ok()
                    .map(|s| *s),
                gated_residual_f16: lib
                    .get::<FnStrassenGatedResidualBf16>(b"strassen_gated_residual_f16\0")
                    .ok()
                    .map(|s| *s),
                silu_f16: lib
                    .get::<FnStrassenSiluBf16>(b"strassen_silu_f16\0")
                    .ok()
                    .map(|s| *s),
                flash_sdpa_f16_scalar: lib
                    .get::<FnStrassenFlashSdpaBf16>(b"strassen_flash_sdpa_f16_scalar\0")
                    .ok()
                    .map(|s| *s),
                add_bias_f16: lib
                    .get::<FnStrassenAddBiasBf16>(b"strassen_add_bias_f16\0")
                    .ok()
                    .map(|s| *s),
                affine_modulate_f16: lib
                    .get::<FnStrassenAffineModulateBf16>(b"strassen_affine_modulate_f16\0")
                    .ok()
                    .map(|s| *s),
                attn_head_gate_f16: lib
                    .get::<FnStrassenAttnHeadGateBf16>(b"strassen_attn_head_gate_f16\0")
                    .ok()
                    .map(|s| *s),
                fused_adaln_rmsnorm_f16: lib
                    .get::<FnStrassenFusedAdalnRmsNormBf16>(b"strassen_fused_adaln_rmsnorm_f16\0")
                    .ok()
                    .map(|s| *s),
                fused_adaln_layernorm_f16: lib
                    .get::<FnStrassenFusedAdalnLayerNormBf16>(
                        b"strassen_fused_adaln_layernorm_f16\0",
                    )
                    .ok()
                    .map(|s| *s),
                fused_gate_residual_f16: lib
                    .get::<FnStrassenFusedGateResidualBf16>(b"strassen_fused_gate_residual_f16\0")
                    .ok()
                    .map(|s| *s),
                fused_tanh_gate_residual_f16: lib
                    .get::<FnStrassenFusedTanhGateResidualBf16>(
                        b"strassen_fused_tanh_gate_residual_f16\0",
                    )
                    .ok()
                    .map(|s| *s),
                clamp_f16_inplace: lib
                    .get::<FnStrassenClampBf16Inplace>(b"strassen_clamp_f16_inplace\0")
                    .ok()
                    .map(|s| *s),
                zero_center_rms_norm_f16: lib
                    .get::<FnStrassenZeroCenterRmsNormBf16>(b"strassen_zero_center_rms_norm_f16\0")
                    .ok()
                    .map(|s| *s),
                row_softmax_f16: lib
                    .get::<FnStrassenRowSoftmaxBf16>(b"strassen_row_softmax_f16\0")
                    .ok()
                    .map(|s| *s),
            })
        }
    }
}

/// Optional runtime-loaded cuDNN 9 Flash SDPA & NHWC Graph Tensor Core Conv2d function table
/// exported by `crates/strassen/csrc/strassen_cudnn.cu`.
///
/// Deliberately neither `Clone` nor `Copy` and held privately inside [`KernelSidecarBundle`]
/// so resolved function pointers can never outlive the loaded `Library`.
#[cfg(feature = "cuda")]
pub(crate) struct StrassenCudnnBundle {
    pub(crate) sdpa_available: FnStrassenCudnnAvailable,
    pub(crate) sdpa_prepare: FnStrassenCudnnSdpaPrepare,
    pub(crate) sdpa_bf16: FnStrassenFlashSdpaBf16,
    pub(crate) sdpa_causal_prepare: Option<FnStrassenCudnnSdpaPrepare>,
    pub(crate) sdpa_causal_bf16: Option<FnStrassenFlashSdpaBf16>,
    pub(crate) sdpa_bf16_ex: Option<FnStrassenCudnnSdpaBf16Ex>,
    pub(crate) scratch_generation: Option<FnStrassenCudnnScratchGeneration>,
    pub(crate) release_scratch: Option<FnStrassenCudnnReleaseScratch>,
    pub(crate) set_external_workspace: Option<FnStrassenCudnnSetExternalWorkspace>,
    pub(crate) sdpa_workspace_bytes: Option<FnStrassenCudnnSdpaWorkspaceBytes>,
    pub(crate) conv2d_workspace_bytes: Option<FnStrassenCudnnConv2dWorkspaceBytes>,
    pub(crate) conv2d_available: Option<FnStrassenCudnnAvailable>,
    pub(crate) conv2d_prepare: Option<FnStrassenCudnnConv2dPrepare>,
    pub(crate) conv2d_bf16: Option<FnStrassenCudnnConv2dBf16>,
    pub(crate) conv2d_bf16_ex: Option<FnStrassenCudnnConv2dBf16Ex>,
    pub(crate) conv2d_nhwc_prepare: Option<FnStrassenCudnnConv2dPrepare>,
    pub(crate) conv2d_nhwc_bf16: Option<FnStrassenCudnnConv2dBf16>,
    pub(crate) conv3d_workspace_bytes: Option<FnStrassenCudnnConv3dWorkspaceBytes>,
    pub(crate) conv3d_ndhwc_bf16: Option<FnStrassenCudnnConv3dNdhwc>,
    pub(crate) conv3d_ndhwc_f32: Option<FnStrassenCudnnConv3dNdhwc>,
    pub(crate) conv3d_bf16_ex: Option<FnStrassenCudnnConv3dEx>,
    pub(crate) conv3d_f32_ex: Option<FnStrassenCudnnConv3dEx>,
    // Optional native FP16 cuDNN 9 SDPA, Conv2d, and Conv3d entrypoints.
    pub(crate) sdpa_f16: Option<FnStrassenFlashSdpaBf16>,
    pub(crate) sdpa_causal_f16: Option<FnStrassenFlashSdpaBf16>,
    pub(crate) sdpa_f16_ex: Option<FnStrassenCudnnSdpaBf16Ex>,
    pub(crate) sdpa_f16_workspace_bytes: Option<FnStrassenCudnnSdpaWorkspaceBytes>,
    pub(crate) conv2d_f16_workspace_bytes: Option<FnStrassenCudnnConv2dWorkspaceBytes>,
    pub(crate) conv2d_f16: Option<FnStrassenCudnnConv2dBf16>,
    pub(crate) conv2d_f16_ex: Option<FnStrassenCudnnConv2dBf16Ex>,
    pub(crate) conv2d_nhwc_f16: Option<FnStrassenCudnnConv2dBf16>,
    pub(crate) conv3d_ndhwc_f16: Option<FnStrassenCudnnConv3dNdhwc>,
    pub(crate) conv3d_f16_ex: Option<FnStrassenCudnnConv3dEx>,
}

#[cfg(feature = "cuda")]
impl StrassenCudnnBundle {
    fn try_from_library(lib: &Library) -> Option<Self> {
        // SAFETY: All symbols match the exact `extern "C"` signatures in `strassen_cudnn.cu`.
        unsafe {
            Some(Self {
                sdpa_available: *lib
                    .get::<FnStrassenCudnnAvailable>(b"strassen_cudnn_sdpa_available\0")
                    .ok()?,
                sdpa_prepare: *lib
                    .get::<FnStrassenCudnnSdpaPrepare>(b"strassen_cudnn_sdpa_prepare\0")
                    .ok()?,
                sdpa_bf16: *lib
                    .get::<FnStrassenFlashSdpaBf16>(b"strassen_cudnn_sdpa_bf16\0")
                    .ok()?,
                sdpa_causal_prepare: lib
                    .get::<FnStrassenCudnnSdpaPrepare>(b"strassen_cudnn_sdpa_causal_prepare\0")
                    .ok()
                    .map(|s| *s),
                sdpa_causal_bf16: lib
                    .get::<FnStrassenFlashSdpaBf16>(b"strassen_cudnn_sdpa_causal_bf16\0")
                    .ok()
                    .map(|s| *s),
                sdpa_bf16_ex: lib
                    .get::<FnStrassenCudnnSdpaBf16Ex>(b"strassen_cudnn_sdpa_bf16_ex\0")
                    .ok()
                    .map(|s| *s),
                scratch_generation: lib
                    .get::<FnStrassenCudnnScratchGeneration>(b"strassen_cudnn_scratch_generation\0")
                    .ok()
                    .map(|s| *s),
                release_scratch: lib
                    .get::<FnStrassenCudnnReleaseScratch>(b"strassen_cudnn_release_scratch\0")
                    .ok()
                    .map(|s| *s),
                set_external_workspace: lib
                    .get::<FnStrassenCudnnSetExternalWorkspace>(
                        b"strassen_cudnn_set_external_workspace\0",
                    )
                    .ok()
                    .map(|s| *s),
                sdpa_workspace_bytes: lib
                    .get::<FnStrassenCudnnSdpaWorkspaceBytes>(
                        b"strassen_cudnn_sdpa_workspace_bytes\0",
                    )
                    .ok()
                    .map(|s| *s),
                conv2d_workspace_bytes: lib
                    .get::<FnStrassenCudnnConv2dWorkspaceBytes>(
                        b"strassen_cudnn_conv2d_workspace_bytes\0",
                    )
                    .ok()
                    .map(|s| *s),
                conv2d_available: lib
                    .get::<FnStrassenCudnnAvailable>(b"strassen_cudnn_conv2d_available\0")
                    .ok()
                    .map(|s| *s),
                conv2d_prepare: lib
                    .get::<FnStrassenCudnnConv2dPrepare>(b"strassen_cudnn_conv2d_prepare\0")
                    .ok()
                    .map(|s| *s),
                conv2d_bf16: lib
                    .get::<FnStrassenCudnnConv2dBf16>(b"strassen_cudnn_conv2d_bf16\0")
                    .ok()
                    .map(|s| *s),
                conv2d_bf16_ex: lib
                    .get::<FnStrassenCudnnConv2dBf16Ex>(b"strassen_cudnn_conv2d_bf16_ex\0")
                    .ok()
                    .map(|s| *s),
                conv2d_nhwc_prepare: lib
                    .get::<FnStrassenCudnnConv2dPrepare>(b"strassen_cudnn_conv2d_nhwc_prepare\0")
                    .ok()
                    .map(|s| *s),
                conv2d_nhwc_bf16: lib
                    .get::<FnStrassenCudnnConv2dBf16>(b"strassen_cudnn_conv2d_nhwc_bf16\0")
                    .ok()
                    .map(|s| *s),
                conv3d_workspace_bytes: lib
                    .get::<FnStrassenCudnnConv3dWorkspaceBytes>(
                        b"strassen_cudnn_conv3d_workspace_bytes\0",
                    )
                    .ok()
                    .map(|s| *s),
                conv3d_ndhwc_bf16: lib
                    .get::<FnStrassenCudnnConv3dNdhwc>(b"strassen_cudnn_conv3d_ndhwc_bf16\0")
                    .ok()
                    .map(|s| *s),
                conv3d_ndhwc_f32: lib
                    .get::<FnStrassenCudnnConv3dNdhwc>(b"strassen_cudnn_conv3d_ndhwc_f32\0")
                    .ok()
                    .map(|s| *s),
                conv3d_bf16_ex: lib
                    .get::<FnStrassenCudnnConv3dEx>(b"strassen_cudnn_conv3d_bf16_ex\0")
                    .ok()
                    .map(|s| *s),
                conv3d_f32_ex: lib
                    .get::<FnStrassenCudnnConv3dEx>(b"strassen_cudnn_conv3d_f32_ex\0")
                    .ok()
                    .map(|s| *s),
                sdpa_f16: lib
                    .get::<FnStrassenFlashSdpaBf16>(b"strassen_cudnn_sdpa_f16\0")
                    .ok()
                    .map(|s| *s),
                sdpa_causal_f16: lib
                    .get::<FnStrassenFlashSdpaBf16>(b"strassen_cudnn_sdpa_causal_f16\0")
                    .ok()
                    .map(|s| *s),
                sdpa_f16_ex: lib
                    .get::<FnStrassenCudnnSdpaBf16Ex>(b"strassen_cudnn_sdpa_f16_ex\0")
                    .ok()
                    .map(|s| *s),
                sdpa_f16_workspace_bytes: lib
                    .get::<FnStrassenCudnnSdpaWorkspaceBytes>(
                        b"strassen_cudnn_sdpa_f16_workspace_bytes\0",
                    )
                    .ok()
                    .map(|s| *s),
                conv2d_f16_workspace_bytes: lib
                    .get::<FnStrassenCudnnConv2dWorkspaceBytes>(
                        b"strassen_cudnn_conv2d_f16_workspace_bytes\0",
                    )
                    .ok()
                    .map(|s| *s),
                conv2d_f16: lib
                    .get::<FnStrassenCudnnConv2dBf16>(b"strassen_cudnn_conv2d_f16\0")
                    .ok()
                    .map(|s| *s),
                conv2d_f16_ex: lib
                    .get::<FnStrassenCudnnConv2dBf16Ex>(b"strassen_cudnn_conv2d_f16_ex\0")
                    .ok()
                    .map(|s| *s),
                conv2d_nhwc_f16: lib
                    .get::<FnStrassenCudnnConv2dBf16>(b"strassen_cudnn_conv2d_nhwc_f16\0")
                    .ok()
                    .map(|s| *s),
                conv3d_ndhwc_f16: lib
                    .get::<FnStrassenCudnnConv3dNdhwc>(b"strassen_cudnn_conv3d_ndhwc_f16\0")
                    .ok()
                    .map(|s| *s),
                conv3d_f16_ex: lib
                    .get::<FnStrassenCudnnConv3dEx>(b"strassen_cudnn_conv3d_f16_ex\0")
                    .ok()
                    .map(|s| *s),
            })
        }
    }
}

/// Optional quantized/TMA/SVDQ/Conv8/RMS-RoPE function table resolved from `strassen_cozy_shim.cu`
/// (and `cozy_*` exports) inside `libstrassen_kernels_sm{arch}.so`.
///
/// Deliberately neither `Clone` nor `Copy` and held privately inside [`KernelSidecarBundle`]
/// so resolved function pointers can never outlive the loaded `Library`.
#[cfg(feature = "cuda")]
pub(crate) struct StrassenQuantOpsBundle {
    pub(crate) int8_rotate_quantize: Option<FnCozyInt8RotateQuantize>,
    pub(crate) int8_rotate_quantize_prologue: Option<FnCozyInt8RotateQuantize>,
    pub(crate) int8_mma_sync_gemm: Option<FnCozyInt8MmaSyncGemm>,
    pub(crate) int8_tma_gemm: Option<FnStrassenInt8TmaGemm>,
    pub(crate) int8_gemv: Option<FnCozyInt8Gemv>,
    pub(crate) fp8_quantize: Option<FnCozyFp8Quantize>,
    pub(crate) fp8_gemm: Option<FnStrassenFp8Gemm>,
    pub(crate) cutlass_fp8_gemm_evt_workspace_bytes:
        Option<FnStrassenCutlassFp8GemmEvtWorkspaceBytes>,
    pub(crate) cutlass_fp8_gemm_evt_res_gate_sm120:
        Option<FnStrassenCutlassFp8GemmEvtResGateSm120>,
    pub(crate) svdq_quantize: Option<FnCozySvdqQuantize>,
    pub(crate) svdq_gemm: Option<FnCozySvdqGemm>,
    pub(crate) w4a8_gemm: Option<FnStrassenW4A8Gemm>,
    pub(crate) w4a8_unpack: Option<FnStrassenW4A8Unpack>,
    pub(crate) nvfp4_gemm: Option<FnStrassenNvfp4Gemm>,
    pub(crate) nvfp4_sm100_available: Option<FnStrassenNvfp4Sm100Available>,
    pub(crate) nvfp4_sm100_workspace_bytes: Option<FnStrassenNvfp4Sm100WorkspaceBytes>,
    pub(crate) nvfp4_sm100_swizzled_scale_bytes: Option<FnStrassenNvfp4Sm100SwizzledScaleBytes>,
    pub(crate) nvfp4_sm100_swizzle_scales: Option<FnStrassenNvfp4Sm100SwizzleScales>,
    pub(crate) nvfp4_sm100_gemm: Option<FnStrassenNvfp4Sm100Gemm>,
    pub(crate) lora_bake_fp8_rowwise: Option<FnStrassenLoraBakeFp8Rowwise>,
    pub(crate) lora_bake_int8_convrot: Option<FnStrassenLoraBakeInt8Convrot>,
    pub(crate) lora_bake_nvfp4: Option<FnStrassenLoraBakeNvfp4>,
    pub(crate) lokr_expand_chunk: Option<FnStrassenLokrExpandChunk>,
    pub(crate) conv8: Option<FnStrassenConv8>,
    pub(crate) conv8_quant: Option<FnStrassenConv8Quant>,
    pub(crate) attn4_fwd: Option<FnStrassenAttn4Fwd>,
    // Optional `comfy-kitchen v0.2.44` Wave 2 ops (resolved from `strassen_comfy_kitchen_shim.cu`).
    pub(crate) ck_int8_gemm: Option<FnStrassenCkInt8Gemm>,
    pub(crate) ck_group_norm_pad3d_workspace_bytes: Option<FnStrassenCkGroupNormPad3dWorkspaceBytes>,
    pub(crate) ck_group_norm_stats3d: Option<FnStrassenCkGroupNormStats3d>,
    pub(crate) ck_group_norm_pad3d: Option<FnStrassenCkGroupNormPad3d>,
    pub(crate) ck_cutlass_conv3d_fp16: Option<FnStrassenCkCutlassConv3dFp16>,
}

/// Optional Category B Sol / INT8 attention + `comfy-kitchen` NA3D window attention function table
/// resolved from `crates/strassen/csrc/attn/` and `crates/strassen/csrc/strassen_comfy_kitchen_shim.cu`.
/// All symbols are optional so older sidecars continue loading cleanly.
#[cfg(feature = "cuda")]
pub(crate) struct StrassenAttnSolBundle {
    pub(crate) attn_workspace_bytes: Option<FnStrassenAttnWorkspaceBytes>,
    pub(crate) attn_fwd: Option<FnStrassenAttnFwd>,
    pub(crate) workspace_bytes: Option<FnStrassenAttnSolWorkspaceBytes>,
    pub(crate) int8_dense_bf16: Option<FnStrassenAttnInt8DenseBf16>,
    pub(crate) sol_bf16: Option<FnStrassenAttnSolBf16>,
    pub(crate) na3d: Option<FnStrassenNa3d>,
    pub(crate) window_attention_na3d: Option<FnStrassenWindowAttentionNa3d>,
    pub(crate) ck_sage_workspace_bytes: Option<FnStrassenComfyKitchenSageWorkspaceBytes>,
    pub(crate) ck_sage_int8_bf16: Option<FnStrassenComfyKitchenSageInt8Bf16>,
}

#[cfg(feature = "cuda")]
impl StrassenAttnSolBundle {
    fn from_library(lib: &Library) -> Self {
        // SAFETY: All optional symbols match exact `extern "C"` signatures in
        // `crates/strassen/csrc/attn/strassen_attn.h` and `strassen_comfy_kitchen_shim.cu`.
        unsafe {
            Self {
                attn_workspace_bytes: lib
                    .get::<FnStrassenAttnWorkspaceBytes>(b"strassen_attn_workspace_bytes\0")
                    .ok()
                    .map(|s| *s),
                attn_fwd: lib
                    .get::<FnStrassenAttnFwd>(b"strassen_attn_fwd\0")
                    .ok()
                    .map(|s| *s),
                workspace_bytes: lib
                    .get::<FnStrassenAttnSolWorkspaceBytes>(b"strassen_attn_sol_workspace_bytes\0")
                    .ok()
                    .map(|s| *s),
                int8_dense_bf16: lib
                    .get::<FnStrassenAttnInt8DenseBf16>(b"strassen_attn_int8_dense_bf16\0")
                    .ok()
                    .map(|s| *s),
                sol_bf16: lib
                    .get::<FnStrassenAttnSolBf16>(b"strassen_attn_sol_bf16\0")
                    .ok()
                    .map(|s| *s),
                na3d: lib
                    .get::<FnStrassenNa3d>(b"strassen_na3d\0")
                    .ok()
                    .map(|s| *s),
                window_attention_na3d: lib
                    .get::<FnStrassenWindowAttentionNa3d>(b"strassen_window_attention_na3d\0")
                    .ok()
                    .map(|s| *s),
                ck_sage_workspace_bytes: lib
                    .get::<FnStrassenComfyKitchenSageWorkspaceBytes>(
                        b"strassen_comfy_kitchen_sage_workspace_bytes\0",
                    )
                    .ok()
                    .map(|s| *s),
                ck_sage_int8_bf16: lib
                    .get::<FnStrassenComfyKitchenSageInt8Bf16>(
                        b"strassen_comfy_kitchen_sage_int8_bf16\0",
                    )
                    .ok()
                    .map(|s| *s),
            }
        }
    }
}

#[cfg(feature = "cuda")]
impl StrassenQuantOpsBundle {
    fn from_library(lib: &Library) -> Self {
        // SAFETY: All optional symbol lookups match the exact `extern "C"` signatures exported
        // by `crates/strassen/csrc/strassen_cozy_shim.cu` (and `cozy-runtime/kernels/csrc/`).
        unsafe {
            let int8_rotate_quantize_prologue = lib
                .get::<FnCozyInt8RotateQuantize>(b"strassen_rotate_quantize_prologue\0")
                .ok()
                .map(|s| *s);
            let int8_rotate_quantize = lib
                .get::<FnCozyInt8RotateQuantize>(b"cozy_int8_rotate_quantize\0")
                .ok()
                .map(|s| *s)
                .or(int8_rotate_quantize_prologue);
            let int8_gemv = lib
                .get::<FnCozyInt8Gemv>(b"strassen_int8_gemv\0")
                .ok()
                .map(|s| *s)
                .or_else(|| {
                    lib.get::<FnCozyInt8Gemv>(b"cozy_int8_gemv\0")
                        .ok()
                        .map(|s| *s)
                });
            let fp8_quantize = lib
                .get::<FnCozyFp8Quantize>(b"strassen_fp8_quantize\0")
                .ok()
                .map(|s| *s)
                .or_else(|| {
                    lib.get::<FnCozyFp8Quantize>(b"cozy_fp8_quantize\0")
                        .ok()
                        .map(|s| *s)
                });
            let svdq_quantize = lib
                .get::<FnCozySvdqQuantize>(b"strassen_svdq_quantize\0")
                .ok()
                .map(|s| *s)
                .or_else(|| {
                    lib.get::<FnCozySvdqQuantize>(b"cozy_svdq_quantize\0")
                        .ok()
                        .map(|s| *s)
                });
            let svdq_gemm = lib
                .get::<FnCozySvdqGemm>(b"strassen_svdq_gemm\0")
                .ok()
                .map(|s| *s)
                .or_else(|| {
                    lib.get::<FnCozySvdqGemm>(b"cozy_svdq_gemm\0")
                        .ok()
                        .map(|s| *s)
                });
            let w4a8_gemm = lib
                .get::<FnStrassenW4A8Gemm>(b"strassen_w4a8_gemm\0")
                .ok()
                .map(|s| *s)
                .or_else(|| {
                    lib.get::<FnStrassenW4A8Gemm>(b"cozy_w4a8_gemm\0")
                        .ok()
                        .map(|s| *s)
                });
            let w4a8_unpack = lib
                .get::<FnStrassenW4A8Unpack>(b"strassen_w4a8_unpack\0")
                .ok()
                .map(|s| *s)
                .or_else(|| {
                    lib.get::<FnStrassenW4A8Unpack>(b"cozy_w4a8_unpack\0")
                        .ok()
                        .map(|s| *s)
                });
            let nvfp4_gemm = lib
                .get::<FnStrassenNvfp4Gemm>(b"strassen_nvfp4_gemm\0")
                .ok()
                .map(|s| *s)
                .or_else(|| {
                    lib.get::<FnStrassenNvfp4Gemm>(b"cozy_nvfp4_gemm\0")
                        .ok()
                        .map(|s| *s)
                });
            let conv8 = lib
                .get::<FnStrassenConv8>(b"strassen_conv8\0")
                .ok()
                .map(|s| *s)
                .or_else(|| lib.get::<FnStrassenConv8>(b"cozy_conv8\0").ok().map(|s| *s));
            let conv8_quant = lib
                .get::<FnStrassenConv8Quant>(b"strassen_conv8_quant\0")
                .ok()
                .map(|s| *s)
                .or_else(|| {
                    lib.get::<FnStrassenConv8Quant>(b"cozy_conv8_quant\0")
                        .ok()
                        .map(|s| *s)
                });
            Self {
                int8_rotate_quantize,
                int8_rotate_quantize_prologue,
                int8_mma_sync_gemm: lib
                    .get::<FnCozyInt8MmaSyncGemm>(b"cozy_int8_mma_sync_gemm\0")
                    .ok()
                    .map(|s| *s),
                int8_tma_gemm: lib
                    .get::<FnStrassenInt8TmaGemm>(b"strassen_int8_tma_gemm\0")
                    .ok()
                    .map(|s| *s),
                int8_gemv,
                fp8_quantize,
                fp8_gemm: lib
                    .get::<FnStrassenFp8Gemm>(b"strassen_fp8_gemm\0")
                    .ok()
                    .map(|s| *s),
                cutlass_fp8_gemm_evt_workspace_bytes: lib
                    .get::<FnStrassenCutlassFp8GemmEvtWorkspaceBytes>(
                        b"strassen_cutlass_fp8_gemm_evt_workspace_bytes\0",
                    )
                    .ok()
                    .map(|s| *s),
                cutlass_fp8_gemm_evt_res_gate_sm120: lib
                    .get::<FnStrassenCutlassFp8GemmEvtResGateSm120>(
                        b"strassen_cutlass_fp8_gemm_evt_res_gate_sm120\0",
                    )
                    .ok()
                    .map(|s| *s),
                svdq_quantize,
                svdq_gemm,
                w4a8_gemm,
                w4a8_unpack,
                nvfp4_gemm,
                nvfp4_sm100_available: lib
                    .get::<FnStrassenNvfp4Sm100Available>(b"strassen_nvfp4_sm100_available\0")
                    .ok()
                    .map(|s| *s),
                nvfp4_sm100_workspace_bytes: lib
                    .get::<FnStrassenNvfp4Sm100WorkspaceBytes>(
                        b"strassen_nvfp4_sm100_workspace_bytes\0",
                    )
                    .ok()
                    .map(|s| *s),
                nvfp4_sm100_swizzled_scale_bytes: lib
                    .get::<FnStrassenNvfp4Sm100SwizzledScaleBytes>(
                        b"strassen_nvfp4_sm100_swizzled_scale_bytes\0",
                    )
                    .ok()
                    .map(|s| *s),
                nvfp4_sm100_swizzle_scales: lib
                    .get::<FnStrassenNvfp4Sm100SwizzleScales>(
                        b"strassen_nvfp4_sm100_swizzle_scales\0",
                    )
                    .ok()
                    .map(|s| *s),
                nvfp4_sm100_gemm: lib
                    .get::<FnStrassenNvfp4Sm100Gemm>(b"strassen_nvfp4_sm100_gemm\0")
                    .ok()
                    .map(|s| *s),
                lora_bake_fp8_rowwise: lib
                    .get::<FnStrassenLoraBakeFp8Rowwise>(b"strassen_lora_bake_fp8_rowwise\0")
                    .ok()
                    .map(|s| *s),
                lora_bake_int8_convrot: lib
                    .get::<FnStrassenLoraBakeInt8Convrot>(b"strassen_lora_bake_int8_convrot\0")
                    .ok()
                    .map(|s| *s),
                lora_bake_nvfp4: lib
                    .get::<FnStrassenLoraBakeNvfp4>(b"strassen_lora_bake_nvfp4\0")
                    .ok()
                    .map(|s| *s),
                lokr_expand_chunk: lib
                    .get::<FnStrassenLokrExpandChunk>(b"strassen_lokr_expand_chunk\0")
                    .ok()
                    .map(|s| *s),
                conv8,
                conv8_quant,
                attn4_fwd: lib
                    .get::<FnStrassenAttn4Fwd>(b"strassen_attn4_fwd\0")
                    .ok()
                    .map(|s| *s),
                ck_int8_gemm: lib
                    .get::<FnStrassenCkInt8Gemm>(b"strassen_ck_int8_gemm\0")
                    .ok()
                    .map(|s| *s),
                ck_group_norm_pad3d_workspace_bytes: lib
                    .get::<FnStrassenCkGroupNormPad3dWorkspaceBytes>(
                        b"strassen_ck_group_norm_pad3d_workspace_bytes\0",
                    )
                    .ok()
                    .map(|s| *s),
                ck_group_norm_stats3d: lib
                    .get::<FnStrassenCkGroupNormStats3d>(b"strassen_ck_group_norm_stats3d\0")
                    .ok()
                    .map(|s| *s),
                ck_group_norm_pad3d: lib
                    .get::<FnStrassenCkGroupNormPad3d>(b"strassen_ck_group_norm_pad3d\0")
                    .ok()
                    .map(|s| *s),
                ck_cutlass_conv3d_fp16: lib
                    .get::<FnStrassenCkCutlassConv3dFp16>(b"strassen_ck_cutlass_conv3d_fp16\0")
                    .ok()
                    .map(|s| *s),
            }
        }
    }
}

/// Optional 4-for-1 MiniMax-H3 Video/Image VAE kernel bundle resolved from
/// `crates/strassen/csrc/strassen_vae_3d.cu`.
///
/// Deliberately neither `Clone` nor `Copy` and held privately inside [`KernelSidecarBundle`]
/// so resolved function pointers can never outlive the loaded `Library`.
#[cfg(feature = "cuda")]
pub(crate) struct StrassenVae3dBundle {
    pub(crate) causal_pad3d_bf16_f32: FnStrassenCausalPad3dBf16F32,
    pub(crate) rmsnorm_fp32: FnStrassenRmsNormFp32,
    pub(crate) layerscale_residual_bf16_f32: FnStrassenLayerScaleResidualBf16F32,
    pub(crate) vit_rope_nd_f32_bf16: FnStrassenVitRopeNdF32Bf16,
    // Optional xs-238 ops (resolved when sidecar includes PR-K1 kernels).
    pub(crate) cast_dtype: Option<FnStrassenCastDtype>,
    pub(crate) copy_strided: Option<FnStrassenCopyStrided>,
    pub(crate) conv3d_f32: Option<FnStrassenConv3dF32>,
    pub(crate) conv3d_bf16: Option<FnStrassenConv3dBf16>,
    pub(crate) conv3d_f16: Option<FnStrassenConv3dBf16>,
    pub(crate) layerscale_residual_f16_f32: Option<FnStrassenLayerScaleResidualF16F32>,
    pub(crate) zero_center_rms_norm_f32: Option<FnStrassenZeroCenterRmsNormF32>,
}

#[cfg(feature = "cuda")]
impl StrassenVae3dBundle {
    fn try_from_library(lib: &Library) -> Option<Self> {
        // SAFETY: All symbols match the exact `extern "C"` signatures in `strassen_vae_3d.cu`.
        unsafe {
            Some(Self {
                causal_pad3d_bf16_f32: *lib
                    .get::<FnStrassenCausalPad3dBf16F32>(b"strassen_causal_pad3d_bf16_f32\0")
                    .ok()?,
                rmsnorm_fp32: *lib
                    .get::<FnStrassenRmsNormFp32>(b"strassen_rmsnorm_fp32\0")
                    .ok()?,
                layerscale_residual_bf16_f32: *lib
                    .get::<FnStrassenLayerScaleResidualBf16F32>(
                        b"strassen_layerscale_residual_bf16_f32\0",
                    )
                    .ok()?,
                vit_rope_nd_f32_bf16: *lib
                    .get::<FnStrassenVitRopeNdF32Bf16>(b"strassen_vit_rope_nd_f32_bf16\0")
                    .ok()?,
                cast_dtype: lib
                    .get::<FnStrassenCastDtype>(b"strassen_cast_dtype\0")
                    .ok()
                    .map(|s| *s),
                copy_strided: lib
                    .get::<FnStrassenCopyStrided>(b"strassen_copy_strided\0")
                    .ok()
                    .map(|s| *s),
                conv3d_f32: lib
                    .get::<FnStrassenConv3dF32>(b"strassen_conv3d_f32\0")
                    .ok()
                    .map(|s| *s),
                conv3d_bf16: lib
                    .get::<FnStrassenConv3dBf16>(b"strassen_conv3d_bf16\0")
                    .ok()
                    .map(|s| *s),
                conv3d_f16: lib
                    .get::<FnStrassenConv3dBf16>(b"strassen_conv3d_f16\0")
                    .ok()
                    .map(|s| *s),
                layerscale_residual_f16_f32: lib
                    .get::<FnStrassenLayerScaleResidualF16F32>(
                        b"strassen_layerscale_residual_f16_f32\0",
                    )
                    .ok()
                    .map(|s| *s),
                zero_center_rms_norm_f32: lib
                    .get::<FnStrassenZeroCenterRmsNormF32>(b"strassen_zero_center_rms_norm_f32\0")
                    .ok()
                    .map(|s| *s),
            })
        }
    }
}

/// Optional strict-FP32 Audio VAE / Vocoder kernel bundle resolved from
/// `crates/strassen/csrc/strassen_audio_f32.cu`.
///
/// Deliberately neither `Clone` nor `Copy` and held privately inside [`KernelSidecarBundle`]
/// so resolved function pointers can never outlive the loaded `Library`.
#[cfg(feature = "cuda")]
pub(crate) struct StrassenAudioF32Bundle {
    pub(crate) snake1d_f32: FnStrassenSnake1dF32,
    pub(crate) snake_beta_f32: FnStrassenSnakeBetaF32,
    pub(crate) conv1d_f32: FnStrassenConv1dF32,
    pub(crate) conv_transpose1d_f32: FnStrassenConvTranspose1dF32,
    // Optional xs-238 FP32 elementwise & resampling ops (resolved when sidecar includes PR-K1 kernels).
    pub(crate) add_f32_inplace: Option<FnStrassenAddF32Inplace>,
    pub(crate) scale_f32_inplace: Option<FnStrassenScaleF32Inplace>,
    pub(crate) clamp_f32_inplace: Option<FnStrassenClampF32Inplace>,
    pub(crate) silu_f32: Option<FnStrassenSiluF32>,
    pub(crate) pad_1d_replicate: Option<FnStrassenPad1dReplicate>,
    pub(crate) kaiser_sinc_resample1d_f32: Option<FnStrassenKaiserSincResample1dF32>,
    // Optional cuBLASLt-backed FP32 Conv1d / ConvTranspose1d helpers & F32 bias add.
    pub(crate) im2col_1d_f32: Option<FnStrassenIm2Col1dF32>,
    pub(crate) transpose_add_bias_1d_f32: Option<FnStrassenTransposeAddBias1dF32>,
    pub(crate) transpose_pack_1d_f32: Option<FnStrassenTransposePack1dF32>,
    pub(crate) col2im_1d_f32: Option<FnStrassenCol2Im1dF32>,
    pub(crate) conv1d_depthwise_f32: Option<FnStrassenConv1dDepthwiseF32>,
    pub(crate) add_bias_f32: Option<FnStrassenAddBiasF32>,
    pub(crate) add_nchw_bias_f32: Option<FnStrassenAddNchwBiasF32>,
}

#[cfg(feature = "cuda")]
impl StrassenAudioF32Bundle {
    fn try_from_library(lib: &Library) -> Option<Self> {
        // SAFETY: All symbols match the exact `extern "C"` signatures in `strassen_audio_f32.cu`.
        unsafe {
            Some(Self {
                snake1d_f32: *lib
                    .get::<FnStrassenSnake1dF32>(b"strassen_snake1d_f32\0")
                    .ok()?,
                snake_beta_f32: *lib
                    .get::<FnStrassenSnakeBetaF32>(b"strassen_snake_beta_f32\0")
                    .ok()?,
                conv1d_f32: *lib
                    .get::<FnStrassenConv1dF32>(b"strassen_conv1d_f32\0")
                    .ok()?,
                conv_transpose1d_f32: *lib
                    .get::<FnStrassenConvTranspose1dF32>(b"strassen_conv_transpose1d_f32\0")
                    .ok()?,
                add_f32_inplace: lib
                    .get::<FnStrassenAddF32Inplace>(b"strassen_add_f32_inplace\0")
                    .ok()
                    .map(|s| *s),
                scale_f32_inplace: lib
                    .get::<FnStrassenScaleF32Inplace>(b"strassen_scale_f32_inplace\0")
                    .ok()
                    .map(|s| *s),
                clamp_f32_inplace: lib
                    .get::<FnStrassenClampF32Inplace>(b"strassen_clamp_f32_inplace\0")
                    .ok()
                    .map(|s| *s),
                silu_f32: lib
                    .get::<FnStrassenSiluF32>(b"strassen_silu_f32\0")
                    .ok()
                    .map(|s| *s),
                pad_1d_replicate: lib
                    .get::<FnStrassenPad1dReplicate>(b"strassen_pad_1d_replicate\0")
                    .ok()
                    .map(|s| *s),
                kaiser_sinc_resample1d_f32: lib
                    .get::<FnStrassenKaiserSincResample1dF32>(
                        b"strassen_kaiser_sinc_resample1d_f32\0",
                    )
                    .ok()
                    .map(|s| *s),
                im2col_1d_f32: lib
                    .get::<FnStrassenIm2Col1dF32>(b"strassen_im2col_1d_f32\0")
                    .ok()
                    .map(|s| *s),
                transpose_add_bias_1d_f32: lib
                    .get::<FnStrassenTransposeAddBias1dF32>(b"strassen_transpose_add_bias_1d_f32\0")
                    .ok()
                    .map(|s| *s),
                transpose_pack_1d_f32: lib
                    .get::<FnStrassenTransposePack1dF32>(b"strassen_transpose_pack_1d_f32\0")
                    .ok()
                    .map(|s| *s),
                col2im_1d_f32: lib
                    .get::<FnStrassenCol2Im1dF32>(b"strassen_col2im_1d_f32\0")
                    .ok()
                    .map(|s| *s),
                conv1d_depthwise_f32: lib
                    .get::<FnStrassenConv1dDepthwiseF32>(b"strassen_conv1d_depthwise_f32\0")
                    .ok()
                    .map(|s| *s),
                add_bias_f32: lib
                    .get::<FnStrassenAddBiasF32>(b"strassen_add_bias_f32\0")
                    .ok()
                    .map(|s| *s),
                add_nchw_bias_f32: lib
                    .get::<FnStrassenAddNchwBiasF32>(b"strassen_add_nchw_bias_f32\0")
                    .ok()
                    .map(|s| *s),
            })
        }
    }
}

/// Dynamically loaded handle to a per-SM C-ABI kernel sidecar shared library
/// (`libstrassen_kernels_sm{86,89,90,120}.so`, wrapping `strassen_elementwise.cu`, `strassen_cudnn.cu`,
/// `strassen_conv_vae.cu`, `strassen_vae_3d.cu`, `strassen_audio_f32.cu`, and optional
/// `cozy-runtime/kernels/csrc/` C++ host launchers via thin `extern "C"` shims — zero Python/PyTorch,
/// zero `include_bytes!`).
///
/// All resolved function pointers are kept private and borrowed strictly through `&self`
/// accessors inside `strassen` so no function pointer can ever outlive the backing `Library`.
#[cfg(feature = "cuda")]
pub struct KernelSidecarBundle {
    _lib: Library,
    elementwise: Option<StrassenElementwiseBundle>,
    cudnn: Option<StrassenCudnnBundle>,
    ltx_ops: Option<StrassenLtxOpsBundle>,
    conv_vae: Option<StrassenConvVaeBundle>,
    vae_3d: Option<StrassenVae3dBundle>,
    audio_f32: Option<StrassenAudioF32Bundle>,
    attn_sol: StrassenAttnSolBundle,
    quant: StrassenQuantOpsBundle,
}

/// Validate the required `cozy_kernels_abi_version` symbol reported by a loaded sidecar.
///
/// - Present and matching [`SIDECAR_ABI_VERSION`]: succeeds.
/// - Present and mismatched, or absent: fails closed with [`Error::Kernel`].
#[cfg(any(feature = "cuda", test))]
fn validate_sidecar_abi_version(version: Option<u32>, path: &Path) -> Result<u32> {
    match version {
        Some(v) if v == SIDECAR_ABI_VERSION => Ok(v),
        Some(v) => Err(Error::Kernel(format!(
            "sidecar ABI mismatch for {}: expected v{SIDECAR_ABI_VERSION}, got v{v}",
            path.display()
        ))),
        None => Err(Error::Kernel(format!(
            "sidecar {} is missing required `cozy_kernels_abi_version` export (expected v{SIDECAR_ABI_VERSION})",
            path.display()
        ))),
    }
}

/// Dynamically open a Strassen kernel sidecar library at `path` and validate its
/// `cozy_kernels_abi_version()` export against [`SIDECAR_ABI_VERSION`].
///
/// Fails closed if the library cannot be loaded, lacks the export, or reports a mismatched ABI version.
#[cfg(feature = "cuda")]
pub fn probe_sidecar_abi_version(path: &Path) -> Result<u32> {
    // SAFETY: Loading a staged/installed native Strassen kernel sidecar to probe its
    // no-argument `cozy_kernels_abi_version() -> u32` export.
    let lib = unsafe { Library::new(path) }.map_err(|e| {
        Error::Kernel(format!(
            "failed to load Strassen kernel sidecar {}: {e}",
            path.display()
        ))
    })?;
    // SAFETY: `cozy_kernels_abi_version` takes no arguments and returns a `u32` ABI version.
    let abi_version = unsafe {
        lib.get::<FnCozyKernelsAbiVersion>(b"cozy_kernels_abi_version\0")
            .ok()
            .map(|f| (*f)())
    };
    validate_sidecar_abi_version(abi_version, path)
}

#[cfg(feature = "cuda")]
impl KernelSidecarBundle {
    /// Open a precompiled C-ABI kernel sidecar library built from `strassen_elementwise.cu`,
    /// `strassen_cudnn.cu`, `strassen_conv_vae.cu`, `strassen_vae_3d.cu`, and `strassen_audio_f32.cu`
    /// (plus optional `cozy-runtime/kernels/csrc/` wrappers).
    pub fn load(path: &Path) -> Result<Self> {
        // SAFETY: Loading a user/deployment-supplied native Strassen kernel library.
        let lib = unsafe { Library::new(path) }.map_err(|e| {
            Error::Kernel(format!(
                "failed to load Strassen kernel sidecar {}: {e}",
                path.display()
            ))
        })?;
        // SAFETY: `cozy_kernels_abi_version` takes no arguments and returns a `u32` ABI version.
        let abi_version = unsafe {
            lib.get::<FnCozyKernelsAbiVersion>(b"cozy_kernels_abi_version\0")
                .ok()
                .map(|f| (*f)())
        };
        validate_sidecar_abi_version(abi_version, path)?;
        let elementwise = StrassenElementwiseBundle::try_from_library(&lib);
        let cudnn = StrassenCudnnBundle::try_from_library(&lib);
        let ltx_ops = StrassenLtxOpsBundle::try_from_library(&lib);
        let conv_vae = StrassenConvVaeBundle::try_from_library(&lib);
        let vae_3d = StrassenVae3dBundle::try_from_library(&lib);
        let audio_f32 = StrassenAudioF32Bundle::try_from_library(&lib);
        let attn_sol = StrassenAttnSolBundle::from_library(&lib);
        let quant = StrassenQuantOpsBundle::from_library(&lib);
        Ok(Self {
            _lib: lib,
            elementwise,
            cudnn,
            ltx_ops,
            conv_vae,
            vae_3d,
            audio_f32,
            attn_sol,
            quant,
        })
    }

    /// Auto-discover and open the OS-appropriate per-SM kernel sidecar library for `arch`
    /// (exe directory, `<exe_dir>/../lib/cozy/strassen/`, `/usr/local/lib/cozy/strassen/`,
    /// `~/.cozy/sidecars/v<version>/`, `~/.cozy/runtime/strassen/`).
    pub fn discover_and_load(arch: crate::kernels::SmArch) -> Result<Self> {
        let path = crate::kernels::discover_sidecar_path(arch).ok_or_else(|| {
            let searched: Vec<String> = crate::kernels::sidecar_search_candidates(arch)
                .into_iter()
                .map(|p| p.display().to_string())
                .collect();
            Error::Kernel(format!(
                "could not locate {} (searched: {})",
                arch.sidecar_filename(),
                searched.join(", ")
            ))
        })?;
        Self::load(&path)
    }

    /// Whether the loaded sidecar exports all required BF16 elementwise/norm/RoPE/SDPA/Euler ops.
    #[inline]
    pub fn has_elementwise(&self) -> bool {
        self.elementwise.is_some()
    }

    /// Whether the loaded sidecar exports runtime cuDNN 9 SDPA/Conv2d bindings.
    #[inline]
    pub fn has_cudnn(&self) -> bool {
        self.cudnn.is_some()
    }

    /// Whether the loaded sidecar exports all LTX-2.5 dual-stream BF16 kernel ops.
    #[inline]
    pub fn has_ltx_ops(&self) -> bool {
        self.ltx_ops.is_some()
    }

    /// Whether the loaded sidecar exports all Conv2d/GroupNorm/GEGLU/Upsample/VAE kernel ops.
    #[inline]
    pub fn has_conv_vae(&self) -> bool {
        self.conv_vae.is_some()
    }

    /// Whether the loaded sidecar exports `cozy_int8_rotate_quantize` and `cozy_int8_mma_sync_gemm`.
    #[inline]
    pub fn has_int8_convrot(&self) -> bool {
        self.quant.int8_rotate_quantize.is_some() && self.quant.int8_mma_sync_gemm.is_some()
    }

    /// Whether the loaded sidecar exports FP8 rowwise activation quantization (`strassen_fp8_quantize` / `cozy_fp8_quantize`).
    /// Exported unconditionally on Ada (`sm_89`) and newer so cuBLASLt `OUTER_VEC_32F` FP8 works even when CUTLASS `fp8_gemm` is absent.
    #[inline]
    pub fn has_fp8_quantize(&self) -> bool {
        self.quant.fp8_quantize.is_some()
    }

    /// Whether the loaded sidecar exports FP8 rowwise quantization + GEMM (`strassen_fp8_quantize` + `strassen_fp8_gemm`).
    #[inline]
    pub fn has_fp8_gemm(&self) -> bool {
        self.quant.fp8_quantize.is_some() && self.quant.fp8_gemm.is_some()
    }

    /// Whether the loaded sidecar exports the native CUTLASS 4.x `sm_120a` FP8 GEMM + Fused
    /// Residual/Gate EVT epilogue (`strassen_cutlass_fp8_gemm_evt_res_gate_sm120` +
    /// `strassen_cutlass_fp8_gemm_evt_workspace_bytes`, cr-371).
    #[inline]
    pub fn has_cutlass_fp8_gemm_evt_sm120(&self) -> bool {
        self.quant.cutlass_fp8_gemm_evt_workspace_bytes.is_some()
            && self.quant.cutlass_fp8_gemm_evt_res_gate_sm120.is_some()
    }

    /// Whether the loaded sidecar exports the fused SwiGLU MoE Grouped GEMM
    /// (`strassen_moe_grouped_gemm_swiglu_bf16`, cr-372).
    #[inline]
    pub fn has_moe_grouped_gemm_swiglu(&self) -> bool {
        self.elementwise
            .as_ref()
            .is_some_and(|e| e.moe_grouped_gemm_swiglu_bf16.is_some())
    }

    /// Whether the loaded sidecar exports TMA INT8 GEMM (`strassen_int8_tma_gemm` + rotate quantizer).
    #[inline]
    pub fn has_int8_tma_gemm(&self) -> bool {
        self.quant.int8_rotate_quantize.is_some() && self.quant.int8_tma_gemm.is_some()
    }

    /// Whether the loaded sidecar exports low-batch (`M <= 4`) INT8 GEMV (`strassen_int8_gemv` / `cozy_int8_gemv`).
    #[inline]
    pub fn has_int8_gemv(&self) -> bool {
        self.quant.int8_gemv.is_some()
    }

    /// Whether the loaded sidecar exports Blackwell NVFP4 SVDQuant (`strassen_svdq_quantize` + `strassen_svdq_gemm`).
    #[inline]
    pub fn has_svdq(&self) -> bool {
        self.quant.svdq_quantize.is_some() && self.quant.svdq_gemm.is_some()
    }

    /// Whether the loaded sidecar exports group-16 W4A8 ConvRot-256 (`strassen_w4a8_gemm` + rotate quantizer).
    #[inline]
    pub fn has_w4a8(&self) -> bool {
        self.quant.int8_rotate_quantize.is_some() && self.quant.w4a8_gemm.is_some()
    }

    /// Whether the loaded sidecar exports W4A8-to-INT8 weight unpack (`strassen_w4a8_unpack`).
    #[inline]
    pub fn has_w4a8_unpack(&self) -> bool {
        self.quant.w4a8_unpack.is_some()
    }

    /// Whether the loaded sidecar exports plain block-scaled NVFP4 GEMM (`strassen_nvfp4_gemm`).
    #[inline]
    pub fn has_nvfp4(&self) -> bool {
        self.quant.nvfp4_gemm.is_some()
    }

    /// Whether the loaded sidecar exports the native CUTLASS v4.9.0 `sm_100a`/`sm_103a`
    /// `tcgen05` NVFP4 GEMM symbols (`strassen_nvfp4_sm100_*`).
    #[inline]
    pub fn has_nvfp4_sm100(&self) -> bool {
        self.quant.nvfp4_sm100_workspace_bytes.is_some() && self.quant.nvfp4_sm100_gemm.is_some()
    }

    /// Whether the loaded sidecar exports `strassen_lora_bake_fp8_rowwise`.
    #[inline]
    pub fn has_lora_bake_fp8_rowwise(&self) -> bool {
        self.quant.lora_bake_fp8_rowwise.is_some()
    }

    /// Whether the loaded sidecar exports `strassen_lora_bake_int8_convrot`.
    #[inline]
    pub fn has_lora_bake_int8_convrot(&self) -> bool {
        self.quant.lora_bake_int8_convrot.is_some()
    }

    /// Whether the loaded sidecar exports `strassen_lora_bake_nvfp4`.
    #[inline]
    pub fn has_lora_bake_nvfp4(&self) -> bool {
        self.quant.lora_bake_nvfp4.is_some()
    }

    /// Whether the loaded sidecar exports `strassen_lokr_expand_chunk`.
    #[inline]
    pub fn has_lokr_expand_chunk(&self) -> bool {
        self.quant.lokr_expand_chunk.is_some()
    }

    /// Whether the loaded sidecar exports NDHWC INT8 3D convolution (`strassen_conv8` + `strassen_conv8_quant`).
    #[inline]
    pub fn has_conv8(&self) -> bool {
        self.quant.conv8.is_some() && self.quant.conv8_quant.is_some()
    }

    /// Whether the loaded sidecar exports fused Prologue INT8 rotate-quantize (`strassen_rotate_quantize_prologue`).
    #[inline]
    pub fn has_rotate_prologue(&self) -> bool {
        self.quant.int8_rotate_quantize_prologue.is_some()
    }

    /// Whether the loaded sidecar exports `cozy_int8_gemv`, `cozy_fp8_quantize`, or `cozy_svdq_*`.
    #[inline]
    pub fn has_optional_cozy_extensions(&self) -> (bool, bool, bool) {
        (
            self.has_int8_gemv(),
            self.quant.fp8_quantize.is_some(),
            self.has_svdq(),
        )
    }

    /// Whether the loaded sidecar exports all xs-234 Slice 1 fused pre/post epilogue kernels.
    #[inline]
    pub fn has_fused_epilogues(&self) -> bool {
        self.elementwise.as_ref().is_some_and(|e| {
            e.fused_adaln_rmsnorm_bf16.is_some()
                && e.fused_adaln_layernorm_bf16.is_some()
                && e.fused_gate_residual_bf16.is_some()
                && e.fused_qk_rmsnorm_rope_bf16.is_some()
                && e.fused_rmsnorm_rope_split_per_head_bf16.is_some()
        })
    }

    /// Whether the loaded sidecar exports `strassen_fused_tanh_gate_residual_bf16` (`GateMode::Tanh`).
    #[inline]
    pub fn has_fused_tanh_gate_residual(&self) -> bool {
        self.elementwise
            .as_ref()
            .is_some_and(|e| e.fused_tanh_gate_residual_bf16.is_some())
    }

    /// Whether the loaded sidecar exports the cr-369 / cr-370 fused block kernels
    /// (`strassen_fused_blocks.cu`).
    #[inline]
    pub fn has_fused_blocks(&self) -> bool {
        self.elementwise.as_ref().is_some_and(|e| {
            e.fused_blocks_workspace_bytes.is_some()
                && e.fused_qkv_norm_rope_bf16.is_some()
                && e.fused_qkv_norm_rope_quant_int8.is_some()
                && e.fused_residual_rmsnorm_adaln_bf16.is_some()
                && e.fused_residual_rmsnorm_adaln_fp8.is_some()
        })
    }

    /// Whether the loaded sidecar exports consumer GeForce FP16-accum FlashAttention-2
    /// (`strassen_flash_sdpa_bf16_fp16acc` in `attn/flash_sdpa_fp16acc.cu`).
    #[inline]
    pub fn has_flash_sdpa_bf16_fp16acc(&self) -> bool {
        self.elementwise
            .as_ref()
            .is_some_and(|e| e.flash_sdpa_bf16_fp16acc.is_some())
    }

    /// Whether the loaded sidecar exports all 4-for-1 H3 3D Video/2D ViT VAE kernels (`strassen_vae_3d.cu`).
    #[inline]
    pub fn has_vae_3d(&self) -> bool {
        self.vae_3d.is_some()
    }

    /// Whether the loaded sidecar exports all strict-FP32 Audio VAE / Vocoder kernels (`strassen_audio_f32.cu`).
    #[inline]
    pub fn has_audio_f32(&self) -> bool {
        self.audio_f32.is_some()
    }

    /// Whether the loaded sidecar exports xs-238 `strassen_cast_dtype` (`F32 <-> BF16 <-> FP16`).
    #[inline]
    pub fn has_cast_dtype(&self) -> bool {
        self.vae_3d.as_ref().is_some_and(|v| v.cast_dtype.is_some())
    }

    /// Whether the loaded sidecar exports xs-238 ND strided `strassen_copy_strided`.
    #[inline]
    pub fn has_copy_strided(&self) -> bool {
        self.vae_3d
            .as_ref()
            .is_some_and(|v| v.copy_strided.is_some())
    }

    /// Whether the loaded sidecar exports xs-238 dense FP32 & BF16 `Conv3d` (`strassen_conv3d_{f32,bf16}`).
    #[inline]
    pub fn has_conv3d_dense(&self) -> bool {
        self.vae_3d
            .as_ref()
            .is_some_and(|v| v.conv3d_f32.is_some() && v.conv3d_bf16.is_some())
    }

    /// Whether the loaded sidecar exports xs-238 strict-FP32 elementwise & resampling audio kernels.
    #[inline]
    pub fn has_audio_f32_ew(&self) -> bool {
        self.audio_f32.as_ref().is_some_and(|a| {
            a.add_f32_inplace.is_some()
                && a.scale_f32_inplace.is_some()
                && a.clamp_f32_inplace.is_some()
                && a.silu_f32.is_some()
                && a.pad_1d_replicate.is_some()
                && a.kaiser_sinc_resample1d_f32.is_some()
        })
    }

    /// Whether the loaded sidecar exports xs-238 single-pass zero-center RMSNorm (BF16 & F32).
    #[inline]
    pub fn has_zero_center_rms_norm(&self) -> bool {
        self.elementwise
            .as_ref()
            .is_some_and(|e| e.zero_center_rms_norm_bf16.is_some())
            && self
                .vae_3d
                .as_ref()
                .is_some_and(|v| v.zero_center_rms_norm_f32.is_some())
    }

    /// Whether the loaded sidecar exports xs-238 Tier 1/2 BF16 `clamp`, `situ`, and `sigmoid_mul`.
    #[inline]
    pub fn has_situ_ops(&self) -> bool {
        self.elementwise.as_ref().is_some_and(|e| {
            e.clamp_bf16_inplace.is_some()
                && e.situ_bf16.is_some()
                && e.sigmoid_mul_bf16.is_some()
        })
    }

    /// Whether the loaded sidecar exports cuDNN 9 NHWC Graph Conv2d (`strassen_cudnn_conv2d_nhwc_bf16`).
    #[inline]
    pub fn has_cudnn_conv2d_nhwc(&self) -> bool {
        self.cudnn
            .as_ref()
            .is_some_and(|c| c.conv2d_nhwc_bf16.is_some() && c.conv2d_prepare.is_some())
    }

    /// Whether the loaded sidecar exports native FP16 cuDNN 9 NHWC Graph Conv2d (`strassen_cudnn_conv2d_nhwc_f16`).
    #[inline]
    pub fn has_cudnn_conv2d_nhwc_f16(&self) -> bool {
        self.cudnn
            .as_ref()
            .is_some_and(|c| c.conv2d_nhwc_f16.is_some())
    }

    /// Whether the loaded sidecar exports native cuDNN 9 5D Conv3d (`strassen_cudnn_conv3d_*`).
    #[inline]
    pub fn has_cudnn_conv3d(&self) -> bool {
        self.cudnn.as_ref().is_some_and(|c| {
            c.conv3d_workspace_bytes.is_some()
                && c.conv3d_ndhwc_bf16.is_some()
                && c.conv3d_ndhwc_f32.is_some()
                && c.conv3d_bf16_ex.is_some()
                && c.conv3d_f32_ex.is_some()
        })
    }

    /// Whether the loaded sidecar exports native FP16 cuDNN 9 5D Conv3d (`strassen_cudnn_conv3d_*_f16*`).
    #[inline]
    pub fn has_cudnn_conv3d_f16(&self) -> bool {
        self.cudnn.as_ref().is_some_and(|c| {
            c.conv3d_workspace_bytes.is_some()
                && c.conv3d_ndhwc_f16.is_some()
                && c.conv3d_f16_ex.is_some()
        })
    }

    /// Whether the loaded sidecar exports `strassen_cudnn_scratch_generation`.
    #[inline]
    pub fn has_cudnn_scratch_generation(&self) -> bool {
        self.cudnn
            .as_ref()
            .is_some_and(|c| c.scratch_generation.is_some())
    }

    /// Whether the loaded sidecar exports `strassen_cudnn_release_scratch`.
    #[inline]
    pub fn has_cudnn_release_scratch(&self) -> bool {
        self.cudnn
            .as_ref()
            .is_some_and(|c| c.release_scratch.is_some())
    }

    /// Whether the loaded sidecar exports cuDNN 9 causal SDPA (`strassen_cudnn_sdpa_causal_bf16`).
    #[inline]
    pub fn has_cudnn_sdpa_causal(&self) -> bool {
        self.cudnn
            .as_ref()
            .is_some_and(|c| c.sdpa_causal_bf16.is_some())
    }

    /// Whether the loaded sidecar exports `strassen_row_softmax_bf16`.
    #[inline]
    pub fn has_row_softmax_bf16(&self) -> bool {
        self.elementwise
            .as_ref()
            .is_some_and(|e| e.row_softmax_bf16.is_some())
    }

    /// Whether the loaded sidecar exports `strassen_row_softmax_f16`.
    #[inline]
    pub fn has_row_softmax_f16(&self) -> bool {
        self.elementwise
            .as_ref()
            .is_some_and(|e| e.row_softmax_f16.is_some())
    }

    /// Whether the loaded sidecar exports `strassen_gather_rows_bf16` and `strassen_moe_combine_bf16`.
    #[inline]
    pub fn has_moe_ops(&self) -> bool {
        self.elementwise
            .as_ref()
            .is_some_and(|e| e.gather_rows_bf16.is_some() && e.moe_combine_bf16.is_some())
    }

    /// Whether the loaded sidecar exports unified `strassen_attn_{workspace_bytes,fwd}`
    /// (`crates/strassen/csrc/attn/`).
    #[inline]
    pub fn has_attn_fwd(&self) -> bool {
        self.attn_sol.attn_workspace_bytes.is_some() && self.attn_sol.attn_fwd.is_some()
    }

    /// Whether the loaded sidecar exports Category B Sol block-sparse attention (`crates/strassen/csrc/attn/`).
    #[inline]
    pub fn has_sol_attn(&self) -> bool {
        self.has_attn_fwd()
            || (self.attn_sol.workspace_bytes.is_some() && self.attn_sol.sol_bf16.is_some())
    }

    /// Whether the loaded sidecar exports Category B dense INT8 attention (`crates/strassen/csrc/attn/`).
    #[inline]
    pub fn has_int8_attn(&self) -> bool {
        self.has_attn_fwd()
            || (self.attn_sol.workspace_bytes.is_some() && self.attn_sol.int8_dense_bf16.is_some())
    }

    /// Whether the loaded sidecar exports `comfy-kitchen` SageAttention INT8 dense compact-GQA symbols
    /// (`strassen_comfy_kitchen_sage_{workspace_bytes,int8_bf16}`).
    #[inline]
    pub fn has_ck_sage_int8_attn(&self) -> bool {
        self.attn_sol.ck_sage_workspace_bytes.is_some()
            && self.attn_sol.ck_sage_int8_bf16.is_some()
    }

    /// Whether the loaded sidecar exports optional `strassen_attn4_fwd` (`sm_80`/`sm_86`/`sm_89`).
    #[inline]
    pub fn has_attn4(&self) -> bool {
        self.quant.attn4_fwd.is_some()
    }

    /// Borrow the optional Category B Sol/INT8 attention function table tied to `&self`.
    #[inline]
    pub(crate) fn attn_sol(&self) -> &StrassenAttnSolBundle {
        &self.attn_sol
    }

    /// Borrow the required BF16 elementwise/norm/RoPE/SDPA/Euler function table tied to `&self`.
    pub(crate) fn require_elementwise(&self) -> Result<&StrassenElementwiseBundle> {
        self.elementwise.as_ref().ok_or_else(|| {
            Error::Kernel(
                "loaded sidecar library is missing required strassen_*_bf16 symbols; rebuild with crates/strassen/scripts/build_sidecar.sh"
                    .into(),
            )
        })
    }

    /// Borrow the optional 4-for-1 H3 3D Video/2D ViT VAE function table tied to `&self`.
    pub(crate) fn require_vae_3d(&self) -> Result<&StrassenVae3dBundle> {
        self.vae_3d.as_ref().ok_or_else(|| {
            Error::Kernel(
                "loaded sidecar library is missing strassen_vae_3d symbols; rebuild with crates/strassen/scripts/build_sidecar.sh"
                    .into(),
            )
        })
    }

    /// Borrow the optional strict-FP32 Audio VAE / Vocoder function table tied to `&self`.
    #[inline]
    pub(crate) fn audio_f32(&self) -> Option<&StrassenAudioF32Bundle> {
        self.audio_f32.as_ref()
    }

    /// Borrow the optional strict-FP32 Audio VAE / Vocoder function table tied to `&self`.
    pub(crate) fn require_audio_f32(&self) -> Result<&StrassenAudioF32Bundle> {
        self.audio_f32.as_ref().ok_or_else(|| {
            Error::Kernel(
                "loaded sidecar library is missing strassen_audio_f32 symbols; rebuild with crates/strassen/scripts/build_sidecar.sh"
                    .into(),
            )
        })
    }

    /// Borrow the optional cuDNN 9 function table tied to `&self`.
    #[inline]
    pub(crate) fn cudnn(&self) -> Option<&StrassenCudnnBundle> {
        self.cudnn.as_ref()
    }

    /// Borrow the LTX-2.5 dual-stream BF16 kernel bundle tied to `&self`.
    pub(crate) fn require_ltx_ops(&self) -> Result<&StrassenLtxOpsBundle> {
        self.ltx_ops.as_ref().ok_or_else(|| {
            Error::Kernel(
                "loaded sidecar library is missing LTX-2.5 strassen_*_bf16 symbols; rebuild with crates/strassen/scripts/build_sidecar.sh"
                    .into(),
            )
        })
    }

    /// Borrow the required BF16 Conv2d/GroupNorm/LayerNorm/GEGLU/Upsample/VAE function table tied to `&self`.
    pub(crate) fn require_conv_vae(&self) -> Result<&StrassenConvVaeBundle> {
        self.conv_vae.as_ref().ok_or_else(|| {
            Error::Kernel(
                "loaded sidecar library is missing required strassen_conv_vae symbols; rebuild with crates/strassen/scripts/build_sidecar.sh"
                    .into(),
            )
        })
    }

    /// Borrow the optional quantized/TMA/SVDQ/Conv8/RMS-RoPE function table tied to `&self`.
    #[inline]
    pub(crate) fn quant(&self) -> &StrassenQuantOpsBundle {
        &self.quant
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    fn xs234_abi_fn_pointer_types_are_pointer_sized() {
        assert_eq!(size_of::<FnStrassenFusedAdalnRmsNormBf16>(), size_of::<usize>());
        assert_eq!(
            size_of::<FnStrassenFusedAdalnLayerNormBf16>(),
            size_of::<usize>()
        );
        assert_eq!(size_of::<FnStrassenFusedGateResidualBf16>(), size_of::<usize>());
        assert_eq!(
            size_of::<FnStrassenFusedTanhGateResidualBf16>(),
            size_of::<usize>()
        );
        assert_eq!(size_of::<FnStrassenCausalPad3dBf16F32>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenRmsNormFp32>(), size_of::<usize>());
        assert_eq!(
            size_of::<FnStrassenLayerScaleResidualBf16F32>(),
            size_of::<usize>()
        );
        assert_eq!(size_of::<FnStrassenVitRopeNdF32Bf16>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenSnake1dF32>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenSnakeBetaF32>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenConv1dF32>(), size_of::<usize>());
        assert_eq!(
            size_of::<FnStrassenConvTranspose1dF32>(),
            size_of::<usize>()
        );
        assert_eq!(
            size_of::<FnStrassenFusedQkRmsNormRopeBf16>(),
            size_of::<usize>()
        );
        assert_eq!(
            size_of::<FnStrassenFusedRmsNormRopeSplitPerHeadBf16>(),
            size_of::<usize>()
        );
        assert_eq!(size_of::<FnStrassenCudnnConv2dPrepare>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenCudnnConv2dBf16>(), size_of::<usize>());
        assert_eq!(
            size_of::<FnStrassenCudnnConv3dWorkspaceBytes>(),
            size_of::<usize>()
        );
        assert_eq!(size_of::<FnStrassenCudnnConv3dNdhwc>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenCudnnConv3dEx>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenFp8Gemm>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenInt8TmaGemm>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenConv8>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenConv8Quant>(), size_of::<usize>());
        // xs-238 native CUDA runtime ops (H3 Video/Audio VAE & Tier 1/2)
        assert_eq!(size_of::<FnStrassenCastDtype>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenCopyStrided>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenConv3dF32>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenConv3dBf16>(), size_of::<usize>());
        assert_eq!(
            size_of::<FnStrassenZeroCenterRmsNormF32>(),
            size_of::<usize>()
        );
        assert_eq!(size_of::<FnStrassenAddF32Inplace>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenScaleF32Inplace>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenClampF32Inplace>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenSiluF32>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenPad1dReplicate>(), size_of::<usize>());
        assert_eq!(
            size_of::<FnStrassenKaiserSincResample1dF32>(),
            size_of::<usize>()
        );
        // Shared vision & strict-FP32 CUDA ops (BiRefNet + DAT2)
        assert_eq!(size_of::<FnStrassenAddBiasF32>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenLayerNormAffineF32>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenIm2ColNchwStripF32>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenBiasNhwcToNchwStripF32>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenDepthwiseConv2d>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenDeformIm2Col>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenWindowAttn>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenWindowPartitionShift>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenUnary>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenBatchNormEvalNchw>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenBilinearInterpolateNchw>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenMulSpatialGateNchw>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenAdaptiveAvgPool2d1x1>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenMul>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenL2NormalizeRowsF32>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenScaleSoftmaxRowsF32>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenAimGateFuseF32>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenClampBf16Inplace>(), size_of::<usize>());
        assert_eq!(
            size_of::<FnStrassenZeroCenterRmsNormBf16>(),
            size_of::<usize>()
        );
        assert_eq!(size_of::<FnStrassenSituBf16>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenSigmoidMulBf16>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenRowSoftmaxBf16>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenGatherRowsBf16>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenMoeCombineBf16>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenMoeRouteTopkF32>(), size_of::<usize>());
        assert_eq!(
            size_of::<FnStrassenMoePermuteIndicesI32>(),
            size_of::<usize>()
        );
        assert_eq!(
            size_of::<FnStrassenMoeGroupedGemmBf16>(),
            size_of::<usize>()
        );
        assert_eq!(
            size_of::<FnStrassenCudnnScratchGeneration>(),
            size_of::<usize>()
        );
        assert_eq!(
            size_of::<FnStrassenCudnnReleaseScratch>(),
            size_of::<usize>()
        );
        assert_eq!(
            size_of::<FnStrassenLoraBakeFp8Rowwise>(),
            size_of::<usize>()
        );
        assert_eq!(
            size_of::<FnStrassenLoraBakeInt8Convrot>(),
            size_of::<usize>()
        );
        assert_eq!(size_of::<FnStrassenLoraBakeNvfp4>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenLokrExpandChunk>(), size_of::<usize>());
        #[cfg(target_pointer_width = "64")]
        assert_eq!(
            size_of::<StrassenLoraBakeDelta>(),
            112,
            "StrassenLoraBakeDelta C-ABI layout must match strassen_lora_bake.cu"
        );
        assert_eq!(size_of::<FnStrassenW4A8Gemm>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenNvfp4Gemm>(), size_of::<usize>());
        // Category B Sol / INT8 / Attn4 / NA3D attention entrypoints
        assert_eq!(size_of::<FnStrassenAttnSolWorkspaceBytes>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenAttnInt8DenseBf16>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenAttnSolBf16>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenAttn4Fwd>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenNa3d>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenWindowAttentionNa3d>(), size_of::<usize>());
        // cr-369 / cr-370 fused block entrypoints
        assert_eq!(
            size_of::<FnStrassenFusedBlocksWorkspaceBytes>(),
            size_of::<usize>()
        );
        assert_eq!(size_of::<FnStrassenFusedQkvNormRopeBf16>(), size_of::<usize>());
        assert_eq!(
            size_of::<FnStrassenFusedQkvNormRopeQuantInt8>(),
            size_of::<usize>()
        );
        assert_eq!(
            size_of::<FnStrassenFusedResidualRmsNormAdalnBf16>(),
            size_of::<usize>()
        );
        assert_eq!(
            size_of::<FnStrassenFusedResidualRmsNormAdalnFp8>(),
            size_of::<usize>()
        );

        let default_prologue = CozyInt8Prologue::default();
        assert_eq!(default_prologue.norm, CozyInt8Prologue::NORM_NONE);
        assert_eq!(default_prologue.activation, CozyInt8Prologue::ACT_NONE);
        assert_eq!(default_prologue.rows_per_entry, 1);
        assert!(default_prologue.scale.is_null());
        assert!(default_prologue.shift.is_null());
        assert!(default_prologue.up.is_null());
    }

    #[test]
    fn csrc_exports_match_all_xs234_abi_symbol_names() {
        let ew_src = include_str!("../../csrc/strassen_elementwise.cu");
        for sym in [
            "int strassen_fused_adaln_rmsnorm_bf16(",
            "int strassen_fused_adaln_layernorm_bf16(",
            "int strassen_fused_gate_residual_bf16(",
            "int strassen_fused_tanh_gate_residual_bf16(",
            "int strassen_fused_qk_rmsnorm_rope_bf16(",
            "int strassen_fused_rmsnorm_rope_split_per_head_bf16(",
            "STRASSEN_EXPORT int strassen_clamp_bf16_inplace(",
            "STRASSEN_EXPORT int strassen_zero_center_rms_norm_bf16(",
            "STRASSEN_EXPORT int strassen_situ_bf16(",
            "STRASSEN_EXPORT int strassen_sigmoid_mul_bf16(",
            "STRASSEN_EXPORT int strassen_row_softmax_bf16(",
            "STRASSEN_EXPORT int strassen_rms_norm_f16(",
            "STRASSEN_EXPORT int strassen_gated_residual_f16(",
            "STRASSEN_EXPORT int strassen_silu_f16(",
            "STRASSEN_EXPORT int strassen_flash_sdpa_f16_scalar(",
            "STRASSEN_EXPORT int strassen_add_bias_f16(",
            "STRASSEN_EXPORT int strassen_affine_modulate_f16(",
            "STRASSEN_EXPORT int strassen_attn_head_gate_f16(",
            "STRASSEN_EXPORT int strassen_fused_adaln_rmsnorm_f16(",
            "STRASSEN_EXPORT int strassen_fused_adaln_layernorm_f16(",
            "STRASSEN_EXPORT int strassen_fused_gate_residual_f16(",
            "STRASSEN_EXPORT int strassen_fused_tanh_gate_residual_f16(",
            "STRASSEN_EXPORT int strassen_clamp_f16_inplace(",
            "STRASSEN_EXPORT int strassen_zero_center_rms_norm_f16(",
            "STRASSEN_EXPORT int strassen_row_softmax_f16(",
            "STRASSEN_EXPORT int strassen_gather_rows_bf16(",
            "STRASSEN_EXPORT int strassen_moe_combine_bf16(",
            "STRASSEN_EXPORT uint32_t cozy_kernels_abi_version(",
        ] {
            assert!(
                ew_src.contains(sym),
                "strassen_elementwise.cu is missing expected C-ABI entrypoint `{sym}`"
            );
        }

        let vae3d_src = include_str!("../../csrc/strassen_vae_3d.cu");
        for sym in [
            "STRASSEN_EXPORT int strassen_causal_pad3d_bf16_f32(",
            "STRASSEN_EXPORT int strassen_rmsnorm_fp32(",
            "STRASSEN_EXPORT int strassen_layerscale_residual_bf16_f32(",
            "STRASSEN_EXPORT int strassen_layerscale_residual_f16_f32(",
            "STRASSEN_EXPORT int strassen_vit_rope_nd_f32_bf16(",
            "STRASSEN_EXPORT int strassen_cast_dtype(",
            "STRASSEN_EXPORT int strassen_copy_strided(",
            "STRASSEN_EXPORT int strassen_conv3d_f32(",
            "STRASSEN_EXPORT int strassen_conv3d_bf16(",
            "STRASSEN_EXPORT int strassen_conv3d_f16(",
            "STRASSEN_EXPORT int strassen_zero_center_rms_norm_f32(",
        ] {
            assert!(
                vae3d_src.contains(sym),
                "strassen_vae_3d.cu is missing expected STRASSEN_EXPORT C-ABI entrypoint `{sym}`"
            );
        }

        let audio_src = include_str!("../../csrc/strassen_audio_f32.cu");
        for sym in [
            "STRASSEN_EXPORT int strassen_snake1d_f32(",
            "STRASSEN_EXPORT int strassen_snake_beta_f32(",
            "STRASSEN_EXPORT int strassen_conv1d_f32(",
            "STRASSEN_EXPORT int strassen_conv_transpose1d_f32(",
            "STRASSEN_EXPORT int strassen_add_f32_inplace(",
            "STRASSEN_EXPORT int strassen_scale_f32_inplace(",
            "STRASSEN_EXPORT int strassen_clamp_f32_inplace(",
            "STRASSEN_EXPORT int strassen_silu_f32(",
            "STRASSEN_EXPORT int strassen_pad_1d_replicate(",
            "STRASSEN_EXPORT int strassen_kaiser_sinc_resample1d_f32(",
            "STRASSEN_EXPORT int strassen_im2col_1d_f32(",
            "STRASSEN_EXPORT int strassen_transpose_add_bias_1d_f32(",
            "STRASSEN_EXPORT int strassen_transpose_pack_1d_f32(",
            "STRASSEN_EXPORT int strassen_col2im_1d_f32(",
            "STRASSEN_EXPORT int strassen_conv1d_depthwise_f32(",
            "STRASSEN_EXPORT int strassen_add_nchw_bias_f32(",
        ] {
            assert!(
                audio_src.contains(sym),
                "strassen_audio_f32.cu is missing expected STRASSEN_EXPORT C-ABI entrypoint `{sym}`"
            );
        }

        let cudnn_src = include_str!("../../csrc/strassen_cudnn.cu");
        for sym in [
            "uint64_t strassen_cudnn_scratch_generation(",
            "int strassen_cudnn_set_external_workspace(",
            "int strassen_cudnn_release_scratch(",
            "int64_t strassen_cudnn_sdpa_workspace_bytes(",
            "int64_t strassen_cudnn_sdpa_f16_workspace_bytes(",
            "int strassen_cudnn_sdpa_causal_prepare(",
            "int strassen_cudnn_sdpa_causal_bf16(",
            "int strassen_cudnn_sdpa_f16(",
            "int strassen_cudnn_sdpa_causal_f16(",
            "int strassen_cudnn_sdpa_bf16_ex(",
            "int strassen_cudnn_sdpa_f16_ex(",
            "int strassen_cudnn_conv2d_available(",
            "int64_t strassen_cudnn_conv2d_workspace_bytes(",
            "int64_t strassen_cudnn_conv2d_f16_workspace_bytes(",
            "int strassen_cudnn_conv2d_prepare(",
            "int strassen_cudnn_conv2d_nhwc_prepare(",
            "int strassen_cudnn_conv2d_nhwc_bf16(",
            "int strassen_cudnn_conv2d_nhwc_f16(",
            "int strassen_cudnn_conv2d_bf16_ex(",
            "int strassen_cudnn_conv2d_f16_ex(",
            "int strassen_cudnn_conv2d_bf16(",
            "int strassen_cudnn_conv2d_f16(",
            "int64_t strassen_cudnn_conv3d_workspace_bytes(",
            "int strassen_cudnn_conv3d_ndhwc_bf16(",
            "int strassen_cudnn_conv3d_ndhwc_f16(",
            "int strassen_cudnn_conv3d_ndhwc_f32(",
            "int strassen_cudnn_conv3d_bf16_ex(",
            "int strassen_cudnn_conv3d_f16_ex(",
            "int strassen_cudnn_conv3d_f32_ex(",
        ] {
            assert!(
                cudnn_src.contains(sym),
                "strassen_cudnn.cu is missing expected C-ABI entrypoint `{sym}`"
            );
        }
        for forbidden in ["cudaMalloc(", "cudaMallocAsync(", "cudaFree(", "cudaFreeAsync("] {
            assert!(
                !cudnn_src.contains(forbidden),
                "strassen_cudnn.cu must route all workspace/scratch through varena (found `{forbidden}`)"
            );
        }

        let nvfp4_src = include_str!("../../csrc/strassen_nvfp4.cu");
        assert!(
            nvfp4_src.contains("STRASSEN_EXPORT int strassen_nvfp4_gemm("),
            "strassen_nvfp4.cu is missing expected STRASSEN_EXPORT C-ABI entrypoint `strassen_nvfp4_gemm`"
        );

        let nvfp4_sm100_src = include_str!("../../csrc/strassen_nvfp4_sm100.cu");
        for sym in [
            "STRASSEN_EXPORT int strassen_nvfp4_sm100_available(",
            "STRASSEN_EXPORT int strassen_nvfp4_sm100_workspace_bytes(",
            "STRASSEN_EXPORT int strassen_nvfp4_sm100_swizzled_scale_bytes(",
            "STRASSEN_EXPORT int strassen_nvfp4_sm100_swizzle_scales(",
            "STRASSEN_EXPORT int strassen_nvfp4_sm100_gemm(",
            "cutlass::nv_float4_t<cutlass::float_e2m1_t>",
            "cutlass::gemm::KernelTmaWarpSpecialized1SmNvf4Sm100",
            "Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA",
        ] {
            assert!(
                nvfp4_sm100_src.contains(sym),
                "strassen_nvfp4_sm100.cu is missing expected token `{sym}`"
            );
        }
        for forbidden in [
            "cudaMalloc(",
            "cudaMallocAsync(",
            "cudaFree(",
            "cudaFreeAsync(",
            "getenv(",
        ] {
            assert!(
                !nvfp4_sm100_src.contains(forbidden),
                "strassen_nvfp4_sm100.cu must stay zero-alloc and env-gate-free (found `{forbidden}`)"
            );
        }

        let moe_src = include_str!("../../csrc/strassen_moe.cu");
        for sym in [
            "STRASSEN_EXPORT int strassen_moe_route_topk_f32(",
            "STRASSEN_EXPORT int strassen_moe_permute_indices_i32(",
            "STRASSEN_EXPORT int strassen_moe_grouped_gemm_bf16(",
            "STRASSEN_EXPORT int strassen_moe_grouped_gemm_swiglu_bf16(",
        ] {
            assert!(
                moe_src.contains(sym),
                "strassen_moe.cu is missing expected STRASSEN_EXPORT C-ABI entrypoint `{sym}`"
            );
        }
        for forbidden in ["cudaMalloc(", "cudaMallocAsync(", "cudaFree(", "cudaFreeAsync("] {
            assert!(
                !moe_src.contains(forbidden),
                "strassen_moe.cu must not allocate raw CUDA memory (found `{forbidden}`)"
            );
        }

        let cutlass_evt_src = include_str!("../../csrc/strassen_cutlass_evt_sm120.cu");
        for sym in [
            "STRASSEN_EXPORT int strassen_cutlass_fp8_gemm_evt_workspace_bytes(",
            "STRASSEN_EXPORT int strassen_cutlass_fp8_gemm_evt_res_gate_sm120(",
        ] {
            assert!(
                cutlass_evt_src.contains(sym),
                "strassen_cutlass_evt_sm120.cu is missing expected STRASSEN_EXPORT C-ABI entrypoint `{sym}`"
            );
        }
        for forbidden in ["cudaMalloc(", "cudaMallocAsync(", "cudaFree(", "cudaFreeAsync("] {
            assert!(
                !cutlass_evt_src.contains(forbidden),
                "strassen_cutlass_evt_sm120.cu must route all workspace through varena (found `{forbidden}`)"
            );
        }

        let fused_blocks_src = include_str!("../../csrc/strassen_fused_blocks.cu");
        for sym in [
            "STRASSEN_EXPORT int strassen_fused_blocks_workspace_bytes(",
            "STRASSEN_EXPORT int strassen_fused_qkv_norm_rope_bf16(",
            "STRASSEN_EXPORT int strassen_fused_qkv_norm_rope_quant_int8(",
            "STRASSEN_EXPORT int strassen_fused_residual_rmsnorm_adaln_bf16(",
            "STRASSEN_EXPORT int strassen_fused_residual_rmsnorm_adaln_fp8(",
        ] {
            assert!(
                fused_blocks_src.contains(sym),
                "strassen_fused_blocks.cu is missing expected STRASSEN_EXPORT C-ABI entrypoint `{sym}`"
            );
        }
        for forbidden in ["cudaMalloc(", "cudaMallocAsync(", "cudaFree(", "cudaFreeAsync("] {
            assert!(
                !fused_blocks_src.contains(forbidden),
                "strassen_fused_blocks.cu must be zero-allocation / CUDA Graph safe (found `{forbidden}`)"
            );
        }

        let fp16_sdpa_src = include_str!("../../csrc/attn/flash_sdpa_fp16acc.cu");
        assert!(
            fp16_sdpa_src.contains("STRASSEN_EXPORT int strassen_flash_sdpa_bf16_fp16acc("),
            "attn/flash_sdpa_fp16acc.cu is missing expected STRASSEN_EXPORT entrypoint"
        );
        for forbidden in ["cudaMalloc(", "cudaMallocAsync(", "cudaFree(", "cudaFreeAsync("] {
            assert!(
                !fp16_sdpa_src.contains(forbidden),
                "attn/flash_sdpa_fp16acc.cu must be zero-allocation / CUDA Graph safe (found `{forbidden}`)"
            );
        }

        let win_fp8_src = include_str!("../../csrc/strassen_win_gemm_fp8.cu");
        for token in [
            "struct alignas(8) MsvcSafeParams",
            "g_win_fp8_param_ring",
            "void strassen_msvc_stage_params_kernel(",
            "void strassen_msvc_tma_kernel(",
            "fence.proxy.tensormap::generic.release.gpu;",
            "fence.proxy.tensormap::generic.acquire.gpu [%0], 128;",
            "cudaLaunchKernelEx(",
            "cudaError_t fp8_gemm(",
        ] {
            assert!(
                win_fp8_src.contains(token),
                "strassen_win_gemm_fp8.cu is missing expected MSVC C2719-safe token `{token}`"
            );
        }

        let shim_src = include_str!("../../csrc/strassen_cozy_shim.cu");
        for sym in [
            "STRASSEN_EXPORT int cozy_int8_rotate_quantize(",
            "STRASSEN_EXPORT int strassen_rotate_quantize_prologue(",
            "STRASSEN_EXPORT int cozy_fp8_quantize(",
            "STRASSEN_EXPORT int strassen_fp8_quantize(",
            "STRASSEN_EXPORT int cozy_int8_mma_sync_gemm(",
            "STRASSEN_EXPORT int cozy_int8_gemv(",
            "STRASSEN_EXPORT int strassen_int8_gemv(",
            "STRASSEN_EXPORT int strassen_fp8_gemm(",
            "STRASSEN_EXPORT int strassen_int8_tma_gemm(",
            "STRASSEN_EXPORT int strassen_svdq_quantize(",
            "STRASSEN_EXPORT int strassen_svdq_gemm(",
            "STRASSEN_EXPORT int strassen_w4a8_gemm(",
            "STRASSEN_EXPORT int strassen_conv8(",
            "STRASSEN_EXPORT int strassen_conv8_quant(",
            "STRASSEN_EXPORT int strassen_attn4_fwd(",
        ] {
            assert!(
                shim_src.contains(sym),
                "strassen_cozy_shim.cu is missing expected STRASSEN_EXPORT C-ABI entrypoint `{sym}`"
            );
        }
        for guard in [
            "#ifdef STRASSEN_HAVE_FP8_GEMM",
            "#ifdef STRASSEN_HAVE_TMA_GEMM",
            "#ifdef STRASSEN_HAVE_SVDQ",
            "#ifdef STRASSEN_HAVE_W4A8",
            "#ifdef STRASSEN_HAVE_CONV8",
            "#ifdef STRASSEN_HAVE_ATTN4",
            "cudaErrorInvalidValue",
            "catch (...)",
        ] {
            assert!(
                shim_src.contains(guard),
                "strassen_cozy_shim.cu is missing guard/exception-safety token `{guard}`"
            );
        }

        let attn_hdr = include_str!("../../csrc/attn/strassen_attn.h");
        let attn_common = include_str!("../../csrc/attn/common.cuh");
        let attn_quant = include_str!("../../csrc/attn/quant_prep.cu");
        let attn_route = include_str!("../../csrc/attn/sol_route.cu");
        let attn_merge_tc = include_str!("../../csrc/attn/sol_approx_merge_tc.cu");
        let attn_sm80 = include_str!("../../csrc/attn/attn_int8_sm80.cu");
        let attn_sm90 = include_str!("../../csrc/attn/attn_wgmma_sm90.cu");
        let attn_sm100 = include_str!("../../csrc/attn/attn_tcgen05_sm100.cu");
        for sym in [
            "STRASSEN_EXPORT int strassen_attn_workspace_bytes(",
            "STRASSEN_EXPORT int strassen_attn_fwd(",
            "STRASSEN_EXPORT int strassen_attn_sol_workspace_bytes(",
            "STRASSEN_EXPORT int strassen_attn_int8_dense_bf16(",
            "STRASSEN_EXPORT int strassen_attn_sol_bf16(",
        ] {
            assert!(
                attn_sm80.contains(sym),
                "attn/attn_int8_sm80.cu is missing expected STRASSEN_EXPORT C-ABI entrypoint `{sym}`"
            );
            assert!(
                attn_hdr.contains(sym),
                "attn/strassen_attn.h is missing expected C-ABI declaration `{sym}`"
            );
        }
        for mode_tok in [
            "STRASSEN_ATTN_SAGE2_FP8 = 2",
            "STRASSEN_ATTN_SOL_WGMMA = 3",
            "STRASSEN_ATTN_FP8_DENSE = 4",
            "STRASSEN_ATTN_SOL_FP8 = 5",
        ] {
            assert!(
                attn_hdr.contains(mode_tok),
                "attn/strassen_attn.h missing mode enum `{mode_tok}`"
            );
        }
        assert!(
            attn_common.contains("__CUDA_ARCH__ != 1030")
                && attn_sm80.contains("__CUDA_ARCH__ != 1030"),
            "attn/common.cuh and attn/attn_int8_sm80.cu must guard INT8 MMA against sm_103 (B300)"
        );
        assert!(
            attn_quant.contains("attn_quant_v_pass1_amax_kernel")
                && attn_quant.contains("attn_quant_v_pass2_transpose_kernel")
                && attn_quant.contains("attn_quant_v_fp8_pass2_transpose_kernel"),
            "attn/quant_prep.cu must implement 2-pass pre-transposed INT8 & FP8 V-quantizers"
        );
        assert!(
            attn_route.contains("sol_route_128_kernel")
                && attn_route.contains("sol_pool_4x2_kernel")
                && !attn_route.contains("if (warp == 0)"),
            "attn/sol_route.cu must be warp-cooperative without warp-0 serialization and include 4x2 pooling"
        );
        assert!(
            attn_merge_tc.contains("sol_approx_merge_bitmask_tc_kernel")
                && attn_merge_tc.contains("sol_approx_merge_pooled_tc_kernel")
                && !attn_merge_tc.contains("sol_merge_prefix_keys_tc_kernel")
                && !attn_merge_tc.contains("mma.sync.aligned.m16n8k32"),
            "attn/sol_approx_merge_tc.cu must implement BF16 Tensor-Core LSE merges with zero INT8 MMA"
        );
        assert!(
            attn_sm90.contains("__CUDA_ARCH__ == 900")
                && attn_sm90.contains("wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8")
                && attn_sm90.contains("wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3")
                && attn_sm90.contains("fence.proxy.async.shared::cta;")
                && attn_sm90.contains("__align__(1024)")
                && attn_sm90.contains("base_offset << 49"),
            "attn/attn_wgmma_sm90.cu must implement guarded Hopper sm_90a WGMMA kernels with proxy fence and 1024B-aligned base_offset descriptors"
        );
        assert!(
            attn_sm100.contains("__CUDA_ARCH__ == 1000")
                && attn_sm100.contains("__CUDA_ARCH__ == 1030")
                && attn_sm100.contains("tcgen05.mma.cta_group::1.kind::f8f6f4")
                && attn_sm100.contains("fence.proxy.async.shared::cta;")
                && attn_sm100.contains("fence.mbarrier_init.release.cluster;")
                && attn_sm100.contains("__align__(1024)")
                && attn_sm100.contains("base_offset << 49")
                && !attn_sm100.contains("s32.s8.s8")
                && !attn_sm100.contains("s32.u8.s8"),
            "attn/attn_tcgen05_sm100.cu must implement guarded Blackwell tcgen05 FP8 kernels with fences, 1024B-aligned base_offset descriptors, and zero INT8 MMA"
        );

        let build_sh = include_str!("../../scripts/build_sidecar.sh");
        for token in [
            "strassen_vae_3d.cu",
            "strassen_audio_f32.cu",
            "quant_prep",
            "sol_route",
            "sol_approx_merge_tc",
            "attn_int8_sm80",
            "attn_wgmma_sm90.cu",
            "attn_tcgen05_sm100.cu",
            "gemm_fp8.cu",
            "gemm_tma.cu",
            "svdq.cu",
            "w4a8.cu",
            "conv8.cu",
            "-DSTRASSEN_HAVE_FP8_GEMM",
            "-DSTRASSEN_HAVE_TMA_GEMM",
            "-DSTRASSEN_HAVE_SVDQ",
            "-DSTRASSEN_HAVE_W4A8",
            "-DSTRASSEN_HAVE_CONV8",
            "-DSTRASSEN_HAVE_ATTN4",
        ] {
            assert!(
                build_sh.contains(token),
                "build_sidecar.sh missing xs-234 Slice 3/4 build token `{token}`"
            );
        }
        for removed in [
            "rms_rope.cu",
            "STRASSEN_HAVE_RMS_ROPE",
            "STRASSEN_HAVE_SAGE3",
            "strassen_sol_merge_prefix_keys_bf16",
            "strassen_sol_approx_merge_bf16",
            "strassen_attn_fp8_hadamard_quant_bf16",
        ] {
            assert!(
                !build_sh.contains(removed),
                "build_sidecar.sh must not reference removed cr-363 symbol/source `{removed}`"
            );
        }

        let build_ps1 = include_str!("../../scripts/build_sidecar.ps1");
        for token in [
            "strassen_vae_3d.cu",
            "strassen_audio_f32.cu",
            "quant_prep",
            "sol_route",
            "sol_approx_merge_tc",
            "attn_int8_sm80",
            "attn_wgmma_sm90.cu",
            "attn_tcgen05_sm100.cu",
            "svdq.cu",
            "w4a8.cu",
            "conv8.cu",
            "-DSTRASSEN_HAVE_SVDQ",
            "-DSTRASSEN_HAVE_W4A8",
            "-DSTRASSEN_HAVE_CONV8",
            "-DSTRASSEN_HAVE_ATTN4",
        ] {
            assert!(
                build_ps1.contains(token),
                "build_sidecar.ps1 missing xs-234 Slice 3/4 build token `{token}`"
            );
        }
        for removed in [
            "rms_rope.cu",
            "STRASSEN_HAVE_RMS_ROPE",
            "STRASSEN_HAVE_SAGE3",
            "strassen_sol_merge_prefix_keys_bf16",
            "strassen_sol_approx_merge_bf16",
            "strassen_attn_fp8_hadamard_quant_bf16",
        ] {
            assert!(
                !build_ps1.contains(removed),
                "build_sidecar.ps1 must not reference removed cr-363 symbol/source `{removed}`"
            );
        }
    }

    #[test]
    fn csrc_defines_cross_platform_export_macro_and_win32_cudnn_loader() {
        let files = [
            ("strassen_elementwise.cu", include_str!("../../csrc/strassen_elementwise.cu")),
            ("strassen_cudnn.cu", include_str!("../../csrc/strassen_cudnn.cu")),
            ("strassen_conv_vae.cu", include_str!("../../csrc/strassen_conv_vae.cu")),
            ("strassen_vae_3d.cu", include_str!("../../csrc/strassen_vae_3d.cu")),
            ("strassen_audio_f32.cu", include_str!("../../csrc/strassen_audio_f32.cu")),
            ("attn/strassen_attn.h", include_str!("../../csrc/attn/strassen_attn.h")),
            ("strassen_cozy_shim.cu", include_str!("../../csrc/strassen_cozy_shim.cu")),
            (
                "strassen_comfy_kitchen_shim.cu",
                include_str!("../../csrc/strassen_comfy_kitchen_shim.cu"),
            ),
        ];
        for (name, src) in files {
            assert!(
                src.contains("#define STRASSEN_EXPORT __declspec(dllexport)"),
                "{name} must export symbols with __declspec(dllexport) on _WIN32"
            );
            assert!(
                src.contains("#define STRASSEN_EXPORT __attribute__((visibility(\"default\")))"),
                "{name} must export symbols with default visibility on Unix"
            );
            // Every top-level C-ABI entrypoint inside `extern "C"` must carry `STRASSEN_EXPORT`.
            let extern_c = src
                .split("extern \"C\" {")
                .nth(1)
                .unwrap_or_else(|| panic!("{name} missing extern \"C\" block"));
            for line in extern_c.lines() {
                let trimmed = line.trim_start();
                if (trimmed.starts_with("int strassen_") || trimmed.starts_with("int cozy_"))
                    && trimmed.contains('(')
                {
                    panic!("{name} has unexported C-ABI entrypoint: {trimmed}");
                }
            }
            assert!(
                extern_c.contains("STRASSEN_EXPORT int "),
                "{name} extern \"C\" block has no STRASSEN_EXPORT entrypoints"
            );
        }
        let attn_sm80 = include_str!("../../csrc/attn/attn_int8_sm80.cu");
        let attn_extern_c = attn_sm80
            .split("extern \"C\" {")
            .nth(1)
            .expect("attn/attn_int8_sm80.cu missing extern \"C\" block");
        for line in attn_extern_c.lines() {
            let trimmed = line.trim_start();
            if (trimmed.starts_with("int strassen_") || trimmed.starts_with("int cozy_"))
                && trimmed.contains('(')
            {
                panic!("attn/attn_int8_sm80.cu has unexported C-ABI entrypoint: {trimmed}");
            }
        }
        assert!(
            attn_extern_c.contains("STRASSEN_EXPORT int "),
            "attn/attn_int8_sm80.cu extern \"C\" block has no STRASSEN_EXPORT entrypoints"
        );

        let cudnn_src = include_str!("../../csrc/strassen_cudnn.cu");
        for required in [
            "#ifdef _WIN32",
            "LoadLibraryA",
            "GetProcAddress",
            "cudnn64_9.dll",
            "cudnn_graph64_9.dll",
            "cudnn_ops64_9.dll",
            "cudnn_cnn64_9.dll",
            "dlopen",
            "dlsym",
        ] {
            assert!(
                cudnn_src.contains(required),
                "strassen_cudnn.cu missing cross-platform cuDNN token `{required}`"
            );
        }

        let conv_vae_src = include_str!("../../csrc/strassen_conv_vae.cu");
        for sym in [
            "STRASSEN_EXPORT int strassen_add_bias_f32(",
            "STRASSEN_EXPORT int strassen_layer_norm_affine_f32(",
            "STRASSEN_EXPORT int strassen_im2col_nchw_strip_f32(",
            "STRASSEN_EXPORT int strassen_bias_nhwc_to_nchw_strip_f32(",
            "STRASSEN_EXPORT int strassen_depthwise_conv2d_bf16(",
            "STRASSEN_EXPORT int strassen_depthwise_conv2d_f32(",
            "STRASSEN_EXPORT int strassen_deform_im2col_bf16(",
            "STRASSEN_EXPORT int strassen_deform_im2col_f32(",
            "STRASSEN_EXPORT int strassen_window_attn_bf16(",
            "STRASSEN_EXPORT int strassen_window_attn_f32(",
            "STRASSEN_EXPORT int strassen_window_partition_shift_bf16(",
            "STRASSEN_EXPORT int strassen_window_partition_shift_f32(",
            "STRASSEN_EXPORT int strassen_window_unpartition_unshift_bf16(",
            "STRASSEN_EXPORT int strassen_window_unpartition_unshift_f32(",
            "STRASSEN_EXPORT int strassen_unary_bf16(",
            "STRASSEN_EXPORT int strassen_unary_f32(",
            "STRASSEN_EXPORT int strassen_batch_norm_eval_nchw_bf16(",
            "STRASSEN_EXPORT int strassen_batch_norm_eval_nchw_f32(",
            "STRASSEN_EXPORT int strassen_bilinear_interpolate_nchw_bf16(",
            "STRASSEN_EXPORT int strassen_bilinear_interpolate_nchw_f32(",
            "STRASSEN_EXPORT int strassen_bicubic_interpolate_nchw_bf16(",
            "STRASSEN_EXPORT int strassen_bicubic_interpolate_nchw_f32(",
            "STRASSEN_EXPORT int strassen_nchw_to_rgb8_bf16(",
            "STRASSEN_EXPORT int strassen_nchw_to_rgb8_f32(",
            "STRASSEN_EXPORT int strassen_mul_spatial_gate_nchw_bf16(",
            "STRASSEN_EXPORT int strassen_mul_spatial_gate_nchw_f32(",
            "STRASSEN_EXPORT int strassen_adaptive_avg_pool2d_1x1_bf16(",
            "STRASSEN_EXPORT int strassen_adaptive_avg_pool2d_1x1_f32(",
            "STRASSEN_EXPORT int strassen_mul_bf16(",
            "STRASSEN_EXPORT int strassen_mul_f32(",
            "STRASSEN_EXPORT int strassen_l2_normalize_rows_f32(",
            "STRASSEN_EXPORT int strassen_scale_softmax_rows_f32(",
            "STRASSEN_EXPORT int strassen_aim_gate_fuse_f32(",
            "STRASSEN_EXPORT int strassen_group_norm_f16(",
            "STRASSEN_EXPORT int strassen_im2col_nchw_strip_f16(",
            "STRASSEN_EXPORT int strassen_bias_nhwc_to_nchw_strip_f16(",
            "STRASSEN_EXPORT int strassen_add_nchw_bias_f16(",
            "STRASSEN_EXPORT int strassen_layer_norm_affine_f16(",
            "STRASSEN_EXPORT int strassen_add_residual_f16(",
            "STRASSEN_EXPORT int strassen_scale_f16(",
            "STRASSEN_EXPORT int strassen_flash_sdpa_hd512_f16(",
            "STRASSEN_EXPORT int strassen_depthwise_conv2d_f16(",
            "STRASSEN_EXPORT int strassen_unary_f16(",
            "STRASSEN_EXPORT int strassen_batch_norm_eval_nchw_f16(",
            "STRASSEN_EXPORT int strassen_bilinear_interpolate_nchw_f16(",
            "STRASSEN_EXPORT int strassen_bicubic_interpolate_nchw_f16(",
            "STRASSEN_EXPORT int strassen_nchw_to_rgb8_f16(",
            "STRASSEN_EXPORT int strassen_mul_spatial_gate_nchw_f16(",
            "STRASSEN_EXPORT int strassen_adaptive_avg_pool2d_1x1_f16(",
            "STRASSEN_EXPORT int strassen_mul_f16(",
        ] {
            assert!(
                conv_vae_src.contains(sym),
                "strassen_conv_vae.cu missing expected vision/FP32 export `{sym}`"
            );
        }

        let ck_shim_src = include_str!("../../csrc/strassen_comfy_kitchen_shim.cu");
        for sym in [
            "STRASSEN_EXPORT int strassen_na3d(",
            "STRASSEN_EXPORT int strassen_window_attention_na3d(",
            "STRASSEN_EXPORT int strassen_comfy_kitchen_sol_workspace_bytes(",
            "STRASSEN_EXPORT int strassen_comfy_kitchen_sol_bf16(",
            "STRASSEN_EXPORT int strassen_comfy_kitchen_sage_workspace_bytes(",
            "STRASSEN_EXPORT int strassen_comfy_kitchen_sage_int8_bf16(",
            "STRASSEN_EXPORT int strassen_ck_adaln_bf16(",
            "STRASSEN_EXPORT int strassen_ck_rms_adaln_bf16(",
            "STRASSEN_EXPORT int strassen_ck_group_norm_pad3d_workspace_bytes(",
            "STRASSEN_EXPORT int strassen_ck_group_norm_stats3d(",
            "STRASSEN_EXPORT int strassen_ck_group_norm_pad3d(",
            "STRASSEN_EXPORT int strassen_ck_cutlass_conv3d_fp16(",
            "STRASSEN_EXPORT int strassen_ck_int8_gemm(",
        ] {
            assert!(
                ck_shim_src.contains(sym),
                "strassen_comfy_kitchen_shim.cu missing expected comfy-kitchen export `{sym}`"
            );
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn optional_symbol_resolution_handles_non_sidecar_library_gracefully() {
        // Loading the current process image (`dlopen(NULL)`) must succeed and cleanly report
        // `None` for all optional sidecar bundles without panicking or failing `load`.
        // SAFETY: `Library::from(libloading::os::unix::Library::this())` opens the current process
        // handle (equivalent to `dlopen(NULL, RTLD_LAZY)`), which does not unload on drop.
        #[cfg(unix)]
        {
            let this_lib: Library = libloading::os::unix::Library::this().into();
            assert!(StrassenElementwiseBundle::try_from_library(&this_lib).is_none());
            assert!(StrassenCudnnBundle::try_from_library(&this_lib).is_none());
            assert!(StrassenLtxOpsBundle::try_from_library(&this_lib).is_none());
            assert!(StrassenConvVaeBundle::try_from_library(&this_lib).is_none());
            assert!(StrassenVae3dBundle::try_from_library(&this_lib).is_none());
            assert!(StrassenAudioF32Bundle::try_from_library(&this_lib).is_none());

            let attn_sol = StrassenAttnSolBundle::from_library(&this_lib);
            assert!(attn_sol.attn_workspace_bytes.is_none());
            assert!(attn_sol.attn_fwd.is_none());
            assert!(attn_sol.workspace_bytes.is_none());
            assert!(attn_sol.int8_dense_bf16.is_none());
            assert!(attn_sol.sol_bf16.is_none());

            let quant = StrassenQuantOpsBundle::from_library(&this_lib);
            assert!(quant.int8_rotate_quantize.is_none());
            assert!(quant.int8_rotate_quantize_prologue.is_none());
            assert!(quant.int8_mma_sync_gemm.is_none());
            assert!(quant.int8_tma_gemm.is_none());
            assert!(quant.int8_gemv.is_none());
            assert!(quant.fp8_quantize.is_none());
            assert!(quant.fp8_gemm.is_none());
            assert!(quant.cutlass_fp8_gemm_evt_workspace_bytes.is_none());
            assert!(quant.cutlass_fp8_gemm_evt_res_gate_sm120.is_none());
            assert!(quant.svdq_quantize.is_none());
            assert!(quant.svdq_gemm.is_none());
            assert!(quant.w4a8_gemm.is_none());
            assert!(quant.w4a8_unpack.is_none());
            assert!(quant.nvfp4_gemm.is_none());
            assert!(quant.nvfp4_sm100_available.is_none());
            assert!(quant.nvfp4_sm100_workspace_bytes.is_none());
            assert!(quant.nvfp4_sm100_swizzled_scale_bytes.is_none());
            assert!(quant.nvfp4_sm100_swizzle_scales.is_none());
            assert!(quant.nvfp4_sm100_gemm.is_none());
            assert!(quant.conv8.is_none());
            assert!(quant.conv8_quant.is_none());
            assert!(quant.attn4_fwd.is_none());
            assert!(quant.ck_int8_gemm.is_none());
            assert!(quant.ck_group_norm_pad3d_workspace_bytes.is_none());
            assert!(quant.ck_group_norm_stats3d.is_none());
            assert!(quant.ck_group_norm_pad3d.is_none());
            assert!(quant.ck_cutlass_conv3d_fp16.is_none());

            let bundle = KernelSidecarBundle {
                _lib: this_lib,
                elementwise: None,
                cudnn: None,
                ltx_ops: None,
                conv_vae: None,
                vae_3d: None,
                audio_f32: None,
                attn_sol,
                quant,
            };
            assert!(!bundle.has_attn_fwd());
            assert!(!bundle.has_sol_attn());
            assert!(!bundle.has_int8_attn());
            assert!(!bundle.has_attn4());
            assert!(!bundle.has_fused_tanh_gate_residual());
            assert!(!bundle.has_vae_3d());
            assert!(!bundle.has_audio_f32());
            assert!(!bundle.has_cast_dtype());
            assert!(!bundle.has_copy_strided());
            assert!(!bundle.has_conv3d_dense());
            assert!(!bundle.has_audio_f32_ew());
            assert!(!bundle.has_zero_center_rms_norm());
            assert!(!bundle.has_situ_ops());
            assert!(!bundle.has_row_softmax_bf16());
            assert!(!bundle.has_moe_ops());
            assert!(!bundle.has_cudnn_scratch_generation());
            assert!(!bundle.has_cudnn_sdpa_causal());
            assert!(!bundle.has_int8_convrot());
            assert!(!bundle.has_fp8_quantize());
            assert!(!bundle.has_fp8_gemm());
            assert!(!bundle.has_cutlass_fp8_gemm_evt_sm120());
            assert!(!bundle.has_moe_grouped_gemm_swiglu());
            assert!(!bundle.has_int8_tma_gemm());
            assert!(!bundle.has_int8_gemv());
            assert!(!bundle.has_svdq());
            assert!(!bundle.has_w4a8());
            assert!(!bundle.has_w4a8_unpack());
            assert!(!bundle.has_nvfp4());
            assert!(!bundle.has_nvfp4_sm100());
            assert!(!bundle.has_conv8());
            assert!(!bundle.has_rotate_prologue());
            assert_eq!(bundle.has_optional_cozy_extensions(), (false, false, false));
        }
    }

    #[test]
    fn sidecar_abi_version_validation_fails_closed_on_mismatch() {
        let p = Path::new("/tmp/libstrassen_kernels_sm120.so");
        validate_sidecar_abi_version(Some(SIDECAR_ABI_VERSION), p).unwrap();
        let missing = validate_sidecar_abi_version(None, p).unwrap_err();
        assert!(
            missing.to_string().contains("cozy_kernels_abi_version"),
            "unexpected error: {missing}"
        );
        let err = validate_sidecar_abi_version(Some(SIDECAR_ABI_VERSION + 1), p).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("sidecar ABI mismatch"), "unexpected error: {msg}");
        assert!(msg.contains("expected v1, got v2"), "unexpected error: {msg}");
    }
}
