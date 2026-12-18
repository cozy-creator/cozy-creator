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
pub const SIDECAR_ABI_VERSION: u32 = 2;

/// C-ABI version probe exported by `strassen_elementwise.cu` (`kernels_abi_version`).
pub type FnCozyKernelsAbiVersion = unsafe extern "C" fn() -> u32;

/// CUDA Driver result code (`0 == CUDA_SUCCESS`).
pub type CuResult = c_int;
/// Opaque CUDA stream handle (`CUstream`).
pub type CuStream = *mut c_void;
/// Opaque CUDA module handle (`CUmodule`).
pub type CuModule = *mut c_void;
/// Opaque CUDA function handle (`CUfunction`).
pub type CuFunction = *mut c_void;

/// C-ABI prologue descriptor matching `cozy_int8::Prologue` in `cozy-runtime/kernels/csrc/gemm/gemm_int8.h`.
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

/// C-ABI function signatures exported by the precompiled native kernel sidecar library
/// (`crates/strassen-kernels/csrc/`, zero Python/PyTorch).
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

/// xs-238: Group-16 W4A8 ConvRot-256 `mma.sync` GEMM (`gemm_w4a8_mma` / `cozy_w4a8_gemm`,
/// wrapping `cozy_int8::w4a8_gemm` from `gemm/gemm_w4a8_mma.cu`).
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
/// (`w4a8_unpack` / `cozy_w4a8_unpack`, wrapping `cozy_int8::w4a8_unpack`) so large-M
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

/// xs-238: Block-scaled plain NVFP4 GEMM (`gemm_nvfp4` / `cozy_nvfp4_gemm`, optional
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
/// (`gemm_nvfp4_tcgen05_available`): returns 1 iff compiled for SM100a/SM103a and live GPU matches.
pub type FnStrassenNvfp4Sm100Available = unsafe extern "C" fn() -> c_int;

/// Native CUTLASS v4.9.0 `sm_100a`/`sm_103a` `tcgen05` NVFP4 workspace query
/// (`gemm_nvfp4_tcgen05_workspace_bytes`): returns 256B-aligned `varena` scratch bytes.
pub type FnStrassenNvfp4Sm100WorkspaceBytes =
    unsafe extern "C" fn(m: c_int, n: c_int, k: c_int, out_bytes: *mut usize) -> CuResult;

/// Pre-swizzled `128x4` `SfAtom` weight-scale buffer byte-size query
/// (`gemm_nvfp4_tcgen05_swizzled_scale_bytes`).
pub type FnStrassenNvfp4Sm100SwizzledScaleBytes =
    unsafe extern "C" fn(rows: c_int, k: c_int, out_bytes: *mut usize) -> CuResult;

/// One-time or async weight scale-factor `128x4` `SfAtom` swizzle helper
/// (`gemm_nvfp4_tcgen05_swizzle_scales`).
pub type FnStrassenNvfp4Sm100SwizzleScales = unsafe extern "C" fn(
    src_linear: *const u8,
    dst_swizzled: *mut u8,
    rows: c_int,
    k: c_int,
    stream: CuStream,
) -> CuResult;

/// Native CUTLASS v4.9.0 `sm_100a`/`sm_103a` `tcgen05.mma.cta_group::1.kind::mxf4nvf4` GEMM
/// (`gemm_nvfp4_tcgen05`) using caller-supplied `varena` workspace.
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
/// `crates/strassen/csrc/lora_bake.cu`.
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

/// Native CUDA C++20 quantized-lane LoRA/LoKr bake for `fp8.rowwise` (`lora_bake.cu`).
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
/// Hadamard-256 (`H4^⊗4 / 16`) basis (`lora_bake.cu`).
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
/// row-major E4M3 block scales + global `scale_2`, `lora_bake.cu`).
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

/// Chunked LoKr Kronecker delta expander (`scale * kron(w1, w2)` -> BF16/FP32 chunk, `lora_bake.cu`).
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

/// xs-234 Slice 3: FP8 rowwise Tensor Core GEMM (`gemm_fp8_tma`, wrapping
/// `cozy_int8::{wgmma,tcgen05,mma_sync}::fp8_gemm` from `gemm/gemm_fp8_tma.cu`).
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

/// cr-371: Deterministic workspace byte sizing for `gemm_fp8_gated_residual_tma.cu` (`varena` / CUDA Graph safe).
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
/// `Sm90TreeVisitor` EVT residual + gate epilogue (`gemm_fp8_gated_residual_tma.cu`).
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

/// xs-234 Slice 3: TMA INT8 Tensor Core GEMM (`gemm_int8_tma`, wrapping
/// `cozy_int8::{wgmma,tcgen05}::gemm` from `gemm/gemm_int8_tma.cu` for `sm_90a`/`sm_100a`).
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

/// xs-234 Slice 3: NDHWC INT8 ConvRot 3D convolution (`conv3d_int8_mma`, wrapping `conv/conv3d_int8_mma.cu`).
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
/// (`group_norm_silu_quantize_int8`, wrapping `conv/conv3d_int8_mma.cu`).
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

/// Unified C-ABI descriptor matching `StrassenAttnDesc` in `crates/strassen/csrc/attn/attention.h`.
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

/// Unified deterministic workspace byte sizing (`crates/strassen/csrc/attn/attention_int8_mma.cu`).
pub type FnStrassenAttnWorkspaceBytes =
    unsafe extern "C" fn(desc: *const StrassenAttnDesc, out_bytes: *mut usize) -> CuResult;

/// Unified Class-A INT8 dense & Sol block-sparse attention forward (`crates/strassen/csrc/attn/attention_int8_mma.cu`).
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

/// Pure CUDA Runtime BF16 elementwise / norm / 4D RoPE / tiled online-softmax SDPA / Euler
/// entrypoints exported in `libstrassen_kernels_sm{arch}.so`.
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

/// Bind caller-owned `varena`-backed workspace & NHWC transpose scratch pointers into `cudnn.cu`.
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

/// cuDNN 9 NHWC Graph / Tensor Core BF16 Conv2d forward (`cudnn.cu`).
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
/// `is_ndhwc == 0`) with zero GPU allocations (`cudnn.cu`). Returns `< 0` when unsupported.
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

/// GPU-native FP32 softmax + deterministic lowest-index tie-broken top-K MoE router (`moe.cu`).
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

/// GPU-native exclusive prefix sum (`expert_offsets[E+1]`) + deterministic stable token permutation (`moe.cu`).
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
/// from device memory (`moe.cu`).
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
/// (`gate_first=0`: Hunyuan Image 3 `[up|gate]`, `gate_first=1`: standard `[gate|up]`, `moe.cu`).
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

/// cr-369 / cr-370: Deterministic workspace byte query for `qkv_norm_rope_quantize.cu` (always 0).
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
/// (`qkv_norm_rope_quantize.cu`).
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
/// Q/K quantization + BF16 V copy (`qkv_norm_rope_quantize.cu`).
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
/// (`qkv_norm_rope_quantize.cu`).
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
/// quantization + optional BF16 output (`qkv_norm_rope_quantize.cu`).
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
pub struct StrassenLtxOpsBundle {
    pub add_table_mod_bf16: FnStrassenAddTableModBf16,
    pub affine_modulate_bf16: FnStrassenAffineModulateBf16,
    pub rope_split_per_head_bf16: FnStrassenRopeSplitPerHeadBf16,
    pub attn_head_gate_bf16: FnStrassenAttnHeadGateBf16,
    pub gelu_tanh_bf16: FnStrassenGeluTanhBf16,
}

#[cfg(feature = "cuda")]
impl StrassenLtxOpsBundle {
    fn try_from_table(table: &RawKernelTable) -> Option<Self> {
            Some(Self {
                add_table_mod_bf16: table.add_scale_shift_table_bf16?,
                affine_modulate_bf16: table.modulate_bf16?,
                rope_split_per_head_bf16: table.rope_split_per_head_bf16?,
                attn_head_gate_bf16: table.attention_head_gate_bf16?,
                gelu_tanh_bf16: table.gelu_tanh_bf16?,
            })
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
/// kernels compiled from `crates/strassen/csrc/strassen_conv_vae.cu` (plus shared `add_bias_bf16`
/// exported once from `strassen_elementwise.cu`).
///
/// Deliberately neither `Clone` nor `Copy` and held privately inside [`KernelSidecarBundle`]
/// so resolved function pointers can never outlive the loaded `Library`.
#[cfg(feature = "cuda")]
pub struct StrassenConvVaeBundle {
    pub group_norm_bf16: FnStrassenGroupNormBf16,
    pub im2col_nchw_strip_bf16: FnStrassenIm2ColNchwStripBf16,
    pub bias_nhwc_to_nchw_strip_bf16: FnStrassenBiasNhwcToNchwStripBf16,
    pub nchw_to_nhwc_bf16: FnStrassenLayoutPermuteBf16,
    pub nhwc_to_nchw_bf16: FnStrassenLayoutPermuteBf16,
    pub add_bias_bf16: FnStrassenAddBiasBf16,
    pub add_nchw_bias_bf16: Option<FnStrassenAddNchwBiasBf16>,
    pub layer_norm_affine_bf16: FnStrassenLayerNormAffineBf16,
    pub geglu_bf16: FnStrassenGegluBf16,
    pub broadcast_time_emb_add_bf16: FnStrassenBroadcastTimeEmbAddBf16,
    pub upsample_nearest_2x_bf16: FnStrassenUpsampleNearest2xBf16,
    pub channel_concat_bf16: FnStrassenChannelConcatBf16,
    pub add_residual_bf16: FnStrassenAddResidualBf16,
    pub scale_bf16: FnStrassenScaleBf16,
    pub cfg_blend_bf16: FnStrassenCfgBlendBf16,
    pub flash_sdpa_hd512_bf16: FnStrassenFlashSdpaHd512Bf16,
    pub flux2_unpatchify_bn_bf16: FnStrassenFlux2UnpatchifyBnBf16,
    // Optional vision & strict-FP32 ops (BiRefNet BF16 + DAT2 FP32); graceful degradation on older sidecars.
    pub add_bias_f32: Option<FnStrassenAddBiasF32>,
    pub layer_norm_affine_f32: Option<FnStrassenLayerNormAffineF32>,
    pub im2col_nchw_strip_f32: Option<FnStrassenIm2ColNchwStripF32>,
    pub bias_nhwc_to_nchw_strip_f32: Option<FnStrassenBiasNhwcToNchwStripF32>,
    pub depthwise_conv2d_bf16: Option<FnStrassenDepthwiseConv2d>,
    pub depthwise_conv2d_f32: Option<FnStrassenDepthwiseConv2d>,
    pub deform_im2col_bf16: Option<FnStrassenDeformIm2Col>,
    pub deform_im2col_f32: Option<FnStrassenDeformIm2Col>,
    pub window_attn_bf16: Option<FnStrassenWindowAttn>,
    pub window_attn_f32: Option<FnStrassenWindowAttn>,
    pub window_partition_shift_bf16: Option<FnStrassenWindowPartitionShift>,
    pub window_partition_shift_f32: Option<FnStrassenWindowPartitionShift>,
    pub window_unpartition_unshift_bf16: Option<FnStrassenWindowPartitionShift>,
    pub window_unpartition_unshift_f32: Option<FnStrassenWindowPartitionShift>,
    pub unary_bf16: Option<FnStrassenUnary>,
    pub unary_f32: Option<FnStrassenUnary>,
    pub batch_norm_eval_nchw_bf16: Option<FnStrassenBatchNormEvalNchw>,
    pub batch_norm_eval_nchw_f32: Option<FnStrassenBatchNormEvalNchw>,
    pub bilinear_interpolate_nchw_bf16: Option<FnStrassenBilinearInterpolateNchw>,
    pub bilinear_interpolate_nchw_f32: Option<FnStrassenBilinearInterpolateNchw>,
    pub bicubic_interpolate_nchw_bf16: Option<FnStrassenBilinearInterpolateNchw>,
    pub bicubic_interpolate_nchw_f32: Option<FnStrassenBilinearInterpolateNchw>,
    pub nchw_to_rgb8_bf16: Option<FnStrassenNchwToRgb8>,
    pub nchw_to_rgb8_f32: Option<FnStrassenNchwToRgb8>,
    pub mul_spatial_gate_nchw_bf16: Option<FnStrassenMulSpatialGateNchw>,
    pub mul_spatial_gate_nchw_f32: Option<FnStrassenMulSpatialGateNchw>,
    pub adaptive_avg_pool2d_1x1_bf16: Option<FnStrassenAdaptiveAvgPool2d1x1>,
    pub adaptive_avg_pool2d_1x1_f32: Option<FnStrassenAdaptiveAvgPool2d1x1>,
    pub mul_bf16: Option<FnStrassenMul>,
    pub mul_f32: Option<FnStrassenMul>,
    pub l2_normalize_rows_f32: Option<FnStrassenL2NormalizeRowsF32>,
    pub scale_softmax_rows_f32: Option<FnStrassenScaleSoftmaxRowsF32>,
    pub aim_gate_fuse_f32: Option<FnStrassenAimGateFuseF32>,
    // Optional native FP16 VAE & Conv2d ops (graceful degradation on older sidecars).
    pub group_norm_f16: Option<FnStrassenGroupNormBf16>,
    pub im2col_nchw_strip_f16: Option<FnStrassenIm2ColNchwStripBf16>,
    pub bias_nhwc_to_nchw_strip_f16: Option<FnStrassenBiasNhwcToNchwStripBf16>,
    pub add_bias_f16: Option<FnStrassenAddBiasBf16>,
    pub add_nchw_bias_f16: Option<FnStrassenAddNchwBiasBf16>,
    pub layer_norm_affine_f16: Option<FnStrassenLayerNormAffineBf16>,
    pub add_residual_f16: Option<FnStrassenAddResidualBf16>,
    pub scale_f16: Option<FnStrassenScaleBf16>,
    pub flash_sdpa_hd512_f16: Option<FnStrassenFlashSdpaHd512Bf16>,
    pub depthwise_conv2d_f16: Option<FnStrassenDepthwiseConv2d>,
    pub unary_f16: Option<FnStrassenUnary>,
    pub batch_norm_eval_nchw_f16: Option<FnStrassenBatchNormEvalNchw>,
    pub bilinear_interpolate_nchw_f16: Option<FnStrassenBilinearInterpolateNchw>,
    pub bicubic_interpolate_nchw_f16: Option<FnStrassenBilinearInterpolateNchw>,
    pub nchw_to_rgb8_f16: Option<FnStrassenNchwToRgb8>,
    pub mul_spatial_gate_nchw_f16: Option<FnStrassenMulSpatialGateNchw>,
    pub adaptive_avg_pool2d_1x1_f16: Option<FnStrassenAdaptiveAvgPool2d1x1>,
    pub mul_f16: Option<FnStrassenMul>,
}

#[cfg(feature = "cuda")]
impl StrassenConvVaeBundle {
    fn try_from_table(table: &RawKernelTable) -> Option<Self> {
            Some(Self {
                group_norm_bf16: table.group_norm_bf16?,
                im2col_nchw_strip_bf16: table.im2col_bf16?,
                bias_nhwc_to_nchw_strip_bf16: table.nhwc_to_nchw_add_bias_bf16?,
                nchw_to_nhwc_bf16: table.nchw_to_nhwc_bf16?,
                nhwc_to_nchw_bf16: table.nhwc_to_nchw_bf16?,
                add_bias_bf16: table.add_bias_bf16?,
                add_nchw_bias_bf16: table.add_bias_nchw_bf16,
                layer_norm_affine_bf16: table.layer_norm_bf16?,
                geglu_bf16: table.geglu_bf16?,
                broadcast_time_emb_add_bf16: table.add_timestep_embedding_bf16?,
                upsample_nearest_2x_bf16: table.upsample_nearest_2x_bf16?,
                channel_concat_bf16: table.concat_channels_bf16?,
                add_residual_bf16: table.add_bf16?,
                scale_bf16: table.scale_bf16?,
                cfg_blend_bf16: table.cfg_blend_bf16?,
                flash_sdpa_hd512_bf16: table.flash_attention_d512_bf16?,
                flux2_unpatchify_bn_bf16: table.flux2_vae_unpatchify_bf16?,
                add_bias_f32: table.add_bias_f32,
                layer_norm_affine_f32: table.layer_norm_f32,
                im2col_nchw_strip_f32: table.im2col_f32,
                bias_nhwc_to_nchw_strip_f32: table.nhwc_to_nchw_add_bias_f32,
                depthwise_conv2d_bf16: table.conv2d_depthwise_bf16,
                depthwise_conv2d_f32: table.conv2d_depthwise_f32,
                deform_im2col_bf16: table.deformable_im2col_bf16,
                deform_im2col_f32: table.deformable_im2col_f32,
                window_attn_bf16: table.window_attention_bf16,
                window_attn_f32: table.window_attention_f32,
                window_partition_shift_bf16: table.window_partition_bf16,
                window_partition_shift_f32: table.window_partition_f32,
                window_unpartition_unshift_bf16: table.window_reverse_bf16,
                window_unpartition_unshift_f32: table.window_reverse_f32,
                unary_bf16: table.unary_activation_bf16,
                unary_f32: table.unary_activation_f32,
                batch_norm_eval_nchw_bf16: table.batch_norm_eval_bf16,
                batch_norm_eval_nchw_f32: table.batch_norm_eval_f32,
                bilinear_interpolate_nchw_bf16: table.interpolate_bilinear_bf16,
                bilinear_interpolate_nchw_f32: table.interpolate_bilinear_f32,
                bicubic_interpolate_nchw_bf16: table.interpolate_bicubic_bf16,
                bicubic_interpolate_nchw_f32: table.interpolate_bicubic_f32,
                nchw_to_rgb8_bf16: table.nchw_to_rgb8_bf16,
                nchw_to_rgb8_f32: table.nchw_to_rgb8_f32,
                mul_spatial_gate_nchw_bf16: table.spatial_gate_bf16,
                mul_spatial_gate_nchw_f32: table.spatial_gate_f32,
                adaptive_avg_pool2d_1x1_bf16: table.global_avg_pool2d_bf16,
                adaptive_avg_pool2d_1x1_f32: table.global_avg_pool2d_f32,
                mul_bf16: table.mul_bf16,
                mul_f32: table.mul_f32,
                l2_normalize_rows_f32: table.l2_normalize_f32,
                scale_softmax_rows_f32: table.scaled_softmax_f32,
                aim_gate_fuse_f32: table.dat2_aim_gate_f32,
                group_norm_f16: table.group_norm_f16,
                im2col_nchw_strip_f16: table.im2col_f16,
                bias_nhwc_to_nchw_strip_f16: table.nhwc_to_nchw_add_bias_f16,
                add_bias_f16: table.add_bias_f16,
                add_nchw_bias_f16: table.add_bias_nchw_f16,
                layer_norm_affine_f16: table.layer_norm_f16,
                add_residual_f16: table.add_f16,
                scale_f16: table.scale_f16,
                flash_sdpa_hd512_f16: table.flash_attention_d512_f16,
                depthwise_conv2d_f16: table.conv2d_depthwise_f16,
                unary_f16: table.unary_activation_f16,
                batch_norm_eval_nchw_f16: table.batch_norm_eval_f16,
                bilinear_interpolate_nchw_f16: table.interpolate_bilinear_f16,
                bicubic_interpolate_nchw_f16: table.interpolate_bicubic_f16,
                nchw_to_rgb8_f16: table.nchw_to_rgb8_f16,
                mul_spatial_gate_nchw_f16: table.spatial_gate_f16,
                adaptive_avg_pool2d_1x1_f16: table.global_avg_pool2d_f16,
                mul_f16: table.mul_f16,
            })
    }
}

/// Resolved function-pointer table for the BF16 elementwise / norm / RoPE / SDPA / Euler
/// kernels compiled from `crates/strassen/csrc/strassen_elementwise.cu`.
///
/// Deliberately neither `Clone` nor `Copy` and held privately inside [`KernelSidecarBundle`]
/// so resolved function pointers can never outlive the loaded `Library`.
#[cfg(feature = "cuda")]
pub struct StrassenElementwiseBundle {
    pub rms_norm_bf16: FnStrassenRmsNormBf16,
    pub qk_rms_norm_bf16: FnStrassenQkRmsNormBf16,
    pub silu_bf16: FnStrassenSiluBf16,
    pub silu_mul_bf16: FnStrassenSiluMulBf16,
    pub rope_4d_bf16: FnStrassenRope4dBf16,
    pub flash_sdpa_bf16: FnStrassenFlashSdpaBf16,
    pub flash_sdpa_bf16_scalar: Option<FnStrassenFlashSdpaBf16>,
    /// Optional consumer GeForce FP16-accum FlashAttention-2 (`attn/flash_attention_fp16acc.cu`).
    pub flash_sdpa_bf16_fp16acc: Option<FnStrassenFlashSdpaBf16>,
    pub euler_step_bf16: FnStrassenEulerStepBf16,
    pub add_bias_bf16: Option<FnStrassenAddBiasBf16>,
    // Optional xs-234 Slice 1 single-pass fused pre/post epilogue kernels (graceful fallback if absent).
    pub fused_adaln_rmsnorm_bf16: Option<FnStrassenFusedAdalnRmsNormBf16>,
    pub fused_adaln_layernorm_bf16: Option<FnStrassenFusedAdalnLayerNormBf16>,
    // Optional `comfy-kitchen v0.2.44` `ops/adaln.cu` fused LayerNorm/RMSNorm AdaLN (#349).
    pub ck_adaln_bf16: Option<FnStrassenCkAdalnBf16>,
    pub ck_rms_adaln_bf16: Option<FnStrassenCkAdalnBf16>,
    pub fused_gate_residual_bf16: Option<FnStrassenFusedGateResidualBf16>,
    pub fused_tanh_gate_residual_bf16: Option<FnStrassenFusedTanhGateResidualBf16>,
    pub fused_qk_rmsnorm_rope_bf16: Option<FnStrassenFusedQkRmsNormRopeBf16>,
    pub fused_rmsnorm_rope_split_per_head_bf16:
        Option<FnStrassenFusedRmsNormRopeSplitPerHeadBf16>,
    // Optional xs-238 Tier 1/2 BF16 ops (graceful fallback if older sidecar loaded).
    pub clamp_bf16_inplace: Option<FnStrassenClampBf16Inplace>,
    pub zero_center_rms_norm_bf16: Option<FnStrassenZeroCenterRmsNormBf16>,
    pub situ_bf16: Option<FnStrassenSituBf16>,
    pub sigmoid_mul_bf16: Option<FnStrassenSigmoidMulBf16>,
    pub row_softmax_bf16: Option<FnStrassenRowSoftmaxBf16>,
    // Optional MoE gather/combine & GPU-native routing / Grouped GEMM kernels.
    pub gather_rows_bf16: Option<FnStrassenGatherRowsBf16>,
    pub moe_combine_bf16: Option<FnStrassenMoeCombineBf16>,
    pub moe_route_topk_f32: Option<FnStrassenMoeRouteTopkF32>,
    pub moe_permute_indices_i32: Option<FnStrassenMoePermuteIndicesI32>,
    pub moe_grouped_gemm_bf16: Option<FnStrassenMoeGroupedGemmBf16>,
    pub moe_grouped_gemm_swiglu_bf16: Option<FnStrassenMoeGroupedGemmSwigluBf16>,
    // Optional cr-369 / cr-370 CUDA C++20 fused block kernels (`qkv_norm_rope_quantize.cu`).
    pub fused_blocks_workspace_bytes: Option<FnStrassenFusedBlocksWorkspaceBytes>,
    pub fused_qkv_norm_rope_bf16: Option<FnStrassenFusedQkvNormRopeBf16>,
    pub fused_qkv_norm_rope_quant_int8: Option<FnStrassenFusedQkvNormRopeQuantInt8>,
    pub fused_residual_rmsnorm_adaln_bf16: Option<FnStrassenFusedResidualRmsNormAdalnBf16>,
    pub fused_residual_rmsnorm_adaln_fp8: Option<FnStrassenFusedResidualRmsNormAdalnFp8>,
    // Optional native FP16 elementwise / norm / SDPA ops (graceful fallback on older sidecars).
    pub rms_norm_f16: Option<FnStrassenRmsNormBf16>,
    pub silu_f16: Option<FnStrassenSiluBf16>,
    pub flash_sdpa_f16_scalar: Option<FnStrassenFlashSdpaBf16>,
    pub add_bias_f16: Option<FnStrassenAddBiasBf16>,
    pub affine_modulate_f16: Option<FnStrassenAffineModulateBf16>,
    pub attn_head_gate_f16: Option<FnStrassenAttnHeadGateBf16>,
    pub fused_adaln_rmsnorm_f16: Option<FnStrassenFusedAdalnRmsNormBf16>,
    pub fused_adaln_layernorm_f16: Option<FnStrassenFusedAdalnLayerNormBf16>,
    pub fused_gate_residual_f16: Option<FnStrassenFusedGateResidualBf16>,
    pub fused_tanh_gate_residual_f16: Option<FnStrassenFusedTanhGateResidualBf16>,
    pub clamp_f16_inplace: Option<FnStrassenClampBf16Inplace>,
    pub zero_center_rms_norm_f16: Option<FnStrassenZeroCenterRmsNormBf16>,
    pub row_softmax_f16: Option<FnStrassenRowSoftmaxBf16>,
}

#[cfg(feature = "cuda")]
impl StrassenElementwiseBundle {
    fn try_from_table(table: &RawKernelTable) -> Option<Self> {
            Some(Self {
                rms_norm_bf16: table.rms_norm_bf16?,
                qk_rms_norm_bf16: table.qk_rms_norm_bf16?,
                silu_bf16: table.silu_bf16?,
                silu_mul_bf16: table.swiglu_bf16?,
                rope_4d_bf16: table.rope_4d_bf16?,
                flash_sdpa_bf16: table.flash_attention_d128?,
                flash_sdpa_bf16_scalar: table.flash_attention_bf16,
                flash_sdpa_bf16_fp16acc: table.flash_attention_fp16acc,
                euler_step_bf16: table.euler_step_bf16?,
                add_bias_bf16: table.add_bias_bf16,
                fused_adaln_rmsnorm_bf16: table.adaln_rms_norm_bf16,
                fused_adaln_layernorm_bf16: table.adaln_layer_norm_bf16,
                ck_adaln_bf16: table.ck_adaln_layer_norm_bf16,
                ck_rms_adaln_bf16: table.ck_adaln_rms_norm_bf16,
                fused_gate_residual_bf16: table.gated_residual_bf16,
                fused_tanh_gate_residual_bf16: table.tanh_gated_residual_bf16,
                fused_qk_rmsnorm_rope_bf16: table.qk_norm_rope_bf16,
                fused_rmsnorm_rope_split_per_head_bf16: table.qk_norm_rope_split_per_head_bf16,
                clamp_bf16_inplace: table.clamp_bf16,
                zero_center_rms_norm_bf16: table.rms_norm_zero_centered_bf16,
                situ_bf16: table.situ_bf16,
                sigmoid_mul_bf16: table.sigmoid_gate_bf16,
                row_softmax_bf16: table.softmax_bf16,
                gather_rows_bf16: table.gather_rows_bf16,
                moe_combine_bf16: table.moe_combine,
                moe_route_topk_f32: table.moe_topk_softmax,
                moe_permute_indices_i32: table.moe_permute,
                moe_grouped_gemm_bf16: table.moe_grouped_gemm,
                moe_grouped_gemm_swiglu_bf16: table.moe_grouped_gemm_swiglu,
                fused_blocks_workspace_bytes: table.qkv_norm_rope_quantize_workspace_bytes,
                fused_qkv_norm_rope_bf16: table.qkv_norm_rope_bf16,
                fused_qkv_norm_rope_quant_int8: table.qkv_norm_rope_quantize_int8,
                fused_residual_rmsnorm_adaln_bf16: table.residual_rms_norm_adaln_bf16,
                fused_residual_rmsnorm_adaln_fp8: table.residual_rms_norm_adaln_quantize_fp8,
                rms_norm_f16: table.rms_norm_f16,
                silu_f16: table.silu_f16,
                flash_sdpa_f16_scalar: table.flash_attention_f16,
                add_bias_f16: table.add_bias_f16,
                affine_modulate_f16: table.modulate_f16,
                attn_head_gate_f16: table.attention_head_gate_f16,
                fused_adaln_rmsnorm_f16: table.adaln_rms_norm_f16,
                fused_adaln_layernorm_f16: table.adaln_layer_norm_f16,
                fused_gate_residual_f16: table.gated_residual_f16,
                fused_tanh_gate_residual_f16: table.tanh_gated_residual_f16,
                clamp_f16_inplace: table.clamp_f16,
                zero_center_rms_norm_f16: table.rms_norm_zero_centered_f16,
                row_softmax_f16: table.softmax_f16,
            })
    }
}

/// Optional runtime-loaded cuDNN 9 Flash SDPA & NHWC Graph Tensor Core Conv2d function table
/// exported by `crates/strassen/csrc/cudnn.cu`.
///
/// Deliberately neither `Clone` nor `Copy` and held privately inside [`KernelSidecarBundle`]
/// so resolved function pointers can never outlive the loaded `Library`.
#[cfg(feature = "cuda")]
pub struct StrassenCudnnBundle {
    pub sdpa_available: FnStrassenCudnnAvailable,
    pub sdpa_prepare: FnStrassenCudnnSdpaPrepare,
    pub sdpa_bf16: FnStrassenFlashSdpaBf16,
    pub sdpa_causal_prepare: Option<FnStrassenCudnnSdpaPrepare>,
    pub sdpa_causal_bf16: Option<FnStrassenFlashSdpaBf16>,
    pub sdpa_bf16_ex: Option<FnStrassenCudnnSdpaBf16Ex>,
    pub scratch_generation: Option<FnStrassenCudnnScratchGeneration>,
    pub release_scratch: Option<FnStrassenCudnnReleaseScratch>,
    pub set_external_workspace: Option<FnStrassenCudnnSetExternalWorkspace>,
    pub sdpa_workspace_bytes: Option<FnStrassenCudnnSdpaWorkspaceBytes>,
    pub conv2d_workspace_bytes: Option<FnStrassenCudnnConv2dWorkspaceBytes>,
    pub conv2d_available: Option<FnStrassenCudnnAvailable>,
    pub conv2d_prepare: Option<FnStrassenCudnnConv2dPrepare>,
    pub conv2d_bf16: Option<FnStrassenCudnnConv2dBf16>,
    pub conv2d_bf16_ex: Option<FnStrassenCudnnConv2dBf16Ex>,
    pub conv2d_nhwc_prepare: Option<FnStrassenCudnnConv2dPrepare>,
    pub conv2d_nhwc_bf16: Option<FnStrassenCudnnConv2dBf16>,
    pub conv3d_workspace_bytes: Option<FnStrassenCudnnConv3dWorkspaceBytes>,
    pub conv3d_ndhwc_bf16: Option<FnStrassenCudnnConv3dNdhwc>,
    pub conv3d_ndhwc_f32: Option<FnStrassenCudnnConv3dNdhwc>,
    pub conv3d_bf16_ex: Option<FnStrassenCudnnConv3dEx>,
    pub conv3d_f32_ex: Option<FnStrassenCudnnConv3dEx>,
    // Optional native FP16 cuDNN 9 SDPA, Conv2d, and Conv3d entrypoints.
    pub sdpa_f16: Option<FnStrassenFlashSdpaBf16>,
    pub sdpa_causal_f16: Option<FnStrassenFlashSdpaBf16>,
    pub sdpa_f16_ex: Option<FnStrassenCudnnSdpaBf16Ex>,
    pub sdpa_f16_workspace_bytes: Option<FnStrassenCudnnSdpaWorkspaceBytes>,
    pub conv2d_f16_workspace_bytes: Option<FnStrassenCudnnConv2dWorkspaceBytes>,
    pub conv2d_f16: Option<FnStrassenCudnnConv2dBf16>,
    pub conv2d_f16_ex: Option<FnStrassenCudnnConv2dBf16Ex>,
    pub conv2d_nhwc_f16: Option<FnStrassenCudnnConv2dBf16>,
    pub conv3d_ndhwc_f16: Option<FnStrassenCudnnConv3dNdhwc>,
    pub conv3d_f16_ex: Option<FnStrassenCudnnConv3dEx>,
}

#[cfg(feature = "cuda")]
impl StrassenCudnnBundle {
    fn try_from_table(table: &RawKernelTable) -> Option<Self> {
            Some(Self {
                sdpa_available: table.cudnn_sdpa_available?,
                sdpa_prepare: table.cudnn_sdpa_prepare?,
                sdpa_bf16: table.cudnn_sdpa_bf16?,
                sdpa_causal_prepare: table.cudnn_sdpa_causal_prepare,
                sdpa_causal_bf16: table.cudnn_sdpa_causal_bf16,
                sdpa_bf16_ex: table.cudnn_sdpa_bf16_ex,
                scratch_generation: table.cudnn_scratch_generation,
                release_scratch: table.cudnn_release_scratch,
                set_external_workspace: table.cudnn_set_external_workspace,
                sdpa_workspace_bytes: table.cudnn_sdpa_workspace_bytes,
                conv2d_workspace_bytes: table.cudnn_conv2d_workspace_bytes,
                conv2d_available: table.cudnn_conv2d_available,
                conv2d_prepare: table.cudnn_conv2d_prepare,
                conv2d_bf16: table.cudnn_conv2d_bf16,
                conv2d_bf16_ex: table.cudnn_conv2d_bf16_ex,
                conv2d_nhwc_prepare: table.cudnn_conv2d_nhwc_prepare,
                conv2d_nhwc_bf16: table.cudnn_conv2d_nhwc_bf16,
                conv3d_workspace_bytes: table.cudnn_conv3d_workspace_bytes,
                conv3d_ndhwc_bf16: table.cudnn_conv3d_ndhwc_bf16,
                conv3d_ndhwc_f32: table.cudnn_conv3d_ndhwc_f32,
                conv3d_bf16_ex: table.cudnn_conv3d_bf16_ex,
                conv3d_f32_ex: table.cudnn_conv3d_f32_ex,
                sdpa_f16: table.cudnn_sdpa_f16,
                sdpa_causal_f16: table.cudnn_sdpa_causal_f16,
                sdpa_f16_ex: table.cudnn_sdpa_f16_ex,
                sdpa_f16_workspace_bytes: table.cudnn_sdpa_f16_workspace_bytes,
                conv2d_f16_workspace_bytes: table.cudnn_conv2d_f16_workspace_bytes,
                conv2d_f16: table.cudnn_conv2d_f16,
                conv2d_f16_ex: table.cudnn_conv2d_f16_ex,
                conv2d_nhwc_f16: table.cudnn_conv2d_nhwc_f16,
                conv3d_ndhwc_f16: table.cudnn_conv3d_ndhwc_f16,
                conv3d_f16_ex: table.cudnn_conv3d_f16_ex,
            })
    }
}

/// Optional quantized/TMA/SVDQ/Conv8/RMS-RoPE function table resolved from `strassen_cozy_shim.cu`
/// (and `cozy_*` exports) inside `libstrassen_kernels_sm{arch}.so`.
///
/// Deliberately neither `Clone` nor `Copy` and held privately inside [`KernelSidecarBundle`]
/// so resolved function pointers can never outlive the loaded `Library`.
#[cfg(feature = "cuda")]
pub struct StrassenQuantOpsBundle {
    pub int8_rotate_quantize: Option<FnCozyInt8RotateQuantize>,
    pub int8_rotate_quantize_prologue: Option<FnCozyInt8RotateQuantize>,
    pub int8_mma_sync_gemm: Option<FnCozyInt8MmaSyncGemm>,
    pub int8_tma_gemm: Option<FnStrassenInt8TmaGemm>,
    pub int8_gemv: Option<FnCozyInt8Gemv>,
    pub fp8_quantize: Option<FnCozyFp8Quantize>,
    pub fp8_gemm: Option<FnStrassenFp8Gemm>,
    pub cutlass_fp8_gemm_evt_workspace_bytes:
        Option<FnStrassenCutlassFp8GemmEvtWorkspaceBytes>,
    pub cutlass_fp8_gemm_evt_res_gate_sm120:
        Option<FnStrassenCutlassFp8GemmEvtResGateSm120>,
    pub svdq_quantize: Option<FnCozySvdqQuantize>,
    pub svdq_gemm: Option<FnCozySvdqGemm>,
    pub w4a8_gemm: Option<FnStrassenW4A8Gemm>,
    pub w4a8_unpack: Option<FnStrassenW4A8Unpack>,
    pub nvfp4_gemm: Option<FnStrassenNvfp4Gemm>,
    pub nvfp4_sm100_available: Option<FnStrassenNvfp4Sm100Available>,
    pub nvfp4_sm100_workspace_bytes: Option<FnStrassenNvfp4Sm100WorkspaceBytes>,
    pub nvfp4_sm100_swizzled_scale_bytes: Option<FnStrassenNvfp4Sm100SwizzledScaleBytes>,
    pub nvfp4_sm100_swizzle_scales: Option<FnStrassenNvfp4Sm100SwizzleScales>,
    pub nvfp4_sm100_gemm: Option<FnStrassenNvfp4Sm100Gemm>,
    pub lora_bake_fp8_rowwise: Option<FnStrassenLoraBakeFp8Rowwise>,
    pub lora_bake_int8_convrot: Option<FnStrassenLoraBakeInt8Convrot>,
    pub lora_bake_nvfp4: Option<FnStrassenLoraBakeNvfp4>,
    pub lokr_expand_chunk: Option<FnStrassenLokrExpandChunk>,
    pub conv8: Option<FnStrassenConv8>,
    pub conv8_quant: Option<FnStrassenConv8Quant>,
    // Optional `comfy-kitchen v0.2.44` Wave 2 ops (resolved from `comfy_kitchen.cu`).
    pub ck_int8_gemm: Option<FnStrassenCkInt8Gemm>,
    pub ck_group_norm_pad3d_workspace_bytes: Option<FnStrassenCkGroupNormPad3dWorkspaceBytes>,
    pub ck_group_norm_stats3d: Option<FnStrassenCkGroupNormStats3d>,
    pub ck_group_norm_pad3d: Option<FnStrassenCkGroupNormPad3d>,
    pub ck_cutlass_conv3d_fp16: Option<FnStrassenCkCutlassConv3dFp16>,
}

/// Optional Category B Sol / INT8 attention + `comfy-kitchen` NA3D window attention function table
/// resolved from `crates/strassen/csrc/attn/` and `crates/strassen/csrc/comfy_kitchen.cu`.
/// All symbols are optional so older sidecars continue loading cleanly.
#[cfg(feature = "cuda")]
pub struct StrassenAttnSolBundle {
    pub attn_workspace_bytes: Option<FnStrassenAttnWorkspaceBytes>,
    pub attn_fwd: Option<FnStrassenAttnFwd>,
    pub workspace_bytes: Option<FnStrassenAttnSolWorkspaceBytes>,
    pub int8_dense_bf16: Option<FnStrassenAttnInt8DenseBf16>,
    pub sol_bf16: Option<FnStrassenAttnSolBf16>,
    pub na3d: Option<FnStrassenNa3d>,
    pub window_attention_na3d: Option<FnStrassenWindowAttentionNa3d>,
    pub ck_sage_workspace_bytes: Option<FnStrassenComfyKitchenSageWorkspaceBytes>,
    pub ck_sage_int8_bf16: Option<FnStrassenComfyKitchenSageInt8Bf16>,
}

#[cfg(feature = "cuda")]
impl StrassenAttnSolBundle {
    fn from_table(table: &RawKernelTable) -> Self {
        Self {
            attn_workspace_bytes: table.attention_workspace_bytes,
            attn_fwd: table.attention_forward,
            workspace_bytes: table.block_sparse_attention_workspace_bytes,
            int8_dense_bf16: table.attention_int8_mma,
            sol_bf16: table.block_sparse_attention_int8_mma,
            na3d: table.neighborhood_attention_3d,
            window_attention_na3d: table.window_attention_3d,
            ck_sage_workspace_bytes: table.ck_attention_int8_workspace_bytes,
            ck_sage_int8_bf16: table.ck_attention_int8_mma,
        }
    }
}

#[cfg(feature = "cuda")]
impl StrassenQuantOpsBundle {
    fn from_table(table: &RawKernelTable) -> Self {
            let int8_rotate_quantize = table.quantize_int8_hadamard;
            let int8_rotate_quantize_prologue = int8_rotate_quantize;
            let int8_gemv = table.gemv_int8_hadamard;
            let fp8_quantize = table.quantize_fp8_rowwise;
            let svdq_quantize = table.svdquant_quantize;
            let svdq_gemm = table.svdquant_gemm;
            let w4a8_gemm = table.gemm_w4a8_mma;
            let w4a8_unpack = table.w4a8_unpack;
            let nvfp4_gemm = table.gemm_nvfp4;
            let conv8 = table.conv3d_int8_mma;
            let conv8_quant = table.group_norm_silu_quantize_int8;
            Self {
                int8_rotate_quantize,
                int8_rotate_quantize_prologue,
                int8_mma_sync_gemm: table.gemm_int8_mma,
                int8_tma_gemm: table.gemm_int8_tma,
                int8_gemv,
                fp8_quantize,
                fp8_gemm: table.gemm_fp8_tma,
                cutlass_fp8_gemm_evt_workspace_bytes: table.gemm_fp8_gated_residual_tma_workspace_bytes,
                cutlass_fp8_gemm_evt_res_gate_sm120: table.gemm_fp8_gated_residual_tma,
                svdq_quantize,
                svdq_gemm,
                w4a8_gemm,
                w4a8_unpack,
                nvfp4_gemm,
                nvfp4_sm100_available: table.gemm_nvfp4_tcgen05_available,
                nvfp4_sm100_workspace_bytes: table.gemm_nvfp4_tcgen05_workspace_bytes,
                nvfp4_sm100_swizzled_scale_bytes: table.gemm_nvfp4_tcgen05_swizzled_scale_bytes,
                nvfp4_sm100_swizzle_scales: table.gemm_nvfp4_tcgen05_swizzle_scales,
                nvfp4_sm100_gemm: table.gemm_nvfp4_tcgen05,
                lora_bake_fp8_rowwise: table.lora_bake_fp8_rowwise,
                lora_bake_int8_convrot: table.lora_bake_int8_hadamard,
                lora_bake_nvfp4: table.lora_bake_nvfp4,
                lokr_expand_chunk: table.lokr_expand_chunk,
                conv8,
                conv8_quant,
                ck_int8_gemm: table.ck_gemm_int8_mma,
                ck_group_norm_pad3d_workspace_bytes: table.group_norm_silu_pad3d_workspace_bytes,
                ck_group_norm_stats3d: table.group_norm_stats_3d,
                ck_group_norm_pad3d: table.group_norm_silu_pad3d,
                ck_cutlass_conv3d_fp16: table.ck_conv3d_fp16,
        }
    }
}

/// Optional 4-for-1 MiniMax-H3 Video/Image VAE kernel bundle resolved from
/// `crates/strassen/csrc/strassen_vae_3d.cu`.
///
/// Deliberately neither `Clone` nor `Copy` and held privately inside [`KernelSidecarBundle`]
/// so resolved function pointers can never outlive the loaded `Library`.
#[cfg(feature = "cuda")]
pub struct StrassenVae3dBundle {
    pub causal_pad3d_bf16_f32: FnStrassenCausalPad3dBf16F32,
    pub rmsnorm_fp32: FnStrassenRmsNormFp32,
    pub layerscale_residual_bf16_f32: FnStrassenLayerScaleResidualBf16F32,
    pub vit_rope_nd_f32_bf16: FnStrassenVitRopeNdF32Bf16,
    // Optional xs-238 ops (resolved when sidecar includes PR-K1 kernels).
    pub cast_dtype: Option<FnStrassenCastDtype>,
    pub copy_strided: Option<FnStrassenCopyStrided>,
    pub conv3d_f32: Option<FnStrassenConv3dF32>,
    pub conv3d_bf16: Option<FnStrassenConv3dBf16>,
    pub conv3d_f16: Option<FnStrassenConv3dBf16>,
    pub layerscale_residual_f16_f32: Option<FnStrassenLayerScaleResidualF16F32>,
    pub zero_center_rms_norm_f32: Option<FnStrassenZeroCenterRmsNormF32>,
}

#[cfg(feature = "cuda")]
impl StrassenVae3dBundle {
    fn try_from_table(table: &RawKernelTable) -> Option<Self> {
            Some(Self {
                causal_pad3d_bf16_f32: table.causal_pad3d?,
                rmsnorm_fp32: table.rms_norm_f32?,
                layerscale_residual_bf16_f32: table.layer_scale_residual_bf16_f32?,
                vit_rope_nd_f32_bf16: table.rope_nd?,
                cast_dtype: table.cast,
                copy_strided: table.copy_strided,
                conv3d_f32: table.conv3d_f32,
                conv3d_bf16: table.conv3d_bf16,
                conv3d_f16: table.conv3d_f16,
                layerscale_residual_f16_f32: table.layer_scale_residual_f16_f32,
                zero_center_rms_norm_f32: table.rms_norm_zero_centered_f32,
            })
    }
}

/// Optional strict-FP32 Audio VAE / Vocoder kernel bundle resolved from
/// `crates/strassen/csrc/strassen_audio_f32.cu`.
///
/// Deliberately neither `Clone` nor `Copy` and held privately inside [`KernelSidecarBundle`]
/// so resolved function pointers can never outlive the loaded `Library`.
#[cfg(feature = "cuda")]
pub struct StrassenAudioF32Bundle {
    pub snake1d_f32: FnStrassenSnake1dF32,
    pub snake_beta_f32: FnStrassenSnakeBetaF32,
    pub conv1d_f32: FnStrassenConv1dF32,
    pub conv_transpose1d_f32: FnStrassenConvTranspose1dF32,
    // Optional xs-238 FP32 elementwise & resampling ops (resolved when sidecar includes PR-K1 kernels).
    pub add_f32_inplace: Option<FnStrassenAddF32Inplace>,
    pub scale_f32_inplace: Option<FnStrassenScaleF32Inplace>,
    pub clamp_f32_inplace: Option<FnStrassenClampF32Inplace>,
    pub silu_f32: Option<FnStrassenSiluF32>,
    pub pad_1d_replicate: Option<FnStrassenPad1dReplicate>,
    pub kaiser_sinc_resample1d_f32: Option<FnStrassenKaiserSincResample1dF32>,
    // Optional cuBLASLt-backed FP32 Conv1d / ConvTranspose1d helpers & F32 bias add.
    pub im2col_1d_f32: Option<FnStrassenIm2Col1dF32>,
    pub transpose_add_bias_1d_f32: Option<FnStrassenTransposeAddBias1dF32>,
    pub transpose_pack_1d_f32: Option<FnStrassenTransposePack1dF32>,
    pub col2im_1d_f32: Option<FnStrassenCol2Im1dF32>,
    pub conv1d_depthwise_f32: Option<FnStrassenConv1dDepthwiseF32>,
    pub add_bias_f32: Option<FnStrassenAddBiasF32>,
    pub add_nchw_bias_f32: Option<FnStrassenAddNchwBiasF32>,
}

#[cfg(feature = "cuda")]
impl StrassenAudioF32Bundle {
    fn try_from_table(table: &RawKernelTable) -> Option<Self> {
            Some(Self {
                snake1d_f32: table.snake_f32?,
                snake_beta_f32: table.snake_beta_f32?,
                conv1d_f32: table.conv1d_f32?,
                conv_transpose1d_f32: table.conv_transpose1d_f32?,
                add_f32_inplace: table.add_f32,
                scale_f32_inplace: table.scale_f32,
                clamp_f32_inplace: table.clamp_f32,
                silu_f32: table.silu_f32,
                pad_1d_replicate: table.pad_replicate_1d,
                kaiser_sinc_resample1d_f32: table.resample_1d_sinc_f32,
                im2col_1d_f32: table.im2col_1d_f32,
                transpose_add_bias_1d_f32: table.nlc_to_ncl_add_bias_f32,
                transpose_pack_1d_f32: table.ncl_to_nlc_f32,
                col2im_1d_f32: table.col2im_1d_f32,
                conv1d_depthwise_f32: table.conv1d_depthwise_f32,
                add_bias_f32: table.add_bias_f32,
                add_nchw_bias_f32: table.add_bias_nchw_f32,
            })
    }
}

/// Dynamically loaded handle to a per-SM C-ABI kernel sidecar shared library
/// (`libstrassen_kernels_sm{86,89,90,120}.so`, wrapping `strassen_elementwise.cu`, `cudnn.cu`,
/// `strassen_conv_vae.cu`, `strassen_vae_3d.cu`, `strassen_audio_f32.cu`, and optional
/// `cozy-runtime/kernels/csrc/` C++ host launchers via thin `extern "C"` shims — zero Python/PyTorch,
/// zero `include_bytes!`).
///
/// All resolved function pointers are kept private and borrowed strictly through `&self`
/// accessors inside `strassen` so no function pointer can ever outlive the backing `Library`.
/// Versioned C-ABI kernel function-pointer table exported as the sole public symbol
/// (`kernel_table`) from every per-SM CUDA sidecar (`csrc/include/kernel_table.h`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RawKernelTable {
    pub abi_version: u32,
    pub struct_size: u32,
    pub adaln_layer_norm_bf16: Option<FnStrassenFusedAdalnLayerNormBf16>,
    pub adaln_layer_norm_f16: Option<FnStrassenFusedAdalnLayerNormBf16>,
    pub adaln_rms_norm_bf16: Option<FnStrassenFusedAdalnRmsNormBf16>,
    pub adaln_rms_norm_f16: Option<FnStrassenFusedAdalnRmsNormBf16>,
    pub add_bf16: Option<FnStrassenAddResidualBf16>,
    pub add_bias_bf16: Option<FnStrassenAddBiasBf16>,
    pub add_bias_f16: Option<FnStrassenAddBiasBf16>,
    pub add_bias_f32: Option<FnStrassenAddBiasF32>,
    pub add_bias_nchw_bf16: Option<FnStrassenAddNchwBiasBf16>,
    pub add_bias_nchw_f16: Option<FnStrassenAddNchwBiasBf16>,
    pub add_bias_nchw_f32: Option<FnStrassenAddNchwBiasF32>,
    pub add_f16: Option<FnStrassenAddResidualBf16>,
    pub add_f32: Option<FnStrassenAddF32Inplace>,
    pub add_scale_shift_table_bf16: Option<FnStrassenAddTableModBf16>,
    pub add_timestep_embedding_bf16: Option<FnStrassenBroadcastTimeEmbAddBf16>,
    pub attention_forward: Option<FnStrassenAttnFwd>,
    pub attention_head_gate_bf16: Option<FnStrassenAttnHeadGateBf16>,
    pub attention_head_gate_f16: Option<FnStrassenAttnHeadGateBf16>,
    pub attention_int8_mma: Option<FnStrassenAttnInt8DenseBf16>,
    pub attention_workspace_bytes: Option<FnStrassenAttnWorkspaceBytes>,
    pub batch_norm_eval_bf16: Option<FnStrassenBatchNormEvalNchw>,
    pub batch_norm_eval_f16: Option<FnStrassenBatchNormEvalNchw>,
    pub batch_norm_eval_f32: Option<FnStrassenBatchNormEvalNchw>,
    pub block_sparse_attention_int8_mma: Option<FnStrassenAttnSolBf16>,
    pub block_sparse_attention_workspace_bytes: Option<FnStrassenAttnSolWorkspaceBytes>,
    pub cast: Option<FnStrassenCastDtype>,
    pub causal_pad3d: Option<FnStrassenCausalPad3dBf16F32>,
    pub cfg_blend_bf16: Option<FnStrassenCfgBlendBf16>,
    pub ck_adaln_layer_norm_bf16: Option<FnStrassenCkAdalnBf16>,
    pub ck_adaln_rms_norm_bf16: Option<FnStrassenCkAdalnBf16>,
    pub ck_attention_int8_mma: Option<FnStrassenComfyKitchenSageInt8Bf16>,
    pub ck_attention_int8_workspace_bytes: Option<FnStrassenComfyKitchenSageWorkspaceBytes>,
    pub ck_conv3d_fp16: Option<FnStrassenCkCutlassConv3dFp16>,
    pub ck_gemm_int8_mma: Option<FnStrassenCkInt8Gemm>,
    pub clamp_bf16: Option<FnStrassenClampBf16Inplace>,
    pub clamp_f16: Option<FnStrassenClampBf16Inplace>,
    pub clamp_f32: Option<FnStrassenClampF32Inplace>,
    pub col2im_1d_f32: Option<FnStrassenCol2Im1dF32>,
    pub concat_channels_bf16: Option<FnStrassenChannelConcatBf16>,
    pub conv1d_depthwise_f32: Option<FnStrassenConv1dDepthwiseF32>,
    pub conv1d_f32: Option<FnStrassenConv1dF32>,
    pub conv2d_depthwise_bf16: Option<FnStrassenDepthwiseConv2d>,
    pub conv2d_depthwise_f16: Option<FnStrassenDepthwiseConv2d>,
    pub conv2d_depthwise_f32: Option<FnStrassenDepthwiseConv2d>,
    pub conv3d_bf16: Option<FnStrassenConv3dBf16>,
    pub conv3d_f16: Option<FnStrassenConv3dBf16>,
    pub conv3d_f32: Option<FnStrassenConv3dF32>,
    pub conv3d_int8_mma: Option<FnStrassenConv8>,
    pub conv_transpose1d_f32: Option<FnStrassenConvTranspose1dF32>,
    pub copy_strided: Option<FnStrassenCopyStrided>,
    pub cudnn_conv2d_available: Option<FnStrassenCudnnAvailable>,
    pub cudnn_conv2d_bf16_ex: Option<FnStrassenCudnnConv2dBf16Ex>,
    pub cudnn_conv2d_bf16: Option<FnStrassenCudnnConv2dBf16>,
    pub cudnn_conv2d_f16_ex: Option<FnStrassenCudnnConv2dBf16Ex>,
    pub cudnn_conv2d_f16: Option<FnStrassenCudnnConv2dBf16>,
    pub cudnn_conv2d_f16_workspace_bytes: Option<FnStrassenCudnnConv2dWorkspaceBytes>,
    pub cudnn_conv2d_nhwc_bf16: Option<FnStrassenCudnnConv2dBf16>,
    pub cudnn_conv2d_nhwc_f16: Option<FnStrassenCudnnConv2dBf16>,
    pub cudnn_conv2d_nhwc_prepare: Option<FnStrassenCudnnConv2dPrepare>,
    pub cudnn_conv2d_prepare: Option<FnStrassenCudnnConv2dPrepare>,
    pub cudnn_conv2d_workspace_bytes: Option<FnStrassenCudnnConv2dWorkspaceBytes>,
    pub cudnn_conv3d_bf16_ex: Option<FnStrassenCudnnConv3dEx>,
    pub cudnn_conv3d_f16_ex: Option<FnStrassenCudnnConv3dEx>,
    pub cudnn_conv3d_f32_ex: Option<FnStrassenCudnnConv3dEx>,
    pub cudnn_conv3d_ndhwc_bf16: Option<FnStrassenCudnnConv3dNdhwc>,
    pub cudnn_conv3d_ndhwc_f16: Option<FnStrassenCudnnConv3dNdhwc>,
    pub cudnn_conv3d_ndhwc_f32: Option<FnStrassenCudnnConv3dNdhwc>,
    pub cudnn_conv3d_workspace_bytes: Option<FnStrassenCudnnConv3dWorkspaceBytes>,
    pub cudnn_release_scratch: Option<FnStrassenCudnnReleaseScratch>,
    pub cudnn_scratch_generation: Option<FnStrassenCudnnScratchGeneration>,
    pub cudnn_sdpa_available: Option<FnStrassenCudnnAvailable>,
    pub cudnn_sdpa_bf16_ex: Option<FnStrassenCudnnSdpaBf16Ex>,
    pub cudnn_sdpa_bf16: Option<FnStrassenFlashSdpaBf16>,
    pub cudnn_sdpa_causal_bf16: Option<FnStrassenFlashSdpaBf16>,
    pub cudnn_sdpa_causal_f16: Option<FnStrassenFlashSdpaBf16>,
    pub cudnn_sdpa_causal_prepare: Option<FnStrassenCudnnSdpaPrepare>,
    pub cudnn_sdpa_f16_ex: Option<FnStrassenCudnnSdpaBf16Ex>,
    pub cudnn_sdpa_f16: Option<FnStrassenFlashSdpaBf16>,
    pub cudnn_sdpa_f16_workspace_bytes: Option<FnStrassenCudnnSdpaWorkspaceBytes>,
    pub cudnn_sdpa_prepare: Option<FnStrassenCudnnSdpaPrepare>,
    pub cudnn_sdpa_workspace_bytes: Option<FnStrassenCudnnSdpaWorkspaceBytes>,
    pub cudnn_set_external_workspace: Option<FnStrassenCudnnSetExternalWorkspace>,
    pub dat2_aim_gate_f32: Option<FnStrassenAimGateFuseF32>,
    pub deformable_im2col_bf16: Option<FnStrassenDeformIm2Col>,
    pub deformable_im2col_f32: Option<FnStrassenDeformIm2Col>,
    pub euler_step_bf16: Option<FnStrassenEulerStepBf16>,
    pub flash_attention_bf16: Option<FnStrassenFlashSdpaBf16>,
    pub flash_attention_d128: Option<FnStrassenFlashSdpaBf16>,
    pub flash_attention_d512_bf16: Option<FnStrassenFlashSdpaHd512Bf16>,
    pub flash_attention_d512_f16: Option<FnStrassenFlashSdpaHd512Bf16>,
    pub flash_attention_f16: Option<FnStrassenFlashSdpaBf16>,
    pub flash_attention_fp16acc: Option<FnStrassenFlashSdpaBf16>,
    pub flux2_vae_unpatchify_bf16: Option<FnStrassenFlux2UnpatchifyBnBf16>,
    pub gated_residual_bf16: Option<FnStrassenFusedGateResidualBf16>,
    pub gated_residual_f16: Option<FnStrassenFusedGateResidualBf16>,
    pub gather_rows_bf16: Option<FnStrassenGatherRowsBf16>,
    pub geglu_bf16: Option<FnStrassenGegluBf16>,
    pub gelu_tanh_bf16: Option<FnStrassenGeluTanhBf16>,
    pub gemm_fp8_gated_residual_tma: Option<FnStrassenCutlassFp8GemmEvtResGateSm120>,
    pub gemm_fp8_gated_residual_tma_workspace_bytes: Option<FnStrassenCutlassFp8GemmEvtWorkspaceBytes>,
    pub gemm_fp8_tma: Option<FnStrassenFp8Gemm>,
    pub gemm_int8_mma: Option<FnCozyInt8MmaSyncGemm>,
    pub gemm_int8_tma: Option<FnStrassenInt8TmaGemm>,
    pub gemm_nvfp4: Option<FnStrassenNvfp4Gemm>,
    pub gemm_nvfp4_tcgen05_available: Option<FnStrassenNvfp4Sm100Available>,
    pub gemm_nvfp4_tcgen05: Option<FnStrassenNvfp4Sm100Gemm>,
    pub gemm_nvfp4_tcgen05_swizzled_scale_bytes: Option<FnStrassenNvfp4Sm100SwizzledScaleBytes>,
    pub gemm_nvfp4_tcgen05_swizzle_scales: Option<FnStrassenNvfp4Sm100SwizzleScales>,
    pub gemm_nvfp4_tcgen05_workspace_bytes: Option<FnStrassenNvfp4Sm100WorkspaceBytes>,
    pub gemm_w4a8_mma: Option<FnStrassenW4A8Gemm>,
    pub gemv_int8_hadamard: Option<FnCozyInt8Gemv>,
    pub global_avg_pool2d_bf16: Option<FnStrassenAdaptiveAvgPool2d1x1>,
    pub global_avg_pool2d_f16: Option<FnStrassenAdaptiveAvgPool2d1x1>,
    pub global_avg_pool2d_f32: Option<FnStrassenAdaptiveAvgPool2d1x1>,
    pub group_norm_bf16: Option<FnStrassenGroupNormBf16>,
    pub group_norm_f16: Option<FnStrassenGroupNormBf16>,
    pub group_norm_silu_pad3d: Option<FnStrassenCkGroupNormPad3d>,
    pub group_norm_silu_pad3d_workspace_bytes: Option<FnStrassenCkGroupNormPad3dWorkspaceBytes>,
    pub group_norm_silu_quantize_int8: Option<FnStrassenConv8Quant>,
    pub group_norm_stats_3d: Option<FnStrassenCkGroupNormStats3d>,
    pub im2col_1d_f32: Option<FnStrassenIm2Col1dF32>,
    pub im2col_bf16: Option<FnStrassenIm2ColNchwStripBf16>,
    pub im2col_f16: Option<FnStrassenIm2ColNchwStripBf16>,
    pub im2col_f32: Option<FnStrassenIm2ColNchwStripF32>,
    pub interpolate_bicubic_bf16: Option<FnStrassenBilinearInterpolateNchw>,
    pub interpolate_bicubic_f16: Option<FnStrassenBilinearInterpolateNchw>,
    pub interpolate_bicubic_f32: Option<FnStrassenBilinearInterpolateNchw>,
    pub interpolate_bilinear_bf16: Option<FnStrassenBilinearInterpolateNchw>,
    pub interpolate_bilinear_f16: Option<FnStrassenBilinearInterpolateNchw>,
    pub interpolate_bilinear_f32: Option<FnStrassenBilinearInterpolateNchw>,
    pub l2_normalize_f32: Option<FnStrassenL2NormalizeRowsF32>,
    pub layer_norm_bf16: Option<FnStrassenLayerNormAffineBf16>,
    pub layer_norm_f16: Option<FnStrassenLayerNormAffineBf16>,
    pub layer_norm_f32: Option<FnStrassenLayerNormAffineF32>,
    pub layer_scale_residual_bf16_f32: Option<FnStrassenLayerScaleResidualBf16F32>,
    pub layer_scale_residual_f16_f32: Option<FnStrassenLayerScaleResidualF16F32>,
    pub lokr_expand_chunk: Option<FnStrassenLokrExpandChunk>,
    pub lora_bake_fp8_rowwise: Option<FnStrassenLoraBakeFp8Rowwise>,
    pub lora_bake_int8_hadamard: Option<FnStrassenLoraBakeInt8Convrot>,
    pub lora_bake_nvfp4: Option<FnStrassenLoraBakeNvfp4>,
    pub modulate_bf16: Option<FnStrassenAffineModulateBf16>,
    pub modulate_f16: Option<FnStrassenAffineModulateBf16>,
    pub moe_combine: Option<FnStrassenMoeCombineBf16>,
    pub moe_grouped_gemm: Option<FnStrassenMoeGroupedGemmBf16>,
    pub moe_grouped_gemm_swiglu: Option<FnStrassenMoeGroupedGemmSwigluBf16>,
    pub moe_permute: Option<FnStrassenMoePermuteIndicesI32>,
    pub moe_topk_softmax: Option<FnStrassenMoeRouteTopkF32>,
    pub mul_bf16: Option<FnStrassenMul>,
    pub mul_f16: Option<FnStrassenMul>,
    pub mul_f32: Option<FnStrassenMul>,
    pub nchw_to_nhwc_bf16: Option<FnStrassenLayoutPermuteBf16>,
    pub nchw_to_rgb8_bf16: Option<FnStrassenNchwToRgb8>,
    pub nchw_to_rgb8_f16: Option<FnStrassenNchwToRgb8>,
    pub nchw_to_rgb8_f32: Option<FnStrassenNchwToRgb8>,
    pub ncl_to_nlc_f32: Option<FnStrassenTransposePack1dF32>,
    pub neighborhood_attention_3d: Option<FnStrassenNa3d>,
    pub nhwc_to_nchw_add_bias_bf16: Option<FnStrassenBiasNhwcToNchwStripBf16>,
    pub nhwc_to_nchw_add_bias_f16: Option<FnStrassenBiasNhwcToNchwStripBf16>,
    pub nhwc_to_nchw_add_bias_f32: Option<FnStrassenBiasNhwcToNchwStripF32>,
    pub nhwc_to_nchw_bf16: Option<FnStrassenLayoutPermuteBf16>,
    pub nlc_to_ncl_add_bias_f32: Option<FnStrassenTransposeAddBias1dF32>,
    pub pad_replicate_1d: Option<FnStrassenPad1dReplicate>,
    pub qk_norm_rope_bf16: Option<FnStrassenFusedQkRmsNormRopeBf16>,
    pub qk_norm_rope_split_per_head_bf16: Option<FnStrassenFusedRmsNormRopeSplitPerHeadBf16>,
    pub qk_rms_norm_bf16: Option<FnStrassenQkRmsNormBf16>,
    pub qkv_norm_rope_bf16: Option<FnStrassenFusedQkvNormRopeBf16>,
    pub qkv_norm_rope_quantize_int8: Option<FnStrassenFusedQkvNormRopeQuantInt8>,
    pub qkv_norm_rope_quantize_workspace_bytes: Option<FnStrassenFusedBlocksWorkspaceBytes>,
    pub quantize_fp8_rowwise: Option<FnCozyFp8Quantize>,
    pub quantize_int8_hadamard: Option<FnCozyInt8RotateQuantize>,
    pub resample_1d_sinc_f32: Option<FnStrassenKaiserSincResample1dF32>,
    pub residual_rms_norm_adaln_bf16: Option<FnStrassenFusedResidualRmsNormAdalnBf16>,
    pub residual_rms_norm_adaln_quantize_fp8: Option<FnStrassenFusedResidualRmsNormAdalnFp8>,
    pub rms_norm_bf16: Option<FnStrassenRmsNormBf16>,
    pub rms_norm_f16: Option<FnStrassenRmsNormBf16>,
    pub rms_norm_f32: Option<FnStrassenRmsNormFp32>,
    pub rms_norm_zero_centered_bf16: Option<FnStrassenZeroCenterRmsNormBf16>,
    pub rms_norm_zero_centered_f16: Option<FnStrassenZeroCenterRmsNormBf16>,
    pub rms_norm_zero_centered_f32: Option<FnStrassenZeroCenterRmsNormF32>,
    pub rope_4d_bf16: Option<FnStrassenRope4dBf16>,
    pub rope_nd: Option<FnStrassenVitRopeNdF32Bf16>,
    pub rope_split_per_head_bf16: Option<FnStrassenRopeSplitPerHeadBf16>,
    pub scale_bf16: Option<FnStrassenScaleBf16>,
    pub scaled_softmax_f32: Option<FnStrassenScaleSoftmaxRowsF32>,
    pub scale_f16: Option<FnStrassenScaleBf16>,
    pub scale_f32: Option<FnStrassenScaleF32Inplace>,
    pub sigmoid_gate_bf16: Option<FnStrassenSigmoidMulBf16>,
    pub silu_bf16: Option<FnStrassenSiluBf16>,
    pub silu_f16: Option<FnStrassenSiluBf16>,
    pub silu_f32: Option<FnStrassenSiluF32>,
    pub situ_bf16: Option<FnStrassenSituBf16>,
    pub snake_beta_f32: Option<FnStrassenSnakeBetaF32>,
    pub snake_f32: Option<FnStrassenSnake1dF32>,
    pub softmax_bf16: Option<FnStrassenRowSoftmaxBf16>,
    pub softmax_f16: Option<FnStrassenRowSoftmaxBf16>,
    pub spatial_gate_bf16: Option<FnStrassenMulSpatialGateNchw>,
    pub spatial_gate_f16: Option<FnStrassenMulSpatialGateNchw>,
    pub spatial_gate_f32: Option<FnStrassenMulSpatialGateNchw>,
    pub svdquant_gemm: Option<FnCozySvdqGemm>,
    pub svdquant_quantize: Option<FnCozySvdqQuantize>,
    pub swiglu_bf16: Option<FnStrassenSiluMulBf16>,
    pub tanh_gated_residual_bf16: Option<FnStrassenFusedTanhGateResidualBf16>,
    pub tanh_gated_residual_f16: Option<FnStrassenFusedTanhGateResidualBf16>,
    pub unary_activation_bf16: Option<FnStrassenUnary>,
    pub unary_activation_f16: Option<FnStrassenUnary>,
    pub unary_activation_f32: Option<FnStrassenUnary>,
    pub upsample_nearest_2x_bf16: Option<FnStrassenUpsampleNearest2xBf16>,
    pub w4a8_unpack: Option<FnStrassenW4A8Unpack>,
    pub window_attention_3d: Option<FnStrassenWindowAttentionNa3d>,
    pub window_attention_bf16: Option<FnStrassenWindowAttn>,
    pub window_attention_f32: Option<FnStrassenWindowAttn>,
    pub window_partition_bf16: Option<FnStrassenWindowPartitionShift>,
    pub window_partition_f32: Option<FnStrassenWindowPartitionShift>,
    pub window_reverse_bf16: Option<FnStrassenWindowPartitionShift>,
    pub window_reverse_f32: Option<FnStrassenWindowPartitionShift>,
}

impl RawKernelTable {
    /// Return an empty table with all function slots set to `None` (for tests).
    #[cfg(test)]
    fn empty() -> Self {
        Self {
            abi_version: SIDECAR_ABI_VERSION,
            struct_size: std::mem::size_of::<Self>() as u32,
            adaln_layer_norm_bf16: None,
            adaln_layer_norm_f16: None,
            adaln_rms_norm_bf16: None,
            adaln_rms_norm_f16: None,
            add_bf16: None,
            add_bias_bf16: None,
            add_bias_f16: None,
            add_bias_f32: None,
            add_bias_nchw_bf16: None,
            add_bias_nchw_f16: None,
            add_bias_nchw_f32: None,
            add_f16: None,
            add_f32: None,
            add_scale_shift_table_bf16: None,
            add_timestep_embedding_bf16: None,
            attention_forward: None,
            attention_head_gate_bf16: None,
            attention_head_gate_f16: None,
            attention_int8_mma: None,
            attention_workspace_bytes: None,
            batch_norm_eval_bf16: None,
            batch_norm_eval_f16: None,
            batch_norm_eval_f32: None,
            block_sparse_attention_int8_mma: None,
            block_sparse_attention_workspace_bytes: None,
            cast: None,
            causal_pad3d: None,
            cfg_blend_bf16: None,
            ck_adaln_layer_norm_bf16: None,
            ck_adaln_rms_norm_bf16: None,
            ck_attention_int8_mma: None,
            ck_attention_int8_workspace_bytes: None,
            ck_conv3d_fp16: None,
            ck_gemm_int8_mma: None,
            clamp_bf16: None,
            clamp_f16: None,
            clamp_f32: None,
            col2im_1d_f32: None,
            concat_channels_bf16: None,
            conv1d_depthwise_f32: None,
            conv1d_f32: None,
            conv2d_depthwise_bf16: None,
            conv2d_depthwise_f16: None,
            conv2d_depthwise_f32: None,
            conv3d_bf16: None,
            conv3d_f16: None,
            conv3d_f32: None,
            conv3d_int8_mma: None,
            conv_transpose1d_f32: None,
            copy_strided: None,
            cudnn_conv2d_available: None,
            cudnn_conv2d_bf16_ex: None,
            cudnn_conv2d_bf16: None,
            cudnn_conv2d_f16_ex: None,
            cudnn_conv2d_f16: None,
            cudnn_conv2d_f16_workspace_bytes: None,
            cudnn_conv2d_nhwc_bf16: None,
            cudnn_conv2d_nhwc_f16: None,
            cudnn_conv2d_nhwc_prepare: None,
            cudnn_conv2d_prepare: None,
            cudnn_conv2d_workspace_bytes: None,
            cudnn_conv3d_bf16_ex: None,
            cudnn_conv3d_f16_ex: None,
            cudnn_conv3d_f32_ex: None,
            cudnn_conv3d_ndhwc_bf16: None,
            cudnn_conv3d_ndhwc_f16: None,
            cudnn_conv3d_ndhwc_f32: None,
            cudnn_conv3d_workspace_bytes: None,
            cudnn_release_scratch: None,
            cudnn_scratch_generation: None,
            cudnn_sdpa_available: None,
            cudnn_sdpa_bf16_ex: None,
            cudnn_sdpa_bf16: None,
            cudnn_sdpa_causal_bf16: None,
            cudnn_sdpa_causal_f16: None,
            cudnn_sdpa_causal_prepare: None,
            cudnn_sdpa_f16_ex: None,
            cudnn_sdpa_f16: None,
            cudnn_sdpa_f16_workspace_bytes: None,
            cudnn_sdpa_prepare: None,
            cudnn_sdpa_workspace_bytes: None,
            cudnn_set_external_workspace: None,
            dat2_aim_gate_f32: None,
            deformable_im2col_bf16: None,
            deformable_im2col_f32: None,
            euler_step_bf16: None,
            flash_attention_bf16: None,
            flash_attention_d128: None,
            flash_attention_d512_bf16: None,
            flash_attention_d512_f16: None,
            flash_attention_f16: None,
            flash_attention_fp16acc: None,
            flux2_vae_unpatchify_bf16: None,
            gated_residual_bf16: None,
            gated_residual_f16: None,
            gather_rows_bf16: None,
            geglu_bf16: None,
            gelu_tanh_bf16: None,
            gemm_fp8_gated_residual_tma: None,
            gemm_fp8_gated_residual_tma_workspace_bytes: None,
            gemm_fp8_tma: None,
            gemm_int8_mma: None,
            gemm_int8_tma: None,
            gemm_nvfp4: None,
            gemm_nvfp4_tcgen05_available: None,
            gemm_nvfp4_tcgen05: None,
            gemm_nvfp4_tcgen05_swizzled_scale_bytes: None,
            gemm_nvfp4_tcgen05_swizzle_scales: None,
            gemm_nvfp4_tcgen05_workspace_bytes: None,
            gemm_w4a8_mma: None,
            gemv_int8_hadamard: None,
            global_avg_pool2d_bf16: None,
            global_avg_pool2d_f16: None,
            global_avg_pool2d_f32: None,
            group_norm_bf16: None,
            group_norm_f16: None,
            group_norm_silu_pad3d: None,
            group_norm_silu_pad3d_workspace_bytes: None,
            group_norm_silu_quantize_int8: None,
            group_norm_stats_3d: None,
            im2col_1d_f32: None,
            im2col_bf16: None,
            im2col_f16: None,
            im2col_f32: None,
            interpolate_bicubic_bf16: None,
            interpolate_bicubic_f16: None,
            interpolate_bicubic_f32: None,
            interpolate_bilinear_bf16: None,
            interpolate_bilinear_f16: None,
            interpolate_bilinear_f32: None,
            l2_normalize_f32: None,
            layer_norm_bf16: None,
            layer_norm_f16: None,
            layer_norm_f32: None,
            layer_scale_residual_bf16_f32: None,
            layer_scale_residual_f16_f32: None,
            lokr_expand_chunk: None,
            lora_bake_fp8_rowwise: None,
            lora_bake_int8_hadamard: None,
            lora_bake_nvfp4: None,
            modulate_bf16: None,
            modulate_f16: None,
            moe_combine: None,
            moe_grouped_gemm: None,
            moe_grouped_gemm_swiglu: None,
            moe_permute: None,
            moe_topk_softmax: None,
            mul_bf16: None,
            mul_f16: None,
            mul_f32: None,
            nchw_to_nhwc_bf16: None,
            nchw_to_rgb8_bf16: None,
            nchw_to_rgb8_f16: None,
            nchw_to_rgb8_f32: None,
            ncl_to_nlc_f32: None,
            neighborhood_attention_3d: None,
            nhwc_to_nchw_add_bias_bf16: None,
            nhwc_to_nchw_add_bias_f16: None,
            nhwc_to_nchw_add_bias_f32: None,
            nhwc_to_nchw_bf16: None,
            nlc_to_ncl_add_bias_f32: None,
            pad_replicate_1d: None,
            qk_norm_rope_bf16: None,
            qk_norm_rope_split_per_head_bf16: None,
            qk_rms_norm_bf16: None,
            qkv_norm_rope_bf16: None,
            qkv_norm_rope_quantize_int8: None,
            qkv_norm_rope_quantize_workspace_bytes: None,
            quantize_fp8_rowwise: None,
            quantize_int8_hadamard: None,
            resample_1d_sinc_f32: None,
            residual_rms_norm_adaln_bf16: None,
            residual_rms_norm_adaln_quantize_fp8: None,
            rms_norm_bf16: None,
            rms_norm_f16: None,
            rms_norm_f32: None,
            rms_norm_zero_centered_bf16: None,
            rms_norm_zero_centered_f16: None,
            rms_norm_zero_centered_f32: None,
            rope_4d_bf16: None,
            rope_nd: None,
            rope_split_per_head_bf16: None,
            scale_bf16: None,
            scaled_softmax_f32: None,
            scale_f16: None,
            scale_f32: None,
            sigmoid_gate_bf16: None,
            silu_bf16: None,
            silu_f16: None,
            silu_f32: None,
            situ_bf16: None,
            snake_beta_f32: None,
            snake_f32: None,
            softmax_bf16: None,
            softmax_f16: None,
            spatial_gate_bf16: None,
            spatial_gate_f16: None,
            spatial_gate_f32: None,
            svdquant_gemm: None,
            svdquant_quantize: None,
            swiglu_bf16: None,
            tanh_gated_residual_bf16: None,
            tanh_gated_residual_f16: None,
            unary_activation_bf16: None,
            unary_activation_f16: None,
            unary_activation_f32: None,
            upsample_nearest_2x_bf16: None,
            w4a8_unpack: None,
            window_attention_3d: None,
            window_attention_bf16: None,
            window_attention_f32: None,
            window_partition_bf16: None,
            window_partition_f32: None,
            window_reverse_bf16: None,
            window_reverse_f32: None,
        }
    }
}

/// Number of function-pointer slots in [`RawKernelTable`].
pub const KERNEL_TABLE_SLOT_COUNT: usize = 215;

/// Single exported symbol per sidecar returning the static [`RawKernelTable`].
pub type FnKernelTable = unsafe extern "C" fn() -> *const RawKernelTable;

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

/// Validate the required `kernel_table` ABI version reported by a loaded sidecar.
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
            "sidecar {} is missing required `kernel_table` export (expected v{SIDECAR_ABI_VERSION})",
            path.display()
        ))),
    }
}

/// Resolve the single exported `kernel_table()` symbol from `lib`, validate its `abi_version`
/// and `struct_size`, and copy the function-pointer table by value.
#[cfg(feature = "cuda")]
fn load_raw_kernel_table(lib: &Library, path: &Path) -> Result<RawKernelTable> {
    // SAFETY: `kernel_table` is the sole public `extern "C"` symbol exported by every
    // `crates/strassen-kernels/` sidecar (`csrc/include/kernel_table.h`), returning a pointer to
    // a static `KernelTable` struct whose first two fields are `(abi_version: u32, struct_size: u32)`.
    let ptr = unsafe {
        let Ok(func) = lib.get::<FnKernelTable>(b"kernel_table\0") else {
            return Err(Error::Kernel(format!(
                "sidecar {} is missing required `kernel_table` export (expected v{SIDECAR_ABI_VERSION})",
                path.display()
            )));
        };
        func()
    };
    if ptr.is_null() {
        return Err(Error::Kernel(format!(
            "sidecar {} returned null from `kernel_table()`",
            path.display()
        )));
    }
    // SAFETY: `ptr` is non-null and points to the static `KernelTable` header `(abi_version, struct_size)`
    // in `lib`; we validate both `abi_version` and `struct_size` before reading the full struct.
    let (abi_version, struct_size) = unsafe {
        (
            std::ptr::addr_of!((*ptr).abi_version).read(),
            std::ptr::addr_of!((*ptr).struct_size).read(),
        )
    };
    validate_sidecar_abi_version(Some(abi_version), path)?;
    let expected_size = std::mem::size_of::<RawKernelTable>();
    if (struct_size as usize) != expected_size {
        return Err(Error::Kernel(format!(
            "sidecar ABI struct_size mismatch for {}: expected {expected_size} bytes, got {struct_size} bytes",
            path.display()
        )));
    }
    // SAFETY: `abi_version == SIDECAR_ABI_VERSION` and `struct_size == size_of::<RawKernelTable>()`,
    // matching `csrc/include/kernel_table.h` field-for-field.
    Ok(unsafe { ptr.read() })
}

/// Dynamically open a Strassen kernel sidecar library at `path` and validate its
/// `kernel_table()` export against [`SIDECAR_ABI_VERSION`] and `size_of::<RawKernelTable>()`.
///
/// Fails closed if the library cannot be loaded, lacks the export, or reports a mismatched ABI version.
#[cfg(feature = "cuda")]
pub fn probe_sidecar_abi_version(path: &Path) -> Result<u32> {
    // SAFETY: Loading a staged/installed native Strassen kernel sidecar to probe its
    // single `kernel_table() -> *const RawKernelTable` export.
    let lib = unsafe { Library::new(path) }.map_err(|e| {
        Error::Kernel(format!(
            "failed to load Strassen kernel sidecar {}: {e}",
            path.display()
        ))
    })?;
    let table = load_raw_kernel_table(&lib, path)?;
    Ok(table.abi_version)
}

#[cfg(feature = "cuda")]
impl KernelSidecarBundle {
    /// Open a precompiled C-ABI kernel sidecar library and load every kernel launcher in a single
    /// `dlsym("kernel_table")` lookup (`xs-257` Rule 7).
    pub fn load(path: &Path) -> Result<Self> {
        // SAFETY: Loading a user/deployment-supplied native Strassen kernel library.
        let lib = unsafe { Library::new(path) }.map_err(|e| {
            Error::Kernel(format!(
                "failed to load Strassen kernel sidecar {}: {e}",
                path.display()
            ))
        })?;
        let table = load_raw_kernel_table(&lib, path)?;
        let elementwise = StrassenElementwiseBundle::try_from_table(&table);
        let cudnn = StrassenCudnnBundle::try_from_table(&table);
        let ltx_ops = StrassenLtxOpsBundle::try_from_table(&table);
        let conv_vae = StrassenConvVaeBundle::try_from_table(&table);
        let vae_3d = StrassenVae3dBundle::try_from_table(&table);
        let audio_f32 = StrassenAudioF32Bundle::try_from_table(&table);
        let attn_sol = StrassenAttnSolBundle::from_table(&table);
        let quant = StrassenQuantOpsBundle::from_table(&table);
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
    pub fn discover_and_load(arch: crate::SmArch) -> Result<Self> {
        let path = crate::discover_sidecar_path(arch).ok_or_else(|| {
            let searched: Vec<String> = crate::sidecar_search_candidates(arch)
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

    /// Whether the loaded sidecar exports `quantize_int8_hadamard` and `gemm_int8_mma`.
    #[inline]
    pub fn has_int8_convrot(&self) -> bool {
        self.quant.int8_rotate_quantize.is_some() && self.quant.int8_mma_sync_gemm.is_some()
    }

    /// Whether the loaded sidecar exports FP8 rowwise activation quantization (`quantize_fp8_rowwise` / `quantize_fp8_rowwise`).
    /// Exported unconditionally on Ada (`sm_89`) and newer so cuBLASLt `OUTER_VEC_32F` FP8 works even when CUTLASS `fp8_gemm` is absent.
    #[inline]
    pub fn has_fp8_quantize(&self) -> bool {
        self.quant.fp8_quantize.is_some()
    }

    /// Whether the loaded sidecar exports FP8 rowwise quantization + GEMM (`quantize_fp8_rowwise` + `gemm_fp8_tma`).
    #[inline]
    pub fn has_fp8_gemm(&self) -> bool {
        self.quant.fp8_quantize.is_some() && self.quant.fp8_gemm.is_some()
    }

    /// Whether the loaded sidecar exports the native CUTLASS 4.x `sm_120a` FP8 GEMM + Fused
    /// Residual/Gate EVT epilogue (`gemm_fp8_gated_residual_tma` +
    /// `gemm_fp8_gated_residual_tma_workspace_bytes`, cr-371).
    #[inline]
    pub fn has_cutlass_fp8_gemm_evt_sm120(&self) -> bool {
        self.quant.cutlass_fp8_gemm_evt_workspace_bytes.is_some()
            && self.quant.cutlass_fp8_gemm_evt_res_gate_sm120.is_some()
    }

    /// Whether the loaded sidecar exports the fused SwiGLU MoE Grouped GEMM
    /// (`moe_grouped_gemm_swiglu`, cr-372).
    #[inline]
    pub fn has_moe_grouped_gemm_swiglu(&self) -> bool {
        self.elementwise
            .as_ref()
            .is_some_and(|e| e.moe_grouped_gemm_swiglu_bf16.is_some())
    }

    /// Whether the loaded sidecar exports TMA INT8 GEMM (`gemm_int8_tma` + rotate quantizer).
    #[inline]
    pub fn has_int8_tma_gemm(&self) -> bool {
        self.quant.int8_rotate_quantize.is_some() && self.quant.int8_tma_gemm.is_some()
    }

    /// Whether the loaded sidecar exports low-batch (`M <= 4`) INT8 GEMV (`gemv_int8_hadamard` / `gemv_int8_hadamard`).
    #[inline]
    pub fn has_int8_gemv(&self) -> bool {
        self.quant.int8_gemv.is_some()
    }

    /// Whether the loaded sidecar exports Blackwell NVFP4 SVDQuant (`svdquant_quantize` + `svdquant_gemm`).
    #[inline]
    pub fn has_svdq(&self) -> bool {
        self.quant.svdq_quantize.is_some() && self.quant.svdq_gemm.is_some()
    }

    /// Whether the loaded sidecar exports group-16 W4A8 ConvRot-256 (`gemm_w4a8_mma` + rotate quantizer).
    #[inline]
    pub fn has_w4a8(&self) -> bool {
        self.quant.int8_rotate_quantize.is_some() && self.quant.w4a8_gemm.is_some()
    }

    /// Whether the loaded sidecar exports W4A8-to-INT8 weight unpack (`w4a8_unpack`).
    #[inline]
    pub fn has_w4a8_unpack(&self) -> bool {
        self.quant.w4a8_unpack.is_some()
    }

    /// Whether the loaded sidecar exports plain block-scaled NVFP4 GEMM (`gemm_nvfp4`).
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

    /// Whether the loaded sidecar exports `lora_bake_fp8_rowwise`.
    #[inline]
    pub fn has_lora_bake_fp8_rowwise(&self) -> bool {
        self.quant.lora_bake_fp8_rowwise.is_some()
    }

    /// Whether the loaded sidecar exports `lora_bake_int8_hadamard`.
    #[inline]
    pub fn has_lora_bake_int8_convrot(&self) -> bool {
        self.quant.lora_bake_int8_convrot.is_some()
    }

    /// Whether the loaded sidecar exports `lora_bake_nvfp4`.
    #[inline]
    pub fn has_lora_bake_nvfp4(&self) -> bool {
        self.quant.lora_bake_nvfp4.is_some()
    }

    /// Whether the loaded sidecar exports `lokr_expand_chunk`.
    #[inline]
    pub fn has_lokr_expand_chunk(&self) -> bool {
        self.quant.lokr_expand_chunk.is_some()
    }

    /// Whether the loaded sidecar exports NDHWC INT8 3D convolution (`conv3d_int8_mma` + `group_norm_silu_quantize_int8`).
    #[inline]
    pub fn has_conv8(&self) -> bool {
        self.quant.conv8.is_some() && self.quant.conv8_quant.is_some()
    }

    /// Whether the loaded sidecar exports fused Prologue INT8 rotate-quantize (`quantize_int8_hadamard`).
    #[inline]
    pub fn has_rotate_prologue(&self) -> bool {
        self.quant.int8_rotate_quantize_prologue.is_some()
    }

    /// Whether the loaded sidecar exports `gemv_int8_hadamard`, `quantize_fp8_rowwise`, or `cozy_svdq_*`.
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

    /// Whether the loaded sidecar exports `tanh_gated_residual_bf16` (`GateMode::Tanh`).
    #[inline]
    pub fn has_fused_tanh_gate_residual(&self) -> bool {
        self.elementwise
            .as_ref()
            .is_some_and(|e| e.fused_tanh_gate_residual_bf16.is_some())
    }

    /// Whether the loaded sidecar exports the cr-369 / cr-370 fused block kernels
    /// (`qkv_norm_rope_quantize.cu`).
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
    /// (`flash_attention_fp16acc` in `attn/flash_attention_fp16acc.cu`).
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

    /// Whether the loaded sidecar exports xs-238 `cast` (`F32 <-> BF16 <-> FP16`).
    #[inline]
    pub fn has_cast_dtype(&self) -> bool {
        self.vae_3d.as_ref().is_some_and(|v| v.cast_dtype.is_some())
    }

    /// Whether the loaded sidecar exports xs-238 ND strided `copy_strided`.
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

    /// Whether the loaded sidecar exports cuDNN 9 NHWC Graph Conv2d (`cudnn_conv2d_nhwc_bf16`).
    #[inline]
    pub fn has_cudnn_conv2d_nhwc(&self) -> bool {
        self.cudnn
            .as_ref()
            .is_some_and(|c| c.conv2d_nhwc_bf16.is_some() && c.conv2d_prepare.is_some())
    }

    /// Whether the loaded sidecar exports native FP16 cuDNN 9 NHWC Graph Conv2d (`cudnn_conv2d_nhwc_f16`).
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

    /// Whether the loaded sidecar exports `cudnn_scratch_generation`.
    #[inline]
    pub fn has_cudnn_scratch_generation(&self) -> bool {
        self.cudnn
            .as_ref()
            .is_some_and(|c| c.scratch_generation.is_some())
    }

    /// Whether the loaded sidecar exports `cudnn_release_scratch`.
    #[inline]
    pub fn has_cudnn_release_scratch(&self) -> bool {
        self.cudnn
            .as_ref()
            .is_some_and(|c| c.release_scratch.is_some())
    }

    /// Whether the loaded sidecar exports cuDNN 9 causal SDPA (`cudnn_sdpa_causal_bf16`).
    #[inline]
    pub fn has_cudnn_sdpa_causal(&self) -> bool {
        self.cudnn
            .as_ref()
            .is_some_and(|c| c.sdpa_causal_bf16.is_some())
    }

    /// Whether the loaded sidecar exports `softmax_bf16`.
    #[inline]
    pub fn has_row_softmax_bf16(&self) -> bool {
        self.elementwise
            .as_ref()
            .is_some_and(|e| e.row_softmax_bf16.is_some())
    }

    /// Whether the loaded sidecar exports `softmax_f16`.
    #[inline]
    pub fn has_row_softmax_f16(&self) -> bool {
        self.elementwise
            .as_ref()
            .is_some_and(|e| e.row_softmax_f16.is_some())
    }

    /// Whether the loaded sidecar exports `gather_rows_bf16` and `moe_combine`.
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

    /// Whether the loaded sidecar exports Category B dense INT8 attention (`csrc/custom/attention_int8_mma.cu`).
    #[inline]
    pub fn has_int8_attn(&self) -> bool {
        self.has_attn_fwd()
            || (self.attn_sol.workspace_bytes.is_some() && self.attn_sol.int8_dense_bf16.is_some())
    }

    /// Whether the loaded sidecar exports `comfy-kitchen` SageAttention INT8 dense compact-GQA symbols
    /// (`ck_attention_int8_workspace_bytes`, `ck_attention_int8_mma`).
    #[inline]
    pub fn has_ck_sage_int8_attn(&self) -> bool {
        self.attn_sol.ck_sage_workspace_bytes.is_some()
            && self.attn_sol.ck_sage_int8_bf16.is_some()
    }
    /// Borrow the optional Category B Sol/INT8 attention function table tied to `&self`.
    #[inline]
    pub fn attn_sol(&self) -> &StrassenAttnSolBundle {
        &self.attn_sol
    }

    /// Borrow the required BF16 elementwise/norm/RoPE/SDPA/Euler function table tied to `&self`.
    pub fn require_elementwise(&self) -> Result<&StrassenElementwiseBundle> {
        self.elementwise.as_ref().ok_or_else(|| {
            Error::Kernel(
                "loaded sidecar library is missing required strassen_*_bf16 symbols; rebuild with crates/strassen/scripts/build_sidecar.sh"
                    .into(),
            )
        })
    }

    /// Borrow the optional 4-for-1 H3 3D Video/2D ViT VAE function table tied to `&self`.
    pub fn require_vae_3d(&self) -> Result<&StrassenVae3dBundle> {
        self.vae_3d.as_ref().ok_or_else(|| {
            Error::Kernel(
                "loaded sidecar library is missing strassen_vae_3d symbols; rebuild with crates/strassen/scripts/build_sidecar.sh"
                    .into(),
            )
        })
    }

    /// Borrow the optional strict-FP32 Audio VAE / Vocoder function table tied to `&self`.
    #[inline]
    pub fn audio_f32(&self) -> Option<&StrassenAudioF32Bundle> {
        self.audio_f32.as_ref()
    }

    /// Borrow the optional strict-FP32 Audio VAE / Vocoder function table tied to `&self`.
    pub fn require_audio_f32(&self) -> Result<&StrassenAudioF32Bundle> {
        self.audio_f32.as_ref().ok_or_else(|| {
            Error::Kernel(
                "loaded sidecar library is missing strassen_audio_f32 symbols; rebuild with crates/strassen/scripts/build_sidecar.sh"
                    .into(),
            )
        })
    }

    /// Borrow the optional cuDNN 9 function table tied to `&self`.
    #[inline]
    pub fn cudnn(&self) -> Option<&StrassenCudnnBundle> {
        self.cudnn.as_ref()
    }

    /// Borrow the LTX-2.5 dual-stream BF16 kernel bundle tied to `&self`.
    pub fn require_ltx_ops(&self) -> Result<&StrassenLtxOpsBundle> {
        self.ltx_ops.as_ref().ok_or_else(|| {
            Error::Kernel(
                "loaded sidecar library is missing LTX-2.5 strassen_*_bf16 symbols; rebuild with crates/strassen/scripts/build_sidecar.sh"
                    .into(),
            )
        })
    }

    /// Borrow the required BF16 Conv2d/GroupNorm/LayerNorm/GEGLU/Upsample/VAE function table tied to `&self`.
    pub fn require_conv_vae(&self) -> Result<&StrassenConvVaeBundle> {
        self.conv_vae.as_ref().ok_or_else(|| {
            Error::Kernel(
                "loaded sidecar library is missing required strassen_conv_vae symbols; rebuild with crates/strassen/scripts/build_sidecar.sh"
                    .into(),
            )
        })
    }

    /// Borrow the optional quantized/TMA/SVDQ/Conv8/RMS-RoPE function table tied to `&self`.
    #[inline]
    pub fn quant(&self) -> &StrassenQuantOpsBundle {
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
            "StrassenLoraBakeDelta C-ABI layout must match lora_bake.cu"
        );
        assert_eq!(size_of::<FnStrassenW4A8Gemm>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenNvfp4Gemm>(), size_of::<usize>());
        // Category B block-sparse / INT8 / NA3D attention entrypoints
        assert_eq!(size_of::<FnStrassenAttnSolWorkspaceBytes>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenAttnInt8DenseBf16>(), size_of::<usize>());
        assert_eq!(size_of::<FnStrassenAttnSolBf16>(), size_of::<usize>());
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
        let ew_src = concat!(
            include_str!("../csrc/custom/norm.cu"),
            include_str!("../csrc/custom/adaln.cu"),
            include_str!("../csrc/custom/rope.cu"),
            include_str!("../csrc/custom/residual.cu"),
            include_str!("../csrc/custom/activation.cu"),
            include_str!("../csrc/custom/sampling.cu"),
            include_str!("../csrc/custom/flash_attention.cu"),
            include_str!("../csrc/custom/elementwise.cu"),
            include_str!("../csrc/custom/moe.cu"),
        );
        for sym in [
            "int adaln_rms_norm_bf16(",
            "int adaln_layer_norm_bf16(",
            "int gated_residual_bf16(",
            "int tanh_gated_residual_bf16(",
            "int qk_norm_rope_bf16(",
            "int qk_norm_rope_split_per_head_bf16(",
            "STRASSEN_EXPORT int clamp_bf16(",
            "STRASSEN_EXPORT int rms_norm_zero_centered_bf16(",
            "STRASSEN_EXPORT int situ_bf16(",
            "STRASSEN_EXPORT int sigmoid_gate_bf16(",
            "STRASSEN_EXPORT int softmax_bf16(",
            "STRASSEN_EXPORT int rms_norm_f16(",
            "STRASSEN_EXPORT int silu_f16(",
            "STRASSEN_EXPORT int flash_attention_f16(",
            "STRASSEN_EXPORT int add_bias_f16(",
            "STRASSEN_EXPORT int modulate_f16(",
            "STRASSEN_EXPORT int attention_head_gate_f16(",
            "STRASSEN_EXPORT int adaln_rms_norm_f16(",
            "STRASSEN_EXPORT int adaln_layer_norm_f16(",
            "STRASSEN_EXPORT int gated_residual_f16(",
            "STRASSEN_EXPORT int tanh_gated_residual_f16(",
            "STRASSEN_EXPORT int clamp_f16(",
            "STRASSEN_EXPORT int rms_norm_zero_centered_f16(",
            "STRASSEN_EXPORT int softmax_f16(",
            "STRASSEN_EXPORT int gather_rows_bf16(",
            "STRASSEN_EXPORT int moe_combine(",
            "STRASSEN_EXPORT uint32_t kernels_abi_version(",
        ] {
            assert!(
                ew_src.contains(sym),
                "split custom op sources missing expected C-ABI entrypoint `{sym}`"
            );
        }

        let vae3d_src = concat!(
            include_str!("../csrc/custom/conv3d.cu"),
            include_str!("../csrc/custom/norm.cu"),
            include_str!("../csrc/custom/residual.cu"),
            include_str!("../csrc/custom/rope.cu"),
            include_str!("../csrc/custom/layout.cu"),
        );
        for sym in [
            "STRASSEN_EXPORT int causal_pad3d(",
            "STRASSEN_EXPORT int rms_norm_f32(",
            "STRASSEN_EXPORT int layer_scale_residual_bf16_f32(",
            "STRASSEN_EXPORT int layer_scale_residual_f16_f32(",
            "STRASSEN_EXPORT int rope_nd(",
            "STRASSEN_EXPORT int cast(",
            "STRASSEN_EXPORT int copy_strided(",
            "STRASSEN_EXPORT int conv3d_f32(",
            "STRASSEN_EXPORT int conv3d_bf16(",
            "STRASSEN_EXPORT int conv3d_f16(",
            "STRASSEN_EXPORT int rms_norm_zero_centered_f32(",
        ] {
            assert!(
                vae3d_src.contains(sym),
                "split 3D VAE custom sources missing expected STRASSEN_EXPORT C-ABI entrypoint `{sym}`"
            );
        }

        let audio_src = concat!(
            include_str!("../csrc/custom/activation.cu"),
            include_str!("../csrc/custom/conv1d.cu"),
            include_str!("../csrc/custom/resample.cu"),
            include_str!("../csrc/custom/elementwise.cu"),
            include_str!("../csrc/custom/layout.cu"),
        );
        for sym in [
            "STRASSEN_EXPORT int snake_f32(",
            "STRASSEN_EXPORT int snake_beta_f32(",
            "STRASSEN_EXPORT int conv1d_f32(",
            "STRASSEN_EXPORT int conv_transpose1d_f32(",
            "STRASSEN_EXPORT int add_f32(",
            "STRASSEN_EXPORT int scale_f32(",
            "STRASSEN_EXPORT int clamp_f32(",
            "STRASSEN_EXPORT int silu_f32(",
            "STRASSEN_EXPORT int pad_replicate_1d(",
            "STRASSEN_EXPORT int resample_1d_sinc_f32(",
            "STRASSEN_EXPORT int im2col_1d_f32(",
            "STRASSEN_EXPORT int nlc_to_ncl_add_bias_f32(",
            "STRASSEN_EXPORT int ncl_to_nlc_f32(",
            "STRASSEN_EXPORT int col2im_1d_f32(",
            "STRASSEN_EXPORT int conv1d_depthwise_f32(",
            "STRASSEN_EXPORT int add_bias_nchw_f32(",
        ] {
            assert!(
                audio_src.contains(sym),
                "split audio F32 custom sources missing expected STRASSEN_EXPORT C-ABI entrypoint `{sym}`"
            );
        }

        let cudnn_src = include_str!("../csrc/shims/cudnn.cu");
        for sym in [
            "uint64_t cudnn_scratch_generation(",
            "int cudnn_set_external_workspace(",
            "int cudnn_release_scratch(",
            "int64_t cudnn_sdpa_workspace_bytes(",
            "int64_t cudnn_sdpa_f16_workspace_bytes(",
            "int cudnn_sdpa_causal_prepare(",
            "int cudnn_sdpa_causal_bf16(",
            "int cudnn_sdpa_f16(",
            "int cudnn_sdpa_causal_f16(",
            "int cudnn_sdpa_bf16_ex(",
            "int cudnn_sdpa_f16_ex(",
            "int cudnn_conv2d_available(",
            "int64_t cudnn_conv2d_workspace_bytes(",
            "int64_t cudnn_conv2d_f16_workspace_bytes(",
            "int cudnn_conv2d_prepare(",
            "int cudnn_conv2d_nhwc_prepare(",
            "int cudnn_conv2d_nhwc_bf16(",
            "int cudnn_conv2d_nhwc_f16(",
            "int cudnn_conv2d_bf16_ex(",
            "int cudnn_conv2d_f16_ex(",
            "int cudnn_conv2d_bf16(",
            "int cudnn_conv2d_f16(",
            "int64_t cudnn_conv3d_workspace_bytes(",
            "int cudnn_conv3d_ndhwc_bf16(",
            "int cudnn_conv3d_ndhwc_f16(",
            "int cudnn_conv3d_ndhwc_f32(",
            "int cudnn_conv3d_bf16_ex(",
            "int cudnn_conv3d_f16_ex(",
            "int cudnn_conv3d_f32_ex(",
        ] {
            assert!(
                cudnn_src.contains(sym),
                "shims/cudnn.cu is missing expected C-ABI entrypoint `{sym}`"
            );
        }
        for forbidden in ["cudaMalloc(", "cudaMallocAsync(", "cudaFree(", "cudaFreeAsync("] {
            assert!(
                !cudnn_src.contains(forbidden),
                "shims/cudnn.cu must route all workspace/scratch through varena (found `{forbidden}`)"
            );
        }

        let nvfp4_src = include_str!("../csrc/custom/gemm_nvfp4.cu");
        assert!(
            nvfp4_src.contains("STRASSEN_EXPORT int gemm_nvfp4("),
            "custom/gemm_nvfp4.cu is missing expected STRASSEN_EXPORT C-ABI entrypoint `gemm_nvfp4`"
        );

        let nvfp4_sm100_src = include_str!("../csrc/custom/gemm_nvfp4_tcgen05.cu");
        for sym in [
            "STRASSEN_EXPORT int gemm_nvfp4_tcgen05_available(",
            "STRASSEN_EXPORT int gemm_nvfp4_tcgen05_workspace_bytes(",
            "STRASSEN_EXPORT int gemm_nvfp4_tcgen05_swizzled_scale_bytes(",
            "STRASSEN_EXPORT int gemm_nvfp4_tcgen05_swizzle_scales(",
            "STRASSEN_EXPORT int gemm_nvfp4_tcgen05(",
            "cutlass::nv_float4_t<cutlass::float_e2m1_t>",
            "cutlass::gemm::KernelTmaWarpSpecialized1SmNvf4Sm100",
            "Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA",
        ] {
            assert!(
                nvfp4_sm100_src.contains(sym),
                "custom/gemm_nvfp4_tcgen05.cu is missing expected token `{sym}`"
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
                "custom/gemm_nvfp4_tcgen05.cu must stay zero-alloc and env-gate-free (found `{forbidden}`)"
            );
        }

        let moe_src = include_str!("../csrc/custom/moe.cu");
        for sym in [
            "STRASSEN_EXPORT int moe_topk_softmax(",
            "STRASSEN_EXPORT int moe_permute(",
            "STRASSEN_EXPORT int moe_grouped_gemm(",
            "STRASSEN_EXPORT int moe_grouped_gemm_swiglu(",
            "STRASSEN_EXPORT int moe_combine(",
        ] {
            assert!(
                moe_src.contains(sym),
                "custom/moe.cu is missing expected STRASSEN_EXPORT C-ABI entrypoint `{sym}`"
            );
        }
        for forbidden in ["cudaMalloc(", "cudaMallocAsync(", "cudaFree(", "cudaFreeAsync("] {
            assert!(
                !moe_src.contains(forbidden),
                "custom/moe.cu must not allocate raw CUDA memory (found `{forbidden}`)"
            );
        }

        let cutlass_evt_src = include_str!("../csrc/custom/gemm_fp8_gated_residual_tma.cu");
        for sym in [
            "STRASSEN_EXPORT int gemm_fp8_gated_residual_tma_workspace_bytes(",
            "STRASSEN_EXPORT int gemm_fp8_gated_residual_tma(",
        ] {
            assert!(
                cutlass_evt_src.contains(sym),
                "custom/gemm_fp8_gated_residual_tma.cu is missing expected STRASSEN_EXPORT C-ABI entrypoint `{sym}`"
            );
        }
        for forbidden in ["cudaMalloc(", "cudaMallocAsync(", "cudaFree(", "cudaFreeAsync("] {
            assert!(
                !cutlass_evt_src.contains(forbidden),
                "custom/gemm_fp8_gated_residual_tma.cu must route all workspace through varena (found `{forbidden}`)"
            );
        }

        let fused_blocks_src = concat!(
            include_str!("../csrc/custom/qkv_norm_rope_quantize.cu"),
            include_str!("../csrc/custom/residual_rms_norm_adaln_quantize.cu"),
        );
        for sym in [
            "STRASSEN_EXPORT int qkv_norm_rope_quantize_workspace_bytes(",
            "STRASSEN_EXPORT int qkv_norm_rope_bf16(",
            "STRASSEN_EXPORT int qkv_norm_rope_quantize_int8(",
            "STRASSEN_EXPORT int residual_rms_norm_adaln_bf16(",
            "STRASSEN_EXPORT int residual_rms_norm_adaln_quantize_fp8(",
        ] {
            assert!(
                fused_blocks_src.contains(sym),
                "custom/qkv_norm_rope_quantize.cu is missing expected STRASSEN_EXPORT C-ABI entrypoint `{sym}`"
            );
        }
        for forbidden in ["cudaMalloc(", "cudaMallocAsync(", "cudaFree(", "cudaFreeAsync("] {
            assert!(
                !fused_blocks_src.contains(forbidden),
                "custom/qkv_norm_rope_quantize.cu must be zero-allocation / CUDA Graph safe (found `{forbidden}`)"
            );
        }

        let fp16_sdpa_src = include_str!("../csrc/custom/flash_attention_fp16acc.cu");
        assert!(
            fp16_sdpa_src.contains("STRASSEN_EXPORT int flash_attention_fp16acc("),
            "custom/flash_attention_fp16acc.cu is missing expected STRASSEN_EXPORT entrypoint"
        );
        for forbidden in ["cudaMalloc(", "cudaMallocAsync(", "cudaFree(", "cudaFreeAsync("] {
            assert!(
                !fp16_sdpa_src.contains(forbidden),
                "custom/flash_attention_fp16acc.cu must be zero-allocation / CUDA Graph safe (found `{forbidden}`)"
            );
        }

        let win_fp8_src = include_str!("../csrc/adapted/gemm_fp8_tma_windows.cu");
        for token in [
            "struct alignas(8) MsvcSafeParams",
            "g_win_fp8_param_ring",
            "void stage_gemm_params_kernel(",
            "void gemm_fp8_tma_windows_kernel(",
            "fence.proxy.tensormap::generic.release.gpu;",
            "fence.proxy.tensormap::generic.acquire.gpu [%0], 128;",
            "cudaLaunchKernelEx(",
            "cudaError_t fp8_gemm(",
            "STRASSEN_EXPORT int gemm_fp8_tma(",
        ] {
            assert!(
                win_fp8_src.contains(token),
                "adapted/gemm_fp8_tma_windows.cu is missing expected MSVC C2719-safe token `{token}`"
            );
        }

        let quant_gemm_src = concat!(
            include_str!("../csrc/custom/quantize_activations.cu"),
            include_str!("../csrc/custom/gemm_w4a8_mma.cu"),
            include_str!("../csrc/custom/svdquant.cu"),
            include_str!("../csrc/custom/conv3d_int8_mma.cu"),
            include_str!("../csrc/adapted/gemm_int8_mma.cu"),
            include_str!("../csrc/adapted/gemm_int8_tma.cu"),
            include_str!("../csrc/adapted/gemm_fp8_tma.cu"),
        );
        for sym in [
            "STRASSEN_EXPORT int quantize_int8_hadamard(",
            "STRASSEN_EXPORT int quantize_int8_hadamard(",
            "STRASSEN_EXPORT int quantize_fp8_rowwise(",
            "STRASSEN_EXPORT int quantize_fp8_rowwise(",
            "STRASSEN_EXPORT int gemm_int8_mma(",
            "STRASSEN_EXPORT int gemv_int8_hadamard(",
            "STRASSEN_EXPORT int gemv_int8_hadamard(",
            "STRASSEN_EXPORT int gemm_fp8_tma(",
            "STRASSEN_EXPORT int gemm_int8_tma(",
            "STRASSEN_EXPORT int svdquant_quantize(",
            "STRASSEN_EXPORT int svdquant_gemm(",
            "STRASSEN_EXPORT int gemm_w4a8_mma(",
            "STRASSEN_EXPORT int w4a8_unpack(",
            "STRASSEN_EXPORT int conv3d_int8_mma(",
            "STRASSEN_EXPORT int group_norm_silu_quantize_int8(",
        ] {
            assert!(
                quant_gemm_src.contains(sym),
                "migrated quantized/GEMM/Conv8 sources missing expected STRASSEN_EXPORT C-ABI entrypoint `{sym}`"
            );
        }

        let attn_hdr = include_str!("../csrc/include/attention.h");
        let attn_common = include_str!("../csrc/custom/attention_common.cuh");
        let attn_quant = include_str!("../csrc/custom/attention_quantize.cu");
        let attn_route = include_str!("../csrc/custom/block_sparse_select.cu");
        let attn_merge_tc = include_str!("../csrc/custom/block_sparse_merge.cu");
        let attn_sm80 = include_str!("../csrc/custom/attention_int8_mma.cu");
        let attn_sm90 = include_str!("../csrc/custom/attention_int8_fp8_wgmma.cu");
        let attn_sm100 = include_str!("../csrc/custom/attention_fp8_tcgen05.cu");
        for sym in [
            "STRASSEN_EXPORT int attention_workspace_bytes(",
            "STRASSEN_EXPORT int attention_forward(",
            "STRASSEN_EXPORT int block_sparse_attention_workspace_bytes(",
            "STRASSEN_EXPORT int attention_int8_mma(",
            "STRASSEN_EXPORT int block_sparse_attention_int8_mma(",
        ] {
            assert!(
                attn_sm80.contains(sym),
                "custom/attention_int8_mma.cu is missing expected STRASSEN_EXPORT C-ABI entrypoint `{sym}`"
            );
            assert!(
                attn_hdr.contains(sym),
                "include/attention.h is missing expected C-ABI declaration `{sym}`"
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
                "include/attention.h missing mode enum `{mode_tok}`"
            );
        }
        assert!(
            attn_common.contains("__CUDA_ARCH__ != 1030")
                && attn_sm80.contains("__CUDA_ARCH__ != 1030"),
            "custom/attention_common.cuh and custom/attention_int8_mma.cu must guard INT8 MMA against sm_103 (B300)"
        );
        assert!(
            attn_quant.contains("quantize_v_int8_amax_kernel")
                && attn_quant.contains("quantize_v_int8_transpose_kernel")
                && attn_quant.contains("quantize_v_fp8_transpose_kernel"),
            "custom/attention_quantize.cu must implement 2-pass pre-transposed INT8 & FP8 V-quantizers"
        );
        assert!(
            attn_route.contains("block_sparse_select_kernel")
                && attn_route.contains("block_sparse_pool_kernel")
                && !attn_route.contains("if (warp == 0)"),
            "custom/block_sparse_select.cu must be warp-cooperative without warp-0 serialization and include 4x2 pooling"
        );
        assert!(
            attn_merge_tc.contains("block_sparse_merge_kernel")
                && attn_merge_tc.contains("block_sparse_merge_pooled_kernel")
                && !attn_merge_tc.contains("attention_merge_prefix_kernel")
                && !attn_merge_tc.contains("mma.sync.aligned.m16n8k32"),
            "custom/block_sparse_merge.cu must implement BF16 Tensor-Core LSE merges with zero INT8 MMA"
        );
        assert!(
            attn_sm90.contains("__CUDA_ARCH__ == 900")
                && attn_sm90.contains("wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8")
                && attn_sm90.contains("wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3")
                && attn_sm90.contains("fence.proxy.async.shared::cta;")
                && attn_sm90.contains("__align__(1024)")
                && attn_sm90.contains("base_offset << 49"),
            "custom/attention_int8_fp8_wgmma.cu must implement guarded Hopper sm_90a WGMMA kernels with proxy fence and 1024B-aligned base_offset descriptors"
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
            "custom/attention_fp8_tcgen05.cu must implement guarded Blackwell tcgen05 FP8 kernels with fences, 1024B-aligned base_offset descriptors, and zero INT8 MMA"
        );

        let build_sh = include_str!("../scripts/build_sidecar.sh");
        for token in [
            "conv3d",
            "conv1d",
            "attention_quantize",
            "block_sparse_select",
            "block_sparse_merge",
            "attention_int8_mma",
            "attention_int8_fp8_wgmma.cu",
            "attention_fp8_tcgen05.cu",
            "gemm_fp8_tma.cu",
            "gemm_int8_tma.cu",
            "svdquant.cu",
            "gemm_w4a8_mma.cu",
            "conv3d_int8_mma.cu",
            "STRASSEN_BUILD_JOBS",
        ] {
            assert!(
                build_sh.contains(token),
                "build_sidecar.sh missing xs-257 build token `{token}`"
            );
        }
        for removed in [
            "rms_rope.cu",
            "STRASSEN_HAVE_RMS_ROPE",
            "STRASSEN_HAVE_SAGE3",
            "strassen_cozy_shim.cu",
            "--cozy-runtime-dir",
            "strassen_sol_merge_prefix_keys_bf16",
            "strassen_sol_approx_merge_bf16",
            "strassen_attn_fp8_hadamard_quant_bf16",
        ] {
            assert!(
                !build_sh.contains(removed),
                "build_sidecar.sh must not reference removed symbol/source `{removed}`"
            );
        }

        let build_ps1 = include_str!("../scripts/build_sidecar.ps1");
        for token in [
            "conv3d",
            "conv1d",
            "attention_quantize",
            "block_sparse_select",
            "block_sparse_merge",
            "attention_int8_mma",
            "attention_int8_fp8_wgmma.cu",
            "attention_fp8_tcgen05.cu",
            "svdquant.cu",
            "gemm_w4a8_mma.cu",
            "conv3d_int8_mma.cu",
            "Assert-ZeroSpills",
        ] {
            assert!(
                build_ps1.contains(token),
                "build_sidecar.ps1 missing xs-257 build token `{token}`"
            );
        }
        for removed in [
            "rms_rope.cu",
            "STRASSEN_HAVE_RMS_ROPE",
            "STRASSEN_HAVE_SAGE3",
            "strassen_cozy_shim.cu",
            "CozyRuntimeDir",
            "strassen_sol_merge_prefix_keys_bf16",
            "strassen_sol_approx_merge_bf16",
            "strassen_attn_fp8_hadamard_quant_bf16",
        ] {
            assert!(
                !build_ps1.contains(removed),
                "build_sidecar.ps1 must not reference removed symbol/source `{removed}`"
            );
        }
    }

    #[test]
    fn csrc_defines_cross_platform_export_macro_and_win32_cudnn_loader() {
        let export_hdr = include_str!("../csrc/include/export.h");
        assert!(
            export_hdr.contains("#define KERNEL_TABLE_EXPORT __declspec(dllexport)"),
            "include/export.h must export kernel_table with __declspec(dllexport) on _WIN32"
        );
        assert!(
            export_hdr.contains("#define KERNEL_TABLE_EXPORT __attribute__((visibility(\"default\")))"),
            "include/export.h must export kernel_table with default visibility on Unix"
        );
        assert!(
            export_hdr.contains("#define STRASSEN_EXPORT __attribute__((visibility(\"hidden\")))"),
            "include/export.h must hide individual launchers on Unix"
        );

        let files = [
            ("custom/norm.cu", include_str!("../csrc/custom/norm.cu")),
            ("custom/adaln.cu", include_str!("../csrc/custom/adaln.cu")),
            ("custom/rope.cu", include_str!("../csrc/custom/rope.cu")),
            ("custom/residual.cu", include_str!("../csrc/custom/residual.cu")),
            ("custom/activation.cu", include_str!("../csrc/custom/activation.cu")),
            ("custom/sampling.cu", include_str!("../csrc/custom/sampling.cu")),
            ("custom/flash_attention.cu", include_str!("../csrc/custom/flash_attention.cu")),
            ("custom/window_attention.cu", include_str!("../csrc/custom/window_attention.cu")),
            ("custom/conv1d.cu", include_str!("../csrc/custom/conv1d.cu")),
            ("custom/conv2d.cu", include_str!("../csrc/custom/conv2d.cu")),
            ("custom/conv3d.cu", include_str!("../csrc/custom/conv3d.cu")),
            ("custom/resample.cu", include_str!("../csrc/custom/resample.cu")),
            ("custom/elementwise.cu", include_str!("../csrc/custom/elementwise.cu")),
            ("custom/layout.cu", include_str!("../csrc/custom/layout.cu")),
            ("custom/flux2_vae.cu", include_str!("../csrc/custom/flux2_vae.cu")),
            ("custom/dat2.cu", include_str!("../csrc/custom/dat2.cu")),
            ("shims/cudnn.cu", include_str!("../csrc/shims/cudnn.cu")),
            ("include/attention.h", include_str!("../csrc/include/attention.h")),
            (
                "shims/comfy_kitchen.cu",
                include_str!("../csrc/shims/comfy_kitchen.cu"),
            ),
        ];
        for (name, src) in files {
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
        let attn_sm80 = include_str!("../csrc/custom/attention_int8_mma.cu");
        let attn_extern_c = attn_sm80
            .split("extern \"C\" {")
            .nth(1)
            .expect("custom/attention_int8_mma.cu missing extern \"C\" block");
        for line in attn_extern_c.lines() {
            let trimmed = line.trim_start();
            if (trimmed.starts_with("int strassen_") || trimmed.starts_with("int cozy_"))
                && trimmed.contains('(')
            {
                panic!("custom/attention_int8_mma.cu has unexported C-ABI entrypoint: {trimmed}");
            }
        }
        assert!(
            attn_extern_c.contains("STRASSEN_EXPORT int "),
            "custom/attention_int8_mma.cu extern \"C\" block has no STRASSEN_EXPORT entrypoints"
        );

        let cudnn_src = include_str!("../csrc/shims/cudnn.cu");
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
                "shims/cudnn.cu missing cross-platform cuDNN token `{required}`"
            );
        }

        let conv_vae_src = concat!(
            include_str!("../csrc/custom/norm.cu"),
            include_str!("../csrc/custom/activation.cu"),
            include_str!("../csrc/custom/sampling.cu"),
            include_str!("../csrc/custom/flash_attention.cu"),
            include_str!("../csrc/custom/window_attention.cu"),
            include_str!("../csrc/custom/conv2d.cu"),
            include_str!("../csrc/custom/resample.cu"),
            include_str!("../csrc/custom/elementwise.cu"),
            include_str!("../csrc/custom/layout.cu"),
            include_str!("../csrc/custom/flux2_vae.cu"),
            include_str!("../csrc/custom/dat2.cu"),
        );
        for sym in [
            "STRASSEN_EXPORT int add_bias_f32(",
            "STRASSEN_EXPORT int layer_norm_f32(",
            "STRASSEN_EXPORT int im2col_f32(",
            "STRASSEN_EXPORT int nhwc_to_nchw_add_bias_f32(",
            "STRASSEN_EXPORT int conv2d_depthwise_bf16(",
            "STRASSEN_EXPORT int conv2d_depthwise_f32(",
            "STRASSEN_EXPORT int deformable_im2col_bf16(",
            "STRASSEN_EXPORT int deformable_im2col_f32(",
            "STRASSEN_EXPORT int window_attention_bf16(",
            "STRASSEN_EXPORT int window_attention_f32(",
            "STRASSEN_EXPORT int window_partition_bf16(",
            "STRASSEN_EXPORT int window_partition_f32(",
            "STRASSEN_EXPORT int window_reverse_bf16(",
            "STRASSEN_EXPORT int window_reverse_f32(",
            "STRASSEN_EXPORT int unary_activation_bf16(",
            "STRASSEN_EXPORT int unary_activation_f32(",
            "STRASSEN_EXPORT int batch_norm_eval_bf16(",
            "STRASSEN_EXPORT int batch_norm_eval_f32(",
            "STRASSEN_EXPORT int interpolate_bilinear_bf16(",
            "STRASSEN_EXPORT int interpolate_bilinear_f32(",
            "STRASSEN_EXPORT int interpolate_bicubic_bf16(",
            "STRASSEN_EXPORT int interpolate_bicubic_f32(",
            "STRASSEN_EXPORT int nchw_to_rgb8_bf16(",
            "STRASSEN_EXPORT int nchw_to_rgb8_f32(",
            "STRASSEN_EXPORT int spatial_gate_bf16(",
            "STRASSEN_EXPORT int spatial_gate_f32(",
            "STRASSEN_EXPORT int global_avg_pool2d_bf16(",
            "STRASSEN_EXPORT int global_avg_pool2d_f32(",
            "STRASSEN_EXPORT int mul_bf16(",
            "STRASSEN_EXPORT int mul_f32(",
            "STRASSEN_EXPORT int l2_normalize_f32(",
            "STRASSEN_EXPORT int scaled_softmax_f32(",
            "STRASSEN_EXPORT int dat2_aim_gate_f32(",
            "STRASSEN_EXPORT int group_norm_f16(",
            "STRASSEN_EXPORT int im2col_f16(",
            "STRASSEN_EXPORT int nhwc_to_nchw_add_bias_f16(",
            "STRASSEN_EXPORT int add_bias_nchw_f16(",
            "STRASSEN_EXPORT int layer_norm_f16(",
            "STRASSEN_EXPORT int add_f16(",
            "STRASSEN_EXPORT int scale_f16(",
            "STRASSEN_EXPORT int flash_attention_d512_f16(",
            "STRASSEN_EXPORT int conv2d_depthwise_f16(",
            "STRASSEN_EXPORT int unary_activation_f16(",
            "STRASSEN_EXPORT int batch_norm_eval_f16(",
            "STRASSEN_EXPORT int interpolate_bilinear_f16(",
            "STRASSEN_EXPORT int interpolate_bicubic_f16(",
            "STRASSEN_EXPORT int nchw_to_rgb8_f16(",
            "STRASSEN_EXPORT int spatial_gate_f16(",
            "STRASSEN_EXPORT int global_avg_pool2d_f16(",
            "STRASSEN_EXPORT int mul_f16(",
        ] {
            assert!(
                conv_vae_src.contains(sym),
                "split conv/VAE custom sources missing expected vision/FP32/FP16 export `{sym}`"
            );
        }

        let ck_shim_src = include_str!("../csrc/shims/comfy_kitchen.cu");
        for sym in [
            "STRASSEN_EXPORT int neighborhood_attention_3d(",
            "STRASSEN_EXPORT int window_attention_3d(",
            "STRASSEN_EXPORT int ck_block_sparse_attention_workspace_bytes(",
            "STRASSEN_EXPORT int ck_block_sparse_attention_int8_mma(",
            "STRASSEN_EXPORT int ck_attention_int8_workspace_bytes(",
            "STRASSEN_EXPORT int ck_attention_int8_mma(",
            "STRASSEN_EXPORT int ck_adaln_layer_norm_bf16(",
            "STRASSEN_EXPORT int ck_adaln_rms_norm_bf16(",
            "STRASSEN_EXPORT int group_norm_silu_pad3d_workspace_bytes(",
            "STRASSEN_EXPORT int group_norm_stats_3d(",
            "STRASSEN_EXPORT int group_norm_silu_pad3d(",
            "STRASSEN_EXPORT int ck_conv3d_fp16(",
            "STRASSEN_EXPORT int ck_gemm_int8_mma(",
        ] {
            assert!(
                ck_shim_src.contains(sym),
                "shims/comfy_kitchen.cu missing expected comfy-kitchen export `{sym}`"
            );
        }
    }

    #[test]
    fn kernel_table_c_header_and_rust_repr_c_layout_match_1_to_1() {
        let hdr = include_str!("../csrc/include/kernel_table.h");
        let c_slots: Vec<&str> = hdr
            .lines()
            .filter_map(|line| {
                let trimmed = line.trim();
                trimmed
                    .strip_prefix("KernelFnPtr ")
                    .and_then(|rest| rest.strip_suffix(';'))
            })
            .collect();
        assert_eq!(
            c_slots.len(),
            KERNEL_TABLE_SLOT_COUNT,
            "csrc/include/kernel_table.h slot count must match RawKernelTable"
        );
        assert_eq!(
            std::mem::size_of::<RawKernelTable>(),
            8 + KERNEL_TABLE_SLOT_COUNT * std::mem::size_of::<usize>(),
            "RawKernelTable size must match C struct KernelTable (8-byte header + N pointers)"
        );
        let empty = RawKernelTable::empty();
        assert_eq!(empty.abi_version, SIDECAR_ABI_VERSION);
        assert_eq!(
            empty.struct_size as usize,
            std::mem::size_of::<RawKernelTable>()
        );
        let table_cu = include_str!("../csrc/custom/kernel_table.cu");
        assert!(
            table_cu.contains("KERNEL_TABLE_EXPORT const KernelTable* kernel_table(void)"),
            "custom/kernel_table.cu must export kernel_table()"
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn optional_symbol_resolution_handles_non_sidecar_library_gracefully() {
        // Loading the current process image (`dlopen(NULL)`) must reject missing `kernel_table`,
        // and an empty `RawKernelTable` must cleanly produce `None` for all optional bundles.
        #[cfg(unix)]
        {
            let this_lib: Library = libloading::os::unix::Library::this().into();
            assert!(load_raw_kernel_table(&this_lib, Path::new("<self>")).is_err());

            let empty = RawKernelTable::empty();
            assert!(StrassenElementwiseBundle::try_from_table(&empty).is_none());
            assert!(StrassenCudnnBundle::try_from_table(&empty).is_none());
            assert!(StrassenLtxOpsBundle::try_from_table(&empty).is_none());
            assert!(StrassenConvVaeBundle::try_from_table(&empty).is_none());
            assert!(StrassenVae3dBundle::try_from_table(&empty).is_none());
            assert!(StrassenAudioF32Bundle::try_from_table(&empty).is_none());

            let attn_sol = StrassenAttnSolBundle::from_table(&empty);
            assert!(attn_sol.attn_workspace_bytes.is_none());
            assert!(attn_sol.attn_fwd.is_none());
            assert!(attn_sol.workspace_bytes.is_none());
            assert!(attn_sol.int8_dense_bf16.is_none());
            assert!(attn_sol.sol_bf16.is_none());

            let quant = StrassenQuantOpsBundle::from_table(&empty);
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
            missing.to_string().contains("kernel_table"),
            "unexpected error: {missing}"
        );
        let err = validate_sidecar_abi_version(Some(SIDECAR_ABI_VERSION + 1), p).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("sidecar ABI mismatch"), "unexpected error: {msg}");
        assert!(
            msg.contains(&format!(
                "expected v{SIDECAR_ABI_VERSION}, got v{}",
                SIDECAR_ABI_VERSION + 1
            )),
            "unexpected error: {msg}"
        );
    }
}
