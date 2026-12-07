//! Isolated pure-PTX CUDA device helper kernels for MiniMax-H3 (`--features cuda`).
//!
//! This is the ONLY file in `minimax-h3` permitted to contain `unsafe` code. It reuses
//! `ember_dit::cuda_ffi::CudaDriver` (`cuModuleLoadData` / `cuLaunchKernel`) to load four
//! compact, architecture-portable PTX 7.0 (`sm_80`) elementwise kernels needed for 100%
//! numerical parity with `MiniMaxH3Transformer3DModel` and `MiniMaxH3Scheduler` without
//! requiring modifications to `libember_kernels_sm*.so`:
//! 1. `h3_add_bias_bf16`: broadcast 1D BF16 bias add (`y[r, c] += bias[c]`).
//! 2. `h3_affine_modulate_bf16`: in-place AdaLN modulation (`x[r, c] = x[r, c] * (1 + scale[c]) + shift[c]`).
//! 3. `h3_partial_rope_bf16`: split-half partial 3D RoPE over `[0..2*half_rotary)` leaving
//!    trailing head channels `[2*half_rotary..head_dim)` untouched (96 of 128 in MiniMax-H3).
//! 4. `h3_euler_step_bf16`: exact float32 data-ward rectified-flow Euler update matching
//!    `MiniMaxH3Scheduler.step`.

#![allow(unsafe_code)]

use std::ffi::{CStr, c_void};
use std::sync::Arc;

use ember_dit::cuda_ffi::{
    CuDevicePtr, CuFunction, CuModule, CudaBlockGraphRuntime, CudaDriver, StreamHandle,
};

use crate::{MinimaxH3Error, Result};

/// Pure PTX 7.0 (`sm_80`) source compiled by the NVIDIA driver JIT on SM80/86/89/90/100/120.
/// All BF16 <-> F32 conversions use exact IEEE-754 round-to-nearest-even bit operations so every
/// GPU generation produces identical bit-accurate rounding.
const H3_PTX_SOURCE: &[u8] = concat!(
    ".version 7.0\n",
    ".target sm_80\n",
    ".address_size 64\n\n",
    // =========================================================================
    // 1. h3_add_bias_bf16(u64 y, u64 bias, i64 rows, i32 dim)
    // =========================================================================
    ".visible .entry h3_add_bias_bf16(\n",
    "    .param .u64 p_y,\n",
    "    .param .u64 p_bias,\n",
    "    .param .s64 p_rows,\n",
    "    .param .s32 p_dim\n",
    ") {\n",
    "    .reg .pred %p<2>;\n",
    "    .reg .b16 %h<3>;\n",
    "    .reg .b32 %r<10>;\n",
    "    .reg .f32 %f<4>;\n",
    "    .reg .s64 %rd<10>;\n",
    "    ld.param.u64 %rd1, [p_y];\n",
    "    ld.param.u64 %rd2, [p_bias];\n",
    "    ld.param.s64 %rd3, [p_rows];\n",
    "    ld.param.s32 %r1, [p_dim];\n",
    "    cvt.s64.s32 %rd4, %r1;\n",
    "    mul.lo.s64 %rd5, %rd3, %rd4;\n",
    "    mov.u32 %r2, %ctaid.x;\n",
    "    mov.u32 %r3, %ntid.x;\n",
    "    mov.u32 %r4, %tid.x;\n",
    "    mad.lo.u32 %r5, %r2, %r3, %r4;\n",
    "    cvt.u64.u32 %rd6, %r5;\n",
    "    setp.ge.s64 %p1, %rd6, %rd5;\n",
    "    @%p1 bra DONE_BIAS;\n",
    "    rem.s64 %rd7, %rd6, %rd4;\n",
    "    shl.b64 %rd8, %rd6, 1;\n",
    "    add.u64 %rd8, %rd1, %rd8;\n",
    "    shl.b64 %rd9, %rd7, 1;\n",
    "    add.u64 %rd9, %rd2, %rd9;\n",
    "    ld.global.u16 %h1, [%rd8];\n",
    "    ld.global.u16 %h2, [%rd9];\n",
    "    cvt.u32.u16 %r6, %h1;\n",
    "    shl.b32 %r6, %r6, 16;\n",
    "    mov.b32 %f1, %r6;\n",
    "    cvt.u32.u16 %r7, %h2;\n",
    "    shl.b32 %r7, %r7, 16;\n",
    "    mov.b32 %f2, %r7;\n",
    "    add.rn.f32 %f3, %f1, %f2;\n",
    "    mov.b32 %r8, %f3;\n",
    "    shr.b32 %r9, %r8, 16;\n",
    "    and.b32 %r9, %r9, 1;\n",
    "    add.u32 %r9, %r9, 0x7fff;\n",
    "    add.u32 %r8, %r8, %r9;\n",
    "    shr.b32 %r8, %r8, 16;\n",
    "    cvt.u16.u32 %h1, %r8;\n",
    "    st.global.u16 [%rd8], %h1;\n",
    "DONE_BIAS:\n",
    "    ret;\n",
    "}\n\n",
    // =========================================================================
    // 2. h3_affine_modulate_bf16(u64 x, u64 scale, u64 shift, i64 rows, i32 dim)
    //    x[r, c] = bf16(x[r, c] * (1.0 + scale[c]) + shift[c])
    // =========================================================================
    ".visible .entry h3_affine_modulate_bf16(\n",
    "    .param .u64 p_x,\n",
    "    .param .u64 p_scale,\n",
    "    .param .u64 p_shift,\n",
    "    .param .s64 p_rows,\n",
    "    .param .s32 p_dim\n",
    ") {\n",
    "    .reg .pred %p<2>;\n",
    "    .reg .b16 %h<4>;\n",
    "    .reg .b32 %r<11>;\n",
    "    .reg .f32 %f<6>;\n",
    "    .reg .s64 %rd<12>;\n",
    "    ld.param.u64 %rd1, [p_x];\n",
    "    ld.param.u64 %rd2, [p_scale];\n",
    "    ld.param.u64 %rd3, [p_shift];\n",
    "    ld.param.s64 %rd4, [p_rows];\n",
    "    ld.param.s32 %r1, [p_dim];\n",
    "    cvt.s64.s32 %rd5, %r1;\n",
    "    mul.lo.s64 %rd6, %rd4, %rd5;\n",
    "    mov.u32 %r2, %ctaid.x;\n",
    "    mov.u32 %r3, %ntid.x;\n",
    "    mov.u32 %r4, %tid.x;\n",
    "    mad.lo.u32 %r5, %r2, %r3, %r4;\n",
    "    cvt.u64.u32 %rd7, %r5;\n",
    "    setp.ge.s64 %p1, %rd7, %rd6;\n",
    "    @%p1 bra DONE_MOD;\n",
    "    rem.s64 %rd8, %rd7, %rd5;\n",
    "    shl.b64 %rd9, %rd7, 1;\n",
    "    add.u64 %rd9, %rd1, %rd9;\n",
    "    shl.b64 %rd10, %rd8, 1;\n",
    "    add.u64 %rd11, %rd2, %rd10;\n",
    "    add.u64 %rd10, %rd3, %rd10;\n",
    "    ld.global.u16 %h1, [%rd9];\n",
    "    ld.global.u16 %h2, [%rd11];\n",
    "    ld.global.u16 %h3, [%rd10];\n",
    "    cvt.u32.u16 %r6, %h1;\n",
    "    shl.b32 %r6, %r6, 16;\n",
    "    mov.b32 %f1, %r6;\n",
    "    cvt.u32.u16 %r7, %h2;\n",
    "    shl.b32 %r7, %r7, 16;\n",
    "    mov.b32 %f2, %r7;\n",
    "    cvt.u32.u16 %r8, %h3;\n",
    "    shl.b32 %r8, %r8, 16;\n",
    "    mov.b32 %f3, %r8;\n",
    "    add.rn.f32 %f4, %f2, 0f3f800000;\n",
    "    fma.rn.f32 %f5, %f1, %f4, %f3;\n",
    "    mov.b32 %r9, %f5;\n",
    "    shr.b32 %r10, %r9, 16;\n",
    "    and.b32 %r10, %r10, 1;\n",
    "    add.u32 %r10, %r10, 0x7fff;\n",
    "    add.u32 %r9, %r9, %r10;\n",
    "    shr.b32 %r9, %r9, 16;\n",
    "    cvt.u16.u32 %h1, %r9;\n",
    "    st.global.u16 [%rd9], %h1;\n",
    "DONE_MOD:\n",
    "    ret;\n",
    "}\n\n",
    // =========================================================================
    // 3. h3_partial_rope_bf16(u64 q, u64 k, u64 cos, u64 sin,
    //                         i32 seq, i32 heads, i32 head_dim, i32 half_rotary, i64 stride)
    //    Split-half rotation on channels (c, c + half_rotary) for c in [0..half_rotary).
    //    Channels [2*half_rotary..head_dim) are left untouched.
    // =========================================================================
    ".visible .entry h3_partial_rope_bf16(\n",
    "    .param .u64 p_q,\n",
    "    .param .u64 p_k,\n",
    "    .param .u64 p_cos,\n",
    "    .param .u64 p_sin,\n",
    "    .param .s32 p_seq,\n",
    "    .param .s32 p_heads,\n",
    "    .param .s32 p_head_dim,\n",
    "    .param .s32 p_half_rot,\n",
    "    .param .s64 p_stride\n",
    ") {\n",
    "    .reg .pred %p<3>;\n",
    "    .reg .b16 %h<5>;\n",
    "    .reg .b32 %r<16>;\n",
    "    .reg .f32 %f<12>;\n",
    "    .reg .s64 %rd<22>;\n",
    "    ld.param.u64 %rd1, [p_q];\n",
    "    ld.param.u64 %rd2, [p_k];\n",
    "    ld.param.u64 %rd3, [p_cos];\n",
    "    ld.param.u64 %rd4, [p_sin];\n",
    "    ld.param.s32 %r1, [p_seq];\n",
    "    ld.param.s32 %r2, [p_heads];\n",
    "    ld.param.s32 %r3, [p_head_dim];\n",
    "    ld.param.s32 %r4, [p_half_rot];\n",
    "    ld.param.s64 %rd5, [p_stride];\n",
    "    cvt.s64.s32 %rd6, %r1;\n",
    "    cvt.s64.s32 %rd7, %r2;\n",
    "    cvt.s64.s32 %rd8, %r4;\n",
    "    mul.lo.s64 %rd9, %rd6, %rd7;\n",
    "    mul.lo.s64 %rd9, %rd9, %rd8;\n",
    "    mov.u32 %r5, %ctaid.x;\n",
    "    mov.u32 %r6, %ntid.x;\n",
    "    mov.u32 %r7, %tid.x;\n",
    "    mad.lo.u32 %r8, %r5, %r6, %r7;\n",
    "    cvt.u64.u32 %rd10, %r8;\n",
    "    setp.ge.s64 %p1, %rd10, %rd9;\n",
    "    @%p1 bra DONE_ROPE;\n",
    // pair = idx % half_rot; tmp = idx / half_rot; head = tmp % heads; tok = tmp / heads
    "    rem.s64 %rd11, %rd10, %rd8;\n",
    "    div.s64 %rd12, %rd10, %rd8;\n",
    "    rem.s64 %rd13, %rd12, %rd7;\n",
    "    div.s64 %rd14, %rd12, %rd7;\n",
    // cos/sin offset = (tok * half_rot + pair) * 4
    "    mad.lo.s64 %rd15, %rd14, %rd8, %rd11;\n",
    "    shl.b64 %rd15, %rd15, 2;\n",
    "    add.u64 %rd16, %rd3, %rd15;\n",
    "    add.u64 %rd17, %rd4, %rd15;\n",
    "    ld.global.f32 %f1, [%rd16];\n",
    "    ld.global.f32 %f2, [%rd17];\n",
    // base elem = tok * stride + head * head_dim + pair
    "    cvt.s64.s32 %rd18, %r3;\n",
    "    mul.lo.s64 %rd19, %rd14, %rd5;\n",
    "    mad.lo.s64 %rd19, %rd13, %rd18, %rd19;\n",
    "    add.s64 %rd19, %rd19, %rd11;\n",
    "    shl.b64 %rd20, %rd19, 1;\n",
    "    shl.b64 %rd21, %rd8, 1;\n",
    // Rotate Q pair (i0, i0 + half_rot)
    "    add.u64 %rd16, %rd1, %rd20;\n",
    "    add.u64 %rd17, %rd16, %rd21;\n",
    "    ld.global.u16 %h1, [%rd16];\n",
    "    ld.global.u16 %h2, [%rd17];\n",
    "    cvt.u32.u16 %r9, %h1;\n",
    "    shl.b32 %r9, %r9, 16;\n",
    "    mov.b32 %f3, %r9;\n",
    "    cvt.u32.u16 %r10, %h2;\n",
    "    shl.b32 %r10, %r10, 16;\n",
    "    mov.b32 %f4, %r10;\n",
    "    mul.rn.f32 %f5, %f3, %f1;\n",
    "    mul.rn.f32 %f6, %f4, %f2;\n",
    "    sub.rn.f32 %f7, %f5, %f6;\n",
    "    mul.rn.f32 %f8, %f3, %f2;\n",
    "    fma.rn.f32 %f9, %f4, %f1, %f8;\n",
    "    mov.b32 %r11, %f7;\n",
    "    shr.b32 %r12, %r11, 16;\n",
    "    and.b32 %r12, %r12, 1;\n",
    "    add.u32 %r12, %r12, 0x7fff;\n",
    "    add.u32 %r11, %r11, %r12;\n",
    "    shr.b32 %r11, %r11, 16;\n",
    "    cvt.u16.u32 %h1, %r11;\n",
    "    st.global.u16 [%rd16], %h1;\n",
    "    mov.b32 %r13, %f9;\n",
    "    shr.b32 %r14, %r13, 16;\n",
    "    and.b32 %r14, %r14, 1;\n",
    "    add.u32 %r14, %r14, 0x7fff;\n",
    "    add.u32 %r13, %r13, %r14;\n",
    "    shr.b32 %r13, %r13, 16;\n",
    "    cvt.u16.u32 %h2, %r13;\n",
    "    st.global.u16 [%rd17], %h2;\n",
    // Rotate K pair if k != 0
    "    setp.eq.u64 %p2, %rd2, 0;\n",
    "    @%p2 bra DONE_ROPE;\n",
    "    add.u64 %rd16, %rd2, %rd20;\n",
    "    add.u64 %rd17, %rd16, %rd21;\n",
    "    ld.global.u16 %h3, [%rd16];\n",
    "    ld.global.u16 %h4, [%rd17];\n",
    "    cvt.u32.u16 %r9, %h3;\n",
    "    shl.b32 %r9, %r9, 16;\n",
    "    mov.b32 %f3, %r9;\n",
    "    cvt.u32.u16 %r10, %h4;\n",
    "    shl.b32 %r10, %r10, 16;\n",
    "    mov.b32 %f4, %r10;\n",
    "    mul.rn.f32 %f5, %f3, %f1;\n",
    "    mul.rn.f32 %f6, %f4, %f2;\n",
    "    sub.rn.f32 %f7, %f5, %f6;\n",
    "    mul.rn.f32 %f8, %f3, %f2;\n",
    "    fma.rn.f32 %f9, %f4, %f1, %f8;\n",
    "    mov.b32 %r11, %f7;\n",
    "    shr.b32 %r12, %r11, 16;\n",
    "    and.b32 %r12, %r12, 1;\n",
    "    add.u32 %r12, %r12, 0x7fff;\n",
    "    add.u32 %r11, %r11, %r12;\n",
    "    shr.b32 %r11, %r11, 16;\n",
    "    cvt.u16.u32 %h3, %r11;\n",
    "    st.global.u16 [%rd16], %h3;\n",
    "    mov.b32 %r13, %f9;\n",
    "    shr.b32 %r14, %r13, 16;\n",
    "    and.b32 %r14, %r14, 1;\n",
    "    add.u32 %r14, %r14, 0x7fff;\n",
    "    add.u32 %r13, %r13, %r14;\n",
    "    shr.b32 %r13, %r13, 16;\n",
    "    cvt.u16.u32 %h4, %r13;\n",
    "    st.global.u16 [%rd17], %h4;\n",
    "DONE_ROPE:\n",
    "    ret;\n",
    "}\n\n",
    // =========================================================================
    // 4. h3_euler_step_bf16(u64 x, u64 v, f32 sigma_t, f32 ratio, i64 count)
    //    denoised = x + sigma_t * v
    //    x = bf16(ratio * x + (1.0 - ratio) * denoised)
    // =========================================================================
    ".visible .entry h3_euler_step_bf16(\n",
    "    .param .u64 p_x,\n",
    "    .param .u64 p_v,\n",
    "    .param .f32 p_sigma_t,\n",
    "    .param .f32 p_ratio,\n",
    "    .param .s64 p_count\n",
    ") {\n",
    "    .reg .pred %p<2>;\n",
    "    .reg .b16 %h<3>;\n",
    "    .reg .b32 %r<10>;\n",
    "    .reg .f32 %f<9>;\n",
    "    .reg .s64 %rd<8>;\n",
    "    ld.param.u64 %rd1, [p_x];\n",
    "    ld.param.u64 %rd2, [p_v];\n",
    "    ld.param.f32 %f1, [p_sigma_t];\n",
    "    ld.param.f32 %f2, [p_ratio];\n",
    "    ld.param.s64 %rd3, [p_count];\n",
    "    mov.u32 %r1, %ctaid.x;\n",
    "    mov.u32 %r2, %ntid.x;\n",
    "    mov.u32 %r3, %tid.x;\n",
    "    mad.lo.u32 %r4, %r1, %r2, %r3;\n",
    "    cvt.u64.u32 %rd4, %r4;\n",
    "    setp.ge.s64 %p1, %rd4, %rd3;\n",
    "    @%p1 bra DONE_EULER;\n",
    "    shl.b64 %rd5, %rd4, 1;\n",
    "    add.u64 %rd6, %rd1, %rd5;\n",
    "    add.u64 %rd7, %rd2, %rd5;\n",
    "    ld.global.u16 %h1, [%rd6];\n",
    "    ld.global.u16 %h2, [%rd7];\n",
    "    cvt.u32.u16 %r5, %h1;\n",
    "    shl.b32 %r5, %r5, 16;\n",
    "    mov.b32 %f3, %r5;\n",
    "    cvt.u32.u16 %r6, %h2;\n",
    "    shl.b32 %r6, %r6, 16;\n",
    "    mov.b32 %f4, %r6;\n",
    "    fma.rn.f32 %f5, %f1, %f4, %f3;\n",
    "    sub.rn.f32 %f6, 0f3f800000, %f2;\n",
    "    mul.rn.f32 %f7, %f2, %f3;\n",
    "    fma.rn.f32 %f8, %f6, %f5, %f7;\n",
    "    mov.b32 %r7, %f8;\n",
    "    shr.b32 %r8, %r7, 16;\n",
    "    and.b32 %r8, %r8, 1;\n",
    "    add.u32 %r8, %r8, 0x7fff;\n",
    "    add.u32 %r7, %r7, %r8;\n",
    "    shr.b32 %r7, %r7, 16;\n",
    "    cvt.u16.u32 %h1, %r7;\n",
    "    st.global.u16 [%rd6], %h1;\n",
    "DONE_EULER:\n",
    "    ret;\n",
    "}\n\0"
)
.as_bytes();

/// Safe Rust wrapper around the MiniMax-H3 PTX `CUmodule` and its four device functions.
pub struct H3PtxOps {
    driver: Arc<CudaDriver>,
    module: CuModule,
    fn_add_bias: CuFunction,
    fn_affine_modulate: CuFunction,
    fn_partial_rope: CuFunction,
    fn_euler_step: CuFunction,
}

impl H3PtxOps {
    /// JIT-load the MiniMax-H3 PTX module onto the active CUDA context of `runtime`.
    pub fn load(runtime: &CudaBlockGraphRuntime) -> Result<Self> {
        let driver = runtime.driver_arc();
        // SAFETY: `runtime` owns the active primary CUDA context on this thread and
        // `H3_PTX_SOURCE` is a NUL-terminated valid PTX 7.0 image.
        let module = unsafe { driver.module_load_data(H3_PTX_SOURCE) }?;
        let get_fn = |name: &CStr| -> Result<CuFunction> {
            // SAFETY: `module` was just loaded cleanly on the active context.
            unsafe { driver.module_get_function(module, name) }.map_err(MinimaxH3Error::from)
        };
        let fn_add_bias = get_fn(c"h3_add_bias_bf16")?;
        let fn_affine_modulate = get_fn(c"h3_affine_modulate_bf16")?;
        let fn_partial_rope = get_fn(c"h3_partial_rope_bf16")?;
        let fn_euler_step = get_fn(c"h3_euler_step_bf16")?;
        Ok(Self {
            driver,
            module,
            fn_add_bias,
            fn_affine_modulate,
            fn_partial_rope,
            fn_euler_step,
        })
    }

    /// Broadcast-add BF16 bias `[dim]` onto every row of `y[rows, dim]` in-place.
    pub fn add_bias_bf16(
        &self,
        y: CuDevicePtr,
        bias: CuDevicePtr,
        rows: i64,
        dim: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        if rows <= 0 || dim <= 0 {
            return Ok(());
        }
        let total = rows * i64::from(dim);
        let threads = 256u32;
        let blocks = ((total as u64).div_ceil(u64::from(threads))) as u32;
        let mut p_y = y;
        let mut p_bias = bias;
        let mut p_rows = rows;
        let mut p_dim = dim;
        let mut params: [*mut c_void; 4] = [
            (&mut p_y as *mut u64).cast(),
            (&mut p_bias as *mut u64).cast(),
            (&mut p_rows as *mut i64).cast(),
            (&mut p_dim as *mut i32).cast(),
        ];
        // SAFETY: Parameter layout matches `h3_add_bias_bf16(u64, u64, s64, s32)` on live `stream`.
        unsafe {
            self.driver.launch_kernel(
                self.fn_add_bias,
                [blocks, 1, 1],
                [threads, 1, 1],
                0,
                stream.raw(),
                params.as_mut_ptr(),
            )?;
        }
        Ok(())
    }

    /// In-place AdaLN affine modulation: `x[r, c] = x[r, c] * (1 + scale[c]) + shift[c]`.
    #[allow(clippy::too_many_arguments)]
    pub fn affine_modulate_bf16(
        &self,
        x: CuDevicePtr,
        scale: CuDevicePtr,
        shift: CuDevicePtr,
        rows: i64,
        dim: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        if rows <= 0 || dim <= 0 {
            return Ok(());
        }
        let total = rows * i64::from(dim);
        let threads = 256u32;
        let blocks = ((total as u64).div_ceil(u64::from(threads))) as u32;
        let mut p_x = x;
        let mut p_scale = scale;
        let mut p_shift = shift;
        let mut p_rows = rows;
        let mut p_dim = dim;
        let mut params: [*mut c_void; 5] = [
            (&mut p_x as *mut u64).cast(),
            (&mut p_scale as *mut u64).cast(),
            (&mut p_shift as *mut u64).cast(),
            (&mut p_rows as *mut i64).cast(),
            (&mut p_dim as *mut i32).cast(),
        ];
        // SAFETY: Parameter layout matches `h3_affine_modulate_bf16(u64, u64, u64, s64, s32)`.
        unsafe {
            self.driver.launch_kernel(
                self.fn_affine_modulate,
                [blocks, 1, 1],
                [threads, 1, 1],
                0,
                stream.raw(),
                params.as_mut_ptr(),
            )?;
        }
        Ok(())
    }

    /// Exact MiniMax-H3 split-half partial 3D RoPE over leading `2 * half_rotary` channels
    /// (`96` out of `128`), leaving channels `[2 * half_rotary..head_dim)` untouched.
    #[allow(clippy::too_many_arguments)]
    pub fn partial_rope_bf16(
        &self,
        q: CuDevicePtr,
        k: Option<CuDevicePtr>,
        cos_table: CuDevicePtr,
        sin_table: CuDevicePtr,
        seq: i32,
        heads: i32,
        head_dim: i32,
        half_rotary: i32,
        stride: i64,
        stream: StreamHandle,
    ) -> Result<()> {
        if seq <= 0 || heads <= 0 || half_rotary <= 0 {
            return Ok(());
        }
        let total_pairs = i64::from(seq) * i64::from(heads) * i64::from(half_rotary);
        let threads = 256u32;
        let blocks = ((total_pairs as u64).div_ceil(u64::from(threads))) as u32;
        let mut p_q = q;
        let mut p_k = k.unwrap_or(0);
        let mut p_cos = cos_table;
        let mut p_sin = sin_table;
        let mut p_seq = seq;
        let mut p_heads = heads;
        let mut p_head_dim = head_dim;
        let mut p_half_rot = half_rotary;
        let mut p_stride = stride;
        let mut params: [*mut c_void; 9] = [
            (&mut p_q as *mut u64).cast(),
            (&mut p_k as *mut u64).cast(),
            (&mut p_cos as *mut u64).cast(),
            (&mut p_sin as *mut u64).cast(),
            (&mut p_seq as *mut i32).cast(),
            (&mut p_heads as *mut i32).cast(),
            (&mut p_head_dim as *mut i32).cast(),
            (&mut p_half_rot as *mut i32).cast(),
            (&mut p_stride as *mut i64).cast(),
        ];
        // SAFETY: Parameter layout matches `h3_partial_rope_bf16` ABI exactly.
        unsafe {
            self.driver.launch_kernel(
                self.fn_partial_rope,
                [blocks, 1, 1],
                [threads, 1, 1],
                0,
                stream.raw(),
                params.as_mut_ptr(),
            )?;
        }
        Ok(())
    }

    /// Exact float32 MiniMax-H3 data-ward Euler update on BF16 latent buffer `x`:
    /// `denoised = x + sigma_t * v; x = bf16(ratio * x + (1 - ratio) * denoised)`.
    pub fn euler_step_bf16(
        &self,
        x: CuDevicePtr,
        v: CuDevicePtr,
        sigma_t: f32,
        ratio: f32,
        count: i64,
        stream: StreamHandle,
    ) -> Result<()> {
        if count <= 0 {
            return Ok(());
        }
        let threads = 256u32;
        let blocks = ((count as u64).div_ceil(u64::from(threads))) as u32;
        let mut p_x = x;
        let mut p_v = v;
        let mut p_sigma_t = sigma_t;
        let mut p_ratio = ratio;
        let mut p_count = count;
        let mut params: [*mut c_void; 5] = [
            (&mut p_x as *mut u64).cast(),
            (&mut p_v as *mut u64).cast(),
            (&mut p_sigma_t as *mut f32).cast(),
            (&mut p_ratio as *mut f32).cast(),
            (&mut p_count as *mut i64).cast(),
        ];
        // SAFETY: Parameter layout matches `h3_euler_step_bf16(u64, u64, f32, f32, s64)`.
        unsafe {
            self.driver.launch_kernel(
                self.fn_euler_step,
                [blocks, 1, 1],
                [threads, 1, 1],
                0,
                stream.raw(),
                params.as_mut_ptr(),
            )?;
        }
        Ok(())
    }

    /// Device-to-device async memcpy on `stream` (used to copy pre-refined text rows into
    /// `packed_hidden` at the start of every step without touching host memory).
    pub fn copy_dtod_async(
        &self,
        dst: CuDevicePtr,
        src: CuDevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: Caller supplies valid owned device buffers for `bytes` on live `stream`.
        unsafe {
            self.driver
                .memcpy_dtod_async(dst, src, bytes, stream.raw())?;
        }
        Ok(())
    }
}

impl Drop for H3PtxOps {
    fn drop(&mut self) {
        if !self.module.is_null() {
            // SAFETY: `self.module` was loaded by `cuModuleLoadData` and is unloaded once here
            // before `CudaBlockGraphRuntime` releases the primary context.
            let _ = unsafe { self.driver.module_unload(self.module) };
            self.module = std::ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ember_dit::scheduler::{bf16_bits_to_f32, f32_to_bf16_bits};

    fn to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
        out
    }

    fn from_bf16_bytes(raw: &[u8]) -> Vec<f32> {
        raw.as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf16_bits_to_f32(u16::from_le_bytes(*c)))
            .collect()
    }

    /// Verifies JIT compilation and numerical correctness of all four PTX kernels whenever a
    /// CUDA driver/GPU is present, while passing cleanly on headless CPU-only build machines.
    #[test]
    fn ptx_kernels_jit_compile_and_match_cpu_reference_when_gpu_available() {
        let runtime = match CudaBlockGraphRuntime::new_on_device(0, 0) {
            Ok(rt) => rt,
            Err(_) => return,
        };
        let ptx = H3PtxOps::load(&runtime).expect("H3 PTX 7.0 module must JIT-compile cleanly");
        let stream = runtime.compute_stream_handle();

        // 1. add_bias_bf16
        let y_buf = runtime.alloc_buf(8 * 2).unwrap();
        let b_buf = runtime.alloc_buf(4 * 2).unwrap();
        y_buf
            .upload_sync(&to_bf16_bytes(&[1.0, 2.0, 3.0, 4.0, -1.0, 0.5, 2.5, -3.0]), stream)
            .unwrap();
        b_buf
            .upload_sync(&to_bf16_bytes(&[0.5, -1.0, 2.0, 0.25]), stream)
            .unwrap();
        ptx.add_bias_bf16(y_buf.ptr(), b_buf.ptr(), 2, 4, stream)
            .unwrap();
        let mut out_raw = vec![0u8; 8 * 2];
        y_buf.download_sync(&mut out_raw, stream).unwrap();
        let out = from_bf16_bytes(&out_raw);
        let expected = [1.5_f32, 1.0, 5.0, 4.25, -0.5, -0.5, 4.5, -2.75];
        for (a, b) in out.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-2, "bias mismatch: {a} vs {b}");
        }

        // 2. affine_modulate_bf16: x * (1 + scale) + shift
        let sc_buf = runtime.alloc_buf(4 * 2).unwrap();
        let sh_buf = runtime.alloc_buf(4 * 2).unwrap();
        y_buf
            .upload_sync(&to_bf16_bytes(&[2.0, -4.0, 1.0, 3.0]), stream)
            .unwrap();
        sc_buf
            .upload_sync(&to_bf16_bytes(&[0.5, -0.5, 1.0, 0.0]), stream)
            .unwrap();
        sh_buf
            .upload_sync(&to_bf16_bytes(&[1.0, 2.0, -0.5, 0.25]), stream)
            .unwrap();
        ptx.affine_modulate_bf16(y_buf.ptr(), sc_buf.ptr(), sh_buf.ptr(), 1, 4, stream)
            .unwrap();
        let mut mod_raw = vec![0u8; 4 * 2];
        y_buf.download_sync(&mut mod_raw, stream).unwrap();
        let mod_out = from_bf16_bytes(&mod_raw);
        let mod_exp = [4.0_f32, 0.0, 1.5, 3.25];
        for (a, b) in mod_out.iter().zip(mod_exp.iter()) {
            assert!((a - b).abs() < 2e-2, "modulate mismatch: {a} vs {b}");
        }

        // 3. partial_rope_bf16: rotate [0..96) split-half (pairs (c, c+48)), leave [96..128) untouched.
        let mut q_in = vec![0.0_f32; 128];
        for (i, v) in q_in.iter_mut().enumerate() {
            *v = (i as f32) * 0.125 - 4.0;
        }
        let cos_vals = vec![0.0_f32; 48]; // cos(pi/2) = 0
        let sin_vals = vec![1.0_f32; 48]; // sin(pi/2) = 1 -> (x0, x1) -> (-x1, x0)
        let q_buf = runtime.alloc_buf(128 * 2).unwrap();
        let cos_buf = runtime.alloc_buf(48 * 4).unwrap();
        let sin_buf = runtime.alloc_buf(48 * 4).unwrap();
        q_buf.upload_sync(&to_bf16_bytes(&q_in), stream).unwrap();
        let mut cos_raw = Vec::with_capacity(48 * 4);
        let mut sin_raw = Vec::with_capacity(48 * 4);
        for &v in &cos_vals {
            cos_raw.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &sin_vals {
            sin_raw.extend_from_slice(&v.to_le_bytes());
        }
        cos_buf.upload_sync(&cos_raw, stream).unwrap();
        sin_buf.upload_sync(&sin_raw, stream).unwrap();
        ptx.partial_rope_bf16(
            q_buf.ptr(),
            None,
            cos_buf.ptr(),
            sin_buf.ptr(),
            1,
            1,
            128,
            48,
            128,
            stream,
        )
        .unwrap();
        let mut q_out_raw = vec![0u8; 128 * 2];
        q_buf.download_sync(&mut q_out_raw, stream).unwrap();
        let q_out = from_bf16_bytes(&q_out_raw);
        let q_in_bf16 = from_bf16_bytes(&to_bf16_bytes(&q_in));
        for c in 0..48 {
            assert!(
                (q_out[c] - (-q_in_bf16[c + 48])).abs() < 1e-3,
                "rope c={c}: {} vs {}",
                q_out[c],
                -q_in_bf16[c + 48]
            );
            assert!(
                (q_out[c + 48] - q_in_bf16[c]).abs() < 1e-3,
                "rope c+48={}: {} vs {}",
                c + 48,
                q_out[c + 48],
                q_in_bf16[c]
            );
        }
        for c in 96..128 {
            assert_eq!(
                q_out[c], q_in_bf16[c],
                "pass-through channel {c} must remain untouched"
            );
        }

        // 4. euler_step_bf16: sigma_t = 1.0, ratio = 0.0 -> x = x + v
        let x_buf = runtime.alloc_buf(4 * 2).unwrap();
        let v_buf = runtime.alloc_buf(4 * 2).unwrap();
        x_buf
            .upload_sync(&to_bf16_bytes(&[2.0, -3.0, 0.5, 1.0]), stream)
            .unwrap();
        v_buf
            .upload_sync(&to_bf16_bytes(&[3.0, 4.0, -0.5, 2.5]), stream)
            .unwrap();
        ptx.euler_step_bf16(x_buf.ptr(), v_buf.ptr(), 1.0, 0.0, 4, stream)
            .unwrap();
        let mut e_raw = vec![0u8; 4 * 2];
        x_buf.download_sync(&mut e_raw, stream).unwrap();
        let e_out = from_bf16_bytes(&e_raw);
        let e_exp = [5.0_f32, 1.0, 0.0, 3.5];
        for (a, b) in e_out.iter().zip(e_exp.iter()) {
            assert!((a - b).abs() < 1e-2, "euler mismatch: {a} vs {b}");
        }
    }
}
