//! Safe CUDA kernel & Conv2d (`im2col` + `cuBLASLt`) dispatch wrapper for `sdxl` and
//! `AutoencoderKL` / `AutoencoderKLFlux2` under `--features cuda`.
//!
//! This is the ONLY file in `sdxl` permitted to contain `unsafe` code; every call delegates to
//! the C-ABI sidecar (`libember_kernels_sm{arch}.so`) and `ember_dit::cuda_ffi::CublasLt`.

#![allow(unsafe_code)]

use std::ffi::{c_int, c_void};
use std::path::Path;

use ember_dit::cuda_ffi::{CuDevicePtr, CuResult, CublasLt, DeviceBuf, StreamHandle};
use ember_kernels::abi::{
    EmberConvVaeBundle, EmberCudnnBundle, EmberElementwiseBundle, KernelSidecarBundle,
};

use crate::{Result, SdxlError};

/// Safe Rust wrapper around the `ember_elementwise` + `ember_conv_vae` + optional `ember_cudnn`
/// symbols loaded from `libember_kernels_sm{arch}.so`.
pub struct EmberConvVaeOps {
    _sidecar: KernelSidecarBundle,
    ew: EmberElementwiseBundle,
    cv: EmberConvVaeBundle,
    cudnn: Option<EmberCudnnBundle>,
    cudnn_conv2d_ready: bool,
    cudnn_sdpa_ready: bool,
}

impl EmberConvVaeOps {
    /// Load `libember_kernels_sm{arch}.so` and verify both `ember_elementwise` and
    /// `ember_conv_vae` symbol tables exist. Also eagerly probes runtime `libcudnn.so.9` Conv2d
    /// and SDPA availability (outside CUDA Graph capture) so Tensor Core Conv2d and cuDNN 9
    /// Flash SDPA (crucial for SDXL's `head_dim=64` attention!) are used automatically.
    pub fn load(path: &Path) -> Result<Self> {
        let sidecar = KernelSidecarBundle::load(path)
            .map_err(|e| SdxlError::Cuda(format!("failed to load sidecar: {e}")))?;
        let ew = sidecar
            .require_elementwise()
            .map_err(|e| SdxlError::Cuda(e.to_string()))?;
        let cv = sidecar
            .require_conv_vae()
            .map_err(|e| SdxlError::Cuda(e.to_string()))?;
        let cudnn = sidecar.cudnn;
        let cudnn_conv2d_ready = cudnn
            .and_then(|c| c.conv2d_available)
            .is_some_and(|avail| {
                // SAFETY: `ember_cudnn_conv2d_available` probes `libcudnn.so.9` readiness.
                unsafe { avail() != 0 }
            });
        let cudnn_sdpa_ready = cudnn.is_some_and(|c| {
            // SAFETY: `ember_cudnn_sdpa_available` probes `libcudnn.so.9` Graph API readiness.
            unsafe { (c.sdpa_available)() != 0 }
        });
        Ok(Self {
            _sidecar: sidecar,
            ew,
            cv,
            cudnn,
            cudnn_conv2d_ready,
            cudnn_sdpa_ready,
        })
    }

    /// Whether runtime-loaded cuDNN 9 Tensor Core BF16 Conv2d is available on this host.
    pub fn cudnn_conv2d_ready(&self) -> bool {
        self.cudnn_conv2d_ready
    }

    /// Whether runtime-loaded cuDNN 9 Flash SDPA is available on this host.
    pub fn cudnn_sdpa_ready(&self) -> bool {
        self.cudnn_sdpa_ready
    }

    /// Pre-build and cache a cuDNN 9 Flash SDPA execution plan outside CUDA Graph capture.
    /// Returns `true` if cuDNN 9 finalized a plan for `(batch, heads, seq_q, seq_k, head_dim)`.
    pub fn prepare_cudnn_sdpa(
        &self,
        batch: usize,
        heads: usize,
        seq_q: usize,
        seq_k: usize,
        head_dim: usize,
    ) -> bool {
        if !self.cudnn_sdpa_ready {
            return false;
        }
        let Some(cudnn) = self.cudnn else {
            return false;
        };
        let stride = (heads * head_dim) as i64;
        // SAFETY: Pre-finalizes cuDNN 9 SDPA execution plan for contiguous `[B, S, H, D]`.
        unsafe {
            (cudnn.sdpa_prepare)(
                batch as c_int,
                heads as c_int,
                seq_q as c_int,
                seq_k as c_int,
                head_dim as c_int,
                stride,
                stride,
                stride,
                stride,
            ) == 0
        }
    }

    /// GroupNorm (`[B, C, HW]`, NCHW) with optional fused SiLU activation.
    #[allow(clippy::too_many_arguments)]
    pub fn group_norm_bf16(
        &self,
        x: CuDevicePtr,
        weight: Option<CuDevicePtr>,
        bias: Option<CuDevicePtr>,
        out: CuDevicePtr,
        batch: usize,
        channels: usize,
        hw: usize,
        groups: usize,
        eps: f32,
        apply_silu: bool,
        stream: StreamHandle,
    ) -> Result<()> {
        let w_ptr = weight.map_or(std::ptr::null(), |p| p as *const c_void);
        let b_ptr = bias.map_or(std::ptr::null(), |p| p as *const c_void);
        // SAFETY: Caller provides valid BF16 device buffers sized for `(batch, channels, hw)`.
        check_cu("ember_group_norm_bf16", unsafe {
            (self.cv.group_norm_bf16)(
                x as *const c_void,
                w_ptr,
                b_ptr,
                out as *mut c_void,
                batch as c_int,
                channels as c_int,
                hw as i64,
                groups as c_int,
                eps,
                c_int::from(apply_silu),
                stream.raw(),
            )
        })
    }

    /// BF16 2D convolution on NCHW tensors: uses runtime-loaded cuDNN 9 Tensor Core Conv2d
    /// (`CUDNN_TENSOR_OP_MATH` / `IMPLICIT_PRECOMP_GEMM` with `cublas_ws` 32 MiB workspace) +
    /// NCHW channel bias add whenever available, automatically falling back to strip-tiled
    /// `im2col` + `cuBLASLt` Tensor Core GEMM (FP32 accumulation) + fused bias & NHWC->NCHW
    /// scatter.
    ///
    /// Keeps working scratch strictly bounded to `im2col_buf`, `conv_out_buf`, and `cublas_ws`
    /// at any spatial resolution and is 100% capturable inside `cuStreamBeginCapture` /
    /// `CUgraphExec`.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_bf16(
        &self,
        cublas: &CublasLt,
        x: CuDevicePtr,
        weight: CuDevicePtr,
        bias: Option<CuDevicePtr>,
        out: CuDevicePtr,
        batch: usize,
        c_in: usize,
        h_in: usize,
        w_in: usize,
        c_out: usize,
        k_h: usize,
        k_w: usize,
        pad: usize,
        stride: usize,
        im2col_buf: &DeviceBuf,
        conv_out_buf: &DeviceBuf,
        cublas_ws: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<()> {
        let h_out = (h_in + 2 * pad - k_h) / stride + 1;
        let w_out = (w_in + 2 * pad - k_w) / stride + 1;

        if self.cudnn_conv2d_ready
            && (bias.is_none() || self.cv.add_nchw_bias_bf16.is_some())
            && let Some(cudnn_conv2d) = self.cudnn.and_then(|c| c.conv2d_bf16)
        {
            // SAFETY: Caller supplies valid NCHW BF16 device buffers for `x`, `weight`, `out`,
            // and a valid workspace buffer (`cublas_ws`).
            let rc = unsafe {
                cudnn_conv2d(
                    x as *const c_void,
                    weight as *const c_void,
                    out as *mut c_void,
                    batch as c_int,
                    c_in as c_int,
                    h_in as c_int,
                    w_in as c_int,
                    c_out as c_int,
                    k_h as c_int,
                    k_w as c_int,
                    stride as c_int,
                    stride as c_int,
                    pad as c_int,
                    pad as c_int,
                    1,
                    1,
                    cublas_ws.ptr() as *mut c_void,
                    cublas_ws.bytes(),
                    stream.raw(),
                )
            };
            if rc == 0 {
                if let Some(b) = bias {
                    self.add_nchw_bias_bf16(out, b, batch, c_out, h_out * w_out, stream)?;
                }
                return Ok(());
            }
        }

        let k_dim = c_in * k_h * k_w;

        let col_bytes_per_row = batch
            .checked_mul(w_out)
            .and_then(|v| v.checked_mul(k_dim))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| SdxlError::Cuda("conv2d im2col row size overflow".into()))?;
        let out_bytes_per_row = batch
            .checked_mul(w_out)
            .and_then(|v| v.checked_mul(c_out))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| SdxlError::Cuda("conv2d output row size overflow".into()))?;

        let max_by_col = im2col_buf.bytes() / col_bytes_per_row.max(1);
        let max_by_out = conv_out_buf.bytes() / out_bytes_per_row.max(1);
        let strip_cap = max_by_col.min(max_by_out);
        if strip_cap == 0 {
            return Err(SdxlError::Cuda(format!(
                "conv2d scratch too small for (B={batch}, Cin={c_in}, Cout={c_out}, Hout={h_out}, Wout={w_out}, K={k_h}x{k_w}): need col>={col_bytes_per_row} B (have {}), out>={out_bytes_per_row} B (have {})",
                im2col_buf.bytes(),
                conv_out_buf.bytes()
            )));
        }

        let b_ptr = bias.map_or(std::ptr::null(), |p| p as *const c_void);
        let mut h_start = 0usize;
        while h_start < h_out {
            let strip_h = (h_out - h_start).min(strip_cap);
            let m_rows = batch * strip_h * w_out;

            // SAFETY: Strip bounds verified against `im2col_buf.bytes()` above.
            check_cu("ember_im2col_nchw_strip_bf16", unsafe {
                (self.cv.im2col_nchw_strip_bf16)(
                    x as *const c_void,
                    im2col_buf.ptr() as *mut c_void,
                    batch as c_int,
                    c_in as c_int,
                    h_in as c_int,
                    w_in as c_int,
                    k_h as c_int,
                    k_w as c_int,
                    pad as c_int,
                    pad as c_int,
                    stride as c_int,
                    stride as c_int,
                    h_start as c_int,
                    strip_h as c_int,
                    stream.raw(),
                )
            })?;

            // Weight in TensorFS is row-major `[c_out, c_in, k_h, k_w]` == `[c_out, k_dim]`.
            cublas
                .linear_bf16(
                    im2col_buf.ptr(),
                    weight,
                    conv_out_buf.ptr(),
                    m_rows,
                    c_out,
                    k_dim,
                    cublas_ws,
                    stream,
                )
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;

            // SAFETY: Strip bounds verified against `conv_out_buf.bytes()` and `out` above.
            check_cu("ember_bias_nhwc_to_nchw_strip_bf16", unsafe {
                (self.cv.bias_nhwc_to_nchw_strip_bf16)(
                    conv_out_buf.ptr() as *const c_void,
                    b_ptr,
                    out as *mut c_void,
                    batch as c_int,
                    c_out as c_int,
                    h_out as c_int,
                    w_out as c_int,
                    h_start as c_int,
                    strip_h as c_int,
                    stream.raw(),
                )
            })?;

            h_start += strip_h;
        }
        Ok(())
    }

    /// Row-major BF16 linear `Y[M, N] = X[M, K] @ W[N, K]^T + bias[N]` via `cuBLASLt`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bias_bf16(
        &self,
        cublas: &CublasLt,
        x: CuDevicePtr,
        weight: CuDevicePtr,
        bias: Option<CuDevicePtr>,
        y: CuDevicePtr,
        m: usize,
        n: usize,
        k: usize,
        cublas_ws: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<()> {
        cublas
            .linear_bf16(x, weight, y, m, n, k, cublas_ws, stream)
            .map_err(|e| SdxlError::Cuda(e.to_string()))?;
        if let Some(b) = bias {
            self.add_bias_bf16(y, b, m, n, stream)?;
        }
        Ok(())
    }

    pub fn add_bias_bf16(
        &self,
        x: CuDevicePtr,
        bias: CuDevicePtr,
        rows: usize,
        cols: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        // SAFETY: Caller provides valid BF16 device buffers for `x[rows, cols]` and `bias[cols]`.
        check_cu("ember_add_bias_bf16", unsafe {
            (self.cv.add_bias_bf16)(
                x as *mut c_void,
                bias as *const c_void,
                rows as i64,
                cols as c_int,
                stream.raw(),
            )
        })
    }

    /// In-place NCHW channel-broadcast bias add: `y[b, c, hw] += bias[c]`.
    pub fn add_nchw_bias_bf16(
        &self,
        y: CuDevicePtr,
        bias: CuDevicePtr,
        batch: usize,
        channels: usize,
        hw: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        let f = self.cv.add_nchw_bias_bf16.ok_or_else(|| {
            SdxlError::Cuda(
                "sidecar missing ember_add_nchw_bias_bf16; rebuild with crates/kernels/scripts/build_sidecar.sh"
                    .into(),
            )
        })?;
        // SAFETY: Caller provides valid BF16 device buffers for `y[batch, channels, hw]` and `bias[channels]`.
        check_cu("ember_add_nchw_bias_bf16", unsafe {
            f(
                y as *mut c_void,
                bias as *const c_void,
                batch as c_int,
                channels as c_int,
                hw as i64,
                stream.raw(),
            )
        })
    }

    pub fn nchw_to_nhwc_bf16(
        &self,
        src: CuDevicePtr,
        dst: CuDevicePtr,
        batch: usize,
        channels: usize,
        hw: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        // SAFETY: Caller supplies valid non-aliasing device buffers sized `batch * channels * hw`.
        check_cu("ember_nchw_to_nhwc_bf16", unsafe {
            (self.cv.nchw_to_nhwc_bf16)(
                src as *const c_void,
                dst as *mut c_void,
                batch as c_int,
                channels as c_int,
                hw as i64,
                stream.raw(),
            )
        })
    }

    pub fn nhwc_to_nchw_bf16(
        &self,
        src: CuDevicePtr,
        dst: CuDevicePtr,
        batch: usize,
        channels: usize,
        hw: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        // SAFETY: Caller supplies valid non-aliasing device buffers sized `batch * channels * hw`.
        check_cu("ember_nhwc_to_nchw_bf16", unsafe {
            (self.cv.nhwc_to_nchw_bf16)(
                src as *const c_void,
                dst as *mut c_void,
                batch as c_int,
                channels as c_int,
                hw as i64,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn layer_norm_affine_bf16(
        &self,
        x: CuDevicePtr,
        weight: Option<CuDevicePtr>,
        bias: Option<CuDevicePtr>,
        out: CuDevicePtr,
        rows: usize,
        dim: usize,
        eps: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        let w_ptr = weight.map_or(std::ptr::null(), |p| p as *const c_void);
        let b_ptr = bias.map_or(std::ptr::null(), |p| p as *const c_void);
        // SAFETY: Caller provides valid BF16 device buffers sized `[rows, dim]` and `[dim]`.
        check_cu("ember_layer_norm_affine_bf16", unsafe {
            (self.cv.layer_norm_affine_bf16)(
                x as *const c_void,
                w_ptr,
                b_ptr,
                out as *mut c_void,
                rows as i64,
                dim as c_int,
                eps,
                stream.raw(),
            )
        })
    }

    pub fn geglu_bf16(
        &self,
        proj: CuDevicePtr,
        out: CuDevicePtr,
        rows: usize,
        inner_dim: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        // SAFETY: Caller supplies `proj[rows, 2*inner_dim]` and `out[rows, inner_dim]`.
        check_cu("ember_geglu_bf16", unsafe {
            (self.cv.geglu_bf16)(
                proj as *const c_void,
                out as *mut c_void,
                rows as i64,
                inner_dim as c_int,
                stream.raw(),
            )
        })
    }

    pub fn silu_bf16(
        &self,
        x: CuDevicePtr,
        out: CuDevicePtr,
        count: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        // SAFETY: Caller supplies valid BF16 buffers of `count` elements.
        check_cu("ember_silu_bf16", unsafe {
            (self.ew.silu_bf16)(
                x as *const c_void,
                out as *mut c_void,
                count as i64,
                stream.raw(),
            )
        })
    }

    pub fn broadcast_time_emb_add_bf16(
        &self,
        x: CuDevicePtr,
        temb: CuDevicePtr,
        batch: usize,
        channels: usize,
        hw: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        // SAFETY: Caller supplies `x[batch, channels, hw]` and `temb[batch, channels]`.
        check_cu("ember_broadcast_time_emb_add_bf16", unsafe {
            (self.cv.broadcast_time_emb_add_bf16)(
                x as *mut c_void,
                temb as *const c_void,
                batch as c_int,
                channels as c_int,
                hw as i64,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upsample_nearest_2x_bf16(
        &self,
        src: CuDevicePtr,
        dst: CuDevicePtr,
        batch: usize,
        channels: usize,
        h_in: usize,
        w_in: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        // SAFETY: Caller supplies `src[B, C, H, W]` and `dst[B, C, 2H, 2W]`.
        check_cu("ember_upsample_nearest_2x_bf16", unsafe {
            (self.cv.upsample_nearest_2x_bf16)(
                src as *const c_void,
                dst as *mut c_void,
                batch as c_int,
                channels as c_int,
                h_in as c_int,
                w_in as c_int,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn channel_concat_bf16(
        &self,
        a: CuDevicePtr,
        b: CuDevicePtr,
        out: CuDevicePtr,
        batch: usize,
        c_a: usize,
        c_b: usize,
        hw: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        // SAFETY: Caller supplies `a[B, c_a, hw]`, `b[B, c_b, hw]`, `out[B, c_a+c_b, hw]`.
        check_cu("ember_channel_concat_bf16", unsafe {
            (self.cv.channel_concat_bf16)(
                a as *const c_void,
                b as *const c_void,
                out as *mut c_void,
                batch as c_int,
                c_a as c_int,
                c_b as c_int,
                hw as i64,
                stream.raw(),
            )
        })
    }

    pub fn add_residual_bf16(
        &self,
        dst: CuDevicePtr,
        a: CuDevicePtr,
        b: CuDevicePtr,
        count: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        // SAFETY: Caller supplies valid BF16 buffers of `count` elements.
        check_cu("ember_add_residual_bf16", unsafe {
            (self.cv.add_residual_bf16)(
                dst as *mut c_void,
                a as *const c_void,
                b as *const c_void,
                count as i64,
                stream.raw(),
            )
        })
    }

    pub fn scale_bf16(
        &self,
        src: CuDevicePtr,
        dst: CuDevicePtr,
        scale: f32,
        count: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        // SAFETY: Caller supplies valid BF16 buffers of `count` elements.
        check_cu("ember_scale_bf16", unsafe {
            (self.cv.scale_bf16)(
                src as *const c_void,
                dst as *mut c_void,
                scale,
                count as i64,
                stream.raw(),
            )
        })
    }

    pub fn cfg_blend_bf16(
        &self,
        uncond: CuDevicePtr,
        cond: CuDevicePtr,
        out: CuDevicePtr,
        guidance: f32,
        count: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        // SAFETY: Caller supplies valid BF16 buffers of `count` elements.
        check_cu("ember_cfg_blend_bf16", unsafe {
            (self.cv.cfg_blend_bf16)(
                uncond as *const c_void,
                cond as *const c_void,
                out as *mut c_void,
                guidance,
                count as i64,
                stream.raw(),
            )
        })
    }

    pub fn euler_step_bf16(
        &self,
        x: CuDevicePtr,
        pred: CuDevicePtr,
        dt: f32,
        count: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        // SAFETY: Caller supplies valid BF16 buffers of `count` elements.
        check_cu("ember_euler_step_bf16", unsafe {
            (self.ew.euler_step_bf16)(
                x as *mut c_void,
                pred as *const c_void,
                dt,
                count as i64,
                stream.raw(),
            )
        })
    }

    /// Tiled online-softmax Flash SDPA supporting both UNet (`head_dim=64`) and VAE (`head_dim=512`).
    #[allow(clippy::too_many_arguments)]
    pub fn flash_sdpa_bf16(
        &self,
        q: CuDevicePtr,
        k: CuDevicePtr,
        v: CuDevicePtr,
        out: CuDevicePtr,
        batch: usize,
        heads: usize,
        seq_q: usize,
        seq_k: usize,
        head_dim: usize,
        scale: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        if head_dim <= 256 {
            let stride = (heads * head_dim) as i64;
            if self.cudnn_sdpa_ready
                && let Some(cudnn) = self.cudnn
            {
                // SAFETY: Caller supplies valid 16-byte-aligned `[batch, seq, heads * head_dim]`
                // BF16 device buffers; falls back cleanly to `ember_flash_sdpa_bf16` if unsupported.
                let rc = unsafe {
                    (cudnn.sdpa_bf16)(
                        q as *const c_void,
                        k as *const c_void,
                        v as *const c_void,
                        out as *mut c_void,
                        batch as c_int,
                        heads as c_int,
                        seq_q as c_int,
                        seq_k as c_int,
                        head_dim as c_int,
                        stride,
                        stride,
                        stride,
                        stride,
                        scale,
                        stream.raw(),
                    )
                };
                if rc == 0 {
                    return Ok(());
                }
            }
            // SAFETY: Caller supplies valid `[batch, seq, heads * head_dim]` BF16 buffers.
            check_cu("ember_flash_sdpa_bf16", unsafe {
                (self.ew.flash_sdpa_bf16)(
                    q as *const c_void,
                    k as *const c_void,
                    v as *const c_void,
                    out as *mut c_void,
                    batch as c_int,
                    heads as c_int,
                    seq_q as c_int,
                    seq_k as c_int,
                    head_dim as c_int,
                    stride,
                    stride,
                    stride,
                    stride,
                    scale,
                    stream.raw(),
                )
            })
        } else {
            // SAFETY: Caller supplies valid `[batch, seq, heads * head_dim]` BF16 buffers (hd <= 512).
            check_cu("ember_flash_sdpa_hd512_bf16", unsafe {
                (self.cv.flash_sdpa_hd512_bf16)(
                    q as *const c_void,
                    k as *const c_void,
                    v as *const c_void,
                    out as *mut c_void,
                    batch as c_int,
                    heads as c_int,
                    seq_q as c_int,
                    seq_k as c_int,
                    head_dim as c_int,
                    scale,
                    stream.raw(),
                )
            })
        }
    }

    /// Fused FLUX.2 `AutoencoderKLFlux2` batch-norm de-normalization + 2x2 unpatchify.
    #[allow(clippy::too_many_arguments)]
    pub fn flux2_unpatchify_bn_bf16(
        &self,
        tokens_bf16: CuDevicePtr,
        running_mean_f32: Option<CuDevicePtr>,
        running_var_f32: Option<CuDevicePtr>,
        out_nchw_bf16: CuDevicePtr,
        rows: usize,
        cols: usize,
        z_channels: usize,
        bn_eps: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        let mean_ptr = running_mean_f32.map_or(std::ptr::null(), |p| p as *const f32);
        let var_ptr = running_var_f32.map_or(std::ptr::null(), |p| p as *const f32);
        // SAFETY: Caller provides valid BF16 token/output buffers and optional F32 BN stats.
        check_cu("ember_flux2_unpatchify_bn_bf16", unsafe {
            (self.cv.flux2_unpatchify_bn_bf16)(
                tokens_bf16 as *const c_void,
                mean_ptr,
                var_ptr,
                out_nchw_bf16 as *mut c_void,
                rows as c_int,
                cols as c_int,
                z_channels as c_int,
                bn_eps,
                stream.raw(),
            )
        })
    }
}

/// Query process peak host RSS (`VmHWM`) in bytes on Linux (`0` on unsupported platforms).
pub fn read_peak_host_rss_bytes() -> u64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = std::fs::read_to_string("/proc/self/status") {
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("VmHWM:") {
                    let kb_str = rest.split_whitespace().next().unwrap_or("0");
                    if let Ok(kb) = kb_str.parse::<u64>() {
                        return kb * 1024;
                    }
                }
            }
        }
        0
    }
    #[cfg(not(target_os = "linux"))]
    {
        0
    }
}

fn check_cu(op: &'static str, code: CuResult) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(SdxlError::Cuda(format!("{op} failed with CUresult {code}")))
    }
}
