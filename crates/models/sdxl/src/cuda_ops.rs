//! Safe CUDA kernel & Conv2d (`cuDNN 9` / `im2col + cuBLASLt`) dispatch adapter for `sdxl`
//! and `AutoencoderKL` / `AutoencoderKLFlux2` under `--features cuda`.
//!
//! Zero `unsafe` code: every kernel launch delegates directly to [`strassen::cuda_ffi::StrassenConvVaeOps`].

use std::path::Path;

use strassen::cuda_ffi::{CuDevicePtr, CublasLt, DeviceBuf, StreamHandle};

use crate::{Result, SdxlError};

/// Thin error-mapping adapter around [`strassen::cuda_ffi::StrassenConvVaeOps`].
pub struct StrassenConvVaeOps {
    inner: strassen::cuda_ffi::StrassenConvVaeOps,
}

impl StrassenConvVaeOps {
    pub fn load(path: &Path) -> Result<Self> {
        let inner = strassen::cuda_ffi::StrassenConvVaeOps::load(path)
            .map_err(|e| SdxlError::Cuda(e.to_string()))?;
        Ok(Self { inner })
    }

    pub fn cudnn_conv2d_ready(&self) -> bool {
        self.inner.cudnn_conv2d_ready()
    }

    pub fn cudnn_sdpa_ready(&self) -> bool {
        self.inner.cudnn_sdpa_ready()
    }

    pub fn prepare_cudnn_sdpa(
        &self,
        batch: usize,
        heads: usize,
        seq_q: usize,
        seq_k: usize,
        head_dim: usize,
    ) -> bool {
        self.inner
            .prepare_cudnn_sdpa(batch, heads, seq_q, seq_k, head_dim)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prepare_cudnn_conv2d(
        &self,
        batch: usize,
        c_in: usize,
        h_in: usize,
        w_in: usize,
        c_out: usize,
        k_h: usize,
        k_w: usize,
        stride: usize,
        pad: usize,
    ) -> bool {
        self.inner
            .prepare_cudnn_conv2d(batch, c_in, h_in, w_in, c_out, k_h, k_w, stride, pad)
    }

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
        self.inner
            .group_norm_bf16(
                x, weight, bias, out, batch, channels, hw, groups, eps, apply_silu, stream,
            )
            .map_err(|e| SdxlError::Cuda(e.to_string()))
    }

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
        self.inner
            .conv2d_bf16(
                cublas,
                x,
                weight,
                bias,
                out,
                batch,
                c_in,
                h_in,
                w_in,
                c_out,
                k_h,
                k_w,
                pad,
                stride,
                im2col_buf,
                conv_out_buf,
                cublas_ws,
                stream,
            )
            .map_err(|e| SdxlError::Cuda(e.to_string()))
    }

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
        self.inner
            .linear_bias_bf16(cublas, x, weight, bias, y, m, n, k, cublas_ws, stream)
            .map_err(|e| SdxlError::Cuda(e.to_string()))
    }

    pub fn add_bias_bf16(
        &self,
        x: CuDevicePtr,
        bias: CuDevicePtr,
        rows: usize,
        cols: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        self.inner
            .add_bias_bf16(x, bias, rows, cols, stream)
            .map_err(|e| SdxlError::Cuda(e.to_string()))
    }

    pub fn add_nchw_bias_bf16(
        &self,
        y: CuDevicePtr,
        bias: CuDevicePtr,
        batch: usize,
        channels: usize,
        hw: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        self.inner
            .add_nchw_bias_bf16(y, bias, batch, channels, hw, stream)
            .map_err(|e| SdxlError::Cuda(e.to_string()))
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
        self.inner
            .nchw_to_nhwc_bf16(src, dst, batch, channels, hw, stream)
            .map_err(|e| SdxlError::Cuda(e.to_string()))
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
        self.inner
            .nhwc_to_nchw_bf16(src, dst, batch, channels, hw, stream)
            .map_err(|e| SdxlError::Cuda(e.to_string()))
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
        self.inner
            .layer_norm_affine_bf16(x, weight, bias, out, rows, dim, eps, stream)
            .map_err(|e| SdxlError::Cuda(e.to_string()))
    }

    pub fn geglu_bf16(
        &self,
        proj: CuDevicePtr,
        out: CuDevicePtr,
        rows: usize,
        inner_dim: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        self.inner
            .geglu_bf16(proj, out, rows, inner_dim, stream)
            .map_err(|e| SdxlError::Cuda(e.to_string()))
    }

    pub fn silu_bf16(
        &self,
        x: CuDevicePtr,
        out: CuDevicePtr,
        count: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        self.inner
            .silu_bf16(x, out, count, stream)
            .map_err(|e| SdxlError::Cuda(e.to_string()))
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
        self.inner
            .broadcast_time_emb_add_bf16(x, temb, batch, channels, hw, stream)
            .map_err(|e| SdxlError::Cuda(e.to_string()))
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
        self.inner
            .upsample_nearest_2x_bf16(src, dst, batch, channels, h_in, w_in, stream)
            .map_err(|e| SdxlError::Cuda(e.to_string()))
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
        self.inner
            .channel_concat_bf16(a, b, out, batch, c_a, c_b, hw, stream)
            .map_err(|e| SdxlError::Cuda(e.to_string()))
    }

    pub fn add_residual_bf16(
        &self,
        dst: CuDevicePtr,
        a: CuDevicePtr,
        b: CuDevicePtr,
        count: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        self.inner
            .add_residual_bf16(dst, a, b, count, stream)
            .map_err(|e| SdxlError::Cuda(e.to_string()))
    }

    pub fn scale_bf16(
        &self,
        src: CuDevicePtr,
        dst: CuDevicePtr,
        scale: f32,
        count: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        self.inner
            .scale_bf16(src, dst, scale, count, stream)
            .map_err(|e| SdxlError::Cuda(e.to_string()))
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
        self.inner
            .cfg_blend_bf16(uncond, cond, out, guidance, count, stream)
            .map_err(|e| SdxlError::Cuda(e.to_string()))
    }

    pub fn euler_step_bf16(
        &self,
        x: CuDevicePtr,
        pred: CuDevicePtr,
        dt: f32,
        count: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        self.inner
            .euler_step_bf16(x, pred, dt, count, stream)
            .map_err(|e| SdxlError::Cuda(e.to_string()))
    }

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
        self.inner
            .flash_sdpa_bf16(
                q, k, v, out, batch, heads, seq_q, seq_k, head_dim, scale, stream,
            )
            .map_err(|e| SdxlError::Cuda(e.to_string()))
    }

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
        self.inner
            .flux2_unpatchify_bn_bf16(
                tokens_bf16,
                running_mean_f32,
                running_var_f32,
                out_nchw_bf16,
                rows,
                cols,
                z_channels,
                bn_eps,
                stream,
            )
            .map_err(|e| SdxlError::Cuda(e.to_string()))
    }
}

/// Query process peak host RSS (`VmHWM`) in bytes on Linux (`0` on unsupported platforms).
pub fn read_peak_host_rss_bytes() -> u64 {
    strassen::tensor::read_peak_host_rss_bytes()
}
