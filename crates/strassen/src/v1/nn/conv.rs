//! 2D, Causal 3D Video, and strict-FP32 1D / Transposed-1D Convolutions (`strassen::nn`).
//!
//! Strictly `#![forbid(unsafe_code)]`:
//! - [`Conv2d`]: cuDNN 9 NHWC/NCHW Graph Tensor Core dispatch + strip-tiled `im2col + cuBLASLt`
//!   fallback, plus [`Conv2d::forward_tiled`] overlap-blended spatial tiling for 6 GiB VAEs.
//! - [`Conv3d`]: symmetric & causal 3D convolutions with [`CausalConvCache`] temporal halo
//!   streaming + quantized `conv8_3d` dispatch when stored in `int8.convrot`.
//! - [`Conv1d`] & [`ConvTranspose1d`]: strict-FP32 capable 1D audio / vocoder convolutions.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use crate::v1::ctx::StepCtx;
#[cfg(feature = "cuda")]
use crate::v1::nn::ops::{add_in_place, copy_into, to_dtype, to_layout};
use crate::v1::nn::ops::{cat, contiguous};
use crate::v1::tensor::{DType, Layout, Tensor};
use crate::v1::weights::{CausalPad3d, Conv2dConfig, Conv3dConfig, WeightTensor};
use crate::{Error, Result};

#[cfg(feature = "cuda")]
use crate::cuda_ffi::CuDevicePtr;
#[cfg(feature = "cuda")]
use crate::kernels::QuantLane;
#[cfg(feature = "cuda")]
use crate::ops::gpu as gpu_ops;
#[cfg(feature = "cuda")]
use crate::raw_tensor::TensorView;
#[cfg(feature = "metal")]
use crate::metal_ffi::{Im2ColParams, MetalBufSlice, MetalDType, to_u32};

/// Spatial overlap-tiling configuration for [`Conv2d::forward_tiled`] on 6 GiB VAEs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SpatialTileConfig {
    pub tile_height: usize,
    pub tile_width: usize,
    pub overlap_y: usize,
    pub overlap_x: usize,
}

impl SpatialTileConfig {
    pub fn new(
        tile_height: usize,
        tile_width: usize,
        overlap_y: usize,
        overlap_x: usize,
    ) -> Result<Self> {
        if tile_height == 0 || tile_width == 0 {
            return Err(Error::Config(
                "SpatialTileConfig tile_height and tile_width must be >= 1".into(),
            ));
        }
        if overlap_y >= tile_height || overlap_x >= tile_width {
            return Err(Error::Config(format!(
                "SpatialTileConfig overlap ({overlap_y}, {overlap_x}) must be strictly smaller than tile ({tile_height}, {tile_width})"
            )));
        }
        Ok(Self {
            tile_height,
            tile_width,
            overlap_y,
            overlap_x,
        })
    }
}

/// 2D Convolution (`[N, C_in, H, W]` NCHW or `[N, H, W, C_in]` NHWC).
#[derive(Debug, Clone)]
pub struct Conv2d {
    pub weight: WeightTensor,
    pub bias: Option<WeightTensor>,
    pub config: Conv2dConfig,
    pub lora_target: String,
}

impl Conv2d {
    /// Compute output spatial `(h_out, w_out)` for input `(h_in, w_in)`.
    pub fn output_hw(&self, h_in: usize, w_in: usize) -> Result<(usize, usize)> {
        let cfg = self.config;
        let eff_kh = cfg.dilation.0 * (cfg.kernel.0.saturating_sub(1)) + 1;
        let eff_kw = cfg.dilation.1 * (cfg.kernel.1.saturating_sub(1)) + 1;
        let h_num = h_in + 2 * cfg.padding.0;
        let w_num = w_in + 2 * cfg.padding.1;
        if cfg.stride.0 == 0 || cfg.stride.1 == 0 || h_num < eff_kh || w_num < eff_kw {
            return Err(Error::Config(format!(
                "Conv2d {:?}: invalid spatial geometry in=({h_in},{w_in}), kernel={:?}, stride={:?}, pad={:?}, dilation={:?}",
                self.weight.key, cfg.kernel, cfg.stride, cfg.padding, cfg.dilation
            )));
        }
        Ok((
            (h_num - eff_kh) / cfg.stride.0 + 1,
            (w_num - eff_kw) / cfg.stride.1 + 1,
        ))
    }

    /// Execute 2D convolution on `[N, C_in, H, W]` (NCHW) or `[N, H, W, C_in]` (NHWC).
    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        x.validate_live()?;
        if x.ndim() != 4 {
            return Err(Error::Config(format!(
                "Conv2d {:?} expects 4D input, got {:?}",
                self.weight.key,
                x.shape()
            )));
        }
        let is_nhwc = x.layout() == Layout::Nhwc;
        let (n, c_in, h_in, w_in) = if is_nhwc {
            (x.dim(0)?, x.dim(3)?, x.dim(1)?, x.dim(2)?)
        } else {
            (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?)
        };
        if c_in != self.config.in_channels {
            return Err(Error::Config(format!(
                "Conv2d {:?} input channels {c_in} != configured {}",
                self.weight.key, self.config.in_channels
            )));
        }
        let (h_out, w_out) = self.output_hw(h_in, w_in)?;
        let c_out = self.config.out_channels;
        let x_c = contiguous(ctx, x)?;
        let out_shape = if is_nhwc {
            [n, h_out, w_out, c_out]
        } else {
            [n, c_out, h_out, w_out]
        };
        let out = ctx
            .alloc(out_shape, x_c.dtype())?
            .with_layout(if is_nhwc { Layout::Nhwc } else { Layout::Nchw });
        let _verify = ctx.enter_verified_op("conv2d", &[&out]);

        #[cfg(feature = "cuda")]
        if ctx.engine().is_cuda() {
            return self.forward_cuda(ctx, &x_c, &out, is_nhwc, n, c_in, h_in, w_in, h_out, w_out);
        }

        #[cfg(feature = "metal")]
        if ctx.engine().is_metal() {
            return self.forward_metal(ctx, &x_c, &out, is_nhwc, n, c_in, h_in, w_in, h_out, w_out);
        }

        if ctx.engine().is_dry_run() {
            let c = self.config;
            let tag = format!(
                "conv2d:n={n},ci={c_in},hi={h_in},wi={w_in},co={c_out},kh={},kw={},sh={},sw={},ph={},pw={},dh={},dw={},g={},layout={},dtype={}",
                c.kernel.0, c.kernel.1, c.stride.0, c.stride.1, c.padding.0, c.padding.1, c.dilation.0, c.dilation.1, c.groups,
                if is_nhwc { "nhwc" } else { "nchw" }, x_c.dtype()
            );
            ctx.record_dry_run_op("conv2d", &[&x_c], &[&out], Some(tag));
            return Ok(out);
        }

        self.forward_cpu(ctx, &x_c, &out, is_nhwc, n, c_in, h_in, w_in, h_out, w_out)?;
        Ok(out)
    }

    #[cfg(feature = "metal")]
    #[allow(clippy::too_many_arguments)]
    fn forward_metal(
        &self,
        ctx: &StepCtx,
        x_c: &Tensor,
        out: &Tensor,
        is_nhwc: bool,
        n: usize,
        c_in: usize,
        h_in: usize,
        w_in: usize,
        h_out: usize,
        w_out: usize,
    ) -> Result<Tensor> {
        let cfg = self.config;
        if cfg.groups != 1 {
            return Err(Error::Unsupported(format!(
                "Metal Conv2d {:?} with groups={} is not yet implemented (only groups=1 supported)",
                self.weight.key, cfg.groups
            )));
        }
        let dt = MetalDType::from_dtype(x_c.dtype())?;
        if self.weight.dtype != x_c.dtype() {
            return Err(Error::Config(format!(
                "Metal Conv2d {:?} weight dtype {} != input dtype {}",
                self.weight.key,
                self.weight.dtype,
                x_c.dtype()
            )));
        }
        let c_out = cfg.out_channels;
        let (kh, kw) = cfg.kernel;
        let k_cols = c_in * kh * kw;
        let m_rows = n * h_out * w_out;

        ctx.scope(|s| {
            // Ensure input is NCHW for `im2col_2d`.
            let x_nchw_opt = if is_nhwc {
                let tmp = s.alloc([n, c_in, h_in, w_in], x_c.dtype())?;
                let metal = s.engine().metal_inner()?;
                let (src_b, src_o) = metal.resolve_tensor(x_c)?;
                let (dst_b, dst_o) = metal.resolve_tensor_mut(&tmp)?;
                metal.ctx().nhwc_to_nchw(
                    MetalBufSlice::new(&src_b, src_o),
                    MetalBufSlice::new(&dst_b, dst_o),
                    n,
                    c_in,
                    h_in,
                    w_in,
                    dt,
                )?;
                Some(tmp)
            } else {
                None
            };
            let x_nchw = x_nchw_opt.as_ref().unwrap_or(x_c);

            // im2col -> [N * H_out * W_out, C_in * Kh * Kw]
            let col = s.alloc([m_rows, k_cols], x_c.dtype())?;
            let out_nhwc_opt = if is_nhwc {
                None
            } else {
                Some(s.alloc([n, h_out, w_out, c_out], x_c.dtype())?)
            };
            let gemm_out = out_nhwc_opt.as_ref().unwrap_or(out);

            let metal = s.engine().metal_inner()?;
            let (x_buf, x_off) = metal.resolve_tensor(x_nchw)?;
            let (col_buf, col_off) = metal.resolve_tensor_mut(&col)?;
            let (w_buf, w_off) = metal.resolve_tensor(self.weight.as_tensor())?;
            let (g_buf, g_off) = metal.resolve_tensor_mut(gemm_out)?;
            let bias_res = match &self.bias {
                Some(b) => {
                    let b_dt = MetalDType::from_dtype(b.dtype)?;
                    let (b_buf, b_off) = metal.resolve_tensor(b.as_tensor())?;
                    Some((b_buf, b_off, b_dt))
                }
                None => None,
            };
            let bias_arg = bias_res
                .as_ref()
                .map(|(b_buf, b_off, b_dt)| (MetalBufSlice::new(b_buf, *b_off), *b_dt));

            metal.ctx().im2col_2d(
                MetalBufSlice::new(&x_buf, x_off),
                MetalBufSlice::new(&col_buf, col_off),
                Im2ColParams {
                    n: to_u32(n, "im2col.n")?,
                    c_in: to_u32(c_in, "im2col.c_in")?,
                    h_in: to_u32(h_in, "im2col.h_in")?,
                    w_in: to_u32(w_in, "im2col.w_in")?,
                    h_out: to_u32(h_out, "im2col.h_out")?,
                    w_out: to_u32(w_out, "im2col.w_out")?,
                    kh: to_u32(kh, "im2col.kh")?,
                    kw: to_u32(kw, "im2col.kw")?,
                    stride_h: to_u32(cfg.stride.0, "im2col.stride_h")?,
                    stride_w: to_u32(cfg.stride.1, "im2col.stride_w")?,
                    pad_h: to_u32(cfg.padding.0, "im2col.pad_h")?,
                    pad_w: to_u32(cfg.padding.1, "im2col.pad_w")?,
                    dil_h: to_u32(cfg.dilation.0, "im2col.dil_h")?,
                    dil_w: to_u32(cfg.dilation.1, "im2col.dil_w")?,
                    _p0: 0,
                    _p1: 0,
                },
                dt,
            )?;

            metal.ctx().matmul_nt(
                MetalBufSlice::new(&col_buf, col_off),
                MetalBufSlice::new(&w_buf, w_off),
                bias_arg,
                MetalBufSlice::new(&g_buf, g_off),
                m_rows,
                c_out,
                k_cols,
                dt,
            )?;

            if !is_nhwc {
                let (o_buf, o_off) = metal.resolve_tensor_mut(out)?;
                metal.ctx().nhwc_to_nchw(
                    MetalBufSlice::new(&g_buf, g_off),
                    MetalBufSlice::new(&o_buf, o_off),
                    n,
                    c_out,
                    h_out,
                    w_out,
                    dt,
                )?;
            }
            Ok(())
        })?;

        Ok(out.clone())
    }

    /// Execute overlap-tiled 2D convolution over `[N, C_in, H, W]` with smooth linear ramp
    /// blending across tile overlap margins (keeps peak activation scratch bounded on 6 GiB VAEs).
    pub fn forward_tiled(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        tile: SpatialTileConfig,
    ) -> Result<Tensor> {
        x.validate_live()?;
        if x.ndim() != 4 {
            return Err(Error::Config(format!(
                "Conv2d::forward_tiled expects 4D [N, C, H, W], got {:?}",
                x.shape()
            )));
        }
        if x.layout() == Layout::Nhwc {
            return Err(Error::Unsupported(
                "Conv2d::forward_tiled currently expects NCHW layout; convert with to_layout(Layout::Nchw) first".into(),
            ));
        }
        let (n, c_in, h_in, w_in) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?);
        if c_in != self.config.in_channels {
            return Err(Error::Config(format!(
                "Conv2d::forward_tiled input channels {c_in} != configured {}",
                self.config.in_channels
            )));
        }
        // Fast path: input already fits inside one tile.
        if h_in <= tile.tile_height && w_in <= tile.tile_width {
            return self.forward(ctx, x);
        }
        if self.config.stride != (1, 1) {
            return Err(Error::Unsupported(
                "Conv2d::forward_tiled currently requires stride=(1, 1) for exact overlap alignment"
                    .into(),
            ));
        }

        let (h_out, w_out) = self.output_hw(h_in, w_in)?;
        if h_out != h_in || w_out != w_in {
            return Err(Error::Unsupported(format!(
                "Conv2d::forward_tiled requires same-padding geometry (h_out==h_in && w_out==w_in), got in=({h_in},{w_in}) -> out=({h_out},{w_out})"
            )));
        }
        let (pad_y, pad_x) = self.config.padding;
        if h_in > tile.tile_height && tile.overlap_y < 2 * pad_y {
            return Err(Error::Config(format!(
                "Conv2d::forward_tiled overlap_y ({}) must be >= 2 * padding.0 ({}) to eliminate interior tile-border zero-padding contamination",
                tile.overlap_y,
                2 * pad_y
            )));
        }
        if w_in > tile.tile_width && tile.overlap_x < 2 * pad_x {
            return Err(Error::Config(format!(
                "Conv2d::forward_tiled overlap_x ({}) must be >= 2 * padding.1 ({}) to eliminate interior tile-border zero-padding contamination",
                tile.overlap_x,
                2 * pad_x
            )));
        }
        let c_out = self.config.out_channels;

        #[cfg(feature = "cuda")]
        if ctx.engine().is_cuda() {
            return Err(Error::Unsupported(
                "CUDA Conv2d::forward_tiled spatial overlap blending for inputs larger than tile size is not yet implemented; use Conv2d::forward or increase tile size"
                    .into(),
            ));
        }

        let out = ctx.alloc([n, c_out, h_out, w_out], x.dtype())?.with_layout(Layout::Nchw);
        let mut acc = vec![0.0f64; n * c_out * h_out * w_out];
        let mut wsum = vec![0.0f64; h_out * w_out];

        let step_y = tile.tile_height - tile.overlap_y;
        let step_x = tile.tile_width - tile.overlap_x;
        let mut y0 = 0usize;
        loop {
            let y1 = (y0 + tile.tile_height).min(h_in);
            let tile_y0 = y1.saturating_sub(tile.tile_height);
            let mut x0 = 0usize;
            loop {
                let x1 = (x0 + tile.tile_width).min(w_in);
                let tile_x0 = x1.saturating_sub(tile.tile_width);
                let th = y1 - tile_y0;
                let tw = x1 - tile_x0;

                ctx.scope(|s| {
                    let patch = x
                        .narrow(2, tile_y0, th)?
                        .narrow(3, tile_x0, tw)?
                        .contiguous(s)?;
                    let patch_out = self.forward(s, &patch)?;
                    let p_vals = s.engine().read_tensor_f32_cpu(&patch_out)?;
                    let ph = patch_out.dim(2)?;
                    let pw = patch_out.dim(3)?;

                    // Feathering weights in [0, 1] along tile edges that border another tile.
                    for py in 0..ph {
                        let gy = tile_y0 + py;
                        if gy >= h_out {
                            continue;
                        }
                        let wy = tile_blend_weight(
                            py,
                            ph,
                            tile_y0 > 0,
                            y1 < h_in,
                            tile.overlap_y,
                            pad_y,
                        );
                        for px in 0..pw {
                            let gx = tile_x0 + px;
                            if gx >= w_out {
                                continue;
                            }
                            let wx = tile_blend_weight(
                                px,
                                pw,
                                tile_x0 > 0,
                                x1 < w_in,
                                tile.overlap_x,
                                pad_x,
                            );
                            let wt = wy * wx;
                            wsum[gy * w_out + gx] += wt;
                            for bi in 0..n {
                                for ci in 0..c_out {
                                    let src_idx = ((bi * c_out + ci) * ph + py) * pw + px;
                                    let dst_idx = ((bi * c_out + ci) * h_out + gy) * w_out + gx;
                                    acc[dst_idx] += f64::from(p_vals[src_idx]) * wt;
                                }
                            }
                        }
                    }
                    Ok(())
                })?;

                if x1 >= w_in {
                    break;
                }
                x0 += step_x;
            }
            if y1 >= h_in {
                break;
            }
            y0 += step_y;
        }

        let mut res = vec![0.0f32; n * c_out * h_out * w_out];
        for bi in 0..n {
            for ci in 0..c_out {
                for gy in 0..h_out {
                    for gx in 0..w_out {
                        let idx = ((bi * c_out + ci) * h_out + gy) * w_out + gx;
                        let denom = wsum[gy * w_out + gx].max(1e-12);
                        res[idx] = (acc[idx] / denom) as f32;
                    }
                }
            }
        }
        ctx.engine().write_tensor_f32_cpu(&out, &res)?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_cpu(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        out: &Tensor,
        is_nhwc: bool,
        n: usize,
        c_in: usize,
        h_in: usize,
        w_in: usize,
        h_out: usize,
        w_out: usize,
    ) -> Result<()> {
        let cfg = self.config;
        let x_vals = ctx.engine().read_tensor_f32_cpu(x)?;
        let w_vals = ctx.engine().read_weight_f32_cpu(&self.weight)?;
        let b_vals = match &self.bias {
            Some(b) => Some(ctx.engine().read_weight_f32_cpu(b)?),
            None => None,
        };
        let c_out = cfg.out_channels;
        let groups = cfg.groups;
        let cin_g = c_in / groups;
        let cout_g = c_out / groups;
        let (kh, kw) = cfg.kernel;
        let (sh, sw) = cfg.stride;
        let (ph, pw) = cfg.padding;
        let (dh, dw) = cfg.dilation;

        let mut y = vec![0.0f32; n * c_out * h_out * w_out];
        for bi in 0..n {
            for g in 0..groups {
                for oc_l in 0..cout_g {
                    let oc = g * cout_g + oc_l;
                    let bias_val = b_vals.as_ref().map_or(0.0f64, |b| f64::from(b[oc]));
                    for oh in 0..h_out {
                        for ow in 0..w_out {
                            let mut acc = bias_val;
                            for ic_l in 0..cin_g {
                                let ic = g * cin_g + ic_l;
                                for ky in 0..kh {
                                    let iy_s = (oh * sh + ky * dh) as isize - ph as isize;
                                    if iy_s < 0 || iy_s >= h_in as isize {
                                        continue;
                                    }
                                    let iy = iy_s as usize;
                                    for kx in 0..kw {
                                        let ix_s = (ow * sw + kx * dw) as isize - pw as isize;
                                        if ix_s < 0 || ix_s >= w_in as isize {
                                            continue;
                                        }
                                        let ix = ix_s as usize;
                                        let x_idx = if is_nhwc {
                                            ((bi * h_in + iy) * w_in + ix) * c_in + ic
                                        } else {
                                            ((bi * c_in + ic) * h_in + iy) * w_in + ix
                                        };
                                        let w_idx = ((oc * cin_g + ic_l) * kh + ky) * kw + kx;
                                        acc += f64::from(x_vals[x_idx]) * f64::from(w_vals[w_idx]);
                                    }
                                }
                            }
                            let y_idx = if is_nhwc {
                                ((bi * h_out + oh) * w_out + ow) * c_out + oc
                            } else {
                                ((bi * c_out + oc) * h_out + oh) * w_out + ow
                            };
                            y[y_idx] = acc as f32;
                        }
                    }
                }
            }
        }
        ctx.engine().write_tensor_f32_cpu(out, &y)
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn forward_cuda(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        out: &Tensor,
        is_nhwc: bool,
        n: usize,
        c_in: usize,
        h_in: usize,
        w_in: usize,
        h_out: usize,
        w_out: usize,
    ) -> Result<Tensor> {
        let cfg = self.config;
        let dtype = x.dtype();
        if dtype != DType::Bf16 && dtype != DType::Fp16 && dtype != DType::F32 {
            return Err(Error::Unsupported(format!(
                "CUDA Conv2d requires BF16, FP16, or F32 (got {dtype})"
            )));
        }
        let is_depthwise = cfg.groups > 1 && cfg.groups == c_in && cfg.groups == cfg.out_channels;
        if cfg.groups != 1 && !is_depthwise {
            return Err(Error::Unsupported(format!(
                "CUDA Conv2d supports groups=1 or depthwise groups==c_in==c_out (got groups={}, c_in={c_in}, c_out={})",
                cfg.groups, cfg.out_channels
            )));
        }
        let cuda = ctx.engine().cuda_inner()?;

        if dtype == DType::Fp16 {
            return self.forward_cuda_fp16(
                ctx, x, out, is_nhwc, is_depthwise, n, c_in, h_in, w_in, h_out, w_out,
            );
        }

        let x_va = cuda.resolve_va(x)?;
        let w_va = cuda.resolve_va(self.weight.as_tensor())?;
        let out_va = cuda.resolve_va(out)?;
        let bias_va = match &self.bias {
            Some(b) => Some(cuda.resolve_va(b.as_tensor())?),
            None => None,
        };

        if is_depthwise {
            if is_nhwc {
                return Err(Error::Unsupported(
                    "CUDA depthwise Conv2d currently requires NCHW layout".into(),
                ));
            }
            if self.weight.dtype != dtype || out.dtype() != dtype {
                return Err(Error::Config(format!(
                    "CUDA depthwise Conv2d dtype mismatch: x={dtype}, w={}, out={}",
                    self.weight.dtype,
                    out.dtype()
                )));
            }
            let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
                Error::Kernel(
                    "CUDA depthwise Conv2d requires strassen_conv_vae bundle".into(),
                )
            })?;
            conv_ops.depthwise_conv2d(
                dtype,
                x_va,
                w_va,
                bias_va,
                out_va,
                n,
                c_in,
                h_in,
                w_in,
                cfg.kernel.0,
                cfg.kernel.1,
                cfg.padding.0,
                cfg.padding.1,
                cfg.stride.0,
                cfg.stride.1,
                cfg.dilation.0,
                cfg.dilation.1,
                cuda.compute_stream(),
            )?;
            return Ok(out.clone());
        }

        if dtype == DType::F32 {
            if is_nhwc {
                ctx.scope(|s| {
                    let x_nchw =
                        contiguous(s, &x.permute(&[0, 3, 1, 2])?)?.with_layout(Layout::Nchw);
                    let y_nchw = self.forward(s, &x_nchw)?;
                    let y_nhwc = contiguous(s, &y_nchw.permute(&[0, 2, 3, 1])?)?;
                    copy_into(s, &y_nhwc, &mut out.clone())
                })?;
                return Ok(out.clone());
            }
            if self.weight.dtype != DType::F32 || out.dtype() != DType::F32 {
                return Err(Error::Config(format!(
                    "CUDA FP32 Conv2d dtype mismatch: x=F32, w={}, out={}",
                    self.weight.dtype,
                    out.dtype()
                )));
            }
            let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
                Error::Kernel(
                    "CUDA strict-FP32 Conv2d requires strassen_conv_vae bundle".into(),
                )
            })?;
            let (min_col, min_out) = crate::cuda_ffi::conv2d_f32_im2col_min_scratch_bytes(
                n,
                c_in,
                cfg.out_channels,
                cfg.kernel.0,
                cfg.kernel.1,
                w_out,
            )?;
            cuda.with_conv2d_scratch(min_col, min_out, ctx.is_capturing(), |im2col, conv_out| {
                conv_ops.conv2d_f32(
                    cuda.cublas(),
                    x_va,
                    w_va,
                    bias_va,
                    out_va,
                    n,
                    c_in,
                    h_in,
                    w_in,
                    cfg.out_channels,
                    cfg.kernel.0,
                    cfg.kernel.1,
                    cfg.padding.0,
                    cfg.padding.1,
                    cfg.stride.0,
                    cfg.stride.1,
                    cfg.dilation.0,
                    cfg.dilation.1,
                    im2col,
                    conv_out,
                    cuda.cublas_workspace(),
                    cuda.compute_stream(),
                )
            })?;
            return Ok(out.clone());
        }

        // Ensure this thread has the engine's CUDA primary context bound before cuDNN 9 / conv ops.
        ctx.engine().bind_current_thread_context()?;
        if is_nhwc {
            // Native cuDNN 9 NHWC Tensor Core path.
            // Note: 1x1 OIHW [C_out, C_in, 1, 1] and OHWI [C_out, 1, 1, C_in] are identical in
            // memory, so 1x1 weights require zero scratch allocation or transpose.
            // For kH x kW > 1x1 OIHW weights, scratch allocation inside `ctx.scope` can grow and
            // relocate the CUDA scratch slab, so ALL VAs (`x`, `w`, `out`) MUST be resolved
            // strictly AFTER `s.alloc`!
            let weight_is_ohwi =
                self.weight.as_tensor().layout() == Layout::Nhwc || cfg.kernel == (1, 1);
            let mut cudnn_ok = false;
            if cuda.ops().cudnn_conv2d_available() {
                let cudnn_res = if weight_is_ohwi {
                    let x_cur_va = cuda.resolve_va(x)?;
                    let w_cur_va = cuda.resolve_va(self.weight.as_tensor())?;
                    let out_cur_va = cuda.resolve_va(out)?;
                    let x_view = TensorView::new(x_cur_va, DType::Bf16, vec![n, h_in, w_in, c_in])?;
                    let w_view = TensorView::new(
                        w_cur_va,
                        DType::Bf16,
                        vec![cfg.out_channels, cfg.kernel.0, cfg.kernel.1, c_in],
                    )?;
                    let y_view = TensorView::new(
                        out_cur_va,
                        DType::Bf16,
                        vec![n, h_out, w_out, cfg.out_channels],
                    )?;
                    gpu_ops::conv2d_cudnn_nhwc_bf16(
                        cuda.ops(),
                        &x_view,
                        &w_view,
                        &y_view,
                        (cfg.stride.0 as i32, cfg.stride.1 as i32),
                        (cfg.padding.0 as i32, cfg.padding.1 as i32),
                        (cfg.dilation.0 as i32, cfg.dilation.1 as i32),
                        cuda.cublas_workspace(),
                        cuda.compute_stream(),
                    )
                } else if let Some(cached_ohwi) = cuda.get_or_transpose_conv2d_ohwi_bf16(
                    cuda.resolve_va(self.weight.as_tensor())?,
                    cfg.out_channels,
                    c_in,
                    cfg.kernel.0,
                    cfg.kernel.1,
                    ctx.is_capturing(),
                )? {
                    let x_cur_va = cuda.resolve_va(x)?;
                    let out_cur_va = cuda.resolve_va(out)?;
                    let x_view = TensorView::new(x_cur_va, DType::Bf16, vec![n, h_in, w_in, c_in])?;
                    let w_view = TensorView::new(
                        cached_ohwi.ptr(),
                        DType::Bf16,
                        vec![cfg.out_channels, cfg.kernel.0, cfg.kernel.1, c_in],
                    )?;
                    let y_view = TensorView::new(
                        out_cur_va,
                        DType::Bf16,
                        vec![n, h_out, w_out, cfg.out_channels],
                    )?;
                    gpu_ops::conv2d_cudnn_nhwc_bf16(
                        cuda.ops(),
                        &x_view,
                        &w_view,
                        &y_view,
                        (cfg.stride.0 as i32, cfg.stride.1 as i32),
                        (cfg.padding.0 as i32, cfg.padding.1 as i32),
                        (cfg.dilation.0 as i32, cfg.dilation.1 as i32),
                        cuda.cublas_workspace(),
                        cuda.compute_stream(),
                    )
                } else if let Some(conv_ops) = cuda.conv_vae_ops() {
                    ctx.scope(|s| {
                        let w_ohwi = s
                            .alloc(
                                [cfg.out_channels, cfg.kernel.0, cfg.kernel.1, c_in],
                                DType::Bf16,
                            )?
                            .with_layout(Layout::Nhwc);
                        // Resolve all scratch/weight VAs strictly AFTER `w_ohwi` allocation.
                        let x_cur_va = cuda.resolve_va(x)?;
                        let w_cur_va = cuda.resolve_va(self.weight.as_tensor())?;
                        let w_ohwi_va = cuda.resolve_va(&w_ohwi)?;
                        let out_cur_va = cuda.resolve_va(out)?;
                        conv_ops.nchw_to_nhwc_bf16(
                            w_cur_va,
                            w_ohwi_va,
                            cfg.out_channels,
                            c_in,
                            cfg.kernel.0 * cfg.kernel.1,
                            cuda.compute_stream(),
                        )?;
                        let x_view =
                            TensorView::new(x_cur_va, DType::Bf16, vec![n, h_in, w_in, c_in])?;
                        let w_view = TensorView::new(
                            w_ohwi_va,
                            DType::Bf16,
                            vec![cfg.out_channels, cfg.kernel.0, cfg.kernel.1, c_in],
                        )?;
                        let y_view = TensorView::new(
                            out_cur_va,
                            DType::Bf16,
                            vec![n, h_out, w_out, cfg.out_channels],
                        )?;
                        gpu_ops::conv2d_cudnn_nhwc_bf16(
                            cuda.ops(),
                            &x_view,
                            &w_view,
                            &y_view,
                            (cfg.stride.0 as i32, cfg.stride.1 as i32),
                            (cfg.padding.0 as i32, cfg.padding.1 as i32),
                            (cfg.dilation.0 as i32, cfg.dilation.1 as i32),
                            cuda.cublas_workspace(),
                            cuda.compute_stream(),
                        )
                    })
                } else {
                    Err(Error::Kernel(
                        "CUDA Conv2d NHWC with OIHW weights requires strassen_conv_vae nchw_to_nhwc_bf16"
                            .into(),
                    ))
                };
                match cudnn_res {
                    Ok(()) => cudnn_ok = true,
                    Err(_) if cuda.conv_vae_ops().is_some() => {}
                    Err(err) => return Err(err),
                }
            }
            if cudnn_ok {
                if let Some(ref b) = self.bias {
                    // Re-resolve `out` VA strictly AFTER `ctx.scope` in case scratch grew.
                    let out_cur_va = cuda.resolve_va(out)?;
                    let b_cur_va = cuda.resolve_va(b.as_tensor())?;
                    cuda.ops().add_bias_bf16(
                        out_cur_va,
                        b_cur_va,
                        (n * h_out * w_out) as i64,
                        cfg.out_channels as i32,
                        cuda.compute_stream(),
                    )?;
                }
                return Ok(out.clone());
            }

            // Safe fallback when cuDNN NHWC is unavailable or declines a shape: run NCHW path
            // (`conv2d_bf16` with im2col + cuBLASLt fallback) and transpose back to NHWC.
            let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
                Error::Kernel(
                    "CUDA Conv2d NHWC fallback requires strassen_conv_vae bundle".into(),
                )
            })?;
            ctx.scope(|s| {
                let x_nchw = s
                    .alloc([n, c_in, h_in, w_in], DType::Bf16)?
                    .with_layout(Layout::Nchw);
                conv_ops.nhwc_to_nchw_bf16(
                    cuda.resolve_va(x)?,
                    cuda.resolve_va(&x_nchw)?,
                    n,
                    c_in,
                    h_in * w_in,
                    cuda.compute_stream(),
                )?;
                let y_nchw = self.forward(s, &x_nchw)?;
                conv_ops.nchw_to_nhwc_bf16(
                    cuda.resolve_va(&y_nchw)?,
                    cuda.resolve_va(out)?,
                    n,
                    cfg.out_channels,
                    h_out * w_out,
                    cuda.compute_stream(),
                )
            })?;
            return Ok(out.clone());
        }

        // NCHW path: prefer `StrassenConvVaeOps::conv2d_bf16` (cuDNN9 + strip-tiled im2col fallback).
        if let Some(conv_ops) = cuda.conv_vae_ops()
            && cfg.stride.0 == cfg.stride.1
            && cfg.padding.0 == cfg.padding.1
            && cfg.dilation == (1, 1)
        {
            let (min_col, min_out) = crate::cuda_ffi::conv2d_im2col_min_scratch_bytes(
                n,
                c_in,
                cfg.out_channels,
                cfg.kernel.0,
                cfg.kernel.1,
                w_out,
            )?;
            cuda.with_conv2d_scratch(min_col, min_out, ctx.is_capturing(), |im2col, conv_out| {
                conv_ops.conv2d_bf16(
                    cuda.cublas(),
                    x_va,
                    w_va,
                    bias_va,
                    out_va,
                    n,
                    c_in,
                    h_in,
                    w_in,
                    cfg.out_channels,
                    cfg.kernel.0,
                    cfg.kernel.1,
                    cfg.padding.0,
                    cfg.stride.0,
                    im2col,
                    conv_out,
                    cuda.cublas_workspace(),
                    cuda.compute_stream(),
                )
            })?;
            return Ok(out.clone());
        }

        // General NCHW cuDNN9 path (supports asymmetric stride/padding/dilation); treat
        // cuDNN `801` (`Error::Unsupported`) as "fall back to `im2col + cuBLASLt`" (`cr-413`).
        let x_view = TensorView::new(x_va, DType::Bf16, vec![n, c_in, h_in, w_in])?;
        let w_view = TensorView::new(
            w_va,
            DType::Bf16,
            vec![cfg.out_channels, c_in, cfg.kernel.0, cfg.kernel.1],
        )?;
        let y_view =
            TensorView::new(out_va, DType::Bf16, vec![n, cfg.out_channels, h_out, w_out])?;
        match gpu_ops::conv2d_cudnn_bf16(
            cuda.ops(),
            &x_view,
            &w_view,
            &y_view,
            (cfg.stride.0 as i32, cfg.stride.1 as i32),
            (cfg.padding.0 as i32, cfg.padding.1 as i32),
            (cfg.dilation.0 as i32, cfg.dilation.1 as i32),
            cuda.cublas_workspace(),
            cuda.compute_stream(),
        ) {
            Ok(()) => {
                if let Some(b_va) = bias_va {
                    let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
                        Error::Kernel(
                            "CUDA Conv2d NCHW bias requires strassen_conv_vae add_nchw_bias_bf16"
                                .into(),
                        )
                    })?;
                    conv_ops.add_nchw_bias_bf16(
                        out_va,
                        b_va,
                        n,
                        cfg.out_channels,
                        h_out * w_out,
                        cuda.compute_stream(),
                    )?;
                }
                Ok(out.clone())
            }
            Err(Error::Unsupported(_)) if cuda.conv_vae_ops().is_some() => {
                let conv_ops = cuda.conv_vae_ops().unwrap();
                if cfg.dilation == (1, 1) {
                    let (min_col, min_out) = crate::cuda_ffi::conv2d_im2col_min_scratch_bytes(
                        n,
                        c_in,
                        cfg.out_channels,
                        cfg.kernel.0,
                        cfg.kernel.1,
                        w_out,
                    )?;
                    cuda.with_conv2d_scratch(
                        min_col,
                        min_out,
                        ctx.is_capturing(),
                        |im2col, conv_out| {
                            conv_ops.conv2d_bf16_im2col(
                                cuda.cublas(),
                                x_va,
                                w_va,
                                bias_va,
                                out_va,
                                n,
                                c_in,
                                h_in,
                                w_in,
                                cfg.out_channels,
                                cfg.kernel.0,
                                cfg.kernel.1,
                                cfg.padding.0,
                                cfg.padding.1,
                                cfg.stride.0,
                                cfg.stride.1,
                                im2col,
                                conv_out,
                                cuda.cublas_workspace(),
                                cuda.compute_stream(),
                            )
                        },
                    )?;
                    return Ok(out.clone());
                }
                // Dilated NCHW fallback: strip-tiled `im2col_f32 + cuBLASLt` supports arbitrary
                // stride/padding/dilation.
                let (min_col, min_out) = crate::cuda_ffi::conv2d_f32_im2col_min_scratch_bytes(
                    n,
                    c_in,
                    cfg.out_channels,
                    cfg.kernel.0,
                    cfg.kernel.1,
                    w_out,
                )?;
                ctx.scope(|s| {
                    let x_f32 = to_dtype(s, x, DType::F32)?;
                    let w_f32 = to_dtype(s, self.weight.as_tensor(), DType::F32)?;
                    let b_f32 = match &self.bias {
                        Some(b) => Some(to_dtype(s, b.as_tensor(), DType::F32)?),
                        None => None,
                    };
                    let y_f32 = s.alloc([n, cfg.out_channels, h_out, w_out], DType::F32)?;
                    let x_f32_va = cuda.resolve_va(&x_f32)?;
                    let w_f32_va = cuda.resolve_va(&w_f32)?;
                    let b_f32_va = match &b_f32 {
                        Some(b) => Some(cuda.resolve_va(b)?),
                        None => None,
                    };
                    let y_f32_va = cuda.resolve_va(&y_f32)?;
                    cuda.with_conv2d_scratch(
                        min_col,
                        min_out,
                        s.is_capturing(),
                        |im2col, conv_out| {
                            conv_ops.conv2d_f32(
                                cuda.cublas(),
                                x_f32_va,
                                w_f32_va,
                                b_f32_va,
                                y_f32_va,
                                n,
                                c_in,
                                h_in,
                                w_in,
                                cfg.out_channels,
                                cfg.kernel.0,
                                cfg.kernel.1,
                                cfg.padding.0,
                                cfg.padding.1,
                                cfg.stride.0,
                                cfg.stride.1,
                                cfg.dilation.0,
                                cfg.dilation.1,
                                im2col,
                                conv_out,
                                cuda.cublas_workspace(),
                                cuda.compute_stream(),
                            )
                        },
                    )?;
                    let y_bf16 = to_dtype(s, &y_f32, DType::Bf16)?;
                    copy_into(s, &y_bf16, &mut out.clone())
                })?;
                Ok(out.clone())
            }
            Err(err) => Err(err),
        }
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn forward_cuda_fp16(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        out: &Tensor,
        is_nhwc: bool,
        is_depthwise: bool,
        n: usize,
        c_in: usize,
        h_in: usize,
        w_in: usize,
        h_out: usize,
        w_out: usize,
    ) -> Result<Tensor> {
        let cfg = self.config;
        if out.dtype() != DType::Fp16 {
            return Err(Error::Config(format!(
                "CUDA FP16 Conv2d dtype mismatch: x=F16, out={}",
                out.dtype()
            )));
        }
        let cuda = ctx.engine().cuda_inner()?;
        ctx.engine().bind_current_thread_context()?;

        if is_depthwise {
            if is_nhwc {
                return Err(Error::Unsupported(
                    "CUDA depthwise Conv2d currently requires NCHW layout".into(),
                ));
            }
            let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
                Error::Kernel(
                    "CUDA depthwise Conv2d requires strassen_conv_vae bundle".into(),
                )
            })?;
            ctx.scope(|s| {
                let w_f16 = if self.weight.dtype == DType::Fp16 {
                    self.weight.as_tensor().clone()
                } else {
                    to_dtype(s, self.weight.as_tensor(), DType::Fp16)?
                };
                let b_f16 = match &self.bias {
                    Some(b) if b.dtype == DType::Fp16 => Some(b.as_tensor().clone()),
                    Some(b) => Some(to_dtype(s, b.as_tensor(), DType::Fp16)?),
                    None => None,
                };
                // Resolve all VAs strictly AFTER any scratch allocation from `to_dtype`.
                let x_va = cuda.resolve_va(x)?;
                let w_va = cuda.resolve_va(&w_f16)?;
                let bias_va = match &b_f16 {
                    Some(b) => Some(cuda.resolve_va(b)?),
                    None => None,
                };
                let out_va = cuda.resolve_va(out)?;
                conv_ops.depthwise_conv2d(
                    DType::Fp16,
                    x_va,
                    w_va,
                    bias_va,
                    out_va,
                    n,
                    c_in,
                    h_in,
                    w_in,
                    cfg.kernel.0,
                    cfg.kernel.1,
                    cfg.padding.0,
                    cfg.padding.1,
                    cfg.stride.0,
                    cfg.stride.1,
                    cfg.dilation.0,
                    cfg.dilation.1,
                    cuda.compute_stream(),
                )
            })?;
            return Ok(out.clone());
        }

        if is_nhwc {
            let weight_is_ohwi =
                self.weight.as_tensor().layout() == Layout::Nhwc || cfg.kernel == (1, 1);
            let mut cudnn_ok = false;
            if cuda.ops().cudnn_conv2d_available() {
                let cudnn_res = if weight_is_ohwi && self.weight.dtype == DType::Fp16 {
                    let x_cur_va = cuda.resolve_va(x)?;
                    let w_cur_va = cuda.resolve_va(self.weight.as_tensor())?;
                    let out_cur_va = cuda.resolve_va(out)?;
                    let x_view = TensorView::new(x_cur_va, DType::Fp16, vec![n, h_in, w_in, c_in])?;
                    let w_view = TensorView::new(
                        w_cur_va,
                        DType::Fp16,
                        vec![cfg.out_channels, cfg.kernel.0, cfg.kernel.1, c_in],
                    )?;
                    let y_view = TensorView::new(
                        out_cur_va,
                        DType::Fp16,
                        vec![n, h_out, w_out, cfg.out_channels],
                    )?;
                    gpu_ops::conv2d_cudnn_nhwc_f16(
                        cuda.ops(),
                        &x_view,
                        &w_view,
                        &y_view,
                        (cfg.stride.0 as i32, cfg.stride.1 as i32),
                        (cfg.padding.0 as i32, cfg.padding.1 as i32),
                        (cfg.dilation.0 as i32, cfg.dilation.1 as i32),
                        cuda.cublas_workspace(),
                        cuda.compute_stream(),
                    )
                } else if !weight_is_ohwi
                    && self.weight.dtype == DType::Fp16
                    && let Some(cached_ohwi) = cuda.get_or_transpose_conv2d_ohwi_bf16(
                        cuda.resolve_va(self.weight.as_tensor())?,
                        cfg.out_channels,
                        c_in,
                        cfg.kernel.0,
                        cfg.kernel.1,
                        ctx.is_capturing(),
                    )?
                {
                    let x_cur_va = cuda.resolve_va(x)?;
                    let out_cur_va = cuda.resolve_va(out)?;
                    let x_view = TensorView::new(x_cur_va, DType::Fp16, vec![n, h_in, w_in, c_in])?;
                    let w_view = TensorView::new(
                        cached_ohwi.ptr(),
                        DType::Fp16,
                        vec![cfg.out_channels, cfg.kernel.0, cfg.kernel.1, c_in],
                    )?;
                    let y_view = TensorView::new(
                        out_cur_va,
                        DType::Fp16,
                        vec![n, h_out, w_out, cfg.out_channels],
                    )?;
                    gpu_ops::conv2d_cudnn_nhwc_f16(
                        cuda.ops(),
                        &x_view,
                        &w_view,
                        &y_view,
                        (cfg.stride.0 as i32, cfg.stride.1 as i32),
                        (cfg.padding.0 as i32, cfg.padding.1 as i32),
                        (cfg.dilation.0 as i32, cfg.dilation.1 as i32),
                        cuda.cublas_workspace(),
                        cuda.compute_stream(),
                    )
                } else if weight_is_ohwi || cuda.conv_vae_ops().is_some() {
                    ctx.scope(|s| {
                        let w_f16 = if self.weight.dtype == DType::Fp16 {
                            self.weight.as_tensor().clone()
                        } else {
                            to_dtype(s, self.weight.as_tensor(), DType::Fp16)?
                        };
                        let w_ohwi = if weight_is_ohwi {
                            w_f16
                        } else {
                            let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
                                Error::Kernel(
                                    "CUDA Conv2d FP16 NHWC requires strassen_conv_vae nchw_to_nhwc_bf16"
                                        .into(),
                                )
                            })?;
                            let buf = s
                                .alloc(
                                    [cfg.out_channels, cfg.kernel.0, cfg.kernel.1, c_in],
                                    DType::Fp16,
                                )?
                                .with_layout(Layout::Nhwc);
                            // Pure 2-byte layout transpose (identical bit movement for BF16/FP16).
                            conv_ops.nchw_to_nhwc_bf16(
                                cuda.resolve_va(&w_f16)?,
                                cuda.resolve_va(&buf)?,
                                cfg.out_channels,
                                c_in,
                                cfg.kernel.0 * cfg.kernel.1,
                                cuda.compute_stream(),
                            )?;
                            buf
                        };
                        let x_cur_va = cuda.resolve_va(x)?;
                        let w_ohwi_va = cuda.resolve_va(&w_ohwi)?;
                        let out_cur_va = cuda.resolve_va(out)?;
                        let x_view =
                            TensorView::new(x_cur_va, DType::Fp16, vec![n, h_in, w_in, c_in])?;
                        let w_view = TensorView::new(
                            w_ohwi_va,
                            DType::Fp16,
                            vec![cfg.out_channels, cfg.kernel.0, cfg.kernel.1, c_in],
                        )?;
                        let y_view = TensorView::new(
                            out_cur_va,
                            DType::Fp16,
                            vec![n, h_out, w_out, cfg.out_channels],
                        )?;
                        gpu_ops::conv2d_cudnn_nhwc_f16(
                            cuda.ops(),
                            &x_view,
                            &w_view,
                            &y_view,
                            (cfg.stride.0 as i32, cfg.stride.1 as i32),
                            (cfg.padding.0 as i32, cfg.padding.1 as i32),
                            (cfg.dilation.0 as i32, cfg.dilation.1 as i32),
                            cuda.cublas_workspace(),
                            cuda.compute_stream(),
                        )
                    })
                } else {
                    Err(Error::Unsupported(
                        "CUDA Conv2d FP16 NHWC with OIHW weights requires strassen_conv_vae".into(),
                    ))
                };
                match cudnn_res {
                    Ok(()) => cudnn_ok = true,
                    Err(_) if cuda.conv_vae_ops().is_some() => {}
                    Err(err) => return Err(err),
                }
            }
            if cudnn_ok {
                if let Some(ref b) = self.bias {
                    ctx.scope(|s| {
                        let b_f16 = if b.dtype == DType::Fp16 {
                            b.as_tensor().clone()
                        } else {
                            to_dtype(s, b.as_tensor(), DType::Fp16)?
                        };
                        let out_cur_va = cuda.resolve_va(out)?;
                        let b_cur_va = cuda.resolve_va(&b_f16)?;
                        cuda.ops().add_bias_f16(
                            out_cur_va,
                            b_cur_va,
                            (n * h_out * w_out) as i64,
                            cfg.out_channels as i32,
                            cuda.compute_stream(),
                        )
                    })?;
                }
                return Ok(out.clone());
            }

            // Fallback when cuDNN FP16 NHWC is unavailable or declines shape: run NCHW FP16 path.
            let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
                Error::Kernel(
                    "CUDA Conv2d FP16 NHWC fallback requires strassen_conv_vae bundle".into(),
                )
            })?;
            ctx.scope(|s| {
                let x_nchw = s
                    .alloc([n, c_in, h_in, w_in], DType::Fp16)?
                    .with_layout(Layout::Nchw);
                conv_ops.nhwc_to_nchw_bf16(
                    cuda.resolve_va(x)?,
                    cuda.resolve_va(&x_nchw)?,
                    n,
                    c_in,
                    h_in * w_in,
                    cuda.compute_stream(),
                )?;
                let y_nchw = self.forward(s, &x_nchw)?;
                conv_ops.nchw_to_nhwc_bf16(
                    cuda.resolve_va(&y_nchw)?,
                    cuda.resolve_va(out)?,
                    n,
                    cfg.out_channels,
                    h_out * w_out,
                    cuda.compute_stream(),
                )
            })?;
            return Ok(out.clone());
        }

        // NCHW FP16 path.
        ctx.scope(|s| {
            let w_f16 = if self.weight.dtype == DType::Fp16 {
                self.weight.as_tensor().clone()
            } else {
                to_dtype(s, self.weight.as_tensor(), DType::Fp16)?
            };
            let b_f16 = match &self.bias {
                Some(b) if b.dtype == DType::Fp16 => Some(b.as_tensor().clone()),
                Some(b) => Some(to_dtype(s, b.as_tensor(), DType::Fp16)?),
                None => None,
            };
            // Resolve all VAs strictly AFTER any `to_dtype` scratch allocation.
            let x_va = cuda.resolve_va(x)?;
            let w_va = cuda.resolve_va(&w_f16)?;
            let bias_va = match &b_f16 {
                Some(b) => Some(cuda.resolve_va(b)?),
                None => None,
            };
            let out_va = cuda.resolve_va(out)?;

            if let Some(conv_ops) = cuda.conv_vae_ops()
                && cfg.stride.0 == cfg.stride.1
                && cfg.padding.0 == cfg.padding.1
                && cfg.dilation == (1, 1)
            {
                let (min_col, min_out) = crate::cuda_ffi::conv2d_im2col_min_scratch_bytes(
                    n,
                    c_in,
                    cfg.out_channels,
                    cfg.kernel.0,
                    cfg.kernel.1,
                    w_out,
                )?;
                return cuda.with_conv2d_scratch(
                    min_col,
                    min_out,
                    s.is_capturing(),
                    |im2col, conv_out| {
                        conv_ops.conv2d_f16(
                            cuda.cublas(),
                            x_va,
                            w_va,
                            bias_va,
                            out_va,
                            n,
                            c_in,
                            h_in,
                            w_in,
                            cfg.out_channels,
                            cfg.kernel.0,
                            cfg.kernel.1,
                            cfg.padding.0,
                            cfg.stride.0,
                            im2col,
                            conv_out,
                            cuda.cublas_workspace(),
                            cuda.compute_stream(),
                        )
                    },
                );
            }

            let x_view = TensorView::new(x_va, DType::Fp16, vec![n, c_in, h_in, w_in])?;
            let w_view = TensorView::new(
                w_va,
                DType::Fp16,
                vec![cfg.out_channels, c_in, cfg.kernel.0, cfg.kernel.1],
            )?;
            let y_view =
                TensorView::new(out_va, DType::Fp16, vec![n, cfg.out_channels, h_out, w_out])?;
            match gpu_ops::conv2d_cudnn_f16(
                cuda.ops(),
                &x_view,
                &w_view,
                &y_view,
                (cfg.stride.0 as i32, cfg.stride.1 as i32),
                (cfg.padding.0 as i32, cfg.padding.1 as i32),
                (cfg.dilation.0 as i32, cfg.dilation.1 as i32),
                cuda.cublas_workspace(),
                cuda.compute_stream(),
            ) {
                Ok(()) => {
                    if let Some(b_va) = bias_va {
                        let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
                            Error::Kernel(
                                "CUDA Conv2d FP16 NCHW bias requires strassen_conv_vae add_nchw_bias_f16"
                                    .into(),
                            )
                        })?;
                        conv_ops.add_nchw_bias_f16(
                            out_va,
                            b_va,
                            n,
                            cfg.out_channels,
                            h_out * w_out,
                            cuda.compute_stream(),
                        )?;
                    }
                    Ok(())
                }
                Err(Error::Unsupported(_)) if cuda.conv_vae_ops().is_some() => {
                    let conv_ops = cuda.conv_vae_ops().unwrap();
                    if cfg.dilation == (1, 1) {
                        let (min_col, min_out) = crate::cuda_ffi::conv2d_im2col_min_scratch_bytes(
                            n,
                            c_in,
                            cfg.out_channels,
                            cfg.kernel.0,
                            cfg.kernel.1,
                            w_out,
                        )?;
                        return cuda.with_conv2d_scratch(
                            min_col,
                            min_out,
                            s.is_capturing(),
                            |im2col, conv_out| {
                                conv_ops.conv2d_f16_im2col(
                                    cuda.cublas(),
                                    x_va,
                                    w_va,
                                    bias_va,
                                    out_va,
                                    n,
                                    c_in,
                                    h_in,
                                    w_in,
                                    cfg.out_channels,
                                    cfg.kernel.0,
                                    cfg.kernel.1,
                                    cfg.padding.0,
                                    cfg.padding.1,
                                    cfg.stride.0,
                                    cfg.stride.1,
                                    im2col,
                                    conv_out,
                                    cuda.cublas_workspace(),
                                    cuda.compute_stream(),
                                )
                            },
                        );
                    }
                    let (min_col, min_out) = crate::cuda_ffi::conv2d_f32_im2col_min_scratch_bytes(
                        n,
                        c_in,
                        cfg.out_channels,
                        cfg.kernel.0,
                        cfg.kernel.1,
                        w_out,
                    )?;
                    s.scope(|s2| {
                        let x_f32 = to_dtype(s2, x, DType::F32)?;
                        let w_f32 = to_dtype(s2, &w_f16, DType::F32)?;
                        let b_f32 = match &b_f16 {
                            Some(b) => Some(to_dtype(s2, b, DType::F32)?),
                            None => None,
                        };
                        let y_f32 = s2.alloc([n, cfg.out_channels, h_out, w_out], DType::F32)?;
                        let x_f32_va = cuda.resolve_va(&x_f32)?;
                        let w_f32_va = cuda.resolve_va(&w_f32)?;
                        let b_f32_va = match &b_f32 {
                            Some(b) => Some(cuda.resolve_va(b)?),
                            None => None,
                        };
                        let y_f32_va = cuda.resolve_va(&y_f32)?;
                        cuda.with_conv2d_scratch(
                            min_col,
                            min_out,
                            s2.is_capturing(),
                            |im2col, conv_out| {
                                conv_ops.conv2d_f32(
                                    cuda.cublas(),
                                    x_f32_va,
                                    w_f32_va,
                                    b_f32_va,
                                    y_f32_va,
                                    n,
                                    c_in,
                                    h_in,
                                    w_in,
                                    cfg.out_channels,
                                    cfg.kernel.0,
                                    cfg.kernel.1,
                                    cfg.padding.0,
                                    cfg.padding.1,
                                    cfg.stride.0,
                                    cfg.stride.1,
                                    cfg.dilation.0,
                                    cfg.dilation.1,
                                    im2col,
                                    conv_out,
                                    cuda.cublas_workspace(),
                                    cuda.compute_stream(),
                                )
                            },
                        )?;
                        let y_f16 = to_dtype(s2, &y_f32, DType::Fp16)?;
                        copy_into(s2, &y_f16, &mut out.clone())
                    })
                }
                Err(err) => Err(err),
            }
        })?;
        Ok(out.clone())
    }
}

fn tile_blend_weight(
    pos: usize,
    tile_len: usize,
    has_prev: bool,
    has_next: bool,
    overlap: usize,
    pad: usize,
) -> f64 {
    // Discard pixels within `pad` of an interior tile border where per-tile zero padding
    // differs from the true neighboring pixels in the adjacent tile.
    if has_prev && pos < pad {
        return 0.0;
    }
    if has_next && pos + pad >= tile_len {
        return 0.0;
    }
    if overlap <= 2 * pad {
        return 1.0;
    }
    let ramp = (overlap - 2 * pad) as f64;
    let mut w = 1.0f64;
    if has_prev && pos < overlap - pad {
        w = w.min(((pos - pad) as f64 + 0.5) / ramp);
    }
    if has_next && pos + (overlap - pad) >= tile_len {
        let from_end = tile_len - 1 - pos;
        w = w.min(((from_end - pad) as f64 + 0.5) / ramp);
    }
    w.max(1e-4)
}

/// Persistent temporal halo cache for causal 3D video VAE chunked streaming
/// ([`Conv3d::forward_causal_chunk`]).
#[derive(Debug, Clone, Default)]
pub struct CausalConvCache {
    halo: Option<Tensor>,
}

impl CausalConvCache {
    pub fn new() -> Self {
        Self { halo: None }
    }

    pub fn is_empty(&self) -> bool {
        self.halo.is_none()
    }

    pub fn reset(&mut self) {
        self.halo = None;
    }

    pub fn halo(&self) -> Option<&Tensor> {
        self.halo.as_ref()
    }

    pub fn set_halo(&mut self, halo: Tensor) {
        self.halo = Some(halo);
    }
}

/// 3D Video Convolution (`[N, C_in, T, H, W]` NCDHW or quantized `conv8_3d` NDHWC), supporting
/// both symmetric and causal temporal padding plus chunked streaming via [`CausalConvCache`].
#[derive(Debug, Clone)]
pub struct Conv3d {
    pub weight: WeightTensor,
    pub bias: Option<WeightTensor>,
    pub config: Conv3dConfig,
    pub lora_target: String,
}

impl Conv3d {
    /// Compute output `(t_out, h_out, w_out)` for input `(t_in, h_in, w_in)`.
    pub fn output_thw(&self, t_in: usize, h_in: usize, w_in: usize) -> Result<(usize, usize, usize)> {
        self.output_thw_for_padding(t_in, h_in, w_in, self.config.padding)
    }

    fn output_thw_for_padding(
        &self,
        t_in: usize,
        h_in: usize,
        w_in: usize,
        padding: CausalPad3d,
    ) -> Result<(usize, usize, usize)> {
        let cfg = self.config;
        #[allow(unused_variables)]
        let (pt_l, pt_r, ph, pw) = match padding {
            CausalPad3d::Symmetric {
                pad_t,
                pad_h,
                pad_w,
            } => (pad_t, pad_t, pad_h, pad_w),
            CausalPad3d::Causal {
                pad_t_left,
                pad_h,
                pad_w,
            } => (pad_t_left, 0, pad_h, pad_w),
        };
        let t_num = t_in + pt_l + pt_r;
        let h_num = h_in + 2 * ph;
        let w_num = w_in + 2 * pw;
        if cfg.stride.0 == 0
            || cfg.stride.1 == 0
            || cfg.stride.2 == 0
            || t_num < cfg.kernel.0
            || h_num < cfg.kernel.1
            || w_num < cfg.kernel.2
        {
            return Err(Error::Config(format!(
                "Conv3d {:?}: invalid geometry in=({t_in},{h_in},{w_in}), kernel={:?}, stride={:?}, pad={:?}",
                self.weight.key, cfg.kernel, cfg.stride, padding
            )));
        }
        Ok((
            (t_num - cfg.kernel.0) / cfg.stride.0 + 1,
            (h_num - cfg.kernel.1) / cfg.stride.1 + 1,
            (w_num - cfg.kernel.2) / cfg.stride.2 + 1,
        ))
    }

    /// Execute full 3D convolution on `[N, C_in, T, H, W]` (or quantized `conv8_3d` on CUDA).
    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        self.forward_with_padding(ctx, x, self.config.padding)
    }

    /// Execute one causal temporal chunk `[N, C_in, T_chunk, H, W]`, prepending the temporal halo
    /// from `cache` (zero-padded on the first chunk) and persisting the trailing `pad_t_left`
    /// frames into `cache` so chunked decoding matches full-sequence causal decoding bit-for-bit.
    pub fn forward_causal_chunk(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        cache: &mut CausalConvCache,
    ) -> Result<Tensor> {
        x.validate_live()?;
        if x.ndim() != 5 {
            return Err(Error::Config(format!(
                "Conv3d::forward_causal_chunk expects 5D [N, C, T, H, W], got {:?}",
                x.shape()
            )));
        }
        let (pad_t_left, pad_h, pad_w) = match self.config.padding {
            CausalPad3d::Causal {
                pad_t_left,
                pad_h,
                pad_w,
            } => (pad_t_left, pad_h, pad_w),
            CausalPad3d::Symmetric { .. } => {
                return Err(Error::Config(format!(
                    "Conv3d {:?}::forward_causal_chunk requires CausalPad3d::Causal config",
                    self.weight.key
                )));
            }
        };
        if pad_t_left == 0 {
            return self.forward(ctx, x);
        }

        let (n, c, _t_chunk, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
        let x_c = contiguous(ctx, x)?;

        // Build full padded input [N, C, pad_t_left + T_chunk, H, W] from cache (or zeros on chunk 0).
        let x_padded = match cache.halo() {
            Some(prev_halo) => cat(ctx, &[prev_halo, &x_c], 2)?,
            None => {
                let zeros = ctx.alloc([n, c, pad_t_left, h, w], x_c.dtype())?;
                if ctx.engine().is_cpu() {
                    let z = vec![0.0f32; zeros.numel()];
                    ctx.engine().write_tensor_f32_cpu(&zeros, &z)?;
                }
                #[cfg(feature = "cuda")]
                if ctx.engine().is_cuda() {
                    let cuda = ctx.engine().cuda_inner()?;
                    let z_va = cuda.resolve_va(&zeros)?;
                    cuda.memset_d8_async(z_va, 0, zeros.byte_len())?;
                }
                cat(ctx, &[&zeros, &x_c], 2)?
            }
        };

        // Update persistent halo with the trailing `pad_t_left` frames of `x_padded`, reusing
        // the existing persistent buffer when shape/dtype already match (avoids per-chunk
        // persistent allocation leaks and remains CUDA-graph-capture-safe!).
        let total_t = x_padded.dim(2)?;
        let halo_shape = [n, c, pad_t_left, h, w];
        let next_halo = match cache.halo() {
            Some(existing)
                if existing.shape() == halo_shape
                    && existing.dtype() == x_c.dtype()
                    && existing.is_contiguous() =>
            {
                existing.clone()
            }
            _ => {
                let allocated = ctx.alloc_persistent(halo_shape, x_c.dtype())?;
                cache.set_halo(allocated.clone());
                allocated
            }
        };
        if ctx.engine().is_cpu() {
            let tail_view = x_padded.narrow(2, total_t - pad_t_left, pad_t_left)?;
            let tail_vals = ctx.engine().read_tensor_f32_cpu(&tail_view)?;
            ctx.engine().write_tensor_f32_cpu(&next_halo, &tail_vals)?;
        }
        #[cfg(feature = "cuda")]
        if ctx.engine().is_cuda() {
            // `x_padded` is contiguous [N, C, total_t, H, W]; copy the trailing `pad_t_left`
            // frames across all `N * C` planes in a single lock-free 2D D2D copy on `compute_stream`.
            let cuda = ctx.engine().cuda_inner()?;
            let eb = x_c.dtype().byte_size();
            let width_bytes = pad_t_left * h * w * eb;
            let src_pitch = total_t * h * w * eb;
            let src_x_bytes = (total_t - pad_t_left) * h * w * eb;
            let height = n * c;
            if width_bytes > 0 && height > 0 {
                cuda.memcpy_2d_dtod_async(
                    cuda.resolve_va(&next_halo)?,
                    width_bytes,
                    0,
                    cuda.resolve_va(&x_padded)?,
                    src_pitch,
                    src_x_bytes,
                    width_bytes,
                    height,
                )?;
            }
        }

        // Run convolution with zero temporal padding (halo already prepended!).
        self.forward_with_padding(
            ctx,
            &x_padded,
            CausalPad3d::Causal {
                pad_t_left: 0,
                pad_h,
                pad_w,
            },
        )
    }

    fn forward_with_padding(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        padding: CausalPad3d,
    ) -> Result<Tensor> {
        x.validate_live()?;
        if x.ndim() != 5 {
            return Err(Error::Config(format!(
                "Conv3d {:?} expects 5D [N, C, T, H, W], got {:?}",
                self.weight.key,
                x.shape()
            )));
        }
        let cfg = self.config;
        let is_ndhwc = x.layout() == Layout::Nhwc;
        let (n, c_in, t_in, h_in, w_in) = if is_ndhwc {
            (x.dim(0)?, x.dim(4)?, x.dim(1)?, x.dim(2)?, x.dim(3)?)
        } else {
            (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?)
        };
        if c_in != cfg.in_channels {
            return Err(Error::Config(format!(
                "Conv3d {:?} input channels {c_in} != configured {}",
                self.weight.key, cfg.in_channels
            )));
        }
        #[allow(unused_variables)]
        let (pt_l, pt_r, ph, pw) = match padding {
            CausalPad3d::Symmetric {
                pad_t,
                pad_h,
                pad_w,
            } => (pad_t, pad_t, pad_h, pad_w),
            CausalPad3d::Causal {
                pad_t_left,
                pad_h,
                pad_w,
            } => (pad_t_left, 0, pad_h, pad_w),
        };
        let (t_out, h_out, w_out) = self.output_thw_for_padding(t_in, h_in, w_in, padding)?;
        let c_out = cfg.out_channels;
        let _verify = ctx.enter_verified_op_bytes("conv3d", (n * c_out * t_out * h_out * w_out * x.dtype().byte_size()) as u64, false);

        #[cfg(feature = "cuda")]
        if ctx.engine().is_cuda() {
            let cuda = ctx.engine().cuda_inner()?;
            let arch = ctx.engine().arch();
            let effective_lane = ctx
                .quant_policy()
                .resolve_lane(&self.weight.key, self.weight.lane, arch);
            let voxels = n * t_in * h_in * w_in;
            if effective_lane == QuantLane::Int8ConvRot
                && self.weight.lane == QuantLane::Int8ConvRot
                && crate::ops::select_conv8_config(arch, cuda.ops().has_conv8()).is_some()
                && cuda.ops().has_int8_convrot()
                && cfg.stride == (1, 1, 1)
                && conv8_temporal_padding_supported(pt_l, pt_r)
                && matches!(x.dtype(), DType::Bf16 | DType::Fp16)
                && voxels > 0
                && c_in > 0
                && c_in.is_multiple_of(256)
                && c_in <= 32_768
                && c_out > 0
                && c_out.is_multiple_of(8)
                && cfg.kernel.0 <= 8
                && cfg.kernel.1 <= 8
                && cfg.kernel.2 <= 8
            {
                let out_shape = if is_ndhwc {
                    [n, t_out, h_out, w_out, c_out]
                } else {
                    [n, c_out, t_out, h_out, w_out]
                };
                let out = ctx.alloc(out_shape, x.dtype())?.with_layout(x.layout());
                if out.numel() == 0 {
                    return Ok(out);
                }
                let trs = cfg.kernel.0 * cfg.kernel.1 * cfg.kernel.2;
                let (w_dtype, _w_shape, w_len) =
                    cuda.resolve_weight_part_meta(&self.weight, "weight")?;
                let (s_dtype, s_shape, s_len) =
                    cuda.resolve_weight_part_meta(&self.weight, "scale")?;
                let ws_tap = validate_conv8_weight_parts(
                    &self.weight.key,
                    c_out,
                    trs,
                    c_in,
                    &w_dtype,
                    w_len,
                    &s_dtype,
                    &s_shape,
                    s_len,
                )?;
                return ctx.scope(|s| {
                    // Allocate all scratch buffers, optional NCDHW->NDHWC bridge, and optional F32
                    // bias cast strictly BEFORE resolving any CUDA VAs so geometric scratch slab
                    // growth cannot invalidate pointers.
                    let x_ndhwc = if is_ndhwc {
                        contiguous(s, x)?
                    } else {
                        to_layout(s, x, Layout::Nhwc)?
                    };
                    let x_q = s.alloc([n, t_in, h_in, w_in, c_in], DType::I8)?;
                    let x_scales = s.alloc([voxels], DType::F32)?;
                    let out_ndhwc = if is_ndhwc {
                        out.clone()
                    } else {
                        s.alloc([n, t_out, h_out, w_out, c_out], x.dtype())?
                            .with_layout(Layout::Nhwc)
                    };
                    let bias_f32: Option<Tensor> = match &self.bias {
                        Some(b) if b.dtype == DType::F32 => Some(b.as_tensor().clone()),
                        Some(b) => Some(to_dtype(s, b.as_tensor(), DType::F32)?),
                        None => None,
                    };
                    let x_c_va = cuda.resolve_va(&x_ndhwc)?;
                    let x_q_va = cuda.resolve_va(&x_q)?;
                    let x_scales_va = cuda.resolve_va(&x_scales)?;
                    let w_va = cuda.resolve_va(self.weight.as_tensor())?;
                    let ws_va = cuda.resolve_weight_part_va(&self.weight, "scale")?;
                    let out_ndhwc_va = cuda.resolve_va(&out_ndhwc)?;
                    let bias_view = match &bias_f32 {
                        Some(b) => Some(TensorView::new(
                            cuda.resolve_va(b)?,
                            DType::F32,
                            vec![c_out],
                        )?),
                        None => None,
                    };
                    // Rotate and quantize each voxel's `c_in` channels with regular H256
                    // (`cozy_int8_rotate_quantize`, exact match for `conv8.cuh` `rotate_quant`,
                    // works for any `c_in % 256 == 0 <= 32768` with no NULL norm pointers).
                    gpu_ops::quantize_int8_convrot(
                        cuda.ops(),
                        arch,
                        &TensorView::new(x_c_va, x_ndhwc.dtype(), vec![voxels, c_in])?,
                        &TensorView::new(x_q_va, DType::I8, vec![voxels, c_in])?,
                        &TensorView::new(x_scales_va, DType::F32, vec![voxels])?,
                        None,
                        cuda.compute_stream(),
                    )?;
                    let ws_dims = if ws_tap {
                        vec![c_out, trs]
                    } else {
                        vec![c_out]
                    };
                    gpu_ops::conv8_3d(
                        cuda.ops(),
                        arch,
                        &TensorView::new(x_q_va, DType::I8, vec![n, t_in, h_in, w_in, c_in])?,
                        &TensorView::new(x_scales_va, DType::F32, vec![voxels])?,
                        &TensorView::new(w_va, DType::I8, vec![c_out, trs, c_in])?,
                        &TensorView::new(ws_va, DType::F32, ws_dims)?,
                        bias_view.as_ref(),
                        None,
                        &TensorView::new(
                            out_ndhwc_va,
                            out_ndhwc.dtype(),
                            vec![n, t_out, h_out, w_out, c_out],
                        )?,
                        (
                            cfg.kernel.0 as i32,
                            cfg.kernel.1 as i32,
                            cfg.kernel.2 as i32,
                        ),
                        (pt_l as i32, ph as i32, pw as i32),
                        ws_tap,
                        cuda.compute_stream(),
                    )?;
                    if !is_ndhwc {
                        if matches!(out.dtype(), DType::Bf16 | DType::Fp16)
                            && let Some(conv_ops) = cuda.conv_vae_ops()
                        {
                            conv_ops.nhwc_to_nchw_bf16(
                                cuda.resolve_va(&out_ndhwc)?,
                                cuda.resolve_va(&out)?,
                                n,
                                c_out,
                                t_out * h_out * w_out,
                                cuda.compute_stream(),
                            )?;
                        } else {
                            let y_ncdhw = to_layout(s, &out_ndhwc, Layout::Nchw)?;
                            copy_into(s, &y_ncdhw, &mut out.clone())?;
                        }
                    }
                    Ok(out)
                });
            }
            if is_ndhwc {
                // Native NDHWC dense 3D convolution on CUDA.
                let x_c = contiguous(ctx, x)?;
                let out = ctx
                    .alloc([n, t_out, h_out, w_out, c_out], x_c.dtype())?
                    .with_layout(Layout::Nhwc);
                if out.numel() == 0 {
                    return Ok(out);
                }
                let (kt, kh, kw) = cfg.kernel;

                ctx.engine().bind_current_thread_context()?;
                // Primary path: native cuDNN 9 Graph 5D NDHWC Conv3d (BF16, FP16, or FP32) with native
                // asymmetric pre/post causal temporal padding `(pt_l, pt_r)` and `varena`-backed
                // workspace — zero temporal padding copies, zero activation permutes.
                let is_f32 = x_c.dtype() == DType::F32;
                let is_f16 = x_c.dtype() == DType::Fp16;
                let dtype_ok = if is_f32 {
                    self.weight.dtype == DType::F32
                        && self
                            .bias
                            .as_ref()
                            .is_none_or(|b| b.dtype == DType::F32 && cuda.ops().has_add_bias_f32())
                } else if is_f16 {
                    cuda.ops().cudnn_conv3d_f16_available()
                } else {
                    x_c.dtype() == DType::Bf16
                        && self.weight.dtype == DType::Bf16
                        && self.bias.as_ref().is_none_or(|b| b.dtype == DType::Bf16)
                };
                if dtype_ok
                    && self.weight.as_tensor().ndim() == 5
                    && self.weight.as_tensor().is_contiguous()
                    && (is_f16 || cuda.ops().cudnn_conv3d_available())
                    && let (
                        Ok(n_i),
                        Ok(cin_i),
                        Ok(tin_i),
                        Ok(hin_i),
                        Ok(win_i),
                        Ok(cout_i),
                        Ok(kt_i),
                        Ok(kh_i),
                        Ok(kw_i),
                        Ok(st_i),
                        Ok(sh_i),
                        Ok(sw_i),
                        Ok(ptl_i),
                        Ok(ptr_i),
                        Ok(ph_i),
                        Ok(pw_i),
                    ) = (
                        i32::try_from(n),
                        i32::try_from(c_in),
                        i32::try_from(t_in),
                        i32::try_from(h_in),
                        i32::try_from(w_in),
                        i32::try_from(c_out),
                        i32::try_from(kt),
                        i32::try_from(kh),
                        i32::try_from(kw),
                        i32::try_from(cfg.stride.0),
                        i32::try_from(cfg.stride.1),
                        i32::try_from(cfg.stride.2),
                        i32::try_from(pt_l),
                        i32::try_from(pt_r),
                        i32::try_from(ph),
                        i32::try_from(pw),
                    )
                {
                    let cudnn5d_res = ctx.scope(|s| {
                        let w_src = if is_f16 && self.weight.dtype != DType::Fp16 {
                            to_dtype(s, self.weight.as_tensor(), DType::Fp16)?
                        } else {
                            self.weight.as_tensor().clone()
                        };
                        let w_ndhwc = if kt == 1 && kh == 1 && kw == 1 {
                            w_src
                        } else if !is_f32
                            && let Some(conv_ops) = cuda.conv_vae_ops()
                        {
                            let buf = s
                                .alloc([c_out, kt, kh, kw, c_in], x_c.dtype())?
                                .with_layout(Layout::Nhwc);
                            // Pure 2-byte layout transpose (identical bit movement for BF16/FP16).
                            conv_ops.nchw_to_nhwc_bf16(
                                cuda.resolve_va(&w_src)?,
                                cuda.resolve_va(&buf)?,
                                c_out,
                                c_in,
                                kt * kh * kw,
                                cuda.compute_stream(),
                            )?;
                            buf
                        } else {
                            contiguous(s, &w_src.permute(&[0, 2, 3, 4, 1])?)?
                        };
                        // Resolve all scratch VAs strictly AFTER all `s.alloc` / `to_dtype` calls!
                        if is_f16 {
                            cuda.ops().cudnn_conv3d_ndhwc_f16(
                                cuda.resolve_va(&x_c)?,
                                cuda.resolve_va(&w_ndhwc)?,
                                cuda.resolve_va(&out)?,
                                n_i,
                                cin_i,
                                tin_i,
                                hin_i,
                                win_i,
                                cout_i,
                                kt_i,
                                kh_i,
                                kw_i,
                                st_i,
                                sh_i,
                                sw_i,
                                ptl_i,
                                ptr_i,
                                ph_i,
                                pw_i,
                                1,
                                1,
                                1,
                                cuda.cublas_workspace(),
                                cuda.compute_stream(),
                            )
                        } else {
                            cuda.ops().cudnn_conv3d_ndhwc(
                                is_f32,
                                cuda.resolve_va(&x_c)?,
                                cuda.resolve_va(&w_ndhwc)?,
                                cuda.resolve_va(&out)?,
                                n_i,
                                cin_i,
                                tin_i,
                                hin_i,
                                win_i,
                                cout_i,
                                kt_i,
                                kh_i,
                                kw_i,
                                st_i,
                                sh_i,
                                sw_i,
                                ptl_i,
                                ptr_i,
                                ph_i,
                                pw_i,
                                1,
                                1,
                                1,
                                cuda.cublas_workspace(),
                                cuda.compute_stream(),
                            )
                        }
                    });
                    match cudnn5d_res {
                        Ok(()) => {
                            if let Some(ref b) = self.bias {
                                let rows = (n * t_out * h_out * w_out) as i64;
                                if is_f32 {
                                    cuda.ops().add_bias_f32(
                                        cuda.resolve_va(&out)?,
                                        cuda.resolve_va(b.as_tensor())?,
                                        rows,
                                        cout_i,
                                        cuda.compute_stream(),
                                    )?;
                                } else if is_f16 {
                                    ctx.scope(|s| {
                                        let b_f16 = if b.dtype == DType::Fp16 {
                                            b.as_tensor().clone()
                                        } else {
                                            to_dtype(s, b.as_tensor(), DType::Fp16)?
                                        };
                                        cuda.ops().add_bias_f16(
                                            cuda.resolve_va(&out)?,
                                            cuda.resolve_va(&b_f16)?,
                                            rows,
                                            cout_i,
                                            cuda.compute_stream(),
                                        )
                                    })?;
                                } else {
                                    cuda.ops().add_bias_bf16(
                                        cuda.resolve_va(&out)?,
                                        cuda.resolve_va(b.as_tensor())?,
                                        rows,
                                        cout_i,
                                        cuda.compute_stream(),
                                    )?;
                                }
                            }
                            return Ok(out);
                        }
                        Err(Error::Unsupported(_)) => {}
                        Err(err) => return Err(err),
                    }
                }

                // Secondary fast path: lone-frame single-tap BF16 or FP16 (`T_in == 1 && T_out == 1`)
                // via cuDNN 9 NHWC 2D conv when 5D cuDNN is absent/declined.
                let taps = plan_temporal_unroll_taps(t_in, t_out, kt, cfg.stride.0, pt_l);
                let lone_frame_dtype_ok = (x_c.dtype() == DType::Bf16
                    && self.weight.dtype == DType::Bf16
                    && self.bias.as_ref().is_none_or(|b| b.dtype == DType::Bf16))
                    || x_c.dtype() == DType::Fp16;
                if lone_frame_dtype_ok
                    && t_in == 1
                    && t_out == 1
                    && taps.len() == 1
                    && taps[0].count == 1
                    && taps[0].it_start == 0
                    && taps[0].ot_start == 0
                    && self.weight.as_tensor().ndim() == 5
                    && self.weight.as_tensor().is_contiguous()
                    && cuda.ops().cudnn_conv2d_available()
                    && (kh == 1 && kw == 1 || cuda.conv_vae_ops().is_some())
                {
                    let dt = taps[0].dt;
                    let act_dt = x_c.dtype();
                    let cudnn_res = ctx.scope(|s| {
                        let w_src = if act_dt == DType::Fp16 && self.weight.dtype != DType::Fp16 {
                            to_dtype(s, self.weight.as_tensor(), DType::Fp16)?
                        } else {
                            self.weight.as_tensor().clone()
                        };
                        let w_2d = if kt == 1 {
                            w_src.view([c_out, c_in, kh, kw])?
                        } else {
                            contiguous(s, &w_src.narrow(2, dt, 1)?)?
                                .view([c_out, c_in, kh, kw])?
                        };
                        let w_ohwi = if kh == 1 && kw == 1 {
                            // 1x1 OIHW [c_out, c_in, 1, 1] and OHWI [c_out, 1, 1, c_in] are identical.
                            w_2d
                        } else {
                            let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
                                Error::Kernel(
                                    "CUDA NDHWC Conv3d requires strassen_conv_vae nchw_to_nhwc_bf16"
                                        .into(),
                                )
                            })?;
                            let buf = s
                                .alloc([c_out, kh, kw, c_in], act_dt)?
                                .with_layout(Layout::Nhwc);
                            conv_ops.nchw_to_nhwc_bf16(
                                cuda.resolve_va(&w_2d)?,
                                cuda.resolve_va(&buf)?,
                                c_out,
                                c_in,
                                kh * kw,
                                cuda.compute_stream(),
                            )?;
                            buf
                        };
                        // Resolve all scratch VAs strictly AFTER all `s.alloc` calls!
                        let x_view = TensorView::new(
                            cuda.resolve_va(&x_c)?,
                            act_dt,
                            vec![n, h_in, w_in, c_in],
                        )?;
                        let w_view = TensorView::new(
                            cuda.resolve_va(&w_ohwi)?,
                            act_dt,
                            vec![c_out, kh, kw, c_in],
                        )?;
                        let y_view = TensorView::new(
                            cuda.resolve_va(&out)?,
                            act_dt,
                            vec![n, h_out, w_out, c_out],
                        )?;
                        if act_dt == DType::Fp16 {
                            gpu_ops::conv2d_cudnn_nhwc_f16(
                                cuda.ops(),
                                &x_view,
                                &w_view,
                                &y_view,
                                (cfg.stride.1 as i32, cfg.stride.2 as i32),
                                (ph as i32, pw as i32),
                                (1, 1),
                                cuda.cublas_workspace(),
                                cuda.compute_stream(),
                            )
                        } else {
                            gpu_ops::conv2d_cudnn_nhwc_bf16(
                                cuda.ops(),
                                &x_view,
                                &w_view,
                                &y_view,
                                (cfg.stride.1 as i32, cfg.stride.2 as i32),
                                (ph as i32, pw as i32),
                                (1, 1),
                                cuda.cublas_workspace(),
                                cuda.compute_stream(),
                            )
                        }
                    });
                    if cudnn_res.is_ok() {
                        if let Some(ref b) = self.bias {
                            if act_dt == DType::Fp16 {
                                ctx.scope(|s| {
                                    let b_f16 = if b.dtype == DType::Fp16 {
                                        b.as_tensor().clone()
                                    } else {
                                        to_dtype(s, b.as_tensor(), DType::Fp16)?
                                    };
                                    cuda.ops().add_bias_f16(
                                        cuda.resolve_va(&out)?,
                                        cuda.resolve_va(&b_f16)?,
                                        (n * h_out * w_out) as i64,
                                        c_out as i32,
                                        cuda.compute_stream(),
                                    )
                                })?;
                            } else {
                                cuda.ops().add_bias_bf16(
                                    cuda.resolve_va(&out)?,
                                    cuda.resolve_va(b.as_tensor())?,
                                    (n * h_out * w_out) as i64,
                                    c_out as i32,
                                    cuda.compute_stream(),
                                )?;
                            }
                        }
                        return Ok(out);
                    }
                }

                // General NDHWC fallback (multi-frame, F32, or cuDNN declined shape): permute to
                // NCDHW, run existing dense Conv3d path, and permute back to NDHWC.
                ctx.scope(|s| {
                    let x_ncdhw = contiguous(s, &x_c.permute(&[0, 4, 1, 2, 3])?)?
                        .with_layout(Layout::Contiguous);
                    let y_ncdhw = self.forward_with_padding(s, &x_ncdhw, padding)?;
                    let y_ndhwc = contiguous(s, &y_ncdhw.permute(&[0, 2, 3, 4, 1])?)?;
                    copy_into(s, &y_ndhwc, &mut out.clone())
                })?;
                return Ok(out);
            }
            let x_c = contiguous(ctx, x)?;
            let out = ctx.alloc([n, c_out, t_out, h_out, w_out], x_c.dtype())?;
            let w_va = cuda.resolve_va(self.weight.as_tensor())?;
            let bias_va = match &self.bias {
                Some(b) => Some(cuda.resolve_va(b.as_tensor())?),
                None => None,
            };
            let to_i32 = |v: usize, label: &str| -> Result<i32> {
                i32::try_from(v).map_err(|_| {
                    Error::Config(format!(
                        "CUDA dense Conv3d {:?} {label}={v} exceeds i32::MAX",
                        self.weight.key
                    ))
                })
            };
            let n_i = to_i32(n, "n")?;
            let c_in_i = to_i32(c_in, "c_in")?;
            let t_in_i = to_i32(t_in, "t_in")?;
            let h_in_i = to_i32(h_in, "h_in")?;
            let w_in_i = to_i32(w_in, "w_in")?;
            let c_out_i = to_i32(c_out, "c_out")?;
            let kt_i = to_i32(cfg.kernel.0, "kt")?;
            let kh_i = to_i32(cfg.kernel.1, "kh")?;
            let kw_i = to_i32(cfg.kernel.2, "kw")?;
            let st_i = to_i32(cfg.stride.0, "stride_t")?;
            let sh_i = to_i32(cfg.stride.1, "stride_h")?;
            let sw_i = to_i32(cfg.stride.2, "stride_w")?;
            let ptl_i = to_i32(pt_l, "pad_t_left")?;
            let ptr_i = to_i32(pt_r, "pad_t_right")?;
            let ph_i = to_i32(ph, "pad_h")?;
            let pw_i = to_i32(pw, "pad_w")?;
            match x_c.dtype() {
                DType::F32 => {
                    if self.weight.dtype != DType::F32 {
                        return Err(Error::Config(format!(
                            "CUDA dense F32 Conv3d {:?} requires F32 weight (got {})",
                            self.weight.key, self.weight.dtype
                        )));
                    }
                    if let Some(ref b) = self.bias
                        && b.dtype != DType::F32
                    {
                        return Err(Error::Config(format!(
                            "CUDA dense F32 Conv3d {:?} requires F32 bias (got {})",
                            self.weight.key, b.dtype
                        )));
                    }
                    if out.numel() == 0 {
                        return Ok(out);
                    }
                    ctx.engine().bind_current_thread_context()?;
                    if self.weight.as_tensor().ndim() == 5
                        && self.weight.as_tensor().is_contiguous()
                        && cuda.ops().cudnn_conv3d_available()
                        && (bias_va.is_none() || cuda.ops().has_add_bias_f32())
                    {
                        match cuda.ops().cudnn_conv3d_ncdhw(
                            true,
                            cuda.resolve_va(&x_c)?,
                            w_va,
                            cuda.resolve_va(&out)?,
                            n_i,
                            c_in_i,
                            t_in_i,
                            h_in_i,
                            w_in_i,
                            c_out_i,
                            kt_i,
                            kh_i,
                            kw_i,
                            st_i,
                            sh_i,
                            sw_i,
                            ptl_i,
                            ptr_i,
                            ph_i,
                            pw_i,
                            1,
                            1,
                            1,
                            cuda.cublas_workspace(),
                            cuda.compute_stream(),
                        ) {
                            Ok(()) => {
                                if let Some(b_va) = bias_va {
                                    cuda.ops().add_nchw_bias_f32(
                                        cuda.resolve_va(&out)?,
                                        b_va,
                                        n_i,
                                        c_out_i,
                                        (t_out * h_out * w_out) as i64,
                                        cuda.compute_stream(),
                                    )?;
                                }
                                return Ok(out);
                            }
                            Err(Error::Unsupported(_)) => {}
                            Err(err) => return Err(err),
                        }
                    }
                    cuda.ops().conv3d_f32(
                        cuda.resolve_va(&x_c)?,
                        w_va,
                        bias_va,
                        cuda.resolve_va(&out)?,
                        n_i,
                        c_in_i,
                        t_in_i,
                        h_in_i,
                        w_in_i,
                        c_out_i,
                        kt_i,
                        kh_i,
                        kw_i,
                        st_i,
                        sh_i,
                        sw_i,
                        ptl_i,
                        ptr_i,
                        ph_i,
                        pw_i,
                        cuda.compute_stream(),
                    )?;
                    return Ok(out);
                }
                DType::Bf16 => {
                    if self.weight.dtype != DType::Bf16 {
                        return Err(Error::Config(format!(
                            "CUDA dense BF16 Conv3d {:?} requires BF16 weight (got {})",
                            self.weight.key, self.weight.dtype
                        )));
                    }
                    if let Some(ref b) = self.bias
                        && b.dtype != DType::Bf16
                    {
                        return Err(Error::Config(format!(
                            "CUDA dense BF16 Conv3d {:?} requires BF16 bias (got {})",
                            self.weight.key, b.dtype
                        )));
                    }
                    if out.numel() == 0 {
                        return Ok(out);
                    }
                    // Primary path: native cuDNN 9 5D Graph BF16 Conv3d with `varena`-backed
                    // workspace & NDHWC transpose scratch and native asymmetric `(pt_l, pt_r)`.
                    ctx.engine().bind_current_thread_context()?;
                    if self.weight.as_tensor().ndim() == 5
                        && self.weight.as_tensor().is_contiguous()
                        && cuda.ops().cudnn_conv3d_available()
                        && (bias_va.is_none() || cuda.conv_vae_ops().is_some())
                    {
                        match cuda.ops().cudnn_conv3d_ncdhw(
                            false,
                            cuda.resolve_va(&x_c)?,
                            w_va,
                            cuda.resolve_va(&out)?,
                            n_i,
                            c_in_i,
                            t_in_i,
                            h_in_i,
                            w_in_i,
                            c_out_i,
                            kt_i,
                            kh_i,
                            kw_i,
                            st_i,
                            sh_i,
                            sw_i,
                            ptl_i,
                            ptr_i,
                            ph_i,
                            pw_i,
                            1,
                            1,
                            1,
                            cuda.cublas_workspace(),
                            cuda.compute_stream(),
                        ) {
                            Ok(()) => {
                                if let Some(b_va) = bias_va {
                                    let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
                                        Error::Kernel(
                                            "CUDA cuDNN 5D Conv3d bias requires strassen_conv_vae add_nchw_bias_bf16"
                                                .into(),
                                        )
                                    })?;
                                    conv_ops.add_nchw_bias_bf16(
                                        cuda.resolve_va(&out)?,
                                        b_va,
                                        n,
                                        c_out,
                                        t_out * h_out * w_out,
                                        cuda.compute_stream(),
                                    )?;
                                }
                                return Ok(out);
                            }
                            Err(Error::Unsupported(_)) => {}
                            Err(err) => return Err(err),
                        }
                    }
                    // Universal Tensor Core BF16 Conv3d via temporal unrolling onto cuDNN 9 /
                    // cuBLASLt BF16 Conv2d (with exact FP32 accumulation across `kt` taps).
                    let can_unroll = self.weight.as_tensor().ndim() == 5
                        && self.weight.as_tensor().is_contiguous()
                        && (bias_va.is_none() || cuda.conv_vae_ops().is_some())
                        && (cuda.ops().cudnn_conv2d_available()
                            || (cfg.stride.1 == cfg.stride.2
                                && ph == pw
                                && cuda.conv_vae_ops().is_some()));
                    if can_unroll {
                        match self.forward_bf16_temporal_unroll_cuda(
                            ctx,
                            &x_c,
                            &out,
                            bias_va,
                            n,
                            c_in,
                            t_in,
                            h_in,
                            w_in,
                            c_out,
                            t_out,
                            h_out,
                            w_out,
                            pt_l,
                            pt_r,
                            ph,
                            pw,
                        ) {
                            Ok(()) => return Ok(out),
                            Err(Error::Unsupported(_)) => {}
                            Err(err) => return Err(err),
                        }
                    }
                    // Re-resolve scratch VAs strictly AFTER `forward_bf16_temporal_unroll_cuda`
                    // in case an inner scratch allocation grew and relocated the CUDA scratch slab.
                    cuda.ops().conv3d_bf16(
                        cuda.resolve_va(&x_c)?,
                        w_va,
                        bias_va,
                        cuda.resolve_va(&out)?,
                        n_i,
                        c_in_i,
                        t_in_i,
                        h_in_i,
                        w_in_i,
                        c_out_i,
                        kt_i,
                        kh_i,
                        kw_i,
                        st_i,
                        sh_i,
                        sw_i,
                        ptl_i,
                        ptr_i,
                        ph_i,
                        pw_i,
                        cuda.compute_stream(),
                    )?;
                    return Ok(out);
                }
                DType::Fp16 => {
                    if out.numel() == 0 {
                        return Ok(out);
                    }
                    ctx.engine().bind_current_thread_context()?;
                    ctx.scope(|s| {
                        let w_f16 = if self.weight.dtype == DType::Fp16 {
                            self.weight.as_tensor().clone()
                        } else {
                            to_dtype(s, self.weight.as_tensor(), DType::Fp16)?
                        };
                        let b_f16 = match &self.bias {
                            Some(b) if b.dtype == DType::Fp16 => Some(b.as_tensor().clone()),
                            Some(b) => Some(to_dtype(s, b.as_tensor(), DType::Fp16)?),
                            None => None,
                        };
                        // Resolve all VAs strictly AFTER any `to_dtype` scratch allocation.
                        let x_va = cuda.resolve_va(&x_c)?;
                        let w_cur_va = cuda.resolve_va(&w_f16)?;
                        let b_cur_va = match &b_f16 {
                            Some(b) => Some(cuda.resolve_va(b)?),
                            None => None,
                        };
                        let out_va = cuda.resolve_va(&out)?;
                        if w_f16.ndim() == 5
                            && w_f16.is_contiguous()
                            && cuda.ops().cudnn_conv3d_f16_available()
                            && (b_cur_va.is_none() || cuda.conv_vae_ops().is_some())
                        {
                            match cuda.ops().cudnn_conv3d_ncdhw_f16(
                                x_va,
                                w_cur_va,
                                out_va,
                                n_i,
                                c_in_i,
                                t_in_i,
                                h_in_i,
                                w_in_i,
                                c_out_i,
                                kt_i,
                                kh_i,
                                kw_i,
                                st_i,
                                sh_i,
                                sw_i,
                                ptl_i,
                                ptr_i,
                                ph_i,
                                pw_i,
                                1,
                                1,
                                1,
                                cuda.cublas_workspace(),
                                cuda.compute_stream(),
                            ) {
                                Ok(()) => {
                                    if let Some(b_va) = b_cur_va {
                                        let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
                                            Error::Kernel(
                                                "CUDA cuDNN 5D FP16 Conv3d bias requires strassen_conv_vae add_nchw_bias_f16"
                                                    .into(),
                                            )
                                        })?;
                                        conv_ops.add_nchw_bias_f16(
                                            out_va,
                                            b_va,
                                            n,
                                            c_out,
                                            t_out * h_out * w_out,
                                            cuda.compute_stream(),
                                        )?;
                                    }
                                    return Ok(());
                                }
                                Err(Error::Unsupported(_)) => {}
                                Err(err) => return Err(err),
                            }
                        }
                        cuda.ops().conv3d_f16(
                            x_va,
                            w_cur_va,
                            b_cur_va,
                            out_va,
                            n_i,
                            c_in_i,
                            t_in_i,
                            h_in_i,
                            w_in_i,
                            c_out_i,
                            kt_i,
                            kh_i,
                            kw_i,
                            st_i,
                            sh_i,
                            sw_i,
                            ptl_i,
                            ptr_i,
                            ph_i,
                            pw_i,
                            cuda.compute_stream(),
                        )
                    })?;
                    return Ok(out);
                }
                dt => {
                    return Err(Error::Unsupported(format!(
                        "CUDA dense Conv3d for {:?} requires F32, BF16, or FP16 (got {dt})",
                        self.weight.key
                    )));
                }
            }
        }

        let x_c = contiguous(ctx, x)?;
        let out_shape = if is_ndhwc {
            [n, t_out, h_out, w_out, c_out]
        } else {
            [n, c_out, t_out, h_out, w_out]
        };
        let out = ctx
            .alloc(out_shape, x_c.dtype())?
            .with_layout(if is_ndhwc {
                Layout::Nhwc
            } else {
                Layout::Contiguous
            });
        if ctx.engine().is_dry_run() {
            let tag = format!(
                "conv3d:n={n},ci={c_in},ti={t_in},hi={h_in},wi={w_in},co={c_out},kt={},kh={},kw={},st={},sh={},sw={},ptl={pt_l},ptr={pt_r},ph={ph},pw={pw},layout={},dtype={}",
                cfg.kernel.0, cfg.kernel.1, cfg.kernel.2, cfg.stride.0, cfg.stride.1, cfg.stride.2,
                if is_ndhwc { "ndhwc" } else { "ncdhw" }, x_c.dtype()
            );
            ctx.record_dry_run_op("conv3d", &[&x_c], &[&out], Some(tag));
            return Ok(out);
        }
        let x_vals = ctx.engine().read_tensor_f32_cpu(&x_c)?;
        let w_vals = ctx.engine().read_weight_f32_cpu(&self.weight)?;
        let b_vals = match &self.bias {
            Some(b) => Some(ctx.engine().read_weight_f32_cpu(b)?),
            None => None,
        };
        let (kt, kh, kw) = cfg.kernel;
        let (st, sh, sw) = cfg.stride;
        let mut y = vec![0.0f32; n * c_out * t_out * h_out * w_out];

        for bi in 0..n {
            for oc in 0..c_out {
                let bias_val = b_vals.as_ref().map_or(0.0f64, |b| f64::from(b[oc]));
                for ot in 0..t_out {
                    for oh in 0..h_out {
                        for ow in 0..w_out {
                            let mut acc = bias_val;
                            for ic in 0..c_in {
                                for dt in 0..kt {
                                    let it_s = (ot * st + dt) as isize - pt_l as isize;
                                    if it_s < 0 || it_s >= t_in as isize {
                                        continue;
                                    }
                                    let it = it_s as usize;
                                    for dy in 0..kh {
                                        let iy_s = (oh * sh + dy) as isize - ph as isize;
                                        if iy_s < 0 || iy_s >= h_in as isize {
                                            continue;
                                        }
                                        let iy = iy_s as usize;
                                        for dx in 0..kw {
                                            let ix_s = (ow * sw + dx) as isize - pw as isize;
                                            if ix_s < 0 || ix_s >= w_in as isize {
                                                continue;
                                            }
                                            let ix = ix_s as usize;
                                            let x_idx = if is_ndhwc {
                                                ((((bi * t_in + it) * h_in + iy) * w_in + ix)
                                                    * c_in)
                                                    + ic
                                            } else {
                                                ((((bi * c_in + ic) * t_in + it) * h_in + iy)
                                                    * w_in)
                                                    + ix
                                            };
                                            let w_idx =
                                                (((oc * c_in + ic) * kt + dt) * kh + dy) * kw + dx;
                                            acc += f64::from(x_vals[x_idx])
                                                * f64::from(w_vals[w_idx]);
                                        }
                                    }
                                }
                            }
                            let y_idx = if is_ndhwc {
                                ((((bi * t_out + ot) * h_out + oh) * w_out + ow) * c_out) + oc
                            } else {
                                ((((bi * c_out + oc) * t_out + ot) * h_out + oh) * w_out) + ow
                            };
                            y[y_idx] = acc as f32;
                        }
                    }
                }
            }
        }
        ctx.engine().write_tensor_f32_cpu(&out, &y)?;
        Ok(out)
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn forward_bf16_temporal_unroll_cuda(
        &self,
        ctx: &StepCtx,
        x_c: &Tensor,
        out: &Tensor,
        bias_va: Option<CuDevicePtr>,
        n: usize,
        c_in: usize,
        t_in: usize,
        h_in: usize,
        w_in: usize,
        c_out: usize,
        t_out: usize,
        h_out: usize,
        w_out: usize,
        pt_l: usize,
        pt_r: usize,
        ph: usize,
        pw: usize,
    ) -> Result<()> {
        let cfg = self.config;
        let (kt, kh, kw) = cfg.kernel;
        let (st, sh, sw) = cfg.stride;
        let cuda = ctx.engine().cuda_inner()?;
        let in_frame_bytes = c_in * h_in * w_in * DType::Bf16.byte_size();
        let out_frame_bytes = c_out * h_out * w_out * DType::Bf16.byte_size();
        let w_tap_bytes = c_out * c_in * kh * kw * DType::Bf16.byte_size();
        let max_chunk_frames =
            max_temporal_unroll_chunk_frames(in_frame_bytes, out_frame_bytes, w_tap_bytes);

        let copy_ntchw_to_ncthw = |src_ntchw: &Tensor, dst_ncthw: &Tensor| -> Result<()> {
            if t_out == 1 {
                let src_va = cuda.resolve_va(src_ntchw)?;
                let dst_va = cuda.resolve_va(dst_ncthw)?;
                return cuda.dtod_async(dst_va, src_va, dst_ncthw.byte_len());
            }
            let perm = src_ntchw.permute(&[0, 2, 1, 3, 4])?;
            let mut shape_i64 = [0i64; 5];
            let mut strides_i64 = [0i64; 5];
            for (i, (&d, &stride)) in perm.shape().iter().zip(perm.strides().iter()).enumerate() {
                shape_i64[i] = d as i64;
                strides_i64[i] = stride as i64;
            }
            cuda.ops().copy_strided(
                cuda.resolve_va(&perm)?,
                cuda.resolve_va(dst_ncthw)?,
                &shape_i64,
                &strides_i64,
                DType::Bf16.byte_size() as i32,
                cuda.compute_stream(),
            )
        };

        // Fast path: `kt == 1`, `stride_t == 1`, zero temporal padding -> single batched 2D conv
        // with zero FP32 accumulator overhead (handles `1×1×1` shortcuts/pwconvs & `1×3×3` convs).
        if kt == 1 && st == 1 && pt_l == 0 && pt_r == 0 {
            debug_assert_eq!(t_out, t_in);
            return ctx.scope(|s| {
                let x_ntchw = if t_in == 1 {
                    x_c.view([n, 1, c_in, h_in, w_in])?
                } else {
                    contiguous(s, &x_c.permute(&[0, 2, 1, 3, 4])?)?
                };
                let w_va = cuda.resolve_va(self.weight.as_tensor())?;
                let x_4d = x_ntchw.view([n * t_in, c_in, h_in, w_in])?;
                let total_frames = n * t_out;

                if t_out == 1 {
                    let out_4d = out.view([n, c_out, h_out, w_out])?;
                    let mut f0 = 0usize;
                    while f0 < total_frames {
                        let f_len = (total_frames - f0).min(max_chunk_frames);
                        let x_sub = x_4d.narrow(0, f0, f_len)?;
                        let y_sub = out_4d.narrow(0, f0, f_len)?;
                        run_conv2d_bf16_cuda(
                            s,
                            cuda.resolve_va(&x_sub)?,
                            w_va,
                            cuda.resolve_va(&y_sub)?,
                            bias_va,
                            f_len,
                            c_in,
                            h_in,
                            w_in,
                            c_out,
                            kh,
                            kw,
                            sh,
                            sw,
                            ph,
                            pw,
                            h_out,
                            w_out,
                        )?;
                        f0 += f_len;
                    }
                    return Ok(());
                }

                let out_ntchw = s.alloc([n, t_out, c_out, h_out, w_out], DType::Bf16)?;
                let out_4d = out_ntchw.view([n * t_out, c_out, h_out, w_out])?;
                let mut f0 = 0usize;
                while f0 < total_frames {
                    let f_len = (total_frames - f0).min(max_chunk_frames);
                    let x_sub = x_4d.narrow(0, f0, f_len)?;
                    let y_sub = out_4d.narrow(0, f0, f_len)?;
                    run_conv2d_bf16_cuda(
                        s,
                        cuda.resolve_va(&x_sub)?,
                        w_va,
                        cuda.resolve_va(&y_sub)?,
                        bias_va,
                        f_len,
                        c_in,
                        h_in,
                        w_in,
                        c_out,
                        kh,
                        kw,
                        sh,
                        sw,
                        ph,
                        pw,
                        h_out,
                        w_out,
                    )?;
                    f0 += f_len;
                }
                copy_ntchw_to_ncthw(&out_ntchw, out)
            });
        }

        // General `kt >= 1` path: unroll temporal kernel taps `dt in 0..kt` onto Tensor Core 2D
        // convs with exact FP32 accumulation across taps and single BF16 cast + bias add at exit.
        let taps = plan_temporal_unroll_taps(t_in, t_out, kt, st, pt_l);
        ctx.scope(|s| {
            // Allocate FP32 accumulator FIRST so `x_ntchw` and `w_kt` inside the inner scope are
            // reclaimed before the final FP32 -> BF16 cast (`out_ntchw`).
            let acc_f32 = s.alloc([n, t_out, c_out, h_out, w_out], DType::F32)?;
            cuda.memset_d8_async(cuda.resolve_va(&acc_f32)?, 0, acc_f32.byte_len())?;

            if !taps.is_empty() {
                s.scope(|conv_s| {
                    let x_ntchw = if t_in == 1 {
                        x_c.view([n, 1, c_in, h_in, w_in])?
                    } else {
                        contiguous(conv_s, &x_c.permute(&[0, 2, 1, 3, 4])?)?
                    };
                    let w_kt = if kt == 1 {
                        self.weight.as_tensor().view([1, c_out, c_in, kh, kw])?
                    } else {
                        contiguous(conv_s, &self.weight.as_tensor().permute(&[2, 0, 1, 3, 4])?)?
                    };

                    for tap in &taps {
                        let w_tap = w_kt.narrow(0, tap.dt, 1)?;

                        // Batched multi-item fast path when `N > 1` and all `N * tap.count` frames
                        // fit in one cuDNN NHWC chunk (e.g. `H3VaeEncoder` multi-tile image batch).
                        if n > 1 && n * tap.count <= max_chunk_frames {
                            conv_s.scope(|dt_s| {
                                let total_f = n * tap.count;
                                let x_gather =
                                    dt_s.alloc([total_f, c_in, h_in, w_in], DType::Bf16)?;
                                // Resolve scratch VAs strictly AFTER `x_gather` alloc (slab may grow).
                                let x_ntchw_va = cuda.resolve_va(&x_ntchw)?;
                                let x_gather_va = cuda.resolve_va(&x_gather)?;
                                if st == 1 {
                                    cuda.memcpy_2d_dtod_async(
                                        x_gather_va,
                                        tap.count * in_frame_bytes,
                                        0,
                                        x_ntchw_va,
                                        t_in * in_frame_bytes,
                                        tap.it_start * in_frame_bytes,
                                        tap.count * in_frame_bytes,
                                        n,
                                    )?;
                                } else {
                                    for bi in 0..n {
                                        let src_base = x_ntchw_va
                                            + ((bi * t_in + tap.it_start) * in_frame_bytes) as u64;
                                        let dst_base = x_gather_va
                                            + (bi * tap.count * in_frame_bytes) as u64;
                                        cuda.memcpy_2d_dtod_async(
                                            dst_base,
                                            in_frame_bytes,
                                            0,
                                            src_base,
                                            st * in_frame_bytes,
                                            0,
                                            in_frame_bytes,
                                            tap.count,
                                        )?;
                                    }
                                }
                                let y_bf16 =
                                    dt_s.alloc([total_f, c_out, h_out, w_out], DType::Bf16)?;
                                // Re-resolve all scratch VAs strictly AFTER `y_bf16` alloc!
                                run_conv2d_bf16_cuda(
                                    dt_s,
                                    cuda.resolve_va(&x_gather)?,
                                    cuda.resolve_va(&w_tap)?,
                                    cuda.resolve_va(&y_bf16)?,
                                    None,
                                    total_f,
                                    c_in,
                                    h_in,
                                    w_in,
                                    c_out,
                                    kh,
                                    kw,
                                    sh,
                                    sw,
                                    ph,
                                    pw,
                                    h_out,
                                    w_out,
                                )?;
                                let y_5d = y_bf16.view([n, tap.count, c_out, h_out, w_out])?;
                                for bi in 0..n {
                                    dt_s.scope(|as_s| {
                                        let y_b = y_5d.narrow(0, bi, 1)?;
                                        let y_b_f32 = to_dtype(as_s, &y_b, DType::F32)?;
                                        let mut acc_b = acc_f32
                                            .narrow(0, bi, 1)?
                                            .narrow(1, tap.ot_start, tap.count)?;
                                        add_in_place(as_s, &mut acc_b, &y_b_f32)
                                    })?;
                                }
                                Ok(())
                            })?;
                            continue;
                        }

                        // Per-batch bounded frame-chunk loop (zero-copy input slice when `st == 1`).
                        for bi in 0..n {
                            let mut f0 = 0usize;
                            while f0 < tap.count {
                                let f_len = (tap.count - f0).min(max_chunk_frames);
                                let it_chunk_start = tap.it_start + f0 * st;
                                let ot_chunk_start = tap.ot_start + f0;
                                conv_s.scope(|dt_s| {
                                    let x_chunk = if st == 1 {
                                        x_ntchw
                                            .narrow(0, bi, 1)?
                                            .narrow(1, it_chunk_start, f_len)?
                                            .view([f_len, c_in, h_in, w_in])?
                                    } else {
                                        let gathered =
                                            dt_s.alloc([f_len, c_in, h_in, w_in], DType::Bf16)?;
                                        // Resolve scratch VAs strictly AFTER `gathered` alloc!
                                        let src_base = cuda.resolve_va(&x_ntchw)?
                                            + ((bi * t_in + it_chunk_start) * in_frame_bytes)
                                                as u64;
                                        cuda.memcpy_2d_dtod_async(
                                            cuda.resolve_va(&gathered)?,
                                            in_frame_bytes,
                                            0,
                                            src_base,
                                            st * in_frame_bytes,
                                            0,
                                            in_frame_bytes,
                                            f_len,
                                        )?;
                                        gathered
                                    };
                                    let y_bf16 =
                                        dt_s.alloc([f_len, c_out, h_out, w_out], DType::Bf16)?;
                                    // Re-resolve all scratch VAs strictly AFTER `y_bf16` alloc!
                                    run_conv2d_bf16_cuda(
                                        dt_s,
                                        cuda.resolve_va(&x_chunk)?,
                                        cuda.resolve_va(&w_tap)?,
                                        cuda.resolve_va(&y_bf16)?,
                                        None,
                                        f_len,
                                        c_in,
                                        h_in,
                                        w_in,
                                        c_out,
                                        kh,
                                        kw,
                                        sh,
                                        sw,
                                        ph,
                                        pw,
                                        h_out,
                                        w_out,
                                    )?;
                                    let y_f32 = to_dtype(
                                        dt_s,
                                        &y_bf16.view([1, f_len, c_out, h_out, w_out])?,
                                        DType::F32,
                                    )?;
                                    let mut acc_chunk = acc_f32
                                        .narrow(0, bi, 1)?
                                        .narrow(1, ot_chunk_start, f_len)?;
                                    add_in_place(dt_s, &mut acc_chunk, &y_f32)
                                })?;
                                f0 += f_len;
                            }
                        }
                    }
                    Ok(())
                })?;
            }

            let out_ntchw = to_dtype(s, &acc_f32, DType::Bf16)?;
            if let Some(b_va) = bias_va {
                let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
                    Error::Kernel(
                        "CUDA temporal-unrolled Conv3d bias requires strassen_conv_vae add_nchw_bias_bf16"
                            .into(),
                    )
                })?;
                conv_ops.add_nchw_bias_bf16(
                    cuda.resolve_va(&out_ntchw)?,
                    b_va,
                    n * t_out,
                    c_out,
                    h_out * w_out,
                    cuda.compute_stream(),
                )?;
            }
            copy_ntchw_to_ncthw(&out_ntchw, out)
        })
    }
}

/// Target cuDNN NHWC Graph auto-scratch budget (192 MiB, comfortably below
/// `strassen_cudnn::kMaxAutoConvScratchBytes = 256 MiB`) so every unrolled 2D conv stays on the
/// cached zero-alloc NHWC Tensor Core path and keeps intermediate scratch bounded.
#[cfg(any(feature = "cuda", test))]
const CONV3D_UNROLL_CUDNN_BUDGET_BYTES: usize = 192 * 1024 * 1024;

/// Temporal tap mapping for unrolling a 3D convolution along `dt in 0..kt` into batched 2D convs.
///
/// For tap `dt`, output frames `ot_start .. ot_start + count` read input frames
/// `it_start + k * stride_t` (`k in 0..count`), all guaranteed to satisfy `0 <= it < t_in`.
#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TemporalTapSlice {
    dt: usize,
    ot_start: usize,
    it_start: usize,
    count: usize,
}

/// Compute all non-empty temporal tap slices for unrolling a 3D conv with input length `t_in`,
/// output length `t_out`, temporal kernel `kt`, temporal stride `stride_t`, and left pad `pt_l`.
#[cfg(any(feature = "cuda", test))]
fn plan_temporal_unroll_taps(
    t_in: usize,
    t_out: usize,
    kt: usize,
    stride_t: usize,
    pt_l: usize,
) -> Vec<TemporalTapSlice> {
    if t_in == 0 || t_out == 0 || kt == 0 || stride_t == 0 {
        return Vec::new();
    }
    let mut taps = Vec::with_capacity(kt);
    for dt in 0..kt {
        let ot_start = if pt_l > dt {
            (pt_l - dt).div_ceil(stride_t)
        } else {
            0
        };
        let rhs_s = (t_in + pt_l) as isize - dt as isize;
        if rhs_s <= 0 {
            continue;
        }
        let ot_end = (rhs_s as usize).div_ceil(stride_t).min(t_out);
        if ot_start >= ot_end {
            continue;
        }
        let it_start = (ot_start * stride_t + dt) - pt_l;
        let count = ot_end - ot_start;
        debug_assert!(it_start + (count - 1) * stride_t < t_in);
        taps.push(TemporalTapSlice {
            dt,
            ot_start,
            it_start,
            count,
        });
    }
    taps
}

/// Choose the maximum frame batch per 2D conv call so `x_bytes + w_bytes + y_bytes` stays within
/// `CONV3D_UNROLL_CUDNN_BUDGET_BYTES` (always returning at least `1`).
#[cfg(any(feature = "cuda", test))]
#[inline]
fn max_temporal_unroll_chunk_frames(
    in_frame_bytes: usize,
    out_frame_bytes: usize,
    w_tap_bytes: usize,
) -> usize {
    let pair = in_frame_bytes.saturating_add(out_frame_bytes);
    if pair == 0 || CONV3D_UNROLL_CUDNN_BUDGET_BYTES <= w_tap_bytes {
        return 1;
    }
    ((CONV3D_UNROLL_CUDNN_BUDGET_BYTES - w_tap_bytes) / pair).max(1)
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn run_conv2d_bf16_cuda(
    ctx: &StepCtx,
    x_va: CuDevicePtr,
    w_va: CuDevicePtr,
    y_va: CuDevicePtr,
    bias_va: Option<CuDevicePtr>,
    batch: usize,
    c_in: usize,
    h_in: usize,
    w_in: usize,
    c_out: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    ph: usize,
    pw: usize,
    h_out: usize,
    w_out: usize,
) -> Result<()> {
    let cuda = ctx.engine().cuda_inner()?;
    // 1. Prefer cuDNN 9 Tensor Core BF16 Conv2d directly (zero extra im2col scratch).
    if cuda.ops().cudnn_conv2d_available() {
        let x_view = TensorView::new(x_va, DType::Bf16, vec![batch, c_in, h_in, w_in])?;
        let w_view = TensorView::new(w_va, DType::Bf16, vec![c_out, c_in, kh, kw])?;
        let y_view = TensorView::new(y_va, DType::Bf16, vec![batch, c_out, h_out, w_out])?;
        if gpu_ops::conv2d_cudnn_bf16(
            cuda.ops(),
            &x_view,
            &w_view,
            &y_view,
            (sh as i32, sw as i32),
            (ph as i32, pw as i32),
            (1, 1),
            cuda.cublas_workspace(),
            cuda.compute_stream(),
        )
        .is_ok()
        {
            if let Some(b_va) = bias_va {
                let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
                    Error::Kernel(
                        "CUDA temporal-unrolled Conv3d bias requires strassen_conv_vae add_nchw_bias_bf16"
                            .into(),
                    )
                })?;
                conv_ops.add_nchw_bias_bf16(
                    y_va,
                    b_va,
                    batch,
                    c_out,
                    h_out * w_out,
                    cuda.compute_stream(),
                )?;
            }
            return Ok(());
        }
    }

    // 2. Tensor Core `im2col + cuBLASLt` BF16 GEMM fallback for symmetric spatial stride/pad.
    if sh == sw
        && ph == pw
        && let Some(conv_ops) = cuda.conv_vae_ops()
    {
        let (min_col, min_out) =
            crate::cuda_ffi::conv2d_im2col_min_scratch_bytes(batch, c_in, c_out, kh, kw, w_out)?;
        return cuda.with_conv2d_scratch(
            min_col,
            min_out,
            ctx.is_capturing(),
            |im2col, conv_out| {
                conv_ops.conv2d_bf16(
                    cuda.cublas(),
                    x_va,
                    w_va,
                    bias_va,
                    y_va,
                    batch,
                    c_in,
                    h_in,
                    w_in,
                    c_out,
                    kh,
                    kw,
                    ph,
                    sh,
                    im2col,
                    conv_out,
                    cuda.cublas_workspace(),
                    cuda.compute_stream(),
                )
            },
        );
    }

    Err(Error::Unsupported(
        "CUDA BF16 temporal-unrolled Conv3d requires cuDNN Conv2d or symmetric Conv2d fallback"
            .into(),
    ))
}

/// Boundary padding mode for 1D audio / vocoder convolutions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum PadMode1d {
    /// Zero-pad outside `[0, L)`.
    #[default]
    Zero,
    /// Replicate boundary samples (`x[0]` / `x[L - 1]`), used by BigVGAN Kaiser-sinc `k=12` filters.
    Replicate,
    /// Reflect interior samples around boundaries (`pad_left < L && pad_right < L`).
    Reflect,
}

impl PadMode1d {
    #[cfg(feature = "cuda")]
    #[inline]
    pub(crate) fn to_c_code(self) -> i32 {
        match self {
            Self::Zero => 0,
            Self::Replicate => 1,
            Self::Reflect => 2,
        }
    }
}

/// 1D Convolution configuration (strict-FP32 capable for Audio VAE / LTX vocoder).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Conv1dConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub kernel: usize,
    pub stride: usize,
    pub padding: usize,
    pub pad_right: Option<usize>,
    pub pad_mode: PadMode1d,
    pub dilation: usize,
    pub groups: usize,
    pub bias: bool,
    pub dtype: DType,
}

impl Conv1dConfig {
    /// Construct a strict-FP32 1D convolution config (default `DType::F32` for audio fidelity).
    pub fn new(in_channels: usize, out_channels: usize, kernel: usize) -> Self {
        Self {
            in_channels,
            out_channels,
            kernel,
            stride: 1,
            padding: 0,
            pad_right: None,
            pad_mode: PadMode1d::Zero,
            dilation: 1,
            groups: 1,
            bias: true,
            dtype: DType::F32,
        }
    }

    pub fn with_stride(mut self, stride: usize) -> Self {
        self.stride = stride;
        self
    }

    pub fn with_padding(mut self, padding: usize) -> Self {
        self.padding = padding;
        self.pad_right = None;
        self
    }

    /// Configure asymmetric left/right padding `(pad_left, pad_right)` (e.g. `(5, 6)` for even-kernel
    /// `k=12` Kaiser-sinc low-pass filters).
    pub fn with_asymmetric_padding(mut self, pad_left: usize, pad_right: usize) -> Self {
        self.padding = pad_left;
        self.pad_right = Some(pad_right);
        self
    }

    pub fn with_pad_mode(mut self, pad_mode: PadMode1d) -> Self {
        self.pad_mode = pad_mode;
        self
    }

    /// Effective `(pad_left, pad_right)` padding pair.
    #[inline]
    pub fn pad_left_right(&self) -> (usize, usize) {
        (self.padding, self.pad_right.unwrap_or(self.padding))
    }

    pub fn with_dilation(mut self, dilation: usize) -> Self {
        self.dilation = dilation;
        self
    }

    pub fn with_groups(mut self, groups: usize) -> Self {
        self.groups = groups;
        self
    }

    pub fn with_bias(mut self, bias: bool) -> Self {
        self.bias = bias;
        self
    }

    pub fn with_dtype(mut self, dtype: DType) -> Self {
        self.dtype = dtype;
        self
    }
}

/// 1D Convolution (`[N, C_in, L] -> [N, C_out, L_out]`), strict-FP32 capable.
#[derive(Debug, Clone)]
pub struct Conv1d {
    pub weight: WeightTensor,
    pub bias: Option<WeightTensor>,
    pub config: Conv1dConfig,
    pub lora_target: String,
}

impl Conv1d {
    pub fn output_len(&self, l_in: usize) -> Result<usize> {
        let cfg = self.config;
        let (pad_left, pad_right) = cfg.pad_left_right();
        let eff_k = cfg.dilation * (cfg.kernel.saturating_sub(1)) + 1;
        let num = l_in + pad_left + pad_right;
        if l_in == 0 || cfg.stride == 0 || num < eff_k {
            return Err(Error::Config(format!(
                "Conv1d {:?}: invalid length l_in={l_in} for kernel={}, stride={}, pad=({pad_left},{pad_right}), dilation={}",
                self.weight.key, cfg.kernel, cfg.stride, cfg.dilation
            )));
        }
        if cfg.pad_mode == PadMode1d::Reflect
            && ((pad_left > 0 && pad_left >= l_in) || (pad_right > 0 && pad_right >= l_in))
        {
            return Err(Error::Config(format!(
                "Conv1d {:?}: reflect pad=({pad_left},{pad_right}) must be strictly < l_in={l_in}",
                self.weight.key
            )));
        }
        Ok((num - eff_k) / cfg.stride + 1)
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        x.validate_live()?;
        if x.ndim() != 3 {
            return Err(Error::Config(format!(
                "Conv1d {:?} expects 3D [N, C_in, L], got {:?}",
                self.weight.key,
                x.shape()
            )));
        }
        if x.dtype() != self.config.dtype {
            return Err(Error::Config(format!(
                "Conv1d {:?} strict dtype check failed: input is {}, expected {}",
                self.weight.key,
                x.dtype(),
                self.config.dtype
            )));
        }
        let (n, c_in, l_in) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
        if c_in != self.config.in_channels {
            return Err(Error::Config(format!(
                "Conv1d {:?} input channels {c_in} != configured {}",
                self.weight.key, self.config.in_channels
            )));
        }
        let l_out = self.output_len(l_in)?;
        let c_out = self.config.out_channels;
        #[allow(unused_variables)]
        let (pad_left, pad_right) = self.config.pad_left_right();
        let _verify = ctx.enter_verified_op_bytes("conv1d", (n * c_out * l_out * x.dtype().byte_size()) as u64, false);

        #[cfg(feature = "cuda")]
        if ctx.engine().is_cuda() {
            if self.config.dtype == DType::F32 {
                if self.weight.dtype != DType::F32 {
                    return Err(Error::Config(format!(
                        "CUDA strict-F32 Conv1d {:?} requires F32 weight (got {})",
                        self.weight.key, self.weight.dtype
                    )));
                }
                if let Some(ref b) = self.bias
                    && b.dtype != DType::F32
                {
                    return Err(Error::Config(format!(
                        "CUDA strict-F32 Conv1d {:?} requires F32 bias (got {})",
                        self.weight.key, b.dtype
                    )));
                }
                let x_c = contiguous(ctx, x)?;
                let out = ctx.alloc([n, c_out, l_out], DType::F32)?;
                if out.numel() == 0 {
                    return Ok(out);
                }
                let to_i32 = |v: usize, label: &str| -> Result<i32> {
                    i32::try_from(v).map_err(|_| {
                        Error::Config(format!(
                            "CUDA strict-F32 Conv1d {:?} {label}={v} exceeds i32::MAX",
                            self.weight.key
                        ))
                    })
                };
                let cuda = ctx.engine().cuda_inner()?;
                let bias_va = match &self.bias {
                    Some(b) => Some(cuda.resolve_va(b.as_tensor())?),
                    None => None,
                };
                let groups = self.config.groups;
                let cin_g = c_in / groups;
                let cout_g = c_out / groups;
                if cuda.ops().has_conv1d_gemm_helpers() {
                    if groups == c_in && c_out == c_in {
                        cuda.ops().conv1d_depthwise_f32(
                            cuda.resolve_va(&x_c)?,
                            cuda.resolve_va(self.weight.as_tensor())?,
                            bias_va,
                            cuda.resolve_va(&out)?,
                            to_i32(n, "batch")?,
                            to_i32(c_in, "channels")?,
                            to_i32(l_in, "l_in")?,
                            to_i32(self.config.kernel, "kernel")?,
                            to_i32(self.config.stride, "stride")?,
                            to_i32(pad_left, "pad_left")?,
                            to_i32(pad_right, "pad_right")?,
                            to_i32(self.config.dilation, "dilation")?,
                            self.config.pad_mode.to_c_code(),
                            cuda.compute_stream(),
                        )?;
                        return Ok(out);
                    }
                    let k_cols = cin_g * self.config.kernel;
                    if k_cols >= 4 && cout_g >= 4 {
                        // Strip-tiled `im2col_1d_f32` + strict IEEE `cuBLASLt` SGEMM + fused
                        // tiled transpose/bias add (bounded <= ~32 MiB working scratch).
                        let per_pos_elems = k_cols + cout_g;
                        let max_tile = (8 * 1024 * 1024 / per_pos_elems).clamp(1, l_out);
                        let cin_i = to_i32(c_in, "c_in")?;
                        let lin_i = to_i32(l_in, "l_in")?;
                        let cout_i = to_i32(c_out, "c_out")?;
                        let lout_i = to_i32(l_out, "l_out")?;
                        let cin_g_i = to_i32(cin_g, "cin_g")?;
                        let cout_g_i = to_i32(cout_g, "cout_g")?;
                        let k_i = to_i32(self.config.kernel, "kernel")?;
                        let st_i = to_i32(self.config.stride, "stride")?;
                        let pl_i = to_i32(pad_left, "pad_left")?;
                        let dil_i = to_i32(self.config.dilation, "dilation")?;
                        let mode_i = self.config.pad_mode.to_c_code();
                        let w_group_bytes = (cout_g * k_cols * 4) as u64;
                        ctx.scope(|s| {
                            let col_buf = s.alloc([max_tile, k_cols], DType::F32)?;
                            let y_t_buf = s.alloc([max_tile, cout_g], DType::F32)?;
                            // Resolve VAs strictly AFTER all `s.alloc` calls!
                            let x_va = cuda.resolve_va(&x_c)?;
                            let w_va = cuda.resolve_va(self.weight.as_tensor())?;
                            let out_va = cuda.resolve_va(&out)?;
                            let col_va = cuda.resolve_va(&col_buf)?;
                            let y_t_va = cuda.resolve_va(&y_t_buf)?;
                            for bi in 0..n {
                                let bi_i = to_i32(bi, "batch_idx")?;
                                for g in 0..groups {
                                    let c_in_start_i = to_i32(g * cin_g, "c_in_start")?;
                                    let c_out_start_i = to_i32(g * cout_g, "c_out_start")?;
                                    let w_g_va = w_va + (g as u64) * w_group_bytes;
                                    let mut ox_start = 0usize;
                                    while ox_start < l_out {
                                        let l_tile = (l_out - ox_start).min(max_tile);
                                        let ox_start_i = to_i32(ox_start, "ox_start")?;
                                        let l_tile_i = to_i32(l_tile, "l_tile")?;
                                        cuda.ops().im2col_1d_f32(
                                            x_va,
                                            col_va,
                                            cin_i,
                                            lin_i,
                                            bi_i,
                                            c_in_start_i,
                                            cin_g_i,
                                            ox_start_i,
                                            l_tile_i,
                                            k_i,
                                            st_i,
                                            pl_i,
                                            dil_i,
                                            mode_i,
                                            cuda.compute_stream(),
                                        )?;
                                        cuda.cublas().linear_f32(
                                            col_va,
                                            w_g_va,
                                            y_t_va,
                                            l_tile,
                                            cout_g,
                                            k_cols,
                                            cuda.cublas_workspace(),
                                            cuda.compute_stream(),
                                        )?;
                                        cuda.ops().transpose_add_bias_1d_f32(
                                            y_t_va,
                                            bias_va,
                                            out_va,
                                            cout_i,
                                            lout_i,
                                            bi_i,
                                            c_out_start_i,
                                            cout_g_i,
                                            ox_start_i,
                                            l_tile_i,
                                            cuda.compute_stream(),
                                        )?;
                                        ox_start += l_tile;
                                    }
                                }
                            }
                            Ok(())
                        })?;
                        return Ok(out);
                    }
                }
                cuda.ops().conv1d_f32(
                    cuda.resolve_va(&x_c)?,
                    cuda.resolve_va(self.weight.as_tensor())?,
                    bias_va,
                    cuda.resolve_va(&out)?,
                    to_i32(n, "batch")?,
                    to_i32(c_in, "c_in")?,
                    to_i32(l_in, "l_in")?,
                    to_i32(c_out, "c_out")?,
                    to_i32(self.config.kernel, "kernel")?,
                    to_i32(self.config.stride, "stride")?,
                    to_i32(pad_left, "pad_left")?,
                    to_i32(pad_right, "pad_right")?,
                    to_i32(self.config.dilation, "dilation")?,
                    to_i32(self.config.groups, "groups")?,
                    self.config.pad_mode.to_c_code(),
                    cuda.compute_stream(),
                )?;
                return Ok(out);
            }
            if self.config.dtype == DType::Bf16
                && self.config.groups == 1
                && self.config.dilation == 1
                && self.config.pad_mode == PadMode1d::Zero
                && pad_left == pad_right
            {
                let x_4d = contiguous(ctx, x)?.view([n, c_in, 1, l_in])?;
                let out_4d = ctx.alloc([n, c_out, 1, l_out], DType::Bf16)?;
                let cuda = ctx.engine().cuda_inner()?;
                let x_va = cuda.resolve_va(&x_4d)?;
                let w_va = cuda.resolve_va(self.weight.as_tensor())?;
                let out_va = cuda.resolve_va(&out_4d)?;
                let bias_va = match &self.bias {
                    Some(b) => Some(cuda.resolve_va(b.as_tensor())?),
                    None => None,
                };
                let x_view = TensorView::new(x_va, DType::Bf16, vec![n, c_in, 1, l_in])?;
                let w_view = TensorView::new(
                    w_va,
                    DType::Bf16,
                    vec![c_out, c_in, 1, self.config.kernel],
                )?;
                let y_view = TensorView::new(out_va, DType::Bf16, vec![n, c_out, 1, l_out])?;
                match gpu_ops::conv2d_cudnn_bf16(
                    cuda.ops(),
                    &x_view,
                    &w_view,
                    &y_view,
                    (1, self.config.stride as i32),
                    (0, pad_left as i32),
                    (1, 1),
                    cuda.cublas_workspace(),
                    cuda.compute_stream(),
                ) {
                    Ok(()) => {
                        if let Some(b_va) = bias_va {
                            let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
                                Error::Kernel(
                                    "CUDA Conv1d bias requires strassen_conv_vae add_nchw_bias_bf16"
                                        .into(),
                                )
                            })?;
                            conv_ops.add_nchw_bias_bf16(
                                out_va,
                                b_va,
                                n,
                                c_out,
                                l_out,
                                cuda.compute_stream(),
                            )?;
                        }
                        return out_4d.view([n, c_out, l_out]);
                    }
                    Err(Error::Unsupported(_)) => {
                        // cuDNN FE declined shape (`801`): fall back to strip-tiled
                        // `im2col + cuBLASLt` (`cr-413`), or fall through to `conv1d_f32` below.
                        if let Some(conv_ops) = cuda.conv_vae_ops() {
                            let (min_col, min_out) =
                                crate::cuda_ffi::conv2d_im2col_min_scratch_bytes(
                                    n,
                                    c_in,
                                    c_out,
                                    1,
                                    self.config.kernel,
                                    l_out,
                                )?;
                            cuda.with_conv2d_scratch(
                                min_col,
                                min_out,
                                ctx.is_capturing(),
                                |im2col, conv_out| {
                                    conv_ops.conv2d_bf16_im2col(
                                        cuda.cublas(),
                                        x_va,
                                        w_va,
                                        bias_va,
                                        out_va,
                                        n,
                                        c_in,
                                        1,
                                        l_in,
                                        c_out,
                                        1,
                                        self.config.kernel,
                                        0,
                                        pad_left,
                                        1,
                                        self.config.stride,
                                        im2col,
                                        conv_out,
                                        cuda.cublas_workspace(),
                                        cuda.compute_stream(),
                                    )
                                },
                            )?;
                            return out_4d.view([n, c_out, l_out]);
                        }
                    }
                    Err(err) => return Err(err),
                }
            }
            if self.config.dtype == DType::Bf16 {
                // Grouped / dilated / asymmetric BF16 Conv1d (e.g. LatentResizer3D depthwise
                // TemporalConv): cast to FP32 inside a scratch scope, run `conv1d_f32`, cast back.
                let to_i32 = |v: usize, label: &str| -> Result<i32> {
                    i32::try_from(v).map_err(|_| {
                        Error::Config(format!(
                            "CUDA BF16 Conv1d {:?} {label}={v} exceeds i32::MAX",
                            self.weight.key
                        ))
                    })
                };
                let n_i = to_i32(n, "batch")?;
                let cin_i = to_i32(c_in, "c_in")?;
                let lin_i = to_i32(l_in, "l_in")?;
                let cout_i = to_i32(c_out, "c_out")?;
                let k_i = to_i32(self.config.kernel, "kernel")?;
                let st_i = to_i32(self.config.stride, "stride")?;
                let pl_i = to_i32(pad_left, "pad_left")?;
                let pr_i = to_i32(pad_right, "pad_right")?;
                let dil_i = to_i32(self.config.dilation, "dilation")?;
                let grp_i = to_i32(self.config.groups, "groups")?;
                let mode_i = self.config.pad_mode.to_c_code();
                return ctx.scoped_out([n, c_out, l_out], DType::Bf16, |s, out| {
                    if out.numel() == 0 {
                        return Ok(());
                    }
                    let x_f32 = to_dtype(s, &contiguous(s, x)?, DType::F32)?;
                    let w_f32 = if self.weight.dtype == DType::F32 {
                        contiguous(s, self.weight.as_tensor())?
                    } else {
                        to_dtype(s, self.weight.as_tensor(), DType::F32)?
                    };
                    let b_f32 = match &self.bias {
                        Some(b) if b.dtype == DType::F32 => Some(contiguous(s, b.as_tensor())?),
                        Some(b) => Some(to_dtype(s, b.as_tensor(), DType::F32)?),
                        None => None,
                    };
                    let y_f32 = s.alloc([n, c_out, l_out], DType::F32)?;
                    let cuda = s.engine().cuda_inner()?;
                    let bias_va = match &b_f32 {
                        Some(bt) => Some(cuda.resolve_va(bt)?),
                        None => None,
                    };
                    cuda.ops().conv1d_f32(
                        cuda.resolve_va(&x_f32)?,
                        cuda.resolve_va(&w_f32)?,
                        bias_va,
                        cuda.resolve_va(&y_f32)?,
                        n_i,
                        cin_i,
                        lin_i,
                        cout_i,
                        k_i,
                        st_i,
                        pl_i,
                        pr_i,
                        dil_i,
                        grp_i,
                        mode_i,
                        cuda.compute_stream(),
                    )?;
                    let y_bf16 = to_dtype(s, &y_f32, DType::Bf16)?;
                    copy_into(s, &y_bf16, out)
                });
            }
            return Err(Error::Unsupported(format!(
                "CUDA Conv1d does not support dtype={} groups={} dilation={} pad_mode={:?} pad=({pad_left},{pad_right})",
                self.config.dtype, self.config.groups, self.config.dilation, self.config.pad_mode
            )));
        }

        let x_c = contiguous(ctx, x)?;
        let out = ctx.alloc([n, c_out, l_out], x_c.dtype())?;
        if ctx.record_dry_run_op("conv1d", &[&x_c], &[&out], None) { return Ok(out); }
        let x_vals = ctx.engine().read_tensor_f32_cpu(&x_c)?;
        let w_vals = ctx.engine().read_weight_f32_cpu(&self.weight)?;
        let b_vals = match &self.bias {
            Some(b) => Some(ctx.engine().read_weight_f32_cpu(b)?),
            None => None,
        };
        let cfg = self.config;
        let cin_g = c_in / cfg.groups;
        let cout_g = c_out / cfg.groups;
        let mut y = vec![0.0f32; n * c_out * l_out];
        for bi in 0..n {
            for g in 0..cfg.groups {
                for oc_l in 0..cout_g {
                    let oc = g * cout_g + oc_l;
                    let bias_v = b_vals.as_ref().map_or(0.0f64, |b| f64::from(b[oc]));
                    for ox in 0..l_out {
                        let mut acc = bias_v;
                        for ic_l in 0..cin_g {
                            let ic = g * cin_g + ic_l;
                            for k in 0..cfg.kernel {
                                let ix_s = (ox * cfg.stride + k * cfg.dilation) as isize
                                    - pad_left as isize;
                                let ix = match cfg.pad_mode {
                                    PadMode1d::Zero => {
                                        if ix_s < 0 || ix_s >= l_in as isize {
                                            continue;
                                        }
                                        ix_s as usize
                                    }
                                    PadMode1d::Replicate => {
                                        ix_s.clamp(0, (l_in - 1) as isize) as usize
                                    }
                                    PadMode1d::Reflect => {
                                        if ix_s < 0 {
                                            (-ix_s) as usize
                                        } else if ix_s >= l_in as isize {
                                            (2 * (l_in as isize - 1) - ix_s) as usize
                                        } else {
                                            ix_s as usize
                                        }
                                    }
                                };
                                let x_idx = (bi * c_in + ic) * l_in + ix;
                                let w_idx = (oc * cin_g + ic_l) * cfg.kernel + k;
                                acc += f64::from(x_vals[x_idx]) * f64::from(w_vals[w_idx]);
                            }
                        }
                        y[(bi * c_out + oc) * l_out + ox] = acc as f32;
                    }
                }
            }
        }
        ctx.engine().write_tensor_f32_cpu(&out, &y)?;
        Ok(out)
    }
}

/// 1D Transposed Convolution configuration (strict-FP32 capable for Audio VAE / LTX vocoder).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ConvTranspose1dConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub kernel: usize,
    pub stride: usize,
    pub padding: usize,
    pub output_padding: usize,
    pub dilation: usize,
    pub groups: usize,
    pub bias: bool,
    pub dtype: DType,
}

impl ConvTranspose1dConfig {
    pub fn new(in_channels: usize, out_channels: usize, kernel: usize) -> Self {
        Self {
            in_channels,
            out_channels,
            kernel,
            stride: 1,
            padding: 0,
            output_padding: 0,
            dilation: 1,
            groups: 1,
            bias: true,
            dtype: DType::F32,
        }
    }

    pub fn with_stride(mut self, stride: usize) -> Self {
        self.stride = stride;
        self
    }

    pub fn with_padding(mut self, padding: usize) -> Self {
        self.padding = padding;
        self
    }

    pub fn with_output_padding(mut self, output_padding: usize) -> Self {
        self.output_padding = output_padding;
        self
    }

    pub fn with_dilation(mut self, dilation: usize) -> Self {
        self.dilation = dilation;
        self
    }

    pub fn with_groups(mut self, groups: usize) -> Self {
        self.groups = groups;
        self
    }

    pub fn with_bias(mut self, bias: bool) -> Self {
        self.bias = bias;
        self
    }

    pub fn with_dtype(mut self, dtype: DType) -> Self {
        self.dtype = dtype;
        self
    }
}

/// 1D Transposed Convolution (`[N, C_in, L] -> [N, C_out, L_out]`), weight shape
/// `[in_channels, out_channels / groups, kernel]`, strict-FP32 capable.
#[derive(Debug, Clone)]
pub struct ConvTranspose1d {
    pub weight: WeightTensor,
    pub bias: Option<WeightTensor>,
    pub config: ConvTranspose1dConfig,
    pub lora_target: String,
}

impl ConvTranspose1d {
    pub fn output_len(&self, l_in: usize) -> Result<usize> {
        let cfg = self.config;
        if l_in == 0 || cfg.stride == 0 {
            return Err(Error::Config(format!(
                "ConvTranspose1d {:?}: invalid l_in={l_in}, stride={}",
                self.weight.key, cfg.stride
            )));
        }
        let term = (l_in - 1) * cfg.stride + cfg.dilation * (cfg.kernel.saturating_sub(1))
            + cfg.output_padding
            + 1;
        let sub = 2 * cfg.padding;
        if term <= sub {
            return Err(Error::Config(format!(
                "ConvTranspose1d {:?}: padding {} too large for l_in={l_in}",
                self.weight.key, cfg.padding
            )));
        }
        Ok(term - sub)
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        x.validate_live()?;
        if x.ndim() != 3 {
            return Err(Error::Config(format!(
                "ConvTranspose1d {:?} expects 3D [N, C_in, L], got {:?}",
                self.weight.key,
                x.shape()
            )));
        }
        if x.dtype() != self.config.dtype {
            return Err(Error::Config(format!(
                "ConvTranspose1d {:?} strict dtype check failed: input is {}, expected {}",
                self.weight.key,
                x.dtype(),
                self.config.dtype
            )));
        }
        let (n, c_in, l_in) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
        if c_in != self.config.in_channels {
            return Err(Error::Config(format!(
                "ConvTranspose1d {:?} input channels {c_in} != configured {}",
                self.weight.key, self.config.in_channels
            )));
        }
        let l_out = self.output_len(l_in)?;
        let c_out = self.config.out_channels;
        let _verify = ctx.enter_verified_op_bytes("conv_transpose1d", (n * c_out * l_out * x.dtype().byte_size()) as u64, false);

        #[cfg(feature = "cuda")]
        if ctx.engine().is_cuda() {
            if self.config.dtype == DType::F32 {
                if self.weight.dtype != DType::F32 {
                    return Err(Error::Config(format!(
                        "CUDA strict-F32 ConvTranspose1d {:?} requires F32 weight (got {})",
                        self.weight.key, self.weight.dtype
                    )));
                }
                if let Some(ref b) = self.bias
                    && b.dtype != DType::F32
                {
                    return Err(Error::Config(format!(
                        "CUDA strict-F32 ConvTranspose1d {:?} requires F32 bias (got {})",
                        self.weight.key, b.dtype
                    )));
                }
                let x_c = contiguous(ctx, x)?;
                let out = ctx.alloc([n, c_out, l_out], DType::F32)?;
                if out.numel() == 0 {
                    return Ok(out);
                }
                let to_i32 = |v: usize, label: &str| -> Result<i32> {
                    i32::try_from(v).map_err(|_| {
                        Error::Config(format!(
                            "CUDA strict-F32 ConvTranspose1d {:?} {label}={v} exceeds i32::MAX",
                            self.weight.key
                        ))
                    })
                };
                let cuda = ctx.engine().cuda_inner()?;
                let bias_va = match &self.bias {
                    Some(b) => Some(cuda.resolve_va(b.as_tensor())?),
                    None => None,
                };
                let groups = self.config.groups;
                let cin_g = c_in / groups;
                let cout_g = c_out / groups;
                let col_elems = l_in
                    .saturating_mul(cout_g)
                    .saturating_mul(self.config.kernel);
                if cuda.ops().has_conv_transpose1d_gemm_helpers()
                    && cin_g >= 4
                    && col_elems <= 16 * 1024 * 1024
                {
                    // Strict IEEE `cuBLASLt` SGEMM (`x_t[L_in, C_in_g] @ W_g[C_in_g, C_out_g * K]`)
                    // followed by atomic-free deterministic gather `col2im_1d_f32` + fused bias.
                    let cin_i = to_i32(c_in, "c_in")?;
                    let lin_i = to_i32(l_in, "l_in")?;
                    let cout_i = to_i32(c_out, "c_out")?;
                    let lout_i = to_i32(l_out, "l_out")?;
                    let cin_g_i = to_i32(cin_g, "cin_g")?;
                    let cout_g_i = to_i32(cout_g, "cout_g")?;
                    let k_i = to_i32(self.config.kernel, "kernel")?;
                    let st_i = to_i32(self.config.stride, "stride")?;
                    let pad_i = to_i32(self.config.padding, "padding")?;
                    let dil_i = to_i32(self.config.dilation, "dilation")?;
                    let n_cols = cout_g * self.config.kernel;
                    let w_group_bytes = (cin_g * n_cols * 4) as u64;
                    ctx.scope(|s| {
                        let x_t_buf = s.alloc([l_in, cin_g], DType::F32)?;
                        let col_buf = s.alloc([l_in, n_cols], DType::F32)?;
                        // Resolve VAs strictly AFTER all `s.alloc` calls!
                        let x_va = cuda.resolve_va(&x_c)?;
                        let w_va = cuda.resolve_va(self.weight.as_tensor())?;
                        let out_va = cuda.resolve_va(&out)?;
                        let x_t_va = cuda.resolve_va(&x_t_buf)?;
                        let col_va = cuda.resolve_va(&col_buf)?;
                        for bi in 0..n {
                            let bi_i = to_i32(bi, "batch_idx")?;
                            for g in 0..groups {
                                let c_in_start_i = to_i32(g * cin_g, "c_in_start")?;
                                let c_out_start_i = to_i32(g * cout_g, "c_out_start")?;
                                let w_g_va = w_va + (g as u64) * w_group_bytes;
                                cuda.ops().transpose_pack_1d_f32(
                                    x_va,
                                    x_t_va,
                                    cin_i,
                                    lin_i,
                                    bi_i,
                                    c_in_start_i,
                                    cin_g_i,
                                    cuda.compute_stream(),
                                )?;
                                cuda.cublas().matmul_nn_f32(
                                    x_t_va,
                                    w_g_va,
                                    col_va,
                                    l_in,
                                    n_cols,
                                    cin_g,
                                    cuda.cublas_workspace(),
                                    cuda.compute_stream(),
                                )?;
                                cuda.ops().col2im_1d_f32(
                                    col_va,
                                    bias_va,
                                    out_va,
                                    cout_i,
                                    lin_i,
                                    lout_i,
                                    bi_i,
                                    c_out_start_i,
                                    cout_g_i,
                                    k_i,
                                    st_i,
                                    pad_i,
                                    dil_i,
                                    cuda.compute_stream(),
                                )?;
                            }
                        }
                        Ok(())
                    })?;
                    return Ok(out);
                }
                cuda.ops().conv_transpose1d_f32(
                    cuda.resolve_va(&x_c)?,
                    cuda.resolve_va(self.weight.as_tensor())?,
                    bias_va,
                    cuda.resolve_va(&out)?,
                    to_i32(n, "batch")?,
                    to_i32(c_in, "c_in")?,
                    to_i32(l_in, "l_in")?,
                    to_i32(c_out, "c_out")?,
                    to_i32(self.config.kernel, "kernel")?,
                    to_i32(self.config.stride, "stride")?,
                    to_i32(self.config.padding, "padding")?,
                    to_i32(self.config.output_padding, "output_padding")?,
                    to_i32(self.config.dilation, "dilation")?,
                    to_i32(self.config.groups, "groups")?,
                    cuda.compute_stream(),
                )?;
                return Ok(out);
            }
            return Err(Error::Unsupported(format!(
                "CUDA ConvTranspose1d requires strict F32 (got {}; never silently downcasts FP32 to BF16)",
                self.config.dtype
            )));
        }

        let x_c = contiguous(ctx, x)?;
        let out = ctx.alloc([n, c_out, l_out], x_c.dtype())?;
        if ctx.record_dry_run_op("conv_transpose1d", &[&x_c], &[&out], None) { return Ok(out); }
        let x_vals = ctx.engine().read_tensor_f32_cpu(&x_c)?;
        let w_vals = ctx.engine().read_weight_f32_cpu(&self.weight)?;
        let b_vals = match &self.bias {
            Some(b) => Some(ctx.engine().read_weight_f32_cpu(b)?),
            None => None,
        };
        let cfg = self.config;
        let cin_g = c_in / cfg.groups;
        let cout_g = c_out / cfg.groups;
        let mut y = vec![0.0f64; n * c_out * l_out];
        if let Some(ref b) = b_vals {
            for bi in 0..n {
                for oc in 0..c_out {
                    let bv = f64::from(b[oc]);
                    for ox in 0..l_out {
                        y[(bi * c_out + oc) * l_out + ox] = bv;
                    }
                }
            }
        }
        for bi in 0..n {
            for g in 0..cfg.groups {
                for ic_l in 0..cin_g {
                    let ic = g * cin_g + ic_l;
                    for ix in 0..l_in {
                        let xv = f64::from(x_vals[(bi * c_in + ic) * l_in + ix]);
                        for oc_l in 0..cout_g {
                            let oc = g * cout_g + oc_l;
                            for k in 0..cfg.kernel {
                                let ox_s = (ix * cfg.stride + k * cfg.dilation) as isize
                                    - cfg.padding as isize;
                                if ox_s < 0 || ox_s >= l_out as isize {
                                    continue;
                                }
                                let ox = ox_s as usize;
                                let w_idx = (ic * cout_g + oc_l) * cfg.kernel + k;
                                y[(bi * c_out + oc) * l_out + ox] += xv * f64::from(w_vals[w_idx]);
                            }
                        }
                    }
                }
            }
        }
        let y_f32: Vec<f32> = y.into_iter().map(|v| v as f32).collect();
        ctx.engine().write_tensor_f32_cpu(&out, &y_f32)?;
        Ok(out)
    }
}

/// Validate bound `conv8_3d` `"weight"` (`I8`, `c_out * trs * c_in` B) and `"scale"` (`F32`,
/// either `[c_out]` per-channel or `[c_out, trs]` per-tap) parts. Returns `Ok(ws_tap)`.
#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
fn validate_conv8_weight_parts(
    key: &str,
    c_out: usize,
    trs: usize,
    c_in: usize,
    w_dtype: &str,
    w_len: u64,
    s_dtype: &str,
    s_shape: &[u64],
    s_len: u64,
) -> Result<bool> {
    if !w_dtype.eq_ignore_ascii_case("i8") {
        return Err(Error::Weights(format!(
            "CUDA Conv3d {key:?} conv8_3d requires I8 weight part, got {w_dtype:?}"
        )));
    }
    let expected_w_len = (c_out as u64)
        .checked_mul(trs as u64)
        .and_then(|v| v.checked_mul(c_in as u64))
        .ok_or_else(|| Error::Config(format!("Conv3d {key:?} conv8_3d weight size overflow")))?;
    if w_len != expected_w_len {
        return Err(Error::Weights(format!(
            "CUDA Conv3d {key:?} conv8_3d weight byte length {w_len} != expected {expected_w_len}"
        )));
    }
    if !s_dtype.eq_ignore_ascii_case("f32") {
        return Err(Error::Weights(format!(
            "CUDA Conv3d {key:?} conv8_3d requires F32 scale part, got {s_dtype:?}"
        )));
    }
    let scale_numel = s_shape
        .iter()
        .try_fold(1u64, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| Error::Weights(format!("Conv3d {key:?} conv8_3d scale shape overflow")))?;
    let per_tap = (c_out as u64)
        .checked_mul(trs as u64)
        .ok_or_else(|| Error::Config(format!("Conv3d {key:?} conv8_3d scale size overflow")))?;
    let ws_tap = if trs > 1 && scale_numel == per_tap {
        true
    } else if scale_numel == c_out as u64 {
        false
    } else {
        return Err(Error::Weights(format!(
            "CUDA Conv3d {key:?} conv8_3d scale shape {s_shape:?} (numel={scale_numel}) must be [{c_out}] or [{c_out}, {trs}]"
        )));
    };
    if s_len != scale_numel * 4 {
        return Err(Error::Weights(format!(
            "CUDA Conv3d {key:?} conv8_3d scale byte length {s_len} != expected {}",
            scale_numel * 4
        )));
    }
    Ok(ws_tap)
}

/// Whether `(pt_l, pt_r)` temporal padding is directly supported by `conv8.cuh`
/// (which indexes strictly via left-padding `pt` and explicit output extent `Z`, supporting both
/// symmetric `(pt, pt)` and causal left-only `(pt_l, 0)` padding).
#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
#[inline]
pub(crate) const fn conv8_temporal_padding_supported(pt_l: usize, pt_r: usize) -> bool {
    pt_l == pt_r || pt_r == 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::QuantLane;
    use crate::v1::weights::WeightLoader;

    /// Reference CPU temporal-unrolled 3D convolution executing the exact same tap schedule
    /// (`plan_temporal_unroll_taps`), `[N, T, C, H, W]` permutation, 2D per-tap convolution,
    /// FP32 accumulation, and single bias addition as the CUDA Tensor Core path.
    #[allow(clippy::too_many_arguments)]
    fn conv3d_temporal_unroll_cpu_ref(
        x_ncthw: &[f32],
        w_oc_ic_kt_kh_kw: &[f32],
        bias: Option<&[f32]>,
        n: usize,
        c_in: usize,
        t_in: usize,
        h_in: usize,
        w_in: usize,
        c_out: usize,
        kernel: (usize, usize, usize),
        stride: (usize, usize, usize),
        padding: CausalPad3d,
    ) -> Vec<f32> {
        let (kt, kh, kw) = kernel;
        let (st, sh, sw) = stride;
        let (pt_l, pt_r, ph, pw) = match padding {
            CausalPad3d::Symmetric {
                pad_t,
                pad_h,
                pad_w,
            } => (pad_t, pad_t, pad_h, pad_w),
            CausalPad3d::Causal {
                pad_t_left,
                pad_h,
                pad_w,
            } => (pad_t_left, 0, pad_h, pad_w),
        };
        let t_out = (t_in + pt_l + pt_r - kt) / st + 1;
        let h_out = (h_in + 2 * ph - kh) / sh + 1;
        let w_out = (w_in + 2 * pw - kw) / sw + 1;

        // Permute x: [N, C_in, T_in, H_in, W_in] -> [N, T_in, C_in, H_in, W_in].
        let mut x_ntchw = vec![0.0f32; n * t_in * c_in * h_in * w_in];
        for bi in 0..n {
            for ci in 0..c_in {
                for ti in 0..t_in {
                    for hi in 0..h_in {
                        for wi in 0..w_in {
                            let src = ((((bi * c_in + ci) * t_in + ti) * h_in + hi) * w_in) + wi;
                            let dst = ((((bi * t_in + ti) * c_in + ci) * h_in + hi) * w_in) + wi;
                            x_ntchw[dst] = x_ncthw[src];
                        }
                    }
                }
            }
        }

        // Permute w: [C_out, C_in, kt, kh, kw] -> [kt, C_out, C_in, kh, kw].
        let mut w_kt = vec![0.0f32; kt * c_out * c_in * kh * kw];
        for oc in 0..c_out {
            for ic in 0..c_in {
                for dt in 0..kt {
                    for dy in 0..kh {
                        for dx in 0..kw {
                            let src = (((oc * c_in + ic) * kt + dt) * kh + dy) * kw + dx;
                            let dst = (((dt * c_out + oc) * c_in + ic) * kh + dy) * kw + dx;
                            w_kt[dst] = w_oc_ic_kt_kh_kw[src];
                        }
                    }
                }
            }
        }

        let taps = plan_temporal_unroll_taps(t_in, t_out, kt, st, pt_l);
        let mut acc_ntchw = vec![0.0f64; n * t_out * c_out * h_out * w_out];

        for tap in taps {
            let w_tap_base = tap.dt * c_out * c_in * kh * kw;
            for bi in 0..n {
                for k in 0..tap.count {
                    let it = tap.it_start + k * st;
                    let ot = tap.ot_start + k;
                    for oc in 0..c_out {
                        for oh in 0..h_out {
                            for ow in 0..w_out {
                                let mut sum = 0.0f64;
                                for ic in 0..c_in {
                                    for dy in 0..kh {
                                        let iy_s = (oh * sh + dy) as isize - ph as isize;
                                        if iy_s < 0 || iy_s >= h_in as isize {
                                            continue;
                                        }
                                        let iy = iy_s as usize;
                                        for dx in 0..kw {
                                            let ix_s = (ow * sw + dx) as isize - pw as isize;
                                            if ix_s < 0 || ix_s >= w_in as isize {
                                                continue;
                                            }
                                            let ix = ix_s as usize;
                                            let xi = ((((bi * t_in + it) * c_in + ic) * h_in + iy)
                                                * w_in)
                                                + ix;
                                            let wi =
                                                w_tap_base + ((oc * c_in + ic) * kh + dy) * kw + dx;
                                            sum += f64::from(x_ntchw[xi]) * f64::from(w_kt[wi]);
                                        }
                                    }
                                }
                                let dst =
                                    ((((bi * t_out + ot) * c_out + oc) * h_out + oh) * w_out) + ow;
                                acc_ntchw[dst] += sum;
                            }
                        }
                    }
                }
            }
        }

        // Add bias once across all N * T_out frames and permute back to [N, C_out, T_out, H_out, W_out].
        let mut out_ncthw = vec![0.0f32; n * c_out * t_out * h_out * w_out];
        for bi in 0..n {
            for ot in 0..t_out {
                for oc in 0..c_out {
                    let b_val = bias.map_or(0.0f64, |b| f64::from(b[oc]));
                    for oh in 0..h_out {
                        for ow in 0..w_out {
                            let src =
                                ((((bi * t_out + ot) * c_out + oc) * h_out + oh) * w_out) + ow;
                            let dst =
                                ((((bi * c_out + oc) * t_out + ot) * h_out + oh) * w_out) + ow;
                            out_ncthw[dst] = (acc_ntchw[src] + b_val) as f32;
                        }
                    }
                }
            }
        }
        out_ncthw
    }

    #[test]
    fn conv3d_temporal_unroll_matches_direct_3d_across_all_modes() {
        struct Case {
            name: &'static str,
            n: usize,
            c_in: usize,
            c_out: usize,
            t_in: usize,
            h_in: usize,
            w_in: usize,
            kernel: (usize, usize, usize),
            stride: (usize, usize, usize),
            padding: CausalPad3d,
            with_bias: bool,
        }

        let cases = [
            Case {
                name: "symmetric_3x3x3_n1",
                n: 1,
                c_in: 3,
                c_out: 4,
                t_in: 5,
                h_in: 4,
                w_in: 5,
                kernel: (3, 3, 3),
                stride: (1, 1, 1),
                padding: CausalPad3d::Symmetric {
                    pad_t: 1,
                    pad_h: 1,
                    pad_w: 1,
                },
                with_bias: true,
            },
            Case {
                name: "causal_3x3x3_n1",
                n: 1,
                c_in: 3,
                c_out: 4,
                t_in: 5,
                h_in: 4,
                w_in: 4,
                kernel: (3, 3, 3),
                stride: (1, 1, 1),
                padding: CausalPad3d::Causal {
                    pad_t_left: 2,
                    pad_h: 1,
                    pad_w: 1,
                },
                with_bias: true,
            },
            Case {
                name: "causal_strided_t2_pad2_n2",
                n: 2,
                c_in: 2,
                c_out: 3,
                t_in: 6,
                h_in: 6,
                w_in: 6,
                kernel: (3, 3, 3),
                stride: (2, 2, 2),
                padding: CausalPad3d::Causal {
                    pad_t_left: 2,
                    pad_h: 1,
                    pad_w: 1,
                },
                with_bias: true,
            },
            Case {
                name: "prepadded_strided_t2_pad0_h3_downsample_n2",
                n: 2,
                c_in: 3,
                c_out: 3,
                t_in: 9,
                h_in: 7,
                w_in: 7,
                kernel: (3, 3, 3),
                stride: (2, 2, 2),
                padding: CausalPad3d::Symmetric {
                    pad_t: 0,
                    pad_h: 0,
                    pad_w: 0,
                },
                with_bias: true,
            },
            Case {
                name: "kt1_1x3x3_n2_no_bias",
                n: 2,
                c_in: 3,
                c_out: 5,
                t_in: 4,
                h_in: 5,
                w_in: 4,
                kernel: (1, 3, 3),
                stride: (1, 1, 1),
                padding: CausalPad3d::Symmetric {
                    pad_t: 0,
                    pad_h: 1,
                    pad_w: 1,
                },
                with_bias: false,
            },
            Case {
                name: "kt1_1x1x1_n1_t1",
                n: 1,
                c_in: 4,
                c_out: 3,
                t_in: 1,
                h_in: 4,
                w_in: 4,
                kernel: (1, 1, 1),
                stride: (1, 1, 1),
                padding: CausalPad3d::Symmetric {
                    pad_t: 0,
                    pad_h: 0,
                    pad_w: 0,
                },
                with_bias: true,
            },
            Case {
                name: "edge_t_in_1_causal_3x3x3",
                n: 1,
                c_in: 3,
                c_out: 4,
                t_in: 1,
                h_in: 4,
                w_in: 4,
                kernel: (3, 3, 3),
                stride: (1, 1, 1),
                padding: CausalPad3d::Causal {
                    pad_t_left: 2,
                    pad_h: 1,
                    pad_w: 1,
                },
                with_bias: true,
            },
            Case {
                name: "edge_t_in_1_symmetric_3x3x3_n2",
                n: 2,
                c_in: 2,
                c_out: 3,
                t_in: 1,
                h_in: 5,
                w_in: 5,
                kernel: (3, 3, 3),
                stride: (1, 2, 1),
                padding: CausalPad3d::Symmetric {
                    pad_t: 1,
                    pad_h: 1,
                    pad_w: 0,
                },
                with_bias: true,
            },
        ];

        for (idx, c) in cases.iter().enumerate() {
            let mut cfg = match c.padding {
                CausalPad3d::Symmetric {
                    pad_t,
                    pad_h,
                    pad_w,
                } => Conv3dConfig::symmetric(c.c_in, c.c_out, c.kernel, (pad_t, pad_h, pad_w)),
                CausalPad3d::Causal {
                    pad_t_left,
                    pad_h,
                    pad_w,
                } => Conv3dConfig::causal(c.c_in, c.c_out, c.kernel, pad_t_left, pad_h, pad_w),
            }
            .with_stride(c.stride);
            cfg.bias = c.with_bias;

            let loader = WeightLoader::synthetic(QuantLane::Bf16, 700 + idx as u64);
            let conv = loader.conv3d_dtype("test_conv3d", cfg, DType::F32).unwrap();
            let ctx = StepCtx::new(16 * 1024 * 1024);

            let x_numel = c.n * c.c_in * c.t_in * c.h_in * c.w_in;
            let x_vals: Vec<f32> = (0..x_numel)
                .map(|i| 0.13 * (((i * 17 + idx * 5) % 23) as f32 - 11.0))
                .collect();
            let x = ctx
                .from_host_f32(&x_vals, [c.n, c.c_in, c.t_in, c.h_in, c.w_in])
                .unwrap();

            let direct = conv.forward(&ctx, &x).unwrap();
            let direct_vals = ctx.to_host_f32(&direct).unwrap();

            let w_vals = ctx.engine().read_weight_f32_cpu(&conv.weight).unwrap();
            let b_vals = conv
                .bias
                .as_ref()
                .map(|b| ctx.engine().read_weight_f32_cpu(b).unwrap());
            let unrolled_vals = conv3d_temporal_unroll_cpu_ref(
                &x_vals,
                &w_vals,
                b_vals.as_deref(),
                c.n,
                c.c_in,
                c.t_in,
                c.h_in,
                c.w_in,
                c.c_out,
                c.kernel,
                c.stride,
                c.padding,
            );

            assert_eq!(
                direct_vals.len(),
                unrolled_vals.len(),
                "case {}: output length mismatch",
                c.name
            );
            let max_err = direct_vals
                .iter()
                .zip(unrolled_vals.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-5,
                "case {}: temporal-unrolled Conv3d diverged from direct 3D (max_err={max_err})",
                c.name
            );
        }
    }

    #[test]
    fn conv3d_temporal_unroll_tap_planner_and_chunk_sizing_invariants() {
        // Causal T_in=1, kt=3, pt_l=2 -> only dt=2 is active, mapping ot=0 <- it=0.
        assert_eq!(
            plan_temporal_unroll_taps(1, 1, 3, 1, 2),
            vec![TemporalTapSlice {
                dt: 2,
                ot_start: 0,
                it_start: 0,
                count: 1,
            }]
        );
        // Symmetric T_in=5, kt=3, pt_l=1, st=1 -> 3 taps covering (1..5), (0..5), (0..4).
        assert_eq!(
            plan_temporal_unroll_taps(5, 5, 3, 1, 1),
            vec![
                TemporalTapSlice {
                    dt: 0,
                    ot_start: 1,
                    it_start: 0,
                    count: 4,
                },
                TemporalTapSlice {
                    dt: 1,
                    ot_start: 0,
                    it_start: 0,
                    count: 5,
                },
                TemporalTapSlice {
                    dt: 2,
                    ot_start: 0,
                    it_start: 1,
                    count: 4,
                },
            ]
        );
        // Chunk sizing always >= 1 and respects 192 MiB cuDNN NHWC auto-scratch budget.
        assert_eq!(max_temporal_unroll_chunk_frames(0, 0, 0), 1);
        assert_eq!(
            max_temporal_unroll_chunk_frames(15 * 1024 * 1024, 15 * 1024 * 1024, 12 * 1024 * 1024),
            6
        );
        assert_eq!(
            max_temporal_unroll_chunk_frames(300 * 1024 * 1024, 300 * 1024 * 1024, 0),
            1
        );
    }

    #[test]
    fn conv8_supports_symmetric_and_causal_left_only_temporal_padding() {
        // Symmetric temporal padding (pt_l == pt_r)
        assert!(conv8_temporal_padding_supported(0, 0));
        assert!(conv8_temporal_padding_supported(1, 1));
        assert!(conv8_temporal_padding_supported(2, 2));
        // Causal left-only temporal padding (pt_l > 0, pt_r == 0)
        assert!(conv8_temporal_padding_supported(1, 0));
        assert!(conv8_temporal_padding_supported(2, 0));
        assert!(conv8_temporal_padding_supported(4, 0));
        // Asymmetric right-padded shapes remain rejected
        assert!(!conv8_temporal_padding_supported(0, 1));
        assert!(!conv8_temporal_padding_supported(2, 1));

        // Weight/scale part validation: per-channel [c_out] and per-tap [c_out, trs] F32 scales.
        assert!(
            !validate_conv8_weight_parts(
                "conv",
                64,
                27,
                256,
                "I8",
                64 * 27 * 256,
                "F32",
                &[64],
                64 * 4,
            )
            .unwrap()
        );
        assert!(
            validate_conv8_weight_parts(
                "conv",
                64,
                27,
                256,
                "i8",
                64 * 27 * 256,
                "f32",
                &[64, 27],
                64 * 27 * 4,
            )
            .unwrap()
        );
        assert!(
            validate_conv8_weight_parts(
                "conv",
                64,
                27,
                256,
                "BF16",
                64 * 27 * 256 * 2,
                "F32",
                &[64],
                64 * 4,
            )
            .is_err()
        );
        assert!(
            validate_conv8_weight_parts(
                "conv",
                64,
                27,
                256,
                "I8",
                64 * 27 * 256,
                "BF16",
                &[64],
                64 * 2,
            )
            .is_err()
        );
    }
}
