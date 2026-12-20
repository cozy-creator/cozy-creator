//! Modulated Deformable 2D Convolution (`DCNv2` / `deform_conv2d`) and `ASPPDeformable`.
//!
//! Exact port of `DeformableConv2d`, `_ASPPModuleDeformable`, and `ASPPDeformable` from
//! `packages/birefnet/birefnet/upstream/birefnet.py` and `torchvision.ops.deform_conv2d`.

use strassen::ctx::StepCtx;
use strassen::nn::{self, Conv2dConfig};
use strassen::tensor::Tensor;
use strassen::weights::WeightLoader;
use strassen::{Error, Result};

use crate::swin::{
    BATCH_NORM_EPS, BatchNorm2d, adaptive_avg_pool2d_1x1, apply_relu, bilinear_interpolate_nchw,
    load_conv2d_bf16, upload_with_dtype,
};

/// Geometry configuration for [`deform_conv2d`] / [`deform_conv2d_host`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeformConv2dConfig {
    pub stride: (usize, usize),
    pub padding: (usize, usize),
    pub dilation: (usize, usize),
    pub groups: usize,
}

impl Default for DeformConv2dConfig {
    fn default() -> Self {
        Self {
            stride: (1, 1),
            padding: (0, 0),
            dilation: (1, 1),
            groups: 1,
        }
    }
}

impl DeformConv2dConfig {
    pub fn with_stride(mut self, stride: (usize, usize)) -> Self {
        self.stride = stride;
        self
    }

    pub fn with_padding(mut self, padding: (usize, usize)) -> Self {
        self.padding = padding;
        self
    }

    pub fn with_dilation(mut self, dilation: (usize, usize)) -> Self {
        self.dilation = dilation;
        self
    }

    pub fn with_groups(mut self, groups: usize) -> Self {
        self.groups = groups;
        self
    }
}

fn checked_prod(dims: &[usize], label: &str) -> Result<usize> {
    dims.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d)
            .ok_or_else(|| Error::Config(format!("{label}: size overflow for dims {dims:?}")))
    })
}

/// Bilinear sample at floating coordinate `(h, w)` inside a `[height, width]` plane with zero
/// out-of-bounds semantics matching `torchvision::ops::deformable_im2col_bilinear`.
#[inline]
fn bilinear_sample_zero_oob(plane: &[f32], height: usize, width: usize, h: f64, w: f64) -> f64 {
    if !h.is_finite() || !w.is_finite() {
        return 0.0;
    }
    let hf = height as f64;
    let wf = width as f64;
    if h <= -1.0 || h >= hf || w <= -1.0 || w >= wf {
        return 0.0;
    }
    let h_low = h.floor() as isize;
    let w_low = w.floor() as isize;
    let h_high = h_low + 1;
    let w_high = w_low + 1;

    let lh = h - (h_low as f64);
    let lw = w - (w_low as f64);
    let hh = 1.0 - lh;
    let hw = 1.0 - lw;

    let hi = height as isize;
    let wi = width as isize;

    let v1 = if h_low >= 0 && w_low >= 0 && h_low < hi && w_low < wi {
        f64::from(plane[(h_low as usize) * width + (w_low as usize)])
    } else {
        0.0
    };
    let v2 = if h_low >= 0 && w_high >= 0 && h_low < hi && w_high < wi {
        f64::from(plane[(h_low as usize) * width + (w_high as usize)])
    } else {
        0.0
    };
    let v3 = if h_high >= 0 && w_low >= 0 && h_high < hi && w_low < wi {
        f64::from(plane[(h_high as usize) * width + (w_low as usize)])
    } else {
        0.0
    };
    let v4 = if h_high >= 0 && w_high >= 0 && h_high < hi && w_high < wi {
        f64::from(plane[(h_high as usize) * width + (w_high as usize)])
    } else {
        0.0
    };

    (hh * hw) * v1 + (hh * lw) * v2 + (lh * hw) * v3 + (lh * lw) * v4
}

/// Pure-Rust host implementation of `torchvision.ops.deform_conv2d` (`DCNv2`).
///
/// - `input`: `[B, C_in, H_in, W_in]`
/// - `offset`: `[B, 2 * offset_groups * kH * kW, H_out, W_out]` (interleaved `(dy, dx)` per kernel tap)
/// - `weight`: `[C_out, C_in / groups, kH, kW]`
/// - `bias`: optional `[C_out]`
/// - `mask`: optional modulation `[B, offset_groups * kH * kW, H_out, W_out]`
#[allow(clippy::too_many_arguments)]
pub fn deform_conv2d_host(
    input: &[f32],
    input_shape: [usize; 4],
    offset: &[f32],
    offset_shape: [usize; 4],
    weight: &[f32],
    weight_shape: [usize; 4],
    bias: Option<&[f32]>,
    mask: Option<(&[f32], [usize; 4])>,
    cfg: DeformConv2dConfig,
) -> Result<(Vec<f32>, [usize; 4])> {
    let [b, c_in, h_in, w_in] = input_shape;
    let [off_b, off_c, off_h, off_w] = offset_shape;
    let [c_out, c_in_per_group, kh, kw] = weight_shape;

    if b == 0 || c_in == 0 || h_in == 0 || w_in == 0 || c_out == 0 || kh == 0 || kw == 0 {
        return Err(Error::Config(format!(
            "deform_conv2d requires non-zero dims: input={input_shape:?}, weight={weight_shape:?}"
        )));
    }
    if cfg.stride.0 == 0 || cfg.stride.1 == 0 || cfg.dilation.0 == 0 || cfg.dilation.1 == 0 {
        return Err(Error::Config(format!(
            "deform_conv2d stride {:?} and dilation {:?} must be >= 1",
            cfg.stride, cfg.dilation
        )));
    }
    if cfg.groups == 0 || !c_in.is_multiple_of(cfg.groups) || !c_out.is_multiple_of(cfg.groups) {
        return Err(Error::Config(format!(
            "deform_conv2d groups ({}) must be >= 1 and divide c_in ({c_in}) and c_out ({c_out})",
            cfg.groups
        )));
    }
    if c_in_per_group != c_in / cfg.groups {
        return Err(Error::Config(format!(
            "deform_conv2d weight in_channels_per_group ({c_in_per_group}) != c_in/groups ({})",
            c_in / cfg.groups
        )));
    }

    let eff_kh = cfg
        .dilation
        .0
        .checked_mul(kh - 1)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| Error::Config("deform_conv2d effective kernel height overflow".into()))?;
    let eff_kw = cfg
        .dilation
        .1
        .checked_mul(kw - 1)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| Error::Config("deform_conv2d effective kernel width overflow".into()))?;
    let pad_h2 = cfg
        .padding
        .0
        .checked_mul(2)
        .and_then(|v| v.checked_add(h_in))
        .ok_or_else(|| Error::Config("deform_conv2d padded height overflow".into()))?;
    let pad_w2 = cfg
        .padding
        .1
        .checked_mul(2)
        .and_then(|v| v.checked_add(w_in))
        .ok_or_else(|| Error::Config("deform_conv2d padded width overflow".into()))?;
    if pad_h2 < eff_kh || pad_w2 < eff_kw {
        return Err(Error::Config(format!(
            "deform_conv2d kernel ({kh}x{kw}, dilation {:?}) exceeds padded input ({h_in}x{w_in}, pad {:?})",
            cfg.dilation, cfg.padding
        )));
    }
    let h_out = (pad_h2 - eff_kh) / cfg.stride.0 + 1;
    let w_out = (pad_w2 - eff_kw) / cfg.stride.1 + 1;

    let k_area = kh
        .checked_mul(kw)
        .ok_or_else(|| Error::Config("deform_conv2d kh*kw overflow".into()))?;
    let two_k = k_area
        .checked_mul(2)
        .ok_or_else(|| Error::Config("deform_conv2d 2*kh*kw overflow".into()))?;

    if off_b != b || off_h != h_out || off_w != w_out || off_c == 0 || !off_c.is_multiple_of(two_k)
    {
        return Err(Error::Config(format!(
            "deform_conv2d offset shape {offset_shape:?} incompatible with batch={b}, out=({h_out},{w_out}), kernel=({kh},{kw})"
        )));
    }
    let offset_groups = off_c / two_k;
    if !c_in.is_multiple_of(offset_groups) {
        return Err(Error::Config(format!(
            "deform_conv2d c_in ({c_in}) must be divisible by offset_groups ({offset_groups})"
        )));
    }

    let in_len = checked_prod(&input_shape, "deform_conv2d input")?;
    let off_len = checked_prod(&offset_shape, "deform_conv2d offset")?;
    let w_len = checked_prod(&weight_shape, "deform_conv2d weight")?;
    if input.len() != in_len || offset.len() != off_len || weight.len() != w_len {
        return Err(Error::Config(format!(
            "deform_conv2d buffer length mismatch: input={} (exp {in_len}), offset={} (exp {off_len}), weight={} (exp {w_len})",
            input.len(),
            offset.len(),
            weight.len()
        )));
    }

    if let Some(b_slice) = bias
        && b_slice.len() != c_out
    {
        return Err(Error::Config(format!(
            "deform_conv2d bias len {} != c_out {c_out}",
            b_slice.len()
        )));
    }
    let mask_slice = if let Some((ms, m_shape)) = mask {
        let exp_m_shape = [b, offset_groups * k_area, h_out, w_out];
        let m_len = checked_prod(&exp_m_shape, "deform_conv2d mask")?;
        if m_shape != exp_m_shape || ms.len() != m_len {
            return Err(Error::Config(format!(
                "deform_conv2d mask shape {m_shape:?} (len {}) != expected {exp_m_shape:?} (len {m_len})",
                ms.len()
            )));
        }
        Some(ms)
    } else {
        None
    };

    let out_shape = [b, c_out, h_out, w_out];
    let out_len = checked_prod(&out_shape, "deform_conv2d output")?;
    let mut out = vec![0.0f32; out_len];

    let in_hw = h_in * w_in;
    let out_hw = h_out * w_out;
    let c_out_per_group = c_out / cfg.groups;
    let c_in_per_off_group = c_in / offset_groups;

    // Pre-allocate im2col buffer for a single batch item: [c_in, k_area, out_hw].
    let col_len = checked_prod(&[c_in, k_area, out_hw], "deform_conv2d im2col")?;
    let mut col = vec![0.0f64; col_len];

    let stride_h = cfg.stride.0 as isize;
    let stride_w = cfg.stride.1 as isize;
    let pad_h = cfg.padding.0 as isize;
    let pad_w = cfg.padding.1 as isize;
    let dil_h = cfg.dilation.0 as isize;
    let dil_w = cfg.dilation.1 as isize;

    for bi in 0..b {
        let off_batch_base = bi * off_c * out_hw;
        let mask_batch_base = bi * (offset_groups * k_area) * out_hw;

        // 1. Deformable im2col for batch item `bi`.
        for ci in 0..c_in {
            let off_g = ci / c_in_per_off_group;
            let in_plane = &input[(bi * c_in + ci) * in_hw..(bi * c_in + ci + 1) * in_hw];
            let col_ci_base = ci * k_area * out_hw;

            for ky in 0..kh {
                let ky_dil = (ky as isize) * dil_h;
                for kx in 0..kw {
                    let kx_dil = (kx as isize) * dil_w;
                    let k_idx = ky * kw + kx;
                    let off_tap_y = off_batch_base + (2 * (off_g * k_area + k_idx)) * out_hw;
                    let off_tap_x = off_tap_y + out_hw;
                    let mask_tap = mask_batch_base + (off_g * k_area + k_idx) * out_hw;
                    let col_k_base = col_ci_base + k_idx * out_hw;

                    for oy in 0..h_out {
                        let base_h = (oy as isize) * stride_h - pad_h + ky_dil;
                        let row_off = oy * w_out;
                        for ox in 0..w_out {
                            let pos = row_off + ox;
                            let base_w = (ox as isize) * stride_w - pad_w + kx_dil;
                            let h_im = (base_h as f64) + f64::from(offset[off_tap_y + pos]);
                            let w_im = (base_w as f64) + f64::from(offset[off_tap_x + pos]);
                            let mut val = bilinear_sample_zero_oob(in_plane, h_in, w_in, h_im, w_im);
                            if let Some(ms) = mask_slice {
                                val *= f64::from(ms[mask_tap + pos]);
                            }
                            col[col_k_base + pos] = val;
                        }
                    }
                }
            }
        }

        // 2. Grouped GEMM: out[bi, oc, pos] = bias[oc] + sum_{ci_g, k} weight[oc, ci_g, k] * col[ci, k, pos].
        for g in 0..cfg.groups {
            let ci_start = g * c_in_per_group;
            let oc_start = g * c_out_per_group;
            let k_dim = c_in_per_group * k_area;

            for oc_local in 0..c_out_per_group {
                let oc = oc_start + oc_local;
                let w_row = &weight[oc * k_dim..(oc + 1) * k_dim];
                let b_val = bias.map_or(0.0f64, |bs| f64::from(bs[oc]));
                let dst = &mut out[(bi * c_out + oc) * out_hw..(bi * c_out + oc + 1) * out_hw];

                let mut acc = vec![b_val; out_hw];
                for ci_local in 0..c_in_per_group {
                    let ci = ci_start + ci_local;
                    for k_idx in 0..k_area {
                        let wv = f64::from(w_row[ci_local * k_area + k_idx]);
                        if wv == 0.0 {
                            continue;
                        }
                        let col_row = &col[(ci * k_area + k_idx) * out_hw
                            ..(ci * k_area + k_idx + 1) * out_hw];
                        for pos in 0..out_hw {
                            acc[pos] += wv * col_row[pos];
                        }
                    }
                }
                for pos in 0..out_hw {
                    dst[pos] = acc[pos] as f32;
                }
            }
        }
    }

    Ok((out, out_shape))
}

/// Execute modulated deformable 2D convolution on `strassen::v1::Tensor` inputs (CPU & CUDA safe).
#[allow(clippy::too_many_arguments)]
pub fn deform_conv2d(
    ctx: &StepCtx,
    input: &Tensor,
    offset: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    mask: Option<&Tensor>,
    cfg: DeformConv2dConfig,
) -> Result<Tensor> {
    if input.ndim() != 4 || offset.ndim() != 4 || weight.ndim() != 4 {
        return Err(Error::Config(format!(
            "deform_conv2d expects 4D input/offset/weight, got {:?}, {:?}, {:?}",
            input.shape(),
            offset.shape(),
            weight.shape()
        )));
    }
    if let Some(out) = nn::deform_conv2d_cuda_if_supported(
        ctx,
        input,
        offset,
        weight,
        bias,
        mask,
        cfg.stride,
        cfg.padding,
        cfg.dilation,
        cfg.groups,
    )? {
        return Ok(out);
    }

    let in_shape = [input.dim(0)?, input.dim(1)?, input.dim(2)?, input.dim(3)?];
    let off_shape = [offset.dim(0)?, offset.dim(1)?, offset.dim(2)?, offset.dim(3)?];
    let w_shape = [weight.dim(0)?, weight.dim(1)?, weight.dim(2)?, weight.dim(3)?];

    if ctx.engine().is_dry_run() {
        return ctx.alloc([in_shape[0], w_shape[0], off_shape[2], off_shape[3]], input.dtype());
    }

    let in_host = ctx.to_host_f32(input)?;
    let off_host = ctx.to_host_f32(offset)?;
    let w_host = ctx.to_host_f32(weight)?;
    let bias_host = match bias {
        Some(b) => {
            if b.ndim() != 1 {
                return Err(Error::Config(format!(
                    "deform_conv2d bias must be 1D, got {:?}",
                    b.shape()
                )));
            }
            Some(ctx.to_host_f32(b)?)
        }
        None => None,
    };
    let mask_host = match mask {
        Some(m) => {
            if m.ndim() != 4 {
                return Err(Error::Config(format!(
                    "deform_conv2d mask must be 4D, got {:?}",
                    m.shape()
                )));
            }
            let ms = [m.dim(0)?, m.dim(1)?, m.dim(2)?, m.dim(3)?];
            Some((ctx.to_host_f32(m)?, ms))
        }
        None => None,
    };

    let mask_arg = mask_host.as_ref().map(|(v, s)| (v.as_slice(), *s));
    let (out, out_shape) = deform_conv2d_host(
        &in_host,
        in_shape,
        &off_host,
        off_shape,
        &w_host,
        w_shape,
        bias_host.as_deref(),
        mask_arg,
        cfg,
    )?;
    upload_with_dtype(ctx, &out, out_shape, input.dtype())
}

/// BiRefNet `DeformableConv2d` (`offset_conv` + `modulator_conv` -> `2 * sigmoid` -> `deform_conv2d`).
#[derive(Debug, Clone)]
pub struct DeformableConv2d {
    pub offset_conv: nn::Conv2d,
    pub modulator_conv: nn::Conv2d,
    pub regular_conv: nn::Conv2d,
    pub stride: (usize, usize),
    pub padding: (usize, usize),
}

impl DeformableConv2d {
    pub fn from_loader(
        wl: &WeightLoader,
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        bias: bool,
    ) -> Result<Self> {
        if kernel_size == 0 || stride == 0 {
            return Err(Error::Config(format!(
                "DeformableConv2d requires kernel_size >= 1 and stride >= 1, got k={kernel_size}, s={stride}"
            )));
        }
        let k2 = kernel_size
            .checked_mul(kernel_size)
            .ok_or_else(|| Error::Config("DeformableConv2d kernel^2 overflow".into()))?;
        let off_ch = k2
            .checked_mul(2)
            .ok_or_else(|| Error::Config("DeformableConv2d offset channels overflow".into()))?;
        let offset_conv = load_conv2d_bf16(
            wl,
            "offset_conv",
            Conv2dConfig::new(in_channels, off_ch, (kernel_size, kernel_size))
                .with_stride((stride, stride))
                .with_padding((padding, padding))
                .with_bias(true),
        )?;
        let modulator_conv = load_conv2d_bf16(
            wl,
            "modulator_conv",
            Conv2dConfig::new(in_channels, k2, (kernel_size, kernel_size))
                .with_stride((stride, stride))
                .with_padding((padding, padding))
                .with_bias(true),
        )?;
        let regular_conv = load_conv2d_bf16(
            wl,
            "regular_conv",
            Conv2dConfig::new(in_channels, out_channels, (kernel_size, kernel_size))
                .with_stride((stride, stride))
                .with_padding((padding, padding))
                .with_bias(bias),
        )?;
        Ok(Self {
            offset_conv,
            modulator_conv,
            regular_conv,
            stride: (stride, stride),
            padding: (padding, padding),
        })
    }

    /// Forward: `offset = offset_conv(x)`, `modulator = 2.0 * sigmoid(modulator_conv(x))`,
    /// `deform_conv2d(x, offset, regular_conv.weight, regular_conv.bias, mask=modulator)`.
    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let [b, _, h_in, w_in] = [x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?];
        let cfg_r = self.regular_conv.config;
        let h_out = (h_in + 2 * self.padding.0).saturating_sub(cfg_r.kernel.0) / self.stride.0 + 1;
        let w_out = (w_in + 2 * self.padding.1).saturating_sub(cfg_r.kernel.1) / self.stride.1 + 1;
        ctx.scoped_out([b, cfg_r.out_channels, h_out, w_out], x.dtype(), |s, dst| {
            let offset = self.offset_conv.forward(s, x)?;
            let mod_raw = self.modulator_conv.forward(s, x)?;
            let modulator = nn::unary(s, &mod_raw, nn::UnaryOp::TwoSigmoid)?;
            let cfg = DeformConv2dConfig::default()
                .with_stride(self.stride)
                .with_padding(self.padding);
            let out = deform_conv2d(
                s,
                x,
                &offset,
                self.regular_conv.weight.as_tensor(),
                self.regular_conv.bias.as_ref().map(|b| b.as_tensor()),
                Some(&modulator),
                cfg,
            )?;
            nn::copy_into(s, &out, dst)
        })
    }
}

/// Single deformable ASPP branch (`_ASPPModuleDeformable`: `DeformableConv2d -> BN -> ReLU`).
#[derive(Debug, Clone)]
pub struct AsppModuleDeformable {
    pub atrous_conv: DeformableConv2d,
    pub bn: Option<BatchNorm2d>,
}

impl AsppModuleDeformable {
    pub fn from_loader(
        wl: &WeightLoader,
        in_channels: usize,
        planes: usize,
        kernel_size: usize,
        padding: usize,
        use_bn: bool,
    ) -> Result<Self> {
        let atrous_conv = DeformableConv2d::from_loader(
            &wl.pp("atrous_conv"),
            in_channels,
            planes,
            kernel_size,
            1,
            padding,
            false,
        )?;
        let bn = if use_bn {
            Some(BatchNorm2d::from_loader(wl, "bn", planes, BATCH_NORM_EPS)?)
        } else {
            None
        };
        Ok(Self { atrous_conv, bn })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let [b, _, h_in, w_in] = [x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?];
        let cfg_r = self.atrous_conv.regular_conv.config;
        let h_out = (h_in + 2 * self.atrous_conv.padding.0).saturating_sub(cfg_r.kernel.0)
            / self.atrous_conv.stride.0
            + 1;
        let w_out = (w_in + 2 * self.atrous_conv.padding.1).saturating_sub(cfg_r.kernel.1)
            / self.atrous_conv.stride.1
            + 1;
        ctx.scoped_out([b, cfg_r.out_channels, h_out, w_out], x.dtype(), |s, dst| {
            let mut h = self.atrous_conv.forward(s, x)?;
            if let Some(ref bn) = self.bn {
                h = bn.forward(s, &h)?;
            }
            let out = apply_relu(s, &h)?;
            nn::copy_into(s, &out, dst)
        })
    }
}

/// Multi-branch `ASPPDeformable` (`aspp1` + `aspp_deforms[k ∈ {1, 3, 7}]` + `global_avg_pool`
/// -> concat -> `conv1` -> `bn1` -> `ReLU`).
#[derive(Debug, Clone)]
pub struct AsppDeformable {
    pub aspp1: AsppModuleDeformable,
    pub aspp_deforms: Vec<AsppModuleDeformable>,
    pub global_avg_pool_conv: nn::Conv2d,
    pub global_avg_pool_bn: Option<BatchNorm2d>,
    pub conv1: nn::Conv2d,
    pub bn1: Option<BatchNorm2d>,
}

impl AsppDeformable {
    pub fn from_loader(
        wl: &WeightLoader,
        in_channels: usize,
        out_channels: usize,
        mid_channels: usize,
        parallel_block_sizes: &[usize],
        use_bn: bool,
    ) -> Result<Self> {
        let aspp1 = AsppModuleDeformable::from_loader(
            &wl.pp("aspp1"),
            in_channels,
            mid_channels,
            1,
            0,
            use_bn,
        )?;
        let deforms_wl = wl.pp("aspp_deforms");
        let mut aspp_deforms = Vec::with_capacity(parallel_block_sizes.len());
        for (idx, &k) in parallel_block_sizes.iter().enumerate() {
            aspp_deforms.push(AsppModuleDeformable::from_loader(
                &deforms_wl.pp(idx.to_string()),
                in_channels,
                mid_channels,
                k,
                k / 2,
                use_bn,
            )?);
        }

        let gap_wl = wl.pp("global_avg_pool");
        let global_avg_pool_conv = load_conv2d_bf16(
            &gap_wl,
            "1",
            Conv2dConfig::new(in_channels, mid_channels, (1, 1)).with_bias(false),
        )?;
        let global_avg_pool_bn = if use_bn {
            Some(BatchNorm2d::from_loader(
                &gap_wl,
                "2",
                mid_channels,
                BATCH_NORM_EPS,
            )?)
        } else {
            None
        };

        let total_branches = 2 + aspp_deforms.len();
        let cat_channels = mid_channels
            .checked_mul(total_branches)
            .ok_or_else(|| Error::Config("ASPPDeformable concat channels overflow".into()))?;
        let conv1 = load_conv2d_bf16(
            wl,
            "conv1",
            Conv2dConfig::new(cat_channels, out_channels, (1, 1)).with_bias(false),
        )?;
        let bn1 = if use_bn {
            Some(BatchNorm2d::from_loader(wl, "bn1", out_channels, BATCH_NORM_EPS)?)
        } else {
            None
        };

        Ok(Self {
            aspp1,
            aspp_deforms,
            global_avg_pool_conv,
            global_avg_pool_bn,
            conv1,
            bn1,
        })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let [b, _, h_in, w_in] = [x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?];
        let out_ch = self.conv1.config.out_channels;
        ctx.scoped_out([b, out_ch, h_in, w_in], x.dtype(), |s, dst| {
            let x1 = self.aspp1.forward(s, x)?;
            let target_h = x1.dim(2)?;
            let target_w = x1.dim(3)?;

            let mut branches = Vec::with_capacity(2 + self.aspp_deforms.len());
            branches.push(x1);
            for branch in &self.aspp_deforms {
                branches.push(branch.forward(s, x)?);
            }

            let mid_ch = self.global_avg_pool_conv.config.out_channels;
            let x5 = s.scoped_out([b, mid_ch, target_h, target_w], x.dtype(), |s2, dst5| {
                let mut g = adaptive_avg_pool2d_1x1(s2, x)?;
                g = self.global_avg_pool_conv.forward(s2, &g)?;
                if let Some(ref bn) = self.global_avg_pool_bn {
                    g = bn.forward(s2, &g)?;
                }
                g = apply_relu(s2, &g)?;
                let up = bilinear_interpolate_nchw(s2, &g, target_h, target_w, true)?;
                nn::copy_into(s2, &up, dst5)
            })?;
            branches.push(x5);

            let refs: Vec<&Tensor> = branches.iter().collect();
            let cat = nn::cat(s, &refs, 1)?;
            let mut out = self.conv1.forward(s, &cat)?;
            if let Some(ref bn1) = self.bn1 {
                out = bn1.forward(s, &out)?;
            }
            out = apply_relu(s, &out)?;
            nn::copy_into(s, &out, dst)
        })
    }
}
