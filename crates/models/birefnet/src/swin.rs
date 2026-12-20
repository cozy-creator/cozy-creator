//! Swin Transformer (`swin_v1_l`) backbone and BF16/FP32 shared primitives on `strassen::v1`.
//!
//! Exact port of `SwinTransformer`, `PatchEmbed`, `BasicLayer`, `SwinTransformerBlock`,
//! `WindowAttention`, `PatchMerging`, and eval `BatchNorm2d` from
//! `packages/birefnet/birefnet/upstream/birefnet.py`.
//!
//! `Conv2d`, `Linear`, and `LayerNorm` weights use `DType::Bf16` via `strassen::v1::weights::WeightLoader`
//! so `Engine::cuda` executes end-to-end cleanly (matching `packages/birefnet/birefnet/model.py:22`
//! half-precision GPU execution), while `BatchNorm2d`, `WindowAttention`, `deform_conv2d`,
//! `bilinear_interpolate`, `GELU`, and `sigmoid` evaluate internal arithmetic in FP64/FP32.

use strassen::ctx::StepCtx;
use strassen::nn::{self, Conv2dConfig};
use strassen::tensor::{DType, IntoShape, Tensor};
use strassen::weights::{WeightLoader, WeightTensor};
use strassen::{Error, Result};

use crate::config::BiRefNetConfig;

pub(crate) const LAYER_NORM_EPS: f32 = 1e-5;
pub(crate) const BATCH_NORM_EPS: f32 = 1e-5;

// ============================================================================
// CUDA-Compatible BF16 Weight Construction & Checked Arithmetic Helpers
// ============================================================================

pub(crate) fn checked_mul_many(dims: &[usize], label: &str) -> Result<usize> {
    dims.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d)
            .ok_or_else(|| Error::Config(format!("{label}: size overflow for dims {dims:?}")))
    })
}

pub(crate) fn upload_with_dtype(
    ctx: &StepCtx,
    data: &[f32],
    shape: impl IntoShape,
    dtype: DType,
) -> Result<Tensor> {
    match dtype {
        DType::Bf16 => ctx.from_host_f32_as_bf16(data, shape),
        DType::F32 => ctx.from_host_f32(data, shape),
        other => Err(Error::Config(format!(
            "BiRefNet expects Bf16 or F32 activation dtype, got {other:?}"
        ))),
    }
}

pub(crate) fn load_conv2d_bf16(
    wl: &WeightLoader,
    name: &str,
    cfg: Conv2dConfig,
) -> Result<nn::Conv2d> {
    wl.conv2d(name, cfg)
}

pub(crate) fn load_linear_bf16(
    wl: &WeightLoader,
    name: &str,
    in_features: usize,
    out_features: usize,
    has_bias: bool,
) -> Result<nn::Linear> {
    if has_bias {
        wl.linear_bias_no_quant(name, in_features, out_features)
    } else {
        wl.linear_no_quant(name, in_features, out_features)
    }
}

pub(crate) fn load_layer_norm_bf16(
    wl: &WeightLoader,
    name: &str,
    dim: usize,
    eps: f32,
) -> Result<nn::LayerNorm> {
    wl.layer_norm(name, dim, eps, true)
}

// ============================================================================
// GPU/CPU-Native Elementwise, Pooling & Spatial Primitives (via `strassen::nn`)
// ============================================================================

pub(crate) fn apply_relu(ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
    nn::unary(ctx, x, nn::UnaryOp::Relu)
}

pub(crate) fn apply_gelu_erf(ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
    nn::unary(ctx, x, nn::UnaryOp::GeluErf)
}

pub(crate) fn apply_sigmoid(ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
    nn::unary(ctx, x, nn::UnaryOp::Sigmoid)
}

pub(crate) fn apply_sigmoid_f32(ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
    let f32_x = nn::to_dtype(ctx, x, DType::F32)?;
    nn::unary(ctx, &f32_x, nn::UnaryOp::Sigmoid)
}

pub(crate) fn add_tensors_f32(ctx: &StepCtx, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    if a.shape() != b.shape() {
        return Err(Error::Config(format!(
            "add_tensors_f32 shape mismatch: {:?} vs {:?}",
            a.shape(),
            b.shape()
        )));
    }
    let mut out = nn::contiguous(ctx, a)?;
    let b_c = if b.dtype() == a.dtype() {
        nn::contiguous(ctx, b)?
    } else {
        nn::to_dtype(ctx, b, a.dtype())?
    };
    nn::add_in_place(ctx, &mut out, &b_c)?;
    Ok(out)
}

/// Broadcast-multiply `[B, C, H, W]` feature map by `[B, 1, H, W]` spatial gate.
pub(crate) fn mul_spatial_gate_f32(
    ctx: &StepCtx,
    x: &Tensor,
    gate: &Tensor,
) -> Result<Tensor> {
    if ctx.engine().is_dry_run() {
        return ctx.alloc(x.dim_vec(), x.dtype());
    }
    nn::mul_spatial_gate_nchw(ctx, x, gate)
}

/// Global average pooling `AdaptiveAvgPool2d((1, 1))` on NCHW `[B, C, H, W]` -> `[B, C, 1, 1]`.
pub(crate) fn adaptive_avg_pool2d_1x1(ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
    if ctx.engine().is_dry_run() {
        return ctx.alloc([x.dim(0)?, x.dim(1)?, 1, 1], x.dtype());
    }
    nn::adaptive_avg_pool2d_1x1(ctx, x)
}

/// Exact PyTorch `F.interpolate(..., mode='bilinear', align_corners=...)` on NCHW `[B, C, H, W]`.
pub(crate) fn bilinear_interpolate_nchw(
    ctx: &StepCtx,
    x: &Tensor,
    out_h: usize,
    out_w: usize,
    align_corners: bool,
) -> Result<Tensor> {
    if ctx.engine().is_dry_run() {
        return ctx.alloc([x.dim(0)?, x.dim(1)?, out_h, out_w], x.dtype());
    }
    nn::interpolate_2d_bilinear(ctx, x, out_h, out_w, align_corners)
}

/// Bilinear resampling over `num_planes` contiguous `[in_h, in_w]` `f32` planes.
pub(crate) fn bilinear_interpolate_planes_f32(
    src: &[f32],
    num_planes: usize,
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
    align_corners: bool,
) -> Result<Vec<f32>> {
    strassen_media::resize::bilinear_interpolate_planes_f32(
        src,
        num_planes,
        in_h,
        in_w,
        out_h,
        out_w,
        align_corners,
    )
    .map_err(|e| Error::Config(e.to_string()))
}

// ============================================================================
// Eval-Mode BatchNorm2d (FP64/FP32 Affine Fold, Preserves Activation Dtype)
// ============================================================================

/// Eval-mode `BatchNorm2d` (`(x - mean) / sqrt(var + eps) * gamma + beta` in FP64/FP32).
#[derive(Debug, Clone)]
pub struct BatchNorm2d {
    pub weight: WeightTensor,
    pub bias: WeightTensor,
    pub running_mean: WeightTensor,
    pub running_var: WeightTensor,
    pub channels: usize,
    pub eps: f32,
    is_synthetic: bool,
}

impl BatchNorm2d {
    pub fn from_loader(wl: &WeightLoader, name: &str, channels: usize, eps: f32) -> Result<Self> {
        if channels == 0 {
            return Err(Error::Config(format!(
                "BatchNorm2d {name:?}: channels must be >= 1"
            )));
        }
        let sub = if name.is_empty() {
            wl.clone()
        } else {
            wl.pp(name)
        };
        Ok(Self {
            weight: sub.tensor_dtype("weight", [channels], DType::F32)?,
            bias: sub.tensor_dtype("bias", [channels], DType::F32)?,
            running_mean: sub.tensor_dtype("running_mean", [channels], DType::F32)?,
            running_var: sub.tensor_dtype("running_var", [channels], DType::F32)?,
            channels,
            eps,
            is_synthetic: wl.synthetic_seed().is_some(),
        })
    }

    /// Execute eval-mode BatchNorm2d on `[B, C, H, W]` tensor, preserving `x.dtype()`.
    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        if x.ndim() != 4 {
            return Err(Error::Config(format!(
                "BatchNorm2d {:?} expects 4D tensor, got {:?}",
                self.weight.key,
                x.shape()
            )));
        }
        let c = x.dim(1)?;
        if c != self.channels {
            return Err(Error::Config(format!(
                "BatchNorm2d {:?}: input channels {c} != configured {}",
                self.weight.key, self.channels
            )));
        }
        if ctx.engine().is_dry_run() {
            return ctx.alloc(x.dim_vec(), x.dtype());
        }
        nn::batch_norm_eval_nchw(
            ctx,
            x,
            self.weight.as_tensor(),
            self.bias.as_tensor(),
            self.running_mean.as_tensor(),
            self.running_var.as_tensor(),
            self.eps,
            self.is_synthetic,
        )
    }
}

// ============================================================================
// Swin Transformer Submodules
// ============================================================================

/// Build canonical Swin `relative_position_index` `[M*M, M*M]` for square window `M`.
pub(crate) fn build_relative_position_index(window_size: usize) -> Vec<usize> {
    let n = window_size * window_size;
    let stride_h = 2 * window_size - 1;
    let mut index = vec![0usize; n * n];
    for ih in 0..window_size {
        for iw in 0..window_size {
            let i = ih * window_size + iw;
            for jh in 0..window_size {
                for jw in 0..window_size {
                    let j = jh * window_size + jw;
                    let rh =
                        ((ih as isize) - (jh as isize) + (window_size as isize - 1)) as usize;
                    let rw =
                        ((iw as isize) - (jw as isize) + (window_size as isize - 1)) as usize;
                    index[i * n + j] = rh * stride_h + rw;
                }
            }
        }
    }
    index
}

/// Image to non-overlapping patch embedding (`Conv2d(4x4, stride=4)` + optional `LayerNorm`).
#[derive(Debug, Clone)]
pub struct PatchEmbed {
    pub proj: nn::Conv2d,
    pub norm: Option<nn::LayerNorm>,
    pub patch_size: usize,
    pub embed_dim: usize,
}

impl PatchEmbed {
    pub fn from_loader(
        wl: &WeightLoader,
        in_channels: usize,
        embed_dim: usize,
        patch_size: usize,
        patch_norm: bool,
    ) -> Result<Self> {
        if in_channels == 0 || embed_dim == 0 || patch_size == 0 {
            return Err(Error::Config(format!(
                "PatchEmbed requires positive in_channels ({in_channels}), embed_dim ({embed_dim}), and patch_size ({patch_size})"
            )));
        }
        let proj = load_conv2d_bf16(
            wl,
            "proj",
            Conv2dConfig::new(in_channels, embed_dim, (patch_size, patch_size))
                .with_stride((patch_size, patch_size))
                .with_padding((0, 0))
                .with_bias(true),
        )?;
        let norm = if patch_norm {
            Some(load_layer_norm_bf16(wl, "norm", embed_dim, LAYER_NORM_EPS)?)
        } else {
            None
        };
        Ok(Self {
            proj,
            norm,
            patch_size,
            embed_dim,
        })
    }

    /// Forward `[B, C_in, H, W]` -> `(tokens [B, Wh*Ww, embed_dim], Wh, Ww)`.
    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<(Tensor, usize, usize)> {
        if self.patch_size == 0 {
            return Err(Error::Config("PatchEmbed patch_size must be >= 1".into()));
        }
        if x.ndim() != 4 {
            return Err(Error::Config(format!(
                "PatchEmbed expects 4D tensor, got {:?}",
                x.shape()
            )));
        }
        let [b, c, h, w] = [x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?];
        if b == 0 || c == 0 || h == 0 || w == 0 {
            return Err(Error::Config(format!(
                "PatchEmbed expects non-zero dimensions, got [{b}, {c}, {h}, {w}]"
            )));
        }
        let pad_r = (self.patch_size - w % self.patch_size) % self.patch_size;
        let pad_b = (self.patch_size - h % self.patch_size) % self.patch_size;

        let hp = h
            .checked_add(pad_b)
            .ok_or_else(|| Error::Config("PatchEmbed padded height overflow".into()))?;
        let wp = w
            .checked_add(pad_r)
            .ok_or_else(|| Error::Config("PatchEmbed padded width overflow".into()))?;
        let wh = hp / self.patch_size;
        let ww = wp / self.patch_size;
        let wh_ww = checked_mul_many(&[wh, ww], "PatchEmbed tokens")?;

        let tokens = ctx.scoped_out([b, wh_ww, self.embed_dim], x.dtype(), |s, dst| {
            let mut x_padded = x.clone();
            if pad_r > 0 {
                let right_len = checked_mul_many(&[b, c, h, pad_r], "PatchEmbed right pad")?;
                let right_zeros =
                    upload_with_dtype(s, &vec![0.0f32; right_len], [b, c, h, pad_r], x.dtype())?;
                x_padded = nn::cat(s, &[&x_padded, &right_zeros], 3)?.with_layout(x.layout());
            }
            if pad_b > 0 {
                let bot_len = checked_mul_many(&[b, c, pad_b, wp], "PatchEmbed bottom pad")?;
                let bot_zeros =
                    upload_with_dtype(s, &vec![0.0f32; bot_len], [b, c, pad_b, wp], x.dtype())?;
                x_padded = nn::cat(s, &[&x_padded, &bot_zeros], 2)?.with_layout(x.layout());
            }

            let proj_out = self.proj.forward(s, &x_padded)?;
            // GPU/CPU strided transpose: [B, C, Wh, Ww] -> [B, Wh*Ww, C]
            let proj_3d = proj_out.view([b, self.embed_dim, wh_ww])?;
            let mut tok = nn::contiguous(s, &proj_3d.permute(&[0, 2, 1])?)?;
            if let Some(ref norm) = self.norm {
                tok = norm.forward(s, &tok)?;
            }
            nn::copy_into(s, &tok, dst)
        })?;
        Ok((tokens, wh, ww))
    }
}

/// Window-based multi-head self-attention (`WindowAttention`) with learnable relative position bias.
#[derive(Debug, Clone)]
pub struct WindowAttention {
    pub relative_position_bias_table: WeightTensor,
    pub qkv: nn::Linear,
    pub proj: nn::Linear,
    pub dim: usize,
    pub window_size: usize,
    pub num_heads: usize,
    pub scale: f32,
    rel_pos_index: Vec<usize>,
}

impl WindowAttention {
    pub fn from_loader(
        wl: &WeightLoader,
        dim: usize,
        window_size: usize,
        num_heads: usize,
        qkv_bias: bool,
    ) -> Result<Self> {
        if dim == 0 || window_size == 0 || num_heads == 0 || !dim.is_multiple_of(num_heads) {
            return Err(Error::Config(format!(
                "WindowAttention requires dim ({dim}) > 0, window_size ({window_size}) >= 1, num_heads ({num_heads}) >= 1 dividing dim"
            )));
        }
        let head_dim = dim / num_heads;
        let table_side = window_size
            .checked_mul(2)
            .and_then(|v| v.checked_sub(1))
            .ok_or_else(|| Error::Config("WindowAttention table side overflow".into()))?;
        let table_rows = checked_mul_many(&[table_side, table_side], "WindowAttention rpb table")?;
        let qkv_out = checked_mul_many(&[dim, 3], "WindowAttention qkv_out")?;
        let relative_position_bias_table =
            wl.tensor_dtype("relative_position_bias_table", [table_rows, num_heads], DType::F32)?;
        let qkv = load_linear_bf16(wl, "qkv", dim, qkv_out, qkv_bias)?;
        let proj = load_linear_bf16(wl, "proj", dim, dim, true)?;
        Ok(Self {
            relative_position_bias_table,
            qkv,
            proj,
            dim,
            window_size,
            num_heads,
            scale: (head_dim as f32).powf(-0.5),
            rel_pos_index: build_relative_position_index(window_size),
        })
    }

    /// Execute GPU/CPU-native windowed self-attention with on-the-fly RPB lookup and cyclic shift mask.
    pub(crate) fn forward_window(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        hp: usize,
        wp: usize,
        shift_size: usize,
    ) -> Result<Tensor> {
        if self.window_size == 0 {
            return Err(Error::Config("WindowAttention window_size must be >= 1".into()));
        }
        if x.ndim() != 3 {
            return Err(Error::Config(format!(
                "WindowAttention expects 3D tensor, got {:?}",
                x.shape()
            )));
        }
        let [b_win, n, c] = [x.dim(0)?, x.dim(1)?, x.dim(2)?];
        let win_n = checked_mul_many(&[self.window_size, self.window_size], "WindowAttention win_n")?;
        if b_win == 0 || n != win_n || c != self.dim {
            return Err(Error::Config(format!(
                "WindowAttention expects [B_ > 0, {win_n}, {}], got [{b_win}, {n}, {c}]",
                self.dim
            )));
        }
        ctx.scoped_out([b_win, win_n, c], x.dtype(), |s, dst| {
            let qkv_t = self.qkv.forward(s, x)?;
            let attn_t = if s.engine().is_dry_run() {
                s.alloc([b_win, win_n, c], x.dtype())?
            } else {
                nn::window_attention(
                    s,
                    &qkv_t,
                    Some(self.relative_position_bias_table.as_tensor()),
                    self.num_heads,
                    self.window_size,
                    self.window_size,
                    hp,
                    wp,
                    shift_size,
                    shift_size,
                    self.scale,
                )?
            };
            let out = self.proj.forward(s, &attn_t)?;
            nn::copy_into(s, &out, dst)
        })
    }

    /// Execute windowed self-attention on `x` of shape `[num_windows * B, M*M, C]`.
    pub fn forward(&self, ctx: &StepCtx, x: &Tensor, mask: Option<(&[f32], usize)>) -> Result<Tensor> {
        let Some((m, n_w)) = mask else {
            return self.forward_window(ctx, x, self.window_size, self.window_size, 0);
        };
        if self.window_size == 0 {
            return Err(Error::Config("WindowAttention window_size must be >= 1".into()));
        }
        if x.ndim() != 3 {
            return Err(Error::Config(format!(
                "WindowAttention expects 3D tensor, got {:?}",
                x.shape()
            )));
        }
        let [b_win, n, c] = [x.dim(0)?, x.dim(1)?, x.dim(2)?];
        let win_n = checked_mul_many(&[self.window_size, self.window_size], "WindowAttention win_n")?;
        if b_win == 0 || n != win_n || c != self.dim {
            return Err(Error::Config(format!(
                "WindowAttention expects [B_ > 0, {win_n}, {}], got [{b_win}, {n}, {c}]",
                self.dim
            )));
        }
        if n_w == 0 {
            return Err(Error::Config(
                "WindowAttention shift mask n_w must be >= 1".into(),
            ));
        }
        let required = checked_mul_many(&[n_w, win_n, win_n], "WindowAttention mask len")?;
        if m.len() < required {
            return Err(Error::Config(format!(
                "WindowAttention shift mask length {} < required {required} (n_w={n_w}, win_n={win_n})",
                m.len()
            )));
        }

        let nh = self.num_heads;
        let hd = c / nh;

        ctx.scoped_out([b_win, win_n, c], x.dtype(), |s, dst| {
            let qkv_t = self.qkv.forward(s, x)?;
            let qkv_f32 = nn::to_dtype(s, &qkv_t, DType::F32)?;
            let qkv_5d = qkv_f32.view([b_win, win_n, 3, nh, hd])?;

            // Q, K: [b_win, nh, win_n, hd]; V^T: [b_win, nh, hd, win_n].
            let q = qkv_5d.narrow(2, 0, 1)?.squeeze(2)?.permute(&[0, 2, 1, 3])?;
            let k = qkv_5d.narrow(2, 1, 1)?.squeeze(2)?.permute(&[0, 2, 1, 3])?;
            let v_t = qkv_5d.narrow(2, 2, 1)?.squeeze(2)?.permute(&[0, 2, 3, 1])?;

            let mut scores = nn::bmm_nt_f32(s, &q, &k)?;
            nn::scale_in_place(s, &mut scores, self.scale)?;

            // Gather [win_n * win_n, nh] F32 relative position bias on device -> [nh, win_n, win_n].
            let rpb_gathered = nn::moe_gather_rows(
                s,
                self.relative_position_bias_table.as_tensor(),
                &self.rel_pos_index,
            )?;
            let rpb_nh_nn =
                nn::contiguous(s, &rpb_gathered.permute(&[1, 0])?)?.view([nh, win_n, win_n])?;

            let mask_t = s.from_host_f32(&m[..required], [n_w, win_n, win_n])?;
            for bw in 0..b_win {
                let mut win_scores = scores.narrow(0, bw, 1)?.squeeze(0)?;
                nn::add_in_place(s, &mut win_scores, &rpb_nh_nn)?;
                let wm = mask_t.narrow(0, bw % n_w, 1)?.squeeze(0)?;
                for head in 0..nh {
                    let mut head_scores = win_scores.narrow(0, head, 1)?.squeeze(0)?;
                    nn::add_in_place(s, &mut head_scores, &wm)?;
                }
            }

            nn::scale_softmax_rows_in_place_f32(s, &mut scores, None)?;
            let out_4d = nn::bmm_nt_f32(s, &scores, &v_t)?;
            let out_3d = nn::contiguous(s, &out_4d.permute(&[0, 2, 1, 3])?)?
                .view([b_win, win_n, c])?;
            let attn_t = nn::to_dtype(s, &out_3d, x.dtype())?;
            let out = self.proj.forward(s, &attn_t)?;
            nn::copy_into(s, &out, dst)
        })
    }
}

/// Swin Transformer 2-layer MLP (`fc1 -> GELU(erf) -> fc2`).
#[derive(Debug, Clone)]
pub struct SwinMlp {
    pub fc1: nn::Linear,
    pub fc2: nn::Linear,
}

impl SwinMlp {
    pub fn from_loader(wl: &WeightLoader, in_features: usize, hidden_features: usize) -> Result<Self> {
        Ok(Self {
            fc1: load_linear_bf16(wl, "fc1", in_features, hidden_features, true)?,
            fc2: load_linear_bf16(wl, "fc2", hidden_features, in_features, true)?,
        })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let h = self.fc1.forward(ctx, x)?;
        let h = apply_gelu_erf(ctx, &h)?;
        self.fc2.forward(ctx, &h)
    }
}

/// Single Swin Transformer block (W-MSA when `shift_size == 0`, SW-MSA when `shift_size > 0`).
#[derive(Debug, Clone)]
pub struct SwinTransformerBlock {
    pub norm1: nn::LayerNorm,
    pub attn: WindowAttention,
    pub norm2: nn::LayerNorm,
    pub mlp: SwinMlp,
    pub dim: usize,
    pub window_size: usize,
    pub shift_size: usize,
}

impl SwinTransformerBlock {
    #[allow(clippy::too_many_arguments)]
    pub fn from_loader(
        wl: &WeightLoader,
        dim: usize,
        num_heads: usize,
        window_size: usize,
        shift_size: usize,
        mlp_ratio: f64,
        qkv_bias: bool,
    ) -> Result<Self> {
        if window_size == 0 || shift_size >= window_size {
            return Err(Error::Config(format!(
                "SwinTransformerBlock shift_size ({shift_size}) must be < window_size ({window_size}) with window_size >= 1"
            )));
        }
        let mlp_hidden_f = (dim as f64) * mlp_ratio;
        if !mlp_hidden_f.is_finite() || mlp_hidden_f < 1.0 || mlp_hidden_f > (usize::MAX as f64) {
            return Err(Error::Config(format!(
                "SwinTransformerBlock invalid mlp_hidden {mlp_hidden_f}"
            )));
        }
        let mlp_hidden = mlp_hidden_f as usize;
        Ok(Self {
            norm1: load_layer_norm_bf16(wl, "norm1", dim, LAYER_NORM_EPS)?,
            attn: WindowAttention::from_loader(
                &wl.pp("attn"),
                dim,
                window_size,
                num_heads,
                qkv_bias,
            )?,
            norm2: load_layer_norm_bf16(wl, "norm2", dim, LAYER_NORM_EPS)?,
            mlp: SwinMlp::from_loader(&wl.pp("mlp"), dim, mlp_hidden)?,
            dim,
            window_size,
            shift_size,
        })
    }

    pub fn forward(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        h: usize,
        w: usize,
        _shift_mask: &[f32],
    ) -> Result<Tensor> {
        self.forward_native(ctx, x, h, w)
    }

    /// GPU/CPU-native Swin block using fused window partition/attention/unpartition and `scoped_out`.
    pub(crate) fn forward_native(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        h: usize,
        w: usize,
    ) -> Result<Tensor> {
        if self.window_size == 0 || h == 0 || w == 0 {
            return Err(Error::Config(format!(
                "SwinTransformerBlock requires positive h ({h}), w ({w}), and window_size ({})",
                self.window_size
            )));
        }
        if x.ndim() != 3 {
            return Err(Error::Config(format!(
                "SwinTransformerBlock expects 3D tensor, got {:?}",
                x.shape()
            )));
        }
        let [b, l, c] = [x.dim(0)?, x.dim(1)?, x.dim(2)?];
        let hw = checked_mul_many(&[h, w], "SwinTransformerBlock h*w")?;
        if b == 0 || l != hw || c != self.dim {
            return Err(Error::Config(format!(
                "SwinTransformerBlock expects [B > 0, {hw}, {}], got [{b}, {l}, {c}]",
                self.dim
            )));
        }

        let m = self.window_size;
        let pad_r = (m - w % m) % m;
        let pad_b = (m - h % m) % m;
        let hp = h
            .checked_add(pad_b)
            .ok_or_else(|| Error::Config("SwinTransformerBlock Hp overflow".into()))?;
        let wp = w
            .checked_add(pad_r)
            .ok_or_else(|| Error::Config("SwinTransformerBlock Wp overflow".into()))?;
        let sh = self.shift_size;

        ctx.scoped_out([b, l, c], x.dtype(), |s, dst| {
            let attn_x = s.scoped_out([b, l, c], x.dtype(), |s2, dst_attn| {
                let norm1_x = self.norm1.forward(s2, x)?;
                let (win_t, merged) = if s2.engine().is_dry_run() {
                    let nw = (hp / m) * (wp / m);
                    let w_in = s2.alloc([b * nw, m * m, c], x.dtype())?;
                    let _ = self.attn.forward_window(s2, &w_in, hp, wp, sh)?;
                    (w_in, s2.alloc([b, l, c], x.dtype())?)
                } else {
                    let w_in = nn::window_partition_shift(s2, &norm1_x, h, w, hp, wp, m, m, sh, sh)?;
                    let attn_win_t = self.attn.forward_window(s2, &w_in, hp, wp, sh)?;
                    let m_out = nn::window_unpartition_unshift(s2, &attn_win_t, b, h, w, hp, wp, m, m, sh, sh)?;
                    (w_in, m_out)
                };
                let _ = win_t;
                nn::copy_into(s2, &merged, dst_attn)
            })?;
            let mut x1 = nn::contiguous(s, x)?;
            nn::add_in_place(s, &mut x1, &attn_x)?;
            let mlp_x = s.scoped_out([b, l, c], x.dtype(), |s2, dst_mlp| {
                let norm2_x = self.norm2.forward(s2, &x1)?;
                let out = self.mlp.forward(s2, &norm2_x)?;
                nn::copy_into(s2, &out, dst_mlp)
            })?;
            nn::add_in_place(s, &mut x1, &mlp_x)?;
            nn::copy_into(s, &x1, dst)
        })
    }
}

/// Swin 2×2 spatial `PatchMerging` (`[B, H*W, C]` -> `[B, ceil(H/2)*ceil(W/2), 2*C]`).
#[derive(Debug, Clone)]
pub struct PatchMerging {
    pub reduction: nn::Linear,
    pub norm: nn::LayerNorm,
    pub dim: usize,
}

impl PatchMerging {
    pub fn from_loader(wl: &WeightLoader, dim: usize) -> Result<Self> {
        if dim == 0 {
            return Err(Error::Config("PatchMerging dim must be >= 1".into()));
        }
        let c4 = checked_mul_many(&[4, dim], "PatchMerging 4*dim")?;
        let c2 = checked_mul_many(&[2, dim], "PatchMerging 2*dim")?;
        Ok(Self {
            reduction: load_linear_bf16(wl, "reduction", c4, c2, false)?,
            norm: load_layer_norm_bf16(wl, "norm", c4, LAYER_NORM_EPS)?,
            dim,
        })
    }

    pub fn forward(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        h: usize,
        w: usize,
    ) -> Result<(Tensor, usize, usize)> {
        if h == 0 || w == 0 {
            return Err(Error::Config(format!(
                "PatchMerging requires positive h ({h}) and w ({w})"
            )));
        }
        if x.ndim() != 3 {
            return Err(Error::Config(format!(
                "PatchMerging expects 3D tensor, got {:?}",
                x.shape()
            )));
        }
        let [b, l, c] = [x.dim(0)?, x.dim(1)?, x.dim(2)?];
        let hw = checked_mul_many(&[h, w], "PatchMerging h*w")?;
        if b == 0 || l != hw || c != self.dim {
            return Err(Error::Config(format!(
                "PatchMerging expects [B > 0, {hw}, {}], got [{b}, {l}, {c}]",
                self.dim
            )));
        }
        let hp = h
            .checked_add(h % 2)
            .ok_or_else(|| Error::Config("PatchMerging Hp overflow".into()))?;
        let wp = w
            .checked_add(w % 2)
            .ok_or_else(|| Error::Config("PatchMerging Wp overflow".into()))?;
        let oh = hp / 2;
        let ow = wp / 2;
        let oh_ow = checked_mul_many(&[oh, ow], "PatchMerging oh*ow")?;
        let c4 = checked_mul_many(&[4, c], "PatchMerging 4*c")?;
        let c2 = checked_mul_many(&[2, c], "PatchMerging 2*c")?;

        let out = ctx.scoped_out([b, oh_ow, c2], x.dtype(), |s, dst| {
            // Exact Swin order: [x0=(2y,2x), x1=(2y+1,2x), x2=(2y,2x+1), x3=(2y+1,2x+1)]
            let merged = if h.is_multiple_of(2) && w.is_multiple_of(2) {
                let x_c = nn::contiguous(s, x)?;
                let x_6d = x_c.view([b, oh, 2, ow, 2, c])?;
                let permuted = x_6d.permute(&[0, 1, 3, 4, 2, 5])?;
                nn::contiguous(s, &permuted)?.view([b, oh_ow, c4])?
            } else if s.engine().is_dry_run() {
                s.alloc([b, oh_ow, c4], x.dtype())?
            } else {
                // Zero-pad odd spatial dims and group 2x2 patches on GPU via window_partition_shift.
                let win = nn::window_partition_shift(s, x, h, w, hp, wp, 2, 2, 0, 0)?;
                let win_5d = win.view([b, oh_ow, 2, 2, c])?;
                let permuted = win_5d.permute(&[0, 1, 3, 2, 4])?;
                nn::contiguous(s, &permuted)?.view([b, oh_ow, c4])?
            };
            let normed = self.norm.forward(s, &merged)?;
            let reduced = self.reduction.forward(s, &normed)?;
            nn::copy_into(s, &reduced, dst)
        })?;
        Ok((out, oh, ow))
    }
}

/// One hierarchical stage of Swin Transformer (`blocks` + optional `downsample`).
#[derive(Debug, Clone)]
pub struct BasicLayer {
    pub blocks: Vec<SwinTransformerBlock>,
    pub downsample: Option<PatchMerging>,
    pub dim: usize,
    pub window_size: usize,
    pub shift_size: usize,
}

impl BasicLayer {
    #[allow(clippy::too_many_arguments)]
    pub fn from_loader(
        wl: &WeightLoader,
        dim: usize,
        depth: usize,
        num_heads: usize,
        window_size: usize,
        mlp_ratio: f64,
        qkv_bias: bool,
        has_downsample: bool,
    ) -> Result<Self> {
        if window_size == 0 || depth == 0 {
            return Err(Error::Config(format!(
                "BasicLayer requires depth ({depth}) >= 1 and window_size ({window_size}) >= 1"
            )));
        }
        let shift_size = window_size / 2;
        let blocks_wl = wl.pp("blocks");
        let mut blocks = Vec::with_capacity(depth);
        for i in 0..depth {
            let block_shift = if i.is_multiple_of(2) { 0 } else { shift_size };
            blocks.push(SwinTransformerBlock::from_loader(
                &blocks_wl.pp(i.to_string()),
                dim,
                num_heads,
                window_size,
                block_shift,
                mlp_ratio,
                qkv_bias,
            )?);
        }
        let downsample = if has_downsample {
            Some(PatchMerging::from_loader(&wl.pp("downsample"), dim)?)
        } else {
            None
        };
        Ok(Self {
            blocks,
            downsample,
            dim,
            window_size,
            shift_size,
        })
    }

    /// Returns `(stage_out, H, W, next_stage_in, next_H, next_W)`.
    pub fn forward(
        &self,
        ctx: &StepCtx,
        x: Tensor,
        h: usize,
        w: usize,
    ) -> Result<(Tensor, usize, usize, Tensor, usize, usize)> {
        if h == 0 || w == 0 || self.window_size == 0 {
            return Err(Error::Config(format!(
                "BasicLayer requires positive h ({h}), w ({w}), and window_size ({})",
                self.window_size
            )));
        }
        let stage_out = ctx.scoped_out(x.dim_vec(), x.dtype(), |s, dst| {
            let mut cur = x;
            for blk in &self.blocks {
                cur = blk.forward_native(s, &cur, h, w)?;
            }
            nn::copy_into(s, &cur, dst)
        })?;

        if let Some(ref down) = self.downsample {
            let (x_down, wh, ww) = down.forward(ctx, &stage_out, h, w)?;
            Ok((stage_out, h, w, x_down, wh, ww))
        } else {
            Ok((stage_out.clone(), h, w, stage_out, h, w))
        }
    }
}

/// 4-stage `SwinTransformer` backbone (`swin_v1_l` for canonical BiRefNet).
#[derive(Debug, Clone)]
pub struct SwinTransformer {
    pub patch_embed: PatchEmbed,
    pub layers: Vec<BasicLayer>,
    pub norms: Vec<nn::LayerNorm>,
    pub num_features: [usize; 4],
}

impl SwinTransformer {
    pub fn from_loader(wl: &WeightLoader, cfg: &BiRefNetConfig) -> Result<Self> {
        cfg.validate()?;
        let num_features = cfg.backbone_stage_dims()?;
        let patch_embed = PatchEmbed::from_loader(
            &wl.pp("patch_embed"),
            cfg.in_channels,
            cfg.embed_dim,
            cfg.patch_size,
            cfg.patch_norm,
        )?;
        let layers_wl = wl.pp("layers");
        let mut layers = Vec::with_capacity(4);
        for (stage, &dim) in num_features.iter().enumerate() {
            layers.push(BasicLayer::from_loader(
                &layers_wl.pp(stage.to_string()),
                dim,
                cfg.depths[stage],
                cfg.num_heads[stage],
                cfg.window_size,
                cfg.mlp_ratio,
                cfg.qkv_bias,
                stage < 3,
            )?);
        }
        let mut norms = Vec::with_capacity(4);
        for (stage, &dim) in num_features.iter().enumerate() {
            norms.push(load_layer_norm_bf16(
                wl,
                &format!("norm{stage}"),
                dim,
                LAYER_NORM_EPS,
            )?);
        }
        Ok(Self {
            patch_embed,
            layers,
            norms,
            num_features,
        })
    }

    /// Run all 4 Swin stages and return `[x1, x2, x3, x4]` as NCHW `[B, C_i, H_i, W_i]` tensors.
    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<[Tensor; 4]> {
        let b = x.dim(0)?;
        let (mut cur, mut wh, mut ww) = self.patch_embed.forward(ctx, x)?;
        let mut outs = Vec::with_capacity(4);

        for (stage, layer) in self.layers.iter().enumerate() {
            let (x_out, h, w, next_x, next_h, next_w) = layer.forward(ctx, cur, wh, ww)?;
            let c = self.num_features[stage];
            let nchw = ctx.scoped_out([b, c, h, w], x_out.dtype(), |s, dst| {
                let normed = self.norms[stage].forward(s, &x_out)?;
                let cont = nn::contiguous(s, &normed.permute(&[0, 2, 1])?)?.view([b, c, h, w])?;
                nn::copy_into(s, &cont, dst)
            })?;
            outs.push(nchw);
            cur = next_x;
            wh = next_h;
            ww = next_w;
        }

        outs.try_into()
            .map_err(|_| Error::Config("SwinTransformer expected exactly 4 stage outputs".into()))
    }
}
