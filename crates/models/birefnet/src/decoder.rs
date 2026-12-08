//! BiRefNet Decoder (`SimpleConvs`, `BasicLatBlk`, `BasicDecBlk`, `GdtGate`, `BiRefNetDecoder`).
//!
//! Exact eval-mode port of `Decoder`, `BasicDecBlk`, `BasicLatBlk`, `SimpleConvs`, and
//! `image2patches` from `packages/birefnet/birefnet/upstream/birefnet.py`.
//! Training-only supervision heads (`conv_ms_spvn_{4,3,2}` and `gdt_convs_pred_{4,3,2}`) are
//! intentionally omitted from eval loading and execution.

use strassen::v1::ctx::StepCtx;
use strassen::v1::nn::{self, Conv2dConfig};
use strassen::v1::tensor::Tensor;
use strassen::v1::weights::WeightLoader;
use strassen::{Error, Result};

use crate::config::{BiRefNetConfig, DecoderAttention};
use crate::deform_conv::AsppDeformable;
use crate::swin::{
    BATCH_NORM_EPS, BatchNorm2d, add_tensors_f32, apply_relu, apply_sigmoid,
    bilinear_interpolate_nchw, load_conv2d_bf16, mul_spatial_gate_f32, upload_with_dtype,
};

/// Space-to-depth grid patch split matching `einops.rearrange`:
/// `b c (hg h) (wg w) -> b (c hg wg) h w`, where `hg = H / ref_h`, `wg = W / ref_w`.
pub(crate) fn image2patches_split(
    ctx: &StepCtx,
    image: &Tensor,
    ref_h: usize,
    ref_w: usize,
) -> Result<Tensor> {
    if image.ndim() != 4 {
        return Err(Error::Config(format!(
            "image2patches_split expects 4D tensor, got {:?}",
            image.shape()
        )));
    }
    let [b, c, h, w] = [image.dim(0)?, image.dim(1)?, image.dim(2)?, image.dim(3)?];
    if ref_h == 0 || ref_w == 0 || !h.is_multiple_of(ref_h) || !w.is_multiple_of(ref_w) {
        return Err(Error::Config(format!(
            "image2patches_split: image spatial ({h},{w}) must be a positive multiple of ref ({ref_h},{ref_w})"
        )));
    }
    let grid_h = h / ref_h;
    let grid_w = w / ref_w;
    if grid_h == 1 && grid_w == 1 {
        return Ok(image.clone());
    }
    let c_out = c
        .checked_mul(grid_h)
        .and_then(|v| v.checked_mul(grid_w))
        .ok_or_else(|| Error::Config("image2patches_split channel overflow".into()))?;
    let src = ctx.to_host_f32(image)?;
    let out_len = b
        .checked_mul(c_out)
        .and_then(|v| v.checked_mul(ref_h))
        .and_then(|v| v.checked_mul(ref_w))
        .ok_or_else(|| Error::Config("image2patches_split output length overflow".into()))?;
    let mut out = vec![0.0f32; out_len];

    let in_hw = h * w;
    let out_hw = ref_h * ref_w;

    for bi in 0..b {
        for ci in 0..c {
            let src_plane = &src[(bi * c + ci) * in_hw..(bi * c + ci + 1) * in_hw];
            for gh in 0..grid_h {
                for gw in 0..grid_w {
                    let oc = (ci * grid_h + gh) * grid_w + gw;
                    let dst_plane =
                        &mut out[(bi * c_out + oc) * out_hw..(bi * c_out + oc + 1) * out_hw];
                    for dy in 0..ref_h {
                        let sy = gh * ref_h + dy;
                        let s_row = &src_plane[sy * w + gw * ref_w..sy * w + (gw + 1) * ref_w];
                        dst_plane[dy * ref_w..(dy + 1) * ref_w].copy_from_slice(s_row);
                    }
                }
            }
        }
    }

    upload_with_dtype(ctx, &out, [b, c_out, ref_h, ref_w], image.dtype())
}

/// `SimpleConvs` input-image injector (`conv1(3×3) -> conv_out(3×3)`, no activation).
#[derive(Debug, Clone)]
pub struct SimpleConvs {
    pub conv1: nn::Conv2d,
    pub conv_out: nn::Conv2d,
}

impl SimpleConvs {
    pub fn from_loader(
        wl: &WeightLoader,
        in_channels: usize,
        out_channels: usize,
        inter_channels: usize,
    ) -> Result<Self> {
        let conv1 = load_conv2d_bf16(
            wl,
            "conv1",
            Conv2dConfig::new(in_channels, inter_channels, (3, 3))
                .with_padding((1, 1))
                .with_bias(true),
        )?;
        let conv_out = load_conv2d_bf16(
            wl,
            "conv_out",
            Conv2dConfig::new(inter_channels, out_channels, (3, 3))
                .with_padding((1, 1))
                .with_bias(true),
        )?;
        Ok(Self { conv1, conv_out })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let h = self.conv1.forward(ctx, x)?;
        self.conv_out.forward(ctx, &h)
    }
}

/// `BasicLatBlk` lateral projection (`1×1 Conv2d` with bias).
#[derive(Debug, Clone)]
pub struct BasicLatBlk {
    pub conv: nn::Conv2d,
}

impl BasicLatBlk {
    pub fn from_loader(wl: &WeightLoader, in_channels: usize, out_channels: usize) -> Result<Self> {
        Ok(Self {
            conv: load_conv2d_bf16(
                wl,
                "conv",
                Conv2dConfig::new(in_channels, out_channels, (1, 1)).with_bias(true),
            )?,
        })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        self.conv.forward(ctx, x)
    }
}

/// `BasicDecBlk` (`conv_in -> bn_in -> ReLU -> [ASPPDeformable] -> conv_out -> bn_out`).
#[derive(Debug, Clone)]
pub struct BasicDecBlk {
    pub conv_in: nn::Conv2d,
    pub bn_in: Option<BatchNorm2d>,
    pub dec_att: Option<AsppDeformable>,
    pub conv_out: nn::Conv2d,
    pub bn_out: Option<BatchNorm2d>,
}

impl BasicDecBlk {
    pub fn from_loader(
        wl: &WeightLoader,
        in_channels: usize,
        out_channels: usize,
        cfg: &BiRefNetConfig,
    ) -> Result<Self> {
        let inter_channels = cfg.decoder_inter_channels(in_channels)?;
        let conv_in = load_conv2d_bf16(
            wl,
            "conv_in",
            Conv2dConfig::new(in_channels, inter_channels, (3, 3))
                .with_padding((1, 1))
                .with_bias(true),
        )?;
        let bn_in = if cfg.use_batch_norm {
            Some(BatchNorm2d::from_loader(
                wl,
                "bn_in",
                inter_channels,
                BATCH_NORM_EPS,
            )?)
        } else {
            None
        };
        let dec_att = match cfg.dec_att {
            DecoderAttention::None => None,
            DecoderAttention::AsppDeformable => Some(AsppDeformable::from_loader(
                &wl.pp("dec_att"),
                inter_channels,
                inter_channels,
                cfg.aspp_mid_channels,
                &cfg.aspp_parallel_block_sizes,
                cfg.use_batch_norm,
            )?),
        };
        let conv_out = load_conv2d_bf16(
            wl,
            "conv_out",
            Conv2dConfig::new(inter_channels, out_channels, (3, 3))
                .with_padding((1, 1))
                .with_bias(true),
        )?;
        let bn_out = if cfg.use_batch_norm {
            Some(BatchNorm2d::from_loader(
                wl,
                "bn_out",
                out_channels,
                BATCH_NORM_EPS,
            )?)
        } else {
            None
        };
        Ok(Self {
            conv_in,
            bn_in,
            dec_att,
            conv_out,
            bn_out,
        })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let mut h = self.conv_in.forward(ctx, x)?;
        if let Some(ref bn_in) = self.bn_in {
            h = bn_in.forward(ctx, &h)?;
        }
        h = apply_relu(ctx, &h)?;
        if let Some(ref att) = self.dec_att {
            h = att.forward(ctx, &h)?;
        }
        h = self.conv_out.forward(ctx, &h)?;
        if let Some(ref bn_out) = self.bn_out {
            h = bn_out.forward(ctx, &h)?;
        }
        Ok(h)
    }
}

/// Eval-mode gradient refinement attention gate (`gdt_convs_{k}` + `gdt_convs_attn_{k}`).
///
/// Training-only `gdt_convs_pred_{k}` is intentionally not loaded.
#[derive(Debug, Clone)]
pub struct GdtGate {
    pub conv: nn::Conv2d,
    pub bn: Option<BatchNorm2d>,
    pub attn_conv: nn::Conv2d,
}

impl GdtGate {
    pub fn from_loader(
        wl: &WeightLoader,
        stage: usize,
        in_channels: usize,
        gdt_channels: usize,
        use_bn: bool,
    ) -> Result<Self> {
        let gdt_wl = wl.pp(format!("gdt_convs_{stage}"));
        let conv = load_conv2d_bf16(
            &gdt_wl,
            "0",
            Conv2dConfig::new(in_channels, gdt_channels, (3, 3))
                .with_padding((1, 1))
                .with_bias(true),
        )?;
        let bn = if use_bn {
            Some(BatchNorm2d::from_loader(
                &gdt_wl,
                "1",
                gdt_channels,
                BATCH_NORM_EPS,
            )?)
        } else {
            None
        };
        let attn_wl = wl.pp(format!("gdt_convs_attn_{stage}"));
        let attn_conv = load_conv2d_bf16(
            &attn_wl,
            "0",
            Conv2dConfig::new(gdt_channels, 1, (1, 1)).with_bias(true),
        )?;
        Ok(Self {
            conv,
            bn,
            attn_conv,
        })
    }

    /// Compute `p * sigmoid(attn_conv(ReLU(bn(conv(p)))))`.
    pub fn forward(&self, ctx: &StepCtx, p: &Tensor) -> Result<Tensor> {
        let mut g = self.conv.forward(ctx, p)?;
        if let Some(ref bn) = self.bn {
            g = bn.forward(ctx, &g)?;
        }
        g = apply_relu(ctx, &g)?;
        let attn = self.attn_conv.forward(ctx, &g)?;
        let gate = apply_sigmoid(ctx, &attn)?;
        mul_spatial_gate_f32(ctx, p, &gate)
    }
}

/// Complete BiRefNet multi-scale decoder (`decoder.*`).
#[derive(Debug, Clone)]
pub struct BiRefNetDecoder {
    pub ipt_blocks: Option<[SimpleConvs; 5]>,
    pub dec_ipt_split: bool,
    pub decoder_block4: BasicDecBlk,
    pub decoder_block3: BasicDecBlk,
    pub decoder_block2: BasicDecBlk,
    pub decoder_block1: BasicDecBlk,
    pub lateral_block4: BasicLatBlk,
    pub lateral_block3: BasicLatBlk,
    pub lateral_block2: BasicLatBlk,
    pub gdt_gates: Option<[GdtGate; 3]>,
    pub conv_out1: nn::Conv2d,
}

impl BiRefNetDecoder {
    pub fn from_loader(wl: &WeightLoader, cfg: &BiRefNetConfig) -> Result<Self> {
        cfg.validate()?;
        let ch = cfg.lateral_channels()?;
        let ipt_dims = cfg.ipt_block_channels()?;

        let ipt_blocks = if cfg.dec_ipt {
            let b5 = SimpleConvs::from_loader(
                &wl.pp("ipt_blk5"),
                ipt_dims[0].0,
                ipt_dims[0].1,
                cfg.ipt_inter_channels,
            )?;
            let b4 = SimpleConvs::from_loader(
                &wl.pp("ipt_blk4"),
                ipt_dims[1].0,
                ipt_dims[1].1,
                cfg.ipt_inter_channels,
            )?;
            let b3 = SimpleConvs::from_loader(
                &wl.pp("ipt_blk3"),
                ipt_dims[2].0,
                ipt_dims[2].1,
                cfg.ipt_inter_channels,
            )?;
            let b2 = SimpleConvs::from_loader(
                &wl.pp("ipt_blk2"),
                ipt_dims[3].0,
                ipt_dims[3].1,
                cfg.ipt_inter_channels,
            )?;
            let b1 = SimpleConvs::from_loader(
                &wl.pp("ipt_blk1"),
                ipt_dims[4].0,
                ipt_dims[4].1,
                cfg.ipt_inter_channels,
            )?;
            Some([b5, b4, b3, b2, b1])
        } else {
            None
        };

        let ipt_out = |idx: usize| if cfg.dec_ipt { ipt_dims[idx].1 } else { 0 };

        let decoder_block4 =
            BasicDecBlk::from_loader(&wl.pp("decoder_block4"), ch[0] + ipt_out(0), ch[1], cfg)?;
        let decoder_block3 =
            BasicDecBlk::from_loader(&wl.pp("decoder_block3"), ch[1] + ipt_out(1), ch[2], cfg)?;
        let decoder_block2 =
            BasicDecBlk::from_loader(&wl.pp("decoder_block2"), ch[2] + ipt_out(2), ch[3], cfg)?;
        let decoder_block1 = BasicDecBlk::from_loader(
            &wl.pp("decoder_block1"),
            ch[3] + ipt_out(3),
            ch[3] / 2,
            cfg,
        )?;

        let lateral_block4 = BasicLatBlk::from_loader(&wl.pp("lateral_block4"), ch[1], ch[1])?;
        let lateral_block3 = BasicLatBlk::from_loader(&wl.pp("lateral_block3"), ch[2], ch[2])?;
        let lateral_block2 = BasicLatBlk::from_loader(&wl.pp("lateral_block2"), ch[3], ch[3])?;

        let gdt_gates = if cfg.out_ref {
            let g4 = GdtGate::from_loader(wl, 4, ch[1], cfg.gdt_channels, cfg.use_batch_norm)?;
            let g3 = GdtGate::from_loader(wl, 3, ch[2], cfg.gdt_channels, cfg.use_batch_norm)?;
            let g2 = GdtGate::from_loader(wl, 2, ch[3], cfg.gdt_channels, cfg.use_batch_norm)?;
            Some([g4, g3, g2])
        } else {
            None
        };

        let conv_out1 = load_conv2d_bf16(
            &wl.pp("conv_out1"),
            "0",
            Conv2dConfig::new(ch[3] / 2 + ipt_out(4), 1, (1, 1)).with_bias(true),
        )?;

        Ok(Self {
            ipt_blocks,
            dec_ipt_split: cfg.dec_ipt_split,
            decoder_block4,
            decoder_block3,
            decoder_block2,
            decoder_block1,
            lateral_block4,
            lateral_block3,
            lateral_block2,
            gdt_gates,
            conv_out1,
        })
    }

    fn inject_input(
        &self,
        ctx: &StepCtx,
        x_img: &Tensor,
        feat: Tensor,
        ipt_idx: usize,
    ) -> Result<Tensor> {
        let Some(ref ipts) = self.ipt_blocks else {
            return Ok(feat);
        };
        let target_h = feat.dim(2)?;
        let target_w = feat.dim(3)?;
        let patches = if self.dec_ipt_split {
            image2patches_split(ctx, x_img, target_h, target_w)?
        } else {
            x_img.clone()
        };
        let patches = bilinear_interpolate_nchw(ctx, &patches, target_h, target_w, true)?;
        let injected = ipts[ipt_idx].forward(ctx, &patches)?;
        nn::cat(ctx, &[&feat, &injected], 1)
    }

    /// Execute the 4-stage decoder pyramid and return raw alpha logits `[B, 1, H, W]`.
    pub fn forward(
        &self,
        ctx: &StepCtx,
        x_img: &Tensor,
        x1: &Tensor,
        x2: &Tensor,
        x3: &Tensor,
        x4: Tensor,
    ) -> Result<Tensor> {
        let x4 = self.inject_input(ctx, x_img, x4, 0)?;
        let mut p4 = self.decoder_block4.forward(ctx, &x4)?;
        if let Some(ref gdt) = self.gdt_gates {
            p4 = gdt[0].forward(ctx, &p4)?;
        }
        let up4 = bilinear_interpolate_nchw(ctx, &p4, x3.dim(2)?, x3.dim(3)?, true)?;
        let lat4 = self.lateral_block4.forward(ctx, x3)?;
        let p3_in = add_tensors_f32(ctx, &up4, &lat4)?;

        let p3_in = self.inject_input(ctx, x_img, p3_in, 1)?;
        let mut p3 = self.decoder_block3.forward(ctx, &p3_in)?;
        if let Some(ref gdt) = self.gdt_gates {
            p3 = gdt[1].forward(ctx, &p3)?;
        }
        let up3 = bilinear_interpolate_nchw(ctx, &p3, x2.dim(2)?, x2.dim(3)?, true)?;
        let lat3 = self.lateral_block3.forward(ctx, x2)?;
        let p2_in = add_tensors_f32(ctx, &up3, &lat3)?;

        let p2_in = self.inject_input(ctx, x_img, p2_in, 2)?;
        let mut p2 = self.decoder_block2.forward(ctx, &p2_in)?;
        if let Some(ref gdt) = self.gdt_gates {
            p2 = gdt[2].forward(ctx, &p2)?;
        }
        let up2 = bilinear_interpolate_nchw(ctx, &p2, x1.dim(2)?, x1.dim(3)?, true)?;
        let lat2 = self.lateral_block2.forward(ctx, x1)?;
        let p1_in = add_tensors_f32(ctx, &up2, &lat2)?;

        let p1_in = self.inject_input(ctx, x_img, p1_in, 3)?;
        let p1 = self.decoder_block1.forward(ctx, &p1_in)?;
        let p1_up = bilinear_interpolate_nchw(ctx, &p1, x_img.dim(2)?, x_img.dim(3)?, true)?;
        let p1_final = self.inject_input(ctx, x_img, p1_up, 4)?;
        self.conv_out1.forward(ctx, &p1_final)
    }
}
