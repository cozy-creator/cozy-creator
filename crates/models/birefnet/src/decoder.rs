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
    bilinear_interpolate_nchw, load_conv2d_bf16, mul_spatial_gate_f32,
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
    // GPU/CPU-native 6D view + permute + copy_strided:
    // [B, C, grid_h, ref_h, grid_w, ref_w] -> [B, C, grid_h, grid_w, ref_h, ref_w]
    ctx.scoped_out([b, c_out, ref_h, ref_w], image.dtype(), |s, dst| {
        let x_c = nn::contiguous(s, image)?;
        let reshaped = x_c.view([b, c, grid_h, ref_h, grid_w, ref_w])?;
        let permuted = reshaped.permute(&[0, 1, 2, 4, 3, 5])?;
        let mut dst_6d = dst.view([b, c, grid_h, grid_w, ref_h, ref_w])?;
        nn::copy_into(s, &permuted, &mut dst_6d)
    })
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
        let [b, _, h, w] = [x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?];
        let out_ch = self.conv_out.config.out_channels;
        ctx.scoped_out([b, out_ch, h, w], x.dtype(), |s, dst| {
            let h1 = self.conv1.forward(s, x)?;
            let out = self.conv_out.forward(s, &h1)?;
            nn::copy_into(s, &out, dst)
        })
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
        let [b, _, h_in, w_in] = [x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?];
        let out_ch = self.conv_out.config.out_channels;
        ctx.scoped_out([b, out_ch, h_in, w_in], x.dtype(), |s, dst| {
            let mut h = self.conv_in.forward(s, x)?;
            if let Some(ref bn_in) = self.bn_in {
                h = bn_in.forward(s, &h)?;
            }
            h = apply_relu(s, &h)?;
            if let Some(ref att) = self.dec_att {
                h = att.forward(s, &h)?;
            }
            h = self.conv_out.forward(s, &h)?;
            if let Some(ref bn_out) = self.bn_out {
                h = bn_out.forward(s, &h)?;
            }
            nn::copy_into(s, &h, dst)
        })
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
        ctx.scoped_out(p.dim_vec(), p.dtype(), |s, dst| {
            let mut g = self.conv.forward(s, p)?;
            if let Some(ref bn) = self.bn {
                g = bn.forward(s, &g)?;
            }
            g = apply_relu(s, &g)?;
            let attn = self.attn_conv.forward(s, &g)?;
            let gate = apply_sigmoid(s, &attn)?;
            let out = mul_spatial_gate_f32(s, p, &gate)?;
            nn::copy_into(s, &out, dst)
        })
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
        let b = feat.dim(0)?;
        let feat_c = feat.dim(1)?;
        let target_h = feat.dim(2)?;
        let target_w = feat.dim(3)?;
        let inj_c = ipts[ipt_idx].conv_out.config.out_channels;
        ctx.scoped_out([b, feat_c + inj_c, target_h, target_w], feat.dtype(), |s, dst| {
            let patches = if self.dec_ipt_split {
                image2patches_split(s, x_img, target_h, target_w)?
            } else {
                x_img.clone()
            };
            let patches = bilinear_interpolate_nchw(s, &patches, target_h, target_w, true)?;
            let injected = ipts[ipt_idx].forward(s, &patches)?;
            let cat = nn::cat(s, &[&feat, &injected], 1)?;
            nn::copy_into(s, &cat, dst)
        })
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
        let b = x_img.dim(0)?;
        let img_h = x_img.dim(2)?;
        let img_w = x_img.dim(3)?;
        ctx.scoped_out([b, 1, img_h, img_w], x4.dtype(), |s, dst| {
            let p3_in = s.scoped_out(x3.dim_vec(), x4.dtype(), |s2, dst3| {
                let x4_in = self.inject_input(s2, x_img, x4, 0)?;
                let mut p4 = self.decoder_block4.forward(s2, &x4_in)?;
                if let Some(ref gdt) = self.gdt_gates {
                    p4 = gdt[0].forward(s2, &p4)?;
                }
                let up4 = bilinear_interpolate_nchw(s2, &p4, x3.dim(2)?, x3.dim(3)?, true)?;
                let lat4 = self.lateral_block4.forward(s2, x3)?;
                let sum = add_tensors_f32(s2, &up4, &lat4)?;
                nn::copy_into(s2, &sum, dst3)
            })?;

            let p2_in = s.scoped_out(x2.dim_vec(), p3_in.dtype(), |s2, dst2| {
                let p3_in = self.inject_input(s2, x_img, p3_in, 1)?;
                let mut p3 = self.decoder_block3.forward(s2, &p3_in)?;
                if let Some(ref gdt) = self.gdt_gates {
                    p3 = gdt[1].forward(s2, &p3)?;
                }
                let up3 = bilinear_interpolate_nchw(s2, &p3, x2.dim(2)?, x2.dim(3)?, true)?;
                let lat3 = self.lateral_block3.forward(s2, x2)?;
                let sum = add_tensors_f32(s2, &up3, &lat3)?;
                nn::copy_into(s2, &sum, dst2)
            })?;

            let p1_in = s.scoped_out(x1.dim_vec(), p2_in.dtype(), |s2, dst1| {
                let p2_in = self.inject_input(s2, x_img, p2_in, 2)?;
                let mut p2 = self.decoder_block2.forward(s2, &p2_in)?;
                if let Some(ref gdt) = self.gdt_gates {
                    p2 = gdt[2].forward(s2, &p2)?;
                }
                let up2 = bilinear_interpolate_nchw(s2, &p2, x1.dim(2)?, x1.dim(3)?, true)?;
                let lat2 = self.lateral_block2.forward(s2, x1)?;
                let sum = add_tensors_f32(s2, &up2, &lat2)?;
                nn::copy_into(s2, &sum, dst1)
            })?;

            let p1_in = self.inject_input(s, x_img, p1_in, 3)?;
            let p1 = self.decoder_block1.forward(s, &p1_in)?;
            let p1_up = bilinear_interpolate_nchw(s, &p1, img_h, img_w, true)?;
            let p1_final = self.inject_input(s, x_img, p1_up, 4)?;
            let logits = self.conv_out1.forward(s, &p1_final)?;
            nn::copy_into(s, &logits, dst)
        })
    }
}
