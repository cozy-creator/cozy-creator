//! BiRefNet architecture configuration, upfront validation, and `cozytensors/2` deserialization.
//!
//! Mirrors `packages/birefnet/birefnet/upstream/birefnet.py` (`BiRefNet-general` / `swin_v1_l`,
//! `zhengpeng7/birefnet@0.1.0`).

use serde::{Deserialize, Serialize};
use strassen::author::{AuthorError, MemoryWeightResolver, WeightSlot};
use strassen::exec::WeightEncoding;
use strassen::prelude::{DType, Layout, Ops, TensorDesc};
use strassen::{Error, Result};

macro_rules! ensure_cfg {
    ($cond:expr, $($arg:tt)+) => {
        if !($cond) {
            return Err(Error::Config(format!($($arg)+)));
        }
    };
}

/// Default single-component checkpoint namespace (`file.safetensors:model`).
pub const COMPONENT_NAME: &str = "model";

/// Default BiRefNet model identifier matching `packages/birefnet/birefnet/__init__.py`.
pub const DEFAULT_MODEL_ID: &str = "zhengpeng7/birefnet@0.1.0";

/// Canonical ImageNet channel mean (`torchvision.transforms.Normalize`).
pub const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];

/// Canonical ImageNet channel std (`torchvision.transforms.Normalize`).
pub const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Canonical square inference resolution (`1024 × 1024`).
pub const CANONICAL_INPUT_SIZE: usize = 1024;

/// Canonical parallel deformable branch kernel sizes in `ASPPDeformable`.
pub const CANONICAL_ASPP_PARALLEL_SIZES: [usize; 3] = [1, 3, 7];

/// Multi-scale input fusion mode in `BiRefNet::forward_enc`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MulScaleInput {
    None,
    Add,
    Cat,
}

/// Intermediate channel policy inside `BasicDecBlk`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecChannelsInter {
    Fixed,
    Adap,
}

/// Lateral block topology (`BasicLatBlk`: 1×1 convolution).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LatBlock {
    BasicLatBlk,
}

/// Attention module placed inside `BasicDecBlk`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecoderAttention {
    None,
    AsppDeformable,
}

/// Encoder-to-decoder squeeze module (`self.squeeze_module` sequential blocks).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SqueezeBlock {
    None,
    BasicDecBlk(usize),
    AsppDeformable(usize),
}

/// Complete hyperparameters for BiRefNet (`Swin-L` + `ASPPDeformable` + `BiRefNet` Decoder).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BiRefNetConfig {
    pub in_channels: usize,
    pub patch_size: usize,
    pub embed_dim: usize,
    pub depths: [usize; 4],
    pub num_heads: [usize; 4],
    pub window_size: usize,
    pub mlp_ratio: f64,
    pub qkv_bias: bool,
    pub patch_norm: bool,
    pub cxt_num: usize,
    pub mul_scl_ipt: MulScaleInput,
    pub dec_channels_inter: DecChannelsInter,
    pub dec_inter_channels: usize,
    pub lat_blk: LatBlock,
    pub dec_att: DecoderAttention,
    pub aspp_mid_channels: usize,
    pub aspp_parallel_block_sizes: Vec<usize>,
    pub squeeze_block: SqueezeBlock,
    pub dec_ipt: bool,
    pub dec_ipt_split: bool,
    pub ipt_inter_channels: usize,
    pub ms_supervision: bool,
    pub out_ref: bool,
    pub gdt_channels: usize,
    pub use_batch_norm: bool,
    pub input_size: usize,
    pub imagenet_mean: [f32; 3],
    pub imagenet_std: [f32; 3],
}

impl Default for BiRefNetConfig {
    /// Canonical `BiRefNet-general` (`swin_v1_l`, `1024×1024`, `zhengpeng7/birefnet@0.1.0`).
    fn default() -> Self {
        Self {
            in_channels: 3,
            patch_size: 4,
            embed_dim: 192,
            depths: [2, 2, 18, 2],
            num_heads: [6, 12, 24, 48],
            window_size: 12,
            mlp_ratio: 4.0,
            qkv_bias: true,
            patch_norm: true,
            cxt_num: 3,
            mul_scl_ipt: MulScaleInput::Cat,
            dec_channels_inter: DecChannelsInter::Fixed,
            dec_inter_channels: 64,
            lat_blk: LatBlock::BasicLatBlk,
            dec_att: DecoderAttention::AsppDeformable,
            aspp_mid_channels: 256,
            aspp_parallel_block_sizes: CANONICAL_ASPP_PARALLEL_SIZES.to_vec(),
            squeeze_block: SqueezeBlock::BasicDecBlk(1),
            dec_ipt: true,
            dec_ipt_split: true,
            ipt_inter_channels: 64,
            ms_supervision: true,
            out_ref: true,
            gdt_channels: 16,
            use_batch_norm: true,
            input_size: CANONICAL_INPUT_SIZE,
            imagenet_mean: IMAGENET_MEAN,
            imagenet_std: IMAGENET_STD,
        }
    }
}

impl BiRefNetConfig {
    /// Backbone output channel counts `[stage0, stage1, stage2, stage3]` (`[192, 384, 768, 1536]`).
    #[inline]
    pub fn backbone_stage_dims(&self) -> Result<[usize; 4]> {
        let d0 = self.embed_dim;
        let d1 = d0
            .checked_mul(2)
            .ok_or_else(|| Error::Config("BiRefNet embed_dim * 2 overflow".into()))?;
        let d2 = d1
            .checked_mul(2)
            .ok_or_else(|| Error::Config("BiRefNet embed_dim * 4 overflow".into()))?;
        let d3 = d2
            .checked_mul(2)
            .ok_or_else(|| Error::Config("BiRefNet embed_dim * 8 overflow".into()))?;
        Ok([d0, d1, d2, d3])
    }

    /// Decoder lateral channel schedule `[c0, c1, c2, c3]` (coarsest `x4` -> finest `x1`).
    pub fn lateral_channels(&self) -> Result<[usize; 4]> {
        let [d0, d1, d2, d3] = self.backbone_stage_dims()?;
        let mult = if self.mul_scl_ipt == MulScaleInput::Cat { 2 } else { 1 };
        let mul = |d: usize| {
            d.checked_mul(mult)
                .ok_or_else(|| Error::Config("BiRefNet lateral_channels overflow".into()))
        };
        Ok([mul(d3)?, mul(d2)?, mul(d1)?, mul(d0)?])
    }

    /// Encoder context skip channel widths concatenated before `x4` (`[x1, x2, x3][-cxt_num:]`).
    pub fn cxt_channels(&self) -> Result<Vec<usize>> {
        ensure_cfg!(
            self.cxt_num <= 3,
            "BiRefNet cxt_num must be in 0..=3, got {}",
            self.cxt_num
        );
        let ch = self.lateral_channels()?;
        let ordered = [ch[3], ch[2], ch[1]];
        Ok(ordered[3 - self.cxt_num..].to_vec())
    }

    /// Input channel count entering `squeeze_module` (`channels[0] + sum(cxt)`).
    pub fn squeeze_in_channels(&self) -> Result<usize> {
        let ch = self.lateral_channels()?;
        self.cxt_channels()?.into_iter().try_fold(ch[0], |acc, c| {
            acc.checked_add(c)
                .ok_or_else(|| Error::Config("BiRefNet squeeze_in_channels overflow".into()))
        })
    }

    /// Intermediate channels for a `BasicDecBlk` with `in_channels`.
    pub fn decoder_inter_channels(&self, in_channels: usize) -> Result<usize> {
        let inter = match self.dec_channels_inter {
            DecChannelsInter::Fixed => self.dec_inter_channels,
            DecChannelsInter::Adap => in_channels / 4,
        };
        ensure_cfg!(
            inter > 0,
            "BiRefNet BasicDecBlk inter_channels resolved to 0 for in_channels={in_channels}"
        );
        Ok(inter)
    }

    /// Input and output channel dimensions for `ipt_blk5..1` (`[(in_ch, out_ch); 5]`).
    pub fn ipt_block_channels(&self) -> Result<[(usize, usize); 5]> {
        let ch = self.lateral_channels()?;
        let c_in = self.in_channels;
        let in_ch = |pow2: u32| -> Result<usize> {
            if self.dec_ipt_split {
                1usize
                    .checked_shl(pow2)
                    .and_then(|f| f.checked_mul(c_in))
                    .ok_or_else(|| Error::Config("BiRefNet ipt_blk in_channels overflow".into()))
            } else {
                Ok(c_in)
            }
        };
        Ok([
            (in_ch(10)?, ch[0] / 8),
            (in_ch(8)?, ch[0] / 8),
            (in_ch(6)?, ch[1] / 8),
            (in_ch(4)?, ch[2] / 8),
            (in_ch(0)?, ch[3] / 8),
        ])
    }

    /// Validate all architectural invariants upfront (zero panicking on invalid dims/overflows).
    pub fn validate(&self) -> Result<()> {
        ensure_cfg!(
            self.in_channels > 0 && self.patch_size > 0 && self.embed_dim > 0 && self.window_size >= 2,
            "BiRefNet requires positive in_channels/patch_size/embed_dim and window_size >= 2"
        );
        ensure_cfg!(
            self.mlp_ratio.is_finite() && self.mlp_ratio > 0.0,
            "BiRefNet mlp_ratio must be finite and > 0, got {}",
            self.mlp_ratio
        );
        for (stage, (&dim, (&depth, &heads))) in self
            .backbone_stage_dims()?
            .iter()
            .zip(self.depths.iter().zip(self.num_heads.iter()))
            .enumerate()
        {
            let mlp_h = (dim as f64) * self.mlp_ratio;
            ensure_cfg!(
                depth > 0
                    && heads > 0
                    && dim.is_multiple_of(heads)
                    && mlp_h.is_finite()
                    && (1.0..=(usize::MAX as f64)).contains(&mlp_h)
                    && (mlp_h as usize) > 0,
                "BiRefNet stage {stage} invalid (dim={dim}, depth={depth}, heads={heads}, mlp_h={mlp_h})"
            );
        }

        let ch = self.lateral_channels()?;
        ensure_cfg!(ch[3] / 2 > 0, "BiRefNet finest lateral channels {} must be >= 2", ch[3]);
        let ipt_outs = if self.dec_ipt {
            ensure_cfg!(self.ipt_inter_channels > 0, "BiRefNet ipt_inter_channels must be >= 1");
            let ipt = self.ipt_block_channels()?;
            ensure_cfg!(
                ipt.iter().all(|&(ic, oc)| ic > 0 && oc > 0),
                "BiRefNet ipt_blk resolved to zero channels; increase embed_dim"
            );
            [ipt[0].1, ipt[1].1, ipt[2].1, ipt[3].1]
        } else {
            [0; 4]
        };

        let squeeze_in = self.squeeze_in_channels()?;
        match self.squeeze_block {
            SqueezeBlock::None => {}
            SqueezeBlock::BasicDecBlk(n) => {
                ensure_cfg!(n > 0, "BiRefNet SqueezeBlock::BasicDecBlk repeat count must be >= 1");
                let _ = self.decoder_inter_channels(squeeze_in)?;
            }
            SqueezeBlock::AsppDeformable(n) => {
                ensure_cfg!(n > 0, "BiRefNet SqueezeBlock::AsppDeformable repeat count must be >= 1");
            }
        }
        for i in 0..4 {
            let in_c = ch[i]
                .checked_add(ipt_outs[i])
                .ok_or_else(|| Error::Config("BiRefNet decoder block channel overflow".into()))?;
            let _ = self.decoder_inter_channels(in_c)?;
        }

        if self.dec_att == DecoderAttention::AsppDeformable
            || matches!(self.squeeze_block, SqueezeBlock::AsppDeformable(_))
        {
            ensure_cfg!(
                self.aspp_mid_channels > 0
                    && !self.aspp_parallel_block_sizes.is_empty()
                    && self
                        .aspp_parallel_block_sizes
                        .iter()
                        .all(|&k| k > 0 && !k.is_multiple_of(2)),
                "BiRefNet ASPPDeformable requires positive aspp_mid_channels and non-empty odd kernel sizes"
            );
        }
        ensure_cfg!(
            !self.out_ref || (self.ms_supervision && self.gdt_channels > 0),
            "BiRefNet out_ref requires ms_supervision = true and gdt_channels >= 1"
        );

        let min_divisor = self
            .patch_size
            .checked_mul(8)
            .ok_or_else(|| Error::Config("BiRefNet patch_size * 8 overflow".into()))?;
        ensure_cfg!(
            self.input_size > 0 && self.input_size.is_multiple_of(min_divisor),
            "BiRefNet input_size ({}) must be a positive multiple of {min_divisor}",
            self.input_size
        );
        ensure_cfg!(
            !(self.dec_ipt && self.dec_ipt_split && self.patch_size != 4),
            "BiRefNet dec_ipt_split assumes patch_size == 4, got {}",
            self.patch_size
        );
        ensure_cfg!(
            self.imagenet_mean.iter().all(|m| m.is_finite())
                && self.imagenet_std.iter().all(|s| s.is_finite() && *s > 0.0),
            "BiRefNet imagenet_mean must be finite and imagenet_std must be finite and > 0"
        );
        Ok(())
    }

    /// Classify checkpoint keys intentionally unused at eval time and cleanly skipped:
    /// training-only supervision/gradient heads (`decoder.conv_ms_spvn_*`,
    /// `decoder.gdt_convs_pred_*`), PyTorch `num_batches_tracked`, and deterministic
    /// `relative_position_index` buffers.
    pub fn is_eval_unused_key(key: &str) -> bool {
        key.starts_with("decoder.conv_ms_spvn_")
            || key.starts_with("decoder.gdt_convs_pred_")
            || key.ends_with(".num_batches_tracked")
            || key.ends_with(".attn.relative_position_index")
    }

    /// Target dense-float dtype for mounting BiRefNet checkpoint tensors (`DType::F32` for
    /// Swin `relative_position_bias_table` and eval `BatchNorm2d` affine/stat 4-tuples,
    /// `DType::Bf16` for all Conv2d / DeformConv2d / Linear / LayerNorm weights).
    pub fn dense_weight_dtype(key: &str) -> DType {
        if key.ends_with(".relative_position_bias_table") {
            return DType::F32;
        }
        let Some((stem, leaf)) = key.rsplit_once('.') else {
            return DType::Bf16;
        };
        if !matches!(leaf, "weight" | "bias" | "running_mean" | "running_var") {
            return DType::Bf16;
        }
        let is_bn_stem = stem.ends_with(".bn")
            || stem.ends_with(".bn1")
            || stem.ends_with(".bn_in")
            || stem.ends_with(".bn_out")
            || stem.ends_with(".global_avg_pool.2")
            || (stem.starts_with("decoder.gdt_convs_") && stem.ends_with(".1"));
        if is_bn_stem {
            DType::F32
        } else {
            DType::Bf16
        }
    }

    /// Verify via graph recording that every eval-mode weight tensor required by this
    /// configuration exists in `component` with matching shape.
    pub fn validate_component_weights(&self, component: &tensorfs::format::Component) -> Result<()> {
        let mut resolver = MemoryWeightResolver::new().with_strict_slots(true);
        for t in &component.tensors {
            if Self::is_eval_unused_key(&t.key) {
                continue;
            }
            let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
            let enc = match Self::dense_weight_dtype(&t.key) {
                DType::F32 => WeightEncoding::F32,
                _ => WeightEncoding::Bf16,
            };
            resolver
                .insert_shaped(WeightSlot::DEFAULT, t.key.clone(), shape, enc)
                .map_err(|e| Error::Config(e.to_string()))?;
        }
        let in_desc = TensorDesc::new(
            vec![1, self.in_channels, self.input_size, self.input_size],
            DType::Bf16,
            Layout::Nchw,
        );
        Ops::record(&[("image", in_desc)], &resolver, |ops, ins| {
            crate::model::birefnet_logits_forward(ops, ins[0], self, false)
        })
        .map(|_| ())
        .map_err(|err| match err {
            AuthorError::Cancelled => Error::Cancelled,
            AuthorError::Strassen(e) => e,
            other => Error::Config(other.to_string()),
        })
    }

    /// Deserialize and validate [`BiRefNetConfig`] directly from a `cozytensors/2` component's
    /// canonical typed `config` JSON, verifying via graph recording that every required eval
    /// tensor is present with matching shape.
    pub fn from_config(component: &tensorfs::format::Component) -> Result<Self> {
        ensure_cfg!(
            !component.config.is_empty(),
            "BiRefNet component {:?} has empty config; {}",
            component.name,
            tensorfs::format::V2_REQUIRED_ERROR
        );
        let cfg: Self = component.config_as().map_err(|e| {
            Error::Config(format!(
                "invalid BiRefNetConfig in cozytensors/2 component {:?}: {e}",
                component.name
            ))
        })?;
        cfg.validate()?;
        cfg.validate_component_weights(component)?;
        Ok(cfg)
    }

    /// Resolve [`BiRefNetConfig`] from a `cozytensors/2` [`Header`], refusing legacy
    /// `cozytensors/1` headers loudly and verifying the component's canonical `arch` tag.
    pub fn from_v2_header(
        header: &tensorfs::format::Header,
        component_name: &str,
    ) -> Result<Self> {
        if !header.is_v2() {
            return Err(Error::Weights(tensorfs::format::V2_REQUIRED_ERROR.into()));
        }
        let comp = header.component(component_name).ok_or_else(|| {
            Error::Weights(format!(
                "birefnet checkpoint missing component {component_name:?}"
            ))
        })?;
        if header.component_arch(component_name) != Some(tensorfs::format::COZY_ARCH_BIREFNET) {
            return Err(Error::Weights(format!(
                "component {component_name:?} has arch {:?}, expected {:?}",
                header.component_arch(component_name),
                tensorfs::format::COZY_ARCH_BIREFNET
            )));
        }
        Self::from_config(comp)
    }
}
