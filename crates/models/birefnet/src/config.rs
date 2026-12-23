//! BiRefNet architecture configuration, upfront validation, and canonical eval manifest auditing.
//!
//! Mirrors `packages/birefnet/birefnet/upstream/birefnet.py` (`BiRefNet-general` / `swin_v1_l`,
//! `zhengpeng7/birefnet@0.1.0`).

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use strassen::author::{AuthorError, ProbeWeightResolver};
use strassen::exec::{OpGraph, OpKind};
use strassen::prelude::{DType, Layout, Ops, TensorDesc};
use strassen::{Error, Result};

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
    /// Single-scale encoder pass only.
    None,
    /// Run backbone at `1.0×` and `0.5×` resolutions and elementwise-add upsampled `0.5×` features.
    Add,
    /// Run backbone at `1.0×` and `0.5×` resolutions and channel-concatenate upsampled `0.5×` features.
    Cat,
}

/// Intermediate channel policy inside `BasicDecBlk`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecChannelsInter {
    /// Fixed intermediate width (`64` in canonical `BiRefNet-general`).
    Fixed,
    /// Adaptive intermediate width (`in_channels / 4`).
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
    /// No attention bottleneck inside `BasicDecBlk`.
    None,
    /// Multi-branch modulated deformable ASPP (`ASPPDeformable`).
    AsppDeformable,
}

/// Encoder-to-decoder squeeze module (`self.squeeze_module` sequential blocks).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SqueezeBlock {
    /// No squeeze module between encoder and decoder.
    None,
    /// `N` sequential `BasicDecBlk` modules (canonical `BiRefNet-general` uses `BasicDecBlk(1)`,
    /// which contains `dec_att = ASPPDeformable`).
    BasicDecBlk(usize),
    /// `N` sequential standalone `ASPPDeformable` modules.
    AsppDeformable(usize),
}

/// Complete hyperparameters for BiRefNet (`Swin-L` + `ASPPDeformable` + `BiRefNet` Decoder).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BiRefNetConfig {
    /// Input RGB channels (`3`).
    pub in_channels: usize,
    /// Patch embedding stride / kernel size (`4` for Swin).
    pub patch_size: usize,
    /// Stage-0 embedding width (`192` for `swin_v1_l`).
    pub embed_dim: usize,
    /// Transformer block count per Swin stage (`[2, 2, 18, 2]` for `swin_v1_l`).
    pub depths: [usize; 4],
    /// Attention heads per Swin stage (`[6, 12, 24, 48]` for `swin_v1_l`).
    pub num_heads: [usize; 4],
    /// Local window size `M` for W-MSA / SW-MSA (`12` for `swin_v1_l`).
    pub window_size: usize,
    /// Swin FFN expansion ratio (`4.0`).
    pub mlp_ratio: f64,
    /// Additive bias on QKV linear projections (`true`).
    pub qkv_bias: bool,
    /// Apply LayerNorm after PatchEmbed (`true`).
    pub patch_norm: bool,
    /// Number of multi-scale encoder context skip connections concatenated into `x4` (`0..=3`, canonical `3`).
    pub cxt_num: usize,
    /// Multi-scale input fusion mode (`MulScaleInput::Cat`).
    pub mul_scl_ipt: MulScaleInput,
    /// Decoder block intermediate channel rule (`Fixed` vs `Adap`).
    pub dec_channels_inter: DecChannelsInter,
    /// Fixed intermediate channel count when `dec_channels_inter == Fixed` (`64`).
    pub dec_inter_channels: usize,
    /// Lateral skip block variant (`LatBlock::BasicLatBlk`).
    pub lat_blk: LatBlock,
    /// Attention module inside `BasicDecBlk` (`DecoderAttention::AsppDeformable`).
    pub dec_att: DecoderAttention,
    /// Per-branch hidden width inside `ASPPDeformable` (`256` canonical).
    pub aspp_mid_channels: usize,
    /// Parallel deformable branch kernel sizes inside `ASPPDeformable` (`[1, 3, 7]` canonical).
    pub aspp_parallel_block_sizes: Vec<usize>,
    /// Squeeze block applied to context-fused `x4` (`BasicDecBlk(1)` canonical).
    pub squeeze_block: SqueezeBlock,
    /// Enable `SimpleConvs` input-image skip injectors (`ipt_blk5..1`).
    pub dec_ipt: bool,
    /// Split input image via `image2patches` space-to-depth before `ipt_blk5..1` (`true`).
    pub dec_ipt_split: bool,
    /// Hidden channel count inside `SimpleConvs` (`64` canonical).
    pub ipt_inter_channels: usize,
    /// Checkpoint includes training-only multi-scale supervision heads `conv_ms_spvn_{4,3,2}`
    /// (always skipped at eval).
    pub ms_supervision: bool,
    /// Enable gradient refinement attention gates `gdt_convs_{4,3,2}` + `gdt_convs_attn_{4,3,2}`
    /// (while skipping training-only `gdt_convs_pred_{4,3,2}` at eval).
    pub out_ref: bool,
    /// Intermediate channels in `gdt_convs_{4,3,2}` (`16` canonical).
    pub gdt_channels: usize,
    /// Enable eval-mode `BatchNorm2d` layers (matches upstream `batch_size > 1`, `true` canonical).
    pub use_batch_norm: bool,
    /// Canonical inference resize resolution (`1024`).
    pub input_size: usize,
    /// Channel normalization mean (`IMAGENET_MEAN`).
    pub imagenet_mean: [f32; 3],
    /// Channel normalization standard deviation (`IMAGENET_STD`).
    pub imagenet_std: [f32; 3],
}

impl Default for BiRefNetConfig {
    fn default() -> Self {
        Self::canonical_swin_l()
    }
}

/// Summary produced by [`BiRefNetConfig::audit_checkpoint_keys`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckpointAudit {
    /// Required eval weights expected by the model that were found in the checkpoint.
    pub matched_required: usize,
    /// Required eval weights missing from the checkpoint.
    pub missing_required: Vec<String>,
    /// Training-only heads (`conv_ms_spvn_*`, `gdt_convs_pred_*`) and deterministic/non-eval
    /// buffers (`num_batches_tracked`, `relative_position_index`) cleanly skipped at eval.
    pub skipped_eval_unused: Vec<String>,
    /// Unknown keys present in the checkpoint that belong to neither eval weights nor known skipped keys.
    pub unexpected_keys: Vec<String>,
}

impl CheckpointAudit {
    /// True when every required eval key is present and zero unexpected keys exist.
    pub fn is_clean(&self) -> bool {
        self.missing_required.is_empty() && self.unexpected_keys.is_empty()
    }
}

impl BiRefNetConfig {
    /// Canonical `BiRefNet-general` (`swin_v1_l`, `1024×1024`, `zhengpeng7/birefnet@0.1.0`).
    pub fn canonical_swin_l() -> Self {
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

    /// Compact valid BiRefNet configuration for fast deterministic CPU unit tests.
    ///
    /// Exercises all architectural paths: 4-stage Swin W-MSA + SW-MSA, multi-scale `cat`,
    /// 3-stage `cxt` fusion, `BasicDecBlk` + `ASPPDeformable` (`k ∈ {1, 3, 7}`), `SimpleConvs`
    /// `image2patches` injection (`ipt_blk5..1`), `gdt_convs` attention gates, and eval `BatchNorm2d`.
    pub fn tiny_test() -> Self {
        Self {
            in_channels: 3,
            patch_size: 4,
            embed_dim: 16,
            depths: [2, 2, 2, 2],
            num_heads: [2, 4, 4, 8],
            window_size: 2,
            mlp_ratio: 2.0,
            qkv_bias: true,
            patch_norm: true,
            cxt_num: 3,
            mul_scl_ipt: MulScaleInput::Cat,
            dec_channels_inter: DecChannelsInter::Fixed,
            dec_inter_channels: 8,
            lat_blk: LatBlock::BasicLatBlk,
            dec_att: DecoderAttention::AsppDeformable,
            aspp_mid_channels: 8,
            aspp_parallel_block_sizes: CANONICAL_ASPP_PARALLEL_SIZES.to_vec(),
            squeeze_block: SqueezeBlock::BasicDecBlk(1),
            dec_ipt: true,
            dec_ipt_split: true,
            ipt_inter_channels: 8,
            ms_supervision: true,
            out_ref: true,
            gdt_channels: 4,
            use_batch_norm: true,
            input_size: 32,
            imagenet_mean: IMAGENET_MEAN,
            imagenet_std: IMAGENET_STD,
        }
    }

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
    ///
    /// For canonical `swin_v1_l` with `mul_scl_ipt = Cat`, returns `[3072, 1536, 768, 384]`.
    pub fn lateral_channels(&self) -> Result<[usize; 4]> {
        let [d0, d1, d2, d3] = self.backbone_stage_dims()?;
        let mult = match self.mul_scl_ipt {
            MulScaleInput::Cat => 2usize,
            MulScaleInput::None | MulScaleInput::Add => 1usize,
        };
        Ok([
            d3.checked_mul(mult)
                .ok_or_else(|| Error::Config("BiRefNet lateral_channels[0] overflow".into()))?,
            d2.checked_mul(mult)
                .ok_or_else(|| Error::Config("BiRefNet lateral_channels[1] overflow".into()))?,
            d1.checked_mul(mult)
                .ok_or_else(|| Error::Config("BiRefNet lateral_channels[2] overflow".into()))?,
            d0.checked_mul(mult)
                .ok_or_else(|| Error::Config("BiRefNet lateral_channels[3] overflow".into()))?,
        ])
    }

    /// Encoder context skip channel widths concatenated before `x4` (`[x1, x2, x3][-cxt_num:]`).
    ///
    /// For canonical `swin_v1_l` (`cxt_num = 3`), returns `[384, 768, 1536]`.
    pub fn cxt_channels(&self) -> Result<Vec<usize>> {
        if self.cxt_num > 3 {
            return Err(Error::Config(format!(
                "BiRefNet cxt_num must be in 0..=3, got {}",
                self.cxt_num
            )));
        }
        let ch = self.lateral_channels()?;
        // lateral_channels[1:][::-1] == [ch[3], ch[2], ch[1]] (corresponding to [x1, x2, x3]).
        let ordered = [ch[3], ch[2], ch[1]];
        Ok(ordered[3 - self.cxt_num..].to_vec())
    }

    /// Input channel count entering `squeeze_module` (`channels[0] + sum(cxt)`).
    pub fn squeeze_in_channels(&self) -> Result<usize> {
        let ch = self.lateral_channels()?;
        let cxt = self.cxt_channels()?;
        cxt.into_iter().try_fold(ch[0], |acc, c| {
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
        if inter == 0 {
            return Err(Error::Config(format!(
                "BiRefNet BasicDecBlk inter_channels resolved to 0 for in_channels={in_channels}"
            )));
        }
        Ok(inter)
    }

    /// Input and output channel dimensions for `ipt_blk5..1` (`[(in_ch, out_ch); 5]`).
    pub fn ipt_block_channels(&self) -> Result<[(usize, usize); 5]> {
        let ch = self.lateral_channels()?;
        let c_in = self.in_channels;
        let in_ch = |pow2: u32| -> Result<usize> {
            if self.dec_ipt_split {
                let factor = 1usize
                    .checked_shl(pow2)
                    .ok_or_else(|| Error::Config("BiRefNet ipt_blk shift overflow".into()))?;
                factor
                    .checked_mul(c_in)
                    .ok_or_else(|| Error::Config("BiRefNet ipt_blk in_channels overflow".into()))
            } else {
                Ok(c_in)
            }
        };
        Ok([
            (in_ch(10)?, ch[0] / 8), // ipt_blk5
            (in_ch(8)?, ch[0] / 8),  // ipt_blk4
            (in_ch(6)?, ch[1] / 8),  // ipt_blk3
            (in_ch(4)?, ch[2] / 8),  // ipt_blk2
            (in_ch(0)?, ch[3] / 8),  // ipt_blk1
        ])
    }

    /// Validate all architectural invariants upfront (zero panicking on invalid dims/overflows).
    pub fn validate(&self) -> Result<()> {
        if self.in_channels == 0 {
            return Err(Error::Config("BiRefNet in_channels must be >= 1".into()));
        }
        if self.patch_size == 0 {
            return Err(Error::Config("BiRefNet patch_size must be >= 1".into()));
        }
        if self.embed_dim == 0 {
            return Err(Error::Config("BiRefNet embed_dim must be >= 1".into()));
        }
        if self.window_size < 2 {
            return Err(Error::Config(format!(
                "BiRefNet window_size must be >= 2 for W-MSA/SW-MSA, got {}",
                self.window_size
            )));
        }
        if !self.mlp_ratio.is_finite() || self.mlp_ratio <= 0.0 {
            return Err(Error::Config(format!(
                "BiRefNet mlp_ratio must be finite and > 0, got {}",
                self.mlp_ratio
            )));
        }

        let stage_dims = self.backbone_stage_dims()?;
        for (stage, (&dim, (&depth, &heads))) in stage_dims
            .iter()
            .zip(self.depths.iter().zip(self.num_heads.iter()))
            .enumerate()
        {
            if depth == 0 {
                return Err(Error::Config(format!(
                    "BiRefNet stage {stage} depth must be >= 1"
                )));
            }
            if heads == 0 || !dim.is_multiple_of(heads) {
                return Err(Error::Config(format!(
                    "BiRefNet stage {stage} num_heads ({heads}) must be >= 1 and divide dim ({dim})"
                )));
            }
            let mlp_hidden_f = (dim as f64) * self.mlp_ratio;
            if !mlp_hidden_f.is_finite()
                || mlp_hidden_f < 1.0
                || mlp_hidden_f > (usize::MAX as f64)
            {
                return Err(Error::Config(format!(
                    "BiRefNet stage {stage} mlp_hidden ({mlp_hidden_f}) must be finite and in 1..=usize::MAX"
                )));
            }
            let mlp_hidden = mlp_hidden_f as usize;
            if mlp_hidden == 0 {
                return Err(Error::Config(format!(
                    "BiRefNet stage {stage} mlp_hidden resolved to 0"
                )));
            }
        }

        if self.cxt_num > 3 {
            return Err(Error::Config(format!(
                "BiRefNet cxt_num must be in 0..=3, got {}",
                self.cxt_num
            )));
        }

        let ch = self.lateral_channels()?;
        if ch[3] / 2 == 0 {
            return Err(Error::Config(format!(
                "BiRefNet finest lateral channels {} must be >= 2",
                ch[3]
            )));
        }
        if self.dec_ipt {
            if self.ipt_inter_channels == 0 {
                return Err(Error::Config(
                    "BiRefNet ipt_inter_channels must be >= 1 when dec_ipt is enabled".into(),
                ));
            }
            let ipt = self.ipt_block_channels()?;
            for (idx, &(in_c, out_c)) in ipt.iter().enumerate() {
                if in_c == 0 || out_c == 0 {
                    return Err(Error::Config(format!(
                        "BiRefNet ipt_blk{} resolved to zero channels ({in_c} -> {out_c}); increase embed_dim",
                        5 - idx
                    )));
                }
            }
        }

        let squeeze_in = self.squeeze_in_channels()?;
        match self.squeeze_block {
            SqueezeBlock::None => {}
            SqueezeBlock::BasicDecBlk(n) => {
                if n == 0 {
                    return Err(Error::Config(
                        "BiRefNet SqueezeBlock::BasicDecBlk repeat count must be >= 1".into(),
                    ));
                }
                let _ = self.decoder_inter_channels(squeeze_in)?;
            }
            SqueezeBlock::AsppDeformable(n) => {
                if n == 0 {
                    return Err(Error::Config(
                        "BiRefNet SqueezeBlock::AsppDeformable repeat count must be >= 1".into(),
                    ));
                }
            }
        }

        // Validate decoder block intermediate channels.
        let ipt_outs = if self.dec_ipt {
            let ipt = self.ipt_block_channels()?;
            [ipt[0].1, ipt[1].1, ipt[2].1, ipt[3].1]
        } else {
            [0; 4]
        };
        for i in 0..4 {
            let in_c = ch[i]
                .checked_add(ipt_outs[i])
                .ok_or_else(|| Error::Config("BiRefNet decoder block channel overflow".into()))?;
            let _ = self.decoder_inter_channels(in_c)?;
        }

        let uses_aspp = self.dec_att == DecoderAttention::AsppDeformable
            || matches!(self.squeeze_block, SqueezeBlock::AsppDeformable(_));
        if uses_aspp {
            if self.aspp_mid_channels == 0 {
                return Err(Error::Config(
                    "BiRefNet aspp_mid_channels must be >= 1 when ASPPDeformable is enabled".into(),
                ));
            }
            if self.aspp_parallel_block_sizes.is_empty() {
                return Err(Error::Config(
                    "BiRefNet aspp_parallel_block_sizes must be non-empty".into(),
                ));
            }
            for &k in &self.aspp_parallel_block_sizes {
                if k == 0 || k.is_multiple_of(2) {
                    return Err(Error::Config(format!(
                        "BiRefNet ASPPDeformable kernel size must be a positive odd integer, got {k}"
                    )));
                }
            }
        }

        if self.out_ref {
            if !self.ms_supervision {
                return Err(Error::Config(
                    "BiRefNet out_ref requires ms_supervision = true".into(),
                ));
            }
            if self.gdt_channels == 0 {
                return Err(Error::Config(
                    "BiRefNet gdt_channels must be >= 1 when out_ref is enabled".into(),
                ));
            }
        }

        let min_divisor = self
            .patch_size
            .checked_mul(8)
            .ok_or_else(|| Error::Config("BiRefNet patch_size * 8 overflow".into()))?;
        if self.input_size == 0 || !self.input_size.is_multiple_of(min_divisor) {
            return Err(Error::Config(format!(
                "BiRefNet input_size ({}) must be a positive multiple of {min_divisor}",
                self.input_size
            )));
        }
        if self.dec_ipt && self.dec_ipt_split && self.patch_size != 4 {
            return Err(Error::Config(format!(
                "BiRefNet dec_ipt_split assumes patch_size == 4 (32× spatial stride), got {}",
                self.patch_size
            )));
        }

        for (c, (&m, &s)) in self
            .imagenet_mean
            .iter()
            .zip(self.imagenet_std.iter())
            .enumerate()
        {
            if !m.is_finite() {
                return Err(Error::Config(format!(
                    "BiRefNet imagenet_mean[{c}] must be finite, got {m}"
                )));
            }
            if !s.is_finite() || s <= 0.0 {
                return Err(Error::Config(format!(
                    "BiRefNet imagenet_std[{c}] must be finite and > 0, got {s}"
                )));
            }
        }

        Ok(())
    }

    /// Classify checkpoint keys that are intentionally unused at eval time and cleanly skipped:
    /// - Training-only multi-scale supervision heads (`decoder.conv_ms_spvn_{4,3,2}.{weight,bias}`)
    /// - Training-only gradient prediction heads (`decoder.gdt_convs_pred_{4,3,2}.0.{weight,bias}`)
    /// - PyTorch `BatchNorm2d.num_batches_tracked` counters
    /// - Deterministic `WindowAttention.relative_position_index` buffers
    pub fn is_eval_unused_key(key: &str) -> bool {
        let bare = key
            .strip_prefix("model.")
            .unwrap_or(key);
        bare.starts_with("decoder.conv_ms_spvn_")
            || bare.starts_with("decoder.gdt_convs_pred_")
            || bare.ends_with(".num_batches_tracked")
            || bare.ends_with(".attn.relative_position_index")
    }

    /// Exact list of training-only supervision head keys present in upstream checkpoints for this
    /// config that eval-mode inference explicitly ignores.
    pub fn eval_unused_training_keys(&self) -> Vec<String> {
        let mut keys = Vec::new();
        if self.ms_supervision {
            for stage in [4usize, 3, 2] {
                keys.push(format!("decoder.conv_ms_spvn_{stage}.weight"));
                keys.push(format!("decoder.conv_ms_spvn_{stage}.bias"));
            }
            if self.out_ref {
                for stage in [4usize, 3, 2] {
                    keys.push(format!("decoder.gdt_convs_pred_{stage}.0.weight"));
                    keys.push(format!("decoder.gdt_convs_pred_{stage}.0.bias"));
                }
            }
        }
        keys
    }

    /// Declarative `(key, shape, dtype)` specification for every eval-mode weight tensor in this
    /// BiRefNet configuration (excluding training-only `conv_ms_spvn_*` and `gdt_convs_pred_*`),
    /// derived directly from recording [`crate::model::birefnet_logits_forward`] (`tfs-323`).
    ///
    /// Matches upstream `BiRefNet-general` (`zhengpeng7/birefnet@0.1.0`): `Conv2d`, `Linear`, and
    /// `LayerNorm` weights use `DType::Bf16`, while eval `BatchNorm2d` buffers and Swin
    /// `relative_position_bias_table` use `DType::F32`.
    pub fn weight_specs(&self) -> Result<Vec<(String, Vec<usize>, DType)>> {
        self.validate()?;
        let in_desc = TensorDesc::new(
            vec![1, self.in_channels, self.input_size, self.input_size],
            DType::Bf16,
            Layout::Nchw,
        );
        let graph = Ops::record(&[("image", in_desc)], &ProbeWeightResolver, |ops, ins| {
            crate::model::birefnet_logits_forward(ops, ins[0], self, false)
        })
        .map_err(|err| match err {
            AuthorError::Cancelled => Error::Cancelled,
            AuthorError::Strassen(e) => e,
            other => Error::Config(other.to_string()),
        })?;
        Ok(extract_birefnet_weight_specs(&graph))
    }

    /// Audit a checkpoint's key list against this configuration's canonical eval weight specs.
    ///
    /// Accepts either bare keys (`"bb.patch_embed.proj.weight"`) or `"model."`-prefixed keys.
    pub fn audit_checkpoint_keys<'a>(
        &self,
        checkpoint_keys: impl IntoIterator<Item = &'a str>,
    ) -> Result<CheckpointAudit> {
        let specs = self.weight_specs()?;
        let required: BTreeSet<String> = specs.into_iter().map(|(key, _, _)| key).collect();
        let mut seen_required = BTreeSet::new();
        let mut skipped_eval_unused = Vec::new();
        let mut unexpected_keys = Vec::new();

        for raw in checkpoint_keys {
            let bare = raw.strip_prefix("model.").unwrap_or(raw);
            if required.contains(bare) {
                seen_required.insert(bare.to_owned());
            } else if Self::is_eval_unused_key(bare) {
                skipped_eval_unused.push(bare.to_owned());
            } else {
                unexpected_keys.push(bare.to_owned());
            }
        }

        let missing_required = required
            .difference(&seen_required)
            .cloned()
            .collect::<Vec<_>>();
        skipped_eval_unused.sort();
        unexpected_keys.sort();

        Ok(CheckpointAudit {
            matched_required: seen_required.len(),
            missing_required,
            skipped_eval_unused,
            unexpected_keys,
        })
    }
}

fn extract_birefnet_weight_specs(graph: &OpGraph) -> Vec<(String, Vec<usize>, DType)> {
    let mut seen = BTreeSet::new();
    let mut specs = Vec::new();
    let mut push = |key: &str, shape: Vec<usize>, dtype: DType| {
        if seen.insert(key.to_owned()) {
            specs.push((key.to_owned(), shape, dtype));
        }
    };
    for node in &graph.nodes {
        match &node.op {
            OpKind::Conv2d {
                in_channels,
                out_channels,
                kernel,
                groups,
                weight,
                bias,
                ..
            }
            | OpKind::DeformConv2d {
                in_channels,
                out_channels,
                kernel,
                groups,
                weight,
                bias,
                ..
            } => {
                push(
                    &weight.key,
                    vec![
                        *out_channels,
                        *in_channels / (*groups).max(1),
                        kernel[0],
                        kernel[1],
                    ],
                    DType::Bf16,
                );
                if let Some(b) = bias {
                    push(&b.key, vec![*out_channels], DType::Bf16);
                }
            }
            OpKind::Linear {
                in_features,
                out_features,
                weight,
                bias,
            } => {
                push(&weight.key, vec![*out_features, *in_features], DType::Bf16);
                if let Some(b) = bias {
                    push(&b.key, vec![*out_features], DType::Bf16);
                }
            }
            OpKind::LayerNorm { weight, bias, .. } => {
                let dim = graph
                    .value_desc(node.inputs[0])
                    .and_then(|d| d.shape.last().copied())
                    .unwrap_or(0);
                if let Some(w) = weight {
                    push(&w.key, vec![dim], DType::Bf16);
                }
                if let Some(b) = bias {
                    push(&b.key, vec![dim], DType::Bf16);
                }
            }
            OpKind::BatchNorm2d {
                weight,
                bias,
                running_mean,
                running_var,
                ..
            } => {
                let c = graph
                    .value_desc(node.inputs[0])
                    .and_then(|d| d.shape.get(1).copied())
                    .unwrap_or(0);
                push(&weight.key, vec![c], DType::F32);
                push(&bias.key, vec![c], DType::F32);
                push(&running_mean.key, vec![c], DType::F32);
                push(&running_var.key, vec![c], DType::F32);
            }
            OpKind::WeightConst { weight } => {
                if let Some(desc) = graph.value_desc(node.outputs[0]) {
                    push(&weight.key, desc.shape.clone(), desc.dtype);
                }
            }
            _ => {}
        }
    }
    specs
}

/// Structural heuristic identifying a `BiRefNet` (`Swin-L + ASPPDeformable + BiRefNetDecoder`)
/// component.
pub fn looks_like_birefnet_component(component: &tensorfs::format::Component) -> bool {
    let has = |bare: &str| {
        let prefixed = format!("{COMPONENT_NAME}.{bare}");
        component
            .tensors
            .iter()
            .any(|t| t.key == bare || t.key == prefixed)
    };
    has("bb.patch_embed.proj.weight")
        && has("decoder.conv_out1.0.weight")
        && has("decoder.decoder_block4.conv_in.weight")
}

/// Infer [`BiRefNetConfig`] and tensor key prefix (`""` or `"model."`) from a `cozytensors/1`
/// component, auditing checkpoint keys against the canonical eval manifest.
pub fn infer_birefnet_config_from_component(
    component: &tensorfs::format::Component,
) -> Result<(BiRefNetConfig, String)> {
    let mut shapes = std::collections::BTreeMap::new();
    for t in &component.tensors {
        shapes.insert(
            t.key.clone(),
            t.shape.iter().map(|&d| d as usize).collect::<Vec<_>>(),
        );
    }
    let key_prefix = if shapes.contains_key("bb.patch_embed.proj.weight") {
        String::new()
    } else if shapes.contains_key("model.bb.patch_embed.proj.weight") {
        "model.".to_owned()
    } else {
        return Err(Error::Config(
            "birefnet component is missing bb.patch_embed.proj.weight".into(),
        ));
    };
    let get = |bare: &str| -> Option<&[usize]> {
        if key_prefix.is_empty() {
            shapes.get(bare).map(Vec::as_slice)
        } else {
            shapes
                .get(&format!("{key_prefix}{bare}"))
                .map(Vec::as_slice)
        }
    };

    let mut cfg = BiRefNetConfig::canonical_swin_l();
    if let Some(pe) = get("bb.patch_embed.proj.weight")
        && pe.len() == 4
    {
        cfg.embed_dim = pe[0];
        cfg.in_channels = pe[1];
        cfg.patch_size = pe[2];
    }
    if let Some(fc1) = get("bb.layers.0.blocks.0.mlp.fc1.weight")
        && fc1.len() == 2
        && cfg.embed_dim > 0
    {
        cfg.mlp_ratio = (fc1[0] as f64) / (cfg.embed_dim as f64);
    }
    for stage in 0..4 {
        let mut depth = 0usize;
        while get(&format!("bb.layers.{stage}.blocks.{depth}.norm1.weight")).is_some() {
            depth += 1;
        }
        if depth > 0 {
            cfg.depths[stage] = depth;
        }
        if let Some(rpb) =
            get(&format!("bb.layers.{stage}.blocks.0.attn.relative_position_bias_table"))
            && rpb.len() == 2
        {
            cfg.num_heads[stage] = rpb[1];
            if stage == 0 {
                let side = rpb[0].isqrt();
                if side * side == rpb[0] && side >= 1 && (side + 1).is_multiple_of(2) {
                    cfg.window_size = side.div_ceil(2);
                }
            }
        }
    }
    if let Some(dec4) = get("decoder.decoder_block4.conv_in.weight")
        && dec4.len() == 4
    {
        cfg.dec_inter_channels = dec4[0];
    }
    if let Some(aspp) =
        get("decoder.decoder_block4.dec_att.aspp1.atrous_conv.regular_conv.weight")
        && aspp.len() == 4
    {
        cfg.aspp_mid_channels = aspp[0];
    }
    if let Some(ipt) = get("decoder.ipt_blk1.conv1.weight")
        && ipt.len() == 4
    {
        cfg.ipt_inter_channels = ipt[0];
    }
    if let Some(gdt) = get("decoder.gdt_convs_4.0.weight")
        && gdt.len() == 4
    {
        cfg.gdt_channels = gdt[0];
    }
    // Scale input_size for non-canonical tiny test checkpoints when embed_dim < 64.
    if cfg.embed_dim < 64 {
        cfg.input_size = 32;
    }

    cfg.validate()?;
    let audit = cfg.audit_checkpoint_keys(component.tensors.iter().map(|t| t.key.as_str()))?;
    if !audit.missing_required.is_empty() {
        return Err(Error::Config(format!(
            "birefnet checkpoint is missing {} required eval tensors (first: {:?})",
            audit.missing_required.len(),
            audit.missing_required.first()
        )));
    }
    Ok((cfg, key_prefix))
}
