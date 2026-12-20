//! Native Strassen 512-D Face Identity Encoder (**IResNet-100 / AuraFace-v1**, IR-SE50 /
//! ArcFace-50, ResNet-18, and tiny test config) implementing [`face_detailer::FaceEmbedder`],
//! plus outlier-rejecting [`MultiRefIdentity`] multi-angle identity aggregation.

use std::sync::Arc;

use face_detailer::{
    BatchNorm2d, DetectedFace, FaceDetailerError, FaceEmbedder, cosine_similarity,
};
use serde::{Deserialize, Serialize};
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::nn::{self, Conv2dConfig};
use strassen::tensor::{DType, Layout, Tensor};
use strassen::weights::{PinnedModule, WeightLoader, WeightManifest, WeightTensor};
use strassen_media::{RgbImage, RoundingMode, resize_bilinear_rgb8, rgb8_to_nchw_neg1_1};

use crate::align::{AlignTemplate, warp_face_align};
use crate::{FaceSwapError, Result};

/// Canonical TensorFS component name for the ArcFace face identity encoder weights.
pub const ARCFACE_COMPONENT_NAME: &str = "face_embedder";

const DEFAULT_ARCFACE_SCRATCH_BYTES: usize = 64 * 1024 * 1024;
const L2_NORM_EPS: f32 = 1e-12;

// ============================================================================
// Shared Strict-FP32 Strassen Load Helpers
// ============================================================================

pub(crate) fn canonical_target(wl: &WeightLoader, name: &str) -> String {
    let p = wl.prefix();
    let n = name.trim_matches('.');
    if p.is_empty() {
        n.to_owned()
    } else if n.is_empty() {
        p.to_owned()
    } else {
        format!("{p}.{n}")
    }
}

pub(crate) fn load_conv2d_f32(
    wl: &WeightLoader,
    name: &str,
    cfg: Conv2dConfig,
) -> strassen::Result<nn::Conv2d> {
    if cfg.groups == 0
        || !cfg.in_channels.is_multiple_of(cfg.groups)
        || !cfg.out_channels.is_multiple_of(cfg.groups)
    {
        return Err(strassen::Error::Config(format!(
            "conv2d {name:?}: in_channels {} and out_channels {} must be divisible by groups {}",
            cfg.in_channels, cfg.out_channels, cfg.groups
        )));
    }
    let sub = wl.pp(name);
    let lora_target = canonical_target(wl, name);
    let weight = sub.tensor_dtype(
        "weight",
        [
            cfg.out_channels,
            cfg.in_channels / cfg.groups,
            cfg.kernel.0,
            cfg.kernel.1,
        ],
        DType::F32,
    )?;
    let bias = if cfg.bias {
        Some(sub.tensor_dtype("bias", [cfg.out_channels], DType::F32)?)
    } else {
        None
    };
    Ok(nn::Conv2d {
        weight,
        bias,
        config: cfg,
        lora_target,
    })
}

pub(crate) fn load_linear_f32(
    wl: &WeightLoader,
    name: &str,
    in_features: usize,
    out_features: usize,
    has_bias: bool,
) -> strassen::Result<nn::Linear> {
    let sub = wl.pp(name);
    let lora_target = canonical_target(wl, name);
    let weight = sub.tensor_dtype("weight", [out_features, in_features], DType::F32)?;
    let bias = if has_bias {
        Some(sub.tensor_dtype("bias", [out_features], DType::F32)?)
    } else {
        None
    };
    Ok(nn::Linear {
        weight,
        bias,
        in_features,
        out_features,
        quantizable: false,
        lora_target,
    })
}

// ============================================================================
// ArcFace / IR-SE Configuration
// ============================================================================

/// Configuration for the native Strassen [`ArcFaceResNet`] face identity encoder.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArcFaceConfig {
    /// Human-readable checkpoint identifier (e.g. `"arcface-ir100"`, `"arcface-ir-se50"`).
    pub model_name: String,
    /// Square aligned input resolution (`112` for standard ArcFace; must be divisible by `16`).
    pub input_size: usize,
    /// Stem output channels (standard `64`).
    pub stem_channels: usize,
    /// Output channels for stages 1..=4 (standard `[64, 128, 256, 512]`).
    pub stage_channels: [usize; 4],
    /// Residual block counts per stage (IResNet-100: `[3, 13, 30, 3]`, IR-SE50: `[3, 4, 14, 3]`,
    /// ResNet-18: `[2, 2, 2, 2]`).
    pub stage_blocks: [usize; 4],
    /// Enable Squeeze-and-Excitation channel attention inside each residual block (`IR-SE`).
    pub use_se: bool,
    /// Squeeze-and-Excitation channel reduction ratio (standard `16`).
    pub se_reduction: usize,
    /// Output L2-normalized identity embedding dimensionality (standard `512`).
    pub embedding_dim: usize,
}

impl Default for ArcFaceConfig {
    fn default() -> Self {
        Self::ir_se50()
    }
}

impl ArcFaceConfig {
    /// Standard **IResNet-100** (`112×112 -> 512-D`, `[3, 13, 30, 3]`, SE disabled), matching
    /// Apache-2.0 `fal/AuraFace-v1` (`glintr100.onnx`, 771 FP32 tensors).
    pub fn iresnet100() -> Self {
        Self {
            model_name: "arcface-ir100".to_owned(),
            input_size: 112,
            stem_channels: 64,
            stage_channels: [64, 128, 256, 512],
            stage_blocks: [3, 13, 30, 3],
            use_se: false,
            se_reduction: 16,
            embedding_dim: 512,
        }
    }

    /// Standard **IR-SE100** (`112×112 -> 512-D`, `[3, 13, 30, 3]`, SE enabled).
    pub fn ir_se100() -> Self {
        Self {
            model_name: "arcface-ir-se100".to_owned(),
            use_se: true,
            ..Self::iresnet100()
        }
    }

    /// Standard **IR-SE50 / ArcFace-50** (`112×112 -> 512-D`, `[3, 4, 14, 3]`, SE enabled).
    pub fn ir_se50() -> Self {
        Self {
            model_name: "arcface-ir-se50".to_owned(),
            input_size: 112,
            stem_channels: 64,
            stage_channels: [64, 128, 256, 512],
            stage_blocks: [3, 4, 14, 3],
            use_se: true,
            se_reduction: 16,
            embedding_dim: 512,
        }
    }

    /// Standard **IResNet-50 / ArcFace-50** without SE blocks (`112×112 -> 512-D`).
    pub fn ir_50() -> Self {
        Self {
            model_name: "arcface-ir50".to_owned(),
            use_se: false,
            ..Self::ir_se50()
        }
    }

    /// Compact **ResNet-18 / ArcFace-18** (`112×112 -> 512-D`, `[2, 2, 2, 2]`).
    pub fn resnet18() -> Self {
        Self {
            model_name: "arcface-r18".to_owned(),
            input_size: 112,
            stem_channels: 64,
            stage_channels: [64, 128, 256, 512],
            stage_blocks: [2, 2, 2, 2],
            use_se: false,
            se_reduction: 16,
            embedding_dim: 512,
        }
    }

    /// Fast tiny **IR-SE** config at full `112×112 -> 512-D` geometry for rapid CPU tests.
    pub fn tiny() -> Self {
        Self {
            model_name: "arcface-ir-se-tiny".to_owned(),
            input_size: 112,
            stem_channels: 8,
            stage_channels: [8, 16, 32, 64],
            stage_blocks: [1, 1, 1, 1],
            use_se: true,
            se_reduction: 4,
            embedding_dim: 512,
        }
    }

    /// Final spatial feature grid side after 4 stride-2 stages (`input_size / 16`, `7` for `112`).
    #[inline]
    pub fn final_spatial_size(&self) -> usize {
        self.input_size / 16
    }

    /// Validate structural invariants of this [`ArcFaceConfig`].
    pub fn validate(&self) -> Result<()> {
        if self.input_size < 16 || !self.input_size.is_multiple_of(16) {
            return Err(FaceSwapError::Config(format!(
                "ArcFaceConfig input_size must be a positive multiple of 16, got {}",
                self.input_size
            )));
        }
        if self.stem_channels == 0 || self.embedding_dim == 0 {
            return Err(FaceSwapError::Config(
                "ArcFaceConfig stem_channels and embedding_dim must be non-zero".into(),
            ));
        }
        for (idx, (&ch, &blks)) in self
            .stage_channels
            .iter()
            .zip(self.stage_blocks.iter())
            .enumerate()
        {
            if ch == 0 || blks == 0 {
                return Err(FaceSwapError::Config(format!(
                    "ArcFaceConfig stage[{idx}] requires positive channels and blocks, got ch={ch}, blocks={blks}"
                )));
            }
            if self.use_se && (self.se_reduction == 0 || ch < self.se_reduction) {
                return Err(FaceSwapError::Config(format!(
                    "ArcFaceConfig stage[{idx}] channels ({ch}) must be >= se_reduction ({})",
                    self.se_reduction
                )));
            }
        }
        Ok(())
    }

    /// Build the canonical dry-run [`WeightManifest`] for this configuration.
    pub fn canonical_manifest(&self) -> Result<WeightManifest> {
        self.validate()?;
        let wl = WeightLoader::manifest();
        let _ = ArcFaceResNet::from_loader(&wl, self.clone())?;
        Ok(wl.finish_manifest())
    }
}

// ============================================================================
// Native Strassen Building Blocks (`PReLU`, `SeBlock`, `IrBasicBlock`)
// ============================================================================

/// Per-channel Parametric ReLU (`y = max(0, x) + w_c * min(0, x)`) on NCHW `[B, C, H, W]`.
#[derive(Debug, Clone)]
pub struct PReLU {
    pub weight: WeightTensor,
    pub channels: usize,
}

impl PReLU {
    pub fn from_loader(wl: &WeightLoader, name: &str, channels: usize) -> strassen::Result<Self> {
        let sub = wl.pp(name);
        let weight = sub.tensor_dtype("weight", [channels], DType::F32)?;
        Ok(Self { weight, channels })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        if x.ndim() != 4 {
            return Err(strassen::Error::Config(format!(
                "PReLU expects 4D NCHW tensor, got {:?}",
                x.shape()
            )));
        }
        let [b, c, h, w] = [x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?];
        if c != self.channels {
            return Err(strassen::Error::Config(format!(
                "PReLU channel mismatch: input {c} != configured {}",
                self.channels
            )));
        }
        let hw = h * w;
        if b == 0 || c == 0 || hw == 0 {
            return Ok(nn::contiguous(ctx, x)?.with_layout(Layout::Nchw));
        }
        Ok(ctx
            .scoped_out([b, c, h, w], x.dtype(), |s, dst| {
                let x_c = nn::contiguous(s, x)?;
                // PReLU(x) = max(0, x) + w_c * min(0, x) = ReLU(x) + w_c * (x - ReLU(x)).
                let mut pos = nn::unary(s, &x_c, nn::UnaryOp::Relu)?;
                let mut neg = s.alloc_like(&pos)?;
                nn::copy_into(s, &pos, &mut neg)?;
                nn::scale_in_place(s, &mut neg, -1.0)?;
                nn::add_in_place(s, &mut neg, &x_c)?;

                let w_t = nn::to_dtype(s, self.weight.as_tensor(), x_c.dtype())?;
                let w_4d = w_t.view([c, 1, 1, 1])?;
                if s.engine().is_dry_run() {
                    let scaled = s.alloc([b, c, h, w], x_c.dtype())?;
                    nn::add_in_place(s, &mut pos, &scaled)?;
                } else if b == 1 {
                    let scaled = nn::mul_spatial_gate_nchw(s, &neg.view([c, hw, 1, 1])?, &w_4d)?
                        .view([1, c, h, w])?;
                    nn::add_in_place(s, &mut pos, &scaled)?;
                } else {
                    for bi in 0..b {
                        let neg_bi = neg.narrow(0, bi, 1)?.view([c, hw, 1, 1])?;
                        let scaled_bi =
                            nn::mul_spatial_gate_nchw(s, &neg_bi, &w_4d)?.view([1, c, h, w])?;
                        let mut pos_bi = pos.narrow(0, bi, 1)?;
                        nn::add_in_place(s, &mut pos_bi, &scaled_bi)?;
                    }
                }
                nn::copy_into(s, &pos, dst)
            })?
            .with_layout(Layout::Nchw))
    }
}

/// Squeeze-and-Excitation channel attention block (`AvgPool1x1 -> FC -> ReLU -> FC -> Sigmoid -> Scale`).
#[derive(Debug, Clone)]
pub struct SeBlock {
    pub fc1: nn::Conv2d,
    pub fc2: nn::Conv2d,
    pub channels: usize,
}

impl SeBlock {
    pub fn from_loader(
        wl: &WeightLoader,
        name: &str,
        channels: usize,
        reduction: usize,
    ) -> strassen::Result<Self> {
        let mid = (channels / reduction.max(1)).max(1);
        let sub = wl.pp(name);
        let fc1 = load_conv2d_f32(&sub, "fc1", Conv2dConfig::new(channels, mid, (1, 1)))?;
        let fc2 = load_conv2d_f32(&sub, "fc2", Conv2dConfig::new(mid, channels, (1, 1)))?;
        Ok(Self { fc1, fc2, channels })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        let [b, c, h, w] = [x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?];
        let hw = h * w;
        if b == 0 || c == 0 || hw == 0 {
            return Ok(nn::contiguous(ctx, x)?.with_layout(Layout::Nchw));
        }
        Ok(ctx
            .scoped_out([b, c, h, w], x.dtype(), |s, dst| {
                let pooled = if s.engine().is_dry_run() {
                    s.alloc([b, c, 1, 1], x.dtype())?.with_layout(Layout::Nchw)
                } else {
                    nn::adaptive_avg_pool2d_1x1(s, x)?
                };
                let h1 = self.fc1.forward(s, &pooled)?;
                let h1 = nn::unary(s, &h1, nn::UnaryOp::Relu)?;
                let h2 = self.fc2.forward(s, &h1)?;
                let gate = nn::unary(s, &h2, nn::UnaryOp::Sigmoid)?;

                let x_c = nn::contiguous(s, x)?;
                let gate_c = nn::contiguous(s, &gate)?;
                let bc = b * c;
                let gated = if s.engine().is_dry_run() {
                    s.alloc([b, c, h, w], x_c.dtype())?
                } else {
                    nn::mul_spatial_gate_nchw(
                        s,
                        &x_c.view([bc, hw, 1, 1])?,
                        &gate_c.view([bc, 1, 1, 1])?,
                    )?
                    .view([b, c, h, w])?
                };
                nn::copy_into(s, &gated, dst)
            })?
            .with_layout(Layout::Nchw))
    }
}

/// Optional `1×1` strided shortcut projection (`conv -> bn`) for [`IrBasicBlock`].
#[derive(Debug, Clone)]
struct DownsampleShortcut {
    conv: nn::Conv2d,
    bn: BatchNorm2d,
}

impl DownsampleShortcut {
    fn from_loader(
        wl: &WeightLoader,
        in_channels: usize,
        out_channels: usize,
        stride: usize,
    ) -> strassen::Result<Self> {
        let conv = load_conv2d_f32(
            wl,
            "0",
            Conv2dConfig::new(in_channels, out_channels, (1, 1))
                .with_stride((stride, stride))
                .with_bias(false),
        )?;
        let bn = BatchNorm2d::from_loader(wl, "1", out_channels)?;
        Ok(Self { conv, bn })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        let x = self.conv.forward(ctx, x)?;
        self.bn.forward(ctx, &x)
    }
}

/// InsightFace Improved Residual (IR / IR-SE) Basic Block:
/// `bn1 -> conv1(3×3, s=1) -> bn2 -> prelu -> conv2(3×3, s=stride) -> bn3 -> [se] + shortcut`.
#[derive(Debug, Clone)]
pub struct IrBasicBlock {
    pub bn1: BatchNorm2d,
    pub conv1: nn::Conv2d,
    pub bn2: BatchNorm2d,
    pub prelu: PReLU,
    pub conv2: nn::Conv2d,
    pub bn3: BatchNorm2d,
    pub se: Option<SeBlock>,
    downsample: Option<DownsampleShortcut>,
}

impl IrBasicBlock {
    pub fn from_loader(
        wl: &WeightLoader,
        in_channels: usize,
        out_channels: usize,
        stride: usize,
        use_se: bool,
        se_reduction: usize,
    ) -> strassen::Result<Self> {
        let bn1 = BatchNorm2d::from_loader(wl, "bn1", in_channels)?;
        let conv1 = load_conv2d_f32(
            wl,
            "conv1",
            Conv2dConfig::new(in_channels, out_channels, (3, 3))
                .with_padding((1, 1))
                .with_bias(false),
        )?;
        let bn2 = BatchNorm2d::from_loader(wl, "bn2", out_channels)?;
        let prelu = PReLU::from_loader(wl, "prelu", out_channels)?;
        let conv2 = load_conv2d_f32(
            wl,
            "conv2",
            Conv2dConfig::new(out_channels, out_channels, (3, 3))
                .with_stride((stride, stride))
                .with_padding((1, 1))
                .with_bias(false),
        )?;
        let bn3 = BatchNorm2d::from_loader(wl, "bn3", out_channels)?;
        let se = if use_se {
            Some(SeBlock::from_loader(wl, "se", out_channels, se_reduction)?)
        } else {
            None
        };
        let downsample = if stride != 1 || in_channels != out_channels {
            Some(DownsampleShortcut::from_loader(
                &wl.pp("downsample"),
                in_channels,
                out_channels,
                stride,
            )?)
        } else {
            None
        };
        Ok(Self {
            bn1,
            conv1,
            bn2,
            prelu,
            conv2,
            bn3,
            se,
            downsample,
        })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        let shortcut = match self.downsample {
            Some(ref ds) => ds.forward(ctx, x)?,
            None => x.clone(),
        };
        let mut h = self.bn1.forward(ctx, x)?;
        h = self.conv1.forward(ctx, &h)?;
        h = self.bn2.forward(ctx, &h)?;
        h = self.prelu.forward(ctx, &h)?;
        h = self.conv2.forward(ctx, &h)?;
        h = self.bn3.forward(ctx, &h)?;
        if let Some(ref se) = self.se {
            h = se.forward(ctx, &h)?;
        }
        nn::add_in_place(ctx, &mut h, &shortcut)?;
        Ok(h)
    }
}

// ============================================================================
// Complete Native Strassen `ArcFaceResNet` & `ArcFaceEmbedder`
// ============================================================================

#[derive(Debug, Clone)]
struct ArcFaceInner {
    conv1: nn::Conv2d,
    bn1: BatchNorm2d,
    prelu1: PReLU,
    stages: Vec<Vec<IrBasicBlock>>,
    bn2: BatchNorm2d,
    fc: nn::Linear,
    features_bn: BatchNorm2d,
}

/// Complete native Strassen eval-mode **IR-SE50 / ArcFace** face identity encoder.
///
/// Accepts aligned `112×112` (or configured `input_size`) NCHW FP32 images normalized to
/// `[-1.0, 1.0]` (`(rgb - 127.5) / 127.5`) and outputs L2-normalized `[B, embedding_dim]`
/// identity embeddings.
#[derive(Debug, Clone)]
pub struct ArcFaceResNet {
    pub config: ArcFaceConfig,
    inner: PinnedModule<Box<ArcFaceInner>>,
}

impl ArcFaceResNet {
    /// Load all ArcFace eval-mode weights from a `strassen::v1::weights::WeightLoader`.
    pub fn from_loader(wl: &WeightLoader, config: ArcFaceConfig) -> Result<Self> {
        config.validate()?;
        let inner = wl.pinned_group("arcface", |g| {
            let conv1 = load_conv2d_f32(
                g,
                "conv1",
                Conv2dConfig::new(3, config.stem_channels, (3, 3))
                    .with_padding((1, 1))
                    .with_bias(false),
            )?;
            let bn1 = BatchNorm2d::from_loader(g, "bn1", config.stem_channels)?;
            let prelu1 = PReLU::from_loader(g, "prelu", config.stem_channels)?;

            let mut stages = Vec::with_capacity(4);
            let mut in_c = config.stem_channels;
            for (stage_idx, (&out_c, &num_blocks)) in config
                .stage_channels
                .iter()
                .zip(config.stage_blocks.iter())
                .enumerate()
            {
                let stage_wl = g.pp(format!("layer{}", stage_idx + 1));
                let mut blocks = Vec::with_capacity(num_blocks);
                for blk_idx in 0..num_blocks {
                    let stride = if blk_idx == 0 { 2 } else { 1 };
                    let blk_in = if blk_idx == 0 { in_c } else { out_c };
                    blocks.push(IrBasicBlock::from_loader(
                        &stage_wl.pp(blk_idx.to_string()),
                        blk_in,
                        out_c,
                        stride,
                        config.use_se,
                        config.se_reduction,
                    )?);
                }
                in_c = out_c;
                stages.push(blocks);
            }

            let final_side = config.final_spatial_size();
            let flat_dim = in_c * final_side * final_side;
            let bn2 = BatchNorm2d::from_loader(g, "bn2", in_c)?;
            let fc = load_linear_f32(g, "fc", flat_dim, config.embedding_dim, true)?;
            let features_bn = BatchNorm2d::from_loader(g, "features", config.embedding_dim)?;

            Ok(Box::new(ArcFaceInner {
                conv1,
                bn1,
                prelu1,
                stages,
                bn2,
                fc,
                features_bn,
            }))
        })?;
        Ok(Self { config, inner })
    }

    /// Execute the forward pass on an NCHW `[B, 3, input_size, input_size]` tensor in `[-1, 1]`,
    /// returning L2-normalized `[B, embedding_dim]` FP32 embeddings.
    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        if x.ndim() != 4 {
            return Err(FaceSwapError::Geometry(format!(
                "ArcFaceResNet expects 4D NCHW input, got {:?}",
                x.shape()
            )));
        }
        let [b, c, h, w] = [x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?];
        if c != 3 || h != self.config.input_size || w != self.config.input_size {
            return Err(FaceSwapError::Geometry(format!(
                "ArcFaceResNet expects [B, 3, {s}, {s}], got [{b}, {c}, {h}, {w}]",
                s = self.config.input_size
            )));
        }

        let x_f32 = if x.dtype() == DType::F32 {
            x.clone()
        } else {
            nn::to_dtype(ctx, x, DType::F32)?
        };

        let out = self.inner.with_pinned(ctx, |m| {
            let mut h = m.conv1.forward(ctx, &x_f32)?;
            h = m.bn1.forward(ctx, &h)?;
            h = m.prelu1.forward(ctx, &h)?;
            for stage in &m.stages {
                for blk in stage {
                    h = blk.forward(ctx, &h)?;
                }
            }
            h = m.bn2.forward(ctx, &h)?;
            let h_c = nn::contiguous(ctx, &h)?;
            let flat_dim = h_c.numel() / b.max(1);
            let flat = h_c.view([b, flat_dim])?;
            let proj = m.fc.forward(ctx, &flat)?;
            let proj_4d = nn::contiguous(ctx, &proj)?
                .view([b, self.config.embedding_dim, 1, 1])?
                .with_layout(Layout::Nchw);
            let normed_4d = m.features_bn.forward(ctx, &proj_4d)?;
            let normed_2d = nn::contiguous(ctx, &normed_4d)?.view([b, self.config.embedding_dim])?;
            if ctx.engine().is_dry_run() {
                ctx.alloc_like(&normed_2d)
            } else {
                nn::l2_normalize_rows_f32(ctx, &normed_2d, L2_NORM_EPS)
            }
        })?;
        Ok(out)
    }

    /// Extract a unit-normalized host `Vec<f32>` embedding from an aligned RGB face crop using a
    /// caller-owned [`StepCtx`].
    pub fn embed_aligned_with_ctx(
        &self,
        ctx: &StepCtx,
        aligned_crop: &RgbImage,
    ) -> Result<Vec<f32>> {
        let nchw = preprocess_arcface_112(aligned_crop, self.config.input_size)?;
        let s = self.config.input_size;
        let emb = ctx.scope(|sc| {
            let input = sc
                .from_host_f32(&nchw, [1, 3, s, s])?
                .with_layout(Layout::Nchw);
            let out = self.forward(sc, &input).map_err(|e| match e {
                FaceSwapError::Strassen(se) => se,
                other => strassen::Error::Config(other.to_string()),
            })?;
            sc.to_host_f32(&nn::contiguous(sc, &out)?)
        })?;
        Ok(emb)
    }
}

/// Preprocess an aligned RGB face crop to NCHW FP32 in `[-1.0, 1.0]` (`(rgb - 127.5) / 127.5`),
/// bilinearly resizing to `input_size × input_size` if needed.
pub fn preprocess_arcface_112(image: &RgbImage, input_size: usize) -> Result<Vec<f32>> {
    if image.width == 0 || image.height == 0 {
        return Err(FaceSwapError::Geometry(format!(
            "ArcFace input crop must be non-empty, got {}x{}",
            image.width, image.height
        )));
    }
    if input_size == 0 {
        return Err(FaceSwapError::Config(
            "ArcFace input_size must be non-zero".into(),
        ));
    }
    let s_u32 = u32::try_from(input_size).map_err(|_| {
        FaceSwapError::Geometry(format!("ArcFace input_size {input_size} exceeds u32::MAX"))
    })?;
    if image.width == input_size && image.height == input_size {
        Ok(rgb8_to_nchw_neg1_1(&image.data, s_u32, s_u32)?)
    } else {
        let resized = resize_bilinear_rgb8(
            &image.data,
            image.width,
            image.height,
            input_size,
            input_size,
            RoundingMode::HalfAwayFromZero,
        )?;
        Ok(rgb8_to_nchw_neg1_1(&resized, s_u32, s_u32)?)
    }
}

/// Ready-to-use [`FaceEmbedder`] wrapping a loaded [`ArcFaceResNet`] model and a Strassen [`Engine`].
///
/// Automatically aligns detected faces onto the canonical `112×112` ArcFace 5-point template
/// before extracting unit-normalized 512-D embeddings — making it directly usable by both
/// `face-detailer` and `face-swap`.
#[derive(Debug, Clone)]
pub struct ArcFaceEmbedder {
    model: ArcFaceResNet,
    engine: Arc<Engine>,
    scratch_bytes: usize,
}

impl ArcFaceEmbedder {
    /// Wrap an [`ArcFaceResNet`] and [`Engine`] with default scratch budget (`64 MiB`).
    pub fn new(model: ArcFaceResNet, engine: Arc<Engine>) -> Self {
        Self {
            model,
            engine,
            scratch_bytes: DEFAULT_ARCFACE_SCRATCH_BYTES,
        }
    }

    /// Override the scratch arena size used per [`FaceEmbedder::embed`] call.
    pub fn with_scratch_bytes(mut self, scratch_bytes: usize) -> Self {
        self.scratch_bytes = scratch_bytes;
        self
    }

    /// Borrow the underlying [`ArcFaceResNet`] model.
    pub fn model(&self) -> &ArcFaceResNet {
        &self.model
    }

    /// Extract a unit-normalized embedding directly from an already-aligned square face crop.
    pub fn embed_aligned(&self, aligned_crop: &RgbImage) -> Result<Vec<f32>> {
        let ctx = StepCtx::with_engine(self.engine.clone(), self.scratch_bytes)?;
        self.model.embed_aligned_with_ctx(&ctx, aligned_crop)
    }
}

impl FaceEmbedder for ArcFaceEmbedder {
    fn embed(
        &self,
        face_crop: &RgbImage,
        face_in_crop: &DetectedFace,
    ) -> face_detailer::Result<Vec<f32>> {
        let size = self.model.config.input_size;
        let aligned_img = match warp_face_align(
            face_crop,
            &face_in_crop.landmarks,
            AlignTemplate::ArcFace112,
            size,
        ) {
            Ok(aligned) => aligned.image,
            Err(_) => {
                // Graceful fallback when a caller provides a pre-cropped patch without valid
                // 5-point landmarks.
                let data = resize_bilinear_rgb8(
                    &face_crop.data,
                    face_crop.width,
                    face_crop.height,
                    size,
                    size,
                    RoundingMode::HalfAwayFromZero,
                )?;
                RgbImage::new(size, size, data)?
            }
        };
        self.embed_aligned(&aligned_img).map_err(|e| match e {
            FaceSwapError::Detailer(de) => de,
            FaceSwapError::Strassen(se) => FaceDetailerError::Strassen(se),
            FaceSwapError::Media(me) => FaceDetailerError::Media(me),
            other => FaceDetailerError::Config(other.to_string()),
        })
    }
}

// ============================================================================
// Multi-Angle Reference Identity Aggregation (`MultiRefIdentity`)
// ============================================================================

/// Configuration for [`MultiRefIdentity`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiRefConfig {
    /// Minimum cosine similarity to the consensus medoid embedding required to include a
    /// reference photo in the averaged identity anchor (default `0.45`).
    pub min_member_similarity: f32,
}

impl Default for MultiRefConfig {
    fn default() -> Self {
        Self {
            min_member_similarity: 0.45,
        }
    }
}

impl MultiRefConfig {
    pub fn validate(&self) -> Result<()> {
        if !self.min_member_similarity.is_finite()
            || !(-1.0..=1.0).contains(&self.min_member_similarity)
        {
            return Err(FaceSwapError::Config(format!(
                "MultiRefConfig min_member_similarity must be finite in [-1.0, 1.0], got {}",
                self.min_member_similarity
            )));
        }
        Ok(())
    }
}

/// Robust multi-photo identity anchor built by averaging L2-normalized embeddings of the same
/// person across multiple angles/lighting conditions with automatic outlier rejection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiRefIdentity {
    /// Unit-normalized consensus identity embedding.
    pub embedding: Vec<f32>,
    /// Indices of input reference photos accepted into the consensus anchor.
    pub accepted_indices: Vec<usize>,
    /// Indices of input reference photos rejected as outliers (cosine similarity below threshold).
    pub rejected_indices: Vec<usize>,
    /// Per-input cosine similarity against the anchor medoid before final averaging.
    pub member_similarities: Vec<f32>,
    /// Optional human-readable label (e.g., character name).
    pub label: Option<String>,
}

pub(crate) fn l2_normalize_vec(v: &[f32]) -> Result<Vec<f32>> {
    if v.is_empty() {
        return Err(FaceSwapError::Config(
            "identity embedding must be non-empty".into(),
        ));
    }
    let mut norm_sq = 0.0_f64;
    for &x in v {
        if !x.is_finite() {
            return Err(FaceSwapError::Config(
                "identity embedding contains non-finite value".into(),
            ));
        }
        norm_sq += f64::from(x) * f64::from(x);
    }
    if norm_sq <= 1e-24 {
        return Err(FaceSwapError::Config(
            "identity embedding has zero L2 norm".into(),
        ));
    }
    let inv = 1.0 / norm_sq.sqrt();
    Ok(v.iter().map(|&x| (f64::from(x) * inv) as f32).collect())
}

impl MultiRefIdentity {
    /// Build a [`MultiRefIdentity`] from one or more raw or L2-normalized embeddings of the same
    /// person, rejecting outliers whose cosine similarity to the consensus medoid falls below
    /// `cfg.min_member_similarity`.
    pub fn from_embeddings(
        embeddings: &[Vec<f32>],
        cfg: &MultiRefConfig,
        label: Option<String>,
    ) -> Result<Self> {
        cfg.validate()?;
        if embeddings.is_empty() {
            return Err(FaceSwapError::Config(
                "MultiRefIdentity requires at least one reference embedding".into(),
            ));
        }
        let dim = embeddings[0].len();
        let mut normed = Vec::with_capacity(embeddings.len());
        for (i, e) in embeddings.iter().enumerate() {
            if e.len() != dim {
                return Err(FaceSwapError::Config(format!(
                    "MultiRefIdentity embedding[{i}] dim {} != expected {dim}",
                    e.len()
                )));
            }
            normed.push(l2_normalize_vec(e)?);
        }

        let n = normed.len();
        if n == 1 {
            return Ok(Self {
                embedding: normed.remove(0),
                accepted_indices: vec![0],
                rejected_indices: Vec::new(),
                member_similarities: vec![1.0],
                label,
            });
        }

        // Choose the medoid (highest total pairwise cosine similarity, breaking ties toward
        // earlier index) so even a minority of completely wrong-person outliers cannot corrupt
        // the consensus reference.
        let mut pairwise = vec![vec![1.0_f32; n]; n];
        for i in 0..n {
            for j in (i + 1)..n {
                let s = cosine_similarity(&normed[i], &normed[j])?;
                pairwise[i][j] = s;
                pairwise[j][i] = s;
            }
        }

        let mut medoid_idx = 0usize;
        let mut best_sum = f64::NEG_INFINITY;
        for (i, row) in pairwise.iter().enumerate() {
            let sum: f64 = row.iter().map(|&s| f64::from(s)).sum();
            if sum > best_sum + 1e-9 {
                best_sum = sum;
                medoid_idx = i;
            }
        }

        let member_similarities = pairwise[medoid_idx].clone();
        let mut accepted_indices = Vec::with_capacity(n);
        let mut rejected_indices = Vec::new();
        for (i, &sim) in member_similarities.iter().enumerate() {
            if i == medoid_idx || sim >= cfg.min_member_similarity {
                accepted_indices.push(i);
            } else {
                rejected_indices.push(i);
            }
        }

        let mut accum = vec![0.0_f64; dim];
        for &idx in &accepted_indices {
            for (a, &v) in accum.iter_mut().zip(&normed[idx]) {
                *a += f64::from(v);
            }
        }
        let inv_cnt = 1.0 / (accepted_indices.len() as f64);
        let mean_f32: Vec<f32> = accum.into_iter().map(|v| (v * inv_cnt) as f32).collect();
        let embedding = l2_normalize_vec(&mean_f32)?;

        Ok(Self {
            embedding,
            accepted_indices,
            rejected_indices,
            member_similarities,
            label,
        })
    }

    /// Embed a set of `(crop, face_in_crop)` references for one person and aggregate them via
    /// [`Self::from_embeddings`].
    pub fn from_crops(
        embedder: &dyn FaceEmbedder,
        crops: &[(&RgbImage, &DetectedFace)],
        cfg: &MultiRefConfig,
        label: Option<String>,
    ) -> Result<Self> {
        cfg.validate()?;
        let mut embs = Vec::with_capacity(crops.len());
        for &(img, face) in crops {
            embs.push(embedder.embed(img, face)?);
        }
        Self::from_embeddings(&embs, cfg, label)
    }

    /// Return the input index of the accepted photo most representative of the consensus identity.
    pub fn representative_index(&self) -> usize {
        self.accepted_indices
            .iter()
            .copied()
            .max_by(|&a, &b| {
                self.member_similarities[a]
                    .total_cmp(&self.member_similarities[b])
                    .then_with(|| b.cmp(&a))
            })
            .unwrap_or(0)
    }
}

#[cfg(test)]
mod unit_tests {
    use strassen::{QuantLane, SmArch};

    use super::*;

    #[test]
    fn prelu_and_se_block_match_scalar_reference() {
        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(engine.clone(), 4 * 1024 * 1024).unwrap();
        let wl = WeightLoader::synthetic_on(engine, QuantLane::Bf16, 19);

        let (b, c, h, w) = (2usize, 4usize, 3usize, 3usize);
        let hw = h * w;
        let x_vals: Vec<f32> = (0..(b * c * hw))
            .map(|i| ((i as f32) * 0.41).sin() * 2.0)
            .collect();
        let x_t = ctx.from_host_f32(&x_vals, [b, c, h, w]).unwrap().with_layout(Layout::Nchw);

        let prelu = PReLU::from_loader(&wl, "prelu_test", c).unwrap();
        let wv = ctx.to_host_f32(prelu.weight.as_tensor()).unwrap();
        let out = ctx.to_host_f32(&prelu.forward(&ctx, &x_t).unwrap()).unwrap();
        for bi in 0..b {
            for (ci, &slope) in wv.iter().enumerate().take(c) {
                let base = (bi * c + ci) * hw;
                for i in 0..hw {
                    let v = x_vals[base + i];
                    let expected = if v >= 0.0 { v } else { slope * v };
                    assert!(
                        (out[base + i] - expected).abs() <= 1e-6,
                        "PReLU mismatch at ({bi},{ci},{i}): got {} vs {expected}",
                        out[base + i]
                    );
                }
            }
        }

        let se = SeBlock::from_loader(&wl, "se_test", c, 2).unwrap();
        let se_out = ctx.to_host_f32(&se.forward(&ctx, &x_t).unwrap()).unwrap();
        let pooled = nn::adaptive_avg_pool2d_1x1(&ctx, &x_t).unwrap();
        let h1 = nn::unary(&ctx, &se.fc1.forward(&ctx, &pooled).unwrap(), nn::UnaryOp::Relu).unwrap();
        let gate = nn::unary(&ctx, &se.fc2.forward(&ctx, &h1).unwrap(), nn::UnaryOp::Sigmoid).unwrap();
        let gv = ctx.to_host_f32(&gate).unwrap();
        for bi in 0..b {
            for ci in 0..c {
                let s = gv[bi * c + ci];
                let base = (bi * c + ci) * hw;
                for i in 0..hw {
                    let expected = x_vals[base + i] * s;
                    assert!(
                        (se_out[base + i] - expected).abs() <= 1e-6,
                        "SeBlock mismatch at ({bi},{ci},{i}): got {} vs {expected}",
                        se_out[base + i]
                    );
                }
            }
        }
    }
}
