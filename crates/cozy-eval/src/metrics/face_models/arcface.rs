//! Native Strassen 512-D Face Identity Encoder (**IResNet-100 / AuraFace-v1**, IR-SE50 /
//! ArcFace-50, ResNet-18, and compact test config) authored purely on `strassen::author::Net`,
//! implementing [`FaceEmbedder`].

use std::sync::Arc;

use serde::{Deserialize, Serialize};
#[cfg(test)]
use strassen::WeightManifest;
#[cfg(test)]
use strassen::author::derive_manifest_from_graph;
use strassen::author::{
    AuthorError, AuthorResult, BiasMode, CheckpointWeightStore, ComputeOutcome, HostNet,
    HostTensor, Net, OperationId, Value,
};
use strassen::engine::Engine;
use strassen::exec::TensorDesc;
use strassen::{DType, Layout};
use strassen_media::{RgbImage, RoundingMode, resize_bilinear_rgb8, rgb8_to_nchw_neg1_1};

use super::align::{AlignTemplate, warp_face_align};
use super::matcher::FaceEmbedder;
use super::yunet::DetectedFace;
use crate::metrics::vit::author_err;
use crate::{EvalError, Result};

const BATCH_NORM_EPS: f32 = 1e-5;
const L2_NORM_EPS: f32 = 1e-12;
const ARCFACE: OperationId = OperationId::new("cozy_eval", "arcface");

fn host_f32(values: &[f32], desc: TensorDesc) -> Result<HostTensor> {
    let t = HostTensor::from_f32(values, desc.shape).map_err(author_err("pack ArcFace tensor"))?;
    Ok(t.with_layout(desc.layout))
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

    /// Compact **IR-SE** config at full `112×112 -> 512-D` geometry (`stem=8`, 1 block/stage).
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
            return Err(EvalError::Config(format!(
                "ArcFaceConfig input_size must be a positive multiple of 16, got {}",
                self.input_size
            )));
        }
        if self.stem_channels == 0 || self.embedding_dim == 0 {
            return Err(EvalError::Config(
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
                return Err(EvalError::Config(format!(
                    "ArcFaceConfig stage[{idx}] requires positive channels and blocks, got ch={ch}, blocks={blks}"
                )));
            }
            if self.use_se && (self.se_reduction == 0 || ch < self.se_reduction) {
                return Err(EvalError::Config(format!(
                    "ArcFaceConfig stage[{idx}] channels ({ch}) must be >= se_reduction ({})",
                    self.se_reduction
                )));
            }
        }
        Ok(())
    }

    /// The weights [`arcface_forward`] reads for this configuration, all FP32 (tests only).
    #[cfg(test)]
    pub(crate) fn canonical_manifest(&self) -> Result<WeightManifest> {
        self.validate()?;
        let graph = Net::record(
            &[("image", self.input_desc(1))],
            &super::test_support::Fp32Probe,
            |net, ins| arcface_forward(net, ins[0], self, false),
        )
        .map_err(author_err("record ArcFace manifest"))?;
        derive_manifest_from_graph(&graph, |_| false).map_err(author_err("derive ArcFace manifest"))
    }

    fn input_desc(&self, batch: usize) -> TensorDesc {
        TensorDesc::new(
            vec![batch, 3, self.input_size, self.input_size],
            DType::F32,
            Layout::Nchw,
        )
    }
}

// ============================================================================
// Pure `strassen::author::Net` Building Blocks (`PReLU`, `SeBlock`, `IrBasicBlock`)
// ============================================================================

fn shape4<'p>(net: &Net<'p>, x: Value<'p>, op: &str) -> AuthorResult<[usize; 4]> {
    let s = net.shape(x)?;
    if s.len() != 4 {
        return Err(AuthorError::InvalidShape {
            op: op.to_owned(),
            detail: format!("expected 4D NCHW tensor, got {s:?}"),
        });
    }
    Ok([s[0], s[1], s[2], s[3]])
}

/// Per-channel Parametric ReLU (`y = max(0, x) + w_c * min(0, x)`) on NCHW `[B, C, H, W]`.
pub fn prelu_forward<'p>(net: &Net<'p>, name: &str, x: Value<'p>) -> AuthorResult<Value<'p>> {
    let [b, c, h, w] = shape4(net, x, "PReLU")?;
    let hw = h * w;
    let weight = net.sub(name).weight_tensor("weight", &[c], DType::F32)?;
    let pos = net.relu(x)?;
    let neg = net.subtract(x, pos)?;

    let w_bc = if b == 1 {
        weight
    } else {
        net.concat(&vec![weight; b], 0)?
    };
    let w_4d = net.reshape(w_bc, [b * c, 1, 1, 1])?;
    let neg_4d = net.reshape(neg, [b * c, hw, 1, 1])?;
    let scaled_4d = net.mul_spatial_gate(neg_4d, w_4d)?;
    let scaled = net.reshape(scaled_4d, [b, c, h, w])?;
    net.add(pos, scaled)
}

/// Squeeze-and-Excitation channel attention block (`AvgPool1x1 -> FC -> ReLU -> FC -> Sigmoid -> Scale`).
pub fn se_block_forward<'p>(
    se: &Net<'p>,
    x: Value<'p>,
    channels: usize,
    reduction: usize,
) -> AuthorResult<Value<'p>> {
    let [b, c, h, w] = shape4(se, x, "SeBlock")?;
    let hw = h * w;
    let mid = (channels / reduction.max(1)).max(1);
    let pooled = se.adaptive_avg_pool2d_1x1(x)?;
    let h1 = se.relu(se.conv2d_grouped(
        "fc1",
        pooled,
        mid,
        [1, 1],
        [1, 1],
        [0, 0],
        1,
        BiasMode::Required,
    )?)?;
    let gate = se.sigmoid(se.conv2d_grouped(
        "fc2",
        h1,
        channels,
        [1, 1],
        [1, 1],
        [0, 0],
        1,
        BiasMode::Required,
    )?)?;
    let gated = se.mul_spatial_gate(
        se.reshape(x, [b * c, hw, 1, 1])?,
        se.reshape(gate, [b * c, 1, 1, 1])?,
    )?;
    se.reshape(gated, [b, c, h, w])
}

#[allow(clippy::too_many_arguments)]
fn ir_basic_block_forward<'p>(
    blk: &Net<'p>,
    x: Value<'p>,
    in_channels: usize,
    out_channels: usize,
    stride: usize,
    use_se: bool,
    se_reduction: usize,
    abs_var: bool,
) -> AuthorResult<Value<'p>> {
    let shortcut = if stride != 1 || in_channels != out_channels {
        let ds = blk.sub("downsample");
        let c0 = ds.conv2d_grouped(
            "0",
            x,
            out_channels,
            [1, 1],
            [stride, stride],
            [0, 0],
            1,
            BiasMode::None,
        )?;
        ds.batch_norm_2d("1", c0, BATCH_NORM_EPS, abs_var)?
    } else {
        x
    };

    let mut h = blk.batch_norm_2d("bn1", x, BATCH_NORM_EPS, abs_var)?;
    h = blk.conv2d_grouped(
        "conv1",
        h,
        out_channels,
        [3, 3],
        [1, 1],
        [1, 1],
        1,
        BiasMode::None,
    )?;
    h = blk.batch_norm_2d("bn2", h, BATCH_NORM_EPS, abs_var)?;
    h = prelu_forward(blk, "prelu", h)?;
    h = blk.conv2d_grouped(
        "conv2",
        h,
        out_channels,
        [3, 3],
        [stride, stride],
        [1, 1],
        1,
        BiasMode::None,
    )?;
    h = blk.batch_norm_2d("bn3", h, BATCH_NORM_EPS, abs_var)?;
    if use_se {
        h = se_block_forward(&blk.sub("se"), h, out_channels, se_reduction)?;
    }
    blk.add(h, shortcut)
}

/// Complete pure-math ArcFace / IResNet forward pass on `strassen::author::Net`:
/// NCHW `[B, 3, input_size, input_size]` F32 in `[-1, 1]` -> L2-normalized `[B, embedding_dim]` F32.
pub fn arcface_forward<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    cfg: &ArcFaceConfig,
    abs_var: bool,
) -> AuthorResult<Value<'p>> {
    let [b, c, h_in, w_in] = shape4(net, x, "ArcFaceResNet")?;
    if c != 3 || h_in != cfg.input_size || w_in != cfg.input_size {
        return Err(AuthorError::InvalidShape {
            op: "ArcFaceResNet".to_owned(),
            detail: format!(
                "expected [B, 3, {s}, {s}], got [{b}, {c}, {h_in}, {w_in}]",
                s = cfg.input_size
            ),
        });
    }
    let x_f32 = if net.dtype(x)? == DType::F32 {
        x
    } else {
        net.cast(x, DType::F32)?
    };

    let mut h = net.conv2d_grouped(
        "conv1",
        x_f32,
        cfg.stem_channels,
        [3, 3],
        [1, 1],
        [1, 1],
        1,
        BiasMode::None,
    )?;
    h = net.batch_norm_2d("bn1", h, BATCH_NORM_EPS, abs_var)?;
    h = prelu_forward(net, "prelu", h)?;

    let mut in_c = cfg.stem_channels;
    for (stage_idx, (&out_c, &num_blocks)) in cfg
        .stage_channels
        .iter()
        .zip(cfg.stage_blocks.iter())
        .enumerate()
    {
        let stage_net = net.sub(format!("layer{}", stage_idx + 1));
        for blk_idx in 0..num_blocks {
            let stride = if blk_idx == 0 { 2 } else { 1 };
            let blk_in = if blk_idx == 0 { in_c } else { out_c };
            let blk_x = h;
            h = stage_net.block(blk_idx, "", |blk| {
                ir_basic_block_forward(
                    blk,
                    blk_x,
                    blk_in,
                    out_c,
                    stride,
                    cfg.use_se,
                    cfg.se_reduction,
                    abs_var,
                )
            })?;
        }
        in_c = out_c;
    }

    h = net.batch_norm_2d("bn2", h, BATCH_NORM_EPS, abs_var)?;
    let final_side = cfg.final_spatial_size();
    let flat_dim = in_c * final_side * final_side;
    let flat = net.reshape(h, [b, flat_dim])?;
    let proj = net.linear_bias("fc", flat, cfg.embedding_dim)?;
    let proj_4d = net.reshape(proj, [b, cfg.embedding_dim, 1, 1])?;
    let normed_4d = net.batch_norm_2d("features", proj_4d, BATCH_NORM_EPS, abs_var)?;
    let normed_2d = net.reshape(normed_4d, [b, cfg.embedding_dim])?;
    net.l2_normalize_rows(normed_2d, L2_NORM_EPS)
}

// ============================================================================
// Complete Native Strassen `ArcFaceResNet` & `ArcFaceEmbedder`
// ============================================================================

/// Eval-mode **IResNet / IR-SE / ArcFace** face identity encoder bound to one engine.
#[derive(Debug, Clone)]
pub struct ArcFaceResNet {
    pub config: ArcFaceConfig,
    net: HostNet,
    abs_var: bool,
}

impl ArcFaceResNet {
    /// Bind FP32 weights in `store` to `engine`, checking every weight the network reads.
    pub fn from_store(
        engine: Arc<Engine>,
        store: Arc<CheckpointWeightStore>,
        config: ArcFaceConfig,
    ) -> Result<Self> {
        config.validate()?;
        let net = HostNet::new(engine, store, ARCFACE);
        net.check(&[("image", config.input_desc(1))], |net, x| {
            Ok(vec![arcface_forward(net, x[0], &config, false)?])
        })
        .map_err(author_err("check ArcFace weights"))?;
        Ok(Self {
            config,
            net,
            abs_var: false,
        })
    }

    /// Deterministic synthetic weights for offline CPU unit tests only.
    #[cfg(test)]
    pub(crate) fn synthetic(
        engine: Arc<Engine>,
        config: ArcFaceConfig,
        seed: u64,
    ) -> Result<Self> {
        let store = super::test_support::synthetic_store(&config.canonical_manifest()?, seed)
            .map_err(author_err("build synthetic ArcFace store"))?;
        Ok(Self {
            config,
            net: HostNet::new(engine, store, ARCFACE),
            abs_var: true,
        })
    }

    /// The same weights bound onto `engine`.
    pub fn with_engine(&self, engine: Arc<Engine>) -> Self {
        Self {
            config: self.config.clone(),
            net: self.net.on_engine(engine),
            abs_var: self.abs_var,
        }
    }

    /// Execute the forward pass on an NCHW `[batch, 3, input_size, input_size]` F32 slice in
    /// `[-1, 1]`, returning L2-normalized `[batch * embedding_dim]` FP32 embeddings + telemetry.
    pub fn forward_nchw(
        &self,
        nchw: &[f32],
        batch: usize,
        vram_cap: Option<u64>,
    ) -> Result<(Vec<f32>, ComputeOutcome)> {
        let s = self.config.input_size;
        let expected = batch.saturating_mul(3 * s * s);
        if batch == 0 || nchw.len() != expected {
            return Err(EvalError::Metric(format!(
                "ArcFaceResNet expects [{batch}, 3, {s}, {s}] ({expected} elems), got len {}",
                nchw.len()
            )));
        }
        let image = host_f32(nchw, self.config.input_desc(batch))?;
        let (out, outcome) = self
            .net
            .run(&[("image", &image)], vram_cap, |net, x| {
                Ok(vec![arcface_forward(
                    net,
                    x[0],
                    &self.config,
                    self.abs_var,
                )?])
            })
            .map_err(author_err("run ArcFace"))?;
        Ok((
            out[0].to_f32().map_err(author_err("read ArcFace output"))?,
            outcome,
        ))
    }

    /// Extract a unit-normalized host `Vec<f32>` embedding from an aligned RGB face crop.
    pub fn embed_aligned(&self, aligned_crop: &RgbImage) -> Result<Vec<f32>> {
        self.embed_aligned_with_vram_cap(aligned_crop, None)
    }

    /// Extract a unit-normalized host `Vec<f32>` embedding with an optional software VRAM cap.
    pub fn embed_aligned_with_vram_cap(
        &self,
        aligned_crop: &RgbImage,
        vram_cap: Option<u64>,
    ) -> Result<Vec<f32>> {
        let nchw = preprocess_arcface_112(aligned_crop, self.config.input_size)?;
        let (emb, _) = self.forward_nchw(&nchw, 1, vram_cap)?;
        Ok(emb)
    }
}

/// Preprocess an aligned RGB face crop to NCHW FP32 in `[-1.0, 1.0]` (`(rgb - 127.5) / 127.5`),
/// bilinearly resizing to `input_size × input_size` if needed.
pub fn preprocess_arcface_112(image: &RgbImage, input_size: usize) -> Result<Vec<f32>> {
    if image.width == 0 || image.height == 0 {
        return Err(EvalError::Metric(format!(
            "ArcFace input crop must be non-empty, got {}x{}",
            image.width, image.height
        )));
    }
    if input_size == 0 {
        return Err(EvalError::Config(
            "ArcFace input_size must be non-zero".into(),
        ));
    }
    let s_u32 = u32::try_from(input_size).map_err(|_| {
        EvalError::Metric(format!("ArcFace input_size {input_size} exceeds u32::MAX"))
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

/// Ready-to-use [`FaceEmbedder`] wrapping a loaded [`ArcFaceResNet`] model on a Strassen [`Engine`].
#[derive(Debug, Clone)]
pub struct ArcFaceEmbedder {
    model: ArcFaceResNet,
    vram_cap: Option<u64>,
}

impl ArcFaceEmbedder {
    /// Wrap an [`ArcFaceResNet`] bound onto `engine`.
    pub fn new(model: ArcFaceResNet, engine: Arc<Engine>) -> Self {
        Self {
            model: model.with_engine(engine),
            vram_cap: None,
        }
    }

    /// Configure an optional software VRAM cap forwarded to `OomStepDownRunner`.
    pub fn with_vram_cap(mut self, vram_cap: Option<u64>) -> Self {
        self.vram_cap = vram_cap;
        self
    }

    /// Borrow the underlying [`ArcFaceResNet`] model.
    pub fn model(&self) -> &ArcFaceResNet {
        &self.model
    }

    /// Extract a unit-normalized embedding directly from an already-aligned square face crop.
    pub fn embed_aligned(&self, aligned_crop: &RgbImage) -> Result<Vec<f32>> {
        self.model
            .embed_aligned_with_vram_cap(aligned_crop, self.vram_cap)
    }
}

impl FaceEmbedder for ArcFaceEmbedder {
    fn embed(&self, face_crop: &RgbImage, face_in_crop: &DetectedFace) -> Result<Vec<f32>> {
        let size = self.model.config.input_size;
        let aligned_img = match warp_face_align(
            face_crop,
            &face_in_crop.landmarks,
            AlignTemplate::ArcFace112,
            size,
        ) {
            Ok(aligned) => aligned.image,
            Err(_) => {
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
        self.embed_aligned(&aligned_img)
    }
}

#[cfg(test)]
mod unit_tests {
    use strassen::SmArch;
    use strassen::author::WeightSlot;

    use super::*;

    #[test]
    fn prelu_and_se_block_match_scalar_reference() {
        let engine = Engine::cpu(SmArch::Sm89);
        let (b, c, h, w) = (2usize, 4usize, 3usize, 3usize);
        let hw = h * w;
        let x_vals: Vec<f32> = (0..(b * c * hw))
            .map(|i| ((i as f32) * 0.41).sin() * 2.0)
            .collect();
        let x = host_f32(
            &x_vals,
            TensorDesc::new(vec![b, c, h, w], DType::F32, Layout::Nchw),
        )
        .unwrap();
        let run = |weights: &[(&str, Vec<usize>, &[f32])],
                   forward: &dyn for<'p> Fn(&Net<'p>, Value<'p>) -> AuthorResult<Value<'p>>| {
            let store = CheckpointWeightStore::new();
            for (key, shape, values) in weights {
                store
                    .insert_f32(WeightSlot::DEFAULT, *key, shape.clone(), values)
                    .unwrap();
            }
            let net = HostNet::new(
                Arc::clone(&engine),
                Arc::new(store),
                OperationId::new("cozy_eval", "arcface_test"),
            );
            let (out, _) = net
                .run(&[("x", &x)], None, |net, ins| Ok(vec![forward(net, ins[0])?]))
                .unwrap();
            out[0].to_f32().unwrap()
        };

        // 1. PReLU parity
        let prelu_w = vec![0.15_f32, 0.25, -0.1, 0.4];
        let out = run(&[("prelu_test.weight", vec![c], &prelu_w)], &|net, x| {
            prelu_forward(net, "prelu_test", x)
        });
        for bi in 0..b {
            for (ci, &slope) in prelu_w.iter().enumerate() {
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

        // 2. SeBlock parity
        let mid = 2usize;
        let fc1_w: Vec<f32> = (0..(mid * c)).map(|i| (i as f32) * 0.1 - 0.3).collect();
        let fc1_b = vec![0.05_f32, -0.1];
        let fc2_w: Vec<f32> = (0..(c * mid)).map(|i| (i as f32) * 0.08 - 0.2).collect();
        let fc2_b = vec![0.1_f32, -0.05, 0.2, 0.0];
        let se_out = run(
            &[
                ("se_test.fc1.weight", vec![mid, c, 1, 1], &fc1_w),
                ("se_test.fc1.bias", vec![mid], &fc1_b),
                ("se_test.fc2.weight", vec![c, mid, 1, 1], &fc2_w),
                ("se_test.fc2.bias", vec![c], &fc2_b),
            ],
            &|net, x| se_block_forward(&net.sub("se_test"), x, c, 2),
        );
        for bi in 0..b {
            let mut pooled = vec![0.0_f32; c];
            for ci in 0..c {
                let base = (bi * c + ci) * hw;
                pooled[ci] = x_vals[base..base + hw].iter().sum::<f32>() / (hw as f32);
            }
            let mut h1 = vec![0.0_f32; mid];
            for m in 0..mid {
                let mut acc = fc1_b[m];
                for ci in 0..c {
                    acc += pooled[ci] * fc1_w[m * c + ci];
                }
                h1[m] = acc.max(0.0);
            }
            for ci in 0..c {
                let mut acc = fc2_b[ci];
                for m in 0..mid {
                    acc += h1[m] * fc2_w[ci * mid + m];
                }
                let gate = 1.0 / (1.0 + (-acc).exp());
                let base = (bi * c + ci) * hw;
                for i in 0..hw {
                    let expected = x_vals[base + i] * gate;
                    assert!(
                        (se_out[base + i] - expected).abs() <= 1e-5,
                        "SeBlock mismatch at ({bi},{ci},{i}): got {} vs {expected}",
                        se_out[base + i]
                    );
                }
            }
        }
    }
}
