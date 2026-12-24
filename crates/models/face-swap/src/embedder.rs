//! Native Strassen 512-D Face Identity Encoder (**IResNet-100 / AuraFace-v1**, IR-SE50 /
//! ArcFace-50, ResNet-18, and tiny test config) authored purely on `strassen::author::Net` +
//! `LocalComputeHost<CudaExecBackend>` + `OomStepDownRunner`, implementing
//! [`face_detailer::FaceEmbedder`], plus outlier-rejecting [`MultiRefIdentity`].

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::{Arc, Mutex};

use face_detailer::{DetectedFace, FaceDetailerError, FaceEmbedder, cosine_similarity};
use serde::{Deserialize, Serialize};
use strassen::author::pipeline::Request;
use strassen::author::{
    AuthorError, AuthorResult, BiasMode, ComputeOutcome, LocalComputeHost, MemoryWeightResolver,
    Net, OperationId, RequestSpec, Value, WeightMeta, WeightResolver, WeightSlot,
    compile_plan_for, decode_f32_slice, encode_f32_slice,
};
use strassen::engine::Engine;
use strassen::exec::{
    CudaExecBackend, ExecBackend, ExecError, HardwareBudget, LiveBackendStats, LiveExecBackend,
    OomStepDownRunner, OpKind, TensorDesc, WeightByteSource, WeightEncoding,
};
use strassen::{DType, Layout};
use strassen::manifest::WeightManifest;
use strassen::weights::WeightLoader;
use strassen_media::{RgbImage, RoundingMode, resize_bilinear_rgb8, rgb8_to_nchw_neg1_1};
use tensorfs::format::Dtype as CozyDtype;
use tensorfs::store::Checkpoint;

use crate::align::{AlignTemplate, warp_face_align};
use crate::{FaceSwapError, Result};

/// Canonical TensorFS component name for the ArcFace face identity encoder weights.
pub const ARCFACE_COMPONENT_NAME: &str = "face_embedder";

const BATCH_NORM_EPS: f32 = 1e-5;
const L2_NORM_EPS: f32 = 1e-12;

// ============================================================================
// Shared `strassen::author` Weight Binding & Execution Helpers
// ============================================================================

pub(crate) struct ManifestProbeResolver;

impl WeightResolver for ManifestProbeResolver {
    fn resolve(&self, _slot: &str, _key: &str) -> AuthorResult<WeightMeta> {
        Ok(WeightMeta::new(4, WeightEncoding::F32))
    }

    fn contains(&self, _slot: &str, _key: &str) -> bool {
        true
    }
}

pub(crate) struct MapWeightSource {
    weights: Arc<BTreeMap<String, Vec<u8>>>,
}

impl MapWeightSource {
    pub(crate) fn new(weights: BTreeMap<String, Vec<u8>>) -> Self {
        Self {
            weights: Arc::new(weights),
        }
    }
}

impl WeightByteSource for MapWeightSource {
    fn load_weight_bytes(&self, slot: &str, key: &str) -> std::result::Result<Vec<u8>, ExecError> {
        self.weights
            .get(key)
            .cloned()
            .ok_or_else(|| ExecError::MissingWeight {
                slot: slot.to_owned(),
                key: key.to_owned(),
            })
    }
}

pub(crate) struct CheckpointF32WeightSource {
    checkpoint: Arc<Checkpoint>,
    component: String,
    key_prefix: String,
    src_dtypes: BTreeMap<String, CozyDtype>,
}

impl CheckpointF32WeightSource {
    pub(crate) fn new(
        checkpoint: Arc<Checkpoint>,
        component: &str,
        key_prefix: &str,
    ) -> Result<Self> {
        let comp = checkpoint.header().component(component).ok_or_else(|| {
            FaceSwapError::Config(format!(
                "face-swap checkpoint missing component {component:?}"
            ))
        })?;
        let mut src_dtypes = BTreeMap::new();
        for t in &comp.tensors {
            let bare = if key_prefix.is_empty() {
                t.key.as_str()
            } else {
                t.key.strip_prefix(key_prefix).unwrap_or(t.key.as_str())
            };
            src_dtypes.insert(bare.to_owned(), t.dtype.clone());
        }
        Ok(Self {
            checkpoint,
            component: component.to_owned(),
            key_prefix: key_prefix.to_owned(),
            src_dtypes,
        })
    }
}

impl WeightByteSource for CheckpointF32WeightSource {
    fn load_weight_bytes(&self, _slot: &str, key: &str) -> std::result::Result<Vec<u8>, ExecError> {
        let full_key = if self.key_prefix.is_empty() {
            key.to_owned()
        } else {
            format!("{}{key}", self.key_prefix)
        };
        let raw = self
            .checkpoint
            .read(&self.component, &full_key)
            .map_err(|e| ExecError::Backend {
                context: format!("checkpoint read {full_key}"),
                detail: e.to_string(),
            })?;
        let src_dt = self.src_dtypes.get(key).cloned().unwrap_or(CozyDtype::F32);
        match src_dt {
            CozyDtype::F32 => Ok(raw),
            CozyDtype::BF16 => {
                let vals = decode_f32_slice(&raw, DType::Bf16).map_err(|e| ExecError::Backend {
                    context: format!("decode BF16 {full_key}"),
                    detail: e.to_string(),
                })?;
                encode_f32_slice(&vals, DType::F32).map_err(|e| ExecError::Backend {
                    context: format!("encode F32 {full_key}"),
                    detail: e.to_string(),
                })
            }
            CozyDtype::F16 => {
                let vals = decode_f32_slice(&raw, DType::Fp16).map_err(|e| ExecError::Backend {
                    context: format!("decode F16 {full_key}"),
                    detail: e.to_string(),
                })?;
                encode_f32_slice(&vals, DType::F32).map_err(|e| ExecError::Backend {
                    context: format!("encode F32 {full_key}"),
                    detail: e.to_string(),
                })
            }
            other => Err(ExecError::Backend {
                context: format!("checkpoint dtype {full_key}"),
                detail: format!("unsupported face-swap weight dtype {other:?} -> F32"),
            }),
        }
    }
}

pub(crate) fn hardware_budget_for_engine(
    engine: &Engine,
    vram_cap_bytes: Option<u64>,
) -> HardwareBudget {
    let usable_vram_bytes = match engine.mem_info() {
        Some((used, total)) if total > used => total - used,
        Some((_, total)) if total > 0 => total,
        _ => 16 * 1024 * 1024 * 1024,
    };
    HardwareBudget {
        usable_vram_bytes,
        vram_cap_bytes,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 5.0,
    }
}

pub(crate) fn map_author_err(err: AuthorError) -> FaceSwapError {
    match err {
        AuthorError::Cancelled => FaceSwapError::Strassen(strassen::Error::Cancelled),
        AuthorError::Strassen(e) => FaceSwapError::Strassen(e),
        other => FaceSwapError::Backend(other.to_string()),
    }
}

pub(crate) fn deterministic_f32_bytes(key: &str, shape: &[usize], seed: u64) -> Vec<u8> {
    let numel: usize = shape.iter().copied().product();
    let vals: Vec<f32> = if key.ends_with(".running_mean") {
        vec![0.0_f32; numel]
    } else if key.ends_with(".running_var") {
        vec![1.0_f32; numel]
    } else if key.contains("bn")
        || key.contains("features.")
        || key.ends_with(".downsample.1.weight")
        || key.ends_with(".downsample.1.bias")
    {
        if key.ends_with(".weight") {
            vec![1.0_f32; numel]
        } else {
            vec![0.0_f32; numel]
        }
    } else if key.contains("prelu") {
        vec![0.25_f32; numel]
    } else if key.ends_with(".bias") {
        vec![0.0_f32; numel]
    } else {
        let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
        for b in key.as_bytes() {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(u64::from(*b) + 1);
        }
        let fan_in = if shape.len() >= 2 {
            shape.iter().skip(1).copied().product::<usize>().max(1)
        } else {
            1
        };
        let scale = (2.0_f32 / (fan_in as f32)).sqrt().min(0.25);
        (0..numel)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let bits = (state >> 40) as u32;
                let u = (bits as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
                u * scale
            })
            .collect()
    };
    let mut bytes = Vec::with_capacity(numel * 4);
    for v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

pub(crate) fn extract_graph_weight_specs(
    graph: &strassen::exec::OpGraph,
) -> Vec<(String, Vec<usize>)> {
    let mut seen = BTreeSet::new();
    let mut specs = Vec::new();
    let mut push = |key: &str, shape: Vec<usize>| {
        if seen.insert(key.to_owned()) {
            specs.push((key.to_owned(), shape));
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
            } => {
                push(
                    &weight.key,
                    vec![*out_channels, *in_channels / (*groups).max(1), kernel[0], kernel[1]],
                );
                if let Some(b) = bias {
                    push(&b.key, vec![*out_channels]);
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
                push(&weight.key, vec![c]);
                push(&bias.key, vec![c]);
                push(&running_mean.key, vec![c]);
                push(&running_var.key, vec![c]);
            }
            OpKind::WeightConst { weight } => {
                if let Some(desc) = graph.value_desc(node.outputs[0]) {
                    push(&weight.key, desc.shape.clone());
                }
            }
            OpKind::Linear {
                in_features,
                out_features,
                weight,
                bias,
            } => {
                push(&weight.key, vec![*out_features, *in_features]);
                if let Some(b) = bias {
                    push(&b.key, vec![*out_features]);
                }
            }
            _ => {}
        }
    }
    specs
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

    /// Derive every `(key, shape)` FP32 weight specification from ONE recording of [`arcface_forward`].
    pub fn weight_specs(&self) -> Result<Vec<(String, Vec<usize>)>> {
        self.validate()?;
        let in_desc = TensorDesc::new(
            vec![1, 3, self.input_size, self.input_size],
            DType::F32,
            Layout::Nchw,
        );
        let graph = Net::record(&[("image", in_desc)], &ManifestProbeResolver, |net, ins| {
            arcface_forward(net, ins[0], self, false)
        })
        .map_err(map_author_err)?;
        Ok(extract_graph_weight_specs(&graph))
    }

    /// Build the canonical [`WeightManifest`] for this configuration directly from [`arcface_forward`].
    pub fn canonical_manifest(&self) -> Result<WeightManifest> {
        let specs = self.weight_specs()?;
        let wl = WeightLoader::manifest();
        wl.pinned_group("arcface", |g| {
            for (key, shape) in &specs {
                let _ = g.tensor_dtype(key, shape.as_slice(), DType::F32)?;
            }
            Ok(())
        })?;
        Ok(wl.finish_manifest())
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

/// Complete eval-mode **IResNet / IR-SE / ArcFace** face identity encoder on
/// `strassen::author` + `LocalComputeHost<CudaExecBackend>` + `OomStepDownRunner`.
#[derive(Clone)]
pub struct ArcFaceResNet {
    pub config: ArcFaceConfig,
    resolver: MemoryWeightResolver,
    source: Arc<dyn WeightByteSource>,
    host: Arc<Mutex<LocalComputeHost<CudaExecBackend>>>,
    abs_var: bool,
}

impl fmt::Debug for ArcFaceResNet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ArcFaceResNet")
            .field("config", &self.config)
            .field("abs_var", &self.abs_var)
            .finish()
    }
}

impl ArcFaceResNet {
    /// Load a live TensorFS `cozytensors/1` ArcFace checkpoint onto `engine` (CPU or CUDA)
    /// with zero backend `#[cfg]` gates or manual VRAM/graph plumbing.
    pub fn from_checkpoint(
        engine: Arc<Engine>,
        checkpoint: Arc<Checkpoint>,
        component: &str,
        key_prefix: &str,
        config: ArcFaceConfig,
    ) -> Result<Self> {
        let specs = config.weight_specs()?;
        let mut resolver = MemoryWeightResolver::new();
        for (key, shape) in specs {
            resolver
                .insert_f32(WeightSlot::DEFAULT, &key, shape)
                .map_err(map_author_err)?;
        }
        let source: Arc<dyn WeightByteSource> = Arc::new(CheckpointF32WeightSource::new(
            checkpoint,
            component,
            key_prefix,
        )?);
        Self::from_source(engine, config, resolver, source, false)
    }

    /// Construct a deterministic synthetic [`ArcFaceResNet`] on `engine` for fast offline tests.
    pub fn synthetic(engine: Arc<Engine>, config: ArcFaceConfig, seed: u64) -> Result<Self> {
        let specs = config.weight_specs()?;
        let mut resolver = MemoryWeightResolver::new();
        let mut weights = BTreeMap::new();
        for (key, shape) in specs {
            let bytes = deterministic_f32_bytes(&key, &shape, seed);
            resolver
                .insert_f32(WeightSlot::DEFAULT, &key, shape)
                .map_err(map_author_err)?;
            weights.insert(key, bytes);
        }
        let source: Arc<dyn WeightByteSource> = Arc::new(MapWeightSource::new(weights));
        Self::from_source(engine, config, resolver, source, true)
    }

    /// Construct from an explicit [`MemoryWeightResolver`] and [`WeightByteSource`].
    pub fn from_source(
        engine: Arc<Engine>,
        config: ArcFaceConfig,
        resolver: MemoryWeightResolver,
        source: Arc<dyn WeightByteSource>,
        abs_var: bool,
    ) -> Result<Self> {
        config.validate()?;
        let mut backend = LiveExecBackend::new(Arc::clone(&engine));
        backend.bind_weight_source(Arc::clone(&source));
        let budget = hardware_budget_for_engine(&engine, None);
        let spec = RequestSpec::new(1, OperationId::new("face_swap", "arcface"), budget);
        let host = LocalComputeHost::new(spec, backend);
        Ok(Self {
            config,
            resolver,
            source,
            host: Arc::new(Mutex::new(host)),
            abs_var,
        })
    }

    /// Load all ArcFace eval-mode weights from a [`WeightLoader`] (supports manifest dry-runs,
    /// synthetic loaders, host byte maps, and `.safetensors` loaders in `cozy-eval`).
    pub fn from_loader(wl: &WeightLoader, config: ArcFaceConfig) -> Result<Self> {
        let specs = config.weight_specs()?;
        let mut resolver = MemoryWeightResolver::new();
        let mut loaded_map = BTreeMap::new();
        let mut any_real_host = false;

        wl.pinned_group("arcface", |g| {
            for (key, shape) in &specs {
                let wt = g.tensor_dtype(key, shape.as_slice(), DType::F32)?;
                if let Some(vals) = g.read_weight_f32(&wt) {
                    any_real_host = true;
                    let mut bytes = Vec::with_capacity(vals.len() * 4);
                    for v in vals {
                        bytes.extend_from_slice(&v.to_le_bytes());
                    }
                    loaded_map.insert(key.clone(), bytes);
                }
            }
            Ok(())
        })?;

        let synth_seed = wl.synthetic_seed();
        for (key, shape) in &specs {
            resolver
                .insert_f32(WeightSlot::DEFAULT, key, shape.clone())
                .map_err(map_author_err)?;
            if !loaded_map.contains_key(key)
                && let Some(seed) = synth_seed
            {
                loaded_map.insert(key.clone(), deterministic_f32_bytes(key, shape, seed));
            }
        }

        let engine = Engine::cpu(wl.target_arch());
        let source: Arc<dyn WeightByteSource> = Arc::new(MapWeightSource::new(loaded_map));
        Self::from_source(engine, config, resolver, source, !any_real_host)
    }

    /// Rebind this model onto `engine` (no-op clone if already bound to `engine`).
    pub fn with_engine(&self, engine: Arc<Engine>) -> Self {
        let same_engine = {
            let guard = self.host.lock().unwrap_or_else(|e| e.into_inner());
            Arc::ptr_eq(guard.backend().engine(), &engine)
        };
        if same_engine {
            return self.clone();
        }
        let mut backend = LiveExecBackend::new(Arc::clone(&engine));
        backend.bind_weight_source(Arc::clone(&self.source));
        let budget = hardware_budget_for_engine(&engine, None);
        let spec = RequestSpec::new(1, OperationId::new("face_swap", "arcface"), budget);
        let host = LocalComputeHost::new(spec, backend);
        Self {
            config: self.config.clone(),
            resolver: self.resolver.clone(),
            source: Arc::clone(&self.source),
            host: Arc::new(Mutex::new(host)),
            abs_var: self.abs_var,
        }
    }

    /// Borrow the [`MemoryWeightResolver`] for direct graph recording/fingerprinting.
    #[inline]
    pub fn resolver(&self) -> &MemoryWeightResolver {
        &self.resolver
    }

    /// Snapshot live backend residency / warm-cache telemetry.
    pub fn backend_stats(&self) -> LiveBackendStats {
        let guard = self.host.lock().unwrap_or_else(|e| e.into_inner());
        guard.backend().stats().clone()
    }

    /// Release ephemeral arena/staging buffers via `ExecBackend::drain_and_release_ephemeral`.
    pub fn drain_ephemeral(&self) {
        let mut guard = self.host.lock().unwrap_or_else(|e| e.into_inner());
        guard.backend_mut().drain_and_release_ephemeral();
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
            return Err(FaceSwapError::Geometry(format!(
                "ArcFaceResNet expects [{batch}, 3, {s}, {s}] ({expected} elems), got len {}",
                nchw.len()
            )));
        }
        let in_desc = TensorDesc::new(vec![batch, 3, s, s], DType::F32, Layout::Nchw);
        let in_bytes = encode_f32_slice(nchw, DType::F32).map_err(map_author_err)?;
        let cfg = &self.config;
        let abs_var = self.abs_var;

        let mut guard = self.host.lock().unwrap_or_else(|e| e.into_inner());
        let outcome = if vram_cap.is_none() {
            let mut req = Request::new(&mut *guard);
            req.compute(
                &[("image", in_desc)],
                &[in_bytes],
                &self.resolver,
                |net, ins| arcface_forward(net, ins[0], cfg, abs_var),
            )
            .map_err(map_author_err)?
        } else {
            let graph = Net::record(&[("image", in_desc)], &self.resolver, |net, ins| {
                arcface_forward(net, ins[0], cfg, abs_var)
            })
            .map_err(map_author_err)?;
            let budget = hardware_budget_for_engine(guard.backend().engine(), vram_cap);
            let ladder = compile_plan_for(&graph, guard.backend(), &budget)
                .map_err(|e| FaceSwapError::Backend(e.to_string()))?;
            let mut map = BTreeMap::new();
            map.insert(graph.inputs[0], in_bytes);
            let (exec, step_down) =
                OomStepDownRunner::run(&graph, &ladder, guard.backend_mut(), &map)
                    .map_err(|e| FaceSwapError::Backend(e.to_string()))?;
            ComputeOutcome {
                exec,
                step_down,
                graph_fingerprint: graph.fingerprint,
                cache_hit: false,
            }
        };

        let out_bytes = outcome
            .exec
            .outputs
            .values()
            .next()
            .ok_or_else(|| FaceSwapError::Backend("ArcFaceResNet graph returned no output".into()))?;
        let vals = decode_f32_slice(out_bytes, DType::F32).map_err(map_author_err)?;
        Ok((vals, outcome))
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

/// Ready-to-use [`FaceEmbedder`] wrapping a loaded [`ArcFaceResNet`] model on a Strassen [`Engine`].
///
/// Automatically aligns detected faces onto the canonical `112×112` ArcFace 5-point template
/// before extracting unit-normalized 512-D embeddings — making it directly usable by both
/// `face-detailer` and `face-swap`.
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
    use strassen::SmArch;

    use super::*;

    #[test]
    fn prelu_and_se_block_match_scalar_reference() {
        let engine = Engine::cpu(SmArch::Sm89);
        let (b, c, h, w) = (2usize, 4usize, 3usize, 3usize);
        let hw = h * w;
        let x_vals: Vec<f32> = (0..(b * c * hw))
            .map(|i| ((i as f32) * 0.41).sin() * 2.0)
            .collect();
        let x_bytes = encode_f32_slice(&x_vals, DType::F32).unwrap();
        let in_desc = TensorDesc::new(vec![b, c, h, w], DType::F32, Layout::Nchw);

        // 1. PReLU parity
        let prelu_w = vec![0.15_f32, 0.25, -0.1, 0.4];
        let mut resolver = MemoryWeightResolver::new();
        resolver.insert_f32("model", "prelu_test.weight", vec![c]).unwrap();
        let mut backend = LiveExecBackend::new(Arc::clone(&engine));
        backend.insert_weight_f32("model", "prelu_test.weight", &prelu_w);
        let budget = hardware_budget_for_engine(&engine, None);
        let mut host = LocalComputeHost::new(
            RequestSpec::new(1, OperationId::new("face_swap", "prelu_test"), budget),
            backend,
        );
        let mut req = Request::new(&mut host);
        let res = req
            .compute(
                &[("x", in_desc.clone())],
                &[x_bytes.clone()],
                &resolver,
                |net, ins| prelu_forward(net, "prelu_test", ins[0]),
            )
            .unwrap();
        let out = decode_f32_slice(res.exec.outputs.values().next().unwrap(), DType::F32).unwrap();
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
        let mut se_res = MemoryWeightResolver::new();
        se_res.insert_f32("model", "se_test.fc1.weight", vec![mid, c, 1, 1]).unwrap();
        se_res.insert_f32("model", "se_test.fc1.bias", vec![mid]).unwrap();
        se_res.insert_f32("model", "se_test.fc2.weight", vec![c, mid, 1, 1]).unwrap();
        se_res.insert_f32("model", "se_test.fc2.bias", vec![c]).unwrap();
        let mut se_be = LiveExecBackend::new(engine);
        se_be.insert_weight_f32("model", "se_test.fc1.weight", &fc1_w);
        se_be.insert_weight_f32("model", "se_test.fc1.bias", &fc1_b);
        se_be.insert_weight_f32("model", "se_test.fc2.weight", &fc2_w);
        se_be.insert_weight_f32("model", "se_test.fc2.bias", &fc2_b);
        let mut se_host = LocalComputeHost::new(
            RequestSpec::new(2, OperationId::new("face_swap", "se_test"), budget),
            se_be,
        );
        let mut se_req = Request::new(&mut se_host);
        let se_out_res = se_req
            .compute(&[("x", in_desc)], &[x_bytes], &se_res, |net, ins| {
                se_block_forward(&net.sub("se_test"), ins[0], c, 2)
            })
            .unwrap();
        let se_out =
            decode_f32_slice(se_out_res.exec.outputs.values().next().unwrap(), DType::F32).unwrap();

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
