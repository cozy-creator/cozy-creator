//! Native Strassen face detector: OpenCV Zoo **YuNet** (`face_detection_yunet_2023mar`,
//! MIT license, ~75k params) + pluggable [`FaceDetector`] trait.
//!
//! Exact layer-for-layer port of `ShiqiYu/libfacedetection.train` (`YuNetBackbone` + `TFPN` +
//! `YuNetHead`) and OpenCV `modules/objdetect/src/face_detect.cpp` (`FaceDetectorYNImpl`
//! pad-to-32, BGR `[0, 255]` input convention, anchor-free decoding at strides `8 / 16 / 32`,
//! `sqrt(sigmoid(cls) * sigmoid(obj))` confidence scoring, and greedy IoU NMS) built strictly
//! on `strassen::v1` with `#![forbid(unsafe_code)]` and zero Python/ONNX Runtime dependencies.

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::nn::{self, Conv2dConfig};
use strassen::tensor::{DType, Layout, Tensor};
use strassen::weights::{PinnedModule, WeightLoader, WeightManifest, WeightTensor};
use strassen_media::{RgbImage, RoundingMode, resize_bilinear_rgb8};

use crate::{FaceDetailerError, Result};

/// Canonical model identifier for OpenCV Zoo YuNet (`2023mar`, MIT license).
pub const YUNET_MODEL_ID: &str = "opencv/face_detection_yunet_2023mar";
/// Canonical TensorFS component name for the face detector weights.
pub const YUNET_COMPONENT_NAME: &str = "face_detector";
/// Required spatial divisibility for YuNet inputs (4 × 2× downsamples after stride-2 stem = 32).
pub const YUNET_DIVISOR: usize = 32;
/// Standard 3-scale feature pyramid strides of YuNet.
pub const YUNET_STRIDES: [usize; 3] = [8, 16, 32];

const BATCH_NORM_EPS: f32 = 1e-5;
const DEFAULT_YUNET_SCRATCH_BYTES: usize = 32 * 1024 * 1024;
const EXP_CLAMP_LIMIT: f32 = 20.0;

// ============================================================================
// Public Detection Types & Pluggable `FaceDetector` Trait
// ============================================================================

/// A single detected face in pixel coordinates of the input image.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DetectedFace {
    /// Axis-aligned bounding box `[x1, y1, x2, y2]` in pixel coordinates.
    pub bbox: [f32; 4],
    /// Confidence score in `[0.0, 1.0]`.
    pub score: f32,
    /// Five facial landmarks in OpenCV/YuNet order:
    /// `[right_eye, left_eye, nose, right_mouth, left_mouth]`, each `[x, y]` in pixels.
    pub landmarks: [[f32; 2]; 5],
}

impl DetectedFace {
    /// Bounding box width (`max(0.0, x2 - x1)`).
    #[inline]
    pub fn width(&self) -> f32 {
        (self.bbox[2] - self.bbox[0]).max(0.0)
    }

    /// Bounding box height (`max(0.0, y2 - y1)`).
    #[inline]
    pub fn height(&self) -> f32 {
        (self.bbox[3] - self.bbox[1]).max(0.0)
    }

    /// Bounding box area in square pixels.
    #[inline]
    pub fn area(&self) -> f32 {
        self.width() * self.height()
    }

    /// Bounding box center `[cx, cy]`.
    #[inline]
    pub fn center(&self) -> [f32; 2] {
        [
            0.5 * (self.bbox[0] + self.bbox[2]),
            0.5 * (self.bbox[1] + self.bbox[3]),
        ]
    }

    /// Fraction of the image area covered by this face bounding box (`area / (img_w * img_h)`).
    #[inline]
    pub fn area_fraction(&self, img_w: usize, img_h: usize) -> f32 {
        let total = (img_w as f32) * (img_h as f32);
        if total <= 0.0 {
            0.0
        } else {
            self.area() / total
        }
    }

    /// Intersection-over-Union with another [`DetectedFace`].
    #[inline]
    pub fn iou(&self, other: &Self) -> f32 {
        bbox_iou(self.bbox, other.bbox)
    }
}

/// Intersection-over-Union (IoU) between two `[x1, y1, x2, y2]` bounding boxes.
#[inline]
pub fn bbox_iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let ix1 = a[0].max(b[0]);
    let iy1 = a[1].max(b[1]);
    let ix2 = a[2].min(b[2]);
    let iy2 = a[3].min(b[3]);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let union = area_a + area_b - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

/// Pluggable face detector trait for [`crate::pipeline::FaceDetailerPipeline`].
///
/// Implemented natively by [`YuNetDetector`] and easily implemented for deterministic test
/// fixtures or alternative commercially clean detectors (e.g., MediaPipe BlazeFace / SCRFD).
pub trait FaceDetector {
    /// Detect all faces in an RGB8 image, returning detections sorted by descending confidence.
    fn detect(&self, image: &RgbImage) -> Result<Vec<DetectedFace>>;
}

// ============================================================================
// YuNet Configuration
// ============================================================================

/// Upstream YuNet architecture variant from `ShiqiYu/libfacedetection.train`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum YuNetVariant {
    /// `yunet_n` (~75.9k params, `ShiqiYu/libfacedetection.train` `weights/yunet_n.pth`,
    /// `stage1: 16->64`, `shared_stacked_convs = 1`).
    #[default]
    Nano,
    /// `yunet_s` (~54k params, matches OpenCV Zoo `face_detection_yunet_2023mar.onnx`,
    /// `stage1: 16->32`, `shared_stacked_convs = 0`).
    Small,
}

/// Pixel channel ordering and range expected by the YuNet checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputColorOrder {
    /// BGR channels in `[0.0, 255.0]` (matches OpenCV `dnn::blobFromImage` / `face_detection_yunet_2023mar`).
    #[default]
    Bgr255,
    /// RGB channels in `[0.0, 255.0]`.
    Rgb255,
}

/// Configuration for the native Strassen [`YuNet`] face detector.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct YuNetConfig {
    pub variant: YuNetVariant,
    /// Stem `(in_channels, mid_channels, out_channels)` for `backbone.model0` (`ConvHead`).
    pub stem_channels: (usize, usize, usize),
    /// Subsequent backbone stage `(in_channels, out_channels)` pairs (`backbone.model1..`).
    pub stage_channels: Vec<(usize, usize)>,
    /// Stage indices after which `max_pool2d(kernel=2, stride=2)` is applied.
    pub downsample_idx: Vec<usize>,
    /// Stage indices whose outputs feed `TFPN` (captured BEFORE any downsample at that stage).
    pub out_idx: Vec<usize>,
    /// `TFPN` input channel count at each pyramid level.
    pub neck_in_channels: Vec<usize>,
    /// `TFPN` output level indices forwarded to `YuNetHead`.
    pub neck_out_idx: Vec<usize>,
    pub num_classes: usize,
    pub in_channels: usize,
    pub feat_channels: usize,
    pub shared_stacked_convs: usize,
    pub stacked_convs: usize,
    pub strides: Vec<usize>,
    pub kps_num: usize,
    /// Minimum `sqrt(cls * obj)` confidence score to retain a detection (OpenCV default: `0.6`).
    pub score_threshold: f32,
    /// Greedy IoU NMS suppression threshold (OpenCV default: `0.3`).
    pub nms_threshold: f32,
    /// Maximum detections kept after NMS (OpenCV default: `5000`).
    pub top_k: usize,
    /// Optional longest-edge cap before detection (preserves aspect ratio and rescales boxes back).
    pub max_input_side: Option<usize>,
    /// Channel order and range expected by weights (`Bgr255` for OpenCV Zoo weights).
    pub color_order: InputColorOrder,
}

impl Default for YuNetConfig {
    fn default() -> Self {
        Self::yunet_n()
    }
}

impl YuNetConfig {
    /// Canonical `yunet_n` config matching `ShiqiYu/libfacedetection.train` `weights/yunet_n.pth`
    /// (`stage1: 16->64`, `shared_stacked_convs = 1`, 190 FP32 tensors).
    pub fn yunet_n() -> Self {
        Self {
            variant: YuNetVariant::Nano,
            stem_channels: (3, 16, 16),
            stage_channels: vec![(16, 64), (64, 64), (64, 64), (64, 64), (64, 64)],
            downsample_idx: vec![0, 2, 3, 4],
            out_idx: vec![3, 4, 5],
            neck_in_channels: vec![64, 64, 64],
            neck_out_idx: vec![0, 1, 2],
            num_classes: 1,
            in_channels: 64,
            feat_channels: 64,
            shared_stacked_convs: 1,
            stacked_convs: 0,
            strides: YUNET_STRIDES.to_vec(),
            kps_num: 5,
            score_threshold: 0.6,
            nms_threshold: 0.3,
            top_k: 5000,
            max_input_side: Some(640),
            color_order: InputColorOrder::Bgr255,
        }
    }

    /// Lighter `yunet_s` config matching OpenCV Zoo `face_detection_yunet_2023mar.onnx`
    /// (`stage1: 16->32`, `stage2: 32->64`, `shared_stacked_convs = 0`, 166 FP32 tensors).
    pub fn yunet_s() -> Self {
        Self {
            variant: YuNetVariant::Small,
            stem_channels: (3, 16, 16),
            stage_channels: vec![(16, 32), (32, 64), (64, 64), (64, 64), (64, 64)],
            downsample_idx: vec![0, 2, 3, 4],
            out_idx: vec![3, 4, 5],
            neck_in_channels: vec![64, 64, 64],
            neck_out_idx: vec![0, 1, 2],
            num_classes: 1,
            in_channels: 64,
            feat_channels: 64,
            shared_stacked_convs: 0,
            stacked_convs: 0,
            strides: YUNET_STRIDES.to_vec(),
            kps_num: 5,
            score_threshold: 0.6,
            nms_threshold: 0.3,
            top_k: 5000,
            max_input_side: Some(640),
            color_order: InputColorOrder::Bgr255,
        }
    }

    /// Total backbone stage count (1 stem + `stage_channels.len()`).
    pub fn total_backbone_stages(&self) -> usize {
        1 + self.stage_channels.len()
    }

    /// Required input spatial divisibility (`2 * 2^(downsample_idx.len())`, `32` for standard YuNet).
    pub fn spatial_divisor(&self) -> usize {
        1usize
            .checked_shl(1 + self.downsample_idx.len() as u32)
            .unwrap_or(YUNET_DIVISOR)
    }

    /// Validate structural invariants of this [`YuNetConfig`].
    pub fn validate(&self) -> Result<()> {
        let (c_in, c_mid, c_out) = self.stem_channels;
        if c_in == 0 || c_mid == 0 || c_out == 0 {
            return Err(FaceDetailerError::Config(
                "YuNet stem_channels must all be non-zero".into(),
            ));
        }
        if self.stage_channels.is_empty() {
            return Err(FaceDetailerError::Config(
                "YuNet stage_channels must be non-empty".into(),
            ));
        }
        let mut prev_c = c_out;
        let mut stage_out_channels = vec![c_out];
        for (i, &(in_c, out_c)) in self.stage_channels.iter().enumerate() {
            if in_c == 0 || out_c == 0 {
                return Err(FaceDetailerError::Config(format!(
                    "YuNet stage_channels[{i}] channels must be non-zero"
                )));
            }
            if in_c != prev_c {
                return Err(FaceDetailerError::Config(format!(
                    "YuNet stage {} expects in_channels={prev_c}, got {in_c}",
                    i + 1
                )));
            }
            prev_c = out_c;
            stage_out_channels.push(out_c);
        }

        let total_stages = self.total_backbone_stages();
        for &idx in &self.downsample_idx {
            if idx >= total_stages {
                return Err(FaceDetailerError::Config(format!(
                    "YuNet downsample_idx {idx} out of range (total stages {total_stages})"
                )));
            }
        }
        if self.out_idx.len() != self.neck_in_channels.len() {
            return Err(FaceDetailerError::Config(format!(
                "YuNet out_idx len ({}) != neck_in_channels len ({})",
                self.out_idx.len(),
                self.neck_in_channels.len()
            )));
        }
        for (&idx, &neck_c) in self.out_idx.iter().zip(&self.neck_in_channels) {
            if idx >= total_stages {
                return Err(FaceDetailerError::Config(format!(
                    "YuNet out_idx {idx} out of range (total stages {total_stages})"
                )));
            }
            if stage_out_channels[idx] != neck_c {
                return Err(FaceDetailerError::Config(format!(
                    "YuNet stage {idx} outputs {} channels, but neck_in_channels expects {neck_c}",
                    stage_out_channels[idx]
                )));
            }
        }
        if self.neck_out_idx.len() != self.strides.len() {
            return Err(FaceDetailerError::Config(format!(
                "YuNet neck_out_idx len ({}) != strides len ({})",
                self.neck_out_idx.len(),
                self.strides.len()
            )));
        }
        for &idx in &self.neck_out_idx {
            if idx >= self.neck_in_channels.len() {
                return Err(FaceDetailerError::Config(format!(
                    "YuNet neck_out_idx {idx} out of range ({})",
                    self.neck_in_channels.len()
                )));
            }
            if self.neck_in_channels[idx] != self.in_channels {
                return Err(FaceDetailerError::Config(format!(
                    "YuNet neck output {idx} channels {} != head in_channels {}",
                    self.neck_in_channels[idx], self.in_channels
                )));
            }
        }
        if self.num_classes != 1 || self.kps_num != 5 {
            return Err(FaceDetailerError::Config(format!(
                "YuNet face detection requires num_classes=1 and kps_num=5 (got {}, {})",
                self.num_classes, self.kps_num
            )));
        }
        if self.strides.is_empty() || self.strides.contains(&0) {
            return Err(FaceDetailerError::Config(
                "YuNet strides must be non-empty and positive".into(),
            ));
        }
        if !self.score_threshold.is_finite()
            || !(0.0..=1.0).contains(&self.score_threshold)
            || !self.nms_threshold.is_finite()
            || !(0.0..=1.0).contains(&self.nms_threshold)
        {
            return Err(FaceDetailerError::Config(
                "YuNet score_threshold and nms_threshold must be finite and in [0.0, 1.0]".into(),
            ));
        }
        if let Some(side) = self.max_input_side
            && side < YUNET_DIVISOR
        {
            return Err(FaceDetailerError::Config(format!(
                "YuNet max_input_side ({side}) must be >= {YUNET_DIVISOR}"
            )));
        }
        Ok(())
    }

    /// Build the canonical dry-run [`WeightManifest`] for this configuration.
    pub fn canonical_manifest(&self) -> Result<WeightManifest> {
        self.validate()?;
        let wl = WeightLoader::manifest();
        let _ = YuNet::from_loader(&wl, self.clone())?;
        Ok(wl.finish_manifest())
    }
}

// ============================================================================
// Strict-FP32 Strassen Building Blocks (`BatchNorm2d`, `ConvDPUnit`, `ConvHead`, ...)
// ============================================================================

fn canonical_target(wl: &WeightLoader, name: &str) -> String {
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

fn load_conv2d_f32(wl: &WeightLoader, name: &str, cfg: Conv2dConfig) -> strassen::Result<nn::Conv2d> {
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

/// Eval-mode 2D batch normalization (`[B, C, H, W]`, strict FP32 parameters).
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
    pub fn from_loader(wl: &WeightLoader, name: &str, channels: usize) -> strassen::Result<Self> {
        let sub = wl.pp(name);
        Ok(Self {
            weight: sub.tensor_dtype("weight", [channels], DType::F32)?,
            bias: sub.tensor_dtype("bias", [channels], DType::F32)?,
            running_mean: sub.tensor_dtype("running_mean", [channels], DType::F32)?,
            running_var: sub.tensor_dtype("running_var", [channels], DType::F32)?,
            channels,
            eps: BATCH_NORM_EPS,
            is_synthetic: wl.synthetic_seed().is_some(),
        })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        if ctx.engine().is_dry_run() {
            return Ok(ctx.alloc_like(x)?.with_layout(Layout::Nchw));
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

/// YuNet depthwise-separable unit (`ConvDPUnit`):
/// `conv1(1x1 pointwise, groups=1) -> conv2(3x3 depthwise, pad=1, groups=out_c) -> [bn -> relu]`.
#[derive(Debug, Clone)]
pub struct ConvDPUnit {
    pub conv1: nn::Conv2d,
    pub conv2: nn::Conv2d,
    pub bn: Option<BatchNorm2d>,
}

impl ConvDPUnit {
    pub fn from_loader(
        wl: &WeightLoader,
        in_channels: usize,
        out_channels: usize,
        with_bn_relu: bool,
    ) -> strassen::Result<Self> {
        let conv1 = load_conv2d_f32(
            wl,
            "conv1",
            Conv2dConfig::new(in_channels, out_channels, (1, 1)),
        )?;
        let conv2 = load_conv2d_f32(
            wl,
            "conv2",
            Conv2dConfig::new(out_channels, out_channels, (3, 3))
                .with_padding((1, 1))
                .with_groups(out_channels),
        )?;
        let bn = if with_bn_relu {
            Some(BatchNorm2d::from_loader(wl, "bn", out_channels)?)
        } else {
            None
        };
        Ok(Self { conv1, conv2, bn })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        let x = self.conv1.forward(ctx, x)?;
        let x = self.conv2.forward(ctx, &x)?;
        if let Some(ref bn) = self.bn {
            let x = bn.forward(ctx, &x)?;
            nn::unary(ctx, &x, nn::UnaryOp::Relu)
        } else {
            Ok(x)
        }
    }
}

/// YuNet stem block (`Conv_head`):
/// `conv1(3x3, stride=2, pad=1) -> bn1 -> relu -> conv2(ConvDPUnit(mid, out, true))`.
#[derive(Debug, Clone)]
pub struct ConvHead {
    pub conv1: nn::Conv2d,
    pub bn1: BatchNorm2d,
    pub conv2: ConvDPUnit,
}

impl ConvHead {
    pub fn from_loader(
        wl: &WeightLoader,
        in_channels: usize,
        mid_channels: usize,
        out_channels: usize,
    ) -> strassen::Result<Self> {
        let conv1 = load_conv2d_f32(
            wl,
            "conv1",
            Conv2dConfig::new(in_channels, mid_channels, (3, 3))
                .with_stride((2, 2))
                .with_padding((1, 1)),
        )?;
        let bn1 = BatchNorm2d::from_loader(wl, "bn1", mid_channels)?;
        let conv2 = ConvDPUnit::from_loader(&wl.pp("conv2"), mid_channels, out_channels, true)?;
        Ok(Self { conv1, bn1, conv2 })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        let x = self.conv1.forward(ctx, x)?;
        let x = self.bn1.forward(ctx, &x)?;
        let x = nn::unary(ctx, &x, nn::UnaryOp::Relu)?;
        self.conv2.forward(ctx, &x)
    }
}

/// YuNet 4-layer block (`Conv4layerBlock`):
/// `conv1(ConvDPUnit(in_c, in_c, true)) -> conv2(ConvDPUnit(in_c, out_c, with_bn_relu))`.
#[derive(Debug, Clone)]
pub struct Conv4LayerBlock {
    pub conv1: ConvDPUnit,
    pub conv2: ConvDPUnit,
}

impl Conv4LayerBlock {
    pub fn from_loader(
        wl: &WeightLoader,
        in_channels: usize,
        out_channels: usize,
        with_bn_relu: bool,
    ) -> strassen::Result<Self> {
        let conv1 = ConvDPUnit::from_loader(&wl.pp("conv1"), in_channels, in_channels, true)?;
        let conv2 =
            ConvDPUnit::from_loader(&wl.pp("conv2"), in_channels, out_channels, with_bn_relu)?;
        Ok(Self { conv1, conv2 })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        let x = self.conv1.forward(ctx, x)?;
        self.conv2.forward(ctx, &x)
    }
}

/// Exact 2×2 stride-2 max pooling on NCHW `[B, C, H, W]` (`F.max_pool2d(x, 2)`).
fn max_pool2d_2x2(ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
    if x.ndim() != 4 {
        return Err(strassen::Error::Config(format!(
            "max_pool2d_2x2 expects 4D NCHW tensor, got {:?}",
            x.shape()
        )));
    }
    let [b, c, h, w] = [x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?];
    if h < 2 || w < 2 {
        return Err(strassen::Error::Config(format!(
            "max_pool2d_2x2 requires H, W >= 2, got ({h}, {w})"
        )));
    }
    let h_out = h / 2;
    let w_out = w / 2;
    if ctx.engine().is_dry_run() {
        return Ok(ctx.alloc([b, c, h_out, w_out], x.dtype())?.with_layout(Layout::Nchw));
    }
    let x_c = nn::contiguous(ctx, x)?;
    let vals = ctx.to_host_f32(&x_c)?;
    let mut out = vec![0.0_f32; b * c * h_out * w_out];
    let hw_in = h * w;
    let hw_out = h_out * w_out;

    for bi in 0..b {
        for ci in 0..c {
            let src_base = (bi * c + ci) * hw_in;
            let dst_base = (bi * c + ci) * hw_out;
            for oy in 0..h_out {
                let r0 = src_base + (oy * 2) * w;
                let r1 = r0 + w;
                let dst_row = dst_base + oy * w_out;
                for ox in 0..w_out {
                    let x0 = ox * 2;
                    let a = vals[r0 + x0].max(vals[r0 + x0 + 1]);
                    let b_val = vals[r1 + x0].max(vals[r1 + x0 + 1]);
                    out[dst_row + ox] = a.max(b_val);
                }
            }
        }
    }

    let t = ctx.from_host_f32(&out, [b, c, h_out, w_out])?;
    Ok(t.with_layout(Layout::Nchw))
}

/// YuNet multi-scale backbone (`YuNetBackbone`: `model0` + `model1..model5` + `max_pool2d(2)`).
#[derive(Debug, Clone)]
pub struct YuNetBackbone {
    pub model0: ConvHead,
    pub stages: Vec<Conv4LayerBlock>,
    pub downsample_idx: Vec<usize>,
    pub out_idx: Vec<usize>,
}

impl YuNetBackbone {
    pub fn from_loader(wl: &WeightLoader, cfg: &YuNetConfig) -> strassen::Result<Self> {
        let (c_in, c_mid, c_out) = cfg.stem_channels;
        let model0 = ConvHead::from_loader(&wl.pp("model0"), c_in, c_mid, c_out)?;
        let mut stages = Vec::with_capacity(cfg.stage_channels.len());
        for (i, &(in_c, out_c)) in cfg.stage_channels.iter().enumerate() {
            let stage_name = format!("model{}", i + 1);
            stages.push(Conv4LayerBlock::from_loader(
                &wl.pp(stage_name),
                in_c,
                out_c,
                true,
            )?);
        }
        Ok(Self {
            model0,
            stages,
            downsample_idx: cfg.downsample_idx.clone(),
            out_idx: cfg.out_idx.clone(),
        })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Vec<Tensor>> {
        let mut outputs = Vec::with_capacity(self.out_idx.len());
        let mut h = self.model0.forward(ctx, x)?;
        if self.out_idx.contains(&0) {
            outputs.push(h.clone());
        }
        if self.downsample_idx.contains(&0) {
            h = max_pool2d_2x2(ctx, &h)?;
        }
        for (idx_minus_one, stage) in self.stages.iter().enumerate() {
            let stage_idx = idx_minus_one + 1;
            h = stage.forward(ctx, &h)?;
            if self.out_idx.contains(&stage_idx) {
                outputs.push(h.clone());
            }
            if self.downsample_idx.contains(&stage_idx) {
                h = max_pool2d_2x2(ctx, &h)?;
            }
        }
        Ok(outputs)
    }
}

/// Tiny Feature Pyramid Network (`TFPN`) neck with top-down nearest-neighbor 2× fusion.
#[derive(Debug, Clone)]
pub struct TFPN {
    pub lateral_convs: Vec<ConvDPUnit>,
    pub out_idx: Vec<usize>,
}

impl TFPN {
    pub fn from_loader(wl: &WeightLoader, cfg: &YuNetConfig) -> strassen::Result<Self> {
        let lat_wl = wl.pp("lateral_convs");
        let mut lateral_convs = Vec::with_capacity(cfg.neck_in_channels.len());
        for (i, &c) in cfg.neck_in_channels.iter().enumerate() {
            lateral_convs.push(ConvDPUnit::from_loader(&lat_wl.pp(i.to_string()), c, c, true)?);
        }
        Ok(Self {
            lateral_convs,
            out_idx: cfg.neck_out_idx.clone(),
        })
    }

    pub fn forward(&self, ctx: &StepCtx, mut feats: Vec<Tensor>) -> strassen::Result<Vec<Tensor>> {
        if feats.len() != self.lateral_convs.len() {
            return Err(strassen::Error::Config(format!(
                "TFPN expected {} feature levels, got {}",
                self.lateral_convs.len(),
                feats.len()
            )));
        }
        let n = feats.len();
        for i in (1..n).rev() {
            feats[i] = self.lateral_convs[i].forward(ctx, &feats[i])?;
            let up = nn::upsample_nearest_2d(ctx, &feats[i], 2)?;
            nn::add_in_place(ctx, &mut feats[i - 1], &up)?;
        }
        if n > 0 {
            feats[0] = self.lateral_convs[0].forward(ctx, &feats[0])?;
        }
        Ok(self.out_idx.iter().map(|&i| feats[i].clone()).collect())
    }
}

/// Anchor-free multi-scale detection head (`YuNetHead`: `cls`, `obj`, `bbox`, `kps`).
#[derive(Debug, Clone)]
pub struct YuNetHead {
    pub multi_level_share_convs: Vec<Vec<ConvDPUnit>>,
    pub multi_level_cls_convs: Vec<Vec<ConvDPUnit>>,
    pub multi_level_reg_convs: Vec<Vec<ConvDPUnit>>,
    pub multi_level_cls: Vec<ConvDPUnit>,
    pub multi_level_bbox: Vec<ConvDPUnit>,
    pub multi_level_obj: Vec<ConvDPUnit>,
    pub multi_level_kps: Vec<ConvDPUnit>,
    pub strides: Vec<usize>,
    pub kps_num: usize,
}

impl YuNetHead {
    pub fn from_loader(wl: &WeightLoader, cfg: &YuNetConfig) -> strassen::Result<Self> {
        let levels = cfg.strides.len();
        let mut multi_level_share_convs = Vec::new();
        let mut multi_level_cls_convs = Vec::new();
        let mut multi_level_reg_convs = Vec::new();
        let mut multi_level_cls = Vec::with_capacity(levels);
        let mut multi_level_bbox = Vec::with_capacity(levels);
        let mut multi_level_obj = Vec::with_capacity(levels);
        let mut multi_level_kps = Vec::with_capacity(levels);

        for lvl in 0..levels {
            let lvl_s = lvl.to_string();
            if cfg.shared_stacked_convs > 0 {
                let share_wl = wl.pp("multi_level_share_convs").pp(&lvl_s);
                let mut stack = Vec::with_capacity(cfg.shared_stacked_convs);
                for j in 0..cfg.shared_stacked_convs {
                    let chn = if j == 0 {
                        cfg.in_channels
                    } else {
                        cfg.feat_channels
                    };
                    stack.push(ConvDPUnit::from_loader(
                        &share_wl.pp(j.to_string()),
                        chn,
                        cfg.feat_channels,
                        true,
                    )?);
                }
                multi_level_share_convs.push(stack);
            }
            if cfg.stacked_convs > 0 {
                let cls_wl = wl.pp("multi_level_cls_convs").pp(&lvl_s);
                let reg_wl = wl.pp("multi_level_reg_convs").pp(&lvl_s);
                let mut cls_stack = Vec::with_capacity(cfg.stacked_convs);
                let mut reg_stack = Vec::with_capacity(cfg.stacked_convs);
                for j in 0..cfg.stacked_convs {
                    let chn = if j == 0 && cfg.shared_stacked_convs == 0 {
                        cfg.in_channels
                    } else {
                        cfg.feat_channels
                    };
                    cls_stack.push(ConvDPUnit::from_loader(
                        &cls_wl.pp(j.to_string()),
                        chn,
                        cfg.feat_channels,
                        true,
                    )?);
                    reg_stack.push(ConvDPUnit::from_loader(
                        &reg_wl.pp(j.to_string()),
                        chn,
                        cfg.feat_channels,
                        true,
                    )?);
                }
                multi_level_cls_convs.push(cls_stack);
                multi_level_reg_convs.push(reg_stack);
            }
            let head_in = if cfg.stacked_convs == 0 && cfg.shared_stacked_convs == 0 {
                cfg.in_channels
            } else {
                cfg.feat_channels
            };
            multi_level_cls.push(ConvDPUnit::from_loader(
                &wl.pp("multi_level_cls").pp(&lvl_s),
                head_in,
                cfg.num_classes,
                false,
            )?);
            multi_level_bbox.push(ConvDPUnit::from_loader(
                &wl.pp("multi_level_bbox").pp(&lvl_s),
                head_in,
                4,
                false,
            )?);
            multi_level_obj.push(ConvDPUnit::from_loader(
                &wl.pp("multi_level_obj").pp(&lvl_s),
                head_in,
                1,
                false,
            )?);
            multi_level_kps.push(ConvDPUnit::from_loader(
                &wl.pp("multi_level_kps").pp(&lvl_s),
                head_in,
                cfg.kps_num * 2,
                false,
            )?);
        }

        Ok(Self {
            multi_level_share_convs,
            multi_level_cls_convs,
            multi_level_reg_convs,
            multi_level_cls,
            multi_level_bbox,
            multi_level_obj,
            multi_level_kps,
            strides: cfg.strides.clone(),
            kps_num: cfg.kps_num,
        })
    }

    pub fn forward(&self, ctx: &StepCtx, mut feats: Vec<Tensor>) -> strassen::Result<YuNetRawOutputs> {
        if feats.len() != self.strides.len() {
            return Err(strassen::Error::Config(format!(
                "YuNetHead expected {} pyramid levels, got {}",
                self.strides.len(),
                feats.len()
            )));
        }
        if !self.multi_level_share_convs.is_empty() {
            for (feat, stack) in feats.iter_mut().zip(&self.multi_level_share_convs) {
                let mut cur = feat.clone();
                for unit in stack {
                    cur = unit.forward(ctx, &cur)?;
                }
                *feat = cur;
            }
        }
        let mut cls = Vec::with_capacity(self.strides.len());
        let mut obj = Vec::with_capacity(self.strides.len());
        let mut bbox = Vec::with_capacity(self.strides.len());
        let mut kps = Vec::with_capacity(self.strides.len());

        for (lvl, feat) in feats.iter().enumerate() {
            let (feat_cls, feat_reg) = if !self.multi_level_cls_convs.is_empty() {
                let mut fc = feat.clone();
                for unit in &self.multi_level_cls_convs[lvl] {
                    fc = unit.forward(ctx, &fc)?;
                }
                let mut fr = feat.clone();
                for unit in &self.multi_level_reg_convs[lvl] {
                    fr = unit.forward(ctx, &fr)?;
                }
                (fc, fr)
            } else {
                (feat.clone(), feat.clone())
            };

            cls.push(self.multi_level_cls[lvl].forward(ctx, &feat_cls)?);
            obj.push(self.multi_level_obj[lvl].forward(ctx, &feat_reg)?);
            bbox.push(self.multi_level_bbox[lvl].forward(ctx, &feat_reg)?);
            kps.push(self.multi_level_kps[lvl].forward(ctx, &feat_reg)?);
        }

        Ok(YuNetRawOutputs {
            cls,
            obj,
            bbox,
            kps,
            strides: self.strides.clone(),
        })
    }
}

/// Raw multi-scale NCHW prediction tensors from [`YuNet::forward_raw`].
#[derive(Debug, Clone)]
pub struct YuNetRawOutputs {
    /// Classification logits per stride: `[B, 1, H_l, W_l]`.
    pub cls: Vec<Tensor>,
    /// Objectness logits per stride: `[B, 1, H_l, W_l]`.
    pub obj: Vec<Tensor>,
    /// Bounding-box regressions per stride: `[B, 4, H_l, W_l]`.
    pub bbox: Vec<Tensor>,
    /// 5-landmark regressions per stride: `[B, 10, H_l, W_l]`.
    pub kps: Vec<Tensor>,
    /// Stride values (`[8, 16, 32]`).
    pub strides: Vec<usize>,
}

/// Host-side flat NCHW prediction buffers for one pyramid stride (for decoding and unit testing).
#[derive(Debug, Clone)]
pub struct YuNetLevelOutput {
    pub stride: usize,
    pub rows: usize,
    pub cols: usize,
    /// `[1, rows, cols]` raw classification logits (pre-sigmoid).
    pub cls_logits: Vec<f32>,
    /// `[1, rows, cols]` raw objectness logits (pre-sigmoid).
    pub obj_logits: Vec<f32>,
    /// `[4, rows, cols]` NCHW bbox offsets `[dx, dy, dw, dh]`.
    pub bbox: Vec<f32>,
    /// `[10, rows, cols]` NCHW landmark offsets `[rx, ry, lx, ly, nx, ny, rmx, rmy, lmx, lmy]`.
    pub kps: Vec<f32>,
}

/// Preprocessed YuNet input buffer and coordinate back-mapping factors.
#[derive(Debug, Clone)]
pub struct YuNetPreprocess {
    /// NCHW `[1, 3, pad_h, pad_w]` float32 tensor in `[0.0, 255.0]`.
    pub nchw: Vec<f32>,
    /// Original image width before any downscale or padding.
    pub orig_w: usize,
    /// Original image height before any downscale or padding.
    pub orig_h: usize,
    /// Resized image width before pad-to-32.
    pub resized_w: usize,
    /// Resized image height before pad-to-32.
    pub resized_h: usize,
    /// Zero-padded width (multiple of `divisor`).
    pub pad_w: usize,
    /// Zero-padded height (multiple of `divisor`).
    pub pad_h: usize,
    /// Scale factor mapping detector X coordinates back to `orig_w` (`orig_w / resized_w`).
    pub inv_scale_x: f32,
    /// Scale factor mapping detector Y coordinates back to `orig_h` (`orig_h / resized_h`).
    pub inv_scale_y: f32,
}

/// Preprocess an [`RgbImage`] for YuNet inference (optional longest-edge cap + pad-to-divisor
/// with zero border + BGR/RGB `[0, 255]` NCHW layout, matching OpenCV `FaceDetectorYNImpl`).
pub fn preprocess_yunet_input(
    image: &RgbImage,
    max_input_side: Option<usize>,
    divisor: usize,
    color_order: InputColorOrder,
) -> Result<YuNetPreprocess> {
    if image.width == 0 || image.height == 0 {
        return Err(FaceDetailerError::Geometry(format!(
            "YuNet input image must be non-empty, got {}x{}",
            image.width, image.height
        )));
    }
    if divisor == 0 {
        return Err(FaceDetailerError::Config(
            "YuNet divisor must be >= 1".into(),
        ));
    }

    let orig_w = image.width;
    let orig_h = image.height;
    let working = if let Some(max_side) = max_input_side
        && orig_w.max(orig_h) > max_side
    {
        let scale = (max_side as f64) / (orig_w.max(orig_h) as f64);
        let new_w = ((orig_w as f64) * scale).round().max(1.0) as usize;
        let new_h = ((orig_h as f64) * scale).round().max(1.0) as usize;
        let data = resize_bilinear_rgb8(
            &image.data,
            orig_w,
            orig_h,
            new_w,
            new_h,
            RoundingMode::HalfAwayFromZero,
        )?;
        RgbImage::new(new_w, new_h, data)?
    } else {
        image.clone()
    };

    let resized_w = working.width;
    let resized_h = working.height;
    let pad_w = resized_w.div_ceil(divisor) * divisor;
    let pad_h = resized_h.div_ceil(divisor) * divisor;
    let plane = pad_h * pad_w;
    let mut nchw = vec![0.0_f32; 3 * plane];

    let [c0_idx, c1_idx, c2_idx] = match color_order {
        InputColorOrder::Bgr255 => [2usize, 1, 0],
        InputColorOrder::Rgb255 => [0usize, 1, 2],
    };

    for y in 0..resized_h {
        let src_row = y * resized_w * 3;
        let dst_row = y * pad_w;
        for x in 0..resized_w {
            let p = src_row + x * 3;
            let dst = dst_row + x;
            nchw[dst] = working.data[p + c0_idx] as f32;
            nchw[plane + dst] = working.data[p + c1_idx] as f32;
            nchw[2 * plane + dst] = working.data[p + c2_idx] as f32;
        }
    }

    Ok(YuNetPreprocess {
        nchw,
        orig_w,
        orig_h,
        resized_w,
        resized_h,
        pad_w,
        pad_h,
        inv_scale_x: (orig_w as f32) / (resized_w as f32),
        inv_scale_y: (orig_h as f32) / (resized_h as f32),
    })
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Decode raw multi-scale NCHW YuNet head outputs into [`DetectedFace`] candidates (exact
/// OpenCV `face_detect.cpp` equations) and apply NMS.
#[allow(clippy::too_many_arguments)]
pub fn decode_yunet_outputs(
    levels: &[YuNetLevelOutput],
    score_threshold: f32,
    nms_threshold: f32,
    top_k: usize,
    inv_scale_x: f32,
    inv_scale_y: f32,
    orig_w: usize,
    orig_h: usize,
) -> Result<Vec<DetectedFace>> {
    if !inv_scale_x.is_finite() || inv_scale_x <= 0.0 || !inv_scale_y.is_finite() || inv_scale_y <= 0.0
    {
        return Err(FaceDetailerError::Geometry(format!(
            "YuNet decode inv_scale must be finite and > 0, got ({inv_scale_x}, {inv_scale_y})"
        )));
    }
    let mut candidates = Vec::new();
    let max_x = orig_w as f32;
    let max_y = orig_h as f32;

    for lvl in levels {
        let hw = lvl.rows * lvl.cols;
        if lvl.cls_logits.len() != hw
            || lvl.obj_logits.len() != hw
            || lvl.bbox.len() != 4 * hw
            || lvl.kps.len() != 10 * hw
        {
            return Err(FaceDetailerError::Geometry(format!(
                "YuNet stride {} buffer size mismatch for {}x{} grid",
                lvl.stride, lvl.rows, lvl.cols
            )));
        }
        let s = lvl.stride as f32;

        for r in 0..lvl.rows {
            let rf = r as f32;
            for c in 0..lvl.cols {
                let idx = r * lvl.cols + c;
                let cls_logit = lvl.cls_logits[idx];
                let obj_logit = lvl.obj_logits[idx];
                if !cls_logit.is_finite() || !obj_logit.is_finite() {
                    continue;
                }
                let cls_score = sigmoid_f32(cls_logit).clamp(0.0, 1.0);
                let obj_score = sigmoid_f32(obj_logit).clamp(0.0, 1.0);
                let score = (cls_score * obj_score).sqrt();
                if !score.is_finite() || score < score_threshold {
                    continue;
                }

                let cf = c as f32;
                let dx = lvl.bbox[idx];
                let dy = lvl.bbox[hw + idx];
                let dw_raw = lvl.bbox[2 * hw + idx];
                let dh_raw = lvl.bbox[3 * hw + idx];
                if !dx.is_finite() || !dy.is_finite() || !dw_raw.is_finite() || !dh_raw.is_finite() {
                    continue;
                }
                let dw = dw_raw.clamp(-EXP_CLAMP_LIMIT, EXP_CLAMP_LIMIT);
                let dh = dh_raw.clamp(-EXP_CLAMP_LIMIT, EXP_CLAMP_LIMIT);

                let cx = (cf + dx) * s;
                let cy = (rf + dy) * s;
                let bw = dw.exp() * s;
                let bh = dh.exp() * s;

                let x1 = ((cx - 0.5 * bw) * inv_scale_x).clamp(0.0, max_x);
                let y1 = ((cy - 0.5 * bh) * inv_scale_y).clamp(0.0, max_y);
                let x2 = ((cx + 0.5 * bw) * inv_scale_x).clamp(0.0, max_x);
                let y2 = ((cy + 0.5 * bh) * inv_scale_y).clamp(0.0, max_y);
                if !x1.is_finite()
                    || !y1.is_finite()
                    || !x2.is_finite()
                    || !y2.is_finite()
                    || x2 <= x1
                    || y2 <= y1
                {
                    continue;
                }

                let mut landmarks = [[0.0_f32; 2]; 5];
                let mut landmarks_valid = true;
                for (k, lm) in landmarks.iter_mut().enumerate() {
                    let kx = lvl.kps[(2 * k) * hw + idx];
                    let ky = lvl.kps[(2 * k + 1) * hw + idx];
                    if !kx.is_finite() || !ky.is_finite() {
                        landmarks_valid = false;
                        break;
                    }
                    let lx = ((cf + kx) * s * inv_scale_x).clamp(0.0, max_x);
                    let ly = ((rf + ky) * s * inv_scale_y).clamp(0.0, max_y);
                    if !lx.is_finite() || !ly.is_finite() {
                        landmarks_valid = false;
                        break;
                    }
                    lm[0] = lx;
                    lm[1] = ly;
                }
                if !landmarks_valid {
                    continue;
                }

                candidates.push(DetectedFace {
                    bbox: [x1, y1, x2, y2],
                    score,
                    landmarks,
                });
            }
        }
    }

    Ok(nms_faces(candidates, nms_threshold, top_k))
}

/// Greedy IoU Non-Maximum Suppression sorted by descending confidence score.
pub fn nms_faces(
    mut faces: Vec<DetectedFace>,
    nms_threshold: f32,
    top_k: usize,
) -> Vec<DetectedFace> {
    if faces.is_empty() || top_k == 0 {
        return Vec::new();
    }
    faces.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.bbox[0].total_cmp(&b.bbox[0]))
            .then_with(|| a.bbox[1].total_cmp(&b.bbox[1]))
    });
    let mut kept: Vec<DetectedFace> = Vec::with_capacity(faces.len().min(top_k));
    for cand in faces {
        if kept.len() >= top_k {
            break;
        }
        let suppressed = kept.iter().any(|k| k.iou(&cand) > nms_threshold);
        if !suppressed {
            kept.push(cand);
        }
    }
    kept
}

// ============================================================================
// Complete `YuNet` Model & `YuNetDetector`
// ============================================================================

#[derive(Debug, Clone)]
struct YuNetInner {
    backbone: YuNetBackbone,
    neck: TFPN,
    bbox_head: YuNetHead,
}

/// Complete native Strassen eval-mode **YuNet** face detector (`backbone` + `neck` + `bbox_head`).
#[derive(Debug, Clone)]
pub struct YuNet {
    pub config: YuNetConfig,
    inner: PinnedModule<Box<YuNetInner>>,
}

impl YuNet {
    /// Load all YuNet eval-mode weights from a `strassen::v1::weights::WeightLoader`.
    pub fn from_loader(wl: &WeightLoader, config: YuNetConfig) -> Result<Self> {
        config.validate()?;
        let inner = wl.pinned_group("yunet", |g| {
            let backbone = YuNetBackbone::from_loader(&g.pp("backbone"), &config)?;
            let neck = TFPN::from_loader(&g.pp("neck"), &config)?;
            let bbox_head = YuNetHead::from_loader(&g.pp("bbox_head"), &config)?;
            Ok(Box::new(YuNetInner {
                backbone,
                neck,
                bbox_head,
            }))
        })?;
        Ok(Self { config, inner })
    }

    /// Execute the raw YuNet forward pass on an NCHW `[B, 3, H, W]` FP32 tensor where `H` and `W`
    /// are positive multiples of [`YuNetConfig::spatial_divisor`] (`32`).
    pub fn forward_raw(&self, ctx: &StepCtx, x: &Tensor) -> Result<YuNetRawOutputs> {
        if x.ndim() != 4 {
            return Err(FaceDetailerError::Geometry(format!(
                "YuNet expects 4D NCHW input, got {:?}",
                x.shape()
            )));
        }
        let [_, c, h, w] = [x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?];
        if c != self.config.stem_channels.0 {
            return Err(FaceDetailerError::Geometry(format!(
                "YuNet input channels {c} != expected {}",
                self.config.stem_channels.0
            )));
        }
        let div = self.config.spatial_divisor();
        if h == 0 || w == 0 || !h.is_multiple_of(div) || !w.is_multiple_of(div) {
            return Err(FaceDetailerError::Geometry(format!(
                "YuNet spatial size ({h}, {w}) must be positive multiples of {div}"
            )));
        }

        let x_f32 = if x.dtype() == DType::F32 {
            x.clone()
        } else {
            nn::to_dtype(ctx, x, DType::F32)?
        };
        let raw = self.inner.with_pinned(ctx, |m| {
            let feats = m.backbone.forward(ctx, &x_f32)?;
            let fpn = m.neck.forward(ctx, feats)?;
            m.bbox_head.forward(ctx, fpn)
        })?;
        Ok(raw)
    }

    /// Run full YuNet preprocessing, forward inference, anchor-free decoding, and NMS using a
    /// caller-supplied [`StepCtx`].
    pub fn detect_with_ctx(&self, ctx: &StepCtx, image: &RgbImage) -> Result<Vec<DetectedFace>> {
        let prep = preprocess_yunet_input(
            image,
            self.config.max_input_side,
            self.config.spatial_divisor(),
            self.config.color_order,
        )?;
        let levels = ctx.scope(|s| {
            let input = s
                .from_host_f32(&prep.nchw, [1, 3, prep.pad_h, prep.pad_w])?
                .with_layout(Layout::Nchw);
            let raw = self.forward_raw(s, &input).map_err(|e| match e {
                FaceDetailerError::Strassen(se) => se,
                other => strassen::Error::Config(other.to_string()),
            })?;
            let mut host_levels = Vec::with_capacity(raw.strides.len());
            for (i, &stride) in raw.strides.iter().enumerate() {
                let rows = raw.cls[i].dim(2)?;
                let cols = raw.cls[i].dim(3)?;
                let cls_logits = s.to_host_f32(&nn::contiguous(s, &raw.cls[i])?)?;
                let obj_logits = s.to_host_f32(&nn::contiguous(s, &raw.obj[i])?)?;
                let bbox = s.to_host_f32(&nn::contiguous(s, &raw.bbox[i])?)?;
                let kps = s.to_host_f32(&nn::contiguous(s, &raw.kps[i])?)?;
                host_levels.push(YuNetLevelOutput {
                    stride,
                    rows,
                    cols,
                    cls_logits,
                    obj_logits,
                    bbox,
                    kps,
                });
            }
            Ok(host_levels)
        })?;

        decode_yunet_outputs(
            &levels,
            self.config.score_threshold,
            self.config.nms_threshold,
            self.config.top_k,
            prep.inv_scale_x,
            prep.inv_scale_y,
            prep.orig_w,
            prep.orig_h,
        )
    }
}

/// Ready-to-use [`FaceDetector`] wrapping a loaded [`YuNet`] model and a Strassen [`Engine`].
#[derive(Debug, Clone)]
pub struct YuNetDetector {
    model: YuNet,
    engine: Arc<Engine>,
    scratch_bytes: usize,
}

impl YuNetDetector {
    /// Wrap a [`YuNet`] model and [`Engine`] with default scratch budget (`32 MiB`).
    pub fn new(model: YuNet, engine: Arc<Engine>) -> Self {
        Self {
            model,
            engine,
            scratch_bytes: DEFAULT_YUNET_SCRATCH_BYTES,
        }
    }

    /// Override the scratch arena size used per [`FaceDetector::detect`] call.
    pub fn with_scratch_bytes(mut self, scratch_bytes: usize) -> Self {
        self.scratch_bytes = scratch_bytes;
        self
    }

    /// Borrow the underlying [`YuNet`] model.
    pub fn model(&self) -> &YuNet {
        &self.model
    }

    /// Run detection using a caller-owned [`StepCtx`] (avoids allocating a temporary arena).
    pub fn detect_with_ctx(&self, ctx: &StepCtx, image: &RgbImage) -> Result<Vec<DetectedFace>> {
        self.model.detect_with_ctx(ctx, image)
    }
}

impl FaceDetector for YuNetDetector {
    fn detect(&self, image: &RgbImage) -> Result<Vec<DetectedFace>> {
        let ctx = StepCtx::with_engine(self.engine.clone(), self.scratch_bytes)?;
        self.model.detect_with_ctx(&ctx, image)
    }
}

/// Structural heuristic identifying a native Strassen **YuNet** (`face-detailer`) component.
pub fn looks_like_yunet_component(component: &tensorfs::format::Component) -> bool {
    let has = |bare: &str| {
        let det_prefixed = format!("{YUNET_COMPONENT_NAME}.{bare}");
        let model_prefixed = format!("model.{bare}");
        component
            .tensors
            .iter()
            .any(|t| t.key == bare || t.key == det_prefixed || t.key == model_prefixed)
    };
    has("backbone.model0.conv1.weight")
        && has("neck.lateral_convs.0.conv1.weight")
        && has("bbox_head.multi_level_kps.0.conv1.weight")
}

/// Infer [`YuNetConfig`] and tensor key prefix (`""`, `"face_detector."`, or `"model."`) from a
/// `cozytensors/1` component.
pub fn infer_yunet_config_from_component(
    component: &tensorfs::format::Component,
) -> strassen::Result<(YuNetConfig, String)> {
    let mut shapes = std::collections::BTreeMap::new();
    for t in &component.tensors {
        shapes.insert(
            t.key.clone(),
            t.shape.iter().map(|&d| d as usize).collect::<Vec<_>>(),
        );
    }
    let det_key = format!("{YUNET_COMPONENT_NAME}.backbone.model0.conv1.weight");
    let key_prefix = if shapes.contains_key("backbone.model0.conv1.weight") {
        String::new()
    } else if shapes.contains_key(&det_key) {
        format!("{YUNET_COMPONENT_NAME}.")
    } else if shapes.contains_key("model.backbone.model0.conv1.weight") {
        "model.".to_owned()
    } else {
        return Err(strassen::Error::Config(
            "face_detector component is missing backbone.model0.conv1.weight".into(),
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

    let mut cfg = if get("backbone.model1.conv2.conv1.weight")
        .and_then(|s| s.first().copied())
        == Some(32)
    {
        YuNetConfig::yunet_s()
    } else {
        YuNetConfig::yunet_n()
    };
    let mut shared = 0usize;
    while get(&format!(
        "bbox_head.multi_level_share_convs.0.{shared}.conv1.weight"
    ))
    .is_some()
    {
        shared += 1;
    }
    cfg.shared_stacked_convs = shared;
    cfg.validate()
        .map_err(|e| strassen::Error::Config(e.to_string()))?;
    Ok((cfg, key_prefix))
}
