//! Native Strassen face detector: OpenCV Zoo **YuNet** (`face_detection_yunet_2023mar`,
//! MIT license, ~75k params) + pluggable [`FaceDetector`] trait.
//!
//! Exact layer-for-layer port of `ShiqiYu/libfacedetection.train` (`YuNetBackbone` + `TFPN` +
//! `YuNetHead`) and OpenCV `modules/objdetect/src/face_detect.cpp` (`FaceDetectorYNImpl`
//! pad-to-32, BGR `[0, 255]` input convention, anchor-free decoding at strides `8 / 16 / 32`,
//! `sqrt(sigmoid(cls) * sigmoid(obj))` confidence scoring, and greedy IoU NMS), recorded with
//! [`strassen::author::Net`].

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use strassen::author::{
    AuthorError, AuthorResult, BiasMode, CheckpointWeightStore, HostNet, HostTensor, Net,
    OperationId, Value, WeightMeta, WeightResolver, WeightSlot, derive_manifest_from_graph,
};
use strassen::exec::{TensorDesc, WeightEncoding};
use strassen::{DType, Engine, Layout, WeightManifest};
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
/// Implemented natively by [`YuNet`] and easily implemented for deterministic test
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

    /// The weights this configuration reads, all FP32.
    pub fn canonical_manifest(&self) -> Result<WeightManifest> {
        self.validate()?;
        let side = self.spatial_divisor();
        let graph = Net::record_multi(&[("image", self.input_desc(side, side))], &Fp32Probe, |net, x| {
            yunet_forward(net, x[0], self)
        })
        .map_err(author_err)?;
        derive_manifest_from_graph(&graph, |_| false).map_err(author_err)
    }

    fn input_desc(&self, height: usize, width: usize) -> TensorDesc {
        TensorDesc::new(vec![1, self.stem_channels.0, height, width], DType::F32, Layout::Nchw)
    }
}

// ============================================================================
// Weights Without A Checkpoint
// ============================================================================

/// Answers every weight lookup as FP32, for recording a network without its checkpoint.
#[derive(Debug, Clone, Copy)]
pub struct Fp32Probe;

impl WeightResolver for Fp32Probe {
    fn resolve(&self, _slot: &str, _key: &str) -> AuthorResult<WeightMeta> {
        Ok(WeightMeta::new(4, WeightEncoding::F32))
    }
}

/// Deterministic made-up FP32 weight values: unit normalisation layers, `0.25` PReLU slopes and
/// fan-in scaled noise elsewhere.
pub fn synthetic_weight(key: &str, shape: &[usize], seed: u64) -> Vec<f32> {
    let numel: usize = shape.iter().copied().product();
    if key.ends_with(".running_mean") {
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
    }
}

/// A store of [`synthetic_weight`]s for every weight in `manifest`.
pub fn synthetic_store(manifest: &WeightManifest, seed: u64) -> AuthorResult<Arc<CheckpointWeightStore>> {
    let store = CheckpointWeightStore::new();
    for w in &manifest.weights {
        let shape = w.shape.to_vec();
        let values = synthetic_weight(&w.key, &shape, seed);
        store.insert_f32(WeightSlot::DEFAULT, w.key.clone(), shape, &values)?;
    }
    Ok(Arc::new(store))
}

// ============================================================================
// Network
// ============================================================================

/// `ConvDPUnit`: `conv1(1x1 pointwise) -> conv2(3x3 depthwise) -> [bn -> relu]`.
fn conv_dp_unit<'p>(net: &Net<'p>, x: Value<'p>, channels: usize, bn_relu: bool) -> AuthorResult<Value<'p>> {
    let x = net.conv2d_grouped("conv1", x, channels, [1, 1], [1, 1], [0, 0], 1, BiasMode::Required)?;
    let x = net.conv2d_grouped("conv2", x, channels, [3, 3], [1, 1], [1, 1], channels, BiasMode::Required)?;
    if bn_relu { net.relu(net.batch_norm_2d("bn", x, BATCH_NORM_EPS, false)?) } else { Ok(x) }
}

/// `max(a, b)`, exact to one rounding of the non-negative feature maps it is used on.
fn max<'p>(net: &Net<'p>, a: Value<'p>, b: Value<'p>) -> AuthorResult<Value<'p>> {
    net.add(a, net.relu(net.subtract(b, a)?)?)
}

/// 2x2 stride-2 max pooling on NCHW, dropping a trailing odd row or column.
fn max_pool_2x2<'p>(net: &Net<'p>, x: Value<'p>) -> AuthorResult<Value<'p>> {
    let shape = net.shape(x)?;
    let (b, c, h, w) = (shape[0], shape[1], shape[2] / 2, shape[3] / 2);
    let pairs = net.reshape(net.slice(x, 3, 0, 2 * w)?, [b, c, shape[2], w, 2])?;
    let x = max(net, net.slice(pairs, 4, 0, 1)?, net.slice(pairs, 4, 1, 1)?)?;
    let pairs = net.reshape(net.slice(x, 2, 0, 2 * h)?, [b, c, h, 2, w])?;
    let x = max(net, net.slice(pairs, 3, 0, 1)?, net.slice(pairs, 3, 1, 1)?)?;
    net.reshape(x, [b, c, h, w])
}

/// Record backbone, neck and head over an NCHW FP32 image. Outputs `cls, obj, bbox, kps` for each
/// stride in turn.
fn yunet_forward<'p>(net: &Net<'p>, image: Value<'p>, cfg: &YuNetConfig) -> AuthorResult<Vec<Value<'p>>> {
    let backbone = net.sub("backbone");
    let stem = backbone.sub("model0");
    let (_, mid, out) = cfg.stem_channels;
    let x = stem.conv2d_grouped("conv1", image, mid, [3, 3], [2, 2], [1, 1], 1, BiasMode::Required)?;
    let x = stem.relu(stem.batch_norm_2d("bn1", x, BATCH_NORM_EPS, false)?)?;
    let mut x = conv_dp_unit(&stem.sub("conv2"), x, out, true)?;

    let mut levels = Vec::with_capacity(cfg.out_idx.len());
    for idx in 0..cfg.total_backbone_stages() {
        if idx > 0 {
            let stage = backbone.sub(format!("model{idx}"));
            let (in_channels, out_channels) = cfg.stage_channels[idx - 1];
            x = conv_dp_unit(&stage.sub("conv1"), x, in_channels, true)?;
            x = conv_dp_unit(&stage.sub("conv2"), x, out_channels, true)?;
        }
        if cfg.out_idx.contains(&idx) {
            levels.push(x);
        }
        if cfg.downsample_idx.contains(&idx) {
            x = max_pool_2x2(&backbone, x)?;
        }
    }

    // TFPN: each level after its lateral unit is added, upsampled, to the level above.
    let laterals = net.sub("neck").sub("lateral_convs");
    for i in (0..levels.len()).rev() {
        levels[i] = conv_dp_unit(&laterals.sub(i.to_string()), levels[i], cfg.neck_in_channels[i], true)?;
        if i > 0 {
            let up = laterals.upsample_nearest_2x(levels[i])?;
            levels[i - 1] = laterals.add(levels[i - 1], up)?;
        }
    }

    let head = net.sub("bbox_head");
    let unit = |name: &str, level: usize| head.sub(name).sub(level.to_string());
    let stack = |name: &str, level: usize, depth: usize, mut x: Value<'p>| -> AuthorResult<Value<'p>> {
        for j in 0..depth {
            x = conv_dp_unit(&unit(name, level).sub(j.to_string()), x, cfg.feat_channels, true)?;
        }
        Ok(x)
    };
    let mut outputs = Vec::with_capacity(4 * cfg.strides.len());
    for (level, &from) in cfg.neck_out_idx.iter().enumerate() {
        let shared = stack("multi_level_share_convs", level, cfg.shared_stacked_convs, levels[from])?;
        let cls = stack("multi_level_cls_convs", level, cfg.stacked_convs, shared)?;
        let reg = stack("multi_level_reg_convs", level, cfg.stacked_convs, shared)?;
        for (name, x, channels) in [
            ("multi_level_cls", cls, cfg.num_classes),
            ("multi_level_obj", reg, 1),
            ("multi_level_bbox", reg, 4),
            ("multi_level_kps", reg, cfg.kps_num * 2),
        ] {
            outputs.push(conv_dp_unit(&unit(name, level), x, channels, false)?);
        }
    }
    Ok(outputs)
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
// `YuNet` Detector
// ============================================================================

/// Eval-mode **YuNet** face detector (`backbone` + `neck` + `bbox_head`) bound to one engine.
#[derive(Debug, Clone)]
pub struct YuNet {
    pub config: YuNetConfig,
    net: HostNet,
}

impl YuNet {
    /// Bind FP32 weights in `store` to `engine`, checking every weight the network reads.
    pub fn from_store(engine: Arc<Engine>, store: Arc<CheckpointWeightStore>, config: YuNetConfig) -> Result<Self> {
        config.validate()?;
        let net = HostNet::new(engine, store, OperationId::new("face_detailer", "yunet"));
        let side = config.spatial_divisor();
        net.check(&[("image", config.input_desc(side, side))], |net, x| yunet_forward(net, x[0], &config))
            .map_err(author_err)?;
        Ok(Self { config, net })
    }

    /// Deterministic made-up weights, for tests that need a runnable detector.
    pub fn synthetic(engine: Arc<Engine>, config: YuNetConfig, seed: u64) -> Result<Self> {
        let store = synthetic_store(&config.canonical_manifest()?, seed).map_err(author_err)?;
        Self::from_store(engine, store, config)
    }

    /// The same weights on `engine`.
    pub fn on_engine(&self, engine: Arc<Engine>) -> Self {
        Self { config: self.config.clone(), net: self.net.on_engine(engine) }
    }

    /// Run the network on one NCHW `[3, height, width]` FP32 image whose sides are positive
    /// multiples of [`YuNetConfig::spatial_divisor`].
    pub fn forward_raw(&self, nchw: &[f32], height: usize, width: usize) -> Result<Vec<YuNetLevelOutput>> {
        let div = self.config.spatial_divisor();
        if height == 0 || width == 0 || !height.is_multiple_of(div) || !width.is_multiple_of(div) {
            return Err(FaceDetailerError::Geometry(format!(
                "YuNet spatial size ({height}, {width}) must be positive multiples of {div}"
            )));
        }
        let desc = self.config.input_desc(height, width);
        let image = HostTensor::from_f32(nchw, desc.shape.clone()).map_err(author_err)?.with_layout(desc.layout);
        let (outputs, _) = self
            .net
            .run(&[("image", &image)], None, |net, x| yunet_forward(net, x[0], &self.config))
            .map_err(author_err)?;
        let read = |t: &HostTensor| t.to_f32().map_err(author_err);
        self.config
            .strides
            .iter()
            .zip(outputs.chunks_exact(4))
            .map(|(&stride, level)| {
                let shape = level[0].shape();
                Ok(YuNetLevelOutput {
                    stride,
                    rows: shape[2],
                    cols: shape[3],
                    cls_logits: read(&level[0])?,
                    obj_logits: read(&level[1])?,
                    bbox: read(&level[2])?,
                    kps: read(&level[3])?,
                })
            })
            .collect()
    }

    /// Preprocess `image`, run the network, decode its anchor-free outputs and apply NMS.
    pub fn detect(&self, image: &RgbImage) -> Result<Vec<DetectedFace>> {
        let prep = preprocess_yunet_input(
            image,
            self.config.max_input_side,
            self.config.spatial_divisor(),
            self.config.color_order,
        )?;
        let levels = self.forward_raw(&prep.nchw, prep.pad_h, prep.pad_w)?;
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

impl FaceDetector for YuNet {
    fn detect(&self, image: &RgbImage) -> Result<Vec<DetectedFace>> {
        YuNet::detect(self, image)
    }
}

fn author_err(e: AuthorError) -> FaceDetailerError {
    FaceDetailerError::Strassen(match e {
        AuthorError::Strassen(e) => e,
        AuthorError::Cancelled => strassen::Error::Cancelled,
        other => strassen::Error::Runtime(other.to_string()),
    })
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
