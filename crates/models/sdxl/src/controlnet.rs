//! Native zero-Python SDXL xinsir `ControlNetUnionModel` ProMax (863 tensors, 6 control modes,
//! multi-control spatial attention fusion, and UNet skip/mid residual generation) built cleanly
//! on `strassen::v1` (`#![forbid(unsafe_code)]`).
//!
//! Single source of truth: [`ControlNetUnionModel::load`] drives both live execution (CPU & CUDA
//! via `PinnedModule` + `StreamedBlocks`) and offline checkpoint manifests
//! ([`ControlNetUnionModel::weight_manifest`] / [`ControlNetUnionModel::expected_tensors_for`]).
//!
//! Matches HuggingFace Diffusers `ControlNetUnionModel` and `xinsir/controlnet-union-sdxl-promax@0.1.0`:
//! - Mode IDs: `pose: 0`, `depth: 1`, `sketch: 2`, `lineart: 3`, `canny: 3`, `inpaint: 7`
//!   (`CONTROLNET_UNION_NUM_TYPES = 8`).
//! - Weight keys: `time_embedding`, `add_embedding`, `control_add_embedding`, `task_embedding`
//!   `[8, 320]`, `transformer_layes` (upstream spelling), `spatial_ch_projs`,
//!   `controlnet_cond_embedding`, `conv_in`, 3 SDXL `down_blocks`, `mid_block`, 9 1×1 zero-convs
//!   `controlnet_down_blocks.0..8`, and `controlnet_mid_block`.

use serde::{Deserialize, Serialize};
use tensorfs::format::Component;

use strassen::ctx::StepCtx;
use strassen::models::ExpectedTensor;
use strassen::nn::{
    self, AttnSpec, Attention, Conv2d, Conv2dConfig, LayerNorm, Linear, LinearPrologue,
    UlyssesMode,
};
use strassen::scheduler::f32_to_bf16_bits;
use strassen::v1::tensor::{DType, Layout, Tensor};
use strassen::v1::weights::{
    PinnedModule, StreamedBlocks, WeightLoader, WeightManifest, WeightTensor,
};

use crate::clip::{ClipActivation, apply_clip_activation};
use crate::scheduler::{sdxl_sinusoidal_embedding_bf16, sdxl_sinusoidal_embedding_f32};
use crate::{
    CrossAttnDownBlock2D, DownBlock2D, Result, SDXL_LAYER_NORM_EPS, SDXL_NORM_NUM_GROUPS,
    SdxlConfig, SdxlError, Transformer2DModel, UNetMidBlock2DCrossAttn,
};

/// Number of control mode slots in xinsir `ControlNetUnionModel` ProMax (`task_embedding` rows).
pub const CONTROLNET_UNION_NUM_TYPES: usize = 8;
/// Number of control mode slots in xinsir `ControlNetUnionModel` v1 (base release without repaint).
pub const CONTROLNET_UNION_BASE_NUM_TYPES: usize = 6;
/// Exact safetensors key count of `xinsir/controlnet-union-sdxl-promax@0.1.0`.
pub const CONTROLNET_UNION_PROMAX_TENSOR_COUNT: usize = 863;
/// Exact number of down-block residual tensors injected into SDXL UNet (`skips[0..9]`).
pub const CONTROLNET_UNION_NUM_DOWN_RESIDUALS: usize = 9;

// ============================================================================
// ControlNet Union Modes & 8-Hot Control Type Encoding
// ============================================================================

/// Supported control modalities of xinsir's SDXL `ControlNetUnionModel` ProMax.
///
/// Exact mode-ID mapping matching `xinsir/controlnet-union-sdxl-1.0` and `packages/sdxl`:
/// - `Pose => 0` (OpenPose)
/// - `Depth => 1` (Depth map)
/// - `Sketch => 2` (HED / PiDiNet / Scribble / TED)
/// - `Lineart => 3` (Lineart / MLSD)
/// - `Canny => 3` (Canny edge — shares mode ID `3` with `Lineart`)
/// - `Inpaint => 7` (ProMax repaint / inpainting — requires `num_control_type >= 8`)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ControlNetUnionMode {
    Pose,
    Depth,
    Sketch,
    Lineart,
    Canny,
    Inpaint,
}

impl ControlNetUnionMode {
    /// All six supported SDXL ControlNet Union ProMax modes.
    pub const ALL: [Self; 6] = [
        Self::Pose,
        Self::Depth,
        Self::Sketch,
        Self::Lineart,
        Self::Canny,
        Self::Inpaint,
    ];

    /// Exact task-embedding / control-type row index in `ControlNetUnionModel`.
    #[inline]
    pub const fn type_id(self) -> usize {
        match self {
            Self::Pose => 0,
            Self::Depth => 1,
            Self::Sketch => 2,
            Self::Lineart | Self::Canny => 3,
            Self::Inpaint => 7,
        }
    }

    /// Canonical lowercase name for this control mode.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Pose => "pose",
            Self::Depth => "depth",
            Self::Sketch => "sketch",
            Self::Lineart => "lineart",
            Self::Canny => "canny",
            Self::Inpaint => "inpaint",
        }
    }

    /// Parse a canonical control mode name (case-insensitive).
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "pose" | "openpose" => Ok(Self::Pose),
            "depth" => Ok(Self::Depth),
            "sketch" | "scribble" | "hed" | "pidi" | "ted" => Ok(Self::Sketch),
            "lineart" | "mlsd" => Ok(Self::Lineart),
            "canny" => Ok(Self::Canny),
            "inpaint" | "repaint" => Ok(Self::Inpaint),
            other => Err(SdxlError::Config(format!(
                "unsupported SDXL ControlNet Union mode {other:?}; expected one of pose, depth, sketch, lineart, canny, inpaint"
            ))),
        }
    }

    /// Whether a checkpoint with `num_control_type` task rows supports this mode.
    #[inline]
    pub const fn is_supported_by(self, num_control_type: usize) -> bool {
        self.type_id() < num_control_type
    }
}

/// Build the multi-hot (`[num_control_type]`) control type vector (`1.0` at each active mode's
/// `type_id()`, `0.0` elsewhere).
pub fn build_control_type_vector(
    modes: &[ControlNetUnionMode],
    num_control_type: usize,
) -> Result<Vec<f32>> {
    if num_control_type == 0 {
        return Err(SdxlError::Config(
            "num_control_type must be positive".into(),
        ));
    }
    let mut vec = vec![0.0f32; num_control_type];
    for &mode in modes {
        let idx = mode.type_id();
        if idx >= num_control_type {
            return Err(SdxlError::Config(format!(
                "ControlNet Union mode {:?} (type_id={idx}) is unsupported by checkpoint with num_control_type={num_control_type}",
                mode.name()
            )));
        }
        vec[idx] = 1.0;
    }
    Ok(vec)
}

/// Sinusoidally encode the multi-hot `control_type` vector (`[num_control_type]`) using
/// `Timesteps(addition_time_embed_dim, flip_sin_to_cos=True, freq_shift=0)` and replicate across
/// `batch` rows as raw BF16 bytes (`[batch, num_control_type * addition_time_embed_dim]`).
pub fn encode_control_type_embedding_bf16(
    control_type: &[f32],
    addition_time_embed_dim: usize,
    batch: usize,
) -> Vec<u8> {
    let single_elems = control_type.len() * addition_time_embed_dim;
    let mut single_bytes = Vec::with_capacity(single_elems * 2);
    for &flag in control_type {
        let emb = sdxl_sinusoidal_embedding_f32(f64::from(flag), addition_time_embed_dim);
        for v in emb {
            single_bytes.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
    }
    let mut out = Vec::with_capacity(single_bytes.len() * batch);
    for _ in 0..batch {
        out.extend_from_slice(&single_bytes);
    }
    out
}

// ============================================================================
// Pure-Rust Control Image Preprocessing (Bicubic Resize + Inpaint Alpha Mask)
// ============================================================================

/// Catmull-Rom / Keys bicubic kernel (`a = -0.5`, matching Pillow `Resampling.BICUBIC`).
#[inline]
fn cubic_weight(x: f64) -> f64 {
    const A: f64 = -0.5;
    let ax = x.abs();
    if ax <= 1.0 {
        ((A + 2.0) * ax - (A + 3.0)) * ax * ax + 1.0
    } else if ax < 2.0 {
        (((A * ax - 5.0 * A) * ax + 8.0 * A) * ax) - 4.0 * A
    } else {
        0.0
    }
}

/// Separable 2-pass bicubic resize of interleaved `[H, W, C]` f32 pixels in `[0.0, 1.0]`.
pub(crate) fn resize_bicubic_interleaved_f32(
    src: &[f32],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    channels: usize,
) -> Vec<f32> {
    if src_w == dst_w && src_h == dst_h {
        return src.iter().map(|&v| v.clamp(0.0, 1.0)).collect();
    }

    let build_taps = |in_len: usize, out_len: usize| -> Vec<Vec<(usize, f64)>> {
        let scale = (in_len as f64) / (out_len as f64);
        let filter_scale = scale.max(1.0);
        let support = 2.0 * filter_scale;
        let mut table = Vec::with_capacity(out_len);
        for out_i in 0..out_len {
            let center = (out_i as f64 + 0.5) * scale - 0.5;
            let left = (center - support).floor() as isize;
            let right = (center + support).ceil() as isize;
            let mut taps = Vec::with_capacity((right - left + 1).max(1) as usize);
            let mut w_sum = 0.0f64;
            for idx in left..=right {
                let w = cubic_weight((idx as f64 - center) / filter_scale);
                if w != 0.0 {
                    let clamped = idx.clamp(0, (in_len - 1) as isize) as usize;
                    taps.push((clamped, w));
                    w_sum += w;
                }
            }
            if w_sum.abs() > 1e-12 {
                for (_, w) in &mut taps {
                    *w /= w_sum;
                }
            } else {
                let nearest = center.round().clamp(0.0, (in_len - 1) as f64) as usize;
                taps.clear();
                taps.push((nearest, 1.0));
            }
            table.push(taps);
        }
        table
    };

    let h_taps = build_taps(src_w, dst_w);
    let v_taps = build_taps(src_h, dst_h);

    // Horizontal pass: [src_h, dst_w, channels]
    let mut tmp = vec![0.0f32; src_h * dst_w * channels];
    for y in 0..src_h {
        for (x, taps) in h_taps.iter().enumerate() {
            let dst_base = (y * dst_w + x) * channels;
            for c in 0..channels {
                let mut acc = 0.0f64;
                for &(sx, w) in taps {
                    acc += f64::from(src[(y * src_w + sx) * channels + c]) * w;
                }
                tmp[dst_base + c] = acc as f32;
            }
        }
    }

    // Vertical pass: [dst_h, dst_w, channels], clamped to [0.0, 1.0].
    let mut dst = vec![0.0f32; dst_h * dst_w * channels];
    for (y, taps) in v_taps.iter().enumerate() {
        for x in 0..dst_w {
            let dst_base = (y * dst_w + x) * channels;
            for c in 0..channels {
                let mut acc = 0.0f64;
                for &(sy, w) in taps {
                    acc += f64::from(tmp[(sy * dst_w + x) * channels + c]) * w;
                }
                dst[dst_base + c] = (acc as f32).clamp(0.0, 1.0);
            }
        }
    }

    dst
}

/// Preprocess an interleaved 8-bit RGB control image (`[src_h, src_w, 3]`) into a `[1, 3, dst_h, dst_w]`
/// planar NCHW `f32` vector in `[0.0, 1.0]` using bicubic resampling.
pub fn preprocess_control_rgb_u8(
    rgb: &[u8],
    src_width: usize,
    src_height: usize,
    dst_width: usize,
    dst_height: usize,
) -> Result<Vec<f32>> {
    if src_width == 0 || src_height == 0 || dst_width == 0 || dst_height == 0 {
        return Err(SdxlError::Config(
            "control image dimensions must be non-zero".into(),
        ));
    }
    let expected = src_width
        .checked_mul(src_height)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| SdxlError::Config("control image dimensions overflow".into()))?;
    let plane = dst_width
        .checked_mul(dst_height)
        .ok_or_else(|| SdxlError::Config("control output dimensions overflow".into()))?;
    let dst_len = plane
        .checked_mul(3)
        .ok_or_else(|| SdxlError::Config("control output buffer size overflow".into()))?;
    let _ = src_height
        .checked_mul(dst_width)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| SdxlError::Config("control resize buffer size overflow".into()))?;
    if rgb.len() != expected {
        return Err(SdxlError::Config(format!(
            "RGB control buffer length {} != expected {} ({src_width}x{src_height}x3)",
            rgb.len(),
            expected
        )));
    }

    let src_f32: Vec<f32> = rgb.iter().map(|&b| f32::from(b) / 255.0).collect();
    let resized =
        resize_bicubic_interleaved_f32(&src_f32, src_width, src_height, dst_width, dst_height, 3);
    let mut chw = vec![0.0f32; dst_len];
    for y in 0..dst_height {
        for x in 0..dst_width {
            let idx = y * dst_width + x;
            let src_base = idx * 3;
            chw[idx] = resized[src_base];
            chw[plane + idx] = resized[src_base + 1];
            chw[2 * plane + idx] = resized[src_base + 2];
        }
    }
    Ok(chw)
}

/// Preprocess an interleaved 8-bit RGBA inpaint control image (`[src_h, src_w, 4]`) using bicubic
/// resampling to `(dst_width, dst_height)`:
/// - Returns `(control_rgb_chw, redraw_mask_chw)`:
///   - `control_rgb_chw`: `[1, 3, dst_h, dst_w]` in `[0.0, 1.0]` with RGB pixels zeroed wherever
///     `alpha < 0.5` (matching Diffusers' ProMax repaint convention and `packages/sdxl`).
///   - `redraw_mask_chw`: `[1, 1, dst_h, dst_w]` with `1.0` where `alpha < 0.5` (redraw area) and
///     `0.0` where `alpha >= 0.5` (kept area).
pub fn preprocess_control_inpaint_rgba_u8(
    rgba: &[u8],
    src_width: usize,
    src_height: usize,
    dst_width: usize,
    dst_height: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    if src_width == 0 || src_height == 0 || dst_width == 0 || dst_height == 0 {
        return Err(SdxlError::Config(
            "inpaint control image dimensions must be non-zero".into(),
        ));
    }
    let expected = src_width
        .checked_mul(src_height)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| SdxlError::Config("inpaint control image dimensions overflow".into()))?;
    let plane = dst_width
        .checked_mul(dst_height)
        .ok_or_else(|| SdxlError::Config("inpaint output dimensions overflow".into()))?;
    let _ = plane
        .checked_mul(4)
        .ok_or_else(|| SdxlError::Config("inpaint output buffer size overflow".into()))?;
    let _ = src_height
        .checked_mul(dst_width)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| SdxlError::Config("inpaint resize buffer size overflow".into()))?;
    if rgba.len() != expected {
        return Err(SdxlError::Config(format!(
            "RGBA inpaint buffer length {} != expected {} ({src_width}x{src_height}x4)",
            rgba.len(),
            expected
        )));
    }

    let src_f32: Vec<f32> = rgba.iter().map(|&b| f32::from(b) / 255.0).collect();
    let resized =
        resize_bicubic_interleaved_f32(&src_f32, src_width, src_height, dst_width, dst_height, 4);
    let mut chw = vec![0.0f32; 3 * plane];
    let mut redraw_mask = vec![0.0f32; plane];
    for y in 0..dst_height {
        for x in 0..dst_width {
            let idx = y * dst_width + x;
            let src_base = idx * 4;
            let alpha = resized[src_base + 3];
            let redraw = if alpha < 0.5 { 1.0f32 } else { 0.0f32 };
            let keep = 1.0f32 - redraw;
            redraw_mask[idx] = redraw;
            chw[idx] = resized[src_base] * keep;
            chw[plane + idx] = resized[src_base + 1] * keep;
            chw[2 * plane + idx] = resized[src_base + 2] * keep;
        }
    }
    Ok((chw, redraw_mask))
}

/// One prepared control conditioning input passed to [`ControlNetUnionModel::forward`].
#[derive(Debug, Clone)]
pub struct ControlNetCondition {
    /// ControlNet Union modality (`Pose`, `Depth`, `Sketch`, `Lineart`, `Canny`, or `Inpaint`).
    pub mode: ControlNetUnionMode,
    /// Control image tensor of shape `[1, 3, H, W]` (auto-broadcast across CFG batch) or
    /// `[B, 3, H, W]` in `[0.0, 1.0]` (`Layout::Nchw`, BF16).
    pub image: Tensor,
    /// Per-control conditioning strength (e.g. `0.0..=2.0`, typically `1.0`).
    pub conditioning_scale: f32,
}

impl ControlNetCondition {
    /// Wrap an already-uploaded `[1, 3, H, W]` or `[B, 3, H, W]` control tensor.
    pub fn new(mode: ControlNetUnionMode, image: Tensor, conditioning_scale: f32) -> Self {
        Self {
            mode,
            image: image.with_layout(Layout::Nchw),
            conditioning_scale,
        }
    }

    /// Upload a preprocessed `[1, 3, H, W]` planar `f32` control image into `ctx` as BF16.
    pub fn from_chw_f32(
        ctx: &StepCtx,
        mode: ControlNetUnionMode,
        chw: &[f32],
        height: usize,
        width: usize,
        conditioning_scale: f32,
    ) -> strassen::Result<Self> {
        let image = ctx
            .from_host_f32_as_bf16(chw, [1, 3, height, width])?
            .with_layout(Layout::Nchw);
        Ok(Self {
            mode,
            image,
            conditioning_scale,
        })
    }
}

/// Output residuals produced by [`ControlNetUnionModel::forward`] for injection into
/// [`crate::SdxlUnet::forward_with_controlnet`] or [`crate::SdxlUnet::denoise_step_with_controlnet`].
#[derive(Debug, Clone)]
pub struct ControlNetResiduals {
    /// Exact 9 down-block residuals added to SDXL UNet skip connections `skips[0..9]`.
    pub down_block_res_samples: Vec<Tensor>,
    /// Mid-block residual added to SDXL UNet `mid_block` output immediately before `up_blocks`.
    pub mid_block_res_sample: Tensor,
}

impl ControlNetResiduals {
    /// Validate that all 9 down-block residuals and 1 mid-block residual match the exact SDXL UNet
    /// geometry `(batch, h0, w0)` and `cfg`.
    pub fn validate_for_unet(
        &self,
        cfg: &SdxlConfig,
        batch: usize,
        h0: usize,
        w0: usize,
    ) -> strassen::Result<()> {
        if self.down_block_res_samples.len() != CONTROLNET_UNION_NUM_DOWN_RESIDUALS {
            return Err(strassen::Error::Config(format!(
                "ControlNetResiduals expected {} down_block_res_samples, got {}",
                CONTROLNET_UNION_NUM_DOWN_RESIDUALS,
                self.down_block_res_samples.len()
            )));
        }
        let (h1, w1) = ((h0 / 2).max(1), (w0 / 2).max(1));
        let (h2, w2) = ((h1 / 2).max(1), (w1 / 2).max(1));
        let [c0, c1, c2] = [
            cfg.block_out_channels[0] as usize,
            cfg.block_out_channels[1] as usize,
            cfg.block_out_channels[2] as usize,
        ];
        let expected_down = [
            [batch, c0, h0, w0],
            [batch, c0, h0, w0],
            [batch, c0, h0, w0],
            [batch, c0, h1, w1],
            [batch, c1, h1, w1],
            [batch, c1, h1, w1],
            [batch, c1, h2, w2],
            [batch, c2, h2, w2],
            [batch, c2, h2, w2],
        ];
        for (idx, (t, exp)) in self
            .down_block_res_samples
            .iter()
            .zip(expected_down.iter())
            .enumerate()
        {
            t.validate_live()?;
            if t.shape() != exp.as_slice() {
                return Err(strassen::Error::Config(format!(
                    "ControlNetResiduals down_block_res_samples[{idx}] shape {:?} != expected {exp:?}",
                    t.shape()
                )));
            }
        }
        self.mid_block_res_sample.validate_live()?;
        let exp_mid = [batch, c2, h2, w2];
        if self.mid_block_res_sample.shape() != exp_mid.as_slice() {
            return Err(strassen::Error::Config(format!(
                "ControlNetResiduals mid_block_res_sample shape {:?} != expected {exp_mid:?}",
                self.mid_block_res_sample.shape()
            )));
        }
        Ok(())
    }
}

// ============================================================================
// ControlNetUnionConfig & Checkpoint Inference
// ============================================================================

/// Exact structural hyperparameters of xinsir's SDXL `ControlNetUnionModel`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ControlNetUnionConfig {
    pub in_channels: u64,
    pub conditioning_channels: u64,
    pub conditioning_embedding_out_channels: Vec<u64>,
    pub block_out_channels: [u64; 3],
    pub transformer_layers_per_block: [usize; 3],
    pub mid_block_transformer_layers: usize,
    pub head_dim: u64,
    pub cross_attention_dim: u64,
    pub time_embed_dim: u64,
    pub add_embed_in_dim: u64,
    pub addition_time_embed_dim: usize,
    pub layers_per_block: usize,
    pub norm_num_groups: usize,
    pub num_control_type: usize,
    pub num_trans_channel: usize,
    pub num_trans_head: usize,
    pub num_trans_layer: usize,
    pub num_proj_channel: usize,
}

impl ControlNetUnionConfig {
    /// Canonical `xinsir/controlnet-union-sdxl-promax@0.1.0` configuration (863 tensors, 8 modes).
    pub fn promax_1_0() -> Self {
        Self {
            in_channels: 4,
            conditioning_channels: 3,
            conditioning_embedding_out_channels: vec![16, 32, 96, 256],
            block_out_channels: [320, 640, 1280],
            transformer_layers_per_block: [0, 2, 10],
            mid_block_transformer_layers: 10,
            head_dim: 64,
            cross_attention_dim: 2048,
            time_embed_dim: 1280,
            add_embed_in_dim: 2816,
            addition_time_embed_dim: 256,
            layers_per_block: 2,
            norm_num_groups: SDXL_NORM_NUM_GROUPS,
            num_control_type: CONTROLNET_UNION_NUM_TYPES,
            num_trans_channel: 320,
            num_trans_head: 8,
            num_trans_layer: 1,
            num_proj_channel: 320,
        }
    }

    /// Original `xinsir/controlnet-union-sdxl-1.0` v1 configuration (6 modes, without repaint).
    pub fn base_v1() -> Self {
        Self {
            num_control_type: CONTROLNET_UNION_BASE_NUM_TYPES,
            ..Self::promax_1_0()
        }
    }

    /// Input dimension of `control_add_embedding.linear_1` (`addition_time_embed_dim * num_control_type`).
    #[inline]
    pub fn control_add_embed_in_dim(&self) -> usize {
        self.addition_time_embed_dim * self.num_control_type
    }

    /// Spatial downsample factor of `controlnet_cond_embedding` (`2^(blocks - 1)` = `8` for ProMax).
    #[inline]
    pub fn cond_downsample_factor(&self) -> usize {
        let steps = self.conditioning_embedding_out_channels.len().saturating_sub(1);
        1usize << steps
    }

    /// Validate structural invariants of this `ControlNetUnionConfig`.
    pub fn validate(&self) -> Result<()> {
        if self.in_channels == 0 || self.conditioning_channels == 0 {
            return Err(SdxlError::Config(
                "ControlNetUnion in_channels and conditioning_channels must be positive".into(),
            ));
        }
        if self.conditioning_embedding_out_channels.is_empty()
            || self.conditioning_embedding_out_channels.contains(&0)
        {
            return Err(SdxlError::Config(
                "conditioning_embedding_out_channels must be non-empty and positive".into(),
            ));
        }
        if self.block_out_channels.contains(&0)
            || self.head_dim == 0
            || !self.block_out_channels[1].is_multiple_of(self.head_dim)
            || !self.block_out_channels[2].is_multiple_of(self.head_dim)
        {
            return Err(SdxlError::Config(
                "invalid ControlNetUnion block_out_channels or head_dim".into(),
            ));
        }
        if self.layers_per_block != 2 {
            return Err(SdxlError::Config(format!(
                "SDXL ControlNetUnion requires layers_per_block == 2 (got {})",
                self.layers_per_block
            )));
        }
        if self.norm_num_groups == 0
            || self
                .block_out_channels
                .iter()
                .any(|&c| !(c as usize).is_multiple_of(self.norm_num_groups))
        {
            return Err(SdxlError::Config(
                "all ControlNetUnion block_out_channels must be divisible by norm_num_groups".into(),
            ));
        }
        if self.num_control_type == 0 || self.addition_time_embed_dim == 0 {
            return Err(SdxlError::Config(
                "ControlNetUnion num_control_type and addition_time_embed_dim must be positive"
                    .into(),
            ));
        }
        if !self.addition_time_embed_dim.is_multiple_of(2) {
            return Err(SdxlError::Config(
                "ControlNetUnion addition_time_embed_dim must be even".into(),
            ));
        }
        let c0 = self.block_out_channels[0] as usize;
        if self.num_trans_channel != c0 || self.num_proj_channel != c0 {
            return Err(SdxlError::Config(format!(
                "ControlNetUnion num_trans_channel ({}) and num_proj_channel ({}) must match block_out_channels[0] ({c0})",
                self.num_trans_channel, self.num_proj_channel
            )));
        }
        if self.num_trans_head == 0 || !self.num_trans_channel.is_multiple_of(self.num_trans_head) {
            return Err(SdxlError::Config(format!(
                "ControlNetUnion num_trans_channel ({}) must be divisible by num_trans_head ({})",
                self.num_trans_channel, self.num_trans_head
            )));
        }
        Ok(())
    }

    /// Infer exact [`ControlNetUnionConfig`] from a `tensorfs::format::Component`.
    pub fn from_component(component: &Component) -> Result<Self> {
        let mut cfg = Self::promax_1_0();
        let json: serde_json::Value =
            serde_json::from_slice(&tensorfs::format::config_json(&component.config))
                .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));

        let (mut max_tb1, mut max_tb2, mut max_tbm, mut max_trans) = (None, None, None, None);
        let mut cond_block_outs: Vec<(usize, u64)> = Vec::new();
        let mut cond_conv_in_out: Option<u64> = None;
        let mut control_add_in_dim: Option<u64> = None;
        let mut tensor_num_control_type: Option<usize> = None;

        for t in &component.tensors {
            match (t.key.as_str(), t.shape.as_slice()) {
                ("conv_in.weight", &[c0, ic, _, _]) => {
                    cfg.block_out_channels[0] = c0;
                    cfg.in_channels = ic;
                }
                ("down_blocks.1.resnets.0.conv1.weight", &[c1, _, _, _]) => {
                    cfg.block_out_channels[1] = c1;
                }
                ("down_blocks.2.resnets.0.conv1.weight", &[c2, _, _, _]) => {
                    cfg.block_out_channels[2] = c2;
                }
                ("time_embedding.linear_1.weight", &[te, _]) => cfg.time_embed_dim = te,
                ("add_embedding.linear_1.weight", &[_, ai]) => cfg.add_embed_in_dim = ai,
                ("control_add_embedding.linear_1.weight", &[_, cai]) => {
                    control_add_in_dim = Some(cai);
                }
                ("task_embedding", &[n_types, trans_c]) => {
                    tensor_num_control_type = Some(n_types as usize);
                    cfg.num_control_type = n_types as usize;
                    cfg.num_trans_channel = trans_c as usize;
                }
                ("spatial_ch_projs.weight", &[proj_c, trans_c]) => {
                    cfg.num_proj_channel = proj_c as usize;
                    cfg.num_trans_channel = trans_c as usize;
                }
                ("controlnet_cond_embedding.conv_in.weight", &[c_emb0, cond_c, _, _]) => {
                    cond_conv_in_out = Some(c_emb0);
                    cfg.conditioning_channels = cond_c;
                }
                ("down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.weight", &[_, cd]) => {
                    cfg.cross_attention_dim = cd;
                }
                _ => {}
            }

            if let Some(rest) = t.key.strip_prefix("controlnet_cond_embedding.blocks.")
                && let Some((idx_s, suffix)) = rest.split_once('.')
                && suffix == "weight"
                && let Ok(idx) = idx_s.parse::<usize>()
                && idx % 2 == 1
                && let Some(&out_c) = t.shape.first()
            {
                cond_block_outs.push((idx, out_c));
            }

            for (prefix, slot) in [
                ("down_blocks.1.attentions.0.transformer_blocks.", &mut max_tb1),
                ("down_blocks.2.attentions.0.transformer_blocks.", &mut max_tb2),
                ("mid_block.attentions.0.transformer_blocks.", &mut max_tbm),
                ("transformer_layes.", &mut max_trans),
            ] {
                if let Some(idx) = t
                    .key
                    .strip_prefix(prefix)
                    .and_then(|r| r.split_once('.'))
                    .and_then(|(s, _)| s.parse::<usize>().ok())
                {
                    *slot = Some(slot.map_or(idx, |m: usize| m.max(idx)));
                }
            }
        }

        if let Some(c0) = cond_conv_in_out {
            cond_block_outs.sort_by_key(|&(idx, _)| idx);
            let mut ch = Vec::with_capacity(1 + cond_block_outs.len());
            ch.push(c0);
            for (_, out_c) in cond_block_outs {
                ch.push(out_c);
            }
            cfg.conditioning_embedding_out_channels = ch;
        }
        if let Some(m) = max_tb1 {
            cfg.transformer_layers_per_block[1] = m + 1;
        }
        if let Some(m) = max_tb2 {
            cfg.transformer_layers_per_block[2] = m + 1;
        }
        if let Some(m) = max_tbm {
            cfg.mid_block_transformer_layers = m + 1;
        }
        if let Some(m) = max_trans {
            cfg.num_trans_layer = m + 1;
        }
        if let Some(cai) = control_add_in_dim
            && cfg.num_control_type > 0
            && (cai as usize).is_multiple_of(cfg.num_control_type)
        {
            cfg.addition_time_embed_dim = (cai as usize) / cfg.num_control_type;
        }

        let get_u64 = |k: &str| json.get(k).and_then(serde_json::Value::as_u64);
        if let Some(v) = get_u64("in_channels") {
            cfg.in_channels = v;
        }
        if let Some(v) = get_u64("conditioning_channels") {
            cfg.conditioning_channels = v;
        }
        if let Some(v) = get_u64("cross_attention_dim") {
            cfg.cross_attention_dim = v;
        }
        if let Some(v) = get_u64("addition_time_embed_dim") {
            cfg.addition_time_embed_dim = v as usize;
        }
        if let Some(v) = get_u64("layers_per_block") {
            cfg.layers_per_block = v as usize;
        }
        if let Some(v) = get_u64("norm_num_groups") {
            cfg.norm_num_groups = v as usize;
        }
        if let Some(v) = get_u64("num_control_type")
            && tensor_num_control_type.is_none()
        {
            cfg.num_control_type = v as usize;
        }
        if let Some(cai) = control_add_in_dim
            && cfg.num_control_type > 0
            && (cai as usize).is_multiple_of(cfg.num_control_type)
        {
            cfg.addition_time_embed_dim = (cai as usize) / cfg.num_control_type;
        }
        if let Some(v) = get_u64("num_trans_head") {
            cfg.num_trans_head = v as usize;
        }
        if let Some(v) = get_u64("num_trans_layer") {
            cfg.num_trans_layer = v as usize;
        }
        if let Some(arr) = json
            .get("block_out_channels")
            .and_then(serde_json::Value::as_array)
        {
            let vals: Vec<u64> = arr.iter().filter_map(serde_json::Value::as_u64).collect();
            if vals.len() == 3 {
                cfg.block_out_channels = [vals[0], vals[1], vals[2]];
            }
        }
        if let Some(arr) = json
            .get("conditioning_embedding_out_channels")
            .and_then(serde_json::Value::as_array)
        {
            let vals: Vec<u64> = arr.iter().filter_map(serde_json::Value::as_u64).collect();
            if !vals.is_empty() {
                cfg.conditioning_embedding_out_channels = vals;
            }
        }
        if let Some(arr) = json
            .get("transformer_layers_per_block")
            .and_then(serde_json::Value::as_array)
        {
            let vals: Vec<usize> = arr
                .iter()
                .filter_map(serde_json::Value::as_u64)
                .map(|v| v as usize)
                .collect();
            if vals.len() == 3 {
                cfg.transformer_layers_per_block = [0, vals[1], vals[2]];
            }
        }

        cfg.validate()?;
        Ok(cfg)
    }
}

/// Quick structural check identifying an SDXL `ControlNetUnionModel` component.
pub fn looks_like_sdxl_controlnet_union(component: &Component) -> bool {
    let has = |k: &str| component.tensors.iter().any(|t| t.key == k);
    has("task_embedding")
        && has("control_add_embedding.linear_1.weight")
        && has("spatial_ch_projs.weight")
        && has("controlnet_cond_embedding.conv_in.weight")
        && has("controlnet_mid_block.weight")
}

// ============================================================================
// Declarative Strassen v1 ControlNet Union Submodules
// ============================================================================

/// Multi-stage convolutional encoder mapping a pixel-space control map `[B, 3, H, W]` down to
/// latent resolution `[B, block_out_channels[0], H / 8, W / 8]` (`controlnet_cond_embedding`).
#[derive(Debug)]
pub struct ControlNetConditioningEmbedding {
    pub conv_in: Conv2d,
    pub blocks: Vec<Conv2d>,
    pub conv_out: Conv2d,
}

impl ControlNetConditioningEmbedding {
    pub fn load(
        w: &WeightLoader,
        conditioning_channels: usize,
        conditioning_embedding_channels: usize,
        block_out_channels: &[u64],
    ) -> strassen::Result<Self> {
        let c_first = block_out_channels[0] as usize;
        let conv_in = w.conv2d(
            "conv_in",
            Conv2dConfig::new(conditioning_channels, c_first, (3, 3)).with_padding((1, 1)),
        )?;
        let blocks_loader = w.pp("blocks");
        let mut blocks = Vec::with_capacity(block_out_channels.len().saturating_sub(1) * 2);
        for i in 0..block_out_channels.len().saturating_sub(1) {
            let c_in = block_out_channels[i] as usize;
            let c_out = block_out_channels[i + 1] as usize;
            blocks.push(blocks_loader.conv2d(
                &(2 * i).to_string(),
                Conv2dConfig::new(c_in, c_in, (3, 3)).with_padding((1, 1)),
            )?);
            blocks.push(blocks_loader.conv2d(
                &(2 * i + 1).to_string(),
                Conv2dConfig::new(c_in, c_out, (3, 3))
                    .with_stride((2, 2))
                    .with_padding((1, 1)),
            )?);
        }
        let c_last = *block_out_channels.last().unwrap() as usize;
        let conv_out = w.conv2d(
            "conv_out",
            Conv2dConfig::new(c_last, conditioning_embedding_channels, (3, 3)).with_padding((1, 1)),
        )?;
        Ok(Self {
            conv_in,
            blocks,
            conv_out,
        })
    }

    pub fn forward(&self, ctx: &StepCtx, conditioning: &Tensor) -> strassen::Result<Tensor> {
        let (b, h_in, w_in) = (conditioning.dim(0)?, conditioning.dim(2)?, conditioning.dim(3)?);
        let downsample_steps = self.blocks.len() / 2;
        let mut h_out = h_in;
        let mut w_out = w_in;
        for _ in 0..downsample_steps {
            h_out = h_out.div_ceil(2);
            w_out = w_out.div_ceil(2);
        }
        let out_c = self.conv_out.config.out_channels;
        ctx.scoped_out([b, out_c, h_out, w_out], conditioning.dtype(), |s, out| {
            let mut cur = s
                .scoped_out(
                    [b, self.conv_in.config.out_channels, h_in, w_in],
                    conditioning.dtype(),
                    |s2, o| {
                        let y = nn::silu(s2, &self.conv_in.forward(s2, conditioning)?)?;
                        nn::copy_into(s2, &y, o)
                    },
                )?
                .with_layout(Layout::Nchw);
            for blk in &self.blocks {
                let (hc, wc) = (cur.dim(2)?, cur.dim(3)?);
                let hn = if blk.config.stride.0 == 2 {
                    hc.div_ceil(2)
                } else {
                    hc
                };
                let wn = if blk.config.stride.1 == 2 {
                    wc.div_ceil(2)
                } else {
                    wc
                };
                cur = s
                    .scoped_out([b, blk.config.out_channels, hn, wn], conditioning.dtype(), |s2, o| {
                        let y = nn::silu(s2, &blk.forward(s2, &cur)?)?;
                        nn::copy_into(s2, &y, o)
                    })?
                    .with_layout(Layout::Nchw);
            }
            let final_y = self.conv_out.forward(s, &cur)?;
            nn::copy_into(s, &final_y, out)
        })
        .map(|t| t.with_layout(Layout::Nchw))
    }
}

/// CLIP-style QuickGELU MLP inside `ControlNetUnionModel`'s `transformer_layes` (`ResidualAttentionMlp`).
#[derive(Debug)]
pub struct ResidualAttentionMlp {
    pub c_fc: Linear,
    pub c_proj: Linear,
}

impl ResidualAttentionMlp {
    pub fn load(w: &WeightLoader, d_model: usize) -> strassen::Result<Self> {
        Ok(Self {
            c_fc: w.linear_bias_no_quant("c_fc", d_model, d_model * 4)?,
            c_proj: w.linear_bias_no_quant("c_proj", d_model * 4, d_model)?,
        })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        ctx.scoped_out(x.dim_vec(), x.dtype(), |s, out| {
            let h = self.c_fc.forward(s, x)?;
            let act = if h.dtype() == DType::Bf16 {
                let mut gate = s.alloc_like(&h)?;
                nn::copy_into(s, &h, &mut gate)?;
                nn::scale_in_place(s, &mut gate, 1.702)?;
                nn::sigmoid_mul(s, &h, &gate)?
            } else {
                apply_clip_activation(s, &h, ClipActivation::QuickGelu)?
            };
            self.c_proj.forward_into(s, &act, out)
        })
    }
}

/// Pre-LN `ResidualAttentionBlock` used in `ControlNetUnionModel.transformer_layes`.
///
/// Exact PyTorch `nn.MultiheadAttention(d_model, n_head)` key layout:
/// - `ln_1.{weight,bias}` `[D]`
/// - `attn.in_proj_weight` `[3*D, D]`, `attn.in_proj_bias` `[3*D]`
/// - `attn.out_proj.{weight,bias}` `[D, D]`, `[D]`
/// - `ln_2.{weight,bias}` `[D]`
/// - `mlp.c_fc.{weight,bias}` `[4*D, D]`, `[4*D]`
/// - `mlp.c_proj.{weight,bias}` `[D, 4*D]`, `[D]`
#[derive(Debug)]
pub struct ResidualAttentionBlock {
    pub ln_1: LayerNorm,
    pub in_proj: Linear,
    pub out_proj: Linear,
    pub ln_2: LayerNorm,
    pub mlp: ResidualAttentionMlp,
    pub attn: Attention,
}

impl ResidualAttentionBlock {
    pub fn load(w: &WeightLoader, d_model: usize, num_heads: usize) -> strassen::Result<Self> {
        let head_dim = d_model / num_heads;
        let attn_w = w.pp("attn");
        let in_proj_weight = attn_w.tensor("in_proj_weight", [3 * d_model, d_model])?;
        let in_proj_bias = attn_w.tensor("in_proj_bias", [3 * d_model])?;
        let in_proj = Linear {
            lora_target: format!("{}.in_proj", attn_w.prefix()),
            weight: in_proj_weight,
            bias: Some(in_proj_bias),
            in_features: d_model,
            out_features: 3 * d_model,
            quantizable: false,
        };
        Ok(Self {
            ln_1: w.layer_norm("ln_1", d_model, SDXL_LAYER_NORM_EPS, true)?,
            in_proj,
            out_proj: attn_w.linear_bias_no_quant("out_proj", d_model, d_model)?,
            ln_2: w.layer_norm("ln_2", d_model, SDXL_LAYER_NORM_EPS, true)?,
            mlp: ResidualAttentionMlp::load(&w.pp("mlp"), d_model)?,
            attn: Attention::new(num_heads, head_dim),
        })
    }

    /// Execute `x = x + attn(ln_1(x)); x = x + mlp(ln_2(x))` on `[B, S, D]`, matching Diffusers
    /// `ControlNetUnionModel`'s `nn.MultiheadAttention(d_model, n_head)` (`batch_first=False`,
    /// where dim 0 is sequence length `L = B` and dim 1 is batch `N = S`).
    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        let (b, s_len, d) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
        let (h, hd) = (self.attn.heads, self.attn.head_dim);
        ctx.scoped_out([b, s_len, d], x.dtype(), |s, out| {
            nn::copy_into(s, x, out)?;

            // Self-attention branch: `out += attn(ln_1(out))`
            s.scope(|s2| {
                let n1 = self.ln_1.forward(s2, out)?;
                let qkv = self.in_proj.forward(s2, &n1)?; // [B, S, 3*D]
                // PyTorch nn.MultiheadAttention(batch_first=False) treats [B, S, D] as [L=B, N=S, D],
                // i.e., transposing axes (0, 1) yields [batch=S, seq=B, H, Dh].
                let q = qkv
                    .narrow(2, 0, d)?
                    .transpose(0, 1)?
                    .contiguous(s2)?
                    .view([s_len, b, h, hd])?;
                let k = qkv
                    .narrow(2, d, d)?
                    .transpose(0, 1)?
                    .contiguous(s2)?
                    .view([s_len, b, h, hd])?;
                let v = qkv
                    .narrow(2, 2 * d, d)?
                    .transpose(0, 1)?
                    .contiguous(s2)?
                    .view([s_len, b, h, hd])?;
                let spec = AttnSpec::new().with_ulysses(UlyssesMode::Disabled);
                let ao = match self.attn.forward(s2, &q, &k, &v, spec) {
                    Ok(t) => t,
                    Err(strassen::Error::Unsupported(_)) => sdpa_f32_fallback(s2, &q, &k, &v)?,
                    Err(err) => return Err(err),
                };
                let ao_bsd = ao
                    .view([s_len, b, d])?
                    .transpose(0, 1)?
                    .contiguous(s2)?;
                let proj = self.out_proj.forward(s2, &ao_bsd)?;
                nn::add_in_place(s2, out, &proj)
            })?;

            // MLP branch: `out += mlp(ln_2(out))`
            s.scope(|s2| {
                let n2 = self.ln_2.forward(s2, out)?;
                let m = self.mlp.forward(s2, &n2)?;
                nn::add_in_place(s2, out, &m)
            })
        })
    }
}

/// Exact FP32-accumulated non-causal SDPA fallback for tiny `[N, L, H, D]` sequences (e.g.
/// `head_dim = 40` in `ControlNetUnionModel.transformer_layes` when a CUDA SDPA kernel restricts
/// `head_dim` alignment).
fn sdpa_f32_fallback(
    ctx: &StepCtx,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
) -> strassen::Result<Tensor> {
    let (n, l, h, d) = (q.dim(0)?, q.dim(1)?, q.dim(2)?, q.dim(3)?);
    let dtype = q.dtype();
    let scale = 1.0f32 / (d as f32).sqrt();

    let q_vals = ctx.to_host_f32(&q.contiguous(ctx)?)?;
    let k_vals = ctx.to_host_f32(&k.contiguous(ctx)?)?;
    let v_vals = ctx.to_host_f32(&v.contiguous(ctx)?)?;

    let mut out_vals = vec![0.0f32; n * l * h * d];
    let mut scores = vec![0.0f32; l];

    for ni in 0..n {
        for hi in 0..h {
            for qi in 0..l {
                let q_base = ((ni * l + qi) * h + hi) * d;
                let mut max_sc = f32::NEG_INFINITY;
                for (ki, slot) in scores.iter_mut().enumerate().take(l) {
                    let k_base = ((ni * l + ki) * h + hi) * d;
                    let mut dot = 0.0f32;
                    for di in 0..d {
                        dot += q_vals[q_base + di] * k_vals[k_base + di];
                    }
                    let sc = dot * scale;
                    *slot = sc;
                    if sc > max_sc {
                        max_sc = sc;
                    }
                }
                let mut denom = 0.0f32;
                for slot in scores.iter_mut().take(l) {
                    let e = (*slot - max_sc).exp();
                    *slot = e;
                    denom += e;
                }
                let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                let o_base = ((ni * l + qi) * h + hi) * d;
                for di in 0..d {
                    let mut acc = 0.0f32;
                    for (ki, &p) in scores.iter().enumerate().take(l) {
                        let v_base = ((ni * l + ki) * h + hi) * d;
                        acc += (p * inv) * v_vals[v_base + di];
                    }
                    out_vals[o_base + di] = acc;
                }
            }
        }
    }

    upload_f32_with_dtype(ctx, &out_vals, [n, l, h, d], dtype)
}

/// Upload an `f32` slice into `ctx`'s scratch arena matching `dtype` (`Bf16` or `F32`),
/// avoiding any per-step persistent device allocation/free churn.
fn upload_f32_with_dtype<const R: usize>(
    ctx: &StepCtx,
    values: &[f32],
    shape: [usize; R],
    dtype: DType,
) -> strassen::Result<Tensor> {
    match dtype {
        DType::Bf16 => {
            let mut bytes = Vec::with_capacity(values.len() * 2);
            for &v in values {
                bytes.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
            let host = Tensor::from_host_bf16(&bytes, shape)?;
            let mut dst = ctx.alloc(shape, DType::Bf16)?;
            nn::copy_into(ctx, &host, &mut dst)?;
            Ok(dst)
        }
        DType::F32 => {
            let host = Tensor::from_host_f32(values, shape)?;
            let mut dst = ctx.alloc(shape, DType::F32)?;
            nn::copy_into(ctx, &host, &mut dst)?;
            Ok(dst)
        }
        other => Err(strassen::Error::Unsupported(format!(
            "ControlNetUnion expects BF16 or F32 tensor, got {other}"
        ))),
    }
}

/// Choose `(num_heads, head_dim)` factoring `channels` with the largest divisor `head_dim <= 256`
/// (e.g. `320 -> (2, 160)`).
#[inline]
fn spatial_mean_head_dims(channels: usize) -> (usize, usize) {
    for d in (1..=channels.min(256)).rev() {
        if channels.is_multiple_of(d) {
            return (channels / d, d);
        }
    }
    (channels, 1)
}

/// Compute exact FP32-accumulated spatial mean `[B, C, H, W] -> [B, C]` natively on GPU via
/// `nn::Attention` with a zero query `Q` (`[B, 1, H_att, D_att]`), so `softmax(0) = 1 / (H * W)`
/// averages `V = x.view([B, C, HW]).transpose(1, 2)` with zero PCIe D2H transfers.
fn spatial_mean_nchw_via_attention(ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
    let (b, c, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?);
    let hw = h * w;
    let (h_att, d_att) = spatial_mean_head_dims(c);
    ctx.scoped_out([b, c], x.dtype(), |s, out| {
        let kv = x
            .contiguous(s)?
            .view([b, c, hw])?
            .transpose(1, 2)?
            .contiguous(s)?
            .view([b, hw, h_att, d_att])?;
        let zero_bytes = vec![0u8; b * h_att * d_att * 2];
        let q_host = Tensor::from_host_bf16(&zero_bytes, [b, 1, h_att, d_att])?;
        let mut q = s.alloc([b, 1, h_att, d_att], DType::Bf16)?;
        nn::copy_into(s, &q_host, &mut q)?;
        let attn = Attention::new(h_att, d_att);
        let mean_4d = attn.forward(
            s,
            &q,
            &kv,
            &kv,
            AttnSpec::new().with_ulysses(UlyssesMode::Disabled),
        )?;
        let mean_2d = mean_4d.view([b, c])?;
        nn::copy_into(s, &mean_2d, out)
    })
}

/// Spatial mean pool `[B, C, H, W] -> [B, C]` accumulated in FP32 (GPU-native via `nn::Attention`
/// with zero query on CUDA BF16, zero-copy-safe `H*W == 1` fast path, CPU loop otherwise).
fn spatial_mean_nchw(ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
    let (b, c, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?);
    let hw = h * w;
    if hw == 1 {
        return ctx.scoped_out([b, c], x.dtype(), |s, out| {
            let flat = x.contiguous(s)?.view([b, c])?;
            nn::copy_into(s, &flat, out)
        });
    }
    if ctx.engine().is_cuda() && x.dtype() == DType::Bf16 {
        return spatial_mean_nchw_via_attention(ctx, x);
    }
    let inv_hw = 1.0f64 / (hw as f64);
    let vals = ctx.to_host_f32(&x.contiguous(ctx)?)?;
    let mut means = Vec::with_capacity(b * c);
    for bi in 0..b {
        for ci in 0..c {
            let base = (bi * c + ci) * hw;
            let mut sum = 0.0f64;
            for &v in &vals[base..base + hw] {
                sum += f64::from(v);
            }
            means.push((sum * inv_hw) as f32);
        }
    }
    upload_f32_with_dtype(ctx, &means, [b, c], x.dtype())
}

/// Gather row `row_idx` from a `[N, C]` weight tensor and repeat to `[B, C]`.
fn gather_task_embedding_batch(
    ctx: &StepCtx,
    task_embedding: &WeightTensor,
    row_idx: usize,
    batch: usize,
    dtype: DType,
) -> strassen::Result<Tensor> {
    let c = task_embedding.shape.as_slice()[1];
    if ctx.engine().is_cuda() && task_embedding.dtype == dtype {
        let row = task_embedding.as_tensor().narrow(0, row_idx, 1)?;
        if batch == 1 {
            return row.contiguous(ctx);
        }
        let rows: Vec<&Tensor> = vec![&row; batch];
        return Tensor::cat(ctx, &rows, 0);
    }

    let table = ctx.to_host_f32(task_embedding.as_tensor())?;
    let row = &table[row_idx * c..(row_idx + 1) * c];
    let mut repeated = Vec::with_capacity(batch * c);
    for _ in 0..batch {
        repeated.extend_from_slice(row);
    }
    upload_f32_with_dtype(ctx, &repeated, [batch, c], dtype)
}

/// Pinned shared ControlNet Union modules (65 tensors on ProMax).
#[derive(Debug)]
pub struct ControlNetUnionPinned {
    pub conv_in: Conv2d,
    pub time_1: Linear,
    pub time_2: Linear,
    pub add_1: Linear,
    pub add_2: Linear,
    pub control_add_1: Linear,
    pub control_add_2: Linear,
    pub cond_embedding: ControlNetConditioningEmbedding,
    pub task_embedding: WeightTensor,
    pub transformer_layes: Vec<ResidualAttentionBlock>,
    pub spatial_ch_projs: Linear,
    pub controlnet_down_blocks: Vec<Conv2d>,
    pub controlnet_mid_block: Conv2d,
}

impl ControlNetUnionPinned {
    pub fn load(cfg: &ControlNetUnionConfig, w: &WeightLoader) -> strassen::Result<Self> {
        let [c0, c1, c2] = [
            cfg.block_out_channels[0] as usize,
            cfg.block_out_channels[1] as usize,
            cfg.block_out_channels[2] as usize,
        ];
        let te = cfg.time_embed_dim as usize;
        let add_in = cfg.add_embed_in_dim as usize;
        let ctrl_add_in = cfg.control_add_embed_in_dim();

        let t_emb = w.pp("time_embedding");
        let a_emb = w.pp("add_embedding");
        let c_emb = w.pp("control_add_embedding");
        let trans_w = w.pp("transformer_layes");

        let mut transformer_layes = Vec::with_capacity(cfg.num_trans_layer);
        for i in 0..cfg.num_trans_layer {
            transformer_layes.push(ResidualAttentionBlock::load(
                &trans_w.pp(i.to_string()),
                cfg.num_trans_channel,
                cfg.num_trans_head,
            )?);
        }

        let down_z = w.pp("controlnet_down_blocks");
        let down_channels = [c0, c0, c0, c0, c1, c1, c1, c2, c2];
        let mut controlnet_down_blocks = Vec::with_capacity(CONTROLNET_UNION_NUM_DOWN_RESIDUALS);
        for (i, &ch) in down_channels.iter().enumerate() {
            controlnet_down_blocks.push(down_z.conv2d(
                &i.to_string(),
                Conv2dConfig::new(ch, ch, (1, 1)),
            )?);
        }

        Ok(Self {
            conv_in: w.conv2d(
                "conv_in",
                Conv2dConfig::new(cfg.in_channels as usize, c0, (3, 3)).with_padding((1, 1)),
            )?,
            time_1: t_emb.linear_bias_no_quant("linear_1", c0, te)?,
            time_2: t_emb.linear_bias_no_quant("linear_2", te, te)?,
            add_1: a_emb.linear_bias_no_quant("linear_1", add_in, te)?,
            add_2: a_emb.linear_bias_no_quant("linear_2", te, te)?,
            control_add_1: c_emb.linear_bias_no_quant("linear_1", ctrl_add_in, te)?,
            control_add_2: c_emb.linear_bias_no_quant("linear_2", te, te)?,
            cond_embedding: ControlNetConditioningEmbedding::load(
                &w.pp("controlnet_cond_embedding"),
                cfg.conditioning_channels as usize,
                c0,
                &cfg.conditioning_embedding_out_channels,
            )?,
            task_embedding: w.tensor(
                "task_embedding",
                [cfg.num_control_type, cfg.num_trans_channel],
            )?,
            transformer_layes,
            spatial_ch_projs: w.linear_bias_no_quant(
                "spatial_ch_projs",
                cfg.num_trans_channel,
                cfg.num_proj_channel,
            )?,
            controlnet_down_blocks,
            controlnet_mid_block: w.conv2d(
                "controlnet_mid_block",
                Conv2dConfig::new(c2, c2, (1, 1)),
            )?,
        })
    }
}

/// Sequential streamed stages of `ControlNetUnionModel` (`down_blocks.0..2` + `mid_block`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ControlNetStageKind {
    Down0Conv,
    Down1Stage0,
    Down1Stage1,
    Down2Stage0,
    Down2Stage1,
    MidBlock,
}

impl ControlNetStageKind {
    pub const ALL: [Self; 6] = [
        Self::Down0Conv,
        Self::Down1Stage0,
        Self::Down1Stage1,
        Self::Down2Stage0,
        Self::Down2Stage1,
        Self::MidBlock,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Down0Conv => "controlnet_down_blocks.0",
            Self::Down1Stage0 => "controlnet_down_blocks.1.stage0",
            Self::Down1Stage1 => "controlnet_down_blocks.1.stage1",
            Self::Down2Stage0 => "controlnet_down_blocks.2.stage0",
            Self::Down2Stage1 => "controlnet_down_blocks.2.stage1",
            Self::MidBlock => "controlnet_mid_block",
        }
    }
}

/// One streamed stage inside [`ControlNetUnionModel`], reusing SDXL UNet's exact block definitions.
#[derive(Debug)]
pub enum ControlNetStage {
    Down0(Box<DownBlock2D>),
    CrossDown(Box<CrossAttnDownBlock2D>),
    Mid(Box<UNetMidBlock2DCrossAttn>),
}

impl ControlNetStage {
    fn load(
        kind: ControlNetStageKind,
        cfg: &ControlNetUnionConfig,
        w: &WeightLoader,
    ) -> strassen::Result<Self> {
        let [c0, c1, c2] = [
            cfg.block_out_channels[0] as usize,
            cfg.block_out_channels[1] as usize,
            cfg.block_out_channels[2] as usize,
        ];
        let te = cfg.time_embed_dim as usize;
        let cross = cfg.cross_attention_dim as usize;
        let (l1, l2, lmid) = (
            cfg.transformer_layers_per_block[1],
            cfg.transformer_layers_per_block[2],
            cfg.mid_block_transformer_layers,
        );
        let (g, hd) = (cfg.norm_num_groups, cfg.head_dim as usize);
        let ds = |p: &str, c: usize| {
            w.pp(p).conv2d(
                "conv",
                Conv2dConfig::new(c, c, (3, 3))
                    .with_stride((2, 2))
                    .with_padding((1, 1)),
            )
        };

        Ok(match kind {
            ControlNetStageKind::Down0Conv => Self::Down0(Box::new(DownBlock2D {
                res0: crate::ResnetBlock2D::load(&w.pp("down_blocks.0.resnets.0"), c0, c0, te, g)?,
                res1: crate::ResnetBlock2D::load(&w.pp("down_blocks.0.resnets.1"), c0, c0, te, g)?,
                downsample: ds("down_blocks.0.downsamplers.0", c0)?,
            })),
            ControlNetStageKind::Down1Stage0 => Self::CrossDown(Box::new(CrossAttnDownBlock2D {
                resnet: crate::ResnetBlock2D::load(
                    &w.pp("down_blocks.1.resnets.0"),
                    c0,
                    c1,
                    te,
                    g,
                )?,
                attn: Transformer2DModel::load(
                    &w.pp("down_blocks.1.attentions.0"),
                    c1,
                    cross,
                    l1,
                    g,
                    hd,
                )?,
                downsample: None,
                skip_out: 4,
                down_skip_out: None,
            })),
            ControlNetStageKind::Down1Stage1 => Self::CrossDown(Box::new(CrossAttnDownBlock2D {
                resnet: crate::ResnetBlock2D::load(
                    &w.pp("down_blocks.1.resnets.1"),
                    c1,
                    c1,
                    te,
                    g,
                )?,
                attn: Transformer2DModel::load(
                    &w.pp("down_blocks.1.attentions.1"),
                    c1,
                    cross,
                    l1,
                    g,
                    hd,
                )?,
                downsample: Some(ds("down_blocks.1.downsamplers.0", c1)?),
                skip_out: 5,
                down_skip_out: Some(6),
            })),
            ControlNetStageKind::Down2Stage0 => Self::CrossDown(Box::new(CrossAttnDownBlock2D {
                resnet: crate::ResnetBlock2D::load(
                    &w.pp("down_blocks.2.resnets.0"),
                    c1,
                    c2,
                    te,
                    g,
                )?,
                attn: Transformer2DModel::load(
                    &w.pp("down_blocks.2.attentions.0"),
                    c2,
                    cross,
                    l2,
                    g,
                    hd,
                )?,
                downsample: None,
                skip_out: 7,
                down_skip_out: None,
            })),
            ControlNetStageKind::Down2Stage1 => Self::CrossDown(Box::new(CrossAttnDownBlock2D {
                resnet: crate::ResnetBlock2D::load(
                    &w.pp("down_blocks.2.resnets.1"),
                    c2,
                    c2,
                    te,
                    g,
                )?,
                attn: Transformer2DModel::load(
                    &w.pp("down_blocks.2.attentions.1"),
                    c2,
                    cross,
                    l2,
                    g,
                    hd,
                )?,
                downsample: None,
                skip_out: 8,
                down_skip_out: None,
            })),
            ControlNetStageKind::MidBlock => Self::Mid(Box::new(UNetMidBlock2DCrossAttn {
                res0: crate::ResnetBlock2D::load(&w.pp("mid_block.resnets.0"), c2, c2, te, g)?,
                attn: Transformer2DModel::load(
                    &w.pp("mid_block.attentions.0"),
                    c2,
                    cross,
                    lmid,
                    g,
                    hd,
                )?,
                res1: crate::ResnetBlock2D::load(&w.pp("mid_block.resnets.1"), c2, c2, te, g)?,
            })),
        })
    }
}

// ============================================================================
// Executable ControlNetUnionModel (CPU & CUDA, Pure Strassen v1)
// ============================================================================

/// Executable SDXL xinsir `ControlNetUnionModel` ProMax on `strassen::v1`.
#[derive(Debug)]
pub struct ControlNetUnionModel {
    pub config: ControlNetUnionConfig,
    pub pinned: PinnedModule<ControlNetUnionPinned>,
    pub stages: StreamedBlocks<ControlNetStage>,
    pub manifest: WeightManifest,
}

impl ControlNetUnionModel {
    /// Load `ControlNetUnionModel` from any `strassen::v1::weights::WeightLoader` (manifest dry-run,
    /// synthetic, host-map, or live checkpoint).
    pub fn load(config: ControlNetUnionConfig, w: &WeightLoader) -> strassen::Result<Self> {
        config
            .validate()
            .map_err(|e| strassen::Error::Config(e.to_string()))?;
        let pinned =
            w.pinned_group("controlnet_pinned_shared", |g| ControlNetUnionPinned::load(&config, g))?;
        let stages = w.streamed_blocks(
            ControlNetStageKind::ALL.len(),
            |i| ControlNetStageKind::ALL[i].name().to_owned(),
            |i, loader| ControlNetStage::load(ControlNetStageKind::ALL[i], &config, loader),
        )?;
        let manifest = w.finish_manifest();
        Ok(Self {
            config,
            pinned,
            stages,
            manifest,
        })
    }

    /// Single-source-of-truth manifest derived directly from [`Self::load`] without allocating
    /// weights or touching disk/GPU.
    pub fn weight_manifest(config: &ControlNetUnionConfig) -> WeightManifest {
        let loader = WeightLoader::manifest();
        Self::load(config.clone(), &loader)
            .expect("valid ControlNetUnionConfig manifest dry-run")
            .manifest
    }

    /// Expected safetensors entries for `config`.
    pub fn expected_tensors_for(config: &ControlNetUnionConfig) -> Vec<ExpectedTensor> {
        Self::weight_manifest(config).to_expected_tensors()
    }

    /// Manifest captured when this model was loaded.
    #[inline]
    pub fn manifest(&self) -> &WeightManifest {
        &self.manifest
    }

    /// Expected safetensors entries for this loaded model.
    pub fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        self.manifest.to_expected_tensors()
    }

    /// Execute one ControlNet Union forward pass producing 9 down-block residuals + 1 mid-block
    /// residual (scaled by per-control strength and matching `sample`'s CFG batch size).
    ///
    /// - `sample`: `[B, in_channels, h0, w0]` scaled noisy latent (`B = 1` or `2` for CFG).
    /// - `timestep`: diffusion timestep scalar.
    /// - `prompt_embeds`: `[B * text_tokens, cross_attention_dim]` or `[B, text_tokens, cross_attention_dim]`.
    /// - `add_emb_in`: `[B, add_embed_in_dim]` packed SDXL `[pooled_text_embeds, time_ids_sin]`.
    /// - `conditions`: one or more [`ControlNetCondition`] inputs (each `[1, 3, H, W]` or `[B, 3, H, W]` in `[0, 1]`).
    pub fn forward(
        &mut self,
        ctx: &mut StepCtx,
        sample: &Tensor,
        timestep: f64,
        prompt_embeds: &Tensor,
        add_emb_in: &Tensor,
        conditions: &[ControlNetCondition],
    ) -> strassen::Result<ControlNetResiduals> {
        self.forward_with_options(
            ctx,
            sample,
            timestep,
            prompt_embeds,
            add_emb_in,
            conditions,
            false,
            false,
        )
    }

    /// Full Diffusers-parity forward pass exposing `guess_mode` and `from_multi`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_options(
        &mut self,
        ctx: &mut StepCtx,
        sample: &Tensor,
        timestep: f64,
        prompt_embeds: &Tensor,
        add_emb_in: &Tensor,
        conditions: &[ControlNetCondition],
        guess_mode: bool,
        from_multi: bool,
    ) -> strassen::Result<ControlNetResiduals> {
        sample.validate_live()?;
        prompt_embeds.validate_live()?;
        add_emb_in.validate_live()?;
        if sample.ndim() != 4 {
            return Err(strassen::Error::Config(format!(
                "ControlNetUnionModel sample must be 4D [B, C, H, W], got {:?}",
                sample.shape()
            )));
        }
        let (b, in_c, h0, w0) = (sample.dim(0)?, sample.dim(1)?, sample.dim(2)?, sample.dim(3)?);
        if b == 0 || in_c != self.config.in_channels as usize {
            return Err(strassen::Error::Config(format!(
                "ControlNetUnionModel sample shape {:?} incompatible with in_channels={}",
                sample.shape(),
                self.config.in_channels
            )));
        }
        if add_emb_in.ndim() != 2
            || add_emb_in.dim(0)? != b
            || add_emb_in.dim(1)? != self.config.add_embed_in_dim as usize
        {
            return Err(strassen::Error::Config(format!(
                "ControlNetUnionModel add_emb_in shape {:?} != expected [{b}, {}]",
                add_emb_in.shape(),
                self.config.add_embed_in_dim
            )));
        }
        let cross_dim = self.config.cross_attention_dim as usize;
        let (prompt_2d, text_tokens) = match prompt_embeds.ndim() {
            2 => {
                let rows = prompt_embeds.dim(0)?;
                let d = prompt_embeds.dim(1)?;
                if d != cross_dim || rows == 0 || !rows.is_multiple_of(b) {
                    return Err(strassen::Error::Config(format!(
                        "ControlNetUnionModel prompt_embeds shape {:?} incompatible with batch={b}, cross_dim={cross_dim}",
                        prompt_embeds.shape()
                    )));
                }
                (prompt_embeds.clone(), rows / b)
            }
            3 => {
                let (pb, tt, d) = (
                    prompt_embeds.dim(0)?,
                    prompt_embeds.dim(1)?,
                    prompt_embeds.dim(2)?,
                );
                if pb != b || tt == 0 || d != cross_dim {
                    return Err(strassen::Error::Config(format!(
                        "ControlNetUnionModel prompt_embeds shape {:?} incompatible with batch={b}, cross_dim={cross_dim}",
                        prompt_embeds.shape()
                    )));
                }
                (prompt_embeds.view([b * tt, d])?, tt)
            }
            _ => {
                return Err(strassen::Error::Config(format!(
                    "ControlNetUnionModel prompt_embeds must be 2D or 3D, got {:?}",
                    prompt_embeds.shape()
                )));
            }
        };

        if conditions.is_empty() {
            return Err(strassen::Error::Config(
                "ControlNetUnionModel::forward requires at least one ControlNetCondition".into(),
            ));
        }

        let mut modes = Vec::with_capacity(conditions.len());
        for (i, cond) in conditions.iter().enumerate() {
            cond.image.validate_live()?;
            if !cond.conditioning_scale.is_finite() {
                return Err(strassen::Error::Config(format!(
                    "ControlNetCondition[{i}] conditioning_scale must be finite, got {}",
                    cond.conditioning_scale
                )));
            }
            if cond.image.ndim() != 4 || cond.image.dim(1)? != self.config.conditioning_channels as usize {
                return Err(strassen::Error::Config(format!(
                    "ControlNetCondition[{i}] image shape {:?} must be [1|B, {}, H, W]",
                    cond.image.shape(),
                    self.config.conditioning_channels
                )));
            }
            let cb = cond.image.dim(0)?;
            if cb != 1 && cb != b {
                return Err(strassen::Error::Config(format!(
                    "ControlNetCondition[{i}] batch {cb} must be 1 or match sample batch {b}"
                )));
            }
            modes.push(cond.mode);
        }
        let control_type = build_control_type_vector(&modes, self.config.num_control_type)
            .map_err(|e| strassen::Error::Config(e.to_string()))?;

        let [c0, c1, c2] = [
            self.config.block_out_channels[0] as usize,
            self.config.block_out_channels[1] as usize,
            self.config.block_out_channels[2] as usize,
        ];
        let (h1, w1) = ((h0 / 2).max(1), (w0 / 2).max(1));
        let (h2, w2) = ((h1 / 2).max(1), (w1 / 2).max(1));
        let dtype = sample.dtype();

        // Allocate the 9 down-block + 1 mid-block output residual tensors in the caller's scope;
        // every intermediate activation lives inside nested scopes and is reclaimed per block.
        let down_shapes = [
            [b, c0, h0, w0],
            [b, c0, h0, w0],
            [b, c0, h0, w0],
            [b, c0, h1, w1],
            [b, c1, h1, w1],
            [b, c1, h1, w1],
            [b, c1, h2, w2],
            [b, c2, h2, w2],
            [b, c2, h2, w2],
        ];
        let mut down_res = Vec::with_capacity(CONTROLNET_UNION_NUM_DOWN_RESIDUALS);
        for sh in down_shapes {
            down_res.push(ctx.alloc(sh, dtype)?.with_layout(Layout::Nchw));
        }
        let mut mid_res = ctx.alloc([b, c2, h2, w2], dtype)?.with_layout(Layout::Nchw);

        let te = self.config.time_embed_dim as usize;
        let ctrl_add_in = self.config.control_add_embed_in_dim();
        let multi_prescale = !from_multi && conditions.len() > 1;
        let max_spatial = (c0 * h0 * w0)
            .max(c1 * h1 * w1)
            .max(c2 * h2 * w2);

        let pinned = &self.pinned;
        let stages = &mut self.stages;

        ctx.scope_mut(|s| {
            // 1. Ping-pong spatial buffers (reclaimed when outer `ctx.scope_mut` exits).
            let cur_a = s.alloc([b * max_spatial], dtype)?;
            let cur_b = s.alloc([b * max_spatial], dtype)?;

            // 2. Pinned prefix: timestep + add_embedding + control_add_embedding -> emb_silu,
            //    plus conv_in + controlnet_cond_embedding + task_embedding + transformer_layes
            //    multi-control spatial attention fusion -> cur_a + down_res[0].
            let emb_silu = pinned.with_pinned(s, |p| {
                let emb_silu = s.scoped_out([b, te], dtype, |s2, out| {
                    let single_t = sdxl_sinusoidal_embedding_bf16(timestep, c0);
                    let mut batch_t = Vec::with_capacity(single_t.len() * b);
                    for _ in 0..b {
                        batch_t.extend_from_slice(&single_t);
                    }
                    let t_host = Tensor::from_host_bf16(&batch_t, [b, c0])?;
                    let mut t_sin = s2.alloc([b, c0], DType::Bf16)?;
                    nn::copy_into(s2, &t_host, &mut t_sin)?;
                    let t_sin_t = if dtype == DType::Bf16 {
                        t_sin
                    } else {
                        t_sin.to_dtype(s2, dtype)?
                    };

                    let ctrl_bytes = encode_control_type_embedding_bf16(
                        &control_type,
                        self.config.addition_time_embed_dim,
                        b,
                    );
                    let ctrl_host = Tensor::from_host_bf16(&ctrl_bytes, [b, ctrl_add_in])?;
                    let mut ctrl_in = s2.alloc([b, ctrl_add_in], DType::Bf16)?;
                    nn::copy_into(s2, &ctrl_host, &mut ctrl_in)?;
                    let ctrl_in_t = if dtype == DType::Bf16 {
                        ctrl_in
                    } else {
                        ctrl_in.to_dtype(s2, dtype)?
                    };

                    let mut emb = p.time_2.forward_with_prologue(
                        s2,
                        &p.time_1.forward(s2, &t_sin_t)?,
                        LinearPrologue::Silu,
                    )?;
                    let a_emb = p.add_2.forward_with_prologue(
                        s2,
                        &p.add_1.forward(s2, add_emb_in)?,
                        LinearPrologue::Silu,
                    )?;
                    let c_emb = p.control_add_2.forward_with_prologue(
                        s2,
                        &p.control_add_1.forward(s2, &ctrl_in_t)?,
                        LinearPrologue::Silu,
                    )?;
                    nn::add_in_place(s2, &mut emb, &c_emb)?;
                    nn::add_in_place(s2, &mut emb, &a_emb)?;
                    let emb_s = nn::silu(s2, &emb)?;
                    nn::copy_into(s2, &emb_s, out)
                })?;

                s.scope(|s2| {
                    let mut sample_h = p.conv_in.forward(s2, sample)?;
                    if sample_h.shape() != [b, c0, h0, w0] {
                        return Err(strassen::Error::Config(format!(
                            "ControlNetUnion conv_in output shape {:?} != expected [{b}, {c0}, {h0}, {w0}]",
                            sample_h.shape()
                        )));
                    }

                    let mut cond_feats = Vec::with_capacity(conditions.len());
                    let mut token_inputs = Vec::with_capacity(conditions.len() + 1);

                    for cond in conditions {
                        let cond_encoded = s2
                            .scoped_out([b, c0, h0, w0], dtype, |s3, o| {
                                let cond_batch = if cond.image.dim(0)? == 1 && b > 1 {
                                    let copies: Vec<&Tensor> = vec![&cond.image; b];
                                    Tensor::cat(s3, &copies, 0)?.with_layout(Layout::Nchw)
                                } else {
                                    cond.image.clone().with_layout(Layout::Nchw)
                                };
                                let encoded = p.cond_embedding.forward(s3, &cond_batch)?;
                                if encoded.shape() != [b, c0, h0, w0] {
                                    return Err(strassen::Error::Config(format!(
                                        "controlnet_cond_embedding output shape {:?} != latent conv_in shape [{b}, {c0}, {h0}, {w0}]",
                                        encoded.shape()
                                    )));
                                }
                                nn::copy_into(s3, &encoded, o)
                            })?
                            .with_layout(Layout::Nchw);

                        let mut feat_seq = spatial_mean_nchw(s2, &cond_encoded)?;
                        let task_vec = gather_task_embedding_batch(
                            s2,
                            &p.task_embedding,
                            cond.mode.type_id(),
                            b,
                            dtype,
                        )?;
                        nn::add_in_place(s2, &mut feat_seq, &task_vec)?;

                        let mut cond_scaled = cond_encoded;
                        if multi_prescale {
                            nn::scale_in_place(s2, &mut feat_seq, cond.conditioning_scale)?;
                            nn::scale_in_place(s2, &mut cond_scaled, cond.conditioning_scale)?;
                        }
                        token_inputs.push(feat_seq.unsqueeze(1)?);
                        cond_feats.push(cond_scaled);
                    }

                    let sample_mean = spatial_mean_nchw(s2, &sample_h)?;
                    token_inputs.push(sample_mean.unsqueeze(1)?);

                    let token_refs: Vec<&Tensor> = token_inputs.iter().collect();
                    let mut x = Tensor::cat(s2, &token_refs, 1)?; // [B, K+1, C0]
                    for layer in &p.transformer_layes {
                        x = layer.forward(s2, &x)?;
                    }

                    for (idx, (mut cond_map, cond)) in
                        cond_feats.into_iter().zip(conditions.iter()).enumerate()
                    {
                        s2.scope(|s3| {
                            let tok = x.narrow(1, idx, 1)?.contiguous(s3)?.view([b, c0])?;
                            let mut alpha = p.spatial_ch_projs.forward(s3, &tok)?;
                            if multi_prescale {
                                nn::scale_in_place(s3, &mut alpha, cond.conditioning_scale)?;
                            }
                            nn::broadcast_channel_add_in_place(s3, &mut cond_map, &alpha)?;
                            nn::add_in_place(s3, &mut sample_h, &cond_map)
                        })?;
                    }

                    let mut cur0 = view_flat_nchw(&cur_a, b, c0, h0, w0)?;
                    nn::copy_into(s2, &sample_h, &mut cur0)?;

                    let z0 = p.controlnet_down_blocks[0].forward(s2, &sample_h)?;
                    nn::copy_into(s2, &z0, &mut down_res[0])
                })?;
                Ok(emb_silu)
            })?;

            // 3. Down blocks (stages 0..4) + Mid block (stage 5), projecting each skip
            //    through its 1x1 zero-conv immediately inside the stage scope!
            let io_dims: [(usize, usize, usize, usize, usize, usize); 6] = [
                (c0, h0, w0, c0, h1, w1), // 0: Down0Conv
                (c0, h1, w1, c1, h1, w1), // 1: Down1Stage0
                (c1, h1, w1, c1, h2, w2), // 2: Down1Stage1
                (c1, h2, w2, c2, h2, w2), // 3: Down2Stage0
                (c2, h2, w2, c2, h2, w2), // 4: Down2Stage1
                (c2, h2, w2, c2, h2, w2), // 5: MidBlock
            ];

            stages.for_each(s, None, |c, idx, stage| {
                let (ci, hi, wi, co, ho, wo) = io_dims[idx];
                let (src_flat, dst_flat) = if idx.is_multiple_of(2) {
                    (&cur_a, &cur_b)
                } else {
                    (&cur_b, &cur_a)
                };
                let src = view_flat_nchw(src_flat, b, ci, hi, wi)?;
                let mut dst = view_flat_nchw(dst_flat, b, co, ho, wo)?;

                pinned.with_pinned(c, |p| {
                    c.scope(|s2| {
                        let out = match stage {
                            ControlNetStage::Down0(blk) => {
                                let h = blk.res0.forward(s2, &src, &emb_silu)?;
                                let z1 = p.controlnet_down_blocks[1].forward(s2, &h)?;
                                nn::copy_into(s2, &z1, &mut down_res[1])?;

                                let h = blk.res1.forward(s2, &h, &emb_silu)?;
                                let z2 = p.controlnet_down_blocks[2].forward(s2, &h)?;
                                nn::copy_into(s2, &z2, &mut down_res[2])?;

                                let d = blk.downsample.forward(s2, &h)?;
                                let z3 = p.controlnet_down_blocks[3].forward(s2, &d)?;
                                nn::copy_into(s2, &z3, &mut down_res[3])?;
                                d
                            }
                            ControlNetStage::CrossDown(blk) => {
                                let h = blk.resnet.forward(s2, &src, &emb_silu)?;
                                let h = blk.attn.forward(s2, &h, &prompt_2d, text_tokens)?;
                                let z_skip =
                                    p.controlnet_down_blocks[blk.skip_out].forward(s2, &h)?;
                                nn::copy_into(s2, &z_skip, &mut down_res[blk.skip_out])?;

                                if let (Some(ds), Some(dskip)) =
                                    (&blk.downsample, blk.down_skip_out)
                                {
                                    let d = ds.forward(s2, &h)?;
                                    let z_ds = p.controlnet_down_blocks[dskip].forward(s2, &d)?;
                                    nn::copy_into(s2, &z_ds, &mut down_res[dskip])?;
                                    d
                                } else {
                                    h
                                }
                            }
                            ControlNetStage::Mid(blk) => {
                                let h = blk.res0.forward(s2, &src, &emb_silu)?;
                                let h = blk.attn.forward(s2, &h, &prompt_2d, text_tokens)?;
                                let h = blk.res1.forward(s2, &h, &emb_silu)?;
                                let z_mid = p.controlnet_mid_block.forward(s2, &h)?;
                                nn::copy_into(s2, &z_mid, &mut mid_res)?;
                                h
                            }
                        };
                        nn::copy_into(s2, &out, &mut dst)
                    })
                })
            })
        })?;

        // 4. Residual scaling (exact Diffusers `ControlNetUnionModel.forward` step 6).
        if guess_mode {
            let total = CONTROLNET_UNION_NUM_DOWN_RESIDUALS + 1;
            let base_scale = if from_multi || conditions.len() == 1 {
                conditions[0].conditioning_scale
            } else {
                1.0
            };
            for (i, res) in down_res.iter_mut().enumerate() {
                let s_val = (10.0f64.powf(-1.0 + (i as f64) / ((total - 1) as f64)) as f32)
                    * base_scale;
                nn::scale_in_place(ctx, res, s_val)?;
            }
            let mid_scale = base_scale; // 10^0 = 1.0
            nn::scale_in_place(ctx, &mut mid_res, mid_scale)?;
        } else if from_multi || conditions.len() == 1 {
            let scale = conditions[0].conditioning_scale;
            for res in &mut down_res {
                nn::scale_in_place(ctx, res, scale)?;
            }
            nn::scale_in_place(ctx, &mut mid_res, scale)?;
        }

        Ok(ControlNetResiduals {
            down_block_res_samples: down_res,
            mid_block_res_sample: mid_res,
        })
    }
}

fn view_flat_nchw(
    buf: &Tensor,
    b: usize,
    c: usize,
    h: usize,
    w: usize,
) -> strassen::Result<Tensor> {
    Ok(buf
        .narrow(0, 0, b * c * h * w)?
        .view([b, c, h, w])?
        .with_layout(Layout::Nchw))
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use strassen::engine::Engine;
    use strassen::kernels::{QuantLane, SmArch};
    use strassen::models::DitArchitecture;
    use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Location, Tensor as TfTensor};

    use super::*;
    use crate::{SdxlStepState, SdxlUnet, deterministic_f32_vec};

    fn mini_controlnet_config() -> ControlNetUnionConfig {
        ControlNetUnionConfig {
            in_channels: 4,
            conditioning_channels: 3,
            conditioning_embedding_out_channels: vec![4, 8], // 2x downsample: 8x8 -> 4x4
            block_out_channels: [4, 8, 16],
            transformer_layers_per_block: [0, 1, 1],
            mid_block_transformer_layers: 1,
            head_dim: 4,
            cross_attention_dim: 8,
            time_embed_dim: 8,
            add_embed_in_dim: 20,
            addition_time_embed_dim: 2,
            layers_per_block: 2,
            norm_num_groups: 2,
            num_control_type: CONTROLNET_UNION_NUM_TYPES,
            num_trans_channel: 4,
            num_trans_head: 2,
            num_trans_layer: 1,
            num_proj_channel: 4,
        }
    }

    fn mini_unet_config() -> SdxlConfig {
        SdxlConfig {
            in_channels: 4,
            out_channels: 4,
            block_out_channels: [4, 8, 16],
            transformer_layers_per_block: [0, 1, 1],
            mid_block_transformer_layers: 1,
            head_dim: 4,
            cross_attention_dim: 8,
            time_embed_dim: 8,
            add_embed_in_dim: 20,
            addition_time_embed_dim: 2,
            layers_per_block: 2,
            norm_num_groups: 2,
        }
    }

    #[test]
    fn controlnet_union_mode_ids_and_8hot_vectors_are_exact() {
        assert_eq!(ControlNetUnionMode::Pose.type_id(), 0);
        assert_eq!(ControlNetUnionMode::Depth.type_id(), 1);
        assert_eq!(ControlNetUnionMode::Sketch.type_id(), 2);
        assert_eq!(ControlNetUnionMode::Lineart.type_id(), 3);
        assert_eq!(ControlNetUnionMode::Canny.type_id(), 3);
        assert_eq!(ControlNetUnionMode::Inpaint.type_id(), 7);

        // Parse round-trip
        for mode in ControlNetUnionMode::ALL {
            assert_eq!(ControlNetUnionMode::parse(mode.name()).unwrap(), mode);
            assert!(mode.is_supported_by(CONTROLNET_UNION_NUM_TYPES));
        }
        assert!(!ControlNetUnionMode::Inpaint.is_supported_by(CONTROLNET_UNION_BASE_NUM_TYPES));
        assert!(ControlNetUnionMode::Pose.is_supported_by(CONTROLNET_UNION_BASE_NUM_TYPES));
        assert!(ControlNetUnionMode::parse("unknown_mode").is_err());

        // Single-control 8-hot vectors
        let pose = build_control_type_vector(&[ControlNetUnionMode::Pose], 8).unwrap();
        assert_eq!(pose, vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);

        let inpaint = build_control_type_vector(&[ControlNetUnionMode::Inpaint], 8).unwrap();
        assert_eq!(inpaint, vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);

        // Multi-control 8-hot combination (pose + depth + canny + inpaint)
        let multi = build_control_type_vector(
            &[
                ControlNetUnionMode::Pose,
                ControlNetUnionMode::Depth,
                ControlNetUnionMode::Canny,
                ControlNetUnionMode::Lineart,
                ControlNetUnionMode::Inpaint,
            ],
            8,
        )
        .unwrap();
        assert_eq!(multi, vec![1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);

        // Inpaint rejected on 6-mode base checkpoint
        assert!(build_control_type_vector(&[ControlNetUnionMode::Inpaint], 6).is_err());

        // Sinusoidal control_type projection size: batch * num_types * addition_time_embed_dim * 2 bytes
        let encoded = encode_control_type_embedding_bf16(&multi, 256, 2);
        assert_eq!(encoded.len(), 2 * 8 * 256 * 2);
    }

    #[test]
    fn control_image_preprocessing_bicubic_and_inpaint_alpha_zeroing() {
        // 2x2 solid RGB image resized bicubically to 4x4 stays constant in [0, 1].
        let rgb = vec![
            255u8, 128, 0, 255, 128, 0, //
            255, 128, 0, 255, 128, 0,
        ];
        let chw = preprocess_control_rgb_u8(&rgb, 2, 2, 4, 4).unwrap();
        assert_eq!(chw.len(), 3 * 4 * 4);
        for i in 0..16 {
            assert!((chw[i] - 1.0).abs() < 1e-5);
            assert!((chw[16 + i] - 128.0 / 255.0).abs() < 1e-5);
            assert!(chw[32 + i].abs() < 1e-5);
        }

        // Inpaint RGBA: left half opaque (alpha=255), right half transparent (alpha=0).
        // Exact size copy: transparent pixels MUST have RGB zeroed and redraw_mask == 1.0.
        let rgba = vec![
            200u8, 100, 50, 255, 200, 100, 50, 0, // row 0
            200, 100, 50, 200, 200, 100, 50, 100, // row 1 (alpha 200/255 >= 0.5, 100/255 < 0.5)
        ];
        let (ctrl_rgb, redraw) = preprocess_control_inpaint_rgba_u8(&rgba, 2, 2, 2, 2).unwrap();
        assert_eq!(redraw, vec![0.0, 1.0, 0.0, 1.0]);
        // Pixel 0 & 2 kept, pixel 1 & 3 zeroed across all 3 channels
        assert!((ctrl_rgb[0] - 200.0 / 255.0).abs() < 1e-5);
        assert_eq!(ctrl_rgb[1], 0.0);
        assert!((ctrl_rgb[2] - 200.0 / 255.0).abs() < 1e-5);
        assert_eq!(ctrl_rgb[3], 0.0);
        assert_eq!(ctrl_rgb[4 + 1], 0.0);
        assert_eq!(ctrl_rgb[8 + 3], 0.0);
    }

    #[test]
    fn promax_manifest_matches_xinsir_controlnet_union_sdxl_promax_exact_keys_and_shapes() {
        let cfg = ControlNetUnionConfig::promax_1_0();
        let expected = ControlNetUnionModel::expected_tensors_for(&cfg);
        assert_eq!(expected.len(), CONTROLNET_UNION_PROMAX_TENSOR_COUNT);

        let mut map = BTreeMap::new();
        for t in &expected {
            assert!(
                map.insert(t.key.clone(), t.shape.clone()).is_none(),
                "duplicate key: {}",
                t.key
            );
        }
        assert_eq!(map.len(), 863);

        // Exact ProMax-specific key/shape checks matching `diffusion_pytorch_model_promax.safetensors`
        let required_shapes: &[(&str, &[u64])] = &[
            ("conv_in.weight", &[320, 4, 3, 3]),
            ("conv_in.bias", &[320]),
            ("time_embedding.linear_1.weight", &[1280, 320]),
            ("time_embedding.linear_2.weight", &[1280, 1280]),
            ("add_embedding.linear_1.weight", &[1280, 2816]),
            ("add_embedding.linear_2.weight", &[1280, 1280]),
            ("control_add_embedding.linear_1.weight", &[1280, 2048]),
            ("control_add_embedding.linear_2.weight", &[1280, 1280]),
            ("task_embedding", &[8, 320]),
            ("spatial_ch_projs.weight", &[320, 320]),
            ("spatial_ch_projs.bias", &[320]),
            ("transformer_layes.0.ln_1.weight", &[320]),
            ("transformer_layes.0.ln_1.bias", &[320]),
            ("transformer_layes.0.attn.in_proj_weight", &[960, 320]),
            ("transformer_layes.0.attn.in_proj_bias", &[960]),
            ("transformer_layes.0.attn.out_proj.weight", &[320, 320]),
            ("transformer_layes.0.attn.out_proj.bias", &[320]),
            ("transformer_layes.0.ln_2.weight", &[320]),
            ("transformer_layes.0.ln_2.bias", &[320]),
            ("transformer_layes.0.mlp.c_fc.weight", &[1280, 320]),
            ("transformer_layes.0.mlp.c_fc.bias", &[1280]),
            ("transformer_layes.0.mlp.c_proj.weight", &[320, 1280]),
            ("transformer_layes.0.mlp.c_proj.bias", &[320]),
            ("controlnet_cond_embedding.conv_in.weight", &[16, 3, 3, 3]),
            ("controlnet_cond_embedding.blocks.0.weight", &[16, 16, 3, 3]),
            ("controlnet_cond_embedding.blocks.1.weight", &[32, 16, 3, 3]),
            ("controlnet_cond_embedding.blocks.2.weight", &[32, 32, 3, 3]),
            ("controlnet_cond_embedding.blocks.3.weight", &[96, 32, 3, 3]),
            ("controlnet_cond_embedding.blocks.4.weight", &[96, 96, 3, 3]),
            ("controlnet_cond_embedding.blocks.5.weight", &[256, 96, 3, 3]),
            ("controlnet_cond_embedding.conv_out.weight", &[320, 256, 3, 3]),
            ("controlnet_down_blocks.0.weight", &[320, 320, 1, 1]),
            ("controlnet_down_blocks.3.weight", &[320, 320, 1, 1]),
            ("controlnet_down_blocks.4.weight", &[640, 640, 1, 1]),
            ("controlnet_down_blocks.6.weight", &[640, 640, 1, 1]),
            ("controlnet_down_blocks.7.weight", &[1280, 1280, 1, 1]),
            ("controlnet_down_blocks.8.weight", &[1280, 1280, 1, 1]),
            ("controlnet_mid_block.weight", &[1280, 1280, 1, 1]),
            ("controlnet_mid_block.bias", &[1280]),
        ];
        for &(key, shape) in required_shapes {
            assert_eq!(
                map.get(key).map(Vec::as_slice),
                Some(shape),
                "mismatch for key {key}"
            );
        }

        // Verify all 798 down_blocks + mid_block keys biject 100% with SDXL UNet's down_blocks + mid_block
        let unet_down_mid: BTreeMap<String, Vec<u64>> = crate::SdxlModel::base_1_0()
            .expected_tensors()
            .into_iter()
            .filter(|t| t.key.starts_with("down_blocks.") || t.key.starts_with("mid_block."))
            .map(|t| (t.key, t.shape))
            .collect();
        let cn_down_mid: BTreeMap<String, Vec<u64>> = map
            .iter()
            .filter(|(k, _)| k.starts_with("down_blocks.") || k.starts_with("mid_block."))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        assert_eq!(cn_down_mid.len(), 798);
        assert_eq!(cn_down_mid, unet_down_mid);

        // Verify Component inference round-trips ProMax config
        let comp = Component {
            name: "model".into(),
            class: ClassRef::new("diffusers", "0.36.0", "ControlNetUnionModel"),
            config: Config::new(),
            tensors: expected
                .into_iter()
                .map(|t| TfTensor {
                    key: t.key,
                    dtype: Dtype::F16,
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length: Dtype::F16.byte_len(&t.shape).unwrap_or(0),
                    }),
                    shape: t.shape,
                })
                .collect(),
            assets: BTreeMap::new(),
            config_file: None,
        };
        assert!(looks_like_sdxl_controlnet_union(&comp));
        assert_eq!(
            ControlNetUnionConfig::from_component(&comp).unwrap(),
            ControlNetUnionConfig::promax_1_0()
        );

        // Tiny config manifest dry-run also succeeds with unique keys
        let tiny_manifest = ControlNetUnionModel::weight_manifest(&mini_controlnet_config());
        assert_eq!(tiny_manifest.groups.len(), 7); // pinned_shared + 6 streamed stages
        assert!(tiny_manifest.weights.len() > 80);
    }

    #[test]
    fn tiny_controlnet_union_forward_and_unet_residual_injection_invariants() {
        let cn_cfg = mini_controlnet_config();
        let unet_cfg = mini_unet_config();
        let batch = 2usize; // CFG batch=2
        let (h0, w0) = (4usize, 4usize);
        let (img_h, img_w) = (8usize, 8usize);
        let text_tokens = 3usize;
        let timestep = 500.0;

        let engine = Engine::cpu(SmArch::Sm89);
        let unet_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 101);
        let mut unet = SdxlUnet::load(unet_cfg.clone(), &unet_loader).unwrap();

        // Co-resident ControlNetUnionModel on the SAME Engine as SdxlUnet (verifies zero group-name collision!)
        let cn_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 202);
        let mut cn = ControlNetUnionModel::load(cn_cfg.clone(), &cn_loader).unwrap();

        let mut ctx = StepCtx::with_engine(engine, 512 * 1024).unwrap();
        let mut state = SdxlStepState::allocate(&ctx, &unet_cfg, batch, h0, w0, text_tokens).unwrap();

        let prompt_f32 = deterministic_f32_vec(11, batch * text_tokens * 8, 0.15);
        let add_f32 = deterministic_f32_vec(12, batch * 20, 0.15);
        let sample_single = deterministic_f32_vec(13, 4 * h0 * w0, 0.35);
        let mut sample_batch = Vec::with_capacity(sample_single.len() * batch);
        for _ in 0..batch {
            sample_batch.extend_from_slice(&sample_single);
        }
        let cond_img_a = deterministic_f32_vec(14, 3 * img_h * img_w, 0.4)
            .into_iter()
            .map(|v| (v + 0.5).clamp(0.0, 1.0))
            .collect::<Vec<_>>();
        let cond_img_b = deterministic_f32_vec(15, 3 * img_h * img_w, 0.4)
            .into_iter()
            .map(|v| (v + 0.5).clamp(0.0, 1.0))
            .collect::<Vec<_>>();

        ctx.upload_f32_as_bf16_into(&mut state.prompt_embeds, &prompt_f32)
            .unwrap();
        ctx.upload_f32_as_bf16_into(&mut state.add_emb_in, &add_f32)
            .unwrap();

        // 1. Baseline `SdxlUnet::forward` vs `SdxlUnet::forward_with_controlnet(..., None)` — bit-exact!
        ctx.begin_step();
        let sample_t = ctx
            .from_host_f32_as_bf16(&sample_batch, [batch, 4, h0, w0])
            .unwrap()
            .with_layout(Layout::Nchw);
        let out_fwd = unet
            .forward(&mut ctx, &mut state, None, &sample_t, timestep)
            .unwrap();
        let out_fwd_bytes = ctx.to_host_bytes(&out_fwd).unwrap();
        let out_fwd_f32 = ctx.to_host_f32(&out_fwd).unwrap();

        let out_none = unet
            .forward_with_controlnet(&mut ctx, &mut state, None, &sample_t, timestep, None)
            .unwrap();
        let out_none_bytes = ctx.to_host_bytes(&out_none).unwrap();
        assert_eq!(
            out_fwd_bytes, out_none_bytes,
            "forward_with_controlnet(None) must be bit-exact with SdxlUnet::forward"
        );

        // 2. Zero-initialized zero-convs == `None` residuals bit-exact!
        //    Uses its own Engine so zero-conv overrides stay isolated from `cn`.
        {
            let zero_engine = Engine::cpu(SmArch::Sm89);
            let mut zero_unet = SdxlUnet::load(
                unet_cfg.clone(),
                &WeightLoader::synthetic_on(Arc::clone(&zero_engine), QuantLane::Bf16, 101),
            )
            .unwrap();
            let mut zero_overrides = BTreeMap::new();
            for w in &ControlNetUnionModel::weight_manifest(&cn_cfg).weights {
                if w.key.starts_with("controlnet_down_blocks.")
                    || w.key.starts_with("controlnet_mid_block.")
                {
                    zero_overrides.insert(w.key.clone(), vec![0u8; w.logical_bytes as usize]);
                }
            }
            assert_eq!(zero_overrides.len(), 20); // 10 zero-convs * (weight + bias)
            let zero_cn_loader = WeightLoader::from_host_bytes_map_on_engine(
                Arc::clone(&zero_engine),
                zero_overrides,
                202,
            );
            let mut zero_cn =
                ControlNetUnionModel::load(cn_cfg.clone(), &zero_cn_loader).unwrap();

            let mut z_ctx = StepCtx::with_engine(zero_engine, 512 * 1024).unwrap();
            let mut z_state =
                SdxlStepState::allocate(&z_ctx, &unet_cfg, batch, h0, w0, text_tokens).unwrap();
            z_ctx
                .upload_f32_as_bf16_into(&mut z_state.prompt_embeds, &prompt_f32)
                .unwrap();
            z_ctx
                .upload_f32_as_bf16_into(&mut z_state.add_emb_in, &add_f32)
                .unwrap();

            z_ctx.begin_step();
            let z_sample = z_ctx
                .from_host_f32_as_bf16(&sample_batch, [batch, 4, h0, w0])
                .unwrap()
                .with_layout(Layout::Nchw);
            let cond_zero = ControlNetCondition::from_chw_f32(
                &z_ctx,
                ControlNetUnionMode::Canny,
                &cond_img_a,
                img_h,
                img_w,
                1.0,
            )
            .unwrap();
            let zero_res = zero_cn
                .forward(
                    &mut z_ctx,
                    &z_sample,
                    timestep,
                    &z_state.prompt_embeds,
                    &z_state.add_emb_in,
                    &[cond_zero],
                )
                .unwrap();
            assert_eq!(zero_res.down_block_res_samples.len(), 9);
            for (i, r) in zero_res.down_block_res_samples.iter().enumerate() {
                let vals = z_ctx.to_host_f32(r).unwrap();
                assert!(
                    vals.iter().all(|&v| v == 0.0),
                    "zero-conv down_block_res_samples[{i}] must be all zeros"
                );
            }
            assert!(z_ctx
                .to_host_f32(&zero_res.mid_block_res_sample)
                .unwrap()
                .iter()
                .all(|&v| v == 0.0));

            let out_zero = zero_unet
                .forward_with_controlnet(
                    &mut z_ctx,
                    &mut z_state,
                    None,
                    &z_sample,
                    timestep,
                    Some(&zero_res),
                )
                .unwrap();
            let out_zero_f32 = z_ctx.to_host_f32(&out_zero).unwrap();
            assert_eq!(
                out_zero_f32, out_fwd_f32,
                "zero-initialized zero-convs must match None residuals bit-exact"
            );
        }

        // 3. Non-zero residuals scale linearly with conditioning_scale and shift BOTH CFG batch rows!
        let mut run_scaled = |scale: f32| -> (Vec<f32>, Vec<f32>, Vec<f32>) {
            ctx.begin_step();
            let s_t = ctx
                .from_host_f32_as_bf16(&sample_batch, [batch, 4, h0, w0])
                .unwrap()
                .with_layout(Layout::Nchw);
            let cond = ControlNetCondition::from_chw_f32(
                &ctx,
                ControlNetUnionMode::Depth,
                &cond_img_a,
                img_h,
                img_w,
                scale,
            )
            .unwrap();
            let cursor_before_cn = ctx.scratch().cursor();
            let res = cn
                .forward(
                    &mut ctx,
                    &s_t,
                    timestep,
                    &state.prompt_embeds,
                    &state.add_emb_in,
                    &[cond],
                )
                .unwrap();
            let cursor_after_cn = ctx.scratch().cursor();
            // Scratch reclamation check: cursor delta holds ONLY the 10 aligned residual outputs!
            let expected_res_bytes: usize = res
                .down_block_res_samples
                .iter()
                .chain(std::iter::once(&res.mid_block_res_sample))
                .map(|t| strassen::ctx::align_up_256(t.byte_len()))
                .sum();
            assert_eq!(
                cursor_after_cn - cursor_before_cn,
                expected_res_bytes,
                "ControlNetUnionModel::forward must reclaim all intermediate scratch per block"
            );

            let res0 = ctx.to_host_f32(&res.down_block_res_samples[0]).unwrap();
            let res_mid = ctx.to_host_f32(&res.mid_block_res_sample).unwrap();
            let out = unet
                .forward_with_controlnet(&mut ctx, &mut state, None, &s_t, timestep, Some(&res))
                .unwrap();
            let out_f32 = ctx.to_host_f32(&out).unwrap();
            (res0, res_mid, out_f32)
        };

        let (res0_half, mid_half, out_half) = run_scaled(0.5);
        let (res0_full, mid_full, out_full) = run_scaled(1.0);
        let (res0_double, _, out_double) = run_scaled(2.0);

        // Verify exact linear scaling of ControlNet residuals with conditioning_scale
        for (&a, &b) in res0_half.iter().zip(res0_full.iter()) {
            assert!((b - 2.0 * a).abs() <= 0.02 * b.abs().max(1e-2));
        }
        for (&a, &b) in mid_half.iter().zip(mid_full.iter()) {
            assert!((b - 2.0 * a).abs() <= 0.02 * b.abs().max(1e-2));
        }
        for (&a, &b) in res0_full.iter().zip(res0_double.iter()) {
            assert!((b - 2.0 * a).abs() <= 0.02 * b.abs().max(1e-2));
        }

        // Verify UNet output shifts proportionally across BOTH CFG batch rows (row 0 = uncond, row 1 = cond)
        let row_len = 4 * h0 * w0;
        for row in 0..batch {
            let base_row = &out_fwd_f32[row * row_len..(row + 1) * row_len];
            let half_row = &out_half[row * row_len..(row + 1) * row_len];
            let full_row = &out_full[row * row_len..(row + 1) * row_len];
            let double_row = &out_double[row * row_len..(row + 1) * row_len];

            let diff_half: f32 = base_row
                .iter()
                .zip(half_row.iter())
                .map(|(a, b)| (b - a).abs())
                .sum();
            let diff_full: f32 = base_row
                .iter()
                .zip(full_row.iter())
                .map(|(a, b)| (b - a).abs())
                .sum();
            let diff_double: f32 = base_row
                .iter()
                .zip(double_row.iter())
                .map(|(a, b)| (b - a).abs())
                .sum();

            assert!(
                diff_half > 1e-3,
                "CFG row {row} must shift with non-zero ControlNet residuals"
            );
            assert!(
                diff_full > diff_half && diff_double > diff_full,
                "CFG row {row} shift must grow monotonically with conditioning_scale: half={diff_half}, full={diff_full}, double={diff_double}"
            );
        }

        // 4. Multi-control fusion (Pose + Inpaint simultaneously) produces finite residuals & shifts UNet!
        ctx.begin_step();
        let sample_t = ctx
            .from_host_f32_as_bf16(&sample_batch, [batch, 4, h0, w0])
            .unwrap()
            .with_layout(Layout::Nchw);
        let c1 = ControlNetCondition::from_chw_f32(
            &ctx,
            ControlNetUnionMode::Pose,
            &cond_img_a,
            img_h,
            img_w,
            0.7,
        )
        .unwrap();
        let c2 = ControlNetCondition::from_chw_f32(
            &ctx,
            ControlNetUnionMode::Inpaint,
            &cond_img_b,
            img_h,
            img_w,
            0.9,
        )
        .unwrap();
        let multi_res = cn
            .forward(
                &mut ctx,
                &sample_t,
                timestep,
                &state.prompt_embeds,
                &state.add_emb_in,
                &[c1, c2],
            )
            .unwrap();
        let out_multi = unet
            .forward_with_controlnet(
                &mut ctx,
                &mut state,
                None,
                &sample_t,
                timestep,
                Some(&multi_res),
            )
            .unwrap();
        let out_multi_f32 = ctx.to_host_f32(&out_multi).unwrap();
        assert!(out_multi_f32.iter().all(|v| v.is_finite()));
        assert_ne!(out_multi_f32, out_fwd_f32);
    }

    #[test]
    fn denoise_step_with_controlnet_guess_mode_and_sdpa_fallback_parity() {
        let cn_cfg = mini_controlnet_config();
        let unet_cfg = mini_unet_config();
        let batch = 2usize;
        let (h0, w0) = (4usize, 4usize);
        let (img_h, img_w) = (8usize, 8usize);
        let text_tokens = 3usize;

        let engine = Engine::cpu(SmArch::Sm89);
        let mut unet = SdxlUnet::load(
            unet_cfg.clone(),
            &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 303),
        )
        .unwrap();
        let mut cn = ControlNetUnionModel::load(
            cn_cfg.clone(),
            &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 404),
        )
        .unwrap();

        let mut ctx = StepCtx::with_engine(engine, 512 * 1024).unwrap();
        let mut state_a =
            SdxlStepState::allocate(&ctx, &unet_cfg, batch, h0, w0, text_tokens).unwrap();
        let mut state_b =
            SdxlStepState::allocate(&ctx, &unet_cfg, batch, h0, w0, text_tokens).unwrap();
        let mut state_c =
            SdxlStepState::allocate(&ctx, &unet_cfg, batch, h0, w0, text_tokens).unwrap();

        let lat0 = deterministic_f32_vec(21, 4 * h0 * w0, 0.4);
        let prompt = deterministic_f32_vec(22, batch * text_tokens * 8, 0.15);
        let add = deterministic_f32_vec(23, batch * 20, 0.15);
        for st in [&mut state_a, &mut state_b, &mut state_c] {
            ctx.upload_f32_as_bf16_into(&mut st.latent_x, &lat0).unwrap();
            ctx.upload_f32_as_bf16_into(&mut st.prompt_embeds, &prompt)
                .unwrap();
            ctx.upload_f32_as_bf16_into(&mut st.add_emb_in, &add).unwrap();
        }

        // 1. denoise_step vs denoise_step_with_controlnet(None) — bit-exact!
        unet.denoise_step(&mut ctx, &mut state_a, None, 500.0, 3.0, 1.5, 7.0)
            .unwrap();
        assert_eq!(ctx.scratch().cursor(), 0);
        ctx.begin_step();
        unet.denoise_step_with_controlnet(&mut ctx, &mut state_b, None, 500.0, 3.0, 1.5, 7.0, None)
            .unwrap();
        assert_eq!(
            ctx.to_host_bytes(&state_a.latent_x).unwrap(),
            ctx.to_host_bytes(&state_b.latent_x).unwrap()
        );

        // 2. denoise_step_with_controlnet(Some(&residuals)) with guess_mode=true shifts latent cleanly
        ctx.begin_step();
        let scaled_lat: Vec<f32> = lat0
            .iter()
            .map(|&v| v * crate::scheduler::scale_model_input_factor(3.0))
            .collect();
        let mut sample_batch = Vec::with_capacity(scaled_lat.len() * batch);
        for _ in 0..batch {
            sample_batch.extend_from_slice(&scaled_lat);
        }
        let sample_t = ctx
            .from_host_f32_as_bf16(&sample_batch, [batch, 4, h0, w0])
            .unwrap()
            .with_layout(Layout::Nchw);
        let cond_img = deterministic_f32_vec(24, 3 * img_h * img_w, 0.4)
            .into_iter()
            .map(|v| (v + 0.5).clamp(0.0, 1.0))
            .collect::<Vec<_>>();
        let cond = ControlNetCondition::from_chw_f32(
            &ctx,
            ControlNetUnionMode::Sketch,
            &cond_img,
            img_h,
            img_w,
            1.0,
        )
        .unwrap();
        let res = cn
            .forward_with_options(
                &mut ctx,
                &sample_t,
                500.0,
                &state_c.prompt_embeds,
                &state_c.add_emb_in,
                &[cond],
                true,
                false,
            )
            .unwrap();
        unet.denoise_step_with_controlnet(
            &mut ctx,
            &mut state_c,
            None,
            500.0,
            3.0,
            1.5,
            7.0,
            Some(&res),
        )
        .unwrap();
        let lat_a = ctx.to_host_f32(&state_a.latent_x).unwrap();
        let lat_c = ctx.to_host_f32(&state_c.latent_x).unwrap();
        assert!(lat_c.iter().all(|v| v.is_finite()));
        assert_ne!(lat_a, lat_c);

        // 3. sdpa_f32_fallback matches strassen::nn::Attention::forward exactly
        ctx.begin_step();
        let q = ctx
            .from_host_f32_as_bf16(&deterministic_f32_vec(31, 3 * 2 * 2 * 4, 0.3), [3, 2, 2, 4])
            .unwrap();
        let k = ctx
            .from_host_f32_as_bf16(&deterministic_f32_vec(32, 3 * 2 * 2 * 4, 0.3), [3, 2, 2, 4])
            .unwrap();
        let v = ctx
            .from_host_f32_as_bf16(&deterministic_f32_vec(33, 3 * 2 * 2 * 4, 0.3), [3, 2, 2, 4])
            .unwrap();
        let attn = Attention::new(2, 4);
        let ref_out = attn
            .forward(
                &ctx,
                &q,
                &k,
                &v,
                AttnSpec::new().with_ulysses(UlyssesMode::Disabled),
            )
            .unwrap();
        let fb_out = sdpa_f32_fallback(&ctx, &q, &k, &v).unwrap();
        let ref_v = ctx.to_host_f32(&ref_out).unwrap();
        let fb_v = ctx.to_host_f32(&fb_out).unwrap();
        for (&a, &b) in ref_v.iter().zip(fb_v.iter()) {
            assert!((a - b).abs() < 1e-2, "sdpa fallback drift: {a} vs {b}");
        }
    }

    #[test]
    fn gpu_attention_spatial_mean_scratch_upload_and_config_edge_cases() {
        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(engine, 2 * 1024 * 1024).unwrap();
        ctx.begin_step();

        // 1. upload_f32_with_dtype allocates strictly in scratch (never persistent storage)
        let uploaded = upload_f32_with_dtype(&ctx, &[1.0, -2.0, 0.5, 0.25], [2, 2], DType::Bf16).unwrap();
        assert!(matches!(
            uploaded.storage(),
            strassen::v1::tensor::StorageRef::Scratch { .. }
        ));

        // 2. Attention-based spatial_mean_nchw matches direct FP32 spatial mean (C=320 & tiny C=4)
        assert_eq!(spatial_mean_head_dims(320), (2, 160));
        for &(b, c, h, w) in &[(2usize, 320usize, 4usize, 4usize), (2, 4, 3, 5)] {
            let vals = deterministic_f32_vec(71 ^ (c as u64), b * c * h * w, 1.5);
            let x = upload_f32_with_dtype(&ctx, &vals, [b, c, h, w], DType::Bf16)
                .unwrap()
                .with_layout(Layout::Nchw);
            let ref_mean = ctx.to_host_f32(&spatial_mean_nchw(&ctx, &x).unwrap()).unwrap();
            let attn_mean = ctx
                .to_host_f32(&spatial_mean_nchw_via_attention(&ctx, &x).unwrap())
                .unwrap();
            assert_eq!(ref_mean.len(), b * c);
            assert_eq!(attn_mean.len(), b * c);
            for (i, (&r, &a)) in ref_mean.iter().zip(attn_mean.iter()).enumerate() {
                assert!(
                    (r - a).abs() <= 0.02 * r.abs().max(0.1),
                    "spatial_mean_nchw_via_attention mismatch at {i} for ({b},{c},{h},{w}): ref={r}, attn={a}"
                );
            }
        }

        // 3. H*W == 1 fast path produces independent scratch copy without aliasing input
        let x1 = upload_f32_with_dtype(&ctx, &[1.0, 2.0, 3.0, 4.0], [1, 4, 1, 1], DType::Bf16)
            .unwrap()
            .with_layout(Layout::Nchw);
        let mut m1 = spatial_mean_nchw(&ctx, &x1).unwrap();
        assert_eq!(ctx.to_host_f32(&m1).unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        nn::scale_in_place(&ctx, &mut m1, 2.0).unwrap();
        assert_eq!(ctx.to_host_f32(&x1).unwrap(), vec![1.0, 2.0, 3.0, 4.0]);

        // 4. Stale v1 JSON `num_control_type: 6` is overridden by ProMax `task_embedding` [8, 320]
        let promax_expected = ControlNetUnionModel::expected_tensors_for(&ControlNetUnionConfig::promax_1_0());
        let mut stale_cfg = Config::new();
        stale_cfg.insert("num_control_type".into(), serde_json::json!(6));
        let stale_comp = Component {
            name: "model".into(),
            class: ClassRef::new("diffusers", "0.36.0", "ControlNetUnionModel"),
            config: stale_cfg,
            tensors: promax_expected
                .into_iter()
                .map(|t| TfTensor {
                    key: t.key,
                    dtype: Dtype::F16,
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length: Dtype::F16.byte_len(&t.shape).unwrap_or(0),
                    }),
                    shape: t.shape,
                })
                .collect(),
            assets: BTreeMap::new(),
            config_file: None,
        };
        let inferred = ControlNetUnionConfig::from_component(&stale_comp).unwrap();
        assert_eq!(inferred.num_control_type, 8);
        assert_eq!(inferred.addition_time_embed_dim, 256);

        // 5. Destination dimension overflow is refused cleanly via SdxlError::Config
        assert!(preprocess_control_rgb_u8(&[0u8; 3], 1, 1, usize::MAX, 2).is_err());
        assert!(preprocess_control_inpaint_rgba_u8(&[0u8; 4], 1, 1, usize::MAX, 2).is_err());
    }
}
