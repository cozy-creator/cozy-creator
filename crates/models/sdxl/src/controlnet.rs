//! Native zero-Python SDXL xinsir `ControlNetUnionModel` ProMax (863 tensors, 6 control modes,
//! multi-control spatial attention fusion, and UNet skip/mid residual generation) built cleanly on
//! `strassen::author::Net` + `strassen::exec::CudaExecBackend` + `OomStepDownRunner`
//! (`#![forbid(unsafe_code)]`).
//!
//! Single source of truth: [`controlnet_union_forward`] drives BOTH live execution (CPU & CUDA via
//! `compile_plan_for` + `OomStepDownRunner`) and offline checkpoint manifests
//! ([`ControlNetUnionModel::expected_tensors_for`]).

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tensorfs::format::Component;
use tensorfs::store::Checkpoint;

use strassen::DType;
use strassen::adapter::LoraSet;
use strassen::author::{
    AuthorResult, BiasMode, MemoryWeightResolver, Net, Value as NetValue, WeightMeta,
    WeightResolver, compile_plan_for,
};
use strassen::diffusion::f32_to_bf16_bits;
use strassen::engine::Engine;
use strassen::exec::{
    AttentionMask, AttentionParams, CudaExecBackend, ExecBackend, ExecError, HardwareBudget,
    OpGraph, PlanLadder, TensorDesc, WeightByteSource, WeightEncoding,
};
use strassen::models::{BlockGroupSpec, ExpectedTensor};
use strassen::tensor::Layout;

use crate::scheduler::sdxl_sinusoidal_embedding_f32;
use crate::{
    ManifestProbeResolver, Result, SDXL_LAYER_NORM_EPS, SDXL_NORM_NUM_GROUPS, SdxlConfig,
    SdxlError, SdxlWeightSource, broadcast_channel_add_nchw, decode_f32_slice, default_hw_budget,
    derive_manifest_from_graph, encode_f32_slice, quick_gelu_net, resnet_block_2d_net,
    run_plan_ladder, transformer_2d_net,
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
    pub const ALL: [Self; 6] = [
        Self::Pose,
        Self::Depth,
        Self::Sketch,
        Self::Lineart,
        Self::Canny,
        Self::Inpaint,
    ];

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

    #[inline]
    pub const fn is_supported_by(self, num_control_type: usize) -> bool {
        self.type_id() < num_control_type
    }
}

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

fn encode_control_type_embedding_f32(
    control_type: &[f32],
    addition_time_embed_dim: usize,
    batch: usize,
) -> Vec<f32> {
    let mut single = Vec::with_capacity(control_type.len() * addition_time_embed_dim);
    for &flag in control_type {
        single.extend_from_slice(&sdxl_sinusoidal_embedding_f32(
            f64::from(flag),
            addition_time_embed_dim,
        ));
    }
    let mut out = Vec::with_capacity(single.len() * batch);
    for _ in 0..batch {
        out.extend_from_slice(&single);
    }
    out
}

// ============================================================================
// Pure-Rust Control Image Preprocessing (Bicubic Resize + Inpaint Alpha Mask)
// ============================================================================

pub(crate) fn resize_bicubic_interleaved_f32(
    src: &[f32],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    channels: usize,
) -> Vec<f32> {
    strassen_media::resize::resize_bicubic_interleaved_f32(
        src, src_w, src_h, dst_w, dst_h, channels,
    )
    .expect("validated bicubic resize dimensions")
}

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
    let resized = strassen_media::resize::resize_cover_crop_bicubic_interleaved_f32(
        &src_f32, src_width, src_height, dst_width, dst_height, 3,
    )
    .map_err(|e| SdxlError::Config(format!("RGB control cover-crop resize failed: {e}")))?;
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
    let resized = strassen_media::resize::resize_cover_crop_bicubic_interleaved_f32(
        &src_f32, src_width, src_height, dst_width, dst_height, 4,
    )
    .map_err(|e| SdxlError::Config(format!("RGBA inpaint cover-crop resize failed: {e}")))?;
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
    pub mode: ControlNetUnionMode,
    /// Planar NCHW `[batch, 3, height, width]` (`batch = 1` auto-broadcasts across CFG batch).
    pub image_chw_f32: Vec<f32>,
    pub batch: usize,
    pub height: usize,
    pub width: usize,
    pub conditioning_scale: f32,
}

impl ControlNetCondition {
    pub fn from_chw_f32(
        mode: ControlNetUnionMode,
        chw: &[f32],
        height: usize,
        width: usize,
        conditioning_scale: f32,
    ) -> Self {
        Self {
            mode,
            image_chw_f32: chw.to_vec(),
            batch: 1,
            height,
            width,
            conditioning_scale,
        }
    }
}

/// Output residuals produced by [`ControlNetUnionModel::forward`] for injection into
/// [`crate::SdxlUnet::forward_with_conditioning`].
#[derive(Debug, Clone)]
pub struct ControlNetResiduals {
    /// Exact 9 down-block residuals added to SDXL UNet skip connections `skips[0..9]`.
    pub down_block_res_samples: Vec<Vec<f32>>,
    /// Mid-block residual added to SDXL UNet `mid_block` output immediately before `up_blocks`.
    pub mid_block_res_sample: Vec<f32>,
    pub batch: usize,
    pub h0: usize,
    pub w0: usize,
}

impl ControlNetResiduals {
    pub fn validate_for_unet(
        &self,
        cfg: &SdxlConfig,
        batch: usize,
        h0: usize,
        w0: usize,
    ) -> Result<()> {
        if self.down_block_res_samples.len() != CONTROLNET_UNION_NUM_DOWN_RESIDUALS {
            return Err(SdxlError::Config(format!(
                "ControlNetResiduals expected {} down_block_res_samples, got {}",
                CONTROLNET_UNION_NUM_DOWN_RESIDUALS,
                self.down_block_res_samples.len()
            )));
        }
        if self.batch != batch || self.h0 != h0 || self.w0 != w0 {
            return Err(SdxlError::Config(format!(
                "ControlNetResiduals geometry ({}, {}x{}) != expected ({batch}, {h0}x{w0})",
                self.batch, self.h0, self.w0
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
            batch * c0 * h0 * w0,
            batch * c0 * h0 * w0,
            batch * c0 * h0 * w0,
            batch * c0 * h1 * w1,
            batch * c1 * h1 * w1,
            batch * c1 * h1 * w1,
            batch * c1 * h2 * w2,
            batch * c2 * h2 * w2,
            batch * c2 * h2 * w2,
        ];
        for (idx, (t, &exp)) in self
            .down_block_res_samples
            .iter()
            .zip(expected_down.iter())
            .enumerate()
        {
            if t.len() != exp {
                return Err(SdxlError::Config(format!(
                    "ControlNetResiduals down_block_res_samples[{idx}] len {} != expected {exp}",
                    t.len()
                )));
            }
        }
        let exp_mid = batch * c2 * h2 * w2;
        if self.mid_block_res_sample.len() != exp_mid {
            return Err(SdxlError::Config(format!(
                "ControlNetResiduals mid_block_res_sample len {} != expected {exp_mid}",
                self.mid_block_res_sample.len()
            )));
        }
        Ok(())
    }
}

// ============================================================================
// ControlNetUnionConfig & Checkpoint Inference
// ============================================================================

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

    pub fn base_v1() -> Self {
        Self {
            num_control_type: CONTROLNET_UNION_BASE_NUM_TYPES,
            ..Self::promax_1_0()
        }
    }

    #[inline]
    pub fn control_add_embed_in_dim(&self) -> usize {
        self.addition_time_embed_dim * self.num_control_type
    }

    #[inline]
    pub fn cond_downsample_factor(&self) -> usize {
        let steps = self.conditioning_embedding_out_channels.len().saturating_sub(1);
        1usize << steps
    }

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

pub fn looks_like_sdxl_controlnet_union(component: &Component) -> bool {
    let has = |k: &str| component.tensors.iter().any(|t| t.key == k);
    has("task_embedding")
        && has("control_add_embedding.linear_1.weight")
        && has("spatial_ch_projs.weight")
        && has("controlnet_cond_embedding.conv_in.weight")
        && has("controlnet_mid_block.weight")
}

/// Sequential stages of `ControlNetUnionModel` (`down_blocks.0..2` + `mid_block`).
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

// ============================================================================
// Pure `strassen::author::Net` ControlNet Union Forward (Single Source of Truth!)
// ============================================================================

/// Map `Net::linear_bias("in_proj", ...)` keys (`*.attn.in_proj.{weight,bias}`) to PyTorch
/// `nn.MultiheadAttention` safetensors names (`*.attn.in_proj_{weight,bias}`).
fn map_controlnet_key(key: &str) -> String {
    if let Some(prefix) = key.strip_suffix(".attn.in_proj.weight") {
        format!("{prefix}.attn.in_proj_weight")
    } else if let Some(prefix) = key.strip_suffix(".attn.in_proj.bias") {
        format!("{prefix}.attn.in_proj_bias")
    } else {
        key.to_owned()
    }
}

struct ControlNetResolver<'a> {
    inner: &'a MemoryWeightResolver,
}

impl WeightResolver for ControlNetResolver<'_> {
    fn resolve(&self, slot: &str, key: &str) -> AuthorResult<WeightMeta> {
        self.inner.resolve(slot, &map_controlnet_key(key))
    }

    fn contains(&self, slot: &str, key: &str) -> bool {
        self.inner.contains(slot, &map_controlnet_key(key))
    }
}

struct ControlNetWeightSource {
    inner: Arc<SdxlWeightSource>,
}

impl WeightByteSource for ControlNetWeightSource {
    fn load_weight_bytes(&self, _slot: &str, key: &str) -> std::result::Result<Vec<u8>, ExecError> {
        self.inner.load_key_bytes(&map_controlnet_key(key))
    }
}

#[inline]
fn spatial_mean_head_dims(channels: usize) -> (usize, usize) {
    for d in (1..=channels.min(256)).rev() {
        if channels.is_multiple_of(d) {
            return (channels / d, d);
        }
    }
    (channels, 1)
}

/// Exact FP32-accumulated spatial mean `[B, C, H, W] -> [B, C]` via zero-query `Attention`
/// (`softmax(0) = 1 / (H * W)`), with zero-copy fast path when `H * W == 1`.
fn spatial_mean_nchw_net<'p>(
    net: &Net<'p>,
    x: NetValue<'p>,
    zero_q: NetValue<'p>,
) -> AuthorResult<NetValue<'p>> {
    let sh = net.shape(x)?;
    let [b, c, h, w] = [sh[0], sh[1], sh[2], sh[3]];
    let hw = h * w;
    if hw == 1 {
        return net.reshape(x, [b, c]);
    }
    let (h_att, d_att) = spatial_mean_head_dims(c);
    let kv_cl = net.permute(net.reshape(x, [b, c, hw])?, &[0, 2, 1])?; // [B, HW, C]
    let kv = net.reshape(kv_cl, [b, hw, h_att, d_att])?;
    let mean = net.attention(
        zero_q,
        kv,
        kv,
        AttentionParams {
            heads: h_att,
            kv_heads: h_att,
            head_dim: d_att,
            mask: AttentionMask::Dense,
            scale: None,
        },
    )?;
    net.reshape(mean, [b, c])
}

/// Multi-stage `controlnet_cond_embedding` CNN mapping `[B, 3, H, W] -> [B, c0, H/8, W/8]`.
fn cond_embedding_net<'p>(
    net: &Net<'p>,
    cond: NetValue<'p>,
    c0: usize,
    block_out_channels: &[u64],
) -> AuthorResult<NetValue<'p>> {
    let c_first = block_out_channels[0] as usize;
    let mut cur = net.silu(net.conv2d_grouped(
        "conv_in",
        cond,
        c_first,
        [3, 3],
        [1, 1],
        [1, 1],
        1,
        BiasMode::Required,
    )?)?;
    let blocks = net.sub("blocks");
    for i in 0..block_out_channels.len().saturating_sub(1) {
        let c_in = block_out_channels[i] as usize;
        let c_out = block_out_channels[i + 1] as usize;
        cur = blocks.silu(blocks.conv2d_grouped(
            &(2 * i).to_string(),
            cur,
            c_in,
            [3, 3],
            [1, 1],
            [1, 1],
            1,
            BiasMode::Required,
        )?)?;
        cur = blocks.silu(blocks.conv2d_grouped(
            &(2 * i + 1).to_string(),
            cur,
            c_out,
            [3, 3],
            [2, 2],
            [1, 1],
            1,
            BiasMode::Required,
        )?)?;
    }
    net.conv2d_grouped("conv_out", cur, c0, [3, 3], [1, 1], [1, 1], 1, BiasMode::Required)
}

/// Pre-LN `ResidualAttentionBlock` (`transformer_layes.{i}`) matching PyTorch
/// `nn.MultiheadAttention(batch_first=False)` where dim 0 = sequence `B` and dim 1 = batch `S`.
fn residual_attention_block_net<'p>(
    net: &Net<'p>,
    x: NetValue<'p>,
    d_model: usize,
    num_heads: usize,
) -> AuthorResult<NetValue<'p>> {
    let sh = net.shape(x)?;
    let (b, s_len) = (sh[0], sh[1]);
    let head_dim = d_model / num_heads;

    let n1 = net.layer_norm("ln_1", x, SDXL_LAYER_NORM_EPS, true)?;
    let attn = net.sub("attn");
    let qkv = attn.linear_bias("in_proj", n1, 3 * d_model)?; // [B, S, 3*D]
    let q = attn.reshape(
        attn.permute(attn.slice(qkv, 2, 0, d_model)?, &[1, 0, 2])?,
        [s_len, b, num_heads, head_dim],
    )?;
    let k = attn.reshape(
        attn.permute(attn.slice(qkv, 2, d_model, d_model)?, &[1, 0, 2])?,
        [s_len, b, num_heads, head_dim],
    )?;
    let v = attn.reshape(
        attn.permute(attn.slice(qkv, 2, 2 * d_model, d_model)?, &[1, 0, 2])?,
        [s_len, b, num_heads, head_dim],
    )?;
    let ao = attn.attention(
        q,
        k,
        v,
        AttentionParams {
            heads: num_heads,
            kv_heads: num_heads,
            head_dim,
            mask: AttentionMask::Dense,
            scale: None,
        },
    )?;
    let ao_bsd = attn.permute(attn.reshape(ao, [s_len, b, d_model])?, &[1, 0, 2])?;
    let proj = attn.linear_bias("out_proj", ao_bsd, d_model)?;
    let h = net.add(x, proj)?;

    let n2 = net.layer_norm("ln_2", h, SDXL_LAYER_NORM_EPS, true)?;
    let mlp = net.sub("mlp");
    let fc = mlp.linear_bias("c_fc", n2, d_model * 4)?;
    let act = quick_gelu_net(&mlp, fc)?;
    let m = mlp.linear_bias("c_proj", act, d_model)?;
    net.add(h, m)
}

/// Complete single-source-of-truth `ControlNetUnionModel` forward pass returning 10 outputs
/// (`[down_res_0..down_res_8, mid_res]`).
#[allow(clippy::too_many_arguments)]
pub fn controlnet_union_forward<'p>(
    net: &Net<'p>,
    sample: NetValue<'p>,
    t_sin: NetValue<'p>,
    add_emb_in: NetValue<'p>,
    ctrl_type_emb: NetValue<'p>,
    prompt_embeds: NetValue<'p>,
    text_tokens: usize,
    zero_q: NetValue<'p>,
    cond_images: &[NetValue<'p>],
    task_vecs: &[NetValue<'p>],
    cond_scales: &[f32],
    guess_mode: bool,
    from_multi: bool,
    cfg: &ControlNetUnionConfig,
) -> AuthorResult<Vec<NetValue<'p>>> {
    let [c0, c1, c2] = [
        cfg.block_out_channels[0] as usize,
        cfg.block_out_channels[1] as usize,
        cfg.block_out_channels[2] as usize,
    ];
    let te = cfg.time_embed_dim as usize;
    let g = cfg.norm_num_groups;
    let hd = cfg.head_dim as usize;
    let h1_heads = c1 / hd;
    let h2_heads = c2 / hd;
    let (l1, l2, lmid) = (
        cfg.transformer_layers_per_block[1],
        cfg.transformer_layers_per_block[2],
        cfg.mid_block_transformer_layers,
    );
    let b = net.shape(sample)?[0];
    let multi_prescale = !from_multi && cond_images.len() > 1;

    // 1. Timestep + add_embedding + control_add_embedding -> emb_silu
    let t_net = net.sub("time_embedding");
    let t_emb = t_net.linear_bias("linear_2", t_net.silu(t_net.linear_bias("linear_1", t_sin, te)?)?, te)?;
    let a_net = net.sub("add_embedding");
    let a_emb = a_net.linear_bias("linear_2", a_net.silu(a_net.linear_bias("linear_1", add_emb_in, te)?)?, te)?;
    let c_net = net.sub("control_add_embedding");
    let c_emb = c_net.linear_bias(
        "linear_2",
        c_net.silu(c_net.linear_bias("linear_1", ctrl_type_emb, te)?)?,
        te,
    )?;
    let emb_silu = net.silu(net.add(net.add(t_emb, c_emb)?, a_emb)?)?;

    // 2. conv_in + multi-control spatial attention fusion
    let mut sample_h = net.conv2d_grouped("conv_in", sample, c0, [3, 3], [1, 1], [1, 1], 1, BiasMode::Required)?;
    let ce_net = net.sub("controlnet_cond_embedding");
    let mut cond_feats = Vec::with_capacity(cond_images.len());
    let mut tokens = Vec::with_capacity(cond_images.len() + 1);
    for (idx, (&cond_img, &task_vec)) in cond_images.iter().zip(task_vecs.iter()).enumerate() {
        let mut encoded = cond_embedding_net(&ce_net, cond_img, c0, &cfg.conditioning_embedding_out_channels)?;
        let mean = spatial_mean_nchw_net(net, encoded, zero_q)?;
        let mut feat_seq = net.add(mean, task_vec)?;
        if multi_prescale {
            let sc = cond_scales[idx];
            feat_seq = net.scale(feat_seq, sc)?;
            encoded = net.scale(encoded, sc)?;
        }
        tokens.push(net.reshape(feat_seq, [b, 1, c0])?);
        cond_feats.push(encoded);
    }
    let sample_mean = spatial_mean_nchw_net(net, sample_h, zero_q)?;
    tokens.push(net.reshape(sample_mean, [b, 1, c0])?);

    let mut x = net.concat(&tokens, 1)?; // [B, K+1, c0]
    let tr_net = net.sub("transformer_layes");
    for i in 0..cfg.num_trans_layer {
        x = residual_attention_block_net(&tr_net.sub(i.to_string()), x, cfg.num_trans_channel, cfg.num_trans_head)?;
    }
    for (idx, cond_map) in cond_feats.into_iter().enumerate() {
        let tok = net.reshape(net.slice(x, 1, idx, 1)?, [b, c0])?;
        let mut alpha = net.linear_bias("spatial_ch_projs", tok, cfg.num_proj_channel)?;
        if multi_prescale {
            alpha = net.scale(alpha, cond_scales[idx])?;
        }
        let shifted = broadcast_channel_add_nchw(net, cond_map, alpha)?;
        sample_h = net.add(sample_h, shifted)?;
    }

    let z_net = net.sub("controlnet_down_blocks");
    let mut down_res = Vec::with_capacity(CONTROLNET_UNION_NUM_DOWN_RESIDUALS);
    down_res.push(z_net.conv2d_grouped("0", sample_h, c0, [1, 1], [1, 1], [0, 0], 1, BiasMode::Required)?);

    // 3. Stage 0: Down0Conv
    let (h_d0_0, h_d0_1, cur) = net.block_named("down_blocks.0", |blk| {
        let r0 = resnet_block_2d_net(&blk.sub("resnets.0"), sample_h, emb_silu, c0, c0, g)?;
        let r1 = resnet_block_2d_net(&blk.sub("resnets.1"), r0, emb_silu, c0, c0, g)?;
        let d = blk.sub("downsamplers.0").conv2d_grouped("conv", r1, c0, [3, 3], [2, 2], [1, 1], 1, BiasMode::Required)?;
        Ok((r0, r1, d))
    })?;
    down_res.push(z_net.conv2d_grouped("1", h_d0_0, c0, [1, 1], [1, 1], [0, 0], 1, BiasMode::Required)?);
    down_res.push(z_net.conv2d_grouped("2", h_d0_1, c0, [1, 1], [1, 1], [0, 0], 1, BiasMode::Required)?);
    down_res.push(z_net.conv2d_grouped("3", cur, c0, [1, 1], [1, 1], [0, 0], 1, BiasMode::Required)?);

    // Stage 1: Down1Stage0
    let cur = net.block_named("down_blocks.1", |blk| {
        let h = resnet_block_2d_net(&blk.sub("resnets.0"), cur, emb_silu, c0, c1, g)?;
        transformer_2d_net(&blk.sub("attentions.0"), h, prompt_embeds, text_tokens, l1, c1, h1_heads, hd, g, None, None)
    })?;
    down_res.push(z_net.conv2d_grouped("4", cur, c1, [1, 1], [1, 1], [0, 0], 1, BiasMode::Required)?);

    // Stage 2: Down1Stage1
    let (h_d1_1, cur) = net.block_named("down_blocks.1", |blk| {
        let h = resnet_block_2d_net(&blk.sub("resnets.1"), cur, emb_silu, c1, c1, g)?;
        let h = transformer_2d_net(&blk.sub("attentions.1"), h, prompt_embeds, text_tokens, l1, c1, h1_heads, hd, g, None, None)?;
        let d = blk.sub("downsamplers.0").conv2d_grouped("conv", h, c1, [3, 3], [2, 2], [1, 1], 1, BiasMode::Required)?;
        Ok((h, d))
    })?;
    down_res.push(z_net.conv2d_grouped("5", h_d1_1, c1, [1, 1], [1, 1], [0, 0], 1, BiasMode::Required)?);
    down_res.push(z_net.conv2d_grouped("6", cur, c1, [1, 1], [1, 1], [0, 0], 1, BiasMode::Required)?);

    // Stage 3: Down2Stage0
    let cur = net.block_named("down_blocks.2", |blk| {
        let h = resnet_block_2d_net(&blk.sub("resnets.0"), cur, emb_silu, c1, c2, g)?;
        transformer_2d_net(&blk.sub("attentions.0"), h, prompt_embeds, text_tokens, l2, c2, h2_heads, hd, g, None, None)
    })?;
    down_res.push(z_net.conv2d_grouped("7", cur, c2, [1, 1], [1, 1], [0, 0], 1, BiasMode::Required)?);

    // Stage 4: Down2Stage1
    let cur = net.block_named("down_blocks.2", |blk| {
        let h = resnet_block_2d_net(&blk.sub("resnets.1"), cur, emb_silu, c2, c2, g)?;
        transformer_2d_net(&blk.sub("attentions.1"), h, prompt_embeds, text_tokens, l2, c2, h2_heads, hd, g, None, None)
    })?;
    down_res.push(z_net.conv2d_grouped("8", cur, c2, [1, 1], [1, 1], [0, 0], 1, BiasMode::Required)?);

    // Stage 5: MidBlock
    let mid_h = net.block_named("mid_block", |blk| {
        let h = resnet_block_2d_net(&blk.sub("resnets.0"), cur, emb_silu, c2, c2, g)?;
        let h = transformer_2d_net(&blk.sub("attentions.0"), h, prompt_embeds, text_tokens, lmid, c2, h2_heads, hd, g, None, None)?;
        resnet_block_2d_net(&blk.sub("resnets.1"), h, emb_silu, c2, c2, g)
    })?;
    let mut mid_res = net.conv2d_grouped("controlnet_mid_block", mid_h, c2, [1, 1], [1, 1], [0, 0], 1, BiasMode::Required)?;

    // 4. Residual scaling (exact Diffusers `ControlNetUnionModel.forward` step 6)
    if guess_mode {
        let total = CONTROLNET_UNION_NUM_DOWN_RESIDUALS + 1;
        let base_scale = if from_multi || cond_scales.len() == 1 {
            cond_scales[0]
        } else {
            1.0
        };
        for (i, res) in down_res.iter_mut().enumerate() {
            let s_val = (10.0f64.powf(-1.0 + (i as f64) / ((total - 1) as f64)) as f32) * base_scale;
            *res = net.scale(*res, s_val)?;
        }
        mid_res = net.scale(mid_res, base_scale)?;
    } else if from_multi || cond_scales.len() == 1 {
        let scale = cond_scales[0];
        if (scale - 1.0).abs() > f32::EPSILON {
            for res in &mut down_res {
                *res = net.scale(*res, scale)?;
            }
            mid_res = net.scale(mid_res, scale)?;
        }
    }

    down_res.push(mid_res);
    Ok(down_res)
}

// ============================================================================
// Executable `ControlNetUnionModel` on `strassen::author` + `CudaExecBackend`
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct CnPlanKey {
    batch: usize,
    h0: usize,
    w0: usize,
    text_tokens: usize,
    cond_shapes: Vec<(usize, usize)>,
    scale_bits: Vec<u32>,
    guess_mode: bool,
    from_multi: bool,
    usable_vram_bytes: u64,
    vram_cap_bytes: Option<u64>,
}

/// Executable SDXL xinsir `ControlNetUnionModel` ProMax on `strassen::author` + `CudaExecBackend`.
pub struct ControlNetUnionModel {
    pub config: ControlNetUnionConfig,
    resolver: MemoryWeightResolver,
    source: Arc<SdxlWeightSource>,
    backend: CudaExecBackend,
    hw_budget: HardwareBudget,
    dtype: DType,
    plan_cache: BTreeMap<CnPlanKey, (OpGraph, PlanLadder)>,
}

impl std::fmt::Debug for ControlNetUnionModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ControlNetUnionModel")
            .field("config", &self.config)
            .field("dtype", &self.dtype)
            .finish()
    }
}

impl ControlNetUnionModel {
    pub fn from_checkpoint(
        config: ControlNetUnionConfig,
        checkpoint: Arc<Checkpoint>,
        component: &str,
        engine: Arc<Engine>,
        hw_budget: HardwareBudget,
    ) -> Result<Self> {
        config.validate()?;
        let dtype = DType::Bf16;
        let (source, resolver) = SdxlWeightSource::from_checkpoint(
            checkpoint,
            component,
            None,
            dtype,
            LoraSet::empty_arc(),
            None,
        )?;
        Ok(Self::from_parts(
            config,
            resolver,
            Arc::new(source),
            engine,
            hw_budget,
            dtype,
        ))
    }

    pub fn from_host_bf16_overrides(
        config: ControlNetUnionConfig,
        overrides: BTreeMap<String, Vec<u8>>,
        engine: Arc<Engine>,
        seed: u64,
    ) -> Result<Self> {
        config.validate()?;
        let shapes: BTreeMap<String, Vec<usize>> = Self::expected_tensors_for(&config)
            .into_iter()
            .map(|t| (t.key, t.shape.into_iter().map(|d| d as usize).collect()))
            .collect();
        let mut weights = BTreeMap::new();
        for (k, sh) in &shapes {
            if let Some(b) = overrides.get(k) {
                weights.insert(k.clone(), b.clone());
            } else {
                let numel: usize = sh.iter().product();
                let vals = crate::deterministic_weight_f32(k, numel, seed);
                weights.insert(k.clone(), encode_f32_slice(&vals, DType::Bf16));
            }
        }
        let dtype = DType::Bf16;
        let (source, resolver) = SdxlWeightSource::from_host_map(
            weights,
            shapes,
            DType::Bf16,
            dtype,
            LoraSet::empty_arc(),
            None,
        )?;
        Ok(Self::from_parts(
            config,
            resolver,
            Arc::new(source),
            engine,
            default_hw_budget(1),
            dtype,
        ))
    }

    pub fn synthetic(config: ControlNetUnionConfig, engine: Arc<Engine>, seed: u64) -> Result<Self> {
        config.validate()?;
        let shapes: BTreeMap<String, Vec<usize>> = Self::expected_tensors_for(&config)
            .into_iter()
            .map(|t| (t.key, t.shape.into_iter().map(|d| d as usize).collect()))
            .collect();
        let dtype = DType::Bf16;
        let (source, resolver) =
            SdxlWeightSource::synthetic(shapes, seed, dtype, LoraSet::empty_arc(), None)?;
        Ok(Self::from_parts(
            config,
            resolver,
            Arc::new(source),
            engine,
            default_hw_budget(1),
            dtype,
        ))
    }

    fn from_parts(
        config: ControlNetUnionConfig,
        resolver: MemoryWeightResolver,
        source: Arc<SdxlWeightSource>,
        engine: Arc<Engine>,
        hw_budget: HardwareBudget,
        dtype: DType,
    ) -> Self {
        let mut backend = CudaExecBackend::new(engine);
        let wrapped = Arc::new(ControlNetWeightSource {
            inner: Arc::clone(&source),
        });
        backend.bind_weight_source(wrapped as Arc<dyn WeightByteSource>);
        Self {
            config,
            resolver,
            source,
            backend,
            hw_budget,
            dtype,
            plan_cache: BTreeMap::new(),
        }
    }

    pub fn set_hw_budget(&mut self, hw_budget: HardwareBudget) {
        self.hw_budget = hw_budget;
    }

    pub fn release_ephemera(&mut self) {
        self.backend.drain_and_release_ephemeral();
    }

    /// Single-source-of-truth manifest derived directly from [`controlnet_union_forward`].
    pub fn derive_manifest(
        config: &ControlNetUnionConfig,
    ) -> (Vec<ExpectedTensor>, Vec<BlockGroupSpec>) {
        let c0 = config.block_out_channels[0] as usize;
        let in_c = config.in_channels as usize;
        let cond_c = config.conditioning_channels as usize;
        let cross = config.cross_attention_dim as usize;
        let add_in = config.add_embed_in_dim as usize;
        let ctrl_add_in = config.control_add_embed_in_dim();
        let ds = config.cond_downsample_factor();
        let (h_att, d_att) = spatial_mean_head_dims(c0);
        let probe = ManifestProbeResolver {
            encoding: WeightEncoding::Bf16,
        };
        let inputs = [
            (
                "sample",
                TensorDesc::new(vec![1, in_c, 4, 4], DType::Bf16, Layout::Nchw),
            ),
            ("t_sin", TensorDesc::contiguous(vec![1, c0], DType::Bf16)),
            (
                "add_emb_in",
                TensorDesc::contiguous(vec![1, add_in], DType::Bf16),
            ),
            (
                "ctrl_type_emb",
                TensorDesc::contiguous(vec![1, ctrl_add_in], DType::Bf16),
            ),
            (
                "prompt_embeds",
                TensorDesc::contiguous(vec![1, 2, cross], DType::Bf16),
            ),
            (
                "zero_q",
                TensorDesc::contiguous(vec![1, 1, h_att, d_att], DType::Bf16),
            ),
            (
                "cond_0",
                TensorDesc::new(vec![1, cond_c, 4 * ds, 4 * ds], DType::Bf16, Layout::Nchw),
            ),
            ("task_0", TensorDesc::contiguous(vec![1, c0], DType::Bf16)),
        ];
        let graph = Net::record_multi(&inputs, &probe, |net, xs| {
            controlnet_union_forward(
                net,
                xs[0],
                xs[1],
                xs[2],
                xs[3],
                xs[4],
                2,
                xs[5],
                &[xs[6]],
                &[xs[7]],
                &[1.0],
                false,
                false,
                config,
            )
        })
        .expect("valid ControlNetUnionConfig forward recording");
        let stage_names: Vec<&str> = ControlNetStageKind::ALL.iter().map(|s| s.name()).collect();
        let extra_pinned = [(
            "task_embedding",
            vec![
                config.num_control_type as u64,
                config.num_trans_channel as u64,
            ],
            false,
        )];
        let (mut tensors, mut groups) = derive_manifest_from_graph(
            &graph,
            "controlnet_pinned_shared",
            &stage_names,
            &extra_pinned,
            |_key, in_block| in_block,
        );
        for t in &mut tensors {
            t.key = map_controlnet_key(&t.key);
        }
        for g in &mut groups {
            for k in &mut g.tensor_keys {
                *k = map_controlnet_key(k);
            }
        }
        (tensors, groups)
    }

    pub fn expected_tensors_for(config: &ControlNetUnionConfig) -> Vec<ExpectedTensor> {
        Self::derive_manifest(config).0
    }

    pub fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        Self::expected_tensors_for(&self.config)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        sample_f32: &[f32],
        batch: usize,
        h0: usize,
        w0: usize,
        timestep: f64,
        prompt_embeds_f32: &[f32],
        text_tokens: usize,
        add_emb_in_f32: &[f32],
        conditions: &[ControlNetCondition],
    ) -> Result<ControlNetResiduals> {
        self.forward_with_options(
            sample_f32,
            batch,
            h0,
            w0,
            timestep,
            prompt_embeds_f32,
            text_tokens,
            add_emb_in_f32,
            conditions,
            false,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_options(
        &mut self,
        sample_f32: &[f32],
        batch: usize,
        h0: usize,
        w0: usize,
        timestep: f64,
        prompt_embeds_f32: &[f32],
        text_tokens: usize,
        add_emb_in_f32: &[f32],
        conditions: &[ControlNetCondition],
        guess_mode: bool,
        from_multi: bool,
    ) -> Result<ControlNetResiduals> {
        let in_c = self.config.in_channels as usize;
        let cond_c = self.config.conditioning_channels as usize;
        let c0 = self.config.block_out_channels[0] as usize;
        let cross = self.config.cross_attention_dim as usize;
        let add_in = self.config.add_embed_in_dim as usize;
        let ctrl_add_in = self.config.control_add_embed_in_dim();

        if batch == 0 || h0 == 0 || w0 == 0 || text_tokens == 0 {
            return Err(SdxlError::Config("ControlNetUnion requires positive dims".into()));
        }
        if sample_f32.len() != batch * in_c * h0 * w0 {
            return Err(SdxlError::Config(format!(
                "ControlNetUnion sample len {} != expected {}",
                sample_f32.len(),
                batch * in_c * h0 * w0
            )));
        }
        if prompt_embeds_f32.len() != batch * text_tokens * cross {
            return Err(SdxlError::Config(format!(
                "ControlNetUnion prompt_embeds len {} != expected {}",
                prompt_embeds_f32.len(),
                batch * text_tokens * cross
            )));
        }
        if add_emb_in_f32.len() != batch * add_in {
            return Err(SdxlError::Config(format!(
                "ControlNetUnion add_emb_in len {} != expected {}",
                add_emb_in_f32.len(),
                batch * add_in
            )));
        }
        if conditions.is_empty() {
            return Err(SdxlError::Config(
                "ControlNetUnionModel::forward requires at least one ControlNetCondition".into(),
            ));
        }

        let mut modes = Vec::with_capacity(conditions.len());
        let mut cond_shapes = Vec::with_capacity(conditions.len());
        let mut cond_scales = Vec::with_capacity(conditions.len());
        let mut scale_bits = Vec::with_capacity(conditions.len());
        for (i, cond) in conditions.iter().enumerate() {
            if !cond.conditioning_scale.is_finite() {
                return Err(SdxlError::Config(format!(
                    "ControlNetCondition[{i}] conditioning_scale must be finite, got {}",
                    cond.conditioning_scale
                )));
            }
            if cond.batch != 1 && cond.batch != batch {
                return Err(SdxlError::Config(format!(
                    "ControlNetCondition[{i}] batch {} must be 1 or match sample batch {batch}",
                    cond.batch
                )));
            }
            if cond.image_chw_f32.len() != cond.batch * cond_c * cond.height * cond.width {
                return Err(SdxlError::Config(format!(
                    "ControlNetCondition[{i}] image len {} != expected {}",
                    cond.image_chw_f32.len(),
                    cond.batch * cond_c * cond.height * cond.width
                )));
            }
            modes.push(cond.mode);
            cond_shapes.push((cond.height, cond.width));
            cond_scales.push(cond.conditioning_scale);
            scale_bits.push(cond.conditioning_scale.to_bits());
        }
        let control_type = build_control_type_vector(&modes, self.config.num_control_type)?;

        let (h_att, d_att) = spatial_mean_head_dims(c0);
        let key = CnPlanKey {
            batch,
            h0,
            w0,
            text_tokens,
            cond_shapes: cond_shapes.clone(),
            scale_bits,
            guess_mode,
            from_multi,
            usable_vram_bytes: self.hw_budget.usable_vram_bytes,
            vram_cap_bytes: self.hw_budget.vram_cap_bytes,
        };
        if !self.plan_cache.contains_key(&key) {
            let mut in_descs: Vec<(String, TensorDesc)> = vec![
                (
                    "sample".into(),
                    TensorDesc::new(vec![batch, in_c, h0, w0], self.dtype, Layout::Nchw),
                ),
                (
                    "t_sin".into(),
                    TensorDesc::contiguous(vec![batch, c0], self.dtype),
                ),
                (
                    "add_emb_in".into(),
                    TensorDesc::contiguous(vec![batch, add_in], self.dtype),
                ),
                (
                    "ctrl_type_emb".into(),
                    TensorDesc::contiguous(vec![batch, ctrl_add_in], self.dtype),
                ),
                (
                    "prompt_embeds".into(),
                    TensorDesc::contiguous(vec![batch, text_tokens, cross], self.dtype),
                ),
                (
                    "zero_q".into(),
                    TensorDesc::contiguous(vec![batch, 1, h_att, d_att], self.dtype),
                ),
            ];
            for (i, &(ch, cw)) in cond_shapes.iter().enumerate() {
                in_descs.push((
                    format!("cond_{i}"),
                    TensorDesc::new(vec![batch, cond_c, ch, cw], self.dtype, Layout::Nchw),
                ));
            }
            for i in 0..conditions.len() {
                in_descs.push((
                    format!("task_{i}"),
                    TensorDesc::contiguous(vec![batch, c0], self.dtype),
                ));
            }
            let in_refs: Vec<(&str, TensorDesc)> =
                in_descs.iter().map(|(n, d)| (n.as_str(), d.clone())).collect();
            let rec_resolver = ControlNetResolver {
                inner: &self.resolver,
            };
            let k_cond = conditions.len();
            let graph = Net::record_multi(&in_refs, &rec_resolver, |net, xs| {
                let conds = &xs[6..6 + k_cond];
                let tasks = &xs[6 + k_cond..6 + 2 * k_cond];
                controlnet_union_forward(
                    net,
                    xs[0],
                    xs[1],
                    xs[2],
                    xs[3],
                    xs[4],
                    text_tokens,
                    xs[5],
                    conds,
                    tasks,
                    &cond_scales,
                    guess_mode,
                    from_multi,
                    &self.config,
                )
            })?;
            let ladder = compile_plan_for(&graph, &self.backend, &self.hw_budget)?;
            if self.plan_cache.len() >= 8 {
                self.plan_cache.clear();
            }
            self.plan_cache.insert(key.clone(), (graph, ladder));
        }

        // Gather task_embedding rows on host + encode all inputs
        let (task_table, _) = self.source.read_raw_f32("task_embedding")?;
        let single_t = sdxl_sinusoidal_embedding_f32(timestep, c0);
        let mut batch_t = Vec::with_capacity(c0 * batch);
        for _ in 0..batch {
            batch_t.extend_from_slice(&single_t);
        }
        let ctrl_emb_f32 = encode_control_type_embedding_f32(
            &control_type,
            self.config.addition_time_embed_dim,
            batch,
        );
        let zero_q_f32 = vec![0.0_f32; batch * h_att * d_att];

        let (graph, ladder) = self.plan_cache.get(&key).expect("cached ControlNet plan");
        let mut in_map = BTreeMap::new();
        in_map.insert(graph.inputs[0], encode_f32_slice(sample_f32, self.dtype));
        in_map.insert(graph.inputs[1], encode_f32_slice(&batch_t, self.dtype));
        in_map.insert(graph.inputs[2], encode_f32_slice(add_emb_in_f32, self.dtype));
        in_map.insert(graph.inputs[3], encode_f32_slice(&ctrl_emb_f32, self.dtype));
        in_map.insert(
            graph.inputs[4],
            encode_f32_slice(prompt_embeds_f32, self.dtype),
        );
        in_map.insert(graph.inputs[5], encode_f32_slice(&zero_q_f32, self.dtype));

        let k_cond = conditions.len();
        for (i, cond) in conditions.iter().enumerate() {
            let batched_img = if cond.batch == 1 && batch > 1 {
                let mut v = Vec::with_capacity(cond.image_chw_f32.len() * batch);
                for _ in 0..batch {
                    v.extend_from_slice(&cond.image_chw_f32);
                }
                v
            } else {
                cond.image_chw_f32.clone()
            };
            in_map.insert(
                graph.inputs[6 + i],
                encode_f32_slice(&batched_img, self.dtype),
            );
            let row_idx = cond.mode.type_id();
            let row = &task_table[row_idx * c0..(row_idx + 1) * c0];
            let mut task_batch = Vec::with_capacity(batch * c0);
            for _ in 0..batch {
                task_batch.extend_from_slice(row);
            }
            in_map.insert(
                graph.inputs[6 + k_cond + i],
                encode_f32_slice(&task_batch, self.dtype),
            );
        }

        let (out, _) = run_plan_ladder(graph, ladder, &mut self.backend, &in_map)?;
        let mut down_res = Vec::with_capacity(CONTROLNET_UNION_NUM_DOWN_RESIDUALS);
        for i in 0..CONTROLNET_UNION_NUM_DOWN_RESIDUALS {
            down_res.push(decode_f32_slice(&out.outputs[&graph.outputs[i]], self.dtype)?);
        }
        let mid_res = decode_f32_slice(
            &out.outputs[&graph.outputs[CONTROLNET_UNION_NUM_DOWN_RESIDUALS]],
            self.dtype,
        )?;

        Ok(ControlNetResiduals {
            down_block_res_samples: down_res,
            mid_block_res_sample: mid_res,
            batch,
            h0,
            w0,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use strassen::{DitArchitecture, SmArch};
    use strassen::engine::Engine;
    use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Location, Tensor as TfTensor};

    use super::*;
    use crate::{SdxlUnet, deterministic_f32_vec};

    fn mini_controlnet_config() -> ControlNetUnionConfig {
        ControlNetUnionConfig {
            in_channels: 4,
            conditioning_channels: 3,
            conditioning_embedding_out_channels: vec![4, 8],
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

        for mode in ControlNetUnionMode::ALL {
            assert_eq!(ControlNetUnionMode::parse(mode.name()).unwrap(), mode);
            assert!(mode.is_supported_by(CONTROLNET_UNION_NUM_TYPES));
        }
        assert!(!ControlNetUnionMode::Inpaint.is_supported_by(CONTROLNET_UNION_BASE_NUM_TYPES));
        assert!(ControlNetUnionMode::Pose.is_supported_by(CONTROLNET_UNION_BASE_NUM_TYPES));
        assert!(ControlNetUnionMode::parse("unknown_mode").is_err());

        let pose = build_control_type_vector(&[ControlNetUnionMode::Pose], 8).unwrap();
        assert_eq!(pose, vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let inpaint = build_control_type_vector(&[ControlNetUnionMode::Inpaint], 8).unwrap();
        assert_eq!(inpaint, vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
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
        assert!(build_control_type_vector(&[ControlNetUnionMode::Inpaint], 6).is_err());

        let encoded = encode_control_type_embedding_bf16(&multi, 256, 2);
        assert_eq!(encoded.len(), 2 * 8 * 256 * 2);
    }

    #[test]
    fn control_image_preprocessing_bicubic_and_inpaint_alpha_zeroing() {
        let rgb = vec![255u8, 128, 0, 255, 128, 0, 255, 128, 0, 255, 128, 0];
        let chw = preprocess_control_rgb_u8(&rgb, 2, 2, 4, 4).unwrap();
        assert_eq!(chw.len(), 3 * 4 * 4);
        for i in 0..16 {
            assert!((chw[i] - 1.0).abs() < 1e-5);
            assert!((chw[16 + i] - 128.0 / 255.0).abs() < 1e-5);
            assert!(chw[32 + i].abs() < 1e-5);
        }

        let rgba = vec![
            200u8, 100, 50, 255, 200, 100, 50, 0, 200, 100, 50, 200, 200, 100, 50, 100,
        ];
        let (ctrl_rgb, redraw) = preprocess_control_inpaint_rgba_u8(&rgba, 2, 2, 2, 2).unwrap();
        assert_eq!(redraw, vec![0.0, 1.0, 0.0, 1.0]);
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
        let (expected, groups) = ControlNetUnionModel::derive_manifest(&cfg);
        assert_eq!(expected.len(), CONTROLNET_UNION_PROMAX_TENSOR_COUNT);
        assert_eq!(groups.len(), 7);

        let mut map = BTreeMap::new();
        for t in &expected {
            assert!(
                map.insert(t.key.clone(), t.shape.clone()).is_none(),
                "duplicate key: {}",
                t.key
            );
        }
        assert_eq!(map.len(), 863);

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
            assert_eq!(map.get(key).map(Vec::as_slice), Some(shape), "mismatch for key {key}");
        }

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
    }

    #[test]
    fn tiny_controlnet_union_forward_and_unet_residual_injection_invariants() {
        let cn_cfg = mini_controlnet_config();
        let unet_cfg = mini_unet_config();
        let batch = 2usize;
        let (h0, w0) = (4usize, 4usize);
        let (img_h, img_w) = (8usize, 8usize);
        let text_tokens = 3usize;
        let timestep = 500.0;

        let engine = Engine::cpu(SmArch::Sm89);
        let mut unet = SdxlUnet::synthetic(unet_cfg.clone(), Arc::clone(&engine), 101).unwrap();
        let mut cn = ControlNetUnionModel::synthetic(cn_cfg.clone(), Arc::clone(&engine), 202).unwrap();

        let prompt_f32 = deterministic_f32_vec(11, batch * text_tokens * 8, 0.15);
        let add_f32 = deterministic_f32_vec(12, batch * 20, 0.15);
        let sample_single = deterministic_f32_vec(13, 4 * h0 * w0, 0.35);
        let mut sample_batch = Vec::with_capacity(sample_single.len() * batch);
        for _ in 0..batch {
            sample_batch.extend_from_slice(&sample_single);
        }
        let cond_img_a: Vec<f32> = deterministic_f32_vec(14, 3 * img_h * img_w, 0.4)
            .into_iter()
            .map(|v| (v + 0.5).clamp(0.0, 1.0))
            .collect();
        let cond_img_b: Vec<f32> = deterministic_f32_vec(15, 3 * img_h * img_w, 0.4)
            .into_iter()
            .map(|v| (v + 0.5).clamp(0.0, 1.0))
            .collect();

        // 1. Baseline UNet vs `residuals = None` — bit-exact!
        let out_fwd_f32 = unet
            .forward(&sample_batch, batch, h0, w0, timestep, &prompt_f32, text_tokens, &add_f32)
            .unwrap();
        let out_none_f32 = unet
            .forward_with_conditioning(
                &sample_batch,
                batch,
                h0,
                w0,
                timestep,
                &prompt_f32,
                text_tokens,
                &add_f32,
                None,
                None,
                None,
                None,
            )
            .unwrap();
        assert_eq!(out_fwd_f32, out_none_f32);

        // 2. Zero-initialized zero-convs == `None` residuals bit-exact!
        let mut zero_overrides = BTreeMap::new();
        for w in ControlNetUnionModel::expected_tensors_for(&cn_cfg) {
            if w.key.starts_with("controlnet_down_blocks.")
                || w.key.starts_with("controlnet_mid_block.")
            {
                let numel: usize = w.shape.iter().map(|&d| d as usize).product();
                zero_overrides.insert(w.key, vec![0u8; numel * 2]);
            }
        }
        assert_eq!(zero_overrides.len(), 20);
        let mut zero_cn = ControlNetUnionModel::from_host_bf16_overrides(
            cn_cfg.clone(),
            zero_overrides,
            Arc::clone(&engine),
            202,
        )
        .unwrap();
        let cond_zero = ControlNetCondition::from_chw_f32(
            ControlNetUnionMode::Canny,
            &cond_img_a,
            img_h,
            img_w,
            1.0,
        );
        let zero_res = zero_cn
            .forward(
                &sample_batch,
                batch,
                h0,
                w0,
                timestep,
                &prompt_f32,
                text_tokens,
                &add_f32,
                &[cond_zero],
            )
            .unwrap();
        assert_eq!(zero_res.down_block_res_samples.len(), 9);
        for r in &zero_res.down_block_res_samples {
            assert!(r.iter().all(|&v| v == 0.0));
        }
        assert!(zero_res.mid_block_res_sample.iter().all(|&v| v == 0.0));
        let out_zero = unet
            .forward_with_conditioning(
                &sample_batch,
                batch,
                h0,
                w0,
                timestep,
                &prompt_f32,
                text_tokens,
                &add_f32,
                Some(&zero_res),
                None,
                None,
                None,
            )
            .unwrap();
        assert_eq!(out_zero, out_fwd_f32);

        // 3. Non-zero residuals scale linearly with conditioning_scale and shift BOTH CFG batch rows!
        let mut run_scaled = |scale: f32| -> (Vec<f32>, Vec<f32>, Vec<f32>) {
            let cond = ControlNetCondition::from_chw_f32(
                ControlNetUnionMode::Depth,
                &cond_img_a,
                img_h,
                img_w,
                scale,
            );
            let res = cn
                .forward(
                    &sample_batch,
                    batch,
                    h0,
                    w0,
                    timestep,
                    &prompt_f32,
                    text_tokens,
                    &add_f32,
                    &[cond],
                )
                .unwrap();
            let out = unet
                .forward_with_conditioning(
                    &sample_batch,
                    batch,
                    h0,
                    w0,
                    timestep,
                    &prompt_f32,
                    text_tokens,
                    &add_f32,
                    Some(&res),
                    None,
                    None,
                    None,
                )
                .unwrap();
            (res.down_block_res_samples[0].clone(), res.mid_block_res_sample.clone(), out)
        };
        let (res0_half, mid_half, out_half) = run_scaled(0.5);
        let (res0_full, mid_full, out_full) = run_scaled(1.0);
        let (res0_double, _, out_double) = run_scaled(2.0);

        for (&a, &b) in res0_half.iter().zip(res0_full.iter()) {
            assert!((b - 2.0 * a).abs() <= 0.02 * b.abs().max(1e-2));
        }
        for (&a, &b) in mid_half.iter().zip(mid_full.iter()) {
            assert!((b - 2.0 * a).abs() <= 0.02 * b.abs().max(1e-2));
        }
        for (&a, &b) in res0_full.iter().zip(res0_double.iter()) {
            assert!((b - 2.0 * a).abs() <= 0.02 * b.abs().max(1e-2));
        }

        let row_len = 4 * h0 * w0;
        for row in 0..batch {
            let base_row = &out_fwd_f32[row * row_len..(row + 1) * row_len];
            let half_row = &out_half[row * row_len..(row + 1) * row_len];
            let full_row = &out_full[row * row_len..(row + 1) * row_len];
            let double_row = &out_double[row * row_len..(row + 1) * row_len];
            let diff_half: f32 = base_row.iter().zip(half_row).map(|(a, b)| (b - a).abs()).sum();
            let diff_full: f32 = base_row.iter().zip(full_row).map(|(a, b)| (b - a).abs()).sum();
            let diff_double: f32 = base_row.iter().zip(double_row).map(|(a, b)| (b - a).abs()).sum();
            assert!(diff_half > 1e-3);
            assert!(diff_full > diff_half && diff_double > diff_full);
        }

        // 4. Multi-control fusion (Pose + Inpaint simultaneously) + guess_mode
        let c1 = ControlNetCondition::from_chw_f32(ControlNetUnionMode::Pose, &cond_img_a, img_h, img_w, 0.7);
        let c2 = ControlNetCondition::from_chw_f32(ControlNetUnionMode::Inpaint, &cond_img_b, img_h, img_w, 0.9);
        let multi_res = cn
            .forward(
                &sample_batch,
                batch,
                h0,
                w0,
                timestep,
                &prompt_f32,
                text_tokens,
                &add_f32,
                &[c1, c2],
            )
            .unwrap();
        let out_multi = unet
            .forward_with_conditioning(
                &sample_batch,
                batch,
                h0,
                w0,
                timestep,
                &prompt_f32,
                text_tokens,
                &add_f32,
                Some(&multi_res),
                None,
                None,
                None,
            )
            .unwrap();
        assert!(out_multi.iter().all(|v| v.is_finite()));
        assert_ne!(out_multi, out_fwd_f32);

        let c_guess = ControlNetCondition::from_chw_f32(ControlNetUnionMode::Sketch, &cond_img_a, img_h, img_w, 1.0);
        let guess_res = cn
            .forward_with_options(
                &sample_batch,
                batch,
                h0,
                w0,
                timestep,
                &prompt_f32,
                text_tokens,
                &add_f32,
                &[c_guess],
                true,
                false,
            )
            .unwrap();
        assert!(guess_res.mid_block_res_sample.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn spatial_mean_attention_parity_and_config_edge_cases() {
        assert_eq!(spatial_mean_head_dims(320), (2, 160));
        let mut backend = CudaExecBackend::new(Engine::cpu(SmArch::Sm89));
        let budget = default_hw_budget(1);
        let resolver = MemoryWeightResolver::new();
        for &(b, c, h, w) in &[(2usize, 320usize, 4usize, 4usize), (2, 4, 3, 5), (1, 4, 1, 1)] {
            let vals = deterministic_f32_vec(71 ^ (c as u64), b * c * h * w, 1.5);
            let (h_att, d_att) = spatial_mean_head_dims(c);
            let inputs = [
                ("x", TensorDesc::new(vec![b, c, h, w], DType::Bf16, Layout::Nchw)),
                ("zq", TensorDesc::contiguous(vec![b, 1, h_att, d_att], DType::Bf16)),
            ];
            let graph = Net::record(&inputs, &resolver, |net, xs| {
                spatial_mean_nchw_net(net, xs[0], xs[1])
            })
            .unwrap();
            let ladder = compile_plan_for(&graph, &backend, &budget).unwrap();
            let mut in_map = BTreeMap::new();
            in_map.insert(graph.inputs[0], encode_f32_slice(&vals, DType::Bf16));
            in_map.insert(
                graph.inputs[1],
                encode_f32_slice(&vec![0.0_f32; b * h_att * d_att], DType::Bf16),
            );
            let (out, _) = run_plan_ladder(&graph, &ladder, &mut backend, &in_map).unwrap();
            let got = decode_f32_slice(&out.outputs[&graph.outputs[0]], DType::Bf16).unwrap();
            let hw = h * w;
            for bi in 0..b {
                for ci in 0..c {
                    let base = (bi * c + ci) * hw;
                    let expected =
                        vals[base..base + hw].iter().map(|&v| f64::from(v)).sum::<f64>() as f32
                            / (hw as f32);
                    let actual = got[bi * c + ci];
                    assert!(
                        (expected - actual).abs() <= 0.02 * expected.abs().max(0.1),
                        "spatial_mean ({b},{c},{h},{w}) [{bi},{ci}]: expected={expected}, got={actual}"
                    );
                }
            }
        }

        // Stale v1 JSON `num_control_type: 6` is overridden by ProMax `task_embedding` [8, 320]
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

        assert!(preprocess_control_rgb_u8(&[0u8; 3], 1, 1, usize::MAX, 2).is_err());
        assert!(preprocess_control_inpaint_rgba_u8(&[0u8; 4], 1, 1, usize::MAX, 2).is_err());
    }
}
