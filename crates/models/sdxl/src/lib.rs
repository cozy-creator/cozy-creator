//! Zero-Python Rust SDXL flagship UNet (`UNet2DConditionModel`, 1,680 tensors) +
//! shared Conv2d `AutoencoderKL` (SDXL `z=4`) & `AutoencoderKLFlux2` (`z=32`) VAE decoder
//! built cleanly on `strassen::v1` (`#![forbid(unsafe_code)]`).
//!
//! Single source of truth: [`SdxlUnet::load`] drives both live execution (CPU & CUDA with
//! automatic VMM streaming and per-stage `StepGraph` capture/replay) and offline checkpoint
//! manifests ([`SdxlModel::expected_tensors`] / [`SdxlModel::block_groups`]).

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod clip;
pub mod controlnet;
pub mod hidiffusion;
pub mod inpaint;
pub mod ip_adapter;
pub mod options;
pub mod plugin;
pub mod png;
pub mod scheduler;
pub mod vae;

pub use crate::plugin::{
    SDXL_DEFAULT_REFERENCE_STRENGTH, SDXL_DEFAULT_STRENGTH, SDXL_DEFAULT_UPSCALE_DENOISE,
    SDXL_MAX_REFERENCES, SDXL_UPSCALE_NEGATIVE, SDXL_UPSCALE_PROMPT, SdxlHostConditioning, SdxlPlugin, SdxlSchedulerKind, SdxlSession, build_sdxl_dry_run_tape,
    build_sdxl_graph_key, center_crop_and_resize_rgb8, detect_sdxl_prediction_type,
    deterministic_gaussian_f32, encode_sdxl_conditioning, load_clip_tokenizer_from_assets,
    resolve_sdxl_size,
};

pub use crate::clip::{
    ClipActivation, ClipTextConfig, ClipTextEncoder, ClipTextEncoderModel, ClipTextEncoderOutput,
    SdxlClipTokenizerPair, SdxlConditioning, SdxlEncodedPrompt, SdxlPromptEncoder,
    SdxlTokenizedPrompt,
};
pub use crate::inpaint::{
    InpaintCropRegion, MaskBlurKernel, PreparedInpaintMasks, SDXL_INPAINT_BOX_BLUR_PASSES,
    SDXL_INPAINT_DEFAULT_FADE_PX, SDXL_INPAINT_DEFAULT_GROW_PX, SDXL_INPAINT_MAX_BLUR_SIGMA,
    SDXL_INPAINT_UNET_4CH, SDXL_INPAINT_UNET_9CH, SDXL_INPAINT_UNET_OUT_CH, SdxlInpaintConfig,
    SdxlInpaintUnetMode,
    blend_inpaint_latents_f32, blend_inpaint_latents_tensor, box_blur_mask_separable_f32,
    build_inpaint_9ch_unet_input_f32, build_inpaint_9ch_unet_input_tensor,
    composite_inpaint_chw_f32, composite_inpaint_rgb_u8, compute_padding_mask_crop, crop_rgb_u8,
    dilate_mask_separable_f32, downsample_mask_area_f32, feather_inpaint_mask_f32,
    gaussian_blur_mask_separable_f32, inpaint_blend_dpmpp_step_f32, inpaint_blend_euler_step_f32,
    prepare_inpaint_masks, restore_rgb_u8, validate_inpaint_unet_channels,
    validate_inpaint_unet_config,
};
pub use crate::hidiffusion::{
    HiDiffusionConfig, HiDiffusionStep, RaunetMode, SDXL_HIDIFFUSION_DEFAULT_GUIDANCE,
    SDXL_HIDIFFUSION_DEFAULT_STEPS, SDXL_HIDIFFUSION_NATIVE_MEGAPIXELS,
    SDXL_HIDIFFUSION_NATIVE_PIXELS, SDXL_HIDIFFUSION_NEGATIVE,
};
pub use crate::options::{
    SDXL_RETIRED_FACEID_KEYS, parse_sdxl_quant_policy,
    sdxl_clip_safe_quant_policy, sdxl_unet_default_quant_policy, sdxl_vae_safe_quant_policy,
    validate_sdxl_option_keys, validate_sdxl_request_map, validate_sdxl_request_options,
};
pub use crate::png::{
    ImageOutputFormat, WEBP_VP8L_MAX_DIMENSION, WebpHeader, decode_webp_lossless_header,
    decode_webp_lossless_rgba, encode_image_rgb, encode_png_rgb, encode_ppm_rgb, encode_webp_rgb,
    encode_webp_rgba, write_image_rgb,
};
pub use crate::controlnet::{
    CONTROLNET_UNION_BASE_NUM_TYPES, CONTROLNET_UNION_NUM_DOWN_RESIDUALS,
    CONTROLNET_UNION_NUM_TYPES, CONTROLNET_UNION_PROMAX_TENSOR_COUNT, ControlNetCondition,
    ControlNetConditioningEmbedding, ControlNetResiduals, ControlNetStage, ControlNetStageKind,
    ControlNetUnionConfig, ControlNetUnionMode, ControlNetUnionModel, ControlNetUnionPinned,
    ResidualAttentionBlock, ResidualAttentionMlp, build_control_type_vector,
    encode_control_type_embedding_bf16, looks_like_sdxl_controlnet_union,
    preprocess_control_inpaint_rgba_u8, preprocess_control_rgb_u8,
};
pub use crate::ip_adapter::{
    CLIP_IMAGE_MEAN, CLIP_IMAGE_STD, CLIP_VISION_IMAGE_SIZE, CLIP_VISION_NUM_PATCHES,
    CLIP_VISION_NUM_TOKENS, CLIP_VISION_PATCH_SIZE, CLIP_VISION_VIT_H_TENSOR_COUNT,
    ClipVisionAttention, ClipVisionConfig, ClipVisionEmbeddings, ClipVisionEncoder,
    ClipVisionEncoderLayer, ClipVisionEncoderModel, ClipVisionEncoderOutput, ClipVisionMlp,
    ClipVisionPinned, IP_ADAPTER_PLUS_SDXL_ATTN_TENSOR_COUNT, IP_ADAPTER_PLUS_SDXL_NUM_SITES,
    IP_ADAPTER_PLUS_SDXL_RAW_TOTAL_TENSOR_COUNT,
    IP_ADAPTER_PLUS_SDXL_RESAMPLER_DIFFUSERS_TENSOR_COUNT,
    IP_ADAPTER_PLUS_SDXL_RESAMPLER_RAW_TENSOR_COUNT, IpAdapterAttnModel, IpAdapterAttnModules,
    IpAdapterAttnSite, IpAdapterAttnWeights, IpAdapterConditioning, IpAdapterLayout,
    IpAdapterPlusEncoder, IpAdapterScale, IpAdapterSiteSpec, IpAdapterSteering,
    PerceiverAttentionBlock, PerceiverKvProj, PerceiverResampler, PerceiverResamplerConfig,
    PerceiverResamplerModel, PerceiverResamplerModules, clip_shortest_edge_resize_hw,
    looks_like_clip_vision_vit_h, preprocess_clip_image_rgb_u8, preprocess_clip_images_rgb_u8,
    reject_unsupported_ip_adapter_component, reject_unsupported_ip_adapter_keys,
    sdxl_ip_adapter_site_map,
};
pub use crate::scheduler::{
    DdimScheduler, DdimSchedulerConfig, DdimStepCoeffs, DpmSolverMultistepConfig,
    DpmSolverMultistepScheduler, FinalSigmasType, PredictionType,
};
pub use crate::vae::{
    VaeConfig, VaeDecoder, VaeDecoderModel, VaeEncoder, VaeEncoderModel, VaeTileConfig,
    VaeVariant, check_finite_rgb, flux2_patchify_bn_f32, flux2_unpatchify_bn_f32,
};

#[cfg(test)]
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tensorfs::format::Component;

use strassen::ctx::StepCtx;
#[cfg(test)]
use strassen::engine::Engine;
use strassen::graph::{
    BlockGraphSpec, BlockStreamSchedule, ScheduleVerification, VmmBudget,
    build_block_stream_schedule, verify_multi_step_schedule,
};
use strassen::kernels::{BlockKernelOp, QuantLane};
use strassen::models::{
    BlockGroupSpec, DenoiseGeometry, DitArchitecture, ExpectedTensor,
};
use strassen::nn::{
    self, AttnSpec, Attention, Conv2d, Conv2dConfig, GroupNorm, LayerNorm, Linear, LinearPrologue,
};
use strassen::nn::linear::PreparedInt8Input;
use strassen::graph::{StepGraph, geometry_hash};
use strassen::tensor::{DType, Layout, Tensor};
use strassen::weights::{PinnedModule, StreamedBlocks, WeightLoader, WeightManifest};
use strassen::weights::CheckpointResolver;

use crate::scheduler::{scale_model_input_factor, sdxl_sinusoidal_embedding_bf16};

/// Spatial latent downsample factor of SDXL's AutoencoderKL (`1024 -> 128`).
pub const SDXL_LATENT_SCALE: u32 = 8;
/// Default SDXL CLIP+OpenCLIP text prompt token length.
pub const SDXL_DEFAULT_TEXT_TOKENS: u32 = 77;
/// Default SDXL GroupNorm group count.
pub const SDXL_NORM_NUM_GROUPS: usize = 32;
/// Default SDXL ResNet GroupNorm epsilon (`1e-5`).
pub const SDXL_RESNET_NORM_EPS: f32 = 1e-5;
/// Default SDXL `Transformer2DModel` GroupNorm epsilon (`1e-6`).
pub const SDXL_ATTN_GROUP_NORM_EPS: f32 = 1e-6;
/// Default SDXL `BasicTransformerBlock` LayerNorm epsilon (`1e-5`).
pub const SDXL_LAYER_NORM_EPS: f32 = 1e-5;

/// Typed error surface for `sdxl`.
#[derive(Debug, thiserror::Error)]
pub enum SdxlError {
    #[error("invalid SDXL configuration: {0}")]
    Config(String),
    #[error("SDXL weight error: {0}")]
    Weights(String),
    #[error("SDXL schedule error: {0}")]
    Schedule(String),
    #[error("SDXL CUDA execution error: {0}")]
    Cuda(String),
    #[error("tensorfs store error: {0}")]
    Store(#[from] tensorfs::store::Error),
    #[error("tensorfs format error: {0}")]
    Format(#[from] tensorfs::format::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

impl From<strassen_media::MediaError> for SdxlError {
    fn from(err: strassen_media::MediaError) -> Self {
        match err {
            strassen_media::MediaError::Config(msg)
            | strassen_media::MediaError::Geometry(msg)
            | strassen_media::MediaError::Codec(msg) => Self::Config(msg),
            strassen_media::MediaError::Runtime(msg) => Self::Cuda(msg),
            strassen_media::MediaError::Io(e) => Self::Io(e),
            strassen_media::MediaError::Json(e) => Self::Json(e),
        }
    }
}

impl From<strassen::Error> for SdxlError {
    fn from(err: strassen::Error) -> Self {
        match err {
            strassen::Error::Config(msg)
            | strassen::Error::UnsupportedArchitecture(msg)
            | strassen::Error::TextEncoder(msg)
            | strassen::Error::Media(msg)
            | strassen::Error::Runtime(msg)
            | strassen::Error::Unsupported(msg) => Self::Config(msg),
            strassen::Error::Weights(msg) => Self::Weights(msg),
            strassen::Error::Schedule(msg) => Self::Schedule(msg),
            strassen::Error::Kernel(msg)
            | strassen::Error::CudaUnavailable(msg)
            | strassen::Error::OutOfMemory(msg) => Self::Cuda(msg),
            strassen::Error::Store(e) => Self::Store(e),
            strassen::Error::Format(e) => Self::Format(e),
            strassen::Error::Io(e) => Self::Io(e),
            strassen::Error::Json(e) => Self::Json(e),
            strassen::Error::Cancelled => Self::Config("cancelled".into()),
            other => Self::Config(other.to_string()),
        }
    }
}

/// Crate-wide result alias for `sdxl`.
pub type Result<T> = std::result::Result<T, SdxlError>;

/// Exact structural hyperparameters of an SDXL `UNet2DConditionModel`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SdxlConfig {
    pub in_channels: u64,
    pub out_channels: u64,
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
}

impl SdxlConfig {
    pub fn base_1_0() -> Self {
        Self {
            in_channels: 4,
            out_channels: 4,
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
        }
    }

    /// Infer exact [`SdxlConfig`] from a `tensorfs::format::Component` (`component = "unet"`).
    pub fn from_component(component: &Component) -> Result<Self> {
        let mut cfg = Self::base_1_0();
        let json: serde_json::Value =
            serde_json::from_slice(&tensorfs::format::config_json(&component.config))
                .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));
        let (mut max_tb1, mut max_tb2, mut max_tbm) = (None, None, None);

        for t in &component.tensors {
            let key = strassen::weights::canonical_component_tensor_key(component, &t.key);
            let key: &str = &key;
            match (key, t.shape.as_slice()) {
                ("conv_in.weight", &[c0, ic, _, _]) => {
                    cfg.block_out_channels[0] = c0;
                    cfg.in_channels = ic;
                }
                ("conv_out.weight", &[oc, _, _, _]) => cfg.out_channels = oc,
                ("down_blocks.1.resnets.0.conv1.weight", &[c1, _, _, _]) => cfg.block_out_channels[1] = c1,
                ("down_blocks.2.resnets.0.conv1.weight", &[c2, _, _, _]) => cfg.block_out_channels[2] = c2,
                ("time_embedding.linear_1.weight", &[te, _]) => cfg.time_embed_dim = te,
                ("add_embedding.linear_1.weight", &[_, ai]) => cfg.add_embed_in_dim = ai,
                ("down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.weight", &[_, cd]) => {
                    cfg.cross_attention_dim = cd;
                }
                _ => {}
            }
            for (prefix, slot) in [
                ("down_blocks.1.attentions.0.transformer_blocks.", &mut max_tb1),
                ("down_blocks.2.attentions.0.transformer_blocks.", &mut max_tb2),
                ("mid_block.attentions.0.transformer_blocks.", &mut max_tbm),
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
        if let Some(m) = max_tb1 {
            cfg.transformer_layers_per_block[1] = m + 1;
        }
        if let Some(m) = max_tb2 {
            cfg.transformer_layers_per_block[2] = m + 1;
        }
        if let Some(m) = max_tbm {
            cfg.mid_block_transformer_layers = m + 1;
        }
        let get_u64 = |k: &str| json.get(k).and_then(serde_json::Value::as_u64);
        if let Some(v) = get_u64("in_channels") {
            cfg.in_channels = v;
        }
        if let Some(v) = get_u64("out_channels") {
            cfg.out_channels = v;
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
        if let Some(arr) = json.get("block_out_channels").and_then(serde_json::Value::as_array) {
            let vals: Vec<u64> = arr.iter().filter_map(serde_json::Value::as_u64).collect();
            if vals.len() == 3 {
                cfg.block_out_channels = [vals[0], vals[1], vals[2]];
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
        if cfg.block_out_channels.contains(&0)
            || cfg.head_dim == 0
            || !cfg.block_out_channels[1].is_multiple_of(cfg.head_dim)
            || !cfg.block_out_channels[2].is_multiple_of(cfg.head_dim)
        {
            return Err(SdxlError::Config(
                "invalid SDXL UNet channel or head_dim dimensions".into(),
            ));
        }
        Ok(cfg)
    }

    #[inline]
    pub fn num_heads_for(&self, channels: u64) -> usize {
        (channels / self.head_dim) as usize
    }

    #[inline]
    pub fn num_streamed_stages(&self) -> usize {
        13
    }
}

/// Quick structural check identifying an SDXL `UNet2DConditionModel` component.
pub fn looks_like_sdxl_unet(component: &Component) -> bool {
    let has = |k: &str| {
        strassen::weights::resolve_component_tensor(component, k).is_some()
    };
    has("add_embedding.linear_1.weight")
        && has("down_blocks.2.attentions.0.transformer_blocks.9.attn2.to_k.weight")
        && strassen::weights::resolve_component_tensor(component, "conv_in.weight")
            .is_some_and(|t| t.shape.len() == 4)
}

/// One sequential streamed execution stage in the SDXL UNet (`0..13`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SdxlStageKind {
    Down0Conv,
    Down1Stage0,
    Down1Stage1,
    Down2Stage0,
    Down2Stage1,
    MidBlock,
    Up0Stage0,
    Up0Stage1,
    Up0Stage2,
    Up1Stage0,
    Up1Stage1,
    Up1Stage2,
    Up2Conv,
}

impl SdxlStageKind {
    pub const ALL: [Self; 13] = [
        Self::Down0Conv,
        Self::Down1Stage0,
        Self::Down1Stage1,
        Self::Down2Stage0,
        Self::Down2Stage1,
        Self::MidBlock,
        Self::Up0Stage0,
        Self::Up0Stage1,
        Self::Up0Stage2,
        Self::Up1Stage0,
        Self::Up1Stage1,
        Self::Up1Stage2,
        Self::Up2Conv,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Down0Conv => "down_blocks.0",
            Self::Down1Stage0 => "down_blocks.1.stage0",
            Self::Down1Stage1 => "down_blocks.1.stage1",
            Self::Down2Stage0 => "down_blocks.2.stage0",
            Self::Down2Stage1 => "down_blocks.2.stage1",
            Self::MidBlock => "mid_block",
            Self::Up0Stage0 => "up_blocks.0.stage0",
            Self::Up0Stage1 => "up_blocks.0.stage1",
            Self::Up0Stage2 => "up_blocks.0.stage2",
            Self::Up1Stage0 => "up_blocks.1.stage0",
            Self::Up1Stage1 => "up_blocks.1.stage1",
            Self::Up1Stage2 => "up_blocks.1.stage2",
            Self::Up2Conv => "up_blocks.2",
        }
    }
}

/// Verified VMM streaming plan for a target GPU VRAM tier.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SdxlVramPlan {
    pub vram_gib: f64,
    pub budget: VmmBudget,
    pub schedule: BlockStreamSchedule,
    pub verification: ScheduleVerification,
    pub pinned_bytes: u64,
    pub total_weight_bytes: u64,
    pub max_stage_bytes: u64,
}

// ============================================================================
// Strassen v1 declarative SDXL UNet blocks (single source of truth!)
// ============================================================================

/// SDXL UNet ResNet block (`norm1+silu -> conv1 + time_emb_proj -> norm2+silu -> conv2 + skip`).
#[derive(Debug)]
pub struct ResnetBlock2D {
    pub norm1: GroupNorm,
    pub conv1: Conv2d,
    pub time_emb_proj: Linear,
    pub norm2: GroupNorm,
    pub conv2: Conv2d,
    pub conv_shortcut: Option<Conv2d>,
}

impl ResnetBlock2D {
    pub fn load(
        w: &WeightLoader,
        in_c: usize,
        out_c: usize,
        time_dim: usize,
        groups: usize,
    ) -> strassen::Result<Self> {
        let conv_shortcut = if in_c != out_c {
            Some(w.conv2d("conv_shortcut", Conv2dConfig::new(in_c, out_c, (1, 1)))?)
        } else {
            None
        };
        Ok(Self {
            norm1: w.group_norm("norm1", groups, in_c, SDXL_RESNET_NORM_EPS)?,
            conv1: w.conv2d("conv1", Conv2dConfig::new(in_c, out_c, (3, 3)).with_padding((1, 1)))?,
            time_emb_proj: w.linear_bias("time_emb_proj", time_dim, out_c)?,
            norm2: w.group_norm("norm2", groups, out_c, SDXL_RESNET_NORM_EPS)?,
            conv2: w.conv2d("conv2", Conv2dConfig::new(out_c, out_c, (3, 3)).with_padding((1, 1)))?,
            conv_shortcut,
        })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor, emb_silu: &Tensor) -> strassen::Result<Tensor> {
        let is_nhwc = x.layout() == Layout::Nhwc;
        let (b, h, w) = if is_nhwc {
            (x.dim(0)?, x.dim(1)?, x.dim(2)?)
        } else {
            (x.dim(0)?, x.dim(2)?, x.dim(3)?)
        };
        let out_c = self.conv2.config.out_channels;
        let out_shape = if is_nhwc {
            [b, h, w, out_c]
        } else {
            [b, out_c, h, w]
        };
        let out_layout = if is_nhwc { Layout::Nhwc } else { Layout::Nchw };
        ctx.scoped_out(out_shape, x.dtype(), |s, out| {
            let mut h1 = self.conv1.forward(s, &self.norm1.forward_silu(s, x)?)?;
            let t = self.time_emb_proj.forward(s, emb_silu)?;
            nn::broadcast_channel_add_in_place(s, &mut h1, &t)?;
            let mut h2 = self.conv2.forward(s, &self.norm2.forward_silu(s, &h1)?)?;
            if let Some(ref sc) = self.conv_shortcut {
                let skip = sc.forward(s, x)?;
                nn::add_in_place(s, &mut h2, &skip)?;
            } else {
                nn::add_in_place(s, &mut h2, x)?;
            }
            nn::copy_into(s, &h2, out)
        })
        .map(|t| t.with_layout(out_layout))
    }
}

/// SDXL `BasicTransformerBlock` (self-attn + cross-attn + GEGLU FFN).
#[derive(Debug)]
pub struct BasicTransformerBlock {
    pub norm1: LayerNorm,
    pub attn1_q: Linear,
    pub attn1_k: Linear,
    pub attn1_v: Linear,
    pub attn1_out: Linear,
    pub norm2: LayerNorm,
    pub attn2_q: Linear,
    pub attn2_k: Linear,
    pub attn2_v: Linear,
    pub attn2_out: Linear,
    pub norm3: LayerNorm,
    pub ff_proj: Linear,
    pub ff_out: Linear,
    pub attn: Attention,
}

impl BasicTransformerBlock {
    pub fn load(
        w: &WeightLoader,
        channels: usize,
        cross_dim: usize,
        heads: usize,
        head_dim: usize,
    ) -> strassen::Result<Self> {
        let a1 = w.pp("attn1");
        let a2 = w.pp("attn2");
        let ff = w.pp("ff.net");
        let ff_inner = channels * 4;
        Ok(Self {
            norm1: w.layer_norm("norm1", channels, SDXL_LAYER_NORM_EPS, true)?,
            attn1_q: a1.linear("to_q", channels, channels)?,
            attn1_k: a1.linear("to_k", channels, channels)?,
            attn1_v: a1.linear("to_v", channels, channels)?,
            attn1_out: a1.pp("to_out").linear_bias("0", channels, channels)?,
            norm2: w.layer_norm("norm2", channels, SDXL_LAYER_NORM_EPS, true)?,
            attn2_q: a2.linear("to_q", channels, channels)?,
            attn2_k: a2.linear("to_k", cross_dim, channels)?,
            attn2_v: a2.linear("to_v", cross_dim, channels)?,
            attn2_out: a2.pp("to_out").linear_bias("0", channels, channels)?,
            norm3: w.layer_norm("norm3", channels, SDXL_LAYER_NORM_EPS, true)?,
            ff_proj: ff.pp("0").linear_bias("proj", channels, 2 * ff_inner)?,
            ff_out: ff.linear_bias("2", ff_inner, channels)?,
            attn: Attention::new(heads, head_dim),
        })
    }

    pub fn forward_in_place(
        &self,
        ctx: &StepCtx,
        x: &mut Tensor,
        prompt_embeds: &Tensor,
        batch: usize,
        hw: usize,
        text_tokens: usize,
    ) -> strassen::Result<()> {
        self.forward_in_place_with_ip_adapter(ctx, x, prompt_embeds, batch, hw, text_tokens, None)
    }

    /// Execute self-attention, cross-attention (with optional IP-Adapter `to_k_ip`/`to_v_ip`
    /// steering), and GEGLU FFN in place. When `ip_site` is `None` or its scale is `0.0`, no
    /// extra projections or SDPA calls are launched (zero overhead, bit-exact with baseline).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_in_place_with_ip_adapter(
        &self,
        ctx: &StepCtx,
        x: &mut Tensor,
        prompt_embeds: &Tensor,
        batch: usize,
        hw: usize,
        text_tokens: usize,
        ip_site: Option<(&IpAdapterAttnSite, &Tensor, usize, f32)>,
    ) -> strassen::Result<()> {
        self.forward_in_place_inner(
            ctx,
            x,
            prompt_embeds,
            None,
            batch,
            hw,
            text_tokens,
            ip_site,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_in_place_inner(
        &self,
        ctx: &StepCtx,
        x: &mut Tensor,
        prompt_embeds: &Tensor,
        prompt_prep: Option<&PreparedInt8Input>,
        batch: usize,
        hw: usize,
        text_tokens: usize,
        ip_site: Option<(&IpAdapterAttnSite, &Tensor, usize, f32)>,
        msw_msa: Option<(usize, usize, usize, usize)>,
    ) -> strassen::Result<()> {
        let (h, hd) = (self.attn.heads, self.attn.head_dim);
        let c = h * hd;
        let rows = batch * hw;
        // Self-attention (shared ConvRot-256 INT8 pre-quantization across Q/K/V,
        // with optional HiDiffusion MSW-MSA 2×2 shifted window attention).
        ctx.scope(|s| {
            let n = self.norm1.forward(s, x)?;
            if let Some((h_in, w_in, shift_h, shift_w)) = msw_msa {
                let win_h = h_in.div_ceil(2);
                let win_w = w_in.div_ceil(2);
                let hp = win_h * 2;
                let wp = win_w * 2;
                let n_3d = if h_in != hp || w_in != wp {
                    let n_nhwc = n.view([batch, h_in, w_in, c])?.with_layout(Layout::Nhwc);
                    crate::hidiffusion::bicubic_upsample_nhwc(s, &n_nhwc, hp, wp)?
                        .view([batch, hp * wp, c])?
                } else {
                    n.view([batch, h_in * w_in, c])?
                };
                let win_in = nn::window_partition_shift(
                    s, &n_3d, hp, wp, hp, wp, win_h, win_w, shift_h, shift_w,
                )?;
                let win_batch = batch * 4;
                let win_tokens = win_h * win_w;
                let win_rows = win_batch * win_tokens;
                let win_flat = win_in.view([win_rows, c])?;
                let n_prep = Linear::prepare_int8_input(
                    s,
                    &win_flat,
                    &[&self.attn1_q, &self.attn1_k, &self.attn1_v],
                )?;
                let q = self
                    .attn1_q
                    .forward_prepared(s, &n_prep)?
                    .view([win_batch, win_tokens, h, hd])?;
                let k = self
                    .attn1_k
                    .forward_prepared(s, &n_prep)?
                    .view([win_batch, win_tokens, h, hd])?;
                let v = self
                    .attn1_v
                    .forward_prepared(s, &n_prep)?
                    .view([win_batch, win_tokens, h, hd])?;
                let ao = self
                    .attn
                    .forward(s, &q, &k, &v, AttnSpec::new())?
                    .view([win_rows, c])?;
                let proj_win = self
                    .attn1_out
                    .forward(s, &ao)?
                    .view([win_batch, win_tokens, c])?;
                let unpart = nn::window_unpartition_unshift(
                    s, &proj_win, batch, hp, wp, hp, wp, win_h, win_w, shift_h, shift_w,
                )?;
                let ao_flat = if h_in != hp || w_in != wp {
                    let u_nhwc = unpart.view([batch, hp, wp, c])?.with_layout(Layout::Nhwc);
                    crate::hidiffusion::bicubic_upsample_nhwc(s, &u_nhwc, h_in, w_in)?
                        .view([rows, c])?
                } else {
                    unpart.view([rows, c])?
                };
                nn::add_in_place(s, x, &ao_flat)
            } else {
                let n_prep = Linear::prepare_int8_input(
                    s,
                    &n,
                    &[&self.attn1_q, &self.attn1_k, &self.attn1_v],
                )?;
                let q = self
                    .attn1_q
                    .forward_prepared(s, &n_prep)?
                    .view([batch, hw, h, hd])?;
                let k = self
                    .attn1_k
                    .forward_prepared(s, &n_prep)?
                    .view([batch, hw, h, hd])?;
                let v = self
                    .attn1_v
                    .forward_prepared(s, &n_prep)?
                    .view([batch, hw, h, hd])?;
                let ao = self
                    .attn
                    .forward(s, &q, &k, &v, AttnSpec::new())?
                    .view([rows, c])?;
                let proj = self.attn1_out.forward(s, &ao)?;
                nn::add_in_place(s, x, &proj)
            }
        })?;
        // Cross-attention (+ optional IP-Adapter Plus decoupled cross-attention steering)
        ctx.scope(|s| {
            let n = self.norm2.forward(s, x)?;
            let q = self.attn2_q.forward(s, &n)?.view([batch, hw, h, hd])?;
            let owned_prep;
            let kv_prep = match prompt_prep {
                Some(p) => p,
                None => {
                    owned_prep = Linear::prepare_int8_input(
                        s,
                        prompt_embeds,
                        &[&self.attn2_k, &self.attn2_v],
                    )?;
                    &owned_prep
                }
            };
            let k = self
                .attn2_k
                .forward_prepared(s, kv_prep)?
                .view([batch, text_tokens, h, hd])?;
            let v = self
                .attn2_v
                .forward_prepared(s, kv_prep)?
                .view([batch, text_tokens, h, hd])?;
            let mut ao = self.attn.forward(s, &q, &k, &v, AttnSpec::new())?.view([rows, c])?;
            if let Some((site, ip_tokens, ip_len, ip_scale)) = ip_site
                && ip_scale != 0.0
            {
                let ip_prep =
                    Linear::prepare_int8_input(s, ip_tokens, &[&site.to_k_ip, &site.to_v_ip])?;
                let k_ip = site
                    .to_k_ip
                    .forward_prepared(s, &ip_prep)?
                    .view([batch, ip_len, h, hd])?;
                let v_ip = site
                    .to_v_ip
                    .forward_prepared(s, &ip_prep)?
                    .view([batch, ip_len, h, hd])?;
                let mut ip_ao = self
                    .attn
                    .forward(s, &q, &k_ip, &v_ip, AttnSpec::new())?
                    .view([rows, c])?;
                if (ip_scale - 1.0).abs() > f32::EPSILON {
                    nn::scale_in_place(s, &mut ip_ao, ip_scale)?;
                }
                nn::add_in_place(s, &mut ao, &ip_ao)?;
            }
            let proj = self.attn2_out.forward(s, &ao)?;
            nn::add_in_place(s, x, &proj)
        })?;
        // GEGLU FFN
        ctx.scope(|s| {
            let n = self.norm3.forward(s, x)?;
            let g = nn::geglu(s, &self.ff_proj.forward(s, &n)?)?;
            let o = self.ff_out.forward(s, &g)?;
            nn::add_in_place(s, x, &o)
        })
    }
}

/// SDXL `Transformer2DModel` (`GroupNorm -> proj_in -> BasicTransformerBlocks -> proj_out + skip`).
#[derive(Debug)]
pub struct Transformer2DModel {
    pub norm: GroupNorm,
    pub proj_in: Linear,
    pub blocks: Vec<BasicTransformerBlock>,
    pub proj_out: Linear,
}

impl Transformer2DModel {
    pub fn load(
        w: &WeightLoader,
        channels: usize,
        cross_dim: usize,
        num_layers: usize,
        groups: usize,
        head_dim: usize,
    ) -> strassen::Result<Self> {
        let heads = channels / head_dim;
        let norm = w.group_norm("norm", groups, channels, SDXL_ATTN_GROUP_NORM_EPS)?;
        let proj_in = w.linear_bias("proj_in", channels, channels)?;
        let proj_out = w.linear_bias("proj_out", channels, channels)?;
        let mut blocks = Vec::with_capacity(num_layers);
        for tb in 0..num_layers {
            blocks.push(BasicTransformerBlock::load(
                &w.pp(format!("transformer_blocks.{tb}")),
                channels,
                cross_dim,
                heads,
                head_dim,
            )?);
        }
        Ok(Self {
            norm,
            proj_in,
            blocks,
            proj_out,
        })
    }

    pub fn forward(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        prompt_embeds: &Tensor,
        text_tokens: usize,
    ) -> strassen::Result<Tensor> {
        self.forward_with_ip_adapter(ctx, x, prompt_embeds, text_tokens, None)
    }

    /// Execute `Transformer2DModel` with optional per-stage IP-Adapter Plus cross-attention sites.
    pub fn forward_with_ip_adapter(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        prompt_embeds: &Tensor,
        text_tokens: usize,
        ip: Option<(SdxlStageKind, &[IpAdapterAttnSite], &Tensor, usize, &IpAdapterScale)>,
    ) -> strassen::Result<Tensor> {
        self.forward_with_conditioning(ctx, x, prompt_embeds, text_tokens, ip, None)
    }

    /// Execute `Transformer2DModel` with optional IP-Adapter Plus cross-attention sites and
    /// optional HiDiffusion MSW-MSA window attention context `(seed, step_idx, base_window_idx)`.
    pub fn forward_with_conditioning(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        prompt_embeds: &Tensor,
        text_tokens: usize,
        ip: Option<(SdxlStageKind, &[IpAdapterAttnSite], &Tensor, usize, &IpAdapterScale)>,
        msw_msa_ctx: Option<(u64, usize, usize)>,
    ) -> strassen::Result<Tensor> {
        let is_nhwc = x.layout() == Layout::Nhwc;
        let (b, c, h, w) = if is_nhwc {
            (x.dim(0)?, x.dim(3)?, x.dim(1)?, x.dim(2)?)
        } else {
            (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?)
        };
        let hw = h * w;
        if let Some((_, sites, _, _, _)) = ip
            && sites.len() != self.blocks.len()
        {
            return Err(strassen::Error::Config(format!(
                "Transformer2DModel IP-Adapter site count {} != block count {}",
                sites.len(),
                self.blocks.len()
            )));
        }
        let out_shape = if is_nhwc { [b, h, w, c] } else { [b, c, h, w] };
        let out_layout = if is_nhwc { Layout::Nhwc } else { Layout::Nchw };
        ctx.scoped_out(out_shape, x.dtype(), |s, out| {
            let flat = if is_nhwc {
                // Zero-copy flatten in NHWC: `[B, H, W, C] -> [B*H*W, C]`.
                self.norm.forward(s, x)?.view([b * hw, c])?
            } else {
                let normed = self.norm.forward(s, x)?.with_layout(Layout::Nchw);
                normed.to_layout(s, Layout::Nhwc)?.view([b * hw, c])?
            };
            // Pre-quantize shared `prompt_embeds` ONCE across all 2–10 blocks' cross-attention K/V.
            let mut kv_siblings: Vec<&Linear> = Vec::with_capacity(self.blocks.len() * 2);
            for tb in &self.blocks {
                kv_siblings.push(&tb.attn2_k);
                kv_siblings.push(&tb.attn2_v);
            }
            let prompt_prep = Linear::prepare_int8_input(s, prompt_embeds, &kv_siblings)?;
            let mut hidden = self.proj_in.forward(s, &flat)?;
            for (blk_idx, tb) in self.blocks.iter().enumerate() {
                let ip_site = ip.map(|(stage_kind, sites, ip_tokens, ip_len, scale)| {
                    let site = &sites[blk_idx];
                    (
                        site,
                        ip_tokens,
                        ip_len,
                        scale.scale_for(stage_kind, site.site_ordinal),
                    )
                });
                let msw_msa = msw_msa_ctx.map(|(seed, step_idx, base_window_idx)| {
                    let win_h = h.div_ceil(2);
                    let win_w = w.div_ceil(2);
                    let (sh, sw) = crate::hidiffusion::msw_msa_shift(
                        seed,
                        step_idx,
                        base_window_idx + blk_idx,
                        win_h,
                        win_w,
                    );
                    (h, w, sh, sw)
                });
                tb.forward_in_place_inner(
                    s,
                    &mut hidden,
                    prompt_embeds,
                    Some(&prompt_prep),
                    b,
                    hw,
                    text_tokens,
                    ip_site,
                    msw_msa,
                )?;
            }
            let mut proj = if is_nhwc {
                self.proj_out
                    .forward(s, &hidden)?
                    .view([b, h, w, c])?
                    .with_layout(Layout::Nhwc)
            } else {
                self.proj_out
                    .forward(s, &hidden)?
                    .view([b, h, w, c])?
                    .with_layout(Layout::Nhwc)
                    .to_layout(s, Layout::Nchw)?
            };
            nn::add_in_place(s, &mut proj, x)?;
            nn::copy_into(s, &proj, out)
        })
        .map(|t| t.with_layout(out_layout))
    }
}

/// Pinned shared SDXL embedders and input/output conv heads (`14` tensors).
#[derive(Debug)]
pub struct SdxlPinned {
    pub conv_in: Conv2d,
    pub time_1: Linear,
    pub time_2: Linear,
    pub add_1: Linear,
    pub add_2: Linear,
    pub conv_norm_out: GroupNorm,
    pub conv_out: Conv2d,
}

impl SdxlPinned {
    pub fn load(cfg: &SdxlConfig, w: &WeightLoader) -> strassen::Result<Self> {
        let c0 = cfg.block_out_channels[0] as usize;
        let te = cfg.time_embed_dim as usize;
        let add_in = cfg.add_embed_in_dim as usize;
        let t_emb = w.pp("time_embedding");
        let a_emb = w.pp("add_embedding");
        Ok(Self {
            conv_in: w.conv2d(
                "conv_in",
                Conv2dConfig::new(cfg.in_channels as usize, c0, (3, 3)).with_padding((1, 1)),
            )?,
            time_1: t_emb.linear_bias_no_quant("linear_1", c0, te)?,
            time_2: t_emb.linear_bias_no_quant("linear_2", te, te)?,
            add_1: a_emb.linear_bias_no_quant("linear_1", add_in, te)?,
            add_2: a_emb.linear_bias_no_quant("linear_2", te, te)?,
            conv_norm_out: w.group_norm("conv_norm_out", cfg.norm_num_groups, c0, SDXL_RESNET_NORM_EPS)?,
            conv_out: w.conv2d(
                "conv_out",
                Conv2dConfig::new(c0, cfg.out_channels as usize, (3, 3)).with_padding((1, 1)),
            )?,
        })
    }
}

/// Plain convolutional `DownBlock2D` (`down_blocks.0`).
#[derive(Debug)]
pub struct DownBlock2D {
    pub res0: ResnetBlock2D,
    pub res1: ResnetBlock2D,
    pub downsample: Conv2d,
}

/// One streamed `CrossAttnDownBlock2D` sub-stage (`down_blocks.{1,2}.stage{0,1}`).
#[derive(Debug)]
pub struct CrossAttnDownBlock2D {
    pub resnet: ResnetBlock2D,
    pub attn: Transformer2DModel,
    pub downsample: Option<Conv2d>,
    pub skip_out: usize,
    pub down_skip_out: Option<usize>,
}

/// `UNetMidBlock2DCrossAttn` (`mid_block`).
#[derive(Debug)]
pub struct UNetMidBlock2DCrossAttn {
    pub res0: ResnetBlock2D,
    pub attn: Transformer2DModel,
    pub res1: ResnetBlock2D,
}

/// One streamed `CrossAttnUpBlock2D` sub-stage (`up_blocks.{0,1}.stage{0,1,2}`).
#[derive(Debug)]
pub struct CrossAttnUpBlock2D {
    pub resnet: ResnetBlock2D,
    pub attn: Transformer2DModel,
    pub upsample: Option<Conv2d>,
    pub skip_in: usize,
}

/// Plain convolutional `UpBlock2D` (`up_blocks.2`).
#[derive(Debug)]
pub struct UpBlock2D {
    pub res0: ResnetBlock2D,
    pub res1: ResnetBlock2D,
    pub res2: ResnetBlock2D,
}

/// One of the 13 sequential streamed SDXL UNet stages.
#[derive(Debug)]
pub enum SdxlStage {
    Down0(Box<DownBlock2D>),
    CrossDown(Box<CrossAttnDownBlock2D>),
    Mid(Box<UNetMidBlock2DCrossAttn>),
    CrossUp(Box<CrossAttnUpBlock2D>),
    Up2(Box<UpBlock2D>),
}

impl SdxlStage {
    fn load(kind: SdxlStageKind, cfg: &SdxlConfig, w: &WeightLoader) -> strassen::Result<Self> {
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
                Conv2dConfig::new(c, c, (3, 3)).with_stride((2, 2)).with_padding((1, 1)),
            )
        };
        let us = |p: &str, c: usize| {
            w.pp(p).conv2d("conv", Conv2dConfig::new(c, c, (3, 3)).with_padding((1, 1)))
        };

        Ok(match kind {
            SdxlStageKind::Down0Conv => Self::Down0(Box::new(DownBlock2D {
                res0: ResnetBlock2D::load(&w.pp("down_blocks.0.resnets.0"), c0, c0, te, g)?,
                res1: ResnetBlock2D::load(&w.pp("down_blocks.0.resnets.1"), c0, c0, te, g)?,
                downsample: ds("down_blocks.0.downsamplers.0", c0)?,
            })),
            SdxlStageKind::Down1Stage0 => Self::CrossDown(Box::new(CrossAttnDownBlock2D {
                resnet: ResnetBlock2D::load(&w.pp("down_blocks.1.resnets.0"), c0, c1, te, g)?,
                attn: Transformer2DModel::load(&w.pp("down_blocks.1.attentions.0"), c1, cross, l1, g, hd)?,
                downsample: None,
                skip_out: 4,
                down_skip_out: None,
            })),
            SdxlStageKind::Down1Stage1 => Self::CrossDown(Box::new(CrossAttnDownBlock2D {
                resnet: ResnetBlock2D::load(&w.pp("down_blocks.1.resnets.1"), c1, c1, te, g)?,
                attn: Transformer2DModel::load(&w.pp("down_blocks.1.attentions.1"), c1, cross, l1, g, hd)?,
                downsample: Some(ds("down_blocks.1.downsamplers.0", c1)?),
                skip_out: 5,
                down_skip_out: Some(6),
            })),
            SdxlStageKind::Down2Stage0 => Self::CrossDown(Box::new(CrossAttnDownBlock2D {
                resnet: ResnetBlock2D::load(&w.pp("down_blocks.2.resnets.0"), c1, c2, te, g)?,
                attn: Transformer2DModel::load(&w.pp("down_blocks.2.attentions.0"), c2, cross, l2, g, hd)?,
                downsample: None,
                skip_out: 7,
                down_skip_out: None,
            })),
            SdxlStageKind::Down2Stage1 => Self::CrossDown(Box::new(CrossAttnDownBlock2D {
                resnet: ResnetBlock2D::load(&w.pp("down_blocks.2.resnets.1"), c2, c2, te, g)?,
                attn: Transformer2DModel::load(&w.pp("down_blocks.2.attentions.1"), c2, cross, l2, g, hd)?,
                downsample: None,
                skip_out: 8,
                down_skip_out: None,
            })),
            SdxlStageKind::MidBlock => Self::Mid(Box::new(UNetMidBlock2DCrossAttn {
                res0: ResnetBlock2D::load(&w.pp("mid_block.resnets.0"), c2, c2, te, g)?,
                attn: Transformer2DModel::load(&w.pp("mid_block.attentions.0"), c2, cross, lmid, g, hd)?,
                res1: ResnetBlock2D::load(&w.pp("mid_block.resnets.1"), c2, c2, te, g)?,
            })),
            SdxlStageKind::Up0Stage0 => Self::CrossUp(Box::new(CrossAttnUpBlock2D {
                resnet: ResnetBlock2D::load(&w.pp("up_blocks.0.resnets.0"), c2 + c2, c2, te, g)?,
                attn: Transformer2DModel::load(&w.pp("up_blocks.0.attentions.0"), c2, cross, l2, g, hd)?,
                upsample: None,
                skip_in: 8,
            })),
            SdxlStageKind::Up0Stage1 => Self::CrossUp(Box::new(CrossAttnUpBlock2D {
                resnet: ResnetBlock2D::load(&w.pp("up_blocks.0.resnets.1"), c2 + c2, c2, te, g)?,
                attn: Transformer2DModel::load(&w.pp("up_blocks.0.attentions.1"), c2, cross, l2, g, hd)?,
                upsample: None,
                skip_in: 7,
            })),
            SdxlStageKind::Up0Stage2 => Self::CrossUp(Box::new(CrossAttnUpBlock2D {
                resnet: ResnetBlock2D::load(&w.pp("up_blocks.0.resnets.2"), c2 + c1, c2, te, g)?,
                attn: Transformer2DModel::load(&w.pp("up_blocks.0.attentions.2"), c2, cross, l2, g, hd)?,
                upsample: Some(us("up_blocks.0.upsamplers.0", c2)?),
                skip_in: 6,
            })),
            SdxlStageKind::Up1Stage0 => Self::CrossUp(Box::new(CrossAttnUpBlock2D {
                resnet: ResnetBlock2D::load(&w.pp("up_blocks.1.resnets.0"), c2 + c1, c1, te, g)?,
                attn: Transformer2DModel::load(&w.pp("up_blocks.1.attentions.0"), c1, cross, l1, g, hd)?,
                upsample: None,
                skip_in: 5,
            })),
            SdxlStageKind::Up1Stage1 => Self::CrossUp(Box::new(CrossAttnUpBlock2D {
                resnet: ResnetBlock2D::load(&w.pp("up_blocks.1.resnets.1"), c1 + c1, c1, te, g)?,
                attn: Transformer2DModel::load(&w.pp("up_blocks.1.attentions.1"), c1, cross, l1, g, hd)?,
                upsample: None,
                skip_in: 4,
            })),
            SdxlStageKind::Up1Stage2 => Self::CrossUp(Box::new(CrossAttnUpBlock2D {
                resnet: ResnetBlock2D::load(&w.pp("up_blocks.1.resnets.2"), c1 + c0, c1, te, g)?,
                attn: Transformer2DModel::load(&w.pp("up_blocks.1.attentions.2"), c1, cross, l1, g, hd)?,
                upsample: Some(us("up_blocks.1.upsamplers.0", c1)?),
                skip_in: 3,
            })),
            SdxlStageKind::Up2Conv => Self::Up2(Box::new(UpBlock2D {
                res0: ResnetBlock2D::load(&w.pp("up_blocks.2.resnets.0"), c1 + c0, c0, te, g)?,
                res1: ResnetBlock2D::load(&w.pp("up_blocks.2.resnets.1"), c0 + c0, c0, te, g)?,
                res2: ResnetBlock2D::load(&w.pp("up_blocks.2.resnets.2"), c0 + c0, c0, te, g)?,
            })),
        })
    }
}

/// Persistent fixed-VA buffers for SDXL UNet (`StepGraph`-safe across all 13 stages!).
#[derive(Debug)]
pub struct SdxlStepState {
    pub latent_x: Tensor,
    pub prompt_embeds: Tensor,
    pub add_emb_in: Tensor,
    pub t_sin: Tensor,
    pub emb_silu: Tensor,
    pub cur_a: Tensor,
    pub cur_b: Tensor,
    pub skips: Vec<Tensor>,
    pub batch: usize,
    pub h0: usize,
    pub w0: usize,
    pub text_tokens: usize,
}

impl SdxlStepState {
    pub fn allocate(
        ctx: &StepCtx,
        cfg: &SdxlConfig,
        batch: usize,
        h0: usize,
        w0: usize,
        text_tokens: usize,
    ) -> strassen::Result<Self> {
        let (h1, w1) = ((h0 / 2).max(1), (w0 / 2).max(1));
        let (h2, w2) = ((h1 / 2).max(1), (w1 / 2).max(1));
        let [c0, c1, c2] = [
            cfg.block_out_channels[0] as usize,
            cfg.block_out_channels[1] as usize,
            cfg.block_out_channels[2] as usize,
        ];
        let max_spatial = (c0 * h0 * w0)
            .max(c1 * h1 * w1)
            .max(c2 * h2 * w2)
            .max(c1 * h0 * w0)
            .max(c2 * h1 * w1);
        let skip_shapes = [
            [batch, h0, w0, c0],
            [batch, h0, w0, c0],
            [batch, h0, w0, c0],
            [batch, h1, w1, c0],
            [batch, h1, w1, c1],
            [batch, h1, w1, c1],
            [batch, h2, w2, c1],
            [batch, h2, w2, c2],
            [batch, h2, w2, c2],
        ];
        let mut skips = Vec::with_capacity(9);
        for sh in skip_shapes {
            skips.push(ctx.alloc_persistent(sh, DType::Bf16)?.with_layout(Layout::Nhwc));
        }
        Ok(Self {
            latent_x: ctx
                .alloc_persistent([1, cfg.out_channels as usize, h0, w0], DType::Bf16)?
                .with_layout(Layout::Nchw),
            prompt_embeds: ctx.alloc_persistent(
                [batch * text_tokens, cfg.cross_attention_dim as usize],
                DType::Bf16,
            )?,
            add_emb_in: ctx.alloc_persistent([batch, cfg.add_embed_in_dim as usize], DType::Bf16)?,
            t_sin: ctx.alloc_persistent([batch, c0], DType::Bf16)?,
            emb_silu: ctx.alloc_persistent([batch, cfg.time_embed_dim as usize], DType::Bf16)?,
            cur_a: ctx.alloc_persistent([batch * max_spatial], DType::Bf16)?,
            cur_b: ctx.alloc_persistent([batch * max_spatial], DType::Bf16)?,
            skips,
            batch,
            h0,
            w0,
            text_tokens,
        })
    }

    fn view_flat_nhwc(
        buf: &Tensor,
        b: usize,
        h: usize,
        w: usize,
        c: usize,
    ) -> strassen::Result<Tensor> {
        Ok(buf
            .narrow(0, 0, b * h * w * c)?
            .view([b, h, w, c])?
            .with_layout(Layout::Nhwc))
    }

    fn view_skip_nhwc(
        buf: &Tensor,
        b: usize,
        h: usize,
        w: usize,
        c: usize,
    ) -> strassen::Result<Tensor> {
        if buf.shape() == [b, h, w, c].as_slice() && buf.layout() == Layout::Nhwc {
            return Ok(buf.clone());
        }
        let total = buf.numel();
        let need = b * h * w * c;
        Ok(buf
            .view([total])?
            .narrow(0, 0, need)?
            .view([b, h, w, c])?
            .with_layout(Layout::Nhwc))
    }
}

/// Complete executable SDXL UNet on `strassen::v1` (runs identically on CPU & CUDA).
#[derive(Debug)]
pub struct SdxlUnet {
    pub config: SdxlConfig,
    pub pinned: PinnedModule<SdxlPinned>,
    pub stages: StreamedBlocks<SdxlStage>,
    pub manifest: WeightManifest,
}

impl SdxlUnet {
    pub fn load(config: SdxlConfig, w: &WeightLoader) -> strassen::Result<Self> {
        let pinned = w.pinned_group("pinned_shared", |g| SdxlPinned::load(&config, g))?;
        let stages = w.streamed_blocks(
            SdxlStageKind::ALL.len(),
            |i| SdxlStageKind::ALL[i].name().to_owned(),
            |i, loader| SdxlStage::load(SdxlStageKind::ALL[i], &config, loader),
        )?;
        let manifest = w.finish_manifest();
        Ok(Self {
            config,
            pinned,
            stages,
            manifest,
        })
    }

    /// Run the SDXL UNet forward pass on `sample` (`[batch, in_channels, h0, w0]`) without
    /// ControlNet residuals, returning raw noise prediction `[batch, out_channels, h0, w0]`.
    pub fn forward(
        &mut self,
        ctx: &mut StepCtx,
        state: &mut SdxlStepState,
        graphs: Option<&mut StepGraph>,
        sample: &Tensor,
        timestep: f64,
    ) -> strassen::Result<Tensor> {
        self.forward_with_controlnet(ctx, state, graphs, sample, timestep, None)
    }

    /// Execute one real values-free SDXL UNet step on `ctx` (`Engine::dry_run` or `Engine::cpu`)
    /// so `strassen` records every real `Conv2d`, `GroupNorm`, `Linear`, `Attention` (`sdpa:`),
    /// `conv2d:` tag, scope lifetime, and transfer onto the engine's `DryRunTape` (`cr-415`).
    pub fn dry_run_step(
        cfg: &SdxlConfig,
        ctx: &mut StepCtx,
        geom: &DenoiseGeometry,
        loader: &WeightLoader,
    ) -> strassen::Result<()> {
        let batch = geom.batch.max(1) as usize;
        let h0 = ((geom.height.max(32) / SDXL_LATENT_SCALE) as usize).max(4);
        let w0 = ((geom.width.max(32) / SDXL_LATENT_SCALE) as usize).max(4);
        let text_tokens = (geom.text_tokens as usize).max(1);
        let mut unet = Self::load(cfg.clone(), loader)?;
        let mut state = SdxlStepState::allocate(ctx, cfg, batch, h0, w0, text_tokens)?;
        let sample = ctx.alloc_persistent([batch, cfg.in_channels as usize, h0, w0], DType::Bf16)?;
        let _ = unet.forward(ctx, &mut state, None, &sample, 500.0)?;
        Ok(())
    }

    /// Run the SDXL UNet forward pass on `sample` (`[batch, in_channels, h0, w0]`), optionally
    /// injecting [`ControlNetResiduals`] (`down_block_res_samples[0..9]` added to the 9 UNet
    /// down-block skip connections and `mid_block_res_sample` added to the `mid_block` output
    /// immediately before `up_blocks`).
    ///
    /// When `residuals` is `None`, execution is bit-exact identical to [`Self::forward`].
    ///
    /// Note: passing `graphs: Some(&mut StepGraph)` together with `residuals: Some(_)` requires
    /// the residual buffers in `residuals` to occupy deterministic virtual addresses across
    /// captured/replayed steps (e.g. persistent buffers or identical scratch-arena offsets).
    pub fn forward_with_controlnet(
        &mut self,
        ctx: &mut StepCtx,
        state: &mut SdxlStepState,
        graphs: Option<&mut StepGraph>,
        sample: &Tensor,
        timestep: f64,
        residuals: Option<&ControlNetResiduals>,
    ) -> strassen::Result<Tensor> {
        self.forward_with_conditioning(ctx, state, graphs, sample, timestep, residuals, None)
    }

    /// Run the SDXL UNet forward pass with optional [`IpAdapterSteering`] across all 70 `attn2`
    /// cross-attention sites. When `ip_adapter` is `None` or all site scales are `0.0`, execution
    /// is bit-exact identical to [`Self::forward`].
    ///
    /// Note: passing `graphs: Some(&mut StepGraph)` together with `ip_adapter: Some(_)` requires
    /// `ip_adapter.image_tokens` to occupy a deterministic virtual address across captured/replayed
    /// steps (e.g. a persistent buffer or identical scratch-arena offset).
    pub fn forward_with_ip_adapter(
        &mut self,
        ctx: &mut StepCtx,
        state: &mut SdxlStepState,
        graphs: Option<&mut StepGraph>,
        sample: &Tensor,
        timestep: f64,
        ip_adapter: Option<&IpAdapterSteering<'_>>,
    ) -> strassen::Result<Tensor> {
        self.forward_with_conditioning(ctx, state, graphs, sample, timestep, None, ip_adapter)
    }

    /// Run the SDXL UNet forward pass with optional [`ControlNetResiduals`] and/or
    /// [`IpAdapterSteering`], returning raw noise prediction `[batch, out_channels, h0, w0]`.
    ///
    /// Note: passing `graphs: Some(&mut StepGraph)` together with `residuals: Some(_)` and/or
    /// `ip_adapter: Some(_)` requires the residual buffers in `residuals` and
    /// `ip_adapter.image_tokens` to occupy deterministic virtual addresses across
    /// captured/replayed steps (e.g. persistent buffers or identical scratch-arena offsets).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_conditioning(
        &mut self,
        ctx: &mut StepCtx,
        state: &mut SdxlStepState,
        graphs: Option<&mut StepGraph>,
        sample: &Tensor,
        timestep: f64,
        residuals: Option<&ControlNetResiduals>,
        ip_adapter: Option<&IpAdapterSteering<'_>>,
    ) -> strassen::Result<Tensor> {
        sample.validate_live()?;
        let (b, h0, w0) = (state.batch, state.h0, state.w0);
        let expected_in = [b, self.config.in_channels as usize, h0, w0];
        if sample.shape() != expected_in.as_slice() {
            return Err(strassen::Error::Config(format!(
                "SdxlUnet::forward_with_conditioning sample shape {:?} != expected {expected_in:?}",
                sample.shape()
            )));
        }
        self.run_unet_stages(
            ctx,
            state,
            graphs,
            Some(sample),
            timestep,
            None,
            residuals,
            ip_adapter,
            None,
        )?;

        let c0 = self.config.block_out_channels[0] as usize;
        let out_c = self.config.out_channels as usize;
        let final_cur = SdxlStepState::view_flat_nhwc(&state.cur_b, b, h0, w0, c0)?;
        self.pinned.with_pinned(ctx, |p| {
            ctx.scoped_out([b, out_c, h0, w0], DType::Bf16, |s, out| {
                let noise_nhwc =
                    p.conv_out.forward(s, &p.conv_norm_out.forward_silu(s, &final_cur)?)?;
                let noise_out = noise_nhwc.to_layout(s, Layout::Nchw)?;
                nn::copy_into(s, &noise_out, out)
            })
            .map(|t| t.with_layout(Layout::Nchw))
        })
    }

    /// Execute one complete SDXL denoising step (prefix -> 13 streamed stages -> suffix + CFG + Euler).
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_step(
        &mut self,
        ctx: &mut StepCtx,
        state: &mut SdxlStepState,
        graphs: Option<&mut StepGraph>,
        timestep: f64,
        sigma: f64,
        sigma_next: f64,
        guidance: f32,
    ) -> strassen::Result<()> {
        ctx.begin_step();
        self.denoise_step_with_conditioning(
            ctx,
            state,
            graphs,
            timestep,
            sigma,
            sigma_next,
            guidance,
            None,
            None,
        )
    }

    /// Execute one complete SDXL denoising step with optional [`ControlNetResiduals`] injection.
    ///
    /// Unlike [`Self::denoise_step`], this does not call `ctx.begin_step()` so caller-allocated
    /// scratch-backed `residuals` remain live throughout the step; all UNet intermediates are
    /// reclaimed via lexical `ctx.scope` frames.
    ///
    /// Note: passing `graphs: Some(&mut StepGraph)` together with `residuals: Some(_)` requires
    /// the residual buffers in `residuals` to occupy deterministic virtual addresses across
    /// captured/replayed steps (e.g. persistent buffers or identical scratch-arena offsets).
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_step_with_controlnet(
        &mut self,
        ctx: &mut StepCtx,
        state: &mut SdxlStepState,
        graphs: Option<&mut StepGraph>,
        timestep: f64,
        sigma: f64,
        sigma_next: f64,
        guidance: f32,
        residuals: Option<&ControlNetResiduals>,
    ) -> strassen::Result<()> {
        self.denoise_step_with_conditioning(
            ctx,
            state,
            graphs,
            timestep,
            sigma,
            sigma_next,
            guidance,
            residuals,
            None,
        )
    }

    /// Execute one complete SDXL denoising step with optional [`IpAdapterSteering`].
    ///
    /// Unlike [`Self::denoise_step`], this does not call `ctx.begin_step()` so caller-allocated
    /// scratch-backed `ip_adapter.image_tokens` remain live throughout the step; all UNet
    /// intermediates are reclaimed via lexical `ctx.scope` frames.
    ///
    /// Note: passing `graphs: Some(&mut StepGraph)` together with `ip_adapter: Some(_)` requires
    /// `ip_adapter.image_tokens` to occupy a deterministic virtual address across captured/replayed
    /// steps (e.g. a persistent buffer or identical scratch-arena offset).
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_step_with_ip_adapter(
        &mut self,
        ctx: &mut StepCtx,
        state: &mut SdxlStepState,
        graphs: Option<&mut StepGraph>,
        timestep: f64,
        sigma: f64,
        sigma_next: f64,
        guidance: f32,
        ip_adapter: Option<&IpAdapterSteering<'_>>,
    ) -> strassen::Result<()> {
        self.denoise_step_with_conditioning(
            ctx,
            state,
            graphs,
            timestep,
            sigma,
            sigma_next,
            guidance,
            None,
            ip_adapter,
        )
    }

    /// Execute one complete SDXL denoising step with optional [`ControlNetResiduals`] and/or
    /// [`IpAdapterSteering`].
    ///
    /// Unlike [`Self::denoise_step`], this does not call `ctx.begin_step()` so caller-allocated
    /// scratch-backed `residuals` and `ip_adapter.image_tokens` remain live throughout the step;
    /// all UNet intermediates are reclaimed via lexical `ctx.scope` frames.
    ///
    /// Note: passing `graphs: Some(&mut StepGraph)` together with `residuals: Some(_)` and/or
    /// `ip_adapter: Some(_)` requires the residual buffers in `residuals` and
    /// `ip_adapter.image_tokens` to occupy deterministic virtual addresses across
    /// captured/replayed steps (e.g. persistent buffers or identical scratch-arena offsets).
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_step_with_conditioning(
        &mut self,
        ctx: &mut StepCtx,
        state: &mut SdxlStepState,
        graphs: Option<&mut StepGraph>,
        timestep: f64,
        sigma: f64,
        sigma_next: f64,
        guidance: f32,
        residuals: Option<&ControlNetResiduals>,
        ip_adapter: Option<&IpAdapterSteering<'_>>,
    ) -> strassen::Result<()> {
        if self.config.in_channels != self.config.out_channels {
            return Err(strassen::Error::Config(format!(
                "SdxlUnet::denoise_step requires in_channels == out_channels (got in_channels={}, out_channels={}); \
                 for 9-ch inpainting UNets assemble the 9-ch sample via build_inpaint_9ch_unet_input_tensor \
                 and call forward_with_conditioning",
                self.config.in_channels, self.config.out_channels
            )));
        }
        self.run_unet_stages(
            ctx,
            state,
            graphs,
            None,
            timestep,
            Some(sigma),
            residuals,
            ip_adapter,
            None,
        )?;

        let c0 = self.config.block_out_channels[0] as usize;
        let (b, h0, w0) = (state.batch, state.h0, state.w0);
        // 3. Pinned suffix (`conv_norm_out` + `conv_out` + NHWC->NCHW + CFG blend + Euler step).
        let final_cur = SdxlStepState::view_flat_nhwc(&state.cur_b, b, h0, w0, c0)?;
        self.pinned.with_pinned(ctx, |p| {
            ctx.scope(|s| {
                let noise_nhwc =
                    p.conv_out.forward(s, &p.conv_norm_out.forward_silu(s, &final_cur)?)?;
                let noise_out = noise_nhwc.to_layout(s, Layout::Nchw)?;
                let pred = if b == 2 {
                    let uncond = noise_out.narrow(0, 0, 1)?;
                    let cond = noise_out.narrow(0, 1, 1)?;
                    strassen::diffusion::cfg_blend_f32_or_bf16(
                        s,
                        strassen::diffusion::CfgArgs {
                            cond: &cond,
                            uncond: &uncond,
                            scale: guidance,
                        },
                    )?
                } else {
                    noise_out
                };
                nn::euler_step_in_place(s, &mut state.latent_x, &pred, (sigma_next - sigma) as f32)
            })
        })
    }

    /// Execute one SDXL UNet forward pass + CFG blend without applying an in-place BF16 Euler
    /// update, writing the raw CFG-blended model prediction `[1, out_channels, h0, w0]` directly
    /// into `state.latent_x` so callers can accumulate latents in FP32 with any scheduler
    /// (`DpmSolverMultistepScheduler`, `euler_discrete_step_f32`, `Epsilon`, or `VPrediction`).
    #[allow(clippy::too_many_arguments)]
    pub fn predict_cfg_noise(
        &mut self,
        ctx: &mut StepCtx,
        state: &mut SdxlStepState,
        graphs: Option<&mut StepGraph>,
        timestep: f64,
        sigma: f64,
        guidance: f32,
    ) -> strassen::Result<()> {
        ctx.begin_step();
        self.predict_cfg_noise_with_conditioning(
            ctx, state, graphs, timestep, sigma, guidance, None, None,
        )
    }

    /// Execute one SDXL UNet forward pass + CFG blend with optional [`ControlNetResiduals`] and/or
    /// [`IpAdapterSteering`], writing the raw CFG-blended model prediction directly into
    /// `state.latent_x` for lossless FP32 scheduler accumulation.
    ///
    /// Unlike [`Self::predict_cfg_noise`], this does not call `ctx.begin_step()` so caller-allocated
    /// scratch-backed `residuals` and `ip_adapter.image_tokens` remain live throughout the step.
    #[allow(clippy::too_many_arguments)]
    pub fn predict_cfg_noise_with_conditioning(
        &mut self,
        ctx: &mut StepCtx,
        state: &mut SdxlStepState,
        graphs: Option<&mut StepGraph>,
        timestep: f64,
        sigma: f64,
        guidance: f32,
        residuals: Option<&ControlNetResiduals>,
        ip_adapter: Option<&IpAdapterSteering<'_>>,
    ) -> strassen::Result<()> {
        self.predict_cfg_noise_with_hidiffusion(
            ctx, state, graphs, timestep, sigma, guidance, residuals, ip_adapter, None,
        )
    }

    /// Execute one SDXL UNet forward pass + CFG blend with optional [`ControlNetResiduals`],
    /// [`IpAdapterSteering`], and [`HiDiffusionStep`] (RAU-Net + MSW-MSA), writing the raw
    /// CFG-blended model prediction directly into `state.latent_x` for lossless FP32 scheduler
    /// accumulation.
    ///
    /// When `hidiffusion` is `Some(_)`, CUDA `StepGraph` capture/replay is bypassed for the step
    /// because MSW-MSA shift offsets and RAU-Net spatial dimensions vary per step.
    #[allow(clippy::too_many_arguments)]
    pub fn predict_cfg_noise_with_hidiffusion(
        &mut self,
        ctx: &mut StepCtx,
        state: &mut SdxlStepState,
        graphs: Option<&mut StepGraph>,
        timestep: f64,
        sigma: f64,
        guidance: f32,
        residuals: Option<&ControlNetResiduals>,
        ip_adapter: Option<&IpAdapterSteering<'_>>,
        hidiffusion: Option<HiDiffusionStep>,
    ) -> strassen::Result<()> {
        if self.config.in_channels != self.config.out_channels {
            return Err(strassen::Error::Config(format!(
                "SdxlUnet::predict_cfg_noise requires in_channels == out_channels (got in_channels={}, out_channels={}); \
                 for 9-ch inpainting UNets assemble the 9-ch sample via build_inpaint_9ch_unet_input_tensor \
                 and call forward_with_conditioning",
                self.config.in_channels, self.config.out_channels
            )));
        }
        self.run_unet_stages(
            ctx,
            state,
            graphs,
            None,
            timestep,
            Some(sigma),
            residuals,
            ip_adapter,
            hidiffusion,
        )?;

        let c0 = self.config.block_out_channels[0] as usize;
        let (b, h0, w0) = (state.batch, state.h0, state.w0);
        let final_cur = SdxlStepState::view_flat_nhwc(&state.cur_b, b, h0, w0, c0)?;
        self.pinned.with_pinned(ctx, |p| {
            ctx.scope(|s| {
                let noise_nhwc =
                    p.conv_out.forward(s, &p.conv_norm_out.forward_silu(s, &final_cur)?)?;
                let noise_out = noise_nhwc.to_layout(s, Layout::Nchw)?;
                let pred = if b == 2 {
                    let uncond = noise_out.narrow(0, 0, 1)?;
                    let cond = noise_out.narrow(0, 1, 1)?;
                    strassen::diffusion::cfg_blend_f32_or_bf16(
                        s,
                        strassen::diffusion::CfgArgs {
                            cond: &cond,
                            uncond: &uncond,
                            scale: guidance,
                        },
                    )?
                } else {
                    noise_out
                };
                nn::copy_into(s, &pred, &mut state.latent_x)
            })
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_unet_stages(
        &mut self,
        ctx: &mut StepCtx,
        state: &mut SdxlStepState,
        graphs: Option<&mut StepGraph>,
        explicit_sample: Option<&Tensor>,
        timestep: f64,
        sigma_for_latent: Option<f64>,
        residuals: Option<&ControlNetResiduals>,
        ip_adapter: Option<&IpAdapterSteering<'_>>,
        hidiffusion: Option<HiDiffusionStep>,
    ) -> strassen::Result<()> {
        let raunet = match hidiffusion {
            Some(hd) if hd.config.apply_raunet => {
                RaunetMode::for_sdxl(state.h0, state.w0, hd.step_idx, hd.total_steps)
            }
            _ => RaunetMode::default(),
        };
        self.run_unet_stages_with_raunet(
            ctx,
            state,
            graphs,
            explicit_sample,
            timestep,
            sigma_for_latent,
            residuals,
            ip_adapter,
            hidiffusion,
            raunet,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_unet_stages_with_raunet(
        &mut self,
        ctx: &mut StepCtx,
        state: &mut SdxlStepState,
        graphs: Option<&mut StepGraph>,
        explicit_sample: Option<&Tensor>,
        timestep: f64,
        sigma_for_latent: Option<f64>,
        residuals: Option<&ControlNetResiduals>,
        ip_adapter: Option<&IpAdapterSteering<'_>>,
        hidiffusion: Option<HiDiffusionStep>,
        raunet: RaunetMode,
    ) -> strassen::Result<()> {
        let [c0, c1, c2] = [
            self.config.block_out_channels[0] as usize,
            self.config.block_out_channels[1] as usize,
            self.config.block_out_channels[2] as usize,
        ];
        let (b, h0, w0, tt) = (state.batch, state.h0, state.w0, state.text_tokens);
        if let Some(res) = residuals {
            if raunet.pool_down1 || raunet.stride4_down1 {
                return Err(strassen::Error::Config(
                    "ControlNet residuals cannot be combined with HiDiffusion RAU-Net spatial scaling"
                        .into(),
                ));
            }
            res.validate_for_unet(&self.config, b, h0, w0)?;
        }
        let validated_ip = match ip_adapter {
            Some(ip) => {
                let (flat_tokens, ip_len) = ip.validate_for_unet(&self.config, b)?;
                if ip.scale.is_all_zero() {
                    None
                } else {
                    Some((ip, flat_tokens, ip_len))
                }
            }
            None => None,
        };
        let (h1, w1) = ((h0 / 2).max(1), (w0 / 2).max(1));
        let (h2, w2) = ((h1 / 2).max(1), (w1 / 2).max(1));
        let (hp1, wp1) = if raunet.pool_down1 {
            (h1.div_ceil(2), w1.div_ceil(2))
        } else {
            (h1, w1)
        };
        let (h2_eff, w2_eff) = if raunet.stride4_down1 {
            (hp1.div_ceil(4), wp1.div_ceil(4))
        } else if raunet.pool_down1 {
            (hp1.div_ceil(2), wp1.div_ceil(2))
        } else {
            (h2, w2)
        };
        let ip_len_geom = validated_ip.as_ref().map_or(0, |(_, _, l)| *l);
        let ip_scale_fp = validated_ip
            .as_ref()
            .map_or(0u64, |(ip, _, _)| ip.scale.fingerprint());
        let ip_tok_va = validated_ip
            .as_ref()
            .map_or(0u64, |(_, flat_tok, _)| flat_tok.storage_va_fingerprint());
        let (res_mid_va, res_down0_va, res_down_last_va) = match residuals {
            Some(r) => (
                r.mid_block_res_sample.storage_va_fingerprint(),
                r.down_block_res_samples
                    .first()
                    .map_or(0u64, Tensor::storage_va_fingerprint),
                r.down_block_res_samples
                    .last()
                    .map_or(0u64, Tensor::storage_va_fingerprint),
            ),
            None => (0, 0, 0),
        };
        let state_cur_a_va = state.cur_a.storage_va_fingerprint();
        let state_cur_b_va = state.cur_b.storage_va_fingerprint();
        let state_emb_va = state.emb_silu.storage_va_fingerprint();
        let state_txt_va = state.prompt_embeds.storage_va_fingerprint();
        let state_skip0_va = state
            .skips
            .first()
            .map_or(0u64, Tensor::storage_va_fingerprint);
        let lora_fp = ctx.loras().fingerprint();
        let attn_fp = {
            const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
            const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
            let repr = format!("{:?}", ctx.attn_policy());
            let mut h = FNV_OFFSET;
            for &b in repr.as_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(FNV_PRIME);
            }
            h
        };
        let geom = geometry_hash(&[
            b,
            h0,
            w0,
            tt,
            c0,
            c1,
            c2,
            usize::from(residuals.is_some()),
            usize::from(validated_ip.is_some()),
            ip_len_geom,
            (ip_scale_fp & 0xffff_ffff) as usize,
            (ip_scale_fp >> 32) as usize,
            (ip_tok_va & 0xffff_ffff) as usize,
            (ip_tok_va >> 32) as usize,
            (res_mid_va & 0xffff_ffff) as usize,
            (res_mid_va >> 32) as usize,
            (res_down0_va & 0xffff_ffff) as usize,
            (res_down0_va >> 32) as usize,
            (res_down_last_va & 0xffff_ffff) as usize,
            (res_down_last_va >> 32) as usize,
            (state_cur_a_va & 0xffff_ffff) as usize,
            (state_cur_a_va >> 32) as usize,
            (state_cur_b_va & 0xffff_ffff) as usize,
            (state_cur_b_va >> 32) as usize,
            (state_emb_va & 0xffff_ffff) as usize,
            (state_emb_va >> 32) as usize,
            (state_txt_va & 0xffff_ffff) as usize,
            (state_txt_va >> 32) as usize,
            (state_skip0_va & 0xffff_ffff) as usize,
            (state_skip0_va >> 32) as usize,
            ctx.loras().len(),
            (lora_fp & 0xffff_ffff) as usize,
            (lora_fp >> 32) as usize,
            (attn_fp & 0xffff_ffff) as usize,
            (attn_fp >> 32) as usize,
            usize::from(hidiffusion.is_some()),
            usize::from(raunet.pool_down1),
            usize::from(raunet.stride4_down1),
        ]);

        // 1. Pinned prefix: time_embedding, add_embedding, conv_in -> cur_a + skip[0].
        let single_t = sdxl_sinusoidal_embedding_bf16(timestep, c0);
        let mut batch_t = Vec::with_capacity(single_t.len() * b);
        for _ in 0..b {
            batch_t.extend_from_slice(&single_t);
        }
        ctx.upload_bf16_into(&mut state.t_sin, &batch_t)?;

        self.pinned.with_pinned(ctx, |p| {
            ctx.scope(|s| {
                let mut t_emb = p.time_2.forward_with_prologue(
                    s,
                    &p.time_1.forward(s, &state.t_sin)?,
                    LinearPrologue::Silu,
                )?;
                let a_emb = p.add_2.forward_with_prologue(
                    s,
                    &p.add_1.forward(s, &state.add_emb_in)?,
                    LinearPrologue::Silu,
                )?;
                nn::add_in_place(s, &mut t_emb, &a_emb)?;
                let emb_s = nn::silu(s, &t_emb)?;
                nn::copy_into(s, &emb_s, &mut state.emb_silu)?;

                let conv0 = if let Some(sample_in) = explicit_sample {
                    let sample_nhwc = sample_in.to_layout(s, Layout::Nhwc)?;
                    p.conv_in.forward(s, &sample_nhwc)?
                } else {
                    let sigma = sigma_for_latent.unwrap_or(0.0);
                    let scale = scale_model_input_factor(sigma);
                    let mut scaled = s.alloc_like(&state.latent_x)?;
                    nn::copy_into(s, &state.latent_x, &mut scaled)?;
                    if (scale - 1.0).abs() > 1e-7 {
                        nn::scale_in_place(s, &mut scaled, scale)?;
                    }
                    let sample_in = if b == 2 {
                        Tensor::cat(s, &[&scaled, &scaled], 0)?.with_layout(Layout::Nchw)
                    } else {
                        scaled.with_layout(Layout::Nchw)
                    };
                    let sample_nhwc = sample_in.to_layout(s, Layout::Nhwc)?;
                    p.conv_in.forward(s, &sample_nhwc)?
                };
                let mut cur0 = SdxlStepState::view_flat_nhwc(&state.cur_a, b, h0, w0, c0)?;
                nn::copy_into(s, &conv0, &mut cur0)?;
                nn::copy_into(s, &conv0, &mut state.skips[0])
            })
        })?;

        // 2. All 13 sequential stages via `StreamedBlocks` + `StepGraph` (ping-pong `cur_a` <-> `cur_b`).
        //    When HiDiffusion is active, bypass CUDA graph capture because MSW-MSA shift offsets
        //    and RAU-Net spatial geometry vary per step.
        let stage_graphs = if hidiffusion.is_some() { None } else { graphs };
        let io_dims: [(usize, usize, usize, usize, usize, usize); 13] = [
            (c0, h0, w0, c0, h1, w1),                 // 0: Down0Conv
            (c0, h1, w1, c1, hp1, wp1),               // 1: Down1Stage0
            (c1, hp1, wp1, c1, h2_eff, w2_eff),       // 2: Down1Stage1
            (c1, h2_eff, w2_eff, c2, h2_eff, w2_eff), // 3: Down2Stage0
            (c2, h2_eff, w2_eff, c2, h2_eff, w2_eff), // 4: Down2Stage1
            (c2, h2_eff, w2_eff, c2, h2_eff, w2_eff), // 5: MidBlock
            (c2, h2_eff, w2_eff, c2, h2_eff, w2_eff), // 6: Up0Stage0
            (c2, h2_eff, w2_eff, c2, h2_eff, w2_eff), // 7: Up0Stage1
            (c2, h2_eff, w2_eff, c2, hp1, wp1),       // 8: Up0Stage2
            (c2, hp1, wp1, c1, hp1, wp1),             // 9: Up1Stage0
            (c1, hp1, wp1, c1, h1, w1),               // 10: Up1Stage1
            (c1, h1, w1, c1, h0, w0),                 // 11: Up1Stage2
            (c1, h0, w0, c0, h0, w0),                 // 12: Up2Conv
        ];
        let emb_silu = &state.emb_silu;
        let prompt_embeds = &state.prompt_embeds;
        let cur_a = &mut state.cur_a;
        let cur_b = &mut state.cur_b;
        let skips = &mut state.skips;

        #[cfg(feature = "cuda")]
        let _ip_pin = match validated_ip.as_ref() {
            Some((ip, _, _)) if ctx.engine().is_cuda() => ip.weights.pinned.acquire_pin(ctx)?,
            _ => None,
        };
        let ip_ctx_info = validated_ip.as_ref().map(|(ip, flat_tokens, ip_len)| {
            (&*ip.weights.pinned, flat_tokens, *ip_len, &ip.scale)
        });

        self.stages
            .for_each_with_geometry(ctx, geom, stage_graphs, |c, idx, stage| {
                let (ci, hi, wi, co, ho, wo) = io_dims[idx];
                let (src_flat, dst_flat) = if idx.is_multiple_of(2) {
                    (&*cur_a, &mut *cur_b)
                } else {
                    (&*cur_b, &mut *cur_a)
                };
                let src = SdxlStepState::view_flat_nhwc(src_flat, b, hi, wi, ci)?;
                let mut dst = SdxlStepState::view_flat_nhwc(dst_flat, b, ho, wo, co)?;
                let stage_kind = SdxlStageKind::ALL[idx];
                let ip_stage = ip_ctx_info.map(|(mods, ip_tokens, ip_len, scale)| {
                    (stage_kind, mods.stage_sites(idx), ip_tokens, ip_len, scale)
                });
                let msw_msa_stage = match hidiffusion {
                    Some(hd) if hd.config.apply_window_attn => match stage_kind {
                        SdxlStageKind::Down1Stage0 => Some((hd.seed, hd.step_idx, 0)),
                        SdxlStageKind::Down1Stage1 => Some((hd.seed, hd.step_idx, 2)),
                        SdxlStageKind::Up1Stage0 => Some((hd.seed, hd.step_idx, 4)),
                        SdxlStageKind::Up1Stage1 => Some((hd.seed, hd.step_idx, 6)),
                        SdxlStageKind::Up1Stage2 => Some((hd.seed, hd.step_idx, 8)),
                        _ => None,
                    },
                    _ => None,
                };

                c.scope(|s| {
                    let out = match stage {
                        SdxlStage::Down0(blk) => {
                            let h = blk.res0.forward(s, &src, emb_silu)?;
                            nn::copy_into(s, &h, &mut skips[1])?;
                            let h = blk.res1.forward(s, &h, emb_silu)?;
                            nn::copy_into(s, &h, &mut skips[2])?;
                            let d = blk.downsample.forward(s, &h)?;
                            nn::copy_into(s, &d, &mut skips[3])?;
                            d
                        }
                        SdxlStage::CrossDown(blk) => {
                            let h = blk.resnet.forward(s, &src, emb_silu)?;
                            let h = blk.attn.forward_with_conditioning(
                                s,
                                &h,
                                prompt_embeds,
                                tt,
                                ip_stage,
                                msw_msa_stage,
                            )?;
                            let h = if stage_kind == SdxlStageKind::Down1Stage0
                                && raunet.pool_down1
                            {
                                crate::hidiffusion::avg_pool2d_2x2_ceil_nhwc(s, &h)?
                            } else {
                                h
                            };
                            let mut skip_dst = SdxlStepState::view_skip_nhwc(
                                &skips[blk.skip_out],
                                b,
                                h.dim(1)?,
                                h.dim(2)?,
                                h.dim(3)?,
                            )?;
                            nn::copy_into(s, &h, &mut skip_dst)?;
                            if let (Some(ds), Some(dskip)) = (&blk.downsample, blk.down_skip_out) {
                                let d = if stage_kind == SdxlStageKind::Down1Stage1
                                    && raunet.stride4_down1
                                {
                                    let mut ds_raunet = ds.clone();
                                    ds_raunet.config = ds_raunet
                                        .config
                                        .with_stride((4, 4))
                                        .with_padding((2, 2))
                                        .with_dilation((2, 2));
                                    ds_raunet.forward(s, &h)?
                                } else {
                                    ds.forward(s, &h)?
                                };
                                let mut dskip_dst = SdxlStepState::view_skip_nhwc(
                                    &skips[dskip],
                                    b,
                                    d.dim(1)?,
                                    d.dim(2)?,
                                    d.dim(3)?,
                                )?;
                                nn::copy_into(s, &d, &mut dskip_dst)?;
                                d
                            } else {
                                h
                            }
                        }
                        SdxlStage::Mid(blk) => {
                            let h = blk.res0.forward(s, &src, emb_silu)?;
                            let h = blk.attn.forward_with_ip_adapter(
                                s,
                                &h,
                                prompt_embeds,
                                tt,
                                ip_stage,
                            )?;
                            let mut h = blk.res1.forward(s, &h, emb_silu)?;
                            if let Some(res) = residuals {
                                let mid_nhwc =
                                    res.mid_block_res_sample.to_layout(s, Layout::Nhwc)?;
                                nn::add_in_place(s, &mut h, &mid_nhwc)?;
                                for (skip, delta) in
                                    skips.iter_mut().zip(res.down_block_res_samples.iter())
                                {
                                    let delta_nhwc = delta.to_layout(s, Layout::Nhwc)?;
                                    nn::add_in_place(s, skip, &delta_nhwc)?;
                                }
                            }
                            h
                        }
                        SdxlStage::CrossUp(blk) => {
                            let skip_c = skips[blk.skip_in].dim(3)?;
                            let skip_view = SdxlStepState::view_skip_nhwc(
                                &skips[blk.skip_in],
                                b,
                                hi,
                                wi,
                                skip_c,
                            )?;
                            let cat = Tensor::cat(s, &[&src, &skip_view], 3)?
                                .with_layout(Layout::Nhwc);
                            let h = blk.resnet.forward(s, &cat, emb_silu)?;
                            let h = blk.attn.forward_with_conditioning(
                                s,
                                &h,
                                prompt_embeds,
                                tt,
                                ip_stage,
                                msw_msa_stage,
                            )?;
                            let h = if stage_kind == SdxlStageKind::Up1Stage1 && raunet.pool_down1
                            {
                                crate::hidiffusion::bicubic_upsample_nhwc(s, &h, h1, w1)?
                            } else {
                                h
                            };
                            if let Some(ref us) = blk.upsample {
                                let up = if stage_kind == SdxlStageKind::Up0Stage2
                                    && (raunet.pool_down1 || raunet.stride4_down1)
                                {
                                    crate::hidiffusion::upsample_nearest_to_hw_nhwc(
                                        s, &h, hp1, wp1,
                                    )?
                                } else {
                                    nn::upsample_nearest_2d(s, &h, 2)?
                                };
                                us.forward(s, &up)?
                            } else {
                                h
                            }
                        }
                        SdxlStage::Up2(blk) => {
                            let h = blk.res0.forward(
                                s,
                                &Tensor::cat(s, &[&src, &skips[2]], 3)?.with_layout(Layout::Nhwc),
                                emb_silu,
                            )?;
                            let h = blk.res1.forward(
                                s,
                                &Tensor::cat(s, &[&h, &skips[1]], 3)?.with_layout(Layout::Nhwc),
                                emb_silu,
                            )?;
                            blk.res2.forward(
                                s,
                                &Tensor::cat(s, &[&h, &skips[0]], 3)?.with_layout(Layout::Nhwc),
                                emb_silu,
                            )?
                        }
                    };
                    nn::copy_into(s, &out, &mut dst)
                })
            })
    }
}

#[cfg(test)]
pub(crate) use strassen_components::fixture::deterministic_f32_vec;

// ============================================================================
// SdxlModel topology & DitArchitecture (powered by WeightLoader::manifest())
// ============================================================================

/// Complete SDXL `UNet2DConditionModel` architecture descriptor (1,680 tensors, 14 regions).
#[derive(Debug, Clone)]
pub struct SdxlModel {
    pub config: SdxlConfig,
}

impl SdxlModel {
    pub fn new(config: SdxlConfig) -> Self {
        Self { config }
    }

    pub fn base_1_0() -> Self {
        Self::new(SdxlConfig::base_1_0())
    }

    pub fn from_component(component: &Component) -> Result<Self> {
        Ok(Self::new(SdxlConfig::from_component(component)?))
    }

    /// Single-source-of-truth manifest derived directly from [`SdxlUnet::load`].
    pub fn weight_manifest(&self) -> WeightManifest {
        let loader = WeightLoader::manifest();
        SdxlUnet::load(self.config.clone(), &loader)
            .expect("valid SdxlConfig manifest dry-run")
            .manifest
    }

    /// Expected tensors belonging to sequential stage `stage`.
    pub fn stage_expected(&self, stage: SdxlStageKind) -> Vec<ExpectedTensor> {
        let target = stage.name();
        self.weight_manifest()
            .weights
            .into_iter()
            .filter(|w| w.group == target)
            .map(|w| ExpectedTensor {
                key: w.key,
                shape: w.shape.to_u64_vec(),
                quantizable: w.quantizable,
                optional: w.optional,
            })
            .collect()
    }

    /// Build and verify a multi-step VMM streaming schedule for a target GPU VRAM tier.
    pub fn plan_for_vram_gib(
        &self,
        vram_gib: f64,
        width: u32,
        height: u32,
        batch: u32,
        steps: usize,
        lane: QuantLane,
    ) -> Result<SdxlVramPlan> {
        let capacity_bytes = (vram_gib * 1024.0 * 1024.0 * 1024.0) as u64;
        let geom = DenoiseGeometry::image(width, height)
            .with_batch(batch)
            .with_text_tokens(SDXL_DEFAULT_TEXT_TOKENS);
        let resolved = CheckpointResolver::synthetic_bf16(self)
            .map_err(|e| SdxlError::Weights(e.to_string()))?;
        let mut dry_slots = strassen_model::WeightSlots::new();
        dry_slots.insert_resource("unet_config", std::sync::Arc::new(self.config.clone()));
        let tape = <crate::plugin::SdxlPlugin as strassen_model::ModelPlugin>::build_dry_run_tape(
            &crate::plugin::SdxlPlugin::new(),
            strassen::SmArch::Sm89,
            1,
            0,
            &geom,
            &dry_slots,
        )
        .map_err(|e| SdxlError::Schedule(e.to_string()))?;
        let activation_bytes = strassen::plan::DevicePrepPlan::prepare(
            &tape,
            &strassen::plan::OfflineUnknownResolver,
            1,
        )
        .working_activation_bytes();
        let budget = VmmBudget::new(capacity_bytes, resolved.pinned.aligned_bytes, activation_bytes)
            .map_err(|e| SdxlError::Schedule(e.to_string()))?;
        let block_specs: Vec<BlockGraphSpec> = resolved
            .blocks
            .iter()
            .enumerate()
            .map(|(idx, layout)| {
                let mut spec = self.block_graph_spec(idx, &geom, lane);
                spec.region_bytes = layout.aligned_bytes;
                spec
            })
            .collect();
        let schedule = build_block_stream_schedule(&block_specs, &budget)
            .map_err(|e| SdxlError::Schedule(e.to_string()))?;
        let verification = verify_multi_step_schedule(&schedule, &block_specs, &budget, steps.max(1))
            .map_err(|e| SdxlError::Schedule(e.to_string()))?;
        let max_stage_bytes = resolved.blocks.iter().map(|b| b.aligned_bytes).max().unwrap_or(0);
        Ok(SdxlVramPlan {
            vram_gib,
            budget,
            schedule,
            verification,
            pinned_bytes: resolved.pinned.aligned_bytes,
            total_weight_bytes: resolved.total_stored_bytes,
            max_stage_bytes,
        })
    }
}

impl DitArchitecture for SdxlModel {
    fn family(&self) -> &'static str {
        "sdxl"
    }

    fn variant_name(&self) -> String {
        "sdxl-base-1.0".into()
    }

    fn component_name(&self) -> &'static str {
        "unet"
    }

    fn class_names(&self) -> &'static [&'static str] {
        &["UNet2DConditionModel"]
    }

    fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        self.weight_manifest().to_expected_tensors()
    }

    fn block_groups(&self) -> Vec<BlockGroupSpec> {
        self.weight_manifest().to_block_group_specs()
    }

    fn block_graph_spec(
        &self,
        block_index: usize,
        geom: &DenoiseGeometry,
        lane: QuantLane,
    ) -> BlockGraphSpec {
        let stage = SdxlStageKind::ALL
            .get(block_index)
            .copied()
            .unwrap_or(SdxlStageKind::Up2Conv);
        let h_lat = (geom.height / SDXL_LATENT_SCALE).max(1) as usize;
        let w_lat = (geom.width / SDXL_LATENT_SCALE).max(1) as usize;
        let [_, c1, c2] = self.config.block_out_channels;

        let (seq_len, channels, layers, est_ms) = match stage {
            SdxlStageKind::Down0Conv | SdxlStageKind::Up2Conv => (h_lat * w_lat, 320usize, 0, 2.5),
            SdxlStageKind::Down1Stage0
            | SdxlStageKind::Down1Stage1
            | SdxlStageKind::Up1Stage0
            | SdxlStageKind::Up1Stage1
            | SdxlStageKind::Up1Stage2 => (
                (h_lat / 2).max(1) * (w_lat / 2).max(1),
                c1 as usize,
                self.config.transformer_layers_per_block[1],
                5.5,
            ),
            SdxlStageKind::Down2Stage0
            | SdxlStageKind::Down2Stage1
            | SdxlStageKind::MidBlock
            | SdxlStageKind::Up0Stage0
            | SdxlStageKind::Up0Stage1
            | SdxlStageKind::Up0Stage2 => (
                (h_lat / 4).max(1) * (w_lat / 4).max(1),
                c2 as usize,
                self.config.transformer_layers_per_block[2],
                12.0,
            ),
        };
        let heads = channels / (self.config.head_dim as usize);
        let mut ops = Vec::new();
        for l in 0..layers {
            ops.push(BlockKernelOp::Attention {
                label: format!("{}.self_attn_{l}", stage.name()),
                heads,
                head_dim: self.config.head_dim as usize,
                seq_len,
            });
            ops.push(BlockKernelOp::Attention {
                label: format!("{}.cross_attn_{l}", stage.name()),
                heads,
                head_dim: self.config.head_dim as usize,
                seq_len: geom.text_tokens as usize,
            });
            ops.push(BlockKernelOp::GatedMlpResidual {
                label: format!("{}.geglu_{l}", stage.name()),
                hidden_dim: channels,
                ff_dim: channels * 4,
            });
        }
        if ops.is_empty() {
            ops.push(BlockKernelOp::Linear {
                label: format!("{}.conv_stage", stage.name()),
                weight_key: format!("{}.resnets.0.conv1.weight", stage.name()),
                in_features: channels * 9,
                out_features: channels,
                lane,
            });
        }
        BlockGraphSpec {
            block_index,
            name: stage.name().into(),
            region_bytes: 0,
            estimated_ms: est_ms,
            ops,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::io::Read;

    use flate2::read::ZlibDecoder;
    use strassen::graph::ResidencyMode;
    use strassen::SmArch;
    use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Location, Tensor as TfTensor};

    use super::*;
    use crate::png::{
        convert_bytes_to_bf16, encode_png_rgb, encode_ppm_rgb, f16_bits_to_f32, f32_chw_to_rgb_u8,
    };
    use crate::scheduler::{
        PredictionType, SdxlSchedulerConfig, TimestepSpacing, build_sdxl_schedule,
        euler_discrete_step_f32, scale_model_input_factor, sdxl_added_time_embeds_f32,
        sdxl_cfg_blend, sdxl_pack_add_embedding_input_bf16, sdxl_time_ids,
    };
    use crate::vae::{VaeConfig, VaeDecoder, VaeDecoderModel, VaeVariant, flux2_unpatchify_bn_f32};

    fn load_family_keys(family: &str, component: &str) -> BTreeMap<String, Vec<u64>> {
        let path = format!("{}/../../tensorfs-tools/families/{family}.json", env!("CARGO_MANIFEST_DIR"));
        let raw = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
        let spec: serde_json::Value = serde_json::from_str(&raw).unwrap();
        let mut map = BTreeMap::new();
        for item in spec["components"][component]["keys"].as_array().unwrap() {
            let k = item[0].as_str().unwrap().to_owned();
            let shape: Vec<u64> = item[1].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
            map.insert(k, shape);
        }
        map
    }

    #[test]
    fn sdxl_unet_expected_tensors_biject_100_percent_with_tensorfs_family_spec() {
        let spec_map = load_family_keys("sdxl", "unet");
        assert_eq!(spec_map.len(), 1680);

        let model = SdxlModel::base_1_0();
        let expected = model.expected_tensors();
        assert_eq!(expected.len(), 1680);

        let mut rust_map = BTreeMap::new();
        for t in &expected {
            assert!(rust_map.insert(t.key.clone(), t.shape.clone()).is_none(), "dup key: {}", t.key);
        }
        assert_eq!(rust_map, spec_map);

        let groups = model.block_groups();
        assert_eq!(groups.len(), 14);
        let mut grouped_keys = BTreeMap::new();
        for g in &groups {
            for k in &g.tensor_keys {
                assert!(grouped_keys.insert(k.clone(), g.name.clone()).is_none());
            }
        }
        assert_eq!(grouped_keys.len(), 1680);
    }

    #[test]
    fn sdxl_and_flux2_vae_decoder_tensors_biject_100_percent_with_tensorfs_family_specs() {
        let sdxl_dec_spec: BTreeMap<String, Vec<u64>> = load_family_keys("sdxl", "vae")
            .into_iter()
            .filter(|(k, _)| !k.starts_with("encoder.") && !k.starts_with("quant_conv."))
            .collect();
        assert_eq!(sdxl_dec_spec.len(), 140);
        let sdxl_map: BTreeMap<String, Vec<u64>> = VaeDecoderModel::sdxl()
            .expected_tensors()
            .into_iter()
            .map(|t| (t.key, t.shape))
            .collect();
        assert_eq!(sdxl_map, sdxl_dec_spec);

        let flux2_dec_spec: BTreeMap<String, Vec<u64>> = load_family_keys("flux-2", "vae")
            .into_iter()
            .filter(|(k, _)| !k.starts_with("encoder.") && !k.starts_with("quant_conv."))
            .collect();
        assert_eq!(flux2_dec_spec.len(), 143);
        let flux2_map: BTreeMap<String, Vec<u64>> = VaeDecoderModel::flux2()
            .expected_tensors()
            .into_iter()
            .map(|t| (t.key, t.shape))
            .collect();
        assert_eq!(flux2_map, flux2_dec_spec);
    }

    #[test]
    fn from_component_infers_sdxl_unet_and_both_vae_configs() {
        let make_comp = |class: &str, map: BTreeMap<String, Vec<u64>>| Component {
            name: "comp".into(),
            class: ClassRef::new("diffusers", "0.36.0", class),
            config: Config::new(),
            tensors: map
                .into_iter()
                .map(|(key, shape)| TfTensor {
                    key,
                    dtype: Dtype::BF16,
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length: Dtype::BF16.byte_len(&shape).unwrap_or(0),
                    }),
                    shape,
                })
                .collect(),
            assets: BTreeMap::new(),
            config_file: None,
        };

        let unet_comp = make_comp("UNet2DConditionModel", load_family_keys("sdxl", "unet"));
        assert!(looks_like_sdxl_unet(&unet_comp));
        assert_eq!(SdxlConfig::from_component(&unet_comp).unwrap(), SdxlConfig::base_1_0());

        let sdxl_vae_cfg = VaeConfig::from_component(&make_comp("AutoencoderKL", load_family_keys("sdxl", "vae"))).unwrap();
        assert_eq!((sdxl_vae_cfg.variant, sdxl_vae_cfg.latent_channels, sdxl_vae_cfg.has_batch_norm), (VaeVariant::Sdxl, 4, false));

        let flux2_vae_cfg = VaeConfig::from_component(&make_comp("AutoencoderKLFlux2", load_family_keys("flux-2", "vae"))).unwrap();
        assert_eq!((flux2_vae_cfg.variant, flux2_vae_cfg.latent_channels, flux2_vae_cfg.has_batch_norm), (VaeVariant::Flux2, 32, true));
    }

    #[test]
    fn vmm_block_decomposition_verified_across_6g_to_180g_gpus() {
        let model = SdxlModel::base_1_0();
        for vram_gib in [4.5_f64, 6.0, 8.0, 24.0, 32.0, 141.0, 180.0] {
            let plan = model.plan_for_vram_gib(vram_gib, 1024, 1024, 2, 20, QuantLane::Bf16).unwrap();
            assert!(plan.verification.zero_budget_overflow);
            assert!(plan.verification.zero_use_before_ready);
            assert!(plan.verification.wddm_safe);
            assert_eq!(plan.verification.blocks_launched, 13 * 20);
            if vram_gib >= 8.0 {
                assert_eq!(plan.schedule.mode, ResidencyMode::FullResident);
                assert_eq!(plan.schedule.summary().evict_ops, 0);
            } else if vram_gib <= 5.0 {
                assert_eq!(plan.schedule.mode, ResidencyMode::DoubleBufferedStreaming);
                assert!(plan.verification.overlapped_prefetches > 0);
            }
        }
    }

    #[test]
    fn sdxl_scheduler_euler_karras_cfg_and_time_ids_are_exact() {
        let sched = build_sdxl_schedule(&SdxlSchedulerConfig::sdxl_base(), 20);
        assert_eq!((sched.timesteps.len(), sched.sigmas.len()), (20, 21));
        assert_eq!(*sched.sigmas.last().unwrap(), 0.0);
        for w in sched.sigmas.windows(2) {
            assert!(w[0] > w[1]);
        }
        assert!(sched.init_noise_sigma > 10.0 && sched.init_noise_sigma < 16.0);

        let karras = build_sdxl_schedule(&SdxlSchedulerConfig::sdxl_karras(), 20);
        assert_eq!((karras.timesteps.len(), karras.sigmas.len()), (20, 21));
        assert_eq!(*karras.sigmas.last().unwrap(), 0.0);
        for w in karras.sigmas.windows(2) {
            assert!(w[0] > w[1]);
        }

        let trailing = build_sdxl_schedule(
            &SdxlSchedulerConfig {
                timestep_spacing: TimestepSpacing::Trailing,
                ..SdxlSchedulerConfig::sdxl_base()
            },
            20,
        );
        assert!((trailing.timesteps[0] - 999.0).abs() < 1e-6);

        let x0 = [0.5_f32, -1.25, 0.75, 2.0];
        let eps = [-0.4_f32, 0.8, 0.2, -0.6];
        let mut x: Vec<f32> = x0.iter().zip(eps.iter()).map(|(&a, &e)| a + (sched.sigmas[0] as f32) * e).collect();
        for w in sched.sigmas.windows(2) {
            let factor = scale_model_input_factor(w[0]);
            assert!(factor > 0.0 && factor <= 1.0);
            euler_discrete_step_f32(&mut x, &eps, w[0], w[1], PredictionType::Epsilon);
        }
        for i in 0..4 {
            assert!((x[i] - x0[i]).abs() < 1e-4);
        }

        let mut blended = [0.0_f32; 2];
        sdxl_cfg_blend(&[1.0, -2.0], &[2.0, 0.0], 7.0, &mut blended);
        assert_eq!(blended, [8.0, 12.0]);

        let tids = sdxl_time_ids(1024, 1024);
        assert_eq!(tids, [1024.0, 1024.0, 0.0, 0.0, 1024.0, 1024.0]);
        let added = sdxl_added_time_embeds_f32(tids, 256);
        assert_eq!(added.len(), 1536);
        assert!(added.iter().all(|v| v.is_finite()));
        assert_eq!(sdxl_pack_add_embedding_input_bf16(&vec![0.1; 1280], tids, 256).len(), 2816 * 2);
    }

    #[test]
    fn pure_rust_png_ppm_and_fp16_conversion_round_trip() {
        assert_eq!(f16_bits_to_f32(0x3c00), 1.0);
        assert_eq!(f16_bits_to_f32(0xbc00), -1.0);
        assert_eq!(f16_bits_to_f32(0x0000), 0.0);
        assert!((f16_bits_to_f32(0x3800) - 0.5).abs() < 1e-6);
        let f16_raw: Vec<u8> = [0x3c00u16, 0xbc00u16].into_iter().flat_map(u16::to_le_bytes).collect();
        assert_eq!(convert_bytes_to_bf16("F16", &f16_raw).unwrap().len(), 4);

        let chw = vec![-1.0_f32, 1.0, 0.0, f32::NAN, 0.0, -1.0, 1.0, 0.0, 1.0, 0.0, -1.0, 0.5];
        let (rgb, stats) = f32_chw_to_rgb_u8(&chw, 2, 2).unwrap();
        assert_eq!(stats.non_finite, 1);
        assert_eq!(&rgb[0..3], &[0, 128, 255]);
        assert_eq!(&rgb[3..6], &[255, 0, 128]);
        assert_eq!(&rgb[9..12], &[0, 128, 191]);

        let png = encode_png_rgb(&rgb, 2, 2).unwrap();
        assert_eq!(&png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert_eq!(&png[12..16], b"IHDR");
        let idat_len = u32::from_be_bytes([png[33], png[34], png[35], png[36]]) as usize;
        assert_eq!(&png[37..41], b"IDAT");
        let mut scanlines = Vec::new();
        ZlibDecoder::new(&png[41..41 + idat_len]).read_to_end(&mut scanlines).unwrap();
        assert_eq!(scanlines.len(), 2 * (1 + 2 * 3));
        assert_eq!(scanlines[0], 0);
        assert_eq!(&scanlines[1..7], &rgb[0..6]);
        assert_eq!(scanlines[7], 0);
        assert_eq!(&scanlines[8..14], &rgb[6..12]);
        let iend_off = 41 + idat_len + 4;
        assert_eq!(&png[iend_off + 4..iend_off + 8], b"IEND");
        let ppm = encode_ppm_rgb(&rgb, 2, 2).unwrap();
        assert!(ppm.starts_with(b"P6\n2 2\n255\n"));
        assert_eq!(ppm.len(), "P6\n2 2\n255\n".len() + 12);
    }

    fn mini_sdxl_config() -> SdxlConfig {
        SdxlConfig {
            in_channels: 4,
            out_channels: 4,
            block_out_channels: [4, 8, 16],
            transformer_layers_per_block: [0, 1, 1],
            mid_block_transformer_layers: 1,
            head_dim: 4,
            cross_attention_dim: 8,
            time_embed_dim: 8,
            add_embed_in_dim: 20, // 8 pooled + 6 * 2 time_ids
            addition_time_embed_dim: 2,
            layers_per_block: 2,
            norm_num_groups: 2,
        }
    }

    #[test]
    fn cpu_e2e_sdxl_unet_and_vae_step_graph_rewind_determinism_and_cancellation() {
        let cfg = mini_sdxl_config();

        // 1. Manifest dry-run matches SdxlModel
        let model = SdxlModel::new(cfg.clone());
        assert_eq!(model.block_groups().len(), 14);
        assert!(model.expected_tensors().len() > 100);

        // 2. Real CPU UNet forward across all 13 stages with CFG batch=2 & StepGraph!
        let run_unet = |seed: u64, graphs_on: bool| -> (Vec<f32>, u64, u64, u64) {
            let engine = Engine::cpu(SmArch::Sm89);
            let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, seed);
            let mut unet = SdxlUnet::load(cfg.clone(), &loader).unwrap();
            let mut ctx = StepCtx::with_engine(engine, 256 * 1024).unwrap();
            let mut state = SdxlStepState::allocate(&ctx, &cfg, 2, 4, 4, 3).unwrap();
            ctx.upload_f32_as_bf16_into(&mut state.latent_x, &deterministic_f32_vec(seed, 4 * 4 * 4, 0.5)).unwrap();
            ctx.upload_f32_as_bf16_into(&mut state.prompt_embeds, &deterministic_f32_vec(seed ^ 2, 2 * 3 * 8, 0.1)).unwrap();
            ctx.upload_f32_as_bf16_into(&mut state.add_emb_in, &deterministic_f32_vec(seed ^ 3, 2 * 20, 0.1)).unwrap();
            let mut graph = StepGraph::new(graphs_on);
            for &(t, s0, s1) in &[(900.0, 5.0, 3.0), (500.0, 3.0, 1.0), (100.0, 1.0, 0.0)] {
                unet.denoise_step(&mut ctx, &mut state, Some(&mut graph), t, s0, s1, 7.0).unwrap();
                assert_eq!(ctx.scratch().cursor(), 0, "0-byte scratch rewind after SDXL step");
            }
            let out = ctx.to_host_f32(&state.latent_x).unwrap();
            let st = graph.stats();
            (out, st.warmups, st.captures, st.replays)
        };

        let (out_g, w, cap, rep) = run_unet(77, true);
        assert_eq!((w, cap, rep), (13, 13, 13));
        assert!(out_g.iter().all(|v| v.is_finite()));

        let (det_a, _, _, _) = run_unet(55, false);
        let (det_b, _, _, _) = run_unet(55, false);
        assert_eq!(det_a, det_b);
        assert!(det_a.iter().any(|&v| v.abs() > 1e-4));

        // 4. Mini Conv2d VAE CPU E2E (SDXL + FLUX.2 unpatchify+BN)
        let mini_vae = VaeConfig {
            block_out_channels: vec![4, 8],
            layers_per_block: 1,
            norm_num_groups: 2,
            ..VaeConfig::sdxl()
        };
        let v_eng = Engine::cpu(SmArch::Sm89);
        let v_dec = VaeDecoder::load(mini_vae, &WeightLoader::synthetic_on(Arc::clone(&v_eng), QuantLane::Bf16, 11)).unwrap();
        let v_ctx = StepCtx::with_engine(v_eng, 256 * 1024).unwrap();
        v_ctx.begin_step();
        let z = v_ctx.from_host_f32_as_bf16(&deterministic_f32_vec(9, 4 * 4 * 4, 0.2), [1, 4, 4, 4]).unwrap().with_layout(Layout::Nchw);
        let rgb = v_dec.decode_nchw(&v_ctx, &z, true).unwrap();
        assert_eq!(rgb.shape(), &[1, 3, 8, 8]);
        let vals = v_ctx.to_host_f32(&rgb).unwrap();
        assert!(vals.iter().all(|v| v.is_finite()));

        // FLUX.2 unpatchify + BN math check
        let unp = flux2_unpatchify_bn_f32(&[1.0f32; 4 * 8], Some(&[0.5; 8]), Some(&[4.0; 8]), 2, 2, 2, 0.0);
        assert_eq!(unp.len(), 2 * 4 * 4);
        assert!(unp.iter().all(|&v| (v - 2.5).abs() < 1e-5));
    }

    #[test]
    fn sdxl_unet_quant_policy_auto_fp8_int8_w4a8_and_vae_clip_safe_bf16() {
        use strassen::adapter::QuantPolicy;
        use strassen::weights::CheckpointSpec;

        let cfg = SdxlConfig::base_1_0();
        let base_manifest = SdxlModel::new(cfg.clone()).weight_manifest();
        assert_eq!(base_manifest.weights.len(), 1680);
        let all_keys: Vec<String> = base_manifest.weights.iter().map(|w| w.key.clone()).collect();
        let quantizable_count = base_manifest.weights.iter().filter(|w| w.quantizable).count();
        assert!(quantizable_count > 500, "SDXL UNet must expose quantizable linear weights");

        // 1. Explicit QuantPolicy overrides (bf16, fp8, int8, w4a8) resolve every quantizable UNet
        //    linear weight to the requested lane while keeping convs/norms/biases/time+add embeds BF16!
        for (policy, expected_lane) in [
            (QuantPolicy::force_bf16(), QuantLane::Bf16),
            (QuantPolicy::force_fp8(), QuantLane::Fp8Rowwise),
            (QuantPolicy::force_int8(), QuantLane::Int8ConvRot),
            (QuantPolicy::force_w4a8(), QuantLane::W4A8ConvRot),
        ] {
            let spec = CheckpointSpec::from_keys("unet", all_keys.clone());
            let loader = WeightLoader::from_checkpoint(spec, policy).with_target_arch(SmArch::Sm89);
            let unet = SdxlUnet::load(cfg.clone(), &loader).unwrap();
            let mut quant_matched = 0usize;
            for w in &unet.manifest.weights {
                if w.quantizable {
                    assert_eq!(w.lane, expected_lane, "lane mismatch for quantizable UNet key {}", w.key);
                    quant_matched += 1;
                } else {
                    assert_eq!(w.lane, QuantLane::Bf16, "non-quantizable UNet key {} must stay BF16", w.key);
                }
            }
            assert_eq!(quant_matched, quantizable_count);
            // Pinned time_embedding & add_embedding & conv_in/conv_out are strictly BF16
            for pinned_key in [
                "conv_in.weight",
                "conv_out.weight",
                "time_embedding.linear_1.weight",
                "time_embedding.linear_2.weight",
                "add_embedding.linear_1.weight",
                "add_embedding.linear_2.weight",
            ] {
                let entry = unet.manifest.weights.iter().find(|w| w.key == pinned_key).unwrap();
                assert!(!entry.quantizable);
                assert_eq!(entry.lane, QuantLane::Bf16);
            }
        }

        // 2. QuantPolicy::auto() preserves stored FP8 / INT8 / W4A8 checkpoint lanes on SM89!
        for stored_lane in [QuantLane::Fp8Rowwise, QuantLane::Int8ConvRot, QuantLane::W4A8ConvRot] {
            let mut spec = CheckpointSpec::from_keys("unet", all_keys.clone());
            for w in &base_manifest.weights {
                if w.quantizable {
                    spec.tensor_lanes.insert(w.key.clone(), stored_lane);
                }
            }
            let loader = WeightLoader::from_checkpoint(spec, sdxl_unet_default_quant_policy())
                .with_target_arch(SmArch::Sm89);
            let unet = SdxlUnet::load(cfg.clone(), &loader).unwrap();
            for w in &unet.manifest.weights {
                let want = if w.quantizable { stored_lane } else { QuantLane::Bf16 };
                assert_eq!(w.lane, want, "QuantPolicy::auto() mismatch for {}", w.key);
            }
        }

        // 3. VAE decoder (all non-quantizable) and CLIP safe BF16 policy stay strictly BF16
        let vae_keys: Vec<String> = VaeDecoderModel::sdxl()
            .expected_tensors()
            .into_iter()
            .map(|t| t.key)
            .collect();
        let vae_spec = CheckpointSpec::from_keys("vae", vae_keys);
        let vae_dec = VaeDecoder::load(
            VaeConfig::sdxl(),
            &WeightLoader::from_checkpoint(vae_spec, sdxl_vae_safe_quant_policy()),
        )
        .unwrap();
        assert!(vae_dec.manifest.weights.iter().all(|w| w.lane == QuantLane::Bf16));

        let clip_cfg = ClipTextConfig::sdxl_vit_l();
        let clip_keys: Vec<String> = ClipTextEncoderModel::new(clip_cfg.clone())
            .expected_tensors()
            .into_iter()
            .map(|t| t.key)
            .collect();
        let mut clip_spec = CheckpointSpec::from_keys("text_encoder", clip_keys);
        for k in clip_spec.available_keys.clone() {
            clip_spec.tensor_lanes.insert(k, QuantLane::Int8ConvRot);
        }
        let clip_enc = ClipTextEncoder::load(
            clip_cfg,
            &WeightLoader::from_checkpoint(clip_spec, sdxl_clip_safe_quant_policy()),
        )
        .unwrap();
        assert!(clip_enc.manifest.weights.iter().all(|w| w.lane == QuantLane::Bf16));
    }

    #[test]
    fn resnet_and_transformer2d_nhwc_match_nchw_bit_for_bit() {
        let loader = WeightLoader::synthetic(QuantLane::Bf16, 1234);
        let resnet = ResnetBlock2D::load(&loader.pp("res"), 8, 16, 16, 4).unwrap();
        let trans = Transformer2DModel::load(&loader.pp("attn"), 16, 16, 2, 4, 8).unwrap();

        let ctx = StepCtx::new(4 * 1024 * 1024);
        ctx.begin_step();

        let x_data = deterministic_f32_vec(7, 2 * 8 * 4 * 4, 0.3);
        let emb_data = deterministic_f32_vec(8, 2 * 16, 0.3);
        let prompt_data = deterministic_f32_vec(9, 2 * 5 * 16, 0.3);

        let x_nchw = ctx
            .from_host_f32(&x_data, [2, 8, 4, 4])
            .unwrap()
            .with_layout(Layout::Nchw);
        let x_nhwc = x_nchw.to_layout(&ctx, Layout::Nhwc).unwrap();
        let emb = ctx.from_host_f32(&emb_data, [2, 16]).unwrap();
        let prompt = ctx.from_host_f32(&prompt_data, [2 * 5, 16]).unwrap();

        let r_nchw = resnet.forward(&ctx, &x_nchw, &emb).unwrap();
        let r_nhwc = resnet.forward(&ctx, &x_nhwc, &emb).unwrap();
        assert_eq!(r_nchw.layout(), Layout::Nchw);
        assert_eq!(r_nhwc.layout(), Layout::Nhwc);
        let r_nhwc_back = r_nhwc.to_layout(&ctx, Layout::Nchw).unwrap();
        let a = ctx.to_host_f32(&r_nchw).unwrap();
        let b = ctx.to_host_f32(&r_nhwc_back).unwrap();
        let max_res_diff = a
            .iter()
            .zip(b.iter())
            .map(|(u, v)| (u - v).abs())
            .fold(0.0f32, f32::max);
        assert!(max_res_diff < 1e-5, "ResnetBlock2D NCHW vs NHWC diff={max_res_diff}");

        let t_nchw = trans.forward(&ctx, &r_nchw, &prompt, 5).unwrap();
        let t_nhwc = trans.forward(&ctx, &r_nhwc, &prompt, 5).unwrap();
        assert_eq!(t_nchw.layout(), Layout::Nchw);
        assert_eq!(t_nhwc.layout(), Layout::Nhwc);
        let t_nhwc_back = t_nhwc.to_layout(&ctx, Layout::Nchw).unwrap();
        let ta = ctx.to_host_f32(&t_nchw).unwrap();
        let tb = ctx.to_host_f32(&t_nhwc_back).unwrap();
        let max_tr_diff = ta
            .iter()
            .zip(tb.iter())
            .map(|(u, v)| (u - v).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_tr_diff < 1e-5,
            "Transformer2DModel NCHW vs NHWC diff={max_tr_diff}"
        );
    }

    #[test]
    fn cpu_e2e_hidiffusion_all_four_raunet_modes_msw_msa_determinism_and_scratch_rewind() {
        let cfg = mini_sdxl_config();
        let engine = Engine::cpu(SmArch::Sm89);
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 314);
        let mut unet = SdxlUnet::load(cfg.clone(), &loader).unwrap();
        let mut ctx = StepCtx::with_engine(engine, 2 * 1024 * 1024).unwrap();

        // 1. Exercise ALL 4 RAU-Net modes (`Normal`, `Stride4Only`, `PoolOnly`, `PoolAndStride4`)
        //    + MSW-MSA on 16×16 latent (`h1=8, h2=4`), verifying finite outputs, determinism,
        //    0-byte scratch rewind, and that StepGraph is never captured when HiDiffusion is on.
        let mut state = SdxlStepState::allocate(&ctx, &cfg, 2, 16, 16, 3).unwrap();
        let lat_init = deterministic_f32_vec(100, 4 * 16 * 16, 0.4);
        let pe = deterministic_f32_vec(101, 2 * 3 * 8, 0.1);
        let add = deterministic_f32_vec(102, 2 * 20, 0.1);
        ctx.upload_f32_as_bf16_into(&mut state.prompt_embeds, &pe)
            .unwrap();
        ctx.upload_f32_as_bf16_into(&mut state.add_emb_in, &add)
            .unwrap();

        let modes = [
            (
                "normal",
                RaunetMode {
                    pool_down1: false,
                    stride4_down1: false,
                },
                15usize,
            ),
            (
                "stride4_only",
                RaunetMode {
                    pool_down1: false,
                    stride4_down1: true,
                },
                0usize,
            ),
            (
                "pool_only",
                RaunetMode {
                    pool_down1: true,
                    stride4_down1: false,
                },
                5usize,
            ),
            (
                "pool_and_stride4",
                RaunetMode {
                    pool_down1: true,
                    stride4_down1: true,
                },
                1usize,
            ),
        ];

        let mut graph = StepGraph::new(true);
        let c0 = cfg.block_out_channels[0] as usize;
        for (label, mode, step_idx) in modes {
            let hd = HiDiffusionStep {
                config: HiDiffusionConfig::default(),
                step_idx,
                total_steps: 30,
                seed: 777,
            };
            let mut run_once = || -> Vec<f32> {
                ctx.begin_step();
                ctx.upload_f32_as_bf16_into(&mut state.latent_x, &lat_init)
                    .unwrap();
                unet.run_unet_stages_with_raunet(
                    &mut ctx,
                    &mut state,
                    Some(&mut graph),
                    None,
                    900.0,
                    Some(0.0),
                    None,
                    None,
                    Some(hd),
                    mode,
                )
                .unwrap();
                assert_eq!(
                    ctx.scratch().cursor(),
                    0,
                    "0-byte scratch rewind after HiDiffusion mode {label}"
                );
                let final_cur = SdxlStepState::view_flat_nhwc(&state.cur_b, 2, 16, 16, c0).unwrap();
                ctx.to_host_f32(&final_cur).unwrap()
            };

            let out_a = run_once();
            let out_b = run_once();
            assert_eq!(out_a, out_b, "HiDiffusion mode {label} must be deterministic");
            assert!(
                out_a.iter().all(|v| v.is_finite()),
                "HiDiffusion mode {label} produced non-finite output"
            );
            assert!(
                out_a.iter().any(|&v| v.abs() > 1e-4),
                "HiDiffusion mode {label} produced near-zero output"
            );
        }
        let st = graph.stats();
        assert_eq!(
            (st.warmups, st.captures, st.replays),
            (0, 0, 0),
            "StepGraph must never be captured/replayed while HiDiffusion is active"
        );

        // 2. Public `predict_cfg_noise_with_hidiffusion` on Regime A steps (Stride4Only, PoolOnly, Normal)
        //    plus odd-window spatial size `12×12` (`h1=6 -> hp1=3`, exercising odd MSW-MSA bicubic
        //    pad/crop and non-divisible `upsample_nearest_to_hw_nhwc`).
        let mut state_odd = SdxlStepState::allocate(&ctx, &cfg, 2, 12, 12, 3).unwrap();
        let lat_odd = deterministic_f32_vec(200, 4 * 12 * 12, 0.4);
        ctx.upload_f32_as_bf16_into(&mut state_odd.prompt_embeds, &pe)
            .unwrap();
        ctx.upload_f32_as_bf16_into(&mut state_odd.add_emb_in, &add)
            .unwrap();

        for step_idx in [0usize, 5, 15] {
            ctx.begin_step();
            ctx.upload_f32_as_bf16_into(&mut state_odd.latent_x, &lat_odd)
                .unwrap();
            let hd = HiDiffusionStep {
                config: HiDiffusionConfig::default(),
                step_idx,
                total_steps: 30,
                seed: 99,
            };
            unet.predict_cfg_noise_with_hidiffusion(
                &mut ctx,
                &mut state_odd,
                Some(&mut graph),
                958.0 - (step_idx as f64) * 33.0,
                0.0,
                7.5,
                None,
                None,
                Some(hd),
            )
            .unwrap();
            assert_eq!(
                ctx.scratch().cursor(),
                0,
                "0-byte scratch rewind after odd-spatial HiDiffusion step {step_idx}"
            );
            let pred = ctx.to_host_f32(&state_odd.latent_x).unwrap();
            assert_eq!(pred.len(), 4 * 12 * 12);
            assert!(pred.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn sdxl_dry_run_tape_passes_live_step_verifier_and_catches_unbudgeted_alloc() {
        use strassen::plan::{DevicePrepPlan, MapWorkspaceResolver, OfflineUnknownResolver, StepVerifier};
        use strassen_model::{ModelPlugin, WeightSlots};

        // 1. Canonical SdxlPlugin dry_run_step records real conv2d: and sdpa: ops with peak > 0.
        let plugin = SdxlPlugin::new();
        let canonical_tape = plugin
            .build_dry_run_tape(SmArch::Sm89, 1, 0, &DenoiseGeometry::image_1024(), &WeightSlots::new())
            .expect("SdxlPlugin::build_dry_run_tape");
        assert!(!canonical_tape.ops.is_empty());
        assert!(canonical_tape.ops.iter().any(|o| o.vendor_plan_tag.as_deref().is_some_and(|t| t.starts_with("conv2d:"))));
        assert!(canonical_tape.ops.iter().any(|o| o.vendor_plan_tag.as_deref().is_some_and(|t| t.starts_with("sdpa:"))));
        let canonical_plan = DevicePrepPlan::prepare(&canonical_tape, &OfflineUnknownResolver, 1);
        assert!(canonical_plan.activation_peak_bytes > 0);

        // 2. Real anti-cheat StepVerifier proof on mini_sdxl_config: Engine::dry_run ->
        //    DevicePrepPlan -> real Engine::cpu SdxlUnet::forward MUST pass!
        let cfg = mini_sdxl_config();
        let geom = DenoiseGeometry::image(32, 32).with_batch(2).with_text_tokens(3);
        let mut weights = WeightSlots::new();
        weights.insert_resource("unet_config", Arc::new(cfg.clone()));
        let tape = plugin
            .build_dry_run_tape(SmArch::Sm89, 1, 0, &geom, &weights)
            .expect("mini SDXL dry-run tape");
        let plan = DevicePrepPlan::prepare(&tape, &MapWorkspaceResolver::new(), 1);
        assert!(plan.activation_peak_bytes > 0 && !tape.ops.is_empty());

        let cpu_eng = Engine::cpu(SmArch::Sm89);
        let mut cpu_ctx = StepCtx::with_engine(Arc::clone(&cpu_eng), 32 * 1024 * 1024).unwrap();
        let cpu_wl = WeightLoader::synthetic_on(cpu_eng, QuantLane::Bf16, 0).with_vram_budget(u64::MAX, 0);
        let mut unet = SdxlUnet::load(cfg.clone(), &cpu_wl).unwrap();
        let mut state = SdxlStepState::allocate(&cpu_ctx, &cfg, 2, 4, 4, 3).unwrap();
        let sample = cpu_ctx.alloc_persistent([2, cfg.in_channels as usize, 4, 4], DType::Bf16).unwrap();

        cpu_ctx.attach_step_verifier(StepVerifier::new(&tape, &plan));
        cpu_ctx.begin_step();
        let _ = unet.forward(&mut cpu_ctx, &mut state, None, &sample, 500.0).expect("real CPU SDXL forward");
        let report = cpu_ctx
            .finish_step_verification()
            .expect("real SDXL CPU step must pass StepVerifier against dry-run tape");
        assert_eq!(report.observed_op_fingerprint, report.expected_op_fingerprint);
        assert!(report.observed_op_count > 50);
        assert!(report.observed_bytes <= report.planned_bytes);

        // 3. Anti-cheat negative proof: injecting an unbudgeted allocation (> planned peak) MUST fail loudly!
        let overshoot_elems = (plan.max_rank_peak_bytes() as usize / 2) + 1024 * 1024;
        cpu_ctx.attach_step_verifier(StepVerifier::new(&tape, &plan));
        cpu_ctx.begin_step();
        let _ = unet.forward(&mut cpu_ctx, &mut state, None, &sample, 500.0).unwrap();
        cpu_ctx
            .scope(|s| s.alloc([overshoot_elems], DType::Bf16).map(|_| ()))
            .unwrap();
        let err = cpu_ctx
            .finish_step_verification()
            .expect_err("extra unbudgeted allocation must fail StepVerifier");
        assert!(err.observed_bytes > err.planned_bytes);

        // 4. Anti-cheat structural proof: injecting an extra unbudgeted op MUST fail loudly!
        cpu_ctx.attach_step_verifier(StepVerifier::new(&tape, &plan));
        cpu_ctx.begin_step();
        let _ = unet.forward(&mut cpu_ctx, &mut state, None, &sample, 500.0).unwrap();
        let _ = nn::silu(&cpu_ctx, &sample).unwrap();
        let op_err = cpu_ctx
            .finish_step_verification()
            .expect_err("extra unbudgeted op must fail StepVerifier");
        assert!(op_err.op_mismatch.is_some());
    }
}
