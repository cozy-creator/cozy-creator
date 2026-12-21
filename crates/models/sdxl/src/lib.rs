//! Zero-Python Rust SDXL flagship UNet (`UNet2DConditionModel`, 1,680 tensors) built cleanly on
//! `strassen::author::Net` + `strassen::exec::CudaExecBackend` + `OomStepDownRunner`
//! (`#![forbid(unsafe_code)]`).
//!
//! Single source of truth: [`sdxl_unet_forward`] drives BOTH live execution (CPU & CUDA via
//! `compile_plan_for` + `OomStepDownRunner` with automatic 4-regime residency planning) and
//! offline checkpoint manifests ([`SdxlModel::expected_tensors`] / [`SdxlModel::block_groups`]).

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
pub mod scheduler;

pub use crate::plugin::{
    SDXL_DEFAULT_REFERENCE_STRENGTH, SDXL_DEFAULT_STRENGTH, SDXL_DEFAULT_UPSCALE_DENOISE,
    SDXL_MAX_REFERENCES, SDXL_UPSCALE_NEGATIVE, SDXL_UPSCALE_PROMPT, SdxlHostConditioning,
    SdxlPlugin, SdxlSchedulerKind, SdxlSession, center_crop_and_resize_rgb8,
    detect_sdxl_prediction_type, deterministic_gaussian_f32, encode_sdxl_conditioning,
    load_clip_tokenizer_from_assets, resolve_sdxl_size,
};

pub use crate::clip::{
    ClipActivation, ClipTextConfig, ClipTextEncoder, ClipTextEncoderModel, ClipTextEncoderOutput,
    SdxlClipTokenizerPair, SdxlConditioning, SdxlEncodedPrompt, SdxlPromptEncoder,
    SdxlTokenizedPrompt,
};
pub use crate::controlnet::{
    CONTROLNET_UNION_BASE_NUM_TYPES, CONTROLNET_UNION_NUM_DOWN_RESIDUALS,
    CONTROLNET_UNION_NUM_TYPES, CONTROLNET_UNION_PROMAX_TENSOR_COUNT, ControlNetCondition,
    ControlNetResiduals, ControlNetStageKind, ControlNetUnionConfig, ControlNetUnionMode,
    ControlNetUnionModel, build_control_type_vector, encode_control_type_embedding_bf16,
    looks_like_sdxl_controlnet_union, preprocess_control_inpaint_rgba_u8,
    preprocess_control_rgb_u8,
};
pub use crate::hidiffusion::{
    HiDiffusionConfig, HiDiffusionStep, RaunetMode, SDXL_HIDIFFUSION_DEFAULT_GUIDANCE,
    SDXL_HIDIFFUSION_DEFAULT_STEPS, SDXL_HIDIFFUSION_NATIVE_MEGAPIXELS,
    SDXL_HIDIFFUSION_NATIVE_PIXELS, SDXL_HIDIFFUSION_NEGATIVE,
};
pub use crate::inpaint::{
    InpaintCropRegion, MaskBlurKernel, PreparedInpaintMasks, SDXL_INPAINT_BOX_BLUR_PASSES,
    SDXL_INPAINT_DEFAULT_FADE_PX, SDXL_INPAINT_DEFAULT_GROW_PX, SDXL_INPAINT_MAX_BLUR_SIGMA,
    SDXL_INPAINT_UNET_4CH, SDXL_INPAINT_UNET_9CH, SDXL_INPAINT_UNET_OUT_CH, SdxlInpaintConfig,
    SdxlInpaintUnetMode, blend_inpaint_latents_f32, box_blur_mask_separable_f32,
    build_inpaint_9ch_unet_input_f32, composite_inpaint_chw_f32, composite_inpaint_rgb_u8,
    compute_padding_mask_crop, crop_rgb_u8, dilate_mask_separable_f32, downsample_mask_area_f32,
    feather_inpaint_mask_f32, gaussian_blur_mask_separable_f32, inpaint_blend_dpmpp_step_f32,
    inpaint_blend_euler_step_f32, prepare_inpaint_masks, restore_rgb_u8,
    validate_inpaint_unet_channels, validate_inpaint_unet_config,
};
pub use crate::ip_adapter::{
    CLIP_IMAGE_MEAN, CLIP_IMAGE_STD, CLIP_VISION_IMAGE_SIZE, CLIP_VISION_NUM_PATCHES,
    CLIP_VISION_NUM_TOKENS, CLIP_VISION_PATCH_SIZE, CLIP_VISION_VIT_H_TENSOR_COUNT,
    ClipVisionConfig, ClipVisionEncoder, ClipVisionEncoderModel, ClipVisionEncoderOutput,
    IP_ADAPTER_PLUS_SDXL_ATTN_TENSOR_COUNT, IP_ADAPTER_PLUS_SDXL_NUM_SITES,
    IP_ADAPTER_PLUS_SDXL_RAW_TOTAL_TENSOR_COUNT,
    IP_ADAPTER_PLUS_SDXL_RESAMPLER_DIFFUSERS_TENSOR_COUNT,
    IP_ADAPTER_PLUS_SDXL_RESAMPLER_RAW_TENSOR_COUNT, IpAdapterAttnModel, IpAdapterAttnWeights,
    IpAdapterConditioning, IpAdapterLayout, IpAdapterPlusEncoder, IpAdapterScale,
    IpAdapterSiteSpec, IpAdapterSteering, PerceiverResampler, PerceiverResamplerConfig,
    PerceiverResamplerModel, clip_shortest_edge_resize_hw, looks_like_clip_vision_vit_h,
    preprocess_clip_image_rgb_u8, preprocess_clip_images_rgb_u8,
    reject_unsupported_ip_adapter_component, reject_unsupported_ip_adapter_keys,
    sdxl_ip_adapter_site_map,
};
pub use crate::options::{
    SDXL_RETIRED_FACEID_KEYS, parse_sdxl_quant_policy, sdxl_clip_safe_quant_policy,
    sdxl_unet_default_quant_policy, sdxl_vae_safe_quant_policy, validate_sdxl_option_keys,
    validate_sdxl_request_map, validate_sdxl_request_options,
};
pub use crate::scheduler::{
    DdimScheduler, DdimSchedulerConfig, DdimStepCoeffs, DpmSolverMultistepConfig,
    DpmSolverMultistepScheduler, FinalSigmasType, PredictionType,
};

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tensorfs::format::{Component, Dtype as TfsDtype};
use tensorfs::store::Checkpoint;

use strassen::DType;
use strassen::adapter::LoraSet;
use strassen::author::{
    AuthorError, AuthorResult, BiasMode, MemoryWeightResolver, Net, Value, WeightMeta,
    WeightResolver, WeightSlot, compile_plan_for,
};
use strassen::diffusion::{bf16_bits_to_f32, f32_to_bf16_bits};
use strassen::engine::Engine;
use strassen::exec::{
    AttentionMask, AttentionParams, CudaExecBackend, ExecBackend, ExecError, ExecOutput,
    GraphFingerprint, HardwareBudget, OomStepDownRunner, OpGraph, OpKind, PlanError, PlanLadder,
    ResidencyMode, StepDownAttempt, StepDownOutcome, StepDownReceipt, TensorDesc, ValId,
    WeightByteSource, WeightEncoding,
};
use strassen::models::{BlockGroupKind, BlockGroupSpec, DitArchitecture, ExpectedTensor};
use strassen::tensor::Layout;

use crate::hidiffusion::{
    avg_pool2d_2x2_ceil_nchw_net, bicubic_upsample_nchw_f32, msw_msa_self_attn_net, msw_msa_shift,
    upsample_nearest_to_hw_nchw_net,
};
use crate::scheduler::{
    euler_discrete_step_f32, scale_model_input_factor, sdxl_cfg_blend,
    sdxl_sinusoidal_embedding_f32,
};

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

const DILATED_5X5_SUFFIX: &str = "#dilated5x5";

/// Typed error surface for `sdxl`.
#[derive(Debug, thiserror::Error)]
pub enum SdxlError {
    #[error("invalid SDXL configuration: {0}")]
    Config(String),
    #[error("SDXL weight error: {0}")]
    Weights(String),
    #[error("SDXL schedule error: {0}")]
    Schedule(String),
    #[error("SDXL execution error: {0}")]
    Cuda(String),
    #[error("SDXL planning error: {0}")]
    Plan(#[from] PlanError),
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

impl From<AuthorError> for SdxlError {
    fn from(err: AuthorError) -> Self {
        match err {
            AuthorError::MissingWeight { .. } | AuthorError::WeightShapeMismatch { .. } => {
                Self::Weights(err.to_string())
            }
            AuthorError::Plan(e) => Self::Schedule(e.to_string()),
            AuthorError::Exec(e) => Self::Cuda(e.to_string()),
            other => Self::Config(other.to_string()),
        }
    }
}

impl From<ExecError> for SdxlError {
    fn from(err: ExecError) -> Self {
        Self::Cuda(err.to_string())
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

// ============================================================================
// Shared `strassen::author` Encoding, WeightSource & Composition Helpers
// ============================================================================

#[inline]
pub(crate) fn dtype_to_encoding(dtype: DType) -> Result<WeightEncoding> {
    match dtype {
        DType::F32 => Ok(WeightEncoding::F32),
        DType::Bf16 => Ok(WeightEncoding::Bf16),
        DType::Fp16 => Ok(WeightEncoding::F16),
        other => Err(SdxlError::Config(format!(
            "unsupported SDXL activation/weight dtype {other}"
        ))),
    }
}

#[inline]
pub(crate) fn f16_bits_to_f32(bits: u16) -> f32 {
    strassen_components::fixture::f16_bits_to_f32(bits)
}

#[inline]
pub(crate) fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        return sign | 0x7c00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - half_exp);
        let rounded = (m + 0x0000_1000) >> 13;
        return sign | (rounded as u16);
    }
    let rounded = mant + 0x0000_1000;
    if (rounded & 0x0080_0000) != 0 {
        sign | (((half_exp + 1) as u16) << 10)
    } else {
        sign | ((half_exp as u16) << 10) | ((rounded >> 13) as u16)
    }
}

pub(crate) fn encode_f32_slice(vals: &[f32], dtype: DType) -> Vec<u8> {
    match dtype {
        DType::F32 => {
            let mut out = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        }
        DType::Bf16 => {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
            out
        }
        DType::Fp16 => {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
            }
            out
        }
        _ => Vec::new(),
    }
}

pub(crate) fn decode_f32_slice(bytes: &[u8], dtype: DType) -> Result<Vec<f32>> {
    match dtype {
        DType::F32 => {
            if !bytes.len().is_multiple_of(4) {
                return Err(SdxlError::Weights(format!(
                    "F32 buffer length {} not multiple of 4",
                    bytes.len()
                )));
            }
            Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect())
        }
        DType::Bf16 => {
            if !bytes.len().is_multiple_of(2) {
                return Err(SdxlError::Weights(format!(
                    "BF16 buffer length {} not multiple of 2",
                    bytes.len()
                )));
            }
            Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| bf16_bits_to_f32(u16::from_le_bytes(b)))
                .collect())
        }
        DType::Fp16 => {
            if !bytes.len().is_multiple_of(2) {
                return Err(SdxlError::Weights(format!(
                    "FP16 buffer length {} not multiple of 2",
                    bytes.len()
                )));
            }
            Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| f16_bits_to_f32(u16::from_le_bytes(b)))
                .collect())
        }
        other => Err(SdxlError::Weights(format!(
            "unsupported decode dtype {other}"
        ))),
    }
}

fn tfs_dtype_to_strassen(dt: &TfsDtype) -> Result<DType> {
    match dt {
        TfsDtype::F32 => Ok(DType::F32),
        TfsDtype::BF16 => Ok(DType::Bf16),
        TfsDtype::F16 => Ok(DType::Fp16),
        other => Err(SdxlError::Weights(format!(
            "unsupported TensorFS weight dtype {other:?} in SDXL dense path"
        ))),
    }
}

fn fold_graph_fp(fp: GraphFingerprint) -> u64 {
    fp.0[0] ^ fp.0[1].rotate_left(13) ^ fp.0[2].rotate_left(29) ^ fp.0[3].rotate_left(47)
}

pub(crate) fn default_hw_budget(steps: usize) -> HardwareBudget {
    HardwareBudget {
        usable_vram_bytes: 16 * 1024 * 1024 * 1024,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: steps.max(1),
        block_compute_ms_hint: 5.0,
    }
}

pub(crate) fn deterministic_weight_f32(key: &str, numel: usize, seed: u64) -> Vec<f32> {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut h = FNV_OFFSET ^ seed;
    for &b in key.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    let is_norm_weight = (key.ends_with(".norm.weight")
        || key.ends_with(".norm1.weight")
        || key.ends_with(".norm2.weight")
        || key.ends_with(".norm3.weight")
        || key.ends_with(".norm_out.weight")
        || key.ends_with("conv_norm_out.weight")
        || key.ends_with("layer_norm1.weight")
        || key.ends_with("layer_norm2.weight")
        || key.ends_with("final_layer_norm.weight")
        || key.ends_with("pre_layrnorm.weight")
        || key.ends_with("post_layernorm.weight")
        || key.ends_with(".ln_1.weight")
        || key.ends_with(".ln_2.weight")
        || key.ends_with(".ln0.weight")
        || key.ends_with(".ln1.weight")
        || key.ends_with(".ff.0.weight"))
        && !key.ends_with(".bias");
    let is_bias = key.ends_with(".bias") || key.ends_with("_bias");
    let scale = if is_bias { 0.02 } else { 0.08 };
    let mut state = h | 1;
    let mut out = Vec::with_capacity(numel);
    for _ in 0..numel {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let s = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
        let unit = ((s >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0;
        let v = if is_norm_weight {
            1.0 + unit * 0.05
        } else {
            unit * scale
        };
        out.push(v);
    }
    out
}

/// Zero-interleave a `[OC, IC, 3, 3]` convolution kernel into a `[OC, IC, 5, 5]` kernel equivalent
/// to `dilation = (2, 2)` (`out[oc, ic, ky * 2, kx * 2] = src[oc, ic, ky, kx]`).
fn dilate_3x3_to_5x5_f32(src: &[f32], oc: usize, ic: usize) -> Result<Vec<f32>> {
    let expected = oc * ic * 9;
    if src.len() != expected {
        return Err(SdxlError::Weights(format!(
            "dilate_3x3_to_5x5_f32 len {} != expected {expected} ([{oc}, {ic}, 3, 3])",
            src.len()
        )));
    }
    let mut dst = vec![0.0_f32; oc * ic * 25];
    for o in 0..oc {
        for i in 0..ic {
            let s_base = (o * ic + i) * 9;
            let d_base = (o * ic + i) * 25;
            for ky in 0..3 {
                for kx in 0..3 {
                    dst[d_base + (ky * 2) * 5 + (kx * 2)] = src[s_base + ky * 3 + kx];
                }
            }
        }
    }
    Ok(dst)
}

#[derive(Clone)]
enum SdxlWeightBackend {
    Checkpoint {
        checkpoint: Arc<Checkpoint>,
        component: String,
        key_prefix: Option<String>,
        /// Canonical key -> raw TensorFS key inside `component` (handles stripped prefixes &
        /// canonical key aliases transparently).
        key_map: Arc<BTreeMap<String, (String, TfsDtype, Vec<usize>)>>,
    },
    Memory {
        weights: Arc<BTreeMap<String, Vec<u8>>>,
        shapes: Arc<BTreeMap<String, Vec<usize>>>,
        source_dtype: DType,
    },
    Synthetic {
        shapes: Arc<BTreeMap<String, Vec<usize>>>,
        seed: u64,
    },
}

/// Shared read-only weight byte source backing `CudaExecBackend` for all SDXL submodels
/// (UNet, Dual-CLIP, ControlNet Union, CLIP Vision, Perceiver Resampler, and 70-site IP-Adapter).
///
/// Automatically handles:
/// - F16 / F32 / BF16 checkpoint conversion to the active graph `DType` (satisfying `cuda_bind.rs`).
/// - Runtime LoRA / DoRA / LoKr overlays on all matching `.weight` tensors (exact FP32/FP64 math).
/// - Virtual `#dilated5x5` weight synthesis for HiDiffusion RAU-Net `stride4_down1`.
#[derive(Clone)]
pub(crate) struct SdxlWeightSource {
    backend: SdxlWeightBackend,
    target_dtype: DType,
    loras: Arc<LoraSet>,
    lora_component_prefix: Option<String>,
}

impl std::fmt::Debug for SdxlWeightSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SdxlWeightSource")
            .field("target_dtype", &self.target_dtype)
            .field("lora_count", &self.loras.len())
            .finish()
    }
}

impl SdxlWeightSource {
    pub(crate) fn from_checkpoint(
        checkpoint: Arc<Checkpoint>,
        component: &str,
        key_prefix: Option<&str>,
        target_dtype: DType,
        loras: Arc<LoraSet>,
        lora_component_prefix: Option<&str>,
    ) -> Result<(Self, MemoryWeightResolver)> {
        let comp = checkpoint
            .component(component)
            .map_err(|e| SdxlError::Weights(e.to_string()))?;
        let enc = dtype_to_encoding(target_dtype)?;
        let prefix_dot = key_prefix.map(|p| format!("{p}."));
        let mut key_map = BTreeMap::new();
        let mut resolver = MemoryWeightResolver::new();
        for t in &comp.tensors {
            let canon = strassen::weights::canonical_component_tensor_key(comp, &t.key);
            let stripped = match prefix_dot.as_deref() {
                Some(p) => match canon.strip_prefix(p) {
                    Some(rest) => rest.to_owned(),
                    None => continue,
                },
                None => canon.into_owned(),
            };
            let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
            resolver.insert_shaped(WeightSlot::DEFAULT, &stripped, shape.clone(), enc)?;
            key_map.insert(stripped, (t.key.clone(), t.dtype.clone(), shape));
        }
        Ok((
            Self {
                backend: SdxlWeightBackend::Checkpoint {
                    checkpoint,
                    component: component.to_owned(),
                    key_prefix: key_prefix.map(str::to_owned),
                    key_map: Arc::new(key_map),
                },
                target_dtype,
                loras,
                lora_component_prefix: lora_component_prefix.map(str::to_owned),
            },
            resolver,
        ))
    }

    pub(crate) fn from_host_map(
        weights: BTreeMap<String, Vec<u8>>,
        shapes: BTreeMap<String, Vec<usize>>,
        source_dtype: DType,
        target_dtype: DType,
        loras: Arc<LoraSet>,
        lora_component_prefix: Option<&str>,
    ) -> Result<(Self, MemoryWeightResolver)> {
        let enc = dtype_to_encoding(target_dtype)?;
        let mut resolver = MemoryWeightResolver::new();
        for (k, shape) in &shapes {
            resolver.insert_shaped(WeightSlot::DEFAULT, k, shape.clone(), enc)?;
        }
        Ok((
            Self {
                backend: SdxlWeightBackend::Memory {
                    weights: Arc::new(weights),
                    shapes: Arc::new(shapes),
                    source_dtype,
                },
                target_dtype,
                loras,
                lora_component_prefix: lora_component_prefix.map(str::to_owned),
            },
            resolver,
        ))
    }

    pub(crate) fn synthetic(
        shapes: BTreeMap<String, Vec<usize>>,
        seed: u64,
        target_dtype: DType,
        loras: Arc<LoraSet>,
        lora_component_prefix: Option<&str>,
    ) -> Result<(Self, MemoryWeightResolver)> {
        let enc = dtype_to_encoding(target_dtype)?;
        let mut resolver = MemoryWeightResolver::new();
        for (k, shape) in &shapes {
            resolver.insert_shaped(WeightSlot::DEFAULT, k, shape.clone(), enc)?;
        }
        Ok((
            Self {
                backend: SdxlWeightBackend::Synthetic {
                    shapes: Arc::new(shapes),
                    seed,
                },
                target_dtype,
                loras,
                lora_component_prefix: lora_component_prefix.map(str::to_owned),
            },
            resolver,
        ))
    }

    pub(crate) fn with_loras(&self, loras: Arc<LoraSet>) -> Self {
        Self {
            backend: self.backend.clone(),
            target_dtype: self.target_dtype,
            loras,
            lora_component_prefix: self.lora_component_prefix.clone(),
        }
    }

    #[inline]
    pub(crate) fn target_dtype(&self) -> DType {
        self.target_dtype
    }

    #[inline]
    pub(crate) fn loras(&self) -> &Arc<LoraSet> {
        &self.loras
    }

    fn apply_loras_if_matching(
        &self,
        key: &str,
        shape: &[usize],
        mut vals: Vec<f32>,
    ) -> Result<Vec<f32>> {
        if self.loras.is_empty() || shape.len() != 2 {
            return Ok(vals);
        }
        let Some(module_key) = key.strip_suffix(".weight") else {
            return Ok(vals);
        };
        let (out_f, in_f) = (shape[0], shape[1]);
        if let Some(prefix) = self.lora_component_prefix.as_deref() {
            let prefixed = format!("{prefix}.{module_key}");
            if !self.loras.deltas_for(&prefixed).is_empty() {
                vals = self
                    .loras
                    .bake_f32_weight(&prefixed, &vals, out_f, in_f)
                    .map_err(|e| SdxlError::Weights(e.to_string()))?;
            }
        }
        if !self.loras.deltas_for(module_key).is_empty() {
            vals = self
                .loras
                .bake_f32_weight(module_key, &vals, out_f, in_f)
                .map_err(|e| SdxlError::Weights(e.to_string()))?;
        }
        Ok(vals)
    }

    pub(crate) fn read_raw_f32(&self, key: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        match &self.backend {
            SdxlWeightBackend::Checkpoint {
                checkpoint,
                component,
                key_prefix: _,
                key_map,
            } => {
                let (raw_key, tfs_dt, shape) = key_map.get(key).ok_or_else(|| {
                    SdxlError::Weights(format!(
                        "weight {key:?} missing from component {component:?}"
                    ))
                })?;
                let bytes = checkpoint
                    .read(component, raw_key)
                    .map_err(|e| SdxlError::Weights(format!("read {component}:{raw_key}: {e}")))?;
                let src_dt = tfs_dtype_to_strassen(tfs_dt)?;
                let vals = decode_f32_slice(&bytes, src_dt)?;
                Ok((vals, shape.clone()))
            }
            SdxlWeightBackend::Memory {
                weights,
                shapes,
                source_dtype,
            } => {
                let shape = shapes.get(key).cloned().ok_or_else(|| {
                    SdxlError::Weights(format!("weight {key:?} missing from host map shapes"))
                })?;
                if let Some(bytes) = weights.get(key) {
                    let vals = decode_f32_slice(bytes, *source_dtype)?;
                    Ok((vals, shape))
                } else {
                    let numel: usize = shape.iter().product();
                    Ok((deterministic_weight_f32(key, numel, 0), shape))
                }
            }
            SdxlWeightBackend::Synthetic { shapes, seed } => {
                let shape = shapes.get(key).cloned().ok_or_else(|| {
                    SdxlError::Weights(format!("synthetic weight {key:?} missing from shape map"))
                })?;
                let numel: usize = shape.iter().product();
                Ok((deterministic_weight_f32(key, numel, *seed), shape))
            }
        }
    }

    pub(crate) fn load_key_bytes(&self, key: &str) -> std::result::Result<Vec<u8>, ExecError> {
        // Handle virtual HiDiffusion RAU-Net dilated 5x5 convolution keys transparently.
        if let Some(base_prefix) = key.strip_suffix(&format!("{DILATED_5X5_SUFFIX}.weight")) {
            let real_key = format!("{base_prefix}.weight");
            let (vals, shape) = self.read_raw_f32(&real_key).map_err(|e| ExecError::Backend {
                context: key.to_owned(),
                detail: e.to_string(),
            })?;
            if shape.len() != 4 || shape[2] != 3 || shape[3] != 3 {
                return Err(ExecError::Backend {
                    context: key.to_owned(),
                    detail: format!("dilated 5x5 requires [OC, IC, 3, 3], got {shape:?}"),
                });
            }
            let dilated =
                dilate_3x3_to_5x5_f32(&vals, shape[0], shape[1]).map_err(|e| ExecError::Backend {
                    context: key.to_owned(),
                    detail: e.to_string(),
                })?;
            return Ok(encode_f32_slice(&dilated, self.target_dtype));
        }
        if let Some(base_prefix) = key.strip_suffix(&format!("{DILATED_5X5_SUFFIX}.bias")) {
            let real_key = format!("{base_prefix}.bias");
            return self.load_key_bytes(&real_key);
        }

        // Fast zero-copy path when checkpoint/memory dtype matches target_dtype and no LoRA applies.
        if self.loras.is_empty() {
            match &self.backend {
                SdxlWeightBackend::Checkpoint {
                    checkpoint,
                    component,
                    key_map,
                    ..
                } => {
                    if let Some((raw_key, tfs_dt, _)) = key_map.get(key)
                        && tfs_dtype_to_strassen(tfs_dt).ok() == Some(self.target_dtype)
                    {
                        return checkpoint.read(component, raw_key).map_err(|e| {
                            ExecError::Backend {
                                context: key.to_owned(),
                                detail: format!("read {component}:{raw_key}: {e}"),
                            }
                        });
                    }
                }
                SdxlWeightBackend::Memory {
                    weights,
                    source_dtype,
                    ..
                } => {
                    if *source_dtype == self.target_dtype
                        && let Some(bytes) = weights.get(key)
                    {
                        return Ok(bytes.clone());
                    }
                }
                SdxlWeightBackend::Synthetic { .. } => {}
            }
        }

        let (vals, shape) = self.read_raw_f32(key).map_err(|e| ExecError::Backend {
            context: key.to_owned(),
            detail: e.to_string(),
        })?;
        let vals = self
            .apply_loras_if_matching(key, &shape, vals)
            .map_err(|e| ExecError::Backend {
                context: key.to_owned(),
                detail: e.to_string(),
            })?;
        Ok(encode_f32_slice(&vals, self.target_dtype))
    }
}

impl WeightByteSource for SdxlWeightSource {
    fn load_weight_bytes(&self, _slot: &str, key: &str) -> std::result::Result<Vec<u8>, ExecError> {
        self.load_key_bytes(key)
    }
}

/// Multi-slot `WeightByteSource` composing primary `"model"` weights with optional `"ip_adapter"`
/// weights inside one single `OpGraph` and `CudaExecBackend`.
struct CompositeWeightSource {
    model: Arc<SdxlWeightSource>,
    ip_adapter: Option<Arc<SdxlWeightSource>>,
}

impl WeightByteSource for CompositeWeightSource {
    fn load_weight_bytes(&self, slot: &str, key: &str) -> std::result::Result<Vec<u8>, ExecError> {
        if slot == "ip_adapter" {
            let src = self.ip_adapter.as_ref().ok_or_else(|| ExecError::Backend {
                context: format!("{slot}:{key}"),
                detail: "ip_adapter weight slot is not bound".to_owned(),
            })?;
            src.load_key_bytes(key)
        } else {
            self.model.load_key_bytes(key)
        }
    }
}

/// Multi-slot + virtual `#dilated5x5` resolver for recording `sdxl_unet_forward`.
struct UnetRecordResolver<'a> {
    model: &'a MemoryWeightResolver,
    ip_adapter: Option<&'a MemoryWeightResolver>,
    enable_dilated_down1: bool,
}

impl WeightResolver for UnetRecordResolver<'_> {
    fn resolve(&self, slot: &str, key: &str) -> AuthorResult<WeightMeta> {
        if slot == "ip_adapter" {
            let ip = self.ip_adapter.ok_or_else(|| AuthorError::UnknownSlot {
                slot: slot.to_owned(),
            })?;
            return ip.resolve(WeightSlot::DEFAULT, key);
        }
        if self.enable_dilated_down1 {
            if let Some(base) = key.strip_suffix(&format!("{DILATED_5X5_SUFFIX}.weight")) {
                let real = self.model.resolve(slot, &format!("{base}.weight"))?;
                let sh = real.shape.as_deref().ok_or_else(|| AuthorError::InvalidOp {
                    op: "dilated5x5".to_owned(),
                    detail: format!("weight {base}.weight missing shape"),
                })?;
                if sh.len() != 4 {
                    return Err(AuthorError::InvalidShape {
                        op: "dilated5x5".to_owned(),
                        detail: format!("expected 4D conv weight, got {sh:?}"),
                    });
                }
                return WeightMeta::from_shape(vec![sh[0], sh[1], 5, 5], real.encoding);
            }
            if let Some(base) = key.strip_suffix(&format!("{DILATED_5X5_SUFFIX}.bias")) {
                return self.model.resolve(slot, &format!("{base}.bias"));
            }
        }
        self.model.resolve(slot, key)
    }

    fn contains(&self, slot: &str, key: &str) -> bool {
        self.resolve(slot, key).is_ok()
    }

    fn has_slot(&self, slot: &str) -> bool {
        slot == WeightSlot::DEFAULT || (slot == "ip_adapter" && self.ip_adapter.is_some())
    }
}

/// Permissive shape-agnostic resolver used strictly to record a model's canonical `forward`
/// once for single-source-of-truth manifest derivation (zero `DryRun`, zero allocation).
pub(crate) struct ManifestProbeResolver {
    pub(crate) encoding: WeightEncoding,
}

impl WeightResolver for ManifestProbeResolver {
    fn resolve(&self, _slot: &str, _key: &str) -> AuthorResult<WeightMeta> {
        Ok(WeightMeta::new(0, self.encoding))
    }

    fn contains(&self, _slot: &str, _key: &str) -> bool {
        true
    }
}

/// Extract `(expected_tensors, block_groups)` directly from a recorded `OpGraph` (single source of
/// truth with zero separate keymaps!).
pub(crate) fn derive_manifest_from_graph<F>(
    graph: &OpGraph,
    pinned_group_name: &str,
    stage_group_names: &[&str],
    extra_pinned: &[(&str, Vec<u64>, bool)],
    is_quantizable: F,
) -> (Vec<ExpectedTensor>, Vec<BlockGroupSpec>)
where
    F: Fn(&str, bool) -> bool,
{
    let mut tensors: Vec<ExpectedTensor> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut group_keys: BTreeMap<String, Vec<String>> = BTreeMap::new();
    group_keys.insert(pinned_group_name.to_owned(), Vec::new());
    for &name in stage_group_names {
        group_keys.insert(name.to_owned(), Vec::new());
    }

    let mut push_tensor = |group: &str, key: String, shape: Vec<u64>, quantizable: bool| {
        if seen.insert(key.clone()) {
            group_keys
                .entry(group.to_owned())
                .or_default()
                .push(key.clone());
            tensors.push(ExpectedTensor {
                key,
                shape,
                quantizable,
                optional: false,
            });
        }
    };

    for (key, shape, quant) in extra_pinned {
        push_tensor(pinned_group_name, (*key).to_owned(), shape.clone(), *quant);
    }

    let mut active_block: Option<usize> = None;
    for node in &graph.nodes {
        match &node.op {
            OpKind::BlockEnter(bid) => {
                active_block = Some(bid.index());
            }
            OpKind::BlockExit(_) => {
                active_block = None;
            }
            OpKind::Linear {
                in_features,
                out_features,
                weight,
                bias,
            } => {
                let grp = active_block
                    .and_then(|idx| stage_group_names.get(idx).copied())
                    .unwrap_or(pinned_group_name);
                let in_block = active_block.is_some();
                push_tensor(
                    grp,
                    weight.key.clone(),
                    vec![*out_features as u64, *in_features as u64],
                    is_quantizable(&weight.key, in_block),
                );
                if let Some(b) = bias {
                    push_tensor(grp, b.key.clone(), vec![*out_features as u64], false);
                }
            }
            OpKind::Conv2d {
                in_channels,
                out_channels,
                kernel,
                groups,
                weight,
                bias,
                ..
            } => {
                let grp = active_block
                    .and_then(|idx| stage_group_names.get(idx).copied())
                    .unwrap_or(pinned_group_name);
                push_tensor(
                    grp,
                    weight.key.clone(),
                    vec![
                        *out_channels as u64,
                        (*in_channels / *groups) as u64,
                        kernel[0] as u64,
                        kernel[1] as u64,
                    ],
                    false,
                );
                if let Some(b) = bias {
                    push_tensor(grp, b.key.clone(), vec![*out_channels as u64], false);
                }
            }
            OpKind::GroupNorm { weight, bias, .. } => {
                let grp = active_block
                    .and_then(|idx| stage_group_names.get(idx).copied())
                    .unwrap_or(pinned_group_name);
                let ch = graph
                    .value_desc(node.inputs[0])
                    .map(|d| d.shape[1] as u64)
                    .unwrap_or(0);
                if let Some(w) = weight {
                    push_tensor(grp, w.key.clone(), vec![ch], false);
                }
                if let Some(b) = bias {
                    push_tensor(grp, b.key.clone(), vec![ch], false);
                }
            }
            OpKind::LayerNorm { weight, bias, .. } => {
                let grp = active_block
                    .and_then(|idx| stage_group_names.get(idx).copied())
                    .unwrap_or(pinned_group_name);
                let dim = graph
                    .value_desc(node.inputs[0])
                    .and_then(|d| d.shape.last().copied())
                    .unwrap_or(0) as u64;
                if let Some(w) = weight {
                    push_tensor(grp, w.key.clone(), vec![dim], false);
                }
                if let Some(b) = bias {
                    push_tensor(grp, b.key.clone(), vec![dim], false);
                }
            }
            _ => {}
        }
    }

    let mut groups = Vec::with_capacity(1 + stage_group_names.len());
    let mut add_group = |name: &str, pinned: bool| {
        let keys = group_keys.remove(name).unwrap_or_default();
        groups.push(BlockGroupSpec {
            name: name.to_owned(),
            kind: if pinned {
                BlockGroupKind::PinnedShared
            } else {
                BlockGroupKind::StreamedBlock
            },
            tensor_keys: keys,
            stage_only: false,
        });
    };
    add_group(pinned_group_name, true);
    for &name in stage_group_names {
        add_group(name, false);
    }

    (tensors, groups)
}

// ============================================================================
// Shared Pure `strassen::author::Net` SDXL Primitives
// ============================================================================

/// Repeat `x` along `axis` `times` times via O(log N) balanced `concat` (strictly equal-shape,
/// zero implicit broadcast!).
pub(crate) fn repeat_axis<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    axis: usize,
    times: usize,
) -> AuthorResult<Value<'p>> {
    if times == 0 {
        return Err(AuthorError::InvalidShape {
            op: "repeat_axis".to_owned(),
            detail: "repeat_axis requires times >= 1".to_owned(),
        });
    }
    if times == 1 {
        return Ok(x);
    }
    let mut cur = x;
    let mut acc: Option<Value<'p>> = None;
    let mut rem = times;
    while rem > 0 {
        if rem & 1 == 1 {
            acc = Some(match acc {
                Some(prev) => net.concat(&[prev, cur], axis)?,
                None => cur,
            });
        }
        rem >>= 1;
        if rem > 0 {
            cur = net.concat(&[cur, cur], axis)?;
        }
    }
    Ok(acc.expect("times >= 1 guarantees accumulator"))
}

/// Broadcast-add `[B, C]` per-channel bias/embedding onto NCHW `[B, C, H, W]` with strictly
/// equal-shape `net.add` (`#5324`).
pub(crate) fn broadcast_channel_add_nchw<'p>(
    net: &Net<'p>,
    x_nchw: Value<'p>,
    vec_bc: Value<'p>,
) -> AuthorResult<Value<'p>> {
    let sh = net.shape(x_nchw)?;
    let [b, c, h, w] = [sh[0], sh[1], sh[2], sh[3]];
    let v = net.reshape(vec_bc, [b, c, 1, 1])?;
    let v = repeat_axis(net, v, 2, h)?;
    let v = repeat_axis(net, v, 3, w)?;
    net.add(x_nchw, v)
}

/// Exact OpenAI CLIP `QuickGELU(x) = x * sigmoid(1.702 * x)` using only `cuda_bind.rs` primitives.
pub(crate) fn quick_gelu_net<'p>(net: &Net<'p>, x: Value<'p>) -> AuthorResult<Value<'p>> {
    let scaled = net.scale(x, 1.702)?;
    let sig = net.sigmoid(scaled)?;
    net.mul(x, sig)
}

/// Exact Diffusers `GEGLU`: split last dim `[..., 2*D]` into `(val, gate)` and return
/// `val * GELU_erf(gate)` (100% inside `cuda_bind.rs`).
pub(crate) fn geglu_net<'p>(net: &Net<'p>, x: Value<'p>) -> AuthorResult<Value<'p>> {
    let sh = net.shape(x)?;
    let axis = sh.len() - 1;
    let half = sh[axis] / 2;
    let val = net.slice(x, axis, 0, half)?;
    let gate = net.slice(x, axis, half, half)?;
    let act = net.gelu_erf(gate)?;
    net.mul(val, act)
}

/// Pure `strassen::author::Net` SDXL `ResnetBlock2D` in NCHW (`[B, C, H, W]`).
pub(crate) fn resnet_block_2d_net<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    emb_silu: Value<'p>,
    in_c: usize,
    out_c: usize,
    groups: usize,
) -> AuthorResult<Value<'p>> {
    let h = net.group_norm("norm1", x, groups, SDXL_RESNET_NORM_EPS)?;
    let h = net.silu(h)?;
    let h = net.conv2d_grouped("conv1", h, out_c, [3, 3], [1, 1], [1, 1], 1, BiasMode::Required)?;
    let t = net.linear_bias("time_emb_proj", emb_silu, out_c)?;
    let h = broadcast_channel_add_nchw(net, h, t)?;
    let h = net.group_norm("norm2", h, groups, SDXL_RESNET_NORM_EPS)?;
    let h = net.silu(h)?;
    let h = net.conv2d_grouped("conv2", h, out_c, [3, 3], [1, 1], [1, 1], 1, BiasMode::Required)?;
    let skip = if in_c != out_c {
        net.conv2d_grouped(
            "conv_shortcut",
            x,
            out_c,
            [1, 1],
            [1, 1],
            [0, 0],
            1,
            BiasMode::Required,
        )?
    } else {
        x
    };
    net.add(h, skip)
}

/// Optional IP-Adapter Plus steering wiring for one `Transformer2DModel` during `Net::record`.
pub(crate) struct TransformerIpCtx<'p, 'a> {
    pub(crate) stage: SdxlStageKind,
    pub(crate) sites: &'a [IpAdapterSiteSpec],
    pub(crate) ip_tokens: Value<'p>,
    pub(crate) ip_len: usize,
    pub(crate) scale: &'a IpAdapterScale,
}

/// Optional HiDiffusion MSW-MSA context `(seed, step_idx, base_window_idx)`.
pub(crate) type MswMsaCtx = (u64, usize, usize);

/// Pure `strassen::author::Net` SDXL `Transformer2DModel` on NCHW `[B, C, H, W]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn transformer_2d_net<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    prompt_embeds: Value<'p>,
    text_tokens: usize,
    num_layers: usize,
    channels: usize,
    heads: usize,
    head_dim: usize,
    groups: usize,
    ip: Option<&TransformerIpCtx<'p, '_>>,
    msw_msa: Option<MswMsaCtx>,
) -> AuthorResult<Value<'p>> {
    let sh = net.shape(x)?;
    let [b, c, h, w] = [sh[0], sh[1], sh[2], sh[3]];
    let hw = h * w;
    let normed = net.group_norm("norm", x, groups, SDXL_ATTN_GROUP_NORM_EPS)?;
    let flat_cl = net.permute(net.reshape(normed, [b, c, hw])?, &[0, 2, 1])?; // [B, HW, C]
    let mut hidden = net.linear_bias("proj_in", flat_cl, channels)?;

    for tb in 0..num_layers {
        let blk = net.sub(format!("transformer_blocks.{tb}"));

        // 1. Self-attention (full dense or HiDiffusion MSW-MSA 2x2 shifted windows)
        let n1 = blk.layer_norm("norm1", hidden, SDXL_LAYER_NORM_EPS, true)?;
        let a1 = blk.sub("attn1");
        let self_proj = if let Some((seed, step_idx, base_win_idx)) = msw_msa {
            let win_h = h.div_ceil(2);
            let win_w = w.div_ceil(2);
            let (sh_off, sw_off) = msw_msa_shift(seed, step_idx, base_win_idx + tb, win_h, win_w);
            msw_msa_self_attn_net(&a1, n1, b, h, w, heads, head_dim, sh_off, sw_off)?
        } else {
            let q = a1.reshape(a1.linear("to_q", n1, channels)?, [b, hw, heads, head_dim])?;
            let k = a1.reshape(a1.linear("to_k", n1, channels)?, [b, hw, heads, head_dim])?;
            let v = a1.reshape(a1.linear("to_v", n1, channels)?, [b, hw, heads, head_dim])?;
            let ao = a1.attention(
                q,
                k,
                v,
                AttentionParams {
                    heads,
                    kv_heads: heads,
                    head_dim,
                    mask: AttentionMask::Dense,
                    scale: None,
                },
            )?;
            a1.sub("to_out")
                .linear_bias("0", a1.reshape(ao, [b, hw, channels])?, channels)?
        };
        hidden = blk.add(hidden, self_proj)?;

        // 2. Cross-attention (+ optional IP-Adapter Plus decoupled cross-attention via `net.slot("ip_adapter")`)
        let n2 = blk.layer_norm("norm2", hidden, SDXL_LAYER_NORM_EPS, true)?;
        let a2 = blk.sub("attn2");
        let q = a2.reshape(a2.linear("to_q", n2, channels)?, [b, hw, heads, head_dim])?;
        let k = a2.reshape(
            a2.linear("to_k", prompt_embeds, channels)?,
            [b, text_tokens, heads, head_dim],
        )?;
        let v = a2.reshape(
            a2.linear("to_v", prompt_embeds, channels)?,
            [b, text_tokens, heads, head_dim],
        )?;
        let mut ao = a2.reshape(
            a2.attention(
                q,
                k,
                v,
                AttentionParams {
                    heads,
                    kv_heads: heads,
                    head_dim,
                    mask: AttentionMask::Dense,
                    scale: None,
                },
            )?,
            [b, hw, channels],
        )?;

        if let Some(ip_ctx) = ip {
            let site = &ip_ctx.sites[tb];
            let site_scale = ip_ctx.scale.scale_for(ip_ctx.stage, site.site_ordinal);
            if site_scale != 0.0 {
                let ip_site_net = net.slot("ip_adapter")?.sub(site.ip_index.to_string());
                let k_ip = ip_site_net.reshape(
                    ip_site_net.linear("to_k_ip", ip_ctx.ip_tokens, channels)?,
                    [b, ip_ctx.ip_len, heads, head_dim],
                )?;
                let v_ip = ip_site_net.reshape(
                    ip_site_net.linear("to_v_ip", ip_ctx.ip_tokens, channels)?,
                    [b, ip_ctx.ip_len, heads, head_dim],
                )?;
                let mut ip_ao = a2.reshape(
                    a2.attention(
                        q,
                        k_ip,
                        v_ip,
                        AttentionParams {
                            heads,
                            kv_heads: heads,
                            head_dim,
                            mask: AttentionMask::Dense,
                            scale: None,
                        },
                    )?,
                    [b, hw, channels],
                )?;
                if (site_scale - 1.0).abs() > f32::EPSILON {
                    ip_ao = a2.scale(ip_ao, site_scale)?;
                }
                ao = a2.add(ao, ip_ao)?;
            }
        }
        let cross_proj = a2.sub("to_out").linear_bias("0", ao, channels)?;
        hidden = blk.add(hidden, cross_proj)?;

        // 3. GEGLU FFN
        let n3 = blk.layer_norm("norm3", hidden, SDXL_LAYER_NORM_EPS, true)?;
        let ff = blk.sub("ff.net");
        let ff_inner = channels * 4;
        let h_proj = ff.sub("0").linear_bias("proj", n3, 2 * ff_inner)?;
        let g = geglu_net(&ff, h_proj)?;
        let ff_out = ff.linear_bias("2", g, channels)?;
        hidden = blk.add(hidden, ff_out)?;
    }

    let proj = net.linear_bias("proj_out", hidden, channels)?; // [B, HW, C]
    let proj_nchw = net.reshape(net.permute(proj, &[0, 2, 1])?, [b, c, h, w])?;
    net.add(proj_nchw, x)
}

// ============================================================================
// SdxlConfig & SdxlStageKind
// ============================================================================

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
                ("down_blocks.1.resnets.0.conv1.weight", &[c1, _, _, _]) => {
                    cfg.block_out_channels[1] = c1;
                }
                ("down_blocks.2.resnets.0.conv1.weight", &[c2, _, _, _]) => {
                    cfg.block_out_channels[2] = c2;
                }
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
    let has = |k: &str| strassen::weights::resolve_component_tensor(component, k).is_some();
    has("add_embedding.linear_1.weight")
        && has("down_blocks.2.attentions.0.transformer_blocks.9.attn2.to_k.weight")
        && strassen::weights::resolve_component_tensor(component, "conv_in.weight")
            .is_some_and(|t| t.shape.len() == 4)
}

/// One sequential execution stage in the SDXL UNet (`0..13`).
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

    pub const fn name(self) -> &'static str {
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

// ============================================================================
// Declarative `strassen::author::Net` SDXL UNet Forward (Single Source of Truth!)
// ============================================================================

struct UnetIpGraphSpec<'a> {
    by_stage: [Vec<IpAdapterSiteSpec>; 13],
    ip_len: usize,
    scale: &'a IpAdapterScale,
}

impl<'a> UnetIpGraphSpec<'a> {
    fn new(cfg: &SdxlConfig, ip_len: usize, scale: &'a IpAdapterScale) -> Self {
        let mut by_stage: [Vec<IpAdapterSiteSpec>; 13] = std::array::from_fn(|_| Vec::new());
        for site in sdxl_ip_adapter_site_map(cfg) {
            let idx = SdxlStageKind::ALL
                .iter()
                .position(|&s| s == site.stage)
                .expect("valid SdxlStageKind");
            by_stage[idx].push(site);
        }
        Self {
            by_stage,
            ip_len,
            scale,
        }
    }

    fn for_stage<'p>(
        &self,
        stage: SdxlStageKind,
        ip_tokens: Value<'p>,
    ) -> TransformerIpCtx<'p, '_> {
        let idx = SdxlStageKind::ALL
            .iter()
            .position(|&s| s == stage)
            .expect("valid SdxlStageKind");
        TransformerIpCtx {
            stage,
            sites: &self.by_stage[idx],
            ip_tokens,
            ip_len: self.ip_len,
            scale: self.scale,
        }
    }
}

/// Compute `emb_silu = silu(time_embedding(t_sin) + add_embedding(add_emb_in))`.
fn sdxl_time_add_embed_net<'p>(
    net: &Net<'p>,
    t_sin: Value<'p>,
    add_emb_in: Value<'p>,
    cfg: &SdxlConfig,
) -> AuthorResult<Value<'p>> {
    let te = cfg.time_embed_dim as usize;
    let t_net = net.sub("time_embedding");
    let t1 = t_net.silu(t_net.linear_bias("linear_1", t_sin, te)?)?;
    let t_emb = t_net.linear_bias("linear_2", t1, te)?;

    let a_net = net.sub("add_embedding");
    let a1 = a_net.silu(a_net.linear_bias("linear_1", add_emb_in, te)?)?;
    let a_emb = a_net.linear_bias("linear_2", a1, te)?;

    net.silu(net.add(t_emb, a_emb)?)
}

/// Record the first half of the SDXL UNet (`conv_in` + `down_blocks` + `mid_block` +
/// `up_blocks.0` + `up_blocks.1.stage{0,1}`).
///
/// Returns `(h_after_up1_stage1, [skip0, skip1, skip2, skip3], emb_silu)`.
#[allow(clippy::too_many_arguments)]
fn sdxl_unet_prefix_through_up1_stage1<'p>(
    net: &Net<'p>,
    sample: Value<'p>,
    t_sin: Value<'p>,
    add_emb_in: Value<'p>,
    prompt_embeds: Value<'p>,
    text_tokens: usize,
    residuals: Option<&[Value<'p>]>, // 10 values: 9 down + 1 mid
    ip_arg: Option<(&UnetIpGraphSpec<'_>, Value<'p>)>,
    hidiffusion: Option<HiDiffusionStep>,
    raunet: RaunetMode,
    cfg: &SdxlConfig,
) -> AuthorResult<(Value<'p>, [Value<'p>; 4], Value<'p>)> {
    let [c0, c1, c2] = [
        cfg.block_out_channels[0] as usize,
        cfg.block_out_channels[1] as usize,
        cfg.block_out_channels[2] as usize,
    ];
    let (l1, l2, lmid) = (
        cfg.transformer_layers_per_block[1],
        cfg.transformer_layers_per_block[2],
        cfg.mid_block_transformer_layers,
    );
    let g = cfg.norm_num_groups;
    let hd = cfg.head_dim as usize;
    let h1_heads = cfg.num_heads_for(cfg.block_out_channels[1]);
    let h2_heads = cfg.num_heads_for(cfg.block_out_channels[2]);
    let in_sh = net.shape(sample)?;
    let (h0, w0) = (in_sh[2], in_sh[3]);
    let (h1, w1) = ((h0 / 2).max(1), (w0 / 2).max(1));
    let (hp1, wp1) = if raunet.pool_down1 {
        (h1.div_ceil(2), w1.div_ceil(2))
    } else {
        (h1, w1)
    };

    let msw_for = |stage: SdxlStageKind| -> Option<MswMsaCtx> {
        match hidiffusion {
            Some(hd_step) if hd_step.config.apply_window_attn => match stage {
                SdxlStageKind::Down1Stage0 => Some((hd_step.seed, hd_step.step_idx, 0)),
                SdxlStageKind::Down1Stage1 => Some((hd_step.seed, hd_step.step_idx, 2)),
                SdxlStageKind::Up1Stage0 => Some((hd_step.seed, hd_step.step_idx, 4)),
                SdxlStageKind::Up1Stage1 => Some((hd_step.seed, hd_step.step_idx, 6)),
                SdxlStageKind::Up1Stage2 => Some((hd_step.seed, hd_step.step_idx, 8)),
                _ => None,
            },
            _ => None,
        }
    };

    let emb_silu = sdxl_time_add_embed_net(net, t_sin, add_emb_in, cfg)?;
    let skip0 = net.conv2d_grouped("conv_in", sample, c0, [3, 3], [1, 1], [1, 1], 1, BiasMode::Required)?;

    // Stage 0: Down0Conv (`down_blocks.0`)
    let (skip1, skip2, skip3) = net.block_named("down_blocks.0", |b| {
        let h = resnet_block_2d_net(&b.sub("resnets.0"), skip0, emb_silu, c0, c0, g)?;
        let s1 = h;
        let h = resnet_block_2d_net(&b.sub("resnets.1"), h, emb_silu, c0, c0, g)?;
        let s2 = h;
        let d = b.sub("downsamplers.0").conv2d_grouped(
            "conv",
            h,
            c0,
            [3, 3],
            [2, 2],
            [1, 1],
            1,
            BiasMode::Required,
        )?;
        Ok((s1, s2, d))
    })?;

    // Stage 1: Down1Stage0 (`down_blocks.1` resnets.0 + attentions.0 + optional RAU-Net pool)
    let skip4 = net.block_named("down_blocks.1", |b| {
        let h = resnet_block_2d_net(&b.sub("resnets.0"), skip3, emb_silu, c0, c1, g)?;
        let ip_ctx = ip_arg.map(|(spec, tok)| spec.for_stage(SdxlStageKind::Down1Stage0, tok));
        let h = transformer_2d_net(
            &b.sub("attentions.0"),
            h,
            prompt_embeds,
            text_tokens,
            l1,
            c1,
            h1_heads,
            hd,
            g,
            ip_ctx.as_ref(),
            msw_for(SdxlStageKind::Down1Stage0),
        )?;
        if raunet.pool_down1 {
            avg_pool2d_2x2_ceil_nchw_net(b, h)
        } else {
            Ok(h)
        }
    })?;

    // Stage 2: Down1Stage1 (`down_blocks.1` resnets.1 + attentions.1 + downsamplers.0)
    let (skip5, skip6) = net.block_named("down_blocks.1", |b| {
        let h = resnet_block_2d_net(&b.sub("resnets.1"), skip4, emb_silu, c1, c1, g)?;
        let ip_ctx = ip_arg.map(|(spec, tok)| spec.for_stage(SdxlStageKind::Down1Stage1, tok));
        let h = transformer_2d_net(
            &b.sub("attentions.1"),
            h,
            prompt_embeds,
            text_tokens,
            l1,
            c1,
            h1_heads,
            hd,
            g,
            ip_ctx.as_ref(),
            msw_for(SdxlStageKind::Down1Stage1),
        )?;
        let d = if raunet.stride4_down1 {
            b.sub("downsamplers.0").conv2d_grouped(
                &format!("conv{DILATED_5X5_SUFFIX}"),
                h,
                c1,
                [5, 5],
                [4, 4],
                [2, 2],
                1,
                BiasMode::Required,
            )?
        } else {
            b.sub("downsamplers.0").conv2d_grouped(
                "conv",
                h,
                c1,
                [3, 3],
                [2, 2],
                [1, 1],
                1,
                BiasMode::Required,
            )?
        };
        Ok((h, d))
    })?;

    // Stage 3: Down2Stage0 (`down_blocks.2` resnets.0 + attentions.0)
    let skip7 = net.block_named("down_blocks.2", |b| {
        let h = resnet_block_2d_net(&b.sub("resnets.0"), skip6, emb_silu, c1, c2, g)?;
        let ip_ctx = ip_arg.map(|(spec, tok)| spec.for_stage(SdxlStageKind::Down2Stage0, tok));
        transformer_2d_net(
            &b.sub("attentions.0"),
            h,
            prompt_embeds,
            text_tokens,
            l2,
            c2,
            h2_heads,
            hd,
            g,
            ip_ctx.as_ref(),
            None,
        )
    })?;

    // Stage 4: Down2Stage1 (`down_blocks.2` resnets.1 + attentions.1)
    let skip8 = net.block_named("down_blocks.2", |b| {
        let h = resnet_block_2d_net(&b.sub("resnets.1"), skip7, emb_silu, c2, c2, g)?;
        let ip_ctx = ip_arg.map(|(spec, tok)| spec.for_stage(SdxlStageKind::Down2Stage1, tok));
        transformer_2d_net(
            &b.sub("attentions.1"),
            h,
            prompt_embeds,
            text_tokens,
            l2,
            c2,
            h2_heads,
            hd,
            g,
            ip_ctx.as_ref(),
            None,
        )
    })?;

    // Stage 5: MidBlock (`mid_block`) + optional ControlNet residual injection!
    let mut skips = [skip0, skip1, skip2, skip3, skip4, skip5, skip6, skip7, skip8];
    let mid_out = net.block_named("mid_block", |b| {
        let h = resnet_block_2d_net(&b.sub("resnets.0"), skips[8], emb_silu, c2, c2, g)?;
        let ip_ctx = ip_arg.map(|(spec, tok)| spec.for_stage(SdxlStageKind::MidBlock, tok));
        let h = transformer_2d_net(
            &b.sub("attentions.0"),
            h,
            prompt_embeds,
            text_tokens,
            lmid,
            c2,
            h2_heads,
            hd,
            g,
            ip_ctx.as_ref(),
            None,
        )?;
        let mut h = resnet_block_2d_net(&b.sub("resnets.1"), h, emb_silu, c2, c2, g)?;
        if let Some(res) = residuals {
            h = b.add(h, res[9])?;
        }
        Ok(h)
    })?;
    if let Some(res) = residuals {
        for i in 0..9 {
            skips[i] = net.add(skips[i], res[i])?;
        }
    }

    // Stage 6: Up0Stage0
    let cur = net.block_named("up_blocks.0", |b| {
        let cat = b.concat(&[mid_out, skips[8]], 1)?;
        let h = resnet_block_2d_net(&b.sub("resnets.0"), cat, emb_silu, c2 + c2, c2, g)?;
        let ip_ctx = ip_arg.map(|(spec, tok)| spec.for_stage(SdxlStageKind::Up0Stage0, tok));
        transformer_2d_net(
            &b.sub("attentions.0"),
            h,
            prompt_embeds,
            text_tokens,
            l2,
            c2,
            h2_heads,
            hd,
            g,
            ip_ctx.as_ref(),
            None,
        )
    })?;

    // Stage 7: Up0Stage1
    let cur = net.block_named("up_blocks.0", |b| {
        let cat = b.concat(&[cur, skips[7]], 1)?;
        let h = resnet_block_2d_net(&b.sub("resnets.1"), cat, emb_silu, c2 + c2, c2, g)?;
        let ip_ctx = ip_arg.map(|(spec, tok)| spec.for_stage(SdxlStageKind::Up0Stage1, tok));
        transformer_2d_net(
            &b.sub("attentions.1"),
            h,
            prompt_embeds,
            text_tokens,
            l2,
            c2,
            h2_heads,
            hd,
            g,
            ip_ctx.as_ref(),
            None,
        )
    })?;

    // Stage 8: Up0Stage2 + upsamplers.0
    let cur = net.block_named("up_blocks.0", |b| {
        let cat = b.concat(&[cur, skips[6]], 1)?;
        let h = resnet_block_2d_net(&b.sub("resnets.2"), cat, emb_silu, c2 + c1, c2, g)?;
        let ip_ctx = ip_arg.map(|(spec, tok)| spec.for_stage(SdxlStageKind::Up0Stage2, tok));
        let h = transformer_2d_net(
            &b.sub("attentions.2"),
            h,
            prompt_embeds,
            text_tokens,
            l2,
            c2,
            h2_heads,
            hd,
            g,
            ip_ctx.as_ref(),
            None,
        )?;
        let up = if raunet.pool_down1 || raunet.stride4_down1 {
            upsample_nearest_to_hw_nchw_net(b, h, hp1, wp1)?
        } else {
            upsample_nearest_to_hw_nchw_net(b, h, h1, w1)?
        };
        b.sub("upsamplers.0")
            .conv2d_grouped("conv", up, c2, [3, 3], [1, 1], [1, 1], 1, BiasMode::Required)
    })?;

    // Stage 9: Up1Stage0
    let cur = net.block_named("up_blocks.1", |b| {
        let cat = b.concat(&[cur, skips[5]], 1)?;
        let h = resnet_block_2d_net(&b.sub("resnets.0"), cat, emb_silu, c2 + c1, c1, g)?;
        let ip_ctx = ip_arg.map(|(spec, tok)| spec.for_stage(SdxlStageKind::Up1Stage0, tok));
        transformer_2d_net(
            &b.sub("attentions.0"),
            h,
            prompt_embeds,
            text_tokens,
            l1,
            c1,
            h1_heads,
            hd,
            g,
            ip_ctx.as_ref(),
            msw_for(SdxlStageKind::Up1Stage0),
        )
    })?;

    // Stage 10: Up1Stage1
    let cur = net.block_named("up_blocks.1", |b| {
        let cat = b.concat(&[cur, skips[4]], 1)?;
        let h = resnet_block_2d_net(&b.sub("resnets.1"), cat, emb_silu, c1 + c1, c1, g)?;
        let ip_ctx = ip_arg.map(|(spec, tok)| spec.for_stage(SdxlStageKind::Up1Stage1, tok));
        transformer_2d_net(
            &b.sub("attentions.1"),
            h,
            prompt_embeds,
            text_tokens,
            l1,
            c1,
            h1_heads,
            hd,
            g,
            ip_ctx.as_ref(),
            msw_for(SdxlStageKind::Up1Stage1),
        )
    })?;

    Ok((cur, [skips[0], skips[1], skips[2], skips[3]], emb_silu))
}

/// Record the tail of the SDXL UNet (`up_blocks.1.stage2` + `up_blocks.2` + `conv_norm_out` + `conv_out`).
#[allow(clippy::too_many_arguments)]
fn sdxl_unet_suffix_from_up1_stage2<'p>(
    net: &Net<'p>,
    cur_h1: Value<'p>,
    skips_0_3: [Value<'p>; 4],
    emb_silu: Value<'p>,
    prompt_embeds: Value<'p>,
    text_tokens: usize,
    ip_arg: Option<(&UnetIpGraphSpec<'_>, Value<'p>)>,
    hidiffusion: Option<HiDiffusionStep>,
    h0: usize,
    w0: usize,
    cfg: &SdxlConfig,
) -> AuthorResult<Value<'p>> {
    let [c0, c1] = [
        cfg.block_out_channels[0] as usize,
        cfg.block_out_channels[1] as usize,
    ];
    let l1 = cfg.transformer_layers_per_block[1];
    let g = cfg.norm_num_groups;
    let hd = cfg.head_dim as usize;
    let h1_heads = cfg.num_heads_for(cfg.block_out_channels[1]);
    let msw_up1_2 = match hidiffusion {
        Some(hd_step) if hd_step.config.apply_window_attn => Some((hd_step.seed, hd_step.step_idx, 8)),
        _ => None,
    };

    // Stage 11: Up1Stage2 + upsamplers.0
    let cur = net.block_named("up_blocks.1", |b| {
        let cat = b.concat(&[cur_h1, skips_0_3[3]], 1)?;
        let h = resnet_block_2d_net(&b.sub("resnets.2"), cat, emb_silu, c1 + c0, c1, g)?;
        let ip_ctx = ip_arg.map(|(spec, tok)| spec.for_stage(SdxlStageKind::Up1Stage2, tok));
        let h = transformer_2d_net(
            &b.sub("attentions.2"),
            h,
            prompt_embeds,
            text_tokens,
            l1,
            c1,
            h1_heads,
            hd,
            g,
            ip_ctx.as_ref(),
            msw_up1_2,
        )?;
        let up = upsample_nearest_to_hw_nchw_net(b, h, h0, w0)?;
        b.sub("upsamplers.0")
            .conv2d_grouped("conv", up, c1, [3, 3], [1, 1], [1, 1], 1, BiasMode::Required)
    })?;

    // Stage 12: Up2Conv (`up_blocks.2`)
    let cur = net.block_named("up_blocks.2", |b| {
        let h = resnet_block_2d_net(
            &b.sub("resnets.0"),
            b.concat(&[cur, skips_0_3[2]], 1)?,
            emb_silu,
            c1 + c0,
            c0,
            g,
        )?;
        let h = resnet_block_2d_net(
            &b.sub("resnets.1"),
            b.concat(&[h, skips_0_3[1]], 1)?,
            emb_silu,
            c0 + c0,
            c0,
            g,
        )?;
        resnet_block_2d_net(
            &b.sub("resnets.2"),
            b.concat(&[h, skips_0_3[0]], 1)?,
            emb_silu,
            c0 + c0,
            c0,
            g,
        )
    })?;

    // Pinned suffix: conv_norm_out -> silu -> conv_out
    let normed = net.group_norm("conv_norm_out", cur, g, SDXL_RESNET_NORM_EPS)?;
    let act = net.silu(normed)?;
    net.conv2d_grouped(
        "conv_out",
        act,
        cfg.out_channels as usize,
        [3, 3],
        [1, 1],
        [1, 1],
        1,
        BiasMode::Required,
    )
}

/// Complete single-graph SDXL UNet forward (used for all standard, ControlNet, IP-Adapter, and
/// HiDiffusion `Normal` / `Stride4Only` steps, plus single-source-of-truth manifest derivation).
#[allow(clippy::too_many_arguments)]
pub fn sdxl_unet_forward<'p>(
    net: &Net<'p>,
    sample: Value<'p>,
    t_sin: Value<'p>,
    add_emb_in: Value<'p>,
    prompt_embeds: Value<'p>,
    text_tokens: usize,
    residuals: Option<&[Value<'p>]>,
    ip_arg: Option<(&IpAdapterScale, Value<'p>, usize)>,
    hidiffusion: Option<HiDiffusionStep>,
    raunet: RaunetMode,
    cfg: &SdxlConfig,
) -> AuthorResult<Value<'p>> {
    let sh = net.shape(sample)?;
    let (h0, w0) = (sh[2], sh[3]);
    let ip_spec = ip_arg.map(|(scale, _, ip_len)| UnetIpGraphSpec::new(cfg, ip_len, scale));
    let ip_pair = ip_spec
        .as_ref()
        .zip(ip_arg.map(|(_, tok, _)| tok));
    let (h_up1_1, skips_0_3, emb_silu) = sdxl_unet_prefix_through_up1_stage1(
        net,
        sample,
        t_sin,
        add_emb_in,
        prompt_embeds,
        text_tokens,
        residuals,
        ip_pair,
        hidiffusion,
        raunet,
        cfg,
    )?;
    sdxl_unet_suffix_from_up1_stage2(
        net,
        h_up1_1,
        skips_0_3,
        emb_silu,
        prompt_embeds,
        text_tokens,
        ip_pair,
        hidiffusion,
        h0,
        w0,
        cfg,
    )
}

// ============================================================================
// Executable `SdxlUnet` on `strassen::author` + `CudaExecBackend` + `OomStepDownRunner`
// ============================================================================

/// Plan cache hit/miss diagnostics for [`SdxlUnet`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SdxlPlanCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub last_graph_fingerprint: u64,
    pub cached_entries: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct UnetPlanKey {
    dtype: DType,
    batch: usize,
    h0: usize,
    w0: usize,
    text_tokens: usize,
    has_residuals: bool,
    ip_len: usize,
    ip_scale_fp: u64,
    raunet: RaunetMode,
    msw_msa: Option<(u64, usize)>,
    lora_epoch: u64,
    usable_vram_bytes: u64,
    vram_cap_bytes: Option<u64>,
}

/// Execute `graph` under `ladder` via [`CudaExecBackend`], using CUDA Graph capture/replay on
/// tier 0 (`FullResident` without streaming) when enabled and falling back automatically through
/// [`OomStepDownRunner`] on OOM.
pub(crate) fn run_plan_ladder(
    graph: &OpGraph,
    ladder: &PlanLadder,
    backend: &mut CudaExecBackend,
    inputs: &BTreeMap<ValId, Vec<u8>>,
) -> std::result::Result<(ExecOutput, StepDownReceipt), ExecError> {
    if backend.config().enable_cuda_graphs
        && let Some(primary) = ladder.plans.first()
        && primary.residency_mode == ResidencyMode::FullResident
        && primary.ring_slots == 0
    {
        match backend.execute_plan_with_graph_capture(graph, primary, inputs) {
            Ok(out) => {
                return Ok((
                    out,
                    StepDownReceipt {
                        winning_tier_index: 0,
                        winning_mode: primary.residency_mode,
                        step_downs: 0,
                        attempts: vec![StepDownAttempt {
                            tier_index: 0,
                            residency_mode: primary.residency_mode,
                            peak_total_vram_bytes: primary.peak_total_vram_bytes,
                            outcome: StepDownOutcome::Succeeded,
                        }],
                    },
                ));
            }
            Err(ExecError::OutOfMemory { .. }) if ladder.plans.len() > 1 => {
                backend.drain_and_release_ephemeral();
                let remaining = PlanLadder {
                    graph_fingerprint: ladder.graph_fingerprint,
                    min_floor_bytes: ladder.min_floor_bytes,
                    effective_cap_bytes: ladder.effective_cap_bytes,
                    plans: ladder.plans[1..].to_vec(),
                };
                let (out, mut receipt) =
                    OomStepDownRunner::run(graph, &remaining, backend, inputs)?;
                receipt.winning_tier_index += 1;
                receipt.step_downs += 1;
                return Ok((out, receipt));
            }
            Err(err) => return Err(err),
        }
    }
    OomStepDownRunner::run(graph, ladder, backend, inputs)
}

enum CachedUnetPlan {
    Unified {
        graph_fp: u64,
        graph: OpGraph,
        ladder: PlanLadder,
    },
    SplitBicubic {
        graph_fp: u64,
        graph_a: OpGraph,
        ladder_a: PlanLadder,
        graph_b: OpGraph,
        ladder_b: PlanLadder,
    },
}

/// Complete executable SDXL UNet on `strassen::author` + `CudaExecBackend` + `OomStepDownRunner`.
pub struct SdxlUnet {
    pub config: SdxlConfig,
    resolver: MemoryWeightResolver,
    source: Arc<SdxlWeightSource>,
    backend: CudaExecBackend,
    hw_budget: HardwareBudget,
    dtype: DType,
    lora_epoch: u64,
    bound_ip_ptr: usize,
    plan_cache: HashMap<UnetPlanKey, CachedUnetPlan>,
    cache_hits: u64,
    cache_misses: u64,
    last_graph_fp: u64,
}

impl std::fmt::Debug for SdxlUnet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SdxlUnet")
            .field("config", &self.config)
            .field("dtype", &self.dtype)
            .field("lora_epoch", &self.lora_epoch)
            .field("cached_plans", &self.plan_cache.len())
            .finish()
    }
}

impl SdxlUnet {
    /// Load an SDXL UNet from a TensorFS `Checkpoint` component (`"unet"`).
    pub fn from_checkpoint(
        config: SdxlConfig,
        checkpoint: Arc<Checkpoint>,
        component: &str,
        engine: Arc<Engine>,
        hw_budget: HardwareBudget,
    ) -> Result<Self> {
        let dtype = DType::Bf16;
        let (source, resolver) = SdxlWeightSource::from_checkpoint(
            checkpoint,
            component,
            None,
            dtype,
            LoraSet::empty_arc(),
            Some("unet"),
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

    /// Construct a deterministic synthetic SDXL UNet (for CPU/CUDA parity & unit tests).
    pub fn synthetic(config: SdxlConfig, engine: Arc<Engine>, seed: u64) -> Result<Self> {
        let dtype = DType::Bf16;
        let model = SdxlModel::new(config.clone());
        let shapes: BTreeMap<String, Vec<usize>> = model
            .expected_tensors()
            .into_iter()
            .map(|t| (t.key, t.shape.into_iter().map(|d| d as usize).collect()))
            .collect();
        let (source, resolver) = SdxlWeightSource::synthetic(
            shapes,
            seed,
            dtype,
            LoraSet::empty_arc(),
            Some("unet"),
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

    fn from_parts(
        config: SdxlConfig,
        resolver: MemoryWeightResolver,
        source: Arc<SdxlWeightSource>,
        engine: Arc<Engine>,
        hw_budget: HardwareBudget,
        dtype: DType,
    ) -> Self {
        let mut backend = CudaExecBackend::new(engine);
        backend.bind_weight_source(Arc::clone(&source) as Arc<dyn WeightByteSource>);
        Self {
            config,
            resolver,
            source,
            backend,
            hw_budget,
            dtype,
            lora_epoch: 0,
            bound_ip_ptr: 0,
            plan_cache: HashMap::new(),
            cache_hits: 0,
            cache_misses: 0,
            last_graph_fp: 0,
        }
    }

    /// Override the backend directly (e.g. for OOM-step-down testing with custom `LiveBackendConfig`).
    pub fn with_backend(mut self, mut backend: CudaExecBackend) -> Self {
        backend.bind_weight_source(Arc::clone(&self.source) as Arc<dyn WeightByteSource>);
        self.backend = backend;
        self.bound_ip_ptr = 0;
        self.plan_cache.clear();
        self
    }

    /// Update hardware residency budget (plan cache automatically keys on `usable_vram_bytes` & cap).
    pub fn set_hw_budget(&mut self, hw_budget: HardwareBudget) {
        self.hw_budget = hw_budget;
    }

    /// Update active runtime LoRA / DoRA adapters without reloading base weights.
    pub fn set_loras(&mut self, loras: Arc<LoraSet>) {
        if Arc::ptr_eq(self.source.loras(), &loras)
            || (self.source.loras().is_empty() && loras.is_empty())
        {
            return;
        }
        self.source = Arc::new(self.source.with_loras(loras));
        self.lora_epoch = self.lora_epoch.wrapping_add(1);
        self.bound_ip_ptr = usize::MAX; // force rebind on next forward
        self.backend
            .bind_weight_source(Arc::clone(&self.source) as Arc<dyn WeightByteSource>);
        self.plan_cache.clear();
    }

    /// Release ephemeral GPU arena/staging allocations via `ExecBackend::drain_and_release_ephemeral`.
    pub fn release_ephemera(&mut self) {
        self.backend.drain_and_release_ephemeral();
    }

    #[inline]
    pub fn backend(&self) -> &CudaExecBackend {
        &self.backend
    }

    #[inline]
    pub fn backend_mut(&mut self) -> &mut CudaExecBackend {
        &mut self.backend
    }

    #[inline]
    pub fn plan_cache_stats(&self) -> SdxlPlanCacheStats {
        SdxlPlanCacheStats {
            hits: self.cache_hits,
            misses: self.cache_misses,
            last_graph_fingerprint: self.last_graph_fp,
            cached_entries: self.plan_cache.len(),
        }
    }

    fn ensure_weight_source_bound(&mut self, ip_source: Option<&Arc<SdxlWeightSource>>) {
        let desired_ptr = ip_source.map_or(0usize, |s| Arc::as_ptr(s) as usize);
        if desired_ptr == self.bound_ip_ptr {
            return;
        }
        self.bound_ip_ptr = desired_ptr;
        if let Some(ip_src) = ip_source {
            let composite = Arc::new(CompositeWeightSource {
                model: Arc::clone(&self.source),
                ip_adapter: Some(Arc::clone(ip_src)),
            });
            self.backend
                .bind_weight_source(composite as Arc<dyn WeightByteSource>);
        } else {
            self.backend
                .bind_weight_source(Arc::clone(&self.source) as Arc<dyn WeightByteSource>);
        }
    }

    /// Run raw UNet forward on host FP32 `[batch, in_channels, h0, w0]` sample, returning
    /// `[batch, out_channels, h0, w0]` FP32 noise prediction.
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
    ) -> Result<Vec<f32>> {
        self.forward_with_conditioning(
            sample_f32,
            batch,
            h0,
            w0,
            timestep,
            prompt_embeds_f32,
            text_tokens,
            add_emb_in_f32,
            None,
            None,
            None,
            None,
        )
    }

    /// Run raw UNet forward with optional ControlNet residuals, IP-Adapter Plus steering, and
    /// HiDiffusion RAU-Net / MSW-MSA.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_conditioning(
        &mut self,
        sample_f32: &[f32],
        batch: usize,
        h0: usize,
        w0: usize,
        timestep: f64,
        prompt_embeds_f32: &[f32],
        text_tokens: usize,
        add_emb_in_f32: &[f32],
        residuals: Option<&ControlNetResiduals>,
        ip_adapter: Option<&IpAdapterSteering<'_>>,
        hidiffusion: Option<HiDiffusionStep>,
        raunet_override: Option<RaunetMode>,
    ) -> Result<Vec<f32>> {
        let in_c = self.config.in_channels as usize;
        let c0 = self.config.block_out_channels[0] as usize;
        let c1 = self.config.block_out_channels[1] as usize;
        let c2 = self.config.block_out_channels[2] as usize;
        let cross = self.config.cross_attention_dim as usize;
        let add_in = self.config.add_embed_in_dim as usize;

        if batch == 0 || h0 == 0 || w0 == 0 || text_tokens == 0 {
            return Err(SdxlError::Config(format!(
                "SdxlUnet requires positive dims, got batch={batch}, h0={h0}, w0={w0}, text_tokens={text_tokens}"
            )));
        }
        if sample_f32.len() != batch * in_c * h0 * w0 {
            return Err(SdxlError::Config(format!(
                "SdxlUnet sample length {} != expected {}",
                sample_f32.len(),
                batch * in_c * h0 * w0
            )));
        }
        if prompt_embeds_f32.len() != batch * text_tokens * cross {
            return Err(SdxlError::Config(format!(
                "SdxlUnet prompt_embeds length {} != expected {}",
                prompt_embeds_f32.len(),
                batch * text_tokens * cross
            )));
        }
        if add_emb_in_f32.len() != batch * add_in {
            return Err(SdxlError::Config(format!(
                "SdxlUnet add_emb_in length {} != expected {}",
                add_emb_in_f32.len(),
                batch * add_in
            )));
        }

        let raunet = raunet_override.unwrap_or_else(|| match hidiffusion {
            Some(hd) if hd.config.apply_raunet => {
                RaunetMode::for_sdxl(h0, w0, hd.step_idx, hd.total_steps)
            }
            _ => RaunetMode::default(),
        });

        if let Some(res) = residuals {
            if raunet.pool_down1 || raunet.stride4_down1 {
                return Err(SdxlError::Config(
                    "ControlNet residuals cannot be combined with HiDiffusion RAU-Net spatial scaling"
                        .into(),
                ));
            }
            res.validate_for_unet(&self.config, batch, h0, w0)?;
        }

        let active_ip: Option<(&IpAdapterSteering<'_>, usize)> = match ip_adapter {
            Some(ip) => {
                let ip_len = ip.validate_for_unet(&self.config, batch)?;
                if ip.scale.is_all_zero() {
                    None
                } else {
                    Some((ip, ip_len))
                }
            }
            None => None,
        };

        self.ensure_weight_source_bound(active_ip.map(|(ip, _)| &ip.weights.source));

        let ip_len = active_ip.map_or(0, |(_, l)| l);
        let ip_scale_fp = active_ip.map_or(0u64, |(ip, _)| ip.scale.fingerprint());
        let msw_key = hidiffusion
            .filter(|hd| hd.config.apply_window_attn)
            .map(|hd| (hd.seed, hd.step_idx));

        let plan_key = UnetPlanKey {
            dtype: self.dtype,
            batch,
            h0,
            w0,
            text_tokens,
            has_residuals: residuals.is_some(),
            ip_len,
            ip_scale_fp,
            raunet,
            msw_msa: msw_key,
            lora_epoch: self.lora_epoch,
            usable_vram_bytes: self.hw_budget.usable_vram_bytes,
            vram_cap_bytes: self.hw_budget.vram_cap_bytes,
        };

        let (h1, w1) = ((h0 / 2).max(1), (w0 / 2).max(1));
        let (h2, w2) = ((h1 / 2).max(1), (w1 / 2).max(1));
        let (hp1, wp1) = if raunet.pool_down1 {
            (h1.div_ceil(2), w1.div_ceil(2))
        } else {
            (h1, w1)
        };

        if !self.plan_cache.contains_key(&plan_key) {
            self.cache_misses += 1;
            let rec_resolver = UnetRecordResolver {
                model: &self.resolver,
                ip_adapter: active_ip.map(|(ip, _)| &ip.weights.resolver),
                enable_dilated_down1: raunet.stride4_down1,
            };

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
                    "prompt_embeds".into(),
                    TensorDesc::contiguous(vec![batch, text_tokens, cross], self.dtype),
                ),
            ];
            if residuals.is_some() {
                let res_shapes = [
                    [batch, c0, h0, w0],
                    [batch, c0, h0, w0],
                    [batch, c0, h0, w0],
                    [batch, c0, h1, w1],
                    [batch, c1, h1, w1],
                    [batch, c1, h1, w1],
                    [batch, c1, h2, w2],
                    [batch, c2, h2, w2],
                    [batch, c2, h2, w2],
                    [batch, c2, h2, w2],
                ];
                for (i, sh) in res_shapes.iter().enumerate() {
                    in_descs.push((
                        format!("res_{i}"),
                        TensorDesc::new(sh.to_vec(), self.dtype, Layout::Nchw),
                    ));
                }
            }
            if ip_len > 0 {
                in_descs.push((
                    "ip_tokens".into(),
                    TensorDesc::contiguous(vec![batch, ip_len, cross], self.dtype),
                ));
            }
            let in_refs: Vec<(&str, TensorDesc)> = in_descs
                .iter()
                .map(|(n, d)| (n.as_str(), d.clone()))
                .collect();

            let cached = if !raunet.pool_down1 {
                let graph = Net::record(&in_refs, &rec_resolver, |net, xs| {
                    let res_slice = if residuals.is_some() {
                        Some(&xs[4..14])
                    } else {
                        None
                    };
                    let ip_idx = if residuals.is_some() { 14 } else { 4 };
                    let ip_arg = active_ip.map(|(ip, len)| (&ip.scale, xs[ip_idx], len));
                    sdxl_unet_forward(
                        net,
                        xs[0],
                        xs[1],
                        xs[2],
                        xs[3],
                        text_tokens,
                        res_slice,
                        ip_arg,
                        hidiffusion,
                        raunet,
                        &self.config,
                    )
                })?;
                let graph_fp = fold_graph_fp(graph.fingerprint);
                let ladder = compile_plan_for(&graph, &self.backend, &self.hw_budget)?;
                CachedUnetPlan::Unified {
                    graph_fp,
                    graph,
                    ladder,
                }
            } else {
                // HiDiffusion `pool_down1`: split cleanly at Up1Stage1 for exact host bicubic
                // upsample `[B, c1, hp1, wp1] -> [B, c1, h1, w1]`.
                let graph_a = Net::record_multi(&in_refs, &rec_resolver, |net, xs| {
                    let ip_spec =
                        active_ip.map(|(ip, len)| UnetIpGraphSpec::new(&self.config, len, &ip.scale));
                    let ip_pair = ip_spec.as_ref().map(|s| (s, xs[4]));
                    let (h_up1_1, skips, emb_silu) = sdxl_unet_prefix_through_up1_stage1(
                        net,
                        xs[0],
                        xs[1],
                        xs[2],
                        xs[3],
                        text_tokens,
                        None,
                        ip_pair,
                        hidiffusion,
                        raunet,
                        &self.config,
                    )?;
                    Ok(vec![h_up1_1, skips[0], skips[1], skips[2], skips[3], emb_silu])
                })?;
                let te = self.config.time_embed_dim as usize;
                let mut b_descs: Vec<(String, TensorDesc)> = vec![
                    (
                        "cur_h1".into(),
                        TensorDesc::new(vec![batch, c1, h1, w1], self.dtype, Layout::Nchw),
                    ),
                    (
                        "skip0".into(),
                        TensorDesc::new(vec![batch, c0, h0, w0], self.dtype, Layout::Nchw),
                    ),
                    (
                        "skip1".into(),
                        TensorDesc::new(vec![batch, c0, h0, w0], self.dtype, Layout::Nchw),
                    ),
                    (
                        "skip2".into(),
                        TensorDesc::new(vec![batch, c0, h0, w0], self.dtype, Layout::Nchw),
                    ),
                    (
                        "skip3".into(),
                        TensorDesc::new(vec![batch, c0, h1, w1], self.dtype, Layout::Nchw),
                    ),
                    (
                        "emb_silu".into(),
                        TensorDesc::contiguous(vec![batch, te], self.dtype),
                    ),
                    (
                        "prompt_embeds".into(),
                        TensorDesc::contiguous(vec![batch, text_tokens, cross], self.dtype),
                    ),
                ];
                if ip_len > 0 {
                    b_descs.push((
                        "ip_tokens".into(),
                        TensorDesc::contiguous(vec![batch, ip_len, cross], self.dtype),
                    ));
                }
                let b_refs: Vec<(&str, TensorDesc)> =
                    b_descs.iter().map(|(n, d)| (n.as_str(), d.clone())).collect();
                let graph_b = Net::record(&b_refs, &rec_resolver, |net, xs| {
                    let ip_spec =
                        active_ip.map(|(ip, len)| UnetIpGraphSpec::new(&self.config, len, &ip.scale));
                    let ip_pair = ip_spec.as_ref().map(|s| (s, xs[7]));
                    sdxl_unet_suffix_from_up1_stage2(
                        net,
                        xs[0],
                        [xs[1], xs[2], xs[3], xs[4]],
                        xs[5],
                        xs[6],
                        text_tokens,
                        ip_pair,
                        hidiffusion,
                        h0,
                        w0,
                        &self.config,
                    )
                })?;
                let graph_fp = fold_graph_fp(graph_a.fingerprint)
                    ^ fold_graph_fp(graph_b.fingerprint).rotate_left(17);
                let ladder_a = compile_plan_for(&graph_a, &self.backend, &self.hw_budget)?;
                let ladder_b = compile_plan_for(&graph_b, &self.backend, &self.hw_budget)?;
                CachedUnetPlan::SplitBicubic {
                    graph_fp,
                    graph_a,
                    ladder_a,
                    graph_b,
                    ladder_b,
                }
            };

            // Keep cache bounded on dynamic HiDiffusion runs.
            if self.plan_cache.len() >= 16 {
                self.plan_cache.clear();
            }
            self.plan_cache.insert(plan_key.clone(), cached);
        } else {
            self.cache_hits += 1;
        }

        // Encode host inputs into target dtype.
        let single_t = sdxl_sinusoidal_embedding_f32(timestep, c0);
        let mut batch_t = Vec::with_capacity(c0 * batch);
        for _ in 0..batch {
            batch_t.extend_from_slice(&single_t);
        }
        let sample_bytes = encode_f32_slice(sample_f32, self.dtype);
        let t_bytes = encode_f32_slice(&batch_t, self.dtype);
        let add_bytes = encode_f32_slice(add_emb_in_f32, self.dtype);
        let prompt_bytes = encode_f32_slice(prompt_embeds_f32, self.dtype);
        let ip_bytes = active_ip.map(|(ip, _)| encode_f32_slice(ip.image_tokens_f32, self.dtype));

        let cached = self
            .plan_cache
            .get(&plan_key)
            .expect("cached plan present");

        match cached {
            CachedUnetPlan::Unified {
                graph_fp,
                graph,
                ladder,
            } => {
                self.last_graph_fp = *graph_fp;
                let mut input_map = BTreeMap::new();
                input_map.insert(graph.inputs[0], sample_bytes);
                input_map.insert(graph.inputs[1], t_bytes);
                input_map.insert(graph.inputs[2], add_bytes);
                input_map.insert(graph.inputs[3], prompt_bytes);
                let mut next_idx = 4usize;
                if let Some(res) = residuals {
                    for down in &res.down_block_res_samples {
                        input_map.insert(graph.inputs[next_idx], encode_f32_slice(down, self.dtype));
                        next_idx += 1;
                    }
                    input_map.insert(
                        graph.inputs[next_idx],
                        encode_f32_slice(&res.mid_block_res_sample, self.dtype),
                    );
                    next_idx += 1;
                }
                if let Some(ib) = ip_bytes {
                    input_map.insert(graph.inputs[next_idx], ib);
                }
                let (out, _) = run_plan_ladder(graph, ladder, &mut self.backend, &input_map)?;
                decode_f32_slice(&out.outputs[&graph.outputs[0]], self.dtype)
            }
            CachedUnetPlan::SplitBicubic {
                graph_fp,
                graph_a,
                ladder_a,
                graph_b,
                ladder_b,
            } => {
                self.last_graph_fp = *graph_fp;
                let mut map_a = BTreeMap::new();
                map_a.insert(graph_a.inputs[0], sample_bytes);
                map_a.insert(graph_a.inputs[1], t_bytes);
                map_a.insert(graph_a.inputs[2], add_bytes);
                map_a.insert(graph_a.inputs[3], prompt_bytes.clone());
                if let Some(ref ib) = ip_bytes {
                    map_a.insert(graph_a.inputs[4], ib.clone());
                }
                let (out_a, _) = run_plan_ladder(graph_a, ladder_a, &mut self.backend, &map_a)?;
                let h_up1_f32 = decode_f32_slice(&out_a.outputs[&graph_a.outputs[0]], self.dtype)?;
                let up_bicubic =
                    bicubic_upsample_nchw_f32(&h_up1_f32, batch, c1, hp1, wp1, h1, w1)?;

                let mut map_b = BTreeMap::new();
                map_b.insert(graph_b.inputs[0], encode_f32_slice(&up_bicubic, self.dtype));
                map_b.insert(graph_b.inputs[1], out_a.outputs[&graph_a.outputs[1]].clone());
                map_b.insert(graph_b.inputs[2], out_a.outputs[&graph_a.outputs[2]].clone());
                map_b.insert(graph_b.inputs[3], out_a.outputs[&graph_a.outputs[3]].clone());
                map_b.insert(graph_b.inputs[4], out_a.outputs[&graph_a.outputs[4]].clone());
                map_b.insert(graph_b.inputs[5], out_a.outputs[&graph_a.outputs[5]].clone());
                map_b.insert(graph_b.inputs[6], prompt_bytes);
                if let Some(ib) = ip_bytes {
                    map_b.insert(graph_b.inputs[7], ib);
                }
                let (out_b, _) = run_plan_ladder(graph_b, ladder_b, &mut self.backend, &map_b)?;
                decode_f32_slice(&out_b.outputs[&graph_b.outputs[0]], self.dtype)
            }
        }
    }

    /// Execute one SDXL UNet forward pass + FP32 CFG blend (`uncond + guidance * (cond - uncond)`),
    /// returning `[1, out_channels, h0, w0]` FP32 prediction ready for any sampler.
    #[allow(clippy::too_many_arguments)]
    pub fn predict_cfg_noise_with_hidiffusion(
        &mut self,
        latent_f32: &[f32],
        batch: usize,
        h0: usize,
        w0: usize,
        timestep: f64,
        sigma: f64,
        guidance: f32,
        prompt_embeds_f32: &[f32],
        text_tokens: usize,
        add_emb_in_f32: &[f32],
        residuals: Option<&ControlNetResiduals>,
        ip_adapter: Option<&IpAdapterSteering<'_>>,
        hidiffusion: Option<HiDiffusionStep>,
    ) -> Result<Vec<f32>> {
        if self.config.in_channels != self.config.out_channels {
            return Err(SdxlError::Config(format!(
                "SdxlUnet::predict_cfg_noise requires in_channels == out_channels (got in_channels={}, out_channels={}); \
                 for 9-ch inpainting UNets assemble the 9-ch sample via build_inpaint_9ch_unet_input_f32 \
                 and call forward_with_conditioning",
                self.config.in_channels, self.config.out_channels
            )));
        }
        let scale = scale_model_input_factor(sigma);
        let single_len = (self.config.in_channels as usize) * h0 * w0;
        if latent_f32.len() != single_len {
            return Err(SdxlError::Config(format!(
                "latent_f32 length {} != expected {single_len}",
                latent_f32.len()
            )));
        }
        let mut sample = Vec::with_capacity(single_len * batch);
        for _ in 0..batch {
            for &v in latent_f32 {
                sample.push(v * scale);
            }
        }
        let noise_pred = self.forward_with_conditioning(
            &sample,
            batch,
            h0,
            w0,
            timestep,
            prompt_embeds_f32,
            text_tokens,
            add_emb_in_f32,
            residuals,
            ip_adapter,
            hidiffusion,
            None,
        )?;
        if batch == 2 {
            let mut blended = vec![0.0_f32; single_len];
            sdxl_cfg_blend(
                &noise_pred[..single_len],
                &noise_pred[single_len..],
                guidance,
                &mut blended,
            );
            Ok(blended)
        } else {
            Ok(noise_pred)
        }
    }

    /// Execute one complete SDXL Euler denoising step in place on `latent_f32`.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_step(
        &mut self,
        latent_f32: &mut [f32],
        batch: usize,
        h0: usize,
        w0: usize,
        timestep: f64,
        sigma: f64,
        sigma_next: f64,
        guidance: f32,
        prompt_embeds_f32: &[f32],
        text_tokens: usize,
        add_emb_in_f32: &[f32],
        residuals: Option<&ControlNetResiduals>,
        ip_adapter: Option<&IpAdapterSteering<'_>>,
    ) -> Result<()> {
        let pred = self.predict_cfg_noise_with_hidiffusion(
            latent_f32,
            batch,
            h0,
            w0,
            timestep,
            sigma,
            guidance,
            prompt_embeds_f32,
            text_tokens,
            add_emb_in_f32,
            residuals,
            ip_adapter,
            None,
        )?;
        euler_discrete_step_f32(latent_f32, &pred, sigma, sigma_next, PredictionType::Epsilon);
        Ok(())
    }
}

#[cfg(test)]
pub(crate) use strassen_components::fixture::deterministic_f32_vec;

// ============================================================================
// SdxlModel topology & DitArchitecture (Single Source of Truth from `sdxl_unet_forward`)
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

    /// Single-source-of-truth manifest derived directly by recording [`sdxl_unet_forward`].
    pub fn derive_manifest(&self) -> (Vec<ExpectedTensor>, Vec<BlockGroupSpec>) {
        let c0 = self.config.block_out_channels[0] as usize;
        let in_c = self.config.in_channels as usize;
        let cross = self.config.cross_attention_dim as usize;
        let add_in = self.config.add_embed_in_dim as usize;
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
                "prompt_embeds",
                TensorDesc::contiguous(vec![1, 2, cross], DType::Bf16),
            ),
        ];
        let graph = Net::record(&inputs, &probe, |net, xs| {
            sdxl_unet_forward(
                net,
                xs[0],
                xs[1],
                xs[2],
                xs[3],
                2,
                None,
                None,
                None,
                RaunetMode::default(),
                &self.config,
            )
        })
        .expect("valid SdxlConfig forward recording");
        let stage_names: Vec<&str> = SdxlStageKind::ALL.iter().map(|s| s.name()).collect();
        derive_manifest_from_graph(
            &graph,
            "pinned_shared",
            &stage_names,
            &[],
            |_key, in_block| in_block,
        )
    }

    /// Expected tensors belonging to sequential stage `stage`.
    pub fn stage_expected(&self, stage: SdxlStageKind) -> Vec<ExpectedTensor> {
        let (tensors, groups) = self.derive_manifest();
        let target = stage.name();
        let keys: BTreeSet<String> = groups
            .into_iter()
            .find(|g| g.name == target)
            .map(|g| g.tensor_keys.into_iter().collect())
            .unwrap_or_default();
        tensors
            .into_iter()
            .filter(|t| keys.contains(&t.key))
            .collect()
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

    fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        self.derive_manifest().0
    }

    fn block_groups(&self) -> Vec<BlockGroupSpec> {
        self.derive_manifest().1
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::io::Read;

    use flate2::read::ZlibDecoder;
    use strassen::SmArch;
    use strassen::ctx::StepCtx;
    use strassen::exec::LiveBackendConfig;
    use strassen::kernels::QuantLane;
    use strassen::weights::WeightLoader;
    use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Location, Tensor as TfTensor};

    use super::*;
    use crate::scheduler::{
        PredictionType, SdxlSchedulerConfig, TimestepSpacing, build_sdxl_schedule,
        euler_discrete_step_f32, scale_model_input_factor, sdxl_added_time_embeds_f32,
        sdxl_cfg_blend, sdxl_pack_add_embedding_input_bf16, sdxl_time_ids,
    };
    use strassen_components::fixture::convert_bytes_to_bf16;
    use strassen_components::vae::autoencoder_kl::{
        VaeConfig, VaeDecoder, VaeDecoderModel, VaeVariant, flux2_unpatchify_bn_f32,
    };
    use strassen_media::image::{encode_png_rgb, encode_ppm_rgb, f32_chw_to_rgb_u8};

    fn load_family_keys(family: &str, component: &str) -> BTreeMap<String, Vec<u64>> {
        let path = format!(
            "{}/../../tensorfs-tools/families/{family}.json",
            env!("CARGO_MANIFEST_DIR")
        );
        let raw = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
        let spec: serde_json::Value = serde_json::from_str(&raw).unwrap();
        let mut map = BTreeMap::new();
        for item in spec["components"][component]["keys"].as_array().unwrap() {
            let k = item[0].as_str().unwrap().to_owned();
            let shape: Vec<u64> = item[1]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap())
                .collect();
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
            assert!(
                rust_map.insert(t.key.clone(), t.shape.clone()).is_none(),
                "dup key: {}",
                t.key
            );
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
        assert_eq!(
            SdxlConfig::from_component(&unet_comp).unwrap(),
            SdxlConfig::base_1_0()
        );

        let sdxl_vae_cfg =
            VaeConfig::from_component(&make_comp("AutoencoderKL", load_family_keys("sdxl", "vae")))
                .unwrap();
        assert_eq!(
            (
                sdxl_vae_cfg.variant,
                sdxl_vae_cfg.latent_channels,
                sdxl_vae_cfg.has_batch_norm
            ),
            (VaeVariant::Sdxl, 4, false)
        );

        let flux2_vae_cfg = VaeConfig::from_component(&make_comp(
            "AutoencoderKLFlux2",
            load_family_keys("flux-2", "vae"),
        ))
        .unwrap();
        assert_eq!(
            (
                flux2_vae_cfg.variant,
                flux2_vae_cfg.latent_channels,
                flux2_vae_cfg.has_batch_norm
            ),
            (VaeVariant::Flux2, 32, true)
        );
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
        let mut x: Vec<f32> = x0
            .iter()
            .zip(eps.iter())
            .map(|(&a, &e)| a + (sched.sigmas[0] as f32) * e)
            .collect();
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
        assert_eq!(
            sdxl_pack_add_embedding_input_bf16(&vec![0.1; 1280], tids, 256).len(),
            2816 * 2
        );
    }

    #[test]
    fn pure_rust_png_ppm_and_fp16_conversion_round_trip() {
        assert_eq!(f16_bits_to_f32(0x3c00), 1.0);
        assert_eq!(f16_bits_to_f32(0xbc00), -1.0);
        assert_eq!(f16_bits_to_f32(0x0000), 0.0);
        assert!((f16_bits_to_f32(0x3800) - 0.5).abs() < 1e-6);
        let f16_raw: Vec<u8> = [0x3c00u16, 0xbc00u16]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        assert_eq!(convert_bytes_to_bf16("F16", &f16_raw).unwrap().len(), 4);

        let chw = vec![
            -1.0_f32, 1.0, 0.0, f32::NAN, 0.0, -1.0, 1.0, 0.0, 1.0, 0.0, -1.0, 0.5,
        ];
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
        ZlibDecoder::new(&png[41..41 + idat_len])
            .read_to_end(&mut scanlines)
            .unwrap();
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
            add_embed_in_dim: 20,
            addition_time_embed_dim: 2,
            layers_per_block: 2,
            norm_num_groups: 2,
        }
    }

    #[test]
    fn cpu_e2e_sdxl_unet_warm_cache_determinism_oom_step_down_and_vae() {
        let cfg = mini_sdxl_config();

        // 1. Single-source manifest matches SdxlModel
        let model = SdxlModel::new(cfg.clone());
        assert_eq!(model.block_groups().len(), 14);
        assert!(model.expected_tensors().len() > 100);

        // 2. Real CPU UNet forward across all 13 stages with CFG batch=2, warm plan-cache reuse!
        let run_unet = |seed: u64| -> (Vec<f32>, SdxlPlanCacheStats) {
            let engine = Engine::cpu(SmArch::Sm89);
            let mut unet = SdxlUnet::synthetic(cfg.clone(), engine, seed).unwrap();
            let mut latent = deterministic_f32_vec(seed, 4 * 4 * 4, 0.5);
            let pe = deterministic_f32_vec(seed ^ 2, 2 * 3 * 8, 0.1);
            let add = deterministic_f32_vec(seed ^ 3, 2 * 20, 0.1);
            for &(t, s0, s1) in &[(900.0, 5.0, 3.0), (500.0, 3.0, 1.0), (100.0, 1.0, 0.0)] {
                unet.denoise_step(&mut latent, 2, 4, 4, t, s0, s1, 7.0, &pe, 3, &add, None, None)
                    .unwrap();
            }
            (latent, unet.plan_cache_stats())
        };

        let (out_a, stats) = run_unet(77);
        assert_eq!(stats.misses, 1, "first step compiles one unified OpGraph");
        assert_eq!(stats.hits, 2, "steps 2..3 reuse warm compiled PlanLadder");
        assert!(out_a.iter().all(|v| v.is_finite()));
        assert!(out_a.iter().any(|&v| v.abs() > 1e-4));

        let (det_a, _) = run_unet(55);
        let (det_b, _) = run_unet(55);
        assert_eq!(det_a, det_b);

        // 3. OOM-step-down parity: tight oom_limit_bytes forces step-down from tier 0 & matches bit-exact!
        let sample = deterministic_f32_vec(88, 2 * 4 * 4 * 4, 0.4);
        let pe = deterministic_f32_vec(89, 2 * 3 * 8, 0.1);
        let add = deterministic_f32_vec(90, 2 * 20, 0.1);
        let mut unet_full = SdxlUnet::synthetic(cfg.clone(), Engine::cpu(SmArch::Sm120), 91).unwrap();
        let out_full = unet_full
            .forward(&sample, 2, 4, 4, 500.0, &pe, 3, &add)
            .unwrap();
        let tier0_peak = match unet_full.plan_cache.values().next().unwrap() {
            CachedUnetPlan::Unified { ladder, .. } => {
                assert!(ladder.plans.len() >= 2, "13-stage UNet must produce multi-tier ladder");
                ladder.plans[0].peak_total_vram_bytes
            }
            _ => unreachable!(),
        };

        let oom_backend = CudaExecBackend::with_config(
            Engine::cpu(SmArch::Sm120),
            LiveBackendConfig {
                enable_cuda_graphs: false,
                oom_limit_bytes: Some(tier0_peak - 1),
            },
        );
        let mut unet_oom = SdxlUnet::synthetic(cfg.clone(), Engine::cpu(SmArch::Sm120), 91)
            .unwrap()
            .with_backend(oom_backend);
        let out_oom = unet_oom
            .forward(&sample, 2, 4, 4, 500.0, &pe, 3, &add)
            .unwrap();
        assert!(unet_oom.backend().stats().drain_count >= 1);
        assert_eq!(out_full, out_oom, "OOM step-down must produce bit-exact output");

        // 4. Mini Conv2d VAE CPU E2E (SDXL + FLUX.2 unpatchify+BN)
        let mini_vae = VaeConfig {
            block_out_channels: vec![4, 8],
            layers_per_block: 1,
            norm_num_groups: 2,
            ..VaeConfig::sdxl()
        };
        let v_eng = Engine::cpu(SmArch::Sm89);
        let v_dec = VaeDecoder::load(
            mini_vae,
            &WeightLoader::synthetic_on(Arc::clone(&v_eng), QuantLane::Bf16, 11),
        )
        .unwrap();
        let v_ctx = StepCtx::with_engine(v_eng, 256 * 1024).unwrap();
        v_ctx.begin_step();
        let z = v_ctx
            .from_host_f32_as_bf16(&deterministic_f32_vec(9, 4 * 4 * 4, 0.2), [1, 4, 4, 4])
            .unwrap()
            .with_layout(strassen::tensor::Layout::Nchw);
        let rgb = v_dec.decode_nchw(&v_ctx, &z, true).unwrap();
        assert_eq!(rgb.shape(), &[1, 3, 8, 8]);
        assert!(v_ctx.to_host_f32(&rgb).unwrap().iter().all(|v| v.is_finite()));

        let unp = flux2_unpatchify_bn_f32(
            &[1.0f32; 4 * 8],
            Some(&[0.5; 8]),
            Some(&[4.0; 8]),
            2,
            2,
            2,
            0.0,
        );
        assert_eq!(unp.len(), 2 * 4 * 4);
        assert!(unp.iter().all(|&v| (v - 2.5).abs() < 1e-5));
    }

    #[test]
    fn sdxl_unet_manifest_marks_quantizable_linears_and_keeps_pinned_convs_bf16() {
        let cfg = SdxlConfig::base_1_0();
        let expected = SdxlModel::new(cfg).expected_tensors();
        assert_eq!(expected.len(), 1680);
        let quantizable_count = expected.iter().filter(|t| t.quantizable).count();
        assert!(quantizable_count > 500, "SDXL UNet must expose quantizable linear weights");
        for pinned_key in [
            "conv_in.weight",
            "conv_out.weight",
            "time_embedding.linear_1.weight",
            "time_embedding.linear_2.weight",
            "add_embedding.linear_1.weight",
            "add_embedding.linear_2.weight",
        ] {
            let entry = expected.iter().find(|t| t.key == pinned_key).unwrap();
            assert!(!entry.quantizable, "{pinned_key} must stay non-quantizable");
        }
    }

    #[test]
    fn cpu_e2e_hidiffusion_all_four_raunet_modes_msw_msa_and_determinism() {
        let cfg = mini_sdxl_config();
        let engine = Engine::cpu(SmArch::Sm89);
        let mut unet = SdxlUnet::synthetic(cfg.clone(), engine, 314).unwrap();

        let lat_init = deterministic_f32_vec(100, 2 * 4 * 16 * 16, 0.4);
        let pe = deterministic_f32_vec(101, 2 * 3 * 8, 0.1);
        let add = deterministic_f32_vec(102, 2 * 20, 0.1);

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

        for (label, mode, step_idx) in modes {
            let hd = HiDiffusionStep {
                config: HiDiffusionConfig::default(),
                step_idx,
                total_steps: 30,
                seed: 777,
            };
            let out_a = unet
                .forward_with_conditioning(
                    &lat_init,
                    2,
                    16,
                    16,
                    900.0,
                    &pe,
                    3,
                    &add,
                    None,
                    None,
                    Some(hd),
                    Some(mode),
                )
                .unwrap();
            let out_b = unet
                .forward_with_conditioning(
                    &lat_init,
                    2,
                    16,
                    16,
                    900.0,
                    &pe,
                    3,
                    &add,
                    None,
                    None,
                    Some(hd),
                    Some(mode),
                )
                .unwrap();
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

        // Odd-window spatial size 12x12 (h1=6 -> hp1=3) across Regime A steps!
        let lat_odd = deterministic_f32_vec(200, 4 * 12 * 12, 0.4);
        for step_idx in [0usize, 5, 15] {
            let hd = HiDiffusionStep {
                config: HiDiffusionConfig::default(),
                step_idx,
                total_steps: 30,
                seed: 99,
            };
            let pred = unet
                .predict_cfg_noise_with_hidiffusion(
                    &lat_odd,
                    2,
                    12,
                    12,
                    958.0 - (step_idx as f64) * 33.0,
                    0.0,
                    7.5,
                    &pe,
                    3,
                    &add,
                    None,
                    None,
                    Some(hd),
                )
                .unwrap();
            assert_eq!(pred.len(), 4 * 12 * 12);
            assert!(pred.iter().all(|v| v.is_finite()));
        }
    }
}
