//! Hy-Nomas (`tencent/Hy-Nomas`) architecture configuration, 8-step distilled Euler schedule,
//! multi-turn JSON prompt template, checkpoint inspection, 2,268-tensor manifest verification,
//! and [`DitArchitecture`] implementation.

use serde::{Deserialize, Serialize};
use strassen::internal::graph::BlockGraphSpec;
use strassen::internal::kernels::{BlockKernelOp, QuantLane};
use strassen::internal::models::{
    BlockGroupSpec, DenoiseGeometry, DitArchitecture, ExpectedTensor,
};
use strassen::plan::{DevicePrepPlan, DryRunTape, DynamicBound, OfflineUnknownResolver, TapeOp};
use strassen::tensor::DType;
use strassen::weights::{WeightLoader, WeightManifest};
use strassen::{Error, Result};
use strassen_components::manifest::ComponentInspector;
use tensorfs::format::Component;

use crate::dit::HyNomasDiT;
use crate::kv_cache::KvStorageDtype;

/// Canonical tensor count of `HyNomasTransformer3DModel` / `HY-Nomas-G/2-32324-MMDiT` (8.553B).
///
/// Breakdown:
/// - `54` pinned shared tensors (`img_in`, `time_in`, `txt_in` + 2 refiner blocks,
///   `extrinsics_embedding_camctrl`, `c2ws_hidden_states_layer{1,2}`, `final_layer`)
/// - `54` `MMDoubleStreamBlock`s × `32` tensors = `1,728`
/// - `54` `ActionModule`s × `9` tensors = `486`
/// - Total = `54 + 1,728 + 486 = 2,268`.
pub const HY_NOMAS_EXPECTED_DIT_TENSORS: usize = 2268;

/// Canonical tensor count of the Apache/MIT-clean `DC-AE-V` (`dc-ae-v-1.0-f32t4c32`) encoder.
pub const HY_NOMAS_EXPECTED_DCAE_V_ENCODER_TENSORS: usize = 169;

/// Canonical tensor count of the Apache/MIT-clean `DC-AE-V` (`dc-ae-v-1.0-f32t4c32`) decoder.
pub const HY_NOMAS_EXPECTED_DCAE_V_DECODER_TENSORS: usize = 171;

/// Combined tensor count of `DC-AE-V` (`encoder.*` + `decoder.*`).
pub const HY_NOMAS_EXPECTED_DCAE_V_TENSORS: usize =
    HY_NOMAS_EXPECTED_DCAE_V_ENCODER_TENSORS + HY_NOMAS_EXPECTED_DCAE_V_DECODER_TENSORS;

/// Canonical tensor count of the default `PixelUMMDecoder` (36-layer Qwen3-8B 1-step DMD2
/// decoder; upstream weights carry NVIDIA One-Way Noncommercial terms).
pub const HY_NOMAS_EXPECTED_PIXELUMM_TENSORS: usize = 476;

/// Canonical tensor count of `Qwen2_5_VLTextModel` (28-layer Qwen2.5-VL-7B text tower).
pub const HY_NOMAS_EXPECTED_TEXT_ENCODER_TENSORS: usize = 338;

/// DiT hidden width (`16 * 128 = 2048`).
pub const HY_NOMAS_HIDDEN_SIZE: usize = 2048;
/// DiT multi-head attention head count (`16`).
pub const HY_NOMAS_NUM_HEADS: usize = 16;
/// DiT attention head dimension (`128`).
pub const HY_NOMAS_HEAD_DIM: usize = 128;
/// DiT MLP hidden width (`4.0 * 2048 = 8192`, `gelu_tanh`).
pub const HY_NOMAS_MLP_HIDDEN: usize = 8192;
/// Number of `MMDoubleStreamBlock` + `ActionModule` layers (`54`).
pub const HY_NOMAS_NUM_LAYERS: usize = 54;
/// Number of `IndividualTokenRefinerBlock`s in `txt_in` (`2`).
pub const HY_NOMAS_REFINER_DEPTH: usize = 2;
/// Latent input/output channels (`32`, patch size `[1, 1, 1]`).
pub const HY_NOMAS_IN_CHANNELS: usize = 32;
pub const HY_NOMAS_OUT_CHANNELS: usize = 32;
/// DiT 3D RoPE axis dimensions `[T, H, W]` (sum = `128`).
pub const HY_NOMAS_ROPE_AXES_DIM: [usize; 3] = [16, 56, 56];
/// DiT & ActionModule RoPE base theta (`256.0`).
pub const HY_NOMAS_ROPE_THETA: f64 = 256.0;
/// Qwen2.5-VL-7B text embedding dimension (`3584`).
pub const HY_NOMAS_TEXT_EMBED_DIM: usize = 3584;
/// 0-based `l_out` layer index for `Qwen2.5-VL-7B` `hidden_states[-3]` (`28 - 3 = 25`,
/// `skip_layer = 2`, pre-final-norm).
pub const HY_NOMAS_QWEN25_VL_LAYER_OUT: usize = 25;
/// Exclusive decoder layer count cap for `cozy-llama` early exit (`l_out-25` requires `max_layer = 26`).
pub const HY_NOMAS_QWEN25_VL_MAX_LAYER: usize = HY_NOMAS_QWEN25_VL_LAYER_OUT + 1;
/// Exact Qwen2.5-VL BPE token count of the system prompt prefix
/// (`<|im_start|>system\n{HY_NOMAS_SYSTEM_PROMPT_VIDEO_JSON}<|im_end|>\n<|im_start|>user\n`,
/// ending at `[..., 151645, 198, 151644, 872, 198]`) dropped before DiT conditioning (`drop_idx`).
pub const HY_NOMAS_SYSTEM_PROMPT_DROP_IDX: usize = 108;
/// Maximum user text prompt token length (`1280`, excluding the 108-token system prompt prefix).
pub const HY_NOMAS_MAX_TEXT_TOKENS: usize = 1280;

/// Camera `ActionModule` embedding width (`128`).
pub const HY_NOMAS_CAMERA_EMBED_DIM: usize = 128;
/// Camera `ActionModule` attention projection width (`16 * 64 = 1024`).
pub const HY_NOMAS_CAMERA_ATTN_DIM: usize = 1024;
/// Camera `ActionModule` attention head count (`16`).
pub const HY_NOMAS_CAMERA_NUM_HEADS: usize = 16;
/// Camera `ActionModule` head dimension (`64`).
pub const HY_NOMAS_CAMERA_HEAD_DIM: usize = 64;
/// Camera 1D temporal RoPE axis dimensions `[8, 28, 28]` (sum = `64`; spatial grid `(1, 1)`).
pub const HY_NOMAS_CAMERA_ROPE_AXES_DIM: [usize; 3] = [8, 28, 28];

/// Default distilled Euler step count (`8`, CFG-free `cfg_scale = 1.0`).
pub const HY_NOMAS_DEFAULT_STEPS: usize = 8;
/// Default SD3 flow-matching time shift (`5.0`).
pub const HY_NOMAS_FLOW_SHIFT: f64 = 5.0;
/// Post-segment noised KV cache write sigma (`0.206897`, `t = 206.897`).
pub const HY_NOMAS_CACHE_NOISE_SIGMA: f32 = 0.206_897;
/// Sliding-window `temporal_context` retained latent frame count (`18`).
pub const HY_NOMAS_PAST_FRAMES: usize = 18;
/// Sliding-window `temporal_context` power spacing exponent (`2.0`).
pub const HY_NOMAS_TEMPORAL_CONTEXT_GAMMA: f64 = 2.0;
/// Default SE(3) inference translation scale (`1.0`).
pub const HY_NOMAS_TRANSLATION_SCALE: f64 = 1.0;
/// Default SE(3) inference $SO(3)$ rotation scale (`2.5`).
pub const HY_NOMAS_ROTATION_SCALE: f64 = 2.5;

/// Default frame rate (`24.0` fps).
pub const HY_NOMAS_FPS: f64 = 24.0;
/// Default 720p canvas width (multiple of 32: `1280 = 40 * 32`).
pub const HY_NOMAS_DEFAULT_WIDTH: u32 = 1280;
/// Default 720p canvas height on the shared 32-pixel latent grid (`704 = 22 * 32`).
///
/// Both `PixelUMM` (`TUBELET = (4, 16, 16)`, `2×2` tubelets per latent cell = `32×`) and
/// `DC-AE-V` (`f32t4c32`, `32×`) share `HY_NOMAS_SPATIAL_COMPRESSION = 32`. Upstream
/// `hymm/pipeline/causal_ar.py` computes `latent_h = align_to(720, 16) // 32 = 22`, decoding
/// `22 × 40` latents to exact `704 × 1280` pixels (matching arXiv 2610.36729).
pub const HY_NOMAS_DEFAULT_HEIGHT: u32 = 704;
/// Default 5-second segment pixel frames (`120` frames = `30` latent frames at 24 fps).
pub const HY_NOMAS_DEFAULT_FRAMES: u32 = 120;
/// Maximum pixel frame count per Hy-Nomas turn (`480` frames = `20.0` s at 24 fps,
/// matching `duration_s` max 20 s and `120` latent frames at `t = 4`).
pub const HY_NOMAS_MAX_FRAMES: u32 = 480;
/// Maximum supported pixel width or height (`4096`, matching runtime `SizeRule`).
pub const HY_NOMAS_MAX_SIDE: u32 = 4096;
/// Shared `DC-AE-V` / `PixelUMM` latent spatial compression factor (`32`).
pub const HY_NOMAS_SPATIAL_COMPRESSION: u32 = 32;
/// Shared `DC-AE-V` / `PixelUMM` latent temporal compression factor (`4`).
pub const HY_NOMAS_TEMPORAL_COMPRESSION: u32 = 4;

/// System prompt for Hy-Nomas `PROMPT_TEMPLATE_ENCODE_VIDEO_JSON` (`configs/constants.py`).
pub const HY_NOMAS_SYSTEM_PROMPT_VIDEO_JSON: &str = "You are a helpful assistant. Describe the video by detailing the following aspects:         1. The main content and theme of the video.         2. The color, shape, size, texture, quantity, text, and spatial relationships of the objects.         3. Actions, events, behaviors temporal relationships, physical movement changes of the objects.         4. background environment, light, style and atmosphere.         5. camera angles, movements, and transitions used in the video.";

/// Video decoder backend selection for Hy-Nomas.
///
/// - [`DecoderKind::PixelUmm`] (**Default**, matching upstream `tencent/Hy-Nomas`): Uses the
///   authors' fine-tuned 36-layer Qwen3-8B 1-step DMD2 `PixelUMM` decoder
///   (`tencent/Hy-Nomas-Diffusers/decoder`, derived from `nv-tlabs/PixelUMM`; upstream weights
///   carry NVIDIA One-Way Noncommercial terms).
/// - [`DecoderKind::DcAeV`] (**Optional**): Uses NVIDIA/MIT-Apache-clean `DC-AE-V`
///   (`dc-ae-v-1.0-f32t4c32-bf16.pt`) for video decoding (also used as the I2V reference encoder).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecoderKind {
    /// Authors' default `PixelUMM` 36-layer 1-step DMD2 decoder (NVIDIA One-Way Noncommercial weights).
    #[default]
    PixelUmm,
    /// Optional Apache/MIT-clean `DC-AE-V` (`f32t4c32`) decoder.
    DcAeV,
}

impl DecoderKind {
    pub fn parse_str(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "default" | "pixelumm" | "pixel_umm" | "pixel-umm" => Ok(Self::PixelUmm),
            "dcae_v" | "dcae-v" | "dcaev" | "dc_ae_v" | "dc-ae-v" | "vae" => Ok(Self::DcAeV),
            other => Err(Error::Config(format!(
                "unsupported Hy-Nomas decoder {other:?} (expected `pixelumm` [default] or `dcae_v`)"
            ))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DcAeV => "dcae_v",
            Self::PixelUmm => "pixelumm",
        }
    }

    pub const fn is_commercial_clean(self) -> bool {
        matches!(self, Self::DcAeV)
    }
}

/// Checkpoint variant of Hy-Nomas DiT.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HyNomasVariant {
    /// Distilled 8-step CFG-free AR model (`tencent/Hy-Nomas` / `tencent/Hy-Nomas-Diffusers`).
    Distilled8Step,
    /// Base 50-step CFG=6.0 AR teacher (`DiT/base_ar`).
    BaseAr50Step,
    /// Synthetic / custom geometry (e.g. unit tests).
    Custom,
}

/// Complete configuration for `HyNomasDiT` and interactive segment-autoregressive inference.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HyNomasConfig {
    pub variant: HyNomasVariant,
    pub hidden_size: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub mlp_hidden_size: usize,
    pub num_layers: usize,
    pub refiner_depth: usize,
    pub in_channels: usize,
    pub out_channels: usize,
    pub patch_size: [usize; 3],
    pub text_embed_dim: usize,
    pub time_freq_dim: usize,
    pub rope_axes_dim: [usize; 3],
    pub rope_theta: f64,
    pub camera_embed_dim: usize,
    pub camera_attention_dim: usize,
    pub camera_num_heads: usize,
    pub camera_rope_axes_dim: [usize; 3],
    pub norm_eps: f32,
    pub flow_shift: f64,
    pub default_steps: usize,
    pub cache_noise_sigma: f32,
    pub past_frames: usize,
    pub temporal_context_gamma: f64,
    pub rotation_scale: f64,
    pub translation_scale: f64,
    pub per_chunk_camera_attn: bool,
    pub use_global_camera_rope_offset: bool,
    pub cross_segment_text_head_only: bool,
    pub decoder_kind: DecoderKind,
    /// When `true`, attention projections live directly under `double_blocks.{i}.img_attn_*` and
    /// `txt_in.individual_token_refiner.blocks.{i}.self_attn_*` (real upstream `tencent/Hy-Nomas`
    /// checkpoint layout); when `false`, they live under `.attn.*`.
    #[serde(default)]
    pub flat_attn_keys: bool,
}

impl Default for HyNomasConfig {
    fn default() -> Self {
        Self::canonical()
    }
}

impl HyNomasConfig {
    /// Canonical 8.553B `HY-Nomas-G/2-32324-MMDiT` distilled configuration
    /// (54 `MMDoubleStreamBlock`s + 54 `ActionModule`s, `D=2048`, `16H×128`,
    /// authors' `PixelUMM` decoder default).
    pub fn canonical() -> Self {
        Self {
            variant: HyNomasVariant::Distilled8Step,
            hidden_size: HY_NOMAS_HIDDEN_SIZE,
            num_heads: HY_NOMAS_NUM_HEADS,
            head_dim: HY_NOMAS_HEAD_DIM,
            mlp_hidden_size: HY_NOMAS_MLP_HIDDEN,
            num_layers: HY_NOMAS_NUM_LAYERS,
            refiner_depth: HY_NOMAS_REFINER_DEPTH,
            in_channels: HY_NOMAS_IN_CHANNELS,
            out_channels: HY_NOMAS_OUT_CHANNELS,
            patch_size: [1, 1, 1],
            text_embed_dim: HY_NOMAS_TEXT_EMBED_DIM,
            time_freq_dim: 256,
            rope_axes_dim: HY_NOMAS_ROPE_AXES_DIM,
            rope_theta: HY_NOMAS_ROPE_THETA,
            camera_embed_dim: HY_NOMAS_CAMERA_EMBED_DIM,
            camera_attention_dim: HY_NOMAS_CAMERA_ATTN_DIM,
            camera_num_heads: HY_NOMAS_CAMERA_NUM_HEADS,
            camera_rope_axes_dim: HY_NOMAS_CAMERA_ROPE_AXES_DIM,
            norm_eps: 1e-6,
            flow_shift: HY_NOMAS_FLOW_SHIFT,
            default_steps: HY_NOMAS_DEFAULT_STEPS,
            cache_noise_sigma: HY_NOMAS_CACHE_NOISE_SIGMA,
            past_frames: HY_NOMAS_PAST_FRAMES,
            temporal_context_gamma: HY_NOMAS_TEMPORAL_CONTEXT_GAMMA,
            rotation_scale: HY_NOMAS_ROTATION_SCALE,
            translation_scale: HY_NOMAS_TRANSLATION_SCALE,
            per_chunk_camera_attn: true,
            use_global_camera_rope_offset: false,
            cross_segment_text_head_only: true,
            decoder_kind: DecoderKind::PixelUmm,
            flat_attn_keys: false,
        }
    }

    /// Tiny synthetic configuration for fast deterministic CPU unit & E2E tests.
    pub fn tiny_test() -> Self {
        Self {
            variant: HyNomasVariant::Custom,
            hidden_size: 32,
            num_heads: 2,
            head_dim: 16,
            mlp_hidden_size: 64,
            num_layers: 2,
            refiner_depth: 1,
            in_channels: 4,
            out_channels: 4,
            patch_size: [1, 1, 1],
            text_embed_dim: 24,
            time_freq_dim: 16,
            rope_axes_dim: [4, 6, 6],
            rope_theta: 256.0,
            camera_embed_dim: 16,
            camera_attention_dim: 16,
            camera_num_heads: 2,
            camera_rope_axes_dim: [4, 2, 2],
            norm_eps: 1e-6,
            flow_shift: 5.0,
            default_steps: 2,
            cache_noise_sigma: HY_NOMAS_CACHE_NOISE_SIGMA,
            past_frames: 4,
            temporal_context_gamma: 2.0,
            rotation_scale: 2.5,
            translation_scale: 1.0,
            per_chunk_camera_attn: true,
            use_global_camera_rope_offset: false,
            cross_segment_text_head_only: true,
            decoder_kind: DecoderKind::PixelUmm,
            flat_attn_keys: false,
        }
    }

    #[inline]
    pub fn camera_head_dim(&self) -> usize {
        self.camera_attention_dim / self.camera_num_heads
    }

    pub fn validate(&self) -> Result<()> {
        if self.hidden_size == 0 || self.num_heads == 0 || self.head_dim == 0 {
            return Err(Error::Config(
                "HyNomasConfig hidden_size, num_heads, head_dim must be positive".into(),
            ));
        }
        if self.num_heads * self.head_dim != self.hidden_size {
            return Err(Error::Config(format!(
                "HyNomasConfig num_heads ({}) * head_dim ({}) != hidden_size ({})",
                self.num_heads, self.head_dim, self.hidden_size
            )));
        }
        let rope_sum: usize = self.rope_axes_dim.iter().sum();
        if rope_sum != self.head_dim || self.rope_axes_dim.iter().any(|&d| d == 0 || !d.is_multiple_of(2)) {
            return Err(Error::Config(format!(
                "HyNomasConfig rope_axes_dim {:?} must be positive even integers summing to head_dim ({})",
                self.rope_axes_dim, self.head_dim
            )));
        }
        if self.camera_num_heads == 0
            || !self.camera_attention_dim.is_multiple_of(self.camera_num_heads)
        {
            return Err(Error::Config(format!(
                "HyNomasConfig camera_attention_dim ({}) must be divisible by camera_num_heads ({})",
                self.camera_attention_dim, self.camera_num_heads
            )));
        }
        let cam_head = self.camera_head_dim();
        let cam_rope_sum: usize = self.camera_rope_axes_dim.iter().sum();
        if cam_rope_sum != cam_head || self.camera_rope_axes_dim.iter().any(|&d| d == 0 || !d.is_multiple_of(2)) {
            return Err(Error::Config(format!(
                "HyNomasConfig camera_rope_axes_dim {:?} must be positive even integers summing to camera_head_dim ({cam_head})",
                self.camera_rope_axes_dim
            )));
        }
        if self.num_layers == 0 || self.refiner_depth == 0 {
            return Err(Error::Config(
                "HyNomasConfig num_layers and refiner_depth must be >= 1".into(),
            ));
        }
        if self.patch_size != [1, 1, 1] {
            return Err(Error::Config(format!(
                "HyNomasConfig expects patch_size=[1,1,1], got {:?}",
                self.patch_size
            )));
        }
        if !self.time_freq_dim.is_multiple_of(2) || self.time_freq_dim == 0 {
            return Err(Error::Config(format!(
                "HyNomasConfig time_freq_dim ({}) must be positive and even",
                self.time_freq_dim
            )));
        }
        Ok(())
    }

    /// Infer [`HyNomasConfig`] directly from a `cozytensors/1` `transformer` [`Component`].
    pub fn from_component(comp: &Component) -> Result<Self> {
        let insp = ComponentInspector::new(comp);
        let req_shape = |key: &str| -> Result<&[u64]> {
            insp.tensor_shape(key)
                .ok_or_else(|| Error::Config(format!("HyNomas component missing tensor {key:?}")))
        };
        let img_in = req_shape("img_in.proj.weight")?;
        if img_in.len() != 5 {
            return Err(Error::Config(format!(
                "HyNomas img_in.proj.weight expected rank-5 [D, C, 1, 1, 1], got {img_in:?}"
            )));
        }
        let hidden_size = img_in[0] as usize;
        let in_channels = img_in[1] as usize;

        let final_lin = req_shape("final_layer.linear.weight")?;
        let out_channels = final_lin[0] as usize;

        let flat_attn_keys = insp
            .tensor_shape("double_blocks.0.attn.img_attn_q_norm.weight")
            .is_none()
            && insp
                .tensor_shape("double_blocks.0.img_attn_q_norm.weight")
                .is_some();
        let q_norm_key = if flat_attn_keys {
            "double_blocks.0.img_attn_q_norm.weight"
        } else {
            "double_blocks.0.attn.img_attn_q_norm.weight"
        };
        let q_norm = req_shape(q_norm_key)?;
        let head_dim = q_norm[0] as usize;
        if head_dim == 0 || !hidden_size.is_multiple_of(head_dim) {
            return Err(Error::Config(format!(
                "HyNomas hidden_size ({hidden_size}) not divisible by head_dim ({head_dim})"
            )));
        }
        let num_heads = hidden_size / head_dim;

        let mlp_fc1 = req_shape("double_blocks.0.img_mlp.fc1.weight")?;
        let mlp_hidden_size = mlp_fc1[0] as usize;

        let txt_in = req_shape("txt_in.input_embedder.weight")?;
        let text_embed_dim = txt_in[1] as usize;

        let time_in = req_shape("time_in.mlp.0.weight")?;
        let time_freq_dim = time_in[1] as usize;

        let num_layers = insp.count_indexed_prefix("double_blocks.").unwrap_or(0);
        let num_actions = insp.count_indexed_prefix("action_modules.").unwrap_or(0);
        if num_layers == 0 || num_layers != num_actions {
            return Err(Error::Config(format!(
                "HyNomas double_blocks count ({num_layers}) must match action_modules count ({num_actions})"
            )));
        }
        let refiner_depth = insp
            .count_indexed_prefix("txt_in.individual_token_refiner.blocks.")
            .unwrap_or(0);

        let cam_q = req_shape("action_modules.0.img_attn_q.weight")?;
        let camera_attention_dim = cam_q[0] as usize;
        let cam_q_norm = req_shape("action_modules.0.key_attn_q_norm.weight")?;
        let camera_head_dim = cam_q_norm[0] as usize;
        let camera_num_heads = camera_attention_dim / camera_head_dim.max(1);
        let cam_emb = req_shape("action_modules.0.keyboard_embed.0.weight")?;
        let camera_embed_dim = cam_emb[0] as usize;

        let mut cfg = if hidden_size == HY_NOMAS_HIDDEN_SIZE
            && num_layers == HY_NOMAS_NUM_LAYERS
            && head_dim == HY_NOMAS_HEAD_DIM
            && in_channels == HY_NOMAS_IN_CHANNELS
        {
            Self::canonical()
        } else {
            let mut c = Self::tiny_test();
            c.variant = HyNomasVariant::Custom;
            c.hidden_size = hidden_size;
            c.num_heads = num_heads;
            c.head_dim = head_dim;
            c.mlp_hidden_size = mlp_hidden_size;
            c.num_layers = num_layers;
            c.refiner_depth = refiner_depth.max(1);
            c.in_channels = in_channels;
            c.out_channels = out_channels;
            c.text_embed_dim = text_embed_dim;
            c.time_freq_dim = time_freq_dim;
            c.camera_embed_dim = camera_embed_dim;
            c.camera_attention_dim = camera_attention_dim;
            c.camera_num_heads = camera_num_heads;
            // Scale RoPE axes proportionally when custom head_dim is used.
            if head_dim == HY_NOMAS_HEAD_DIM {
                c.rope_axes_dim = HY_NOMAS_ROPE_AXES_DIM;
            } else {
                let t_d = ((head_dim / 8).max(2) / 2) * 2;
                let rem = head_dim - t_d;
                let h_d = ((rem / 2) / 2) * 2;
                let w_d = rem - h_d;
                c.rope_axes_dim = [t_d, h_d, w_d];
            }
            if camera_head_dim == HY_NOMAS_CAMERA_HEAD_DIM {
                c.camera_rope_axes_dim = HY_NOMAS_CAMERA_ROPE_AXES_DIM;
            } else {
                let t_d = ((camera_head_dim / 8).max(2) / 2) * 2;
                let rem = camera_head_dim - t_d;
                let h_d = ((rem / 2) / 2) * 2;
                let w_d = rem - h_d;
                c.camera_rope_axes_dim = [t_d, h_d, w_d];
            }
            c
        };
        cfg.refiner_depth = refiner_depth.max(1);
        cfg.flat_attn_keys = flat_attn_keys;
        cfg.validate()?;
        Ok(cfg)
    }
}

/// Structural heuristic identifying a `HyNomasTransformer3DModel` / `CPTHYNomasDiffusionTransformer`
/// component inside a `cozytensors/1` checkpoint.
pub fn looks_like_hy_nomas_component(comp: &Component) -> bool {
    let has = |k: &str| strassen::internal::weights::resolve_component_tensor(comp, k).is_some();
    let has_double_attn = has("double_blocks.0.attn.img_attn_q.weight")
        || has("double_blocks.0.img_attn_q.weight");
    let has_refiner_attn = has("txt_in.individual_token_refiner.blocks.0.attn.self_attn_qkv.weight")
        || has("txt_in.individual_token_refiner.blocks.0.self_attn_qkv.weight");
    has("img_in.proj.weight")
        && has("extrinsics_embedding_camctrl.weight")
        && has_double_attn
        && has("action_modules.0.keyboard_attn_kv.weight")
        && has_refiner_attn
}

/// Compute Hy-Nomas SD3-shifted Euler sigma schedule (`length = steps + 1`, ending at `0.0`).
///
/// Exact formula:
/// `t_k = 1.0 - k / steps` for `k = 0..=steps`,
/// `sigma_k = (shift * t_k) / (1.0 + (shift - 1.0) * t_k)`.
///
/// For canonical `steps = 8, shift = 5.0`:
/// `[1.0000, 0.972222, 0.9375, 0.892857, 0.833333, 0.7500, 0.6250, 0.416667, 0.0000]`.
pub fn hy_nomas_distilled_sigmas(steps: usize, shift: f64) -> Vec<f64> {
    strassen::diffusion::FlowMatch {
        grid: strassen::diffusion::FlowMatchGrid::Inclusive,
        shift: strassen::diffusion::FlowMatchShiftKind::Rational(shift),
        terminal: None,
        append_zero: false,
        precision: strassen::diffusion::FlowMatchPrecision::F64,
    }
    .sigmas(steps, 0)
}

/// Action span inside a Hy-Nomas structured JSON segment prompt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HyNomasActionSpan {
    pub start_time: f64,
    pub end_time: f64,
    pub action_description: String,
}

/// Structured multi-turn JSON prompt specification matching Hy-Nomas's
/// `examples/prompts.json` and `PROMPT_TEMPLATE_ENCODE_VIDEO_JSON`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HyNomasPromptSpec {
    /// Visual style description (emitted on turn 0 when `global_only_in_first_segment = true`).
    #[serde(default)]
    pub style: Option<String>,
    /// Camera perspective (e.g. `"first-person"`, `"third-person"`).
    #[serde(default)]
    pub perspective_view: Option<String>,
    /// Scene subject list (turn 0).
    #[serde(default)]
    pub subject_list: Vec<String>,
    /// Primary visual description (`visual_description_long` on turn 0, `description_change` on turns >= 1).
    pub description: String,
    /// Optional timestamped action spans within the segment.
    #[serde(default)]
    pub contained_actions: Vec<HyNomasActionSpan>,
}

impl HyNomasPromptSpec {
    pub fn simple(description: impl Into<String>) -> Self {
        Self {
            style: None,
            perspective_view: None,
            subject_list: Vec::new(),
            description: description.into(),
            contained_actions: Vec::new(),
        }
    }
}

/// Render a [`HyNomasPromptSpec`] into the structured JSON payload expected by Hy-Nomas
/// (`visual_description_long` on `turn_index == 0`, `description_change` on `turn_index >= 1`,
/// omitting global keys on subsequent turns when `global_only_in_first_segment == true`).
pub fn hy_nomas_format_json_prompt(
    spec: &HyNomasPromptSpec,
    turn_index: usize,
    global_only_in_first_segment: bool,
) -> String {
    let mut map = serde_json::Map::new();
    let include_global = turn_index == 0 || !global_only_in_first_segment;
    if include_global {
        if let Some(style) = &spec.style
            && !style.trim().is_empty()
        {
            map.insert("Style".into(), serde_json::Value::String(style.clone()));
        }
        if let Some(pv) = &spec.perspective_view
            && !pv.trim().is_empty()
        {
            map.insert(
                "perspective_view".into(),
                serde_json::Value::String(pv.clone()),
            );
        }
        if !spec.subject_list.is_empty() {
            map.insert(
                "subject_list".into(),
                serde_json::Value::Array(
                    spec.subject_list
                        .iter()
                        .cloned()
                        .map(serde_json::Value::String)
                        .collect(),
                ),
            );
        }
    }
    let desc_key = if turn_index == 0 {
        "visual_description_long"
    } else {
        "description_change"
    };
    map.insert(
        desc_key.into(),
        serde_json::Value::String(spec.description.clone()),
    );
    if !spec.contained_actions.is_empty() {
        let actions = spec
            .contained_actions
            .iter()
            .map(|a| {
                serde_json::json!({
                    "start_time": a.start_time,
                    "end_time": a.end_time,
                    "action_description": a.action_description,
                })
            })
            .collect();
        map.insert("contained_actions".into(), serde_json::Value::Array(actions));
    }
    serde_json::Value::Object(map).to_string()
}

/// Wrap a user prompt (raw text or pre-formatted JSON) in Qwen2.5-VL's exact chat template
/// matching `PROMPT_TEMPLATE_ENCODE_VIDEO_JSON` (`configs/constants.py`).
pub fn hy_nomas_format_qwen_prompt(
    prompt: &str,
    turn_index: usize,
    global_only_in_first_segment: bool,
) -> String {
    let trimmed = prompt.trim();
    let user_body = if trimmed.starts_with('{') && serde_json::from_str::<serde_json::Value>(trimmed).is_ok() {
        trimmed.to_owned()
    } else {
        hy_nomas_format_json_prompt(
            &HyNomasPromptSpec::simple(trimmed),
            turn_index,
            global_only_in_first_segment,
        )
    };
    format!(
        "<|im_start|>system\n{HY_NOMAS_SYSTEM_PROMPT_VIDEO_JSON}<|im_end|>\n<|im_start|>user\n{user_body}<|im_end|>\n"
    )
}

/// Resolve the quantization lane for a Hy-Nomas tensor key.
///
/// Mirrors `tencent/Hy-Nomas/DiT/distilled_int8`: `action_modules.*`, `img_in.*`,
/// `extrinsics_embedding_camctrl.*`, `c2ws_hidden_states_layer*`, and norms remain unquantized
/// BF16 while large `double_blocks.*` / `txt_in.*` / `final_layer.*` GEMMs accept quantized lanes.
pub fn hy_nomas_tensor_lane(requested: QuantLane, key: &str) -> QuantLane {
    if key.starts_with("action_modules.")
        || key.starts_with("img_in.")
        || key.starts_with("extrinsics_embedding_camctrl")
        || key.starts_with("c2ws_hidden_states_layer")
        || key.ends_with(".bias")
        || key.contains("_norm.")
        || key.contains(".norm")
    {
        return QuantLane::Bf16;
    }
    requested
}

/// Resolve Hy-Nomas canvas dimensions from an optional `aspect_ratio` or `first_frame` via
/// [`strassen_media::fit::video_canvas`] (`cr-357`).
pub fn resolve_hy_nomas_canvas(
    aspect: Option<(f64, f64)>,
    first_frame: Option<(u32, u32)>,
) -> (u32, u32) {
    let rule = strassen_media::fit::VideoCanvasRule::new(
        strassen_media::fit::SizeRule::new(HY_NOMAS_SPATIAL_COMPRESSION, 64, HY_NOMAS_MAX_SIDE),
        HY_NOMAS_DEFAULT_WIDTH,
        HY_NOMAS_DEFAULT_HEIGHT,
    );
    strassen_media::fit::video_canvas(rule, aspect, first_frame)
}

/// Parameters for phase-by-phase Hy-Nomas VRAM & host-RAM accounting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HyNomasTurnMemoryRequest {
    pub batch: u32,
    pub frames: u32,
    pub height: u32,
    pub width: u32,
    pub text_tokens: u32,
    pub committed_history_frames: usize,
    pub retained_text_tokens: usize,
    pub commit_text_head_tokens: usize,
    pub kv_storage: KvStorageDtype,
    pub decoder: DecoderKind,
    pub active_dtype: DType,
    pub update_kv_cache: bool,
}

/// Phase-by-phase VRAM & host-RAM breakdown separating 1-layer scratch from persistent N-layer
/// KV cache residency and post-denoise decoder overlap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HyNomasMemoryBreakdown {
    pub single_layer_scratch_bytes: u64,
    pub single_layer_kv_staging_bytes: u64,
    pub persistent_kv_gpu_bytes: u64,
    pub post_commit_persistent_kv_gpu_bytes: u64,
    pub persistent_kv_host_bytes: u64,
    pub post_commit_persistent_kv_host_bytes: u64,
    pub decoder_working_bytes: u64,
    pub denoise_peak_gpu_bytes: u64,
    pub decode_overlap_peak_gpu_bytes: u64,
    pub decode_offloaded_peak_gpu_bytes: u64,
}

/// Result of VRAM admission planning for a Hy-Nomas turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HyNomasKvAdmission {
    pub effective_storage: KvStorageDtype,
    pub downgraded_to_int8: bool,
    pub release_gpu_kv_before_decode: bool,
    pub breakdown: HyNomasMemoryBreakdown,
}

#[inline]
fn dtype_elem_bytes(dtype: DType) -> u64 {
    match dtype { DType::F32 | DType::I32 => 4, DType::Bf16 | DType::Fp16 => 2, _ => 1 }
}

#[inline]
fn hy_nomas_hist_tokens(retained_frames: usize, height: u32, width: u32, retained_text_tokens: usize) -> u64 {
    let lat_h = ((height / HY_NOMAS_SPATIAL_COMPRESSION).max(1)) as u64;
    let lat_w = ((width / HY_NOMAS_SPATIAL_COMPRESSION).max(1)) as u64;
    (retained_frames as u64).saturating_mul(lat_h).saturating_mul(lat_w).saturating_add(retained_text_tokens as u64)
}

#[inline]
fn hy_nomas_non_kv_persistent_bytes(cfg: &HyNomasConfig, req: &HyNomasTurnMemoryRequest) -> u64 {
    let b = req.batch.max(1) as u64;
    let lat_h = ((req.height / HY_NOMAS_SPATIAL_COMPRESSION).max(1)) as u64;
    let lat_w = ((req.width / HY_NOMAS_SPATIAL_COMPRESSION).max(1)) as u64;
    let lat_t = ((req.frames / HY_NOMAS_TEMPORAL_COMPRESSION).max(1)) as u64;
    let img = lat_t * lat_h * lat_w;
    let txt = (req.text_tokens as u64).clamp(1, HY_NOMAS_MAX_TEXT_TOKENS as u64);
    let elem = dtype_elem_bytes(req.active_dtype);
    b * (cfg.in_channels as u64) * img * (4 + elem)
        + b * txt * (cfg.text_embed_dim as u64) * elem
        + b * (img + txt) * (cfg.hidden_size as u64) * elem
}

/// Persistent GPU VRAM bytes across ALL `cfg.num_layers` (`Float` -> GPU tensors; `Int8` -> `0`).
#[allow(clippy::too_many_arguments)]
pub fn hy_nomas_persistent_kv_gpu_bytes(
    cfg: &HyNomasConfig, batch: u32, retained_frames: usize, height: u32, width: u32,
    retained_text_tokens: usize, storage: KvStorageDtype, active_dtype: DType,
) -> u64 {
    if !matches!(storage, KvStorageDtype::Float) { return 0; }
    let hist = hy_nomas_hist_tokens(retained_frames, height, width, retained_text_tokens);
    hist.saturating_mul((batch.max(1) as u64) * (cfg.num_heads as u64) * (cfg.head_dim as u64) * 2 * dtype_elem_bytes(active_dtype))
        .saturating_mul(cfg.num_layers as u64)
}

/// Active host-RAM bytes across ALL `cfg.num_layers` under `KvStorageDtype::Int8`.
pub fn hy_nomas_persistent_kv_host_bytes(
    cfg: &HyNomasConfig, batch: u32, retained_frames: usize, height: u32, width: u32,
    retained_text_tokens: usize, storage: KvStorageDtype,
) -> u64 {
    if !matches!(storage, KvStorageDtype::Int8) { return 0; }
    let hist = hy_nomas_hist_tokens(retained_frames, height, width, retained_text_tokens);
    hist.saturating_mul((batch.max(1) as u64) * (cfg.num_heads as u64) * ((cfg.head_dim as u64) + 4) * 2)
        .saturating_mul(cfg.num_layers as u64)
}

/// Working GPU output + window-activation bytes required by `decoder` during post-denoise decode.
pub fn hy_nomas_decoder_working_bytes(
    decoder: DecoderKind, batch: u32, frames: u32, height: u32, width: u32, active_dtype: DType,
) -> u64 {
    let frame_b = (batch.max(1) as u64) * 3 * (height as u64) * (width as u64) * dtype_elem_bytes(active_dtype);
    let scratch_frames: u64 = match decoder { DecoderKind::PixelUmm => 200, DecoderKind::DcAeV => 96 };
    frame_b.saturating_mul((frames.max(1) as u64).saturating_add(scratch_frames))
}

/// Resident DiT and decoder weight/baseline VRAM floors `(denoise_floor, decode_floor)`.
pub fn estimate_hy_nomas_resident_weight_floor_bytes(
    cfg: &HyNomasConfig, decoder: DecoderKind, dit_lane: QuantLane, include_cuda_baseline: bool,
) -> (u64, u64) {
    let (d, ff, cam_d) = (cfg.hidden_size as u64, cfg.mlp_hidden_size as u64, cfg.camera_attention_dim as u64);
    let bpe: u64 = match dit_lane { QuantLane::Int8ConvRot | QuantLane::Fp8Rowwise | QuantLane::Fp8Tensorwise | QuantLane::Nvfp4 => 1, _ => 2 };
    let dit_pinned = (2 * (4 * d * d + 2 * d * ff) + (cfg.text_embed_dim as u64) * d) * 2;
    let one_block = (20 * d * d + 4 * d * ff) * bpe + (2 * d * cam_d + 2 * cam_d * (cfg.camera_embed_dim as u64)) * 2;
    let cuda_base = if include_cuda_baseline { 512 * 1024 * 1024_u64 } else { 0 };
    let dec_weights = if cfg.hidden_size >= 1024 {
        match decoder { DecoderKind::PixelUmm => 1536 * 1024 * 1024_u64, DecoderKind::DcAeV => 512 * 1024 * 1024_u64 }
    } else { 0 };
    (dit_pinned.saturating_add(one_block * 2).saturating_add(cuda_base), dec_weights.saturating_add(cuda_base))
}

/// Stage-1 [`DryRunTape`] for one Hy-Nomas step with explicit KV storage: keeps
/// [`DynamicBound::KvGrowthBound`] strictly 1-layer while charging persistent N-layer GPU KV
/// separately in `persistent_bytes`.
pub fn build_hy_nomas_step_tape_for_kv(cfg: &HyNomasConfig, req: &HyNomasTurnMemoryRequest) -> DryRunTape {
    let b = req.batch.max(1) as usize;
    let lat_h = ((req.height / HY_NOMAS_SPATIAL_COMPRESSION).max(1)) as usize;
    let lat_w = ((req.width / HY_NOMAS_SPATIAL_COMPRESSION).max(1)) as usize;
    let lat_t = ((req.frames / HY_NOMAS_TEMPORAL_COMPRESSION).max(1)) as usize;
    let img_tokens = lat_t * lat_h * lat_w;
    let txt_tokens = (req.text_tokens as usize).clamp(1, HY_NOMAS_MAX_TEXT_TOKENS);
    let total = img_tokens + txt_tokens;
    let (b_img, b_txt, b_total) = (b * img_tokens, b * txt_tokens, b * total);
    let (d, ff, heads, hd, cam_d) = (cfg.hidden_size, cfg.mlp_hidden_size, cfg.num_heads, cfg.head_dim, cfg.camera_attention_dim);

    let retained_frames = req.committed_history_frames.min(cfg.past_frames);
    let hist_tokens = hy_nomas_hist_tokens(retained_frames, req.height, req.width, req.retained_text_tokens) as usize;
    let bytes_per_kv_token = (b as u64) * (heads as u64) * (hd as u64) * 2 * dtype_elem_bytes(req.active_dtype);

    let mut tape = DryRunTape::new("hy_nomas_double_stream_action_step");
    tape.record_op(TapeOp::new("img_txt_adaln_qkv", vec![vec![b_img, d], vec![b_txt, d]], vec![vec![b_total, d], vec![b_total, d], vec![b_total, d]], req.active_dtype).with_release_after(2));
    tape.record_op(
        TapeOp::new("joint_kv_sdpa", vec![vec![b, total, heads, hd]], vec![vec![b_total, d]], req.active_dtype)
            .with_dynamic_bound(DynamicBound::KvGrowthBound { initial_tokens: total, max_tokens: hist_tokens + total, bytes_per_token: bytes_per_kv_token })
            .with_release_after(3),
    );
    tape.record_op(TapeOp::new("img_txt_mlp", vec![vec![b_total, d]], vec![vec![b_total, ff], vec![b_total, d]], req.active_dtype).with_release_after(4));
    tape.record_op(TapeOp::new("se3_action_module", vec![vec![b_img, d]], vec![vec![b_img, cam_d], vec![b_img, d]], req.active_dtype).with_release_after(4));

    let staging = if matches!(req.kv_storage, KvStorageDtype::Int8) { (hist_tokens as u64).saturating_mul(bytes_per_kv_token) } else { 0 };
    let persistent_kv = hy_nomas_persistent_kv_gpu_bytes(
        cfg, req.batch, retained_frames, req.height, req.width, req.retained_text_tokens, req.kv_storage, req.active_dtype,
    );
    tape.set_persistent_bytes(hy_nomas_non_kv_persistent_bytes(cfg, req).saturating_add(staging).saturating_add(persistent_kv));
    tape
}

/// Stage-1 [`DryRunTape`] for a canonical subsequent-turn Hy-Nomas step under default BF16 Float KV.
pub fn build_hy_nomas_step_tape(cfg: &HyNomasConfig, batch: u32, frames: u32, height: u32, width: u32, text_tokens: u32) -> DryRunTape {
    build_hy_nomas_step_tape_for_kv(cfg, &HyNomasTurnMemoryRequest {
        batch, frames, height, width, text_tokens, committed_history_frames: cfg.past_frames,
        retained_text_tokens: 0, commit_text_head_tokens: 0, kv_storage: KvStorageDtype::Float,
        decoder: cfg.decoder_kind, active_dtype: DType::Bf16, update_kv_cache: true,
    })
}

/// Phase-by-phase [`HyNomasMemoryBreakdown`] separating 1-layer scratch, persistent N-layer KV, and decoder overlap.
pub fn estimate_hy_nomas_memory_breakdown(cfg: &HyNomasConfig, req: &HyNomasTurnMemoryRequest) -> HyNomasMemoryBreakdown {
    let lat_t = ((req.frames / HY_NOMAS_TEMPORAL_COMPRESSION).max(1)) as usize;
    let pre_f = req.committed_history_frames.min(cfg.past_frames);
    let post_f = if req.update_kv_cache { req.committed_history_frames.saturating_add(lat_t).min(cfg.past_frames) } else { pre_f };
    let post_t = if req.update_kv_cache { req.retained_text_tokens.saturating_add(req.commit_text_head_tokens) } else { req.retained_text_tokens };

    let persistent_kv_gpu_bytes = hy_nomas_persistent_kv_gpu_bytes(cfg, req.batch, pre_f, req.height, req.width, req.retained_text_tokens, req.kv_storage, req.active_dtype);
    let post_commit_persistent_kv_gpu_bytes = hy_nomas_persistent_kv_gpu_bytes(cfg, req.batch, post_f, req.height, req.width, post_t, req.kv_storage, req.active_dtype);
    let persistent_kv_host_bytes = hy_nomas_persistent_kv_host_bytes(cfg, req.batch, pre_f, req.height, req.width, req.retained_text_tokens, req.kv_storage);
    let post_commit_persistent_kv_host_bytes = hy_nomas_persistent_kv_host_bytes(cfg, req.batch, post_f, req.height, req.width, post_t, req.kv_storage);

    let pre_hist = hy_nomas_hist_tokens(pre_f, req.height, req.width, req.retained_text_tokens);
    let single_layer_kv_staging_bytes = if matches!(req.kv_storage, KvStorageDtype::Int8) {
        pre_hist.saturating_mul((req.batch.max(1) as u64) * (cfg.num_heads as u64) * (cfg.head_dim as u64) * 2 * dtype_elem_bytes(req.active_dtype))
    } else { 0 };

    let plan = DevicePrepPlan::prepare(&build_hy_nomas_step_tape_for_kv(cfg, req), &OfflineUnknownResolver, 1);
    let single_layer_scratch_bytes = plan.activation_peak_bytes.saturating_add(plan.dynamic_bound_peak_bytes).saturating_add(hy_nomas_non_kv_persistent_bytes(cfg, req));
    let denoise_peak_gpu_bytes = single_layer_scratch_bytes.saturating_add(single_layer_kv_staging_bytes).saturating_add(persistent_kv_gpu_bytes);
    let decoder_working_bytes = hy_nomas_decoder_working_bytes(req.decoder, req.batch, req.frames, req.height, req.width, req.active_dtype);
    HyNomasMemoryBreakdown {
        single_layer_scratch_bytes,
        single_layer_kv_staging_bytes,
        persistent_kv_gpu_bytes,
        post_commit_persistent_kv_gpu_bytes,
        persistent_kv_host_bytes,
        post_commit_persistent_kv_host_bytes,
        decoder_working_bytes,
        denoise_peak_gpu_bytes,
        decode_overlap_peak_gpu_bytes: post_commit_persistent_kv_gpu_bytes.saturating_add(decoder_working_bytes),
        decode_offloaded_peak_gpu_bytes: decoder_working_bytes,
    }
}

/// Admit a Hy-Nomas turn against `vram_budget_bytes`: automatically falls back to `Int8` KV or
/// releases GPU Float KV to the lossless CPU archive before decode when needed, else `OutOfMemory`.
pub fn plan_hy_nomas_kv_admission(
    cfg: &HyNomasConfig, req: &HyNomasTurnMemoryRequest, vram_budget_bytes: u64,
    denoise_weight_floor_bytes: u64, decode_weight_floor_bytes: u64,
) -> Result<HyNomasKvAdmission> {
    let avail_denoise = vram_budget_bytes.saturating_sub(denoise_weight_floor_bytes);
    let avail_decode = vram_budget_bytes.saturating_sub(decode_weight_floor_bytes);
    let bd_req = estimate_hy_nomas_memory_breakdown(cfg, req);
    if bd_req.denoise_peak_gpu_bytes.max(bd_req.post_commit_persistent_kv_gpu_bytes) <= avail_denoise
        && bd_req.decode_offloaded_peak_gpu_bytes <= avail_decode
    {
        let release_gpu_kv_before_decode = matches!(req.kv_storage, KvStorageDtype::Float)
            && bd_req.post_commit_persistent_kv_gpu_bytes > 0
            && bd_req.decode_overlap_peak_gpu_bytes > avail_decode;
        return Ok(HyNomasKvAdmission { effective_storage: req.kv_storage, downgraded_to_int8: false, release_gpu_kv_before_decode, breakdown: bd_req });
    }
    if matches!(req.kv_storage, KvStorageDtype::Float) {
        let mut int8_req = *req;
        int8_req.kv_storage = KvStorageDtype::Int8;
        let bd_int8 = estimate_hy_nomas_memory_breakdown(cfg, &int8_req);
        if bd_int8.denoise_peak_gpu_bytes <= avail_denoise && bd_int8.decode_offloaded_peak_gpu_bytes <= avail_decode {
            return Ok(HyNomasKvAdmission { effective_storage: KvStorageDtype::Int8, downgraded_to_int8: true, release_gpu_kv_before_decode: false, breakdown: bd_int8 });
        }
    }
    Err(Error::OutOfMemory(format!(
        "Hy-Nomas ({}x{}x{}, {} layers, {:?}) exceeds VRAM budget {} B: denoise={} B (floor={} B), decode={} B (floor={} B)",
        req.width, req.height, req.frames, cfg.num_layers, req.kv_storage, vram_budget_bytes,
        bd_req.denoise_peak_gpu_bytes, denoise_weight_floor_bytes, bd_req.decoder_working_bytes, decode_weight_floor_bytes,
    )))
}

/// [`DitArchitecture`] implementation for `HyNomasTransformer3DModel` (`ModelFamily::HyNomas`).
#[derive(Debug, Clone)]
pub struct HyNomasModel {
    pub config: HyNomasConfig,
    component: &'static str,
}

impl HyNomasModel {
    pub fn new(config: HyNomasConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            component: "transformer",
        })
    }

    pub fn canonical() -> Self {
        Self {
            config: HyNomasConfig::canonical(),
            component: "transformer",
        }
    }

    pub fn from_component(comp: &Component) -> Result<Self> {
        let mut model = Self::new(HyNomasConfig::from_component(comp)?)?;
        if comp.name == "model" {
            model.component = "model";
        }
        Ok(model)
    }

    /// Generate the exact tensor manifest and block-group partition via `WeightLoader::manifest`.
    pub fn weight_manifest(&self) -> WeightManifest {
        let loader = WeightLoader::manifest();
        let _ = HyNomasDiT::load(&self.config, &loader)
            .expect("HyNomasConfig validated prior to manifest generation");
        loader.finish_manifest()
    }
}

impl DitArchitecture for HyNomasModel {
    fn family(&self) -> &'static str {
        "hy-nomas"
    }

    fn variant_name(&self) -> String {
        match self.config.variant {
            HyNomasVariant::Distilled8Step => "hy-nomas-8.5b-distilled".to_owned(),
            HyNomasVariant::BaseAr50Step => "hy-nomas-8.5b-base-ar".to_owned(),
            HyNomasVariant::Custom => format!(
                "hy-nomas-custom-{}d-{}l",
                self.config.hidden_size, self.config.num_layers
            ),
        }
    }

    fn component_name(&self) -> &'static str {
        self.component
    }

    fn class_names(&self) -> &'static [&'static str] {
        &[
            "HyNomasTransformer3DModel",
            "CPTHYNomasDiffusionTransformer",
            "HyNomasPipeline",
        ]
    }

    fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        self.weight_manifest().to_expected_tensors()
    }

    fn block_groups(&self) -> Vec<BlockGroupSpec> {
        self.weight_manifest().to_block_group_specs()
    }

    fn estimate_activation_bytes(&self, geom: &DenoiseGeometry) -> u64 {
        let tape = build_hy_nomas_step_tape(
            &self.config,
            geom.batch.max(1),
            geom.frames.max(HY_NOMAS_TEMPORAL_COMPRESSION),
            geom.height,
            geom.width,
            geom.text_tokens,
        );
        let plan = DevicePrepPlan::prepare(&tape, &OfflineUnknownResolver, 1);
        plan.activation_peak_bytes
            .saturating_add(plan.dynamic_bound_peak_bytes)
            .saturating_add(plan.persistent_state_bytes)
    }

    fn block_graph_spec(
        &self,
        block_index: usize,
        geom: &DenoiseGeometry,
        lane: QuantLane,
    ) -> BlockGraphSpec {
        let lat_h = (geom.height / HY_NOMAS_SPATIAL_COMPRESSION).max(1) as usize;
        let lat_w = (geom.width / HY_NOMAS_SPATIAL_COMPRESSION).max(1) as usize;
        let lat_t = (geom.frames / HY_NOMAS_TEMPORAL_COMPRESSION).max(1) as usize;
        let seq_len = lat_t * lat_h * lat_w + (geom.text_tokens as usize);
        let d = self.config.hidden_size;
        let ff = self.config.mlp_hidden_size;
        let heads = self.config.num_heads;
        let head_dim = self.config.head_dim;
        let cam_d = self.config.camera_attention_dim;
        let block_name = format!("double_blocks.{block_index}");
        let action_name = format!("action_modules.{block_index}");
        let blk_lane = hy_nomas_tensor_lane(lane, &format!("{block_name}.img_mlp.fc1.weight"));
        let fused_norm = !matches!(blk_lane, QuantLane::Bf16 | QuantLane::Fp16);

        let lin = |label: &str, key: String, inf: usize, outf: usize, l: QuantLane| {
            BlockKernelOp::Linear {
                label: label.into(),
                weight_key: key,
                in_features: inf,
                out_features: outf,
                lane: l,
            }
        };

        let attn_prefix = if self.config.flat_attn_keys {
            block_name.clone()
        } else {
            format!("{block_name}.attn")
        };

        let ops = vec![
            BlockKernelOp::ModulatedNorm {
                label: "img_norm1_adaln".into(),
                hidden_dim: d,
                fused_with_quant: fused_norm,
            },
            lin("img_attn_q", format!("{attn_prefix}.img_attn_q.weight"), d, d, blk_lane),
            lin("img_attn_k", format!("{attn_prefix}.img_attn_k.weight"), d, d, blk_lane),
            lin("img_attn_v", format!("{attn_prefix}.img_attn_v.weight"), d, d, blk_lane),
            lin("txt_attn_q", format!("{attn_prefix}.txt_attn_q.weight"), d, d, blk_lane),
            lin("txt_attn_k", format!("{attn_prefix}.txt_attn_k.weight"), d, d, blk_lane),
            lin("txt_attn_v", format!("{attn_prefix}.txt_attn_v.weight"), d, d, blk_lane),
            BlockKernelOp::QkRmsNormRope {
                label: "img_qk_rms_rope3d".into(),
                heads,
                head_dim,
                interleaved: true,
            },
            BlockKernelOp::Attention {
                label: "joint_kv_sdpa".into(),
                heads,
                head_dim,
                seq_len,
            },
            lin("img_attn_proj", format!("{attn_prefix}.img_attn_proj.weight"), d, d, blk_lane),
            lin("txt_attn_proj", format!("{attn_prefix}.txt_attn_proj.weight"), d, d, blk_lane),
            lin("img_mlp_fc1", format!("{block_name}.img_mlp.fc1.weight"), d, ff, blk_lane),
            lin("img_mlp_fc2", format!("{block_name}.img_mlp.fc2.weight"), ff, d, blk_lane),
            lin("txt_mlp_fc1", format!("{block_name}.txt_mlp.fc1.weight"), d, ff, blk_lane),
            lin("txt_mlp_fc2", format!("{block_name}.txt_mlp.fc2.weight"), ff, d, blk_lane),
            lin("action_img_q", format!("{action_name}.img_attn_q.weight"), d, cam_d, QuantLane::Bf16),
            lin("action_proj_kb", format!("{action_name}.proj_keyboard.weight"), cam_d, d, QuantLane::Bf16),
        ];

        let double_elems = (8 * d * d + 4 * d * ff + 12 * d * d) as u64;
        let bpe = match blk_lane {
            QuantLane::Int8ConvRot | QuantLane::Fp8Rowwise | QuantLane::Nvfp4 => 1,
            _ => 2,
        };
        let action_bytes = (2 * d * cam_d + 2 * cam_d * self.config.camera_embed_dim) as u64 * 2;
        let region_bytes = double_elems * bpe + action_bytes;

        BlockGraphSpec {
            block_index,
            name: block_name,
            region_bytes,
            estimated_ms: 4.5,
            ops,
        }
    }
}
