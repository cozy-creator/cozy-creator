//! Typed MAGI-2 model configurations, canonical `cozytensors/2` MIME-style architecture tags,
//! upstream JSON / `cozytensors/2` parsers, and exact parameter accounting.
//!
//! Every architecture constant, layer index, and tensor shape is verified verbatim against:
//! - `SandAI-org/MAGI-2` (`configs/magi2.json`, `inference/common/magi2_config.py`, `inference/model/magi2.py`)
//! - `SandAI-org/MAGI-2-preview` (`configs/magi2_preview.json`, `configs/magi2_refiner.json`,
//!   `inference/model/magi2_preview.py`, `inference/model/magi2_refiner.py`)
//! - `mesmerlord/ComfyUI-MAGI2Wrapper` (`backend/magi2_config.py`, `backend/magi2.py`)

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use serde_json::Value as Json;
use tensorfs::format::Component;

/// Canonical `cozytensors/2` MIME-style architecture tag for MAGI-2 Flagship 482B DiT.
///
/// **License notice:** Upstream `sand-ai/MAGI-2` weights are governed by the
/// `MAGI Model Community License v1.0` (non-commercial BYO weights only without written
/// authorization from Sand AI).
pub const COZY_ARCH_MAGI2_DIT: &str = "cozy.magi2.dit/1";

/// Canonical `cozytensors/2` MIME-style architecture tag for MAGI-2 Preview 114B Base DiT
/// (Apache 2.0).
pub const COZY_ARCH_MAGI2_PREVIEW: &str = "cozy.magi2.preview/1";

/// Canonical `cozytensors/2` MIME-style architecture tag for MAGI-2 Preview 1080p Refiner 7B
/// (Apache 2.0).
pub const COZY_ARCH_MAGI2_REFINER: &str = "cozy.magi2.refiner/1";

/// Canonical `cozytensors/2` MIME-style architecture tag for MAGI-2-TurboVAED 3D video decoder
/// (Apache 2.0).
pub const COZY_ARCH_MAGI2_TURBO_VAED: &str = "cozy.magi2.turbo_vaed/1";

/// Canonical `cozytensors/2` MIME-style architecture tag for EAR_VAE 44.1 kHz stereo audio VAE
/// (Apache 2.0, Flagship 482B).
pub const COZY_ARCH_EAR_VAE_AUDIO: &str = "cozy.ear_vae.audio/1";

/// Canonical `cozytensors/2` MIME-style architecture tag for Stable Audio Open 1.0 Oobleck
/// 44.1 kHz stereo audio VAE (Apache 2.0, Preview 114B).
pub const COZY_ARCH_STABLE_AUDIO_OPEN: &str = "cozy.stable_audio_open.vae/1";

/// Number of modalities in MAGI-2 (`VIDEO = 0`, `AUDIO = 1`, `TEXT = 2`).
pub const NUM_MODALITY: usize = 3;

/// Typed error surface for `magi-2`.
#[derive(Debug, thiserror::Error)]
pub enum Magi2Error {
    #[error("invalid MAGI-2 configuration: {0}")]
    Config(String),
    #[error("MAGI-2 license gate refused: {0}")]
    LicenseGate(String),
    #[error("invalid MAGI-2 tensor shape: {0}")]
    Shape(String),
    #[error("MAGI-2 prompt conditioning error: {0}")]
    Prompt(String),
    #[error("MAGI-2 sampler error: {0}")]
    Sampler(String),
    #[error("MAGI-2 I/O error: {0}")]
    Io(String),
    #[error("MAGI-2 conversion error: {0}")]
    Convert(String),
    #[error("MAGI-2 media error: {0}")]
    Media(#[from] strassen_media::MediaError),
    #[error("MAGI-2 runtime error: {0}")]
    Runtime(String),
    #[error("MAGI-2 strassen error: {0}")]
    Strassen(#[from] strassen::AuthorError),
    #[error("MAGI-2 model error: {0}")]
    Model(#[from] strassen_model::ModelError),
}

impl From<std::io::Error> for Magi2Error {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err.to_string())
    }
}

/// Crate-wide result alias for `magi-2`.
pub type Result<T> = std::result::Result<T, Magi2Error>;

/// Supported MAGI-2 model family variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Magi2Variant {
    /// 482.259B flagship model (`sand-ai/MAGI-2`, MAGI Community License v1.0 — BYO non-commercial).
    Flagship482B,
    /// ~113.9B Apache-2.0 preview base model (`sand-ai/MAGI-2-preview/preview`).
    Preview114B,
    /// ~6.72B Apache-2.0 1080p dense refiner (`sand-ai/MAGI-2-preview/refiner`).
    Refiner7B,
}

impl Magi2Variant {
    /// Canonical `cozytensors/2` MIME-style `arch` tag for this variant.
    #[inline]
    pub const fn arch(self) -> &'static str {
        match self {
            Self::Flagship482B => COZY_ARCH_MAGI2_DIT,
            Self::Preview114B => COZY_ARCH_MAGI2_PREVIEW,
            Self::Refiner7B => COZY_ARCH_MAGI2_REFINER,
        }
    }

    /// Resolve a variant from its canonical `cozytensors/2` `arch` tag.
    pub fn from_arch(arch: &str) -> Option<Self> {
        match arch {
            COZY_ARCH_MAGI2_DIT => Some(Self::Flagship482B),
            COZY_ARCH_MAGI2_PREVIEW => Some(Self::Preview114B),
            COZY_ARCH_MAGI2_REFINER => Some(Self::Refiner7B),
            _ => None,
        }
    }

    /// Returns `true` when this variant requires an explicit non-commercial BYO-weight attestation
    /// (`Flagship482B` under MAGI Model Community License v1.0). `Preview114B` and `Refiner7B`
    /// are Apache 2.0 and return `false`.
    #[inline]
    pub const fn requires_non_commercial_attestation(self) -> bool {
        matches!(self, Self::Flagship482B)
    }

    /// Upstream license identifier for audit/telemetry surfaces.
    #[inline]
    pub const fn license_id(self) -> &'static str {
        match self {
            Self::Flagship482B => "MAGI-Model-Community-License-1.0",
            Self::Preview114B | Self::Refiner7B => "Apache-2.0",
        }
    }
}

/// Packing order of the `(gate, up)` pair inside clamped `swiglu7`.
///
/// Verified verbatim against upstream:
/// - `SandAI-org/MAGI-2/inference/model/magi2.py::swiglu7`: `x.chunk(2, dim=-1)` -> [`Self::SplitHalves`].
/// - `SandAI-org/MAGI-2-preview/inference/model/magi2_{preview,refiner}.py::swiglu7`:
///   `x[..., ::2], x[..., 1::2]` -> [`Self::Interleaved`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SwiGlu7Layout {
    /// First half `0..D` is gate, second half `D..2D` is linear/up (`Flagship482B`).
    SplitHalves,
    /// Even indices `2k` are gate, odd indices `2k+1` are linear/up (`Preview114B`, `Refiner7B`).
    Interleaved,
}

/// Parameterization style of Manifold-Constrained Hyper-Connections (`mHC`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MhcStyle {
    /// No hyper-connections (`Refiner7B`: standard residual connection).
    None,
    /// `SandAI-org/MAGI-2` (`HyperConnection`): unscaled RMSNorm over flattened `[T, n*c]`,
    /// per-modality `GroupedLinear(n*c, 2*n + n*n)` + `bias[2*n + n*n]`.
    Flagship,
    /// `SandAI-org/MAGI-2-preview` (`MHCHandler`): zero-centered `MultiModalityRMSNorm(n*c)`,
    /// shared `phi_fused[n*c, 2*n + n*n]`, learned scalar `alpha` * `1/sqrt(n*c)` + separate biases.
    PreviewAffine,
}

/// Routed expert weight tensor layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MoeExpertLayout {
    /// `SandAI-org/MAGI-2`: packed `W_gate_up [H*E, 2*d_exp, d_head]`, `W_down [H*E, d_head, d_exp]`,
    /// `router.weight`, `router.expert_bias`.
    PackedGateUp,
    /// `SandAI-org/MAGI-2-preview`: separate `W_gate [H*E, d_head, d_exp]`, `W_up [H*E, d_head, d_exp]`,
    /// `W_down [H*E, d_exp, d_head]`, `gate`, `router.expert_bias`, `router.expert_bias_ema`.
    SeparateGateUp,
}

/// Manifold-constrained hyper-connection (`mHC`) settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MhcConfig {
    pub enable: bool,
    pub num_stream: usize,
    pub alpha_init: f32,
    pub sinkhorn_iters: usize,
    pub sinkhorn_eps: f32,
    pub style: MhcStyle,
}

impl MhcConfig {
    /// Canonical Flagship 482B mHC configuration (4 streams, 20 Sinkhorn iterations, `eps = 1e-12`).
    pub fn flagship() -> Self {
        Self {
            enable: true,
            num_stream: 4,
            alpha_init: 1.0,
            sinkhorn_iters: 20,
            sinkhorn_eps: 1e-12,
            style: MhcStyle::Flagship,
        }
    }

    /// Canonical Preview 114B mHC configuration (4 streams, `alpha_init = 0.01`, 20 Sinkhorn iterations).
    pub fn preview() -> Self {
        Self {
            enable: true,
            num_stream: 4,
            alpha_init: 0.01,
            sinkhorn_iters: 20,
            sinkhorn_eps: 1e-12,
            style: MhcStyle::PreviewAffine,
        }
    }

    /// Disabled mHC configuration for Refiner 7B (1 stream, standard residual).
    pub fn disabled() -> Self {
        Self {
            enable: false,
            num_stream: 1,
            alpha_init: 0.0,
            sinkhorn_iters: 0,
            sinkhorn_eps: 1e-12,
            style: MhcStyle::None,
        }
    }
}

/// Multi-head Mixture-of-Experts (`MagiMoE`) configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MoeConfig {
    pub num_experts: usize,
    pub top_k: usize,
    pub route_scale: f32,
    pub num_heads: usize,
    pub moe_layers: Vec<usize>,
    pub expert_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub modality_specific_expert_intermediate_size: usize,
    /// Optional width projected to by `split_linear` before routed MoE heads (and merged back by
    /// `merge_linear`). `None` keeps `hidden_size` (note Preview still instantiates
    /// `split_linear(C -> C)` and `merge_linear(C -> C)`).
    pub split_merge_intermediate_size: Option<usize>,
    /// Whether `split_linear` / `merge_linear` are instantiated in each MoE layer.
    pub has_split_merge_linear: bool,
    pub route_norm: bool,
    pub expert_layout: MoeExpertLayout,
}

impl MoeConfig {
    /// Canonical Flagship 482B MoE config (`configs/magi2.json`).
    pub fn flagship_482b() -> Self {
        Self {
            num_experts: 256,
            top_k: 8,
            route_scale: 5.16,
            num_heads: 16,
            moe_layers: (2..38).collect(),
            expert_intermediate_size: 2048,
            shared_expert_intermediate_size: 2048,
            modality_specific_expert_intermediate_size: 2048,
            split_merge_intermediate_size: Some(8192),
            has_split_merge_linear: true,
            route_norm: true,
            expert_layout: MoeExpertLayout::PackedGateUp,
        }
    }

    /// Canonical Preview 114B MoE config (`configs/magi2_preview.json`).
    pub fn preview_114b() -> Self {
        Self {
            num_experts: 256,
            top_k: 6,
            route_scale: 4.9,
            num_heads: 12,
            moe_layers: (2..38).collect(),
            expert_intermediate_size: 1280,
            shared_expert_intermediate_size: 1280,
            modality_specific_expert_intermediate_size: 1280,
            split_merge_intermediate_size: None,
            has_split_merge_linear: true,
            route_norm: true,
            expert_layout: MoeExpertLayout::SeparateGateUp,
        }
    }

    /// Intermediate width entering `MultiHeadMoE` (`split_merge_intermediate_size.unwrap_or(hidden_size)`).
    #[inline]
    pub fn moe_hidden_size(&self, hidden_size: usize) -> usize {
        self.split_merge_intermediate_size.unwrap_or(hidden_size)
    }

    /// Per-head feature dimension `d_head = moe_hidden_size / num_heads`.
    #[inline]
    pub fn head_dim(&self, hidden_size: usize) -> usize {
        self.moe_hidden_size(hidden_size) / self.num_heads.max(1)
    }
}

/// 3D local block-window attention parameters used by `Refiner7B` (`configs/magi2_refiner.json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalWindowAttnConfig {
    pub block_t_size: usize,
    pub block_size: usize,
    pub block_t_radius: usize,
    pub block_h_radius: usize,
    pub block_w_radius: usize,
    pub win_size: usize,
    pub local_attn_layers: Vec<usize>,
}

impl LocalWindowAttnConfig {
    /// Canonical Refiner 7B 3D local window config (`block_t=8, block_hw=4, r=2, win=384`).
    pub fn refiner_7b() -> Self {
        Self {
            block_t_size: 8,
            block_size: 4,
            block_t_radius: 2,
            block_h_radius: 2,
            block_w_radius: 2,
            win_size: 384,
            local_attn_layers: (0..30).collect(),
        }
    }
}

/// Data proxy layout parameters (time feature width, audio latent frame rate, RoPE time scale).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DataProxyConfig {
    /// Width of sinusoidal diffusion-time features overwritten onto channels `0..time_channel_dim`
    /// of the `PreAdapter` output (`64` across Flagship and Preview).
    pub time_channel_dim: usize,
    /// Audio latent frames per second (`44100.0 / 1024.0 ≈ 43.06640625` for Flagship EAR_VAE;
    /// `25.0` for Preview Stable Audio Open).
    pub audio_latent_fps: f64,
    /// RoPE time units per second of the shared video/audio time axis (`5.0` for Flagship;
    /// `3.125` for Preview).
    pub time_pos_fps: f64,
}

impl DataProxyConfig {
    pub fn flagship_482b() -> Self {
        Self {
            time_channel_dim: 64,
            audio_latent_fps: 44_100.0 / 1024.0,
            time_pos_fps: 5.0,
        }
    }

    pub fn preview_114b() -> Self {
        Self {
            time_channel_dim: 64,
            audio_latent_fps: 25.0,
            time_pos_fps: 3.125,
        }
    }
}

/// Sampling & VAE evaluation defaults parsed alongside the architecture config.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Magi2EvalConfig {
    pub vae_stride: [usize; 3],
    pub z_dim: usize,
    pub num_inference_steps: usize,
    pub shift: f32,
    pub audio_shift: f32,
    pub use_cfg: bool,
    pub video_txt_guidance_scale: f32,
    pub audio_txt_guidance_scale: f32,
    pub refiner_noise_value: Option<u32>,
    pub data_proxy: DataProxyConfig,
}

impl Magi2EvalConfig {
    pub fn flagship_482b() -> Self {
        Self {
            vae_stride: [4, 16, 16],
            z_dim: 48,
            num_inference_steps: 16,
            shift: 7.0,
            audio_shift: 3.0,
            use_cfg: false,
            video_txt_guidance_scale: 1.0,
            audio_txt_guidance_scale: 1.0,
            refiner_noise_value: None,
            data_proxy: DataProxyConfig::flagship_482b(),
        }
    }

    pub fn preview_114b() -> Self {
        Self {
            vae_stride: [8, 16, 16],
            z_dim: 48,
            num_inference_steps: 100,
            shift: 7.0,
            audio_shift: 7.0,
            use_cfg: true,
            video_txt_guidance_scale: 5.0,
            audio_txt_guidance_scale: 7.0,
            refiner_noise_value: None,
            data_proxy: DataProxyConfig::preview_114b(),
        }
    }

    pub fn refiner_7b() -> Self {
        Self {
            vae_stride: [4, 16, 16],
            z_dim: 48,
            num_inference_steps: 5,
            shift: 5.0,
            audio_shift: 5.0,
            use_cfg: true,
            video_txt_guidance_scale: 2.0,
            audio_txt_guidance_scale: 5.0,
            refiner_noise_value: Some(220),
            // The refiner is never told the time.
            data_proxy: DataProxyConfig { time_channel_dim: 0, ..DataProxyConfig::preview_114b() },
        }
    }
}

/// Complete, validated MAGI-2 transformer architecture and evaluation specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Magi2Config {
    pub variant: Magi2Variant,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub head_dim: usize,
    pub num_heads_q: usize,
    pub num_heads_kv: usize,
    pub video_in_channels: usize,
    pub audio_in_channels: usize,
    pub text_in_channels: usize,
    /// Dense MLP hidden width for non-MoE layers (e.g. `16384` Flagship, `8192` Preview, `10920` Refiner).
    pub intermediate_size: usize,
    /// Layers whose norms and projections have `NUM_MODALITY = 3` weights (video, audio, text).
    pub mm_layers: Vec<usize>,
    /// True for 4-axis multimodal RoPE `(text_pos, t, h, w)` (Flagship); false for 3-axis `(t, h, w)`
    /// (Preview & Refiner).
    pub use_multimodal_rope: bool,
    /// Number of zero-value learned attention sink logits per query head (`1` for Flagship & Preview;
    /// `0` for Refiner).
    pub sink_token_num: usize,
    /// Whether attention applies sigmoid output gating `linear_g`.
    pub enable_attn_gating: bool,
    /// Whether RMSNorm weights are zero-centered `(1 + w)` (`false` for Flagship; `true` for Preview/Refiner).
    pub zero_centered_rms_norm: bool,
    /// Whether `PostAdapter` has learned `final_norm_{video,audio}` weights (`false` Flagship: unscaled;
    /// `true` Preview/Refiner: `MultiModalityRMSNorm`).
    pub post_adapter_weighted_norm: bool,
    /// `(gate, up)` packing order for `swiglu7`.
    pub swiglu7_layout: SwiGlu7Layout,
    pub mhc: MhcConfig,
    pub moe: Option<MoeConfig>,
    pub local_window: Option<LocalWindowAttnConfig>,
    pub eval: Magi2EvalConfig,
}

/// Exact parameter breakdown verified against upstream `sand-ai/MAGI-2` and `sand-ai/MAGI-2-preview`
/// checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParameterAccounting {
    /// Total parameter elements stored in the checkpoint (including persistent buffers such as
    /// `router.expert_bias` and `router.expert_bias_ema`), matching HuggingFace safetensors totals.
    pub total_checkpoint_params: u64,
    /// Strict `nn.Parameter` count excluding persistent non-parameter buffers (`expert_bias`, etc.).
    pub total_nn_params: u64,
    /// Total routed Multi-Head MoE expert weights (`W_gate_up`/`W_gate`+`W_up` + `W_down`).
    pub routed_params: u64,
    /// Non-routed checkpoint parameters (`total_checkpoint_params - routed_params`).
    pub non_routed_params: u64,
    /// Exact F32 tensor element count (adapters, norms, mHC, routers, `linear_g`, sinks).
    pub f32_params: u64,
    /// Exact BF16 (quantizable linear / expert) tensor element count.
    pub bf16_params: u64,
    /// Active parameters exercised per token across all transformer layers (excluding pre/post
    /// adapters; counts 1 active modality slice and `top_k` routed experts per MoE head).
    pub active_params_per_token: u64,
}

impl Magi2Config {
    /// Canonical `Flagship482B` configuration verbatim from `SandAI-org/MAGI-2/configs/magi2.json`.
    pub fn flagship_482b() -> Self {
        Self {
            variant: Magi2Variant::Flagship482B,
            num_layers: 40,
            hidden_size: 6144,
            head_dim: 128,
            num_heads_q: 64,
            num_heads_kv: 8,
            video_in_channels: 48,
            audio_in_channels: 64,
            text_in_channels: 5120,
            intermediate_size: 16_384,
            mm_layers: vec![0, 1, 38, 39],
            use_multimodal_rope: true,
            sink_token_num: 1,
            enable_attn_gating: true,
            zero_centered_rms_norm: false,
            post_adapter_weighted_norm: false,
            swiglu7_layout: SwiGlu7Layout::SplitHalves,
            mhc: MhcConfig::flagship(),
            moe: Some(MoeConfig::flagship_482b()),
            local_window: None,
            eval: Magi2EvalConfig::flagship_482b(),
        }
    }

    /// Canonical `Preview114B` configuration verbatim from
    /// `SandAI-org/MAGI-2-preview/configs/magi2_preview.json`.
    pub fn preview_114b() -> Self {
        Self {
            variant: Magi2Variant::Preview114B,
            num_layers: 40,
            hidden_size: 3072,
            head_dim: 128,
            num_heads_q: 24,
            num_heads_kv: 24,
            video_in_channels: 48,
            audio_in_channels: 64,
            text_in_channels: 5120,
            // int(3072 * 4 * 2 / 3) // 128 * 128 = 8192 (verbatim magi2_preview.py:2982)
            intermediate_size: 8192,
            mm_layers: vec![0, 1, 38, 39],
            use_multimodal_rope: false,
            sink_token_num: 1,
            enable_attn_gating: true,
            zero_centered_rms_norm: true,
            post_adapter_weighted_norm: true,
            swiglu7_layout: SwiGlu7Layout::Interleaved,
            mhc: MhcConfig::preview(),
            moe: Some(MoeConfig::preview_114b()),
            local_window: None,
            eval: Magi2EvalConfig::preview_114b(),
        }
    }

    /// Canonical `Refiner7B` configuration verbatim from
    /// `SandAI-org/MAGI-2-preview/configs/magi2_refiner.json`.
    pub fn refiner_7b() -> Self {
        Self {
            variant: Magi2Variant::Refiner7B,
            num_layers: 30,
            hidden_size: 4096,
            head_dim: 128,
            num_heads_q: 32,
            num_heads_kv: 8,
            video_in_channels: 48,
            audio_in_channels: 64,
            text_in_channels: 5120,
            // int(4096 * 4 * 2 / 3) // 4 * 4 = 10920 (verbatim magi2_refiner.py:1988)
            intermediate_size: 10_920,
            mm_layers: vec![0, 1, 28, 29],
            use_multimodal_rope: false,
            sink_token_num: 0,
            enable_attn_gating: true,
            zero_centered_rms_norm: true,
            post_adapter_weighted_norm: true,
            swiglu7_layout: SwiGlu7Layout::Interleaved,
            mhc: MhcConfig::disabled(),
            moe: None,
            local_window: Some(LocalWindowAttnConfig::refiner_7b()),
            eval: Magi2EvalConfig::refiner_7b(),
        }
    }

    /// Parse an upstream MAGI-2 JSON config (`magi2.json`, `magi2_preview.json`, or
    /// `magi2_refiner.json`) into a validated [`Magi2Config`].
    pub fn from_upstream_json(root: &Json) -> Result<Self> {
        let obj = root
            .as_object()
            .ok_or_else(|| Magi2Error::Config("expected JSON object".into()))?;
        let eval_obj = obj.get("evaluation_config").and_then(Json::as_object);

        if let Some(refiner_arch) = obj.get("magi2_refiner_arch_config").and_then(Json::as_object) {
            return Self::parse_refiner_json(refiner_arch, eval_obj);
        }

        let arch = obj
            .get("arch_config")
            .and_then(Json::as_object)
            .unwrap_or(obj);

        let is_preview = arch.contains_key("num_query_groups")
            || arch.contains_key("intermediate_factor")
            || arch
                .get("mhc_config")
                .and_then(|v| v.get("alpha_init"))
                .is_some();

        if is_preview {
            Self::parse_preview_json(arch, eval_obj)
        } else {
            Self::parse_flagship_json(arch, eval_obj)
        }
    }

    /// Parse a [`Magi2Config`] from a `cozytensors/2` [`Component`] metadata object, verifying
    /// the optional `arch` tag matches the parsed variant.
    pub fn from_cozytensors_component(component: &Component, arch: Option<&str>) -> Result<Self> {
        let json = Json::Object(component.config.clone());
        let cfg = if json.get("variant").is_some() {
            let parsed: Self = serde_json::from_value(json)
                .map_err(|e| Magi2Error::Config(format!("cozytensors/2 Magi2Config: {e}")))?;
            parsed.validate()?;
            parsed
        } else {
            Self::from_upstream_json(&json)?
        };
        if let Some(expected_arch) = arch {
            if expected_arch != cfg.variant.arch() {
                return Err(Magi2Error::Config(format!(
                    "cozytensors/2 arch {expected_arch:?} does not match parsed variant {:?} (expected {:?})",
                    cfg.variant,
                    cfg.variant.arch()
                )));
            }
        }
        Ok(cfg)
    }

    fn parse_flagship_json(
        arch: &serde_json::Map<String, Json>,
        eval_obj: Option<&serde_json::Map<String, Json>>,
    ) -> Result<Self> {
        let mut cfg = Self::flagship_482b();
        if let Some(v) = opt_usize(arch, "num_layers") {
            cfg.num_layers = v;
        }
        if let Some(v) = opt_usize(arch, "hidden_size") {
            cfg.hidden_size = v;
        }
        if let Some(v) = opt_usize(arch, "head_dim") {
            cfg.head_dim = v;
        }
        if let Some(v) = opt_usize(arch, "num_heads_q") {
            cfg.num_heads_q = v;
        }
        if let Some(v) = opt_usize(arch, "num_heads_kv") {
            cfg.num_heads_kv = v;
        }
        if let Some(v) = opt_usize(arch, "video_in_channels") {
            cfg.video_in_channels = v;
        }
        if let Some(v) = opt_usize(arch, "audio_in_channels") {
            cfg.audio_in_channels = v;
        }
        if let Some(v) = opt_usize(arch, "text_in_channels") {
            cfg.text_in_channels = v;
        }
        if let Some(v) = opt_usize(arch, "intermediate_size") {
            cfg.intermediate_size = v;
        }
        if let Some(v) = opt_usize_vec(arch, "mm_layers")? {
            cfg.mm_layers = v;
        }
        if let Some(v) = arch.get("use_multimodal_rope").and_then(Json::as_bool) {
            cfg.use_multimodal_rope = v;
        }
        if let Some(mhc) = arch.get("mhc_config").and_then(Json::as_object) {
            if let Some(n) = opt_usize(mhc, "num_stream") {
                cfg.mhc.num_stream = n;
            }
        }
        if let Some(moe_obj) = arch.get("moe_config").and_then(Json::as_object) {
            let mut moe = MoeConfig::flagship_482b();
            parse_moe_fields(moe_obj, &mut moe)?;
            cfg.moe = Some(moe);
        }
        if let Some(eval) = eval_obj {
            parse_eval_fields(eval, &mut cfg.eval, false)?;
        }
        cfg.validate()?;
        Ok(cfg)
    }

    fn parse_preview_json(
        arch: &serde_json::Map<String, Json>,
        eval_obj: Option<&serde_json::Map<String, Json>>,
    ) -> Result<Self> {
        let mut cfg = Self::preview_114b();
        if let Some(v) = opt_usize(arch, "num_layers") {
            cfg.num_layers = v;
        }
        if let Some(v) = opt_usize(arch, "hidden_size") {
            cfg.hidden_size = v;
        }
        if let Some(v) = opt_usize(arch, "head_dim") {
            cfg.head_dim = v;
        }
        cfg.num_heads_q = opt_usize(arch, "num_heads_q")
            .filter(|&v| v > 0)
            .unwrap_or(cfg.hidden_size / cfg.head_dim.max(1));
        cfg.num_heads_kv = opt_usize(arch, "num_query_groups")
            .or_else(|| opt_usize(arch, "num_heads_kv"))
            .filter(|&v| v > 0)
            .unwrap_or(cfg.num_heads_q);
        if let Some(v) = opt_usize(arch, "video_in_channels") {
            cfg.video_in_channels = v;
        }
        if let Some(v) = opt_usize(arch, "audio_in_channels") {
            cfg.audio_in_channels = v;
        }
        if let Some(v) = opt_usize(arch, "text_in_channels") {
            cfg.text_in_channels = v;
        }
        let factor = opt_usize(arch, "intermediate_factor").unwrap_or(4);
        cfg.intermediate_size = opt_usize(arch, "intermediate_size")
            .unwrap_or_else(|| ((cfg.hidden_size * factor * 2) / 3) / 128 * 128);
        if let Some(v) = opt_usize_vec(arch, "mm_layers")? {
            cfg.mm_layers = v;
        }
        if let Some(g) = arch
            .get("attn_gating")
            .and_then(|v| v.get("enable"))
            .and_then(Json::as_bool)
        {
            cfg.enable_attn_gating = g;
        }
        if let Some(sinks) = arch.get("attn_sinks").and_then(Json::as_object) {
            let enabled = sinks.get("enable").and_then(Json::as_bool).unwrap_or(true);
            cfg.sink_token_num = if enabled {
                opt_usize(sinks, "sink_token_num").unwrap_or(1)
            } else {
                0
            };
        }
        if let Some(mhc) = arch.get("mhc_config").and_then(Json::as_object) {
            if let Some(en) = mhc.get("enable").and_then(Json::as_bool) {
                cfg.mhc.enable = en;
                if !en {
                    cfg.mhc.style = MhcStyle::None;
                    cfg.mhc.num_stream = 1;
                }
            }
            if let Some(n) = opt_usize(mhc, "num_stream") {
                cfg.mhc.num_stream = n;
            }
            if let Some(a) = opt_f32(mhc, "alpha_init") {
                cfg.mhc.alpha_init = a;
            }
        }
        if let Some(moe_obj) = arch.get("moe_config").and_then(Json::as_object) {
            let mut moe = MoeConfig::preview_114b();
            parse_moe_fields(moe_obj, &mut moe)?;
            cfg.moe = Some(moe);
        }
        if let Some(eval) = eval_obj {
            parse_eval_fields(eval, &mut cfg.eval, true)?;
        }
        cfg.validate()?;
        Ok(cfg)
    }

    fn parse_refiner_json(
        arch: &serde_json::Map<String, Json>,
        eval_obj: Option<&serde_json::Map<String, Json>>,
    ) -> Result<Self> {
        let mut cfg = Self::refiner_7b();
        if let Some(v) = opt_usize(arch, "num_layers") {
            cfg.num_layers = v;
        }
        if let Some(v) = opt_usize(arch, "hidden_size") {
            cfg.hidden_size = v;
        }
        if let Some(v) = opt_usize(arch, "head_dim") {
            cfg.head_dim = v;
        }
        cfg.num_heads_q = opt_usize(arch, "num_heads_q")
            .filter(|&v| v > 0)
            .unwrap_or(cfg.hidden_size / cfg.head_dim.max(1));
        cfg.num_heads_kv = opt_usize(arch, "num_query_groups")
            .or_else(|| opt_usize(arch, "num_heads_kv"))
            .filter(|&v| v > 0)
            .unwrap_or(cfg.num_heads_q);
        if let Some(v) = opt_usize(arch, "video_in_channels") {
            cfg.video_in_channels = v;
        }
        if let Some(v) = opt_usize(arch, "audio_in_channels") {
            cfg.audio_in_channels = v;
        }
        if let Some(v) = opt_usize(arch, "text_in_channels") {
            cfg.text_in_channels = v;
        }
        cfg.intermediate_size = opt_usize(arch, "intermediate_size")
            .unwrap_or_else(|| ((cfg.hidden_size * 4 * 2) / 3) / 4 * 4);
        if let Some(v) = opt_usize_vec(arch, "mm_layers")? {
            cfg.mm_layers = v;
        }
        if let Some(en) = arch.get("enable_attn_gating").and_then(Json::as_bool) {
            cfg.enable_attn_gating = en;
        }
        let mut lw = LocalWindowAttnConfig::refiner_7b();
        if let Some(layers) = opt_usize_vec(arch, "local_attn_layers")? {
            lw.local_attn_layers = layers;
        }
        if let Some(eval) = eval_obj {
            if let Some(steps) = opt_usize(eval, "magi2_refiner_num_inference_steps") {
                cfg.eval.num_inference_steps = steps;
            }
            if let Some(shift) = opt_f32(eval, "magi2_refiner_shift") {
                cfg.eval.shift = shift;
                cfg.eval.audio_shift = shift;
            }
            if let Some(vg) = opt_f32(eval, "magi2_refiner_video_txt_guidance_scale") {
                cfg.eval.video_txt_guidance_scale = vg;
            }
            if let Some(ag) = opt_f32(eval, "magi2_refiner_audio_txt_guidance_scale") {
                cfg.eval.audio_txt_guidance_scale = ag;
            }
            if let Some(nv) = opt_usize(eval, "magi2_refiner_noise_value") {
                cfg.eval.refiner_noise_value = Some(nv as u32);
            }
            if let Some(stride) = opt_usize_vec(eval, "magi2_refiner_vae_stride")? {
                if stride.len() == 3 {
                    cfg.eval.vae_stride = [stride[0], stride[1], stride[2]];
                }
            }
            if let Some(ac) = eval
                .get("magi2_refiner_data_proxy_config")
                .and_then(|v| v.get("attn_config"))
                .and_then(Json::as_object)
            {
                if let Some(bt) = opt_usize(ac, "block_t_size") {
                    lw.block_t_size = bt;
                }
                if let Some(bs) = opt_usize(ac, "block_size") {
                    lw.block_size = bs;
                }
                if let Some(win) = ac.get("window").and_then(Json::as_object) {
                    if let Some(r) = opt_usize(win, "block_t_radius") {
                        lw.block_t_radius = r;
                    }
                    if let Some(r) = opt_usize(win, "block_h_radius") {
                        lw.block_h_radius = r;
                    }
                    if let Some(r) = opt_usize(win, "block_w_radius") {
                        lw.block_w_radius = r;
                    }
                    if let Some(ws) = opt_usize(win, "win_size") {
                        lw.win_size = ws;
                    }
                }
            }
        }
        cfg.local_window = Some(lw);
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate structural invariants loudly.
    pub fn validate(&self) -> Result<()> {
        if self.num_layers == 0 || self.hidden_size == 0 || self.head_dim == 0 {
            return Err(Magi2Error::Config(
                "num_layers, hidden_size, and head_dim must be positive".into(),
            ));
        }
        if self.num_heads_q == 0 || self.num_heads_kv == 0 {
            return Err(Magi2Error::Config(
                "num_heads_q and num_heads_kv must be positive".into(),
            ));
        }
        if !self.num_heads_q.is_multiple_of(self.num_heads_kv) {
            return Err(Magi2Error::Config(format!(
                "num_heads_q ({}) must be a multiple of num_heads_kv ({})",
                self.num_heads_q, self.num_heads_kv
            )));
        }
        if self.mhc.num_stream == 0 {
            return Err(Magi2Error::Config("mhc.num_stream must be >= 1".into()));
        }
        if self.rope_rotated_dim() > self.head_dim {
            return Err(Magi2Error::Config(format!(
                "RoPE rotated dim {} exceeds head_dim {}",
                self.rope_rotated_dim(),
                self.head_dim
            )));
        }
        if !self.eval.shift.is_finite()
            || self.eval.shift <= 0.0
            || !self.eval.audio_shift.is_finite()
            || self.eval.audio_shift <= 0.0
        {
            return Err(Magi2Error::Config(format!(
                "shift ({}) and audio_shift ({}) must be positive and finite",
                self.eval.shift, self.eval.audio_shift
            )));
        }
        if let Some(moe) = &self.moe {
            let mid = moe.moe_hidden_size(self.hidden_size);
            if moe.num_heads == 0 || !mid.is_multiple_of(moe.num_heads) {
                return Err(Magi2Error::Config(format!(
                    "MoE width ({mid}) must be divisible by num_heads ({})",
                    moe.num_heads
                )));
            }
            if moe.num_experts == 0 || moe.top_k == 0 || moe.top_k > moe.num_experts {
                return Err(Magi2Error::Config(format!(
                    "invalid MoE routing: top_k={} num_experts={}",
                    moe.top_k, moe.num_experts
                )));
            }
        }
        Ok(())
    }

    /// Adapter residual width `hidden_size * mhc.num_stream`.
    #[inline]
    pub fn residual_width(&self) -> usize {
        self.hidden_size * self.mhc.num_stream
    }

    /// Number of positional axes encoded by RoPE (`4` for Flagship multimodal `(text, t, h, w)`,
    /// `3` for Preview/Refiner `(t, h, w)`).
    #[inline]
    pub const fn rope_axes(&self) -> usize {
        if self.use_multimodal_rope { 4 } else { 3 }
    }

    /// Verbatim upstream `FourierRope` input dimension (`hidden_size / num_heads_q`):
    /// - Flagship 482B: `6144 / 64 = 96` (`magi2.py:428`) -> `96 / 8 = 12` bands/axis × 4 axes = `96` sin+cos.
    /// - Preview 114B: `3072 / 24 = 128` (`magi2_preview.py:2835`) -> `128 / 8 = 16` bands/axis × 3 axes = `96` sin+cos.
    /// - Refiner 7B: `4096 / 32 = 128` (`magi2_refiner.py:1901`) -> `128 / 8 = 16` bands/axis × 3 axes = `96` sin+cos.
    #[inline]
    pub fn rope_input_dim(&self) -> usize {
        self.hidden_size / self.num_heads_q.max(1)
    }

    /// Number of Fourier frequency bands per axis (`rope_input_dim() / 8`).
    #[inline]
    pub fn rope_num_bands(&self) -> usize {
        (self.rope_input_dim() / 8).max(1)
    }

    /// Total rotated feature count (`2 * rope_axes() * rope_num_bands()`); remaining features up
    /// to `head_dim` pass through RoPE unrotated (`rest = x[..., 2*half:]`).
    #[inline]
    pub fn rope_rotated_dim(&self) -> usize {
        2 * self.rope_axes() * self.rope_num_bands()
    }

    /// Returns `true` when `layer_idx` has per-modality (`NUM_MODALITY = 3`) norms/projections.
    #[inline]
    pub fn is_mm_layer(&self, layer_idx: usize) -> bool {
        self.mm_layers.contains(&layer_idx)
    }

    /// Returns `true` when `layer_idx` uses a Multi-Head MoE MLP rather than a dense MLP.
    #[inline]
    pub fn is_moe_layer(&self, layer_idx: usize) -> bool {
        self.moe
            .as_ref()
            .is_some_and(|m| m.moe_layers.contains(&layer_idx))
    }

    /// Returns `true` when `layer_idx` uses 3D local block-window attention (`Refiner7B`).
    #[inline]
    pub fn is_local_attn_layer(&self, layer_idx: usize) -> bool {
        self.local_window
            .as_ref()
            .is_some_and(|w| w.local_attn_layers.contains(&layer_idx))
    }

    /// Exact parameter breakdown matching the upstream checkpoint tensor layouts.
    pub fn parameter_accounting(&self) -> ParameterAccounting {
        let c = self.hidden_size as u64;
        let d = self.head_dim as u64;
        let hq = self.num_heads_q as u64;
        let hkv = self.num_heads_kv as u64;
        let q_size = hq * d;
        let kv_size = hkv * d;
        let n = self.mhc.num_stream as u64;
        let width = c * n;
        let m_all = NUM_MODALITY as u64;

        let mm_set: BTreeSet<usize> = self.mm_layers.iter().copied().collect();
        let moe_set: BTreeSet<usize> = self
            .moe
            .as_ref()
            .map(|m| m.moe_layers.iter().copied().collect())
            .unwrap_or_default();

        // PreAdapter (F32, with bias)
        let pre_f32 = (self.video_in_channels as u64 + 1) * width
            + (self.text_in_channels as u64 + 1) * width
            + (self.audio_in_channels as u64 + 1) * width;

        // PostAdapter (F32, bias-free linears + optional weighted final norms)
        let post_norms_f32 = if self.post_adapter_weighted_norm {
            2 * width
        } else {
            0
        };
        let post_f32 = post_norms_f32
            + width * self.video_in_channels as u64
            + width * self.audio_in_channels as u64;

        let mut f32_params = pre_f32 + post_f32;
        let mut bf16_params = 0u64;
        let mut routed_params = 0u64;
        let mut buffer_params = 0u64;
        let mut active_params = 0u64;

        for layer in 0..self.num_layers {
            let m = if mm_set.contains(&layer) { m_all } else { 1 };

            // Attention
            let attn_norm = m * (c + d + d);
            let attn_sinks = (self.sink_token_num as u64) * hq;
            let attn_g = if self.enable_attn_gating { m * hq * c } else { 0 };
            let attn_qkv_proj = m * ((q_size + 2 * kv_size) * c + c * q_size);

            f32_params += attn_norm + attn_sinks;
            if self.variant == Magi2Variant::Flagship482B {
                f32_params += attn_g;
                bf16_params += attn_qkv_proj;
            } else {
                bf16_params += attn_g + attn_qkv_proj;
            }

            // Active attention per token (1 modality slice)
            active_params += (c + d + d) + attn_sinks
                + if self.enable_attn_gating { hq * c } else { 0 }
                + (q_size + 2 * kv_size) * c
                + c * q_size;

            // mHC (around attention and MLP)
            match self.mhc.style {
                MhcStyle::None => {}
                MhcStyle::Flagship => {
                    let hc_out = 2 * n + n * n;
                    let hc_total = 2 * (m * hc_out * width + hc_out);
                    f32_params += hc_total;
                    active_params += 2 * (hc_out * width + hc_out);
                }
                MhcStyle::PreviewAffine => {
                    let hc_out = 2 * n + n * n;
                    // 6 scalar alphas + 2*hc_out biases + 2*(width*hc_out) phi_fused + mhc_norm(m*width)
                    let hc_total = 6 + 2 * hc_out + 2 * width * hc_out + m * width;
                    f32_params += hc_total;
                    active_params += 6 + 2 * hc_out + 2 * width * hc_out + width;
                }
            }

            // MLP or Multi-Head MoE
            if let Some(moe) = self.moe.as_ref().filter(|_| moe_set.contains(&layer)) {
                let mid = moe.moe_hidden_size(self.hidden_size) as u64;
                let mh = moe.num_heads as u64;
                let e = moe.num_experts as u64;
                let k = moe.top_k as u64;
                let d_head = mid / mh;
                let d_exp = moe.expert_intermediate_size as u64;
                let d_shared = moe.shared_expert_intermediate_size as u64;
                let d_spec = moe.modality_specific_expert_intermediate_size as u64;

                let pre_norm = m_all * c;
                let split_merge = if moe.has_split_merge_linear {
                    2 * mid * c
                } else {
                    0
                };
                let router_w = mh * e * d_head;
                let router_bufs = match moe.expert_layout {
                    MoeExpertLayout::PackedGateUp => mh * e,       // expert_bias
                    MoeExpertLayout::SeparateGateUp => 2 * mh * e, // expert_bias + expert_bias_ema
                };
                let routed_layer = mh * e * (3 * d_exp * d_head);
                let shared_layer = 3 * d_shared * c;
                let spec_layer = m_all * (3 * d_spec * c);

                f32_params += pre_norm + router_w + router_bufs;
                buffer_params += router_bufs;
                bf16_params += split_merge + routed_layer + shared_layer + spec_layer;
                routed_params += routed_layer;

                // Active per token: 1 modality norm + split/merge + router + shared + 1 modality + k experts/head
                active_params += c
                    + split_merge
                    + router_w
                    + mh * e
                    + shared_layer
                    + 3 * d_spec * c
                    + mh * k * (3 * d_exp * d_head);
            } else {
                let inter = self.intermediate_size as u64;
                f32_params += m * c;
                bf16_params += m * (3 * inter * c);
                active_params += c + 3 * inter * c;
            }
        }

        let total_checkpoint_params = f32_params + bf16_params;
        ParameterAccounting {
            total_checkpoint_params,
            total_nn_params: total_checkpoint_params - buffer_params,
            routed_params,
            non_routed_params: total_checkpoint_params - routed_params,
            f32_params,
            bf16_params,
            active_params_per_token: active_params,
        }
    }

    /// Total checkpoint parameter count (including persistent router bias buffers).
    #[inline]
    pub fn total_params(&self) -> u64 {
        self.parameter_accounting().total_checkpoint_params
    }

    /// Total routed MoE expert parameter count.
    #[inline]
    pub fn routed_params(&self) -> u64 {
        self.parameter_accounting().routed_params
    }

    /// Total non-routed parameter count (adapters + attention + dense MLPs + mHC + shared/modality MLPs).
    #[inline]
    pub fn non_routed_params(&self) -> u64 {
        self.parameter_accounting().non_routed_params
    }

    /// Active parameter count evaluated per token across all layers.
    #[inline]
    pub fn active_params_per_token(&self) -> u64 {
        self.parameter_accounting().active_params_per_token
    }
}

fn opt_usize(map: &serde_json::Map<String, Json>, key: &str) -> Option<usize> {
    map.get(key).and_then(Json::as_u64).map(|v| v as usize)
}

fn opt_f32(map: &serde_json::Map<String, Json>, key: &str) -> Option<f32> {
    map.get(key).and_then(Json::as_f64).map(|v| v as f32)
}

fn opt_f64(map: &serde_json::Map<String, Json>, key: &str) -> Option<f64> {
    map.get(key).and_then(Json::as_f64)
}

fn opt_usize_vec(map: &serde_json::Map<String, Json>, key: &str) -> Result<Option<Vec<usize>>> {
    let Some(val) = map.get(key) else {
        return Ok(None);
    };
    let arr = val
        .as_array()
        .ok_or_else(|| Magi2Error::Config(format!("{key} must be a JSON array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for elem in arr {
        let n = elem
            .as_u64()
            .ok_or_else(|| Magi2Error::Config(format!("{key} contains non-integer {elem}")))?;
        out.push(n as usize);
    }
    Ok(Some(out))
}

fn parse_moe_fields(moe_obj: &serde_json::Map<String, Json>, moe: &mut MoeConfig) -> Result<()> {
    if let Some(v) = opt_usize(moe_obj, "num_experts") {
        moe.num_experts = v;
    }
    if let Some(v) = opt_usize(moe_obj, "top_k") {
        moe.top_k = v;
    }
    if let Some(v) = opt_f32(moe_obj, "route_scale") {
        moe.route_scale = v;
    }
    if let Some(v) = opt_usize(moe_obj, "num_heads") {
        moe.num_heads = v;
    }
    if let Some(v) = opt_usize_vec(moe_obj, "moe_layers")? {
        moe.moe_layers = v;
    }
    if let Some(v) = opt_usize(moe_obj, "expert_intermediate_size") {
        moe.expert_intermediate_size = v;
    }
    if let Some(v) = opt_usize(moe_obj, "shared_expert_intermediate_size") {
        moe.shared_expert_intermediate_size = v;
    }
    if let Some(v) = opt_usize(moe_obj, "modality_specific_expert_intermediate_size") {
        moe.modality_specific_expert_intermediate_size = v;
    }
    if moe_obj.contains_key("split_merge_intermediate_size") {
        moe.split_merge_intermediate_size = opt_usize(moe_obj, "split_merge_intermediate_size");
    }
    if let Some(v) = moe_obj.get("route_norm").and_then(Json::as_bool) {
        moe.route_norm = v;
    }
    Ok(())
}

fn parse_eval_fields(
    eval: &serde_json::Map<String, Json>,
    out: &mut Magi2EvalConfig,
    is_preview: bool,
) -> Result<()> {
    if let Some(stride) = opt_usize_vec(eval, "vae_stride")? {
        if stride.len() != 3 {
            return Err(Magi2Error::Config(format!(
                "vae_stride must have 3 elements, got {}",
                stride.len()
            )));
        }
        out.vae_stride = [stride[0], stride[1], stride[2]];
    }
    if let Some(v) = opt_usize(eval, "z_dim") {
        out.z_dim = v;
    }
    if let Some(v) = opt_usize(eval, "num_inference_steps") {
        out.num_inference_steps = v;
    }
    if let Some(v) = opt_f32(eval, "shift") {
        out.shift = v;
        if is_preview && eval.get("audio_shift").is_none() {
            out.audio_shift = v;
        }
    }
    if let Some(v) = opt_f32(eval, "audio_shift") {
        out.audio_shift = v;
    }
    if let Some(v) = opt_f32(eval, "video_txt_guidance_scale") {
        out.video_txt_guidance_scale = v;
    }
    if let Some(v) = opt_f32(eval, "audio_txt_guidance_scale") {
        out.audio_txt_guidance_scale = v;
    }
    if let Some(dp) = eval.get("data_proxy_config").and_then(Json::as_object) {
        if let Some(v) = opt_usize(dp, "time_channel_dim") {
            out.data_proxy.time_channel_dim = v;
        }
        if let Some(v) = opt_f64(dp, "audio_latent_fps") {
            out.data_proxy.audio_latent_fps = v;
        }
        if let Some(v) = opt_f64(dp, "time_pos_fps") {
            out.data_proxy.time_pos_fps = v;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn flagship_482b_exact_parameter_accounting_matches_hf_checkpoint() {
        let cfg = Magi2Config::flagship_482b();
        cfg.validate().unwrap();
        let acc = cfg.parameter_accounting();
        // Exact match to `sand-ai/MAGI-2` HuggingFace safetensors header:
        // {"F32": 283599232, "BF16": 481975861248, "total": 482259460480}
        assert_eq!(acc.f32_params, 283_599_232);
        assert_eq!(acc.bf16_params, 481_975_861_248);
        assert_eq!(acc.total_checkpoint_params, 482_259_460_480);
        // Strict nn.Parameter count (excluding 36 * 16 * 256 = 147,456 router.expert_bias buffers).
        assert_eq!(acc.total_nn_params, 482_259_313_024);
        assert_eq!(acc.routed_params, 463_856_467_968);
        assert_eq!(acc.non_routed_params, 18_402_992_512);
        assert_eq!(acc.active_params_per_token, 26_714_175_872);
        assert_eq!(cfg.total_params(), 482_259_460_480);
        assert_eq!(cfg.routed_params(), 463_856_467_968);
        assert_eq!(cfg.non_routed_params(), 18_402_992_512);
        assert_eq!(cfg.active_params_per_token(), 26_714_175_872);
        assert_eq!(cfg.rope_input_dim(), 96);
        assert_eq!(cfg.rope_num_bands(), 12);
        assert_eq!(cfg.rope_rotated_dim(), 96);
    }

    #[test]
    fn preview_114b_and_refiner_7b_accounting_and_upstream_json_parsing() {
        let flagship_json = json!({
            "arch_config": {
                "num_layers": 40,
                "hidden_size": 6144,
                "head_dim": 128,
                "num_heads_q": 64,
                "num_heads_kv": 8,
                "video_in_channels": 48,
                "audio_in_channels": 64,
                "text_in_channels": 5120,
                "intermediate_size": 16384,
                "mm_layers": [0, 1, 38, 39],
                "use_multimodal_rope": true,
                "mhc_config": { "num_stream": 4 },
                "moe_config": {
                    "num_experts": 256,
                    "top_k": 8,
                    "route_scale": 5.16,
                    "num_heads": 16,
                    "moe_layers": (2..38).collect::<Vec<_>>(),
                    "expert_intermediate_size": 2048,
                    "shared_expert_intermediate_size": 2048,
                    "modality_specific_expert_intermediate_size": 2048,
                    "split_merge_intermediate_size": 8192
                }
            },
            "evaluation_config": {
                "vae_stride": [4, 16, 16],
                "z_dim": 48,
                "num_inference_steps": 16,
                "shift": 7.0,
                "audio_shift": 3.0,
                "data_proxy_config": {
                    "time_channel_dim": 64,
                    "audio_latent_fps": 43.066,
                    "time_pos_fps": 5.0
                }
            }
        });
        let parsed_flagship = Magi2Config::from_upstream_json(&flagship_json).unwrap();
        assert_eq!(parsed_flagship.variant, Magi2Variant::Flagship482B);
        assert_eq!(parsed_flagship.total_params(), 482_259_460_480);

        let preview_json = json!({
            "arch_config": {
                "num_layers": 40,
                "hidden_size": 3072,
                "head_dim": 128,
                "num_query_groups": 24,
                "video_in_channels": 48,
                "audio_in_channels": 64,
                "text_in_channels": 5120,
                "intermediate_factor": 4,
                "mm_layers": [0, 1, 38, 39],
                "attn_gating": { "enable": true },
                "attn_sinks": { "enable": true, "sink_token_num": 1 },
                "mhc_config": { "enable": true, "num_stream": 4, "alpha_init": 0.01 },
                "moe_config": {
                    "num_experts": 256,
                    "top_k": 6,
                    "route_norm": true,
                    "route_scale": 4.9,
                    "moe_layers": (2..38).collect::<Vec<_>>(),
                    "expert_intermediate_size": 1280,
                    "shared_expert_intermediate_size": 1280,
                    "modality_specific_expert_intermediate_size": 1280,
                    "num_heads": 12
                }
            },
            "evaluation_config": {
                "vae_stride": [8, 16, 16],
                "num_inference_steps": 100,
                "shift": 7.0,
                "video_txt_guidance_scale": 5.0,
                "audio_txt_guidance_scale": 7.0
            }
        });
        let preview = Magi2Config::from_upstream_json(&preview_json).unwrap();
        assert_eq!(preview.variant, Magi2Variant::Preview114B);
        assert_eq!(preview.intermediate_size, 8192);
        assert_eq!(preview.num_heads_q, 24);
        assert_eq!(preview.num_heads_kv, 24);
        assert_eq!(preview.rope_num_bands(), 16);
        assert_eq!(preview.rope_rotated_dim(), 96);
        // Matches `sand-ai/MAGI-2-preview` (~113.93B params, 108.72B routed).
        let p_acc = preview.parameter_accounting();
        assert_eq!(p_acc.total_nn_params, 113_934_732_336);
        assert_eq!(p_acc.routed_params, 108_716_359_680);
        assert!(p_acc.total_checkpoint_params > 113_000_000_000);
        assert!(p_acc.total_checkpoint_params < 115_000_000_000);

        let refiner_json = json!({
            "magi2_refiner_arch_config": {
                "num_layers": 30,
                "hidden_size": 4096,
                "head_dim": 128,
                "num_query_groups": 8,
                "mm_layers": [0, 1, 28, 29],
                "local_attn_layers": (0..30).collect::<Vec<_>>(),
                "enable_attn_gating": true
            },
            "evaluation_config": {
                "magi2_refiner_num_inference_steps": 5,
                "magi2_refiner_shift": 5.0,
                "magi2_refiner_video_txt_guidance_scale": 2.0,
                "magi2_refiner_audio_txt_guidance_scale": 5.0,
                "magi2_refiner_noise_value": 220,
                "magi2_refiner_vae_stride": [4, 16, 16]
            }
        });
        let refiner = Magi2Config::from_upstream_json(&refiner_json).unwrap();
        assert_eq!(refiner.variant, Magi2Variant::Refiner7B);
        assert_eq!(refiner.intermediate_size, 10_920);
        assert_eq!(refiner.num_heads_q, 32);
        assert_eq!(refiner.num_heads_kv, 8);
        assert_eq!(refiner.total_params(), 6_720_075_264);
        assert_eq!(refiner.routed_params(), 0);
        assert_eq!(refiner.eval.num_inference_steps, 5);
        assert_eq!(refiner.eval.refiner_noise_value, Some(220));
    }

    #[test]
    fn cozytensors_v2_component_parsing_enforces_arch_tag() {
        let mut comp = Component::default();
        comp.name = "transformer".into();
        let val = serde_json::to_value(Magi2Config::preview_114b()).unwrap();
        comp.config = val.as_object().unwrap().clone();

        let ok = Magi2Config::from_cozytensors_component(&comp, Some(COZY_ARCH_MAGI2_PREVIEW)).unwrap();
        assert_eq!(ok.variant, Magi2Variant::Preview114B);
        assert!(!ok.variant.requires_non_commercial_attestation());
        assert!(Magi2Variant::Flagship482B.requires_non_commercial_attestation());

        let err = Magi2Config::from_cozytensors_component(&comp, Some(COZY_ARCH_MAGI2_DIT));
        assert!(err.is_err(), "mismatched arch tag must fail loudly");
    }
}
