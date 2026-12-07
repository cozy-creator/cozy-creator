//! Zero-Python Rust SDXL flagship UNet (`UNet2DConditionModel`, 1,680 tensors) +
//! shared Conv2d `AutoencoderKL` (SDXL `z=4`, 140 decoder tensors) & `AutoencoderKLFlux2`
//! (`z=32`, 143 decoder tensors) VAE decoder.
//!
//! Architecture summary (`SDXL Base 1.0`, matching `crates/tensorfs/families/sdxl.json`):
//! - Latent channels: `4` (spatial downsample `8x`; `128x128` at `1024x1024`).
//! - Block channels: `[320, 640, 1280]`, `layers_per_block = 2` (up_blocks use `3` resnets).
//! - Transformer layers per block: `[0, 2, 10]` (down/up) and `10` in `mid_block`,
//!   `head_dim = 64` (`10` heads @ `640`, `20` heads @ `1280`), cross-attention dim `2048`,
//!   GEGLU FFN (`4x` inner dim, `8x` gated proj), `use_linear_projection = true`.
//! - Micro-conditioning: `time_embedding` (`320 -> 1280 -> 1280`) + `add_embedding`
//!   (`2816 = 1280 pooled + 6 * 256 time_ids -> 1280 -> 1280`).
//! - `varena` VMM decomposition: `1` pinned shared region (`14` tensors, `14.0 MiB`) +
//!   `13` strictly sequential per-stage regions (`1,666` tensors, max `788 MiB`) supporting
//!   double-buffered 6 GiB (`sdxl-6g`) streaming and zero-eviction full residency on 8–180 GiB GPUs.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(clippy::undocumented_unsafe_blocks)]

#[cfg(feature = "cuda")]
pub mod cuda_ops;
pub mod png;
pub mod runner;
pub mod scheduler;
pub mod vae;

use strassen::graph::{
    BlockGraphSpec, BlockStreamSchedule, ScheduleVerification, VmmBudget,
    build_block_stream_schedule, verify_multi_step_schedule,
};
use strassen::models::{
    BlockGroupKind, BlockGroupSpec, DenoiseGeometry, DitArchitecture, ExpectedTensor, ModelFamily,
};
use strassen::weights::CheckpointResolver;
use strassen::kernels::{BlockKernelOp, QuantLane};
use serde::{Deserialize, Serialize};
use tensorfs::format::Component;

use crate::scheduler::{SdxlSchedulerConfig, build_sdxl_schedule};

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

/// Crate-wide result alias for `sdxl`.
pub type Result<T> = std::result::Result<T, SdxlError>;

/// Exact structural hyperparameters of an SDXL `UNet2DConditionModel`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SdxlConfig {
    pub in_channels: u64,
    pub out_channels: u64,
    /// `[320, 640, 1280]` for SDXL Base 1.0.
    pub block_out_channels: [u64; 3],
    /// Transformer layers per `Transformer2DModel` in `[down_blocks.0, down_blocks.1, down_blocks.2]`.
    /// Note: `down_blocks.0` / `up_blocks.2` are plain conv (`0`), `down_blocks.1` / `up_blocks.1`
    /// have `2`, and `down_blocks.2` / `mid_block` / `up_blocks.0` have `10`.
    pub transformer_layers_per_block: [usize; 3],
    /// Number of transformer layers in `mid_block.attentions.0` (`10` on SDXL Base 1.0).
    pub mid_block_transformer_layers: usize,
    /// Per-attention-head channel dimension (`64` on SDXL Base 1.0: 10 heads @ 640, 20 heads @ 1280).
    pub head_dim: u64,
    /// Joint CLIP+OpenCLIP cross-attention context dimension (`2048`).
    pub cross_attention_dim: u64,
    /// Projected time / augmented embedding width (`4 * block_out_channels[0] = 1280`).
    pub time_embed_dim: u64,
    /// Input width to `add_embedding.linear_1` (`1280 + 6 * 256 = 2816`).
    pub add_embed_in_dim: u64,
    /// Per-scalar `time_ids` sinusoidal projection width (`256`).
    pub addition_time_embed_dim: usize,
    /// ResNet blocks per down stage (`2`; up stages have `layers_per_block + 1 = 3`).
    pub layers_per_block: usize,
    /// GroupNorm group count (`32`).
    pub norm_num_groups: usize,
}

impl SdxlConfig {
    /// Exact SDXL Base 1.0 configuration matching `crates/tensorfs/families/sdxl.json`.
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

    /// Infer exact [`SdxlConfig`] from a real `tensorfs::format::Component` (`component = "unet"`),
    /// reading Diffusers JSON `config` when present and falling back to exact tensor shapes.
    pub fn from_component(component: &Component) -> Result<Self> {
        let mut cfg = Self::base_1_0();
        let json: serde_json::Value =
            serde_json::from_slice(&tensorfs::format::config_json(&component.config))
                .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));

        let mut max_tb_down1: Option<usize> = None;
        let mut max_tb_down2: Option<usize> = None;
        let mut max_tb_mid: Option<usize> = None;

        for t in &component.tensors {
            if t.key == "conv_in.weight" && t.shape.len() == 4 {
                cfg.block_out_channels[0] = t.shape[0];
                cfg.in_channels = t.shape[1];
            } else if t.key == "conv_out.weight" && t.shape.len() == 4 {
                cfg.out_channels = t.shape[0];
            } else if t.key == "down_blocks.1.resnets.0.conv1.weight" && t.shape.len() == 4 {
                cfg.block_out_channels[1] = t.shape[0];
            } else if t.key == "down_blocks.2.resnets.0.conv1.weight" && t.shape.len() == 4 {
                cfg.block_out_channels[2] = t.shape[0];
            } else if t.key == "time_embedding.linear_1.weight" && t.shape.len() == 2 {
                cfg.time_embed_dim = t.shape[0];
            } else if t.key == "add_embedding.linear_1.weight" && t.shape.len() == 2 {
                cfg.add_embed_in_dim = t.shape[1];
            } else if t.key == "down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.weight"
                && t.shape.len() == 2
            {
                cfg.cross_attention_dim = t.shape[1];
            }

            if let Some(rest) =
                t.key.strip_prefix("down_blocks.1.attentions.0.transformer_blocks.")
                && let Some((idx_s, _)) = rest.split_once('.')
                && let Ok(idx) = idx_s.parse::<usize>()
            {
                max_tb_down1 = Some(max_tb_down1.map_or(idx, |m| m.max(idx)));
            } else if let Some(rest) =
                t.key.strip_prefix("down_blocks.2.attentions.0.transformer_blocks.")
                && let Some((idx_s, _)) = rest.split_once('.')
                && let Ok(idx) = idx_s.parse::<usize>()
            {
                max_tb_down2 = Some(max_tb_down2.map_or(idx, |m| m.max(idx)));
            } else if let Some(rest) =
                t.key.strip_prefix("mid_block.attentions.0.transformer_blocks.")
                && let Some((idx_s, _)) = rest.split_once('.')
                && let Ok(idx) = idx_s.parse::<usize>()
            {
                max_tb_mid = Some(max_tb_mid.map_or(idx, |m| m.max(idx)));
            }
        }

        if let Some(m) = max_tb_down1 {
            cfg.transformer_layers_per_block[1] = m + 1;
        }
        if let Some(m) = max_tb_down2 {
            cfg.transformer_layers_per_block[2] = m + 1;
        }
        if let Some(m) = max_tb_mid {
            cfg.mid_block_transformer_layers = m + 1;
        }

        if let Some(v) = json.get("in_channels").and_then(serde_json::Value::as_u64) {
            cfg.in_channels = v;
        }
        if let Some(v) = json.get("out_channels").and_then(serde_json::Value::as_u64) {
            cfg.out_channels = v;
        }
        if let Some(v) = json
            .get("cross_attention_dim")
            .and_then(serde_json::Value::as_u64)
        {
            cfg.cross_attention_dim = v;
        }
        if let Some(v) = json
            .get("addition_time_embed_dim")
            .and_then(serde_json::Value::as_u64)
        {
            cfg.addition_time_embed_dim = v as usize;
        }
        if let Some(v) = json
            .get("layers_per_block")
            .and_then(serde_json::Value::as_u64)
        {
            cfg.layers_per_block = v as usize;
        }
        if let Some(v) = json
            .get("norm_num_groups")
            .and_then(serde_json::Value::as_u64)
        {
            cfg.norm_num_groups = v as usize;
        }
        if let Some(arr) = json
            .get("block_out_channels")
            .and_then(serde_json::Value::as_array)
            && arr.len() == 3
        {
            let vals: Vec<u64> = arr.iter().filter_map(serde_json::Value::as_u64).collect();
            if vals.len() == 3 {
                cfg.block_out_channels = [vals[0], vals[1], vals[2]];
            }
        }
        if let Some(arr) = json
            .get("transformer_layers_per_block")
            .and_then(serde_json::Value::as_array)
            && arr.len() == 3
        {
            let vals: Vec<usize> = arr
                .iter()
                .filter_map(serde_json::Value::as_u64)
                .map(|v| v as usize)
                .collect();
            if vals.len() == 3 {
                // Note: Diffusers SDXL config stores `[1, 2, 10]` while `down_blocks.0` is DownBlock2D (no attn).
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

    /// Number of attention heads for channel width `channels` (`10` at 640, `20` at 1280).
    #[inline]
    pub fn num_heads_for(&self, channels: u64) -> usize {
        (channels / self.head_dim) as usize
    }

    /// Total number of strictly sequential streamed `varena` stage regions (`13` for SDXL Base 1.0).
    #[inline]
    pub fn num_streamed_stages(&self) -> usize {
        13
    }
}

/// Quick structural check identifying an SDXL `UNet2DConditionModel` component even if
/// `ClassRef` metadata is omitted.
pub fn looks_like_sdxl_unet(component: &Component) -> bool {
    let has_add_emb = component
        .tensors
        .iter()
        .any(|t| t.key == "add_embedding.linear_1.weight");
    let has_down2_tb9 = component
        .tensors
        .iter()
        .any(|t| t.key == "down_blocks.2.attentions.0.transformer_blocks.9.attn2.to_k.weight");
    let has_conv_in = component
        .tensors
        .iter()
        .any(|t| t.key == "conv_in.weight" && t.shape.len() == 4);
    has_add_emb && has_down2_tb9 && has_conv_in
}

/// One sequential `varena` execution stage in the SDXL UNet (`0..13`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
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
    /// Ordered forward execution list of all 13 streamed stages.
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

/// Verified `varena` streaming plan for a target GPU VRAM tier (6, 8, 24, 32, 141, 180 GiB).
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

/// Complete SDXL `UNet2DConditionModel` architecture implementation (1,680 tensors, 14 `varena` regions).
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

    fn pinned_expected(&self) -> Vec<ExpectedTensor> {
        let c0 = self.config.block_out_channels[0];
        let te = self.config.time_embed_dim;
        let add_in = self.config.add_embed_in_dim;
        vec![
            exp_t("conv_in.weight", vec![c0, self.config.in_channels, 3, 3], false),
            exp_t("conv_in.bias", vec![c0], false),
            exp_t("time_embedding.linear_1.weight", vec![te, c0], false),
            exp_t("time_embedding.linear_1.bias", vec![te], false),
            exp_t("time_embedding.linear_2.weight", vec![te, te], false),
            exp_t("time_embedding.linear_2.bias", vec![te], false),
            exp_t("add_embedding.linear_1.weight", vec![te, add_in], false),
            exp_t("add_embedding.linear_1.bias", vec![te], false),
            exp_t("add_embedding.linear_2.weight", vec![te, te], false),
            exp_t("add_embedding.linear_2.bias", vec![te], false),
            exp_t("conv_norm_out.weight", vec![c0], false),
            exp_t("conv_norm_out.bias", vec![c0], false),
            exp_t("conv_out.weight", vec![self.config.out_channels, c0, 3, 3], false),
            exp_t("conv_out.bias", vec![self.config.out_channels], false),
        ]
    }

    /// Exact expected tensors belonging to sequential stage `stage`.
    pub fn stage_expected(&self, stage: SdxlStageKind) -> Vec<ExpectedTensor> {
        let [c0, c1, c2] = self.config.block_out_channels;
        let te = self.config.time_embed_dim;
        let cross = self.config.cross_attention_dim;
        let l1 = self.config.transformer_layers_per_block[1];
        let l2 = self.config.transformer_layers_per_block[2];
        let lmid = self.config.mid_block_transformer_layers;

        let mut out = Vec::new();
        match stage {
            SdxlStageKind::Down0Conv => {
                push_unet_resnet(&mut out, "down_blocks.0.resnets.0", c0, c0, te);
                push_unet_resnet(&mut out, "down_blocks.0.resnets.1", c0, c0, te);
                push_conv2d(&mut out, "down_blocks.0.downsamplers.0.conv", c0, c0, 3);
            }
            SdxlStageKind::Down1Stage0 => {
                push_unet_resnet(&mut out, "down_blocks.1.resnets.0", c0, c1, te);
                push_unet_transformer(&mut out, "down_blocks.1.attentions.0", c1, cross, l1);
            }
            SdxlStageKind::Down1Stage1 => {
                push_unet_resnet(&mut out, "down_blocks.1.resnets.1", c1, c1, te);
                push_unet_transformer(&mut out, "down_blocks.1.attentions.1", c1, cross, l1);
                push_conv2d(&mut out, "down_blocks.1.downsamplers.0.conv", c1, c1, 3);
            }
            SdxlStageKind::Down2Stage0 => {
                push_unet_resnet(&mut out, "down_blocks.2.resnets.0", c1, c2, te);
                push_unet_transformer(&mut out, "down_blocks.2.attentions.0", c2, cross, l2);
            }
            SdxlStageKind::Down2Stage1 => {
                push_unet_resnet(&mut out, "down_blocks.2.resnets.1", c2, c2, te);
                push_unet_transformer(&mut out, "down_blocks.2.attentions.1", c2, cross, l2);
            }
            SdxlStageKind::MidBlock => {
                push_unet_resnet(&mut out, "mid_block.resnets.0", c2, c2, te);
                push_unet_transformer(&mut out, "mid_block.attentions.0", c2, cross, lmid);
                push_unet_resnet(&mut out, "mid_block.resnets.1", c2, c2, te);
            }
            SdxlStageKind::Up0Stage0 => {
                push_unet_resnet(&mut out, "up_blocks.0.resnets.0", c2 + c2, c2, te);
                push_unet_transformer(&mut out, "up_blocks.0.attentions.0", c2, cross, l2);
            }
            SdxlStageKind::Up0Stage1 => {
                push_unet_resnet(&mut out, "up_blocks.0.resnets.1", c2 + c2, c2, te);
                push_unet_transformer(&mut out, "up_blocks.0.attentions.1", c2, cross, l2);
            }
            SdxlStageKind::Up0Stage2 => {
                push_unet_resnet(&mut out, "up_blocks.0.resnets.2", c2 + c1, c2, te);
                push_unet_transformer(&mut out, "up_blocks.0.attentions.2", c2, cross, l2);
                push_conv2d(&mut out, "up_blocks.0.upsamplers.0.conv", c2, c2, 3);
            }
            SdxlStageKind::Up1Stage0 => {
                push_unet_resnet(&mut out, "up_blocks.1.resnets.0", c2 + c1, c1, te);
                push_unet_transformer(&mut out, "up_blocks.1.attentions.0", c1, cross, l1);
            }
            SdxlStageKind::Up1Stage1 => {
                push_unet_resnet(&mut out, "up_blocks.1.resnets.1", c1 + c1, c1, te);
                push_unet_transformer(&mut out, "up_blocks.1.attentions.1", c1, cross, l1);
            }
            SdxlStageKind::Up1Stage2 => {
                push_unet_resnet(&mut out, "up_blocks.1.resnets.2", c1 + c0, c1, te);
                push_unet_transformer(&mut out, "up_blocks.1.attentions.2", c1, cross, l1);
                push_conv2d(&mut out, "up_blocks.1.upsamplers.0.conv", c1, c1, 3);
            }
            SdxlStageKind::Up2Conv => {
                push_unet_resnet(&mut out, "up_blocks.2.resnets.0", c1 + c0, c0, te);
                push_unet_resnet(&mut out, "up_blocks.2.resnets.1", c0 + c0, c0, te);
                push_unet_resnet(&mut out, "up_blocks.2.resnets.2", c0 + c0, c0, te);
            }
        }
        out
    }

    /// Estimate peak UNet working activation + skip stack + strip-tiled Conv2d scratch bytes
    /// for `(width, height, batch)` in BF16.
    pub fn estimate_activation_bytes_for(&self, width: u32, height: u32, batch: u32) -> u64 {
        let b = u64::from(batch.max(1));
        let h0 = u64::from((height / SDXL_LATENT_SCALE).max(1));
        let w0 = u64::from((width / SDXL_LATENT_SCALE).max(1));
        let h1 = (h0 / 2).max(1);
        let w1 = (w0 / 2).max(1);
        let h2 = (h1 / 2).max(1);
        let w2 = (w1 / 2).max(1);
        let [c0, c1, c2] = self.config.block_out_channels;

        // 9 skip connection buffers in BF16 (2 B/elem).
        let skips = b
            * (3 * c0 * h0 * w0 + c0 * h1 * w1 + 2 * c1 * h1 * w1 + c1 * h2 * w2 + 2 * c2 * h2 * w2)
            * 2;
        // 3 reusable spatial ping-pong buffers (`cur`, `h1`, `h2`) sized to max concat width.
        let max_spatial = ((c1 + c0) * h0 * w0)
            .max((c2 + c1) * h1 * w1)
            .max((c2 + c2) * h2 * w2);
        let spatial_work = 3 * b * max_spatial * 2;
        // Transformer scratch (`attn_x`, `norm`, `q/k/v/out` + GEGLU `ff_proj [2*4C]` + `ff_act [4C]`).
        let max_attn_hidden = (c1 * h1 * w1).max(c2 * h2 * w2);
        let attn_work = b * max_attn_hidden * (6 + 12) * 2;
        // Strip-tiled Conv2d im2col (32 MiB) + conv_out (32 MiB) + cuBLASLt ws (32 MiB) + margin.
        let fixed_ws = 128 * 1024 * 1024_u64;
        skips + spatial_work + attn_work + fixed_ws
    }

    /// Build and verify a multi-step `varena` streaming schedule for a target GPU VRAM tier
    /// (`6.0`, `8.0`, `24.0`, `32.0`, `141.0`, `180.0` GiB, etc.).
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
        let geom = DenoiseGeometry {
            width,
            height,
            frames: 1,
            batch,
            text_tokens: SDXL_DEFAULT_TEXT_TOKENS,
            reference_tokens: 0,
        };
        let resolved = CheckpointResolver::synthetic_bf16(self)
            .map_err(|e| SdxlError::Weights(e.to_string()))?;
        let activation_bytes = self.estimate_activation_bytes(&geom);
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
        let max_stage_bytes = resolved
            .blocks
            .iter()
            .map(|b| b.aligned_bytes)
            .max()
            .unwrap_or(0);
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
    fn family(&self) -> ModelFamily {
        ModelFamily::Sdxl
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
        let mut all = self.pinned_expected();
        for stage in SdxlStageKind::ALL {
            all.extend(self.stage_expected(stage));
        }
        all
    }

    fn block_groups(&self) -> Vec<BlockGroupSpec> {
        let mut groups = Vec::with_capacity(1 + SdxlStageKind::ALL.len());
        groups.push(BlockGroupSpec {
            name: "pinned_shared".into(),
            kind: BlockGroupKind::PinnedShared,
            tensor_keys: self.pinned_expected().into_iter().map(|t| t.key).collect(),
        });
        for stage in SdxlStageKind::ALL {
            groups.push(BlockGroupSpec {
                name: stage.name().into(),
                kind: BlockGroupKind::StreamedBlock,
                tensor_keys: self
                    .stage_expected(stage)
                    .into_iter()
                    .map(|t| t.key)
                    .collect(),
            });
        }
        groups
    }

    fn estimate_activation_bytes(&self, geom: &DenoiseGeometry) -> u64 {
        self.estimate_activation_bytes_for(geom.width, geom.height, geom.batch)
    }

    fn default_schedule(&self, _geom: &DenoiseGeometry, steps: usize, _turbo: bool) -> Vec<f64> {
        build_sdxl_schedule(&SdxlSchedulerConfig::sdxl_base(), steps).timesteps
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

        let mut ops = Vec::new();
        let heads = channels / (self.config.head_dim as usize);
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

fn exp_t(key: &str, shape: Vec<u64>, quantizable: bool) -> ExpectedTensor {
    ExpectedTensor {
        key: key.to_owned(),
        shape,
        quantizable,
        optional: false,
    }
}

fn push_conv2d(out: &mut Vec<ExpectedTensor>, prefix: &str, in_c: u64, out_c: u64, k: u64) {
    out.push(exp_t(&format!("{prefix}.weight"), vec![out_c, in_c, k, k], false));
    out.push(exp_t(&format!("{prefix}.bias"), vec![out_c], false));
}

fn push_unet_resnet(
    out: &mut Vec<ExpectedTensor>,
    prefix: &str,
    in_c: u64,
    out_c: u64,
    time_embed_dim: u64,
) {
    out.push(exp_t(&format!("{prefix}.norm1.weight"), vec![in_c], false));
    out.push(exp_t(&format!("{prefix}.norm1.bias"), vec![in_c], false));
    push_conv2d(out, &format!("{prefix}.conv1"), in_c, out_c, 3);
    out.push(exp_t(
        &format!("{prefix}.time_emb_proj.weight"),
        vec![out_c, time_embed_dim],
        true,
    ));
    out.push(exp_t(&format!("{prefix}.time_emb_proj.bias"), vec![out_c], false));
    out.push(exp_t(&format!("{prefix}.norm2.weight"), vec![out_c], false));
    out.push(exp_t(&format!("{prefix}.norm2.bias"), vec![out_c], false));
    push_conv2d(out, &format!("{prefix}.conv2"), out_c, out_c, 3);
    if in_c != out_c {
        push_conv2d(out, &format!("{prefix}.conv_shortcut"), in_c, out_c, 1);
    }
}

fn push_unet_transformer(
    out: &mut Vec<ExpectedTensor>,
    prefix: &str,
    channels: u64,
    cross_dim: u64,
    num_layers: usize,
) {
    out.push(exp_t(&format!("{prefix}.norm.weight"), vec![channels], false));
    out.push(exp_t(&format!("{prefix}.norm.bias"), vec![channels], false));
    out.push(exp_t(
        &format!("{prefix}.proj_in.weight"),
        vec![channels, channels],
        true,
    ));
    out.push(exp_t(&format!("{prefix}.proj_in.bias"), vec![channels], false));
    out.push(exp_t(
        &format!("{prefix}.proj_out.weight"),
        vec![channels, channels],
        true,
    ));
    out.push(exp_t(&format!("{prefix}.proj_out.bias"), vec![channels], false));

    let ff_inner = channels * 4;
    for tb in 0..num_layers {
        let p = format!("{prefix}.transformer_blocks.{tb}");
        out.push(exp_t(&format!("{p}.norm1.weight"), vec![channels], false));
        out.push(exp_t(&format!("{p}.norm1.bias"), vec![channels], false));
        out.push(exp_t(&format!("{p}.attn1.to_q.weight"), vec![channels, channels], true));
        out.push(exp_t(&format!("{p}.attn1.to_k.weight"), vec![channels, channels], true));
        out.push(exp_t(&format!("{p}.attn1.to_v.weight"), vec![channels, channels], true));
        out.push(exp_t(
            &format!("{p}.attn1.to_out.0.weight"),
            vec![channels, channels],
            true,
        ));
        out.push(exp_t(&format!("{p}.attn1.to_out.0.bias"), vec![channels], false));

        out.push(exp_t(&format!("{p}.norm2.weight"), vec![channels], false));
        out.push(exp_t(&format!("{p}.norm2.bias"), vec![channels], false));
        out.push(exp_t(&format!("{p}.attn2.to_q.weight"), vec![channels, channels], true));
        out.push(exp_t(&format!("{p}.attn2.to_k.weight"), vec![channels, cross_dim], true));
        out.push(exp_t(&format!("{p}.attn2.to_v.weight"), vec![channels, cross_dim], true));
        out.push(exp_t(
            &format!("{p}.attn2.to_out.0.weight"),
            vec![channels, channels],
            true,
        ));
        out.push(exp_t(&format!("{p}.attn2.to_out.0.bias"), vec![channels], false));

        out.push(exp_t(&format!("{p}.norm3.weight"), vec![channels], false));
        out.push(exp_t(&format!("{p}.norm3.bias"), vec![channels], false));
        out.push(exp_t(
            &format!("{p}.ff.net.0.proj.weight"),
            vec![2 * ff_inner, channels],
            true,
        ));
        out.push(exp_t(&format!("{p}.ff.net.0.proj.bias"), vec![2 * ff_inner], false));
        out.push(exp_t(&format!("{p}.ff.net.2.weight"), vec![channels, ff_inner], true));
        out.push(exp_t(&format!("{p}.ff.net.2.bias"), vec![channels], false));
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::io::Read;

    use strassen::graph::ResidencyMode;
    use flate2::read::ZlibDecoder;
    use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Location, Tensor};

    use super::*;
    use crate::png::{
        convert_bytes_to_bf16, encode_png_rgb, encode_ppm_rgb, f16_bits_to_f32, f32_chw_to_rgb_u8,
    };
    use crate::scheduler::{
        PredictionType, SdxlSchedulerConfig, TimestepSpacing, build_sdxl_schedule,
        euler_discrete_step_f32, scale_model_input_factor, sdxl_added_time_embeds_f32,
        sdxl_cfg_blend, sdxl_pack_add_embedding_input_bf16, sdxl_time_ids,
    };
    use crate::vae::{VaeConfig, VaeDecoderModel, VaeVariant};

    fn load_family_keys(family: &str, component: &str) -> BTreeMap<String, Vec<u64>> {
        let path = format!(
            "{}/../../tensorfs/families/{family}.json",
            env!("CARGO_MANIFEST_DIR")
        );
        let raw = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read {path}: {e}"));
        let spec: serde_json::Value = serde_json::from_str(&raw).unwrap();
        let keys = spec["components"][component]["keys"]
            .as_array()
            .expect("component keys array");
        let mut map = BTreeMap::new();
        for item in keys {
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
                "duplicate expected key: {}",
                t.key
            );
        }
        assert_eq!(rust_map.len(), spec_map.len());
        for (k, shape) in &spec_map {
            assert_eq!(
                rust_map.get(k),
                Some(shape),
                "UNet tensor mismatch for key {k}"
            );
        }

        // Verify all 14 block_groups partition all 1,680 keys with zero duplicates/omissions.
        let groups = model.block_groups();
        assert_eq!(groups.len(), 14);
        let mut grouped_keys = BTreeMap::new();
        for g in &groups {
            for k in &g.tensor_keys {
                assert!(
                    grouped_keys.insert(k.clone(), g.name.clone()).is_none(),
                    "key {k} assigned to multiple block groups"
                );
            }
        }
        assert_eq!(grouped_keys.len(), 1680);
    }

    #[test]
    fn sdxl_and_flux2_vae_decoder_tensors_biject_100_percent_with_tensorfs_family_specs() {
        // 1. SDXL AutoencoderKL decoder (140 decoder+shared tensors)
        let sdxl_vae_all = load_family_keys("sdxl", "vae");
        let sdxl_dec_spec: BTreeMap<String, Vec<u64>> = sdxl_vae_all
            .into_iter()
            .filter(|(k, _)| !k.starts_with("encoder.") && !k.starts_with("quant_conv."))
            .collect();
        assert_eq!(sdxl_dec_spec.len(), 140);

        let sdxl_vae = VaeDecoderModel::sdxl();
        let sdxl_exp = sdxl_vae.expected_tensors();
        assert_eq!(sdxl_exp.len(), 140);
        let sdxl_map: BTreeMap<String, Vec<u64>> =
            sdxl_exp.into_iter().map(|t| (t.key, t.shape)).collect();
        assert_eq!(sdxl_map, sdxl_dec_spec);

        // 2. FLUX.2 AutoencoderKLFlux2 decoder (143 decoder+shared tensors)
        let flux2_vae_all = load_family_keys("flux-2", "vae");
        let flux2_dec_spec: BTreeMap<String, Vec<u64>> = flux2_vae_all
            .into_iter()
            .filter(|(k, _)| !k.starts_with("encoder.") && !k.starts_with("quant_conv."))
            .collect();
        assert_eq!(flux2_dec_spec.len(), 143);

        let flux2_vae = VaeDecoderModel::flux2();
        let flux2_exp = flux2_vae.expected_tensors();
        assert_eq!(flux2_exp.len(), 143);
        let flux2_map: BTreeMap<String, Vec<u64>> =
            flux2_exp.into_iter().map(|t| (t.key, t.shape)).collect();
        assert_eq!(flux2_map, flux2_dec_spec);
    }

    #[test]
    fn from_component_infers_sdxl_unet_and_both_vae_configs() {
        let make_comp = |class: &str, map: BTreeMap<String, Vec<u64>>| -> Component {
            let tensors = map
                .into_iter()
                .map(|(key, shape)| {
                    let len = Dtype::BF16.byte_len(&shape).unwrap_or(0);
                    Tensor {
                        key,
                        dtype: Dtype::BF16,
                        shape,
                        body: Body::Data(Location {
                            chunk: 0,
                            offset: 0,
                            length: len,
                        }),
                    }
                })
                .collect();
            Component {
                name: "comp".into(),
                class: ClassRef::new("diffusers", "0.36.0", class),
                config: Config::new(),
                tensors,
                assets: BTreeMap::new(),
                config_file: None,
            }
        };

        let unet_comp = make_comp("UNet2DConditionModel", load_family_keys("sdxl", "unet"));
        assert!(looks_like_sdxl_unet(&unet_comp));
        let unet_cfg = SdxlConfig::from_component(&unet_comp).unwrap();
        assert_eq!(unet_cfg, SdxlConfig::base_1_0());

        let sdxl_vae_comp = make_comp("AutoencoderKL", load_family_keys("sdxl", "vae"));
        let sdxl_vae_cfg = VaeConfig::from_component(&sdxl_vae_comp).unwrap();
        assert_eq!(sdxl_vae_cfg.variant, VaeVariant::Sdxl);
        assert_eq!(sdxl_vae_cfg.latent_channels, 4);
        assert!(!sdxl_vae_cfg.has_batch_norm);

        let flux2_vae_comp = make_comp("AutoencoderKLFlux2", load_family_keys("flux-2", "vae"));
        let flux2_vae_cfg = VaeConfig::from_component(&flux2_vae_comp).unwrap();
        assert_eq!(flux2_vae_cfg.variant, VaeVariant::Flux2);
        assert_eq!(flux2_vae_cfg.latent_channels, 32);
        assert!(flux2_vae_cfg.has_batch_norm);
    }

    #[test]
    fn varena_block_decomposition_verified_across_6g_to_180g_gpus() {
        let model = SdxlModel::base_1_0();

        // 6 GiB consumer GPU (`sdxl-6g`) with CFG batch=2 at 1024x1024 -> DoubleBufferedStreaming!
        // Tight 4.5 GiB streaming test ensures double-buffered eviction & overlap works cleanly too.
        for vram_gib in [4.5_f64, 6.0, 8.0, 24.0, 32.0, 141.0, 180.0] {
            let plan = model
                .plan_for_vram_gib(vram_gib, 1024, 1024, 2, 20, QuantLane::Bf16)
                .unwrap_or_else(|e| panic!("plan failed for {vram_gib} GiB: {e}"));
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
        // Standard 20-step schedule.
        let sched = build_sdxl_schedule(&SdxlSchedulerConfig::sdxl_base(), 20);
        assert_eq!(sched.timesteps.len(), 20);
        assert_eq!(sched.sigmas.len(), 21);
        assert_eq!(*sched.sigmas.last().unwrap(), 0.0);
        for w in sched.sigmas.windows(2) {
            assert!(w[0] > w[1], "sigmas must strictly decrease: {} -> {}", w[0], w[1]);
        }
        assert!(sched.init_noise_sigma > 10.0 && sched.init_noise_sigma < 16.0);

        // Karras 20-step schedule.
        let karras = build_sdxl_schedule(&SdxlSchedulerConfig::sdxl_karras(), 20);
        assert_eq!(karras.timesteps.len(), 20);
        assert_eq!(karras.sigmas.len(), 21);
        assert_eq!(*karras.sigmas.last().unwrap(), 0.0);
        for w in karras.sigmas.windows(2) {
            assert!(w[0] > w[1]);
        }

        // Trailing spacing starts at 999.
        let trailing = build_sdxl_schedule(
            &SdxlSchedulerConfig {
                timestep_spacing: TimestepSpacing::Trailing,
                ..SdxlSchedulerConfig::sdxl_base()
            },
            20,
        );
        assert!((trailing.timesteps[0] - 999.0).abs() < 1e-6);

        // Exact epsilon Euler reconstruction: x_t = x0 + sigma * eps -> constant eps recovers x0.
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
            assert!((x[i] - x0[i]).abs() < 1e-4, "Euler drift at {i}: {} vs {}", x[i], x0[i]);
        }

        // CFG 7.0 blend.
        let mut blended = [0.0_f32; 2];
        sdxl_cfg_blend(&[1.0, -2.0], &[2.0, 0.0], 7.0, &mut blended);
        assert_eq!(blended, [8.0, 12.0]);

        // Micro-conditioning time_ids -> 6 * 256 = 1536, packed with 1280 pooled -> 2816 BF16 (5632 B).
        let tids = sdxl_time_ids(1024, 1024);
        assert_eq!(tids, [1024.0, 1024.0, 0.0, 0.0, 1024.0, 1024.0]);
        let added = sdxl_added_time_embeds_f32(tids, 256);
        assert_eq!(added.len(), 1536);
        assert!(added.iter().all(|v| v.is_finite()));
        let pooled = vec![0.1_f32; 1280];
        let packed = sdxl_pack_add_embedding_input_bf16(&pooled, tids, 256);
        assert_eq!(packed.len(), 2816 * 2);
    }

    #[test]
    fn pure_rust_png_ppm_and_fp16_conversion_round_trip() {
        // Test exact f16 -> f32 -> bf16 conversion.
        assert_eq!(f16_bits_to_f32(0x3c00), 1.0);
        assert_eq!(f16_bits_to_f32(0xbc00), -1.0);
        assert_eq!(f16_bits_to_f32(0x0000), 0.0);
        assert!((f16_bits_to_f32(0x3800) - 0.5).abs() < 1e-6);
        let f16_raw: Vec<u8> = [0x3c00u16, 0xbc00u16]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        let bf16 = convert_bytes_to_bf16("F16", &f16_raw).unwrap();
        assert_eq!(bf16.len(), 4);

        // Test CHW float -> RGB u8 + NaN integrity check.
        let chw = vec![
            -1.0_f32, 1.0, 0.0, f32::NAN, // R
            0.0, -1.0, 1.0, 0.0,          // G
            1.0, 0.0, -1.0, 0.5,          // B
        ];
        let (rgb, stats) = f32_chw_to_rgb_u8(&chw, 2, 2).unwrap();
        assert_eq!(stats.non_finite, 1);
        assert_eq!(&rgb[0..3], &[0, 128, 255]);
        assert_eq!(&rgb[3..6], &[255, 0, 128]);
        assert_eq!(&rgb[9..12], &[0, 128, 191]);

        // Encode PNG & verify signature, IHDR, zlib IDAT decompression, and IEND.
        let png = encode_png_rgb(&rgb, 2, 2).unwrap();
        assert_eq!(&png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert_eq!(&png[12..16], b"IHDR");
        // Find IDAT chunk (starts after 8 sig + 25 IHDR = offset 33).
        let idat_len = u32::from_be_bytes([png[33], png[34], png[35], png[36]]) as usize;
        assert_eq!(&png[37..41], b"IDAT");
        let idat_data = &png[41..41 + idat_len];
        let mut decoder = ZlibDecoder::new(idat_data);
        let mut scanlines = Vec::new();
        decoder.read_to_end(&mut scanlines).unwrap();
        assert_eq!(scanlines.len(), 2 * (1 + 2 * 3));
        assert_eq!(scanlines[0], 0);
        assert_eq!(&scanlines[1..7], &rgb[0..6]);
        assert_eq!(scanlines[7], 0);
        assert_eq!(&scanlines[8..14], &rgb[6..12]);
        let iend_off = 41 + idat_len + 4;
        assert_eq!(&png[iend_off + 4..iend_off + 8], b"IEND");

        // Encode PPM.
        let ppm = encode_ppm_rgb(&rgb, 2, 2).unwrap();
        assert!(ppm.starts_with(b"P6\n2 2\n255\n"));
        assert_eq!(ppm.len(), "P6\n2 2\n255\n".len() + 12);
    }
}
