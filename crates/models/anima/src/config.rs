//! Anima Base 1.0 configuration, bijective 567+118 manifests, `DitArchitecture`,
//! checkpoint detection, and quantization lane rules (`crates/models/anima`).

use strassen_components::vae::qwen_image::{
    QWEN_IMAGE_RGB_EXPECTED_VAE_TENSORS, QwenImage21VaeConfig,
};
use serde::{Deserialize, Serialize};
use strassen::internal::graph::BlockGraphSpec;
use strassen::internal::kernels::{BlockKernelOp, QuantLane};
use strassen::internal::models::{
    BlockGroupKind, BlockGroupSpec, DenoiseGeometry, DitArchitecture, ExpectedTensor,
};
use strassen::plan::{DevicePrepPlan, DryRunTape, DynamicBound, OfflineUnknownResolver, TapeOp};
use strassen::tensor::DType;
use strassen::{Error, Result};
use strassen_components::manifest::ComponentInspector;
use strassen_media::aspect::{AspectGridSpec, BINARY_MEGAPIXEL, parse_aspect_pair};
use tensorfs::format::Component;

/// Primary denoiser component name in `cozytensors/1` checkpoints.
pub const ANIMA_TRANSFORMER_COMPONENT: &str = "transformer";
/// LLM adapter component name in `cozytensors/1` checkpoints.
pub const ANIMA_CONDITIONER_COMPONENT: &str = "text_conditioner";

/// Pixels per spatial DiT patch (`8×` VAE downsample × `2×2` patchify).
pub const ANIMA_PATCH_PX: u32 = 16;
/// Native canvas grid alignment in pixels (`32`-px grid).
pub const ANIMA_SIZE_GRID: u32 = 32;
/// Native resolution bounds (megapixels and axis side cap matching Cosmos RoPE `max_size = [128, 240, 240]`,
/// i.e. `240 * 16 = 3840` px per spatial axis; Owner decision 2026-12-18: default `4.0` MP).
pub const ANIMA_MIN_MEGAPIXELS: f64 = 1.0;
pub const ANIMA_MAX_MEGAPIXELS: f64 = strassen_media::aspect::DEFAULT_IMAGE_MEGAPIXELS;
pub const ANIMA_DEFAULT_MEGAPIXELS: f64 = strassen_media::aspect::DEFAULT_IMAGE_MEGAPIXELS;
pub const ANIMA_MAX_SIDE: u32 = 3840;

/// Default sampling parameters matching `packages/anima/anima/__init__.py`.
pub const ANIMA_DEFAULT_STEPS: usize = 30;
pub const ANIMA_MIN_STEPS: usize = 8;
pub const ANIMA_MAX_STEPS: usize = 50;
pub const ANIMA_DEFAULT_GUIDANCE: f32 = 4.5;
pub const ANIMA_MIN_GUIDANCE: f32 = 1.0;
pub const ANIMA_MAX_GUIDANCE: f32 = 10.0;
pub const ANIMA_DEFAULT_CFG_INTERVAL_START: f64 = 0.15;
pub const ANIMA_DEFAULT_CFG_INTERVAL_STOP: f64 = 0.70;
pub const ANIMA_DEFAULT_STRENGTH: f64 = 0.9;

/// Flow-matching Euler scheduler constants (`configs/scheduler.json`).
pub const ANIMA_SCHEDULER_SHIFT: f64 = 3.0;
pub const ANIMA_NUM_TRAIN_TIMESTEPS: f64 = 1000.0;

/// Rectified-flow feathered inpainting constants (`packages/anima/anima/__init__.py` & `model.py`).
pub const ANIMA_INPAINT_GROW_PX: usize = 16;
pub const ANIMA_INPAINT_FADE_PX: usize = 8;
pub const ANIMA_INPAINT_FREED_SIGMA: f32 = 0.5;

/// Official Anima Base 1.0 model card negative prompt (`packages/anima/anima/__init__.py::CARD_NEGATIVE`).
pub const ANIMA_CARD_NEGATIVE: &str = "worst quality, low quality, score_1, score_2, score_3, \
    artist name, blurry, jpeg artifacts, chromatic aberration";

/// Text encoder & conditioner sequence-length constants.
pub const ANIMA_MAX_TEXT_TOKENS: usize = 512;
pub const ANIMA_MIN_CONDITIONER_SEQ_LEN: usize = 512;

/// Exact canonical tensor counts verified against `crates/tensorfs/families/anima.json`.
pub const ANIMA_DIT_EXPECTED_TENSORS: usize = 567;
pub const ANIMA_CONDITIONER_EXPECTED_TENSORS: usize = 118;
pub const ANIMA_VAE_EXPECTED_TENSORS: usize = QWEN_IMAGE_RGB_EXPECTED_VAE_TENSORS;

/// Canonical 194-tensor lone-frame RGB `AutoencoderKLQwenImage` config reused by Anima.
pub fn anima_vae_config() -> QwenImage21VaeConfig {
    QwenImage21VaeConfig::qwen_image_rgb()
}

/// Exact structural hyperparameters of `CosmosTransformer3DModel` (Anima Base 1.0).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnimaConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub num_attention_heads: usize,
    pub attention_head_dim: usize,
    pub num_layers: usize,
    pub mlp_ratio: f32,
    pub text_embed_dim: usize,
    pub adaln_lora_dim: usize,
    pub max_size: [usize; 3],
    pub patch_size: [usize; 3],
    pub rope_scale: [f64; 3],
    pub concat_padding_mask: bool,
    pub qk_norm_eps: f32,
    pub layer_norm_eps: f32,
}

impl Default for AnimaConfig {
    fn default() -> Self {
        Self::canonical()
    }
}

impl AnimaConfig {
    /// Canonical Anima Base 1.0 (`CosmosTransformer3DModel`, 567 tensors).
    pub fn canonical() -> Self {
        Self {
            in_channels: 16,
            out_channels: 16,
            num_attention_heads: 16,
            attention_head_dim: 128,
            num_layers: 28,
            mlp_ratio: 4.0,
            text_embed_dim: 1024,
            adaln_lora_dim: 256,
            max_size: [128, 240, 240],
            patch_size: [1, 2, 2],
            rope_scale: [1.0, 4.0, 4.0],
            concat_padding_mask: true,
            qk_norm_eps: 1e-5,
            layer_norm_eps: 1e-6,
        }
    }

    /// Tiny CPU-fast test configuration exercising the full Cosmos DiT graph (2 blocks, 4 heads × 24 dim).
    pub fn tiny_test() -> Self {
        Self {
            in_channels: 4,
            out_channels: 4,
            num_attention_heads: 4,
            attention_head_dim: 24,
            num_layers: 2,
            mlp_ratio: 2.0,
            text_embed_dim: 32,
            adaln_lora_dim: 16,
            max_size: [8, 32, 32],
            patch_size: [1, 2, 2],
            rope_scale: [1.0, 4.0, 4.0],
            concat_padding_mask: true,
            qk_norm_eps: 1e-5,
            layer_norm_eps: 1e-6,
        }
    }

    /// Model width (`num_attention_heads * attention_head_dim`, `2048` canonical).
    #[inline]
    pub fn hidden_size(&self) -> usize {
        self.num_attention_heads * self.attention_head_dim
    }

    /// Patch embedding input channels (`in_channels + 1` when `concat_padding_mask` is enabled -> `17`).
    #[inline]
    pub fn patch_in_channels(&self) -> usize {
        if self.concat_padding_mask {
            self.in_channels + 1
        } else {
            self.in_channels
        }
    }

    /// Flattened patch input width (`patch_in_channels * p_t * p_h * p_w`, `68` canonical).
    #[inline]
    pub fn patch_in_dim(&self) -> usize {
        self.patch_in_channels() * self.patch_size[0] * self.patch_size[1] * self.patch_size[2]
    }

    /// Flattened patch output width (`out_channels * p_t * p_h * p_w`, `64` canonical).
    #[inline]
    pub fn patch_out_dim(&self) -> usize {
        self.out_channels * self.patch_size[0] * self.patch_size[1] * self.patch_size[2]
    }

    /// Feed-forward hidden dimension (`hidden_size * mlp_ratio`, `8192` canonical).
    #[inline]
    pub fn ff_inner_dim(&self) -> usize {
        ((self.hidden_size() as f64) * f64::from(self.mlp_ratio)).round() as usize
    }

    /// Validate all structural invariants.
    pub fn validate(&self) -> Result<()> {
        if self.num_attention_heads == 0 || self.attention_head_dim == 0 || self.num_layers == 0 {
            return Err(Error::Config(format!(
                "AnimaConfig heads ({}), head_dim ({}), and num_layers ({}) must be non-zero",
                self.num_attention_heads, self.attention_head_dim, self.num_layers
            )));
        }
        if self.attention_head_dim < 6 || !self.attention_head_dim.is_multiple_of(2) {
            return Err(Error::Config(format!(
                "AnimaConfig attention_head_dim ({}) must be even and >= 6 for 3D NTK RoPE",
                self.attention_head_dim
            )));
        }
        let dim_h = (self.attention_head_dim / 6) * 2;
        let dim_w = (self.attention_head_dim / 6) * 2;
        let dim_t = self.attention_head_dim.saturating_sub(dim_h + dim_w);
        if dim_h <= 2 || dim_w <= 2 || dim_t <= 2 || !dim_t.is_multiple_of(2) {
            return Err(Error::Config(format!(
                "AnimaConfig 3D NTK RoPE split ({dim_t}, {dim_h}, {dim_w}) from head_dim {} must have even dims > 2",
                self.attention_head_dim
            )));
        }
        if self.in_channels == 0 || self.out_channels == 0 || self.text_embed_dim == 0 {
            return Err(Error::Config(
                "AnimaConfig channels and text_embed_dim must be non-zero".into(),
            ));
        }
        if self.adaln_lora_dim == 0 {
            return Err(Error::Config(
                "AnimaConfig adaln_lora_dim must be non-zero".into(),
            ));
        }
        if self.patch_size.contains(&0) {
            return Err(Error::Config(format!(
                "AnimaConfig patch_size {:?} must be positive",
                self.patch_size
            )));
        }
        if !self.mlp_ratio.is_finite() || self.mlp_ratio <= 0.0 || self.ff_inner_dim() == 0 {
            return Err(Error::Config(format!(
                "AnimaConfig mlp_ratio ({}) must be finite and positive",
                self.mlp_ratio
            )));
        }
        if self.rope_scale.iter().any(|&s| !s.is_finite() || s <= 0.0) {
            return Err(Error::Config(format!(
                "AnimaConfig rope_scale {:?} must be finite and positive",
                self.rope_scale
            )));
        }
        Ok(())
    }

    /// Infer exact [`AnimaConfig`] from a `cozytensors/1` `transformer` component.
    pub fn from_component(component: &Component) -> Result<Self> {
        let insp = ComponentInspector::new(component);
        let mut cfg = Self::canonical();

        if let Some(v) = insp.get_usize("in_channels") {
            cfg.in_channels = v;
        }
        if let Some(v) = insp.get_usize("out_channels") {
            cfg.out_channels = v;
        }
        if let Some(v) = insp.get_usize("num_attention_heads") {
            cfg.num_attention_heads = v;
        }
        if let Some(v) = insp.get_usize("attention_head_dim") {
            cfg.attention_head_dim = v;
        }
        if let Some(v) = insp.get_usize("num_layers") {
            cfg.num_layers = v;
        }
        if let Some(v) = insp.get_f64("mlp_ratio") {
            cfg.mlp_ratio = v as f32;
        }
        if let Some(v) = insp.get_usize("text_embed_dim") {
            cfg.text_embed_dim = v;
        }
        if let Some(v) = insp.get_usize("adaln_lora_dim") {
            cfg.adaln_lora_dim = v;
        }
        if let Some(v) = insp.get_bool("concat_padding_mask") {
            cfg.concat_padding_mask = v;
        }
        if let Some(arr) = insp.config_json().get("patch_size").and_then(|v| v.as_array())
            && arr.len() == 3
            && let (Some(pt), Some(ph), Some(pw)) = (
                arr[0].as_u64(),
                arr[1].as_u64(),
                arr[2].as_u64(),
            )
        {
            cfg.patch_size = [pt as usize, ph as usize, pw as usize];
        }
        if let Some(arr) = insp.config_json().get("max_size").and_then(|v| v.as_array())
            && arr.len() == 3
            && let (Some(mt), Some(mh), Some(mw)) = (
                arr[0].as_u64(),
                arr[1].as_u64(),
                arr[2].as_u64(),
            )
        {
            cfg.max_size = [mt as usize, mh as usize, mw as usize];
        }
        if let Some(arr) = insp.config_json().get("rope_scale").and_then(|v| v.as_array())
            && arr.len() == 3
            && let (Some(st), Some(sh), Some(sw)) = (
                arr[0].as_f64(),
                arr[1].as_f64(),
                arr[2].as_f64(),
            )
        {
            cfg.rope_scale = [st, sh, sw];
        }

        // Cross-check / infer exact tensor shapes from the checkpoint inventory.
        if let Some(n) = insp.count_indexed_prefix("transformer_blocks.") {
            cfg.num_layers = n;
        }
        if let Some(head_dim) = insp.shape_1d("transformer_blocks.0.attn1.norm_q.weight") {
            cfg.attention_head_dim = head_dim;
        }
        if let Some((dim, _)) = insp.shape_2d("transformer_blocks.0.attn1.to_q.weight")
            && cfg.attention_head_dim > 0
            && dim.is_multiple_of(cfg.attention_head_dim)
        {
            cfg.num_attention_heads = dim / cfg.attention_head_dim;
        }
        if let Some((_, txt_dim)) = insp.shape_2d("transformer_blocks.0.attn2.to_k.weight") {
            cfg.text_embed_dim = txt_dim;
        }
        if let Some((lora_dim, _)) = insp.shape_2d("transformer_blocks.0.norm1.linear_1.weight") {
            cfg.adaln_lora_dim = lora_dim;
        }
        if let Some((ff_inner, dim)) = insp.shape_2d("transformer_blocks.0.ff.net.0.proj.weight")
            && dim > 0
        {
            cfg.mlp_ratio = (ff_inner as f64 / dim as f64) as f32;
        }
        let patch_prod = cfg.patch_size[0] * cfg.patch_size[1] * cfg.patch_size[2];
        if patch_prod > 0 {
            if let Some((out_dim, _)) = insp.shape_2d("proj_out.weight")
                && out_dim.is_multiple_of(patch_prod)
            {
                cfg.out_channels = out_dim / patch_prod;
            }
            if let Some((_, in_dim)) = insp.shape_2d("patch_embed.proj.weight")
                && in_dim.is_multiple_of(patch_prod)
            {
                let total_in_ch = in_dim / patch_prod;
                if total_in_ch == cfg.out_channels + 1 {
                    cfg.in_channels = cfg.out_channels;
                    cfg.concat_padding_mask = true;
                } else if total_in_ch == cfg.out_channels {
                    cfg.in_channels = cfg.out_channels;
                    cfg.concat_padding_mask = false;
                }
            }
        }

        cfg.validate()?;
        Ok(cfg)
    }

    /// Exact bijective expected tensor manifest for `CosmosTransformer3DModel` (`567` canonical tensors).
    pub fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        let d = self.hidden_size() as u64;
        let hd = self.attention_head_dim as u64;
        let td = self.text_embed_dim as u64;
        let lora_d = self.adaln_lora_dim as u64;
        let ff = self.ff_inner_dim() as u64;
        let patch_in = self.patch_in_dim() as u64;
        let patch_out = self.patch_out_dim() as u64;

        let mut out = Vec::with_capacity(7 + self.num_layers * 20);
        let mut push = |key: String, shape: Vec<u64>, quantizable: bool| {
            out.push(ExpectedTensor {
                key,
                shape,
                quantizable,
                optional: false,
            });
        };

        // Pinned shared (7 tensors)
        push("norm_out.linear_1.weight".into(), vec![lora_d, d], false);
        push("norm_out.linear_2.weight".into(), vec![2 * d, lora_d], false);
        push("patch_embed.proj.weight".into(), vec![d, patch_in], false);
        push("proj_out.weight".into(), vec![patch_out, d], false);
        push("time_embed.norm.weight".into(), vec![d], false);
        push("time_embed.t_embedder.linear_1.weight".into(), vec![d, d], false);
        push(
            "time_embed.t_embedder.linear_2.weight".into(),
            vec![3 * d, d],
            false,
        );

        // Streamed transformer blocks (`num_layers` × 20 tensors = 560 canonical)
        for i in 0..self.num_layers {
            let p = format!("transformer_blocks.{i}");
            push(format!("{p}.attn1.norm_k.weight"), vec![hd], false);
            push(format!("{p}.attn1.norm_q.weight"), vec![hd], false);
            push(format!("{p}.attn1.to_k.weight"), vec![d, d], true);
            push(format!("{p}.attn1.to_out.0.weight"), vec![d, d], true);
            push(format!("{p}.attn1.to_q.weight"), vec![d, d], true);
            push(format!("{p}.attn1.to_v.weight"), vec![d, d], true);

            push(format!("{p}.attn2.norm_k.weight"), vec![hd], false);
            push(format!("{p}.attn2.norm_q.weight"), vec![hd], false);
            push(format!("{p}.attn2.to_k.weight"), vec![d, td], true);
            push(format!("{p}.attn2.to_out.0.weight"), vec![d, d], true);
            push(format!("{p}.attn2.to_q.weight"), vec![d, d], true);
            push(format!("{p}.attn2.to_v.weight"), vec![d, td], true);

            push(format!("{p}.ff.net.0.proj.weight"), vec![ff, d], true);
            push(format!("{p}.ff.net.2.weight"), vec![d, ff], true);

            push(format!("{p}.norm1.linear_1.weight"), vec![lora_d, d], false);
            push(format!("{p}.norm1.linear_2.weight"), vec![3 * d, lora_d], false);
            push(format!("{p}.norm2.linear_1.weight"), vec![lora_d, d], false);
            push(format!("{p}.norm2.linear_2.weight"), vec![3 * d, lora_d], false);
            push(format!("{p}.norm3.linear_1.weight"), vec![lora_d, d], false);
            push(format!("{p}.norm3.linear_2.weight"), vec![3 * d, lora_d], false);
        }

        out
    }

    /// Partition tensors into `pinned_shared` (`7` tensors) + `transformer_blocks.{0..num_layers}` (`20` tensors each).
    pub fn block_groups(&self) -> Vec<BlockGroupSpec> {
        let mut groups = Vec::with_capacity(1 + self.num_layers);
        groups.push(BlockGroupSpec {
            name: "pinned_shared".into(),
            kind: BlockGroupKind::PinnedShared,
            tensor_keys: vec![
                "norm_out.linear_1.weight".into(),
                "norm_out.linear_2.weight".into(),
                "patch_embed.proj.weight".into(),
                "proj_out.weight".into(),
                "time_embed.norm.weight".into(),
                "time_embed.t_embedder.linear_1.weight".into(),
                "time_embed.t_embedder.linear_2.weight".into(),
            ],
            stage_only: false,
        });
        for i in 0..self.num_layers {
            let p = format!("transformer_blocks.{i}");
            groups.push(BlockGroupSpec {
                name: p.clone(),
                kind: BlockGroupKind::StreamedBlock,
                tensor_keys: vec![
                    format!("{p}.attn1.norm_k.weight"),
                    format!("{p}.attn1.norm_q.weight"),
                    format!("{p}.attn1.to_k.weight"),
                    format!("{p}.attn1.to_out.0.weight"),
                    format!("{p}.attn1.to_q.weight"),
                    format!("{p}.attn1.to_v.weight"),
                    format!("{p}.attn2.norm_k.weight"),
                    format!("{p}.attn2.norm_q.weight"),
                    format!("{p}.attn2.to_k.weight"),
                    format!("{p}.attn2.to_out.0.weight"),
                    format!("{p}.attn2.to_q.weight"),
                    format!("{p}.attn2.to_v.weight"),
                    format!("{p}.ff.net.0.proj.weight"),
                    format!("{p}.ff.net.2.weight"),
                    format!("{p}.norm1.linear_1.weight"),
                    format!("{p}.norm1.linear_2.weight"),
                    format!("{p}.norm2.linear_1.weight"),
                    format!("{p}.norm2.linear_2.weight"),
                    format!("{p}.norm3.linear_1.weight"),
                    format!("{p}.norm3.linear_2.weight"),
                ],
                stage_only: false,
            });
        }
        groups
    }
}

/// Exact quant-lane membership rule matching `packages/anima/anima/__init__.py:305-329`.
///
/// - `int8.convrot`: only `transformer_blocks.*.attn[12].to_[qkv].weight`,
///   `transformer_blocks.*.attn[12].to_out.0.weight`, and `transformer_blocks.*.ff.net.*weight`.
///   AdaLN modulations, embeddings, `proj_out`, and `text_conditioner` stay BF16.
/// - `fp8.rowwise`: block-aligned rank-2 weights of `transformer` (everything except 1D norms
///   and the unaligned 68-col `patch_embed.proj.weight`).
pub fn anima_quantizable_for_lane(tensor_key: &str, lane: QuantLane) -> bool {
    let bare = tensor_key.strip_prefix("transformer.").unwrap_or(tensor_key);
    let is_block_core_linear = bare.starts_with("transformer_blocks.")
        && (bare.ends_with(".attn1.to_q.weight")
            || bare.ends_with(".attn1.to_k.weight")
            || bare.ends_with(".attn1.to_v.weight")
            || bare.ends_with(".attn1.to_out.0.weight")
            || bare.ends_with(".attn2.to_q.weight")
            || bare.ends_with(".attn2.to_k.weight")
            || bare.ends_with(".attn2.to_v.weight")
            || bare.ends_with(".attn2.to_out.0.weight")
            || bare.ends_with(".ff.net.0.proj.weight")
            || bare.ends_with(".ff.net.2.weight"));
    match lane {
        QuantLane::Int8ConvRot | QuantLane::W4A8ConvRot => is_block_core_linear,
        QuantLane::Fp8Rowwise => {
            is_block_core_linear
                || (bare.starts_with("transformer_blocks.")
                    && (bare.ends_with(".norm1.linear_1.weight")
                        || bare.ends_with(".norm1.linear_2.weight")
                        || bare.ends_with(".norm2.linear_1.weight")
                        || bare.ends_with(".norm2.linear_2.weight")
                        || bare.ends_with(".norm3.linear_1.weight")
                        || bare.ends_with(".norm3.linear_2.weight")))
                || matches!(
                    bare,
                    "norm_out.linear_1.weight"
                        | "norm_out.linear_2.weight"
                        | "proj_out.weight"
                        | "time_embed.t_embedder.linear_1.weight"
                        | "time_embed.t_embedder.linear_2.weight"
                )
        }
        _ => false,
    }
}

/// Exact structural hyperparameters of `AnimaTextConditioner` (118 tensors).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnimaTextConditionerConfig {
    pub source_dim: usize,
    pub target_dim: usize,
    pub model_dim: usize,
    pub num_layers: usize,
    pub num_attention_heads: usize,
    pub mlp_ratio: f32,
    pub target_vocab_size: usize,
    pub use_self_attention: bool,
    pub use_layer_norm: bool,
    pub min_sequence_length: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
}

impl Default for AnimaTextConditionerConfig {
    fn default() -> Self {
        Self::canonical()
    }
}

impl AnimaTextConditionerConfig {
    /// Canonical Anima Base 1.0 `AnimaTextConditioner` (118 tensors, 6 blocks, 16×64 = 1024).
    pub fn canonical() -> Self {
        Self {
            source_dim: 1024,
            target_dim: 1024,
            model_dim: 1024,
            num_layers: 6,
            num_attention_heads: 16,
            mlp_ratio: 4.0,
            target_vocab_size: 32_128,
            use_self_attention: true,
            use_layer_norm: false,
            min_sequence_length: ANIMA_MIN_CONDITIONER_SEQ_LEN,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
        }
    }

    /// Tiny CPU-fast conditioner config paired with [`AnimaConfig::tiny_test`].
    pub fn tiny_test() -> Self {
        Self {
            source_dim: 32,
            target_dim: 32,
            model_dim: 32,
            num_layers: 2,
            num_attention_heads: 4,
            mlp_ratio: 2.0,
            target_vocab_size: 128,
            use_self_attention: true,
            use_layer_norm: false,
            min_sequence_length: 8,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
        }
    }

    #[inline]
    pub fn head_dim(&self) -> usize {
        self.model_dim / self.num_attention_heads
    }

    #[inline]
    pub fn mlp_hidden_dim(&self) -> usize {
        ((self.model_dim as f64) * f64::from(self.mlp_ratio)).round() as usize
    }

    pub fn validate(&self) -> Result<()> {
        if self.source_dim == 0
            || self.target_dim == 0
            || self.model_dim == 0
            || self.num_layers == 0
            || self.num_attention_heads == 0
            || self.target_vocab_size == 0
        {
            return Err(Error::Config(
                "AnimaTextConditionerConfig dimensions, layers, heads, and vocab must be non-zero"
                    .into(),
            ));
        }
        if !self.model_dim.is_multiple_of(self.num_attention_heads) {
            return Err(Error::Config(format!(
                "AnimaTextConditionerConfig model_dim ({}) not divisible by num_attention_heads ({})",
                self.model_dim, self.num_attention_heads
            )));
        }
        if !self.head_dim().is_multiple_of(2) || self.head_dim() == 0 {
            return Err(Error::Config(format!(
                "AnimaTextConditionerConfig head_dim ({}) must be even and positive",
                self.head_dim()
            )));
        }
        if !self.mlp_ratio.is_finite() || self.mlp_ratio <= 0.0 || self.mlp_hidden_dim() == 0 {
            return Err(Error::Config(format!(
                "AnimaTextConditionerConfig mlp_ratio ({}) must be finite and positive",
                self.mlp_ratio
            )));
        }
        Ok(())
    }

    /// Infer [`AnimaTextConditionerConfig`] from a `cozytensors/1` `text_conditioner` component.
    pub fn from_component(component: &Component) -> Result<Self> {
        let insp = ComponentInspector::new(component);
        let mut cfg = Self::canonical();

        if let Some(v) = insp.get_usize("source_dim") {
            cfg.source_dim = v;
        }
        if let Some(v) = insp.get_usize("target_dim") {
            cfg.target_dim = v;
        }
        if let Some(v) = insp.get_usize("model_dim") {
            cfg.model_dim = v;
        }
        if let Some(v) = insp.get_usize("num_layers") {
            cfg.num_layers = v;
        }
        if let Some(v) = insp.get_usize("num_attention_heads") {
            cfg.num_attention_heads = v;
        }
        if let Some(v) = insp.get_f64("mlp_ratio") {
            cfg.mlp_ratio = v as f32;
        }
        if let Some(v) = insp.get_usize("target_vocab_size") {
            cfg.target_vocab_size = v;
        }
        if let Some(v) = insp.get_bool("use_self_attention") {
            cfg.use_self_attention = v;
        }
        if let Some(v) = insp.get_bool("use_layer_norm") {
            cfg.use_layer_norm = v;
        }
        if let Some(v) = insp.get_usize("min_sequence_length") {
            cfg.min_sequence_length = v;
        }

        if let Some(n) = insp.count_indexed_prefix("blocks.") {
            cfg.num_layers = n;
        }
        if let Some((vocab, td)) = insp.shape_2d("embed.weight") {
            cfg.target_vocab_size = vocab;
            cfg.target_dim = td;
        }
        if let Some((td, md)) = insp.shape_2d("out_proj.weight") {
            cfg.target_dim = td;
            cfg.model_dim = md;
        }
        if let Some((_, sd)) = insp.shape_2d("blocks.0.cross_attn.k_proj.weight") {
            cfg.source_dim = sd;
        }
        if let Some(hd) = insp.shape_1d("blocks.0.cross_attn.q_norm.weight")
            && hd > 0
            && cfg.model_dim.is_multiple_of(hd)
        {
            cfg.num_attention_heads = cfg.model_dim / hd;
        }
        if let Some((mlp_h, md)) = insp.shape_2d("blocks.0.mlp.0.weight")
            && md > 0
        {
            cfg.mlp_ratio = (mlp_h as f64 / md as f64) as f32;
        }
        cfg.use_self_attention = insp.has_tensor("blocks.0.self_attn.q_proj.weight");

        cfg.validate()?;
        Ok(cfg)
    }

    /// Exact bijective expected tensor manifest for `AnimaTextConditioner` (`118` canonical tensors).
    pub fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        let sd = self.source_dim as u64;
        let td = self.target_dim as u64;
        let md = self.model_dim as u64;
        let hd = self.head_dim() as u64;
        let mlp_h = self.mlp_hidden_dim() as u64;
        let vocab = self.target_vocab_size as u64;

        let mut out = Vec::with_capacity(4 + self.num_layers * 19);
        let mut push = |key: String, shape: Vec<u64>| {
            out.push(ExpectedTensor {
                key,
                shape,
                quantizable: false,
                optional: false,
            });
        };

        push("embed.weight".into(), vec![vocab, td]);
        if self.model_dim != self.target_dim {
            push("in_proj.weight".into(), vec![md, td]);
            push("in_proj.bias".into(), vec![md]);
        }
        for i in 0..self.num_layers {
            let p = format!("blocks.{i}");
            if self.use_self_attention {
                push(format!("{p}.norm_self_attn.weight"), vec![md]);
                if self.use_layer_norm {
                    push(format!("{p}.norm_self_attn.bias"), vec![md]);
                }
                push(format!("{p}.self_attn.k_norm.weight"), vec![hd]);
                push(format!("{p}.self_attn.k_proj.weight"), vec![md, md]);
                push(format!("{p}.self_attn.o_proj.weight"), vec![md, md]);
                push(format!("{p}.self_attn.q_norm.weight"), vec![hd]);
                push(format!("{p}.self_attn.q_proj.weight"), vec![md, md]);
                push(format!("{p}.self_attn.v_proj.weight"), vec![md, md]);
            }
            push(format!("{p}.norm_cross_attn.weight"), vec![md]);
            if self.use_layer_norm {
                push(format!("{p}.norm_cross_attn.bias"), vec![md]);
            }
            push(format!("{p}.cross_attn.k_norm.weight"), vec![hd]);
            push(format!("{p}.cross_attn.k_proj.weight"), vec![md, sd]);
            push(format!("{p}.cross_attn.o_proj.weight"), vec![md, md]);
            push(format!("{p}.cross_attn.q_norm.weight"), vec![hd]);
            push(format!("{p}.cross_attn.q_proj.weight"), vec![md, md]);
            push(format!("{p}.cross_attn.v_proj.weight"), vec![md, sd]);

            push(format!("{p}.norm_mlp.weight"), vec![md]);
            if self.use_layer_norm {
                push(format!("{p}.norm_mlp.bias"), vec![md]);
            }
            push(format!("{p}.mlp.0.bias"), vec![mlp_h]);
            push(format!("{p}.mlp.0.weight"), vec![mlp_h, md]);
            push(format!("{p}.mlp.2.bias"), vec![md]);
            push(format!("{p}.mlp.2.weight"), vec![md, mlp_h]);
        }
        push("norm.weight".into(), vec![td]);
        push("out_proj.bias".into(), vec![td]);
        push("out_proj.weight".into(), vec![td, md]);

        out
    }
}

/// Structural heuristic identifying an Anima `CosmosTransformer3DModel` component.
pub fn looks_like_anima_component(component: &Component) -> bool {
    if component.class.name == "CosmosTransformer3DModel" {
        return true;
    }
    let has = |k: &str| component.tensors.iter().any(|t| t.key == k);
    has("patch_embed.proj.weight")
        && has("time_embed.t_embedder.linear_1.weight")
        && has("time_embed.norm.weight")
        && has("norm_out.linear_1.weight")
        && has("transformer_blocks.0.norm3.linear_1.weight")
        && has("transformer_blocks.0.attn2.to_k.weight")
}

/// Structural heuristic identifying an Anima `AnimaTextConditioner` component.
pub fn looks_like_anima_conditioner_component(component: &Component) -> bool {
    if component.class.name == "AnimaTextConditioner" {
        return true;
    }
    let has = |k: &str| component.tensors.iter().any(|t| t.key == k);
    has("embed.weight")
        && has("out_proj.weight")
        && has("blocks.0.cross_attn.q_proj.weight")
        && has("blocks.0.self_attn.q_proj.weight")
}

/// Default denoising steps for Anima (`30`).
pub const fn default_steps() -> usize {
    ANIMA_DEFAULT_STEPS
}

/// Default guidance scale for Anima (`4.5`).
pub const fn default_guidance() -> f32 {
    ANIMA_DEFAULT_GUIDANCE
}

/// Resolve Anima's native canvas size on a 32px grid within `1.0..=4.0 MP` (default `4.0` MP,
/// Owner decision 2026-12-18) and `<= 3840` per side (`max_size = [128, 240, 240]`).
pub fn resolve_anima_size(
    aspect_ratio: Option<&str>,
    megapixels: Option<f64>,
) -> std::result::Result<(u32, u32), String> {
    let mp = megapixels
        .unwrap_or(ANIMA_DEFAULT_MEGAPIXELS)
        .clamp(ANIMA_MIN_MEGAPIXELS, ANIMA_MAX_MEGAPIXELS);
    let (rw, rh) = match aspect_ratio {
        Some(ar) if !ar.trim().is_empty() => parse_aspect_pair(ar).map_err(|e| e.to_string())?,
        _ => (1.0, 1.0),
    };
    let ratio = rw / rh;
    if !(1.0 / 16.0..=16.0).contains(&ratio) {
        return Err(format!(
            "Anima aspect_ratio {rw}:{rh} out of supported 1:16..16:1 range"
        ));
    }
    let spec = AspectGridSpec {
        grid: ANIMA_SIZE_GRID,
        min_side: ANIMA_SIZE_GRID,
        max_side: ANIMA_MAX_SIDE,
        min_megapixels: ANIMA_MIN_MEGAPIXELS,
        max_megapixels: ANIMA_MAX_MEGAPIXELS,
        min_aspect: 1.0 / 16.0,
        max_aspect: 16.0,
    };
    spec.validate().map_err(|e| e.to_string())?;
    let target_area = mp * BINARY_MEGAPIXEL;
    let g = f64::from(ANIMA_SIZE_GRID);
    let mut scale = (target_area / (rw * rh)).sqrt();
    let max_side_f = f64::from(ANIMA_MAX_SIDE);
    if rw * scale > max_side_f {
        scale = max_side_f / rw;
    }
    if rh * scale > max_side_f {
        scale = max_side_f / rh;
    }
    let w = ((((rw * scale) / g).round_ties_even() as u32) * ANIMA_SIZE_GRID)
        .clamp(ANIMA_SIZE_GRID, ANIMA_MAX_SIDE);
    let h = ((((rh * scale) / g).round_ties_even() as u32) * ANIMA_SIZE_GRID)
        .clamp(ANIMA_SIZE_GRID, ANIMA_MAX_SIDE);
    Ok((w, h))
}

/// Build a Stage-1 [`DryRunTape`] for one Anima `CosmosTransformer3DModel` denoise step,
/// explicitly modeling Anima's step-4 batch-1 -> batch-2 CFG interval transition
/// (`DynamicBound::RegimeTransition`, `cr-415` D1) so VRAM planning always accounts for the
/// `B = 2` batched CFG regime from step 0.
pub fn build_anima_step_tape(
    cfg: &AnimaConfig,
    batch: u32,
    height: u32,
    width: u32,
    text_tokens: u32,
    cfg_interval_start: f64,
    total_steps: usize,
) -> DryRunTape {
    let b = batch.max(1) as usize;
    let img_tokens = ((height.div_ceil(ANIMA_PATCH_PX)) as usize)
        .saturating_mul((width.div_ceil(ANIMA_PATCH_PX)) as usize)
        .max(1);
    let txt_tokens = (text_tokens as usize).max(ANIMA_MIN_CONDITIONER_SEQ_LEN);
    let b_img = b.saturating_mul(img_tokens);
    let b_txt = b.saturating_mul(txt_tokens);
    let d = cfg.hidden_size();
    let ff = cfg.ff_inner_dim();

    // Canonical step-4 transition (`int(0.15 * 30) == 4`) from `B = 1` unguided to `B = 2`
    // batched `[cond, uncond]` CFG.
    let transition_step = ((cfg_interval_start.clamp(0.0, 1.0)) * (total_steps.max(1) as f64)) as usize;
    let extra_b2_act_bytes = (img_tokens as u64)
        .saturating_mul((4 * d + 2 * ff) as u64)
        .saturating_mul(2)
        .saturating_add(
            (txt_tokens as u64)
                .saturating_mul((3 * d) as u64)
                .saturating_mul(2),
        );

    let mut tape = DryRunTape::new("anima_cosmos_block_step");
    tape.record_op(
        TapeOp::new(
            "self_attn_qkv_rope3d",
            vec![vec![b_img, d]],
            vec![vec![b_img, d], vec![b_img, d], vec![b_img, d]],
            DType::Bf16,
        )
        .with_dynamic_bound(DynamicBound::RegimeTransition {
            regime_name: "batched_cfg_b2".into(),
            transition_step,
            worst_case_batch: 2,
            extra_bytes: extra_b2_act_bytes,
        })
        .with_release_after(2),
    );
    tape.record_op(
        TapeOp::new(
            "cross_attn_text",
            vec![vec![b_img, d], vec![b_txt, cfg.text_embed_dim]],
            vec![vec![b_img, d], vec![b_txt, d], vec![b_txt, d]],
            DType::Bf16,
        )
        .with_release_after(3),
    );
    tape.record_op(
        TapeOp::new(
            "gelu_erf_ffn",
            vec![vec![b_img, d]],
            vec![vec![b_img, ff], vec![b_img, d]],
            DType::Bf16,
        )
        .with_release_after(4),
    );

    // Persistent FP32 latent `[1, C, H_lat, W_lat]` + B=2 BF16 staging + `[2, S_txt, D]` embeddings.
    let lat_h = (height / 8).max(1) as u64;
    let lat_w = (width / 8).max(1) as u64;
    let latent_bytes = (cfg.in_channels as u64)
        .saturating_mul(lat_h)
        .saturating_mul(lat_w)
        .saturating_mul(4 + 4); // FP32 latent + B=2 BF16 staging
    let embeds_bytes = (2u64)
        .saturating_mul(txt_tokens as u64)
        .saturating_mul(cfg.text_embed_dim as u64)
        .saturating_mul(2);
    tape.set_persistent_bytes(latent_bytes.saturating_add(embeds_bytes));
    tape
}

/// Architecture wrapper implementing [`DitArchitecture`] for `ModelFamily::Anima`.
#[derive(Debug, Clone)]
pub struct AnimaModel {
    pub config: AnimaConfig,
}

impl AnimaModel {
    pub fn new(config: AnimaConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    pub fn canonical() -> Self {
        Self {
            config: AnimaConfig::canonical(),
        }
    }

    pub fn from_component(component: &Component) -> Result<Self> {
        let config = AnimaConfig::from_component(component)?;
        Ok(Self { config })
    }
}

impl DitArchitecture for AnimaModel {
    fn family(&self) -> &'static str {
        "anima"
    }

    fn variant_name(&self) -> String {
        format!(
            "anima-base-{}l-{}d",
            self.config.num_layers,
            self.config.hidden_size()
        )
    }

    fn component_name(&self) -> &'static str {
        ANIMA_TRANSFORMER_COMPONENT
    }

    fn class_names(&self) -> &'static [&'static str] {
        &["CosmosTransformer3DModel"]
    }

    fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        self.config.expected_tensors()
    }

    fn block_groups(&self) -> Vec<BlockGroupSpec> {
        self.config.block_groups()
    }

    fn estimate_activation_bytes(&self, geom: &DenoiseGeometry) -> u64 {
        let tape = build_anima_step_tape(
            &self.config,
            geom.batch.max(1),
            geom.height,
            geom.width,
            geom.text_tokens,
            ANIMA_DEFAULT_CFG_INTERVAL_START,
            ANIMA_DEFAULT_STEPS,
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
        let tokens = geom.latent_tokens(ANIMA_PATCH_PX).max(1);
        let text_tokens = (geom.text_tokens as usize).max(ANIMA_MIN_CONDITIONER_SEQ_LEN);
        let d = self.config.hidden_size();
        let hd = self.config.attention_head_dim;
        let heads = self.config.num_attention_heads;
        let ff = self.config.ff_inner_dim();
        let td = self.config.text_embed_dim;
        let p = format!("transformer_blocks.{block_index}");

        let ops = vec![
            BlockKernelOp::ModulatedNorm {
                label: "norm1".into(),
                hidden_dim: d,
                fused_with_quant: false,
            },
            BlockKernelOp::Linear {
                label: "attn1.to_q".into(),
                weight_key: format!("{p}.attn1.to_q.weight"),
                in_features: d,
                out_features: d,
                lane,
            },
            BlockKernelOp::Linear {
                label: "attn1.to_k".into(),
                weight_key: format!("{p}.attn1.to_k.weight"),
                in_features: d,
                out_features: d,
                lane,
            },
            BlockKernelOp::Linear {
                label: "attn1.to_v".into(),
                weight_key: format!("{p}.attn1.to_v.weight"),
                in_features: d,
                out_features: d,
                lane,
            },
            BlockKernelOp::QkRmsNormRope {
                label: "attn1.qk_rope".into(),
                heads,
                head_dim: hd,
                interleaved: false,
            },
            BlockKernelOp::Attention {
                label: "attn1.sdpa".into(),
                heads,
                head_dim: hd,
                seq_len: tokens,
            },
            BlockKernelOp::Linear {
                label: "attn1.to_out.0".into(),
                weight_key: format!("{p}.attn1.to_out.0.weight"),
                in_features: d,
                out_features: d,
                lane,
            },
            BlockKernelOp::ModulatedNorm {
                label: "norm2".into(),
                hidden_dim: d,
                fused_with_quant: false,
            },
            BlockKernelOp::Linear {
                label: "attn2.to_q".into(),
                weight_key: format!("{p}.attn2.to_q.weight"),
                in_features: d,
                out_features: d,
                lane,
            },
            BlockKernelOp::Linear {
                label: "attn2.to_k".into(),
                weight_key: format!("{p}.attn2.to_k.weight"),
                in_features: td,
                out_features: d,
                lane,
            },
            BlockKernelOp::Linear {
                label: "attn2.to_v".into(),
                weight_key: format!("{p}.attn2.to_v.weight"),
                in_features: td,
                out_features: d,
                lane,
            },
            BlockKernelOp::Attention {
                label: "attn2.cross_sdpa".into(),
                heads,
                head_dim: hd,
                seq_len: tokens.max(text_tokens),
            },
            BlockKernelOp::Linear {
                label: "attn2.to_out.0".into(),
                weight_key: format!("{p}.attn2.to_out.0.weight"),
                in_features: d,
                out_features: d,
                lane,
            },
            BlockKernelOp::ModulatedNorm {
                label: "norm3".into(),
                hidden_dim: d,
                fused_with_quant: false,
            },
            BlockKernelOp::Linear {
                label: "ff.net.0.proj".into(),
                weight_key: format!("{p}.ff.net.0.proj.weight"),
                in_features: d,
                out_features: ff,
                lane,
            },
            BlockKernelOp::Linear {
                label: "ff.net.2".into(),
                weight_key: format!("{p}.ff.net.2.weight"),
                in_features: ff,
                out_features: d,
                lane,
            },
        ];

        BlockGraphSpec {
            name: p,
            block_index,
            region_bytes: 0,
            estimated_ms: 1.5,
            ops,
        }
    }
}
