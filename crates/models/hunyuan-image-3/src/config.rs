//! Configuration, 37-ratio [`ResolutionGroup`], checkpoint detection, and [`DitArchitecture`]
//! contract for `Hunyuan-Image-3` (`ModelFamily::HunyuanImage3`).

use serde::{Deserialize, Serialize};
use serde_json::Value;
use strassen::internal::graph::BlockGraphSpec;
use strassen::internal::kernels::{BlockKernelOp, QuantLane};
use strassen::internal::models::{
    BlockGroupSpec, DenoiseGeometry, DitArchitecture, ExpectedTensor,
};
use strassen::plan::{DevicePrepPlan, DryRunTape, DynamicBound, OfflineUnknownResolver, TapeOp};
use strassen::tensor::DType;
use strassen::weights::WeightLoader;
use strassen::{Error, Result};
use tensorfs::format::Component;

/// Primary component name in `cozytensors/1` checkpoints.
pub const COMPONENT_NAME: &str = "model";

/// Default flow-matching shift for Hunyuan-Image-3 (`generation_config.json`).
pub const HUNYUAN_FLOW_SHIFT: f64 = 3.0;

/// Default guidance scale (`2.5` for both Instruct CFG and Distil guidance token `* 1000 = 2500`).
pub const HUNYUAN_DEFAULT_GUIDANCE: f32 = 2.5;

/// Default denoising steps for Instruct-Distil (`generate_turbo`).
pub const HUNYUAN_DISTIL_STEPS: usize = 8;

/// Default denoising steps for Instruct (`generate`).
pub const HUNYUAN_INSTRUCT_STEPS: usize = 50;

/// Default maximum tokens generated in the think-then-recaption stage.
pub const HUNYUAN_MAX_NEW_TOKENS: usize = 2048;

/// Default temperature / top-k / top-p for the thinking stage (`generation_config.json`).
pub const HUNYUAN_THINK_TEMPERATURE: f32 = 0.6;
pub const HUNYUAN_THINK_TOP_K: usize = 1024;
pub const HUNYUAN_THINK_TOP_P: f32 = 0.95;

/// Maximum reference pictures supported by Hunyuan-Image-3 (`图1`..`图3`).
pub const HUNYUAN_MAX_PICTURES: usize = 3;

/// Expected tensor key count in the canonical Distil checkpoint (`tencent/hunyuan-image-3-instruct-distil`).
pub const HUNYUAN_DISTIL_KEY_COUNT: usize = 5_169;

/// Expected tensor key count in the canonical Base Instruct checkpoint (`tencent/hunyuan-image-3-instruct`).
pub const HUNYUAN_BASE_KEY_COUNT: usize = 5_161;

/// Number of unused SigLIP2 pooling head tensors present in checkpoints (`vision_model.head.*`).
pub const SIGLIP2_UNUSED_HEAD_KEYS: usize = 11;

/// Exact list of the 11 unused `vision_model.head.*` keys stored in Hunyuan-Image-3 checkpoints
/// (the pooling head is never executed because `HunyuanImage3ForCausalMM` consumes
/// `vision_model(...).last_hidden_state`).
pub const UNUSED_VISION_HEAD_KEYS: &[&str] = &[
    "vision_model.head.attention.in_proj_bias",
    "vision_model.head.attention.in_proj_weight",
    "vision_model.head.attention.out_proj.bias",
    "vision_model.head.attention.out_proj.weight",
    "vision_model.head.layernorm.bias",
    "vision_model.head.layernorm.weight",
    "vision_model.head.mlp.fc1.bias",
    "vision_model.head.mlp.fc1.weight",
    "vision_model.head.mlp.fc2.bias",
    "vision_model.head.mlp.fc2.weight",
    "vision_model.head.probe",
];

/// Configuration for the built-in 32-channel `AutoencoderKLConv3D` DCAE VAE.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Vae3dConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub latent_channels: usize,
    pub block_out_channels: Vec<usize>,
    pub layers_per_block: usize,
    pub ffactor_spatial: usize,
    pub ffactor_temporal: usize,
    pub norm_num_groups: usize,
    pub norm_eps: f32,
    pub scaling_factor: Option<f32>,
    pub shift_factor: Option<f32>,
    pub downsample_match_channel: bool,
    pub upsample_match_channel: bool,
}

impl Default for Vae3dConfig {
    fn default() -> Self {
        Self {
            in_channels: 3,
            out_channels: 3,
            latent_channels: 32,
            block_out_channels: vec![128, 256, 512, 1024, 1024],
            layers_per_block: 2,
            ffactor_spatial: 16,
            ffactor_temporal: 4,
            norm_num_groups: 32,
            norm_eps: 1e-6,
            scaling_factor: Some(1.036_82),
            shift_factor: None,
            downsample_match_channel: true,
            upsample_match_channel: true,
        }
    }
}

/// Configuration for `SigLIP2-SO400M-NaFlex` vision encoder.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Siglip2Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_channels: usize,
    pub patch_size: usize,
    pub num_patches: usize,
    pub max_num_patches: usize,
    pub layer_norm_eps: f32,
}

impl Default for Siglip2Config {
    fn default() -> Self {
        Self {
            hidden_size: 1152,
            intermediate_size: 4304,
            num_hidden_layers: 27,
            num_attention_heads: 16,
            num_channels: 3,
            patch_size: 16,
            num_patches: 256,
            max_num_patches: 256,
            layer_norm_eps: 1e-6,
        }
    }
}

impl Siglip2Config {
    #[inline]
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    #[inline]
    pub fn patch_input_dim(&self) -> usize {
        self.num_channels * self.patch_size * self.patch_size
    }

    #[inline]
    pub fn pos_grid_side(&self) -> usize {
        (self.num_patches as f64).sqrt().round() as usize
    }
}

/// Configuration for `LightProjector` (`vision_aligner`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LightProjectorConfig {
    pub input_dim: usize,
    pub n_embed: usize,
    pub depth: usize,
}

impl Default for LightProjectorConfig {
    fn default() -> Self {
        Self {
            input_dim: 1152,
            n_embed: 4096,
            depth: 2,
        }
    }
}

/// Full configuration for `Hunyuan-Image-3` (`HunyuanImage3ForCausalMM`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HunyuanImage3Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub attention_head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub max_position_embeddings: usize,
    pub num_experts: usize,
    pub num_shared_expert: usize,
    pub moe_topk: usize,
    pub use_mixed_mlp_moe: bool,
    pub use_qk_norm: bool,
    pub patch_size: usize,
    pub patch_embed_hidden_dim: usize,
    pub image_base_size: usize,
    pub vae_downsample_factor: (usize, usize),
    pub cfg_distilled: bool,
    pub use_meanflow: bool,
    pub vae: Vae3dConfig,
    pub vit: Siglip2Config,
    pub vit_aligner: LightProjectorConfig,
}

impl HunyuanImage3Config {
    /// Canonical `HunyuanImage-3.0-Instruct-Distil` (8-step MeanFlow, 5,169 keys).
    pub fn distil() -> Self {
        Self {
            vocab_size: 133_120,
            hidden_size: 4096,
            intermediate_size: 3072,
            moe_intermediate_size: 3072,
            num_hidden_layers: 32,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            attention_head_dim: 128,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            max_position_embeddings: 22_800,
            num_experts: 64,
            num_shared_expert: 1,
            moe_topk: 8,
            use_mixed_mlp_moe: true,
            use_qk_norm: true,
            patch_size: 1,
            patch_embed_hidden_dim: 1024,
            image_base_size: 1024,
            vae_downsample_factor: (16, 16),
            cfg_distilled: true,
            use_meanflow: true,
            vae: Vae3dConfig::default(),
            vit: Siglip2Config::default(),
            vit_aligner: LightProjectorConfig::default(),
        }
    }

    /// Canonical `HunyuanImage-3.0-Instruct` (50-step CFG=2.5, 5,161 keys).
    pub fn instruct() -> Self {
        Self {
            cfg_distilled: false,
            use_meanflow: false,
            ..Self::distil()
        }
    }

    /// Tiny deterministic configuration for fast CPU unit & end-to-end pipeline tests.
    pub fn tiny(distilled: bool) -> Self {
        Self {
            vocab_size: 256,
            hidden_size: 64,
            intermediate_size: 32,
            moe_intermediate_size: 32,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            attention_head_dim: 16,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            max_position_embeddings: 2048,
            num_experts: 4,
            num_shared_expert: 1,
            moe_topk: 2,
            use_mixed_mlp_moe: true,
            use_qk_norm: true,
            patch_size: 1,
            patch_embed_hidden_dim: 32,
            image_base_size: 64,
            vae_downsample_factor: (16, 16),
            cfg_distilled: distilled,
            use_meanflow: distilled,
            vae: Vae3dConfig {
                in_channels: 3,
                out_channels: 3,
                latent_channels: 8,
                block_out_channels: vec![16, 16, 16, 16, 16],
                layers_per_block: 1,
                ffactor_spatial: 16,
                ffactor_temporal: 4,
                norm_num_groups: 8,
                norm_eps: 1e-6,
                scaling_factor: Some(1.0),
                shift_factor: None,
                downsample_match_channel: true,
                upsample_match_channel: true,
            },
            vit: Siglip2Config {
                hidden_size: 32,
                intermediate_size: 64,
                num_hidden_layers: 1,
                num_attention_heads: 2,
                num_channels: 3,
                patch_size: 16,
                num_patches: 16,
                max_num_patches: 16,
                layer_norm_eps: 1e-6,
            },
            vit_aligner: LightProjectorConfig {
                input_dim: 32,
                n_embed: 64,
                depth: 2,
            },
        }
    }

    #[inline]
    pub fn num_key_value_groups(&self) -> usize {
        self.num_attention_heads / self.num_key_value_heads
    }

    #[inline]
    pub fn qkv_out_dim(&self) -> usize {
        (self.num_attention_heads + 2 * self.num_key_value_heads) * self.attention_head_dim
    }

    #[inline]
    pub fn shared_intermediate_size(&self) -> usize {
        self.moe_intermediate_size * self.num_shared_expert
    }

    /// Infer configuration from a `cozytensors/1` [`Component`] (reading both JSON `config` and
    /// tensor shapes so Distil vs Base Instruct and any checkpoint overrides are detected exactly).
    pub fn from_component(comp: &Component) -> Result<Self> {
        let mut cfg = Self::distil();

        let has_key = |k: &str| comp.tensors.iter().any(|t| t.key == k);
        let shape_of = |k: &str| -> Option<&[u64]> {
            comp.tensors
                .iter()
                .find(|t| t.key == k)
                .map(|t| t.shape.as_slice())
        };

        // Detect Distil vs Base from presence of `guidance_emb` / `timestep_r_emb` (overridable by config).
        cfg.cfg_distilled = has_key("guidance_emb.mlp.0.weight");
        cfg.use_meanflow = has_key("timestep_r_emb.mlp.0.weight");

        if let Some(s) = shape_of("model.wte.weight")
            && s.len() == 2
        {
            cfg.vocab_size = s[0] as usize;
            cfg.hidden_size = s[1] as usize;
        }
        if let Some(s) = shape_of("model.layers.0.self_attn.query_layernorm.weight")
            && s.len() == 1
        {
            cfg.attention_head_dim = s[0] as usize;
        }
        if let Some(s) = shape_of("model.layers.0.self_attn.o_proj.weight")
            && s.len() == 2
            && cfg.attention_head_dim > 0
        {
            cfg.num_attention_heads = (s[1] as usize) / cfg.attention_head_dim;
        }
        if let Some(s) = shape_of("model.layers.0.self_attn.qkv_proj.weight")
            && s.len() == 2
            && cfg.attention_head_dim > 0
        {
            let total_heads = (s[0] as usize) / cfg.attention_head_dim;
            if total_heads > cfg.num_attention_heads {
                cfg.num_key_value_heads = (total_heads - cfg.num_attention_heads) / 2;
            }
        }
        if let Some(s) = shape_of("model.layers.0.mlp.gate.wg.weight")
            && s.len() == 2
        {
            cfg.num_experts = s[0] as usize;
        }
        if let Some(s) = shape_of("model.layers.0.mlp.experts.0.down_proj.weight")
            && s.len() == 2
        {
            cfg.moe_intermediate_size = s[1] as usize;
            cfg.intermediate_size = s[1] as usize;
        }
        if let Some(s) = shape_of("model.layers.0.mlp.shared_mlp.down_proj.weight")
            && s.len() == 2
            && cfg.moe_intermediate_size > 0
        {
            cfg.num_shared_expert = (s[1] as usize) / cfg.moe_intermediate_size;
        }
        if let Some(s) = shape_of("patch_embed.model.0.weight")
            && s.len() == 4
        {
            cfg.patch_embed_hidden_dim = s[0] as usize;
            cfg.vae.latent_channels = s[1] as usize;
        }

        // Count decoder layers.
        let mut max_layer: Option<usize> = None;
        for t in &comp.tensors {
            if let Some(rest) = t.key.strip_prefix("model.layers.")
                && let Some((idx_s, _)) = rest.split_once('.')
                && let Ok(idx) = idx_s.parse::<usize>()
            {
                max_layer = Some(max_layer.map_or(idx, |m| m.max(idx)));
            }
        }
        if let Some(m) = max_layer {
            cfg.num_hidden_layers = m + 1;
        }

        // Count vision encoder layers & dims.
        let mut max_vit_layer: Option<usize> = None;
        for t in &comp.tensors {
            if let Some(rest) = t.key.strip_prefix("vision_model.encoder.layers.")
                && let Some((idx_s, _)) = rest.split_once('.')
                && let Ok(idx) = idx_s.parse::<usize>()
            {
                max_vit_layer = Some(max_vit_layer.map_or(idx, |m| m.max(idx)));
            }
        }
        if let Some(m) = max_vit_layer {
            cfg.vit.num_hidden_layers = m + 1;
        }
        if let Some(s) = shape_of("vision_model.embeddings.position_embedding.weight")
            && s.len() == 2
        {
            cfg.vit.num_patches = s[0] as usize;
            cfg.vit.hidden_size = s[1] as usize;
            cfg.vit_aligner.input_dim = s[1] as usize;
        }
        if let Some(s) = shape_of("vision_model.encoder.layers.0.mlp.fc1.weight")
            && s.len() == 2
        {
            cfg.vit.intermediate_size = s[0] as usize;
        }
        cfg.vit_aligner.n_embed = cfg.hidden_size;

        // Read scalar config overrides from `comp.config` (HF `config.json`).
        let cfg_map = &comp.config;
        if let Some(v) = cfg_f64(cfg_map, "rms_norm_eps") {
            cfg.rms_norm_eps = v as f32;
        }
        if let Some(v) = cfg_f64(cfg_map, "rope_theta") {
            cfg.rope_theta = v;
        }
        if let Some(v) = cfg_usize(cfg_map, "max_position_embeddings") {
            cfg.max_position_embeddings = v;
        }
        if let Some(v) = cfg_usize(cfg_map, "image_base_size") {
            cfg.image_base_size = v;
        }
        if let Some(v) = cfg_usize(cfg_map, "moe_topk") {
            cfg.moe_topk = v;
        } else if let Some(Value::Array(arr)) = cfg_map.get("moe_topk")
            && let Some(first) = arr.first().and_then(val_usize)
        {
            cfg.moe_topk = first;
        }
        if let Some(Value::Bool(b)) = cfg_map.get("cfg_distilled") {
            cfg.cfg_distilled = *b;
        }
        if let Some(Value::Bool(b)) = cfg_map.get("use_meanflow") {
            cfg.use_meanflow = *b;
        }
        if let Some(Value::Object(vae_map)) = cfg_map.get("vae") {
            if let Some(v) = vae_map.get("scaling_factor").and_then(val_f64) {
                cfg.vae.scaling_factor = Some(v as f32);
            }
            if let Some(v) = vae_map.get("shift_factor").and_then(val_f64) {
                cfg.vae.shift_factor = Some(v as f32);
            }
            if let Some(v) = vae_map.get("ffactor_spatial").and_then(val_usize) {
                cfg.vae.ffactor_spatial = v;
                cfg.vae_downsample_factor = (v, v);
            }
            if let Some(v) = vae_map.get("ffactor_temporal").and_then(val_usize) {
                cfg.vae.ffactor_temporal = v;
            }
            if let Some(v) = vae_map.get("layers_per_block").and_then(val_usize) {
                cfg.vae.layers_per_block = v;
            }
            if let Some(Value::Array(arr)) = vae_map.get("block_out_channels") {
                let chs: Vec<usize> = arr.iter().filter_map(val_usize).collect();
                if !chs.is_empty() {
                    cfg.vae.block_out_channels = chs;
                }
            }
        }
        if let Some(Value::Object(vit_map)) = cfg_map.get("vit") {
            if let Some(v) = vit_map.get("num_attention_heads").and_then(val_usize) {
                cfg.vit.num_attention_heads = v;
            }
            if let Some(v) = vit_map.get("layer_norm_eps").and_then(val_f64) {
                cfg.vit.layer_norm_eps = v as f32;
            }
            if let Some(v) = vit_map.get("patch_size").and_then(val_usize) {
                cfg.vit.patch_size = v;
            }
        }
        if let Some(Value::Object(vp_map)) = cfg_map.get("vit_processor")
            && let Some(v) = vp_map.get("max_num_patches").and_then(val_usize)
        {
            cfg.vit.max_num_patches = v;
        }

        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        if self.hidden_size == 0 || self.num_hidden_layers == 0 {
            return Err(Error::Config(
                "HunyuanImage3Config hidden_size and num_hidden_layers must be > 0".into(),
            ));
        }
        if self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || !self.num_attention_heads.is_multiple_of(self.num_key_value_heads)
        {
            return Err(Error::Config(format!(
                "invalid GQA head counts: num_attention_heads={}, num_key_value_heads={}",
                self.num_attention_heads, self.num_key_value_heads
            )));
        }
        if self.attention_head_dim == 0 || !self.attention_head_dim.is_multiple_of(4) {
            return Err(Error::Config(format!(
                "2D RoPE requires attention_head_dim divisible by 4, got {}",
                self.attention_head_dim
            )));
        }
        if self.moe_topk == 0 || self.moe_topk > self.num_experts {
            return Err(Error::Config(format!(
                "invalid moe_topk={} for num_experts={}",
                self.moe_topk, self.num_experts
            )));
        }
        if self.patch_size != 1 {
            return Err(Error::Unsupported(format!(
                "HunyuanImage3 currently supports patch_size=1, got {}",
                self.patch_size
            )));
        }
        Ok(())
    }

    /// Build the canonical 37-resolution group for this config (`base_size = image_base_size`,
    /// `align = 16`, plus the 4 extra standard ratios `1024x768`, `1280x720`, `768x1024`, `720x1280`).
    pub fn resolution_group(&self) -> ResolutionGroup {
        ResolutionGroup::hunyuan_for_base_size(self.image_base_size)
    }

    /// Human-readable variant string (`"hunyuan-image-3-instruct-distil"` or
    /// `"hunyuan-image-3-instruct"`).
    pub fn variant_name(&self) -> String {
        if self.cfg_distilled || self.use_meanflow {
            "hunyuan-image-3-instruct-distil".to_owned()
        } else {
            "hunyuan-image-3-instruct".to_owned()
        }
    }
}

fn val_usize(v: &Value) -> Option<usize> {
    v.as_u64()
        .map(|n| n as usize)
        .or_else(|| v.as_f64().filter(|f| *f >= 0.0 && f.fract() == 0.0).map(|f| f as usize))
}

fn val_f64(v: &Value) -> Option<f64> {
    v.as_f64()
}

fn cfg_usize(cfg: &tensorfs::format::Config, key: &str) -> Option<usize> {
    cfg.get(key).and_then(val_usize)
}

fn cfg_f64(cfg: &tensorfs::format::Config, key: &str) -> Option<f64> {
    cfg.get(key).and_then(val_f64)
}

/// One discrete `(height, width)` entry in Tencent's [`ResolutionGroup`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Resolution {
    pub height: usize,
    pub width: usize,
}

impl Resolution {
    pub const fn new(height: usize, width: usize) -> Self {
        Self { height, width }
    }

    /// Aspect ratio defined identically to Tencent's `Resolution.ratio = height / width`.
    #[inline]
    pub fn ratio(&self) -> f64 {
        self.height as f64 / self.width as f64
    }

    /// Width-over-height ratio (`width / height`), used for `aspect_ratio` clamp diagnostics.
    #[inline]
    pub fn width_over_height(&self) -> f64 {
        self.width as f64 / self.height as f64
    }
}

/// Tencent's discrete [`ResolutionGroup`] (33 base ratios on a `base_size / 16` step from
/// `1:4` to `4:1` plus 4 extra standard ratios `1024x768`, `1280x720`, `768x1024`, `720x1280`
/// = **37 ratios** total for `base_size = 1024`).
#[derive(Debug, Clone)]
pub struct ResolutionGroup {
    pub base_size: usize,
    pub step: usize,
    pub align: usize,
    pub data: Vec<Resolution>,
}

impl ResolutionGroup {
    /// Canonical Hunyuan-Image-3 resolution group (`base_size = 1024`, `align = 16`, 37 entries).
    pub fn hunyuan_1024() -> Self {
        Self::hunyuan_for_base_size(1024)
    }

    /// Build Tencent's `ResolutionGroup` for a given `base_size` (`align = 16`).
    pub fn hunyuan_for_base_size(base_size: usize) -> Self {
        let extras = if base_size == 1024 {
            vec![
                Resolution::new(1024, 768),
                Resolution::new(1280, 720),
                Resolution::new(768, 1024),
                Resolution::new(720, 1280),
            ]
        } else {
            Vec::new()
        };
        Self::new(base_size, None, 16, &extras)
    }

    /// Exact port of `tokenization_hunyuan_image_3.py::ResolutionGroup`.
    pub fn new(
        base_size: usize,
        step: Option<usize>,
        align: usize,
        extra_resolutions: &[Resolution],
    ) -> Self {
        let step = step.unwrap_or(base_size / 16).max(align);
        let min_h = base_size / 2;
        let min_w = base_size / 2;
        let max_h = base_size * 2;
        let max_w = base_size * 2;

        let mut resolutions = vec![Resolution::new(base_size, base_size)];

        let (mut cur_h, mut cur_w) = (base_size, base_size);
        while !(cur_h >= max_h && cur_w <= min_w) {
            cur_h = (cur_h + step).min(max_h);
            cur_w = cur_w.saturating_sub(step).max(min_w);
            resolutions.push(Resolution::new(
                cur_h / align * align,
                cur_w / align * align,
            ));
        }

        let (mut cur_h, mut cur_w) = (base_size, base_size);
        while !(cur_h <= min_h && cur_w >= max_w) {
            cur_h = cur_h.saturating_sub(step).max(min_h);
            cur_w = (cur_w + step).min(max_w);
            resolutions.push(Resolution::new(
                cur_h / align * align,
                cur_w / align * align,
            ));
        }

        resolutions.sort_by(|a, b| a.ratio().total_cmp(&b.ratio()));

        for &extra in extra_resolutions {
            let r = extra.ratio();
            if !resolutions.iter().any(|res| res.ratio() == r) {
                resolutions.push(extra);
            }
        }

        Self {
            base_size,
            step,
            align,
            data: resolutions,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    #[inline]
    pub fn get(&self, idx: usize) -> Option<Resolution> {
        self.data.get(idx).copied()
    }

    /// Nearest `(width, height)` for a requested `(width, height)` aspect ratio.
    pub fn get_target_size(&self, width: usize, height: usize) -> (usize, usize) {
        let (_, idx) = self.get_base_size_and_ratio_index(width, height);
        let r = self.data[idx];
        (r.width, r.height)
    }

    /// Return `(base_size, ratio_index)` minimizing `|data[i].ratio - height / width|`
    /// (breaking ties toward the lower index, matching `np.argmin`).
    pub fn get_base_size_and_ratio_index(&self, width: usize, height: usize) -> (usize, usize) {
        let target = height as f64 / (width.max(1) as f64);
        let mut best_idx = 0usize;
        let mut best_diff = f64::INFINITY;
        for (i, res) in self.data.iter().enumerate() {
            let diff = (res.ratio() - target).abs();
            if diff < best_diff {
                best_diff = diff;
                best_idx = i;
            }
        }
        (self.base_size, best_idx)
    }

    /// Widest supported `width / height` ratio (`4.0` for `base_size = 1024`).
    pub fn widest_w_over_h(&self) -> f64 {
        self.data
            .iter()
            .map(Resolution::width_over_height)
            .fold(0.0f64, f64::max)
    }

    /// Tallest (smallest) supported `width / height` ratio (`0.25` for `base_size = 1024`).
    pub fn tallest_w_over_h(&self) -> f64 {
        self.data
            .iter()
            .map(Resolution::width_over_height)
            .fold(f64::INFINITY, f64::min)
    }
}

/// Default denoising steps for Hunyuan-Image-3 (`8` for Distil / turbo, `50` for Instruct).
pub const fn default_steps(turbo: bool) -> usize {
    if turbo {
        HUNYUAN_DISTIL_STEPS
    } else {
        HUNYUAN_INSTRUCT_STEPS
    }
}

/// Default guidance scale for Hunyuan-Image-3 (`2.5`).
pub const fn default_guidance() -> f32 {
    HUNYUAN_DEFAULT_GUIDANCE
}

/// Parse an aspect ratio string (`"16:9"`, `"4x3"`) into scaled `(rw, rh)` integers for
/// [`ResolutionGroup::get_target_size`].
pub fn parse_aspect_ratio_wh(raw: &str) -> std::result::Result<(usize, usize), String> {
    let trimmed = raw.trim();
    let (w_s, h_s) = trimmed
        .split_once(':')
        .or_else(|| trimmed.split_once('x'))
        .ok_or_else(|| format!("invalid `aspect_ratio` {raw:?} (expected `W:H`)"))?;
    let w: f64 = w_s
        .trim()
        .parse()
        .map_err(|_| format!("invalid `aspect_ratio` width in {raw:?}"))?;
    let h: f64 = h_s
        .trim()
        .parse()
        .map_err(|_| format!("invalid `aspect_ratio` height in {raw:?}"))?;
    if !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 {
        return Err(format!("`aspect_ratio` {raw:?} must be positive"));
    }
    let scale = 1000.0;
    Ok((
        (w * scale).round().max(1.0) as usize,
        (h * scale).round().max(1.0) as usize,
    ))
}

/// Resolve expected output `(width, height)` for `Hunyuan-Image-3` given optional `aspect_ratio`
/// and `megapixels` (`0.25..=16.0`, default `4.0` MP, Owner decision 2026-12-18).
pub fn resolve_hunyuan_image_3_size(
    aspect_ratio: Option<&str>,
    megapixels: Option<f64>,
) -> std::result::Result<(u32, u32), String> {
    let rg = ResolutionGroup::hunyuan_1024();
    let (base_w, base_h) = match aspect_ratio {
        Some(ar) => {
            let (rw, rh) = parse_aspect_ratio_wh(ar)?;
            rg.get_target_size(rw, rh)
        }
        None => (1024, 1024),
    };
    let mp = megapixels.unwrap_or(strassen_media::aspect::DEFAULT_IMAGE_MEGAPIXELS);
    if !mp.is_finite() || mp <= 0.0 {
        return Err("`megapixels` must be finite and positive".into());
    }
    let clamped = mp.clamp(
        crate::pipeline::HUNYUAN_MIN_MEGAPIXELS,
        crate::pipeline::HUNYUAN_MAX_MEGAPIXELS,
    );
    if clamped > crate::pipeline::HUNYUAN_HIRES_THRESHOLD_MP {
        let (hw, hh) = crate::pipeline::compute_hires_canvas_size(base_w, base_h, clamped, 16);
        return Ok((hw as u32, hh as u32));
    }
    Ok((base_w as u32, base_h as u32))
}

/// Build a Stage-1 [`DryRunTape`] for one Hunyuan-Image-3 MoE decoder layer, explicitly modeling
/// the 64-expert MoE dynamic active-expert upper bound (`DynamicBound::MaxActiveExperts`, `cr-415`
/// D1) and persistent KV cache so values-free dry runs never undercount worst-case expert routing.
pub fn build_hunyuan_step_tape(
    cfg: &HunyuanImage3Config,
    batch: u32,
    total_seq_tokens: usize,
) -> DryRunTape {
    let b = batch.max(1) as usize;
    let seq = total_seq_tokens.max(1);
    let b_seq = b.saturating_mul(seq);
    let d = cfg.hidden_size;
    let q_heads = cfg.num_attention_heads;
    let kv_heads = cfg.num_key_value_heads;
    let hd = cfg.attention_head_dim;
    let ff = cfg.moe_intermediate_size;
    let topk = cfg.moe_topk.max(1);
    let max_active_experts = b_seq.saturating_mul(topk).min(cfg.num_experts.max(1));

    // Worst-case per-expert activation + streamed BF16 expert weight slab bytes
    // (gate_and_up `[2*ff, d]` + down `[d, ff]` + per-expert SwiGLU scratch).
    let avg_tokens_per_expert = (b_seq.saturating_mul(topk)).div_ceil(max_active_experts.max(1));
    let expert_weight_bytes = (3u64)
        .saturating_mul(ff as u64)
        .saturating_mul(d as u64)
        .saturating_mul(2);
    let expert_act_bytes = (avg_tokens_per_expert as u64)
        .saturating_mul((2 * ff + d) as u64)
        .saturating_mul(2);
    let bytes_per_expert = expert_weight_bytes.saturating_add(expert_act_bytes);

    let mut tape = DryRunTape::new("hunyuan_moe_decoder_layer");
    tape.record_op(
        TapeOp::new("input_rmsnorm", vec![vec![b_seq, d]], vec![vec![b_seq, d]], DType::Bf16)
            .with_release_after(4),
    );
    tape.record_op(
        TapeOp::new(
            "qkv_proj_gqa_sdpa",
            vec![vec![b_seq, d]],
            vec![
                vec![b, seq, q_heads, hd],
                vec![b, seq, kv_heads, hd],
                vec![b, seq, kv_heads, hd],
            ],
            DType::Bf16,
        )
        .with_release_after(2),
    );
    tape.record_op(
        TapeOp::new("o_proj_residual", vec![vec![b_seq, q_heads * hd]], vec![vec![b_seq, d]], DType::Bf16)
            .with_release_after(4),
    );
    tape.record_op(
        TapeOp::new(
            "shared_mlp_swiglu",
            vec![vec![b_seq, d]],
            vec![vec![b_seq, 2 * ff], vec![b_seq, d]],
            DType::Bf16,
        )
        .with_release_after(4),
    );
    tape.record_op(
        TapeOp::new(
            "moe_routed_experts",
            vec![vec![b_seq, d]],
            vec![vec![b_seq, d]],
            DType::Bf16,
        )
        .with_dynamic_bound(DynamicBound::MaxActiveExperts {
            routed_experts: topk,
            max_active_experts,
            bytes_per_expert,
        })
        .with_release_after(4),
    );

    // Persistent KV cache across all layers (`2 * num_layers * B * seq * kv_heads * hd * BF16`)
    // plus FP32 latent buffer.
    let kv_bytes = (cfg.num_hidden_layers as u64)
        .saturating_mul(b as u64)
        .saturating_mul(seq as u64)
        .saturating_mul(kv_heads as u64)
        .saturating_mul(hd as u64)
        .saturating_mul(4);
    let latent_bytes = (seq as u64)
        .saturating_mul(cfg.vae.latent_channels as u64)
        .saturating_mul(4);
    tape.set_persistent_bytes(kv_bytes.saturating_add(latent_bytes));
    tape
}

/// Structural heuristic identifying a `HunyuanImage3ForCausalMM` component in `cozytensors/1`.
pub fn looks_like_hunyuan_image_3_component(component: &Component) -> bool {
    if component
        .class
        .name
        .eq_ignore_ascii_case("HunyuanImage3ForCausalMM")
    {
        return true;
    }
    let has = |k: &str| component.tensors.iter().any(|t| t.key == k);
    has("model.wte.weight")
        && has("model.layers.0.mlp.gate.wg.weight")
        && has("model.layers.0.mlp.experts.0.gate_and_up_proj.weight")
        && has("patch_embed.model.0.weight")
        && has("final_layer.model.0.in_layers.0.weight")
        && has("vae.decoder.conv_in.weight")
}

/// Architecture wrapper implementing [`DitArchitecture`] for `ModelFamily::HunyuanImage3`.
#[derive(Debug, Clone)]
pub struct HunyuanImage3Model {
    pub config: HunyuanImage3Config,
}

impl HunyuanImage3Model {
    pub fn distil() -> Self {
        Self {
            config: HunyuanImage3Config::distil(),
        }
    }

    pub fn instruct() -> Self {
        Self {
            config: HunyuanImage3Config::instruct(),
        }
    }

    pub fn from_config(config: HunyuanImage3Config) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    pub fn from_component(component: &Component) -> Result<Self> {
        let config = HunyuanImage3Config::from_component(component)?;
        Ok(Self { config })
    }

    /// Build the full single-source-of-truth manifest (all loaded weights across transformer,
    /// experts, vision, image heads, embeddings, and 3D VAE).
    pub fn full_manifest(&self) -> strassen::weights::WeightManifest {
        let wl = WeightLoader::manifest();
        let _ = crate::pipeline::HunyuanImage3Pipeline::load_manifest_only(&wl, &self.config);
        wl.finish_manifest()
    }
}

impl DitArchitecture for HunyuanImage3Model {
    fn family(&self) -> &'static str {
        "hunyuan-image-3"
    }

    fn variant_name(&self) -> String {
        self.config.variant_name()
    }

    fn component_name(&self) -> &'static str {
        COMPONENT_NAME
    }

    fn class_names(&self) -> &'static [&'static str] {
        &["HunyuanImage3ForCausalMM"]
    }

    fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        self.full_manifest().to_expected_tensors()
    }

    fn block_groups(&self) -> Vec<BlockGroupSpec> {
        self.full_manifest().to_block_group_specs()
    }

    fn estimate_activation_bytes(&self, geom: &DenoiseGeometry) -> u64 {
        let patch_px = self.config.vae_downsample_factor.0 as u32 * self.config.patch_size as u32;
        let seq = geom.total_sequence_tokens(patch_px.max(1));
        let tape = build_hunyuan_step_tape(&self.config, geom.batch.max(1), seq);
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
        let d = self.config.hidden_size;
        let qkv_out = (self.config.num_attention_heads + 2 * self.config.num_key_value_heads)
            * self.config.attention_head_dim;
        let ff = self.config.moe_intermediate_size;
        let patch_px = self.config.vae_downsample_factor.0 as u32 * self.config.patch_size as u32;
        let seq_len = geom.total_sequence_tokens(patch_px.max(1));
        let p = format!("model.layers.{block_index}");
        let fused_quant = !matches!(lane, QuantLane::Bf16 | QuantLane::Fp16);

        BlockGraphSpec {
            block_index,
            name: format!("hunyuan_layer_{block_index}"),
            region_bytes: 0,
            estimated_ms: 8.0,
            ops: vec![
                BlockKernelOp::ModulatedNorm {
                    label: "input_layernorm".into(),
                    hidden_dim: d,
                    fused_with_quant: fused_quant,
                },
                BlockKernelOp::Linear {
                    label: "qkv_proj".into(),
                    lane,
                    weight_key: format!("{p}.self_attn.qkv_proj.weight"),
                    in_features: d,
                    out_features: qkv_out,
                },
                BlockKernelOp::QkRmsNormRope {
                    label: "rope2d_then_qk_rms".into(),
                    heads: self.config.num_attention_heads,
                    head_dim: self.config.attention_head_dim,
                    interleaved: false,
                },
                BlockKernelOp::Attention {
                    label: "hybrid_gqa_attn".into(),
                    heads: self.config.num_attention_heads,
                    head_dim: self.config.attention_head_dim,
                    seq_len,
                },
                BlockKernelOp::Linear {
                    label: "o_proj".into(),
                    lane,
                    weight_key: format!("{p}.self_attn.o_proj.weight"),
                    in_features: self.config.num_attention_heads * self.config.attention_head_dim,
                    out_features: d,
                },
                BlockKernelOp::ModulatedNorm {
                    label: "post_attention_layernorm".into(),
                    hidden_dim: d,
                    fused_with_quant: fused_quant,
                },
                BlockKernelOp::Linear {
                    label: "shared_gate_up".into(),
                    lane,
                    weight_key: format!("{p}.mlp.shared_mlp.gate_and_up_proj.weight"),
                    in_features: d,
                    out_features: 2 * ff,
                },
                BlockKernelOp::GatedMlpResidual {
                    label: "moe_swiglu".into(),
                    hidden_dim: d,
                    ff_dim: ff,
                },
                BlockKernelOp::Linear {
                    label: "shared_down".into(),
                    lane,
                    weight_key: format!("{p}.mlp.shared_mlp.down_proj.weight"),
                    in_features: ff,
                    out_features: d,
                },
            ],
        }
    }
}
