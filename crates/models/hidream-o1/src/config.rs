//! HiDream-O1-Image (`Qwen3VLForConditionalGeneration` pixel-space UiT) configuration,
//! checkpoint inspection, quant-lane policy, and [`DitArchitecture`] implementation.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use strassen::internal::graph::{BlockGraphSpec, BlockKernelOp};
use strassen::QuantLane;
use strassen::internal::models::{
    BlockGroupSpec, DenoiseGeometry, DitArchitecture, ExpectedTensor,
};
use strassen::plan::{DevicePrepPlan, DryRunTape, DynamicBound, OfflineUnknownResolver, TapeOp};
use strassen::tensor::DType;
use strassen::weights::{WeightLoader, WeightManifest};
use strassen::{Error, Result};
use tensorfs::format::Component;

use crate::model::HiDreamO1Weights;

/// Primary `cozytensors/1` component name for HiDream-O1.
pub const HIDREAM_O1_COMPONENT_NAME: &str = "model";

/// Upstream HuggingFace / TensorFS class name (`crates/tensorfs/families/hidream-o1.json`).
pub const HIDREAM_O1_CLASS_NAME: &str = "Qwen3VLForConditionalGeneration";

/// Canonical loaded tensor count (all `759` checkpoint keys minus unused `lm_head.weight`).
pub const HIDREAM_O1_LOADED_TENSORS: usize = 758;

/// Canonical checkpoint tensor count including unused `lm_head.weight`.
pub const HIDREAM_O1_CKPT_TENSORS: usize = 759;

/// Unused LM head key intentionally skipped during loading.
pub const HIDREAM_O1_UNUSED_LM_HEAD_KEY: &str = "lm_head.weight";

/// Pixel-space RGB patch size (`32 × 32 × 3 = 3072`).
pub const HIDREAM_O1_PATCH: usize = 32;

/// Upstream initial Gaussian noise scale (`8.0` for Full / Dev Euler).
pub const HIDREAM_O1_NOISE_SCALE: f32 = 8.0;

/// Dev Flash sampler noise scale (`7.5`).
pub const HIDREAM_O1_DEV_FLASH_NOISE_SCALE: f32 = 7.5;

/// Dev Flash sampler standard-deviation clip multiplier (`2.5`).
pub const HIDREAM_O1_DEV_FLASH_CLIP: f32 = 2.5;

/// Fixed M-RoPE starting coordinate for target image patches (`get_rope_index_fix_point`).
pub const HIDREAM_O1_FIX_POINT: usize = 4096;

/// Vision tower condition image side budget for `<= 4` references (`384`).
pub const HIDREAM_O1_CONDITION_IMAGE_SIZE: usize = 384;

/// Minimum sigma clamp used when converting clean-image prediction `x0` to flow velocity `v`.
pub const HIDREAM_O1_T_EPS: f32 = 1e-3;

/// Fraction of Full-model denoising steps that apply CFG when `guidance_interval = true`.
pub const HIDREAM_O1_GUIDED: f64 = 0.8;

/// Maximum number of largest layout boxes drawn onto the layout canvas.
pub const HIDREAM_O1_MAX_BOXES: usize = 5;

/// Maximum reference pictures admitted per request (`packages/hidream-o1`).
pub const HIDREAM_O1_MAX_PICTURES: usize = 10;

/// 1 Megapixel = `1024^2 = 1_048_576` pixels.
pub const HIDREAM_O1_MP: usize = 1 << 20;

/// Native output pixel budget (`4.0 MP`, e.g. `2048×2048`).
pub const HIDREAM_O1_NATIVE_MEGAPIXELS: f64 = strassen_media::aspect::DEFAULT_IMAGE_MEGAPIXELS;

/// Minimum supported output megapixels (`2560 × 1440 / 1024^2 ≈ 3.515625`).
pub const HIDREAM_O1_MIN_MEGAPIXELS: f64 = (2560.0 * 1440.0) / (1_048_576.0);

/// Maximum supported output megapixels (`4.0`).
pub const HIDREAM_O1_MAX_MEGAPIXELS: f64 = 4.0;

/// Minimum / maximum output image side in pixels (`[256, 4096]`, multiples of `32`).
pub const HIDREAM_O1_MIN_SIDE: u32 = 256;
pub const HIDREAM_O1_MAX_SIDE: u32 = 4096;

/// Default step counts for Full (`50`) and Dev (`28`).
pub const HIDREAM_O1_FULL_STEPS: usize = 50;
pub const HIDREAM_O1_DEV_STEPS: usize = 28;

/// Default CFG guidance scale for Full (`5.0`) and clamped bounds `[1.0, 20.0]`.
pub const HIDREAM_O1_DEFAULT_GUIDANCE: f32 = 5.0;
pub const HIDREAM_O1_MIN_GUIDANCE: f32 = 1.0;
pub const HIDREAM_O1_MAX_GUIDANCE: f32 = 20.0;

/// Full-model UniPC sigma shifts: `3.0` (T2I / 1-ref) vs `1.0` (`>= 2` refs or layout boxes).
pub const HIDREAM_O1_FULL_SHIFT: f64 = 3.0;
pub const HIDREAM_O1_SUBJECT_SHIFT: f64 = 1.0;

/// Upstream special tokens & unconditional caption.
pub const HIDREAM_O1_BOI_TOKEN: &str = "<|boi_token|>";
pub const HIDREAM_O1_TMS_TOKEN: &str = "<|tms_token|>";
pub const HIDREAM_O1_IMAGE_PAD_TOKEN: &str = "<|image_pad|>";
pub const HIDREAM_O1_VISION_START_TOKEN: &str = "<|vision_start|>";
pub const HIDREAM_O1_VISION_END_TOKEN: &str = "<|vision_end|>";
pub const HIDREAM_O1_IM_START_TOKEN: &str = "<|im_start|>";
pub const HIDREAM_O1_IM_END_TOKEN: &str = "<|im_end|>";
pub const HIDREAM_O1_UNCONDITIONAL: &str = " ";

/// Checkpoint variant of HiDream-O1-Image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum HiDreamO1Variant {
    /// `hidream-ai/hidream-o1` (50 UniPC steps, CFG 5.0 with limited-interval guidance).
    Full,
    /// `hidream-ai/hidream-o1-dev` (28 distilled steps, no CFG, Flash / Euler).
    Dev,
    /// Non-canonical / synthetic test configuration.
    Custom,
}

/// Qwen3-VL-8B text decoder configuration inside HiDream-O1.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HiDreamO1TextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub mrope_section: [usize; 3],
}

impl HiDreamO1TextConfig {
    /// Canonical Qwen3-VL-8B text config shipped in HiDream-O1.
    pub fn canonical() -> Self {
        Self {
            vocab_size: 151_936,
            hidden_size: 4096,
            intermediate_size: 12_288,
            num_hidden_layers: 36,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            head_dim: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 5_000_000.0,
            mrope_section: [24, 20, 20],
        }
    }

    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    pub fn validate(&self) -> Result<()> {
        if self.vocab_size == 0
            || self.hidden_size == 0
            || self.intermediate_size == 0
            || self.num_hidden_layers == 0
            || self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || self.head_dim == 0
        {
            return Err(Error::Config(
                "HiDreamO1TextConfig: all dimensions must be positive".into(),
            ));
        }
        if !self
            .num_attention_heads
            .is_multiple_of(self.num_key_value_heads)
        {
            return Err(Error::Config(format!(
                "HiDreamO1TextConfig: num_attention_heads ({}) must be a multiple of num_key_value_heads ({})",
                self.num_attention_heads, self.num_key_value_heads
            )));
        }
        if !self.head_dim.is_multiple_of(2) {
            return Err(Error::Config(format!(
                "HiDreamO1TextConfig: head_dim ({}) must be even",
                self.head_dim
            )));
        }
        let mrope_sum: usize = self.mrope_section.iter().sum();
        if mrope_sum != self.head_dim / 2 {
            return Err(Error::Config(format!(
                "HiDreamO1TextConfig: sum(mrope_section) ({mrope_sum}) != head_dim / 2 ({})",
                self.head_dim / 2
            )));
        }
        Ok(())
    }
}

/// Qwen3-VL ViT vision encoder + DeepStack merger configuration inside HiDream-O1.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HiDreamO1VisionConfig {
    pub hidden_size: usize,
    pub num_heads: usize,
    pub intermediate_size: usize,
    pub depth: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub in_channels: usize,
    pub spatial_merge_size: usize,
    pub num_position_embeddings: usize,
    pub deepstack_visual_indexes: Vec<usize>,
    pub out_hidden_size: usize,
    pub layer_norm_eps: f32,
    pub rope_theta: f64,
    pub condition_image_size: usize,
}

impl HiDreamO1VisionConfig {
    /// Canonical Qwen3-VL ViT vision config shipped in HiDream-O1.
    pub fn canonical() -> Self {
        Self {
            hidden_size: 1152,
            num_heads: 16,
            intermediate_size: 4304,
            depth: 27,
            patch_size: 16,
            temporal_patch_size: 2,
            in_channels: 3,
            spatial_merge_size: 2,
            num_position_embeddings: 2304,
            deepstack_visual_indexes: vec![8, 16, 24],
            out_hidden_size: 4096,
            layer_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            condition_image_size: HIDREAM_O1_CONDITION_IMAGE_SIZE,
        }
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    pub fn patch_in_features(&self) -> usize {
        self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size
    }

    pub fn merged_hidden_size(&self) -> usize {
        self.hidden_size * self.spatial_merge_size * self.spatial_merge_size
    }

    pub fn num_grid_per_side(&self) -> usize {
        self.num_position_embeddings.isqrt()
    }

    pub fn validate(&self) -> Result<()> {
        if self.hidden_size == 0
            || self.num_heads == 0
            || self.intermediate_size == 0
            || self.depth == 0
            || self.patch_size == 0
            || self.temporal_patch_size == 0
            || self.in_channels == 0
            || self.spatial_merge_size == 0
            || self.out_hidden_size == 0
        {
            return Err(Error::Config(
                "HiDreamO1VisionConfig: all dimensions must be positive".into(),
            ));
        }
        if !self.hidden_size.is_multiple_of(self.num_heads) {
            return Err(Error::Config(format!(
                "HiDreamO1VisionConfig: hidden_size ({}) must be divisible by num_heads ({})",
                self.hidden_size, self.num_heads
            )));
        }
        let hd = self.head_dim();
        if !hd.is_multiple_of(4) {
            return Err(Error::Config(format!(
                "HiDreamO1VisionConfig: head_dim ({hd}) must be divisible by 4 for 2D RoPE"
            )));
        }
        let side = self.num_grid_per_side();
        if side == 0 || side * side != self.num_position_embeddings {
            return Err(Error::Config(format!(
                "HiDreamO1VisionConfig: num_position_embeddings ({}) must be a positive perfect square",
                self.num_position_embeddings
            )));
        }
        for &idx in &self.deepstack_visual_indexes {
            if idx >= self.depth {
                return Err(Error::Config(format!(
                    "HiDreamO1VisionConfig: deepstack index {idx} >= depth ({})",
                    self.depth
                )));
            }
        }
        Ok(())
    }
}

/// Complete architectural configuration for HiDream-O1-Image.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HiDreamO1Config {
    pub variant: HiDreamO1Variant,
    pub text: HiDreamO1TextConfig,
    pub vision: HiDreamO1VisionConfig,
    pub patch_size: usize,
    pub timestep_frequencies: usize,
    pub x_bottleneck_dim: usize,
}

impl HiDreamO1Config {
    /// Canonical HiDream-O1-Image (Full) configuration.
    pub fn full() -> Self {
        Self::canonical(HiDreamO1Variant::Full)
    }

    /// Canonical HiDream-O1-Image-Dev configuration.
    pub fn dev() -> Self {
        Self::canonical(HiDreamO1Variant::Dev)
    }

    fn canonical(variant: HiDreamO1Variant) -> Self {
        let text = HiDreamO1TextConfig::canonical();
        let vision = HiDreamO1VisionConfig::canonical();
        let x_bottleneck_dim = text.hidden_size / 4;
        Self {
            variant,
            text,
            vision,
            patch_size: HIDREAM_O1_PATCH,
            timestep_frequencies: 256,
            x_bottleneck_dim,
        }
    }

    /// Small synthetic configuration for fast deterministic CPU end-to-end tests.
    #[cfg(test)]
    pub fn tiny_for_tests() -> Self {
        Self {
            variant: HiDreamO1Variant::Custom,
            text: HiDreamO1TextConfig {
                vocab_size: 128,
                hidden_size: 64,
                intermediate_size: 128,
                num_hidden_layers: 4,
                num_attention_heads: 4,
                num_key_value_heads: 2,
                head_dim: 16,
                rms_norm_eps: 1e-6,
                rope_theta: 5_000_000.0,
                mrope_section: [4, 2, 2],
            },
            vision: HiDreamO1VisionConfig {
                hidden_size: 32,
                num_heads: 2,
                intermediate_size: 64,
                depth: 4,
                patch_size: 4,
                temporal_patch_size: 2,
                in_channels: 3,
                spatial_merge_size: 2,
                num_position_embeddings: 16, // 4x4
                deepstack_visual_indexes: vec![0, 1, 2],
                out_hidden_size: 64,
                layer_norm_eps: 1e-6,
                rope_theta: 10_000.0,
                condition_image_size: 16,
            },
            patch_size: 8,
            timestep_frequencies: 16,
            x_bottleneck_dim: 16,
        }
    }

    /// Raw pixel patch dimension (`3 * patch_size * patch_size`, `3072` canonically).
    pub fn patch_dim(&self) -> usize {
        3 * self.patch_size * self.patch_size
    }

    pub fn validate(&self) -> Result<()> {
        self.text.validate()?;
        self.vision.validate()?;
        if self.patch_size == 0 || self.x_bottleneck_dim == 0 || self.timestep_frequencies == 0 {
            return Err(Error::Config(
                "HiDreamO1Config: patch_size, x_bottleneck_dim, and timestep_frequencies must be positive"
                    .into(),
            ));
        }
        if !self.timestep_frequencies.is_multiple_of(2) {
            return Err(Error::Config(format!(
                "HiDreamO1Config: timestep_frequencies ({}) must be even",
                self.timestep_frequencies
            )));
        }
        if self.vision.out_hidden_size != self.text.hidden_size {
            return Err(Error::Config(format!(
                "HiDreamO1Config: vision.out_hidden_size ({}) != text.hidden_size ({})",
                self.vision.out_hidden_size, self.text.hidden_size
            )));
        }
        Ok(())
    }

    /// Infer [`HiDreamO1Config`] from a `cozytensors/1` `"model"` [`Component`].
    pub fn from_component(component: &Component) -> Result<Self> {
        let is_composed = component
            .assets
            .contains_key(strassen::internal::weights::COMPOSED_ADAPTER_GRAPH_ASSET);
        let mut shapes: BTreeMap<&str, &[u64]> = BTreeMap::new();
        for t in &component.tensors {
            shapes.insert(t.key.as_str(), t.shape.as_slice());
        }
        let get_shape = |key: &str| {
            if let Some(&s) = shapes.get(key) {
                return Some(s);
            }
            if is_composed
                && let Some(alias) = strassen::internal::weights::base_layer_alias_key(key)
            {
                return shapes.get(alias.as_str()).copied();
            }
            None
        };

        let mut cfg = Self::full();

        if let Some(&[vocab, hidden]) = get_shape("model.language_model.embed_tokens.weight") {
            cfg.text.vocab_size = vocab as usize;
            cfg.text.hidden_size = hidden as usize;
            cfg.vision.out_hidden_size = hidden as usize;
        }
        if let Some(&[q_out, _]) = get_shape("model.language_model.layers.0.self_attn.q_proj.weight")
            && let Some(&[k_out, _]) =
                get_shape("model.language_model.layers.0.self_attn.k_proj.weight")
            && let Some(&[hd]) = get_shape("model.language_model.layers.0.self_attn.q_norm.weight")
            && hd > 0
        {
            cfg.text.head_dim = hd as usize;
            cfg.text.num_attention_heads = (q_out / hd) as usize;
            cfg.text.num_key_value_heads = (k_out / hd) as usize;
        }
        if let Some(&[inter, _]) = get_shape("model.language_model.layers.0.mlp.gate_proj.weight") {
            cfg.text.intermediate_size = inter as usize;
        }
        let mut num_layers = 0usize;
        while get_shape(
            format!("model.language_model.layers.{num_layers}.input_layernorm.weight").as_str(),
        )
        .is_some()
        {
            num_layers += 1;
        }
        if num_layers > 0 {
            cfg.text.num_hidden_layers = num_layers;
        }

        if let Some(&[bn, patch_dim]) = get_shape("model.x_embedder.proj1.weight") {
            cfg.x_bottleneck_dim = bn as usize;
            if (patch_dim as usize).is_multiple_of(3) {
                let side = ((patch_dim as usize) / 3).isqrt();
                if side > 0 && side * side * 3 == patch_dim as usize {
                    cfg.patch_size = side;
                }
            }
        }
        if let Some(&[_, t_freq]) = get_shape("model.t_embedder1.mlp.0.weight") {
            cfg.timestep_frequencies = t_freq as usize;
        }

        // Vision tower dims
        if let Some(&[v_hid, in_c, t_p, p_h, _p_w]) =
            get_shape("model.visual.patch_embed.proj.weight")
        {
            cfg.vision.hidden_size = v_hid as usize;
            cfg.vision.in_channels = in_c as usize;
            cfg.vision.temporal_patch_size = t_p as usize;
            cfg.vision.patch_size = p_h as usize;
        }
        if let Some(&[num_pos, _]) = get_shape("model.visual.pos_embed.weight") {
            cfg.vision.num_position_embeddings = num_pos as usize;
        }
        if let Some(&[v_inter, _]) = get_shape("model.visual.blocks.0.mlp.linear_fc1.weight") {
            cfg.vision.intermediate_size = v_inter as usize;
        }
        let mut v_depth = 0usize;
        while get_shape(format!("model.visual.blocks.{v_depth}.norm1.weight").as_str()).is_some() {
            v_depth += 1;
        }
        if v_depth > 0 {
            cfg.vision.depth = v_depth;
        }
        if let Some(&[merged, _]) = get_shape("model.visual.merger.linear_fc1.weight")
            && cfg.vision.hidden_size > 0
            && (merged as usize).is_multiple_of(cfg.vision.hidden_size)
        {
            let m_sq = (merged as usize) / cfg.vision.hidden_size;
            let m = m_sq.isqrt();
            if m > 0 && m * m == m_sq {
                cfg.vision.spatial_merge_size = m;
            }
        }
        let mut ds_count = 0usize;
        while get_shape(
            format!("model.visual.deepstack_merger_list.{ds_count}.norm.weight").as_str(),
        )
        .is_some()
        {
            ds_count += 1;
        }
        if ds_count != cfg.vision.deepstack_visual_indexes.len() {
            cfg.vision.deepstack_visual_indexes = (0..ds_count).collect();
        }

        // Read optional JSON config overrides from `component.config`.
        if let Some(text_cfg) = component.config.get("text_config").and_then(|v| v.as_object()) {
            if let Some(eps) = text_cfg.get("rms_norm_eps").and_then(|v| v.as_f64()) {
                cfg.text.rms_norm_eps = eps as f32;
            }
            if let Some(theta) = text_cfg
                .get("rope_theta")
                .and_then(|v| v.as_f64())
                .or_else(|| {
                    text_cfg
                        .get("rope_parameters")
                        .and_then(|p| p.get("rope_theta"))
                        .and_then(|v| v.as_f64())
                })
            {
                cfg.text.rope_theta = theta;
            }
            if let Some(sec) = text_cfg
                .get("rope_scaling")
                .and_then(|p| p.get("mrope_section"))
                .or_else(|| {
                    text_cfg
                        .get("rope_parameters")
                        .and_then(|p| p.get("mrope_section"))
                })
                .and_then(|v| v.as_array())
                && sec.len() == 3
                && let (Some(a), Some(b), Some(c)) = (
                    sec[0].as_u64(),
                    sec[1].as_u64(),
                    sec[2].as_u64(),
                )
            {
                cfg.text.mrope_section = [a as usize, b as usize, c as usize];
            }
        }
        if let Some(vis_cfg) = component
            .config
            .get("vision_config")
            .and_then(|v| v.as_object())
        {
            if let Some(nh) = vis_cfg.get("num_heads").and_then(|v| v.as_u64()) {
                cfg.vision.num_heads = nh as usize;
            }
            if let Some(ds) = vis_cfg
                .get("deepstack_visual_indexes")
                .and_then(|v| v.as_array())
            {
                let idxs: Vec<usize> = ds
                    .iter()
                    .filter_map(|v| v.as_u64().map(|x| x as usize))
                    .collect();
                if idxs.len() == ds_count {
                    cfg.vision.deepstack_visual_indexes = idxs;
                }
            }
        }

        // If tiny/custom head_dim changed without JSON mrope_section, pick balanced split.
        if cfg.text.mrope_section.iter().sum::<usize>() != cfg.text.head_dim / 2 {
            let half = cfg.text.head_dim / 2;
            let h = half / 3;
            let w = half / 3;
            let t = half - h - w;
            cfg.text.mrope_section = [t, h, w];
        }
        if !cfg.vision.hidden_size.is_multiple_of(cfg.vision.num_heads)
            || !(cfg.vision.hidden_size / cfg.vision.num_heads).is_multiple_of(4)
        {
            // Fallback for tiny test checkpoints where vision_config wasn't populated.
            for cand in [16usize, 8, 4, 2, 1] {
                if cfg.vision.hidden_size.is_multiple_of(cand)
                    && (cfg.vision.hidden_size / cand).is_multiple_of(4)
                {
                    cfg.vision.num_heads = cand;
                    break;
                }
            }
        }

        if cfg.text.hidden_size != 4096 || cfg.text.num_hidden_layers != 36 {
            cfg.variant = HiDreamO1Variant::Custom;
        }

        cfg.validate()?;
        Ok(cfg)
    }
}

/// Structural heuristic identifying a HiDream-O1-Image `"model"` component.
pub fn looks_like_hidream_o1_component(component: &Component) -> bool {
    let has = |key: &str| {
        strassen::internal::weights::resolve_component_tensor(component, key).is_some()
    };
    has("model.x_embedder.proj1.weight")
        && has("model.t_embedder1.mlp.0.weight")
        && has("model.final_layer2.linear.weight")
        && has("model.language_model.layers.0.self_attn.q_proj.weight")
        && has("model.visual.patch_embed.proj.weight")
}

/// Per-tensor quant lane rule matching `packages/hidream-o1/hidream_o1/quantize.py`:
/// `q_proj`, `k_proj`, `gate_proj`, `up_proj` in decoder layers are quantizable; `v_proj`,
/// `o_proj`, `down_proj`, embedders, pixel head, and vision tower stay BF16.
pub fn hidream_o1_tensor_quantizable(key: &str) -> bool {
    key.starts_with("model.language_model.layers.")
        && (key.ends_with(".self_attn.q_proj.weight")
            || key.ends_with(".self_attn.k_proj.weight")
            || key.ends_with(".mlp.gate_proj.weight")
            || key.ends_with(".mlp.up_proj.weight"))
}

/// Default denoising steps for HiDream-O1 (`28` for Dev/turbo, `50` for Full).
pub const fn default_steps(turbo: bool) -> usize {
    if turbo {
        HIDREAM_O1_DEV_STEPS
    } else {
        HIDREAM_O1_FULL_STEPS
    }
}

/// Default guidance scale for HiDream-O1 (`0.0` for Dev/turbo, `5.0` for Full).
pub const fn default_guidance(turbo: bool) -> f32 {
    if turbo {
        0.0
    } else {
        HIDREAM_O1_DEFAULT_GUIDANCE
    }
}

/// Parse an aspect ratio string (`"16:9"` or positive float `"1.5"`) into a finite positive `W / H` ratio.
pub fn parse_aspect_ratio_f64(raw: &str) -> std::result::Result<f64, String> {
    let s = raw.trim();
    if let Some((w_str, h_str)) = s.split_once(':') {
        let w: f64 = w_str
            .trim()
            .parse()
            .map_err(|_| format!("invalid `aspect_ratio` {s:?}"))?;
        let h: f64 = h_str
            .trim()
            .parse()
            .map_err(|_| format!("invalid `aspect_ratio` {s:?}"))?;
        if !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 {
            return Err(format!("invalid `aspect_ratio` {s:?}"));
        }
        return Ok(w / h);
    }
    let f: f64 = s
        .parse()
        .map_err(|_| format!("invalid `aspect_ratio` {s:?}"))?;
    if !f.is_finite() || f <= 0.0 {
        return Err(format!("invalid `aspect_ratio` {s:?}"));
    }
    Ok(f)
}

/// Resolve default T2I `(width, height)` for HiDream-O1 given optional `aspect_ratio` and `megapixels`.
pub fn resolve_hidream_o1_size(
    aspect_ratio: Option<&str>,
    megapixels: Option<f64>,
) -> std::result::Result<(u32, u32), String> {
    let ratio = match aspect_ratio {
        Some(ar) if !ar.trim().is_empty() => Some(parse_aspect_ratio_f64(ar)?),
        _ => None,
    };
    Ok(crate::layout::t2i_default_size(ratio, megapixels))
}

/// Build a Stage-1 [`DryRunTape`] for one HiDream-O1 pixel-space UiT decoder layer, explicitly
/// modeling Full HiDream-O1's limited-interval CFG regime transition (`DynamicBound::RegimeTransition`
/// — 2-branch CFG prefix/KV for first 80% of steps vs 1-branch tail, `cr-415` D1).
pub fn build_hidream_o1_step_tape(
    cfg: &HiDreamO1Config,
    batch: u32,
    height: u32,
    width: u32,
    text_tokens: u32,
    ref_tokens: u32,
) -> DryRunTape {
    let patch = cfg.patch_size.max(1) as u32;
    let img_tokens = ((height.div_ceil(patch)) as usize)
        .saturating_mul((width.div_ceil(patch)) as usize)
        .max(1);
    let denoise_seq = 1usize
        .saturating_add(img_tokens)
        .saturating_add(ref_tokens as usize);
    let b = batch.max(1) as usize;
    let b_seq = b.saturating_mul(denoise_seq);
    let d = cfg.text.hidden_size;
    let q_dim = cfg.text.q_dim();
    let kv_dim = cfg.text.kv_dim();
    let ff = cfg.text.intermediate_size;
    let prefix_tokens = (text_tokens.max(64)) as usize;

    // Persistent cached causal prefix KV across all 36 layers for branch 0 (cond), plus
    // dynamic RegimeTransition extra bytes for the 2nd CFG branch during the guided interval.
    let single_branch_kv_bytes = (cfg.text.num_hidden_layers as u64)
        .saturating_mul(prefix_tokens as u64)
        .saturating_mul(kv_dim as u64)
        .saturating_mul(4); // K + V BF16
    let patch_buf_bytes = (img_tokens as u64)
        .saturating_mul(cfg.patch_dim() as u64)
        .saturating_mul(4);

    let mut tape = DryRunTape::new("hidream_o1_uit_decoder_layer");
    tape.record_op(
        TapeOp::new(
            "qkv_proj_gqa_mrope",
            vec![vec![b_seq, d]],
            vec![vec![b_seq, q_dim], vec![b_seq, kv_dim], vec![b_seq, kv_dim]],
            DType::Bf16,
        )
        .with_release_after(2),
    );
    let mut attn_op = TapeOp::new(
        "gqa_sdpa_static_prefix",
        vec![vec![b_seq, q_dim]],
        vec![vec![b_seq, q_dim]],
        DType::Bf16,
    )
    .with_release_after(3);
    if cfg.variant != HiDreamO1Variant::Dev {
        let transition_step =
            (HIDREAM_O1_GUIDED * (HIDREAM_O1_FULL_STEPS as f64)).round_ties_even() as usize;
        attn_op = attn_op.with_dynamic_bound(DynamicBound::RegimeTransition {
            regime_name: "limited_interval_cfg_2branch".into(),
            transition_step,
            worst_case_batch: 2,
            extra_bytes: single_branch_kv_bytes,
        });
    }
    tape.record_op(attn_op);
    tape.record_op(
        TapeOp::new("o_proj_residual", vec![vec![b_seq, q_dim]], vec![vec![b_seq, d]], DType::Bf16)
            .with_release_after(4),
    );
    tape.record_op(
        TapeOp::new(
            "swiglu_mlp",
            vec![vec![b_seq, d]],
            vec![vec![b_seq, ff], vec![b_seq, ff], vec![b_seq, d]],
            DType::Bf16,
        )
        .with_release_after(4),
    );
    tape.set_persistent_bytes(single_branch_kv_bytes.saturating_add(patch_buf_bytes));
    tape
}

/// [`DitArchitecture`] implementation for HiDream-O1-Image (`ModelFamily::HiDreamO1`).
#[derive(Debug, Clone)]
pub struct HiDreamO1Model {
    pub config: HiDreamO1Config,
}

impl HiDreamO1Model {
    pub fn new(config: HiDreamO1Config) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    pub fn full() -> Self {
        Self {
            config: HiDreamO1Config::full(),
        }
    }

    pub fn dev() -> Self {
        Self {
            config: HiDreamO1Config::dev(),
        }
    }

    pub fn from_component(component: &Component) -> Result<Self> {
        Self::new(HiDreamO1Config::from_component(component)?)
    }

    /// Single-source-of-truth [`WeightManifest`] generated by running
    /// [`HiDreamO1Weights::load`] over `WeightLoader::manifest()`.
    pub fn weight_manifest(&self) -> WeightManifest {
        let w = WeightLoader::manifest();
        let _ = HiDreamO1Weights::load(&self.config, &w)
            .expect("valid HiDreamO1Config manifest load");
        w.finish_manifest()
    }
}

impl DitArchitecture for HiDreamO1Model {
    fn family(&self) -> &'static str {
        "hidream-o1"
    }

    fn variant_name(&self) -> String {
        match self.config.variant {
            HiDreamO1Variant::Full => "hidream-o1".to_owned(),
            HiDreamO1Variant::Dev => "hidream-o1-dev".to_owned(),
            HiDreamO1Variant::Custom => format!(
                "hidream-o1-custom-{}d-{}l",
                self.config.text.hidden_size, self.config.text.num_hidden_layers
            ),
        }
    }

    fn component_name(&self) -> &'static str {
        HIDREAM_O1_COMPONENT_NAME
    }

    fn class_names(&self) -> &'static [&'static str] {
        &[HIDREAM_O1_CLASS_NAME]
    }

    fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        self.weight_manifest().to_expected_tensors()
    }

    fn block_groups(&self) -> Vec<BlockGroupSpec> {
        self.weight_manifest().to_block_group_specs()
    }

    fn estimate_activation_bytes(&self, geom: &DenoiseGeometry) -> u64 {
        let tape = build_hidream_o1_step_tape(
            &self.config,
            geom.batch.max(1),
            geom.height,
            geom.width,
            geom.text_tokens,
            geom.reference_tokens,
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
        let patch = self.config.patch_size as u32;
        let seq_len = 1 + geom.latent_tokens(patch) + (geom.reference_tokens as usize);
        let d = self.config.text.hidden_size;
        let q_dim = self.config.text.q_dim();
        let kv_dim = self.config.text.kv_dim();
        let ff = self.config.text.intermediate_size;
        let heads = self.config.text.num_attention_heads;
        let head_dim = self.config.text.head_dim;
        let prefix = format!("model.language_model.layers.{block_index}");
        let lin = |label: &str, suf: &str, inf: usize, outf: usize, quant: bool| {
            let key = format!("{prefix}.{suf}");
            BlockKernelOp::Linear {
                label: label.into(),
                weight_key: key,
                in_features: inf,
                out_features: outf,
                lane: if quant { lane } else { QuantLane::Bf16 },
            }
        };
        let ops = vec![
            lin("q_proj", "self_attn.q_proj.weight", d, q_dim, true),
            lin("k_proj", "self_attn.k_proj.weight", d, kv_dim, true),
            lin("v_proj", "self_attn.v_proj.weight", d, kv_dim, false),
            BlockKernelOp::QkRmsNormRope {
                label: "qk_rmsnorm_mrope".into(),
                heads,
                head_dim,
                interleaved: false,
            },
            BlockKernelOp::Attention {
                label: "gqa_sdpa_static_prefix".into(),
                heads,
                head_dim,
                seq_len,
            },
            lin("o_proj", "self_attn.o_proj.weight", q_dim, d, false),
            lin("gate_proj", "mlp.gate_proj.weight", d, ff, true),
            lin("up_proj", "mlp.up_proj.weight", d, ff, true),
            lin("down_proj", "mlp.down_proj.weight", ff, d, false),
        ];
        let q_bpe: u64 = match lane {
            QuantLane::Int8ConvRot | QuantLane::Fp8Rowwise | QuantLane::Nvfp4 => 1,
            _ => 2,
        };
        let quant_elems = (d * q_dim + d * kv_dim + 2 * d * ff) as u64;
        let bf16_elems = (d * kv_dim + q_dim * d + ff * d + 2 * d + 2 * head_dim) as u64;
        let region_bytes = quant_elems * q_bpe + bf16_elems * 2;
        BlockGraphSpec {
            block_index,
            name: format!("language_model.layers.{block_index}"),
            region_bytes,
            estimated_ms: 12.0,
            ops,
        }
    }
}
