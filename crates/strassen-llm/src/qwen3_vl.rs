//! Qwen3-VL multimodal vision tower + text decoder (`cr-445` Milestone 2).
//!
//! Direct port of `llama.cpp b13235`:
//! - `tools/mtmd/models/qwen3vl.cpp` (vision tower, dual patch conv `0`+`1`, `group_2x2` +
//!   `patch_bias`, align-corners bilinear `position_grid`, optional `pre_ln`, depth blocks with
//!   biased QKV + 2D vision RoPE + valid dense attention + MLP, DeepStack extraction at exact
//!   `deepstack_target(i)` indices with post-merge `deepstack_norm` + `gelu_projector`, and final
//!   `post_ln` + `merge_four` + `gelu_projector`).
//! - `tools/mtmd/mtmd-image.cpp` & `tools/mtmd/mtmd-helper.cpp` (`smart_resize` to `2 * patch`
//!   within pixel bounds, interleaved group timestamps, vision delimiters, paired-frame still
//!   duplication `(f0, f1)`, short final pair frame repeat, exact merged row counts, and
//!   4-component tower positions).
//! - `src/models/qwen3vl.cpp` (Qwen3 backbone with interleaved 3-axis M-RoPE from `p.ids()`,
//!   `o.tap("l_out", Some(i), x)`, DeepStack injection `t.deepstack(i)` ONLY at valid media
//!   positions + `o.tap("deepstack_out", Some(i), x)`, `result_norm`, and optional logits with
//!   `-inf` mask for missing low vocab IDs per `qwen3vl.cpp:170-188`).
//!
//! Strictly `#![forbid(unsafe_code)]` and depends only on `strassen::prelude::*` + `serde`.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use strassen::prelude::*;

/// Default Qwen3-VL special vision boundary and placeholder token IDs.
pub const DEFAULT_VISION_START_ID: u32 = 151_652;
pub const DEFAULT_VISION_END_ID: u32 = 151_653;
pub const DEFAULT_IMAGE_PAD_ID: u32 = 151_655;
pub const DEFAULT_VIDEO_PAD_ID: u32 = 151_656;

/// Default Qwen3-VL video conditioning sample rate (2 frames per second).
pub const DEFAULT_VIDEO_SAMPLE_FPS: f64 = 2.0;

/// Maximum permitted image aspect ratio enforced by `smart_resize`.
pub const MAX_ASPECT_RATIO: f64 = 200.0;

/// Validated Qwen3-VL vision tower & media layout configuration (`SlotConfig`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Qwen3VlVisionConfig {
    #[serde(default = "default_in_channels")]
    pub in_channels: usize,
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_temporal_patch_size")]
    pub temporal_patch_size: usize,
    #[serde(default = "default_spatial_merge_size")]
    pub spatial_merge_size: usize,
    pub hidden_size: usize,
    pub out_hidden_size: usize,
    pub depth: usize,
    pub num_heads: usize,
    pub intermediate_size: usize,
    #[serde(default = "default_num_position_embeddings")]
    pub num_position_embeddings: usize,
    #[serde(default = "default_eps")]
    pub layer_norm_eps: f32,
    #[serde(default = "default_vision_rope_theta")]
    pub rope_theta: f32,
    /// Four-component tower RoPE sections `[y, x, 0, 0]` (defaults to `[head_dim/4, head_dim/4, 0, 0]`).
    #[serde(default)]
    pub rope_sections: Option<[i32; 4]>,
    /// Tower block indices at which DeepStack features are extracted (e.g. `[8, 16, 24]` for 8B,
    /// `[5, 11, 17]` for 4B). Entry `k` maps tower block `deepstack_visual_indexes[k]` -> decoder
    /// layer destination `k`.
    #[serde(default)]
    pub deepstack_visual_indexes: Vec<usize>,
    #[serde(default = "default_min_pixels")]
    pub min_pixels: u64,
    #[serde(default = "default_max_pixels")]
    pub max_pixels: u64,
    #[serde(default = "default_image_mean")]
    pub image_mean: [f32; 3],
    #[serde(default = "default_image_std")]
    pub image_std: [f32; 3],
    #[serde(default = "default_vision_start_id")]
    pub vision_start_token_id: u32,
    #[serde(default = "default_vision_end_id")]
    pub vision_end_token_id: u32,
    #[serde(default = "default_image_pad_id")]
    pub image_pad_token_id: u32,
    #[serde(default = "default_video_pad_id")]
    pub video_pad_token_id: u32,
    /// Optional pre-tokenized timestamp delimiter prefixes per video pair (`<t.t seconds>`).
    /// When empty, timestamp delimiters are emitted via [`format_qwen3vl_timestamp`] by the host
    /// template layer before the `<|vision_start|>` delimiter.
    #[serde(default)]
    pub video_sample_fps: Option<f64>,
    #[serde(default)]
    pub use_gelu_erf: bool,
    #[serde(default)]
    pub has_pre_ln: bool,
    #[serde(default = "default_true")]
    pub has_post_ln: bool,
}

impl Qwen3VlVisionConfig {
    /// Canonical default Qwen3-VL layout config (16×16 patch, 2×2 merge, 65,536..16,777,216 px)
    /// for callers computing layout sizing (`vl_layout_with_config`) before a checkpoint is mounted.
    pub fn default_layout_config() -> Self {
        Self {
            in_channels: default_in_channels(),
            patch_size: default_patch_size(),
            temporal_patch_size: default_temporal_patch_size(),
            spatial_merge_size: default_spatial_merge_size(),
            hidden_size: 1152,
            out_hidden_size: 5120,
            depth: 27,
            num_heads: 16,
            intermediate_size: 4304,
            num_position_embeddings: default_num_position_embeddings(),
            layer_norm_eps: default_eps(),
            rope_theta: default_vision_rope_theta(),
            rope_sections: None,
            deepstack_visual_indexes: Vec::new(),
            min_pixels: default_min_pixels(),
            max_pixels: default_max_pixels(),
            image_mean: default_image_mean(),
            image_std: default_image_std(),
            vision_start_token_id: default_vision_start_id(),
            vision_end_token_id: default_vision_end_id(),
            image_pad_token_id: default_image_pad_id(),
            video_pad_token_id: default_video_pad_id(),
            video_sample_fps: None,
            use_gelu_erf: false,
            has_pre_ln: false,
            has_post_ln: true,
        }
    }

    /// Validate all structural geometry invariants before recording or media layout.
    pub fn validate(&self) -> AuthorResult<()> {
        if self.in_channels != 3
            || self.patch_size == 0
            || self.temporal_patch_size == 0
            || self.spatial_merge_size != 2
        {
            return Err(AuthorError::InvalidOp {
                op: "Qwen3VlVisionConfig::validate".into(),
                detail: format!(
                    "expected in_channels=3, patch_size>0, temporal_patch_size>0, spatial_merge_size=2; got ({}, {}, {}, {})",
                    self.in_channels,
                    self.patch_size,
                    self.temporal_patch_size,
                    self.spatial_merge_size
                ),
            });
        }
        if self.hidden_size == 0
            || self.out_hidden_size == 0
            || self.depth == 0
            || self.num_heads == 0
            || self.intermediate_size == 0
            || !self.hidden_size.is_multiple_of(self.num_heads)
        {
            return Err(AuthorError::InvalidOp {
                op: "Qwen3VlVisionConfig::validate".into(),
                detail: format!(
                    "invalid vision dims hidden={}, out={}, depth={}, heads={}, inter={}",
                    self.hidden_size,
                    self.out_hidden_size,
                    self.depth,
                    self.num_heads,
                    self.intermediate_size
                ),
            });
        }
        let head_dim = self.head_dim();
        if head_dim < 4 || !head_dim.is_multiple_of(4) {
            return Err(AuthorError::InvalidOp {
                op: "Qwen3VlVisionConfig::validate".into(),
                detail: format!("vision head_dim ({head_dim}) must be a positive multiple of 4"),
            });
        }
        let side = self.position_grid_side();
        if side == 0 || side * side != self.num_position_embeddings {
            return Err(AuthorError::InvalidOp {
                op: "Qwen3VlVisionConfig::validate".into(),
                detail: format!(
                    "num_position_embeddings ({}) must be a positive square",
                    self.num_position_embeddings
                ),
            });
        }
        if self.min_pixels == 0 || self.max_pixels < self.min_pixels {
            return Err(AuthorError::InvalidOp {
                op: "Qwen3VlVisionConfig::validate".into(),
                detail: format!(
                    "invalid pixel bounds min={} max={}",
                    self.min_pixels, self.max_pixels
                ),
            });
        }
        for &idx in &self.deepstack_visual_indexes {
            if idx >= self.depth {
                return Err(AuthorError::InvalidOp {
                    op: "Qwen3VlVisionConfig::validate".into(),
                    detail: format!(
                        "deepstack_visual_indexes entry {idx} >= depth {}",
                        self.depth
                    ),
                });
            }
        }
        Ok(())
    }

    #[inline]
    pub const fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    /// Spatial resize alignment factor (`2 * patch_size`).
    #[inline]
    pub const fn resize_factor(&self) -> u32 {
        (self.spatial_merge_size * self.patch_size) as u32
    }

    /// Merged patch feature dimension (`4 * hidden_size` for `2x2` spatial merge).
    #[inline]
    pub const fn merged_dim(&self) -> usize {
        self.hidden_size * self.spatial_merge_size * self.spatial_merge_size
    }

    /// Side length of the square learned `position_grid` table (e.g. `48` for `2304`).
    #[inline]
    pub fn position_grid_side(&self) -> usize {
        (self.num_position_embeddings as f64).sqrt().round() as usize
    }

    /// Effective 4-component vision RoPE sections (`[head_dim/4, head_dim/4, 0, 0]` by default).
    #[inline]
    pub fn effective_rope_sections(&self) -> [i32; 4] {
        self.rope_sections.unwrap_or_else(|| {
            let s = (self.head_dim() / 4) as i32;
            [s, s, 0, 0]
        })
    }

    /// Map tower block index `tower_block_idx` to destination decoder layer index `dst`
    /// (`Some(dst)` iff `tower_block_idx` is in `deepstack_visual_indexes`).
    #[inline]
    pub fn deepstack_target(&self, tower_block_idx: usize) -> Option<usize> {
        self.deepstack_visual_indexes
            .iter()
            .position(|&blk| blk == tower_block_idx)
    }

    /// Effective video sampling FPS (`video_sample_fps.unwrap_or(2.0)`).
    #[inline]
    pub fn effective_video_fps(&self) -> f64 {
        self.video_sample_fps.unwrap_or(DEFAULT_VIDEO_SAMPLE_FPS)
    }

    /// Parse optional `vision_config` from a HuggingFace root `config.json` object (shared by
    /// both Qwen3-VL and Qwen3.5 multimodal checkpoints).
    pub fn from_hf_root_json(
        root_obj: &serde_json::Map<String, serde_json::Value>,
        text_hidden_size: usize,
    ) -> AuthorResult<Option<Self>> {
        let Some(v_obj) = root_obj
            .get("vision_config")
            .and_then(serde_json::Value::as_object)
        else {
            return Ok(None);
        };
        let req_usize = |key: &str| -> AuthorResult<usize> {
            let v = v_obj
                .get(key)
                .and_then(serde_json::Value::as_u64)
                .ok_or_else(|| AuthorError::InvalidOp {
                    op: "Qwen3VlVisionConfig::from_hf_root_json".into(),
                    detail: format!("HF vision_config missing integer '{key}'"),
                })?;
            usize::try_from(v).map_err(|_| AuthorError::InvalidOp {
                op: "Qwen3VlVisionConfig::from_hf_root_json".into(),
                detail: format!("HF vision_config '{key}'={v} overflows usize"),
            })
        };
        let opt_usize = |key: &str| -> Option<usize> {
            v_obj
                .get(key)
                .and_then(serde_json::Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
        };
        let deepstack_visual_indexes: Vec<usize> = v_obj
            .get("deepstack_visual_indexes")
            .and_then(serde_json::Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_u64().and_then(|u| usize::try_from(u).ok()))
                    .collect()
            })
            .unwrap_or_default();
        let use_gelu_erf = v_obj
            .get("hidden_act")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|s| s == "gelu");
        let v_cfg = Self {
            in_channels: opt_usize("in_channels")
                .or_else(|| opt_usize("in_chans"))
                .unwrap_or(3),
            patch_size: opt_usize("patch_size").unwrap_or(16),
            temporal_patch_size: opt_usize("temporal_patch_size").unwrap_or(2),
            spatial_merge_size: opt_usize("spatial_merge_size").unwrap_or(2),
            hidden_size: req_usize("hidden_size")?,
            out_hidden_size: opt_usize("out_hidden_size").unwrap_or(text_hidden_size),
            depth: req_usize("depth")?,
            num_heads: req_usize("num_heads")?,
            intermediate_size: req_usize("intermediate_size")?,
            num_position_embeddings: opt_usize("num_position_embeddings").unwrap_or(2304),
            layer_norm_eps: v_obj
                .get("layer_norm_eps")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(1e-6) as f32,
            rope_theta: v_obj
                .get("rope_theta")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(10_000.0) as f32,
            rope_sections: None,
            deepstack_visual_indexes,
            min_pixels: default_min_pixels(),
            max_pixels: default_max_pixels(),
            image_mean: default_image_mean(),
            image_std: default_image_std(),
            vision_start_token_id: root_obj
                .get("vision_start_token_id")
                .and_then(serde_json::Value::as_u64)
                .map_or(DEFAULT_VISION_START_ID, |v| v as u32),
            vision_end_token_id: root_obj
                .get("vision_end_token_id")
                .and_then(serde_json::Value::as_u64)
                .map_or(DEFAULT_VISION_END_ID, |v| v as u32),
            image_pad_token_id: root_obj
                .get("image_token_id")
                .and_then(serde_json::Value::as_u64)
                .map_or(DEFAULT_IMAGE_PAD_ID, |v| v as u32),
            video_pad_token_id: root_obj
                .get("video_token_id")
                .and_then(serde_json::Value::as_u64)
                .map_or(DEFAULT_VIDEO_PAD_ID, |v| v as u32),
            video_sample_fps: Some(DEFAULT_VIDEO_SAMPLE_FPS),
            use_gelu_erf,
            has_pre_ln: false,
            has_post_ln: true,
        };
        v_cfg.validate()?;
        Ok(Some(v_cfg))
    }
}

/// Validated Qwen3-VL text decoder configuration (`SlotConfig`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Qwen3VlConfig {
    pub vocab_size: usize,
    /// Optional reduced output head row count when the checkpoint omits `missing_low_vocab_ids`
    /// low token IDs (`llama.cpp` `src/models/qwen3vl.cpp:170-188`).
    #[serde(default)]
    pub output_vocab_size: Option<usize>,
    /// Number of leading low vocabulary IDs absent from the checkpoint output projection that
    /// must be prepended with `-inf` before sampling (`qwen3vl.cpp:170-188`).
    #[serde(default)]
    pub missing_low_vocab_ids: usize,
    pub hidden_size: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    #[serde(default = "default_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_text_rope_theta")]
    pub rope_theta: f32,
    /// Interleaved 3-axis M-RoPE sections `[T, H, W, 0]` (default `[24, 20, 20, 0]`).
    #[serde(default = "default_mrope_sections")]
    pub mrope_sections: [i32; 4],
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub deepstack_layers: usize,
    /// Optional maximum context window (`max_position_embeddings` / `context_length`) enforced
    /// upfront before prefill & KV allocation (`cr-445`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_position_embeddings: Option<usize>,
    /// Optional bundled vision tower config (read by [`vl_layout`] / [`vision_tower`] when the
    /// slot config wraps both text and vision sections).
    #[serde(default)]
    pub vision: Option<Qwen3VlVisionConfig>,
}

impl Qwen3VlConfig {
    /// Parse a standard HuggingFace Qwen3-VL `config.json` (nested `text_config` + `vision_config`
    /// or flat text config) into a validated [`Qwen3VlConfig`].
    pub fn from_hf_config_json(bytes: &[u8]) -> AuthorResult<Self> {
        let root: serde_json::Value =
            serde_json::from_slice(bytes).map_err(|e| AuthorError::InvalidOp {
                op: "qwen3_vl::Qwen3VlConfig::from_hf_config_json".into(),
                detail: format!("invalid HF config.json: {e}"),
            })?;
        let root_obj = root.as_object().ok_or_else(|| AuthorError::InvalidOp {
            op: "qwen3_vl::Qwen3VlConfig::from_hf_config_json".into(),
            detail: "HF config.json root must be a JSON object".into(),
        })?;
        let text_obj = root_obj
            .get("text_config")
            .and_then(serde_json::Value::as_object)
            .unwrap_or(root_obj);

        let req_usize = |obj: &serde_json::Map<String, serde_json::Value>, key: &str| -> AuthorResult<usize> {
            let v = obj
                .get(key)
                .and_then(serde_json::Value::as_u64)
                .ok_or_else(|| AuthorError::InvalidOp {
                    op: "qwen3_vl::Qwen3VlConfig::from_hf_config_json".into(),
                    detail: format!("HF config.json missing integer '{key}'"),
                })?;
            usize::try_from(v).map_err(|_| AuthorError::InvalidOp {
                op: "qwen3_vl::Qwen3VlConfig::from_hf_config_json".into(),
                detail: format!("HF config.json '{key}'={v} overflows usize"),
            })
        };
        let opt_usize = |obj: &serde_json::Map<String, serde_json::Value>, key: &str| -> Option<usize> {
            obj.get(key)
                .and_then(serde_json::Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
        };

        let vocab_size = req_usize(text_obj, "vocab_size")?;
        let hidden_size = req_usize(text_obj, "hidden_size")?;
        let layers = req_usize(text_obj, "num_hidden_layers")?;
        let heads = req_usize(text_obj, "num_attention_heads")?;
        let kv_heads = opt_usize(text_obj, "num_key_value_heads").unwrap_or(heads);
        let head_dim = opt_usize(text_obj, "head_dim").unwrap_or_else(|| {
            if heads > 0 { hidden_size / heads } else { 0 }
        });
        let intermediate_size = req_usize(text_obj, "intermediate_size")?;
        let rms_norm_eps = text_obj
            .get("rms_norm_eps")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(1e-6) as f32;
        let rope_theta = text_obj
            .get("rope_theta")
            .and_then(serde_json::Value::as_f64)
            .or_else(|| {
                text_obj
                    .get("rope_parameters")
                    .and_then(|v| v.get("rope_theta"))
                    .and_then(serde_json::Value::as_f64)
            })
            .or_else(|| {
                text_obj
                    .get("rope_scaling")
                    .and_then(|v| v.get("rope_theta"))
                    .and_then(serde_json::Value::as_f64)
            })
            .unwrap_or(5_000_000.0) as f32;

        let mut mrope_sections = default_mrope_sections();
        let mrope_arr = text_obj
            .get("rope_scaling")
            .and_then(|v| v.get("mrope_section"))
            .or_else(|| {
                text_obj
                    .get("rope_parameters")
                    .and_then(|v| v.get("mrope_section"))
            })
            .and_then(serde_json::Value::as_array);
        if let Some(arr) = mrope_arr {
            mrope_sections = [0, 0, 0, 0];
            for (i, v) in arr.iter().take(4).enumerate() {
                mrope_sections[i] = v.as_i64().unwrap_or(0) as i32;
            }
        }

        let tie_word_embeddings = text_obj
            .get("tie_word_embeddings")
            .and_then(serde_json::Value::as_bool)
            .or_else(|| {
                root_obj
                    .get("tie_word_embeddings")
                    .and_then(serde_json::Value::as_bool)
            })
            .unwrap_or(false);

        let vision = Qwen3VlVisionConfig::from_hf_root_json(root_obj, hidden_size)?;

        let deepstack_layers = vision
            .as_ref()
            .map_or(0, |v| v.deepstack_visual_indexes.len());
        let max_position_embeddings = opt_usize(text_obj, "max_position_embeddings")
            .or_else(|| opt_usize(root_obj, "max_position_embeddings"))
            .or_else(|| opt_usize(text_obj, "context_length"))
            .or_else(|| opt_usize(text_obj, "max_seq_len"))
            .filter(|&n| n > 0);
        let cfg = Self {
            vocab_size,
            output_vocab_size: None,
            missing_low_vocab_ids: 0,
            hidden_size,
            layers,
            heads,
            kv_heads,
            head_dim,
            intermediate_size,
            rms_norm_eps,
            rope_theta,
            mrope_sections,
            tie_word_embeddings,
            deepstack_layers,
            max_position_embeddings,
            vision,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate decoder configuration invariants before recording.
    pub fn validate(&self) -> AuthorResult<()> {
        if self.vocab_size == 0
            || self.hidden_size == 0
            || self.layers == 0
            || self.heads == 0
            || self.kv_heads == 0
            || self.head_dim == 0
            || self.intermediate_size == 0
        {
            return Err(AuthorError::InvalidOp {
                op: "Qwen3VlConfig::validate".into(),
                detail: "all Qwen3VlConfig dimensions must be > 0".into(),
            });
        }
        if !self.heads.is_multiple_of(self.kv_heads) {
            return Err(AuthorError::InvalidOp {
                op: "Qwen3VlConfig::validate".into(),
                detail: format!(
                    "heads ({}) must be divisible by kv_heads ({})",
                    self.heads, self.kv_heads
                ),
            });
        }
        if self.missing_low_vocab_ids >= self.vocab_size {
            return Err(AuthorError::InvalidOp {
                op: "Qwen3VlConfig::validate".into(),
                detail: format!(
                    "missing_low_vocab_ids ({}) must be < vocab_size ({})",
                    self.missing_low_vocab_ids, self.vocab_size
                ),
            });
        }
        let eff = self.effective_output_vocab();
        if self.missing_low_vocab_ids + eff != self.vocab_size {
            return Err(AuthorError::InvalidOp {
                op: "Qwen3VlConfig::validate".into(),
                detail: format!(
                    "missing_low_vocab_ids ({}) + output_vocab_size ({eff}) != vocab_size ({})",
                    self.missing_low_vocab_ids, self.vocab_size
                ),
            });
        }
        Ok(())
    }

    /// Output projection width (`output_vocab_size`, or `vocab_size - missing_low_vocab_ids`).
    #[inline]
    pub const fn effective_output_vocab(&self) -> usize {
        match self.output_vocab_size {
            Some(v) => v,
            None => self.vocab_size - self.missing_low_vocab_ids,
        }
    }
}

/// Wrapper allowing `SlotFacts::config` / `Ops::config` to decode either a bare
/// [`Qwen3VlVisionConfig`] OR a full [`Qwen3VlConfig`] containing `vision: Some(...)`.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum VisionConfigEnvelope {
    Wrapped { vision: Qwen3VlVisionConfig },
    Direct(Qwen3VlVisionConfig),
}

impl VisionConfigEnvelope {
    fn into_vision(self) -> Qwen3VlVisionConfig {
        match self {
            Self::Wrapped { vision } => vision,
            Self::Direct(v) => v,
        }
    }
}

// ============================================================================
// Pure Media Layout (`smart_resize`, video pairing, timestamps, 4D tower pos)
// ============================================================================

/// Smart-resize `(height, width)` to multiples of `factor` (`2 * patch_size`) within
/// `[min_pixels, max_pixels]`, matching `Qwen2VLImageProcessor` & `mtmd-image.cpp:865-925`.
pub fn smart_resize(
    height: u32,
    width: u32,
    factor: u32,
    min_pixels: u64,
    max_pixels: u64,
) -> AuthorResult<(u32, u32)> {
    if height == 0 || width == 0 || factor == 0 {
        return Err(AuthorError::InvalidOp {
            op: "qwen3_vl::smart_resize".into(),
            detail: format!("invalid dims ({height}x{width}) or factor ({factor})"),
        });
    }
    if min_pixels == 0 || max_pixels < min_pixels {
        return Err(AuthorError::InvalidOp {
            op: "qwen3_vl::smart_resize".into(),
            detail: format!("invalid pixel bounds [{min_pixels}, {max_pixels}]"),
        });
    }
    let h = f64::from(height);
    let w = f64::from(width);
    let aspect = h.max(w) / h.min(w);
    if aspect > MAX_ASPECT_RATIO {
        return Err(AuthorError::InvalidOp {
            op: "qwen3_vl::smart_resize".into(),
            detail: format!("aspect ratio {aspect:.2} exceeds maximum {MAX_ASPECT_RATIO}"),
        });
    }

    let f = f64::from(factor);
    let mut h_bar = ((h / f).round() as u64 * u64::from(factor)).max(u64::from(factor));
    let mut w_bar = ((w / f).round() as u64 * u64::from(factor)).max(u64::from(factor));

    if h_bar * w_bar > max_pixels {
        let beta = ((h * w) / (max_pixels as f64)).sqrt();
        h_bar = (((h / beta / f).floor() as u64) * u64::from(factor)).max(u64::from(factor));
        w_bar = (((w / beta / f).floor() as u64) * u64::from(factor)).max(u64::from(factor));
    } else if h_bar * w_bar < min_pixels {
        let beta = ((min_pixels as f64) / (h * w)).sqrt();
        h_bar = ((h * beta / f).ceil() as u64) * u64::from(factor);
        w_bar = ((w * beta / f).ceil() as u64) * u64::from(factor);
    }

    let out_h = u32::try_from(h_bar).map_err(|_| AuthorError::InvalidOp {
        op: "qwen3_vl::smart_resize".into(),
        detail: format!("resized height {h_bar} overflows u32"),
    })?;
    let out_w = u32::try_from(w_bar).map_err(|_| AuthorError::InvalidOp {
        op: "qwen3_vl::smart_resize".into(),
        detail: format!("resized width {w_bar} overflows u32"),
    })?;
    Ok((out_h, out_w))
}

/// Format a video temporal pair midpoint timestamp using exact IEEE-754 round-half-to-even
/// (`<{ts:.1} seconds>`), matching Qwen3-VL / MiniMax-H3 (`0.25 -> <0.2 seconds>`).
pub fn format_qwen3vl_timestamp(ts: f64) -> String {
    let normalized = if ts == 0.0 { 0.0 } else { ts };
    format!("<{normalized:.1} seconds>")
}

/// One paired temporal frame group emitted during video layout (`(f0, f1)` + source times).
#[derive(Debug, Clone, PartialEq)]
pub struct VideoFramePair {
    pub frame_0: u32,
    pub frame_1: u32,
    pub time_0: f64,
    pub time_1: f64,
    pub midpoint_time: f64,
    pub formatted_timestamp: String,
}

/// Sample conditioning frames from a video clip and group into `temporal_patch_size = 2` pairs,
/// repeating the final frame & timestamp when the sampled count is odd (`LLM-API-REVIEW-CODEX` [C]).
pub fn sample_video_pairs(m: &MediaInfo, sample_fps: f64) -> AuthorResult<Vec<VideoFramePair>> {
    if m.frames == 0 {
        return Err(AuthorError::InvalidOp {
            op: "qwen3_vl::sample_video_pairs".into(),
            detail: "video must contain at least 1 frame".into(),
        });
    }

    if !m.frame_times.is_empty() {
        if m.frame_times.len() != m.frames as usize {
            return Err(AuthorError::InvalidOp {
                op: "qwen3_vl::sample_video_pairs".into(),
                detail: format!(
                    "frame_times len {} != frames {}",
                    m.frame_times.len(),
                    m.frames
                ),
            });
        }
        for (i, &t) in m.frame_times.iter().enumerate() {
            if !t.is_finite() || t < 0.0 {
                return Err(AuthorError::InvalidOp {
                    op: "qwen3_vl::sample_video_pairs".into(),
                    detail: format!("non-finite or negative frame_times[{i}]={t}"),
                });
            }
        }
    }

    let source_fps = f64::from(m.fps);
    let eff_sample_fps = m
        .sample_fps
        .map(f64::from)
        .filter(|&f| f.is_finite() && f > 0.0)
        .unwrap_or(sample_fps);
    let (mut indices, mut times): (Vec<u32>, Vec<f64>) = if !m.frame_times.is_empty()
        && source_fps.is_finite()
        && source_fps > 0.0
    {
        if !eff_sample_fps.is_finite() || eff_sample_fps <= 0.0 {
            return Err(AuthorError::InvalidOp {
                op: "qwen3_vl::sample_video_pairs".into(),
                detail: format!("invalid video fps source={source_fps} sample={eff_sample_fps}"),
            });
        }
        // Timestamp-driven sampling: downsamples dense raw/VFR frames cleanly to `eff_sample_fps`
        // (e.g. 24 frames @ 24 fps -> [0, 12]; 25 frames -> [0, 12] + [24, 24]) WITHOUT double-
        // subsampling clips whose `frame_times` are already pre-sampled sparser than `1/eff_sample_fps`
        // (e.g. 64 pre-sampled frames spanning a 300s 24-fps clip).
        let target_dt = 1.0 / eff_sample_fps;
        let mut idx_out = vec![0u32];
        let mut ts_out = vec![m.frame_times[0]];
        let mut next_t = m.frame_times[0] + target_dt;
        for (i, &t) in m.frame_times.iter().enumerate().skip(1) {
            if t + 1e-6 >= next_t {
                idx_out.push(i as u32);
                ts_out.push(t);
                next_t = (next_t + target_dt).max(t + target_dt);
            }
        }
        (idx_out, ts_out)
    } else if source_fps.is_finite() && source_fps > 0.0 {
        if !eff_sample_fps.is_finite() || eff_sample_fps <= 0.0 {
            return Err(AuthorError::InvalidOp {
                op: "qwen3_vl::sample_video_pairs".into(),
                detail: format!("invalid video fps source={source_fps} sample={eff_sample_fps}"),
            });
        }
        let stride = source_fps / eff_sample_fps;
        let mut idx_out = Vec::new();
        let mut cursor = 0.0_f64;
        loop {
            let candidate = cursor.round_ties_even();
            if !candidate.is_finite() || candidate < 0.0 {
                break;
            }
            let idx = candidate as u32;
            if idx >= m.frames {
                break;
            }
            if idx_out.last().is_none_or(|&prev| idx > prev) {
                idx_out.push(idx);
            }
            cursor += stride;
        }
        if idx_out.is_empty() {
            idx_out.push(0);
        }
        let ts_out: Vec<f64> = idx_out
            .iter()
            .map(|&idx| f64::from(idx) / source_fps)
            .collect();
        (idx_out, ts_out)
    } else if !m.frame_times.is_empty() {
        // Pre-sampled frames supplied with explicit timestamps and no source rate.
        ((0..m.frames).collect(), m.frame_times.clone())
    } else {
        return Err(AuthorError::InvalidOp {
            op: "qwen3_vl::sample_video_pairs".into(),
            detail: format!("invalid video fps source={source_fps} sample={sample_fps}"),
        });
    };

    // Short final pair repeats its last frame & timestamp (`LLM-API-REVIEW-CODEX.md` [C]).
    if indices.len() % 2 != 0 {
        let last_f = *indices.last().expect("non-empty");
        let last_t = *times.last().expect("non-empty");
        indices.push(last_f);
        times.push(last_t);
    }

    let mut pairs = Vec::with_capacity(indices.len() / 2);
    for (f_pair, t_pair) in indices.chunks_exact(2).zip(times.chunks_exact(2)) {
        let midpoint = (t_pair[0] + t_pair[1]) * 0.5;
        pairs.push(VideoFramePair {
            frame_0: f_pair[0],
            frame_1: f_pair[1],
            time_0: t_pair[0],
            time_1: t_pair[1],
            midpoint_time: midpoint,
            formatted_timestamp: format_qwen3vl_timestamp(midpoint),
        });
    }
    Ok(pairs)
}

/// Build the vision tower's 4-component RoPE position tensor `[4, n_patches]` (`I32`) in exact
/// `2x2` spatial-merge patch order `(bh, bw, mh, mw)` (`[y, x, y, x]`, matching `mtmd-graph.cpp`
/// `build_rope_2d` / `tools/mtmd/models/qwen3vl.cpp`).
pub fn build_tower_positions_4d(grid: PatchGrid, merge_size: u32) -> AuthorResult<Vec<i32>> {
    if grid.temporal == 0
        || grid.height == 0
        || grid.width == 0
        || merge_size == 0
        || !grid.height.is_multiple_of(merge_size)
        || !grid.width.is_multiple_of(merge_size)
    {
        return Err(AuthorError::InvalidShape {
            op: "qwen3_vl::build_tower_positions_4d".into(),
            detail: format!("invalid PatchGrid {grid:?} for merge_size={merge_size}"),
        });
    }
    let hm = grid.height / merge_size;
    let wm = grid.width / merge_size;
    let n_patches = (grid.temporal * grid.height * grid.width) as usize;
    let mut ys = Vec::with_capacity(n_patches);
    let mut xs = Vec::with_capacity(n_patches);
    for _t in 0..grid.temporal {
        for bh in 0..hm {
            for bw in 0..wm {
                for mh in 0..merge_size {
                    for mw in 0..merge_size {
                        ys.push((bh * merge_size + mh) as i32);
                        xs.push((bw * merge_size + mw) as i32);
                    }
                }
            }
        }
    }
    // 4-component layout `[4, n_patches]`: `[y, x, y, x]`.
    let mut out = Vec::with_capacity(4 * n_patches);
    out.extend_from_slice(&ys);
    out.extend_from_slice(&xs);
    out.extend_from_slice(&ys);
    out.extend_from_slice(&xs);
    Ok(out)
}

/// Build 3-axis M-RoPE coordinates for one merged temporal group `(t_index, merged_h, merged_w)`.
fn build_group_mrope_positions(t_index: i32, merged_h: u32, merged_w: u32) -> MediaPositions {
    let rows = (merged_h * merged_w) as usize;
    let mut temporal = Vec::with_capacity(rows);
    let mut height = Vec::with_capacity(rows);
    let mut width = Vec::with_capacity(rows);
    for h in 0..merged_h as i32 {
        for w in 0..merged_w as i32 {
            temporal.push(t_index);
            height.push(h);
            width.push(w);
        }
    }
    MediaPositions {
        dims: [1, merged_h, merged_w],
        temporal,
        height,
        width,
    }
}

/// Pure host media layout function (`MediaLayoutFn`) for Qwen3-VL (`f0fb08ccc` §4,
/// `LLM-API-REVIEW-CODEX.md` §2 [C]).
pub fn vl_layout(f: &SlotFacts, m: &MediaInfo) -> AuthorResult<MediaLayout> {
    let c = f.config::<VisionConfigEnvelope>()?.into_vision();
    vl_layout_with_config(&c, m)
}

/// Pure Qwen3-VL media layout implementation testable directly with a [`Qwen3VlVisionConfig`].
///
/// Resolves before prefix lookup:
/// - `smart_resize` to `2 * patch_size` within `[min_pixels, max_pixels]`
/// - Still images: paired-frame duplication `(f0=0, f1=0)` wrapped by `<|vision_start|>` / `<|vision_end|>`
/// - Video clips: sampled temporal pairs with odd tail frame repeat, interleaved per-pair
///   vision delimiters and timestamps, exact merged row counts, and 3D M-RoPE coordinates!
pub fn vl_layout_with_config(c: &Qwen3VlVisionConfig, m: &MediaInfo) -> AuthorResult<MediaLayout> {
    c.validate()?;
    match m.kind {
        MediaKind::Audio => Err(AuthorError::Unsupported {
            op: "qwen3_vl::vl_layout".into(),
            detail: "Qwen3-VL vision tower supports Image and Video media, not Audio".into(),
        }),
        MediaKind::Image => {
            let (out_h, out_w) = smart_resize(
                m.height,
                m.width,
                c.resize_factor(),
                c.min_pixels,
                c.max_pixels,
            )?;
            let grid_h = out_h / (c.patch_size as u32);
            let grid_w = out_w / (c.patch_size as u32);
            let merged_h = grid_h / (c.spatial_merge_size as u32);
            let merged_w = grid_w / (c.spatial_merge_size as u32);
            let rows = merged_h * merged_w;

            let transform = MediaTransform {
                width: out_w,
                height: out_h,
                mean: c.image_mean,
                std: c.image_std,
                patch_size: c.patch_size as u32,
                temporal_patch_size: c.temporal_patch_size as u32,
                merge_size: c.spatial_merge_size as u32,
            };
            let t0 = m.frame_times.first().copied().unwrap_or(0.0);
            // Still image duplicates `(f0, f1) = (0, 0)` across both patch conv kernels!
            let source = SourceRange {
                start: 0,
                end: 1,
                times: vec![t0, t0],
            };
            let positions = build_group_mrope_positions(0, merged_h, merged_w);

            Ok(MediaLayout {
                pieces: vec![
                    MediaPiece::Delimiter(vec![c.vision_start_token_id]),
                    MediaPiece::Span {
                        source,
                        transform,
                        positions,
                        rows,
                    },
                    MediaPiece::Delimiter(vec![c.vision_end_token_id]),
                ],
            })
        }
        MediaKind::Video => {
            let (out_h, out_w) = smart_resize(
                m.height,
                m.width,
                c.resize_factor(),
                c.min_pixels,
                c.max_pixels,
            )?;
            let grid_h = out_h / (c.patch_size as u32);
            let grid_w = out_w / (c.patch_size as u32);
            let merged_h = grid_h / (c.spatial_merge_size as u32);
            let merged_w = grid_w / (c.spatial_merge_size as u32);
            let rows_per_pair = merged_h * merged_w;

            let target_sample_fps = m
                .sample_fps
                .map(f64::from)
                .filter(|fps| fps.is_finite() && *fps > 0.0)
                .unwrap_or_else(|| c.effective_video_fps());
            let pairs = sample_video_pairs(m, target_sample_fps)?;
            let transform = MediaTransform {
                width: out_w,
                height: out_h,
                mean: c.image_mean,
                std: c.image_std,
                patch_size: c.patch_size as u32,
                temporal_patch_size: c.temporal_patch_size as u32,
                merge_size: c.spatial_merge_size as u32,
            };

            // Each temporal pair is wrapped in its own `<t seconds><|vision_start|>...<|vision_end|>`
            // block (`grid_thw = [1, grid_h, grid_w]`), so its relative temporal offset inside the
            // block is always `0` (matching HF Qwen3-VL `get_rope_index`; outer `next_pos` already
            // advances across pairs and timestamp tokens).
            let mut pieces = Vec::with_capacity(pairs.len() * 3);
            for pair in &pairs {
                pieces.push(MediaPiece::Delimiter(vec![c.vision_start_token_id]));
                // Each video temporal pair is emitted as its own delimited chunk whose `next_pos`
                // in the host template ALREADY advances past prior pairs and `<X.X seconds>`
                // timestamps (`cr-445`), so `t_index` within each 1-pair chunk is 0 (zero extra
                // `+g_idx` M-RoPE offset!).
                pieces.push(MediaPiece::Span {
                    source: SourceRange {
                        start: u64::from(pair.frame_0),
                        end: u64::from(pair.frame_1) + 1,
                        times: vec![pair.time_0, pair.time_1],
                    },
                    transform: transform.clone(),
                    positions: build_group_mrope_positions(0, merged_h, merged_w),
                    rows: rows_per_pair,
                });
                pieces.push(MediaPiece::Delimiter(vec![c.vision_end_token_id]));
            }

            Ok(MediaLayout { pieces })
        }
    }
}

// ============================================================================
// Vision Tower Forward (`tools/mtmd/models/qwen3vl.cpp`)
// ============================================================================

/// Extract `(f0, f1)` temporal pair tensors of shape `[n_pairs, C, H, W]` from `a.data`,
/// handling duplicated still `[1, C, H, W]`, paired `[2 * n_pairs, C, H, W]`, or 5D
/// `[n_pairs, 2, C, H, W]`.
fn split_frame_pair_or_duplicate_still<'g>(
    o: &Ops<'g>,
    data: Value<'g>,
    expected_pairs: usize,
) -> AuthorResult<(Value<'g>, Value<'g>)> {
    let shape = o.shape(data)?;
    match shape.as_slice() {
        &[1, c, h, w] => {
            if expected_pairs != 1 {
                return Err(AuthorError::InvalidShape {
                    op: "qwen3_vl::frame_pair".into(),
                    detail: format!(
                        "single still [1, {c}, {h}, {w}] incompatible with temporal grid {expected_pairs}"
                    ),
                });
            }
            // Still image applies both patch conv kernels `0` and `1` to the same image!
            Ok((data, data))
        }
        &[n, c, h, w] if n == expected_pairs * 2 => {
            let paired = o.reshape(data, [expected_pairs, 2, c, h, w])?;
            let f0 = o.reshape(o.slice(paired, 1, 0, 1)?, [expected_pairs, c, h, w])?;
            let f1 = o.reshape(o.slice(paired, 1, 1, 1)?, [expected_pairs, c, h, w])?;
            Ok((f0, f1))
        }
        &[n_pairs, 2, c, h, w] if n_pairs == expected_pairs => {
            let f0 = o.reshape(o.slice(data, 1, 0, 1)?, [n_pairs, c, h, w])?;
            let f1 = o.reshape(o.slice(data, 1, 1, 1)?, [n_pairs, c, h, w])?;
            Ok((f0, f1))
        }
        other => Err(AuthorError::InvalidShape {
            op: "qwen3_vl::frame_pair".into(),
            detail: format!(
                "expected [1, C, H, W], [2*T, C, H, W], or [T, 2, C, H, W] for T={expected_pairs}, got {other:?}"
            ),
        }),
    }
}

/// Group `[n_pairs, C, grid_h, grid_w]` into exact `2x2` spatial-merge patch order
/// `[n_pairs * grid_h * grid_w, C]` (`(t, hm, wm, mh=2, mw=2, C)`).
fn group_2x2<'g>(
    o: &Ops<'g>,
    x: Value<'g>,
    n_pairs: usize,
    channels: usize,
    grid_h: usize,
    grid_w: usize,
) -> AuthorResult<Value<'g>> {
    let hm = grid_h / 2;
    let wm = grid_w / 2;
    let reshaped = o.reshape(x, [n_pairs, channels, hm, 2, wm, 2])?;
    let permuted = o.permute(reshaped, &[0, 2, 4, 3, 5, 1])?;
    o.reshape(permuted, [n_pairs * grid_h * grid_w, channels])
}

/// Merge every `4` contiguous `2x2`-grouped patches `[n_patches, hidden]` -> `[n_patches / 4, 4 * hidden]`.
fn merge_four<'g>(
    o: &Ops<'g>,
    x: Value<'g>,
    n_patches: usize,
    hidden: usize,
) -> AuthorResult<Value<'g>> {
    if !n_patches.is_multiple_of(4) {
        return Err(AuthorError::InvalidShape {
            op: "qwen3_vl::merge_four".into(),
            detail: format!("n_patches ({n_patches}) must be divisible by 4"),
        });
    }
    o.reshape(x, [n_patches / 4, hidden * 4])
}

/// Two-layer GELU spatial-merger MLP projector (`fc1 -> gelu_erf -> fc2`, both with bias;
/// matches HF `Qwen3VLVisionPatchMerger` `nn.GELU()`).
fn gelu_projector<'g>(
    scope: &Ops<'g>,
    fc1_key: &str,
    fc2_key: &str,
    x: Value<'g>,
    merged_dim: usize,
    out_dim: usize,
) -> AuthorResult<Value<'g>> {
    let h = scope.linear_bias(fc1_key, x, merged_dim)?;
    let h = scope.gelu_erf(h)?;
    scope.linear_bias(fc2_key, h, out_dim)
}

/// Qwen3-VL vision encoder tower (`MediaFn`, exact port of `tools/mtmd/models/qwen3vl.cpp`).
pub fn vision_tower<'g>(o: &Ops<'g>, a: &Patches<'g>) -> AuthorResult<MediaRows<'g>> {
    let c = o.config::<VisionConfigEnvelope>()?.into_vision();
    c.validate()?;

    let n_pairs = a.grid.temporal as usize;
    let grid_h = a.grid.height as usize;
    let grid_w = a.grid.width as usize;
    if n_pairs == 0
        || grid_h == 0
        || grid_w == 0
        || !grid_h.is_multiple_of(2)
        || !grid_w.is_multiple_of(2)
    {
        return Err(AuthorError::InvalidShape {
            op: "qwen3_vl::vision_tower".into(),
            detail: format!("invalid patch grid {:?}", a.grid),
        });
    }
    let n_patches = n_pairs * grid_h * grid_w;
    let hidden = c.hidden_size;
    let head_dim = c.head_dim();
    let merged_dim = c.merged_dim();
    let p = c.patch_size;

    // 1. Patch embedding: HF 5D Conv3d (`v.patch_embd.weight` [hidden, 3, 2, p, p]) OR GGUF dual
    //    Conv2d (`v.patch_embd.0` + `v.patch_embd.1`) on paired frames (or duplicated still image).
    let (f0, f1) = split_frame_pair_or_duplicate_still(o, a.data, n_pairs)?;
    let e = if o
        .weight_desc("v.patch_embd.weight")
        .is_some_and(|d| d.shape.len() == 5)
    {
        let f0_shape = o.shape(f0)?;
        let (img_h, img_w) = (f0_shape[2], f0_shape[3]);
        let f0_5d = o.reshape(f0, [n_pairs, c.in_channels, 1, img_h, img_w])?;
        let f1_5d = o.reshape(f1, [n_pairs, c.in_channels, 1, img_h, img_w])?;
        let x_5d = o.concat(&[f0_5d, f1_5d], 2)?;
        let conv3d = o.conv3d_grouped(
            "v.patch_embd",
            x_5d,
            hidden,
            [c.temporal_patch_size, p, p],
            [c.temporal_patch_size, p, p],
            [0, 0, 0],
            1,
            BiasMode::None,
        )?;
        o.reshape(conv3d, [n_pairs, hidden, grid_h, grid_w])?
    } else {
        // Support both stock llama.cpp b13235 (`v.patch_embd.weight` + `v.patch_embd.weight.1`)
        // and normalized (`v.patch_embd.0.weight` + `v.patch_embd.1.weight`) split temporal patch
        // kernels, and REJECT an incomplete pair rather than silently reusing kernel 0 twice!
        let conv0_weight = if o.has_weight("v.patch_embd.0.weight") {
            "v.patch_embd.0.weight"
        } else if o.has_weight("v.patch_embd.weight.0") {
            "v.patch_embd.weight.0"
        } else if o.has_weight("v.patch_embd.weight") {
            "v.patch_embd.weight"
        } else {
            return Err(AuthorError::MissingWeight {
                slot: o.slot_name().to_owned(),
                key: "v.patch_embd.weight (or v.patch_embd.0.weight)".to_owned(),
            });
        };
        let conv1_weight = if o.has_weight("v.patch_embd.weight.1") {
            "v.patch_embd.weight.1"
        } else if o.has_weight("v.patch_embd.1.weight") {
            "v.patch_embd.1.weight"
        } else {
            return Err(AuthorError::MissingWeight {
                slot: o.slot_name().to_owned(),
                key: "v.patch_embd.1.weight (incomplete split 4D vision patch embedding pair; alias of v.patch_embd.weight.1)".to_owned(),
            });
        };
        let e0 = o.conv2d_grouped_with_weight_key(
            "v.patch_embd.0",
            conv0_weight,
            f0,
            hidden,
            [p, p],
            [p, p],
            [0, 0],
            1,
            BiasMode::None,
        )?;
        let e1 = o.conv2d_grouped_with_weight_key(
            "v.patch_embd.1",
            conv1_weight,
            f1,
            hidden,
            [p, p],
            [p, p],
            [0, 0],
            1,
            BiasMode::None,
        )?;
        o.add(e0, e1)?
    };

    // 2. `group_2x2` + optional `patch_bias`.
    let mut x = group_2x2(o, e, n_pairs, hidden, grid_h, grid_w)?;
    let x_dtype = o.dtype(x)?;
    if o.has_weight("v.patch_embd.bias") {
        let bias = o.weight_tensor("v.patch_embd.bias", &[hidden], x_dtype)?;
        let bias = o.expand(o.reshape(bias, [1, hidden])?, &[n_patches, hidden])?;
        x = o.add(x, bias)?;
    }

    // 3. Learned 2D `position_grid` resized with exact `align_corners = true` bilinear
    //    interpolation and reordered into `2x2` merge order.
    let side = c.position_grid_side();
    let pos_table = o.weight_tensor(
        "v.position_embd.weight",
        &[c.num_position_embeddings, hidden],
        x_dtype,
    )?;
    let pos_nchw = o.permute(
        o.reshape(pos_table, [1, side, side, hidden])?,
        &[0, 3, 1, 2],
    )?;
    let pos_resized = o.interpolate_2d_bilinear(pos_nchw, grid_h, grid_w, true)?;
    let mut pos_grouped = group_2x2(o, pos_resized, 1, hidden, grid_h, grid_w)?;
    if n_pairs > 1 {
        let expanded = o.expand(
            o.reshape(pos_grouped, [1, grid_h * grid_w, hidden])?,
            &[n_pairs, grid_h * grid_w, hidden],
        )?;
        pos_grouped = o.reshape(expanded, [n_patches, hidden])?;
    }
    x = o.add(x, pos_grouped)?;

    // 4. Optional `pre_ln`.
    if c.has_pre_ln || o.has_weight("v.pre_ln.weight") {
        x = o.layer_norm("v.pre_ln", x, c.layer_norm_eps, true)?;
    }

    // 5. ViT depth blocks + DeepStack extraction at exact `c.deepstack_target(i)` indices.
    let rope_sections = c.effective_rope_sections();
    let mut deepstack = Vec::with_capacity(c.deepstack_visual_indexes.len());
    for i in 0..c.depth {
        x = o.block(i, "v.blk", |b| {
            let n1 = b.layer_norm("ln1", x, c.layer_norm_eps, true)?;
            let qkv = b.linear_bias("attn_qkv", n1, 3 * hidden)?;
            let qkv3 = b.reshape(qkv, [n_patches, 3, hidden])?;
            let q = b.reshape(
                b.slice(qkv3, 1, 0, 1)?,
                [1, n_patches, c.num_heads, head_dim],
            )?;
            let k = b.reshape(
                b.slice(qkv3, 1, 1, 1)?,
                [1, n_patches, c.num_heads, head_dim],
            )?;
            let v = b.reshape(
                b.slice(qkv3, 1, 2, 1)?,
                [1, n_patches, c.num_heads, head_dim],
            )?;

            let q =
                b.rope_vision_pos(q, a.positions, head_dim / 2, c.rope_theta, rope_sections)?;
            let k =
                b.rope_vision_pos(k, a.positions, head_dim / 2, c.rope_theta, rope_sections)?;

            let mut attn = Attn::new(c.num_heads, c.num_heads, head_dim);
            attn.scale = Some(1.0_f32 / (head_dim as f32).sqrt());
            attn.causal = Causal::None;
            attn.segments = Some((a.valid, a.valid));
            attn.approx = Approx::Exact;
            let y = b.attention(q, &[(k, v)], &attn)?;
            let y_flat = b.reshape(y, [n_patches, hidden])?;
            let u = b.add(x, b.linear_bias("attn_out", y_flat, hidden)?)?;

            let n2 = b.layer_norm("ln2", u, c.layer_norm_eps, true)?;
            let up = b.linear_bias("ffn_up", n2, c.intermediate_size)?;
            let act = if c.use_gelu_erf {
                b.gelu_erf(up)?
            } else {
                b.gelu(up)?
            };
            let down = b.linear_bias("ffn_down", act, hidden)?;
            b.add(u, down)
        })?;

        if let Some(dst) = c.deepstack_target(i) {
            let ds_key = if o.has_weight(&format!("v.deepstack.{i}.norm.weight")) {
                format!("v.deepstack.{i}")
            } else {
                format!("v.deepstack.{dst}")
            };
            let ds_scope = o.sub(ds_key);
            // DeepStack merges 4 spatial patches BEFORE `deepstack_norm` (norm width = 4 * hidden).
            let merged = merge_four(o, x, n_patches, hidden)?;
            let z = ds_scope.layer_norm("norm", merged, c.layer_norm_eps, true)?;
            let proj = gelu_projector(&ds_scope, "fc1", "fc2", z, merged_dim, c.out_hidden_size)?;
            deepstack.push((dst, proj));
        }
    }

    // 6. Final `post_ln` (pre-merge norm width = hidden) -> `merge_four` -> `gelu_projector`.
    if c.has_post_ln || o.has_weight("v.post_ln.weight") {
        x = o.layer_norm("v.post_ln", x, c.layer_norm_eps, true)?;
    }
    let z = merge_four(o, x, n_patches, hidden)?;
    let mm = o.sub("mm");
    let (fc1_key, fc2_key) = if mm.has_weight("0.weight") {
        ("0", "2")
    } else {
        ("fc1", "fc2")
    };
    let primary = gelu_projector(&mm, fc1_key, fc2_key, z, merged_dim, c.out_hidden_size)?;

    Ok(MediaRows { primary, deepstack })
}

// ============================================================================
// Text Decoder Forward (`src/models/qwen3vl.cpp`)
// ============================================================================

/// Prepend `-inf` columns for `missing_low_vocab_ids` before sampling (`qwen3vl.cpp:170-188`).
fn prepend_mask_for_missing_ids<'g>(
    o: &Ops<'g>,
    raw_logits: Value<'g>,
    missing_low_vocab_ids: usize,
) -> AuthorResult<Value<'g>> {
    if missing_low_vocab_ids == 0 {
        return Ok(raw_logits);
    }
    let shape = o.shape(raw_logits)?;
    let dtype = o.dtype(raw_logits)?;
    let last_axis = shape.len().saturating_sub(1);
    if o.has_weight("output.low_vocab_mask.weight") {
        let mut mask_shape = shape.clone();
        mask_shape[last_axis] = missing_low_vocab_ids;
        let base_mask = o.weight_tensor(
            "output.low_vocab_mask.weight",
            &[1, missing_low_vocab_ids],
            dtype,
        )?;
        let base_reshaped = if shape.len() == 3 {
            o.reshape(base_mask, [1, 1, missing_low_vocab_ids])?
        } else {
            base_mask
        };
        let mask_cols = o.expand(base_reshaped, &mask_shape)?;
        return o.concat(&[mask_cols, raw_logits], last_axis);
    }
    Err(AuthorError::Unsupported {
        op: "qwen3_vl::prepend_mask_for_missing_ids".into(),
        detail: format!(
            "missing_low_vocab_ids={missing_low_vocab_ids} requires a `-inf` fill/mask weight ('output.low_vocab_mask.weight') or host mask application via apply_missing_low_vocab_mask_f32"
        ),
    })
}

/// Host reference helper prepending `f32::NEG_INFINITY` for `0..missing_low_vocab_ids` per row
/// (`llama.cpp` `src/models/qwen3vl.cpp:170-188`).
pub fn apply_missing_low_vocab_mask_f32(
    raw_logits: &[f32],
    rows: usize,
    eff_vocab: usize,
    missing_low_vocab_ids: usize,
) -> AuthorResult<Vec<f32>> {
    if raw_logits.len() != rows * eff_vocab {
        return Err(AuthorError::InvalidShape {
            op: "qwen3_vl::apply_missing_low_vocab_mask_f32".into(),
            detail: format!(
                "raw_logits len {} != rows({rows}) * eff_vocab({eff_vocab})",
                raw_logits.len()
            ),
        });
    }
    let full_vocab = missing_low_vocab_ids + eff_vocab;
    let mut out = vec![f32::NEG_INFINITY; rows * full_vocab];
    for r in 0..rows {
        let src = &raw_logits[r * eff_vocab..(r + 1) * eff_vocab];
        let dst = &mut out[r * full_vocab + missing_low_vocab_ids..(r + 1) * full_vocab];
        dst.copy_from_slice(src);
    }
    Ok(out)
}

/// Qwen3-VL text decoder forward (`ForwardFn`, exact port of `src/models/qwen3vl.cpp`).
///
/// Serves headless text/multimodal encoding (no LM head weights touched when `!p.needs_logits()`),
/// prefill, single-step decode, and verification through one single recorded function.
pub fn forward<'g>(
    o: &Ops<'g>,
    t: &Toks<'g>,
    p: &Pos<'g>,
    kv: &mut Kv<'g>,
) -> AuthorResult<LmOut<'g>> {
    let c = o.config::<Qwen3VlConfig>()?;
    c.validate()?;

    let emb = t.embed(o, "token_embd", 1.0)?;
    let emb_shape = o.shape(emb)?;
    let (batch, seq_len, x0) = match emb_shape.as_slice() {
        &[s, d] if d == c.hidden_size => (1usize, s, o.reshape(emb, [1, s, c.hidden_size])?),
        &[b, s, d] if d == c.hidden_size => (b, s, emb),
        other => {
            return Err(AuthorError::InvalidShape {
                op: "qwen3_vl::forward".into(),
                detail: format!(
                    "expected embedding [S, {}] or [B, S, {}], got {other:?}",
                    c.hidden_size, c.hidden_size
                ),
            });
        }
    };
    let mut x = o.tap_layer("embedding", None, x0);
    let q_dim = c.heads * c.head_dim;
    let kv_dim = c.kv_heads * c.head_dim;
    let scale = 1.0_f32 / (c.head_dim as f32).sqrt();
    let causal_seq = p.seq(MediaAttention::Causal);
    let pos_shape = o.shape(p.ids())?;
    // Use IM-RoPE (`interleaved = true`) for `[4, seq]` M-RoPE positions and NeoX split-half
    // (`interleaved = false`) for 1D `[seq]` pure-text positions (identical when t == h == w).
    let rope_interleaved = pos_shape.len() == 2 && pos_shape[0] == 4;

    for i in 0..c.layers {
        x = o.block(i, "blk", |b| {
            let n = b.rms_norm_weighted("attn_norm", x, c.rms_norm_eps)?;

            // Support fused `attn_qkv` or split `attn_q`/`attn_k`/`attn_v` with optional bias.
            let (q, k, v) = if b.has_weight("attn_qkv.weight") {
                let qkv = b.linear_opt_bias("attn_qkv", n, q_dim + 2 * kv_dim)?;
                let q = b.slice(qkv, 2, 0, q_dim)?;
                let k = b.slice(qkv, 2, q_dim, kv_dim)?;
                let v = b.slice(qkv, 2, q_dim + kv_dim, kv_dim)?;
                (q, k, v)
            } else {
                let q = b.linear_opt_bias("attn_q", n, q_dim)?;
                let k = b.linear_opt_bias("attn_k", n, kv_dim)?;
                let v = b.linear_opt_bias("attn_v", n, kv_dim)?;
                (q, k, v)
            };

            let q = b.reshape(q, [batch, seq_len, c.heads, c.head_dim])?;
            let k = b.reshape(k, [batch, seq_len, c.kv_heads, c.head_dim])?;
            let v = b.reshape(v, [batch, seq_len, c.kv_heads, c.head_dim])?;

            // Per-head Q/K RMSNorm followed by interleaved 3-axis M-RoPE from `p.ids()`.
            let q = b.rms_norm_weighted("attn_q_norm", q, c.rms_norm_eps)?;
            let k = b.rms_norm_weighted("attn_k_norm", k, c.rms_norm_eps)?;
            let q = b.rope_pos_sections(
                q,
                p.ids(),
                c.head_dim,
                rope_interleaved,
                c.rope_theta,
                c.mrope_sections,
            )?;
            let k = b.rope_pos_sections(
                k,
                p.ids(),
                c.head_dim,
                rope_interleaved,
                c.rope_theta,
                c.mrope_sections,
            )?;

            // Text decoder remains strictly causal on Qwen3-VL (`LLM-API-REVIEW-CODEX.md` [C]).
            let mut attn = Attn::new(c.heads, c.kv_heads, c.head_dim);
            attn.scale = Some(scale);
            attn.causal = Causal::BottomRight;
            attn.segments = Some((causal_seq, causal_seq));
            let y = kv.attend(b, i, Cache::Full, q, Some((k, v)), &attn)?;
            let y_flat = b.reshape(y, [batch, seq_len, q_dim])?;
            let u = b.add(x, b.linear_opt_bias("attn_output", y_flat, c.hidden_size)?)?;

            // SwiGLU FFN: `down(silu(gate(n)) * up(n))`.
            let fn_in = b.rms_norm_weighted("ffn_norm", u, c.rms_norm_eps)?;
            let gate = b.linear("ffn_gate", fn_in, c.intermediate_size)?;
            let up = b.linear("ffn_up", fn_in, c.intermediate_size)?;
            let down = b.linear("ffn_down", b.silu_mul(gate, up)?, c.hidden_size)?;
            b.add(u, down)
        })?;

        // Upstream pre-DeepStack tap `l_out-{i}` (`BlockOut(i)`).
        x = o.tap_layer("l_out", Some(i), x);

        // DeepStack residual injection ONLY at valid media positions (`t.deepstack(i)` is already
        // scattered to valid image/video token rows and strictly zero at text & padding rows!).
        if let Some(ds) = t.deepstack(i) {
            let ds_shape = o.shape(ds)?;
            let ds_3d = if ds_shape == [seq_len, c.hidden_size] {
                o.reshape(ds, [batch, seq_len, c.hidden_size])?
            } else {
                ds
            };
            x = o.tap_layer("deepstack_out", Some(i), o.add(x, ds_3d)?);
        }
    }

    let x = o.tap_layer("result_pre_norm", None, x);
    let z = if o.has_weight("output_norm.weight") || p.needs_logits() {
        o.tap_layer(
            "result_norm",
            None,
            o.rms_norm_weighted("output_norm", x, c.rms_norm_eps)?,
        )
    } else {
        x
    };

    // Headless encoders and nonterminal prefill chunks NEVER touch output-head weights!
    let logits = if p.needs_logits() {
        let selected = o.gather_rows(z, p.outputs(), 1)?;
        let head_key = if o.has_weight("output.weight") {
            "output"
        } else if c.tie_word_embeddings {
            "token_embd"
        } else {
            "output"
        };
        let raw = o.linear(head_key, selected, c.effective_output_vocab())?;
        Some(prepend_mask_for_missing_ids(
            o,
            raw,
            c.missing_low_vocab_ids,
        )?)
    } else {
        None
    };

    Ok(LmOut {
        logits,
        hidden: None,
    })
}

/// Exported linked Qwen3-VL [`Lm`] model (text decoder + multimodal vision tower, no draft head).
pub const MODEL: Lm = Lm {
    forward,
    media: Some(MediaModel {
        layout: vl_layout,
        encode: vision_tower,
    }),
    draft: None,
};

// ============================================================================
// Consumer Text-Encoder Convention Presets (Qwen-Image 2.1, FLUX.3 Klein, P-H3)
// ============================================================================

/// Map a HuggingFace `hidden_states[k]` index to its canonical Strassen [`Tap`]:
/// `0 -> Tap::Embedding`, `k >= 1 -> Tap::BlockOut(k - 1)`.
#[inline]
pub const fn hf_hidden_state_to_tap(hf_index: u32) -> Tap {
    if hf_index == 0 {
        Tap::Embedding
    } else {
        Tap::BlockOut(hf_index - 1)
    }
}

/// Canonical Qwen-Image 2.1 tap selection: pre-final-norm (`l_out-35` on 36-layer 8B/4B).
pub fn qwen_image_2_taps(num_layers: u32) -> Taps {
    if num_layers == 0 {
        Taps::pre_final_norm()
    } else {
        Taps::single(Tap::BlockOut(num_layers - 1))
    }
}

/// Canonical FLUX.3 Klein Qwen3-VL-4B tap selection: HF `hidden_states[4..=32 step 4]`
/// (`BlockOut(3), BlockOut(7), ..., BlockOut(31)`), concatenated.
pub fn flux3_klein_taps() -> Taps {
    let ordered = (4u32..=32).step_by(4).map(hf_hidden_state_to_tap).collect();
    Taps::new(ordered, LayerPack::Concat)
}

/// Canonical P-H3-Image Qwen3-VL-4B mixed tap selection: intermediate `l_out` layers
/// `[12, 18, 24, 30]` PLUS post-`FinalNorm`, concatenated in exact order.
pub fn p_h3_image_taps() -> Taps {
    Taps::new(
        vec![
            Tap::BlockOut(12),
            Tap::BlockOut(18),
            Tap::BlockOut(24),
            Tap::BlockOut(30),
            Tap::FinalNorm,
        ],
        LayerPack::Concat,
    )
}

/// Canonical Qwen-Image 2.1 ChatML system prefix dropped from conditioning hidden states.
pub const QWEN_IMAGE_2_SYS_PREFIX: &str =
    "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";

/// Format a prompt + `num_images` ordered reference images into the exact Qwen-Image 2.1 ChatML
/// template (`QWEN_IMAGE_2_SYS_PREFIX` + `<|im_start|>user\n<image1><__media__>...{body}<|im_end|>\n<|im_start|>assistant\n`).
pub fn format_qwen_image_2_prompt(prompt: &str, num_images: usize) -> String {
    let body = if prompt.is_empty() { " " } else { prompt };
    if num_images == 0 {
        if prompt.starts_with(QWEN_IMAGE_2_SYS_PREFIX) {
            return prompt.to_owned();
        }
        return format!(
            "{QWEN_IMAGE_2_SYS_PREFIX}<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n"
        );
    }
    let mut out = String::with_capacity(
        QWEN_IMAGE_2_SYS_PREFIX.len() + num_images * 24 + body.len() + 48,
    );
    out.push_str(QWEN_IMAGE_2_SYS_PREFIX);
    out.push_str("<|im_start|>user\n");
    for pic_idx in 1..=num_images {
        if pic_idx > 1 {
            out.push(' ');
        }
        out.push_str(&format!("<image{pic_idx}><__media__>"));
    }
    out.push_str(body);
    out.push_str("<|im_end|>\n<|im_start|>assistant\n");
    out
}

/// Build an on-device raw Qwen-Image 2.1 [`TextEncode`] specification from a pre-formatted
/// [`format_qwen_image_2_prompt`] string, preserving exact system-prefix drop, assistant suffix,
/// ordered `<imageN><__media__>` framing, `image_pad_mask`, and `Tap::PreFinalNorm`.
pub fn qwen_image_2_raw_encode<'a>(
    formatted_prompt: &'a str,
    media: &'a [Media],
    drop_prefix: u32,
    num_layers: u32,
) -> TextEncode<'a> {
    TextEncode::raw(&MODEL, formatted_prompt)
        .with_media(media)
        .with_taps(qwen_image_2_taps(num_layers))
        .with_special(false, true)
        .with_drop_prefix(drop_prefix)
        .with_overflow(if media.is_empty() {
            Overflow::Truncate
        } else {
            Overflow::Fail
        })
}

/// Build a canonical Qwen-Image 2.1 [`TextEncode`] specification preserving ordered multi-reference
/// media, system-prefix drop, and pre-final-norm tap.
pub fn qwen_image_2_encode<'a>(
    prompt: &'a str,
    media: &'a [Media],
    system_prompt: Option<&'a str>,
    drop_prefix: u32,
    num_layers: u32,
) -> TextEncode<'a> {
    let mut enc = TextEncode::chat(&MODEL, prompt)
        .with_media(media)
        .with_taps(qwen_image_2_taps(num_layers))
        .with_special(false, true)
        .with_drop_prefix(drop_prefix);
    if let Some(sys) = system_prompt {
        enc = enc.with_system(sys, true);
    }
    enc
}

/// Build a canonical FLUX.3 Klein [`TextEncode`] specification (`layers 4..=32 step 4`,
/// `pad_to` multiple of 80, `max_tokens = 4096`).
pub fn flux3_klein_encode<'a>(prompt: &'a str, pad_to: Option<u32>) -> TextEncode<'a> {
    let mut enc = TextEncode::raw(&MODEL, prompt)
        .with_taps(flux3_klein_taps())
        .with_special(false, true)
        .with_max_tokens(4096)
        .with_overflow(Overflow::Truncate);
    if let Some(pad) = pad_to {
        enc = enc.with_pad_to(pad);
    }
    enc
}

/// Build a canonical P-H3-Image [`TextEncode`] specification with mixed intermediate + `FinalNorm`
/// taps and ordered multimodal references (images and/or short video clips).
pub fn p_h3_image_encode<'a>(prompt: &'a str, media: &'a [Media]) -> TextEncode<'a> {
    TextEncode::raw(&MODEL, prompt)
        .with_media(media)
        .with_taps(p_h3_image_taps())
        .with_special(false, true)
}

// ============================================================================
// Serde Defaults
// ============================================================================

const fn default_in_channels() -> usize {
    3
}
const fn default_patch_size() -> usize {
    16
}
const fn default_temporal_patch_size() -> usize {
    2
}
const fn default_spatial_merge_size() -> usize {
    2
}
const fn default_num_position_embeddings() -> usize {
    2304
}
const fn default_eps() -> f32 {
    1e-6
}
const fn default_vision_rope_theta() -> f32 {
    10_000.0
}
const fn default_text_rope_theta() -> f32 {
    5_000_000.0
}
const fn default_mrope_sections() -> [i32; 4] {
    [24, 20, 20, 0]
}
const fn default_min_pixels() -> u64 {
    65_536
}
const fn default_max_pixels() -> u64 {
    16_777_216
}
const fn default_image_mean() -> [f32; 3] {
    [0.5, 0.5, 0.5]
}
const fn default_image_std() -> [f32; 3] {
    [0.5, 0.5, 0.5]
}
const fn default_vision_start_id() -> u32 {
    DEFAULT_VISION_START_ID
}
const fn default_vision_end_id() -> u32 {
    DEFAULT_VISION_END_ID
}
const fn default_image_pad_id() -> u32 {
    DEFAULT_IMAGE_PAD_ID
}
const fn default_video_pad_id() -> u32 {
    DEFAULT_VIDEO_PAD_ID
}
const fn default_true() -> bool {
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_vision_cfg() -> Qwen3VlVisionConfig {
        Qwen3VlVisionConfig {
            in_channels: 3,
            patch_size: 16,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            hidden_size: 1152,
            out_hidden_size: 4096,
            depth: 27,
            num_heads: 16,
            intermediate_size: 4304,
            num_position_embeddings: 2304,
            layer_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            rope_sections: None,
            deepstack_visual_indexes: vec![8, 16, 24],
            min_pixels: 4 * 32 * 32,
            max_pixels: 1_003_520,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            vision_start_token_id: DEFAULT_VISION_START_ID,
            vision_end_token_id: DEFAULT_VISION_END_ID,
            image_pad_token_id: DEFAULT_IMAGE_PAD_ID,
            video_pad_token_id: DEFAULT_VIDEO_PAD_ID,
            video_sample_fps: Some(2.0),
            use_gelu_erf: false,
            has_pre_ln: false,
            has_post_ln: true,
        }
    }

    #[test]
    fn smart_resize_respects_factor_min_max_and_aspect_bounds() {
        // Exact multiple of 32 inside bounds is preserved.
        assert_eq!(
            smart_resize(256, 256, 32, 4096, 1_003_520).unwrap(),
            (256, 256)
        );
        // Large 4096x2048 downscales below max_pixels keeping multiples of 32.
        let (h, w) = smart_resize(2048, 4096, 32, 4096, 1_003_520).unwrap();
        assert_eq!(h % 32, 0);
        assert_eq!(w % 32, 0);
        assert!(u64::from(h) * u64::from(w) <= 1_003_520);
        // Tiny 16x16 upscales above min_pixels keeping multiples of 32.
        let (h_up, w_up) = smart_resize(16, 16, 32, 16_384, 1_003_520).unwrap();
        assert_eq!(h_up % 32, 0);
        assert_eq!(w_up % 32, 0);
        assert!(u64::from(h_up) * u64::from(w_up) >= 16_384);
        // Extreme aspect ratio (>200) is refused loudly.
        assert!(smart_resize(10, 4096, 32, 4096, 1_003_520).is_err());
    }

    #[test]
    fn vl_layout_handles_still_image_duplication_and_odd_video_clip_pair_repeat() {
        let cfg = sample_vision_cfg();
        assert_eq!(cfg.deepstack_target(8), Some(0));
        assert_eq!(cfg.deepstack_target(16), Some(1));
        assert_eq!(cfg.deepstack_target(24), Some(2));
        assert_eq!(cfg.deepstack_target(0), None);
        assert_eq!(cfg.effective_rope_sections(), [18, 18, 0, 0]);

        // Still image 256x128 -> patch=16 -> grid (1, 8, 16) -> merged (1, 4, 8) = 32 rows.
        let still = MediaInfo {
            kind: MediaKind::Image,
            width: 256,
            height: 128,
            frames: 1,
            fps: 0.0,
            sample_fps: None,
            frame_times: vec![0.0],
            samples: 0,
            sample_rate: 0,
            channels: 3,
        };
        let layout = vl_layout_with_config(&cfg, &still).unwrap();
        assert_eq!(layout.pieces.len(), 3);
        assert_eq!(
            layout.pieces[0],
            MediaPiece::Delimiter(vec![DEFAULT_VISION_START_ID])
        );
        assert_eq!(
            layout.pieces[2],
            MediaPiece::Delimiter(vec![DEFAULT_VISION_END_ID])
        );
        match &layout.pieces[1] {
            MediaPiece::Span {
                source,
                transform,
                positions,
                rows,
            } => {
                assert_eq!(*rows, 32);
                assert_eq!(transform.width, 256);
                assert_eq!(transform.height, 128);
                assert_eq!(source.times.len(), 2); // duplicated still pair
                assert_eq!(positions.dims, [1, 4, 8]);
                assert_eq!(positions.temporal.len(), 32);
            }
            other => panic!("expected Span, got {other:?}"),
        }

        // Exact 1-second clip: 24 frames @ 24 fps sampled at 2 fps -> indices [0, 12], 1 pair,
        // actual timestamps [0.0, 0.5], midpoint 0.25 -> "<0.2 seconds>", matching merged rows.
        let clip_24 = MediaInfo {
            kind: MediaKind::Video,
            width: 128,
            height: 128,
            frames: 24,
            fps: 24.0,
            sample_fps: Some(2.0),
            frame_times: (0..24).map(|i| (i as f64) / 24.0).collect(),
            samples: 0,
            sample_rate: 0,
            channels: 3,
        };
        let pairs_24 = sample_video_pairs(&clip_24, 2.0).unwrap();
        assert_eq!(pairs_24.len(), 1);
        assert_eq!((pairs_24[0].frame_0, pairs_24[0].frame_1), (0, 12));
        assert!((pairs_24[0].time_0 - 0.0).abs() < 1e-12);
        assert!((pairs_24[0].time_1 - 0.5).abs() < 1e-12);
        assert_eq!(pairs_24[0].formatted_timestamp, "<0.2 seconds>");
        let vlayout_24 = vl_layout_with_config(&cfg, &clip_24).unwrap();
        assert_eq!(vlayout_24.pieces.len(), 3);
        let rows_24: u32 = vlayout_24
            .pieces
            .iter()
            .filter_map(|p| match p {
                MediaPiece::Span { rows, positions, .. } => {
                    assert!(positions.temporal.iter().all(|&t| t == 0));
                    Some(*rows)
                }
                _ => None,
            })
            .sum();
        assert_eq!(rows_24, (128 / 32) * (128 / 32));

        // Partial final pair: 25 frames @ 24 fps sampled at 2 fps -> [0, 12] + [24, 24] (2 pairs),
        // with relative temporal offset == 0 on BOTH pairs (no extra +g_idx drift).
        let clip = MediaInfo {
            kind: MediaKind::Video,
            width: 128,
            height: 128,
            frames: 25,
            fps: 24.0,
            sample_fps: Some(2.0),
            frame_times: (0..25).map(|i| (i as f64) / 24.0).collect(),
            samples: 0,
            sample_rate: 0,
            channels: 3,
        };
        let pairs = sample_video_pairs(&clip, 2.0).unwrap();
        assert_eq!(pairs.len(), 2);
        assert_eq!((pairs[0].frame_0, pairs[0].frame_1), (0, 12));
        assert_eq!(pairs[0].formatted_timestamp, "<0.2 seconds>");
        assert_eq!((pairs[1].frame_0, pairs[1].frame_1), (24, 24));
        assert!((pairs[1].time_0 - 1.0).abs() < 1e-12);
        assert!((pairs[1].time_1 - 1.0).abs() < 1e-12);
        assert_eq!(pairs[1].formatted_timestamp, "<1.0 seconds>");

        let vlayout = vl_layout_with_config(&cfg, &clip).unwrap();
        assert_eq!(vlayout.pieces.len(), 6); // 2 pairs x (start, span, end)
        for piece in &vlayout.pieces {
            if let MediaPiece::Span { positions, rows, .. } = piece {
                assert_eq!(*rows, 16);
                assert!(
                    positions.temporal.iter().all(|&t| t == 0),
                    "each video pair block must use relative temporal offset 0, got {:?}",
                    positions.temporal
                );
            }
        }

        // 5-minute (300s) / 24 fps clip sampled at 2 fps preserves true timestamps up to ~300s
        // (and zero extra M-RoPE pair offset on pair 299!).
        let five_min_clip = MediaInfo {
            kind: MediaKind::Video,
            width: 128,
            height: 128,
            frames: 300 * 24,
            fps: 24.0,
            sample_fps: Some(2.0),
            frame_times: vec![],
            samples: 0,
            sample_rate: 0,
            channels: 3,
        };
        let five_min_pairs = sample_video_pairs(&five_min_clip, 2.0).unwrap();
        assert_eq!(five_min_pairs.len(), 300);
        assert!((five_min_pairs.first().unwrap().midpoint_time - 0.25).abs() < 1e-6);
        assert!(
            five_min_pairs.last().unwrap().midpoint_time >= 299.0,
            "5-min clip must reach ~300s, got {}",
            five_min_pairs.last().unwrap().midpoint_time
        );
        let five_min_layout = vl_layout_with_config(&cfg, &five_min_clip).unwrap();
        let last_span = five_min_layout
            .pieces
            .iter()
            .rev()
            .find_map(|p| match p {
                MediaPiece::Span { positions, .. } => Some(positions),
                _ => None,
            })
            .unwrap();
        assert!(last_span.temporal.iter().all(|&t| t == 0));

        // Explicit VFR actual timestamps preserved under target sample_fps subsampling.
        let mut vfr_times: Vec<f64> = (0..24).map(|i| (i as f64) / 24.0).collect();
        vfr_times[12] = 0.62;
        let clip_vfr = MediaInfo {
            kind: MediaKind::Video,
            width: 128,
            height: 128,
            frames: 24,
            fps: 24.0,
            sample_fps: Some(2.0),
            frame_times: vfr_times,
            samples: 0,
            sample_rate: 0,
            channels: 3,
        };
        let pairs_vfr = sample_video_pairs(&clip_vfr, 2.0).unwrap();
        assert_eq!(pairs_vfr.len(), 1);
        assert_eq!((pairs_vfr[0].frame_0, pairs_vfr[0].frame_1), (0, 12));
        assert!((pairs_vfr[0].time_1 - 0.62).abs() < 1e-12);
        assert_eq!(pairs_vfr[0].formatted_timestamp, "<0.3 seconds>");
    }

    #[test]
    fn tower_positions_4d_follow_2x2_merge_order() {
        let pos = build_tower_positions_4d(
            PatchGrid {
                temporal: 1,
                height: 2,
                width: 4,
            },
            2,
        )
        .unwrap();
        // Merge blocks (bh=0, bw=0): (0,0),(0,1),(1,0),(1,1); (bh=0, bw=1): (0,2),(0,3),(1,2),(1,3).
        let expected_y = [0, 0, 1, 1, 0, 0, 1, 1];
        let expected_x = [0, 1, 0, 1, 2, 3, 2, 3];
        assert_eq!(&pos[0..8], &expected_y);
        assert_eq!(&pos[8..16], &expected_x);
        assert_eq!(&pos[16..24], &expected_y);
        assert_eq!(&pos[24..32], &expected_x);
    }

    #[test]
    fn consumer_taps_and_missing_low_vocab_mask_match_spec() {
        // FLUX.3 Klein: HF hidden_states 4..=32 step 4 -> BlockOut(3, 7, ..., 31).
        let klein = flux3_klein_taps();
        assert_eq!(klein.pack, LayerPack::Concat);
        assert_eq!(
            klein.ordered,
            vec![
                Tap::BlockOut(3),
                Tap::BlockOut(7),
                Tap::BlockOut(11),
                Tap::BlockOut(15),
                Tap::BlockOut(19),
                Tap::BlockOut(23),
                Tap::BlockOut(27),
                Tap::BlockOut(31),
            ]
        );

        // P-H3-Image: mixed intermediate BlockOut + FinalNorm in exact order!
        let ph3 = p_h3_image_taps();
        assert_eq!(
            ph3.ordered,
            vec![
                Tap::BlockOut(12),
                Tap::BlockOut(18),
                Tap::BlockOut(24),
                Tap::BlockOut(30),
                Tap::FinalNorm,
            ]
        );

        // Qwen3-VL missing low vocab IDs mask prepends `-inf` before valid logits.
        let masked = apply_missing_low_vocab_mask_f32(&[1.5, -2.0, 0.25], 1, 3, 2).unwrap();
        assert_eq!(masked.len(), 5);
        assert!(masked[0].is_infinite() && masked[0].is_sign_negative());
        assert!(masked[1].is_infinite() && masked[1].is_sign_negative());
        assert_eq!(&masked[2..5], &[1.5, -2.0, 0.25]);
    }
}
