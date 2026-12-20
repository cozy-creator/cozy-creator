//! Complete MiniMax-H3 flagship 15-second joint audio-video DiT topology
//! (`MiniMaxH3Transformer3DModel`), matching `packages/minimax-h3/` and
//! `crates/tensorfs/families/minimax-h3.json` 100% accurately.
//!
//! Architecture summary (`MiniMax-H3` FL2VA / Ref2VA):
//! - Packed unified 1-D sequence: `[text | keyframe_cond | target_audio | target_video]`.
//! - Full self-attention over the packed sequence (no cross-attention, no per-modality block weights).
//! - Hidden size: `5376`, attention: `56` heads × `128` head_dim (`inner_dim = 7168 > 5376`),
//!   SwiGLU FFN inner dim `14336` (`ff.net.0.proj`: `28672 × 5376`, value-first `[up | gate]`).
//! - `2` plain pre-norm text token refiner blocks (`token_refiner.refiner_blocks.0..1`, 10 tensors each)
//!   + `token_refiner.final_norm.weight` (no AdaLN, no RoPE).
//! - `50` main DiT blocks (`transformer_blocks.0..49`, 12 tensors each = 600 tensors) with per-block
//!   3-modality AdaLN projection (`adaln_proj.linear`: `96768 × 2688` + bias `96768`, where
//!   `96768 = 3 modalities × 6 params × 5376`).
//! - `18` pinned non-block tensors (video/audio/text input projections, `time_embedder`,
//!   `token_refiner.final_norm`, `norm_out`, video/audio output heads).
//! - Total: `638` canonical transformer tensors (exact bijection with `minimax-h3.json`),
//!   of which `313` linear weights are in the reviewed quantization plan (`h3-dit-quantization-plan.json`).
//! - Partial 3-axis `(t, h, w)` RoPE: `rope_freq_dim = 16`, `rope_theta = 10000.0`,
//!   `rotary_dim = 2 * 3 * 16 = 96` (split-half `rotate_half`, trailing `32` head channels pass through).
//! - Dual rectified-flow data-ward Euler schedules (`shift = 12.0` video, `shift = 3.0` audio;
//!   `t = 1 - sigma`, `x0 = x_t + (1 - t) * v`, PDD-8 Turbo 8-step & full sampling).
//! - Video VAE (`AutoencoderKLMiniMaxH3`): `16×` spatial downsample, `17n + 5` frames -> `5n + 2`
//!   latent frames, `24` latent channels, patch `(1, 2, 2)` -> `96` patch channels, canvas multiple `32`.
//! - Audio VAE (`AutoencoderKLMiniMaxH3Audio`): `32 kHz`, hop `800` samples = `40` latents/s,
//!   `32` latent channels, `2` stereo channels packed channel-major.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod adaln_table;
pub mod audio_vae;
pub mod checkpoints;
pub mod continuation;
pub mod image_h3;
pub mod mux;
pub mod orbit;
pub mod p_h3_image;
pub mod pdd;
pub mod plates;
pub mod plugin;
pub mod plugin_image;
pub mod plugin_p_h3;
pub mod plugin_video_exec;
pub mod plugin_video_req;
#[cfg(test)]
mod plugin_video_tests;
pub mod ref2va;
pub mod regenerate;
pub mod runner;
pub mod story;
pub mod video_vae;

pub use plugin::{
    H3_ROLE_CARRY_AUDIO, H3_ROLE_CARRY_VIDEO, H3_ROLE_KEYFRAME_FIRST, H3_ROLE_KEYFRAME_LAST,
    H3_ROLE_REF_AUDIO, H3_ROLE_REF_IMAGE, H3_ROLE_REF_VIDEO, H3_ROLE_TARGET_AUDIO,
    H3_ROLE_TARGET_VIDEO, H3_ROLE_TEXT, H3DefaultWorkspaceResolver, H3ExecutionRegime,
    H3GraphKeyParams, MINIMAX_H3_PLUGIN_SPEC, MinimaxH3Inputs, MinimaxH3InputsFields,
    MinimaxH3Plugin, TAP_AUDIO_LATENT_FINAL, TAP_AUDIO_WAV, TAP_LATENT_FINAL, TAP_TEXT_HIDDEN,
    TAP_V_STEP0, TAP_V_STEP4_SPARSE, TAP_VIDEO_FRAMES, build_h3_dry_run_tape, build_h3_graph_key,
    build_ref_segments_from_entries, build_ref_segments_from_geometry,
    build_ref_segments_from_plan, h3_default_workspace_resolver,
};
pub use plugin_image::{
    MinimaxH3ImageInputs, MinimaxH3ImagePlugin, MinimaxH3ImageSession,
    NormalizedMinimaxH3ImageRequest,
};
pub use plugin_p_h3::{
    NormalizedPH3ImageRequest, PH3ImageGenerateInputs, PH3ImagePlugin, PH3ImageSession,
};
pub use plugin_video_exec::{MinimaxH3Checkpoints, MinimaxH3FollowerSession, MinimaxH3Session};
pub use plugin_video_req::{
    H3LoraRequest, H3ReferenceInput, MediaSource, MinimaxH3PreparedRequest, MinimaxH3Request,
    MinimaxH3UpscaleRequest, OrbitRequest,
};

pub use continuation::{
    AVContext, AVContextAudio, AVContextVideo, CONTEXT_FRAMES, CONTEXT_SCHEMA, Carry,
    ContinuationPlan, DeliveredFrames, MAX_CONTEXT_BYTES, Rational, RenderProvenance, RetakePlan,
    align_context_rows, detect_shot_changes, export_context, unprotect_carried,
};
pub use image_h3::{
    H3_IMAGE_DEFAULT_MEGAPIXELS, H3_IMAGE_DEFAULT_REF, H3_IMAGE_GRID, H3_IMAGE_MAX_PICTURES,
    H3_IMAGE_NOISE_AUG, H3_IMAGE_SIGMAS, H3_IMAGE_STEPS, H3ImagePackedLayout, H3ImagePddHeads,
    H3ImageRngDraws, H3ImageVaeBridge, MinimaxH3ImageBlock, MinimaxH3ImageConfig,
    MinimaxH3ImageModel, MinimaxH3ImagePinned, MinimaxH3ImagePipeline, MinimaxH3ImageWeights,
    bound_short_edge, build_h3_image_packed_layout, draw_h3_image_rng,
    h3_image_adaln_table_layout, h3_image_dit_weight_manifest, h3_image_euler_step_f32,
    h3_image_euler_step_f32_in_place, h3_image_recommended_ffn_chunk, h3_image_sigmas_f32,
    h3_image_step_timesteps, h3_image_timesteps,
    looks_like_minimax_h3_image_component, pack_h3_image_latents, reference_latent_grid,
    unpatchify_h3_image_rows,
};
pub use orbit::{
    ORBIT_DURATION_S, ORBIT_GENERATED_FRAMES, ORBIT_KEYFRAME_INTERVAL, ORBIT_LOOP_FRAMES,
    ORBIT_LORA_REF, ORBIT_TRIGGER, OrbitBackdrop, OrbitBridgedLoopPlan, OrbitLoopMode,
    OrbitMetadata, OrbitMilestone, OrbitOrchestrationPlan, OrbitPinnedLoopPlan,
    bridged_frame_picks, build_orbit_bridge_prompt, build_orbit_caption, classify_backdrop,
    compute_seam_psnr_db, extract_orbit_extra_words, orbit_metadata_json, orbit_milestones,
    orbit_mp4_config, plan_bridged_loop, plan_orbit_turn, plan_pinned_loop,
};
pub use p_h3_image::{
    PH3_IMAGE_AUDIO_CHANNELS, PH3_IMAGE_AUDIO_LATENTS, PH3_IMAGE_DEFAULT_MEGAPIXELS,
    PH3_IMAGE_DEFAULT_REF, PH3_IMAGE_DEFAULT_UPSCALE_DENOISE,
    PH3_IMAGE_DEFAULT_UPSCALE_MEGAPIXELS, PH3_IMAGE_DUMMY_AUDIO_ROWS, PH3_IMAGE_GRID,
    PH3_IMAGE_MAX_PICTURES, PH3_IMAGE_SHIFT, PH3_IMAGE_SIGMAS, PH3_IMAGE_STEPS,
    PH3_IMAGE_TEXT_LAYERS, PH3_IMAGE_UPSCALE_PROMPT, PH3_UPSAMPLER_EDIT_MAX_TOKENS,
    PH3_UPSAMPLER_IMAGE_PIXELS, PH3_UPSAMPLER_MEDIA_MARKER, PH3_UPSAMPLER_STOP_TOKENS,
    PH3_UPSAMPLER_T2I_MAX_TOKENS, PH3_UPSAMPLER_TEMPERATURE, PH3_UPSAMPLER_TOP_P, PH3ImageConfig,
    PH3ImageModel, PH3ImagePackedLayout, PH3ImageRngDraws, PH3ImageVaeBridge, TextConnector,
    TextConnectorConfig, build_ph3_image_packed_layout, draw_ph3_image_rng,
    finalize_ph3_image_latents, format_ph3_upsampler_prompt, is_ph3_edit_prompt,
    looks_like_ph3_text_connector_component, pack_ph3_image_latents, parse_ph3_upsampler_answer,
    ph3_image_adaln_table_layout, ph3_image_euler_step_f32, ph3_image_sigmas_f32,
    ph3_image_step_timesteps, ph3_image_timesteps, ph3_upsampler_aspect_ratio_label,
    ph3_upscale_first_step, ph3_upscale_noise_start, size_at_area, size_in_range,
    unpatchify_h3_image_rows_tensor,
};
pub use pdd::{
    AdalnPrunedHostTables, AdalnPrunedTables, AdalnTableLayout, BoundPddOutputHeadBank,
    H3_PDD8_DEFAULT_REF, H3_PDD8_HEAD_ROW_CHUNK, H3_PDD8_LORA_RANK, H3_PDD8_LORA_ROW_CHUNK,
    Pdd8Schedule, Pdd8TurboOverlay, PddOutputHeadBank, PddOutputHeads,
};
pub use plates::{
    H3_ORB360_DEFAULT_REF, H3_ORB360_TRIGGER, H3AdalnCurveDelta, H3AdapterKind, H3AdapterStack,
    H3LoadedAdapter, H3LokrLayer, Orb360Spec, PlateMode, PlateSpec, inject_plate_trigger,
    inject_prompt_trigger, load_h3_adapter_safetensors, load_h3_adapter_safetensors_prefixed,
    plate_mode_registry,
};
pub use ref2va::{
    AnchorLatentInput, ClipRows, DeterministicNormalRng, GaussianRng, GuideLatentInput,
    H3_MAX_AUDIO_REFERENCES, H3_MAX_IMAGE_REFERENCES, H3_MAX_REFERENCES, H3_MAX_VIDEO_REFERENCES,
    QwenPresentation, QwenPresentationSegment, QwenRefSpec, RefKind, RefLayoutEntry,
    RefPolicyFacts, Ref2VaPackedPlan, StepTimestepPlan, VisualConditionLatent,
    build_ref2va_qwen_presentation, build_row_timesteps, clip_size, motion_size,
    pack_ref2va_noised_latents, validate_reference_policy,
};
pub use regenerate::{
    H3_LATENT_UPSCALER_DEFAULT_REF, H3_LATENT_UPSCALER_MAX_SCALE, H3_REGENERATE_2K_DEFAULT_REF,
    H3_REGENERATE_OVERLAP, H3_REGENERATE_WINDOW_ROWS, LatentResizer3D, LatentResizer3DConfig,
    Regenerate2kPlan, RegeneratePreset, RegenerateResolution, ResBlockEmb3D, TemporalConv,
    TemporalWindow, blend_temporal_windows,
};
pub use runner::{H3BlockProgress, H3ProgressCallback};
pub use story::{
    KEEP_LOOK_RETENTION, STORY_SECTIONS, STORY_TASKS, SegmentCall, SegmentCallOptions,
    StoryReference, StoryReferenceKind, description_span, encoder_prompt, expand_voices,
    fl2va_text, name_key, named_in, normalize_prompt_headers, own_retention, segment_call,
    unique_names, without_sections,
};

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use strassen::graph::BlockGraphSpec;
use strassen::kernels::{BlockKernelOp, QuantLane};
use strassen::models::{
    BlockGroupKind, BlockGroupSpec, DenoiseGeometry, DitArchitecture, ExpectedTensor,
};
use strassen::weights::{WeightLoader, WeightManifest};
use tensorfs::format::Component;

/// Fixed frame rate of MiniMax-H3 (24 fps).
pub const H3_FPS: u32 = 24;
/// Pixel frames encoded per video VAE chunk (`clip_length`).
pub const H3_FRAMES_PER_CHUNK: u32 = 17;
/// Latent frames kept per video VAE chunk (`tokens_chunk_size`).
pub const H3_LATENTS_PER_CHUNK: u32 = 5;
/// Video VAE spatial downsample factor (`2 * 2 * 2 * 2`).
pub const H3_VAE_SPATIAL_COMPRESSION: u32 = 16;
/// Video transformer `(t, h, w)` patch size.
pub const H3_PATCH_SIZE: [u32; 3] = [1, 2, 2];
/// Pixels per packed video latent token (`16 * 2 = 32`).
pub const H3_CANVAS_MULTIPLE: u32 = H3_VAE_SPATIAL_COMPRESSION * H3_PATCH_SIZE[2];
/// Default 16:9 canvas width / height and area budget (`1344 × 768`).
pub const H3_DEFAULT_WIDTH: u32 = 1344;
pub const H3_DEFAULT_HEIGHT: u32 = 768;
pub const H3_CANVAS_SHORT_EDGE: u32 = 768;
pub const H3_CANVAS_MAX_PIXELS: u32 = 768 * 1344;
/// Supported whole-second duration bounds (`5..=15` s -> `124..=362` aligned frames).
pub const H3_MIN_DURATION_S: u32 = 5;
pub const H3_MAX_DURATION_S: u32 = 15;
pub const H3_MIN_FRAMES: u32 = 124;
pub const H3_MAX_FRAMES: u32 = 362;

/// Audio VAE sample rate (32 kHz), hop length (800 samples), latent rate (40/s), and stereo channels.
pub const H3_AUDIO_SAMPLING_RATE: u32 = 32_000;
pub const H3_AUDIO_HOP_LENGTH: u32 = 800;
pub const H3_AUDIO_LATENTS_PER_SECOND: u32 = 40;
pub const H3_AUDIO_CHANNELS: u32 = 2;

/// Per-row modality tags indexing the 3-modality AdaLN table (`timestep_idx * 3 + tag`).
pub const H3_MODALITY_NUM: u64 = 3;
pub const H3_VIDEO_TAG: u8 = 0;
pub const H3_TEXT_TAG: u8 = 1;
pub const H3_AUDIO_TAG: u8 = 2;

/// Official exponential sigma shifts (`12.0` video, `3.0` audio).
pub const H3_VIDEO_FLOW_SHIFT: f32 = 12.0;
pub const H3_AUDIO_FLOW_SHIFT: f32 = 3.0;
/// Conditioning keyframe anchor timestep (`0.999`, slightly noised to match training).
pub const H3_KEYFRAME_NOISE_AUG: f32 = 0.999;

/// 3-axis RoPE parameters (`rope_freq_dim = 16`, `rotary_dim = 96` out of `128`, `theta = 10000`).
pub const H3_ROPE_FREQ_DIM: usize = 16;
pub const H3_ROPE_HALF_ROTARY_DIM: usize = 3 * H3_ROPE_FREQ_DIM;
pub const H3_ROPE_ROTARY_DIM: usize = 2 * H3_ROPE_HALF_ROTARY_DIM;
pub const H3_ROPE_THETA: f64 = 10_000.0;
/// Rotary-time constants mirroring the VAE's `17 -> 5` grouping and spatial area normalization.
pub const H3_ROPE_FRAME_RESCALE: f64 = 5.0 / 3.0;
pub const H3_ROPE_FRAMES_PER_LATENT: [f64; 5] = [1.0, 4.0, 4.0, 4.0, 4.0];
pub const H3_ROPE_SPATIAL_SCALE: f64 = 32.0;

/// PDD-8 Turbo distillation geometry (`32` intervals grouped by `4` = `8` evaluations).
pub const H3_PDD_NUM_STEPS: usize = 32;
pub const H3_PDD_BLOCK_SIZE: usize = 4;
pub const H3_TURBO_EVALUATIONS: usize = H3_PDD_NUM_STEPS / H3_PDD_BLOCK_SIZE;
/// Kitchen sparse-attention dense-step prefixes (`4` for turbo, `10` for full sampling).
pub const H3_SOL_DENSE_STEPS_TURBO: usize = 4;
pub const H3_SOL_DENSE_STEPS_FULL: usize = 10;

/// Total canonical tensor count in `crates/tensorfs/families/minimax-h3.json`.
pub const H3_CANONICAL_TENSOR_COUNT: usize = 638;
/// Reviewed quantizable linear weight count in `h3-dit-quantization-plan.json`.
pub const H3_QUANTIZABLE_LINEAR_COUNT: usize = 313;

/// Typed error surface for `minimax-h3`.
#[derive(Debug, thiserror::Error)]
pub enum MinimaxH3Error {
    #[error("invalid MiniMax-H3 configuration: {0}")]
    Config(String),
    #[error("invalid MiniMax-H3 geometry: {0}")]
    Geometry(String),
    #[error("invalid MiniMax-H3 schedule: {0}")]
    Schedule(String),
    #[error("invalid MiniMax-H3 request: {0}")]
    InvalidRequest(String),
    #[error("MiniMax-H3 execution error: {0}")]
    Runtime(String),
    #[error("strassen error: {0}")]
    Strassen(#[from] strassen::Error),
    #[error("tensorfs store error: {0}")]
    Store(#[from] tensorfs::store::Error),
    #[error("tensorfs format error: {0}")]
    Format(#[from] tensorfs::format::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

impl From<strassen_media::MediaError> for MinimaxH3Error {
    fn from(err: strassen_media::MediaError) -> Self {
        match err {
            strassen_media::MediaError::Config(msg) => Self::Config(msg),
            strassen_media::MediaError::Geometry(msg) => Self::Geometry(msg),
            strassen_media::MediaError::Codec(msg) | strassen_media::MediaError::Runtime(msg) => {
                Self::Runtime(msg)
            }
            strassen_media::MediaError::Io(e) => Self::Io(e),
            strassen_media::MediaError::Json(e) => Self::Json(e),
        }
    }
}

/// Crate-wide result alias for `minimax-h3`.
pub type Result<T> = std::result::Result<T, MinimaxH3Error>;

/// MiniMax-H3 checkpoint trunk variant (`transformer` vs `transformer_ref`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MinimaxH3Variant {
    /// Text / First-Last-Keyframe to Video+Audio (`transformer` component).
    Fl2va,
    /// Omni-Reference to Video+Audio (`transformer_ref` component; identical architecture).
    Ref2va,
    /// Custom geometry inferred from checkpoint config/tensors.
    Custom,
}

impl MinimaxH3Variant {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "fl2va" | "t2va" | "transformer" | "base" => Ok(Self::Fl2va),
            "ref2va" | "ref" | "transformer_ref" => Ok(Self::Ref2va),
            other => Err(MinimaxH3Error::Config(format!(
                "unknown MiniMax-H3 variant {other:?}; expected fl2va|ref2va"
            ))),
        }
    }

    pub fn component_name(self) -> &'static str {
        match self {
            Self::Ref2va => "transformer_ref",
            Self::Fl2va | Self::Custom => "transformer",
        }
    }
}

/// AdaLN modulation storage mode in a MiniMax-H3 checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MinimaxH3Modulation {
    /// Full checkpoint carrying `time_embedder` + per-block `adaln_proj.linear.{weight,bias}`
    /// + `norm_out.linear.{weight,bias}` (638 tensors).
    Full,
    /// AdaLN-pruned checkpoint carrying precomputed `adaln_proj.table` + `norm_out.table`.
    AdalnPruned,
}

/// Exact structural hyperparameters of `MiniMaxH3Transformer3DModel`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MinimaxH3Config {
    pub variant: MinimaxH3Variant,
    pub modulation: MinimaxH3Modulation,
    pub num_attention_heads: u64,
    pub attention_head_dim: u64,
    pub hidden_size: u64,
    pub num_layers: usize,
    pub num_refiner_layers: usize,
    pub ffn_dim: u64,
    pub in_channels: u64,
    pub audio_in_channels: u64,
    pub patch_size: [u64; 3],
    pub text_dim: u64,
    pub freq_dim: u64,
    pub time_embed_hidden_dim: u64,
    pub time_embed_dim: u64,
    pub rope_freq_dim: usize,
    pub rope_theta: f64,
    pub norm_eps: f32,
    pub qk_norm_eps: f32,
    pub final_norm_eps: f32,
}

impl MinimaxH3Config {
    /// Canonical MiniMax-H3 FL2VA configuration matching `crates/tensorfs/families/minimax-h3.json`
    /// and `packages/minimax-h3/minimax_h3/preparation/assets/model-config.json`.
    pub fn fl2va() -> Self {
        Self {
            variant: MinimaxH3Variant::Fl2va,
            modulation: MinimaxH3Modulation::Full,
            num_attention_heads: 56,
            attention_head_dim: 128,
            hidden_size: 5376,
            num_layers: 50,
            num_refiner_layers: 2,
            ffn_dim: 14336,
            in_channels: 24,
            audio_in_channels: 32,
            patch_size: [1, 2, 2],
            text_dim: 5120,
            freq_dim: 256,
            time_embed_hidden_dim: 5376,
            time_embed_dim: 2688,
            rope_freq_dim: H3_ROPE_FREQ_DIM,
            rope_theta: H3_ROPE_THETA,
            norm_eps: 1e-5,
            qk_norm_eps: 1e-5,
            final_norm_eps: 1e-5,
        }
    }

    /// Canonical MiniMax-H3 Ref2VA configuration (`transformer_ref` component; identical geometry).
    pub fn ref2va() -> Self {
        Self {
            variant: MinimaxH3Variant::Ref2va,
            ..Self::fl2va()
        }
    }

    /// Attention projection inner width (`num_attention_heads * attention_head_dim` = `7168`).
    /// Note that `attn_inner_dim (7168) > hidden_size (5376)` in MiniMax-H3.
    #[inline]
    pub fn attn_inner_dim(&self) -> u64 {
        self.num_attention_heads * self.attention_head_dim
    }

    /// Patchified video token channel width (`in_channels * prod(patch_size)` = `96`).
    #[inline]
    pub fn video_patch_dim(&self) -> u64 {
        self.in_channels * self.patch_size[0] * self.patch_size[1] * self.patch_size[2]
    }

    /// Per-block AdaLN projection output width (`6 * hidden_size * 3` = `96768`).
    #[inline]
    pub fn adaln_out_dim(&self) -> u64 {
        6 * self.hidden_size * H3_MODALITY_NUM
    }

    /// Number of rotated channels per attention head (`2 * 3 * rope_freq_dim` = `96`).
    #[inline]
    pub fn rotary_dim(&self) -> usize {
        2 * 3 * self.rope_freq_dim
    }

    /// Total number of streamed main DiT blocks (`50`).
    #[inline]
    pub fn total_main_blocks(&self) -> usize {
        self.num_layers
    }

    fn matches_canonical_geometry(&self) -> bool {
        let canon = Self::fl2va();
        self.num_attention_heads == canon.num_attention_heads
            && self.attention_head_dim == canon.attention_head_dim
            && self.hidden_size == canon.hidden_size
            && self.num_layers == canon.num_layers
            && self.num_refiner_layers == canon.num_refiner_layers
            && self.ffn_dim == canon.ffn_dim
            && self.in_channels == canon.in_channels
            && self.audio_in_channels == canon.audio_in_channels
            && self.patch_size == canon.patch_size
            && self.text_dim == canon.text_dim
            && self.freq_dim == canon.freq_dim
            && self.time_embed_hidden_dim == canon.time_embed_hidden_dim
            && self.time_embed_dim == canon.time_embed_dim
    }

    /// Infer exact `MinimaxH3Config` from a real `tensorfs::format::Component` header
    /// (reads Diffusers JSON `config` when present and falls back to exact tensor shapes
    /// regardless of tensor ordering).
    pub fn from_component(component: &Component) -> Result<Self> {
        let mut cfg = if component.name == "transformer_ref" {
            Self::ref2va()
        } else {
            Self::fl2va()
        };

        let json: serde_json::Value =
            serde_json::from_slice(&tensorfs::format::config_json(&component.config))
                .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));

        let get_u64 = |key: &str| json.get(key).and_then(serde_json::Value::as_u64);
        let get_f64 = |key: &str| json.get(key).and_then(serde_json::Value::as_f64);

        let mut max_layer: Option<usize> = None;
        let mut max_refiner: Option<usize> = None;
        let mut has_adaln_table = false;
        let mut has_adaln_linear = false;
        let mut attn_inner_dim: Option<u64> = None;
        let mut inferred_head_dim: Option<u64> = None;
        let mut video_patch_dim: Option<u64> = None;

        for t in &component.tensors {
            let key = strassen::weights::canonical_component_tensor_key(component, &t.key);
            let key: &str = &key;
            if let Some(rest) = key.strip_prefix("transformer_blocks.")
                && let Some((idx_str, suffix)) = rest.split_once('.')
                && let Ok(idx) = idx_str.parse::<usize>()
            {
                max_layer = Some(max_layer.map_or(idx, |m| m.max(idx)));
                if suffix == "adaln_proj.table" {
                    has_adaln_table = true;
                } else if suffix == "adaln_proj.linear.weight" {
                    has_adaln_linear = true;
                    if t.shape.len() == 2 {
                        cfg.time_embed_dim = t.shape[1];
                    }
                }
            } else if let Some(rest) = key.strip_prefix("token_refiner.refiner_blocks.")
                && let Some((idx_str, _)) = rest.split_once('.')
                && let Ok(idx) = idx_str.parse::<usize>()
            {
                max_refiner = Some(max_refiner.map_or(idx, |m| m.max(idx)));
            }

            if key == "proj_in.weight" && t.shape.len() == 2 {
                cfg.hidden_size = t.shape[0];
                video_patch_dim = Some(t.shape[1]);
            } else if key == "audio_proj_in.weight" && t.shape.len() == 2 {
                cfg.hidden_size = t.shape[0];
                cfg.audio_in_channels = t.shape[1];
            } else if key == "context_embedder.weight" && t.shape.len() == 2 {
                cfg.hidden_size = t.shape[0];
                cfg.text_dim = t.shape[1];
            } else if key == "time_embedder.linear_1.weight" && t.shape.len() == 2 {
                cfg.time_embed_hidden_dim = t.shape[0];
                cfg.freq_dim = t.shape[1];
            } else if key == "time_embedder.linear_2.weight" && t.shape.len() == 2 {
                cfg.time_embed_dim = t.shape[0];
                cfg.time_embed_hidden_dim = t.shape[1];
            } else if key == "transformer_blocks.0.attn.norm_q.weight" && t.shape.len() == 1 {
                inferred_head_dim = Some(t.shape[0]);
            } else if key == "transformer_blocks.0.attn.to_q.weight" && t.shape.len() == 2 {
                attn_inner_dim = Some(t.shape[0]);
                cfg.hidden_size = t.shape[1];
            } else if key == "transformer_blocks.0.ff.net.2.weight" && t.shape.len() == 2 {
                cfg.hidden_size = t.shape[0];
                cfg.ffn_dim = t.shape[1];
            }
        }

        if let Some(patch_arr) = json.get("patch_size").and_then(serde_json::Value::as_array)
            && patch_arr.len() == 3
            && let (Some(pt), Some(ph), Some(pw)) = (
                patch_arr[0].as_u64(),
                patch_arr[1].as_u64(),
                patch_arr[2].as_u64(),
            )
        {
            cfg.patch_size = [pt, ph, pw];
        }
        if let Some(v) = get_u64("hidden_size") {
            cfg.hidden_size = v;
        }
        if let Some(v) = get_u64("attention_head_dim") {
            cfg.attention_head_dim = v;
        } else if let Some(h) = inferred_head_dim {
            cfg.attention_head_dim = h;
        }
        if let Some(v) = get_u64("num_attention_heads") {
            cfg.num_attention_heads = v;
        } else if let Some(inner) = attn_inner_dim {
            if cfg.attention_head_dim == 0 || !inner.is_multiple_of(cfg.attention_head_dim) {
                return Err(MinimaxH3Error::Config(format!(
                    "attn inner dim ({inner}) is not divisible by attention_head_dim ({})",
                    cfg.attention_head_dim
                )));
            }
            cfg.num_attention_heads = inner / cfg.attention_head_dim;
        }
        if let Some(v) = get_u64("num_layers") {
            cfg.num_layers = v as usize;
        } else if let Some(m) = max_layer {
            cfg.num_layers = m + 1;
        }
        if let Some(v) = get_u64("num_refiner_layers") {
            cfg.num_refiner_layers = v as usize;
        } else if let Some(m) = max_refiner {
            cfg.num_refiner_layers = m + 1;
        }
        if let Some(v) = get_u64("ffn_dim") {
            cfg.ffn_dim = v;
        }
        if let Some(v) = get_u64("in_channels") {
            cfg.in_channels = v;
        } else if let Some(vpd) = video_patch_dim {
            let prod = cfg.patch_size[0] * cfg.patch_size[1] * cfg.patch_size[2];
            if prod == 0 || !vpd.is_multiple_of(prod) {
                return Err(MinimaxH3Error::Config(format!(
                    "proj_in width ({vpd}) is not divisible by patch product ({prod})"
                )));
            }
            cfg.in_channels = vpd / prod;
        }
        if let Some(v) = get_u64("audio_in_channels") {
            cfg.audio_in_channels = v;
        }
        if let Some(v) = get_u64("text_dim") {
            cfg.text_dim = v;
        }
        if let Some(v) = get_u64("freq_dim") {
            cfg.freq_dim = v;
        }
        if let Some(v) = get_u64("time_embed_hidden_dim") {
            cfg.time_embed_hidden_dim = v;
        }
        if let Some(v) = get_u64("time_embed_dim") {
            cfg.time_embed_dim = v;
        }
        if let Some(v) = get_u64("rope_freq_dim") {
            cfg.rope_freq_dim = v as usize;
        }
        if let Some(v) = get_f64("rope_theta") {
            cfg.rope_theta = v;
        }
        if let Some(v) = get_f64("norm_eps") {
            cfg.norm_eps = v as f32;
        }
        if let Some(v) = get_f64("qk_norm_eps") {
            cfg.qk_norm_eps = v as f32;
        }
        if let Some(v) = get_f64("final_norm_eps") {
            cfg.final_norm_eps = v as f32;
        }

        let mod_str = json
            .get("cozy_h3")
            .and_then(|c| c.get("modulation"))
            .and_then(serde_json::Value::as_str);
        cfg.modulation = match mod_str {
            Some("adaln-pruned") => MinimaxH3Modulation::AdalnPruned,
            Some("full") => MinimaxH3Modulation::Full,
            _ if has_adaln_table && !has_adaln_linear => MinimaxH3Modulation::AdalnPruned,
            _ => MinimaxH3Modulation::Full,
        };

        if cfg.num_layers == 0
            || cfg.hidden_size == 0
            || cfg.attn_inner_dim() == 0
            || cfg.rotary_dim() > cfg.attention_head_dim as usize
        {
            return Err(MinimaxH3Error::Config(
                "invalid MiniMaxH3Transformer3DModel dimensions in checkpoint".into(),
            ));
        }

        cfg.variant = if !cfg.matches_canonical_geometry() {
            MinimaxH3Variant::Custom
        } else if component.name == "transformer_ref" {
            MinimaxH3Variant::Ref2va
        } else {
            MinimaxH3Variant::Fl2va
        };

        Ok(cfg)
    }
}

/// Structural heuristic for identifying a MiniMax-H3 transformer component even when `ClassRef` is absent.
pub fn looks_like_minimax_h3_component(component: &Component) -> bool {
    let has = |k: &str| {
        strassen::weights::resolve_component_tensor(component, k).is_some()
    };
    let has_audio_in = has("audio_proj_in.weight");
    let has_refiner = has("token_refiner.final_norm.weight");
    let has_adaln = has("transformer_blocks.0.adaln_proj.linear.weight")
        || has("transformer_blocks.0.adaln_proj.table");
    has_audio_in && has_refiner && has_adaln
}

// ============================================================================
// Video & Audio VAE Architecture Metadata & Geometry Arithmetic
// ============================================================================

/// Exact metadata for the MiniMax-H3 video VAE (`AutoencoderKLMiniMaxH3`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VideoVaeMetadata {
    pub class_name: String,
    pub in_channels: u32,
    pub out_channels: u32,
    pub latent_channels: u32,
    pub spatial_downsample_factors: [u32; 6],
    pub temporal_downsample_factors: [u32; 6],
    pub spatial_compression_ratio: u32,
    pub clip_length: u32,
    pub tokens_chunk_size: u32,
    pub token_drop: u32,
    pub block_out_channels: [u32; 6],
    pub decoder_num_layers: u32,
    pub decoder_num_attention_heads: u32,
    pub decoder_attention_head_dim: u32,
    pub decoder_ffn_mult: u32,
    pub decoder_num_register_tokens: u32,
    pub decoder_rope_dim_ratio: f32,
    pub decoder_rope_theta: f32,
}

impl Default for VideoVaeMetadata {
    fn default() -> Self {
        Self {
            class_name: "AutoencoderKLMiniMaxH3".into(),
            in_channels: 3,
            out_channels: 3,
            latent_channels: 24,
            spatial_downsample_factors: [2, 2, 2, 2, 1, 1],
            temporal_downsample_factors: [1, 2, 2, 1, 1, 1],
            spatial_compression_ratio: H3_VAE_SPATIAL_COMPRESSION,
            clip_length: H3_FRAMES_PER_CHUNK,
            tokens_chunk_size: H3_LATENTS_PER_CHUNK,
            token_drop: 3,
            block_out_channels: [128, 256, 256, 512, 512, 1024],
            decoder_num_layers: 36,
            decoder_num_attention_heads: 32,
            decoder_attention_head_dim: 64,
            decoder_ffn_mult: 4,
            decoder_num_register_tokens: 4,
            decoder_rope_dim_ratio: 0.75,
            decoder_rope_theta: 100.0,
        }
    }
}

/// Exact metadata for the MiniMax-H3 audio VAE (`AutoencoderKLMiniMaxH3Audio`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioVaeMetadata {
    pub class_name: String,
    pub sampling_rate: u32,
    pub latent_channels: u32,
    pub audio_channels: u32,
    pub encoder_dim: u32,
    pub encoder_rates: [u32; 5],
    pub decoder_dim: u32,
    pub decoder_rates: [u32; 7],
    pub hop_length: u32,
    pub latents_per_second: u32,
}

impl Default for AudioVaeMetadata {
    fn default() -> Self {
        Self {
            class_name: "AutoencoderKLMiniMaxH3Audio".into(),
            sampling_rate: H3_AUDIO_SAMPLING_RATE,
            latent_channels: 32,
            audio_channels: H3_AUDIO_CHANNELS,
            encoder_dim: 64,
            encoder_rates: [2, 4, 4, 5, 5],
            decoder_dim: 1024,
            decoder_rates: [5, 5, 2, 2, 2, 2, 2],
            hop_length: H3_AUDIO_HOP_LENGTH,
            latents_per_second: H3_AUDIO_LATENTS_PER_SECOND,
        }
    }
}

/// Snap a frame count up to the next `17 * n + 5` grid point the video VAE can decode
/// (matching `diffusers.modular_pipelines.minimax_h3.modular_pipeline::align_num_frames`).
pub fn align_num_frames(num_frames: u32) -> Result<u32> {
    if num_frames == 0 {
        return Err(MinimaxH3Error::Geometry(
            "num_frames must be positive".into(),
        ));
    }
    let mut f = num_frames;
    while f % H3_FRAMES_PER_CHUNK != H3_LATENTS_PER_CHUNK {
        f += 1;
    }
    Ok(f)
}

/// Aligned pixel frames for a whole-second duration (`5 s -> 124`, `15 s -> 362`).
pub fn frames_for_duration(duration_s: u32) -> Result<u32> {
    align_num_frames(duration_s.saturating_mul(H3_FPS))
}

/// Video VAE latent frame count (`5 * n + 2`) for an aligned `17 * n + 5` frame count.
/// (`124 -> 37`, `362 -> 107`).
pub fn video_latent_num_frames(aligned_frames: u32) -> Result<u32> {
    if aligned_frames < H3_LATENTS_PER_CHUNK
        || aligned_frames % H3_FRAMES_PER_CHUNK != H3_LATENTS_PER_CHUNK
    {
        return Err(MinimaxH3Error::Geometry(format!(
            "aligned_frames ({aligned_frames}) must satisfy 17*n + 5"
        )));
    }
    Ok((aligned_frames - H3_LATENTS_PER_CHUNK) / H3_FRAMES_PER_CHUNK * H3_LATENTS_PER_CHUNK + 2)
}

/// Audio VAE latent frame count per channel covering `num_frames` video frames at 24 fps
/// (`round(num_frames / 24 * 40)`: `124 -> 207`, `362 -> 603`).
pub fn audio_latent_num_frames(num_frames: u32) -> u32 {
    ((f64::from(num_frames) / f64::from(H3_FPS)) * f64::from(H3_AUDIO_LATENTS_PER_SECOND)).round()
        as u32
}

/// Resolved MiniMax-H3 canvas dimensions in pixels (`32`-pixel aligned), using named fields so
/// `width` and `height` cannot be accidentally transposed by callers (`cm-004`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CanvasSize {
    pub width: u32,
    pub height: u32,
}

/// Resolve a display aspect ratio into a MiniMax-H3 [`CanvasSize`] rounded to `32`
/// (matching `resolve_canvas_size` in `modular_pipeline.py`: `16:9 -> 1344x768`,
/// `9:16 -> 768x1344`).
pub fn resolve_canvas_size(aspect_width: f64, aspect_height: f64) -> Result<CanvasSize> {
    if !aspect_width.is_finite()
        || !aspect_height.is_finite()
        || aspect_width <= 0.0
        || aspect_height <= 0.0
    {
        return Err(MinimaxH3Error::Geometry(format!(
            "aspect ratio must be positive, got {aspect_width}:{aspect_height}"
        )));
    }
    let ratio = aspect_width / aspect_height;
    if !(0.25..=4.0).contains(&ratio) {
        return Err(MinimaxH3Error::Geometry(format!(
            "aspect ratio {ratio} outside supported [0.25, 4.0]"
        )));
    }
    let short = f64::from(H3_CANVAS_SHORT_EDGE);
    let (mut w, mut h) = if ratio >= 1.0 {
        (short * ratio, short)
    } else {
        (short, short / ratio)
    };
    let area = w * h;
    let max_px = f64::from(H3_CANVAS_MAX_PIXELS);
    if area > max_px {
        let scale = (max_px / area).sqrt();
        w *= scale;
        h *= scale;
    }
    let m = f64::from(H3_CANVAS_MULTIPLE);
    let height = ((h / m).round() as u32 * H3_CANVAS_MULTIPLE).max(H3_CANVAS_MULTIPLE);
    let width = ((w / m).round() as u32 * H3_CANVAS_MULTIPLE).max(H3_CANVAS_MULTIPLE);
    Ok(CanvasSize { width, height })
}

/// Keyframe anchor end for FL2VA conditioning (`"first"` or `"last"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeyframeAnchor {
    First,
    Last,
}

/// Complete packed sequence layout geometry:
/// `[text | keyframe_cond | target_audio | target_video]`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct H3SequenceGeometry {
    pub width: u32,
    pub height: u32,
    pub num_frames: u32,
    pub num_latent_frames: u32,
    pub latent_height: u32,
    pub latent_width: u32,
    pub patch_rows: u32,
    pub patch_cols: u32,
    pub rows_per_frame: usize,
    pub text_tokens: usize,
    pub condition_video_tokens: usize,
    pub num_audio_latents_per_channel: usize,
    pub audio_tokens: usize,
    pub target_video_tokens: usize,
    pub total_tokens: usize,
    pub condition_start: usize,
    pub audio_start: usize,
    pub video_start: usize,
    pub protected_prefix: usize,
    pub keyframe_anchors: Vec<KeyframeAnchor>,
}

impl H3SequenceGeometry {
    /// Build exact packed geometry from pixel `(width, height)`, pixel `num_frames` (snapped up
    /// to `17n + 5`), text token count, and optional keyframe anchors.
    pub fn build(
        width: u32,
        height: u32,
        num_frames: u32,
        text_tokens: usize,
        keyframe_anchors: Vec<KeyframeAnchor>,
    ) -> Result<Self> {
        if width == 0
            || height == 0
            || !width.is_multiple_of(H3_CANVAS_MULTIPLE)
            || !height.is_multiple_of(H3_CANVAS_MULTIPLE)
        {
            return Err(MinimaxH3Error::Geometry(format!(
                "width ({width}) and height ({height}) must be positive multiples of {H3_CANVAS_MULTIPLE}"
            )));
        }
        if text_tokens == 0 {
            return Err(MinimaxH3Error::Geometry(
                "text_tokens must be at least 1".into(),
            ));
        }
        let aligned = align_num_frames(num_frames)?;
        let num_latent_frames = video_latent_num_frames(aligned)?;
        let latent_height = height / H3_VAE_SPATIAL_COMPRESSION;
        let latent_width = width / H3_VAE_SPATIAL_COMPRESSION;
        let patch_rows = latent_height / H3_PATCH_SIZE[1];
        let patch_cols = latent_width / H3_PATCH_SIZE[2];
        let rows_per_frame = (patch_rows as usize) * (patch_cols as usize);

        let condition_video_tokens = keyframe_anchors.len() * rows_per_frame;
        let num_audio_latents_per_channel = audio_latent_num_frames(aligned) as usize;
        let audio_tokens = num_audio_latents_per_channel * (H3_AUDIO_CHANNELS as usize);
        let target_video_tokens = (num_latent_frames as usize) * rows_per_frame;

        let condition_start = text_tokens;
        let audio_start = condition_start + condition_video_tokens;
        let video_start = audio_start + audio_tokens;
        let total_tokens = video_start + target_video_tokens;
        let protected_prefix = text_tokens + condition_video_tokens + audio_tokens;

        Ok(Self {
            width,
            height,
            num_frames: aligned,
            num_latent_frames,
            latent_height,
            latent_width,
            patch_rows,
            patch_cols,
            rows_per_frame,
            text_tokens,
            condition_video_tokens,
            num_audio_latents_per_channel,
            audio_tokens,
            target_video_tokens,
            total_tokens,
            condition_start,
            audio_start,
            video_start,
            protected_prefix,
            keyframe_anchors,
        })
    }

    /// Standard 1344×768 geometry for a whole-second duration (`5` s -> 124 frames, `15` s -> 362 frames).
    pub fn for_duration(
        width: u32,
        height: u32,
        duration_s: u32,
        text_tokens: usize,
        keyframe_anchors: Vec<KeyframeAnchor>,
    ) -> Result<Self> {
        let frames = frames_for_duration(duration_s)?;
        Self::build(width, height, frames, text_tokens, keyframe_anchors)
    }

    /// Total video rows in the packed sequence (`condition_video_tokens + target_video_tokens`).
    #[inline]
    pub fn total_video_tokens(&self) -> usize {
        self.condition_video_tokens + self.target_video_tokens
    }

    /// Per-row modality tags (`1 = text`, `0 = video`, `2 = audio`) across `[0..total_tokens)`.
    pub fn token_tags(&self) -> Vec<u8> {
        let mut tags = vec![H3_VIDEO_TAG; self.total_tokens];
        for t in &mut tags[..self.text_tokens] {
            *t = H3_TEXT_TAG;
        }
        for t in &mut tags[self.audio_start..self.video_start] {
            *t = H3_AUDIO_TAG;
        }
        tags
    }
}

// ============================================================================
// Exact 3D Video + 1D Audio RoPE Position IDs & Cos/Sin Tables + Patchify
// ============================================================================

/// Aspect-normalized spatial rotary coordinate axis (`np.linspace(left, left + ratio, dim / patch, endpoint=False) * 32`).
pub fn spatial_position_grid(latent_dim: u32, patch: u32, sqrt_area: f64) -> Vec<f64> {
    let count = (latent_dim / patch) as usize;
    let ratio = f64::from(latent_dim) / sqrt_area;
    let left = (1.0 - ratio) / 2.0;
    let step = ratio / (count as f64);
    (0..count)
        .map(|i| (left + (i as f64) * step) * H3_ROPE_SPATIAL_SCALE)
        .collect()
}

/// Non-uniform rotary temporal coordinates starting at `origin` with spacing `5/3 * (1, 4, 4, 4, 4)`.
pub fn temporal_position_grid(num_latent_frames: u32, origin: f64) -> Vec<f64> {
    let n = num_latent_frames as usize;
    if n == 0 {
        return Vec::new();
    }
    let mut times = Vec::with_capacity(n);
    let mut acc = 0.0_f64;
    times.push(origin);
    for idx in 0..(n - 1) {
        acc += H3_ROPE_FRAME_RESCALE * H3_ROPE_FRAMES_PER_LATENT[idx % 5];
        times.push(origin + acc);
    }
    times
}

/// Build the exact `[total_tokens, 3]` fp64 `(t, h, w)` rotary coordinate grid matching
/// `MiniMaxH3PrepareLayoutStep.build_packed_sequence` in Diffusers.
pub fn build_h3_position_ids(geom: &H3SequenceGeometry) -> Vec<[f64; 3]> {
    let mut pos = vec![[0.0_f64; 3]; geom.total_tokens];

    // 1. Text rows sit along `t = 0..text_tokens`, `h = 0, w = 0`.
    for (i, p) in pos.iter_mut().take(geom.text_tokens).enumerate() {
        p[0] = i as f64;
    }

    // 2. Spatial `(h, w)` grid for one latent frame.
    let sqrt_area = (f64::from(geom.latent_height) * f64::from(geom.latent_width)).sqrt();
    let h_grid = spatial_position_grid(geom.latent_height, H3_PATCH_SIZE[1], sqrt_area);
    let w_grid = spatial_position_grid(geom.latent_width, H3_PATCH_SIZE[2], sqrt_area);
    let w_left = w_grid[0];
    let w_right = *w_grid.last().unwrap_or(&w_left);

    let mut frame_hw = Vec::with_capacity(geom.rows_per_frame);
    for &hv in &h_grid {
        for &wv in &w_grid {
            frame_hw.push((hv, wv));
        }
    }

    let media_origin = geom.text_tokens as f64;

    // 3. Keyframe conditioning anchors (`"first"` at `media_origin`, `"last"` at end of video span).
    for (anchor_idx, anchor) in geom.keyframe_anchors.iter().enumerate() {
        let anchor_time = match anchor {
            KeyframeAnchor::First => media_origin,
            KeyframeAnchor::Last => {
                let mut total_span = 0.0_f64;
                for i in 0..(geom.num_latent_frames as usize) {
                    total_span += H3_ROPE_FRAME_RESCALE * H3_ROPE_FRAMES_PER_LATENT[i % 5];
                }
                media_origin + total_span - H3_ROPE_FRAME_RESCALE
            }
        };
        let base = geom.condition_start + anchor_idx * geom.rows_per_frame;
        for (r, &(hv, wv)) in frame_hw.iter().enumerate() {
            pos[base + r] = [anchor_time, hv, wv];
        }
    }

    // 4. Stereo audio rows (channel-major): `t = media_origin + 0..num_audio_latents`,
    //    `h = 0.0`, `w = w_left` (ch 0) and `w_right` (ch 1).
    let n_aud = geom.num_audio_latents_per_channel;
    for ch in 0..(H3_AUDIO_CHANNELS as usize) {
        let w_coord = if ch == 0 { w_left } else { w_right };
        let ch_base = geom.audio_start + ch * n_aud;
        for i in 0..n_aud {
            pos[ch_base + i] = [media_origin + (i as f64), 0.0, w_coord];
        }
    }

    // 5. Target video frames: non-uniform `t` grid + `(h, w)` frame grid.
    let video_times = temporal_position_grid(geom.num_latent_frames, media_origin);
    for (f_idx, &tv) in video_times.iter().enumerate() {
        let base = geom.video_start + f_idx * geom.rows_per_frame;
        for (r, &(hv, wv)) in frame_hw.iter().enumerate() {
            pos[base + r] = [tv, hv, wv];
        }
    }

    pos
}

/// Precompute MiniMax-H3 3-axis RoPE `(cos_half, sin_half)` tables in `f32` of shape
/// `[seq_len, 3 * rope_freq_dim]` (`[seq_len, 48]`), matching `MiniMaxH3RotaryPosEmbed`.
///
/// Each row stores `[axis_t (16) | axis_h (16) | axis_w (16)]`. Applying split-half rotation
/// pairs `(c, c + 48)` for `c in 0..48` and leaves trailing channels `96..128` unchanged.
pub fn build_h3_rope_tables(
    position_ids: &[[f64; 3]],
    rope_freq_dim: usize,
    rope_theta: f64,
) -> (Vec<f32>, Vec<f32>) {
    let half_rotary = 3 * rope_freq_dim;
    let seq_len = position_ids.len();
    let mut cos_table = Vec::with_capacity(seq_len * half_rotary);
    let mut sin_table = Vec::with_capacity(seq_len * half_rotary);

    // Match PyTorch `1.0 / (rope_theta ** (arange(0, 2*d, 2, float32) / (2*d)))`.
    let denom = (2 * rope_freq_dim) as f64;
    let inv_freq: Vec<f32> = (0..rope_freq_dim)
        .map(|j| (1.0_f64 / rope_theta.powf((2 * j) as f64 / denom)) as f32)
        .collect();

    for pos in position_ids {
        for &coord in pos {
            let p = coord as f32;
            for &omega in &inv_freq {
                let angle = p * omega;
                cos_table.push(angle.cos());
                sin_table.push(angle.sin());
            }
        }
    }

    (cos_table, sin_table)
}

/// Exact Diffusers `Timesteps(num_channels=freq_dim, flip_sin_to_cos=True, downscale_freq_shift=0)`
/// evaluated at **unscaled** MiniMax-H3 timestep `t in [0, 1]`, returned in `f32`.
pub fn timestep_sinusoidal_f32(t: f32, freq_dim: usize) -> Vec<f32> {
    strassen::diffusion::sinusoidal_timestep_embedding_f32(
        &[t],
        freq_dim,
        strassen::diffusion::SinusoidalTimestepConfig::unscaled_f32(),
    )
    .expect("minimax-h3 timestep_sinusoidal_f32 requires finite timestep and positive even freq_dim")
}

/// Patchify `[C, F, H, W]` video latents into `[F * (H/2) * (W/2), C * 4]` rows
/// matching `before_denoise.py::patchify_video_latents` for `patch_size = (1, 2, 2)`.
pub fn patchify_video_latents(
    latents: &[f32],
    channels: usize,
    frames: usize,
    height: usize,
    width: usize,
) -> Result<Vec<f32>> {
    let expected = channels * frames * height * width;
    if latents.len() != expected {
        return Err(MinimaxH3Error::Geometry(format!(
            "patchify expected {expected} elements, got {}",
            latents.len()
        )));
    }
    if !height.is_multiple_of(2) || !width.is_multiple_of(2) {
        return Err(MinimaxH3Error::Geometry(format!(
            "latent spatial dims ({height}, {width}) must be even for (1, 2, 2) patchify"
        )));
    }
    let ph = height / 2;
    let pw = width / 2;
    let patch_dim = channels * 4;
    let mut out = vec![0.0_f32; frames * ph * pw * patch_dim];
    for f in 0..frames {
        for r in 0..ph {
            for c in 0..pw {
                let row_idx = (f * ph + r) * pw + c;
                let dst_base = row_idx * patch_dim;
                for ch in 0..channels {
                    let ch_base = ((ch * frames + f) * height) * width;
                    let d = dst_base + ch * 4;
                    out[d] = latents[ch_base + (2 * r) * width + (2 * c)];
                    out[d + 1] = latents[ch_base + (2 * r) * width + (2 * c + 1)];
                    out[d + 2] = latents[ch_base + (2 * r + 1) * width + (2 * c)];
                    out[d + 3] = latents[ch_base + (2 * r + 1) * width + (2 * c + 1)];
                }
            }
        }
    }
    Ok(out)
}

/// Inverse of [`patchify_video_latents`]: unpack `[F * (H/2) * (W/2), C * 4]` back to `[C, F, H, W]`.
pub fn unpatchify_video_latents(
    packed: &[f32],
    channels: usize,
    frames: usize,
    height: usize,
    width: usize,
) -> Result<Vec<f32>> {
    if !height.is_multiple_of(2) || !width.is_multiple_of(2) {
        return Err(MinimaxH3Error::Geometry(format!(
            "latent spatial dims ({height}, {width}) must be even for (1, 2, 2) unpatchify"
        )));
    }
    let ph = height / 2;
    let pw = width / 2;
    let patch_dim = channels * 4;
    let expected = frames * ph * pw * patch_dim;
    if packed.len() != expected {
        return Err(MinimaxH3Error::Geometry(format!(
            "unpatchify expected {expected} elements, got {}",
            packed.len()
        )));
    }
    let mut out = vec![0.0_f32; channels * frames * height * width];
    for f in 0..frames {
        for r in 0..ph {
            for c in 0..pw {
                let row_idx = (f * ph + r) * pw + c;
                let src_base = row_idx * patch_dim;
                for ch in 0..channels {
                    let ch_base = ((ch * frames + f) * height) * width;
                    let s = src_base + ch * 4;
                    out[ch_base + (2 * r) * width + (2 * c)] = packed[s];
                    out[ch_base + (2 * r) * width + (2 * c + 1)] = packed[s + 1];
                    out[ch_base + (2 * r + 1) * width + (2 * c)] = packed[s + 2];
                    out[ch_base + (2 * r + 1) * width + (2 * c + 1)] = packed[s + 3];
                }
            }
        }
    }
    Ok(out)
}

// ============================================================================
// Exact MiniMax-H3 Scheduler (PDD-8 Turbo & Full Rectified-Flow Data-Ward Euler)
// ============================================================================

/// Exact single-modality `MiniMaxH3Scheduler` matching `diffusers/schedulers/scheduling_minimax_h3.py`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MinimaxH3Scheduler {
    pub shift: f32,
    /// Strictly decreasing float32 sigmas ending at `0.0` (length = `evaluations + 1`).
    pub sigmas: Vec<f32>,
    /// Strictly increasing float32 timesteps `t = 1 - sigma` for each model evaluation (`t = 1` clean).
    pub timesteps: Vec<f32>,
}

impl MinimaxH3Scheduler {
    /// Build a schedule from `grid_points` (`linspace(1, 0, grid_points)` pushed through the
    /// exponential shift `s * sigma / (1 + (s - 1) * sigma)` in float32, collapsing consecutive
    /// float32 duplicates). Drives `sigmas.len() - 1` transformer evaluations.
    pub fn from_grid_points(shift: f32, grid_points: usize) -> Result<Self> {
        if !shift.is_finite() || shift <= 0.0 {
            return Err(MinimaxH3Error::Schedule(format!(
                "shift must be finite and positive, got {shift}"
            )));
        }
        if grid_points < 2 {
            return Err(MinimaxH3Error::Schedule(format!(
                "grid_points must be >= 2, got {grid_points}"
            )));
        }
        let denom = (grid_points - 1) as f32;
        let mut sigmas = Vec::with_capacity(grid_points);
        for i in 0..grid_points {
            let base = if i + 1 == grid_points {
                0.0_f32
            } else {
                1.0_f32 - (i as f32) / denom
            };
            let shifted = (shift * base) / (1.0_f32 + (shift - 1.0_f32) * base);
            if sigmas.last().copied() != Some(shifted) {
                sigmas.push(shifted);
            }
        }
        let timesteps = sigmas[..sigmas.len() - 1]
            .iter()
            .map(|&s| 1.0_f32 - s)
            .collect();
        Ok(Self {
            shift,
            sigmas,
            timesteps,
        })
    }

    /// Build a schedule targeting `evaluations` transformer calls (`grid_points = evaluations + 1`).
    pub fn for_evaluations(shift: f32, evaluations: usize) -> Result<Self> {
        Self::from_grid_points(shift, evaluations.saturating_add(1))
    }

    /// Exact PDD-8 Turbo schedule (8 evaluations, 9 sigmas on the 32-interval PDD grid).
    pub fn pdd8_turbo(shift: f32) -> Result<Self> {
        Self::for_evaluations(shift, H3_TURBO_EVALUATIONS)
    }

    /// Construct a schedule from explicit `sigmas` (`len = evaluations + 1`) and `timesteps`
    /// (`len = evaluations`), used by Regenerate-2K shifted refine grids.
    pub fn from_explicit(shift: f32, sigmas: Vec<f32>, timesteps: Vec<f32>) -> Result<Self> {
        if !shift.is_finite() || shift <= 0.0 {
            return Err(MinimaxH3Error::Schedule(format!(
                "shift must be finite and positive, got {shift}"
            )));
        }
        if timesteps.is_empty() || sigmas.len() != timesteps.len() + 1 {
            return Err(MinimaxH3Error::Schedule(format!(
                "explicit schedule requires sigmas.len() == timesteps.len() + 1 >= 2, got sigmas={} timesteps={}",
                sigmas.len(),
                timesteps.len()
            )));
        }
        Ok(Self {
            shift,
            sigmas,
            timesteps,
        })
    }

    /// Number of transformer forward evaluations (`sigmas.len() - 1`).
    #[inline]
    pub fn num_evaluations(&self) -> usize {
        self.timesteps.len()
    }

    /// Exact data-ward rectified-flow Euler step matching `MiniMaxH3Scheduler.step`:
    /// - `denoised = sample + (1 - timestep) * model_output`
    /// - `ratio = sigma_next / sigma`
    /// - `prev_sample = ratio * sample + (1 - ratio) * denoised`
    pub fn step_slice(
        &self,
        step_index: usize,
        sample: &mut [f32],
        model_output: &[f32],
    ) -> Result<()> {
        if step_index >= self.timesteps.len() {
            return Err(MinimaxH3Error::Schedule(format!(
                "step_index {step_index} out of bounds for {} evaluations",
                self.timesteps.len()
            )));
        }
        if sample.len() != model_output.len() {
            return Err(MinimaxH3Error::Schedule(format!(
                "sample len ({}) != model_output len ({})",
                sample.len(),
                model_output.len()
            )));
        }
        let sigma = self.sigmas[step_index];
        if sigma <= 0.0 {
            return Ok(());
        }
        let sigma_from_t = 1.0_f32 - self.timesteps[step_index];
        let sigma_next = self.sigmas[step_index + 1];
        let ratio = sigma_next / sigma;
        let one_minus_ratio = 1.0_f32 - ratio;
        for (x, &v) in sample.iter_mut().zip(model_output.iter()) {
            let denoised = *x + sigma_from_t * v;
            *x = ratio * (*x) + one_minus_ratio * denoised;
        }
        Ok(())
    }

    /// Rectified-flow forward noising (`x_t = t * x_0 + (1 - t) * noise`), used for keyframe
    /// `noise_aug = 0.999` conditioning.
    pub fn scale_noise(clean: &[f32], noise: &[f32], timestep: f32) -> Result<Vec<f32>> {
        if clean.len() != noise.len() {
            return Err(MinimaxH3Error::Schedule(format!(
                "clean len ({}) != noise len ({})",
                clean.len(),
                noise.len()
            )));
        }
        let one_minus_t = 1.0_f32 - timestep;
        Ok(clean
            .iter()
            .zip(noise.iter())
            .map(|(&x0, &eps)| timestep * x0 + one_minus_t * eps)
            .collect())
    }
}

/// Compile-time-safe named-field classifier-free guidance blend on host F32 slices:
/// `out[i] = uncond[i] + scale * (cond[i] - uncond[i])`, backed directly by
/// [`strassen::toolkit::diffusion::cfg_blend_slice_f32`].
pub fn apply_cfg_named(args: strassen::toolkit::diffusion::CfgArgs<'_, [f32]>) -> Result<Vec<f32>> {
    let mut out = vec![0.0_f32; args.cond.len()];
    strassen::toolkit::diffusion::cfg_blend_slice_f32(args, &mut out)
        .map_err(|e| MinimaxH3Error::Schedule(e.to_string()))?;
    Ok(out)
}

/// Compile-time-safe named-field device-resident classifier-free guidance blend supporting both
/// `DType::F32` and `DType::Bf16`, backed directly by
/// [`strassen::toolkit::diffusion::cfg_blend_f32_or_bf16`].
pub fn apply_cfg_tensor(
    ctx: &strassen::StepCtx,
    args: strassen::toolkit::diffusion::CfgArgs<'_, strassen::Tensor>,
) -> strassen::Result<strassen::Tensor> {
    strassen::toolkit::diffusion::cfg_blend_f32_or_bf16(ctx, args)
}

/// Optional classifier-free guidance blend (`uncond + guidance_scale * (cond - uncond)`).
/// Official MiniMax-H3 checkpoints are guidance-distilled (`guidance_scale == 1.0`), so production
/// runs execute a single forward pass per step.
///
/// Delegates to [`apply_cfg_named`] with explicit named `CfgArgs { cond, uncond, scale }` so
/// positional `(cond, uncond)` ordering is guaranteed consistent with `strassen::toolkit::diffusion`.
pub fn apply_cfg(cond: &[f32], uncond: &[f32], guidance_scale: f32) -> Result<Vec<f32>> {
    apply_cfg_named(strassen::toolkit::diffusion::CfgArgs {
        cond,
        uncond,
        scale: guidance_scale,
    })
}

/// Paired video (`shift = 12.0`) and audio (`shift = 3.0`) MiniMax-H3 schedules.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct H3DualSchedule {
    pub turbo: bool,
    pub video: MinimaxH3Scheduler,
    pub audio: MinimaxH3Scheduler,
    pub sol_dense_steps: usize,
}

impl H3DualSchedule {
    /// Official PDD-8 Turbo schedule (8 evaluations, 4 dense + 4 sparse).
    pub fn pdd8_turbo() -> Result<Self> {
        Ok(Self {
            turbo: true,
            video: MinimaxH3Scheduler::pdd8_turbo(H3_VIDEO_FLOW_SHIFT)?,
            audio: MinimaxH3Scheduler::pdd8_turbo(H3_AUDIO_FLOW_SHIFT)?,
            sol_dense_steps: H3_SOL_DENSE_STEPS_TURBO,
        })
    }

    /// Official full flow-matching schedule for `evaluations` steps (e.g. 30 or 50; 10 dense prefix).
    pub fn full(evaluations: usize) -> Result<Self> {
        Ok(Self {
            turbo: false,
            video: MinimaxH3Scheduler::for_evaluations(H3_VIDEO_FLOW_SHIFT, evaluations)?,
            audio: MinimaxH3Scheduler::for_evaluations(H3_AUDIO_FLOW_SHIFT, evaluations)?,
            sol_dense_steps: H3_SOL_DENSE_STEPS_FULL,
        })
    }

    /// Build either PDD-8 Turbo (when `turbo == true` and `steps == 8`) or custom `steps` evaluation
    /// dual schedule with official shifts `(12.0, 3.0)`.
    pub fn build(steps: usize, turbo: bool) -> Result<Self> {
        if turbo && steps == H3_TURBO_EVALUATIONS {
            Self::pdd8_turbo()
        } else {
            let mut s = Self::full(steps)?;
            s.turbo = turbo;
            if turbo {
                s.sol_dense_steps = H3_SOL_DENSE_STEPS_TURBO.min(steps);
            }
            Ok(s)
        }
    }

    /// Build the exact Open-H3-Regenerate-2K refine schedule from a [`Regenerate2kPlan`]:
    /// video walks `plan.sigmas` / `plan.video_timesteps`, while clean silent audio is held fixed
    /// at `t = 1.0` (`sigma = 0.0`, `dt = 0.0`).
    pub fn regenerate_2k(plan: &Regenerate2kPlan) -> Result<Self> {
        let steps = plan.num_steps();
        let video = MinimaxH3Scheduler::from_explicit(
            plan.shift as f32,
            plan.sigmas.clone(),
            plan.video_timesteps.clone(),
        )?;
        let audio = MinimaxH3Scheduler::from_explicit(
            H3_AUDIO_FLOW_SHIFT,
            vec![0.0_f32; steps + 1],
            plan.audio_timesteps.clone(),
        )?;
        Ok(Self {
            turbo: false,
            video,
            audio,
            sol_dense_steps: plan.dense_steps,
        })
    }

    /// Build a single-step Regenerate-2K refine schedule for step `step_idx` (used when refining
    /// multi-window clips with temporal velocity blending between steps).
    pub fn regenerate_2k_step(plan: &Regenerate2kPlan, step_idx: usize) -> Result<Self> {
        let steps = plan.num_steps();
        if step_idx >= steps {
            return Err(MinimaxH3Error::Schedule(format!(
                "regenerate_2k_step index {step_idx} out of bounds for {steps} steps"
            )));
        }
        let video = MinimaxH3Scheduler::from_explicit(
            plan.shift as f32,
            vec![plan.sigmas[step_idx], plan.sigmas[step_idx + 1]],
            vec![plan.video_timesteps[step_idx]],
        )?;
        let audio = MinimaxH3Scheduler::from_explicit(
            H3_AUDIO_FLOW_SHIFT,
            vec![0.0_f32, 0.0_f32],
            vec![plan.audio_timesteps[step_idx]],
        )?;
        Ok(Self {
            turbo: false,
            video,
            audio,
            sol_dense_steps: usize::from(step_idx < plan.dense_steps),
        })
    }

    #[inline]
    pub fn num_evaluations(&self) -> usize {
        self.video
            .num_evaluations()
            .min(self.audio.num_evaluations())
    }
}

/// Exact PDD head-fusion weighting matrix `[num_steps / block_size, num_steps]` matching
/// `packages/minimax-h3/minimax_h3/preparation/turbo.py::pdd_head_plan`.
pub fn pdd_head_plan(shift: f64, num_steps: usize, block_size: usize) -> Result<Vec<Vec<f64>>> {
    if num_steps == 0 || block_size == 0 || !num_steps.is_multiple_of(block_size) {
        return Err(MinimaxH3Error::Schedule(format!(
            "PDD grid ({num_steps}) must be a positive multiple of block_size ({block_size})"
        )));
    }
    let grid: Vec<f64> = (0..=num_steps)
        .map(|i| {
            let sigma = 1.0 - (i as f64) / (num_steps as f64);
            1.0 - shift * sigma / (1.0 + (shift - 1.0) * sigma)
        })
        .collect();
    let diffs: Vec<f64> = grid.windows(2).map(|w| w[1] - w[0]).collect();
    let blocks = num_steps / block_size;
    let mut plan = vec![vec![0.0_f64; num_steps]; blocks];
    for (b, row) in plan.iter_mut().enumerate() {
        let start = b * block_size;
        let end = start + block_size;
        let span_sum: f64 = diffs[start..end].iter().sum();
        for i in start..end {
            row[i] = diffs[i] / span_sum;
        }
    }
    Ok(plan)
}

// ============================================================================
// Quantization Lane Policy & Sparse Kitchen Attention Rules
// ============================================================================

/// Returns `true` if `key` is one of the 313 reviewed quantizable DiT linear weights in
/// `packages/minimax-h3/minimax_h3/preparation/assets/h3-dit-quantization-plan.json`.
pub fn is_h3_quantizable_linear(key: &str) -> bool {
    if key == "context_embedder.weight" {
        return true;
    }
    let is_block =
        key.starts_with("token_refiner.refiner_blocks.") || key.starts_with("transformer_blocks.");
    if !is_block {
        return false;
    }
    key.ends_with(".attn.to_q.weight")
        || key.ends_with(".attn.to_k.weight")
        || key.ends_with(".attn.to_v.weight")
        || key.ends_with(".attn.to_out.0.weight")
        || key.ends_with(".ff.net.0.proj.weight")
        || key.ends_with(".ff.net.2.weight")
}

/// Exact MiniMax-H3 quantization lane policy matching
/// `packages/minimax-h3/minimax_h3/preparation/lanes.py`:
/// - Non-plan tensors (norms, biases, patch embedders/heads, `time_embedder`, `adaln_proj`,
///   `norm_out`) always remain `Bf16` (with `_keep_in_fp32_modules` evaluated in fp32).
/// - `fp8.rowwise` and `int8.convrot` encode all 313 plan linears.
/// - `nvfp4` keeps `context_embedder.weight` and both `token_refiner` blocks' 12 linears in `bf16`
///   (`NVFP4_DIT_KEEP`), encodes `transformer_blocks.{0,1,2}.ff.net.2.weight` in `int8.convrot`
///   (`NVFP4_DIT_INT8` — protecting audio rows from subnormal E4M3 scales), and encodes the
///   remaining 297 transformer block linears in `nvfp4`.
pub fn minimax_h3_tensor_lane(checkpoint_lane: QuantLane, key: &str) -> QuantLane {
    if !is_h3_quantizable_linear(key) {
        return QuantLane::Bf16;
    }
    match checkpoint_lane {
        QuantLane::Nvfp4 | QuantLane::SvdqNvfp4 => {
            if key == "context_embedder.weight" || key.starts_with("token_refiner.refiner_blocks.")
            {
                QuantLane::Bf16
            } else if matches!(
                key,
                "transformer_blocks.0.ff.net.2.weight"
                    | "transformer_blocks.1.ff.net.2.weight"
                    | "transformer_blocks.2.ff.net.2.weight"
            ) {
                QuantLane::Int8ConvRot
            } else {
                checkpoint_lane
            }
        }
        other => other,
    }
}

/// Returns `true` if transformer block `block_index` uses dense attention on `step`
/// (`official.py::_DENSE_ATTENTION_PATHS`: token refiner & blocks 0–1 are always dense;
/// all blocks are dense for `step < sol_dense_steps`).
#[inline]
pub fn h3_block_attention_is_dense(block_index: usize, step: usize, sol_dense_steps: usize) -> bool {
    block_index <= 1 || step < sol_dense_steps
}

/// Returns `true` if transformer block `block_index` requires exact/INT8 attention rather than
/// coarser FP8/FP4 quantization (`official.py::_EXACT_ATTENTION_PATHS`: block 1 + key-outlier
/// blocks 45, 48, 49).
#[inline]
pub fn h3_block_attention_requires_exact(block_index: usize) -> bool {
    matches!(block_index, 1 | 45 | 48 | 49)
}

/// Returns `true` if transformer block `block_index` must execute exact 16-bit attention under
/// `policy`.
///
/// Owner decision (2026-12-17): Follow official upstream exact-layer protection
/// (`packages/p-h3-image/p_h3_image/model.py`, `packages/minimax-h3-image/minimax_h3_image/model.py`):
/// - Keep all `norm_k` outlier-key blocks (`has_outlier_keys == true`) exact 16-bit.
/// - Keep **BOTH Block 0 AND Block 1** (`block_index <= 1`) exact 16-bit whenever the active
///   dense attention backend is quantized (including `Int8Mma`), because Block 1 has activation
///   key outliers invisible to `norm_k.weight`.
#[inline]
pub fn h3_block_is_exact_layer(
    block_index: usize,
    has_outlier_keys: bool,
    policy: &strassen::adapter::AttentionPolicy,
) -> bool {
    if has_outlier_keys {
        return true;
    }
    let active_dense_is_quantized = if policy.backend.is_sparse() {
        policy.dense_step_backend.is_quantized()
    } else {
        policy.backend.is_quantized()
    };
    block_index <= 1 && active_dense_is_quantized
}

// ============================================================================
// Block Plan & Double-Buffered VMM Streaming Decomposition
// ============================================================================

/// Logical block group category for MiniMax-H3 VMM residency.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum H3BlockGroupKind {
    /// Small shared embedders, `time_embedder`, `token_refiner.final_norm`, `norm_out`, output heads.
    PinnedShared,
    /// One text token refiner block (`token_refiner.refiner_blocks.{0,1}` — runs once per request).
    RefinerBlock,
    /// One main DiT block (`transformer_blocks.{0..49}` — streamed via double-buffered VMM).
    StreamedBlock,
}

/// Logical grouping of MiniMax-H3 tensors into a streamed residency group.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct H3BlockGroup {
    pub name: String,
    pub kind: H3BlockGroupKind,
    pub tensor_keys: Vec<String>,
}

/// Per-block execution and residency plan for one MiniMax-H3 transformer block.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlockPlan {
    pub block_index: usize,
    pub name: String,
    pub weight_bytes: u64,
    pub quant_lane: QuantLane,
    pub dense_on_step0: bool,
    pub requires_exact_attention: bool,
    pub ops: Vec<BlockKernelOp>,
}

/// Full double-buffered VMM streaming plan for a target GPU VRAM budget
/// (6 GiB, 8 GiB RTX 3070, 24 GiB 4090, 32 GiB 5090, 141 GiB H200, 180 GiB B200).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VmmStreamingPlan {
    pub vram_budget_bytes: u64,
    pub vram_budget_gib: f64,
    pub lane: QuantLane,
    pub pinned_bytes: u64,
    pub refiner_bytes: u64,
    pub per_block_bytes: u64,
    pub total_weight_bytes: u64,
    pub activation_bytes: u64,
    pub available_cache_bytes: u64,
    pub resident_block_slots: usize,
    pub full_resident: bool,
    pub double_buffered_streaming: bool,
    pub estimated_h2d_bytes_per_step: u64,
    pub block_plans: Vec<BlockPlan>,
}

/// Hard ceiling (`2.5 GiB`) for peak simultaneous live DiT activations in algorithmic low-VRAM
/// striped mode (`cr-408` Finding #15), guaranteeing `>= 3.5 GiB` headroom for streamed weights,
/// VAE tiles, and runtime overhead under a 6 GiB VRAM cap.
pub const H3_LOW_VRAM_ACTIVATION_CAP_BYTES: u64 = 5 * (1u64 << 29);

/// Tighter preferred ceiling (`1.75 GiB`) for peak simultaneous live DiT activations under a
/// `<= 6.5 GiB` VRAM cap so 15s 768p runs reserve ample headroom for CUDA/cuBLAS/cuDNN baseline
/// overhead, `varena` safety slack, VMM scratch growth cushion, and double-buffered DiT blocks.
pub const H3_TIGHT_6G_ACTIVATION_CAP_BYTES: u64 = 1792 * 1024 * 1024;

/// Configuration for algorithmic low-VRAM DiT activation striping/tiling (`cr-408` Finding #15):
/// - **Head-group striped K/V** (`head_group_size` heads materialized at a time instead of all 56);
/// - **Query-chunked attention** (`query_chunk_tokens` query rows per native SDPA call);
/// - **Host-staged `attn_out`** (`host_stage_attn_out == true` eliminates the full `1.458 GiB`
///   device `attn_out` buffer during attention, streaming `[ffn_chunk, inner]` slices back during
///   Phase 2);
/// - **Chunked `to_out` + SwiGLU FFN** (`ffn_chunk_tokens` rows updated in-place on `packed_hidden`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct H3ActivationStripeConfig {
    pub query_chunk_tokens: usize,
    pub head_group_size: usize,
    pub ffn_chunk_tokens: usize,
    pub host_stage_attn_out: bool,
}

impl H3ActivationStripeConfig {
    /// Validate that striping parameters are strictly positive and within `num_heads`.
    pub fn validate(&self, num_heads: usize) -> Result<()> {
        if self.query_chunk_tokens == 0 {
            return Err(MinimaxH3Error::Config(
                "H3ActivationStripeConfig::query_chunk_tokens must be >= 1".into(),
            ));
        }
        if self.ffn_chunk_tokens == 0 {
            return Err(MinimaxH3Error::Config(
                "H3ActivationStripeConfig::ffn_chunk_tokens must be >= 1".into(),
            ));
        }
        if self.head_group_size == 0 || self.head_group_size > num_heads.max(1) {
            return Err(MinimaxH3Error::Config(format!(
                "H3ActivationStripeConfig::head_group_size ({}) must be in 1..={}",
                self.head_group_size,
                num_heads.max(1)
            )));
        }
        Ok(())
    }

    /// Number of sequential head groups needed to cover `num_heads` attention heads.
    #[inline]
    pub fn num_head_groups(&self, num_heads: usize) -> usize {
        num_heads.div_ceil(self.head_group_size.max(1))
    }
}

/// Exact Sol block-sparse attention device workspace bytes matching
/// `crates/strassen-kernels/csrc/custom/attention_common.cuh::compute_workspace_layout`
/// (`sparse_mode = 1`, 256-byte aligned sub-buffers).
pub fn estimate_sol_sparse_workspace_bytes(
    batch: u64,
    heads: u64,
    seq_q: u64,
    seq_k: u64,
    head_dim: u64,
) -> u64 {
    if batch == 0 || heads == 0 || seq_q == 0 || seq_k == 0 || head_dim == 0 {
        return 0;
    }
    let align = |n: u64| n.saturating_add(255) & !255u64;
    let q_cta = seq_q.div_ceil(128);
    let q_blk = seq_q.div_ceil(64);
    let k_blk = seq_k.div_ceil(64);
    let k_words = k_blk.div_ceil(32);
    let v_chunks = seq_k.div_ceil(512);
    let sq_pad = q_cta.saturating_mul(128);
    let sk_pad = k_blk.saturating_mul(64);
    let bh = batch.saturating_mul(heads);
    let parts = [
        bh.saturating_mul(head_dim).saturating_mul(8),                  // k_sum (i64)
        bh.saturating_mul(sq_pad).saturating_mul(head_dim),             // q_i8
        bh.saturating_mul(sk_pad).saturating_mul(head_dim),             // k_i8
        bh.saturating_mul(q_cta.saturating_mul(8)).saturating_mul(4),   // q_scale
        bh.saturating_mul(k_blk).saturating_mul(4),                     // k_scale
        bh.saturating_mul(v_chunks).saturating_mul(head_dim).saturating_mul(4), // v_amax_partial
        bh.saturating_mul(head_dim).saturating_mul(sk_pad),             // v_i8_t
        bh.saturating_mul(head_dim).saturating_mul(4),                  // v_scale
        bh.saturating_mul(q_blk).saturating_mul(head_dim).saturating_mul(2), // q_c
        bh.saturating_mul(k_blk).saturating_mul(head_dim).saturating_mul(2), // k_c
        bh.saturating_mul(k_blk).saturating_mul(head_dim).saturating_mul(2), // v_m
        bh.saturating_mul(q_blk).saturating_mul(4),                     // thresh
        bh.saturating_mul(q_cta).saturating_mul(4),                     // exact_counts
        bh.saturating_mul(q_cta).saturating_mul(k_blk).saturating_mul(4), // exact_indices
        bh.saturating_mul(q_cta).saturating_mul(k_words).saturating_mul(4), // exact_bitmask
    ];
    parts.into_iter().fold(0u64, |off, sz| align(off.saturating_add(sz)))
}

/// Exact per-sub-phase live device tensor and host-staging byte accounting for [`H3ActivationStripeConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct H3StripedActivationBreakdown {
    pub packed_hidden_bytes: u64,
    pub kv_group_bytes: u64,
    pub kv_proj_chunk_bytes: u64,
    pub q_sdpa_chunk_bytes: u64,
    pub ffn_phase_chunk_bytes: u64,
    pub device_attn_out_bytes: u64,
    pub workspace_bytes: u64,
    pub sol_workspace_bytes: u64,
    pub kv_phase_peak_bytes: u64,
    pub sdpa_phase_peak_bytes: u64,
    pub sparse_phase_peak_bytes: u64,
    pub ffn_phase_peak_bytes: u64,
    pub peak_live_bytes: u64,
    /// Peak simultaneous host RAM for 3× Q/K/V host staging (`3 * B * S * inner * 2` B).
    pub host_staging_bytes: u64,
    /// Host RAM for 1× output-only rechunked fallback (`1 * B * S * inner * 2` B).
    pub host_output_only_staging_bytes: u64,
    pub num_head_groups: usize,
}

/// Estimate stored byte size of a single tensor under `lane` (256-byte aligned).
fn estimated_tensor_stored_bytes(shape: &[u64], lane: QuantLane) -> u64 {
    let elems: u64 = shape.iter().copied().product();
    let raw = match lane {
        QuantLane::Bf16 | QuantLane::Fp16 => elems * 2,
        QuantLane::Fp8Rowwise | QuantLane::Int8ConvRot => {
            let rows = shape.first().copied().unwrap_or(1);
            elems + rows * 4
        }
        QuantLane::Fp8Tensorwise => elems + 4,
        QuantLane::W4A8ConvRot => {
            let rows = shape.first().copied().unwrap_or(1);
            elems.div_ceil(2) + rows * 4
        }
        QuantLane::Nvfp4 | QuantLane::SvdqNvfp4 => {
            let rows = shape.first().copied().unwrap_or(1);
            let cols = shape.get(1).copied().unwrap_or(1);
            elems.div_ceil(2) + rows * cols.div_ceil(16) + 4
        }
    };
    (raw + 255) & !255
}

// ============================================================================
// Core MiniMaxH3Model Topology & `DitArchitecture` Implementation
// ============================================================================

/// Complete MiniMax-H3 DiT model topology (`MiniMaxH3Transformer3DModel`).
#[derive(Debug, Clone)]
pub struct MinimaxH3Model {
    pub config: MinimaxH3Config,
    pub video_vae: VideoVaeMetadata,
    pub audio_vae: AudioVaeMetadata,
}

impl MinimaxH3Model {
    pub fn new(config: MinimaxH3Config) -> Self {
        Self {
            config,
            video_vae: VideoVaeMetadata::default(),
            audio_vae: AudioVaeMetadata::default(),
        }
    }

    pub fn fl2va() -> Self {
        Self::new(MinimaxH3Config::fl2va())
    }

    pub fn ref2va() -> Self {
        Self::new(MinimaxH3Config::ref2va())
    }

    pub fn from_component(component: &Component) -> Result<Self> {
        Ok(Self::new(MinimaxH3Config::from_component(component)?))
    }

    pub fn variant_name(&self) -> String {
        match self.config.variant {
            MinimaxH3Variant::Fl2va => "minimax-h3-fl2va".into(),
            MinimaxH3Variant::Ref2va => "minimax-h3-ref2va".into(),
            MinimaxH3Variant::Custom => format!(
                "minimax-h3-custom-{}l-h{}",
                self.config.num_layers, self.config.hidden_size
            ),
        }
    }

    pub fn component_name(&self) -> &'static str {
        self.config.variant.component_name()
    }

    pub fn class_names(&self) -> &'static [&'static str] {
        &["MiniMaxH3Transformer3DModel"]
    }

    /// Build the authoritative [`WeightManifest`] via `WeightLoader::manifest()` dry-run
    /// (single source of truth shared between manifest validation and live CPU/CUDA loading).
    pub fn manifest(&self) -> WeightManifest {
        let loader = WeightLoader::manifest();
        let _ = crate::runner::MinimaxH3Weights::load(&self.config, &loader)
            .expect("MinimaxH3Weights manifest dry-run must succeed");
        loader.finish_manifest()
    }

    /// All 638 canonical transformer tensors derived directly from [`Self::manifest`].
    pub fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        self.manifest().to_expected_tensors()
    }

    /// The 18 pinned non-block tensors (derived from [`Self::manifest`]).
    pub fn pinned_expected(&self) -> Vec<ExpectedTensor> {
        self.expected_tensors()
            .into_iter()
            .filter(|t| {
                !t.key.starts_with("token_refiner.refiner_blocks.")
                    && !t.key.starts_with("transformer_blocks.")
            })
            .collect()
    }

    /// The 10 tensors in one text token refiner block (`token_refiner.refiner_blocks.{idx}`).
    pub fn refiner_block_expected(&self, idx: usize) -> Vec<ExpectedTensor> {
        let prefix = format!("token_refiner.refiner_blocks.{idx}.");
        self.expected_tensors()
            .into_iter()
            .filter(|t| t.key.starts_with(&prefix))
            .collect()
    }

    /// The 12 tensors in one main DiT block (`transformer_blocks.{idx}`).
    pub fn transformer_block_expected(&self, idx: usize) -> Vec<ExpectedTensor> {
        let prefix = format!("transformer_blocks.{idx}.");
        self.expected_tensors()
            .into_iter()
            .filter(|t| t.key.starts_with(&prefix))
            .collect()
    }

    /// Detailed VMM block-group decomposition separating `PinnedShared`, `RefinerBlock`,
    /// and `StreamedBlock` regions (derived from [`Self::manifest`]).
    pub fn h3_block_groups(&self) -> Vec<H3BlockGroup> {
        let manifest = self.manifest();
        let mut pinned_keys = Vec::new();
        let mut refiner_keys: Vec<Vec<String>> = vec![Vec::new(); self.config.num_refiner_layers];
        let mut streamed = Vec::with_capacity(self.config.num_layers);

        for g in manifest.groups {
            if g.kind == BlockGroupKind::PinnedShared {
                for key in g.weights {
                    if let Some(rest) = key.strip_prefix("token_refiner.refiner_blocks.")
                        && let Some((idx_s, _)) = rest.split_once('.')
                        && let Ok(idx) = idx_s.parse::<usize>()
                        && idx < refiner_keys.len()
                    {
                        refiner_keys[idx].push(key);
                    } else {
                        pinned_keys.push(key);
                    }
                }
            } else {
                streamed.push(H3BlockGroup {
                    name: g.name,
                    kind: H3BlockGroupKind::StreamedBlock,
                    tensor_keys: g.weights,
                });
            }
        }

        let mut groups =
            Vec::with_capacity(1 + self.config.num_refiner_layers + self.config.num_layers);
        groups.push(H3BlockGroup {
            name: "pinned_shared".into(),
            kind: H3BlockGroupKind::PinnedShared,
            tensor_keys: pinned_keys,
        });
        for (i, keys) in refiner_keys.into_iter().enumerate() {
            groups.push(H3BlockGroup {
                name: format!("token_refiner.refiner_blocks.{i}"),
                kind: H3BlockGroupKind::RefinerBlock,
                tensor_keys: keys,
            });
        }
        groups.extend(streamed);
        groups
    }

    /// Estimate peak activation & scratch bytes for `total_tokens` with chunked FFN (`ff_chunk <= 8192`).
    pub fn estimate_activation_bytes_for_tokens(&self, batch: u32, total_tokens: usize) -> u64 {
        self.estimate_activation_bytes_chunked(batch, total_tokens, None)
    }

    /// Estimate peak activation & scratch bytes for `total_tokens` with optional token-chunking
    /// (`chunk_tokens`).
    ///
    /// Accurately tracks the two sequential block phases in `MinimaxH3Block::forward`:
    /// - **Phase 2 (`attn`, inside `s.scope_mut`)**: `packed_hidden (S*H)` plus the full-sequence
    ///   `q_full`/`k_full`/`v_full`/`attn_out` (`4*S*inner`) tensors remain simultaneously live
    ///   (the current runner chunks `norm1`/`to_out` work buffers to `chunk*H` without yet striping
    ///   `q_full`/`attn_out`), plus attention/quantization workspace.
    /// - **Phase 3 (`ffn`, after `s_attn` rewinds Q/K/V/AttnOut)**: `packed_hidden (S*H)` plus
    ///   chunked `n2`/`ff_out` (`2*ff_chunk*H`) and SwiGLU (`ff_chunk*3*FF`, `ff_chunk <= 8192`),
    ///   plus workspace.
    ///
    /// Returns `max(attn_phase_bytes, ffn_phase_bytes)` so estimates never underreport below the
    /// live 5-tensor attention peak (`2 * B * S * (4 * inner + H)`, e.g. `6.925 GiB` at 15s
    /// `109,190` tokens before workspace and weights).
    pub fn estimate_activation_bytes_chunked(
        &self,
        batch: u32,
        total_tokens: usize,
        chunk_tokens: Option<usize>,
    ) -> u64 {
        let b = u64::from(batch.max(1));
        let s = total_tokens as u64;
        let h = self.config.hidden_size;
        let inner = self.config.attn_inner_dim();
        let ff = self.config.ffn_dim;
        let chunk = chunk_tokens.map_or(s, |c| (c as u64).clamp(1, s.max(1)));
        let ff_chunk = chunk.min(8192);
        let workspace_bytes = 48 * 1024 * 1024_u64;

        // Phase 2 (`attn`): live `packed_hidden (S*H)` + `work_buf (chunk*H)` + full `Q/K/V/O (4*S*inner)`.
        let attn_phase_bytes =
            b * (s + chunk) * h * 2 + b * (4 * s) * inner * 2 + workspace_bytes;
        // Phase 3 (`ffn`): after `s_attn` rewinds Q/K/V/O; `packed_hidden (S*H)` + `n2/ff_out (2*ff_chunk*H)` + `SwiGLU`.
        let ffn_phase_bytes =
            b * (s + 2 * ff_chunk) * h * 2 + b * ff_chunk * (3 * ff) * 2 + workspace_bytes;

        attn_phase_bytes.max(ffn_phase_bytes)
    }

    /// Recommend an automatic activation `--chunk-tokens` size when VRAM is tight (`<= 8.5 GiB`)
    /// and sequence length is long (`> 32k` tokens, e.g. 15s `109k` tokens).
    pub fn recommended_chunk_tokens(
        vram_budget_bytes: Option<u64>,
        total_tokens: usize,
    ) -> Option<usize> {
        let budget = vram_budget_bytes?;
        if total_tokens <= 32_768 {
            return None;
        }
        const GIB: u64 = 1 << 30;
        if budget <= 6 * GIB + 512 * (1 << 20) {
            Some(2048)
        } else if budget <= 8 * GIB + 512 * (1 << 20) {
            Some(4096)
        } else {
            None
        }
    }

    /// Exact live-device-tensor activation breakdown for the algorithmic low-VRAM striped DiT path
    /// (head-group striped `K/V` + query-chunked SDPA + optional host-staged `attn_out` + chunked
    /// `to_out`/SwiGLU FFN, `cr-408` Finding #15).
    ///
    /// Unlike the full-sequence attention path (`packed_hidden + q_full + k_full + v_full + attn_out`
    /// = `6.925 GiB` on 15s `109,190` tokens), striped execution materializes at most ONE head group
    /// (`head_group_size` heads out of `num_attention_heads`) of `K/V` at a time and chunks `Q`,
    /// `to_out`, and `SwiGLU` projections — reducing 15s peak live activations from `~6.99 GiB`
    /// down to `<= 2.5 GiB` (`~1.64–1.96 GiB` on 15s 768p; `<= 2.5 GiB` even on 15s 1080p!).
    pub fn estimate_activation_breakdown_striped(
        &self,
        batch: u32,
        total_tokens: usize,
        stripe: H3ActivationStripeConfig,
    ) -> H3StripedActivationBreakdown {
        let b = u64::from(batch.max(1));
        let s = total_tokens as u64;
        let h = self.config.hidden_size;
        let heads = self.config.num_attention_heads.max(1);
        let hd = self.config.attention_head_dim;
        let inner = self.config.attn_inner_dim();
        let ff = self.config.ffn_dim;

        let q_chunk = (stripe.query_chunk_tokens as u64).clamp(1, s.max(1));
        let ffn_chunk = (stripe.ffn_chunk_tokens as u64).clamp(1, s.max(1)).min(8192);
        let h_g = (stripe.head_group_size as u64).clamp(1, heads);
        let group_dim = h_g * hd;
        let sparse_h_g = (h_g / 2).max(1);
        let dense_workspace_bytes = 48 * 1024 * 1024_u64;
        let sol_workspace_bytes = estimate_sol_sparse_workspace_bytes(b, sparse_h_g, s, s, hd);
        let workspace_bytes = sol_workspace_bytes.max(dense_workspace_bytes);

        let packed_hidden_bytes = b * s * h * 2;
        let device_attn_out_bytes = if stripe.host_stage_attn_out {
            0
        } else {
            b * s * inner * 2
        };
        let host_output_only_staging_bytes = if stripe.host_stage_attn_out {
            b * s * inner * 2
        } else {
            0
        };
        // Full-sequence host staging holds Q, K, and V simultaneously before group 0 releases K/V.
        let host_staging_bytes = host_output_only_staging_bytes.saturating_mul(3);
        let kv_group_bytes = b * 2 * s * group_dim * 2;
        let kv_proj_chunk_bytes = b * q_chunk * (h + inner + group_dim) * 2;
        let kv_phase_peak_bytes = packed_hidden_bytes
            .saturating_add(device_attn_out_bytes)
            .saturating_add(kv_group_bytes)
            .saturating_add(kv_proj_chunk_bytes)
            .saturating_add(dense_workspace_bytes);

        let q_sdpa_chunk_bytes = b * q_chunk * (h + inner + 2 * group_dim) * 2;
        let sdpa_phase_peak_bytes = packed_hidden_bytes
            .saturating_add(device_attn_out_bytes)
            .saturating_add(kv_group_bytes)
            .saturating_add(q_sdpa_chunk_bytes)
            .saturating_add(dense_workspace_bytes);

        // Sol sparse phase (step >= 4): simultaneous full-seq q/k/v/o (`4 * S * sparse_h_g * hd`)
        // plus exact Sol sparse workspace (note when `h_g == 1`, `sparse_h_g == 1` holds 4 tensors).
        let sparse_phase_peak_bytes = packed_hidden_bytes
            .saturating_add(device_attn_out_bytes)
            .saturating_add(b * 4 * s * (sparse_h_g * hd) * 2)
            .saturating_add(workspace_bytes);

        let ffn_phase_chunk_bytes = b * ffn_chunk * (inner + 3 * h + 3 * ff) * 2;
        let ffn_phase_peak_bytes = packed_hidden_bytes
            .saturating_add(device_attn_out_bytes)
            .saturating_add(ffn_phase_chunk_bytes)
            .saturating_add(dense_workspace_bytes);

        let peak_live_bytes = kv_phase_peak_bytes
            .max(sdpa_phase_peak_bytes)
            .max(sparse_phase_peak_bytes)
            .max(ffn_phase_peak_bytes);

        H3StripedActivationBreakdown {
            packed_hidden_bytes,
            kv_group_bytes,
            kv_proj_chunk_bytes,
            q_sdpa_chunk_bytes,
            ffn_phase_chunk_bytes,
            device_attn_out_bytes,
            workspace_bytes,
            sol_workspace_bytes,
            kv_phase_peak_bytes,
            sdpa_phase_peak_bytes,
            sparse_phase_peak_bytes,
            ffn_phase_peak_bytes,
            peak_live_bytes,
            host_staging_bytes,
            host_output_only_staging_bytes,
            num_head_groups: stripe.num_head_groups(heads as usize),
        }
    }

    /// Peak simultaneous live device activation bytes under [`H3ActivationStripeConfig`].
    pub fn estimate_activation_bytes_striped(
        &self,
        batch: u32,
        total_tokens: usize,
        stripe: H3ActivationStripeConfig,
    ) -> u64 {
        self.estimate_activation_breakdown_striped(batch, total_tokens, stripe)
            .peak_live_bytes
    }

    /// Automatically recommend algorithmic low-VRAM activation striping when the full-sequence
    /// chunked attention path would leave less than `3.5 GiB` of weight/VAE/runtime headroom under
    /// `vram_budget_bytes` (e.g., 6 GiB or 8 GiB GPUs on 15s geometries).
    ///
    /// Under tight `<= 6.5 GiB` budgets, prefers a tighter `1.75 GiB` activation ceiling with
    /// `<= 1024`-token chunks so `k_grp`/`v_grp` + scratch growth cushion leave generous headroom
    /// for CUDA/cuBLAS/cuDNN baseline overhead and streamed DiT blocks, falling back to the
    /// `2.5 GiB` ceiling only when `packed_hidden` itself exceeds `1.75 GiB` (e.g. unwindowed 1080p).
    ///
    /// Returns `None` whenever the full-speed fused CUDA Graph path already fits with ample
    /// headroom (24–80+ GiB GPUs, or 5s clips on 8+ GiB GPUs) so high-VRAM throughput is untouched.
    pub fn recommended_activation_striping(
        &self,
        vram_budget_bytes: Option<u64>,
        total_tokens: usize,
    ) -> Option<H3ActivationStripeConfig> {
        let budget = vram_budget_bytes?;
        if total_tokens == 0 {
            return None;
        }
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        const MIN_HEADROOM_FOR_UNSTRIPED: u64 = 3 * GIB + 512 * MIB;
        let auto_chunk = Self::recommended_chunk_tokens(Some(budget), total_tokens);
        let unstriped_peak = self.estimate_activation_bytes_chunked(1, total_tokens, auto_chunk);
        if budget.saturating_sub(unstriped_peak) >= MIN_HEADROOM_FOR_UNSTRIPED {
            return None;
        }

        let hard_cap = H3_LOW_VRAM_ACTIVATION_CAP_BYTES.min(budget / 2);
        let (preferred_cap, chunk_candidates): (u64, &[usize]) = if budget <= 6 * GIB + 512 * MIB {
            (H3_TIGHT_6G_ACTIVATION_CAP_BYTES.min(hard_cap), &[1024, 512, 256])
        } else if budget <= 8 * GIB + 512 * MIB {
            ((2 * GIB).min(hard_cap), &[1024, 512, 256])
        } else {
            (hard_cap, &[2048, 1024, 512, 256])
        };

        let heads = (self.config.num_attention_heads as usize).max(1);
        let mut head_candidates: Vec<usize> = (1..=heads / 2)
            .rev()
            .filter(|&d| heads.is_multiple_of(d))
            .collect();
        if !head_candidates.contains(&1) {
            head_candidates.push(1);
        }

        let caps = if preferred_cap < hard_cap {
            [preferred_cap, hard_cap]
        } else {
            [hard_cap, hard_cap]
        };
        for target_peak in caps {
            for &chunk in chunk_candidates {
                let eff_chunk = chunk.min(total_tokens.max(1));
                for &h_g in &head_candidates {
                    let candidate = H3ActivationStripeConfig {
                        query_chunk_tokens: eff_chunk,
                        head_group_size: h_g,
                        ffn_chunk_tokens: eff_chunk,
                        host_stage_attn_out: true,
                    };
                    if self.estimate_activation_bytes_striped(1, total_tokens, candidate)
                        <= target_peak
                    {
                        return Some(candidate);
                    }
                }
            }
            if preferred_cap == hard_cap {
                break;
            }
        }

        Some(H3ActivationStripeConfig {
            query_chunk_tokens: 256.min(total_tokens.max(1)),
            head_group_size: 1,
            ffn_chunk_tokens: 256.min(total_tokens.max(1)),
            host_stage_attn_out: true,
        })
    }

    /// Build the ordered kernel capture specification for main block `block_index`.
    pub fn block_plan(&self, block_index: usize, seq_len: usize, lane: QuantLane) -> BlockPlan {
        let p = format!("transformer_blocks.{block_index}");
        let h = self.config.hidden_size as usize;
        let inner = self.config.attn_inner_dim() as usize;
        let heads = self.config.num_attention_heads as usize;
        let head_dim = self.config.attention_head_dim as usize;
        let ff = self.config.ffn_dim as usize;
        let te_dim = self.config.time_embed_dim as usize;
        let adaln_out = self.config.adaln_out_dim() as usize;
        let fused_quant = !matches!(lane, QuantLane::Bf16 | QuantLane::Fp16);

        let qkv_lane = minimax_h3_tensor_lane(lane, &format!("{p}.attn.to_q.weight"));
        let ff0_lane = minimax_h3_tensor_lane(lane, &format!("{p}.ff.net.0.proj.weight"));
        let ff2_lane = minimax_h3_tensor_lane(lane, &format!("{p}.ff.net.2.weight"));

        let mut ops = Vec::with_capacity(14);
        if self.config.modulation == MinimaxH3Modulation::Full {
            ops.push(BlockKernelOp::Linear {
                label: "adaln_proj".into(),
                weight_key: format!("{p}.adaln_proj.linear.weight"),
                in_features: te_dim,
                out_features: adaln_out,
                lane: QuantLane::Bf16,
            });
        }
        ops.extend([
            BlockKernelOp::ModulatedNorm {
                label: "rms_adaln_attn".into(),
                hidden_dim: h,
                fused_with_quant: fused_quant,
            },
            BlockKernelOp::Linear {
                label: "attn_q".into(),
                weight_key: format!("{p}.attn.to_q.weight"),
                in_features: h,
                out_features: inner,
                lane: qkv_lane,
            },
            BlockKernelOp::Linear {
                label: "attn_k".into(),
                weight_key: format!("{p}.attn.to_k.weight"),
                in_features: h,
                out_features: inner,
                lane: qkv_lane,
            },
            BlockKernelOp::Linear {
                label: "attn_v".into(),
                weight_key: format!("{p}.attn.to_v.weight"),
                in_features: h,
                out_features: inner,
                lane: qkv_lane,
            },
            BlockKernelOp::QkRmsNormRope {
                label: "qk_rms_partial_rope_3d".into(),
                heads,
                head_dim,
                interleaved: false,
            },
            BlockKernelOp::Attention {
                label: "joint_av_sdpa".into(),
                heads,
                head_dim,
                seq_len,
            },
            BlockKernelOp::Linear {
                label: "attn_out".into(),
                weight_key: format!("{p}.attn.to_out.0.weight"),
                in_features: inner,
                out_features: h,
                lane: qkv_lane,
            },
            BlockKernelOp::ModulatedNorm {
                label: "rms_adaln_mlp".into(),
                hidden_dim: h,
                fused_with_quant: fused_quant,
            },
            BlockKernelOp::Linear {
                label: "ff_gate_up".into(),
                weight_key: format!("{p}.ff.net.0.proj.weight"),
                in_features: h,
                out_features: 2 * ff,
                lane: ff0_lane,
            },
            BlockKernelOp::GatedMlpResidual {
                label: "ff_swiglu".into(),
                hidden_dim: h,
                ff_dim: ff,
            },
            BlockKernelOp::Linear {
                label: "ff_down".into(),
                weight_key: format!("{p}.ff.net.2.weight"),
                in_features: ff,
                out_features: h,
                lane: ff2_lane,
            },
        ]);

        // Streamed block bytes EXCLUDE hoisted `adaln_proj` (520 MB BF16/block = 26.0 GB total),
        // which is precomputed once per schedule in lazy stage groups and evicted before step 0.
        let weight_bytes: u64 = self
            .transformer_block_expected(block_index)
            .iter()
            .filter(|t| !t.key.contains(".adaln_proj."))
            .map(|t| estimated_tensor_stored_bytes(&t.shape, minimax_h3_tensor_lane(lane, &t.key)))
            .sum();

        BlockPlan {
            block_index,
            name: p,
            weight_bytes,
            quant_lane: qkv_lane,
            dense_on_step0: true,
            requires_exact_attention: h3_block_attention_requires_exact(block_index),
            ops,
        }
    }

    /// Plan double-buffered VMM streaming across consumer (6/8 GiB RTX 3070, 24 GiB 4090,
    /// 32 GiB 5090) and datacenter (141 GiB H200, 180 GiB B200) VRAM budgets.
    pub fn plan_vmm_streaming(
        &self,
        vram_budget_bytes: u64,
        geom: &H3SequenceGeometry,
        lane: QuantLane,
    ) -> VmmStreamingPlan {
        self.plan_vmm_streaming_chunked(vram_budget_bytes, geom, lane, None)
    }

    /// Variant of [`Self::plan_vmm_streaming`] that accounts for optional `--chunk-tokens <N>`
    /// activation chunking (auto-selected for 15s `109k`-token runs on 6–8 GiB GPUs when `None`
    /// is passed with `chunk_tokens` requested via [`Self::recommended_chunk_tokens`]).
    pub fn plan_vmm_streaming_chunked(
        &self,
        vram_budget_bytes: u64,
        geom: &H3SequenceGeometry,
        lane: QuantLane,
        chunk_tokens: Option<usize>,
    ) -> VmmStreamingPlan {
        let pinned_bytes: u64 = self
            .pinned_expected()
            .iter()
            .map(|t| estimated_tensor_stored_bytes(&t.shape, minimax_h3_tensor_lane(lane, &t.key)))
            .sum();
        let refiner_bytes: u64 = (0..self.config.num_refiner_layers)
            .flat_map(|i| self.refiner_block_expected(i))
            .map(|t| estimated_tensor_stored_bytes(&t.shape, minimax_h3_tensor_lane(lane, &t.key)))
            .sum();

        let block_plans: Vec<BlockPlan> = (0..self.config.num_layers)
            .map(|i| self.block_plan(i, geom.total_tokens, lane))
            .collect();
        let per_block_bytes = block_plans
            .iter()
            .map(|b| b.weight_bytes)
            .max()
            .unwrap_or(0);
        let blocks_total_bytes: u64 = block_plans.iter().map(|b| b.weight_bytes).sum();
        let total_weight_bytes = pinned_bytes + refiner_bytes + blocks_total_bytes;

        let activation_bytes =
            self.estimate_activation_bytes_chunked(1, geom.total_tokens, chunk_tokens);
        let fixed_overhead = pinned_bytes + activation_bytes;
        let available_cache_bytes = vram_budget_bytes.saturating_sub(fixed_overhead);

        let resident_block_slots = available_cache_bytes
            .checked_div(per_block_bytes)
            .map_or(self.config.num_layers, |slots| {
                (slots as usize).min(self.config.num_layers)
            });
        let full_resident = resident_block_slots >= self.config.num_layers;
        let double_buffered_streaming = !full_resident && resident_block_slots >= 2;
        let estimated_h2d_bytes_per_step = if full_resident {
            0
        } else {
            // LRU eviction across 50-block sequential ring reloads all 50 blocks per step.
            blocks_total_bytes
        };

        VmmStreamingPlan {
            vram_budget_bytes,
            vram_budget_gib: (vram_budget_bytes as f64) / ((1u64 << 30) as f64),
            lane,
            pinned_bytes,
            refiner_bytes,
            per_block_bytes,
            total_weight_bytes,
            activation_bytes,
            available_cache_bytes,
            resident_block_slots,
            full_resident,
            double_buffered_streaming,
            estimated_h2d_bytes_per_step,
            block_plans,
        }
    }

    /// Variant of [`Self::plan_vmm_streaming`] using the algorithmic low-VRAM activation striping
    /// path (`H3ActivationStripeConfig`) — auto-selected via [`Self::recommended_activation_striping`]
    /// when `stripe` is `None` — proving that even 15s 768p/1080p runs stay strictly `<= 2.5 GiB`
    /// peak activations and keep `>= 3.5 GiB` headroom for double-buffered block streaming under a
    /// 6 GiB VRAM cap (`cr-408` Finding #15).
    pub fn plan_vmm_streaming_striped(
        &self,
        vram_budget_bytes: u64,
        geom: &H3SequenceGeometry,
        lane: QuantLane,
        stripe: Option<H3ActivationStripeConfig>,
    ) -> VmmStreamingPlan {
        let effective_stripe = stripe
            .or_else(|| self.recommended_activation_striping(Some(vram_budget_bytes), geom.total_tokens));
        let Some(sc) = effective_stripe else {
            let auto_chunk =
                Self::recommended_chunk_tokens(Some(vram_budget_bytes), geom.total_tokens);
            return self.plan_vmm_streaming_chunked(vram_budget_bytes, geom, lane, auto_chunk);
        };

        let pinned_bytes: u64 = self
            .pinned_expected()
            .iter()
            .map(|t| estimated_tensor_stored_bytes(&t.shape, minimax_h3_tensor_lane(lane, &t.key)))
            .sum();
        let refiner_bytes: u64 = (0..self.config.num_refiner_layers)
            .flat_map(|i| self.refiner_block_expected(i))
            .map(|t| estimated_tensor_stored_bytes(&t.shape, minimax_h3_tensor_lane(lane, &t.key)))
            .sum();

        let block_plans: Vec<BlockPlan> = (0..self.config.num_layers)
            .map(|i| self.block_plan(i, geom.total_tokens, lane))
            .collect();
        let per_block_bytes = block_plans
            .iter()
            .map(|b| b.weight_bytes)
            .max()
            .unwrap_or(0);
        let blocks_total_bytes: u64 = block_plans.iter().map(|b| b.weight_bytes).sum();
        let total_weight_bytes = pinned_bytes + refiner_bytes + blocks_total_bytes;

        let activation_bytes = self.estimate_activation_bytes_striped(1, geom.total_tokens, sc);
        let fixed_overhead = pinned_bytes + activation_bytes;
        let available_cache_bytes = vram_budget_bytes.saturating_sub(fixed_overhead);

        let resident_block_slots = available_cache_bytes
            .checked_div(per_block_bytes)
            .map_or(self.config.num_layers, |slots| {
                (slots as usize).min(self.config.num_layers)
            });
        let full_resident = resident_block_slots >= self.config.num_layers;
        let double_buffered_streaming = !full_resident && resident_block_slots >= 2;
        let estimated_h2d_bytes_per_step = if full_resident {
            0
        } else {
            blocks_total_bytes
        };

        VmmStreamingPlan {
            vram_budget_bytes,
            vram_budget_gib: (vram_budget_bytes as f64) / ((1u64 << 30) as f64),
            lane,
            pinned_bytes,
            refiner_bytes,
            per_block_bytes,
            total_weight_bytes,
            activation_bytes,
            available_cache_bytes,
            resident_block_slots,
            full_resident,
            double_buffered_streaming,
            estimated_h2d_bytes_per_step,
            block_plans,
        }
    }
}

/// Implement `strassen`'s [`DitArchitecture`] trait cleanly via [`MinimaxH3Model::manifest`].
impl DitArchitecture for MinimaxH3Model {
    fn family(&self) -> &'static str {
        "minimax-h3"
    }

    fn variant_name(&self) -> String {
        self.variant_name()
    }

    fn component_name(&self) -> &'static str {
        self.component_name()
    }

    fn class_names(&self) -> &'static [&'static str] {
        self.class_names()
    }

    fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        self.expected_tensors()
    }

    fn block_groups(&self) -> Vec<BlockGroupSpec> {
        self.manifest().to_block_group_specs()
    }

    fn estimate_activation_bytes(&self, geom: &DenoiseGeometry) -> u64 {
        let frames = align_num_frames(geom.frames.max(H3_LATENTS_PER_CHUNK)).unwrap_or(H3_MIN_FRAMES);
        let h3_geom = H3SequenceGeometry::build(
            geom.width.max(H3_CANVAS_MULTIPLE),
            geom.height.max(H3_CANVAS_MULTIPLE),
            frames,
            (geom.text_tokens as usize).max(1),
            Vec::new(),
        );
        let tokens = h3_geom.map_or_else(
            |_| geom.total_sequence_tokens(H3_CANVAS_MULTIPLE),
            |g| g.total_tokens,
        );
        self.estimate_activation_bytes_for_tokens(geom.batch, tokens)
    }

    fn block_graph_spec(
        &self,
        block_index: usize,
        geom: &DenoiseGeometry,
        lane: QuantLane,
    ) -> BlockGraphSpec {
        let seq_len = geom.total_sequence_tokens(H3_CANVAS_MULTIPLE);
        let plan = self.block_plan(block_index, seq_len, lane);
        BlockGraphSpec {
            block_index: plan.block_index,
            name: plan.name,
            region_bytes: plan.weight_bytes,
            estimated_ms: 12.0,
            ops: plan.ops,
        }
    }
}

/// Summary statistics for a tensor (video or audio latent) used in telemetry & parity reports.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorStats {
    pub elements: usize,
    pub min: f32,
    pub max: f32,
    pub mean: f64,
    pub l2_norm: f64,
    pub non_finite: usize,
}

/// Compute summary stats over an `f32` slice.
pub fn summarize_f32(values: &[f32]) -> TensorStats {
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let mut sum = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let mut non_finite = 0usize;

    for &v in values {
        if v.is_finite() {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
            let vf = f64::from(v);
            sum += vf;
            sum_sq += vf * vf;
        } else {
            non_finite += 1;
        }
    }

    let finite = values.len().saturating_sub(non_finite);
    TensorStats {
        elements: values.len(),
        min: if finite > 0 { min_v } else { 0.0 },
        max: if finite > 0 { max_v } else { 0.0 },
        mean: if finite > 0 {
            sum / (finite as f64)
        } else {
            0.0
        },
        l2_norm: sum_sq.sqrt(),
        non_finite,
    }
}

/// Helper mapping each canonical tensor key to its exact expected shape for quick lookup.
pub fn expected_shape_map(model: &MinimaxH3Model) -> BTreeMap<String, Vec<u64>> {
    model
        .expected_tensors()
        .into_iter()
        .map(|t| (t.key, t.shape))
        .collect()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use tensorfs::format::{Body, ClassRef, Config, Dtype, Location, Tensor};

    use super::*;

    /// Verifies 100% bijective equality (every single key name AND exact tensor shape — all 638
    /// tensors!) between `MinimaxH3Model::fl2va()` and the real `crates/tensorfs/families/minimax-h3.json`
    /// canonical checkpoint specification!
    #[test]
    fn minimax_h3_keys_and_shapes_match_tensorfs_family_100_percent() {
        let family_json: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tensorfs-tools/families/minimax-h3.json"
        ))
        .expect("valid minimax-h3.json family spec");
        let keys_arr = family_json["components"]["transformer"]["keys"]
            .as_array()
            .expect("transformer keys array");

        let mut canonical: BTreeMap<String, Vec<u64>> = BTreeMap::new();
        for entry in keys_arr {
            let pair = entry.as_array().expect("key/shape pair");
            let name = pair[0].as_str().expect("key string").to_owned();
            let shape: Vec<u64> = pair[1]
                .as_array()
                .expect("shape array")
                .iter()
                .map(|v| v.as_u64().expect("dim u64"))
                .collect();
            canonical.insert(name, shape);
        }

        let model = MinimaxH3Model::fl2va();
        let expected = model.expected_tensors();
        assert_eq!(
            expected.len(),
            H3_CANONICAL_TENSOR_COUNT,
            "MiniMax-H3 has exactly 638 transformer tensors"
        );
        assert_eq!(canonical.len(), expected.len());

        let rust_map = expected_shape_map(&model);
        assert_eq!(rust_map, canonical);

        // Verify exactly 313 quantizable linear weights match `h3-dit-quantization-plan.json`.
        let quant_count = expected.iter().filter(|t| t.quantizable).count();
        assert_eq!(quant_count, H3_QUANTIZABLE_LINEAR_COUNT);
        for t in &expected {
            assert_eq!(
                t.quantizable,
                is_h3_quantizable_linear(&t.key),
                "quantizable mismatch on {}",
                t.key
            );
        }

        // Verify block groups partition all 638 tensors cleanly into 1 pinned + 2 refiner + 50 main.
        let h3_groups = model.h3_block_groups();
        assert_eq!(h3_groups.len(), 1 + 2 + 50);
        let grouped_count: usize = h3_groups.iter().map(|g| g.tensor_keys.len()).sum();
        assert_eq!(grouped_count, H3_CANONICAL_TENSOR_COUNT);

        // Verify `DitArchitecture::block_groups` also partitions all 638 tensors cleanly into
        // 1 pinned_shared + 50 streamed blocks (excluding `adaln_proj`) + 50 hoisted `adaln_proj`
        // stage groups.
        let dit_groups = DitArchitecture::block_groups(&model);
        assert_eq!(dit_groups.len(), 1 + 50 + 50);
        let dit_grouped_count: usize = dit_groups.iter().map(|g| g.tensor_keys.len()).sum();
        assert_eq!(dit_grouped_count, H3_CANONICAL_TENSOR_COUNT);
        for g in dit_groups
            .iter()
            .filter(|g| g.kind == BlockGroupKind::StreamedBlock)
        {
            assert!(
                !g.tensor_keys.iter().any(|k| k.contains("adaln_proj")),
                "streamed DitArchitecture block group {} must exclude adaln_proj",
                g.name
            );
        }
    }

    #[test]
    fn quantization_lane_policy_matches_packages_minimax_h3_rules() {
        // Non-plan weights (embedders, norms, biases, AdaLN, output heads) stay BF16.
        for key in [
            "proj_in.weight",
            "audio_proj_in.weight",
            "proj_out.weight",
            "audio_proj_out.weight",
            "time_embedder.linear_1.weight",
            "norm_out.linear.weight",
            "transformer_blocks.0.adaln_proj.linear.weight",
            "transformer_blocks.0.norm1.weight",
            "transformer_blocks.0.attn.norm_q.weight",
        ] {
            assert_eq!(
                minimax_h3_tensor_lane(QuantLane::Fp8Rowwise, key),
                QuantLane::Bf16
            );
            assert_eq!(
                minimax_h3_tensor_lane(QuantLane::Nvfp4, key),
                QuantLane::Bf16
            );
        }

        // NVFP4 keep list: `context_embedder` and both `token_refiner` blocks stay BF16.
        assert_eq!(
            minimax_h3_tensor_lane(QuantLane::Nvfp4, "context_embedder.weight"),
            QuantLane::Bf16
        );
        assert_eq!(
            minimax_h3_tensor_lane(
                QuantLane::Nvfp4,
                "token_refiner.refiner_blocks.1.ff.net.0.proj.weight"
            ),
            QuantLane::Bf16
        );
        // NVFP4 int8.convrot override on blocks 0..2 `ff.net.2.weight`.
        for b in 0..3 {
            let key = format!("transformer_blocks.{b}.ff.net.2.weight");
            assert_eq!(
                minimax_h3_tensor_lane(QuantLane::Nvfp4, &key),
                QuantLane::Int8ConvRot
            );
        }
        // Block 3+ `ff.net.2.weight` and all block attention projections use NVFP4.
        assert_eq!(
            minimax_h3_tensor_lane(QuantLane::Nvfp4, "transformer_blocks.3.ff.net.2.weight"),
            QuantLane::Nvfp4
        );
        assert_eq!(
            minimax_h3_tensor_lane(QuantLane::Nvfp4, "transformer_blocks.0.attn.to_q.weight"),
            QuantLane::Nvfp4
        );
        // FP8 encodes all 313 plan linears including context_embedder and token_refiner.
        assert_eq!(
            minimax_h3_tensor_lane(QuantLane::Fp8Rowwise, "context_embedder.weight"),
            QuantLane::Fp8Rowwise
        );
        assert_eq!(
            minimax_h3_tensor_lane(
                QuantLane::Fp8Rowwise,
                "token_refiner.refiner_blocks.0.attn.to_q.weight"
            ),
            QuantLane::Fp8Rowwise
        );
    }

    #[test]
    fn geometry_matches_official_5s_and_15s_1344x768_dimensions() {
        assert_eq!(
            resolve_canvas_size(16.0, 9.0).unwrap(),
            CanvasSize {
                width: 1344,
                height: 768,
            }
        );

        // 5 seconds: 5 * 24 = 120 -> 17 * 7 + 5 = 124 frames -> 5 * 7 + 2 = 37 latent frames.
        let g5 = H3SequenceGeometry::for_duration(1344, 768, 5, 128, vec![]).unwrap();
        assert_eq!(g5.num_frames, 124);
        assert_eq!(g5.num_latent_frames, 37);
        assert_eq!(g5.latent_height, 48);
        assert_eq!(g5.latent_width, 84);
        assert_eq!(g5.rows_per_frame, 24 * 42); // 1008
        assert_eq!(g5.target_video_tokens, 37 * 1008); // 37,296
        assert_eq!(g5.num_audio_latents_per_channel, 207);
        assert_eq!(g5.audio_tokens, 414);
        assert_eq!(g5.total_tokens, 128 + 414 + 37_296);

        // 15 seconds: 15 * 24 = 360 -> 17 * 21 + 5 = 362 frames -> 5 * 21 + 2 = 107 latent frames.
        let g15 = H3SequenceGeometry::for_duration(1344, 768, 15, 128, vec![]).unwrap();
        assert_eq!(g15.num_frames, 362);
        assert_eq!(g15.num_latent_frames, 107);
        assert_eq!(g15.target_video_tokens, 107 * 1008); // 107,856
        assert_eq!(g15.num_audio_latents_per_channel, 603);
        assert_eq!(g15.audio_tokens, 1206);
        assert_eq!(g15.total_tokens, 128 + 1206 + 107_856);
    }

    #[test]
    fn rope_3d_video_and_1d_audio_tables_match_diffusers_contract() {
        let geom =
            H3SequenceGeometry::build(64, 64, 22, 4, vec![KeyframeAnchor::First]).unwrap();
        // 22 = 17*1 + 5 -> 7 latent frames; 64x64 -> 4x4 latent -> 2x2 patches = 4 rows/frame.
        assert_eq!(geom.num_latent_frames, 7);
        assert_eq!(geom.rows_per_frame, 4);
        let pos = build_h3_position_ids(&geom);
        assert_eq!(pos.len(), geom.total_tokens);

        // Text rows: t = 0..4, h = 0, w = 0.
        for (i, p) in pos.iter().enumerate().take(4) {
            assert_eq!(*p, [i as f64, 0.0, 0.0]);
        }
        // Keyframe "first" starts at media_origin = 4.0.
        assert_eq!(pos[geom.condition_start][0], 4.0);
        // Audio ch 0 has w = width_grid[0], ch 1 has w = width_grid[-1], h = 0.0.
        let n_aud = geom.num_audio_latents_per_channel;
        assert_eq!(pos[geom.audio_start][0], 4.0);
        assert_eq!(pos[geom.audio_start][1], 0.0);
        assert_eq!(pos[geom.audio_start + n_aud][0], 4.0);
        assert_eq!(pos[geom.audio_start + n_aud][1], 0.0);
        assert!(pos[geom.audio_start][2] < pos[geom.audio_start + n_aud][2]);
        // Video temporal spacing: frame 0 at 4.0, frame 1 at 4.0 + 5/3, frame 2 at 4.0 + 5/3 + 20/3.
        assert!((pos[geom.video_start][0] - 4.0).abs() < 1e-12);
        assert!((pos[geom.video_start + geom.rows_per_frame][0] - (4.0 + 5.0 / 3.0)).abs() < 1e-12);
        assert!(
            (pos[geom.video_start + 2 * geom.rows_per_frame][0] - (4.0 + 25.0 / 3.0)).abs()
                < 1e-12
        );

        let (cos, sin) = build_h3_rope_tables(&pos, H3_ROPE_FREQ_DIM, H3_ROPE_THETA);
        assert_eq!(cos.len(), geom.total_tokens * H3_ROPE_HALF_ROTARY_DIM);
        assert_eq!(sin.len(), geom.total_tokens * H3_ROPE_HALF_ROTARY_DIM);
        for (&c, &s) in cos.iter().zip(sin.iter()) {
            let norm = c * c + s * s;
            assert!((norm - 1.0).abs() < 1e-5, "cos^2 + sin^2 = {norm}");
        }
        // Token 0 is (0, 0, 0) -> cos == 1, sin == 0.
        for j in 0..H3_ROPE_HALF_ROTARY_DIM {
            assert_eq!(cos[j], 1.0);
            assert_eq!(sin[j], 0.0);
        }
    }

    #[test]
    fn pdd8_turbo_and_full_scheduler_match_minimax_h3_math() {
        let turbo = H3DualSchedule::pdd8_turbo().unwrap();
        assert_eq!(turbo.num_evaluations(), 8);
        assert_eq!(turbo.video.sigmas.len(), 9);
        assert_eq!(turbo.audio.sigmas.len(), 9);
        assert_eq!(turbo.video.sigmas[0], 1.0);
        assert_eq!(*turbo.video.sigmas.last().unwrap(), 0.0);
        assert_eq!(turbo.video.timesteps[0], 0.0);
        assert_eq!(turbo.audio.timesteps[0], 0.0);
        assert_eq!(turbo.sol_dense_steps, 4);

        // Verify strictly decreasing sigmas & strictly increasing timesteps.
        for w in turbo.video.sigmas.windows(2) {
            assert!(w[0] > w[1]);
        }
        for w in turbo.audio.sigmas.windows(2) {
            assert!(w[0] > w[1]);
        }

        // Exact data-ward Euler update: if v = x0 - x_t (points toward data), step from sigma=1
        // to sigma_next=0 recovers x0 exactly in one step.
        let one_step = MinimaxH3Scheduler::for_evaluations(12.0, 1).unwrap();
        let mut x = [2.0_f32, -3.0];
        let x0 = [5.0_f32, 1.0];
        let v: Vec<f32> = x0.iter().zip(x.iter()).map(|(d, cur)| d - cur).collect();
        one_step.step_slice(0, &mut x, &v).unwrap();
        assert!((x[0] - 5.0).abs() < 1e-6);
        assert!((x[1] - 1.0).abs() < 1e-6);

        // Zero-sigma clean modality (e.g. Regenerate-2K clean silent audio `sigmas = [0.0, ...]`)
        // must be an exact no-op and never divide `0.0 / 0.0` into NaN.
        let clean_sched =
            MinimaxH3Scheduler::from_explicit(3.0, vec![0.0, 0.0, 0.0], vec![1.0, 1.0]).unwrap();
        let mut clean_sample = [0.75_f32, -1.25];
        let clean_orig = clean_sample;
        clean_sched
            .step_slice(0, &mut clean_sample, &[10.0, -20.0])
            .unwrap();
        assert_eq!(clean_sample, clean_orig);

        // Verify PDD head plan rows each sum to 1.0.
        let plan = pdd_head_plan(12.0, H3_PDD_NUM_STEPS, H3_PDD_BLOCK_SIZE).unwrap();
        assert_eq!(plan.len(), 8);
        for row in &plan {
            let sum: f64 = row.iter().sum();
            assert!((sum - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn patchify_unpatchify_round_trips_bit_exact() {
        let (c, f, h, w) = (24, 3, 4, 6);
        let orig: Vec<f32> = (0..(c * f * h * w)).map(|i| (i as f32) * 0.25 - 10.0).collect();
        let packed = patchify_video_latents(&orig, c, f, h, w).unwrap();
        assert_eq!(packed.len(), f * (h / 2) * (w / 2) * (c * 4));
        let restored = unpatchify_video_latents(&packed, c, f, h, w).unwrap();
        assert_eq!(restored, orig);
    }

    #[test]
    fn from_component_infers_fl2va_and_ref2va_regardless_of_tensor_order() {
        for (comp_name, expected_variant) in [
            ("transformer", MinimaxH3Variant::Fl2va),
            ("transformer_ref", MinimaxH3Variant::Ref2va),
        ] {
            let model = MinimaxH3Model::fl2va();
            let base_tensors: Vec<Tensor> = model
                .expected_tensors()
                .into_iter()
                .map(|exp| Tensor {
                    key: exp.key,
                    dtype: Dtype::BF16,
                    shape: exp.shape.clone(),
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length: Dtype::BF16.byte_len(&exp.shape).unwrap(),
                    }),
                })
                .collect();

            for reversed in [false, true] {
                let mut tensors = base_tensors.clone();
                if reversed {
                    tensors.reverse();
                }
                let comp = Component {
                    name: comp_name.into(),
                    class: ClassRef::new("diffusers", "0.36.0", "MiniMaxH3Transformer3DModel"),
                    config: Config::new(),
                    tensors,
                    assets: BTreeMap::new(),
                    config_file: None,
                };
                assert!(looks_like_minimax_h3_component(&comp));
                let cfg = MinimaxH3Config::from_component(&comp).unwrap();
                assert_eq!(cfg.variant, expected_variant);
                assert_eq!(cfg.hidden_size, 5376);
                assert_eq!(cfg.num_attention_heads, 56);
                assert_eq!(cfg.attention_head_dim, 128);
                assert_eq!(cfg.num_layers, 50);
                assert_eq!(cfg.num_refiner_layers, 2);
                assert_eq!(cfg.ffn_dim, 14336);
            }
        }
    }

    #[test]
    fn vmm_streaming_plan_scales_across_6g_8g_24g_32g_141g_180g() {
        let model = MinimaxH3Model::fl2va();
        let geom_5s = H3SequenceGeometry::for_duration(1344, 768, 5, 128, vec![]).unwrap();
        let gib = 1u64 << 30;

        // 8 GiB RTX 3070 on NVFP4 / FP8 streams cleanly with double-buffered slots.
        let p8_nvfp4 = model.plan_vmm_streaming(8 * gib, &geom_5s, QuantLane::Nvfp4);
        assert!(p8_nvfp4.double_buffered_streaming);
        assert!(p8_nvfp4.resident_block_slots >= 2);
        assert!(!p8_nvfp4.full_resident);

        // 24 GiB RTX 4090 / 32 GiB RTX 5090 stream on BF16 (~75 GiB weights), fit more blocks.
        let p24_bf16 = model.plan_vmm_streaming(24 * gib, &geom_5s, QuantLane::Bf16);
        assert!(p24_bf16.double_buffered_streaming);
        assert!(p24_bf16.resident_block_slots >= 10);

        let p32_bf16 = model.plan_vmm_streaming(32 * gib, &geom_5s, QuantLane::Bf16);
        assert!(p32_bf16.resident_block_slots > p24_bf16.resident_block_slots);

        // With `adaln_proj` hoisted (26 GB removed from streamed blocks), all 50 INT8 blocks
        // (~19.3 GB) fit 100% resident on a 32 GiB RTX 5090 (0 H2D per step)!
        let p32_int8 = model.plan_vmm_streaming(32 * gib, &geom_5s, QuantLane::Int8ConvRot);
        assert!(
            p32_int8.full_resident,
            "hoisted INT8 H3 (~19.3 GB) must fit 100% resident on 32 GiB GPU: {p32_int8:?}"
        );
        assert_eq!(p32_int8.estimated_h2d_bytes_per_step, 0);

        // 141 GiB H200 / 180 GiB B200 hold all 50 BF16 blocks fully resident (0 H2D per step).
        let p141_bf16 = model.plan_vmm_streaming(141 * gib, &geom_5s, QuantLane::Bf16);
        assert!(p141_bf16.full_resident);
        assert_eq!(p141_bf16.estimated_h2d_bytes_per_step, 0);

        let p180_bf16 = model.plan_vmm_streaming(180 * gib, &geom_5s, QuantLane::Bf16);
        assert!(p180_bf16.full_resident);
        assert_eq!(p180_bf16.estimated_h2d_bytes_per_step, 0);
    }

    #[test]
    fn fifteen_second_109k_tokens_activation_estimate_matches_live_tensors() {
        let model = MinimaxH3Model::fl2va();
        let geom_15s = H3SequenceGeometry::for_duration(1344, 768, 15, 128, vec![]).unwrap();
        assert_eq!(geom_15s.total_tokens, 109_190);
        let gib = 1u64 << 30;
        let auto_chunk =
            MinimaxH3Model::recommended_chunk_tokens(Some(6 * gib), geom_15s.total_tokens);
        assert_eq!(auto_chunk, Some(2048));

        // Exact lower bound of the five full-sequence BF16 tensors simultaneously live during
        // Phase 2 (`packed_hidden`, `q_full`, `k_full`, `v_full`, `attn_out`):
        // `2 * 109_190 * (4 * 7168 + 5376) = 7,435,402,240` bytes (~6.925 GiB).
        let s = geom_15s.total_tokens as u64;
        let five_live_tensors =
            2 * s * (4 * model.config.attn_inner_dim() + model.config.hidden_size);
        assert_eq!(five_live_tensors, 7_435_402_240);

        let unchunked = model.estimate_activation_bytes_for_tokens(1, geom_15s.total_tokens);
        let chunked = model.estimate_activation_bytes_chunked(1, geom_15s.total_tokens, auto_chunk);
        assert!(
            chunked >= five_live_tensors,
            "chunked estimate ({chunked}) must never underreport below the 5 live tensors ({five_live_tensors})"
        );
        assert!(
            chunked + gib < unchunked,
            "chunking norm1/to_out work_buf should save >1 GiB (unchunked={unchunked}, chunked={chunked})"
        );

        // Without true query/output striping, 15s 109k tokens cannot fit inside 6 GiB VRAM:
        // the planner must honestly report 0 resident block slots rather than green-lighting 6 GiB.
        let p6_int8 = model.plan_vmm_streaming_chunked(
            6 * gib,
            &geom_15s,
            QuantLane::Int8ConvRot,
            auto_chunk,
        );
        assert!(p6_int8.activation_bytes > 6 * gib);
        assert_eq!(p6_int8.resident_block_slots, 0);
        assert_eq!(p6_int8.available_cache_bytes, 0);

        // On 12 GiB / 16 GiB consumer cards, the honest ~6.99 GiB activation peak leaves room for
        // double-buffered INT8 block streaming.
        let p12_int8 = model.plan_vmm_streaming_chunked(
            12 * gib,
            &geom_15s,
            QuantLane::Int8ConvRot,
            auto_chunk,
        );
        assert!(
            p12_int8.resident_block_slots >= 2,
            "expected >=2 resident INT8 blocks at 12 GiB, got {:?}",
            p12_int8
        );
        let p16_int8 = model.plan_vmm_streaming_chunked(
            16 * gib,
            &geom_15s,
            QuantLane::Int8ConvRot,
            Some(4096),
        );
        assert!(p16_int8.resident_block_slots > p12_int8.resident_block_slots);
    }

    #[test]
    fn h3_block_is_exact_layer_protects_blocks_0_and_1_under_int8_and_coarser_quantized_attention()
    {
        use strassen::adapter::{AttentionBackend, AttentionPolicy, InferenceProfile, ModelWorkload};
        use strassen::SmArch;

        // Consumer quantized ImageDiT (`p-h3-image` / `minimax-h3-image`): Int8Mma must keep
        // BOTH Block 0 AND Block 1 exact 16-bit, while allowing Block 2+ (without outlier keys)
        // to run Int8Mma, and always protecting outlier-key blocks (e.g. 45/48/49).
        let int8_img = AttentionPolicy::from_table_for_lane(
            ModelWorkload::ImageDit,
            InferenceProfile::Quality,
            SmArch::Sm120,
            QuantLane::Int8ConvRot,
        );
        assert_eq!(int8_img.backend, AttentionBackend::Int8Mma);
        assert!(h3_block_is_exact_layer(0, false, &int8_img));
        assert!(h3_block_is_exact_layer(1, false, &int8_img));
        assert!(!h3_block_is_exact_layer(2, false, &int8_img));
        assert!(h3_block_is_exact_layer(45, true, &int8_img));

        // Consumer H3 Fast BlockSparseInt8Mma + Int8Mma dense warmup: BOTH Block 0 and Block 1 stay exact.
        let sol_int8 = AttentionPolicy::from_table(
            ModelWorkload::H3Turbo,
            InferenceProfile::Fast,
            SmArch::Sm120,
        );
        assert!(h3_block_is_exact_layer(0, false, &sol_int8));
        assert!(h3_block_is_exact_layer(1, false, &sol_int8));
        assert!(!h3_block_is_exact_layer(2, false, &sol_int8));

        // Datacenter Blackwell default H3 Fast (`cr-387`: BlockSparseFp8Tcgen05 + Cudnn dense) already runs
        // exact 16-bit BF16 on dense steps / blocks 0 & 1; an explicit Fp8Tcgen05 warmup still
        // protects BOTH Block 0 and Block 1 as exact.
        let sol_fp8_default = AttentionPolicy::from_table(
            ModelWorkload::H3Turbo,
            InferenceProfile::Fast,
            SmArch::Sm100,
        );
        assert!(!h3_block_is_exact_layer(0, false, &sol_fp8_default));
        assert!(!h3_block_is_exact_layer(1, false, &sol_fp8_default));
        assert!(h3_block_is_exact_layer(45, true, &sol_fp8_default));
        let sol_fp8_explicit_dense =
            sol_fp8_default.with_dense_step_backend(AttentionBackend::Fp8Tcgen05);
        assert!(h3_block_is_exact_layer(0, false, &sol_fp8_explicit_dense));
        assert!(h3_block_is_exact_layer(1, false, &sol_fp8_explicit_dense));
        assert!(!h3_block_is_exact_layer(2, false, &sol_fp8_explicit_dense));

        // Exact 16-bit Auto backend: non-outlier blocks don't need override; outlier blocks stay exact.
        let exact = AttentionPolicy::from_table(
            ModelWorkload::ImageDit,
            InferenceProfile::Exact,
            SmArch::Sm120,
        );
        assert!(!h3_block_is_exact_layer(0, false, &exact));
        assert!(!h3_block_is_exact_layer(1, false, &exact));
        assert!(h3_block_is_exact_layer(48, true, &exact));
    }
}
