//! LTX-2.5 22B asymmetric dual-stream Audio+Video DiT (`LTX2VideoTransformer3DModel`) built
//! cleanly on `strassen` v1.
//!
//! Architecture (`LTX-2.5 22B`, bijective with `crates/tensorfs/families/ltx-2-5.json`):
//! - Video stream `4096` (`32 × 128`), Audio stream `2048` (`32 × 64`), bidirectional AV cross-modal
//!   attention (`audio_to_video_attn`, `video_to_audio_attn`), per-head attention gating, per-frame
//!   AdaLN modulation (`se-173`), and 3D/1D split-half fractional RoPE.
//! - `48` dual-stream blocks (`84` tensors each = `4032`) + `59` pinned shared tensors = **`4091`**
//!   tensors total, declared once via [`WeightLoader`].

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod audio_vae;
pub mod canvas;
pub mod conditioning;
pub mod connectors;
pub mod edits;
pub mod mel;
pub mod runner;
pub mod upsampler;
pub mod video_vae;
pub mod vocoder;

pub use audio_vae::{
    AudioCausalityAxis, AudioNormType, AutoencoderKLLTX2Audio,
    LTX25_AUDIO_VAE_DECODER_TENSOR_COUNT, LTX25_AUDIO_VAE_ENCODER_TENSOR_COUNT,
    LTX25_AUDIO_VAE_GROUP_NORM_GROUPS, LTX25_AUDIO_VAE_LATENT_DOWNSAMPLE_FACTOR,
    LTX25_AUDIO_VAE_NORM_EPS, LTX25_AUDIO_VAE_STATS_TENSOR_COUNT, LTX25_AUDIO_VAE_TENSOR_COUNT,
    Ltx25AudioPosterior, Ltx25AudioVaeConfig, audio_pixel_norm_2d,
    denormalize_audio_latents_packed, looks_like_ltx25_audio_vae_component,
    normalize_audio_latents_packed, patchify_audio_latents, unpatchify_audio_latents,
    upsample_nearest_2x_f32,
};
pub use canvas::{
    LTX25_AUDIO_NOISE_STREAM, LTX25_MAX_DURATION_SECS, LTX25_MIN_DURATION_SECS,
    LTX25_TWO_STAGE_SPATIAL_ALIGN, LTX25_VIDEO_NOISE_STREAM, Ltx25AudioInput, Ltx25CanvasOutput,
    Ltx25CanvasScheduler, Ltx25DfrRequest, Ltx25ExtendedInputs, Ltx25KeyframePixelInput,
    Ltx25NoiseDraw, Ltx25ReferenceVideoInput, Ltx25Resolution, Ltx25TwoStageOutput,
    Ltx25TwoStagePlan, Ltx25TwoStageRequest, TemporalRegionMask, ancestral_euler_step,
    counter_gaussian_f32, noised_masked_f32, pack_audio_latents_4d_to_2d_f32,
    pack_video_latents_5d_to_2d_f32, resolve_canvas_dimensions, run_canvas_av, run_dfr_av,
    run_two_stage_av, run_two_stage_av_extended, snap_duration_frames, snap_retake_grid,
    unpack_audio_latents_2d_to_4d_f32, unpack_video_latents_2d_to_5d_f32,
};
pub use conditioning::{
    AppendedTokenGroup, DFR_ANCHOR_KEYFRAME_STRENGTH, DFR_ANCESTRAL_STAGE2_SEED_OFFSET,
    DFR_DETAILING_LORA_STRENGTH, DFR_EPILOGUE_ANCESTRAL_SEED_OFFSET,
    DFR_EPILOGUE_KEYFRAME_STRENGTH, DFR_EPILOGUE_SPATIAL_OVERLAP, DFR_EPILOGUE_TILE_CELLS,
    DFR_MAX_CONDITIONING_FPS, DFR_SEGMENT_CANDIDATES, DFR_SNAP_CONDITIONING_FPS_ABOVE,
    LTX25_GEMMA4_ENHANCE_IMAGE_LONG_SIDE, LTX25_GEMMA4_ENHANCE_MAX_TOKENS,
    LTX25_GEMMA4_ENHANCE_STOP_TOKENS, LTX25_GEMMA4_I2V_SYSTEM_PROMPT, LTX25_GEMMA4_MEDIA_MARKER,
    LTX25_GEMMA4_T2V_SYSTEM_PROMPT, Ltx25ConditioningSet, Ltx25ExtendedVideoState,
    Ltx25GeneratedKeyframeSlots, Ltx25IcLoraMetadata, Ltx25KeyframeConditioning,
    Ltx25ReferenceVideoConditioning, Ltx25SpatialTile, Ltx25SpatialTileAxis,
    Ltx25SpatialTilingPlan, build_self_attention_bias_f32, clean_ltx25_enhanced_prompt,
    compact_token_mask_blocks, compute_trapezoidal_mask_1d, dfr_choose_segment_length,
    dfr_conditioning_fps, dfr_epilogue_tile_count, dfr_padding_to_segment, dfr_resolve_canvas,
    dfr_split_axis_by_count, dfr_trim_video_latents_5d, expand_token_mask_channels,
    format_ltx25_gemma4_enhancer_prompt, num_frames_from_audio_duration,
    read_ic_lora_metadata_from_component, read_ic_lora_metadata_from_safetensors,
    temporal_subsample_video_frames,
};
pub use connectors::{
    LTX25_CONNECTOR_TENSORS_PER_BLOCK, LTX25_CONNECTORS_CAPTION_CHANNELS,
    LTX25_CONNECTORS_DEFAULT_LEARNABLE_REGISTERS, LTX25_CONNECTORS_DEFAULT_ROPE_BASE_SEQ_LEN,
    LTX25_CONNECTORS_PINNED_TENSOR_COUNT, LTX25_CONNECTORS_QUANTIZABLE_TENSOR_COUNT,
    LTX25_CONNECTORS_TENSOR_COUNT, LTX25_CONNECTORS_TEXT_PROJ_IN_FACTOR, Ltx25ConnectorAttn,
    Ltx25ConnectorBlock, Ltx25ConnectorOutput, Ltx25ConnectorsConfig, Ltx25ConnectorsPinned,
    Ltx25TextConnectors, build_connector_1d_rope_tables, is_quantizable_ltx25_connector_key,
    looks_like_ltx25_connectors_component, ltx25_connector_tensor_lane,
    replace_padded_with_learnable_registers, replace_padded_with_learnable_registers_into,
};
pub use edits::{
    AudioSpliceSide, EditPiece, FrameEditCompositor, LTX25_AUDIO_CROSSFADE_SECS,
    LTX25_CANVAS_MAX_FRAMES, LTX25_EDIT_FPS, LTX25_PICKUP_CARRY_FRAMES,
    LTX25_RETAKE_MASK_WIDEN_FRAMES, LTX25_RETAKE_MIN_CONTEXT_FRAMES,
    LTX25_SHOT_CUT_FLASH_GUARD_FRAMES, LTX25_SHOT_CUT_MIN_COLOUR_TV,
    LTX25_SHOT_CUT_MIN_PICTURE_MAD, LTX25_SHOT_CUT_OUTLIER_MULT, LTX25_SHOT_CUT_SNAP_RADIUS,
    LTX25_SHOT_CUT_TARGET_SIDE, LTX25_VIDEO_FADE_FRAMES, Mp4Probe, ShotCutConfig, aligned_down_8k1,
    blend_rgb8_frame, crossfade_audio_equal_power, crossfade_audio_planar,
    crossfade_video_frames_rgb8, detect_shot_changes, detect_shot_changes_with_config,
    ffmpeg_available, ffprobe_available, nearest_shot_cut, piece_frame_weight, plan_pickup,
    plan_retake, probe_mp4, splice_audio_waveform, splice_mp4_packet_copy,
};
pub use mel::{
    LTX25_MEL_DEFAULT_CHANNELS, LTX25_MEL_DEFAULT_HOP_LENGTH, LTX25_MEL_DEFAULT_N_FFT,
    LTX25_MEL_DEFAULT_N_MELS, LTX25_MEL_DEFAULT_SAMPLE_RATE, LTX25_MEL_DEFAULT_WIN_LENGTH,
    LTX25_MEL_LOG_CLAMP_MIN, LTX25_RESAMPLE_DEFAULT_LOWPASS_FILTER_WIDTH,
    LTX25_RESAMPLE_DEFAULT_ROLLOFF, LTX25_RESAMPLE_KAISER_DEFAULT_BETA, Ltx25MelConfig,
    ResampleWindow, StftPadMode, bessel_i0, hann_window_periodic, kaiser_sinc_filter1d,
    resample_waveform, resample_waveform_with_params, slaney_mel_filterbank, stft_magnitude,
    waveform_to_log_mel_f32, waveform_to_log_mel_tensor,
};
pub use upsampler::{
    LTX25_LATENT_UPSAMPLER_GROUP_NORM_EPS, LTX25_LATENT_UPSAMPLER_GROUP_NORM_GROUPS,
    LTX25_LATENT_UPSAMPLER_TENSOR_COUNT, LTX2LatentUpsamplerModel, Ltx25LatentUpsamplerConfig,
    looks_like_ltx25_latent_upsampler_component, pixel_shuffle_2d, pixel_unshuffle_2d,
};
pub use video_vae::{
    AutoencoderKLLTX2Video, LTX25_VIDEO_VAE_DECODER_TENSOR_COUNT,
    LTX25_VIDEO_VAE_DEFAULT_RMS_EPS, LTX25_VIDEO_VAE_DEFAULT_TILE_SAMPLE_MIN_HEIGHT,
    LTX25_VIDEO_VAE_DEFAULT_TILE_SAMPLE_MIN_WIDTH,
    LTX25_VIDEO_VAE_DEFAULT_TILE_SAMPLE_STRIDE_HEIGHT,
    LTX25_VIDEO_VAE_DEFAULT_TILE_SAMPLE_STRIDE_WIDTH, LTX25_VIDEO_VAE_ENCODER_TENSOR_COUNT,
    LTX25_VIDEO_VAE_STATS_TENSOR_COUNT, LTX25_VIDEO_VAE_TENSOR_COUNT, Ltx25DecodeLevel,
    Ltx25VideoScaleMode, Ltx25VideoTileConfig, Ltx25VideoVaeConfig, SpatialPaddingMode, blend_h,
    blend_v,
    denormalize_latents_5d, depth_to_space_3d, looks_like_ltx25_video_vae_component,
    normalize_latents_5d, patchify_3d, per_channel_rms_norm_3d, space_to_depth_3d, unpatchify_3d,
};
pub use vocoder::{
    LTX25_VOCODER_BASE_TENSOR_COUNT, LTX25_VOCODER_BWE_TENSOR_COUNT,
    LTX25_VOCODER_INPUT_SAMPLE_RATE, LTX25_VOCODER_MEL_LOG_CLAMP_MIN,
    LTX25_VOCODER_MEL_STFT_TENSOR_COUNT, LTX25_VOCODER_OUTPUT_SAMPLE_RATE,
    LTX25_VOCODER_WITH_BWE_TENSOR_COUNT, LTX2VocoderWithBWE, Ltx25VocoderConfig,
    Ltx25VocoderWithBweConfig, VocoderActFn, VocoderFinalActFn, hann_upsample_sinc_filter1d,
    looks_like_ltx25_vocoder_component,
};

use serde::{Deserialize, Serialize};
use strassen::internal::graph::{
    BlockGraphSpec, BlockStreamSchedule, ScheduleVerification, VmmBudget,
    build_block_stream_schedule, verify_schedule,
};
use strassen::internal::kernels::{BlockKernelOp, QuantLane};
use strassen::internal::models::{
    BlockGroupKind, BlockGroupSpec, DenoiseGeometry, DitArchitecture, ExpectedTensor,
};
use strassen::scheduler::rational_time_shift;
use strassen::weights::{WeightLoader, WeightManifest};
use tensorfs::format::Component;

pub const LTX25_FPS: f64 = 24.0;
pub const LTX25_VAE_TEMPORAL_STRIDE: u32 = 8;
pub const LTX25_VAE_SPATIAL_STRIDE: u32 = 32;
pub const LTX25_AUDIO_SAMPLE_RATE: u32 = 16_000;
pub const LTX25_AUDIO_HOP_LENGTH: u32 = 160;
pub const LTX25_AUDIO_TEMPORAL_STRIDE: u32 = 4;
pub const LTX25_AUDIO_LATENTS_PER_SEC: f64 = 25.0;
pub const LTX25_ROPE_THETA: f64 = 10_000.0;
pub const LTX25_CAUSAL_OFFSET: u32 = 1;
pub const LTX25_TIMESTEP_SCALE: f64 = 1000.0;
pub const LTX25_DISTILLED_SIGMAS: [f64; 8] = [
    1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875,
];
pub const LTX25_REFINE_SIGMAS: [f64; 3] = [0.909375, 0.725, 0.421875];
pub const LTX25_ANCESTRAL_SEED_OFFSET: u64 = 10_000;
pub const LTX25_TRANSFORMER_TENSOR_COUNT: usize = 4091;
pub const LTX25_PINNED_TENSOR_COUNT: usize = 59;
pub const LTX25_TENSORS_PER_BLOCK: usize = 84;
pub const LTX25_GPU_TIERS_GIB: [f64; 6] = [6.0, 8.0, 24.0, 32.0, 141.0, 180.0];

#[derive(Debug, thiserror::Error)]
pub enum Ltx25Error {
    #[error("invalid LTX-2.5 configuration: {0}")]
    Config(String),
    #[error("invalid LTX-2.5 latent grid: {0}")]
    Grid(String),
    #[error("strassen error: {0}")]
    Dit(#[from] strassen::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("LTX-2.5 runtime error: {0}")]
    Runtime(String),
}

impl From<strassen_media::MediaError> for Ltx25Error {
    fn from(err: strassen_media::MediaError) -> Self {
        match err {
            strassen_media::MediaError::Config(msg) => Self::Config(msg),
            strassen_media::MediaError::Geometry(msg) => Self::Grid(msg),
            strassen_media::MediaError::Codec(msg) | strassen_media::MediaError::Runtime(msg) => {
                Self::Runtime(msg)
            }
            strassen_media::MediaError::Io(err) => Self::Io(err),
            strassen_media::MediaError::Json(err) => Self::Json(err),
        }
    }
}

pub type Result<T> = std::result::Result<T, Ltx25Error>;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ltx25ExpectedTensor {
    pub key: String,
    pub shape: Vec<u64>,
    pub quantizable: bool,
    pub optional: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Ltx25BlockGroupKind {
    PinnedShared,
    StreamedBlock,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ltx25BlockGroup {
    pub name: String,
    pub kind: Ltx25BlockGroupKind,
    pub tensor_keys: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Ltx25RopeType {
    Split,
    Interleaved,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Ltx25Variant {
    Ltx25_22B,
    Custom,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ltx25Config {
    pub variant: Ltx25Variant,
    pub in_channels: u64,
    pub out_channels: u64,
    pub patch_size: u32,
    pub patch_size_t: u32,
    pub num_attention_heads: u64,
    pub attention_head_dim: u64,
    pub cross_attention_dim: u64,
    pub vae_scale_factors: [u32; 3],
    pub pos_embed_max_pos: u32,
    pub base_height: u32,
    pub base_width: u32,
    pub gated_attn: bool,
    pub cross_attn_mod: bool,
    pub ff_bias: bool,
    pub audio_in_channels: u64,
    pub audio_out_channels: u64,
    pub audio_patch_size: u32,
    pub audio_patch_size_t: u32,
    pub audio_num_attention_heads: u64,
    pub audio_attention_head_dim: u64,
    pub audio_cross_attention_dim: u64,
    pub audio_scale_factor: u32,
    pub audio_pos_embed_max_pos: u32,
    pub audio_sampling_rate: u32,
    pub audio_hop_length: u32,
    pub audio_gated_attn: bool,
    pub audio_cross_attn_mod: bool,
    pub audio_ff_bias: bool,
    pub num_layers: usize,
    pub timestep_embed_dim: u64,
    pub mlp_ratio: u64,
    pub attention_bias: bool,
    pub attention_out_bias: bool,
    pub rope_theta: f64,
    pub rope_double_precision: bool,
    pub causal_offset: u32,
    pub timestep_scale_multiplier: f64,
    pub cross_attn_timestep_scale_multiplier: f64,
    pub rope_type: Ltx25RopeType,
    pub use_prompt_embeddings: bool,
    pub use_prompt_adaln_single: bool,
    pub use_keyframes_abs_pos_embedding: bool,
    pub norm_eps: f32,
}

impl Ltx25Config {
    pub fn ltx25_22b() -> Self {
        Self {
            variant: Ltx25Variant::Ltx25_22B,
            in_channels: 128,
            out_channels: 128,
            patch_size: 1,
            patch_size_t: 1,
            num_attention_heads: 32,
            attention_head_dim: 128,
            cross_attention_dim: 4096,
            vae_scale_factors: [8, 32, 32],
            pos_embed_max_pos: 20,
            base_height: 2048,
            base_width: 2048,
            gated_attn: true,
            cross_attn_mod: true,
            ff_bias: false,
            audio_in_channels: 128,
            audio_out_channels: 128,
            audio_patch_size: 1,
            audio_patch_size_t: 1,
            audio_num_attention_heads: 32,
            audio_attention_head_dim: 64,
            audio_cross_attention_dim: 2048,
            audio_scale_factor: 4,
            audio_pos_embed_max_pos: 20,
            audio_sampling_rate: 16_000,
            audio_hop_length: 160,
            audio_gated_attn: true,
            audio_cross_attn_mod: true,
            audio_ff_bias: true,
            num_layers: 48,
            timestep_embed_dim: 256,
            mlp_ratio: 4,
            attention_bias: true,
            attention_out_bias: true,
            rope_theta: LTX25_ROPE_THETA,
            rope_double_precision: true,
            causal_offset: LTX25_CAUSAL_OFFSET,
            timestep_scale_multiplier: LTX25_TIMESTEP_SCALE,
            cross_attn_timestep_scale_multiplier: LTX25_TIMESTEP_SCALE,
            rope_type: Ltx25RopeType::Split,
            use_prompt_embeddings: false,
            use_prompt_adaln_single: true,
            use_keyframes_abs_pos_embedding: true,
            norm_eps: 1e-6,
        }
    }

    #[inline]
    pub fn video_dim(&self) -> u64 {
        self.num_attention_heads * self.attention_head_dim
    }

    #[inline]
    pub fn audio_dim(&self) -> u64 {
        self.audio_num_attention_heads * self.audio_attention_head_dim
    }

    #[inline]
    pub fn video_ff_dim(&self) -> u64 {
        self.video_dim() * self.mlp_ratio
    }

    #[inline]
    pub fn audio_ff_dim(&self) -> u64 {
        self.audio_dim() * self.mlp_ratio
    }

    #[inline]
    pub fn video_mod_params(&self) -> u64 {
        if self.cross_attn_mod { 9 } else { 6 }
    }

    #[inline]
    pub fn audio_mod_params(&self) -> u64 {
        if self.audio_cross_attn_mod { 9 } else { 6 }
    }

    #[inline]
    pub fn prompt_modulation(&self) -> bool {
        self.cross_attn_mod || self.audio_cross_attn_mod
    }

    #[inline]
    pub fn cross_attn_gate_scale_factor(&self) -> f64 {
        if self.timestep_scale_multiplier == 0.0 {
            1.0
        } else {
            self.cross_attn_timestep_scale_multiplier / self.timestep_scale_multiplier
        }
    }

    fn matches_22b_architecture(&self) -> bool {
        let c = Self::ltx25_22b();
        self.in_channels == c.in_channels
            && self.out_channels == c.out_channels
            && self.num_attention_heads == c.num_attention_heads
            && self.attention_head_dim == c.attention_head_dim
            && self.cross_attention_dim == c.cross_attention_dim
            && self.audio_in_channels == c.audio_in_channels
            && self.audio_out_channels == c.audio_out_channels
            && self.audio_num_attention_heads == c.audio_num_attention_heads
            && self.audio_attention_head_dim == c.audio_attention_head_dim
            && self.audio_cross_attention_dim == c.audio_cross_attention_dim
            && self.num_layers == c.num_layers
            && self.gated_attn == c.gated_attn
            && self.cross_attn_mod == c.cross_attn_mod
            && self.audio_gated_attn == c.audio_gated_attn
            && self.audio_cross_attn_mod == c.audio_cross_attn_mod
            && self.ff_bias == c.ff_bias
            && self.audio_ff_bias == c.audio_ff_bias
            && self.use_prompt_adaln_single == c.use_prompt_adaln_single
            && self.use_keyframes_abs_pos_embedding == c.use_keyframes_abs_pos_embedding
    }

    pub fn from_component(component: &Component) -> Result<Self> {
        let mut cfg = Self::ltx25_22b();
        let json: serde_json::Value =
            serde_json::from_slice(&tensorfs::format::config_json(&component.config))
                .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));
        let get_u64 = |k: &str| json.get(k).and_then(serde_json::Value::as_u64);
        let get_f64 = |k: &str| json.get(k).and_then(serde_json::Value::as_f64);
        let get_bool = |k: &str| json.get(k).and_then(serde_json::Value::as_bool);

        let (mut max_blk, mut v_dim, mut a_dim) = (None, None, None);
        let (mut v_gh, mut a_gh, mut v_rows, mut a_rows) = (None, None, None, None);
        let (mut out_c, mut a_out_c) = (None, None);
        let (mut ff_b, mut aff_b, mut p_adaln, mut kf_emb, mut vg, mut ag) =
            (false, false, false, false, false, false);

        for t in &component.tensors {
            if let Some(rest) = t.key.strip_prefix("transformer_blocks.")
                && let Some((idx_s, _)) = rest.split_once('.')
                && let Ok(idx) = idx_s.parse::<usize>()
            {
                max_blk = Some(max_blk.map_or(idx, |m: usize| m.max(idx)));
            }
            match t.key.as_str() {
                "proj_in.weight" if t.shape.len() == 2 => {
                    v_dim = Some(t.shape[0]);
                    cfg.in_channels = t.shape[1];
                    cfg.out_channels = t.shape[1];
                }
                "proj_out.weight" if t.shape.len() == 2 => out_c = Some(t.shape[0]),
                "audio_proj_in.weight" if t.shape.len() == 2 => {
                    a_dim = Some(t.shape[0]);
                    cfg.audio_in_channels = t.shape[1];
                    cfg.audio_out_channels = t.shape[1];
                }
                "audio_proj_out.weight" if t.shape.len() == 2 => a_out_c = Some(t.shape[0]),
                "time_embed.emb.timestep_embedder.linear_1.weight" if t.shape.len() == 2 => {
                    cfg.timestep_embed_dim = t.shape[1];
                }
                "prompt_adaln.linear.weight" => p_adaln = true,
                "keyframes_abs_pos_embedding" => kf_emb = true,
                "transformer_blocks.0.attn1.to_gate_logits.weight" if t.shape.len() == 2 => {
                    vg = true;
                    v_gh = Some(t.shape[0]);
                }
                "transformer_blocks.0.audio_attn1.to_gate_logits.weight" if t.shape.len() == 2 => {
                    ag = true;
                    a_gh = Some(t.shape[0]);
                }
                "transformer_blocks.0.attn2.to_k.weight" if t.shape.len() == 2 => {
                    cfg.cross_attention_dim = t.shape[1];
                }
                "transformer_blocks.0.audio_attn2.to_k.weight" if t.shape.len() == 2 => {
                    cfg.audio_cross_attention_dim = t.shape[1];
                }
                "transformer_blocks.0.scale_shift_table" if t.shape.len() == 2 => {
                    v_rows = Some(t.shape[0]);
                }
                "transformer_blocks.0.audio_scale_shift_table" if t.shape.len() == 2 => {
                    a_rows = Some(t.shape[0]);
                }
                "transformer_blocks.0.ff.net.0.proj.weight"
                    if t.shape.len() == 2 && t.shape[1] > 0 && t.shape[0].is_multiple_of(t.shape[1]) =>
                {
                    cfg.mlp_ratio = t.shape[0] / t.shape[1];
                }
                "transformer_blocks.0.ff.net.0.proj.bias" => ff_b = true,
                "transformer_blocks.0.audio_ff.net.0.proj.bias" => aff_b = true,
                _ => {}
            }
        }

        if let Some(v) = get_u64("in_channels") {
            cfg.in_channels = v;
        }
        if let Some(v) = get_u64("out_channels").or(out_c) {
            cfg.out_channels = v;
        }
        if let Some(v) = get_u64("audio_in_channels") {
            cfg.audio_in_channels = v;
        }
        if let Some(v) = get_u64("audio_out_channels").or(a_out_c) {
            cfg.audio_out_channels = v;
        }
        if let Some(v) = get_u64("patch_size") {
            cfg.patch_size = v as u32;
        }
        if let Some(v) = get_u64("patch_size_t") {
            cfg.patch_size_t = v as u32;
        }
        if let Some(v) = get_u64("audio_patch_size") {
            cfg.audio_patch_size = v as u32;
        }
        if let Some(v) = get_u64("audio_patch_size_t") {
            cfg.audio_patch_size_t = v as u32;
        }
        if let Some(v) = get_u64("num_attention_heads").or(v_gh) {
            cfg.num_attention_heads = v;
        }
        if let Some(v) = get_u64("attention_head_dim") {
            cfg.attention_head_dim = v;
        } else if let Some(vd) = v_dim {
            if cfg.num_attention_heads == 0 || !vd.is_multiple_of(cfg.num_attention_heads) {
                return Err(Ltx25Error::Config("video dim not divisible by heads".into()));
            }
            cfg.attention_head_dim = vd / cfg.num_attention_heads;
        }
        if let Some(v) = get_u64("audio_num_attention_heads").or(a_gh) {
            cfg.audio_num_attention_heads = v;
        }
        if let Some(v) = get_u64("audio_attention_head_dim") {
            cfg.audio_attention_head_dim = v;
        } else if let Some(ad) = a_dim {
            if cfg.audio_num_attention_heads == 0 || !ad.is_multiple_of(cfg.audio_num_attention_heads) {
                return Err(Ltx25Error::Config("audio dim not divisible by heads".into()));
            }
            cfg.audio_attention_head_dim = ad / cfg.audio_num_attention_heads;
        }
        if let Some(v) = get_u64("cross_attention_dim") {
            cfg.cross_attention_dim = v;
        }
        if let Some(v) = get_u64("audio_cross_attention_dim") {
            cfg.audio_cross_attention_dim = v;
        }
        if let Some(v) = get_u64("num_layers") {
            cfg.num_layers = v as usize;
        } else if let Some(m) = max_blk {
            cfg.num_layers = m + 1;
        }
        if let Some(v) = get_u64("pos_embed_max_pos") {
            cfg.pos_embed_max_pos = v as u32;
        }
        if let Some(v) = get_u64("audio_pos_embed_max_pos") {
            cfg.audio_pos_embed_max_pos = v as u32;
        }
        if let Some(v) = get_u64("base_height") {
            cfg.base_height = v as u32;
        }
        if let Some(v) = get_u64("base_width") {
            cfg.base_width = v as u32;
        }
        if let Some(v) = get_u64("audio_sampling_rate") {
            cfg.audio_sampling_rate = v as u32;
        }
        if let Some(v) = get_u64("audio_hop_length") {
            cfg.audio_hop_length = v as u32;
        }
        if let Some(v) = get_u64("audio_scale_factor") {
            cfg.audio_scale_factor = v as u32;
        }
        if let Some(v) = get_u64("causal_offset") {
            cfg.causal_offset = v as u32;
        }
        if let Some(v) = get_f64("rope_theta") {
            cfg.rope_theta = v;
        }
        if let Some(v) = get_f64("timestep_scale_multiplier") {
            cfg.timestep_scale_multiplier = v;
        }
        if let Some(v) = get_f64("cross_attn_timestep_scale_multiplier") {
            cfg.cross_attn_timestep_scale_multiplier = v;
        }
        if let Some(v) = get_f64("norm_eps") {
            cfg.norm_eps = v as f32;
        }
        if let Some(arr) = json.get("vae_scale_factors").and_then(serde_json::Value::as_array)
            && arr.len() == 3
            && let (Some(t), Some(h), Some(w)) = (arr[0].as_u64(), arr[1].as_u64(), arr[2].as_u64())
        {
            cfg.vae_scale_factors = [t as u32, h as u32, w as u32];
        }
        if let Some(s) = json.get("rope_type").and_then(serde_json::Value::as_str) {
            cfg.rope_type = match s {
                "split" => Ltx25RopeType::Split,
                "interleaved" => Ltx25RopeType::Interleaved,
                other => return Err(Ltx25Error::Config(format!("unsupported rope_type {other:?}"))),
            };
        }
        let non_empty = !component.tensors.is_empty();
        cfg.gated_attn = get_bool("gated_attn").unwrap_or(if non_empty { vg } else { cfg.gated_attn });
        cfg.audio_gated_attn = get_bool("audio_gated_attn").unwrap_or(if non_empty { ag } else { cfg.audio_gated_attn });
        cfg.cross_attn_mod = get_bool("cross_attn_mod").or(v_rows.map(|r| r >= 9)).unwrap_or(cfg.cross_attn_mod);
        cfg.audio_cross_attn_mod = get_bool("audio_cross_attn_mod").or(a_rows.map(|r| r >= 9)).unwrap_or(cfg.audio_cross_attn_mod);
        cfg.ff_bias = get_bool("ff_bias").unwrap_or(if non_empty { ff_b } else { cfg.ff_bias });
        cfg.audio_ff_bias = get_bool("audio_ff_bias").unwrap_or(if non_empty { aff_b } else { cfg.audio_ff_bias });
        cfg.use_prompt_adaln_single = get_bool("use_prompt_adaln_single").unwrap_or(if non_empty { p_adaln } else { cfg.use_prompt_adaln_single });
        cfg.use_keyframes_abs_pos_embedding = get_bool("use_keyframes_abs_pos_embedding").unwrap_or(if non_empty { kf_emb } else { cfg.use_keyframes_abs_pos_embedding });
        if let Some(v) = get_bool("use_prompt_embeddings") {
            cfg.use_prompt_embeddings = v;
        }
        if let Some(v) = get_bool("rope_double_precision") {
            cfg.rope_double_precision = v;
        }
        if cfg.num_layers == 0 || cfg.video_dim() == 0 || cfg.audio_dim() == 0 {
            return Err(Ltx25Error::Config("invalid LTX2VideoTransformer3DModel dimensions".into()));
        }
        cfg.variant = if cfg.matches_22b_architecture() {
            Ltx25Variant::Ltx25_22B
        } else {
            Ltx25Variant::Custom
        };
        Ok(cfg)
    }
}

pub fn looks_like_ltx25_component(component: &Component) -> bool {
    let has = |k: &str| component.tensors.iter().any(|t| t.key == k);
    has("audio_proj_in.weight")
        && has("transformer_blocks.0.audio_to_video_attn.to_q.weight")
        && has("transformer_blocks.0.video_to_audio_attn.to_q.weight")
}

pub fn ltx25_tensor_lane(checkpoint_lane: QuantLane, key: &str) -> QuantLane {
    if is_quantizable_ltx25_key(key) {
        checkpoint_lane
    } else {
        QuantLane::Bf16
    }
}

pub fn is_quantizable_ltx25_key(key: &str) -> bool {
    let Some(rest) = key.strip_prefix("transformer_blocks.") else {
        return false;
    };
    let Some((_, suf)) = rest.split_once('.') else {
        return false;
    };
    suf.ends_with(".to_q.weight")
        || suf.ends_with(".to_k.weight")
        || suf.ends_with(".to_v.weight")
        || suf.ends_with(".to_out.0.weight")
        || suf == "ff.net.0.proj.weight"
        || suf == "ff.net.2.weight"
        || suf == "audio_ff.net.0.proj.weight"
        || suf == "audio_ff.net.2.weight"
}

// ============================================================================
// Latent Grid Geometry & Fractional 3D/1D Split-Half RoPE
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Ltx25LatentGrid {
    pub pixel_frames: u32,
    pub pixel_height: u32,
    pub pixel_width: u32,
    pub fps: f64,
    pub latent_frames: usize,
    pub latent_height: usize,
    pub latent_width: usize,
    pub audio_latent_frames: usize,
}

impl Ltx25LatentGrid {
    pub fn from_pixels(pixel_frames: u32, pixel_height: u32, pixel_width: u32, fps: f64) -> Result<Self> {
        if pixel_frames == 0 || !(pixel_frames - 1).is_multiple_of(LTX25_VAE_TEMPORAL_STRIDE) {
            return Err(Ltx25Error::Grid(format!(
                "pixel_frames ({pixel_frames}) must satisfy 8k + 1"
            )));
        }
        if pixel_height == 0
            || pixel_width == 0
            || !pixel_height.is_multiple_of(LTX25_VAE_SPATIAL_STRIDE)
            || !pixel_width.is_multiple_of(LTX25_VAE_SPATIAL_STRIDE)
        {
            return Err(Ltx25Error::Grid(format!(
                "pixel dims ({pixel_height}x{pixel_width}) must be non-zero multiples of {LTX25_VAE_SPATIAL_STRIDE}"
            )));
        }
        if !fps.is_finite() || fps <= 0.0 {
            return Err(Ltx25Error::Grid(format!("fps ({fps}) must be positive")));
        }
        Ok(Self {
            pixel_frames,
            pixel_height,
            pixel_width,
            fps,
            latent_frames: ((pixel_frames - 1) / LTX25_VAE_TEMPORAL_STRIDE + 1) as usize,
            latent_height: (pixel_height / LTX25_VAE_SPATIAL_STRIDE) as usize,
            latent_width: (pixel_width / LTX25_VAE_SPATIAL_STRIDE) as usize,
            audio_latent_frames: audio_latent_frame_count(pixel_frames, fps).max(1),
        })
    }

    pub fn snap_frames_up(frames: u32) -> u32 {
        let f = frames.max(1);
        let rem = (f - 1) % LTX25_VAE_TEMPORAL_STRIDE;
        if rem == 0 { f } else { f + (LTX25_VAE_TEMPORAL_STRIDE - rem) }
    }

    #[inline]
    pub fn tokens_per_frame(&self) -> usize {
        self.latent_height * self.latent_width
    }

    #[inline]
    pub fn video_tokens(&self) -> usize {
        self.latent_frames * self.tokens_per_frame()
    }

    #[inline]
    pub fn audio_tokens(&self) -> usize {
        self.audio_latent_frames
    }
}

pub fn audio_latent_frame_count(pixel_frames: u32, fps: f64) -> usize {
    ((f64::from(pixel_frames) / fps) * LTX25_AUDIO_LATENTS_PER_SEC).round().max(1.0) as usize
}

pub fn prepare_video_coords(
    cfg: &Ltx25Config,
    num_frames: usize,
    height: usize,
    width: usize,
    fps: f64,
) -> Vec<[[f64; 2]; 3]> {
    let (pt, ps) = (cfg.patch_size_t as usize, cfg.patch_size as usize);
    let (st, sh, sw) = (
        f64::from(cfg.vae_scale_factors[0]),
        f64::from(cfg.vae_scale_factors[1]),
        f64::from(cfg.vae_scale_factors[2]),
    );
    let causal = f64::from(cfg.causal_offset);
    let mut coords = Vec::with_capacity(num_frames.div_ceil(pt) * height.div_ceil(ps) * width.div_ceil(ps));
    for f_idx in (0..num_frames).step_by(pt) {
        let t0 = ((f_idx as f64) * st + causal - st).max(0.0) / fps;
        let t1 = (((f_idx + pt) as f64) * st + causal - st).max(0.0) / fps;
        for h_idx in (0..height).step_by(ps) {
            for w_idx in (0..width).step_by(ps) {
                coords.push([
                    [t0, t1],
                    [(h_idx as f64) * sh, ((h_idx + ps) as f64) * sh],
                    [(w_idx as f64) * sw, ((w_idx + ps) as f64) * sw],
                ]);
            }
        }
    }
    coords
}

pub fn prepare_audio_coords(cfg: &Ltx25Config, audio_num_frames: usize, shift: usize) -> Vec<[f64; 2]> {
    let pt = cfg.audio_patch_size_t as usize;
    let scale = f64::from(cfg.audio_scale_factor);
    let causal = f64::from(cfg.causal_offset);
    let hop_sr = f64::from(cfg.audio_hop_length) / f64::from(cfg.audio_sampling_rate);
    (shift..(shift + audio_num_frames))
        .step_by(pt)
        .map(|f| {
            let s = ((f as f64) * scale + causal - scale).max(0.0) * hop_sr;
            let e = (((f + pt) as f64) * scale + causal - scale).max(0.0) * hop_sr;
            [s, e]
        })
        .collect()
}

fn build_split_rope_from_midpoints(
    midpoints: &[Vec<f64>],
    max_positions: &[f64],
    dim: usize,
    theta: f64,
) -> (Vec<f32>, Vec<f32>) {
    let ndims = max_positions.len();
    let steps = dim / (ndims * 2);
    let expected_freqs = dim / 2;
    let pad_size = expected_freqs - steps * ndims;
    let base_freqs: Vec<f32> = (0..steps)
        .map(|i| {
            let lin = if steps <= 1 { 0.0 } else { (i as f64) / ((steps - 1) as f64) };
            (theta.powf(lin) * std::f64::consts::FRAC_PI_2) as f32
        })
        .collect();
    let mut cos_table = Vec::with_capacity(midpoints.len() * expected_freqs);
    let mut sin_table = Vec::with_capacity(midpoints.len() * expected_freqs);
    for pos in midpoints {
        cos_table.extend(std::iter::repeat_n(1.0_f32, pad_size));
        sin_table.extend(std::iter::repeat_n(0.0_f32, pad_size));
        for &omega in &base_freqs {
            for (ax, &mp) in max_positions.iter().enumerate() {
                let angle = (((pos[ax] / mp) as f32) * 2.0 - 1.0) * omega;
                cos_table.push(angle.cos());
                sin_table.push(angle.sin());
            }
        }
    }
    (cos_table, sin_table)
}

pub fn build_video_rope_tables_from_coords(
    cfg: &Ltx25Config,
    coords: &[[[f64; 2]; 3]],
) -> (Vec<f32>, Vec<f32>) {
    let mids: Vec<Vec<f64>> = coords
        .iter()
        .map(|c| {
            vec![
                (c[0][0] + c[0][1]) * 0.5,
                (c[1][0] + c[1][1]) * 0.5,
                (c[2][0] + c[2][1]) * 0.5,
            ]
        })
        .collect();
    build_split_rope_from_midpoints(
        &mids,
        &[
            f64::from(cfg.pos_embed_max_pos),
            f64::from(cfg.base_height),
            f64::from(cfg.base_width),
        ],
        cfg.video_dim() as usize,
        cfg.rope_theta,
    )
}

pub fn build_video_rope_tables(
    cfg: &Ltx25Config,
    num_frames: usize,
    height: usize,
    width: usize,
    fps: f64,
) -> (Vec<f32>, Vec<f32>) {
    let coords = prepare_video_coords(cfg, num_frames, height, width, fps);
    build_video_rope_tables_from_coords(cfg, &coords)
}

pub fn build_audio_rope_tables(cfg: &Ltx25Config, audio_num_frames: usize) -> (Vec<f32>, Vec<f32>) {
    let mids: Vec<Vec<f64>> = prepare_audio_coords(cfg, audio_num_frames, 0)
        .iter()
        .map(|c| vec![(c[0] + c[1]) * 0.5])
        .collect();
    build_split_rope_from_midpoints(
        &mids,
        &[f64::from(cfg.audio_pos_embed_max_pos)],
        cfg.audio_dim() as usize,
        cfg.rope_theta,
    )
}

pub fn build_cross_attn_video_rope_tables_from_coords(
    cfg: &Ltx25Config,
    coords: &[[[f64; 2]; 3]],
) -> (Vec<f32>, Vec<f32>) {
    let mids: Vec<Vec<f64>> = coords
        .iter()
        .map(|c| vec![(c[0][0] + c[0][1]) * 0.5])
        .collect();
    let mp = f64::from(cfg.pos_embed_max_pos.max(cfg.audio_pos_embed_max_pos));
    build_split_rope_from_midpoints(
        &mids,
        &[mp],
        cfg.audio_cross_attention_dim as usize,
        cfg.rope_theta,
    )
}

pub fn build_cross_attn_video_rope_tables(
    cfg: &Ltx25Config,
    num_frames: usize,
    height: usize,
    width: usize,
    fps: f64,
) -> (Vec<f32>, Vec<f32>) {
    let coords = prepare_video_coords(cfg, num_frames, height, width, fps);
    build_cross_attn_video_rope_tables_from_coords(cfg, &coords)
}

pub fn build_cross_attn_audio_rope_tables(
    cfg: &Ltx25Config,
    audio_num_frames: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mids: Vec<Vec<f64>> = prepare_audio_coords(cfg, audio_num_frames, 0)
        .iter()
        .map(|c| vec![(c[0] + c[1]) * 0.5])
        .collect();
    let mp = f64::from(cfg.pos_embed_max_pos.max(cfg.audio_pos_embed_max_pos));
    build_split_rope_from_midpoints(&mids, &[mp], cfg.audio_cross_attention_dim as usize, cfg.rope_theta)
}

// ============================================================================
// Per-Frame Modulation Plan (`se-173`), Scheduler & Guidance
// ============================================================================

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerFrameModulationPlan {
    pub mod_rows: usize,
    pub rows_per_frame: usize,
    pub frame_timesteps: Vec<f32>,
    pub video_sigma: f32,
    pub audio_sigma: f32,
    pub mark_first_frame_keyframe: bool,
}

impl PerFrameModulationPlan {
    pub fn uniform_t2v(sigma: f64, timestep_scale: f64) -> Self {
        let t = (sigma * timestep_scale) as f32;
        Self {
            mod_rows: 1,
            rows_per_frame: 0,
            frame_timesteps: vec![t],
            video_sigma: t,
            audio_sigma: t,
            mark_first_frame_keyframe: false,
        }
    }

    pub fn image_to_video(grid: &Ltx25LatentGrid, sigma: f64, timestep_scale: f64) -> Self {
        let t = (sigma * timestep_scale) as f32;
        let mut frame_timesteps = vec![t; grid.latent_frames];
        if let Some(first) = frame_timesteps.first_mut() {
            *first = 0.0;
        }
        Self {
            mod_rows: grid.latent_frames,
            rows_per_frame: grid.tokens_per_frame(),
            frame_timesteps,
            video_sigma: if grid.latent_frames > 1 { t } else { 0.0 },
            audio_sigma: t,
            mark_first_frame_keyframe: true,
        }
    }

    pub fn retake(
        cfg: &Ltx25Config,
        grid: &Ltx25LatentGrid,
        video_span: Option<(f64, f64)>,
        audio_span: Option<(f64, f64)>,
        sigma: f64,
    ) -> Self {
        let v_mask = retake_video_frame_mask(cfg, grid, video_span);
        let a_mask = retake_audio_mask(cfg, grid.audio_latent_frames, audio_span);
        let t = (sigma * cfg.timestep_scale_multiplier) as f32;
        let max_v = v_mask.iter().copied().fold(0.0_f32, f32::max);
        let max_a = a_mask.iter().copied().fold(0.0_f32, f32::max);
        Self {
            mod_rows: grid.latent_frames,
            rows_per_frame: grid.tokens_per_frame(),
            frame_timesteps: v_mask.iter().map(|&m| t * m).collect(),
            video_sigma: t * max_v,
            audio_sigma: t * max_a,
            mark_first_frame_keyframe: true,
        }
    }

    pub fn memory_reduction_factor(&self, total_video_tokens: usize) -> f64 {
        if self.mod_rows == 0 { 1.0 } else { (total_video_tokens as f64) / (self.mod_rows as f64) }
    }
}

pub fn retake_video_frame_mask(cfg: &Ltx25Config, grid: &Ltx25LatentGrid, span: Option<(f64, f64)>) -> Vec<f32> {
    let Some((start, end)) = span else { return vec![0.0; grid.latent_frames]; };
    prepare_video_coords(cfg, grid.latent_frames, 1, 1, grid.fps)
        .into_iter()
        .map(|c| if c[0][1] > start + 1e-4 && c[0][0] < end - 1e-4 { 1.0 } else { 0.0 })
        .collect()
}

pub fn retake_audio_mask(cfg: &Ltx25Config, audio_num_frames: usize, span: Option<(f64, f64)>) -> Vec<f32> {
    let Some((start, end)) = span else { return vec![0.0; audio_num_frames]; };
    prepare_audio_coords(cfg, audio_num_frames, 0)
        .into_iter()
        .map(|[t0, t1]| if t1 > start + 1e-4 && t0 < end - 1e-4 { 1.0 } else { 0.0 })
        .collect()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Ltx25ScheduleKind {
    DistilledStage1,
    DistilledRefine,
    FullRectified { steps: usize, shift: f64 },
    Custom { sigmas: Vec<f64> },
}

pub fn build_ltx25_schedule(kind: &Ltx25ScheduleKind) -> Vec<f64> {
    match kind {
        Ltx25ScheduleKind::DistilledStage1 => LTX25_DISTILLED_SIGMAS.iter().copied().chain(Some(0.0)).collect(),
        Ltx25ScheduleKind::DistilledRefine => LTX25_REFINE_SIGMAS.iter().copied().chain(Some(0.0)).collect(),
        Ltx25ScheduleKind::FullRectified { steps, shift } => {
            let n = (*steps).max(1);
            (0..=n).map(|i| rational_time_shift(*shift, 1.0 - (i as f64) / (n as f64))).collect()
        }
        Ltx25ScheduleKind::Custom { sigmas } => {
            let mut out = sigmas.clone();
            if out.last().copied() != Some(0.0) {
                out.push(0.0);
            }
            out
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn ltx25_euler_step_masked(
    sample: &mut [f32],
    velocity: &[f32],
    clean: &[f32],
    mask: &[f32],
    sigma: f64,
    next_sigma: f64,
    eta: f64,
    noise: Option<&[f32]>,
) {
    assert_eq!(sample.len(), velocity.len());
    assert_eq!(sample.len(), clean.len());
    assert_eq!(sample.len(), mask.len());
    let s = sigma as f32;
    if next_sigma <= 0.0 {
        for i in 0..sample.len() {
            let m = mask[i];
            sample[i] = if m == 0.0 {
                clean[i]
            } else {
                clean[i] + m * ((sample[i] - velocity[i] * s) - clean[i])
            };
        }
        return;
    }
    let down = next_sigma * (1.0 + (next_sigma / sigma - 1.0) * eta);
    let ratio = (down / sigma) as f32;
    let one_minus_ratio = (1.0 - down / sigma) as f32;
    let (scale_kept, renoise_sigma) = if eta > 0.0 {
        let kept = 1.0 - next_sigma;
        let lowered = 1.0 - down;
        let rn = (next_sigma * next_sigma - down * down * kept * kept / (lowered * lowered)).max(0.0).sqrt();
        ((kept / lowered) as f32, rn as f32)
    } else {
        (1.0_f32, 0.0_f32)
    };
    for i in 0..sample.len() {
        let m = mask[i];
        if m == 0.0 {
            sample[i] = clean[i];
            continue;
        }
        let denoised = clean[i] + m * ((sample[i] - velocity[i] * s) - clean[i]);
        let stepped = ratio * sample[i] + one_minus_ratio * denoised;
        sample[i] = if eta > 0.0 && let Some(z) = noise {
            clean[i] + m * ((scale_kept * stepped + z[i] * renoise_sigma) - clean[i])
        } else {
            stepped
        };
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Ltx25GuidanceConfig {
    pub video_cfg_scale: f32,
    pub audio_cfg_scale: f32,
    pub video_stg_scale: f32,
    pub audio_stg_scale: f32,
    pub video_modality_scale: f32,
    pub audio_modality_scale: f32,
}

impl Ltx25GuidanceConfig {
    pub fn distilled() -> Self {
        Self {
            video_cfg_scale: 1.0,
            audio_cfg_scale: 1.0,
            video_stg_scale: 0.0,
            audio_stg_scale: 0.0,
            video_modality_scale: 1.0,
            audio_modality_scale: 1.0,
        }
    }

    pub fn dev_default() -> Self {
        Self {
            video_cfg_scale: 3.0,
            audio_cfg_scale: 7.0,
            video_stg_scale: 1.0,
            audio_stg_scale: 0.0,
            video_modality_scale: 3.0,
            audio_modality_scale: 3.0,
        }
    }

    pub fn needs_uncond_pass(&self) -> bool {
        (self.video_cfg_scale - 1.0).abs() > 1e-6 || (self.audio_cfg_scale - 1.0).abs() > 1e-6
    }

    pub fn needs_stg_pass(&self) -> bool {
        self.video_stg_scale.abs() > 1e-6 || self.audio_stg_scale.abs() > 1e-6
    }

    pub fn needs_modality_pass(&self) -> bool {
        (self.video_modality_scale - 1.0).abs() > 1e-6 || (self.audio_modality_scale - 1.0).abs() > 1e-6
    }
}

#[allow(clippy::too_many_arguments)]
pub fn combine_ltx25_guidance(
    cond: &[f32],
    uncond: Option<&[f32]>,
    stg_pred: Option<&[f32]>,
    isolated_pred: Option<&[f32]>,
    cfg_scale: f32,
    stg_scale: f32,
    modality_scale: f32,
    out: &mut [f32],
) {
    assert_eq!(cond.len(), out.len());
    for i in 0..cond.len() {
        let c = cond[i];
        let mut v = c;
        if let Some(u) = uncond {
            v += (cfg_scale - 1.0) * (c - u[i]);
        }
        if let Some(s) = stg_pred {
            v += stg_scale * (c - s[i]);
        }
        if let Some(iso) = isolated_pred {
            v += (modality_scale - 1.0) * (c - iso[i]);
        }
        out[i] = v;
    }
}

// ============================================================================
// LTX-2.5 Model Topology (Single Source of Truth via `WeightLoader::manifest`)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ltx25BlockPlan {
    pub block_index: usize,
    pub name: String,
    pub estimated_ms: f64,
    pub ops: Vec<BlockKernelOp>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Ltx25TierPlan {
    pub tier_gib: f64,
    pub lane: QuantLane,
    pub pinned_bytes: u64,
    pub block_count: usize,
    pub max_block_bytes: u64,
    pub total_weight_bytes: u64,
    pub activation_bytes: u64,
    pub budget: VmmBudget,
    pub schedule: BlockStreamSchedule,
    pub verification: ScheduleVerification,
}

#[derive(Debug, Clone)]
pub struct Ltx25Model {
    pub config: Ltx25Config,
}

impl Ltx25Model {
    pub fn new(config: Ltx25Config) -> Self {
        Self { config }
    }

    pub fn ltx25_22b() -> Self {
        Self::new(Ltx25Config::ltx25_22b())
    }

    pub fn from_component(component: &Component) -> Result<Self> {
        Ok(Self::new(Ltx25Config::from_component(component)?))
    }

    /// Single-source-of-truth weight manifest derived directly from `Ltx25Weights::load`.
    pub fn manifest(&self) -> WeightManifest {
        let loader = WeightLoader::manifest();
        runner::Ltx25Weights::load(&self.config, &loader).expect("valid Ltx25Config manifest");
        loader.finish_manifest()
    }

    pub fn variant_name(&self) -> String {
        match self.config.variant {
            Ltx25Variant::Ltx25_22B => "ltx-2.5-22b".into(),
            Ltx25Variant::Custom => format!(
                "ltx-2.5-custom-{}l-v{}-a{}",
                self.config.num_layers,
                self.config.video_dim(),
                self.config.audio_dim(),
            ),
        }
    }

    pub fn component_name(&self) -> &'static str {
        "transformer"
    }

    pub fn class_names(&self) -> &'static [&'static str] {
        &["LTX2VideoTransformer3DModel"]
    }

    pub fn expected_tensors(&self) -> Vec<Ltx25ExpectedTensor> {
        self.manifest()
            .to_expected_tensors()
            .into_iter()
            .map(|t| Ltx25ExpectedTensor {
                key: t.key,
                shape: t.shape,
                quantizable: t.quantizable,
                optional: t.optional,
            })
            .collect()
    }

    pub fn block_groups(&self) -> Vec<Ltx25BlockGroup> {
        self.manifest()
            .to_block_group_specs()
            .into_iter()
            .map(|g| Ltx25BlockGroup {
                name: g.name,
                kind: match g.kind {
                    BlockGroupKind::PinnedShared => Ltx25BlockGroupKind::PinnedShared,
                    BlockGroupKind::StreamedBlock => Ltx25BlockGroupKind::StreamedBlock,
                },
                tensor_keys: g.tensor_keys,
            })
            .collect()
    }

    pub fn estimate_activation_bytes_av(
        &self,
        batch: u32,
        video_tokens: usize,
        audio_tokens: usize,
        text_tokens: usize,
        mod_frames: usize,
    ) -> u64 {
        let (b, tv, ta, tt, mf) = (
            u64::from(batch.max(1)),
            video_tokens as u64,
            audio_tokens as u64,
            text_tokens as u64,
            mod_frames.max(1) as u64,
        );
        let (vd, ad) = (self.config.video_dim(), self.config.audio_dim());
        b * tv * (7 * vd + self.config.video_ff_dim()) * 2
            + b * ta * (7 * ad + self.config.audio_ff_dim()) * 2
            + b * tt * (vd + ad) * 4
            + b * mf * (9 * vd + 9 * ad) * 4
            + (tv * (vd / 2 + ad / 2) + ta * ad) * 8
            + 32 * 1024 * 1024
    }

    pub fn estimate_region_bytes_for_lane(&self, lane: QuantLane) -> (u64, u64) {
        let manifest = self.manifest();
        let bytes_of = |w: &strassen::weights::ExpectedWeight| -> u64 {
            let elems = w.shape.numel().unwrap_or(0) as u64;
            let raw = match ltx25_tensor_lane(lane, &w.key) {
                QuantLane::Bf16 | QuantLane::Fp16 => elems * 2,
                QuantLane::Int8ConvRot | QuantLane::Fp8Rowwise | QuantLane::Fp8Tensorwise => {
                    elems + w.shape.as_slice().first().copied().unwrap_or(1) as u64 * 4
                }
                QuantLane::Nvfp4 | QuantLane::SvdqNvfp4 | QuantLane::W4A8ConvRot => {
                    elems / 2 + elems / 16 + w.shape.as_slice().first().copied().unwrap_or(1) as u64 * 4
                }
                _ => elems * 2,
            };
            (raw + 255) & !255
        };
        let pinned: u64 = manifest.weights.iter().filter(|w| w.group == "pinned_shared").map(bytes_of).sum();
        let block: u64 = manifest.weights.iter().filter(|w| w.group == "transformer_blocks.0").map(bytes_of).sum();
        (pinned, block)
    }

    pub fn block_kernel_plan(
        &self,
        block_index: usize,
        video_tokens: usize,
        audio_tokens: usize,
        lane: QuantLane,
    ) -> Ltx25BlockPlan {
        let vd = self.config.video_dim() as usize;
        let ad = self.config.audio_dim() as usize;
        let (v_ff, a_ff) = (self.config.video_ff_dim() as usize, self.config.audio_ff_dim() as usize);
        let (vh, vhd) = (self.config.num_attention_heads as usize, self.config.attention_head_dim as usize);
        let (ah, ahd) = (self.config.audio_num_attention_heads as usize, self.config.audio_attention_head_dim as usize);
        let p = format!("transformer_blocks.{block_index}");
        let fused = !matches!(lane, QuantLane::Bf16 | QuantLane::Fp16);
        let lin = |label: &str, suf: &str, inf: usize, outf: usize| {
            let key = format!("{p}.{suf}");
            let eff = ltx25_tensor_lane(lane, &key);
            BlockKernelOp::Linear { label: label.into(), weight_key: key, in_features: inf, out_features: outf, lane: eff }
        };
        Ltx25BlockPlan {
            block_index,
            name: p.clone(),
            estimated_ms: 9.0,
            ops: vec![
                BlockKernelOp::ModulatedNorm { label: "video_rms_adaln_attn1".into(), hidden_dim: vd, fused_with_quant: fused },
                lin("video_attn1_q", "attn1.to_q.weight", vd, vd),
                lin("video_attn1_k", "attn1.to_k.weight", vd, vd),
                lin("video_attn1_v", "attn1.to_v.weight", vd, vd),
                BlockKernelOp::QkRmsNormRope { label: "video_attn1_qk_rms_split_rope".into(), heads: vh, head_dim: vhd, interleaved: false },
                BlockKernelOp::Attention { label: "video_self_attn".into(), heads: vh, head_dim: vhd, seq_len: video_tokens },
                lin("video_attn1_out", "attn1.to_out.0.weight", vd, vd),
                BlockKernelOp::ModulatedNorm { label: "audio_rms_adaln_attn1".into(), hidden_dim: ad, fused_with_quant: fused },
                lin("audio_attn1_q", "audio_attn1.to_q.weight", ad, ad),
                lin("audio_attn1_k", "audio_attn1.to_k.weight", ad, ad),
                lin("audio_attn1_v", "audio_attn1.to_v.weight", ad, ad),
                BlockKernelOp::QkRmsNormRope { label: "audio_attn1_qk_rms_split_rope".into(), heads: ah, head_dim: ahd, interleaved: false },
                BlockKernelOp::Attention { label: "audio_self_attn".into(), heads: ah, head_dim: ahd, seq_len: audio_tokens },
                lin("audio_attn1_out", "audio_attn1.to_out.0.weight", ad, ad),
                lin("video_attn2_q", "attn2.to_q.weight", vd, vd),
                lin("video_attn2_out", "attn2.to_out.0.weight", vd, vd),
                lin("audio_attn2_q", "audio_attn2.to_q.weight", ad, ad),
                lin("audio_attn2_out", "audio_attn2.to_out.0.weight", ad, ad),
                lin("a2v_q", "audio_to_video_attn.to_q.weight", vd, ad),
                lin("a2v_out", "audio_to_video_attn.to_out.0.weight", ad, vd),
                lin("v2a_q", "video_to_audio_attn.to_q.weight", ad, ad),
                lin("v2a_out", "video_to_audio_attn.to_out.0.weight", ad, ad),
                lin("video_ff_in", "ff.net.0.proj.weight", vd, v_ff),
                lin("video_ff_out", "ff.net.2.weight", v_ff, vd),
                lin("audio_ff_in", "audio_ff.net.0.proj.weight", ad, a_ff),
                lin("audio_ff_out", "audio_ff.net.2.weight", a_ff, ad),
            ],
        }
    }

    pub fn plan_for_vram_tier(
        &self,
        vram_gib: f64,
        grid: &Ltx25LatentGrid,
        text_tokens: usize,
        lane: QuantLane,
    ) -> Result<Ltx25TierPlan> {
        let cap = (vram_gib * 1024.0 * 1024.0 * 1024.0) as u64;
        let (pinned_bytes, block_bytes) = self.estimate_region_bytes_for_lane(lane);
        let activation_bytes = self.estimate_activation_bytes_av(
            1,
            grid.video_tokens(),
            grid.audio_tokens(),
            text_tokens,
            grid.latent_frames,
        );
        let budget = VmmBudget::new(cap, pinned_bytes, activation_bytes)?;
        let specs: Vec<BlockGraphSpec> = (0..self.config.num_layers)
            .map(|idx| {
                let p = self.block_kernel_plan(idx, grid.video_tokens(), grid.audio_tokens(), lane);
                BlockGraphSpec {
                    block_index: p.block_index,
                    name: p.name,
                    region_bytes: block_bytes,
                    estimated_ms: p.estimated_ms,
                    ops: p.ops,
                }
            })
            .collect();
        let schedule = build_block_stream_schedule(&specs, &budget)?;
        let verification = verify_schedule(&schedule, &specs, &budget)?;
        Ok(Ltx25TierPlan {
            tier_gib: vram_gib,
            lane,
            pinned_bytes,
            block_count: self.config.num_layers,
            max_block_bytes: block_bytes,
            total_weight_bytes: pinned_bytes + block_bytes * (self.config.num_layers as u64),
            activation_bytes,
            budget,
            schedule,
            verification,
        })
    }
}

impl DitArchitecture for Ltx25Model {
    fn family(&self) -> &'static str {
        "ltx25"
    }

    fn variant_name(&self) -> String {
        Ltx25Model::variant_name(self)
    }

    fn component_name(&self) -> &'static str {
        Ltx25Model::component_name(self)
    }

    fn class_names(&self) -> &'static [&'static str] {
        Ltx25Model::class_names(self)
    }

    fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        self.manifest().to_expected_tensors()
    }

    fn block_groups(&self) -> Vec<BlockGroupSpec> {
        self.manifest().to_block_group_specs()
    }

    fn estimate_activation_bytes(&self, geom: &DenoiseGeometry) -> u64 {
        let pf = Ltx25LatentGrid::snap_frames_up(geom.frames.max(1));
        let lf = ((pf - 1) / LTX25_VAE_TEMPORAL_STRIDE + 1) as usize;
        let lh = (geom.height / LTX25_VAE_SPATIAL_STRIDE).max(1) as usize;
        let lw = (geom.width / LTX25_VAE_SPATIAL_STRIDE).max(1) as usize;
        self.estimate_activation_bytes_av(
            geom.batch,
            lf * lh * lw,
            audio_latent_frame_count(pf, LTX25_FPS),
            geom.text_tokens as usize,
            lf,
        )
    }

    fn default_schedule(&self, _geom: &DenoiseGeometry, steps: usize, turbo: bool) -> Vec<f64> {
        if turbo {
            build_ltx25_schedule(&Ltx25ScheduleKind::DistilledStage1)
        } else {
            build_ltx25_schedule(&Ltx25ScheduleKind::FullRectified { steps, shift: 1.0 })
        }
    }

    fn block_graph_spec(&self, block_index: usize, geom: &DenoiseGeometry, lane: QuantLane) -> BlockGraphSpec {
        let pf = Ltx25LatentGrid::snap_frames_up(geom.frames.max(1));
        let lf = ((pf - 1) / LTX25_VAE_TEMPORAL_STRIDE + 1) as usize;
        let lh = (geom.height / LTX25_VAE_SPATIAL_STRIDE).max(1) as usize;
        let lw = (geom.width / LTX25_VAE_SPATIAL_STRIDE).max(1) as usize;
        let plan = self.block_kernel_plan(
            block_index,
            lf * lh * lw,
            audio_latent_frame_count(pf, LTX25_FPS),
            lane,
        );
        BlockGraphSpec {
            block_index: plan.block_index,
            name: plan.name,
            region_bytes: 0,
            estimated_ms: plan.estimated_ms,
            ops: plan.ops,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use strassen::internal::graph::ResidencyMode;
    use tensorfs::format::{Body, ClassRef, Config, Dtype, Location, Tensor};

    use super::*;

    #[test]
    fn ltx25_22b_keys_and_shapes_match_tensorfs_family_100_percent() {
        let family_json: serde_json::Value =
            serde_json::from_str(include_str!("../../../tensorfs/families/ltx-2-5.json"))
                .expect("valid ltx-2-5.json family spec");
        let keys_arr = family_json["components"]["transformer"]["keys"]
            .as_array()
            .expect("transformer keys array");
        let mut canonical: BTreeMap<String, Vec<u64>> = BTreeMap::new();
        for entry in keys_arr {
            let pair = entry.as_array().unwrap();
            let name = pair[0].as_str().unwrap().to_owned();
            let shape: Vec<u64> = pair[1].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
            canonical.insert(name, shape);
        }

        let model = Ltx25Model::ltx25_22b();
        let expected = model.expected_tensors();
        assert_eq!(expected.len(), LTX25_TRANSFORMER_TENSOR_COUNT);
        assert_eq!(canonical.len(), expected.len());
        let rust_map: BTreeMap<String, Vec<u64>> =
            expected.into_iter().map(|t| (t.key, t.shape)).collect();
        assert_eq!(rust_map, canonical);

        let groups = model.block_groups();
        assert_eq!(groups.len(), 1 + 48);
        assert_eq!(groups[0].tensor_keys.len(), LTX25_PINNED_TENSOR_COUNT);
        for g in &groups[1..] {
            assert_eq!(g.tensor_keys.len(), LTX25_TENSORS_PER_BLOCK);
        }
        let grouped_count: usize = groups.iter().map(|g| g.tensor_keys.len()).sum();
        assert_eq!(grouped_count, LTX25_TRANSFORMER_TENSOR_COUNT);
    }

    #[test]
    fn from_component_infers_ltx25_22b_regardless_of_tensor_order() {
        let model = Ltx25Model::ltx25_22b();
        let base_tensors: Vec<Tensor> = model
            .expected_tensors()
            .into_iter()
            .map(|exp| Tensor {
                key: exp.key,
                dtype: Dtype::BF16,
                body: Body::Data(Location {
                    chunk: 0,
                    offset: 0,
                    length: Dtype::BF16.byte_len(&exp.shape).unwrap(),
                }),
                shape: exp.shape,
            })
            .collect();
        for reversed in [false, true] {
            let mut tensors = base_tensors.clone();
            if reversed {
                tensors.reverse();
            }
            let comp = Component {
                name: "transformer".into(),
                class: ClassRef::new("diffusers", "0.43.0", "LTX2VideoTransformer3DModel"),
                config: Config::new(),
                tensors,
                assets: BTreeMap::new(),
                config_file: None,
            };
            assert!(looks_like_ltx25_component(&comp));
            assert_eq!(Ltx25Config::from_component(&comp).unwrap(), Ltx25Config::ltx25_22b());
        }
    }

    #[test]
    fn quantization_policy_matches_packages_ltx25_quantize_py() {
        for pinned in [
            "proj_in.weight",
            "audio_proj_in.weight",
            "proj_out.weight",
            "audio_proj_out.weight",
            "time_embed.linear.weight",
            "av_cross_attn_video_scale_shift.linear.weight",
            "keyframes_abs_pos_embedding",
            "scale_shift_table",
        ] {
            assert_eq!(ltx25_tensor_lane(QuantLane::Int8ConvRot, pinned), QuantLane::Bf16);
            assert_eq!(ltx25_tensor_lane(QuantLane::Nvfp4, pinned), QuantLane::Bf16);
        }
        for keep_bf16 in [
            "transformer_blocks.0.attn1.to_gate_logits.weight",
            "transformer_blocks.0.attn1.to_q.bias",
            "transformer_blocks.0.attn1.norm_q.weight",
            "transformer_blocks.0.audio_attn1.norm_k.weight",
            "transformer_blocks.0.scale_shift_table",
            "transformer_blocks.0.video_a2v_cross_attn_scale_shift_table",
            "transformer_blocks.0.audio_ff.net.0.proj.bias",
        ] {
            assert_eq!(ltx25_tensor_lane(QuantLane::Int8ConvRot, keep_bf16), QuantLane::Bf16);
            assert_eq!(ltx25_tensor_lane(QuantLane::Fp8Rowwise, keep_bf16), QuantLane::Bf16);
        }
        for quant in [
            "transformer_blocks.12.attn1.to_q.weight",
            "transformer_blocks.12.attn2.to_out.0.weight",
            "transformer_blocks.12.audio_attn1.to_k.weight",
            "transformer_blocks.12.audio_attn2.to_v.weight",
            "transformer_blocks.12.audio_to_video_attn.to_q.weight",
            "transformer_blocks.12.video_to_audio_attn.to_out.0.weight",
            "transformer_blocks.12.ff.net.0.proj.weight",
            "transformer_blocks.12.ff.net.2.weight",
            "transformer_blocks.12.audio_ff.net.0.proj.weight",
            "transformer_blocks.12.audio_ff.net.2.weight",
        ] {
            assert_eq!(ltx25_tensor_lane(QuantLane::Int8ConvRot, quant), QuantLane::Int8ConvRot);
            assert_eq!(ltx25_tensor_lane(QuantLane::Fp8Rowwise, quant), QuantLane::Fp8Rowwise);
            assert_eq!(ltx25_tensor_lane(QuantLane::Nvfp4, quant), QuantLane::Nvfp4);
        }
        let model = Ltx25Model::ltx25_22b();
        let q_count = model.expected_tensors().iter().filter(|t| is_quantizable_ltx25_key(&t.key)).count();
        assert_eq!(q_count, 48 * 28);
    }

    #[test]
    fn video_and_audio_rope_match_diffusers_fractional_causal_math() {
        let cfg = Ltx25Config::ltx25_22b();
        let v_coords = prepare_video_coords(&cfg, 2, 2, 2, 24.0);
        assert_eq!(v_coords.len(), 8);
        assert!((v_coords[0][0][0] - 0.0).abs() < 1e-12);
        assert!((v_coords[0][0][1] - 1.0 / 24.0).abs() < 1e-12);
        assert!((v_coords[4][0][0] - 1.0 / 24.0).abs() < 1e-12);
        assert!((v_coords[4][0][1] - 9.0 / 24.0).abs() < 1e-12);
        assert_eq!(v_coords[0][1], [0.0, 32.0]);
        assert_eq!(v_coords[1][2], [32.0, 64.0]);

        let (v_cos, v_sin) = build_video_rope_tables(&cfg, 2, 2, 2, 24.0);
        assert_eq!(v_cos.len(), 8 * 2048);
        assert_eq!(v_sin.len(), 8 * 2048);
        assert_eq!((v_cos[0], v_cos[1], v_sin[0], v_sin[1]), (1.0, 1.0, 0.0, 0.0));
        assert!(v_cos.iter().all(|v| v.is_finite()) && v_sin.iter().all(|v| v.is_finite()));

        let a_coords = prepare_audio_coords(&cfg, 3, 0);
        assert!((a_coords[0][0] - 0.0).abs() < 1e-12);
        assert!((a_coords[0][1] - 0.01).abs() < 1e-12);
        assert!((a_coords[1][0] - 0.01).abs() < 1e-12);
        assert!((a_coords[1][1] - 0.05).abs() < 1e-12);

        let (a_cos, a_sin) = build_audio_rope_tables(&cfg, 3);
        assert_eq!(a_cos.len(), 3 * 1024);
        assert_eq!(a_sin.len(), 3 * 1024);
        let (ca_v_cos, _) = build_cross_attn_video_rope_tables(&cfg, 2, 2, 2, 24.0);
        let (ca_a_cos, _) = build_cross_attn_audio_rope_tables(&cfg, 3);
        assert_eq!(ca_v_cos.len(), 8 * 1024);
        assert_eq!(ca_a_cos.len(), 3 * 1024);
    }

    #[test]
    fn per_frame_modulation_and_retake_masks_match_se173() {
        let cfg = Ltx25Config::ltx25_22b();
        let grid = Ltx25LatentGrid::from_pixels(121, 704, 1280, 24.0).unwrap();
        assert_eq!((grid.latent_frames, grid.tokens_per_frame(), grid.video_tokens(), grid.audio_latent_frames), (16, 880, 14_080, 126));
        let i2v = PerFrameModulationPlan::image_to_video(&grid, 0.975, 1000.0);
        assert_eq!((i2v.mod_rows, i2v.rows_per_frame, i2v.frame_timesteps[0]), (16, 880, 0.0));
        assert!((i2v.frame_timesteps[1] - 975.0).abs() < 1e-4);
        assert!(i2v.mark_first_frame_keyframe);
        assert!((i2v.memory_reduction_factor(grid.video_tokens()) - 880.0).abs() < 1e-6);

        let retake = PerFrameModulationPlan::retake(&cfg, &grid, Some((1.0, 2.0)), Some((1.0, 2.0)), 1.0);
        assert_eq!(retake.frame_timesteps[0], 0.0);
        assert!(retake.frame_timesteps.contains(&1000.0));
        assert_eq!((retake.video_sigma, retake.audio_sigma), (1000.0, 1000.0));
    }

    #[test]
    fn distilled_scheduler_masked_euler_and_guidance_math() {
        let s1 = build_ltx25_schedule(&Ltx25ScheduleKind::DistilledStage1);
        assert_eq!((s1.len(), s1[0], *s1.last().unwrap()), (9, 1.0, 0.0));
        for w in s1.windows(2) {
            assert!(w[0] > w[1]);
        }
        assert_eq!(
            build_ltx25_schedule(&Ltx25ScheduleKind::DistilledRefine),
            vec![0.909375, 0.725, 0.421875, 0.0]
        );

        let clean = [42.0_f32, 0.25];
        let x1 = [42.0_f32, -0.75];
        let velocity = [999.0_f32, x1[1] - clean[1]];
        let mask = [0.0_f32, 1.0];
        let mut x = x1;
        for w in s1.windows(2) {
            ltx25_euler_step_masked(&mut x, &velocity, &clean, &mask, w[0], w[1], 0.0, None);
        }
        assert_eq!(x[0], 42.0);
        assert!((x[1] - clean[1]).abs() < 1e-5);

        let mut out = [0.0_f32; 2];
        combine_ltx25_guidance(
            &[2.0, -1.0],
            Some(&[1.0, 0.0]),
            Some(&[1.5, -0.5]),
            Some(&[1.0, -1.0]),
            3.0,
            1.0,
            3.0,
            &mut out,
        );
        assert!((out[0] - 6.5).abs() < 1e-6);
        assert!((out[1] - (-3.5)).abs() < 1e-6);
    }

    #[test]
    fn vmm_block_group_decomposition_verifies_across_all_gpu_tiers() {
        let model = Ltx25Model::ltx25_22b();
        let grid = Ltx25LatentGrid::from_pixels(49, 320, 512, 24.0).unwrap();
        for &tier_gib in &LTX25_GPU_TIERS_GIB {
            let lane = if tier_gib <= 8.0 { QuantLane::Int8ConvRot } else { QuantLane::Bf16 };
            let plan = model.plan_for_vram_tier(tier_gib, &grid, 128, lane).unwrap();
            assert!(plan.verification.zero_budget_overflow);
            assert!(plan.verification.zero_use_before_ready);
            assert!(plan.verification.wddm_safe);
            assert_eq!(plan.verification.blocks_launched, 48);
            if tier_gib >= 141.0 {
                assert_eq!(plan.schedule.mode, ResidencyMode::FullResident);
            } else if tier_gib <= 24.0 {
                assert_ne!(plan.schedule.mode, ResidencyMode::FullResident);
            }
        }
    }
}
