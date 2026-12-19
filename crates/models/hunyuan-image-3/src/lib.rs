//! Pure-Rust Strassen implementation of **`Hunyuan-Image-3`** (`ModelFamily::HunyuanImage3`,
//! `#4314`):
//! - 83B 64-expert MoE Transformer (`32` layers, `32Q:8KV`, `rms_norm_eps=1e-5`, KV-group
//!   interleaved `qkv_proj`, 2D RoPE strictly BEFORE Q/K RMSNorm, hybrid segment attention with
//!   zero 4D mask kernel, `ExpertBank` 2,048 individual per-expert streaming regions)
//! - `SigLIP2-SO400M-NaFlex` vision tower (27 layers, `head_dim=72`, FP32 antialiased bilinear
//!   positional embedding resize, valid-prefix attention) + `LightProjector`
//! - `AutoencoderKLConv3D` 32-channel 16× spatial / 4× temporal DCAE VAE (stage-scoped encoder &
//!   decoder, `mid.attn_1` via `tiled_single_head_sdpa_bf16`)
//! - `UNetDown` / `UNetUp` + `TimestepEmbedder` (GELU)
//! - Pure-Rust `strassen::tokenizer::Tokenizer`, `StageTransition` + `ConditionalSliceVocab`
//!   logits processors, and `FlowMatchDiscreteScheduler(shift=3.0)` for both Instruct-Distil
//!   (8-step MeanFlow, CFG-free) and Instruct (50-step CFG=2.5).

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

pub mod config;
pub mod moe_transformer;
pub mod pipeline;
pub mod plugin;
pub mod siglip2;
pub mod unet_proj;
pub mod vae;

#[cfg(test)]
mod tests;

pub use config::{
    COMPONENT_NAME, HUNYUAN_BASE_KEY_COUNT, HUNYUAN_DEFAULT_GUIDANCE, HUNYUAN_DISTIL_KEY_COUNT,
    HUNYUAN_DISTIL_STEPS, HUNYUAN_FLOW_SHIFT, HUNYUAN_INSTRUCT_STEPS, HUNYUAN_MAX_NEW_TOKENS,
    HUNYUAN_MAX_PICTURES, HUNYUAN_THINK_TEMPERATURE, HUNYUAN_THINK_TOP_K, HUNYUAN_THINK_TOP_P,
    HunyuanImage3Config, HunyuanImage3Model, LightProjectorConfig, Resolution, ResolutionGroup,
    SIGLIP2_UNUSED_HEAD_KEYS, Siglip2Config, UNUSED_VISION_HEAD_KEYS, Vae3dConfig,
    build_hunyuan_step_tape, default_guidance, default_steps,
    looks_like_hunyuan_image_3_component, parse_aspect_ratio_wh, resolve_hunyuan_image_3_size,
};
pub use moe_transformer::{
    AttnSegment, HUNYUAN_ROPE_NTK_ALPHA, HUNYUAN_ROPE_NTK_BETA, HunyuanDecoderDense,
    HunyuanDecoderLayerDense, HunyuanExpert, HunyuanImage3Transformer, HunyuanKvCache,
    RopeImageSlice, RoutingStats, build_2d_rope_positions, build_2d_rope_table,
    build_2d_rope_table_scaled, build_attn_segments,
};
pub use pipeline::{
    BuiltSequence, ConditionalSliceVocabProcessor, EncodedReferenceImage,
    FlowMatchDiscreteScheduler, HUNYUAN_HIRES_DISTIL_STEPS, HUNYUAN_HIRES_DISTIL_T_START,
    HUNYUAN_HIRES_FULL_HIFLOW_LAMBDA0, HUNYUAN_HIRES_HIFLOW_T_END, HUNYUAN_HIRES_INSTRUCT_STEPS,
    HUNYUAN_HIRES_INSTRUCT_T_START, HUNYUAN_HIRES_THRESHOLD_MP, HUNYUAN_HIRES_TILE_LATENT,
    HUNYUAN_HIRES_TILE_OVERLAP_LATENT, HUNYUAN_HIRES_TILED_HIFLOW_LAMBDA0, HUNYUAN_MAX_MEGAPIXELS,
    HUNYUAN_MIN_MEGAPIXELS, HUNYUAN_TILED_THRESHOLD_MP, HunyuanGenerateOptions,
    HunyuanGenerateOutput, HunyuanImage3Pipeline, HunyuanNoiseSource, HunyuanParityTaps,
    HunyuanPictureInput, HunyuanSpecialTokens, SeededRng, SequenceMode, StageTransitionProcessor,
    UNIFIED_SYSTEM_PROMPT_EN, accumulate_tiled_velocity_f64, build_multimodal_sequence,
    compute_hires_canvas_size, extract_chw_tile, extract_recaption, sample_next_token,
};
pub use plugin::{
    HunyuanGenerateInputs, HunyuanGenerateInputsFields, HunyuanGenerateTurboInputs,
    HunyuanGenerateTurboInputsFields, HunyuanImage3Plugin, HunyuanImage3Session,
    HunyuanImageInputs, HunyuanImageInputsFields, HunyuanThinkInputs, HunyuanThinkInputsFields,
    build_hunyuan_graph_key, resolve_hunyuan_effective_target_size,
};
pub use siglip2::{
    LightProjector, Siglip2EncoderLayer, Siglip2PreprocessedImage, Siglip2VisionInner,
    Siglip2VisionTower, na_flex_patch_grid, preprocess_siglip2_image,
    resize_chw_bilinear_antialias, resize_siglip2_pos_embed,
};
pub use unet_proj::{
    HunyuanImageHeads, HunyuanImageHeadsInner, TimestepEmbedder, UNetDown, UNetUp, UnetResBlock2d,
    sinusoidal_timestep_embedding,
};
pub use vae::{
    AttnBlock3d, DownsampleDcae, HUNYUAN_VAE_TILE_LATENT, HUNYUAN_VAE_TILE_OVERLAP_LATENT,
    HunyuanVaeDecoder, HunyuanVaeDecoderInner, HunyuanVaeEncoder, HunyuanVaeEncoderInner,
    ResnetBlock3d, UpsampleDcae,
};
