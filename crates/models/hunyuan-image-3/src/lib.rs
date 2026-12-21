//! Pure-Rust Strassen implementation of **`Hunyuan-Image-3`** (`ModelFamily::HunyuanImage3`)
//! on `strassen::author::Net` + `CudaExecBackend` + `OomStepDownRunner`:
//! - 83B 64-expert MoE Transformer (`32` layers, `32Q:8KV`, `rms_norm_eps=1e-5`, KV-group
//!   interleaved `qkv_proj`, 2D RoPE strictly BEFORE Q/K RMSNorm, hybrid segment attention with
//!   zero 4D mask kernel, single-expert streamed execution so at most ONE 72 MiB expert enters VRAM)
//! - `SigLIP2-SO400M-NaFlex` vision tower (27 layers, `head_dim=72`, FP32 antialiased bilinear
//!   positional embedding resize, valid-prefix attention) + `LightProjector`
//! - `AutoencoderKLConv3D` 32-channel 16× spatial / 4× temporal DCAE VAE (zero `Permute`, C1
//!   raised-cosine tiled encode/decode)
//! - `UNetDown` / `UNetUp` + `TimestepEmbedder` (exact GELU + exact F32 AdaGN)
//! - Pure-Rust `strassen::tokenizer::Tokenizer`, `StageTransition` + `ConditionalSliceVocab`
//!   logits processors, and `FlowMatchDiscreteSampler(shift=3.0)` for both Instruct-Distil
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
    default_guidance, default_steps, looks_like_hunyuan_image_3_component, parse_aspect_ratio_wh,
    resolve_hunyuan_image_3_size,
};
pub use moe_transformer::{
    AttnSegment, HUNYUAN_ROPE_NTK_ALPHA, HUNYUAN_ROPE_NTK_BETA, HunyuanKvCache, MOE_TOKEN_CHUNK,
    MoeChunkSchedule, RopeImageSlice, RopeTablesF32, RoutingStats, build_2d_rope_positions,
    build_2d_rope_table_f32, build_2d_rope_table_scaled_f32, build_attn_segments,
    record_hunyuan_expert_graph, record_hunyuan_layer_dense_graph, record_hunyuan_lm_head_graph,
    record_hunyuan_qkv_rope_norm_graph, record_hunyuan_segmented_attention_graph,
    route_moe_topk_f32,
};
pub use pipeline::{
    BuiltSequence, ConditionalSliceVocabProcessor, EncodedReferenceImage, FlowMatchDiscreteSampler,
    FlowMatchDiscreteScheduler, HUNYUAN_HIRES_DISTIL_STEPS, HUNYUAN_HIRES_DISTIL_T_START,
    HUNYUAN_HIRES_FULL_HIFLOW_LAMBDA0, HUNYUAN_HIRES_HIFLOW_T_END, HUNYUAN_HIRES_INSTRUCT_STEPS,
    HUNYUAN_HIRES_INSTRUCT_T_START, HUNYUAN_HIRES_THRESHOLD_MP, HUNYUAN_HIRES_TILE_LATENT,
    HUNYUAN_HIRES_TILE_OVERLAP_LATENT, HUNYUAN_HIRES_TILED_HIFLOW_LAMBDA0, HUNYUAN_MAX_MEGAPIXELS,
    HUNYUAN_MIN_MEGAPIXELS, HUNYUAN_TILED_THRESHOLD_MP, HunyuanGenerateOptions,
    HunyuanGenerateOutput, HunyuanImage3Pipeline, HunyuanParityTaps, HunyuanPictureInput,
    HunyuanSpecialTokens, HunyuanWeightSource, SeededRng, SequenceMode, StageTransitionProcessor,
    UNIFIED_SYSTEM_PROMPT_EN, accumulate_tiled_velocity_f64, build_multimodal_sequence,
    compute_hires_canvas_size, derive_manifest_from_author_forwards, extract_chw_tile,
    extract_recaption, populate_synthetic_hunyuan_weights, sample_next_token,
};
pub use plugin::{
    HunyuanImage3Plugin, HunyuanImage3Session, resolve_hunyuan_effective_target_size,
};
pub use siglip2::{
    Siglip2PreprocessedImage, na_flex_patch_grid, preprocess_siglip2_image,
    record_siglip2_vision_graph, resize_chw_bilinear_antialias, resize_siglip2_pos_embed,
};
pub use unet_proj::{
    TIMESTEP_FREQ_DIM, TIMESTEP_MAX_PERIOD, one_f32_bytes, record_final_layer_graph,
    record_image_heads_manifest_graph, record_patch_embed_graph, record_timestep_embedder_graph,
    sinusoidal_timestep_embedding, timestep_embedder_net, unet_down_net, unet_res_block_2d_net,
    unet_up_net,
};
pub use vae::{
    HUNYUAN_VAE_TILE_LATENT, HUNYUAN_VAE_TILE_OVERLAP_LATENT,
    record_hunyuan_vae_decoder_post_graph, record_hunyuan_vae_decoder_pre_graph,
    record_hunyuan_vae_encoder_post_graph, record_hunyuan_vae_encoder_pre_graph,
    single_head_sdpa_bcs_bytes,
};
