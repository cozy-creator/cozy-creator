//! Zero-Python Anima Base 1.0 (`circlestone-labs/anima@1.0.0`) authored directly on
//! `strassen::author` + `strassen::exec::CudaExecBackend` + `OomStepDownRunner`.
//!
//! Strictly `#![forbid(unsafe_code)]` and `#![deny(unreachable_pub)]`:
//! - [`config`]: [`AnimaConfig`] (567-tensor `CosmosTransformer3DModel`),
//!   [`AnimaTextConditionerConfig`] (118-tensor `AnimaTextConditioner`), `DitArchitecture`
//!   contract for `ModelFamily::Anima`, `cozytensors/1` detection, and quant-lane rules.
//! - [`conditioner`]: [`AnimaTextConditioner`] — host T5 token embedding gather, 1D SplitHalf
//!   RoPE on both target and source sequences, 6 self+cross+exact-`GeluErf` blocks, `out_proj +
//!   RMSNorm(1e-6)`, right zero-pad to `>= 512`.
//! - [`model`]: [`CosmosTransformer3DModel`] — zero padding channel concat, `patch_embed.proj`,
//!   `CosmosEmbedding`, 3D SplitHalf NTK RoPE (`rope_scale=[1,4,4]`, `dims=[44,42,42]`),
//!   28 `CosmosTransformerBlock`s (3× `CosmosAdaLayerNormZero` + self/cross-attn + exact
//!   `GeluErf` MLP), asymmetric unpatchify `(p_h=2, p_w=2, p_t=1, C=16)`, optional FBCache.
//! - [`pipeline`]: [`AnimaPipeline`] — fixed `shift=3.0` flow-match Euler scheduler, strict-FP32
//!   latents, CFG interval `[0.15, 0.70)`, img2img (`strength=0.9`), rectified-flow feathered
//!   inpainting (`_GROW=16, _FADE=8, _FREED=0.5`), `QwenImageRgb` VAE, caller LoRAs, and
//!   lossless WebP / PNG encoding.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod conditioner;
pub mod config;
pub mod model;
pub mod pipeline;
pub mod plugin;

pub use conditioner::{
    AnimaTextConditioner, anima_conditioner_forward, compute_1d_rope_cos_sin_f32,
    derive_conditioner_manifest_from_author_forward, record_anima_conditioner_graph,
};
pub use config::{
    ANIMA_CARD_NEGATIVE, ANIMA_CONDITIONER_COMPONENT, ANIMA_CONDITIONER_EXPECTED_TENSORS,
    ANIMA_DEFAULT_CFG_INTERVAL_START, ANIMA_DEFAULT_CFG_INTERVAL_STOP, ANIMA_DEFAULT_GUIDANCE,
    ANIMA_DEFAULT_MEGAPIXELS, ANIMA_DEFAULT_STEPS, ANIMA_DEFAULT_STRENGTH,
    ANIMA_DIT_EXPECTED_TENSORS, ANIMA_INPAINT_FADE_PX, ANIMA_INPAINT_FREED_SIGMA,
    ANIMA_INPAINT_GROW_PX, ANIMA_MAX_GUIDANCE, ANIMA_MAX_MEGAPIXELS, ANIMA_MAX_SIDE,
    ANIMA_MAX_STEPS, ANIMA_MAX_TEXT_TOKENS, ANIMA_MIN_CONDITIONER_SEQ_LEN, ANIMA_MIN_GUIDANCE,
    ANIMA_MIN_MEGAPIXELS, ANIMA_MIN_STEPS, ANIMA_NUM_TRAIN_TIMESTEPS, ANIMA_PATCH_PX,
    ANIMA_SCHEDULER_SHIFT, ANIMA_SIZE_GRID, ANIMA_TRANSFORMER_COMPONENT,
    ANIMA_VAE_EXPECTED_TENSORS, AnimaConfig, AnimaModel, AnimaTextConditionerConfig,
    anima_quantizable_for_lane, anima_vae_config, default_guidance, default_steps,
    looks_like_anima_component, looks_like_anima_conditioner_component, resolve_anima_size,
};
pub use model::{
    AnimaWeightSource, CosmosTransformer3DModel, FirstBlockCacheState,
    compute_cosmos_3d_rope_cos_sin, cosmos_block0_forward, cosmos_dit_forward, cosmos_head_forward,
    cosmos_tail_and_head_forward, cosmos_timestep_sinusoidal_bytes,
    derive_cosmos_manifest_from_author_forward, encode_cosmos_3d_rope_f32,
    patchify_cosmos_latents_f32, populate_synthetic_cosmos_weights, record_cosmos_dit_graph,
    unpatchify_cosmos_latents_f32,
};
pub use pipeline::{
    AnimaGenerateParams, AnimaInpaintInput, AnimaOutput, AnimaParityTaps, AnimaPipeline,
    AnimaSchedule, AnimaStartImage, AnimaVae, cfg_active_at_step, denormalize_latents_nchw_f32,
};
pub use plugin::{AnimaPlugin, AnimaSession, anima_text_encode_request};
