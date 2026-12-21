//! Ideogram 4.6 dev (`ideogram-ai/Ideogram-4.6-dev`) 9.282B 34-layer single-stream DiT,
//! FP64 3D interleaved MRoPE (`IMAGE_POSITION_OFFSET = 65536`, `SplitHalf`), `(ph, pw, C=32)` 2×2
//! output & 4×4 reference patchification with hardcoded `LATENT_SHIFT` / `LATENT_SCALE`, 12-step
//! CFG-free logit-normal Euler sampler (`V4_6_TURBO_12`), pure-Rust pixel-space `diff_snapback`
//! editing, and shared `AutoencoderKLFlux2` (`Flux2Vae`), authored directly on `strassen::author`
//! + `strassen::exec::CudaExecBackend` + `OomStepDownRunner`.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod config;
pub mod dit;
pub mod pipeline;
pub mod plugin;
pub mod snapback;

#[cfg(test)]
mod tests;

pub use config::{
    IDEOGRAM46_ADALN_DIM, IDEOGRAM46_DEFAULT_ALPHA, IDEOGRAM46_DEFAULT_MU, IDEOGRAM46_DEFAULT_STD,
    IDEOGRAM46_DEFAULT_STEPS, IDEOGRAM46_EMB_DIM, IDEOGRAM46_EXPECTED_TRANSFORMER_FUSED_TENSORS,
    IDEOGRAM46_EXPECTED_TRANSFORMER_TENSORS, IDEOGRAM46_EXPECTED_VAE_TENSORS,
    IDEOGRAM46_FINAL_NORM_EPS, IDEOGRAM46_IMAGE_POSITION_OFFSET, IDEOGRAM46_IN_CHANNELS,
    IDEOGRAM46_INTERMEDIATE_SIZE, IDEOGRAM46_KNOWN_RESOLUTION, IDEOGRAM46_LATENT_SCALE,
    IDEOGRAM46_LATENT_SHIFT, IDEOGRAM46_LLM_FEATURES_DIM, IDEOGRAM46_LLM_LAYER_DIM,
    IDEOGRAM46_LLM_NORM_EPS, IDEOGRAM46_LOGSNR_MAX, IDEOGRAM46_LOGSNR_MIN,
    IDEOGRAM46_MAX_ASPECT_RATIO, IDEOGRAM46_MAX_IMAGE_PIXELS, IDEOGRAM46_MAX_IMAGE_SIDE,
    IDEOGRAM46_MAX_REFERENCE_PIXELS, IDEOGRAM46_MAX_REFERENCE_TOKENS, IDEOGRAM46_MAX_TEXT_TOKENS,
    IDEOGRAM46_MIN_IMAGE_SIDE, IDEOGRAM46_MROPE_SECTION, IDEOGRAM46_NORM_EPS,
    IDEOGRAM46_NUM_HEADS, IDEOGRAM46_NUM_LAYERS, IDEOGRAM46_PATCH_SIZE, IDEOGRAM46_PIXEL_STRIDE,
    IDEOGRAM46_QWEN3_VL_ACTIVATION_LAYERS, IDEOGRAM46_QWEN3_VL_MAX_LAYER,
    IDEOGRAM46_REF_IN_CHANNELS, IDEOGRAM46_REF_PATCH_SIZE, IDEOGRAM46_REF_PIXEL_STRIDE,
    IDEOGRAM46_ROPE_THETA, IDEOGRAM46_VAE_CHANNELS, IDEOGRAM46_VAE_SCALE_FACTOR,
    INPUT_IMAGE_LATENT_INDICATOR, Ideogram46Config, Ideogram46Model, Ideogram46Variant,
    LLM_TOKEN_INDICATOR, LogitNormalSchedule, OUTPUT_IMAGE_INDICATOR, SEQUENCE_PADDING_INDICATOR,
    check_image_size, ideogram46_format_prompt, ideogram46_tensor_lane,
    looks_like_ideogram46_component, ndtri_f64, snap_reference_size, snapped_reference_tokens,
    v4_6_turbo_12_timesteps, verify_manifest_bijection, verify_manifest_bijection_fused,
};
pub use dit::{
    Ideogram46IndicatorBytes, Ideogram46WeightSource, build_ideogram46_checkpoint_source,
    compute_ideogram46_indicators_from_f32, compute_ideogram46_indicators_from_source,
    derive_manifest_from_author_forward, ideogram46_compute_mrope_cos_sin,
    ideogram46_conditioning_forward, ideogram46_encode_mrope_cos_sin_f32,
    ideogram46_final_layer_forward, ideogram46_full_forward, ideogram46_output_position_ids,
    ideogram46_reference_position_ids, ideogram46_sequence_position_ids,
    ideogram46_sinusoidal_embedding_bytes, ideogram46_sinusoidal_embedding_f32,
    ideogram46_step_forward, populate_synthetic_ideogram46_weights,
    record_ideogram46_conditioning_graph, record_ideogram46_final_layer_graph,
    record_ideogram46_full_graph, record_ideogram46_step_graph,
};
pub use pipeline::{
    Ideogram46DenoiseConditioning, Ideogram46DenoiseOutput, Ideogram46Flux2VaeBnStats,
    Ideogram46GenerateOutput, Ideogram46GenerateParams, Ideogram46Pipeline,
    Ideogram46ReferenceLatent, flux2_tokens_to_ideogram46_ref_f32,
    ideogram46_patchify_ref_norm_f32, ideogram46_tokens_to_flux2_bf16,
    ideogram46_unpatchify_denorm_f32, resize_rgb8_bicubic,
};
pub use plugin::{
    IDEOGRAM46_DEFAULT_MEGAPIXELS, Ideogram46Plugin, Ideogram46Session, default_guidance,
    default_steps, ideogram46_text_encode_request, resolve_ideogram_4_6_size,
};
pub use snapback::{
    SNAPBACK_DEFAULT_BLUR, SNAPBACK_DEFAULT_CHANGE_THR, SNAPBACK_DEFAULT_FEATHER, SnapbackParams,
    diff_snapback,
};
pub use strassen_components::vae::autoencoder_kl::{DecodedFlux2Image, Flux2Vae};
