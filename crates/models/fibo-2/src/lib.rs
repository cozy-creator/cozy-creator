//! Bria Fibo 2.0 (Dev & Edit Turbo) single-stream DiT (`BriaFibo2Transformer2DModel`),
//! 2-layer Perceiver Resampler, 2-layer noise refiner, 44 main blocks with 5 sparse gated
//! cross-attention injection blocks (`{6, 14, 22, 30, 38}`), 3D interleaved RoPE, structured
//! JSON caption & upsampler cleaner, `BriaFibo2ImageProcessor`, pure-Rust 20px `text_render`
//! glyph renderer, and shared `AutoencoderKLFlux2` (`flux_2::Flux2Vae`) built cleanly on
//! `strassen::v1`.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod caption;
pub mod config;
pub mod model;
pub mod pipeline;
pub mod plugin;

#[cfg(test)]
mod tests;

pub use caption::{
    BriaFibo2ImageProcessor, FIBO2_CHAT_PREFIX, FIBO2_CHAT_SUFFIX, FIBO2_DEFAULT_NEGATIVE_PROMPT,
    FIBO2_EDIT_UPSAMPLER_FIELDS, FIBO2_EDIT_UPSAMPLER_TEMPERATURE, FIBO2_MTMD_MEDIA_MARKER,
    FIBO2_T2I_NEGATIVE_PROMPT, FIBO2_UPSAMPLER_FIELDS, FIBO2_UPSAMPLER_MAX_TOKENS,
    FIBO2_UPSAMPLER_STOP_TOKENS, FIBO2_UPSAMPLER_TEMPERATURE, FIBO2_UPSAMPLER_TOP_K,
    FIBO2_UPSAMPLER_TOP_P, FIBO2_VISION_MARKER, ParsedPrompt, clean_upsampler_caption,
    clean_upsampler_caption_with_fallback, draw_text_image, extract_text_render_strings,
    format_upsampler_prompt, mark_text_images_in_caption, parse_prompt, prepare_edit_prompt,
    prepare_t2i_prompt, wrap_qwen3_vl_chat_turn,
};
pub use config::{
    FIBO2_ADALN_EMBED_DIM, FIBO2_CAP_FEAT_DIM, FIBO2_DEV_DEFAULT_GUIDANCE,
    FIBO2_DEV_DEFAULT_STEPS, FIBO2_DEV_MAX_STEPS, FIBO2_DIM, FIBO2_EXPECTED_TRANSFORMER_TENSORS,
    FIBO2_EXPECTED_VAE_TENSORS, FIBO2_FFN_HIDDEN_DIM, FIBO2_FINAL_NORM_EPS, FIBO2_GIST_MAX_TEXT_LEN,
    FIBO2_GIST_MIN_TEXT_LEN, FIBO2_GIST_STEP, FIBO2_HIRES_TRIGGER_PIXELS, FIBO2_IN_CHANNELS,
    FIBO2_INJECTION_LAYER_IDS, FIBO2_MAX_EDIT_PICTURES, FIBO2_MAX_GIST_TOKENS, FIBO2_MAX_GUIDANCE,
    FIBO2_MAX_MEGAPIXELS, FIBO2_MAX_SIDE, FIBO2_MAX_TEXT_TOKENS, FIBO2_MIN_GIST_TOKENS,
    FIBO2_MIN_MEGAPIXELS, FIBO2_MIN_SIDE, FIBO2_N_HEADS, FIBO2_N_LAYERS, FIBO2_N_REFINER_LAYERS,
    FIBO2_NATIVE_MAX_MEGAPIXELS, FIBO2_NORM_EPS, FIBO2_PATCH_SIZE, FIBO2_PERCEIVER_NUM_LAYERS,
    FIBO2_PIPELINE_MAX_IMAGES, FIBO2_PIXEL_STRIDE, FIBO2_ROPE_AXES_DIMS, FIBO2_ROPE_AXES_LENS,
    FIBO2_ROPE_THETA, FIBO2_SCHEDULER_BASE_IMAGE_SEQ_LEN, FIBO2_SCHEDULER_BASE_SHIFT,
    FIBO2_SCHEDULER_MAX_IMAGE_SEQ_LEN, FIBO2_SCHEDULER_MAX_SHIFT, FIBO2_T_SCALE,
    FIBO2_TEXT_BUNDLES_LAYER_OUT, FIBO2_TEXT_ENCODER_IMAGE_SIZE,
    FIBO2_TEXT_IMAGES_MAX_NOISE_LEVEL, FIBO2_TEXT_LAYER_DIM, FIBO2_TEXT_MAX_LAYER,
    FIBO2_TEXT_UNIQUE_LAYER_OUT_INDICES, FIBO2_TIMESTEP_MID_DIM, FIBO2_TURBO_DEFAULT_GUIDANCE,
    FIBO2_TURBO_DEFAULT_STEPS, FIBO2_TURBO_MAX_STEPS, FIBO2_UPSAMPLER_IMAGE_SIZE,
    FIBO2_VAE_SCALE_FACTOR, Fibo2Config, Fibo2Model, Fibo2Variant, fibo2_resolution_mu,
    fibo2_sigmas, fibo2_sigmas_with_terminal, fibo2_tensor_lane, looks_like_fibo2_component,
    verify_manifest_bijection,
};
pub use strassen_components::vae::autoencoder_kl::{DecodedFlux2Image, Flux2Vae};
pub use model::{
    BriaFibo2Transformer2DModel, FIBO2_ROPE_NTK_ALPHA, FIBO2_ROPE_NTK_BETA,
    FIBO2_TEXT_PAD_LOGIT_BIAS, Fibo2Attention, Fibo2CrossInjection, Fibo2FeedForward,
    Fibo2FinalLayer, Fibo2PerceiverLayer, Fibo2PerceiverResampler, Fibo2Pinned,
    Fibo2PrecomputedText, Fibo2TimestepEmbedder, Fibo2TransformerBlock, TokenModLayout,
    build_fibo2_image_rope, build_fibo2_image_rope_scaled, build_fibo2_joint_rope,
    build_fibo2_joint_rope_scaled, compute_gist_count, fibo2_image_rope_positions,
    fibo2_joint_rope_positions, patchify_nchw, unpatchify_to_nchw,
};
pub use pipeline::{
    FIBO2_HIRES_PASS2_SEED_SALT, FIBO2_TEXT_TOKEN_BUCKET_STEP, Fibo2ContextLatent,
    Fibo2DenoiseConditioning, Fibo2DenoiseHooks, Fibo2DenoiseOutput, Fibo2GenerateOutput,
    Fibo2GenerateParams, Fibo2HiFlowConfig, Fibo2HiresPass2Plan, Fibo2Pipeline, Fibo2TextBundles,
    bucket_fibo2_text_len, fibo2_gpu_cfg_euler_step_f32, fibo2_hires_base_size,
    fibo2_hires_pass2_plan,
};
pub use plugin::{
    Fibo2GenerateInputs, Fibo2GenerateInputsFields, Fibo2GenerateTurboInputs,
    Fibo2GenerateTurboInputsFields, Fibo2ImageInputs, Fibo2ImageInputsFields, Fibo2NoiseSource,
    Fibo2Plugin, Fibo2Session, RMBG3_GUIDANCE, RMBG3_INSTRUCTION, RMBG3_STEPS, Rmbg3OutputMode,
    Rmbg3RemoveBackgroundInputs, Rmbg3RemoveBackgroundInputsFields, apply_rmbg3_matte_to_rgba8,
    assemble_fibo2_bundles_from_15_layers_f32, default_guidance, default_steps,
    fibo2_text_encode_request, is_rmbg3_request, resolve_fibo2_edit_dimensions, rmbg3_prompt_json,
};
