//! FLUX.3 Image Klein DiT [`Flux3KleinPlugin`] (`Flux3Transformer2DModel` — 359/357 zero-bias
//! tensors, 43 uniform parallel blocks: 5×3 mode blocks + 28 single blocks, FP32 Q/K RMSNorm + 4D
//! interleaved RoPE, condition caching + `flow_map` target timestep embedder, rational flow-match
//! schedule, and shared `AutoencoderKLFlux2`) built cleanly on `strassen::v1` + `strassen_model`.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod config;
pub mod layout;
pub mod model;
pub mod plugin;
pub mod upsampler;

#[cfg(test)]
mod tests;

pub use config::{
    FLUX3_ALPHA, FLUX3_BASE_DEFAULT_GUIDANCE, FLUX3_BASE_DEFAULT_STEPS, FLUX3_BASE_MAX_STEPS,
    FLUX3_DEFAULT_ALPHA, FLUX3_IMAGE_ROPE_SCALE, FLUX3_MATCH_MAX_PIXELS, FLUX3_MAX_GUIDANCE,
    FLUX3_MAX_REFERENCES, FLUX3_MAX_SIDE, FLUX3_MAX_TEXT_TOKENS, FLUX3_MIN_SIDE,
    FLUX3_MULTI_REFERENCE_MAX_PIXELS, FLUX3_NORM_EPS, FLUX3_PAD_MULTIPLE, FLUX3_PATCH_PX,
    FLUX3_ROPE_AXES_DIMS, FLUX3_ROPE_THETA, FLUX3_TEXT_LAYERS, FLUX3_TEXT_MAX_LAYER,
    FLUX3_TURBO_DEFAULT_STEPS, FLUX3_TURBO_MAX_STEPS, FLUX3_UPSCALE_DEFAULT_DENOISE,
    Flux3AlphaSchedule, Flux3KleinConfig, Flux3KleinEndpoint, Flux3KleinModel, Flux3KleinRegime,
    Flux3KleinSamplingPlan, alpha_shift_schedule, build_flux3_step_tape, default_guidance,
    default_steps, flux3_klein_tensor_lane, looks_like_flux3_klein_component,
    parse_family_manifest_json, resolve_sampling_plan, truncate_schedule_for_denoise,
    verify_manifest_bijection,
};
pub use layout::{
    Flux3Region, LAYOUT_CANVAS_SCALE, PreparedSingleReference, build_flux3_layout_rows,
    canvas_box, crop_rgba8, detect_layout_table, is_finished_layout_caption,
    parse_flux3_normalized_box_json, parse_flux3_normalized_box_slice, parse_flux3_regions,
    prepare_multi_reference_rgb, prepare_single_reference_rgb, reconcile_layout_table,
    reference_canvas, resolve_flux3_effective_prompt, resolve_flux3_klein_canvas_dimensions,
    resolve_flux3_klein_size, split_layout_table, valid_box, with_layout_table,
};
pub use model::{
    Flux3Embedders, Flux3ParallelBlock, Flux3StepLayout, Flux3Transformer2DModel, ModeModSegment,
    image_position_ids, joint_position_ids, read_latent_as_bf16, reference_position_ids,
    text_position_ids, timestep_sinusoidal_bf16, upload_latent_f32,
};
pub use plugin::{
    Flux3GenerateInputs, Flux3GenerateInputsFields, Flux3GenerateTurboInputs,
    Flux3GenerateTurboInputsFields, Flux3ImageInputs, Flux3ImageInputsFields, Flux3KleinPlugin,
    Flux3KleinSession, Flux3NoiseSource, Flux3UpscaleInputs, Flux3UpscaleInputsFields,
    flux3_klein_text_encode_request,
};
pub use strassen_components::vae::autoencoder_kl::{DecodedFlux2Image, Flux2Vae};
pub use upsampler::{
    FLUX3_PUP_DEFAULT_REF, FLUX3_PUP_I2I_PRESENCE_PENALTY, FLUX3_PUP_MAX_ASPECT_RATIO,
    FLUX3_PUP_MAX_TOKENS, FLUX3_PUP_MEDIA_MARKER, FLUX3_PUP_MIN_N_CTX,
    FLUX3_PUP_REFERENCE_MULTIPLE, FLUX3_PUP_STOP_TOKENS, FLUX3_PUP_SYSTEM_I2I,
    FLUX3_PUP_SYSTEM_I2I_BBOX, FLUX3_PUP_SYSTEM_PROMPTS_ASSET, FLUX3_PUP_SYSTEM_T2I,
    FLUX3_PUP_SYSTEM_T2I_BBOX, FLUX3_PUP_T2I_PRESENCE_PENALTY, FLUX3_PUP_TEMPERATURE,
    FLUX3_PUP_TOP_K, FLUX3_PUP_TOP_P, Flux3PupMode, Flux3PupPlan, Flux3PupSystemPrompts,
    build_flux3_pup_plan, finalize_flux3_pup_caption, flux3_pup_max_pixels,
    flux3_pup_reference_size, format_flux3_pup_layout_input, parse_flux3_pup_boxes,
};
