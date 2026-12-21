//! FLUX.3 Image Klein DiT [`Flux3KleinPlugin`] (`Flux3Transformer2DModel` — 359/357 zero-bias
//! tensors, 43 uniform parallel blocks: 5×3 mode blocks + 28 single blocks, FP32 Q/K RMSNorm + 4D
//! interleaved RoPE, condition caching + `flow_map` target timestep embedder, rational flow-match
//! schedule, and shared `AutoencoderKLFlux2`) authored directly on `strassen::author` +
//! `strassen::exec::CudaExecBackend`.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod config;
pub mod layout;
pub mod model;
pub mod plugin;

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
    Flux3KleinSamplingPlan, alpha_shift_schedule, default_guidance, default_steps,
    flux3_klein_tensor_lane, looks_like_flux3_klein_component, padded_text_token_len,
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
    compute_nd_rope_tables_f32, derive_manifest_from_author_forward, encode_rope_tables_f32,
    flux3_klein_cached_step_forward, flux3_klein_conditions_forward, flux3_klein_forward,
    image_position_ids, joint_position_ids, populate_synthetic_klein_weights,
    record_flux3_cached_step_graph, record_flux3_conditions_graph, record_flux3_klein_graph,
    reference_position_ids, text_position_ids, timestep_sinusoidal_bf16,
    timestep_sinusoidal_bytes,
};
pub use plugin::{
    Flux3GenerateInputs, Flux3GenerateInputsFields, Flux3KleinPlugin, Flux3KleinSession,
    flux3_klein_text_encode_request,
};
pub use strassen_components::vae::autoencoder_kl::{DecodedFlux2Image, Flux2Vae};
