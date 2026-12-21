//! FLUX.2 flagship DiT topology (`Flux2Transformer2DModel` — `[dev]`, `[klein] 9B`,
//! and `[klein] 4B`) authored directly on `strassen::author` + `strassen::exec::CudaExecBackend`
//! (`#![forbid(unsafe_code)]`).
//!
//! Single source of truth: [`model::flux2_forward`] drives live CPU & CUDA execution (with
//! automatic 4-regime residency planning, graph capture, and OOM step-down in Strassen) AND
//! offline checkpoint manifests ([`Flux2Model::expected_tensors`] / [`Flux2Model::block_groups`]).

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod config;
pub mod embed;
pub mod model;
pub mod plugin;
pub mod reference;

#[cfg(test)]
mod tests;

pub use crate::config::{
    FLUX2_AUTHOR_RECIPES, FLUX2_DEV_DEFAULT_GUIDANCE, FLUX2_DEV_DEFAULT_STEPS,
    FLUX2_KLEIN_BASE_DEFAULT_GUIDANCE, FLUX2_KLEIN_BASE_DEFAULT_STEPS,
    FLUX2_KLEIN_DISTILLED_DEFAULT_GUIDANCE, FLUX2_KLEIN_DISTILLED_DEFAULT_STEPS,
    FLUX2_MAX_TEXT_TOKENS, FLUX2_NORM_EPS, FLUX2_PATCH_PX, FLUX2_REFERENCE_TIME_STEP,
    FLUX2_ROPE_AXES_DIMS, FLUX2_ROPE_THETA, FLUX2_TURBO_DEFAULT_GUIDANCE,
    FLUX2_TURBO_DEFAULT_STEPS, FLUX2_TURBO_LORA_REPO, FLUX2_TURBO_SIGMAS,
    FLUX2_UPSCALE_DEFAULT_DENOISE, Flux2AuthorRecipe, Flux2BlockGroup, Flux2BlockGroupKind,
    Flux2Config, Flux2Error, Flux2ExpectedTensor, Flux2Model, Flux2Regime, Flux2SamplingPlan,
    Flux2Variant, Result, bake_flux2_lora_into_bf16_weights, flux2_author_recipe, flux2_schedule,
    flux2_tensor_is_quantizable, flux2_tensor_lane, gaussian_latent_bf16,
    load_flux2_turbo_lora_from_checkpoint, looks_like_flux2_component, reference_time_index,
    resolve_sampling_plan, truncate_schedule_for_denoise, validate_turbo_lora_target,
};
pub use crate::model::{
    derive_manifest_from_author_forward, flux2_forward, populate_synthetic_flux2_weights,
    record_flux2_graph, run_flux2_diffusion_loop,
};
pub use crate::plugin::{
    Flux2GenerateInputs, Flux2GenerateTurboInputs, Flux2Plugin, Flux2Session,
    default_flux2_guidance, flux2_text_encode_request, resolve_flux2_effective_sampling,
    resolve_flux2_guidance_for_variant,
};
pub use crate::reference::{
    MAX_PIXELS, MAX_REFERENCE_ASPECT, MAX_REFERENCES, MAX_SIDE, MIN_PIXELS, MIN_SIDE,
    MULTI_REFERENCE_PIXELS, ReferencePrepPlan, SINGLE_REFERENCE_PIXELS, UPSCALE_PROMPT,
    center_crop_rgb, fit_canvas_size, plan_reference_prep, prepare_reference_rgb,
    prepare_reference_size, resize_rgb_lanczos, validate_canvas_size,
};
pub use strassen_components::fixture::{noise_start_latent_bf16, noise_start_latent_f32_to_bf16};
pub use strassen_components::rope::{
    flux2_grid_positions as grid_position_ids, flux2_text_positions as text_position_ids,
};
pub use strassen_components::vae::autoencoder_kl::{
    DecodedFlux2Image, EncodedReferences, Flux2Vae,
};
