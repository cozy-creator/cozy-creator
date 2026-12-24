//! FLUX.3 Image Klein DiT (`Flux3Transformer2DModel` — 359/357 zero-bias tensors, 43 uniform
//! parallel blocks: 5×3 mode blocks + 28 single blocks, F32 AdaLN + gated residual, 4D
//! interleaved `NdRope`, `Sampler` Euler flow-matching + `flow_map`, unified `AutoencoderKLFlux2`,
//! and native `qwen_lm::qwen3_vl`) authored purely on `strassen::prelude::*` `#[entrypoint]`
//! + `req.sample` with ZERO `ModelPlugin` / `ModelSession` boilerplate.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod config;
pub mod entrypoints;
pub mod layout;
pub mod model;

pub use config::{
    FLUX3_ALPHA, FLUX3_BASE_DEFAULT_GUIDANCE, FLUX3_BASE_DEFAULT_STEPS, FLUX3_BASE_MAX_STEPS,
    FLUX3_DEFAULT_ALPHA, FLUX3_IMAGE_ROPE_SCALE, FLUX3_MATCH_MAX_PIXELS, FLUX3_MAX_GUIDANCE,
    FLUX3_MAX_REFERENCES, FLUX3_MAX_SIDE, FLUX3_MAX_TEXT_TOKENS, FLUX3_MIN_SIDE,
    FLUX3_MULTI_REFERENCE_MAX_PIXELS, FLUX3_NORM_EPS, FLUX3_PAD_MULTIPLE, FLUX3_PATCH_PX,
    FLUX3_ROPE_AXES_DIMS, FLUX3_ROPE_THETA, FLUX3_TEXT_LAYERS, FLUX3_TEXT_MAX_LAYER,
    FLUX3_TURBO_DEFAULT_STEPS, FLUX3_TURBO_MAX_STEPS, FLUX3_UPSCALE_DEFAULT_DENOISE,
    Flux3KleinConfig, Flux3KleinModel, default_guidance, default_steps,
    looks_like_flux3_klein_component, padded_text_token_len,
};
pub use entrypoints::{
    FLUX3_KLEIN_OUTPAINT_BLEND, FLUX3_KLEIN_OUTPAINT_STRATEGY, Flux3GenerateInputs,
    Flux3GenerateInputsFields, GENERATE, GENERATE_REGISTRATION, GENERATE_TURBO,
    GENERATE_TURBO_REGISTRATION, IMAGE, IMAGE_REGISTRATION, KleinResolvedLayout, KleinResolvedRef,
    UPSCALE, UPSCALE_REGISTRATION, flux3_klein_encode, flux3_klein_latent_noise_spec,
    flux3_klein_taps, flux3_klein_text_encode_request,
    format_klein_chat_prompt, package, prepared_reference_dims,
};
pub use layout::{
    FLUX3_CANVAS, Flux3Region, LAYOUT_CANVAS_SCALE, PreparedSingleReferenceRgba,
    build_flux3_layout_rows, canvas_box, detect_layout_table, parse_flux3_normalized_box_json,
    parse_flux3_normalized_box_slice, parse_flux3_regions, prepare_multi_reference_rgba,
    prepare_single_reference_rgba, reconcile_layout_table, reference_canvas,
    resolve_flux3_effective_prompt, resolve_flux3_klein_size, split_layout_table, valid_box,
    with_layout_table,
};
pub use model::{
    derive_manifest_from_author_forward, flux3_klein_cached_step_forward,
    flux3_klein_cached_step_pair, flux3_klein_conditions_forward, flux3_klein_forward,
    flux3_rope_tables, flux3_rope_tables_with_offsets, timestep_sinusoidal_host_tensor,
};
