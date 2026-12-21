//! Krea 2 (Raw & Turbo) 12.8B single-stream DiT (`Krea2Transformer2DModel`, 430 tensors:
//! 66 pinned shared including `TextFusion` + 28 GQA gated DiT blocks, zero-centered RMSNorm,
//! 6-param modulation in `(prescale, preshift, pregate, postscale, postshift, postgate)` order,
//! 3D interleaved RoPE `(32, 48, 48)` `theta = 1000.0`, 5 built-in LoRA/control modes + depth
//! `img_in.modules_to_save [6144, 128]`, Krea CFG, `Krea2ShiftSchedule`, and shared 194-tensor
//! `AutoencoderKLQwenImage` VAE) authored directly on `strassen::author` +
//! `strassen::exec::CudaExecBackend` + `OomStepDownRunner`.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod config;
pub mod model;
pub mod plugin;

#[cfg(test)]
mod tests;

pub use config::{
    KREA2_BASE_IMAGE_SEQ_LEN, KREA2_BASE_SHIFT, KREA2_DISTILLED_MU,
    KREA2_EXPECTED_TRANSFORMER_TENSORS, KREA2_EXPECTED_VAE_TENSORS, KREA2_MAX_GUIDANCE,
    KREA2_MAX_IMAGE_SEQ_LEN, KREA2_MAX_SHIFT, KREA2_MAX_SIDE, KREA2_MAX_TEXT_TOKENS,
    KREA2_MIN_SIDE, KREA2_NORM_EPS, KREA2_PATCH_SIZE, KREA2_PIXEL_STRIDE, KREA2_PREFIX_TOKENS,
    KREA2_PROMPT_PREFIX, KREA2_PROMPT_SUFFIX, KREA2_RAW_DEFAULT_GUIDANCE, KREA2_RAW_DEFAULT_STEPS,
    KREA2_ROPE_AXES_DIMS, KREA2_ROPE_THETA, KREA2_SUFFIX_TOKENS, KREA2_TEXT_LAYER_OUT_INDICES,
    KREA2_TEXT_MAX_LAYER, KREA2_TEXT_SELECT_LAYERS, KREA2_TURBO_DEFAULT_GUIDANCE,
    KREA2_TURBO_DEFAULT_STEPS, KREA2_VAE_SCALE_FACTOR, Krea2BuiltinAdapter, Krea2Config,
    Krea2GenerateParams, Krea2Model, Krea2ShiftSchedule, Krea2Vae, Krea2Variant, krea_cfg_combine,
    krea2_calculate_shift, krea2_schedule, krea2_tensor_lane, krea2_vae_config,
    looks_like_krea2_component, verify_manifest_bijection,
};
pub use model::{
    Krea2ControlMode, Krea2RefSpec, Krea2StepSpec, RowBiasRange, compute_krea2_rope_tables_f32,
    derive_manifest_from_author_forward, encode_krea2_rope_tables_f32, krea2_full_forward,
    krea2_position_ids, krea2_position_ids_with_specs, krea2_step_forward,
    krea2_text_fusion_forward, pack_krea2_latents_f32, populate_synthetic_krea2_weights,
    record_krea2_full_graph, record_krea2_step_graph, record_krea2_text_fusion_graph,
    sinusoidal_timestep_bytes, sinusoidal_timestep_emb_f32, unpack_krea2_latents_f32,
};
pub use plugin::{
    KREA2_DEFAULT_IMG2IMG_DENOISE, KREA2_EDIT_MAX_MEGAPIXELS, KREA2_EDIT_MAX_PICTURES,
    KREA2_EDIT_REF_BOOST, KREA2_MAX_REF_PIXELS, KREA2_RAW_DEFAULT_MEGAPIXELS,
    KREA2_TURBO_DEFAULT_MEGAPIXELS, Krea2AdapterKind, Krea2Plugin, Krea2Session,
    build_krea2_edit_ref_specs, cap_krea2_reference_dimensions, default_guidance, default_steps,
    fit_krea2_edit_image, krea2_text_encode_request, krea2_text_encode_request_with_pictures,
    resolve_krea2_size, truncate_krea2_sigmas,
};
