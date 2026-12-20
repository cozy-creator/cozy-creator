//! Krea 2 (Raw & Turbo) 12.8B single-stream DiT (`Krea2Transformer2DModel`), `TextFusion`,
//! 5 built-in LoRA / control modes (`edit`, `depth` with `img_in.modules_to_save [6144, 128]`,
//! `pose`, `lineart`, `inpaint`), Krea CFG, `Krea2ShiftSchedule`, and shared 194-tensor
//! `AutoencoderKLQwenImage` VAE built cleanly on `strassen::v1`.
//!
//! Architecture (bijective 430/430 with `crates/tensorfs/families/krea-2.json`):
//! - **Pinned shared group (66 tensors):** `img_in` (`64 -> 6144`), `time_embed`
//!   (`256 -> 6144 -> 6144`), `time_mod_proj` (`6144 -> 36864`), `text_fusion` (2 layerwise blocks +
//!   `projector [1, 12]` + 2 refiner blocks = 49 tensors), `txt_in` (`norm + linear_1 + linear_2`),
//!   and `final_layer` (`scale_shift_table [2, 6144] + norm + linear [64, 6144]`).
//! - **28 streamed GQA gated DiT blocks (364 tensors = 28 × 13):**
//!   - Zero-centered RMSNorm `(1 + w)` (`eps = 1e-5`) on `norm1`, `norm2`, `attn.norm_q`, `attn.norm_k`.
//!   - 6-parameter modulation in exact `(prescale, preshift, pregate, postscale, postshift, postgate)` order.
//!   - GQA 48Q / 12KV (`head_dim = 128`) + 3D interleaved RoPE `(32, 48, 48)` (`theta = 1000.0`) +
//!     optional `RowBias` + elementwise `sigmoid(to_gate(h1))` output gate + SwiGLU FFN (`16384`).
//! - **Shared 194-tensor RGB 8× VAE (`AutoencoderKLQwenImage`):** Reused directly from
//!   `qwen-image-2` (`QwenImage21VaeConfig::qwen_image_rgb()`) with Krea 2's 2×2 latent patch
//!   packing/unpacking (`16` VAE channels <-> `64` DiT channels, `16 px` token stride).

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod config;
pub mod model;
pub mod pipeline;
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
    Krea2Model, Krea2ShiftSchedule, Krea2Variant, krea2_calculate_shift, krea2_schedule,
    krea2_tensor_lane, looks_like_krea2_component, verify_manifest_bijection,
};
pub use model::{
    Krea2Attention, Krea2ControlMode, Krea2FinalLayer, Krea2ForwardConditioning, Krea2ImgInOverride,
    Krea2Pinned, Krea2RefSpec, Krea2RowBias, Krea2RowBiasSegment, Krea2SwiGLU, Krea2TextFusion,
    Krea2TextFusionBlock, Krea2TextProjection, Krea2TimestepEmbedding, Krea2Transformer2DModel,
    Krea2TransformerBlock, RowBiasRange, build_krea2_rope, build_krea2_rope_with_specs,
    krea2_position_ids, krea2_position_ids_with_specs, sinusoidal_timestep_emb_f32,
};
pub use pipeline::{
    Krea2DenoiseOutput, Krea2GenerateOutput, Krea2GenerateParams, Krea2Pipeline, Krea2Vae,
    krea_cfg_combine, krea_cfg_combine_tensor, krea2_vae_config, pack_krea2_latents,
    unpack_krea2_latents,
};
pub use plugin::{
    KREA2_DEFAULT_IMG2IMG_DENOISE, KREA2_EDIT_MAX_MEGAPIXELS, KREA2_EDIT_MAX_PICTURES,
    KREA2_EDIT_REF_BOOST, KREA2_MAX_REF_PIXELS, KREA2_RAW_DEFAULT_MEGAPIXELS,
    KREA2_TURBO_DEFAULT_MEGAPIXELS, Krea2AdapterKind, Krea2GenerateInputs,
    Krea2GenerateInputsFields, Krea2GenerateTurboInputs, Krea2GenerateTurboInputsFields,
    Krea2ImageInputs, Krea2ImageInputsFields, Krea2NoiseSource, Krea2Plugin, Krea2Session,
    build_krea2_edit_ref_specs, cap_krea2_reference_dimensions, default_guidance, default_steps,
    fit_krea2_edit_image, krea2_text_encode_request, krea2_text_encode_request_with_pictures,
    resolve_krea2_size, truncate_krea2_sigmas,
};
