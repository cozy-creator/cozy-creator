//! HiDream-O1-Image (Full & Dev) 8B pixel-space Qwen3-VL Unified Transformer on Strassen v1.
//!
//! Strictly `#![forbid(unsafe_code)]`:
//! - [`config`]: [`HiDreamO1Config`], [`HiDreamO1Model`] (`DitArchitecture`), checkpoint detection,
//!   and `int8.convrot` partial quant-lane policy (`q/k/gate/up` quantized, `v/o/down` BF16).
//! - [`vision`]: [`Qwen3VlVision`] (`patch_embed` reshaped as `Linear(1536 -> 1152)`,
//!   `fast_pos_embed_interpolate`, 27 ViT blocks with 2D RoPE + `gelu_tanh`, 3 DeepStack mergers
//!   at layers `8, 16, 24`, final `merger`).
//! - [`model`]: [`HiDreamO1Weights`] (`758` loaded keys, skipping unused `lm_head.weight`),
//!   stage-scoped `embed_tokens` & `visual` [`PinnedModule`]s, pinned denoise heads, and `36`
//!   streamed decoder layers (`KvCacheOp::Extract` + `KvCacheOp::StaticPrefix`, `StepGraph`
//!   capturable).
//! - [`sampling`]: [`UniPCSampler`] (`bh2`, order 2, double-shifted sigmas), [`FlashSampler`]
//!   (`s_noise = 7.5, clip = 2.5`), [`DevEulerSampler`], and [`HiDreamRng`] (`seed + 1`).
//! - [`layout`]: `[3.52, 4.0] MP` sizing, `keep_original_aspect`, top-5 layout box canvas
//!   drawing, Qwen3-VL chat template, and `get_rope_index_fix_point`.
//! - [`pipeline`]: End-to-end [`HiDreamO1Pipeline`] (`generate` & `generate_turbo`).

#![forbid(unsafe_code)]

pub mod config;
pub mod layout;
pub mod model;
pub mod pipeline;
pub mod plugin;
pub mod sampling;
pub mod vision;

#[cfg(test)]
mod tests;

pub use config::{
    HIDREAM_O1_BOI_TOKEN, HIDREAM_O1_CKPT_TENSORS, HIDREAM_O1_CLASS_NAME,
    HIDREAM_O1_COMPONENT_NAME, HIDREAM_O1_CONDITION_IMAGE_SIZE, HIDREAM_O1_DEFAULT_GUIDANCE,
    HIDREAM_O1_DEV_FLASH_CLIP, HIDREAM_O1_DEV_FLASH_NOISE_SCALE, HIDREAM_O1_DEV_STEPS,
    HIDREAM_O1_FIX_POINT, HIDREAM_O1_FULL_SHIFT, HIDREAM_O1_FULL_STEPS, HIDREAM_O1_GUIDED,
    HIDREAM_O1_IM_END_TOKEN, HIDREAM_O1_IM_START_TOKEN, HIDREAM_O1_IMAGE_PAD_TOKEN,
    HIDREAM_O1_LOADED_TENSORS, HIDREAM_O1_MAX_BOXES, HIDREAM_O1_MAX_GUIDANCE,
    HIDREAM_O1_MAX_MEGAPIXELS, HIDREAM_O1_MAX_PICTURES, HIDREAM_O1_MAX_SIDE,
    HIDREAM_O1_MIN_GUIDANCE, HIDREAM_O1_MIN_MEGAPIXELS, HIDREAM_O1_MIN_SIDE, HIDREAM_O1_MP,
    HIDREAM_O1_NATIVE_MEGAPIXELS, HIDREAM_O1_NOISE_SCALE, HIDREAM_O1_PATCH,
    HIDREAM_O1_SUBJECT_SHIFT, HIDREAM_O1_T_EPS, HIDREAM_O1_TMS_TOKEN, HIDREAM_O1_UNCONDITIONAL,
    HIDREAM_O1_UNUSED_LM_HEAD_KEY, HIDREAM_O1_VISION_END_TOKEN, HIDREAM_O1_VISION_START_TOKEN,
    HiDreamO1Config, HiDreamO1Model, HiDreamO1TextConfig, HiDreamO1Variant, HiDreamO1VisionConfig,
    build_hidream_o1_step_tape, default_guidance, default_steps, hidream_o1_tensor_quantizable,
    looks_like_hidream_o1_component, parse_aspect_ratio_f64, resolve_hidream_o1_size,
};
pub use layout::{
    HiDreamSequence, LAYOUT_COLOURS, NormalizedBox, PixelBox, PlacedReference, PreparedLayout,
    area_resize, build_interleaved_mrope_cos_sin, build_placed_references, build_sequence,
    canvas_box, chw_to_patch_rows, condition_image, condition_image_with_side, fit_size_to_grid,
    get_rope_index_fix_point,
    grid_size, patch_rows_to_chw, patch_rows_to_rgb_image, prepare_layout, reference_size,
    rgb_image_to_patch_rows, t2i_default_size,
};
pub use model::{HiDreamDenoiseHeads, HiDreamEmbedTokens, HiDreamLayer, HiDreamO1Weights};
pub use pipeline::{
    HiDreamNoiseSource, HiDreamO1GenerateOutput, HiDreamO1GenerateParams, HiDreamO1Pipeline,
    HiDreamParityTaps, build_branch_graph_key,
};
pub use plugin::{
    HiDreamGenerateInputs, HiDreamGenerateInputsFields, HiDreamGenerateTurboInputs,
    HiDreamGenerateTurboInputsFields, HiDreamO1Plugin, HiDreamO1Session,
    build_hidream_o1_graph_key,
};
pub use sampling::{
    DEV_TIMESTEPS, DevEulerSampler, FlashSampler, HiDreamRng, HiDreamSampler,
    HiDreamSamplerRecipe, UniPCSampler, unipc_schedule,
};
pub use vision::{
    Qwen3VlPatchMerger, Qwen3VlVision, Qwen3VlVisionBlock, VisionInputs, VisionOutputs,
    build_vision_2d_rope_cos_sin, fast_pos_embed_interpolate, preprocess_condition_images,
};
