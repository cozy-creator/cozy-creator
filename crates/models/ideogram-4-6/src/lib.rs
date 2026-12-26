//! Ideogram 4.6 dev (`_/ideogram-4-6`) — pure Rust / Strassen `#[entrypoint]` implementation
//! (`Owner decision 2026-12-26`).
//!
//! Architecture:
//! - 9.282B single-stream DiT (`34` layers, `emb_dim = 4608`, `18` heads × `256` head_dim,
//!   fused F32 sandwich RMSNorm + AdaLN, exact F32 `tanh` gates, double-SiLU final layer,
//!   FP64 interleaved 3D MRoPE with `65536` output offset, split 529-tensor or fused 461-tensor).
//! - Native Qwen3-VL-8B-Instruct 13-layer `LayerPack::Interleaved` text conditioning
//!   (`l_out-{0,3,6,9,12,15,18,21,24,27,30,33,35}`, `4096 * 13 = 53248`).
//! - Direct raw NCHW `AutoencoderKLFlux2` (`32 ch`) with on-device FP32 2×2 output
//!   denorm/unpatchify & 4×4 reference norm/patchify (`32 px` stride up to 16 MP, `<= 20480` ref
//!   tokens) and automatic feathered tile step-down under 6 GiB VRAM caps.
//! - 12-step CFG-free ascending logit-normal Euler (`V4_6_TURBO_12`) with `cr-497` step-boundary
//!   pause/resume, `cr-665` Workflow (1)/(2) `edit_frame`, `cr-667` drift-less localized edit
//!   snapback, and upstream pixel-space `diff_snapback` for explicit masks.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod config;
pub mod entrypoints;
pub mod model;
pub mod snapback;

pub use config::{
    IDEOGRAM46_ADALN_DIM, IDEOGRAM46_DEFAULT_ALPHA, IDEOGRAM46_DEFAULT_MEGAPIXELS,
    IDEOGRAM46_DEFAULT_MU, IDEOGRAM46_DEFAULT_STD, IDEOGRAM46_DEFAULT_STEPS, IDEOGRAM46_EMB_DIM,
    IDEOGRAM46_EXPECTED_TRANSFORMER_FUSED_TENSORS, IDEOGRAM46_EXPECTED_TRANSFORMER_TENSORS,
    IDEOGRAM46_FINAL_NORM_EPS, IDEOGRAM46_IMAGE_POSITION_OFFSET, IDEOGRAM46_IN_CHANNELS,
    IDEOGRAM46_INTERMEDIATE_SIZE, IDEOGRAM46_KNOWN_RESOLUTION, IDEOGRAM46_LATENT_SCALE,
    IDEOGRAM46_LATENT_SHIFT, IDEOGRAM46_LLM_FEATURES_DIM, IDEOGRAM46_LLM_LAYER_DIM,
    IDEOGRAM46_LLM_NORM_EPS, IDEOGRAM46_LOGSNR_MAX, IDEOGRAM46_LOGSNR_MIN,
    IDEOGRAM46_MAX_ASPECT_RATIO, IDEOGRAM46_MAX_IMAGE_PIXELS, IDEOGRAM46_MAX_IMAGE_SIDE,
    IDEOGRAM46_MAX_REFERENCE_PIXELS, IDEOGRAM46_MAX_REFERENCE_TOKENS, IDEOGRAM46_MAX_STEPS,
    IDEOGRAM46_MAX_TEXT_TOKENS, IDEOGRAM46_MIN_IMAGE_SIDE, IDEOGRAM46_MROPE_SECTION,
    IDEOGRAM46_NORM_EPS, IDEOGRAM46_NUM_HEADS, IDEOGRAM46_NUM_LAYERS, IDEOGRAM46_PATCH_SIZE,
    IDEOGRAM46_PIXEL_STRIDE, IDEOGRAM46_QWEN3_VL_ACTIVATION_LAYERS, IDEOGRAM46_QWEN3_VL_MAX_LAYER,
    IDEOGRAM46_REF_IN_CHANNELS, IDEOGRAM46_REF_PATCH_SIZE, IDEOGRAM46_REF_PIXEL_STRIDE,
    IDEOGRAM46_ROPE_THETA, IDEOGRAM46_VAE_CHANNELS, IDEOGRAM46_VAE_SCALE_FACTOR, Ideogram46Config,
    Ideogram46Variant, LogitNormalSchedule, check_image_size, ideogram46_format_prompt, ndtri_f64,
    resolve_ideogram_4_6_size, snap_reference_size, snapped_reference_tokens,
    v4_6_turbo_12_timesteps,
};
pub use entrypoints::{
    IdeogramResolvedLayout, default_guidance, default_steps, detect_ideogram46_outlier_qk_layers,
    ideogram46_latent_noise_spec, ideogram46_taps, ideogram46_text_encode_request, package,
};
pub use model::{
    derive_manifest_from_author_forward, ideogram46_compute_mrope_cos_sin,
    ideogram46_conditioning_forward, ideogram46_final_layer_forward, ideogram46_full_forward,
    ideogram46_latent_nchw_to_ref_tokens_ops, ideogram46_latent_norm_host_tensors,
    ideogram46_output_position_ids, ideogram46_patchify_ref_norm_f32,
    ideogram46_reference_position_ids, ideogram46_rope_host_tensors,
    ideogram46_sequence_position_ids, ideogram46_sinusoidal_embedding_f32,
    ideogram46_sinusoidal_host_tensor, ideogram46_step_forward,
    ideogram46_tokens_to_latent_nchw_ops, ideogram46_unpatchify_denorm_f32,
    record_ideogram46_full_graph, record_ideogram46_step_graph,
};
pub use snapback::{
    SNAPBACK_DEFAULT_BLUR, SNAPBACK_DEFAULT_CHANGE_THR, SNAPBACK_DEFAULT_FEATHER, SnapbackParams,
    diff_snapback,
};
