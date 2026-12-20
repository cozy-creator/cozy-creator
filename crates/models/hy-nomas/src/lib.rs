//! Hy-Nomas (`tencent/Hy-Nomas`) 8.55B Interactive Segment-Autoregressive World Model
//! implemented in pure Rust Strassen (`#![forbid(unsafe_code)]`).
//!
//! ## Architecture & Licensing
//! - **DiT (`HY-Nomas-G/2-32324-MMDiT`, Apache 2.0):** 8.553B params, 2,268 canonical tensors:
//!   - 54 `MMDoubleStreamBlock`s (`D = 2048`, `16H × 128`, `ff = 8192 gelu_tanh`) paired with
//!     54 SE(3) camera `ActionModule`s (`16H × 64 = 1024`, bias-free Q/KV/proj, `[8, 28, 28]`
//!     temporal RoPE).
//!   - 2-layer `SingleTokenRefinerPerBlock` text refiner over `Qwen2.5-VL-7B` `hidden_states[-3]`
//!     (`l_out-25`, 3584-dim, pre-final-norm).
//!   - 8-step distilled FlowMatch Euler (`shift = 5.0, CFG = 1.0`) + post-segment noised KV write
//!     (`cache_noise_sigma = 0.206897`, `t = 206.897`).
//!   - Persistent 54-layer KV cache with optional INT8 per-`(batch, token, head)` quantization
//!     for single-4090 24 GB VRAM, `temporal_context(past_frames = 18, gamma = 2.0)` sliding-window
//!     eviction, CPU archive rollback, and cross-segment action-tail hiding.
//! - **Default Video Decoder — `PixelUMM` (`DecoderKind::PixelUmm`):**
//!   Authors' official fine-tuned 36-layer Qwen3-8B 1-step DMD2 decoder (`TUBELET = (4, 16, 16)`,
//!   `2×2` tubelets per `DC-AE-V` latent cell = `32×` spatial / `4×` temporal compression, split
//!   FP32 `q/k_norm_t (64)` + `q/k_norm_hw (64)`, SenseNova split-half 3D MRoPE `(64, 32, 32)`,
//!   `3×3` sliding-tile spatial local attention without dense `row_bias`, `10`-latent / `5`-overlap
//!   cosine temporal windowing). Upstream `PixelUMM` weights carry NVIDIA One-Way Noncommercial
//!   terms.
//! - **Optional Video Decoder & I2V Encoder — `DC-AE-V` (`DecoderKind::DcAeV`):**
//!   Apache/MIT-clean `dc-ae-v-1.0-f32t4c32` encoder (I2V 120× repeated-frame reference seeding)
//!   and explicit alternative decoder (`decoder = "dcae_v"`) with temporal & spatial tiling.

#![forbid(unsafe_code)]

pub mod camera;
pub mod config;
pub mod dcae_v;
pub mod dit;
pub mod kv_cache;
pub mod pipeline;
pub mod pixelumm;
pub mod plugin;

#[cfg(test)]
mod tests;

pub use camera::{
    CameraExtrinsics, CameraPreset, CameraTrajectory, WasdCameraInput,
    normalize_camera_extrinsics, pack_extrinsics_to_latent_frames, scale_so3_rotation_matrix,
};
pub use config::{
    DecoderKind, HY_NOMAS_CACHE_NOISE_SIGMA, HY_NOMAS_CAMERA_ATTN_DIM, HY_NOMAS_CAMERA_EMBED_DIM,
    HY_NOMAS_CAMERA_HEAD_DIM, HY_NOMAS_CAMERA_NUM_HEADS, HY_NOMAS_CAMERA_ROPE_AXES_DIM,
    HY_NOMAS_DEFAULT_FRAMES, HY_NOMAS_DEFAULT_HEIGHT, HY_NOMAS_DEFAULT_STEPS,
    HY_NOMAS_DEFAULT_WIDTH, HY_NOMAS_EXPECTED_DCAE_V_DECODER_TENSORS,
    HY_NOMAS_EXPECTED_DCAE_V_ENCODER_TENSORS, HY_NOMAS_EXPECTED_DCAE_V_TENSORS,
    HY_NOMAS_EXPECTED_DIT_TENSORS, HY_NOMAS_EXPECTED_PIXELUMM_TENSORS,
    HY_NOMAS_EXPECTED_TEXT_ENCODER_TENSORS, HY_NOMAS_FLOW_SHIFT, HY_NOMAS_FPS, HY_NOMAS_HEAD_DIM,
    HY_NOMAS_HIDDEN_SIZE, HY_NOMAS_IN_CHANNELS, HY_NOMAS_MAX_FRAMES, HY_NOMAS_MAX_SIDE,
    HY_NOMAS_MLP_HIDDEN, HY_NOMAS_NUM_HEADS,
    HY_NOMAS_NUM_LAYERS, HY_NOMAS_OUT_CHANNELS, HY_NOMAS_PAST_FRAMES, HY_NOMAS_QWEN25_VL_LAYER_OUT,
    HY_NOMAS_QWEN25_VL_MAX_LAYER, HY_NOMAS_ROPE_AXES_DIM, HY_NOMAS_ROPE_THETA,
    HY_NOMAS_ROTATION_SCALE, HY_NOMAS_SPATIAL_COMPRESSION, HY_NOMAS_SYSTEM_PROMPT_DROP_IDX,
    HY_NOMAS_TEMPORAL_COMPRESSION, HY_NOMAS_TEMPORAL_CONTEXT_GAMMA, HY_NOMAS_TEXT_EMBED_DIM,
    HY_NOMAS_TRANSLATION_SCALE, HyNomasConfig, HyNomasKvAdmission, HyNomasMemoryBreakdown,
    HyNomasModel, HyNomasPromptSpec, HyNomasTurnMemoryRequest, HyNomasVariant,
    build_hy_nomas_step_tape, build_hy_nomas_step_tape_for_kv, estimate_hy_nomas_memory_breakdown,
    estimate_hy_nomas_resident_weight_floor_bytes, hy_nomas_decoder_working_bytes,
    hy_nomas_distilled_sigmas, hy_nomas_format_json_prompt, hy_nomas_format_qwen_prompt,
    hy_nomas_persistent_kv_gpu_bytes, hy_nomas_persistent_kv_host_bytes, hy_nomas_tensor_lane,
    looks_like_hy_nomas_component, plan_hy_nomas_kv_admission, resolve_hy_nomas_canvas,
};
pub use dcae_v::{DcaeV, DcaeVConfig, DcaeVDecoder, DcaeVEncoder, DcaeVTileConfig};
pub use dit::{HyNomasDiT, HyNomasForwardInput};
pub use kv_cache::{
    ArchivedSegment, HyNomasKvCache, KvCacheConfig, KvStorageDtype, temporal_context_frame_indices,
};
pub use pipeline::{
    HyNomasCallback, HyNomasConditioning, HyNomasNoiseSource, HyNomasParityTaps, HyNomasPipeline,
    HyNomasSession, HyNomasTurnParams, HyNomasTurnResult, HyNomasVideoDecoder,
    encode_rgb_frames_to_mp4,
};
pub use pixelumm::{
    PIXELUMM_DENOISING_STEPS, PIXELUMM_TUBE_DIM, PIXELUMM_TUBELET, PixelUmmConfig,
    PixelUmmDecoder, PixelUmmTileLayout,
};
pub use plugin::{
    BoundedSessionPool, HY_NOMAS_MAX_WARM_SESSIONS, HyNomasPlugin, HyNomasPluginSession,
    build_hy_nomas_graph_key, hy_nomas_text_encode_request,
};
