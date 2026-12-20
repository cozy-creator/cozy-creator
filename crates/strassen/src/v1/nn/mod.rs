//! PyTorch-familiar, zero-unsafe neural network layer surface (`strassen::nn`).
//!
//! Strictly `#![forbid(unsafe_code)]`, zero raw pointers, zero `varena` or `cuda_ffi` exposure:
//! - [`Linear`] & [`LinearPrologue`]: unified BF16/FP16/INT8/FP8/SVDQ + fused prologues + LoRAs.
//! - [`Conv2d`], [`Conv3d`], [`Conv1d`], [`ConvTranspose1d`]: cuDNN 9 NHWC/NCHW, overlap tiling,
//!   causal temporal halo cache, quantized `conv8_3d`, and strict-FP32 audio vocoder convs.
//! - [`RMSNorm`], [`LayerNorm`], [`GroupNorm`], [`LayerScale`], [`AdalnTable`].
//! - [`RopeTable`] & [`RopeLayout`]: 1D / N-D multi-axis RoPE with fused QK-RMSNorm + RoPE.
//! - [`Attention`], [`AttnSpec`], [`KvCacheOp`], [`UlyssesMode`]: MHA/GQA/cross-attn/KV-cache +
//!   transparent 1×–8× Ulysses Sequence Parallelism.
//! - Activations, residuals, spatial & layout ops (`silu`, `gelu_tanh`, `swiglu`, `geglu`,
//!   `snake1d`, `gate_residual_in_place`, `add_in_place`, `scale_in_place`,
//!   `upsample_nearest_2d`, `euler_step_in_place`, `cat`, `to_layout`, `to_dtype`, `contiguous`).

#![forbid(unsafe_code)]

pub mod attention;
pub mod conv;
pub mod ggml;
pub mod kv_cache;
pub mod linear;
pub mod moe;
pub mod norm;
pub mod ops;
pub mod rope;

#[cfg(test)]
mod tests;

pub use attention::{AttnSpec, Attention, KvCacheOp, UlyssesMode};
pub use conv::{
    CausalConvCache, Conv1d, Conv1dConfig, Conv2d, Conv3d, ConvTranspose1d, ConvTranspose1dConfig,
    PadMode1d, SpatialTileConfig,
};
pub use ggml::{
    GGML_BLOCK_Q8_1_BYTES, GGML_MATRIX_ROW_PADDING, GGML_MMID_TILE_SPEC_BYTES,
    GGML_MMVQ_MAX_BATCH_SIZE, GGML_QK8_1, GgmlFattnVecConfig, GgmlGdnConfig, GgmlGluOp,
    GgmlMmqPlan, GgmlMmvqFusion, GgmlMoeMmqPlanDims, GgmlRopeMode, GgmlRopeParams,
    GgmlSsmConvConfig, GgmlSsmConvStateConfig, GgmlTopkMoeConfig, GgmlType,
    ggml_add_rms_norm_q8_1_into, ggml_argsort_f32, ggml_fattn_vec_graph,
    ggml_fattn_vec_workspace_bytes, ggml_gdn_step, ggml_get_rows, ggml_grouped_rms_norm_q8_1_into,
    ggml_hc_post_add_into, ggml_hc_pre_gated, ggml_hc_pre_gated_into, ggml_kv_scatter,
    ggml_lightning_indexer, ggml_mmid_plan, ggml_mmq, ggml_mmq_workspace_bytes, ggml_mmvq,
    ggml_mmvq_glu_rows_into, ggml_mmvq_into, ggml_moe_mmq, ggml_moe_mmq_plan_dims, ggml_moe_mmvq,
    ggml_moe_mmvq_into, ggml_qsa_build_mask_from_topk, ggml_qsa_scatter_and_pool_norm,
    ggml_qsa_scatter_pooled, ggml_qsa_sparse_mask, ggml_quantize_mmq_q8_1, ggml_quantize_q8_1,
    ggml_quantize_q8_1_into, ggml_rms_norm_q8_1_into, ggml_rope_mrope, ggml_rope_mrope_in_place,
    ggml_set_kv_max, ggml_ssm_conv, ggml_ssm_conv_state, ggml_topk_moe, has_ggml_ops,
};
pub use kv_cache::{PrefixKvCache, PrefixKvCacheSpec, PrefixKvPlacement};
pub use linear::{
    Linear, LinearPrologue, PreparedFp8Input, PreparedInt8Input, PreparedW4a8Weight,
};
pub use moe::{
    MoeRouting, MoeRoutingDevice, embedding_lookup, has_moe_grouped_gemm_swiglu,
    moe_combine_scatter_add, moe_combine_scatter_add_device, moe_gather_rows,
    moe_gather_rows_device, moe_grouped_gemm_bf16, moe_grouped_gemm_ptrs_bf16,
    moe_grouped_gemm_swiglu_bf16, moe_grouped_gemm_swiglu_ptrs_bf16, moe_route_topk,
    moe_route_topk_device, scatter_rows_in_place,
};
pub use norm::{AdalnTable, GroupNorm, LayerNorm, LayerScale, RMSNorm, RMSNorm2d};
pub use ops::{
    GateMode, UnaryOp, adaptive_avg_pool2d_1x1, add_in_place, affine_modulate, aim_gate_fuse_f32,
    argmax_f32_into, batch_norm_eval_nchw, bmm_nt_f32, broadcast_channel_add_in_place, cat, causal_pad3d, cfg_blend,
    clamp_in_place, contiguous, copy_into, deform_conv2d_cuda_if_supported,
    dilated_causal_conv1d_silu_f32, euler_step_in_place,
    fused_blocks_enabled, gate_residual_in_place, gate_residual_in_place_with_mode,
    gdn_decay_gate, geglu, gelu, gelu_tanh, has_cuda_compact_bicubic, interpolate_2d_bicubic,
    interpolate_2d_bilinear, kaiser_sinc_resample1d, l2_normalize_rows_f32, moe_weighted_sum_f32,
    mul, mul_spatial_gate_nchw, nchw_to_rgb8_neg1_pos1_cuda_if_supported, pad_1d_replicate,
    pixel_shuffle_2d, pixel_unshuffle_2d, ple_gate_value_f32, ple_gather_conv_f32,
    row_softmax_in_place,
    scale_in_place, scale_softmax_rows_in_place_f32,
    sigmoid_mul, silu, situ, situ_split, snake_beta, snake1d, swiglu, swiglu_into, swiglu_split,
    tiled_single_head_sdpa_bf16, to_dtype, to_layout, unary, upsample_nearest_2d,
    upsample_nearest_2d_hw, window_attention, window_attention_na3d_cuda_if_supported,
    window_partition_shift, window_unpartition_unshift,
};
pub use rope::{QuantizedQkvInt8, RopeLayout, RopeTable};
pub use crate::v1::weights::{CausalPad3d, Conv2dConfig, Conv3dConfig};
