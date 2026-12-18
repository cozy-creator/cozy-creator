// SPDX-License-Identifier: Apache-2.0
// Populates and exports the single `kernel_table()` C-ABI function-pointer struct
// for a compiled per-SM sidecar (`xs-257` Rule 7).

#include "kernel_table.h"

extern "C" {
void adaln_layer_norm_bf16(void);
void adaln_layer_norm_f16(void);
void adaln_rms_norm_bf16(void);
void adaln_rms_norm_f16(void);
void add_bf16(void);
void add_bias_bf16(void);
void add_bias_f16(void);
void add_bias_f32(void);
void add_bias_nchw_bf16(void);
void add_bias_nchw_f16(void);
void add_bias_nchw_f32(void);
void add_f16(void);
void add_f32(void);
void add_scale_shift_table_bf16(void);
void add_timestep_embedding_bf16(void);
void attention_forward(void);
void attention_head_gate_bf16(void);
void attention_head_gate_f16(void);
void attention_int8_mma(void);
void attention_workspace_bytes(void);
void batch_norm_eval_bf16(void);
void batch_norm_eval_f16(void);
void batch_norm_eval_f32(void);
void block_sparse_attention_int8_mma(void);
void block_sparse_attention_workspace_bytes(void);
void cast(void);
void causal_pad3d(void);
void cfg_blend_bf16(void);
#ifdef HAVE_COMFY_KITCHEN_ADALN
void ck_adaln_layer_norm_bf16(void);
#endif
#ifdef HAVE_COMFY_KITCHEN_ADALN
void ck_adaln_rms_norm_bf16(void);
#endif
#ifdef HAVE_COMFY_KITCHEN_SAGE_SOL
void ck_attention_int8_mma(void);
void ck_attention_int8_workspace_bytes(void);
#endif
#ifdef HAVE_COMFY_KITCHEN_CUTLASS_CONV3D
void ck_conv3d_fp16(void);
#endif
#ifdef HAVE_COMFY_KITCHEN_CUTLASS_INT8
void ck_gemm_int8_mma(void);
#endif
void clamp_bf16(void);
void clamp_f16(void);
void clamp_f32(void);
void col2im_1d_f32(void);
void concat_channels_bf16(void);
void conv1d_depthwise_f32(void);
void conv1d_f32(void);
void conv2d_depthwise_bf16(void);
void conv2d_depthwise_f16(void);
void conv2d_depthwise_f32(void);
void conv3d_bf16(void);
void conv3d_f16(void);
void conv3d_f32(void);
#ifdef HAVE_CONV3D_INT8_MMA
void conv3d_int8_mma(void);
#endif
void conv_transpose1d_f32(void);
void copy_strided(void);
void cudnn_conv2d_available(void);
void cudnn_conv2d_bf16_ex(void);
void cudnn_conv2d_bf16(void);
void cudnn_conv2d_f16_ex(void);
void cudnn_conv2d_f16(void);
void cudnn_conv2d_f16_workspace_bytes(void);
void cudnn_conv2d_nhwc_bf16(void);
void cudnn_conv2d_nhwc_f16(void);
void cudnn_conv2d_nhwc_prepare(void);
void cudnn_conv2d_prepare(void);
void cudnn_conv2d_workspace_bytes(void);
void cudnn_conv3d_bf16_ex(void);
void cudnn_conv3d_f16_ex(void);
void cudnn_conv3d_f32_ex(void);
void cudnn_conv3d_ndhwc_bf16(void);
void cudnn_conv3d_ndhwc_f16(void);
void cudnn_conv3d_ndhwc_f32(void);
void cudnn_conv3d_workspace_bytes(void);
void cudnn_release_scratch(void);
void cudnn_scratch_generation(void);
void cudnn_sdpa_available(void);
void cudnn_sdpa_bf16_ex(void);
void cudnn_sdpa_bf16(void);
void cudnn_sdpa_causal_bf16(void);
void cudnn_sdpa_causal_f16(void);
void cudnn_sdpa_causal_prepare(void);
void cudnn_sdpa_f16_ex(void);
void cudnn_sdpa_f16(void);
void cudnn_sdpa_f16_workspace_bytes(void);
void cudnn_sdpa_prepare(void);
void cudnn_sdpa_workspace_bytes(void);
void cudnn_set_external_workspace(void);
void dat2_aim_gate_f32(void);
void deformable_im2col_bf16(void);
void deformable_im2col_f32(void);
void euler_step_bf16(void);
void flash_attention_bf16(void);
void flash_attention_d128(void);
void flash_attention_d512_bf16(void);
void flash_attention_d512_f16(void);
void flash_attention_f16(void);
void flash_attention_fp16acc(void);
void flux2_vae_unpatchify_bf16(void);
void gated_residual_bf16(void);
void gated_residual_f16(void);
void gather_rows_bf16(void);
void geglu_bf16(void);
void gelu_tanh_bf16(void);
#ifdef HAVE_GEMM_FP8_GATED_RESIDUAL_TMA
void gemm_fp8_gated_residual_tma(void);
#endif
#ifdef HAVE_GEMM_FP8_GATED_RESIDUAL_TMA
void gemm_fp8_gated_residual_tma_workspace_bytes(void);
#endif
#ifdef HAVE_GEMM_FP8_TMA
void gemm_fp8_tma(void);
#endif
#ifdef HAVE_GEMM_INT8_MMA
void gemm_int8_mma(void);
#endif
#ifdef HAVE_GEMM_INT8_TMA
void gemm_int8_tma(void);
#endif
void gemm_nvfp4(void);
void gemm_nvfp4_tcgen05_available(void);
void gemm_nvfp4_tcgen05(void);
void gemm_nvfp4_tcgen05_swizzled_scale_bytes(void);
void gemm_nvfp4_tcgen05_swizzle_scales(void);
void gemm_nvfp4_tcgen05_workspace_bytes(void);
#ifdef HAVE_GEMM_W4A8_MMA
void gemm_w4a8_mma(void);
#endif
void gemv_int8_hadamard(void);
void global_avg_pool2d_bf16(void);
void global_avg_pool2d_f16(void);
void global_avg_pool2d_f32(void);
void group_norm_bf16(void);
void group_norm_f16(void);
#ifdef HAVE_COMFY_KITCHEN_GROUP_NORM_PAD3D
void group_norm_silu_pad3d(void);
#endif
#ifdef HAVE_COMFY_KITCHEN_GROUP_NORM_PAD3D
void group_norm_silu_pad3d_workspace_bytes(void);
#endif
#ifdef HAVE_CONV3D_INT8_MMA
void group_norm_silu_quantize_int8(void);
#endif
#ifdef HAVE_COMFY_KITCHEN_GROUP_NORM_PAD3D
void group_norm_stats_3d(void);
#endif
void im2col_1d_f32(void);
void im2col_bf16(void);
void im2col_f16(void);
void im2col_f32(void);
void interpolate_bicubic_bf16(void);
void interpolate_bicubic_f16(void);
void interpolate_bicubic_f32(void);
void interpolate_bilinear_bf16(void);
void interpolate_bilinear_f16(void);
void interpolate_bilinear_f32(void);
void l2_normalize_f32(void);
void layer_norm_bf16(void);
void layer_norm_f16(void);
void layer_norm_f32(void);
void layer_scale_residual_bf16_f32(void);
void layer_scale_residual_f16_f32(void);
void lokr_expand_chunk(void);
void lora_bake_fp8_rowwise(void);
void lora_bake_int8_hadamard(void);
void lora_bake_nvfp4(void);
void modulate_bf16(void);
void modulate_f16(void);
void moe_combine(void);
void moe_grouped_gemm(void);
void moe_grouped_gemm_swiglu(void);
void moe_permute(void);
void moe_topk_softmax(void);
void mul_bf16(void);
void mul_f16(void);
void mul_f32(void);
void nchw_to_nhwc_bf16(void);
void nchw_to_rgb8_bf16(void);
void nchw_to_rgb8_f16(void);
void nchw_to_rgb8_f32(void);
void ncl_to_nlc_f32(void);
#ifdef HAVE_COMFY_KITCHEN_NA3D
void neighborhood_attention_3d(void);
#endif
void nhwc_to_nchw_add_bias_bf16(void);
void nhwc_to_nchw_add_bias_f16(void);
void nhwc_to_nchw_add_bias_f32(void);
void nhwc_to_nchw_bf16(void);
void nlc_to_ncl_add_bias_f32(void);
void pad_replicate_1d(void);
void qk_norm_rope_bf16(void);
void qk_norm_rope_split_per_head_bf16(void);
void qk_rms_norm_bf16(void);
void qkv_norm_rope_bf16(void);
void qkv_norm_rope_quantize_int8(void);
void qkv_norm_rope_quantize_workspace_bytes(void);
void quantize_fp8_rowwise(void);
void quantize_int8_hadamard(void);
void resample_1d_sinc_f32(void);
void residual_rms_norm_adaln_bf16(void);
void residual_rms_norm_adaln_quantize_fp8(void);
void rms_norm_bf16(void);
void rms_norm_f16(void);
void rms_norm_f32(void);
void rms_norm_zero_centered_bf16(void);
void rms_norm_zero_centered_f16(void);
void rms_norm_zero_centered_f32(void);
void rope_4d_bf16(void);
void rope_nd(void);
void rope_split_per_head_bf16(void);
void scale_bf16(void);
void scaled_softmax_f32(void);
void scale_f16(void);
void scale_f32(void);
void sigmoid_gate_bf16(void);
void silu_bf16(void);
void silu_f16(void);
void silu_f32(void);
void situ_bf16(void);
void snake_beta_f32(void);
void snake_f32(void);
void softmax_bf16(void);
void softmax_f16(void);
void spatial_gate_bf16(void);
void spatial_gate_f16(void);
void spatial_gate_f32(void);
#ifdef HAVE_SVDQUANT
void svdquant_gemm(void);
#endif
#ifdef HAVE_SVDQUANT
void svdquant_quantize(void);
#endif
void swiglu_bf16(void);
void tanh_gated_residual_bf16(void);
void tanh_gated_residual_f16(void);
void unary_activation_bf16(void);
void unary_activation_f16(void);
void unary_activation_f32(void);
void upsample_nearest_2x_bf16(void);
#ifdef HAVE_GEMM_W4A8_MMA
void w4a8_unpack(void);
#endif
#ifdef HAVE_COMFY_KITCHEN_NA3D
void window_attention_3d(void);
#endif
void window_attention_bf16(void);
void window_attention_f32(void);
void window_partition_bf16(void);
void window_partition_f32(void);
void window_reverse_bf16(void);
void window_reverse_f32(void);
}  // extern "C"

extern "C" KERNEL_TABLE_EXPORT const KernelTable* kernel_table(void) {
    static const KernelTable kTable = {
        SIDECAR_ABI_VERSION,
        static_cast<uint32_t>(sizeof(KernelTable)),
        reinterpret_cast<KernelFnPtr>(&adaln_layer_norm_bf16),
        reinterpret_cast<KernelFnPtr>(&adaln_layer_norm_f16),
        reinterpret_cast<KernelFnPtr>(&adaln_rms_norm_bf16),
        reinterpret_cast<KernelFnPtr>(&adaln_rms_norm_f16),
        reinterpret_cast<KernelFnPtr>(&add_bf16),
        reinterpret_cast<KernelFnPtr>(&add_bias_bf16),
        reinterpret_cast<KernelFnPtr>(&add_bias_f16),
        reinterpret_cast<KernelFnPtr>(&add_bias_f32),
        reinterpret_cast<KernelFnPtr>(&add_bias_nchw_bf16),
        reinterpret_cast<KernelFnPtr>(&add_bias_nchw_f16),
        reinterpret_cast<KernelFnPtr>(&add_bias_nchw_f32),
        reinterpret_cast<KernelFnPtr>(&add_f16),
        reinterpret_cast<KernelFnPtr>(&add_f32),
        reinterpret_cast<KernelFnPtr>(&add_scale_shift_table_bf16),
        reinterpret_cast<KernelFnPtr>(&add_timestep_embedding_bf16),
        reinterpret_cast<KernelFnPtr>(&attention_forward),
        reinterpret_cast<KernelFnPtr>(&attention_head_gate_bf16),
        reinterpret_cast<KernelFnPtr>(&attention_head_gate_f16),
        reinterpret_cast<KernelFnPtr>(&attention_int8_mma),
        reinterpret_cast<KernelFnPtr>(&attention_workspace_bytes),
        reinterpret_cast<KernelFnPtr>(&batch_norm_eval_bf16),
        reinterpret_cast<KernelFnPtr>(&batch_norm_eval_f16),
        reinterpret_cast<KernelFnPtr>(&batch_norm_eval_f32),
        reinterpret_cast<KernelFnPtr>(&block_sparse_attention_int8_mma),
        reinterpret_cast<KernelFnPtr>(&block_sparse_attention_workspace_bytes),
        reinterpret_cast<KernelFnPtr>(&cast),
        reinterpret_cast<KernelFnPtr>(&causal_pad3d),
        reinterpret_cast<KernelFnPtr>(&cfg_blend_bf16),
#ifdef HAVE_COMFY_KITCHEN_ADALN
        reinterpret_cast<KernelFnPtr>(&ck_adaln_layer_norm_bf16),
#else
        nullptr,
#endif
#ifdef HAVE_COMFY_KITCHEN_ADALN
        reinterpret_cast<KernelFnPtr>(&ck_adaln_rms_norm_bf16),
#else
        nullptr,
#endif
#ifdef HAVE_COMFY_KITCHEN_SAGE_SOL
        reinterpret_cast<KernelFnPtr>(&ck_attention_int8_mma),
        reinterpret_cast<KernelFnPtr>(&ck_attention_int8_workspace_bytes),
#else
        nullptr,
        nullptr,
#endif
#ifdef HAVE_COMFY_KITCHEN_CUTLASS_CONV3D
        reinterpret_cast<KernelFnPtr>(&ck_conv3d_fp16),
#else
        nullptr,
#endif
#ifdef HAVE_COMFY_KITCHEN_CUTLASS_INT8
        reinterpret_cast<KernelFnPtr>(&ck_gemm_int8_mma),
#else
        nullptr,
#endif
        reinterpret_cast<KernelFnPtr>(&clamp_bf16),
        reinterpret_cast<KernelFnPtr>(&clamp_f16),
        reinterpret_cast<KernelFnPtr>(&clamp_f32),
        reinterpret_cast<KernelFnPtr>(&col2im_1d_f32),
        reinterpret_cast<KernelFnPtr>(&concat_channels_bf16),
        reinterpret_cast<KernelFnPtr>(&conv1d_depthwise_f32),
        reinterpret_cast<KernelFnPtr>(&conv1d_f32),
        reinterpret_cast<KernelFnPtr>(&conv2d_depthwise_bf16),
        reinterpret_cast<KernelFnPtr>(&conv2d_depthwise_f16),
        reinterpret_cast<KernelFnPtr>(&conv2d_depthwise_f32),
        reinterpret_cast<KernelFnPtr>(&conv3d_bf16),
        reinterpret_cast<KernelFnPtr>(&conv3d_f16),
        reinterpret_cast<KernelFnPtr>(&conv3d_f32),
#ifdef HAVE_CONV3D_INT8_MMA
        reinterpret_cast<KernelFnPtr>(&conv3d_int8_mma),
#else
        nullptr,
#endif
        reinterpret_cast<KernelFnPtr>(&conv_transpose1d_f32),
        reinterpret_cast<KernelFnPtr>(&copy_strided),
        reinterpret_cast<KernelFnPtr>(&cudnn_conv2d_available),
        reinterpret_cast<KernelFnPtr>(&cudnn_conv2d_bf16_ex),
        reinterpret_cast<KernelFnPtr>(&cudnn_conv2d_bf16),
        reinterpret_cast<KernelFnPtr>(&cudnn_conv2d_f16_ex),
        reinterpret_cast<KernelFnPtr>(&cudnn_conv2d_f16),
        reinterpret_cast<KernelFnPtr>(&cudnn_conv2d_f16_workspace_bytes),
        reinterpret_cast<KernelFnPtr>(&cudnn_conv2d_nhwc_bf16),
        reinterpret_cast<KernelFnPtr>(&cudnn_conv2d_nhwc_f16),
        reinterpret_cast<KernelFnPtr>(&cudnn_conv2d_nhwc_prepare),
        reinterpret_cast<KernelFnPtr>(&cudnn_conv2d_prepare),
        reinterpret_cast<KernelFnPtr>(&cudnn_conv2d_workspace_bytes),
        reinterpret_cast<KernelFnPtr>(&cudnn_conv3d_bf16_ex),
        reinterpret_cast<KernelFnPtr>(&cudnn_conv3d_f16_ex),
        reinterpret_cast<KernelFnPtr>(&cudnn_conv3d_f32_ex),
        reinterpret_cast<KernelFnPtr>(&cudnn_conv3d_ndhwc_bf16),
        reinterpret_cast<KernelFnPtr>(&cudnn_conv3d_ndhwc_f16),
        reinterpret_cast<KernelFnPtr>(&cudnn_conv3d_ndhwc_f32),
        reinterpret_cast<KernelFnPtr>(&cudnn_conv3d_workspace_bytes),
        reinterpret_cast<KernelFnPtr>(&cudnn_release_scratch),
        reinterpret_cast<KernelFnPtr>(&cudnn_scratch_generation),
        reinterpret_cast<KernelFnPtr>(&cudnn_sdpa_available),
        reinterpret_cast<KernelFnPtr>(&cudnn_sdpa_bf16_ex),
        reinterpret_cast<KernelFnPtr>(&cudnn_sdpa_bf16),
        reinterpret_cast<KernelFnPtr>(&cudnn_sdpa_causal_bf16),
        reinterpret_cast<KernelFnPtr>(&cudnn_sdpa_causal_f16),
        reinterpret_cast<KernelFnPtr>(&cudnn_sdpa_causal_prepare),
        reinterpret_cast<KernelFnPtr>(&cudnn_sdpa_f16_ex),
        reinterpret_cast<KernelFnPtr>(&cudnn_sdpa_f16),
        reinterpret_cast<KernelFnPtr>(&cudnn_sdpa_f16_workspace_bytes),
        reinterpret_cast<KernelFnPtr>(&cudnn_sdpa_prepare),
        reinterpret_cast<KernelFnPtr>(&cudnn_sdpa_workspace_bytes),
        reinterpret_cast<KernelFnPtr>(&cudnn_set_external_workspace),
        reinterpret_cast<KernelFnPtr>(&dat2_aim_gate_f32),
        reinterpret_cast<KernelFnPtr>(&deformable_im2col_bf16),
        reinterpret_cast<KernelFnPtr>(&deformable_im2col_f32),
        reinterpret_cast<KernelFnPtr>(&euler_step_bf16),
        reinterpret_cast<KernelFnPtr>(&flash_attention_bf16),
        reinterpret_cast<KernelFnPtr>(&flash_attention_d128),
        reinterpret_cast<KernelFnPtr>(&flash_attention_d512_bf16),
        reinterpret_cast<KernelFnPtr>(&flash_attention_d512_f16),
        reinterpret_cast<KernelFnPtr>(&flash_attention_f16),
        reinterpret_cast<KernelFnPtr>(&flash_attention_fp16acc),
        reinterpret_cast<KernelFnPtr>(&flux2_vae_unpatchify_bf16),
        reinterpret_cast<KernelFnPtr>(&gated_residual_bf16),
        reinterpret_cast<KernelFnPtr>(&gated_residual_f16),
        reinterpret_cast<KernelFnPtr>(&gather_rows_bf16),
        reinterpret_cast<KernelFnPtr>(&geglu_bf16),
        reinterpret_cast<KernelFnPtr>(&gelu_tanh_bf16),
#ifdef HAVE_GEMM_FP8_GATED_RESIDUAL_TMA
        reinterpret_cast<KernelFnPtr>(&gemm_fp8_gated_residual_tma),
#else
        nullptr,
#endif
#ifdef HAVE_GEMM_FP8_GATED_RESIDUAL_TMA
        reinterpret_cast<KernelFnPtr>(&gemm_fp8_gated_residual_tma_workspace_bytes),
#else
        nullptr,
#endif
#ifdef HAVE_GEMM_FP8_TMA
        reinterpret_cast<KernelFnPtr>(&gemm_fp8_tma),
#else
        nullptr,
#endif
#ifdef HAVE_GEMM_INT8_MMA
        reinterpret_cast<KernelFnPtr>(&gemm_int8_mma),
#else
        nullptr,
#endif
#ifdef HAVE_GEMM_INT8_TMA
        reinterpret_cast<KernelFnPtr>(&gemm_int8_tma),
#else
        nullptr,
#endif
        reinterpret_cast<KernelFnPtr>(&gemm_nvfp4),
        reinterpret_cast<KernelFnPtr>(&gemm_nvfp4_tcgen05_available),
        reinterpret_cast<KernelFnPtr>(&gemm_nvfp4_tcgen05),
        reinterpret_cast<KernelFnPtr>(&gemm_nvfp4_tcgen05_swizzled_scale_bytes),
        reinterpret_cast<KernelFnPtr>(&gemm_nvfp4_tcgen05_swizzle_scales),
        reinterpret_cast<KernelFnPtr>(&gemm_nvfp4_tcgen05_workspace_bytes),
#ifdef HAVE_GEMM_W4A8_MMA
        reinterpret_cast<KernelFnPtr>(&gemm_w4a8_mma),
#else
        nullptr,
#endif
        reinterpret_cast<KernelFnPtr>(&gemv_int8_hadamard),
        reinterpret_cast<KernelFnPtr>(&global_avg_pool2d_bf16),
        reinterpret_cast<KernelFnPtr>(&global_avg_pool2d_f16),
        reinterpret_cast<KernelFnPtr>(&global_avg_pool2d_f32),
        reinterpret_cast<KernelFnPtr>(&group_norm_bf16),
        reinterpret_cast<KernelFnPtr>(&group_norm_f16),
#ifdef HAVE_COMFY_KITCHEN_GROUP_NORM_PAD3D
        reinterpret_cast<KernelFnPtr>(&group_norm_silu_pad3d),
#else
        nullptr,
#endif
#ifdef HAVE_COMFY_KITCHEN_GROUP_NORM_PAD3D
        reinterpret_cast<KernelFnPtr>(&group_norm_silu_pad3d_workspace_bytes),
#else
        nullptr,
#endif
#ifdef HAVE_CONV3D_INT8_MMA
        reinterpret_cast<KernelFnPtr>(&group_norm_silu_quantize_int8),
#else
        nullptr,
#endif
#ifdef HAVE_COMFY_KITCHEN_GROUP_NORM_PAD3D
        reinterpret_cast<KernelFnPtr>(&group_norm_stats_3d),
#else
        nullptr,
#endif
        reinterpret_cast<KernelFnPtr>(&im2col_1d_f32),
        reinterpret_cast<KernelFnPtr>(&im2col_bf16),
        reinterpret_cast<KernelFnPtr>(&im2col_f16),
        reinterpret_cast<KernelFnPtr>(&im2col_f32),
        reinterpret_cast<KernelFnPtr>(&interpolate_bicubic_bf16),
        reinterpret_cast<KernelFnPtr>(&interpolate_bicubic_f16),
        reinterpret_cast<KernelFnPtr>(&interpolate_bicubic_f32),
        reinterpret_cast<KernelFnPtr>(&interpolate_bilinear_bf16),
        reinterpret_cast<KernelFnPtr>(&interpolate_bilinear_f16),
        reinterpret_cast<KernelFnPtr>(&interpolate_bilinear_f32),
        reinterpret_cast<KernelFnPtr>(&l2_normalize_f32),
        reinterpret_cast<KernelFnPtr>(&layer_norm_bf16),
        reinterpret_cast<KernelFnPtr>(&layer_norm_f16),
        reinterpret_cast<KernelFnPtr>(&layer_norm_f32),
        reinterpret_cast<KernelFnPtr>(&layer_scale_residual_bf16_f32),
        reinterpret_cast<KernelFnPtr>(&layer_scale_residual_f16_f32),
        reinterpret_cast<KernelFnPtr>(&lokr_expand_chunk),
        reinterpret_cast<KernelFnPtr>(&lora_bake_fp8_rowwise),
        reinterpret_cast<KernelFnPtr>(&lora_bake_int8_hadamard),
        reinterpret_cast<KernelFnPtr>(&lora_bake_nvfp4),
        reinterpret_cast<KernelFnPtr>(&modulate_bf16),
        reinterpret_cast<KernelFnPtr>(&modulate_f16),
        reinterpret_cast<KernelFnPtr>(&moe_combine),
        reinterpret_cast<KernelFnPtr>(&moe_grouped_gemm),
        reinterpret_cast<KernelFnPtr>(&moe_grouped_gemm_swiglu),
        reinterpret_cast<KernelFnPtr>(&moe_permute),
        reinterpret_cast<KernelFnPtr>(&moe_topk_softmax),
        reinterpret_cast<KernelFnPtr>(&mul_bf16),
        reinterpret_cast<KernelFnPtr>(&mul_f16),
        reinterpret_cast<KernelFnPtr>(&mul_f32),
        reinterpret_cast<KernelFnPtr>(&nchw_to_nhwc_bf16),
        reinterpret_cast<KernelFnPtr>(&nchw_to_rgb8_bf16),
        reinterpret_cast<KernelFnPtr>(&nchw_to_rgb8_f16),
        reinterpret_cast<KernelFnPtr>(&nchw_to_rgb8_f32),
        reinterpret_cast<KernelFnPtr>(&ncl_to_nlc_f32),
#ifdef HAVE_COMFY_KITCHEN_NA3D
        reinterpret_cast<KernelFnPtr>(&neighborhood_attention_3d),
#else
        nullptr,
#endif
        reinterpret_cast<KernelFnPtr>(&nhwc_to_nchw_add_bias_bf16),
        reinterpret_cast<KernelFnPtr>(&nhwc_to_nchw_add_bias_f16),
        reinterpret_cast<KernelFnPtr>(&nhwc_to_nchw_add_bias_f32),
        reinterpret_cast<KernelFnPtr>(&nhwc_to_nchw_bf16),
        reinterpret_cast<KernelFnPtr>(&nlc_to_ncl_add_bias_f32),
        reinterpret_cast<KernelFnPtr>(&pad_replicate_1d),
        reinterpret_cast<KernelFnPtr>(&qk_norm_rope_bf16),
        reinterpret_cast<KernelFnPtr>(&qk_norm_rope_split_per_head_bf16),
        reinterpret_cast<KernelFnPtr>(&qk_rms_norm_bf16),
        reinterpret_cast<KernelFnPtr>(&qkv_norm_rope_bf16),
        reinterpret_cast<KernelFnPtr>(&qkv_norm_rope_quantize_int8),
        reinterpret_cast<KernelFnPtr>(&qkv_norm_rope_quantize_workspace_bytes),
        reinterpret_cast<KernelFnPtr>(&quantize_fp8_rowwise),
        reinterpret_cast<KernelFnPtr>(&quantize_int8_hadamard),
        reinterpret_cast<KernelFnPtr>(&resample_1d_sinc_f32),
        reinterpret_cast<KernelFnPtr>(&residual_rms_norm_adaln_bf16),
        reinterpret_cast<KernelFnPtr>(&residual_rms_norm_adaln_quantize_fp8),
        reinterpret_cast<KernelFnPtr>(&rms_norm_bf16),
        reinterpret_cast<KernelFnPtr>(&rms_norm_f16),
        reinterpret_cast<KernelFnPtr>(&rms_norm_f32),
        reinterpret_cast<KernelFnPtr>(&rms_norm_zero_centered_bf16),
        reinterpret_cast<KernelFnPtr>(&rms_norm_zero_centered_f16),
        reinterpret_cast<KernelFnPtr>(&rms_norm_zero_centered_f32),
        reinterpret_cast<KernelFnPtr>(&rope_4d_bf16),
        reinterpret_cast<KernelFnPtr>(&rope_nd),
        reinterpret_cast<KernelFnPtr>(&rope_split_per_head_bf16),
        reinterpret_cast<KernelFnPtr>(&scale_bf16),
        reinterpret_cast<KernelFnPtr>(&scaled_softmax_f32),
        reinterpret_cast<KernelFnPtr>(&scale_f16),
        reinterpret_cast<KernelFnPtr>(&scale_f32),
        reinterpret_cast<KernelFnPtr>(&sigmoid_gate_bf16),
        reinterpret_cast<KernelFnPtr>(&silu_bf16),
        reinterpret_cast<KernelFnPtr>(&silu_f16),
        reinterpret_cast<KernelFnPtr>(&silu_f32),
        reinterpret_cast<KernelFnPtr>(&situ_bf16),
        reinterpret_cast<KernelFnPtr>(&snake_beta_f32),
        reinterpret_cast<KernelFnPtr>(&snake_f32),
        reinterpret_cast<KernelFnPtr>(&softmax_bf16),
        reinterpret_cast<KernelFnPtr>(&softmax_f16),
        reinterpret_cast<KernelFnPtr>(&spatial_gate_bf16),
        reinterpret_cast<KernelFnPtr>(&spatial_gate_f16),
        reinterpret_cast<KernelFnPtr>(&spatial_gate_f32),
#ifdef HAVE_SVDQUANT
        reinterpret_cast<KernelFnPtr>(&svdquant_gemm),
#else
        nullptr,
#endif
#ifdef HAVE_SVDQUANT
        reinterpret_cast<KernelFnPtr>(&svdquant_quantize),
#else
        nullptr,
#endif
        reinterpret_cast<KernelFnPtr>(&swiglu_bf16),
        reinterpret_cast<KernelFnPtr>(&tanh_gated_residual_bf16),
        reinterpret_cast<KernelFnPtr>(&tanh_gated_residual_f16),
        reinterpret_cast<KernelFnPtr>(&unary_activation_bf16),
        reinterpret_cast<KernelFnPtr>(&unary_activation_f16),
        reinterpret_cast<KernelFnPtr>(&unary_activation_f32),
        reinterpret_cast<KernelFnPtr>(&upsample_nearest_2x_bf16),
#ifdef HAVE_GEMM_W4A8_MMA
        reinterpret_cast<KernelFnPtr>(&w4a8_unpack),
#else
        nullptr,
#endif
#ifdef HAVE_COMFY_KITCHEN_NA3D
        reinterpret_cast<KernelFnPtr>(&window_attention_3d),
#else
        nullptr,
#endif
        reinterpret_cast<KernelFnPtr>(&window_attention_bf16),
        reinterpret_cast<KernelFnPtr>(&window_attention_f32),
        reinterpret_cast<KernelFnPtr>(&window_partition_bf16),
        reinterpret_cast<KernelFnPtr>(&window_partition_f32),
        reinterpret_cast<KernelFnPtr>(&window_reverse_bf16),
        reinterpret_cast<KernelFnPtr>(&window_reverse_f32),
    };
    return &kTable;
}
