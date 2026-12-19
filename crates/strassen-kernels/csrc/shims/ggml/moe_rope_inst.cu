// SPDX-License-Identifier: Apache-2.0
//
// Single-inclusion wrapper for unmodified upstream `ggml/src/ggml-cuda/topk-moe.cu`
// and `ggml/src/ggml-cuda/rope.cu` (`cr-401` M2A).

#include "kernel_table.hpp"
#include "ggml-cuda/topk-moe.cu"
#include "ggml-cuda/rope.cu"
#include "ggml/internal.cuh"

namespace strassen_ggml {

template <bool has_bias>
static int launch_topk_moe_bias(const StrassenGgmlTopkMoeDesc & d, const topk_moe_config & cfg, cudaStream_t stream) {
    const int rows_per_block = TOPK_MOE_ROWS_PER_BLOCK;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const dim3 grid_dims((d.n_rows + rows_per_block - 1) / rows_per_block, 1, 1);
    const dim3 block_dims(warp_size, rows_per_block, 1);
    const ggml_cuda_kernel_launch_params lp(grid_dims, block_dims, 0, stream);
    float * bias_ptr = const_cast<float *>(d.bias);

    switch (d.n_experts) {
        case   1: ggml_cuda_kernel_launch(topk_moe_cuda<  1, has_bias>, lp, d.logits, d.weights_out, d.ids_out, bias_ptr, d.n_rows, d.n_expert_used, d.clamp_val, d.scale_val, cfg); break;
        case   2: ggml_cuda_kernel_launch(topk_moe_cuda<  2, has_bias>, lp, d.logits, d.weights_out, d.ids_out, bias_ptr, d.n_rows, d.n_expert_used, d.clamp_val, d.scale_val, cfg); break;
        case   4: ggml_cuda_kernel_launch(topk_moe_cuda<  4, has_bias>, lp, d.logits, d.weights_out, d.ids_out, bias_ptr, d.n_rows, d.n_expert_used, d.clamp_val, d.scale_val, cfg); break;
        case   8: ggml_cuda_kernel_launch(topk_moe_cuda<  8, has_bias>, lp, d.logits, d.weights_out, d.ids_out, bias_ptr, d.n_rows, d.n_expert_used, d.clamp_val, d.scale_val, cfg); break;
        case  16: ggml_cuda_kernel_launch(topk_moe_cuda< 16, has_bias>, lp, d.logits, d.weights_out, d.ids_out, bias_ptr, d.n_rows, d.n_expert_used, d.clamp_val, d.scale_val, cfg); break;
        case  32: ggml_cuda_kernel_launch(topk_moe_cuda< 32, has_bias>, lp, d.logits, d.weights_out, d.ids_out, bias_ptr, d.n_rows, d.n_expert_used, d.clamp_val, d.scale_val, cfg); break;
        case  64: ggml_cuda_kernel_launch(topk_moe_cuda< 64, has_bias>, lp, d.logits, d.weights_out, d.ids_out, bias_ptr, d.n_rows, d.n_expert_used, d.clamp_val, d.scale_val, cfg); break;
        case 128: ggml_cuda_kernel_launch(topk_moe_cuda<128, has_bias>, lp, d.logits, d.weights_out, d.ids_out, bias_ptr, d.n_rows, d.n_expert_used, d.clamp_val, d.scale_val, cfg); break;
        case 256: ggml_cuda_kernel_launch(topk_moe_cuda<256, has_bias>, lp, d.logits, d.weights_out, d.ids_out, bias_ptr, d.n_rows, d.n_expert_used, d.clamp_val, d.scale_val, cfg); break;
        case 288: ggml_cuda_kernel_launch(topk_moe_cuda<288, has_bias>, lp, d.logits, d.weights_out, d.ids_out, bias_ptr, d.n_rows, d.n_expert_used, d.clamp_val, d.scale_val, cfg); break;
        case 384: ggml_cuda_kernel_launch(topk_moe_cuda<384, has_bias>, lp, d.logits, d.weights_out, d.ids_out, bias_ptr, d.n_rows, d.n_expert_used, d.clamp_val, d.scale_val, cfg); break;
        case 512: ggml_cuda_kernel_launch(topk_moe_cuda<512, has_bias>, lp, d.logits, d.weights_out, d.ids_out, bias_ptr, d.n_rows, d.n_expert_used, d.clamp_val, d.scale_val, cfg); break;
        case 576: ggml_cuda_kernel_launch(topk_moe_cuda<576, has_bias>, lp, d.logits, d.weights_out, d.ids_out, bias_ptr, d.n_rows, d.n_expert_used, d.clamp_val, d.scale_val, cfg); break;
        default:  return static_cast<int>(cudaErrorNotSupported);
    }
    return static_cast<int>(cudaGetLastError());
}

int launch_topk_moe(const StrassenGgmlTopkMoeDesc & d, cudaStream_t stream) {
    topk_moe_config cfg{};
    cfg.use_sigmoid = (d.use_sigmoid != 0);
    cfg.use_sqrt_softplus = (d.use_sqrt_softplus != 0);
    cfg.with_norm = (d.with_norm != 0);
    cfg.delayed_softmax = (d.delayed_softmax != 0);
    cfg.n_groups = d.n_groups;
    cfg.n_group_used = d.n_group_used;
    cfg.norm_bias = d.norm_bias;

    if (d.bias != nullptr) {
        return launch_topk_moe_bias<true>(d, cfg, stream);
    }
    return launch_topk_moe_bias<false>(d, cfg, stream);
}

int launch_rope(const StrassenGgmlRopeDesc & d, cudaStream_t stream) {
    const int nr = d.ne01 * d.ne02 * d.ne03;
    const int n_offs = 0;
    const bool inplace = (d.inplace != 0);

    const bool is_neox = (d.mode & GGML_ROPE_TYPE_NEOX) != 0;
    const bool is_mrope = (d.mode & GGML_ROPE_TYPE_MROPE) != 0;
    const bool is_imrope = (d.mode == GGML_ROPE_TYPE_IMROPE);
    const bool is_vision = (d.mode == GGML_ROPE_TYPE_VISION);

    mrope_sections sections{};
    sections.v[0] = d.section0;
    sections.v[1] = d.section1;
    sections.v[2] = d.section2;
    sections.v[3] = d.section3;

    rope_corr_dims corr_dims{};
    ggml_rope_yarn_corr_dims(
        d.n_dims, d.n_ctx_orig, d.freq_base, d.beta_fast, d.beta_slow, d.truncate != 0, corr_dims.v);

    const ggml_type st = static_cast<ggml_type>(d.src_type);
    const ggml_type dt = static_cast<ggml_type>(d.dst_type);

    if (is_neox) {
        if (st == GGML_TYPE_F32 && dt == GGML_TYPE_F32) {
            rope_neox_cuda<true, float, float>(
                static_cast<const float *>(d.src), static_cast<float *>(d.dst),
                d.ne00, d.ne01, d.ne02, d.s01, d.s02, d.s03, d.s1, d.s2, d.s3,
                d.n_dims, n_offs, nr, d.pos, d.freq_scale, d.freq_base, d.ext_factor, d.attn_factor,
                corr_dims, d.freq_factors, d.row_indices, d.set_rows_stride, inplace, stream);
        } else if (st == GGML_TYPE_F32 && dt == GGML_TYPE_F16) {
            rope_neox_cuda<true, float, half>(
                static_cast<const float *>(d.src), static_cast<half *>(d.dst),
                d.ne00, d.ne01, d.ne02, d.s01, d.s02, d.s03, d.s1, d.s2, d.s3,
                d.n_dims, n_offs, nr, d.pos, d.freq_scale, d.freq_base, d.ext_factor, d.attn_factor,
                corr_dims, d.freq_factors, d.row_indices, d.set_rows_stride, inplace, stream);
        } else if (st == GGML_TYPE_F16 && dt == GGML_TYPE_F16) {
            rope_neox_cuda<true, half, half>(
                static_cast<const half *>(d.src), static_cast<half *>(d.dst),
                d.ne00, d.ne01, d.ne02, d.s01, d.s02, d.s03, d.s1, d.s2, d.s3,
                d.n_dims, n_offs, nr, d.pos, d.freq_scale, d.freq_base, d.ext_factor, d.attn_factor,
                corr_dims, d.freq_factors, d.row_indices, d.set_rows_stride, inplace, stream);
        } else if (st == GGML_TYPE_BF16 && dt == GGML_TYPE_BF16) {
            rope_neox_cuda<true, nv_bfloat16, nv_bfloat16>(
                static_cast<const nv_bfloat16 *>(d.src), static_cast<nv_bfloat16 *>(d.dst),
                d.ne00, d.ne01, d.ne02, d.s01, d.s02, d.s03, d.s1, d.s2, d.s3,
                d.n_dims, n_offs, nr, d.pos, d.freq_scale, d.freq_base, d.ext_factor, d.attn_factor,
                corr_dims, d.freq_factors, d.row_indices, d.set_rows_stride, inplace, stream);
        } else if (st == GGML_TYPE_BF16 && dt == GGML_TYPE_F16) {
            rope_neox_cuda<true, nv_bfloat16, half>(
                static_cast<const nv_bfloat16 *>(d.src), static_cast<half *>(d.dst),
                d.ne00, d.ne01, d.ne02, d.s01, d.s02, d.s03, d.s1, d.s2, d.s3,
                d.n_dims, n_offs, nr, d.pos, d.freq_scale, d.freq_base, d.ext_factor, d.attn_factor,
                corr_dims, d.freq_factors, d.row_indices, d.set_rows_stride, inplace, stream);
        } else {
            return static_cast<int>(cudaErrorNotSupported);
        }
    } else if (is_mrope && !is_vision) {
        if (st == GGML_TYPE_F32 && dt == GGML_TYPE_F32) {
            rope_multi_cuda<true, float, float>(
                static_cast<const float *>(d.src), static_cast<float *>(d.dst),
                d.ne00, d.ne01, d.ne02, d.s01, d.s02, d.s03, d.s1, d.s2, d.s3,
                d.n_dims, n_offs, nr, d.pos, d.freq_scale, d.freq_base, d.ext_factor, d.attn_factor,
                corr_dims, d.freq_factors, sections, is_imrope, d.row_indices, d.set_rows_stride, inplace, stream);
        } else if (st == GGML_TYPE_F32 && dt == GGML_TYPE_F16) {
            rope_multi_cuda<true, float, half>(
                static_cast<const float *>(d.src), static_cast<half *>(d.dst),
                d.ne00, d.ne01, d.ne02, d.s01, d.s02, d.s03, d.s1, d.s2, d.s3,
                d.n_dims, n_offs, nr, d.pos, d.freq_scale, d.freq_base, d.ext_factor, d.attn_factor,
                corr_dims, d.freq_factors, sections, is_imrope, d.row_indices, d.set_rows_stride, inplace, stream);
        } else if (st == GGML_TYPE_F16 && dt == GGML_TYPE_F16) {
            rope_multi_cuda<true, half, half>(
                static_cast<const half *>(d.src), static_cast<half *>(d.dst),
                d.ne00, d.ne01, d.ne02, d.s01, d.s02, d.s03, d.s1, d.s2, d.s3,
                d.n_dims, n_offs, nr, d.pos, d.freq_scale, d.freq_base, d.ext_factor, d.attn_factor,
                corr_dims, d.freq_factors, sections, is_imrope, d.row_indices, d.set_rows_stride, inplace, stream);
        } else if (st == GGML_TYPE_BF16 && dt == GGML_TYPE_BF16) {
            rope_multi_cuda<true, nv_bfloat16, nv_bfloat16>(
                static_cast<const nv_bfloat16 *>(d.src), static_cast<nv_bfloat16 *>(d.dst),
                d.ne00, d.ne01, d.ne02, d.s01, d.s02, d.s03, d.s1, d.s2, d.s3,
                d.n_dims, n_offs, nr, d.pos, d.freq_scale, d.freq_base, d.ext_factor, d.attn_factor,
                corr_dims, d.freq_factors, sections, is_imrope, d.row_indices, d.set_rows_stride, inplace, stream);
        } else if (st == GGML_TYPE_BF16 && dt == GGML_TYPE_F16) {
            rope_multi_cuda<true, nv_bfloat16, half>(
                static_cast<const nv_bfloat16 *>(d.src), static_cast<half *>(d.dst),
                d.ne00, d.ne01, d.ne02, d.s01, d.s02, d.s03, d.s1, d.s2, d.s3,
                d.n_dims, n_offs, nr, d.pos, d.freq_scale, d.freq_base, d.ext_factor, d.attn_factor,
                corr_dims, d.freq_factors, sections, is_imrope, d.row_indices, d.set_rows_stride, inplace, stream);
        } else {
            return static_cast<int>(cudaErrorNotSupported);
        }
    } else if (is_vision) {
        if (st == GGML_TYPE_F32 && dt == GGML_TYPE_F32) {
            rope_vision_cuda<true>(
                static_cast<const float *>(d.src), static_cast<float *>(d.dst),
                d.ne00, d.ne01, d.ne02, d.s01, d.s02, d.s03, d.s1, d.s2, d.s3,
                d.n_dims, nr, d.pos, d.freq_scale, d.freq_base, d.ext_factor, d.attn_factor,
                corr_dims, d.freq_factors, sections, stream);
        } else if (st == GGML_TYPE_F16 && dt == GGML_TYPE_F16) {
            rope_vision_cuda<true>(
                static_cast<const half *>(d.src), static_cast<half *>(d.dst),
                d.ne00, d.ne01, d.ne02, d.s01, d.s02, d.s03, d.s1, d.s2, d.s3,
                d.n_dims, nr, d.pos, d.freq_scale, d.freq_base, d.ext_factor, d.attn_factor,
                corr_dims, d.freq_factors, sections, stream);
        } else if (st == GGML_TYPE_BF16 && dt == GGML_TYPE_BF16) {
            rope_vision_cuda<true>(
                static_cast<const nv_bfloat16 *>(d.src), static_cast<nv_bfloat16 *>(d.dst),
                d.ne00, d.ne01, d.ne02, d.s01, d.s02, d.s03, d.s1, d.s2, d.s3,
                d.n_dims, nr, d.pos, d.freq_scale, d.freq_base, d.ext_factor, d.attn_factor,
                corr_dims, d.freq_factors, sections, stream);
        } else {
            return static_cast<int>(cudaErrorNotSupported);
        }
    } else {
        if (st == GGML_TYPE_F32 && dt == GGML_TYPE_F32) {
            rope_norm_cuda<true, float, float>(
                static_cast<const float *>(d.src), static_cast<float *>(d.dst),
                d.ne00, d.ne01, d.ne02, d.s01, d.s02, d.s03, d.s1, d.s2, d.s3,
                d.n_dims, n_offs, nr, d.pos, d.freq_scale, d.freq_base, d.ext_factor, d.attn_factor,
                corr_dims, d.freq_factors, d.row_indices, d.set_rows_stride, inplace, stream);
        } else if (st == GGML_TYPE_F32 && dt == GGML_TYPE_F16) {
            rope_norm_cuda<true, float, half>(
                static_cast<const float *>(d.src), static_cast<half *>(d.dst),
                d.ne00, d.ne01, d.ne02, d.s01, d.s02, d.s03, d.s1, d.s2, d.s3,
                d.n_dims, n_offs, nr, d.pos, d.freq_scale, d.freq_base, d.ext_factor, d.attn_factor,
                corr_dims, d.freq_factors, d.row_indices, d.set_rows_stride, inplace, stream);
        } else if (st == GGML_TYPE_F16 && dt == GGML_TYPE_F16) {
            rope_norm_cuda<true, half, half>(
                static_cast<const half *>(d.src), static_cast<half *>(d.dst),
                d.ne00, d.ne01, d.ne02, d.s01, d.s02, d.s03, d.s1, d.s2, d.s3,
                d.n_dims, n_offs, nr, d.pos, d.freq_scale, d.freq_base, d.ext_factor, d.attn_factor,
                corr_dims, d.freq_factors, d.row_indices, d.set_rows_stride, inplace, stream);
        } else if (st == GGML_TYPE_BF16 && dt == GGML_TYPE_BF16) {
            rope_norm_cuda<true, nv_bfloat16, nv_bfloat16>(
                static_cast<const nv_bfloat16 *>(d.src), static_cast<nv_bfloat16 *>(d.dst),
                d.ne00, d.ne01, d.ne02, d.s01, d.s02, d.s03, d.s1, d.s2, d.s3,
                d.n_dims, n_offs, nr, d.pos, d.freq_scale, d.freq_base, d.ext_factor, d.attn_factor,
                corr_dims, d.freq_factors, d.row_indices, d.set_rows_stride, inplace, stream);
        } else if (st == GGML_TYPE_BF16 && dt == GGML_TYPE_F16) {
            rope_norm_cuda<true, nv_bfloat16, half>(
                static_cast<const nv_bfloat16 *>(d.src), static_cast<half *>(d.dst),
                d.ne00, d.ne01, d.ne02, d.s01, d.s02, d.s03, d.s1, d.s2, d.s3,
                d.n_dims, n_offs, nr, d.pos, d.freq_scale, d.freq_base, d.ext_factor, d.attn_factor,
                corr_dims, d.freq_factors, d.row_indices, d.set_rows_stride, inplace, stream);
        } else {
            return static_cast<int>(cudaErrorNotSupported);
        }
    }
    return static_cast<int>(cudaGetLastError());
}

} // namespace strassen_ggml
