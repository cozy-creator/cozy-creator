// SPDX-License-Identifier: Apache-2.0
//
// Single-inclusion wrapper for unmodified upstream `ggml/src/ggml-cuda/mmvq.cu`
// (`cr-401` M2A). Exposes hidden-visibility `strassen_ggml::launch_mmvq` calling
// `mul_mat_vec_q_switch_ncols_dst<T>` directly on caller-provided varena Q8_1
// activations (zero `ggml_cuda_pool` / `cudaMalloc` allocations).

#include "kernel_table.hpp"
#include "mmvq.cu"
#include "ggml/internal.cuh"

namespace strassen_ggml {

int mmvq_mmid_max_batch(ggml_type type, int cc) {
    return get_mmvq_mmid_max_batch(type, cc);
}

int launch_mmvq(const StrassenGgmlMmvqDesc & d, cudaStream_t stream) {
    ggml_cuda_mm_fusion_args_device fusion{};
    fusion.x_bias = d.x_bias;
    fusion.gate = d.gate;
    fusion.gate_bias = d.gate_bias;
    fusion.glu_op = static_cast<ggml_glu_op>(d.glu_op);
    fusion.glu_limit = d.glu_limit;

    const ggml_type wt = static_cast<ggml_type>(d.weight_type);
    switch (wt) {
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0>(
                d.vx, d.vy_q8_1, d.ids, fusion, d.dst,
                d.ncols_x, d.nrows_x, d.ncols_dst,
                d.stride_row_x, d.stride_col_y, d.stride_col_dst,
                d.nchannels_x, d.nchannels_y, d.nchannels_dst,
                d.stride_channel_x, d.stride_channel_y, d.stride_channel_dst,
                d.nsamples_x, d.nsamples_dst,
                d.stride_sample_x, d.stride_sample_y, d.stride_sample_dst,
                d.ids_stride, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_1>(
                d.vx, d.vy_q8_1, d.ids, fusion, d.dst,
                d.ncols_x, d.nrows_x, d.ncols_dst,
                d.stride_row_x, d.stride_col_y, d.stride_col_dst,
                d.nchannels_x, d.nchannels_y, d.nchannels_dst,
                d.stride_channel_x, d.stride_channel_y, d.stride_channel_dst,
                d.nsamples_x, d.nsamples_dst,
                d.stride_sample_x, d.stride_sample_y, d.stride_sample_dst,
                d.ids_stride, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_0>(
                d.vx, d.vy_q8_1, d.ids, fusion, d.dst,
                d.ncols_x, d.nrows_x, d.ncols_dst,
                d.stride_row_x, d.stride_col_y, d.stride_col_dst,
                d.nchannels_x, d.nchannels_y, d.nchannels_dst,
                d.stride_channel_x, d.stride_channel_y, d.stride_channel_dst,
                d.nsamples_x, d.nsamples_dst,
                d.stride_sample_x, d.stride_sample_y, d.stride_sample_dst,
                d.ids_stride, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_1>(
                d.vx, d.vy_q8_1, d.ids, fusion, d.dst,
                d.ncols_x, d.nrows_x, d.ncols_dst,
                d.stride_row_x, d.stride_col_y, d.stride_col_dst,
                d.nchannels_x, d.nchannels_y, d.nchannels_dst,
                d.stride_channel_x, d.stride_channel_y, d.stride_channel_dst,
                d.nsamples_x, d.nsamples_dst,
                d.stride_sample_x, d.stride_sample_y, d.stride_sample_dst,
                d.ids_stride, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0>(
                d.vx, d.vy_q8_1, d.ids, fusion, d.dst,
                d.ncols_x, d.nrows_x, d.ncols_dst,
                d.stride_row_x, d.stride_col_y, d.stride_col_dst,
                d.nchannels_x, d.nchannels_y, d.nchannels_dst,
                d.stride_channel_x, d.stride_channel_y, d.stride_channel_dst,
                d.nsamples_x, d.nsamples_dst,
                d.stride_sample_x, d.stride_sample_y, d.stride_sample_dst,
                d.ids_stride, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_K>(
                d.vx, d.vy_q8_1, d.ids, fusion, d.dst,
                d.ncols_x, d.nrows_x, d.ncols_dst,
                d.stride_row_x, d.stride_col_y, d.stride_col_dst,
                d.nchannels_x, d.nchannels_y, d.nchannels_dst,
                d.stride_channel_x, d.stride_channel_y, d.stride_channel_dst,
                d.nsamples_x, d.nsamples_dst,
                d.stride_sample_x, d.stride_sample_y, d.stride_sample_dst,
                d.ids_stride, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_K>(
                d.vx, d.vy_q8_1, d.ids, fusion, d.dst,
                d.ncols_x, d.nrows_x, d.ncols_dst,
                d.stride_row_x, d.stride_col_y, d.stride_col_dst,
                d.nchannels_x, d.nchannels_y, d.nchannels_dst,
                d.stride_channel_x, d.stride_channel_y, d.stride_channel_dst,
                d.nsamples_x, d.nsamples_dst,
                d.stride_sample_x, d.stride_sample_y, d.stride_sample_dst,
                d.ids_stride, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_K>(
                d.vx, d.vy_q8_1, d.ids, fusion, d.dst,
                d.ncols_x, d.nrows_x, d.ncols_dst,
                d.stride_row_x, d.stride_col_y, d.stride_col_dst,
                d.nchannels_x, d.nchannels_y, d.nchannels_dst,
                d.stride_channel_x, d.stride_channel_y, d.stride_channel_dst,
                d.nsamples_x, d.nsamples_dst,
                d.stride_sample_x, d.stride_sample_y, d.stride_sample_dst,
                d.ids_stride, stream);
            break;
        default:
            return static_cast<int>(cudaErrorNotSupported);
    }
    return static_cast<int>(cudaGetLastError());
}

} // namespace strassen_ggml
