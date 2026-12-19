// SPDX-License-Identifier: Apache-2.0
//
// Single-inclusion wrapper for unmodified upstream `ggml/src/ggml-cuda/gated_delta_net.cu`
// and `ggml/src/ggml-cuda/ssm-conv.cu` (`cr-401` M2A).

#include "kernel_table.hpp"
#include "gated_delta_net.cu"
#include "ssm-conv.cu"
#include "ggml/internal.cuh"

#include <cmath>

namespace strassen_ggml {

int launch_gdn(const StrassenGgmlGdnDesc & d, cudaStream_t stream) {
    const float scale = (d.scale != 0.0f) ? d.scale : (1.0f / std::sqrt(static_cast<float>(d.s_v)));
    const bool kda = (d.kda != 0);

    // Try chunked Tensor Core MMA prefill path when eligible (`S_v == 128`, non-KDA, `n_tokens > 1`).
    if (d.allow_mma_prefill != 0 && !kda && d.s_v == 128 && d.n_tokens > 1) {
        const int dev = ggml_cuda_get_device();
        ggml_cuda_gdn_mma_args mma_args{};
        mma_args.q = d.q;
        mma_args.k = d.k;
        mma_args.v = d.v;
        mma_args.g = d.g;
        mma_args.beta = d.beta;
        mma_args.state = d.state_in;
        mma_args.dst = d.dst;
        mma_args.state_out = d.state_out;
        mma_args.H = d.h_v;
        mma_args.H_k = d.h_qk;
        mma_args.n_tokens = d.n_tokens;
        mma_args.n_seqs = d.n_seqs;
        mma_args.rq3 = d.rq3;
        mma_args.sq1 = d.sq1;
        mma_args.sq2 = d.sq2;
        mma_args.sq3 = d.sq3;
        mma_args.sv1 = d.sv1;
        mma_args.sv2 = d.sv2;
        mma_args.sv3 = d.sv3;
        mma_args.sb1 = d.sb1;
        mma_args.sb2 = d.sb2;
        mma_args.sb3 = d.sb3;
        mma_args.scale = scale;
        mma_args.eligible = true;
        if (ggml_cuda_gdn_mma_launch(dev, mma_args, stream)) {
            return static_cast<int>(cudaGetLastError());
        }
    }

    const int64_t state_slot_stride =
        static_cast<int64_t>(d.s_v) * static_cast<int64_t>(d.s_v) *
        static_cast<int64_t>(d.h_v) * static_cast<int64_t>(d.n_seqs);
    const gdn_replay_args no_replay{};

    if (kda) {
        launch_gated_delta_net<true, false, false>(
            d.q, d.k, d.v, d.g, d.beta, d.state_in, d.dst, d.state_out,
            d.s_v, d.h_v, d.n_tokens, d.n_seqs,
            d.sq1, d.sq2, d.sq3, d.sv1, d.sv2, d.sv3, d.sb1, d.sb2, d.sb3,
            d.h_qk, d.rq3, scale, state_slot_stride, 1, no_replay, stream, false);
    } else {
        launch_gated_delta_net<false, false, false>(
            d.q, d.k, d.v, d.g, d.beta, d.state_in, d.dst, d.state_out,
            d.s_v, d.h_v, d.n_tokens, d.n_seqs,
            d.sq1, d.sq2, d.sq3, d.sv1, d.sv2, d.sv3, d.sb1, d.sb2, d.sb3,
            d.h_qk, d.rq3, scale, state_slot_stride, 1, no_replay, stream, false);
    }
    return static_cast<int>(cudaGetLastError());
}

int launch_ssm_conv(const StrassenGgmlSsmConvDesc & d, cudaStream_t stream) {
    if (d.apply_silu != 0) {
        ssm_conv_f32_cuda<true>(
            d.src0, d.src1, d.bias,
            d.src0_nb0, d.src0_nb1, d.src0_nb2, d.src1_nb1,
            d.dst, d.dst_nb0, d.dst_nb1, d.dst_nb2,
            d.nc, d.nr, d.n_t, d.n_s, stream);
    } else {
        ssm_conv_f32_cuda<false>(
            d.src0, d.src1, nullptr,
            d.src0_nb0, d.src0_nb1, d.src0_nb2, d.src1_nb1,
            d.dst, d.dst_nb0, d.dst_nb1, d.dst_nb2,
            d.nc, d.nr, d.n_t, d.n_s, stream);
    }
    return static_cast<int>(cudaGetLastError());
}

int launch_ssm_conv_state(const StrassenGgmlSsmConvStateDesc & d, cudaStream_t stream) {
    constexpr int kThreads = 128;
    ggml_cuda_ssm_conv_state args{};
    args.state = d.state;
    args.state_sc = d.state_sc;
    args.state_sj = d.state_sj;
    args.state_ss = d.state_ss;
    args.cols = d.cols;
    args.cols_ss = d.cols_ss;
    args.x = d.x;
    args.x_st = d.x_st;
    args.x_ss = d.x_ss;
    args.store = d.store;
    args.store_sc = d.store_sc;
    args.store_sj = d.store_sj;
    args.store_ss = d.store_ss;
    args.n_dst = d.n_dst;

    const dim3 blocks(d.n_s, d.nr / kThreads, 1);
    const ggml_cuda_kernel_launch_params lp(blocks, kThreads, 0, stream);
    ggml_cuda_kernel_launch(
        ssm_conv_state_f32<kThreads, 4>, lp,
        args, d.conv_w, d.conv_w_nb1, d.silu_dst, d.silu_dst_nb1, d.silu_dst_nb2,
        static_cast<int64_t>(d.n_t));
    return static_cast<int>(cudaGetLastError());
}

} // namespace strassen_ggml
