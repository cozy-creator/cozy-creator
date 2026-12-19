// SPDX-License-Identifier: Apache-2.0
// DAT2 adaptive interaction module (AIM) gating fusion kernel.
// Compiled WITHOUT `--use_fast_math` (exact IEEE-754 float32 reductions).

#include "cuda_common.cuh"
#include "kernel_table.hpp"

using namespace strassen_kernels_detail;

namespace {

__global__ void dat2_aim_gate_kernel(
    const float* __restrict__ attened_blc,
    const float* __restrict__ conv_nchw,
    const float* __restrict__ c_map,
    const float* __restrict__ s_map,
    float* __restrict__ out_blc,
    int batch,
    int channels,
    int64_t hw,
    int swapped) {
    const int64_t total = static_cast<int64_t>(batch) * hw * channels;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int c = static_cast<int>(idx % channels);
    const int64_t tmp = idx / channels;
    const int64_t pos = tmp % hw;
    const int b = static_cast<int>(tmp / hw);

    const float c_gate = exact_sigmoid_f32(c_map[static_cast<int64_t>(b) * channels + c]);
    const float s_gate = exact_sigmoid_f32(s_map[static_cast<int64_t>(b) * hw + pos]);
    const float a_val = attened_blc[idx];
    const float conv_val = conv_nchw[(static_cast<int64_t>(b) * channels + c) * hw + pos];

    if (swapped == 0) {
        out_blc[idx] = fmaf(a_val, c_gate, conv_val * s_gate);
    } else {
        out_blc[idx] = fmaf(a_val, s_gate, conv_val * c_gate);
    }
}

}  // namespace

extern "C" {

STRASSEN_EXPORT int dat2_aim_gate_f32(
    const void* attened_blc,
    const void* conv_nchw,
    const void* c_map,
    const void* s_map,
    void* out_blc,
    int batch,
    int channels,
    int64_t hw,
    int swapped,
    cudaStream_t stream) {
    if (batch <= 0 || channels <= 0 || hw <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = static_cast<int64_t>(batch) * hw * channels;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    dat2_aim_gate_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const float*>(attened_blc),
        static_cast<const float*>(conv_nchw),
        static_cast<const float*>(c_map),
        static_cast<const float*>(s_map),
        static_cast<float*>(out_blc),
        batch, channels, hw, swapped);
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
