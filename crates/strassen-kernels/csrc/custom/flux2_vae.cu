// SPDX-License-Identifier: Apache-2.0
// FLUX.2 VAE unpatchify + batch-norm denormalization kernel.
// Compiled WITHOUT `--use_fast_math` (exact IEEE-754 float32 reductions).

#include "cuda_common.cuh"
#include "kernel_table.hpp"

using namespace strassen_kernels_detail;

namespace {

__global__ void flux2_vae_unpatchify_kernel(
    const __nv_bfloat16* __restrict__ tokens,
    const float* __restrict__ running_mean,
    const float* __restrict__ running_var,
    __nv_bfloat16* __restrict__ out_nchw,
    int rows,
    int cols,
    int z_channels,
    float bn_eps) {
    const int packed_c = z_channels * 4;
    const int64_t total = static_cast<int64_t>(rows) * cols * packed_c;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int cp = static_cast<int>(idx % packed_c);
    const int64_t tok = idx / packed_c;
    const int col = static_cast<int>(tok % cols);
    const int row = static_cast<int>(tok / cols);

    const int pw = cp & 1;
    const int ph = (cp >> 1) & 1;
    const int c = cp >> 2;

    float v = bf16_to_f32(tokens[idx]);
    if (running_var != nullptr) {
        v *= sqrtf(running_var[cp] + bn_eps);
    }
    if (running_mean != nullptr) {
        v += running_mean[cp];
    }

    const int h_out = rows * 2;
    const int w_out = cols * 2;
    const int oh = row * 2 + ph;
    const int ow = col * 2 + pw;
    out_nchw[(static_cast<int64_t>(c) * h_out + oh) * w_out + ow] = f32_to_bf16(v);
}

}  // namespace

extern "C" {

STRASSEN_EXPORT int flux2_vae_unpatchify_bf16(
    const void* tokens_bf16,
    const float* running_mean_f32,
    const float* running_var_f32,
    void* out_nchw_bf16,
    int rows,
    int cols,
    int z_channels,
    float bn_eps,
    cudaStream_t stream) {
    if (rows <= 0 || cols <= 0 || z_channels <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = static_cast<int64_t>(rows) * cols * z_channels * 4;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    flux2_vae_unpatchify_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(tokens_bf16),
        running_mean_f32,
        running_var_f32,
        static_cast<__nv_bfloat16*>(out_nchw_bf16),
        rows,
        cols,
        z_channels,
        bn_eps);
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
