// SPDX-License-Identifier: Apache-2.0
// Diffusion sampling kernels (Euler step, CFG blend, timestep embedding broadcast add).
// Compiled WITHOUT `--use_fast_math` (exact IEEE-754 float32 reductions).

#include "cuda_common.cuh"
#include "kernel_table.hpp"

using namespace strassen_kernels_detail;

namespace {

__global__ void euler_step_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ pred,
    float dt,
    int64_t count) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }
    const float xv = bf16_to_f32(x[idx]);
    const float pv = bf16_to_f32(pred[idx]);
    const float delta = bf16_to_f32(f32_to_bf16(pv * dt));
    x[idx] = f32_to_bf16(xv + delta);
}

__global__ void add_timestep_embedding_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ temb,
    int batch,
    int channels,
    int64_t hw) {
    const int64_t total = static_cast<int64_t>(batch) * channels * hw;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int64_t bc = idx / hw;
    x[idx] = f32_to_bf16(bf16_to_f32(x[idx]) + bf16_to_f32(temb[bc]));
}

__global__ void cfg_blend_bf16_kernel(
    const __nv_bfloat16* __restrict__ uncond,
    const __nv_bfloat16* __restrict__ cond,
    __nv_bfloat16* __restrict__ out,
    float guidance,
    int64_t count) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }
    const float u = bf16_to_f32(uncond[idx]);
    const float c = bf16_to_f32(cond[idx]);
    out[idx] = f32_to_bf16(fmaf(guidance, c - u, u));
}

}  // namespace

extern "C" {

STRASSEN_EXPORT int euler_step_bf16(
    void* x,
    const void* pred,
    float dt,
    int64_t count,
    cudaStream_t stream) {
    if (count <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((count + kThreads - 1) / kThreads);
    euler_step_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(pred),
        dt,
        count);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int add_timestep_embedding_bf16(
    void* x,
    const void* temb,
    int batch,
    int channels,
    int64_t hw,
    cudaStream_t stream) {
    if (batch <= 0 || channels <= 0 || hw <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    const int64_t total = static_cast<int64_t>(batch) * channels * hw;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    add_timestep_embedding_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(temb),
        batch,
        channels,
        hw);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int cfg_blend_bf16(
    const void* uncond,
    const void* cond,
    void* out,
    float guidance,
    int64_t count,
    cudaStream_t stream) {
    if (count <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((count + kThreads - 1) / kThreads);
    cfg_blend_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(uncond),
        static_cast<const __nv_bfloat16*>(cond),
        static_cast<__nv_bfloat16*>(out),
        guidance,
        count);
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
