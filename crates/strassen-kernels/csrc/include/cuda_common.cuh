// SPDX-License-Identifier: Apache-2.0
// Shared IEEE-754 float32 conversion, warp/block reduction, and 1D grid helpers for
// `crates/strassen-kernels/csrc/custom/*.cu`. Zero Python, zero PyTorch, zero `--use_fast_math`.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cmath>
#include <cstdint>

#include "export.h"

namespace strassen_kernels_detail {

constexpr int kWarpSize = 32;
constexpr int64_t kMaxBlocks1d = 1048576;

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float v) {
    return __float2bfloat16_rn(v);
}

template <typename T>
__device__ __forceinline__ float load_f32(T v);

template <>
__device__ __forceinline__ float load_f32<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <>
__device__ __forceinline__ float load_f32<__half>(__half v) {
    return __half2float(v);
}

template <>
__device__ __forceinline__ float load_f32<float>(float v) {
    return v;
}

template <typename T>
__device__ __forceinline__ T store_f32(float v);

template <>
__device__ __forceinline__ __nv_bfloat16 store_f32<__nv_bfloat16>(float v) {
    return __float2bfloat16_rn(v);
}

template <>
__device__ __forceinline__ __half store_f32<__half>(float v) {
    return __float2half_rn(v);
}

template <>
__device__ __forceinline__ float store_f32<float>(float v) {
    return v;
}

__device__ __forceinline__ float to_f32(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

__device__ __forceinline__ float to_f32(__half v) {
    return __half2float(v);
}

__device__ __forceinline__ float to_f32(float v) {
    return v;
}

template <typename T>
__device__ __forceinline__ T from_f32(float v) {
    return store_f32<T>(v);
}

template <typename T2>
__device__ __forceinline__ float low_to_f32(T2 v);

template <>
__device__ __forceinline__ float low_to_f32<__nv_bfloat162>(__nv_bfloat162 v) {
    return __low2float(v);
}

template <>
__device__ __forceinline__ float low_to_f32<__half2>(__half2 v) {
    return __low2float(v);
}

template <typename T2>
__device__ __forceinline__ float high_to_f32(T2 v);

template <>
__device__ __forceinline__ float high_to_f32<__nv_bfloat162>(__nv_bfloat162 v) {
    return __high2float(v);
}

template <>
__device__ __forceinline__ float high_to_f32<__half2>(__half2 v) {
    return __high2float(v);
}

template <typename T2>
__device__ __forceinline__ T2 pack_f32_pair(float a, float b);

template <>
__device__ __forceinline__ __nv_bfloat162 pack_f32_pair<__nv_bfloat162>(float a, float b) {
    return __floats2bfloat162_rn(a, b);
}

template <>
__device__ __forceinline__ __half2 pack_f32_pair<__half2>(float a, float b) {
    return __floats2half2_rn(a, b);
}

__device__ __forceinline__ float exact_sigmoid_f32(float v) {
    if (v >= 0.0f) {
        return __fdiv_rn(1.0f, 1.0f + expf(-v));
    }
    const float ex = expf(v);
    return __fdiv_rn(ex, 1.0f + ex);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) {
        smem[warp] = val;
    }
    __syncthreads();
    if (warp == 0) {
        float total = (lane < num_warps) ? smem[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) {
            smem[0] = total;
        }
    }
    __syncthreads();
    const float result = smem[0];
    __syncthreads();
    return result;
}

__device__ __forceinline__ float block_reduce_max(float val, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;
    val = warp_reduce_max(val);
    if (lane == 0) {
        smem[warp] = val;
    }
    __syncthreads();
    if (warp == 0) {
        float m = (lane < num_warps) ? smem[lane] : -INFINITY;
        m = warp_reduce_max(m);
        if (lane == 0) {
            smem[0] = m;
        }
    }
    __syncthreads();
    const float result = smem[0];
    __syncthreads();
    return result;
}

inline unsigned int grid_1d(int64_t total, int threads) {
    const int64_t blocks = (total + threads - 1) / threads;
    return static_cast<unsigned int>(blocks < kMaxBlocks1d ? blocks : kMaxBlocks1d);
}

inline unsigned int grid_1d_ew(int64_t total, int threads) {
    return grid_1d(total, threads);
}

}  // namespace strassen_kernels_detail
