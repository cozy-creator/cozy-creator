// SPDX-License-Identifier: Apache-2.0
// Shared BF16/FP8/INT8 quantization helpers for QKV+Norm+RoPE and Residual+RMSNorm+AdaLN.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "export.h"

namespace block_quant_detail {

constexpr int kWarpSize = 32;
constexpr float kInt8MinScale = 1e-8f;
constexpr float kFp8MinScale = 1e-12f;
constexpr float kFp8E4m3Max = 448.0f;

[[nodiscard]] __host__ __device__ __forceinline__ constexpr int ceil_div(int a, int b) noexcept {
    return (a + b - 1) / b;
}

[[nodiscard]] __device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 v) noexcept {
    return __bfloat162float(v);
}

[[nodiscard]] __device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float v) noexcept {
    return __float2bfloat16_rn(v);
}

[[nodiscard]] __device__ __forceinline__ uint32_t pack_bf16x2_rn(float lo, float hi) noexcept {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ void unpack_bf16x2_u32(uint32_t word, float& lo, float& hi) noexcept {
    const __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(&word);
    const float2 f = __bfloat1622float2(v);
    lo = f.x;
    hi = f.y;
}

__device__ __forceinline__ void unpack_bf16x4_u2(uint2 raw, float out[4]) noexcept {
    unpack_bf16x2_u32(raw.x, out[0], out[1]);
    unpack_bf16x2_u32(raw.y, out[2], out[3]);
}

[[nodiscard]] __device__ __forceinline__ uint2 pack_bf16x4_u2(const float v[4]) noexcept {
    uint2 raw;
    raw.x = pack_bf16x2_rn(v[0], v[1]);
    raw.y = pack_bf16x2_rn(v[2], v[3]);
    return raw;
}

__device__ __forceinline__ void unpack_bf16x8_u4(uint4 raw, float out[8]) noexcept {
    unpack_bf16x2_u32(raw.x, out[0], out[1]);
    unpack_bf16x2_u32(raw.y, out[2], out[3]);
    unpack_bf16x2_u32(raw.z, out[4], out[5]);
    unpack_bf16x2_u32(raw.w, out[6], out[7]);
}

[[nodiscard]] __device__ __forceinline__ uint4 pack_bf16x8_u4(const float v[8]) noexcept {
    uint4 raw;
    raw.x = pack_bf16x2_rn(v[0], v[1]);
    raw.y = pack_bf16x2_rn(v[2], v[3]);
    raw.z = pack_bf16x2_rn(v[4], v[5]);
    raw.w = pack_bf16x2_rn(v[6], v[7]);
    return raw;
}

[[nodiscard]] __device__ __forceinline__ uint4 load_bf16x8_u4(const __nv_bfloat16* p) noexcept {
    return *reinterpret_cast<const uint4*>(p);
}

__device__ __forceinline__ void store_bf16x8_u4(__nv_bfloat16* p, uint4 raw) noexcept {
    *reinterpret_cast<uint4*>(p) = raw;
}

[[nodiscard]] __device__ __forceinline__ uint2 load_bf16x4_u2_safe(const __nv_bfloat16* p) noexcept {
    if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u) {
        return *reinterpret_cast<const uint2*>(p);
    }
    const __nv_bfloat162 lo = make_bfloat162(p[0], p[1]);
    const __nv_bfloat162 hi = make_bfloat162(p[2], p[3]);
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&lo);
    out.y = *reinterpret_cast<const uint32_t*>(&hi);
    return out;
}

[[nodiscard]] __device__ __forceinline__ uint32_t load_bf16x2_u32_safe(const __nv_bfloat16* p) noexcept {
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
        return *reinterpret_cast<const uint32_t*>(p);
    }
    const __nv_bfloat162 v = make_bfloat162(p[0], p[1]);
    return *reinterpret_cast<const uint32_t*>(&v);
}

[[nodiscard]] __device__ __forceinline__ uint4 load_bf16x8_u4_safe(const __nv_bfloat16* p) noexcept {
    if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
        return *reinterpret_cast<const uint4*>(p);
    }
    uint4 out;
    out.x = load_bf16x2_u32_safe(p + 0);
    out.y = load_bf16x2_u32_safe(p + 2);
    out.z = load_bf16x2_u32_safe(p + 4);
    out.w = load_bf16x2_u32_safe(p + 6);
    return out;
}

__device__ __forceinline__ void store_bf16x8_u4_safe(__nv_bfloat16* p, uint4 raw) noexcept {
    if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
        *reinterpret_cast<uint4*>(p) = raw;
        return;
    }
    const auto b0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    const auto b1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    const auto b2 = *reinterpret_cast<const __nv_bfloat162*>(&raw.z);
    const auto b3 = *reinterpret_cast<const __nv_bfloat162*>(&raw.w);
    p[0] = __low2bfloat16(b0);
    p[1] = __high2bfloat16(b0);
    p[2] = __low2bfloat16(b1);
    p[3] = __high2bfloat16(b1);
    p[4] = __low2bfloat16(b2);
    p[5] = __high2bfloat16(b2);
    p[6] = __low2bfloat16(b3);
    p[7] = __high2bfloat16(b3);
}

template <int kSubWarp>
[[nodiscard]] __device__ __forceinline__ float subwarp_reduce_sum(float val) noexcept {
#pragma unroll
    for (int offset = kSubWarp >> 1; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

[[nodiscard]] __device__ __forceinline__ float warp_reduce_sum(float val) noexcept {
    return subwarp_reduce_sum<kWarpSize>(val);
}

[[nodiscard]] __device__ __forceinline__ float warp_reduce_max(float val) noexcept {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
    }
    return val;
}

template <int kNumWarps>
[[nodiscard]] __device__ __forceinline__ float block_reduce_sum(float val, float* smem) noexcept {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) {
        smem[warp] = val;
    }
    __syncthreads();
    if (warp == 0) {
        float total = (lane < kNumWarps) ? smem[lane] : 0.0f;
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

template <int kNumWarps>
[[nodiscard]] __device__ __forceinline__ float block_reduce_max(float val, float* smem) noexcept {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    val = warp_reduce_max(val);
    if (lane == 0) {
        smem[warp] = val;
    }
    __syncthreads();
    if (warp == 0) {
        float m = (lane < kNumWarps) ? smem[lane] : 0.0f;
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

[[nodiscard]] __device__ __forceinline__ int8_t quant_s8(float x, float inv_scale) noexcept {
    int q = __float2int_rn(x * inv_scale);
    q = max(-127, min(127, q));
    return static_cast<int8_t>(q);
}

[[nodiscard]] __device__ __forceinline__ uint32_t pack_s8x4(
    int8_t a, int8_t b, int8_t c, int8_t d) noexcept {
    return static_cast<uint32_t>(static_cast<uint8_t>(a)) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
}

// IEEE-754 float32 -> FP8 E4M3fn (saturating finite, range [-448, 448], bias 7).
[[nodiscard]] __device__ __forceinline__ uint8_t float_to_fp8_e4m3fn(float x) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t packed = 0;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(0.0f), "f"(x));
    return static_cast<uint8_t>(packed & 0xffu);
#else
    const uint32_t bits = __float_as_uint(x);
    const uint32_t sign = (bits >> 24) & 0x80u;
    const float ax = fabsf(x);
    if (isnan(ax)) {
        return static_cast<uint8_t>(sign | 0x7fu);
    }
    if (ax >= 448.0f) {
        return static_cast<uint8_t>(sign | 0x7eu);
    }
    if (ax < 0.015625f) {
        int mant = __float2int_rn(ax * 512.0f);
        if (mant >= 8) {
            return static_cast<uint8_t>(sign | 0x08u);
        }
        mant = max(0, mant);
        return static_cast<uint8_t>(sign | static_cast<uint32_t>(mant));
    }
    const uint32_t abits = __float_as_uint(ax);
    int exp = static_cast<int>((abits >> 23) & 0xffu) - 127 + 7;
    const uint32_t frac = abits & 0x7fffffu;
    uint32_t mant = frac >> 20;
    const uint32_t rem = frac & 0xfffffu;
    if (rem > 0x80000u || (rem == 0x80000u && (mant & 1u))) {
        mant += 1u;
        if (mant == 8u) {
            mant = 0u;
            exp += 1;
        }
    }
    if (exp >= 15 && mant >= 7u) {
        return static_cast<uint8_t>(sign | 0x7eu);
    }
    if (exp <= 0) {
        return static_cast<uint8_t>(sign);
    }
    return static_cast<uint8_t>(sign | (static_cast<uint32_t>(exp) << 3) | (mant & 7u));
#endif
}

[[nodiscard]] __device__ __forceinline__ uint16_t float2_to_fp8_e4m3fn_x2(
    float lo, float hi) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t packed = 0;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(hi), "f"(lo));
    return packed;
#else
    return static_cast<uint16_t>(float_to_fp8_e4m3fn(lo)) |
           (static_cast<uint16_t>(float_to_fp8_e4m3fn(hi)) << 8);
#endif
}

[[nodiscard]] __device__ __forceinline__ uint32_t float4_to_fp8_e4m3fn_x4(
    float v0, float v1, float v2, float v3) noexcept {
    const uint16_t lo = float2_to_fp8_e4m3fn_x2(v0, v1);
    const uint16_t hi = float2_to_fp8_e4m3fn_x2(v2, v3);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

[[nodiscard]] __device__ __forceinline__ uint2 float8_to_fp8_e4m3fn_x8(
    const float v[8], float inv_scale) noexcept {
    uint2 out;
    out.x = float4_to_fp8_e4m3fn_x4(
        v[0] * inv_scale, v[1] * inv_scale, v[2] * inv_scale, v[3] * inv_scale);
    out.y = float4_to_fp8_e4m3fn_x4(
        v[4] * inv_scale, v[5] * inv_scale, v[6] * inv_scale, v[7] * inv_scale);
    return out;
}

[[nodiscard]] __device__ __forceinline__ float apply_norm_weight(
    float w_raw, int norm_mode) noexcept {
    return (norm_mode == 2) ? (1.0f + w_raw) : w_raw;
}

}  // namespace block_quant_detail
