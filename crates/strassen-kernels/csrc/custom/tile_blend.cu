// SPDX-License-Identifier: Apache-2.0
// Single-kernel spatial/temporal linear tile seam blending for 4D/5D VAE tiles
// (`[B, C, T, H, W]`, `[B, T, H, W, C]`, `[N, C, H, W]`, etc.) in-place (`out == b`) or
// out-of-place (`out != b`) with zero intermediate copies, zero permutes, and zero spills.
// Compiled with CUDA C++20 without `--use_fast_math` (exact IEEE-754 alpha ramp).

#include "cuda_common.cuh"
#include "kernel_table.hpp"

#include <cstdint>

using namespace strassen_kernels_detail;

namespace {

[[nodiscard]] __device__ __forceinline__ uint32_t blend_bf16x2_word(
    uint32_t aw,
    uint32_t bw,
    float w_a,
    float w_b) noexcept {
    const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&aw));
    const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bw));
    const __nv_bfloat162 out =
        __floats2bfloat162_rn(fmaf(fa.x, w_a, fb.x * w_b), fmaf(fa.y, w_a, fb.y * w_b));
    return *reinterpret_cast<const uint32_t*>(&out);
}

[[nodiscard]] __device__ __forceinline__ uint4 blend_bf16x8_u4(
    uint4 av,
    uint4 bv,
    float w_a,
    float w_b) noexcept {
    uint4 out;
    out.x = blend_bf16x2_word(av.x, bv.x, w_a, w_b);
    out.y = blend_bf16x2_word(av.y, bv.y, w_a, w_b);
    out.z = blend_bf16x2_word(av.z, bv.z, w_a, w_b);
    out.w = blend_bf16x2_word(av.w, bv.w, w_a, w_b);
    return out;
}

// Vectorized 128-bit (`uint4` = 8 BF16) fast path when `inner % 8 == 0` and all buffers are
// 16-byte aligned (covers vertical & temporal blends on `[B, C, T, H, W]` and channels-last
// `[B, T, H, W, C]` when `C % 8 == 0`).
template <bool kInPlace>
__global__ void __launch_bounds__(256) tile_blend_linear_bf16_vec8_kernel(
    const uint4* a,
    const uint4* b,
    uint4* out,
    int64_t outer,
    int64_t a_len,
    int64_t b_len,
    int64_t inner8,
    int64_t extent) {
    const int64_t a_row_stride = a_len * inner8;
    const int64_t b_row_stride = b_len * inner8;
    const int64_t extent_stride = extent * inner8;
    const int64_t a_tail_base = (a_len - extent) * inner8;
    const int64_t total = outer * (kInPlace ? extent_stride : b_row_stride);
    const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const float denom = static_cast<float>(extent);

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += grid_stride) {
        if constexpr (kInPlace) {
            const int64_t o = idx / extent_stride;
            const int64_t rem = idx - o * extent_stride;
            const int64_t pos = rem / inner8;
            const int64_t a_off = o * a_row_stride + a_tail_base + rem;
            const int64_t b_off = o * b_row_stride + rem;
            if (pos == 0) {
                out[b_off] = a[a_off];
            } else {
                const float w_b = __fdiv_rn(static_cast<float>(pos), denom);
                const float w_a = 1.0f - w_b;
                out[b_off] = blend_bf16x8_u4(a[a_off], b[b_off], w_a, w_b);
            }
        } else {
            const int64_t o = idx / b_row_stride;
            const int64_t rem = idx - o * b_row_stride;
            if (rem >= extent_stride) {
                out[idx] = b[idx];
            } else {
                const int64_t pos = rem / inner8;
                const int64_t a_off = o * a_row_stride + a_tail_base + rem;
                if (pos == 0) {
                    out[idx] = a[a_off];
                } else {
                    const float w_b = __fdiv_rn(static_cast<float>(pos), denom);
                    const float w_a = 1.0f - w_b;
                    out[idx] = blend_bf16x8_u4(a[a_off], b[idx], w_a, w_b);
                }
            }
        }
    }
}

// General scalar path for arbitrary `inner` (including horizontal seams `inner == 1` on
// `[B, C, T, H, W]` and RGB `inner == 3` on `[B, T, H, W, C]`).
template <bool kInPlace>
__global__ void __launch_bounds__(256) tile_blend_linear_bf16_scalar_kernel(
    const __nv_bfloat16* a,
    const __nv_bfloat16* b,
    __nv_bfloat16* out,
    int64_t outer,
    int64_t a_len,
    int64_t b_len,
    int64_t inner,
    int64_t extent) {
    const int64_t a_row_stride = a_len * inner;
    const int64_t b_row_stride = b_len * inner;
    const int64_t extent_stride = extent * inner;
    const int64_t a_tail_base = (a_len - extent) * inner;
    const int64_t total = outer * (kInPlace ? extent_stride : b_row_stride);
    const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const float denom = static_cast<float>(extent);

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += grid_stride) {
        if constexpr (kInPlace) {
            const int64_t o = idx / extent_stride;
            const int64_t rem = idx - o * extent_stride;
            const int64_t pos = (inner == 1) ? rem : (rem / inner);
            const int64_t a_off = o * a_row_stride + a_tail_base + rem;
            const int64_t b_off = o * b_row_stride + rem;
            if (pos == 0) {
                out[b_off] = a[a_off];
            } else {
                const float w_b = __fdiv_rn(static_cast<float>(pos), denom);
                const float w_a = 1.0f - w_b;
                const float av = bf16_to_f32(a[a_off]);
                const float bv = bf16_to_f32(b[b_off]);
                out[b_off] = f32_to_bf16(fmaf(av, w_a, bv * w_b));
            }
        } else {
            const int64_t o = idx / b_row_stride;
            const int64_t rem = idx - o * b_row_stride;
            if (rem >= extent_stride) {
                out[idx] = b[idx];
            } else {
                const int64_t pos = (inner == 1) ? rem : (rem / inner);
                const int64_t a_off = o * a_row_stride + a_tail_base + rem;
                if (pos == 0) {
                    out[idx] = a[a_off];
                } else {
                    const float w_b = __fdiv_rn(static_cast<float>(pos), denom);
                    const float w_a = 1.0f - w_b;
                    const float av = bf16_to_f32(a[a_off]);
                    const float bv = bf16_to_f32(b[idx]);
                    out[idx] = f32_to_bf16(fmaf(av, w_a, bv * w_b));
                }
            }
        }
    }
}

[[nodiscard]] inline bool is_16b_aligned(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

}  // namespace

extern "C" {

STRASSEN_EXPORT int tile_blend_linear_bf16(
    const void* a,
    const void* b,
    void* out,
    int64_t outer,
    int64_t a_len,
    int64_t b_len,
    int64_t inner,
    int64_t extent,
    cudaStream_t stream) {
    if (outer < 0 || a_len < 0 || b_len < 0 || inner < 0 || extent < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (outer == 0 || b_len == 0 || inner == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (b == nullptr || out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    int64_t eff_extent = extent;
    if (a_len < eff_extent) {
        eff_extent = a_len;
    }
    if (b_len < eff_extent) {
        eff_extent = b_len;
    }

    if (eff_extent == 0) {
        if (out == b) {
            return static_cast<int>(cudaSuccess);
        }
        const size_t bytes =
            static_cast<size_t>(outer) * static_cast<size_t>(b_len) * static_cast<size_t>(inner) *
            sizeof(__nv_bfloat16);
        return static_cast<int>(cudaMemcpyAsync(out, b, bytes, cudaMemcpyDeviceToDevice, stream));
    }

    if (a == nullptr || (out == a && out != b)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    constexpr int kThreads = 256;
    const bool in_place = (out == b);
    const bool vec8_ok =
        ((inner & 7) == 0) && is_16b_aligned(a) && is_16b_aligned(b) && is_16b_aligned(out);

    if (vec8_ok) {
        const int64_t inner8 = inner >> 3;
        const int64_t total_v = outer * (in_place ? eff_extent : b_len) * inner8;
        const unsigned int blocks = grid_1d(total_v, kThreads);
        if (in_place) {
            tile_blend_linear_bf16_vec8_kernel<true><<<blocks, kThreads, 0, stream>>>(
                static_cast<const uint4*>(a),
                static_cast<const uint4*>(b),
                static_cast<uint4*>(out),
                outer,
                a_len,
                b_len,
                inner8,
                eff_extent);
        } else {
            tile_blend_linear_bf16_vec8_kernel<false><<<blocks, kThreads, 0, stream>>>(
                static_cast<const uint4*>(a),
                static_cast<const uint4*>(b),
                static_cast<uint4*>(out),
                outer,
                a_len,
                b_len,
                inner8,
                eff_extent);
        }
    } else {
        const int64_t total = outer * (in_place ? eff_extent : b_len) * inner;
        const unsigned int blocks = grid_1d(total, kThreads);
        if (in_place) {
            tile_blend_linear_bf16_scalar_kernel<true><<<blocks, kThreads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(a),
                static_cast<const __nv_bfloat16*>(b),
                static_cast<__nv_bfloat16*>(out),
                outer,
                a_len,
                b_len,
                inner,
                eff_extent);
        } else {
            tile_blend_linear_bf16_scalar_kernel<false><<<blocks, kThreads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(a),
                static_cast<const __nv_bfloat16*>(b),
                static_cast<__nv_bfloat16*>(out),
                outer,
                a_len,
                b_len,
                inner,
                eff_extent);
        }
    }
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
