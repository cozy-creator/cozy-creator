// SPDX-License-Identifier: Apache-2.0
// `out[m, n] = x[m, k] @ w[n, k]^T + bias` for 1 to 8 rows of BF16 with an NVFP4 weight. So few rows wait for the weight to be read, not for
// the products, and `x` stays as it is. More rows go through `quantize_nvfp4` and cuBLASLt.
//
// The weight: E2M1 nibbles (low first), an E4M3 scale per 16 values in cuBLASLt's order (`nvfp4_scale_at`), one FP32 `w_scale_2`.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "export.h"
#include "kernel_table.hpp"
#include "nvfp4_scales.cuh"

namespace strassen_nvfp4 {
namespace {

__device__ __forceinline__ float decode_e2m1(uint32_t nibble) {
    // Exact E2M1 table: magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6}, bit 3 = sign.
    static constexpr float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return kLut[nibble & 0xFu];
}

__device__ __forceinline__ float decode_e4m3(uint8_t b) {
    const uint32_t e = (static_cast<uint32_t>(b) >> 3u) & 0xFu;
    const uint32_t m = static_cast<uint32_t>(b) & 0x7u;
    if (e == 15u && m == 7u) {
        return 0.0f;
    }
    float v;
    if (e == 0u) {
        // m * 2^-9
        v = static_cast<float>(m) * (1.0f / 512.0f);
    } else {
        // (8 + m) * 2^(e - 10)
        const uint32_t exp_bits = static_cast<uint32_t>(static_cast<int>(e) - 10 + 127) << 23u;
        v = static_cast<float>(8u + m) * __uint_as_float(exp_bits);
    }
    return (b & 0x80u) ? -v : v;
}

// 1 warp computes 1 output channel `n` for all `m` rows.
__global__ void gemv_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ w_scale,
    const float* __restrict__ w_scale_2,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    int m,
    int n,
    int k) {
    const int warp_in_block = static_cast<int>(threadIdx.x >> 5u);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int row_n = static_cast<int>(blockIdx.x) * 4 + warp_in_block;
    if (row_n >= n) {
        return;
    }

    const float g_scale = __ldg(w_scale_2);
    const int num_blocks = k >> 4;
    const uint8_t* w_row = w + static_cast<int64_t>(row_n) * (k >> 1);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int blk = lane; blk < num_blocks; blk += 32) {
        const float eff_scale = decode_e4m3(__ldg(w_scale + nvfp4_scale_at(row_n, blk, num_blocks))) * g_scale;
        const int k_base = blk << 4;
        const uint8_t* wb = w_row + (blk << 3);

        // Decode 16 weights for this group-16 block into registers once, reuse across all `m` rows.
        float w16[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint8_t packed = __ldg(wb + i);
            w16[2 * i] = decode_e2m1(packed & 0x0Fu) * eff_scale;
            w16[2 * i + 1] = decode_e2m1(packed >> 4u) * eff_scale;
        }

        for (int rm = 0; rm < m; ++rm) {
            const int64_t x_off = static_cast<int64_t>(rm) * k + k_base;
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                dot = fmaf(__bfloat162float(x[x_off + i]), w16[i], dot);
            }
            acc[rm] += dot;
        }
    }

    // Warp reduction across 32 lanes.
    const float b_val = bias != nullptr ? __bfloat162float(bias[row_n]) : 0.0f;
    for (int rm = 0; rm < m; ++rm) {
        float val = acc[rm];
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
        }
        if (lane == 0) {
            out[static_cast<int64_t>(rm) * n + row_n] = __float2bfloat16_rn(val + b_val);
        }
    }
}

}  // namespace
}  // namespace strassen_nvfp4

extern "C" {

STRASSEN_EXPORT int gemv_nvfp4(
    const void* x,
    const uint8_t* w,
    const uint8_t* w_scale,
    const float* w_scale_2,
    const void* bias,
    void* out,
    int m,
    int n,
    int k,
    cudaStream_t stream) {
    if (m < 0 || m > 8 || n < 0 || k < 0 || (k % 16) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (m == 0 || n == 0 || k == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (x == nullptr || w == nullptr || w_scale == nullptr || w_scale_2 == nullptr || out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    strassen_nvfp4::gemv_nvfp4_kernel<<<static_cast<unsigned int>((n + 3) / 4), 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x),
        w,
        w_scale,
        w_scale_2,
        static_cast<const __nv_bfloat16*>(bias),
        static_cast<__nv_bfloat16*>(out),
        m,
        n,
        k);
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
