// SPDX-License-Identifier: Apache-2.0
// Merges LoRAs into a weight on the card, in its own encoding:
//   - `bf16`:          the low 16 bits of the sum are rounded off
//   - `fp8.rowwise`:   E4M3 weights + an FP32 scale per row, which is taken anew
//   - `int8.convrot`:  INT8 weights in the regular Hadamard-256 basis (`H4^4 / 16`) + an FP32 scale per row, which is taken anew.
//                      The change is rotated here.
//   - `nvfp4`:         E2M1 nibbles (low first) + an E4M3 scale per 16 values in cuBLASLt's order + one FP32 `scale_2`. The scales stay,
//                      except that of a block that has outgrown its own by 7/6.
//   - `w4a8.convrot`:  4-bit codes for 16 levels in INT8's rotated basis + an E4M3 scale per 16 values + an FP32 scale per row. The scales
//                      stay, except that of a group that has outgrown its levels by 1.1. A row that has outgrown INT8 by as much gets
//                      new ones throughout.
//   - `lokr_expand`:   `scale * kron(w1, w2)`, some rows at a time.
//
// A change is much smaller than a step of these encodings, and the weight lies on the steps already: rounded to the nearest one it would be
// lost. So a value is rounded up as often as it is near the next step, by numbers that come from `seed` and its place alone
// (`MergeRounding` in `adapter_cache.rs`, which does the same on the CPU).
//
// Exact IEEE-754, never with `--use_fast_math`. `dst` may be `src`.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>

#include "export.h"
#include "kernel_table.hpp"
#include "nvfp4_scales.cuh"

namespace strassen_lora_bake {
namespace {

constexpr int kBlockThreads = 256;
constexpr int kMaxSmemRank = 512;
constexpr float kRowScaleFloor = 1e-12f;
constexpr float kE4m3Max = 448.0f;
constexpr unsigned kFullMask = 0xFFFFFFFFu;

// ----------------------------------------------------------------------------
// Counter-based Philox-4x32-10 PRNG (deterministic, stateless, 0 spills)
// ----------------------------------------------------------------------------

__device__ __forceinline__ uint32_t philox_u32(uint32_t seed, uint64_t index) {
    uint32_t c0 = static_cast<uint32_t>(index & 0xFFFFFFFFull);
    uint32_t c1 = static_cast<uint32_t>(index >> 32u);
    uint32_t c2 = 0u;
    uint32_t c3 = 0u;
    uint32_t k0 = seed;
    uint32_t k1 = seed ^ 0x9E3779B9u;

    constexpr uint32_t kMul0 = 0xD2511F53u;
    constexpr uint32_t kMul1 = 0xCD9E8D57u;
    constexpr uint32_t kWeyl0 = 0x9E3779B9u;
    constexpr uint32_t kWeyl1 = 0xBB67AE85u;

#pragma unroll
    for (int round = 0; round < 10; ++round) {
        const uint32_t hi0 = __umulhi(kMul0, c0);
        const uint32_t lo0 = kMul0 * c0;
        const uint32_t hi1 = __umulhi(kMul1, c2);
        const uint32_t lo1 = kMul1 * c2;
        const uint32_t n0 = hi1 ^ c1 ^ k0;
        const uint32_t n1 = lo1;
        const uint32_t n2 = hi0 ^ c3 ^ k1;
        const uint32_t n3 = lo0;
        c0 = n0;
        c1 = n1;
        c2 = n2;
        c3 = n3;
        k0 += kWeyl0;
        k1 += kWeyl1;
    }
    return c0;
}

__device__ __forceinline__ float noise_to_unit_f32(uint32_t noise) {
    // 24-bit uniform draw in [0, 1).
    return static_cast<float>(noise >> 8u) * (1.0f / 16777216.0f);
}

// ----------------------------------------------------------------------------
// E4M3FN
// ----------------------------------------------------------------------------

__device__ __forceinline__ float decode_e4m3(uint8_t code) {
    const uint32_t abs_code = static_cast<uint32_t>(code) & 0x7Fu;
    const uint32_t field = abs_code >> 3u;
    const uint32_t mant = abs_code & 0x7u;
    float mag;
    if (abs_code == 0x7Fu) {
        // The NaN code counts as the largest value.
        mag = kE4m3Max;
    } else if (field == 0u) {
        mag = static_cast<float>(mant) * 0.001953125f;  // mant * 2^-9
    } else {
        mag = static_cast<float>(mant + 8u) * __uint_as_float((field + 117u) << 23u);
    }
    return (code & 0x80u) ? -mag : mag;
}

__device__ __forceinline__ bool is_nan_f32(float v) {
    return (__float_as_uint(v) & 0x7FFFFFFFu) > 0x7F800000u;
}

__device__ __forceinline__ bool signbit_f32(float v) {
    return (__float_as_uint(v) >> 31u) != 0u;
}

__device__ __forceinline__ uint8_t encode_e4m3_stochastic(float payload, uint32_t noise) {
    if (is_nan_f32(payload)) {
        return 0u;
    }
    const float mag = fminf(fabsf(payload), kE4m3Max);
    const bool small = mag < 0.015625f;
    const float lifted = small ? (mag + 0.015625f) : mag;
    const uint32_t kept = (__float_as_uint(lifted) + (noise >> 12u)) >> 20u;
    uint32_t code = kept - (small ? 968u : 960u);
    if (code > 126u) {
        code = 126u;
    }
    return static_cast<uint8_t>((payload < 0.0f) ? (code | 0x80u) : code);
}

__device__ __forceinline__ uint8_t e4m3_at_least(float need) {
    if (!(need > 0.0f)) {
        return 0u;
    }
    if (need < 0.015625f) {
        int c = static_cast<int>(ceilf(need * 512.0f));
        if (c < 0) c = 0;
        if (c > 126) c = 126;
        return static_cast<uint8_t>(c);
    }
    if (need >= kE4m3Max) {
        return 126u;
    }
    const uint32_t bits = (__float_as_uint(need) + 0xFFFFFu) & 0xFFF00000u;
    int normal = ((static_cast<int>(bits >> 23u) - 120) << 3) | static_cast<int>((bits >> 20u) & 7u);
    if (normal < 0) normal = 0;
    if (normal > 126) normal = 126;
    return static_cast<uint8_t>(normal);
}

// ----------------------------------------------------------------------------
// E2M1, in registers only
// ----------------------------------------------------------------------------

__device__ __forceinline__ float decode_e2m1(uint32_t code) {
    const uint32_t m = code & 7u;
    float mag;
    if (m < 4u) {
        mag = static_cast<float>(m) * 0.5f;
    } else if (m == 4u) {
        mag = 2.0f;
    } else if (m == 5u) {
        mag = 3.0f;
    } else if (m == 6u) {
        mag = 4.0f;
    } else {
        mag = 6.0f;
    }
    return (code & 8u) ? -mag : mag;
}

__device__ __forceinline__ uint32_t encode_e2m1_stochastic(
    float val, float draw, bool preserve_neg_zero) {
    if (is_nan_f32(val)) {
        return 0u;
    }
    const float mag = fminf(fabsf(val), 6.0f);
    const float step = (mag < 2.0f) ? 0.5f : ((mag < 4.0f) ? 1.0f : 2.0f);
    const float low = fminf(floorf(mag / step) * step, 6.0f);
    float idx;
    if (low < 2.0f) {
        idx = low * 2.0f;
    } else if (low < 4.0f) {
        idx = low + 2.0f;
    } else if (low < 6.0f) {
        idx = 6.0f;
    } else {
        idx = 7.0f;
    }
    uint32_t c = static_cast<uint32_t>(idx) + ((draw < (mag - low) / step) ? 1u : 0u);
    if (c > 7u) c = 7u;
    const bool neg = (c == 0u && fabsf(val) <= 1e-5f) ? preserve_neg_zero : signbit_f32(val);
    return c | (neg ? 8u : 0u);
}

// ----------------------------------------------------------------------------
// The change
// ----------------------------------------------------------------------------

__device__ __forceinline__ float block_reduce_max(float v, float* warp_slots) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(kFullMask, v, offset));
    }
    const int warp = static_cast<int>(threadIdx.x >> 5u);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    if (lane == 0) {
        warp_slots[warp] = v;
    }
    __syncthreads();
    float out = (lane < (kBlockThreads >> 5)) ? warp_slots[lane] : 0.0f;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        out = fmaxf(out, __shfl_xor_sync(kFullMask, out, offset));
    }
    return out;
}

__device__ __forceinline__ void h4_regular(float& a, float& b, float& c, float& d) {
    // Regular H4:
    //   y0 =  a + b + c - d = s - 2d
    //   y1 =  a + b - c + d = s - 2c
    //   y2 =  a - b + c + d = s - 2b
    //   y3 = -a + b + c + d = s - 2a
    const float s = (a + b) + (c + d);
    const float y0 = s - 2.0f * d;
    const float y1 = s - 2.0f * c;
    const float y2 = s - 2.0f * b;
    const float y3 = s - 2.0f * a;
    a = y0;
    b = y1;
    c = y2;
    d = y3;
}

__device__ __forceinline__ void load_up_row_smem(
    const StrassenLoraBakeDelta& delta,
    int32_t row,
    float* s_up) {
    if (delta.rank <= 0 || delta.up == nullptr) {
        return;
    }
    const int32_t cached = (delta.rank < kMaxSmemRank) ? delta.rank : kMaxSmemRank;
    const float* up_row = delta.up + static_cast<int64_t>(row) * delta.rank;
    for (int32_t r = static_cast<int32_t>(threadIdx.x); r < cached; r += kBlockThreads) {
        s_up[r] = __ldg(up_row + r);
    }
}

__device__ __forceinline__ float eval_delta_elem(
    const StrassenLoraBakeDelta& delta,
    const float* s_up,
    int32_t row,
    int32_t col,
    int32_t cols) {
    float d = 0.0f;
    if (delta.rank > 0) {
        const int32_t cached = (delta.rank < kMaxSmemRank) ? delta.rank : kMaxSmemRank;
        for (int32_t r = 0; r < cached; ++r) {
            d = fmaf(s_up[r], __ldg(delta.down + static_cast<int64_t>(r) * cols + col), d);
        }
        if (delta.rank > kMaxSmemRank) {
            const float* up_row = delta.up + static_cast<int64_t>(row) * delta.rank;
            for (int32_t r = cached; r < delta.rank; ++r) {
                d = fmaf(
                    __ldg(up_row + r),
                    __ldg(delta.down + static_cast<int64_t>(r) * cols + col),
                    d);
            }
        }
    }
    if (delta.dense != nullptr) {
        d += delta.dense[static_cast<int64_t>(row) * cols + col];
    }
    return d;
}

// ============================================================================
// 1. BF16. `src` may be null: then the change is the whole sum.
// ============================================================================

__device__ __forceinline__ uint16_t encode_bf16_stochastic(float sum, uint32_t noise) {
    const uint32_t bits = __float_as_uint(sum);
    if ((bits & 0x7FFFFFFFu) >= 0x7F7F0000u) {
        // The largest value, infinity and NaN: nothing to round up to.
        return static_cast<uint16_t>(bits >> 16u);
    }
    return static_cast<uint16_t>((bits + (noise >> 16u)) >> 16u);
}

__global__ void __launch_bounds__(kBlockThreads) lora_bake_bf16_kernel(
    const uint16_t* __restrict__ src_weight,
    uint16_t* __restrict__ dst_weight,
    int32_t rows,
    int32_t cols,
    StrassenLoraBakeDelta delta) {
    __shared__ float s_up[kMaxSmemRank];

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    load_up_row_smem(delta, row, s_up);
    __syncthreads();

    const int64_t first = static_cast<int64_t>(row) * cols;
    for (int32_t col = static_cast<int32_t>(threadIdx.x); col < cols; col += kBlockThreads) {
        const int64_t at = first + col;
        const float base = (src_weight != nullptr)
            ? __uint_as_float(static_cast<uint32_t>(src_weight[at]) << 16u)
            : 0.0f;
        const float sum = base + eval_delta_elem(delta, s_up, row, col, cols);
        dst_weight[at] = encode_bf16_stochastic(sum, philox_u32(delta.seed, static_cast<uint64_t>(at)));
    }
}

// ============================================================================
// 2. FP8, a scale per row. 1 CTA (256 threads) = 1 row.
// ============================================================================

__global__ void __launch_bounds__(kBlockThreads, 2) lora_bake_fp8_rowwise_kernel(
    const uint8_t* __restrict__ src_weight,
    const float* __restrict__ src_scale,
    uint8_t* __restrict__ dst_weight,
    float* __restrict__ dst_scale,
    int32_t rows,
    int32_t cols,
    StrassenLoraBakeDelta delta) {
    __shared__ float s_up[kMaxSmemRank];
    __shared__ float s_warp_max[kBlockThreads >> 5];

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const float old_scale = __ldg(src_scale + row);

    load_up_row_smem(delta, row, s_up);
    __syncthreads();

    const uint8_t* src_row = src_weight + static_cast<int64_t>(row) * cols;
    uint8_t* dst_row = dst_weight + static_cast<int64_t>(row) * cols;

    float thread_amax = 0.0f;
    for (int32_t col = tid; col < cols; col += kBlockThreads) {
        const float base = decode_e4m3(__ldg(src_row + col)) * old_scale;
        thread_amax = fmaxf(thread_amax, fabsf(base + eval_delta_elem(delta, s_up, row, col, cols)));
    }
    const float new_scale = fmaxf(block_reduce_max(thread_amax, s_warp_max) / kE4m3Max, kRowScaleFloor);
    if (tid == 0) {
        dst_scale[row] = new_scale;
    }

    for (int32_t col = tid; col < cols; col += kBlockThreads) {
        const float target =
            decode_e4m3(__ldg(src_row + col)) * old_scale + eval_delta_elem(delta, s_up, row, col, cols);
        const uint64_t at = static_cast<uint64_t>(row) * static_cast<uint64_t>(cols) + static_cast<uint64_t>(col);
        dst_row[col] = encode_e4m3_stochastic(target / new_scale, philox_u32(delta.seed, at));
    }
}

// ============================================================================
// 3. INT8 in the rotated basis. 1 CTA (256 threads) = 1 row, 1024 columns at a time.
// ============================================================================

__device__ __forceinline__ void fwht256_regular_4groups_smem(
    float* s_buf, int32_t chunk_base, int32_t cols) {
    // 256 threads = 4 groups of 64 threads; each group transforms one 256-element block.
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t g = tid >> 6;
    const int32_t lt = tid & 63;
    const bool active = (chunk_base + g * 256) < cols;
    float* s = s_buf + g * 256;

    // Stage 0: stride 1 (digit 0)
    if (active) {
        const int32_t b = lt * 4;
        float a = s[b], x1 = s[b + 1], x2 = s[b + 2], x3 = s[b + 3];
        h4_regular(a, x1, x2, x3);
        s[b] = a;
        s[b + 1] = x1;
        s[b + 2] = x2;
        s[b + 3] = x3;
    }
    __syncthreads();

    // Stage 1: stride 4 (digit 1)
    if (active) {
        const int32_t b = (lt >> 2) * 16 + (lt & 3);
        float a = s[b], x1 = s[b + 4], x2 = s[b + 8], x3 = s[b + 12];
        h4_regular(a, x1, x2, x3);
        s[b] = a;
        s[b + 4] = x1;
        s[b + 8] = x2;
        s[b + 12] = x3;
    }
    __syncthreads();

    // Stage 2: stride 16 (digit 2)
    if (active) {
        const int32_t b = (lt >> 4) * 64 + (lt & 15);
        float a = s[b], x1 = s[b + 16], x2 = s[b + 32], x3 = s[b + 48];
        h4_regular(a, x1, x2, x3);
        s[b] = a;
        s[b + 16] = x1;
        s[b + 32] = x2;
        s[b + 48] = x3;
    }
    __syncthreads();

    // Stage 3: stride 64 (digit 3) + orthonormal scale 1/16
    if (active) {
        const int32_t b = lt;
        float a = s[b], x1 = s[b + 64], x2 = s[b + 128], x3 = s[b + 192];
        h4_regular(a, x1, x2, x3);
        s[b] = a * 0.0625f;
        s[b + 64] = x1 * 0.0625f;
        s[b + 128] = x2 * 0.0625f;
        s[b + 192] = x3 * 0.0625f;
    }
    __syncthreads();
}

// Columns `[chunk_base, chunk_base + 1024)` of the row's change, rotated.
__device__ __forceinline__ void rotated_delta_smem(
    const StrassenLoraBakeDelta& delta,
    const float* s_up,
    float* s_buf,
    int32_t row,
    int32_t chunk_base,
    int32_t cols) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    for (int32_t i = 0; i < 4; ++i) {
        const int32_t local = i * kBlockThreads + tid;
        const int32_t col = chunk_base + local;
        if (col < cols) {
            s_buf[local] = eval_delta_elem(delta, s_up, row, col, cols);
        }
    }
    __syncthreads();
    fwht256_regular_4groups_smem(s_buf, chunk_base, cols);
}

__global__ void __launch_bounds__(kBlockThreads, 2) lora_bake_int8_hadamard_kernel(
    const int8_t* __restrict__ src_weight,
    const float* __restrict__ src_scale,
    int8_t* __restrict__ dst_weight,
    float* __restrict__ dst_scale,
    int32_t rows,
    int32_t cols,
    StrassenLoraBakeDelta delta) {
    __shared__ float s_up[kMaxSmemRank];
    __shared__ float s_buf[1024];
    __shared__ float s_warp_max[kBlockThreads >> 5];

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const float old_scale = __ldg(src_scale + row);
    const float gain = (delta.row_gain != nullptr) ? __ldg(delta.row_gain + row) : 1.0f;

    load_up_row_smem(delta, row, s_up);
    __syncthreads();

    const int8_t* src_row = src_weight + static_cast<int64_t>(row) * cols;
    int8_t* dst_row = dst_weight + static_cast<int64_t>(row) * cols;

    float thread_amax = 0.0f;
    for (int32_t chunk_base = 0; chunk_base < cols; chunk_base += 1024) {
        rotated_delta_smem(delta, s_up, s_buf, row, chunk_base, cols);
        for (int32_t i = 0; i < 4; ++i) {
            const int32_t local = i * kBlockThreads + tid;
            const int32_t col = chunk_base + local;
            if (col < cols) {
                const float base = static_cast<float>(__ldg(src_row + col)) * old_scale * gain;
                thread_amax = fmaxf(thread_amax, fabsf(base + s_buf[local]));
            }
        }
        __syncthreads();
    }
    const float new_scale = fmaxf(block_reduce_max(thread_amax, s_warp_max) / 127.0f, kRowScaleFloor);
    if (tid == 0) {
        dst_scale[row] = new_scale;
    }

    for (int32_t chunk_base = 0; chunk_base < cols; chunk_base += 1024) {
        rotated_delta_smem(delta, s_up, s_buf, row, chunk_base, cols);
        for (int32_t i = 0; i < 4; ++i) {
            const int32_t local = i * kBlockThreads + tid;
            const int32_t col = chunk_base + local;
            if (col < cols) {
                const float target = static_cast<float>(__ldg(src_row + col)) * old_scale * gain + s_buf[local];
                const uint64_t at =
                    static_cast<uint64_t>(row) * static_cast<uint64_t>(cols) + static_cast<uint64_t>(col);
                const float draw = noise_to_unit_f32(philox_u32(delta.seed, at));
                const float q = fminf(fmaxf(floorf(target / new_scale + draw), -127.0f), 127.0f);
                dst_row[col] = static_cast<int8_t>(static_cast<int32_t>(q));
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 4. NVFP4. 1 CTA (256 threads) = 1 row, each thread takes blocks of 16 values.
//    `t[16]` is only read and written at places the compiler knows, so it stays in registers.
// ============================================================================

__global__ void __launch_bounds__(kBlockThreads) lora_bake_nvfp4_kernel(
    const uint8_t* __restrict__ src_weight,
    const uint8_t* __restrict__ src_scale,
    const float* __restrict__ scale_2,
    uint8_t* __restrict__ dst_weight,
    uint8_t* __restrict__ dst_scale,
    int32_t rows,
    int32_t cols,
    StrassenLoraBakeDelta delta) {
    __shared__ float s_up[kMaxSmemRank];

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    load_up_row_smem(delta, row, s_up);
    __syncthreads();

    const int32_t num_blocks = cols >> 4;
    const float second = __ldg(scale_2);
    const uint8_t* src_w_row = src_weight + static_cast<int64_t>(row) * (cols >> 1);
    uint8_t* dst_w_row = dst_weight + static_cast<int64_t>(row) * (cols >> 1);

    const int32_t cached_rank = (delta.rank < kMaxSmemRank) ? delta.rank : kMaxSmemRank;
    const float* up_row = delta.up + static_cast<int64_t>(row) * delta.rank;

    for (int32_t blk = static_cast<int32_t>(threadIdx.x); blk < num_blocks; blk += kBlockThreads) {
        const int64_t scale_at = nvfp4_scale_at(row, blk, num_blocks);
        const uint8_t old_code = __ldg(src_scale + scale_at) & 0x7Fu;
        const float old_step = decode_e4m3(old_code) * second;
        const int32_t col_base = blk << 4;

        float t[16];
        uint32_t old_neg_mask = 0u;
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            const uint8_t packed = __ldg(src_w_row + (blk << 3) + i);
            const uint32_t lo = packed & 0x0Fu;
            const uint32_t hi = packed >> 4u;
            if (lo >= 8u) old_neg_mask |= (1u << (2 * i));
            if (hi >= 8u) old_neg_mask |= (1u << (2 * i + 1));
            t[2 * i] = decode_e2m1(lo) * old_step;
            t[2 * i + 1] = decode_e2m1(hi) * old_step;
        }

        for (int32_t r = 0; r < delta.rank; ++r) {
            const float u = (r < cached_rank) ? s_up[r] : __ldg(up_row + r);
            const float* d_ptr = delta.down + static_cast<int64_t>(r) * cols + col_base;
#pragma unroll
            for (int32_t j = 0; j < 16; ++j) {
                t[j] = fmaf(u, __ldg(d_ptr + j), t[j]);
            }
        }
        if (delta.dense != nullptr) {
            const float* dp = delta.dense + static_cast<int64_t>(row) * cols + col_base;
#pragma unroll
            for (int32_t j = 0; j < 16; ++j) {
                t[j] += dp[j];
            }
        }

        float block_amax = 0.0f;
#pragma unroll
        for (int32_t j = 0; j < 16; ++j) {
            block_amax = fmaxf(block_amax, fabsf(t[j]));
        }
        const float need = (second > 0.0f) ? (block_amax / (6.0f * second)) : 0.0f;
        const bool grown = (need * 6.0f) > (decode_e4m3(old_code) * 7.0f);
        const uint8_t code = grown ? e4m3_at_least(need) : old_code;
        const float step = decode_e4m3(code) * second;

        const uint64_t first = static_cast<uint64_t>(row) * static_cast<uint64_t>(cols) + static_cast<uint64_t>(col_base);
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            const float p0 = (step > 0.0f) ? (t[2 * i] / step) : 0.0f;
            const float d0 = noise_to_unit_f32(philox_u32(delta.seed, first + static_cast<uint64_t>(2 * i)));
            const uint32_t c0 = encode_e2m1_stochastic(p0, d0, (old_neg_mask & (1u << (2 * i))) != 0u);

            const float p1 = (step > 0.0f) ? (t[2 * i + 1] / step) : 0.0f;
            const float d1 = noise_to_unit_f32(philox_u32(delta.seed, first + static_cast<uint64_t>(2 * i + 1)));
            const uint32_t c1 = encode_e2m1_stochastic(p1, d1, (old_neg_mask & (1u << (2 * i + 1))) != 0u);

            dst_w_row[(blk << 3) + i] = static_cast<uint8_t>((c0 & 0x0Fu) | ((c1 & 0x0Fu) << 4u));
        }
        dst_scale[scale_at] = code;
    }
}

// ============================================================================
// 5. W4A8. 1 CTA (256 threads) = 1 row, 1024 columns at a time: 64 groups of 16 values, 512 bytes of codes.
//    `W4a8` and `bake_w4a8_cpu` in `adapter_cache.rs` do the same on the CPU.
// ============================================================================

constexpr float kW4a8Within = 1.1f;

// The INT8 value of code `q` in a group with scale `group`, as `w4a8_unpack` makes it.
__device__ __forceinline__ float w4a8_level(const float* book, int32_t q, float group) {
    return fminf(fmaxf(rintf(book[q] * group), -127.0f), 127.0f);
}

// The row's columns `[chunk_base, chunk_base + 1024)` with their change, rotated.
__device__ __forceinline__ void w4a8_merged_smem(
    const StrassenLoraBakeDelta& delta,
    const float* s_up,
    const float* s_book,
    float* s_buf,
    const uint8_t* codes,
    const uint8_t* groups,
    float scale,
    int32_t row,
    int32_t chunk_base,
    int32_t cols) {
    rotated_delta_smem(delta, s_up, s_buf, row, chunk_base, cols);
    for (int32_t i = 0; i < 4; ++i) {
        const int32_t local = i * kBlockThreads + static_cast<int32_t>(threadIdx.x);
        const int32_t col = chunk_base + local;
        if (col < cols) {
            const int32_t q = (codes[col >> 1] >> ((col & 1) * 4)) & 15;
            s_buf[local] += w4a8_level(s_book, q, decode_e4m3(groups[col >> 4])) * scale;
        }
    }
    __syncthreads();
}

__global__ void __launch_bounds__(kBlockThreads, 2) lora_bake_w4a8_kernel(
    const uint8_t* src_weight,
    const uint8_t* src_groups,
    const float* src_scale,
    const float* __restrict__ codebook,
    uint8_t* dst_weight,
    uint8_t* dst_groups,
    float* dst_scale,
    int32_t rows,
    int32_t cols,
    StrassenLoraBakeDelta delta) {
    __shared__ float s_up[kMaxSmemRank];
    __shared__ float s_buf[1024];
    __shared__ float s_book[16];
    __shared__ float s_group[64];
    __shared__ float s_warp_max[kBlockThreads >> 5];

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const float old_scale = src_scale[row];
    if (tid < 16) {
        s_book[tid] = __ldg(codebook + tid);
    }
    load_up_row_smem(delta, row, s_up);
    __syncthreads();

    float top = 0.0f;
    for (int32_t q = 0; q < 16; ++q) {
        top = fmaxf(top, fabsf(s_book[q]));
    }
    const int64_t first = static_cast<int64_t>(row) * cols;
    const uint8_t* codes = src_weight + (first >> 1);
    const uint8_t* groups = src_groups + (first >> 4);

    float thread_amax = 0.0f;
    for (int32_t chunk_base = 0; chunk_base < cols; chunk_base += 1024) {
        w4a8_merged_smem(delta, s_up, s_book, s_buf, codes, groups, old_scale, row, chunk_base, cols);
        for (int32_t i = 0; i < 4; ++i) {
            const int32_t local = i * kBlockThreads + tid;
            if (chunk_base + local < cols) {
                thread_amax = fmaxf(thread_amax, fabsf(s_buf[local]));
            }
        }
        __syncthreads();
    }
    const float row_amax = block_reduce_max(thread_amax, s_warp_max);
    const bool outgrown = row_amax > old_scale * 127.0f * kW4a8Within;
    const float scale = outgrown ? row_amax / 127.0f : old_scale;
    if (tid == 0) {
        dst_scale[row] = scale;
    }

    for (int32_t chunk_base = 0; chunk_base < cols; chunk_base += 1024) {
        w4a8_merged_smem(delta, s_up, s_book, s_buf, codes, groups, old_scale, row, chunk_base, cols);
        // Every code and scale of these columns has been read. One thread for each group.
        if (tid < 64 && chunk_base + tid * 16 < cols) {
            float amax = 0.0f;
            for (int32_t i = 0; i < 16; ++i) {
                amax = fmaxf(amax, fabsf(s_buf[tid * 16 + i]));
            }
            const float need = (scale > 0.0f) ? amax / scale : 0.0f;
            const int64_t at = ((first + chunk_base) >> 4) + tid;
            uint8_t code = src_groups[at];
            const float group = decode_e4m3(code);
            float reach = 0.0f;
            for (int32_t q = 0; q < 16; ++q) {
                reach = fmaxf(reach, fabsf(w4a8_level(s_book, q, group)));
            }
            if (outgrown || need > reach * kW4a8Within) {
                code = e4m3_at_least(fminf(need, 127.0f) / top);
            }
            s_group[tid] = decode_e4m3(code);
            dst_groups[at] = code;
        }
        __syncthreads();
        // Two values are one byte.
        for (int32_t pair = tid; pair < 512; pair += kBlockThreads) {
            const int32_t col = chunk_base + 2 * pair;
            if (col >= cols) {
                break;
            }
            uint32_t packed = 0u;
            for (int32_t i = 0; i < 2; ++i) {
                const float value = (scale > 0.0f) ? s_buf[2 * pair + i] / scale : 0.0f;
                const float group = s_group[pair >> 3];
                // The levels ascend: the last one that isn't above the value, and the one after it.
                int32_t above = 0;
                float low = 0.0f, high = 0.0f;
                for (int32_t q = 0; q < 16; ++q) {
                    const float level = w4a8_level(s_book, q, group);
                    if (level <= value) {
                        low = level;
                        above = q + 1;
                    } else {
                        high = level;
                        break;
                    }
                }
                uint32_t code;
                if (above == 0) {
                    code = 0u;
                } else if (above == 16) {
                    code = 15u;
                } else {
                    const uint64_t at = static_cast<uint64_t>(first) + static_cast<uint64_t>(col + i);
                    const float draw = noise_to_unit_f32(philox_u32(delta.seed, at));
                    code = static_cast<uint32_t>(above - 1) + ((draw < (value - low) / (high - low)) ? 1u : 0u);
                }
                packed |= code << (4 * i);
            }
            dst_weight[(first + col) >> 1] = static_cast<uint8_t>(packed);
        }
        __syncthreads();
    }
}

// ============================================================================
// 6. `scale * kron(w1, w2)` for some rows, into BF16 or FP32.
// ============================================================================

template <bool OutBf16, bool Accumulate>
__global__ void __launch_bounds__(kBlockThreads) lokr_expand_chunk_kernel(
    const float* __restrict__ w1,
    const float* __restrict__ w2,
    const int32_t* __restrict__ row_indices,
    void* __restrict__ out,
    int32_t row_start,
    int32_t chunk_rows,
    int32_t cols,
    int32_t w1_cols,
    int32_t w2_rows,
    int32_t w2_cols,
    float scale) {
    const int32_t local_row = static_cast<int32_t>(blockIdx.x);
    if (local_row >= chunk_rows) {
        return;
    }
    const int32_t global_row = row_start + local_row;
    const int32_t mapped = (row_indices != nullptr) ? __ldg(row_indices + global_row) : global_row;
    const int32_t p = mapped / w2_rows;
    const int32_t q = mapped % w2_rows;
    const float* w1_row = w1 + static_cast<int64_t>(p) * w1_cols;
    const float* w2_row = w2 + static_cast<int64_t>(q) * w2_cols;
    const int64_t out_row_off = static_cast<int64_t>(local_row) * cols;

    for (int32_t col = static_cast<int32_t>(threadIdx.x); col < cols; col += kBlockThreads) {
        const int32_t u = col / w2_cols;
        const int32_t v = col % w2_cols;
        const float val = scale * __ldg(w1_row + u) * __ldg(w2_row + v);
        if constexpr (OutBf16) {
            auto* dst = static_cast<__nv_bfloat16*>(out) + out_row_off + col;
            if constexpr (Accumulate) {
                *dst = __float2bfloat16_rn(__bfloat162float(*dst) + val);
            } else {
                *dst = __float2bfloat16_rn(val);
            }
        } else {
            auto* dst = static_cast<float*>(out) + out_row_off + col;
            if constexpr (Accumulate) {
                *dst += val;
            } else {
                *dst = val;
            }
        }
    }
}

inline bool valid(const StrassenLoraBakeDelta* delta, int32_t rows, int32_t cols, bool gains = false) {
    return delta != nullptr && rows >= 0 && cols >= 0 && delta->rank >= 0 &&
        (delta->rank == 0 || (delta->up != nullptr && delta->down != nullptr)) &&
        (gains || delta->row_gain == nullptr);
}

}  // namespace
}  // namespace strassen_lora_bake

extern "C" {

STRASSEN_EXPORT int lora_bake_bf16(
    const void* src_weight,
    void* dst_weight,
    int32_t rows,
    int32_t cols,
    const StrassenLoraBakeDelta* delta,
    cudaStream_t stream) {
    if (!strassen_lora_bake::valid(delta, rows, cols) || dst_weight == nullptr ||
        (src_weight == nullptr && delta->dense == nullptr)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (rows == 0 || cols == 0) {
        return static_cast<int>(cudaSuccess);
    }
    strassen_lora_bake::lora_bake_bf16_kernel<<<
        static_cast<unsigned int>(rows),
        strassen_lora_bake::kBlockThreads,
        0,
        stream>>>(
        static_cast<const uint16_t*>(src_weight), static_cast<uint16_t*>(dst_weight), rows, cols, *delta);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int lora_bake_fp8_rowwise(
    const uint8_t* src_weight,
    const float* src_scale,
    uint8_t* dst_weight,
    float* dst_scale,
    int32_t rows,
    int32_t cols,
    const StrassenLoraBakeDelta* delta,
    cudaStream_t stream) {
    if (!strassen_lora_bake::valid(delta, rows, cols)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (rows == 0 || cols == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (src_weight == nullptr || src_scale == nullptr ||
        dst_weight == nullptr || dst_scale == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    strassen_lora_bake::lora_bake_fp8_rowwise_kernel<<<
        static_cast<unsigned int>(rows),
        strassen_lora_bake::kBlockThreads,
        0,
        stream>>>(src_weight, src_scale, dst_weight, dst_scale, rows, cols, *delta);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int lora_bake_int8_hadamard(
    const int8_t* src_weight,
    const float* src_scale,
    int8_t* dst_weight,
    float* dst_scale,
    int32_t rows,
    int32_t cols,
    const StrassenLoraBakeDelta* delta,
    cudaStream_t stream) {
    if (!strassen_lora_bake::valid(delta, rows, cols, true)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (rows == 0 || cols == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if ((cols & 255) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (src_weight == nullptr || src_scale == nullptr ||
        dst_weight == nullptr || dst_scale == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    strassen_lora_bake::lora_bake_int8_hadamard_kernel<<<
        static_cast<unsigned int>(rows),
        strassen_lora_bake::kBlockThreads,
        0,
        stream>>>(src_weight, src_scale, dst_weight, dst_scale, rows, cols, *delta);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int lora_bake_nvfp4(
    const uint8_t* src_weight,
    const uint8_t* src_scale,
    const float* scale_2,
    uint8_t* dst_weight,
    uint8_t* dst_scale,
    int32_t rows,
    int32_t cols,
    const StrassenLoraBakeDelta* delta,
    cudaStream_t stream) {
    if (!strassen_lora_bake::valid(delta, rows, cols)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (rows == 0 || cols == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if ((cols & 15) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (src_weight == nullptr || src_scale == nullptr || scale_2 == nullptr ||
        dst_weight == nullptr || dst_scale == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    strassen_lora_bake::lora_bake_nvfp4_kernel<<<
        static_cast<unsigned int>(rows),
        strassen_lora_bake::kBlockThreads,
        0,
        stream>>>(src_weight, src_scale, scale_2, dst_weight, dst_scale, rows, cols, *delta);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int lora_bake_w4a8(
    const uint8_t* src_weight,
    const uint8_t* src_groups,
    const float* src_scale,
    const float* codebook,
    uint8_t* dst_weight,
    uint8_t* dst_groups,
    float* dst_scale,
    int32_t rows,
    int32_t cols,
    const StrassenLoraBakeDelta* delta,
    cudaStream_t stream) {
    if (!strassen_lora_bake::valid(delta, rows, cols) || (cols & 255) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (rows == 0 || cols == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (src_weight == nullptr || src_groups == nullptr || src_scale == nullptr || codebook == nullptr ||
        dst_weight == nullptr || dst_groups == nullptr || dst_scale == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    strassen_lora_bake::lora_bake_w4a8_kernel<<<
        static_cast<unsigned int>(rows),
        strassen_lora_bake::kBlockThreads,
        0,
        stream>>>(
        src_weight, src_groups, src_scale, codebook, dst_weight, dst_groups, dst_scale, rows, cols, *delta);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int lokr_expand_chunk(
    const float* w1,
    const float* w2,
    const int32_t* row_indices,
    void* out,
    int32_t out_is_bf16,
    int32_t accumulate,
    int32_t row_start,
    int32_t chunk_rows,
    int32_t w1_rows,
    int32_t w1_cols,
    int32_t w2_rows,
    int32_t w2_cols,
    float scale,
    cudaStream_t stream) {
    if (chunk_rows < 0 || row_start < 0 || w1_rows <= 0 || w1_cols <= 0 ||
        w2_rows <= 0 || w2_cols <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (chunk_rows == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (w1 == nullptr || w2 == nullptr || out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t cols64 = static_cast<int64_t>(w1_cols) * w2_cols;
    if (cols64 <= 0 || cols64 > std::numeric_limits<int32_t>::max()) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (row_indices == nullptr &&
        static_cast<int64_t>(row_start) + chunk_rows > static_cast<int64_t>(w1_rows) * w2_rows) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int32_t cols = static_cast<int32_t>(cols64);
    const unsigned int grid = static_cast<unsigned int>(chunk_rows);
    if (out_is_bf16 != 0) {
        if (accumulate != 0) {
            strassen_lora_bake::lokr_expand_chunk_kernel<true, true><<<
                grid, strassen_lora_bake::kBlockThreads, 0, stream>>>(
                w1, w2, row_indices, out, row_start, chunk_rows, cols, w1_cols, w2_rows, w2_cols, scale);
        } else {
            strassen_lora_bake::lokr_expand_chunk_kernel<true, false><<<
                grid, strassen_lora_bake::kBlockThreads, 0, stream>>>(
                w1, w2, row_indices, out, row_start, chunk_rows, cols, w1_cols, w2_rows, w2_cols, scale);
        }
    } else {
        if (accumulate != 0) {
            strassen_lora_bake::lokr_expand_chunk_kernel<false, true><<<
                grid, strassen_lora_bake::kBlockThreads, 0, stream>>>(
                w1, w2, row_indices, out, row_start, chunk_rows, cols, w1_cols, w2_rows, w2_cols, scale);
        } else {
            strassen_lora_bake::lokr_expand_chunk_kernel<false, false><<<
                grid, strassen_lora_bake::kBlockThreads, 0, stream>>>(
                w1, w2, row_indices, out, row_start, chunk_rows, cols, w1_cols, w2_rows, w2_cols, scale);
        }
    }
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
