// SPDX-License-Identifier: Apache-2.0
// Native CUDA C++20 Quantized-Lane LoRA & LoKr Baking kernels (`strassen_lora_bake.cu`):
//   - `fp8.rowwise`:   E4M3FN weights + FP32 per-row scales, refit or keep grid,
//                      nearest / 32-column deterministic error-feedback / stochastic rounding
//   - `int8.convrot`:  INT8 weights in rotated regular Hadamard-256 (`H4^⊗4 / 16`) basis +
//                      FP32 per-row scales, in-CTA FWHT-256 on unrotated LoRA/LoKr deltas,
//                      refit or keep grid, nearest / 32-column error-feedback / stochastic rounding
//   - `nvfp4`:         Group-16 E2M1 `low_first` nibbles + row-major E4M3FN block scales +
//                      global FP32 `scale_2` (`multiply` convention), keep (`E2M1_OUTGROWN = 7/6`)
//                      or refit grid, nearest / 16-element error-feedback / stochastic rounding
//   - `lokr_expand`:   Chunked `scale * kron(w1, w2)` expander into BF16 or FP32 for multi-LoKr
//                      composition when callers combine multiple Kronecker adapters.
//
// Verbatim algorithmic parity with `cozy-runtime/src/cozy_runtime/internal/lora_bake.py`,
// `cozy-runtime/src/cozy_runtime/internal/encoding/formats.py` (regular H4⊗H4⊗H4⊗H4),
// `cozy-runtime/kernels/csrc/gemm/rotate.cu`, and `crates/tensorfs/src/format/decode/nvfp4.rs`.
//
// Invariants:
// - Compiled with `-std=c++20 -O3` and strictly WITHOUT `--use_fast_math` (exact IEEE-754).
// - Zero `cudaMalloc`/`cudaFree`, zero host heap allocations, zero `getenv` runtime gates.
// - 100% CUDA Graph capture/replay safe and deterministic across repeated launches.
// - Supports both copy-on-write out-of-place (`dst != src`, leaving shared immutable `varena`
//   base weights untouched) and in-place (`dst == src`) execution in a single launch.
// - Zero local-memory / register spills across `sm_86`, `sm_89`, `sm_90`, `sm_100a`, `sm_120a`.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>

#ifdef _WIN32
#define STRASSEN_EXPORT __declspec(dllexport)
#else
#define STRASSEN_EXPORT __attribute__((visibility("default")))
#endif

extern "C" {

enum StrassenBakeRounding : int32_t {
    STRASSEN_BAKE_ROUND_NEAREST    = 0,
    STRASSEN_BAKE_ROUND_FEEDBACK   = 1,
    STRASSEN_BAKE_ROUND_STOCHASTIC = 2,
};

enum StrassenBakeGrid : int32_t {
    STRASSEN_BAKE_GRID_REFIT = 0,
    STRASSEN_BAKE_GRID_KEEP  = 1,
};

struct StrassenLoraBakeDelta {
    // Low-rank LoRA term: `alpha * (up[rows, rank] @ down[rank, cols])`.
    const float* up;              // [rows, rank] FP32 (may be null if rank == 0)
    const float* down;            // [rank, cols] FP32 (may be null if rank == 0)
    int32_t rank;
    float alpha;

    // Optional additive LoKr term: `lokr_scale * kron(w1, w2)` evaluated on-the-fly.
    const float* lokr_w1;         // [lokr_w1_rows, lokr_w1_cols] FP32, or null
    const float* lokr_w2;         // [lokr_w2_rows, lokr_w2_cols] FP32, or null
    const int32_t* lokr_row_idx;  // optional [rows] row index map (null = identity 0..rows)
    int32_t lokr_w1_rows;
    int32_t lokr_w1_cols;
    int32_t lokr_w2_rows;
    int32_t lokr_w2_cols;
    float lokr_scale;

    // Optional additive dense delta chunk `[rows, cols]` (BF16 when dense_delta_is_bf16 != 0, else FP32).
    const void* dense_delta;
    int32_t dense_delta_is_bf16;
    float dense_scale;

    // Optional DoRA per-row gain `[rows]` FP32 (multiplies base weight row before adding delta).
    const float* row_gain;

    // Quantization policy.
    int32_t rounding_mode;        // StrassenBakeRounding
    int32_t grid_mode;            // StrassenBakeGrid
    uint32_t seed;                // Deterministic Philox counter-PRNG seed
};

}  // extern "C"

namespace strassen_lora_bake {
namespace {

constexpr int kBlockThreads = 256;
constexpr int kMaxSmemRank = 512;
constexpr int kFeedbackRun = 32;
constexpr float kRowScaleFloor = 1e-12f;
constexpr float kE4m3Max = 448.0f;
constexpr float kNvfp4Levels = kE4m3Max * 6.0f;  // 2688.0f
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
// Exact E4M3FN Codec (verbatim `lora_bake.py::_decode_e4m3`, `_nearest`,
// `_stochastic_e4m3`, `_e4m3_at_least`)
// ----------------------------------------------------------------------------

__device__ __forceinline__ float decode_e4m3(uint8_t code) {
    const uint32_t abs_code = static_cast<uint32_t>(code) & 0x7Fu;
    const uint32_t field = abs_code >> 3u;
    const uint32_t mant = abs_code & 0x7u;
    float mag;
    if (abs_code == 0x7Fu) {
        // Reserved NaN code saturates to signed maximum (verbatim `lora_bake.py`).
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

__device__ __forceinline__ uint8_t encode_e4m3_nearest(float val) {
    if (is_nan_f32(val)) {
        return 0u;
    }
    const uint32_t sign = (val < 0.0f) ? 0x80u : 0x00u;
    const float mag = fabsf(val);
    if (mag >= kE4m3Max) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    if (mag < 0.015625f) {
        // Subnormal grid [0, 2^-6) with step 2^-9; code 8 == 2^-6 (even).
        const uint32_t c = static_cast<uint32_t>(rintf(mag * 512.0f));
        return static_cast<uint8_t>(sign | c);
    }
    // Normal IEEE-754 RNE rounding to 3 mantissa bits (20 truncated bits).
    const uint32_t bits = __float_as_uint(mag);
    const uint32_t lsb = (bits >> 20u) & 1u;
    const uint32_t rounded = (bits + (0x7FFFFu + lsb)) >> 20u;
    uint32_t code = rounded - 960u;
    if (code > 126u) {
        code = 126u;
    }
    return static_cast<uint8_t>(sign | code);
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
// Exact E2M1 Codec (verbatim `lora_bake.py::_e2m1_value`, `_e2m1`, `_stochastic_e2m1`)
// Register-only, zero local array indexing.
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

__device__ __forceinline__ uint32_t encode_e2m1_nearest(float val, bool preserve_neg_zero) {
    if (is_nan_f32(val)) {
        return 0u;
    }
    const float mag = fabsf(val);
    uint32_t c = 0u;
    if (mag > 0.25f) c = 1u;   // tie at 0.25 -> 0 (even)
    if (mag >= 0.75f) c = 2u;  // tie at 0.75 -> 2 (even)
    if (mag > 1.25f) c = 3u;   // tie at 1.25 -> 2 (even)
    if (mag >= 1.75f) c = 4u;  // tie at 1.75 -> 4 (even)
    if (mag > 2.50f) c = 5u;   // tie at 2.50 -> 4 (even)
    if (mag >= 3.50f) c = 6u;  // tie at 3.50 -> 6 (even)
    if (mag > 5.00f) c = 7u;   // tie at 5.00 -> 6 (even)
    const bool neg = (c == 0u && fabsf(val) <= 1e-5f) ? preserve_neg_zero : signbit_f32(val);
    return c | (neg ? 8u : 0u);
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
// Shared Reduction & Delta Evaluation Helpers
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
    // Verbatim regular H4 (`formats.py::hadamard` & `rotate.cu`):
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
        s_up[r] = __ldg(up_row + r) * delta.alpha;
    }
}

__device__ __forceinline__ float eval_delta_elem(
    const StrassenLoraBakeDelta& delta,
    const float* s_up,
    int32_t row,
    int32_t col,
    int32_t cols,
    int32_t lokr_p,
    int32_t lokr_q) {
    float d = 0.0f;
    if (delta.rank > 0 && delta.up != nullptr && delta.down != nullptr) {
        const int32_t cached = (delta.rank < kMaxSmemRank) ? delta.rank : kMaxSmemRank;
        for (int32_t r = 0; r < cached; ++r) {
            d = fmaf(s_up[r], __ldg(delta.down + static_cast<int64_t>(r) * cols + col), d);
        }
        if (delta.rank > kMaxSmemRank) {
            const float* up_row = delta.up + static_cast<int64_t>(row) * delta.rank;
            for (int32_t r = cached; r < delta.rank; ++r) {
                d = fmaf(
                    __ldg(up_row + r) * delta.alpha,
                    __ldg(delta.down + static_cast<int64_t>(r) * cols + col),
                    d);
            }
        }
    }
    if (delta.lokr_w1 != nullptr && delta.lokr_w2 != nullptr) {
        const int32_t u = col / delta.lokr_w2_cols;
        const int32_t v = col % delta.lokr_w2_cols;
        const float w1v = __ldg(delta.lokr_w1 + static_cast<int64_t>(lokr_p) * delta.lokr_w1_cols + u);
        const float w2v = __ldg(delta.lokr_w2 + static_cast<int64_t>(lokr_q) * delta.lokr_w2_cols + v);
        d = fmaf(delta.lokr_scale, w1v * w2v, d);
    }
    if (delta.dense_delta != nullptr) {
        const int64_t idx = static_cast<int64_t>(row) * cols + col;
        const float dv = (delta.dense_delta_is_bf16 != 0)
            ? __bfloat162float(static_cast<const __nv_bfloat16*>(delta.dense_delta)[idx])
            : static_cast<const float*>(delta.dense_delta)[idx];
        d = fmaf(delta.dense_scale, dv, d);
    }
    return d;
}

__device__ __forceinline__ void atomic_max_nonneg_f32(float* addr, float val) {
    if (val > 0.0f) {
        atomicMax(reinterpret_cast<uint32_t*>(addr), __float_as_uint(val));
    }
}

// ============================================================================
// 1. FP8 Rowwise Bake Kernel (`fp8.rowwise`)
//    1 CTA (256 threads) = 1 output row.
//    Supports refit or keep scale, and nearest / 32-col error-feedback / stochastic.
// ============================================================================

__global__ void __launch_bounds__(kBlockThreads, 2) bake_fp8_rowwise_kernel(
    const uint8_t* __restrict__ src_weight,
    const float* __restrict__ src_scale,
    uint8_t* __restrict__ dst_weight,
    float* __restrict__ dst_scale,
    int32_t rows,
    int32_t cols,
    StrassenLoraBakeDelta delta) {
    __shared__ float s_up[kMaxSmemRank];
    __shared__ float s_chunk[1024];
    __shared__ uint8_t s_out[1024];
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

    int32_t lokr_p = 0;
    int32_t lokr_q = 0;
    if (delta.lokr_w1 != nullptr && delta.lokr_w2 != nullptr) {
        const int32_t mapped = (delta.lokr_row_idx != nullptr) ? __ldg(delta.lokr_row_idx + row) : row;
        lokr_p = mapped / delta.lokr_w2_rows;
        lokr_q = mapped % delta.lokr_w2_rows;
    }

    const uint8_t* src_row = src_weight + static_cast<int64_t>(row) * cols;
    uint8_t* dst_row = dst_weight + static_cast<int64_t>(row) * cols;

    float new_scale = old_scale;
    const bool keep_exact_base = (delta.grid_mode == STRASSEN_BAKE_GRID_KEEP) && (gain > 0.0f);

    if (delta.grid_mode == STRASSEN_BAKE_GRID_REFIT) {
        float thread_amax = 0.0f;
        for (int32_t col = tid; col < cols; col += kBlockThreads) {
            const float base = decode_e4m3(__ldg(src_row + col)) * old_scale * gain;
            const float d = eval_delta_elem(delta, s_up, row, col, cols, lokr_p, lokr_q);
            thread_amax = fmaxf(thread_amax, fabsf(base + d));
        }
        const float row_amax = block_reduce_max(thread_amax, s_warp_max);
        new_scale = fmaxf(row_amax / kE4m3Max, kRowScaleFloor);
        if (tid == 0) {
            dst_scale[row] = new_scale;
        }
    } else {
        // KEEP mode: when DoRA row_gain > 0, fold gain exactly into scale (verbatim `lora_bake.py`).
        if (keep_exact_base) {
            new_scale = old_scale * gain;
        }
        if (tid == 0) {
            dst_scale[row] = new_scale;
        }
    }

    if (delta.rounding_mode == STRASSEN_BAKE_ROUND_FEEDBACK) {
        // 32-column deterministic error-feedback runs staged in 1024-element chunks (32 runs / chunk).
        for (int32_t chunk_base = 0; chunk_base < cols; chunk_base += 1024) {
            for (int32_t i = 0; i < 4; ++i) {
                const int32_t local = i * kBlockThreads + tid;
                const int32_t col = chunk_base + local;
                if (col < cols) {
                    const float d = eval_delta_elem(delta, s_up, row, col, cols, lokr_p, lokr_q);
                    float payload;
                    if (keep_exact_base) {
                        payload = decode_e4m3(__ldg(src_row + col)) +
                                  ((new_scale != 0.0f) ? (d / new_scale) : 0.0f);
                    } else {
                        const float target = decode_e4m3(__ldg(src_row + col)) * old_scale * gain + d;
                        payload = (new_scale != 0.0f) ? (target / new_scale) : 0.0f;
                    }
                    s_chunk[local] = payload;
                }
            }
            __syncthreads();

            // 1 full warp (32 lanes) runs the 32 independent 32-column feedback loops in parallel.
            if (tid < 32) {
                const int32_t run_local = tid * kFeedbackRun;
                const int32_t run_col = chunk_base + run_local;
                if (run_col < cols) {
                    const int32_t run_len = (cols - run_col < kFeedbackRun) ? (cols - run_col) : kFeedbackRun;
                    float carry = 0.0f;
                    for (int32_t k = 0; k < run_len; ++k) {
                        const float want = s_chunk[run_local + k] + carry;
                        const uint8_t code = encode_e4m3_nearest(want);
                        s_out[run_local + k] = code;
                        carry = want - decode_e4m3(code);
                    }
                }
            }
            __syncthreads();

            for (int32_t i = 0; i < 4; ++i) {
                const int32_t local = i * kBlockThreads + tid;
                const int32_t col = chunk_base + local;
                if (col < cols) {
                    dst_row[col] = s_out[local];
                }
            }
            __syncthreads();
        }
    } else {
        for (int32_t col = tid; col < cols; col += kBlockThreads) {
            const float d = eval_delta_elem(delta, s_up, row, col, cols, lokr_p, lokr_q);
            float payload;
            if (keep_exact_base) {
                payload = decode_e4m3(__ldg(src_row + col)) +
                          ((new_scale != 0.0f) ? (d / new_scale) : 0.0f);
            } else {
                const float target = decode_e4m3(__ldg(src_row + col)) * old_scale * gain + d;
                payload = (new_scale != 0.0f) ? (target / new_scale) : 0.0f;
            }
            uint8_t code;
            if (delta.rounding_mode == STRASSEN_BAKE_ROUND_STOCHASTIC) {
                const uint64_t elem_idx = static_cast<uint64_t>(row) * static_cast<uint64_t>(cols) +
                                          static_cast<uint64_t>(col);
                code = encode_e4m3_stochastic(payload, philox_u32(delta.seed, elem_idx));
            } else {
                code = encode_e4m3_nearest(payload);
            }
            dst_row[col] = code;
        }
    }
}

// ============================================================================
// 2. INT8 ConvRot-256 Bake Kernel (`int8.convrot`)
//    1 CTA (256 threads) = 1 output row.
//    Applies exact orthonormal regular Hadamard-256 (`H4^⊗4 / 16`) in-CTA to
//    every 256-column group of the unrotated LoRA/LoKr delta, adds to rotated
//    base INT8 row, optionally refits scale = max(amax / 127, 1e-12), and
//    re-quantizes to INT8 with nearest / 32-col error-feedback / stochastic.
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

__global__ void __launch_bounds__(kBlockThreads, 2) bake_int8_convrot_kernel(
    const int8_t* __restrict__ src_weight,
    const float* __restrict__ src_scale,
    int8_t* __restrict__ dst_weight,
    float* __restrict__ dst_scale,
    int32_t rows,
    int32_t cols,
    StrassenLoraBakeDelta delta) {
    __shared__ float s_up[kMaxSmemRank];
    __shared__ float s_buf[1024];
    __shared__ int8_t s_out[1024];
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

    int32_t lokr_p = 0;
    int32_t lokr_q = 0;
    if (delta.lokr_w1 != nullptr && delta.lokr_w2 != nullptr) {
        const int32_t mapped = (delta.lokr_row_idx != nullptr) ? __ldg(delta.lokr_row_idx + row) : row;
        lokr_p = mapped / delta.lokr_w2_rows;
        lokr_q = mapped % delta.lokr_w2_rows;
    }

    const int8_t* src_row = src_weight + static_cast<int64_t>(row) * cols;
    int8_t* dst_row = dst_weight + static_cast<int64_t>(row) * cols;

    float new_scale = old_scale;
    const bool keep_exact_base = (delta.grid_mode == STRASSEN_BAKE_GRID_KEEP) && (gain > 0.0f);

    if (delta.grid_mode == STRASSEN_BAKE_GRID_REFIT) {
        float thread_amax = 0.0f;
        for (int32_t chunk_base = 0; chunk_base < cols; chunk_base += 1024) {
            for (int32_t i = 0; i < 4; ++i) {
                const int32_t local = i * kBlockThreads + tid;
                const int32_t col = chunk_base + local;
                if (col < cols) {
                    s_buf[local] = eval_delta_elem(delta, s_up, row, col, cols, lokr_p, lokr_q);
                }
            }
            __syncthreads();
            fwht256_regular_4groups_smem(s_buf, chunk_base, cols);

            for (int32_t i = 0; i < 4; ++i) {
                const int32_t local = i * kBlockThreads + tid;
                const int32_t col = chunk_base + local;
                if (col < cols) {
                    const float base_rot = static_cast<float>(__ldg(src_row + col)) * old_scale * gain;
                    thread_amax = fmaxf(thread_amax, fabsf(base_rot + s_buf[local]));
                }
            }
            __syncthreads();
        }
        const float row_amax = block_reduce_max(thread_amax, s_warp_max);
        new_scale = fmaxf(row_amax / 127.0f, kRowScaleFloor);
        if (tid == 0) {
            dst_scale[row] = new_scale;
        }
    } else {
        if (keep_exact_base) {
            new_scale = old_scale * gain;
        }
        if (tid == 0) {
            dst_scale[row] = new_scale;
        }
    }

    // Quantize pass (only pass in KEEP mode; pass 2 in REFIT mode).
    for (int32_t chunk_base = 0; chunk_base < cols; chunk_base += 1024) {
        for (int32_t i = 0; i < 4; ++i) {
            const int32_t local = i * kBlockThreads + tid;
            const int32_t col = chunk_base + local;
            if (col < cols) {
                s_buf[local] = eval_delta_elem(delta, s_up, row, col, cols, lokr_p, lokr_q);
            }
        }
        __syncthreads();
        fwht256_regular_4groups_smem(s_buf, chunk_base, cols);

        if (delta.rounding_mode == STRASSEN_BAKE_ROUND_FEEDBACK) {
            for (int32_t i = 0; i < 4; ++i) {
                const int32_t local = i * kBlockThreads + tid;
                const int32_t col = chunk_base + local;
                if (col < cols) {
                    const float d_rot = s_buf[local];
                    float payload;
                    if (keep_exact_base) {
                        payload = static_cast<float>(__ldg(src_row + col)) +
                                  ((new_scale != 0.0f) ? (d_rot / new_scale) : 0.0f);
                    } else {
                        const float target =
                            static_cast<float>(__ldg(src_row + col)) * old_scale * gain + d_rot;
                        payload = (new_scale != 0.0f) ? (target / new_scale) : 0.0f;
                    }
                    s_buf[local] = payload;
                }
            }
            __syncthreads();

            if (tid < 32) {
                const int32_t run_local = tid * kFeedbackRun;
                const int32_t run_col = chunk_base + run_local;
                if (run_col < cols) {
                    const int32_t run_len = (cols - run_col < kFeedbackRun) ? (cols - run_col) : kFeedbackRun;
                    float carry = 0.0f;
                    for (int32_t k = 0; k < run_len; ++k) {
                        const float want = s_buf[run_local + k] + carry;
                        const float qf = fminf(fmaxf(rintf(want), -127.0f), 127.0f);
                        s_out[run_local + k] = static_cast<int8_t>(static_cast<int32_t>(qf));
                        carry = want - qf;
                    }
                }
            }
            __syncthreads();

            for (int32_t i = 0; i < 4; ++i) {
                const int32_t local = i * kBlockThreads + tid;
                const int32_t col = chunk_base + local;
                if (col < cols) {
                    dst_row[col] = s_out[local];
                }
            }
            __syncthreads();
        } else {
            for (int32_t i = 0; i < 4; ++i) {
                const int32_t local = i * kBlockThreads + tid;
                const int32_t col = chunk_base + local;
                if (col < cols) {
                    const float d_rot = s_buf[local];
                    float payload;
                    if (keep_exact_base) {
                        payload = static_cast<float>(__ldg(src_row + col)) +
                                  ((new_scale != 0.0f) ? (d_rot / new_scale) : 0.0f);
                    } else {
                        const float target =
                            static_cast<float>(__ldg(src_row + col)) * old_scale * gain + d_rot;
                        payload = (new_scale != 0.0f) ? (target / new_scale) : 0.0f;
                    }
                    float qf;
                    if (delta.rounding_mode == STRASSEN_BAKE_ROUND_STOCHASTIC) {
                        const uint64_t elem_idx = static_cast<uint64_t>(row) * static_cast<uint64_t>(cols) +
                                                  static_cast<uint64_t>(col);
                        const float draw = noise_to_unit_f32(philox_u32(delta.seed, elem_idx));
                        qf = fminf(fmaxf(floorf(payload + draw), -127.0f), 127.0f);
                    } else {
                        qf = fminf(fmaxf(rintf(payload), -127.0f), 127.0f);
                    }
                    dst_row[col] = static_cast<int8_t>(static_cast<int32_t>(qf));
                }
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// 3. NVFP4 Bake Kernel (`nvfp4`)
//    1 CTA (256 threads) = 1 output row; each thread owns 16-element blocks.
//    Every access to `t[16]` uses a compile-time constant index -> 0 spills!
// ============================================================================

__global__ void zero_f32_kernel(float* dst) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *dst = 0.0f;
    }
}

__global__ void finalize_nvfp4_scale2_kernel(
    const float* __restrict__ src_scale_2,
    const float* __restrict__ global_amax_in,
    float* __restrict__ dst_scale_2) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        if (global_amax_in != nullptr) {
            const float amax = *global_amax_in;
            *dst_scale_2 = (amax > 0.0f) ? (amax / kNvfp4Levels) : 1.0f;
        } else {
            *dst_scale_2 = *src_scale_2;
        }
    }
}

__global__ void __launch_bounds__(kBlockThreads, 2) nvfp4_global_amax_kernel(
    const uint8_t* __restrict__ src_weight,
    const uint8_t* __restrict__ src_scale,
    const float* __restrict__ src_scale_2,
    float* __restrict__ global_amax_out,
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

    load_up_row_smem(delta, row, s_up);
    __syncthreads();

    int32_t lokr_p = 0;
    int32_t lokr_q = 0;
    if (delta.lokr_w1 != nullptr && delta.lokr_w2 != nullptr) {
        const int32_t mapped = (delta.lokr_row_idx != nullptr) ? __ldg(delta.lokr_row_idx + row) : row;
        lokr_p = mapped / delta.lokr_w2_rows;
        lokr_q = mapped % delta.lokr_w2_rows;
    }

    const int32_t num_blocks = cols >> 4;
    const float src_second = __ldg(src_scale_2);
    const float gain = (delta.row_gain != nullptr) ? __ldg(delta.row_gain + row) : 1.0f;
    const uint8_t* src_w_row = src_weight + static_cast<int64_t>(row) * (cols >> 1);
    const uint8_t* src_s_row = src_scale + static_cast<int64_t>(row) * num_blocks;

    float thread_amax = 0.0f;
    for (int32_t blk = tid; blk < num_blocks; blk += kBlockThreads) {
        const float eff_scale = decode_e4m3(__ldg(src_s_row + blk) & 0x7Fu) * src_second * gain;
        const int32_t col_base = blk << 4;
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            const uint8_t packed = __ldg(src_w_row + (blk << 3) + i);
            const float v0 = decode_e2m1(packed & 0x0Fu) * eff_scale +
                             eval_delta_elem(delta, s_up, row, col_base + 2 * i, cols, lokr_p, lokr_q);
            const float v1 = decode_e2m1(packed >> 4u) * eff_scale +
                             eval_delta_elem(delta, s_up, row, col_base + 2 * i + 1, cols, lokr_p, lokr_q);
            thread_amax = fmaxf(thread_amax, fmaxf(fabsf(v0), fabsf(v1)));
        }
    }

    const float row_amax = block_reduce_max(thread_amax, s_warp_max);
    if (tid == 0) {
        atomic_max_nonneg_f32(global_amax_out, row_amax);
    }
}

__global__ void __launch_bounds__(kBlockThreads) bake_nvfp4_kernel(
    const uint8_t* __restrict__ src_weight,
    const uint8_t* __restrict__ src_scale,
    const float* __restrict__ src_scale_2,
    uint8_t* __restrict__ dst_weight,
    uint8_t* __restrict__ dst_scale,
    const float* __restrict__ global_amax_in,  // null unless REFIT with global scale_2 refit
    int32_t rows,
    int32_t cols,
    StrassenLoraBakeDelta delta) {
    __shared__ float s_up[kMaxSmemRank];

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    load_up_row_smem(delta, row, s_up);
    __syncthreads();

    int32_t lokr_p = 0;
    int32_t lokr_q = 0;
    if (delta.lokr_w1 != nullptr && delta.lokr_w2 != nullptr) {
        const int32_t mapped = (delta.lokr_row_idx != nullptr) ? __ldg(delta.lokr_row_idx + row) : row;
        lokr_p = mapped / delta.lokr_w2_rows;
        lokr_q = mapped % delta.lokr_w2_rows;
    }

    const int32_t num_blocks = cols >> 4;
    const float src_second = __ldg(src_scale_2);
    float dst_second = src_second;
    if (delta.grid_mode == STRASSEN_BAKE_GRID_REFIT && global_amax_in != nullptr) {
        const float amax = __ldg(global_amax_in);
        dst_second = (amax > 0.0f) ? (amax / kNvfp4Levels) : 1.0f;
    }

    const float gain = (delta.row_gain != nullptr) ? __ldg(delta.row_gain + row) : 1.0f;
    const uint8_t* src_w_row = src_weight + static_cast<int64_t>(row) * (cols >> 1);
    const uint8_t* src_s_row = src_scale + static_cast<int64_t>(row) * num_blocks;
    uint8_t* dst_w_row = dst_weight + static_cast<int64_t>(row) * (cols >> 1);
    uint8_t* dst_s_row = dst_scale + static_cast<int64_t>(row) * num_blocks;

    const int32_t cached_rank = (delta.rank < kMaxSmemRank) ? delta.rank : kMaxSmemRank;
    const float* up_row = (delta.rank > kMaxSmemRank && delta.up != nullptr)
        ? (delta.up + static_cast<int64_t>(row) * delta.rank)
        : nullptr;

    for (int32_t blk = tid; blk < num_blocks; blk += kBlockThreads) {
        const uint8_t old_sc_code = __ldg(src_s_row + blk) & 0x7Fu;
        const float old_sc_val = decode_e4m3(old_sc_code);
        const float old_eff_scale = old_sc_val * src_second * gain;
        const int32_t col_base = blk << 4;

        // Decode 16 E2M1 nibbles into compile-time-indexed scalar registers (0 spills).
        float t[16];
        uint32_t old_neg_mask = 0u;
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            const uint8_t packed = __ldg(src_w_row + (blk << 3) + i);
            const uint32_t lo = packed & 0x0Fu;
            const uint32_t hi = packed >> 4u;
            if (lo >= 8u) old_neg_mask |= (1u << (2 * i));
            if (hi >= 8u) old_neg_mask |= (1u << (2 * i + 1));
            t[2 * i] = decode_e2m1(lo) * old_eff_scale;
            t[2 * i + 1] = decode_e2m1(hi) * old_eff_scale;
        }

        // Add low-rank LoRA delta (reusing `s_up[r]` across all 16 elements).
        if (delta.rank > 0 && delta.up != nullptr && delta.down != nullptr) {
            for (int32_t r = 0; r < cached_rank; ++r) {
                const float u = s_up[r];
                const float* d_ptr = delta.down + static_cast<int64_t>(r) * cols + col_base;
#pragma unroll
                for (int32_t j = 0; j < 16; ++j) {
                    t[j] = fmaf(u, __ldg(d_ptr + j), t[j]);
                }
            }
            if (up_row != nullptr) {
                for (int32_t r = cached_rank; r < delta.rank; ++r) {
                    const float u = __ldg(up_row + r) * delta.alpha;
                    const float* d_ptr = delta.down + static_cast<int64_t>(r) * cols + col_base;
#pragma unroll
                    for (int32_t j = 0; j < 16; ++j) {
                        t[j] = fmaf(u, __ldg(d_ptr + j), t[j]);
                    }
                }
            }
        }

        // Add optional LoKr delta.
        if (delta.lokr_w1 != nullptr && delta.lokr_w2 != nullptr) {
#pragma unroll
            for (int32_t j = 0; j < 16; ++j) {
                const int32_t col = col_base + j;
                const int32_t u = col / delta.lokr_w2_cols;
                const int32_t v = col % delta.lokr_w2_cols;
                const float w1v = __ldg(delta.lokr_w1 + static_cast<int64_t>(lokr_p) * delta.lokr_w1_cols + u);
                const float w2v = __ldg(delta.lokr_w2 + static_cast<int64_t>(lokr_q) * delta.lokr_w2_cols + v);
                t[j] = fmaf(delta.lokr_scale, w1v * w2v, t[j]);
            }
        }

        // Add optional dense delta chunk.
        if (delta.dense_delta != nullptr) {
            const int64_t row_off = static_cast<int64_t>(row) * cols + col_base;
            if (delta.dense_delta_is_bf16 != 0) {
                const __nv_bfloat16* dp = static_cast<const __nv_bfloat16*>(delta.dense_delta) + row_off;
#pragma unroll
                for (int32_t j = 0; j < 16; ++j) {
                    t[j] = fmaf(delta.dense_scale, __bfloat162float(dp[j]), t[j]);
                }
            } else {
                const float* dp = static_cast<const float*>(delta.dense_delta) + row_off;
#pragma unroll
                for (int32_t j = 0; j < 16; ++j) {
                    t[j] = fmaf(delta.dense_scale, dp[j], t[j]);
                }
            }
        }

        // Per-16 block absmax and E4M3 block scale update.
        float block_amax = 0.0f;
#pragma unroll
        for (int32_t j = 0; j < 16; ++j) {
            block_amax = fmaxf(block_amax, fabsf(t[j]));
        }

        const float need = (dst_second > 0.0f) ? (block_amax / (6.0f * dst_second)) : 0.0f;
        const uint8_t fits = e4m3_at_least(need);
        uint8_t new_sc_code = fits;
        if (delta.grid_mode == STRASSEN_BAKE_GRID_KEEP) {
            // Verbatim `lora_bake.py` lines 509 & 987 (`E2M1_OUTGROWN = 7/6`).
            const bool grown = (need * 6.0f) > (old_sc_val * 7.0f);
            new_sc_code = grown ? fits : old_sc_code;
        }
        const bool has_delta =
            (delta.rank > 0 && delta.up != nullptr && delta.down != nullptr) ||
            (delta.lokr_w1 != nullptr && delta.lokr_w2 != nullptr) ||
            (delta.dense_delta != nullptr);
        if (!has_delta && new_sc_code == old_sc_code && dst_second == src_second && gain == 1.0f &&
            delta.rounding_mode != STRASSEN_BAKE_ROUND_STOCHASTIC) {
            dst_s_row[blk] = new_sc_code;
#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                dst_w_row[(blk << 3) + i] = __ldg(src_w_row + (blk << 3) + i);
            }
            continue;
        }
        const float unit = decode_e4m3(new_sc_code) * dst_second;

        // Quantize 16 elements and pack in canonical `low_first` order (even=low, odd=high).
        if (delta.rounding_mode == STRASSEN_BAKE_ROUND_FEEDBACK) {
            float carry = 0.0f;
#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                const float p0 = (unit > 0.0f) ? (t[2 * i] / unit) : 0.0f;
                const float w0 = p0 + carry;
                const uint32_t c0 = encode_e2m1_nearest(w0, (old_neg_mask & (1u << (2 * i))) != 0u);
                carry = w0 - decode_e2m1(c0);

                const float p1 = (unit > 0.0f) ? (t[2 * i + 1] / unit) : 0.0f;
                const float w1 = p1 + carry;
                const uint32_t c1 = encode_e2m1_nearest(w1, (old_neg_mask & (1u << (2 * i + 1))) != 0u);
                carry = w1 - decode_e2m1(c1);

                dst_w_row[(blk << 3) + i] = static_cast<uint8_t>((c0 & 0x0Fu) | ((c1 & 0x0Fu) << 4u));
            }
        } else if (delta.rounding_mode == STRASSEN_BAKE_ROUND_STOCHASTIC) {
            const uint64_t base_idx =
                static_cast<uint64_t>(row) * static_cast<uint64_t>(cols) + static_cast<uint64_t>(col_base);
#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                const float p0 = (unit > 0.0f) ? (t[2 * i] / unit) : 0.0f;
                const float d0 = noise_to_unit_f32(philox_u32(delta.seed, base_idx + static_cast<uint64_t>(2 * i)));
                const uint32_t c0 = encode_e2m1_stochastic(p0, d0, (old_neg_mask & (1u << (2 * i))) != 0u);

                const float p1 = (unit > 0.0f) ? (t[2 * i + 1] / unit) : 0.0f;
                const float d1 = noise_to_unit_f32(philox_u32(delta.seed, base_idx + static_cast<uint64_t>(2 * i + 1)));
                const uint32_t c1 = encode_e2m1_stochastic(p1, d1, (old_neg_mask & (1u << (2 * i + 1))) != 0u);

                dst_w_row[(blk << 3) + i] = static_cast<uint8_t>((c0 & 0x0Fu) | ((c1 & 0x0Fu) << 4u));
            }
        } else {
#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                const float p0 = (unit > 0.0f) ? (t[2 * i] / unit) : 0.0f;
                const uint32_t c0 = encode_e2m1_nearest(p0, (old_neg_mask & (1u << (2 * i))) != 0u);

                const float p1 = (unit > 0.0f) ? (t[2 * i + 1] / unit) : 0.0f;
                const uint32_t c1 = encode_e2m1_nearest(p1, (old_neg_mask & (1u << (2 * i + 1))) != 0u);

                dst_w_row[(blk << 3) + i] = static_cast<uint8_t>((c0 & 0x0Fu) | ((c1 & 0x0Fu) << 4u));
            }
        }

        dst_s_row[blk] = new_sc_code;
    }
}

// ============================================================================
// 4. Chunked LoKr Expander (`scale * kron(w1, w2)` -> BF16 or FP32 chunk)
//    Allows composing multiple LoKr terms into a bounded row-chunk buffer
//    without ever materializing a full `[rows, cols]` weight matrix in VRAM.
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

inline int validate_delta(const StrassenLoraBakeDelta* delta, int32_t rows, int32_t cols) {
    if (delta == nullptr || rows < 0 || cols < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (delta->rank < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (delta->rank > 0 && (delta->up == nullptr || delta->down == nullptr)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if ((delta->lokr_w1 != nullptr) != (delta->lokr_w2 != nullptr)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (delta->lokr_w1 != nullptr) {
        if (delta->lokr_w1_rows <= 0 || delta->lokr_w1_cols <= 0 ||
            delta->lokr_w2_rows <= 0 || delta->lokr_w2_cols <= 0) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        if (static_cast<int64_t>(delta->lokr_w1_cols) * delta->lokr_w2_cols != cols) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        if (delta->lokr_row_idx == nullptr &&
            static_cast<int64_t>(delta->lokr_w1_rows) * delta->lokr_w2_rows < rows) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
    }
    if (delta->rounding_mode < STRASSEN_BAKE_ROUND_NEAREST ||
        delta->rounding_mode > STRASSEN_BAKE_ROUND_STOCHASTIC) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (delta->grid_mode < STRASSEN_BAKE_GRID_REFIT ||
        delta->grid_mode > STRASSEN_BAKE_GRID_KEEP) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(cudaSuccess);
}

}  // namespace
}  // namespace strassen_lora_bake

extern "C" {

STRASSEN_EXPORT int strassen_lora_bake_fp8_rowwise(
    const uint8_t* src_weight,
    const float* src_scale,
    uint8_t* dst_weight,
    float* dst_scale,
    int32_t rows,
    int32_t cols,
    const StrassenLoraBakeDelta* delta,
    cudaStream_t stream) {
    const int rc = strassen_lora_bake::validate_delta(delta, rows, cols);
    if (rc != static_cast<int>(cudaSuccess)) {
        return rc;
    }
    if (rows == 0 || cols == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (src_weight == nullptr || src_scale == nullptr ||
        dst_weight == nullptr || dst_scale == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    strassen_lora_bake::bake_fp8_rowwise_kernel<<<
        static_cast<unsigned int>(rows),
        strassen_lora_bake::kBlockThreads,
        0,
        stream>>>(src_weight, src_scale, dst_weight, dst_scale, rows, cols, *delta);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_lora_bake_int8_convrot(
    const int8_t* src_weight,
    const float* src_scale,
    int8_t* dst_weight,
    float* dst_scale,
    int32_t rows,
    int32_t cols,
    const StrassenLoraBakeDelta* delta,
    cudaStream_t stream) {
    const int rc = strassen_lora_bake::validate_delta(delta, rows, cols);
    if (rc != static_cast<int>(cudaSuccess)) {
        return rc;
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
    strassen_lora_bake::bake_int8_convrot_kernel<<<
        static_cast<unsigned int>(rows),
        strassen_lora_bake::kBlockThreads,
        0,
        stream>>>(src_weight, src_scale, dst_weight, dst_scale, rows, cols, *delta);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_lora_bake_nvfp4(
    const uint8_t* src_weight,
    const uint8_t* src_scale,
    const float* src_scale_2,
    uint8_t* dst_weight,
    uint8_t* dst_scale,
    float* dst_scale_2,
    float* global_amax_scratch,
    int32_t rows,
    int32_t cols,
    const StrassenLoraBakeDelta* delta,
    cudaStream_t stream) {
    const int rc = strassen_lora_bake::validate_delta(delta, rows, cols);
    if (rc != static_cast<int>(cudaSuccess)) {
        return rc;
    }
    if (rows == 0 || cols == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if ((cols & 15) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (src_weight == nullptr || src_scale == nullptr || src_scale_2 == nullptr ||
        dst_weight == nullptr || dst_scale == nullptr || dst_scale_2 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const float* amax_ptr = nullptr;
    if (delta->grid_mode == STRASSEN_BAKE_GRID_REFIT && global_amax_scratch != nullptr) {
        strassen_lora_bake::zero_f32_kernel<<<1, 1, 0, stream>>>(global_amax_scratch);
        strassen_lora_bake::nvfp4_global_amax_kernel<<<
            static_cast<unsigned int>(rows),
            strassen_lora_bake::kBlockThreads,
            0,
            stream>>>(src_weight, src_scale, src_scale_2, global_amax_scratch, rows, cols, *delta);
        const cudaError_t err1 = cudaGetLastError();
        if (err1 != cudaSuccess) {
            return static_cast<int>(err1);
        }
        amax_ptr = global_amax_scratch;
    }
    strassen_lora_bake::bake_nvfp4_kernel<<<
        static_cast<unsigned int>(rows),
        strassen_lora_bake::kBlockThreads,
        0,
        stream>>>(
        src_weight,
        src_scale,
        src_scale_2,
        dst_weight,
        dst_scale,
        amax_ptr,
        rows,
        cols,
        *delta);
    const cudaError_t err2 = cudaGetLastError();
    if (err2 != cudaSuccess) {
        return static_cast<int>(err2);
    }
    if (dst_scale_2 != src_scale_2 || amax_ptr != nullptr) {
        strassen_lora_bake::finalize_nvfp4_scale2_kernel<<<1, 1, 0, stream>>>(
            src_scale_2, amax_ptr, dst_scale_2);
        return static_cast<int>(cudaGetLastError());
    }
    return static_cast<int>(cudaSuccess);
}

STRASSEN_EXPORT int strassen_lokr_expand_chunk(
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
