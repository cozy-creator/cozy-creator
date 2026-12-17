// SPDX-License-Identifier: Apache-2.0
// Custom Fusions 1 & 2 (`cr-369` & `cr-370`) in CUDA C++20 (`-std=c++20`):
//
// 1. `strassen_fused_qkv_norm_rope_bf16` (`cr-369`):
//    Single HBM read of packed `qkv` (`[B, S, (H_q + 2*H_kv)*D]` or strided `[B, S, qkv_seq_stride]`),
//    register split into Q/K/V, per-head QK-RMSNorm (exact FP32 variance + optional affine or
//    zero-centered weights), 2D/3D/4D interleaved or split-half RoPE (full or partial `rotary_dim`),
//    and vectorized 128-bit (`uint4`) stores to contiguous `[B, S, H_q, D]` / `[B, S, H_kv, D]` BF16.
//
// 2. `strassen_fused_qkv_norm_rope_quant_int8` (`cr-369` INT8):
//    Fuses QKV split + per-head QK-RMSNorm + RoPE + blockwise INT8 Q/K quantization matching
//    `crates/strassen/csrc/attn/quant_prep.cu` (`Q` 16-row blocks padded to 128, `K` 64-row blocks
//    padded to 64 with optional `k_mean` subtraction, plus contiguous BF16 `V` copy) in one launch.
//
// 3. `strassen_fused_residual_rmsnorm_adaln_bf16` (`cr-370`):
//    Single-pass gated residual (`updated_res = bf16(residual + gate_fn(gate) * x)` with linear or
//    tanh gate) + exact FP32 RMSNorm (optional affine or zero-centered weight) + AdaLN modulation
//    (`norm * (1 + scale) + shift`) using 128-bit (`uint4`) loads/stores and register-resident BF16
//    buffering up to `cols = 8192`.
//
// 4. `strassen_fused_residual_rmsnorm_adaln_fp8` (`cr-370` FP8):
//    Same single-pass gated residual + RMSNorm + AdaLN, fused directly with rowwise FP8 E4M3fn
//    quantization (`row_scale = max(row_amax / 448.0f, 1e-12f)`) + optional BF16 output.
//
// Build & Safety Policy (Owner decisions 2026-12-17 / Rule 17):
// - Compiled with `-std=c++20 -O3` WITHOUT `--use_fast_math` so reductions and BF16 rounding stay
//   exact IEEE-754.
// - Inline PTX ONLY for 1-line hardware intrinsics `nvcc` lacks (`cvt.rn.satfinite.e4m3x2.f32` on
//   `sm_89+`, with exact IEEE-754 software fallback on `sm_80`/`sm_86`).
// - Zero `cudaMalloc`, zero host sync, 100% CUDA Graph capturable, register-only (`workspace == 0`).

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#ifdef _WIN32
#define STRASSEN_EXPORT __declspec(dllexport)
#else
#define STRASSEN_EXPORT __attribute__((visibility("default")))
#endif

namespace strassen_fused_blocks {
namespace {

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

// ============================================================================
// Kernel 1a (`cr-369`): Packed QKV Split + Per-Head QK-RMSNorm + RoPE (BF16)
// ============================================================================

// Fast 128-bit (`uint4`) vectorized kernel for D in {64, 128, 256}:
// - `kSubWarp = kHeadDim / 8` threads per head (8, 16, or 32), each owning 8 BF16 elements (1 uint4).
// - Zero shared memory, zero local-memory spills, 100% coalesced 128-bit reads & writes.
// - Supports full or partial interleaved RoPE, full SplitHalf RoPE, and half-dim SplitHalf RoPE.
template <int kHeadDim>
__global__ void __launch_bounds__(128, 4) fused_qkv_norm_rope_bf16_vec_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int batch,
    int seq,
    int heads_q,
    int heads_kv,
    int rotary_dim,
    int64_t qkv_seq_stride,
    int norm_mode,
    int interleaved,
    float eps) {
    static_assert(kHeadDim == 64 || kHeadDim == 128 || kHeadDim == 256);
    constexpr int kSubWarp = kHeadDim / 8;  // 8, 16, or 32
    constexpr int kThreads = 128;
    constexpr int kHeadsPerCta = kThreads / kSubWarp;  // 16, 8, or 4

    const int64_t tok = static_cast<int64_t>(blockIdx.x);
    const int head_in_cta = static_cast<int>(threadIdx.x) / kSubWarp;
    const int lane_in_head = static_cast<int>(threadIdx.x) & (kSubWarp - 1);
    const int c0 = lane_in_head * 8;
    const int h_total = heads_q + 2 * heads_kv;
    const int h_cat = static_cast<int>(blockIdx.y) * kHeadsPerCta + head_in_cta;

    const bool valid = (h_cat < h_total);
    const bool is_q = valid && (h_cat < heads_q);
    const bool is_k = valid && (h_cat >= heads_q) && (h_cat < heads_q + heads_kv);
    const bool is_v = valid && (h_cat >= heads_q + heads_kv);
    const bool is_qk = is_q || is_k;

    const __nv_bfloat16* qkv_tok = qkv + tok * qkv_seq_stride;

    // Fast streaming 128-bit copy for V heads.
    if (is_v) {
        if (v_out != nullptr) {
            const int h_v = h_cat - heads_q - heads_kv;
            const __nv_bfloat16* src = qkv_tok + static_cast<int64_t>(h_cat) * kHeadDim + c0;
            __nv_bfloat16* dst =
                v_out + (tok * static_cast<int64_t>(heads_kv) + h_v) * kHeadDim + c0;
            store_bf16x8_u4(dst, load_bf16x8_u4(src));
        }
    }
    // If every lane in this warp is V or trailing out-of-bounds, exit immediately (zero wasted
    // RMSNorm/RoPE arithmetic); boundary warps mixing K and V stay converged for shuffles.
    if (__all_sync(0xffffffffu, !is_qk)) {
        return;
    }

    float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (is_qk) {
        const __nv_bfloat16* src = qkv_tok + static_cast<int64_t>(h_cat) * kHeadDim + c0;
        unpack_bf16x8_u4(load_bf16x8_u4(src), v);
    }

    // Step 1: Optional per-head RMSNorm in exact IEEE-754 FP32.
    if (norm_mode != 0) {
        float sum_sq = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            sum_sq = fmaf(v[j], v[j], sum_sq);
        }
        sum_sq = subwarp_reduce_sum<kSubWarp>(sum_sq);
        const float inv_rms = rsqrtf(sum_sq / static_cast<float>(kHeadDim) + eps);

        const __nv_bfloat16* w_ptr = is_q ? q_norm_w : (is_k ? k_norm_w : nullptr);
        if (w_ptr != nullptr) {
            float w[8];
            unpack_bf16x8_u4(load_bf16x8_u4(w_ptr + c0), w);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                v[j] = v[j] * inv_rms * apply_norm_weight(w[j], norm_mode);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                v[j] *= inv_rms;
            }
        }
    }

    // Step 2: Optional RoPE (Interleaved or SplitHalf) in registers.
    if (cos_table != nullptr && sin_table != nullptr) {
        const int s = (batch == 1) ? static_cast<int>(tok) : static_cast<int>(tok % seq);
        const int half_rot = rotary_dim >> 1;
        const float* cos_s = cos_table + static_cast<int64_t>(s) * half_rot;
        const float* sin_s = sin_table + static_cast<int64_t>(s) * half_rot;

        if (interleaved != 0) {
            if (is_qk) {
                const int p0 = c0 >> 1;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int p = p0 + j;
                    if (p < half_rot) {
                        const float c = __ldg(cos_s + p);
                        const float sv = __ldg(sin_s + p);
                        const float x0 = v[2 * j];
                        const float x1 = v[2 * j + 1];
                        v[2 * j] = x0 * c - x1 * sv;
                        v[2 * j + 1] = x0 * sv + x1 * c;
                    }
                }
            }
        } else if (rotary_dim == kHeadDim) {
            constexpr int kHalfLanes = kSubWarp >> 1;
            const bool is_second = (lane_in_head >= kHalfLanes);
            const int pair_base = (lane_in_head & (kHalfLanes - 1)) * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float partner = __shfl_xor_sync(0xffffffffu, v[j], kHalfLanes);
                if (is_qk) {
                    const float c = __ldg(cos_s + pair_base + j);
                    const float sv = __ldg(sin_s + pair_base + j);
                    v[j] = is_second ? (partner * sv + v[j] * c) : (v[j] * c - partner * sv);
                }
            }
        } else {
            // Half-dim SplitHalf partial RoPE (`rotary_dim == kHeadDim / 2`).
            constexpr int kQuarterLanes = kSubWarp >> 2;
            const bool in_rot = (lane_in_head < 2 * kQuarterLanes);
            const bool is_second = (lane_in_head >= kQuarterLanes);
            const int pair_base = (lane_in_head & (kQuarterLanes - 1)) * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float partner = __shfl_xor_sync(0xffffffffu, v[j], kQuarterLanes);
                if (is_qk && in_rot) {
                    const float c = __ldg(cos_s + pair_base + j);
                    const float sv = __ldg(sin_s + pair_base + j);
                    v[j] = is_second ? (partner * sv + v[j] * c) : (v[j] * c - partner * sv);
                }
            }
        }
    }

    // Step 3: Vectorized 128-bit store to contiguous `[B, S, H_q, D]` / `[B, S, H_kv, D]`.
    if (is_q) {
        __nv_bfloat16* dst =
            q_out + (tok * static_cast<int64_t>(heads_q) + h_cat) * kHeadDim + c0;
        store_bf16x8_u4(dst, pack_bf16x8_u4(v));
    } else if (is_k) {
        const int h_k = h_cat - heads_q;
        __nv_bfloat16* dst =
            k_out + (tok * static_cast<int64_t>(heads_kv) + h_k) * kHeadDim + c0;
        store_bf16x8_u4(dst, pack_bf16x8_u4(v));
    }
}

// General fallback kernel (1 warp per head, 4 warps = 128 threads/CTA):
// Supports ANY even `head_dim <= 256`, ANY even `rotary_dim <= head_dim`, and arbitrary alignment.
__global__ void __launch_bounds__(128, 4) fused_qkv_norm_rope_bf16_general_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int batch,
    int seq,
    int heads_q,
    int heads_kv,
    int head_dim,
    int rotary_dim,
    int64_t qkv_seq_stride,
    int norm_mode,
    int interleaved,
    float eps) {
    constexpr int kWarpsPerCta = 4;
    constexpr int kMaxRegPairs = 4;  // 32 lanes * 4 pairs * 2 = 256 elements max.

    const int64_t tok = static_cast<int64_t>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int h_total = heads_q + 2 * heads_kv;
    const int h_cat = static_cast<int>(blockIdx.y) * kWarpsPerCta + warp;
    if (h_cat >= h_total) {
        return;
    }

    const __nv_bfloat16* src = qkv + tok * qkv_seq_stride + static_cast<int64_t>(h_cat) * head_dim;

    if (h_cat >= heads_q + heads_kv) {
        if (v_out != nullptr) {
            const int h_v = h_cat - heads_q - heads_kv;
            __nv_bfloat16* dst =
                v_out + (tok * static_cast<int64_t>(heads_kv) + h_v) * head_dim;
            for (int c = lane; c < head_dim; c += kWarpSize) {
                dst[c] = src[c];
            }
        }
        return;
    }

    const bool is_q = (h_cat < heads_q);
    __nv_bfloat16* dst = is_q
        ? (q_out + (tok * static_cast<int64_t>(heads_q) + h_cat) * head_dim)
        : (k_out + (tok * static_cast<int64_t>(heads_kv) + (h_cat - heads_q)) * head_dim);
    const __nv_bfloat16* w_ptr = is_q ? q_norm_w : k_norm_w;

    const bool do_rope = (cos_table != nullptr && sin_table != nullptr);
    const int half_rot = rotary_dim >> 1;
    const int s = (batch == 1) ? static_cast<int>(tok) : static_cast<int>(tok % seq);
    const float* cos_s = do_rope ? (cos_table + static_cast<int64_t>(s) * half_rot) : nullptr;
    const float* sin_s = do_rope ? (sin_table + static_cast<int64_t>(s) * half_rot) : nullptr;

    if (interleaved != 0 || !do_rope) {
        const int half_dim = head_dim >> 1;
        float e0[kMaxRegPairs];
        float e1[kMaxRegPairs];
        float sum_sq = 0.0f;
        int idx = 0;
        for (int p = lane; p < half_dim; p += kWarpSize, ++idx) {
            const float v0 = bf16_to_f32(src[2 * p]);
            const float v1 = bf16_to_f32(src[2 * p + 1]);
            e0[idx] = v0;
            e1[idx] = v1;
            sum_sq = fmaf(v0, v0, sum_sq);
            sum_sq = fmaf(v1, v1, sum_sq);
        }
        float inv_rms = 1.0f;
        if (norm_mode != 0) {
            sum_sq = warp_reduce_sum(sum_sq);
            inv_rms = rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);
        }

        idx = 0;
        for (int p = lane; p < half_dim; p += kWarpSize, ++idx) {
            const float w0 = (norm_mode != 0 && w_ptr != nullptr)
                ? apply_norm_weight(bf16_to_f32(w_ptr[2 * p]), norm_mode)
                : 1.0f;
            const float w1 = (norm_mode != 0 && w_ptr != nullptr)
                ? apply_norm_weight(bf16_to_f32(w_ptr[2 * p + 1]), norm_mode)
                : 1.0f;
            const float x0 = e0[idx] * inv_rms * w0;
            const float x1 = e1[idx] * inv_rms * w1;
            if (do_rope && p < half_rot) {
                const float c = __ldg(cos_s + p);
                const float sv = __ldg(sin_s + p);
                dst[2 * p] = f32_to_bf16(x0 * c - x1 * sv);
                dst[2 * p + 1] = f32_to_bf16(x0 * sv + x1 * c);
            } else {
                dst[2 * p] = f32_to_bf16(x0);
                dst[2 * p + 1] = f32_to_bf16(x1);
            }
        }
    } else {
        float r0[kMaxRegPairs];
        float r1[kMaxRegPairs];
        float tail[kMaxRegPairs * 2];
        float sum_sq = 0.0f;
        int r_idx = 0;
        for (int p = lane; p < half_rot; p += kWarpSize, ++r_idx) {
            const float v0 = bf16_to_f32(src[p]);
            const float v1 = bf16_to_f32(src[p + half_rot]);
            r0[r_idx] = v0;
            r1[r_idx] = v1;
            sum_sq = fmaf(v0, v0, sum_sq);
            sum_sq = fmaf(v1, v1, sum_sq);
        }
        int t_idx = 0;
        for (int c = rotary_dim + lane; c < head_dim; c += kWarpSize, ++t_idx) {
            const float vt = bf16_to_f32(src[c]);
            tail[t_idx] = vt;
            sum_sq = fmaf(vt, vt, sum_sq);
        }
        float inv_rms = 1.0f;
        if (norm_mode != 0) {
            sum_sq = warp_reduce_sum(sum_sq);
            inv_rms = rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);
        }

        r_idx = 0;
        for (int p = lane; p < half_rot; p += kWarpSize, ++r_idx) {
            const float w0 = (norm_mode != 0 && w_ptr != nullptr)
                ? apply_norm_weight(bf16_to_f32(w_ptr[p]), norm_mode)
                : 1.0f;
            const float w1 = (norm_mode != 0 && w_ptr != nullptr)
                ? apply_norm_weight(bf16_to_f32(w_ptr[p + half_rot]), norm_mode)
                : 1.0f;
            const float x0 = r0[r_idx] * inv_rms * w0;
            const float x1 = r1[r_idx] * inv_rms * w1;
            const float c = __ldg(cos_s + p);
            const float sv = __ldg(sin_s + p);
            dst[p] = f32_to_bf16(x0 * c - x1 * sv);
            dst[p + half_rot] = f32_to_bf16(x0 * sv + x1 * c);
        }
        t_idx = 0;
        for (int c = rotary_dim + lane; c < head_dim; c += kWarpSize, ++t_idx) {
            const float wt = (norm_mode != 0 && w_ptr != nullptr)
                ? apply_norm_weight(bf16_to_f32(w_ptr[c]), norm_mode)
                : 1.0f;
            dst[c] = f32_to_bf16(tail[t_idx] * inv_rms * wt);
        }
    }
}

// ============================================================================
// Kernel 1b (`cr-369` INT8): Packed QKV Split + QK-RMSNorm + RoPE + INT8 Quant
// ============================================================================
// Matches `crates/strassen/csrc/attn/quant_prep.cu` layout & scale blocks:
// - Q: [B, H_q, seq_q_pad, D] int8_t (seq_q_pad = ceil_div(S, 128) * 128),
//      q_scale [B * H_q, ceil_div(S, 128) * 8] FP32 (1 scale per 16 rows).
// - K: [B, H_kv, seq_k_pad, D] int8_t (seq_k_pad = ceil_div(S, 64) * 64),
//      k_scale [B * H_kv, ceil_div(S, 64)] FP32 (1 scale per 64 rows), optional `k_mean`.
// - V: optional [B, S, H_kv, D] BF16 contiguous copy.

template <int kHeadDim>
__device__ __forceinline__ void apply_norm_rope_row_warp(
    float vals[kHeadDim / 32],
    const __nv_bfloat16* w_ptr,
    const float* cos_s,
    const float* sin_s,
    float* smem_rot_row,
    int lane,
    int rotary_dim,
    int norm_mode,
    int interleaved,
    float eps) noexcept {
    constexpr int kElems = kHeadDim / 32;  // 2, 4, or 8
    const int c0 = lane * kElems;

    if (norm_mode != 0) {
        float sum_sq = 0.0f;
#pragma unroll
        for (int j = 0; j < kElems; ++j) {
            sum_sq = fmaf(vals[j], vals[j], sum_sq);
        }
        sum_sq = warp_reduce_sum(sum_sq);
        const float inv_rms = rsqrtf(sum_sq / static_cast<float>(kHeadDim) + eps);
        if (w_ptr != nullptr) {
#pragma unroll
            for (int j = 0; j < kElems; ++j) {
                vals[j] = vals[j] * inv_rms * apply_norm_weight(bf16_to_f32(w_ptr[c0 + j]), norm_mode);
            }
        } else {
#pragma unroll
            for (int j = 0; j < kElems; ++j) {
                vals[j] *= inv_rms;
            }
        }
    }

    if (cos_s == nullptr || sin_s == nullptr) {
        return;
    }

    const int half_rot = rotary_dim >> 1;
    if (interleaved != 0) {
        const int p0 = c0 >> 1;
#pragma unroll
        for (int j = 0; j < kElems / 2; ++j) {
            const int p = p0 + j;
            if (p < half_rot) {
                const float c = __ldg(cos_s + p);
                const float sv = __ldg(sin_s + p);
                const float x0 = vals[2 * j];
                const float x1 = vals[2 * j + 1];
                vals[2 * j] = x0 * c - x1 * sv;
                vals[2 * j + 1] = x0 * sv + x1 * c;
            }
        }
    } else if (rotary_dim == kHeadDim) {
        const bool is_second = (lane >= 16);
        const int pair_base = (lane & 15) * kElems;
#pragma unroll
        for (int j = 0; j < kElems; ++j) {
            const float partner = __shfl_xor_sync(0xffffffffu, vals[j], 16);
            const float c = __ldg(cos_s + pair_base + j);
            const float sv = __ldg(sin_s + pair_base + j);
            vals[j] = is_second ? (partner * sv + vals[j] * c) : (vals[j] * c - partner * sv);
        }
    } else {
        // Arbitrary partial SplitHalf RoPE via warp-local shared row (zero inter-warp sync).
#pragma unroll
        for (int j = 0; j < kElems; ++j) {
            smem_rot_row[c0 + j] = vals[j];
        }
        __syncwarp();
#pragma unroll
        for (int j = 0; j < kElems; ++j) {
            const int col = c0 + j;
            if (col < half_rot) {
                const float x0 = smem_rot_row[col];
                const float x1 = smem_rot_row[col + half_rot];
                const float c = __ldg(cos_s + col);
                const float sv = __ldg(sin_s + col);
                vals[j] = x0 * c - x1 * sv;
            } else if (col < rotary_dim) {
                const int p = col - half_rot;
                const float x0 = smem_rot_row[p];
                const float x1 = smem_rot_row[col];
                const float c = __ldg(cos_s + p);
                const float sv = __ldg(sin_s + p);
                vals[j] = x0 * sv + x1 * c;
            }
        }
        __syncwarp();
    }
}

template <int kHeadDim>
struct QuantStageStorage {
    static constexpr int kElems = kHeadDim / 32;  // 2 for D=64, 4 for D=128
    uint32_t words[16][kElems / 2];

    __device__ __forceinline__ void store_row(
        int dr, const float v[kElems], float rounded[kElems]) noexcept {
#pragma unroll
        for (int j = 0; j < kElems / 2; ++j) {
            const uint32_t packed = pack_bf16x2_rn(v[2 * j], v[2 * j + 1]);
            words[dr][j] = packed;
            unpack_bf16x2_u32(packed, rounded[2 * j], rounded[2 * j + 1]);
        }
    }

    __device__ __forceinline__ void store_zero(int dr) noexcept {
#pragma unroll
        for (int j = 0; j < kElems / 2; ++j) {
            words[dr][j] = 0u;
        }
    }

    __device__ __forceinline__ void load_row(int dr, float out[kElems]) const noexcept {
#pragma unroll
        for (int j = 0; j < kElems / 2; ++j) {
            unpack_bf16x2_u32(words[dr][j], out[2 * j], out[2 * j + 1]);
        }
    }
};

template <int kHeadDim>
__global__ void __launch_bounds__(128, 2) fused_qkv_norm_rope_quant_int8_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    const float* __restrict__ k_mean,
    int8_t* __restrict__ q_i8_out,
    float* __restrict__ q_scale_out,
    int8_t* __restrict__ k_i8_out,
    float* __restrict__ k_scale_out,
    __nv_bfloat16* __restrict__ v_out,
    int seq,
    int heads_q,
    int heads_kv,
    int rotary_dim,
    int num_q_cta,
    int num_k_blk,
    int seq_q_pad,
    int seq_k_pad,
    int64_t qkv_seq_stride,
    int norm_mode,
    int interleaved,
    float eps) {
    static_assert(kHeadDim == 64 || kHeadDim == 128 || kHeadDim == 256);
    constexpr int kWarps = 4;
    constexpr int kElems = kHeadDim / 32;  // 2, 4, or 8

    const int blk = static_cast<int>(blockIdx.x);
    const int head_slot = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c0 = lane * kElems;
    const int half_rot = rotary_dim >> 1;
    const bool do_rope = (cos_table != nullptr && sin_table != nullptr);

    __shared__ float s_reduce[kWarps];
    __shared__ float s_rot[kWarps][kHeadDim];
    // For D=256, stage BF16 rows in shared memory (4 * 16 * 256 * 2 = 32 KiB) to avoid spills.
    // For D=64/128, this array is 1 element dummy (0 bytes real cost) and register storage is used.
    __shared__ uint4 s_stage_256[kHeadDim == 256 ? kWarps : 1][kHeadDim == 256 ? 16 : 1]
                                [kHeadDim == 256 ? 32 : 1];

    const int r0 = blk * 64 + warp * 16;

    if (head_slot < heads_q) {
        // ---- Q path: 4 warps x 16 rows = 64 rows per CTA; 1 scale per 16-row warp ----
        const int h_q = head_slot;
        const int64_t bh = static_cast<int64_t>(b) * heads_q + h_q;
        int8_t* q_dst = q_i8_out + bh * static_cast<int64_t>(seq_q_pad) * kHeadDim;

        QuantStageStorage<kHeadDim == 256 ? 64 : kHeadDim> reg_stage;
        float amax = 0.0f;

#pragma unroll
        for (int dr = 0; dr < 16; ++dr) {
            const int row = r0 + dr;
            if (row < seq) {
                const int64_t tok = static_cast<int64_t>(b) * seq + row;
                const __nv_bfloat16* src =
                    qkv + tok * qkv_seq_stride + static_cast<int64_t>(h_q) * kHeadDim + c0;
                float vals[kElems];
                if constexpr (kHeadDim == 64) {
                    const uint32_t raw = load_bf16x2_u32_safe(src);
                    unpack_bf16x2_u32(raw, vals[0], vals[1]);
                } else if constexpr (kHeadDim == 128) {
                    const uint2 raw = load_bf16x4_u2_safe(src);
                    unpack_bf16x4_u2(raw, vals);
                } else {
                    const uint4 raw = load_bf16x8_u4_safe(src);
                    unpack_bf16x8_u4(raw, vals);
                }

                const float* cos_s =
                    do_rope ? (cos_table + static_cast<int64_t>(row) * half_rot) : nullptr;
                const float* sin_s =
                    do_rope ? (sin_table + static_cast<int64_t>(row) * half_rot) : nullptr;
                apply_norm_rope_row_warp<kHeadDim>(
                    vals, q_norm_w, cos_s, sin_s, s_rot[warp], lane, rotary_dim, norm_mode,
                    interleaved, eps);

                float rounded[kElems];
                if constexpr (kHeadDim == 256) {
                    const uint4 packed = pack_bf16x8_u4(vals);
                    s_stage_256[warp][dr][lane] = packed;
                    unpack_bf16x8_u4(packed, rounded);
                } else {
                    reg_stage.store_row(dr, vals, rounded);
                }
#pragma unroll
                for (int j = 0; j < kElems; ++j) {
                    amax = fmaxf(amax, fabsf(rounded[j]));
                }
            } else {
                if constexpr (kHeadDim == 256) {
                    s_stage_256[warp][dr][lane] = make_uint4(0u, 0u, 0u, 0u);
                } else {
                    reg_stage.store_zero(dr);
                }
            }
        }

        amax = warp_reduce_max(amax);
        const float scale = fmaxf(amax / 127.0f, kInt8MinScale);
        const float inv_scale = 1.0f / scale;
        if (lane == 0) {
            q_scale_out[bh * static_cast<int64_t>(num_q_cta * 8) + blk * 4 + warp] = scale;
        }

#pragma unroll
        for (int dr = 0; dr < 16; ++dr) {
            const int row = r0 + dr;
            int8_t* dst = q_dst + static_cast<int64_t>(row) * kHeadDim + c0;
            if (row < seq) {
                float vals[kElems];
                if constexpr (kHeadDim == 256) {
                    unpack_bf16x8_u4(s_stage_256[warp][dr][lane], vals);
                    uint2 q8;
                    q8.x = pack_s8x4(
                        quant_s8(vals[0], inv_scale),
                        quant_s8(vals[1], inv_scale),
                        quant_s8(vals[2], inv_scale),
                        quant_s8(vals[3], inv_scale));
                    q8.y = pack_s8x4(
                        quant_s8(vals[4], inv_scale),
                        quant_s8(vals[5], inv_scale),
                        quant_s8(vals[6], inv_scale),
                        quant_s8(vals[7], inv_scale));
                    *reinterpret_cast<uint2*>(dst) = q8;
                } else if constexpr (kHeadDim == 128) {
                    reg_stage.load_row(dr, vals);
                    *reinterpret_cast<uint32_t*>(dst) = pack_s8x4(
                        quant_s8(vals[0], inv_scale),
                        quant_s8(vals[1], inv_scale),
                        quant_s8(vals[2], inv_scale),
                        quant_s8(vals[3], inv_scale));
                } else {
                    reg_stage.load_row(dr, vals);
                    dst[0] = quant_s8(vals[0], inv_scale);
                    dst[1] = quant_s8(vals[1], inv_scale);
                }
            } else {
                if constexpr (kHeadDim == 256) {
                    *reinterpret_cast<uint2*>(dst) = make_uint2(0u, 0u);
                } else if constexpr (kHeadDim == 128) {
                    *reinterpret_cast<uint32_t*>(dst) = 0u;
                } else {
                    dst[0] = 0;
                    dst[1] = 0;
                }
            }
        }
        return;
    }

    // ---- K + V path: 4 warps x 16 rows = 64 rows per CTA; 1 scale per 64-row K block ----
    if (blk >= num_k_blk) {
        return;
    }
    const int h_kv = head_slot - heads_q;
    const int64_t bh = static_cast<int64_t>(b) * heads_kv + h_kv;
    int8_t* k_dst = k_i8_out + bh * static_cast<int64_t>(seq_k_pad) * kHeadDim;

    float km[kElems];
#pragma unroll
    for (int j = 0; j < kElems; ++j) {
        km[j] = (k_mean != nullptr) ? __ldg(k_mean + bh * kHeadDim + c0 + j) : 0.0f;
    }

    QuantStageStorage<kHeadDim == 256 ? 64 : kHeadDim> reg_stage;
    float amax = 0.0f;

#pragma unroll
    for (int dr = 0; dr < 16; ++dr) {
        const int row = r0 + dr;
        if (row < seq) {
            const int64_t tok = static_cast<int64_t>(b) * seq + row;
            const __nv_bfloat16* tok_ptr = qkv + tok * qkv_seq_stride;
            const __nv_bfloat16* k_src =
                tok_ptr + static_cast<int64_t>(heads_q + h_kv) * kHeadDim + c0;

            float vals[kElems];
            if constexpr (kHeadDim == 64) {
                const uint32_t raw = load_bf16x2_u32_safe(k_src);
                unpack_bf16x2_u32(raw, vals[0], vals[1]);
            } else if constexpr (kHeadDim == 128) {
                const uint2 raw = load_bf16x4_u2_safe(k_src);
                unpack_bf16x4_u2(raw, vals);
            } else {
                const uint4 raw = load_bf16x8_u4_safe(k_src);
                unpack_bf16x8_u4(raw, vals);
            }

            const float* cos_s =
                do_rope ? (cos_table + static_cast<int64_t>(row) * half_rot) : nullptr;
            const float* sin_s =
                do_rope ? (sin_table + static_cast<int64_t>(row) * half_rot) : nullptr;
            apply_norm_rope_row_warp<kHeadDim>(
                vals, k_norm_w, cos_s, sin_s, s_rot[warp], lane, rotary_dim, norm_mode,
                interleaved, eps);

            float rounded[kElems];
            if constexpr (kHeadDim == 256) {
                const uint4 packed = pack_bf16x8_u4(vals);
                s_stage_256[warp][dr][lane] = packed;
                unpack_bf16x8_u4(packed, rounded);
            } else {
                reg_stage.store_row(dr, vals, rounded);
            }
#pragma unroll
            for (int j = 0; j < kElems; ++j) {
                amax = fmaxf(amax, fabsf(rounded[j] - km[j]));
            }

            // Copy V in the same pass while `tok_ptr` is hot.
            if (v_out != nullptr) {
                const __nv_bfloat16* v_src =
                    tok_ptr + static_cast<int64_t>(heads_q + heads_kv + h_kv) * kHeadDim + c0;
                __nv_bfloat16* v_dst =
                    v_out + (tok * static_cast<int64_t>(heads_kv) + h_kv) * kHeadDim + c0;
                if constexpr (kHeadDim == 64) {
                    const uint32_t vr = load_bf16x2_u32_safe(v_src);
                    if ((reinterpret_cast<uintptr_t>(v_dst) & 3u) == 0u) {
                        *reinterpret_cast<uint32_t*>(v_dst) = vr;
                    } else {
                        const auto b2 = *reinterpret_cast<const __nv_bfloat162*>(&vr);
                        v_dst[0] = __low2bfloat16(b2);
                        v_dst[1] = __high2bfloat16(b2);
                    }
                } else if constexpr (kHeadDim == 128) {
                    const uint2 vr = load_bf16x4_u2_safe(v_src);
                    if ((reinterpret_cast<uintptr_t>(v_dst) & 7u) == 0u) {
                        *reinterpret_cast<uint2*>(v_dst) = vr;
                    } else {
                        const auto lo = *reinterpret_cast<const __nv_bfloat162*>(&vr.x);
                        const auto hi = *reinterpret_cast<const __nv_bfloat162*>(&vr.y);
                        v_dst[0] = __low2bfloat16(lo);
                        v_dst[1] = __high2bfloat16(lo);
                        v_dst[2] = __low2bfloat16(hi);
                        v_dst[3] = __high2bfloat16(hi);
                    }
                } else {
                    store_bf16x8_u4_safe(v_dst, load_bf16x8_u4_safe(v_src));
                }
            }
        } else {
            if constexpr (kHeadDim == 256) {
                s_stage_256[warp][dr][lane] = make_uint4(0u, 0u, 0u, 0u);
            } else {
                reg_stage.store_zero(dr);
            }
        }
    }

    const float cta_amax = block_reduce_max<kWarps>(amax, s_reduce);
    const float scale = fmaxf(cta_amax / 127.0f, kInt8MinScale);
    const float inv_scale = 1.0f / scale;
    if (tid == 0) {
        k_scale_out[bh * static_cast<int64_t>(num_k_blk) + blk] = scale;
    }

#pragma unroll
    for (int dr = 0; dr < 16; ++dr) {
        const int row = r0 + dr;
        int8_t* dst = k_dst + static_cast<int64_t>(row) * kHeadDim + c0;
        if (row < seq) {
            float vals[kElems];
            if constexpr (kHeadDim == 256) {
                unpack_bf16x8_u4(s_stage_256[warp][dr][lane], vals);
                uint2 k8;
                k8.x = pack_s8x4(
                    quant_s8(vals[0] - km[0], inv_scale),
                    quant_s8(vals[1] - km[1], inv_scale),
                    quant_s8(vals[2] - km[2], inv_scale),
                    quant_s8(vals[3] - km[3], inv_scale));
                k8.y = pack_s8x4(
                    quant_s8(vals[4] - km[4], inv_scale),
                    quant_s8(vals[5] - km[5], inv_scale),
                    quant_s8(vals[6] - km[6], inv_scale),
                    quant_s8(vals[7] - km[7], inv_scale));
                *reinterpret_cast<uint2*>(dst) = k8;
            } else if constexpr (kHeadDim == 128) {
                reg_stage.load_row(dr, vals);
                *reinterpret_cast<uint32_t*>(dst) = pack_s8x4(
                    quant_s8(vals[0] - km[0], inv_scale),
                    quant_s8(vals[1] - km[1], inv_scale),
                    quant_s8(vals[2] - km[2], inv_scale),
                    quant_s8(vals[3] - km[3], inv_scale));
            } else {
                reg_stage.load_row(dr, vals);
                dst[0] = quant_s8(vals[0] - km[0], inv_scale);
                dst[1] = quant_s8(vals[1] - km[1], inv_scale);
            }
        } else {
            if constexpr (kHeadDim == 256) {
                *reinterpret_cast<uint2*>(dst) = make_uint2(0u, 0u);
            } else if constexpr (kHeadDim == 128) {
                *reinterpret_cast<uint32_t*>(dst) = 0u;
            } else {
                dst[0] = 0;
                dst[1] = 0;
            }
        }
    }
}

// ============================================================================
// Kernel 2 (`cr-370`): Fused Residual + RMSNorm + AdaLN (+ Optional FP8 Quant)
// ============================================================================

[[nodiscard]] __device__ __forceinline__ float eval_gate(float raw, int gate_mode) noexcept {
    return (gate_mode == 1) ? tanhf(raw) : raw;
}

// Tier 1: Multi-row warp kernel (4 warps = 4 rows/CTA, zero __syncthreads()) for small aligned
// `cols <= 256` (`cols % 8 == 0`, 16-byte aligned).
template <bool kEmitFp8>
__global__ void __launch_bounds__(128, 4) fused_residual_rmsnorm_adaln_warp_vec_kernel(
    __nv_bfloat16* updated_res_out,
    __nv_bfloat16* bf16_out,
    uint8_t* __restrict__ fp8_out,
    float* __restrict__ row_scales_out,
    const __nv_bfloat16* residual,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ shift,
    const __nv_bfloat16* __restrict__ scale,
    int64_t rows,
    int cols,
    int64_t rows_per_gate,
    int64_t rows_per_mod,
    int gate_mode,
    int zero_center,
    float eps) {
    constexpr int kWarps = 4;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarps + warp;
    if (row >= rows) {
        return;
    }

    const int vec_cols = cols >> 3;  // <= 32
    const int64_t row_off = row * static_cast<int64_t>(cols);
    const int64_t g_row = rows_per_gate > 0 ? (row / rows_per_gate) : 0;
    const int64_t m_row = rows_per_mod > 0 ? (row / rows_per_mod) : 0;

    const __nv_bfloat16* r_row = residual + row_off;
    const __nv_bfloat16* x_row = x + row_off;
    __nv_bfloat16* upd_row = updated_res_out != nullptr ? (updated_res_out + row_off) : nullptr;
    __nv_bfloat16* out_row = bf16_out != nullptr ? (bf16_out + row_off) : nullptr;
    const __nv_bfloat16* g_ptr = gate != nullptr ? (gate + g_row * static_cast<int64_t>(cols)) : nullptr;
    const __nv_bfloat16* sh_ptr = shift != nullptr ? (shift + m_row * static_cast<int64_t>(cols)) : nullptr;
    const __nv_bfloat16* sc_ptr = scale != nullptr ? (scale + m_row * static_cast<int64_t>(cols)) : nullptr;

    uint4 u_packed = make_uint4(0u, 0u, 0u, 0u);
    float sum_sq = 0.0f;

    if (lane < vec_cols) {
        const int c0 = lane * 8;
        float rv[8], xv[8], gv[8], uv[8];
        unpack_bf16x8_u4(load_bf16x8_u4(r_row + c0), rv);
        unpack_bf16x8_u4(load_bf16x8_u4(x_row + c0), xv);
        if (g_ptr != nullptr) {
            unpack_bf16x8_u4(load_bf16x8_u4(g_ptr + c0), gv);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uv[j] = fmaf(eval_gate(gv[j], gate_mode), xv[j], rv[j]);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uv[j] = rv[j] + xv[j];
            }
        }
        u_packed = pack_bf16x8_u4(uv);
        if (upd_row != nullptr) {
            store_bf16x8_u4(upd_row + c0, u_packed);
        }
        // Accumulate sum_sq from BF16-rounded updated residual for exact unfused parity.
        unpack_bf16x8_u4(u_packed, uv);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            sum_sq = fmaf(uv[j], uv[j], sum_sq);
        }
    }

    sum_sq = warp_reduce_sum(sum_sq);
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(cols) + eps);

    float amax = 0.0f;
    uint4 y_packed = make_uint4(0u, 0u, 0u, 0u);
    if (lane < vec_cols) {
        const int c0 = lane * 8;
        float uv[8], wv[8], scv[8], shv[8], yv[8];
        unpack_bf16x8_u4(u_packed, uv);
        if (weight != nullptr) {
            unpack_bf16x8_u4(load_bf16x8_u4(weight + c0), wv);
        }
        if (sc_ptr != nullptr) {
            unpack_bf16x8_u4(load_bf16x8_u4(sc_ptr + c0), scv);
        }
        if (sh_ptr != nullptr) {
            unpack_bf16x8_u4(load_bf16x8_u4(sh_ptr + c0), shv);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float w = (weight != nullptr) ? (zero_center != 0 ? (1.0f + wv[j]) : wv[j]) : 1.0f;
            const float norm = uv[j] * inv_rms * w;
            const float sc = (sc_ptr != nullptr) ? (1.0f + scv[j]) : 1.0f;
            const float sh = (sh_ptr != nullptr) ? shv[j] : 0.0f;
            yv[j] = fmaf(norm, sc, sh);
        }
        y_packed = pack_bf16x8_u4(yv);
        if (out_row != nullptr) {
            store_bf16x8_u4(out_row + c0, y_packed);
        }
        if constexpr (kEmitFp8) {
            unpack_bf16x8_u4(y_packed, yv);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                amax = fmaxf(amax, fabsf(yv[j]));
            }
        }
    }

    if constexpr (kEmitFp8) {
        amax = warp_reduce_max(amax);
        const float row_scale = fmaxf(amax / kFp8E4m3Max, kFp8MinScale);
        const float inv_scale = (amax > 0.0f) ? (kFp8E4m3Max / amax) : 0.0f;
        if (lane == 0) {
            row_scales_out[row] = row_scale;
        }
        if (lane < vec_cols) {
            float yv[8];
            unpack_bf16x8_u4(y_packed, yv);
            *reinterpret_cast<uint2*>(fp8_out + row_off + lane * 8) =
                float8_to_fp8_e4m3fn_x8(yv, inv_scale);
        }
    }
}

// Tier 2: Single-pass vectorized block kernel (256 threads/row, 128-bit uint4 loads/stores).
// Keeps BF16-packed `uint4 u_buf[kMaxVec]` in registers (8 regs for cols<=4096, 16 regs for cols<=8192)
// so HBM is read ONCE with zero register spills!
template <int kMaxVec, bool kEmitFp8>
__global__ void __launch_bounds__(256, 2) fused_residual_rmsnorm_adaln_block_vec_kernel(
    __nv_bfloat16* updated_res_out,
    __nv_bfloat16* bf16_out,
    uint8_t* __restrict__ fp8_out,
    float* __restrict__ row_scales_out,
    const __nv_bfloat16* residual,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ shift,
    const __nv_bfloat16* __restrict__ scale,
    int64_t rows,
    int cols,
    int64_t rows_per_gate,
    int64_t rows_per_mod,
    int gate_mode,
    int zero_center,
    float eps) {
    constexpr int kThreads = 256;
    constexpr int kWarps = kThreads / kWarpSize;
    __shared__ float smem[kWarps];

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int vec_cols = cols >> 3;
    const int64_t row_off = row * static_cast<int64_t>(cols);
    const int64_t g_row = rows_per_gate > 0 ? (row / rows_per_gate) : 0;
    const int64_t m_row = rows_per_mod > 0 ? (row / rows_per_mod) : 0;

    const __nv_bfloat16* r_row = residual + row_off;
    const __nv_bfloat16* x_row = x + row_off;
    __nv_bfloat16* upd_row = updated_res_out != nullptr ? (updated_res_out + row_off) : nullptr;
    __nv_bfloat16* out_row = bf16_out != nullptr ? (bf16_out + row_off) : nullptr;
    const __nv_bfloat16* g_ptr = gate != nullptr ? (gate + g_row * static_cast<int64_t>(cols)) : nullptr;
    const __nv_bfloat16* sh_ptr = shift != nullptr ? (shift + m_row * static_cast<int64_t>(cols)) : nullptr;
    const __nv_bfloat16* sc_ptr = scale != nullptr ? (scale + m_row * static_cast<int64_t>(cols)) : nullptr;

    uint4 buf[kMaxVec];
    float sum_sq = 0.0f;

#pragma unroll
    for (int i = 0; i < kMaxVec; ++i) {
        const int vc = tid + i * kThreads;
        if (vc < vec_cols) {
            const int c0 = vc * 8;
            float rv[8], xv[8], gv[8], uv[8];
            unpack_bf16x8_u4(load_bf16x8_u4(r_row + c0), rv);
            unpack_bf16x8_u4(load_bf16x8_u4(x_row + c0), xv);
            if (g_ptr != nullptr) {
                unpack_bf16x8_u4(load_bf16x8_u4(g_ptr + c0), gv);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uv[j] = fmaf(eval_gate(gv[j], gate_mode), xv[j], rv[j]);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uv[j] = rv[j] + xv[j];
                }
            }
            const uint4 packed = pack_bf16x8_u4(uv);
            buf[i] = packed;
            if (upd_row != nullptr) {
                store_bf16x8_u4(upd_row + c0, packed);
            }
            unpack_bf16x8_u4(packed, uv);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                sum_sq = fmaf(uv[j], uv[j], sum_sq);
            }
        }
    }

    const float total_sq = block_reduce_sum<kWarps>(sum_sq, smem);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(cols) + eps);

    float amax = 0.0f;

#pragma unroll
    for (int i = 0; i < kMaxVec; ++i) {
        const int vc = tid + i * kThreads;
        if (vc < vec_cols) {
            const int c0 = vc * 8;
            float uv[8], wv[8], scv[8], shv[8], yv[8];
            unpack_bf16x8_u4(buf[i], uv);
            if (weight != nullptr) {
                unpack_bf16x8_u4(load_bf16x8_u4(weight + c0), wv);
            }
            if (sc_ptr != nullptr) {
                unpack_bf16x8_u4(load_bf16x8_u4(sc_ptr + c0), scv);
            }
            if (sh_ptr != nullptr) {
                unpack_bf16x8_u4(load_bf16x8_u4(sh_ptr + c0), shv);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float w =
                    (weight != nullptr) ? (zero_center != 0 ? (1.0f + wv[j]) : wv[j]) : 1.0f;
                const float norm = uv[j] * inv_rms * w;
                const float sc = (sc_ptr != nullptr) ? (1.0f + scv[j]) : 1.0f;
                const float sh = (sh_ptr != nullptr) ? shv[j] : 0.0f;
                yv[j] = fmaf(norm, sc, sh);
            }
            const uint4 y_packed = pack_bf16x8_u4(yv);
            if (out_row != nullptr) {
                store_bf16x8_u4(out_row + c0, y_packed);
            }
            if constexpr (kEmitFp8) {
                buf[i] = y_packed;
                unpack_bf16x8_u4(y_packed, yv);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    amax = fmaxf(amax, fabsf(yv[j]));
                }
            }
        }
    }

    if constexpr (kEmitFp8) {
        const float row_amax = block_reduce_max<kWarps>(amax, smem);
        const float row_scale = fmaxf(row_amax / kFp8E4m3Max, kFp8MinScale);
        const float inv_scale = (row_amax > 0.0f) ? (kFp8E4m3Max / row_amax) : 0.0f;
        if (tid == 0) {
            row_scales_out[row] = row_scale;
        }
#pragma unroll
        for (int i = 0; i < kMaxVec; ++i) {
            const int vc = tid + i * kThreads;
            if (vc < vec_cols) {
                float yv[8];
                unpack_bf16x8_u4(buf[i], yv);
                *reinterpret_cast<uint2*>(fp8_out + row_off + vc * 8) =
                    float8_to_fp8_e4m3fn_x8(yv, inv_scale);
            }
        }
    }
}

[[nodiscard]] __device__ __forceinline__ float read_updated_res_scalar(
    const __nv_bfloat16* upd_row,
    const __nv_bfloat16* r_row,
    const __nv_bfloat16* x_row,
    const __nv_bfloat16* g_ptr,
    int c,
    int gate_mode) noexcept {
    if (upd_row != nullptr) {
        return bf16_to_f32(upd_row[c]);
    }
    const float rv = bf16_to_f32(r_row[c]);
    const float xv = bf16_to_f32(x_row[c]);
    const float gv = g_ptr != nullptr ? eval_gate(bf16_to_f32(g_ptr[c]), gate_mode) : 1.0f;
    return bf16_to_f32(f32_to_bf16(fmaf(gv, xv, rv)));
}

[[nodiscard]] __device__ __forceinline__ __nv_bfloat16 eval_adaln_rmsnorm_scalar(
    const __nv_bfloat16* upd_row,
    const __nv_bfloat16* r_row,
    const __nv_bfloat16* x_row,
    const __nv_bfloat16* g_ptr,
    const __nv_bfloat16* weight,
    const __nv_bfloat16* sc_ptr,
    const __nv_bfloat16* sh_ptr,
    int c,
    int gate_mode,
    int zero_center,
    float inv_rms) noexcept {
    const float u = read_updated_res_scalar(upd_row, r_row, x_row, g_ptr, c, gate_mode);
    const float w = (weight != nullptr)
        ? (zero_center != 0 ? (1.0f + bf16_to_f32(weight[c])) : bf16_to_f32(weight[c]))
        : 1.0f;
    const float norm = u * inv_rms * w;
    const float sc = (sc_ptr != nullptr) ? (1.0f + bf16_to_f32(sc_ptr[c])) : 1.0f;
    const float sh = (sh_ptr != nullptr) ? bf16_to_f32(sh_ptr[c]) : 0.0f;
    return f32_to_bf16(fmaf(norm, sc, sh));
}

// Tier 3: General scalar fallback kernel for arbitrary `cols` (ragged non-multiple-of-8, `cols > 8192`,
// or unaligned pointers). Preserves exact IEEE-754 math and 0 register spills.
template <bool kEmitFp8>
__global__ void __launch_bounds__(256, 2) fused_residual_rmsnorm_adaln_general_kernel(
    __nv_bfloat16* updated_res_out,
    __nv_bfloat16* bf16_out,
    uint8_t* __restrict__ fp8_out,
    float* __restrict__ row_scales_out,
    const __nv_bfloat16* residual,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ shift,
    const __nv_bfloat16* __restrict__ scale,
    int64_t rows,
    int cols,
    int64_t rows_per_gate,
    int64_t rows_per_mod,
    int gate_mode,
    int zero_center,
    float eps) {
    constexpr int kThreads = 256;
    constexpr int kWarps = kThreads / kWarpSize;
    __shared__ float smem[kWarps];

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int64_t row_off = row * static_cast<int64_t>(cols);
    const int64_t g_row = rows_per_gate > 0 ? (row / rows_per_gate) : 0;
    const int64_t m_row = rows_per_mod > 0 ? (row / rows_per_mod) : 0;

    const __nv_bfloat16* r_row = residual + row_off;
    const __nv_bfloat16* x_row = x + row_off;
    __nv_bfloat16* upd_row = updated_res_out != nullptr ? (updated_res_out + row_off) : nullptr;
    __nv_bfloat16* out_row = bf16_out != nullptr ? (bf16_out + row_off) : nullptr;
    const __nv_bfloat16* g_ptr = gate != nullptr ? (gate + g_row * static_cast<int64_t>(cols)) : nullptr;
    const __nv_bfloat16* sh_ptr = shift != nullptr ? (shift + m_row * static_cast<int64_t>(cols)) : nullptr;
    const __nv_bfloat16* sc_ptr = scale != nullptr ? (scale + m_row * static_cast<int64_t>(cols)) : nullptr;

    // Pass 1: update residual + accumulate exact FP32 sum of squares.
    float sum_sq = 0.0f;
    for (int c = tid; c < cols; c += kThreads) {
        const float rv = bf16_to_f32(r_row[c]);
        const float xv = bf16_to_f32(x_row[c]);
        const float gv = g_ptr != nullptr ? eval_gate(bf16_to_f32(g_ptr[c]), gate_mode) : 1.0f;
        const __nv_bfloat16 u_bf = f32_to_bf16(fmaf(gv, xv, rv));
        if (upd_row != nullptr) {
            upd_row[c] = u_bf;
        }
        const float u = bf16_to_f32(u_bf);
        sum_sq = fmaf(u, u, sum_sq);
    }
    const float inv_rms = rsqrtf(block_reduce_sum<kWarps>(sum_sq, smem) / static_cast<float>(cols) + eps);

    if constexpr (!kEmitFp8) {
        for (int c = tid; c < cols; c += kThreads) {
            out_row[c] = eval_adaln_rmsnorm_scalar(
                upd_row, r_row, x_row, g_ptr, weight, sc_ptr, sh_ptr, c, gate_mode, zero_center,
                inv_rms);
        }
    } else {
        float amax = 0.0f;
        for (int c = tid; c < cols; c += kThreads) {
            const __nv_bfloat16 y_bf = eval_adaln_rmsnorm_scalar(
                upd_row, r_row, x_row, g_ptr, weight, sc_ptr, sh_ptr, c, gate_mode, zero_center,
                inv_rms);
            if (out_row != nullptr) {
                out_row[c] = y_bf;
            }
            amax = fmaxf(amax, fabsf(bf16_to_f32(y_bf)));
        }
        const float row_amax = block_reduce_max<kWarps>(amax, smem);
        const float row_scale = fmaxf(row_amax / kFp8E4m3Max, kFp8MinScale);
        const float inv_scale = (row_amax > 0.0f) ? (kFp8E4m3Max / row_amax) : 0.0f;
        if (tid == 0) {
            row_scales_out[row] = row_scale;
        }
        for (int c = tid; c < cols; c += kThreads) {
            const float yv = (out_row != nullptr)
                ? bf16_to_f32(out_row[c])
                : bf16_to_f32(eval_adaln_rmsnorm_scalar(
                      upd_row, r_row, x_row, g_ptr, weight, sc_ptr, sh_ptr, c, gate_mode,
                      zero_center, inv_rms));
            fp8_out[row_off + c] = float_to_fp8_e4m3fn(yv * inv_scale);
        }
    }
}

[[nodiscard]] inline bool is_aligned_16(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

[[nodiscard]] inline bool is_aligned_8(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 7u) == 0u;
}

template <bool kEmitFp8>
int launch_fused_residual_rmsnorm_adaln(
    void* updated_res_out,
    void* bf16_out,
    void* fp8_out,
    float* row_scales_out,
    const void* residual,
    const void* x,
    const void* gate,
    const void* weight,
    const void* shift,
    const void* scale,
    int64_t rows,
    int cols,
    int64_t rows_per_gate,
    int64_t rows_per_mod,
    int gate_mode,
    int zero_center,
    float eps,
    cudaStream_t stream) {
    if (rows < 0 || cols < 0 || rows_per_gate < 0 || rows_per_mod < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (rows == 0 || cols == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (residual == nullptr || x == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if constexpr (!kEmitFp8) {
        if (bf16_out == nullptr) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
    } else {
        if (fp8_out == nullptr || row_scales_out == nullptr) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
    }
    if (gate_mode != 0 && gate_mode != 1) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const bool vec_ok =
        ((cols & 7) == 0) &&
        is_aligned_16(residual) &&
        is_aligned_16(x) &&
        is_aligned_16(updated_res_out) &&
        is_aligned_16(bf16_out) &&
        is_aligned_16(gate) &&
        is_aligned_16(weight) &&
        is_aligned_16(shift) &&
        is_aligned_16(scale) &&
        (!kEmitFp8 || is_aligned_8(fp8_out));

    auto* upd_bf = static_cast<__nv_bfloat16*>(updated_res_out);
    auto* out_bf = static_cast<__nv_bfloat16*>(bf16_out);
    auto* out_fp8 = static_cast<uint8_t*>(fp8_out);
    const auto* res_bf = static_cast<const __nv_bfloat16*>(residual);
    const auto* x_bf = static_cast<const __nv_bfloat16*>(x);
    const auto* g_bf = static_cast<const __nv_bfloat16*>(gate);
    const auto* w_bf = static_cast<const __nv_bfloat16*>(weight);
    const auto* sh_bf = static_cast<const __nv_bfloat16*>(shift);
    const auto* sc_bf = static_cast<const __nv_bfloat16*>(scale);

    if (vec_ok && cols <= 256) {
        constexpr int kWarps = 4;
        const unsigned int blocks = static_cast<unsigned int>((rows + kWarps - 1) / kWarps);
        fused_residual_rmsnorm_adaln_warp_vec_kernel<kEmitFp8><<<blocks, kWarps * 32, 0, stream>>>(
            upd_bf, out_bf, out_fp8, row_scales_out, res_bf, x_bf, g_bf, w_bf, sh_bf, sc_bf,
            rows, cols, rows_per_gate, rows_per_mod, gate_mode, zero_center, eps);
    } else if (vec_ok && cols <= 4096) {
        fused_residual_rmsnorm_adaln_block_vec_kernel<2, kEmitFp8>
            <<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
                upd_bf, out_bf, out_fp8, row_scales_out, res_bf, x_bf, g_bf, w_bf, sh_bf, sc_bf,
                rows, cols, rows_per_gate, rows_per_mod, gate_mode, zero_center, eps);
    } else if (vec_ok && cols <= 8192) {
        fused_residual_rmsnorm_adaln_block_vec_kernel<4, kEmitFp8>
            <<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
                upd_bf, out_bf, out_fp8, row_scales_out, res_bf, x_bf, g_bf, w_bf, sh_bf, sc_bf,
                rows, cols, rows_per_gate, rows_per_mod, gate_mode, zero_center, eps);
    } else {
        fused_residual_rmsnorm_adaln_general_kernel<kEmitFp8>
            <<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
                upd_bf, out_bf, out_fp8, row_scales_out, res_bf, x_bf, g_bf, w_bf, sh_bf, sc_bf,
                rows, cols, rows_per_gate, rows_per_mod, gate_mode, zero_center, eps);
    }
    return static_cast<int>(cudaGetLastError());
}

}  // namespace
}  // namespace strassen_fused_blocks

extern "C" {

STRASSEN_EXPORT int strassen_fused_blocks_workspace_bytes(
    int op_kind,
    int batch,
    int seq,
    int heads_q,
    int heads_kv,
    int head_dim,
    int cols,
    size_t* out_bytes) {
    (void)op_kind;
    (void)batch;
    (void)seq;
    (void)heads_q;
    (void)heads_kv;
    (void)head_dim;
    (void)cols;
    if (out_bytes == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    *out_bytes = 0;
    return static_cast<int>(cudaSuccess);
}

STRASSEN_EXPORT int strassen_fused_qkv_norm_rope_bf16(
    const void* qkv,
    const void* q_norm_w,
    const void* k_norm_w,
    const float* cos_table,
    const float* sin_table,
    void* q_out,
    void* k_out,
    void* v_out,
    int batch,
    int seq,
    int heads_q,
    int heads_kv,
    int head_dim,
    int rotary_dim,
    int64_t qkv_seq_stride,
    int norm_mode,
    int interleaved,
    float eps,
    cudaStream_t stream) {
    if (batch <= 0 || seq <= 0 || heads_q <= 0 || heads_kv <= 0 || head_dim <= 0 ||
        (head_dim & 1) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (head_dim > 256) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    if (qkv == nullptr || q_out == nullptr || k_out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if ((cos_table == nullptr) != (sin_table == nullptr)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (norm_mode < 0 || norm_mode > 2) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const int eff_rot = (rotary_dim <= 0 || rotary_dim > head_dim) ? head_dim : rotary_dim;
    if ((eff_rot & 1) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const int h_total = heads_q + 2 * heads_kv;
    const int64_t min_stride = static_cast<int64_t>(h_total) * head_dim;
    const int64_t eff_stride = qkv_seq_stride > 0 ? qkv_seq_stride : min_stride;
    if (eff_stride < min_stride) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const int64_t total_tokens = static_cast<int64_t>(batch) * seq;
    const bool aligned_16 =
        strassen_fused_blocks::is_aligned_16(qkv) &&
        strassen_fused_blocks::is_aligned_16(q_out) &&
        strassen_fused_blocks::is_aligned_16(k_out) &&
        strassen_fused_blocks::is_aligned_16(v_out) &&
        strassen_fused_blocks::is_aligned_16(q_norm_w) &&
        strassen_fused_blocks::is_aligned_16(k_norm_w) &&
        ((eff_stride & 7) == 0);
    const bool vec_rope_ok =
        (cos_table == nullptr) || (interleaved != 0) || (eff_rot == head_dim) ||
        (eff_rot == (head_dim >> 1));

    const auto* qkv_bf = static_cast<const __nv_bfloat16*>(qkv);
    const auto* qw_bf = static_cast<const __nv_bfloat16*>(q_norm_w);
    const auto* kw_bf = static_cast<const __nv_bfloat16*>(k_norm_w);
    auto* q_bf = static_cast<__nv_bfloat16*>(q_out);
    auto* k_bf = static_cast<__nv_bfloat16*>(k_out);
    auto* v_bf = static_cast<__nv_bfloat16*>(v_out);

    if (aligned_16 && vec_rope_ok && (head_dim == 64 || head_dim == 128 || head_dim == 256)) {
        if (head_dim == 64) {
            constexpr int kHeadsPerCta = 16;
            const dim3 grid(
                static_cast<unsigned int>(total_tokens),
                static_cast<unsigned int>(strassen_fused_blocks::ceil_div(h_total, kHeadsPerCta)),
                1u);
            strassen_fused_blocks::fused_qkv_norm_rope_bf16_vec_kernel<64><<<grid, 128, 0, stream>>>(
                qkv_bf, qw_bf, kw_bf, cos_table, sin_table, q_bf, k_bf, v_bf,
                batch, seq, heads_q, heads_kv, eff_rot, eff_stride, norm_mode, interleaved, eps);
        } else if (head_dim == 128) {
            constexpr int kHeadsPerCta = 8;
            const dim3 grid(
                static_cast<unsigned int>(total_tokens),
                static_cast<unsigned int>(strassen_fused_blocks::ceil_div(h_total, kHeadsPerCta)),
                1u);
            strassen_fused_blocks::fused_qkv_norm_rope_bf16_vec_kernel<128>
                <<<grid, 128, 0, stream>>>(
                    qkv_bf, qw_bf, kw_bf, cos_table, sin_table, q_bf, k_bf, v_bf,
                    batch, seq, heads_q, heads_kv, eff_rot, eff_stride, norm_mode, interleaved, eps);
        } else {
            constexpr int kHeadsPerCta = 4;
            const dim3 grid(
                static_cast<unsigned int>(total_tokens),
                static_cast<unsigned int>(strassen_fused_blocks::ceil_div(h_total, kHeadsPerCta)),
                1u);
            strassen_fused_blocks::fused_qkv_norm_rope_bf16_vec_kernel<256>
                <<<grid, 128, 0, stream>>>(
                    qkv_bf, qw_bf, kw_bf, cos_table, sin_table, q_bf, k_bf, v_bf,
                    batch, seq, heads_q, heads_kv, eff_rot, eff_stride, norm_mode, interleaved, eps);
        }
        return static_cast<int>(cudaGetLastError());
    }

    constexpr int kWarpsPerCta = 4;
    const dim3 grid(
        static_cast<unsigned int>(total_tokens),
        static_cast<unsigned int>(strassen_fused_blocks::ceil_div(h_total, kWarpsPerCta)),
        1u);
    strassen_fused_blocks::fused_qkv_norm_rope_bf16_general_kernel<<<grid, 128, 0, stream>>>(
        qkv_bf, qw_bf, kw_bf, cos_table, sin_table, q_bf, k_bf, v_bf,
        batch, seq, heads_q, heads_kv, head_dim, eff_rot, eff_stride, norm_mode, interleaved, eps);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_fused_qkv_norm_rope_quant_int8(
    const void* qkv,
    const void* q_norm_w,
    const void* k_norm_w,
    const float* cos_table,
    const float* sin_table,
    const float* k_mean,
    int8_t* q_i8_out,
    float* q_scale_out,
    int8_t* k_i8_out,
    float* k_scale_out,
    void* v_out,
    int batch,
    int seq,
    int heads_q,
    int heads_kv,
    int head_dim,
    int rotary_dim,
    int64_t qkv_seq_stride,
    int norm_mode,
    int interleaved,
    float eps,
    cudaStream_t stream) {
    if (batch <= 0 || seq <= 0 || heads_q <= 0 || heads_kv <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (head_dim != 64 && head_dim != 128 && head_dim != 256) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    if (qkv == nullptr || q_i8_out == nullptr || q_scale_out == nullptr ||
        k_i8_out == nullptr || k_scale_out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if ((cos_table == nullptr) != (sin_table == nullptr)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (norm_mode < 0 || norm_mode > 2) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const int eff_rot = (rotary_dim <= 0 || rotary_dim > head_dim) ? head_dim : rotary_dim;
    if ((eff_rot & 1) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const int64_t min_stride = static_cast<int64_t>(heads_q + 2 * heads_kv) * head_dim;
    const int64_t eff_stride = qkv_seq_stride > 0 ? qkv_seq_stride : min_stride;
    if (eff_stride < min_stride) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const int num_q_cta = strassen_fused_blocks::ceil_div(seq, 128);
    const int num_k_blk = strassen_fused_blocks::ceil_div(seq, 64);
    const int seq_q_pad = num_q_cta * 128;
    const int seq_k_pad = num_k_blk * 64;

    const dim3 grid(
        static_cast<unsigned int>(num_q_cta * 2),
        static_cast<unsigned int>(heads_q + heads_kv),
        static_cast<unsigned int>(batch));

    const auto* qkv_bf = static_cast<const __nv_bfloat16*>(qkv);
    const auto* qw_bf = static_cast<const __nv_bfloat16*>(q_norm_w);
    const auto* kw_bf = static_cast<const __nv_bfloat16*>(k_norm_w);
    auto* v_bf = static_cast<__nv_bfloat16*>(v_out);

    if (head_dim == 64) {
        strassen_fused_blocks::fused_qkv_norm_rope_quant_int8_kernel<64><<<grid, 128, 0, stream>>>(
            qkv_bf, qw_bf, kw_bf, cos_table, sin_table, k_mean,
            q_i8_out, q_scale_out, k_i8_out, k_scale_out, v_bf,
            seq, heads_q, heads_kv, eff_rot, num_q_cta, num_k_blk, seq_q_pad, seq_k_pad,
            eff_stride, norm_mode, interleaved, eps);
    } else if (head_dim == 128) {
        strassen_fused_blocks::fused_qkv_norm_rope_quant_int8_kernel<128><<<grid, 128, 0, stream>>>(
            qkv_bf, qw_bf, kw_bf, cos_table, sin_table, k_mean,
            q_i8_out, q_scale_out, k_i8_out, k_scale_out, v_bf,
            seq, heads_q, heads_kv, eff_rot, num_q_cta, num_k_blk, seq_q_pad, seq_k_pad,
            eff_stride, norm_mode, interleaved, eps);
    } else {
        strassen_fused_blocks::fused_qkv_norm_rope_quant_int8_kernel<256><<<grid, 128, 0, stream>>>(
            qkv_bf, qw_bf, kw_bf, cos_table, sin_table, k_mean,
            q_i8_out, q_scale_out, k_i8_out, k_scale_out, v_bf,
            seq, heads_q, heads_kv, eff_rot, num_q_cta, num_k_blk, seq_q_pad, seq_k_pad,
            eff_stride, norm_mode, interleaved, eps);
    }
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_fused_residual_rmsnorm_adaln_bf16(
    void* updated_res_out,
    void* out,
    const void* residual,
    const void* x,
    const void* gate,
    const void* weight,
    const void* shift,
    const void* scale,
    int64_t rows,
    int cols,
    int64_t rows_per_gate,
    int64_t rows_per_mod,
    int gate_mode,
    int zero_center,
    float eps,
    cudaStream_t stream) {
    return strassen_fused_blocks::launch_fused_residual_rmsnorm_adaln<false>(
        updated_res_out, out, nullptr, nullptr, residual, x, gate, weight, shift, scale,
        rows, cols, rows_per_gate, rows_per_mod, gate_mode, zero_center, eps, stream);
}

STRASSEN_EXPORT int strassen_fused_residual_rmsnorm_adaln_fp8(
    void* updated_res_out,
    void* fp8_out,
    float* row_scales_out,
    void* bf16_out_opt,
    const void* residual,
    const void* x,
    const void* gate,
    const void* weight,
    const void* shift,
    const void* scale,
    int64_t rows,
    int cols,
    int64_t rows_per_gate,
    int64_t rows_per_mod,
    int gate_mode,
    int zero_center,
    float eps,
    cudaStream_t stream) {
    return strassen_fused_blocks::launch_fused_residual_rmsnorm_adaln<true>(
        updated_res_out, bf16_out_opt, fp8_out, row_scales_out, residual, x, gate, weight, shift,
        scale, rows, cols, rows_per_gate, rows_per_mod, gate_mode, zero_center, eps, stream);
}

}  // extern "C"
