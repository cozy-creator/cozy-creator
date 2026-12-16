// SPDX-License-Identifier: Apache-2.0
// Shared primitives, XOR swizzle math, PTX cp.async/ldmatrix/MMA wrappers, Hadamard-128,
// and deterministic CUDA-Graph-safe workspace layout for `crates/strassen/csrc/attn/`.
//
// Precision & Safety Policy:
// - Compiled WITHOUT `--use_fast_math` so Sol exact FP32 threshold statistics (`mu + tau * sigma`),
//   deterministic int64 K-mean (`SUM_ONE = 2^20`), online-softmax LSE merges, and device-side
//   ragged tail lengths (`min(64, N - 64*j)`) stay exact IEEE-754.
// - V-scales for INT8 PV are ALWAYS computed from the current call with a 1.1x safety factor.
// - INT8 MMA instructions are guarded against `__CUDA_ARCH__ == 1030` (B300 lacks INT8 Tensor Cores).

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace strassen_attn {

constexpr int kWarpSize = 32;
constexpr int kWarps = 8;                    // 8 warps = 256 threads/CTA
constexpr int kThreads = kWarps * kWarpSize; // 256
constexpr int kCtaQ = 128;                   // 8 warps x 16 query rows/warp
constexpr int kCtaK = 64;                    // 64 keys per KV tile (Class A / Class B)
constexpr int kCtaKBlackwell = 128;          // 128 keys per KV tile (Class C tcgen05)
constexpr int kSolBlockQ = 64;               // 64-token Sol query routing block
constexpr int kSolBlockK = 64;               // 64-token Sol key routing block
constexpr int kSolSuperTileQ = 256;          // 4 x 64-token Sol super-tile Q (Class C)
constexpr int kSolSuperTileK = 128;          // 2 x 64-token Sol super-tile K (Class C)
constexpr int kHeadDim = 128;                // Head dimension D = 128
constexpr int kKMeanChunkRows = 1024;
constexpr int kVChunkRows = 512;
constexpr int kFp8AmaxChunkRows = 256;
constexpr int kSolRouteMaxCachedBlocks = 4096;  // Up to 262,144 tokens in 32 KiB smem

constexpr float kSumOne = 1048576.0f;         // 2^20 fixed-point unit for deterministic int64 K-mean
constexpr float kVScaleSafety = 1.1f;         // Always current-call V-scales x 1.1
constexpr float kFp8E4m3Max = 440.0f;         // Conservative E4M3fn amax divisor
constexpr float kLog2E = 1.4426950408889634074f;
constexpr float kLn2 = 0.69314718055994530942f;
constexpr float kMinScale = 1e-8f;

__host__ __device__ __forceinline__ size_t align_up_256(size_t n) {
    return (n + 255u) & ~static_cast<size_t>(255u);
}

__host__ __device__ __forceinline__ int ceil_div(int a, int b) {
    return (a + b - 1) / b;
}

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float v) {
    return __float2bfloat16_rn(v);
}

__device__ __forceinline__ void load_bf16x4(const __nv_bfloat16* p, float out[4]) {
    if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u) {
        const uint2 raw = *reinterpret_cast<const uint2*>(p);
        const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
        const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
        const float2 f0 = __bfloat1622float2(lo);
        const float2 f1 = __bfloat1622float2(hi);
        out[0] = f0.x;
        out[1] = f0.y;
        out[2] = f1.x;
        out[3] = f1.y;
    } else {
        out[0] = __bfloat162float(p[0]);
        out[1] = __bfloat162float(p[1]);
        out[2] = __bfloat162float(p[2]);
        out[3] = __bfloat162float(p[3]);
    }
}

__device__ __forceinline__ uint2 load_bf16x4_u2(const __nv_bfloat16* p) {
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

__device__ __forceinline__ void unpack_bf16x4_u2(uint2 raw, float out[4]) {
    const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    const float2 f0 = __bfloat1622float2(lo);
    const float2 f1 = __bfloat1622float2(hi);
    out[0] = f0.x;
    out[1] = f0.y;
    out[2] = f1.x;
    out[3] = f1.y;
}

__device__ __forceinline__ void store_bf16x4(__nv_bfloat16* p, const float v[4]) {
    if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u) {
        const __nv_bfloat162 lo = __floats2bfloat162_rn(v[0], v[1]);
        const __nv_bfloat162 hi = __floats2bfloat162_rn(v[2], v[3]);
        uint2 raw;
        raw.x = *reinterpret_cast<const uint32_t*>(&lo);
        raw.y = *reinterpret_cast<const uint32_t*>(&hi);
        *reinterpret_cast<uint2*>(p) = raw;
    } else {
        p[0] = __float2bfloat16_rn(v[0]);
        p[1] = __float2bfloat16_rn(v[1]);
        p[2] = __float2bfloat16_rn(v[2]);
        p[3] = __float2bfloat16_rn(v[3]);
    }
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

__device__ __forceinline__ float block_reduce_max_8w(float val, float* smem8) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    val = warp_reduce_max(val);
    if (lane == 0) {
        smem8[warp] = val;
    }
    __syncthreads();
    float m = smem8[0];
#pragma unroll
    for (int w = 1; w < kWarps; ++w) {
        m = fmaxf(m, smem8[w]);
    }
    __syncthreads();
    return m;
}

__device__ __forceinline__ int8_t quant_s8(float x, float inv_scale) {
    int q = __float2int_rn(x * inv_scale);
    q = max(-127, min(127, q));
    return static_cast<int8_t>(q);
}

__device__ __forceinline__ uint8_t quant_u8(float x) {
    int q = __float2int_rn(x);
    q = max(0, min(255, q));
    return static_cast<uint8_t>(q);
}

__device__ __forceinline__ uint32_t pack_s8x4(int8_t a, int8_t b, int8_t c, int8_t d) {
    return (static_cast<uint32_t>(static_cast<uint8_t>(a))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
}

__device__ __forceinline__ uint32_t pack_u8x4(uint8_t a, uint8_t b, uint8_t c, uint8_t d) {
    return static_cast<uint32_t>(a) |
           (static_cast<uint32_t>(b) << 8) |
           (static_cast<uint32_t>(c) << 16) |
           (static_cast<uint32_t>(d) << 24);
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ float fast_exp2_f32(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// IEEE-754 float32 -> FP8 E4M3fn (saturating finite, range [-448, 448], bias 7).
__device__ __forceinline__ uint8_t float_to_fp8_e4m3fn(float x) {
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

// Pack two float32 values into two FP8 E4M3fn bytes (lo in bits [0..7], hi in bits [8..15]).
__device__ __forceinline__ uint16_t float2_to_fp8_e4m3fn_x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t packed = 0;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(hi), "f"(lo));
    return packed;
#else
    return static_cast<uint16_t>(float_to_fp8_e4m3fn(lo)) |
           (static_cast<uint16_t>(float_to_fp8_e4m3fn(hi)) << 8);
#endif
}

// Pack four float32 values into four FP8 E4M3fn bytes in a uint32_t.
__device__ __forceinline__ uint32_t float4_to_fp8_e4m3fn_x4(
    float v0, float v1, float v2, float v3) {
    const uint16_t lo = float2_to_fp8_e4m3fn_x2(v0, v1);
    const uint16_t hi = float2_to_fp8_e4m3fn_x2(v2, v3);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

// Warp-butterfly H_128 random-sign Hadamard rotation over 32 lanes x 4 channels = 128 dims.
__device__ __forceinline__ void hadamard_rotate_128(float v[4], int lane) {
    const uint32_t signs = (lane < 8)    ? 0x9e3779b9u
                           : (lane < 16) ? 0x7f4a7c15u
                           : (lane < 24) ? 0xf39cc060u
                                         : 0x5ced9e6du;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const uint32_t flip = ((signs >> ((lane & 7) * 4 + c)) & 1u) << 31;
        v[c] = __uint_as_float(__float_as_uint(v[c]) ^ flip);
    }
    const float a0 = v[0] + v[1];
    const float a1 = v[0] - v[1];
    const float a2 = v[2] + v[3];
    const float a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
#pragma unroll
    for (int bit = 1; bit < 32; bit <<= 1) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float other = __shfl_xor_sync(0xffffffffu, v[c], bit);
            v[c] = (lane & bit) ? (other - v[c]) : (v[c] + other);
        }
    }
    constexpr float kInvSqrt128 = 0.08838834764831845f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        v[c] *= kInvSqrt128;
    }
}

// ============================================================================
// Bank-Conflict-Free Shared-Memory XOR Swizzles & SM80+ PTX Async/MMA Helpers
// ============================================================================

// Row stride = 128 bytes (8 x 16B chunks): Swizzle<3, 4, 3> for Q_i8[128,128] and K_i8[64,128].
__device__ __forceinline__ int swizzle_128b(int row, int col_bytes) {
    return (row << 7) + (col_bytes ^ ((row & 7) << 4));
}

// Row stride = 64 bytes (4 x 16B chunks): Swizzle<2, 4, 3> for pre-transposed V_i8_T[128,64].
__device__ __forceinline__ int swizzle_64b(int row, int col_bytes) {
    return (row << 6) + (col_bytes ^ (((row >> 1) & 3) << 4));
}

// Row stride = 256 bytes (16 x 16B chunks = 128 BF16): Swizzle<3, 4, 3> per 128B half.
__device__ __forceinline__ int swizzle_256b(int row, int col_bytes) {
    return (row << 8) + (col_bytes ^ ((row & 7) << 4));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ uint32_t smem_u32addr(const void* smem_ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src) {
    const uint32_t dst = smem_u32addr(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(gmem_src));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int kWaitGroups>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(kWaitGroups));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

#if __CUDA_ARCH__ != 1030

__device__ __forceinline__ void mma_m16n8k32_s8_s8_s32(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k32_u8_s8_s32(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

#endif  // __CUDA_ARCH__ != 1030
#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// ============================================================================
// Deterministic Workspace Layout (256-byte aligned sub-buffers, CUDA Graph safe)
// ============================================================================

struct WorkspaceLayout {
    size_t k_sum_off;
    size_t q_i8_off;
    size_t k_i8_off;
    size_t q_scale_off;
    size_t k_scale_off;
    size_t v_amax_partial_off;
    size_t v_i8_t_off;
    size_t v_scale_off;
    size_t q_c_off;
    size_t k_c_off;
    size_t v_m_off;
    size_t thresh_off;
    size_t exact_counts_off;
    size_t exact_indices_off;
    size_t exact_bitmask_off;
    size_t total_bytes;

    int num_q_cta;
    int num_q_blk;
    int num_k_blk;
    int num_k_words;
    int num_v_chunks;
    int seq_q_pad;
    int seq_k_pad;
};

__host__ inline bool compute_workspace_layout(
    int batch,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim,
    int sparse_mode,
    WorkspaceLayout* out) {
    if (batch <= 0 || heads <= 0 || seq_q <= 0 || seq_k <= 0 || head_dim != kHeadDim || out == nullptr) {
        return false;
    }
    const int num_q_cta = ceil_div(seq_q, kCtaQ);
    const int num_q_blk = ceil_div(seq_q, kSolBlockQ);
    const int num_k_blk = ceil_div(seq_k, kSolBlockK);
    const int num_k_words = ceil_div(num_k_blk, 32);
    const int num_v_chunks = ceil_div(seq_k, kVChunkRows);
    const int seq_q_pad = num_q_cta * kCtaQ;
    const int seq_k_pad = num_k_blk * kSolBlockK;
    const size_t bh = static_cast<size_t>(batch) * static_cast<size_t>(heads);

    size_t off = 0;
    out->k_sum_off = off;
    off = align_up_256(off + bh * static_cast<size_t>(kHeadDim) * sizeof(int64_t));

    out->q_i8_off = off;
    off = align_up_256(off + bh * static_cast<size_t>(seq_q_pad) * static_cast<size_t>(kHeadDim) * sizeof(int8_t));

    out->k_i8_off = off;
    off = align_up_256(off + bh * static_cast<size_t>(seq_k_pad) * static_cast<size_t>(kHeadDim) * sizeof(int8_t));

    out->q_scale_off = off;
    off = align_up_256(off + bh * static_cast<size_t>(num_q_cta * kWarps) * sizeof(float));

    out->k_scale_off = off;
    off = align_up_256(off + bh * static_cast<size_t>(num_k_blk) * sizeof(float));

    // Native INT8 PV is ALWAYS enabled for Class-A INT8 dense & Sol sparse.
    out->v_amax_partial_off = off;
    off = align_up_256(off + bh * static_cast<size_t>(num_v_chunks) * static_cast<size_t>(kHeadDim) * sizeof(float));

    out->v_i8_t_off = off;
    off = align_up_256(off + bh * static_cast<size_t>(kHeadDim) * static_cast<size_t>(seq_k_pad) * sizeof(int8_t));

    out->v_scale_off = off;
    off = align_up_256(off + bh * static_cast<size_t>(kHeadDim) * sizeof(float));

    if (sparse_mode != 0) {
        out->q_c_off = off;
        off = align_up_256(off + bh * static_cast<size_t>(num_q_blk) * static_cast<size_t>(kHeadDim) * sizeof(__nv_bfloat16));

        out->k_c_off = off;
        off = align_up_256(off + bh * static_cast<size_t>(num_k_blk) * static_cast<size_t>(kHeadDim) * sizeof(__nv_bfloat16));

        out->v_m_off = off;
        off = align_up_256(off + bh * static_cast<size_t>(num_k_blk) * static_cast<size_t>(kHeadDim) * sizeof(__nv_bfloat16));

        out->thresh_off = off;
        off = align_up_256(off + bh * static_cast<size_t>(num_q_blk) * sizeof(float));

        out->exact_counts_off = off;
        off = align_up_256(off + bh * static_cast<size_t>(num_q_cta) * sizeof(int32_t));

        out->exact_indices_off = off;
        off = align_up_256(off + bh * static_cast<size_t>(num_q_cta) * static_cast<size_t>(num_k_blk) * sizeof(int32_t));

        out->exact_bitmask_off = off;
        off = align_up_256(off + bh * static_cast<size_t>(num_q_cta) * static_cast<size_t>(num_k_words) * sizeof(uint32_t));
    } else {
        out->q_c_off = 0;
        out->k_c_off = 0;
        out->v_m_off = 0;
        out->thresh_off = 0;
        out->exact_counts_off = 0;
        out->exact_indices_off = 0;
        out->exact_bitmask_off = 0;
    }

    out->total_bytes = off;
    out->num_q_cta = num_q_cta;
    out->num_q_blk = num_q_blk;
    out->num_k_blk = num_k_blk;
    out->num_k_words = num_k_words;
    out->num_v_chunks = num_v_chunks;
    out->seq_q_pad = seq_q_pad;
    out->seq_k_pad = seq_k_pad;
    return true;
}

struct HopperWorkspaceLayout {
    WorkspaceLayout base;
    size_t lse_tmp_off;
    size_t total_bytes;
};

__host__ inline bool compute_hopper_workspace_layout(
    int batch,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim,
    int sparse_mode,
    HopperWorkspaceLayout* out) {
    if (out == nullptr ||
        !compute_workspace_layout(batch, heads, seq_q, seq_k, head_dim, sparse_mode, &out->base)) {
        return false;
    }
    size_t off = out->base.total_bytes;
    if (sparse_mode != 0) {
        const size_t bh = static_cast<size_t>(batch) * static_cast<size_t>(heads);
        out->lse_tmp_off = off;
        off = align_up_256(off + bh * static_cast<size_t>(seq_q) * sizeof(float));
    } else {
        out->lse_tmp_off = 0;
    }
    out->total_bytes = off;
    return true;
}

struct BlackwellWorkspaceLayout {
    size_t q_f8_off;
    size_t k_f8_off;
    size_t v_f8_t_off;
    size_t q_descale_off;
    size_t k_descale_off;
    size_t v_amax_partial_off;
    size_t v_scale_off;
    size_t q_c_off;
    size_t k_c_off;
    size_t v_m_off;
    size_t thresh_off;
    size_t exact_counts_off;
    size_t exact_indices_off;
    size_t exact_bitmask_off;
    size_t pooled_mask_off;
    size_t pooled_counts_off;
    size_t pooled_indices_off;
    size_t lse_tmp_off;
    size_t total_bytes;

    int num_q_cta;
    int num_q_blk;
    int num_k_blk;
    int num_k_words;
    int num_v_chunks;
    int q_tiles_256;
    int k_tiles_128;
    int seq_q_pad;
    int seq_k_pad;
};

__host__ inline bool compute_blackwell_workspace_layout(
    int batch,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim,
    int sparse_mode,
    BlackwellWorkspaceLayout* out) {
    if (batch <= 0 || heads <= 0 || seq_q <= 0 || seq_k <= 0 || head_dim != kHeadDim || out == nullptr) {
        return false;
    }
    const int num_q_cta = ceil_div(seq_q, kCtaQ);
    const int num_q_blk = ceil_div(seq_q, kSolBlockQ);
    const int num_k_blk = ceil_div(seq_k, kSolBlockK);
    const int num_k_words = ceil_div(num_k_blk, 32);
    const int num_v_chunks = ceil_div(seq_k, kVChunkRows);
    const int q_tiles_256 = ceil_div(seq_q, kSolSuperTileQ);
    const int k_tiles_128 = ceil_div(seq_k, kSolSuperTileK);
    const int seq_q_pad = num_q_cta * kCtaQ;
    const int seq_k_pad = k_tiles_128 * kCtaKBlackwell;
    const size_t bh = static_cast<size_t>(batch) * static_cast<size_t>(heads);

    size_t off = 0;
    out->q_f8_off = off;
    off = align_up_256(off + bh * static_cast<size_t>(seq_q_pad) * static_cast<size_t>(kHeadDim) * sizeof(uint8_t));

    out->k_f8_off = off;
    off = align_up_256(off + bh * static_cast<size_t>(seq_k_pad) * static_cast<size_t>(kHeadDim) * sizeof(uint8_t));

    out->v_f8_t_off = off;
    off = align_up_256(off + bh * static_cast<size_t>(kHeadDim) * static_cast<size_t>(seq_k_pad) * sizeof(uint8_t));

    out->q_descale_off = off;
    off = align_up_256(off + bh * sizeof(float));

    out->k_descale_off = off;
    off = align_up_256(off + bh * sizeof(float));

    out->v_amax_partial_off = off;
    off = align_up_256(off + bh * static_cast<size_t>(num_v_chunks) * static_cast<size_t>(kHeadDim) * sizeof(float));

    out->v_scale_off = off;
    off = align_up_256(off + bh * static_cast<size_t>(kHeadDim) * sizeof(float));

    if (sparse_mode != 0) {
        out->q_c_off = off;
        off = align_up_256(off + bh * static_cast<size_t>(num_q_blk) * static_cast<size_t>(kHeadDim) * sizeof(__nv_bfloat16));

        out->k_c_off = off;
        off = align_up_256(off + bh * static_cast<size_t>(num_k_blk) * static_cast<size_t>(kHeadDim) * sizeof(__nv_bfloat16));

        out->v_m_off = off;
        off = align_up_256(off + bh * static_cast<size_t>(num_k_blk) * static_cast<size_t>(kHeadDim) * sizeof(__nv_bfloat16));

        out->thresh_off = off;
        off = align_up_256(off + bh * static_cast<size_t>(num_q_blk) * sizeof(float));

        out->exact_counts_off = off;
        off = align_up_256(off + bh * static_cast<size_t>(num_q_cta) * sizeof(int32_t));

        out->exact_indices_off = off;
        off = align_up_256(off + bh * static_cast<size_t>(num_q_cta) * static_cast<size_t>(num_k_blk) * sizeof(int32_t));

        out->exact_bitmask_off = off;
        off = align_up_256(off + bh * static_cast<size_t>(num_q_cta) * static_cast<size_t>(num_k_words) * sizeof(uint32_t));

        out->pooled_mask_off = off;
        off = align_up_256(off + bh * static_cast<size_t>(q_tiles_256) * static_cast<size_t>(k_tiles_128) * sizeof(int8_t));

        out->pooled_counts_off = off;
        off = align_up_256(off + bh * static_cast<size_t>(q_tiles_256) * sizeof(int32_t));

        out->pooled_indices_off = off;
        off = align_up_256(off + bh * static_cast<size_t>(q_tiles_256) * static_cast<size_t>(k_tiles_128) * sizeof(int32_t));

        out->lse_tmp_off = off;
        off = align_up_256(off + bh * static_cast<size_t>(seq_q) * sizeof(float));
    } else {
        out->q_c_off = 0;
        out->k_c_off = 0;
        out->v_m_off = 0;
        out->thresh_off = 0;
        out->exact_counts_off = 0;
        out->exact_indices_off = 0;
        out->exact_bitmask_off = 0;
        out->pooled_mask_off = 0;
        out->pooled_counts_off = 0;
        out->pooled_indices_off = 0;
        out->lse_tmp_off = 0;
    }

    out->total_bytes = off;
    out->num_q_cta = num_q_cta;
    out->num_q_blk = num_q_blk;
    out->num_k_blk = num_k_blk;
    out->num_k_words = num_k_words;
    out->num_v_chunks = num_v_chunks;
    out->q_tiles_256 = q_tiles_256;
    out->k_tiles_128 = k_tiles_128;
    out->seq_q_pad = seq_q_pad;
    out->seq_k_pad = seq_k_pad;
    return true;
}

__host__ inline cudaError_t get_current_device_sm(int* out_sm) {
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) {
        return err;
    }
    int major = 0;
    int minor = 0;
    err = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    if (err != cudaSuccess) {
        return err;
    }
    err = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    if (err != cudaSuccess) {
        return err;
    }
    *out_sm = major * 10 + minor;
    return cudaSuccess;
}

__host__ inline cudaError_t check_int8_tensor_core_arch() {
    int sm = 0;
    cudaError_t err = get_current_device_sm(&sm);
    if (err != cudaSuccess) {
        return err;
    }
    if (sm < 80 || sm == 103) {
        // SM103 (B300) lacks hardware INT8 Tensor Cores; SM < 80 lacks m16n8k32 s8 MMA.
        return cudaErrorNotSupported;
    }
    return cudaSuccess;
}

__host__ inline cudaError_t check_sm90_wgmma_arch() {
    int sm = 0;
    cudaError_t err = get_current_device_sm(&sm);
    if (err != cudaSuccess) {
        return err;
    }
    return (sm == 90) ? cudaSuccess : cudaErrorNotSupported;
}

__host__ inline cudaError_t check_sm100_tcgen05_arch() {
    int sm = 0;
    cudaError_t err = get_current_device_sm(&sm);
    if (err != cudaSuccess) {
        return err;
    }
    return (sm == 100 || sm == 103) ? cudaSuccess : cudaErrorNotSupported;
}

// ============================================================================
// Cross-TU Host Launch Declarations (no -rdc=true required)
// ============================================================================

cudaError_t launch_kmean_i64(
    const __nv_bfloat16* k,
    int64_t* k_sum_i64,
    int batch,
    int heads,
    int seq_k,
    int64_t k_seq_stride,
    cudaStream_t stream);

cudaError_t launch_quant_q_fused(
    const __nv_bfloat16* q,
    int8_t* q_i8,
    float* q_scale,
    __nv_bfloat16* q_c,
    int batch,
    int heads,
    int seq_q,
    int q_cta_start,
    int num_q_cta,
    int num_q_blk,
    int seq_q_pad,
    int64_t q_seq_stride,
    cudaStream_t stream);

cudaError_t launch_quant_k_fused(
    const __nv_bfloat16* k,
    const int64_t* k_sum_i64,
    const float* prev_k_mean,
    float* next_k_mean,
    int8_t* k_i8,
    float* k_scale,
    __nv_bfloat16* k_c,
    int batch,
    int heads,
    int seq_k,
    int num_k_blk,
    int seq_k_pad,
    int64_t k_seq_stride,
    cudaStream_t stream);

cudaError_t launch_quant_v_transposed(
    const __nv_bfloat16* v,
    float* v_amax_partial,
    int8_t* v_i8_t,
    float* v_scale,
    __nv_bfloat16* v_m,
    int batch,
    int heads,
    int seq_k,
    int num_k_blk,
    int num_v_chunks,
    int seq_k_pad,
    int64_t v_seq_stride,
    cudaStream_t stream);

cudaError_t launch_sol_route(
    const __nv_bfloat16* q_c,
    const __nv_bfloat16* k_c,
    float* thresh_out,
    int32_t* exact_counts,
    int32_t* exact_indices,
    uint32_t* exact_bitmask,
    int batch,
    int heads,
    int q_start_row,
    int q_cta_start,
    int num_q_cta,
    int num_q_blk,
    int num_k_blk,
    int num_k_words,
    int sink_q_end_blk,
    int sink_k_end_blk,
    float scale_log2,
    float tau,
    cudaStream_t stream);

cudaError_t launch_fp8_hadamard_quant(
    const __nv_bfloat16* x,
    uint8_t* out_fp8,
    float* out_descale,
    int batch,
    int heads,
    int seq_len,
    int64_t x_seq_stride,
    cudaStream_t stream);

cudaError_t launch_quant_v_fp8_transposed(
    const __nv_bfloat16* v,
    float* v_amax_partial,
    uint8_t* v_f8_t,
    float* v_scale,
    __nv_bfloat16* v_m,
    int batch,
    int heads,
    int seq_k,
    int num_k_blk,
    int num_v_chunks,
    int seq_k_pad,
    int64_t v_seq_stride,
    cudaStream_t stream);

cudaError_t launch_fp8_hadamard_quant_bhsd(
    const __nv_bfloat16* x,
    uint8_t* out_fp8_bhsd,
    float* out_descale,
    __nv_bfloat16* x_c,
    int batch,
    int heads,
    int seq_len,
    int seq_pad,
    int num_blk,
    int64_t x_seq_stride,
    cudaStream_t stream);

cudaError_t launch_sol_pool_4x2(
    const uint32_t* exact_bitmask,
    int8_t* pooled_mask,
    int32_t* pooled_counts,
    int32_t* pooled_indices,
    int batch,
    int heads,
    int num_q_cta,
    int num_k_blk,
    int num_k_words,
    int q_tiles_256,
    int k_tiles_128,
    int q_tile_start,
    int sink_q_end_tile,
    int sink_k_end_tile,
    cudaStream_t stream);

cudaError_t launch_sol_approx_merge_bitmask_tc(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_c,
    const __nv_bfloat16* v_m,
    const uint32_t* exact_bitmask,
    __nv_bfloat16* out,
    float* lse_bh_io,
    float* lse_bsh_out,
    const int64_t* k_sum_i64,
    const float* prev_k_mean,
    int batch,
    int heads,
    int seq_q,
    int seq_k,
    int q_start_row,
    int q_cta_start,
    int num_q_cta,
    int num_k_blk,
    int num_k_words,
    int64_t q_seq_stride,
    int64_t o_seq_stride,
    float scale_log2,
    cudaStream_t stream);

cudaError_t launch_sol_approx_merge_pooled_tc(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_c,
    const __nv_bfloat16* v_m,
    const int8_t* pooled_mask,
    __nv_bfloat16* out,
    const float* lse_bh,
    float* lse_bsh_out,
    int batch,
    int heads,
    int seq_q,
    int seq_k,
    int q_start_row,
    int num_k_blk,
    int q_tiles,
    int k_tiles,
    int tile_q_blocks,
    int tile_k_blocks,
    int64_t q_seq_stride,
    int64_t o_seq_stride,
    float scale_log2,
    cudaStream_t stream);

cudaError_t launch_sol_merge_prefix_keys_tc(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_prefix,
    const __nv_bfloat16* v_prefix,
    __nv_bfloat16* out,
    float* lse_bsh_io,
    int batch,
    int heads,
    int seq_q,
    int seq_prefix,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int64_t v_seq_stride,
    int64_t o_seq_stride,
    float scale_log2,
    cudaStream_t stream);

cudaError_t launch_attn_wgmma_sm90(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* out,
    float* lse_out,
    void* workspace,
    size_t workspace_bytes,
    int batch,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int64_t v_seq_stride,
    int64_t o_seq_stride,
    float scale,
    float tau,
    int q_start_row,
    int sink_q_tokens,
    int sink_k_tokens,
    const float* prev_k_mean,
    float* next_k_mean,
    bool sparse_mode,
    cudaStream_t stream);

cudaError_t launch_attn_tcgen05_sm100(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* out,
    float* lse_out,
    void* workspace,
    size_t workspace_bytes,
    int batch,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int64_t v_seq_stride,
    int64_t o_seq_stride,
    float scale,
    float tau,
    int q_start_row,
    int sink_q_tokens,
    int sink_k_tokens,
    bool sparse_mode,
    cudaStream_t stream);

}  // namespace strassen_attn
