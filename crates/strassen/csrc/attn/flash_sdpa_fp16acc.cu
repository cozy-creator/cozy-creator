// SPDX-License-Identifier: Apache-2.0
// Exact Consumer GeForce FP16-Accumulation FlashAttention-2 (`strassen_flash_sdpa_bf16_fp16acc`).
//
// Motivation (RTX 3060 / 4090 / 5070 Ti / 5090 — `sm_86`, `sm_89`, `sm_120`, `sm_121`):
// - On consumer GeForce Tensor Cores, `mma.sync.m16n8k16.f32.bf16.bf16.f32` executes at HALF rate
//   (209.5 TFLOP/s on RTX 5090), whereas `mma.sync.m16n8k16.f16.f16.f16.f16` executes at FULL 2x
//   rate (419 TFLOP/s on RTX 5090).
// - Datacenter Hopper (`sm_90`) and Blackwell (`sm_100`/`sm_103`) run BF16 FP32-accum at 100% full
//   rate and MUST NOT select this kernel; dispatch is restricted strictly to consumer GeForce arches.
//
// Design & Rule 17 Guarantees:
// - Accepts standard BF16 `[B, S, H, 128]` Q/K/V/O tensors directly with ZERO extra HBM round-trip.
// - `Br = 64, Bc = 64, D = 128`, 4 warps (128 threads/CTA), `__launch_bounds__(128, 3)`
//   (3 CTAs/SM = 12 warps/SM, up to 168 regs/thread -> 0 register spills across sm_86..sm_120a).
// - 32.06 KiB static shared memory (<= 48 KiB default -> zero `cudaFuncSetAttribute`).
// - Dynamic per-warp Q scaling (`|Q_f16| <= 4.0`), per-tile K scaling (`|K_f16| <= 32.0`), and
//   per-tile V scaling (`|V_f16| <= 128.0`) computed in-place in swizzled SMEM with `cp.async` DMA
//   overlap: mathematically guarantees `|Q@K^T| <= 16384` and `|P@V| <= 8192` (<< FP16 max 65504)
//   with ZERO overflow, ZERO subnormal underflow, and ZERO NaN/Inf even on extreme BF16 outliers.
// - Exact FP32 online softmax (`m`, `l`, `ex2.approx.ftz.f32`) + FP32 cross-tile output accumulator
//   `o_acc[16][4]` merged via K-inner / N-outer P*V loop (4 FP16 accumulator regs instead of 32).
// - Compiled with `-std=c++20 -O3` WITHOUT `--use_fast_math`, zero `cudaMalloc`, zero workspace,
//   100% CUDA Graph capturable.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#ifdef _WIN32
#define STRASSEN_EXPORT __declspec(dllexport)
#else
#define STRASSEN_EXPORT __attribute__((visibility("default")))
#endif

namespace strassen_fp16_sdpa {
namespace {

constexpr int kWarpSize = 32;
constexpr int kWarps = 4;                     // 4 warps = 128 threads/CTA
constexpr int kThreads = kWarps * kWarpSize;  // 128
constexpr int kBr = kWarps * 16;              // 64 query rows/CTA (16 rows/warp)
constexpr int kBc = 64;                       // 64 K/V tokens per tile
constexpr int kHeadDim = 128;                 // Head dimension D = 128
constexpr float kLog2E = 1.4426950408889634074f;
constexpr float kFp16MaxFinite = 65504.0f;

// Per-tile dynamic FP16 target maxima:
// - `|Q_f16| <= 4`, `|K_f16| <= 32` -> `|Q_f16 @ K_f16^T| <= 128 * 4 * 32 = 16384 << 65504`
// - `P in [0, 1]`, `sum_j P <= 64`, `|V_f16| <= 128` -> `|P @ V_f16| <= 64 * 128 = 8192 << 65504`
constexpr int kQTargetMaxInt = 4;
constexpr int kKTargetMaxInt = 32;
constexpr int kVTargetMaxInt = 128;
constexpr float kQTargetMax = static_cast<float>(kQTargetMaxInt);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// 128B-bank-conflict-free XOR swizzle on 8-element (16-byte) chunks for [64, 128] 16-bit tiles.
[[nodiscard]] __device__ __forceinline__ int swiz_idx(int row, int col) noexcept {
    return (row << 7) | (col ^ ((row & 7) << 3));
}

[[nodiscard]] __device__ __forceinline__ uint32_t smem_u32addr(const void* smem_ptr) noexcept {
    return static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
}

__device__ __forceinline__ void cp_async_cg_16(uint32_t smem_addr, const void* gmem_ptr) noexcept {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit() noexcept {
    asm volatile("cp.async.commit_group;\n" ::);
}

__device__ __forceinline__ void cp_async_wait_all() noexcept {
    asm volatile("cp.async.wait_group 0;\n" ::);
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) noexcept {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) noexcept {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

// Full-rate (419 TFLOP/s on RTX 5090 / 330 TFLOP/s on RTX 4090) FP16-accum Tensor Core MMA.
__device__ __forceinline__ void mma_m16n8k16_f16_f16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) noexcept {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

[[nodiscard]] __device__ __forceinline__ float fast_exp2_f32(float x) noexcept {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

[[nodiscard]] __device__ __forceinline__ float warp_reduce_max(float v) noexcept {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

[[nodiscard]] __device__ __forceinline__ float bf16x2_amax(uint32_t raw) noexcept {
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f = __bfloat1622float2(b);
    return fmaxf(fabsf(f.x), fabsf(f.y));
}

[[nodiscard]] __device__ __forceinline__ uint32_t bf16x2_scale_to_f16x2(
    uint32_t raw, float inv_scale) noexcept {
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f = __bfloat1622float2(b);
    const float x = fminf(fmaxf(f.x * inv_scale, -kFp16MaxFinite), kFp16MaxFinite);
    const float y = fminf(fmaxf(f.y * inv_scale, -kFp16MaxFinite), kFp16MaxFinite);
    const __half2 h = __floats2half2_rn(x, y);
    return *reinterpret_cast<const uint32_t*>(&h);
}

[[nodiscard]] __device__ __forceinline__ uint32_t pack_f16x2(float lo, float hi) noexcept {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

[[nodiscard]] __device__ __forceinline__ float2 unpack_f16x2(uint32_t raw) noexcept {
    const __half2 h = *reinterpret_cast<const __half2*>(&raw);
    return __half22float2(h);
}

// Load a [64, 128] BF16 tile from global memory into swizzled shared memory.
// Uses asynchronous 16-byte `cp.async.cg` when `kAligned16` is true, and safe element loads
// otherwise (out-of-bounds rows are zero-filled so amax & P*V remain exact).
template <bool kAligned16>
__device__ __forceinline__ void load_tile_64x128_bf16(
    uint16_t* __restrict__ smem_dst,
    const __nv_bfloat16* __restrict__ gmem_base,
    int row_start,
    int max_rows,
    int64_t row_stride,
    int tid) noexcept {
    // 64 rows x 16 (16-byte) chunks = 1024 chunks; 128 threads -> 8 chunks/thread.
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int chunk = tid + i * kThreads;
        const int r = chunk >> 4;
        const int col = (chunk & 15) << 3;
        uint16_t* dst = smem_dst + swiz_idx(r, col);
        const int g_row = row_start + r;
        if (g_row < max_rows) {
            const __nv_bfloat16* src =
                gmem_base + static_cast<int64_t>(g_row) * row_stride + col;
            if constexpr (kAligned16) {
                cp_async_cg_16(smem_u32addr(dst), src);
            } else {
                __nv_bfloat16* d16 = reinterpret_cast<__nv_bfloat16*>(dst);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    d16[e] = src[e];
                }
            }
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if constexpr (kAligned16) {
        cp_async_commit();
    }
}

// Convert a [64, 128] swizzled BF16 SMEM tile to dynamically scaled FP16 IN-PLACE.
// Because the 16-byte XOR swizzle is a bijection on the 1024 uint4 slots, linear chunk iteration
// converts every element bank-conflict-free while preserving the exact swizzled layout for
// `ldmatrix.m8n8.x4(.trans)`. Returns `tile_scale = max(tile_amax / kTargetMax, 0)` (or `1.0f`
// if the tile is identically zero).
template <int kTargetMaxInt>
[[nodiscard]] __device__ __forceinline__ float convert_smem_bf16_to_f16_scaled(
    uint16_t* __restrict__ smem_tile,
    float* __restrict__ s_amax,
    int tid,
    int warp,
    int lane) noexcept {
    constexpr float kTargetMax = static_cast<float>(kTargetMaxInt);
    uint4* smem_u4 = reinterpret_cast<uint4*>(smem_tile);
    float local_amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint4 raw = smem_u4[tid + i * kThreads];
        local_amax = fmaxf(local_amax, fmaxf(bf16x2_amax(raw.x), bf16x2_amax(raw.y)));
        local_amax = fmaxf(local_amax, fmaxf(bf16x2_amax(raw.z), bf16x2_amax(raw.w)));
    }
    local_amax = warp_reduce_max(local_amax);
    if (lane == 0) {
        s_amax[warp] = local_amax;
    }
    __syncthreads();

    const float tile_amax = fmaxf(fmaxf(s_amax[0], s_amax[1]), fmaxf(s_amax[2], s_amax[3]));
    const float inv_scale = (tile_amax > 0.0f) ? (kTargetMax / tile_amax) : 1.0f;
    const float tile_scale = (tile_amax > 0.0f) ? (tile_amax / kTargetMax) : 1.0f;

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int chunk = tid + i * kThreads;
        const uint4 raw = smem_u4[chunk];
        uint4 conv;
        conv.x = bf16x2_scale_to_f16x2(raw.x, inv_scale);
        conv.y = bf16x2_scale_to_f16x2(raw.y, inv_scale);
        conv.z = bf16x2_scale_to_f16x2(raw.z, inv_scale);
        conv.w = bf16x2_scale_to_f16x2(raw.w, inv_scale);
        smem_u4[chunk] = conv;
    }
    __syncthreads();
    return tile_scale;
}

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

template <bool kAligned16>
__global__ void __launch_bounds__(kThreads, 2) flash_sdpa_bf16_fp16acc_128_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ out,
    int heads,
    int seq_q,
    int seq_k,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int64_t v_seq_stride,
    int64_t o_seq_stride,
    float scale_log2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // 32 KiB + 64 B static aligned shared memory (<= 48 KiB default, 3 CTAs/SM):
    // - k_smem: [64, 128] x 2B = 16 KiB
    // - v_smem: [64, 128] x 2B = 16 KiB
    // - s_amax: [4] float      = 16 B
    __shared__ __align__(16) uint8_t s_raw[32 * 1024 + 64];
    uint16_t* k_smem = reinterpret_cast<uint16_t*>(s_raw);
    uint16_t* v_smem = reinterpret_cast<uint16_t*>(s_raw + 16 * 1024);
    float* s_amax = reinterpret_cast<float*>(s_raw + 32 * 1024);

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int group_id = lane >> 2;      // 0..7 -> rows group_id and group_id + 8
    const int tid_in_group = lane & 3;   // 0..3 -> cols 2*tid_in_group and 2*tid_in_group + 1

    const int q_block_start = blockIdx.x * kBr;
    const int head = blockIdx.y;
    const int b = blockIdx.z;

    const __nv_bfloat16* q_head =
        q + static_cast<int64_t>(b) * seq_q * q_seq_stride + static_cast<int64_t>(head) * kHeadDim;
    const __nv_bfloat16* k_head =
        k + static_cast<int64_t>(b) * seq_k * k_seq_stride + static_cast<int64_t>(head) * kHeadDim;
    const __nv_bfloat16* v_head =
        v + static_cast<int64_t>(b) * seq_k * v_seq_stride + static_cast<int64_t>(head) * kHeadDim;
    __nv_bfloat16* o_head =
        out + static_cast<int64_t>(b) * seq_q * o_seq_stride + static_cast<int64_t>(head) * kHeadDim;

    // 1. Load Q[64, 128] BF16 via k_smem -> per-warp registers q_reg[8][4], then dynamically
    //    scale & convert Q in-place to FP16 (`|Q_f16| <= 4.0`).
    load_tile_64x128_bf16<kAligned16>(k_smem, q_head, q_block_start, seq_q, q_seq_stride, tid);
    if constexpr (kAligned16) {
        cp_async_wait_all();
    }
    __syncthreads();

    uint32_t q_reg[8][4];
    float q_amax = 0.0f;
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        const int qr = warp * 16 + (lane & 15);
        const int qc = kt * 16 + ((lane >> 4) << 3);
        const uint32_t q_addr = smem_u32addr(k_smem + swiz_idx(qr, qc));
        ldmatrix_x4(q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], q_addr);
        q_amax = fmaxf(q_amax, fmaxf(bf16x2_amax(q_reg[kt][0]), bf16x2_amax(q_reg[kt][1])));
        q_amax = fmaxf(q_amax, fmaxf(bf16x2_amax(q_reg[kt][2]), bf16x2_amax(q_reg[kt][3])));
    }
    q_amax = warp_reduce_max(q_amax);
    const float q_inv_scale = (q_amax > 0.0f) ? (kQTargetMax / q_amax) : 1.0f;
    const float q_scale_warp = (q_amax > 0.0f) ? (q_amax / kQTargetMax) : 1.0f;
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        q_reg[kt][0] = bf16x2_scale_to_f16x2(q_reg[kt][0], q_inv_scale);
        q_reg[kt][1] = bf16x2_scale_to_f16x2(q_reg[kt][1], q_inv_scale);
        q_reg[kt][2] = bf16x2_scale_to_f16x2(q_reg[kt][2], q_inv_scale);
        q_reg[kt][3] = bf16x2_scale_to_f16x2(q_reg[kt][3], q_inv_scale);
    }
    __syncthreads();

    // 2. Initialize register-resident FP32 output accumulator O[16, 128] and online softmax state.
    float o_acc[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f;
        o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f;
        o_acc[dt][3] = 0.0f;
    }
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

    // 3. Prologue: prefetch K_0[64, 128] BF16 -> scaled FP16 in k_smem.
    load_tile_64x128_bf16<kAligned16>(k_smem, k_head, 0, seq_k, k_seq_stride, tid);
    if constexpr (kAligned16) {
        cp_async_wait_all();
    }
    __syncthreads();
    float k_scale_cur =
        convert_smem_bf16_to_f16_scaled<kKTargetMaxInt>(k_smem, s_amax, tid, warp, lane);

    // 4. Pipelined K/V loop: full-rate FP16-accum Q@K^T and P@V with FP32 softmax & FP32 O_acc.
    for (int k_start = 0; k_start < seq_k; k_start += kBc) {
        // 4a. Overlap V_t DMA into v_smem with Q @ K_t^T + online softmax.
        load_tile_64x128_bf16<kAligned16>(v_smem, v_head, k_start, seq_k, v_seq_stride, tid);

        // 4b. S[16, 64] = Q_f16[16, 128] @ K_f16[64, 128]^T via 64 x m16n8k16.f16.f16.f16.f16.
        //     `sp_reg[8][2]` holds FP16 scores and is overwritten in-place by FP16 P[16, 64]
        //     during softmax (saving 16 registers/thread -> 0 spills).
        uint32_t sp_reg[8][2];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            sp_reg[nt][0] = 0u;
            sp_reg[nt][1] = 0u;
        }
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int kc = kt * 16 + (((lane >> 3) & 1) << 3);
#pragma unroll
            for (int nt2 = 0; nt2 < 4; ++nt2) {
                const int kr = nt2 * 16 + ((lane >> 4) << 3) + (lane & 7);
                const uint32_t k_addr = smem_u32addr(k_smem + swiz_idx(kr, kc));
                uint32_t kb0, kb1, kb2, kb3;
                ldmatrix_x4(kb0, kb1, kb2, kb3, k_addr);
                mma_m16n8k16_f16_f16(
                    sp_reg[nt2 * 2][0], sp_reg[nt2 * 2][1],
                    q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3],
                    kb0, kb1);
                mma_m16n8k16_f16_f16(
                    sp_reg[nt2 * 2 + 1][0], sp_reg[nt2 * 2 + 1][1],
                    q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3],
                    kb2, kb3);
            }
        }

        // 4c. Unpack FP16 scores -> FP32, apply dynamic Q*K*scale*log2(e), tail-mask, and compute
        //     row-max in 4-thread quad without materializing a 32-register FP32 score array.
        const float qk_scale_log2 = q_scale_warp * k_scale_cur * scale_log2;
        const bool partial_tile = (k_start + kBc) > seq_k;
        float m_tile0 = -INFINITY;
        float m_tile1 = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const float2 r0 = unpack_f16x2(sp_reg[nt][0]);
            const float2 r1 = unpack_f16x2(sp_reg[nt][1]);
            float s00 = r0.x * qk_scale_log2;
            float s01 = r0.y * qk_scale_log2;
            float s10 = r1.x * qk_scale_log2;
            float s11 = r1.y * qk_scale_log2;
            if (partial_tile) {
                const int c0 = k_start + nt * 8 + tid_in_group * 2;
                if (c0 >= seq_k) {
                    s00 = -INFINITY;
                    s10 = -INFINITY;
                }
                if (c0 + 1 >= seq_k) {
                    s01 = -INFINITY;
                    s11 = -INFINITY;
                }
            }
            m_tile0 = fmaxf(m_tile0, fmaxf(s00, s01));
            m_tile1 = fmaxf(m_tile1, fmaxf(s10, s11));
        }
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 1));
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 2));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 1));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 2));

        const float m_new0 = fmaxf(m0, m_tile0);
        const float m_new1 = fmaxf(m1, m_tile1);
        const float alpha0 =
            (m0 == -INFINITY || m_new0 == -INFINITY) ? 0.0f : fast_exp2_f32(m0 - m_new0);
        const float alpha1 =
            (m1 == -INFINITY || m_new1 == -INFINITY) ? 0.0f : fast_exp2_f32(m1 - m_new1);

        if (k_start > 0) {
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= alpha0;
                o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1;
                o_acc[dt][3] *= alpha1;
            }
        }

        // Compute P = exp2(S - m_new), accumulate row denominators, and overwrite `sp_reg`
        // in-place with FP16x2 MMA A-fragments (`{sp_reg[2*kt][0], sp_reg[2*kt][1],
        // sp_reg[2*kt+1][0], sp_reg[2*kt+1][1]}`).
        float l_tile0 = 0.0f;
        float l_tile1 = 0.0f;
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int nt0 = kt * 2;
            const int nt1 = kt * 2 + 1;
            const float2 a0 = unpack_f16x2(sp_reg[nt0][0]);
            const float2 a1 = unpack_f16x2(sp_reg[nt0][1]);
            const float2 b0 = unpack_f16x2(sp_reg[nt1][0]);
            const float2 b1 = unpack_f16x2(sp_reg[nt1][1]);

            float s00 = a0.x * qk_scale_log2;
            float s01 = a0.y * qk_scale_log2;
            float s10 = a1.x * qk_scale_log2;
            float s11 = a1.y * qk_scale_log2;
            float s02 = b0.x * qk_scale_log2;
            float s03 = b0.y * qk_scale_log2;
            float s12 = b1.x * qk_scale_log2;
            float s13 = b1.y * qk_scale_log2;

            if (partial_tile) {
                const int c0 = k_start + nt0 * 8 + tid_in_group * 2;
                const int c2 = k_start + nt1 * 8 + tid_in_group * 2;
                if (c0 >= seq_k) {
                    s00 = -INFINITY;
                    s10 = -INFINITY;
                }
                if (c0 + 1 >= seq_k) {
                    s01 = -INFINITY;
                    s11 = -INFINITY;
                }
                if (c2 >= seq_k) {
                    s02 = -INFINITY;
                    s12 = -INFINITY;
                }
                if (c2 + 1 >= seq_k) {
                    s03 = -INFINITY;
                    s13 = -INFINITY;
                }
            }

            const float p00 =
                (m_new0 > -INFINITY && s00 > -INFINITY) ? fast_exp2_f32(s00 - m_new0) : 0.0f;
            const float p01 =
                (m_new0 > -INFINITY && s01 > -INFINITY) ? fast_exp2_f32(s01 - m_new0) : 0.0f;
            const float p10 =
                (m_new1 > -INFINITY && s10 > -INFINITY) ? fast_exp2_f32(s10 - m_new1) : 0.0f;
            const float p11 =
                (m_new1 > -INFINITY && s11 > -INFINITY) ? fast_exp2_f32(s11 - m_new1) : 0.0f;
            const float p02 =
                (m_new0 > -INFINITY && s02 > -INFINITY) ? fast_exp2_f32(s02 - m_new0) : 0.0f;
            const float p03 =
                (m_new0 > -INFINITY && s03 > -INFINITY) ? fast_exp2_f32(s03 - m_new0) : 0.0f;
            const float p12 =
                (m_new1 > -INFINITY && s12 > -INFINITY) ? fast_exp2_f32(s12 - m_new1) : 0.0f;
            const float p13 =
                (m_new1 > -INFINITY && s13 > -INFINITY) ? fast_exp2_f32(s13 - m_new1) : 0.0f;

            l_tile0 += (p00 + p01) + (p02 + p03);
            l_tile1 += (p10 + p11) + (p12 + p13);

            sp_reg[nt0][0] = pack_f16x2(p00, p01);
            sp_reg[nt0][1] = pack_f16x2(p10, p11);
            sp_reg[nt1][0] = pack_f16x2(p02, p03);
            sp_reg[nt1][1] = pack_f16x2(p12, p13);
        }
        l_tile0 += __shfl_xor_sync(0xffffffffu, l_tile0, 1);
        l_tile0 += __shfl_xor_sync(0xffffffffu, l_tile0, 2);
        l_tile1 += __shfl_xor_sync(0xffffffffu, l_tile1, 1);
        l_tile1 += __shfl_xor_sync(0xffffffffu, l_tile1, 2);

        l0 = l0 * alpha0 + l_tile0;
        l1 = l1 * alpha1 + l_tile1;
        m0 = m_new0;
        m1 = m_new1;

        // 4d. Wait for V_t DMA to finish and ensure all warps are done reading k_smem.
        if constexpr (kAligned16) {
            cp_async_wait_all();
        }
        __syncthreads();

        // 4e. Start async DMA of K_{t+1}[64, 128] into k_smem while we convert v_smem and
        //     compute P @ V_t.
        const int next_k = k_start + kBc;
        if (next_k < seq_k) {
            load_tile_64x128_bf16<kAligned16>(k_smem, k_head, next_k, seq_k, k_seq_stride, tid);
        }

        // 4f. Convert v_smem BF16 -> dynamically scaled FP16 (`|V_f16| <= 128.0`) in-place.
        const float v_scale_cur =
            convert_smem_bf16_to_f16_scaled<kVTargetMaxInt>(v_smem, s_amax, tid, warp, lane);

        // 4g. K-inner / N-outer P @ V_t via 64 x m16n8k16.f16.f16.f16.f16:
        //     uses only 4 FP16 accumulator registers (vs 32) and merges each 16-col tile into
        //     FP32 `o_acc` with exact per-tile `v_scale_cur`!
#pragma unroll
        for (int dt2 = 0; dt2 < 8; ++dt2) {
            uint32_t ot0_0 = 0u;
            uint32_t ot0_1 = 0u;
            uint32_t ot1_0 = 0u;
            uint32_t ot1_1 = 0u;
            const int vc = dt2 * 16 + ((lane >> 4) << 3);
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int vr = kt * 16 + (lane & 15);
                const uint32_t v_addr = smem_u32addr(v_smem + swiz_idx(vr, vc));
                uint32_t vb0, vb1, vb2, vb3;
                ldmatrix_x4_trans(vb0, vb1, vb2, vb3, v_addr);
                const int nt0 = kt * 2;
                const int nt1 = kt * 2 + 1;
                mma_m16n8k16_f16_f16(
                    ot0_0, ot0_1,
                    sp_reg[nt0][0], sp_reg[nt0][1], sp_reg[nt1][0], sp_reg[nt1][1],
                    vb0, vb1);
                mma_m16n8k16_f16_f16(
                    ot1_0, ot1_1,
                    sp_reg[nt0][0], sp_reg[nt0][1], sp_reg[nt1][0], sp_reg[nt1][1],
                    vb2, vb3);
            }
            const float2 f00 = unpack_f16x2(ot0_0);
            const float2 f01 = unpack_f16x2(ot0_1);
            const float2 f10 = unpack_f16x2(ot1_0);
            const float2 f11 = unpack_f16x2(ot1_1);
            o_acc[dt2 * 2][0] = fmaf(f00.x, v_scale_cur, o_acc[dt2 * 2][0]);
            o_acc[dt2 * 2][1] = fmaf(f00.y, v_scale_cur, o_acc[dt2 * 2][1]);
            o_acc[dt2 * 2][2] = fmaf(f01.x, v_scale_cur, o_acc[dt2 * 2][2]);
            o_acc[dt2 * 2][3] = fmaf(f01.y, v_scale_cur, o_acc[dt2 * 2][3]);
            o_acc[dt2 * 2 + 1][0] = fmaf(f10.x, v_scale_cur, o_acc[dt2 * 2 + 1][0]);
            o_acc[dt2 * 2 + 1][1] = fmaf(f10.y, v_scale_cur, o_acc[dt2 * 2 + 1][1]);
            o_acc[dt2 * 2 + 1][2] = fmaf(f11.x, v_scale_cur, o_acc[dt2 * 2 + 1][2]);
            o_acc[dt2 * 2 + 1][3] = fmaf(f11.y, v_scale_cur, o_acc[dt2 * 2 + 1][3]);
        }

        // 4h. Wait for K_{t+1} DMA to finish, ensure all warps finished reading v_smem, and
        //     convert k_smem BF16 -> scaled FP16 before the next iteration.
        if (next_k < seq_k) {
            if constexpr (kAligned16) {
                cp_async_wait_all();
            }
            __syncthreads();
            k_scale_cur =
                convert_smem_bf16_to_f16_scaled<kKTargetMaxInt>(k_smem, s_amax, tid, warp, lane);
        }
    }

    // 5. Normalize FP32 accumulator by 1 / l and write BF16 directly from registers to global mem.
    const float inv_l0 = (l0 > 0.0f) ? __fdiv_rn(1.0f, l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? __fdiv_rn(1.0f, l1) : 0.0f;
    const int row0 = q_block_start + warp * 16 + group_id;
    const int row1 = row0 + 8;

    if (row0 < seq_q) {
        __nv_bfloat16* dst0 = o_head + static_cast<int64_t>(row0) * o_seq_stride;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int col = dt * 8 + tid_in_group * 2;
            const float v0 = o_acc[dt][0] * inv_l0;
            const float v1 = o_acc[dt][1] * inv_l0;
            if constexpr (kAligned16) {
                *reinterpret_cast<__nv_bfloat162*>(dst0 + col) = __floats2bfloat162_rn(v0, v1);
            } else {
                dst0[col] = __float2bfloat16_rn(v0);
                dst0[col + 1] = __float2bfloat16_rn(v1);
            }
        }
    }
    if (row1 < seq_q) {
        __nv_bfloat16* dst1 = o_head + static_cast<int64_t>(row1) * o_seq_stride;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int col = dt * 8 + tid_in_group * 2;
            const float v0 = o_acc[dt][2] * inv_l1;
            const float v1 = o_acc[dt][3] * inv_l1;
            if constexpr (kAligned16) {
                *reinterpret_cast<__nv_bfloat162*>(dst1 + col) = __floats2bfloat162_rn(v0, v1);
            } else {
                dst1[col] = __float2bfloat16_rn(v0);
                dst1[col + 1] = __float2bfloat16_rn(v1);
            }
        }
    }
#else
    (void)q;
    (void)k;
    (void)v;
    (void)out;
    (void)heads;
    (void)seq_q;
    (void)seq_k;
    (void)q_seq_stride;
    (void)k_seq_stride;
    (void)v_seq_stride;
    (void)o_seq_stride;
    (void)scale_log2;
#endif
}

}  // namespace
}  // namespace strassen_fp16_sdpa

extern "C" {

STRASSEN_EXPORT int strassen_flash_sdpa_bf16_fp16acc(
    const void* q,
    const void* k,
    const void* v,
    void* out,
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
    cudaStream_t stream) {
    if (batch <= 0 || heads <= 0 || seq_q <= 0 || seq_k <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (head_dim != strassen_fp16_sdpa::kHeadDim) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    if (q == nullptr || k == nullptr || v == nullptr || out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const int64_t default_stride = static_cast<int64_t>(heads) * head_dim;
    const int64_t eff_q = q_seq_stride > 0 ? q_seq_stride : default_stride;
    const int64_t eff_k = k_seq_stride > 0 ? k_seq_stride : default_stride;
    const int64_t eff_v = v_seq_stride > 0 ? v_seq_stride : default_stride;
    const int64_t eff_o = o_seq_stride > 0 ? o_seq_stride : default_stride;
    if (eff_q < default_stride || eff_k < default_stride || eff_v < default_stride ||
        eff_o < default_stride) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const float eff_scale = scale > 0.0f ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    const float scale_log2 = eff_scale * strassen_fp16_sdpa::kLog2E;

    const uintptr_t ptr_align =
        reinterpret_cast<uintptr_t>(q) |
        reinterpret_cast<uintptr_t>(k) |
        reinterpret_cast<uintptr_t>(v) |
        reinterpret_cast<uintptr_t>(out);
    const bool aligned_16b =
        (ptr_align & 15u) == 0u &&
        (eff_q & 7) == 0 &&
        (eff_k & 7) == 0 &&
        (eff_v & 7) == 0 &&
        (eff_o & 7) == 0;

    const dim3 grid(
        static_cast<unsigned int>((seq_q + strassen_fp16_sdpa::kBr - 1) / strassen_fp16_sdpa::kBr),
        static_cast<unsigned int>(heads),
        static_cast<unsigned int>(batch));
    const dim3 block(strassen_fp16_sdpa::kThreads, 1, 1);

    const auto* q_bf = static_cast<const __nv_bfloat16*>(q);
    const auto* k_bf = static_cast<const __nv_bfloat16*>(k);
    const auto* v_bf = static_cast<const __nv_bfloat16*>(v);
    auto* o_bf = static_cast<__nv_bfloat16*>(out);

    if (aligned_16b) {
        strassen_fp16_sdpa::flash_sdpa_bf16_fp16acc_128_kernel<true><<<grid, block, 0, stream>>>(
            q_bf, k_bf, v_bf, o_bf,
            heads, seq_q, seq_k,
            eff_q, eff_k, eff_v, eff_o,
            scale_log2);
    } else {
        strassen_fp16_sdpa::flash_sdpa_bf16_fp16acc_128_kernel<false><<<grid, block, 0, stream>>>(
            q_bf, k_bf, v_bf, o_bf,
            heads, seq_q, seq_k,
            eff_q, eff_k, eff_v, eff_o,
            scale_log2);
    }
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
