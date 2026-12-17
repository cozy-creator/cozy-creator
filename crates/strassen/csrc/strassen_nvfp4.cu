// SPDX-License-Identifier: Apache-2.0
// Plain block-scaled NVFP4 (E2M1 group-16 + E4M3 block scale + global FP32 scale_2) GEMM/GEMV
// backend (`strassen_nvfp4_gemm`), with zero raw CUDA allocations and 100% CUDA Graph capture
// compatibility across Blackwell (`sm_100a`/`sm_103a`/`sm_120a`/`sm_121a`) and SM80+ fallback cards.
//
// Weight encoding (verified verbatim against `crates/tensorfs/src/format/decode/nvfp4.rs` & `elem.rs`):
// - `w`: `[N, K / 2]` uint8 packed E2M1 nibbles (`low_first`: even col = `byte & 0x0F`, odd = `byte >> 4`).
// - `w_scale`: `[N, K / 16]` FP8 E4M3 per-16-element block scale (non-negative UE4M3 `[0, 448]`).
// - `w_scale_2`: `[1]` global FP32 tensor scale (`multiply` convention).
// - Effective weight: `e2m1(nibble) * e4m3(w_scale[n, k / 16]) * w_scale_2[0]`.
//
// Hardware dispatch architecture (`cr-372`):
// - `1 <= M <= 8` (all SMs): Bandwidth-bound warp-per-channel GEMV (`nvfp4_gemv_kernel`).
// - `M > 8` on Blackwell GeForce/Workstation `sm_120a`/`sm_121a` (RTX 5090 / 5070 Ti / PRO 6000 /
//   GB10) when `STRASSEN_NVFP4_HW != 0` (default enabled):
//   Fused zero-workspace hardware FP4 Tensor Core GEMM (`nvfp4_gemm_sm120_hw_kernel`):
//   * CTA tile `BM=128, BN=128, BK=64`, 8 warps (`4x2`, each warp computes `32x64`), grouped
//     CTA swizzle (`kGroupM=8`) for L2 weight reuse across concurrent SMs.
//   * Double-buffered bank-conflict-free XOR-swizzled shared memory (18 KiB/CTA, 1 `__syncthreads`
//     per K-tile), overlapping global loads of `kt+1` behind the 16 FP4 Tensor Core MMAs of `kt`.
//   * On-the-fly dynamic activation NVFP4 quantization (per-16-element UE4M3 block scale + hardware
//     `cvt.rn.satfinite.e2m1x2.f32` chained via `mov.b32 {byte0..byte3}` per CUTLASS `numeric_conversion.h`).
//   * Native hardware block-scaled FP4 Tensor Core MMA:
//     `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3`
//     (operand/scale fragment layout verified verbatim against `cozy-runtime/kernels/csrc/gemm/svdq.cu`
//     and CUTLASS `include/cute/arch/mma_sm120.hpp`).
//   * Runtime A/B switch: `STRASSEN_NVFP4_HW=1|0` (or `strassen_nvfp4_set_hw_mode(0|1)`).
// - `M > 8` on Blackwell Datacenter `sm_100a`/`sm_103a` (B200/B300):
//   NOTE (Rule 17 / B200 roadmap): Datacenter Blackwell (`sm_100a`/`sm_103a`) does NOT implement
//   warp-level `mma.sync...kind::mxf4nvf4`; instead it executes block-scaled NVFP4 via 5th-gen
//   `tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X` with Tensor Memory (TMEM)
//   accumulators and pre-swizzled `128x4` scale-factor atoms (`cutlass::Sm1xxBlkScaledConfig` in
//   CUTLASS `examples/72_blackwell_narrow_precision_gemm/72a_blackwell_nvfp4_bf16_gemm.cu`, using
//   `cutlass::nv_float4_t<cutlass::float_e2m1_t>` and `KernelTmaWarpSpecialized1SmNvf4Sm100`), which
//   requires a workspace-backed dynamic A quantize+swizzle pass plus a B200 pod for Rule 17
//   qualification. Until B200 qualification lands, `sm_100a`/`sm_103a` cleanly routes to the
//   verified BF16/FP16 Tensor Core fallback below.
// - `M > 8` on SM80/SM86/SM89/SM90 (or when `STRASSEN_NVFP4_HW=0`):
//   Software E2M1/E4M3 register dequantization + BF16/FP16 `mma.sync.aligned.m16n8k16` GEMM.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>

#ifdef _WIN32
#define STRASSEN_EXPORT __declspec(dllexport)
#else
#define STRASSEN_EXPORT __attribute__((visibility("default")))
#endif

#if defined(__CUDA_ARCH__) &&                                                      \
    ((__CUDA_ARCH__ == 1200 && defined(__CUDA_ARCH_FEAT_SM120_ALL)) ||             \
     (__CUDA_ARCH__ == 1210 && defined(__CUDA_ARCH_FEAT_SM121_ALL)))
#define STRASSEN_NVFP4_SM120_HW_PTX 1
#endif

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

template <bool IsHalf>
__device__ __forceinline__ float load_elem_f32(const void* ptr, int64_t idx) {
    if constexpr (IsHalf) {
        return __half2float(static_cast<const __half*>(ptr)[idx]);
    } else {
        return __bfloat162float(static_cast<const __nv_bfloat16*>(ptr)[idx]);
    }
}

template <bool IsHalf>
__device__ __forceinline__ float2 raw32_to_float2(uint32_t v) {
    if constexpr (IsHalf) {
        return __half22float2(*reinterpret_cast<const __half2*>(&v));
    } else {
        return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v));
    }
}

template <bool IsHalf>
__device__ __forceinline__ uint16_t load_elem_raw16(const void* ptr, int64_t idx) {
    return static_cast<const uint16_t*>(ptr)[idx];
}

template <bool IsHalf>
__device__ __forceinline__ uint16_t f32_to_raw16(float v) {
    if constexpr (IsHalf) {
        const __half h = __float2half_rn(v);
        return *reinterpret_cast<const uint16_t*>(&h);
    } else {
        const __nv_bfloat16 b = __float2bfloat16_rn(v);
        return *reinterpret_cast<const uint16_t*>(&b);
    }
}

template <bool IsHalf>
__device__ __forceinline__ void store_elem_f32(void* ptr, int64_t idx, float v) {
    if constexpr (IsHalf) {
        static_cast<__half*>(ptr)[idx] = __float2half_rn(v);
    } else {
        static_cast<__nv_bfloat16*>(ptr)[idx] = __float2bfloat16_rn(v);
    }
}

template <bool IsHalf>
__device__ __forceinline__ void store_elem2_f32(void* ptr, int64_t idx, float v0, float v1) {
    if constexpr (IsHalf) {
        *reinterpret_cast<__half2*>(static_cast<__half*>(ptr) + idx) = __floats2half2_rn(v0, v1);
    } else {
        *reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(ptr) + idx) =
            __floats2bfloat162_rn(v0, v1);
    }
}

// ============================================================================
// 1. Bandwidth-bound Skinny-M NVFP4 GEMV (1 <= M <= 8)
//    1 warp computes 1 output channel `n` across all `M` rows simultaneously.
// ============================================================================

template <bool XHalf, bool OutHalf>
__global__ void nvfp4_gemv_kernel(
    const void* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ w_scale,
    const float* __restrict__ w_scale_2,
    const void* __restrict__ bias,
    void* __restrict__ out,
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
    const int num_blocks = k >> 4;  // K / 16 (validated divisible by 16)
    const uint8_t* w_row = w + static_cast<int64_t>(row_n) * (k >> 1);
    const uint8_t* ws_row = w_scale + static_cast<int64_t>(row_n) * num_blocks;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int blk = lane; blk < num_blocks; blk += 32) {
        const float eff_scale = decode_e4m3(__ldg(ws_row + blk)) * g_scale;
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
                dot = fmaf(load_elem_f32<XHalf>(x, x_off + i), w16[i], dot);
            }
            acc[rm] += dot;
        }
    }

    // Warp reduction across 32 lanes.
    const float b_val = bias != nullptr ? load_elem_f32<OutHalf>(bias, row_n) : 0.0f;
    for (int rm = 0; rm < m; ++rm) {
        float val = acc[rm];
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
        }
        if (lane == 0) {
            store_elem_f32<OutHalf>(out, static_cast<int64_t>(rm) * n + row_n, val + b_val);
        }
    }
}

// ============================================================================
// 2. Blackwell SM120a/SM121a Hardware Block-Scaled FP4 Tensor Core GEMM (M > 8)
//    Fused dynamic activation NVFP4 quantization + `mma.sync.aligned.m16n8k64`
//    `kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3`.
//
//    CTA tile: BM=128, BN=128, BK=64; 8 warps (4x2), each warp owns 32x64 via
//    2x8 m16n8k64 MMAs; 18 KiB double-buffered bank-conflict-free XOR-swizzled SMEM.
// ============================================================================

constexpr int kHwBm = 128;
constexpr int kHwBn = 128;
constexpr int kHwBk = 64;
constexpr int kHwWarps = 8;
constexpr int kHwThreads = kHwWarps * 32;  // 256 threads
constexpr int kHwRowWords = kHwBk / 8;     // 8 uint32_t (32 bytes = 64 E2M1 nibbles) per row
constexpr float kUe4m3ScaleFloor = 0.001953125f;  // 2^-9 (smallest UE4M3 subnormal)

__device__ __forceinline__ uint32_t e2m1_code_sw(float q) {
    // IEEE round-to-nearest-even to E2M1 {0, 0.5, 1, 1.5, 2, 3, 4, 6}, bit 3 = sign.
    const float a = fabsf(q);
    const uint32_t c = static_cast<uint32_t>(a > 0.25f) + static_cast<uint32_t>(a >= 0.75f) +
                       static_cast<uint32_t>(a > 1.25f) + static_cast<uint32_t>(a >= 1.75f) +
                       static_cast<uint32_t>(a > 2.5f) + static_cast<uint32_t>(a >= 3.5f) +
                       static_cast<uint32_t>(a > 5.0f);
    return (q < 0.0f) ? (c | 8u) : c;
}

// Pack 8 scaled FP32 values into 1 uint32_t of `low_first` E2M1 nibbles (v[0] in bits 0..3,
// v[1] in bits 4..7, ..., v[7] in bits 28..31). On `sm_120a`/`sm_121a`, uses CUTLASS's
// chained `cvt.rn.satfinite.e2m1x2.f32` + `mov.b32 {byte0..byte3}` idiom so ptxas fuses
// byte-merge into zero-overhead F2FP hardware instructions.
__device__ __forceinline__ uint32_t pack_e2m1_x8(const float* v) {
#if defined(STRASSEN_NVFP4_SM120_HW_PTX)
    uint32_t bits;
    asm volatile(
        "{\n"
        ".reg .b8 byte0;\n"
        ".reg .b8 byte1;\n"
        ".reg .b8 byte2;\n"
        ".reg .b8 byte3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 byte1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 byte2, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 byte3, %8, %7;\n"
        "mov.b32 %0, {byte0, byte1, byte2, byte3};\n"
        "}"
        : "=r"(bits)
        : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]),
          "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
    return bits;
#else
    return e2m1_code_sw(v[0]) | (e2m1_code_sw(v[1]) << 4u) |
           (e2m1_code_sw(v[2]) << 8u) | (e2m1_code_sw(v[3]) << 12u) |
           (e2m1_code_sw(v[4]) << 16u) | (e2m1_code_sw(v[5]) << 20u) |
           (e2m1_code_sw(v[6]) << 24u) | (e2m1_code_sw(v[7]) << 28u);
#endif
}

// Block-scaled FP4 MMA: D[16, 8] += (A[16, 64] * sa) @ (B[8, 64] * sb)^T with UE4M3 group-16 scales.
// Exact lane/fragment/scale mapping matches `svdq.cu` & CUTLASS `SM120_16x8x64_TN_VS`.
template <int IdA, int IdB>
__device__ __forceinline__ void mma_m16n8k64_nvfp4(
    float (&d)[4],
    const uint4& a,
    uint32_t b0,
    uint32_t b1,
    uint32_t sa,
    uint32_t sb) {
#if defined(STRASSEN_NVFP4_SM120_HW_PTX)
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1."
        "e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, "
        "{%13}, {%14,%15};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w),
          "r"(b0), "r"(b1),
          "r"(sa), "n"(0), "h"(static_cast<short>(IdA)),
          "r"(sb), "n"(0), "h"(static_cast<short>(IdB)));
#else
    // Exact warp-shuffle emulation for builds without `sm_120a`/`sm_121a` feature flag
    // (guarantees correct results even if invoked on a mis-flagged build).
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int g = lane >> 2;
    const int t = lane & 3;
    const uint32_t s_row = __shfl_sync(0xFFFFFFFFu, sa, 4 * g + 2 * IdA);
    const uint32_t s_row8 = __shfl_sync(0xFFFFFFFFu, sa, 4 * g + 2 * IdA + 1);
    const uint32_t s_col0 = __shfl_sync(0xFFFFFFFFu, sb, 8 * t + IdB);
    const uint32_t s_col1 = __shfl_sync(0xFFFFFFFFu, sb, 8 * t + 4 + IdB);
    for (int tt = 0; tt < 4; ++tt) {
        const uint32_t ar[2] = {
            __shfl_sync(0xFFFFFFFFu, a.x, 4 * g + tt),
            __shfl_sync(0xFFFFFFFFu, a.z, 4 * g + tt)};
        const uint32_t ar8[2] = {
            __shfl_sync(0xFFFFFFFFu, a.y, 4 * g + tt),
            __shfl_sync(0xFFFFFFFFu, a.w, 4 * g + tt)};
        const uint32_t bc0[2] = {
            __shfl_sync(0xFFFFFFFFu, b0, 8 * t + tt),
            __shfl_sync(0xFFFFFFFFu, b1, 8 * t + tt)};
        const uint32_t bc1[2] = {
            __shfl_sync(0xFFFFFFFFu, b0, 8 * t + 4 + tt),
            __shfl_sync(0xFFFFFFFFu, b1, 8 * t + 4 + tt)};
        for (int h = 0; h < 2; ++h) {
            const int block = 2 * h + (tt >> 1);
            const float sr = decode_e4m3(static_cast<uint8_t>((s_row >> (8 * block)) & 0xFFu));
            const float sr8 = decode_e4m3(static_cast<uint8_t>((s_row8 >> (8 * block)) & 0xFFu));
            const float sc0 = decode_e4m3(static_cast<uint8_t>((s_col0 >> (8 * block)) & 0xFFu));
            const float sc1 = decode_e4m3(static_cast<uint8_t>((s_col1 >> (8 * block)) & 0xFFu));
            for (int e = 0; e < 8; ++e) {
                const float x0 = decode_e2m1(ar[h] >> (4 * e)) * sr;
                const float x1 = decode_e2m1(ar8[h] >> (4 * e)) * sr8;
                const float w0 = decode_e2m1(bc0[h] >> (4 * e)) * sc0;
                const float w1 = decode_e2m1(bc1[h] >> (4 * e)) * sc1;
                d[0] = fmaf(x0, w0, d[0]);
                d[1] = fmaf(x0, w1, d[1]);
                d[2] = fmaf(x1, w0, d[2]);
                d[3] = fmaf(x1, w1, d[3]);
            }
        }
    }
#endif
}

struct HwRawTile {
    uint4 x_raw[2][2];  // 2 group-16 blocks/thread (row0, row0+64) x 2 uint4 (16 bf16/fp16)
    uint4 w_raw;        // 1 half-row of W (32 nibbles = 16 B)
    uint32_t ws_raw;    // 4 UE4M3 weight scales (valid for tid < 128)
    bool x_valid[2];
};

__device__ __forceinline__ uint4 load_unaligned_16b_zero_pad(
    const uint8_t* base,
    int avail_bytes) {
    uint32_t words[4] = {0u, 0u, 0u, 0u};
    const int count = avail_bytes < 16 ? avail_bytes : 16;
    for (int i = 0; i < count; ++i) {
        words[i >> 2] |= static_cast<uint32_t>(__ldg(base + i)) << ((i & 3) * 8);
    }
    return make_uint4(words[0], words[1], words[2], words[3]);
}

__device__ __forceinline__ void fetch_hw_raw_tile(
    HwRawTile& raw,
    const void* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ w_scale,
    int block_m,
    int block_n,
    int k0,
    int m,
    int n,
    int k,
    int num_blocks_k,
    bool x_aligned16,
    bool w_aligned16,
    bool ws_aligned4,
    int tid) {
    // 1. Fetch A [128, 64] BF16/FP16: 4 threads/row x 2 rows/thread = 512 group-16 blocks.
    const int a_row_base = tid >> 2;  // 0..63
    const int a_blk = tid & 3;        // 0..3 (k offset 0, 16, 32, 48)
    const int gk_a = k0 + (a_blk << 4);
#pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        const int gm = block_m + a_row_base + ri * 64;
        const bool ok = (gm < m) && (gk_a < k);
        raw.x_valid[ri] = ok;
        if (ok) {
            const uint8_t* src = static_cast<const uint8_t*>(x) +
                (static_cast<int64_t>(gm) * k + gk_a) * 2;
            if (x_aligned16) {
                const uint4* p = reinterpret_cast<const uint4*>(src);
                raw.x_raw[ri][0] = __ldg(p);
                raw.x_raw[ri][1] = __ldg(p + 1);
            } else {
                raw.x_raw[ri][0] = load_unaligned_16b_zero_pad(src, 16);
                raw.x_raw[ri][1] = load_unaligned_16b_zero_pad(src + 16, 16);
            }
        } else {
            raw.x_raw[ri][0] = make_uint4(0u, 0u, 0u, 0u);
            raw.x_raw[ri][1] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    // 2. Fetch W [128, 64] packed E2M1 (4096 B = 256 x 16 B): 2 threads/row (32 nibbles each).
    const int b_row = tid >> 1;      // 0..127
    const int b_half = tid & 1;      // 0 or 1 (k offset 0 or 32)
    const int gn = block_n + b_row;
    const int gk_b = k0 + (b_half << 5);
    if (gn < n && gk_b < k) {
        const uint8_t* w_ptr = w + static_cast<int64_t>(gn) * (k >> 1) + (gk_b >> 1);
        if (w_aligned16 && (gk_b + 32 <= k)) {
            raw.w_raw = __ldg(reinterpret_cast<const uint4*>(w_ptr));
        } else {
            const int avail_bytes = (k - gk_b) >> 1;
            raw.w_raw = load_unaligned_16b_zero_pad(w_ptr, avail_bytes);
        }
    } else {
        raw.w_raw = make_uint4(0u, 0u, 0u, 0u);
    }

    // 3. Fetch w_scale [128, 4] UE4M3 (512 B = 128 x uint32_t): threads 0..127.
    if (tid < kHwBn) {
        const int gn_s = block_n + tid;
        const int blk0 = k0 >> 4;
        if (gn_s < n && blk0 < num_blocks_k) {
            const uint8_t* ws_ptr = w_scale + static_cast<int64_t>(gn_s) * num_blocks_k + blk0;
            if (ws_aligned4 && (blk0 + 4 <= num_blocks_k)) {
                raw.ws_raw = __ldg(reinterpret_cast<const uint32_t*>(ws_ptr));
            } else {
                const int avail = num_blocks_k - blk0;
                const int count = avail < 4 ? avail : 4;
                uint32_t packed = 0u;
                for (int i = 0; i < count; ++i) {
                    packed |= static_cast<uint32_t>(__ldg(ws_ptr + i)) << (i * 8);
                }
                raw.ws_raw = packed;
            }
        } else {
            raw.ws_raw = 0u;
        }
    }
}

template <bool XHalf>
__device__ __forceinline__ void commit_hw_raw_tile(
    const HwRawTile& raw,
    int stage,
    uint32_t (&smem_a_q)[2][kHwBm][kHwRowWords],
    uint32_t (&smem_a_s)[2][kHwBm],
    uint32_t (&smem_b_q)[2][kHwBn][kHwRowWords],
    uint32_t (&smem_b_s)[2][kHwBn],
    int tid,
    int lane) {
    // 1. Dynamically quantize A [128, 64] -> E2M1 + UE4M3 into XOR-swizzled SMEM.
    const int a_row_base = tid >> 2;  // 0..63
    const int a_blk = tid & 3;        // 0..3
    const int lane_group = lane & ~3;
#pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        const int row_local = a_row_base + ri * 64;
        uint8_t s8 = 0u;
        uint2 q_packed = make_uint2(0u, 0u);
        if (raw.x_valid[ri]) {
            float v[16];
            const float2 f0 = raw32_to_float2<XHalf>(raw.x_raw[ri][0].x);
            const float2 f1 = raw32_to_float2<XHalf>(raw.x_raw[ri][0].y);
            const float2 f2 = raw32_to_float2<XHalf>(raw.x_raw[ri][0].z);
            const float2 f3 = raw32_to_float2<XHalf>(raw.x_raw[ri][0].w);
            const float2 f4 = raw32_to_float2<XHalf>(raw.x_raw[ri][1].x);
            const float2 f5 = raw32_to_float2<XHalf>(raw.x_raw[ri][1].y);
            const float2 f6 = raw32_to_float2<XHalf>(raw.x_raw[ri][1].z);
            const float2 f7 = raw32_to_float2<XHalf>(raw.x_raw[ri][1].w);
            v[0] = f0.x;  v[1] = f0.y;  v[2] = f1.x;  v[3] = f1.y;
            v[4] = f2.x;  v[5] = f2.y;  v[6] = f3.x;  v[7] = f3.y;
            v[8] = f4.x;  v[9] = f4.y;  v[10] = f5.x; v[11] = f5.y;
            v[12] = f6.x; v[13] = f6.y; v[14] = f7.x; v[15] = f7.y;

            float amax = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                amax = fmaxf(amax, fabsf(v[i]));
            }
            if (amax > 0.0f) {
                const float s = fminf(fmaxf(amax * (1.0f / 6.0f), kUe4m3ScaleFloor), 448.0f);
                const __nv_fp8_storage_t s_fp8 =
                    __nv_cvt_float_to_fp8(s, __NV_SATFINITE, __NV_E4M3);
                s8 = static_cast<uint8_t>(s_fp8);
                const float s_q =
                    __half2float(__half(__nv_cvt_fp8_to_halfraw(s_fp8, __NV_E4M3)));
                const float inv_s = __frcp_rn(s_q);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    v[i] *= inv_s;
                }
                q_packed.x = pack_e2m1_x8(&v[0]);
                q_packed.y = pack_e2m1_x8(&v[8]);
            }
        }
        // XOR swizzle: `col_u32 ^ (row & 4)` swaps lower/upper 16B halves on rows with bit 2 set.
        const int swiz_word = (a_blk * 2) ^ (row_local & 4);
        *reinterpret_cast<uint2*>(&smem_a_q[stage][row_local][swiz_word]) = q_packed;

        // Pack 4 consecutive UE4M3 scale bytes of `row_local` via warp shuffle (1 u32 store/row).
        const uint32_t s_u32 = static_cast<uint32_t>(s8);
        const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, s_u32, lane_group | 0);
        const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, s_u32, lane_group | 1);
        const uint32_t s2 = __shfl_sync(0xFFFFFFFFu, s_u32, lane_group | 2);
        const uint32_t s3 = __shfl_sync(0xFFFFFFFFu, s_u32, lane_group | 3);
        if (a_blk == 0) {
            smem_a_s[stage][row_local] = s0 | (s1 << 8u) | (s2 << 16u) | (s3 << 24u);
        }
    }

    // 2. Commit W [128, 64] packed E2M1 into XOR-swizzled SMEM (16-byte aligned uint4 store).
    const int b_row = tid >> 1;
    const int b_half = tid & 1;
    const int swiz_half = b_half ^ ((b_row & 4) >> 2);
    *reinterpret_cast<uint4*>(&smem_b_q[stage][b_row][swiz_half * 4]) = raw.w_raw;

    // 3. Commit w_scale [128] packed UE4M3x4 into SMEM.
    if (tid < kHwBn) {
        smem_b_s[stage][tid] = raw.ws_raw;
    }
}

template <int Sub>
__device__ __forceinline__ void mma_n_subtile_pair(
    float (&acc)[2][8][4],
    const uint4 (&a_frag)[2],
    uint32_t sa,
    uint32_t sb,
    int ng,
    int stage,
    const uint32_t (&smem_b_q)[2][kHwBn][kHwRowWords],
    int warp_n,
    int g,
    int t) {
    const int ni = ng * 4 + Sub;
    const int nr = warp_n + ni * 8 + g;
    const int bc0 = t ^ (nr & 4);
    const int bc1 = (4 + t) ^ (nr & 4);
    const uint32_t b0 = smem_b_q[stage][nr][bc0];
    const uint32_t b1 = smem_b_q[stage][nr][bc1];
    mma_m16n8k64_nvfp4<0, Sub>(acc[0][ni], a_frag[0], b0, b1, sa, sb);
    mma_m16n8k64_nvfp4<1, Sub>(acc[1][ni], a_frag[1], b0, b1, sa, sb);
}

__device__ __forceinline__ void compute_hw_smem_tile(
    float (&acc)[2][8][4],
    int stage,
    const uint32_t (&smem_a_q)[2][kHwBm][kHwRowWords],
    const uint32_t (&smem_a_s)[2][kHwBm],
    const uint32_t (&smem_b_q)[2][kHwBn][kHwRowWords],
    const uint32_t (&smem_b_s)[2][kHwBn],
    int warp_m,
    int warp_n,
    int g,
    int t) {
    // 1 `uint32_t` per lane holds UE4M3x4 scales for all 32 M-rows (ida=0,1): zero bank conflicts.
    const int sa_row = warp_m + ((t >> 1) * 16) + ((t & 1) * 8) + g;
    const uint32_t sa = smem_a_s[stage][sa_row];

    uint4 a_frag[2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = warp_m + mi * 16 + g;
        const int r1 = r0 + 8;  // Note: (r1 & 4) == (r0 & 4)
        const int c0 = t ^ (r0 & 4);
        const int c1 = (4 + t) ^ (r0 & 4);
        a_frag[mi].x = smem_a_q[stage][r0][c0];
        a_frag[mi].y = smem_a_q[stage][r1][c0];
        a_frag[mi].z = smem_a_q[stage][r0][c1];
        a_frag[mi].w = smem_a_q[stage][r1][c1];
    }

    // 2 `uint32_t` per lane hold UE4M3x4 scales for all 64 N-cols (idb=0..3 x 2 groups).
    const uint32_t sb0 = smem_b_s[stage][warp_n + t * 8 + g];
    const uint32_t sb1 = smem_b_s[stage][warp_n + 32 + t * 8 + g];

    mma_n_subtile_pair<0>(acc, a_frag, sa, sb0, 0, stage, smem_b_q, warp_n, g, t);
    mma_n_subtile_pair<1>(acc, a_frag, sa, sb0, 0, stage, smem_b_q, warp_n, g, t);
    mma_n_subtile_pair<2>(acc, a_frag, sa, sb0, 0, stage, smem_b_q, warp_n, g, t);
    mma_n_subtile_pair<3>(acc, a_frag, sa, sb0, 0, stage, smem_b_q, warp_n, g, t);

    mma_n_subtile_pair<0>(acc, a_frag, sa, sb1, 1, stage, smem_b_q, warp_n, g, t);
    mma_n_subtile_pair<1>(acc, a_frag, sa, sb1, 1, stage, smem_b_q, warp_n, g, t);
    mma_n_subtile_pair<2>(acc, a_frag, sa, sb1, 1, stage, smem_b_q, warp_n, g, t);
    mma_n_subtile_pair<3>(acc, a_frag, sa, sb1, 1, stage, smem_b_q, warp_n, g, t);
}

template <bool XHalf, bool OutHalf>
__global__ void __launch_bounds__(kHwThreads, 2) nvfp4_gemm_sm120_hw_kernel(
    const void* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ w_scale,
    const float* __restrict__ w_scale_2,
    const void* __restrict__ bias,
    void* __restrict__ out,
    int m,
    int n,
    int k) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    // 18 KiB double-buffered shared memory (16-byte aligned for vectorized uint2/uint4 access).
    __shared__ alignas(16) uint32_t smem_a_q[2][kHwBm][kHwRowWords];
    __shared__ alignas(16) uint32_t smem_b_q[2][kHwBn][kHwRowWords];
    __shared__ alignas(16) uint32_t smem_a_s[2][kHwBm];
    __shared__ alignas(16) uint32_t smem_b_s[2][kHwBn];

    // Grouped CTA swizzle (`kGroupM=8`) maximizes L2 weight reuse across concurrent SMs.
    constexpr int kGroupM = 8;
    const int grid_n = static_cast<int>(gridDim.x);
    const int grid_m = static_cast<int>(gridDim.y);
    const int tile_id = static_cast<int>(blockIdx.y) * grid_n + static_cast<int>(blockIdx.x);
    const int tiles_per_group = kGroupM * grid_n;
    const int group_idx = tile_id / tiles_per_group;
    const int first_m = group_idx * kGroupM;
    const int group_size_m = (grid_m - first_m < kGroupM) ? (grid_m - first_m) : kGroupM;
    const int in_group = tile_id - group_idx * tiles_per_group;
    const int tile_m = first_m + (in_group % group_size_m);
    const int tile_n = in_group / group_size_m;

    const int block_m = tile_m * kHwBm;
    const int block_n = tile_n * kHwBn;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int warp_m = (warp_id >> 1) * 32;  // 0, 32, 64, 96
    const int warp_n = (warp_id & 1) * 64;   // 0, 64

    const int num_blocks_k = k >> 4;
    const int num_k_tiles = (k + kHwBk - 1) / kHwBk;
    const bool x_aligned16 = (reinterpret_cast<uintptr_t>(x) & 15u) == 0u;
    const bool w_aligned16 = ((k & 31) == 0) && ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u);
    const bool ws_aligned4 =
        ((num_blocks_k & 3) == 0) && ((reinterpret_cast<uintptr_t>(w_scale) & 3u) == 0u);

    float acc[2][8][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    HwRawTile next_raw;
    fetch_hw_raw_tile(next_raw, x, w, w_scale, block_m, block_n, 0, m, n, k, num_blocks_k,
                      x_aligned16, w_aligned16, ws_aligned4, tid);
    commit_hw_raw_tile<XHalf>(next_raw, 0, smem_a_q, smem_a_s, smem_b_q, smem_b_s, tid, lane);
    __syncthreads();

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (kt + 1 < num_k_tiles);
        if (has_next) {
            fetch_hw_raw_tile(next_raw, x, w, w_scale, block_m, block_n, (kt + 1) * kHwBk,
                              m, n, k, num_blocks_k, x_aligned16, w_aligned16, ws_aligned4, tid);
        }
        compute_hw_smem_tile(acc, cur, smem_a_q, smem_a_s, smem_b_q, smem_b_s,
                             warp_m, warp_n, g, t);
        if (has_next) {
            commit_hw_raw_tile<XHalf>(next_raw, nxt, smem_a_q, smem_a_s, smem_b_q, smem_b_s,
                                      tid, lane);
            __syncthreads();
        }
    }

    // Epilogue: multiply by global FP32 `w_scale_2[0]`, add optional `bias[n]`, store BF16/FP16.
    const float g_scale = __ldg(w_scale_2);
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        const int c0 = block_n + warp_n + ni * 8 + t * 2;
        const int c1 = c0 + 1;
        const float b0 = (bias != nullptr && c0 < n) ? load_elem_f32<OutHalf>(bias, c0) : 0.0f;
        const float b1 = (bias != nullptr && c1 < n) ? load_elem_f32<OutHalf>(bias, c1) : 0.0f;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = block_m + warp_m + mi * 16 + g;
            const int r1 = r0 + 8;
            const float d0 = fmaf(acc[mi][ni][0], g_scale, b0);
            const float d1 = fmaf(acc[mi][ni][1], g_scale, b1);
            const float d2 = fmaf(acc[mi][ni][2], g_scale, b0);
            const float d3 = fmaf(acc[mi][ni][3], g_scale, b1);
            if (r0 < m) {
                const int64_t idx0 = static_cast<int64_t>(r0) * n + c0;
                if (c1 < n && (idx0 & 1) == 0) {
                    store_elem2_f32<OutHalf>(out, idx0, d0, d1);
                } else {
                    if (c0 < n) {
                        store_elem_f32<OutHalf>(out, idx0, d0);
                    }
                    if (c1 < n) {
                        store_elem_f32<OutHalf>(out, idx0 + 1, d1);
                    }
                }
            }
            if (r1 < m) {
                const int64_t idx1 = static_cast<int64_t>(r1) * n + c0;
                if (c1 < n && (idx1 & 1) == 0) {
                    store_elem2_f32<OutHalf>(out, idx1, d2, d3);
                } else {
                    if (c0 < n) {
                        store_elem_f32<OutHalf>(out, idx1, d2);
                    }
                    if (c1 < n) {
                        store_elem_f32<OutHalf>(out, idx1 + 1, d3);
                    }
                }
            }
        }
    }
#else
    (void)x; (void)w; (void)w_scale; (void)w_scale_2; (void)bias; (void)out; (void)m; (void)n; (void)k;
#endif
}

// ============================================================================
// 3. SM80+ Fallback Tensor Core `mma.sync.aligned.m16n8k16` Tiled NVFP4 GEMM (M > 8)
//    Block tile: BM=64, BN=64, BK=32; 4 warps (2x2), each warp owns 32x32 via 2x4 m16n8k16.
//    On-the-fly register dequantization of E2M1 + E4M3 group-16 block scales into SMEM.
// ============================================================================

constexpr int kBm = 64;
constexpr int kBn = 64;
constexpr int kBk = 32;
constexpr int kSmemStride = kBk + 8;  // 40 x u16 (80 bytes) avoids 32-bank conflicts

template <bool MmaHalf>
__device__ __forceinline__ void mma_m16n8k16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (MmaHalf) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1;
#endif
}

template <bool XHalf, bool OutHalf>
__global__ void nvfp4_gemm_mma_kernel(
    const void* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ w_scale,
    const float* __restrict__ w_scale_2,
    const void* __restrict__ bias,
    void* __restrict__ out,
    int m,
    int n,
    int k) {
    __shared__ uint16_t smem_a[kBm][kSmemStride];
    __shared__ uint16_t smem_b[kBn][kSmemStride];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (warp_id >> 1) * 32;  // 0 or 32
    const int warp_n = (warp_id & 1) * 32;   // 0 or 32
    const int group_id = lane >> 2;          // 0..7
    const int tid_in_grp = lane & 3;         // 0..3

    const int block_m = static_cast<int>(blockIdx.y) * kBm;
    const int block_n = static_cast<int>(blockIdx.x) * kBn;
    const float g_scale = w_scale_2[0];
    const int num_blocks_k = k >> 4;

    // 2 (M-subtiles of 16) x 4 (N-subtiles of 8) x 4 accumulators per thread = 32 floats
    float acc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    for (int k0 = 0; k0 < k; k0 += kBk) {
        // Load A tile [64, 32] (128 threads x 16 elements = 2048 elements).
        {
            const int row_local = tid >> 1;          // 0..63
            const int col_local = (tid & 1) << 4;    // 0 or 16
            const int gm = block_m + row_local;
            const int gk_base = k0 + col_local;
            if (gm < m && gk_base + 16 <= k) {
                const uint16_t* src = static_cast<const uint16_t*>(x)
                    + static_cast<int64_t>(gm) * k + gk_base;
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    smem_a[row_local][col_local + i] = src[i];
                }
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const int gk = gk_base + i;
                    smem_a[row_local][col_local + i] =
                        (gm < m && gk < k)
                            ? load_elem_raw16<XHalf>(x, static_cast<int64_t>(gm) * k + gk)
                            : static_cast<uint16_t>(0u);
                }
            }
        }

        // Load & dequantize B tile [64, 32] (128 threads x 1 group-16 block each = 2048 weights).
        {
            const int row_local = tid >> 1;          // 0..63 (output channel offset)
            const int blk_local = tid & 1;           // 0 or 1 (which 16-elem half of BK=32)
            const int col_local = blk_local << 4;    // 0 or 16
            const int gn = block_n + row_local;
            const int gk_base = k0 + col_local;
            if (gn < n && gk_base < k) {
                const int blk_idx = gk_base >> 4;
                const float eff_scale =
                    decode_e4m3(w_scale[static_cast<int64_t>(gn) * num_blocks_k + blk_idx]) * g_scale;
                const uint8_t* wb = w + static_cast<int64_t>(gn) * (k >> 1) + (gk_base >> 1);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint8_t packed = wb[i];
                    const float v0 = decode_e2m1(packed & 0x0Fu) * eff_scale;
                    const float v1 = decode_e2m1(packed >> 4u) * eff_scale;
                    smem_b[row_local][col_local + 2 * i] = f32_to_raw16<XHalf>(v0);
                    smem_b[row_local][col_local + 2 * i + 1] = f32_to_raw16<XHalf>(v1);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    smem_b[row_local][col_local + i] = 0u;
                }
            }
        }

        __syncthreads();

        // Execute 2 K-steps of m16n8k16 across BK=32.
#pragma unroll
        for (int ks = 0; ks < kBk; ks += 16) {
            uint32_t a_frag[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r0 = warp_m + mi * 16 + group_id;
                const int r1 = r0 + 8;
                const int c0 = ks + tid_in_grp * 2;
                const int c1 = c0 + 8;
                a_frag[mi][0] = static_cast<uint32_t>(smem_a[r0][c0])
                              | (static_cast<uint32_t>(smem_a[r0][c0 + 1]) << 16u);
                a_frag[mi][1] = static_cast<uint32_t>(smem_a[r1][c0])
                              | (static_cast<uint32_t>(smem_a[r1][c0 + 1]) << 16u);
                a_frag[mi][2] = static_cast<uint32_t>(smem_a[r0][c1])
                              | (static_cast<uint32_t>(smem_a[r0][c1 + 1]) << 16u);
                a_frag[mi][3] = static_cast<uint32_t>(smem_a[r1][c1])
                              | (static_cast<uint32_t>(smem_a[r1][c1 + 1]) << 16u);
            }

            uint32_t b_frag[4][2];
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int nr = warp_n + ni * 8 + group_id;
                const int c0 = ks + tid_in_grp * 2;
                const int c1 = c0 + 8;
                b_frag[ni][0] = static_cast<uint32_t>(smem_b[nr][c0])
                              | (static_cast<uint32_t>(smem_b[nr][c0 + 1]) << 16u);
                b_frag[ni][1] = static_cast<uint32_t>(smem_b[nr][c1])
                              | (static_cast<uint32_t>(smem_b[nr][c1 + 1]) << 16u);
            }

#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    mma_m16n8k16_f32<XHalf>(
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                        a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                        b_frag[ni][0], b_frag[ni][1]);
                }
            }
        }

        __syncthreads();
    }

    // Store output tile [BM, BN] with optional bias epilogue.
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = block_m + warp_m + mi * 16 + group_id;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = block_n + warp_n + ni * 8 + tid_in_grp * 2;
            const int c1 = c0 + 1;
            const float b0 = (bias != nullptr && c0 < n) ? load_elem_f32<OutHalf>(bias, c0) : 0.0f;
            const float b1 = (bias != nullptr && c1 < n) ? load_elem_f32<OutHalf>(bias, c1) : 0.0f;
            if (r0 < m) {
                if (c0 < n) {
                    store_elem_f32<OutHalf>(
                        out, static_cast<int64_t>(r0) * n + c0, acc[mi][ni][0] + b0);
                }
                if (c1 < n) {
                    store_elem_f32<OutHalf>(
                        out, static_cast<int64_t>(r0) * n + c1, acc[mi][ni][1] + b1);
                }
            }
            if (r1 < m) {
                if (c0 < n) {
                    store_elem_f32<OutHalf>(
                        out, static_cast<int64_t>(r1) * n + c0, acc[mi][ni][2] + b0);
                }
                if (c1 < n) {
                    store_elem_f32<OutHalf>(
                        out, static_cast<int64_t>(r1) * n + c1, acc[mi][ni][3] + b1);
                }
            }
        }
    }
}

// ============================================================================
// 4. Runtime Dispatch & `STRASSEN_NVFP4_HW=1|0` A/B Control (Zero Alloc, Graph Safe)
// ============================================================================

// -1 = read env once; 0 = force SW LUT fallback; 1 = enable HW FP4 when SM120a/SM121a binary loaded.
std::atomic<int> g_hw_mode_override{-1};
std::atomic<int> g_cached_env_hw{-1};
std::atomic<int> g_cached_sm120_binary{-1};

bool read_env_hw_default() {
    int cached = g_cached_env_hw.load(std::memory_order_acquire);
    if (cached >= 0) {
        return cached != 0;
    }
    bool enabled = true;
#ifdef _WIN32
    char* val = nullptr;
    size_t len = 0;
    if (_dupenv_s(&val, &len, "STRASSEN_NVFP4_HW") == 0 && val != nullptr) {
        if (val[0] == '0' && val[1] == '\0') {
            enabled = false;
        }
        std::free(val);
    }
#else
    const char* val = std::getenv("STRASSEN_NVFP4_HW");
    if (val != nullptr && val[0] == '0' && val[1] == '\0') {
        enabled = false;
    }
#endif
    g_cached_env_hw.store(enabled ? 1 : 0, std::memory_order_release);
    return enabled;
}

bool sm120_hw_binary_available() {
    int cached = g_cached_sm120_binary.load(std::memory_order_acquire);
    if (cached >= 0) {
        return cached != 0;
    }
    // Check both compiled binary architecture AND live device CC == 12.x (`sm_120a`/`sm_121a`).
    // Both queries are host-side driver metadata reads (zero allocations, CUDA Graph safe).
    int dev = 0;
    int major = 0;
    int minor = 0;
    bool ok = false;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
        major == 12 && (minor == 0 || minor == 1)) {
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, nvfp4_gemm_sm120_hw_kernel<false, false>) == cudaSuccess &&
            (attr.binaryVersion == 120 || attr.binaryVersion == 121)) {
            ok = true;
        }
    }
    g_cached_sm120_binary.store(ok ? 1 : 0, std::memory_order_release);
    return ok;
}

bool should_use_sm120_hw() {
    const int ov = g_hw_mode_override.load(std::memory_order_acquire);
    if (ov == 0) {
        return false;
    }
    if (ov < 0 && !read_env_hw_default()) {
        return false;
    }
    return sm120_hw_binary_available();
}

template <bool XHalf, bool OutHalf>
cudaError_t launch_nvfp4_gemm(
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
    if (m <= 8) {
        const unsigned int blocks = static_cast<unsigned int>((n + 3) / 4);
        nvfp4_gemv_kernel<XHalf, OutHalf><<<blocks, 128, 0, stream>>>(
            x, w, w_scale, w_scale_2, bias, out, m, n, k);
        return cudaGetLastError();
    }
    if (should_use_sm120_hw()) {
        const dim3 grid(
            static_cast<unsigned int>((n + kHwBn - 1) / kHwBn),
            static_cast<unsigned int>((m + kHwBm - 1) / kHwBm),
            1u);
        nvfp4_gemm_sm120_hw_kernel<XHalf, OutHalf><<<grid, kHwThreads, 0, stream>>>(
            x, w, w_scale, w_scale_2, bias, out, m, n, k);
        return cudaGetLastError();
    }
    const dim3 grid(
        static_cast<unsigned int>((n + kBn - 1) / kBn),
        static_cast<unsigned int>((m + kBm - 1) / kBm),
        1u);
    nvfp4_gemm_mma_kernel<XHalf, OutHalf><<<grid, 128, 0, stream>>>(
        x, w, w_scale, w_scale_2, bias, out, m, n, k);
    return cudaGetLastError();
}

}  // namespace
}  // namespace strassen_nvfp4

extern "C" {

// Optional A/B control for Rule 17 benchmarking: mode < 0 resets to `STRASSEN_NVFP4_HW` env,
// mode == 0 forces SW LUT fallback, mode > 0 enables SM120a/SM121a hardware FP4 Tensor Cores.
STRASSEN_EXPORT int strassen_nvfp4_set_hw_mode(int mode) {
    const int norm = (mode < 0) ? -1 : (mode == 0 ? 0 : 1);
    strassen_nvfp4::g_hw_mode_override.store(norm, std::memory_order_release);
    return static_cast<int>(cudaSuccess);
}

// Returns 1 if the current GPU + compiled binary support the SM120a/SM121a hardware FP4 path, else 0.
STRASSEN_EXPORT int strassen_nvfp4_hw_available() {
    return strassen_nvfp4::sm120_hw_binary_available() ? 1 : 0;
}

STRASSEN_EXPORT int strassen_nvfp4_gemm(
    const void* x,
    bool x_half,
    const uint8_t* w,
    const uint8_t* w_scale,
    const float* w_scale_2,
    const void* bias,
    void* out,
    bool out_half,
    int m,
    int n,
    int k,
    cudaStream_t stream) {
    if (m < 0 || n < 0 || k < 0 || (k % 16) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (m == 0 || n == 0 || k == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (x == nullptr || w == nullptr || w_scale == nullptr || w_scale_2 == nullptr ||
        out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t err;
    if (!x_half && !out_half) {
        err = strassen_nvfp4::launch_nvfp4_gemm<false, false>(
            x, w, w_scale, w_scale_2, bias, out, m, n, k, stream);
    } else if (x_half && out_half) {
        err = strassen_nvfp4::launch_nvfp4_gemm<true, true>(
            x, w, w_scale, w_scale_2, bias, out, m, n, k, stream);
    } else if (!x_half && out_half) {
        err = strassen_nvfp4::launch_nvfp4_gemm<false, true>(
            x, w, w_scale, w_scale_2, bias, out, m, n, k, stream);
    } else {
        err = strassen_nvfp4::launch_nvfp4_gemm<true, false>(
            x, w, w_scale, w_scale_2, bias, out, m, n, k, stream);
    }
    return static_cast<int>(err);
}

}  // extern "C"
