// SPDX-License-Identifier: Apache-2.0
// Plain block-scaled NVFP4 (E2M1 group-16 + E4M3 block scale + global FP32 scale_2) GEMM/GEMV
// backend (`strassen_nvfp4_gemm`), with zero raw CUDA allocations and 100% CUDA Graph capture
// compatibility across Blackwell (`sm_100`/`sm_103`/`sm_120`/`sm_121`) and SM80+ fallback cards.
//
// Weight encoding (verified verbatim against `crates/tensorfs/src/format/decode/nvfp4.rs` & `elem.rs`):
// - `w`: `[N, K / 2]` uint8 packed E2M1 nibbles (`low_first`: even col = `byte & 0x0F`, odd = `byte >> 4`).
// - `w_scale`: `[N, K / 16]` FP8 E4M3 per-16-element block scale.
// - `w_scale_2`: `[1]` global FP32 tensor scale (`multiply` convention).
// - Effective weight: `e2m1(nibble) * e4m3(w_scale[n, k / 16]) * w_scale_2[0]`.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#ifdef _WIN32
#define STRASSEN_EXPORT __declspec(dllexport)
#else
#define STRASSEN_EXPORT __attribute__((visibility("default")))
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

    const float g_scale = w_scale_2[0];
    const int num_blocks = k >> 4;  // K / 16 (validated divisible by 16)
    const uint8_t* w_row = w + static_cast<int64_t>(row_n) * (k >> 1);
    const uint8_t* ws_row = w_scale + static_cast<int64_t>(row_n) * num_blocks;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int blk = lane; blk < num_blocks; blk += 32) {
        const float eff_scale = decode_e4m3(ws_row[blk]) * g_scale;
        const int k_base = blk << 4;
        const uint8_t* wb = w_row + (blk << 3);

        // Decode 16 weights for this group-16 block into registers once, reuse across all `m` rows.
        float w16[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint8_t packed = wb[i];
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
// 2. Tensor Core `mma.sync.aligned.m16n8k16` Tiled NVFP4 GEMM (M > 8)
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
        // Each thread loads 16 consecutive elements (half a row of BK=32) for coalesced access.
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
        // Each thread decodes exactly 1 group-16 block (8 packed bytes + 1 E4M3 scale byte)!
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
