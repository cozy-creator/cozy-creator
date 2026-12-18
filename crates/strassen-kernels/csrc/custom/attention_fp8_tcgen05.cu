// SPDX-License-Identifier: Apache-2.0
// Greenfield Class-C (`sm_100a` B200 / `sm_103a` B300) Native Blackwell `tcgen05` FP8 Attention:
// - `Fp8Tcgen05`: Hadamard-128 rotated E4M3fn Q/K (`amax / 440.0f`) + pre-transposed per-channel
//   E4M3fn V (`amax / 440.0f`) executed on 5th-gen `tcgen05.mma.cta_group::1.kind::f8f6f4` with
//   TMEM accumulators and exact FP32 online softmax (`128x128` tile, 1 query row/thread).
// - `BlockSparseFp8Tcgen05`: `64x64` block-sparse routing pooled `4x2` onto `256x128` super-tiles, exact
//   super-tile `tcgen05` FP8 pass, followed by Tensor-Core `128x128` approximate-block LSE merge
//   (`sol_approx_merge_tc.cu`), with native `q_start_row` prefix-skip.
//
// Hardware safety invariant: STRICTLY ZERO INT8 MMA instructions (100% legal on `sm_103a` B300).
// Compiled WITHOUT `--use_fast_math`.

#include "attention_common.cuh"

#include <atomic>

namespace strassen_attn {
namespace {

constexpr int kTcgen05Warps = 4;
constexpr int kTcgen05Threads = kTcgen05Warps * kWarpSize;  // 128 threads = 128 TMEM datapaths
constexpr int kTcgen05TmemCols = 256;                       // 128 cols S + 128 cols PV
constexpr size_t kBlackwellSmemBytes = 66560;               // 4 x 16K tiles + 512B v_scale + mbar

#if defined(__CUDA_ARCH__) &&                                                      \
    ((__CUDA_ARCH__ == 1000 && defined(__CUDA_ARCH_FEAT_SM100_ALL)) ||             \
     (__CUDA_ARCH__ == 1030 && defined(__CUDA_ARCH_FEAT_SM103_ALL)))

// Build 64-bit Blackwell UMMA shared-memory matrix descriptor (`Major::K`, SWIZZLE_128B).
// Requires `smem_ptr` 1024-byte aligned (guaranteed by `extern __shared__ __align__(1024)`)
// and populates `base_offset` at bits [49..51] so swizzled reads are self-contained.
__device__ __forceinline__ uint64_t make_umma_desc_sw128(const void* smem_ptr, uint32_t k_byte_off) {
    const uint32_t addr = smem_u32addr(smem_ptr) + k_byte_off;
    const uint64_t start = static_cast<uint64_t>((addr & 0x3FFFFu) >> 4);
    const uint64_t lbo = 1ull;          // 16B units (K-major swizzled)
    const uint64_t sbo = 64ull;         // (8 * 128B) >> 4 = 64
    const uint64_t version = 1ull;      // Blackwell SM100/SM103 descriptor version = 1
    const uint64_t base_offset = static_cast<uint64_t>((addr >> 7) & 7u);
    const uint64_t layout_sw128 = 2ull; // UMMA::LayoutType::SWIZZLE_128B = 2
    return start | (lbo << 16) | (sbo << 32) | (version << 46) | (base_offset << 49) |
           (layout_sw128 << 61);
}

// 32-bit Blackwell UMMA InstrDescriptor for M=128, N=128, K=32, E4M3 x E4M3 -> F32, K-major A & B.
// Bit layout (verbatim from CUTLASS `UMMA::InstrDescriptor`):
//   c_format_ = 1 (F32, bits 4..5), a_format_ = 0 (E4M3), b_format_ = 0 (E4M3),
//   a_major_ = 0 (K), b_major_ = 0 (K), n_dim_ = 16 (128 >> 3, bits 17..22),
//   m_dim_ = 8 (128 >> 4, bits 24..28), k_size_ = 0 (K=32).
constexpr uint32_t kUmmaIdescFp8M128N128 = (1u << 4) | (16u << 17) | (8u << 24);

__device__ __forceinline__ uint32_t elect_one_lane_sync() {
    uint32_t pred = 0;
    uint32_t laneid = 0;
    asm volatile(
        "{\n"
        ".reg .b32 %%rx;\n"
        ".reg .pred %%px;\n"
        "elect.sync %%rx|%%px, %2;\n"
        "@%%px mov.s32 %1, 1;\n"
        "mov.s32 %0, %%rx;\n"
        "}\n"
        : "+r"(laneid), "+r"(pred)
        : "r"(0xffffffffu));
    return pred;
}

__device__ __forceinline__ void tcgen05_alloc_1sm(uint32_t* s_tmem_dst, int num_cols) {
    const uint32_t dst_addr = smem_u32addr(s_tmem_dst);
    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n"
        :: "r"(dst_addr), "r"(num_cols)
        : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void tcgen05_dealloc_1sm(uint32_t tmem_base, int num_cols) {
    asm volatile(
        "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n"
        :: "r"(tmem_base), "r"(num_cols)
        : "memory");
}

__device__ __forceinline__ void tcgen05_mma_f8_ss_1sm(
    uint32_t tmem_c,
    uint64_t desc_a,
    uint64_t desc_b,
    uint32_t idesc,
    uint32_t scale_c) {
    const uint32_t mask[4] = {0u, 0u, 0u, 0u};
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, {%5, %6, %7, %8}, p;\n\t"
        "}\n"
        :: "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(scale_c),
           "r"(mask[0]), "r"(mask[1]), "r"(mask[2]), "r"(mask[3])
        : "memory");
}

__device__ __forceinline__ void tcgen05_commit_1sm(uint64_t* s_mbar) {
    const uint32_t bar_addr = smem_u32addr(s_mbar);
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
        :: "r"(bar_addr)
        : "memory");
}

__device__ __forceinline__ void mbarrier_init_cta(uint64_t* s_mbar, uint32_t arrive_count) {
    const uint32_t bar_addr = smem_u32addr(s_mbar);
    asm volatile(
        "mbarrier.init.shared::cta.b64 [%0], %1;\n"
        :: "r"(bar_addr), "r"(arrive_count)
        : "memory");
}

__device__ __forceinline__ void mbarrier_wait_parity(uint64_t* s_mbar, uint32_t phase) {
    const uint32_t bar_addr = smem_u32addr(s_mbar);
    constexpr uint32_t kSuspendTicks = 10000000u;
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "LAB_WAIT:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n\t"
        "@P1 bra DONE;\n\t"
        "bra LAB_WAIT;\n\t"
        "DONE:\n\t"
        "}\n"
        :: "r"(bar_addr), "r"(phase), "r"(kSuspendTicks)
        : "memory");
}

__device__ __forceinline__ void fence_proxy_async_cta() {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

__device__ __forceinline__ void fence_mbarrier_init_cluster() {
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}

__device__ __forceinline__ void tcgen05_fence_after_sync() {
    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
}

__device__ __forceinline__ void tcgen05_fence_before_sync() {
    asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
}

__device__ __forceinline__ void tcgen05_wait_ld() {
    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void tcgen05_ld_32x32b_x16_f32(uint32_t tmem_addr, float dst[16]) {
    uint32_t r[16];
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];\n"
        : "=r"(r[0]),  "=r"(r[1]),  "=r"(r[2]),  "=r"(r[3]),
          "=r"(r[4]),  "=r"(r[5]),  "=r"(r[6]),  "=r"(r[7]),
          "=r"(r[8]),  "=r"(r[9]),  "=r"(r[10]), "=r"(r[11]),
          "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15])
        : "r"(tmem_addr));
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        dst[i] = __uint_as_float(r[i]);
    }
}

__device__ __forceinline__ void load_128x128_u8_sw128_async(
    uint8_t* __restrict__ s_dst,
    const uint8_t* __restrict__ g_src,
    int64_t row_stride,
    int tid) {
    // 128 rows x 8 (16-byte) chunks = 1024 chunks -> 8 chunks/thread across 128 threads.
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int chunk = tid + i * kTcgen05Threads;
        const int r = chunk >> 3;
        const int col_bytes = (chunk & 7) << 4;
        cp_async_cg_16(
            s_dst + swizzle_128b(r, col_bytes),
            g_src + static_cast<int64_t>(r) * row_stride + col_bytes);
    }
}

#endif  // SM100A || SM103A

template <bool kSparse, bool kReturnLse>
__global__ void __launch_bounds__(kTcgen05Threads, 1) attention_fp8_tcgen05_kernel(
    const uint8_t* __restrict__ q_f8,
    const uint8_t* __restrict__ k_f8,
    const uint8_t* __restrict__ v_f8_t,
    const float* __restrict__ q_descale,
    const float* __restrict__ k_descale,
    const float* __restrict__ v_scale,
    const int32_t* __restrict__ pooled_counts,
    const int32_t* __restrict__ pooled_indices,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ lse_bh_tmp,
    float* __restrict__ lse_bsh_out,
    int heads,
    int seq_q,
    int seq_k,
    int q_start_row,
    int q_cta_start,
    int q_tiles_256,
    int k_tiles_128,
    int seq_q_pad,
    int seq_k_pad,
    int64_t o_seq_stride,
    float scale_log2) {
#if defined(__CUDA_ARCH__) &&                                                      \
    ((__CUDA_ARCH__ == 1000 && defined(__CUDA_ARCH_FEAT_SM100_ALL)) ||             \
     (__CUDA_ARCH__ == 1030 && defined(__CUDA_ARCH_FEAT_SM103_ALL)))
    extern __shared__ __align__(1024) uint8_t s_raw[];
    uint8_t* s_q = s_raw;
    uint8_t* s_k = s_raw + 16384;
    uint8_t* s_p = s_raw + 32768;
    uint8_t* s_v_t = s_raw + 49152;
    float* s_v_scale = reinterpret_cast<float*>(s_raw + 65536);
    uint64_t* s_mbar = reinterpret_cast<uint64_t*>(s_raw + 66048);
    uint32_t* s_tmem_addr = reinterpret_cast<uint32_t*>(s_raw + 66056);

    const int cta = blockIdx.x + q_cta_start;
    const int head = blockIdx.y;
    const int b = blockIdx.z;
    const int tid = threadIdx.x;  // 0..127 -> owns query row `q_cta_row + tid`
    const int warp = tid >> 5;    // 0..3
    const int64_t bh = static_cast<int64_t>(b) * heads + head;
    const int q_cta_row = cta * kCtaQ;
    const int g_row = q_cta_row + tid;

    // 1. Allocate 256 TMEM columns (128 S + 128 PV) and init CTA mbarrier.
    if (warp == 0) {
        tcgen05_alloc_1sm(s_tmem_addr, kTcgen05TmemCols);
    }
    if (tid == 0) {
        mbarrier_init_cta(s_mbar, 1u);
        fence_mbarrier_init_cluster();
    }
    s_v_scale[tid] = v_scale[bh * kHeadDim + tid];

    // Load Q_f8[128, 128] into 128B-swizzled smem (resident across all KV tiles).
    const uint8_t* q_f8_blk =
        q_f8 + (bh * static_cast<int64_t>(seq_q_pad) + q_cta_row) * kHeadDim;
    load_128x128_u8_sw128_async(s_q, q_f8_blk, kHeadDim, tid);
    cp_async_commit();
    cp_async_wait<0>();
    fence_proxy_async_cta();
    __syncthreads();

    const uint32_t tmem_base = *s_tmem_addr;
    const uint32_t tmem_s_row = tmem_base + (static_cast<uint32_t>(warp * 32) << 16);
    const uint32_t tmem_pv_row = tmem_s_row + 128u;
    uint32_t phase = 0u;

    const float dequant_scale_log2 = q_descale[bh] * k_descale[bh] * scale_log2;
    const uint8_t* k_f8_head = k_f8 + bh * static_cast<int64_t>(seq_k_pad) * kHeadDim;
    const uint8_t* v_f8_t_head =
        v_f8_t + bh * static_cast<int64_t>(kHeadDim) * static_cast<int64_t>(seq_k_pad);

    // Two adjacent 128-row CTAs share one 256-row super-tile `q_tile = cta / 2`.
    const int q_tile = cta >> 1;
    const int num_exact = kSparse ? pooled_counts[bh * q_tiles_256 + q_tile] : k_tiles_128;
    const int32_t* exact_row =
        kSparse ? (pooled_indices + (bh * q_tiles_256 + q_tile) * k_tiles_128) : nullptr;

    float m_row = -INFINITY;
    float l_row = 0.0f;
    float o_acc[kHeadDim];
#pragma unroll
    for (int d = 0; d < kHeadDim; ++d) {
        o_acc[d] = 0.0f;
    }

    // 2. Mainloop over 128-key tiles (`tcgen05.mma.cta_group::1.kind::f8f6f4` QK^T & PV).
    for (int step = 0; step < num_exact; ++step) {
        const int kt = kSparse ? exact_row[step] : step;
        const int k_start = kt * kCtaKBlackwell;

        load_128x128_u8_sw128_async(
            s_k, k_f8_head + static_cast<int64_t>(k_start) * kHeadDim, kHeadDim, tid);
        load_128x128_u8_sw128_async(
            s_v_t, v_f8_t_head + k_start, seq_k_pad, tid);
        cp_async_commit();
        cp_async_wait<0>();
        fence_proxy_async_cta();
        __syncthreads();

        // 2a. tcgen05 FP8 QK^T -> TMEM cols [0..127].
        if (warp == 0 && elect_one_lane_sync()) {
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint64_t desc_a = make_umma_desc_sw128(s_q, static_cast<uint32_t>(ks * 32));
                const uint64_t desc_b = make_umma_desc_sw128(s_k, static_cast<uint32_t>(ks * 32));
                tcgen05_mma_f8_ss_1sm(
                    tmem_base, desc_a, desc_b, kUmmaIdescFp8M128N128, (ks == 0) ? 0u : 1u);
            }
            tcgen05_commit_1sm(s_mbar);
        }
        mbarrier_wait_parity(s_mbar, phase);
        phase ^= 1u;
        tcgen05_fence_after_sync();

        // 2b. Stream row `tid` scores [0..127] from TMEM in 16-col chunks (2 passes) to keep
        //     live register pressure well below the 255-reg hardware cap (zero spilling).
        const bool partial_tile = (k_start + kCtaKBlackwell) > seq_k;
        float row_max = -INFINITY;
#pragma unroll
        for (int cg = 0; cg < 8; ++cg) {
            float s_chunk[16];
            tcgen05_ld_32x32b_x16_f32(tmem_s_row + static_cast<uint32_t>(cg * 16), s_chunk);
            tcgen05_wait_ld();
            const int c_base = cg * 16;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float val = (partial_tile && (k_start + c_base + i) >= seq_k)
                                      ? -INFINITY
                                      : (s_chunk[i] * dequant_scale_log2);
                row_max = fmaxf(row_max, val);
            }
        }

        const float m_new = fmaxf(m_row, row_max);
        const float alpha =
            (m_row == -INFINITY || m_new == -INFINITY) ? 0.0f : fast_exp2_f32(m_row - m_new);
        float p_sum = 0.0f;

        // Pass 2: reload 16-col chunks from TMEM, compute exp2, quantize E4M3fn -> swizzled s_p.
#pragma unroll
        for (int cg = 0; cg < 8; ++cg) {
            float s_chunk[16];
            tcgen05_ld_32x32b_x16_f32(tmem_s_row + static_cast<uint32_t>(cg * 16), s_chunk);
            tcgen05_wait_ld();
            const int c_base = cg * 16;
#pragma unroll
            for (int q4 = 0; q4 < 4; ++q4) {
                const int i0 = q4 * 4;
                const int c0 = c_base + i0;
                const float s0 = (partial_tile && (k_start + c0 + 0) >= seq_k)
                                     ? -INFINITY
                                     : (s_chunk[i0 + 0] * dequant_scale_log2);
                const float s1 = (partial_tile && (k_start + c0 + 1) >= seq_k)
                                     ? -INFINITY
                                     : (s_chunk[i0 + 1] * dequant_scale_log2);
                const float s2 = (partial_tile && (k_start + c0 + 2) >= seq_k)
                                     ? -INFINITY
                                     : (s_chunk[i0 + 2] * dequant_scale_log2);
                const float s3 = (partial_tile && (k_start + c0 + 3) >= seq_k)
                                     ? -INFINITY
                                     : (s_chunk[i0 + 3] * dequant_scale_log2);
                const float p0 = (m_new > -INFINITY && s0 > -INFINITY)
                                     ? fast_exp2_f32(s0 - m_new)
                                     : 0.0f;
                const float p1 = (m_new > -INFINITY && s1 > -INFINITY)
                                     ? fast_exp2_f32(s1 - m_new)
                                     : 0.0f;
                const float p2 = (m_new > -INFINITY && s2 > -INFINITY)
                                     ? fast_exp2_f32(s2 - m_new)
                                     : 0.0f;
                const float p3 = (m_new > -INFINITY && s3 > -INFINITY)
                                     ? fast_exp2_f32(s3 - m_new)
                                     : 0.0f;
                p_sum += (p0 + p1) + (p2 + p3);
                *reinterpret_cast<uint32_t*>(s_p + swizzle_128b(tid, c0)) = float4_to_fp8_e4m3fn_x4(
                    p0 * kFp8E4m3Max,
                    p1 * kFp8E4m3Max,
                    p2 * kFp8E4m3Max,
                    p3 * kFp8E4m3Max);
            }
        }
        tcgen05_fence_before_sync();
        l_row = l_row * alpha + p_sum;
        m_row = m_new;
        fence_proxy_async_cta();
        __syncthreads();

        // 2c. tcgen05 FP8 PV -> TMEM cols [128..255].
        if (warp == 0 && elect_one_lane_sync()) {
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint64_t desc_a = make_umma_desc_sw128(s_p, static_cast<uint32_t>(ks * 32));
                const uint64_t desc_b = make_umma_desc_sw128(s_v_t, static_cast<uint32_t>(ks * 32));
                tcgen05_mma_f8_ss_1sm(
                    tmem_base + 128u, desc_a, desc_b, kUmmaIdescFp8M128N128, (ks == 0) ? 0u : 1u);
            }
            tcgen05_commit_1sm(s_mbar);
        }
        mbarrier_wait_parity(s_mbar, phase);
        phase ^= 1u;
        tcgen05_fence_after_sync();

        // 2d. Stream PV[tid, 0..127] from TMEM in 16-float chunks directly into exact FP32 o_acc.
#pragma unroll
        for (int cg = 0; cg < 8; ++cg) {
            float pv_chunk[16];
            tcgen05_ld_32x32b_x16_f32(tmem_pv_row + static_cast<uint32_t>(cg * 16), pv_chunk);
            tcgen05_wait_ld();
            const int d_base = cg * 16;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                o_acc[d_base + i] = fmaf(o_acc[d_base + i], alpha, pv_chunk[i]);
            }
        }
        tcgen05_fence_before_sync();
        __syncthreads();
    }

    // 3. Epilogue: apply per-channel V descale + 1 / (440 * l_row), stage BF16 through s_raw,
    //    and write coalesced 16-byte global stores + optional natural-log LSE.
    const float inv_l = (l_row > 0.0f) ? (1.0f / (l_row * kFp8E4m3Max)) : 0.0f;
    __nv_bfloat16* s_out = reinterpret_cast<__nv_bfloat16*>(s_raw);
    __syncthreads();
#pragma unroll
    for (int d2 = 0; d2 < kHeadDim; d2 += 2) {
        *reinterpret_cast<uint32_t*>(s_out + tid * kHeadDim + d2) = pack_bf16x2(
            o_acc[d2 + 0] * s_v_scale[d2 + 0] * inv_l,
            o_acc[d2 + 1] * s_v_scale[d2 + 1] * inv_l);
    }
    __syncthreads();

    __nv_bfloat16* o_head =
        out + static_cast<int64_t>(b) * seq_q * o_seq_stride + static_cast<int64_t>(head) * kHeadDim;
    const bool o_aligned_16 =
        ((reinterpret_cast<uintptr_t>(o_head) & 15u) == 0u) && ((o_seq_stride & 7) == 0);
    // 128 rows x 16 (16-byte) chunks = 2048 chunks -> 16 chunks/thread across 128 threads.
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int chunk = tid + i * kTcgen05Threads;
        const int r = chunk >> 4;
        const int col_elem = (chunk & 15) << 3;
        const int out_row = q_cta_row + r;
        if (out_row >= q_start_row && out_row < seq_q) {
            const __nv_bfloat16* src = s_out + r * kHeadDim + col_elem;
            __nv_bfloat16* dst = o_head + static_cast<int64_t>(out_row) * o_seq_stride + col_elem;
            if (o_aligned_16) {
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    dst[e] = src[e];
                }
            }
        }
    }

    if (g_row >= q_start_row && g_row < seq_q) {
        const float lse_nat = (l_row > 0.0f) ? ((m_row + log2f(l_row)) * kLn2) : -INFINITY;
        if constexpr (kSparse) {
            lse_bh_tmp[bh * seq_q + g_row] = lse_nat;
        } else if constexpr (kReturnLse) {
            if (lse_bsh_out != nullptr) {
                lse_bsh_out[(static_cast<int64_t>(b) * seq_q + g_row) * heads + head] = lse_nat;
            }
        }
    }

    // 4. Release TMEM allocation cleanly before CTA exit.
    __syncthreads();
    if (warp == 0) {
        tcgen05_dealloc_1sm(tmem_base, kTcgen05TmemCols);
    }
#else
    (void)q_f8; (void)k_f8; (void)v_f8_t; (void)q_descale; (void)k_descale; (void)v_scale;
    (void)pooled_counts; (void)pooled_indices; (void)out; (void)lse_bh_tmp; (void)lse_bsh_out;
    (void)heads; (void)seq_q; (void)seq_k; (void)q_start_row; (void)q_cta_start;
    (void)q_tiles_256; (void)k_tiles_128; (void)seq_q_pad; (void)seq_k_pad;
    (void)o_seq_stride; (void)scale_log2;
#endif
}

template <bool kSparse, bool kReturnLse>
cudaError_t configure_blackwell_smem() {
    static std::atomic<uint64_t> configured_mask{0};
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) {
        return err;
    }
    const uint64_t bit = (dev >= 0 && dev < 64) ? (1ull << dev) : 0ull;
    if (bit != 0ull && (configured_mask.load(std::memory_order_acquire) & bit) != 0ull) {
        return cudaSuccess;
    }
    err = cudaFuncSetAttribute(
        attention_fp8_tcgen05_kernel<kSparse, kReturnLse>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kBlackwellSmemBytes));
    if (err == cudaSuccess && bit != 0ull) {
        configured_mask.fetch_or(bit, std::memory_order_release);
    }
    return err;
}

}  // namespace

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
    cudaStream_t stream) {
    cudaError_t err = check_sm100_tcgen05_arch();
    if (err != cudaSuccess) {
        return err;
    }
    if (q == nullptr || k == nullptr || v == nullptr || out == nullptr || workspace == nullptr) {
        return cudaErrorInvalidValue;
    }

    BlackwellWorkspaceLayout layout{};
    if (!compute_blackwell_workspace_layout(
            batch, heads, seq_q, seq_k, head_dim, sparse_mode ? 1 : 0, &layout)) {
        return cudaErrorInvalidValue;
    }
    if (workspace_bytes < layout.total_bytes) {
        return cudaErrorInvalidValue;
    }

    const int eff_q_start = (q_start_row > 0) ? ((q_start_row < seq_q) ? q_start_row : seq_q) : 0;
    if (eff_q_start >= seq_q) {
        return cudaSuccess;
    }
    const int q_cta_start = eff_q_start / kCtaQ;
    const int active_q_ctas = layout.num_q_cta - q_cta_start;

    uint8_t* ws = static_cast<uint8_t*>(workspace);
    auto* q_f8 = ws + layout.q_f8_off;
    auto* k_f8 = ws + layout.k_f8_off;
    auto* v_f8_t = ws + layout.v_f8_t_off;
    auto* q_descale = reinterpret_cast<float*>(ws + layout.q_descale_off);
    auto* k_descale = reinterpret_cast<float*>(ws + layout.k_descale_off);
    auto* v_amax_partial = reinterpret_cast<float*>(ws + layout.v_amax_partial_off);
    auto* v_scale = reinterpret_cast<float*>(ws + layout.v_scale_off);

    __nv_bfloat16* q_c = sparse_mode ? reinterpret_cast<__nv_bfloat16*>(ws + layout.q_c_off) : nullptr;
    __nv_bfloat16* k_c = sparse_mode ? reinterpret_cast<__nv_bfloat16*>(ws + layout.k_c_off) : nullptr;
    __nv_bfloat16* v_m = sparse_mode ? reinterpret_cast<__nv_bfloat16*>(ws + layout.v_m_off) : nullptr;
    float* thresh = sparse_mode ? reinterpret_cast<float*>(ws + layout.thresh_off) : nullptr;
    int32_t* exact_counts = sparse_mode ? reinterpret_cast<int32_t*>(ws + layout.exact_counts_off) : nullptr;
    int32_t* exact_indices = sparse_mode ? reinterpret_cast<int32_t*>(ws + layout.exact_indices_off) : nullptr;
    uint32_t* exact_bitmask = sparse_mode ? reinterpret_cast<uint32_t*>(ws + layout.exact_bitmask_off) : nullptr;
    int8_t* pooled_mask = sparse_mode ? reinterpret_cast<int8_t*>(ws + layout.pooled_mask_off) : nullptr;
    int32_t* pooled_counts = sparse_mode ? reinterpret_cast<int32_t*>(ws + layout.pooled_counts_off) : nullptr;
    int32_t* pooled_indices = sparse_mode ? reinterpret_cast<int32_t*>(ws + layout.pooled_indices_off) : nullptr;
    float* lse_bh_tmp = sparse_mode ? reinterpret_cast<float*>(ws + layout.lse_tmp_off) : nullptr;

    const float scale_log2 = scale * kLog2E;

    // 1. Warp-tiled Hadamard-128 E4M3fn quantizers for Q & K (+ optional unrotated Sol Q_c/K_c).
    err = launch_fp8_hadamard_quant_bhsd(
        q, q_f8, q_descale, q_c,
        batch, heads, seq_q, layout.seq_q_pad, layout.num_q_blk, q_seq_stride, stream);
    if (err != cudaSuccess) {
        return err;
    }

    err = launch_fp8_hadamard_quant_bhsd(
        k, k_f8, k_descale, k_c,
        batch, heads, seq_k, layout.seq_k_pad, layout.num_k_blk, k_seq_stride, stream);
    if (err != cudaSuccess) {
        return err;
    }

    // 2. Warp-tiled 2-pass pre-transposed FP8 E4M3fn V quantizer (current-call amax / 440) + Sol V_m.
    err = launch_quant_v_fp8_transposed(
        v, v_amax_partial, v_f8_t, v_scale, v_m,
        batch, heads, seq_k, layout.num_k_blk, layout.num_v_chunks, layout.seq_k_pad,
        v_seq_stride, stream);
    if (err != cudaSuccess) {
        return err;
    }

    // 3. Optional Sol 64x64 routing + 4x2 super-tile pooling onto 256x128 Blackwell super-tiles.
    if (sparse_mode) {
        const int q_tile_start = eff_q_start / kSolSuperTileQ;
        const int q_route_cta_start = q_tile_start * 2;
        const int q_route_start_row = q_tile_start * kSolSuperTileQ;
        const int sink_q_end_blk = (sink_q_tokens > 0) ? ceil_div(sink_q_tokens, kSolBlockQ) : 0;
        const int sink_k_end_blk = (sink_k_tokens > 0) ? ceil_div(sink_k_tokens, kSolBlockK) : 0;

        err = launch_sol_route(
            q_c, k_c, thresh, exact_counts, exact_indices, exact_bitmask,
            batch, heads, q_route_start_row, q_route_cta_start, layout.num_q_cta, layout.num_q_blk,
            layout.num_k_blk, layout.num_k_words, sink_q_end_blk, sink_k_end_blk,
            scale_log2, tau, stream);
        if (err != cudaSuccess) {
            return err;
        }

        const int sink_q_end_tile = (sink_q_tokens > 0) ? ceil_div(sink_q_tokens, kSolSuperTileQ) : 0;
        const int sink_k_end_tile = (sink_k_tokens > 0) ? ceil_div(sink_k_tokens, kSolSuperTileK) : 0;
        err = launch_sol_pool_4x2(
            exact_bitmask, pooled_mask, pooled_counts, pooled_indices,
            batch, heads, layout.num_q_cta, layout.num_k_blk, layout.num_k_words,
            layout.q_tiles_256, layout.k_tiles_128, q_tile_start, sink_q_end_tile, sink_k_end_tile,
            stream);
        if (err != cudaSuccess) {
            return err;
        }
    }

    // 4. Native Blackwell sm_100a/sm_103a tcgen05 FP8 attention forward.
    const dim3 attn_grid(active_q_ctas, heads, batch);
    if (sparse_mode) {
        err = configure_blackwell_smem<true, false>();
        if (err != cudaSuccess) {
            return err;
        }
        attention_fp8_tcgen05_kernel<true, false><<<attn_grid, kTcgen05Threads, kBlackwellSmemBytes, stream>>>(
            q_f8, k_f8, v_f8_t, q_descale, k_descale, v_scale,
            pooled_counts, pooled_indices,
            out, lse_bh_tmp, nullptr,
            heads, seq_q, seq_k, eff_q_start, q_cta_start,
            layout.q_tiles_256, layout.k_tiles_128, layout.seq_q_pad, layout.seq_k_pad,
            o_seq_stride, scale_log2);
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            return err;
        }

        // 5. Tensor-Core 128x128 approximate-block LSE merge over unselected 64-token blocks.
        return launch_sol_approx_merge_pooled_tc(
            q, k_c, v_m, pooled_mask, out, lse_bh_tmp, lse_out,
            batch, heads, seq_q, seq_k, eff_q_start, layout.num_k_blk,
            layout.q_tiles_256, layout.k_tiles_128, 4, 2,
            q_seq_stride, o_seq_stride, scale_log2, stream);
    }

    if (lse_out != nullptr) {
        err = configure_blackwell_smem<false, true>();
        if (err != cudaSuccess) {
            return err;
        }
        attention_fp8_tcgen05_kernel<false, true><<<attn_grid, kTcgen05Threads, kBlackwellSmemBytes, stream>>>(
            q_f8, k_f8, v_f8_t, q_descale, k_descale, v_scale,
            nullptr, nullptr,
            out, nullptr, lse_out,
            heads, seq_q, seq_k, eff_q_start, q_cta_start,
            layout.q_tiles_256, layout.k_tiles_128, layout.seq_q_pad, layout.seq_k_pad,
            o_seq_stride, scale_log2);
    } else {
        err = configure_blackwell_smem<false, false>();
        if (err != cudaSuccess) {
            return err;
        }
        attention_fp8_tcgen05_kernel<false, false><<<attn_grid, kTcgen05Threads, kBlackwellSmemBytes, stream>>>(
            q_f8, k_f8, v_f8_t, q_descale, k_descale, v_scale,
            nullptr, nullptr,
            out, nullptr, nullptr,
            heads, seq_q, seq_k, eff_q_start, q_cta_start,
            layout.q_tiles_256, layout.k_tiles_128, layout.seq_q_pad, layout.seq_k_pad,
            o_seq_stride, scale_log2);
    }
    return cudaGetLastError();
}

}  // namespace strassen_attn
