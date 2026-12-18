// SPDX-License-Identifier: Apache-2.0
// Greenfield Class-B (`sm_90a` Hopper H100/H200) Native WGMMA Attention Kernels:
// - `Int8Fp8Wgmma` dense: INT8 `wgmma.m64n64k32.s32.s8.s8` QK^T + FP8 E4M3 `wgmma.m64n64k32.f32.e4m3.e4m3` PV
//   with buffered FP32 accumulation, deterministic fixed-point int64 K-mean (`SUM_ONE = 2^20`),
//   and current-call per-channel FP8 V-scales (`amax / 440.0f`).
// - `BlockSparseInt8Fp8Wgmma` sparse: reuses 1-pass `block_sparse_select.cu` + native WGMMA exact tiles + Tensor-Core
//   `sol_approx_merge_tc.cu` approximate-block LSE merge, with native `q_start_row` prefix-skip.
//
// Strictly guarded with `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900 && defined(__CUDA_ARCH_FEAT_SM90_ALL)`
// so non-Hopper SMs compile cleanly with zero warnings. Compiled WITHOUT `--use_fast_math`.

#include "attention_common.cuh"

#include <atomic>

namespace strassen_attn {
namespace {

constexpr size_t kHopperSmemBytes = 50176;  // 16K Q + 16K K[2] + 16K V[2] + 512B v_scale, 128B aligned

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900 && defined(__CUDA_ARCH_FEAT_SM90_ALL)

// Build 64-bit Hopper GMMA shared-memory matrix descriptor (`Major::K`, 128B swizzle).
// Requires `smem_ptr` 1024-byte aligned (guaranteed by `extern __shared__ __align__(1024)`)
// and populates `base_offset` at bits [49..51] so swizzled reads are self-contained.
__device__ __forceinline__ uint64_t make_gmma_desc_sw128(const void* smem_ptr, uint32_t k_byte_off) {
    const uint32_t addr = smem_u32addr(smem_ptr) + k_byte_off;
    const uint64_t start = static_cast<uint64_t>((addr & 0x3FFFFu) >> 4);
    const uint64_t lbo = 1ull;          // 16B units (K-major swizzled)
    const uint64_t sbo = 64ull;         // (8 * 128B) >> 4 = 64
    const uint64_t base_offset = static_cast<uint64_t>((addr >> 7) & 7u);
    const uint64_t layout_b128 = 1ull;  // SM90::GMMA::LayoutType::B128 = 1
    return start | (lbo << 16) | (sbo << 32) | (base_offset << 49) | (layout_b128 << 62);
}

// Build 64-bit Hopper GMMA shared-memory matrix descriptor (`Major::K`, 64B swizzle).
__device__ __forceinline__ uint64_t make_gmma_desc_sw64(const void* smem_ptr, uint32_t k_byte_off) {
    const uint32_t addr = smem_u32addr(smem_ptr) + k_byte_off;
    const uint64_t start = static_cast<uint64_t>((addr & 0x3FFFFu) >> 4);
    const uint64_t lbo = 1ull;         // 16B units (K-major swizzled)
    const uint64_t sbo = 32ull;        // (8 * 64B) >> 4 = 32
    const uint64_t base_offset = static_cast<uint64_t>((addr >> 7) & 3u);
    const uint64_t layout_b64 = 2ull;  // SM90::GMMA::LayoutType::B64 = 2
    return start | (lbo << 16) | (sbo << 32) | (base_offset << 49) | (layout_b64 << 62);
}

__device__ __forceinline__ void fence_proxy_async_cta() {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

__device__ __forceinline__ void wgmma_fence() {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void wgmma_commit_group() {
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

template <int kWaitGroups>
__device__ __forceinline__ void wgmma_wait_group() {
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(kWaitGroups) : "memory");
}

__device__ __forceinline__ void wgmma_fence_reg_i32(int32_t& r) {
    asm volatile("" : "+r"(r) :: "memory");
}

__device__ __forceinline__ void wgmma_fence_reg_u32(uint32_t& r) {
    asm volatile("" : "+r"(r) :: "memory");
}

__device__ __forceinline__ void wgmma_fence_reg_f32(float& r) {
    asm volatile("" : "+f"(r) :: "memory");
}

__device__ __forceinline__ void wgmma_m64n64k32_s32_s8_s8_ss(
    int32_t d[32],
    uint64_t desc_a,
    uint64_t desc_b,
    int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %34, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31},"
        " %32, %33, p;\n"
        "}\n"
        : "+r"(d[0]),  "+r"(d[1]),  "+r"(d[2]),  "+r"(d[3]),
          "+r"(d[4]),  "+r"(d[5]),  "+r"(d[6]),  "+r"(d[7]),
          "+r"(d[8]),  "+r"(d[9]),  "+r"(d[10]), "+r"(d[11]),
          "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
          "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]),
          "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
          "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]),
          "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
        : "l"(desc_a), "l"(desc_b), "r"(scale_d));
}

__device__ __forceinline__ void wgmma_m64n64k32_f32_e4m3_e4m3_rs(
    float d[32],
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint64_t desc_b,
    int32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %37, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31},"
        "{%32, %33, %34, %35}, %36, p, 1, 1;\n"
        "}\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d));
}

__device__ __forceinline__ uint32_t pack_p_quad_e4m3(
    float p0,
    float p1,
    float p2,
    float p3,
    int src_lo,
    int src_hi,
    uint32_t perm_sel) {
    const uint32_t pair = float4_to_fp8_e4m3fn_x4(
        p0 * kFp8E4m3Max,
        p1 * kFp8E4m3Max,
        p2 * kFp8E4m3Max,
        p3 * kFp8E4m3Max);
    const uint32_t v_lo = __shfl_sync(0xffffffffu, pair, src_lo);
    const uint32_t v_hi = __shfl_sync(0xffffffffu, pair, src_hi);
    return __byte_perm(v_lo, v_hi, perm_sel);
}

__device__ __forceinline__ void load_kv_tile_hopper_async(
    int8_t* __restrict__ s_k,
    uint8_t* __restrict__ s_v_t,
    const int8_t* __restrict__ k_i8_head,
    const uint8_t* __restrict__ v_f8_t_head,
    int kj,
    int seq_k_pad,
    int tid) {
    const int k_start = kj * kCtaK;
    const int8_t* k_tile = k_i8_head + static_cast<int64_t>(k_start) * kHeadDim;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int chunk = tid + i * kThreads;
        const int r = chunk >> 3;
        const int col_bytes = (chunk & 7) << 4;
        cp_async_cg_16(s_k + swizzle_128b(r, col_bytes), k_tile + r * kHeadDim + col_bytes);
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int chunk = tid + i * kThreads;
        const int d = chunk >> 2;
        const int col_bytes = (chunk & 3) << 4;
        cp_async_cg_16(
            s_v_t + swizzle_64b(d, col_bytes),
            v_f8_t_head + static_cast<int64_t>(d) * seq_k_pad + k_start + col_bytes);
    }
}

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900 && defined(__CUDA_ARCH_FEAT_SM90_ALL)

template <bool kSparse, bool kReturnLse>
__global__ void __launch_bounds__(kThreads, 1) attention_int8_fp8_wgmma_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,
    const int8_t* __restrict__ q_i8,
    const int8_t* __restrict__ k_i8,
    const uint8_t* __restrict__ v_f8_t,
    const float* __restrict__ q_scale,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const int64_t* __restrict__ k_sum_i64,
    const float* __restrict__ prev_k_mean,
    const int32_t* __restrict__ exact_counts,
    const int32_t* __restrict__ exact_indices,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ lse_bh_tmp,
    float* __restrict__ lse_bsh_out,
    int heads,
    int seq_q,
    int seq_k,
    int q_start_row,
    int q_cta_start,
    int num_q_cta,
    int num_k_blk,
    int seq_q_pad,
    int seq_k_pad,
    int64_t q_seq_stride,
    int64_t o_seq_stride,
    float scale_log2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
    extern __shared__ __align__(1024) uint8_t s_raw[];
    int8_t* s_q = reinterpret_cast<int8_t*>(s_raw);
    int8_t* s_k_stage[2] = {
        reinterpret_cast<int8_t*>(s_raw + 16384),
        reinterpret_cast<int8_t*>(s_raw + 24576),
    };
    uint8_t* s_v_stage[2] = {
        s_raw + 32768,
        s_raw + 40960,
    };
    float* s_v_scale = reinterpret_cast<float*>(s_raw + 49152);

    const int cta = blockIdx.x + q_cta_start;
    const int head = blockIdx.y;
    const int b = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wg = warp >> 2;            // 0 or 1 (2 Hopper warpgroups = 128 query rows)
    const int group_id = lane >> 2;      // 0..7
    const int tid_in_group = lane & 3;   // 0..3
    const int64_t bh = static_cast<int64_t>(b) * heads + head;
    const int q_cta_row = cta * kCtaQ;

    const float qs_warp = q_scale[bh * static_cast<int64_t>(num_q_cta * kWarps) + cta * kWarps + warp];
    if (tid < kHeadDim) {
        s_v_scale[tid] = v_scale[bh * kHeadDim + tid];
    }

    // 1. Load Q_i8[128, 128] into 128B-swizzled smem (resident for all KV tiles).
    const int8_t* q_i8_blk =
        q_i8 + (bh * static_cast<int64_t>(seq_q_pad) + q_cta_row) * kHeadDim;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int chunk = tid + i * kThreads;
        const int r = chunk >> 3;
        const int col_bytes = (chunk & 7) << 4;
        cp_async_cg_16(s_q + swizzle_128b(r, col_bytes), q_i8_blk + r * kHeadDim + col_bytes);
    }
    cp_async_commit();
    cp_async_wait<0>();
    fence_proxy_async_cta();
    __syncthreads();

    const int8_t* s_q_wg = s_q + wg * 8192;  // 64 rows x 128B, 128B aligned

    float m_lo = -INFINITY;
    float m_hi = -INFINITY;
    float l_lo = 0.0f;
    float l_hi = 0.0f;
    // Buffered FP32 output accumulators covering D = 128 (2 x N=64 WGMMA tiles).
    float o_acc[2][32];
#pragma unroll
    for (int dh = 0; dh < 2; ++dh) {
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            o_acc[dh][i] = 0.0f;
        }
    }

    const int8_t* k_i8_head = k_i8 + bh * static_cast<int64_t>(seq_k_pad) * kHeadDim;
    const uint8_t* v_f8_t_head =
        v_f8_t + bh * static_cast<int64_t>(kHeadDim) * static_cast<int64_t>(seq_k_pad);

    const int num_exact = kSparse ? exact_counts[bh * num_q_cta + cta] : num_k_blk;
    const int32_t* exact_row = kSparse ? (exact_indices + (bh * num_q_cta + cta) * num_k_blk) : nullptr;

    const int src_base = lane & ~3;
    const int src_lo = src_base | ((tid_in_group & 1) << 1);
    const int src_hi = src_lo | 1;
    const uint32_t perm_sel = (tid_in_group < 2) ? 0x5410u : 0x7632u;

    // 2. 2-stage double-buffered cp.async KV loop: WGMMA INT8 QK^T + WGMMA FP8 E4M3 PV.
    if (num_exact > 0) {
        const int kj0 = kSparse ? exact_row[0] : 0;
        load_kv_tile_hopper_async(s_k_stage[0], s_v_stage[0], k_i8_head, v_f8_t_head, kj0, seq_k_pad, tid);
        cp_async_commit();

        for (int step = 0; step < num_exact; ++step) {
            const int stage = step & 1;
            const int next_stage = stage ^ 1;
            const int kj = kSparse ? exact_row[step] : step;

            if (step + 1 < num_exact) {
                const int kj_next = kSparse ? exact_row[step + 1] : (step + 1);
                load_kv_tile_hopper_async(
                    s_k_stage[next_stage], s_v_stage[next_stage],
                    k_i8_head, v_f8_t_head, kj_next, seq_k_pad, tid);
                cp_async_commit();
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            fence_proxy_async_cta();
            __syncthreads();

            const int8_t* s_k_cur = s_k_stage[stage];
            const uint8_t* s_v_cur = s_v_stage[stage];
            const int k_start = kj * kCtaK;
            const float ks_blk = k_scale[bh * num_k_blk + kj];
            const float dequant_scale_log2 = qs_warp * ks_blk * scale_log2;

            // 2a. Hopper WGMMA INT8 QK^T (`m64n64k32.s32.s8.s8`, SS).
            int32_t s_i32[32];
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                s_i32[i] = 0;
                wgmma_fence_reg_i32(s_i32[i]);
            }
            wgmma_fence();
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint64_t desc_a = make_gmma_desc_sw128(s_q_wg, static_cast<uint32_t>(ks * 32));
                const uint64_t desc_b = make_gmma_desc_sw128(s_k_cur, static_cast<uint32_t>(ks * 32));
                wgmma_m64n64k32_s32_s8_s8_ss(s_i32, desc_a, desc_b, (ks == 0) ? 0 : 1);
            }
            wgmma_commit_group();
            wgmma_wait_group<0>();
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                wgmma_fence_reg_i32(s_i32[i]);
            }

            // 2b. Dequantize + ragged tail mask + online softmax.
            float s_tile[8][4];
            float row_max_lo = -INFINITY;
            float row_max_hi = -INFINITY;
            const bool partial_tile = (k_start + kCtaK) > seq_k;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int i0 = nt * 4;
                if (partial_tile) {
                    const int col0 = k_start + nt * 8 + tid_in_group * 2;
                    const int col1 = col0 + 1;
                    s_tile[nt][0] = (col0 < seq_k) ? (static_cast<float>(s_i32[i0 + 0]) * dequant_scale_log2) : -INFINITY;
                    s_tile[nt][1] = (col1 < seq_k) ? (static_cast<float>(s_i32[i0 + 1]) * dequant_scale_log2) : -INFINITY;
                    s_tile[nt][2] = (col0 < seq_k) ? (static_cast<float>(s_i32[i0 + 2]) * dequant_scale_log2) : -INFINITY;
                    s_tile[nt][3] = (col1 < seq_k) ? (static_cast<float>(s_i32[i0 + 3]) * dequant_scale_log2) : -INFINITY;
                } else {
                    s_tile[nt][0] = static_cast<float>(s_i32[i0 + 0]) * dequant_scale_log2;
                    s_tile[nt][1] = static_cast<float>(s_i32[i0 + 1]) * dequant_scale_log2;
                    s_tile[nt][2] = static_cast<float>(s_i32[i0 + 2]) * dequant_scale_log2;
                    s_tile[nt][3] = static_cast<float>(s_i32[i0 + 3]) * dequant_scale_log2;
                }
                row_max_lo = fmaxf(row_max_lo, fmaxf(s_tile[nt][0], s_tile[nt][1]));
                row_max_hi = fmaxf(row_max_hi, fmaxf(s_tile[nt][2], s_tile[nt][3]));
            }
            row_max_lo = fmaxf(row_max_lo, __shfl_xor_sync(0xffffffffu, row_max_lo, 1));
            row_max_lo = fmaxf(row_max_lo, __shfl_xor_sync(0xffffffffu, row_max_lo, 2));
            row_max_hi = fmaxf(row_max_hi, __shfl_xor_sync(0xffffffffu, row_max_hi, 1));
            row_max_hi = fmaxf(row_max_hi, __shfl_xor_sync(0xffffffffu, row_max_hi, 2));

            const float m_new_lo = fmaxf(m_lo, row_max_lo);
            const float m_new_hi = fmaxf(m_hi, row_max_hi);
            const float alpha_lo =
                (m_lo == -INFINITY || m_new_lo == -INFINITY) ? 0.0f : fast_exp2_f32(m_lo - m_new_lo);
            const float alpha_hi =
                (m_hi == -INFINITY || m_new_hi == -INFINITY) ? 0.0f : fast_exp2_f32(m_hi - m_new_hi);

            float p_sum_lo = 0.0f;
            float p_sum_hi = 0.0f;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                s_tile[nt][0] = (m_new_lo > -INFINITY && s_tile[nt][0] > -INFINITY)
                                    ? fast_exp2_f32(s_tile[nt][0] - m_new_lo)
                                    : 0.0f;
                s_tile[nt][1] = (m_new_lo > -INFINITY && s_tile[nt][1] > -INFINITY)
                                    ? fast_exp2_f32(s_tile[nt][1] - m_new_lo)
                                    : 0.0f;
                s_tile[nt][2] = (m_new_hi > -INFINITY && s_tile[nt][2] > -INFINITY)
                                    ? fast_exp2_f32(s_tile[nt][2] - m_new_hi)
                                    : 0.0f;
                s_tile[nt][3] = (m_new_hi > -INFINITY && s_tile[nt][3] > -INFINITY)
                                    ? fast_exp2_f32(s_tile[nt][3] - m_new_hi)
                                    : 0.0f;
                p_sum_lo += s_tile[nt][0] + s_tile[nt][1];
                p_sum_hi += s_tile[nt][2] + s_tile[nt][3];
            }
            p_sum_lo += __shfl_xor_sync(0xffffffffu, p_sum_lo, 1);
            p_sum_lo += __shfl_xor_sync(0xffffffffu, p_sum_lo, 2);
            p_sum_hi += __shfl_xor_sync(0xffffffffu, p_sum_hi, 1);
            p_sum_hi += __shfl_xor_sync(0xffffffffu, p_sum_hi, 2);

            l_lo = l_lo * alpha_lo + p_sum_lo;
            l_hi = l_hi * alpha_hi + p_sum_hi;
            m_lo = m_new_lo;
            m_hi = m_new_hi;

            // 2c. Zero-smem in-register E4M3 P packing into WGMMA RS A-operand fragments.
            uint32_t p_reg[2][4];
            p_reg[0][0] = pack_p_quad_e4m3(
                s_tile[0][0], s_tile[0][1], s_tile[1][0], s_tile[1][1], src_lo, src_hi, perm_sel);
            p_reg[0][1] = pack_p_quad_e4m3(
                s_tile[0][2], s_tile[0][3], s_tile[1][2], s_tile[1][3], src_lo, src_hi, perm_sel);
            p_reg[0][2] = pack_p_quad_e4m3(
                s_tile[2][0], s_tile[2][1], s_tile[3][0], s_tile[3][1], src_lo, src_hi, perm_sel);
            p_reg[0][3] = pack_p_quad_e4m3(
                s_tile[2][2], s_tile[2][3], s_tile[3][2], s_tile[3][3], src_lo, src_hi, perm_sel);
            p_reg[1][0] = pack_p_quad_e4m3(
                s_tile[4][0], s_tile[4][1], s_tile[5][0], s_tile[5][1], src_lo, src_hi, perm_sel);
            p_reg[1][1] = pack_p_quad_e4m3(
                s_tile[4][2], s_tile[4][3], s_tile[5][2], s_tile[5][3], src_lo, src_hi, perm_sel);
            p_reg[1][2] = pack_p_quad_e4m3(
                s_tile[6][0], s_tile[6][1], s_tile[7][0], s_tile[7][1], src_lo, src_hi, perm_sel);
            p_reg[1][3] = pack_p_quad_e4m3(
                s_tile[6][2], s_tile[6][3], s_tile[7][2], s_tile[7][3], src_lo, src_hi, perm_sel);

            // 2d. Hopper WGMMA FP8 E4M3 PV (`m64n64k32.f32.e4m3.e4m3`, RS) reusing a single
            //     32-register `pv_tile` across `dh = 0, 1` to keep register usage well within budget.
#pragma unroll
            for (int dh = 0; dh < 2; ++dh) {
                float pv_tile[32];
#pragma unroll
                for (int i = 0; i < 32; ++i) {
                    pv_tile[i] = 0.0f;
                    wgmma_fence_reg_f32(pv_tile[i]);
                }
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
                    for (int a = 0; a < 4; ++a) {
                        wgmma_fence_reg_u32(p_reg[ks][a]);
                    }
                }
                wgmma_fence();
                const uint8_t* v_half = s_v_cur + dh * 4096;  // 64 channels x 64B, 1024B aligned
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const uint64_t desc_b = make_gmma_desc_sw64(v_half, static_cast<uint32_t>(ks * 32));
                    wgmma_m64n64k32_f32_e4m3_e4m3_rs(
                        pv_tile,
                        p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3],
                        desc_b, (ks == 0) ? 0 : 1);
                }
                wgmma_commit_group();
                wgmma_wait_group<0>();
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int i0 = nt * 4;
                    wgmma_fence_reg_f32(pv_tile[i0 + 0]);
                    wgmma_fence_reg_f32(pv_tile[i0 + 1]);
                    wgmma_fence_reg_f32(pv_tile[i0 + 2]);
                    wgmma_fence_reg_f32(pv_tile[i0 + 3]);
                    o_acc[dh][i0 + 0] = fmaf(o_acc[dh][i0 + 0], alpha_lo, pv_tile[i0 + 0]);
                    o_acc[dh][i0 + 1] = fmaf(o_acc[dh][i0 + 1], alpha_lo, pv_tile[i0 + 1]);
                    o_acc[dh][i0 + 2] = fmaf(o_acc[dh][i0 + 2], alpha_hi, pv_tile[i0 + 2]);
                    o_acc[dh][i0 + 3] = fmaf(o_acc[dh][i0 + 3], alpha_hi, pv_tile[i0 + 3]);
                }
            }
            __syncthreads();
        }
    }

    // 3. Apply constant per-channel E4M3 V descale `(v_scale[d] / 440.0f)` + `1 / l` ONCE.
    const int r_lo_local = warp * 16 + group_id;
    const int r_hi_local = r_lo_local + 8;
    const int row_lo = q_cta_row + r_lo_local;
    const int row_hi = q_cta_row + r_hi_local;
    const float inv_l_lo = (l_lo > 0.0f) ? (1.0f / (l_lo * kFp8E4m3Max)) : 0.0f;
    const float inv_l_hi = (l_hi > 0.0f) ? (1.0f / (l_hi * kFp8E4m3Max)) : 0.0f;

    __nv_bfloat16* s_out = reinterpret_cast<__nv_bfloat16*>(s_raw);
    __syncthreads();
#pragma unroll
    for (int dh = 0; dh < 2; ++dh) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int d0 = dh * 64 + nt * 8 + tid_in_group * 2;
            const float vs0 = s_v_scale[d0];
            const float vs1 = s_v_scale[d0 + 1];
            const int i0 = nt * 4;
            *reinterpret_cast<uint32_t*>(s_out + r_lo_local * kHeadDim + d0) = pack_bf16x2(
                o_acc[dh][i0 + 0] * vs0 * inv_l_lo,
                o_acc[dh][i0 + 1] * vs1 * inv_l_lo);
            *reinterpret_cast<uint32_t*>(s_out + r_hi_local * kHeadDim + d0) = pack_bf16x2(
                o_acc[dh][i0 + 2] * vs0 * inv_l_hi,
                o_acc[dh][i0 + 3] * vs1 * inv_l_hi);
        }
    }
    __syncthreads();

    __nv_bfloat16* o_head =
        out + static_cast<int64_t>(b) * seq_q * o_seq_stride + static_cast<int64_t>(head) * kHeadDim;
    const bool o_aligned_16 =
        ((reinterpret_cast<uintptr_t>(o_head) & 15u) == 0u) && ((o_seq_stride & 7) == 0);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int chunk = tid + i * kThreads;
        const int r = chunk >> 4;
        const int col_elem = (chunk & 15) << 3;
        const int g_row = q_cta_row + r;
        if (g_row >= q_start_row && g_row < seq_q) {
            const __nv_bfloat16* src = s_out + r * kHeadDim + col_elem;
            __nv_bfloat16* dst = o_head + static_cast<int64_t>(g_row) * o_seq_stride + col_elem;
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

    // 4. Write centered natural-log LSE for `BlockSparseInt8Fp8Wgmma` approx merge, or uncentered LSE for dense.
    if constexpr (kSparse) {
        if (tid_in_group == 0) {
            if (row_lo >= q_start_row && row_lo < seq_q) {
                lse_bh_tmp[bh * seq_q + row_lo] =
                    (l_lo > 0.0f) ? ((m_lo + log2f(l_lo)) * kLn2) : -INFINITY;
            }
            if (row_hi >= q_start_row && row_hi < seq_q) {
                lse_bh_tmp[bh * seq_q + row_hi] =
                    (l_hi > 0.0f) ? ((m_hi + log2f(l_hi)) * kLn2) : -INFINITY;
            }
        }
    } else if constexpr (kReturnLse) {
        if (lse_bsh_out != nullptr) {
            __syncthreads();
            float* s_kmean = s_v_scale;
            if (tid < kHeadDim) {
                s_kmean[tid] = (prev_k_mean != nullptr)
                                   ? prev_k_mean[bh * kHeadDim + tid]
                                   : (static_cast<float>(k_sum_i64[bh * kHeadDim + tid]) /
                                      (static_cast<float>(seq_k) * kSumOne));
            }
            __syncthreads();

            const __nv_bfloat16* q_head =
                q_bf16 + static_cast<int64_t>(b) * seq_q * q_seq_stride + static_cast<int64_t>(head) * kHeadDim;
            float acc_lo = 0.0f;
            if (row_lo >= q_start_row && row_lo < seq_q) {
                const __nv_bfloat16* qr = q_head + static_cast<int64_t>(row_lo) * q_seq_stride;
#pragma unroll
                for (int d = tid_in_group; d < kHeadDim; d += 4) {
                    acc_lo += bf16_to_f32(qr[d]) * s_kmean[d];
                }
            }
            acc_lo += __shfl_xor_sync(0xffffffffu, acc_lo, 1);
            acc_lo += __shfl_xor_sync(0xffffffffu, acc_lo, 2);

            float acc_hi = 0.0f;
            if (row_hi >= q_start_row && row_hi < seq_q) {
                const __nv_bfloat16* qr = q_head + static_cast<int64_t>(row_hi) * q_seq_stride;
#pragma unroll
                for (int d = tid_in_group; d < kHeadDim; d += 4) {
                    acc_hi += bf16_to_f32(qr[d]) * s_kmean[d];
                }
            }
            acc_hi += __shfl_xor_sync(0xffffffffu, acc_hi, 1);
            acc_hi += __shfl_xor_sync(0xffffffffu, acc_hi, 2);

            if (tid_in_group == 0) {
                if (row_lo >= q_start_row && row_lo < seq_q) {
                    const float lse_nat =
                        (l_lo > 0.0f) ? ((m_lo + log2f(l_lo) + acc_lo * scale_log2) * kLn2) : -INFINITY;
                    lse_bsh_out[(static_cast<int64_t>(b) * seq_q + row_lo) * heads + head] = lse_nat;
                }
                if (row_hi >= q_start_row && row_hi < seq_q) {
                    const float lse_nat =
                        (l_hi > 0.0f) ? ((m_hi + log2f(l_hi) + acc_hi * scale_log2) * kLn2) : -INFINITY;
                    lse_bsh_out[(static_cast<int64_t>(b) * seq_q + row_hi) * heads + head] = lse_nat;
                }
            }
        }
    }
#else
    (void)q_bf16; (void)q_i8; (void)k_i8; (void)v_f8_t; (void)q_scale; (void)k_scale; (void)v_scale;
    (void)k_sum_i64; (void)prev_k_mean; (void)exact_counts; (void)exact_indices;
    (void)out; (void)lse_bh_tmp; (void)lse_bsh_out;
    (void)heads; (void)seq_q; (void)seq_k; (void)q_start_row; (void)q_cta_start;
    (void)num_q_cta; (void)num_k_blk; (void)seq_q_pad; (void)seq_k_pad;
    (void)q_seq_stride; (void)o_seq_stride; (void)scale_log2;
#endif
}

template <bool kSparse, bool kReturnLse>
cudaError_t configure_hopper_smem() {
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
        attention_int8_fp8_wgmma_kernel<kSparse, kReturnLse>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kHopperSmemBytes));
    if (err == cudaSuccess && bit != 0ull) {
        configured_mask.fetch_or(bit, std::memory_order_release);
    }
    return err;
}

}  // namespace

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
    cudaStream_t stream) {
    cudaError_t err = check_sm90_wgmma_arch();
    if (err != cudaSuccess) {
        return err;
    }
    if (q == nullptr || k == nullptr || v == nullptr || out == nullptr || workspace == nullptr) {
        return cudaErrorInvalidValue;
    }
    if (prev_k_mean != nullptr && prev_k_mean == next_k_mean) {
        return cudaErrorInvalidValue;
    }

    HopperWorkspaceLayout hlayout{};
    if (!compute_hopper_workspace_layout(
            batch, heads, seq_q, seq_k, head_dim, sparse_mode ? 1 : 0, &hlayout)) {
        return cudaErrorInvalidValue;
    }
    if (workspace_bytes < hlayout.total_bytes) {
        return cudaErrorInvalidValue;
    }
    const WorkspaceLayout& layout = hlayout.base;

    const int eff_q_start = (q_start_row > 0) ? ((q_start_row < seq_q) ? q_start_row : seq_q) : 0;
    if (eff_q_start >= seq_q) {
        if (next_k_mean != nullptr) {
            uint8_t* ws = static_cast<uint8_t*>(workspace);
            auto* k_sum_i64 = reinterpret_cast<int64_t*>(ws + layout.k_sum_off);
            auto* k_i8 = reinterpret_cast<int8_t*>(ws + layout.k_i8_off);
            auto* k_scale = reinterpret_cast<float*>(ws + layout.k_scale_off);
            err = launch_kmean_i64(k, k_sum_i64, batch, heads, seq_k, k_seq_stride, stream);
            if (err != cudaSuccess) {
                return err;
            }
            return launch_quant_k_fused(
                k, k_sum_i64, prev_k_mean, next_k_mean, k_i8, k_scale, nullptr,
                batch, heads, seq_k, layout.num_k_blk, layout.seq_k_pad, k_seq_stride, stream);
        }
        return cudaSuccess;
    }
    const int q_cta_start = eff_q_start / kCtaQ;
    const int active_q_ctas = layout.num_q_cta - q_cta_start;

    uint8_t* ws = static_cast<uint8_t*>(workspace);
    auto* k_sum_i64 = reinterpret_cast<int64_t*>(ws + layout.k_sum_off);
    auto* q_i8 = reinterpret_cast<int8_t*>(ws + layout.q_i8_off);
    auto* k_i8 = reinterpret_cast<int8_t*>(ws + layout.k_i8_off);
    auto* q_scale = reinterpret_cast<float*>(ws + layout.q_scale_off);
    auto* k_scale = reinterpret_cast<float*>(ws + layout.k_scale_off);
    auto* v_amax_partial = reinterpret_cast<float*>(ws + layout.v_amax_partial_off);
    auto* v_f8_t = reinterpret_cast<uint8_t*>(ws + layout.v_i8_t_off);
    auto* v_scale = reinterpret_cast<float*>(ws + layout.v_scale_off);

    __nv_bfloat16* q_c = sparse_mode ? reinterpret_cast<__nv_bfloat16*>(ws + layout.q_c_off) : nullptr;
    __nv_bfloat16* k_c = sparse_mode ? reinterpret_cast<__nv_bfloat16*>(ws + layout.k_c_off) : nullptr;
    __nv_bfloat16* v_m = sparse_mode ? reinterpret_cast<__nv_bfloat16*>(ws + layout.v_m_off) : nullptr;
    float* thresh = sparse_mode ? reinterpret_cast<float*>(ws + layout.thresh_off) : nullptr;
    int32_t* exact_counts = sparse_mode ? reinterpret_cast<int32_t*>(ws + layout.exact_counts_off) : nullptr;
    int32_t* exact_indices = sparse_mode ? reinterpret_cast<int32_t*>(ws + layout.exact_indices_off) : nullptr;
    uint32_t* exact_bitmask = sparse_mode ? reinterpret_cast<uint32_t*>(ws + layout.exact_bitmask_off) : nullptr;
    float* lse_bh_tmp = sparse_mode ? reinterpret_cast<float*>(ws + hlayout.lse_tmp_off) : nullptr;

    const float scale_log2 = scale * kLog2E;

    // 1. Deterministic fixed-point int64 K-mean.
    if (prev_k_mean == nullptr || next_k_mean != nullptr) {
        err = launch_kmean_i64(k, k_sum_i64, batch, heads, seq_k, k_seq_stride, stream);
        if (err != cudaSuccess) {
            return err;
        }
    }

    // 2. Single-read fused Q INT8 quantizer (+ optional Sol Q_c, skipping prefix CTAs).
    err = launch_quant_q_fused(
        q, q_i8, q_scale, q_c,
        batch, heads, seq_q, q_cta_start, layout.num_q_cta, layout.num_q_blk,
        layout.seq_q_pad, q_seq_stride, stream);
    if (err != cudaSuccess) {
        return err;
    }

    // 3. Single-read fused centered K INT8 quantizer (+ optional Sol centered K_c).
    err = launch_quant_k_fused(
        k, k_sum_i64, prev_k_mean, next_k_mean, k_i8, k_scale, k_c,
        batch, heads, seq_k, layout.num_k_blk, layout.seq_k_pad, k_seq_stride, stream);
    if (err != cudaSuccess) {
        return err;
    }

    // 4. Warp-tiled 2-pass pre-transposed FP8 E4M3fn V quantizer (current-call amax / 440) + Sol V_m.
    err = launch_quant_v_fp8_transposed(
        v, v_amax_partial, v_f8_t, v_scale, v_m,
        batch, heads, seq_k, layout.num_k_blk, layout.num_v_chunks, layout.seq_k_pad,
        v_seq_stride, stream);
    if (err != cudaSuccess) {
        return err;
    }

    // 5. Optional 1-pass cached-score 8-warp cooperative Sol routing.
    if (sparse_mode) {
        const int sink_q_end_blk = (sink_q_tokens > 0) ? ceil_div(sink_q_tokens, kSolBlockQ) : 0;
        const int sink_k_end_blk = (sink_k_tokens > 0) ? ceil_div(sink_k_tokens, kSolBlockK) : 0;
        err = launch_sol_route(
            q_c, k_c, thresh, exact_counts, exact_indices, exact_bitmask,
            batch, heads, eff_q_start, q_cta_start, layout.num_q_cta, layout.num_q_blk,
            layout.num_k_blk, layout.num_k_words, sink_q_end_blk, sink_k_end_blk,
            scale_log2, tau, stream);
        if (err != cudaSuccess) {
            return err;
        }
    }

    // 6. Native Hopper sm_90a WGMMA mainloop (2 warpgroups = 128 query rows/CTA).
    const dim3 attn_grid(active_q_ctas, heads, batch);
    if (sparse_mode) {
        err = configure_hopper_smem<true, false>();
        if (err != cudaSuccess) {
            return err;
        }
        attention_int8_fp8_wgmma_kernel<true, false><<<attn_grid, kThreads, kHopperSmemBytes, stream>>>(
            q, q_i8, k_i8, v_f8_t, q_scale, k_scale, v_scale,
            k_sum_i64, prev_k_mean, exact_counts, exact_indices,
            out, lse_bh_tmp, nullptr,
            heads, seq_q, seq_k, eff_q_start, q_cta_start, layout.num_q_cta, layout.num_k_blk,
            layout.seq_q_pad, layout.seq_k_pad, q_seq_stride, o_seq_stride, scale_log2);
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            return err;
        }

        // 7. Tensor-Core 128x128 approximate-block LSE merge (unselected K_c/V_m blocks).
        return launch_sol_approx_merge_bitmask_tc(
            q, k_c, v_m, exact_bitmask, out, lse_bh_tmp, lse_out, k_sum_i64, prev_k_mean,
            batch, heads, seq_q, seq_k, eff_q_start, q_cta_start, layout.num_q_cta,
            layout.num_k_blk, layout.num_k_words, q_seq_stride, o_seq_stride, scale_log2, stream);
    }

    if (lse_out != nullptr) {
        err = configure_hopper_smem<false, true>();
        if (err != cudaSuccess) {
            return err;
        }
        attention_int8_fp8_wgmma_kernel<false, true><<<attn_grid, kThreads, kHopperSmemBytes, stream>>>(
            q, q_i8, k_i8, v_f8_t, q_scale, k_scale, v_scale,
            k_sum_i64, prev_k_mean, nullptr, nullptr,
            out, nullptr, lse_out,
            heads, seq_q, seq_k, eff_q_start, q_cta_start, layout.num_q_cta, layout.num_k_blk,
            layout.seq_q_pad, layout.seq_k_pad, q_seq_stride, o_seq_stride, scale_log2);
    } else {
        err = configure_hopper_smem<false, false>();
        if (err != cudaSuccess) {
            return err;
        }
        attention_int8_fp8_wgmma_kernel<false, false><<<attn_grid, kThreads, kHopperSmemBytes, stream>>>(
            q, q_i8, k_i8, v_f8_t, q_scale, k_scale, v_scale,
            k_sum_i64, prev_k_mean, nullptr, nullptr,
            out, nullptr, nullptr,
            heads, seq_q, seq_k, eff_q_start, q_cta_start, layout.num_q_cta, layout.num_k_blk,
            layout.seq_q_pad, layout.seq_k_pad, q_seq_stride, o_seq_stride, scale_log2);
    }
    return cudaGetLastError();
}

}  // namespace strassen_attn
