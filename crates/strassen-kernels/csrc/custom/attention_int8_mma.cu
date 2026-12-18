// SPDX-License-Identifier: Apache-2.0
// Greenfield Class-A (`sm_80`/`86`/`89`/`120`/`121`) `qk_int_sv_i8`-Grade INT8 Dense & Sol
// Block-Sparse CUDA Attention Kernel Suite + C-ABI Entrypoints.
//
// Design highlights:
// - `CTA_Q = 128`, `CTA_K = 64`, `D = 128`, 8 warps (256 threads/CTA), 32.5 KiB static smem
//   (<= 48 KiB default, 3 CTAs/SM on SM86/89/120, zero cudaFuncSetAttribute).
// - 2-stage double-buffered `cp.async.cg.shared.global` pipeline for `K_i8` (`swizzle_128b`) and
//   pre-transposed `V_i8_T` (`swizzle_64b`), bank-conflict-free `ldmatrix.sync.aligned.m8n8.x4`.
// - Zero-smem in-register `u8` P packing (`__shfl_sync` + `__byte_perm`) feeding full-rate
//   `mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32` INT8 PV (ALWAYS enabled; eliminates the
//   half-rate BF16 PV trap on GeForce 4090/5090).
// - Native prefix-skip (`q_start_row`) so protected prefix rows are never computed twice.
// - Vectorized `ldmatrix.m8n8.x4(.trans)` 64-block Sol approximate branch (zero scalar BF16).
// - Compiled WITHOUT `--use_fast_math`, 100% CUDA Graph safe, INT8 MMA guarded against sm_103.

#include "attention_common.cuh"
#include "attention.h"

#ifdef STRASSEN_HAVE_COMFY_KITCHEN_SAGE_SOL
extern "C" int ck_block_sparse_attention_workspace_bytes(
    int batch,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim,
    size_t* out_bytes);
extern "C" int ck_block_sparse_attention_int8_mma(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    void* workspace,
    size_t workspace_bytes,
    int batch,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim,
    int q_start_row,
    int sink_q_tokens,
    int sink_k_tokens,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int64_t v_seq_stride,
    int64_t o_seq_stride,
    float scale,
    float tau,
    cudaStream_t stream);
extern "C" int ck_attention_int8_workspace_bytes(
    int batch,
    int heads,
    int kv_heads,
    int seq_q,
    int seq_k,
    int head_dim,
    size_t* out_bytes);
extern "C" int ck_attention_int8_mma(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    void* workspace,
    size_t workspace_bytes,
    int batch,
    int heads,
    int kv_heads,
    int seq_q,
    int seq_k,
    int head_dim,
    int q_start_row,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int64_t v_seq_stride,
    int64_t o_seq_stride,
    float scale,
    cudaStream_t stream);
#endif

namespace strassen_attn {
namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ != 1030

__device__ __forceinline__ void load_kv_tile_async(
    int8_t* __restrict__ s_k,
    int8_t* __restrict__ s_v_t,
    const int8_t* __restrict__ k_i8_head,
    const int8_t* __restrict__ v_i8_t_head,
    int kj,
    int seq_k_pad,
    int tid) {
    const int k_start = kj * kCtaK;
    const int8_t* k_tile = k_i8_head + static_cast<int64_t>(k_start) * kHeadDim;

    // 64 rows x 8 (16-byte) chunks = 512 chunks -> 2 chunks/thread across 256 threads.
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int chunk = tid + i * kThreads;
        const int r = chunk >> 3;
        const int col_bytes = (chunk & 7) << 4;
        cp_async_cg_16(s_k + swizzle_128b(r, col_bytes), k_tile + r * kHeadDim + col_bytes);
    }

    // Pre-transposed V_i8_T[128, seq_k_pad]: 128 channels x 4 (16-byte) chunks = 512 chunks -> 2/thread.
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int chunk = tid + i * kThreads;
        const int d = chunk >> 2;
        const int col_bytes = (chunk & 3) << 4;
        cp_async_cg_16(
            s_v_t + swizzle_64b(d, col_bytes),
            v_i8_t_head + static_cast<int64_t>(d) * seq_k_pad + k_start + col_bytes);
    }
}

__device__ __forceinline__ void load_q_bf16_128x128_swizzled(
    uint8_t* __restrict__ s_q_raw,
    const __nv_bfloat16* __restrict__ q_head,
    int q_cta_row,
    int seq_q,
    int64_t q_seq_stride,
    int tid) {
    // 128 rows x 16 (16-byte) chunks = 2048 chunks -> 8 chunks/thread across 256 threads.
    const bool aligned_16 =
        ((reinterpret_cast<uintptr_t>(q_head) & 15u) == 0u) && ((q_seq_stride & 7) == 0);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int chunk = tid + i * kThreads;
        const int r = chunk >> 4;
        const int c16 = chunk & 15;
        const int col_bytes = c16 << 4;
        const int col_elem = c16 << 3;
        uint8_t* dst = s_q_raw + swizzle_256b(r, col_bytes);
        const int g_row = q_cta_row + r;
        if (g_row < seq_q) {
            const __nv_bfloat16* src = q_head + static_cast<int64_t>(g_row) * q_seq_stride + col_elem;
            if (aligned_16) {
                cp_async_cg_16(dst, src);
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
    if (aligned_16) {
        cp_async_commit();
        cp_async_wait<0>();
    }
}

__device__ __forceinline__ uint32_t pack_p_quad_u8(
    float p0,
    float p1,
    float p2,
    float p3,
    int src_lo,
    int src_hi,
    uint32_t perm_sel) {
    const uint32_t u0 = quant_u8(p0 * 255.0f);
    const uint32_t u1 = quant_u8(p1 * 255.0f);
    const uint32_t u2 = quant_u8(p2 * 255.0f);
    const uint32_t u3 = quant_u8(p3 * 255.0f);
    const uint32_t pair = u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
    const uint32_t v_lo = __shfl_sync(0xffffffffu, pair, src_lo);
    const uint32_t v_hi = __shfl_sync(0xffffffffu, pair, src_hi);
    return __byte_perm(v_lo, v_hi, perm_sel);
}

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ != 1030

// ============================================================================
// 1. Class-A INT8 Dense & Sol Block-Sparse MMA Mainloop (`CTA_Q=128, CTA_K=64`)
// ============================================================================

template <bool kSparse, bool kReturnLse>
__global__ void __launch_bounds__(kThreads, 2) attention_int8_mma_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,
    const int8_t* __restrict__ q_i8,
    const int8_t* __restrict__ k_i8,
    const int8_t* __restrict__ v_i8_t,
    const float* __restrict__ q_scale,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const int64_t* __restrict__ k_sum_i64,
    const float* __restrict__ prev_k_mean,
    const __nv_bfloat16* __restrict__ k_c,
    const __nv_bfloat16* __restrict__ v_m,
    const int32_t* __restrict__ exact_counts,
    const int32_t* __restrict__ exact_indices,
    const uint32_t* __restrict__ exact_bitmask,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ lse_out,
    int heads,
    int seq_q,
    int seq_k,
    int q_start_row,
    int q_cta_start,
    int num_q_cta,
    int num_k_blk,
    int num_k_words,
    int seq_q_pad,
    int seq_k_pad,
    int64_t q_seq_stride,
    int64_t o_seq_stride,
    float scale_log2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ != 1030
    // 32.5 KiB static aligned shared memory (<= 48 KiB default, 3 CTAs/SM on SM86/89/120):
    // - Exact loop: s_k[2][64*128] (16 KiB) + s_v_t[2][128*64] (16 KiB) + s_v_scale[128] (512 B)
    // - Approx loop: s_q_bf16[128*128] (32 KiB), then s_kc[64*128] (16 KiB) + s_vm[64*128] (16 KiB)
    //   + s_bias[64] (256 B) + s_approx_idx[64] (256 B)
    // - Epilogue: s_out[128*128] BF16 (32 KiB) for coalesced 16-byte global stores
    __shared__ __align__(16) uint8_t s_raw[32 * 1024 + 512];
    int8_t* s_k_stage[2] = {
        reinterpret_cast<int8_t*>(s_raw),
        reinterpret_cast<int8_t*>(s_raw + 8192),
    };
    int8_t* s_v_stage[2] = {
        reinterpret_cast<int8_t*>(s_raw + 16384),
        reinterpret_cast<int8_t*>(s_raw + 24576),
    };
    float* s_v_scale = reinterpret_cast<float*>(s_raw + 32 * 1024);

    const int cta = blockIdx.x + q_cta_start;
    const int head = blockIdx.y;
    const int b = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int group_id = lane >> 2;      // 0..7 -> rows group_id and group_id + 8
    const int tid_in_group = lane & 3;   // 0..3 -> cols 2*t and 2*t + 1
    const int64_t bh = static_cast<int64_t>(b) * heads + head;
    const int q_cta_row = cta * kCtaQ;

    const float qs_warp = q_scale[bh * static_cast<int64_t>(num_q_cta * kWarps) + cta * kWarps + warp];

    if (tid < kHeadDim) {
        s_v_scale[tid] = v_scale[bh * kHeadDim + tid];
    }

    // 1. Load Q_i8[128, 128] (16 KiB) via cp.async into s_raw[0..16383] -> warp-resident q_reg[4][4].
    const int8_t* q_i8_blk =
        q_i8 + (bh * static_cast<int64_t>(seq_q_pad) + q_cta_row) * kHeadDim;
    int8_t* s_q = reinterpret_cast<int8_t*>(s_raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int chunk = tid + i * kThreads;
        const int r = chunk >> 3;
        const int col_bytes = (chunk & 7) << 4;
        cp_async_cg_16(s_q + swizzle_128b(r, col_bytes), q_i8_blk + r * kHeadDim + col_bytes);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    uint32_t q_reg[4][4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int qr = warp * 16 + (lane & 15);
        const int qc_bytes = ks * 32 + ((lane >> 4) << 4);
        const uint32_t q_addr = smem_u32addr(s_q + swizzle_128b(qr, qc_bytes));
        ldmatrix_x4(q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], q_addr);
    }
    __syncthreads();

    // Online softmax & FP32 output accumulator registers.
    float m_lo = -INFINITY;
    float m_hi = -INFINITY;
    float l_lo = 0.0f;
    float l_hi = 0.0f;
    float o_acc[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o_acc[nt][0] = 0.0f;
        o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f;
        o_acc[nt][3] = 0.0f;
    }

    const int8_t* k_i8_head = k_i8 + bh * static_cast<int64_t>(seq_k_pad) * kHeadDim;
    const int8_t* v_i8_t_head =
        v_i8_t + bh * static_cast<int64_t>(kHeadDim) * static_cast<int64_t>(seq_k_pad);

    const int num_exact = kSparse ? exact_counts[bh * num_q_cta + cta] : num_k_blk;
    const int32_t* exact_row = kSparse ? (exact_indices + (bh * num_q_cta + cta) * num_k_blk) : nullptr;

    // Quad shuffle constants for zero-smem in-register u8 P packing.
    const int src_base = lane & ~3;
    const int src_lo = src_base | ((tid_in_group & 1) << 1);
    const int src_hi = src_lo | 1;
    const uint32_t perm_sel = (tid_in_group < 2) ? 0x5410u : 0x7632u;

    // 2. 2-stage double-buffered cp.async exact KV loop (INT8 QK + native full-rate INT8 PV).
    if (num_exact > 0) {
        const int kj0 = kSparse ? exact_row[0] : 0;
        load_kv_tile_async(s_k_stage[0], s_v_stage[0], k_i8_head, v_i8_t_head, kj0, seq_k_pad, tid);
        cp_async_commit();

        for (int step = 0; step < num_exact; ++step) {
            const int stage = step & 1;
            const int next_stage = stage ^ 1;
            const int kj = kSparse ? exact_row[step] : step;

            // Prefetch next KV tile asynchronously while current stage executes QK + softmax + PV.
            if (step + 1 < num_exact) {
                const int kj_next = kSparse ? exact_row[step + 1] : (step + 1);
                load_kv_tile_async(
                    s_k_stage[next_stage], s_v_stage[next_stage],
                    k_i8_head, v_i8_t_head, kj_next, seq_k_pad, tid);
                cp_async_commit();
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            const int8_t* s_k_cur = s_k_stage[stage];
            const int8_t* s_v_cur = s_v_stage[stage];
            const int k_start = kj * kCtaK;
            const float ks_blk = k_scale[bh * num_k_blk + kj];
            const float dequant_scale_log2 = qs_warp * ks_blk * scale_log2;

            // 2a. INT8 QK^T via ldmatrix.m8n8.x4 + mma.m16n8k32.s8.s8.s32.
            int32_t s_i32[8][4];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                s_i32[nt][0] = 0;
                s_i32[nt][1] = 0;
                s_i32[nt][2] = 0;
                s_i32[nt][3] = 0;
            }
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int kc_bytes = ks * 32 + (((lane >> 3) & 1) << 4);
#pragma unroll
                for (int nt2 = 0; nt2 < 4; ++nt2) {
                    const int kr = nt2 * 16 + ((lane >> 4) << 3) + (lane & 7);
                    const uint32_t k_addr = smem_u32addr(s_k_cur + swizzle_128b(kr, kc_bytes));
                    uint32_t kb0, kb1, kb2, kb3;
                    ldmatrix_x4(kb0, kb1, kb2, kb3, k_addr);
                    mma_m16n8k32_s8_s8_s32(
                        s_i32[nt2 * 2][0], s_i32[nt2 * 2][1], s_i32[nt2 * 2][2], s_i32[nt2 * 2][3],
                        q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], kb0, kb1);
                    mma_m16n8k32_s8_s8_s32(
                        s_i32[nt2 * 2 + 1][0], s_i32[nt2 * 2 + 1][1],
                        s_i32[nt2 * 2 + 1][2], s_i32[nt2 * 2 + 1][3],
                        q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], kb2, kb3);
                }
            }

            // 2b. Dequantize + ragged tail mask + in-register FP32 online softmax.
            float s_tile[8][4];
            float row_max_lo = -INFINITY;
            float row_max_hi = -INFINITY;
            const bool partial_tile = (k_start + kCtaK) > seq_k;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                if (partial_tile) {
                    const int col0 = k_start + nt * 8 + tid_in_group * 2;
                    const int col1 = col0 + 1;
                    s_tile[nt][0] = (col0 < seq_k) ? (static_cast<float>(s_i32[nt][0]) * dequant_scale_log2) : -INFINITY;
                    s_tile[nt][1] = (col1 < seq_k) ? (static_cast<float>(s_i32[nt][1]) * dequant_scale_log2) : -INFINITY;
                    s_tile[nt][2] = (col0 < seq_k) ? (static_cast<float>(s_i32[nt][2]) * dequant_scale_log2) : -INFINITY;
                    s_tile[nt][3] = (col1 < seq_k) ? (static_cast<float>(s_i32[nt][3]) * dequant_scale_log2) : -INFINITY;
                } else {
                    s_tile[nt][0] = static_cast<float>(s_i32[nt][0]) * dequant_scale_log2;
                    s_tile[nt][1] = static_cast<float>(s_i32[nt][1]) * dequant_scale_log2;
                    s_tile[nt][2] = static_cast<float>(s_i32[nt][2]) * dequant_scale_log2;
                    s_tile[nt][3] = static_cast<float>(s_i32[nt][3]) * dequant_scale_log2;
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

            // 2c. Zero-smem in-register u8 P packing into m16n8k32 A-operand fragments.
            uint32_t p_reg[2][4];
            p_reg[0][0] = pack_p_quad_u8(
                s_tile[0][0], s_tile[0][1], s_tile[1][0], s_tile[1][1], src_lo, src_hi, perm_sel);
            p_reg[0][1] = pack_p_quad_u8(
                s_tile[0][2], s_tile[0][3], s_tile[1][2], s_tile[1][3], src_lo, src_hi, perm_sel);
            p_reg[0][2] = pack_p_quad_u8(
                s_tile[2][0], s_tile[2][1], s_tile[3][0], s_tile[3][1], src_lo, src_hi, perm_sel);
            p_reg[0][3] = pack_p_quad_u8(
                s_tile[2][2], s_tile[2][3], s_tile[3][2], s_tile[3][3], src_lo, src_hi, perm_sel);
            p_reg[1][0] = pack_p_quad_u8(
                s_tile[4][0], s_tile[4][1], s_tile[5][0], s_tile[5][1], src_lo, src_hi, perm_sel);
            p_reg[1][1] = pack_p_quad_u8(
                s_tile[4][2], s_tile[4][3], s_tile[5][2], s_tile[5][3], src_lo, src_hi, perm_sel);
            p_reg[1][2] = pack_p_quad_u8(
                s_tile[6][0], s_tile[6][1], s_tile[7][0], s_tile[7][1], src_lo, src_hi, perm_sel);
            p_reg[1][3] = pack_p_quad_u8(
                s_tile[6][2], s_tile[6][3], s_tile[7][2], s_tile[7][3], src_lo, src_hi, perm_sel);

            // 2d. Full-rate INT8 PV via ldmatrix.m8n8.x4 on pre-transposed V_i8_T + u8 x s8 MMA.
            // Per-channel v_scale / 255 is constant across exact tiles and applied once after the loop.
#pragma unroll
            for (int dt2 = 0; dt2 < 8; ++dt2) {
                int32_t d0_a = 0, d1_a = 0, d2_a = 0, d3_a = 0;
                int32_t d0_b = 0, d1_b = 0, d2_b = 0, d3_b = 0;
                const int vr = dt2 * 16 + ((lane >> 4) << 3) + (lane & 7);
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int vc_bytes = ks * 32 + (((lane >> 3) & 1) << 4);
                    const uint32_t v_addr = smem_u32addr(s_v_cur + swizzle_64b(vr, vc_bytes));
                    uint32_t vb0, vb1, vb2, vb3;
                    ldmatrix_x4(vb0, vb1, vb2, vb3, v_addr);
                    mma_m16n8k32_u8_s8_s32(
                        d0_a, d1_a, d2_a, d3_a,
                        p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3], vb0, vb1);
                    mma_m16n8k32_u8_s8_s32(
                        d0_b, d1_b, d2_b, d3_b,
                        p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3], vb2, vb3);
                }
                o_acc[dt2 * 2][0] = fmaf(o_acc[dt2 * 2][0], alpha_lo, static_cast<float>(d0_a));
                o_acc[dt2 * 2][1] = fmaf(o_acc[dt2 * 2][1], alpha_lo, static_cast<float>(d1_a));
                o_acc[dt2 * 2][2] = fmaf(o_acc[dt2 * 2][2], alpha_hi, static_cast<float>(d2_a));
                o_acc[dt2 * 2][3] = fmaf(o_acc[dt2 * 2][3], alpha_hi, static_cast<float>(d3_a));
                o_acc[dt2 * 2 + 1][0] = fmaf(o_acc[dt2 * 2 + 1][0], alpha_lo, static_cast<float>(d0_b));
                o_acc[dt2 * 2 + 1][1] = fmaf(o_acc[dt2 * 2 + 1][1], alpha_lo, static_cast<float>(d1_b));
                o_acc[dt2 * 2 + 1][2] = fmaf(o_acc[dt2 * 2 + 1][2], alpha_hi, static_cast<float>(d2_b));
                o_acc[dt2 * 2 + 1][3] = fmaf(o_acc[dt2 * 2 + 1][3], alpha_hi, static_cast<float>(d3_b));
            }
            __syncthreads();
        }
    }

    // Apply constant per-channel V dequantization factor `(v_scale[d] / 255.0f)` ONCE.
    {
        constexpr float kInv255 = 1.0f / 255.0f;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const float vs0 = s_v_scale[nt * 8 + tid_in_group * 2] * kInv255;
            const float vs1 = s_v_scale[nt * 8 + tid_in_group * 2 + 1] * kInv255;
            o_acc[nt][0] *= vs0;
            o_acc[nt][1] *= vs1;
            o_acc[nt][2] *= vs0;
            o_acc[nt][3] *= vs1;
        }
    }

    // 3. Vectorized Tensor-Core Sol Approximate Branch (unselected blocks streamed in 64-block tiles
    //    via cp.async + ldmatrix.m8n8.x4(.trans) -- zero scalar BF16 packing!).
    if (kSparse && num_exact < num_k_blk) {
        const __nv_bfloat16* q_head =
            q_bf16 + static_cast<int64_t>(b) * seq_q * q_seq_stride + static_cast<int64_t>(head) * kHeadDim;
        const __nv_bfloat16* kc_head = k_c + bh * static_cast<int64_t>(num_k_blk) * kHeadDim;
        const __nv_bfloat16* vm_head = v_m + bh * static_cast<int64_t>(num_k_blk) * kHeadDim;
        const uint32_t* mask_row = exact_bitmask + (bh * num_q_cta + cta) * num_k_words;

        // Reload Q_bf16[128, 128] (32 KiB) into swizzled s_raw -> per-warp q_bf_reg[8][4] via ldmatrix.
        load_q_bf16_128x128_swizzled(s_raw, q_head, q_cta_row, seq_q, q_seq_stride, tid);
        __syncthreads();

        uint32_t q_bf_reg[8][4];
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int qr = warp * 16 + (lane & 15);
            const int qc_bytes = ks * 32 + ((lane >> 4) << 4);
            const uint32_t q_addr = smem_u32addr(s_raw + swizzle_256b(qr, qc_bytes));
            ldmatrix_x4(q_bf_reg[ks][0], q_bf_reg[ks][1], q_bf_reg[ks][2], q_bf_reg[ks][3], q_addr);
        }
        __syncthreads();

        uint8_t* s_kc_raw = s_raw;                          // 16 KiB: [64, 128] BF16 swizzled
        uint8_t* s_vm_raw = s_raw + 16 * 1024;              // 16 KiB: [64, 128] BF16 swizzled
        float* s_bias = reinterpret_cast<float*>(s_raw + 32 * 1024);            // 256 B ([64])
        int32_t* s_approx_idx = reinterpret_cast<int32_t*>(s_raw + 32 * 1024 + 256);  // 256 B ([64])
        __shared__ int32_t s_batch_cnt;

        int word_cursor = 0;
        uint32_t cur_unselected = 0u;
        if (tid == 0) {
            if (num_k_words > 0) {
                const int valid_bits = min(32, num_k_blk);
                const uint32_t valid_mask =
                    (valid_bits == 32) ? 0xffffffffu : ((1u << valid_bits) - 1u);
                cur_unselected = (~mask_row[0]) & valid_mask;
            }
        }

        while (true) {
            if (tid == 0) {
                int cnt = 0;
                while (cnt < kCtaK) {
                    while (cur_unselected == 0u) {
                        ++word_cursor;
                        if (word_cursor >= num_k_words) {
                            break;
                        }
                        const int rem = num_k_blk - word_cursor * 32;
                        const int valid_bits = min(32, rem);
                        const uint32_t valid_mask =
                            (valid_bits == 32) ? 0xffffffffu : ((1u << valid_bits) - 1u);
                        cur_unselected = (~mask_row[word_cursor]) & valid_mask;
                    }
                    if (cur_unselected == 0u) {
                        break;
                    }
                    const int bit = __ffs(static_cast<int>(cur_unselected)) - 1;
                    cur_unselected &= (cur_unselected - 1u);
                    const int j = word_cursor * 32 + bit;
                    s_approx_idx[cnt] = j;
                    const int len_j = min(kSolBlockK, seq_k - j * kSolBlockK);
                    s_bias[cnt] = log2f(static_cast<float>(len_j));
                    ++cnt;
                }
                for (int s = cnt; s < kCtaK; ++s) {
                    s_bias[s] = -INFINITY;
                }
                s_batch_cnt = cnt;
            }
            __syncthreads();

            const int cnt = s_batch_cnt;
            if (cnt == 0) {
                break;
            }

            // Cooperative 16-byte cp.async load of K_c[cnt, 128] and V_m[cnt, 128] into swizzled smem.
            // 64 rows x 16 (16B) chunks = 1024 chunks -> 4 chunks/thread across 256 threads.
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int chunk = tid + i * kThreads;
                const int slot = chunk >> 4;
                const int c16 = chunk & 15;
                const int col_bytes = c16 << 4;
                const int col_elem = c16 << 3;
                uint8_t* dst_k = s_kc_raw + swizzle_256b(slot, col_bytes);
                uint8_t* dst_v = s_vm_raw + swizzle_256b(slot, col_bytes);
                if (slot < cnt) {
                    const int j = s_approx_idx[slot];
                    cp_async_cg_16(dst_k, kc_head + static_cast<int64_t>(j) * kHeadDim + col_elem);
                    cp_async_cg_16(dst_v, vm_head + static_cast<int64_t>(j) * kHeadDim + col_elem);
                } else {
                    *reinterpret_cast<uint4*>(dst_k) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(dst_v) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            cp_async_commit();
            cp_async_wait<0>();
            __syncthreads();

            // 8 n-tiles of width 8 cover 64 approximated blocks via ldmatrix.m8n8.x4 + BF16 MMA.
            float s_ap[8][4];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                s_ap[nt][0] = 0.0f;
                s_ap[nt][1] = 0.0f;
                s_ap[nt][2] = 0.0f;
                s_ap[nt][3] = 0.0f;
            }
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int kc_bytes = ks * 32 + (((lane >> 3) & 1) << 4);
#pragma unroll
                for (int nt2 = 0; nt2 < 4; ++nt2) {
                    const int kr = nt2 * 16 + ((lane >> 4) << 3) + (lane & 7);
                    const uint32_t k_addr = smem_u32addr(s_kc_raw + swizzle_256b(kr, kc_bytes));
                    uint32_t kb0, kb1, kb2, kb3;
                    ldmatrix_x4(kb0, kb1, kb2, kb3, k_addr);
                    mma_m16n8k16_bf16_f32(
                        s_ap[nt2 * 2][0], s_ap[nt2 * 2][1], s_ap[nt2 * 2][2], s_ap[nt2 * 2][3],
                        q_bf_reg[ks][0], q_bf_reg[ks][1], q_bf_reg[ks][2], q_bf_reg[ks][3],
                        kb0, kb1);
                    mma_m16n8k16_bf16_f32(
                        s_ap[nt2 * 2 + 1][0], s_ap[nt2 * 2 + 1][1],
                        s_ap[nt2 * 2 + 1][2], s_ap[nt2 * 2 + 1][3],
                        q_bf_reg[ks][0], q_bf_reg[ks][1], q_bf_reg[ks][2], q_bf_reg[ks][3],
                        kb2, kb3);
                }
            }

            float row_max_lo = -INFINITY;
            float row_max_hi = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int col0 = nt * 8 + tid_in_group * 2;
                const int col1 = col0 + 1;
                const float bias0 = s_bias[col0];
                const float bias1 = s_bias[col1];
                s_ap[nt][0] = (col0 < cnt) ? (s_ap[nt][0] * scale_log2 + bias0) : -INFINITY;
                s_ap[nt][1] = (col1 < cnt) ? (s_ap[nt][1] * scale_log2 + bias1) : -INFINITY;
                s_ap[nt][2] = (col0 < cnt) ? (s_ap[nt][2] * scale_log2 + bias0) : -INFINITY;
                s_ap[nt][3] = (col1 < cnt) ? (s_ap[nt][3] * scale_log2 + bias1) : -INFINITY;
                row_max_lo = fmaxf(row_max_lo, fmaxf(s_ap[nt][0], s_ap[nt][1]));
                row_max_hi = fmaxf(row_max_hi, fmaxf(s_ap[nt][2], s_ap[nt][3]));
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
            uint32_t p_bf_reg[4][4];
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int nt0 = ks * 2;
                const int nt1 = ks * 2 + 1;
                const float p00 = (m_new_lo > -INFINITY && s_ap[nt0][0] > -INFINITY)
                                      ? fast_exp2_f32(s_ap[nt0][0] - m_new_lo)
                                      : 0.0f;
                const float p01 = (m_new_lo > -INFINITY && s_ap[nt0][1] > -INFINITY)
                                      ? fast_exp2_f32(s_ap[nt0][1] - m_new_lo)
                                      : 0.0f;
                const float p10 = (m_new_hi > -INFINITY && s_ap[nt0][2] > -INFINITY)
                                      ? fast_exp2_f32(s_ap[nt0][2] - m_new_hi)
                                      : 0.0f;
                const float p11 = (m_new_hi > -INFINITY && s_ap[nt0][3] > -INFINITY)
                                      ? fast_exp2_f32(s_ap[nt0][3] - m_new_hi)
                                      : 0.0f;
                const float p02 = (m_new_lo > -INFINITY && s_ap[nt1][0] > -INFINITY)
                                      ? fast_exp2_f32(s_ap[nt1][0] - m_new_lo)
                                      : 0.0f;
                const float p03 = (m_new_lo > -INFINITY && s_ap[nt1][1] > -INFINITY)
                                      ? fast_exp2_f32(s_ap[nt1][1] - m_new_lo)
                                      : 0.0f;
                const float p12 = (m_new_hi > -INFINITY && s_ap[nt1][2] > -INFINITY)
                                      ? fast_exp2_f32(s_ap[nt1][2] - m_new_hi)
                                      : 0.0f;
                const float p13 = (m_new_hi > -INFINITY && s_ap[nt1][3] > -INFINITY)
                                      ? fast_exp2_f32(s_ap[nt1][3] - m_new_hi)
                                      : 0.0f;
                p_sum_lo += (p00 + p01) + (p02 + p03);
                p_sum_hi += (p10 + p11) + (p12 + p13);
                p_bf_reg[ks][0] = pack_bf16x2(p00, p01);
                p_bf_reg[ks][1] = pack_bf16x2(p10, p11);
                p_bf_reg[ks][2] = pack_bf16x2(p02, p03);
                p_bf_reg[ks][3] = pack_bf16x2(p12, p13);
            }
            p_sum_lo += __shfl_xor_sync(0xffffffffu, p_sum_lo, 1);
            p_sum_lo += __shfl_xor_sync(0xffffffffu, p_sum_lo, 2);
            p_sum_hi += __shfl_xor_sync(0xffffffffu, p_sum_hi, 1);
            p_sum_hi += __shfl_xor_sync(0xffffffffu, p_sum_hi, 2);

            l_lo = l_lo * alpha_lo + p_sum_lo;
            l_hi = l_hi * alpha_hi + p_sum_hi;
            m_lo = m_new_lo;
            m_hi = m_new_hi;

#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                o_acc[nt][0] *= alpha_lo;
                o_acc[nt][1] *= alpha_lo;
                o_acc[nt][2] *= alpha_hi;
                o_acc[nt][3] *= alpha_hi;
            }

            // 4 k=16 slices cover the 64 approximated blocks via ldmatrix.m8n8.x4.trans + BF16 MMA.
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int vr = ks * 16 + (lane & 15);
#pragma unroll
                for (int dt2 = 0; dt2 < 8; ++dt2) {
                    const int vc_bytes = dt2 * 32 + ((lane >> 4) << 4);
                    const uint32_t v_addr = smem_u32addr(s_vm_raw + swizzle_256b(vr, vc_bytes));
                    uint32_t vb0, vb1, vb2, vb3;
                    ldmatrix_x4_trans(vb0, vb1, vb2, vb3, v_addr);
                    mma_m16n8k16_bf16_f32(
                        o_acc[dt2 * 2][0], o_acc[dt2 * 2][1], o_acc[dt2 * 2][2], o_acc[dt2 * 2][3],
                        p_bf_reg[ks][0], p_bf_reg[ks][1], p_bf_reg[ks][2], p_bf_reg[ks][3],
                        vb0, vb1);
                    mma_m16n8k16_bf16_f32(
                        o_acc[dt2 * 2 + 1][0], o_acc[dt2 * 2 + 1][1],
                        o_acc[dt2 * 2 + 1][2], o_acc[dt2 * 2 + 1][3],
                        p_bf_reg[ks][0], p_bf_reg[ks][1], p_bf_reg[ks][2], p_bf_reg[ks][3],
                        vb2, vb3);
                }
            }
            __syncthreads();
        }
    }

    // 4. Epilogue: optional uncentered natural-log LSE + coalesced 16-byte BF16 global stores.
    const int row_lo = q_cta_row + warp * 16 + group_id;
    const int row_hi = row_lo + 8;
    const float inv_l_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
    const float inv_l_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;

    if (kReturnLse && lse_out != nullptr) {
        // Ensure all warps finished reading s_v_scale before reusing it for s_kmean[128].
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
                lse_out[(static_cast<int64_t>(b) * seq_q + row_lo) * heads + head] = lse_nat;
            }
            if (row_hi >= q_start_row && row_hi < seq_q) {
                const float lse_nat =
                    (l_hi > 0.0f) ? ((m_hi + log2f(l_hi) + acc_hi * scale_log2) * kLn2) : -INFINITY;
                lse_out[(static_cast<int64_t>(b) * seq_q + row_hi) * heads + head] = lse_nat;
            }
        }
    }

    // Stage BF16 output through s_raw (128 x 128 x 2B = 32 KiB) for coalesced 16-byte global stores.
    __nv_bfloat16* s_out = reinterpret_cast<__nv_bfloat16*>(s_raw);
    const int r_lo_local = warp * 16 + group_id;
    const int r_hi_local = r_lo_local + 8;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        const int d0 = nt * 8 + tid_in_group * 2;
        *reinterpret_cast<uint32_t*>(s_out + r_lo_local * kHeadDim + d0) =
            pack_bf16x2(o_acc[nt][0] * inv_l_lo, o_acc[nt][1] * inv_l_lo);
        *reinterpret_cast<uint32_t*>(s_out + r_hi_local * kHeadDim + d0) =
            pack_bf16x2(o_acc[nt][2] * inv_l_hi, o_acc[nt][3] * inv_l_hi);
    }
    __syncthreads();

    __nv_bfloat16* o_head =
        out + static_cast<int64_t>(b) * seq_q * o_seq_stride + static_cast<int64_t>(head) * kHeadDim;
    const bool o_aligned_16 =
        ((reinterpret_cast<uintptr_t>(o_head) & 15u) == 0u) && ((o_seq_stride & 7) == 0);
    // 128 rows x 16 (16-byte) chunks = 2048 chunks -> 8 coalesced stores/thread.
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
#else
    (void)q_bf16;
    (void)q_i8;
    (void)k_i8;
    (void)v_i8_t;
    (void)q_scale;
    (void)k_scale;
    (void)v_scale;
    (void)k_sum_i64;
    (void)prev_k_mean;
    (void)k_c;
    (void)v_m;
    (void)exact_counts;
    (void)exact_indices;
    (void)exact_bitmask;
    (void)out;
    (void)lse_out;
    (void)heads;
    (void)seq_q;
    (void)seq_k;
    (void)q_start_row;
    (void)q_cta_start;
    (void)num_q_cta;
    (void)num_k_blk;
    (void)num_k_words;
    (void)seq_q_pad;
    (void)seq_k_pad;
    (void)q_seq_stride;
    (void)o_seq_stride;
    (void)scale_log2;
#endif
}

// ============================================================================
// 2. Unified Host Pipeline Launcher (Class-A INT8 Dense & Sol Block-Sparse)
// ============================================================================

template <bool kSparse, bool kReturnLse>
cudaError_t launch_int8_sol_impl(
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
    cudaStream_t stream) {
    cudaError_t err = check_int8_tensor_core_arch();
    if (err != cudaSuccess) {
        return err;
    }
    if (q == nullptr || k == nullptr || v == nullptr || out == nullptr || workspace == nullptr) {
        return cudaErrorInvalidValue;
    }
    if (kReturnLse && lse_out == nullptr) {
        return cudaErrorInvalidValue;
    }
    if (prev_k_mean != nullptr && prev_k_mean == next_k_mean) {
        return cudaErrorInvalidValue;
    }

    WorkspaceLayout layout{};
    if (!compute_workspace_layout(batch, heads, seq_q, seq_k, head_dim, kSparse ? 1 : 0, &layout)) {
        return cudaErrorInvalidValue;
    }
    if (workspace_bytes < layout.total_bytes) {
        return cudaErrorInvalidValue;
    }

    const int eff_q_start = (q_start_row > 0) ? ((q_start_row < seq_q) ? q_start_row : seq_q) : 0;
    if (eff_q_start >= seq_q) {
        // All query rows belong to the protected prefix handled by the dense prefix launch.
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
    auto* v_i8_t = reinterpret_cast<int8_t*>(ws + layout.v_i8_t_off);
    auto* v_scale = reinterpret_cast<float*>(ws + layout.v_scale_off);

    __nv_bfloat16* q_c = kSparse ? reinterpret_cast<__nv_bfloat16*>(ws + layout.q_c_off) : nullptr;
    __nv_bfloat16* k_c = kSparse ? reinterpret_cast<__nv_bfloat16*>(ws + layout.k_c_off) : nullptr;
    __nv_bfloat16* v_m = kSparse ? reinterpret_cast<__nv_bfloat16*>(ws + layout.v_m_off) : nullptr;
    float* thresh = kSparse ? reinterpret_cast<float*>(ws + layout.thresh_off) : nullptr;
    int32_t* exact_counts = kSparse ? reinterpret_cast<int32_t*>(ws + layout.exact_counts_off) : nullptr;
    int32_t* exact_indices = kSparse ? reinterpret_cast<int32_t*>(ws + layout.exact_indices_off) : nullptr;
    uint32_t* exact_bitmask = kSparse ? reinterpret_cast<uint32_t*>(ws + layout.exact_bitmask_off) : nullptr;

    const float scale_log2 = scale * kLog2E;

    // 1. Deterministic fixed-point int64 K-mean (skip when prev_k_mean is supplied and next_k_mean unused).
    if (prev_k_mean == nullptr || next_k_mean != nullptr) {
        err = launch_kmean_i64(k, k_sum_i64, batch, heads, seq_k, k_seq_stride, stream);
        if (err != cudaSuccess) {
            return err;
        }
    }

    // 2. Single-read fused Q quantizer (+ optional Sol Q_c, skipping prefix CTAs).
    err = launch_quant_q_fused(
        q, q_i8, q_scale, q_c,
        batch, heads, seq_q, q_cta_start, layout.num_q_cta, layout.num_q_blk,
        layout.seq_q_pad, q_seq_stride, stream);
    if (err != cudaSuccess) {
        return err;
    }

    // 3. Single-read fused centered K quantizer (+ optional Sol centered K_c).
    err = launch_quant_k_fused(
        k, k_sum_i64, prev_k_mean, next_k_mean, k_i8, k_scale, k_c,
        batch, heads, seq_k, layout.num_k_blk, layout.seq_k_pad, k_seq_stride, stream);
    if (err != cudaSuccess) {
        return err;
    }

    // 4. Warp-tiled 2-pass pre-transposed INT8 V quantizer (current-call V-scales x 1.1) + Sol V_m.
    err = launch_quant_v_transposed(
        v, v_amax_partial, v_i8_t, v_scale, v_m,
        batch, heads, seq_k, layout.num_k_blk, layout.num_v_chunks, layout.seq_k_pad,
        v_seq_stride, stream);
    if (err != cudaSuccess) {
        return err;
    }

    // 5. Optional 1-pass cached-score 8-warp cooperative Sol routing.
    if (kSparse) {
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

    // 6. Class-A CTA_Q=128, CTA_K=64 (8-warp) 2-stage cp.async INT8 QK + INT8 PV MMA mainloop.
    const dim3 attn_grid(active_q_ctas, heads, batch);
    attention_int8_mma_kernel<kSparse, kReturnLse><<<attn_grid, kThreads, 0, stream>>>(
        q, q_i8, k_i8, v_i8_t, q_scale, k_scale, v_scale,
        k_sum_i64, prev_k_mean,
        k_c, v_m, exact_counts, exact_indices, exact_bitmask,
        out, lse_out,
        heads, seq_q, seq_k, eff_q_start, q_cta_start, layout.num_q_cta,
        layout.num_k_blk, layout.num_k_words, layout.seq_q_pad, layout.seq_k_pad,
        q_seq_stride, o_seq_stride, scale_log2);

    return cudaGetLastError();
}

inline bool valid_int8_attn_launch_args(
    const void* q,
    const void* k,
    const void* v,
    const void* out,
    const void* workspace,
    int batch,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim) {
    return q != nullptr && k != nullptr && v != nullptr && out != nullptr &&
           workspace != nullptr && batch > 0 && heads > 0 && seq_q > 0 && seq_k > 0 &&
           head_dim > 0;
}

inline int int8_attn_workspace_bytes_impl(
    int batch,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim,
    bool is_sparse,
    size_t* out_bytes) {
    if (out_bytes == nullptr || batch <= 0 || heads <= 0 || seq_q <= 0 || seq_k <= 0 ||
        head_dim <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    WorkspaceLayout layout{};
    const bool native_ok = compute_workspace_layout(
        batch, heads, seq_q, seq_k, head_dim, is_sparse ? 1 : 0, &layout);
    size_t total = native_ok ? layout.total_bytes : 0;
    bool any_ok = native_ok;
#ifdef STRASSEN_HAVE_COMFY_KITCHEN_SAGE_SOL
    size_t ck_bytes = 0;
    const int ck_rc = is_sparse
                          ? ck_block_sparse_attention_workspace_bytes(
                                batch, heads, seq_q, seq_k, head_dim, &ck_bytes)
                          : ck_attention_int8_workspace_bytes(
                                batch, heads, heads, seq_q, seq_k, head_dim, &ck_bytes);
    if (ck_rc == static_cast<int>(cudaSuccess)) {
        if (ck_bytes > total) {
            total = ck_bytes;
        }
        any_ok = true;
    } else if (!any_ok) {
        return (ck_rc == static_cast<int>(cudaErrorNotSupported))
                   ? static_cast<int>(cudaErrorNotSupported)
                   : static_cast<int>(cudaErrorInvalidValue);
    }
#else
    if (!any_ok && (head_dim != kHeadDim)) {
        return static_cast<int>(cudaErrorNotSupported);
    }
#endif
    if (!any_ok) {
        return (head_dim != kHeadDim)
                   ? static_cast<int>(cudaErrorNotSupported)
                   : static_cast<int>(cudaErrorInvalidValue);
    }
    *out_bytes = total;
    return static_cast<int>(cudaSuccess);
}

}  // namespace
}  // namespace strassen_attn

extern "C" {

STRASSEN_EXPORT int attention_workspace_bytes(
    const StrassenAttnDesc* desc,
    size_t* out_bytes) {
    if (desc == nullptr || out_bytes == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    switch (desc->mode) {
        case STRASSEN_ATTN_INT8_DENSE:
        case STRASSEN_ATTN_SOL_INT8:
            return strassen_attn::int8_attn_workspace_bytes_impl(
                desc->batch, desc->heads, desc->seq_q, desc->seq_k, desc->head_dim,
                desc->mode == STRASSEN_ATTN_SOL_INT8, out_bytes);
        case STRASSEN_ATTN_SAGE2_FP8:
        case STRASSEN_ATTN_SOL_WGMMA: {
            strassen_attn::HopperWorkspaceLayout layout{};
            if (!strassen_attn::compute_hopper_workspace_layout(
                    desc->batch, desc->heads, desc->seq_q, desc->seq_k, desc->head_dim,
                    (desc->mode == STRASSEN_ATTN_SOL_WGMMA) ? 1 : 0, &layout)) {
                return static_cast<int>(cudaErrorInvalidValue);
            }
            *out_bytes = layout.total_bytes;
            return static_cast<int>(cudaSuccess);
        }
        case STRASSEN_ATTN_FP8_DENSE:
        case STRASSEN_ATTN_SOL_FP8: {
            strassen_attn::BlackwellWorkspaceLayout layout{};
            if (!strassen_attn::compute_blackwell_workspace_layout(
                    desc->batch, desc->heads, desc->seq_q, desc->seq_k, desc->head_dim,
                    (desc->mode == STRASSEN_ATTN_SOL_FP8) ? 1 : 0, &layout)) {
                return static_cast<int>(cudaErrorInvalidValue);
            }
            *out_bytes = layout.total_bytes;
            return static_cast<int>(cudaSuccess);
        }
        default:
            return static_cast<int>(cudaErrorInvalidValue);
    }
}

STRASSEN_EXPORT int attention_forward(
    const StrassenAttnDesc* desc,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream) {
    if (desc == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const auto* qp = static_cast<const __nv_bfloat16*>(desc->q);
    const auto* kp = static_cast<const __nv_bfloat16*>(desc->k);
    const auto* vp = static_cast<const __nv_bfloat16*>(desc->v);
    auto* op = static_cast<__nv_bfloat16*>(desc->out);
    const bool ret_lse = (desc->lse_out != nullptr);
    cudaError_t err = cudaErrorInvalidValue;

    switch (desc->mode) {
        case STRASSEN_ATTN_INT8_DENSE:
#ifdef STRASSEN_HAVE_COMFY_KITCHEN_SAGE_SOL
            if (!ret_lse && desc->prev_k_mean == nullptr && desc->next_k_mean == nullptr &&
                strassen_attn::check_int8_tensor_core_arch() == cudaSuccess) {
                const int ck_rc = ck_attention_int8_mma(
                    desc->q, desc->k, desc->v, desc->out, workspace, workspace_bytes,
                    desc->batch, desc->heads, desc->heads, desc->seq_q, desc->seq_k,
                    desc->head_dim, desc->q_start_row,
                    desc->q_seq_stride, desc->k_seq_stride, desc->v_seq_stride, desc->o_seq_stride,
                    desc->scale, stream);
                if (ck_rc != static_cast<int>(cudaErrorNotSupported)) {
                    return ck_rc;
                }
            }
#endif
            if (!strassen_attn::valid_int8_attn_launch_args(
                    desc->q, desc->k, desc->v, desc->out, workspace,
                    desc->batch, desc->heads, desc->seq_q, desc->seq_k, desc->head_dim)) {
                return static_cast<int>(cudaErrorInvalidValue);
            }
            if (desc->head_dim != strassen_attn::kHeadDim) {
                // Native SM80 INT8 fallback only supports D=128; return NotSupported for any
                // other valid positive head_dim whenever comfy-kitchen declines or is absent
                // so Rust falls through cleanly to cuDNN.
                return static_cast<int>(cudaErrorNotSupported);
            }
            err = ret_lse
                      ? strassen_attn::launch_int8_sol_impl<false, true>(
                            qp, kp, vp, op, desc->lse_out, workspace, workspace_bytes,
                            desc->batch, desc->heads, desc->seq_q, desc->seq_k, desc->head_dim,
                            desc->q_seq_stride, desc->k_seq_stride, desc->v_seq_stride, desc->o_seq_stride,
                            desc->scale, 0.0f, desc->q_start_row, 0, 0,
                            desc->prev_k_mean, desc->next_k_mean, stream)
                      : strassen_attn::launch_int8_sol_impl<false, false>(
                            qp, kp, vp, op, nullptr, workspace, workspace_bytes,
                            desc->batch, desc->heads, desc->seq_q, desc->seq_k, desc->head_dim,
                            desc->q_seq_stride, desc->k_seq_stride, desc->v_seq_stride, desc->o_seq_stride,
                            desc->scale, 0.0f, desc->q_start_row, 0, 0,
                            desc->prev_k_mean, desc->next_k_mean, stream);
            break;
        case STRASSEN_ATTN_SOL_INT8:
#ifdef STRASSEN_HAVE_COMFY_KITCHEN_SAGE_SOL
            if (!ret_lse && desc->prev_k_mean == nullptr && desc->next_k_mean == nullptr &&
                strassen_attn::check_int8_tensor_core_arch() == cudaSuccess) {
                const int ck_rc = ck_block_sparse_attention_int8_mma(
                    desc->q, desc->k, desc->v, desc->out, workspace, workspace_bytes,
                    desc->batch, desc->heads, desc->seq_q, desc->seq_k, desc->head_dim,
                    desc->q_start_row, desc->sink_q_tokens, desc->sink_k_tokens,
                    desc->q_seq_stride, desc->k_seq_stride, desc->v_seq_stride, desc->o_seq_stride,
                    desc->scale, desc->tau, stream);
                if (ck_rc != static_cast<int>(cudaErrorNotSupported)) {
                    return ck_rc;
                }
            }
#endif
            if (!strassen_attn::valid_int8_attn_launch_args(
                    desc->q, desc->k, desc->v, desc->out, workspace,
                    desc->batch, desc->heads, desc->seq_q, desc->seq_k, desc->head_dim)) {
                return static_cast<int>(cudaErrorInvalidValue);
            }
            if (desc->head_dim != strassen_attn::kHeadDim) {
                return static_cast<int>(cudaErrorNotSupported);
            }
            err = ret_lse
                      ? strassen_attn::launch_int8_sol_impl<true, true>(
                            qp, kp, vp, op, desc->lse_out, workspace, workspace_bytes,
                            desc->batch, desc->heads, desc->seq_q, desc->seq_k, desc->head_dim,
                            desc->q_seq_stride, desc->k_seq_stride, desc->v_seq_stride, desc->o_seq_stride,
                            desc->scale, desc->tau, desc->q_start_row, desc->sink_q_tokens, desc->sink_k_tokens,
                            desc->prev_k_mean, desc->next_k_mean, stream)
                      : strassen_attn::launch_int8_sol_impl<true, false>(
                            qp, kp, vp, op, nullptr, workspace, workspace_bytes,
                            desc->batch, desc->heads, desc->seq_q, desc->seq_k, desc->head_dim,
                            desc->q_seq_stride, desc->k_seq_stride, desc->v_seq_stride, desc->o_seq_stride,
                            desc->scale, desc->tau, desc->q_start_row, desc->sink_q_tokens, desc->sink_k_tokens,
                            desc->prev_k_mean, desc->next_k_mean, stream);
            break;
        case STRASSEN_ATTN_SAGE2_FP8:
        case STRASSEN_ATTN_SOL_WGMMA:
            err = strassen_attn::launch_attn_wgmma_sm90(
                qp, kp, vp, op, desc->lse_out, workspace, workspace_bytes,
                desc->batch, desc->heads, desc->seq_q, desc->seq_k, desc->head_dim,
                desc->q_seq_stride, desc->k_seq_stride, desc->v_seq_stride, desc->o_seq_stride,
                desc->scale, desc->tau, desc->q_start_row, desc->sink_q_tokens, desc->sink_k_tokens,
                desc->prev_k_mean, desc->next_k_mean, (desc->mode == STRASSEN_ATTN_SOL_WGMMA), stream);
            break;
        case STRASSEN_ATTN_FP8_DENSE:
        case STRASSEN_ATTN_SOL_FP8:
            err = strassen_attn::launch_attn_tcgen05_sm100(
                qp, kp, vp, op, desc->lse_out, workspace, workspace_bytes,
                desc->batch, desc->heads, desc->seq_q, desc->seq_k, desc->head_dim,
                desc->q_seq_stride, desc->k_seq_stride, desc->v_seq_stride, desc->o_seq_stride,
                desc->scale, desc->tau, desc->q_start_row, desc->sink_q_tokens, desc->sink_k_tokens,
                (desc->mode == STRASSEN_ATTN_SOL_FP8), stream);
            break;
        default:
            err = cudaErrorInvalidValue;
            break;
    }
    return static_cast<int>(err);
}

STRASSEN_EXPORT int block_sparse_attention_workspace_bytes(
    int batch,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim,
    int sparse_mode,
    int /*int8_pv*/,
    int /*return_lse*/,
    size_t* out_bytes) {
    if (out_bytes == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    return strassen_attn::int8_attn_workspace_bytes_impl(
        batch, heads, seq_q, seq_k, head_dim, sparse_mode != 0, out_bytes);
}

STRASSEN_EXPORT int attention_int8_mma(
    const void* q,
    const void* k,
    const void* v,
    void* out,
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
    int /*int8_pv*/,
    const float* prev_k_mean,
    float* next_k_mean,
    cudaStream_t stream) {
    // Always execute the native full-rate INT8 QK + INT8 PV fast path.
#ifdef STRASSEN_HAVE_COMFY_KITCHEN_SAGE_SOL
    if (lse_out == nullptr && prev_k_mean == nullptr && next_k_mean == nullptr &&
        strassen_attn::check_int8_tensor_core_arch() == cudaSuccess) {
        const int ck_rc = ck_attention_int8_mma(
            q, k, v, out, workspace, workspace_bytes,
            batch, heads, heads, seq_q, seq_k, head_dim, 0,
            q_seq_stride, k_seq_stride, v_seq_stride, o_seq_stride,
            scale, stream);
        if (ck_rc != static_cast<int>(cudaErrorNotSupported)) {
            return ck_rc;
        }
    }
#endif
    if (!strassen_attn::valid_int8_attn_launch_args(
            q, k, v, out, workspace, batch, heads, seq_q, seq_k, head_dim)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (head_dim != strassen_attn::kHeadDim) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    const auto* qp = static_cast<const __nv_bfloat16*>(q);
    const auto* kp = static_cast<const __nv_bfloat16*>(k);
    const auto* vp = static_cast<const __nv_bfloat16*>(v);
    auto* op = static_cast<__nv_bfloat16*>(out);
    cudaError_t err = (lse_out != nullptr)
                          ? strassen_attn::launch_int8_sol_impl<false, true>(
                                qp, kp, vp, op, lse_out, workspace, workspace_bytes,
                                batch, heads, seq_q, seq_k, head_dim,
                                q_seq_stride, k_seq_stride, v_seq_stride, o_seq_stride,
                                scale, 0.0f, 0, 0, 0, prev_k_mean, next_k_mean, stream)
                          : strassen_attn::launch_int8_sol_impl<false, false>(
                                qp, kp, vp, op, nullptr, workspace, workspace_bytes,
                                batch, heads, seq_q, seq_k, head_dim,
                                q_seq_stride, k_seq_stride, v_seq_stride, o_seq_stride,
                                scale, 0.0f, 0, 0, 0, prev_k_mean, next_k_mean, stream);
    return static_cast<int>(err);
}

STRASSEN_EXPORT int block_sparse_attention_int8_mma(
    const void* q,
    const void* k,
    const void* v,
    void* out,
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
    int sink_q_tokens,
    int sink_k_tokens,
    int /*int8_pv*/,
    const float* prev_k_mean,
    float* next_k_mean,
    cudaStream_t stream) {
    // Always execute the native full-rate INT8 QK + INT8 PV fast path over all rows [0..seq_q).
    // Explicit prefix-row skipping (`q_start_row`) is exposed via `attention_forward(StrassenAttnDesc*)`.
#ifdef STRASSEN_HAVE_COMFY_KITCHEN_SAGE_SOL
    if (lse_out == nullptr && prev_k_mean == nullptr && next_k_mean == nullptr &&
        strassen_attn::check_int8_tensor_core_arch() == cudaSuccess) {
        const int ck_rc = ck_block_sparse_attention_int8_mma(
            q, k, v, out, workspace, workspace_bytes,
            batch, heads, seq_q, seq_k, head_dim, 0, sink_q_tokens, sink_k_tokens,
            q_seq_stride, k_seq_stride, v_seq_stride, o_seq_stride,
            scale, tau, stream);
        if (ck_rc != static_cast<int>(cudaErrorNotSupported)) {
            return ck_rc;
        }
    }
#endif
    if (!strassen_attn::valid_int8_attn_launch_args(
            q, k, v, out, workspace, batch, heads, seq_q, seq_k, head_dim)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (head_dim != strassen_attn::kHeadDim) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    const auto* qp = static_cast<const __nv_bfloat16*>(q);
    const auto* kp = static_cast<const __nv_bfloat16*>(k);
    const auto* vp = static_cast<const __nv_bfloat16*>(v);
    auto* op = static_cast<__nv_bfloat16*>(out);
    cudaError_t err = (lse_out != nullptr)
                          ? strassen_attn::launch_int8_sol_impl<true, true>(
                                qp, kp, vp, op, lse_out, workspace, workspace_bytes,
                                batch, heads, seq_q, seq_k, head_dim,
                                q_seq_stride, k_seq_stride, v_seq_stride, o_seq_stride,
                                scale, tau, 0, sink_q_tokens, sink_k_tokens,
                                prev_k_mean, next_k_mean, stream)
                          : strassen_attn::launch_int8_sol_impl<true, false>(
                                qp, kp, vp, op, nullptr, workspace, workspace_bytes,
                                batch, heads, seq_q, seq_k, head_dim,
                                q_seq_stride, k_seq_stride, v_seq_stride, o_seq_stride,
                                scale, tau, 0, sink_q_tokens, sink_k_tokens,
                                prev_k_mean, next_k_mean, stream);
    return static_cast<int>(err);
}

}  // extern "C"
