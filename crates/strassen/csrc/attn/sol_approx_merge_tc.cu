// SPDX-License-Identifier: Apache-2.0
// Pure CUDA C++ Tensor-Core `128x128` approximate-block & prefix-keys LSE merge kernels
// (`crates/strassen/csrc/attn/sol_approx_merge_tc.cu`).
//
// Shared by:
// - Hopper `sm_90a` `SolWgmma` sparse attention (bitmask mode)
// - Blackwell `sm_100a`/`sm_103a` `SolFp8` sparse attention (`4x2` pooled `256x128` super-tile mode)
// - Standalone C-ABI `strassen_sol_approx_merge_bf16` & `strassen_sol_merge_prefix_keys_bf16`
//
// Uses strictly SM80+ BF16 Tensor Cores (`ldmatrix.m8n8.x4(.trans)` + `mma.m16n8k16.f32.bf16`),
// zero INT8 instructions (100% legal on `sm_103` B300), compiled WITHOUT `--use_fast_math`.

#include "common.cuh"

namespace strassen_attn {
namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ void load_bf16_128x128_swizzled(
    uint8_t* __restrict__ s_dst_raw,
    const __nv_bfloat16* __restrict__ g_head,
    int row_base,
    int seq_len,
    int64_t seq_stride,
    int tid) {
    const bool aligned_16 =
        ((reinterpret_cast<uintptr_t>(g_head) & 15u) == 0u) && ((seq_stride & 7) == 0);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int chunk = tid + i * kThreads;
        const int r = chunk >> 4;
        const int c16 = chunk & 15;
        const int col_bytes = c16 << 4;
        const int col_elem = c16 << 3;
        uint8_t* dst = s_dst_raw + swizzle_256b(r, col_bytes);
        const int g_row = row_base + r;
        if (g_row < seq_len) {
            const __nv_bfloat16* src = g_head + static_cast<int64_t>(g_row) * seq_stride + col_elem;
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

__device__ __forceinline__ void load_bf16_128x128_linear(
    __nv_bfloat16* __restrict__ s_dst,
    const __nv_bfloat16* __restrict__ g_head,
    int row_base,
    int q_start_row,
    int seq_len,
    int64_t seq_stride,
    int tid) {
    const bool aligned_16 =
        ((reinterpret_cast<uintptr_t>(g_head) & 15u) == 0u) && ((seq_stride & 7) == 0);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int chunk = tid + i * kThreads;
        const int r = chunk >> 4;
        const int col_elem = (chunk & 15) << 3;
        __nv_bfloat16* dst = s_dst + r * kHeadDim + col_elem;
        const int g_row = row_base + r;
        if (g_row >= q_start_row && g_row < seq_len) {
            const __nv_bfloat16* src = g_head + static_cast<int64_t>(g_row) * seq_stride + col_elem;
            if (aligned_16) {
                cp_async_cg_16(dst, src);
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    dst[e] = src[e];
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

__device__ __forceinline__ void store_bf16_128x128_linear(
    __nv_bfloat16* __restrict__ g_head,
    const __nv_bfloat16* __restrict__ s_src,
    int row_base,
    int q_start_row,
    int seq_len,
    int64_t seq_stride,
    int tid) {
    const bool aligned_16 =
        ((reinterpret_cast<uintptr_t>(g_head) & 15u) == 0u) && ((seq_stride & 7) == 0);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int chunk = tid + i * kThreads;
        const int r = chunk >> 4;
        const int col_elem = (chunk & 15) << 3;
        const int g_row = row_base + r;
        if (g_row >= q_start_row && g_row < seq_len) {
            const __nv_bfloat16* src = s_src + r * kHeadDim + col_elem;
            __nv_bfloat16* dst = g_head + static_cast<int64_t>(g_row) * seq_stride + col_elem;
            if (aligned_16) {
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    dst[e] = src[e];
                }
            }
        }
    }
}

// Execute one 64-key BF16 Tensor-Core tile (`Q_bf[128,128] x K_bf[64,128]^T -> P x V_bf[64,128]`)
// accumulating into `(m_lo, m_hi, l_lo, l_hi, o_acc[16][4])`.
__device__ __forceinline__ void tc_bf16_tile_step(
    const uint32_t q_bf_reg[8][4],
    const uint8_t* __restrict__ s_k_raw,
    const uint8_t* __restrict__ s_v_raw,
    const float* __restrict__ s_bias,
    int cnt,
    float scale_log2,
    int lane,
    int tid_in_group,
    float& m_lo,
    float& m_hi,
    float& l_lo,
    float& l_hi,
    float o_acc[16][4]) {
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
            const uint32_t k_addr = smem_u32addr(s_k_raw + swizzle_256b(kr, kc_bytes));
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
        s_ap[nt][0] = (col0 < cnt && bias0 > -INFINITY) ? (s_ap[nt][0] * scale_log2 + bias0) : -INFINITY;
        s_ap[nt][1] = (col1 < cnt && bias1 > -INFINITY) ? (s_ap[nt][1] * scale_log2 + bias1) : -INFINITY;
        s_ap[nt][2] = (col0 < cnt && bias0 > -INFINITY) ? (s_ap[nt][2] * scale_log2 + bias0) : -INFINITY;
        s_ap[nt][3] = (col1 < cnt && bias1 > -INFINITY) ? (s_ap[nt][3] * scale_log2 + bias1) : -INFINITY;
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
        (m_lo == -INFINITY || m_new_lo == -INFINITY) ? 0.0f : exp2f(m_lo - m_new_lo);
    const float alpha_hi =
        (m_hi == -INFINITY || m_new_hi == -INFINITY) ? 0.0f : exp2f(m_hi - m_new_hi);

    float p_sum_lo = 0.0f;
    float p_sum_hi = 0.0f;
    uint32_t p_bf_reg[4][4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int nt0 = ks * 2;
        const int nt1 = ks * 2 + 1;
        const float p00 = (m_new_lo > -INFINITY && s_ap[nt0][0] > -INFINITY)
                              ? exp2f(s_ap[nt0][0] - m_new_lo)
                              : 0.0f;
        const float p01 = (m_new_lo > -INFINITY && s_ap[nt0][1] > -INFINITY)
                              ? exp2f(s_ap[nt0][1] - m_new_lo)
                              : 0.0f;
        const float p10 = (m_new_hi > -INFINITY && s_ap[nt0][2] > -INFINITY)
                              ? exp2f(s_ap[nt0][2] - m_new_hi)
                              : 0.0f;
        const float p11 = (m_new_hi > -INFINITY && s_ap[nt0][3] > -INFINITY)
                              ? exp2f(s_ap[nt0][3] - m_new_hi)
                              : 0.0f;
        const float p02 = (m_new_lo > -INFINITY && s_ap[nt1][0] > -INFINITY)
                              ? exp2f(s_ap[nt1][0] - m_new_lo)
                              : 0.0f;
        const float p03 = (m_new_lo > -INFINITY && s_ap[nt1][1] > -INFINITY)
                              ? exp2f(s_ap[nt1][1] - m_new_lo)
                              : 0.0f;
        const float p12 = (m_new_hi > -INFINITY && s_ap[nt1][2] > -INFINITY)
                              ? exp2f(s_ap[nt1][2] - m_new_hi)
                              : 0.0f;
        const float p13 = (m_new_hi > -INFINITY && s_ap[nt1][3] > -INFINITY)
                              ? exp2f(s_ap[nt1][3] - m_new_hi)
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

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int vr = ks * 16 + (lane & 15);
#pragma unroll
        for (int dt2 = 0; dt2 < 8; ++dt2) {
            const int vc_bytes = dt2 * 32 + ((lane >> 4) << 4);
            const uint32_t v_addr = smem_u32addr(s_v_raw + swizzle_256b(vr, vc_bytes));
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
}

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// ============================================================================
// 1. Tensor-Core `128x128` Sol Approximate LSE Merge (Bitmask Mode — Hopper SolWgmma)
// ============================================================================

__global__ void __launch_bounds__(kThreads, 2) sol_approx_merge_bitmask_tc_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_c,
    const __nv_bfloat16* __restrict__ v_m,
    const uint32_t* __restrict__ exact_bitmask,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ lse_bh_io,
    float* __restrict__ lse_bsh_out,
    const int64_t* __restrict__ k_sum_i64,
    const float* __restrict__ prev_k_mean,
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
    float scale_log2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // 32.5 KiB static smem: <= 48 KiB default, high occupancy across SM80..SM121.
    __shared__ __align__(16) uint8_t s_raw[32 * 1024 + 512];
    uint8_t* s_kc_raw = s_raw;
    uint8_t* s_vm_raw = s_raw + 16 * 1024;
    float* s_bias = reinterpret_cast<float*>(s_raw + 32 * 1024);
    int32_t* s_idx = reinterpret_cast<int32_t*>(s_raw + 32 * 1024 + 256);
    __shared__ int32_t s_batch_cnt;

    const int cta = blockIdx.x + q_cta_start;
    const int head = blockIdx.y;
    const int b = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int group_id = lane >> 2;
    const int tid_in_group = lane & 3;
    const int64_t bh = static_cast<int64_t>(b) * heads + head;
    const int q_cta_row = cta * kCtaQ;

    const __nv_bfloat16* q_head =
        q + static_cast<int64_t>(b) * seq_q * q_seq_stride + static_cast<int64_t>(head) * kHeadDim;
    __nv_bfloat16* o_head =
        out + static_cast<int64_t>(b) * seq_q * o_seq_stride + static_cast<int64_t>(head) * kHeadDim;
    const __nv_bfloat16* kc_head = k_c + bh * static_cast<int64_t>(num_k_blk) * kHeadDim;
    const __nv_bfloat16* vm_head = v_m + bh * static_cast<int64_t>(num_k_blk) * kHeadDim;
    const uint32_t* mask_row = exact_bitmask + (bh * num_q_cta + cta) * num_k_words;

    // 1. Load Q[128, 128] BF16 -> warp-resident q_bf_reg[8][4].
    load_bf16_128x128_swizzled(s_raw, q_head, q_cta_row, seq_q, q_seq_stride, tid);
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

    // 2. Stream unselected 64-token (K_c, V_m) blocks in 2 x 64 = 128-block super-waves.
    int word_cursor = 0;
    uint32_t cur_unselected = 0u;
    if (tid == 0 && num_k_words > 0) {
        const int valid_bits = min(32, num_k_blk);
        const uint32_t valid_mask = (valid_bits == 32) ? 0xffffffffu : ((1u << valid_bits) - 1u);
        cur_unselected = (~mask_row[0]) & valid_mask;
    }

    bool had_any_approx = false;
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
                s_idx[cnt] = j;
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
        had_any_approx = true;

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
                const int j = s_idx[slot];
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

        tc_bf16_tile_step(
            q_bf_reg, s_kc_raw, s_vm_raw, s_bias, cnt, scale_log2,
            lane, tid_in_group, m_lo, m_hi, l_lo, l_hi, o_acc);
        __syncthreads();
    }

    // 3. In-place exact LSE merge into `(out, lse_bh_io)` + optional uncentered `lse_bsh_out`.
    const int r_lo_local = warp * 16 + group_id;
    const int r_hi_local = r_lo_local + 8;
    const int row_lo = q_cta_row + r_lo_local;
    const int row_hi = q_cta_row + r_hi_local;
    const bool live_lo = (row_lo >= q_start_row && row_lo < seq_q);
    const bool live_hi = (row_hi >= q_start_row && row_hi < seq_q);

    const float lse_ex_lo = live_lo ? (lse_bh_io[bh * seq_q + row_lo] * kLog2E) : -INFINITY;
    const float lse_ex_hi = live_hi ? (lse_bh_io[bh * seq_q + row_hi] * kLog2E) : -INFINITY;
    const float lse_ap_lo = (l_lo > 0.0f) ? (m_lo + log2f(fmaxf(l_lo, 1e-30f))) : -INFINITY;
    const float lse_ap_hi = (l_hi > 0.0f) ? (m_hi + log2f(fmaxf(l_hi, 1e-30f))) : -INFINITY;

    const float top_lo = fmaxf(lse_ex_lo, lse_ap_lo);
    const float top_hi = fmaxf(lse_ex_hi, lse_ap_hi);
    const float w_ex_lo =
        (lse_ex_lo > -INFINITY && top_lo > -INFINITY) ? exp2f(lse_ex_lo - top_lo) : 0.0f;
    const float w_ap_lo =
        (lse_ap_lo > -INFINITY && top_lo > -INFINITY) ? exp2f(lse_ap_lo - top_lo) : 0.0f;
    const float w_ex_hi =
        (lse_ex_hi > -INFINITY && top_hi > -INFINITY) ? exp2f(lse_ex_hi - top_hi) : 0.0f;
    const float w_ap_hi =
        (lse_ap_hi > -INFINITY && top_hi > -INFINITY) ? exp2f(lse_ap_hi - top_hi) : 0.0f;

    const float denom_lo = w_ex_lo + w_ap_lo;
    const float denom_hi = w_ex_hi + w_ap_hi;
    const float inv_denom_lo = (denom_lo > 0.0f) ? (1.0f / denom_lo) : 0.0f;
    const float inv_denom_hi = (denom_hi > 0.0f) ? (1.0f / denom_hi) : 0.0f;
    const float inv_l_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
    const float inv_l_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;

    if (had_any_approx) {
        __nv_bfloat16* s_out = reinterpret_cast<__nv_bfloat16*>(s_raw);
        load_bf16_128x128_linear(s_out, o_head, q_cta_row, q_start_row, seq_q, o_seq_stride, tid);
        __syncthreads();

#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int d0 = nt * 8 + tid_in_group * 2;
            if (live_lo && l_lo > 0.0f) {
                const uint32_t raw_lo = *reinterpret_cast<const uint32_t*>(s_out + r_lo_local * kHeadDim + d0);
                const float2 ex = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_lo));
                const float m0 = (ex.x * w_ex_lo + (o_acc[nt][0] * inv_l_lo) * w_ap_lo) * inv_denom_lo;
                const float m1 = (ex.y * w_ex_lo + (o_acc[nt][1] * inv_l_lo) * w_ap_lo) * inv_denom_lo;
                *reinterpret_cast<uint32_t*>(s_out + r_lo_local * kHeadDim + d0) = pack_bf16x2(m0, m1);
            }
            if (live_hi && l_hi > 0.0f) {
                const uint32_t raw_hi = *reinterpret_cast<const uint32_t*>(s_out + r_hi_local * kHeadDim + d0);
                const float2 ex = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_hi));
                const float m0 = (ex.x * w_ex_hi + (o_acc[nt][2] * inv_l_hi) * w_ap_hi) * inv_denom_hi;
                const float m1 = (ex.y * w_ex_hi + (o_acc[nt][3] * inv_l_hi) * w_ap_hi) * inv_denom_hi;
                *reinterpret_cast<uint32_t*>(s_out + r_hi_local * kHeadDim + d0) = pack_bf16x2(m0, m1);
            }
        }
        __syncthreads();
        store_bf16_128x128_linear(o_head, s_out, q_cta_row, q_start_row, seq_q, o_seq_stride, tid);
    }

    const float merged_log2_lo = (denom_lo > 0.0f) ? (top_lo + log2f(fmaxf(denom_lo, 1e-30f))) : -INFINITY;
    const float merged_log2_hi = (denom_hi > 0.0f) ? (top_hi + log2f(fmaxf(denom_hi, 1e-30f))) : -INFINITY;

    if (tid_in_group == 0) {
        if (live_lo) {
            lse_bh_io[bh * seq_q + row_lo] = (merged_log2_lo > -INFINITY) ? (merged_log2_lo * kLn2) : -INFINITY;
        }
        if (live_hi) {
            lse_bh_io[bh * seq_q + row_hi] = (merged_log2_hi > -INFINITY) ? (merged_log2_hi * kLn2) : -INFINITY;
        }
    }

    if (lse_bsh_out != nullptr) {
        __syncthreads();
        float* s_kmean = s_bias;  // 512 B at s_raw + 32 KiB
        if (tid < kHeadDim) {
            float km = 0.0f;
            if (prev_k_mean != nullptr) {
                km = prev_k_mean[bh * kHeadDim + tid];
            } else if (k_sum_i64 != nullptr) {
                km = static_cast<float>(k_sum_i64[bh * kHeadDim + tid]) /
                     (static_cast<float>(seq_k) * kSumOne);
            }
            s_kmean[tid] = km;
        }
        __syncthreads();

        float dot_lo = 0.0f;
        if (live_lo && (prev_k_mean != nullptr || k_sum_i64 != nullptr)) {
            const __nv_bfloat16* qr = q_head + static_cast<int64_t>(row_lo) * q_seq_stride;
#pragma unroll
            for (int d = tid_in_group; d < kHeadDim; d += 4) {
                dot_lo += bf16_to_f32(qr[d]) * s_kmean[d];
            }
        }
        dot_lo += __shfl_xor_sync(0xffffffffu, dot_lo, 1);
        dot_lo += __shfl_xor_sync(0xffffffffu, dot_lo, 2);

        float dot_hi = 0.0f;
        if (live_hi && (prev_k_mean != nullptr || k_sum_i64 != nullptr)) {
            const __nv_bfloat16* qr = q_head + static_cast<int64_t>(row_hi) * q_seq_stride;
#pragma unroll
            for (int d = tid_in_group; d < kHeadDim; d += 4) {
                dot_hi += bf16_to_f32(qr[d]) * s_kmean[d];
            }
        }
        dot_hi += __shfl_xor_sync(0xffffffffu, dot_hi, 1);
        dot_hi += __shfl_xor_sync(0xffffffffu, dot_hi, 2);

        if (tid_in_group == 0) {
            if (live_lo) {
                const float lse_nat = (merged_log2_lo > -INFINITY)
                                          ? ((merged_log2_lo + dot_lo * scale_log2) * kLn2)
                                          : -INFINITY;
                lse_bsh_out[(static_cast<int64_t>(b) * seq_q + row_lo) * heads + head] = lse_nat;
            }
            if (live_hi) {
                const float lse_nat = (merged_log2_hi > -INFINITY)
                                          ? ((merged_log2_hi + dot_hi * scale_log2) * kLn2)
                                          : -INFINITY;
                lse_bsh_out[(static_cast<int64_t>(b) * seq_q + row_hi) * heads + head] = lse_nat;
            }
        }
    }
#else
    (void)q; (void)k_c; (void)v_m; (void)exact_bitmask; (void)out; (void)lse_bh_io;
    (void)lse_bsh_out; (void)k_sum_i64; (void)prev_k_mean; (void)heads; (void)seq_q;
    (void)seq_k; (void)q_start_row; (void)q_cta_start; (void)num_q_cta; (void)num_k_blk;
    (void)num_k_words; (void)q_seq_stride; (void)o_seq_stride; (void)scale_log2;
#endif
}

// ============================================================================
// 2. Tensor-Core `128x128` Sol Approximate LSE Merge (Pooled Mask — Blackwell SolFp8 & C-ABI)
// ============================================================================

__global__ void __launch_bounds__(kThreads, 2) sol_approx_merge_pooled_tc_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_c,
    const __nv_bfloat16* __restrict__ v_m,
    const int8_t* __restrict__ pooled_mask,
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ lse_bh,
    float* __restrict__ lse_bsh_out,
    int heads,
    int seq_q,
    int seq_k,
    int q_start_row,
    int q_cta_start,
    int num_k_blk,
    int q_tiles,
    int k_tiles,
    int tile_q_blocks,
    int tile_k_blocks,
    int64_t q_seq_stride,
    int64_t o_seq_stride,
    float scale_log2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) uint8_t s_raw[32 * 1024 + 512];
    uint8_t* s_kc_raw = s_raw;
    uint8_t* s_vm_raw = s_raw + 16 * 1024;
    float* s_bias0 = reinterpret_cast<float*>(s_raw + 32 * 1024);
    int32_t* s_idx = reinterpret_cast<int32_t*>(s_raw + 32 * 1024 + 256);
    __shared__ float s_bias1[kCtaK];
    __shared__ int32_t s_batch_cnt;

    const int cta = blockIdx.x + q_cta_start;
    const int head = blockIdx.y;
    const int b = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int group_id = lane >> 2;
    const int tid_in_group = lane & 3;
    const int64_t bh = static_cast<int64_t>(b) * heads + head;
    const int q_cta_row = cta * kCtaQ;

    const int q_tile_rows = tile_q_blocks * kSolBlockQ;
    const int q_tile0 = min(q_tiles - 1, q_cta_row / q_tile_rows);
    const int q_tile1 = min(q_tiles - 1, (q_cta_row + kSolBlockQ) / q_tile_rows);
    const bool split_q_tiles = (q_tile1 != q_tile0);

    const int8_t* pooled_row0 = pooled_mask + (bh * q_tiles + q_tile0) * k_tiles;
    const int8_t* pooled_row1 = pooled_mask + (bh * q_tiles + q_tile1) * k_tiles;

    const __nv_bfloat16* q_head =
        q + static_cast<int64_t>(b) * seq_q * q_seq_stride + static_cast<int64_t>(head) * kHeadDim;
    __nv_bfloat16* o_head =
        out + static_cast<int64_t>(b) * seq_q * o_seq_stride + static_cast<int64_t>(head) * kHeadDim;
    const __nv_bfloat16* kc_head = k_c + bh * static_cast<int64_t>(num_k_blk) * kHeadDim;
    const __nv_bfloat16* vm_head = v_m + bh * static_cast<int64_t>(num_k_blk) * kHeadDim;

    load_bf16_128x128_swizzled(s_raw, q_head, q_cta_row, seq_q, q_seq_stride, tid);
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

    bool had_any_approx = false;
    int j_cursor = 0;
    // Uniform loop exit via `s_batch_cnt == 0` (matching `sol_approx_merge_bitmask_tc_kernel`):
    // only thread 0 advances `j_cursor`, so testing `j_cursor < num_k_blk` in the loop condition
    // causes thread 0 to exit while peers re-enter `__syncthreads()` on nonempty final tails!
    while (true) {
        if (tid == 0) {
            int cnt = 0;
            while (cnt < kCtaK && j_cursor < num_k_blk) {
                const int j = j_cursor++;
                const int kt = j / tile_k_blocks;
                const bool keep0 = (kt >= k_tiles) || (pooled_row0[kt] == 0);
                const bool keep1 = split_q_tiles ? ((kt >= k_tiles) || (pooled_row1[kt] == 0)) : keep0;
                if (keep0 || keep1) {
                    s_idx[cnt] = j;
                    const int len_j = min(kSolBlockK, seq_k - j * kSolBlockK);
                    const float bias_val = log2f(static_cast<float>(len_j));
                    s_bias0[cnt] = keep0 ? bias_val : -INFINITY;
                    if (split_q_tiles) {
                        s_bias1[cnt] = keep1 ? bias_val : -INFINITY;
                    }
                    ++cnt;
                }
            }
            for (int s = cnt; s < kCtaK; ++s) {
                s_bias0[s] = -INFINITY;
                if (split_q_tiles) {
                    s_bias1[s] = -INFINITY;
                }
            }
            s_batch_cnt = cnt;
        }
        __syncthreads();

        const int cnt = s_batch_cnt;
        if (cnt == 0) {
            break;
        }
        had_any_approx = true;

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
                const int j = s_idx[slot];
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

        const float* warp_bias = (split_q_tiles && warp >= 4) ? s_bias1 : s_bias0;
        tc_bf16_tile_step(
            q_bf_reg, s_kc_raw, s_vm_raw, warp_bias, cnt, scale_log2,
            lane, tid_in_group, m_lo, m_hi, l_lo, l_hi, o_acc);
        __syncthreads();
    }

    const int r_lo_local = warp * 16 + group_id;
    const int r_hi_local = r_lo_local + 8;
    const int row_lo = q_cta_row + r_lo_local;
    const int row_hi = q_cta_row + r_hi_local;
    const bool live_lo = (row_lo >= q_start_row && row_lo < seq_q);
    const bool live_hi = (row_hi >= q_start_row && row_hi < seq_q);

    const float lse_ex_lo = live_lo ? (lse_bh[bh * seq_q + row_lo] * kLog2E) : -INFINITY;
    const float lse_ex_hi = live_hi ? (lse_bh[bh * seq_q + row_hi] * kLog2E) : -INFINITY;
    const float lse_ap_lo = (l_lo > 0.0f) ? (m_lo + log2f(fmaxf(l_lo, 1e-30f))) : -INFINITY;
    const float lse_ap_hi = (l_hi > 0.0f) ? (m_hi + log2f(fmaxf(l_hi, 1e-30f))) : -INFINITY;

    const float top_lo = fmaxf(lse_ex_lo, lse_ap_lo);
    const float top_hi = fmaxf(lse_ex_hi, lse_ap_hi);
    const float w_ex_lo =
        (lse_ex_lo > -INFINITY && top_lo > -INFINITY) ? exp2f(lse_ex_lo - top_lo) : 0.0f;
    const float w_ap_lo =
        (lse_ap_lo > -INFINITY && top_lo > -INFINITY) ? exp2f(lse_ap_lo - top_lo) : 0.0f;
    const float w_ex_hi =
        (lse_ex_hi > -INFINITY && top_hi > -INFINITY) ? exp2f(lse_ex_hi - top_hi) : 0.0f;
    const float w_ap_hi =
        (lse_ap_hi > -INFINITY && top_hi > -INFINITY) ? exp2f(lse_ap_hi - top_hi) : 0.0f;

    const float denom_lo = w_ex_lo + w_ap_lo;
    const float denom_hi = w_ex_hi + w_ap_hi;
    const float inv_denom_lo = (denom_lo > 0.0f) ? (1.0f / denom_lo) : 0.0f;
    const float inv_denom_hi = (denom_hi > 0.0f) ? (1.0f / denom_hi) : 0.0f;
    const float inv_l_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
    const float inv_l_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;

    if (had_any_approx) {
        __nv_bfloat16* s_out = reinterpret_cast<__nv_bfloat16*>(s_raw);
        load_bf16_128x128_linear(s_out, o_head, q_cta_row, q_start_row, seq_q, o_seq_stride, tid);
        __syncthreads();
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int d0 = nt * 8 + tid_in_group * 2;
            if (live_lo && l_lo > 0.0f) {
                const uint32_t raw_lo = *reinterpret_cast<const uint32_t*>(s_out + r_lo_local * kHeadDim + d0);
                const float2 ex = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_lo));
                const float m0 = (ex.x * w_ex_lo + (o_acc[nt][0] * inv_l_lo) * w_ap_lo) * inv_denom_lo;
                const float m1 = (ex.y * w_ex_lo + (o_acc[nt][1] * inv_l_lo) * w_ap_lo) * inv_denom_lo;
                *reinterpret_cast<uint32_t*>(s_out + r_lo_local * kHeadDim + d0) = pack_bf16x2(m0, m1);
            }
            if (live_hi && l_hi > 0.0f) {
                const uint32_t raw_hi = *reinterpret_cast<const uint32_t*>(s_out + r_hi_local * kHeadDim + d0);
                const float2 ex = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_hi));
                const float m0 = (ex.x * w_ex_hi + (o_acc[nt][2] * inv_l_hi) * w_ap_hi) * inv_denom_hi;
                const float m1 = (ex.y * w_ex_hi + (o_acc[nt][3] * inv_l_hi) * w_ap_hi) * inv_denom_hi;
                *reinterpret_cast<uint32_t*>(s_out + r_hi_local * kHeadDim + d0) = pack_bf16x2(m0, m1);
            }
        }
        __syncthreads();
        store_bf16_128x128_linear(o_head, s_out, q_cta_row, q_start_row, seq_q, o_seq_stride, tid);
    }

    if (lse_bsh_out != nullptr && tid_in_group == 0) {
        if (live_lo) {
            const float merged_nat = (denom_lo > 0.0f) ? ((top_lo + log2f(fmaxf(denom_lo, 1e-30f))) * kLn2) : -INFINITY;
            lse_bsh_out[(static_cast<int64_t>(b) * seq_q + row_lo) * heads + head] = merged_nat;
        }
        if (live_hi) {
            const float merged_nat = (denom_hi > 0.0f) ? ((top_hi + log2f(fmaxf(denom_hi, 1e-30f))) * kLn2) : -INFINITY;
            lse_bsh_out[(static_cast<int64_t>(b) * seq_q + row_hi) * heads + head] = merged_nat;
        }
    }
#else
    (void)q; (void)k_c; (void)v_m; (void)pooled_mask; (void)out; (void)lse_bh; (void)lse_bsh_out;
    (void)heads; (void)seq_q; (void)seq_k; (void)q_start_row; (void)q_cta_start; (void)num_k_blk;
    (void)q_tiles; (void)k_tiles; (void)tile_q_blocks; (void)tile_k_blocks;
    (void)q_seq_stride; (void)o_seq_stride; (void)scale_log2;
#endif
}

// ============================================================================
// 3. Tensor-Core `128x64` Prefix-Keys Exact LSE Merge (`strassen_sol_merge_prefix_keys_bf16`)
// ============================================================================

__global__ void __launch_bounds__(kThreads, 2) sol_merge_prefix_keys_tc_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_prefix,
    const __nv_bfloat16* __restrict__ v_prefix,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ lse_bsh_io,
    int heads,
    int seq_q,
    int seq_prefix,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int64_t v_seq_stride,
    int64_t o_seq_stride,
    float scale_log2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) uint8_t s_raw[32 * 1024 + 256];
    uint8_t* s_k_raw = s_raw;
    uint8_t* s_v_raw = s_raw + 16 * 1024;
    float* s_zero_bias = reinterpret_cast<float*>(s_raw + 32 * 1024);

    const int cta = blockIdx.x;
    const int head = blockIdx.y;
    const int b = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int group_id = lane >> 2;
    const int tid_in_group = lane & 3;
    const int q_cta_row = cta * kCtaQ;

    if (tid < kCtaK) {
        s_zero_bias[tid] = 0.0f;
    }

    const __nv_bfloat16* q_head =
        q + static_cast<int64_t>(b) * seq_q * q_seq_stride + static_cast<int64_t>(head) * kHeadDim;
    const __nv_bfloat16* k_head =
        k_prefix + static_cast<int64_t>(b) * seq_prefix * k_seq_stride + static_cast<int64_t>(head) * kHeadDim;
    const __nv_bfloat16* v_head =
        v_prefix + static_cast<int64_t>(b) * seq_prefix * v_seq_stride + static_cast<int64_t>(head) * kHeadDim;
    __nv_bfloat16* o_head =
        out + static_cast<int64_t>(b) * seq_q * o_seq_stride + static_cast<int64_t>(head) * kHeadDim;

    load_bf16_128x128_swizzled(s_raw, q_head, q_cta_row, seq_q, q_seq_stride, tid);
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

    const bool k_aligned_16 =
        ((reinterpret_cast<uintptr_t>(k_head) & 15u) == 0u) && ((k_seq_stride & 7) == 0);
    const bool v_aligned_16 =
        ((reinterpret_cast<uintptr_t>(v_head) & 15u) == 0u) && ((v_seq_stride & 7) == 0);

    for (int p_base = 0; p_base < seq_prefix; p_base += kCtaK) {
        const int cnt = min(kCtaK, seq_prefix - p_base);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int chunk = tid + i * kThreads;
            const int slot = chunk >> 4;
            const int c16 = chunk & 15;
            const int col_bytes = c16 << 4;
            const int col_elem = c16 << 3;
            uint8_t* dst_k = s_k_raw + swizzle_256b(slot, col_bytes);
            uint8_t* dst_v = s_v_raw + swizzle_256b(slot, col_bytes);
            if (slot < cnt) {
                const int kp = p_base + slot;
                const __nv_bfloat16* src_k = k_head + static_cast<int64_t>(kp) * k_seq_stride + col_elem;
                const __nv_bfloat16* src_v = v_head + static_cast<int64_t>(kp) * v_seq_stride + col_elem;
                if (k_aligned_16) {
                    cp_async_cg_16(dst_k, src_k);
                } else {
                    __nv_bfloat16* dk = reinterpret_cast<__nv_bfloat16*>(dst_k);
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        dk[e] = src_k[e];
                    }
                }
                if (v_aligned_16) {
                    cp_async_cg_16(dst_v, src_v);
                } else {
                    __nv_bfloat16* dv = reinterpret_cast<__nv_bfloat16*>(dst_v);
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        dv[e] = src_v[e];
                    }
                }
            } else {
                *reinterpret_cast<uint4*>(dst_k) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(dst_v) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (k_aligned_16 || v_aligned_16) {
            cp_async_commit();
            cp_async_wait<0>();
        }
        __syncthreads();

        tc_bf16_tile_step(
            q_bf_reg, s_k_raw, s_v_raw, s_zero_bias, cnt, scale_log2,
            lane, tid_in_group, m_lo, m_hi, l_lo, l_hi, o_acc);
        __syncthreads();
    }

    __nv_bfloat16* s_out = reinterpret_cast<__nv_bfloat16*>(s_raw);
    load_bf16_128x128_linear(s_out, o_head, q_cta_row, 0, seq_q, o_seq_stride, tid);
    __syncthreads();

    const int r_lo_local = warp * 16 + group_id;
    const int r_hi_local = r_lo_local + 8;
    const int row_lo = q_cta_row + r_lo_local;
    const int row_hi = q_cta_row + r_hi_local;
    const bool live_lo = (row_lo < seq_q);
    const bool live_hi = (row_hi < seq_q);

    const int64_t lse_idx_lo = (static_cast<int64_t>(b) * seq_q + row_lo) * heads + head;
    const int64_t lse_idx_hi = (static_cast<int64_t>(b) * seq_q + row_hi) * heads + head;
    const float lse_old_lo = live_lo ? (lse_bsh_io[lse_idx_lo] * kLog2E) : -INFINITY;
    const float lse_old_hi = live_hi ? (lse_bsh_io[lse_idx_hi] * kLog2E) : -INFINITY;
    const float lse_pref_lo = (l_lo > 0.0f) ? (m_lo + log2f(fmaxf(l_lo, 1e-30f))) : -INFINITY;
    const float lse_pref_hi = (l_hi > 0.0f) ? (m_hi + log2f(fmaxf(l_hi, 1e-30f))) : -INFINITY;

    const float top_lo = fmaxf(lse_old_lo, lse_pref_lo);
    const float top_hi = fmaxf(lse_old_hi, lse_pref_hi);
    const float w_old_lo =
        (lse_old_lo > -INFINITY && top_lo > -INFINITY) ? exp2f(lse_old_lo - top_lo) : 0.0f;
    const float w_pref_lo =
        (lse_pref_lo > -INFINITY && top_lo > -INFINITY) ? exp2f(lse_pref_lo - top_lo) : 0.0f;
    const float w_old_hi =
        (lse_old_hi > -INFINITY && top_hi > -INFINITY) ? exp2f(lse_old_hi - top_hi) : 0.0f;
    const float w_pref_hi =
        (lse_pref_hi > -INFINITY && top_hi > -INFINITY) ? exp2f(lse_pref_hi - top_hi) : 0.0f;

    const float denom_lo = w_old_lo + w_pref_lo;
    const float denom_hi = w_old_hi + w_pref_hi;
    const float inv_denom_lo = (denom_lo > 0.0f) ? (1.0f / denom_lo) : 0.0f;
    const float inv_denom_hi = (denom_hi > 0.0f) ? (1.0f / denom_hi) : 0.0f;
    const float inv_l_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
    const float inv_l_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;

#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        const int d0 = nt * 8 + tid_in_group * 2;
        if (live_lo && l_lo > 0.0f) {
            const uint32_t raw_lo = *reinterpret_cast<const uint32_t*>(s_out + r_lo_local * kHeadDim + d0);
            const float2 old_v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_lo));
            const float m0 = (old_v.x * w_old_lo + (o_acc[nt][0] * inv_l_lo) * w_pref_lo) * inv_denom_lo;
            const float m1 = (old_v.y * w_old_lo + (o_acc[nt][1] * inv_l_lo) * w_pref_lo) * inv_denom_lo;
            *reinterpret_cast<uint32_t*>(s_out + r_lo_local * kHeadDim + d0) = pack_bf16x2(m0, m1);
        }
        if (live_hi && l_hi > 0.0f) {
            const uint32_t raw_hi = *reinterpret_cast<const uint32_t*>(s_out + r_hi_local * kHeadDim + d0);
            const float2 old_v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_hi));
            const float m0 = (old_v.x * w_old_hi + (o_acc[nt][2] * inv_l_hi) * w_pref_hi) * inv_denom_hi;
            const float m1 = (old_v.y * w_old_hi + (o_acc[nt][3] * inv_l_hi) * w_pref_hi) * inv_denom_hi;
            *reinterpret_cast<uint32_t*>(s_out + r_hi_local * kHeadDim + d0) = pack_bf16x2(m0, m1);
        }
    }
    __syncthreads();
    store_bf16_128x128_linear(o_head, s_out, q_cta_row, 0, seq_q, o_seq_stride, tid);

    if (tid_in_group == 0) {
        if (live_lo && l_lo > 0.0f) {
            lse_bsh_io[lse_idx_lo] = (top_lo + log2f(fmaxf(denom_lo, 1e-30f))) * kLn2;
        }
        if (live_hi && l_hi > 0.0f) {
            lse_bsh_io[lse_idx_hi] = (top_hi + log2f(fmaxf(denom_hi, 1e-30f))) * kLn2;
        }
    }
#else
    (void)q; (void)k_prefix; (void)v_prefix; (void)out; (void)lse_bsh_io;
    (void)heads; (void)seq_q; (void)seq_prefix;
    (void)q_seq_stride; (void)k_seq_stride; (void)v_seq_stride; (void)o_seq_stride; (void)scale_log2;
#endif
}

}  // namespace

// ============================================================================
// Host Launch Wrappers
// ============================================================================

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
    cudaStream_t stream) {
    const int active_ctas = num_q_cta - q_cta_start;
    if (active_ctas <= 0) {
        return cudaSuccess;
    }
    const dim3 grid(active_ctas, heads, batch);
    sol_approx_merge_bitmask_tc_kernel<<<grid, kThreads, 0, stream>>>(
        q, k_c, v_m, exact_bitmask, out, lse_bh_io, lse_bsh_out, k_sum_i64, prev_k_mean,
        heads, seq_q, seq_k, q_start_row, q_cta_start, num_q_cta, num_k_blk, num_k_words,
        q_seq_stride, o_seq_stride, scale_log2);
    return cudaGetLastError();
}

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
    cudaStream_t stream) {
    const int eff_q_start = (q_start_row > 0) ? ((q_start_row < seq_q) ? q_start_row : seq_q) : 0;
    const int num_q_cta = ceil_div(seq_q, kCtaQ);
    const int q_cta_start = eff_q_start / kCtaQ;
    const int active_ctas = num_q_cta - q_cta_start;
    if (active_ctas <= 0) {
        return cudaSuccess;
    }
    const dim3 grid(active_ctas, heads, batch);
    sol_approx_merge_pooled_tc_kernel<<<grid, kThreads, 0, stream>>>(
        q, k_c, v_m, pooled_mask, out, lse_bh, lse_bsh_out,
        heads, seq_q, seq_k, eff_q_start, q_cta_start, num_k_blk,
        q_tiles, k_tiles, tile_q_blocks, tile_k_blocks,
        q_seq_stride, o_seq_stride, scale_log2);
    return cudaGetLastError();
}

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
    cudaStream_t stream) {
    const dim3 grid(ceil_div(seq_q, kCtaQ), heads, batch);
    sol_merge_prefix_keys_tc_kernel<<<grid, kThreads, 0, stream>>>(
        q, k_prefix, v_prefix, out, lse_bsh_io,
        heads, seq_q, seq_prefix,
        q_seq_stride, k_seq_stride, v_seq_stride, o_seq_stride, scale_log2);
    return cudaGetLastError();
}

}  // namespace strassen_attn
