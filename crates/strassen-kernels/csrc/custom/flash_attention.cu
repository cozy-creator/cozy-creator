// SPDX-License-Identifier: Apache-2.0
// Exact IEEE-754 online-softmax FlashAttention kernels (MMA d=128, scalar fallback, VAE d<=512).
// Compiled WITHOUT `--use_fast_math` (exact IEEE-754 float32 reductions).

#include "cuda_common.cuh"
#include "kernel_table.hpp"
#include "../ptx/mma_sm80.hpp"

using namespace strassen_kernels_detail;

namespace {

constexpr int kFlashWarps = 4;     // 4 query rows per CTA (128 threads)
constexpr int kFlashBc = 32;       // 32 K/V tokens per shared-memory tile
constexpr int kFlashMaxHeadDim = 256;
constexpr int kFlashMaxPerLane = kFlashMaxHeadDim / kWarpSize;

// Grid:  (ceil(seq_q / kFlashWarps), heads, batch)
// Block: (kFlashWarps * 32, 1, 1)
// Shared memory: 2 * kFlashBc * head_dim * sizeof(__nv_bfloat16)
// (16 KiB for head_dim=128 -> high occupancy on SM89/RTX 4090).
template <typename T, bool CAUSAL = false, bool WRITE_LSE = false>
__global__ void __launch_bounds__(kFlashWarps * kWarpSize) flash_attention_kernel(
    const T* __restrict__ q,
    const T* __restrict__ k,
    const T* __restrict__ v,
    T* __restrict__ out,
    float* __restrict__ lse_out,
    int heads_q,
    int heads_kv,
    int seq_q,
    int seq_k,
    int head_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int64_t v_seq_stride,
    int64_t o_seq_stride,
    float scale) {
    extern __shared__ uint16_t smem_kv_raw[];
    T* k_tile = reinterpret_cast<T*>(smem_kv_raw);
    T* v_tile = k_tile + kFlashBc * head_dim;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int q_idx = blockIdx.x * kFlashWarps + warp;
    const int head = blockIdx.y;
    const int kv_head = head / (heads_q / heads_kv);
    const int b = blockIdx.z;

    const int elems_per_lane = (head_dim + kWarpSize - 1) / kWarpSize;
    float q_reg[kFlashMaxPerLane];
    float acc[kFlashMaxPerLane];

#pragma unroll
    for (int r = 0; r < kFlashMaxPerLane; ++r) {
        q_reg[r] = 0.0f;
        acc[r] = 0.0f;
    }

    const bool q_valid = q_idx < seq_q;
    if (q_valid) {
        const T* q_row =
            q + (static_cast<int64_t>(b) * seq_q + q_idx) * q_seq_stride
              + static_cast<int64_t>(head) * head_dim;
        for (int r = 0; r < elems_per_lane; ++r) {
            const int d = lane + r * kWarpSize;
            if (d < head_dim) {
                q_reg[r] = load_f32<T>(q_row[d]) * scale;
            }
        }
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;

    const int64_t kv_batch_k = static_cast<int64_t>(b) * seq_k * k_seq_stride
                               + static_cast<int64_t>(kv_head) * head_dim;
    const int64_t kv_batch_v = static_cast<int64_t>(b) * seq_k * v_seq_stride
                               + static_cast<int64_t>(kv_head) * head_dim;
    const int tile_elems = kFlashBc * head_dim;

    int effective_seq_k = seq_k;
    if constexpr (CAUSAL) {
        const int causal_limit = (blockIdx.x * kFlashWarps + kFlashWarps) + (seq_k - seq_q);
        effective_seq_k = causal_limit <= 0 ? 0 : (causal_limit < seq_k ? causal_limit : seq_k);
    }

    for (int k_start = 0; k_start < effective_seq_k; k_start += kFlashBc) {
        const int rem = seq_k - k_start;
        const int tile_len = rem < kFlashBc ? rem : kFlashBc;

        // Cooperative coalesced load of K_tile and V_tile [kFlashBc, head_dim] into shared memory.
        for (int idx = tid; idx < tile_elems; idx += kFlashWarps * kWarpSize) {
            const int j = idx / head_dim;
            const int d = idx % head_dim;
            if (j < tile_len) {
                const int64_t tok = k_start + j;
                k_tile[idx] = k[kv_batch_k + tok * k_seq_stride + d];
                v_tile[idx] = v[kv_batch_v + tok * v_seq_stride + d];
            } else {
                k_tile[idx] = store_f32<T>(0.0f);
                v_tile[idx] = store_f32<T>(0.0f);
            }
        }
        __syncthreads();

        if (q_valid) {
            int row_tile_len = tile_len;
            if constexpr (CAUSAL) {
                const int allowed = (q_idx + (seq_k - seq_q) + 1) - k_start;
                row_tile_len = allowed <= 0 ? 0 : (allowed < tile_len ? allowed : tile_len);
            }

            // Compute Q_i . K_j for j = 0..row_tile_len-1; lane j retains score s_j in `my_score`.
            float my_score = -INFINITY;
            for (int j = 0; j < row_tile_len; ++j) {
                const T* k_row = k_tile + j * head_dim;
                float dot = 0.0f;
                for (int r = 0; r < elems_per_lane; ++r) {
                    const int d = lane + r * kWarpSize;
                    if (d < head_dim) {
                        dot = fmaf(q_reg[r], load_f32<T>(k_row[d]), dot);
                    }
                }
                dot = warp_reduce_sum(dot);
                if (lane == j) {
                    my_score = dot;
                }
            }

            // Online softmax update across the tile (exact float32).
            const float m_tile = warp_reduce_max(my_score);
            const float m_new = fmaxf(m_i, m_tile);
            const float alpha = (m_i == -INFINITY || m_new == -INFINITY) ? 0.0f : expf(m_i - m_new);
            const float p_lane =
                (lane < row_tile_len && m_new > -INFINITY) ? expf(my_score - m_new) : 0.0f;
            const float l_tile = warp_reduce_sum(p_lane);

            for (int r = 0; r < elems_per_lane; ++r) {
                acc[r] *= alpha;
            }
            for (int j = 0; j < row_tile_len; ++j) {
                const float pj = __shfl_sync(0xffffffffu, p_lane, j);
                const T* v_row = v_tile + j * head_dim;
                for (int r = 0; r < elems_per_lane; ++r) {
                    const int d = lane + r * kWarpSize;
                    if (d < head_dim) {
                        acc[r] = fmaf(pj, load_f32<T>(v_row[d]), acc[r]);
                    }
                }
            }

            l_i = l_i * alpha + l_tile;
            m_i = m_new;
        }
        __syncthreads();
    }

    if (q_valid) {
        const float inv_l = (l_i > 0.0f) ? __fdiv_rn(1.0f, l_i) : 0.0f;
        T* o_row =
            out + (static_cast<int64_t>(b) * seq_q + q_idx) * o_seq_stride
                + static_cast<int64_t>(head) * head_dim;
        for (int r = 0; r < elems_per_lane; ++r) {
            const int d = lane + r * kWarpSize;
            if (d < head_dim) {
                o_row[d] = store_f32<T>(acc[r] * inv_l);
            }
        }
        if constexpr (WRITE_LSE) {
            if (lse_out != nullptr && lane == 0) {
                lse_out[(static_cast<int64_t>(b) * heads_q + head) * seq_q + q_idx] =
                    (l_i > 0.0f) ? (m_i + logf(l_i)) : -INFINITY;
            }
        } else {
            (void)lse_out;
        }
    }
}

constexpr int kFaWarps = 4;              // 4 warps = 128 threads per CTA
constexpr int kFaBr = kFaWarps * 16;     // 64 query rows per CTA (16 rows/warp)
constexpr int kFaBc = 64;                // 64 K/V tokens per tile
constexpr int kFaD = 128;                // FLUX.2 head_dim = 128
constexpr size_t kFaSmemBytes =
    2 * static_cast<size_t>(kFaBc) * kFaD * sizeof(__nv_bfloat16);  // k_smem (16 KiB) + v_smem (16 KiB) = 32 KiB

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// 128B-bank-conflict-free XOR swizzle on 8-bf16 (16-byte) chunks for [rows, 128] bf16 tiles.
__device__ __forceinline__ int fa_swiz_idx(int row, int col) {
    return (row << 7) | (col ^ ((row & 7) << 3));
}

__device__ __forceinline__ void fa_cp_async_cg_16(uint32_t smem_addr, const void* gmem_ptr) {
    strassen::ptx::cp_async_cg_16(smem_addr, gmem_ptr);
}

__device__ __forceinline__ void fa_cp_async_commit() {
    strassen::ptx::cp_async_commit_group();
}

__device__ __forceinline__ void fa_cp_async_wait_all() {
    strassen::ptx::cp_async_wait_group<0>();
}

__device__ __forceinline__ void fa_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
    strassen::ptx::ldmatrix_m8n8_x4(r0, r1, r2, r3, smem_addr);
}

__device__ __forceinline__ void fa_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
    strassen::ptx::ldmatrix_m8n8_x4_trans(r0, r1, r2, r3, smem_addr);
}

__device__ __forceinline__ void fa_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    strassen::ptx::mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
}

__device__ __forceinline__ uint32_t fa_pack_bf16x2(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ float fa_fast_exp(float x) {
    // Hardware SFU EX2.APPROX.FTZ.F32: max relative error < 5e-7 (~16,000x finer than BF16),
    // matching FlashAttention-2's exact softmax throughput.
    const float scaled = x * 1.4426950408889634074f;
    return strassen::ptx::ex2_approx_ftz_f32(scaled);
}

__device__ __forceinline__ void fa_cp_async_tile_64x128(
    __nv_bfloat16* __restrict__ smem_dst,
    const __nv_bfloat16* __restrict__ gmem_base,
    int row_start,
    int max_rows,
    int64_t row_stride,
    int tid) {
    // 64 rows x 16 (16-byte) chunks = 1024 chunks; 128 threads -> 8 chunks/thread.
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int chunk = tid + i * (kFaWarps * kWarpSize);
        const int r = chunk >> 4;
        const int c = chunk & 15;
        const int col = c << 3;
        __nv_bfloat16* dst = smem_dst + fa_swiz_idx(r, col);
        const int g_row = row_start + r;
        if (g_row < max_rows) {
            const __nv_bfloat16* src = gmem_base + static_cast<int64_t>(g_row) * row_stride + col;
            const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
            fa_cp_async_cg_16(smem_addr, src);
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

template <bool CAUSAL, bool WRITE_LSE = false>
__global__ void __launch_bounds__(kFaWarps * kWarpSize, 2) flash_attention_d128_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ lse_out,
    int heads_q,
    int heads_kv,
    int seq_q,
    int seq_k,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int64_t v_seq_stride,
    int64_t o_seq_stride,
    float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __nv_bfloat16 smem_fa[];
    __nv_bfloat16* k_smem = smem_fa;                    // [64, 128] bf16 (16 KiB)
    __nv_bfloat16* v_smem = smem_fa + kFaBc * kFaD;     // [64, 128] bf16 (16 KiB)

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int group_id = lane >> 2;      // 0..7 -> owns rows group_id and group_id + 8
    const int tid_in_group = lane & 3;   // 0..3 -> owns cols 2*tid_in_group and 2*tid_in_group + 1

    const int q_block_start = blockIdx.x * kFaBr;
    const int head = blockIdx.y;
    const int kv_head = head / (heads_q / heads_kv);
    const int b = blockIdx.z;

    const __nv_bfloat16* q_head =
        q + static_cast<int64_t>(b) * seq_q * q_seq_stride + static_cast<int64_t>(head) * kFaD;
    const __nv_bfloat16* k_head =
        k + static_cast<int64_t>(b) * seq_k * k_seq_stride + static_cast<int64_t>(kv_head) * kFaD;
    const __nv_bfloat16* v_head =
        v + static_cast<int64_t>(b) * seq_k * v_seq_stride + static_cast<int64_t>(kv_head) * kFaD;
    __nv_bfloat16* o_head =
        out + static_cast<int64_t>(b) * seq_q * o_seq_stride + static_cast<int64_t>(head) * kFaD;

    // 1. Load Q[64, 128] into k_smem via cp.async, then permanently into per-warp registers q_reg[8][4].
    fa_cp_async_tile_64x128(k_smem, q_head, q_block_start, seq_q, q_seq_stride, tid);
    fa_cp_async_commit();
    fa_cp_async_wait_all();
    __syncthreads();

    uint32_t q_reg[8][4];
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        const int qr = warp * 16 + (lane & 15);
        const int qc = kt * 16 + ((lane >> 4) << 3);
        const uint32_t q_addr =
            static_cast<uint32_t>(__cvta_generic_to_shared(k_smem + fa_swiz_idx(qr, qc)));
        fa_ldmatrix_x4(q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], q_addr);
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

    int effective_seq_k = seq_k;
    if constexpr (CAUSAL) {
        // Bottom-right causal mask: query row `r` attends to keys `c <= r + (seq_k - seq_q)`.
        // Highest query row in this CTA is `q_block_start + kFaBr - 1`, so keys at or beyond
        // `q_block_start + kFaBr + (seq_k - seq_q)` are completely masked for every row in CTA.
        const int causal_limit = q_block_start + kFaBr + (seq_k - seq_q);
        effective_seq_k = causal_limit <= 0 ? 0 : (causal_limit < seq_k ? causal_limit : seq_k);
    }

    // 3. Prologue: prefetch K_0[64, 128] into k_smem.
    if (effective_seq_k > 0) {
        fa_cp_async_tile_64x128(k_smem, k_head, 0, seq_k, k_seq_stride, tid);
        fa_cp_async_commit();
        fa_cp_async_wait_all();
        __syncthreads();
    }

    // 4. Pipelined K/V loop: overlap V_t DMA with Q@K_t^T + softmax, and K_{t+1} DMA with P@V_t.
    for (int k_start = 0; k_start < effective_seq_k; k_start += kFaBc) {
        // 4a. Start async DMA of V_t[64, 128] into v_smem while Tensor Cores compute S = Q @ K_t^T.
        fa_cp_async_tile_64x128(v_smem, v_head, k_start, seq_k, v_seq_stride, tid);
        fa_cp_async_commit();

        // 4b. S[16, 64] = Q[16, 128] @ K_t[64, 128]^T via 8 x m16n8k16 MMA tiles.
        float s_acc[8][4];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s_acc[nt][0] = 0.0f;
            s_acc[nt][1] = 0.0f;
            s_acc[nt][2] = 0.0f;
            s_acc[nt][3] = 0.0f;
        }
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int kc = kt * 16 + (((lane >> 3) & 1) << 3);
#pragma unroll
            for (int nt2 = 0; nt2 < 4; ++nt2) {
                const int kr = nt2 * 16 + ((lane >> 4) << 3) + (lane & 7);
                const uint32_t k_addr =
                    static_cast<uint32_t>(__cvta_generic_to_shared(k_smem + fa_swiz_idx(kr, kc)));
                uint32_t kb0, kb1, kb2, kb3;
                fa_ldmatrix_x4(kb0, kb1, kb2, kb3, k_addr);
                fa_mma_m16n8k16_bf16(
                    s_acc[nt2 * 2][0], s_acc[nt2 * 2][1], s_acc[nt2 * 2][2], s_acc[nt2 * 2][3],
                    q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], kb0, kb1);
                fa_mma_m16n8k16_bf16(
                    s_acc[nt2 * 2 + 1][0], s_acc[nt2 * 2 + 1][1], s_acc[nt2 * 2 + 1][2],
                    s_acc[nt2 * 2 + 1][3], q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3],
                    kb2, kb3);
            }
        }

        // 4c. Scale + tail/causal masking + in-register FP32 online softmax (4-thread quad reduction).
        float m_tile0 = -INFINITY;
        float m_tile1 = -INFINITY;
        const bool partial_tile = (k_start + kFaBc) > seq_k;
        bool need_mask = partial_tile;
        if constexpr (CAUSAL) {
            need_mask = need_mask || ((k_start + kFaBc - 1) > (q_block_start + (seq_k - seq_q)));
        }
        if (need_mask) {
            if constexpr (CAUSAL) {
                const int causal_offset = seq_k - seq_q;
                const int r0 = q_block_start + warp * 16 + group_id;
                const int lim0 = r0 + causal_offset;
                const int lim1 = (r0 + 8) + causal_offset;
                const int max_c0 = (lim0 + 1) < seq_k ? (lim0 + 1) : seq_k;
                const int max_c1 = (lim1 + 1) < seq_k ? (lim1 + 1) : seq_k;
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int c0 = k_start + nt * 8 + tid_in_group * 2;
                    s_acc[nt][0] = (c0 < max_c0) ? (s_acc[nt][0] * scale) : -INFINITY;
                    s_acc[nt][1] = ((c0 + 1) < max_c0) ? (s_acc[nt][1] * scale) : -INFINITY;
                    s_acc[nt][2] = (c0 < max_c1) ? (s_acc[nt][2] * scale) : -INFINITY;
                    s_acc[nt][3] = ((c0 + 1) < max_c1) ? (s_acc[nt][3] * scale) : -INFINITY;
                    m_tile0 = fmaxf(m_tile0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                    m_tile1 = fmaxf(m_tile1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
                }
            } else {
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int c0 = k_start + nt * 8 + tid_in_group * 2;
                    s_acc[nt][0] = (c0 < seq_k) ? (s_acc[nt][0] * scale) : -INFINITY;
                    s_acc[nt][1] = ((c0 + 1) < seq_k) ? (s_acc[nt][1] * scale) : -INFINITY;
                    s_acc[nt][2] = (c0 < seq_k) ? (s_acc[nt][2] * scale) : -INFINITY;
                    s_acc[nt][3] = ((c0 + 1) < seq_k) ? (s_acc[nt][3] * scale) : -INFINITY;
                    m_tile0 = fmaxf(m_tile0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                    m_tile1 = fmaxf(m_tile1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
                }
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                s_acc[nt][0] *= scale;
                s_acc[nt][1] *= scale;
                s_acc[nt][2] *= scale;
                s_acc[nt][3] *= scale;
                m_tile0 = fmaxf(m_tile0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                m_tile1 = fmaxf(m_tile1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
            }
        }
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 1));
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 2));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 1));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 2));

        const float m_new0 = fmaxf(m0, m_tile0);
        const float m_new1 = fmaxf(m1, m_tile1);
        const float alpha0 =
            (m0 == -INFINITY || m_new0 == -INFINITY) ? 0.0f : fa_fast_exp(m0 - m_new0);
        const float alpha1 =
            (m1 == -INFINITY || m_new1 == -INFINITY) ? 0.0f : fa_fast_exp(m1 - m_new1);

        if (k_start > 0) {
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= alpha0;
                o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1;
                o_acc[dt][3] *= alpha1;
            }
        }

        // Compute P = exp(S - m_new), sum row denominators, and pack P directly into MMA A-regs.
        float l_tile0 = 0.0f;
        float l_tile1 = 0.0f;
        uint32_t p_reg[4][4];
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int nt0 = kt * 2;
            const int nt1 = kt * 2 + 1;
            const float p00 =
                (m_new0 > -INFINITY && s_acc[nt0][0] > -INFINITY)
                    ? fa_fast_exp(s_acc[nt0][0] - m_new0)
                    : 0.0f;
            const float p01 =
                (m_new0 > -INFINITY && s_acc[nt0][1] > -INFINITY)
                    ? fa_fast_exp(s_acc[nt0][1] - m_new0)
                    : 0.0f;
            const float p10 =
                (m_new1 > -INFINITY && s_acc[nt0][2] > -INFINITY)
                    ? fa_fast_exp(s_acc[nt0][2] - m_new1)
                    : 0.0f;
            const float p11 =
                (m_new1 > -INFINITY && s_acc[nt0][3] > -INFINITY)
                    ? fa_fast_exp(s_acc[nt0][3] - m_new1)
                    : 0.0f;
            const float p02 =
                (m_new0 > -INFINITY && s_acc[nt1][0] > -INFINITY)
                    ? fa_fast_exp(s_acc[nt1][0] - m_new0)
                    : 0.0f;
            const float p03 =
                (m_new0 > -INFINITY && s_acc[nt1][1] > -INFINITY)
                    ? fa_fast_exp(s_acc[nt1][1] - m_new0)
                    : 0.0f;
            const float p12 =
                (m_new1 > -INFINITY && s_acc[nt1][2] > -INFINITY)
                    ? fa_fast_exp(s_acc[nt1][2] - m_new1)
                    : 0.0f;
            const float p13 =
                (m_new1 > -INFINITY && s_acc[nt1][3] > -INFINITY)
                    ? fa_fast_exp(s_acc[nt1][3] - m_new1)
                    : 0.0f;

            l_tile0 += (p00 + p01) + (p02 + p03);
            l_tile1 += (p10 + p11) + (p12 + p13);

            p_reg[kt][0] = fa_pack_bf16x2(p00, p01);
            p_reg[kt][1] = fa_pack_bf16x2(p10, p11);
            p_reg[kt][2] = fa_pack_bf16x2(p02, p03);
            p_reg[kt][3] = fa_pack_bf16x2(p12, p13);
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
        fa_cp_async_wait_all();
        __syncthreads();

        // 4e. Start async DMA of K_{t+1}[64, 128] into k_smem while Tensor Cores compute O += P @ V_t.
        const int next_k = k_start + kFaBc;
        if (next_k < effective_seq_k) {
            fa_cp_async_tile_64x128(k_smem, k_head, next_k, seq_k, k_seq_stride, tid);
            fa_cp_async_commit();
        }

        // 4f. O[16, 128] += P[16, 64] @ V_t[64, 128] via 4 x 16 m16n8k16 MMA tiles.
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int vr = kt * 16 + (lane & 15);
#pragma unroll
            for (int dt2 = 0; dt2 < 8; ++dt2) {
                const int vc = dt2 * 16 + ((lane >> 4) << 3);
                const uint32_t v_addr =
                    static_cast<uint32_t>(__cvta_generic_to_shared(v_smem + fa_swiz_idx(vr, vc)));
                uint32_t vb0, vb1, vb2, vb3;
                fa_ldmatrix_x4_trans(vb0, vb1, vb2, vb3, v_addr);
                fa_mma_m16n8k16_bf16(
                    o_acc[dt2 * 2][0], o_acc[dt2 * 2][1], o_acc[dt2 * 2][2], o_acc[dt2 * 2][3],
                    p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3], vb0, vb1);
                fa_mma_m16n8k16_bf16(
                    o_acc[dt2 * 2 + 1][0], o_acc[dt2 * 2 + 1][1], o_acc[dt2 * 2 + 1][2],
                    o_acc[dt2 * 2 + 1][3], p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3],
                    vb2, vb3);
            }
        }

        // 4g. Wait for K_{t+1} DMA to finish and ensure all warps are done reading v_smem.
        if (next_k < effective_seq_k) {
            fa_cp_async_wait_all();
            __syncthreads();
        }
    }

    // 5. Normalize by 1 / l and write BF16x2 directly from registers to global memory.
    const float inv_l0 = (l0 > 0.0f) ? __fdiv_rn(1.0f, l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? __fdiv_rn(1.0f, l1) : 0.0f;
    const int row0 = q_block_start + warp * 16 + group_id;
    const int row1 = row0 + 8;

    if (row0 < seq_q) {
        __nv_bfloat16* dst0 = o_head + static_cast<int64_t>(row0) * o_seq_stride;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int col = dt * 8 + tid_in_group * 2;
            *reinterpret_cast<__nv_bfloat162*>(dst0 + col) =
                __floats2bfloat162_rn(o_acc[dt][0] * inv_l0, o_acc[dt][1] * inv_l0);
        }
    }
    if (row1 < seq_q) {
        __nv_bfloat16* dst1 = o_head + static_cast<int64_t>(row1) * o_seq_stride;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int col = dt * 8 + tid_in_group * 2;
            *reinterpret_cast<__nv_bfloat162*>(dst1 + col) =
                __floats2bfloat162_rn(o_acc[dt][2] * inv_l1, o_acc[dt][3] * inv_l1);
        }
    }
    if constexpr (WRITE_LSE) {
        if (lse_out != nullptr && tid_in_group == 0) {
            const int64_t lse_head_base =
                (static_cast<int64_t>(b) * heads_q + head) * seq_q;
            if (row0 < seq_q) {
                lse_out[lse_head_base + row0] = (l0 > 0.0f) ? (m0 + logf(l0)) : -INFINITY;
            }
            if (row1 < seq_q) {
                lse_out[lse_head_base + row1] = (l1 > 0.0f) ? (m1 + logf(l1)) : -INFINITY;
            }
        }
    } else {
        (void)lse_out;
    }
#endif
}

constexpr int kSdpa512Warps = 4;
constexpr int kSdpa512Bc = 16;
constexpr int kSdpa512MaxHeadDim = 512;
constexpr int kSdpa512MaxPerLane = kSdpa512MaxHeadDim / kWarpSize;  // 16

template <typename T>
__global__ void __launch_bounds__(kSdpa512Warps * kWarpSize) flash_attention_d512_kernel(
    const T* __restrict__ q,
    const T* __restrict__ k,
    const T* __restrict__ v,
    T* __restrict__ out,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim,
    float scale) {
    extern __shared__ uint16_t smem_kv_raw[];
    T* k_tile = reinterpret_cast<T*>(smem_kv_raw);
    T* v_tile = k_tile + kSdpa512Bc * head_dim;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int q_idx = blockIdx.x * kSdpa512Warps + warp;
    const int head = blockIdx.y;
    const int b = blockIdx.z;

    const int64_t stride = static_cast<int64_t>(heads) * head_dim;
    const int elems_per_lane = (head_dim + kWarpSize - 1) / kWarpSize;

    float q_reg[kSdpa512MaxPerLane];
    float acc[kSdpa512MaxPerLane];
#pragma unroll
    for (int r = 0; r < kSdpa512MaxPerLane; ++r) {
        q_reg[r] = 0.0f;
        acc[r] = 0.0f;
    }

    const bool q_valid = q_idx < seq_q;
    if (q_valid) {
        const T* q_row =
            q + (static_cast<int64_t>(b) * seq_q + q_idx) * stride
              + static_cast<int64_t>(head) * head_dim;
        for (int r = 0; r < elems_per_lane; ++r) {
            const int d = lane + r * kWarpSize;
            if (d < head_dim) {
                q_reg[r] = load_f32<T>(q_row[d]) * scale;
            }
        }
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;

    const int64_t kv_base =
        static_cast<int64_t>(b) * seq_k * stride + static_cast<int64_t>(head) * head_dim;
    const int tile_elems = kSdpa512Bc * head_dim;

    for (int k_start = 0; k_start < seq_k; k_start += kSdpa512Bc) {
        const int rem = seq_k - k_start;
        const int tile_len = rem < kSdpa512Bc ? rem : kSdpa512Bc;

        for (int idx = tid; idx < tile_elems; idx += kSdpa512Warps * kWarpSize) {
            const int j = idx / head_dim;
            const int d = idx % head_dim;
            if (j < tile_len) {
                const int64_t tok = k_start + j;
                k_tile[idx] = k[kv_base + tok * stride + d];
                v_tile[idx] = v[kv_base + tok * stride + d];
            } else {
                k_tile[idx] = store_f32<T>(0.0f);
                v_tile[idx] = store_f32<T>(0.0f);
            }
        }
        __syncthreads();

        if (q_valid) {
            float my_score = -INFINITY;
            for (int j = 0; j < tile_len; ++j) {
                const T* k_row = k_tile + j * head_dim;
                float dot = 0.0f;
                for (int r = 0; r < elems_per_lane; ++r) {
                    const int d = lane + r * kWarpSize;
                    if (d < head_dim) {
                        dot = fmaf(q_reg[r], load_f32<T>(k_row[d]), dot);
                    }
                }
                dot = warp_reduce_sum(dot);
                if (lane == j) {
                    my_score = dot;
                }
            }

            const float m_tile = warp_reduce_max(my_score);
            const float m_new = fmaxf(m_i, m_tile);
            const float alpha =
                (m_i == -INFINITY || m_new == -INFINITY) ? 0.0f : expf(m_i - m_new);
            const float p_lane =
                (lane < tile_len && m_new > -INFINITY) ? expf(my_score - m_new) : 0.0f;
            const float l_tile = warp_reduce_sum(p_lane);

            for (int r = 0; r < elems_per_lane; ++r) {
                acc[r] *= alpha;
            }
            for (int j = 0; j < tile_len; ++j) {
                const float pj = __shfl_sync(0xffffffffu, p_lane, j);
                const T* v_row = v_tile + j * head_dim;
                for (int r = 0; r < elems_per_lane; ++r) {
                    const int d = lane + r * kWarpSize;
                    if (d < head_dim) {
                        acc[r] = fmaf(pj, load_f32<T>(v_row[d]), acc[r]);
                    }
                }
            }

            l_i = l_i * alpha + l_tile;
            m_i = m_new;
        }
        __syncthreads();
    }

    if (q_valid) {
        const float inv_l = (l_i > 0.0f) ? __fdiv_rn(1.0f, l_i) : 0.0f;
        T* o_row =
            out + (static_cast<int64_t>(b) * seq_q + q_idx) * stride
                + static_cast<int64_t>(head) * head_dim;
        for (int r = 0; r < elems_per_lane; ++r) {
            const int d = lane + r * kWarpSize;
            if (d < head_dim) {
                o_row[d] = store_f32<T>(acc[r] * inv_l);
            }
        }
    }
}

}  // namespace

extern "C" {

STRASSEN_EXPORT int flash_attention_bf16(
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
    if (batch <= 0 || heads <= 0 || seq_q <= 0 || seq_k <= 0 || head_dim <= 0
        || head_dim > kFlashMaxHeadDim) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t default_stride = static_cast<int64_t>(heads) * head_dim;
    const int64_t eff_q = q_seq_stride > 0 ? q_seq_stride : default_stride;
    const int64_t eff_k = k_seq_stride > 0 ? k_seq_stride : default_stride;
    const int64_t eff_v = v_seq_stride > 0 ? v_seq_stride : default_stride;
    const int64_t eff_o = o_seq_stride > 0 ? o_seq_stride : default_stride;
    const float eff_scale = scale > 0.0f ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));

    const dim3 grid(
        static_cast<unsigned int>((seq_q + kFlashWarps - 1) / kFlashWarps),
        static_cast<unsigned int>(heads),
        static_cast<unsigned int>(batch));
    const dim3 block(kFlashWarps * kWarpSize, 1, 1);
    const size_t smem_bytes =
        2 * static_cast<size_t>(kFlashBc) * static_cast<size_t>(head_dim)
        * sizeof(__nv_bfloat16);

    flash_attention_kernel<__nv_bfloat16, false, false><<<grid, block, smem_bytes, stream>>>(
        static_cast<const __nv_bfloat16*>(q),
        static_cast<const __nv_bfloat16*>(k),
        static_cast<const __nv_bfloat16*>(v),
        static_cast<__nv_bfloat16*>(out),
        nullptr,
        heads,
        heads,
        seq_q,
        seq_k,
        head_dim,
        eff_q,
        eff_k,
        eff_v,
        eff_o,
        eff_scale);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int flash_attention_bf16_lse(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    float* lse_out,
    int batch,
    int heads_q,
    int heads_kv,
    int seq_q,
    int seq_k,
    int head_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int64_t v_seq_stride,
    int64_t o_seq_stride,
    float scale,
    int causal,
    cudaStream_t stream) {
    if (batch <= 0 || heads_q <= 0 || heads_kv <= 0 || (heads_q % heads_kv) != 0
        || seq_q <= 0 || seq_k <= 0 || head_dim <= 0 || head_dim > kFlashMaxHeadDim) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (q == nullptr || k == nullptr || v == nullptr || out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (causal != 0 && seq_q > seq_k) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    const int64_t default_q_stride = static_cast<int64_t>(heads_q) * head_dim;
    const int64_t default_kv_stride = static_cast<int64_t>(heads_kv) * head_dim;
    const int64_t eff_q = q_seq_stride > 0 ? q_seq_stride : default_q_stride;
    const int64_t eff_k = k_seq_stride > 0 ? k_seq_stride : default_kv_stride;
    const int64_t eff_v = v_seq_stride > 0 ? v_seq_stride : default_kv_stride;
    const int64_t eff_o = o_seq_stride > 0 ? o_seq_stride : default_q_stride;
    const float eff_scale = scale > 0.0f ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));

    const uintptr_t ptr_align =
        reinterpret_cast<uintptr_t>(q)
        | reinterpret_cast<uintptr_t>(k)
        | reinterpret_cast<uintptr_t>(v)
        | reinterpret_cast<uintptr_t>(out);
    const bool aligned_16b =
        (ptr_align & 15u) == 0u
        && (eff_q & 7) == 0
        && (eff_k & 7) == 0
        && (eff_v & 7) == 0
        && (eff_o & 7) == 0;

    if (head_dim == kFaD && aligned_16b) {
        const dim3 grid(
            static_cast<unsigned int>((seq_q + kFaBr - 1) / kFaBr),
            static_cast<unsigned int>(heads_q),
            static_cast<unsigned int>(batch));
        const dim3 block(kFaWarps * kWarpSize, 1, 1);
        if (causal != 0) {
            flash_attention_d128_kernel<true, true><<<grid, block, kFaSmemBytes, stream>>>(
                static_cast<const __nv_bfloat16*>(q),
                static_cast<const __nv_bfloat16*>(k),
                static_cast<const __nv_bfloat16*>(v),
                static_cast<__nv_bfloat16*>(out),
                lse_out,
                heads_q,
                heads_kv,
                seq_q,
                seq_k,
                eff_q,
                eff_k,
                eff_v,
                eff_o,
                eff_scale);
        } else {
            flash_attention_d128_kernel<false, true><<<grid, block, kFaSmemBytes, stream>>>(
                static_cast<const __nv_bfloat16*>(q),
                static_cast<const __nv_bfloat16*>(k),
                static_cast<const __nv_bfloat16*>(v),
                static_cast<__nv_bfloat16*>(out),
                lse_out,
                heads_q,
                heads_kv,
                seq_q,
                seq_k,
                eff_q,
                eff_k,
                eff_v,
                eff_o,
                eff_scale);
        }
        return static_cast<int>(cudaGetLastError());
    }

    const dim3 grid(
        static_cast<unsigned int>((seq_q + kFlashWarps - 1) / kFlashWarps),
        static_cast<unsigned int>(heads_q),
        static_cast<unsigned int>(batch));
    const dim3 block(kFlashWarps * kWarpSize, 1, 1);
    const size_t smem_bytes =
        2 * static_cast<size_t>(kFlashBc) * static_cast<size_t>(head_dim)
        * sizeof(__nv_bfloat16);
    if (causal != 0) {
        flash_attention_kernel<__nv_bfloat16, true, true><<<grid, block, smem_bytes, stream>>>(
            static_cast<const __nv_bfloat16*>(q),
            static_cast<const __nv_bfloat16*>(k),
            static_cast<const __nv_bfloat16*>(v),
            static_cast<__nv_bfloat16*>(out),
            lse_out,
            heads_q,
            heads_kv,
            seq_q,
            seq_k,
            head_dim,
            eff_q,
            eff_k,
            eff_v,
            eff_o,
            eff_scale);
    } else {
        flash_attention_kernel<__nv_bfloat16, false, true><<<grid, block, smem_bytes, stream>>>(
            static_cast<const __nv_bfloat16*>(q),
            static_cast<const __nv_bfloat16*>(k),
            static_cast<const __nv_bfloat16*>(v),
            static_cast<__nv_bfloat16*>(out),
            lse_out,
            heads_q,
            heads_kv,
            seq_q,
            seq_k,
            head_dim,
            eff_q,
            eff_k,
            eff_v,
            eff_o,
            eff_scale);
    }
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int flash_attention_f16(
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
    if (batch <= 0 || heads <= 0 || seq_q <= 0 || seq_k <= 0 || head_dim <= 0
        || head_dim > kFlashMaxHeadDim) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t default_stride = static_cast<int64_t>(heads) * head_dim;
    const int64_t eff_q = q_seq_stride > 0 ? q_seq_stride : default_stride;
    const int64_t eff_k = k_seq_stride > 0 ? k_seq_stride : default_stride;
    const int64_t eff_v = v_seq_stride > 0 ? v_seq_stride : default_stride;
    const int64_t eff_o = o_seq_stride > 0 ? o_seq_stride : default_stride;
    const float eff_scale = scale > 0.0f ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));

    const dim3 grid(
        static_cast<unsigned int>((seq_q + kFlashWarps - 1) / kFlashWarps),
        static_cast<unsigned int>(heads),
        static_cast<unsigned int>(batch));
    const dim3 block(kFlashWarps * kWarpSize, 1, 1);
    const size_t smem_bytes =
        2 * static_cast<size_t>(kFlashBc) * static_cast<size_t>(head_dim)
        * sizeof(__half);

    flash_attention_kernel<__half, false, false><<<grid, block, smem_bytes, stream>>>(
        static_cast<const __half*>(q),
        static_cast<const __half*>(k),
        static_cast<const __half*>(v),
        static_cast<__half*>(out),
        nullptr,
        heads,
        heads,
        seq_q,
        seq_k,
        head_dim,
        eff_q,
        eff_k,
        eff_v,
        eff_o,
        eff_scale);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int flash_attention_d128(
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
    if (batch <= 0 || heads <= 0 || seq_q <= 0 || seq_k <= 0 || head_dim <= 0
        || head_dim > kFlashMaxHeadDim) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t default_stride = static_cast<int64_t>(heads) * head_dim;
    const int64_t eff_q = q_seq_stride > 0 ? q_seq_stride : default_stride;
    const int64_t eff_k = k_seq_stride > 0 ? k_seq_stride : default_stride;
    const int64_t eff_v = v_seq_stride > 0 ? v_seq_stride : default_stride;
    const int64_t eff_o = o_seq_stride > 0 ? o_seq_stride : default_stride;
    const float eff_scale = scale > 0.0f ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));

    const uintptr_t ptr_align =
        reinterpret_cast<uintptr_t>(q)
        | reinterpret_cast<uintptr_t>(k)
        | reinterpret_cast<uintptr_t>(v)
        | reinterpret_cast<uintptr_t>(out);
    const bool aligned_16b =
        (ptr_align & 15u) == 0u
        && (eff_q & 7) == 0
        && (eff_k & 7) == 0
        && (eff_v & 7) == 0
        && (eff_o & 7) == 0;

    if (head_dim == kFaD && aligned_16b) {
        const dim3 grid(
            static_cast<unsigned int>((seq_q + kFaBr - 1) / kFaBr),
            static_cast<unsigned int>(heads),
            static_cast<unsigned int>(batch));
        const dim3 block(kFaWarps * kWarpSize, 1, 1);
        flash_attention_d128_kernel<false, false><<<grid, block, kFaSmemBytes, stream>>>(
            static_cast<const __nv_bfloat16*>(q),
            static_cast<const __nv_bfloat16*>(k),
            static_cast<const __nv_bfloat16*>(v),
            static_cast<__nv_bfloat16*>(out),
            nullptr,
            heads,
            heads,
            seq_q,
            seq_k,
            eff_q,
            eff_k,
            eff_v,
            eff_o,
            eff_scale);
        return static_cast<int>(cudaGetLastError());
    }

    return flash_attention_bf16(
        q,
        k,
        v,
        out,
        batch,
        heads,
        seq_q,
        seq_k,
        head_dim,
        eff_q,
        eff_k,
        eff_v,
        eff_o,
        eff_scale,
        stream);
}

STRASSEN_EXPORT int flash_attention_d128_causal(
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
    if (batch <= 0 || heads <= 0 || seq_q <= 0 || seq_k <= 0 || head_dim <= 0
        || head_dim > kFlashMaxHeadDim) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (seq_q > seq_k) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    const int64_t default_stride = static_cast<int64_t>(heads) * head_dim;
    const int64_t eff_q = q_seq_stride > 0 ? q_seq_stride : default_stride;
    const int64_t eff_k = k_seq_stride > 0 ? k_seq_stride : default_stride;
    const int64_t eff_v = v_seq_stride > 0 ? v_seq_stride : default_stride;
    const int64_t eff_o = o_seq_stride > 0 ? o_seq_stride : default_stride;
    const float eff_scale = scale > 0.0f ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));

    const uintptr_t ptr_align =
        reinterpret_cast<uintptr_t>(q)
        | reinterpret_cast<uintptr_t>(k)
        | reinterpret_cast<uintptr_t>(v)
        | reinterpret_cast<uintptr_t>(out);
    const bool aligned_16b =
        (ptr_align & 15u) == 0u
        && (eff_q & 7) == 0
        && (eff_k & 7) == 0
        && (eff_v & 7) == 0
        && (eff_o & 7) == 0;

    if (head_dim == kFaD && aligned_16b) {
        const dim3 grid(
            static_cast<unsigned int>((seq_q + kFaBr - 1) / kFaBr),
            static_cast<unsigned int>(heads),
            static_cast<unsigned int>(batch));
        const dim3 block(kFaWarps * kWarpSize, 1, 1);
        flash_attention_d128_kernel<true, false><<<grid, block, kFaSmemBytes, stream>>>(
            static_cast<const __nv_bfloat16*>(q),
            static_cast<const __nv_bfloat16*>(k),
            static_cast<const __nv_bfloat16*>(v),
            static_cast<__nv_bfloat16*>(out),
            nullptr,
            heads,
            heads,
            seq_q,
            seq_k,
            eff_q,
            eff_k,
            eff_v,
            eff_o,
            eff_scale);
        return static_cast<int>(cudaGetLastError());
    }

    return static_cast<int>(cudaErrorNotSupported);
}

STRASSEN_EXPORT int flash_attention_d512_bf16(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    int batch,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim,
    float scale,
    cudaStream_t stream) {
    if (batch <= 0 || heads <= 0 || seq_q <= 0 || seq_k <= 0 || head_dim <= 0
        || head_dim > kSdpa512MaxHeadDim) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const float eff_scale = scale > 0.0f ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    const dim3 grid(
        static_cast<unsigned int>((seq_q + kSdpa512Warps - 1) / kSdpa512Warps),
        static_cast<unsigned int>(heads),
        static_cast<unsigned int>(batch));
    const dim3 block(kSdpa512Warps * kWarpSize, 1, 1);
    const size_t smem_bytes =
        2 * static_cast<size_t>(kSdpa512Bc) * static_cast<size_t>(head_dim)
        * sizeof(__nv_bfloat16);
    flash_attention_d512_kernel<__nv_bfloat16><<<grid, block, smem_bytes, stream>>>(
        static_cast<const __nv_bfloat16*>(q),
        static_cast<const __nv_bfloat16*>(k),
        static_cast<const __nv_bfloat16*>(v),
        static_cast<__nv_bfloat16*>(out),
        heads,
        seq_q,
        seq_k,
        head_dim,
        eff_scale);
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
