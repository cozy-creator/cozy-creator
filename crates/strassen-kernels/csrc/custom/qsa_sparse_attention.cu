// SPDX-License-Identifier: Apache-2.0
// True block-skipping GQA-grouped sparse FlashAttention kernel for Qwen4 QSA (`sk_exact`).
// Compiled in C++20 WITHOUT `--use_fast_math` (exact IEEE-754 float32 online softmax),
// 0 bytes register spill budget, 0 dynamic shared memory opt-in, 100% CUDA Graph capture-safe.
//
// Consumes compact `[seq_q, top_k_blocks + 2]` I32 block indices emitted by
// `strassen_ggml_qsa_pack_topk_blocks`:
//   - `row[0..n_valid)`: sorted ascending valid pool IDs `p` (`kpool` contiguous rows each)
//   - `row[top_k_blocks]`: `n_valid` (`0 <= n_valid <= top_k_blocks`)
//   - `row[top_k_blocks + 1]`: `query_pos` (`< 0` for padded dummy rows -> output zeroed)
// Plus the incomplete-pool tail rows `[tail_start .. tail_start + tail_len)` where
// `tail_start = ((query_pos + 1) / kpool) * kpool` and `tail_len = (query_pos + 1) % kpool`.

#include "cuda_common.cuh"
#include "kernel_table.hpp"

using namespace strassen_kernels_detail;

namespace {

constexpr int kQsaWarps = 8;      // 256 threads/CTA: up to 8 GQA query heads share loaded K/V tiles
constexpr int kQsaThreads = kQsaWarps * kWarpSize;
constexpr int kQsaTileRows = 16;  // 16 KV rows per smem tile (4 Qwen4 kpool=4 blocks; 16 KiB @ D=256)
constexpr int kQsaMaxSplitK = 32;

template <typename KVType>
struct KvPairTraits;

template <>
struct KvPairTraits<__nv_bfloat16> {
    using Pair = __nv_bfloat162;
};

template <>
struct KvPairTraits<__half> {
    using Pair = __half2;
};

__device__ __forceinline__ float qsa_load_typed_f32(const void* base, int32_t dtype, int64_t idx) {
    if (dtype == StrassenQsaSparseAttnDesc::DTYPE_F32) {
        return static_cast<const float*>(base)[idx];
    }
    if (dtype == StrassenQsaSparseAttnDesc::DTYPE_BF16) {
        return __bfloat162float(static_cast<const __nv_bfloat16*>(base)[idx]);
    }
    return __half2float(static_cast<const __half*>(base)[idx]);
}

__device__ __forceinline__ void qsa_store_typed_f32(void* base, int32_t dtype, int64_t idx, float v) {
    if (dtype == StrassenQsaSparseAttnDesc::DTYPE_F32) {
        static_cast<float*>(base)[idx] = v;
    } else if (dtype == StrassenQsaSparseAttnDesc::DTYPE_BF16) {
        static_cast<__nv_bfloat16*>(base)[idx] = __float2bfloat16_rn(v);
    } else {
        static_cast<__half*>(base)[idx] = __float2half_rn(v);
    }
}

inline size_t qsa_align_up_256(size_t n) {
    return (n + 255u) & ~static_cast<size_t>(255u);
}

// Grid:  (batch * seq_q, n_head_kv * n_head_groups, split_k)
// Block: (256, 1, 1)  [8 warps, 1 warp per query head in the GQA group]
// Static shared memory: 16 * D * 2 B * 2 + 64 B = 16,448 B at D=256 (<= 48 KiB default, 0 opt-in).
template <int D, typename KVType>
__global__ void __launch_bounds__(kQsaThreads, 2) qsa_sparse_attn_kernel(
    const void* __restrict__ q,
    const KVType* __restrict__ k,
    const KVType* __restrict__ v,
    const int32_t* __restrict__ block_indices,
    void* __restrict__ out,
    float* __restrict__ o_part,
    float2* __restrict__ meta_part,
    float scale,
    int32_t q_dtype,
    int32_t out_dtype,
    int32_t seq_q,
    int32_t phys_seq_q,
    int32_t kv_cap,
    int32_t n_head_q,
    int32_t n_head_kv,
    int32_t n_head_groups,
    int32_t gqa_group_size,
    int32_t kpool,
    int32_t top_k_blocks,
    int32_t split_k) {
    constexpr int kElemsPerLane = D / kWarpSize;
    constexpr int kPairsPerLane = D / (kWarpSize * 2);
    constexpr int kVecsPerRow = D / 8;  // 8 BF16/FP16 elements == 16 bytes == 1 uint4
    using KVType2 = typename KvPairTraits<KVType>::Pair;

    __shared__ int32_t s_tok[kQsaTileRows];
    alignas(16) __shared__ uint4 s_k_vec[kQsaTileRows * kVecsPerRow];
    alignas(16) __shared__ uint4 s_v_vec[kQsaTileRows * kVecsPerRow];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int64_t bq = static_cast<int64_t>(blockIdx.x);
    const int b = static_cast<int>(bq / seq_q);
    const int q_idx = static_cast<int>(bq % seq_q);
    const int kvh = static_cast<int>(blockIdx.y) / n_head_groups;
    const int hg = static_cast<int>(blockIdx.y) % n_head_groups;
    const int split_id = static_cast<int>(blockIdx.z);

    const int q_head_base = kvh * gqa_group_size + hg * kQsaWarps;
    const int q_head_end = (kvh + 1) * gqa_group_size;
    const int q_head = q_head_base + warp;
    const bool warp_active = q_head < q_head_end;

    const int32_t* row_meta =
        block_indices + static_cast<int64_t>(q_idx) * (static_cast<int64_t>(top_k_blocks) + 2);
    const int32_t raw_valid = row_meta[top_k_blocks];
    const int32_t query_pos = row_meta[top_k_blocks + 1];

    float q_reg[kElemsPerLane];
    float o_reg[kElemsPerLane];
#pragma unroll
    for (int e = 0; e < kElemsPerLane; ++e) {
        q_reg[e] = 0.0f;
        o_reg[e] = 0.0f;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;

    // Padded query rows (`query_pos < 0`) skip KV work entirely and emit exact zeros / empty split.
    if (query_pos >= 0) {
        const int32_t n_valid =
            raw_valid < 0 ? 0 : (raw_valid > top_k_blocks ? top_k_blocks : raw_valid);
        const int32_t blocks_per_split = (n_valid + split_k - 1) / split_k;
        const int32_t blk_begin = split_id * blocks_per_split;
        const int32_t blk_end =
            (blk_begin + blocks_per_split < n_valid) ? (blk_begin + blocks_per_split) : n_valid;
        const uint32_t blk_count =
            (blk_end > blk_begin) ? static_cast<uint32_t>(blk_end - blk_begin) : 0u;
        const uint32_t ukpool = static_cast<uint32_t>(kpool);
        const uint32_t blk_tokens = blk_count * ukpool;

        const uint32_t upos1 = static_cast<uint32_t>(query_pos) + 1u;
        const int32_t tail_start = static_cast<int32_t>((upos1 / ukpool) * ukpool);
        const uint32_t tail_len = (split_id == 0) ? (upos1 % ukpool) : 0u;
        const uint32_t total_tokens = blk_tokens + tail_len;

        if (warp_active && total_tokens > 0u) {
            const int64_t q_base =
                ((static_cast<int64_t>(b) * phys_seq_q + q_idx) * n_head_q + q_head) * D;
#pragma unroll
            for (int r = 0; r < kPairsPerLane; ++r) {
                const int d0 = (lane + r * kWarpSize) * 2;
                q_reg[2 * r] = qsa_load_typed_f32(q, q_dtype, q_base + d0) * scale;
                q_reg[2 * r + 1] = qsa_load_typed_f32(q, q_dtype, q_base + d0 + 1) * scale;
            }
        }

        const int64_t kv_row_stride = static_cast<int64_t>(n_head_kv) * D;
        const int64_t kv_batch_head_off =
            static_cast<int64_t>(b) * kv_cap * kv_row_stride + static_cast<int64_t>(kvh) * D;
        const KVType* k_head_base = k + kv_batch_head_off;
        const KVType* v_head_base = v + kv_batch_head_off;

        const KVType2* s_k2 = reinterpret_cast<const KVType2*>(s_k_vec);
        const KVType2* s_v2 = reinterpret_cast<const KVType2*>(s_v_vec);

        for (uint32_t t_base = 0u; t_base < total_tokens; t_base += static_cast<uint32_t>(kQsaTileRows)) {
            const uint32_t rem = total_tokens - t_base;
            const int tile_len =
                rem < static_cast<uint32_t>(kQsaTileRows) ? static_cast<int>(rem) : kQsaTileRows;

            // 1. Resolve physical KV row indices for this tile (uniform across all 8 GQA warps).
            if (tid < tile_len) {
                const uint32_t u = t_base + static_cast<uint32_t>(tid);
                int32_t tok = -1;
                if (u < blk_tokens) {
                    const uint32_t blk_off = u / ukpool;
                    const uint32_t in_blk = u - blk_off * ukpool;
                    const int32_t p = row_meta[blk_begin + static_cast<int32_t>(blk_off)];
                    if (p >= 0) {
                        const int64_t cand =
                            static_cast<int64_t>(p) * kpool + static_cast<int64_t>(in_blk);
                        if (cand >= 0 && cand < kv_cap) {
                            tok = static_cast<int32_t>(cand);
                        }
                    }
                } else {
                    const int64_t cand =
                        static_cast<int64_t>(tail_start) + static_cast<int64_t>(u - blk_tokens);
                    if (cand >= 0 && cand < kv_cap) {
                        tok = static_cast<int32_t>(cand);
                    }
                }
                s_tok[tid] = tok;
            }
            __syncthreads();

            // 2. Cooperative 128-bit coalesced load of K and V rows into shared memory.
            const int total_vecs = tile_len * kVecsPerRow;
            for (int idx = tid; idx < total_vecs; idx += kQsaThreads) {
                const int r = idx / kVecsPerRow;
                const int v_col = idx & (kVecsPerRow - 1);
                const int32_t tok = s_tok[r];
                if (tok >= 0) {
                    const int64_t row_off = static_cast<int64_t>(tok) * kv_row_stride;
                    s_k_vec[idx] =
                        reinterpret_cast<const uint4*>(k_head_base + row_off)[v_col];
                    s_v_vec[idx] =
                        reinterpret_cast<const uint4*>(v_head_base + row_off)[v_col];
                } else {
                    s_k_vec[idx] = make_uint4(0u, 0u, 0u, 0u);
                    s_v_vec[idx] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            // 3. Per-warp exact IEEE-754 dot products + online softmax + V accumulation.
            if (warp_active) {
                float my_score = -INFINITY;
                for (int j = 0; j < tile_len; ++j) {
                    const KVType2* k_row2 = s_k2 + j * (D / 2);
                    float dot = 0.0f;
#pragma unroll
                    for (int r = 0; r < kPairsPerLane; ++r) {
                        const KVType2 kv = k_row2[lane + r * kWarpSize];
                        dot = fmaf(q_reg[2 * r], low_to_f32(kv), dot);
                        dot = fmaf(q_reg[2 * r + 1], high_to_f32(kv), dot);
                    }
                    dot = warp_reduce_sum(dot);
                    if (lane == j) {
                        my_score = (s_tok[j] >= 0) ? dot : -INFINITY;
                    }
                }

                const float m_tile = warp_reduce_max(my_score);
                const float m_new = fmaxf(m_i, m_tile);
                const float alpha =
                    (m_i == -INFINITY || m_new == -INFINITY) ? 0.0f : expf(m_i - m_new);
                const float p_lane =
                    (lane < tile_len && my_score > -INFINITY) ? expf(my_score - m_new) : 0.0f;
                const float l_tile = warp_reduce_sum(p_lane);

                l_i = fmaf(l_i, alpha, l_tile);
                m_i = m_new;

#pragma unroll
                for (int e = 0; e < kElemsPerLane; ++e) {
                    o_reg[e] *= alpha;
                }

                for (int j = 0; j < tile_len; ++j) {
                    const float p_j = __shfl_sync(0xffffffffu, p_lane, j);
                    const KVType2* v_row2 = s_v2 + j * (D / 2);
#pragma unroll
                    for (int r = 0; r < kPairsPerLane; ++r) {
                        const KVType2 vv = v_row2[lane + r * kWarpSize];
                        o_reg[2 * r] = fmaf(p_j, low_to_f32(vv), o_reg[2 * r]);
                        o_reg[2 * r + 1] = fmaf(p_j, high_to_f32(vv), o_reg[2 * r + 1]);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (!warp_active) {
        return;
    }

    if (split_k == 1) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        const int64_t out_base =
            ((static_cast<int64_t>(b) * phys_seq_q + q_idx) * n_head_q + q_head) * D;
#pragma unroll
        for (int r = 0; r < kPairsPerLane; ++r) {
            const int d0 = (lane + r * kWarpSize) * 2;
            qsa_store_typed_f32(out, out_dtype, out_base + d0, o_reg[2 * r] * inv_l);
            qsa_store_typed_f32(out, out_dtype, out_base + d0 + 1, o_reg[2 * r + 1] * inv_l);
        }
    } else {
        const int64_t bqh =
            (static_cast<int64_t>(b) * seq_q + q_idx) * n_head_q + q_head;
        const int64_t part_idx = bqh * split_k + split_id;
        float* o_dst = o_part + part_idx * D;
#pragma unroll
        for (int r = 0; r < kPairsPerLane; ++r) {
            const int d0 = (lane + r * kWarpSize) * 2;
            o_dst[d0] = o_reg[2 * r];
            o_dst[d0 + 1] = o_reg[2 * r + 1];
        }
        if (lane == 0) {
            meta_part[part_idx] = make_float2(m_i, l_i);
        }
    }
}

// Grid:  (batch * seq_q, n_head_q, 1)
// Block: (D, 1, 1)  [D in {64, 128, 256}]
// Merges Split-K unnormalized partial outputs `o_part` + `(m_s, l_s)` metadata in exact IEEE F32.
template <int D>
__global__ void __launch_bounds__(D) strassen_qsa_sparse_combine_kernel(
    const float* __restrict__ o_part,
    const float2* __restrict__ meta_part,
    void* __restrict__ out,
    int32_t out_dtype,
    int32_t seq_q,
    int32_t phys_seq_q,
    int32_t n_head_q,
    int32_t split_k) {
    __shared__ float2 s_meta[kQsaMaxSplitK];

    const int d = static_cast<int>(threadIdx.x);
    const int64_t bq = static_cast<int64_t>(blockIdx.x);
    const int b = static_cast<int>(bq / seq_q);
    const int q_idx = static_cast<int>(bq % seq_q);
    const int h = static_cast<int>(blockIdx.y);
    const int64_t bqh = bq * n_head_q + h;

    if (d < split_k) {
        s_meta[d] = meta_part[bqh * split_k + d];
    }
    __syncthreads();

    float m_global = -INFINITY;
    for (int s = 0; s < split_k; ++s) {
        m_global = fmaxf(m_global, s_meta[s].x);
    }

    const int64_t out_idx =
        ((static_cast<int64_t>(b) * phys_seq_q + q_idx) * n_head_q + h) * D + d;
    if (m_global == -INFINITY) {
        qsa_store_typed_f32(out, out_dtype, out_idx, 0.0f);
        return;
    }

    float acc = 0.0f;
    float l_total = 0.0f;
    const float* o_base = o_part + bqh * split_k * D + d;
    for (int s = 0; s < split_k; ++s) {
        const float ms = s_meta[s].x;
        const float ls = s_meta[s].y;
        if (ms > -INFINITY && ls > 0.0f) {
            const float w = expf(ms - m_global);
            l_total = fmaf(ls, w, l_total);
            acc = fmaf(o_base[static_cast<int64_t>(s) * D], w, acc);
        }
    }

    const float out_val = (l_total > 0.0f) ? (acc / l_total) : 0.0f;
    qsa_store_typed_f32(out, out_dtype, out_idx, out_val);
}

template <int D, typename KVType>
CuResult launch_qsa_sparse_typed(
    const StrassenQsaSparseAttnDesc& d,
    float eff_scale,
    int32_t gqa_group_size,
    int32_t n_head_groups,
    float* o_part,
    float2* meta_part,
    cudaStream_t stream) {
    const dim3 grid(
        static_cast<unsigned int>(static_cast<int64_t>(d.batch) * d.seq_q),
        static_cast<unsigned int>(d.n_head_kv * n_head_groups),
        static_cast<unsigned int>(d.split_k));
    qsa_sparse_attn_kernel<D, KVType><<<grid, kQsaThreads, 0, stream>>>(
        d.q,
        static_cast<const KVType*>(d.k),
        static_cast<const KVType*>(d.v),
        d.block_indices,
        d.out,
        o_part,
        meta_part,
        eff_scale,
        d.q_dtype,
        d.out_dtype,
        d.seq_q,
        d.phys_seq_q,
        d.kv_cap,
        d.n_head_q,
        d.n_head_kv,
        n_head_groups,
        gqa_group_size,
        d.kpool,
        d.top_k_blocks,
        d.split_k);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess || d.split_k <= 1) {
        return static_cast<CuResult>(err);
    }

    const dim3 combine_grid(
        static_cast<unsigned int>(static_cast<int64_t>(d.batch) * d.seq_q),
        static_cast<unsigned int>(d.n_head_q),
        1u);
    strassen_qsa_sparse_combine_kernel<D><<<combine_grid, D, 0, stream>>>(
        o_part,
        meta_part,
        d.out,
        d.out_dtype,
        d.seq_q,
        d.phys_seq_q,
        d.n_head_q,
        d.split_k);
    return static_cast<CuResult>(cudaGetLastError());
}

template <int D>
CuResult launch_qsa_sparse_dim(
    const StrassenQsaSparseAttnDesc& d,
    float eff_scale,
    int32_t gqa_group_size,
    int32_t n_head_groups,
    float* o_part,
    float2* meta_part,
    cudaStream_t stream) {
    if (d.kv_dtype == StrassenQsaSparseAttnDesc::DTYPE_BF16) {
        return launch_qsa_sparse_typed<D, __nv_bfloat16>(
            d, eff_scale, gqa_group_size, n_head_groups, o_part, meta_part, stream);
    }
    return launch_qsa_sparse_typed<D, __half>(
        d, eff_scale, gqa_group_size, n_head_groups, o_part, meta_part, stream);
}

}  // namespace

STRASSEN_EXPORT CuResult strassen_qsa_sparse_attention(
    const StrassenQsaSparseAttnDesc* desc,
    cudaStream_t stream) {
    if (!desc || !desc->q || !desc->k || !desc->v || !desc->block_indices || !desc->out) {
        return static_cast<CuResult>(cudaErrorInvalidValue);
    }
    if (desc->batch <= 0 || desc->seq_q <= 0 || desc->phys_seq_q < desc->seq_q ||
        desc->kv_cap <= 0 || desc->n_head_q <= 0 || desc->n_head_kv <= 0 ||
        (desc->n_head_q % desc->n_head_kv) != 0 || desc->kpool <= 0 || desc->top_k_blocks <= 0 ||
        desc->split_k < 1 || desc->split_k > kQsaMaxSplitK) {
        return static_cast<CuResult>(cudaErrorInvalidValue);
    }
    if (desc->head_dim != 64 && desc->head_dim != 128 && desc->head_dim != 256) {
        return static_cast<CuResult>(cudaErrorNotSupported);
    }
    if (desc->q_dtype < StrassenQsaSparseAttnDesc::DTYPE_F32 ||
        desc->q_dtype > StrassenQsaSparseAttnDesc::DTYPE_F16 ||
        desc->out_dtype < StrassenQsaSparseAttnDesc::DTYPE_F32 ||
        desc->out_dtype > StrassenQsaSparseAttnDesc::DTYPE_F16 ||
        (desc->kv_dtype != StrassenQsaSparseAttnDesc::DTYPE_BF16 &&
         desc->kv_dtype != StrassenQsaSparseAttnDesc::DTYPE_F16)) {
        return static_cast<CuResult>(cudaErrorNotSupported);
    }
    if (((reinterpret_cast<uintptr_t>(desc->k) | reinterpret_cast<uintptr_t>(desc->v)) & 15u) != 0u) {
        return static_cast<CuResult>(cudaErrorInvalidValue);
    }

    const int64_t b_sq = static_cast<int64_t>(desc->batch) * desc->seq_q;
    const int32_t gqa_group_size = desc->n_head_q / desc->n_head_kv;
    const int32_t n_head_groups = (gqa_group_size + kQsaWarps - 1) / kQsaWarps;
    if (b_sq > INT_MAX ||
        static_cast<int64_t>(desc->n_head_kv) * n_head_groups > 65535 ||
        desc->n_head_q > 65535) {
        return static_cast<CuResult>(cudaErrorInvalidConfiguration);
    }

    float* o_part = nullptr;
    float2* meta_part = nullptr;
    if (desc->split_k > 1) {
        const size_t bqh = static_cast<size_t>(b_sq) * static_cast<size_t>(desc->n_head_q);
        const size_t parts = bqh * static_cast<size_t>(desc->split_k);
        const size_t o_bytes =
            qsa_align_up_256(parts * static_cast<size_t>(desc->head_dim) * sizeof(float));
        const size_t m_bytes = qsa_align_up_256(parts * sizeof(float2));
        const size_t need_bytes = o_bytes + m_bytes;
        if (!desc->workspace || desc->workspace_bytes < need_bytes ||
            (reinterpret_cast<uintptr_t>(desc->workspace) & 7u) != 0u) {
            return static_cast<CuResult>(cudaErrorInvalidValue);
        }
        char* ws = static_cast<char*>(desc->workspace);
        o_part = reinterpret_cast<float*>(ws);
        meta_part = reinterpret_cast<float2*>(ws + o_bytes);
    }

    const float eff_scale =
        (desc->scale != 0.0f) ? desc->scale : (1.0f / sqrtf(static_cast<float>(desc->head_dim)));

    switch (desc->head_dim) {
        case 64:
            return launch_qsa_sparse_dim<64>(
                *desc, eff_scale, gqa_group_size, n_head_groups, o_part, meta_part, stream);
        case 128:
            return launch_qsa_sparse_dim<128>(
                *desc, eff_scale, gqa_group_size, n_head_groups, o_part, meta_part, stream);
        case 256:
            return launch_qsa_sparse_dim<256>(
                *desc, eff_scale, gqa_group_size, n_head_groups, o_part, meta_part, stream);
        default:
            return static_cast<CuResult>(cudaErrorNotSupported);
    }
}
