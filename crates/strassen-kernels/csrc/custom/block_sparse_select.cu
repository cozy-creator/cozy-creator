// SPDX-License-Identifier: Apache-2.0
// Single-pass cached-score 8-warp cooperative Sol exact FP32 threshold (`mu + tau * sigma`)
// and deterministic sorted routing kernel (`crates/strassen/csrc/attn/sol_route.cu`).
//
// Improvements over legacy `sol_exact_threshold_and_route_kernel`:
// - 1 CTA per 128-row query tile (2 adjacent 64-token Sol query blocks `qi0, qi1`), sharing
//   a single HBM read of `K_c` across both blocks (6x less HBM traffic than 3-pass per-64).
// - Caches coarse FP32 scores in dynamic shared memory for `num_k_blk <= 4096` (up to 262k tokens),
//   eliminating the 2nd and 3rd HBM scans of `K_c`.
// - 100% 8-warp cooperative thresholding & deterministic sorted compaction with 3 total
//   `__syncthreads()` barriers (down from 49-55) and zero warp-0 serialization.
// - Compiled WITHOUT `--use_fast_math` for exact IEEE-754 `mu + tau * sqrtf(var)`.

#include "attention_common.cuh"
#include "kernel_table.hpp"

namespace strassen_attn {
namespace {

__device__ __forceinline__ void load_bf16x4_aligned(
    const __nv_bfloat16* p, bool aligned_8, float out[4]) {
    if (aligned_8) {
        const uint2 raw = *reinterpret_cast<const uint2*>(p);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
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

template <bool kCached>
__global__ void __launch_bounds__(kThreads, 1) block_sparse_select_kernel(
    const __nv_bfloat16* __restrict__ q_c,
    const __nv_bfloat16* __restrict__ k_c,
    float* __restrict__ thresh_out,
    int32_t* __restrict__ exact_counts,
    int32_t* __restrict__ exact_indices,
    uint32_t* __restrict__ exact_bitmask,
    int heads,
    int q_start_row,
    int q_cta_start,
    int num_q_cta,
    int num_q_blk,
    int num_k_blk,
    int num_k_words,
    int sink_q_end_blk,
    int sink_k_end_blk,
    int q_key_offset,
    float scale_log2,
    float tau) {
    constexpr int kMaxCachedWords = kSolRouteMaxCachedBlocks / 32;  // 128 words = 512 B
    extern __shared__ float s_scores_raw[];
    float* s_scores0 = s_scores_raw;
    float* s_scores1 = s_scores_raw + num_k_blk;

    const int cta = blockIdx.x + q_cta_start;
    const int head = blockIdx.y;
    const int b = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t bh = static_cast<int64_t>(b) * heads + head;

    const int qi0 = cta * 2;
    const int qi1 = qi0 + 1;
    const bool qi0_active = (qi0 < num_q_blk) && ((qi0 + 1) * kSolBlockQ > q_start_row);
    const bool qi1_active = (qi1 < num_q_blk) && ((qi1 + 1) * kSolBlockQ > q_start_row);

    // Load Q_c[qi0] and Q_c[qi1] into warp-replicated registers (32 lanes x 4 dims = 128 dims).
    float q0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float q1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (qi0_active) {
        load_bf16x4(q_c + (bh * num_q_blk + qi0) * kHeadDim + lane * 4, q0);
    }
    if (qi1_active) {
        load_bf16x4(q_c + (bh * num_q_blk + qi1) * kHeadDim + lane * 4, q1);
    }

    const __nv_bfloat16* kc_head = k_c + bh * static_cast<int64_t>(num_k_blk) * kHeadDim;
    const bool kc_aligned_8 = (reinterpret_cast<uintptr_t>(kc_head) & 7u) == 0u;

    __shared__ float s_warp_red0[kWarps];
    __shared__ float s_warp_red1[kWarps];
    // Warps finish reading the means at different times. Keep both sets of
    // partials alive until barrier 2 so no warp can overwrite another's input.
    __shared__ float s_warp_sq0[kWarps];
    __shared__ float s_warp_sq1[kWarps];
    __shared__ int32_t s_warp_cnt[kWarps];
    // Warp-uniform bitmask cache in SMEM (replaces dynamically-indexed `uint32_t local_masks[16]`
    // in `.local` memory; 512 B total for kCached, <= 32.7 KiB static+dynamic SMEM).
    __shared__ uint32_t s_masks[kCached ? kMaxCachedWords : 1];
    // Streaming (`!kCached`) stages Q_c[qi0..qi1] in 1 KiB SMEM after Pass 1 so q0/q1 die early.
    __shared__ __align__(16) float s_qc[kCached ? 1 : 2][kCached ? 1 : kHeadDim];

    // ------------------------------------------------------------------------
    // Pass 1: 1x HBM read of K_c -> compute coarse scores (and cache in smem) + exact sum.
    // ------------------------------------------------------------------------
    float w_sum0 = 0.0f;
    float w_sum1 = 0.0f;
    for (int j = warp; j < num_k_blk; j += kWarps) {
        float kv[4];
        load_bf16x4_aligned(kc_head + static_cast<int64_t>(j) * kHeadDim + lane * 4, kc_aligned_8, kv);

        float dot0 = 0.0f;
        float dot1 = 0.0f;
        if (qi0_active) {
            dot0 = q0[0] * kv[0] + q0[1] * kv[1] + q0[2] * kv[2] + q0[3] * kv[3];
            dot0 = warp_reduce_sum(dot0) * scale_log2;
            if (lane == 0) {
                if constexpr (kCached) {
                    s_scores0[j] = dot0;
                }
                w_sum0 += dot0;
            }
        }
        if (qi1_active) {
            dot1 = q1[0] * kv[0] + q1[1] * kv[1] + q1[2] * kv[2] + q1[3] * kv[3];
            dot1 = warp_reduce_sum(dot1) * scale_log2;
            if (lane == 0) {
                if constexpr (kCached) {
                    s_scores1[j] = dot1;
                }
                w_sum1 += dot1;
            }
        }
    }
    if constexpr (!kCached) {
        (void)s_masks;
        if (warp == 0) {
            *reinterpret_cast<float4*>(&s_qc[0][lane * 4]) = make_float4(q0[0], q0[1], q0[2], q0[3]);
            *reinterpret_cast<float4*>(&s_qc[1][lane * 4]) = make_float4(q1[0], q1[1], q1[2], q1[3]);
        }
    } else {
        (void)s_qc;
    }
    if (lane == 0) {
        s_warp_red0[warp] = w_sum0;
        s_warp_red1[warp] = w_sum1;
    }
    __syncthreads();  // Barrier 1: s_scores0/1 (or s_qc) and warp sums visible.

    float sum0 = 0.0f;
    float sum1 = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        sum0 += s_warp_red0[w];
        sum1 += s_warp_red1[w];
    }
    const float inv_nk = (num_k_blk > 0) ? (1.0f / static_cast<float>(num_k_blk)) : 0.0f;
    const float mu0 = sum0 * inv_nk;
    const float mu1 = sum1 * inv_nk;

    // ------------------------------------------------------------------------
    // Pass 2: Exact FP32 variance var = max(mean((s - mu)^2), 0) -> thresh = mu + tau * sigma.
    // ------------------------------------------------------------------------
    float w_sq0 = 0.0f;
    float w_sq1 = 0.0f;
    if constexpr (kCached) {
        for (int j = tid; j < num_k_blk; j += kThreads) {
            if (qi0_active) {
                const float diff0 = s_scores0[j] - mu0;
                w_sq0 += diff0 * diff0;
            }
            if (qi1_active) {
                const float diff1 = s_scores1[j] - mu1;
                w_sq1 += diff1 * diff1;
            }
        }
        w_sq0 = warp_reduce_sum(w_sq0);
        w_sq1 = warp_reduce_sum(w_sq1);
    } else {
        for (int j = warp; j < num_k_blk; j += kWarps) {
            float kv[4];
            load_bf16x4_aligned(
                kc_head + static_cast<int64_t>(j) * kHeadDim + lane * 4, kc_aligned_8, kv);
            if (qi0_active) {
                const float4 q0v = *reinterpret_cast<const float4*>(&s_qc[0][lane * 4]);
                const float d0 =
                    warp_reduce_sum(q0v.x * kv[0] + q0v.y * kv[1] + q0v.z * kv[2] + q0v.w * kv[3]) *
                    scale_log2;
                if (lane == 0) {
                    const float diff0 = d0 - mu0;
                    w_sq0 += diff0 * diff0;
                }
            }
            if (qi1_active) {
                const float4 q1v = *reinterpret_cast<const float4*>(&s_qc[1][lane * 4]);
                const float d1 =
                    warp_reduce_sum(q1v.x * kv[0] + q1v.y * kv[1] + q1v.z * kv[2] + q1v.w * kv[3]) *
                    scale_log2;
                if (lane == 0) {
                    const float diff1 = d1 - mu1;
                    w_sq1 += diff1 * diff1;
                }
            }
        }
    }
    if (lane == 0) {
        s_warp_sq0[warp] = w_sq0;
        s_warp_sq1[warp] = w_sq1;
    }
    __syncthreads();  // Barrier 2: warp variance sums visible.

    float sq0 = 0.0f;
    float sq1 = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        sq0 += s_warp_sq0[w];
        sq1 += s_warp_sq1[w];
    }
    const float var0 = fmaxf(sq0 * inv_nk, 0.0f);
    const float var1 = fmaxf(sq1 * inv_nk, 0.0f);
    const float thresh0 = mu0 + tau * sqrtf(var0);
    const float thresh1 = mu1 + tau * sqrtf(var1);

    if (tid == 0) {
        if (qi0_active) {
            thresh_out[bh * num_q_blk + qi0] = thresh0;
        }
        if (qi1_active) {
            thresh_out[bh * num_q_blk + qi1] = thresh1;
        }
    }

    // ------------------------------------------------------------------------
    // Pass 3: 8-warp cooperative bitmask & deterministic sorted exact_indices compaction.
    // Each warp owns a contiguous range of 32-block words [w_begin, w_end) so emitted
    // exact_indices are strictly sorted in ascending j order with only 1 sync barrier.
    // ------------------------------------------------------------------------
    uint32_t* mask_row = exact_bitmask + (bh * num_q_cta + cta) * num_k_words;

    const bool q0_sink = qi0_active && (qi0 < sink_q_end_blk);
    const bool q1_sink = qi1_active && (qi1 < sink_q_end_blk);
    // Align diagonal locality band with `Q_live`'s global key offset (`q_key_offset = max(seq_k - seq_q, 0)`),
    // reducing identically to `abs(qi - j) <= 1` whenever `q_key_offset == 0`.
    const int q0_k_lo = (q_key_offset + qi0 * kSolBlockQ) / kSolBlockK;
    const int q0_k_hi = (q_key_offset + (qi0 + 1) * kSolBlockQ - 1) / kSolBlockK;
    const int q1_k_lo = (q_key_offset + qi1 * kSolBlockQ) / kSolBlockK;
    const int q1_k_hi = (q_key_offset + (qi1 + 1) * kSolBlockQ - 1) / kSolBlockK;
    const int words_per_warp = ceil_div(num_k_words, kWarps);
    const int w_begin = warp * words_per_warp;
    const int w_end = min(num_k_words, w_begin + words_per_warp);

    int warp_exact_cnt = 0;

    for (int w = w_begin; w < w_end; ++w) {
        const int j = w * 32 + lane;
        bool is_exact = false;
        if (j < num_k_blk) {
            const bool k_sink = (j < sink_k_end_blk);
            if (qi0_active) {
                const bool near0 = (j >= q0_k_lo - 1) && (j <= q0_k_hi + 1);
                if (q0_sink || k_sink || near0) {
                    is_exact = true;
                } else if constexpr (kCached) {
                    is_exact = (s_scores0[j] > thresh0);
                }
            }
            if (!is_exact && qi1_active) {
                const bool near1 = (j >= q1_k_lo - 1) && (j <= q1_k_hi + 1);
                if (q1_sink || k_sink || near1) {
                    is_exact = true;
                } else if constexpr (kCached) {
                    is_exact = (s_scores1[j] > thresh1);
                }
            }
        }

        // Streaming fallback for >262k tokens: evaluate K_c dot product per lane cleanly.
        if constexpr (!kCached) {
            const int j_base = w * 32;
            const int j_lim = min(num_k_blk, j_base + 32);
            uint32_t computed_mask = __ballot_sync(0xffffffffu, is_exact);
            for (int jj = j_base; jj < j_lim; ++jj) {
                const uint32_t bit = 1u << (jj - j_base);
                if ((computed_mask & bit) != 0u) {
                    continue;
                }
                float kv[4];
                load_bf16x4_aligned(
                    kc_head + static_cast<int64_t>(jj) * kHeadDim + lane * 4, kc_aligned_8, kv);
                bool sel = false;
                if (qi0_active) {
                    const float4 q0v = *reinterpret_cast<const float4*>(&s_qc[0][lane * 4]);
                    const float s0 =
                        warp_reduce_sum(q0v.x * kv[0] + q0v.y * kv[1] + q0v.z * kv[2] + q0v.w * kv[3]) *
                        scale_log2;
                    sel = (s0 > thresh0);
                }
                if (!sel && qi1_active) {
                    const float4 q1v = *reinterpret_cast<const float4*>(&s_qc[1][lane * 4]);
                    const float s1 =
                        warp_reduce_sum(q1v.x * kv[0] + q1v.y * kv[1] + q1v.z * kv[2] + q1v.w * kv[3]) *
                        scale_log2;
                    sel = (s1 > thresh1);
                }
                if (sel) {
                    computed_mask |= bit;
                }
            }
            if (lane == 0) {
                mask_row[w] = computed_mask;
            }
            warp_exact_cnt += __popc(computed_mask);
        } else {
            const uint32_t word_mask = __ballot_sync(0xffffffffu, is_exact);
            if (lane == 0) {
                if (w < kMaxCachedWords) {
                    s_masks[w] = word_mask;
                }
                mask_row[w] = word_mask;
            }
            warp_exact_cnt += __popc(word_mask);
        }
    }

    if (lane == 0) {
        s_warp_cnt[warp] = warp_exact_cnt;
    }
    __syncthreads();  // Barrier 3: warp exact counts & s_masks visible.

    int write_pos = 0;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        if (w < warp) {
            write_pos += s_warp_cnt[w];
        }
    }
    if (tid == 0) {
        int total_exact = 0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            total_exact += s_warp_cnt[w];
        }
        exact_counts[bh * num_q_cta + cta] = total_exact;
    }

    int32_t* idx_row = exact_indices + (bh * num_q_cta + cta) * num_k_blk;
    const uint32_t lane_prefix_mask = (1u << lane) - 1u;
    for (int w = w_begin; w < w_end; ++w) {
        uint32_t word_mask;
        if constexpr (kCached) {
            word_mask = (w < kMaxCachedWords) ? s_masks[w] : mask_row[w];
        } else {
            word_mask = mask_row[w];
        }
        if (word_mask != 0u) {
            if ((word_mask >> lane) & 1u) {
                const int lane_off = __popc(word_mask & lane_prefix_mask);
                idx_row[write_pos + lane_off] = w * 32 + lane;
            }
            write_pos += __popc(word_mask);
        }
    }
}

// ============================================================================
// 4x2 Super-Tile Pooling (`64x64` Sol bitmask -> `256x128` Blackwell FA4-FP8 super-tiles)
// Guarantees pooled[q_tile, k_tile] is strictly a superset of 64x64 exact decisions.
// ============================================================================

__global__ void __launch_bounds__(kThreads) block_sparse_pool_kernel(
    const uint32_t* __restrict__ exact_bitmask,
    int8_t* __restrict__ pooled_mask,
    int32_t* __restrict__ pooled_counts,
    int32_t* __restrict__ pooled_indices,
    int heads,
    int num_q_cta,
    int num_k_blk,
    int num_k_words,
    int q_tiles_256,
    int k_tiles_128,
    int q_tile_start,
    int sink_q_end_tile,
    int sink_k_end_tile) {
    const int q_tile = blockIdx.x + q_tile_start;
    const int head = blockIdx.y;
    const int b = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t bh = static_cast<int64_t>(b) * heads + head;

    const int cta0 = q_tile * 2;
    const int cta1 = cta0 + 1;
    const uint32_t* mask0 = exact_bitmask + (bh * num_q_cta + cta0) * num_k_words;
    const uint32_t* mask1 =
        (cta1 < num_q_cta) ? (exact_bitmask + (bh * num_q_cta + cta1) * num_k_words) : nullptr;

    int8_t* out_mask = pooled_mask + (bh * q_tiles_256 + q_tile) * k_tiles_128;
    int32_t* out_idx = pooled_indices + (bh * q_tiles_256 + q_tile) * k_tiles_128;

    const bool q_is_sink = (q_tile < sink_q_end_tile);
    const int num_kt_words = ceil_div(k_tiles_128, 32);
    const int words_per_warp = ceil_div(num_kt_words, kWarps);
    const int w_begin = warp * words_per_warp;
    const int w_end = min(num_kt_words, w_begin + words_per_warp);

    __shared__ int32_t s_warp_cnt[kWarps];

    // Pass 1: compute pooled_mask[kt] and per-warp exact super-tile count.
    int warp_cnt = 0;
    for (int w = w_begin; w < w_end; ++w) {
        const int kt = w * 32 + lane;
        bool exact = false;
        if (kt < k_tiles_128) {
            if (q_is_sink || kt < sink_k_end_tile) {
                exact = true;
            } else {
                const int j0 = kt * 2;
                const int j1 = j0 + 1;
                const int w0 = j0 >> 5;
                const int b0 = j0 & 31;
                uint32_t m = mask0[w0];
                if (mask1 != nullptr) {
                    m |= mask1[w0];
                }
                if ((m >> b0) & 1u) {
                    exact = true;
                } else if (j1 < num_k_blk) {
                    const int w1 = j1 >> 5;
                    const int b1 = j1 & 31;
                    uint32_t m1 = mask0[w1];
                    if (mask1 != nullptr) {
                        m1 |= mask1[w1];
                    }
                    if ((m1 >> b1) & 1u) {
                        exact = true;
                    }
                }
            }
            out_mask[kt] = exact ? int8_t{1} : int8_t{0};
        }
        const uint32_t wm = __ballot_sync(0xffffffffu, exact);
        warp_cnt += __popc(wm);
    }

    if (lane == 0) {
        s_warp_cnt[warp] = warp_cnt;
    }
    __syncthreads();

    int write_pos = 0;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        if (w < warp) {
            write_pos += s_warp_cnt[w];
        }
    }
    if (tid == 0) {
        int total = 0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            total += s_warp_cnt[w];
        }
        pooled_counts[bh * q_tiles_256 + q_tile] = total;
    }

    // Pass 2: deterministic ascending compaction of exact super-tile indices.
    const uint32_t lane_prefix_mask = (1u << lane) - 1u;
    for (int w = w_begin; w < w_end; ++w) {
        const int kt = w * 32 + lane;
        const bool exact = (kt < k_tiles_128) && (out_mask[kt] != 0);
        const uint32_t wm = __ballot_sync(0xffffffffu, exact);
        if (wm != 0u) {
            if (exact) {
                const int lane_off = __popc(wm & lane_prefix_mask);
                out_idx[write_pos + lane_off] = kt;
            }
            write_pos += __popc(wm);
        }
    }
}

}  // namespace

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
    int q_key_offset,
    float scale_log2,
    float tau,
    cudaStream_t stream) {
    const int active_ctas = num_q_cta - q_cta_start;
    if (active_ctas <= 0) {
        return cudaSuccess;
    }
    const dim3 grid(active_ctas, heads, batch);
    if (num_k_blk <= kSolRouteMaxCachedBlocks) {
        const size_t smem_bytes = static_cast<size_t>(2 * num_k_blk) * sizeof(float);
        block_sparse_select_kernel<true><<<grid, kThreads, smem_bytes, stream>>>(
            q_c, k_c, thresh_out, exact_counts, exact_indices, exact_bitmask,
            heads, q_start_row, q_cta_start, num_q_cta, num_q_blk, num_k_blk, num_k_words,
            sink_q_end_blk, sink_k_end_blk, q_key_offset, scale_log2, tau);
    } else {
        block_sparse_select_kernel<false><<<grid, kThreads, 0, stream>>>(
            q_c, k_c, thresh_out, exact_counts, exact_indices, exact_bitmask,
            heads, q_start_row, q_cta_start, num_q_cta, num_q_blk, num_k_blk, num_k_words,
            sink_q_end_blk, sink_k_end_blk, q_key_offset, scale_log2, tau);
    }
    return cudaGetLastError();
}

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
    cudaStream_t stream) {
    const int active_tiles = q_tiles_256 - q_tile_start;
    if (active_tiles <= 0) {
        return cudaSuccess;
    }
    const dim3 grid(active_tiles, heads, batch);
    block_sparse_pool_kernel<<<grid, kThreads, 0, stream>>>(
        exact_bitmask, pooled_mask, pooled_counts, pooled_indices,
        heads, num_q_cta, num_k_blk, num_k_words, q_tiles_256, k_tiles_128,
        q_tile_start, sink_q_end_tile, sink_k_end_tile);
    return cudaGetLastError();
}

}  // namespace strassen_attn
