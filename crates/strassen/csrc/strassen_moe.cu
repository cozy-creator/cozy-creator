// SPDX-License-Identifier: Apache-2.0
// GPU-native Mixture-of-Experts (MoE) routing, deterministic radix-style permutation, and
// persistent Tensor Core (`mma.sync.aligned.m16n8k16`) Grouped GEMM kernels.
//
// Zero host synchronization, zero raw CUDA allocations, 100% CUDA Graph capturable:
// 1. `strassen_moe_route_topk_f32`: exact FP32 softmax + deterministic lowest-index tie-broken
//    top-K selection + `max(sum, 1e-8)` renormalization + per-expert count histogram.
// 2. `strassen_moe_permute_indices_i32`: single-block exclusive prefix sum (`expert_offsets[E+1]`)
//    + deterministic stable token-order permutation (`sorted_token_indices`, `sorted_weights`,
//    `inv_pos`) with zero global atomics.
// 3. `strassen_moe_grouped_gemm_bf16`: persistent tile-scheduled BF16 Tensor Core Grouped GEMM
//    reading `expert_offsets[0..E+1]` directly from device memory (supports both contiguous
//    stacked `[E, N, K]` weights and device pointer arrays `[E]`).

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>

#ifdef _WIN32
#define STRASSEN_EXPORT __declspec(dllexport)
#else
#define STRASSEN_EXPORT __attribute__((visibility("default")))
#endif

namespace strassen_moe {
namespace {

constexpr int kMaxTopK = 16;

// ============================================================================
// 1. GPU-Native FP32 Top-K MoE Router (1 warp per token)
// ============================================================================

__global__ void moe_route_topk_f32_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ topk_indices,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ expert_counts,
    int num_tokens,
    int num_experts,
    int top_k) {
    const int warp_in_block = static_cast<int>(threadIdx.x >> 5u);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int tok = static_cast<int>(blockIdx.x) * 4 + warp_in_block;
    if (tok >= num_tokens) {
        return;
    }

    const float* row = logits + static_cast<int64_t>(tok) * num_experts;

    // Pass 1: row max across experts 0..num_experts.
    float local_max = -INFINITY;
    for (int e = lane; e < num_experts; e += 32) {
        const float v = row[e];
        if (v > local_max) {
            local_max = v;
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_xor_sync(0xFFFFFFFFu, local_max, offset);
        if (other > local_max) {
            local_max = other;
        }
    }
    const bool finite_max = isfinite(local_max);

    // Pass 2: exact FP32 exp sum (ignoring non-finite entries so partial NaNs never poison sum).
    float local_sum = 0.0f;
    if (finite_max) {
        for (int e = lane; e < num_experts; e += 32) {
            const float v = row[e];
            if (isfinite(v)) {
                const float ex = expf(v - local_max);
                if (isfinite(ex)) {
                    local_sum += ex;
                }
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, offset);
        }
    }
    const float inv_sum = (finite_max && isfinite(local_sum) && local_sum > 0.0f)
        ? (1.0f / local_sum)
        : 0.0f;

    // Pass 3: deterministic top-K with lowest-index tie breaking (immune to partial/all NaNs).
    int chosen_idx[kMaxTopK];
    float chosen_prob[kMaxTopK];
    float top_sum = 0.0f;

    for (int slot = 0; slot < top_k; ++slot) {
        float best_val = -INFINITY;
        int best_idx = num_experts;

        for (int e = lane; e < num_experts; e += 32) {
            bool already = false;
            for (int prev = 0; prev < slot; ++prev) {
                if (chosen_idx[prev] == e) {
                    already = true;
                    break;
                }
            }
            if (already) {
                continue;
            }
            const float v = row[e];
            const float raw_p = (finite_max && isfinite(v)) ? (expf(v - local_max) * inv_sum) : 0.0f;
            const float p = isfinite(raw_p) ? raw_p : 0.0f;
            if (best_idx == num_experts || p > best_val || (p == best_val && e < best_idx)) {
                best_val = p;
                best_idx = e;
            }
        }

#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other_val = __shfl_xor_sync(0xFFFFFFFFu, best_val, offset);
            const int other_idx = __shfl_xor_sync(0xFFFFFFFFu, best_idx, offset);
            if (other_idx != num_experts &&
                (best_idx == num_experts || other_val > best_val ||
                 (other_val == best_val && other_idx < best_idx))) {
                best_val = other_val;
                best_idx = other_idx;
            }
        }

        chosen_idx[slot] = best_idx;
        chosen_prob[slot] = best_val;
        top_sum += best_val;
    }

    if (lane == 0) {
        const float denom = fmaxf(top_sum, 1e-8f);
        const int64_t out_base = static_cast<int64_t>(tok) * top_k;
        for (int slot = 0; slot < top_k; ++slot) {
            const int e = chosen_idx[slot];
            topk_indices[out_base + slot] = static_cast<int32_t>(e);
            topk_weights[out_base + slot] = chosen_prob[slot] / denom;
            if (e >= 0 && e < num_experts) {
                atomicAdd(&expert_counts[e], 1);
            }
        }
    }
}

// ============================================================================
// 2. Exclusive Prefix Sum (`expert_offsets[E+1]`) + Deterministic Stable Permute
// ============================================================================

__global__ void moe_expert_offsets_kernel(
    const int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ expert_offsets,
    int num_experts) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    int32_t running = 0;
    for (int e = 0; e < num_experts; ++e) {
        expert_offsets[e] = running;
        running += expert_counts[e];
    }
    expert_offsets[num_experts] = running;
}

// 1 block (128 threads = 4 warps) per expert `e`: preserves exact ascending slot order within
// each expert using warp ballots + shared-memory warp prefix sums (zero atomics).
__global__ void moe_stable_permute_kernel(
    const int32_t* __restrict__ topk_indices,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ sorted_token_indices,
    float* __restrict__ sorted_weights,
    int32_t* __restrict__ inv_pos,
    int total_assignments,
    int top_k) {
    __shared__ int warp_counts[4];

    const int e = static_cast<int>(blockIdx.x);
    const int base = expert_offsets[e];
    const int end = expert_offsets[e + 1];
    if (base >= end) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const uint32_t lane_mask_lt = (lane == 0) ? 0u : ((1u << lane) - 1u);

    int cursor = base;
    for (int chunk_base = 0; chunk_base < total_assignments; chunk_base += 128) {
        const int slot = chunk_base + tid;
        const bool match = (slot < total_assignments) && (topk_indices[slot] == e);
        const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, match);
        const int intra_rank = __popc(ballot & lane_mask_lt);
        if (lane == 0) {
            warp_counts[warp_id] = __popc(ballot);
        }
        __syncthreads();

        int warp_prefix = 0;
        for (int w = 0; w < warp_id; ++w) {
            warp_prefix += warp_counts[w];
        }
        const int chunk_matches = warp_counts[0] + warp_counts[1] + warp_counts[2] + warp_counts[3];

        if (match) {
            const int pos = cursor + warp_prefix + intra_rank;
            sorted_token_indices[pos] = static_cast<int32_t>(slot / top_k);
            sorted_weights[pos] = topk_weights[slot];
            inv_pos[slot] = static_cast<int32_t>(pos);
        }
        cursor += chunk_matches;
        __syncthreads();
    }
}

// ============================================================================
// 3. Persistent Tensor Core (`mma.sync.aligned.m16n8k16`) BF16 Grouped GEMM
//    Reads `expert_offsets[0..E+1]` directly from device memory (zero host sync).
// ============================================================================

constexpr int kBm = 64;
constexpr int kBn = 64;
constexpr int kBk = 32;
constexpr int kSmemStride = kBk + 8;

__device__ __forceinline__ void mma_bf16_m16n8k16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1;
#endif
}

__global__ void moe_grouped_gemm_bf16_kernel(
    const uint16_t* __restrict__ x_sorted,
    const uint16_t* __restrict__ weights_stacked,
    const void* const* __restrict__ weight_ptrs,
    const uint16_t* __restrict__ biases_stacked,
    const void* const* __restrict__ bias_ptrs,
    const int32_t* __restrict__ expert_offsets,
    uint16_t* __restrict__ y_sorted,
    int num_experts,
    int n_out,
    int k_in) {
    __shared__ uint16_t smem_a[kBm][kSmemStride];
    __shared__ uint16_t smem_b[kBn][kSmemStride];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (warp_id >> 1) * 32;
    const int warp_n = (warp_id & 1) * 32;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int tiles_n = (n_out + kBn - 1) / kBn;
    const int64_t w_expert_elems = static_cast<int64_t>(n_out) * k_in;

    int64_t my_tile = static_cast<int64_t>(blockIdx.x);
    const int64_t tile_step = static_cast<int64_t>(gridDim.x);
    int64_t running_tile = 0;

    for (int e = 0; e < num_experts; ++e) {
        const int row_start = expert_offsets[e];
        const int row_end = expert_offsets[e + 1];
        const int m_e = row_end - row_start;
        if (m_e <= 0) {
            continue;
        }
        const int tiles_m = (m_e + kBm - 1) / kBm;
        const int64_t expert_tiles = static_cast<int64_t>(tiles_m) * tiles_n;

        const uint16_t* x_e = x_sorted + static_cast<int64_t>(row_start) * k_in;
        uint16_t* y_e = y_sorted + static_cast<int64_t>(row_start) * n_out;
        const uint16_t* w_e = (weight_ptrs != nullptr)
            ? static_cast<const uint16_t*>(weight_ptrs[e])
            : (weights_stacked + static_cast<int64_t>(e) * w_expert_elems);
        const __nv_bfloat16* b_e = nullptr;
        if (bias_ptrs != nullptr) {
            b_e = static_cast<const __nv_bfloat16*>(bias_ptrs[e]);
        } else if (biases_stacked != nullptr) {
            b_e = reinterpret_cast<const __nv_bfloat16*>(
                biases_stacked + static_cast<int64_t>(e) * n_out);
        }

        while (my_tile < running_tile + expert_tiles) {
            const int64_t local_tile = my_tile - running_tile;
            const int tm = static_cast<int>(local_tile / tiles_n);
            const int tn = static_cast<int>(local_tile - static_cast<int64_t>(tm) * tiles_n);
            const int block_m = tm * kBm;
            const int block_n = tn * kBn;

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

            for (int k0 = 0; k0 < k_in; k0 += kBk) {
                const int row_local = tid >> 1;          // 0..63
                const int col_local = (tid & 1) << 4;    // 0 or 16
                const int gk_base = k0 + col_local;

                // Load A tile [64, 32]
                const int gm = block_m + row_local;
                if (gm < m_e && gk_base + 16 <= k_in) {
                    const uint16_t* src_a = x_e + static_cast<int64_t>(gm) * k_in + gk_base;
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        smem_a[row_local][col_local + i] = src_a[i];
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        const int gk = gk_base + i;
                        smem_a[row_local][col_local + i] =
                            (gm < m_e && gk < k_in)
                                ? x_e[static_cast<int64_t>(gm) * k_in + gk]
                                : static_cast<uint16_t>(0u);
                    }
                }

                // Load B tile [64, 32]
                const int gn = block_n + row_local;
                if (gn < n_out && gk_base + 16 <= k_in) {
                    const uint16_t* src_b = w_e + static_cast<int64_t>(gn) * k_in + gk_base;
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        smem_b[row_local][col_local + i] = src_b[i];
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        const int gk = gk_base + i;
                        smem_b[row_local][col_local + i] =
                            (gn < n_out && gk < k_in)
                                ? w_e[static_cast<int64_t>(gn) * k_in + gk]
                                : static_cast<uint16_t>(0u);
                    }
                }

                __syncthreads();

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
                            mma_bf16_m16n8k16_f32(
                                acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                                b_frag[ni][0], b_frag[ni][1]);
                        }
                    }
                }

                __syncthreads();
            }

            // Epilogue: optional bias + BF16 store.
            auto* y_bf16 = reinterpret_cast<__nv_bfloat16*>(y_e);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r0 = block_m + warp_m + mi * 16 + group_id;
                const int r1 = r0 + 8;
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int c0 = block_n + warp_n + ni * 8 + tid_in_grp * 2;
                    const int c1 = c0 + 1;
                    const float b0 = (b_e != nullptr && c0 < n_out) ? __bfloat162float(b_e[c0]) : 0.0f;
                    const float b1 = (b_e != nullptr && c1 < n_out) ? __bfloat162float(b_e[c1]) : 0.0f;
                    if (r0 < m_e) {
                        if (c0 < n_out) {
                            y_bf16[static_cast<int64_t>(r0) * n_out + c0] =
                                __float2bfloat16_rn(acc[mi][ni][0] + b0);
                        }
                        if (c1 < n_out) {
                            y_bf16[static_cast<int64_t>(r0) * n_out + c1] =
                                __float2bfloat16_rn(acc[mi][ni][1] + b1);
                        }
                    }
                    if (r1 < m_e) {
                        if (c0 < n_out) {
                            y_bf16[static_cast<int64_t>(r1) * n_out + c0] =
                                __float2bfloat16_rn(acc[mi][ni][2] + b0);
                        }
                        if (c1 < n_out) {
                            y_bf16[static_cast<int64_t>(r1) * n_out + c1] =
                                __float2bfloat16_rn(acc[mi][ni][3] + b1);
                        }
                    }
                }
            }

            my_tile += tile_step;
        }

        running_tile += expert_tiles;
    }
}

}  // namespace
}  // namespace strassen_moe

extern "C" {

STRASSEN_EXPORT int strassen_moe_route_topk_f32(
    const float* logits,
    int32_t* topk_indices,
    float* topk_weights,
    int32_t* expert_counts,
    int num_tokens,
    int num_experts,
    int top_k,
    cudaStream_t stream) {
    if (num_tokens < 0 || num_experts <= 0 || top_k <= 0 || top_k > num_experts ||
        top_k > strassen_moe::kMaxTopK) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (expert_counts == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const cudaError_t zerr = cudaMemsetAsync(
        expert_counts, 0, static_cast<size_t>(num_experts) * sizeof(int32_t), stream);
    if (zerr != cudaSuccess) {
        return static_cast<int>(zerr);
    }
    if (num_tokens == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (logits == nullptr || topk_indices == nullptr || topk_weights == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const unsigned int blocks = static_cast<unsigned int>((num_tokens + 3) / 4);
    strassen_moe::moe_route_topk_f32_kernel<<<blocks, 128, 0, stream>>>(
        logits, topk_indices, topk_weights, expert_counts, num_tokens, num_experts, top_k);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_moe_permute_indices_i32(
    const int32_t* topk_indices,
    const float* topk_weights,
    const int32_t* expert_counts,
    int32_t* expert_offsets,
    int32_t* sorted_token_indices,
    float* sorted_weights,
    int32_t* inv_pos,
    int num_tokens,
    int num_experts,
    int top_k,
    cudaStream_t stream) {
    if (num_tokens < 0 || num_experts <= 0 || top_k <= 0 || top_k > num_experts ||
        expert_counts == nullptr || expert_offsets == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    strassen_moe::moe_expert_offsets_kernel<<<1, 1, 0, stream>>>(
        expert_counts, expert_offsets, num_experts);
    const cudaError_t oerr = cudaGetLastError();
    if (oerr != cudaSuccess) {
        return static_cast<int>(oerr);
    }
    const int64_t total_64 = static_cast<int64_t>(num_tokens) * top_k;
    if (total_64 == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (total_64 > INT32_MAX || topk_indices == nullptr || topk_weights == nullptr ||
        sorted_token_indices == nullptr || sorted_weights == nullptr || inv_pos == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    strassen_moe::moe_stable_permute_kernel<<<static_cast<unsigned int>(num_experts), 128, 0, stream>>>(
        topk_indices,
        topk_weights,
        expert_offsets,
        sorted_token_indices,
        sorted_weights,
        inv_pos,
        static_cast<int>(total_64),
        top_k);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_moe_grouped_gemm_bf16(
    const void* x_sorted,
    const void* weights_stacked,
    const void* const* weight_ptrs,
    const void* biases_stacked,
    const void* const* bias_ptrs,
    const int32_t* expert_offsets,
    void* y_sorted,
    int num_experts,
    int total_tokens,
    int n_out,
    int k_in,
    cudaStream_t stream) {
    if (num_experts <= 0 || total_tokens < 0 || n_out < 0 || k_in < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (total_tokens == 0 || n_out == 0 || k_in == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (x_sorted == nullptr || y_sorted == nullptr || expert_offsets == nullptr ||
        (weights_stacked == nullptr && weight_ptrs == nullptr)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int tiles_n = (n_out + strassen_moe::kBn - 1) / strassen_moe::kBn;
    const int64_t max_tiles_m =
        (static_cast<int64_t>(total_tokens) + static_cast<int64_t>(num_experts) * (strassen_moe::kBm - 1))
        / strassen_moe::kBm;
    int64_t grid_ctas = max_tiles_m * tiles_n;
    if (grid_ctas < 1) {
        grid_ctas = 1;
    } else if (grid_ctas > 1024) {
        grid_ctas = 1024;
    }
    strassen_moe::moe_grouped_gemm_bf16_kernel<<<static_cast<unsigned int>(grid_ctas), 128, 0, stream>>>(
        static_cast<const uint16_t*>(x_sorted),
        static_cast<const uint16_t*>(weights_stacked),
        weight_ptrs,
        static_cast<const uint16_t*>(biases_stacked),
        bias_ptrs,
        expert_offsets,
        static_cast<uint16_t*>(y_sorted),
        num_experts,
        n_out,
        k_in);
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
