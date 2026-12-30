// SPDX-License-Identifier: Apache-2.0
// GPU-native Mixture-of-Experts (MoE) routing, deterministic radix-style permutation, and
// high-throughput 3-stage `cp.async` + `ldmatrix` + XOR-swizzled persistent Tensor Core
// (`mma.sync.aligned.m16n8k16`) Grouped GEMM kernels (cr-372).
//
// Zero host synchronization, zero raw CUDA allocations, zero register spills across
// `sm_86`/`sm_89`/`sm_90`/`sm_100a`/`sm_120a`, 100% CUDA Graph capturable:
// 1. `moe_topk_softmax`: exact FP32 softmax + deterministic lowest-index tie-broken
//    top-K selection + `max(sum, 1e-8)` renormalization + per-expert count histogram
//    (shared-memory top-K scratch -> 0 bytes local memory / 0 spills).
// 2. `moe_permute`: single-block exclusive prefix sum (`expert_offsets[E+1]`)
//    + deterministic stable token-order permutation (`sorted_token_indices`, `sorted_weights`,
//    `inv_pos`) with zero global atomics.
// 3. `moe_grouped_gemm`: dual-tile (`128x128x32` high-throughput & `64x64x32`
//    low-latency) 3-stage `cp.async` + XOR-swizzled SMEM (zero bank conflicts) + `ldmatrix.x4`
//    + 2D M-grouped L2 tile swizzling + vectorized `bf16x2` epilogue persistent Grouped GEMM
//    reading `expert_offsets[0..E+1]` directly from device memory (supports contiguous stacked
//    `[E, N, K]` weights and device pointer arrays `[E]`, exact ragged M/N/K fallback).
// 4. `moe_grouped_gemm_swiglu`: fused `gate_and_up_proj` + exact IEEE FP32 SwiGLU
//    epilogue (`up * silu(gate)` for Hunyuan Image 3 `gate_first=0`, or `silu(gate) * up` for
//    `gate_first=1`) sharing each `A` tile load across both halves and eliminating the
//    `[total_tokens, 2 * inter_dim]` HBM round-trip and separate `silu_mul` kernel launch.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>

#include "export.h"
#include "kernel_table.hpp"
#include "../ptx/mma_sm80.hpp"

namespace strassen_moe {
namespace {

constexpr int kMaxTopK = 16;

inline int resolve_sm_count() {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        return 64;
    }
    static std::atomic<int> cached_sms[64] = {};
    const int idx = device & 63;
    int sms = cached_sms[idx].load(std::memory_order_relaxed);
    if (sms <= 0) {
        int attr = 0;
        if (cudaDeviceGetAttribute(&attr, cudaDevAttrMultiProcessorCount, device) == cudaSuccess &&
            attr > 0) {
            sms = attr;
            cached_sms[idx].store(sms, std::memory_order_relaxed);
        } else {
            sms = 64;
        }
    }
    return sms;
}

// ============================================================================
// 1. GPU-Native FP32 Top-K MoE Router (1 warp per token, zero local-mem spills)
// ============================================================================

__global__ __launch_bounds__(128, 2) void moe_topk_softmax_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ topk_indices,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ expert_counts,
    int num_tokens,
    int num_experts,
    int top_k) {
    // Store per-warp top-K selections in shared memory instead of dynamically-indexed local arrays
    // so ptxas emits 0 bytes of local memory / register spills across every target SM.
    __shared__ int smem_chosen_idx[4][kMaxTopK];
    __shared__ float smem_chosen_prob[4][kMaxTopK];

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
    float top_sum = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
        float best_val = -INFINITY;
        int best_idx = num_experts;

        for (int e = lane; e < num_experts; e += 32) {
            bool already = false;
            for (int prev = 0; prev < slot; ++prev) {
                if (smem_chosen_idx[warp_in_block][prev] == e) {
                    already = true;
                    break;
                }
            }
            if (already) {
                continue;
            }
            const float v = row[e];
            const float raw_p =
                (finite_max && isfinite(v)) ? (expf(v - local_max) * inv_sum) : 0.0f;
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

        if (lane == 0) {
            smem_chosen_idx[warp_in_block][slot] = best_idx;
            smem_chosen_prob[warp_in_block][slot] = best_val;
        }
        __syncwarp(0xFFFFFFFFu);
        top_sum += best_val;
    }

    if (lane == 0) {
        const float denom = fmaxf(top_sum, 1e-8f);
        const int64_t out_base = static_cast<int64_t>(tok) * top_k;
        for (int slot = 0; slot < top_k; ++slot) {
            const int e = smem_chosen_idx[warp_in_block][slot];
            topk_indices[out_base + slot] = static_cast<int32_t>(e);
            topk_weights[out_base + slot] = smem_chosen_prob[warp_in_block][slot] / denom;
            if (e >= 0 && e < num_experts) {
                atomicAdd(&expert_counts[e], 1);
            }
        }
    }
}

// ============================================================================
// 1b. GPU-Native FP32 Sigmoid + Bias Top-K MoE Router (MAGI-2 / DiT MoE, 0 spills)
//     scores = sigmoid(logits), select top_k by (scores + expert_bias) with
//     lowest-index tie-break, weights = (scores[idx] / (sum + 1e-20)) * route_scale.
// ============================================================================

__device__ __forceinline__ float moe_exact_sigmoid_f32(float v) {
    if (!isfinite(v)) {
        return 0.0f;
    }
    if (v >= 0.0f) {
        return __fdiv_rn(1.0f, 1.0f + expf(-v));
    }
    const float ex = expf(v);
    return __fdiv_rn(ex, 1.0f + ex);
}

__global__ __launch_bounds__(128, 2) void moe_topk_sigmoid_biased_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ expert_bias_opt,
    int32_t* __restrict__ topk_indices,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ expert_counts_opt,
    int num_tokens,
    int num_experts,
    int top_k,
    float route_scale) {
    __shared__ int smem_chosen_idx[4][kMaxTopK];
    __shared__ float smem_chosen_score[4][kMaxTopK];

    const int warp_in_block = static_cast<int>(threadIdx.x >> 5u);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int tok = static_cast<int>(blockIdx.x) * 4 + warp_in_block;
    if (tok >= num_tokens) {
        return;
    }

    const float* row = logits + static_cast<int64_t>(tok) * num_experts;

    float top_sum = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
        float best_sel = -INFINITY;
        float best_score = 0.0f;
        int best_idx = num_experts;

        for (int e = lane; e < num_experts; e += 32) {
            bool already = false;
            for (int prev = 0; prev < slot; ++prev) {
                if (smem_chosen_idx[warp_in_block][prev] == e) {
                    already = true;
                    break;
                }
            }
            if (already) {
                continue;
            }
            const float score = moe_exact_sigmoid_f32(row[e]);
            const float raw_bias = (expert_bias_opt != nullptr) ? expert_bias_opt[e] : 0.0f;
            const float bias = isfinite(raw_bias) ? raw_bias : 0.0f;
            const float sel = score + bias;
            if (best_idx == num_experts || sel > best_sel || (sel == best_sel && e < best_idx)) {
                best_sel = sel;
                best_score = score;
                best_idx = e;
            }
        }

#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other_sel = __shfl_xor_sync(0xFFFFFFFFu, best_sel, offset);
            const float other_score = __shfl_xor_sync(0xFFFFFFFFu, best_score, offset);
            const int other_idx = __shfl_xor_sync(0xFFFFFFFFu, best_idx, offset);
            if (other_idx != num_experts &&
                (best_idx == num_experts || other_sel > best_sel ||
                 (other_sel == best_sel && other_idx < best_idx))) {
                best_sel = other_sel;
                best_score = other_score;
                best_idx = other_idx;
            }
        }

        if (lane == 0) {
            smem_chosen_idx[warp_in_block][slot] = best_idx;
            smem_chosen_score[warp_in_block][slot] = best_score;
        }
        __syncwarp(0xFFFFFFFFu);
        top_sum += best_score;
    }

    if (lane == 0) {
        const float denom = top_sum + 1e-20f;
        const int64_t out_base = static_cast<int64_t>(tok) * top_k;
        for (int slot = 0; slot < top_k; ++slot) {
            const int e = smem_chosen_idx[warp_in_block][slot];
            topk_indices[out_base + slot] = static_cast<int32_t>(e);
            topk_weights[out_base + slot] =
                __fdiv_rn(smem_chosen_score[warp_in_block][slot], denom) * route_scale;
            if (expert_counts_opt != nullptr && e >= 0 && e < num_experts) {
                atomicAdd(&expert_counts_opt[e], 1);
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
__global__ __launch_bounds__(128, 2) void moe_permute_kernel(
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
        const int chunk_matches =
            warp_counts[0] + warp_counts[1] + warp_counts[2] + warp_counts[3];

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
// 3. PTX Tensor Core / Async Copy / Bank-Conflict-Free Swizzle Primitives
// ============================================================================

constexpr int kBk = 32;
constexpr int kChunksPerRow = kBk / 8;  // 4 x uint4 (16 B = 8 BF16) = 64 B per row
constexpr int kStages = 3;

__device__ __forceinline__ uint32_t smem_u32addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

// Bank-conflict-free XOR swizzle for 64-byte rows (4 x 16-byte chunks):
// Every 8 consecutive rows map to 8 distinct 4-bank groups (all 32 banks hit exactly once on
// both `cp.async` stores and `ldmatrix.m8n8.x4` loads).
__device__ __forceinline__ int swizzle_chunk(int row, int chk) {
    return chk ^ ((row >> 1) & 3);
}

__device__ __forceinline__ void cp_async_cg_16(
    uint32_t smem_addr,
    const void* gmem_ptr,
    int src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    strassen::ptx::cp_async_cg_16_pred(smem_addr, gmem_ptr, src_bytes);
#else
    (void)smem_addr;
    (void)gmem_ptr;
    (void)src_bytes;
#endif
}

__device__ __forceinline__ void cp_async_commit_group() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    strassen::ptx::cp_async_commit_group();
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    strassen::ptx::cp_async_wait_group<N>();
#endif
}

__device__ __forceinline__ void cp_async_wait_all() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    strassen::ptx::cp_async_wait_all();
#endif
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0,
    uint32_t& r1,
    uint32_t& r2,
    uint32_t& r3,
    uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    strassen::ptx::ldmatrix_m8n8_x4(r0, r1, r2, r3, smem_addr);
#else
    r0 = r1 = r2 = r3 = 0u;
    (void)smem_addr;
#endif
}

__device__ __forceinline__ void mma_bf16_m16n8k16_f32(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    strassen::ptx::mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
#else
    (void)d0;
    (void)d1;
    (void)d2;
    (void)d3;
    (void)a0;
    (void)a1;
    (void)a2;
    (void)a3;
    (void)b0;
    (void)b1;
#endif
}

__device__ __forceinline__ uint32_t load_u16_bounded(
    const uint16_t* __restrict__ row_ptr,
    int gk,
    int k_in) {
    return (gk < k_in) ? static_cast<uint32_t>(row_ptr[gk]) : 0u;
}

__device__ __forceinline__ float swiglu_exact_f32(float v0, float v1, int gate_first) {
    const float g = gate_first ? v0 : v1;
    const float u = gate_first ? v1 : v0;
    return (g / (1.0f + expf(-g))) * u;
}

// Cooperative tile loader (`Rows x 32` BF16 -> `Rows x 4` swizzled `uint4` in SMEM).
// Fast path (`vec16 == true`, i.e., 16B aligned base and `k_in % 8 == 0`): 128-bit `cp.async.cg`
// with hardware zero-fill (`src_bytes = 0`) on out-of-bounds rows / K-tails.
// Ragged fallback (`vec16 == false`): exact zero-padded scalar packing into identical swizzled SMEM.
template <int Rows, int Threads>
__device__ __forceinline__ void load_tile_to_smem(
    uint4* __restrict__ smem_stage,
    const uint16_t* __restrict__ gmem_base,
    int row_offset,
    int row_limit,
    int k0,
    int k_in,
    bool vec16,
    int tid) {
    constexpr int kTotalChunks = Rows * kChunksPerRow;
    static_assert(kTotalChunks % Threads == 0, "tile chunks must divide thread count");
    constexpr int kIters = kTotalChunks / Threads;

    if (vec16) {
#pragma unroll
        for (int it = 0; it < kIters; ++it) {
            const int idx = tid + it * Threads;
            const int r = idx >> 2;
            const int chk = idx & 3;
            const int gr = row_offset + r;
            const int gk = k0 + (chk << 3);
            const bool valid = (gr < row_limit) && (gk < k_in);
            const void* safe_src = valid
                ? static_cast<const void*>(gmem_base + static_cast<int64_t>(gr) * k_in + gk)
                : static_cast<const void*>(gmem_base);
            uint4* dst = &smem_stage[r * kChunksPerRow + swizzle_chunk(r, chk)];
            cp_async_cg_16(smem_u32addr(dst), safe_src, valid ? 16 : 0);
        }
    } else {
#pragma unroll
        for (int it = 0; it < kIters; ++it) {
            const int idx = tid + it * Threads;
            const int r = idx >> 2;
            const int chk = idx & 3;
            const int gr = row_offset + r;
            const int gk_base = k0 + (chk << 3);
            uint4* dst = &smem_stage[r * kChunksPerRow + swizzle_chunk(r, chk)];
            if (gr < row_limit) {
                const uint16_t* row_ptr = gmem_base + static_cast<int64_t>(gr) * k_in;
                uint4 packed;
                packed.x = load_u16_bounded(row_ptr, gk_base + 0, k_in)
                         | (load_u16_bounded(row_ptr, gk_base + 1, k_in) << 16u);
                packed.y = load_u16_bounded(row_ptr, gk_base + 2, k_in)
                         | (load_u16_bounded(row_ptr, gk_base + 3, k_in) << 16u);
                packed.z = load_u16_bounded(row_ptr, gk_base + 4, k_in)
                         | (load_u16_bounded(row_ptr, gk_base + 5, k_in) << 16u);
                packed.w = load_u16_bounded(row_ptr, gk_base + 6, k_in)
                         | (load_u16_bounded(row_ptr, gk_base + 7, k_in) << 16u);
                *dst = packed;
            } else {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
}

// 2D M-grouped tile swizzle within an expert for L2 weight reuse across CTAs.
__device__ __forceinline__ void decode_swizzled_tile(
    int64_t local_tile,
    int tiles_m,
    int tiles_n,
    int& tm,
    int& tn) {
    constexpr int kGroupM = 4;
    const int64_t tiles_per_group = static_cast<int64_t>(kGroupM) * tiles_n;
    const int group_idx = static_cast<int>(local_tile / tiles_per_group);
    const int first_tm = group_idx * kGroupM;
    const int group_m = (tiles_m - first_tm < kGroupM) ? (tiles_m - first_tm) : kGroupM;
    const int in_group = static_cast<int>(local_tile - static_cast<int64_t>(group_idx) * tiles_per_group);
    tm = first_tm + (in_group % group_m);
    tn = in_group / group_m;
}

// ============================================================================
// 4. Upgraded Persistent 3-Stage Async Tensor Core BF16 Grouped GEMM
//    - Config A: 128x128x32 (256 threads, 2x4 warps -> 64x32/warp, 48 KiB SMEM)
//    - Config B:  64x64x32  (128 threads, 2x2 warps -> 32x32/warp, 24 KiB SMEM)
// ============================================================================

template <int Bm, int Bn, int WarpsM, int WarpsN, int MinBlocks>
__global__ __launch_bounds__(WarpsM * WarpsN * 32, MinBlocks)
void moe_grouped_gemm_bf16_pipelined_kernel(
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
    constexpr int kThreads = WarpsM * WarpsN * 32;
    constexpr int kWarpTileM = Bm / WarpsM;
    constexpr int kWarpTileN = Bn / WarpsN;
    constexpr int kMmaM = kWarpTileM / 16;
    constexpr int kMmaN = kWarpTileN / 8;
    constexpr int kStageElemsA = Bm * kChunksPerRow;
    constexpr int kStageElemsB = Bn * kChunksPerRow;

    static_assert(kMmaN % 2 == 0, "kMmaN must be even for ldmatrix.x4 B loads");

    extern __shared__ uint4 smem_raw[];
    uint4* smem_a_base = smem_raw;
    uint4* smem_b_base = smem_raw + kStages * kStageElemsA;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (warp_id / WarpsN) * kWarpTileM;
    const int warp_n = (warp_id % WarpsN) * kWarpTileN;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int tiles_n = (n_out + Bn - 1) / Bn;
    const int num_k_tiles = (k_in + kBk - 1) / kBk;
    const int64_t w_expert_elems = static_cast<int64_t>(n_out) * k_in;
    const bool k_aligned8 = ((k_in & 7) == 0);
    const bool n_even = ((n_out & 1) == 0);

    int64_t my_tile = static_cast<int64_t>(blockIdx.x);
    const int64_t tile_step = static_cast<int64_t>(gridDim.x);
    int64_t running_tile = 0;

    for (int e = 0; e < num_experts; ++e) {
        const int row_start = __ldg(&expert_offsets[e]);
        const int row_end = __ldg(&expert_offsets[e + 1]);
        const int m_e = row_end - row_start;
        if (m_e <= 0) {
            continue;
        }
        const int tiles_m = (m_e + Bm - 1) / Bm;
        const int64_t expert_tiles = static_cast<int64_t>(tiles_m) * tiles_n;
        if (my_tile >= running_tile + expert_tiles) {
            running_tile += expert_tiles;
            continue;
        }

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

        const bool vec16_a = k_aligned8 && ((reinterpret_cast<uintptr_t>(x_e) & 15u) == 0u);
        const bool vec16_b = k_aligned8 && ((reinterpret_cast<uintptr_t>(w_e) & 15u) == 0u);
        const bool vec2_y = n_even && ((reinterpret_cast<uintptr_t>(y_e) & 3u) == 0u);

        while (my_tile < running_tile + expert_tiles) {
            int tm = 0;
            int tn = 0;
            decode_swizzled_tile(my_tile - running_tile, tiles_m, tiles_n, tm, tn);
            const int block_m = tm * Bm;
            const int block_n = tn * Bn;

            float acc[kMmaM][kMmaN][4];
#pragma unroll
            for (int mi = 0; mi < kMmaM; ++mi) {
#pragma unroll
                for (int ni = 0; ni < kMmaN; ++ni) {
                    acc[mi][ni][0] = 0.0f;
                    acc[mi][ni][1] = 0.0f;
                    acc[mi][ni][2] = 0.0f;
                    acc[mi][ni][3] = 0.0f;
                }
            }

            // Prologue: prime stages 0 .. kStages-2 (always commit kStages-1 groups).
#pragma unroll
            for (int s = 0; s < kStages - 1; ++s) {
                if (s < num_k_tiles) {
                    load_tile_to_smem<Bm, kThreads>(
                        smem_a_base + s * kStageElemsA, x_e, block_m, m_e, s * kBk, k_in, vec16_a, tid);
                    load_tile_to_smem<Bn, kThreads>(
                        smem_b_base + s * kStageElemsB, w_e, block_n, n_out, s * kBk, k_in, vec16_b, tid);
                }
                cp_async_commit_group();
            }

            // Mainloop: single `__syncthreads()` per K-tile; prefetch overlaps MMA compute.
            for (int kt = 0; kt < num_k_tiles; ++kt) {
                const int read_stage = kt % kStages;
                const int write_stage = (kt + kStages - 1) % kStages;
                const int prefetch_kt = kt + kStages - 1;

                cp_async_wait_group<kStages - 2>();
                __syncthreads();

                if (prefetch_kt < num_k_tiles) {
                    load_tile_to_smem<Bm, kThreads>(
                        smem_a_base + write_stage * kStageElemsA,
                        x_e,
                        block_m,
                        m_e,
                        prefetch_kt * kBk,
                        k_in,
                        vec16_a,
                        tid);
                    load_tile_to_smem<Bn, kThreads>(
                        smem_b_base + write_stage * kStageElemsB,
                        w_e,
                        block_n,
                        n_out,
                        prefetch_kt * kBk,
                        k_in,
                        vec16_b,
                        tid);
                }
                cp_async_commit_group();

                const uint4* stage_a = smem_a_base + read_stage * kStageElemsA;
                const uint4* stage_b = smem_b_base + read_stage * kStageElemsB;

#pragma unroll
                for (int ks = 0; ks < kBk; ks += 16) {
                    const int k_chk_base = ks >> 3;

                    // Load B fragments (2 N-tiles per `ldmatrix.x4` = 16x16 BF16).
                    uint32_t b_frag[kMmaN][2];
#pragma unroll
                    for (int ni2 = 0; ni2 < kMmaN / 2; ++ni2) {
                        const int b_row = warp_n + ni2 * 16 + ((lane >> 4) & 1) * 8 + (lane & 7);
                        const int b_chk = k_chk_base + ((lane >> 3) & 1);
                        const uint32_t b_addr = smem_u32addr(
                            &stage_b[b_row * kChunksPerRow + swizzle_chunk(b_row, b_chk)]);
                        ldmatrix_x4(
                            b_frag[2 * ni2][0],
                            b_frag[2 * ni2][1],
                            b_frag[2 * ni2 + 1][0],
                            b_frag[2 * ni2 + 1][1],
                            b_addr);
                    }

                    // Stream A one 16x16 fragment at a time (keeps live fragment regs minimal).
#pragma unroll
                    for (int mi = 0; mi < kMmaM; ++mi) {
                        const int a_row = warp_m + mi * 16 + (lane & 15);
                        const int a_chk = k_chk_base + ((lane >> 4) & 1);
                        const uint32_t a_addr = smem_u32addr(
                            &stage_a[a_row * kChunksPerRow + swizzle_chunk(a_row, a_chk)]);
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_x4(a0, a1, a2, a3, a_addr);
#pragma unroll
                        for (int ni = 0; ni < kMmaN; ++ni) {
                            mma_bf16_m16n8k16_f32(
                                acc[mi][ni][0],
                                acc[mi][ni][1],
                                acc[mi][ni][2],
                                acc[mi][ni][3],
                                a0,
                                a1,
                                a2,
                                a3,
                                b_frag[ni][0],
                                b_frag[ni][1]);
                        }
                    }
                }
            }

            // Drain any remaining empty/in-flight groups before next persistent tile reuses SMEM.
            cp_async_wait_all();
            __syncthreads();

            // Epilogue: optional bias + vectorized `bf16x2` store (scalar fallback for odd N).
            auto* y_bf16 = reinterpret_cast<__nv_bfloat16*>(y_e);
#pragma unroll
            for (int ni = 0; ni < kMmaN; ++ni) {
                const int c0 = block_n + warp_n + ni * 8 + tid_in_grp * 2;
                const int c1 = c0 + 1;
                const float b0 = (b_e != nullptr && c0 < n_out) ? __bfloat162float(b_e[c0]) : 0.0f;
                const float b1 = (b_e != nullptr && c1 < n_out) ? __bfloat162float(b_e[c1]) : 0.0f;

                if (vec2_y && c1 < n_out) {
#pragma unroll
                    for (int mi = 0; mi < kMmaM; ++mi) {
                        const int r0 = block_m + warp_m + mi * 16 + group_id;
                        const int r1 = r0 + 8;
                        if (r0 < m_e) {
                            *reinterpret_cast<__nv_bfloat162*>(
                                y_bf16 + static_cast<int64_t>(r0) * n_out + c0) =
                                __floats2bfloat162_rn(acc[mi][ni][0] + b0, acc[mi][ni][1] + b1);
                        }
                        if (r1 < m_e) {
                            *reinterpret_cast<__nv_bfloat162*>(
                                y_bf16 + static_cast<int64_t>(r1) * n_out + c0) =
                                __floats2bfloat162_rn(acc[mi][ni][2] + b0, acc[mi][ni][3] + b1);
                        }
                    }
                } else {
#pragma unroll
                    for (int mi = 0; mi < kMmaM; ++mi) {
                        const int r0 = block_m + warp_m + mi * 16 + group_id;
                        const int r1 = r0 + 8;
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
            }

            my_tile += tile_step;
        }

        running_tile += expert_tiles;
    }
}

// ============================================================================
// 5. Fused SwiGLU Grouped GEMM (`gate_and_up_proj` + exact IEEE FP32 SwiGLU)
//    Tile 64x64x32 (128 threads, 2x2 warps), sharing each A load across BOTH
//    halves (`[0..inter_dim)` and `[inter_dim..2*inter_dim)`), 36 KiB SMEM, 0 spills.
// ============================================================================

__global__ __launch_bounds__(128, 1) void moe_grouped_gemm_swiglu_kernel(
    const uint16_t* __restrict__ x_sorted,
    const uint16_t* __restrict__ weights_stacked,
    const void* const* __restrict__ weight_ptrs,
    const uint16_t* __restrict__ biases_stacked,
    const void* const* __restrict__ bias_ptrs,
    const int32_t* __restrict__ expert_offsets,
    uint16_t* __restrict__ y_sorted,
    int num_experts,
    int inter_dim,
    int k_in,
    int gate_first) {
    constexpr int kBm = 64;
    constexpr int kBn = 64;
    constexpr int kThreads = 128;
    constexpr int kStageElemsA = kBm * kChunksPerRow;
    constexpr int kStageElemsB = kBn * kChunksPerRow;

    extern __shared__ uint4 smem_raw[];
    uint4* smem_a_base = smem_raw;
    uint4* smem_b0_base = smem_a_base + kStages * kStageElemsA;
    uint4* smem_b1_base = smem_b0_base + kStages * kStageElemsB;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (warp_id >> 1) * 32;
    const int warp_n = (warp_id & 1) * 32;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int tiles_n = (inter_dim + kBn - 1) / kBn;
    const int num_k_tiles = (k_in + kBk - 1) / kBk;
    const int64_t half_w_elems = static_cast<int64_t>(inter_dim) * k_in;
    const int64_t full_w_elems = half_w_elems * 2;
    const bool k_aligned8 = ((k_in & 7) == 0);
    const bool inter_even = ((inter_dim & 1) == 0);

    int64_t my_tile = static_cast<int64_t>(blockIdx.x);
    const int64_t tile_step = static_cast<int64_t>(gridDim.x);
    int64_t running_tile = 0;

    for (int e = 0; e < num_experts; ++e) {
        const int row_start = __ldg(&expert_offsets[e]);
        const int row_end = __ldg(&expert_offsets[e + 1]);
        const int m_e = row_end - row_start;
        if (m_e <= 0) {
            continue;
        }
        const int tiles_m = (m_e + kBm - 1) / kBm;
        const int64_t expert_tiles = static_cast<int64_t>(tiles_m) * tiles_n;
        if (my_tile >= running_tile + expert_tiles) {
            running_tile += expert_tiles;
            continue;
        }

        const uint16_t* x_e = x_sorted + static_cast<int64_t>(row_start) * k_in;
        uint16_t* y_e = y_sorted + static_cast<int64_t>(row_start) * inter_dim;
        const uint16_t* w0_e = (weight_ptrs != nullptr)
            ? static_cast<const uint16_t*>(weight_ptrs[e])
            : (weights_stacked + static_cast<int64_t>(e) * full_w_elems);
        const uint16_t* w1_e = w0_e + half_w_elems;

        const __nv_bfloat16* b0_e = nullptr;
        const __nv_bfloat16* b1_e = nullptr;
        if (bias_ptrs != nullptr) {
            b0_e = static_cast<const __nv_bfloat16*>(bias_ptrs[e]);
            if (b0_e != nullptr) {
                b1_e = b0_e + inter_dim;
            }
        } else if (biases_stacked != nullptr) {
            b0_e = reinterpret_cast<const __nv_bfloat16*>(
                biases_stacked + static_cast<int64_t>(e) * (2 * inter_dim));
            b1_e = b0_e + inter_dim;
        }

        const bool vec16_a = k_aligned8 && ((reinterpret_cast<uintptr_t>(x_e) & 15u) == 0u);
        const bool vec16_b = k_aligned8 && ((reinterpret_cast<uintptr_t>(w0_e) & 15u) == 0u);
        const bool vec2_y = inter_even && ((reinterpret_cast<uintptr_t>(y_e) & 3u) == 0u);

        while (my_tile < running_tile + expert_tiles) {
            int tm = 0;
            int tn = 0;
            decode_swizzled_tile(my_tile - running_tile, tiles_m, tiles_n, tm, tn);
            const int block_m = tm * kBm;
            const int block_n = tn * kBn;

            float acc0[2][4][4];
            float acc1[2][4][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    acc0[mi][ni][0] = 0.0f;
                    acc0[mi][ni][1] = 0.0f;
                    acc0[mi][ni][2] = 0.0f;
                    acc0[mi][ni][3] = 0.0f;
                    acc1[mi][ni][0] = 0.0f;
                    acc1[mi][ni][1] = 0.0f;
                    acc1[mi][ni][2] = 0.0f;
                    acc1[mi][ni][3] = 0.0f;
                }
            }

#pragma unroll
            for (int s = 0; s < kStages - 1; ++s) {
                if (s < num_k_tiles) {
                    load_tile_to_smem<kBm, kThreads>(
                        smem_a_base + s * kStageElemsA, x_e, block_m, m_e, s * kBk, k_in, vec16_a, tid);
                    load_tile_to_smem<kBn, kThreads>(
                        smem_b0_base + s * kStageElemsB, w0_e, block_n, inter_dim, s * kBk, k_in, vec16_b, tid);
                    load_tile_to_smem<kBn, kThreads>(
                        smem_b1_base + s * kStageElemsB, w1_e, block_n, inter_dim, s * kBk, k_in, vec16_b, tid);
                }
                cp_async_commit_group();
            }

            for (int kt = 0; kt < num_k_tiles; ++kt) {
                const int read_stage = kt % kStages;
                const int write_stage = (kt + kStages - 1) % kStages;
                const int prefetch_kt = kt + kStages - 1;

                cp_async_wait_group<kStages - 2>();
                __syncthreads();

                if (prefetch_kt < num_k_tiles) {
                    load_tile_to_smem<kBm, kThreads>(
                        smem_a_base + write_stage * kStageElemsA,
                        x_e,
                        block_m,
                        m_e,
                        prefetch_kt * kBk,
                        k_in,
                        vec16_a,
                        tid);
                    load_tile_to_smem<kBn, kThreads>(
                        smem_b0_base + write_stage * kStageElemsB,
                        w0_e,
                        block_n,
                        inter_dim,
                        prefetch_kt * kBk,
                        k_in,
                        vec16_b,
                        tid);
                    load_tile_to_smem<kBn, kThreads>(
                        smem_b1_base + write_stage * kStageElemsB,
                        w1_e,
                        block_n,
                        inter_dim,
                        prefetch_kt * kBk,
                        k_in,
                        vec16_b,
                        tid);
                }
                cp_async_commit_group();

                const uint4* stage_a = smem_a_base + read_stage * kStageElemsA;
                const uint4* stage_b0 = smem_b0_base + read_stage * kStageElemsB;
                const uint4* stage_b1 = smem_b1_base + read_stage * kStageElemsB;

#pragma unroll
                for (int ks = 0; ks < kBk; ks += 16) {
                    const int k_chk_base = ks >> 3;

                    uint32_t a_frag[2][4];
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        const int a_row = warp_m + mi * 16 + (lane & 15);
                        const int a_chk = k_chk_base + ((lane >> 4) & 1);
                        const uint32_t a_addr = smem_u32addr(
                            &stage_a[a_row * kChunksPerRow + swizzle_chunk(a_row, a_chk)]);
                        ldmatrix_x4(
                            a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], a_addr);
                    }

                    // Half 0 (rows [0..inter_dim))
                    uint32_t b_frag[4][2];
#pragma unroll
                    for (int ni2 = 0; ni2 < 2; ++ni2) {
                        const int b_row = warp_n + ni2 * 16 + ((lane >> 4) & 1) * 8 + (lane & 7);
                        const int b_chk = k_chk_base + ((lane >> 3) & 1);
                        const uint32_t b_addr = smem_u32addr(
                            &stage_b0[b_row * kChunksPerRow + swizzle_chunk(b_row, b_chk)]);
                        ldmatrix_x4(
                            b_frag[2 * ni2][0],
                            b_frag[2 * ni2][1],
                            b_frag[2 * ni2 + 1][0],
                            b_frag[2 * ni2 + 1][1],
                            b_addr);
                    }
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                        for (int ni = 0; ni < 4; ++ni) {
                            mma_bf16_m16n8k16_f32(
                                acc0[mi][ni][0],
                                acc0[mi][ni][1],
                                acc0[mi][ni][2],
                                acc0[mi][ni][3],
                                a_frag[mi][0],
                                a_frag[mi][1],
                                a_frag[mi][2],
                                a_frag[mi][3],
                                b_frag[ni][0],
                                b_frag[ni][1]);
                        }
                    }

                    // Half 1 (rows [inter_dim..2*inter_dim)), reusing `a_frag` in registers!
#pragma unroll
                    for (int ni2 = 0; ni2 < 2; ++ni2) {
                        const int b_row = warp_n + ni2 * 16 + ((lane >> 4) & 1) * 8 + (lane & 7);
                        const int b_chk = k_chk_base + ((lane >> 3) & 1);
                        const uint32_t b_addr = smem_u32addr(
                            &stage_b1[b_row * kChunksPerRow + swizzle_chunk(b_row, b_chk)]);
                        ldmatrix_x4(
                            b_frag[2 * ni2][0],
                            b_frag[2 * ni2][1],
                            b_frag[2 * ni2 + 1][0],
                            b_frag[2 * ni2 + 1][1],
                            b_addr);
                    }
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                        for (int ni = 0; ni < 4; ++ni) {
                            mma_bf16_m16n8k16_f32(
                                acc1[mi][ni][0],
                                acc1[mi][ni][1],
                                acc1[mi][ni][2],
                                acc1[mi][ni][3],
                                a_frag[mi][0],
                                a_frag[mi][1],
                                a_frag[mi][2],
                                a_frag[mi][3],
                                b_frag[ni][0],
                                b_frag[ni][1]);
                        }
                    }
                }
            }

            cp_async_wait_all();
            __syncthreads();

            // Fused exact IEEE FP32 SwiGLU epilogue + vectorized BF16 store.
            auto* y_bf16 = reinterpret_cast<__nv_bfloat16*>(y_e);
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int c0 = block_n + warp_n + ni * 8 + tid_in_grp * 2;
                const int c1 = c0 + 1;
                const float b0_c0 = (b0_e != nullptr && c0 < inter_dim) ? __bfloat162float(b0_e[c0]) : 0.0f;
                const float b0_c1 = (b0_e != nullptr && c1 < inter_dim) ? __bfloat162float(b0_e[c1]) : 0.0f;
                const float b1_c0 = (b1_e != nullptr && c0 < inter_dim) ? __bfloat162float(b1_e[c0]) : 0.0f;
                const float b1_c1 = (b1_e != nullptr && c1 < inter_dim) ? __bfloat162float(b1_e[c1]) : 0.0f;

                if (vec2_y && c1 < inter_dim) {
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        const int r0 = block_m + warp_m + mi * 16 + group_id;
                        const int r1 = r0 + 8;
                        if (r0 < m_e) {
                            const float o0 = swiglu_exact_f32(acc0[mi][ni][0] + b0_c0, acc1[mi][ni][0] + b1_c0, gate_first);
                            const float o1 = swiglu_exact_f32(acc0[mi][ni][1] + b0_c1, acc1[mi][ni][1] + b1_c1, gate_first);
                            *reinterpret_cast<__nv_bfloat162*>(
                                y_bf16 + static_cast<int64_t>(r0) * inter_dim + c0) =
                                __floats2bfloat162_rn(o0, o1);
                        }
                        if (r1 < m_e) {
                            const float o2 = swiglu_exact_f32(acc0[mi][ni][2] + b0_c0, acc1[mi][ni][2] + b1_c0, gate_first);
                            const float o3 = swiglu_exact_f32(acc0[mi][ni][3] + b0_c1, acc1[mi][ni][3] + b1_c1, gate_first);
                            *reinterpret_cast<__nv_bfloat162*>(
                                y_bf16 + static_cast<int64_t>(r1) * inter_dim + c0) =
                                __floats2bfloat162_rn(o2, o3);
                        }
                    }
                } else {
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        const int r0 = block_m + warp_m + mi * 16 + group_id;
                        const int r1 = r0 + 8;
                        if (r0 < m_e) {
                            if (c0 < inter_dim) {
                                y_bf16[static_cast<int64_t>(r0) * inter_dim + c0] =
                                    __float2bfloat16_rn(swiglu_exact_f32(acc0[mi][ni][0] + b0_c0, acc1[mi][ni][0] + b1_c0, gate_first));
                            }
                            if (c1 < inter_dim) {
                                y_bf16[static_cast<int64_t>(r0) * inter_dim + c1] =
                                    __float2bfloat16_rn(swiglu_exact_f32(acc0[mi][ni][1] + b0_c1, acc1[mi][ni][1] + b1_c1, gate_first));
                            }
                        }
                        if (r1 < m_e) {
                            if (c0 < inter_dim) {
                                y_bf16[static_cast<int64_t>(r1) * inter_dim + c0] =
                                    __float2bfloat16_rn(swiglu_exact_f32(acc0[mi][ni][2] + b0_c0, acc1[mi][ni][2] + b1_c0, gate_first));
                            }
                            if (c1 < inter_dim) {
                                y_bf16[static_cast<int64_t>(r1) * inter_dim + c1] =
                                    __float2bfloat16_rn(swiglu_exact_f32(acc0[mi][ni][3] + b0_c1, acc1[mi][ni][3] + b1_c1, gate_first));
                            }
                        }
                    }
                }
            }

            my_tile += tile_step;
        }

        running_tile += expert_tiles;
    }
}

constexpr int64_t kMaxBlocks1dMoe = 1048576;

inline unsigned int grid_1d_moe(int64_t total, int threads) {
    const int64_t blocks = (total + threads - 1) / threads;
    return static_cast<unsigned int>(blocks < kMaxBlocks1dMoe ? blocks : kMaxBlocks1dMoe);
}

__global__ __launch_bounds__(256) void moe_gather_bf16_vec8_kernel(
    const uint4* __restrict__ x,
    const int32_t* __restrict__ sorted_token_indices,
    uint4* __restrict__ x_sorted,
    int64_t total_tokens,
    int num_tokens,
    int cols8) {
    const int64_t total = total_tokens * static_cast<int64_t>(cols8);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int64_t out_row = idx / cols8;
        const int col8 = static_cast<int>(idx % cols8);
        const int src_tok = sorted_token_indices[out_row];
        if (src_tok >= 0 && src_tok < num_tokens) {
            x_sorted[idx] = x[static_cast<int64_t>(src_tok) * cols8 + col8];
        } else {
            x_sorted[idx] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

__global__ __launch_bounds__(256) void moe_gather_bf16_vec2_kernel(
    const uint32_t* __restrict__ x,
    const int32_t* __restrict__ sorted_token_indices,
    uint32_t* __restrict__ x_sorted,
    int64_t total_tokens,
    int num_tokens,
    int cols2) {
    const int64_t total = total_tokens * static_cast<int64_t>(cols2);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int64_t out_row = idx / cols2;
        const int col2 = static_cast<int>(idx % cols2);
        const int src_tok = sorted_token_indices[out_row];
        if (src_tok >= 0 && src_tok < num_tokens) {
            x_sorted[idx] = x[static_cast<int64_t>(src_tok) * cols2 + col2];
        } else {
            x_sorted[idx] = 0u;
        }
    }
}

__global__ __launch_bounds__(256) void moe_gather_bf16_scalar_kernel(
    const uint16_t* __restrict__ x,
    const int32_t* __restrict__ sorted_token_indices,
    uint16_t* __restrict__ x_sorted,
    int64_t total_tokens,
    int num_tokens,
    int cols) {
    const int64_t total = total_tokens * static_cast<int64_t>(cols);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int64_t out_row = idx / cols;
        const int col = static_cast<int>(idx % cols);
        const int src_tok = sorted_token_indices[out_row];
        if (src_tok >= 0 && src_tok < num_tokens) {
            x_sorted[idx] = x[static_cast<int64_t>(src_tok) * cols + col];
        } else {
            x_sorted[idx] = 0u;
        }
    }
}

__global__ void moe_combine_kernel(
    const __nv_bfloat16* __restrict__ expert_out,
    const int32_t* __restrict__ tok_pos,
    const float* __restrict__ tok_weight,
    __nv_bfloat16* __restrict__ out,
    int64_t num_tokens,
    int top_k,
    int cols) {
    const int64_t total = num_tokens * static_cast<int64_t>(cols);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int64_t tok = idx / cols;
        const int col = static_cast<int>(idx % cols);
        const int64_t base = tok * static_cast<int64_t>(top_k);
        float acc = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const int64_t pos = static_cast<int64_t>(tok_pos[base + k]);
            const float w = tok_weight[base + k];
            acc = fmaf(
                w, __bfloat162float(expert_out[pos * static_cast<int64_t>(cols) + col]), acc);
        }
        out[idx] = __float2bfloat16_rn(acc);
    }
}

__global__ void moe_combine_vec2_kernel(
    const __nv_bfloat162* __restrict__ expert_out,
    const int32_t* __restrict__ tok_pos,
    const float* __restrict__ tok_weight,
    __nv_bfloat162* __restrict__ out,
    int64_t num_tokens,
    int top_k,
    int cols2) {
    const int64_t total = num_tokens * static_cast<int64_t>(cols2);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int64_t tok = idx / cols2;
        const int col2 = static_cast<int>(idx % cols2);
        const int64_t base = tok * static_cast<int64_t>(top_k);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const int64_t pos = static_cast<int64_t>(tok_pos[base + k]);
            const float w = tok_weight[base + k];
            const __nv_bfloat162 v2 = expert_out[pos * static_cast<int64_t>(cols2) + col2];
            acc0 = fmaf(w, __low2float(v2), acc0);
            acc1 = fmaf(w, __high2float(v2), acc1);
        }
        out[idx] = __floats2bfloat162_rn(acc0, acc1);
    }
}

}  // namespace
}  // namespace strassen_moe

extern "C" {

STRASSEN_EXPORT int moe_topk_softmax(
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
    strassen_moe::moe_topk_softmax_kernel<<<blocks, 128, 0, stream>>>(
        logits, topk_indices, topk_weights, expert_counts, num_tokens, num_experts, top_k);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int moe_topk_sigmoid_biased(
    const float* logits,
    const float* expert_bias_opt,
    int32_t* topk_indices,
    float* topk_weights,
    int32_t* expert_counts_opt,
    int num_tokens,
    int num_experts,
    int top_k,
    float route_scale,
    cudaStream_t stream) {
    if (num_tokens < 0 || num_experts <= 0 || top_k <= 0 || top_k > num_experts ||
        top_k > strassen_moe::kMaxTopK) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (expert_counts_opt != nullptr) {
        const cudaError_t zerr = cudaMemsetAsync(
            expert_counts_opt, 0, static_cast<size_t>(num_experts) * sizeof(int32_t), stream);
        if (zerr != cudaSuccess) {
            return static_cast<int>(zerr);
        }
    }
    if (num_tokens == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (logits == nullptr || topk_indices == nullptr || topk_weights == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const unsigned int blocks = static_cast<unsigned int>((num_tokens + 3) / 4);
    strassen_moe::moe_topk_sigmoid_biased_kernel<<<blocks, 128, 0, stream>>>(
        logits,
        expert_bias_opt,
        topk_indices,
        topk_weights,
        expert_counts_opt,
        num_tokens,
        num_experts,
        top_k,
        route_scale);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int moe_permute(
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
    strassen_moe::moe_permute_kernel<<<static_cast<unsigned int>(num_experts), 128, 0, stream>>>(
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

STRASSEN_EXPORT int moe_grouped_gemm(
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

    const int sms = strassen_moe::resolve_sm_count();
    const int avg_m = total_tokens / num_experts;
    const bool use_large_tile = (avg_m >= 48) && (n_out >= 128);

    if (use_large_tile) {
        constexpr int kBm = 128;
        constexpr int kBn = 128;
        const int tiles_n = (n_out + kBn - 1) / kBn;
        const int64_t max_tiles_m =
            (static_cast<int64_t>(total_tokens) + static_cast<int64_t>(num_experts) * (kBm - 1)) /
            kBm;
        int64_t grid_ctas = max_tiles_m * tiles_n;
        const int64_t max_persistent = static_cast<int64_t>(sms) * 2;
        if (grid_ctas < 1) {
            grid_ctas = 1;
        } else if (grid_ctas > max_persistent) {
            grid_ctas = max_persistent;
        }
        constexpr size_t kSmemBytes =
            static_cast<size_t>(strassen_moe::kStages) * (kBm + kBn) *
            static_cast<size_t>(strassen_moe::kChunksPerRow) * sizeof(uint4);
        strassen_moe::moe_grouped_gemm_bf16_pipelined_kernel<128, 128, 2, 4, 1>
            <<<static_cast<unsigned int>(grid_ctas), 256, kSmemBytes, stream>>>(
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
    } else {
        constexpr int kBm = 64;
        constexpr int kBn = 64;
        const int tiles_n = (n_out + kBn - 1) / kBn;
        const int64_t max_tiles_m =
            (static_cast<int64_t>(total_tokens) + static_cast<int64_t>(num_experts) * (kBm - 1)) /
            kBm;
        int64_t grid_ctas = max_tiles_m * tiles_n;
        const int64_t max_persistent = static_cast<int64_t>(sms) * 4;
        if (grid_ctas < 1) {
            grid_ctas = 1;
        } else if (grid_ctas > max_persistent) {
            grid_ctas = max_persistent;
        }
        constexpr size_t kSmemBytes =
            static_cast<size_t>(strassen_moe::kStages) * (kBm + kBn) *
            static_cast<size_t>(strassen_moe::kChunksPerRow) * sizeof(uint4);
        strassen_moe::moe_grouped_gemm_bf16_pipelined_kernel<64, 64, 2, 2, 2>
            <<<static_cast<unsigned int>(grid_ctas), 128, kSmemBytes, stream>>>(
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
    }
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int moe_grouped_gemm_swiglu(
    const void* x_sorted,
    const void* weights_stacked,
    const void* const* weight_ptrs,
    const void* biases_stacked,
    const void* const* bias_ptrs,
    const int32_t* expert_offsets,
    void* y_sorted,
    int num_experts,
    int total_tokens,
    int inter_dim,
    int k_in,
    int gate_first,
    cudaStream_t stream) {
    if (num_experts <= 0 || total_tokens < 0 || inter_dim < 0 || k_in < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (total_tokens == 0 || inter_dim == 0 || k_in == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (x_sorted == nullptr || y_sorted == nullptr || expert_offsets == nullptr ||
        (weights_stacked == nullptr && weight_ptrs == nullptr)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    constexpr int kBm = 64;
    constexpr int kBn = 64;
    const int sms = strassen_moe::resolve_sm_count();
    const int tiles_n = (inter_dim + kBn - 1) / kBn;
    const int64_t max_tiles_m =
        (static_cast<int64_t>(total_tokens) + static_cast<int64_t>(num_experts) * (kBm - 1)) / kBm;
    int64_t grid_ctas = max_tiles_m * tiles_n;
    const int64_t max_persistent = static_cast<int64_t>(sms) * 2;
    if (grid_ctas < 1) {
        grid_ctas = 1;
    } else if (grid_ctas > max_persistent) {
        grid_ctas = max_persistent;
    }
    constexpr size_t kSmemBytes =
        static_cast<size_t>(strassen_moe::kStages) * (kBm + 2 * kBn) *
        static_cast<size_t>(strassen_moe::kChunksPerRow) * sizeof(uint4);
    strassen_moe::moe_grouped_gemm_swiglu_kernel
        <<<static_cast<unsigned int>(grid_ctas), 128, kSmemBytes, stream>>>(
            static_cast<const uint16_t*>(x_sorted),
            static_cast<const uint16_t*>(weights_stacked),
            weight_ptrs,
            static_cast<const uint16_t*>(biases_stacked),
            bias_ptrs,
            expert_offsets,
            static_cast<uint16_t*>(y_sorted),
            num_experts,
            inter_dim,
            k_in,
            gate_first);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int moe_gather_bf16(
    const void* x,
    const int32_t* sorted_token_indices,
    void* x_sorted,
    int64_t total_tokens,
    int num_tokens,
    int cols,
    cudaStream_t stream) {
    if (total_tokens < 0 || num_tokens < 0 || cols < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (total_tokens == 0 || cols == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (x == nullptr || sorted_token_indices == nullptr || x_sorted == nullptr || num_tokens == 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int kThreads = 256;
    const uintptr_t ptr_align =
        reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(x_sorted);
    if ((cols & 7) == 0 && (ptr_align & 15u) == 0u) {
        const int cols8 = cols >> 3;
        const int64_t total8 = total_tokens * static_cast<int64_t>(cols8);
        const unsigned int blocks = strassen_moe::grid_1d_moe(total8, kThreads);
        strassen_moe::moe_gather_bf16_vec8_kernel<<<blocks, kThreads, 0, stream>>>(
            static_cast<const uint4*>(x),
            sorted_token_indices,
            static_cast<uint4*>(x_sorted),
            total_tokens,
            num_tokens,
            cols8);
    } else if ((cols & 1) == 0 && (ptr_align & 3u) == 0u) {
        const int cols2 = cols >> 1;
        const int64_t total2 = total_tokens * static_cast<int64_t>(cols2);
        const unsigned int blocks = strassen_moe::grid_1d_moe(total2, kThreads);
        strassen_moe::moe_gather_bf16_vec2_kernel<<<blocks, kThreads, 0, stream>>>(
            static_cast<const uint32_t*>(x),
            sorted_token_indices,
            static_cast<uint32_t*>(x_sorted),
            total_tokens,
            num_tokens,
            cols2);
    } else {
        const int64_t total = total_tokens * static_cast<int64_t>(cols);
        const unsigned int blocks = strassen_moe::grid_1d_moe(total, kThreads);
        strassen_moe::moe_gather_bf16_scalar_kernel<<<blocks, kThreads, 0, stream>>>(
            static_cast<const uint16_t*>(x),
            sorted_token_indices,
            static_cast<uint16_t*>(x_sorted),
            total_tokens,
            num_tokens,
            cols);
    }
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int moe_combine(
    const void* expert_out,
    const int32_t* tok_pos,
    const float* tok_weight,
    void* out,
    int64_t num_tokens,
    int top_k,
    int cols,
    cudaStream_t stream) {
    if (num_tokens < 0 || top_k < 0 || cols < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (num_tokens == 0 || cols == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (expert_out == nullptr || tok_pos == nullptr || tok_weight == nullptr || out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int kThreads = 256;
    if ((cols & 1) == 0
        && (reinterpret_cast<uintptr_t>(expert_out) & 3u) == 0
        && (reinterpret_cast<uintptr_t>(out) & 3u) == 0) {
        const int cols2 = cols / 2;
        const int64_t total2 = num_tokens * static_cast<int64_t>(cols2);
        const unsigned int blocks = strassen_moe::grid_1d_moe(total2, kThreads);
        strassen_moe::moe_combine_vec2_kernel<<<blocks, kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat162*>(expert_out),
            tok_pos,
            tok_weight,
            static_cast<__nv_bfloat162*>(out),
            num_tokens,
            top_k,
            cols2);
    } else {
        const int64_t total = num_tokens * static_cast<int64_t>(cols);
        const unsigned int blocks = strassen_moe::grid_1d_moe(total, kThreads);
        strassen_moe::moe_combine_kernel<<<blocks, kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(expert_out),
            tok_pos,
            tok_weight,
            static_cast<__nv_bfloat16*>(out),
            num_tokens,
            top_k,
            cols);
    }
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
