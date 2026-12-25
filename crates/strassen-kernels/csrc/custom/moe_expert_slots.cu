// SPDX-License-Identifier: Apache-2.0
// Copyright 2023-2024 SGLang Team
//
// The experts of a mixture layer when only some of them fit on the card: `moe_expert_assign` gives each
// expert a step picked a slot, `moe_expert_fill` copies in the ones that weren't there. How many that is, is read
// on the card, so a captured graph copies what its own step needs, with no word from the host.
//
// Adapted from SGLang `python/sglang/kernels/jit/csrc/moe/paged_experts.cuh`
// (https://github.com/sgl-project/sglang) at commit `e5af336a468a79a041fceb286edbeea79764640d`, its decide and gather kernels.
// Cozy deltas: one table per layer at a fixed address holds the slots, their last use and the plan, and says how many
// slots there are, so all captured graphs share it; a slot holds an expert's matrices side by side; the picked ids are
// replaced by their slots in place; a pick that gets no slot is counted for the host; no padding entries, router weights
// or host rows.
//
// The table, in `int32_t`: a header of 16 (the step; the slots; the copies planned; copies and picks so far), then
// `experts` each of: the expert in a slot (-1: none), the step a slot was last used in, the slot of an expert (-1: none),
// and the planned copies' experts and slots. `exec/expert_slots.rs` keeps the same table and rule for prompts.

#include <climits>

#include "cuda_common.cuh"
#include "kernel_table.hpp"

using namespace strassen_kernels_detail;

namespace {

constexpr int kHeader = 16;
constexpr int kMaxExperts = 1024;
constexpr int kAssignThreads = 256;

__global__ void __launch_bounds__(kAssignThreads) moe_expert_assign_kernel(
    int32_t* __restrict__ ids,
    int32_t* __restrict__ table,
    int32_t* __restrict__ without_slot,
    int picks,
    int top_k,
    int ids_stride,
    int experts) {
    int32_t* const slot_expert = table + kHeader;
    int32_t* const last_use = slot_expert + experts;
    int32_t* const expert_slot = last_use + experts;
    int32_t* const src = expert_slot + experts;
    int32_t* const dst = src + experts;

    extern __shared__ int32_t s_table[];
    int32_t* const s_expert = s_table;                // [experts]
    int32_t* const s_used = s_expert + experts;       // [experts]
    int32_t* const s_slot = s_used + experts;         // [experts]
    int32_t* const s_ids = s_slot + experts;          // [picks]
    int32_t* const s_missing = s_ids + picks;         // [picks]
    int32_t* const s_head = s_missing + picks;        // [4]: this step, the slots, the copies planned, a pick without one

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    for (int i = tid; i < experts; i += blockDim.x) {
        s_expert[i] = slot_expert[i];
        s_used[i] = last_use[i];
        s_slot[i] = expert_slot[i];
    }
    for (int i = tid; i < picks; i += blockDim.x) {
        s_ids[i] = ids[(i / top_k) * ids_stride + i % top_k];
    }
    if (tid == 0) {
        s_head[0] = table[0] + 1;
        s_head[1] = table[1];
        s_head[2] = 0;
        s_head[3] = 0;
    }
    __syncthreads();
    const int now = s_head[0];
    const int slots = s_head[1];
    for (int i = tid; i < picks; i += blockDim.x) {
        const int e = s_ids[i];
        if (e >= 0 && e < experts && s_slot[e] >= 0) {
            s_used[s_slot[e]] = now;
        }
    }
    __syncthreads();

    // The first warp places the missing ones in the order they were picked, one after another.
    if (tid < 32) {
        int missing = 0;
        for (int base = 0; base < picks; base += 32) {
            const int e = base + lane < picks ? s_ids[base + lane] : -1;
            const bool miss = e >= 0 && e < experts && s_slot[e] < 0;
            const unsigned bits = __ballot_sync(0xffffffffu, miss);
            if (miss) {
                s_missing[missing + __popc(bits & ((1u << lane) - 1u))] = e;
            }
            missing += __popc(bits);
        }
        __syncwarp();
        int planned = 0;
        for (int j = 0; j < missing; ++j) {
            const int e = s_missing[j];
            if (s_slot[e] >= 0) {
                continue;  // picked twice, placed already
            }
            // The slot unused for longest that this step doesn't use, the lowest of equals.
            int oldest = INT_MAX;
            int slot = INT_MAX;
            for (int s = lane; s < slots; s += 32) {
                if (s_used[s] != now && s_used[s] < oldest) {
                    oldest = s_used[s];
                    slot = s;
                }
            }
            for (int offset = 16; offset > 0; offset >>= 1) {
                const int other_oldest = __shfl_xor_sync(0xffffffffu, oldest, offset);
                const int other_slot = __shfl_xor_sync(0xffffffffu, slot, offset);
                if (other_oldest < oldest || (other_oldest == oldest && other_slot < slot)) {
                    oldest = other_oldest;
                    slot = other_slot;
                }
            }
            if (slot == INT_MAX) {
                break;  // more picks than slots
            }
            if (lane == 0) {
                if (s_expert[slot] >= 0) {
                    s_slot[s_expert[slot]] = -1;
                }
                s_expert[slot] = e;
                s_slot[e] = slot;
                s_used[slot] = now;
                src[planned] = e;
                dst[planned] = slot;
            }
            ++planned;
            __syncwarp();
        }
        if (lane == 0) {
            s_head[2] = planned;
        }
    }
    __syncthreads();
    for (int i = tid; i < picks; i += blockDim.x) {
        const int e = s_ids[i];
        const int slot = e >= 0 && e < experts ? s_slot[e] : -1;
        if (slot < 0) {
            s_head[3] = 1;
        }
        ids[(i / top_k) * ids_stride + i % top_k] = slot >= 0 ? slot : 0;
    }
    __syncthreads();
    const bool moved = s_head[2] > 0;
    for (int i = tid; i < experts; i += blockDim.x) {
        last_use[i] = s_used[i];
        if (moved) {
            slot_expert[i] = s_expert[i];
            expert_slot[i] = s_slot[i];
        }
    }
    if (tid == 0) {
        table[0] = now;
        table[2] = s_head[2];
        table[3] += s_head[2];
        table[4] += picks;
        // What follows computes with a wrong expert, so the host must throw this step away.
        if (s_head[3] != 0) {
            without_slot[0] += 1;
        }
    }
}

// `host` is page-locked host memory, read over the bus 16 bytes at a time.
__global__ void moe_expert_fill_kernel(
    const float4* __restrict__ host,
    float4* __restrict__ slots,
    const int32_t* __restrict__ table,
    int64_t slot_len,
    int experts) {
    const int planned = table[2];
    if (planned == 0) {
        return;
    }
    const int32_t* const src = table + kHeader + 3 * experts;
    const int32_t* const dst = src + experts;
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < planned * slot_len; i += step) {
        const int64_t copy = i / slot_len;
        const int64_t at = i % slot_len;
        slots[dst[copy] * slot_len + at] = host[src[copy] * slot_len + at];
    }
}

}  // namespace

STRASSEN_EXPORT int strassen_moe_expert_assign(
    int32_t* ids,
    int32_t* table,
    int32_t* without_slot,
    int32_t tokens,
    int32_t top_k,
    int32_t ids_stride,
    int32_t experts,
    cudaStream_t stream) {
    if (ids == nullptr || table == nullptr || without_slot == nullptr || tokens <= 0 || top_k <= 0 || ids_stride < top_k ||
        experts <= 0 || experts > kMaxExperts || tokens > experts / top_k) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int picks = tokens * top_k;
    const size_t shared = (3 * static_cast<size_t>(experts) + 2 * static_cast<size_t>(picks) + 4) * sizeof(int32_t);
    moe_expert_assign_kernel<<<1, kAssignThreads, shared, stream>>>(
        ids, table, without_slot, picks, top_k, ids_stride, experts);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_moe_expert_fill(
    const void* host,
    void* slots,
    const int32_t* table,
    int64_t slot_bytes,
    int32_t experts,
    int32_t blocks,
    cudaStream_t stream) {
    if (host == nullptr || slots == nullptr || table == nullptr || slot_bytes <= 0 || slot_bytes % 16 != 0 ||
        experts <= 0 || experts > kMaxExperts || blocks <= 0 || blocks > 4096) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    moe_expert_fill_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
        static_cast<const float4*>(host), static_cast<float4*>(slots), table, slot_bytes / 16, experts);
    return static_cast<int>(cudaGetLastError());
}
