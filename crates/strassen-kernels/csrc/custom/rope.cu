// SPDX-License-Identifier: Apache-2.0
// Rotary position embedding (RoPE) and fused QK-RMSNorm+RoPE kernels (4D, split-per-head, N-D ViT).
// Compiled WITHOUT `--use_fast_math` (exact IEEE-754 float32 reductions).

#include "cuda_common.cuh"
#include "kernel_table.hpp"

using namespace strassen_kernels_detail;

namespace {

constexpr int kFusedNormThreads = 256;

__device__ __forceinline__ void apply_rope_pair(
    __nv_bfloat16* row,
    int pair,
    int half_dim,
    float c,
    float s,
    int interleaved) {
    const int i0 = interleaved != 0 ? (2 * pair) : pair;
    const int i1 = interleaved != 0 ? (2 * pair + 1) : (pair + half_dim);
    const float x0 = bf16_to_f32(row[i0]);
    const float x1 = bf16_to_f32(row[i1]);
    const float y0 = x0 * c - x1 * s;
    const float y1 = x0 * s + x1 * c;
    row[i0] = f32_to_bf16(y0);
    row[i1] = f32_to_bf16(y1);
}

__global__ void rope_4d_kernel(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    int batch,
    int seq,
    int heads,
    int head_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int interleaved) {
    const int half_dim = head_dim >> 1;
    const int64_t total_pairs = static_cast<int64_t>(batch) * seq * heads * half_dim;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) {
        return;
    }
    const int pair = static_cast<int>(idx % half_dim);
    int64_t tmp = idx / half_dim;
    const int head = static_cast<int>(tmp % heads);
    tmp /= heads;
    const int s = static_cast<int>(tmp % seq);
    const int b = static_cast<int>(tmp / seq);

    const float c = cos_table[static_cast<int64_t>(s) * half_dim + pair];
    const float sv = sin_table[static_cast<int64_t>(s) * half_dim + pair];

    const int64_t q_base = (static_cast<int64_t>(b) * seq + s) * q_seq_stride
                           + static_cast<int64_t>(head) * head_dim;
    apply_rope_pair(q + q_base, pair, half_dim, c, sv, interleaved);

    if (k != nullptr) {
        const int64_t k_base = (static_cast<int64_t>(b) * seq + s) * k_seq_stride
                               + static_cast<int64_t>(head) * head_dim;
        apply_rope_pair(k + k_base, pair, half_dim, c, sv, interleaved);
    }
}

template <int kWarpsPerBlock, typename WeightT>
__global__ void qk_norm_rope_kernel(
    __nv_bfloat16* q,
    __nv_bfloat16* k,
    const WeightT* __restrict__ q_weight,
    const WeightT* __restrict__ k_weight,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    int batch,
    int seq,
    int heads,
    int head_dim,
    int rotary_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int interleaved,
    float eps) {
    constexpr int kMaxRegPairs = 4;  // Supports head_dim <= 256 (32 lanes * 4 pairs * 2 = 256).
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t total_heads = static_cast<int64_t>(batch) * seq * heads;
    const int64_t head_row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
    if (head_row >= total_heads) {
        return;
    }

    const bool is_k = (blockIdx.y == 1);
    const int h = static_cast<int>(head_row % heads);
    const int64_t tok = head_row / heads;
    const int s = static_cast<int>(tok % seq);

    __nv_bfloat16* row =
        (is_k ? k : q) + tok * (is_k ? k_seq_stride : q_seq_stride)
        + static_cast<int64_t>(h) * head_dim;
    const WeightT* weight = is_k ? k_weight : q_weight;
    const int half_rot = rotary_dim >> 1;
    const float* cos_s = cos_table + static_cast<int64_t>(s) * half_rot;
    const float* sin_s = sin_table + static_cast<int64_t>(s) * half_rot;

    if (interleaved != 0) {
        const int half_dim = head_dim >> 1;
        float e0[kMaxRegPairs];
        float e1[kMaxRegPairs];
        float sum_sq = 0.0f;
        int idx = 0;
        for (int p = lane; p < half_dim; p += kWarpSize, ++idx) {
            const float v0 = bf16_to_f32(row[2 * p]);
            const float v1 = bf16_to_f32(row[2 * p + 1]);
            e0[idx] = v0;
            e1[idx] = v1;
            sum_sq = fmaf(v0, v0, sum_sq);
            sum_sq = fmaf(v1, v1, sum_sq);
        }
        sum_sq = warp_reduce_sum(sum_sq);
        const float inv_rms = rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);

        idx = 0;
        for (int p = lane; p < half_dim; p += kWarpSize, ++idx) {
            const float w0 = weight != nullptr ? to_f32(weight[2 * p]) : 1.0f;
            const float w1 = weight != nullptr ? to_f32(weight[2 * p + 1]) : 1.0f;
            const float x0 = e0[idx] * inv_rms * w0;
            const float x1 = e1[idx] * inv_rms * w1;
            if (p < half_rot) {
                const float c = cos_s[p];
                const float sv = sin_s[p];
                row[2 * p] = f32_to_bf16(x0 * c - x1 * sv);
                row[2 * p + 1] = f32_to_bf16(x0 * sv + x1 * c);
            } else {
                row[2 * p] = f32_to_bf16(x0);
                row[2 * p + 1] = f32_to_bf16(x1);
            }
        }
    } else {
        float r0[kMaxRegPairs];
        float r1[kMaxRegPairs];
        float tail[kMaxRegPairs * 2];
        float sum_sq = 0.0f;
        int r_idx = 0;
        for (int p = lane; p < half_rot; p += kWarpSize, ++r_idx) {
            const float v0 = bf16_to_f32(row[p]);
            const float v1 = bf16_to_f32(row[p + half_rot]);
            r0[r_idx] = v0;
            r1[r_idx] = v1;
            sum_sq = fmaf(v0, v0, sum_sq);
            sum_sq = fmaf(v1, v1, sum_sq);
        }
        int t_idx = 0;
        for (int c = rotary_dim + lane; c < head_dim; c += kWarpSize, ++t_idx) {
            const float vt = bf16_to_f32(row[c]);
            tail[t_idx] = vt;
            sum_sq = fmaf(vt, vt, sum_sq);
        }
        sum_sq = warp_reduce_sum(sum_sq);
        const float inv_rms = rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);

        r_idx = 0;
        for (int p = lane; p < half_rot; p += kWarpSize, ++r_idx) {
            const float w0 = weight != nullptr ? to_f32(weight[p]) : 1.0f;
            const float w1 = weight != nullptr ? to_f32(weight[p + half_rot]) : 1.0f;
            const float x0 = r0[r_idx] * inv_rms * w0;
            const float x1 = r1[r_idx] * inv_rms * w1;
            const float c = cos_s[p];
            const float sv = sin_s[p];
            row[p] = f32_to_bf16(x0 * c - x1 * sv);
            row[p + half_rot] = f32_to_bf16(x0 * sv + x1 * c);
        }
        t_idx = 0;
        for (int c = rotary_dim + lane; c < head_dim; c += kWarpSize, ++t_idx) {
            const float wt = weight != nullptr ? to_f32(weight[c]) : 1.0f;
            row[c] = f32_to_bf16(tail[t_idx] * inv_rms * wt);
        }
    }
}

__global__ void qk_norm_rope_split_per_head_kernel(
    __nv_bfloat16* q,
    __nv_bfloat16* k,
    const __nv_bfloat16* __restrict__ q_weight,
    const __nv_bfloat16* __restrict__ k_weight,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    int batch,
    int seq,
    int heads,
    int head_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    float eps) {
    constexpr int kMaxRegPairs = 16;  // 256 threads * 16 pairs * 2 = inner_dim <= 8192.
    __shared__ float smem[32];
    const int64_t total_tokens = static_cast<int64_t>(batch) * seq;
    const int64_t tok = static_cast<int64_t>(blockIdx.x);
    if (tok >= total_tokens) {
        return;
    }

    const bool is_k = (blockIdx.y == 1);
    const int s = static_cast<int>(tok % seq);
    const int half_dim = head_dim >> 1;
    const int inner_dim = heads * head_dim;
    const int total_pairs = heads * half_dim;

    __nv_bfloat16* row = (is_k ? k : q) + tok * (is_k ? k_seq_stride : q_seq_stride);
    const __nv_bfloat16* weight = is_k ? k_weight : q_weight;
    const float* cos_s = cos_table + static_cast<int64_t>(s) * total_pairs;
    const float* sin_s = sin_table + static_cast<int64_t>(s) * total_pairs;

    if (total_pairs <= kFusedNormThreads * kMaxRegPairs) {
        float e0[kMaxRegPairs];
        float e1[kMaxRegPairs];
        float sum_sq = 0.0f;
        int n_local = 0;
        for (int pidx = threadIdx.x; pidx < total_pairs; pidx += kFusedNormThreads) {
            const int h = pidx / half_dim;
            const int p = pidx % half_dim;
            const int i0 = h * head_dim + p;
            const int i1 = i0 + half_dim;
            const float v0 = bf16_to_f32(row[i0]);
            const float v1 = bf16_to_f32(row[i1]);
            e0[n_local] = v0;
            e1[n_local] = v1;
            ++n_local;
            sum_sq = fmaf(v0, v0, sum_sq);
            sum_sq = fmaf(v1, v1, sum_sq);
        }
        const float inv_rms =
            rsqrtf(block_reduce_sum(sum_sq, smem) / static_cast<float>(inner_dim) + eps);

        int idx = 0;
        for (int pidx = threadIdx.x; pidx < total_pairs; pidx += kFusedNormThreads, ++idx) {
            const int h = pidx / half_dim;
            const int p = pidx % half_dim;
            const int i0 = h * head_dim + p;
            const int i1 = i0 + half_dim;
            const float w0 = weight != nullptr ? bf16_to_f32(weight[i0]) : 1.0f;
            const float w1 = weight != nullptr ? bf16_to_f32(weight[i1]) : 1.0f;
            const float x0 = e0[idx] * inv_rms * w0;
            const float x1 = e1[idx] * inv_rms * w1;
            const float c = cos_s[pidx];
            const float sv = sin_s[pidx];
            row[i0] = f32_to_bf16(x0 * c - x1 * sv);
            row[i1] = f32_to_bf16(x0 * sv + x1 * c);
        }
    } else {
        float sum_sq = 0.0f;
        for (int c = threadIdx.x; c < inner_dim; c += blockDim.x) {
            const float v = bf16_to_f32(row[c]);
            sum_sq = fmaf(v, v, sum_sq);
        }
        const float inv_rms =
            rsqrtf(block_reduce_sum(sum_sq, smem) / static_cast<float>(inner_dim) + eps);

        for (int pidx = threadIdx.x; pidx < total_pairs; pidx += blockDim.x) {
            const int h = pidx / half_dim;
            const int p = pidx % half_dim;
            const int i0 = h * head_dim + p;
            const int i1 = i0 + half_dim;
            const float w0 = weight != nullptr ? bf16_to_f32(weight[i0]) : 1.0f;
            const float w1 = weight != nullptr ? bf16_to_f32(weight[i1]) : 1.0f;
            const float x0 = bf16_to_f32(row[i0]) * inv_rms * w0;
            const float x1 = bf16_to_f32(row[i1]) * inv_rms * w1;
            const float c = cos_s[pidx];
            const float sv = sin_s[pidx];
            row[i0] = f32_to_bf16(x0 * c - x1 * sv);
            row[i1] = f32_to_bf16(x0 * sv + x1 * c);
        }
    }
}

template <typename T>
__device__ __forceinline__ void apply_vit_rope_pair(
    T* row,
    int pair,
    int half_rot,
    float c,
    float s,
    int interleaved) {
    const int i0 = interleaved != 0 ? (2 * pair) : pair;
    const int i1 = interleaved != 0 ? (2 * pair + 1) : (pair + half_rot);
    const float x0 = to_f32(row[i0]);
    const float x1 = to_f32(row[i1]);
    const float y0 = x0 * c - x1 * s;
    const float y1 = x0 * s + x1 * c;
    row[i0] = from_f32<T>(y0);
    row[i1] = from_f32<T>(y1);
}

template <typename T>
__global__ void rope_nd_kernel(
    T* __restrict__ q,
    T* __restrict__ k,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    int batch,
    int seq,
    int rot_seq,
    int heads,
    int head_dim,
    int half_rot,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int interleaved) {
    const int64_t total_pairs =
        static_cast<int64_t>(batch) * rot_seq * heads * half_rot;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_pairs;
         idx += stride) {
        int64_t rem = idx;
        const int pair = static_cast<int>(rem % half_rot);
        rem /= half_rot;
        const int head = static_cast<int>(rem % heads);
        rem /= heads;
        const int s = static_cast<int>(rem % rot_seq);
        const int b = static_cast<int>(rem / rot_seq);

        const float c = cos_table[static_cast<int64_t>(s) * half_rot + pair];
        const float sv = sin_table[static_cast<int64_t>(s) * half_rot + pair];

        const int64_t tok = static_cast<int64_t>(b) * seq + s;
        const int64_t q_base = tok * q_seq_stride + static_cast<int64_t>(head) * head_dim;
        apply_vit_rope_pair(q + q_base, pair, half_rot, c, sv, interleaved);

        if (k != nullptr) {
            const int64_t k_base = tok * k_seq_stride + static_cast<int64_t>(head) * head_dim;
            apply_vit_rope_pair(k + k_base, pair, half_rot, c, sv, interleaved);
        }
    }
}

}  // namespace

extern "C" {

STRASSEN_EXPORT int rope_4d_bf16(
    void* q,
    void* k,
    const float* cos_table,
    const float* sin_table,
    int batch,
    int seq,
    int heads,
    int head_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int interleaved,
    cudaStream_t stream) {
    if (batch <= 0 || seq <= 0 || heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t default_stride = static_cast<int64_t>(heads) * head_dim;
    const int64_t eff_q = q_seq_stride > 0 ? q_seq_stride : default_stride;
    const int64_t eff_k = k_seq_stride > 0 ? k_seq_stride : default_stride;
    const int64_t total_pairs = static_cast<int64_t>(batch) * seq * heads * (head_dim >> 1);
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total_pairs + kThreads - 1) / kThreads);
    rope_4d_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(q),
        static_cast<__nv_bfloat16*>(k),
        cos_table,
        sin_table,
        batch,
        seq,
        heads,
        head_dim,
        eff_q,
        eff_k,
        interleaved);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int qk_norm_rope_bf16(
    void* q,
    void* k,
    const void* q_weight,
    const void* k_weight,
    const float* cos_table,
    const float* sin_table,
    int batch,
    int seq,
    int heads,
    int head_dim,
    int rotary_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int interleaved,
    float eps,
    cudaStream_t stream) {
    if (batch <= 0 || seq <= 0 || heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (head_dim > 256) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    const int eff_rot = (rotary_dim <= 0 || rotary_dim > head_dim) ? head_dim : rotary_dim;
    if ((eff_rot & 1) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t default_stride = static_cast<int64_t>(heads) * head_dim;
    const int64_t eff_q = q_seq_stride > 0 ? q_seq_stride : default_stride;
    const int64_t eff_k = k_seq_stride > 0 ? k_seq_stride : default_stride;
    const int64_t total_heads = static_cast<int64_t>(batch) * seq * heads;
    constexpr int kWarps = 4;
    const dim3 grid(
        static_cast<unsigned int>((total_heads + kWarps - 1) / kWarps),
        k != nullptr ? 2u : 1u,
        1u);
    qk_norm_rope_kernel<kWarps, __nv_bfloat16><<<grid, kWarps * 32, 0, stream>>>(
        static_cast<__nv_bfloat16*>(q),
        static_cast<__nv_bfloat16*>(k),
        static_cast<const __nv_bfloat16*>(q_weight),
        static_cast<const __nv_bfloat16*>(k_weight),
        cos_table,
        sin_table,
        batch,
        seq,
        heads,
        head_dim,
        eff_rot,
        eff_q,
        eff_k,
        interleaved,
        eps);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int qk_norm_rope_bf16_w_f32(
    void* q,
    void* k,
    const float* q_weight,
    const float* k_weight,
    const float* cos_table,
    const float* sin_table,
    int batch,
    int seq,
    int heads,
    int head_dim,
    int rotary_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int interleaved,
    float eps,
    cudaStream_t stream) {
    if (batch <= 0 || seq <= 0 || heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (head_dim > 256) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    const int eff_rot = (rotary_dim <= 0 || rotary_dim > head_dim) ? head_dim : rotary_dim;
    if ((eff_rot & 1) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t default_stride = static_cast<int64_t>(heads) * head_dim;
    const int64_t eff_q = q_seq_stride > 0 ? q_seq_stride : default_stride;
    const int64_t eff_k = k_seq_stride > 0 ? k_seq_stride : default_stride;
    const int64_t total_heads = static_cast<int64_t>(batch) * seq * heads;
    constexpr int kWarps = 4;
    const dim3 grid(
        static_cast<unsigned int>((total_heads + kWarps - 1) / kWarps),
        k != nullptr ? 2u : 1u,
        1u);
    qk_norm_rope_kernel<kWarps, float><<<grid, kWarps * 32, 0, stream>>>(
        static_cast<__nv_bfloat16*>(q),
        static_cast<__nv_bfloat16*>(k),
        q_weight,
        k_weight,
        cos_table,
        sin_table,
        batch,
        seq,
        heads,
        head_dim,
        eff_rot,
        eff_q,
        eff_k,
        interleaved,
        eps);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int qk_norm_rope_split_per_head_bf16(
    void* q,
    void* k,
    const void* q_weight,
    const void* k_weight,
    const float* cos_table,
    const float* sin_table,
    int batch,
    int seq,
    int heads,
    int head_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    float eps,
    cudaStream_t stream) {
    if (batch <= 0 || seq <= 0 || heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t default_stride = static_cast<int64_t>(heads) * head_dim;
    const int64_t eff_q = q_seq_stride > 0 ? q_seq_stride : default_stride;
    const int64_t eff_k = k_seq_stride > 0 ? k_seq_stride : default_stride;
    const int64_t total_tokens = static_cast<int64_t>(batch) * seq;
    const dim3 grid(
        static_cast<unsigned int>(total_tokens),
        k != nullptr ? 2u : 1u,
        1u);
    qk_norm_rope_split_per_head_kernel<<<
        grid,
        kFusedNormThreads,
        0,
        stream>>>(
        static_cast<__nv_bfloat16*>(q),
        static_cast<__nv_bfloat16*>(k),
        static_cast<const __nv_bfloat16*>(q_weight),
        static_cast<const __nv_bfloat16*>(k_weight),
        cos_table,
        sin_table,
        batch,
        seq,
        heads,
        head_dim,
        eff_q,
        eff_k,
        eps);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int rope_nd(
    void* q,
    void* k,
    const float* cos_table,
    const float* sin_table,
    int batch,
    int seq,
    int num_suffix_tokens,
    int heads,
    int head_dim,
    int rot_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int interleaved,
    int is_fp32,
    cudaStream_t stream) {
    if (q == nullptr || cos_table == nullptr || sin_table == nullptr
        || batch <= 0 || seq <= 0 || heads <= 0 || head_dim <= 0
        || num_suffix_tokens < 0 || num_suffix_tokens > seq
        || rot_dim <= 0 || rot_dim > head_dim || (rot_dim & 1) != 0
        || (is_fp32 != 0 && is_fp32 != 1)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t default_stride = static_cast<int64_t>(heads) * head_dim;
    if (q_seq_stride < 0 || (q_seq_stride > 0 && q_seq_stride < default_stride)
        || (k != nullptr
            && (k_seq_stride < 0 || (k_seq_stride > 0 && k_seq_stride < default_stride)))) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int rot_seq = seq - num_suffix_tokens;
    if (rot_seq == 0) {
        return static_cast<int>(cudaSuccess);
    }
    const int half_rot = rot_dim >> 1;
    const int64_t eff_q = q_seq_stride > 0 ? q_seq_stride : default_stride;
    const int64_t eff_k = k_seq_stride > 0 ? k_seq_stride : default_stride;
    const int64_t total_pairs =
        static_cast<int64_t>(batch) * rot_seq * heads * half_rot;
    constexpr int kThreads = 256;
    const unsigned int blocks = grid_1d(total_pairs, kThreads);
    if (is_fp32 != 0) {
        rope_nd_kernel<float><<<blocks, kThreads, 0, stream>>>(
            static_cast<float*>(q),
            static_cast<float*>(k),
            cos_table,
            sin_table,
            batch,
            seq,
            rot_seq,
            heads,
            head_dim,
            half_rot,
            eff_q,
            eff_k,
            interleaved);
    } else {
        rope_nd_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
            static_cast<__nv_bfloat16*>(q),
            static_cast<__nv_bfloat16*>(k),
            cos_table,
            sin_table,
            batch,
            seq,
            rot_seq,
            heads,
            head_dim,
            half_rot,
            eff_q,
            eff_k,
            interleaved);
    }
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int rope_nd_f16(
    void* q,
    void* k,
    const float* cos_table,
    const float* sin_table,
    int batch,
    int seq,
    int num_suffix_tokens,
    int heads,
    int head_dim,
    int rot_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int interleaved,
    cudaStream_t stream) {
    if (q == nullptr || cos_table == nullptr || sin_table == nullptr
        || batch <= 0 || seq <= 0 || heads <= 0 || head_dim <= 0
        || num_suffix_tokens < 0 || num_suffix_tokens > seq
        || rot_dim <= 0 || rot_dim > head_dim || (rot_dim & 1) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t default_stride = static_cast<int64_t>(heads) * head_dim;
    if (q_seq_stride < 0 || (q_seq_stride > 0 && q_seq_stride < default_stride)
        || (k != nullptr
            && (k_seq_stride < 0 || (k_seq_stride > 0 && k_seq_stride < default_stride)))) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int rot_seq = seq - num_suffix_tokens;
    if (rot_seq == 0) {
        return static_cast<int>(cudaSuccess);
    }
    const int half_rot = rot_dim >> 1;
    const int64_t eff_q = q_seq_stride > 0 ? q_seq_stride : default_stride;
    const int64_t eff_k = k_seq_stride > 0 ? k_seq_stride : default_stride;
    const int64_t total_pairs =
        static_cast<int64_t>(batch) * rot_seq * heads * half_rot;
    constexpr int kThreads = 256;
    const unsigned int blocks = grid_1d(total_pairs, kThreads);
    rope_nd_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<__half*>(q),
        static_cast<__half*>(k),
        cos_table,
        sin_table,
        batch,
        seq,
        rot_seq,
        heads,
        head_dim,
        half_rot,
        eff_q,
        eff_k,
        interleaved);
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
