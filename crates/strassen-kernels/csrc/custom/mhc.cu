// SPDX-License-Identifier: Apache-2.0
// Manifold-Constrained Hyper-Connections (mHC, num_stream = 4) CUDA kernels (cr-805):
// 1. `mhc_sinkhorn20_4x4`: 20-iteration Sinkhorn-Knopp doubly-stochastic projection of `[S, 4, 4]`
//    logits completely in registers (1 thread/token, 16 explicit scalar floats -> 0B spills).
// 2. `mhc_pre_mix4`: pre-sublayer 4-stream linear combination `[S, 4, C] x [S, 4] -> [S, C]` (BF16).
// 3. `mhc_post_update4`: post-sublayer doubly-stochastic residual mixing + gated branch injection
//    `out[t, i, c] = sum_j h_res[t, i, j] * x[t, j, c] + h_post[t, i] * branch_out[t, c]`
//    (safe in-place when `out == x` so 4-stream residual updates require 0 extra VRAM!).
// Compiled WITHOUT `--use_fast_math` (exact IEEE-754 float32 reductions).

#include "cuda_common.cuh"
#include "kernel_table.hpp"

using namespace strassen_kernels_detail;

namespace {

constexpr int kMhcStreams = 4;
constexpr int kSinkhornIters = 20;
constexpr float kSinkhornEps = 1e-12f;

__device__ __forceinline__ float finite_or_zero(float v) {
    return isfinite(v) ? v : 0.0f;
}

__device__ __forceinline__ void normalize4(float& a, float& b, float& c, float& d) {
    const float sum = (a + b) + (c + d);
    const float inv = __fdiv_rn(1.0f, sum + kSinkhornEps);
    a *= inv;
    b *= inv;
    c *= inv;
    d *= inv;
}

__device__ __forceinline__ void row_softmax_eps4(
    float l0,
    float l1,
    float l2,
    float l3,
    float& o0,
    float& o1,
    float& o2,
    float& o3) {
    float rmax = -INFINITY;
    if (isfinite(l0)) rmax = fmaxf(rmax, l0);
    if (isfinite(l1)) rmax = fmaxf(rmax, l1);
    if (isfinite(l2)) rmax = fmaxf(rmax, l2);
    if (isfinite(l3)) rmax = fmaxf(rmax, l3);
    if (!isfinite(rmax)) {
        o0 = o1 = o2 = o3 = 0.25f + kSinkhornEps;
        return;
    }
    o0 = isfinite(l0) ? finite_or_zero(expf(l0 - rmax)) : 0.0f;
    o1 = isfinite(l1) ? finite_or_zero(expf(l1 - rmax)) : 0.0f;
    o2 = isfinite(l2) ? finite_or_zero(expf(l2 - rmax)) : 0.0f;
    o3 = isfinite(l3) ? finite_or_zero(expf(l3 - rmax)) : 0.0f;
    const float sum = (o0 + o1) + (o2 + o3);
    const float inv = (sum > 0.0f) ? __fdiv_rn(1.0f, sum) : 0.25f;
    o0 = o0 * inv + kSinkhornEps;
    o1 = o1 * inv + kSinkhornEps;
    o2 = o2 * inv + kSinkhornEps;
    o3 = o3 * inv + kSinkhornEps;
}

// 1 thread per token: all 16 entries stay in scalar FP32 registers (0B local memory / 0 spills).
// Matches SandAI MAGI-2 verbatim:
// - RowSoftmaxInit = false (Preview 114B, `magi2_preview.py:1681`): global-max `exp(h - amax)`
// - RowSoftmaxInit = true  (Flagship 482B, `magi2.py:319`): per-row `softmax(h, dim=-1) + 1e-12`
// followed by 20 iterations of COLUMN normalization first (`dim=-2`), then ROW normalization (`dim=-1`).
template <bool RowSoftmaxInit>
__global__ void __launch_bounds__(256) mhc_sinkhorn20_4x4_kernel(
    const float* __restrict__ logits,
    float* __restrict__ out,
    int64_t num_tokens) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t tok = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         tok < num_tokens;
         tok += stride) {
        const float* in_row = logits + tok * 16;
        float m00, m01, m02, m03;
        float m10, m11, m12, m13;
        float m20, m21, m22, m23;
        float m30, m31, m32, m33;

        if constexpr (RowSoftmaxInit) {
            row_softmax_eps4(in_row[0], in_row[1], in_row[2], in_row[3], m00, m01, m02, m03);
            row_softmax_eps4(in_row[4], in_row[5], in_row[6], in_row[7], m10, m11, m12, m13);
            row_softmax_eps4(in_row[8], in_row[9], in_row[10], in_row[11], m20, m21, m22, m23);
            row_softmax_eps4(in_row[12], in_row[13], in_row[14], in_row[15], m30, m31, m32, m33);
        } else {
            float gmax = -INFINITY;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                const float v = in_row[k];
                if (isfinite(v)) {
                    gmax = fmaxf(gmax, v);
                }
            }

            if (!isfinite(gmax)) {
                m00 = m01 = m02 = m03 = 0.25f;
                m10 = m11 = m12 = m13 = 0.25f;
                m20 = m21 = m22 = m23 = 0.25f;
                m30 = m31 = m32 = m33 = 0.25f;
            } else {
                auto safe_exp = [gmax](float v) {
                    return isfinite(v) ? finite_or_zero(expf(v - gmax)) : 0.0f;
                };
                m00 = safe_exp(in_row[0]);
                m01 = safe_exp(in_row[1]);
                m02 = safe_exp(in_row[2]);
                m03 = safe_exp(in_row[3]);
                m10 = safe_exp(in_row[4]);
                m11 = safe_exp(in_row[5]);
                m12 = safe_exp(in_row[6]);
                m13 = safe_exp(in_row[7]);
                m20 = safe_exp(in_row[8]);
                m21 = safe_exp(in_row[9]);
                m22 = safe_exp(in_row[10]);
                m23 = safe_exp(in_row[11]);
                m30 = safe_exp(in_row[12]);
                m31 = safe_exp(in_row[13]);
                m32 = safe_exp(in_row[14]);
                m33 = safe_exp(in_row[15]);
            }
        }

#pragma unroll
        for (int iter = 0; iter < kSinkhornIters; ++iter) {
            normalize4(m00, m10, m20, m30);
            normalize4(m01, m11, m21, m31);
            normalize4(m02, m12, m22, m32);
            normalize4(m03, m13, m23, m33);

            normalize4(m00, m01, m02, m03);
            normalize4(m10, m11, m12, m13);
            normalize4(m20, m21, m22, m23);
            normalize4(m30, m31, m32, m33);
        }

        float* out_row = out + tok * 16;
        out_row[0] = m00;
        out_row[1] = m01;
        out_row[2] = m02;
        out_row[3] = m03;
        out_row[4] = m10;
        out_row[5] = m11;
        out_row[6] = m12;
        out_row[7] = m13;
        out_row[8] = m20;
        out_row[9] = m21;
        out_row[10] = m22;
        out_row[11] = m23;
        out_row[12] = m30;
        out_row[13] = m31;
        out_row[14] = m32;
        out_row[15] = m33;
    }
}

__global__ void __launch_bounds__(256) mhc_pre_mix4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ h_pre,
    __nv_bfloat16* __restrict__ out,
    int64_t num_tokens,
    int channels) {
    const int64_t total = num_tokens * static_cast<int64_t>(channels);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int64_t tok = idx / channels;
        const int col = static_cast<int>(idx % channels);
        const float* hp = h_pre + tok * kMhcStreams;
        const float w0 = hp[0];
        const float w1 = hp[1];
        const float w2 = hp[2];
        const float w3 = hp[3];
        const int64_t x_base = tok * (static_cast<int64_t>(kMhcStreams) * channels) + col;
        const float x0 = bf16_to_f32(x[x_base]);
        const float x1 = bf16_to_f32(x[x_base + channels]);
        const float x2 = bf16_to_f32(x[x_base + static_cast<int64_t>(channels) * 2]);
        const float x3 = bf16_to_f32(x[x_base + static_cast<int64_t>(channels) * 3]);
        const float acc = (w0 * x0 + w1 * x1) + (w2 * x2 + w3 * x3);
        out[idx] = f32_to_bf16(acc);
    }
}

__global__ void __launch_bounds__(256) mhc_pre_mix4_vec2_kernel(
    const __nv_bfloat162* __restrict__ x,
    const float* __restrict__ h_pre,
    __nv_bfloat162* __restrict__ out,
    int64_t num_tokens,
    int cols2) {
    const int64_t total = num_tokens * static_cast<int64_t>(cols2);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int64_t tok = idx / cols2;
        const int col2 = static_cast<int>(idx % cols2);
        const float* hp = h_pre + tok * kMhcStreams;
        const float w0 = hp[0];
        const float w1 = hp[1];
        const float w2 = hp[2];
        const float w3 = hp[3];
        const int64_t x_base = tok * (static_cast<int64_t>(kMhcStreams) * cols2) + col2;
        const __nv_bfloat162 v0 = x[x_base];
        const __nv_bfloat162 v1 = x[x_base + cols2];
        const __nv_bfloat162 v2 = x[x_base + static_cast<int64_t>(cols2) * 2];
        const __nv_bfloat162 v3 = x[x_base + static_cast<int64_t>(cols2) * 3];
        const float lo = (w0 * __low2float(v0) + w1 * __low2float(v1))
                       + (w2 * __low2float(v2) + w3 * __low2float(v3));
        const float hi = (w0 * __high2float(v0) + w1 * __high2float(v1))
                       + (w2 * __high2float(v2) + w3 * __high2float(v3));
        out[idx] = __floats2bfloat162_rn(lo, hi);
    }
}

// Note: `x` and `out` deliberately omit `__restrict__` so in-place `out == x` is 100% sound:
// each thread loads all 4 input streams into registers before storing all 4 updated streams.
__global__ void __launch_bounds__(256) mhc_post_update4_kernel(
    const __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ branch_out,
    const float* __restrict__ h_res,
    const float* __restrict__ h_post,
    __nv_bfloat16* out,
    int64_t num_tokens,
    int channels) {
    const int64_t total = num_tokens * static_cast<int64_t>(channels);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int64_t tok = idx / channels;
        const int col = static_cast<int>(idx % channels);
        const int64_t base = tok * (static_cast<int64_t>(kMhcStreams) * channels) + col;
        const float x0 = bf16_to_f32(x[base]);
        const float x1 = bf16_to_f32(x[base + channels]);
        const float x2 = bf16_to_f32(x[base + static_cast<int64_t>(channels) * 2]);
        const float x3 = bf16_to_f32(x[base + static_cast<int64_t>(channels) * 3]);
        const float b = bf16_to_f32(branch_out[idx]);

        const float* hr = h_res + tok * 16;
        const float* hp = h_post + tok * kMhcStreams;

        const float y0 = ((hr[0] * x0 + hr[1] * x1) + (hr[2] * x2 + hr[3] * x3)) + hp[0] * b;
        const float y1 = ((hr[4] * x0 + hr[5] * x1) + (hr[6] * x2 + hr[7] * x3)) + hp[1] * b;
        const float y2 = ((hr[8] * x0 + hr[9] * x1) + (hr[10] * x2 + hr[11] * x3)) + hp[2] * b;
        const float y3 = ((hr[12] * x0 + hr[13] * x1) + (hr[14] * x2 + hr[15] * x3)) + hp[3] * b;

        out[base] = f32_to_bf16(y0);
        out[base + channels] = f32_to_bf16(y1);
        out[base + static_cast<int64_t>(channels) * 2] = f32_to_bf16(y2);
        out[base + static_cast<int64_t>(channels) * 3] = f32_to_bf16(y3);
    }
}

__global__ void __launch_bounds__(256) mhc_post_update4_vec2_kernel(
    const __nv_bfloat162* x,
    const __nv_bfloat162* __restrict__ branch_out,
    const float* __restrict__ h_res,
    const float* __restrict__ h_post,
    __nv_bfloat162* out,
    int64_t num_tokens,
    int cols2) {
    const int64_t total = num_tokens * static_cast<int64_t>(cols2);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int64_t tok = idx / cols2;
        const int col2 = static_cast<int>(idx % cols2);
        const int64_t base = tok * (static_cast<int64_t>(kMhcStreams) * cols2) + col2;
        const __nv_bfloat162 v0 = x[base];
        const __nv_bfloat162 v1 = x[base + cols2];
        const __nv_bfloat162 v2 = x[base + static_cast<int64_t>(cols2) * 2];
        const __nv_bfloat162 v3 = x[base + static_cast<int64_t>(cols2) * 3];
        const __nv_bfloat162 vb = branch_out[idx];

        const float x0_lo = __low2float(v0), x0_hi = __high2float(v0);
        const float x1_lo = __low2float(v1), x1_hi = __high2float(v1);
        const float x2_lo = __low2float(v2), x2_hi = __high2float(v2);
        const float x3_lo = __low2float(v3), x3_hi = __high2float(v3);
        const float b_lo = __low2float(vb), b_hi = __high2float(vb);

        const float* hr = h_res + tok * 16;
        const float* hp = h_post + tok * kMhcStreams;

#pragma unroll
        for (int i = 0; i < kMhcStreams; ++i) {
            const float h0 = hr[i * 4 + 0];
            const float h1 = hr[i * 4 + 1];
            const float h2 = hr[i * 4 + 2];
            const float h3 = hr[i * 4 + 3];
            const float p = hp[i];
            const float lo = ((h0 * x0_lo + h1 * x1_lo) + (h2 * x2_lo + h3 * x3_lo)) + p * b_lo;
            const float hi = ((h0 * x0_hi + h1 * x1_hi) + (h2 * x2_hi + h3 * x3_hi)) + p * b_hi;
            out[base + static_cast<int64_t>(cols2) * i] = __floats2bfloat162_rn(lo, hi);
        }
    }
}

}  // namespace

extern "C" {

STRASSEN_EXPORT int mhc_sinkhorn20_4x4(
    const float* logits,
    float* out,
    int64_t num_tokens,
    int row_softmax_init,
    cudaStream_t stream) {
    if (num_tokens < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (num_tokens == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (logits == nullptr || out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = grid_1d(num_tokens, kThreads);
    if (row_softmax_init != 0) {
        mhc_sinkhorn20_4x4_kernel<true><<<blocks, kThreads, 0, stream>>>(logits, out, num_tokens);
    } else {
        mhc_sinkhorn20_4x4_kernel<false><<<blocks, kThreads, 0, stream>>>(logits, out, num_tokens);
    }
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int mhc_pre_mix4(
    const void* x,
    const float* h_pre,
    void* out,
    int64_t num_tokens,
    int channels,
    cudaStream_t stream) {
    if (num_tokens < 0 || channels < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (num_tokens == 0 || channels == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (x == nullptr || h_pre == nullptr || out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int kThreads = 256;
    const uintptr_t align_mask = reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(out);
    if ((channels & 1) == 0 && (align_mask & 3u) == 0u) {
        const int cols2 = channels >> 1;
        const int64_t total2 = num_tokens * static_cast<int64_t>(cols2);
        const unsigned int blocks = grid_1d(total2, kThreads);
        mhc_pre_mix4_vec2_kernel<<<blocks, kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat162*>(x),
            h_pre,
            static_cast<__nv_bfloat162*>(out),
            num_tokens,
            cols2);
    } else {
        const int64_t total = num_tokens * static_cast<int64_t>(channels);
        const unsigned int blocks = grid_1d(total, kThreads);
        mhc_pre_mix4_kernel<<<blocks, kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x),
            h_pre,
            static_cast<__nv_bfloat16*>(out),
            num_tokens,
            channels);
    }
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int mhc_post_update4(
    const void* x,
    const void* branch_out,
    const float* h_res,
    const float* h_post,
    void* out,
    int64_t num_tokens,
    int channels,
    cudaStream_t stream) {
    if (num_tokens < 0 || channels < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (num_tokens == 0 || channels == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (x == nullptr || branch_out == nullptr || h_res == nullptr || h_post == nullptr ||
        out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int kThreads = 256;
    const uintptr_t align_mask = reinterpret_cast<uintptr_t>(x)
        | reinterpret_cast<uintptr_t>(branch_out)
        | reinterpret_cast<uintptr_t>(out);
    if ((channels & 1) == 0 && (align_mask & 3u) == 0u) {
        const int cols2 = channels >> 1;
        const int64_t total2 = num_tokens * static_cast<int64_t>(cols2);
        const unsigned int blocks = grid_1d(total2, kThreads);
        mhc_post_update4_vec2_kernel<<<blocks, kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat162*>(x),
            static_cast<const __nv_bfloat162*>(branch_out),
            h_res,
            h_post,
            static_cast<__nv_bfloat162*>(out),
            num_tokens,
            cols2);
    } else {
        const int64_t total = num_tokens * static_cast<int64_t>(channels);
        const unsigned int blocks = grid_1d(total, kThreads);
        mhc_post_update4_kernel<<<blocks, kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x),
            static_cast<const __nv_bfloat16*>(branch_out),
            h_res,
            h_post,
            static_cast<__nv_bfloat16*>(out),
            num_tokens,
            channels);
    }
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
