// SPDX-License-Identifier: Apache-2.0
// Residual gating, tanh gating, attention head gating, and LayerScale residual kernels.
// Compiled WITHOUT `--use_fast_math` (exact IEEE-754 float32 reductions).

#include "cuda_common.cuh"
#include "kernel_table.hpp"

using namespace strassen_kernels_detail;

namespace {

template <typename T>
__global__ void __launch_bounds__(256) attention_head_gate_kernel(
    T* __restrict__ attn_out,
    const T* __restrict__ gate_logits,
    int64_t tokens,
    int heads,
    int head_dim) {
    const int64_t inner = static_cast<int64_t>(heads) * head_dim;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = tokens * inner;
    if (idx >= total) {
        return;
    }
    const int64_t tok = idx / inner;
    const int head = static_cast<int>((idx % inner) / head_dim);
    const float logit = load_f32<T>(gate_logits[tok * heads + head]);
    const float gate = __fdiv_rn(2.0f, 1.0f + expf(-logit));
    attn_out[idx] = store_f32<T>(load_f32<T>(attn_out[idx]) * gate);
}

__device__ __forceinline__ float load_gate_f32(
    const void* gate_opt,
    int gate_is_f32,
    int64_t idx) {
    if (gate_is_f32 != 0) {
        return static_cast<const float*>(gate_opt)[idx];
    }
    return bf16_to_f32(static_cast<const __nv_bfloat16*>(gate_opt)[idx]);
}

// Fused learned zero-value softmax sinks (`sigmoid(lse - sink_h)`) + sigmoid output gate
// (`sigmoid(g)`) epilogue applied in-place to BF16 attention output `[B, S, H, D]`.
__global__ void __launch_bounds__(256) attention_apply_sinks_gate_kernel(
    __nv_bfloat16* __restrict__ attn_out,
    const float* __restrict__ lse_opt,
    const float* __restrict__ sinks_opt,
    const void* __restrict__ gate_opt,
    int gate_is_f32,
    int gate_per_head,
    int lse_layout_bhs,
    int batch,
    int seq_q,
    int heads,
    int head_dim,
    int64_t o_seq_stride) {
    const int64_t hd = static_cast<int64_t>(heads) * head_dim;
    const int64_t total = static_cast<int64_t>(batch) * seq_q * hd;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int64_t bs = idx / hd;
        const int64_t rem = idx % hd;
        const int h = static_cast<int>(rem / head_dim);
        const int b = static_cast<int>(bs / seq_q);
        const int s = static_cast<int>(bs % seq_q);

        float factor = 1.0f;
        if (lse_opt != nullptr && sinks_opt != nullptr) {
            const int64_t lse_idx = (lse_layout_bhs != 0)
                ? ((static_cast<int64_t>(b) * heads + h) * seq_q + s)
                : (bs * heads + h);
            factor *= exact_sigmoid_f32(lse_opt[lse_idx] - sinks_opt[h]);
        }
        if (gate_opt != nullptr) {
            const int64_t g_idx = (gate_per_head != 0) ? (bs * heads + h) : idx;
            factor *= exact_sigmoid_f32(load_gate_f32(gate_opt, gate_is_f32, g_idx));
        }
        const int64_t o_idx = bs * o_seq_stride + rem;
        attn_out[o_idx] = f32_to_bf16(bf16_to_f32(attn_out[o_idx]) * factor);
    }
}

__global__ void __launch_bounds__(256) attention_apply_sinks_gate_vec2_kernel(
    __nv_bfloat162* __restrict__ attn_out,
    const float* __restrict__ lse_opt,
    const float* __restrict__ sinks_opt,
    const void* __restrict__ gate_opt,
    int gate_is_f32,
    int gate_per_head,
    int lse_layout_bhs,
    int batch,
    int seq_q,
    int heads,
    int head_dim2,
    int64_t o_seq_stride2) {
    const int64_t hd2 = static_cast<int64_t>(heads) * head_dim2;
    const int64_t total = static_cast<int64_t>(batch) * seq_q * hd2;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int64_t bs = idx / hd2;
        const int64_t rem2 = idx % hd2;
        const int h = static_cast<int>(rem2 / head_dim2);
        const int b = static_cast<int>(bs / seq_q);
        const int s = static_cast<int>(bs % seq_q);

        float sink_factor = 1.0f;
        if (lse_opt != nullptr && sinks_opt != nullptr) {
            const int64_t lse_idx = (lse_layout_bhs != 0)
                ? ((static_cast<int64_t>(b) * heads + h) * seq_q + s)
                : (bs * heads + h);
            sink_factor = exact_sigmoid_f32(lse_opt[lse_idx] - sinks_opt[h]);
        }
        float f0 = sink_factor;
        float f1 = sink_factor;
        if (gate_opt != nullptr) {
            if (gate_per_head != 0) {
                const float gf = exact_sigmoid_f32(load_gate_f32(gate_opt, gate_is_f32, bs * heads + h));
                f0 *= gf;
                f1 *= gf;
            } else {
                const int64_t elem0 = idx * 2;
                f0 *= exact_sigmoid_f32(load_gate_f32(gate_opt, gate_is_f32, elem0));
                f1 *= exact_sigmoid_f32(load_gate_f32(gate_opt, gate_is_f32, elem0 + 1));
            }
        }
        const int64_t o_idx2 = bs * o_seq_stride2 + rem2;
        const __nv_bfloat162 v2 = attn_out[o_idx2];
        attn_out[o_idx2] = __floats2bfloat162_rn(__low2float(v2) * f0, __high2float(v2) * f1);
    }
}

template <typename T>
__global__ void __launch_bounds__(256) gated_residual_vec_kernel(
    T* out,
    const T* residual,
    const T* __restrict__ x,
    const T* __restrict__ gate,
    int64_t rows,
    int cols,
    int64_t rows_per_gate) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = rows * static_cast<int64_t>(cols);
    if (idx >= total) {
        return;
    }
    const int64_t row = idx / cols;
    const int col = static_cast<int>(idx % cols);
    const float rv = load_f32<T>(residual[idx]);
    const float xv = load_f32<T>(x[idx]);
    float gv = 1.0f;
    if (gate != nullptr) {
        const int64_t g_row = rows_per_gate > 0 ? (row / rows_per_gate) : 0;
        gv = load_f32<T>(gate[g_row * static_cast<int64_t>(cols) + col]);
    }
    out[idx] = store_f32<T>(fmaf(gv, xv, rv));
}

template <typename T2>
__global__ void __launch_bounds__(256) gated_residual_vec2_kernel(
    T2* out,
    const T2* residual,
    const T2* __restrict__ x,
    const T2* __restrict__ gate,
    int64_t rows,
    int cols2,
    int64_t rows_per_gate) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = rows * static_cast<int64_t>(cols2);
    if (idx >= total) {
        return;
    }
    const int64_t row = idx / cols2;
    const int col2 = static_cast<int>(idx % cols2);
    const T2 r2 = residual[idx];
    const T2 x2 = x[idx];
    const float r0 = low_to_f32<T2>(r2);
    const float r1 = high_to_f32<T2>(r2);
    const float x0 = low_to_f32<T2>(x2);
    const float x1 = high_to_f32<T2>(x2);
    float g0 = 1.0f;
    float g1 = 1.0f;
    if (gate != nullptr) {
        const int64_t g_row = rows_per_gate > 0 ? (row / rows_per_gate) : 0;
        const T2 g2 = gate[g_row * static_cast<int64_t>(cols2) + col2];
        g0 = low_to_f32<T2>(g2);
        g1 = high_to_f32<T2>(g2);
    }
    out[idx] = pack_f32_pair<T2>(fmaf(g0, x0, r0), fmaf(g1, x1, r1));
}

template <typename T>
__global__ void __launch_bounds__(256) tanh_gated_residual_kernel(
    T* out,
    const T* residual,
    const T* __restrict__ x,
    const T* __restrict__ gate,
    int64_t rows,
    int cols,
    int64_t rows_per_gate) {
    const int64_t total = rows * static_cast<int64_t>(cols);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int64_t row = idx / cols;
        const int col = static_cast<int>(idx % cols);
        const float rv = load_f32<T>(residual[idx]);
        const float xv = load_f32<T>(x[idx]);
        float gv = 1.0f;
        if (gate != nullptr) {
            const int64_t g_row = rows_per_gate > 0 ? (row / rows_per_gate) : 0;
            gv = tanhf(load_f32<T>(gate[g_row * static_cast<int64_t>(cols) + col]));
        }
        out[idx] = store_f32<T>(fmaf(gv, xv, rv));
    }
}

template <typename T2>
__global__ void __launch_bounds__(256) tanh_gated_residual_vec2_kernel(
    T2* out,
    const T2* residual,
    const T2* __restrict__ x,
    const T2* __restrict__ gate,
    int64_t rows,
    int cols2,
    int64_t rows_per_gate) {
    const int64_t total = rows * static_cast<int64_t>(cols2);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int64_t row = idx / cols2;
        const int col2 = static_cast<int>(idx % cols2);
        const T2 r2 = residual[idx];
        const T2 x2 = x[idx];
        const float r0 = low_to_f32<T2>(r2);
        const float r1 = high_to_f32<T2>(r2);
        const float x0 = low_to_f32<T2>(x2);
        const float x1 = high_to_f32<T2>(x2);
        float g0 = 1.0f;
        float g1 = 1.0f;
        if (gate != nullptr) {
            const int64_t g_row = rows_per_gate > 0 ? (row / rows_per_gate) : 0;
            const T2 g2 = gate[g_row * static_cast<int64_t>(cols2) + col2];
            g0 = tanhf(low_to_f32<T2>(g2));
            g1 = tanhf(high_to_f32<T2>(g2));
        }
        out[idx] = pack_f32_pair<T2>(fmaf(g0, x0, r0), fmaf(g1, x1, r1));
    }
}

template <typename T>
__global__ void layer_scale_residual_kernel(
    T* x,
    const T* y,
    const float* __restrict__ scale,
    int64_t rows,
    int dim) {
    const int64_t total = rows * static_cast<int64_t>(dim);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int col = static_cast<int>(idx % dim);
        const float xv = to_f32(x[idx]);
        const float yv = to_f32(y[idx]);
        const float sv = scale[col];
        x[idx] = from_f32<T>(fmaf(yv, sv, xv));
    }
}

}  // namespace

extern "C" {

STRASSEN_EXPORT int attention_head_gate_f16(
    void* attn_out,
    const void* gate_logits,
    int64_t tokens,
    int heads,
    int head_dim,
    cudaStream_t stream) {
    if (tokens <= 0 || heads <= 0 || head_dim <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    const int64_t total = tokens * static_cast<int64_t>(heads) * head_dim;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    attention_head_gate_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<__half*>(attn_out),
        static_cast<const __half*>(gate_logits),
        tokens,
        heads,
        head_dim);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int attention_apply_sinks_gate(
    void* attn_out,
    const float* lse_opt,
    const float* sinks_opt,
    const void* gate_opt,
    int gate_is_f32,
    int gate_per_head,
    int lse_layout_bhs,
    int batch,
    int seq_q,
    int heads,
    int head_dim,
    int64_t o_seq_stride,
    cudaStream_t stream) {
    if (batch < 0 || seq_q < 0 || heads < 0 || head_dim < 0 || o_seq_stride < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (batch == 0 || seq_q == 0 || heads == 0 || head_dim == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (attn_out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if ((lse_opt == nullptr) != (sinks_opt == nullptr)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t min_stride = static_cast<int64_t>(heads) * head_dim;
    const int64_t eff_stride = (o_seq_stride > 0) ? o_seq_stride : min_stride;
    if (eff_stride < min_stride) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (sinks_opt == nullptr && gate_opt == nullptr) {
        return static_cast<int>(cudaSuccess);
    }

    constexpr int kThreads = 256;
    if ((head_dim & 1) == 0 && (eff_stride & 1) == 0 &&
        (reinterpret_cast<uintptr_t>(attn_out) & 3u) == 0u) {
        const int head_dim2 = head_dim >> 1;
        const int64_t total2 = static_cast<int64_t>(batch) * seq_q * heads * head_dim2;
        const unsigned int blocks = grid_1d(total2, kThreads);
        attention_apply_sinks_gate_vec2_kernel<<<blocks, kThreads, 0, stream>>>(
            static_cast<__nv_bfloat162*>(attn_out),
            lse_opt,
            sinks_opt,
            gate_opt,
            gate_is_f32,
            gate_per_head,
            lse_layout_bhs,
            batch,
            seq_q,
            heads,
            head_dim2,
            eff_stride >> 1);
    } else {
        const int64_t total = static_cast<int64_t>(batch) * seq_q * min_stride;
        const unsigned int blocks = grid_1d(total, kThreads);
        attention_apply_sinks_gate_kernel<<<blocks, kThreads, 0, stream>>>(
            static_cast<__nv_bfloat16*>(attn_out),
            lse_opt,
            sinks_opt,
            gate_opt,
            gate_is_f32,
            gate_per_head,
            lse_layout_bhs,
            batch,
            seq_q,
            heads,
            head_dim,
            eff_stride);
    }
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int gated_residual_bf16(
    void* out,
    const void* residual,
    const void* x,
    const void* gate,
    int64_t rows,
    int cols,
    int64_t rows_per_gate,
    cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    constexpr int kThreads = 256;
    const uintptr_t align_mask =
        reinterpret_cast<uintptr_t>(out)
        | reinterpret_cast<uintptr_t>(residual)
        | reinterpret_cast<uintptr_t>(x)
        | reinterpret_cast<uintptr_t>(gate);
    if ((cols & 1) == 0 && (align_mask & 3u) == 0u) {
        const int cols2 = cols >> 1;
        const int64_t total2 = rows * static_cast<int64_t>(cols2);
        const unsigned int blocks = static_cast<unsigned int>((total2 + kThreads - 1) / kThreads);
        gated_residual_vec2_kernel<__nv_bfloat162><<<blocks, kThreads, 0, stream>>>(
            static_cast<__nv_bfloat162*>(out),
            static_cast<const __nv_bfloat162*>(residual),
            static_cast<const __nv_bfloat162*>(x),
            static_cast<const __nv_bfloat162*>(gate),
            rows,
            cols2,
            rows_per_gate);
    } else {
        const int64_t total = rows * static_cast<int64_t>(cols);
        const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
        gated_residual_vec_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
            static_cast<__nv_bfloat16*>(out),
            static_cast<const __nv_bfloat16*>(residual),
            static_cast<const __nv_bfloat16*>(x),
            static_cast<const __nv_bfloat16*>(gate),
            rows,
            cols,
            rows_per_gate);
    }
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int gated_residual_f16(
    void* out,
    const void* residual,
    const void* x,
    const void* gate,
    int64_t rows,
    int cols,
    int64_t rows_per_gate,
    cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    constexpr int kThreads = 256;
    const uintptr_t align_mask =
        reinterpret_cast<uintptr_t>(out)
        | reinterpret_cast<uintptr_t>(residual)
        | reinterpret_cast<uintptr_t>(x)
        | reinterpret_cast<uintptr_t>(gate);
    if ((cols & 1) == 0 && (align_mask & 3u) == 0u) {
        const int cols2 = cols >> 1;
        const int64_t total2 = rows * static_cast<int64_t>(cols2);
        const unsigned int blocks = static_cast<unsigned int>((total2 + kThreads - 1) / kThreads);
        gated_residual_vec2_kernel<__half2><<<blocks, kThreads, 0, stream>>>(
            static_cast<__half2*>(out),
            static_cast<const __half2*>(residual),
            static_cast<const __half2*>(x),
            static_cast<const __half2*>(gate),
            rows,
            cols2,
            rows_per_gate);
    } else {
        const int64_t total = rows * static_cast<int64_t>(cols);
        const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
        gated_residual_vec_kernel<__half><<<blocks, kThreads, 0, stream>>>(
            static_cast<__half*>(out),
            static_cast<const __half*>(residual),
            static_cast<const __half*>(x),
            static_cast<const __half*>(gate),
            rows,
            cols,
            rows_per_gate);
    }
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int tanh_gated_residual_bf16(
    void* out,
    const void* residual,
    const void* x,
    const void* gate,
    int64_t rows,
    int cols,
    int64_t rows_per_gate,
    cudaStream_t stream) {
    if (rows < 0 || cols < 0 || rows_per_gate < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (rows == 0 || cols == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (out == nullptr || residual == nullptr || x == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int kThreads = 256;
    constexpr int64_t kMaxBlocks = 1048576;
    const uintptr_t align_mask =
        reinterpret_cast<uintptr_t>(out)
        | reinterpret_cast<uintptr_t>(residual)
        | reinterpret_cast<uintptr_t>(x)
        | reinterpret_cast<uintptr_t>(gate);
    if ((cols & 1) == 0 && (align_mask & 3u) == 0u) {
        const int cols2 = cols >> 1;
        const int64_t total2 = rows * static_cast<int64_t>(cols2);
        const int64_t raw_blocks = (total2 + kThreads - 1) / kThreads;
        const unsigned int blocks =
            static_cast<unsigned int>(raw_blocks < kMaxBlocks ? raw_blocks : kMaxBlocks);
        tanh_gated_residual_vec2_kernel<__nv_bfloat162><<<blocks, kThreads, 0, stream>>>(
            static_cast<__nv_bfloat162*>(out),
            static_cast<const __nv_bfloat162*>(residual),
            static_cast<const __nv_bfloat162*>(x),
            static_cast<const __nv_bfloat162*>(gate),
            rows,
            cols2,
            rows_per_gate);
    } else {
        const int64_t total = rows * static_cast<int64_t>(cols);
        const int64_t raw_blocks = (total + kThreads - 1) / kThreads;
        const unsigned int blocks =
            static_cast<unsigned int>(raw_blocks < kMaxBlocks ? raw_blocks : kMaxBlocks);
        tanh_gated_residual_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
            static_cast<__nv_bfloat16*>(out),
            static_cast<const __nv_bfloat16*>(residual),
            static_cast<const __nv_bfloat16*>(x),
            static_cast<const __nv_bfloat16*>(gate),
            rows,
            cols,
            rows_per_gate);
    }
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int tanh_gated_residual_f16(
    void* out,
    const void* residual,
    const void* x,
    const void* gate,
    int64_t rows,
    int cols,
    int64_t rows_per_gate,
    cudaStream_t stream) {
    if (rows < 0 || cols < 0 || rows_per_gate < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (rows == 0 || cols == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (out == nullptr || residual == nullptr || x == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int kThreads = 256;
    constexpr int64_t kMaxBlocks = 1048576;
    const uintptr_t align_mask =
        reinterpret_cast<uintptr_t>(out)
        | reinterpret_cast<uintptr_t>(residual)
        | reinterpret_cast<uintptr_t>(x)
        | reinterpret_cast<uintptr_t>(gate);
    if ((cols & 1) == 0 && (align_mask & 3u) == 0u) {
        const int cols2 = cols >> 1;
        const int64_t total2 = rows * static_cast<int64_t>(cols2);
        const int64_t raw_blocks = (total2 + kThreads - 1) / kThreads;
        const unsigned int blocks =
            static_cast<unsigned int>(raw_blocks < kMaxBlocks ? raw_blocks : kMaxBlocks);
        tanh_gated_residual_vec2_kernel<__half2><<<blocks, kThreads, 0, stream>>>(
            static_cast<__half2*>(out),
            static_cast<const __half2*>(residual),
            static_cast<const __half2*>(x),
            static_cast<const __half2*>(gate),
            rows,
            cols2,
            rows_per_gate);
    } else {
        const int64_t total = rows * static_cast<int64_t>(cols);
        const int64_t raw_blocks = (total + kThreads - 1) / kThreads;
        const unsigned int blocks =
            static_cast<unsigned int>(raw_blocks < kMaxBlocks ? raw_blocks : kMaxBlocks);
        tanh_gated_residual_kernel<__half><<<blocks, kThreads, 0, stream>>>(
            static_cast<__half*>(out),
            static_cast<const __half*>(residual),
            static_cast<const __half*>(x),
            static_cast<const __half*>(gate),
            rows,
            cols,
            rows_per_gate);
    }
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int layer_scale_residual_bf16_f32(
    void* x,
    const void* y,
    const float* scale,
    int64_t rows,
    int dim,
    int act_is_fp32,
    cudaStream_t stream) {
    if (rows < 0 || dim <= 0 || (act_is_fp32 != 0 && act_is_fp32 != 1)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (rows == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (x == nullptr || y == nullptr || scale == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = rows * static_cast<int64_t>(dim);
    constexpr int kThreads = 256;
    const unsigned int blocks = grid_1d(total, kThreads);
    if (act_is_fp32 != 0) {
        layer_scale_residual_kernel<float><<<blocks, kThreads, 0, stream>>>(
            static_cast<float*>(x),
            static_cast<const float*>(y),
            scale,
            rows,
            dim);
    } else {
        layer_scale_residual_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
            static_cast<__nv_bfloat16*>(x),
            static_cast<const __nv_bfloat16*>(y),
            scale,
            rows,
            dim);
    }
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int layer_scale_residual_f16_f32(
    void* x,
    const void* y,
    const float* scale,
    int64_t rows,
    int dim,
    cudaStream_t stream) {
    if (rows < 0 || dim <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (rows == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (x == nullptr || y == nullptr || scale == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = rows * static_cast<int64_t>(dim);
    constexpr int kThreads = 256;
    const unsigned int blocks = grid_1d(total, kThreads);
    layer_scale_residual_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<__half*>(x),
        static_cast<const __half*>(y),
        scale,
        rows,
        dim);
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
