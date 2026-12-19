// SPDX-License-Identifier: Apache-2.0
// AdaLN and affine modulation kernels (LayerNorm/RMSNorm AdaLN, affine modulate, scale/shift table).
// Compiled WITHOUT `--use_fast_math` (exact IEEE-754 float32 reductions).

#include "cuda_common.cuh"
#include "kernel_table.hpp"

using namespace strassen_kernels_detail;

namespace {

__global__ void add_scale_shift_table_kernel(
    const __nv_bfloat16* __restrict__ temb,
    const __nv_bfloat16* __restrict__ table,
    __nv_bfloat16* __restrict__ out,
    int64_t frames,
    int num_params,
    int dim,
    int broadcast_temb) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = frames * static_cast<int64_t>(num_params) * dim;
    if (idx >= total) {
        return;
    }
    // Output layout is param-major `[num_params, frames, dim]` so each modulation slice `p`
    // is a contiguous `[frames, dim]` tensor compatible with `rows_per_frame` kernels.
    const int d = static_cast<int>(idx % dim);
    const int64_t tmp = idx / dim;
    const int64_t f = tmp % frames;
    const int p = static_cast<int>(tmp / frames);

    const float tv = bf16_to_f32(table[static_cast<int64_t>(p) * dim + d]);
    float ev = 0.0f;
    if (temb != nullptr) {
        const int64_t temb_idx =
            broadcast_temb != 0
                ? (f * dim + d)
                : ((f * num_params + p) * dim + d);
        ev = bf16_to_f32(temb[temb_idx]);
    }
    out[idx] = f32_to_bf16(tv + ev);
}

template <typename T>
__global__ void __launch_bounds__(256) modulate_kernel(
    const T* __restrict__ x,
    const T* __restrict__ shift,
    const T* __restrict__ scale,
    T* __restrict__ out,
    int64_t rows,
    int dim,
    int64_t rows_per_frame,
    int64_t mod_stride) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = rows * dim;
    if (idx >= total) {
        return;
    }
    const int64_t row = idx / dim;
    const int col = static_cast<int>(idx % dim);
    const int64_t mod_row = rows_per_frame > 0 ? (row / rows_per_frame) : 0;
    const float xv = load_f32<T>(x[idx]);
    const float sc = scale != nullptr ? (1.0f + load_f32<T>(scale[mod_row * mod_stride + col])) : 1.0f;
    const float sh = shift != nullptr ? load_f32<T>(shift[mod_row * mod_stride + col]) : 0.0f;
    out[idx] = store_f32<T>(fmaf(xv, sc, sh));
}

constexpr int kFusedNormThreads = 256;
constexpr int kFusedNormMaxReg = 24;  // Single DRAM read up to cols = 6144 (covers all 5 models).

template <typename T>
__global__ void __launch_bounds__(kFusedNormThreads) adaln_rms_norm_kernel(
    T* out,
    const T* x,
    const T* __restrict__ weight,
    const T* __restrict__ shift,
    const T* __restrict__ scale,
    int64_t rows,
    int cols,
    int64_t rows_per_mod,
    float eps) {
    __shared__ float smem[32];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const T* row_in = x + row * static_cast<int64_t>(cols);
    T* row_out = out + row * static_cast<int64_t>(cols);
    const int64_t mod_row = rows_per_mod > 0 ? (row / rows_per_mod) : 0;
    const T* shift_row =
        shift != nullptr ? (shift + mod_row * static_cast<int64_t>(cols)) : nullptr;
    const T* scale_row =
        scale != nullptr ? (scale + mod_row * static_cast<int64_t>(cols)) : nullptr;

    if (cols <= kFusedNormThreads * kFusedNormMaxReg) {
        float reg[kFusedNormMaxReg];
        float sum_sq = 0.0f;
        int n_local = 0;
        for (int c = threadIdx.x; c < cols; c += kFusedNormThreads) {
            const float v = load_f32<T>(row_in[c]);
            reg[n_local++] = v;
            sum_sq = fmaf(v, v, sum_sq);
        }
        const float inv_rms =
            rsqrtf(block_reduce_sum(sum_sq, smem) / static_cast<float>(cols) + eps);
        int i = 0;
        for (int c = threadIdx.x; c < cols; c += kFusedNormThreads, ++i) {
            const float w = weight != nullptr ? load_f32<T>(weight[c]) : 1.0f;
            const float norm = reg[i] * inv_rms * w;
            const float sc = scale_row != nullptr ? (1.0f + load_f32<T>(scale_row[c])) : 1.0f;
            const float sh = shift_row != nullptr ? load_f32<T>(shift_row[c]) : 0.0f;
            row_out[c] = store_f32<T>(fmaf(norm, sc, sh));
        }
    } else {
        float sum_sq = 0.0f;
        for (int c = threadIdx.x; c < cols; c += blockDim.x) {
            const float v = load_f32<T>(row_in[c]);
            sum_sq = fmaf(v, v, sum_sq);
        }
        const float inv_rms =
            rsqrtf(block_reduce_sum(sum_sq, smem) / static_cast<float>(cols) + eps);
        for (int c = threadIdx.x; c < cols; c += blockDim.x) {
            const float w = weight != nullptr ? load_f32<T>(weight[c]) : 1.0f;
            const float norm = load_f32<T>(row_in[c]) * inv_rms * w;
            const float sc = scale_row != nullptr ? (1.0f + load_f32<T>(scale_row[c])) : 1.0f;
            const float sh = shift_row != nullptr ? load_f32<T>(shift_row[c]) : 0.0f;
            row_out[c] = store_f32<T>(fmaf(norm, sc, sh));
        }
    }
}

template <typename T>
__global__ void __launch_bounds__(kFusedNormThreads) adaln_layer_norm_kernel(
    T* out,
    const T* x,
    const T* __restrict__ weight,
    const T* __restrict__ bias,
    const T* __restrict__ shift,
    const T* __restrict__ scale,
    int64_t rows,
    int cols,
    int64_t rows_per_mod,
    float eps) {
    __shared__ float smem[32];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const T* row_in = x + row * static_cast<int64_t>(cols);
    T* row_out = out + row * static_cast<int64_t>(cols);
    const int64_t mod_row = rows_per_mod > 0 ? (row / rows_per_mod) : 0;
    const T* shift_row =
        shift != nullptr ? (shift + mod_row * static_cast<int64_t>(cols)) : nullptr;
    const T* scale_row =
        scale != nullptr ? (scale + mod_row * static_cast<int64_t>(cols)) : nullptr;

    if (cols <= kFusedNormThreads * kFusedNormMaxReg) {
        float reg[kFusedNormMaxReg];
        float sum = 0.0f;
        int n_local = 0;
        for (int c = threadIdx.x; c < cols; c += kFusedNormThreads) {
            const float v = load_f32<T>(row_in[c]);
            reg[n_local++] = v;
            sum += v;
        }
        const float mean = block_reduce_sum(sum, smem) / static_cast<float>(cols);

        float var_sum = 0.0f;
        for (int i = 0; i < n_local; ++i) {
            const float d = reg[i] - mean;
            var_sum = fmaf(d, d, var_sum);
        }
        const float inv_std =
            rsqrtf(block_reduce_sum(var_sum, smem) / static_cast<float>(cols) + eps);

        int i = 0;
        for (int c = threadIdx.x; c < cols; c += kFusedNormThreads, ++i) {
            float norm = (reg[i] - mean) * inv_std;
            if (weight != nullptr || bias != nullptr) {
                const float w = weight != nullptr ? load_f32<T>(weight[c]) : 1.0f;
                const float b = bias != nullptr ? load_f32<T>(bias[c]) : 0.0f;
                norm = fmaf(norm, w, b);
            }
            const float sc = scale_row != nullptr ? (1.0f + load_f32<T>(scale_row[c])) : 1.0f;
            const float sh = shift_row != nullptr ? load_f32<T>(shift_row[c]) : 0.0f;
            row_out[c] = store_f32<T>(fmaf(norm, sc, sh));
        }
    } else {
        float sum = 0.0f;
        for (int c = threadIdx.x; c < cols; c += blockDim.x) {
            sum += load_f32<T>(row_in[c]);
        }
        const float mean = block_reduce_sum(sum, smem) / static_cast<float>(cols);

        float var_sum = 0.0f;
        for (int c = threadIdx.x; c < cols; c += blockDim.x) {
            const float d = load_f32<T>(row_in[c]) - mean;
            var_sum = fmaf(d, d, var_sum);
        }
        const float inv_std =
            rsqrtf(block_reduce_sum(var_sum, smem) / static_cast<float>(cols) + eps);

        for (int c = threadIdx.x; c < cols; c += blockDim.x) {
            float norm = (load_f32<T>(row_in[c]) - mean) * inv_std;
            if (weight != nullptr || bias != nullptr) {
                const float w = weight != nullptr ? load_f32<T>(weight[c]) : 1.0f;
                const float b = bias != nullptr ? load_f32<T>(bias[c]) : 0.0f;
                norm = fmaf(norm, w, b);
            }
            const float sc = scale_row != nullptr ? (1.0f + load_f32<T>(scale_row[c])) : 1.0f;
            const float sh = shift_row != nullptr ? load_f32<T>(shift_row[c]) : 0.0f;
            row_out[c] = store_f32<T>(fmaf(norm, sc, sh));
        }
    }
}

}  // namespace

extern "C" {

STRASSEN_EXPORT int add_scale_shift_table_bf16(
    const void* temb,
    const void* table,
    void* out,
    int64_t frames,
    int num_params,
    int dim,
    int broadcast_temb,
    cudaStream_t stream) {
    if (frames <= 0 || num_params <= 0 || dim <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    const int64_t total = frames * static_cast<int64_t>(num_params) * dim;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    add_scale_shift_table_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(temb),
        static_cast<const __nv_bfloat16*>(table),
        static_cast<__nv_bfloat16*>(out),
        frames,
        num_params,
        dim,
        broadcast_temb);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int modulate_bf16(
    const void* x,
    const void* shift,
    const void* scale,
    void* out,
    int64_t rows,
    int dim,
    int64_t rows_per_frame,
    cudaStream_t stream) {
    if (rows <= 0 || dim <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    const int64_t total = rows * dim;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    modulate_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(shift),
        static_cast<const __nv_bfloat16*>(scale),
        static_cast<__nv_bfloat16*>(out),
        rows,
        dim,
        rows_per_frame,
        static_cast<int64_t>(dim));
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int modulate_f16(
    const void* x,
    const void* shift,
    const void* scale,
    void* out,
    int64_t rows,
    int dim,
    int64_t rows_per_frame,
    cudaStream_t stream) {
    if (rows <= 0 || dim <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    const int64_t total = rows * dim;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    modulate_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __half*>(x),
        static_cast<const __half*>(shift),
        static_cast<const __half*>(scale),
        static_cast<__half*>(out),
        rows,
        dim,
        rows_per_frame,
        static_cast<int64_t>(dim));
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int adaln_rms_norm_bf16(
    void* out,
    const void* x,
    const void* weight_opt,
    const void* shift,
    const void* scale,
    int64_t rows,
    int cols,
    int64_t rows_per_mod,
    float eps,
    cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    adaln_rms_norm_kernel<__nv_bfloat16><<<
        static_cast<unsigned int>(rows),
        kFusedNormThreads,
        0,
        stream>>>(
        static_cast<__nv_bfloat16*>(out),
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(weight_opt),
        static_cast<const __nv_bfloat16*>(shift),
        static_cast<const __nv_bfloat16*>(scale),
        rows,
        cols,
        rows_per_mod,
        eps);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int adaln_rms_norm_f16(
    void* out,
    const void* x,
    const void* weight_opt,
    const void* shift,
    const void* scale,
    int64_t rows,
    int cols,
    int64_t rows_per_mod,
    float eps,
    cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    adaln_rms_norm_kernel<__half><<<
        static_cast<unsigned int>(rows),
        kFusedNormThreads,
        0,
        stream>>>(
        static_cast<__half*>(out),
        static_cast<const __half*>(x),
        static_cast<const __half*>(weight_opt),
        static_cast<const __half*>(shift),
        static_cast<const __half*>(scale),
        rows,
        cols,
        rows_per_mod,
        eps);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int adaln_layer_norm_bf16(
    void* out,
    const void* x,
    const void* weight_opt,
    const void* bias_opt,
    const void* shift,
    const void* scale,
    int64_t rows,
    int cols,
    int64_t rows_per_mod,
    float eps,
    cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    adaln_layer_norm_kernel<__nv_bfloat16><<<
        static_cast<unsigned int>(rows),
        kFusedNormThreads,
        0,
        stream>>>(
        static_cast<__nv_bfloat16*>(out),
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(weight_opt),
        static_cast<const __nv_bfloat16*>(bias_opt),
        static_cast<const __nv_bfloat16*>(shift),
        static_cast<const __nv_bfloat16*>(scale),
        rows,
        cols,
        rows_per_mod,
        eps);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int adaln_layer_norm_f16(
    void* out,
    const void* x,
    const void* weight_opt,
    const void* bias_opt,
    const void* shift,
    const void* scale,
    int64_t rows,
    int cols,
    int64_t rows_per_mod,
    float eps,
    cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    adaln_layer_norm_kernel<__half><<<
        static_cast<unsigned int>(rows),
        kFusedNormThreads,
        0,
        stream>>>(
        static_cast<__half*>(out),
        static_cast<const __half*>(x),
        static_cast<const __half*>(weight_opt),
        static_cast<const __half*>(bias_opt),
        static_cast<const __half*>(shift),
        static_cast<const __half*>(scale),
        rows,
        cols,
        rows_per_mod,
        eps);
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
