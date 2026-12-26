// SPDX-License-Identifier: Apache-2.0
// Normalization & softmax kernels (RMSNorm, zero-centered RMSNorm, LayerNorm, GroupNorm, BatchNorm eval, L2 norm, row/scaled softmax).
// Compiled WITHOUT `--use_fast_math` (exact IEEE-754 float32 reductions).

#include "cuda_common.cuh"
#include "kernel_table.hpp"

using namespace strassen_kernels_detail;

namespace {

// Fast 1-warp-per-row RMSNorm for small dims (e.g. FLUX.2 Q/K head_dim = 128).
template <typename T, int kWarpsPerBlock>
__global__ void __launch_bounds__(kWarpsPerBlock * kWarpSize) rms_norm_warp_kernel(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    T* __restrict__ out,
    int64_t rows,
    int dim,
    int heads,
    int64_t token_stride,
    float eps) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
    if (row >= rows) {
        return;
    }
    const int64_t tok = row / heads;
    const int head = static_cast<int>(row % heads);
    const int64_t base = tok * token_stride + static_cast<int64_t>(head) * dim;
    const T* row_in = x + base;
    T* row_out = out + base;

    float sum_sq = 0.0f;
    for (int c = lane; c < dim; c += kWarpSize) {
        const float v = load_f32<T>(row_in[c]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = warp_reduce_sum(sum_sq);
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(dim) + eps);

    for (int c = lane; c < dim; c += kWarpSize) {
        const float v = load_f32<T>(row_in[c]);
        const float w = weight != nullptr ? load_f32<T>(weight[c]) : 1.0f;
        row_out[c] = store_f32<T>(v * inv_rms * w);
    }
}

// General 1-block-per-row RMSNorm for arbitrary hidden dims (e.g. 3072, 4096, 6144).
template <typename T>
__global__ void __launch_bounds__(256) rms_norm_block_kernel(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    T* __restrict__ out,
    int64_t rows,
    int dim,
    float eps) {
    __shared__ float smem[32];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const T* row_in = x + row * dim;
    T* row_out = out + row * dim;

    float sum_sq = 0.0f;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        const float v = load_f32<T>(row_in[c]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = block_reduce_sum(sum_sq, smem);
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(dim) + eps);

    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        const float v = load_f32<T>(row_in[c]);
        const float w = weight != nullptr ? load_f32<T>(weight[c]) : 1.0f;
        row_out[c] = store_f32<T>(v * inv_rms * w);
    }
}

template <typename T, int kWarpsPerBlock>
__global__ void __launch_bounds__(kWarpsPerBlock * kWarpSize) rms_norm_zero_centered_warp_kernel(
    const T* x,
    const T* __restrict__ weight,
    T* out,
    int64_t rows,
    int dim,
    float eps) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row_stride = static_cast<int64_t>(gridDim.x) * kWarpsPerBlock;
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
         row < rows;
         row += row_stride) {
        const T* row_in = x + row * static_cast<int64_t>(dim);
        T* row_out = out + row * static_cast<int64_t>(dim);

        float sum_sq = 0.0f;
        for (int c = lane; c < dim; c += kWarpSize) {
            const float v = load_f32<T>(row_in[c]);
            sum_sq = fmaf(v, v, sum_sq);
        }
        sum_sq = warp_reduce_sum(sum_sq);
        const float inv_rms = rsqrtf(sum_sq / static_cast<float>(dim) + eps);

        for (int c = lane; c < dim; c += kWarpSize) {
            const float v = load_f32<T>(row_in[c]);
            const float w = weight != nullptr ? (1.0f + load_f32<T>(weight[c])) : 1.0f;
            row_out[c] = store_f32<T>(v * inv_rms * w);
        }
    }
}

template <typename T>
__global__ void __launch_bounds__(256) rms_norm_zero_centered_block_kernel(
    const T* x,
    const T* __restrict__ weight,
    T* out,
    int64_t rows,
    int dim,
    float eps) {
    __shared__ float smem[32];
    for (int64_t row = static_cast<int64_t>(blockIdx.x);
         row < rows;
         row += static_cast<int64_t>(gridDim.x)) {
        const T* row_in = x + row * static_cast<int64_t>(dim);
        T* row_out = out + row * static_cast<int64_t>(dim);

        float sum_sq = 0.0f;
        for (int c = threadIdx.x; c < dim; c += blockDim.x) {
            const float v = load_f32<T>(row_in[c]);
            sum_sq = fmaf(v, v, sum_sq);
        }
        sum_sq = block_reduce_sum(sum_sq, smem);
        const float inv_rms = rsqrtf(sum_sq / static_cast<float>(dim) + eps);

        for (int c = threadIdx.x; c < dim; c += blockDim.x) {
            const float v = load_f32<T>(row_in[c]);
            const float w = weight != nullptr ? (1.0f + load_f32<T>(weight[c])) : 1.0f;
            row_out[c] = store_f32<T>(v * inv_rms * w);
        }
    }
}

template <typename T>
__global__ void __launch_bounds__(256) softmax_kernel(
    T* __restrict__ data,
    int64_t rows,
    int cols) {
    __shared__ float smem[32];
    for (int64_t row = static_cast<int64_t>(blockIdx.x); row < rows; row += gridDim.x) {
        T* row_ptr = data + row * static_cast<int64_t>(cols);
        float local_max = -INFINITY;
        for (int c = threadIdx.x; c < cols; c += blockDim.x) {
            local_max = fmaxf(local_max, load_f32<T>(row_ptr[c]));
        }
        const float row_max = block_reduce_max(local_max, smem);

        float local_sum = 0.0f;
        if (isfinite(row_max)) {
            for (int c = threadIdx.x; c < cols; c += blockDim.x) {
                local_sum += expf(load_f32<T>(row_ptr[c]) - row_max);
            }
        }
        const float row_sum = block_reduce_sum(local_sum, smem);
        const float inv_sum = (isfinite(row_max) && row_sum > 0.0f) ? (1.0f / row_sum) : 0.0f;

        for (int c = threadIdx.x; c < cols; c += blockDim.x) {
            const float p = isfinite(row_max) ? (expf(load_f32<T>(row_ptr[c]) - row_max) * inv_sum) : 0.0f;
            row_ptr[c] = store_f32<T>(p);
        }
    }
}

template <typename T>
__global__ void __launch_bounds__(256) group_norm_kernel(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    const T* __restrict__ bias,
    T* __restrict__ out,
    int channels,
    int64_t hw,
    int groups,
    float eps,
    int apply_silu) {
    __shared__ float smem[32];
    const int bg = static_cast<int>(blockIdx.x);
    const int b = bg / groups;
    const int g = bg % groups;
    const int cpg = channels / groups;
    const int c_start = g * cpg;
    const int64_t group_elems = static_cast<int64_t>(cpg) * hw;
    const int64_t base = (static_cast<int64_t>(b) * channels + c_start) * hw;

    // Pass 1: exact FP32 mean over (cpg * hw).
    float sum = 0.0f;
    for (int64_t i = threadIdx.x; i < group_elems; i += blockDim.x) {
        sum += load_f32<T>(x[base + i]);
    }
    const float mean = block_reduce_sum(sum, smem) / static_cast<float>(group_elems);

    // Pass 2: exact FP32 centered variance.
    float var_sum = 0.0f;
    for (int64_t i = threadIdx.x; i < group_elems; i += blockDim.x) {
        const float d = load_f32<T>(x[base + i]) - mean;
        var_sum = fmaf(d, d, var_sum);
    }
    const float inv_std =
        rsqrtf(block_reduce_sum(var_sum, smem) / static_cast<float>(group_elems) + eps);

    // Pass 3: affine transform + optional SiLU.
    for (int64_t i = threadIdx.x; i < group_elems; i += blockDim.x) {
        const int c = c_start + static_cast<int>(i / hw);
        const float norm = (load_f32<T>(x[base + i]) - mean) * inv_std;
        const float w = weight != nullptr ? load_f32<T>(weight[c]) : 1.0f;
        const float bv = bias != nullptr ? load_f32<T>(bias[c]) : 0.0f;
        float y = fmaf(norm, w, bv);
        if (apply_silu != 0) {
            y = __fdiv_rn(y, 1.0f + expf(-y));
        }
        out[base + i] = store_f32<T>(y);
    }
}

template <typename T>
__global__ void __launch_bounds__(256) layer_norm_kernel(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    const T* __restrict__ bias,
    T* __restrict__ out,
    int64_t rows,
    int dim,
    float eps) {
    __shared__ float smem[32];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const T* row_in = x + row * dim;
    T* row_out = out + row * dim;

    float sum = 0.0f;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        sum += load_f32<T>(row_in[c]);
    }
    const float mean = block_reduce_sum(sum, smem) / static_cast<float>(dim);

    float var_sum = 0.0f;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        const float d = load_f32<T>(row_in[c]) - mean;
        var_sum = fmaf(d, d, var_sum);
    }
    const float inv_std = rsqrtf(block_reduce_sum(var_sum, smem) / static_cast<float>(dim) + eps);

    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        const float norm = (load_f32<T>(row_in[c]) - mean) * inv_std;
        const float w = weight != nullptr ? load_f32<T>(weight[c]) : 1.0f;
        const float b = bias != nullptr ? load_f32<T>(bias[c]) : 0.0f;
        row_out[c] = store_f32<T>(fmaf(norm, w, b));
    }
}

__global__ void layer_norm_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t rows,
    int dim,
    float eps) {
    __shared__ float smem[32];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const float* row_in = x + row * dim;
    float* row_out = out + row * dim;

    float sum = 0.0f;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        sum += row_in[c];
    }
    const float mean = __fdiv_rn(block_reduce_sum(sum, smem), static_cast<float>(dim));

    float var_sum = 0.0f;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        const float d = row_in[c] - mean;
        var_sum = fmaf(d, d, var_sum);
    }
    const float inv_std = __fdiv_rn(
        1.0f,
        sqrtf(__fdiv_rn(block_reduce_sum(var_sum, smem), static_cast<float>(dim)) + eps));

    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        const float norm = (row_in[c] - mean) * inv_std;
        const float w = weight != nullptr ? weight[c] : 1.0f;
        const float b = bias != nullptr ? bias[c] : 0.0f;
        row_out[c] = fmaf(norm, w, b);
    }
}

template <typename T>
__global__ void batch_norm_eval_kernel(
    const T* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    const float* __restrict__ running_mean,
    const float* __restrict__ running_var,
    T* __restrict__ out,
    int batch,
    int channels,
    int64_t hw,
    float eps,
    int abs_var) {
    const int64_t total = static_cast<int64_t>(batch) * channels * hw;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int c = static_cast<int>((idx / hw) % channels);
    const float rv = abs_var != 0 ? fabsf(running_var[c]) : running_var[c];
    const float inv_std = __fdiv_rn(1.0f, sqrtf(rv + eps));
    const float scale = weight[c] * inv_std;
    const float shift = bias[c] - running_mean[c] * scale;
    out[idx] = store_f32<T>(fmaf(load_f32(x[idx]), scale, shift));
}

__global__ void l2_normalize_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int64_t rows,
    int cols,
    float eps) {
    __shared__ float smem[32];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const float* r_in = src + row * cols;
    float* r_out = dst + row * cols;
    float sum_sq = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = r_in[c];
        sum_sq = fmaf(v, v, sum_sq);
    }
    const float norm = fmaxf(sqrtf(block_reduce_sum(sum_sq, smem)), eps);
    const float inv = __fdiv_rn(1.0f, norm);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        r_out[c] = r_in[c] * inv;
    }
}

__global__ void scaled_softmax_kernel(
    float* __restrict__ x,
    const float* __restrict__ scales,
    int total_rows,
    int num_heads,
    int rows_per_head,
    int cols) {
    __shared__ float smem[32];
    const int row = static_cast<int>(blockIdx.x);
    if (row >= total_rows) {
        return;
    }
    const int head = (row / rows_per_head) % num_heads;
    const float scale = (scales != nullptr) ? scales[head] : 1.0f;
    float* r = x + static_cast<int64_t>(row) * cols;

    float max_v = -INFINITY;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        max_v = fmaxf(max_v, r[c] * scale);
    }
    max_v = block_reduce_max(max_v, smem);

    float sum_e = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float e = expf(r[c] * scale - max_v);
        r[c] = e;
        sum_e += e;
    }
    sum_e = block_reduce_sum(sum_e, smem);
    const float inv = (sum_e > 0.0f) ? __fdiv_rn(1.0f, sum_e) : 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        r[c] *= inv;
    }
}

template <int kWarpsPerBlock>
__global__ void rms_norm_f32_warp_kernel(
    const float* x,
    const float* __restrict__ weight,
    float* out,
    int64_t rows,
    int dim,
    float eps) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row_stride = static_cast<int64_t>(gridDim.x) * kWarpsPerBlock;
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
         row < rows;
         row += row_stride) {
        const float* row_in = x + row * static_cast<int64_t>(dim);
        float* row_out = out + row * static_cast<int64_t>(dim);

        float sum_sq = 0.0f;
        for (int c = lane; c < dim; c += kWarpSize) {
            const float v = row_in[c];
            sum_sq = fmaf(v, v, sum_sq);
        }
        sum_sq = warp_reduce_sum(sum_sq);
        const float inv_rms = rsqrtf(sum_sq / static_cast<float>(dim) + eps);

        for (int c = lane; c < dim; c += kWarpSize) {
            const float w = weight != nullptr ? weight[c] : 1.0f;
            row_out[c] = row_in[c] * inv_rms * w;
        }
    }
}

__global__ void rms_norm_f32_block_kernel(
    const float* x,
    const float* __restrict__ weight,
    float* out,
    int64_t rows,
    int dim,
    float eps) {
    __shared__ float smem[32];
    for (int64_t row = static_cast<int64_t>(blockIdx.x);
         row < rows;
         row += static_cast<int64_t>(gridDim.x)) {
        const float* row_in = x + row * static_cast<int64_t>(dim);
        float* row_out = out + row * static_cast<int64_t>(dim);

        float sum_sq = 0.0f;
        for (int c = threadIdx.x; c < dim; c += blockDim.x) {
            const float v = row_in[c];
            sum_sq = fmaf(v, v, sum_sq);
        }
        sum_sq = block_reduce_sum(sum_sq, smem);
        const float inv_rms = rsqrtf(sum_sq / static_cast<float>(dim) + eps);

        for (int c = threadIdx.x; c < dim; c += blockDim.x) {
            const float w = weight != nullptr ? weight[c] : 1.0f;
            row_out[c] = row_in[c] * inv_rms * w;
        }
    }
}

template <int kWarpsPerBlock>
__global__ void rms_norm_zero_centered_f32_warp_kernel(
    const float* x,
    const float* __restrict__ weight,
    float* out,
    int64_t rows,
    int dim,
    float eps) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row_stride = static_cast<int64_t>(gridDim.x) * kWarpsPerBlock;
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
         row < rows;
         row += row_stride) {
        const float* row_in = x + row * static_cast<int64_t>(dim);
        float* row_out = out + row * static_cast<int64_t>(dim);

        float sum_sq = 0.0f;
        for (int c = lane; c < dim; c += kWarpSize) {
            const float v = row_in[c];
            sum_sq = fmaf(v, v, sum_sq);
        }
        sum_sq = warp_reduce_sum(sum_sq);
        const float inv_rms = rsqrtf(sum_sq / static_cast<float>(dim) + eps);

        for (int c = lane; c < dim; c += kWarpSize) {
            const float w = weight != nullptr ? (1.0f + weight[c]) : 1.0f;
            row_out[c] = row_in[c] * inv_rms * w;
        }
    }
}

__global__ void rms_norm_zero_centered_f32_block_kernel(
    const float* x,
    const float* __restrict__ weight,
    float* out,
    int64_t rows,
    int dim,
    float eps) {
    __shared__ float smem[32];
    for (int64_t row = static_cast<int64_t>(blockIdx.x);
         row < rows;
         row += static_cast<int64_t>(gridDim.x)) {
        const float* row_in = x + row * static_cast<int64_t>(dim);
        float* row_out = out + row * static_cast<int64_t>(dim);

        float sum_sq = 0.0f;
        for (int c = threadIdx.x; c < dim; c += blockDim.x) {
            const float v = row_in[c];
            sum_sq = fmaf(v, v, sum_sq);
        }
        sum_sq = block_reduce_sum(sum_sq, smem);
        const float inv_rms = rsqrtf(sum_sq / static_cast<float>(dim) + eps);

        for (int c = threadIdx.x; c < dim; c += blockDim.x) {
            const float w = weight != nullptr ? (1.0f + weight[c]) : 1.0f;
            row_out[c] = row_in[c] * inv_rms * w;
        }
    }
}

}  // namespace

extern "C" {

STRASSEN_EXPORT int rms_norm_bf16(
    const void* x,
    const void* weight,
    void* out,
    int64_t rows,
    int dim,
    float eps,
    cudaStream_t stream) {
    if (rows <= 0 || dim <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    const auto* x_bf = static_cast<const __nv_bfloat16*>(x);
    const auto* w_bf = static_cast<const __nv_bfloat16*>(weight);
    auto* o_bf = static_cast<__nv_bfloat16*>(out);

    if (dim <= 256) {
        constexpr int kWarps = 4;
        const int blocks = static_cast<int>((rows + kWarps - 1) / kWarps);
        rms_norm_warp_kernel<__nv_bfloat16, kWarps><<<blocks, kWarps * 32, 0, stream>>>(
            x_bf, w_bf, o_bf, rows, dim, 1, dim, eps);
    } else {
        constexpr int kThreads = 256;
        rms_norm_block_kernel<__nv_bfloat16><<<static_cast<unsigned int>(rows), kThreads, 0, stream>>>(
            x_bf, w_bf, o_bf, rows, dim, eps);
    }
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int rms_norm_f16(
    const void* x,
    const void* weight,
    void* out,
    int64_t rows,
    int dim,
    float eps,
    cudaStream_t stream) {
    if (rows <= 0 || dim <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    const auto* x_h = static_cast<const __half*>(x);
    const auto* w_h = static_cast<const __half*>(weight);
    auto* o_h = static_cast<__half*>(out);

    if (dim <= 256) {
        constexpr int kWarps = 4;
        const int blocks = static_cast<int>((rows + kWarps - 1) / kWarps);
        rms_norm_warp_kernel<__half, kWarps><<<blocks, kWarps * 32, 0, stream>>>(
            x_h, w_h, o_h, rows, dim, 1, dim, eps);
    } else {
        constexpr int kThreads = 256;
        rms_norm_block_kernel<__half><<<static_cast<unsigned int>(rows), kThreads, 0, stream>>>(
            x_h, w_h, o_h, rows, dim, eps);
    }
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int qk_rms_norm_bf16(
    const void* x,
    const void* weight,
    void* out,
    int64_t tokens,
    int heads,
    int head_dim,
    int64_t token_stride,
    float eps,
    cudaStream_t stream) {
    if (tokens <= 0 || heads <= 0 || head_dim <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    const int64_t eff_stride = token_stride > 0 ? token_stride
                                                : static_cast<int64_t>(heads) * head_dim;
    const int64_t rows = tokens * heads;
    constexpr int kWarps = 4;
    const int blocks = static_cast<int>((rows + kWarps - 1) / kWarps);
    rms_norm_warp_kernel<__nv_bfloat16, kWarps><<<blocks, kWarps * 32, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(weight),
        static_cast<__nv_bfloat16*>(out),
        rows,
        head_dim,
        heads,
        eff_stride,
        eps);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int rms_norm_zero_centered_bf16(
    const void* x,
    const void* weight,
    void* out,
    int64_t rows,
    int dim,
    float eps,
    cudaStream_t stream) {
    if (rows < 0 || dim <= 0 || !(eps >= 0.0f)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (rows == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (x == nullptr || out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (dim <= 256) {
        constexpr int kWarps = 4;
        const unsigned int blocks = grid_1d_ew(rows, kWarps);
        rms_norm_zero_centered_warp_kernel<__nv_bfloat16, kWarps>
            <<<blocks, kWarps * 32, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x),
                static_cast<const __nv_bfloat16*>(weight),
                static_cast<__nv_bfloat16*>(out),
                rows,
                dim,
                eps);
    } else {
        constexpr int kThreads = 256;
        const unsigned int blocks = grid_1d_ew(rows, 1);
        rms_norm_zero_centered_block_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x),
            static_cast<const __nv_bfloat16*>(weight),
            static_cast<__nv_bfloat16*>(out),
            rows,
            dim,
            eps);
    }
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int rms_norm_zero_centered_f16(
    const void* x,
    const void* weight,
    void* out,
    int64_t rows,
    int dim,
    float eps,
    cudaStream_t stream) {
    if (rows < 0 || dim <= 0 || !(eps >= 0.0f)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (rows == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (x == nullptr || out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (dim <= 256) {
        constexpr int kWarps = 4;
        const unsigned int blocks = grid_1d_ew(rows, kWarps);
        rms_norm_zero_centered_warp_kernel<__half, kWarps>
            <<<blocks, kWarps * 32, 0, stream>>>(
                static_cast<const __half*>(x),
                static_cast<const __half*>(weight),
                static_cast<__half*>(out),
                rows,
                dim,
                eps);
    } else {
        constexpr int kThreads = 256;
        const unsigned int blocks = grid_1d_ew(rows, 1);
        rms_norm_zero_centered_block_kernel<__half><<<blocks, kThreads, 0, stream>>>(
            static_cast<const __half*>(x),
            static_cast<const __half*>(weight),
            static_cast<__half*>(out),
            rows,
            dim,
            eps);
    }
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int softmax_bf16(
    void* data,
    int64_t rows,
    int cols,
    cudaStream_t stream) {
    if (rows < 0 || cols < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (rows == 0 || cols == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (data == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = grid_1d_ew(rows, 1);
    softmax_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(data),
        rows,
        cols);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int softmax_f16(
    void* data,
    int64_t rows,
    int cols,
    cudaStream_t stream) {
    if (rows < 0 || cols < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (rows == 0 || cols == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (data == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = grid_1d_ew(rows, 1);
    softmax_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<__half*>(data),
        rows,
        cols);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int group_norm_bf16(
    const void* x,
    const void* weight,
    const void* bias,
    void* out,
    int batch,
    int channels,
    int64_t hw,
    int groups,
    float eps,
    int apply_silu,
    cudaStream_t stream) {
    if (batch <= 0 || channels <= 0 || hw <= 0 || groups <= 0 || (channels % groups) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>(batch * groups);
    group_norm_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(weight),
        static_cast<const __nv_bfloat16*>(bias),
        static_cast<__nv_bfloat16*>(out),
        channels,
        hw,
        groups,
        eps,
        apply_silu);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int group_norm_f16(
    const void* x,
    const void* weight,
    const void* bias,
    void* out,
    int batch,
    int channels,
    int64_t hw,
    int groups,
    float eps,
    int apply_silu,
    cudaStream_t stream) {
    if (batch <= 0 || channels <= 0 || hw <= 0 || groups <= 0 || (channels % groups) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>(batch * groups);
    group_norm_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __half*>(x),
        static_cast<const __half*>(weight),
        static_cast<const __half*>(bias),
        static_cast<__half*>(out),
        channels,
        hw,
        groups,
        eps,
        apply_silu);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int group_norm_f32(
    const void* x,
    const void* weight,
    const void* bias,
    void* out,
    int batch,
    int channels,
    int64_t hw,
    int groups,
    float eps,
    int apply_silu,
    cudaStream_t stream) {
    if (batch <= 0 || channels <= 0 || hw <= 0 || groups <= 0 || (channels % groups) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>(batch * groups);
    group_norm_kernel<float><<<blocks, kThreads, 0, stream>>>(
        static_cast<const float*>(x),
        static_cast<const float*>(weight),
        static_cast<const float*>(bias),
        static_cast<float*>(out),
        channels,
        hw,
        groups,
        eps,
        apply_silu);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int layer_norm_bf16(
    const void* x,
    const void* weight,
    const void* bias,
    void* out,
    int64_t rows,
    int dim,
    float eps,
    cudaStream_t stream) {
    if (rows <= 0 || dim <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    constexpr int kThreads = 256;
    layer_norm_kernel<__nv_bfloat16><<<static_cast<unsigned int>(rows), kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(weight),
        static_cast<const __nv_bfloat16*>(bias),
        static_cast<__nv_bfloat16*>(out),
        rows,
        dim,
        eps);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int layer_norm_f16(
    const void* x,
    const void* weight,
    const void* bias,
    void* out,
    int64_t rows,
    int dim,
    float eps,
    cudaStream_t stream) {
    if (rows <= 0 || dim <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    constexpr int kThreads = 256;
    layer_norm_kernel<__half><<<static_cast<unsigned int>(rows), kThreads, 0, stream>>>(
        static_cast<const __half*>(x),
        static_cast<const __half*>(weight),
        static_cast<const __half*>(bias),
        static_cast<__half*>(out),
        rows,
        dim,
        eps);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int layer_norm_f32(
    const void* x,
    const void* weight,
    const void* bias,
    void* out,
    int64_t rows,
    int dim,
    float eps,
    cudaStream_t stream) {
    if (rows <= 0 || dim <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    constexpr int kThreads = 256;
    layer_norm_f32_kernel<<<static_cast<unsigned int>(rows), kThreads, 0, stream>>>(
        static_cast<const float*>(x),
        static_cast<const float*>(weight),
        static_cast<const float*>(bias),
        static_cast<float*>(out),
        rows,
        dim,
        eps);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int batch_norm_eval_bf16(
    const void* x,
    const float* weight,
    const float* bias,
    const float* running_mean,
    const float* running_var,
    void* out,
    int batch,
    int channels,
    int64_t hw,
    float eps,
    int abs_var,
    cudaStream_t stream) {
    if (batch <= 0 || channels <= 0 || hw <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = static_cast<int64_t>(batch) * channels * hw;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    batch_norm_eval_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x),
        weight, bias, running_mean, running_var,
        static_cast<__nv_bfloat16*>(out),
        batch, channels, hw, eps, abs_var);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int batch_norm_eval_f16(
    const void* x,
    const float* weight,
    const float* bias,
    const float* running_mean,
    const float* running_var,
    void* out,
    int batch,
    int channels,
    int64_t hw,
    float eps,
    int abs_var,
    cudaStream_t stream) {
    if (batch <= 0 || channels <= 0 || hw <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = static_cast<int64_t>(batch) * channels * hw;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    batch_norm_eval_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __half*>(x),
        weight, bias, running_mean, running_var,
        static_cast<__half*>(out),
        batch, channels, hw, eps, abs_var);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int batch_norm_eval_f32(
    const void* x,
    const float* weight,
    const float* bias,
    const float* running_mean,
    const float* running_var,
    void* out,
    int batch,
    int channels,
    int64_t hw,
    float eps,
    int abs_var,
    cudaStream_t stream) {
    if (batch <= 0 || channels <= 0 || hw <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = static_cast<int64_t>(batch) * channels * hw;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    batch_norm_eval_kernel<float><<<blocks, kThreads, 0, stream>>>(
        static_cast<const float*>(x),
        weight, bias, running_mean, running_var,
        static_cast<float*>(out),
        batch, channels, hw, eps, abs_var);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int l2_normalize_f32(
    const void* src,
    void* dst,
    int64_t rows,
    int cols,
    float eps,
    cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    constexpr int kThreads = 256;
    l2_normalize_kernel<<<static_cast<unsigned int>(rows), kThreads, 0, stream>>>(
        static_cast<const float*>(src),
        static_cast<float*>(dst),
        rows, cols, eps);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int scaled_softmax_f32(
    void* x,
    const float* scales,
    int batch,
    int num_heads,
    int rows_per_head,
    int cols,
    cudaStream_t stream) {
    if (batch <= 0 || num_heads <= 0 || rows_per_head <= 0 || cols <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int total_rows = batch * num_heads * rows_per_head;
    constexpr int kThreads = 128;
    scaled_softmax_kernel<<<static_cast<unsigned int>(total_rows), kThreads, 0, stream>>>(
        static_cast<float*>(x),
        scales,
        total_rows, num_heads, rows_per_head, cols);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int rms_norm_f32(
    const float* x,
    const float* weight,
    float* out,
    int64_t rows,
    int dim,
    float eps,
    cudaStream_t stream) {
    if (rows < 0 || dim <= 0 || !(eps >= 0.0f)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (rows == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (x == nullptr || out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (dim <= 256) {
        constexpr int kWarps = 4;
        const unsigned int blocks = grid_1d(rows, kWarps);
        rms_norm_f32_warp_kernel<kWarps>
            <<<blocks, kWarps * 32, 0, stream>>>(x, weight, out, rows, dim, eps);
    } else {
        constexpr int kThreads = 256;
        const unsigned int blocks = grid_1d(rows, 1);
        rms_norm_f32_block_kernel
            <<<blocks, kThreads, 0, stream>>>(x, weight, out, rows, dim, eps);
    }
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int rms_norm_zero_centered_f32(
    const float* x,
    const float* weight,
    float* out,
    int64_t rows,
    int dim,
    float eps,
    cudaStream_t stream) {
    if (rows < 0 || dim <= 0 || !(eps >= 0.0f)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (rows == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (x == nullptr || out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (dim <= 256) {
        constexpr int kWarps = 4;
        const unsigned int blocks = grid_1d(rows, kWarps);
        rms_norm_zero_centered_f32_warp_kernel<kWarps>
            <<<blocks, kWarps * 32, 0, stream>>>(x, weight, out, rows, dim, eps);
    } else {
        constexpr int kThreads = 256;
        const unsigned int blocks = grid_1d(rows, 1);
        rms_norm_zero_centered_f32_block_kernel
            <<<blocks, kThreads, 0, stream>>>(x, weight, out, rows, dim, eps);
    }
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
