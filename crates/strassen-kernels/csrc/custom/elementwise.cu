// SPDX-License-Identifier: Apache-2.0
// Elementwise arithmetic, bias add, clamp, gather, spatial gate, and sidecar ABI version.
// Compiled WITHOUT `--use_fast_math` (exact IEEE-754 float32 reductions).

#include "cuda_common.cuh"

using namespace strassen_kernels_detail;

namespace {

template <typename T>
__global__ void __launch_bounds__(256) add_bias_kernel(
    T* __restrict__ y,
    const T* __restrict__ bias,
    int64_t rows,
    int dim) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = rows * static_cast<int64_t>(dim);
    if (idx >= total) {
        return;
    }
    const int col = static_cast<int>(idx % dim);
    const float v = load_f32<T>(y[idx]) + load_f32<T>(bias[col]);
    y[idx] = store_f32<T>(v);
}

template <typename T>
__global__ void __launch_bounds__(256) clamp_kernel(
    T* __restrict__ x,
    float min_val,
    float max_val,
    int64_t count) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < count;
         idx += stride) {
        const float v = load_f32<T>(x[idx]);
        x[idx] = store_f32<T>(fminf(fmaxf(v, min_val), max_val));
    }
}

__global__ void gather_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ indices,
    __nv_bfloat16* __restrict__ out,
    int64_t num_out_rows,
    int cols) {
    const int64_t total = num_out_rows * static_cast<int64_t>(cols);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int64_t out_row = idx / cols;
        const int col = static_cast<int>(idx % cols);
        const int64_t src_row = static_cast<int64_t>(indices[out_row]);
        out[idx] = src[src_row * static_cast<int64_t>(cols) + col];
    }
}

__global__ void gather_rows_bf16x2_kernel(
    const __nv_bfloat162* __restrict__ src,
    const int32_t* __restrict__ indices,
    __nv_bfloat162* __restrict__ out,
    int64_t num_out_rows,
    int cols2) {
    const int64_t total = num_out_rows * static_cast<int64_t>(cols2);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int64_t out_row = idx / cols2;
        const int col2 = static_cast<int>(idx % cols2);
        const int64_t src_row = static_cast<int64_t>(indices[out_row]);
        out[idx] = src[src_row * static_cast<int64_t>(cols2) + col2];
    }
}

template <typename T>
__global__ void __launch_bounds__(256) add_bias_nchw_kernel(
    T* __restrict__ y,
    const T* __restrict__ bias,
    int batch,
    int channels,
    int64_t hw) {
    const int64_t total = static_cast<int64_t>(batch) * channels * hw;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int c = static_cast<int>((idx / hw) % channels);
    y[idx] = store_f32<T>(load_f32<T>(y[idx]) + load_f32<T>(bias[c]));
}

template <typename T>
__global__ void __launch_bounds__(256) add_kernel(
    T* __restrict__ dst,
    const T* __restrict__ a,
    const T* __restrict__ b,
    int64_t count) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }
    dst[idx] = store_f32<T>(load_f32<T>(a[idx]) + load_f32<T>(b[idx]));
}

template <typename T>
__global__ void __launch_bounds__(256) scale_kernel(
    const T* __restrict__ src,
    T* __restrict__ dst,
    float scale,
    int64_t count) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }
    dst[idx] = store_f32<T>(load_f32<T>(src[idx]) * scale);
}

__global__ void add_bias_f32_kernel(
    float* __restrict__ x,
    const float* __restrict__ bias,
    int64_t rows,
    int cols) {
    const int64_t total = rows * static_cast<int64_t>(cols);
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int c = static_cast<int>(idx % cols);
    x[idx] += bias[c];
}

template <typename T>
__global__ void spatial_gate_kernel(
    const T* __restrict__ x,
    const T* __restrict__ gate,
    T* __restrict__ out,
    int batch,
    int channels,
    int64_t hw) {
    const int64_t total = static_cast<int64_t>(batch) * channels * hw;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int64_t pos = idx % hw;
    const int b = static_cast<int>((idx / hw) / channels);
    out[idx] = store_f32<T>(load_f32(x[idx]) * load_f32(gate[static_cast<int64_t>(b) * hw + pos]));
}

template <typename T>
__global__ void mul_kernel(
    const T* __restrict__ a,
    const T* __restrict__ b,
    T* __restrict__ out,
    int64_t count) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }
    out[idx] = store_f32<T>(load_f32(a[idx]) * load_f32(b[idx]));
}

__global__ void add_f32_kernel(
    float* x,
    const float* y,
    int64_t count) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < count;
         idx += stride) {
        x[idx] += y[idx];
    }
}

__global__ void scale_f32_kernel(
    float* __restrict__ x,
    float scale,
    int64_t count) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < count;
         idx += stride) {
        x[idx] *= scale;
    }
}

__global__ void clamp_f32_kernel(
    float* __restrict__ x,
    float min_val,
    float max_val,
    int64_t count) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < count;
         idx += stride) {
        const float v = x[idx];
        x[idx] = fminf(fmaxf(v, min_val), max_val);
    }
}

__global__ void add_bias_nchw_f32_kernel(
    float* __restrict__ y,
    const float* __restrict__ bias,
    int batch,
    int channels,
    int64_t spatial) {
    const int64_t total = static_cast<int64_t>(batch) * channels * spatial;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int c = static_cast<int>((idx / spatial) % channels);
        y[idx] += bias[c];
    }
}

}  // namespace

extern "C" {

STRASSEN_EXPORT int add_bias_bf16(
    void* y,
    const void* bias,
    int64_t rows,
    int dim,
    cudaStream_t stream) {
    if (rows <= 0 || dim <= 0 || bias == nullptr) {
        return static_cast<int>(cudaSuccess);
    }
    const int64_t total = rows * static_cast<int64_t>(dim);
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    add_bias_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(y),
        static_cast<const __nv_bfloat16*>(bias),
        rows,
        dim);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int add_bias_f16(
    void* y,
    const void* bias,
    int64_t rows,
    int dim,
    cudaStream_t stream) {
    if (rows <= 0 || dim <= 0 || bias == nullptr) {
        return static_cast<int>(cudaSuccess);
    }
    const int64_t total = rows * static_cast<int64_t>(dim);
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    add_bias_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<__half*>(y),
        static_cast<const __half*>(bias),
        rows,
        dim);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int clamp_bf16(
    void* x,
    float min_val,
    float max_val,
    int64_t count,
    cudaStream_t stream) {
    if (count < 0 || !(min_val <= max_val)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (count == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (x == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = grid_1d_ew(count, kThreads);
    clamp_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(x), min_val, max_val, count);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int clamp_f16(
    void* x,
    float min_val,
    float max_val,
    int64_t count,
    cudaStream_t stream) {
    if (count < 0 || !(min_val <= max_val)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (count == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (x == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = grid_1d_ew(count, kThreads);
    clamp_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<__half*>(x), min_val, max_val, count);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int gather_rows_bf16(
    const void* src,
    const int32_t* indices,
    void* out,
    int64_t num_out_rows,
    int cols,
    cudaStream_t stream) {
    if (num_out_rows < 0 || cols < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (num_out_rows == 0 || cols == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (src == nullptr || indices == nullptr || out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int kThreads = 256;
    if ((cols & 1) == 0
        && (reinterpret_cast<uintptr_t>(src) & 3u) == 0
        && (reinterpret_cast<uintptr_t>(out) & 3u) == 0) {
        const int cols2 = cols / 2;
        const int64_t total2 = num_out_rows * static_cast<int64_t>(cols2);
        const unsigned int blocks = grid_1d_ew(total2, kThreads);
        gather_rows_bf16x2_kernel<<<blocks, kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat162*>(src),
            indices,
            static_cast<__nv_bfloat162*>(out),
            num_out_rows,
            cols2);
    } else {
        const int64_t total = num_out_rows * static_cast<int64_t>(cols);
        const unsigned int blocks = grid_1d_ew(total, kThreads);
        gather_rows_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(src),
            indices,
            static_cast<__nv_bfloat16*>(out),
            num_out_rows,
            cols);
    }
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT uint32_t kernels_abi_version() {
    return 1u;
}

STRASSEN_EXPORT int add_bias_nchw_bf16(
    void* y,
    const void* bias,
    int batch,
    int channels,
    int64_t hw,
    cudaStream_t stream) {
    if (batch <= 0 || channels <= 0 || hw <= 0 || bias == nullptr) {
        return static_cast<int>(cudaSuccess);
    }
    const int64_t total = static_cast<int64_t>(batch) * channels * hw;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    add_bias_nchw_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(y),
        static_cast<const __nv_bfloat16*>(bias),
        batch,
        channels,
        hw);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int add_bias_nchw_f16(
    void* y,
    const void* bias,
    int batch,
    int channels,
    int64_t hw,
    cudaStream_t stream) {
    if (batch <= 0 || channels <= 0 || hw <= 0 || bias == nullptr) {
        return static_cast<int>(cudaSuccess);
    }
    const int64_t total = static_cast<int64_t>(batch) * channels * hw;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    add_bias_nchw_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<__half*>(y),
        static_cast<const __half*>(bias),
        batch,
        channels,
        hw);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int add_bf16(
    void* dst,
    const void* a,
    const void* b,
    int64_t count,
    cudaStream_t stream) {
    if (count <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((count + kThreads - 1) / kThreads);
    add_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(dst),
        static_cast<const __nv_bfloat16*>(a),
        static_cast<const __nv_bfloat16*>(b),
        count);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int add_f16(
    void* dst,
    const void* a,
    const void* b,
    int64_t count,
    cudaStream_t stream) {
    if (count <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((count + kThreads - 1) / kThreads);
    add_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<__half*>(dst),
        static_cast<const __half*>(a),
        static_cast<const __half*>(b),
        count);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int scale_bf16(
    const void* src,
    void* dst,
    float scale,
    int64_t count,
    cudaStream_t stream) {
    if (count <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((count + kThreads - 1) / kThreads);
    scale_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src),
        static_cast<__nv_bfloat16*>(dst),
        scale,
        count);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int scale_f16(
    const void* src,
    void* dst,
    float scale,
    int64_t count,
    cudaStream_t stream) {
    if (count <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((count + kThreads - 1) / kThreads);
    scale_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __half*>(src),
        static_cast<__half*>(dst),
        scale,
        count);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int add_bias_f32(
    void* x,
    const void* bias,
    int64_t rows,
    int cols,
    cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    const int64_t total = rows * static_cast<int64_t>(cols);
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    add_bias_f32_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<float*>(x),
        static_cast<const float*>(bias),
        rows,
        cols);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int spatial_gate_bf16(
    const void* x,
    const void* gate,
    void* out,
    int batch,
    int channels,
    int64_t hw,
    cudaStream_t stream) {
    if (batch <= 0 || channels <= 0 || hw <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = static_cast<int64_t>(batch) * channels * hw;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    spatial_gate_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(gate),
        static_cast<__nv_bfloat16*>(out),
        batch, channels, hw);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int spatial_gate_f16(
    const void* x,
    const void* gate,
    void* out,
    int batch,
    int channels,
    int64_t hw,
    cudaStream_t stream) {
    if (batch <= 0 || channels <= 0 || hw <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = static_cast<int64_t>(batch) * channels * hw;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    spatial_gate_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __half*>(x),
        static_cast<const __half*>(gate),
        static_cast<__half*>(out),
        batch, channels, hw);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int spatial_gate_f32(
    const void* x,
    const void* gate,
    void* out,
    int batch,
    int channels,
    int64_t hw,
    cudaStream_t stream) {
    if (batch <= 0 || channels <= 0 || hw <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = static_cast<int64_t>(batch) * channels * hw;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    spatial_gate_kernel<float><<<blocks, kThreads, 0, stream>>>(
        static_cast<const float*>(x),
        static_cast<const float*>(gate),
        static_cast<float*>(out),
        batch, channels, hw);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int mul_bf16(
    const void* a,
    const void* b,
    void* out,
    int64_t count,
    cudaStream_t stream) {
    if (count <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((count + kThreads - 1) / kThreads);
    mul_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(a),
        static_cast<const __nv_bfloat16*>(b),
        static_cast<__nv_bfloat16*>(out),
        count);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int mul_f16(
    const void* a,
    const void* b,
    void* out,
    int64_t count,
    cudaStream_t stream) {
    if (count <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((count + kThreads - 1) / kThreads);
    mul_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __half*>(a),
        static_cast<const __half*>(b),
        static_cast<__half*>(out),
        count);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int mul_f32(
    const void* a,
    const void* b,
    void* out,
    int64_t count,
    cudaStream_t stream) {
    if (count <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((count + kThreads - 1) / kThreads);
    mul_kernel<float><<<blocks, kThreads, 0, stream>>>(
        static_cast<const float*>(a),
        static_cast<const float*>(b),
        static_cast<float*>(out),
        count);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int add_f32(
    float* x,
    const float* y,
    int64_t count,
    cudaStream_t stream) {
    if (count < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (count == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (x == nullptr || y == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = grid_1d(count, kThreads);
    add_f32_kernel<<<blocks, kThreads, 0, stream>>>(x, y, count);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int scale_f32(
    float* x,
    float scale,
    int64_t count,
    cudaStream_t stream) {
    if (count < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (count == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (x == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = grid_1d(count, kThreads);
    scale_f32_kernel<<<blocks, kThreads, 0, stream>>>(x, scale, count);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int clamp_f32(
    float* x,
    float min_val,
    float max_val,
    int64_t count,
    cudaStream_t stream) {
    if (count < 0 || !(min_val <= max_val)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (count == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (x == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = grid_1d(count, kThreads);
    clamp_f32_kernel<<<blocks, kThreads, 0, stream>>>(
        x, min_val, max_val, count);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int add_bias_nchw_f32(
    float* y,
    const float* bias,
    int batch,
    int channels,
    int64_t spatial,
    cudaStream_t stream) {
    if (batch < 0 || channels <= 0 || spatial < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (batch == 0 || spatial == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (y == nullptr || bias == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int kThreads = 256;
    const int64_t total = static_cast<int64_t>(batch) * channels * spatial;
    const unsigned int blocks = grid_1d(total, kThreads);
    add_bias_nchw_f32_kernel<<<blocks, kThreads, 0, stream>>>(
        y, bias, batch, channels, spatial);
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
