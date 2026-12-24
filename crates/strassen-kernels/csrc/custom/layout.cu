// SPDX-License-Identifier: Apache-2.0
// Layout transpose, cast, strided copy, channel concat, 1D replicate pad, and bias+transpose kernels.
// Compiled WITHOUT `--use_fast_math` (exact IEEE-754 float32 reductions).

#include "cuda_common.cuh"
#include "kernel_table.hpp"
#include "launch.cuh"

using namespace strassen_kernels_detail;

namespace {

template <typename T>
__global__ void __launch_bounds__(256) nhwc_to_nchw_add_bias_kernel(
    const T* __restrict__ src_nhwc,
    const T* __restrict__ bias,
    T* __restrict__ dst_nchw,
    int batch,
    int c_out,
    int h_out,
    int w_out,
    int h_out_start,
    int strip_h) {
    const int64_t total = static_cast<int64_t>(batch) * strip_h * w_out * c_out;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const int c = static_cast<int>(idx % c_out);
    int64_t tmp = idx / c_out;
    const int ow = static_cast<int>(tmp % w_out);
    tmp /= w_out;
    const int sh = static_cast<int>(tmp % strip_h);
    const int b = static_cast<int>(tmp / strip_h);

    const int oh = h_out_start + sh;
    float v = load_f32<T>(src_nhwc[idx]);
    if (bias != nullptr) {
        v += load_f32<T>(bias[c]);
    }
    const int64_t dst_idx =
        ((static_cast<int64_t>(b) * c_out + c) * h_out + oh) * w_out + ow;
    dst_nchw[dst_idx] = store_f32<T>(v);
}

// ============================================================================
// 4. NCHW <-> NHWC layout permutations (single bank-conflict-free 32x32 tiled transpose)
//    Shared across `strassen_conv_vae.cu` and `strassen_cudnn.cu` (cl-1385).
// ============================================================================

constexpr int kPermTile = 32;
constexpr int kPermBlockRows = 8;

template <typename T>
__global__ void transpose_nchw_nhwc_kernel(
    const T* __restrict__ src,
    T* __restrict__ dst,
    int batch,
    int64_t rows,
    int64_t cols) {
    __shared__ T tile[kPermTile][kPermTile + 1];
    const int64_t mat_elems = rows * cols;
    const int64_t num_tiles_y = (rows + kPermTile - 1) / kPermTile;
    const int64_t bx = static_cast<int64_t>(blockIdx.x);

    for (int b = static_cast<int>(blockIdx.z); b < batch; b += static_cast<int>(gridDim.z)) {
        const int64_t b_off = static_cast<int64_t>(b) * mat_elems;
        for (int64_t by = static_cast<int64_t>(blockIdx.y); by < num_tiles_y; by += gridDim.y) {
            const int64_t x_in = bx * kPermTile + threadIdx.x;
            const int64_t y_in_base = by * kPermTile + threadIdx.y;
#pragma unroll
            for (int j = 0; j < kPermTile; j += kPermBlockRows) {
                const int64_t y = y_in_base + j;
                if (y < rows && x_in < cols) {
                    tile[threadIdx.y + j][threadIdx.x] = src[b_off + y * cols + x_in];
                }
            }
            __syncthreads();

            const int64_t x_out = by * kPermTile + threadIdx.x;
            const int64_t y_out_base = bx * kPermTile + threadIdx.y;
#pragma unroll
            for (int j = 0; j < kPermTile; j += kPermBlockRows) {
                const int64_t y = y_out_base + j;
                if (y < cols && x_out < rows) {
                    dst[b_off + y * rows + x_out] = tile[threadIdx.x][threadIdx.y + j];
                }
            }
            __syncthreads();
        }
    }
}

template <typename T>
cudaError_t launch_tiled_layout_transpose(
    const void* src,
    void* dst,
    int batch,
    int64_t rows,
    int64_t cols,
    cudaStream_t stream) {
    if (batch <= 0 || rows <= 0 || cols <= 0) {
        return cudaSuccess;
    }
    const int64_t tiles_x = (cols + kPermTile - 1) / kPermTile;
    const int64_t tiles_y = (rows + kPermTile - 1) / kPermTile;
    const dim3 grid(
        static_cast<unsigned int>(tiles_x),
        static_cast<unsigned int>(tiles_y < 65535 ? tiles_y : 65535),
        static_cast<unsigned int>(batch < 65535 ? batch : 65535));
    const dim3 block(kPermTile, kPermBlockRows, 1);
    transpose_nchw_nhwc_kernel<T><<<grid, block, 0, stream>>>(
        static_cast<const T*>(src),
        static_cast<T*>(dst),
        batch,
        rows,
        cols);
    return cudaGetLastError();
}

__global__ void concat_channels_kernel(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int batch,
    int c_a,
    int c_b,
    int64_t hw) {
    const int c_tot = c_a + c_b;
    const int64_t total = static_cast<int64_t>(batch) * c_tot * hw;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int64_t p = idx % hw;
    const int64_t tmp = idx / hw;
    const int c = static_cast<int>(tmp % c_tot);
    const int bi = static_cast<int>(tmp / c_tot);
    if (c < c_a) {
        out[idx] = a[(static_cast<int64_t>(bi) * c_a + c) * hw + p];
    } else {
        out[idx] = b[(static_cast<int64_t>(bi) * c_b + (c - c_a)) * hw + p];
    }
}

__global__ void nhwc_to_nchw_add_bias_f32_kernel(
    const float* __restrict__ src_nhwc,
    const float* __restrict__ bias,
    float* __restrict__ dst_nchw,
    int batch,
    int c_out,
    int h_out,
    int w_out,
    int h_out_start,
    int strip_h) {
    const int64_t total = static_cast<int64_t>(batch) * strip_h * w_out * c_out;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const int c = static_cast<int>(idx % c_out);
    int64_t tmp = idx / c_out;
    const int ow = static_cast<int>(tmp % w_out);
    tmp /= w_out;
    const int sh = static_cast<int>(tmp % strip_h);
    const int b = static_cast<int>(tmp / strip_h);

    const int oh = h_out_start + sh;
    float v = src_nhwc[idx];
    if (bias != nullptr) {
        v += bias[c];
    }
    const int64_t dst_idx =
        ((static_cast<int64_t>(b) * c_out + c) * h_out + oh) * w_out + ow;
    dst_nchw[dst_idx] = v;
}

template <typename SrcT, typename DstT>
__global__ void cast_kernel(
    const SrcT* src,
    DstT* dst,
    int64_t count) {
    strassen::let_next_kernel_start();
    strassen::wait_for_previous_kernel();
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < count;
         idx += stride) {
        dst[idx] = from_f32<DstT>(to_f32(src[idx]));
    }
}

// ============================================================================
// 6. General ND Strided-to-Contiguous Copy (up to 6D, 1/2/4/8B elements)
// ============================================================================

constexpr int kMaxCopyNdim = 6;

struct StridedCopyDesc {
    int64_t shape[kMaxCopyNdim];
    int64_t strides[kMaxCopyNdim];
};

template <typename T>
__global__ void copy_strided_kernel(
    const T* __restrict__ src,
    T* __restrict__ dst,
    StridedCopyDesc desc,
    int ndim,
    int64_t total) {
    const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += grid_stride) {
        int64_t rem = idx;
        int64_t src_off = 0;
        for (int d = ndim - 1; d >= 0; --d) {
            const int64_t dim = desc.shape[d];
            const int64_t coord = rem % dim;
            rem /= dim;
            src_off += coord * desc.strides[d];
        }
        dst[idx] = src[src_off];
    }
}

template <typename T>
__global__ void pad_replicate_1d_kernel(
    const T* __restrict__ src,
    T* __restrict__ dst,
    int batch,
    int channels,
    int l_in,
    int pad_left,
    int l_out) {
    const int64_t total = static_cast<int64_t>(batch) * channels * l_out;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int ox = static_cast<int>(idx % l_out);
        const int64_t bc = idx / l_out;
        int ix = ox - pad_left;
        if (ix < 0) {
            ix = 0;
        } else if (ix >= l_in) {
            ix = l_in - 1;
        }
        dst[idx] = src[bc * static_cast<int64_t>(l_in) + ix];
    }
}

constexpr int kAudioTransTile = 32;
constexpr int kAudioTransRows = 8;

// Bank-conflict-free tiled transpose `[l_tile, cout_g]` -> `out[b, c_out_start.., ox_start..]`
// with optional fused per-channel bias addition and grid-stride Y support for long sequences.
__global__ void nlc_to_ncl_add_bias_kernel(
    const float* __restrict__ y_t,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int c_out,
    int l_out,
    int batch_idx,
    int c_out_start,
    int cout_g,
    int ox_start,
    int l_tile) {
    __shared__ float tile[kAudioTransTile][kAudioTransTile + 1];
    const int64_t bx = static_cast<int64_t>(blockIdx.x);
    const int64_t tiles_y = (static_cast<int64_t>(l_tile) + kAudioTransTile - 1) / kAudioTransTile;
    const int64_t out_batch_base = static_cast<int64_t>(batch_idx) * c_out + c_out_start;
    const int64_t l_out_64 = static_cast<int64_t>(l_out);

    for (int64_t by = static_cast<int64_t>(blockIdx.y); by < tiles_y; by += gridDim.y) {
        const int64_t x_in = bx * kAudioTransTile + threadIdx.x;  // oc_l
        const int64_t y_in_base = by * kAudioTransTile + threadIdx.y;  // ox_rel

#pragma unroll
        for (int j = 0; j < kAudioTransTile; j += kAudioTransRows) {
            const int64_t r = y_in_base + j;
            if (r < l_tile && x_in < cout_g) {
                tile[threadIdx.y + j][threadIdx.x] = y_t[r * cout_g + x_in];
            }
        }
        __syncthreads();

        const int64_t ox_rel_out = by * kAudioTransTile + threadIdx.x;
        const int64_t oc_l_base = bx * kAudioTransTile + threadIdx.y;

#pragma unroll
        for (int j = 0; j < kAudioTransTile; j += kAudioTransRows) {
            const int64_t oc_l = oc_l_base + j;
            if (oc_l < cout_g && ox_rel_out < l_tile) {
                float v = tile[threadIdx.x][threadIdx.y + j];
                if (bias != nullptr) {
                    v += bias[c_out_start + oc_l];
                }
                out[(out_batch_base + oc_l) * l_out_64 + ox_start + ox_rel_out] = v;
            }
        }
        __syncthreads();
    }
}

// Bank-conflict-free tiled transpose `x[b, c_in_start..+cin_g, 0..l_in]` -> `x_t[l_in, cin_g]`.
__global__ void ncl_to_nlc_kernel(
    const float* __restrict__ x,
    float* __restrict__ x_t,
    int c_in,
    int l_in,
    int batch_idx,
    int c_in_start,
    int cin_g) {
    __shared__ float tile[kAudioTransTile][kAudioTransTile + 1];
    const int64_t bx = static_cast<int64_t>(blockIdx.x);
    const int64_t by = static_cast<int64_t>(blockIdx.y);
    const int64_t ix = bx * kAudioTransTile + threadIdx.x;
    const int64_t ic_l_base = by * kAudioTransTile + threadIdx.y;
    const int64_t x_batch_base = static_cast<int64_t>(batch_idx) * c_in + c_in_start;
    const int64_t l_in_64 = static_cast<int64_t>(l_in);

#pragma unroll
    for (int j = 0; j < kAudioTransTile; j += kAudioTransRows) {
        const int64_t ic_l = ic_l_base + j;
        if (ic_l < cin_g && ix < l_in) {
            tile[threadIdx.y + j][threadIdx.x] = x[(x_batch_base + ic_l) * l_in_64 + ix];
        }
    }
    __syncthreads();

    const int64_t ic_l_out = by * kAudioTransTile + threadIdx.x;
    const int64_t ix_out_base = bx * kAudioTransTile + threadIdx.y;

#pragma unroll
    for (int j = 0; j < kAudioTransTile; j += kAudioTransRows) {
        const int64_t ix_out = ix_out_base + j;
        if (ix_out < l_in && ic_l_out < cin_g) {
            x_t[ix_out * cin_g + ic_l_out] = tile[threadIdx.x][threadIdx.y + j];
        }
    }
}

}  // namespace

cudaError_t launch_batched_transpose_bf16(
    const void* src,
    void* dst,
    int batch,
    int64_t rows,
    int64_t cols,
    cudaStream_t stream) {
    return launch_tiled_layout_transpose<__nv_bfloat16>(
        src, dst, batch, rows, cols, stream);
}

cudaError_t launch_batched_transpose_f32(
    const void* src,
    void* dst,
    int batch,
    int64_t rows,
    int64_t cols,
    cudaStream_t stream) {
    return launch_tiled_layout_transpose<float>(
        src, dst, batch, rows, cols, stream);
}


extern "C" {

STRASSEN_EXPORT int nhwc_to_nchw_add_bias_bf16(
    const void* src_nhwc,
    const void* bias,
    void* dst_nchw,
    int batch,
    int c_out,
    int h_out,
    int w_out,
    int h_out_start,
    int strip_h,
    cudaStream_t stream) {
    if (batch <= 0 || c_out <= 0 || h_out <= 0 || w_out <= 0 || strip_h <= 0
        || h_out_start < 0 || h_out_start + strip_h > h_out) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = static_cast<int64_t>(batch) * strip_h * w_out * c_out;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    nhwc_to_nchw_add_bias_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src_nhwc),
        static_cast<const __nv_bfloat16*>(bias),
        static_cast<__nv_bfloat16*>(dst_nchw),
        batch,
        c_out,
        h_out,
        w_out,
        h_out_start,
        strip_h);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int nhwc_to_nchw_add_bias_f16(
    const void* src_nhwc,
    const void* bias,
    void* dst_nchw,
    int batch,
    int c_out,
    int h_out,
    int w_out,
    int h_out_start,
    int strip_h,
    cudaStream_t stream) {
    if (batch <= 0 || c_out <= 0 || h_out <= 0 || w_out <= 0 || strip_h <= 0
        || h_out_start < 0 || h_out_start + strip_h > h_out) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = static_cast<int64_t>(batch) * strip_h * w_out * c_out;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    nhwc_to_nchw_add_bias_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __half*>(src_nhwc),
        static_cast<const __half*>(bias),
        static_cast<__half*>(dst_nchw),
        batch,
        c_out,
        h_out,
        w_out,
        h_out_start,
        strip_h);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int nchw_to_nhwc_bf16(
    const void* src,
    void* dst,
    int batch,
    int channels,
    int64_t hw,
    cudaStream_t stream) {
    if (batch <= 0 || channels <= 0 || hw <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    return static_cast<int>(launch_batched_transpose_bf16(
        src, dst, batch, static_cast<int64_t>(channels), hw, stream));
}

STRASSEN_EXPORT int nhwc_to_nchw_bf16(
    const void* src,
    void* dst,
    int batch,
    int channels,
    int64_t hw,
    cudaStream_t stream) {
    if (batch <= 0 || channels <= 0 || hw <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    return static_cast<int>(launch_batched_transpose_bf16(
        src, dst, batch, hw, static_cast<int64_t>(channels), stream));
}

STRASSEN_EXPORT int concat_channels_bf16(
    const void* a,
    const void* b,
    void* out,
    int batch,
    int c_a,
    int c_b,
    int64_t hw,
    cudaStream_t stream) {
    if (batch <= 0 || (c_a + c_b) <= 0 || hw <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = static_cast<int64_t>(batch) * (c_a + c_b) * hw;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    concat_channels_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(a),
        static_cast<const __nv_bfloat16*>(b),
        static_cast<__nv_bfloat16*>(out),
        batch,
        c_a,
        c_b,
        hw);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int nhwc_to_nchw_add_bias_f32(
    const void* src_nhwc,
    const void* bias,
    void* dst_nchw,
    int batch,
    int c_out,
    int h_out,
    int w_out,
    int h_out_start,
    int strip_h,
    cudaStream_t stream) {
    if (batch <= 0 || c_out <= 0 || h_out <= 0 || w_out <= 0 || strip_h <= 0
        || h_out_start < 0 || h_out_start + strip_h > h_out) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = static_cast<int64_t>(batch) * strip_h * w_out * c_out;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    nhwc_to_nchw_add_bias_f32_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const float*>(src_nhwc),
        static_cast<const float*>(bias),
        static_cast<float*>(dst_nchw),
        batch,
        c_out,
        h_out,
        w_out,
        h_out_start,
        strip_h);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int cast(
    const void* src,
    void* dst,
    int64_t count,
    int src_dtype,
    int dst_dtype,
    cudaStream_t stream) {
    // dtype codes: 0 = F32, 1 = BF16, 2 = FP16
    if (count < 0 || src_dtype < 0 || src_dtype > 2 || dst_dtype < 0 || dst_dtype > 2) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (count == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (src == nullptr || dst == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = grid_1d(count, kThreads);
    const int pair = src_dtype * 3 + dst_dtype;
    switch (pair) {
        case 0:  // F32 -> F32
            return strassen::launch(cast_kernel<float, float>, blocks, kThreads, stream,
                static_cast<const float*>(src), static_cast<float*>(dst), count);
        case 1:  // F32 -> BF16
            return strassen::launch(cast_kernel<float, __nv_bfloat16>, blocks, kThreads, stream,
                static_cast<const float*>(src), static_cast<__nv_bfloat16*>(dst), count);
        case 2:  // F32 -> FP16
            return strassen::launch(cast_kernel<float, __half>, blocks, kThreads, stream,
                static_cast<const float*>(src), static_cast<__half*>(dst), count);
        case 3:  // BF16 -> F32
            return strassen::launch(cast_kernel<__nv_bfloat16, float>, blocks, kThreads, stream,
                static_cast<const __nv_bfloat16*>(src), static_cast<float*>(dst), count);
        case 4:  // BF16 -> BF16
            return strassen::launch(cast_kernel<__nv_bfloat16, __nv_bfloat16>, blocks, kThreads, stream,
                static_cast<const __nv_bfloat16*>(src), static_cast<__nv_bfloat16*>(dst), count);
        case 5:  // BF16 -> FP16
            return strassen::launch(cast_kernel<__nv_bfloat16, __half>, blocks, kThreads, stream,
                static_cast<const __nv_bfloat16*>(src), static_cast<__half*>(dst), count);
        case 6:  // FP16 -> F32
            return strassen::launch(cast_kernel<__half, float>, blocks, kThreads, stream,
                static_cast<const __half*>(src), static_cast<float*>(dst), count);
        case 7:  // FP16 -> BF16
            return strassen::launch(cast_kernel<__half, __nv_bfloat16>, blocks, kThreads, stream,
                static_cast<const __half*>(src), static_cast<__nv_bfloat16*>(dst), count);
        case 8:  // FP16 -> FP16
            return strassen::launch(cast_kernel<__half, __half>, blocks, kThreads, stream,
                static_cast<const __half*>(src), static_cast<__half*>(dst), count);
        default:
            return static_cast<int>(cudaErrorInvalidValue);
    }
}

STRASSEN_EXPORT int copy_strided(
    const void* src,
    void* dst,
    int ndim,
    const int64_t* shape,
    const int64_t* strides,
    int elem_bytes,
    cudaStream_t stream) {
    if (ndim < 0 || ndim > kMaxCopyNdim
        || (elem_bytes != 1 && elem_bytes != 2 && elem_bytes != 4 && elem_bytes != 8)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (ndim > 0 && (shape == nullptr || strides == nullptr)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    StridedCopyDesc desc;
    int64_t total = 1;
    for (int d = 0; d < kMaxCopyNdim; ++d) {
        if (d < ndim) {
            if (shape[d] < 0 || strides[d] < 0) {
                return static_cast<int>(cudaErrorInvalidValue);
            }
            desc.shape[d] = shape[d];
            desc.strides[d] = strides[d];
            if (shape[d] == 0) {
                total = 0;
            } else if (total > 0) {
                if (total > INT64_MAX / shape[d]) {
                    return static_cast<int>(cudaErrorInvalidValue);
                }
                total *= shape[d];
            }
        } else {
            desc.shape[d] = 1;
            desc.strides[d] = 0;
        }
    }
    if (total == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (src == nullptr || dst == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = grid_1d(total, kThreads);
    switch (elem_bytes) {
        case 1:
            copy_strided_kernel<uint8_t><<<blocks, kThreads, 0, stream>>>(
                static_cast<const uint8_t*>(src),
                static_cast<uint8_t*>(dst),
                desc,
                ndim,
                total);
            break;
        case 2:
            copy_strided_kernel<uint16_t><<<blocks, kThreads, 0, stream>>>(
                static_cast<const uint16_t*>(src),
                static_cast<uint16_t*>(dst),
                desc,
                ndim,
                total);
            break;
        case 4:
            copy_strided_kernel<uint32_t><<<blocks, kThreads, 0, stream>>>(
                static_cast<const uint32_t*>(src),
                static_cast<uint32_t*>(dst),
                desc,
                ndim,
                total);
            break;
        case 8:
            copy_strided_kernel<uint64_t><<<blocks, kThreads, 0, stream>>>(
                static_cast<const uint64_t*>(src),
                static_cast<uint64_t*>(dst),
                desc,
                ndim,
                total);
            break;
        default:
            return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int pad_replicate_1d(
    const void* src,
    void* dst,
    int batch,
    int channels,
    int l_in,
    int pad_left,
    int pad_right,
    int elem_bytes,
    cudaStream_t stream) {
    if (batch <= 0 || channels <= 0 || l_in <= 0 || pad_left < 0 || pad_right < 0
        || (elem_bytes != 1 && elem_bytes != 2 && elem_bytes != 4 && elem_bytes != 8)
        || src == nullptr || dst == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t l_out_64 = static_cast<int64_t>(l_in) + pad_left + pad_right;
    if (l_out_64 <= 0 || l_out_64 > INT_MAX) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int l_out = static_cast<int>(l_out_64);
    const int64_t total = static_cast<int64_t>(batch) * channels * l_out;
    constexpr int kThreads = 256;
    const unsigned int blocks = grid_1d(total, kThreads);
    switch (elem_bytes) {
        case 1:
            pad_replicate_1d_kernel<uint8_t><<<blocks, kThreads, 0, stream>>>(
                static_cast<const uint8_t*>(src),
                static_cast<uint8_t*>(dst),
                batch, channels, l_in, pad_left, l_out);
            break;
        case 2:
            pad_replicate_1d_kernel<uint16_t><<<blocks, kThreads, 0, stream>>>(
                static_cast<const uint16_t*>(src),
                static_cast<uint16_t*>(dst),
                batch, channels, l_in, pad_left, l_out);
            break;
        case 4:
            pad_replicate_1d_kernel<uint32_t><<<blocks, kThreads, 0, stream>>>(
                static_cast<const uint32_t*>(src),
                static_cast<uint32_t*>(dst),
                batch, channels, l_in, pad_left, l_out);
            break;
        case 8:
            pad_replicate_1d_kernel<uint64_t><<<blocks, kThreads, 0, stream>>>(
                static_cast<const uint64_t*>(src),
                static_cast<uint64_t*>(dst),
                batch, channels, l_in, pad_left, l_out);
            break;
        default:
            return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int nlc_to_ncl_add_bias_f32(
    const float* y_t,
    const float* bias,
    float* out,
    int c_out,
    int l_out,
    int batch_idx,
    int c_out_start,
    int cout_g,
    int ox_start,
    int l_tile,
    cudaStream_t stream) {
    if (y_t == nullptr || out == nullptr || c_out <= 0 || l_out <= 0 || batch_idx < 0
        || c_out_start < 0 || cout_g <= 0 || c_out_start + cout_g > c_out
        || ox_start < 0 || l_tile <= 0 || ox_start + l_tile > l_out) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t tiles_y =
        (static_cast<int64_t>(l_tile) + kAudioTransTile - 1)
        / kAudioTransTile;
    const unsigned int gy = static_cast<unsigned int>(tiles_y < 65535 ? tiles_y : 65535);
    const dim3 grid(
        static_cast<unsigned int>((cout_g + kAudioTransTile - 1) / kAudioTransTile),
        gy,
        1u);
    const dim3 block(kAudioTransTile, kAudioTransRows, 1u);
    nlc_to_ncl_add_bias_kernel<<<grid, block, 0, stream>>>(
        y_t, bias, out, c_out, l_out, batch_idx, c_out_start, cout_g, ox_start, l_tile);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int ncl_to_nlc_f32(
    const float* x,
    float* x_t,
    int c_in,
    int l_in,
    int batch_idx,
    int c_in_start,
    int cin_g,
    cudaStream_t stream) {
    if (x == nullptr || x_t == nullptr || c_in <= 0 || l_in <= 0 || batch_idx < 0
        || c_in_start < 0 || cin_g <= 0 || c_in_start + cin_g > c_in) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const dim3 grid(
        static_cast<unsigned int>((l_in + kAudioTransTile - 1) / kAudioTransTile),
        static_cast<unsigned int>((cin_g + kAudioTransTile - 1) / kAudioTransTile),
        1u);
    const dim3 block(kAudioTransTile, kAudioTransRows, 1u);
    ncl_to_nlc_kernel<<<grid, block, 0, stream>>>(
        x, x_t, c_in, l_in, batch_idx, c_in_start, cin_g);
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
