// SPDX-License-Identifier: Apache-2.0
// Spatial and 1D resampling, pooling, and RGB8 conversion kernels.
// Compiled WITHOUT `--use_fast_math` (exact IEEE-754 float32 reductions).

#include "cuda_common.cuh"
#include "kernel_table.hpp"

using namespace strassen_kernels_detail;

namespace {

__global__ void upsample_nearest_2x_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int batch,
    int channels,
    int h_in,
    int w_in) {
    const int h_out = h_in * 2;
    const int w_out = w_in * 2;
    const int64_t total = static_cast<int64_t>(batch) * channels * h_out * w_out;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int ow = static_cast<int>(idx % w_out);
    int64_t tmp = idx / w_out;
    const int oh = static_cast<int>(tmp % h_out);
    const int64_t bc = tmp / h_out;
    const int ih = oh >> 1;
    const int iw = ow >> 1;
    dst[idx] = src[(bc * h_in + ih) * w_in + iw];
}

template <typename T>
__global__ void interpolate_bilinear_kernel(
    const T* __restrict__ src,
    T* __restrict__ dst,
    int batch,
    int channels,
    int in_h,
    int in_w,
    int out_h,
    int out_w,
    int align_corners) {
    const int64_t total = static_cast<int64_t>(batch) * channels * out_h * out_w;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int ox = static_cast<int>(idx % out_w);
    int64_t tmp = idx / out_w;
    const int oy = static_cast<int>(tmp % out_h);
    const int64_t plane = tmp / out_h;

    float sy;
    if (align_corners != 0) {
        sy = (out_h > 1)
            ? __fdiv_rn(static_cast<float>(oy) * static_cast<float>(in_h - 1),
                        static_cast<float>(out_h - 1))
            : 0.0f;
    } else {
        sy = __fdiv_rn((static_cast<float>(oy) + 0.5f) * static_cast<float>(in_h),
                       static_cast<float>(out_h))
            - 0.5f;
        sy = fminf(fmaxf(sy, 0.0f), static_cast<float>(in_h - 1));
    }

    float sx;
    if (align_corners != 0) {
        sx = (out_w > 1)
            ? __fdiv_rn(static_cast<float>(ox) * static_cast<float>(in_w - 1),
                        static_cast<float>(out_w - 1))
            : 0.0f;
    } else {
        sx = __fdiv_rn((static_cast<float>(ox) + 0.5f) * static_cast<float>(in_w),
                       static_cast<float>(out_w))
            - 0.5f;
        sx = fminf(fmaxf(sx, 0.0f), static_cast<float>(in_w - 1));
    }

    int y0 = static_cast<int>(floorf(sy));
    if (y0 >= in_h) y0 = in_h - 1;
    if (y0 < 0) y0 = 0;
    const int y1 = (y0 + 1 < in_h) ? (y0 + 1) : (in_h - 1);
    const float wy = sy - static_cast<float>(y0);

    int x0 = static_cast<int>(floorf(sx));
    if (x0 >= in_w) x0 = in_w - 1;
    if (x0 < 0) x0 = 0;
    const int x1 = (x0 + 1 < in_w) ? (x0 + 1) : (in_w - 1);
    const float wx = sx - static_cast<float>(x0);

    const int64_t s_base = plane * static_cast<int64_t>(in_h) * in_w;
    const float v00 = load_f32(src[s_base + static_cast<int64_t>(y0) * in_w + x0]);
    const float v01 = load_f32(src[s_base + static_cast<int64_t>(y0) * in_w + x1]);
    const float v10 = load_f32(src[s_base + static_cast<int64_t>(y1) * in_w + x0]);
    const float v11 = load_f32(src[s_base + static_cast<int64_t>(y1) * in_w + x1]);

    const float top = v00 * (1.0f - wx) + v01 * wx;
    const float bot = v10 * (1.0f - wx) + v11 * wx;
    dst[idx] = store_f32<T>(top * (1.0f - wy) + bot * wy);
}

__device__ __forceinline__ double bicubic_keys_weight_f64(double d) {
    // PyTorch `F.interpolate(..., mode="bicubic")` uses Keys cubic kernel with a = -0.75.
    constexpr double kA = -0.75;
    const double ad = fabs(d);
    if (ad <= 1.0) {
        return ((kA + 2.0) * ad - (kA + 3.0)) * ad * ad + 1.0;
    }
    if (ad < 2.0) {
        return ((kA * ad - 5.0 * kA) * ad + 8.0 * kA) * ad - 4.0 * kA;
    }
    return 0.0;
}

__device__ __forceinline__ int clamp_i32(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__device__ __forceinline__ void compute_bicubic_taps_1d(
    int o,
    int in_len,
    int out_len,
    int align_corners,
    int out_idx[4],
    float out_w[4]) {
    const double src = (align_corners != 0)
        ? ((out_len > 1)
               ? (static_cast<double>(o) * static_cast<double>(in_len - 1)
                  / static_cast<double>(out_len - 1))
               : 0.0)
        : ((static_cast<double>(o) + 0.5) * static_cast<double>(in_len)
               / static_cast<double>(out_len)
           - 0.5);
    const double base_d = floor(src);
    const int base = static_cast<int>(base_d);
    const double t = src - base_d;
    const int max_i = in_len - 1;
    out_idx[0] = clamp_i32(base - 1, 0, max_i);
    out_idx[1] = clamp_i32(base, 0, max_i);
    out_idx[2] = clamp_i32(base + 1, 0, max_i);
    out_idx[3] = clamp_i32(base + 2, 0, max_i);
    out_w[0] = static_cast<float>(bicubic_keys_weight_f64(t + 1.0));
    out_w[1] = static_cast<float>(bicubic_keys_weight_f64(t));
    out_w[2] = static_cast<float>(bicubic_keys_weight_f64(1.0 - t));
    out_w[3] = static_cast<float>(bicubic_keys_weight_f64(2.0 - t));
}

// Compact single-pass 4x4 separable-tap Keys bicubic interpolation on NCHW `[B, C, H_in, W_in]`.
// Zero scratch allocations, zero `cudaMalloc`, 100% CUDA Graph safe, 1.25 KiB static smem.
template <typename T>
__global__ void __launch_bounds__(256) interpolate_bicubic_kernel(
    const T* __restrict__ src,
    T* __restrict__ dst,
    int batch,
    int channels,
    int in_h,
    int in_w,
    int out_h,
    int out_w,
    int align_corners) {
    constexpr int kBlockX = 32;
    constexpr int kBlockY = 8;
    __shared__ int s_ix[kBlockX][4];
    __shared__ float s_wx[kBlockX][4];
    __shared__ int s_iy[kBlockY][4];
    __shared__ float s_wy[kBlockY][4];

    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int ox = static_cast<int>(blockIdx.x) * kBlockX + tx;
    const int oy = static_cast<int>(blockIdx.y) * kBlockY + ty;

    if (ty == 0 && ox < out_w) {
        compute_bicubic_taps_1d(ox, in_w, out_w, align_corners, s_ix[tx], s_wx[tx]);
    }
    if (ty == 1 && tx < kBlockY) {
        const int y_o = static_cast<int>(blockIdx.y) * kBlockY + tx;
        if (y_o < out_h) {
            compute_bicubic_taps_1d(y_o, in_h, out_h, align_corners, s_iy[tx], s_wy[tx]);
        }
    }
    __syncthreads();

    if (ox >= out_w || oy >= out_h) {
        return;
    }

    const int ix0 = s_ix[tx][0];
    const int ix1 = s_ix[tx][1];
    const int ix2 = s_ix[tx][2];
    const int ix3 = s_ix[tx][3];
    const float wx0 = s_wx[tx][0];
    const float wx1 = s_wx[tx][1];
    const float wx2 = s_wx[tx][2];
    const float wx3 = s_wx[tx][3];

    const int64_t iy0_off = static_cast<int64_t>(s_iy[ty][0]) * in_w;
    const int64_t iy1_off = static_cast<int64_t>(s_iy[ty][1]) * in_w;
    const int64_t iy2_off = static_cast<int64_t>(s_iy[ty][2]) * in_w;
    const int64_t iy3_off = static_cast<int64_t>(s_iy[ty][3]) * in_w;
    const float wy0 = s_wy[ty][0];
    const float wy1 = s_wy[ty][1];
    const float wy2 = s_wy[ty][2];
    const float wy3 = s_wy[ty][3];

    const int64_t total_planes = static_cast<int64_t>(batch) * channels;
    const int64_t in_plane = static_cast<int64_t>(in_h) * in_w;
    const int64_t out_plane = static_cast<int64_t>(out_h) * out_w;
    const int64_t out_off = static_cast<int64_t>(oy) * out_w + ox;

    for (int64_t plane = static_cast<int64_t>(blockIdx.z);
         plane < total_planes;
         plane += static_cast<int64_t>(gridDim.z)) {
        const T* sp = src + plane * in_plane;
        const T* r0 = sp + iy0_off;
        const T* r1 = sp + iy1_off;
        const T* r2 = sp + iy2_off;
        const T* r3 = sp + iy3_off;

        const float h0 = load_f32(r0[ix0]) * wx0 + load_f32(r0[ix1]) * wx1
                       + load_f32(r0[ix2]) * wx2 + load_f32(r0[ix3]) * wx3;
        const float h1 = load_f32(r1[ix0]) * wx0 + load_f32(r1[ix1]) * wx1
                       + load_f32(r1[ix2]) * wx2 + load_f32(r1[ix3]) * wx3;
        const float h2 = load_f32(r2[ix0]) * wx0 + load_f32(r2[ix1]) * wx1
                       + load_f32(r2[ix2]) * wx2 + load_f32(r2[ix3]) * wx3;
        const float h3 = load_f32(r3[ix0]) * wx0 + load_f32(r3[ix1]) * wx1
                       + load_f32(r3[ix2]) * wx2 + load_f32(r3[ix3]) * wx3;

        const float val = h0 * wy0 + h1 * wy1 + h2 * wy2 + h3 * wy3;
        dst[plane * out_plane + out_off] = store_f32<T>(val);
    }
}

__device__ __forceinline__ uint8_t norm_neg1_pos1_to_u8(float v) {
    if (!(v == v)) {
        return 0u;
    }
    const float s = roundf(__fmul_rn(__fadd_rn(v, 1.0f), 127.5f));
    const float c = fminf(fmaxf(s, 0.0f), 255.0f);
    return static_cast<uint8_t>(static_cast<int>(c));
}

// Convert NCHW `[B, 3, H, W]` in `[-1, 1]` directly to interleaved RGB8 `[B, H, W, 3]`,
// matching Rust `((v + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8` bit-for-bit across
// all 65,536 BF16 patterns and halving PCIe D2H readback vs BF16.
template <typename T>
__global__ void __launch_bounds__(256) nchw_to_rgb8_neg1_pos1_kernel(
    const T* __restrict__ src,
    uint8_t* __restrict__ dst,
    int batch,
    int64_t hw) {
    const int64_t total_px = static_cast<int64_t>(batch) * hw;
    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t px = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         px < total_px;
         px += stride) {
        const int64_t b = px / hw;
        const int64_t pos = px - b * hw;
        const int64_t base = b * 3 * hw + pos;
        const uint8_t r = norm_neg1_pos1_to_u8(load_f32(src[base]));
        const uint8_t g = norm_neg1_pos1_to_u8(load_f32(src[base + hw]));
        const uint8_t bl = norm_neg1_pos1_to_u8(load_f32(src[base + 2 * hw]));
        uint8_t* out_px = dst + px * 3;
        out_px[0] = r;
        out_px[1] = g;
        out_px[2] = bl;
    }
}

template <typename T>
__global__ void global_avg_pool2d_kernel(
    const T* __restrict__ x,
    T* __restrict__ out,
    int batch,
    int channels,
    int64_t hw) {
    __shared__ float smem[32];
    const int plane = static_cast<int>(blockIdx.x);
    if (plane >= batch * channels) {
        return;
    }
    const T* src = x + static_cast<int64_t>(plane) * hw;
    float sum = 0.0f;
    for (int64_t i = threadIdx.x; i < hw; i += blockDim.x) {
        sum += load_f32(src[i]);
    }
    const float total_sum = block_reduce_sum(sum, smem);
    if (threadIdx.x == 0) {
        out[plane] = store_f32<T>(__fdiv_rn(total_sum, static_cast<float>(hw)));
    }
}

__global__ void upsample_1d_sinc_kernel(
    const float* __restrict__ x,
    const float* __restrict__ filter,
    float* __restrict__ out,
    int batch,
    int channels,
    int l_in,
    int filter_len,
    int ratio,
    int pad,
    int trim_left,
    int l_out) {
    const int64_t total = static_cast<int64_t>(batch) * channels * l_out;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t l_pad = static_cast<int64_t>(l_in) + 2LL * pad;
    const float scale = static_cast<float>(ratio);

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int ox = static_cast<int>(idx % l_out);
        const int64_t bc = idx / l_out;
        const float* x_row = x + bc * static_cast<int64_t>(l_in);

        const int64_t ox_full = static_cast<int64_t>(ox) + trim_left;
        float acc = 0.0f;
        for (int ki = 0; ki < filter_len; ++ki) {
            const int64_t num = ox_full - ki;
            if (num < 0 || (num % ratio) != 0) {
                continue;
            }
            const int64_t ix_pad = num / ratio;
            if (ix_pad >= l_pad) {
                continue;
            }
            int64_t ix = ix_pad - pad;
            if (ix < 0) {
                ix = 0;
            } else if (ix >= l_in) {
                ix = l_in - 1;
            }
            acc = fmaf(x_row[ix], filter[ki], acc);
        }
        out[idx] = acc * scale;
    }
}

__global__ void downsample_1d_sinc_kernel(
    const float* __restrict__ x,
    const float* __restrict__ filter,
    float* __restrict__ out,
    int batch,
    int channels,
    int l_in,
    int filter_len,
    int ratio,
    int pad_left,
    int l_out) {
    const int64_t total = static_cast<int64_t>(batch) * channels * l_out;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int ox = static_cast<int>(idx % l_out);
        const int64_t bc = idx / l_out;
        const float* x_row = x + bc * static_cast<int64_t>(l_in);

        const int64_t base_ix = static_cast<int64_t>(ox) * ratio - pad_left;
        float acc = 0.0f;
        for (int ki = 0; ki < filter_len; ++ki) {
            int64_t ix = base_ix + ki;
            if (ix < 0) {
                ix = 0;
            } else if (ix >= l_in) {
                ix = l_in - 1;
            }
            acc = fmaf(x_row[ix], filter[ki], acc);
        }
        out[idx] = acc;
    }
}

}  // namespace

extern "C" {

STRASSEN_EXPORT int upsample_nearest_2x_bf16(
    const void* src,
    void* dst,
    int batch,
    int channels,
    int h_in,
    int w_in,
    cudaStream_t stream) {
    if (batch <= 0 || channels <= 0 || h_in <= 0 || w_in <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = static_cast<int64_t>(batch) * channels * (h_in * 2) * (w_in * 2);
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    upsample_nearest_2x_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src),
        static_cast<__nv_bfloat16*>(dst),
        batch,
        channels,
        h_in,
        w_in);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int interpolate_bilinear_bf16(
    const void* src,
    void* dst,
    int batch,
    int channels,
    int in_h,
    int in_w,
    int out_h,
    int out_w,
    int align_corners,
    cudaStream_t stream) {
    if (batch <= 0 || channels <= 0 || in_h <= 0 || in_w <= 0 || out_h <= 0 || out_w <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = static_cast<int64_t>(batch) * channels * out_h * out_w;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    interpolate_bilinear_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src),
        static_cast<__nv_bfloat16*>(dst),
        batch, channels, in_h, in_w, out_h, out_w, align_corners);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int interpolate_bilinear_f16(
    const void* src,
    void* dst,
    int batch,
    int channels,
    int in_h,
    int in_w,
    int out_h,
    int out_w,
    int align_corners,
    cudaStream_t stream) {
    if (batch <= 0 || channels <= 0 || in_h <= 0 || in_w <= 0 || out_h <= 0 || out_w <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = static_cast<int64_t>(batch) * channels * out_h * out_w;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    interpolate_bilinear_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __half*>(src),
        static_cast<__half*>(dst),
        batch, channels, in_h, in_w, out_h, out_w, align_corners);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int interpolate_bilinear_f32(
    const void* src,
    void* dst,
    int batch,
    int channels,
    int in_h,
    int in_w,
    int out_h,
    int out_w,
    int align_corners,
    cudaStream_t stream) {
    if (batch <= 0 || channels <= 0 || in_h <= 0 || in_w <= 0 || out_h <= 0 || out_w <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = static_cast<int64_t>(batch) * channels * out_h * out_w;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    interpolate_bilinear_kernel<float><<<blocks, kThreads, 0, stream>>>(
        static_cast<const float*>(src),
        static_cast<float*>(dst),
        batch, channels, in_h, in_w, out_h, out_w, align_corners);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int interpolate_bicubic_bf16(
    const void* src,
    void* dst,
    int batch,
    int channels,
    int in_h,
    int in_w,
    int out_h,
    int out_w,
    int align_corners,
    cudaStream_t stream) {
    if (batch <= 0 || channels <= 0 || in_h <= 0 || in_w <= 0 || out_h <= 0 || out_w <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (src == nullptr || dst == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const dim3 block(32u, 8u, 1u);
    const int64_t planes = static_cast<int64_t>(batch) * channels;
    const unsigned int gz = static_cast<unsigned int>(planes > 65535 ? 65535 : planes);
    const dim3 grid(
        static_cast<unsigned int>((out_w + 31) / 32),
        static_cast<unsigned int>((out_h + 7) / 8),
        gz);
    interpolate_bicubic_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src),
        static_cast<__nv_bfloat16*>(dst),
        batch, channels, in_h, in_w, out_h, out_w, align_corners);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int interpolate_bicubic_f16(
    const void* src,
    void* dst,
    int batch,
    int channels,
    int in_h,
    int in_w,
    int out_h,
    int out_w,
    int align_corners,
    cudaStream_t stream) {
    if (batch <= 0 || channels <= 0 || in_h <= 0 || in_w <= 0 || out_h <= 0 || out_w <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (src == nullptr || dst == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const dim3 block(32u, 8u, 1u);
    const int64_t planes = static_cast<int64_t>(batch) * channels;
    const unsigned int gz = static_cast<unsigned int>(planes > 65535 ? 65535 : planes);
    const dim3 grid(
        static_cast<unsigned int>((out_w + 31) / 32),
        static_cast<unsigned int>((out_h + 7) / 8),
        gz);
    interpolate_bicubic_kernel<__half><<<grid, block, 0, stream>>>(
        static_cast<const __half*>(src),
        static_cast<__half*>(dst),
        batch, channels, in_h, in_w, out_h, out_w, align_corners);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int interpolate_bicubic_f32(
    const void* src,
    void* dst,
    int batch,
    int channels,
    int in_h,
    int in_w,
    int out_h,
    int out_w,
    int align_corners,
    cudaStream_t stream) {
    if (batch <= 0 || channels <= 0 || in_h <= 0 || in_w <= 0 || out_h <= 0 || out_w <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (src == nullptr || dst == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const dim3 block(32u, 8u, 1u);
    const int64_t planes = static_cast<int64_t>(batch) * channels;
    const unsigned int gz = static_cast<unsigned int>(planes > 65535 ? 65535 : planes);
    const dim3 grid(
        static_cast<unsigned int>((out_w + 31) / 32),
        static_cast<unsigned int>((out_h + 7) / 8),
        gz);
    interpolate_bicubic_kernel<float><<<grid, block, 0, stream>>>(
        static_cast<const float*>(src),
        static_cast<float*>(dst),
        batch, channels, in_h, in_w, out_h, out_w, align_corners);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int nchw_to_rgb8_bf16(
    const void* src,
    void* dst,
    int batch,
    int64_t hw,
    cudaStream_t stream) {
    if (batch < 0 || hw < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (batch == 0 || hw == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (src == nullptr || dst == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int kThreads = 256;
    const int64_t total_px = static_cast<int64_t>(batch) * hw;
    const int64_t raw_blocks = (total_px + kThreads - 1) / kThreads;
    const unsigned int blocks = static_cast<unsigned int>(raw_blocks > 65535 ? 65535 : raw_blocks);
    nchw_to_rgb8_neg1_pos1_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src),
        static_cast<uint8_t*>(dst),
        batch, hw);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int nchw_to_rgb8_f16(
    const void* src,
    void* dst,
    int batch,
    int64_t hw,
    cudaStream_t stream) {
    if (batch < 0 || hw < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (batch == 0 || hw == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (src == nullptr || dst == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int kThreads = 256;
    const int64_t total_px = static_cast<int64_t>(batch) * hw;
    const int64_t raw_blocks = (total_px + kThreads - 1) / kThreads;
    const unsigned int blocks = static_cast<unsigned int>(raw_blocks > 65535 ? 65535 : raw_blocks);
    nchw_to_rgb8_neg1_pos1_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __half*>(src),
        static_cast<uint8_t*>(dst),
        batch, hw);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int nchw_to_rgb8_f32(
    const void* src,
    void* dst,
    int batch,
    int64_t hw,
    cudaStream_t stream) {
    if (batch < 0 || hw < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (batch == 0 || hw == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (src == nullptr || dst == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int kThreads = 256;
    const int64_t total_px = static_cast<int64_t>(batch) * hw;
    const int64_t raw_blocks = (total_px + kThreads - 1) / kThreads;
    const unsigned int blocks = static_cast<unsigned int>(raw_blocks > 65535 ? 65535 : raw_blocks);
    nchw_to_rgb8_neg1_pos1_kernel<float><<<blocks, kThreads, 0, stream>>>(
        static_cast<const float*>(src),
        static_cast<uint8_t*>(dst),
        batch, hw);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int global_avg_pool2d_bf16(
    const void* x,
    void* out,
    int batch,
    int channels,
    int64_t hw,
    cudaStream_t stream) {
    if (batch <= 0 || channels <= 0 || hw <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>(batch * channels);
    global_avg_pool2d_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<__nv_bfloat16*>(out),
        batch, channels, hw);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int global_avg_pool2d_f16(
    const void* x,
    void* out,
    int batch,
    int channels,
    int64_t hw,
    cudaStream_t stream) {
    if (batch <= 0 || channels <= 0 || hw <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>(batch * channels);
    global_avg_pool2d_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __half*>(x),
        static_cast<__half*>(out),
        batch, channels, hw);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int global_avg_pool2d_f32(
    const void* x,
    void* out,
    int batch,
    int channels,
    int64_t hw,
    cudaStream_t stream) {
    if (batch <= 0 || channels <= 0 || hw <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>(batch * channels);
    global_avg_pool2d_kernel<float><<<blocks, kThreads, 0, stream>>>(
        static_cast<const float*>(x),
        static_cast<float*>(out),
        batch, channels, hw);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int resample_1d_sinc_f32(
    const float* x,
    const float* filter,
    float* out,
    int batch,
    int channels,
    int l_in,
    int filter_len,
    int ratio,
    int upsample,
    cudaStream_t stream) {
    if (x == nullptr || filter == nullptr || out == nullptr
        || batch <= 0 || channels <= 0 || l_in <= 0 || filter_len <= 0 || ratio <= 0
        || (upsample != 0 && upsample != 1)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int kThreads = 256;
    if (upsample != 0) {
        if (filter_len < ratio) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        const int64_t l_out_64 = static_cast<int64_t>(l_in) * ratio;
        if (l_out_64 <= 0 || l_out_64 > INT_MAX) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        const int l_out = static_cast<int>(l_out_64);
        const int pad = filter_len / ratio - 1;
        const int trim_left = pad * ratio + (filter_len - ratio) / 2;
        const int64_t total = static_cast<int64_t>(batch) * channels * l_out;
        const unsigned int blocks = grid_1d(total, kThreads);
        upsample_1d_sinc_kernel<<<blocks, kThreads, 0, stream>>>(
            x, filter, out, batch, channels, l_in, filter_len, ratio, pad, trim_left, l_out);
    } else {
        const int even = ((filter_len & 1) == 0) ? 1 : 0;
        const int pad_left = filter_len / 2 - even;
        const int l_out = (l_in - 1) / ratio + 1;
        const int64_t total = static_cast<int64_t>(batch) * channels * l_out;
        const unsigned int blocks = grid_1d(total, kThreads);
        downsample_1d_sinc_kernel<<<blocks, kThreads, 0, stream>>>(
            x, filter, out, batch, channels, l_in, filter_len, ratio, pad_left, l_out);
    }
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
