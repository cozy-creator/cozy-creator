// SPDX-License-Identifier: Apache-2.0
// 2D convolution support kernels (strip-tiled im2col, depthwise Conv2d, deformable im2col).
// Compiled WITHOUT `--use_fast_math` (exact IEEE-754 float32 reductions).

#include "cuda_common.cuh"
#include "kernel_table.hpp"

using namespace strassen_kernels_detail;

namespace {

template <typename T>
__global__ void __launch_bounds__(256) im2col_kernel(
    const T* __restrict__ x,
    T* __restrict__ col,
    int batch,
    int c_in,
    int h_in,
    int w_in,
    int k_h,
    int k_w,
    int pad_h,
    int pad_w,
    int stride_h,
    int stride_w,
    int w_out,
    int h_out_start,
    int strip_h) {
    const int k_dim = c_in * k_h * k_w;
    const int64_t m_rows = static_cast<int64_t>(batch) * strip_h * w_out;
    const int64_t total = m_rows * k_dim;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const int k = static_cast<int>(idx % k_dim);
    const int64_t m = idx / k_dim;

    const int kw = k % k_w;
    const int tmp_k = k / k_w;
    const int kh = tmp_k % k_h;
    const int c = tmp_k / k_h;

    const int ow = static_cast<int>(m % w_out);
    const int64_t tmp_m = m / w_out;
    const int sh = static_cast<int>(tmp_m % strip_h);
    const int b = static_cast<int>(tmp_m / strip_h);

    const int oh = h_out_start + sh;
    const int ih = oh * stride_h - pad_h + kh;
    const int iw = ow * stride_w - pad_w + kw;

    if (ih >= 0 && ih < h_in && iw >= 0 && iw < w_in) {
        const int64_t x_idx =
            ((static_cast<int64_t>(b) * c_in + c) * h_in + ih) * w_in + iw;
        col[idx] = x[x_idx];
    } else {
        col[idx] = store_f32<T>(0.0f);
    }
}

__global__ void im2col_f32_kernel(
    const float* __restrict__ x,
    float* __restrict__ col,
    int batch,
    int c_in,
    int h_in,
    int w_in,
    int k_h,
    int k_w,
    int pad_h,
    int pad_w,
    int stride_h,
    int stride_w,
    int dil_h,
    int dil_w,
    int w_out,
    int h_out_start,
    int strip_h) {
    const int k_dim = c_in * k_h * k_w;
    const int64_t m_rows = static_cast<int64_t>(batch) * strip_h * w_out;
    const int64_t total = m_rows * k_dim;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const int k = static_cast<int>(idx % k_dim);
    const int64_t m = idx / k_dim;

    const int kw = k % k_w;
    const int tmp_k = k / k_w;
    const int kh = tmp_k % k_h;
    const int c = tmp_k / k_h;

    const int ow = static_cast<int>(m % w_out);
    const int64_t tmp_m = m / w_out;
    const int sh = static_cast<int>(tmp_m % strip_h);
    const int b = static_cast<int>(tmp_m / strip_h);

    const int oh = h_out_start + sh;
    const int ih = oh * stride_h - pad_h + kh * dil_h;
    const int iw = ow * stride_w - pad_w + kw * dil_w;

    if (ih >= 0 && ih < h_in && iw >= 0 && iw < w_in) {
        const int64_t x_idx =
            ((static_cast<int64_t>(b) * c_in + c) * h_in + ih) * w_in + iw;
        col[idx] = x[x_idx];
    } else {
        col[idx] = 0.0f;
    }
}

template <typename T>
__global__ void conv2d_depthwise_kernel(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    const T* __restrict__ bias,
    T* __restrict__ out,
    int batch,
    int channels,
    int h_in,
    int w_in,
    int k_h,
    int k_w,
    int pad_h,
    int pad_w,
    int stride_h,
    int stride_w,
    int dil_h,
    int dil_w,
    int h_out,
    int w_out) {
    const int64_t total = static_cast<int64_t>(batch) * channels * h_out * w_out;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int ow = static_cast<int>(idx % w_out);
    int64_t tmp = idx / w_out;
    const int oh = static_cast<int>(tmp % h_out);
    tmp /= h_out;
    const int c = static_cast<int>(tmp % channels);
    const int b = static_cast<int>(tmp / channels);

    const int64_t in_plane = (static_cast<int64_t>(b) * channels + c) * h_in * w_in;
    const int64_t w_base = static_cast<int64_t>(c) * k_h * k_w;

    float acc = (bias != nullptr) ? load_f32(bias[c]) : 0.0f;
    for (int ky = 0; ky < k_h; ++ky) {
        const int ih = oh * stride_h - pad_h + ky * dil_h;
        if (ih < 0 || ih >= h_in) {
            continue;
        }
        const int64_t row_off = in_plane + static_cast<int64_t>(ih) * w_in;
        const int64_t wk_row = w_base + static_cast<int64_t>(ky) * k_w;
        for (int kx = 0; kx < k_w; ++kx) {
            const int iw = ow * stride_w - pad_w + kx * dil_w;
            if (iw >= 0 && iw < w_in) {
                acc = fmaf(load_f32(x[row_off + iw]), load_f32(weight[wk_row + kx]), acc);
            }
        }
    }
    out[idx] = store_f32<T>(acc);
}

// ============================================================================
// 10. Shared Vision Kernels (BiRefNet BF16 + DAT2 FP32):
//     Deformable im2col, Windowed Attention, Window Partition/Unpartition,
//     Unary activations, Eval BatchNorm2d, Bilinear Resize, Spatial Gate,
//     AdaptiveAvgPool2d(1x1), Elementwise Mul, L2 Norm, Scaled Softmax, AIM Fuse
// ============================================================================

template <typename T>
__global__ void deformable_im2col_kernel(
    const T* __restrict__ input,
    const T* __restrict__ offset,
    const T* __restrict__ mask,
    T* __restrict__ col,
    int batch,
    int c_in,
    int h_in,
    int w_in,
    int k_h,
    int k_w,
    int pad_h,
    int pad_w,
    int stride_h,
    int stride_w,
    int dil_h,
    int dil_w,
    int offset_groups,
    int h_out,
    int w_out,
    int h_out_start,
    int strip_h) {
    const int k_area = k_h * k_w;
    const int k_dim = c_in * k_area;
    const int64_t m_rows = static_cast<int64_t>(batch) * strip_h * w_out;
    const int64_t total = m_rows * k_dim;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const int k = static_cast<int>(idx % k_dim);
    const int64_t m = idx / k_dim;
    const int k_idx = k % k_area;
    const int c = k / k_area;
    const int kx = k_idx % k_w;
    const int ky = k_idx / k_w;

    const int ow = static_cast<int>(m % w_out);
    const int64_t tmp_m = m / w_out;
    const int sh = static_cast<int>(tmp_m % strip_h);
    const int b = static_cast<int>(tmp_m / strip_h);
    const int oh = h_out_start + sh;

    const int c_in_per_off_group = c_in / offset_groups;
    const int off_g = c / c_in_per_off_group;
    const int64_t out_hw = static_cast<int64_t>(h_out) * w_out;
    const int64_t pos = static_cast<int64_t>(oh) * w_out + ow;

    const int off_c = 2 * offset_groups * k_area;
    const int off_y_ch = 2 * (off_g * k_area + k_idx);
    const int64_t off_y_idx = (static_cast<int64_t>(b) * off_c + off_y_ch) * out_hw + pos;
    const int64_t off_x_idx = off_y_idx + out_hw;

    const float h_im =
        static_cast<float>(oh * stride_h - pad_h + ky * dil_h) + load_f32(offset[off_y_idx]);
    const float w_im =
        static_cast<float>(ow * stride_w - pad_w + kx * dil_w) + load_f32(offset[off_x_idx]);

    float val = 0.0f;
    if (isfinite(h_im) && isfinite(w_im)
        && h_im > -1.0f && h_im < static_cast<float>(h_in)
        && w_im > -1.0f && w_im < static_cast<float>(w_in)) {
        const int h_low = static_cast<int>(floorf(h_im));
        const int w_low = static_cast<int>(floorf(w_im));
        const int h_high = h_low + 1;
        const int w_high = w_low + 1;
        const float lh = h_im - static_cast<float>(h_low);
        const float lw = w_im - static_cast<float>(w_low);
        const float hh = 1.0f - lh;
        const float hw = 1.0f - lw;

        const int64_t plane_base = (static_cast<int64_t>(b) * c_in + c) * h_in * w_in;
        const float v1 = (h_low >= 0 && w_low >= 0 && h_low < h_in && w_low < w_in)
            ? load_f32(input[plane_base + static_cast<int64_t>(h_low) * w_in + w_low])
            : 0.0f;
        const float v2 = (h_low >= 0 && w_high >= 0 && h_low < h_in && w_high < w_in)
            ? load_f32(input[plane_base + static_cast<int64_t>(h_low) * w_in + w_high])
            : 0.0f;
        const float v3 = (h_high >= 0 && w_low >= 0 && h_high < h_in && w_low < w_in)
            ? load_f32(input[plane_base + static_cast<int64_t>(h_high) * w_in + w_low])
            : 0.0f;
        const float v4 = (h_high >= 0 && w_high >= 0 && h_high < h_in && w_high < w_in)
            ? load_f32(input[plane_base + static_cast<int64_t>(h_high) * w_in + w_high])
            : 0.0f;
        val = (hh * hw) * v1 + (hh * lw) * v2 + (lh * hw) * v3 + (lh * lw) * v4;
    }

    if (mask != nullptr) {
        const int mask_c = offset_groups * k_area;
        const int mask_ch = off_g * k_area + k_idx;
        const int64_t mask_idx = (static_cast<int64_t>(b) * mask_c + mask_ch) * out_hw + pos;
        val *= load_f32(mask[mask_idx]);
    }

    col[idx] = store_f32<T>(val);
}

}  // namespace

extern "C" {

STRASSEN_EXPORT int im2col_bf16(
    const void* x,
    void* col,
    int batch,
    int c_in,
    int h_in,
    int w_in,
    int k_h,
    int k_w,
    int pad_h,
    int pad_w,
    int stride_h,
    int stride_w,
    int h_out_start,
    int strip_h,
    cudaStream_t stream) {
    if (batch <= 0 || c_in <= 0 || h_in <= 0 || w_in <= 0 || k_h <= 0 || k_w <= 0
        || stride_h <= 0 || stride_w <= 0 || strip_h <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int w_out = (w_in + 2 * pad_w - k_w) / stride_w + 1;
    if (w_out <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total =
        static_cast<int64_t>(batch) * strip_h * w_out * c_in * k_h * k_w;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    im2col_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<__nv_bfloat16*>(col),
        batch,
        c_in,
        h_in,
        w_in,
        k_h,
        k_w,
        pad_h,
        pad_w,
        stride_h,
        stride_w,
        w_out,
        h_out_start,
        strip_h);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int im2col_f16(
    const void* x,
    void* col,
    int batch,
    int c_in,
    int h_in,
    int w_in,
    int k_h,
    int k_w,
    int pad_h,
    int pad_w,
    int stride_h,
    int stride_w,
    int h_out_start,
    int strip_h,
    cudaStream_t stream) {
    if (batch <= 0 || c_in <= 0 || h_in <= 0 || w_in <= 0 || k_h <= 0 || k_w <= 0
        || stride_h <= 0 || stride_w <= 0 || strip_h <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int w_out = (w_in + 2 * pad_w - k_w) / stride_w + 1;
    if (w_out <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total =
        static_cast<int64_t>(batch) * strip_h * w_out * c_in * k_h * k_w;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    im2col_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __half*>(x),
        static_cast<__half*>(col),
        batch,
        c_in,
        h_in,
        w_in,
        k_h,
        k_w,
        pad_h,
        pad_w,
        stride_h,
        stride_w,
        w_out,
        h_out_start,
        strip_h);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int im2col_f32(
    const void* x,
    void* col,
    int batch,
    int c_in,
    int h_in,
    int w_in,
    int k_h,
    int k_w,
    int pad_h,
    int pad_w,
    int stride_h,
    int stride_w,
    int dil_h,
    int dil_w,
    int h_out_start,
    int strip_h,
    cudaStream_t stream) {
    if (batch <= 0 || c_in <= 0 || h_in <= 0 || w_in <= 0 || k_h <= 0 || k_w <= 0
        || stride_h <= 0 || stride_w <= 0 || dil_h <= 0 || dil_w <= 0 || strip_h <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int eff_kw = dil_w * (k_w - 1) + 1;
    const int w_out = (w_in + 2 * pad_w - eff_kw) / stride_w + 1;
    if (w_out <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total =
        static_cast<int64_t>(batch) * strip_h * w_out * c_in * k_h * k_w;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    im2col_f32_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const float*>(x),
        static_cast<float*>(col),
        batch,
        c_in,
        h_in,
        w_in,
        k_h,
        k_w,
        pad_h,
        pad_w,
        stride_h,
        stride_w,
        dil_h,
        dil_w,
        w_out,
        h_out_start,
        strip_h);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int conv2d_depthwise_bf16(
    const void* x,
    const void* weight,
    const void* bias,
    void* out,
    int batch,
    int channels,
    int h_in,
    int w_in,
    int k_h,
    int k_w,
    int pad_h,
    int pad_w,
    int stride_h,
    int stride_w,
    int dil_h,
    int dil_w,
    cudaStream_t stream) {
    if (batch <= 0 || channels <= 0 || h_in <= 0 || w_in <= 0 || k_h <= 0 || k_w <= 0
        || stride_h <= 0 || stride_w <= 0 || dil_h <= 0 || dil_w <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int eff_kh = dil_h * (k_h - 1) + 1;
    const int eff_kw = dil_w * (k_w - 1) + 1;
    const int h_out = (h_in + 2 * pad_h - eff_kh) / stride_h + 1;
    const int w_out = (w_in + 2 * pad_w - eff_kw) / stride_w + 1;
    if (h_out <= 0 || w_out <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = static_cast<int64_t>(batch) * channels * h_out * w_out;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    conv2d_depthwise_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(weight),
        static_cast<const __nv_bfloat16*>(bias),
        static_cast<__nv_bfloat16*>(out),
        batch, channels, h_in, w_in, k_h, k_w, pad_h, pad_w, stride_h, stride_w, dil_h, dil_w, h_out, w_out);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int conv2d_depthwise_f16(
    const void* x,
    const void* weight,
    const void* bias,
    void* out,
    int batch,
    int channels,
    int h_in,
    int w_in,
    int k_h,
    int k_w,
    int pad_h,
    int pad_w,
    int stride_h,
    int stride_w,
    int dil_h,
    int dil_w,
    cudaStream_t stream) {
    if (batch <= 0 || channels <= 0 || h_in <= 0 || w_in <= 0 || k_h <= 0 || k_w <= 0
        || stride_h <= 0 || stride_w <= 0 || dil_h <= 0 || dil_w <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int eff_kh = dil_h * (k_h - 1) + 1;
    const int eff_kw = dil_w * (k_w - 1) + 1;
    const int h_out = (h_in + 2 * pad_h - eff_kh) / stride_h + 1;
    const int w_out = (w_in + 2 * pad_w - eff_kw) / stride_w + 1;
    if (h_out <= 0 || w_out <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = static_cast<int64_t>(batch) * channels * h_out * w_out;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    conv2d_depthwise_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __half*>(x),
        static_cast<const __half*>(weight),
        static_cast<const __half*>(bias),
        static_cast<__half*>(out),
        batch, channels, h_in, w_in, k_h, k_w, pad_h, pad_w, stride_h, stride_w, dil_h, dil_w, h_out, w_out);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int conv2d_depthwise_f32(
    const void* x,
    const void* weight,
    const void* bias,
    void* out,
    int batch,
    int channels,
    int h_in,
    int w_in,
    int k_h,
    int k_w,
    int pad_h,
    int pad_w,
    int stride_h,
    int stride_w,
    int dil_h,
    int dil_w,
    cudaStream_t stream) {
    if (batch <= 0 || channels <= 0 || h_in <= 0 || w_in <= 0 || k_h <= 0 || k_w <= 0
        || stride_h <= 0 || stride_w <= 0 || dil_h <= 0 || dil_w <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int eff_kh = dil_h * (k_h - 1) + 1;
    const int eff_kw = dil_w * (k_w - 1) + 1;
    const int h_out = (h_in + 2 * pad_h - eff_kh) / stride_h + 1;
    const int w_out = (w_in + 2 * pad_w - eff_kw) / stride_w + 1;
    if (h_out <= 0 || w_out <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = static_cast<int64_t>(batch) * channels * h_out * w_out;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    conv2d_depthwise_kernel<float><<<blocks, kThreads, 0, stream>>>(
        static_cast<const float*>(x),
        static_cast<const float*>(weight),
        static_cast<const float*>(bias),
        static_cast<float*>(out),
        batch, channels, h_in, w_in, k_h, k_w, pad_h, pad_w, stride_h, stride_w, dil_h, dil_w, h_out, w_out);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int deformable_im2col_bf16(
    const void* input,
    const void* offset,
    const void* mask,
    void* col,
    int batch,
    int c_in,
    int h_in,
    int w_in,
    int k_h,
    int k_w,
    int pad_h,
    int pad_w,
    int stride_h,
    int stride_w,
    int dil_h,
    int dil_w,
    int offset_groups,
    int h_out,
    int w_out,
    int h_out_start,
    int strip_h,
    cudaStream_t stream) {
    if (batch <= 0 || c_in <= 0 || h_in <= 0 || w_in <= 0 || k_h <= 0 || k_w <= 0
        || stride_h <= 0 || stride_w <= 0 || dil_h <= 0 || dil_w <= 0
        || offset_groups <= 0 || (c_in % offset_groups) != 0
        || h_out <= 0 || w_out <= 0 || strip_h <= 0
        || h_out_start < 0 || h_out_start + strip_h > h_out) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = static_cast<int64_t>(batch) * strip_h * w_out * c_in * k_h * k_w;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    deformable_im2col_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(input),
        static_cast<const __nv_bfloat16*>(offset),
        static_cast<const __nv_bfloat16*>(mask),
        static_cast<__nv_bfloat16*>(col),
        batch, c_in, h_in, w_in, k_h, k_w, pad_h, pad_w, stride_h, stride_w,
        dil_h, dil_w, offset_groups, h_out, w_out, h_out_start, strip_h);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int deformable_im2col_f32(
    const void* input,
    const void* offset,
    const void* mask,
    void* col,
    int batch,
    int c_in,
    int h_in,
    int w_in,
    int k_h,
    int k_w,
    int pad_h,
    int pad_w,
    int stride_h,
    int stride_w,
    int dil_h,
    int dil_w,
    int offset_groups,
    int h_out,
    int w_out,
    int h_out_start,
    int strip_h,
    cudaStream_t stream) {
    if (batch <= 0 || c_in <= 0 || h_in <= 0 || w_in <= 0 || k_h <= 0 || k_w <= 0
        || stride_h <= 0 || stride_w <= 0 || dil_h <= 0 || dil_w <= 0
        || offset_groups <= 0 || (c_in % offset_groups) != 0
        || h_out <= 0 || w_out <= 0 || strip_h <= 0
        || h_out_start < 0 || h_out_start + strip_h > h_out) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = static_cast<int64_t>(batch) * strip_h * w_out * c_in * k_h * k_w;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    deformable_im2col_kernel<float><<<blocks, kThreads, 0, stream>>>(
        static_cast<const float*>(input),
        static_cast<const float*>(offset),
        static_cast<const float*>(mask),
        static_cast<float*>(col),
        batch, c_in, h_in, w_in, k_h, k_w, pad_h, pad_w, stride_h, stride_w,
        dil_h, dil_w, offset_groups, h_out, w_out, h_out_start, strip_h);
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
