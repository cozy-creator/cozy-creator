// SPDX-License-Identifier: Apache-2.0
// Dense NCDHW 3D convolution (1x1x1 tiled, 3x3x3, general) and causal 3D pad kernels.
// Compiled WITHOUT `--use_fast_math` (exact IEEE-754 float32 reductions).

#include "cuda_common.cuh"
#include "kernel_table.hpp"

using namespace strassen_kernels_detail;

namespace {

__device__ __forceinline__ int reflect_coord(int idx, int dim) {
    if (idx < 0) {
        return -idx;
    }
    if (idx >= dim) {
        return 2 * (dim - 1) - idx;
    }
    return idx;
}

template <typename T>
__global__ void causal_pad3d_kernel(
    const T* __restrict__ src,
    T* __restrict__ dst,
    int n,
    int c,
    int t_in,
    int h_in,
    int w_in,
    int pad_t_left,
    int pad_l,
    int pad_t,
    int t_out,
    int h_out,
    int w_out) {
    const int64_t total =
        static_cast<int64_t>(n) * c * t_out * h_out * w_out;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        int64_t rem = idx;
        const int ow = static_cast<int>(rem % w_out);
        rem /= w_out;
        const int oh = static_cast<int>(rem % h_out);
        rem /= h_out;
        const int ot = static_cast<int>(rem % t_out);
        rem /= t_out;
        const int nc = static_cast<int>(rem);

        if (ot < pad_t_left) {
            dst[idx] = from_f32<T>(0.0f);
            continue;
        }
        const int it = ot - pad_t_left;
        const int ih = reflect_coord(oh - pad_t, h_in);
        const int iw = reflect_coord(ow - pad_l, w_in);
        const int64_t src_idx =
            (((static_cast<int64_t>(nc) * t_in + it) * h_in) + ih) * w_in + iw;
        dst[idx] = src[src_idx];
    }
}

constexpr int kConv1x1Tile = 16;

template <typename T>
__global__ void conv3d_1x1x1_kernel(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    const T* __restrict__ bias,
    T* __restrict__ out,
    int c_in,
    int c_out,
    int64_t thw) {
    __shared__ float sh_w[kConv1x1Tile][kConv1x1Tile];
    __shared__ float sh_x[kConv1x1Tile][kConv1x1Tile];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int64_t v = static_cast<int64_t>(blockIdx.x) * kConv1x1Tile + tx;
    const int oc = static_cast<int>(blockIdx.y) * kConv1x1Tile + ty;
    const int b = static_cast<int>(blockIdx.z);

    const int64_t x_batch_base = static_cast<int64_t>(b) * c_in * thw;
    float acc = (oc < c_out && bias != nullptr) ? to_f32(bias[oc]) : 0.0f;

    for (int k0 = 0; k0 < c_in; k0 += kConv1x1Tile) {
        const int w_ic = k0 + tx;
        sh_w[ty][tx] =
            (oc < c_out && w_ic < c_in)
                ? to_f32(weight[static_cast<int64_t>(oc) * c_in + w_ic])
                : 0.0f;
        const int x_ic = k0 + ty;
        sh_x[ty][tx] =
            (x_ic < c_in && v < thw)
                ? to_f32(x[x_batch_base + static_cast<int64_t>(x_ic) * thw + v])
                : 0.0f;
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < kConv1x1Tile; ++kk) {
            acc = fmaf(sh_w[ty][kk], sh_x[kk][tx], acc);
        }
        __syncthreads();
    }

    if (oc < c_out && v < thw) {
        const int64_t out_idx = (static_cast<int64_t>(b) * c_out + oc) * thw + v;
        out[out_idx] = from_f32<T>(acc);
    }
}

template <typename T>
__global__ void conv3d_3x3x3_kernel(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    const T* __restrict__ bias,
    T* __restrict__ out,
    int n,
    int c_in,
    int t_in,
    int h_in,
    int w_in,
    int c_out,
    int t_out,
    int h_out,
    int w_out,
    int stride_t,
    int stride_h,
    int stride_w,
    int pad_t_left,
    int pad_h,
    int pad_w) {
    const int64_t total = static_cast<int64_t>(n) * c_out * t_out * h_out * w_out;
    const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t hw_in = static_cast<int64_t>(h_in) * w_in;
    const int64_t thw_in = static_cast<int64_t>(t_in) * hw_in;

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += grid_stride) {
        int64_t rem = idx;
        const int ow = static_cast<int>(rem % w_out);
        rem /= w_out;
        const int oh = static_cast<int>(rem % h_out);
        rem /= h_out;
        const int ot = static_cast<int>(rem % t_out);
        rem /= t_out;
        const int oc = static_cast<int>(rem % c_out);
        const int b = static_cast<int>(rem / c_out);

        const int it0 = ot * stride_t - pad_t_left;
        const int iy0 = oh * stride_h - pad_h;
        const int ix0 = ow * stride_w - pad_w;

        const int dt_lo = it0 < 0 ? -it0 : 0;
        const int dt_hi = (it0 + 3 > t_in) ? (t_in - it0) : 3;
        const int dy_lo = iy0 < 0 ? -iy0 : 0;
        const int dy_hi = (iy0 + 3 > h_in) ? (h_in - iy0) : 3;
        const int dx_lo = ix0 < 0 ? -ix0 : 0;
        const int dx_hi = (ix0 + 3 > w_in) ? (w_in - ix0) : 3;

        float acc = bias != nullptr ? to_f32(bias[oc]) : 0.0f;
        const T* x_batch = x + static_cast<int64_t>(b) * c_in * thw_in;
        const T* w_oc = weight + static_cast<int64_t>(oc) * c_in * 27;

        for (int ic = 0; ic < c_in; ++ic) {
            const T* x_c = x_batch + static_cast<int64_t>(ic) * thw_in;
            const T* w_c = w_oc + static_cast<int64_t>(ic) * 27;
            for (int dt = dt_lo; dt < dt_hi; ++dt) {
                const T* x_t = x_c + static_cast<int64_t>(it0 + dt) * hw_in;
                const T* w_t = w_c + dt * 9;
                for (int dy = dy_lo; dy < dy_hi; ++dy) {
                    const T* x_y = x_t + static_cast<int64_t>(iy0 + dy) * w_in;
                    const T* w_y = w_t + dy * 3;
                    for (int dx = dx_lo; dx < dx_hi; ++dx) {
                        acc = fmaf(to_f32(x_y[ix0 + dx]), to_f32(w_y[dx]), acc);
                    }
                }
            }
        }
        out[idx] = from_f32<T>(acc);
    }
}

template <typename T>
__global__ void conv3d_kernel(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    const T* __restrict__ bias,
    T* __restrict__ out,
    int n,
    int c_in,
    int t_in,
    int h_in,
    int w_in,
    int c_out,
    int t_out,
    int h_out,
    int w_out,
    int kt,
    int kh,
    int kw,
    int stride_t,
    int stride_h,
    int stride_w,
    int pad_t_left,
    int pad_h,
    int pad_w) {
    const int64_t total = static_cast<int64_t>(n) * c_out * t_out * h_out * w_out;
    const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t hw_in = static_cast<int64_t>(h_in) * w_in;
    const int64_t thw_in = static_cast<int64_t>(t_in) * hw_in;
    const int64_t k_hw = static_cast<int64_t>(kh) * kw;
    const int64_t k_thw = static_cast<int64_t>(kt) * k_hw;

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += grid_stride) {
        int64_t rem = idx;
        const int ow = static_cast<int>(rem % w_out);
        rem /= w_out;
        const int oh = static_cast<int>(rem % h_out);
        rem /= h_out;
        const int ot = static_cast<int>(rem % t_out);
        rem /= t_out;
        const int oc = static_cast<int>(rem % c_out);
        const int b = static_cast<int>(rem / c_out);

        const int it0 = ot * stride_t - pad_t_left;
        const int iy0 = oh * stride_h - pad_h;
        const int ix0 = ow * stride_w - pad_w;

        const int dt_lo = it0 < 0 ? -it0 : 0;
        const int dt_hi = (it0 + kt > t_in) ? (t_in - it0) : kt;
        const int dy_lo = iy0 < 0 ? -iy0 : 0;
        const int dy_hi = (iy0 + kh > h_in) ? (h_in - iy0) : kh;
        const int dx_lo = ix0 < 0 ? -ix0 : 0;
        const int dx_hi = (ix0 + kw > w_in) ? (w_in - ix0) : kw;

        float acc = bias != nullptr ? to_f32(bias[oc]) : 0.0f;
        const T* x_batch = x + static_cast<int64_t>(b) * c_in * thw_in;
        const T* w_oc = weight + static_cast<int64_t>(oc) * c_in * k_thw;

        for (int ic = 0; ic < c_in; ++ic) {
            const T* x_c = x_batch + static_cast<int64_t>(ic) * thw_in;
            const T* w_c = w_oc + static_cast<int64_t>(ic) * k_thw;
            for (int dt = dt_lo; dt < dt_hi; ++dt) {
                const T* x_t = x_c + static_cast<int64_t>(it0 + dt) * hw_in;
                const T* w_t = w_c + static_cast<int64_t>(dt) * k_hw;
                for (int dy = dy_lo; dy < dy_hi; ++dy) {
                    const T* x_y = x_t + static_cast<int64_t>(iy0 + dy) * w_in;
                    const T* w_y = w_t + static_cast<int64_t>(dy) * kw;
                    for (int dx = dx_lo; dx < dx_hi; ++dx) {
                        acc = fmaf(to_f32(x_y[ix0 + dx]), to_f32(w_y[dx]), acc);
                    }
                }
            }
        }
        out[idx] = from_f32<T>(acc);
    }
}

template <typename T>
int launch_conv3d(
    const T* x,
    const T* weight,
    const T* bias,
    T* out,
    int n,
    int c_in,
    int t_in,
    int h_in,
    int w_in,
    int c_out,
    int kt,
    int kh,
    int kw,
    int stride_t,
    int stride_h,
    int stride_w,
    int pad_t_left,
    int pad_t_right,
    int pad_h,
    int pad_w,
    cudaStream_t stream) {
    if (x == nullptr || weight == nullptr || out == nullptr
        || n <= 0 || c_in <= 0 || t_in <= 0 || h_in <= 0 || w_in <= 0 || c_out <= 0
        || kt <= 0 || kh <= 0 || kw <= 0
        || stride_t <= 0 || stride_h <= 0 || stride_w <= 0
        || pad_t_left < 0 || pad_t_right < 0 || pad_h < 0 || pad_w < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t t_num = static_cast<int64_t>(t_in) + pad_t_left + pad_t_right;
    const int64_t h_num = static_cast<int64_t>(h_in) + 2LL * pad_h;
    const int64_t w_num = static_cast<int64_t>(w_in) + 2LL * pad_w;
    if (t_num < kt || h_num < kh || w_num < kw) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t t_out_64 = (t_num - kt) / stride_t + 1;
    const int64_t h_out_64 = (h_num - kh) / stride_h + 1;
    const int64_t w_out_64 = (w_num - kw) / stride_w + 1;
    if (t_out_64 <= 0 || h_out_64 <= 0 || w_out_64 <= 0
        || t_out_64 > INT_MAX || h_out_64 > INT_MAX || w_out_64 > INT_MAX) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int t_out = static_cast<int>(t_out_64);
    const int h_out = static_cast<int>(h_out_64);
    const int w_out = static_cast<int>(w_out_64);

    if (kt == 1 && kh == 1 && kw == 1
        && stride_t == 1 && stride_h == 1 && stride_w == 1
        && pad_t_left == 0 && pad_t_right == 0 && pad_h == 0 && pad_w == 0) {
        const int64_t thw = static_cast<int64_t>(t_in) * h_in * w_in;
        const int64_t grid_x = (thw + kConv1x1Tile - 1) / kConv1x1Tile;
        const int64_t grid_y = (static_cast<int64_t>(c_out) + kConv1x1Tile - 1) / kConv1x1Tile;
        if (grid_x <= INT_MAX && grid_y <= 65535 && n <= 65535) {
            const dim3 grid(
                static_cast<unsigned int>(grid_x),
                static_cast<unsigned int>(grid_y),
                static_cast<unsigned int>(n));
            const dim3 block(kConv1x1Tile, kConv1x1Tile, 1);
            conv3d_1x1x1_kernel<T><<<grid, block, 0, stream>>>(
                x, weight, bias, out, c_in, c_out, thw);
            return static_cast<int>(cudaGetLastError());
        }
    }

    const int64_t total = static_cast<int64_t>(n) * c_out * t_out * h_out * w_out;
    constexpr int kThreads = 256;
    const unsigned int blocks = grid_1d(total, kThreads);

    if (kt == 3 && kh == 3 && kw == 3) {
        conv3d_3x3x3_kernel<T><<<blocks, kThreads, 0, stream>>>(
            x, weight, bias, out,
            n, c_in, t_in, h_in, w_in,
            c_out, t_out, h_out, w_out,
            stride_t, stride_h, stride_w,
            pad_t_left, pad_h, pad_w);
    } else {
        conv3d_kernel<T><<<blocks, kThreads, 0, stream>>>(
            x, weight, bias, out,
            n, c_in, t_in, h_in, w_in,
            c_out, t_out, h_out, w_out,
            kt, kh, kw,
            stride_t, stride_h, stride_w,
            pad_t_left, pad_h, pad_w);
    }
    return static_cast<int>(cudaGetLastError());
}

}  // namespace

extern "C" {

STRASSEN_EXPORT int causal_pad3d(
    const void* src,
    void* dst,
    int n,
    int c,
    int t_in,
    int h_in,
    int w_in,
    int pad_t_left,
    int pad_l,
    int pad_r,
    int pad_t,
    int pad_b,
    int is_fp32,
    cudaStream_t stream) {
    if (src == nullptr || dst == nullptr || n <= 0 || c <= 0 || t_in <= 0 || h_in <= 0 || w_in <= 0
        || pad_t_left < 0 || pad_l < 0 || pad_r < 0 || pad_t < 0 || pad_b < 0
        || (is_fp32 != 0 && is_fp32 != 1)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if ((pad_l > 0 && pad_l >= w_in) || (pad_r > 0 && pad_r >= w_in)
        || (pad_t > 0 && pad_t >= h_in) || (pad_b > 0 && pad_b >= h_in)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int t_out = t_in + pad_t_left;
    const int h_out = h_in + pad_t + pad_b;
    const int w_out = w_in + pad_l + pad_r;
    const int64_t total = static_cast<int64_t>(n) * c * t_out * h_out * w_out;
    constexpr int kThreads = 256;
    const unsigned int blocks = grid_1d(total, kThreads);
    if (is_fp32 != 0) {
        causal_pad3d_kernel<float><<<blocks, kThreads, 0, stream>>>(
            static_cast<const float*>(src),
            static_cast<float*>(dst),
            n,
            c,
            t_in,
            h_in,
            w_in,
            pad_t_left,
            pad_l,
            pad_t,
            t_out,
            h_out,
            w_out);
    } else {
        causal_pad3d_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(src),
            static_cast<__nv_bfloat16*>(dst),
            n,
            c,
            t_in,
            h_in,
            w_in,
            pad_t_left,
            pad_l,
            pad_t,
            t_out,
            h_out,
            w_out);
    }
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int conv3d_f32(
    const float* x,
    const float* weight,
    const float* bias,
    float* out,
    int n,
    int c_in,
    int t_in,
    int h_in,
    int w_in,
    int c_out,
    int kt,
    int kh,
    int kw,
    int stride_t,
    int stride_h,
    int stride_w,
    int pad_t_left,
    int pad_t_right,
    int pad_h,
    int pad_w,
    cudaStream_t stream) {
    return launch_conv3d<float>(
        x, weight, bias, out,
        n, c_in, t_in, h_in, w_in, c_out,
        kt, kh, kw,
        stride_t, stride_h, stride_w,
        pad_t_left, pad_t_right, pad_h, pad_w,
        stream);
}

STRASSEN_EXPORT int conv3d_bf16(
    const void* x,
    const void* weight,
    const void* bias,
    void* out,
    int n,
    int c_in,
    int t_in,
    int h_in,
    int w_in,
    int c_out,
    int kt,
    int kh,
    int kw,
    int stride_t,
    int stride_h,
    int stride_w,
    int pad_t_left,
    int pad_t_right,
    int pad_h,
    int pad_w,
    cudaStream_t stream) {
    return launch_conv3d<__nv_bfloat16>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(weight),
        static_cast<const __nv_bfloat16*>(bias),
        static_cast<__nv_bfloat16*>(out),
        n, c_in, t_in, h_in, w_in, c_out,
        kt, kh, kw,
        stride_t, stride_h, stride_w,
        pad_t_left, pad_t_right, pad_h, pad_w,
        stream);
}

STRASSEN_EXPORT int conv3d_f16(
    const void* x,
    const void* weight,
    const void* bias,
    void* out,
    int n,
    int c_in,
    int t_in,
    int h_in,
    int w_in,
    int c_out,
    int kt,
    int kh,
    int kw,
    int stride_t,
    int stride_h,
    int stride_w,
    int pad_t_left,
    int pad_t_right,
    int pad_h,
    int pad_w,
    cudaStream_t stream) {
    return launch_conv3d<__half>(
        static_cast<const __half*>(x),
        static_cast<const __half*>(weight),
        static_cast<const __half*>(bias),
        static_cast<__half*>(out),
        n, c_in, t_in, h_in, w_in, c_out,
        kt, kh, kw,
        stride_t, stride_h, stride_w,
        pad_t_left, pad_t_right, pad_h, pad_w,
        stream);
}

}  // extern "C"
