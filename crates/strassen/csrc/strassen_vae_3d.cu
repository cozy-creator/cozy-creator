// SPDX-License-Identifier: Apache-2.0
// Pure CUDA Runtime kernels for the 4-for-1 MiniMax-H3 Video/Image VAE (`xs-234` Slice 4 / `xs-238`):
//   1. `strassen_causal_pad3d_bf16_f32`: asymmetric reflect spatial pad `(pad_l, pad_r, pad_t, pad_b)`
//      + causal zero temporal prepend `pad_t_left` on 5D `[N, C, T, H, W]` (BF16 and FP32).
//   2. `strassen_rmsnorm_fp32`: strict-FP32 RMSNorm supporting affine (`weight != nullptr`) and
//      affine-less (`weight == nullptr`, e.g. H3 ViT decoder QK-RMSNorm).
//   3. `strassen_layerscale_residual_bf16_f32`: `x += y * scale` with FP32 scale over FP32 or BF16 activations.
//   4. `strassen_vit_rope_nd_f32_bf16`: 2D & 3D ViT partial RoPE (arbitrary even `rot_dim <= head_dim`,
//      e.g. 48/64 with `theta = 100.0`) leaving trailing `num_suffix_tokens` (e.g. 4 register + 1 cls = 5)
//      unrotated, supporting both FP32 and BF16 activations and interleaved or split-half layouts.
//   5. `strassen_cast_dtype`: elementwise dtype cast across F32 (0), BF16 (1), FP16 (2).
//   6. `strassen_copy_strided`: general ND strided-to-contiguous copy (rank <= 6, 1/2/4/8B elements).
//   7. `strassen_conv3d_f32` / `strassen_conv3d_bf16`: dense NCDHW 3D convolution (fast 1x1x1 tiled
//      GEMM + specialized 3x3x3 + general kernel, arbitrary stride & symmetric/causal padding, FP32 acc).
//   8. `strassen_zero_center_rms_norm_f32`: single-pass `(1 + weight) * rms_norm(x)` in FP32.
//
// Zero Python, zero PyTorch, zero Triton headers — compiled WITHOUT `--use_fast_math` for exact IEEE-754.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cmath>
#include <cstdint>

#ifdef _WIN32
#define STRASSEN_EXPORT __declspec(dllexport)
#else
#define STRASSEN_EXPORT __attribute__((visibility("default")))
#endif

namespace strassen_vae3d {
namespace {

constexpr int kWarpSize = 32;
constexpr int64_t kMaxBlocks1d = 1048576;

__device__ __forceinline__ float to_f32(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

__device__ __forceinline__ float to_f32(__half v) {
    return __half2float(v);
}

__device__ __forceinline__ float to_f32(float v) {
    return v;
}

template <typename T>
__device__ __forceinline__ T from_f32(float v);

template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float v) {
    return __float2bfloat16_rn(v);
}

template <>
__device__ __forceinline__ __half from_f32<__half>(float v) {
    return __float2half_rn(v);
}

template <>
__device__ __forceinline__ float from_f32<float>(float v) {
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) {
        smem[warp] = val;
    }
    __syncthreads();
    if (warp == 0) {
        float total = (lane < num_warps) ? smem[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) {
            smem[0] = total;
        }
    }
    __syncthreads();
    const float result = smem[0];
    __syncthreads();
    return result;
}

inline unsigned int grid_1d(int64_t total, int threads) {
    const int64_t blocks = (total + threads - 1) / threads;
    return static_cast<unsigned int>(blocks < kMaxBlocks1d ? blocks : kMaxBlocks1d);
}

// ============================================================================
// 1. Causal 3D Zero Temporal Prepend + Asymmetric Reflect Spatial Pad [N, C, T, H, W]
// ============================================================================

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

// ============================================================================
// 2. Strict-FP32 RMSNorm (affine `weight != nullptr` & affine-less `weight == nullptr`)
// ============================================================================

template <int kWarpsPerBlock>
__global__ void rmsnorm_fp32_warp_kernel(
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

__global__ void rmsnorm_fp32_block_kernel(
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

// ============================================================================
// 3. LayerScale Residual: `x += y * scale` (FP32 scale over FP32 or BF16 activations)
// ============================================================================

template <typename T>
__global__ void layerscale_residual_kernel(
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

// ============================================================================
// 4. 2D & 3D ViT Partial RoPE with Unrotated Suffix Tokens (FP32 / BF16)
// ============================================================================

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
__global__ void vit_rope_nd_kernel(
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

// ============================================================================
// 5. Elementwise Dtype Cast: F32 (0) <-> BF16 (1) <-> FP16 (2)
// ============================================================================

template <typename SrcT, typename DstT>
__global__ void cast_dtype_kernel(
    const SrcT* src,
    DstT* dst,
    int64_t count) {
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

// ============================================================================
// 7. Dense NCDHW 3D Convolution (FP32 / BF16, FP32 accumulation, optional bias)
//    - Fast tiled shared-memory GEMM path for 1x1x1 pointwise conv3d
//    - Unrolled 3x3x3 direct path with coalesced W reads/writes
//    - General (kt, kh, kw), arbitrary stride, symmetric & causal padding
// ============================================================================

constexpr int kConv1x1Tile = 16;

template <typename T>
__global__ void conv3d_1x1x1_tiled_kernel(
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
__global__ void conv3d_general_kernel(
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
            conv3d_1x1x1_tiled_kernel<T><<<grid, block, 0, stream>>>(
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
        conv3d_general_kernel<T><<<blocks, kThreads, 0, stream>>>(
            x, weight, bias, out,
            n, c_in, t_in, h_in, w_in,
            c_out, t_out, h_out, w_out,
            kt, kh, kw,
            stride_t, stride_h, stride_w,
            pad_t_left, pad_h, pad_w);
    }
    return static_cast<int>(cudaGetLastError());
}

// ============================================================================
// 8. Single-Pass Zero-Center FP32 RMSNorm: `(1 + weight) * rms_norm(x)`
// ============================================================================

template <int kWarpsPerBlock>
__global__ void zero_center_rmsnorm_fp32_warp_kernel(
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

__global__ void zero_center_rmsnorm_fp32_block_kernel(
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
}  // namespace strassen_vae3d

extern "C" {

STRASSEN_EXPORT int strassen_causal_pad3d_bf16_f32(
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
    const unsigned int blocks = strassen_vae3d::grid_1d(total, kThreads);
    if (is_fp32 != 0) {
        strassen_vae3d::causal_pad3d_kernel<float><<<blocks, kThreads, 0, stream>>>(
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
        strassen_vae3d::causal_pad3d_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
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

STRASSEN_EXPORT int strassen_rmsnorm_fp32(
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
        const unsigned int blocks = strassen_vae3d::grid_1d(rows, kWarps);
        strassen_vae3d::rmsnorm_fp32_warp_kernel<kWarps>
            <<<blocks, kWarps * 32, 0, stream>>>(x, weight, out, rows, dim, eps);
    } else {
        constexpr int kThreads = 256;
        const unsigned int blocks = strassen_vae3d::grid_1d(rows, 1);
        strassen_vae3d::rmsnorm_fp32_block_kernel
            <<<blocks, kThreads, 0, stream>>>(x, weight, out, rows, dim, eps);
    }
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_layerscale_residual_bf16_f32(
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
    const unsigned int blocks = strassen_vae3d::grid_1d(total, kThreads);
    if (act_is_fp32 != 0) {
        strassen_vae3d::layerscale_residual_kernel<float><<<blocks, kThreads, 0, stream>>>(
            static_cast<float*>(x),
            static_cast<const float*>(y),
            scale,
            rows,
            dim);
    } else {
        strassen_vae3d::layerscale_residual_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
            static_cast<__nv_bfloat16*>(x),
            static_cast<const __nv_bfloat16*>(y),
            scale,
            rows,
            dim);
    }
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_layerscale_residual_f16_f32(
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
    const unsigned int blocks = strassen_vae3d::grid_1d(total, kThreads);
    strassen_vae3d::layerscale_residual_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<__half*>(x),
        static_cast<const __half*>(y),
        scale,
        rows,
        dim);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_vit_rope_nd_f32_bf16(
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
    const unsigned int blocks = strassen_vae3d::grid_1d(total_pairs, kThreads);
    if (is_fp32 != 0) {
        strassen_vae3d::vit_rope_nd_kernel<float><<<blocks, kThreads, 0, stream>>>(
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
        strassen_vae3d::vit_rope_nd_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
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

STRASSEN_EXPORT int strassen_cast_dtype(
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
    const unsigned int blocks = strassen_vae3d::grid_1d(count, kThreads);
    const int pair = src_dtype * 3 + dst_dtype;
    switch (pair) {
        case 0:  // F32 -> F32
            strassen_vae3d::cast_dtype_kernel<float, float><<<blocks, kThreads, 0, stream>>>(
                static_cast<const float*>(src), static_cast<float*>(dst), count);
            break;
        case 1:  // F32 -> BF16
            strassen_vae3d::cast_dtype_kernel<float, __nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
                static_cast<const float*>(src), static_cast<__nv_bfloat16*>(dst), count);
            break;
        case 2:  // F32 -> FP16
            strassen_vae3d::cast_dtype_kernel<float, __half><<<blocks, kThreads, 0, stream>>>(
                static_cast<const float*>(src), static_cast<__half*>(dst), count);
            break;
        case 3:  // BF16 -> F32
            strassen_vae3d::cast_dtype_kernel<__nv_bfloat16, float><<<blocks, kThreads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(src), static_cast<float*>(dst), count);
            break;
        case 4:  // BF16 -> BF16
            strassen_vae3d::cast_dtype_kernel<__nv_bfloat16, __nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(src), static_cast<__nv_bfloat16*>(dst), count);
            break;
        case 5:  // BF16 -> FP16
            strassen_vae3d::cast_dtype_kernel<__nv_bfloat16, __half><<<blocks, kThreads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(src), static_cast<__half*>(dst), count);
            break;
        case 6:  // FP16 -> F32
            strassen_vae3d::cast_dtype_kernel<__half, float><<<blocks, kThreads, 0, stream>>>(
                static_cast<const __half*>(src), static_cast<float*>(dst), count);
            break;
        case 7:  // FP16 -> BF16
            strassen_vae3d::cast_dtype_kernel<__half, __nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
                static_cast<const __half*>(src), static_cast<__nv_bfloat16*>(dst), count);
            break;
        case 8:  // FP16 -> FP16
            strassen_vae3d::cast_dtype_kernel<__half, __half><<<blocks, kThreads, 0, stream>>>(
                static_cast<const __half*>(src), static_cast<__half*>(dst), count);
            break;
        default:
            return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_copy_strided(
    const void* src,
    void* dst,
    int ndim,
    const int64_t* shape,
    const int64_t* strides,
    int elem_bytes,
    cudaStream_t stream) {
    if (ndim < 0 || ndim > strassen_vae3d::kMaxCopyNdim
        || (elem_bytes != 1 && elem_bytes != 2 && elem_bytes != 4 && elem_bytes != 8)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (ndim > 0 && (shape == nullptr || strides == nullptr)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    strassen_vae3d::StridedCopyDesc desc;
    int64_t total = 1;
    for (int d = 0; d < strassen_vae3d::kMaxCopyNdim; ++d) {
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
    const unsigned int blocks = strassen_vae3d::grid_1d(total, kThreads);
    switch (elem_bytes) {
        case 1:
            strassen_vae3d::copy_strided_kernel<uint8_t><<<blocks, kThreads, 0, stream>>>(
                static_cast<const uint8_t*>(src),
                static_cast<uint8_t*>(dst),
                desc,
                ndim,
                total);
            break;
        case 2:
            strassen_vae3d::copy_strided_kernel<uint16_t><<<blocks, kThreads, 0, stream>>>(
                static_cast<const uint16_t*>(src),
                static_cast<uint16_t*>(dst),
                desc,
                ndim,
                total);
            break;
        case 4:
            strassen_vae3d::copy_strided_kernel<uint32_t><<<blocks, kThreads, 0, stream>>>(
                static_cast<const uint32_t*>(src),
                static_cast<uint32_t*>(dst),
                desc,
                ndim,
                total);
            break;
        case 8:
            strassen_vae3d::copy_strided_kernel<uint64_t><<<blocks, kThreads, 0, stream>>>(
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

STRASSEN_EXPORT int strassen_conv3d_f32(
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
    return strassen_vae3d::launch_conv3d<float>(
        x, weight, bias, out,
        n, c_in, t_in, h_in, w_in, c_out,
        kt, kh, kw,
        stride_t, stride_h, stride_w,
        pad_t_left, pad_t_right, pad_h, pad_w,
        stream);
}

STRASSEN_EXPORT int strassen_conv3d_bf16(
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
    return strassen_vae3d::launch_conv3d<__nv_bfloat16>(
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

STRASSEN_EXPORT int strassen_conv3d_f16(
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
    return strassen_vae3d::launch_conv3d<__half>(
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

STRASSEN_EXPORT int strassen_zero_center_rms_norm_f32(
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
        const unsigned int blocks = strassen_vae3d::grid_1d(rows, kWarps);
        strassen_vae3d::zero_center_rmsnorm_fp32_warp_kernel<kWarps>
            <<<blocks, kWarps * 32, 0, stream>>>(x, weight, out, rows, dim, eps);
    } else {
        constexpr int kThreads = 256;
        const unsigned int blocks = strassen_vae3d::grid_1d(rows, 1);
        strassen_vae3d::zero_center_rmsnorm_fp32_block_kernel
            <<<blocks, kThreads, 0, stream>>>(x, weight, out, rows, dim, eps);
    }
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
