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
//
// Zero Python, zero PyTorch, zero Triton headers — compiled WITHOUT `--use_fast_math` for exact IEEE-754.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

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

}  // extern "C"
