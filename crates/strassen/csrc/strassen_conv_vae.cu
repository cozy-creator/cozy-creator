// SPDX-License-Identifier: Apache-2.0
// Pure CUDA Runtime BF16 Conv2d (strip-tiled im2col + bias/transpose), GroupNorm+SiLU,
// LayerNorm, GEGLU, Upsample2x, ChannelConcat, CFG blend, VAE head_dim<=512 Flash SDPA,
// and FLUX.2 batch-norm unpatchify kernels for `sdxl` & `AutoencoderKL` / `AutoencoderKLFlux2`.
//
// Zero Python, zero PyTorch, zero Triton headers — compiled by `build_sidecar.sh` into
// `libstrassen_kernels_sm{arch}.so` without `--use_fast_math` (exact IEEE-754 fp32 reductions).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#ifdef _WIN32
#define STRASSEN_EXPORT __declspec(dllexport)
#else
#define STRASSEN_EXPORT __attribute__((visibility("default")))
#endif

namespace strassen_conv {
namespace {

constexpr int kWarpSize = 32;

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float v) {
    return __float2bfloat16_rn(v);
}

template <typename T>
__device__ __forceinline__ float load_f32(T v);

template <>
__device__ __forceinline__ float load_f32<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <>
__device__ __forceinline__ float load_f32<__half>(__half v) {
    return __half2float(v);
}

template <>
__device__ __forceinline__ float load_f32<float>(float v) {
    return v;
}

template <typename T>
__device__ __forceinline__ T store_f32(float v);

template <>
__device__ __forceinline__ __nv_bfloat16 store_f32<__nv_bfloat16>(float v) {
    return __float2bfloat16_rn(v);
}

template <>
__device__ __forceinline__ __half store_f32<__half>(float v) {
    return __float2half_rn(v);
}

template <>
__device__ __forceinline__ float store_f32<float>(float v) {
    return v;
}

__device__ __forceinline__ float exact_sigmoid_f32(float v) {
    if (v >= 0.0f) {
        return __fdiv_rn(1.0f, 1.0f + expf(-v));
    }
    const float ex = expf(v);
    return __fdiv_rn(ex, 1.0f + ex);
}

__device__ __forceinline__ int shift_region_1d(int pos, int len, int sp, int sh) {
    if (pos < len - sp) {
        return 0;
    }
    if (pos < len - sh) {
        return 1;
    }
    return 2;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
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

__device__ __forceinline__ float block_reduce_max(float val, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;
    val = warp_reduce_max(val);
    if (lane == 0) {
        smem[warp] = val;
    }
    __syncthreads();
    if (warp == 0) {
        float best = (lane < num_warps) ? smem[lane] : -INFINITY;
        best = warp_reduce_max(best);
        if (lane == 0) {
            smem[0] = best;
        }
    }
    __syncthreads();
    const float result = smem[0];
    __syncthreads();
    return result;
}

// ============================================================================
// 1. GroupNorm (+ optional fused SiLU) on NCHW [B, C, HW]
// ============================================================================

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

// ============================================================================
// 2. Strip-tiled im2col NCHW -> row-major [B * strip_h * W_out, C_in * kH * kW]
// ============================================================================

template <typename T>
__global__ void __launch_bounds__(256) im2col_nchw_strip_kernel(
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

// ============================================================================
// 3. Fused bias add + NHWC strip -> NCHW scatter
// ============================================================================

template <typename T>
__global__ void __launch_bounds__(256) bias_nhwc_to_nchw_strip_kernel(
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
__global__ void tiled_layout_transpose_kernel(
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
    tiled_layout_transpose_kernel<T><<<grid, block, 0, stream>>>(
        static_cast<const T*>(src),
        static_cast<T*>(dst),
        batch,
        rows,
        cols);
    return cudaGetLastError();
}

}  // namespace
}  // namespace strassen_conv

cudaError_t strassen_launch_batched_transpose_bf16(
    const void* src,
    void* dst,
    int batch,
    int64_t rows,
    int64_t cols,
    cudaStream_t stream) {
    return strassen_conv::launch_tiled_layout_transpose<__nv_bfloat16>(
        src, dst, batch, rows, cols, stream);
}

cudaError_t strassen_launch_batched_transpose_f32(
    const void* src,
    void* dst,
    int batch,
    int64_t rows,
    int64_t cols,
    cudaStream_t stream) {
    return strassen_conv::launch_tiled_layout_transpose<float>(
        src, dst, batch, rows, cols, stream);
}

namespace strassen_conv {
namespace {

// ============================================================================
// 5. NCHW channel bias add, affine LayerNorm, and Diffusers GEGLU
//    (Row-major `strassen_add_bias_bf16` is defined once in `strassen_elementwise.cu`.)
// ============================================================================

template <typename T>
__global__ void __launch_bounds__(256) add_nchw_bias_kernel(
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
__global__ void __launch_bounds__(256) layer_norm_affine_kernel(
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

__global__ void geglu_bf16_kernel(
    const __nv_bfloat16* __restrict__ proj,
    __nv_bfloat16* __restrict__ out,
    int64_t rows,
    int inner_dim) {
    const int64_t total = rows * inner_dim;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int64_t row = idx / inner_dim;
    const int col = static_cast<int>(idx % inner_dim);
    const int64_t base = row * (static_cast<int64_t>(inner_dim) * 2);
    const float val = bf16_to_f32(proj[base + col]);
    const float gate = bf16_to_f32(proj[base + inner_dim + col]);
    // Exact PyTorch GELU(approximate="none"): 0.5 * x * (1 + erf(x / sqrt(2))).
    const float gelu_gate = 0.5f * gate * (1.0f + erff(gate * 0.70710678118654752440f));
    out[idx] = f32_to_bf16(val * gelu_gate);
}

// ============================================================================
// 6. ResNet time-emb broadcast, 2x nearest upsample, concat, residual, scale, CFG
// ============================================================================

__global__ void broadcast_time_emb_add_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ temb,
    int batch,
    int channels,
    int64_t hw) {
    const int64_t total = static_cast<int64_t>(batch) * channels * hw;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int64_t bc = idx / hw;
    x[idx] = f32_to_bf16(bf16_to_f32(x[idx]) + bf16_to_f32(temb[bc]));
}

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

__global__ void channel_concat_bf16_kernel(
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

template <typename T>
__global__ void __launch_bounds__(256) add_residual_kernel(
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

__global__ void cfg_blend_bf16_kernel(
    const __nv_bfloat16* __restrict__ uncond,
    const __nv_bfloat16* __restrict__ cond,
    __nv_bfloat16* __restrict__ out,
    float guidance,
    int64_t count) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }
    const float u = bf16_to_f32(uncond[idx]);
    const float c = bf16_to_f32(cond[idx]);
    out[idx] = f32_to_bf16(fmaf(guidance, c - u, u));
}

// ============================================================================
// 7. Tiled Online-Softmax Flash SDPA supporting head_dim <= 512 (VAE mid_block!)
//    kWarps = 4 (128 threads), kBc = 16 -> 2 * 16 * 512 * 2 = 32 KiB smem.
// ============================================================================

constexpr int kSdpa512Warps = 4;
constexpr int kSdpa512Bc = 16;
constexpr int kSdpa512MaxHeadDim = 512;
constexpr int kSdpa512MaxPerLane = kSdpa512MaxHeadDim / kWarpSize;  // 16

template <typename T>
__global__ void __launch_bounds__(kSdpa512Warps * kWarpSize) flash_sdpa_hd512_kernel(
    const T* __restrict__ q,
    const T* __restrict__ k,
    const T* __restrict__ v,
    T* __restrict__ out,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim,
    float scale) {
    extern __shared__ uint16_t smem_kv_raw[];
    T* k_tile = reinterpret_cast<T*>(smem_kv_raw);
    T* v_tile = k_tile + kSdpa512Bc * head_dim;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int q_idx = blockIdx.x * kSdpa512Warps + warp;
    const int head = blockIdx.y;
    const int b = blockIdx.z;

    const int64_t stride = static_cast<int64_t>(heads) * head_dim;
    const int elems_per_lane = (head_dim + kWarpSize - 1) / kWarpSize;

    float q_reg[kSdpa512MaxPerLane];
    float acc[kSdpa512MaxPerLane];
#pragma unroll
    for (int r = 0; r < kSdpa512MaxPerLane; ++r) {
        q_reg[r] = 0.0f;
        acc[r] = 0.0f;
    }

    const bool q_valid = q_idx < seq_q;
    if (q_valid) {
        const T* q_row =
            q + (static_cast<int64_t>(b) * seq_q + q_idx) * stride
              + static_cast<int64_t>(head) * head_dim;
        for (int r = 0; r < elems_per_lane; ++r) {
            const int d = lane + r * kWarpSize;
            if (d < head_dim) {
                q_reg[r] = load_f32<T>(q_row[d]) * scale;
            }
        }
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;

    const int64_t kv_base =
        static_cast<int64_t>(b) * seq_k * stride + static_cast<int64_t>(head) * head_dim;
    const int tile_elems = kSdpa512Bc * head_dim;

    for (int k_start = 0; k_start < seq_k; k_start += kSdpa512Bc) {
        const int rem = seq_k - k_start;
        const int tile_len = rem < kSdpa512Bc ? rem : kSdpa512Bc;

        for (int idx = tid; idx < tile_elems; idx += kSdpa512Warps * kWarpSize) {
            const int j = idx / head_dim;
            const int d = idx % head_dim;
            if (j < tile_len) {
                const int64_t tok = k_start + j;
                k_tile[idx] = k[kv_base + tok * stride + d];
                v_tile[idx] = v[kv_base + tok * stride + d];
            } else {
                k_tile[idx] = store_f32<T>(0.0f);
                v_tile[idx] = store_f32<T>(0.0f);
            }
        }
        __syncthreads();

        if (q_valid) {
            float my_score = -INFINITY;
            for (int j = 0; j < tile_len; ++j) {
                const T* k_row = k_tile + j * head_dim;
                float dot = 0.0f;
                for (int r = 0; r < elems_per_lane; ++r) {
                    const int d = lane + r * kWarpSize;
                    if (d < head_dim) {
                        dot = fmaf(q_reg[r], load_f32<T>(k_row[d]), dot);
                    }
                }
                dot = warp_reduce_sum(dot);
                if (lane == j) {
                    my_score = dot;
                }
            }

            const float m_tile = warp_reduce_max(my_score);
            const float m_new = fmaxf(m_i, m_tile);
            const float alpha =
                (m_i == -INFINITY || m_new == -INFINITY) ? 0.0f : expf(m_i - m_new);
            const float p_lane =
                (lane < tile_len && m_new > -INFINITY) ? expf(my_score - m_new) : 0.0f;
            const float l_tile = warp_reduce_sum(p_lane);

            for (int r = 0; r < elems_per_lane; ++r) {
                acc[r] *= alpha;
            }
            for (int j = 0; j < tile_len; ++j) {
                const float pj = __shfl_sync(0xffffffffu, p_lane, j);
                const T* v_row = v_tile + j * head_dim;
                for (int r = 0; r < elems_per_lane; ++r) {
                    const int d = lane + r * kWarpSize;
                    if (d < head_dim) {
                        acc[r] = fmaf(pj, load_f32<T>(v_row[d]), acc[r]);
                    }
                }
            }

            l_i = l_i * alpha + l_tile;
            m_i = m_new;
        }
        __syncthreads();
    }

    if (q_valid) {
        const float inv_l = (l_i > 0.0f) ? __fdiv_rn(1.0f, l_i) : 0.0f;
        T* o_row =
            out + (static_cast<int64_t>(b) * seq_q + q_idx) * stride
                + static_cast<int64_t>(head) * head_dim;
        for (int r = 0; r < elems_per_lane; ++r) {
            const int d = lane + r * kWarpSize;
            if (d < head_dim) {
                o_row[d] = store_f32<T>(acc[r] * inv_l);
            }
        }
    }
}

// ============================================================================
// 8. FLUX.2 AutoencoderKLFlux2 BatchNorm De-normalize + 2x2 Unpatchify
//    tokens [rows * cols, 4 * z_channels] -> out [1, z_channels, rows*2, cols*2]
// ============================================================================

__global__ void flux2_unpatchify_bn_bf16_kernel(
    const __nv_bfloat16* __restrict__ tokens,
    const float* __restrict__ running_mean,
    const float* __restrict__ running_var,
    __nv_bfloat16* __restrict__ out_nchw,
    int rows,
    int cols,
    int z_channels,
    float bn_eps) {
    const int packed_c = z_channels * 4;
    const int64_t total = static_cast<int64_t>(rows) * cols * packed_c;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int cp = static_cast<int>(idx % packed_c);
    const int64_t tok = idx / packed_c;
    const int col = static_cast<int>(tok % cols);
    const int row = static_cast<int>(tok / cols);

    const int pw = cp & 1;
    const int ph = (cp >> 1) & 1;
    const int c = cp >> 2;

    float v = bf16_to_f32(tokens[idx]);
    if (running_var != nullptr) {
        v *= sqrtf(running_var[cp] + bn_eps);
    }
    if (running_mean != nullptr) {
        v += running_mean[cp];
    }

    const int h_out = rows * 2;
    const int w_out = cols * 2;
    const int oh = row * 2 + ph;
    const int ow = col * 2 + pw;
    out_nchw[(static_cast<int64_t>(c) * h_out + oh) * w_out + ow] = f32_to_bf16(v);
}

// ============================================================================
// 9. Strict-FP32 Linear Bias, Affine LayerNorm, Strip-Tiled Conv2d & Depthwise
// ============================================================================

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

__global__ void layer_norm_affine_f32_kernel(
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

__global__ void im2col_nchw_strip_f32_kernel(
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

__global__ void bias_nhwc_to_nchw_strip_f32_kernel(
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

template <typename T>
__global__ void depthwise_conv2d_kernel(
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
__global__ void deform_im2col_strip_kernel(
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

constexpr int kWinAttnWarps = 4;
constexpr int kWinAttnBc = 16;
constexpr int kWinAttnMaxHeadDim = 256;
constexpr int kWinAttnMaxPerLane = kWinAttnMaxHeadDim / kWarpSize;  // 8

template <typename T>
__global__ void __launch_bounds__(kWinAttnWarps * kWarpSize) window_attn_kernel(
    const T* __restrict__ qkv,
    const float* __restrict__ rpb_table,
    T* __restrict__ out,
    int num_heads,
    int head_dim,
    int h_sp,
    int w_sp,
    int hp,
    int wp,
    int shift_h,
    int shift_w,
    float scale) {
    extern __shared__ float smem_win_kv[];
    float* k_tile = smem_win_kv;
    float* v_tile = smem_win_kv + kWinAttnBc * head_dim;

    const int win_n = h_sp * w_sp;
    const int c = num_heads * head_dim;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int bw = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int q_idx = static_cast<int>(blockIdx.z) * kWinAttnWarps + warp;
    const int h_off = head * head_dim;
    const int elems_per_lane = (head_dim + kWarpSize - 1) / kWarpSize;

    float q_reg[kWinAttnMaxPerLane];
    float acc[kWinAttnMaxPerLane];
#pragma unroll
    for (int r = 0; r < kWinAttnMaxPerLane; ++r) {
        q_reg[r] = 0.0f;
        acc[r] = 0.0f;
    }

    const bool q_valid = q_idx < win_n;
    if (q_valid) {
        const T* q_row =
            qkv + ((static_cast<int64_t>(bw) * win_n + q_idx) * 3) * c + h_off;
        for (int r = 0; r < elems_per_lane; ++r) {
            const int d = lane + r * kWarpSize;
            if (d < head_dim) {
                q_reg[r] = load_f32(q_row[d]) * scale;
            }
        }
    }

    const bool has_shift = (shift_h > 0 || shift_w > 0);
    const int n_wy = hp / h_sp;
    const int n_wx = wp / w_sp;
    const int w_idx = bw % (n_wy * n_wx);
    const int wy = w_idx / n_wx;
    const int wx = w_idx % n_wx;
    const int ih = q_valid ? (q_idx / w_sp) : 0;
    const int iw = q_valid ? (q_idx % w_sp) : 0;
    const int label_i = (q_valid && has_shift)
        ? (shift_region_1d(wy * h_sp + ih, hp, h_sp, shift_h) * 3
           + shift_region_1d(wx * w_sp + iw, wp, w_sp, shift_w))
        : 0;
    const int rpb_stride = 2 * w_sp - 1;

    float m_i = -INFINITY;
    float l_i = 0.0f;
    const int tile_elems = kWinAttnBc * head_dim;

    for (int k_start = 0; k_start < win_n; k_start += kWinAttnBc) {
        const int rem = win_n - k_start;
        const int tile_len = rem < kWinAttnBc ? rem : kWinAttnBc;

        for (int idx = tid; idx < tile_elems; idx += kWinAttnWarps * kWarpSize) {
            const int j = idx / head_dim;
            const int d = idx % head_dim;
            if (j < tile_len) {
                const int64_t tok = k_start + j;
                const int64_t base_qkv = (static_cast<int64_t>(bw) * win_n + tok) * 3;
                k_tile[idx] = load_f32(qkv[(base_qkv + 1) * c + h_off + d]);
                v_tile[idx] = load_f32(qkv[(base_qkv + 2) * c + h_off + d]);
            } else {
                k_tile[idx] = 0.0f;
                v_tile[idx] = 0.0f;
            }
        }
        __syncthreads();

        if (q_valid) {
            float my_score = -INFINITY;
            for (int j = 0; j < tile_len; ++j) {
                const float* k_row = k_tile + j * head_dim;
                float dot = 0.0f;
                for (int r = 0; r < elems_per_lane; ++r) {
                    const int d = lane + r * kWarpSize;
                    if (d < head_dim) {
                        dot = fmaf(q_reg[r], k_row[d], dot);
                    }
                }
                dot = warp_reduce_sum(dot);
                if (lane == j) {
                    const int j_abs = k_start + j;
                    const int jh = j_abs / w_sp;
                    const int jw = j_abs % w_sp;
                    float s = dot;
                    if (rpb_table != nullptr) {
                        const int rh = ih - jh + (h_sp - 1);
                        const int rw = iw - jw + (w_sp - 1);
                        s += rpb_table[(rh * rpb_stride + rw) * num_heads + head];
                    }
                    if (has_shift) {
                        const int label_j =
                            shift_region_1d(wy * h_sp + jh, hp, h_sp, shift_h) * 3
                            + shift_region_1d(wx * w_sp + jw, wp, w_sp, shift_w);
                        if (label_i != label_j) {
                            s += -100.0f;
                        }
                    }
                    my_score = s;
                }
            }

            const float m_tile = warp_reduce_max(my_score);
            const float m_new = fmaxf(m_i, m_tile);
            const float alpha =
                (m_i == -INFINITY || m_new == -INFINITY) ? 0.0f : expf(m_i - m_new);
            const float p_lane =
                (lane < tile_len && m_new > -INFINITY) ? expf(my_score - m_new) : 0.0f;
            const float l_tile = warp_reduce_sum(p_lane);

            for (int r = 0; r < elems_per_lane; ++r) {
                acc[r] *= alpha;
            }
            for (int j = 0; j < tile_len; ++j) {
                const float pj = __shfl_sync(0xffffffffu, p_lane, j);
                const float* v_row = v_tile + j * head_dim;
                for (int r = 0; r < elems_per_lane; ++r) {
                    const int d = lane + r * kWarpSize;
                    if (d < head_dim) {
                        acc[r] = fmaf(pj, v_row[d], acc[r]);
                    }
                }
            }

            l_i = l_i * alpha + l_tile;
            m_i = m_new;
        }
        __syncthreads();
    }

    if (q_valid) {
        const float inv_l = (l_i > 0.0f) ? __fdiv_rn(1.0f, l_i) : 0.0f;
        T* o_row = out + (static_cast<int64_t>(bw) * win_n + q_idx) * c + h_off;
        for (int r = 0; r < elems_per_lane; ++r) {
            const int d = lane + r * kWarpSize;
            if (d < head_dim) {
                o_row[d] = store_f32<T>(acc[r] * inv_l);
            }
        }
    }
}

template <typename T>
__global__ void window_partition_shift_kernel(
    const T* __restrict__ src,
    T* __restrict__ dst,
    int batch,
    int h,
    int w,
    int hp,
    int wp,
    int c,
    int h_sp,
    int w_sp,
    int shift_h,
    int shift_w) {
    const int n_wy = hp / h_sp;
    const int n_wx = wp / w_sp;
    const int n_w = n_wy * n_wx;
    const int win_n = h_sp * w_sp;
    const int64_t total = static_cast<int64_t>(batch) * n_w * win_n * c;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const int ci = static_cast<int>(idx % c);
    int64_t tmp = idx / c;
    const int tok = static_cast<int>(tmp % win_n);
    tmp /= win_n;
    const int w_idx = static_cast<int>(tmp % n_w);
    const int b = static_cast<int>(tmp / n_w);

    const int ly = tok / w_sp;
    const int lx = tok % w_sp;
    const int wy = w_idx / n_wx;
    const int wx = w_idx % n_wx;

    const int gy = wy * h_sp + ly;
    const int gx = wx * w_sp + lx;
    const int sy = (gy + shift_h) % hp;
    const int sx = (gx + shift_w) % wp;

    if (sy < h && sx < w) {
        dst[idx] = src[((static_cast<int64_t>(b) * h + sy) * w + sx) * c + ci];
    } else {
        dst[idx] = store_f32<T>(0.0f);
    }
}

template <typename T>
__global__ void window_unpartition_unshift_kernel(
    const T* __restrict__ src,
    T* __restrict__ dst,
    int batch,
    int h,
    int w,
    int hp,
    int wp,
    int c,
    int h_sp,
    int w_sp,
    int shift_h,
    int shift_w) {
    const int n_wy = hp / h_sp;
    const int n_wx = wp / w_sp;
    const int n_w = n_wy * n_wx;
    const int win_n = h_sp * w_sp;
    const int64_t total = static_cast<int64_t>(batch) * h * w * c;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const int ci = static_cast<int>(idx % c);
    int64_t tmp = idx / c;
    const int ox = static_cast<int>(tmp % w);
    tmp /= w;
    const int oy = static_cast<int>(tmp % h);
    const int b = static_cast<int>(tmp / h);

    const int sh_mod = shift_h % hp;
    const int sw_mod = shift_w % wp;
    const int gy = (oy + hp - sh_mod) % hp;
    const int gx = (ox + wp - sw_mod) % wp;

    const int wy = gy / h_sp;
    const int ly = gy % h_sp;
    const int wx = gx / w_sp;
    const int lx = gx % w_sp;

    const int w_idx = wy * n_wx + wx;
    const int tok = ly * w_sp + lx;
    dst[idx] = src[((static_cast<int64_t>(b) * n_w + w_idx) * win_n + tok) * c + ci];
}

template <typename T>
__global__ void unary_kernel(
    const T* __restrict__ src,
    T* __restrict__ dst,
    int op,
    float param,
    int64_t count) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }
    const float v = load_f32(src[idx]);
    float out = v;
    if (op == 0) {
        // ReLU
        out = fmaxf(v, 0.0f);
    } else if (op == 1) {
        // Exact GELU(approximate="none"): 0.5 * x * (1 + erf(x / sqrt(2)))
        out = 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));
    } else if (op == 2) {
        // Sigmoid
        out = exact_sigmoid_f32(v);
    } else if (op == 3) {
        // 2 * Sigmoid (DCNv2 modulator)
        out = 2.0f * exact_sigmoid_f32(v);
    } else if (op == 4) {
        // LeakyReLU
        out = v >= 0.0f ? v : v * param;
    }
    dst[idx] = store_f32<T>(out);
}

template <typename T>
__global__ void batch_norm_eval_nchw_kernel(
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

template <typename T>
__global__ void bilinear_interpolate_nchw_kernel(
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
__global__ void __launch_bounds__(256) bicubic_interpolate_nchw_kernel(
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
__global__ void mul_spatial_gate_nchw_kernel(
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
__global__ void adaptive_avg_pool2d_1x1_kernel(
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

template <typename T>
__global__ void mul_elementwise_kernel(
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

__global__ void l2_normalize_rows_f32_kernel(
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

__global__ void scale_softmax_rows_f32_kernel(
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

__global__ void aim_gate_fuse_f32_kernel(
    const float* __restrict__ attened_blc,
    const float* __restrict__ conv_nchw,
    const float* __restrict__ c_map,
    const float* __restrict__ s_map,
    float* __restrict__ out_blc,
    int batch,
    int channels,
    int64_t hw,
    int swapped) {
    const int64_t total = static_cast<int64_t>(batch) * hw * channels;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int c = static_cast<int>(idx % channels);
    const int64_t tmp = idx / channels;
    const int64_t pos = tmp % hw;
    const int b = static_cast<int>(tmp / hw);

    const float c_gate = exact_sigmoid_f32(c_map[static_cast<int64_t>(b) * channels + c]);
    const float s_gate = exact_sigmoid_f32(s_map[static_cast<int64_t>(b) * hw + pos]);
    const float a_val = attened_blc[idx];
    const float conv_val = conv_nchw[(static_cast<int64_t>(b) * channels + c) * hw + pos];

    if (swapped == 0) {
        out_blc[idx] = fmaf(a_val, c_gate, conv_val * s_gate);
    } else {
        out_blc[idx] = fmaf(a_val, s_gate, conv_val * c_gate);
    }
}

}  // namespace
}  // namespace strassen_conv

extern "C" {

STRASSEN_EXPORT int strassen_group_norm_bf16(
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
    strassen_conv::group_norm_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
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

STRASSEN_EXPORT int strassen_group_norm_f16(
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
    strassen_conv::group_norm_kernel<__half><<<blocks, kThreads, 0, stream>>>(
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

STRASSEN_EXPORT int strassen_im2col_nchw_strip_bf16(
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
    strassen_conv::im2col_nchw_strip_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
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

STRASSEN_EXPORT int strassen_im2col_nchw_strip_f16(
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
    strassen_conv::im2col_nchw_strip_kernel<__half><<<blocks, kThreads, 0, stream>>>(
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

STRASSEN_EXPORT int strassen_bias_nhwc_to_nchw_strip_bf16(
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
    strassen_conv::bias_nhwc_to_nchw_strip_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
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

STRASSEN_EXPORT int strassen_bias_nhwc_to_nchw_strip_f16(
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
    strassen_conv::bias_nhwc_to_nchw_strip_kernel<__half><<<blocks, kThreads, 0, stream>>>(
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

STRASSEN_EXPORT int strassen_nchw_to_nhwc_bf16(
    const void* src,
    void* dst,
    int batch,
    int channels,
    int64_t hw,
    cudaStream_t stream) {
    if (batch <= 0 || channels <= 0 || hw <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    return static_cast<int>(strassen_launch_batched_transpose_bf16(
        src, dst, batch, static_cast<int64_t>(channels), hw, stream));
}

STRASSEN_EXPORT int strassen_nhwc_to_nchw_bf16(
    const void* src,
    void* dst,
    int batch,
    int channels,
    int64_t hw,
    cudaStream_t stream) {
    if (batch <= 0 || channels <= 0 || hw <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    return static_cast<int>(strassen_launch_batched_transpose_bf16(
        src, dst, batch, hw, static_cast<int64_t>(channels), stream));
}

STRASSEN_EXPORT int strassen_add_nchw_bias_bf16(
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
    strassen_conv::add_nchw_bias_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(y),
        static_cast<const __nv_bfloat16*>(bias),
        batch,
        channels,
        hw);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_add_nchw_bias_f16(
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
    strassen_conv::add_nchw_bias_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<__half*>(y),
        static_cast<const __half*>(bias),
        batch,
        channels,
        hw);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_layer_norm_affine_bf16(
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
    strassen_conv::layer_norm_affine_kernel<__nv_bfloat16><<<static_cast<unsigned int>(rows), kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(weight),
        static_cast<const __nv_bfloat16*>(bias),
        static_cast<__nv_bfloat16*>(out),
        rows,
        dim,
        eps);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_layer_norm_affine_f16(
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
    strassen_conv::layer_norm_affine_kernel<__half><<<static_cast<unsigned int>(rows), kThreads, 0, stream>>>(
        static_cast<const __half*>(x),
        static_cast<const __half*>(weight),
        static_cast<const __half*>(bias),
        static_cast<__half*>(out),
        rows,
        dim,
        eps);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_geglu_bf16(
    const void* proj,
    void* out,
    int64_t rows,
    int inner_dim,
    cudaStream_t stream) {
    if (rows <= 0 || inner_dim <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    const int64_t total = rows * inner_dim;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    strassen_conv::geglu_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(proj),
        static_cast<__nv_bfloat16*>(out),
        rows,
        inner_dim);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_broadcast_time_emb_add_bf16(
    void* x,
    const void* temb,
    int batch,
    int channels,
    int64_t hw,
    cudaStream_t stream) {
    if (batch <= 0 || channels <= 0 || hw <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    const int64_t total = static_cast<int64_t>(batch) * channels * hw;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    strassen_conv::broadcast_time_emb_add_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(temb),
        batch,
        channels,
        hw);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_upsample_nearest_2x_bf16(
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
    strassen_conv::upsample_nearest_2x_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src),
        static_cast<__nv_bfloat16*>(dst),
        batch,
        channels,
        h_in,
        w_in);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_channel_concat_bf16(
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
    strassen_conv::channel_concat_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(a),
        static_cast<const __nv_bfloat16*>(b),
        static_cast<__nv_bfloat16*>(out),
        batch,
        c_a,
        c_b,
        hw);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_add_residual_bf16(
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
    strassen_conv::add_residual_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(dst),
        static_cast<const __nv_bfloat16*>(a),
        static_cast<const __nv_bfloat16*>(b),
        count);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_add_residual_f16(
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
    strassen_conv::add_residual_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<__half*>(dst),
        static_cast<const __half*>(a),
        static_cast<const __half*>(b),
        count);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_scale_bf16(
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
    strassen_conv::scale_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src),
        static_cast<__nv_bfloat16*>(dst),
        scale,
        count);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_scale_f16(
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
    strassen_conv::scale_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __half*>(src),
        static_cast<__half*>(dst),
        scale,
        count);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_cfg_blend_bf16(
    const void* uncond,
    const void* cond,
    void* out,
    float guidance,
    int64_t count,
    cudaStream_t stream) {
    if (count <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((count + kThreads - 1) / kThreads);
    strassen_conv::cfg_blend_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(uncond),
        static_cast<const __nv_bfloat16*>(cond),
        static_cast<__nv_bfloat16*>(out),
        guidance,
        count);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_flash_sdpa_hd512_bf16(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    int batch,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim,
    float scale,
    cudaStream_t stream) {
    if (batch <= 0 || heads <= 0 || seq_q <= 0 || seq_k <= 0 || head_dim <= 0
        || head_dim > strassen_conv::kSdpa512MaxHeadDim) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const float eff_scale = scale > 0.0f ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    const dim3 grid(
        static_cast<unsigned int>((seq_q + strassen_conv::kSdpa512Warps - 1) / strassen_conv::kSdpa512Warps),
        static_cast<unsigned int>(heads),
        static_cast<unsigned int>(batch));
    const dim3 block(strassen_conv::kSdpa512Warps * strassen_conv::kWarpSize, 1, 1);
    const size_t smem_bytes =
        2 * static_cast<size_t>(strassen_conv::kSdpa512Bc) * static_cast<size_t>(head_dim)
        * sizeof(__nv_bfloat16);
    strassen_conv::flash_sdpa_hd512_kernel<__nv_bfloat16><<<grid, block, smem_bytes, stream>>>(
        static_cast<const __nv_bfloat16*>(q),
        static_cast<const __nv_bfloat16*>(k),
        static_cast<const __nv_bfloat16*>(v),
        static_cast<__nv_bfloat16*>(out),
        heads,
        seq_q,
        seq_k,
        head_dim,
        eff_scale);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_flash_sdpa_hd512_f16(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    int batch,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim,
    float scale,
    cudaStream_t stream) {
    if (batch <= 0 || heads <= 0 || seq_q <= 0 || seq_k <= 0 || head_dim <= 0
        || head_dim > strassen_conv::kSdpa512MaxHeadDim) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const float eff_scale = scale > 0.0f ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    const dim3 grid(
        static_cast<unsigned int>((seq_q + strassen_conv::kSdpa512Warps - 1) / strassen_conv::kSdpa512Warps),
        static_cast<unsigned int>(heads),
        static_cast<unsigned int>(batch));
    const dim3 block(strassen_conv::kSdpa512Warps * strassen_conv::kWarpSize, 1, 1);
    const size_t smem_bytes =
        2 * static_cast<size_t>(strassen_conv::kSdpa512Bc) * static_cast<size_t>(head_dim)
        * sizeof(__half);
    strassen_conv::flash_sdpa_hd512_kernel<__half><<<grid, block, smem_bytes, stream>>>(
        static_cast<const __half*>(q),
        static_cast<const __half*>(k),
        static_cast<const __half*>(v),
        static_cast<__half*>(out),
        heads,
        seq_q,
        seq_k,
        head_dim,
        eff_scale);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_flux2_unpatchify_bn_bf16(
    const void* tokens_bf16,
    const float* running_mean_f32,
    const float* running_var_f32,
    void* out_nchw_bf16,
    int rows,
    int cols,
    int z_channels,
    float bn_eps,
    cudaStream_t stream) {
    if (rows <= 0 || cols <= 0 || z_channels <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = static_cast<int64_t>(rows) * cols * z_channels * 4;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    strassen_conv::flux2_unpatchify_bn_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(tokens_bf16),
        running_mean_f32,
        running_var_f32,
        static_cast<__nv_bfloat16*>(out_nchw_bf16),
        rows,
        cols,
        z_channels,
        bn_eps);
    return static_cast<int>(cudaGetLastError());
}

// ============================================================================
// Vision & Strict-FP32 C-ABI Exports (BiRefNet BF16 + DAT2 FP32)
// ============================================================================

STRASSEN_EXPORT int strassen_add_bias_f32(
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
    strassen_conv::add_bias_f32_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<float*>(x),
        static_cast<const float*>(bias),
        rows,
        cols);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_layer_norm_affine_f32(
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
    strassen_conv::layer_norm_affine_f32_kernel<<<static_cast<unsigned int>(rows), kThreads, 0, stream>>>(
        static_cast<const float*>(x),
        static_cast<const float*>(weight),
        static_cast<const float*>(bias),
        static_cast<float*>(out),
        rows,
        dim,
        eps);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_im2col_nchw_strip_f32(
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
    strassen_conv::im2col_nchw_strip_f32_kernel<<<blocks, kThreads, 0, stream>>>(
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

STRASSEN_EXPORT int strassen_bias_nhwc_to_nchw_strip_f32(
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
    strassen_conv::bias_nhwc_to_nchw_strip_f32_kernel<<<blocks, kThreads, 0, stream>>>(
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

STRASSEN_EXPORT int strassen_depthwise_conv2d_bf16(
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
    strassen_conv::depthwise_conv2d_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(weight),
        static_cast<const __nv_bfloat16*>(bias),
        static_cast<__nv_bfloat16*>(out),
        batch, channels, h_in, w_in, k_h, k_w, pad_h, pad_w, stride_h, stride_w, dil_h, dil_w, h_out, w_out);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_depthwise_conv2d_f16(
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
    strassen_conv::depthwise_conv2d_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __half*>(x),
        static_cast<const __half*>(weight),
        static_cast<const __half*>(bias),
        static_cast<__half*>(out),
        batch, channels, h_in, w_in, k_h, k_w, pad_h, pad_w, stride_h, stride_w, dil_h, dil_w, h_out, w_out);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_depthwise_conv2d_f32(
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
    strassen_conv::depthwise_conv2d_kernel<float><<<blocks, kThreads, 0, stream>>>(
        static_cast<const float*>(x),
        static_cast<const float*>(weight),
        static_cast<const float*>(bias),
        static_cast<float*>(out),
        batch, channels, h_in, w_in, k_h, k_w, pad_h, pad_w, stride_h, stride_w, dil_h, dil_w, h_out, w_out);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_deform_im2col_bf16(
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
    strassen_conv::deform_im2col_strip_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(input),
        static_cast<const __nv_bfloat16*>(offset),
        static_cast<const __nv_bfloat16*>(mask),
        static_cast<__nv_bfloat16*>(col),
        batch, c_in, h_in, w_in, k_h, k_w, pad_h, pad_w, stride_h, stride_w,
        dil_h, dil_w, offset_groups, h_out, w_out, h_out_start, strip_h);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_deform_im2col_f32(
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
    strassen_conv::deform_im2col_strip_kernel<float><<<blocks, kThreads, 0, stream>>>(
        static_cast<const float*>(input),
        static_cast<const float*>(offset),
        static_cast<const float*>(mask),
        static_cast<float*>(col),
        batch, c_in, h_in, w_in, k_h, k_w, pad_h, pad_w, stride_h, stride_w,
        dil_h, dil_w, offset_groups, h_out, w_out, h_out_start, strip_h);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_window_attn_bf16(
    const void* qkv,
    const float* rpb_table,
    void* out,
    int b_win,
    int num_heads,
    int head_dim,
    int h_sp,
    int w_sp,
    int hp,
    int wp,
    int shift_h,
    int shift_w,
    float scale,
    cudaStream_t stream) {
    if (b_win <= 0 || num_heads <= 0 || head_dim <= 0
        || head_dim > strassen_conv::kWinAttnMaxHeadDim
        || h_sp <= 0 || w_sp <= 0 || hp <= 0 || wp <= 0
        || (hp % h_sp) != 0 || (wp % w_sp) != 0 || shift_h < 0 || shift_w < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int win_n = h_sp * w_sp;
    const float eff_scale = scale > 0.0f ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    const dim3 grid(
        static_cast<unsigned int>(b_win),
        static_cast<unsigned int>(num_heads),
        static_cast<unsigned int>((win_n + strassen_conv::kWinAttnWarps - 1) / strassen_conv::kWinAttnWarps));
    const dim3 block(strassen_conv::kWinAttnWarps * strassen_conv::kWarpSize, 1, 1);
    const size_t smem_bytes =
        2 * static_cast<size_t>(strassen_conv::kWinAttnBc) * static_cast<size_t>(head_dim) * sizeof(float);
    strassen_conv::window_attn_kernel<__nv_bfloat16><<<grid, block, smem_bytes, stream>>>(
        static_cast<const __nv_bfloat16*>(qkv),
        rpb_table,
        static_cast<__nv_bfloat16*>(out),
        num_heads, head_dim, h_sp, w_sp, hp, wp, shift_h, shift_w, eff_scale);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_window_attn_f32(
    const void* qkv,
    const float* rpb_table,
    void* out,
    int b_win,
    int num_heads,
    int head_dim,
    int h_sp,
    int w_sp,
    int hp,
    int wp,
    int shift_h,
    int shift_w,
    float scale,
    cudaStream_t stream) {
    if (b_win <= 0 || num_heads <= 0 || head_dim <= 0
        || head_dim > strassen_conv::kWinAttnMaxHeadDim
        || h_sp <= 0 || w_sp <= 0 || hp <= 0 || wp <= 0
        || (hp % h_sp) != 0 || (wp % w_sp) != 0 || shift_h < 0 || shift_w < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int win_n = h_sp * w_sp;
    const float eff_scale = scale > 0.0f ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    const dim3 grid(
        static_cast<unsigned int>(b_win),
        static_cast<unsigned int>(num_heads),
        static_cast<unsigned int>((win_n + strassen_conv::kWinAttnWarps - 1) / strassen_conv::kWinAttnWarps));
    const dim3 block(strassen_conv::kWinAttnWarps * strassen_conv::kWarpSize, 1, 1);
    const size_t smem_bytes =
        2 * static_cast<size_t>(strassen_conv::kWinAttnBc) * static_cast<size_t>(head_dim) * sizeof(float);
    strassen_conv::window_attn_kernel<float><<<grid, block, smem_bytes, stream>>>(
        static_cast<const float*>(qkv),
        rpb_table,
        static_cast<float*>(out),
        num_heads, head_dim, h_sp, w_sp, hp, wp, shift_h, shift_w, eff_scale);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_window_partition_shift_bf16(
    const void* src,
    void* dst,
    int batch,
    int h,
    int w,
    int hp,
    int wp,
    int c,
    int h_sp,
    int w_sp,
    int shift_h,
    int shift_w,
    cudaStream_t stream) {
    if (batch <= 0 || h <= 0 || w <= 0 || hp < h || wp < w || c <= 0
        || h_sp <= 0 || w_sp <= 0 || (hp % h_sp) != 0 || (wp % w_sp) != 0
        || shift_h < 0 || shift_w < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = static_cast<int64_t>(batch) * hp * wp * c;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    strassen_conv::window_partition_shift_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src),
        static_cast<__nv_bfloat16*>(dst),
        batch, h, w, hp, wp, c, h_sp, w_sp, shift_h, shift_w);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_window_partition_shift_f32(
    const void* src,
    void* dst,
    int batch,
    int h,
    int w,
    int hp,
    int wp,
    int c,
    int h_sp,
    int w_sp,
    int shift_h,
    int shift_w,
    cudaStream_t stream) {
    if (batch <= 0 || h <= 0 || w <= 0 || hp < h || wp < w || c <= 0
        || h_sp <= 0 || w_sp <= 0 || (hp % h_sp) != 0 || (wp % w_sp) != 0
        || shift_h < 0 || shift_w < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = static_cast<int64_t>(batch) * hp * wp * c;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    strassen_conv::window_partition_shift_kernel<float><<<blocks, kThreads, 0, stream>>>(
        static_cast<const float*>(src),
        static_cast<float*>(dst),
        batch, h, w, hp, wp, c, h_sp, w_sp, shift_h, shift_w);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_window_unpartition_unshift_bf16(
    const void* src,
    void* dst,
    int batch,
    int h,
    int w,
    int hp,
    int wp,
    int c,
    int h_sp,
    int w_sp,
    int shift_h,
    int shift_w,
    cudaStream_t stream) {
    if (batch <= 0 || h <= 0 || w <= 0 || hp < h || wp < w || c <= 0
        || h_sp <= 0 || w_sp <= 0 || (hp % h_sp) != 0 || (wp % w_sp) != 0
        || shift_h < 0 || shift_w < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = static_cast<int64_t>(batch) * h * w * c;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    strassen_conv::window_unpartition_unshift_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src),
        static_cast<__nv_bfloat16*>(dst),
        batch, h, w, hp, wp, c, h_sp, w_sp, shift_h, shift_w);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_window_unpartition_unshift_f32(
    const void* src,
    void* dst,
    int batch,
    int h,
    int w,
    int hp,
    int wp,
    int c,
    int h_sp,
    int w_sp,
    int shift_h,
    int shift_w,
    cudaStream_t stream) {
    if (batch <= 0 || h <= 0 || w <= 0 || hp < h || wp < w || c <= 0
        || h_sp <= 0 || w_sp <= 0 || (hp % h_sp) != 0 || (wp % w_sp) != 0
        || shift_h < 0 || shift_w < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = static_cast<int64_t>(batch) * h * w * c;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    strassen_conv::window_unpartition_unshift_kernel<float><<<blocks, kThreads, 0, stream>>>(
        static_cast<const float*>(src),
        static_cast<float*>(dst),
        batch, h, w, hp, wp, c, h_sp, w_sp, shift_h, shift_w);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_unary_bf16(
    const void* src,
    void* dst,
    int op,
    float param,
    int64_t count,
    cudaStream_t stream) {
    if (op < 0 || op > 4) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (count <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((count + kThreads - 1) / kThreads);
    strassen_conv::unary_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src),
        static_cast<__nv_bfloat16*>(dst),
        op, param, count);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_unary_f16(
    const void* src,
    void* dst,
    int op,
    float param,
    int64_t count,
    cudaStream_t stream) {
    if (op < 0 || op > 4) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (count <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((count + kThreads - 1) / kThreads);
    strassen_conv::unary_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __half*>(src),
        static_cast<__half*>(dst),
        op, param, count);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_unary_f32(
    const void* src,
    void* dst,
    int op,
    float param,
    int64_t count,
    cudaStream_t stream) {
    if (op < 0 || op > 4) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (count <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((count + kThreads - 1) / kThreads);
    strassen_conv::unary_kernel<float><<<blocks, kThreads, 0, stream>>>(
        static_cast<const float*>(src),
        static_cast<float*>(dst),
        op, param, count);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_batch_norm_eval_nchw_bf16(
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
    strassen_conv::batch_norm_eval_nchw_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x),
        weight, bias, running_mean, running_var,
        static_cast<__nv_bfloat16*>(out),
        batch, channels, hw, eps, abs_var);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_batch_norm_eval_nchw_f16(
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
    strassen_conv::batch_norm_eval_nchw_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __half*>(x),
        weight, bias, running_mean, running_var,
        static_cast<__half*>(out),
        batch, channels, hw, eps, abs_var);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_batch_norm_eval_nchw_f32(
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
    strassen_conv::batch_norm_eval_nchw_kernel<float><<<blocks, kThreads, 0, stream>>>(
        static_cast<const float*>(x),
        weight, bias, running_mean, running_var,
        static_cast<float*>(out),
        batch, channels, hw, eps, abs_var);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_bilinear_interpolate_nchw_bf16(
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
    strassen_conv::bilinear_interpolate_nchw_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src),
        static_cast<__nv_bfloat16*>(dst),
        batch, channels, in_h, in_w, out_h, out_w, align_corners);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_bilinear_interpolate_nchw_f16(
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
    strassen_conv::bilinear_interpolate_nchw_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __half*>(src),
        static_cast<__half*>(dst),
        batch, channels, in_h, in_w, out_h, out_w, align_corners);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_bilinear_interpolate_nchw_f32(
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
    strassen_conv::bilinear_interpolate_nchw_kernel<float><<<blocks, kThreads, 0, stream>>>(
        static_cast<const float*>(src),
        static_cast<float*>(dst),
        batch, channels, in_h, in_w, out_h, out_w, align_corners);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_bicubic_interpolate_nchw_bf16(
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
    strassen_conv::bicubic_interpolate_nchw_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src),
        static_cast<__nv_bfloat16*>(dst),
        batch, channels, in_h, in_w, out_h, out_w, align_corners);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_bicubic_interpolate_nchw_f16(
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
    strassen_conv::bicubic_interpolate_nchw_kernel<__half><<<grid, block, 0, stream>>>(
        static_cast<const __half*>(src),
        static_cast<__half*>(dst),
        batch, channels, in_h, in_w, out_h, out_w, align_corners);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_bicubic_interpolate_nchw_f32(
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
    strassen_conv::bicubic_interpolate_nchw_kernel<float><<<grid, block, 0, stream>>>(
        static_cast<const float*>(src),
        static_cast<float*>(dst),
        batch, channels, in_h, in_w, out_h, out_w, align_corners);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_nchw_to_rgb8_bf16(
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
    strassen_conv::nchw_to_rgb8_neg1_pos1_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src),
        static_cast<uint8_t*>(dst),
        batch, hw);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_nchw_to_rgb8_f16(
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
    strassen_conv::nchw_to_rgb8_neg1_pos1_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __half*>(src),
        static_cast<uint8_t*>(dst),
        batch, hw);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_nchw_to_rgb8_f32(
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
    strassen_conv::nchw_to_rgb8_neg1_pos1_kernel<float><<<blocks, kThreads, 0, stream>>>(
        static_cast<const float*>(src),
        static_cast<uint8_t*>(dst),
        batch, hw);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_mul_spatial_gate_nchw_bf16(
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
    strassen_conv::mul_spatial_gate_nchw_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(gate),
        static_cast<__nv_bfloat16*>(out),
        batch, channels, hw);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_mul_spatial_gate_nchw_f16(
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
    strassen_conv::mul_spatial_gate_nchw_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __half*>(x),
        static_cast<const __half*>(gate),
        static_cast<__half*>(out),
        batch, channels, hw);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_mul_spatial_gate_nchw_f32(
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
    strassen_conv::mul_spatial_gate_nchw_kernel<float><<<blocks, kThreads, 0, stream>>>(
        static_cast<const float*>(x),
        static_cast<const float*>(gate),
        static_cast<float*>(out),
        batch, channels, hw);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_adaptive_avg_pool2d_1x1_bf16(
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
    strassen_conv::adaptive_avg_pool2d_1x1_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<__nv_bfloat16*>(out),
        batch, channels, hw);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_adaptive_avg_pool2d_1x1_f16(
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
    strassen_conv::adaptive_avg_pool2d_1x1_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __half*>(x),
        static_cast<__half*>(out),
        batch, channels, hw);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_adaptive_avg_pool2d_1x1_f32(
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
    strassen_conv::adaptive_avg_pool2d_1x1_kernel<float><<<blocks, kThreads, 0, stream>>>(
        static_cast<const float*>(x),
        static_cast<float*>(out),
        batch, channels, hw);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_mul_bf16(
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
    strassen_conv::mul_elementwise_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(a),
        static_cast<const __nv_bfloat16*>(b),
        static_cast<__nv_bfloat16*>(out),
        count);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_mul_f16(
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
    strassen_conv::mul_elementwise_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __half*>(a),
        static_cast<const __half*>(b),
        static_cast<__half*>(out),
        count);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_mul_f32(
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
    strassen_conv::mul_elementwise_kernel<float><<<blocks, kThreads, 0, stream>>>(
        static_cast<const float*>(a),
        static_cast<const float*>(b),
        static_cast<float*>(out),
        count);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_l2_normalize_rows_f32(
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
    strassen_conv::l2_normalize_rows_f32_kernel<<<static_cast<unsigned int>(rows), kThreads, 0, stream>>>(
        static_cast<const float*>(src),
        static_cast<float*>(dst),
        rows, cols, eps);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_scale_softmax_rows_f32(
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
    strassen_conv::scale_softmax_rows_f32_kernel<<<static_cast<unsigned int>(total_rows), kThreads, 0, stream>>>(
        static_cast<float*>(x),
        scales,
        total_rows, num_heads, rows_per_head, cols);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_aim_gate_fuse_f32(
    const void* attened_blc,
    const void* conv_nchw,
    const void* c_map,
    const void* s_map,
    void* out_blc,
    int batch,
    int channels,
    int64_t hw,
    int swapped,
    cudaStream_t stream) {
    if (batch <= 0 || channels <= 0 || hw <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = static_cast<int64_t>(batch) * hw * channels;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    strassen_conv::aim_gate_fuse_f32_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const float*>(attened_blc),
        static_cast<const float*>(conv_nchw),
        static_cast<const float*>(c_map),
        static_cast<const float*>(s_map),
        static_cast<float*>(out_blc),
        batch, channels, hw, swapped);
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
