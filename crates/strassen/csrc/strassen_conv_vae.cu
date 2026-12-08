// SPDX-License-Identifier: Apache-2.0
// Pure CUDA Runtime BF16 Conv2d (strip-tiled im2col + bias/transpose), GroupNorm+SiLU,
// LayerNorm, GEGLU, Upsample2x, ChannelConcat, CFG blend, VAE head_dim<=512 Flash SDPA,
// and FLUX.2 batch-norm unpatchify kernels for `sdxl` & `AutoencoderKL` / `AutoencoderKLFlux2`.
//
// Zero Python, zero PyTorch, zero Triton headers — compiled by `build_sidecar.sh` into
// `libstrassen_kernels_sm{arch}.so` without `--use_fast_math` (exact IEEE-754 fp32 reductions).

#include <cuda_bf16.h>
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

// ============================================================================
// 1. GroupNorm (+ optional fused SiLU) on NCHW [B, C, HW]
// ============================================================================

__global__ void group_norm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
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
        sum += bf16_to_f32(x[base + i]);
    }
    const float mean = block_reduce_sum(sum, smem) / static_cast<float>(group_elems);

    // Pass 2: exact FP32 centered variance.
    float var_sum = 0.0f;
    for (int64_t i = threadIdx.x; i < group_elems; i += blockDim.x) {
        const float d = bf16_to_f32(x[base + i]) - mean;
        var_sum = fmaf(d, d, var_sum);
    }
    const float inv_std =
        rsqrtf(block_reduce_sum(var_sum, smem) / static_cast<float>(group_elems) + eps);

    // Pass 3: affine transform + optional SiLU.
    for (int64_t i = threadIdx.x; i < group_elems; i += blockDim.x) {
        const int c = c_start + static_cast<int>(i / hw);
        const float norm = (bf16_to_f32(x[base + i]) - mean) * inv_std;
        const float w = weight != nullptr ? bf16_to_f32(weight[c]) : 1.0f;
        const float bv = bias != nullptr ? bf16_to_f32(bias[c]) : 0.0f;
        float y = fmaf(norm, w, bv);
        if (apply_silu != 0) {
            y = __fdiv_rn(y, 1.0f + expf(-y));
        }
        out[base + i] = f32_to_bf16(y);
    }
}

// ============================================================================
// 2. Strip-tiled im2col NCHW -> row-major [B * strip_h * W_out, C_in * kH * kW]
// ============================================================================

__global__ void im2col_nchw_strip_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ col,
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
        col[idx] = f32_to_bf16(0.0f);
    }
}

// ============================================================================
// 3. Fused bias add + NHWC strip -> NCHW scatter
// ============================================================================

__global__ void bias_nhwc_to_nchw_strip_bf16_kernel(
    const __nv_bfloat16* __restrict__ src_nhwc,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ dst_nchw,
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
    float v = bf16_to_f32(src_nhwc[idx]);
    if (bias != nullptr) {
        v += bf16_to_f32(bias[c]);
    }
    const int64_t dst_idx =
        ((static_cast<int64_t>(b) * c_out + c) * h_out + oh) * w_out + ow;
    dst_nchw[dst_idx] = f32_to_bf16(v);
}

// ============================================================================
// 4. NCHW <-> NHWC layout permutations (bank-conflict-free 32x32 tiled transpose)
// ============================================================================

constexpr int kPermTile = 32;
constexpr int kPermBlockRows = 8;

__global__ void tiled_layout_transpose_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int batch,
    int64_t rows,
    int64_t cols) {
    __shared__ __nv_bfloat16 tile[kPermTile][kPermTile + 1];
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

// ============================================================================
// 5. NCHW channel bias add, affine LayerNorm, and Diffusers GEGLU
//    (Row-major `strassen_add_bias_bf16` is defined once in `strassen_elementwise.cu`.)
// ============================================================================

__global__ void add_nchw_bias_bf16_kernel(
    __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ bias,
    int batch,
    int channels,
    int64_t hw) {
    const int64_t total = static_cast<int64_t>(batch) * channels * hw;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int c = static_cast<int>((idx / hw) % channels);
    y[idx] = f32_to_bf16(bf16_to_f32(y[idx]) + bf16_to_f32(bias[c]));
}

__global__ void layer_norm_affine_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    int64_t rows,
    int dim,
    float eps) {
    __shared__ float smem[32];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const __nv_bfloat16* row_in = x + row * dim;
    __nv_bfloat16* row_out = out + row * dim;

    float sum = 0.0f;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        sum += bf16_to_f32(row_in[c]);
    }
    const float mean = block_reduce_sum(sum, smem) / static_cast<float>(dim);

    float var_sum = 0.0f;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        const float d = bf16_to_f32(row_in[c]) - mean;
        var_sum = fmaf(d, d, var_sum);
    }
    const float inv_std = rsqrtf(block_reduce_sum(var_sum, smem) / static_cast<float>(dim) + eps);

    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        const float norm = (bf16_to_f32(row_in[c]) - mean) * inv_std;
        const float w = weight != nullptr ? bf16_to_f32(weight[c]) : 1.0f;
        const float b = bias != nullptr ? bf16_to_f32(bias[c]) : 0.0f;
        row_out[c] = f32_to_bf16(fmaf(norm, w, b));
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

__global__ void add_residual_bf16_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    int64_t count) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }
    dst[idx] = f32_to_bf16(bf16_to_f32(a[idx]) + bf16_to_f32(b[idx]));
}

__global__ void scale_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    float scale,
    int64_t count) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }
    dst[idx] = f32_to_bf16(bf16_to_f32(src[idx]) * scale);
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

__global__ void __launch_bounds__(kSdpa512Warps * kWarpSize) flash_sdpa_hd512_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ out,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim,
    float scale) {
    extern __shared__ __nv_bfloat16 smem_kv[];
    __nv_bfloat16* k_tile = smem_kv;
    __nv_bfloat16* v_tile = smem_kv + kSdpa512Bc * head_dim;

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
        const __nv_bfloat16* q_row =
            q + (static_cast<int64_t>(b) * seq_q + q_idx) * stride
              + static_cast<int64_t>(head) * head_dim;
        for (int r = 0; r < elems_per_lane; ++r) {
            const int d = lane + r * kWarpSize;
            if (d < head_dim) {
                q_reg[r] = bf16_to_f32(q_row[d]) * scale;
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
                k_tile[idx] = f32_to_bf16(0.0f);
                v_tile[idx] = f32_to_bf16(0.0f);
            }
        }
        __syncthreads();

        if (q_valid) {
            float my_score = -INFINITY;
            for (int j = 0; j < tile_len; ++j) {
                const __nv_bfloat16* k_row = k_tile + j * head_dim;
                float dot = 0.0f;
                for (int r = 0; r < elems_per_lane; ++r) {
                    const int d = lane + r * kWarpSize;
                    if (d < head_dim) {
                        dot = fmaf(q_reg[r], bf16_to_f32(k_row[d]), dot);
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
                const __nv_bfloat16* v_row = v_tile + j * head_dim;
                for (int r = 0; r < elems_per_lane; ++r) {
                    const int d = lane + r * kWarpSize;
                    if (d < head_dim) {
                        acc[r] = fmaf(pj, bf16_to_f32(v_row[d]), acc[r]);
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
        __nv_bfloat16* o_row =
            out + (static_cast<int64_t>(b) * seq_q + q_idx) * stride
                + static_cast<int64_t>(head) * head_dim;
        for (int r = 0; r < elems_per_lane; ++r) {
            const int d = lane + r * kWarpSize;
            if (d < head_dim) {
                o_row[d] = f32_to_bf16(acc[r] * inv_l);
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
    strassen_conv::group_norm_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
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
    strassen_conv::im2col_nchw_strip_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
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
    if (batch <= 0 || c_out <= 0 || h_out <= 0 || w_out <= 0 || strip_h <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = static_cast<int64_t>(batch) * strip_h * w_out * c_out;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    strassen_conv::bias_nhwc_to_nchw_strip_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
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
    const int64_t rows = static_cast<int64_t>(channels);
    const int64_t cols = hw;
    const int64_t tiles_x = (cols + strassen_conv::kPermTile - 1) / strassen_conv::kPermTile;
    const int64_t tiles_y = (rows + strassen_conv::kPermTile - 1) / strassen_conv::kPermTile;
    const dim3 grid(
        static_cast<unsigned int>(tiles_x),
        static_cast<unsigned int>(tiles_y < 65535 ? tiles_y : 65535),
        static_cast<unsigned int>(batch < 65535 ? batch : 65535));
    const dim3 block(strassen_conv::kPermTile, strassen_conv::kPermBlockRows, 1);
    strassen_conv::tiled_layout_transpose_bf16_kernel<<<grid, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src),
        static_cast<__nv_bfloat16*>(dst),
        batch,
        rows,
        cols);
    return static_cast<int>(cudaGetLastError());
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
    const int64_t rows = hw;
    const int64_t cols = static_cast<int64_t>(channels);
    const int64_t tiles_x = (cols + strassen_conv::kPermTile - 1) / strassen_conv::kPermTile;
    const int64_t tiles_y = (rows + strassen_conv::kPermTile - 1) / strassen_conv::kPermTile;
    const dim3 grid(
        static_cast<unsigned int>(tiles_x),
        static_cast<unsigned int>(tiles_y < 65535 ? tiles_y : 65535),
        static_cast<unsigned int>(batch < 65535 ? batch : 65535));
    const dim3 block(strassen_conv::kPermTile, strassen_conv::kPermBlockRows, 1);
    strassen_conv::tiled_layout_transpose_bf16_kernel<<<grid, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src),
        static_cast<__nv_bfloat16*>(dst),
        batch,
        rows,
        cols);
    return static_cast<int>(cudaGetLastError());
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
    strassen_conv::add_nchw_bias_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(y),
        static_cast<const __nv_bfloat16*>(bias),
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
    strassen_conv::layer_norm_affine_bf16_kernel<<<static_cast<unsigned int>(rows), kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(weight),
        static_cast<const __nv_bfloat16*>(bias),
        static_cast<__nv_bfloat16*>(out),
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
    strassen_conv::add_residual_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(dst),
        static_cast<const __nv_bfloat16*>(a),
        static_cast<const __nv_bfloat16*>(b),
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
    strassen_conv::scale_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src),
        static_cast<__nv_bfloat16*>(dst),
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
    strassen_conv::flash_sdpa_hd512_bf16_kernel<<<grid, block, smem_bytes, stream>>>(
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

}  // extern "C"
