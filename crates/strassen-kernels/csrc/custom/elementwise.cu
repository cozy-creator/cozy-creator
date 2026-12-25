// SPDX-License-Identifier: Apache-2.0
// Elementwise arithmetic, bias add, clamp, gather, spatial gate, and sidecar ABI version.
// Compiled WITHOUT `--use_fast_math` (exact IEEE-754 float32 reductions).

#include "cuda_common.cuh"
#include "kernel_table.hpp"
#include "launch.cuh"

#include <utility>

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
    T* STRASSEN_RESTRICT dst,
    const T* STRASSEN_RESTRICT a,
    const T* STRASSEN_RESTRICT b,
    int64_t count) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }
    strassen::let_next_kernel_start();
    strassen::wait_for_previous_kernel();
    dst[idx] = store_f32<T>(load_f32<T>(a[idx]) + load_f32<T>(b[idx]));
}

template <typename T>
__global__ void __launch_bounds__(256) scale_kernel(
    const T* STRASSEN_RESTRICT src,
    T* STRASSEN_RESTRICT dst,
    float scale,
    int64_t count) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }
    strassen::let_next_kernel_start();
    strassen::wait_for_previous_kernel();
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
    const T* STRASSEN_RESTRICT a,
    const T* STRASSEN_RESTRICT b,
    T* STRASSEN_RESTRICT out,
    int64_t count) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }
    strassen::let_next_kernel_start();
    strassen::wait_for_previous_kernel();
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

__global__ void __launch_bounds__(256) moe_weighted_sum_f32_kernel(
    const float* STRASSEN_RESTRICT expert_out,
    const float* STRASSEN_RESTRICT weights,
    float* STRASSEN_RESTRICT dst,
    int32_t m,
    int32_t top_k,
    int32_t hidden,
    int32_t accumulate) {
    strassen::let_next_kernel_start();
    strassen::wait_for_previous_kernel();
    const int64_t total = static_cast<int64_t>(m) * hidden;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int64_t t = idx / hidden;
        const int64_t c = idx % hidden;
        const int64_t w_base = t * top_k;
        float acc = 0.0f;
        for (int32_t k = 0; k < top_k; ++k) {
            const float w = weights[w_base + k];
            const float v = expert_out[(w_base + k) * hidden + c];
            acc += v * w;
        }
        if (accumulate != 0) {
            dst[idx] += acc;
        } else {
            dst[idx] = acc;
        }
    }
}

__device__ __forceinline__ float ple_load_typed_f32(
    const void* ptr,
    int32_t dtype,
    int64_t idx) {
    if (dtype == 0) {
        return static_cast<const float*>(ptr)[idx];
    }
    if (dtype == 1) {
        return __half2float(static_cast<const __half*>(ptr)[idx]);
    }
    return __bfloat162float(static_cast<const __nv_bfloat16*>(ptr)[idx]);
}

__device__ __forceinline__ float ple_gather_col_f32(
    const void* table,
    int32_t table_dtype,
    const int32_t* hash_rows,
    int32_t table_rows,
    int32_t num_heads,
    int32_t d_ple,
    int32_t t,
    int32_t c,
    float inv_heads) {
    float acc = 0.0f;
    const int64_t row_base = static_cast<int64_t>(t) * num_heads;
    for (int32_t h = 0; h < num_heads; ++h) {
        const int32_t row = hash_rows[row_base + h];
        if (row >= 0 && row < table_rows) {
            const int64_t off = static_cast<int64_t>(row) * d_ple + c;
            acc += ple_load_typed_f32(table, table_dtype, off) * inv_heads;
        }
    }
    return acc;
}

__global__ void __launch_bounds__(256) ple_gather_conv_f32_kernel(
    const void* __restrict__ table,
    const int32_t* __restrict__ hash_rows,
    const void* __restrict__ conv_w,
    const float* __restrict__ hist_in,
    float* __restrict__ conved_out,
    int32_t table_rows,
    int32_t table_dtype,
    int32_t conv_w_dtype,
    int32_t m,
    int32_t num_heads,
    int32_t d_ple,
    int32_t kernel_size,
    int32_t dilation,
    int32_t hist_w,
    float inv_heads) {
    const int64_t total = static_cast<int64_t>(m) * d_ple;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int32_t t = static_cast<int32_t>(idx / d_ple);
        const int32_t c = static_cast<int32_t>(idx % d_ple);
        float acc = 0.0f;
        const int64_t w_base = static_cast<int64_t>(c) * kernel_size;
        const int64_t h_base = static_cast<int64_t>(c) * hist_w;
        for (int32_t tap = 0; tap < kernel_size; ++tap) {
            const int32_t lag = (kernel_size - 1 - tap) * dilation;
            float sample = 0.0f;
            if (lag <= t) {
                sample = ple_gather_col_f32(
                    table, table_dtype, hash_rows, table_rows, num_heads, d_ple,
                    t - lag, c, inv_heads);
            } else if (hist_in != nullptr && (lag - t) <= hist_w) {
                sample = hist_in[h_base + (hist_w - (lag - t))];
            }
            const float w_tap = ple_load_typed_f32(conv_w, conv_w_dtype, w_base + tap);
            acc += sample * w_tap;
        }
        conved_out[idx] = acc;
    }
}

__global__ void __launch_bounds__(256) ple_update_hist_f32_kernel(
    const void* __restrict__ table,
    const int32_t* __restrict__ hash_rows,
    const float* __restrict__ hist_in,
    float* __restrict__ hist_out,
    int32_t table_rows,
    int32_t table_dtype,
    int32_t m,
    int32_t num_heads,
    int32_t d_ple,
    int32_t hist_w,
    float inv_heads) {
    const int64_t total = static_cast<int64_t>(d_ple) * hist_w;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int32_t c = static_cast<int32_t>(idx / hist_w);
        const int32_t j = static_cast<int32_t>(idx % hist_w);
        const int32_t offset_from_end = hist_w - 1 - j;
        if (offset_from_end < m) {
            hist_out[idx] = ple_gather_col_f32(
                table, table_dtype, hash_rows, table_rows, num_heads, d_ple,
                m - 1 - offset_from_end, c, inv_heads);
        } else {
            hist_out[idx] = hist_in[static_cast<int64_t>(c) * hist_w + (j + m)];
        }
    }
}

__global__ void __launch_bounds__(256) ple_gate_value_f32_kernel(
    const float* __restrict__ key, const float* __restrict__ query,
    const float* __restrict__ value, float* __restrict__ gated_out,
    int32_t n_tokens, int32_t hc, int32_t d) {
    __shared__ float s_warp[8];
    const int64_t n_pairs = static_cast<int64_t>(n_tokens) * hc;
    const float inv_sqrt_d = 1.0f / sqrtf(static_cast<float>(d));
    for (int64_t pair = static_cast<int64_t>(blockIdx.x); pair < n_pairs; pair += gridDim.x) {
        const float* kr = key + pair * d;
        const float* qr = query + pair * d;
        const float* vr = value + (pair / hc) * d;
        float* out = gated_out + pair * d;
        float dot = 0.0f;
        for (int32_t c = static_cast<int32_t>(threadIdx.x); c < d; c += 256) dot = fmaf(kr[c], qr[c], dot);
        const float s = block_reduce_sum(dot, s_warp) * inv_sqrt_d;
        const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        const float gate = exact_sigmoid_f32(sgn * sqrtf(fmaxf(fabsf(s), 1e-6f)));
        for (int32_t c = static_cast<int32_t>(threadIdx.x); c < d; c += 256) out[c] = vr[c] * gate;
    }
}

__global__ void __launch_bounds__(256) dilated_causal_conv1d_silu_f32_kernel(
    const float* __restrict__ x, const void* __restrict__ conv_w, int32_t conv_w_dtype,
    const float* __restrict__ hist_in, float* __restrict__ out,
    int32_t n_tokens, int32_t channels, int32_t kernel_size, int32_t dilation, int32_t hist_w) {
    const int64_t total = static_cast<int64_t>(n_tokens) * channels;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const int32_t t = static_cast<int32_t>(idx / channels), c = static_cast<int32_t>(idx % channels);
        float acc = 0.0f;
        for (int32_t tap = 0; tap < kernel_size; ++tap) {
            const int32_t lag = (kernel_size - 1 - tap) * dilation;
            float sample = 0.0f;
            if (lag <= t) sample = x[static_cast<int64_t>(t - lag) * channels + c];
            else if (hist_in && (lag - t) <= hist_w) sample = hist_in[static_cast<int64_t>(c) * hist_w + (hist_w - (lag - t))];
            acc = fmaf(sample, ple_load_typed_f32(conv_w, conv_w_dtype, static_cast<int64_t>(c) * kernel_size + tap), acc);
        }
        out[idx] = acc * exact_sigmoid_f32(acc);
    }
}

__global__ void __launch_bounds__(256) dilated_causal_conv1d_hist_f32_kernel(
    const float* __restrict__ x, const float* __restrict__ hist_in, float* __restrict__ hist_out,
    int32_t n_tokens, int32_t channels, int32_t hist_w) {
    const int64_t total = static_cast<int64_t>(channels) * hist_w;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const int32_t c = static_cast<int32_t>(idx / hist_w), j = static_cast<int32_t>(idx % hist_w);
        const int32_t off = hist_w - 1 - j;
        if (off < n_tokens) hist_out[idx] = x[static_cast<int64_t>(n_tokens - 1 - off) * channels + c];
        else hist_out[idx] = hist_in ? hist_in[static_cast<int64_t>(c) * hist_w + (j + n_tokens)] : 0.0f;
    }
}

constexpr int32_t kArgmaxNone = INT_MAX;
constexpr int32_t kArgmaxNoFinite = -1;
constexpr int32_t kArgmaxNan = -2;

__device__ __forceinline__ void argmax_update_elem(
    float val,
    int32_t idx,
    float& best_val,
    int32_t& best_idx) {
    if (::isnan(val)) {
        best_idx = kArgmaxNan;
        best_val = 0.0f;
        return;
    }
    if (best_idx == kArgmaxNan || !::isfinite(val)) {
        return;
    }
    if (best_idx == kArgmaxNone || val > best_val || (val == best_val && idx < best_idx)) {
        best_val = val;
        best_idx = idx;
    }
}

__device__ __forceinline__ void argmax_combine(
    float o_val,
    int32_t o_idx,
    float& best_val,
    int32_t& best_idx) {
    if (best_idx == kArgmaxNan || o_idx == kArgmaxNan) {
        best_idx = kArgmaxNan;
        best_val = 0.0f;
        return;
    }
    if (o_idx == kArgmaxNone) {
        return;
    }
    if (best_idx == kArgmaxNone || o_val > best_val || (o_val == best_val && o_idx < best_idx)) {
        best_val = o_val;
        best_idx = o_idx;
    }
}

__device__ __forceinline__ int32_t argmax_finalize_idx(int32_t idx) {
    if (idx == kArgmaxNan) {
        return kArgmaxNan;
    }
    if (idx == kArgmaxNone || idx < 0) {
        return kArgmaxNoFinite;
    }
    return idx;
}

__global__ void __launch_bounds__(256) argmax_f32_stage1_kernel(
    const float* __restrict__ logits,
    int32_t vocab_size,
    int32_t* __restrict__ dst_token_id,
    float* __restrict__ scratch_vals,
    int32_t* __restrict__ scratch_idxs) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];

    float best_val = -INFINITY;
    int32_t best_idx = kArgmaxNone;

    const int32_t vec_end = vocab_size & ~3;
    int32_t start_scalar = 0;
    const int32_t tid = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    const int32_t stride = static_cast<int32_t>(gridDim.x) * 256;

    if ((reinterpret_cast<uintptr_t>(logits) & 15u) == 0u && vec_end > 0) {
        const float4* __restrict__ logits4 = reinterpret_cast<const float4*>(logits);
        const int32_t n4 = vec_end >> 2;
        for (int32_t i4 = tid; i4 < n4; i4 += stride) {
            const float4 v4 = logits4[i4];
            const int32_t base = i4 << 2;
            argmax_update_elem(v4.x, base + 0, best_val, best_idx);
            argmax_update_elem(v4.y, base + 1, best_val, best_idx);
            argmax_update_elem(v4.z, base + 2, best_val, best_idx);
            argmax_update_elem(v4.w, base + 3, best_val, best_idx);
        }
        start_scalar = vec_end;
    }

    for (int32_t i = start_scalar + tid; i < vocab_size; i += stride) {
        argmax_update_elem(logits[i], i, best_val, best_idx);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float o_val = __shfl_xor_sync(0xffffffffu, best_val, off);
        const int32_t o_idx = __shfl_xor_sync(0xffffffffu, best_idx, off);
        argmax_combine(o_val, o_idx, best_val, best_idx);
    }

    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    if (lane == 0) {
        s_val[warp] = best_val;
        s_idx[warp] = best_idx;
    }
    __syncthreads();

    if (warp == 0) {
        float w_val = (lane < 8) ? s_val[lane] : -INFINITY;
        int32_t w_idx = (lane < 8) ? s_idx[lane] : kArgmaxNone;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float o_val = __shfl_xor_sync(0xffffffffu, w_val, off);
            const int32_t o_idx = __shfl_xor_sync(0xffffffffu, w_idx, off);
            argmax_combine(o_val, o_idx, w_val, w_idx);
        }
        if (lane == 0) {
            if (scratch_vals != nullptr) {
                scratch_vals[blockIdx.x] = w_val;
                scratch_idxs[blockIdx.x] = w_idx;
            } else {
                dst_token_id[0] = argmax_finalize_idx(w_idx);
            }
        }
    }
}

__global__ void __launch_bounds__(256) argmax_f32_stage2_kernel(
    const float* __restrict__ scratch_vals,
    const int32_t* __restrict__ scratch_idxs,
    int32_t nblocks,
    int32_t* __restrict__ dst_token_id) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];

    float best_val = -INFINITY;
    int32_t best_idx = kArgmaxNone;
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < nblocks; i += 256) {
        argmax_combine(scratch_vals[i], scratch_idxs[i], best_val, best_idx);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float o_val = __shfl_xor_sync(0xffffffffu, best_val, off);
        const int32_t o_idx = __shfl_xor_sync(0xffffffffu, best_idx, off);
        argmax_combine(o_val, o_idx, best_val, best_idx);
    }

    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    if (lane == 0) {
        s_val[warp] = best_val;
        s_idx[warp] = best_idx;
    }
    __syncthreads();

    if (warp == 0) {
        float w_val = (lane < 8) ? s_val[lane] : -INFINITY;
        int32_t w_idx = (lane < 8) ? s_idx[lane] : kArgmaxNone;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float o_val = __shfl_xor_sync(0xffffffffu, w_val, off);
            const int32_t o_idx = __shfl_xor_sync(0xffffffffu, w_idx, off);
            argmax_combine(o_val, o_idx, w_val, w_idx);
        }
        if (lane == 0) {
            dst_token_id[0] = argmax_finalize_idx(w_idx);
        }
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
    return strassen::launch(
        add_kernel<__nv_bfloat16>, blocks, kThreads, stream,
        static_cast<__nv_bfloat16*>(dst),
        static_cast<const __nv_bfloat16*>(a),
        static_cast<const __nv_bfloat16*>(b),
        count);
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
    return strassen::launch(
        add_kernel<__half>, blocks, kThreads, stream,
        static_cast<__half*>(dst),
        static_cast<const __half*>(a),
        static_cast<const __half*>(b),
        count);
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
    return strassen::launch(
        scale_kernel<__nv_bfloat16>, blocks, kThreads, stream,
        static_cast<const __nv_bfloat16*>(src),
        static_cast<__nv_bfloat16*>(dst),
        scale,
        count);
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
    return strassen::launch(
        scale_kernel<__half>, blocks, kThreads, stream,
        static_cast<const __half*>(src),
        static_cast<__half*>(dst),
        scale,
        count);
}

STRASSEN_EXPORT int add_bias_f32(
    float* x,
    const float* bias,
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
        x,
        bias,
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
    return strassen::launch(
        mul_kernel<__nv_bfloat16>, blocks, kThreads, stream,
        static_cast<const __nv_bfloat16*>(a),
        static_cast<const __nv_bfloat16*>(b),
        static_cast<__nv_bfloat16*>(out),
        count);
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
    return strassen::launch(
        mul_kernel<__half>, blocks, kThreads, stream,
        static_cast<const __half*>(a),
        static_cast<const __half*>(b),
        static_cast<__half*>(out),
        count);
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
    return strassen::launch(
        mul_kernel<float>, blocks, kThreads, stream,
        static_cast<const float*>(a),
        static_cast<const float*>(b),
        static_cast<float*>(out),
        count);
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

STRASSEN_EXPORT int strassen_moe_weighted_sum_f32(
    const float* expert_out,
    const float* weights,
    float* dst,
    int32_t m,
    int32_t top_k,
    int32_t hidden,
    int32_t accumulate,
    cudaStream_t stream) {
    if (m < 0 || top_k < 0 || hidden < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (m == 0 || top_k == 0 || hidden == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (expert_out == nullptr || weights == nullptr || dst == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int kThreads = 256;
    const int64_t total = static_cast<int64_t>(m) * hidden;
    const unsigned int blocks = grid_1d(total, kThreads);
    return strassen::launch(
        moe_weighted_sum_f32_kernel, blocks, kThreads, stream,
        expert_out, weights, dst, m, top_k, hidden, accumulate);
}

STRASSEN_EXPORT int strassen_ple_gather_conv_f32(
    const void* table,
    const int32_t* hash_rows,
    const void* conv_w,
    const float* hist_in,
    float* conved_out,
    float* hist_out,
    int32_t table_rows,
    int32_t table_dtype,
    int32_t conv_w_dtype,
    int32_t m,
    int32_t num_heads,
    int32_t d_ple,
    int32_t kernel_size,
    int32_t dilation,
    int32_t hist_w,
    cudaStream_t stream) {
    if (table_rows <= 0 || m < 0 || num_heads <= 0 || d_ple < 0 ||
        kernel_size <= 0 || dilation <= 0 || hist_w < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (table_dtype < 0 || table_dtype > 2 || conv_w_dtype < 0 || conv_w_dtype > 2) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    if (m == 0 || d_ple == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (table == nullptr || hash_rows == nullptr || conv_w == nullptr || conved_out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (hist_w > 0 && hist_in == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (hist_out != nullptr && hist_w > 0 && hist_out == hist_in) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const float inv_heads = 1.0f / static_cast<float>(num_heads);
    constexpr int kThreads = 256;
    const int64_t total_out = static_cast<int64_t>(m) * d_ple;
    const unsigned int blocks_out = grid_1d(total_out, kThreads);
    ple_gather_conv_f32_kernel<<<blocks_out, kThreads, 0, stream>>>(
        table, hash_rows, conv_w, hist_in, conved_out,
        table_rows, table_dtype, conv_w_dtype,
        m, num_heads, d_ple, kernel_size, dilation, hist_w, inv_heads);
    const cudaError_t err1 = cudaGetLastError();
    if (err1 != cudaSuccess) {
        return static_cast<int>(err1);
    }
    if (hist_out != nullptr && hist_w > 0) {
        const int64_t total_h = static_cast<int64_t>(d_ple) * hist_w;
        const unsigned int blocks_h = grid_1d(total_h, kThreads);
        ple_update_hist_f32_kernel<<<blocks_h, kThreads, 0, stream>>>(
            table, hash_rows, hist_in, hist_out,
            table_rows, table_dtype,
            m, num_heads, d_ple, hist_w, inv_heads);
        return static_cast<int>(cudaGetLastError());
    }
    return static_cast<int>(cudaSuccess);
}

STRASSEN_EXPORT int strassen_ple_gate_value_f32(
    const float* key, const float* query, const float* value, float* gated_out,
    int32_t n_tokens, int32_t hc, int32_t d, cudaStream_t stream) {
    if (n_tokens < 0 || hc < 0 || d < 0) return static_cast<int>(cudaErrorInvalidValue);
    if (n_tokens == 0 || hc == 0 || d == 0) return static_cast<int>(cudaSuccess);
    if (!key || !query || !value || !gated_out) return static_cast<int>(cudaErrorInvalidValue);
    const int64_t n_pairs = static_cast<int64_t>(n_tokens) * hc;
    ple_gate_value_f32_kernel<<<static_cast<unsigned int>(n_pairs < 65535 ? n_pairs : 65535), 256, 0, stream>>>(
        key, query, value, gated_out, n_tokens, hc, d);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_dilated_causal_conv1d_silu_f32(
    const float* x, const void* conv_w, int32_t conv_w_dtype, const float* hist_in_opt,
    float* out, float* hist_out_opt, int32_t n_tokens, int32_t channels,
    int32_t kernel_size, int32_t dilation, cudaStream_t stream) {
    if (n_tokens < 0 || channels < 0 || kernel_size <= 0 || dilation <= 0) return static_cast<int>(cudaErrorInvalidValue);
    if (conv_w_dtype < 0 || conv_w_dtype > 2) return static_cast<int>(cudaErrorNotSupported);
    if (n_tokens == 0 || channels == 0) return static_cast<int>(cudaSuccess);
    if (!x || !conv_w || !out || out == x) return static_cast<int>(cudaErrorInvalidValue);
    const int64_t hist_w64 = static_cast<int64_t>(kernel_size - 1) * dilation;
    if (hist_w64 > INT_MAX) return static_cast<int>(cudaErrorInvalidValue);
    const int32_t hist_w = static_cast<int32_t>(hist_w64);
    if (hist_out_opt && hist_w > 0 && hist_out_opt == hist_in_opt) return static_cast<int>(cudaErrorInvalidValue);
    dilated_causal_conv1d_silu_f32_kernel<<<grid_1d(static_cast<int64_t>(n_tokens) * channels, 256), 256, 0, stream>>>(
        x, conv_w, conv_w_dtype, hist_in_opt, out, n_tokens, channels, kernel_size, dilation, hist_w);
    const cudaError_t err1 = cudaGetLastError();
    if (err1 != cudaSuccess) return static_cast<int>(err1);
    if (hist_out_opt && hist_w > 0) {
        dilated_causal_conv1d_hist_f32_kernel<<<grid_1d(static_cast<int64_t>(channels) * hist_w, 256), 256, 0, stream>>>(
            x, hist_in_opt, hist_out_opt, n_tokens, channels, hist_w);
        return static_cast<int>(cudaGetLastError());
    }
    return static_cast<int>(cudaSuccess);
}

STRASSEN_EXPORT int strassen_argmax_f32(
    const float* logits,
    int32_t vocab_size,
    int32_t* dst_token_id,
    float* scratch_vals,
    int32_t* scratch_idxs,
    int32_t max_blocks,
    cudaStream_t stream) {
    if (vocab_size <= 0 || logits == nullptr || dst_token_id == nullptr || max_blocks < 1) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int32_t kThreads = 256;
    constexpr int32_t kElemsPerBlock = kThreads * 8;
    int32_t nblocks = static_cast<int32_t>(
        (static_cast<int64_t>(vocab_size) + kElemsPerBlock - 1) / kElemsPerBlock);
    if (nblocks < 1) {
        nblocks = 1;
    }
    if (nblocks > max_blocks) {
        nblocks = max_blocks;
    }
    if (nblocks == 1) {
        argmax_f32_stage1_kernel<<<1, kThreads, 0, stream>>>(
            logits, vocab_size, dst_token_id, nullptr, nullptr);
        return static_cast<int>(cudaGetLastError());
    }
    if (scratch_vals == nullptr || scratch_idxs == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    argmax_f32_stage1_kernel<<<static_cast<unsigned int>(nblocks), kThreads, 0, stream>>>(
        logits, vocab_size, dst_token_id, scratch_vals, scratch_idxs);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return static_cast<int>(err);
    }
    argmax_f32_stage2_kernel<<<1, kThreads, 0, stream>>>(
        scratch_vals, scratch_idxs, nblocks, dst_token_id);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_stream_tail(int tail) {
    return std::exchange(strassen::stream_tail(), tail);
}

}  // extern "C"
