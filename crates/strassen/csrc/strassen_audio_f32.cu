// SPDX-License-Identifier: Apache-2.0
// Pure CUDA Runtime strict-FP32 Audio VAE / Vocoder kernels (`xs-234` Slice 4 / `xs-238`):
//   1. `strassen_snake1d_f32`: `x + (1 / (alpha + 1e-9)) * sin^2(alpha * x)` channel-wise on `[B, C, L]`.
//   2. `strassen_snake_beta_f32`: BigVGAN `SnakeBeta` with `alpha_logscale` flag:
//      log-scale (`alpha_logscale != 0`): `x + (1 / (exp(beta) + 1e-9)) * sin^2(exp(alpha) * x)`
//      linear (`alpha_logscale == 0`):    `x + (1 / (beta + 1e-9)) * sin^2(alpha * x)`.
//   3. `strassen_conv1d_f32`: strict-FP32 1D convolution supporting stride, dilation, groups,
//      asymmetric `(pad_left, pad_right)`, and `pad_mode` (`0 = zero`, `1 = replicate`, `2 = reflect`)
//      for DAC encoder blocks and BigVGAN Kaiser-sinc `k = 12` low-pass filters.
//   4. `strassen_conv_transpose1d_f32`: deterministic atomic-free gather strict-FP32 1D transposed
//      convolution supporting stride, padding, output_padding, dilation, and groups.
//   5. `strassen_add_f32_inplace`, `strassen_scale_f32_inplace`, `strassen_clamp_f32_inplace`,
//      `strassen_silu_f32`: strict-FP32 elementwise ops for native GPU Audio VAE execution.
//   6. `strassen_pad_1d_replicate`: 1D boundary-replicate padding on `[B, C, L]` (1/2/4/8B elements).
//   7. `strassen_kaiser_sinc_resample1d_f32`: strict-FP32 BigVGAN/DAC Kaiser-sinc 1D upsample &
//      downsample with shared filter `[K]` and replicate boundary handling.
//
// Zero Python, zero PyTorch, zero Triton headers — compiled WITHOUT `--use_fast_math` for exact
// IEEE-754 float32 audio fidelity (BF16 downcasting causes ~20 dB audio distortion).

#include <cuda_runtime.h>

#include <climits>
#include <cmath>
#include <cstdint>

#ifdef _WIN32
#define STRASSEN_EXPORT __declspec(dllexport)
#else
#define STRASSEN_EXPORT __attribute__((visibility("default")))
#endif

namespace strassen_audio {
namespace {

constexpr int64_t kMaxBlocks1d = 1048576;
constexpr float kSnakeEps = 1e-9f;

inline unsigned int grid_1d(int64_t total, int threads) {
    const int64_t blocks = (total + threads - 1) / threads;
    return static_cast<unsigned int>(blocks < kMaxBlocks1d ? blocks : kMaxBlocks1d);
}

// ============================================================================
// 1. Snake1d (strict FP32): `out = x + (1 / (alpha + 1e-9)) * sin^2(alpha * x)`
// ============================================================================

__global__ void snake1d_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ alpha,
    float* __restrict__ out,
    int batch,
    int channels,
    int64_t length) {
    const int64_t total = static_cast<int64_t>(batch) * channels * length;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int c = static_cast<int>((idx / length) % channels);
        const float a = alpha[c];
        const float v = x[idx];
        const float s = sinf(a * v);
        out[idx] = fmaf(__fdiv_rn(1.0f, a + kSnakeEps), s * s, v);
    }
}

// ============================================================================
// 2. SnakeBeta (strict FP32): log-scale or linear `alpha`/`beta` on `[B, C, L]`
// ============================================================================

__global__ void snake_beta_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    float* __restrict__ out,
    int batch,
    int channels,
    int64_t length,
    int alpha_logscale) {
    const int64_t total = static_cast<int64_t>(batch) * channels * length;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int c = static_cast<int>((idx / length) % channels);
        const float raw_a = alpha[c];
        const float raw_b = beta != nullptr ? beta[c] : raw_a;
        const float a = alpha_logscale != 0 ? expf(raw_a) : raw_a;
        const float b = alpha_logscale != 0 ? expf(raw_b) : raw_b;
        const float v = x[idx];
        const float s = sinf(a * v);
        out[idx] = fmaf(__fdiv_rn(1.0f, b + kSnakeEps), s * s, v);
    }
}

// ============================================================================
// 3. Strict-FP32 Conv1d with stride, dilation, groups, asymmetric pad & pad_mode
//    pad_mode: 0 = zero, 1 = replicate, 2 = reflect
// ============================================================================

__global__ void conv1d_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int batch,
    int c_in,
    int l_in,
    int c_out,
    int l_out,
    int kernel,
    int stride,
    int pad_left,
    int dilation,
    int cin_per_group,
    int cout_per_group,
    int pad_mode) {
    const int64_t total = static_cast<int64_t>(batch) * c_out * l_out;
    const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += grid_stride) {
        const int ox = static_cast<int>(idx % l_out);
        const int64_t tmp = idx / l_out;
        const int oc = static_cast<int>(tmp % c_out);
        const int b = static_cast<int>(tmp / c_out);

        const int g = oc / cout_per_group;
        const int ic_base = g * cin_per_group;
        const int64_t x_batch_base = static_cast<int64_t>(b) * c_in;
        const int64_t w_oc_base = static_cast<int64_t>(oc) * cin_per_group;

        float acc = bias != nullptr ? bias[oc] : 0.0f;
        const int64_t ix_start = static_cast<int64_t>(ox) * stride - pad_left;
        const int64_t l_in_64 = static_cast<int64_t>(l_in);

        for (int ic_l = 0; ic_l < cin_per_group; ++ic_l) {
            const float* x_row = x + (x_batch_base + ic_base + ic_l) * l_in_64;
            const float* w_row = weight + (w_oc_base + ic_l) * static_cast<int64_t>(kernel);
            for (int k = 0; k < kernel; ++k) {
                int64_t ix = ix_start + static_cast<int64_t>(k) * dilation;
                if (pad_mode == 0) {
                    if (ix < 0 || ix >= l_in_64) {
                        continue;
                    }
                } else if (pad_mode == 1) {
                    if (ix < 0) {
                        ix = 0;
                    } else if (ix >= l_in_64) {
                        ix = l_in_64 - 1;
                    }
                } else {
                    if (ix < 0) {
                        ix = -ix;
                    } else if (ix >= l_in_64) {
                        ix = 2 * (l_in_64 - 1) - ix;
                    }
                }
                acc = fmaf(x_row[ix], w_row[k], acc);
            }
        }
        out[idx] = acc;
    }
}

// ============================================================================
// 4. Strict-FP32 ConvTranspose1d (deterministic atomic-free gather kernel)
//    Weight layout matches PyTorch: [c_in, c_out / groups, kernel]
// ============================================================================

__global__ void conv_transpose1d_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int batch,
    int c_in,
    int l_in,
    int c_out,
    int l_out,
    int kernel,
    int stride,
    int padding,
    int dilation,
    int cin_per_group,
    int cout_per_group) {
    const int64_t total = static_cast<int64_t>(batch) * c_out * l_out;
    const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += grid_stride) {
        const int ox = static_cast<int>(idx % l_out);
        const int64_t tmp = idx / l_out;
        const int oc = static_cast<int>(tmp % c_out);
        const int b = static_cast<int>(tmp / c_out);

        const int g = oc / cout_per_group;
        const int oc_l = oc % cout_per_group;
        const int ic_base = g * cin_per_group;
        const int64_t x_batch_base = static_cast<int64_t>(b) * c_in;

        float acc = bias != nullptr ? bias[oc] : 0.0f;
        const int64_t ox_pad = static_cast<int64_t>(ox) + padding;
        const int64_t l_in_64 = static_cast<int64_t>(l_in);

        for (int ic_l = 0; ic_l < cin_per_group; ++ic_l) {
            const int ic = ic_base + ic_l;
            const float* x_row = x + (x_batch_base + ic) * l_in_64;
            const float* w_row =
                weight + (static_cast<int64_t>(ic) * cout_per_group + oc_l)
                             * static_cast<int64_t>(kernel);
            for (int k = 0; k < kernel; ++k) {
                const int64_t num = ox_pad - static_cast<int64_t>(k) * dilation;
                if (num < 0 || (num % stride) != 0) {
                    continue;
                }
                const int64_t ix = num / stride;
                if (ix >= l_in_64) {
                    continue;
                }
                acc = fmaf(x_row[ix], w_row[k], acc);
            }
        }
        out[idx] = acc;
    }
}

// ============================================================================
// 5. Strict-FP32 Elementwise Ops (add, scale, clamp, silu)
// ============================================================================

__global__ void add_f32_inplace_kernel(
    float* __restrict__ x,
    const float* __restrict__ y,
    int64_t count) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < count;
         idx += stride) {
        x[idx] += y[idx];
    }
}

__global__ void scale_f32_inplace_kernel(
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

__global__ void clamp_f32_inplace_kernel(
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

__global__ void silu_f32_kernel(
    const float* x,
    float* out,
    int64_t count) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < count;
         idx += stride) {
        const float v = x[idx];
        out[idx] = __fdiv_rn(v, 1.0f + expf(-v));
    }
}

// ============================================================================
// 6. 1D Replicate Pad `[B, C, L] -> [B, C, L + pad_left + pad_right]`
// ============================================================================

template <typename T>
__global__ void pad_1d_replicate_kernel(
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

// ============================================================================
// 7. Strict-FP32 Kaiser-Sinc 1D Upsample & Downsample (BigVGAN / DAC / H3AudioVae)
// ============================================================================

__global__ void kaiser_sinc_upsample1d_f32_kernel(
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

__global__ void kaiser_sinc_downsample1d_f32_kernel(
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
}  // namespace strassen_audio

extern "C" {

STRASSEN_EXPORT int strassen_snake1d_f32(
    const float* x,
    const float* alpha,
    float* out,
    int batch,
    int channels,
    int64_t length,
    cudaStream_t stream) {
    if (batch < 0 || channels < 0 || length < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (batch == 0 || channels == 0 || length == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (x == nullptr || alpha == nullptr || out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = static_cast<int64_t>(batch) * channels * length;
    constexpr int kThreads = 256;
    const unsigned int blocks = strassen_audio::grid_1d(total, kThreads);
    strassen_audio::snake1d_f32_kernel<<<blocks, kThreads, 0, stream>>>(
        x, alpha, out, batch, channels, length);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_snake_beta_f32(
    const float* x,
    const float* alpha,
    const float* beta,
    float* out,
    int batch,
    int channels,
    int64_t length,
    int alpha_logscale,
    cudaStream_t stream) {
    if (batch < 0 || channels < 0 || length < 0 || (alpha_logscale != 0 && alpha_logscale != 1)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (batch == 0 || channels == 0 || length == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (x == nullptr || alpha == nullptr || out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = static_cast<int64_t>(batch) * channels * length;
    constexpr int kThreads = 256;
    const unsigned int blocks = strassen_audio::grid_1d(total, kThreads);
    strassen_audio::snake_beta_f32_kernel<<<blocks, kThreads, 0, stream>>>(
        x, alpha, beta, out, batch, channels, length, alpha_logscale);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_conv1d_f32(
    const float* x,
    const float* weight,
    const float* bias,
    float* out,
    int batch,
    int c_in,
    int l_in,
    int c_out,
    int kernel,
    int stride,
    int pad_left,
    int pad_right,
    int dilation,
    int groups,
    int pad_mode,
    cudaStream_t stream) {
    if (x == nullptr || weight == nullptr || out == nullptr
        || batch <= 0 || c_in <= 0 || l_in <= 0 || c_out <= 0
        || kernel <= 0 || stride <= 0 || dilation <= 0 || groups <= 0
        || pad_left < 0 || pad_right < 0 || pad_mode < 0 || pad_mode > 2
        || (c_in % groups) != 0 || (c_out % groups) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (pad_mode == 2 && ((pad_left > 0 && pad_left >= l_in) || (pad_right > 0 && pad_right >= l_in))) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t eff_k = static_cast<int64_t>(dilation) * (kernel - 1) + 1;
    const int64_t padded_len = static_cast<int64_t>(l_in) + pad_left + pad_right;
    if (padded_len < eff_k) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t l_out_64 = (padded_len - eff_k) / stride + 1;
    if (l_out_64 <= 0 || l_out_64 > INT32_MAX) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int l_out = static_cast<int>(l_out_64);
    const int64_t total = static_cast<int64_t>(batch) * c_out * l_out;
    constexpr int kThreads = 256;
    const unsigned int blocks = strassen_audio::grid_1d(total, kThreads);
    strassen_audio::conv1d_f32_kernel<<<blocks, kThreads, 0, stream>>>(
        x,
        weight,
        bias,
        out,
        batch,
        c_in,
        l_in,
        c_out,
        l_out,
        kernel,
        stride,
        pad_left,
        dilation,
        c_in / groups,
        c_out / groups,
        pad_mode);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_conv_transpose1d_f32(
    const float* x,
    const float* weight,
    const float* bias,
    float* out,
    int batch,
    int c_in,
    int l_in,
    int c_out,
    int kernel,
    int stride,
    int padding,
    int output_padding,
    int dilation,
    int groups,
    cudaStream_t stream) {
    if (x == nullptr || weight == nullptr || out == nullptr
        || batch <= 0 || c_in <= 0 || l_in <= 0 || c_out <= 0
        || kernel <= 0 || stride <= 0 || dilation <= 0 || groups <= 0
        || padding < 0 || output_padding < 0
        || (c_in % groups) != 0 || (c_out % groups) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t term = static_cast<int64_t>(l_in - 1) * stride
        + static_cast<int64_t>(dilation) * (kernel - 1)
        + output_padding
        + 1;
    const int64_t sub = static_cast<int64_t>(2) * padding;
    if (term <= sub) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t l_out_64 = term - sub;
    if (l_out_64 > INT32_MAX) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int l_out = static_cast<int>(l_out_64);
    const int64_t total = static_cast<int64_t>(batch) * c_out * l_out;
    constexpr int kThreads = 256;
    const unsigned int blocks = strassen_audio::grid_1d(total, kThreads);
    strassen_audio::conv_transpose1d_f32_kernel<<<blocks, kThreads, 0, stream>>>(
        x,
        weight,
        bias,
        out,
        batch,
        c_in,
        l_in,
        c_out,
        l_out,
        kernel,
        stride,
        padding,
        dilation,
        c_in / groups,
        c_out / groups);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_add_f32_inplace(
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
    const unsigned int blocks = strassen_audio::grid_1d(count, kThreads);
    strassen_audio::add_f32_inplace_kernel<<<blocks, kThreads, 0, stream>>>(x, y, count);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_scale_f32_inplace(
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
    const unsigned int blocks = strassen_audio::grid_1d(count, kThreads);
    strassen_audio::scale_f32_inplace_kernel<<<blocks, kThreads, 0, stream>>>(x, scale, count);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_clamp_f32_inplace(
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
    const unsigned int blocks = strassen_audio::grid_1d(count, kThreads);
    strassen_audio::clamp_f32_inplace_kernel<<<blocks, kThreads, 0, stream>>>(
        x, min_val, max_val, count);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_silu_f32(
    const float* x,
    float* out,
    int64_t count,
    cudaStream_t stream) {
    if (count < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (count == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (x == nullptr || out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = strassen_audio::grid_1d(count, kThreads);
    strassen_audio::silu_f32_kernel<<<blocks, kThreads, 0, stream>>>(x, out, count);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_pad_1d_replicate(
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
    const unsigned int blocks = strassen_audio::grid_1d(total, kThreads);
    switch (elem_bytes) {
        case 1:
            strassen_audio::pad_1d_replicate_kernel<uint8_t><<<blocks, kThreads, 0, stream>>>(
                static_cast<const uint8_t*>(src),
                static_cast<uint8_t*>(dst),
                batch, channels, l_in, pad_left, l_out);
            break;
        case 2:
            strassen_audio::pad_1d_replicate_kernel<uint16_t><<<blocks, kThreads, 0, stream>>>(
                static_cast<const uint16_t*>(src),
                static_cast<uint16_t*>(dst),
                batch, channels, l_in, pad_left, l_out);
            break;
        case 4:
            strassen_audio::pad_1d_replicate_kernel<uint32_t><<<blocks, kThreads, 0, stream>>>(
                static_cast<const uint32_t*>(src),
                static_cast<uint32_t*>(dst),
                batch, channels, l_in, pad_left, l_out);
            break;
        case 8:
            strassen_audio::pad_1d_replicate_kernel<uint64_t><<<blocks, kThreads, 0, stream>>>(
                static_cast<const uint64_t*>(src),
                static_cast<uint64_t*>(dst),
                batch, channels, l_in, pad_left, l_out);
            break;
        default:
            return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_kaiser_sinc_resample1d_f32(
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
        const unsigned int blocks = strassen_audio::grid_1d(total, kThreads);
        strassen_audio::kaiser_sinc_upsample1d_f32_kernel<<<blocks, kThreads, 0, stream>>>(
            x, filter, out, batch, channels, l_in, filter_len, ratio, pad, trim_left, l_out);
    } else {
        const int even = ((filter_len & 1) == 0) ? 1 : 0;
        const int pad_left = filter_len / 2 - even;
        const int l_out = (l_in - 1) / ratio + 1;
        const int64_t total = static_cast<int64_t>(batch) * channels * l_out;
        const unsigned int blocks = strassen_audio::grid_1d(total, kThreads);
        strassen_audio::kaiser_sinc_downsample1d_f32_kernel<<<blocks, kThreads, 0, stream>>>(
            x, filter, out, batch, channels, l_in, filter_len, ratio, pad_left, l_out);
    }
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
