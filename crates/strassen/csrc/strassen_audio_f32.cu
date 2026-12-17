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

// ============================================================================
// 8. cuBLASLt-Backed Strict-FP32 Conv1d / ConvTranspose1d Helpers & F32 Bias Add
// ============================================================================

__global__ void im2col_1d_f32_kernel(
    const float* __restrict__ x,
    float* __restrict__ col,
    int c_in,
    int l_in,
    int batch_idx,
    int c_in_start,
    int cin_g,
    int ox_start,
    int l_tile,
    int kernel,
    int stride,
    int pad_left,
    int dilation,
    int pad_mode) {
    const int k_cols = cin_g * kernel;
    const int64_t total = static_cast<int64_t>(l_tile) * k_cols;
    const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t l_in_64 = static_cast<int64_t>(l_in);
    const int64_t x_batch_base = static_cast<int64_t>(batch_idx) * c_in + c_in_start;

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += grid_stride) {
        const int kc = static_cast<int>(idx % k_cols);
        const int ox_rel = static_cast<int>(idx / k_cols);
        const int ic_l = kc / kernel;
        const int k = kc - ic_l * kernel;

        int64_t ix = static_cast<int64_t>(ox_start + ox_rel) * stride - pad_left
            + static_cast<int64_t>(k) * dilation;
        float val = 0.0f;
        if (pad_mode == 0) {
            if (ix >= 0 && ix < l_in_64) {
                val = x[(x_batch_base + ic_l) * l_in_64 + ix];
            }
        } else if (pad_mode == 1) {
            if (ix < 0) {
                ix = 0;
            } else if (ix >= l_in_64) {
                ix = l_in_64 - 1;
            }
            val = x[(x_batch_base + ic_l) * l_in_64 + ix];
        } else {
            if (ix < 0) {
                ix = -ix;
            } else if (ix >= l_in_64) {
                ix = 2 * (l_in_64 - 1) - ix;
            }
            if (ix < 0) {
                ix = 0;
            } else if (ix >= l_in_64) {
                ix = l_in_64 - 1;
            }
            val = x[(x_batch_base + ic_l) * l_in_64 + ix];
        }
        col[idx] = val;
    }
}

constexpr int kAudioTransTile = 32;
constexpr int kAudioTransRows = 8;

// Bank-conflict-free tiled transpose `[l_tile, cout_g]` -> `out[b, c_out_start.., ox_start..]`
// with optional fused per-channel bias addition and grid-stride Y support for long sequences.
__global__ void transpose_add_bias_1d_f32_kernel(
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
__global__ void transpose_pack_1d_f32_kernel(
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

// Atomic-free deterministic gather from `col[l_in, cout_g * K]` into `out[b, c_out_start.., 0..l_out]`
// with fused per-channel bias addition.
__global__ void col2im_1d_f32_kernel(
    const float* __restrict__ col,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int c_out,
    int l_in,
    int l_out,
    int batch_idx,
    int c_out_start,
    int cout_g,
    int kernel,
    int stride,
    int padding,
    int dilation) {
    const int64_t total = static_cast<int64_t>(cout_g) * l_out;
    const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t col_row_stride = static_cast<int64_t>(cout_g) * kernel;
    const int64_t out_batch_base = static_cast<int64_t>(batch_idx) * c_out + c_out_start;
    const int64_t l_in_64 = static_cast<int64_t>(l_in);
    const int64_t l_out_64 = static_cast<int64_t>(l_out);

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += grid_stride) {
        const int ox = static_cast<int>(idx % l_out);
        const int oc_l = static_cast<int>(idx / l_out);
        const int64_t ox_pad = static_cast<int64_t>(ox) + padding;
        const int64_t oc_k_base = static_cast<int64_t>(oc_l) * kernel;

        float acc = bias != nullptr ? bias[c_out_start + oc_l] : 0.0f;
        for (int k = 0; k < kernel; ++k) {
            const int64_t num = ox_pad - static_cast<int64_t>(k) * dilation;
            if (num < 0 || (num % stride) != 0) {
                continue;
            }
            const int64_t ix = num / stride;
            if (ix >= l_in_64) {
                continue;
            }
            acc += col[ix * col_row_stride + oc_k_base + k];
        }
        out[(out_batch_base + oc_l) * l_out_64 + ox] = acc;
    }
}

// Shared-memory halo depthwise Conv1d (`groups == c_in == c_out`, strict FP32).
__global__ void conv1d_depthwise_halo_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int batch,
    int channels,
    int l_in,
    int l_out,
    int kernel,
    int pad_left,
    int pad_mode) {
    // Handles stride == 1 && dilation == 1 && kernel <= 65 with shared-memory halo reuse.
    constexpr int kTileL = 256;
    __shared__ float smem[kTileL + 64];

    const int bc = static_cast<int>(blockIdx.y);
    if (bc >= batch * channels) {
        return;
    }
    const int c = bc % channels;
    const int ox_base = static_cast<int>(blockIdx.x) * kTileL;
    const int halo = kernel - 1;
    const int tile_out = (l_out - ox_base < kTileL) ? (l_out - ox_base) : kTileL;
    const int load_len = (tile_out > 0) ? (tile_out + halo) : 0;
    const int64_t l_in_64 = static_cast<int64_t>(l_in);
    const float* x_row = x + static_cast<int64_t>(bc) * l_in_64;

    for (int t = static_cast<int>(threadIdx.x); t < load_len; t += kTileL) {
        int64_t ix = static_cast<int64_t>(ox_base + t) - pad_left;
        float val = 0.0f;
        if (pad_mode == 0) {
            if (ix >= 0 && ix < l_in_64) {
                val = x_row[ix];
            }
        } else if (pad_mode == 1) {
            if (ix < 0) ix = 0;
            else if (ix >= l_in_64) ix = l_in_64 - 1;
            val = x_row[ix];
        } else {
            if (ix < 0) ix = -ix;
            else if (ix >= l_in_64) ix = 2 * (l_in_64 - 1) - ix;
            if (ix < 0) ix = 0;
            else if (ix >= l_in_64) ix = l_in_64 - 1;
            val = x_row[ix];
        }
        smem[t] = val;
    }
    __syncthreads();

    const int ox = ox_base + static_cast<int>(threadIdx.x);
    if (ox < l_out) {
        const float* w_row = weight + static_cast<int64_t>(c) * kernel;
        float acc = bias != nullptr ? bias[c] : 0.0f;
        for (int k = 0; k < kernel; ++k) {
            acc = fmaf(smem[threadIdx.x + k], w_row[k], acc);
        }
        out[static_cast<int64_t>(bc) * l_out + ox] = acc;
    }
}

__global__ void add_bias_f32_kernel(
    float* __restrict__ y,
    const float* __restrict__ bias,
    int64_t rows,
    int cols) {
    const int64_t total = rows * cols;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        y[idx] += bias[idx % cols];
    }
}

__global__ void add_nchw_bias_f32_kernel(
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

STRASSEN_EXPORT int strassen_im2col_1d_f32(
    const float* x,
    float* col,
    int c_in,
    int l_in,
    int batch_idx,
    int c_in_start,
    int cin_g,
    int ox_start,
    int l_tile,
    int kernel,
    int stride,
    int pad_left,
    int dilation,
    int pad_mode,
    cudaStream_t stream) {
    if (x == nullptr || col == nullptr || c_in <= 0 || l_in <= 0 || batch_idx < 0
        || c_in_start < 0 || cin_g <= 0 || c_in_start + cin_g > c_in
        || ox_start < 0 || l_tile <= 0 || kernel <= 0 || stride <= 0 || dilation <= 0
        || pad_left < 0 || pad_mode < 0 || pad_mode > 2) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (pad_mode == 2 && pad_left > 0 && pad_left >= l_in) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = static_cast<int64_t>(l_tile) * cin_g * kernel;
    constexpr int kThreads = 256;
    const unsigned int blocks = strassen_audio::grid_1d(total, kThreads);
    strassen_audio::im2col_1d_f32_kernel<<<blocks, kThreads, 0, stream>>>(
        x, col, c_in, l_in, batch_idx, c_in_start, cin_g, ox_start, l_tile,
        kernel, stride, pad_left, dilation, pad_mode);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_transpose_add_bias_1d_f32(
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
        (static_cast<int64_t>(l_tile) + strassen_audio::kAudioTransTile - 1)
        / strassen_audio::kAudioTransTile;
    const unsigned int gy = static_cast<unsigned int>(tiles_y < 65535 ? tiles_y : 65535);
    const dim3 grid(
        static_cast<unsigned int>((cout_g + strassen_audio::kAudioTransTile - 1) / strassen_audio::kAudioTransTile),
        gy,
        1u);
    const dim3 block(strassen_audio::kAudioTransTile, strassen_audio::kAudioTransRows, 1u);
    strassen_audio::transpose_add_bias_1d_f32_kernel<<<grid, block, 0, stream>>>(
        y_t, bias, out, c_out, l_out, batch_idx, c_out_start, cout_g, ox_start, l_tile);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_transpose_pack_1d_f32(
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
        static_cast<unsigned int>((l_in + strassen_audio::kAudioTransTile - 1) / strassen_audio::kAudioTransTile),
        static_cast<unsigned int>((cin_g + strassen_audio::kAudioTransTile - 1) / strassen_audio::kAudioTransTile),
        1u);
    const dim3 block(strassen_audio::kAudioTransTile, strassen_audio::kAudioTransRows, 1u);
    strassen_audio::transpose_pack_1d_f32_kernel<<<grid, block, 0, stream>>>(
        x, x_t, c_in, l_in, batch_idx, c_in_start, cin_g);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_col2im_1d_f32(
    const float* col,
    const float* bias,
    float* out,
    int c_out,
    int l_in,
    int l_out,
    int batch_idx,
    int c_out_start,
    int cout_g,
    int kernel,
    int stride,
    int padding,
    int dilation,
    cudaStream_t stream) {
    if (col == nullptr || out == nullptr || c_out <= 0 || l_in <= 0 || l_out <= 0
        || batch_idx < 0 || c_out_start < 0 || cout_g <= 0 || c_out_start + cout_g > c_out
        || kernel <= 0 || stride <= 0 || padding < 0 || dilation <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = static_cast<int64_t>(cout_g) * l_out;
    constexpr int kThreads = 256;
    const unsigned int blocks = strassen_audio::grid_1d(total, kThreads);
    strassen_audio::col2im_1d_f32_kernel<<<blocks, kThreads, 0, stream>>>(
        col, bias, out, c_out, l_in, l_out, batch_idx, c_out_start, cout_g,
        kernel, stride, padding, dilation);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_conv1d_depthwise_f32(
    const float* x,
    const float* weight,
    const float* bias,
    float* out,
    int batch,
    int channels,
    int l_in,
    int kernel,
    int stride,
    int pad_left,
    int pad_right,
    int dilation,
    int pad_mode,
    cudaStream_t stream) {
    if (x == nullptr || weight == nullptr || out == nullptr
        || batch <= 0 || channels <= 0 || l_in <= 0 || kernel <= 0 || stride <= 0 || dilation <= 0
        || pad_left < 0 || pad_right < 0 || pad_mode < 0 || pad_mode > 2) {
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
    const int64_t bc_total = static_cast<int64_t>(batch) * channels;
    if (stride == 1 && dilation == 1 && kernel <= 65 && bc_total <= 65535) {
        constexpr int kTileL = 256;
        const dim3 grid(
            static_cast<unsigned int>((l_out + kTileL - 1) / kTileL),
            static_cast<unsigned int>(bc_total),
            1u);
        strassen_audio::conv1d_depthwise_halo_f32_kernel<<<grid, kTileL, 0, stream>>>(
            x, weight, bias, out, batch, channels, l_in, l_out, kernel, pad_left, pad_mode);
        return static_cast<int>(cudaGetLastError());
    }
    return strassen_conv1d_f32(
        x, weight, bias, out, batch, channels, l_in, channels, kernel, stride,
        pad_left, pad_right, dilation, channels, pad_mode, stream);
}

STRASSEN_EXPORT int strassen_add_bias_f32(
    float* y,
    const float* bias,
    int64_t rows,
    int cols,
    cudaStream_t stream) {
    if (rows < 0 || cols <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (rows == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (y == nullptr || bias == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = strassen_audio::grid_1d(rows * cols, kThreads);
    strassen_audio::add_bias_f32_kernel<<<blocks, kThreads, 0, stream>>>(y, bias, rows, cols);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_add_nchw_bias_f32(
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
    const unsigned int blocks = strassen_audio::grid_1d(total, kThreads);
    strassen_audio::add_nchw_bias_f32_kernel<<<blocks, kThreads, 0, stream>>>(
        y, bias, batch, channels, spatial);
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
