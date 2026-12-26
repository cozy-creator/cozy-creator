// SPDX-License-Identifier: Apache-2.0
// Strict-FP32 1D convolution and transposed 1D convolution kernels.
// Compiled WITHOUT `--use_fast_math` (exact IEEE-754 float32 reductions).

#include "cuda_common.cuh"
#include "kernel_table.hpp"

using namespace strassen_kernels_detail;

namespace {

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

}  // namespace

extern "C" {

STRASSEN_EXPORT int conv1d_f32(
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
    const unsigned int blocks = grid_1d(total, kThreads);
    conv1d_f32_kernel<<<blocks, kThreads, 0, stream>>>(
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

STRASSEN_EXPORT int conv_transpose1d_f32(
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
    const unsigned int blocks = grid_1d(total, kThreads);
    conv_transpose1d_f32_kernel<<<blocks, kThreads, 0, stream>>>(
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

}  // extern "C"
