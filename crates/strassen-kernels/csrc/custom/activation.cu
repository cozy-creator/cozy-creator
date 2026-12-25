// SPDX-License-Identifier: Apache-2.0
// Activation kernels (SiLU, SwiGLU, GELU tanh, GEGLU, SiTU, sigmoid gate, unary activations, Snake/SnakeBeta).
// Compiled WITHOUT `--use_fast_math` (exact IEEE-754 float32 reductions).

#include "cuda_common.cuh"
#include "kernel_table.hpp"
#include "launch.cuh"

using namespace strassen_kernels_detail;

namespace {

template <typename T>
__global__ void __launch_bounds__(256) silu_kernel(
    const T* STRASSEN_RESTRICT x,
    T* STRASSEN_RESTRICT out,
    int64_t count) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }
    strassen::let_next_kernel_start();
    strassen::wait_for_previous_kernel();
    const float v = load_f32<T>(x[idx]);
    const float s = __fdiv_rn(v, 1.0f + expf(-v));
    out[idx] = store_f32<T>(s);
}

__global__ void swiglu_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int64_t rows,
    int inner_dim,
    int64_t in_row_stride,
    int64_t out_row_stride,
    int gate_first) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = rows * inner_dim;
    if (idx >= total) {
        return;
    }
    const int64_t row = idx / inner_dim;
    const int col = static_cast<int>(idx % inner_dim);

    float g = 0.0f;
    float u = 0.0f;
    if (up != nullptr) {
        const int64_t base = row * in_row_stride + col;
        g = bf16_to_f32(gate_up[base]);
        u = bf16_to_f32(up[base]);
    } else {
        const int64_t row_base = row * in_row_stride;
        if (gate_first != 0) {
            // Diffusers Flux2SwiGLU: half = x.shape[-1] // 2; return F.silu(x[..., :half]) * x[..., half:]
            g = bf16_to_f32(gate_up[row_base + col]);
            u = bf16_to_f32(gate_up[row_base + inner_dim + col]);
        } else {
            // Diffusers SwiGLU (`[up | gate]`): x1, x2 = x.chunk(2, dim=-1); return F.silu(x2) * x1
            u = bf16_to_f32(gate_up[row_base + col]);
            g = bf16_to_f32(gate_up[row_base + inner_dim + col]);
        }
    }
    // Round silu(g) through bf16 before multiplying by u to match eager PyTorch / rotate.cu.
    const float silu_g = bf16_to_f32(f32_to_bf16(__fdiv_rn(g, 1.0f + expf(-g))));
    out[row * out_row_stride + col] = f32_to_bf16(silu_g * u);
}

__global__ void gelu_tanh_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int64_t count) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }
    const float v = bf16_to_f32(x[idx]);
    const float inner = kSqrt2OverPi * (v + kCoeff * v * v * v);
    const float y = 0.5f * v * (1.0f + tanhf(inner));
    out[idx] = f32_to_bf16(y);
}

__global__ void situ_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int64_t rows,
    int inner_dim,
    int64_t in_row_stride,
    int64_t out_row_stride,
    int gate_first) {
    const int64_t total = rows * static_cast<int64_t>(inner_dim);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int64_t row = idx / inner_dim;
        const int col = static_cast<int>(idx % inner_dim);

        float g = 0.0f;
        float u = 0.0f;
        if (up != nullptr) {
            const int64_t base = row * in_row_stride + col;
            g = bf16_to_f32(gate_up[base]);
            u = bf16_to_f32(up[base]);
        } else {
            const int64_t row_base = row * in_row_stride;
            if (gate_first != 0) {
                g = bf16_to_f32(gate_up[row_base + col]);
                u = bf16_to_f32(gate_up[row_base + inner_dim + col]);
            } else {
                u = bf16_to_f32(gate_up[row_base + col]);
                g = bf16_to_f32(gate_up[row_base + inner_dim + col]);
            }
        }
        const float sig_g = __fdiv_rn(1.0f, 1.0f + expf(-g));
        const float soft_g = 4.0f * tanhf(g * 0.25f) * sig_g;
        const float soft_u = 25.0f * tanhf(__fdiv_rn(u, 25.0f));
        out[row * out_row_stride + col] = f32_to_bf16(soft_g * soft_u);
    }
}

__global__ void sigmoid_gate_kernel(
    const __nv_bfloat16* x,
    const __nv_bfloat16* gate,
    __nv_bfloat16* out,
    int64_t count) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < count;
         idx += stride) {
        const float xv = bf16_to_f32(x[idx]);
        const float gv = bf16_to_f32(gate[idx]);
        const float sig = __fdiv_rn(1.0f, 1.0f + expf(-gv));
        out[idx] = f32_to_bf16(xv * sig);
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

__device__ __forceinline__ float exact_softplus_f32(float v) {
    if (v > 20.0f) {
        return v;
    }
    if (v < -20.0f) {
        return expf(v);
    }
    return log1pf(expf(v));
}

__device__ __forceinline__ float load_typed_scalar_f32(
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

template <typename T>
__global__ void __launch_bounds__(256) unary_activation_kernel(
    const T* STRASSEN_RESTRICT src,
    T* STRASSEN_RESTRICT dst,
    int op,
    float param,
    int64_t count) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }
    strassen::let_next_kernel_start();
    strassen::wait_for_previous_kernel();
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
    } else if (op == 5) {
        // Overflow-safe Softplus: log(1 + exp(v))
        out = exact_softplus_f32(v);
    } else if (op == 6) {
        // GELU(approximate="tanh")
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        constexpr float kCoeff = 0.044715f;
        const float inner = kSqrt2OverPi * (v + kCoeff * v * v * v);
        out = 0.5f * v * (1.0f + tanhf(inner));
    }
    dst[idx] = store_f32<T>(out);
}

__global__ void __launch_bounds__(256) gdn_decay_gate_kernel(
    const float* __restrict__ a,
    const void* __restrict__ a_log,
    const void* __restrict__ dt_bias,
    const float* __restrict__ b_opt,
    float* __restrict__ g_out,
    float* __restrict__ beta_out_opt,
    int64_t rows,
    int32_t num_v_heads,
    int32_t a_log_dtype,
    int32_t dt_bias_dtype) {
    const int64_t total = rows * static_cast<int64_t>(num_v_heads);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int32_t h = static_cast<int32_t>(idx % num_v_heads);
        const float raw_a_log = load_typed_scalar_f32(a_log, a_log_dtype, h);
        const float clamped_a_log = fminf(fmaxf(raw_a_log, -20.0f), 20.0f);
        const float dtb = load_typed_scalar_f32(dt_bias, dt_bias_dtype, h);
        const float decay_rate = expf(clamped_a_log);
        g_out[idx] = -decay_rate * exact_softplus_f32(a[idx] + dtb);
        if (b_opt != nullptr && beta_out_opt != nullptr) {
            beta_out_opt[idx] = exact_sigmoid_f32(b_opt[idx]);
        }
    }
}

constexpr float kSnakeEps = 1e-9f;

__global__ void snake_kernel(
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

}  // namespace

extern "C" {

STRASSEN_EXPORT int silu_bf16(
    const void* x,
    void* out,
    int64_t count,
    cudaStream_t stream) {
    if (count <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((count + kThreads - 1) / kThreads);
    return strassen::launch(
        silu_kernel<__nv_bfloat16>, blocks, kThreads, stream,
        static_cast<const __nv_bfloat16*>(x),
        static_cast<__nv_bfloat16*>(out),
        count);
}

STRASSEN_EXPORT int silu_f16(
    const void* x,
    void* out,
    int64_t count,
    cudaStream_t stream) {
    if (count <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((count + kThreads - 1) / kThreads);
    return strassen::launch(
        silu_kernel<__half>, blocks, kThreads, stream,
        static_cast<const __half*>(x),
        static_cast<__half*>(out),
        count);
}

STRASSEN_EXPORT int swiglu_bf16(
    const void* gate_up,
    const void* up,
    void* out,
    int64_t rows,
    int inner_dim,
    int64_t in_row_stride,
    int64_t out_row_stride,
    int gate_first,
    cudaStream_t stream) {
    if (rows <= 0 || inner_dim <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    const int64_t eff_in =
        in_row_stride > 0 ? in_row_stride : (up != nullptr ? inner_dim : 2LL * inner_dim);
    const int64_t eff_out = out_row_stride > 0 ? out_row_stride : inner_dim;
    const int64_t total = rows * inner_dim;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    swiglu_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(gate_up),
        static_cast<const __nv_bfloat16*>(up),
        static_cast<__nv_bfloat16*>(out),
        rows,
        inner_dim,
        eff_in,
        eff_out,
        gate_first);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int gelu_tanh_bf16(
    const void* x,
    void* out,
    int64_t count,
    cudaStream_t stream) {
    if (count <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((count + kThreads - 1) / kThreads);
    gelu_tanh_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<__nv_bfloat16*>(out),
        count);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int situ_bf16(
    const void* gate_up,
    const void* up,
    void* out,
    int64_t rows,
    int inner_dim,
    int64_t in_row_stride,
    int64_t out_row_stride,
    int gate_first,
    cudaStream_t stream) {
    if (rows < 0 || inner_dim <= 0 || in_row_stride < 0 || out_row_stride < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (rows == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (gate_up == nullptr || out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t eff_in_stride =
        in_row_stride == 0 ? (up != nullptr ? inner_dim : 2LL * inner_dim) : in_row_stride;
    const int64_t eff_out_stride = out_row_stride == 0 ? inner_dim : out_row_stride;
    const int64_t total = rows * static_cast<int64_t>(inner_dim);
    constexpr int kThreads = 256;
    const unsigned int blocks = grid_1d_ew(total, kThreads);
    situ_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(gate_up),
        static_cast<const __nv_bfloat16*>(up),
        static_cast<__nv_bfloat16*>(out),
        rows,
        inner_dim,
        eff_in_stride,
        eff_out_stride,
        gate_first);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int sigmoid_gate_bf16(
    const void* x,
    const void* gate,
    void* out,
    int64_t count,
    cudaStream_t stream) {
    if (count < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (count == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (x == nullptr || gate == nullptr || out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = grid_1d_ew(count, kThreads);
    sigmoid_gate_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(gate),
        static_cast<__nv_bfloat16*>(out),
        count);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int geglu_bf16(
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
    geglu_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(proj),
        static_cast<__nv_bfloat16*>(out),
        rows,
        inner_dim);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int unary_activation_bf16(
    const void* src,
    void* dst,
    int op,
    float param,
    int64_t count,
    cudaStream_t stream) {
    if (op < 0 || op > 6) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (count <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((count + kThreads - 1) / kThreads);
    return strassen::launch(
        unary_activation_kernel<__nv_bfloat16>, blocks, kThreads, stream,
        static_cast<const __nv_bfloat16*>(src),
        static_cast<__nv_bfloat16*>(dst),
        op, param, count);
}

STRASSEN_EXPORT int unary_activation_f16(
    const void* src,
    void* dst,
    int op,
    float param,
    int64_t count,
    cudaStream_t stream) {
    if (op < 0 || op > 6) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (count <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((count + kThreads - 1) / kThreads);
    return strassen::launch(
        unary_activation_kernel<__half>, blocks, kThreads, stream,
        static_cast<const __half*>(src),
        static_cast<__half*>(dst),
        op, param, count);
}

STRASSEN_EXPORT int unary_activation_f32(
    const void* src,
    void* dst,
    int op,
    float param,
    int64_t count,
    cudaStream_t stream) {
    if (op < 0 || op > 6) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (count <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((count + kThreads - 1) / kThreads);
    return strassen::launch(
        unary_activation_kernel<float>, blocks, kThreads, stream,
        static_cast<const float*>(src),
        static_cast<float*>(dst),
        op, param, count);
}

STRASSEN_EXPORT int snake_f32(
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
    const unsigned int blocks = grid_1d(total, kThreads);
    snake_kernel<<<blocks, kThreads, 0, stream>>>(
        x, alpha, out, batch, channels, length);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int snake_beta_f32(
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
    const unsigned int blocks = grid_1d(total, kThreads);
    snake_beta_f32_kernel<<<blocks, kThreads, 0, stream>>>(
        x, alpha, beta, out, batch, channels, length, alpha_logscale);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int silu_f32(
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
    const unsigned int blocks = grid_1d(count, kThreads);
    silu_f32_kernel<<<blocks, kThreads, 0, stream>>>(x, out, count);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_gdn_decay_gate(
    const float* a,
    const void* a_log,
    const void* dt_bias,
    const float* b_opt,
    float* g_out,
    float* beta_out_opt,
    int64_t rows,
    int32_t num_v_heads,
    int32_t a_log_dtype,
    int32_t dt_bias_dtype,
    cudaStream_t stream) {
    if (rows < 0 || num_v_heads < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (rows == 0 || num_v_heads == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (a == nullptr || a_log == nullptr || dt_bias == nullptr || g_out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if ((b_opt == nullptr) != (beta_out_opt == nullptr)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (a_log_dtype < 0 || a_log_dtype > 2 || dt_bias_dtype < 0 || dt_bias_dtype > 2) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    const int64_t total = rows * static_cast<int64_t>(num_v_heads);
    constexpr int kThreads = 256;
    const unsigned int blocks = grid_1d(total, kThreads);
    gdn_decay_gate_kernel<<<blocks, kThreads, 0, stream>>>(
        a, a_log, dt_bias, b_opt, g_out, beta_out_opt,
        rows, num_v_heads, a_log_dtype, dt_bias_dtype);
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
