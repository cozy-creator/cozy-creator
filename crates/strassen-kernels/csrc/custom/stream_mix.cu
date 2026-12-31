// SPDX-License-Identifier: Apache-2.0
// Hyper-connections with four streams, as in MAGI-2 (SandAI, `magi2_preview.py`: `_apply_hpre`, `_sinkhorn_knopp`, `_hyper_connect`):
// a layer reads a gated sum of a row's streams, and afterwards the streams are mixed by a doubly stochastic 4x4 matrix of that row
// while the layer's result goes into each of them. Gates and matrices come as logits, one set a row.
// Compiled WITHOUT `--use_fast_math` (exact IEEE-754 float32 sums).

#include "cuda_common.cuh"
#include "kernel_table.hpp"

using namespace strassen_kernels_detail;

namespace {

constexpr int kStreams = 4;
constexpr int kThreads = 256;

__device__ __forceinline__ float2 pair(__nv_bfloat162 v) {
    return {__low2float(v), __high2float(v)};
}

// Each thread takes two neighbouring columns of a row.
__global__ void stream_sum_kernel(
    const __nv_bfloat162* __restrict__ x, const float* __restrict__ gate, __nv_bfloat162* __restrict__ out,
    int64_t pairs, int columns, float scale) {
    for (int64_t i = int64_t(blockIdx.x) * kThreads + threadIdx.x; i < pairs; i += int64_t(gridDim.x) * kThreads) {
        const int64_t row = i / columns, first = row * 3 * columns + i;
        float2 sum = {0.0f, 0.0f};
        for (int s = 0; s < kStreams; ++s) {
            const float g = exact_sigmoid_f32(gate[row * kStreams + s]);
            const float2 v = pair(x[first + int64_t(s) * columns]);
            sum.x += g * v.x;
            sum.y += g * v.y;
        }
        out[i] = __floats2bfloat162_rn(scale * sum.x, scale * sum.y);
    }
}

// Sinkhorn-Knopp from exp(logits): columns first, then rows, so many times. One thread a row.
__global__ void doubly_stochastic_kernel(
    const float* __restrict__ logits, float* __restrict__ out, int64_t rows, int iterations) {
    for (int64_t row = int64_t(blockIdx.x) * kThreads + threadIdx.x; row < rows; row += int64_t(gridDim.x) * kThreads) {
        const float4* in = reinterpret_cast<const float4*>(logits) + row * kStreams;
        float4 a = in[0], b = in[1], c = in[2], d = in[3];
        const auto most = [](float4 v) { return fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)); };
        const float top = fmaxf(fmaxf(most(a), most(b)), fmaxf(most(c), most(d)));
        const auto power = [top](float4 v) { return make_float4(expf(v.x - top), expf(v.y - top), expf(v.z - top), expf(v.w - top)); };
        a = power(a), b = power(b), c = power(c), d = power(d);
        constexpr float kEps = 1e-12f;
        for (int i = 0; i < iterations; ++i) {
            const float4 by = {
                1.0f / ((a.x + b.x) + (c.x + d.x) + kEps), 1.0f / ((a.y + b.y) + (c.y + d.y) + kEps),
                1.0f / ((a.z + b.z) + (c.z + d.z) + kEps), 1.0f / ((a.w + b.w) + (c.w + d.w) + kEps)};
            const auto both = [by](float4& v) {
                v = {v.x * by.x, v.y * by.y, v.z * by.z, v.w * by.w};
                const float r = 1.0f / ((v.x + v.y) + (v.z + v.w) + kEps);
                v = {v.x * r, v.y * r, v.z * r, v.w * r};
            };
            both(a), both(b), both(c), both(d);
        }
        float4* to = reinterpret_cast<float4*>(out) + row * kStreams;
        to[0] = a, to[1] = b, to[2] = c, to[3] = d;
    }
}

// `out` may be `x`: a thread reads its columns of all streams before it writes them.
__global__ void stream_mix_add_kernel(
    const __nv_bfloat162* x, const __nv_bfloat162* __restrict__ y, const float* __restrict__ gate,
    const float* __restrict__ mix, __nv_bfloat162* out, int64_t pairs, int columns, float scale) {
    for (int64_t i = int64_t(blockIdx.x) * kThreads + threadIdx.x; i < pairs; i += int64_t(gridDim.x) * kThreads) {
        const int64_t row = i / columns, first = row * 3 * columns + i;
        const float2 add = pair(y[i]);
        float2 v[kStreams];
#pragma unroll
        for (int s = 0; s < kStreams; ++s) v[s] = pair(x[first + int64_t(s) * columns]);
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const float g = scale * exact_sigmoid_f32(gate[row * kStreams + s]);
            const float4 m = reinterpret_cast<const float4*>(mix)[row * kStreams + s];
            const float a = ((m.x * v[0].x + m.y * v[1].x) + (m.z * v[2].x + m.w * v[3].x)) + g * add.x;
            const float b = ((m.x * v[0].y + m.y * v[1].y) + (m.z * v[2].y + m.w * v[3].y)) + g * add.y;
            out[first + int64_t(s) * columns] = __floats2bfloat162_rn(a, b);
        }
    }
}

template <typename... P>
bool aligned(int by, P... p) {
    return ((reinterpret_cast<uintptr_t>(p) % by == 0 && p != nullptr) && ...);
}

}  // namespace

extern "C" {

// `x` [rows, 4, dim] and `out` [rows, dim] BF16, `gate` [rows, 4]: out = scale * sum over s of sigmoid(gate[s]) * x[s].
STRASSEN_EXPORT int stream_sum_bf16(
    const void* x, const float* gate, void* out, int64_t rows, int dim, float scale, cudaStream_t stream) {
    if (rows <= 0 || dim <= 0 || dim % 2 != 0 || !aligned(4, x, gate, out)) return static_cast<int>(cudaErrorInvalidValue);
    const int64_t pairs = rows * (dim / 2);
    stream_sum_kernel<<<grid_1d(pairs, kThreads), kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat162*>(x), gate, static_cast<__nv_bfloat162*>(out), pairs, dim / 2, scale);
    return static_cast<int>(cudaGetLastError());
}

// `x` and `out` [rows, 4, dim] and `y` [rows, dim] BF16, `gate` [rows, 4], `mix` [rows, 4, 4] logits, `matrices` room for as many:
// out[s] = sum over j of M[s, j] * x[j] + scale * sigmoid(gate[s]) * y, with M = Sinkhorn(mix).
STRASSEN_EXPORT int stream_mix_add_bf16(
    const void* x, const void* y, const float* gate, const float* mix, float* matrices, void* out, int64_t rows, int dim,
    float scale, int iterations, cudaStream_t stream) {
    if (rows <= 0 || dim <= 0 || dim % 2 != 0 || iterations <= 0 || !aligned(4, x, y, gate, out) || !aligned(16, mix, matrices)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    doubly_stochastic_kernel<<<grid_1d(rows, kThreads), kThreads, 0, stream>>>(mix, matrices, rows, iterations);
    const int64_t pairs = rows * (dim / 2);
    stream_mix_add_kernel<<<grid_1d(pairs, kThreads), kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat162*>(x), static_cast<const __nv_bfloat162*>(y), gate, matrices,
        static_cast<__nv_bfloat162*>(out), pairs, dim / 2, scale);
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
