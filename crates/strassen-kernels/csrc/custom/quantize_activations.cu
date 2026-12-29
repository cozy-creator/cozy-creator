// SPDX-License-Identifier: Apache-2.0
// The activation side of the 8-bit linears, each row in one pass, optionally after its
// producer's norm, modulation and activation (`Prologue`): int8-convrot256 multiplies each
// 256-group by the regular Hadamard H4 x H4 x H4 x H4 (`formats.hadamard256`) / 16 and
// quantizes the row to int8; fp8-rowwise quantizes it to E4M3. With M <= kGemvRows, `gemv`
// does the int8 pass in every block and multiplies against the weight rows in the same launch.
//
// Register layout after SGLang's `convrot_int8` (Apache-2.0): a warp holds a 1024-value tile,
// 8 lanes per group and 32 values per lane. In-group index bits 0, 1, 2, 4, 6 are the register
// index and bits 3, 5, 7 the lane, so a lane loads four runs of 8 contiguous values, the
// first base-4 digit is in registers and each other digit has one bit in registers and one in
// the lane: one shuffle per value per digit, and no barrier until the row maximum.
// Imported from cozy-runtime commit b0aa48046191e42d6f70b10334f1e1b95dc15e3c (`kernels/csrc/gemm/rotate.cu`).
#include "export.h"
#include "kernel_table.hpp"
#include "gemm_int8.h"
#include "../ptx/wgmma_sm90.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>

namespace cozy_int8 {
namespace {

constexpr int kTile = 1024;
constexpr int kLaneValues = 32;
constexpr unsigned kFull = 0xffffffffu;

__device__ __forceinline__ float as_float(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float as_float(__half v) { return __half2float(v); }

template <typename T>
__device__ __forceinline__ T from_float(float v);
template <>
__device__ __forceinline__ __nv_bfloat16 from_float(float v) { return __float2bfloat16_rn(v); }
template <>
__device__ __forceinline__ __half from_float(float v) { return __float2half_rn(v); }

// Group offset of register run j (registers 8j..8j+7) on lane q of its group.
__device__ __forceinline__ int run_offset(int q, int j) {
    return ((q & 1) << 3) | ((j & 1) << 4) | ((q & 2) << 4) | ((j >> 1) << 6) | ((q & 4) << 5);
}

// The regular H4 on a digit held in registers: y_d = S - 2 x_{3-d}.
template <int B0, int B1>
__device__ __forceinline__ void stage_registers(float (&v)[kLaneValues]) {
#pragma unroll
    for (int r = 0; r < kLaneValues; ++r) {
        if ((r & (B0 | B1)) == 0) {
            const float a = v[r], b = v[r | B0], c = v[r | B1], d = v[r | B0 | B1];
            const float s = (a + b) + (c + d);
            v[r] = s - 2.f * d, v[r | B0] = s - 2.f * c, v[r | B1] = s - 2.f * b,
            v[r | B0 | B1] = s - 2.f * a;
        }
    }
}

// The same on a digit whose low bit is register bit RB and high bit lane bit X. Both lanes of a
// pair form S as (own pair) + (partner's pair), the same fp32 sum, so the result does not
// depend on which lane holds a value.
template <int RB, int X>
__device__ __forceinline__ void stage_split(float (&v)[kLaneValues]) {
#pragma unroll
    for (int r = 0; r < kLaneValues; ++r) {
        if ((r & RB) == 0) {
            const float a = v[r], b = v[r | RB];
            const float ap = __shfl_xor_sync(kFull, a, X), bp = __shfl_xor_sync(kFull, b, X);
            const float s = (a + b) + (ap + bp);
            v[r] = s - 2.f * bp;
            v[r | RB] = s - 2.f * ap;
        }
    }
}

// Where this lane's run j of tile `tile` starts in its row; the run is in the row when that is
// under K (K % 8 == 0).
__device__ __forceinline__ int run_start(int tile, int j) {
    const int lane = threadIdx.x & 31;
    return (tile * 4 + (lane >> 3)) * 256 + run_offset(lane & 7, j);
}

template <typename T>
__device__ __forceinline__ float2 unpack2(uint32_t w);
template <>
__device__ __forceinline__ float2 unpack2<__nv_bfloat16>(uint32_t w) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w));
}
template <>
__device__ __forceinline__ float2 unpack2<__half>(uint32_t w) {
    return __half22float2(*reinterpret_cast<const __half2*>(&w));
}

// Tile `tile` of `row` as f32 in the register layout; a run past K reads zeros.
template <typename T>
__device__ __forceinline__ void load_tile(const T* row, int tile, int K, float (&v)[kLaneValues]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint4 raw = make_uint4(0, 0, 0, 0);
        const int at = run_start(tile, j);
        if (at < K) raw = __ldg(reinterpret_cast<const uint4*>(row + at));
        float2 f = unpack2<T>(raw.x);
        v[8 * j + 0] = f.x;
        v[8 * j + 1] = f.y;
        f = unpack2<T>(raw.y);
        v[8 * j + 2] = f.x;
        v[8 * j + 3] = f.y;
        f = unpack2<T>(raw.z);
        v[8 * j + 4] = f.x;
        v[8 * j + 5] = f.y;
        f = unpack2<T>(raw.w);
        v[8 * j + 6] = f.x;
        v[8 * j + 7] = f.y;
    }
}

// The registers rotated and scaled by 1/16, their absolute maximum folded into `amax`.
__device__ __forceinline__ void rotate_values(float (&v)[kLaneValues], float& amax) {
    stage_registers<1, 2>(v);
    stage_split<4, 1>(v);
    stage_split<8, 2>(v);
    stage_split<16, 4>(v);
#pragma unroll
    for (int r = 0; r < kLaneValues; ++r) {
        v[r] *= 0.0625f;
        amax = fmaxf(amax, fabsf(v[r]));
    }
}

template <typename T>
__device__ __forceinline__ void rotate_tile(const T* row, int tile, int K,
                                            float (&v)[kLaneValues], float& amax) {
    load_tile(row, tile, K, v);
    rotate_values(v, amax);
}

__device__ __forceinline__ uint32_t pack4_i8(
    float v0, float v1, float v2, float v3, float inverse) {
    const int q0 = __float2int_rn(fmaxf(-127.f, fminf(127.f, v0 * inverse)));
    const int q1 = __float2int_rn(fmaxf(-127.f, fminf(127.f, v1 * inverse)));
    const int q2 = __float2int_rn(fmaxf(-127.f, fminf(127.f, v2 * inverse)));
    const int q3 = __float2int_rn(fmaxf(-127.f, fminf(127.f, v3 * inverse)));
    return __byte_perm(__byte_perm(q0, q1, 0x0040), __byte_perm(q2, q3, 0x0040), 0x5410);
}

// The tile's int8 values into `row_out` (global or shared memory).
__device__ __forceinline__ void store_tile(int8_t* row_out, int tile, int K,
                                           const float (&v)[kLaneValues], float inverse) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int at = run_start(tile, j);
        if (at < K) {
            const uint32_t w0 =
                pack4_i8(v[8 * j + 0], v[8 * j + 1], v[8 * j + 2], v[8 * j + 3], inverse);
            const uint32_t w1 =
                pack4_i8(v[8 * j + 4], v[8 * j + 5], v[8 * j + 6], v[8 * j + 7], inverse);
            *reinterpret_cast<uint2*>(row_out + at) = make_uint2(w0, w1);
        }
    }
}

// `v / scale` by its reciprocal `r` and one correction step: the rounded quotient, without the
// IEEE divide's cost per element (which bounded the pass at under half of B300's bandwidth).
__device__ __forceinline__ float quotient(float v, float scale, float r) {
    const float q = v * r;
    return fmaf(fmaf(-q, scale, v), r, q);
}

// Two values as E4M3 bytes, `v / scale` rounded to nearest even and saturated: the eager leaf's
// divide, clamp and cast.
__device__ __forceinline__ uint32_t fp8x2(float a, float b, float scale, float r) {
    return __nv_cvt_float2_to_fp8x2(make_float2(quotient(a, scale, r), quotient(b, scale, r)),
                                    __NV_SATFINITE, __NV_E4M3);
}

// The tile's E4M3 values into `row_out`.
__device__ __forceinline__ void store_fp8(uint8_t* row_out, int tile, int K,
                                          const float (&v)[kLaneValues], float scale) {
    const float r = 1.f / scale;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int at = run_start(tile, j);
        if (at >= K) continue;
        const uint32_t w0 = fp8x2(v[8 * j + 0], v[8 * j + 1], scale, r) |
                            (fp8x2(v[8 * j + 2], v[8 * j + 3], scale, r) << 16);
        const uint32_t w1 = fp8x2(v[8 * j + 4], v[8 * j + 5], scale, r) |
                            (fp8x2(v[8 * j + 6], v[8 * j + 7], scale, r) << 16);
        *reinterpret_cast<uint2*>(row_out + at) = make_uint2(w0, w1);
    }
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(kFull, v, o));
    return v;
}

__device__ __forceinline__ float row_scale(float amax) { return fmaxf(amax / 127.f, 1e-12f); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(kFull, v, o);
    return v;
}

// The sum over the row of each lane's `v`, through `slots` (one per warp of the block).
__device__ __forceinline__ float row_sum(float v, float* slots, int tiles) {
    const int tile = threadIdx.x >> 5, lane = threadIdx.x & 31;
    v = warp_sum(v);
    if (lane == 0) slots[threadIdx.y * tiles + tile] = v;
    __syncthreads();
    return warp_sum(lane < tiles ? slots[threadIdx.y * tiles + lane] : 0.f);
}

// Stream modulation `(1 + scale)` / `+ shift` and pointwise activation in 8-element chunks
// (zero secondary 32-float stack array alive beside `v[32]`).
template <typename T>
__device__ __forceinline__ void apply_scale_shift_act(const Prologue& p, int row, int tile, int K,
                                                      float (&v)[kLaneValues]) {
    if (p.scale != nullptr || p.shift != nullptr) {
        const int64_t entry = row / p.rows_per_entry;
        if (p.scale != nullptr) {
            const T* s_row = static_cast<const T*>(p.scale) + entry * p.scale_stride;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint4 raw = make_uint4(0, 0, 0, 0);
                const int at = run_start(tile, j);
                if (at < K) raw = __ldg(reinterpret_cast<const uint4*>(s_row + at));
                float2 f = unpack2<T>(raw.x);
                v[8 * j + 0] *= 1.f + f.x;
                v[8 * j + 1] *= 1.f + f.y;
                f = unpack2<T>(raw.y);
                v[8 * j + 2] *= 1.f + f.x;
                v[8 * j + 3] *= 1.f + f.y;
                f = unpack2<T>(raw.z);
                v[8 * j + 4] *= 1.f + f.x;
                v[8 * j + 5] *= 1.f + f.y;
                f = unpack2<T>(raw.w);
                v[8 * j + 6] *= 1.f + f.x;
                v[8 * j + 7] *= 1.f + f.y;
            }
        }
        if (p.shift != nullptr) {
            const T* sh_row = static_cast<const T*>(p.shift) + entry * p.shift_stride;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint4 raw = make_uint4(0, 0, 0, 0);
                const int at = run_start(tile, j);
                if (at < K) raw = __ldg(reinterpret_cast<const uint4*>(sh_row + at));
                float2 f = unpack2<T>(raw.x);
                v[8 * j + 0] += f.x;
                v[8 * j + 1] += f.y;
                f = unpack2<T>(raw.y);
                v[8 * j + 2] += f.x;
                v[8 * j + 3] += f.y;
                f = unpack2<T>(raw.z);
                v[8 * j + 4] += f.x;
                v[8 * j + 5] += f.y;
                f = unpack2<T>(raw.w);
                v[8 * j + 6] += f.x;
                v[8 * j + 7] += f.y;
            }
        }
    }
    if (p.activation == kActGelu) {
#pragma unroll
        for (int r = 0; r < kLaneValues; ++r) v[r] = 0.5f * v[r] * (1.f + erff(v[r] * 0.70710678f));
    } else if (p.activation == kActGeluTanh) {
#pragma unroll
        for (int r = 0; r < kLaneValues; ++r) {
            const float x = v[r];
            v[r] = 0.5f * x * (1.f + tanhf(0.79788456f * (x + 0.044715f * x * x * x)));
        }
    }
}

// `activation(norm(x) * (1 + scale) + shift)` on the registers, before the rotation.
template <typename T>
__device__ __forceinline__ void apply_prologue(const Prologue& p, int row, int tile, int K,
                                               float (&v)[kLaneValues], float* slots) {
    const int tiles = blockDim.x >> 5;
    if (p.norm != kNormNone) {
        float mean = 0.f;
        if (p.norm == kNormLayer) {
            float sum = 0.f;
#pragma unroll
            for (int r = 0; r < kLaneValues; ++r) sum += v[r];
            mean = row_sum(sum, slots, tiles) / float(K);
        }
        float squares = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (run_start(tile, j) < K) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float d = v[8 * j + i] - mean;
                    squares += d * d;
                }
            }
        }
        const float rstd = rsqrtf(row_sum(squares, slots + 32, tiles) / float(K) + p.eps);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const bool ok = run_start(tile, j) < K;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                v[8 * j + i] = ok ? (v[8 * j + i] - mean) * rstd : 0.f;
            }
        }
    }
    apply_scale_shift_act<T>(p, row, tile, K, v);
}

__device__ __forceinline__ float situ_elem(float x, float g) {
    return (4.f * tanhf(g * 0.25f) / (1.f + expf(-g))) * (25.f * tanhf(x / 25.f));
}

// The gated SiTU of a row's [hidden | gate] halves: `v` holds the hidden tile, `gate_row` the gate.
template <typename T>
__device__ __forceinline__ void apply_situ(const T* gate_row, int tile, int K,
                                           float (&v)[kLaneValues]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint4 raw = make_uint4(0, 0, 0, 0);
        const int at = run_start(tile, j);
        if (at < K) raw = __ldg(reinterpret_cast<const uint4*>(gate_row + at));
        float2 f = unpack2<T>(raw.x);
        v[8 * j + 0] = situ_elem(v[8 * j + 0], f.x);
        v[8 * j + 1] = situ_elem(v[8 * j + 1], f.y);
        f = unpack2<T>(raw.y);
        v[8 * j + 2] = situ_elem(v[8 * j + 2], f.x);
        v[8 * j + 3] = situ_elem(v[8 * j + 3], f.y);
        f = unpack2<T>(raw.z);
        v[8 * j + 4] = situ_elem(v[8 * j + 4], f.x);
        v[8 * j + 5] = situ_elem(v[8 * j + 5], f.y);
        f = unpack2<T>(raw.w);
        v[8 * j + 6] = situ_elem(v[8 * j + 6], f.x);
        v[8 * j + 7] = situ_elem(v[8 * j + 7], f.y);
    }
}

template <typename T>
__device__ __forceinline__ float swiglu_elem(float g, float u) {
    const float silu = as_float(from_float<T>(__fdiv_rn(g, 1.f + expf(-g))));
    return as_float(from_float<T>(silu * u));
}

// `silu(gate) * up` on the gate tile in the registers, rounded as the eager SwiGLU rounds it:
// torch's silu `g / (1 + exp(-g))` (IEEE divide), then the product, each to the row dtype.
template <typename T>
__device__ __forceinline__ void apply_swiglu(const T* up_row, int tile, int K,
                                             float (&v)[kLaneValues]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint4 raw = make_uint4(0, 0, 0, 0);
        const int at = run_start(tile, j);
        if (at < K) raw = __ldg(reinterpret_cast<const uint4*>(up_row + at));
        float2 f = unpack2<T>(raw.x);
        v[8 * j + 0] = swiglu_elem<T>(v[8 * j + 0], f.x);
        v[8 * j + 1] = swiglu_elem<T>(v[8 * j + 1], f.y);
        f = unpack2<T>(raw.y);
        v[8 * j + 2] = swiglu_elem<T>(v[8 * j + 2], f.x);
        v[8 * j + 3] = swiglu_elem<T>(v[8 * j + 3], f.y);
        f = unpack2<T>(raw.z);
        v[8 * j + 4] = swiglu_elem<T>(v[8 * j + 4], f.x);
        v[8 * j + 5] = swiglu_elem<T>(v[8 * j + 5], f.y);
        f = unpack2<T>(raw.w);
        v[8 * j + 6] = swiglu_elem<T>(v[8 * j + 6], f.x);
        v[8 * j + 7] = swiglu_elem<T>(v[8 * j + 7], f.y);
    }
}

// The same on a row's [up | gate] halves: `v` holds the up tile, `gate_row` the gate.
template <typename T>
__device__ __forceinline__ void apply_swiglu_halves(const T* gate_row, int tile, int K,
                                                    float (&v)[kLaneValues]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint4 raw = make_uint4(0, 0, 0, 0);
        const int at = run_start(tile, j);
        if (at < K) raw = __ldg(reinterpret_cast<const uint4*>(gate_row + at));
        float2 f = unpack2<T>(raw.x);
        v[8 * j + 0] = swiglu_elem<T>(f.x, v[8 * j + 0]);
        v[8 * j + 1] = swiglu_elem<T>(f.y, v[8 * j + 1]);
        f = unpack2<T>(raw.y);
        v[8 * j + 2] = swiglu_elem<T>(f.x, v[8 * j + 2]);
        v[8 * j + 3] = swiglu_elem<T>(f.y, v[8 * j + 3]);
        f = unpack2<T>(raw.z);
        v[8 * j + 4] = swiglu_elem<T>(f.x, v[8 * j + 4]);
        v[8 * j + 5] = swiglu_elem<T>(f.y, v[8 * j + 5]);
        f = unpack2<T>(raw.w);
        v[8 * j + 6] = swiglu_elem<T>(f.x, v[8 * j + 6]);
        v[8 * j + 7] = swiglu_elem<T>(f.y, v[8 * j + 7]);
    }
}

template <typename T>
__device__ __forceinline__ void apply_multitile_prologue(
    const Prologue& p, int row, int tile, int K, bool halves, bool gated, const T* in,
    float mean, float rstd, float (&v)[kLaneValues]) {
    if (halves) {
        apply_swiglu_halves(in + K, tile, K, v);
    } else if (gated) {
        apply_situ(in + K, tile, K, v);
    } else if (p.activation == kActSwiglu) {
        apply_swiglu(static_cast<const T*>(p.up) + int64_t(row) * K, tile, K, v);
    } else {
        if (p.norm != kNormNone) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const bool ok = run_start(tile, j) < K;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    v[8 * j + i] = ok ? (v[8 * j + i] - mean) * rstd : 0.f;
                }
            }
        }
        apply_scale_shift_act<T>(p, row, tile, K, v);
    }
}

// The TMA GEMMs of sm_90 and sm_120 (wgmma, mma.sync's fp8) launch as programmatic dependents
// of this kernel: they start their prologue as soon as every block here has begun, and wait
// for this grid before reading. Those of sm_100 (tcgen05) start when it has ended (`launch_product.cuh`).

// Single-pass kernel for K <= 16384 (<= 16 tiles, <= 512 threads -> 128 regs/thread budget, 0B spills).
// blockDim (32 * tiles, rows): each warp holds one tile of its row in registers across the
// barriers, where the row's warps exchange their sums (a prologue's norm) and maxima.
template <typename T, bool kPrologue, bool kFp8>
__global__ void __launch_bounds__(512, 1) quantize_activations_kernel(
    const T* __restrict__ x, void* __restrict__ q, float* __restrict__ scales, int M, int K,
    const Prologue prologue) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    strassen::ptx::griddepcontrol_launch_dependents();
#endif
    __shared__ float partial[kPrologue ? 96 : 32];
    const int tiles = blockDim.x >> 5, tile = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const bool live = row < M;  // a padding row rotates nothing and still meets the barriers
    float v[kLaneValues];
    float amax = 0.f;
    // A gated row is twice the quantized width: its hidden half, then its gate half.
    const bool halves = kPrologue && prologue.activation == kActSwiglu && prologue.up == nullptr;
    const bool gated = kPrologue && (prologue.activation == kActSitu || halves);
    const T* in = x + int64_t(live ? row : 0) * (gated ? 2 * int64_t(K) : K);
    load_tile(in, tile, live ? K : 0, v);
    if constexpr (kPrologue) {
        if (halves)
            apply_swiglu_halves(in + K, tile, live ? K : 0, v);
        else if (gated)
            apply_situ(in + K, tile, live ? K : 0, v);
        else if (prologue.activation == kActSwiglu)
            apply_swiglu(static_cast<const T*>(prologue.up) + int64_t(live ? row : 0) * K, tile,
                         live ? K : 0, v);
        else
            apply_prologue<T>(prologue, live ? row : 0, tile, K, v, partial + 32);
    }
    if constexpr (kFp8) {
#pragma unroll
        for (int r = 0; r < kLaneValues; ++r) amax = fmaxf(amax, fabsf(v[r]));
    } else {
        rotate_values(v, amax);
    }
    amax = warp_max(amax);
    if (lane == 0) partial[threadIdx.y * tiles + tile] = amax;
    __syncthreads();
    amax = warp_max(lane < tiles ? partial[threadIdx.y * tiles + lane] : 0.f);
    // fp8: eager's `amax / 448` as torch runs it on CUDA, a multiply by the f32 reciprocal.
    const float scale = kFp8 ? fmaxf(amax * (1.f / 448.f), 1e-12f) : row_scale(amax);
    if (!live) return;
    if (threadIdx.x == 0) scales[row] = scale;
    if constexpr (kFp8)
        store_fp8(static_cast<uint8_t*>(q) + int64_t(row) * K, tile, K, v, scale);
    else
        store_tile(static_cast<int8_t*>(q) + int64_t(row) * K, tile, K, v, 1.f / scale);
}

constexpr int kMultiTileThreads = 256;
constexpr int kMultiTileWarps = kMultiTileThreads / 32;

// Multi-tile 2-pass kernel for wide rows K > 16384 (up to kMaxK=32768 and beyond):
// 8 warps stride across tiles with a 255-reg/thread budget (0B spills across all SMs).
template <typename T, bool kPrologue, bool kFp8>
__global__ void __launch_bounds__(kMultiTileThreads, 1) quantize_activations_multitile_kernel(
    const T* __restrict__ x, void* __restrict__ q, float* __restrict__ scales, int M, int K,
    const Prologue prologue) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    strassen::ptx::griddepcontrol_launch_dependents();
#endif
    (void)M;
    __shared__ float partial[kPrologue ? 96 : 32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x;
    const int tiles = (K + kTile - 1) / kTile;
    const bool halves = kPrologue && prologue.activation == kActSwiglu && prologue.up == nullptr;
    const bool gated = kPrologue && (prologue.activation == kActSitu || halves);
    const T* in = x + int64_t(row) * (gated ? 2 * int64_t(K) : K);

    float mean = 0.f;
    float rstd = 1.f;
    if constexpr (!kPrologue) {
        (void)mean;
        (void)rstd;
    }
    if constexpr (kPrologue) {
        if (!halves && !gated && prologue.activation != kActSwiglu && prologue.norm != kNormNone) {
            if (prologue.norm == kNormLayer) {
                float sum = 0.f;
                for (int t = warp; t < tiles; t += kMultiTileWarps) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int at = run_start(t, j);
                        if (at < K) {
                            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(in + at));
                            float2 f = unpack2<T>(raw.x);
                            sum += f.x + f.y;
                            f = unpack2<T>(raw.y);
                            sum += f.x + f.y;
                            f = unpack2<T>(raw.z);
                            sum += f.x + f.y;
                            f = unpack2<T>(raw.w);
                            sum += f.x + f.y;
                        }
                    }
                }
                mean = row_sum(sum, partial + 32, kMultiTileWarps) / float(K);
            }
            float squares = 0.f;
            for (int t = warp; t < tiles; t += kMultiTileWarps) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int at = run_start(t, j);
                    if (at < K) {
                        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(in + at));
                        float2 f = unpack2<T>(raw.x);
                        float d0 = f.x - mean, d1 = f.y - mean;
                        squares += d0 * d0 + d1 * d1;
                        f = unpack2<T>(raw.y);
                        d0 = f.x - mean;
                        d1 = f.y - mean;
                        squares += d0 * d0 + d1 * d1;
                        f = unpack2<T>(raw.z);
                        d0 = f.x - mean;
                        d1 = f.y - mean;
                        squares += d0 * d0 + d1 * d1;
                        f = unpack2<T>(raw.w);
                        d0 = f.x - mean;
                        d1 = f.y - mean;
                        squares += d0 * d0 + d1 * d1;
                    }
                }
            }
            rstd = rsqrtf(row_sum(squares, partial + 64, kMultiTileWarps) / float(K) + prologue.eps);
        }
    }

    float amax = 0.f;
    for (int t = warp; t < tiles; t += kMultiTileWarps) {
        float v[kLaneValues];
        load_tile(in, t, K, v);
        if constexpr (kPrologue) {
            apply_multitile_prologue<T>(prologue, row, t, K, halves, gated, in, mean, rstd, v);
        }
        if constexpr (kFp8) {
#pragma unroll
            for (int r = 0; r < kLaneValues; ++r) amax = fmaxf(amax, fabsf(v[r]));
        } else {
            rotate_values(v, amax);
        }
    }
    amax = warp_max(amax);
    if (lane == 0) partial[warp] = amax;
    __syncthreads();
    amax = warp_max(lane < kMultiTileWarps ? partial[lane] : 0.f);
    const float scale = kFp8 ? fmaxf(amax * (1.f / 448.f), 1e-12f) : row_scale(amax);
    if (threadIdx.x == 0) scales[row] = scale;

    const float inv_scale = kFp8 ? 0.f : (1.f / scale);
    for (int t = warp; t < tiles; t += kMultiTileWarps) {
        float v[kLaneValues];
        load_tile(in, t, K, v);
        if constexpr (kPrologue) {
            apply_multitile_prologue<T>(prologue, row, t, K, halves, gated, in, mean, rstd, v);
        }
        if constexpr (!kFp8) {
            float unused = 0.f;
            rotate_values(v, unused);
        }
        if constexpr (kFp8)
            store_fp8(static_cast<uint8_t*>(q) + int64_t(row) * K, t, K, v, scale);
        else
            store_tile(static_cast<int8_t*>(q) + int64_t(row) * K, t, K, v, inv_scale);
    }
}

__device__ __forceinline__ int dot16(const int4& a, const int4& b, int acc) {
    acc = __dp4a(a.x, b.x, acc);
    acc = __dp4a(a.y, b.y, acc);
    acc = __dp4a(a.z, b.z, acc);
    return __dp4a(a.w, b.w, acc);
}

constexpr int kGemvThreads = 256;
constexpr int kGemvWarps = kGemvThreads / 32;

// M rows: every block rotates and quantizes them into shared memory (two passes, the first
// for the row maxima), then each warp takes whole weight rows, 16 bytes a lane.
template <typename T, typename Out, int M>
__global__ void __launch_bounds__(kGemvThreads) gemv_int8_hadamard_kernel(
    const T* __restrict__ x, const int8_t* __restrict__ w, const float* __restrict__ w_scale,
    const Out* __restrict__ bias, Out* __restrict__ out, int N, int K) {
    extern __shared__ int4 shared[];
    int8_t* xq = reinterpret_cast<int8_t*>(shared);
    __shared__ float partial[M][kGemvWarps];
    __shared__ float xs[M];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int tiles = (K + kTile - 1) / kTile;
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float v[kLaneValues];
        float amax = 0.f;
        for (int t = warp; t < tiles; t += kGemvWarps) rotate_tile(x + int64_t(m) * K, t, K, v, amax);
        amax = warp_max(amax);
        if (lane == 0) partial[m][warp] = amax;
    }
    __syncthreads();
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float scale = row_scale(warp_max(lane < kGemvWarps ? partial[m][lane] : 0.f));
        if (threadIdx.x == 0) xs[m] = scale;
        for (int t = warp; t < tiles; t += kGemvWarps) {
            float v[kLaneValues];
            float unused = 0.f;
            rotate_tile(x + int64_t(m) * K, t, K, v, unused);
            store_tile(xq + m * K, t, K, v, 1.f / scale);
        }
    }
    __syncthreads();
    for (int n = blockIdx.x * kGemvWarps + warp; n < N; n += gridDim.x * kGemvWarps) {
        const int8_t* wr = w + int64_t(n) * K;
        int acc[M];
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = 0;
#pragma unroll 4
        for (int k = lane * 16; k < K; k += 512) {
            const int4 wv = __ldg(reinterpret_cast<const int4*>(wr + k));
#pragma unroll
            for (int m = 0; m < M; ++m)
                acc[m] = dot16(wv, *reinterpret_cast<const int4*>(xq + m * K + k), acc[m]);
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc[m] += __shfl_xor_sync(kFull, acc[m], o);
        }
        if (lane == 0) {
            const float ws = w_scale[n];
            const float b = bias != nullptr ? as_float(bias[n]) : 0.f;
#pragma unroll
            for (int m = 0; m < M; ++m)
                out[int64_t(m) * N + n] = from_float<Out>(float(acc[m]) * xs[m] * ws + b);
        }
    }
}

template <typename T, bool kFp8>
cudaError_t quantize_as(const void* x, void* q, float* scales, int M, int K,
                        const Prologue& prologue, cudaStream_t s) {
    const int tiles = (K + kTile - 1) / kTile;
    const bool any = prologue.norm != kNormNone || prologue.scale != nullptr ||
                     prologue.shift != nullptr || prologue.activation != kActNone;
    const T* rows_in = static_cast<const T*>(x);
    if (tiles <= 16) {
        const int rows = std::max(1, std::min(M, 8 / tiles));
        const dim3 grid((M + rows - 1) / rows), block(32 * tiles, rows);
        if (any)
            quantize_activations_kernel<T, true, kFp8><<<grid, block, 0, s>>>(rows_in, q, scales, M, K, prologue);
        else
            quantize_activations_kernel<T, false, kFp8><<<grid, block, 0, s>>>(rows_in, q, scales, M, K, prologue);
    } else {
        const dim3 grid(M), block(kMultiTileThreads, 1);
        if (any)
            quantize_activations_multitile_kernel<T, true, kFp8><<<grid, block, 0, s>>>(
                rows_in, q, scales, M, K, prologue);
        else
            quantize_activations_multitile_kernel<T, false, kFp8><<<grid, block, 0, s>>>(
                rows_in, q, scales, M, K, prologue);
    }
    return cudaGetLastError();
}

__device__ __forceinline__ float exact_sigmoid_f32(float v) {
    if (v >= 0.0f) {
        return __fdiv_rn(1.0f, 1.0f + expf(-v));
    }
    const float ex = expf(v);
    return __fdiv_rn(ex, 1.0f + ex);
}

// Clamped SwiGLU7 in exact FP32 (MAGI-2):
//   g_c = min(g, 7.0), u_c = clamp(u, -7.0, 7.0),
//   y = g_c * sigmoid(1.702 * g_c) * (u_c + 1.0).
__device__ __forceinline__ float swiglu7_elem(float g, float u) {
    const float g_c = fminf(g, 7.0f);
    const float u_c = fminf(fmaxf(u, -7.0f), 7.0f);
    return (g_c * exact_sigmoid_f32(1.702f * g_c)) * (u_c + 1.0f);
}

template <typename T>
__device__ __forceinline__ void apply_swiglu7(
    const T* up_row, int tile, int K, float (&v)[kLaneValues]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint4 raw = make_uint4(0, 0, 0, 0);
        const int at = run_start(tile, j);
        if (at < K) raw = __ldg(reinterpret_cast<const uint4*>(up_row + at));
        float2 f = unpack2<T>(raw.x);
        v[8 * j + 0] = swiglu7_elem(v[8 * j + 0], f.x);
        v[8 * j + 1] = swiglu7_elem(v[8 * j + 1], f.y);
        f = unpack2<T>(raw.y);
        v[8 * j + 2] = swiglu7_elem(v[8 * j + 2], f.x);
        v[8 * j + 3] = swiglu7_elem(v[8 * j + 3], f.y);
        f = unpack2<T>(raw.z);
        v[8 * j + 4] = swiglu7_elem(v[8 * j + 4], f.x);
        v[8 * j + 5] = swiglu7_elem(v[8 * j + 5], f.y);
        f = unpack2<T>(raw.w);
        v[8 * j + 6] = swiglu7_elem(v[8 * j + 6], f.x);
        v[8 * j + 7] = swiglu7_elem(v[8 * j + 7], f.y);
    }
}

// Single-pass fused SwiGLU7 + ConvRot-256 (`kron_regular_h4`) + INT8 rowwise quantizer (`K <= 16384`).
template <typename T>
__global__ void __launch_bounds__(512, 1) swiglu7_convrot256_quantize_int8_kernel(
    const T* __restrict__ gate_up,
    const T* __restrict__ up_opt,
    int8_t* __restrict__ q_out,
    float* __restrict__ scales_out,
    int M,
    int K,
    int gate_first) {
    __shared__ float partial[32];
    const int tiles = blockDim.x >> 5, tile = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const bool live = row < M;
    const int64_t r = live ? row : 0;
    const T* gate_row = (up_opt != nullptr)
        ? (gate_up + r * K)
        : (gate_first != 0 ? (gate_up + r * (2 * int64_t(K)))
                           : (gate_up + r * (2 * int64_t(K)) + K));
    const T* up_row = (up_opt != nullptr)
        ? (up_opt + r * K)
        : (gate_first != 0 ? (gate_up + r * (2 * int64_t(K)) + K)
                           : (gate_up + r * (2 * int64_t(K))));

    float v[kLaneValues];
    float amax = 0.f;
    load_tile(gate_row, tile, live ? K : 0, v);
    apply_swiglu7(up_row, tile, live ? K : 0, v);
    rotate_values(v, amax);

    amax = warp_max(amax);
    if (lane == 0) partial[threadIdx.y * tiles + tile] = amax;
    __syncthreads();
    amax = warp_max(lane < tiles ? partial[threadIdx.y * tiles + lane] : 0.f);
    const float scale = row_scale(amax);
    if (!live) return;
    if (threadIdx.x == 0) scales_out[row] = scale;
    store_tile(q_out + int64_t(row) * K, tile, K, v, 1.f / scale);
}

// Multi-tile 2-pass fused SwiGLU7 + ConvRot-256 + INT8 quantizer for wide rows (`K > 16384`).
template <typename T>
__global__ void __launch_bounds__(kMultiTileThreads, 1) swiglu7_convrot256_quantize_int8_multitile_kernel(
    const T* __restrict__ gate_up,
    const T* __restrict__ up_opt,
    int8_t* __restrict__ q_out,
    float* __restrict__ scales_out,
    int M,
    int K,
    int gate_first) {
    (void)M;
    __shared__ float partial[32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x;
    const int tiles = (K + kTile - 1) / kTile;
    const T* gate_row = (up_opt != nullptr)
        ? (gate_up + int64_t(row) * K)
        : (gate_first != 0 ? (gate_up + int64_t(row) * (2 * int64_t(K)))
                           : (gate_up + int64_t(row) * (2 * int64_t(K)) + K));
    const T* up_row = (up_opt != nullptr)
        ? (up_opt + int64_t(row) * K)
        : (gate_first != 0 ? (gate_up + int64_t(row) * (2 * int64_t(K)) + K)
                           : (gate_up + int64_t(row) * (2 * int64_t(K))));

    float amax = 0.f;
    for (int t = warp; t < tiles; t += kMultiTileWarps) {
        float v[kLaneValues];
        load_tile(gate_row, t, K, v);
        apply_swiglu7(up_row, t, K, v);
        rotate_values(v, amax);
    }
    amax = warp_max(amax);
    if (lane == 0) partial[warp] = amax;
    __syncthreads();
    amax = warp_max(lane < kMultiTileWarps ? partial[lane] : 0.f);
    const float scale = row_scale(amax);
    if (threadIdx.x == 0) scales_out[row] = scale;

    const float inv_scale = 1.f / scale;
    for (int t = warp; t < tiles; t += kMultiTileWarps) {
        float v[kLaneValues];
        float unused = 0.f;
        load_tile(gate_row, t, K, v);
        apply_swiglu7(up_row, t, K, v);
        rotate_values(v, unused);
        store_tile(q_out + int64_t(row) * K, t, K, v, inv_scale);
    }
}

template <typename T>
cudaError_t swiglu7_rotate_quantize_as(
    const void* gate_up,
    const void* up_opt,
    int8_t* q_out,
    float* scales_out,
    int M,
    int K,
    int gate_first,
    cudaStream_t s) {
    const int tiles = (K + kTile - 1) / kTile;
    const T* gu_ptr = static_cast<const T*>(gate_up);
    const T* up_ptr = static_cast<const T*>(up_opt);
    if (tiles <= 16) {
        const int rows = std::max(1, std::min(M, 8 / tiles));
        const dim3 grid((M + rows - 1) / rows), block(32 * tiles, rows);
        swiglu7_convrot256_quantize_int8_kernel<T><<<grid, block, 0, s>>>(
            gu_ptr, up_ptr, q_out, scales_out, M, K, gate_first);
    } else {
        const dim3 grid(M), block(kMultiTileThreads, 1);
        swiglu7_convrot256_quantize_int8_multitile_kernel<T><<<grid, block, 0, s>>>(
            gu_ptr, up_ptr, q_out, scales_out, M, K, gate_first);
    }
    return cudaGetLastError();
}

template <typename T, typename Out>
cudaError_t gemv_as(const T* x, const int8_t* w, const float* ws, const Out* bias, Out* out, int M,
             int N, int K, int sms, cudaStream_t s) {
    const int blocks = std::min((N + kGemvWarps - 1) / kGemvWarps, sms * 4);
    const size_t smem = size_t(M) * K;
    switch (M) {
        case 1: gemv_int8_hadamard_kernel<T, Out, 1><<<blocks, kGemvThreads, smem, s>>>(x, w, ws, bias, out, N, K); break;
        case 2: gemv_int8_hadamard_kernel<T, Out, 2><<<blocks, kGemvThreads, smem, s>>>(x, w, ws, bias, out, N, K); break;
        case 3: gemv_int8_hadamard_kernel<T, Out, 3><<<blocks, kGemvThreads, smem, s>>>(x, w, ws, bias, out, N, K); break;
        default: gemv_int8_hadamard_kernel<T, Out, 4><<<blocks, kGemvThreads, smem, s>>>(x, w, ws, bias, out, N, K); break;
    }
    return cudaGetLastError();
}

}  // namespace

cudaError_t rotate_quantize(const void* x, bool x_half, int8_t* q, float* scales, int M, int K,
                            const Prologue& prologue, cudaStream_t stream) {
    return (x_half ? quantize_as<__half, false> : quantize_as<__nv_bfloat16, false>)(
        x, q, scales, M, K, prologue, stream);
}

cudaError_t fp8_quantize(const void* x, bool x_half, void* q, float* scales, int M, int K,
                         const Prologue& prologue, cudaStream_t stream) {
    return (x_half ? quantize_as<__half, true> : quantize_as<__nv_bfloat16, true>)(
        x, q, scales, M, K, prologue, stream);
}

cudaError_t gemv(const void* x, bool x_half, const int8_t* w, const float* w_scale,
                 const void* bias, void* out, bool out_half, int M, int N, int K, int sms,
                 cudaStream_t stream) {
    // Its rows sit in shared memory beside the per-warp partial sums: within the 48 KiB a
    // launch has without opting in, or the rotation and GEMM serve the call.
    const size_t fixed = size_t(M) * (kGemvWarps + 1) * sizeof(float);
    if (M < 1 || M > kGemvRows || size_t(M) * K + fixed > 48 * 1024 || x_half != out_half)
        return cudaErrorNotSupported;
    if (x_half)
        return gemv_as(static_cast<const __half*>(x), w, w_scale,
                       static_cast<const __half*>(bias), static_cast<__half*>(out), M, N, K, sms,
                       stream);
    return gemv_as(static_cast<const __nv_bfloat16*>(x), w, w_scale,
                   static_cast<const __nv_bfloat16*>(bias), static_cast<__nv_bfloat16*>(out), M,
                   N, K, sms, stream);
}

}  // namespace cozy_int8

extern "C" {

STRASSEN_EXPORT int quantize_int8_hadamard(
    const void* x,
    bool x_half,
    int8_t* q,
    float* scales,
    int m,
    int k,
    const cozy_int8::Prologue* prologue,
    cudaStream_t stream) {
    const cozy_int8::Prologue empty{};
    return static_cast<int>(cozy_int8::rotate_quantize(
        x, x_half, q, scales, m, k, prologue != nullptr ? *prologue : empty, stream));
}

STRASSEN_EXPORT int quantize_fp8_rowwise(
    const void* x,
    bool x_half,
    void* q,
    float* scales,
    int m,
    int k,
    const cozy_int8::Prologue* prologue,
    cudaStream_t stream) {
    const cozy_int8::Prologue empty{};
    return static_cast<int>(cozy_int8::fp8_quantize(
        x, x_half, q, scales, m, k, prologue != nullptr ? *prologue : empty, stream));
}

STRASSEN_EXPORT int gemv_int8_hadamard(
    const void* x,
    bool x_half,
    const int8_t* w,
    const float* w_scale,
    const void* bias,
    void* out,
    bool out_half,
    int m,
    int n,
    int k,
    int sms,
    cudaStream_t stream) {
    return static_cast<int>(cozy_int8::gemv(
        x, x_half, w, w_scale, bias, out, out_half, m, n, k, sms, stream));
}

STRASSEN_EXPORT int swiglu7_convrot256_quantize_int8(
    const void* gate_up,
    const void* up_opt,
    bool x_half,
    int8_t* q_out,
    float* scales_out,
    int m,
    int k,
    int gate_first,
    cudaStream_t stream) {
    if (m < 0 || k <= 0 || (k % 256) != 0 || k > cozy_int8::kMaxK) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (m == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (gate_up == nullptr || q_out == nullptr || scales_out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(
        (x_half ? cozy_int8::swiglu7_rotate_quantize_as<__half>
                : cozy_int8::swiglu7_rotate_quantize_as<__nv_bfloat16>)(
            gate_up, up_opt, q_out, scales_out, m, k, gate_first, stream));
}

}  // extern "C"
