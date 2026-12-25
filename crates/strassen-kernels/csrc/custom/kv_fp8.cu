// SPDX-License-Identifier: Apache-2.0
// Exact IEEE-754 GPU OCP FP8 E4M3FN KV-cache quantize & dequantize kernels (`cr-577`).
// Compiled in `sk_exact` WITHOUT `--use_fast_math` (strictly 0-byte ptxas spills, 0 atomics,
// CUDA Graph capture safe). Matches Rust `strassen::exec::kv_cache` / `adapter_cache` E4M3FN
// round-to-nearest-even codec bit-for-bit across F32 (0), BF16 (1), and FP16 (2).

#include "cuda_common.cuh"
#include "kernel_table.hpp"

using namespace strassen_kernels_detail;

namespace {

constexpr int kKvFp8Threads = 256;
constexpr int kKvFp8Warps = kKvFp8Threads / kWarpSize;
constexpr float kKvE4m3Max = 448.0f;
constexpr float kKvScaleFloor = 1e-30f;

__device__ __forceinline__ bool is_finite_f32(float v) {
    return (__float_as_uint(v) & 0x7F800000u) != 0x7F800000u;
}

__device__ __forceinline__ bool is_nan_f32(float v) {
    return (__float_as_uint(v) & 0x7FFFFFFFu) > 0x7F800000u;
}

__device__ __forceinline__ float decode_e4m3(uint8_t code) {
    const uint32_t abs_code = static_cast<uint32_t>(code) & 0x7Fu;
    const uint32_t field = abs_code >> 3u;
    const uint32_t mant = abs_code & 0x7u;
    float mag;
    if (abs_code == 0x7Fu) {
        mag = kKvE4m3Max;
    } else if (field == 0u) {
        mag = static_cast<float>(mant) * 0.001953125f;  // mant * 2^-9
    } else {
        mag = static_cast<float>(mant + 8u) * __uint_as_float((field + 117u) << 23u);
    }
    return (code & 0x80u) ? -mag : mag;
}

__device__ __forceinline__ uint8_t encode_e4m3_nearest(float val) {
    if (is_nan_f32(val)) {
        return 0u;
    }
    const uint32_t sign = (val < 0.0f) ? 0x80u : 0x00u;
    const float mag = fabsf(val);
    if (mag >= kKvE4m3Max) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    if (mag < 0.015625f) {
        const uint32_t c = static_cast<uint32_t>(rintf(mag * 512.0f));
        return static_cast<uint8_t>(sign | c);
    }
    const uint32_t bits = __float_as_uint(mag);
    const uint32_t lsb = (bits >> 20u) & 1u;
    const uint32_t rounded = (bits + (0x7FFFFu + lsb)) >> 20u;
    uint32_t code = rounded - 960u;
    if (code > 126u) {
        code = 126u;
    }
    return static_cast<uint8_t>(sign | code);
}

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, offset));
    }
    return val;
}

// 1 CTA per `(outer, head)` scale group (grid-strided when `num_groups > 65535`):
// Pass 1 computes exact finite `amax` in FP32 and writes `dst_scales[g]`;
// Pass 2 quantizes every element in group `g` with RNE OCP E4M3FN. Zero atomics, zero spills.
template <typename SrcT, bool kLayoutBhsd>
__global__ void __launch_bounds__(kKvFp8Threads) kv_quantize_fp8_e4m3_kernel(
    const SrcT* __restrict__ src,
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scales,
    int64_t outer_count,
    int64_t seq_len,
    int64_t heads,
    int64_t head_dim) {
    __shared__ float s_warp[kKvFp8Warps];
    __shared__ float s_inv_scale;

    const int tid = threadIdx.x;
    const int lane = tid & (kWarpSize - 1);
    const int warp = tid >> 5;

    const int64_t num_groups = outer_count * heads;
    const int64_t group_elems = seq_len * head_dim;
    [[maybe_unused]] const int64_t shd = seq_len * heads * head_dim;
    [[maybe_unused]] const int64_t hd = heads * head_dim;

    // Precompute non-BHSD stepping once per thread (zero 64-bit integer divisions inside the
    // Pass 1 / Pass 2 hot loops, eliminating ptxas register spills on sm_120a).
    [[maybe_unused]] int64_t s_step = 0;
    [[maybe_unused]] int64_t d_step = 0;
    [[maybe_unused]] int64_t s0 = 0;
    [[maybe_unused]] int64_t d0 = 0;
    if constexpr (!kLayoutBhsd) {
        s_step = kKvFp8Threads / head_dim;
        d_step = kKvFp8Threads - s_step * head_dim;
        s0 = tid / head_dim;
        d0 = tid - s0 * head_dim;
    }

    int64_t b = 0;
    int64_t h = 0;
    int64_t b_step = 0;
    int64_t h_step = 0;
    if constexpr (!kLayoutBhsd) {
        const int64_t g0 = static_cast<int64_t>(blockIdx.x);
        const int64_t gs = static_cast<int64_t>(gridDim.x);
        b = g0 / heads;
        h = g0 - b * heads;
        b_step = gs / heads;
        h_step = gs - b_step * heads;
    }

    for (int64_t g = static_cast<int64_t>(blockIdx.x);
         g < num_groups;
         g += static_cast<int64_t>(gridDim.x)) {
        int64_t group_base;
        if constexpr (kLayoutBhsd) {
            group_base = g * group_elems;
        } else {
            group_base = b * shd + h * head_dim;
        }

        float local_max = 0.0f;
        if constexpr (kLayoutBhsd) {
            for (int64_t e = tid; e < group_elems; e += kKvFp8Threads) {
                const float v = load_f32<SrcT>(src[group_base + e]);
                if (is_finite_f32(v)) {
                    local_max = fmaxf(local_max, fabsf(v));
                }
            }
        } else {
            int64_t s = s0;
            int64_t d = d0;
            while (s < seq_len) {
                const float v = load_f32<SrcT>(src[group_base + s * hd + d]);
                if (is_finite_f32(v)) {
                    local_max = fmaxf(local_max, fabsf(v));
                }
                s += s_step;
                d += d_step;
                if (d >= head_dim) {
                    d -= head_dim;
                    ++s;
                }
            }
        }

        const float wmax = warp_reduce_max(local_max);
        if (lane == 0) {
            s_warp[warp] = wmax;
        }
        __syncthreads();

        if (warp == 0) {
            float bmax = (lane < kKvFp8Warps) ? s_warp[lane] : 0.0f;
            bmax = warp_reduce_max(bmax);
            if (lane == 0) {
                const float scale = (bmax == 0.0f || !is_finite_f32(bmax))
                    ? 1.0f
                    : fmaxf(bmax / kKvE4m3Max, kKvScaleFloor);
                dst_scales[g] = scale;
                s_inv_scale = 1.0f / scale;
            }
        }
        __syncthreads();

        const float inv_scale = s_inv_scale;
        if constexpr (kLayoutBhsd) {
            for (int64_t e = tid; e < group_elems; e += kKvFp8Threads) {
                const int64_t idx = group_base + e;
                const float v = load_f32<SrcT>(src[idx]);
                dst_fp8[idx] = encode_e4m3_nearest(v * inv_scale);
            }
        } else {
            int64_t s = s0;
            int64_t d = d0;
            while (s < seq_len) {
                const int64_t idx = group_base + s * hd + d;
                const float v = load_f32<SrcT>(src[idx]);
                dst_fp8[idx] = encode_e4m3_nearest(v * inv_scale);
                s += s_step;
                d += d_step;
                if (d >= head_dim) {
                    d -= head_dim;
                    ++s;
                }
            }
            b += b_step;
            h += h_step;
            if (h >= heads) {
                h -= heads;
                ++b;
            }
        }
        __syncthreads();
    }
}

template <typename DstT, bool kLayoutBhsd>
__global__ void __launch_bounds__(kKvFp8Threads) kv_dequantize_fp8_e4m3_kernel(
    const uint8_t* __restrict__ src_fp8,
    const float* __restrict__ src_scales,
    DstT* __restrict__ dst,
    int64_t outer_count,
    int64_t seq_len,
    int64_t heads,
    int64_t head_dim) {
    const int64_t shd = seq_len * heads * head_dim;
    [[maybe_unused]] const int64_t group_elems = seq_len * head_dim;
    const int64_t total = outer_count * shd;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kKvFp8Threads;
    const bool single_scale = (outer_count == 1 && heads == 1);

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * kKvFp8Threads + threadIdx.x;
         idx < total;
         idx += stride) {
        int64_t g;
        if (single_scale) {
            g = 0;
        } else if constexpr (kLayoutBhsd) {
            g = idx / group_elems;
        } else {
            const int64_t b = idx / shd;
            const int64_t rem = idx - b * shd;
            const int64_t h = (rem / head_dim) % heads;
            g = b * heads + h;
        }
        const float val = decode_e4m3(src_fp8[idx]) * src_scales[g];
        dst[idx] = store_f32<DstT>(val);
    }
}

template <typename SrcT>
cudaError_t launch_kv_quantize_typed(
    const void* src,
    uint8_t* dst_fp8,
    float* dst_scales,
    int64_t outer_count,
    int64_t seq_len,
    int64_t heads,
    int64_t head_dim,
    bool layout_bhsd,
    cudaStream_t stream) {
    const int64_t num_groups = outer_count * heads;
    const unsigned int grid =
        static_cast<unsigned int>(num_groups < 65535 ? num_groups : 65535);
    if (layout_bhsd) {
        kv_quantize_fp8_e4m3_kernel<SrcT, true><<<grid, kKvFp8Threads, 0, stream>>>(
            static_cast<const SrcT*>(src),
            dst_fp8,
            dst_scales,
            outer_count,
            seq_len,
            heads,
            head_dim);
    } else {
        kv_quantize_fp8_e4m3_kernel<SrcT, false><<<grid, kKvFp8Threads, 0, stream>>>(
            static_cast<const SrcT*>(src),
            dst_fp8,
            dst_scales,
            outer_count,
            seq_len,
            heads,
            head_dim);
    }
    return cudaGetLastError();
}

template <typename DstT>
cudaError_t launch_kv_dequantize_typed(
    const uint8_t* src_fp8,
    const float* src_scales,
    void* dst,
    int64_t outer_count,
    int64_t seq_len,
    int64_t heads,
    int64_t head_dim,
    bool layout_bhsd,
    cudaStream_t stream) {
    const int64_t total = outer_count * seq_len * heads * head_dim;
    const int64_t blocks_64 = (total + kKvFp8Threads - 1) / kKvFp8Threads;
    const unsigned int grid =
        static_cast<unsigned int>(blocks_64 < 65535 ? blocks_64 : 65535);
    if (layout_bhsd) {
        kv_dequantize_fp8_e4m3_kernel<DstT, true><<<grid, kKvFp8Threads, 0, stream>>>(
            src_fp8,
            src_scales,
            static_cast<DstT*>(dst),
            outer_count,
            seq_len,
            heads,
            head_dim);
    } else {
        kv_dequantize_fp8_e4m3_kernel<DstT, false><<<grid, kKvFp8Threads, 0, stream>>>(
            src_fp8,
            src_scales,
            static_cast<DstT*>(dst),
            outer_count,
            seq_len,
            heads,
            head_dim);
    }
    return cudaGetLastError();
}

}  // namespace

extern "C" {

STRASSEN_EXPORT int kv_quantize_fp8_e4m3(
    const void* src,
    uint8_t* dst_fp8,
    float* dst_scales,
    int32_t src_dtype,
    int64_t outer_count,
    int64_t seq_len,
    int64_t heads,
    int64_t head_dim,
    int32_t layout_bhsd,
    cudaStream_t stream) {
    if (src_dtype < 0 || src_dtype > 2 || outer_count < 0 || seq_len < 0 ||
        heads <= 0 || head_dim <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = outer_count * seq_len * heads * head_dim;
    if (total == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (src == nullptr || dst_fp8 == nullptr || dst_scales == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const bool bhsd = (layout_bhsd != 0);
    cudaError_t err;
    switch (src_dtype) {
        case 0:
            err = launch_kv_quantize_typed<float>(
                src, dst_fp8, dst_scales, outer_count, seq_len, heads, head_dim, bhsd, stream);
            break;
        case 1:
            err = launch_kv_quantize_typed<__nv_bfloat16>(
                src, dst_fp8, dst_scales, outer_count, seq_len, heads, head_dim, bhsd, stream);
            break;
        case 2:
            err = launch_kv_quantize_typed<__half>(
                src, dst_fp8, dst_scales, outer_count, seq_len, heads, head_dim, bhsd, stream);
            break;
        default:
            return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(err);
}

STRASSEN_EXPORT int kv_dequantize_fp8_e4m3(
    const uint8_t* src_fp8,
    const float* src_scales,
    void* dst,
    int32_t dst_dtype,
    int64_t outer_count,
    int64_t seq_len,
    int64_t heads,
    int64_t head_dim,
    int32_t layout_bhsd,
    cudaStream_t stream) {
    if (dst_dtype < 0 || dst_dtype > 2 || outer_count < 0 || seq_len < 0 ||
        heads <= 0 || head_dim <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = outer_count * seq_len * heads * head_dim;
    if (total == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (src_fp8 == nullptr || src_scales == nullptr || dst == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const bool bhsd = (layout_bhsd != 0);
    cudaError_t err;
    switch (dst_dtype) {
        case 0:
            err = launch_kv_dequantize_typed<float>(
                src_fp8, src_scales, dst, outer_count, seq_len, heads, head_dim, bhsd, stream);
            break;
        case 1:
            err = launch_kv_dequantize_typed<__nv_bfloat16>(
                src_fp8, src_scales, dst, outer_count, seq_len, heads, head_dim, bhsd, stream);
            break;
        case 2:
            err = launch_kv_dequantize_typed<__half>(
                src_fp8, src_scales, dst, outer_count, seq_len, heads, head_dim, bhsd, stream);
            break;
        default:
            return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(err);
}

}  // extern "C"
