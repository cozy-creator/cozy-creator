// SPDX-License-Identifier: Apache-2.0
// Single-pass gated residual + RMSNorm + AdaLN + optional rowwise FP8 / Hadamard-256 INT8
// quantization (`cr-370`, `cr-389` / `GQ-2`).
// Compiled with CUDA C++20 without `--use_fast_math` (exact IEEE-754).

#include "block_quant_common.cuh"
#include "kernel_table.hpp"
#include "../ptx/wgmma_sm90.hpp"

#include <climits>

using namespace block_quant_detail;

namespace {

// ============================================================================
// Kernel 2 (`cr-370`): Fused Residual + RMSNorm + AdaLN (+ Optional FP8 Quant)
// ============================================================================

[[nodiscard]] __device__ __forceinline__ float eval_gate(float raw, int gate_mode) noexcept {
    return (gate_mode == 1) ? tanhf(raw) : raw;
}

// Tier 1: Multi-row warp kernel (4 warps = 4 rows/CTA, zero __syncthreads()) for small aligned
// `cols <= 256` (`cols % 8 == 0`, 16-byte aligned).
template <bool kEmitFp8>
__global__ void __launch_bounds__(128, 4) residual_rms_norm_adaln_warp_kernel(
    __nv_bfloat16* updated_res_out,
    __nv_bfloat16* bf16_out,
    uint8_t* __restrict__ fp8_out,
    float* __restrict__ row_scales_out,
    const __nv_bfloat16* residual,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ shift,
    const __nv_bfloat16* __restrict__ scale,
    int64_t rows,
    int cols,
    int64_t rows_per_gate,
    int64_t rows_per_mod,
    int gate_mode,
    int zero_center,
    float eps) {
    constexpr int kWarps = 4;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarps + warp;
    if (row >= rows) {
        return;
    }

    const int vec_cols = cols >> 3;  // <= 32
    const int64_t row_off = row * static_cast<int64_t>(cols);
    const int64_t g_row = rows_per_gate > 0 ? (row / rows_per_gate) : 0;
    const int64_t m_row = rows_per_mod > 0 ? (row / rows_per_mod) : 0;

    const __nv_bfloat16* r_row = residual + row_off;
    const __nv_bfloat16* x_row = x + row_off;
    __nv_bfloat16* upd_row = updated_res_out != nullptr ? (updated_res_out + row_off) : nullptr;
    __nv_bfloat16* out_row = bf16_out != nullptr ? (bf16_out + row_off) : nullptr;
    const __nv_bfloat16* g_ptr = gate != nullptr ? (gate + g_row * static_cast<int64_t>(cols)) : nullptr;
    const __nv_bfloat16* sh_ptr = shift != nullptr ? (shift + m_row * static_cast<int64_t>(cols)) : nullptr;
    const __nv_bfloat16* sc_ptr = scale != nullptr ? (scale + m_row * static_cast<int64_t>(cols)) : nullptr;

    uint4 u_packed = make_uint4(0u, 0u, 0u, 0u);
    float sum_sq = 0.0f;

    if (lane < vec_cols) {
        const int c0 = lane * 8;
        float rv[8], xv[8], gv[8], uv[8];
        unpack_bf16x8_u4(load_bf16x8_u4(r_row + c0), rv);
        unpack_bf16x8_u4(load_bf16x8_u4(x_row + c0), xv);
        if (g_ptr != nullptr) {
            unpack_bf16x8_u4(load_bf16x8_u4(g_ptr + c0), gv);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uv[j] = fmaf(eval_gate(gv[j], gate_mode), xv[j], rv[j]);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uv[j] = rv[j] + xv[j];
            }
        }
        u_packed = pack_bf16x8_u4(uv);
        if (upd_row != nullptr) {
            store_bf16x8_u4(upd_row + c0, u_packed);
        }
        // Accumulate sum_sq from BF16-rounded updated residual for exact unfused parity.
        unpack_bf16x8_u4(u_packed, uv);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            sum_sq = fmaf(uv[j], uv[j], sum_sq);
        }
    }

    sum_sq = warp_reduce_sum(sum_sq);
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(cols) + eps);

    float amax = 0.0f;
    uint4 y_packed = make_uint4(0u, 0u, 0u, 0u);
    if (lane < vec_cols) {
        const int c0 = lane * 8;
        float uv[8], wv[8], scv[8], shv[8], yv[8];
        unpack_bf16x8_u4(u_packed, uv);
        if (weight != nullptr) {
            unpack_bf16x8_u4(load_bf16x8_u4(weight + c0), wv);
        }
        if (sc_ptr != nullptr) {
            unpack_bf16x8_u4(load_bf16x8_u4(sc_ptr + c0), scv);
        }
        if (sh_ptr != nullptr) {
            unpack_bf16x8_u4(load_bf16x8_u4(sh_ptr + c0), shv);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float w = (weight != nullptr) ? (zero_center != 0 ? (1.0f + wv[j]) : wv[j]) : 1.0f;
            const float norm = uv[j] * inv_rms * w;
            const float sc = (sc_ptr != nullptr) ? (1.0f + scv[j]) : 1.0f;
            const float sh = (sh_ptr != nullptr) ? shv[j] : 0.0f;
            yv[j] = fmaf(norm, sc, sh);
        }
        y_packed = pack_bf16x8_u4(yv);
        if (out_row != nullptr) {
            store_bf16x8_u4(out_row + c0, y_packed);
        }
        if constexpr (kEmitFp8) {
            unpack_bf16x8_u4(y_packed, yv);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                amax = fmaxf(amax, fabsf(yv[j]));
            }
        }
    }

    if constexpr (kEmitFp8) {
        amax = warp_reduce_max(amax);
        const float row_scale = fmaxf(amax / kFp8E4m3Max, kFp8MinScale);
        const float inv_scale = (amax > 0.0f) ? (kFp8E4m3Max / amax) : 0.0f;
        if (lane == 0) {
            row_scales_out[row] = row_scale;
        }
        if (lane < vec_cols) {
            float yv[8];
            unpack_bf16x8_u4(y_packed, yv);
            *reinterpret_cast<uint2*>(fp8_out + row_off + lane * 8) =
                float8_to_fp8_e4m3fn_x8(yv, inv_scale);
        }
    }
}

// Tier 2: Single-pass vectorized block kernel (256 threads/row, 128-bit uint4 loads/stores).
// Keeps BF16-packed `uint4 u_buf[kMaxVec]` in registers (8 regs for cols<=4096, 16 regs for cols<=8192)
// so HBM is read ONCE with zero register spills!
template <int kMaxVec, bool kEmitFp8>
__global__ void __launch_bounds__(256, 2) residual_rms_norm_adaln_block_kernel(
    __nv_bfloat16* updated_res_out,
    __nv_bfloat16* bf16_out,
    uint8_t* __restrict__ fp8_out,
    float* __restrict__ row_scales_out,
    const __nv_bfloat16* residual,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ shift,
    const __nv_bfloat16* __restrict__ scale,
    int64_t rows,
    int cols,
    int64_t rows_per_gate,
    int64_t rows_per_mod,
    int gate_mode,
    int zero_center,
    float eps) {
    constexpr int kThreads = 256;
    constexpr int kWarps = kThreads / kWarpSize;
    __shared__ float smem[kWarps];

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int vec_cols = cols >> 3;
    const int64_t row_off = row * static_cast<int64_t>(cols);
    const int64_t g_row = rows_per_gate > 0 ? (row / rows_per_gate) : 0;
    const int64_t m_row = rows_per_mod > 0 ? (row / rows_per_mod) : 0;

    const __nv_bfloat16* r_row = residual + row_off;
    const __nv_bfloat16* x_row = x + row_off;
    __nv_bfloat16* upd_row = updated_res_out != nullptr ? (updated_res_out + row_off) : nullptr;
    __nv_bfloat16* out_row = bf16_out != nullptr ? (bf16_out + row_off) : nullptr;
    const __nv_bfloat16* g_ptr = gate != nullptr ? (gate + g_row * static_cast<int64_t>(cols)) : nullptr;
    const __nv_bfloat16* sh_ptr = shift != nullptr ? (shift + m_row * static_cast<int64_t>(cols)) : nullptr;
    const __nv_bfloat16* sc_ptr = scale != nullptr ? (scale + m_row * static_cast<int64_t>(cols)) : nullptr;

    uint4 buf[kMaxVec];
    float sum_sq = 0.0f;

#pragma unroll
    for (int i = 0; i < kMaxVec; ++i) {
        const int vc = tid + i * kThreads;
        if (vc < vec_cols) {
            const int c0 = vc * 8;
            float rv[8], xv[8], gv[8], uv[8];
            unpack_bf16x8_u4(load_bf16x8_u4(r_row + c0), rv);
            unpack_bf16x8_u4(load_bf16x8_u4(x_row + c0), xv);
            if (g_ptr != nullptr) {
                unpack_bf16x8_u4(load_bf16x8_u4(g_ptr + c0), gv);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uv[j] = fmaf(eval_gate(gv[j], gate_mode), xv[j], rv[j]);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uv[j] = rv[j] + xv[j];
                }
            }
            const uint4 packed = pack_bf16x8_u4(uv);
            buf[i] = packed;
            if (upd_row != nullptr) {
                store_bf16x8_u4(upd_row + c0, packed);
            }
            unpack_bf16x8_u4(packed, uv);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                sum_sq = fmaf(uv[j], uv[j], sum_sq);
            }
        }
    }

    const float total_sq = block_reduce_sum<kWarps>(sum_sq, smem);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(cols) + eps);

    float amax = 0.0f;

#pragma unroll
    for (int i = 0; i < kMaxVec; ++i) {
        const int vc = tid + i * kThreads;
        if (vc < vec_cols) {
            const int c0 = vc * 8;
            float uv[8], wv[8], scv[8], shv[8], yv[8];
            unpack_bf16x8_u4(buf[i], uv);
            if (weight != nullptr) {
                unpack_bf16x8_u4(load_bf16x8_u4(weight + c0), wv);
            }
            if (sc_ptr != nullptr) {
                unpack_bf16x8_u4(load_bf16x8_u4(sc_ptr + c0), scv);
            }
            if (sh_ptr != nullptr) {
                unpack_bf16x8_u4(load_bf16x8_u4(sh_ptr + c0), shv);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float w =
                    (weight != nullptr) ? (zero_center != 0 ? (1.0f + wv[j]) : wv[j]) : 1.0f;
                const float norm = uv[j] * inv_rms * w;
                const float sc = (sc_ptr != nullptr) ? (1.0f + scv[j]) : 1.0f;
                const float sh = (sh_ptr != nullptr) ? shv[j] : 0.0f;
                yv[j] = fmaf(norm, sc, sh);
            }
            const uint4 y_packed = pack_bf16x8_u4(yv);
            if (out_row != nullptr) {
                store_bf16x8_u4(out_row + c0, y_packed);
            }
            if constexpr (kEmitFp8) {
                buf[i] = y_packed;
                unpack_bf16x8_u4(y_packed, yv);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    amax = fmaxf(amax, fabsf(yv[j]));
                }
            }
        }
    }

    if constexpr (kEmitFp8) {
        const float row_amax = block_reduce_max<kWarps>(amax, smem);
        const float row_scale = fmaxf(row_amax / kFp8E4m3Max, kFp8MinScale);
        const float inv_scale = (row_amax > 0.0f) ? (kFp8E4m3Max / row_amax) : 0.0f;
        if (tid == 0) {
            row_scales_out[row] = row_scale;
        }
#pragma unroll
        for (int i = 0; i < kMaxVec; ++i) {
            const int vc = tid + i * kThreads;
            if (vc < vec_cols) {
                float yv[8];
                unpack_bf16x8_u4(buf[i], yv);
                *reinterpret_cast<uint2*>(fp8_out + row_off + vc * 8) =
                    float8_to_fp8_e4m3fn_x8(yv, inv_scale);
            }
        }
    }
}

[[nodiscard]] __device__ __forceinline__ float read_updated_res_scalar(
    const __nv_bfloat16* upd_row,
    const __nv_bfloat16* r_row,
    const __nv_bfloat16* x_row,
    const __nv_bfloat16* g_ptr,
    int c,
    int gate_mode) noexcept {
    if (upd_row != nullptr) {
        return bf16_to_f32(upd_row[c]);
    }
    const float rv = bf16_to_f32(r_row[c]);
    const float xv = bf16_to_f32(x_row[c]);
    const float gv = g_ptr != nullptr ? eval_gate(bf16_to_f32(g_ptr[c]), gate_mode) : 1.0f;
    return bf16_to_f32(f32_to_bf16(fmaf(gv, xv, rv)));
}

[[nodiscard]] __device__ __forceinline__ __nv_bfloat16 eval_adaln_rmsnorm_scalar(
    const __nv_bfloat16* upd_row,
    const __nv_bfloat16* r_row,
    const __nv_bfloat16* x_row,
    const __nv_bfloat16* g_ptr,
    const __nv_bfloat16* weight,
    const __nv_bfloat16* sc_ptr,
    const __nv_bfloat16* sh_ptr,
    int c,
    int gate_mode,
    int zero_center,
    float inv_rms) noexcept {
    const float u = read_updated_res_scalar(upd_row, r_row, x_row, g_ptr, c, gate_mode);
    const float w = (weight != nullptr)
        ? (zero_center != 0 ? (1.0f + bf16_to_f32(weight[c])) : bf16_to_f32(weight[c]))
        : 1.0f;
    const float norm = u * inv_rms * w;
    const float sc = (sc_ptr != nullptr) ? (1.0f + bf16_to_f32(sc_ptr[c])) : 1.0f;
    const float sh = (sh_ptr != nullptr) ? bf16_to_f32(sh_ptr[c]) : 0.0f;
    return f32_to_bf16(fmaf(norm, sc, sh));
}

// Tier 3: General scalar fallback kernel for arbitrary `cols` (ragged non-multiple-of-8, `cols > 8192`,
// or unaligned pointers). Preserves exact IEEE-754 math and 0 register spills.
template <bool kEmitFp8>
__global__ void __launch_bounds__(256, 2) residual_rms_norm_adaln_general_kernel(
    __nv_bfloat16* updated_res_out,
    __nv_bfloat16* bf16_out,
    uint8_t* __restrict__ fp8_out,
    float* __restrict__ row_scales_out,
    const __nv_bfloat16* residual,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ shift,
    const __nv_bfloat16* __restrict__ scale,
    int64_t rows,
    int cols,
    int64_t rows_per_gate,
    int64_t rows_per_mod,
    int gate_mode,
    int zero_center,
    float eps) {
    constexpr int kThreads = 256;
    constexpr int kWarps = kThreads / kWarpSize;
    __shared__ float smem[kWarps];

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int64_t row_off = row * static_cast<int64_t>(cols);
    const int64_t g_row = rows_per_gate > 0 ? (row / rows_per_gate) : 0;
    const int64_t m_row = rows_per_mod > 0 ? (row / rows_per_mod) : 0;

    const __nv_bfloat16* r_row = residual + row_off;
    const __nv_bfloat16* x_row = x + row_off;
    __nv_bfloat16* upd_row = updated_res_out != nullptr ? (updated_res_out + row_off) : nullptr;
    __nv_bfloat16* out_row = bf16_out != nullptr ? (bf16_out + row_off) : nullptr;
    const __nv_bfloat16* g_ptr = gate != nullptr ? (gate + g_row * static_cast<int64_t>(cols)) : nullptr;
    const __nv_bfloat16* sh_ptr = shift != nullptr ? (shift + m_row * static_cast<int64_t>(cols)) : nullptr;
    const __nv_bfloat16* sc_ptr = scale != nullptr ? (scale + m_row * static_cast<int64_t>(cols)) : nullptr;

    // Pass 1: update residual + accumulate exact FP32 sum of squares.
    float sum_sq = 0.0f;
    for (int c = tid; c < cols; c += kThreads) {
        const float rv = bf16_to_f32(r_row[c]);
        const float xv = bf16_to_f32(x_row[c]);
        const float gv = g_ptr != nullptr ? eval_gate(bf16_to_f32(g_ptr[c]), gate_mode) : 1.0f;
        const __nv_bfloat16 u_bf = f32_to_bf16(fmaf(gv, xv, rv));
        if (upd_row != nullptr) {
            upd_row[c] = u_bf;
        }
        const float u = bf16_to_f32(u_bf);
        sum_sq = fmaf(u, u, sum_sq);
    }
    const float inv_rms = rsqrtf(block_reduce_sum<kWarps>(sum_sq, smem) / static_cast<float>(cols) + eps);

    if constexpr (!kEmitFp8) {
        for (int c = tid; c < cols; c += kThreads) {
            out_row[c] = eval_adaln_rmsnorm_scalar(
                upd_row, r_row, x_row, g_ptr, weight, sc_ptr, sh_ptr, c, gate_mode, zero_center,
                inv_rms);
        }
    } else {
        float amax = 0.0f;
        for (int c = tid; c < cols; c += kThreads) {
            const __nv_bfloat16 y_bf = eval_adaln_rmsnorm_scalar(
                upd_row, r_row, x_row, g_ptr, weight, sc_ptr, sh_ptr, c, gate_mode, zero_center,
                inv_rms);
            if (out_row != nullptr) {
                out_row[c] = y_bf;
            }
            amax = fmaxf(amax, fabsf(bf16_to_f32(y_bf)));
        }
        const float row_amax = block_reduce_max<kWarps>(amax, smem);
        const float row_scale = fmaxf(row_amax / kFp8E4m3Max, kFp8MinScale);
        const float inv_scale = (row_amax > 0.0f) ? (kFp8E4m3Max / row_amax) : 0.0f;
        if (tid == 0) {
            row_scales_out[row] = row_scale;
        }
        for (int c = tid; c < cols; c += kThreads) {
            const float yv = (out_row != nullptr)
                ? bf16_to_f32(out_row[c])
                : bf16_to_f32(eval_adaln_rmsnorm_scalar(
                      upd_row, r_row, x_row, g_ptr, weight, sc_ptr, sh_ptr, c, gate_mode,
                      zero_center, inv_rms));
            fp8_out[row_off + c] = float_to_fp8_e4m3fn(yv * inv_scale);
        }
    }
}

[[nodiscard]] inline bool is_aligned_16(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

[[nodiscard]] inline bool is_aligned_8(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 7u) == 0u;
}

template <bool kEmitFp8>
int launch_fused_residual_rmsnorm_adaln(
    void* updated_res_out,
    void* bf16_out,
    void* fp8_out,
    float* row_scales_out,
    const void* residual,
    const void* x,
    const void* gate,
    const void* weight,
    const void* shift,
    const void* scale,
    int64_t rows,
    int cols,
    int64_t rows_per_gate,
    int64_t rows_per_mod,
    int gate_mode,
    int zero_center,
    float eps,
    cudaStream_t stream) {
    if (rows < 0 || cols < 0 || rows_per_gate < 0 || rows_per_mod < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (rows == 0 || cols == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (residual == nullptr || x == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if constexpr (!kEmitFp8) {
        if (bf16_out == nullptr) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
    } else {
        if (fp8_out == nullptr || row_scales_out == nullptr) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
    }
    if (gate_mode != 0 && gate_mode != 1) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const bool vec_ok =
        ((cols & 7) == 0) &&
        is_aligned_16(residual) &&
        is_aligned_16(x) &&
        is_aligned_16(updated_res_out) &&
        is_aligned_16(bf16_out) &&
        is_aligned_16(gate) &&
        is_aligned_16(weight) &&
        is_aligned_16(shift) &&
        is_aligned_16(scale) &&
        (!kEmitFp8 || is_aligned_8(fp8_out));

    auto* upd_bf = static_cast<__nv_bfloat16*>(updated_res_out);
    auto* out_bf = static_cast<__nv_bfloat16*>(bf16_out);
    auto* out_fp8 = static_cast<uint8_t*>(fp8_out);
    const auto* res_bf = static_cast<const __nv_bfloat16*>(residual);
    const auto* x_bf = static_cast<const __nv_bfloat16*>(x);
    const auto* g_bf = static_cast<const __nv_bfloat16*>(gate);
    const auto* w_bf = static_cast<const __nv_bfloat16*>(weight);
    const auto* sh_bf = static_cast<const __nv_bfloat16*>(shift);
    const auto* sc_bf = static_cast<const __nv_bfloat16*>(scale);

    if (vec_ok && cols <= 256) {
        constexpr int kWarps = 4;
        const unsigned int blocks = static_cast<unsigned int>((rows + kWarps - 1) / kWarps);
        residual_rms_norm_adaln_warp_kernel<kEmitFp8><<<blocks, kWarps * 32, 0, stream>>>(
            upd_bf, out_bf, out_fp8, row_scales_out, res_bf, x_bf, g_bf, w_bf, sh_bf, sc_bf,
            rows, cols, rows_per_gate, rows_per_mod, gate_mode, zero_center, eps);
    } else if (vec_ok && cols <= 4096) {
        residual_rms_norm_adaln_block_kernel<2, kEmitFp8>
            <<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
                upd_bf, out_bf, out_fp8, row_scales_out, res_bf, x_bf, g_bf, w_bf, sh_bf, sc_bf,
                rows, cols, rows_per_gate, rows_per_mod, gate_mode, zero_center, eps);
    } else if (vec_ok && cols <= 8192) {
        residual_rms_norm_adaln_block_kernel<4, kEmitFp8>
            <<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
                upd_bf, out_bf, out_fp8, row_scales_out, res_bf, x_bf, g_bf, w_bf, sh_bf, sc_bf,
                rows, cols, rows_per_gate, rows_per_mod, gate_mode, zero_center, eps);
    } else {
        residual_rms_norm_adaln_general_kernel<kEmitFp8>
            <<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
                upd_bf, out_bf, out_fp8, row_scales_out, res_bf, x_bf, g_bf, w_bf, sh_bf, sc_bf,
                rows, cols, rows_per_gate, rows_per_mod, gate_mode, zero_center, eps);
    }
    return static_cast<int>(cudaGetLastError());
}

// ============================================================================
// Kernel 3 (`cr-389` / `GQ-2`): Fused [Residual +] RMSNorm + AdaLN + Hadamard-256 INT8 Quant
// ============================================================================
// Exact regular Hadamard-256 (`H4 x H4 x H4 x H4 / 16`) + per-row INT8 quantization matching
// `quantize_activations.cu` (`quantize_int8_hadamard` / `int8-mma-sync` / `int8-tma` layout).
// Register layout: 1 warp = 1024-element tile (4 groups of 256, 8 lanes/group, 32 values/lane),
// single HBM pass for all `cols <= 8192` (`tiles <= 8`, <= 256 threads/CTA, 0B register spills).

constexpr int kH256Tile = 1024;
constexpr int kH256LaneValues = 32;
constexpr unsigned kH256FullMask = 0xffffffffu;
constexpr float kInt8ConvRotMinScale = 1e-12f;

[[nodiscard]] __device__ __forceinline__ int h256_run_offset(int q, int j) noexcept {
    return ((q & 1) << 3) | ((j & 1) << 4) | ((q & 2) << 4) | ((j >> 1) << 6) | ((q & 4) << 5);
}

[[nodiscard]] __device__ __forceinline__ int h256_run_start(int tile, int j) noexcept {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    return (tile * 4 + (lane >> 3)) * 256 + h256_run_offset(lane & 7, j);
}

template <int B0, int B1>
__device__ __forceinline__ void h256_stage_registers(float (&v)[kH256LaneValues]) noexcept {
#pragma unroll
    for (int r = 0; r < kH256LaneValues; ++r) {
        if ((r & (B0 | B1)) == 0) {
            const float a = v[r];
            const float b = v[r | B0];
            const float c = v[r | B1];
            const float d = v[r | B0 | B1];
            const float s = (a + b) + (c + d);
            v[r] = s - 2.0f * d;
            v[r | B0] = s - 2.0f * c;
            v[r | B1] = s - 2.0f * b;
            v[r | B0 | B1] = s - 2.0f * a;
        }
    }
}

template <int RB, int X>
__device__ __forceinline__ void h256_stage_split(float (&v)[kH256LaneValues]) noexcept {
#pragma unroll
    for (int r = 0; r < kH256LaneValues; ++r) {
        if ((r & RB) == 0) {
            const float a = v[r];
            const float b = v[r | RB];
            const float ap = __shfl_xor_sync(kH256FullMask, a, X);
            const float bp = __shfl_xor_sync(kH256FullMask, b, X);
            const float s = (a + b) + (ap + bp);
            v[r] = s - 2.0f * bp;
            v[r | RB] = s - 2.0f * ap;
        }
    }
}

__device__ __forceinline__ void h256_rotate_values(
    float (&v)[kH256LaneValues],
    float& amax) noexcept {
    h256_stage_registers<1, 2>(v);
    h256_stage_split<4, 1>(v);
    h256_stage_split<8, 2>(v);
    h256_stage_split<16, 4>(v);
#pragma unroll
    for (int r = 0; r < kH256LaneValues; ++r) {
        v[r] *= 0.0625f;
        amax = fmaxf(amax, fabsf(v[r]));
    }
}

[[nodiscard]] __device__ __forceinline__ uint32_t h256_pack4_i8(
    float v0,
    float v1,
    float v2,
    float v3,
    float inv_scale) noexcept {
    const int q0 = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, v0 * inv_scale)));
    const int q1 = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, v1 * inv_scale)));
    const int q2 = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, v2 * inv_scale)));
    const int q3 = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, v3 * inv_scale)));
    return __byte_perm(__byte_perm(q0, q1, 0x0040), __byte_perm(q2, q3, 0x0040), 0x5410);
}

__device__ __forceinline__ void h256_store_tile(
    int8_t* row_out,
    int tile,
    int cols,
    const float (&v)[kH256LaneValues],
    float inv_scale) noexcept {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int at = h256_run_start(tile, j);
        if (at < cols) {
            const uint32_t w0 = h256_pack4_i8(
                v[8 * j + 0], v[8 * j + 1], v[8 * j + 2], v[8 * j + 3], inv_scale);
            const uint32_t w1 = h256_pack4_i8(
                v[8 * j + 4], v[8 * j + 5], v[8 * j + 6], v[8 * j + 7], inv_scale);
            *reinterpret_cast<uint2*>(row_out + at) = make_uint2(w0, w1);
        }
    }
}

[[nodiscard]] __device__ __forceinline__ uint32_t eval_res_pair_bf16(
    uint32_t xw,
    uint32_t rw,
    uint32_t gw,
    bool has_gate,
    int gate_mode,
    float& out0,
    float& out1) noexcept {
    float x0, x1, r0, r1;
    unpack_bf16x2_u32(xw, x0, x1);
    unpack_bf16x2_u32(rw, r0, r1);
    float u0, u1;
    if (has_gate) {
        float g0, g1;
        unpack_bf16x2_u32(gw, g0, g1);
        u0 = fmaf(eval_gate(g0, gate_mode), x0, r0);
        u1 = fmaf(eval_gate(g1, gate_mode), x1, r1);
    } else {
        u0 = r0 + x0;
        u1 = r1 + x1;
    }
    const uint32_t packed = pack_bf16x2_rn(u0, u1);
    unpack_bf16x2_u32(packed, out0, out1);
    return packed;
}

[[nodiscard]] __device__ __forceinline__ uint32_t eval_norm_adaln_pair_bf16(
    float& v0,
    float& v1,
    uint32_t ww,
    uint32_t scw,
    uint32_t shw,
    bool has_w,
    bool has_sc,
    bool has_sh,
    int zero_center,
    float inv_rms) noexcept {
    float w0 = 1.0f, w1 = 1.0f;
    if (has_w) {
        unpack_bf16x2_u32(ww, w0, w1);
        if (zero_center != 0) {
            w0 += 1.0f;
            w1 += 1.0f;
        }
    }
    float sc0 = 1.0f, sc1 = 1.0f;
    if (has_sc) {
        unpack_bf16x2_u32(scw, sc0, sc1);
        sc0 += 1.0f;
        sc1 += 1.0f;
    }
    float sh0 = 0.0f, sh1 = 0.0f;
    if (has_sh) {
        unpack_bf16x2_u32(shw, sh0, sh1);
    }
    const float y0 = fmaf(v0 * inv_rms * w0, sc0, sh0);
    const float y1 = fmaf(v1 * inv_rms * w1, sc1, sh1);
    const uint32_t packed = pack_bf16x2_rn(y0, y1);
    unpack_bf16x2_u32(packed, v0, v1);
    return packed;
}

__device__ __forceinline__ void load_h256_plain_tile_bf16(
    float (&v)[kH256LaneValues],
    const __nv_bfloat16* src_row,
    int tile,
    int cols,
    bool live) noexcept {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int at = h256_run_start(tile, j);
        if (live && at < cols) {
            const uint4 raw = load_bf16x8_u4(src_row + at);
            unpack_bf16x2_u32(raw.x, v[8 * j + 0], v[8 * j + 1]);
            unpack_bf16x2_u32(raw.y, v[8 * j + 2], v[8 * j + 3]);
            unpack_bf16x2_u32(raw.z, v[8 * j + 4], v[8 * j + 5]);
            unpack_bf16x2_u32(raw.w, v[8 * j + 6], v[8 * j + 7]);
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                v[8 * j + k] = 0.0f;
            }
        }
    }
}

template <bool kWriteUpd>
__device__ __forceinline__ void load_h256_res_tile_bf16(
    float (&v)[kH256LaneValues],
    __nv_bfloat16* upd_row,
    const __nv_bfloat16* r_row,
    const __nv_bfloat16* x_row,
    const __nv_bfloat16* g_ptr,
    int tile,
    int cols,
    bool live,
    int gate_mode) noexcept {
    const bool has_gate = (g_ptr != nullptr);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int at = h256_run_start(tile, j);
        if (live && at < cols) {
            const uint4 rx = load_bf16x8_u4(x_row + at);
            const uint4 rr = load_bf16x8_u4(r_row + at);
            const uint4 rg = has_gate ? load_bf16x8_u4(g_ptr + at) : make_uint4(0u, 0u, 0u, 0u);
            uint4 packed;
            packed.x = eval_res_pair_bf16(
                rx.x, rr.x, rg.x, has_gate, gate_mode, v[8 * j + 0], v[8 * j + 1]);
            packed.y = eval_res_pair_bf16(
                rx.y, rr.y, rg.y, has_gate, gate_mode, v[8 * j + 2], v[8 * j + 3]);
            packed.z = eval_res_pair_bf16(
                rx.z, rr.z, rg.z, has_gate, gate_mode, v[8 * j + 4], v[8 * j + 5]);
            packed.w = eval_res_pair_bf16(
                rx.w, rr.w, rg.w, has_gate, gate_mode, v[8 * j + 6], v[8 * j + 7]);
            if constexpr (kWriteUpd) {
                if (upd_row != nullptr) {
                    store_bf16x8_u4(upd_row + at, packed);
                }
            }
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                v[8 * j + k] = 0.0f;
            }
        }
    }
}

template <bool kWriteBf16>
__device__ __forceinline__ void apply_h256_tile_norm_adaln(
    float (&v)[kH256LaneValues],
    __nv_bfloat16* bf16_row,
    const __nv_bfloat16* weight,
    const __nv_bfloat16* sc_ptr,
    const __nv_bfloat16* sh_ptr,
    int tile,
    int cols,
    bool live,
    int zero_center,
    float inv_rms) noexcept {
    const bool has_w = (weight != nullptr);
    const bool has_sc = (sc_ptr != nullptr);
    const bool has_sh = (sh_ptr != nullptr);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int at = h256_run_start(tile, j);
        if (live && at < cols) {
            const uint4 rw = has_w ? load_bf16x8_u4(weight + at) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 rsc = has_sc ? load_bf16x8_u4(sc_ptr + at) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 rsh = has_sh ? load_bf16x8_u4(sh_ptr + at) : make_uint4(0u, 0u, 0u, 0u);
            uint4 packed;
            packed.x = eval_norm_adaln_pair_bf16(
                v[8 * j + 0], v[8 * j + 1], rw.x, rsc.x, rsh.x, has_w, has_sc, has_sh,
                zero_center, inv_rms);
            packed.y = eval_norm_adaln_pair_bf16(
                v[8 * j + 2], v[8 * j + 3], rw.y, rsc.y, rsh.y, has_w, has_sc, has_sh,
                zero_center, inv_rms);
            packed.z = eval_norm_adaln_pair_bf16(
                v[8 * j + 4], v[8 * j + 5], rw.z, rsc.z, rsh.z, has_w, has_sc, has_sh,
                zero_center, inv_rms);
            packed.w = eval_norm_adaln_pair_bf16(
                v[8 * j + 6], v[8 * j + 7], rw.w, rsc.w, rsh.w, has_w, has_sc, has_sh,
                zero_center, inv_rms);
            if constexpr (kWriteBf16) {
                if (bf16_row != nullptr) {
                    store_bf16x8_u4(bf16_row + at, packed);
                }
            }
        }
    }
}

// Single-pass Hadamard-256 INT8 kernel for `cols <= 8192` (`tiles <= 8`, <= 256 threads/CTA).
// Holds the entire row in registers across residual -> RMSNorm -> AdaLN -> Hadamard-256 -> INT8.
template <bool kHasResidual>
__global__ void __launch_bounds__(256, 1) residual_rms_norm_adaln_quantize_int8_kernel(
    __nv_bfloat16* updated_res_out,
    int8_t* __restrict__ int8_out,
    float* __restrict__ row_scales_out,
    __nv_bfloat16* bf16_out,
    const __nv_bfloat16* residual,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ shift,
    const __nv_bfloat16* __restrict__ scale,
    int64_t rows,
    int cols,
    int64_t rows_per_gate,
    int64_t rows_per_mod,
    int gate_mode,
    int zero_center,
    float eps) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    strassen::ptx::griddepcontrol_launch_dependents();
#endif
    __shared__ float s_sum[32];
    __shared__ float s_amax[32];

    const int tiles = static_cast<int>(blockDim.x) >> 5;
    const int tile = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    const bool live = (row < rows);
    const int64_t safe_row = live ? row : 0;

    const int64_t row_off = safe_row * static_cast<int64_t>(cols);
    const int64_t m_row = rows_per_mod > 0 ? (safe_row / rows_per_mod) : 0;

    const __nv_bfloat16* x_row = x + row_off;
    __nv_bfloat16* out_row = bf16_out != nullptr ? (bf16_out + row_off) : nullptr;
    const __nv_bfloat16* sh_ptr =
        shift != nullptr ? (shift + m_row * static_cast<int64_t>(cols)) : nullptr;
    const __nv_bfloat16* sc_ptr =
        scale != nullptr ? (scale + m_row * static_cast<int64_t>(cols)) : nullptr;

    float v[kH256LaneValues];
    if constexpr (kHasResidual) {
        const int64_t g_row = rows_per_gate > 0 ? (safe_row / rows_per_gate) : 0;
        const __nv_bfloat16* r_row = residual + row_off;
        __nv_bfloat16* upd_row = updated_res_out != nullptr ? (updated_res_out + row_off) : nullptr;
        const __nv_bfloat16* g_ptr =
            gate != nullptr ? (gate + g_row * static_cast<int64_t>(cols)) : nullptr;
        load_h256_res_tile_bf16<true>(v, upd_row, r_row, x_row, g_ptr, tile, cols, live, gate_mode);
    } else {
        (void)updated_res_out;
        (void)residual;
        (void)gate;
        (void)rows_per_gate;
        (void)gate_mode;
        load_h256_plain_tile_bf16(v, x_row, tile, cols, live);
    }

    float sum_sq = 0.0f;
#pragma unroll
    for (int r = 0; r < kH256LaneValues; ++r) {
        sum_sq = fmaf(v[r], v[r], sum_sq);
    }
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) {
        s_sum[threadIdx.y * tiles + tile] = sum_sq;
    }
    __syncthreads();
    const float total_sq =
        warp_reduce_sum(lane < tiles ? s_sum[threadIdx.y * tiles + lane] : 0.0f);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(cols) + eps);

    apply_h256_tile_norm_adaln<true>(
        v, out_row, weight, sc_ptr, sh_ptr, tile, cols, live, zero_center, inv_rms);

    float amax = 0.0f;
    h256_rotate_values(v, amax);
    amax = warp_reduce_max(amax);
    if (lane == 0) {
        s_amax[threadIdx.y * tiles + tile] = amax;
    }
    __syncthreads();
    amax = warp_reduce_max(lane < tiles ? s_amax[threadIdx.y * tiles + lane] : 0.0f);

    if (!live) {
        return;
    }
    const float row_scale = fmaxf(amax / 127.0f, kInt8ConvRotMinScale);
    if (threadIdx.x == 0) {
        row_scales_out[row] = row_scale;
    }
    h256_store_tile(int8_out + row_off, tile, cols, v, 1.0f / row_scale);
}

// Multi-tile kernel for wide rows `cols > 8192` (`tiles > 8`, 8 warps = 256 threads/row, 0B spills).
template <bool kHasResidual>
__global__ void __launch_bounds__(256, 1) residual_rms_norm_adaln_quantize_int8_multitile_kernel(
    __nv_bfloat16* updated_res_out,
    int8_t* __restrict__ int8_out,
    float* __restrict__ row_scales_out,
    __nv_bfloat16* bf16_out,
    const __nv_bfloat16* residual,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ shift,
    const __nv_bfloat16* __restrict__ scale,
    int64_t rows,
    int cols,
    int64_t rows_per_gate,
    int64_t rows_per_mod,
    int gate_mode,
    int zero_center,
    float eps) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    strassen::ptx::griddepcontrol_launch_dependents();
#endif
    constexpr int kMultiWarps = 8;
    __shared__ float s_sum[kMultiWarps];
    __shared__ float s_amax[kMultiWarps];

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int tiles = ceil_div(cols, kH256Tile);

    const int64_t row_off = row * static_cast<int64_t>(cols);
    const int64_t m_row = rows_per_mod > 0 ? (row / rows_per_mod) : 0;

    const __nv_bfloat16* x_row = x + row_off;
    __nv_bfloat16* out_row = bf16_out != nullptr ? (bf16_out + row_off) : nullptr;
    const __nv_bfloat16* sh_ptr =
        shift != nullptr ? (shift + m_row * static_cast<int64_t>(cols)) : nullptr;
    const __nv_bfloat16* sc_ptr =
        scale != nullptr ? (scale + m_row * static_cast<int64_t>(cols)) : nullptr;

    const int64_t g_row = (kHasResidual && rows_per_gate > 0) ? (row / rows_per_gate) : 0;
    const __nv_bfloat16* r_row = kHasResidual ? (residual + row_off) : nullptr;
    __nv_bfloat16* upd_row =
        (kHasResidual && updated_res_out != nullptr) ? (updated_res_out + row_off) : nullptr;
    const __nv_bfloat16* g_ptr =
        (kHasResidual && gate != nullptr) ? (gate + g_row * static_cast<int64_t>(cols)) : nullptr;

    // Pass 1: optional in-place/out-of-place residual update + exact FP32 sum of squares.
    float sum_sq = 0.0f;
    for (int t = warp; t < tiles; t += kMultiWarps) {
        float v[kH256LaneValues];
        if constexpr (kHasResidual) {
            load_h256_res_tile_bf16<true>(v, upd_row, r_row, x_row, g_ptr, t, cols, true, gate_mode);
        } else {
            (void)gate_mode;
            load_h256_plain_tile_bf16(v, x_row, t, cols, true);
        }
#pragma unroll
        for (int r = 0; r < kH256LaneValues; ++r) {
            sum_sq = fmaf(v[r], v[r], sum_sq);
        }
    }
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) {
        s_sum[warp] = sum_sq;
    }
    __syncthreads();
    const float total_sq = warp_reduce_sum(lane < kMultiWarps ? s_sum[lane] : 0.0f);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(cols) + eps);

    // Pass 2: RMSNorm + AdaLN (+ optional bf16_out write) + Hadamard-256 -> row amax.
    float amax = 0.0f;
    for (int t = warp; t < tiles; t += kMultiWarps) {
        float v[kH256LaneValues];
        if constexpr (kHasResidual) {
            if (upd_row != nullptr) {
                load_h256_plain_tile_bf16(v, upd_row, t, cols, true);
            } else {
                load_h256_res_tile_bf16<false>(
                    v, nullptr, r_row, x_row, g_ptr, t, cols, true, gate_mode);
            }
        } else {
            load_h256_plain_tile_bf16(v, x_row, t, cols, true);
        }
        apply_h256_tile_norm_adaln<true>(
            v, out_row, weight, sc_ptr, sh_ptr, t, cols, true, zero_center, inv_rms);
        h256_rotate_values(v, amax);
    }
    amax = warp_reduce_max(amax);
    if (lane == 0) {
        s_amax[warp] = amax;
    }
    __syncthreads();
    amax = warp_reduce_max(lane < kMultiWarps ? s_amax[lane] : 0.0f);
    const float row_scale = fmaxf(amax / 127.0f, kInt8ConvRotMinScale);
    if (threadIdx.x == 0) {
        row_scales_out[row] = row_scale;
    }
    const float inv_scale = 1.0f / row_scale;

    // Pass 3: rotate and quantize to INT8.
    for (int t = warp; t < tiles; t += kMultiWarps) {
        float v[kH256LaneValues];
        if (out_row != nullptr) {
            load_h256_plain_tile_bf16(v, out_row, t, cols, true);
        } else {
            if constexpr (kHasResidual) {
                if (upd_row != nullptr) {
                    load_h256_plain_tile_bf16(v, upd_row, t, cols, true);
                } else {
                    load_h256_res_tile_bf16<false>(
                        v, nullptr, r_row, x_row, g_ptr, t, cols, true, gate_mode);
                }
            } else {
                load_h256_plain_tile_bf16(v, x_row, t, cols, true);
            }
            apply_h256_tile_norm_adaln<false>(
                v, nullptr, weight, sc_ptr, sh_ptr, t, cols, true, zero_center, inv_rms);
        }
        float unused_amax = 0.0f;
        h256_rotate_values(v, unused_amax);
        h256_store_tile(int8_out + row_off, t, cols, v, inv_scale);
    }
}

template <bool kHasResidual>
int launch_fused_residual_rmsnorm_adaln_int8(
    void* updated_res_out,
    int8_t* int8_out,
    float* row_scales_out,
    void* bf16_out_opt,
    const void* residual,
    const void* x,
    const void* gate,
    const void* weight,
    const void* shift,
    const void* scale,
    int64_t rows,
    int cols,
    int64_t rows_per_gate,
    int64_t rows_per_mod,
    int gate_mode,
    int zero_center,
    float eps,
    cudaStream_t stream) {
    if (rows < 0 || cols < 0 || rows_per_gate < 0 || rows_per_mod < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (rows == 0 || cols == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (rows > INT_MAX || x == nullptr || int8_out == nullptr || row_scales_out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if constexpr (kHasResidual) {
        if (residual == nullptr || (gate_mode != 0 && gate_mode != 1)) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
    }

    const bool aligned_ok =
        ((cols & 7) == 0) &&
        is_aligned_16(x) &&
        (!kHasResidual || is_aligned_16(residual)) &&
        is_aligned_16(updated_res_out) &&
        is_aligned_16(bf16_out_opt) &&
        is_aligned_16(gate) &&
        is_aligned_16(weight) &&
        is_aligned_16(shift) &&
        is_aligned_16(scale) &&
        is_aligned_8(int8_out);
    if (!aligned_ok) {
        return static_cast<int>(cudaErrorNotSupported);
    }

    auto* upd_bf = static_cast<__nv_bfloat16*>(updated_res_out);
    auto* out_bf = static_cast<__nv_bfloat16*>(bf16_out_opt);
    const auto* res_bf = static_cast<const __nv_bfloat16*>(residual);
    const auto* x_bf = static_cast<const __nv_bfloat16*>(x);
    const auto* g_bf = static_cast<const __nv_bfloat16*>(gate);
    const auto* w_bf = static_cast<const __nv_bfloat16*>(weight);
    const auto* sh_bf = static_cast<const __nv_bfloat16*>(shift);
    const auto* sc_bf = static_cast<const __nv_bfloat16*>(scale);

    const int tiles = ceil_div(cols, kH256Tile);
    if (tiles <= 8) {
        const int max_rows_per_block = 8 / tiles;
        const int rows_per_block =
            (rows < static_cast<int64_t>(max_rows_per_block))
                ? static_cast<int>(rows)
                : max_rows_per_block;
        const unsigned int blocks =
            static_cast<unsigned int>((rows + rows_per_block - 1) / rows_per_block);
        const dim3 grid(blocks);
        const dim3 block(
            static_cast<unsigned int>(32 * tiles),
            static_cast<unsigned int>(rows_per_block));
        residual_rms_norm_adaln_quantize_int8_kernel<kHasResidual><<<grid, block, 0, stream>>>(
            upd_bf, int8_out, row_scales_out, out_bf, res_bf, x_bf, g_bf, w_bf, sh_bf, sc_bf,
            rows, cols, rows_per_gate, rows_per_mod, gate_mode, zero_center, eps);
    } else {
        residual_rms_norm_adaln_quantize_int8_multitile_kernel<kHasResidual>
            <<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
                upd_bf, int8_out, row_scales_out, out_bf, res_bf, x_bf, g_bf, w_bf, sh_bf, sc_bf,
                rows, cols, rows_per_gate, rows_per_mod, gate_mode, zero_center, eps);
    }
    return static_cast<int>(cudaGetLastError());
}

}  // namespace

extern "C" {

STRASSEN_EXPORT int residual_rms_norm_adaln_bf16(
    void* updated_res_out,
    void* out,
    const void* residual,
    const void* x,
    const void* gate,
    const void* weight,
    const void* shift,
    const void* scale,
    int64_t rows,
    int cols,
    int64_t rows_per_gate,
    int64_t rows_per_mod,
    int gate_mode,
    int zero_center,
    float eps,
    cudaStream_t stream) {
    return launch_fused_residual_rmsnorm_adaln<false>(
        updated_res_out, out, nullptr, nullptr, residual, x, gate, weight, shift, scale,
        rows, cols, rows_per_gate, rows_per_mod, gate_mode, zero_center, eps, stream);
}

STRASSEN_EXPORT int residual_rms_norm_adaln_quantize_fp8(
    void* updated_res_out,
    void* fp8_out,
    float* row_scales_out,
    void* bf16_out_opt,
    const void* residual,
    const void* x,
    const void* gate,
    const void* weight,
    const void* shift,
    const void* scale,
    int64_t rows,
    int cols,
    int64_t rows_per_gate,
    int64_t rows_per_mod,
    int gate_mode,
    int zero_center,
    float eps,
    cudaStream_t stream) {
    return launch_fused_residual_rmsnorm_adaln<true>(
        updated_res_out, bf16_out_opt, fp8_out, row_scales_out, residual, x, gate, weight, shift,
        scale, rows, cols, rows_per_gate, rows_per_mod, gate_mode, zero_center, eps, stream);
}

STRASSEN_EXPORT int residual_rms_norm_adaln_quantize_int8(
    void* updated_res_out,
    int8_t* int8_out,
    float* row_scales_out,
    void* bf16_out_opt,
    const void* residual,
    const void* x,
    const void* gate,
    const void* weight,
    const void* shift,
    const void* scale,
    int64_t rows,
    int cols,
    int64_t rows_per_gate,
    int64_t rows_per_mod,
    int gate_mode,
    int zero_center,
    float eps,
    cudaStream_t stream) {
    return launch_fused_residual_rmsnorm_adaln_int8<true>(
        updated_res_out, int8_out, row_scales_out, bf16_out_opt, residual, x, gate, weight, shift,
        scale, rows, cols, rows_per_gate, rows_per_mod, gate_mode, zero_center, eps, stream);
}

STRASSEN_EXPORT int rms_norm_adaln_quantize_int8(
    int8_t* int8_out,
    float* row_scales_out,
    void* bf16_out_opt,
    const void* x,
    const void* weight,
    const void* shift,
    const void* scale,
    int64_t rows,
    int cols,
    int64_t rows_per_mod,
    int zero_center,
    float eps,
    cudaStream_t stream) {
    return launch_fused_residual_rmsnorm_adaln_int8<false>(
        nullptr, int8_out, row_scales_out, bf16_out_opt, nullptr, x, nullptr, weight, shift, scale,
        rows, cols, 0, rows_per_mod, 0, zero_center, eps, stream);
}

}  // extern "C"
