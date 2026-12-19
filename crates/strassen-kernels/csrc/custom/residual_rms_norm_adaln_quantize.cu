// SPDX-License-Identifier: Apache-2.0
// Single-pass gated residual + RMSNorm + AdaLN + optional rowwise FP8 quantization (cr-370).
// Compiled with CUDA C++20 without `--use_fast_math` (exact IEEE-754).

#include "block_quant_common.cuh"
#include "kernel_table.hpp"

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

}  // extern "C"
