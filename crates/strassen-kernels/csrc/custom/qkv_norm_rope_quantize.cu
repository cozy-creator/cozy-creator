// SPDX-License-Identifier: Apache-2.0
// Packed QKV split + per-head QK-RMSNorm + RoPE + optional INT8 attention quantization (cr-369).
// Compiled with CUDA C++20 without `--use_fast_math` (exact IEEE-754).

#include "block_quant_common.cuh"
#include "kernel_table.hpp"

using namespace block_quant_detail;

namespace {

// ============================================================================
// Kernel 1a (`cr-369`): Packed QKV Split + Per-Head QK-RMSNorm + RoPE (BF16)
// ============================================================================

// Fast 128-bit (`uint4`) vectorized kernel for D in {64, 128, 256}:
// - `kSubWarp = kHeadDim / 8` threads per head (8, 16, or 32), each owning 8 BF16 elements (1 uint4).
// - Zero shared memory, zero local-memory spills, 100% coalesced 128-bit reads & writes.
// - Supports full or partial interleaved RoPE, full SplitHalf RoPE, and half-dim SplitHalf RoPE.
template <int kHeadDim>
__global__ void __launch_bounds__(128, 4) qkv_norm_rope_vec_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int batch,
    int seq,
    int heads_q,
    int heads_kv,
    int rotary_dim,
    int64_t qkv_seq_stride,
    int norm_mode,
    int interleaved,
    float eps) {
    static_assert(kHeadDim == 64 || kHeadDim == 128 || kHeadDim == 256);
    constexpr int kSubWarp = kHeadDim / 8;  // 8, 16, or 32
    constexpr int kThreads = 128;
    constexpr int kHeadsPerCta = kThreads / kSubWarp;  // 16, 8, or 4

    const int64_t tok = static_cast<int64_t>(blockIdx.x);
    const int head_in_cta = static_cast<int>(threadIdx.x) / kSubWarp;
    const int lane_in_head = static_cast<int>(threadIdx.x) & (kSubWarp - 1);
    const int c0 = lane_in_head * 8;
    const int h_total = heads_q + 2 * heads_kv;
    const int h_cat = static_cast<int>(blockIdx.y) * kHeadsPerCta + head_in_cta;

    const bool valid = (h_cat < h_total);
    const bool is_q = valid && (h_cat < heads_q);
    const bool is_k = valid && (h_cat >= heads_q) && (h_cat < heads_q + heads_kv);
    const bool is_v = valid && (h_cat >= heads_q + heads_kv);
    const bool is_qk = is_q || is_k;

    const __nv_bfloat16* qkv_tok = qkv + tok * qkv_seq_stride;

    // Fast streaming 128-bit copy for V heads.
    if (is_v) {
        if (v_out != nullptr) {
            const int h_v = h_cat - heads_q - heads_kv;
            const __nv_bfloat16* src = qkv_tok + static_cast<int64_t>(h_cat) * kHeadDim + c0;
            __nv_bfloat16* dst =
                v_out + (tok * static_cast<int64_t>(heads_kv) + h_v) * kHeadDim + c0;
            store_bf16x8_u4(dst, load_bf16x8_u4(src));
        }
    }
    // If every lane in this warp is V or trailing out-of-bounds, exit immediately (zero wasted
    // RMSNorm/RoPE arithmetic); boundary warps mixing K and V stay converged for shuffles.
    if (__all_sync(0xffffffffu, !is_qk)) {
        return;
    }

    float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (is_qk) {
        const __nv_bfloat16* src = qkv_tok + static_cast<int64_t>(h_cat) * kHeadDim + c0;
        unpack_bf16x8_u4(load_bf16x8_u4(src), v);
    }

    // Step 1: Optional per-head RMSNorm in exact IEEE-754 FP32.
    if (norm_mode != 0) {
        float sum_sq = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            sum_sq = fmaf(v[j], v[j], sum_sq);
        }
        sum_sq = subwarp_reduce_sum<kSubWarp>(sum_sq);
        const float inv_rms = rsqrtf(sum_sq / static_cast<float>(kHeadDim) + eps);

        const __nv_bfloat16* w_ptr = is_q ? q_norm_w : (is_k ? k_norm_w : nullptr);
        if (w_ptr != nullptr) {
            float w[8];
            unpack_bf16x8_u4(load_bf16x8_u4(w_ptr + c0), w);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                v[j] = v[j] * inv_rms * apply_norm_weight(w[j], norm_mode);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                v[j] *= inv_rms;
            }
        }
    }

    // Step 2: Optional RoPE (Interleaved or SplitHalf) in registers.
    if (cos_table != nullptr && sin_table != nullptr) {
        const int s = (batch == 1) ? static_cast<int>(tok) : static_cast<int>(tok % seq);
        const int half_rot = rotary_dim >> 1;
        const float* cos_s = cos_table + static_cast<int64_t>(s) * half_rot;
        const float* sin_s = sin_table + static_cast<int64_t>(s) * half_rot;

        if (interleaved != 0) {
            if (is_qk) {
                const int p0 = c0 >> 1;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int p = p0 + j;
                    if (p < half_rot) {
                        const float c = __ldg(cos_s + p);
                        const float sv = __ldg(sin_s + p);
                        const float x0 = v[2 * j];
                        const float x1 = v[2 * j + 1];
                        v[2 * j] = x0 * c - x1 * sv;
                        v[2 * j + 1] = x0 * sv + x1 * c;
                    }
                }
            }
        } else if (rotary_dim == kHeadDim) {
            constexpr int kHalfLanes = kSubWarp >> 1;
            const bool is_second = (lane_in_head >= kHalfLanes);
            const int pair_base = (lane_in_head & (kHalfLanes - 1)) * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float partner = __shfl_xor_sync(0xffffffffu, v[j], kHalfLanes);
                if (is_qk) {
                    const float c = __ldg(cos_s + pair_base + j);
                    const float sv = __ldg(sin_s + pair_base + j);
                    v[j] = is_second ? (partner * sv + v[j] * c) : (v[j] * c - partner * sv);
                }
            }
        } else {
            // Half-dim SplitHalf partial RoPE (`rotary_dim == kHeadDim / 2`).
            constexpr int kQuarterLanes = kSubWarp >> 2;
            const bool in_rot = (lane_in_head < 2 * kQuarterLanes);
            const bool is_second = (lane_in_head >= kQuarterLanes);
            const int pair_base = (lane_in_head & (kQuarterLanes - 1)) * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float partner = __shfl_xor_sync(0xffffffffu, v[j], kQuarterLanes);
                if (is_qk && in_rot) {
                    const float c = __ldg(cos_s + pair_base + j);
                    const float sv = __ldg(sin_s + pair_base + j);
                    v[j] = is_second ? (partner * sv + v[j] * c) : (v[j] * c - partner * sv);
                }
            }
        }
    }

    // Step 3: Vectorized 128-bit store to contiguous `[B, S, H_q, D]` / `[B, S, H_kv, D]`.
    if (is_q) {
        __nv_bfloat16* dst =
            q_out + (tok * static_cast<int64_t>(heads_q) + h_cat) * kHeadDim + c0;
        store_bf16x8_u4(dst, pack_bf16x8_u4(v));
    } else if (is_k) {
        const int h_k = h_cat - heads_q;
        __nv_bfloat16* dst =
            k_out + (tok * static_cast<int64_t>(heads_kv) + h_k) * kHeadDim + c0;
        store_bf16x8_u4(dst, pack_bf16x8_u4(v));
    }
}

// General fallback kernel (1 warp per head, 4 warps = 128 threads/CTA):
// Supports ANY even `head_dim <= 256`, ANY even `rotary_dim <= head_dim`, and arbitrary alignment.
__global__ void __launch_bounds__(128, 4) qkv_norm_rope_general_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int batch,
    int seq,
    int heads_q,
    int heads_kv,
    int head_dim,
    int rotary_dim,
    int64_t qkv_seq_stride,
    int norm_mode,
    int interleaved,
    float eps) {
    constexpr int kWarpsPerCta = 4;
    constexpr int kMaxRegPairs = 4;  // 32 lanes * 4 pairs * 2 = 256 elements max.

    const int64_t tok = static_cast<int64_t>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int h_total = heads_q + 2 * heads_kv;
    const int h_cat = static_cast<int>(blockIdx.y) * kWarpsPerCta + warp;
    if (h_cat >= h_total) {
        return;
    }

    const __nv_bfloat16* src = qkv + tok * qkv_seq_stride + static_cast<int64_t>(h_cat) * head_dim;

    if (h_cat >= heads_q + heads_kv) {
        if (v_out != nullptr) {
            const int h_v = h_cat - heads_q - heads_kv;
            __nv_bfloat16* dst =
                v_out + (tok * static_cast<int64_t>(heads_kv) + h_v) * head_dim;
            for (int c = lane; c < head_dim; c += kWarpSize) {
                dst[c] = src[c];
            }
        }
        return;
    }

    const bool is_q = (h_cat < heads_q);
    __nv_bfloat16* dst = is_q
        ? (q_out + (tok * static_cast<int64_t>(heads_q) + h_cat) * head_dim)
        : (k_out + (tok * static_cast<int64_t>(heads_kv) + (h_cat - heads_q)) * head_dim);
    const __nv_bfloat16* w_ptr = is_q ? q_norm_w : k_norm_w;

    const bool do_rope = (cos_table != nullptr && sin_table != nullptr);
    const int half_rot = rotary_dim >> 1;
    const int s = (batch == 1) ? static_cast<int>(tok) : static_cast<int>(tok % seq);
    const float* cos_s = do_rope ? (cos_table + static_cast<int64_t>(s) * half_rot) : nullptr;
    const float* sin_s = do_rope ? (sin_table + static_cast<int64_t>(s) * half_rot) : nullptr;

    if (interleaved != 0 || !do_rope) {
        const int half_dim = head_dim >> 1;
        float e0[kMaxRegPairs];
        float e1[kMaxRegPairs];
        float sum_sq = 0.0f;
        int idx = 0;
        for (int p = lane; p < half_dim; p += kWarpSize, ++idx) {
            const float v0 = bf16_to_f32(src[2 * p]);
            const float v1 = bf16_to_f32(src[2 * p + 1]);
            e0[idx] = v0;
            e1[idx] = v1;
            sum_sq = fmaf(v0, v0, sum_sq);
            sum_sq = fmaf(v1, v1, sum_sq);
        }
        float inv_rms = 1.0f;
        if (norm_mode != 0) {
            sum_sq = warp_reduce_sum(sum_sq);
            inv_rms = rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);
        }

        idx = 0;
        for (int p = lane; p < half_dim; p += kWarpSize, ++idx) {
            const float w0 = (norm_mode != 0 && w_ptr != nullptr)
                ? apply_norm_weight(bf16_to_f32(w_ptr[2 * p]), norm_mode)
                : 1.0f;
            const float w1 = (norm_mode != 0 && w_ptr != nullptr)
                ? apply_norm_weight(bf16_to_f32(w_ptr[2 * p + 1]), norm_mode)
                : 1.0f;
            const float x0 = e0[idx] * inv_rms * w0;
            const float x1 = e1[idx] * inv_rms * w1;
            if (do_rope && p < half_rot) {
                const float c = __ldg(cos_s + p);
                const float sv = __ldg(sin_s + p);
                dst[2 * p] = f32_to_bf16(x0 * c - x1 * sv);
                dst[2 * p + 1] = f32_to_bf16(x0 * sv + x1 * c);
            } else {
                dst[2 * p] = f32_to_bf16(x0);
                dst[2 * p + 1] = f32_to_bf16(x1);
            }
        }
    } else {
        float r0[kMaxRegPairs];
        float r1[kMaxRegPairs];
        float tail[kMaxRegPairs * 2];
        float sum_sq = 0.0f;
        int r_idx = 0;
        for (int p = lane; p < half_rot; p += kWarpSize, ++r_idx) {
            const float v0 = bf16_to_f32(src[p]);
            const float v1 = bf16_to_f32(src[p + half_rot]);
            r0[r_idx] = v0;
            r1[r_idx] = v1;
            sum_sq = fmaf(v0, v0, sum_sq);
            sum_sq = fmaf(v1, v1, sum_sq);
        }
        int t_idx = 0;
        for (int c = rotary_dim + lane; c < head_dim; c += kWarpSize, ++t_idx) {
            const float vt = bf16_to_f32(src[c]);
            tail[t_idx] = vt;
            sum_sq = fmaf(vt, vt, sum_sq);
        }
        float inv_rms = 1.0f;
        if (norm_mode != 0) {
            sum_sq = warp_reduce_sum(sum_sq);
            inv_rms = rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);
        }

        r_idx = 0;
        for (int p = lane; p < half_rot; p += kWarpSize, ++r_idx) {
            const float w0 = (norm_mode != 0 && w_ptr != nullptr)
                ? apply_norm_weight(bf16_to_f32(w_ptr[p]), norm_mode)
                : 1.0f;
            const float w1 = (norm_mode != 0 && w_ptr != nullptr)
                ? apply_norm_weight(bf16_to_f32(w_ptr[p + half_rot]), norm_mode)
                : 1.0f;
            const float x0 = r0[r_idx] * inv_rms * w0;
            const float x1 = r1[r_idx] * inv_rms * w1;
            const float c = __ldg(cos_s + p);
            const float sv = __ldg(sin_s + p);
            dst[p] = f32_to_bf16(x0 * c - x1 * sv);
            dst[p + half_rot] = f32_to_bf16(x0 * sv + x1 * c);
        }
        t_idx = 0;
        for (int c = rotary_dim + lane; c < head_dim; c += kWarpSize, ++t_idx) {
            const float wt = (norm_mode != 0 && w_ptr != nullptr)
                ? apply_norm_weight(bf16_to_f32(w_ptr[c]), norm_mode)
                : 1.0f;
            dst[c] = f32_to_bf16(tail[t_idx] * inv_rms * wt);
        }
    }
}

// ============================================================================
// Kernel 1b (`cr-369` INT8): Packed QKV Split + QK-RMSNorm + RoPE + INT8 Quant
// ============================================================================
// Matches `crates/strassen/csrc/attn/quant_prep.cu` layout & scale blocks:
// - Q: [B, H_q, seq_q_pad, D] int8_t (seq_q_pad = ceil_div(S, 128) * 128),
//      q_scale [B * H_q, ceil_div(S, 128) * 8] FP32 (1 scale per 16 rows).
// - K: [B, H_kv, seq_k_pad, D] int8_t (seq_k_pad = ceil_div(S, 64) * 64),
//      k_scale [B * H_kv, ceil_div(S, 64)] FP32 (1 scale per 64 rows), optional `k_mean`.
// - V: optional [B, S, H_kv, D] BF16 contiguous copy.

template <int kHeadDim>
__device__ __forceinline__ void apply_norm_rope_row_warp(
    float vals[kHeadDim / 32],
    const __nv_bfloat16* w_ptr,
    const float* cos_s,
    const float* sin_s,
    float* smem_rot_row,
    int lane,
    int rotary_dim,
    int norm_mode,
    int interleaved,
    float eps) noexcept {
    constexpr int kElems = kHeadDim / 32;  // 2, 4, or 8
    const int c0 = lane * kElems;

    if (norm_mode != 0) {
        float sum_sq = 0.0f;
#pragma unroll
        for (int j = 0; j < kElems; ++j) {
            sum_sq = fmaf(vals[j], vals[j], sum_sq);
        }
        sum_sq = warp_reduce_sum(sum_sq);
        const float inv_rms = rsqrtf(sum_sq / static_cast<float>(kHeadDim) + eps);
        if (w_ptr != nullptr) {
#pragma unroll
            for (int j = 0; j < kElems; ++j) {
                vals[j] = vals[j] * inv_rms * apply_norm_weight(bf16_to_f32(w_ptr[c0 + j]), norm_mode);
            }
        } else {
#pragma unroll
            for (int j = 0; j < kElems; ++j) {
                vals[j] *= inv_rms;
            }
        }
    }

    if (cos_s == nullptr || sin_s == nullptr) {
        return;
    }

    const int half_rot = rotary_dim >> 1;
    if (interleaved != 0) {
        const int p0 = c0 >> 1;
#pragma unroll
        for (int j = 0; j < kElems / 2; ++j) {
            const int p = p0 + j;
            if (p < half_rot) {
                const float c = __ldg(cos_s + p);
                const float sv = __ldg(sin_s + p);
                const float x0 = vals[2 * j];
                const float x1 = vals[2 * j + 1];
                vals[2 * j] = x0 * c - x1 * sv;
                vals[2 * j + 1] = x0 * sv + x1 * c;
            }
        }
    } else if (rotary_dim == kHeadDim) {
        const bool is_second = (lane >= 16);
        const int pair_base = (lane & 15) * kElems;
#pragma unroll
        for (int j = 0; j < kElems; ++j) {
            const float partner = __shfl_xor_sync(0xffffffffu, vals[j], 16);
            const float c = __ldg(cos_s + pair_base + j);
            const float sv = __ldg(sin_s + pair_base + j);
            vals[j] = is_second ? (partner * sv + vals[j] * c) : (vals[j] * c - partner * sv);
        }
    } else {
        // Arbitrary partial SplitHalf RoPE via warp-local shared row (zero inter-warp sync).
#pragma unroll
        for (int j = 0; j < kElems; ++j) {
            smem_rot_row[c0 + j] = vals[j];
        }
        __syncwarp();
#pragma unroll
        for (int j = 0; j < kElems; ++j) {
            const int col = c0 + j;
            if (col < half_rot) {
                const float x0 = smem_rot_row[col];
                const float x1 = smem_rot_row[col + half_rot];
                const float c = __ldg(cos_s + col);
                const float sv = __ldg(sin_s + col);
                vals[j] = x0 * c - x1 * sv;
            } else if (col < rotary_dim) {
                const int p = col - half_rot;
                const float x0 = smem_rot_row[p];
                const float x1 = smem_rot_row[col];
                const float c = __ldg(cos_s + p);
                const float sv = __ldg(sin_s + p);
                vals[j] = x0 * sv + x1 * c;
            }
        }
        __syncwarp();
    }
}

template <int kHeadDim>
struct QuantStageStorage {
    static constexpr int kElems = kHeadDim / 32;  // 2 for D=64, 4 for D=128
    uint32_t words[16][kElems / 2];

    __device__ __forceinline__ void store_row(
        int dr, const float v[kElems], float rounded[kElems]) noexcept {
#pragma unroll
        for (int j = 0; j < kElems / 2; ++j) {
            const uint32_t packed = pack_bf16x2_rn(v[2 * j], v[2 * j + 1]);
            words[dr][j] = packed;
            unpack_bf16x2_u32(packed, rounded[2 * j], rounded[2 * j + 1]);
        }
    }

    __device__ __forceinline__ void store_zero(int dr) noexcept {
#pragma unroll
        for (int j = 0; j < kElems / 2; ++j) {
            words[dr][j] = 0u;
        }
    }

    __device__ __forceinline__ void load_row(int dr, float out[kElems]) const noexcept {
#pragma unroll
        for (int j = 0; j < kElems / 2; ++j) {
            unpack_bf16x2_u32(words[dr][j], out[2 * j], out[2 * j + 1]);
        }
    }
};

template <int kHeadDim>
__global__ void __launch_bounds__(128, 2) qkv_norm_rope_quantize_int8_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    const float* __restrict__ k_mean,
    int8_t* __restrict__ q_i8_out,
    float* __restrict__ q_scale_out,
    int8_t* __restrict__ k_i8_out,
    float* __restrict__ k_scale_out,
    __nv_bfloat16* __restrict__ v_out,
    int seq,
    int heads_q,
    int heads_kv,
    int rotary_dim,
    int num_q_cta,
    int num_k_blk,
    int seq_q_pad,
    int seq_k_pad,
    int64_t qkv_seq_stride,
    int norm_mode,
    int interleaved,
    float eps) {
    static_assert(kHeadDim == 64 || kHeadDim == 128 || kHeadDim == 256);
    constexpr int kWarps = 4;
    constexpr int kElems = kHeadDim / 32;  // 2, 4, or 8

    const int blk = static_cast<int>(blockIdx.x);
    const int head_slot = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c0 = lane * kElems;
    const int half_rot = rotary_dim >> 1;
    const bool do_rope = (cos_table != nullptr && sin_table != nullptr);

    __shared__ float s_reduce[kWarps];
    __shared__ float s_rot[kWarps][kHeadDim];
    // For D=256, stage BF16 rows in shared memory (4 * 16 * 256 * 2 = 32 KiB) to avoid spills.
    // For D=64/128, this array is 1 element dummy (0 bytes real cost) and register storage is used.
    __shared__ uint4 s_stage_256[kHeadDim == 256 ? kWarps : 1][kHeadDim == 256 ? 16 : 1]
                                [kHeadDim == 256 ? 32 : 1];

    const int r0 = blk * 64 + warp * 16;

    if (head_slot < heads_q) {
        // ---- Q path: 4 warps x 16 rows = 64 rows per CTA; 1 scale per 16-row warp ----
        const int h_q = head_slot;
        const int64_t bh = static_cast<int64_t>(b) * heads_q + h_q;
        int8_t* q_dst = q_i8_out + bh * static_cast<int64_t>(seq_q_pad) * kHeadDim;

        QuantStageStorage<kHeadDim == 256 ? 64 : kHeadDim> reg_stage;
        float amax = 0.0f;

#pragma unroll
        for (int dr = 0; dr < 16; ++dr) {
            const int row = r0 + dr;
            if (row < seq) {
                const int64_t tok = static_cast<int64_t>(b) * seq + row;
                const __nv_bfloat16* src =
                    qkv + tok * qkv_seq_stride + static_cast<int64_t>(h_q) * kHeadDim + c0;
                float vals[kElems];
                if constexpr (kHeadDim == 64) {
                    const uint32_t raw = load_bf16x2_u32_safe(src);
                    unpack_bf16x2_u32(raw, vals[0], vals[1]);
                } else if constexpr (kHeadDim == 128) {
                    const uint2 raw = load_bf16x4_u2_safe(src);
                    unpack_bf16x4_u2(raw, vals);
                } else {
                    const uint4 raw = load_bf16x8_u4_safe(src);
                    unpack_bf16x8_u4(raw, vals);
                }

                const float* cos_s =
                    do_rope ? (cos_table + static_cast<int64_t>(row) * half_rot) : nullptr;
                const float* sin_s =
                    do_rope ? (sin_table + static_cast<int64_t>(row) * half_rot) : nullptr;
                apply_norm_rope_row_warp<kHeadDim>(
                    vals, q_norm_w, cos_s, sin_s, s_rot[warp], lane, rotary_dim, norm_mode,
                    interleaved, eps);

                float rounded[kElems];
                if constexpr (kHeadDim == 256) {
                    const uint4 packed = pack_bf16x8_u4(vals);
                    s_stage_256[warp][dr][lane] = packed;
                    unpack_bf16x8_u4(packed, rounded);
                } else {
                    reg_stage.store_row(dr, vals, rounded);
                }
#pragma unroll
                for (int j = 0; j < kElems; ++j) {
                    amax = fmaxf(amax, fabsf(rounded[j]));
                }
            } else {
                if constexpr (kHeadDim == 256) {
                    s_stage_256[warp][dr][lane] = make_uint4(0u, 0u, 0u, 0u);
                } else {
                    reg_stage.store_zero(dr);
                }
            }
        }

        amax = warp_reduce_max(amax);
        const float scale = fmaxf(amax / 127.0f, kInt8MinScale);
        const float inv_scale = 1.0f / scale;
        if (lane == 0) {
            q_scale_out[bh * static_cast<int64_t>(num_q_cta * 8) + blk * 4 + warp] = scale;
        }

#pragma unroll
        for (int dr = 0; dr < 16; ++dr) {
            const int row = r0 + dr;
            int8_t* dst = q_dst + static_cast<int64_t>(row) * kHeadDim + c0;
            if (row < seq) {
                float vals[kElems];
                if constexpr (kHeadDim == 256) {
                    unpack_bf16x8_u4(s_stage_256[warp][dr][lane], vals);
                    uint2 q8;
                    q8.x = pack_s8x4(
                        quant_s8(vals[0], inv_scale),
                        quant_s8(vals[1], inv_scale),
                        quant_s8(vals[2], inv_scale),
                        quant_s8(vals[3], inv_scale));
                    q8.y = pack_s8x4(
                        quant_s8(vals[4], inv_scale),
                        quant_s8(vals[5], inv_scale),
                        quant_s8(vals[6], inv_scale),
                        quant_s8(vals[7], inv_scale));
                    *reinterpret_cast<uint2*>(dst) = q8;
                } else if constexpr (kHeadDim == 128) {
                    reg_stage.load_row(dr, vals);
                    *reinterpret_cast<uint32_t*>(dst) = pack_s8x4(
                        quant_s8(vals[0], inv_scale),
                        quant_s8(vals[1], inv_scale),
                        quant_s8(vals[2], inv_scale),
                        quant_s8(vals[3], inv_scale));
                } else {
                    reg_stage.load_row(dr, vals);
                    dst[0] = quant_s8(vals[0], inv_scale);
                    dst[1] = quant_s8(vals[1], inv_scale);
                }
            } else {
                if constexpr (kHeadDim == 256) {
                    *reinterpret_cast<uint2*>(dst) = make_uint2(0u, 0u);
                } else if constexpr (kHeadDim == 128) {
                    *reinterpret_cast<uint32_t*>(dst) = 0u;
                } else {
                    dst[0] = 0;
                    dst[1] = 0;
                }
            }
        }
        return;
    }

    // ---- K + V path: 4 warps x 16 rows = 64 rows per CTA; 1 scale per 64-row K block ----
    if (blk >= num_k_blk) {
        return;
    }
    const int h_kv = head_slot - heads_q;
    const int64_t bh = static_cast<int64_t>(b) * heads_kv + h_kv;
    int8_t* k_dst = k_i8_out + bh * static_cast<int64_t>(seq_k_pad) * kHeadDim;

    float km[kElems];
#pragma unroll
    for (int j = 0; j < kElems; ++j) {
        km[j] = (k_mean != nullptr) ? __ldg(k_mean + bh * kHeadDim + c0 + j) : 0.0f;
    }

    QuantStageStorage<kHeadDim == 256 ? 64 : kHeadDim> reg_stage;
    float amax = 0.0f;

#pragma unroll
    for (int dr = 0; dr < 16; ++dr) {
        const int row = r0 + dr;
        if (row < seq) {
            const int64_t tok = static_cast<int64_t>(b) * seq + row;
            const __nv_bfloat16* tok_ptr = qkv + tok * qkv_seq_stride;
            const __nv_bfloat16* k_src =
                tok_ptr + static_cast<int64_t>(heads_q + h_kv) * kHeadDim + c0;

            float vals[kElems];
            if constexpr (kHeadDim == 64) {
                const uint32_t raw = load_bf16x2_u32_safe(k_src);
                unpack_bf16x2_u32(raw, vals[0], vals[1]);
            } else if constexpr (kHeadDim == 128) {
                const uint2 raw = load_bf16x4_u2_safe(k_src);
                unpack_bf16x4_u2(raw, vals);
            } else {
                const uint4 raw = load_bf16x8_u4_safe(k_src);
                unpack_bf16x8_u4(raw, vals);
            }

            const float* cos_s =
                do_rope ? (cos_table + static_cast<int64_t>(row) * half_rot) : nullptr;
            const float* sin_s =
                do_rope ? (sin_table + static_cast<int64_t>(row) * half_rot) : nullptr;
            apply_norm_rope_row_warp<kHeadDim>(
                vals, k_norm_w, cos_s, sin_s, s_rot[warp], lane, rotary_dim, norm_mode,
                interleaved, eps);

            float rounded[kElems];
            if constexpr (kHeadDim == 256) {
                const uint4 packed = pack_bf16x8_u4(vals);
                s_stage_256[warp][dr][lane] = packed;
                unpack_bf16x8_u4(packed, rounded);
            } else {
                reg_stage.store_row(dr, vals, rounded);
            }
#pragma unroll
            for (int j = 0; j < kElems; ++j) {
                amax = fmaxf(amax, fabsf(rounded[j] - km[j]));
            }

            // Copy V in the same pass while `tok_ptr` is hot.
            if (v_out != nullptr) {
                const __nv_bfloat16* v_src =
                    tok_ptr + static_cast<int64_t>(heads_q + heads_kv + h_kv) * kHeadDim + c0;
                __nv_bfloat16* v_dst =
                    v_out + (tok * static_cast<int64_t>(heads_kv) + h_kv) * kHeadDim + c0;
                if constexpr (kHeadDim == 64) {
                    const uint32_t vr = load_bf16x2_u32_safe(v_src);
                    if ((reinterpret_cast<uintptr_t>(v_dst) & 3u) == 0u) {
                        *reinterpret_cast<uint32_t*>(v_dst) = vr;
                    } else {
                        const auto b2 = *reinterpret_cast<const __nv_bfloat162*>(&vr);
                        v_dst[0] = __low2bfloat16(b2);
                        v_dst[1] = __high2bfloat16(b2);
                    }
                } else if constexpr (kHeadDim == 128) {
                    const uint2 vr = load_bf16x4_u2_safe(v_src);
                    if ((reinterpret_cast<uintptr_t>(v_dst) & 7u) == 0u) {
                        *reinterpret_cast<uint2*>(v_dst) = vr;
                    } else {
                        const auto lo = *reinterpret_cast<const __nv_bfloat162*>(&vr.x);
                        const auto hi = *reinterpret_cast<const __nv_bfloat162*>(&vr.y);
                        v_dst[0] = __low2bfloat16(lo);
                        v_dst[1] = __high2bfloat16(lo);
                        v_dst[2] = __low2bfloat16(hi);
                        v_dst[3] = __high2bfloat16(hi);
                    }
                } else {
                    store_bf16x8_u4_safe(v_dst, load_bf16x8_u4_safe(v_src));
                }
            }
        } else {
            if constexpr (kHeadDim == 256) {
                s_stage_256[warp][dr][lane] = make_uint4(0u, 0u, 0u, 0u);
            } else {
                reg_stage.store_zero(dr);
            }
        }
    }

    const float cta_amax = block_reduce_max<kWarps>(amax, s_reduce);
    const float scale = fmaxf(cta_amax / 127.0f, kInt8MinScale);
    const float inv_scale = 1.0f / scale;
    if (tid == 0) {
        k_scale_out[bh * static_cast<int64_t>(num_k_blk) + blk] = scale;
    }

#pragma unroll
    for (int dr = 0; dr < 16; ++dr) {
        const int row = r0 + dr;
        int8_t* dst = k_dst + static_cast<int64_t>(row) * kHeadDim + c0;
        if (row < seq) {
            float vals[kElems];
            if constexpr (kHeadDim == 256) {
                unpack_bf16x8_u4(s_stage_256[warp][dr][lane], vals);
                uint2 k8;
                k8.x = pack_s8x4(
                    quant_s8(vals[0] - km[0], inv_scale),
                    quant_s8(vals[1] - km[1], inv_scale),
                    quant_s8(vals[2] - km[2], inv_scale),
                    quant_s8(vals[3] - km[3], inv_scale));
                k8.y = pack_s8x4(
                    quant_s8(vals[4] - km[4], inv_scale),
                    quant_s8(vals[5] - km[5], inv_scale),
                    quant_s8(vals[6] - km[6], inv_scale),
                    quant_s8(vals[7] - km[7], inv_scale));
                *reinterpret_cast<uint2*>(dst) = k8;
            } else if constexpr (kHeadDim == 128) {
                reg_stage.load_row(dr, vals);
                *reinterpret_cast<uint32_t*>(dst) = pack_s8x4(
                    quant_s8(vals[0] - km[0], inv_scale),
                    quant_s8(vals[1] - km[1], inv_scale),
                    quant_s8(vals[2] - km[2], inv_scale),
                    quant_s8(vals[3] - km[3], inv_scale));
            } else {
                reg_stage.load_row(dr, vals);
                dst[0] = quant_s8(vals[0] - km[0], inv_scale);
                dst[1] = quant_s8(vals[1] - km[1], inv_scale);
            }
        } else {
            if constexpr (kHeadDim == 256) {
                *reinterpret_cast<uint2*>(dst) = make_uint2(0u, 0u);
            } else if constexpr (kHeadDim == 128) {
                *reinterpret_cast<uint32_t*>(dst) = 0u;
            } else {
                dst[0] = 0;
                dst[1] = 0;
            }
        }
    }
}

}  // namespace

extern "C" {

STRASSEN_EXPORT int qkv_norm_rope_quantize_workspace_bytes(
    int op_kind,
    int batch,
    int seq,
    int heads_q,
    int heads_kv,
    int head_dim,
    int cols,
    size_t* out_bytes) {
    (void)op_kind;
    (void)batch;
    (void)seq;
    (void)heads_q;
    (void)heads_kv;
    (void)head_dim;
    (void)cols;
    if (out_bytes == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    *out_bytes = 0;
    return static_cast<int>(cudaSuccess);
}

STRASSEN_EXPORT int qkv_norm_rope_bf16(
    const void* qkv,
    const void* q_norm_w,
    const void* k_norm_w,
    const float* cos_table,
    const float* sin_table,
    void* q_out,
    void* k_out,
    void* v_out,
    int batch,
    int seq,
    int heads_q,
    int heads_kv,
    int head_dim,
    int rotary_dim,
    int64_t qkv_seq_stride,
    int norm_mode,
    int interleaved,
    float eps,
    cudaStream_t stream) {
    if (batch <= 0 || seq <= 0 || heads_q <= 0 || heads_kv <= 0 || head_dim <= 0 ||
        (head_dim & 1) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (head_dim > 256) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    if (qkv == nullptr || q_out == nullptr || k_out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if ((cos_table == nullptr) != (sin_table == nullptr)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (norm_mode < 0 || norm_mode > 2) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const int eff_rot = (rotary_dim <= 0 || rotary_dim > head_dim) ? head_dim : rotary_dim;
    if ((eff_rot & 1) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const int h_total = heads_q + 2 * heads_kv;
    const int64_t min_stride = static_cast<int64_t>(h_total) * head_dim;
    const int64_t eff_stride = qkv_seq_stride > 0 ? qkv_seq_stride : min_stride;
    if (eff_stride < min_stride) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    auto is_aligned_16 = [](const void* p) noexcept -> bool {
        return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
    };
    const int64_t total_tokens = static_cast<int64_t>(batch) * seq;
    const bool aligned_16 =
        is_aligned_16(qkv) &&
        is_aligned_16(q_out) &&
        is_aligned_16(k_out) &&
        is_aligned_16(v_out) &&
        is_aligned_16(q_norm_w) &&
        is_aligned_16(k_norm_w) &&
        ((eff_stride & 7) == 0);
    const bool vec_rope_ok =
        (cos_table == nullptr) || (interleaved != 0) || (eff_rot == head_dim) ||
        (eff_rot == (head_dim >> 1));

    const auto* qkv_bf = static_cast<const __nv_bfloat16*>(qkv);
    const auto* qw_bf = static_cast<const __nv_bfloat16*>(q_norm_w);
    const auto* kw_bf = static_cast<const __nv_bfloat16*>(k_norm_w);
    auto* q_bf = static_cast<__nv_bfloat16*>(q_out);
    auto* k_bf = static_cast<__nv_bfloat16*>(k_out);
    auto* v_bf = static_cast<__nv_bfloat16*>(v_out);

    if (aligned_16 && vec_rope_ok && (head_dim == 64 || head_dim == 128 || head_dim == 256)) {
        if (head_dim == 64) {
            constexpr int kHeadsPerCta = 16;
            const dim3 grid(
                static_cast<unsigned int>(total_tokens),
                static_cast<unsigned int>(ceil_div(h_total, kHeadsPerCta)),
                1u);
            qkv_norm_rope_vec_kernel<64><<<grid, 128, 0, stream>>>(
                qkv_bf, qw_bf, kw_bf, cos_table, sin_table, q_bf, k_bf, v_bf,
                batch, seq, heads_q, heads_kv, eff_rot, eff_stride, norm_mode, interleaved, eps);
        } else if (head_dim == 128) {
            constexpr int kHeadsPerCta = 8;
            const dim3 grid(
                static_cast<unsigned int>(total_tokens),
                static_cast<unsigned int>(ceil_div(h_total, kHeadsPerCta)),
                1u);
            qkv_norm_rope_vec_kernel<128>
                <<<grid, 128, 0, stream>>>(
                    qkv_bf, qw_bf, kw_bf, cos_table, sin_table, q_bf, k_bf, v_bf,
                    batch, seq, heads_q, heads_kv, eff_rot, eff_stride, norm_mode, interleaved, eps);
        } else {
            constexpr int kHeadsPerCta = 4;
            const dim3 grid(
                static_cast<unsigned int>(total_tokens),
                static_cast<unsigned int>(ceil_div(h_total, kHeadsPerCta)),
                1u);
            qkv_norm_rope_vec_kernel<256>
                <<<grid, 128, 0, stream>>>(
                    qkv_bf, qw_bf, kw_bf, cos_table, sin_table, q_bf, k_bf, v_bf,
                    batch, seq, heads_q, heads_kv, eff_rot, eff_stride, norm_mode, interleaved, eps);
        }
        return static_cast<int>(cudaGetLastError());
    }

    constexpr int kWarpsPerCta = 4;
    const dim3 grid(
        static_cast<unsigned int>(total_tokens),
        static_cast<unsigned int>(ceil_div(h_total, kWarpsPerCta)),
        1u);
    qkv_norm_rope_general_kernel<<<grid, 128, 0, stream>>>(
        qkv_bf, qw_bf, kw_bf, cos_table, sin_table, q_bf, k_bf, v_bf,
        batch, seq, heads_q, heads_kv, head_dim, eff_rot, eff_stride, norm_mode, interleaved, eps);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int qkv_norm_rope_quantize_int8(
    const void* qkv,
    const void* q_norm_w,
    const void* k_norm_w,
    const float* cos_table,
    const float* sin_table,
    const float* k_mean,
    int8_t* q_i8_out,
    float* q_scale_out,
    int8_t* k_i8_out,
    float* k_scale_out,
    void* v_out,
    int batch,
    int seq,
    int heads_q,
    int heads_kv,
    int head_dim,
    int rotary_dim,
    int64_t qkv_seq_stride,
    int norm_mode,
    int interleaved,
    float eps,
    cudaStream_t stream) {
    if (batch <= 0 || seq <= 0 || heads_q <= 0 || heads_kv <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (head_dim != 64 && head_dim != 128 && head_dim != 256) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    if (qkv == nullptr || q_i8_out == nullptr || q_scale_out == nullptr ||
        k_i8_out == nullptr || k_scale_out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if ((cos_table == nullptr) != (sin_table == nullptr)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (norm_mode < 0 || norm_mode > 2) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const int eff_rot = (rotary_dim <= 0 || rotary_dim > head_dim) ? head_dim : rotary_dim;
    if ((eff_rot & 1) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const int64_t min_stride = static_cast<int64_t>(heads_q + 2 * heads_kv) * head_dim;
    const int64_t eff_stride = qkv_seq_stride > 0 ? qkv_seq_stride : min_stride;
    if (eff_stride < min_stride) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const int num_q_cta = ceil_div(seq, 128);
    const int num_k_blk = ceil_div(seq, 64);
    const int seq_q_pad = num_q_cta * 128;
    const int seq_k_pad = num_k_blk * 64;

    const dim3 grid(
        static_cast<unsigned int>(num_q_cta * 2),
        static_cast<unsigned int>(heads_q + heads_kv),
        static_cast<unsigned int>(batch));

    const auto* qkv_bf = static_cast<const __nv_bfloat16*>(qkv);
    const auto* qw_bf = static_cast<const __nv_bfloat16*>(q_norm_w);
    const auto* kw_bf = static_cast<const __nv_bfloat16*>(k_norm_w);
    auto* v_bf = static_cast<__nv_bfloat16*>(v_out);

    if (head_dim == 64) {
        qkv_norm_rope_quantize_int8_kernel<64><<<grid, 128, 0, stream>>>(
            qkv_bf, qw_bf, kw_bf, cos_table, sin_table, k_mean,
            q_i8_out, q_scale_out, k_i8_out, k_scale_out, v_bf,
            seq, heads_q, heads_kv, eff_rot, num_q_cta, num_k_blk, seq_q_pad, seq_k_pad,
            eff_stride, norm_mode, interleaved, eps);
    } else if (head_dim == 128) {
        qkv_norm_rope_quantize_int8_kernel<128><<<grid, 128, 0, stream>>>(
            qkv_bf, qw_bf, kw_bf, cos_table, sin_table, k_mean,
            q_i8_out, q_scale_out, k_i8_out, k_scale_out, v_bf,
            seq, heads_q, heads_kv, eff_rot, num_q_cta, num_k_blk, seq_q_pad, seq_k_pad,
            eff_stride, norm_mode, interleaved, eps);
    } else {
        qkv_norm_rope_quantize_int8_kernel<256><<<grid, 128, 0, stream>>>(
            qkv_bf, qw_bf, kw_bf, cos_table, sin_table, k_mean,
            q_i8_out, q_scale_out, k_i8_out, k_scale_out, v_bf,
            seq, heads_q, heads_kv, eff_rot, num_q_cta, num_k_blk, seq_q_pad, seq_k_pad,
            eff_stride, norm_mode, interleaved, eps);
    }
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
