// SPDX-License-Identifier: Apache-2.0
// Swin/DAT2 shifted-window attention and window partition/reverse kernels.
// Compiled WITHOUT `--use_fast_math` (exact IEEE-754 float32 reductions).

#include "cuda_common.cuh"
#include "kernel_table.hpp"

using namespace strassen_kernels_detail;

namespace {

__device__ __forceinline__ int shift_region_1d(int pos, int len, int sp, int sh) {
    if (pos < len - sp) {
        return 0;
    }
    if (pos < len - sh) {
        return 1;
    }
    return 2;
}

constexpr int kWinAttnWarps = 4;
constexpr int kWinAttnBc = 16;
constexpr int kWinAttnMaxHeadDim = 256;
constexpr int kWinAttnMaxPerLane = kWinAttnMaxHeadDim / kWarpSize;  // 8

template <typename T>
__global__ void __launch_bounds__(kWinAttnWarps * kWarpSize) window_attention_kernel(
    const T* __restrict__ qkv,
    const float* __restrict__ rpb_table,
    T* __restrict__ out,
    int num_heads,
    int head_dim,
    int h_sp,
    int w_sp,
    int hp,
    int wp,
    int shift_h,
    int shift_w,
    float scale) {
    extern __shared__ float smem_win_kv[];
    float* k_tile = smem_win_kv;
    float* v_tile = smem_win_kv + kWinAttnBc * head_dim;

    const int win_n = h_sp * w_sp;
    const int c = num_heads * head_dim;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int bw = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int q_idx = static_cast<int>(blockIdx.z) * kWinAttnWarps + warp;
    const int h_off = head * head_dim;
    const int elems_per_lane = (head_dim + kWarpSize - 1) / kWarpSize;

    float q_reg[kWinAttnMaxPerLane];
    float acc[kWinAttnMaxPerLane];
#pragma unroll
    for (int r = 0; r < kWinAttnMaxPerLane; ++r) {
        q_reg[r] = 0.0f;
        acc[r] = 0.0f;
    }

    const bool q_valid = q_idx < win_n;
    if (q_valid) {
        const T* q_row =
            qkv + ((static_cast<int64_t>(bw) * win_n + q_idx) * 3) * c + h_off;
        for (int r = 0; r < elems_per_lane; ++r) {
            const int d = lane + r * kWarpSize;
            if (d < head_dim) {
                q_reg[r] = load_f32(q_row[d]) * scale;
            }
        }
    }

    const bool has_shift = (shift_h > 0 || shift_w > 0);
    const int n_wy = hp / h_sp;
    const int n_wx = wp / w_sp;
    const int w_idx = bw % (n_wy * n_wx);
    const int wy = w_idx / n_wx;
    const int wx = w_idx % n_wx;
    const int ih = q_valid ? (q_idx / w_sp) : 0;
    const int iw = q_valid ? (q_idx % w_sp) : 0;
    const int label_i = (q_valid && has_shift)
        ? (shift_region_1d(wy * h_sp + ih, hp, h_sp, shift_h) * 3
           + shift_region_1d(wx * w_sp + iw, wp, w_sp, shift_w))
        : 0;
    const int rpb_stride = 2 * w_sp - 1;

    float m_i = -INFINITY;
    float l_i = 0.0f;
    const int tile_elems = kWinAttnBc * head_dim;

    for (int k_start = 0; k_start < win_n; k_start += kWinAttnBc) {
        const int rem = win_n - k_start;
        const int tile_len = rem < kWinAttnBc ? rem : kWinAttnBc;

        for (int idx = tid; idx < tile_elems; idx += kWinAttnWarps * kWarpSize) {
            const int j = idx / head_dim;
            const int d = idx % head_dim;
            if (j < tile_len) {
                const int64_t tok = k_start + j;
                const int64_t base_qkv = (static_cast<int64_t>(bw) * win_n + tok) * 3;
                k_tile[idx] = load_f32(qkv[(base_qkv + 1) * c + h_off + d]);
                v_tile[idx] = load_f32(qkv[(base_qkv + 2) * c + h_off + d]);
            } else {
                k_tile[idx] = 0.0f;
                v_tile[idx] = 0.0f;
            }
        }
        __syncthreads();

        if (q_valid) {
            float my_score = -INFINITY;
            for (int j = 0; j < tile_len; ++j) {
                const float* k_row = k_tile + j * head_dim;
                float dot = 0.0f;
                for (int r = 0; r < elems_per_lane; ++r) {
                    const int d = lane + r * kWarpSize;
                    if (d < head_dim) {
                        dot = fmaf(q_reg[r], k_row[d], dot);
                    }
                }
                dot = warp_reduce_sum(dot);
                if (lane == j) {
                    const int j_abs = k_start + j;
                    const int jh = j_abs / w_sp;
                    const int jw = j_abs % w_sp;
                    float s = dot;
                    if (rpb_table != nullptr) {
                        const int rh = ih - jh + (h_sp - 1);
                        const int rw = iw - jw + (w_sp - 1);
                        s += rpb_table[(rh * rpb_stride + rw) * num_heads + head];
                    }
                    if (has_shift) {
                        const int label_j =
                            shift_region_1d(wy * h_sp + jh, hp, h_sp, shift_h) * 3
                            + shift_region_1d(wx * w_sp + jw, wp, w_sp, shift_w);
                        if (label_i != label_j) {
                            s += -100.0f;
                        }
                    }
                    my_score = s;
                }
            }

            const float m_tile = warp_reduce_max(my_score);
            const float m_new = fmaxf(m_i, m_tile);
            const float alpha =
                (m_i == -INFINITY || m_new == -INFINITY) ? 0.0f : expf(m_i - m_new);
            const float p_lane =
                (lane < tile_len && m_new > -INFINITY) ? expf(my_score - m_new) : 0.0f;
            const float l_tile = warp_reduce_sum(p_lane);

            for (int r = 0; r < elems_per_lane; ++r) {
                acc[r] *= alpha;
            }
            for (int j = 0; j < tile_len; ++j) {
                const float pj = __shfl_sync(0xffffffffu, p_lane, j);
                const float* v_row = v_tile + j * head_dim;
                for (int r = 0; r < elems_per_lane; ++r) {
                    const int d = lane + r * kWarpSize;
                    if (d < head_dim) {
                        acc[r] = fmaf(pj, v_row[d], acc[r]);
                    }
                }
            }

            l_i = l_i * alpha + l_tile;
            m_i = m_new;
        }
        __syncthreads();
    }

    if (q_valid) {
        const float inv_l = (l_i > 0.0f) ? __fdiv_rn(1.0f, l_i) : 0.0f;
        T* o_row = out + (static_cast<int64_t>(bw) * win_n + q_idx) * c + h_off;
        for (int r = 0; r < elems_per_lane; ++r) {
            const int d = lane + r * kWarpSize;
            if (d < head_dim) {
                o_row[d] = store_f32<T>(acc[r] * inv_l);
            }
        }
    }
}

template <typename T>
__global__ void window_partition_kernel(
    const T* __restrict__ src,
    T* __restrict__ dst,
    int batch,
    int h,
    int w,
    int hp,
    int wp,
    int c,
    int h_sp,
    int w_sp,
    int shift_h,
    int shift_w) {
    const int n_wy = hp / h_sp;
    const int n_wx = wp / w_sp;
    const int n_w = n_wy * n_wx;
    const int win_n = h_sp * w_sp;
    const int64_t total = static_cast<int64_t>(batch) * n_w * win_n * c;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const int ci = static_cast<int>(idx % c);
    int64_t tmp = idx / c;
    const int tok = static_cast<int>(tmp % win_n);
    tmp /= win_n;
    const int w_idx = static_cast<int>(tmp % n_w);
    const int b = static_cast<int>(tmp / n_w);

    const int ly = tok / w_sp;
    const int lx = tok % w_sp;
    const int wy = w_idx / n_wx;
    const int wx = w_idx % n_wx;

    const int gy = wy * h_sp + ly;
    const int gx = wx * w_sp + lx;
    const int sy = (gy + shift_h) % hp;
    const int sx = (gx + shift_w) % wp;

    if (sy < h && sx < w) {
        dst[idx] = src[((static_cast<int64_t>(b) * h + sy) * w + sx) * c + ci];
    } else {
        dst[idx] = store_f32<T>(0.0f);
    }
}

template <typename T>
__global__ void window_reverse_kernel(
    const T* __restrict__ src,
    T* __restrict__ dst,
    int batch,
    int h,
    int w,
    int hp,
    int wp,
    int c,
    int h_sp,
    int w_sp,
    int shift_h,
    int shift_w) {
    const int n_wy = hp / h_sp;
    const int n_wx = wp / w_sp;
    const int n_w = n_wy * n_wx;
    const int win_n = h_sp * w_sp;
    const int64_t total = static_cast<int64_t>(batch) * h * w * c;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const int ci = static_cast<int>(idx % c);
    int64_t tmp = idx / c;
    const int ox = static_cast<int>(tmp % w);
    tmp /= w;
    const int oy = static_cast<int>(tmp % h);
    const int b = static_cast<int>(tmp / h);

    const int sh_mod = shift_h % hp;
    const int sw_mod = shift_w % wp;
    const int gy = (oy + hp - sh_mod) % hp;
    const int gx = (ox + wp - sw_mod) % wp;

    const int wy = gy / h_sp;
    const int ly = gy % h_sp;
    const int wx = gx / w_sp;
    const int lx = gx % w_sp;

    const int w_idx = wy * n_wx + wx;
    const int tok = ly * w_sp + lx;
    dst[idx] = src[((static_cast<int64_t>(b) * n_w + w_idx) * win_n + tok) * c + ci];
}

}  // namespace

extern "C" {

STRASSEN_EXPORT int window_attention_bf16(
    const void* qkv,
    const float* rpb_table,
    void* out,
    int b_win,
    int num_heads,
    int head_dim,
    int h_sp,
    int w_sp,
    int hp,
    int wp,
    int shift_h,
    int shift_w,
    float scale,
    cudaStream_t stream) {
    if (b_win <= 0 || num_heads <= 0 || head_dim <= 0
        || head_dim > kWinAttnMaxHeadDim
        || h_sp <= 0 || w_sp <= 0 || hp <= 0 || wp <= 0
        || (hp % h_sp) != 0 || (wp % w_sp) != 0 || shift_h < 0 || shift_w < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int win_n = h_sp * w_sp;
    const float eff_scale = scale > 0.0f ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    const dim3 grid(
        static_cast<unsigned int>(b_win),
        static_cast<unsigned int>(num_heads),
        static_cast<unsigned int>((win_n + kWinAttnWarps - 1) / kWinAttnWarps));
    const dim3 block(kWinAttnWarps * kWarpSize, 1, 1);
    const size_t smem_bytes =
        2 * static_cast<size_t>(kWinAttnBc) * static_cast<size_t>(head_dim) * sizeof(float);
    window_attention_kernel<__nv_bfloat16><<<grid, block, smem_bytes, stream>>>(
        static_cast<const __nv_bfloat16*>(qkv),
        rpb_table,
        static_cast<__nv_bfloat16*>(out),
        num_heads, head_dim, h_sp, w_sp, hp, wp, shift_h, shift_w, eff_scale);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int window_attention_f32(
    const void* qkv,
    const float* rpb_table,
    void* out,
    int b_win,
    int num_heads,
    int head_dim,
    int h_sp,
    int w_sp,
    int hp,
    int wp,
    int shift_h,
    int shift_w,
    float scale,
    cudaStream_t stream) {
    if (b_win <= 0 || num_heads <= 0 || head_dim <= 0
        || head_dim > kWinAttnMaxHeadDim
        || h_sp <= 0 || w_sp <= 0 || hp <= 0 || wp <= 0
        || (hp % h_sp) != 0 || (wp % w_sp) != 0 || shift_h < 0 || shift_w < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int win_n = h_sp * w_sp;
    const float eff_scale = scale > 0.0f ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    const dim3 grid(
        static_cast<unsigned int>(b_win),
        static_cast<unsigned int>(num_heads),
        static_cast<unsigned int>((win_n + kWinAttnWarps - 1) / kWinAttnWarps));
    const dim3 block(kWinAttnWarps * kWarpSize, 1, 1);
    const size_t smem_bytes =
        2 * static_cast<size_t>(kWinAttnBc) * static_cast<size_t>(head_dim) * sizeof(float);
    window_attention_kernel<float><<<grid, block, smem_bytes, stream>>>(
        static_cast<const float*>(qkv),
        rpb_table,
        static_cast<float*>(out),
        num_heads, head_dim, h_sp, w_sp, hp, wp, shift_h, shift_w, eff_scale);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int window_partition_bf16(
    const void* src,
    void* dst,
    int batch,
    int h,
    int w,
    int hp,
    int wp,
    int c,
    int h_sp,
    int w_sp,
    int shift_h,
    int shift_w,
    cudaStream_t stream) {
    if (batch <= 0 || h <= 0 || w <= 0 || hp < h || wp < w || c <= 0
        || h_sp <= 0 || w_sp <= 0 || (hp % h_sp) != 0 || (wp % w_sp) != 0
        || shift_h < 0 || shift_w < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = static_cast<int64_t>(batch) * hp * wp * c;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    window_partition_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src),
        static_cast<__nv_bfloat16*>(dst),
        batch, h, w, hp, wp, c, h_sp, w_sp, shift_h, shift_w);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int window_partition_f32(
    const void* src,
    void* dst,
    int batch,
    int h,
    int w,
    int hp,
    int wp,
    int c,
    int h_sp,
    int w_sp,
    int shift_h,
    int shift_w,
    cudaStream_t stream) {
    if (batch <= 0 || h <= 0 || w <= 0 || hp < h || wp < w || c <= 0
        || h_sp <= 0 || w_sp <= 0 || (hp % h_sp) != 0 || (wp % w_sp) != 0
        || shift_h < 0 || shift_w < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = static_cast<int64_t>(batch) * hp * wp * c;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    window_partition_kernel<float><<<blocks, kThreads, 0, stream>>>(
        static_cast<const float*>(src),
        static_cast<float*>(dst),
        batch, h, w, hp, wp, c, h_sp, w_sp, shift_h, shift_w);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int window_reverse_bf16(
    const void* src,
    void* dst,
    int batch,
    int h,
    int w,
    int hp,
    int wp,
    int c,
    int h_sp,
    int w_sp,
    int shift_h,
    int shift_w,
    cudaStream_t stream) {
    if (batch <= 0 || h <= 0 || w <= 0 || hp < h || wp < w || c <= 0
        || h_sp <= 0 || w_sp <= 0 || (hp % h_sp) != 0 || (wp % w_sp) != 0
        || shift_h < 0 || shift_w < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = static_cast<int64_t>(batch) * h * w * c;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    window_reverse_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src),
        static_cast<__nv_bfloat16*>(dst),
        batch, h, w, hp, wp, c, h_sp, w_sp, shift_h, shift_w);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int window_reverse_f32(
    const void* src,
    void* dst,
    int batch,
    int h,
    int w,
    int hp,
    int wp,
    int c,
    int h_sp,
    int w_sp,
    int shift_h,
    int shift_w,
    cudaStream_t stream) {
    if (batch <= 0 || h <= 0 || w <= 0 || hp < h || wp < w || c <= 0
        || h_sp <= 0 || w_sp <= 0 || (hp % h_sp) != 0 || (wp % w_sp) != 0
        || shift_h < 0 || shift_w < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = static_cast<int64_t>(batch) * h * w * c;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    window_reverse_kernel<float><<<blocks, kThreads, 0, stream>>>(
        static_cast<const float*>(src),
        static_cast<float*>(dst),
        batch, h, w, hp, wp, c, h_sp, w_sp, shift_h, shift_w);
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
