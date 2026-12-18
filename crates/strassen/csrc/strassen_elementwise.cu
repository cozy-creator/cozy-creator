// SPDX-License-Identifier: Apache-2.0
// Pure CUDA Runtime BF16 elementwise, normalization, 4D RoPE, online-softmax tiled SDPA,
// and rectified-flow Euler kernels for `strassen` (xs-232 Slice 2).
//
// Zero Python, zero PyTorch, zero Triton headers — compiles cleanly with plain `nvcc`:
//   nvcc -arch=sm_89 --shared -Xcompiler -fPIC -O3 strassen_elementwise.cu -o libstrassen_kernels_sm89.so
//
// Numerical policy:
// - All reductions (RMSNorm, LayerNorm/AdaLN, Flash SDPA online softmax) accumulate in exact
//   IEEE-754 float32 without `--use_fast_math`, rounding outputs to BF16 via `__float2bfloat16_rn`.
// - SwiGLU (`strassen_silu_mul_bf16`) supports both Diffusers Flux2SwiGLU `[up | gate]` (`gate_first=0`,
//   computing `bf16(bf16(silu(gate)) * up)`) and `[gate | up]` (`gate_first=1`) plus arbitrary
//   row strides so FLUX.2 single-stream `[S, 3*D + 2*FF] -> [S, D + FF]` runs zero-copy.
// - Rectified-flow Euler (`strassen_euler_step_bf16`) matches `packages/flux-2/flux_2/model.py`
//   and `strassen::scheduler::euler_step_flux2_bf16` bit-for-bit.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#ifdef _WIN32
#define STRASSEN_EXPORT __declspec(dllexport)
#else
#define STRASSEN_EXPORT __attribute__((visibility("default")))
#endif

namespace strassen {
namespace {

constexpr int kWarpSize = 32;

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float v) {
    return __float2bfloat16_rn(v);
}

template <typename T>
__device__ __forceinline__ float load_f32(T v);

template <>
__device__ __forceinline__ float load_f32<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <>
__device__ __forceinline__ float load_f32<__half>(__half v) {
    return __half2float(v);
}

template <typename T>
__device__ __forceinline__ T store_f32(float v);

template <>
__device__ __forceinline__ __nv_bfloat16 store_f32<__nv_bfloat16>(float v) {
    return __float2bfloat16_rn(v);
}

template <>
__device__ __forceinline__ __half store_f32<__half>(float v) {
    return __float2half_rn(v);
}

template <typename T2>
__device__ __forceinline__ float low_to_f32(T2 v);

template <>
__device__ __forceinline__ float low_to_f32<__nv_bfloat162>(__nv_bfloat162 v) {
    return __low2float(v);
}

template <>
__device__ __forceinline__ float low_to_f32<__half2>(__half2 v) {
    return __low2float(v);
}

template <typename T2>
__device__ __forceinline__ float high_to_f32(T2 v);

template <>
__device__ __forceinline__ float high_to_f32<__nv_bfloat162>(__nv_bfloat162 v) {
    return __high2float(v);
}

template <>
__device__ __forceinline__ float high_to_f32<__half2>(__half2 v) {
    return __high2float(v);
}

template <typename T2>
__device__ __forceinline__ T2 pack_f32_pair(float a, float b);

template <>
__device__ __forceinline__ __nv_bfloat162 pack_f32_pair<__nv_bfloat162>(float a, float b) {
    return __floats2bfloat162_rn(a, b);
}

template <>
__device__ __forceinline__ __half2 pack_f32_pair<__half2>(float a, float b) {
    return __floats2half2_rn(a, b);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) {
        smem[warp] = val;
    }
    __syncthreads();
    if (warp == 0) {
        float total = (lane < num_warps) ? smem[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) {
            smem[0] = total;
        }
    }
    __syncthreads();
    const float result = smem[0];
    __syncthreads();
    return result;
}

__device__ __forceinline__ float block_reduce_max(float val, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;
    val = warp_reduce_max(val);
    if (lane == 0) {
        smem[warp] = val;
    }
    __syncthreads();
    if (warp == 0) {
        float m = (lane < num_warps) ? smem[lane] : -INFINITY;
        m = warp_reduce_max(m);
        if (lane == 0) {
            smem[0] = m;
        }
    }
    __syncthreads();
    const float result = smem[0];
    __syncthreads();
    return result;
}

// ============================================================================
// 1. RMSNorm (contiguous [rows, dim] and strided head-wise [tokens, heads, head_dim])
// ============================================================================

// Fast 1-warp-per-row RMSNorm for small dims (e.g. FLUX.2 Q/K head_dim = 128).
template <typename T, int kWarpsPerBlock>
__global__ void __launch_bounds__(kWarpsPerBlock * kWarpSize) rms_norm_warp_kernel(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    T* __restrict__ out,
    int64_t rows,
    int dim,
    int heads,
    int64_t token_stride,
    float eps) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
    if (row >= rows) {
        return;
    }
    const int64_t tok = row / heads;
    const int head = static_cast<int>(row % heads);
    const int64_t base = tok * token_stride + static_cast<int64_t>(head) * dim;
    const T* row_in = x + base;
    T* row_out = out + base;

    float sum_sq = 0.0f;
    for (int c = lane; c < dim; c += kWarpSize) {
        const float v = load_f32<T>(row_in[c]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = warp_reduce_sum(sum_sq);
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(dim) + eps);

    for (int c = lane; c < dim; c += kWarpSize) {
        const float v = load_f32<T>(row_in[c]);
        const float w = weight != nullptr ? load_f32<T>(weight[c]) : 1.0f;
        row_out[c] = store_f32<T>(v * inv_rms * w);
    }
}

// General 1-block-per-row RMSNorm for arbitrary hidden dims (e.g. 3072, 4096, 6144).
template <typename T>
__global__ void __launch_bounds__(256) rms_norm_block_kernel(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    T* __restrict__ out,
    int64_t rows,
    int dim,
    float eps) {
    __shared__ float smem[32];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const T* row_in = x + row * dim;
    T* row_out = out + row * dim;

    float sum_sq = 0.0f;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        const float v = load_f32<T>(row_in[c]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = block_reduce_sum(sum_sq, smem);
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(dim) + eps);

    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        const float v = load_f32<T>(row_in[c]);
        const float w = weight != nullptr ? load_f32<T>(weight[c]) : 1.0f;
        row_out[c] = store_f32<T>(v * inv_rms * w);
    }
}

// ============================================================================
// 2. Fused LayerNorm(elementwise_affine=False) + AdaLN Modulation
//    y = norm(x) * (1 + scale) + shift
// ============================================================================

__global__ void adaln_modulate_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ shift,
    const __nv_bfloat16* __restrict__ scale,
    __nv_bfloat16* __restrict__ out,
    int64_t rows,
    int dim,
    int64_t rows_per_batch,
    float eps) {
    __shared__ float smem[32];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const __nv_bfloat16* row_in = x + row * dim;
    __nv_bfloat16* row_out = out + row * dim;
    const int64_t mod_row = rows_per_batch > 0 ? (row / rows_per_batch) : 0;
    const __nv_bfloat16* shift_row = shift != nullptr ? (shift + mod_row * dim) : nullptr;
    const __nv_bfloat16* scale_row = scale != nullptr ? (scale + mod_row * dim) : nullptr;

    // Pass 1: exact mean in float32.
    float sum = 0.0f;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        sum += bf16_to_f32(row_in[c]);
    }
    const float mean = block_reduce_sum(sum, smem) / static_cast<float>(dim);

    // Pass 2: centered variance in float32 (avoids catastrophic cancellation).
    float var_sum = 0.0f;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        const float d = bf16_to_f32(row_in[c]) - mean;
        var_sum = fmaf(d, d, var_sum);
    }
    const float inv_std = rsqrtf(block_reduce_sum(var_sum, smem) / static_cast<float>(dim) + eps);

    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        const float norm = (bf16_to_f32(row_in[c]) - mean) * inv_std;
        const float sc = scale_row != nullptr ? (1.0f + bf16_to_f32(scale_row[c])) : 1.0f;
        const float sh = shift_row != nullptr ? bf16_to_f32(shift_row[c]) : 0.0f;
        row_out[c] = f32_to_bf16(fmaf(norm, sc, sh));
    }
}

// ============================================================================
// 3. Gated Residual: x += gate * sub  (if gate == nullptr, x += sub)
// ============================================================================

template <typename T>
__global__ void __launch_bounds__(256) gated_residual_kernel(
    T* __restrict__ x,
    const T* __restrict__ sub,
    const T* __restrict__ gate,
    int64_t rows,
    int dim,
    int64_t rows_per_batch) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = rows * dim;
    if (idx >= total) {
        return;
    }
    const int64_t row = idx / dim;
    const int col = static_cast<int>(idx % dim);
    const float xv = load_f32<T>(x[idx]);
    const float sv = load_f32<T>(sub[idx]);
    float gv = 1.0f;
    if (gate != nullptr) {
        const int64_t g_row = rows_per_batch > 0 ? (row / rows_per_batch) : 0;
        gv = load_f32<T>(gate[g_row * dim + col]);
    }
    x[idx] = store_f32<T>(fmaf(gv, sv, xv));
}

// ============================================================================
// 4. SiLU and SwiGLU (`silu(gate) * up`) with optional arbitrary row strides
// ============================================================================

template <typename T>
__global__ void __launch_bounds__(256) silu_kernel(
    const T* __restrict__ x,
    T* __restrict__ out,
    int64_t count) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }
    const float v = load_f32<T>(x[idx]);
    const float s = __fdiv_rn(v, 1.0f + expf(-v));
    out[idx] = store_f32<T>(s);
}

__global__ void silu_mul_kernel(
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

// ============================================================================
// 5. 4D RoPE (BFL FLUX.2 interleaved or split-half) on Q and optional K
// ============================================================================

__device__ __forceinline__ void apply_rope_pair(
    __nv_bfloat16* row,
    int pair,
    int half_dim,
    float c,
    float s,
    int interleaved) {
    const int i0 = interleaved != 0 ? (2 * pair) : pair;
    const int i1 = interleaved != 0 ? (2 * pair + 1) : (pair + half_dim);
    const float x0 = bf16_to_f32(row[i0]);
    const float x1 = bf16_to_f32(row[i1]);
    const float y0 = x0 * c - x1 * s;
    const float y1 = x0 * s + x1 * c;
    row[i0] = f32_to_bf16(y0);
    row[i1] = f32_to_bf16(y1);
}

__global__ void rope_4d_kernel(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    int batch,
    int seq,
    int heads,
    int head_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int interleaved) {
    const int half_dim = head_dim >> 1;
    const int64_t total_pairs = static_cast<int64_t>(batch) * seq * heads * half_dim;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) {
        return;
    }
    const int pair = static_cast<int>(idx % half_dim);
    int64_t tmp = idx / half_dim;
    const int head = static_cast<int>(tmp % heads);
    tmp /= heads;
    const int s = static_cast<int>(tmp % seq);
    const int b = static_cast<int>(tmp / seq);

    const float c = cos_table[static_cast<int64_t>(s) * half_dim + pair];
    const float sv = sin_table[static_cast<int64_t>(s) * half_dim + pair];

    const int64_t q_base = (static_cast<int64_t>(b) * seq + s) * q_seq_stride
                           + static_cast<int64_t>(head) * head_dim;
    apply_rope_pair(q + q_base, pair, half_dim, c, sv, interleaved);

    if (k != nullptr) {
        const int64_t k_base = (static_cast<int64_t>(b) * seq + s) * k_seq_stride
                               + static_cast<int64_t>(head) * head_dim;
        apply_rope_pair(k + k_base, pair, half_dim, c, sv, interleaved);
    }
}

// ============================================================================
// 6. Tiled Online-Softmax FlashAttention-Style BF16 SDPA (Zero O(N^2) VRAM)
// ============================================================================

constexpr int kFlashWarps = 4;     // 4 query rows per CTA (128 threads)
constexpr int kFlashBc = 32;       // 32 K/V tokens per shared-memory tile
constexpr int kFlashMaxHeadDim = 256;
constexpr int kFlashMaxPerLane = kFlashMaxHeadDim / kWarpSize;

// Grid:  (ceil(seq_q / kFlashWarps), heads, batch)
// Block: (kFlashWarps * 32, 1, 1)
// Shared memory: 2 * kFlashBc * head_dim * sizeof(__nv_bfloat16)
// (16 KiB for head_dim=128 -> high occupancy on SM89/RTX 4090).
template <typename T>
__global__ void __launch_bounds__(kFlashWarps * kWarpSize) flash_sdpa_scalar_kernel(
    const T* __restrict__ q,
    const T* __restrict__ k,
    const T* __restrict__ v,
    T* __restrict__ out,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int64_t v_seq_stride,
    int64_t o_seq_stride,
    float scale) {
    extern __shared__ uint16_t smem_kv_raw[];
    T* k_tile = reinterpret_cast<T*>(smem_kv_raw);
    T* v_tile = k_tile + kFlashBc * head_dim;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int q_idx = blockIdx.x * kFlashWarps + warp;
    const int head = blockIdx.y;
    const int b = blockIdx.z;

    const int elems_per_lane = (head_dim + kWarpSize - 1) / kWarpSize;
    float q_reg[kFlashMaxPerLane];
    float acc[kFlashMaxPerLane];

#pragma unroll
    for (int r = 0; r < kFlashMaxPerLane; ++r) {
        q_reg[r] = 0.0f;
        acc[r] = 0.0f;
    }

    const bool q_valid = q_idx < seq_q;
    if (q_valid) {
        const T* q_row =
            q + (static_cast<int64_t>(b) * seq_q + q_idx) * q_seq_stride
              + static_cast<int64_t>(head) * head_dim;
        for (int r = 0; r < elems_per_lane; ++r) {
            const int d = lane + r * kWarpSize;
            if (d < head_dim) {
                q_reg[r] = load_f32<T>(q_row[d]) * scale;
            }
        }
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;

    const int64_t kv_batch_k = static_cast<int64_t>(b) * seq_k * k_seq_stride
                               + static_cast<int64_t>(head) * head_dim;
    const int64_t kv_batch_v = static_cast<int64_t>(b) * seq_k * v_seq_stride
                               + static_cast<int64_t>(head) * head_dim;
    const int tile_elems = kFlashBc * head_dim;

    for (int k_start = 0; k_start < seq_k; k_start += kFlashBc) {
        const int rem = seq_k - k_start;
        const int tile_len = rem < kFlashBc ? rem : kFlashBc;

        // Cooperative coalesced load of K_tile and V_tile [kFlashBc, head_dim] into shared memory.
        for (int idx = tid; idx < tile_elems; idx += kFlashWarps * kWarpSize) {
            const int j = idx / head_dim;
            const int d = idx % head_dim;
            if (j < tile_len) {
                const int64_t tok = k_start + j;
                k_tile[idx] = k[kv_batch_k + tok * k_seq_stride + d];
                v_tile[idx] = v[kv_batch_v + tok * v_seq_stride + d];
            } else {
                k_tile[idx] = store_f32<T>(0.0f);
                v_tile[idx] = store_f32<T>(0.0f);
            }
        }
        __syncthreads();

        if (q_valid) {
            // Compute Q_i . K_j for j = 0..tile_len-1; lane j retains score s_j in `my_score`.
            float my_score = -INFINITY;
            for (int j = 0; j < tile_len; ++j) {
                const T* k_row = k_tile + j * head_dim;
                float dot = 0.0f;
                for (int r = 0; r < elems_per_lane; ++r) {
                    const int d = lane + r * kWarpSize;
                    if (d < head_dim) {
                        dot = fmaf(q_reg[r], load_f32<T>(k_row[d]), dot);
                    }
                }
                dot = warp_reduce_sum(dot);
                if (lane == j) {
                    my_score = dot;
                }
            }

            // Online softmax update across the tile (exact float32).
            const float m_tile = warp_reduce_max(my_score);
            const float m_new = fmaxf(m_i, m_tile);
            const float alpha = (m_i == -INFINITY || m_new == -INFINITY) ? 0.0f : expf(m_i - m_new);
            const float p_lane =
                (lane < tile_len && m_new > -INFINITY) ? expf(my_score - m_new) : 0.0f;
            const float l_tile = warp_reduce_sum(p_lane);

            for (int r = 0; r < elems_per_lane; ++r) {
                acc[r] *= alpha;
            }
            for (int j = 0; j < tile_len; ++j) {
                const float pj = __shfl_sync(0xffffffffu, p_lane, j);
                const T* v_row = v_tile + j * head_dim;
                for (int r = 0; r < elems_per_lane; ++r) {
                    const int d = lane + r * kWarpSize;
                    if (d < head_dim) {
                        acc[r] = fmaf(pj, load_f32<T>(v_row[d]), acc[r]);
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
        T* o_row =
            out + (static_cast<int64_t>(b) * seq_q + q_idx) * o_seq_stride
                + static_cast<int64_t>(head) * head_dim;
        for (int r = 0; r < elems_per_lane; ++r) {
            const int d = lane + r * kWarpSize;
            if (d < head_dim) {
                o_row[d] = store_f32<T>(acc[r] * inv_l);
            }
        }
    }
}

// ============================================================================
// 6b. SM80+ High-Occupancy PTX MMA FlashAttention-2 BF16 SDPA (head_dim == 128)
//     Br = 64 (4 warps x 16 rows), Bc = 64, D = 128.
//     - Native `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` Tensor Cores
//     - `ldmatrix.sync.aligned.m8n8.x4(.trans)` with 128B XOR swizzle (zero bank conflicts)
//     - Overlapped `cp.async.cg.shared.global` double-buffering of K and V
//     - Q, S, P, and FP32 O_acc live 100% in registers across the entire K/V loop
//     - Online softmax runs in-register per 4-thread quad (2 shuffles, zero smem roundtrip)
//     - Exactly 32 KiB dynamic shared memory (<= 48 KiB -> zero cudaFuncSetAttribute,
//       3 CTAs/SM on SM89, 100% CUDA Graph capture safe across SM80/86/89/90/100/103/120).
// ============================================================================

constexpr int kFaWarps = 4;              // 4 warps = 128 threads per CTA
constexpr int kFaBr = kFaWarps * 16;     // 64 query rows per CTA (16 rows/warp)
constexpr int kFaBc = 64;                // 64 K/V tokens per tile
constexpr int kFaD = 128;                // FLUX.2 head_dim = 128
constexpr size_t kFaSmemBytes =
    2 * static_cast<size_t>(kFaBc) * kFaD * sizeof(__nv_bfloat16);  // k_smem (16 KiB) + v_smem (16 KiB) = 32 KiB

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// 128B-bank-conflict-free XOR swizzle on 8-bf16 (16-byte) chunks for [rows, 128] bf16 tiles.
__device__ __forceinline__ int fa_swiz_idx(int row, int col) {
    return (row << 7) | (col ^ ((row & 7) << 3));
}

__device__ __forceinline__ void fa_cp_async_cg_16(uint32_t smem_addr, const void* gmem_ptr) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void fa_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

__device__ __forceinline__ void fa_cp_async_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::);
}

__device__ __forceinline__ void fa_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

__device__ __forceinline__ void fa_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

__device__ __forceinline__ void fa_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t fa_pack_bf16x2(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ float fa_fast_exp(float x) {
    // Hardware SFU EX2.APPROX.FTZ.F32: max relative error < 5e-7 (~16,000x finer than BF16),
    // matching FlashAttention-2's exact softmax throughput.
    float y;
    const float scaled = x * 1.4426950408889634074f;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(scaled));
    return y;
}

__device__ __forceinline__ void fa_cp_async_tile_64x128(
    __nv_bfloat16* __restrict__ smem_dst,
    const __nv_bfloat16* __restrict__ gmem_base,
    int row_start,
    int max_rows,
    int64_t row_stride,
    int tid) {
    // 64 rows x 16 (16-byte) chunks = 1024 chunks; 128 threads -> 8 chunks/thread.
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int chunk = tid + i * (kFaWarps * kWarpSize);
        const int r = chunk >> 4;
        const int c = chunk & 15;
        const int col = c << 3;
        __nv_bfloat16* dst = smem_dst + fa_swiz_idx(r, col);
        const int g_row = row_start + r;
        if (g_row < max_rows) {
            const __nv_bfloat16* src = gmem_base + static_cast<int64_t>(g_row) * row_stride + col;
            const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
            fa_cp_async_cg_16(smem_addr, src);
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__global__ void __launch_bounds__(kFaWarps * kWarpSize, 2) flash_sdpa_bf16_mma_128_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ out,
    int heads,
    int seq_q,
    int seq_k,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int64_t v_seq_stride,
    int64_t o_seq_stride,
    float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __nv_bfloat16 smem_fa[];
    __nv_bfloat16* k_smem = smem_fa;                    // [64, 128] bf16 (16 KiB)
    __nv_bfloat16* v_smem = smem_fa + kFaBc * kFaD;     // [64, 128] bf16 (16 KiB)

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int group_id = lane >> 2;      // 0..7 -> owns rows group_id and group_id + 8
    const int tid_in_group = lane & 3;   // 0..3 -> owns cols 2*tid_in_group and 2*tid_in_group + 1

    const int q_block_start = blockIdx.x * kFaBr;
    const int head = blockIdx.y;
    const int b = blockIdx.z;

    const __nv_bfloat16* q_head =
        q + static_cast<int64_t>(b) * seq_q * q_seq_stride + static_cast<int64_t>(head) * kFaD;
    const __nv_bfloat16* k_head =
        k + static_cast<int64_t>(b) * seq_k * k_seq_stride + static_cast<int64_t>(head) * kFaD;
    const __nv_bfloat16* v_head =
        v + static_cast<int64_t>(b) * seq_k * v_seq_stride + static_cast<int64_t>(head) * kFaD;
    __nv_bfloat16* o_head =
        out + static_cast<int64_t>(b) * seq_q * o_seq_stride + static_cast<int64_t>(head) * kFaD;

    // 1. Load Q[64, 128] into k_smem via cp.async, then permanently into per-warp registers q_reg[8][4].
    fa_cp_async_tile_64x128(k_smem, q_head, q_block_start, seq_q, q_seq_stride, tid);
    fa_cp_async_commit();
    fa_cp_async_wait_all();
    __syncthreads();

    uint32_t q_reg[8][4];
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        const int qr = warp * 16 + (lane & 15);
        const int qc = kt * 16 + ((lane >> 4) << 3);
        const uint32_t q_addr =
            static_cast<uint32_t>(__cvta_generic_to_shared(k_smem + fa_swiz_idx(qr, qc)));
        fa_ldmatrix_x4(q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], q_addr);
    }
    __syncthreads();

    // 2. Initialize register-resident FP32 output accumulator O[16, 128] and online softmax state.
    float o_acc[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f;
        o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f;
        o_acc[dt][3] = 0.0f;
    }
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

    // 3. Prologue: prefetch K_0[64, 128] into k_smem.
    fa_cp_async_tile_64x128(k_smem, k_head, 0, seq_k, k_seq_stride, tid);
    fa_cp_async_commit();
    fa_cp_async_wait_all();
    __syncthreads();

    // 4. Pipelined K/V loop: overlap V_t DMA with Q@K_t^T + softmax, and K_{t+1} DMA with P@V_t.
    for (int k_start = 0; k_start < seq_k; k_start += kFaBc) {
        // 4a. Start async DMA of V_t[64, 128] into v_smem while Tensor Cores compute S = Q @ K_t^T.
        fa_cp_async_tile_64x128(v_smem, v_head, k_start, seq_k, v_seq_stride, tid);
        fa_cp_async_commit();

        // 4b. S[16, 64] = Q[16, 128] @ K_t[64, 128]^T via 8 x m16n8k16 MMA tiles.
        float s_acc[8][4];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s_acc[nt][0] = 0.0f;
            s_acc[nt][1] = 0.0f;
            s_acc[nt][2] = 0.0f;
            s_acc[nt][3] = 0.0f;
        }
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int kc = kt * 16 + (((lane >> 3) & 1) << 3);
#pragma unroll
            for (int nt2 = 0; nt2 < 4; ++nt2) {
                const int kr = nt2 * 16 + ((lane >> 4) << 3) + (lane & 7);
                const uint32_t k_addr =
                    static_cast<uint32_t>(__cvta_generic_to_shared(k_smem + fa_swiz_idx(kr, kc)));
                uint32_t kb0, kb1, kb2, kb3;
                fa_ldmatrix_x4(kb0, kb1, kb2, kb3, k_addr);
                fa_mma_m16n8k16_bf16(
                    s_acc[nt2 * 2][0], s_acc[nt2 * 2][1], s_acc[nt2 * 2][2], s_acc[nt2 * 2][3],
                    q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], kb0, kb1);
                fa_mma_m16n8k16_bf16(
                    s_acc[nt2 * 2 + 1][0], s_acc[nt2 * 2 + 1][1], s_acc[nt2 * 2 + 1][2],
                    s_acc[nt2 * 2 + 1][3], q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3],
                    kb2, kb3);
            }
        }

        // 4c. Scale + tail masking + in-register FP32 online softmax (4-thread quad reduction).
        float m_tile0 = -INFINITY;
        float m_tile1 = -INFINITY;
        const bool partial_tile = (k_start + kFaBc) > seq_k;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            if (partial_tile) {
                const int c0 = k_start + nt * 8 + tid_in_group * 2;
                s_acc[nt][0] = (c0 < seq_k) ? (s_acc[nt][0] * scale) : -INFINITY;
                s_acc[nt][1] = ((c0 + 1) < seq_k) ? (s_acc[nt][1] * scale) : -INFINITY;
                s_acc[nt][2] = (c0 < seq_k) ? (s_acc[nt][2] * scale) : -INFINITY;
                s_acc[nt][3] = ((c0 + 1) < seq_k) ? (s_acc[nt][3] * scale) : -INFINITY;
            } else {
                s_acc[nt][0] *= scale;
                s_acc[nt][1] *= scale;
                s_acc[nt][2] *= scale;
                s_acc[nt][3] *= scale;
            }
            m_tile0 = fmaxf(m_tile0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            m_tile1 = fmaxf(m_tile1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 1));
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 2));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 1));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 2));

        const float m_new0 = fmaxf(m0, m_tile0);
        const float m_new1 = fmaxf(m1, m_tile1);
        const float alpha0 =
            (m0 == -INFINITY || m_new0 == -INFINITY) ? 0.0f : fa_fast_exp(m0 - m_new0);
        const float alpha1 =
            (m1 == -INFINITY || m_new1 == -INFINITY) ? 0.0f : fa_fast_exp(m1 - m_new1);

        if (k_start > 0) {
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= alpha0;
                o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1;
                o_acc[dt][3] *= alpha1;
            }
        }

        // Compute P = exp(S - m_new), sum row denominators, and pack P directly into MMA A-regs.
        float l_tile0 = 0.0f;
        float l_tile1 = 0.0f;
        uint32_t p_reg[4][4];
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int nt0 = kt * 2;
            const int nt1 = kt * 2 + 1;
            const float p00 =
                (m_new0 > -INFINITY && s_acc[nt0][0] > -INFINITY)
                    ? fa_fast_exp(s_acc[nt0][0] - m_new0)
                    : 0.0f;
            const float p01 =
                (m_new0 > -INFINITY && s_acc[nt0][1] > -INFINITY)
                    ? fa_fast_exp(s_acc[nt0][1] - m_new0)
                    : 0.0f;
            const float p10 =
                (m_new1 > -INFINITY && s_acc[nt0][2] > -INFINITY)
                    ? fa_fast_exp(s_acc[nt0][2] - m_new1)
                    : 0.0f;
            const float p11 =
                (m_new1 > -INFINITY && s_acc[nt0][3] > -INFINITY)
                    ? fa_fast_exp(s_acc[nt0][3] - m_new1)
                    : 0.0f;
            const float p02 =
                (m_new0 > -INFINITY && s_acc[nt1][0] > -INFINITY)
                    ? fa_fast_exp(s_acc[nt1][0] - m_new0)
                    : 0.0f;
            const float p03 =
                (m_new0 > -INFINITY && s_acc[nt1][1] > -INFINITY)
                    ? fa_fast_exp(s_acc[nt1][1] - m_new0)
                    : 0.0f;
            const float p12 =
                (m_new1 > -INFINITY && s_acc[nt1][2] > -INFINITY)
                    ? fa_fast_exp(s_acc[nt1][2] - m_new1)
                    : 0.0f;
            const float p13 =
                (m_new1 > -INFINITY && s_acc[nt1][3] > -INFINITY)
                    ? fa_fast_exp(s_acc[nt1][3] - m_new1)
                    : 0.0f;

            l_tile0 += (p00 + p01) + (p02 + p03);
            l_tile1 += (p10 + p11) + (p12 + p13);

            p_reg[kt][0] = fa_pack_bf16x2(p00, p01);
            p_reg[kt][1] = fa_pack_bf16x2(p10, p11);
            p_reg[kt][2] = fa_pack_bf16x2(p02, p03);
            p_reg[kt][3] = fa_pack_bf16x2(p12, p13);
        }
        l_tile0 += __shfl_xor_sync(0xffffffffu, l_tile0, 1);
        l_tile0 += __shfl_xor_sync(0xffffffffu, l_tile0, 2);
        l_tile1 += __shfl_xor_sync(0xffffffffu, l_tile1, 1);
        l_tile1 += __shfl_xor_sync(0xffffffffu, l_tile1, 2);

        l0 = l0 * alpha0 + l_tile0;
        l1 = l1 * alpha1 + l_tile1;
        m0 = m_new0;
        m1 = m_new1;

        // 4d. Wait for V_t DMA to finish and ensure all warps are done reading k_smem.
        fa_cp_async_wait_all();
        __syncthreads();

        // 4e. Start async DMA of K_{t+1}[64, 128] into k_smem while Tensor Cores compute O += P @ V_t.
        const int next_k = k_start + kFaBc;
        if (next_k < seq_k) {
            fa_cp_async_tile_64x128(k_smem, k_head, next_k, seq_k, k_seq_stride, tid);
            fa_cp_async_commit();
        }

        // 4f. O[16, 128] += P[16, 64] @ V_t[64, 128] via 4 x 16 m16n8k16 MMA tiles.
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int vr = kt * 16 + (lane & 15);
#pragma unroll
            for (int dt2 = 0; dt2 < 8; ++dt2) {
                const int vc = dt2 * 16 + ((lane >> 4) << 3);
                const uint32_t v_addr =
                    static_cast<uint32_t>(__cvta_generic_to_shared(v_smem + fa_swiz_idx(vr, vc)));
                uint32_t vb0, vb1, vb2, vb3;
                fa_ldmatrix_x4_trans(vb0, vb1, vb2, vb3, v_addr);
                fa_mma_m16n8k16_bf16(
                    o_acc[dt2 * 2][0], o_acc[dt2 * 2][1], o_acc[dt2 * 2][2], o_acc[dt2 * 2][3],
                    p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3], vb0, vb1);
                fa_mma_m16n8k16_bf16(
                    o_acc[dt2 * 2 + 1][0], o_acc[dt2 * 2 + 1][1], o_acc[dt2 * 2 + 1][2],
                    o_acc[dt2 * 2 + 1][3], p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3],
                    vb2, vb3);
            }
        }

        // 4g. Wait for K_{t+1} DMA to finish and ensure all warps are done reading v_smem.
        if (next_k < seq_k) {
            fa_cp_async_wait_all();
            __syncthreads();
        }
    }

    // 5. Normalize by 1 / l and write BF16x2 directly from registers to global memory.
    const float inv_l0 = (l0 > 0.0f) ? __fdiv_rn(1.0f, l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? __fdiv_rn(1.0f, l1) : 0.0f;
    const int row0 = q_block_start + warp * 16 + group_id;
    const int row1 = row0 + 8;

    if (row0 < seq_q) {
        __nv_bfloat16* dst0 = o_head + static_cast<int64_t>(row0) * o_seq_stride;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int col = dt * 8 + tid_in_group * 2;
            *reinterpret_cast<__nv_bfloat162*>(dst0 + col) =
                __floats2bfloat162_rn(o_acc[dt][0] * inv_l0, o_acc[dt][1] * inv_l0);
        }
    }
    if (row1 < seq_q) {
        __nv_bfloat16* dst1 = o_head + static_cast<int64_t>(row1) * o_seq_stride;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int col = dt * 8 + tid_in_group * 2;
            *reinterpret_cast<__nv_bfloat162*>(dst1 + col) =
                __floats2bfloat162_rn(o_acc[dt][2] * inv_l1, o_acc[dt][3] * inv_l1);
        }
    }
#endif
}

// ============================================================================
// 7. Exact FLUX.2 Rectified-Flow BF16 Euler Step
//    x = bf16(float(x) + float(bf16(float(pred) * dt)))
// ============================================================================

__global__ void euler_step_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ pred,
    float dt,
    int64_t count) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }
    const float xv = bf16_to_f32(x[idx]);
    const float pv = bf16_to_f32(pred[idx]);
    const float delta = bf16_to_f32(f32_to_bf16(pv * dt));
    x[idx] = f32_to_bf16(xv + delta);
}

// ============================================================================
// 10. In-place row-broadcast bias add + LTX-2.5 Dual-Stream Audio-Video Kernels
//    - add_bias_bf16: y[r, c] += bias[c]
//    - add_table_mod_bf16: out[f, p, d] = temb[f, p, d] + table[p, d]
//      (broadcast_temb != 0 -> out[f, p, d] = temb[f, 0, d] + table[p, d])
//    - rms_adaln_modulate_bf16: RMSNorm(x, eps) * (1 + scale[row / rpf]) + shift[row / rpf]
//    - affine_modulate_bf16: x * (1 + scale[row / rpf]) + shift[row / rpf]
//    - rope_split_per_head_bf16: Diffusers LTX2 `rope_type="split"` with per-head cos/sin tables
//    - attn_head_gate_bf16: attn_out[t, h, d] *= 2.0 * sigmoid(gate_logits[t, h])
//    - gelu_tanh_bf16: Diffusers `gelu-approximate` (tanh approximation)
// ============================================================================

template <typename T>
__global__ void __launch_bounds__(256) add_bias_kernel(
    T* __restrict__ y,
    const T* __restrict__ bias,
    int64_t rows,
    int dim) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = rows * static_cast<int64_t>(dim);
    if (idx >= total) {
        return;
    }
    const int col = static_cast<int>(idx % dim);
    const float v = load_f32<T>(y[idx]) + load_f32<T>(bias[col]);
    y[idx] = store_f32<T>(v);
}

__global__ void add_table_mod_bf16_kernel(
    const __nv_bfloat16* __restrict__ temb,
    const __nv_bfloat16* __restrict__ table,
    __nv_bfloat16* __restrict__ out,
    int64_t frames,
    int num_params,
    int dim,
    int broadcast_temb) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = frames * static_cast<int64_t>(num_params) * dim;
    if (idx >= total) {
        return;
    }
    // Output layout is param-major `[num_params, frames, dim]` so each modulation slice `p`
    // is a contiguous `[frames, dim]` tensor compatible with `rows_per_frame` kernels.
    const int d = static_cast<int>(idx % dim);
    const int64_t tmp = idx / dim;
    const int64_t f = tmp % frames;
    const int p = static_cast<int>(tmp / frames);

    const float tv = bf16_to_f32(table[static_cast<int64_t>(p) * dim + d]);
    float ev = 0.0f;
    if (temb != nullptr) {
        const int64_t temb_idx =
            broadcast_temb != 0
                ? (f * dim + d)
                : ((f * num_params + p) * dim + d);
        ev = bf16_to_f32(temb[temb_idx]);
    }
    out[idx] = f32_to_bf16(tv + ev);
}

__global__ void rms_adaln_modulate_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ shift,
    const __nv_bfloat16* __restrict__ scale,
    __nv_bfloat16* __restrict__ out,
    int64_t rows,
    int dim,
    int64_t rows_per_frame,
    int64_t mod_stride,
    float eps) {
    __shared__ float smem[32];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const __nv_bfloat16* row_in = x + row * dim;
    __nv_bfloat16* row_out = out + row * dim;
    const int64_t mod_row = rows_per_frame > 0 ? (row / rows_per_frame) : 0;
    const __nv_bfloat16* shift_row = shift != nullptr ? (shift + mod_row * mod_stride) : nullptr;
    const __nv_bfloat16* scale_row = scale != nullptr ? (scale + mod_row * mod_stride) : nullptr;

    float sum_sq = 0.0f;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        const float v = bf16_to_f32(row_in[c]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    const float inv_rms = rsqrtf(block_reduce_sum(sum_sq, smem) / static_cast<float>(dim) + eps);

    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        const float norm = bf16_to_f32(f32_to_bf16(bf16_to_f32(row_in[c]) * inv_rms));
        const float sc = scale_row != nullptr ? (1.0f + bf16_to_f32(scale_row[c])) : 1.0f;
        const float sh = shift_row != nullptr ? bf16_to_f32(shift_row[c]) : 0.0f;
        row_out[c] = f32_to_bf16(fmaf(norm, sc, sh));
    }
}

template <typename T>
__global__ void __launch_bounds__(256) affine_modulate_kernel(
    const T* __restrict__ x,
    const T* __restrict__ shift,
    const T* __restrict__ scale,
    T* __restrict__ out,
    int64_t rows,
    int dim,
    int64_t rows_per_frame,
    int64_t mod_stride) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = rows * dim;
    if (idx >= total) {
        return;
    }
    const int64_t row = idx / dim;
    const int col = static_cast<int>(idx % dim);
    const int64_t mod_row = rows_per_frame > 0 ? (row / rows_per_frame) : 0;
    const float xv = load_f32<T>(x[idx]);
    const float sc = scale != nullptr ? (1.0f + load_f32<T>(scale[mod_row * mod_stride + col])) : 1.0f;
    const float sh = shift != nullptr ? load_f32<T>(shift[mod_row * mod_stride + col]) : 0.0f;
    out[idx] = store_f32<T>(fmaf(xv, sc, sh));
}

__global__ void rope_split_per_head_kernel(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    int batch,
    int seq,
    int heads,
    int head_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride) {
    const int half_dim = head_dim >> 1;
    const int64_t total_pairs = static_cast<int64_t>(batch) * seq * heads * half_dim;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) {
        return;
    }
    const int pair = static_cast<int>(idx % half_dim);
    int64_t tmp = idx / half_dim;
    const int head = static_cast<int>(tmp % heads);
    tmp /= heads;
    const int s = static_cast<int>(tmp % seq);
    const int b = static_cast<int>(tmp / seq);

    // Table layout: [seq, heads, head_dim / 2] (distinct frequencies per head for LTX2 split RoPE).
    const int64_t f_idx =
        (static_cast<int64_t>(s) * heads + static_cast<int64_t>(head)) * half_dim + pair;
    const float c = cos_table[f_idx];
    const float sv = sin_table[f_idx];

    const int64_t q_base = (static_cast<int64_t>(b) * seq + s) * q_seq_stride
                           + static_cast<int64_t>(head) * head_dim;
    apply_rope_pair(q + q_base, pair, half_dim, c, sv, 0);

    if (k != nullptr) {
        const int64_t k_base = (static_cast<int64_t>(b) * seq + s) * k_seq_stride
                               + static_cast<int64_t>(head) * head_dim;
        apply_rope_pair(k + k_base, pair, half_dim, c, sv, 0);
    }
}

template <typename T>
__global__ void __launch_bounds__(256) attn_head_gate_kernel(
    T* __restrict__ attn_out,
    const T* __restrict__ gate_logits,
    int64_t tokens,
    int heads,
    int head_dim) {
    const int64_t inner = static_cast<int64_t>(heads) * head_dim;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = tokens * inner;
    if (idx >= total) {
        return;
    }
    const int64_t tok = idx / inner;
    const int head = static_cast<int>((idx % inner) / head_dim);
    const float logit = load_f32<T>(gate_logits[tok * heads + head]);
    const float gate = __fdiv_rn(2.0f, 1.0f + expf(-logit));
    attn_out[idx] = store_f32<T>(load_f32<T>(attn_out[idx]) * gate);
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

// ============================================================================
// 11. xs-234 Slice 1: Single-Pass Fused Pre/Post DiT Epilogue Kernels
//     - fused_adaln_rmsnorm_bf16:    out = (RMSNorm(x, eps) * w?) * (1 + scale?) + shift?
//     - fused_adaln_layernorm_bf16:  out = (LayerNorm(x, eps) * w? + b?) * (1 + scale?) + shift?
//     - fused_gate_residual_bf16:    out = residual + gate? * x   (in-place or out-of-place, bf16x2)
//     - fused_qk_rmsnorm_rope_bf16:  per-head RMSNorm + full/partial interleaved/split RoPE on Q(,K)
//     - fused_rmsnorm_rope_split_per_head_bf16: full-width RMSNorm + per-head split RoPE (LTX-2.5)
// ============================================================================

constexpr int kFusedNormThreads = 256;
constexpr int kFusedNormMaxReg = 24;  // Single DRAM read up to cols = 6144 (covers all 5 models).

template <typename T>
__global__ void __launch_bounds__(kFusedNormThreads) fused_adaln_rmsnorm_kernel(
    T* out,
    const T* x,
    const T* __restrict__ weight,
    const T* __restrict__ shift,
    const T* __restrict__ scale,
    int64_t rows,
    int cols,
    int64_t rows_per_mod,
    float eps) {
    __shared__ float smem[32];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const T* row_in = x + row * static_cast<int64_t>(cols);
    T* row_out = out + row * static_cast<int64_t>(cols);
    const int64_t mod_row = rows_per_mod > 0 ? (row / rows_per_mod) : 0;
    const T* shift_row =
        shift != nullptr ? (shift + mod_row * static_cast<int64_t>(cols)) : nullptr;
    const T* scale_row =
        scale != nullptr ? (scale + mod_row * static_cast<int64_t>(cols)) : nullptr;

    if (cols <= kFusedNormThreads * kFusedNormMaxReg) {
        float reg[kFusedNormMaxReg];
        float sum_sq = 0.0f;
        int n_local = 0;
        for (int c = threadIdx.x; c < cols; c += kFusedNormThreads) {
            const float v = load_f32<T>(row_in[c]);
            reg[n_local++] = v;
            sum_sq = fmaf(v, v, sum_sq);
        }
        const float inv_rms =
            rsqrtf(block_reduce_sum(sum_sq, smem) / static_cast<float>(cols) + eps);
        int i = 0;
        for (int c = threadIdx.x; c < cols; c += kFusedNormThreads, ++i) {
            const float w = weight != nullptr ? load_f32<T>(weight[c]) : 1.0f;
            const float norm = reg[i] * inv_rms * w;
            const float sc = scale_row != nullptr ? (1.0f + load_f32<T>(scale_row[c])) : 1.0f;
            const float sh = shift_row != nullptr ? load_f32<T>(shift_row[c]) : 0.0f;
            row_out[c] = store_f32<T>(fmaf(norm, sc, sh));
        }
    } else {
        float sum_sq = 0.0f;
        for (int c = threadIdx.x; c < cols; c += blockDim.x) {
            const float v = load_f32<T>(row_in[c]);
            sum_sq = fmaf(v, v, sum_sq);
        }
        const float inv_rms =
            rsqrtf(block_reduce_sum(sum_sq, smem) / static_cast<float>(cols) + eps);
        for (int c = threadIdx.x; c < cols; c += blockDim.x) {
            const float w = weight != nullptr ? load_f32<T>(weight[c]) : 1.0f;
            const float norm = load_f32<T>(row_in[c]) * inv_rms * w;
            const float sc = scale_row != nullptr ? (1.0f + load_f32<T>(scale_row[c])) : 1.0f;
            const float sh = shift_row != nullptr ? load_f32<T>(shift_row[c]) : 0.0f;
            row_out[c] = store_f32<T>(fmaf(norm, sc, sh));
        }
    }
}

template <typename T>
__global__ void __launch_bounds__(kFusedNormThreads) fused_adaln_layernorm_kernel(
    T* out,
    const T* x,
    const T* __restrict__ weight,
    const T* __restrict__ bias,
    const T* __restrict__ shift,
    const T* __restrict__ scale,
    int64_t rows,
    int cols,
    int64_t rows_per_mod,
    float eps) {
    __shared__ float smem[32];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const T* row_in = x + row * static_cast<int64_t>(cols);
    T* row_out = out + row * static_cast<int64_t>(cols);
    const int64_t mod_row = rows_per_mod > 0 ? (row / rows_per_mod) : 0;
    const T* shift_row =
        shift != nullptr ? (shift + mod_row * static_cast<int64_t>(cols)) : nullptr;
    const T* scale_row =
        scale != nullptr ? (scale + mod_row * static_cast<int64_t>(cols)) : nullptr;

    if (cols <= kFusedNormThreads * kFusedNormMaxReg) {
        float reg[kFusedNormMaxReg];
        float sum = 0.0f;
        int n_local = 0;
        for (int c = threadIdx.x; c < cols; c += kFusedNormThreads) {
            const float v = load_f32<T>(row_in[c]);
            reg[n_local++] = v;
            sum += v;
        }
        const float mean = block_reduce_sum(sum, smem) / static_cast<float>(cols);

        float var_sum = 0.0f;
        for (int i = 0; i < n_local; ++i) {
            const float d = reg[i] - mean;
            var_sum = fmaf(d, d, var_sum);
        }
        const float inv_std =
            rsqrtf(block_reduce_sum(var_sum, smem) / static_cast<float>(cols) + eps);

        int i = 0;
        for (int c = threadIdx.x; c < cols; c += kFusedNormThreads, ++i) {
            float norm = (reg[i] - mean) * inv_std;
            if (weight != nullptr || bias != nullptr) {
                const float w = weight != nullptr ? load_f32<T>(weight[c]) : 1.0f;
                const float b = bias != nullptr ? load_f32<T>(bias[c]) : 0.0f;
                norm = fmaf(norm, w, b);
            }
            const float sc = scale_row != nullptr ? (1.0f + load_f32<T>(scale_row[c])) : 1.0f;
            const float sh = shift_row != nullptr ? load_f32<T>(shift_row[c]) : 0.0f;
            row_out[c] = store_f32<T>(fmaf(norm, sc, sh));
        }
    } else {
        float sum = 0.0f;
        for (int c = threadIdx.x; c < cols; c += blockDim.x) {
            sum += load_f32<T>(row_in[c]);
        }
        const float mean = block_reduce_sum(sum, smem) / static_cast<float>(cols);

        float var_sum = 0.0f;
        for (int c = threadIdx.x; c < cols; c += blockDim.x) {
            const float d = load_f32<T>(row_in[c]) - mean;
            var_sum = fmaf(d, d, var_sum);
        }
        const float inv_std =
            rsqrtf(block_reduce_sum(var_sum, smem) / static_cast<float>(cols) + eps);

        for (int c = threadIdx.x; c < cols; c += blockDim.x) {
            float norm = (load_f32<T>(row_in[c]) - mean) * inv_std;
            if (weight != nullptr || bias != nullptr) {
                const float w = weight != nullptr ? load_f32<T>(weight[c]) : 1.0f;
                const float b = bias != nullptr ? load_f32<T>(bias[c]) : 0.0f;
                norm = fmaf(norm, w, b);
            }
            const float sc = scale_row != nullptr ? (1.0f + load_f32<T>(scale_row[c])) : 1.0f;
            const float sh = shift_row != nullptr ? load_f32<T>(shift_row[c]) : 0.0f;
            row_out[c] = store_f32<T>(fmaf(norm, sc, sh));
        }
    }
}

template <typename T>
__global__ void __launch_bounds__(256) fused_gate_residual_kernel(
    T* out,
    const T* residual,
    const T* __restrict__ x,
    const T* __restrict__ gate,
    int64_t rows,
    int cols,
    int64_t rows_per_gate) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = rows * static_cast<int64_t>(cols);
    if (idx >= total) {
        return;
    }
    const int64_t row = idx / cols;
    const int col = static_cast<int>(idx % cols);
    const float rv = load_f32<T>(residual[idx]);
    const float xv = load_f32<T>(x[idx]);
    float gv = 1.0f;
    if (gate != nullptr) {
        const int64_t g_row = rows_per_gate > 0 ? (row / rows_per_gate) : 0;
        gv = load_f32<T>(gate[g_row * static_cast<int64_t>(cols) + col]);
    }
    out[idx] = store_f32<T>(fmaf(gv, xv, rv));
}

template <typename T2>
__global__ void __launch_bounds__(256) fused_gate_residual_vec2_kernel(
    T2* out,
    const T2* residual,
    const T2* __restrict__ x,
    const T2* __restrict__ gate,
    int64_t rows,
    int cols2,
    int64_t rows_per_gate) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = rows * static_cast<int64_t>(cols2);
    if (idx >= total) {
        return;
    }
    const int64_t row = idx / cols2;
    const int col2 = static_cast<int>(idx % cols2);
    const T2 r2 = residual[idx];
    const T2 x2 = x[idx];
    const float r0 = low_to_f32<T2>(r2);
    const float r1 = high_to_f32<T2>(r2);
    const float x0 = low_to_f32<T2>(x2);
    const float x1 = high_to_f32<T2>(x2);
    float g0 = 1.0f;
    float g1 = 1.0f;
    if (gate != nullptr) {
        const int64_t g_row = rows_per_gate > 0 ? (row / rows_per_gate) : 0;
        const T2 g2 = gate[g_row * static_cast<int64_t>(cols2) + col2];
        g0 = low_to_f32<T2>(g2);
        g1 = high_to_f32<T2>(g2);
    }
    out[idx] = pack_f32_pair<T2>(fmaf(g0, x0, r0), fmaf(g1, x1, r1));
}

template <typename T>
__global__ void __launch_bounds__(256) fused_tanh_gate_residual_kernel(
    T* out,
    const T* residual,
    const T* __restrict__ x,
    const T* __restrict__ gate,
    int64_t rows,
    int cols,
    int64_t rows_per_gate) {
    const int64_t total = rows * static_cast<int64_t>(cols);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int64_t row = idx / cols;
        const int col = static_cast<int>(idx % cols);
        const float rv = load_f32<T>(residual[idx]);
        const float xv = load_f32<T>(x[idx]);
        float gv = 1.0f;
        if (gate != nullptr) {
            const int64_t g_row = rows_per_gate > 0 ? (row / rows_per_gate) : 0;
            gv = tanhf(load_f32<T>(gate[g_row * static_cast<int64_t>(cols) + col]));
        }
        out[idx] = store_f32<T>(fmaf(gv, xv, rv));
    }
}

template <typename T2>
__global__ void __launch_bounds__(256) fused_tanh_gate_residual_vec2_kernel(
    T2* out,
    const T2* residual,
    const T2* __restrict__ x,
    const T2* __restrict__ gate,
    int64_t rows,
    int cols2,
    int64_t rows_per_gate) {
    const int64_t total = rows * static_cast<int64_t>(cols2);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int64_t row = idx / cols2;
        const int col2 = static_cast<int>(idx % cols2);
        const T2 r2 = residual[idx];
        const T2 x2 = x[idx];
        const float r0 = low_to_f32<T2>(r2);
        const float r1 = high_to_f32<T2>(r2);
        const float x0 = low_to_f32<T2>(x2);
        const float x1 = high_to_f32<T2>(x2);
        float g0 = 1.0f;
        float g1 = 1.0f;
        if (gate != nullptr) {
            const int64_t g_row = rows_per_gate > 0 ? (row / rows_per_gate) : 0;
            const T2 g2 = gate[g_row * static_cast<int64_t>(cols2) + col2];
            g0 = tanhf(low_to_f32<T2>(g2));
            g1 = tanhf(high_to_f32<T2>(g2));
        }
        out[idx] = pack_f32_pair<T2>(fmaf(g0, x0, r0), fmaf(g1, x1, r1));
    }
}

template <int kWarpsPerBlock>
__global__ void fused_qk_rmsnorm_rope_bf16_kernel(
    __nv_bfloat16* q,
    __nv_bfloat16* k,
    const __nv_bfloat16* __restrict__ q_weight,
    const __nv_bfloat16* __restrict__ k_weight,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    int batch,
    int seq,
    int heads,
    int head_dim,
    int rotary_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int interleaved,
    float eps) {
    constexpr int kMaxRegPairs = 4;  // Supports head_dim <= 256 (32 lanes * 4 pairs * 2 = 256).
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t total_heads = static_cast<int64_t>(batch) * seq * heads;
    const int64_t head_row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
    if (head_row >= total_heads) {
        return;
    }

    const bool is_k = (blockIdx.y == 1);
    const int h = static_cast<int>(head_row % heads);
    const int64_t tok = head_row / heads;
    const int s = static_cast<int>(tok % seq);

    __nv_bfloat16* row =
        (is_k ? k : q) + tok * (is_k ? k_seq_stride : q_seq_stride)
        + static_cast<int64_t>(h) * head_dim;
    const __nv_bfloat16* weight = is_k ? k_weight : q_weight;
    const int half_rot = rotary_dim >> 1;
    const float* cos_s = cos_table + static_cast<int64_t>(s) * half_rot;
    const float* sin_s = sin_table + static_cast<int64_t>(s) * half_rot;

    if (interleaved != 0) {
        const int half_dim = head_dim >> 1;
        float e0[kMaxRegPairs];
        float e1[kMaxRegPairs];
        float sum_sq = 0.0f;
        int idx = 0;
        for (int p = lane; p < half_dim; p += kWarpSize, ++idx) {
            const float v0 = bf16_to_f32(row[2 * p]);
            const float v1 = bf16_to_f32(row[2 * p + 1]);
            e0[idx] = v0;
            e1[idx] = v1;
            sum_sq = fmaf(v0, v0, sum_sq);
            sum_sq = fmaf(v1, v1, sum_sq);
        }
        sum_sq = warp_reduce_sum(sum_sq);
        const float inv_rms = rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);

        idx = 0;
        for (int p = lane; p < half_dim; p += kWarpSize, ++idx) {
            const float w0 = weight != nullptr ? bf16_to_f32(weight[2 * p]) : 1.0f;
            const float w1 = weight != nullptr ? bf16_to_f32(weight[2 * p + 1]) : 1.0f;
            const float x0 = e0[idx] * inv_rms * w0;
            const float x1 = e1[idx] * inv_rms * w1;
            if (p < half_rot) {
                const float c = cos_s[p];
                const float sv = sin_s[p];
                row[2 * p] = f32_to_bf16(x0 * c - x1 * sv);
                row[2 * p + 1] = f32_to_bf16(x0 * sv + x1 * c);
            } else {
                row[2 * p] = f32_to_bf16(x0);
                row[2 * p + 1] = f32_to_bf16(x1);
            }
        }
    } else {
        float r0[kMaxRegPairs];
        float r1[kMaxRegPairs];
        float tail[kMaxRegPairs * 2];
        float sum_sq = 0.0f;
        int r_idx = 0;
        for (int p = lane; p < half_rot; p += kWarpSize, ++r_idx) {
            const float v0 = bf16_to_f32(row[p]);
            const float v1 = bf16_to_f32(row[p + half_rot]);
            r0[r_idx] = v0;
            r1[r_idx] = v1;
            sum_sq = fmaf(v0, v0, sum_sq);
            sum_sq = fmaf(v1, v1, sum_sq);
        }
        int t_idx = 0;
        for (int c = rotary_dim + lane; c < head_dim; c += kWarpSize, ++t_idx) {
            const float vt = bf16_to_f32(row[c]);
            tail[t_idx] = vt;
            sum_sq = fmaf(vt, vt, sum_sq);
        }
        sum_sq = warp_reduce_sum(sum_sq);
        const float inv_rms = rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);

        r_idx = 0;
        for (int p = lane; p < half_rot; p += kWarpSize, ++r_idx) {
            const float w0 = weight != nullptr ? bf16_to_f32(weight[p]) : 1.0f;
            const float w1 = weight != nullptr ? bf16_to_f32(weight[p + half_rot]) : 1.0f;
            const float x0 = r0[r_idx] * inv_rms * w0;
            const float x1 = r1[r_idx] * inv_rms * w1;
            const float c = cos_s[p];
            const float sv = sin_s[p];
            row[p] = f32_to_bf16(x0 * c - x1 * sv);
            row[p + half_rot] = f32_to_bf16(x0 * sv + x1 * c);
        }
        t_idx = 0;
        for (int c = rotary_dim + lane; c < head_dim; c += kWarpSize, ++t_idx) {
            const float wt = weight != nullptr ? bf16_to_f32(weight[c]) : 1.0f;
            row[c] = f32_to_bf16(tail[t_idx] * inv_rms * wt);
        }
    }
}

__global__ void fused_rmsnorm_rope_split_per_head_bf16_kernel(
    __nv_bfloat16* q,
    __nv_bfloat16* k,
    const __nv_bfloat16* __restrict__ q_weight,
    const __nv_bfloat16* __restrict__ k_weight,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    int batch,
    int seq,
    int heads,
    int head_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    float eps) {
    constexpr int kMaxRegPairs = 16;  // 256 threads * 16 pairs * 2 = inner_dim <= 8192.
    __shared__ float smem[32];
    const int64_t total_tokens = static_cast<int64_t>(batch) * seq;
    const int64_t tok = static_cast<int64_t>(blockIdx.x);
    if (tok >= total_tokens) {
        return;
    }

    const bool is_k = (blockIdx.y == 1);
    const int s = static_cast<int>(tok % seq);
    const int half_dim = head_dim >> 1;
    const int inner_dim = heads * head_dim;
    const int total_pairs = heads * half_dim;

    __nv_bfloat16* row = (is_k ? k : q) + tok * (is_k ? k_seq_stride : q_seq_stride);
    const __nv_bfloat16* weight = is_k ? k_weight : q_weight;
    const float* cos_s = cos_table + static_cast<int64_t>(s) * total_pairs;
    const float* sin_s = sin_table + static_cast<int64_t>(s) * total_pairs;

    if (total_pairs <= kFusedNormThreads * kMaxRegPairs) {
        float e0[kMaxRegPairs];
        float e1[kMaxRegPairs];
        float sum_sq = 0.0f;
        int n_local = 0;
        for (int pidx = threadIdx.x; pidx < total_pairs; pidx += kFusedNormThreads) {
            const int h = pidx / half_dim;
            const int p = pidx % half_dim;
            const int i0 = h * head_dim + p;
            const int i1 = i0 + half_dim;
            const float v0 = bf16_to_f32(row[i0]);
            const float v1 = bf16_to_f32(row[i1]);
            e0[n_local] = v0;
            e1[n_local] = v1;
            ++n_local;
            sum_sq = fmaf(v0, v0, sum_sq);
            sum_sq = fmaf(v1, v1, sum_sq);
        }
        const float inv_rms =
            rsqrtf(block_reduce_sum(sum_sq, smem) / static_cast<float>(inner_dim) + eps);

        int idx = 0;
        for (int pidx = threadIdx.x; pidx < total_pairs; pidx += kFusedNormThreads, ++idx) {
            const int h = pidx / half_dim;
            const int p = pidx % half_dim;
            const int i0 = h * head_dim + p;
            const int i1 = i0 + half_dim;
            const float w0 = weight != nullptr ? bf16_to_f32(weight[i0]) : 1.0f;
            const float w1 = weight != nullptr ? bf16_to_f32(weight[i1]) : 1.0f;
            const float x0 = e0[idx] * inv_rms * w0;
            const float x1 = e1[idx] * inv_rms * w1;
            const float c = cos_s[pidx];
            const float sv = sin_s[pidx];
            row[i0] = f32_to_bf16(x0 * c - x1 * sv);
            row[i1] = f32_to_bf16(x0 * sv + x1 * c);
        }
    } else {
        float sum_sq = 0.0f;
        for (int c = threadIdx.x; c < inner_dim; c += blockDim.x) {
            const float v = bf16_to_f32(row[c]);
            sum_sq = fmaf(v, v, sum_sq);
        }
        const float inv_rms =
            rsqrtf(block_reduce_sum(sum_sq, smem) / static_cast<float>(inner_dim) + eps);

        for (int pidx = threadIdx.x; pidx < total_pairs; pidx += blockDim.x) {
            const int h = pidx / half_dim;
            const int p = pidx % half_dim;
            const int i0 = h * head_dim + p;
            const int i1 = i0 + half_dim;
            const float w0 = weight != nullptr ? bf16_to_f32(weight[i0]) : 1.0f;
            const float w1 = weight != nullptr ? bf16_to_f32(weight[i1]) : 1.0f;
            const float x0 = bf16_to_f32(row[i0]) * inv_rms * w0;
            const float x1 = bf16_to_f32(row[i1]) * inv_rms * w1;
            const float c = cos_s[pidx];
            const float sv = sin_s[pidx];
            row[i0] = f32_to_bf16(x0 * c - x1 * sv);
            row[i1] = f32_to_bf16(x0 * sv + x1 * c);
        }
    }
}

// ============================================================================
// 11. xs-238: Clamp BF16, Zero-Center RMSNorm BF16, SiTU BF16, SigmoidMul BF16
// ============================================================================

constexpr int64_t kMaxBlocks1dEw = 1048576;

inline unsigned int grid_1d_ew(int64_t total, int threads) {
    const int64_t blocks = (total + threads - 1) / threads;
    return static_cast<unsigned int>(blocks < kMaxBlocks1dEw ? blocks : kMaxBlocks1dEw);
}

template <typename T>
__global__ void __launch_bounds__(256) clamp_inplace_kernel(
    T* __restrict__ x,
    float min_val,
    float max_val,
    int64_t count) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < count;
         idx += stride) {
        const float v = load_f32<T>(x[idx]);
        x[idx] = store_f32<T>(fminf(fmaxf(v, min_val), max_val));
    }
}

template <typename T, int kWarpsPerBlock>
__global__ void __launch_bounds__(kWarpsPerBlock * kWarpSize) zero_center_rms_norm_warp_kernel(
    const T* x,
    const T* __restrict__ weight,
    T* out,
    int64_t rows,
    int dim,
    float eps) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row_stride = static_cast<int64_t>(gridDim.x) * kWarpsPerBlock;
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
         row < rows;
         row += row_stride) {
        const T* row_in = x + row * static_cast<int64_t>(dim);
        T* row_out = out + row * static_cast<int64_t>(dim);

        float sum_sq = 0.0f;
        for (int c = lane; c < dim; c += kWarpSize) {
            const float v = load_f32<T>(row_in[c]);
            sum_sq = fmaf(v, v, sum_sq);
        }
        sum_sq = warp_reduce_sum(sum_sq);
        const float inv_rms = rsqrtf(sum_sq / static_cast<float>(dim) + eps);

        for (int c = lane; c < dim; c += kWarpSize) {
            const float v = load_f32<T>(row_in[c]);
            const float w = weight != nullptr ? (1.0f + load_f32<T>(weight[c])) : 1.0f;
            row_out[c] = store_f32<T>(v * inv_rms * w);
        }
    }
}

template <typename T>
__global__ void __launch_bounds__(256) zero_center_rms_norm_block_kernel(
    const T* x,
    const T* __restrict__ weight,
    T* out,
    int64_t rows,
    int dim,
    float eps) {
    __shared__ float smem[32];
    for (int64_t row = static_cast<int64_t>(blockIdx.x);
         row < rows;
         row += static_cast<int64_t>(gridDim.x)) {
        const T* row_in = x + row * static_cast<int64_t>(dim);
        T* row_out = out + row * static_cast<int64_t>(dim);

        float sum_sq = 0.0f;
        for (int c = threadIdx.x; c < dim; c += blockDim.x) {
            const float v = load_f32<T>(row_in[c]);
            sum_sq = fmaf(v, v, sum_sq);
        }
        sum_sq = block_reduce_sum(sum_sq, smem);
        const float inv_rms = rsqrtf(sum_sq / static_cast<float>(dim) + eps);

        for (int c = threadIdx.x; c < dim; c += blockDim.x) {
            const float v = load_f32<T>(row_in[c]);
            const float w = weight != nullptr ? (1.0f + load_f32<T>(weight[c])) : 1.0f;
            row_out[c] = store_f32<T>(v * inv_rms * w);
        }
    }
}

// MOSS-Image / Krea-2 SiTU activation:
//   out = (4 * tanh(g / 4) * sigmoid(g)) * (25 * tanh(u / 25))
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

__global__ void sigmoid_mul_bf16_kernel(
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

// In-place exact FP32 row-wise softmax over contiguous 16-bit `[rows, cols]`.
template <typename T>
__global__ void __launch_bounds__(256) row_softmax_kernel(
    T* __restrict__ data,
    int64_t rows,
    int cols) {
    __shared__ float smem[32];
    for (int64_t row = static_cast<int64_t>(blockIdx.x); row < rows; row += gridDim.x) {
        T* row_ptr = data + row * static_cast<int64_t>(cols);
        float local_max = -INFINITY;
        for (int c = threadIdx.x; c < cols; c += blockDim.x) {
            local_max = fmaxf(local_max, load_f32<T>(row_ptr[c]));
        }
        const float row_max = block_reduce_max(local_max, smem);

        float local_sum = 0.0f;
        if (isfinite(row_max)) {
            for (int c = threadIdx.x; c < cols; c += blockDim.x) {
                local_sum += expf(load_f32<T>(row_ptr[c]) - row_max);
            }
        }
        const float row_sum = block_reduce_sum(local_sum, smem);
        const float inv_sum = (isfinite(row_max) && row_sum > 0.0f) ? (1.0f / row_sum) : 0.0f;

        for (int c = threadIdx.x; c < cols; c += blockDim.x) {
            const float p = isfinite(row_max) ? (expf(load_f32<T>(row_ptr[c]) - row_max) * inv_sum) : 0.0f;
            row_ptr[c] = store_f32<T>(p);
        }
    }
}

__global__ void gather_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ indices,
    __nv_bfloat16* __restrict__ out,
    int64_t num_out_rows,
    int cols) {
    const int64_t total = num_out_rows * static_cast<int64_t>(cols);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int64_t out_row = idx / cols;
        const int col = static_cast<int>(idx % cols);
        const int64_t src_row = static_cast<int64_t>(indices[out_row]);
        out[idx] = src[src_row * static_cast<int64_t>(cols) + col];
    }
}

__global__ void gather_rows_bf16x2_kernel(
    const __nv_bfloat162* __restrict__ src,
    const int32_t* __restrict__ indices,
    __nv_bfloat162* __restrict__ out,
    int64_t num_out_rows,
    int cols2) {
    const int64_t total = num_out_rows * static_cast<int64_t>(cols2);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int64_t out_row = idx / cols2;
        const int col2 = static_cast<int>(idx % cols2);
        const int64_t src_row = static_cast<int64_t>(indices[out_row]);
        out[idx] = src[src_row * static_cast<int64_t>(cols2) + col2];
    }
}

__global__ void moe_combine_bf16_kernel(
    const __nv_bfloat16* __restrict__ expert_out,
    const int32_t* __restrict__ tok_pos,
    const float* __restrict__ tok_weight,
    __nv_bfloat16* __restrict__ out,
    int64_t num_tokens,
    int top_k,
    int cols) {
    const int64_t total = num_tokens * static_cast<int64_t>(cols);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int64_t tok = idx / cols;
        const int col = static_cast<int>(idx % cols);
        const int64_t base = tok * static_cast<int64_t>(top_k);
        float acc = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const int64_t pos = static_cast<int64_t>(tok_pos[base + k]);
            const float w = tok_weight[base + k];
            acc = fmaf(w, bf16_to_f32(expert_out[pos * static_cast<int64_t>(cols) + col]), acc);
        }
        out[idx] = f32_to_bf16(acc);
    }
}

__global__ void moe_combine_bf16x2_kernel(
    const __nv_bfloat162* __restrict__ expert_out,
    const int32_t* __restrict__ tok_pos,
    const float* __restrict__ tok_weight,
    __nv_bfloat162* __restrict__ out,
    int64_t num_tokens,
    int top_k,
    int cols2) {
    const int64_t total = num_tokens * static_cast<int64_t>(cols2);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int64_t tok = idx / cols2;
        const int col2 = static_cast<int>(idx % cols2);
        const int64_t base = tok * static_cast<int64_t>(top_k);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const int64_t pos = static_cast<int64_t>(tok_pos[base + k]);
            const float w = tok_weight[base + k];
            const __nv_bfloat162 v2 = expert_out[pos * static_cast<int64_t>(cols2) + col2];
            acc0 = fmaf(w, __low2float(v2), acc0);
            acc1 = fmaf(w, __high2float(v2), acc1);
        }
        out[idx] = __floats2bfloat162_rn(acc0, acc1);
    }
}

}  // namespace
}  // namespace strassen

extern "C" {

STRASSEN_EXPORT int strassen_rms_norm_bf16(
    const void* x,
    const void* weight,
    void* out,
    int64_t rows,
    int dim,
    float eps,
    cudaStream_t stream) {
    if (rows <= 0 || dim <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    const auto* x_bf = static_cast<const __nv_bfloat16*>(x);
    const auto* w_bf = static_cast<const __nv_bfloat16*>(weight);
    auto* o_bf = static_cast<__nv_bfloat16*>(out);

    if (dim <= 256) {
        constexpr int kWarps = 4;
        const int blocks = static_cast<int>((rows + kWarps - 1) / kWarps);
        strassen::rms_norm_warp_kernel<__nv_bfloat16, kWarps><<<blocks, kWarps * 32, 0, stream>>>(
            x_bf, w_bf, o_bf, rows, dim, 1, dim, eps);
    } else {
        constexpr int kThreads = 256;
        strassen::rms_norm_block_kernel<__nv_bfloat16><<<static_cast<unsigned int>(rows), kThreads, 0, stream>>>(
            x_bf, w_bf, o_bf, rows, dim, eps);
    }
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_rms_norm_f16(
    const void* x,
    const void* weight,
    void* out,
    int64_t rows,
    int dim,
    float eps,
    cudaStream_t stream) {
    if (rows <= 0 || dim <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    const auto* x_h = static_cast<const __half*>(x);
    const auto* w_h = static_cast<const __half*>(weight);
    auto* o_h = static_cast<__half*>(out);

    if (dim <= 256) {
        constexpr int kWarps = 4;
        const int blocks = static_cast<int>((rows + kWarps - 1) / kWarps);
        strassen::rms_norm_warp_kernel<__half, kWarps><<<blocks, kWarps * 32, 0, stream>>>(
            x_h, w_h, o_h, rows, dim, 1, dim, eps);
    } else {
        constexpr int kThreads = 256;
        strassen::rms_norm_block_kernel<__half><<<static_cast<unsigned int>(rows), kThreads, 0, stream>>>(
            x_h, w_h, o_h, rows, dim, eps);
    }
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_qk_rms_norm_bf16(
    const void* x,
    const void* weight,
    void* out,
    int64_t tokens,
    int heads,
    int head_dim,
    int64_t token_stride,
    float eps,
    cudaStream_t stream) {
    if (tokens <= 0 || heads <= 0 || head_dim <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    const int64_t eff_stride = token_stride > 0 ? token_stride
                                                : static_cast<int64_t>(heads) * head_dim;
    const int64_t rows = tokens * heads;
    constexpr int kWarps = 4;
    const int blocks = static_cast<int>((rows + kWarps - 1) / kWarps);
    strassen::rms_norm_warp_kernel<__nv_bfloat16, kWarps><<<blocks, kWarps * 32, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(weight),
        static_cast<__nv_bfloat16*>(out),
        rows,
        head_dim,
        heads,
        eff_stride,
        eps);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_adaln_modulate_bf16(
    const void* x,
    const void* shift,
    const void* scale,
    void* out,
    int64_t rows,
    int dim,
    int64_t rows_per_batch,
    float eps,
    cudaStream_t stream) {
    if (rows <= 0 || dim <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    constexpr int kThreads = 256;
    strassen::adaln_modulate_kernel<<<static_cast<unsigned int>(rows), kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(shift),
        static_cast<const __nv_bfloat16*>(scale),
        static_cast<__nv_bfloat16*>(out),
        rows,
        dim,
        rows_per_batch,
        eps);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_gated_residual_bf16(
    void* x,
    const void* sub,
    const void* gate,
    int64_t rows,
    int dim,
    int64_t rows_per_batch,
    cudaStream_t stream) {
    if (rows <= 0 || dim <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    const int64_t total = rows * dim;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    strassen::gated_residual_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(sub),
        static_cast<const __nv_bfloat16*>(gate),
        rows,
        dim,
        rows_per_batch);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_gated_residual_f16(
    void* x,
    const void* sub,
    const void* gate,
    int64_t rows,
    int dim,
    int64_t rows_per_batch,
    cudaStream_t stream) {
    if (rows <= 0 || dim <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    const int64_t total = rows * dim;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    strassen::gated_residual_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<__half*>(x),
        static_cast<const __half*>(sub),
        static_cast<const __half*>(gate),
        rows,
        dim,
        rows_per_batch);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_silu_bf16(
    const void* x,
    void* out,
    int64_t count,
    cudaStream_t stream) {
    if (count <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((count + kThreads - 1) / kThreads);
    strassen::silu_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<__nv_bfloat16*>(out),
        count);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_silu_f16(
    const void* x,
    void* out,
    int64_t count,
    cudaStream_t stream) {
    if (count <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((count + kThreads - 1) / kThreads);
    strassen::silu_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __half*>(x),
        static_cast<__half*>(out),
        count);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_silu_mul_bf16(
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
    strassen::silu_mul_kernel<<<blocks, kThreads, 0, stream>>>(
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

STRASSEN_EXPORT int strassen_rope_4d_bf16(
    void* q,
    void* k,
    const float* cos_table,
    const float* sin_table,
    int batch,
    int seq,
    int heads,
    int head_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int interleaved,
    cudaStream_t stream) {
    if (batch <= 0 || seq <= 0 || heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t default_stride = static_cast<int64_t>(heads) * head_dim;
    const int64_t eff_q = q_seq_stride > 0 ? q_seq_stride : default_stride;
    const int64_t eff_k = k_seq_stride > 0 ? k_seq_stride : default_stride;
    const int64_t total_pairs = static_cast<int64_t>(batch) * seq * heads * (head_dim >> 1);
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total_pairs + kThreads - 1) / kThreads);
    strassen::rope_4d_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(q),
        static_cast<__nv_bfloat16*>(k),
        cos_table,
        sin_table,
        batch,
        seq,
        heads,
        head_dim,
        eff_q,
        eff_k,
        interleaved);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_flash_sdpa_bf16_scalar(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    int batch,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int64_t v_seq_stride,
    int64_t o_seq_stride,
    float scale,
    cudaStream_t stream) {
    if (batch <= 0 || heads <= 0 || seq_q <= 0 || seq_k <= 0 || head_dim <= 0
        || head_dim > strassen::kFlashMaxHeadDim) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t default_stride = static_cast<int64_t>(heads) * head_dim;
    const int64_t eff_q = q_seq_stride > 0 ? q_seq_stride : default_stride;
    const int64_t eff_k = k_seq_stride > 0 ? k_seq_stride : default_stride;
    const int64_t eff_v = v_seq_stride > 0 ? v_seq_stride : default_stride;
    const int64_t eff_o = o_seq_stride > 0 ? o_seq_stride : default_stride;
    const float eff_scale = scale > 0.0f ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));

    const dim3 grid(
        static_cast<unsigned int>((seq_q + strassen::kFlashWarps - 1) / strassen::kFlashWarps),
        static_cast<unsigned int>(heads),
        static_cast<unsigned int>(batch));
    const dim3 block(strassen::kFlashWarps * strassen::kWarpSize, 1, 1);
    const size_t smem_bytes =
        2 * static_cast<size_t>(strassen::kFlashBc) * static_cast<size_t>(head_dim)
        * sizeof(__nv_bfloat16);

    strassen::flash_sdpa_scalar_kernel<__nv_bfloat16><<<grid, block, smem_bytes, stream>>>(
        static_cast<const __nv_bfloat16*>(q),
        static_cast<const __nv_bfloat16*>(k),
        static_cast<const __nv_bfloat16*>(v),
        static_cast<__nv_bfloat16*>(out),
        heads,
        seq_q,
        seq_k,
        head_dim,
        eff_q,
        eff_k,
        eff_v,
        eff_o,
        eff_scale);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_flash_sdpa_f16_scalar(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    int batch,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int64_t v_seq_stride,
    int64_t o_seq_stride,
    float scale,
    cudaStream_t stream) {
    if (batch <= 0 || heads <= 0 || seq_q <= 0 || seq_k <= 0 || head_dim <= 0
        || head_dim > strassen::kFlashMaxHeadDim) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t default_stride = static_cast<int64_t>(heads) * head_dim;
    const int64_t eff_q = q_seq_stride > 0 ? q_seq_stride : default_stride;
    const int64_t eff_k = k_seq_stride > 0 ? k_seq_stride : default_stride;
    const int64_t eff_v = v_seq_stride > 0 ? v_seq_stride : default_stride;
    const int64_t eff_o = o_seq_stride > 0 ? o_seq_stride : default_stride;
    const float eff_scale = scale > 0.0f ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));

    const dim3 grid(
        static_cast<unsigned int>((seq_q + strassen::kFlashWarps - 1) / strassen::kFlashWarps),
        static_cast<unsigned int>(heads),
        static_cast<unsigned int>(batch));
    const dim3 block(strassen::kFlashWarps * strassen::kWarpSize, 1, 1);
    const size_t smem_bytes =
        2 * static_cast<size_t>(strassen::kFlashBc) * static_cast<size_t>(head_dim)
        * sizeof(__half);

    strassen::flash_sdpa_scalar_kernel<__half><<<grid, block, smem_bytes, stream>>>(
        static_cast<const __half*>(q),
        static_cast<const __half*>(k),
        static_cast<const __half*>(v),
        static_cast<__half*>(out),
        heads,
        seq_q,
        seq_k,
        head_dim,
        eff_q,
        eff_k,
        eff_v,
        eff_o,
        eff_scale);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_flash_sdpa_bf16(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    int batch,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int64_t v_seq_stride,
    int64_t o_seq_stride,
    float scale,
    cudaStream_t stream) {
    if (batch <= 0 || heads <= 0 || seq_q <= 0 || seq_k <= 0 || head_dim <= 0
        || head_dim > strassen::kFlashMaxHeadDim) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t default_stride = static_cast<int64_t>(heads) * head_dim;
    const int64_t eff_q = q_seq_stride > 0 ? q_seq_stride : default_stride;
    const int64_t eff_k = k_seq_stride > 0 ? k_seq_stride : default_stride;
    const int64_t eff_v = v_seq_stride > 0 ? v_seq_stride : default_stride;
    const int64_t eff_o = o_seq_stride > 0 ? o_seq_stride : default_stride;
    const float eff_scale = scale > 0.0f ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));

    const uintptr_t ptr_align =
        reinterpret_cast<uintptr_t>(q)
        | reinterpret_cast<uintptr_t>(k)
        | reinterpret_cast<uintptr_t>(v)
        | reinterpret_cast<uintptr_t>(out);
    const bool aligned_16b =
        (ptr_align & 15u) == 0u
        && (eff_q & 7) == 0
        && (eff_k & 7) == 0
        && (eff_v & 7) == 0
        && (eff_o & 7) == 0;

    if (head_dim == strassen::kFaD && aligned_16b) {
        const dim3 grid(
            static_cast<unsigned int>((seq_q + strassen::kFaBr - 1) / strassen::kFaBr),
            static_cast<unsigned int>(heads),
            static_cast<unsigned int>(batch));
        const dim3 block(strassen::kFaWarps * strassen::kWarpSize, 1, 1);
        strassen::flash_sdpa_bf16_mma_128_kernel<<<grid, block, strassen::kFaSmemBytes, stream>>>(
            static_cast<const __nv_bfloat16*>(q),
            static_cast<const __nv_bfloat16*>(k),
            static_cast<const __nv_bfloat16*>(v),
            static_cast<__nv_bfloat16*>(out),
            heads,
            seq_q,
            seq_k,
            eff_q,
            eff_k,
            eff_v,
            eff_o,
            eff_scale);
        return static_cast<int>(cudaGetLastError());
    }

    return strassen_flash_sdpa_bf16_scalar(
        q,
        k,
        v,
        out,
        batch,
        heads,
        seq_q,
        seq_k,
        head_dim,
        eff_q,
        eff_k,
        eff_v,
        eff_o,
        eff_scale,
        stream);
}

STRASSEN_EXPORT int strassen_euler_step_bf16(
    void* x,
    const void* pred,
    float dt,
    int64_t count,
    cudaStream_t stream) {
    if (count <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((count + kThreads - 1) / kThreads);
    strassen::euler_step_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(pred),
        dt,
        count);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_add_bias_bf16(
    void* y,
    const void* bias,
    int64_t rows,
    int dim,
    cudaStream_t stream) {
    if (rows <= 0 || dim <= 0 || bias == nullptr) {
        return static_cast<int>(cudaSuccess);
    }
    const int64_t total = rows * static_cast<int64_t>(dim);
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    strassen::add_bias_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(y),
        static_cast<const __nv_bfloat16*>(bias),
        rows,
        dim);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_add_bias_f16(
    void* y,
    const void* bias,
    int64_t rows,
    int dim,
    cudaStream_t stream) {
    if (rows <= 0 || dim <= 0 || bias == nullptr) {
        return static_cast<int>(cudaSuccess);
    }
    const int64_t total = rows * static_cast<int64_t>(dim);
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    strassen::add_bias_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<__half*>(y),
        static_cast<const __half*>(bias),
        rows,
        dim);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_add_table_mod_bf16(
    const void* temb,
    const void* table,
    void* out,
    int64_t frames,
    int num_params,
    int dim,
    int broadcast_temb,
    cudaStream_t stream) {
    if (frames <= 0 || num_params <= 0 || dim <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    const int64_t total = frames * static_cast<int64_t>(num_params) * dim;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    strassen::add_table_mod_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(temb),
        static_cast<const __nv_bfloat16*>(table),
        static_cast<__nv_bfloat16*>(out),
        frames,
        num_params,
        dim,
        broadcast_temb);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_rms_adaln_modulate_bf16(
    const void* x,
    const void* shift,
    const void* scale,
    void* out,
    int64_t rows,
    int dim,
    int64_t rows_per_frame,
    float eps,
    cudaStream_t stream) {
    if (rows <= 0 || dim <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    constexpr int kThreads = 256;
    strassen::rms_adaln_modulate_kernel<<<static_cast<unsigned int>(rows), kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(shift),
        static_cast<const __nv_bfloat16*>(scale),
        static_cast<__nv_bfloat16*>(out),
        rows,
        dim,
        rows_per_frame,
        static_cast<int64_t>(dim),
        eps);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_affine_modulate_bf16(
    const void* x,
    const void* shift,
    const void* scale,
    void* out,
    int64_t rows,
    int dim,
    int64_t rows_per_frame,
    cudaStream_t stream) {
    if (rows <= 0 || dim <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    const int64_t total = rows * dim;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    strassen::affine_modulate_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(shift),
        static_cast<const __nv_bfloat16*>(scale),
        static_cast<__nv_bfloat16*>(out),
        rows,
        dim,
        rows_per_frame,
        static_cast<int64_t>(dim));
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_affine_modulate_f16(
    const void* x,
    const void* shift,
    const void* scale,
    void* out,
    int64_t rows,
    int dim,
    int64_t rows_per_frame,
    cudaStream_t stream) {
    if (rows <= 0 || dim <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    const int64_t total = rows * dim;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    strassen::affine_modulate_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<const __half*>(x),
        static_cast<const __half*>(shift),
        static_cast<const __half*>(scale),
        static_cast<__half*>(out),
        rows,
        dim,
        rows_per_frame,
        static_cast<int64_t>(dim));
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_rope_split_per_head_bf16(
    void* q,
    void* k,
    const float* cos_table,
    const float* sin_table,
    int batch,
    int seq,
    int heads,
    int head_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    cudaStream_t stream) {
    if (batch <= 0 || seq <= 0 || heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t default_stride = static_cast<int64_t>(heads) * head_dim;
    const int64_t eff_q = q_seq_stride > 0 ? q_seq_stride : default_stride;
    const int64_t eff_k = k_seq_stride > 0 ? k_seq_stride : default_stride;
    const int64_t total_pairs = static_cast<int64_t>(batch) * seq * heads * (head_dim >> 1);
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total_pairs + kThreads - 1) / kThreads);
    strassen::rope_split_per_head_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(q),
        static_cast<__nv_bfloat16*>(k),
        cos_table,
        sin_table,
        batch,
        seq,
        heads,
        head_dim,
        eff_q,
        eff_k);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_attn_head_gate_bf16(
    void* attn_out,
    const void* gate_logits,
    int64_t tokens,
    int heads,
    int head_dim,
    cudaStream_t stream) {
    if (tokens <= 0 || heads <= 0 || head_dim <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    const int64_t total = tokens * static_cast<int64_t>(heads) * head_dim;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    strassen::attn_head_gate_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(attn_out),
        static_cast<const __nv_bfloat16*>(gate_logits),
        tokens,
        heads,
        head_dim);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_attn_head_gate_f16(
    void* attn_out,
    const void* gate_logits,
    int64_t tokens,
    int heads,
    int head_dim,
    cudaStream_t stream) {
    if (tokens <= 0 || heads <= 0 || head_dim <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    const int64_t total = tokens * static_cast<int64_t>(heads) * head_dim;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    strassen::attn_head_gate_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<__half*>(attn_out),
        static_cast<const __half*>(gate_logits),
        tokens,
        heads,
        head_dim);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_gelu_tanh_bf16(
    const void* x,
    void* out,
    int64_t count,
    cudaStream_t stream) {
    if (count <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((count + kThreads - 1) / kThreads);
    strassen::gelu_tanh_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<__nv_bfloat16*>(out),
        count);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_fused_adaln_rmsnorm_bf16(
    void* out,
    const void* x,
    const void* weight_opt,
    const void* shift,
    const void* scale,
    int64_t rows,
    int cols,
    int64_t rows_per_mod,
    float eps,
    cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    strassen::fused_adaln_rmsnorm_kernel<__nv_bfloat16><<<
        static_cast<unsigned int>(rows),
        strassen::kFusedNormThreads,
        0,
        stream>>>(
        static_cast<__nv_bfloat16*>(out),
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(weight_opt),
        static_cast<const __nv_bfloat16*>(shift),
        static_cast<const __nv_bfloat16*>(scale),
        rows,
        cols,
        rows_per_mod,
        eps);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_fused_adaln_rmsnorm_f16(
    void* out,
    const void* x,
    const void* weight_opt,
    const void* shift,
    const void* scale,
    int64_t rows,
    int cols,
    int64_t rows_per_mod,
    float eps,
    cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    strassen::fused_adaln_rmsnorm_kernel<__half><<<
        static_cast<unsigned int>(rows),
        strassen::kFusedNormThreads,
        0,
        stream>>>(
        static_cast<__half*>(out),
        static_cast<const __half*>(x),
        static_cast<const __half*>(weight_opt),
        static_cast<const __half*>(shift),
        static_cast<const __half*>(scale),
        rows,
        cols,
        rows_per_mod,
        eps);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_fused_adaln_layernorm_bf16(
    void* out,
    const void* x,
    const void* weight_opt,
    const void* bias_opt,
    const void* shift,
    const void* scale,
    int64_t rows,
    int cols,
    int64_t rows_per_mod,
    float eps,
    cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    strassen::fused_adaln_layernorm_kernel<__nv_bfloat16><<<
        static_cast<unsigned int>(rows),
        strassen::kFusedNormThreads,
        0,
        stream>>>(
        static_cast<__nv_bfloat16*>(out),
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(weight_opt),
        static_cast<const __nv_bfloat16*>(bias_opt),
        static_cast<const __nv_bfloat16*>(shift),
        static_cast<const __nv_bfloat16*>(scale),
        rows,
        cols,
        rows_per_mod,
        eps);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_fused_adaln_layernorm_f16(
    void* out,
    const void* x,
    const void* weight_opt,
    const void* bias_opt,
    const void* shift,
    const void* scale,
    int64_t rows,
    int cols,
    int64_t rows_per_mod,
    float eps,
    cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    strassen::fused_adaln_layernorm_kernel<__half><<<
        static_cast<unsigned int>(rows),
        strassen::kFusedNormThreads,
        0,
        stream>>>(
        static_cast<__half*>(out),
        static_cast<const __half*>(x),
        static_cast<const __half*>(weight_opt),
        static_cast<const __half*>(bias_opt),
        static_cast<const __half*>(shift),
        static_cast<const __half*>(scale),
        rows,
        cols,
        rows_per_mod,
        eps);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_fused_gate_residual_bf16(
    void* out,
    const void* residual,
    const void* x,
    const void* gate,
    int64_t rows,
    int cols,
    int64_t rows_per_gate,
    cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    constexpr int kThreads = 256;
    const uintptr_t align_mask =
        reinterpret_cast<uintptr_t>(out)
        | reinterpret_cast<uintptr_t>(residual)
        | reinterpret_cast<uintptr_t>(x)
        | reinterpret_cast<uintptr_t>(gate);
    if ((cols & 1) == 0 && (align_mask & 3u) == 0u) {
        const int cols2 = cols >> 1;
        const int64_t total2 = rows * static_cast<int64_t>(cols2);
        const unsigned int blocks = static_cast<unsigned int>((total2 + kThreads - 1) / kThreads);
        strassen::fused_gate_residual_vec2_kernel<__nv_bfloat162><<<blocks, kThreads, 0, stream>>>(
            static_cast<__nv_bfloat162*>(out),
            static_cast<const __nv_bfloat162*>(residual),
            static_cast<const __nv_bfloat162*>(x),
            static_cast<const __nv_bfloat162*>(gate),
            rows,
            cols2,
            rows_per_gate);
    } else {
        const int64_t total = rows * static_cast<int64_t>(cols);
        const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
        strassen::fused_gate_residual_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
            static_cast<__nv_bfloat16*>(out),
            static_cast<const __nv_bfloat16*>(residual),
            static_cast<const __nv_bfloat16*>(x),
            static_cast<const __nv_bfloat16*>(gate),
            rows,
            cols,
            rows_per_gate);
    }
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_fused_gate_residual_f16(
    void* out,
    const void* residual,
    const void* x,
    const void* gate,
    int64_t rows,
    int cols,
    int64_t rows_per_gate,
    cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    constexpr int kThreads = 256;
    const uintptr_t align_mask =
        reinterpret_cast<uintptr_t>(out)
        | reinterpret_cast<uintptr_t>(residual)
        | reinterpret_cast<uintptr_t>(x)
        | reinterpret_cast<uintptr_t>(gate);
    if ((cols & 1) == 0 && (align_mask & 3u) == 0u) {
        const int cols2 = cols >> 1;
        const int64_t total2 = rows * static_cast<int64_t>(cols2);
        const unsigned int blocks = static_cast<unsigned int>((total2 + kThreads - 1) / kThreads);
        strassen::fused_gate_residual_vec2_kernel<__half2><<<blocks, kThreads, 0, stream>>>(
            static_cast<__half2*>(out),
            static_cast<const __half2*>(residual),
            static_cast<const __half2*>(x),
            static_cast<const __half2*>(gate),
            rows,
            cols2,
            rows_per_gate);
    } else {
        const int64_t total = rows * static_cast<int64_t>(cols);
        const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
        strassen::fused_gate_residual_kernel<__half><<<blocks, kThreads, 0, stream>>>(
            static_cast<__half*>(out),
            static_cast<const __half*>(residual),
            static_cast<const __half*>(x),
            static_cast<const __half*>(gate),
            rows,
            cols,
            rows_per_gate);
    }
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_fused_tanh_gate_residual_bf16(
    void* out,
    const void* residual,
    const void* x,
    const void* gate,
    int64_t rows,
    int cols,
    int64_t rows_per_gate,
    cudaStream_t stream) {
    if (rows < 0 || cols < 0 || rows_per_gate < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (rows == 0 || cols == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (out == nullptr || residual == nullptr || x == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int kThreads = 256;
    constexpr int64_t kMaxBlocks = 1048576;
    const uintptr_t align_mask =
        reinterpret_cast<uintptr_t>(out)
        | reinterpret_cast<uintptr_t>(residual)
        | reinterpret_cast<uintptr_t>(x)
        | reinterpret_cast<uintptr_t>(gate);
    if ((cols & 1) == 0 && (align_mask & 3u) == 0u) {
        const int cols2 = cols >> 1;
        const int64_t total2 = rows * static_cast<int64_t>(cols2);
        const int64_t raw_blocks = (total2 + kThreads - 1) / kThreads;
        const unsigned int blocks =
            static_cast<unsigned int>(raw_blocks < kMaxBlocks ? raw_blocks : kMaxBlocks);
        strassen::fused_tanh_gate_residual_vec2_kernel<__nv_bfloat162><<<blocks, kThreads, 0, stream>>>(
            static_cast<__nv_bfloat162*>(out),
            static_cast<const __nv_bfloat162*>(residual),
            static_cast<const __nv_bfloat162*>(x),
            static_cast<const __nv_bfloat162*>(gate),
            rows,
            cols2,
            rows_per_gate);
    } else {
        const int64_t total = rows * static_cast<int64_t>(cols);
        const int64_t raw_blocks = (total + kThreads - 1) / kThreads;
        const unsigned int blocks =
            static_cast<unsigned int>(raw_blocks < kMaxBlocks ? raw_blocks : kMaxBlocks);
        strassen::fused_tanh_gate_residual_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
            static_cast<__nv_bfloat16*>(out),
            static_cast<const __nv_bfloat16*>(residual),
            static_cast<const __nv_bfloat16*>(x),
            static_cast<const __nv_bfloat16*>(gate),
            rows,
            cols,
            rows_per_gate);
    }
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_fused_tanh_gate_residual_f16(
    void* out,
    const void* residual,
    const void* x,
    const void* gate,
    int64_t rows,
    int cols,
    int64_t rows_per_gate,
    cudaStream_t stream) {
    if (rows < 0 || cols < 0 || rows_per_gate < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (rows == 0 || cols == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (out == nullptr || residual == nullptr || x == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int kThreads = 256;
    constexpr int64_t kMaxBlocks = 1048576;
    const uintptr_t align_mask =
        reinterpret_cast<uintptr_t>(out)
        | reinterpret_cast<uintptr_t>(residual)
        | reinterpret_cast<uintptr_t>(x)
        | reinterpret_cast<uintptr_t>(gate);
    if ((cols & 1) == 0 && (align_mask & 3u) == 0u) {
        const int cols2 = cols >> 1;
        const int64_t total2 = rows * static_cast<int64_t>(cols2);
        const int64_t raw_blocks = (total2 + kThreads - 1) / kThreads;
        const unsigned int blocks =
            static_cast<unsigned int>(raw_blocks < kMaxBlocks ? raw_blocks : kMaxBlocks);
        strassen::fused_tanh_gate_residual_vec2_kernel<__half2><<<blocks, kThreads, 0, stream>>>(
            static_cast<__half2*>(out),
            static_cast<const __half2*>(residual),
            static_cast<const __half2*>(x),
            static_cast<const __half2*>(gate),
            rows,
            cols2,
            rows_per_gate);
    } else {
        const int64_t total = rows * static_cast<int64_t>(cols);
        const int64_t raw_blocks = (total + kThreads - 1) / kThreads;
        const unsigned int blocks =
            static_cast<unsigned int>(raw_blocks < kMaxBlocks ? raw_blocks : kMaxBlocks);
        strassen::fused_tanh_gate_residual_kernel<__half><<<blocks, kThreads, 0, stream>>>(
            static_cast<__half*>(out),
            static_cast<const __half*>(residual),
            static_cast<const __half*>(x),
            static_cast<const __half*>(gate),
            rows,
            cols,
            rows_per_gate);
    }
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_fused_qk_rmsnorm_rope_bf16(
    void* q,
    void* k,
    const void* q_weight,
    const void* k_weight,
    const float* cos_table,
    const float* sin_table,
    int batch,
    int seq,
    int heads,
    int head_dim,
    int rotary_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int interleaved,
    float eps,
    cudaStream_t stream) {
    if (batch <= 0 || seq <= 0 || heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (head_dim > 256) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    const int eff_rot = (rotary_dim <= 0 || rotary_dim > head_dim) ? head_dim : rotary_dim;
    if ((eff_rot & 1) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t default_stride = static_cast<int64_t>(heads) * head_dim;
    const int64_t eff_q = q_seq_stride > 0 ? q_seq_stride : default_stride;
    const int64_t eff_k = k_seq_stride > 0 ? k_seq_stride : default_stride;
    const int64_t total_heads = static_cast<int64_t>(batch) * seq * heads;
    constexpr int kWarps = 4;
    const dim3 grid(
        static_cast<unsigned int>((total_heads + kWarps - 1) / kWarps),
        k != nullptr ? 2u : 1u,
        1u);
    strassen::fused_qk_rmsnorm_rope_bf16_kernel<kWarps><<<grid, kWarps * 32, 0, stream>>>(
        static_cast<__nv_bfloat16*>(q),
        static_cast<__nv_bfloat16*>(k),
        static_cast<const __nv_bfloat16*>(q_weight),
        static_cast<const __nv_bfloat16*>(k_weight),
        cos_table,
        sin_table,
        batch,
        seq,
        heads,
        head_dim,
        eff_rot,
        eff_q,
        eff_k,
        interleaved,
        eps);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_fused_rmsnorm_rope_split_per_head_bf16(
    void* q,
    void* k,
    const void* q_weight,
    const void* k_weight,
    const float* cos_table,
    const float* sin_table,
    int batch,
    int seq,
    int heads,
    int head_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    float eps,
    cudaStream_t stream) {
    if (batch <= 0 || seq <= 0 || heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t default_stride = static_cast<int64_t>(heads) * head_dim;
    const int64_t eff_q = q_seq_stride > 0 ? q_seq_stride : default_stride;
    const int64_t eff_k = k_seq_stride > 0 ? k_seq_stride : default_stride;
    const int64_t total_tokens = static_cast<int64_t>(batch) * seq;
    const dim3 grid(
        static_cast<unsigned int>(total_tokens),
        k != nullptr ? 2u : 1u,
        1u);
    strassen::fused_rmsnorm_rope_split_per_head_bf16_kernel<<<
        grid,
        strassen::kFusedNormThreads,
        0,
        stream>>>(
        static_cast<__nv_bfloat16*>(q),
        static_cast<__nv_bfloat16*>(k),
        static_cast<const __nv_bfloat16*>(q_weight),
        static_cast<const __nv_bfloat16*>(k_weight),
        cos_table,
        sin_table,
        batch,
        seq,
        heads,
        head_dim,
        eff_q,
        eff_k,
        eps);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_clamp_bf16_inplace(
    void* x,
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
    const unsigned int blocks = strassen::grid_1d_ew(count, kThreads);
    strassen::clamp_inplace_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(x), min_val, max_val, count);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_clamp_f16_inplace(
    void* x,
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
    const unsigned int blocks = strassen::grid_1d_ew(count, kThreads);
    strassen::clamp_inplace_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<__half*>(x), min_val, max_val, count);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_zero_center_rms_norm_bf16(
    const void* x,
    const void* weight,
    void* out,
    int64_t rows,
    int dim,
    float eps,
    cudaStream_t stream) {
    if (rows < 0 || dim <= 0 || !(eps >= 0.0f)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (rows == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (x == nullptr || out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (dim <= 256) {
        constexpr int kWarps = 4;
        const unsigned int blocks = strassen::grid_1d_ew(rows, kWarps);
        strassen::zero_center_rms_norm_warp_kernel<__nv_bfloat16, kWarps>
            <<<blocks, kWarps * 32, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x),
                static_cast<const __nv_bfloat16*>(weight),
                static_cast<__nv_bfloat16*>(out),
                rows,
                dim,
                eps);
    } else {
        constexpr int kThreads = 256;
        const unsigned int blocks = strassen::grid_1d_ew(rows, 1);
        strassen::zero_center_rms_norm_block_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x),
            static_cast<const __nv_bfloat16*>(weight),
            static_cast<__nv_bfloat16*>(out),
            rows,
            dim,
            eps);
    }
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_zero_center_rms_norm_f16(
    const void* x,
    const void* weight,
    void* out,
    int64_t rows,
    int dim,
    float eps,
    cudaStream_t stream) {
    if (rows < 0 || dim <= 0 || !(eps >= 0.0f)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (rows == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (x == nullptr || out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (dim <= 256) {
        constexpr int kWarps = 4;
        const unsigned int blocks = strassen::grid_1d_ew(rows, kWarps);
        strassen::zero_center_rms_norm_warp_kernel<__half, kWarps>
            <<<blocks, kWarps * 32, 0, stream>>>(
                static_cast<const __half*>(x),
                static_cast<const __half*>(weight),
                static_cast<__half*>(out),
                rows,
                dim,
                eps);
    } else {
        constexpr int kThreads = 256;
        const unsigned int blocks = strassen::grid_1d_ew(rows, 1);
        strassen::zero_center_rms_norm_block_kernel<__half><<<blocks, kThreads, 0, stream>>>(
            static_cast<const __half*>(x),
            static_cast<const __half*>(weight),
            static_cast<__half*>(out),
            rows,
            dim,
            eps);
    }
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_situ_bf16(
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
    const unsigned int blocks = strassen::grid_1d_ew(total, kThreads);
    strassen::situ_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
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

STRASSEN_EXPORT int strassen_sigmoid_mul_bf16(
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
    const unsigned int blocks = strassen::grid_1d_ew(count, kThreads);
    strassen::sigmoid_mul_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(gate),
        static_cast<__nv_bfloat16*>(out),
        count);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_row_softmax_bf16(
    void* data,
    int64_t rows,
    int cols,
    cudaStream_t stream) {
    if (rows < 0 || cols < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (rows == 0 || cols == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (data == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = strassen::grid_1d_ew(rows, 1);
    strassen::row_softmax_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(data),
        rows,
        cols);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_row_softmax_f16(
    void* data,
    int64_t rows,
    int cols,
    cudaStream_t stream) {
    if (rows < 0 || cols < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (rows == 0 || cols == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (data == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = strassen::grid_1d_ew(rows, 1);
    strassen::row_softmax_kernel<__half><<<blocks, kThreads, 0, stream>>>(
        static_cast<__half*>(data),
        rows,
        cols);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_gather_rows_bf16(
    const void* src,
    const int32_t* indices,
    void* out,
    int64_t num_out_rows,
    int cols,
    cudaStream_t stream) {
    if (num_out_rows < 0 || cols < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (num_out_rows == 0 || cols == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (src == nullptr || indices == nullptr || out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int kThreads = 256;
    if ((cols & 1) == 0
        && (reinterpret_cast<uintptr_t>(src) & 3u) == 0
        && (reinterpret_cast<uintptr_t>(out) & 3u) == 0) {
        const int cols2 = cols / 2;
        const int64_t total2 = num_out_rows * static_cast<int64_t>(cols2);
        const unsigned int blocks = strassen::grid_1d_ew(total2, kThreads);
        strassen::gather_rows_bf16x2_kernel<<<blocks, kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat162*>(src),
            indices,
            static_cast<__nv_bfloat162*>(out),
            num_out_rows,
            cols2);
    } else {
        const int64_t total = num_out_rows * static_cast<int64_t>(cols);
        const unsigned int blocks = strassen::grid_1d_ew(total, kThreads);
        strassen::gather_rows_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(src),
            indices,
            static_cast<__nv_bfloat16*>(out),
            num_out_rows,
            cols);
    }
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_moe_combine_bf16(
    const void* expert_out,
    const int32_t* tok_pos,
    const float* tok_weight,
    void* out,
    int64_t num_tokens,
    int top_k,
    int cols,
    cudaStream_t stream) {
    if (num_tokens < 0 || top_k < 0 || cols < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (num_tokens == 0 || cols == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (expert_out == nullptr || tok_pos == nullptr || tok_weight == nullptr || out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int kThreads = 256;
    if ((cols & 1) == 0
        && (reinterpret_cast<uintptr_t>(expert_out) & 3u) == 0
        && (reinterpret_cast<uintptr_t>(out) & 3u) == 0) {
        const int cols2 = cols / 2;
        const int64_t total2 = num_tokens * static_cast<int64_t>(cols2);
        const unsigned int blocks = strassen::grid_1d_ew(total2, kThreads);
        strassen::moe_combine_bf16x2_kernel<<<blocks, kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat162*>(expert_out),
            tok_pos,
            tok_weight,
            static_cast<__nv_bfloat162*>(out),
            num_tokens,
            top_k,
            cols2);
    } else {
        const int64_t total = num_tokens * static_cast<int64_t>(cols);
        const unsigned int blocks = strassen::grid_1d_ew(total, kThreads);
        strassen::moe_combine_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(expert_out),
            tok_pos,
            tok_weight,
            static_cast<__nv_bfloat16*>(out),
            num_tokens,
            top_k,
            cols);
    }
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT uint32_t cozy_kernels_abi_version() {
    return 1u;
}

}  // extern "C"
