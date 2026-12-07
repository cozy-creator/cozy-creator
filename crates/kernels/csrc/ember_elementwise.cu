// SPDX-License-Identifier: Apache-2.0
// Pure CUDA Runtime BF16 elementwise, normalization, 4D RoPE, online-softmax tiled SDPA,
// and rectified-flow Euler kernels for `ember-dit` (xs-232 Slice 2).
//
// Zero Python, zero PyTorch, zero Triton headers — compiles cleanly with plain `nvcc`:
//   nvcc -arch=sm_89 --shared -Xcompiler -fPIC -O3 ember_elementwise.cu -o libember_kernels_sm89.so
//
// Numerical policy:
// - All reductions (RMSNorm, LayerNorm/AdaLN, Flash SDPA online softmax) accumulate in exact
//   IEEE-754 float32 without `--use_fast_math`, rounding outputs to BF16 via `__float2bfloat16_rn`.
// - SwiGLU (`ember_silu_mul_bf16`) supports both Diffusers Flux2SwiGLU `[up | gate]` (`gate_first=0`,
//   computing `bf16(bf16(silu(gate)) * up)`) and `[gate | up]` (`gate_first=1`) plus arbitrary
//   row strides so FLUX.2 single-stream `[S, 3*D + 2*FF] -> [S, D + FF]` runs zero-copy.
// - Rectified-flow Euler (`ember_euler_step_bf16`) matches `packages/flux-2/flux_2/model.py`
//   and `ember_dit::scheduler::euler_step_flux2_bf16` bit-for-bit.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <cmath>
#include <cstdint>

namespace ember {
namespace {

constexpr int kWarpSize = 32;

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float v) {
    return __float2bfloat16_rn(v);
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

// ============================================================================
// 1. RMSNorm (contiguous [rows, dim] and strided head-wise [tokens, heads, head_dim])
// ============================================================================

// Fast 1-warp-per-row RMSNorm for small dims (e.g. FLUX.2 Q/K head_dim = 128).
template <int kWarpsPerBlock>
__global__ void rms_norm_warp_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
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
    const __nv_bfloat16* row_in = x + base;
    __nv_bfloat16* row_out = out + base;

    float sum_sq = 0.0f;
    for (int c = lane; c < dim; c += kWarpSize) {
        const float v = bf16_to_f32(row_in[c]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = warp_reduce_sum(sum_sq);
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(dim) + eps);

    for (int c = lane; c < dim; c += kWarpSize) {
        const float v = bf16_to_f32(row_in[c]);
        const float w = weight != nullptr ? bf16_to_f32(weight[c]) : 1.0f;
        row_out[c] = f32_to_bf16(v * inv_rms * w);
    }
}

// General 1-block-per-row RMSNorm for arbitrary hidden dims (e.g. 3072, 4096, 6144).
__global__ void rms_norm_block_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int64_t rows,
    int dim,
    float eps) {
    __shared__ float smem[32];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const __nv_bfloat16* row_in = x + row * dim;
    __nv_bfloat16* row_out = out + row * dim;

    float sum_sq = 0.0f;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        const float v = bf16_to_f32(row_in[c]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = block_reduce_sum(sum_sq, smem);
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(dim) + eps);

    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        const float v = bf16_to_f32(row_in[c]);
        const float w = weight != nullptr ? bf16_to_f32(weight[c]) : 1.0f;
        row_out[c] = f32_to_bf16(v * inv_rms * w);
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

__global__ void gated_residual_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ sub,
    const __nv_bfloat16* __restrict__ gate,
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
    const float xv = bf16_to_f32(x[idx]);
    const float sv = bf16_to_f32(sub[idx]);
    float gv = 1.0f;
    if (gate != nullptr) {
        const int64_t g_row = rows_per_batch > 0 ? (row / rows_per_batch) : 0;
        gv = bf16_to_f32(gate[g_row * dim + col]);
    }
    x[idx] = f32_to_bf16(fmaf(gv, sv, xv));
}

// ============================================================================
// 4. SiLU and SwiGLU (`silu(gate) * up`) with optional arbitrary row strides
// ============================================================================

__global__ void silu_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int64_t count) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }
    const float v = bf16_to_f32(x[idx]);
    const float s = __fdiv_rn(v, 1.0f + expf(-v));
    out[idx] = f32_to_bf16(s);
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
            g = bf16_to_f32(gate_up[row_base + col]);
            u = bf16_to_f32(gate_up[row_base + inner_dim + col]);
        } else {
            // Diffusers Flux2SwiGLU: x1, x2 = x.chunk(2, dim=-1); return F.silu(x2) * x1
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
__global__ void __launch_bounds__(kFlashWarps * kWarpSize) flash_sdpa_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ out,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int64_t v_seq_stride,
    int64_t o_seq_stride,
    float scale) {
    extern __shared__ __nv_bfloat16 smem_kv[];
    __nv_bfloat16* k_tile = smem_kv;
    __nv_bfloat16* v_tile = smem_kv + kFlashBc * head_dim;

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
        const __nv_bfloat16* q_row =
            q + (static_cast<int64_t>(b) * seq_q + q_idx) * q_seq_stride
              + static_cast<int64_t>(head) * head_dim;
        for (int r = 0; r < elems_per_lane; ++r) {
            const int d = lane + r * kWarpSize;
            if (d < head_dim) {
                q_reg[r] = bf16_to_f32(q_row[d]) * scale;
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
                k_tile[idx] = f32_to_bf16(0.0f);
                v_tile[idx] = f32_to_bf16(0.0f);
            }
        }
        __syncthreads();

        if (q_valid) {
            // Compute Q_i . K_j for j = 0..tile_len-1; lane j retains score s_j in `my_score`.
            float my_score = -INFINITY;
            for (int j = 0; j < tile_len; ++j) {
                const __nv_bfloat16* k_row = k_tile + j * head_dim;
                float dot = 0.0f;
                for (int r = 0; r < elems_per_lane; ++r) {
                    const int d = lane + r * kWarpSize;
                    if (d < head_dim) {
                        dot = fmaf(q_reg[r], bf16_to_f32(k_row[d]), dot);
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
                const __nv_bfloat16* v_row = v_tile + j * head_dim;
                for (int r = 0; r < elems_per_lane; ++r) {
                    const int d = lane + r * kWarpSize;
                    if (d < head_dim) {
                        acc[r] = fmaf(pj, bf16_to_f32(v_row[d]), acc[r]);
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
        __nv_bfloat16* o_row =
            out + (static_cast<int64_t>(b) * seq_q + q_idx) * o_seq_stride
                + static_cast<int64_t>(head) * head_dim;
        for (int r = 0; r < elems_per_lane; ++r) {
            const int d = lane + r * kWarpSize;
            if (d < head_dim) {
                o_row[d] = f32_to_bf16(acc[r] * inv_l);
            }
        }
    }
}

// ============================================================================
// 6b. SM80+ BF16 Tensor-Core WMMA FlashAttention-2 SDPA (head_dim == 128)
//     Br = 64 (4 warps x 16 rows), Bc = 32, exact FP32 online softmax + FP32 O.
//     Fits strictly within 48 KiB dynamic shared memory (zero cudaFuncSetAttribute
//     needed -> 100% safe inside CUDA Graph capture).
// ============================================================================

constexpr int kWmmaWarps = 4;
constexpr int kWmmaBr = kWmmaWarps * 16;  // 64 query rows per CTA
constexpr int kWmmaBc = 32;               // 32 K/V tokens per tile
constexpr int kWmmaD = 128;               // FLUX.2 head_dim = 128
constexpr size_t kWmmaSmemBytes =
    static_cast<size_t>(kWmmaBr) * kWmmaD * sizeof(float)             // o_smem:  32 KiB
    + static_cast<size_t>(kWmmaBc) * kWmmaD * sizeof(__nv_bfloat16)   // kv_smem:  8 KiB
    + static_cast<size_t>(kWmmaBr) * kWmmaBc * sizeof(float);         // s_smem:   8 KiB -> 48 KiB exact

__global__ void __launch_bounds__(kWmmaWarps * kWarpSize) flash_sdpa_bf16_wmma_128_kernel(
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
    using namespace nvcuda;
    extern __shared__ unsigned char smem_raw[];

    float* o_smem = reinterpret_cast<float*>(smem_raw);  // [64, 128] float (32 KiB)
    __nv_bfloat16* kv_smem =
        reinterpret_cast<__nv_bfloat16*>(o_smem + kWmmaBr * kWmmaD);  // [32, 128] bf16 (8 KiB)
    float* s_smem =
        reinterpret_cast<float*>(kv_smem + kWmmaBc * kWmmaD);  // [64, 32] float (8 KiB)

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int q_block_start = blockIdx.x * kWmmaBr;
    const int head = blockIdx.y;
    const int b = blockIdx.z;

    const int64_t q_head_base =
        static_cast<int64_t>(b) * seq_q * q_seq_stride + static_cast<int64_t>(head) * kWmmaD;
    const int64_t k_head_base =
        static_cast<int64_t>(b) * seq_k * k_seq_stride + static_cast<int64_t>(head) * kWmmaD;
    const int64_t v_head_base =
        static_cast<int64_t>(b) * seq_k * v_seq_stride + static_cast<int64_t>(head) * kWmmaD;
    const int64_t o_head_base =
        static_cast<int64_t>(b) * seq_q * o_seq_stride + static_cast<int64_t>(head) * kWmmaD;

    // 1. Stage Q[64, 128] (16 KiB) transiently into o_smem (32 KiB), then load into registers.
    __nv_bfloat16* q_stage = reinterpret_cast<__nv_bfloat16*>(o_smem);
    constexpr int kQElems = kWmmaBr * kWmmaD;
    for (int idx = tid; idx < kQElems; idx += kWmmaWarps * kWarpSize) {
        const int r = idx / kWmmaD;
        const int d = idx % kWmmaD;
        const int q_row = q_block_start + r;
        q_stage[idx] =
            (q_row < seq_q) ? q[q_head_base + static_cast<int64_t>(q_row) * q_seq_stride + d]
                            : f32_to_bf16(0.0f);
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> q_frag[8];
    const __nv_bfloat16* q_warp_ptr = q_stage + warp * 16 * kWmmaD;
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        wmma::load_matrix_sync(q_frag[kt], q_warp_ptr + kt * 16, kWmmaD);
    }
    __syncthreads();

    // Zero o_smem[64, 128] floats before the K/V loop.
    for (int idx = tid; idx < kWmmaBr * kWmmaD; idx += kWmmaWarps * kWarpSize) {
        o_smem[idx] = 0.0f;
    }
    __syncthreads();

    float* o_warp = o_smem + warp * 16 * kWmmaD;
    float* s_warp = s_smem + warp * 16 * kWmmaBc;
    __nv_bfloat16* p_warp = reinterpret_cast<__nv_bfloat16*>(s_warp);

    float m_i[16];
    float l_i[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        m_i[r] = -INFINITY;
        l_i[r] = 0.0f;
    }

    constexpr int kKvElems = kWmmaBc * kWmmaD;
    const __nv_bfloat16 zero_bf16 = f32_to_bf16(0.0f);

    for (int k_start = 0; k_start < seq_k; k_start += kWmmaBc) {
        // 2a. Cooperative coalesced load of K[32, 128] into kv_smem.
        for (int idx = tid; idx < kKvElems; idx += kWmmaWarps * kWarpSize) {
            const int j = idx / kWmmaD;
            const int d = idx % kWmmaD;
            const int k_row = k_start + j;
            kv_smem[idx] =
                (k_row < seq_k)
                    ? k[k_head_base + static_cast<int64_t>(k_row) * k_seq_stride + d]
                    : zero_bf16;
        }
        __syncthreads();

        // 2b. S = Q[16, 128] @ K[32, 128]^T using BF16 Tensor Core WMMA -> s_warp[16, 32] float.
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> k_frag;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_s;
#pragma unroll
        for (int jt = 0; jt < 2; ++jt) {
            wmma::fill_fragment(acc_s, 0.0f);
            const __nv_bfloat16* k_tile_ptr = kv_smem + jt * 16 * kWmmaD;
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                wmma::load_matrix_sync(k_frag, k_tile_ptr + kt * 16, kWmmaD);
                wmma::mma_sync(acc_s, q_frag[kt], k_frag, acc_s);
            }
            wmma::store_matrix_sync(s_warp + jt * 16, acc_s, kWmmaBc, wmma::mem_row_major);
        }
        __syncthreads();

        // 2c. Cooperative coalesced load of V[32, 128] into kv_smem while scores reside in s_warp.
        for (int idx = tid; idx < kKvElems; idx += kWmmaWarps * kWarpSize) {
            const int j = idx / kWmmaD;
            const int d = idx % kWmmaD;
            const int v_row = k_start + j;
            kv_smem[idx] =
                (v_row < seq_k)
                    ? v[v_head_base + static_cast<int64_t>(v_row) * v_seq_stride + d]
                    : zero_bf16;
        }

        // 2d. Exact FP32 online softmax per row r=0..15 + O rescale + in-place P[16, 32] BF16 pack.
        // Safe in-place aliasing: row r reads float s_warp[r*32 + lane] (byte 128*r + 4*lane) and
        // writes bf16 p_warp[r*32 + lane] (byte 64*r + 2*lane), strictly behind unread rows r' > r.
        const bool col_valid = (k_start + lane) < seq_k;
        for (int r = 0; r < 16; ++r) {
            const float score = col_valid ? (s_warp[r * kWmmaBc + lane] * scale) : -INFINITY;
            const float m_tile = warp_reduce_max(score);
            const float m_new = fmaxf(m_i[r], m_tile);
            const float alpha =
                (m_i[r] == -INFINITY || m_new == -INFINITY) ? 0.0f : expf(m_i[r] - m_new);
            const float p = (col_valid && m_new > -INFINITY) ? expf(score - m_new) : 0.0f;
            const float l_tile = warp_reduce_sum(p);

            if (k_start > 0 && alpha != 1.0f) {
                float* o_row_ptr = o_warp + r * kWmmaD;
#pragma unroll
                for (int c = lane; c < kWmmaD; c += kWarpSize) {
                    o_row_ptr[c] *= alpha;
                }
            }
            p_warp[r * kWmmaBc + lane] = f32_to_bf16(p);
            l_i[r] = l_i[r] * alpha + l_tile;
            m_i[r] = m_new;
        }
        __syncthreads();

        // 2e. O[16, 128] += P[16, 32] @ V[32, 128] using BF16 Tensor Core WMMA.
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> p_frag0;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> p_frag1;
        wmma::load_matrix_sync(p_frag0, p_warp, kWmmaBc);
        wmma::load_matrix_sync(p_frag1, p_warp + 16, kWmmaBc);

        wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> v_frag;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_o;
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            wmma::load_matrix_sync(acc_o, o_warp + dt * 16, kWmmaD, wmma::mem_row_major);
            wmma::load_matrix_sync(v_frag, kv_smem + dt * 16, kWmmaD);
            wmma::mma_sync(acc_o, p_frag0, v_frag, acc_o);
            wmma::load_matrix_sync(v_frag, kv_smem + 16 * kWmmaD + dt * 16, kWmmaD);
            wmma::mma_sync(acc_o, p_frag1, v_frag, acc_o);
            wmma::store_matrix_sync(o_warp + dt * 16, acc_o, kWmmaD, wmma::mem_row_major);
        }
        __syncthreads();
    }

    // 3. Normalize by 1 / l_i[r] and store BF16 output.
    for (int r = 0; r < 16; ++r) {
        const int q_row = q_block_start + warp * 16 + r;
        if (q_row < seq_q) {
            const float inv_l = (l_i[r] > 0.0f) ? __fdiv_rn(1.0f, l_i[r]) : 0.0f;
            __nv_bfloat16* o_dst =
                out + o_head_base + static_cast<int64_t>(q_row) * o_seq_stride;
            const float* o_src = o_warp + r * kWmmaD;
#pragma unroll
            for (int c = lane; c < kWmmaD; c += kWarpSize) {
                o_dst[c] = f32_to_bf16(o_src[c] * inv_l);
            }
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

}  // namespace
}  // namespace ember

extern "C" {

int ember_rms_norm_bf16(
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
        ember::rms_norm_warp_kernel<kWarps><<<blocks, kWarps * 32, 0, stream>>>(
            x_bf, w_bf, o_bf, rows, dim, 1, dim, eps);
    } else {
        constexpr int kThreads = 256;
        ember::rms_norm_block_kernel<<<static_cast<unsigned int>(rows), kThreads, 0, stream>>>(
            x_bf, w_bf, o_bf, rows, dim, eps);
    }
    return static_cast<int>(cudaGetLastError());
}

int ember_qk_rms_norm_bf16(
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
    ember::rms_norm_warp_kernel<kWarps><<<blocks, kWarps * 32, 0, stream>>>(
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

int ember_adaln_modulate_bf16(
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
    ember::adaln_modulate_kernel<<<static_cast<unsigned int>(rows), kThreads, 0, stream>>>(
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

int ember_gated_residual_bf16(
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
    ember::gated_residual_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(sub),
        static_cast<const __nv_bfloat16*>(gate),
        rows,
        dim,
        rows_per_batch);
    return static_cast<int>(cudaGetLastError());
}

int ember_silu_bf16(
    const void* x,
    void* out,
    int64_t count,
    cudaStream_t stream) {
    if (count <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((count + kThreads - 1) / kThreads);
    ember::silu_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<__nv_bfloat16*>(out),
        count);
    return static_cast<int>(cudaGetLastError());
}

int ember_silu_mul_bf16(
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
    ember::silu_mul_kernel<<<blocks, kThreads, 0, stream>>>(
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

int ember_rope_4d_bf16(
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
    ember::rope_4d_kernel<<<blocks, kThreads, 0, stream>>>(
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

int ember_flash_sdpa_bf16(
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
        || head_dim > ember::kFlashMaxHeadDim) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t default_stride = static_cast<int64_t>(heads) * head_dim;
    const int64_t eff_q = q_seq_stride > 0 ? q_seq_stride : default_stride;
    const int64_t eff_k = k_seq_stride > 0 ? k_seq_stride : default_stride;
    const int64_t eff_v = v_seq_stride > 0 ? v_seq_stride : default_stride;
    const int64_t eff_o = o_seq_stride > 0 ? o_seq_stride : default_stride;
    const float eff_scale = scale > 0.0f ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));

    if (head_dim == ember::kWmmaD) {
        const dim3 grid(
            static_cast<unsigned int>((seq_q + ember::kWmmaBr - 1) / ember::kWmmaBr),
            static_cast<unsigned int>(heads),
            static_cast<unsigned int>(batch));
        const dim3 block(ember::kWmmaWarps * ember::kWarpSize, 1, 1);
        ember::flash_sdpa_bf16_wmma_128_kernel<<<grid, block, ember::kWmmaSmemBytes, stream>>>(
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

    const dim3 grid(
        static_cast<unsigned int>((seq_q + ember::kFlashWarps - 1) / ember::kFlashWarps),
        static_cast<unsigned int>(heads),
        static_cast<unsigned int>(batch));
    const dim3 block(ember::kFlashWarps * ember::kWarpSize, 1, 1);
    const size_t smem_bytes =
        2 * static_cast<size_t>(ember::kFlashBc) * static_cast<size_t>(head_dim)
        * sizeof(__nv_bfloat16);

    ember::flash_sdpa_bf16_kernel<<<grid, block, smem_bytes, stream>>>(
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

int ember_euler_step_bf16(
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
    ember::euler_step_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(pred),
        dt,
        count);
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
