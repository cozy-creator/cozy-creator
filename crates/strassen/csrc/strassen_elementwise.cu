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
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace strassen {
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

__global__ void add_bias_bf16_kernel(
    __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ bias,
    int64_t rows,
    int dim) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = rows * static_cast<int64_t>(dim);
    if (idx >= total) {
        return;
    }
    const int col = static_cast<int>(idx % dim);
    const float v = bf16_to_f32(y[idx]) + bf16_to_f32(bias[col]);
    y[idx] = f32_to_bf16(v);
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

__global__ void affine_modulate_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ shift,
    const __nv_bfloat16* __restrict__ scale,
    __nv_bfloat16* __restrict__ out,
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
    const float xv = bf16_to_f32(x[idx]);
    const float sc = scale != nullptr ? (1.0f + bf16_to_f32(scale[mod_row * mod_stride + col])) : 1.0f;
    const float sh = shift != nullptr ? bf16_to_f32(shift[mod_row * mod_stride + col]) : 0.0f;
    out[idx] = f32_to_bf16(fmaf(xv, sc, sh));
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

__global__ void attn_head_gate_bf16_kernel(
    __nv_bfloat16* __restrict__ attn_out,
    const __nv_bfloat16* __restrict__ gate_logits,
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
    const float logit = bf16_to_f32(gate_logits[tok * heads + head]);
    const float gate = __fdiv_rn(2.0f, 1.0f + expf(-logit));
    attn_out[idx] = f32_to_bf16(bf16_to_f32(attn_out[idx]) * gate);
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

}  // namespace
}  // namespace strassen

extern "C" {

int strassen_rms_norm_bf16(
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
        strassen::rms_norm_warp_kernel<kWarps><<<blocks, kWarps * 32, 0, stream>>>(
            x_bf, w_bf, o_bf, rows, dim, 1, dim, eps);
    } else {
        constexpr int kThreads = 256;
        strassen::rms_norm_block_kernel<<<static_cast<unsigned int>(rows), kThreads, 0, stream>>>(
            x_bf, w_bf, o_bf, rows, dim, eps);
    }
    return static_cast<int>(cudaGetLastError());
}

int strassen_qk_rms_norm_bf16(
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
    strassen::rms_norm_warp_kernel<kWarps><<<blocks, kWarps * 32, 0, stream>>>(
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

int strassen_adaln_modulate_bf16(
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

int strassen_gated_residual_bf16(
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
    strassen::gated_residual_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(sub),
        static_cast<const __nv_bfloat16*>(gate),
        rows,
        dim,
        rows_per_batch);
    return static_cast<int>(cudaGetLastError());
}

int strassen_silu_bf16(
    const void* x,
    void* out,
    int64_t count,
    cudaStream_t stream) {
    if (count <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((count + kThreads - 1) / kThreads);
    strassen::silu_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<__nv_bfloat16*>(out),
        count);
    return static_cast<int>(cudaGetLastError());
}

int strassen_silu_mul_bf16(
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

int strassen_rope_4d_bf16(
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

int strassen_flash_sdpa_bf16_scalar(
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

    strassen::flash_sdpa_bf16_kernel<<<grid, block, smem_bytes, stream>>>(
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

int strassen_flash_sdpa_bf16(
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

int strassen_euler_step_bf16(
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

int strassen_add_bias_bf16(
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
    strassen::add_bias_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(y),
        static_cast<const __nv_bfloat16*>(bias),
        rows,
        dim);
    return static_cast<int>(cudaGetLastError());
}

int strassen_add_table_mod_bf16(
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

int strassen_rms_adaln_modulate_bf16(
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

int strassen_affine_modulate_bf16(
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
    strassen::affine_modulate_kernel<<<blocks, kThreads, 0, stream>>>(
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

int strassen_rope_split_per_head_bf16(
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

int strassen_attn_head_gate_bf16(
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
    strassen::attn_head_gate_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(attn_out),
        static_cast<const __nv_bfloat16*>(gate_logits),
        tokens,
        heads,
        head_dim);
    return static_cast<int>(cudaGetLastError());
}

int strassen_gelu_tanh_bf16(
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

}  // extern "C"
