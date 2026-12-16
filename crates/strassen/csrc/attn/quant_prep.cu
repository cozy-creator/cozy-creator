// SPDX-License-Identifier: Apache-2.0
// High-occupancy quantization & preparation kernels for Strassen attention:
// - Deterministic int64 K-mean (`SUM_ONE = 2^20`)
// - 1-pass fused Q/K INT8 quantizers + Sol 64-token block-mean pooling
// - Warp-tiled 2-pass pre-transposed INT8 V quantizer (current-call V-scales x 1.1) + Sol V_m pooling
// - Full-GPU chunked FP8 Hadamard-128 quantizer (zero cudaMalloc, CUDA Graph safe)

#include "common.cuh"

namespace strassen_attn {
namespace {

// ============================================================================
// 1. Deterministic Fixed-Point int64 K-Mean (`SUM_ONE = 2^20`)
// ============================================================================

__global__ void __launch_bounds__(kThreads) attn_kmean_i64_kernel(
    const __nv_bfloat16* __restrict__ k,
    int64_t* __restrict__ k_sum_i64,
    int heads,
    int seq_k,
    int64_t k_seq_stride) {
    const int chunk = blockIdx.x;
    const int head = blockIdx.y;
    const int b = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t bh = static_cast<int64_t>(b) * heads + head;

    const __nv_bfloat16* k_head =
        k + static_cast<int64_t>(b) * seq_k * k_seq_stride + static_cast<int64_t>(head) * kHeadDim + lane * 4;
    const int row_start = chunk * kKMeanChunkRows;
    const int row_end = min(seq_k, row_start + kKMeanChunkRows);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int r = row_start + warp; r < row_end; r += kWarps) {
        float v[4];
        load_bf16x4(k_head + static_cast<int64_t>(r) * k_seq_stride, v);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            acc[c] += v[c];
        }
    }

    __shared__ float part[kWarps][kHeadDim];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        part[warp][lane * 4 + c] = acc[c];
    }
    __syncthreads();

    if (tid < kHeadDim) {
        float block_sum = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            block_sum += part[w][tid];
        }
        atomicAdd(
            reinterpret_cast<unsigned long long*>(&k_sum_i64[bh * kHeadDim + tid]),
            static_cast<unsigned long long>(__float2ll_rn(block_sum * kSumOne)));
    }
}

// ============================================================================
// 2. Single-Read Fused Q INT8 Quantizer (+ Optional Sol Q_c Mean Pooling)
// ============================================================================

template <bool kEmitQc>
__global__ void __launch_bounds__(kThreads) attn_quant_q_fused_kernel(
    const __nv_bfloat16* __restrict__ q,
    int8_t* __restrict__ q_i8,
    float* __restrict__ q_scale,
    __nv_bfloat16* __restrict__ q_c,
    int heads,
    int seq_q,
    int q_cta_start,
    int num_q_cta,
    int num_q_blk,
    int seq_q_pad,
    int64_t q_seq_stride) {
    const int cta = blockIdx.x + q_cta_start;
    const int head = blockIdx.y;
    const int b = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t bh = static_cast<int64_t>(b) * heads + head;

    const __nv_bfloat16* q_head =
        q + static_cast<int64_t>(b) * seq_q * q_seq_stride + static_cast<int64_t>(head) * kHeadDim;
    int8_t* q_dst = q_i8 + bh * static_cast<int64_t>(seq_q_pad) * kHeadDim;
    const int r0 = cta * kCtaQ + warp * 16;

    // Cache 16 rows x 4 BF16 in registers (32 uint32 regs) for a single HBM read of Q.
    uint2 q_buf[16];
    float amax = 0.0f;
    float q_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int dr = 0; dr < 16; ++dr) {
        const int row = r0 + dr;
        if (row < seq_q) {
            const uint2 raw = load_bf16x4_u2(q_head + static_cast<int64_t>(row) * q_seq_stride + lane * 4);
            q_buf[dr] = raw;
            float v[4];
            unpack_bf16x4_u2(raw, v);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                amax = fmaxf(amax, fabsf(v[c]));
                if (kEmitQc) {
                    q_sum[c] += v[c];
                }
            }
        } else {
            q_buf[dr] = make_uint2(0u, 0u);
        }
    }

    amax = warp_reduce_max(amax);
    const float scale = fmaxf(amax / 127.0f, kMinScale);
    const float inv_scale = 1.0f / scale;
    if (lane == 0) {
        q_scale[bh * static_cast<int64_t>(num_q_cta * kWarps) + cta * kWarps + warp] = scale;
    }

#pragma unroll
    for (int dr = 0; dr < 16; ++dr) {
        const int row = r0 + dr;
        uint32_t* dst32 =
            reinterpret_cast<uint32_t*>(q_dst + static_cast<int64_t>(row) * kHeadDim + lane * 4);
        if (row < seq_q) {
            float v[4];
            unpack_bf16x4_u2(q_buf[dr], v);
            *dst32 = pack_s8x4(
                quant_s8(v[0], inv_scale),
                quant_s8(v[1], inv_scale),
                quant_s8(v[2], inv_scale),
                quant_s8(v[3], inv_scale));
        } else {
            *dst32 = 0u;
        }
    }

    if (kEmitQc) {
        __shared__ float s_qsum[kWarps][kHeadDim];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            s_qsum[warp][lane * 4 + c] = q_sum[c];
        }
        __syncthreads();

        const int half_idx = tid >> 7;  // 0 -> qi0 = 2*cta, 1 -> qi1 = 2*cta + 1
        const int d = tid & 127;
        const int qi = cta * 2 + half_idx;
        if (qi < num_q_blk) {
            const int len = min(kSolBlockQ, seq_q - qi * kSolBlockQ);
            const int wb = half_idx * 4;
            const float total =
                s_qsum[wb][d] + s_qsum[wb + 1][d] + s_qsum[wb + 2][d] + s_qsum[wb + 3][d];
            const float inv = (len > 0) ? (1.0f / static_cast<float>(len)) : 0.0f;
            q_c[(bh * num_q_blk + qi) * kHeadDim + d] = f32_to_bf16(total * inv);
        }
    }
}

// ============================================================================
// 3. Single-Read Fused K INT8 Quantizer (+ Optional Sol Centered K_c Pooling)
// ============================================================================

template <bool kEmitKc>
__global__ void __launch_bounds__(kThreads) attn_quant_k_fused_kernel(
    const __nv_bfloat16* __restrict__ k,
    const int64_t* __restrict__ k_sum_i64,
    const float* __restrict__ prev_k_mean,
    float* __restrict__ next_k_mean,
    int8_t* __restrict__ k_i8,
    float* __restrict__ k_scale,
    __nv_bfloat16* __restrict__ k_c,
    int heads,
    int seq_k,
    int num_k_blk,
    int seq_k_pad,
    int64_t k_seq_stride) {
    const int blk = blockIdx.x;
    const int head = blockIdx.y;
    const int b = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t bh = static_cast<int64_t>(b) * heads + head;

    __shared__ float k_mean_s[kHeadDim];
    __shared__ float smem8[kWarps];

    if (tid < kHeadDim) {
        float km = 0.0f;
        if (prev_k_mean == nullptr || (blk == 0 && next_k_mean != nullptr)) {
            const float cur_mean =
                static_cast<float>(k_sum_i64[bh * kHeadDim + tid]) /
                (static_cast<float>(seq_k) * kSumOne);
            if (blk == 0 && next_k_mean != nullptr) {
                next_k_mean[bh * kHeadDim + tid] = cur_mean;
            }
            km = cur_mean;
        }
        if (prev_k_mean != nullptr) {
            km = prev_k_mean[bh * kHeadDim + tid];
        }
        k_mean_s[tid] = km;
    }
    __syncthreads();

    float km_reg[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        km_reg[c] = k_mean_s[lane * 4 + c];
    }

    const __nv_bfloat16* k_head =
        k + static_cast<int64_t>(b) * seq_k * k_seq_stride + static_cast<int64_t>(head) * kHeadDim;
    int8_t* k_dst = k_i8 + bh * static_cast<int64_t>(seq_k_pad) * kHeadDim;
    const int r0 = blk * kSolBlockK + warp * 8;

    // Cache 8 rows x 4 BF16 in registers (16 uint32 regs) for a single HBM read of K.
    uint2 k_buf[8];
    float amax = 0.0f;
    float k_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int dr = 0; dr < 8; ++dr) {
        const int row = r0 + dr;
        if (row < seq_k) {
            const uint2 raw = load_bf16x4_u2(k_head + static_cast<int64_t>(row) * k_seq_stride + lane * 4);
            k_buf[dr] = raw;
            float v[4];
            unpack_bf16x4_u2(raw, v);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float centered = v[c] - km_reg[c];
                amax = fmaxf(amax, fabsf(centered));
                if (kEmitKc) {
                    k_sum[c] += centered;
                }
            }
        } else {
            k_buf[dr] = make_uint2(0u, 0u);
        }
    }

    const float cta_amax = block_reduce_max_8w(amax, smem8);
    const float scale = fmaxf(cta_amax / 127.0f, kMinScale);
    const float inv_scale = 1.0f / scale;
    if (tid == 0) {
        k_scale[bh * num_k_blk + blk] = scale;
    }

#pragma unroll
    for (int dr = 0; dr < 8; ++dr) {
        const int row = r0 + dr;
        uint32_t* dst32 =
            reinterpret_cast<uint32_t*>(k_dst + static_cast<int64_t>(row) * kHeadDim + lane * 4);
        if (row < seq_k) {
            float v[4];
            unpack_bf16x4_u2(k_buf[dr], v);
            *dst32 = pack_s8x4(
                quant_s8(v[0] - km_reg[0], inv_scale),
                quant_s8(v[1] - km_reg[1], inv_scale),
                quant_s8(v[2] - km_reg[2], inv_scale),
                quant_s8(v[3] - km_reg[3], inv_scale));
        } else {
            *dst32 = 0u;
        }
    }

    if (kEmitKc) {
        __shared__ float s_ksum[kWarps][kHeadDim];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            s_ksum[warp][lane * 4 + c] = k_sum[c];
        }
        __syncthreads();

        if (tid < kHeadDim) {
            float total = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                total += s_ksum[w][tid];
            }
            const int len = min(kSolBlockK, seq_k - blk * kSolBlockK);
            const float inv = (len > 0) ? (1.0f / static_cast<float>(len)) : 0.0f;
            k_c[(bh * num_k_blk + blk) * kHeadDim + tid] = f32_to_bf16(total * inv);
        }
    }
}

// ============================================================================
// 4. Warp-Tiled 2-Pass Pre-Transposed INT8 V Quantizer (Current-Call x 1.1)
//    + Optional Fused Sol V_m Block-Mean Pooling
// ============================================================================

__global__ void __launch_bounds__(kThreads) attn_quant_v_pass1_amax_kernel(
    const __nv_bfloat16* __restrict__ v,
    float* __restrict__ v_amax_partial,
    int heads,
    int seq_k,
    int num_v_chunks,
    int64_t v_seq_stride) {
    const int chunk = blockIdx.x;
    const int head = blockIdx.y;
    const int b = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t bh = static_cast<int64_t>(b) * heads + head;

    const __nv_bfloat16* v_head =
        v + static_cast<int64_t>(b) * seq_k * v_seq_stride + static_cast<int64_t>(head) * kHeadDim + lane * 4;
    const int row_start = chunk * kVChunkRows;
    const int row_end = min(seq_k, row_start + kVChunkRows);

    float amax[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int r = row_start + warp; r < row_end; r += kWarps) {
        float vals[4];
        load_bf16x4(v_head + static_cast<int64_t>(r) * v_seq_stride, vals);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            amax[c] = fmaxf(amax[c], fabsf(vals[c]));
        }
    }

    __shared__ float s_amax[kWarps][kHeadDim];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        s_amax[warp][lane * 4 + c] = amax[c];
    }
    __syncthreads();

    if (tid < kHeadDim) {
        float m = s_amax[0][tid];
#pragma unroll
        for (int w = 1; w < kWarps; ++w) {
            m = fmaxf(m, s_amax[w][tid]);
        }
        v_amax_partial[(bh * num_v_chunks + chunk) * kHeadDim + tid] = m;
    }
}

__global__ void __launch_bounds__(kHeadDim) attn_quant_v_reduce_scale_kernel(
    const float* __restrict__ v_amax_partial,
    float* __restrict__ v_scale,
    int heads,
    int num_v_chunks) {
    const int head = blockIdx.x;
    const int b = blockIdx.y;
    const int d = threadIdx.x;  // 0..127
    const int64_t bh = static_cast<int64_t>(b) * heads + head;

    const float* src = v_amax_partial + bh * num_v_chunks * kHeadDim + d;
    float amax = 0.0f;
    for (int c = 0; c < num_v_chunks; ++c) {
        amax = fmaxf(amax, src[static_cast<int64_t>(c) * kHeadDim]);
    }
    // Always current-call per-channel V-scales x 1.1 safety factor (never cached across steps).
    v_scale[bh * kHeadDim + d] = fmaxf((amax / 127.0f) * kVScaleSafety, kMinScale);
}

template <bool kEmitVm>
__global__ void __launch_bounds__(kThreads) attn_quant_v_pass2_transpose_kernel(
    const __nv_bfloat16* __restrict__ v,
    const float* __restrict__ v_scale,
    int8_t* __restrict__ v_i8_t,
    __nv_bfloat16* __restrict__ v_m,
    int heads,
    int seq_k,
    int num_k_blk,
    int seq_k_pad,
    int64_t v_seq_stride) {
    const int blk = blockIdx.x;
    const int head = blockIdx.y;
    const int b = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t bh = static_cast<int64_t>(b) * heads + head;

    __shared__ float s_inv_scale[kHeadDim];
    // 64 rows x 132 bytes (+4 byte padding avoids 32-way bank conflicts during transpose read).
    __shared__ __align__(16) int8_t s_tile[kSolBlockK][kHeadDim + 4];

    if (tid < kHeadDim) {
        s_inv_scale[tid] = 1.0f / v_scale[bh * kHeadDim + tid];
    }
    __syncthreads();

    float inv_s[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        inv_s[c] = s_inv_scale[lane * 4 + c];
    }

    const __nv_bfloat16* v_head =
        v + static_cast<int64_t>(b) * seq_k * v_seq_stride + static_cast<int64_t>(head) * kHeadDim;
    const int k_block_start = blk * kSolBlockK;
    const int r_base = warp * 8;

    float v_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int dr = 0; dr < 8; ++dr) {
        const int r_local = r_base + dr;
        const int g_row = k_block_start + r_local;
        uint32_t* smem32 = reinterpret_cast<uint32_t*>(&s_tile[r_local][lane * 4]);
        if (g_row < seq_k) {
            float vals[4];
            load_bf16x4(v_head + static_cast<int64_t>(g_row) * v_seq_stride + lane * 4, vals);
            *smem32 = pack_s8x4(
                quant_s8(vals[0], inv_s[0]),
                quant_s8(vals[1], inv_s[1]),
                quant_s8(vals[2], inv_s[2]),
                quant_s8(vals[3], inv_s[3]));
            if (kEmitVm) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    v_sum[c] += vals[c];
                }
            }
        } else {
            *smem32 = 0u;
        }
    }
    __syncthreads();

    // Coalesced 8-byte (`uint2`) transposed stores into `v_i8_t[B, H, D=128, seq_k_pad]`:
    // 8 consecutive lanes (`k_group = 0..7`) write 64 contiguous bytes for one channel `d`.
    int8_t* v_t_head = v_i8_t + bh * static_cast<int64_t>(kHeadDim) * static_cast<int64_t>(seq_k_pad);
    const int k_group = tid & 7;      // 0..7 -> k offsets 0, 8, ..., 56
    const int k_off = k_group * 8;
    const int d_base = tid >> 3;      // 0..31
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int d = d_base + it * 32;
        uint2 packed;
        packed.x = pack_s8x4(
            s_tile[k_off + 0][d], s_tile[k_off + 1][d], s_tile[k_off + 2][d], s_tile[k_off + 3][d]);
        packed.y = pack_s8x4(
            s_tile[k_off + 4][d], s_tile[k_off + 5][d], s_tile[k_off + 6][d], s_tile[k_off + 7][d]);
        *reinterpret_cast<uint2*>(
            v_t_head + static_cast<int64_t>(d) * seq_k_pad + k_block_start + k_off) = packed;
    }

    if (kEmitVm) {
        __shared__ float s_vm[kWarps][kHeadDim];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            s_vm[warp][lane * 4 + c] = v_sum[c];
        }
        __syncthreads();

        if (tid < kHeadDim) {
            float total = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                total += s_vm[w][tid];
            }
            const int len = min(kSolBlockK, seq_k - k_block_start);
            const float inv = (len > 0) ? (1.0f / static_cast<float>(len)) : 0.0f;
            v_m[(bh * num_k_blk + blk) * kHeadDim + tid] = f32_to_bf16(total * inv);
        }
    }
}

// ============================================================================
// 5. Full-GPU Chunked FP8 Hadamard-128 Quantizer (`amax / 440.0f`, E4M3fn)
// ============================================================================

__global__ void __launch_bounds__(kThreads) attn_fp8_hadamard_amax_chunk_kernel(
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ head_amax,
    int heads,
    int seq_len,
    int64_t x_seq_stride) {
    const int chunk = blockIdx.x;
    const int head = blockIdx.y;
    const int b = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t bh = static_cast<int64_t>(b) * heads + head;

    __shared__ float smem8[kWarps];
    const __nv_bfloat16* x_head =
        x + static_cast<int64_t>(b) * seq_len * x_seq_stride + static_cast<int64_t>(head) * kHeadDim + lane * 4;
    const int row_start = chunk * kFp8AmaxChunkRows;
    const int row_end = min(seq_len, row_start + kFp8AmaxChunkRows);

    float amax = 0.0f;
    for (int t = row_start + warp; t < row_end; t += kWarps) {
        float v[4];
        load_bf16x4(x_head + static_cast<int64_t>(t) * x_seq_stride, v);
        hadamard_rotate_128(v, lane);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            amax = fmaxf(amax, fabsf(v[c]));
        }
    }
    const float block_max = block_reduce_max_8w(amax, smem8);
    if (tid == 0 && !isnan(block_max) && block_max > 0.0f) {
        // Non-negative finite IEEE-754 floats preserve exact order under uint32_t atomicMax.
        atomicMax(reinterpret_cast<unsigned int*>(&head_amax[bh]), __float_as_uint(block_max));
    }
}

__global__ void __launch_bounds__(128) attn_fp8_hadamard_finalize_descale_kernel(
    float* __restrict__ head_descale,
    int total_bh) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_bh) {
        head_descale[idx] = fmaxf(head_descale[idx] / kFp8E4m3Max, kMinScale);
    }
}

__global__ void __launch_bounds__(kThreads) attn_fp8_hadamard_quant_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ head_descale,
    uint8_t* __restrict__ out_fp8,
    int heads,
    int seq_len,
    int64_t x_seq_stride) {
    const int token_blk = blockIdx.x;
    const int head = blockIdx.y;
    const int b = blockIdx.z;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int t = token_blk * kWarps + warp;
    if (t >= seq_len) {
        return;
    }

    const int64_t bh = static_cast<int64_t>(b) * heads + head;
    const float inv_scale = 1.0f / head_descale[bh];
    const __nv_bfloat16* p =
        x + (static_cast<int64_t>(b) * seq_len + t) * x_seq_stride + static_cast<int64_t>(head) * kHeadDim + lane * 4;
    float v[4];
    load_bf16x4(p, v);
    hadamard_rotate_128(v, lane);

    uint8_t* dst =
        out_fp8 + ((static_cast<int64_t>(b) * seq_len + t) * heads + head) * kHeadDim + lane * 4;
    const uint32_t packed = pack_u8x4(
        float_to_fp8_e4m3fn(v[0] * inv_scale),
        float_to_fp8_e4m3fn(v[1] * inv_scale),
        float_to_fp8_e4m3fn(v[2] * inv_scale),
        float_to_fp8_e4m3fn(v[3] * inv_scale));
    if ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0u) {
        *reinterpret_cast<uint32_t*>(dst) = packed;
    } else {
        dst[0] = static_cast<uint8_t>(packed & 0xffu);
        dst[1] = static_cast<uint8_t>((packed >> 8) & 0xffu);
        dst[2] = static_cast<uint8_t>((packed >> 16) & 0xffu);
        dst[3] = static_cast<uint8_t>((packed >> 24) & 0xffu);
    }
}

// ============================================================================
// 6. Warp-Tiled 2-Pass Pre-Transposed FP8 E4M3fn V Quantizer (`amax / 440.0f`)
//    Shared by Hopper `sm_90a` Sage2Fp8/SolWgmma and Blackwell `sm_100a/103a` Fp8Dense/SolFp8
// ============================================================================

__global__ void __launch_bounds__(kHeadDim) attn_quant_v_fp8_reduce_scale_kernel(
    const float* __restrict__ v_amax_partial,
    float* __restrict__ v_scale,
    int heads,
    int num_v_chunks) {
    const int head = blockIdx.x;
    const int b = blockIdx.y;
    const int d = threadIdx.x;  // 0..127
    const int64_t bh = static_cast<int64_t>(b) * heads + head;

    const float* src = v_amax_partial + bh * num_v_chunks * kHeadDim + d;
    float amax = 0.0f;
    for (int c = 0; c < num_v_chunks; ++c) {
        amax = fmaxf(amax, src[static_cast<int64_t>(c) * kHeadDim]);
    }
    // Always current-call per-channel E4M3fn V-scales (never cached across steps).
    v_scale[bh * kHeadDim + d] = fmaxf(amax / kFp8E4m3Max, kMinScale);
}

template <bool kEmitVm>
__global__ void __launch_bounds__(kThreads) attn_quant_v_fp8_pass2_transpose_kernel(
    const __nv_bfloat16* __restrict__ v,
    const float* __restrict__ v_scale,
    uint8_t* __restrict__ v_f8_t,
    __nv_bfloat16* __restrict__ v_m,
    int heads,
    int seq_k,
    int num_k_blk,
    int seq_k_pad,
    int64_t v_seq_stride) {
    const int blk = blockIdx.x;
    const int head = blockIdx.y;
    const int b = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t bh = static_cast<int64_t>(b) * heads + head;

    __shared__ float s_inv_scale[kHeadDim];
    __shared__ __align__(16) uint8_t s_tile[kSolBlockK][kHeadDim + 4];

    if (tid < kHeadDim) {
        s_inv_scale[tid] = 1.0f / v_scale[bh * kHeadDim + tid];
    }
    __syncthreads();

    float inv_s[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        inv_s[c] = s_inv_scale[lane * 4 + c];
    }

    const __nv_bfloat16* v_head =
        v + static_cast<int64_t>(b) * seq_k * v_seq_stride + static_cast<int64_t>(head) * kHeadDim;
    const int k_block_start = blk * kSolBlockK;
    const int r_base = warp * 8;

    float v_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int dr = 0; dr < 8; ++dr) {
        const int r_local = r_base + dr;
        const int g_row = k_block_start + r_local;
        uint32_t* smem32 = reinterpret_cast<uint32_t*>(&s_tile[r_local][lane * 4]);
        if (g_row < seq_k) {
            float vals[4];
            load_bf16x4(v_head + static_cast<int64_t>(g_row) * v_seq_stride + lane * 4, vals);
            *smem32 = float4_to_fp8_e4m3fn_x4(
                vals[0] * inv_s[0],
                vals[1] * inv_s[1],
                vals[2] * inv_s[2],
                vals[3] * inv_s[3]);
            if (kEmitVm && blk < num_k_blk) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    v_sum[c] += vals[c];
                }
            }
        } else {
            *smem32 = 0u;
        }
    }
    __syncthreads();

    // Coalesced 8-byte (`uint2`) transposed stores into `v_f8_t[B, H, D=128, seq_k_pad]`.
    uint8_t* v_t_head = v_f8_t + bh * static_cast<int64_t>(kHeadDim) * static_cast<int64_t>(seq_k_pad);
    const int k_group = tid & 7;
    const int k_off = k_group * 8;
    const int d_base = tid >> 3;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int d = d_base + it * 32;
        uint2 packed;
        packed.x = pack_u8x4(
            s_tile[k_off + 0][d], s_tile[k_off + 1][d], s_tile[k_off + 2][d], s_tile[k_off + 3][d]);
        packed.y = pack_u8x4(
            s_tile[k_off + 4][d], s_tile[k_off + 5][d], s_tile[k_off + 6][d], s_tile[k_off + 7][d]);
        *reinterpret_cast<uint2*>(
            v_t_head + static_cast<int64_t>(d) * seq_k_pad + k_block_start + k_off) = packed;
    }

    if (kEmitVm && blk < num_k_blk) {
        __shared__ float s_vm[kWarps][kHeadDim];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            s_vm[warp][lane * 4 + c] = v_sum[c];
        }
        __syncthreads();

        if (tid < kHeadDim) {
            float total = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                total += s_vm[w][tid];
            }
            const int len = min(kSolBlockK, seq_k - k_block_start);
            const float inv = (len > 0) ? (1.0f / static_cast<float>(len)) : 0.0f;
            v_m[(bh * num_k_blk + blk) * kHeadDim + tid] = f32_to_bf16(total * inv);
        }
    }
}

// ============================================================================
// 7. Head-Major Padded FP8 Hadamard-128 Quantizer (+ Optional Unrotated Sol x_c)
// ============================================================================

template <bool kEmitXc>
__global__ void __launch_bounds__(kThreads) attn_fp8_hadamard_quant_bhsd_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ head_descale,
    uint8_t* __restrict__ out_fp8_bhsd,
    __nv_bfloat16* __restrict__ x_c,
    int heads,
    int seq_len,
    int seq_pad,
    int num_blk,
    int64_t x_seq_stride) {
    const int blk = blockIdx.x;  // 64-token block covering [0..seq_pad)
    const int head = blockIdx.y;
    const int b = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t bh = static_cast<int64_t>(b) * heads + head;

    const float inv_scale = 1.0f / head_descale[bh];
    const __nv_bfloat16* x_head =
        x + static_cast<int64_t>(b) * seq_len * x_seq_stride + static_cast<int64_t>(head) * kHeadDim + lane * 4;
    uint8_t* dst_head = out_fp8_bhsd + bh * static_cast<int64_t>(seq_pad) * kHeadDim + lane * 4;

    const int blk_start = blk * kSolBlockQ;
    const int r0 = blk_start + warp * 8;
    float x_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
    for (int dr = 0; dr < 8; ++dr) {
        const int row = r0 + dr;
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(dst_head + static_cast<int64_t>(row) * kHeadDim);
        if (row < seq_len) {
            float v[4];
            load_bf16x4(x_head + static_cast<int64_t>(row) * x_seq_stride, v);
            if (kEmitXc && blk < num_blk) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    x_sum[c] += v[c];
                }
            }
            hadamard_rotate_128(v, lane);
            *dst32 = float4_to_fp8_e4m3fn_x4(
                v[0] * inv_scale,
                v[1] * inv_scale,
                v[2] * inv_scale,
                v[3] * inv_scale);
        } else {
            *dst32 = 0u;
        }
    }

    if (kEmitXc && blk < num_blk) {
        __shared__ float s_xsum[kWarps][kHeadDim];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            s_xsum[warp][lane * 4 + c] = x_sum[c];
        }
        __syncthreads();

        if (tid < kHeadDim) {
            float total = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                total += s_xsum[w][tid];
            }
            const int len = min(kSolBlockQ, seq_len - blk_start);
            const float inv = (len > 0) ? (1.0f / static_cast<float>(len)) : 0.0f;
            x_c[(bh * num_blk + blk) * kHeadDim + tid] = f32_to_bf16(total * inv);
        }
    }
}

}  // namespace

// ============================================================================
// Host Launch Wrappers
// ============================================================================

cudaError_t launch_kmean_i64(
    const __nv_bfloat16* k,
    int64_t* k_sum_i64,
    int batch,
    int heads,
    int seq_k,
    int64_t k_seq_stride,
    cudaStream_t stream) {
    const size_t k_sum_bytes =
        static_cast<size_t>(batch) * static_cast<size_t>(heads) * static_cast<size_t>(kHeadDim) * sizeof(int64_t);
    cudaError_t err = cudaMemsetAsync(k_sum_i64, 0, k_sum_bytes, stream);
    if (err != cudaSuccess) {
        return err;
    }
    const dim3 grid(ceil_div(seq_k, kKMeanChunkRows), heads, batch);
    attn_kmean_i64_kernel<<<grid, kThreads, 0, stream>>>(
        k, k_sum_i64, heads, seq_k, k_seq_stride);
    return cudaGetLastError();
}

cudaError_t launch_quant_q_fused(
    const __nv_bfloat16* q,
    int8_t* q_i8,
    float* q_scale,
    __nv_bfloat16* q_c,
    int batch,
    int heads,
    int seq_q,
    int q_cta_start,
    int num_q_cta,
    int num_q_blk,
    int seq_q_pad,
    int64_t q_seq_stride,
    cudaStream_t stream) {
    const int active_ctas = num_q_cta - q_cta_start;
    if (active_ctas <= 0) {
        return cudaSuccess;
    }
    const dim3 grid(active_ctas, heads, batch);
    if (q_c != nullptr) {
        attn_quant_q_fused_kernel<true><<<grid, kThreads, 0, stream>>>(
            q, q_i8, q_scale, q_c, heads, seq_q, q_cta_start, num_q_cta, num_q_blk,
            seq_q_pad, q_seq_stride);
    } else {
        attn_quant_q_fused_kernel<false><<<grid, kThreads, 0, stream>>>(
            q, q_i8, q_scale, nullptr, heads, seq_q, q_cta_start, num_q_cta, num_q_blk,
            seq_q_pad, q_seq_stride);
    }
    return cudaGetLastError();
}

cudaError_t launch_quant_k_fused(
    const __nv_bfloat16* k,
    const int64_t* k_sum_i64,
    const float* prev_k_mean,
    float* next_k_mean,
    int8_t* k_i8,
    float* k_scale,
    __nv_bfloat16* k_c,
    int batch,
    int heads,
    int seq_k,
    int num_k_blk,
    int seq_k_pad,
    int64_t k_seq_stride,
    cudaStream_t stream) {
    const dim3 grid(num_k_blk, heads, batch);
    if (k_c != nullptr) {
        attn_quant_k_fused_kernel<true><<<grid, kThreads, 0, stream>>>(
            k, k_sum_i64, prev_k_mean, next_k_mean, k_i8, k_scale, k_c,
            heads, seq_k, num_k_blk, seq_k_pad, k_seq_stride);
    } else {
        attn_quant_k_fused_kernel<false><<<grid, kThreads, 0, stream>>>(
            k, k_sum_i64, prev_k_mean, next_k_mean, k_i8, k_scale, nullptr,
            heads, seq_k, num_k_blk, seq_k_pad, k_seq_stride);
    }
    return cudaGetLastError();
}

cudaError_t launch_quant_v_transposed(
    const __nv_bfloat16* v,
    float* v_amax_partial,
    int8_t* v_i8_t,
    float* v_scale,
    __nv_bfloat16* v_m,
    int batch,
    int heads,
    int seq_k,
    int num_k_blk,
    int num_v_chunks,
    int seq_k_pad,
    int64_t v_seq_stride,
    cudaStream_t stream) {
    const dim3 amax_grid(num_v_chunks, heads, batch);
    attn_quant_v_pass1_amax_kernel<<<amax_grid, kThreads, 0, stream>>>(
        v, v_amax_partial, heads, seq_k, num_v_chunks, v_seq_stride);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err;
    }

    const dim3 red_grid(heads, batch, 1);
    attn_quant_v_reduce_scale_kernel<<<red_grid, kHeadDim, 0, stream>>>(
        v_amax_partial, v_scale, heads, num_v_chunks);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err;
    }

    const dim3 quant_grid(num_k_blk, heads, batch);
    if (v_m != nullptr) {
        attn_quant_v_pass2_transpose_kernel<true><<<quant_grid, kThreads, 0, stream>>>(
            v, v_scale, v_i8_t, v_m, heads, seq_k, num_k_blk, seq_k_pad, v_seq_stride);
    } else {
        attn_quant_v_pass2_transpose_kernel<false><<<quant_grid, kThreads, 0, stream>>>(
            v, v_scale, v_i8_t, nullptr, heads, seq_k, num_k_blk, seq_k_pad, v_seq_stride);
    }
    return cudaGetLastError();
}

cudaError_t launch_fp8_hadamard_quant(
    const __nv_bfloat16* x,
    uint8_t* out_fp8,
    float* out_descale,
    int batch,
    int heads,
    int seq_len,
    int64_t x_seq_stride,
    cudaStream_t stream) {
    const int total_bh = batch * heads;
    cudaError_t err = cudaMemsetAsync(
        out_descale, 0, static_cast<size_t>(total_bh) * sizeof(float), stream);
    if (err != cudaSuccess) {
        return err;
    }

    const dim3 amax_grid(ceil_div(seq_len, kFp8AmaxChunkRows), heads, batch);
    attn_fp8_hadamard_amax_chunk_kernel<<<amax_grid, kThreads, 0, stream>>>(
        x, out_descale, heads, seq_len, x_seq_stride);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err;
    }

    attn_fp8_hadamard_finalize_descale_kernel<<<ceil_div(total_bh, 128), 128, 0, stream>>>(
        out_descale, total_bh);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err;
    }

    const dim3 quant_grid(ceil_div(seq_len, kWarps), heads, batch);
    attn_fp8_hadamard_quant_kernel<<<quant_grid, kThreads, 0, stream>>>(
        x, out_descale, out_fp8, heads, seq_len, x_seq_stride);
    return cudaGetLastError();
}

cudaError_t launch_quant_v_fp8_transposed(
    const __nv_bfloat16* v,
    float* v_amax_partial,
    uint8_t* v_f8_t,
    float* v_scale,
    __nv_bfloat16* v_m,
    int batch,
    int heads,
    int seq_k,
    int num_k_blk,
    int num_v_chunks,
    int seq_k_pad,
    int64_t v_seq_stride,
    cudaStream_t stream) {
    const dim3 amax_grid(num_v_chunks, heads, batch);
    attn_quant_v_pass1_amax_kernel<<<amax_grid, kThreads, 0, stream>>>(
        v, v_amax_partial, heads, seq_k, num_v_chunks, v_seq_stride);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err;
    }

    const dim3 red_grid(heads, batch, 1);
    attn_quant_v_fp8_reduce_scale_kernel<<<red_grid, kHeadDim, 0, stream>>>(
        v_amax_partial, v_scale, heads, num_v_chunks);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err;
    }

    const int pad_blks = seq_k_pad / kSolBlockK;
    const dim3 quant_grid(pad_blks, heads, batch);
    if (v_m != nullptr) {
        attn_quant_v_fp8_pass2_transpose_kernel<true><<<quant_grid, kThreads, 0, stream>>>(
            v, v_scale, v_f8_t, v_m, heads, seq_k, num_k_blk, seq_k_pad, v_seq_stride);
    } else {
        attn_quant_v_fp8_pass2_transpose_kernel<false><<<quant_grid, kThreads, 0, stream>>>(
            v, v_scale, v_f8_t, nullptr, heads, seq_k, num_k_blk, seq_k_pad, v_seq_stride);
    }
    return cudaGetLastError();
}

cudaError_t launch_fp8_hadamard_quant_bhsd(
    const __nv_bfloat16* x,
    uint8_t* out_fp8_bhsd,
    float* out_descale,
    __nv_bfloat16* x_c,
    int batch,
    int heads,
    int seq_len,
    int seq_pad,
    int num_blk,
    int64_t x_seq_stride,
    cudaStream_t stream) {
    const int total_bh = batch * heads;
    cudaError_t err = cudaMemsetAsync(
        out_descale, 0, static_cast<size_t>(total_bh) * sizeof(float), stream);
    if (err != cudaSuccess) {
        return err;
    }

    const dim3 amax_grid(ceil_div(seq_len, kFp8AmaxChunkRows), heads, batch);
    attn_fp8_hadamard_amax_chunk_kernel<<<amax_grid, kThreads, 0, stream>>>(
        x, out_descale, heads, seq_len, x_seq_stride);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err;
    }

    attn_fp8_hadamard_finalize_descale_kernel<<<ceil_div(total_bh, 128), 128, 0, stream>>>(
        out_descale, total_bh);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err;
    }

    const int pad_blks = seq_pad / kSolBlockQ;
    const dim3 quant_grid(pad_blks, heads, batch);
    if (x_c != nullptr) {
        attn_fp8_hadamard_quant_bhsd_kernel<true><<<quant_grid, kThreads, 0, stream>>>(
            x, out_descale, out_fp8_bhsd, x_c, heads, seq_len, seq_pad, num_blk, x_seq_stride);
    } else {
        attn_fp8_hadamard_quant_bhsd_kernel<false><<<quant_grid, kThreads, 0, stream>>>(
            x, out_descale, out_fp8_bhsd, nullptr, heads, seq_len, seq_pad, num_blk, x_seq_stride);
    }
    return cudaGetLastError();
}

}  // namespace strassen_attn
