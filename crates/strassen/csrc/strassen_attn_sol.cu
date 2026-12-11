// SPDX-License-Identifier: Apache-2.0
// Pure CUDA C++ Category B Opt-In Compressed (INT8 / FP8-Hadamard) + Block-Sparse (`Sol` 4+4/10+20)
// Attention Kernels for `strassen` (zero Python, zero Triton, zero CuTeDSL, zero PyTorch).
//
// Precision & Safety Policy:
// - MUST be compiled WITHOUT `--use_fast_math` so Sol exact FP32 threshold statistics
//   (`mu + tau * sigma`), deterministic int64 K-mean (`SUM_ONE = 2^20`), online-softmax LSE merges,
//   and ragged tail lengths (`min(64, N - 64*j)`, computed on device for CUDA Graph safety) stay
//   exact IEEE-754.
// - V-scales for INT8 PV are ALWAYS computed from the current call with a 1.1x safety factor
//   (never cached across steps).
// - INT8 MMA (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`) is guarded against `__CUDA_ARCH__ == 1030`
//   (B300 lacks INT8 Tensor Cores; host entrypoints also refuse SM103 with `cudaErrorNotSupported`).

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#ifdef _WIN32
#define STRASSEN_EXPORT __declspec(dllexport)
#else
#define STRASSEN_EXPORT __attribute__((visibility("default")))
#endif

namespace strassen_sol {
namespace {

constexpr int kWarpSize = 32;
constexpr int kSolBlockQ = 64;
constexpr int kSolBlockK = 64;
constexpr int kSolD = 128;
constexpr int kSolWarps = 4;                  // 4 warps = 128 threads/CTA
constexpr int kSolThreads = kSolWarps * kWarpSize;
constexpr int kKMeanChunkRows = 1024;
constexpr float kSumOne = 1048576.0f;         // 2^20 fixed-point unit for deterministic int64 K-mean
constexpr float kVScaleSafety = 1.1f;         // Always current-call V-scales x 1.1
constexpr float kFp8E4m3Max = 440.0f;         // Conservative E4M3fn amax divisor (matches upstream)
constexpr float kLog2E = 1.4426950408889634074f;
constexpr float kLn2 = 0.69314718055994530942f;
constexpr float kMinScale = 1e-8f;

__host__ __device__ __forceinline__ size_t align_up_256(size_t n) {
    return (n + 255u) & ~static_cast<size_t>(255u);
}

__host__ __device__ __forceinline__ int ceil_div(int a, int b) {
    return (a + b - 1) / b;
}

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

__device__ __forceinline__ float block_reduce_sum_4w(float val, float* smem4) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) {
        smem4[warp] = val;
    }
    __syncthreads();
    const float total = smem4[0] + smem4[1] + smem4[2] + smem4[3];
    __syncthreads();
    return total;
}

__device__ __forceinline__ float block_reduce_max_4w(float val, float* smem4) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    val = warp_reduce_max(val);
    if (lane == 0) {
        smem4[warp] = val;
    }
    __syncthreads();
    const float m = fmaxf(fmaxf(smem4[0], smem4[1]), fmaxf(smem4[2], smem4[3]));
    __syncthreads();
    return m;
}

__device__ __forceinline__ int8_t quant_s8(float x, float inv_scale) {
    int q = __float2int_rn(x * inv_scale);
    q = max(-127, min(127, q));
    return static_cast<int8_t>(q);
}

__device__ __forceinline__ uint8_t quant_u8(float x) {
    int q = __float2int_rn(x);
    q = max(0, min(255, q));
    return static_cast<uint8_t>(q);
}

__device__ __forceinline__ uint32_t pack_s8x4(int8_t a, int8_t b, int8_t c, int8_t d) {
    return (static_cast<uint32_t>(static_cast<uint8_t>(a))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
}

__device__ __forceinline__ uint32_t pack_u8x4(uint8_t a, uint8_t b, uint8_t c, uint8_t d) {
    return static_cast<uint32_t>(a) |
           (static_cast<uint32_t>(b) << 8) |
           (static_cast<uint32_t>(c) << 16) |
           (static_cast<uint32_t>(d) << 24);
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ float fast_exp2_f32(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// IEEE-754 float32 -> FP8 E4M3fn (saturating finite, range [-448, 448], bias 7).
__device__ __forceinline__ uint8_t float_to_fp8_e4m3fn(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t packed = 0;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(0.0f), "f"(x));
    return static_cast<uint8_t>(packed & 0xffu);
#else
    const uint32_t bits = __float_as_uint(x);
    const uint32_t sign = (bits >> 24) & 0x80u;
    float ax = fabsf(x);
    if (isnan(ax)) {
        return static_cast<uint8_t>(sign | 0x7fu);
    }
    if (ax >= 448.0f) {
        return static_cast<uint8_t>(sign | 0x7eu);
    }
    if (ax < 0.015625f) {  // < 2^-6 (smallest normal) -> subnormal or zero
        int mant = __float2int_rn(ax * 512.0f);
        if (mant >= 8) {
            return static_cast<uint8_t>(sign | 0x08u);  // rounds up to smallest normal (exp=1, mant=0)
        }
        mant = max(0, mant);
        return static_cast<uint8_t>(sign | static_cast<uint32_t>(mant));
    }
    const uint32_t abits = __float_as_uint(ax);
    int exp = static_cast<int>((abits >> 23) & 0xffu) - 127 + 7;
    uint32_t frac = abits & 0x7fffffu;
    // Round-to-nearest-even to 3 mantissa bits.
    uint32_t mant = frac >> 20;
    const uint32_t rem = frac & 0xfffffu;
    if (rem > 0x80000u || (rem == 0x80000u && (mant & 1u))) {
        mant += 1u;
        if (mant == 8u) {
            mant = 0u;
            exp += 1;
        }
    }
    if (exp >= 15 && mant >= 7u) {
        return static_cast<uint8_t>(sign | 0x7eu);
    }
    if (exp <= 0) {
        return static_cast<uint8_t>(sign);
    }
    return static_cast<uint8_t>(sign | (static_cast<uint32_t>(exp) << 3) | (mant & 7u));
#endif
}

// Warp-butterfly H_128 random-sign Hadamard rotation over 32 lanes x 4 channels = 128 dims.
// Matches `cozy::attn4::rotate` and `attention_upstream._hadamard`.
__device__ __forceinline__ void hadamard_rotate_128(float v[4], int lane) {
    const uint32_t signs = (lane < 8)    ? 0x9e3779b9u
                           : (lane < 16) ? 0x7f4a7c15u
                           : (lane < 24) ? 0xf39cc060u
                                         : 0x5ced9e6du;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const uint32_t flip = ((signs >> ((lane & 7) * 4 + c)) & 1u) << 31;
        v[c] = __uint_as_float(__float_as_uint(v[c]) ^ flip);
    }
    const float a0 = v[0] + v[1];
    const float a1 = v[0] - v[1];
    const float a2 = v[2] + v[3];
    const float a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
#pragma unroll
    for (int bit = 1; bit < 32; bit <<= 1) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float other = __shfl_xor_sync(0xffffffffu, v[c], bit);
            v[c] = (lane & bit) ? (other - v[c]) : (v[c] + other);
        }
    }
    constexpr float kInvSqrt128 = 0.08838834764831845f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        v[c] *= kInvSqrt128;
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ != 1030

__device__ __forceinline__ void mma_m16n8k32_s8_s8_s32(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k32_u8_s8_s32(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

#endif  // __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ != 1030

// ============================================================================
// Deterministic Workspace Layout (256-byte aligned sub-buffers, CUDA Graph safe)
// ============================================================================

struct WorkspaceLayout {
    size_t k_sum_off;
    size_t q_i8_off;
    size_t k_i8_off;
    size_t q_scale_off;
    size_t k_scale_off;
    size_t v_i8_off;
    size_t v_scale_off;
    size_t q_c_off;
    size_t k_c_off;
    size_t v_m_off;
    size_t thresh_off;
    size_t exact_counts_off;
    size_t exact_indices_off;
    size_t exact_bitmask_off;
    size_t total_bytes;

    int num_q_blk;
    int num_k_blk;
    int num_k_words;
    int seq_q_pad;
    int seq_k_pad;
};

__host__ bool compute_workspace_layout(
    int batch,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim,
    int sparse_mode,
    int int8_pv,
    int /*return_lse*/,
    WorkspaceLayout* out) {
    if (batch <= 0 || heads <= 0 || seq_q <= 0 || seq_k <= 0 || head_dim != kSolD || out == nullptr) {
        return false;
    }
    const int num_q_blk = ceil_div(seq_q, kSolBlockQ);
    const int num_k_blk = ceil_div(seq_k, kSolBlockK);
    const int num_k_words = ceil_div(num_k_blk, 32);
    const int seq_q_pad = num_q_blk * kSolBlockQ;
    const int seq_k_pad = num_k_blk * kSolBlockK;
    const size_t bh = static_cast<size_t>(batch) * static_cast<size_t>(heads);

    size_t off = 0;
    out->k_sum_off = off;
    off = align_up_256(off + bh * static_cast<size_t>(head_dim) * sizeof(int64_t));

    out->q_i8_off = off;
    off = align_up_256(off + bh * static_cast<size_t>(seq_q_pad) * static_cast<size_t>(head_dim) * sizeof(int8_t));

    out->k_i8_off = off;
    off = align_up_256(off + bh * static_cast<size_t>(seq_k_pad) * static_cast<size_t>(head_dim) * sizeof(int8_t));

    out->q_scale_off = off;
    off = align_up_256(off + bh * static_cast<size_t>(num_q_blk * 4) * sizeof(float));

    out->k_scale_off = off;
    off = align_up_256(off + bh * static_cast<size_t>(num_k_blk) * sizeof(float));

    if (int8_pv != 0) {
        out->v_i8_off = off;
        off = align_up_256(off + bh * static_cast<size_t>(seq_k_pad) * static_cast<size_t>(head_dim) * sizeof(int8_t));
        out->v_scale_off = off;
        off = align_up_256(off + bh * static_cast<size_t>(head_dim) * sizeof(float));
    } else {
        out->v_i8_off = 0;
        out->v_scale_off = 0;
    }

    if (sparse_mode != 0) {
        out->q_c_off = off;
        off = align_up_256(off + bh * static_cast<size_t>(num_q_blk) * static_cast<size_t>(head_dim) * sizeof(__nv_bfloat16));

        out->k_c_off = off;
        off = align_up_256(off + bh * static_cast<size_t>(num_k_blk) * static_cast<size_t>(head_dim) * sizeof(__nv_bfloat16));

        out->v_m_off = off;
        off = align_up_256(off + bh * static_cast<size_t>(num_k_blk) * static_cast<size_t>(head_dim) * sizeof(__nv_bfloat16));

        out->thresh_off = off;
        off = align_up_256(off + bh * static_cast<size_t>(num_q_blk) * sizeof(float));

        out->exact_counts_off = off;
        off = align_up_256(off + bh * static_cast<size_t>(num_q_blk) * sizeof(int32_t));

        out->exact_indices_off = off;
        off = align_up_256(off + bh * static_cast<size_t>(num_q_blk) * static_cast<size_t>(num_k_blk) * sizeof(int32_t));

        out->exact_bitmask_off = off;
        off = align_up_256(off + bh * static_cast<size_t>(num_q_blk) * static_cast<size_t>(num_k_words) * sizeof(uint32_t));
    } else {
        out->q_c_off = 0;
        out->k_c_off = 0;
        out->v_m_off = 0;
        out->thresh_off = 0;
        out->exact_counts_off = 0;
        out->exact_indices_off = 0;
        out->exact_bitmask_off = 0;
    }

    out->total_bytes = off;
    out->num_q_blk = num_q_blk;
    out->num_k_blk = num_k_blk;
    out->num_k_words = num_k_words;
    out->seq_q_pad = seq_q_pad;
    out->seq_k_pad = seq_k_pad;
    return true;
}

__host__ cudaError_t check_int8_tensor_core_arch() {
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) {
        return err;
    }
    int major = 0;
    int minor = 0;
    err = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    if (err != cudaSuccess) {
        return err;
    }
    err = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    if (err != cudaSuccess) {
        return err;
    }
    const int sm = major * 10 + minor;
    if (sm < 80 || sm == 103) {
        // SM103 (B300) lacks hardware INT8 Tensor Cores; SM < 80 lacks m16n8k32 s8 MMA.
        return cudaErrorNotSupported;
    }
    return cudaSuccess;
}

// ============================================================================
// 1. Sol Deterministic Mean Pooling (`B_q = B_k = 64`, 4 warps/CTA, device tail length)
// ============================================================================

__global__ void __launch_bounds__(kSolThreads) sol_pool_qkv_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const int64_t* __restrict__ k_sum_i64,
    const float* __restrict__ prev_k_mean,
    __nv_bfloat16* __restrict__ q_c,
    __nv_bfloat16* __restrict__ k_c,
    __nv_bfloat16* __restrict__ v_m,
    int heads,
    int seq_q,
    int seq_k,
    int num_q_blk,
    int num_k_blk,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int64_t v_seq_stride) {
    const int blk = blockIdx.x;
    const int head = blockIdx.y;
    const int b = blockIdx.z;
    const int d = threadIdx.x;  // 0..127 (4 warps fixed order)
    const int64_t bh = static_cast<int64_t>(b) * heads + head;

    if (blk < num_q_blk) {
        const int start = blk * kSolBlockQ;
        const int len = min(kSolBlockQ, seq_q - start);
        const __nv_bfloat16* q_base =
            q + static_cast<int64_t>(b) * seq_q * q_seq_stride + static_cast<int64_t>(head) * kSolD + d;
        float acc = 0.0f;
        for (int t = 0; t < len; ++t) {
            acc += bf16_to_f32(q_base[static_cast<int64_t>(start + t) * q_seq_stride]);
        }
        const float inv = (len > 0) ? (1.0f / static_cast<float>(len)) : 0.0f;
        q_c[(bh * num_q_blk + blk) * kSolD + d] = f32_to_bf16(acc * inv);
    }

    if (blk < num_k_blk) {
        const int start = blk * kSolBlockK;
        const int len = min(kSolBlockK, seq_k - start);
        const __nv_bfloat16* k_base =
            k + static_cast<int64_t>(b) * seq_k * k_seq_stride + static_cast<int64_t>(head) * kSolD + d;
        const __nv_bfloat16* v_base =
            v + static_cast<int64_t>(b) * seq_k * v_seq_stride + static_cast<int64_t>(head) * kSolD + d;
        float k_acc = 0.0f;
        float v_acc = 0.0f;
        for (int t = 0; t < len; ++t) {
            const int row = start + t;
            k_acc += bf16_to_f32(k_base[static_cast<int64_t>(row) * k_seq_stride]);
            v_acc += bf16_to_f32(v_base[static_cast<int64_t>(row) * v_seq_stride]);
        }
        const float inv = (len > 0) ? (1.0f / static_cast<float>(len)) : 0.0f;
        // Center `k_c` with the exact same per-head `k_mean` subtracted in `attn_int8_quant_qk_kernel`
        // so exact INT8 logits `q·(k - k_mean)` and approximate Sol logits `q·(k_c - k_mean) + log2(len)`
        // share an identical softmax shift (routing threshold `mu + tau * sigma` is shift-invariant).
        const float k_mean_d = (prev_k_mean != nullptr)
                                   ? prev_k_mean[bh * kSolD + d]
                                   : (static_cast<float>(k_sum_i64[bh * kSolD + d]) /
                                      (static_cast<float>(seq_k) * kSumOne));
        const int64_t dst = (bh * num_k_blk + blk) * kSolD + d;
        k_c[dst] = f32_to_bf16(k_acc * inv - k_mean_d);
        v_m[dst] = f32_to_bf16(v_acc * inv);
    }
}

// ============================================================================
// 2. Sol Exact FP32 Threshold (`mu + tau * sigma`) & Block Routing
// ============================================================================

__global__ void __launch_bounds__(kSolThreads) sol_exact_threshold_and_route_kernel(
    const __nv_bfloat16* __restrict__ q_c,
    const __nv_bfloat16* __restrict__ k_c,
    float* __restrict__ thresh_out,
    int32_t* __restrict__ exact_counts,
    int32_t* __restrict__ exact_indices,
    uint32_t* __restrict__ exact_bitmask,
    int heads,
    int num_q_blk,
    int num_k_blk,
    int num_k_words,
    int sink_q_end_blk,
    int sink_k_end_blk,
    float scale_log2,
    float tau) {
    const int qi = blockIdx.x;
    const int head = blockIdx.y;
    const int b = blockIdx.z;
    const int tid = threadIdx.x;
    const int64_t bh = static_cast<int64_t>(b) * heads + head;

    __shared__ float q_vec[kSolD];
    __shared__ float smem4[4];
    __shared__ int32_t s_exact_cnt;

    q_vec[tid] = bf16_to_f32(q_c[(bh * num_q_blk + qi) * kSolD + tid]);
    __syncthreads();

    const __nv_bfloat16* kc_head = k_c + bh * num_k_blk * kSolD;

    // Pass 1: exact mean mu[qi] over all key blocks j in [0, num_k_blk).
    float local_sum = 0.0f;
    for (int j = tid; j < num_k_blk; j += kSolThreads) {
        const __nv_bfloat16* kj = kc_head + static_cast<int64_t>(j) * kSolD;
        float dot = 0.0f;
#pragma unroll 4
        for (int d = 0; d < kSolD; ++d) {
            dot += q_vec[d] * bf16_to_f32(kj[d]);
        }
        local_sum += dot * scale_log2;
    }
    const float sum_all = block_reduce_sum_4w(local_sum, smem4);
    const float mu = (num_k_blk > 0) ? (sum_all / static_cast<float>(num_k_blk)) : 0.0f;

    // Pass 2: exact variance var[qi] = max(mean((s_c - mu)^2), 0.0f).
    float local_sq = 0.0f;
    for (int j = tid; j < num_k_blk; j += kSolThreads) {
        const __nv_bfloat16* kj = kc_head + static_cast<int64_t>(j) * kSolD;
        float dot = 0.0f;
#pragma unroll 4
        for (int d = 0; d < kSolD; ++d) {
            dot += q_vec[d] * bf16_to_f32(kj[d]);
        }
        const float diff = (dot * scale_log2) - mu;
        local_sq += diff * diff;
    }
    const float sq_all = block_reduce_sum_4w(local_sq, smem4);
    const float var = (num_k_blk > 0) ? fmaxf(sq_all / static_cast<float>(num_k_blk), 0.0f) : 0.0f;
    const float thresh = mu + tau * sqrtf(var);

    if (tid == 0) {
        thresh_out[bh * num_q_blk + qi] = thresh;
        s_exact_cnt = 0;
    }
    uint32_t* mask_row = exact_bitmask + (bh * num_q_blk + qi) * num_k_words;
    for (int w = tid; w < num_k_words; w += kSolThreads) {
        mask_row[w] = 0u;
    }
    __syncthreads();

    // Pass 3: deterministic routing in 32-block words -> exact bitmask + sorted exact_indices.
    // Using 1 warp (32 lanes) per word avoids non-deterministic atomic ordering.
    int32_t* idx_row = exact_indices + (bh * num_q_blk + qi) * num_k_blk;
    const bool q_is_sink = (qi < sink_q_end_blk);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int word = 0; word < num_k_words; ++word) {
        const int j_base = word * 32;
        uint32_t word_mask = 0u;
        if (warp == 0) {
            const int j = j_base + lane;
            bool is_exact = false;
            if (j < num_k_blk) {
                const bool near_diag = (abs(qi - j) <= 1);
                const bool k_is_sink = (j < sink_k_end_blk);
                if (q_is_sink || k_is_sink || near_diag) {
                    is_exact = true;
                } else {
                    const __nv_bfloat16* kj = kc_head + static_cast<int64_t>(j) * kSolD;
                    float dot = 0.0f;
#pragma unroll 4
                    for (int d = 0; d < kSolD; ++d) {
                        dot += q_vec[d] * bf16_to_f32(kj[d]);
                    }
                    is_exact = (dot * scale_log2) > thresh;
                }
            }
            word_mask = __ballot_sync(0xffffffffu, is_exact);
            if (lane == 0) {
                mask_row[word] = word_mask;
            }
            const int base_pos = __shfl_sync(0xffffffffu, s_exact_cnt, 0);
            const int lane_off = __popc(word_mask & ((1u << lane) - 1u));
            if (is_exact) {
                idx_row[base_pos + lane_off] = j;
            }
            __syncwarp();
            if (lane == 0) {
                s_exact_cnt = base_pos + __popc(word_mask);
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        exact_counts[bh * num_q_blk + qi] = s_exact_cnt;
    }
}

// ============================================================================
// 3. Deterministic Fixed-Point int64 K-Mean (`SUM_ONE = 2^20`) & INT8 Q/K/V Quant
// ============================================================================

__global__ void __launch_bounds__(kSolThreads) attn_int8_kmean_kernel(
    const __nv_bfloat16* __restrict__ k,
    int64_t* __restrict__ k_sum_i64,
    int heads,
    int seq_k,
    int64_t k_seq_stride) {
    const int chunk = blockIdx.x;
    const int head = blockIdx.y;
    const int b = blockIdx.z;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t bh = static_cast<int64_t>(b) * heads + head;

    const __nv_bfloat16* k_head =
        k + static_cast<int64_t>(b) * seq_k * k_seq_stride + static_cast<int64_t>(head) * kSolD + lane * 4;
    const int row_start = chunk * kKMeanChunkRows;
    const int row_end = min(seq_k, row_start + kKMeanChunkRows);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int r = row_start + warp; r < row_end; r += kSolWarps) {
        const __nv_bfloat16* p = k_head + static_cast<int64_t>(r) * k_seq_stride;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            acc[c] += bf16_to_f32(p[c]);
        }
    }

    __shared__ float part[kSolWarps][kSolD];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        part[warp][lane * 4 + c] = acc[c];
    }
    __syncthreads();

    const int d = threadIdx.x;
    const float block_sum = part[0][d] + part[1][d] + part[2][d] + part[3][d];
    atomicAdd(
        reinterpret_cast<unsigned long long*>(&k_sum_i64[bh * kSolD + d]),
        static_cast<unsigned long long>(__float2ll_rn(block_sum * kSumOne)));
}

// Per-warp (16-row) INT8 Q quantizer + per-CTA (64-row) INT8 K quantizer (with K-mean subtraction).
__global__ void __launch_bounds__(kSolThreads) attn_int8_quant_qk_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const int64_t* __restrict__ k_sum_i64,
    const float* __restrict__ prev_k_mean,
    float* __restrict__ next_k_mean,
    int8_t* __restrict__ q_i8,
    float* __restrict__ q_scale,
    int8_t* __restrict__ k_i8,
    float* __restrict__ k_scale,
    int heads,
    int seq_q,
    int seq_k,
    int num_q_blk,
    int num_k_blk,
    int seq_q_pad,
    int seq_k_pad,
    int64_t q_seq_stride,
    int64_t k_seq_stride) {
    const int blk = blockIdx.x;
    const int head = blockIdx.y;
    const int b = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t bh = static_cast<int64_t>(b) * heads + head;

    // Quantize Q block `blk` (64 rows = 4 warps x 16 rows, per-warp scale).
    if (blk < num_q_blk) {
        const __nv_bfloat16* q_head =
            q + static_cast<int64_t>(b) * seq_q * q_seq_stride + static_cast<int64_t>(head) * kSolD;
        int8_t* q_dst = q_i8 + bh * static_cast<int64_t>(seq_q_pad) * kSolD;
        const int r0 = blk * kSolBlockQ + warp * 16;

        float amax = 0.0f;
        for (int dr = 0; dr < 16; ++dr) {
            const int row = r0 + dr;
            if (row < seq_q) {
                const __nv_bfloat16* src = q_head + static_cast<int64_t>(row) * q_seq_stride + lane * 4;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    amax = fmaxf(amax, fabsf(bf16_to_f32(src[c])));
                }
            }
        }
        amax = warp_reduce_max(amax);
        const float scale = fmaxf(amax / 127.0f, kMinScale);
        const float inv_scale = 1.0f / scale;
        if (lane == 0) {
            q_scale[bh * (num_q_blk * 4) + blk * 4 + warp] = scale;
        }
        for (int dr = 0; dr < 16; ++dr) {
            const int row = r0 + dr;
            int8_t* dst = q_dst + static_cast<int64_t>(row) * kSolD + lane * 4;
            if (row < seq_q) {
                const __nv_bfloat16* src = q_head + static_cast<int64_t>(row) * q_seq_stride + lane * 4;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    dst[c] = quant_s8(bf16_to_f32(src[c]), inv_scale);
                }
            } else {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    dst[c] = 0;
                }
            }
        }
    }

    // Quantize K block `blk` (64 rows per CTA, per-CTA scale, centered by K-mean).
    if (blk < num_k_blk) {
        __shared__ float k_mean_s[kSolD];
        __shared__ float smem4[4];
        const float cur_mean =
            static_cast<float>(k_sum_i64[bh * kSolD + tid]) / (static_cast<float>(seq_k) * kSumOne);
        if (blk == 0 && next_k_mean != nullptr) {
            next_k_mean[bh * kSolD + tid] = cur_mean;
        }
        k_mean_s[tid] = (prev_k_mean != nullptr) ? prev_k_mean[bh * kSolD + tid] : cur_mean;
        __syncthreads();

        const __nv_bfloat16* k_head =
            k + static_cast<int64_t>(b) * seq_k * k_seq_stride + static_cast<int64_t>(head) * kSolD;
        int8_t* k_dst = k_i8 + bh * static_cast<int64_t>(seq_k_pad) * kSolD;
        const int r0 = blk * kSolBlockK + warp * 16;

        float amax = 0.0f;
        for (int dr = 0; dr < 16; ++dr) {
            const int row = r0 + dr;
            if (row < seq_k) {
                const __nv_bfloat16* src = k_head + static_cast<int64_t>(row) * k_seq_stride + lane * 4;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float centered = bf16_to_f32(src[c]) - k_mean_s[lane * 4 + c];
                    amax = fmaxf(amax, fabsf(centered));
                }
            }
        }
        const float cta_amax = block_reduce_max_4w(amax, smem4);
        const float scale = fmaxf(cta_amax / 127.0f, kMinScale);
        const float inv_scale = 1.0f / scale;
        if (tid == 0) {
            k_scale[bh * num_k_blk + blk] = scale;
        }
        for (int dr = 0; dr < 16; ++dr) {
            const int row = r0 + dr;
            int8_t* dst = k_dst + static_cast<int64_t>(row) * kSolD + lane * 4;
            if (row < seq_k) {
                const __nv_bfloat16* src = k_head + static_cast<int64_t>(row) * k_seq_stride + lane * 4;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float centered = bf16_to_f32(src[c]) - k_mean_s[lane * 4 + c];
                    dst[c] = quant_s8(centered, inv_scale);
                }
            } else {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    dst[c] = 0;
                }
            }
        }
    }
}

// Always current-call per-channel V-scales x 1.1 safety factor -> INT8 V.
__global__ void __launch_bounds__(kSolThreads) attn_int8_quant_v_kernel(
    const __nv_bfloat16* __restrict__ v,
    int8_t* __restrict__ v_i8,
    float* __restrict__ v_scale,
    int heads,
    int seq_k,
    int seq_k_pad,
    int64_t v_seq_stride) {
    const int head = blockIdx.x;
    const int b = blockIdx.y;
    const int d = threadIdx.x;  // 0..127
    const int64_t bh = static_cast<int64_t>(b) * heads + head;

    const __nv_bfloat16* v_base =
        v + static_cast<int64_t>(b) * seq_k * v_seq_stride + static_cast<int64_t>(head) * kSolD + d;
    float amax = 0.0f;
    for (int r = 0; r < seq_k; ++r) {
        amax = fmaxf(amax, fabsf(bf16_to_f32(v_base[static_cast<int64_t>(r) * v_seq_stride])));
    }
    const float scale = fmaxf((amax / 127.0f) * kVScaleSafety, kMinScale);
    const float inv_scale = 1.0f / scale;
    v_scale[bh * kSolD + d] = scale;

    int8_t* v_dst = v_i8 + bh * static_cast<int64_t>(seq_k_pad) * kSolD + d;
    for (int r = 0; r < seq_k; ++r) {
        const float val = bf16_to_f32(v_base[static_cast<int64_t>(r) * v_seq_stride]);
        v_dst[static_cast<int64_t>(r) * kSolD] = quant_s8(val, inv_scale);
    }
    for (int r = seq_k; r < seq_k_pad; ++r) {
        v_dst[static_cast<int64_t>(r) * kSolD] = 0;
    }
}

// ============================================================================
// 4. Dense & Sol Block-Sparse MMA Mainloop (`CTA_Q=64, CTA_K=64, D=128`)
// ============================================================================

template <bool kSparse, bool kInt8PV, bool kReturnLse>
__global__ void __launch_bounds__(kSolThreads, 2) attn_int8_sol_mma_128_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,
    const __nv_bfloat16* __restrict__ v_bf16,
    const int8_t* __restrict__ q_i8,
    const int8_t* __restrict__ k_i8,
    const int8_t* __restrict__ v_i8,
    const float* __restrict__ q_scale,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const int64_t* __restrict__ k_sum_i64,
    const float* __restrict__ prev_k_mean,
    const __nv_bfloat16* __restrict__ k_c,
    const __nv_bfloat16* __restrict__ v_m,
    const int32_t* __restrict__ exact_counts,
    const int32_t* __restrict__ exact_indices,
    const uint32_t* __restrict__ exact_bitmask,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ lse_out,
    int heads,
    int seq_q,
    int seq_k,
    int num_q_blk,
    int num_k_blk,
    int num_k_words,
    int seq_q_pad,
    int seq_k_pad,
    int64_t q_seq_stride,
    int64_t v_seq_stride,
    int64_t o_seq_stride,
    float scale_log2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ != 1030
    // Shared memory layout (<= 32 KiB total -> zero cudaFuncSetAttribute, high occupancy):
    // - s_k_i8[64][128] = 8 KiB (also reused for Q_i8 initial load)
    // - s_v_buf: either 16 KiB BF16 V[64][128] or 8 KiB INT8 V_T[128][64]
    // - s_v_scale[128] = 0.5 KiB (when kInt8PV)
    // - s_kc_bf16[64][128] / s_vm_bf16[64][128] aliased onto the 24 KiB buffer during approx pass!
    __shared__ __align__(16) uint8_t s_raw[24 * 1024 + 512];
    int8_t* s_k_i8 = reinterpret_cast<int8_t*>(s_raw);                         // 8 KiB
    __nv_bfloat16* s_v_bf16 = reinterpret_cast<__nv_bfloat16*>(s_raw + 8192);  // 16 KiB
    int8_t* s_v_t_i8 = reinterpret_cast<int8_t*>(s_raw + 8192);                // 8 KiB (transposed [128, 64])
    float* s_v_scale = reinterpret_cast<float*>(s_raw + 24 * 1024);            // 512 B

    const int qi = blockIdx.x;
    const int head = blockIdx.y;
    const int b = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int group_id = lane >> 2;      // 0..7 -> rows group_id and group_id + 8
    const int tid_in_group = lane & 3;   // 0..3 -> 4 bytes/k-slice or 2 cols in accumulator
    const int64_t bh = static_cast<int64_t>(b) * heads + head;
    const int q_block_start = qi * kSolBlockQ;

    const float qs_warp = q_scale[bh * (num_q_blk * 4) + qi * 4 + warp];

    if (kInt8PV) {
        s_v_scale[tid] = v_scale[bh * kSolD + tid];
    }

    // 1. Load Q_i8[64, 128] into per-warp MMA registers q_reg[4][4] (4 x k=32 slices across D=128).
    const int8_t* q_i8_blk =
        q_i8 + (bh * static_cast<int64_t>(seq_q_pad) + q_block_start) * kSolD;
    for (int idx = tid; idx < (kSolBlockQ * kSolD) / 4; idx += kSolThreads) {
        reinterpret_cast<uint32_t*>(s_k_i8)[idx] =
            reinterpret_cast<const uint32_t*>(q_i8_blk)[idx];
    }
    __syncthreads();

    uint32_t q_reg[4][4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int r_lo = warp * 16 + group_id;
        const int r_hi = r_lo + 8;
        const int c_lo = ks * 32 + tid_in_group * 4;
        const int c_hi = c_lo + 16;
        q_reg[ks][0] = *reinterpret_cast<const uint32_t*>(s_k_i8 + r_lo * kSolD + c_lo);
        q_reg[ks][1] = *reinterpret_cast<const uint32_t*>(s_k_i8 + r_hi * kSolD + c_lo);
        q_reg[ks][2] = *reinterpret_cast<const uint32_t*>(s_k_i8 + r_lo * kSolD + c_hi);
        q_reg[ks][3] = *reinterpret_cast<const uint32_t*>(s_k_i8 + r_hi * kSolD + c_hi);
    }
    __syncthreads();

    // Online softmax state per warp: each lane owns 2 rows (`row0`, `row1`) and 16 n-tiles x 4 floats.
    float m_lo = -INFINITY;
    float m_hi = -INFINITY;
    float l_lo = 0.0f;
    float l_hi = 0.0f;
    float o_acc[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o_acc[nt][0] = 0.0f;
        o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f;
        o_acc[nt][3] = 0.0f;
    }

    const int8_t* k_i8_head = k_i8 + bh * static_cast<int64_t>(seq_k_pad) * kSolD;
    const __nv_bfloat16* v_bf16_head =
        v_bf16 + static_cast<int64_t>(b) * seq_k * v_seq_stride + static_cast<int64_t>(head) * kSolD;
    const int8_t* v_i8_head = kInt8PV ? (v_i8 + bh * static_cast<int64_t>(seq_k_pad) * kSolD) : nullptr;

    const int num_exact = kSparse ? exact_counts[bh * num_q_blk + qi] : num_k_blk;
    const int32_t* exact_row = kSparse ? (exact_indices + (bh * num_q_blk + qi) * num_k_blk) : nullptr;

    // 2. Exact KV blocks loop (all blocks for dense; exact-routed blocks for Sol).
    for (int step = 0; step < num_exact; ++step) {
        const int kj = kSparse ? exact_row[step] : step;
        const int k_start = kj * kSolBlockK;
        const float ks_blk = k_scale[bh * num_k_blk + kj];
        const float dequant_scale_log2 = qs_warp * ks_blk * scale_log2;

        // Cooperative load K_i8[64, 128] -> s_k_i8 (8 KiB).
        const int8_t* k_src = k_i8_head + static_cast<int64_t>(k_start) * kSolD;
        for (int idx = tid; idx < (kSolBlockK * kSolD) / 4; idx += kSolThreads) {
            reinterpret_cast<uint32_t*>(s_k_i8)[idx] =
                reinterpret_cast<const uint32_t*>(k_src)[idx];
        }

        // Cooperative load V tile -> s_v_bf16 ([64, 128]) or transposed s_v_t_i8 ([128, 64]).
        if (kInt8PV) {
            const int8_t* v_src = v_i8_head + static_cast<int64_t>(k_start) * kSolD;
            for (int r = 0; r < kSolBlockK; ++r) {
                s_v_t_i8[tid * kSolBlockK + r] = v_src[static_cast<int64_t>(r) * kSolD + tid];
            }
        } else {
            for (int r = 0; r < kSolBlockK; ++r) {
                const int g_row = k_start + r;
                s_v_bf16[r * kSolD + tid] =
                    (g_row < seq_k) ? v_bf16_head[static_cast<int64_t>(g_row) * v_seq_stride + tid]
                                    : f32_to_bf16(0.0f);
            }
        }
        __syncthreads();

        // 2a. INT8 QK^T via `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`:
        // 8 n-tiles of width 8 cover 64 keys.
        float s_tile[8][4];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k_row = nt * 8 + group_id;
                const int c_lo = ks * 32 + tid_in_group * 4;
                const int c_hi = c_lo + 16;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_k_i8 + k_row * kSolD + c_lo);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_k_i8 + k_row * kSolD + c_hi);
                mma_m16n8k32_s8_s8_s32(
                    acc0, acc1, acc2, acc3,
                    q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
                    b0, b1);
            }
            const int col0 = k_start + nt * 8 + tid_in_group * 2;
            const int col1 = col0 + 1;
            s_tile[nt][0] = (col0 < seq_k) ? (static_cast<float>(acc0) * dequant_scale_log2) : -INFINITY;
            s_tile[nt][1] = (col1 < seq_k) ? (static_cast<float>(acc1) * dequant_scale_log2) : -INFINITY;
            s_tile[nt][2] = (col0 < seq_k) ? (static_cast<float>(acc2) * dequant_scale_log2) : -INFINITY;
            s_tile[nt][3] = (col1 < seq_k) ? (static_cast<float>(acc3) * dequant_scale_log2) : -INFINITY;
        }

        // 2b. Online softmax across the 4-thread quad sharing rows `(group_id, group_id+8)`.
        float row_max_lo = -INFINITY;
        float row_max_hi = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            row_max_lo = fmaxf(row_max_lo, fmaxf(s_tile[nt][0], s_tile[nt][1]));
            row_max_hi = fmaxf(row_max_hi, fmaxf(s_tile[nt][2], s_tile[nt][3]));
        }
        row_max_lo = fmaxf(row_max_lo, __shfl_xor_sync(0xffffffffu, row_max_lo, 1));
        row_max_lo = fmaxf(row_max_lo, __shfl_xor_sync(0xffffffffu, row_max_lo, 2));
        row_max_hi = fmaxf(row_max_hi, __shfl_xor_sync(0xffffffffu, row_max_hi, 1));
        row_max_hi = fmaxf(row_max_hi, __shfl_xor_sync(0xffffffffu, row_max_hi, 2));

        const float m_new_lo = fmaxf(m_lo, row_max_lo);
        const float m_new_hi = fmaxf(m_hi, row_max_hi);
        const float alpha_lo = (m_lo == -INFINITY) ? 0.0f : fast_exp2_f32(m_lo - m_new_lo);
        const float alpha_hi = (m_hi == -INFINITY) ? 0.0f : fast_exp2_f32(m_hi - m_new_hi);

        float p_sum_lo = 0.0f;
        float p_sum_hi = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s_tile[nt][0] = (s_tile[nt][0] == -INFINITY) ? 0.0f : fast_exp2_f32(s_tile[nt][0] - m_new_lo);
            s_tile[nt][1] = (s_tile[nt][1] == -INFINITY) ? 0.0f : fast_exp2_f32(s_tile[nt][1] - m_new_lo);
            s_tile[nt][2] = (s_tile[nt][2] == -INFINITY) ? 0.0f : fast_exp2_f32(s_tile[nt][2] - m_new_hi);
            s_tile[nt][3] = (s_tile[nt][3] == -INFINITY) ? 0.0f : fast_exp2_f32(s_tile[nt][3] - m_new_hi);
            p_sum_lo += s_tile[nt][0] + s_tile[nt][1];
            p_sum_hi += s_tile[nt][2] + s_tile[nt][3];
        }
        p_sum_lo += __shfl_xor_sync(0xffffffffu, p_sum_lo, 1);
        p_sum_lo += __shfl_xor_sync(0xffffffffu, p_sum_lo, 2);
        p_sum_hi += __shfl_xor_sync(0xffffffffu, p_sum_hi, 1);
        p_sum_hi += __shfl_xor_sync(0xffffffffu, p_sum_hi, 2);

        l_lo = l_lo * alpha_lo + p_sum_lo;
        l_hi = l_hi * alpha_hi + p_sum_hi;
        m_lo = m_new_lo;
        m_hi = m_new_hi;

#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            o_acc[nt][0] *= alpha_lo;
            o_acc[nt][1] *= alpha_lo;
            o_acc[nt][2] *= alpha_hi;
            o_acc[nt][3] *= alpha_hi;
        }

        // 2c. PV accumulation: either INT8 `u8 x s8 m16n8k32` (with current-call V-scale x 1.1)
        //     or exact BF16 `m16n8k16`.
        if (kInt8PV) {
            // Pack P[16, 64] as u8 [0..255] into 2 k=32 slices.
            // Each lane holds 2 consecutive keys per 8-key tile; 4 tiles = 32 keys.
            // For `m16n8k32.row.col.u8.s8`, lane `(group_id, t)` needs:
            //   a0: cols 4*t..4*t+3, a2: cols 4*t+16..4*t+19.
            // We stage the warp's 16x64 u8 P tile through s_k_i8 (already consumed!) for zero-error packing.
            __syncthreads();
            uint8_t* s_p_u8 = reinterpret_cast<uint8_t*>(s_k_i8);
            const int r_lo = warp * 16 + group_id;
            const int r_hi = r_lo + 8;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int c0 = nt * 8 + tid_in_group * 2;
                s_p_u8[r_lo * kSolBlockK + c0] = quant_u8(s_tile[nt][0] * 255.0f);
                s_p_u8[r_lo * kSolBlockK + c0 + 1] = quant_u8(s_tile[nt][1] * 255.0f);
                s_p_u8[r_hi * kSolBlockK + c0] = quant_u8(s_tile[nt][2] * 255.0f);
                s_p_u8[r_hi * kSolBlockK + c0 + 1] = quant_u8(s_tile[nt][3] * 255.0f);
            }
            __syncwarp();

            uint32_t p_reg[2][4];
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int c_lo = ks * 32 + tid_in_group * 4;
                const int c_hi = c_lo + 16;
                p_reg[ks][0] = *reinterpret_cast<const uint32_t*>(s_p_u8 + r_lo * kSolBlockK + c_lo);
                p_reg[ks][1] = *reinterpret_cast<const uint32_t*>(s_p_u8 + r_hi * kSolBlockK + c_lo);
                p_reg[ks][2] = *reinterpret_cast<const uint32_t*>(s_p_u8 + r_lo * kSolBlockK + c_hi);
                p_reg[ks][3] = *reinterpret_cast<const uint32_t*>(s_p_u8 + r_hi * kSolBlockK + c_hi);
            }

            constexpr float kInv255 = 1.0f / 255.0f;
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int d_col = nt * 8 + group_id;
                    const int k_lo = ks * 32 + tid_in_group * 4;
                    const int k_hi = k_lo + 16;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_v_t_i8 + d_col * kSolBlockK + k_lo);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_v_t_i8 + d_col * kSolBlockK + k_hi);
                    mma_m16n8k32_u8_s8_s32(
                        d0, d1, d2, d3,
                        p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3],
                        b0, b1);
                }
                const float vs0 = s_v_scale[nt * 8 + tid_in_group * 2] * kInv255;
                const float vs1 = s_v_scale[nt * 8 + tid_in_group * 2 + 1] * kInv255;
                o_acc[nt][0] += static_cast<float>(d0) * vs0;
                o_acc[nt][1] += static_cast<float>(d1) * vs1;
                o_acc[nt][2] += static_cast<float>(d2) * vs0;
                o_acc[nt][3] += static_cast<float>(d3) * vs1;
            }
        } else {
            // Exact BF16 PV via `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (4 k=16 slices).
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint32_t a0 = pack_bf16x2(s_tile[ks * 2][0], s_tile[ks * 2][1]);
                const uint32_t a1 = pack_bf16x2(s_tile[ks * 2][2], s_tile[ks * 2][3]);
                const uint32_t a2 = pack_bf16x2(s_tile[ks * 2 + 1][0], s_tile[ks * 2 + 1][1]);
                const uint32_t a3 = pack_bf16x2(s_tile[ks * 2 + 1][2], s_tile[ks * 2 + 1][3]);
                const int k0 = ks * 16 + tid_in_group * 2;
                const int k2 = k0 + 8;
#pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    const int d_col = nt * 8 + group_id;
                    const uint32_t b0 = pack_bf16x2(
                        bf16_to_f32(s_v_bf16[k0 * kSolD + d_col]),
                        bf16_to_f32(s_v_bf16[(k0 + 1) * kSolD + d_col]));
                    const uint32_t b1 = pack_bf16x2(
                        bf16_to_f32(s_v_bf16[k2 * kSolD + d_col]),
                        bf16_to_f32(s_v_bf16[(k2 + 1) * kSolD + d_col]));
                    mma_m16n8k16_bf16_f32(
                        o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                        a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    // 3. Fused Sol Approximate Branch (unselected blocks j contribute K_c[j], V_m[j] with
    //    multiplicity bias `+ log2f(float(min(64, seq_k - 64*j)))` in the SAME online-softmax registers!).
    if (kSparse && num_exact < num_k_blk) {
        const __nv_bfloat16* q_head =
            q_bf16 + static_cast<int64_t>(b) * seq_q * q_seq_stride + static_cast<int64_t>(head) * kSolD;
        const __nv_bfloat16* kc_head = k_c + bh * num_k_blk * kSolD;
        const __nv_bfloat16* vm_head = v_m + bh * num_k_blk * kSolD;
        const uint32_t* mask_row = exact_bitmask + (bh * num_q_blk + qi) * num_k_words;

        // Reload Q_bf16[64, 128] into s_v_bf16 (16 KiB) and pack into BF16 MMA regs q_bf_reg[8][4].
        for (int r = 0; r < kSolBlockQ; ++r) {
            const int g_row = q_block_start + r;
            s_v_bf16[r * kSolD + tid] =
                (g_row < seq_q) ? q_head[static_cast<int64_t>(g_row) * q_seq_stride + tid]
                                : f32_to_bf16(0.0f);
        }
        __syncthreads();

        uint32_t q_bf_reg[8][4];
        const int qr_lo = warp * 16 + group_id;
        const int qr_hi = qr_lo + 8;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int c0 = ks * 16 + tid_in_group * 2;
            const int c2 = c0 + 8;
            q_bf_reg[ks][0] = pack_bf16x2(
                bf16_to_f32(s_v_bf16[qr_lo * kSolD + c0]),
                bf16_to_f32(s_v_bf16[qr_lo * kSolD + c0 + 1]));
            q_bf_reg[ks][1] = pack_bf16x2(
                bf16_to_f32(s_v_bf16[qr_hi * kSolD + c0]),
                bf16_to_f32(s_v_bf16[qr_hi * kSolD + c0 + 1]));
            q_bf_reg[ks][2] = pack_bf16x2(
                bf16_to_f32(s_v_bf16[qr_lo * kSolD + c2]),
                bf16_to_f32(s_v_bf16[qr_lo * kSolD + c2 + 1]));
            q_bf_reg[ks][3] = pack_bf16x2(
                bf16_to_f32(s_v_bf16[qr_hi * kSolD + c2]),
                bf16_to_f32(s_v_bf16[qr_hi * kSolD + c2 + 1]));
        }
        __syncthreads();

        // Stream unselected key blocks in tiles of 32 (`32 * 128 * 2B = 8 KiB` each for K_c and V_m).
        __nv_bfloat16* s_kc = reinterpret_cast<__nv_bfloat16*>(s_raw);               // 8 KiB ([32, 128])
        __nv_bfloat16* s_vm = reinterpret_cast<__nv_bfloat16*>(s_raw + 8192);        // 8 KiB ([32, 128])
        float* s_bias = reinterpret_cast<float*>(s_raw + 16384);                     // 128 B ([32])

        int approx_batch[32];
        int approx_cnt = 0;

        for (int j_scan = 0; j_scan <= num_k_blk; ++j_scan) {
            if (j_scan < num_k_blk) {
                const uint32_t bit = (mask_row[j_scan >> 5] >> (j_scan & 31)) & 1u;
                if (bit == 0u) {
                    approx_batch[approx_cnt++] = j_scan;
                }
            }
            const bool flush_now = (approx_cnt == 32) || (j_scan == num_k_blk && approx_cnt > 0);
            if (!flush_now) {
                continue;
            }
            const int cnt = approx_cnt;
            approx_cnt = 0;

            for (int slot = 0; slot < 32; ++slot) {
                if (slot < cnt) {
                    const int j = approx_batch[slot];
                    s_kc[slot * kSolD + tid] = kc_head[static_cast<int64_t>(j) * kSolD + tid];
                    s_vm[slot * kSolD + tid] = vm_head[static_cast<int64_t>(j) * kSolD + tid];
                    if (tid == 0) {
                        const int len_j = min(kSolBlockK, seq_k - j * kSolBlockK);
                        s_bias[slot] = log2f(static_cast<float>(len_j));
                    }
                } else {
                    s_kc[slot * kSolD + tid] = f32_to_bf16(0.0f);
                    s_vm[slot * kSolD + tid] = f32_to_bf16(0.0f);
                    if (tid == 0) {
                        s_bias[slot] = -INFINITY;
                    }
                }
            }
            __syncthreads();

            // 4 n-tiles of width 8 cover 32 approximated blocks.
            float s_ap[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int k_row = nt * 8 + group_id;
                    const int c0 = ks * 16 + tid_in_group * 2;
                    const int c2 = c0 + 8;
                    const uint32_t b0 = pack_bf16x2(
                        bf16_to_f32(s_kc[k_row * kSolD + c0]),
                        bf16_to_f32(s_kc[k_row * kSolD + c0 + 1]));
                    const uint32_t b1 = pack_bf16x2(
                        bf16_to_f32(s_kc[k_row * kSolD + c2]),
                        bf16_to_f32(s_kc[k_row * kSolD + c2 + 1]));
                    mma_m16n8k16_bf16_f32(
                        d0, d1, d2, d3,
                        q_bf_reg[ks][0], q_bf_reg[ks][1], q_bf_reg[ks][2], q_bf_reg[ks][3],
                        b0, b1);
                }
                const int col0 = nt * 8 + tid_in_group * 2;
                const int col1 = col0 + 1;
                const float bias0 = s_bias[col0];
                const float bias1 = s_bias[col1];
                s_ap[nt][0] = (col0 < cnt) ? (d0 * scale_log2 + bias0) : -INFINITY;
                s_ap[nt][1] = (col1 < cnt) ? (d1 * scale_log2 + bias1) : -INFINITY;
                s_ap[nt][2] = (col0 < cnt) ? (d2 * scale_log2 + bias0) : -INFINITY;
                s_ap[nt][3] = (col1 < cnt) ? (d3 * scale_log2 + bias1) : -INFINITY;
            }

            float row_max_lo = -INFINITY;
            float row_max_hi = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                row_max_lo = fmaxf(row_max_lo, fmaxf(s_ap[nt][0], s_ap[nt][1]));
                row_max_hi = fmaxf(row_max_hi, fmaxf(s_ap[nt][2], s_ap[nt][3]));
            }
            row_max_lo = fmaxf(row_max_lo, __shfl_xor_sync(0xffffffffu, row_max_lo, 1));
            row_max_lo = fmaxf(row_max_lo, __shfl_xor_sync(0xffffffffu, row_max_lo, 2));
            row_max_hi = fmaxf(row_max_hi, __shfl_xor_sync(0xffffffffu, row_max_hi, 1));
            row_max_hi = fmaxf(row_max_hi, __shfl_xor_sync(0xffffffffu, row_max_hi, 2));

            const float m_new_lo = fmaxf(m_lo, row_max_lo);
            const float m_new_hi = fmaxf(m_hi, row_max_hi);
            const float alpha_lo = (m_lo == -INFINITY) ? 0.0f : fast_exp2_f32(m_lo - m_new_lo);
            const float alpha_hi = (m_hi == -INFINITY) ? 0.0f : fast_exp2_f32(m_hi - m_new_hi);

            float p_sum_lo = 0.0f;
            float p_sum_hi = 0.0f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_ap[nt][0] = (s_ap[nt][0] == -INFINITY) ? 0.0f : fast_exp2_f32(s_ap[nt][0] - m_new_lo);
                s_ap[nt][1] = (s_ap[nt][1] == -INFINITY) ? 0.0f : fast_exp2_f32(s_ap[nt][1] - m_new_lo);
                s_ap[nt][2] = (s_ap[nt][2] == -INFINITY) ? 0.0f : fast_exp2_f32(s_ap[nt][2] - m_new_hi);
                s_ap[nt][3] = (s_ap[nt][3] == -INFINITY) ? 0.0f : fast_exp2_f32(s_ap[nt][3] - m_new_hi);
                p_sum_lo += s_ap[nt][0] + s_ap[nt][1];
                p_sum_hi += s_ap[nt][2] + s_ap[nt][3];
            }
            p_sum_lo += __shfl_xor_sync(0xffffffffu, p_sum_lo, 1);
            p_sum_lo += __shfl_xor_sync(0xffffffffu, p_sum_lo, 2);
            p_sum_hi += __shfl_xor_sync(0xffffffffu, p_sum_hi, 1);
            p_sum_hi += __shfl_xor_sync(0xffffffffu, p_sum_hi, 2);

            l_lo = l_lo * alpha_lo + p_sum_lo;
            l_hi = l_hi * alpha_hi + p_sum_hi;
            m_lo = m_new_lo;
            m_hi = m_new_hi;

#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                o_acc[nt][0] *= alpha_lo;
                o_acc[nt][1] *= alpha_lo;
                o_acc[nt][2] *= alpha_hi;
                o_acc[nt][3] *= alpha_hi;
            }

            // 2 k=16 slices cover the 32 approximated blocks.
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const uint32_t a0 = pack_bf16x2(s_ap[ks * 2][0], s_ap[ks * 2][1]);
                const uint32_t a1 = pack_bf16x2(s_ap[ks * 2][2], s_ap[ks * 2][3]);
                const uint32_t a2 = pack_bf16x2(s_ap[ks * 2 + 1][0], s_ap[ks * 2 + 1][1]);
                const uint32_t a3 = pack_bf16x2(s_ap[ks * 2 + 1][2], s_ap[ks * 2 + 1][3]);
                const int k0 = ks * 16 + tid_in_group * 2;
                const int k2 = k0 + 8;
#pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    const int d_col = nt * 8 + group_id;
                    const uint32_t b0 = pack_bf16x2(
                        bf16_to_f32(s_vm[k0 * kSolD + d_col]),
                        bf16_to_f32(s_vm[(k0 + 1) * kSolD + d_col]));
                    const uint32_t b1 = pack_bf16x2(
                        bf16_to_f32(s_vm[k2 * kSolD + d_col]),
                        bf16_to_f32(s_vm[(k2 + 1) * kSolD + d_col]));
                    mma_m16n8k16_bf16_f32(
                        o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                        a0, a1, a2, a3, b0, b1);
                }
            }
            __syncthreads();
        }
    }

    // 4. Epilogue: normalize O_acc / l_i -> BF16 global store + optional uncentered natural-log LSE.
    __nv_bfloat16* o_head =
        out + static_cast<int64_t>(b) * seq_q * o_seq_stride + static_cast<int64_t>(head) * kSolD;
    const int row_lo = q_block_start + warp * 16 + group_id;
    const int row_hi = row_lo + 8;
    const float inv_l_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
    const float inv_l_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;

    // Restore `+(q_i · k_mean) * scale_log2` into `lse_out` so callers merging with uncentered
    // prefix keys (`sol_merge_prefix_keys_bf16_kernel`) operate on the identical uncentered logit scale.
    float q_kmean_lo_log2 = 0.0f;
    float q_kmean_hi_log2 = 0.0f;
    if (kReturnLse && lse_out != nullptr) {
        __syncthreads();
        float* s_kmean = reinterpret_cast<float*>(s_raw);  // 128 floats = 512 B
        s_kmean[tid] = (prev_k_mean != nullptr)
                           ? prev_k_mean[bh * kSolD + tid]
                           : (static_cast<float>(k_sum_i64[bh * kSolD + tid]) /
                              (static_cast<float>(seq_k) * kSumOne));
        __syncthreads();

        const __nv_bfloat16* q_head =
            q_bf16 + static_cast<int64_t>(b) * seq_q * q_seq_stride + static_cast<int64_t>(head) * kSolD;
        float acc_lo = 0.0f;
        if (row_lo < seq_q) {
            const __nv_bfloat16* qr = q_head + static_cast<int64_t>(row_lo) * q_seq_stride;
#pragma unroll
            for (int d = tid_in_group; d < kSolD; d += 4) {
                acc_lo += bf16_to_f32(qr[d]) * s_kmean[d];
            }
        }
        acc_lo += __shfl_xor_sync(0xffffffffu, acc_lo, 1);
        acc_lo += __shfl_xor_sync(0xffffffffu, acc_lo, 2);
        q_kmean_lo_log2 = acc_lo * scale_log2;

        float acc_hi = 0.0f;
        if (row_hi < seq_q) {
            const __nv_bfloat16* qr = q_head + static_cast<int64_t>(row_hi) * q_seq_stride;
#pragma unroll
            for (int d = tid_in_group; d < kSolD; d += 4) {
                acc_hi += bf16_to_f32(qr[d]) * s_kmean[d];
            }
        }
        acc_hi += __shfl_xor_sync(0xffffffffu, acc_hi, 1);
        acc_hi += __shfl_xor_sync(0xffffffffu, acc_hi, 2);
        q_kmean_hi_log2 = acc_hi * scale_log2;
    }

    if (row_lo < seq_q) {
        __nv_bfloat16* dst_lo = o_head + static_cast<int64_t>(row_lo) * o_seq_stride;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int d0 = nt * 8 + tid_in_group * 2;
            dst_lo[d0] = f32_to_bf16(o_acc[nt][0] * inv_l_lo);
            dst_lo[d0 + 1] = f32_to_bf16(o_acc[nt][1] * inv_l_lo);
        }
        if (kReturnLse && tid_in_group == 0 && lse_out != nullptr) {
            const float lse_nat =
                (l_lo > 0.0f) ? ((m_lo + log2f(l_lo) + q_kmean_lo_log2) * kLn2) : -INFINITY;
            lse_out[(static_cast<int64_t>(b) * seq_q + row_lo) * heads + head] = lse_nat;
        }
    }
    if (row_hi < seq_q) {
        __nv_bfloat16* dst_hi = o_head + static_cast<int64_t>(row_hi) * o_seq_stride;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int d0 = nt * 8 + tid_in_group * 2;
            dst_hi[d0] = f32_to_bf16(o_acc[nt][2] * inv_l_hi);
            dst_hi[d0 + 1] = f32_to_bf16(o_acc[nt][3] * inv_l_hi);
        }
        if (kReturnLse && tid_in_group == 0 && lse_out != nullptr) {
            const float lse_nat =
                (l_hi > 0.0f) ? ((m_hi + log2f(l_hi) + q_kmean_hi_log2) * kLn2) : -INFINITY;
            lse_out[(static_cast<int64_t>(b) * seq_q + row_hi) * heads + head] = lse_nat;
        }
    }
#else
    (void)q_bf16;
    (void)v_bf16;
    (void)q_i8;
    (void)k_i8;
    (void)v_i8;
    (void)q_scale;
    (void)k_scale;
    (void)v_scale;
    (void)k_sum_i64;
    (void)prev_k_mean;
    (void)k_c;
    (void)v_m;
    (void)exact_counts;
    (void)exact_indices;
    (void)exact_bitmask;
    (void)out;
    (void)lse_out;
    (void)heads;
    (void)seq_q;
    (void)seq_k;
    (void)num_q_blk;
    (void)num_k_blk;
    (void)num_k_words;
    (void)seq_q_pad;
    (void)seq_k_pad;
    (void)q_seq_stride;
    (void)v_seq_stride;
    (void)o_seq_stride;
    (void)scale_log2;
#endif
}

// ============================================================================
// 5. Protected-Prefix Keys LSE Merge (`sm_90` `_native_from` exact merge)
// ============================================================================

__global__ void __launch_bounds__(kSolThreads) sol_merge_prefix_keys_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_prefix,
    const __nv_bfloat16* __restrict__ v_prefix,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ lse,
    int heads,
    int seq_q,
    int seq_prefix,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int64_t v_seq_stride,
    int64_t o_seq_stride,
    float scale_log2) {
    // One CTA per (query_row, head, batch), 128 threads = 1 thread per head_dim channel.
    const int row = blockIdx.x;
    const int head = blockIdx.y;
    const int b = blockIdx.z;
    const int d = threadIdx.x;

    __shared__ float smem4[4];
    const __nv_bfloat16* q_ptr =
        q + (static_cast<int64_t>(b) * seq_q + row) * q_seq_stride + static_cast<int64_t>(head) * kSolD;
    const __nv_bfloat16* k_head =
        k_prefix + static_cast<int64_t>(b) * seq_prefix * k_seq_stride + static_cast<int64_t>(head) * kSolD;
    const __nv_bfloat16* v_head =
        v_prefix + static_cast<int64_t>(b) * seq_prefix * v_seq_stride + static_cast<int64_t>(head) * kSolD;
    __nv_bfloat16* o_ptr =
        out + (static_cast<int64_t>(b) * seq_q + row) * o_seq_stride + static_cast<int64_t>(head) * kSolD;

    const float q_val = bf16_to_f32(q_ptr[d]);

    float m_p = -INFINITY;
    float l_p = 0.0f;
    float o_p = 0.0f;

    for (int kp = 0; kp < seq_prefix; ++kp) {
        const float k_val = bf16_to_f32(k_head[static_cast<int64_t>(kp) * k_seq_stride + d]);
        const float dot = block_reduce_sum_4w(q_val * k_val, smem4);
        const float s = dot * scale_log2;
        const float m_new = fmaxf(m_p, s);
        const float alpha = (m_p == -INFINITY) ? 0.0f : exp2f(m_p - m_new);
        const float p = exp2f(s - m_new);
        const float v_val = bf16_to_f32(v_head[static_cast<int64_t>(kp) * v_seq_stride + d]);
        o_p = o_p * alpha + p * v_val;
        l_p = l_p * alpha + p;
        m_p = m_new;
    }

    if (l_p <= 0.0f) {
        return;
    }

    const int64_t lse_idx = (static_cast<int64_t>(b) * seq_q + row) * heads + head;
    const float lse_old_log2 = lse[lse_idx] * kLog2E;
    const float lse_pref_log2 = m_p + log2f(l_p);
    const float top = fmaxf(lse_old_log2, lse_pref_log2);
    const float w_old = (lse_old_log2 == -INFINITY) ? 0.0f : exp2f(lse_old_log2 - top);
    const float w_pref = exp2f(lse_pref_log2 - top);
    const float denom = w_old + w_pref;

    const float old_o = bf16_to_f32(o_ptr[d]);
    const float pref_o = o_p / l_p;
    const float merged = (denom > 0.0f) ? ((old_o * w_old + pref_o * w_pref) / denom) : old_o;
    o_ptr[d] = f32_to_bf16(merged);

    if (d == 0) {
        lse[lse_idx] = (top + log2f(fmaxf(denom, 1e-30f))) * kLn2;
    }
}

// ============================================================================
// 6. Sol Approximate Merge (`sm_100`/`sm_103` FA4 super-tile approximate branch)
// ============================================================================

__global__ void __launch_bounds__(kSolThreads) sol_approx_merge_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_c,
    const __nv_bfloat16* __restrict__ v_m,
    const int8_t* __restrict__ pooled_mask,
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ lse,
    int heads,
    int tokens,
    int num_blocks,
    int q_tiles,
    int k_tiles,
    int tile_q_blocks,
    int tile_k_blocks,
    float scale_log2) {
    // One CTA per (row, head), 128 threads = 1 thread per D channel.
    const int row = blockIdx.x;
    const int head = blockIdx.y;
    const int d = threadIdx.x;

    __shared__ float smem4[4];
    const int64_t row_off = (static_cast<int64_t>(row) * heads + head) * kSolD;
    const float q_val = bf16_to_f32(q[row_off + d]);

    const int q_tile = row / (tile_q_blocks * kSolBlockQ);
    const int8_t* pooled_row = pooled_mask + (static_cast<int64_t>(head) * q_tiles + q_tile) * k_tiles;
    const __nv_bfloat16* kc_head = k_c + static_cast<int64_t>(head) * num_blocks * kSolD;
    const __nv_bfloat16* vm_head = v_m + static_cast<int64_t>(head) * num_blocks * kSolD;

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float o_i = 0.0f;

    for (int j = 0; j < num_blocks; ++j) {
        const int kt = j / tile_k_blocks;
        if (kt < k_tiles && pooled_row[kt] != 0) {
            continue;
        }
        const float kc_val = bf16_to_f32(kc_head[static_cast<int64_t>(j) * kSolD + d]);
        const float dot = block_reduce_sum_4w(q_val * kc_val, smem4);
        const int len_j = min(kSolBlockK, tokens - j * kSolBlockK);
        const float s = dot * scale_log2 + log2f(static_cast<float>(len_j));
        const float m_new = fmaxf(m_i, s);
        const float alpha = (m_i == -INFINITY) ? 0.0f : exp2f(m_i - m_new);
        const float p = exp2f(s - m_new);
        const float vm_val = bf16_to_f32(vm_head[static_cast<int64_t>(j) * kSolD + d]);
        o_i = o_i * alpha + p * vm_val;
        l_i = l_i * alpha + p;
        m_i = m_new;
    }

    if (l_i <= 0.0f) {
        return;
    }

    const float exact_out = bf16_to_f32(out[row_off + d]);
    const float lse_exact = lse[static_cast<int64_t>(head) * tokens + row] * kLog2E;
    const float lse_approx = m_i + log2f(fmaxf(l_i, 1e-30f));
    const float top = fmaxf(lse_exact, lse_approx);
    const float w_exact = exp2f(lse_exact - top);
    const float w_approx = exp2f(lse_approx - top);
    const float approx = o_i / fmaxf(l_i, 1e-30f);
    const float merged = (exact_out * w_exact + approx * w_approx) / (w_exact + w_approx);
    out[row_off + d] = f32_to_bf16(merged);
}

// ============================================================================
// 7. FP8 Hadamard-128 Rotation + Per-Head E4M3 Quantization (`amax / 440.0f`)
// ============================================================================

__global__ void __launch_bounds__(kSolThreads) attn_fp8_hadamard_amax_kernel(
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ head_amax,
    int heads,
    int seq_len,
    int64_t x_seq_stride) {
    // One CTA per (head, batch), 4 warps iterate over tokens -> exact per-head amax of H_128(x).
    const int head = blockIdx.x;
    const int b = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t bh = static_cast<int64_t>(b) * heads + head;

    __shared__ float smem4[4];
    const __nv_bfloat16* x_head =
        x + static_cast<int64_t>(b) * seq_len * x_seq_stride + static_cast<int64_t>(head) * kSolD + lane * 4;

    float amax = 0.0f;
    for (int t = warp; t < seq_len; t += kSolWarps) {
        const __nv_bfloat16* p = x_head + static_cast<int64_t>(t) * x_seq_stride;
        float v[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            v[c] = bf16_to_f32(p[c]);
        }
        hadamard_rotate_128(v, lane);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            amax = fmaxf(amax, fabsf(v[c]));
        }
    }
    const float total_max = block_reduce_max_4w(amax, smem4);
    if (threadIdx.x == 0) {
        head_amax[bh] = fmaxf(total_max / kFp8E4m3Max, kMinScale);
    }
}

__global__ void __launch_bounds__(kSolThreads) attn_fp8_hadamard_quant_kernel(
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
    const int t = token_blk * kSolWarps + warp;
    if (t >= seq_len) {
        return;
    }

    const int64_t bh = static_cast<int64_t>(b) * heads + head;
    const float inv_scale = 1.0f / head_descale[bh];
    const __nv_bfloat16* p =
        x + (static_cast<int64_t>(b) * seq_len + t) * x_seq_stride + static_cast<int64_t>(head) * kSolD + lane * 4;
    float v[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        v[c] = bf16_to_f32(p[c]);
    }
    hadamard_rotate_128(v, lane);

    uint8_t* dst =
        out_fp8 + ((static_cast<int64_t>(b) * seq_len + t) * heads + head) * kSolD + lane * 4;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        dst[c] = float_to_fp8_e4m3fn(v[c] * inv_scale);
    }
}

template <bool kSparse, bool kInt8PV, bool kReturnLse>
cudaError_t launch_int8_sol_impl(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* out,
    float* lse_out,
    void* workspace,
    size_t workspace_bytes,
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
    float tau,
    int sink_q_tokens,
    int sink_k_tokens,
    const float* prev_k_mean,
    float* next_k_mean,
    cudaStream_t stream) {
    cudaError_t arch_err = check_int8_tensor_core_arch();
    if (arch_err != cudaSuccess) {
        return arch_err;
    }
    if (q == nullptr || k == nullptr || v == nullptr || out == nullptr || workspace == nullptr) {
        return cudaErrorInvalidValue;
    }
    if (kReturnLse && lse_out == nullptr) {
        return cudaErrorInvalidValue;
    }
    if (prev_k_mean != nullptr && prev_k_mean == next_k_mean) {
        return cudaErrorInvalidValue;
    }

    WorkspaceLayout layout{};
    if (!compute_workspace_layout(
            batch, heads, seq_q, seq_k, head_dim, kSparse ? 1 : 0, kInt8PV ? 1 : 0,
            kReturnLse ? 1 : 0, &layout)) {
        return cudaErrorInvalidValue;
    }
    if (workspace_bytes < layout.total_bytes) {
        return cudaErrorInvalidValue;
    }

    uint8_t* ws = static_cast<uint8_t*>(workspace);
    auto* k_sum_i64 = reinterpret_cast<int64_t*>(ws + layout.k_sum_off);
    auto* q_i8 = reinterpret_cast<int8_t*>(ws + layout.q_i8_off);
    auto* k_i8 = reinterpret_cast<int8_t*>(ws + layout.k_i8_off);
    auto* q_scale = reinterpret_cast<float*>(ws + layout.q_scale_off);
    auto* k_scale = reinterpret_cast<float*>(ws + layout.k_scale_off);
    auto* v_i8 = kInt8PV ? reinterpret_cast<int8_t*>(ws + layout.v_i8_off) : nullptr;
    auto* v_scale = kInt8PV ? reinterpret_cast<float*>(ws + layout.v_scale_off) : nullptr;

    const float scale_log2 = scale * kLog2E;
    const size_t k_sum_bytes =
        static_cast<size_t>(batch) * static_cast<size_t>(heads) * static_cast<size_t>(head_dim) * sizeof(int64_t);

    // 1. Deterministic int64 K-mean accumulation.
    cudaError_t err = cudaMemsetAsync(k_sum_i64, 0, k_sum_bytes, stream);
    if (err != cudaSuccess) {
        return err;
    }
    const dim3 kmean_grid(ceil_div(seq_k, kKMeanChunkRows), heads, batch);
    attn_int8_kmean_kernel<<<kmean_grid, kSolThreads, 0, stream>>>(
        k, k_sum_i64, heads, seq_k, k_seq_stride);

    // 2. Per-warp Q & per-CTA centered K INT8 quantization.
    const int max_blk = (layout.num_q_blk > layout.num_k_blk) ? layout.num_q_blk : layout.num_k_blk;
    const dim3 qk_grid(max_blk, heads, batch);
    attn_int8_quant_qk_kernel<<<qk_grid, kSolThreads, 0, stream>>>(
        q, k, k_sum_i64, prev_k_mean, next_k_mean,
        q_i8, q_scale, k_i8, k_scale,
        heads, seq_q, seq_k, layout.num_q_blk, layout.num_k_blk,
        layout.seq_q_pad, layout.seq_k_pad, q_seq_stride, k_seq_stride);

    // 3. Optional INT8 V quantization (always current-call V-scales x 1.1).
    if (kInt8PV) {
        const dim3 v_grid(heads, batch, 1);
        attn_int8_quant_v_kernel<<<v_grid, kSolThreads, 0, stream>>>(
            v, v_i8, v_scale, heads, seq_k, layout.seq_k_pad, v_seq_stride);
    }

    // 4. Optional Sol exact block-mean pooling & routing.
    __nv_bfloat16* k_c = nullptr;
    __nv_bfloat16* v_m = nullptr;
    int32_t* exact_counts = nullptr;
    int32_t* exact_indices = nullptr;
    uint32_t* exact_bitmask = nullptr;
    if (kSparse) {
        auto* q_c = reinterpret_cast<__nv_bfloat16*>(ws + layout.q_c_off);
        k_c = reinterpret_cast<__nv_bfloat16*>(ws + layout.k_c_off);
        v_m = reinterpret_cast<__nv_bfloat16*>(ws + layout.v_m_off);
        auto* thresh = reinterpret_cast<float*>(ws + layout.thresh_off);
        exact_counts = reinterpret_cast<int32_t*>(ws + layout.exact_counts_off);
        exact_indices = reinterpret_cast<int32_t*>(ws + layout.exact_indices_off);
        exact_bitmask = reinterpret_cast<uint32_t*>(ws + layout.exact_bitmask_off);

        sol_pool_qkv_bf16_kernel<<<qk_grid, kSolThreads, 0, stream>>>(
            q, k, v, k_sum_i64, prev_k_mean, q_c, k_c, v_m,
            heads, seq_q, seq_k, layout.num_q_blk, layout.num_k_blk,
            q_seq_stride, k_seq_stride, v_seq_stride);

        const int sink_q_end_blk = (sink_q_tokens > 0) ? ceil_div(sink_q_tokens, kSolBlockQ) : 0;
        const int sink_k_end_blk = (sink_k_tokens > 0) ? ceil_div(sink_k_tokens, kSolBlockK) : 0;
        const dim3 route_grid(layout.num_q_blk, heads, batch);
        sol_exact_threshold_and_route_kernel<<<route_grid, kSolThreads, 0, stream>>>(
            q_c, k_c, thresh, exact_counts, exact_indices, exact_bitmask,
            heads, layout.num_q_blk, layout.num_k_blk, layout.num_k_words,
            sink_q_end_blk, sink_k_end_blk, scale_log2, tau);
    }

    // 5. Fused INT8/Sol MMA mainloop.
    const dim3 attn_grid(layout.num_q_blk, heads, batch);
    attn_int8_sol_mma_128_kernel<kSparse, kInt8PV, kReturnLse><<<attn_grid, kSolThreads, 0, stream>>>(
        q, v, q_i8, k_i8, v_i8, q_scale, k_scale, v_scale,
        k_sum_i64, prev_k_mean,
        k_c, v_m, exact_counts, exact_indices, exact_bitmask,
        out, lse_out,
        heads, seq_q, seq_k, layout.num_q_blk, layout.num_k_blk, layout.num_k_words,
        layout.seq_q_pad, layout.seq_k_pad,
        q_seq_stride, v_seq_stride, o_seq_stride, scale_log2);

    return cudaGetLastError();
}

}  // namespace
}  // namespace strassen_sol

extern "C" {

STRASSEN_EXPORT int strassen_attn_sol_workspace_bytes(
    int batch,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim,
    int sparse_mode,
    int int8_pv,
    int return_lse,
    size_t* out_bytes) {
    if (out_bytes == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    strassen_sol::WorkspaceLayout layout{};
    if (!strassen_sol::compute_workspace_layout(
            batch, heads, seq_q, seq_k, head_dim, sparse_mode, int8_pv, return_lse, &layout)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    *out_bytes = layout.total_bytes;
    return static_cast<int>(cudaSuccess);
}

STRASSEN_EXPORT int strassen_attn_int8_dense_bf16(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    float* lse_out,
    void* workspace,
    size_t workspace_bytes,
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
    int int8_pv,
    const float* prev_k_mean,
    float* next_k_mean,
    cudaStream_t stream) {
    const auto* qp = static_cast<const __nv_bfloat16*>(q);
    const auto* kp = static_cast<const __nv_bfloat16*>(k);
    const auto* vp = static_cast<const __nv_bfloat16*>(v);
    auto* op = static_cast<__nv_bfloat16*>(out);
    const bool use_int8_pv = (int8_pv != 0);
    const bool ret_lse = (lse_out != nullptr);
    cudaError_t err = cudaErrorInvalidValue;
    if (use_int8_pv) {
        if (ret_lse) {
            err = strassen_sol::launch_int8_sol_impl<false, true, true>(
                qp, kp, vp, op, lse_out, workspace, workspace_bytes,
                batch, heads, seq_q, seq_k, head_dim,
                q_seq_stride, k_seq_stride, v_seq_stride, o_seq_stride,
                scale, 0.0f, 0, 0, prev_k_mean, next_k_mean, stream);
        } else {
            err = strassen_sol::launch_int8_sol_impl<false, true, false>(
                qp, kp, vp, op, nullptr, workspace, workspace_bytes,
                batch, heads, seq_q, seq_k, head_dim,
                q_seq_stride, k_seq_stride, v_seq_stride, o_seq_stride,
                scale, 0.0f, 0, 0, prev_k_mean, next_k_mean, stream);
        }
    } else {
        if (ret_lse) {
            err = strassen_sol::launch_int8_sol_impl<false, false, true>(
                qp, kp, vp, op, lse_out, workspace, workspace_bytes,
                batch, heads, seq_q, seq_k, head_dim,
                q_seq_stride, k_seq_stride, v_seq_stride, o_seq_stride,
                scale, 0.0f, 0, 0, prev_k_mean, next_k_mean, stream);
        } else {
            err = strassen_sol::launch_int8_sol_impl<false, false, false>(
                qp, kp, vp, op, nullptr, workspace, workspace_bytes,
                batch, heads, seq_q, seq_k, head_dim,
                q_seq_stride, k_seq_stride, v_seq_stride, o_seq_stride,
                scale, 0.0f, 0, 0, prev_k_mean, next_k_mean, stream);
        }
    }
    return static_cast<int>(err);
}

STRASSEN_EXPORT int strassen_attn_sol_bf16(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    float* lse_out,
    void* workspace,
    size_t workspace_bytes,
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
    float tau,
    int sink_q_tokens,
    int sink_k_tokens,
    int int8_pv,
    const float* prev_k_mean,
    float* next_k_mean,
    cudaStream_t stream) {
    const auto* qp = static_cast<const __nv_bfloat16*>(q);
    const auto* kp = static_cast<const __nv_bfloat16*>(k);
    const auto* vp = static_cast<const __nv_bfloat16*>(v);
    auto* op = static_cast<__nv_bfloat16*>(out);
    const bool use_int8_pv = (int8_pv != 0);
    const bool ret_lse = (lse_out != nullptr);
    cudaError_t err = cudaErrorInvalidValue;
    if (use_int8_pv) {
        if (ret_lse) {
            err = strassen_sol::launch_int8_sol_impl<true, true, true>(
                qp, kp, vp, op, lse_out, workspace, workspace_bytes,
                batch, heads, seq_q, seq_k, head_dim,
                q_seq_stride, k_seq_stride, v_seq_stride, o_seq_stride,
                scale, tau, sink_q_tokens, sink_k_tokens, prev_k_mean, next_k_mean, stream);
        } else {
            err = strassen_sol::launch_int8_sol_impl<true, true, false>(
                qp, kp, vp, op, nullptr, workspace, workspace_bytes,
                batch, heads, seq_q, seq_k, head_dim,
                q_seq_stride, k_seq_stride, v_seq_stride, o_seq_stride,
                scale, tau, sink_q_tokens, sink_k_tokens, prev_k_mean, next_k_mean, stream);
        }
    } else {
        if (ret_lse) {
            err = strassen_sol::launch_int8_sol_impl<true, false, true>(
                qp, kp, vp, op, lse_out, workspace, workspace_bytes,
                batch, heads, seq_q, seq_k, head_dim,
                q_seq_stride, k_seq_stride, v_seq_stride, o_seq_stride,
                scale, tau, sink_q_tokens, sink_k_tokens, prev_k_mean, next_k_mean, stream);
        } else {
            err = strassen_sol::launch_int8_sol_impl<true, false, false>(
                qp, kp, vp, op, nullptr, workspace, workspace_bytes,
                batch, heads, seq_q, seq_k, head_dim,
                q_seq_stride, k_seq_stride, v_seq_stride, o_seq_stride,
                scale, tau, sink_q_tokens, sink_k_tokens, prev_k_mean, next_k_mean, stream);
        }
    }
    return static_cast<int>(err);
}

STRASSEN_EXPORT int strassen_sol_merge_prefix_keys_bf16(
    const void* q,
    const void* k_prefix,
    const void* v_prefix,
    void* out,
    float* lse,
    int batch,
    int heads,
    int seq_q,
    int seq_prefix,
    int head_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int64_t v_seq_stride,
    int64_t o_seq_stride,
    float scale,
    cudaStream_t stream) {
    if (q == nullptr || k_prefix == nullptr || v_prefix == nullptr || out == nullptr ||
        lse == nullptr || batch <= 0 || heads <= 0 || seq_q <= 0 || seq_prefix <= 0 ||
        head_dim != strassen_sol::kSolD) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const dim3 grid(seq_q, heads, batch);
    strassen_sol::sol_merge_prefix_keys_bf16_kernel<<<grid, strassen_sol::kSolThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q),
        static_cast<const __nv_bfloat16*>(k_prefix),
        static_cast<const __nv_bfloat16*>(v_prefix),
        static_cast<__nv_bfloat16*>(out),
        lse,
        heads,
        seq_q,
        seq_prefix,
        q_seq_stride,
        k_seq_stride,
        v_seq_stride,
        o_seq_stride,
        scale * strassen_sol::kLog2E);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_sol_approx_merge_bf16(
    const void* q,
    const void* k_c,
    const void* v_m,
    const int8_t* pooled_mask,
    void* out,
    const float* lse,
    int heads,
    int tokens,
    int num_blocks,
    int q_tiles,
    int k_tiles,
    int tile_q_blocks,
    int tile_k_blocks,
    int head_dim,
    float scale,
    cudaStream_t stream) {
    if (q == nullptr || k_c == nullptr || v_m == nullptr || pooled_mask == nullptr ||
        out == nullptr || lse == nullptr || heads <= 0 || tokens <= 0 || num_blocks <= 0 ||
        q_tiles <= 0 || k_tiles <= 0 || tile_q_blocks <= 0 || tile_k_blocks <= 0 ||
        head_dim != strassen_sol::kSolD) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const dim3 grid(tokens, heads, 1);
    strassen_sol::sol_approx_merge_bf16_kernel<<<grid, strassen_sol::kSolThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q),
        static_cast<const __nv_bfloat16*>(k_c),
        static_cast<const __nv_bfloat16*>(v_m),
        pooled_mask,
        static_cast<__nv_bfloat16*>(out),
        lse,
        heads,
        tokens,
        num_blocks,
        q_tiles,
        k_tiles,
        tile_q_blocks,
        tile_k_blocks,
        scale * strassen_sol::kLog2E);
    return static_cast<int>(cudaGetLastError());
}

STRASSEN_EXPORT int strassen_attn_fp8_hadamard_quant_bf16(
    const void* x,
    void* out_fp8,
    float* out_descale,
    int batch,
    int heads,
    int seq_len,
    int head_dim,
    int64_t x_seq_stride,
    cudaStream_t stream) {
    if (x == nullptr || out_fp8 == nullptr || out_descale == nullptr || batch <= 0 || heads <= 0 ||
        seq_len <= 0 || head_dim != strassen_sol::kSolD) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const auto* xp = static_cast<const __nv_bfloat16*>(x);
    const dim3 amax_grid(heads, batch, 1);
    strassen_sol::attn_fp8_hadamard_amax_kernel<<<amax_grid, strassen_sol::kSolThreads, 0, stream>>>(
        xp, out_descale, heads, seq_len, x_seq_stride);

    const dim3 quant_grid(strassen_sol::ceil_div(seq_len, strassen_sol::kSolWarps), heads, batch);
    strassen_sol::attn_fp8_hadamard_quant_kernel<<<quant_grid, strassen_sol::kSolThreads, 0, stream>>>(
        xp, out_descale, static_cast<uint8_t*>(out_fp8), heads, seq_len, x_seq_stride);

    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
