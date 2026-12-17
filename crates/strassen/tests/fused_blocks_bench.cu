// SPDX-License-Identifier: Apache-2.0
// Standalone CUDA C++20 Rule 17 validation & microbenchmark harness for Custom Fusions 1 & 2
// (`cr-369` & `cr-370` in `crates/strassen/csrc/strassen_fused_blocks.cu`).
//
// Compile & run on RTX 5090 (`sm_120`; replace `sm_120` with `sm_89`/`sm_90`/`sm_100` as needed):
//   nvcc -std=c++20 -arch=sm_120 -O3 --ptxas-options=-v \
//       crates/strassen/tests/fused_blocks_bench.cu \
//       crates/strassen/csrc/strassen_fused_blocks.cu \
//       -o /tmp/fused_blocks_bench
//   /tmp/fused_blocks_bench

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {

int strassen_fused_blocks_workspace_bytes(
    int op_kind,
    int batch,
    int seq,
    int heads_q,
    int heads_kv,
    int head_dim,
    int cols,
    size_t* out_bytes);

int strassen_fused_qkv_norm_rope_bf16(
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
    cudaStream_t stream);

int strassen_fused_qkv_norm_rope_quant_int8(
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
    cudaStream_t stream);

int strassen_fused_residual_rmsnorm_adaln_bf16(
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
    cudaStream_t stream);

int strassen_fused_residual_rmsnorm_adaln_fp8(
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
    cudaStream_t stream);

}  // extern "C"

namespace {

#define CUDA_CHECK(expr)                                                                         \
    do {                                                                                         \
        const cudaError_t _err = static_cast<cudaError_t>(expr);                                 \
        if (_err != cudaSuccess) {                                                               \
            std::fprintf(                                                                        \
                stderr, "CUDA error %d (%s) at %s:%d: %s\n", static_cast<int>(_err),             \
                cudaGetErrorString(_err), __FILE__, __LINE__, #expr);                            \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;

    DevBuf() = default;
    explicit DevBuf(size_t n) : count(n) {
        if (n > 0) {
            CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(T)));
        }
    }
    ~DevBuf() {
        if (ptr != nullptr) {
            cudaFree(ptr);
        }
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    void upload(const std::vector<T>& h) {
        if (!h.empty()) {
            CUDA_CHECK(cudaMemcpy(ptr, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
        }
    }

    std::vector<T> download() const {
        std::vector<T> h(count);
        if (count > 0) {
            CUDA_CHECK(cudaMemcpy(h.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
        }
        return h;
    }
};

// Portable IEEE-754 host BF16 round-to-nearest-even helpers.
static inline uint16_t host_f32_to_bf16_bits(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

static inline __nv_bfloat16 host_f32_to_bf16(float v) {
    const uint16_t raw = host_f32_to_bf16_bits(v);
    __nv_bfloat16 out;
    std::memcpy(&out, &raw, sizeof(out));
    return out;
}

static inline float host_bf16_to_f32(__nv_bfloat16 v) {
    uint16_t raw = 0;
    std::memcpy(&raw, &v, sizeof(raw));
    const uint32_t bits = static_cast<uint32_t>(raw) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline float host_fp8_e4m3fn_to_f32(uint8_t b) {
    const float sign = (b & 0x80u) ? -1.0f : 1.0f;
    const int exp = (b >> 3) & 0x0f;
    const int mant = b & 0x07;
    if (exp == 15 && mant == 7) {
        return NAN;
    }
    if (exp == 0) {
        return sign * std::ldexp(static_cast<float>(mant) / 8.0f, -6);
    }
    return sign * std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, exp - 7);
}

static inline float det_rand(uint64_t idx, uint64_t seed) {
    uint64_t x = idx * 0x9e3779b97f4a7c15ULL ^ (seed * 0xbf58476d1ce4e5b9ULL);
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    // Uniform in [-1.5, 1.5]
    const double u = static_cast<double>(x >> 11) * (1.0 / static_cast<double>(1ULL << 53));
    return static_cast<float>((u * 2.0 - 1.0) * 1.5);
}

struct ParityStats {
    double max_abs = 0.0;
    double cosine = 1.0;
};

static ParityStats compute_parity(const std::vector<float>& got, const std::vector<float>& ref) {
    if (got.size() != ref.size()) {
        std::fprintf(stderr, "Size mismatch: got %zu vs ref %zu\n", got.size(), ref.size());
        std::exit(1);
    }
    double max_abs = 0.0;
    double dot = 0.0;
    double ng = 0.0;
    double nr = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            std::fprintf(stderr, "Non-finite value at %zu: got=%g ref=%g\n", i, got[i], ref[i]);
            std::exit(1);
        }
        const double g = static_cast<double>(got[i]);
        const double r = static_cast<double>(ref[i]);
        max_abs = std::max(max_abs, std::abs(g - r));
        dot += g * r;
        ng += g * g;
        nr += r * r;
    }
    const double denom = std::sqrt(ng) * std::sqrt(nr);
    const double cos_sim = (denom > 0.0) ? (dot / denom) : 1.0;
    return ParityStats{max_abs, cos_sim};
}

static void make_rope_tables(
    int seq, int rotary_dim, std::vector<float>& cos_h, std::vector<float>& sin_h) {
    const int half = rotary_dim / 2;
    cos_h.resize(static_cast<size_t>(seq) * half);
    sin_h.resize(static_cast<size_t>(seq) * half);
    for (int s = 0; s < seq; ++s) {
        for (int p = 0; p < half; ++p) {
            const double inv_freq = 1.0 / std::pow(10000.0, static_cast<double>(2 * p) / rotary_dim);
            const double angle = static_cast<double>(s) * inv_freq;
            cos_h[static_cast<size_t>(s) * half + p] = static_cast<float>(std::cos(angle));
            sin_h[static_cast<size_t>(s) * half + p] = static_cast<float>(std::sin(angle));
        }
    }
}

// ============================================================================
// Unfused Baseline Kernels (for head-to-head real-GPU timing comparison)
// ============================================================================

__global__ void baseline_slice_copy_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int64_t tokens,
    int64_t src_stride,
    int64_t src_col_offset,
    int width) {
    const int64_t total = tokens * static_cast<int64_t>(width);
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int64_t tok = idx / width;
    const int col = static_cast<int>(idx % width);
    dst[idx] = src[tok * src_stride + src_col_offset + col];
}

__global__ void baseline_qk_rmsnorm_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    int64_t rows,
    int dim,
    float eps) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + warp;
    if (row >= rows) {
        return;
    }
    __nv_bfloat16* r = x + row * dim;
    float sum_sq = 0.0f;
    for (int c = lane; c < dim; c += 32) {
        const float v = __bfloat162float(r[c]);
        sum_sq = fmaf(v, v, sum_sq);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    }
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(dim) + eps);
    for (int c = lane; c < dim; c += 32) {
        const float v = __bfloat162float(r[c]);
        const float w = weight != nullptr ? __bfloat162float(weight[c]) : 1.0f;
        r[c] = __float2bfloat16_rn(v * inv_rms * w);
    }
}

__global__ void baseline_rope_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    int batch,
    int seq,
    int heads,
    int head_dim,
    int interleaved) {
    const int half = head_dim >> 1;
    const int64_t total = static_cast<int64_t>(batch) * seq * heads * half;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int p = static_cast<int>(idx % half);
    int64_t tmp = idx / half;
    const int h = static_cast<int>(tmp % heads);
    tmp /= heads;
    const int s = static_cast<int>(tmp % seq);
    const int b = static_cast<int>(tmp / seq);
    __nv_bfloat16* row =
        x + ((static_cast<int64_t>(b) * seq + s) * heads + h) * head_dim;
    const int i0 = interleaved ? (2 * p) : p;
    const int i1 = interleaved ? (2 * p + 1) : (p + half);
    const float x0 = __bfloat162float(row[i0]);
    const float x1 = __bfloat162float(row[i1]);
    const float c = cos_table[static_cast<int64_t>(s) * half + p];
    const float sv = sin_table[static_cast<int64_t>(s) * half + p];
    row[i0] = __float2bfloat16_rn(x0 * c - x1 * sv);
    row[i1] = __float2bfloat16_rn(x0 * sv + x1 * c);
}

__global__ void baseline_gate_residual_bf16_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    int64_t rows,
    int cols,
    int64_t rows_per_gate) {
    const int64_t total = rows * static_cast<int64_t>(cols);
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int64_t row = idx / cols;
    const int col = static_cast<int>(idx % cols);
    const int64_t g_row = rows_per_gate > 0 ? (row / rows_per_gate) : 0;
    const float rv = __bfloat162float(residual[idx]);
    const float xv = __bfloat162float(x[idx]);
    const float gv = gate != nullptr ? __bfloat162float(gate[g_row * cols + col]) : 1.0f;
    out[idx] = __float2bfloat16_rn(fmaf(gv, xv, rv));
}

__global__ void baseline_adaln_rmsnorm_bf16_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ shift,
    const __nv_bfloat16* __restrict__ scale,
    int64_t rows,
    int cols,
    int64_t rows_per_mod,
    float eps) {
    __shared__ float smem[8];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const __nv_bfloat16* row_in = x + row * static_cast<int64_t>(cols);
    __nv_bfloat16* row_out = out + row * static_cast<int64_t>(cols);
    const int64_t mod_row = rows_per_mod > 0 ? (row / rows_per_mod) : 0;
    const __nv_bfloat16* sh_row = shift != nullptr ? (shift + mod_row * cols) : nullptr;
    const __nv_bfloat16* sc_row = scale != nullptr ? (scale + mod_row * cols) : nullptr;

    float sum_sq = 0.0f;
    for (int c = tid; c < cols; c += 256) {
        const float v = __bfloat162float(row_in[c]);
        sum_sq = fmaf(v, v, sum_sq);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    }
    if (lane == 0) {
        smem[warp] = sum_sq;
    }
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? smem[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            t += __shfl_xor_sync(0xffffffffu, t, off);
        }
        if (lane == 0) {
            smem[0] = t;
        }
    }
    __syncthreads();
    const float inv_rms = rsqrtf(smem[0] / static_cast<float>(cols) + eps);

    for (int c = tid; c < cols; c += 256) {
        const float w = weight != nullptr ? __bfloat162float(weight[c]) : 1.0f;
        const float norm = __bfloat162float(row_in[c]) * inv_rms * w;
        const float sc = sc_row != nullptr ? (1.0f + __bfloat162float(sc_row[c])) : 1.0f;
        const float sh = sh_row != nullptr ? __bfloat162float(sh_row[c]) : 0.0f;
        row_out[c] = __float2bfloat16_rn(fmaf(norm, sc, sh));
    }
}

__global__ void baseline_fp8_quant_rowwise_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ out,
    float* __restrict__ scales,
    int64_t rows,
    int cols) {
    __shared__ float smem[8];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const __nv_bfloat16* row_in = x + row * static_cast<int64_t>(cols);
    uint8_t* row_out = out + row * static_cast<int64_t>(cols);

    float amax = 0.0f;
    for (int c = tid; c < cols; c += 256) {
        amax = fmaxf(amax, fabsf(__bfloat162float(row_in[c])));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    if (lane == 0) {
        smem[warp] = amax;
    }
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? smem[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        }
        if (lane == 0) {
            smem[0] = m;
        }
    }
    __syncthreads();
    const float row_amax = smem[0];
    const float row_scale = fmaxf(row_amax / 448.0f, 1e-12f);
    const float inv_scale = (row_amax > 0.0f) ? (448.0f / row_amax) : 0.0f;
    if (tid == 0) {
        scales[row] = row_scale;
    }
    for (int c = tid; c < cols; c += 256) {
        const float scaled = __bfloat162float(row_in[c]) * inv_scale;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        uint16_t packed = 0;
        asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(0.0f), "f"(scaled));
        row_out[c] = static_cast<uint8_t>(packed & 0xffu);
#else
        row_out[c] = static_cast<uint8_t>(max(-127, min(127, __float2int_rn(scaled))));
#endif
    }
}

// ============================================================================
// Test Suite 1: Kernel 1a (`strassen_fused_qkv_norm_rope_bf16`) Parity
// ============================================================================

static void test_qkv_norm_rope_bf16(
    int batch,
    int seq,
    int heads_q,
    int heads_kv,
    int head_dim,
    int rotary_dim,
    int64_t extra_stride,
    int norm_mode,
    int interleaved) {
    const float eps = 1e-6f;
    const int64_t min_stride = static_cast<int64_t>(heads_q + 2 * heads_kv) * head_dim;
    const int64_t stride = min_stride + extra_stride;
    const int64_t tokens = static_cast<int64_t>(batch) * seq;

    std::vector<__nv_bfloat16> h_qkv(tokens * stride);
    for (size_t i = 0; i < h_qkv.size(); ++i) {
        h_qkv[i] = host_f32_to_bf16(det_rand(i, 101));
    }
    std::vector<__nv_bfloat16> h_qw(head_dim), h_kw(head_dim);
    for (int d = 0; d < head_dim; ++d) {
        h_qw[d] = host_f32_to_bf16(0.8f + 0.25f * det_rand(d, 202));
        h_kw[d] = host_f32_to_bf16(0.9f + 0.25f * det_rand(d, 303));
    }
    std::vector<float> h_cos, h_sin;
    make_rope_tables(seq, rotary_dim, h_cos, h_sin);

    DevBuf<__nv_bfloat16> d_qkv(h_qkv.size()), d_qw(head_dim), d_kw(head_dim);
    DevBuf<float> d_cos(h_cos.size()), d_sin(h_sin.size());
    DevBuf<__nv_bfloat16> d_q(tokens * heads_q * head_dim);
    DevBuf<__nv_bfloat16> d_k(tokens * heads_kv * head_dim);
    DevBuf<__nv_bfloat16> d_v(tokens * heads_kv * head_dim);
    d_qkv.upload(h_qkv);
    d_qw.upload(h_qw);
    d_kw.upload(h_kw);
    d_cos.upload(h_cos);
    d_sin.upload(h_sin);

    CUDA_CHECK(strassen_fused_qkv_norm_rope_bf16(
        d_qkv.ptr, d_qw.ptr, d_kw.ptr, d_cos.ptr, d_sin.ptr, d_q.ptr, d_k.ptr, d_v.ptr,
        batch, seq, heads_q, heads_kv, head_dim, rotary_dim, stride, norm_mode, interleaved, eps,
        nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    const auto got_q_bf = d_q.download();
    const auto got_k_bf = d_k.download();
    const auto got_v_bf = d_v.download();

    // Exact FP32 CPU reference
    const int half_rot = rotary_dim / 2;
    std::vector<float> ref_q(got_q_bf.size()), ref_k(got_k_bf.size()), ref_v(got_v_bf.size());
    std::vector<float> got_q(got_q_bf.size()), got_k(got_k_bf.size()), got_v(got_v_bf.size());
    for (size_t i = 0; i < got_q_bf.size(); ++i) got_q[i] = host_bf16_to_f32(got_q_bf[i]);
    for (size_t i = 0; i < got_k_bf.size(); ++i) got_k[i] = host_bf16_to_f32(got_k_bf[i]);
    for (size_t i = 0; i < got_v_bf.size(); ++i) got_v[i] = host_bf16_to_f32(got_v_bf[i]);

    auto run_ref = [&](int h_count, int64_t head_off, const std::vector<__nv_bfloat16>& w_bf,
                       std::vector<float>& out, bool is_v) {
        std::vector<float> tmp(head_dim);
        for (int b = 0; b < batch; ++b) {
            for (int s = 0; s < seq; ++s) {
                const int64_t tok = static_cast<int64_t>(b) * seq + s;
                for (int h = 0; h < h_count; ++h) {
                    const int64_t src_base = tok * stride + (head_off + h) * head_dim;
                    const int64_t dst_base = (tok * h_count + h) * head_dim;
                    if (is_v) {
                        for (int d = 0; d < head_dim; ++d) {
                            out[dst_base + d] = host_bf16_to_f32(h_qkv[src_base + d]);
                        }
                        continue;
                    }
                    double sum_sq = 0.0;
                    for (int d = 0; d < head_dim; ++d) {
                        const float v = host_bf16_to_f32(h_qkv[src_base + d]);
                        tmp[d] = v;
                        sum_sq += static_cast<double>(v) * static_cast<double>(v);
                    }
                    const float inv_rms = (norm_mode != 0)
                        ? static_cast<float>(1.0 / std::sqrt(sum_sq / head_dim + eps))
                        : 1.0f;
                    for (int d = 0; d < head_dim; ++d) {
                        const float w = (norm_mode == 0)
                            ? 1.0f
                            : (norm_mode == 2 ? (1.0f + host_bf16_to_f32(w_bf[d]))
                                              : host_bf16_to_f32(w_bf[d]));
                        tmp[d] = tmp[d] * inv_rms * w;
                    }
                    const float* cos_s = h_cos.data() + static_cast<size_t>(s) * half_rot;
                    const float* sin_s = h_sin.data() + static_cast<size_t>(s) * half_rot;
                    if (interleaved != 0) {
                        for (int p = 0; p < half_rot; ++p) {
                            const float x0 = tmp[2 * p];
                            const float x1 = tmp[2 * p + 1];
                            const float c = cos_s[p];
                            const float sv = sin_s[p];
                            tmp[2 * p] = x0 * c - x1 * sv;
                            tmp[2 * p + 1] = x0 * sv + x1 * c;
                        }
                    } else {
                        for (int p = 0; p < half_rot; ++p) {
                            const float x0 = tmp[p];
                            const float x1 = tmp[p + half_rot];
                            const float c = cos_s[p];
                            const float sv = sin_s[p];
                            tmp[p] = x0 * c - x1 * sv;
                            tmp[p + half_rot] = x0 * sv + x1 * c;
                        }
                    }
                    for (int d = 0; d < head_dim; ++d) {
                        out[dst_base + d] = tmp[d];
                    }
                }
            }
        }
    };

    run_ref(heads_q, 0, h_qw, ref_q, false);
    run_ref(heads_kv, heads_q, h_kw, ref_k, false);
    run_ref(heads_kv, heads_q + heads_kv, h_kw, ref_v, true);

    const auto pq = compute_parity(got_q, ref_q);
    const auto pk = compute_parity(got_k, ref_k);
    const auto pv = compute_parity(got_v, ref_v);
    const bool ok = (pq.cosine >= 0.99995 && pk.cosine >= 0.99995 && pv.max_abs == 0.0 &&
                     pq.max_abs <= 0.05 && pk.max_abs <= 0.05);
    std::printf(
        "  [%s] QKV-BF16 B=%d S=%-5d Hq=%-2d Hkv=%-2d D=%-3d rot=%-3d stride+%lld norm=%d inter=%d | "
        "Q(max=%.5f cos=%.6f) K(max=%.5f cos=%.6f) V(max=%.1f)\n",
        ok ? "PASS" : "FAIL", batch, seq, heads_q, heads_kv, head_dim, rotary_dim,
        static_cast<long long>(extra_stride), norm_mode, interleaved, pq.max_abs, pq.cosine,
        pk.max_abs, pk.cosine, pv.max_abs);
    if (!ok) {
        std::exit(1);
    }
}

// ============================================================================
// Test Suite 2: Kernel 1b (`strassen_fused_qkv_norm_rope_quant_int8`) Parity
// ============================================================================

static void test_qkv_norm_rope_quant_int8(
    int batch,
    int seq,
    int heads_q,
    int heads_kv,
    int head_dim,
    int rotary_dim,
    int interleaved,
    bool use_k_mean) {
    const float eps = 1e-6f;
    const int64_t stride = static_cast<int64_t>(heads_q + 2 * heads_kv) * head_dim;
    const int64_t tokens = static_cast<int64_t>(batch) * seq;
    const int num_q_cta = (seq + 127) / 128;
    const int seq_q_pad = num_q_cta * 128;
    const int num_q_scales = num_q_cta * 8;
    const int num_k_blk = (seq + 63) / 64;
    const int seq_k_pad = num_k_blk * 64;

    std::vector<__nv_bfloat16> h_qkv(tokens * stride);
    for (size_t i = 0; i < h_qkv.size(); ++i) h_qkv[i] = host_f32_to_bf16(det_rand(i, 404));
    std::vector<__nv_bfloat16> h_qw(head_dim), h_kw(head_dim);
    for (int d = 0; d < head_dim; ++d) {
        h_qw[d] = host_f32_to_bf16(1.0f + 0.2f * det_rand(d, 505));
        h_kw[d] = host_f32_to_bf16(1.0f + 0.2f * det_rand(d, 606));
    }
    std::vector<float> h_cos, h_sin;
    make_rope_tables(seq, rotary_dim, h_cos, h_sin);
    std::vector<float> h_kmean(static_cast<size_t>(batch) * heads_kv * head_dim, 0.0f);
    if (use_k_mean) {
        for (size_t i = 0; i < h_kmean.size(); ++i) h_kmean[i] = 0.2f * det_rand(i, 707);
    }

    DevBuf<__nv_bfloat16> d_qkv(h_qkv.size()), d_qw(head_dim), d_kw(head_dim);
    DevBuf<float> d_cos(h_cos.size()), d_sin(h_sin.size()), d_kmean(h_kmean.size());
    DevBuf<int8_t> d_qi8(static_cast<size_t>(batch) * heads_q * seq_q_pad * head_dim);
    DevBuf<float> d_qs(static_cast<size_t>(batch) * heads_q * num_q_scales);
    DevBuf<int8_t> d_ki8(static_cast<size_t>(batch) * heads_kv * seq_k_pad * head_dim);
    DevBuf<float> d_ks(static_cast<size_t>(batch) * heads_kv * num_k_blk);
    DevBuf<__nv_bfloat16> d_v(tokens * heads_kv * head_dim);
    // Pre-fill padded outputs with 0x55 to verify zero-padding of ragged tails!
    CUDA_CHECK(cudaMemset(d_qi8.ptr, 0x55, d_qi8.count));
    CUDA_CHECK(cudaMemset(d_ki8.ptr, 0x55, d_ki8.count));

    d_qkv.upload(h_qkv);
    d_qw.upload(h_qw);
    d_kw.upload(h_kw);
    d_cos.upload(h_cos);
    d_sin.upload(h_sin);
    d_kmean.upload(h_kmean);

    CUDA_CHECK(strassen_fused_qkv_norm_rope_quant_int8(
        d_qkv.ptr, d_qw.ptr, d_kw.ptr, d_cos.ptr, d_sin.ptr, use_k_mean ? d_kmean.ptr : nullptr,
        d_qi8.ptr, d_qs.ptr, d_ki8.ptr, d_ks.ptr, d_v.ptr,
        batch, seq, heads_q, heads_kv, head_dim, rotary_dim, stride, 1, interleaved, eps,
        nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    // Reference BF16 Q/K via GPU BF16 kernel (already validated against FP32 CPU ref above).
    DevBuf<__nv_bfloat16> d_qref(tokens * heads_q * head_dim);
    DevBuf<__nv_bfloat16> d_kref(tokens * heads_kv * head_dim);
    DevBuf<__nv_bfloat16> d_vref(tokens * heads_kv * head_dim);
    CUDA_CHECK(strassen_fused_qkv_norm_rope_bf16(
        d_qkv.ptr, d_qw.ptr, d_kw.ptr, d_cos.ptr, d_sin.ptr, d_qref.ptr, d_kref.ptr, d_vref.ptr,
        batch, seq, heads_q, heads_kv, head_dim, rotary_dim, stride, 1, interleaved, eps,
        nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    const auto got_qi8 = d_qi8.download();
    const auto got_qs = d_qs.download();
    const auto got_ki8 = d_ki8.download();
    const auto got_ks = d_ks.download();
    const auto got_v = d_v.download();
    const auto ref_qbf = d_qref.download();
    const auto ref_kbf = d_kref.download();
    const auto ref_vbf = d_vref.download();

    // Check zero-padding for rows >= seq.
    for (int b = 0; b < batch; ++b) {
        for (int h = 0; h < heads_q; ++h) {
            const int bh = b * heads_q + h;
            for (int r = seq; r < seq_q_pad; ++r) {
                for (int d = 0; d < head_dim; ++d) {
                    if (got_qi8[(static_cast<size_t>(bh) * seq_q_pad + r) * head_dim + d] != 0) {
                        std::fprintf(stderr, "Q ragged tail non-zero at bh=%d r=%d d=%d\n", bh, r, d);
                        std::exit(1);
                    }
                }
            }
        }
        for (int h = 0; h < heads_kv; ++h) {
            const int bh = b * heads_kv + h;
            for (int r = seq; r < seq_k_pad; ++r) {
                for (int d = 0; d < head_dim; ++d) {
                    if (got_ki8[(static_cast<size_t>(bh) * seq_k_pad + r) * head_dim + d] != 0) {
                        std::fprintf(stderr, "K ragged tail non-zero at bh=%d r=%d d=%d\n", bh, r, d);
                        std::exit(1);
                    }
                }
            }
        }
    }

    // Dequantize and compare against BF16 ref (minus k_mean for K).
    std::vector<float> deq_q(tokens * heads_q * head_dim), ref_q(tokens * heads_q * head_dim);
    std::vector<float> deq_k(tokens * heads_kv * head_dim), ref_k(tokens * heads_kv * head_dim);
    for (int b = 0; b < batch; ++b) {
        for (int s = 0; s < seq; ++s) {
            const int64_t tok = static_cast<int64_t>(b) * seq + s;
            for (int h = 0; h < heads_q; ++h) {
                const int bh = b * heads_q + h;
                const float sc = got_qs[static_cast<size_t>(bh) * num_q_scales + (s / 16)];
                for (int d = 0; d < head_dim; ++d) {
                    const size_t i8_idx = (static_cast<size_t>(bh) * seq_q_pad + s) * head_dim + d;
                    const size_t bshd_idx = (tok * heads_q + h) * head_dim + d;
                    deq_q[bshd_idx] = static_cast<float>(got_qi8[i8_idx]) * sc;
                    ref_q[bshd_idx] = host_bf16_to_f32(ref_qbf[bshd_idx]);
                }
            }
            for (int h = 0; h < heads_kv; ++h) {
                const int bh = b * heads_kv + h;
                const float sc = got_ks[static_cast<size_t>(bh) * num_k_blk + (s / 64)];
                for (int d = 0; d < head_dim; ++d) {
                    const size_t i8_idx = (static_cast<size_t>(bh) * seq_k_pad + s) * head_dim + d;
                    const size_t bshd_idx = (tok * heads_kv + h) * head_dim + d;
                    const float km = use_k_mean ? h_kmean[static_cast<size_t>(bh) * head_dim + d] : 0.0f;
                    deq_k[bshd_idx] = static_cast<float>(got_ki8[i8_idx]) * sc;
                    ref_k[bshd_idx] = host_bf16_to_f32(ref_kbf[bshd_idx]) - km;
                }
            }
        }
    }
    bool v_exact = (got_v.size() == ref_vbf.size());
    for (size_t i = 0; i < got_v.size() && v_exact; ++i) {
        if (host_bf16_to_f32(got_v[i]) != host_bf16_to_f32(ref_vbf[i])) v_exact = false;
    }

    const auto pq = compute_parity(deq_q, ref_q);
    const auto pk = compute_parity(deq_k, ref_k);
    const bool ok = (pq.cosine >= 0.9998 && pk.cosine >= 0.9998 && v_exact);
    std::printf(
        "  [%s] QKV-INT8 B=%d S=%-5d Hq=%-2d Hkv=%-2d D=%-3d rot=%-3d inter=%d kmean=%d | "
        "Q_deq(cos=%.6f max=%.4f) K_deq(cos=%.6f max=%.4f) V_exact=%d\n",
        ok ? "PASS" : "FAIL", batch, seq, heads_q, heads_kv, head_dim, rotary_dim, interleaved,
        int(use_k_mean), pq.cosine, pq.max_abs, pk.cosine, pk.max_abs, int(v_exact));
    if (!ok) {
        std::exit(1);
    }
}

// ============================================================================
// Test Suite 3: Kernel 2a & 2b (`residual + rmsnorm + adaln` BF16 & FP8)
// ============================================================================

static void test_residual_rmsnorm_adaln(
    int64_t rows,
    int cols,
    int64_t rows_per_gate,
    int64_t rows_per_mod,
    int gate_mode,
    int zero_center,
    bool in_place) {
    const float eps = 1e-6f;
    const int64_t g_rows = rows_per_gate > 0 ? ((rows + rows_per_gate - 1) / rows_per_gate) : 1;
    const int64_t m_rows = rows_per_mod > 0 ? ((rows + rows_per_mod - 1) / rows_per_mod) : 1;

    std::vector<__nv_bfloat16> h_res(rows * cols), h_x(rows * cols);
    std::vector<__nv_bfloat16> h_gate(g_rows * cols), h_w(cols);
    std::vector<__nv_bfloat16> h_shift(m_rows * cols), h_scale(m_rows * cols);
    for (size_t i = 0; i < h_res.size(); ++i) {
        h_res[i] = host_f32_to_bf16(det_rand(i, 11));
        h_x[i] = host_f32_to_bf16(det_rand(i, 22));
    }
    for (size_t i = 0; i < h_gate.size(); ++i) h_gate[i] = host_f32_to_bf16(0.5f * det_rand(i, 33));
    for (int c = 0; c < cols; ++c) h_w[c] = host_f32_to_bf16(0.8f + 0.25f * det_rand(c, 44));
    for (size_t i = 0; i < h_shift.size(); ++i) {
        h_shift[i] = host_f32_to_bf16(0.3f * det_rand(i, 55));
        h_scale[i] = host_f32_to_bf16(0.3f * det_rand(i, 66));
    }

    // Exact FP32 CPU reference
    std::vector<float> ref_upd(rows * cols), ref_out(rows * cols), ref_scales(rows);
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t gr = rows_per_gate > 0 ? (r / rows_per_gate) : 0;
        const int64_t mr = rows_per_mod > 0 ? (r / rows_per_mod) : 0;
        double sum_sq = 0.0;
        for (int c = 0; c < cols; ++c) {
            const float rv = host_bf16_to_f32(h_res[r * cols + c]);
            const float xv = host_bf16_to_f32(h_x[r * cols + c]);
            float gv = host_bf16_to_f32(h_gate[gr * cols + c]);
            if (gate_mode == 1) gv = std::tanh(gv);
            const float u = host_bf16_to_f32(host_f32_to_bf16(std::fma(gv, xv, rv)));
            ref_upd[r * cols + c] = u;
            sum_sq += static_cast<double>(u) * static_cast<double>(u);
        }
        const float inv_rms = static_cast<float>(1.0 / std::sqrt(sum_sq / cols + eps));
        float amax = 0.0f;
        for (int c = 0; c < cols; ++c) {
            const float u = ref_upd[r * cols + c];
            const float w = zero_center ? (1.0f + host_bf16_to_f32(h_w[c])) : host_bf16_to_f32(h_w[c]);
            const float sc = 1.0f + host_bf16_to_f32(h_scale[mr * cols + c]);
            const float sh = host_bf16_to_f32(h_shift[mr * cols + c]);
            const float y = std::fma(u * inv_rms * w, sc, sh);
            ref_out[r * cols + c] = y;
            amax = std::max(amax, std::abs(host_bf16_to_f32(host_f32_to_bf16(y))));
        }
        ref_scales[r] = std::max(amax / 448.0f, 1e-12f);
    }

    DevBuf<__nv_bfloat16> d_res(h_res.size()), d_upd(h_res.size()), d_x(h_x.size());
    DevBuf<__nv_bfloat16> d_gate(h_gate.size()), d_w(cols), d_sh(h_shift.size()), d_sc(h_scale.size());
    DevBuf<__nv_bfloat16> d_out(rows * cols);
    DevBuf<uint8_t> d_fp8(rows * cols);
    DevBuf<float> d_row_scales(rows);

    d_res.upload(h_res);
    d_x.upload(h_x);
    d_gate.upload(h_gate);
    d_w.upload(h_w);
    d_sh.upload(h_shift);
    d_sc.upload(h_scale);

    // 1) BF16 variant
    CUDA_CHECK(strassen_fused_residual_rmsnorm_adaln_bf16(
        in_place ? d_res.ptr : d_upd.ptr, d_out.ptr, d_res.ptr, d_x.ptr, d_gate.ptr, d_w.ptr,
        d_sh.ptr, d_sc.ptr, rows, cols, rows_per_gate, rows_per_mod, gate_mode, zero_center, eps,
        nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    const auto got_upd_bf = in_place ? d_res.download() : d_upd.download();
    const auto got_out_bf = d_out.download();
    std::vector<float> got_upd(got_upd_bf.size()), got_out(got_out_bf.size());
    for (size_t i = 0; i < got_upd.size(); ++i) {
        got_upd[i] = host_bf16_to_f32(got_upd_bf[i]);
        got_out[i] = host_bf16_to_f32(got_out_bf[i]);
    }
    const auto p_upd = compute_parity(got_upd, ref_upd);
    const auto p_out = compute_parity(got_out, ref_out);

    // 2) FP8 variant (reset d_res first if in_place)
    if (in_place) d_res.upload(h_res);
    CUDA_CHECK(strassen_fused_residual_rmsnorm_adaln_fp8(
        in_place ? d_res.ptr : d_upd.ptr, d_fp8.ptr, d_row_scales.ptr, nullptr, d_res.ptr, d_x.ptr,
        d_gate.ptr, d_w.ptr, d_sh.ptr, d_sc.ptr, rows, cols, rows_per_gate, rows_per_mod, gate_mode,
        zero_center, eps, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    const auto got_fp8 = d_fp8.download();
    const auto got_scales = d_row_scales.download();
    std::vector<float> deq_fp8(rows * cols);
    for (int64_t r = 0; r < rows; ++r) {
        const float sc = got_scales[r];
        for (int c = 0; c < cols; ++c) {
            deq_fp8[r * cols + c] = host_fp8_e4m3fn_to_f32(got_fp8[r * cols + c]) * sc;
        }
    }
    const auto p_fp8 = compute_parity(deq_fp8, ref_out);
    const auto p_sc = compute_parity(got_scales, ref_scales);

    const bool ok = (p_upd.max_abs <= 0.02 && p_upd.cosine >= 0.99999 && p_out.cosine >= 0.99995 &&
                     p_fp8.cosine >= 0.9985 && p_sc.max_abs <= 2e-4);
    std::printf(
        "  [%s] Res+RMS+AdaLN rows=%-5lld cols=%-4d gmode=%d zc=%d ip=%d | "
        "upd(max=%.5f) bf16(cos=%.6f max=%.5f) fp8(cos=%.6f sc_max=%.6f)\n",
        ok ? "PASS" : "FAIL", static_cast<long long>(rows), cols, gate_mode, zero_center,
        int(in_place), p_upd.max_abs, p_out.cosine, p_out.max_abs, p_fp8.cosine, p_sc.max_abs);
    if (!ok) {
        std::exit(1);
    }
}

// ============================================================================
// Test Suite 4: CUDA Graph Capture + 100-Iteration Replay
// ============================================================================

static void test_cuda_graph_capture_and_replay() {
    constexpr int batch = 1;
    constexpr int seq = 1025;  // ragged non-multiple of 128!
    constexpr int heads_q = 24;
    constexpr int heads_kv = 8;
    constexpr int head_dim = 128;
    constexpr int cols = 3072;
    constexpr int kReplays = 100;
    const int64_t qkv_stride = static_cast<int64_t>(heads_q + 2 * heads_kv) * head_dim;
    const int num_q_cta = (seq + 127) / 128;
    const int num_k_blk = (seq + 63) / 64;

    std::vector<__nv_bfloat16> h_qkv(seq * qkv_stride);
    std::vector<__nv_bfloat16> h_qw(head_dim), h_kw(head_dim);
    std::vector<__nv_bfloat16> h_res(seq * cols), h_x(seq * cols), h_g(cols), h_w(cols), h_sh(cols),
        h_sc(cols);
    for (size_t i = 0; i < h_qkv.size(); ++i) h_qkv[i] = host_f32_to_bf16(det_rand(i, 901));
    for (int d = 0; d < head_dim; ++d) {
        h_qw[d] = host_f32_to_bf16(1.0f + 0.1f * det_rand(d, 902));
        h_kw[d] = host_f32_to_bf16(1.0f + 0.1f * det_rand(d, 903));
    }
    for (size_t i = 0; i < h_res.size(); ++i) {
        h_res[i] = host_f32_to_bf16(det_rand(i, 904));
        h_x[i] = host_f32_to_bf16(det_rand(i, 905));
    }
    for (int c = 0; c < cols; ++c) {
        h_g[c] = host_f32_to_bf16(0.4f * det_rand(c, 906));
        h_w[c] = host_f32_to_bf16(1.0f + 0.1f * det_rand(c, 907));
        h_sh[c] = host_f32_to_bf16(0.2f * det_rand(c, 908));
        h_sc[c] = host_f32_to_bf16(0.2f * det_rand(c, 909));
    }
    std::vector<float> h_cos, h_sin;
    make_rope_tables(seq, head_dim, h_cos, h_sin);

    DevBuf<__nv_bfloat16> d_qkv(h_qkv.size()), d_qw(head_dim), d_kw(head_dim);
    DevBuf<float> d_cos(h_cos.size()), d_sin(h_sin.size());
    DevBuf<__nv_bfloat16> d_q(seq * heads_q * head_dim), d_k(seq * heads_kv * head_dim),
        d_v(seq * heads_kv * head_dim);
    DevBuf<int8_t> d_qi8(heads_q * num_q_cta * 128 * head_dim),
        d_ki8(heads_kv * num_k_blk * 64 * head_dim);
    DevBuf<float> d_qs(heads_q * num_q_cta * 8), d_ks(heads_kv * num_k_blk);
    DevBuf<__nv_bfloat16> d_res(h_res.size()), d_x(h_x.size()), d_g(cols), d_w(cols), d_sh(cols),
        d_sc(cols);
    DevBuf<__nv_bfloat16> d_upd(h_res.size()), d_out(h_res.size());
    DevBuf<uint8_t> d_fp8(h_res.size());
    DevBuf<float> d_fp8_sc(seq);

    d_qkv.upload(h_qkv);
    d_qw.upload(h_qw);
    d_kw.upload(h_kw);
    d_cos.upload(h_cos);
    d_sin.upload(h_sin);
    d_res.upload(h_res);
    d_x.upload(h_x);
    d_g.upload(h_g);
    d_w.upload(h_w);
    d_sh.upload(h_sh);
    d_sc.upload(h_sc);

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    auto run_all = [&](cudaStream_t st) {
        CUDA_CHECK(strassen_fused_qkv_norm_rope_bf16(
            d_qkv.ptr, d_qw.ptr, d_kw.ptr, d_cos.ptr, d_sin.ptr, d_q.ptr, d_k.ptr, d_v.ptr,
            batch, seq, heads_q, heads_kv, head_dim, head_dim, qkv_stride, 1, 1, 1e-6f, st));
        CUDA_CHECK(strassen_fused_qkv_norm_rope_quant_int8(
            d_qkv.ptr, d_qw.ptr, d_kw.ptr, d_cos.ptr, d_sin.ptr, nullptr, d_qi8.ptr, d_qs.ptr,
            d_ki8.ptr, d_ks.ptr, d_v.ptr, batch, seq, heads_q, heads_kv, head_dim, head_dim,
            qkv_stride, 1, 0, 1e-6f, st));
        CUDA_CHECK(strassen_fused_residual_rmsnorm_adaln_bf16(
            d_upd.ptr, d_out.ptr, d_res.ptr, d_x.ptr, d_g.ptr, d_w.ptr, d_sh.ptr, d_sc.ptr,
            seq, cols, seq, seq, 0, 0, 1e-6f, st));
        CUDA_CHECK(strassen_fused_residual_rmsnorm_adaln_fp8(
            d_upd.ptr, d_fp8.ptr, d_fp8_sc.ptr, nullptr, d_res.ptr, d_x.ptr, d_g.ptr, d_w.ptr,
            d_sh.ptr, d_sc.ptr, seq, cols, seq, seq, 1, 0, 1e-6f, st));
    };

    // Eager reference run
    run_all(stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto eager_q = d_q.download();
    const auto eager_qi8 = d_qi8.download();
    const auto eager_out = d_out.download();
    const auto eager_fp8 = d_fp8.download();

    // Clear outputs before graph replay
    CUDA_CHECK(cudaMemsetAsync(d_q.ptr, 0, d_q.count * sizeof(__nv_bfloat16), stream));
    CUDA_CHECK(cudaMemsetAsync(d_qi8.ptr, 0, d_qi8.count, stream));
    CUDA_CHECK(cudaMemsetAsync(d_out.ptr, 0, d_out.count * sizeof(__nv_bfloat16), stream));
    CUDA_CHECK(cudaMemsetAsync(d_fp8.ptr, 0, d_fp8.count, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    run_all(stream);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
#if CUDART_VERSION >= 12000
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, 0));
#else
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
#endif

    for (int i = 0; i < kReplays; ++i) {
        CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const auto graph_q = d_q.download();
    const auto graph_qi8 = d_qi8.download();
    const auto graph_out = d_out.download();
    const auto graph_fp8 = d_fp8.download();

    const bool exact =
        (std::memcmp(eager_q.data(), graph_q.data(), eager_q.size() * sizeof(__nv_bfloat16)) == 0) &&
        (std::memcmp(eager_qi8.data(), graph_qi8.data(), eager_qi8.size()) == 0) &&
        (std::memcmp(eager_out.data(), graph_out.data(), eager_out.size() * sizeof(__nv_bfloat16)) == 0) &&
        (std::memcmp(eager_fp8.data(), graph_fp8.data(), eager_fp8.size()) == 0);

    CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(stream));

    std::printf(
        "  [%s] CUDA Graph capture + %d-iteration replay (all 4 fused kernels, S=%d): bit-exact=%d\n",
        exact ? "PASS" : "FAIL", kReplays, seq, int(exact));
    if (!exact) {
        std::exit(1);
    }
}

// ============================================================================
// Benchmark Suite: Fused vs Unfused Latency & Effective HBM GB/s
// ============================================================================

template <typename Fn>
static float time_kernel_us(Fn&& fn, int warmup, int iters, cudaStream_t stream) {
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaEvent_t start = nullptr, stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start, stream));
    for (int i = 0; i < iters; ++i) fn();
    CUDA_CHECK(cudaEventRecord(stop, stream));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return (ms * 1000.0f) / static_cast<float>(iters);
}

static void bench_qkv(int seq, int heads_q, int heads_kv, int head_dim) {
    constexpr int kWarmup = 10;
    constexpr int kIters = 50;
    const int64_t qkv_stride = static_cast<int64_t>(heads_q + 2 * heads_kv) * head_dim;
    const int num_q_cta = (seq + 127) / 128;
    const int num_k_blk = (seq + 63) / 64;

    DevBuf<__nv_bfloat16> d_qkv(seq * qkv_stride), d_qw(head_dim), d_kw(head_dim);
    DevBuf<__nv_bfloat16> d_q(seq * heads_q * head_dim), d_k(seq * heads_kv * head_dim),
        d_v(seq * heads_kv * head_dim);
    DevBuf<int8_t> d_qi8(heads_q * num_q_cta * 128 * head_dim),
        d_ki8(heads_kv * num_k_blk * 64 * head_dim);
    DevBuf<float> d_qs(heads_q * num_q_cta * 8), d_ks(heads_kv * num_k_blk);
    DevBuf<float> d_cos(seq * (head_dim / 2)), d_sin(seq * (head_dim / 2));

    CUDA_CHECK(cudaMemset(d_qkv.ptr, 0x3f, d_qkv.count * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_qw.ptr, 0x3f, d_qw.count * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_kw.ptr, 0x3f, d_kw.count * sizeof(__nv_bfloat16)));
    std::vector<float> h_cos, h_sin;
    make_rope_tables(seq, head_dim, h_cos, h_sin);
    d_cos.upload(h_cos);
    d_sin.upload(h_sin);

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    const float fused_us = time_kernel_us(
        [&]() {
            CUDA_CHECK(strassen_fused_qkv_norm_rope_bf16(
                d_qkv.ptr, d_qw.ptr, d_kw.ptr, d_cos.ptr, d_sin.ptr, d_q.ptr, d_k.ptr, d_v.ptr,
                1, seq, heads_q, heads_kv, head_dim, head_dim, qkv_stride, 1, 1, 1e-6f, stream));
        },
        kWarmup, kIters, stream);

    const float fused_int8_us = time_kernel_us(
        [&]() {
            CUDA_CHECK(strassen_fused_qkv_norm_rope_quant_int8(
                d_qkv.ptr, d_qw.ptr, d_kw.ptr, d_cos.ptr, d_sin.ptr, nullptr, d_qi8.ptr, d_qs.ptr,
                d_ki8.ptr, d_ks.ptr, d_v.ptr, 1, seq, heads_q, heads_kv, head_dim, head_dim,
                qkv_stride, 1, 1, 1e-6f, stream));
        },
        kWarmup, kIters, stream);

    const float unfused_us = time_kernel_us(
        [&]() {
            constexpr int kT = 256;
            const int q_w = heads_q * head_dim;
            const int kv_w = heads_kv * head_dim;
            baseline_slice_copy_bf16_kernel<<<(seq * q_w + kT - 1) / kT, kT, 0, stream>>>(
                d_qkv.ptr, d_q.ptr, seq, qkv_stride, 0, q_w);
            baseline_slice_copy_bf16_kernel<<<(seq * kv_w + kT - 1) / kT, kT, 0, stream>>>(
                d_qkv.ptr, d_k.ptr, seq, qkv_stride, q_w, kv_w);
            baseline_slice_copy_bf16_kernel<<<(seq * kv_w + kT - 1) / kT, kT, 0, stream>>>(
                d_qkv.ptr, d_v.ptr, seq, qkv_stride, q_w + kv_w, kv_w);
            baseline_qk_rmsnorm_bf16_kernel<<<(seq * heads_q + 3) / 4, 128, 0, stream>>>(
                d_q.ptr, d_qw.ptr, static_cast<int64_t>(seq) * heads_q, head_dim, 1e-6f);
            baseline_qk_rmsnorm_bf16_kernel<<<(seq * heads_kv + 3) / 4, 128, 0, stream>>>(
                d_k.ptr, d_kw.ptr, static_cast<int64_t>(seq) * heads_kv, head_dim, 1e-6f);
            baseline_rope_bf16_kernel<<<(seq * heads_q * (head_dim / 2) + kT - 1) / kT, kT, 0, stream>>>(
                d_q.ptr, d_cos.ptr, d_sin.ptr, 1, seq, heads_q, head_dim, 1);
            baseline_rope_bf16_kernel<<<(seq * heads_kv * (head_dim / 2) + kT - 1) / kT, kT, 0, stream>>>(
                d_k.ptr, d_cos.ptr, d_sin.ptr, 1, seq, heads_kv, head_dim, 1);
        },
        kWarmup, kIters, stream);

    // Algorithmic minimum traffic: read packed qkv once + write q, k, v once = 2 * qkv_bytes.
    const double algo_bytes = 2.0 * static_cast<double>(seq) * static_cast<double>(qkv_stride) * 2.0;
    const double fused_gbps = (algo_bytes / 1e9) / (fused_us * 1e-6);
    const double unfused_gbps = (algo_bytes / 1e9) / (unfused_us * 1e-6);
    const double int8_bytes =
        static_cast<double>(seq) * static_cast<double>(qkv_stride) * 2.0 +
        static_cast<double>(seq) * static_cast<double>(heads_q + heads_kv) * head_dim * 1.0 +
        static_cast<double>(seq) * static_cast<double>(heads_kv) * head_dim * 2.0;
    const double int8_gbps = (int8_bytes / 1e9) / (fused_int8_us * 1e-6);

    std::printf(
        "  QKV S=%-5d Hq=%-2d Hkv=%-2d D=%-3d | unfused=%7.1f us (%6.1f GB/s) | "
        "fused_bf16=%6.1f us (%6.1f GB/s, %.2fx) | fused_int8=%6.1f us (%6.1f GB/s)\n",
        seq, heads_q, heads_kv, head_dim, unfused_us, unfused_gbps, fused_us, fused_gbps,
        unfused_us / fused_us, fused_int8_us, int8_gbps);

    CUDA_CHECK(cudaStreamDestroy(stream));
}

static void bench_residual_rmsnorm_adaln(int64_t rows, int cols) {
    constexpr int kWarmup = 10;
    constexpr int kIters = 50;
    DevBuf<__nv_bfloat16> d_res(rows * cols), d_upd(rows * cols), d_x(rows * cols),
        d_out(rows * cols);
    DevBuf<__nv_bfloat16> d_g(cols), d_w(cols), d_sh(cols), d_sc(cols);
    DevBuf<uint8_t> d_fp8(rows * cols);
    DevBuf<float> d_row_scales(rows);

    CUDA_CHECK(cudaMemset(d_res.ptr, 0x3f, d_res.count * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_x.ptr, 0x3e, d_x.count * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_g.ptr, 0x3f, d_g.count * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_w.ptr, 0x3f, d_w.count * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_sh.ptr, 0x00, d_sh.count * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_sc.ptr, 0x3d, d_sc.count * sizeof(__nv_bfloat16)));

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    const float fused_bf16_us = time_kernel_us(
        [&]() {
            CUDA_CHECK(strassen_fused_residual_rmsnorm_adaln_bf16(
                d_upd.ptr, d_out.ptr, d_res.ptr, d_x.ptr, d_g.ptr, d_w.ptr, d_sh.ptr, d_sc.ptr,
                rows, cols, rows, rows, 0, 0, 1e-6f, stream));
        },
        kWarmup, kIters, stream);

    const float unfused_bf16_us = time_kernel_us(
        [&]() {
            constexpr int kT = 256;
            const int64_t total = rows * cols;
            baseline_gate_residual_bf16_kernel<<<(total + kT - 1) / kT, kT, 0, stream>>>(
                d_upd.ptr, d_res.ptr, d_x.ptr, d_g.ptr, rows, cols, rows);
            baseline_adaln_rmsnorm_bf16_kernel<<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
                d_out.ptr, d_upd.ptr, d_w.ptr, d_sh.ptr, d_sc.ptr, rows, cols, rows, 1e-6f);
        },
        kWarmup, kIters, stream);

    const float fused_fp8_us = time_kernel_us(
        [&]() {
            CUDA_CHECK(strassen_fused_residual_rmsnorm_adaln_fp8(
                d_upd.ptr, d_fp8.ptr, d_row_scales.ptr, nullptr, d_res.ptr, d_x.ptr, d_g.ptr,
                d_w.ptr, d_sh.ptr, d_sc.ptr, rows, cols, rows, rows, 0, 0, 1e-6f, stream));
        },
        kWarmup, kIters, stream);

    const float unfused_fp8_us = time_kernel_us(
        [&]() {
            constexpr int kT = 256;
            const int64_t total = rows * cols;
            baseline_gate_residual_bf16_kernel<<<(total + kT - 1) / kT, kT, 0, stream>>>(
                d_upd.ptr, d_res.ptr, d_x.ptr, d_g.ptr, rows, cols, rows);
            baseline_adaln_rmsnorm_bf16_kernel<<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
                d_out.ptr, d_upd.ptr, d_w.ptr, d_sh.ptr, d_sc.ptr, rows, cols, rows, 1e-6f);
            baseline_fp8_quant_rowwise_kernel<<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
                d_out.ptr, d_fp8.ptr, d_row_scales.ptr, rows, cols);
        },
        kWarmup, kIters, stream);

    // Minimum algorithmic bytes: BF16 = 4 * rows * cols * 2B (read res+x, write upd+out);
    // FP8 = 3 * rows * cols * 2B + rows * cols * 1B (read res+x, write upd + fp8).
    const double bf16_bytes = 8.0 * static_cast<double>(rows) * static_cast<double>(cols);
    const double fp8_bytes = 7.0 * static_cast<double>(rows) * static_cast<double>(cols);

    std::printf(
        "  Res+RMS+AdaLN rows=%-5lld cols=%-4d | BF16: unfused=%6.1f us vs fused=%6.1f us "
        "(%6.1f GB/s, %.2fx) | FP8: unfused=%6.1f us vs fused=%6.1f us (%6.1f GB/s, %.2fx)\n",
        static_cast<long long>(rows), cols, unfused_bf16_us, fused_bf16_us,
        (bf16_bytes / 1e9) / (fused_bf16_us * 1e-6), unfused_bf16_us / fused_bf16_us,
        unfused_fp8_us, fused_fp8_us, (fp8_bytes / 1e9) / (fused_fp8_us * 1e-6),
        unfused_fp8_us / fused_fp8_us);

    CUDA_CHECK(cudaStreamDestroy(stream));
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== Strassen Custom Fusions 1 & 2 (cr-369 / cr-370) Rule 17 Harness ===\n");
    std::printf("Device: %s (SM %d.%d, %d SMs)\n\n", prop.name, prop.major, prop.minor,
                prop.multiProcessorCount);

    size_t ws_bytes = 12345;
    CUDA_CHECK(strassen_fused_blocks_workspace_bytes(0, 1, 4096, 40, 40, 128, 3072, &ws_bytes));
    if (ws_bytes != 0) {
        std::fprintf(stderr, "Expected workspace_bytes == 0, got %zu\n", ws_bytes);
        return 1;
    }
    std::printf("[PASS] strassen_fused_blocks_workspace_bytes == 0 (register-only)\n\n");

    std::printf("--- Suite 1: Kernel 1a (strassen_fused_qkv_norm_rope_bf16) Parity ---\n");
    for (int s : {1, 17, 63, 64, 1025, 4096}) {
        test_qkv_norm_rope_bf16(1, s, 24, 8, 128, 128, 0, 1, 1);   // GQA Interleaved
        test_qkv_norm_rope_bf16(1, s, 24, 8, 128, 128, 0, 1, 0);   // GQA SplitHalf
        test_qkv_norm_rope_bf16(1, s, 40, 40, 64, 64, 0, 1, 1);    // MHA D=64 Interleaved
        test_qkv_norm_rope_bf16(1, s, 40, 40, 64, 64, 0, 2, 0);    // MHA D=64 ZeroCenter SplitHalf
    }
    // Large S=16384 + D=128 MHA + D=256 + partial RoPE + strided FLUX.2 layout + multi-batch + norm_mode=0
    test_qkv_norm_rope_bf16(1, 16384, 24, 8, 128, 128, 0, 1, 1);
    test_qkv_norm_rope_bf16(1, 16384, 40, 40, 128, 128, 0, 1, 0);
    test_qkv_norm_rope_bf16(2, 63, 24, 8, 128, 64, 0, 1, 0);       // Multi-batch partial SplitHalf D/2
    test_qkv_norm_rope_bf16(1, 63, 16, 16, 128, 96, 0, 1, 0);      // General fallback partial SplitHalf
    test_qkv_norm_rope_bf16(1, 64, 24, 24, 128, 128, 12288, 1, 1); // FLUX.2 strided qkv_mlp
    test_qkv_norm_rope_bf16(1, 63, 8, 8, 256, 256, 0, 1, 0);       // D=256 SplitHalf
    test_qkv_norm_rope_bf16(1, 63, 8, 4, 128, 128, 0, 0, 1);       // norm_mode=0 (no QK-norm)

    std::printf("\n--- Suite 2: Kernel 1b (strassen_fused_qkv_norm_rope_quant_int8) Parity ---\n");
    for (int s : {1, 17, 63, 64, 1025}) {
        test_qkv_norm_rope_quant_int8(1, s, 24, 8, 128, 128, 1, false);
        test_qkv_norm_rope_quant_int8(1, s, 24, 8, 128, 128, 0, true);
        test_qkv_norm_rope_quant_int8(1, s, 40, 40, 64, 64, 1, false);
    }
    test_qkv_norm_rope_quant_int8(2, 63, 8, 4, 128, 64, 0, true);
    test_qkv_norm_rope_quant_int8(1, 63, 8, 4, 256, 256, 0, false);

    std::printf("\n--- Suite 3: Kernel 2a/2b (Residual+RMSNorm+AdaLN BF16 & FP8) Parity ---\n");
    for (int64_t r : {1LL, 17LL, 63LL, 64LL, 1025LL, 4096LL}) {
        test_residual_rmsnorm_adaln(r, 128, r, r, 0, 0, true);     // Tier 1 warp vec (in-place)
        test_residual_rmsnorm_adaln(r, 3072, r, r, 0, 0, true);    // Tier 2 block vec kMaxVec=2
        test_residual_rmsnorm_adaln(r, 3072, r, r, 1, 1, false);   // Tanh gate + zero_center + out-of-place
    }
    test_residual_rmsnorm_adaln(16384, 3072, 16384, 16384, 0, 0, true);
    test_residual_rmsnorm_adaln(1025, 4096, 64, 64, 0, 0, true);   // Per-frame broadcast
    test_residual_rmsnorm_adaln(1025, 6144, 1025, 1025, 0, 0, true); // Tier 2 kMaxVec=4 (FLUX.2-dev)
    test_residual_rmsnorm_adaln(63, 8192, 63, 63, 0, 0, true);     // Tier 2 kMaxVec=4 max
    test_residual_rmsnorm_adaln(63, 1025, 63, 63, 0, 0, true);     // Tier 3 ragged scalar fallback

    std::printf("\n--- Suite 4: CUDA Graph Capture + 100-Iteration Replay ---\n");
    test_cuda_graph_capture_and_replay();

    std::printf("\n--- Suite 5: Real-GPU Benchmarks (Fused vs Unfused) ---\n");
    bench_qkv(4096, 24, 8, 128);
    bench_qkv(4096, 40, 40, 128);
    bench_qkv(16384, 24, 8, 128);
    bench_qkv(16384, 40, 40, 128);
    bench_residual_rmsnorm_adaln(4096, 3072);
    bench_residual_rmsnorm_adaln(4096, 4096);
    bench_residual_rmsnorm_adaln(16384, 3072);
    bench_residual_rmsnorm_adaln(16384, 6144);

    std::printf("\nALL RULE 17 PARITY, CUDA GRAPH, AND BENCHMARK CHECKS PASSED!\n");
    return 0;
}
