// SPDX-License-Identifier: Apache-2.0
// Standalone CUDA C++20 Rule 17 validation & microbenchmark harness for Consumer GeForce
// FP16-Accum FlashAttention-2 (`crates/strassen/csrc/attn/flash_sdpa_fp16acc.cu`).
//
// Compile & run on RTX 5090 (`sm_120`; replace `sm_120` with `sm_86`/`sm_89` as needed):
//   nvcc -std=c++20 -arch=sm_120 -O3 --ptxas-options=-v \
//       crates/strassen/tests/fp16_sdpa_bench.cu \
//       crates/strassen/csrc/attn/flash_sdpa_fp16acc.cu \
//       crates/strassen/csrc/strassen_elementwise.cu \
//       -ldl -o /tmp/fp16_sdpa_bench
//   /tmp/fp16_sdpa_bench [--sidecar /path/to/libstrassen_kernels_sm120.so]
//
// Spill-check across all 5 target SMs (Rule 17b):
//   for sm in sm_86 sm_89 sm_90 sm_100a sm_120a; do
//     nvcc -std=c++20 -arch=$sm -O3 --ptxas-options=-v \
//       -c crates/strassen/csrc/attn/flash_sdpa_fp16acc.cu -o /tmp/fp16_sdpa_$sm.o
//   done

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {

int strassen_flash_sdpa_bf16_fp16acc(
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
    cudaStream_t stream);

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
    cudaStream_t stream);

}  // extern "C"

namespace {

#define CUDA_CHECK(expr)                                                                         \
    do {                                                                                         \
        cudaError_t err__ = (expr);                                                              \
        if (err__ != cudaSuccess) {                                                              \
            std::fprintf(stderr, "CUDA error %d (%s) at %s:%d: %s\n", static_cast<int>(err__),   \
                         cudaGetErrorString(err__), __FILE__, __LINE__, #expr);                  \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    float next_uniform() {
        return static_cast<float>((next_u64() >> 40) * (1.0 / 16777216.0));
    }
    float next_normal() {
        const float u1 = std::max(next_uniform(), 1e-7f);
        const float u2 = next_uniform();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.283185307179586f * u2);
    }
};

// Exact FP32-accum GPU reference SDPA kernel (one warp per query row, exact IEEE fp32 softmax).
__global__ void exact_fp32_sdpa_ref_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    float* __restrict__ out_f32,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int64_t v_seq_stride,
    float scale) {
    const int qi = blockIdx.x;
    const int head = blockIdx.y;
    const int b = blockIdx.z;
    const int lane = threadIdx.x;
    if (qi >= seq_q) return;

    const __nv_bfloat16* q_row =
        q + (static_cast<int64_t>(b) * seq_q + qi) * q_seq_stride + static_cast<int64_t>(head) * head_dim;
    const __nv_bfloat16* k_head =
        k + static_cast<int64_t>(b) * seq_k * k_seq_stride + static_cast<int64_t>(head) * head_dim;
    const __nv_bfloat16* v_head =
        v + static_cast<int64_t>(b) * seq_k * v_seq_stride + static_cast<int64_t>(head) * head_dim;
    float* o_row =
        out_f32 + ((static_cast<int64_t>(b) * seq_q + qi) * heads + head) * head_dim;

    // Each lane owns 4 channels of D=128 (`lane, lane+32, lane+64, lane+96`).
    float qv[4];
    float ov[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        qv[i] = __bfloat162float(q_row[lane + i * 32]);
    }

    float m = -INFINITY;
    float l = 0.0f;
    for (int kj = 0; kj < seq_k; ++kj) {
        const __nv_bfloat16* k_row = k_head + static_cast<int64_t>(kj) * k_seq_stride;
        const __nv_bfloat16* v_row = v_head + static_cast<int64_t>(kj) * v_seq_stride;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dot = fmaf(qv[i], __bfloat162float(k_row[lane + i * 32]), dot);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        const float s = dot * scale;
        const float m_new = fmaxf(m, s);
        const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        const float p = expf(s - m_new);
        l = l * alpha + p;
        m = m_new;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            ov[i] = fmaf(p, __bfloat162float(v_row[lane + i * 32]), ov[i] * alpha);
        }
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        o_row[lane + i * 32] = ov[i] * inv_l;
    }
}

struct ErrorMetrics {
    double max_abs = 0.0;
    double mean_abs = 0.0;
    double rel_l2 = 0.0;
    double cos_sim = 1.0;
    int nan_count = 0;
    int inf_count = 0;
};

ErrorMetrics compare_bf16_vs_f32(
    const std::vector<__nv_bfloat16>& got,
    const std::vector<float>& ref,
    int batch,
    int seq_q,
    int heads,
    int head_dim,
    int64_t o_seq_stride) {
    ErrorMetrics m;
    double sum_abs = 0.0;
    double dot = 0.0;
    double n_got = 0.0;
    double n_ref = 0.0;
    double diff_sq = 0.0;
    size_t count = 0;
    for (int b = 0; b < batch; ++b) {
        for (int q = 0; q < seq_q; ++q) {
            for (int h = 0; h < heads; ++h) {
                const size_t g_base =
                    static_cast<size_t>((static_cast<int64_t>(b) * seq_q + q) * o_seq_stride) +
                    static_cast<size_t>(h) * head_dim;
                const size_t r_base =
                    (static_cast<size_t>(b * seq_q + q) * heads + h) * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    const float gv = __bfloat162float(got[g_base + d]);
                    const float rv = ref[r_base + d];
                    if (std::isnan(gv)) {
                        ++m.nan_count;
                        continue;
                    }
                    if (std::isinf(gv)) {
                        ++m.inf_count;
                        continue;
                    }
                    const double diff = std::abs(static_cast<double>(gv) - static_cast<double>(rv));
                    m.max_abs = std::max(m.max_abs, diff);
                    sum_abs += diff;
                    diff_sq += diff * diff;
                    dot += static_cast<double>(gv) * static_cast<double>(rv);
                    n_got += static_cast<double>(gv) * static_cast<double>(gv);
                    n_ref += static_cast<double>(rv) * static_cast<double>(rv);
                    ++count;
                }
            }
        }
    }
    m.mean_abs = (count > 0) ? (sum_abs / static_cast<double>(count)) : 0.0;
    m.rel_l2 = (n_ref > 0.0) ? std::sqrt(diff_sq / n_ref) : std::sqrt(diff_sq);
    m.cos_sim = (n_got > 0.0 && n_ref > 0.0) ? (dot / (std::sqrt(n_got) * std::sqrt(n_ref)))
                                             : ((n_got == 0.0 && n_ref == 0.0) ? 1.0 : 0.0);
    return m;
}

enum class DistKind {
    RealisticDit,
    ExtremeOutliers,
    TinyScale,
    AllZero,
};

void fill_bf16_tensor(
    std::vector<__nv_bfloat16>& dst,
    int batch,
    int seq,
    int heads,
    int head_dim,
    int64_t seq_stride,
    DistKind dist,
    uint64_t seed) {
    SplitMix64 rng(seed);
    std::fill(dst.begin(), dst.end(), __float2bfloat16_rn(0.0f));
    for (int b = 0; b < batch; ++b) {
        for (int s = 0; s < seq; ++s) {
            for (int h = 0; h < heads; ++h) {
                const size_t base =
                    static_cast<size_t>((static_cast<int64_t>(b) * seq + s) * seq_stride) +
                    static_cast<size_t>(h) * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    float v = 0.0f;
                    switch (dist) {
                        case DistKind::RealisticDit: {
                            // Post-QK-RMSNorm DiT activations: N(0, 1) + occasional 8x channel spikes.
                            v = rng.next_normal();
                            if ((d == 7 || d == 71) && (s % 13 == 0)) {
                                v *= 8.0f;
                            }
                            break;
                        }
                        case DistKind::ExtremeOutliers: {
                            // Extreme stress test: 500x..2000x outliers mixed with unit values.
                            v = rng.next_normal();
                            if (d == 3 && (s % 17 == 0)) {
                                v = (rng.next_uniform() > 0.5f ? 1.0f : -1.0f) *
                                    (500.0f + 1500.0f * rng.next_uniform());
                            }
                            break;
                        }
                        case DistKind::TinyScale: {
                            v = rng.next_normal() * 1e-4f;
                            break;
                        }
                        case DistKind::AllZero: {
                            v = 0.0f;
                            break;
                        }
                    }
                    dst[base + d] = __float2bfloat16_rn(v);
                }
            }
        }
    }
}

bool run_parity_case(
    const char* name,
    int batch,
    int heads,
    int seq_q,
    int seq_k,
    int64_t extra_stride,
    int ptr_offset_elems,
    DistKind dist,
    double min_cos_sim) {
    constexpr int D = 128;
    const int64_t q_stride = static_cast<int64_t>(heads) * D + extra_stride;
    const int64_t k_stride = static_cast<int64_t>(heads) * D + extra_stride;
    const int64_t v_stride = static_cast<int64_t>(heads) * D + extra_stride;
    const int64_t o_stride = static_cast<int64_t>(heads) * D + extra_stride;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    const size_t q_elems = static_cast<size_t>(batch) * seq_q * q_stride;
    const size_t k_elems = static_cast<size_t>(batch) * seq_k * k_stride;
    const size_t v_elems = static_cast<size_t>(batch) * seq_k * v_stride;
    const size_t o_elems = static_cast<size_t>(batch) * seq_q * o_stride;
    const size_t ref_elems = static_cast<size_t>(batch) * seq_q * heads * D;

    std::vector<__nv_bfloat16> h_q(q_elems);
    std::vector<__nv_bfloat16> h_k(k_elems);
    std::vector<__nv_bfloat16> h_v(v_elems);
    std::vector<__nv_bfloat16> h_o(o_elems);
    std::vector<float> h_ref(ref_elems);

    fill_bf16_tensor(h_q, batch, seq_q, heads, D, q_stride, dist, 0x1001ULL + seq_q);
    fill_bf16_tensor(h_k, batch, seq_k, heads, D, k_stride, dist, 0x2002ULL + seq_k);
    fill_bf16_tensor(h_v, batch, seq_k, heads, D, v_stride, dist, 0x3003ULL + seq_q * 31 + seq_k);

    __nv_bfloat16* d_q_raw = nullptr;
    __nv_bfloat16* d_k_raw = nullptr;
    __nv_bfloat16* d_v_raw = nullptr;
    __nv_bfloat16* d_o_raw = nullptr;
    float* d_ref = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q_raw, (q_elems + ptr_offset_elems) * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_k_raw, (k_elems + ptr_offset_elems) * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_v_raw, (v_elems + ptr_offset_elems) * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_o_raw, (o_elems + ptr_offset_elems) * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_ref, ref_elems * sizeof(float)));

    __nv_bfloat16* d_q = d_q_raw + ptr_offset_elems;
    __nv_bfloat16* d_k = d_k_raw + ptr_offset_elems;
    __nv_bfloat16* d_v = d_v_raw + ptr_offset_elems;
    __nv_bfloat16* d_o = d_o_raw + ptr_offset_elems;

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), k_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), v_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_o, 0, o_elems * sizeof(__nv_bfloat16)));

    const int rc = strassen_flash_sdpa_bf16_fp16acc(
        d_q, d_k, d_v, d_o,
        batch, heads, seq_q, seq_k, D,
        q_stride, k_stride, v_stride, o_stride,
        scale, nullptr);
    if (rc != 0) {
        std::fprintf(stderr, "[FAIL] %s: kernel returned rc=%d\n", name, rc);
        std::exit(1);
    }

    const dim3 ref_grid(static_cast<unsigned>(seq_q), static_cast<unsigned>(heads), static_cast<unsigned>(batch));
    exact_fp32_sdpa_ref_kernel<<<ref_grid, 32>>>(
        d_q, d_k, d_v, d_ref,
        heads, seq_q, seq_k, D,
        q_stride, k_stride, v_stride, scale);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_o.data(), d_o, o_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref, ref_elems * sizeof(float), cudaMemcpyDeviceToHost));

    const ErrorMetrics m = compare_bf16_vs_f32(h_o, h_ref, batch, seq_q, heads, D, o_stride);
    const bool pass = (m.nan_count == 0) && (m.inf_count == 0) && (m.cos_sim >= min_cos_sim);
    std::printf(
        "[%s] %-30s B=%d H=%2d Sq=%5d Sk=%5d | cos=%.6f rel_l2=%.5f max_abs=%.5f mean_abs=%.5f nan=%d inf=%d\n",
        pass ? "PASS" : "FAIL",
        name,
        batch,
        heads,
        seq_q,
        seq_k,
        m.cos_sim,
        m.rel_l2,
        m.max_abs,
        m.mean_abs,
        m.nan_count,
        m.inf_count);

    CUDA_CHECK(cudaFree(d_q_raw));
    CUDA_CHECK(cudaFree(d_k_raw));
    CUDA_CHECK(cudaFree(d_v_raw));
    CUDA_CHECK(cudaFree(d_o_raw));
    CUDA_CHECK(cudaFree(d_ref));
    return pass;
}

bool run_cuda_graph_test() {
    constexpr int B = 1, H = 8, S = 1025, D = 128;
    const int64_t stride = H * D;
    const size_t elems = static_cast<size_t>(B) * S * stride;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    std::vector<__nv_bfloat16> h_q(elems), h_k(elems), h_v(elems), h_eager(elems), h_graph(elems);
    fill_bf16_tensor(h_q, B, S, H, D, stride, DistKind::RealisticDit, 0x9001ULL);
    fill_bf16_tensor(h_k, B, S, H, D, stride, DistKind::RealisticDit, 0x9002ULL);
    fill_bf16_tensor(h_v, B, S, H, D, stride, DistKind::RealisticDit, 0x9003ULL);

    __nv_bfloat16 *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_o = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, elems * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_k, elems * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_v, elems * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_o, elems * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    CUDA_CHECK(cudaMemsetAsync(d_o, 0, elems * sizeof(__nv_bfloat16), stream));
    if (strassen_flash_sdpa_bf16_fp16acc(d_q, d_k, d_v, d_o, B, H, S, S, D, stride, stride, stride, stride, scale, stream) != 0) {
        std::fprintf(stderr, "[FAIL] CUDA Graph eager launch failed\n");
        return false;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(h_eager.data(), d_o, elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    if (strassen_flash_sdpa_bf16_fp16acc(d_q, d_k, d_v, d_o, B, H, S, S, D, stride, stride, stride, stride, scale, stream) != 0) {
        std::fprintf(stderr, "[FAIL] CUDA Graph captured launch failed\n");
        return false;
    }
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    CUDA_CHECK(cudaMemsetAsync(d_o, 0, elems * sizeof(__nv_bfloat16), stream));
    for (int i = 0; i < 100; ++i) {
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(h_graph.data(), d_o, elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    const bool exact = (std::memcmp(h_eager.data(), h_graph.data(), elems * sizeof(__nv_bfloat16)) == 0);
    std::printf("[%s] CUDA Graph capture + 100x replay (B=%d H=%d S=%d D=%d): bit-exact=%s\n",
                exact ? "PASS" : "FAIL", B, H, S, D, exact ? "YES" : "NO");

    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_o));
    return exact;
}

using FnCudnnSdpaAvail = int (*)();
using FnCudnnSdpaPrepare = int (*)(int, int, int, int, int, int64_t, int64_t, int64_t, int64_t);
using FnCudnnSdpaBf16 = int (*)(
    const void*, const void*, const void*, void*,
    int, int, int, int, int,
    int64_t, int64_t, int64_t, int64_t,
    float, cudaStream_t);

void run_benchmark(
    int batch,
    int heads,
    int seq,
    FnCudnnSdpaPrepare fn_cudnn_prep,
    FnCudnnSdpaBf16 fn_cudnn_sdpa) {
    constexpr int D = 128;
    const int64_t stride = static_cast<int64_t>(heads) * D;
    const size_t elems = static_cast<size_t>(batch) * seq * stride;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const double total_flops =
        4.0 * static_cast<double>(batch) * heads * seq * seq * D;

    std::vector<__nv_bfloat16> h_q(elems), h_k(elems), h_v(elems);
    fill_bf16_tensor(h_q, batch, seq, heads, D, stride, DistKind::RealisticDit, 0x5001ULL + seq);
    fill_bf16_tensor(h_k, batch, seq, heads, D, stride, DistKind::RealisticDit, 0x5002ULL + seq);
    fill_bf16_tensor(h_v, batch, seq, heads, D, stride, DistKind::RealisticDit, 0x5003ULL + seq);

    __nv_bfloat16 *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_o = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, elems * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_k, elems * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_v, elems * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_o, elems * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    cudaStream_t stream = nullptr;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    const int warmup = 5;
    const int iters = (seq >= 16384) ? 20 : 50;

    auto bench_fn = [&](auto&& launch) -> float {
        for (int i = 0; i < warmup; ++i) launch();
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaEventRecord(ev0, stream));
        for (int i = 0; i < iters; ++i) launch();
        CUDA_CHECK(cudaEventRecord(ev1, stream));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        return ms / static_cast<float>(iters);
    };

    const float ms_fp16 = bench_fn([&]() {
        strassen_flash_sdpa_bf16_fp16acc(
            d_q, d_k, d_v, d_o, batch, heads, seq, seq, D,
            stride, stride, stride, stride, scale, stream);
    });
    const float ms_fa2 = bench_fn([&]() {
        strassen_flash_sdpa_bf16(
            d_q, d_k, d_v, d_o, batch, heads, seq, seq, D,
            stride, stride, stride, stride, scale, stream);
    });

    const double tf_fp16 = total_flops / (static_cast<double>(ms_fp16) * 1e9);
    const double tf_fa2 = total_flops / (static_cast<double>(ms_fa2) * 1e9);
    std::printf(
        "[BENCH] (B=%d, H=%2d, S=%5d, D=128) | fp16acc: %6.3f ms (%6.1f TFLOP/s) | "
        "fa2_bf16: %6.3f ms (%6.1f TFLOP/s) [%.2fx vs fa2]",
        batch, heads, seq, ms_fp16, tf_fp16, ms_fa2, tf_fa2, ms_fa2 / ms_fp16);

    if (fn_cudnn_prep != nullptr && fn_cudnn_sdpa != nullptr) {
        const int prep_rc = fn_cudnn_prep(batch, heads, seq, seq, D, stride, stride, stride, stride);
        if (prep_rc == 0) {
            const float ms_cudnn = bench_fn([&]() {
                fn_cudnn_sdpa(
                    d_q, d_k, d_v, d_o, batch, heads, seq, seq, D,
                    stride, stride, stride, stride, scale, stream);
            });
            const double tf_cudnn = total_flops / (static_cast<double>(ms_cudnn) * 1e9);
            std::printf(" | cudnn9: %6.3f ms (%6.1f TFLOP/s) [%.2fx vs cudnn9]",
                        ms_cudnn, tf_cudnn, ms_cudnn / ms_fp16);
        }
    }
    std::printf("\n");

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_o));
}

}  // namespace

int main(int argc, char** argv) {
    const char* sidecar_path = nullptr;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--sidecar") == 0) {
            sidecar_path = argv[i + 1];
        }
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (sm_%d%d, %d SMs)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    std::printf("\n=== 1. Numerical Parity vs Exact FP32 Reference (D=128) ===\n");
    bool ok = true;
    const int seqs[] = {1, 17, 63, 64, 256, 1025, 4096, 16384};
    for (int s : seqs) {
        const int heads = (s >= 4096) ? 2 : 4;
        char label[64];
        std::snprintf(label, sizeof(label), "DiT_S=%d", s);
        ok &= run_parity_case(label, 1, heads, s, s, 0, 0, DistKind::RealisticDit, 0.9995);
    }
    ok &= run_parity_case("CrossAttn_73x211", 2, 4, 73, 211, 0, 0, DistKind::RealisticDit, 0.9995);
    ok &= run_parity_case("CrossAttn_211x73", 2, 4, 211, 73, 0, 0, DistKind::RealisticDit, 0.9995);
    ok &= run_parity_case("UnalignedStride+Ptr", 1, 4, 131, 197, 2, 1, DistKind::RealisticDit, 0.9995);
    ok &= run_parity_case("ExtremeOutliers_2000", 1, 4, 257, 257, 0, 0, DistKind::ExtremeOutliers, 0.9995);
    ok &= run_parity_case("TinyScale_1e-4", 1, 4, 129, 129, 0, 0, DistKind::TinyScale, 0.9995);
    ok &= run_parity_case("AllZero", 1, 2, 65, 65, 0, 0, DistKind::AllZero, 0.9999);

    std::printf("\n=== 2. CUDA Graph Capture + 100x Replay ===\n");
    ok &= run_cuda_graph_test();

    std::printf("\n=== 3. Head-to-Head TFLOP/s Benchmark ===\n");
    void* sidecar_dl = nullptr;
    FnCudnnSdpaPrepare fn_cudnn_prep = nullptr;
    FnCudnnSdpaBf16 fn_cudnn_sdpa = nullptr;
    if (sidecar_path != nullptr) {
        sidecar_dl = dlopen(sidecar_path, RTLD_NOW);
        if (sidecar_dl != nullptr) {
            auto fn_avail = reinterpret_cast<FnCudnnSdpaAvail>(
                dlsym(sidecar_dl, "strassen_cudnn_sdpa_available"));
            if (fn_avail != nullptr && fn_avail() != 0) {
                fn_cudnn_prep = reinterpret_cast<FnCudnnSdpaPrepare>(
                    dlsym(sidecar_dl, "strassen_cudnn_sdpa_prepare"));
                fn_cudnn_sdpa = reinterpret_cast<FnCudnnSdpaBf16>(
                    dlsym(sidecar_dl, "strassen_cudnn_sdpa_bf16"));
            }
        } else {
            std::fprintf(stderr, "[WARN] dlopen(%s) failed: %s\n", sidecar_path, dlerror());
        }
    }

    run_benchmark(1, 24, 4096, fn_cudnn_prep, fn_cudnn_sdpa);
    run_benchmark(1, 24, 8192, fn_cudnn_prep, fn_cudnn_sdpa);
    run_benchmark(1, 24, 16384, fn_cudnn_prep, fn_cudnn_sdpa);  // Exact MOSS 2K shape!

    if (sidecar_dl != nullptr) {
        dlclose(sidecar_dl);
    }

    if (!ok) {
        std::fprintf(stderr, "\nOVERALL RESULT: FAILED\n");
        return 1;
    }
    std::printf("\nOVERALL RESULT: ALL CHECKS PASSED\n");
    return 0;
}
