// SPDX-License-Identifier: Apache-2.0
// Standalone Rule 17 validation & real-GPU microbenchmark harness for `strassen_nvfp4.cu` (`cr-372`).
//
// Validates:
//   (a) Exact W4A4 & FP32 numerical parity across normal + ragged shapes (M=1,17,64,1024,4096,
//       N=3072,12288, K=3072,12288, plus odd/non-64-aligned K tails, BF16 & FP16, with & without bias).
//   (b) Register count & local-memory spill inspection via `nvcc --ptxas-options=-v`.
//   (c) CUDA Graph capture & replay bit-exact verification (zero raw allocations inside kernel).
//   (d) Head-to-head real-GPU TFLOP/s benchmark: SM120a hardware FP4 Tensor Cores (`STRASSEN_NVFP4_HW=1`)
//       vs software E2M1 LUT + BF16/FP16 MMA fallback (`STRASSEN_NVFP4_HW=0`).
//
// Build & run on RTX 5090 / SM120a (from repo root):
//   nvcc -std=c++20 -O3 -gencode=arch=compute_120a,code=sm_120a --ptxas-options=-v \
//       crates/strassen/tests/nvfp4_bench.cu crates/strassen/csrc/strassen_nvfp4.cu \
//       -o /tmp/nvfp4_bench && /tmp/nvfp4_bench
//   compute-sanitizer --tool memcheck --error-exitcode 1 /tmp/nvfp4_bench --quick
//   compute-sanitizer --tool racecheck --error-exitcode 1 /tmp/nvfp4_bench --quick

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
int strassen_nvfp4_set_hw_mode(int mode);
int strassen_nvfp4_hw_available();
int strassen_nvfp4_gemm(
    const void* x,
    bool x_half,
    const uint8_t* w,
    const uint8_t* w_scale,
    const float* w_scale_2,
    const void* bias,
    void* out,
    bool out_half,
    int m,
    int n,
    int k,
    cudaStream_t stream);
}

namespace {

void check_cuda(cudaError_t err, const char* expr, int line) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at line %d (%s): %s\n",
                     line, expr, cudaGetErrorString(err));
        std::exit(1);
    }
}

#define CHECK_CUDA(expr) check_cuda((expr), #expr, __LINE__)
#define CHECK_NVFP4(expr) check_cuda(static_cast<cudaError_t>(expr), #expr, __LINE__)

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;

    explicit DevBuf(size_t n) : count(n) {
        if (n > 0) {
            CHECK_CUDA(cudaMalloc(&ptr, n * sizeof(T)));
        }
    }
    ~DevBuf() {
        if (ptr != nullptr) {
            cudaFree(ptr);
        }
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    void copy_from_host(const std::vector<T>& h) {
        if (!h.empty()) {
            CHECK_CUDA(cudaMemcpy(ptr, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
        }
    }
    void copy_to_host(std::vector<T>& h) const {
        if (!h.empty()) {
            CHECK_CUDA(cudaMemcpy(h.data(), ptr, h.size() * sizeof(T), cudaMemcpyDeviceToHost));
        }
    }
};

// Deterministic xorshift64* PRNG for reproducible tests.
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ull) {}
    uint64_t next_u64() {
        uint64_t x = state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        state = x;
        return x * 0x2545F4914F6CDD1Dull;
    }
    float uniform(float lo, float hi) {
        const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + u * (hi - lo));
    }
    float gaussian_approx() {
        // Irwin-Hall sum of 6 uniforms centered around 0, std ~ 0.707.
        float s = 0.0f;
        for (int i = 0; i < 6; ++i) {
            s += uniform(-1.0f, 1.0f);
        }
        return s * 0.5f;
    }
};

float host_decode_e2m1(uint32_t nibble) {
    static constexpr float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return kLut[nibble & 0xFu];
}

uint32_t host_encode_e2m1(float q) {
    const float a = std::fabs(q);
    const uint32_t c = static_cast<uint32_t>(a > 0.25f) + static_cast<uint32_t>(a >= 0.75f) +
                       static_cast<uint32_t>(a > 1.25f) + static_cast<uint32_t>(a >= 1.75f) +
                       static_cast<uint32_t>(a > 2.5f) + static_cast<uint32_t>(a >= 3.5f) +
                       static_cast<uint32_t>(a > 5.0f);
    return (q < 0.0f) ? (c | 8u) : c;
}

float host_decode_ue4m3(uint8_t b) {
    const uint32_t e = (static_cast<uint32_t>(b) >> 3u) & 0xFu;
    const uint32_t m = static_cast<uint32_t>(b) & 0x7u;
    if (e == 15u && m == 7u) {
        return 0.0f;
    }
    float v;
    if (e == 0u) {
        v = static_cast<float>(m) * (1.0f / 512.0f);
    } else {
        v = static_cast<float>(8u + m) * std::ldexp(1.0f, static_cast<int>(e) - 10);
    }
    return (b & 0x80u) ? -v : v;
}

// Exact IEEE round-to-nearest-even encoding to non-negative finite E4M3 (0x00..0x7E).
uint8_t host_encode_ue4m3_rn(float x) {
    if (!(x > 0.0f)) {
        return 0u;
    }
    if (x >= 448.0f) {
        return 0x7Eu;
    }
    uint8_t best = 0u;
    float best_err = std::fabs(x);
    for (int code = 1; code <= 0x7E; ++code) {
        const float val = host_decode_ue4m3(static_cast<uint8_t>(code));
        const float err = std::fabs(x - val);
        if (err < best_err || (err == best_err && (code & 1) == 0)) {
            best_err = err;
            best = static_cast<uint8_t>(code);
        }
    }
    return best;
}

template <bool IsHalf>
uint16_t host_f32_to_raw16(float v) {
    if constexpr (IsHalf) {
        __half h = __float2half_rn(v);
        uint16_t raw;
        std::memcpy(&raw, &h, sizeof(raw));
        return raw;
    } else {
        __nv_bfloat16 b = __float2bfloat16_rn(v);
        uint16_t raw;
        std::memcpy(&raw, &b, sizeof(raw));
        return raw;
    }
}

template <bool IsHalf>
float host_raw16_to_f32(uint16_t raw) {
    if constexpr (IsHalf) {
        __half h;
        std::memcpy(&h, &raw, sizeof(h));
        return __half2float(h);
    } else {
        __nv_bfloat16 b;
        std::memcpy(&b, &raw, sizeof(b));
        return __bfloat162float(b);
    }
}

struct Metrics {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
    double cos_sim = 1.0;
};

Metrics compute_metrics(const std::vector<float>& got, const std::vector<float>& ref) {
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    double got_sq = 0.0;
    double dot = 0.0;
    double max_abs = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double g = static_cast<double>(got[i]);
        const double r = static_cast<double>(ref[i]);
        const double d = std::fabs(g - r);
        if (d > max_abs) {
            max_abs = d;
        }
        diff_sq += (g - r) * (g - r);
        ref_sq += r * r;
        got_sq += g * g;
        dot += g * r;
    }
    Metrics m;
    m.max_abs = max_abs;
    m.rel_l2 = (ref_sq > 0.0) ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq);
    m.cos_sim = (ref_sq > 0.0 && got_sq > 0.0) ? (dot / std::sqrt(ref_sq * got_sq)) : 1.0;
    return m;
}

// Build synthetic NVFP4 weights (w [N, K/2], w_scale [N, K/16], w_scale_2 [1]).
void make_nvfp4_weights(
    int n,
    int k,
    uint64_t seed,
    std::vector<uint8_t>& w,
    std::vector<uint8_t>& w_scale,
    float& w_scale_2) {
    Rng rng(seed);
    const int num_blocks = k / 16;
    w.resize(static_cast<size_t>(n) * (k / 2));
    w_scale.resize(static_cast<size_t>(n) * num_blocks);
    w_scale_2 = 0.125f;

    for (int row = 0; row < n; ++row) {
        for (int blk = 0; blk < num_blocks; ++blk) {
            float vals[16];
            float amax = 0.0f;
            for (int i = 0; i < 16; ++i) {
                vals[i] = rng.gaussian_approx();
                amax = std::max(amax, std::fabs(vals[i]));
            }
            const float s_raw = std::clamp(amax / (6.0f * w_scale_2), 0.001953125f, 448.0f);
            const uint8_t s8 = host_encode_ue4m3_rn(s_raw);
            w_scale[static_cast<size_t>(row) * num_blocks + blk] = s8;
            const float eff_s = host_decode_ue4m3(s8) * w_scale_2;
            uint8_t* dst = &w[static_cast<size_t>(row) * (k / 2) + blk * 8];
            for (int i = 0; i < 8; ++i) {
                const uint32_t q0 = host_encode_e2m1(vals[2 * i] / eff_s);
                const uint32_t q1 = host_encode_e2m1(vals[2 * i + 1] / eff_s);
                dst[i] = static_cast<uint8_t>((q0 & 0xFu) | ((q1 & 0xFu) << 4u));
            }
        }
    }
}

template <bool XHalf, bool OutHalf>
void run_parity_case(
    const char* label,
    int m,
    int n,
    int k,
    bool with_bias,
    bool exact_e2m1_x,
    uint64_t seed) {
    Rng rng(seed);
    std::vector<uint16_t> h_x(static_cast<size_t>(m) * k);
    std::vector<float> h_x_f32(static_cast<size_t>(m) * k);
    for (int r = 0; r < m; ++r) {
        for (int c = 0; c < k; ++c) {
            float v;
            if (exact_e2m1_x) {
                // Values exact in E2M1 * 1.0 so dynamic NVFP4 quantization has ZERO error.
                const uint32_t nib = static_cast<uint32_t>(rng.next_u64() & 0xFu);
                v = host_decode_e2m1(nib);
            } else {
                v = rng.gaussian_approx();
            }
            const uint16_t raw = host_f32_to_raw16<XHalf>(v);
            h_x[static_cast<size_t>(r) * k + c] = raw;
            h_x_f32[static_cast<size_t>(r) * k + c] = host_raw16_to_f32<XHalf>(raw);
        }
    }

    std::vector<uint8_t> h_w;
    std::vector<uint8_t> h_ws;
    float h_ws2_val = 1.0f;
    make_nvfp4_weights(n, k, seed ^ 0xA5A5A5A5ull, h_w, h_ws, h_ws2_val);
    std::vector<float> h_ws2 = {h_ws2_val};

    std::vector<uint16_t> h_bias;
    std::vector<float> h_bias_f32(n, 0.0f);
    if (with_bias) {
        h_bias.resize(n);
        for (int c = 0; c < n; ++c) {
            const uint16_t raw = host_f32_to_raw16<OutHalf>(rng.uniform(-1.0f, 1.0f));
            h_bias[c] = raw;
            h_bias_f32[c] = host_raw16_to_f32<OutHalf>(raw);
        }
    }

    DevBuf<uint16_t> d_x(h_x.size());
    DevBuf<uint8_t> d_w(h_w.size());
    DevBuf<uint8_t> d_ws(h_ws.size());
    DevBuf<float> d_ws2(1);
    DevBuf<uint16_t> d_bias(with_bias ? static_cast<size_t>(n) : 0);
    DevBuf<uint16_t> d_out_hw(static_cast<size_t>(m) * n);
    DevBuf<uint16_t> d_out_sw(static_cast<size_t>(m) * n);

    d_x.copy_from_host(h_x);
    d_w.copy_from_host(h_w);
    d_ws.copy_from_host(h_ws);
    d_ws2.copy_from_host(h_ws2);
    if (with_bias) {
        d_bias.copy_from_host(h_bias);
    }

    // Run HW path (`STRASSEN_NVFP4_HW=1`) and SW LUT fallback (`STRASSEN_NVFP4_HW=0`).
    CHECK_NVFP4(strassen_nvfp4_set_hw_mode(1));
    CHECK_NVFP4(strassen_nvfp4_gemm(
        d_x.ptr, XHalf, d_w.ptr, d_ws.ptr, d_ws2.ptr,
        with_bias ? d_bias.ptr : nullptr, d_out_hw.ptr, OutHalf, m, n, k, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_NVFP4(strassen_nvfp4_set_hw_mode(0));
    CHECK_NVFP4(strassen_nvfp4_gemm(
        d_x.ptr, XHalf, d_w.ptr, d_ws.ptr, d_ws2.ptr,
        with_bias ? d_bias.ptr : nullptr, d_out_sw.ptr, OutHalf, m, n, k, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint16_t> h_out_hw(static_cast<size_t>(m) * n);
    std::vector<uint16_t> h_out_sw(static_cast<size_t>(m) * n);
    d_out_hw.copy_to_host(h_out_hw);
    d_out_sw.copy_to_host(h_out_sw);

    // Choose sample rows/cols for CPU reference (full matrix for small shapes, strided coverage
    // including first, middle, and tail rows/cols for huge matrices so CPU ref stays < 0.5s).
    std::vector<int> check_rows;
    std::vector<int> check_cols;
    if (static_cast<int64_t>(m) * n * k <= 64ll * 1024ll * 1024ll) {
        for (int r = 0; r < m; ++r) check_rows.push_back(r);
        for (int c = 0; c < n; ++c) check_cols.push_back(c);
    } else {
        const int r_step = std::max(1, m / 16);
        const int c_step = std::max(1, n / 64);
        for (int r = 0; r < m; r += r_step) check_rows.push_back(r);
        if (check_rows.back() != m - 1) check_rows.push_back(m - 1);
        for (int c = 0; c < n; c += c_step) check_cols.push_back(c);
        if (check_cols.back() != n - 1) check_cols.push_back(n - 1);
    }

    const int num_blocks = k / 16;
    // Quantize sampled rows of X identically to `commit_hw_raw_tile` for exact W4A4 reference.
    std::vector<std::vector<float>> x_q_deq(check_rows.size(), std::vector<float>(k, 0.0f));
    for (size_t ri = 0; ri < check_rows.size(); ++ri) {
        const int r = check_rows[ri];
        for (int blk = 0; blk < num_blocks; ++blk) {
            float amax = 0.0f;
            for (int i = 0; i < 16; ++i) {
                amax = std::max(amax, std::fabs(h_x_f32[static_cast<size_t>(r) * k + blk * 16 + i]));
            }
            if (amax > 0.0f) {
                const float s = std::clamp(amax * (1.0f / 6.0f), 0.001953125f, 448.0f);
                const uint8_t s8 = host_encode_ue4m3_rn(s);
                const float s_q = host_decode_ue4m3(s8);
                const float inv_s = 1.0f / s_q;
                for (int i = 0; i < 16; ++i) {
                    const float qv = h_x_f32[static_cast<size_t>(r) * k + blk * 16 + i] * inv_s;
                    x_q_deq[ri][blk * 16 + i] = host_decode_e2m1(host_encode_e2m1(qv)) * s_q;
                }
            }
        }
    }

    // Dequantize sampled rows of W once.
    std::vector<std::vector<float>> w_deq(check_cols.size(), std::vector<float>(k, 0.0f));
    for (size_t ci = 0; ci < check_cols.size(); ++ci) {
        const int col = check_cols[ci];
        for (int blk = 0; blk < num_blocks; ++blk) {
            const float eff_s =
                host_decode_ue4m3(h_ws[static_cast<size_t>(col) * num_blocks + blk]) * h_ws2_val;
            const uint8_t* wb = &h_w[static_cast<size_t>(col) * (k / 2) + blk * 8];
            for (int i = 0; i < 8; ++i) {
                w_deq[ci][blk * 16 + 2 * i] = host_decode_e2m1(wb[i] & 0xFu) * eff_s;
                w_deq[ci][blk * 16 + 2 * i + 1] = host_decode_e2m1(wb[i] >> 4u) * eff_s;
            }
        }
    }

    std::vector<float> got_hw;
    std::vector<float> got_sw;
    std::vector<float> ref_w4a4;
    std::vector<float> ref_fp32;
    got_hw.reserve(check_rows.size() * check_cols.size());
    got_sw.reserve(check_rows.size() * check_cols.size());
    ref_w4a4.reserve(check_rows.size() * check_cols.size());
    ref_fp32.reserve(check_rows.size() * check_cols.size());

    for (size_t ri = 0; ri < check_rows.size(); ++ri) {
        const int r = check_rows[ri];
        for (size_t ci = 0; ci < check_cols.size(); ++ci) {
            const int c = check_cols[ci];
            double acc_fp32 = 0.0;
            double acc_w4a4 = 0.0;
            for (int kk = 0; kk < k; ++kk) {
                acc_fp32 += static_cast<double>(h_x_f32[static_cast<size_t>(r) * k + kk]) *
                            static_cast<double>(w_deq[ci][kk]);
                acc_w4a4 += static_cast<double>(x_q_deq[ri][kk]) *
                            static_cast<double>(w_deq[ci][kk]);
            }
            const float b = h_bias_f32[c];
            ref_fp32.push_back(static_cast<float>(acc_fp32) + b);
            ref_w4a4.push_back(static_cast<float>(acc_w4a4) + b);
            got_hw.push_back(host_raw16_to_f32<OutHalf>(h_out_hw[static_cast<size_t>(r) * n + c]));
            got_sw.push_back(host_raw16_to_f32<OutHalf>(h_out_sw[static_cast<size_t>(r) * n + c]));
        }
    }

    const bool uses_w4a4_hw = (m > 8) && (strassen_nvfp4_hw_available() != 0);
    const Metrics sw_vs_fp32 = compute_metrics(got_sw, ref_fp32);
    const Metrics hw_vs_ref = compute_metrics(got_hw, uses_w4a4_hw ? ref_w4a4 : ref_fp32);
    const Metrics hw_vs_fp32 = compute_metrics(got_hw, ref_fp32);

    std::printf(
        "  [PARITY] %-26s (%4d x %5d x %5d, %s->%s, bias=%d) | "
        "SW/FP32 rel=%.4e cos=%.6f | HW/W4A4 rel=%.4e cos=%.6f | HW/FP32 cos=%.6f\n",
        label, m, n, k, XHalf ? "FP16" : "BF16", OutHalf ? "FP16" : "BF16",
        with_bias ? 1 : 0,
        sw_vs_fp32.rel_l2, sw_vs_fp32.cos_sim,
        hw_vs_ref.rel_l2, hw_vs_ref.cos_sim,
        hw_vs_fp32.cos_sim);

    const double sw_tol = (OutHalf ? 5e-3 : 1.5e-2);
    const double hw_w4a4_tol = (OutHalf ? 5e-3 : 1.5e-2);
    const double hw_fp32_cos_min = exact_e2m1_x ? 0.9995 : 0.975;

    if (sw_vs_fp32.rel_l2 > sw_tol || sw_vs_fp32.cos_sim < 0.9995) {
        std::fprintf(stderr, "FAIL: SW parity failed for %s (rel_l2=%.4e, cos=%.6f)\n",
                     label, sw_vs_fp32.rel_l2, sw_vs_fp32.cos_sim);
        std::exit(1);
    }
    if (hw_vs_ref.rel_l2 > hw_w4a4_tol || hw_vs_ref.cos_sim < 0.9995) {
        std::fprintf(stderr, "FAIL: HW vs exact W4A4 ref failed for %s (rel_l2=%.4e, cos=%.6f)\n",
                     label, hw_vs_ref.rel_l2, hw_vs_ref.cos_sim);
        std::exit(1);
    }
    if (hw_vs_fp32.cos_sim < hw_fp32_cos_min) {
        std::fprintf(stderr, "FAIL: HW vs FP32 ref cosine too low for %s (cos=%.6f < %.6f)\n",
                     label, hw_vs_fp32.cos_sim, hw_fp32_cos_min);
        std::exit(1);
    }
}

void run_cuda_graph_test() {
    constexpr int m = 257;
    constexpr int n = 3072;
    constexpr int k = 3072;

    Rng rng(0xC0DE1234ull);
    std::vector<uint16_t> h_x(static_cast<size_t>(m) * k);
    for (auto& v : h_x) {
        v = host_f32_to_raw16<false>(rng.gaussian_approx());
    }
    std::vector<uint8_t> h_w;
    std::vector<uint8_t> h_ws;
    float h_ws2_val = 0.125f;
    make_nvfp4_weights(n, k, 0xBEEF5678ull, h_w, h_ws, h_ws2_val);
    std::vector<float> h_ws2 = {h_ws2_val};
    std::vector<uint16_t> h_bias(n);
    for (auto& v : h_bias) {
        v = host_f32_to_raw16<false>(rng.uniform(-0.5f, 0.5f));
    }

    DevBuf<uint16_t> d_x(h_x.size());
    DevBuf<uint8_t> d_w(h_w.size());
    DevBuf<uint8_t> d_ws(h_ws.size());
    DevBuf<float> d_ws2(1);
    DevBuf<uint16_t> d_bias(n);
    DevBuf<uint16_t> d_out_eager(static_cast<size_t>(m) * n);
    DevBuf<uint16_t> d_out_graph(static_cast<size_t>(m) * n);

    d_x.copy_from_host(h_x);
    d_w.copy_from_host(h_w);
    d_ws.copy_from_host(h_ws);
    d_ws2.copy_from_host(h_ws2);
    d_bias.copy_from_host(h_bias);

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    CHECK_NVFP4(strassen_nvfp4_set_hw_mode(1));
    // Warmup & eager reference
    CHECK_NVFP4(strassen_nvfp4_gemm(
        d_x.ptr, false, d_w.ptr, d_ws.ptr, d_ws2.ptr, d_bias.ptr,
        d_out_eager.ptr, false, m, n, k, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    // Capture CUDA Graph
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    CHECK_NVFP4(strassen_nvfp4_gemm(
        d_x.ptr, false, d_w.ptr, d_ws.ptr, d_ws2.ptr, d_bias.ptr,
        d_out_graph.ptr, false, m, n, k, stream));
    CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, 0));

    // Replay 5 times and verify bit-exact equality against eager execution.
    for (int rep = 0; rep < 5; ++rep) {
        CHECK_CUDA(cudaMemsetAsync(d_out_graph.ptr, 0, d_out_graph.count * sizeof(uint16_t), stream));
        CHECK_CUDA(cudaGraphLaunch(exec, stream));
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));

    std::vector<uint16_t> h_eager(d_out_eager.count);
    std::vector<uint16_t> h_graph(d_out_graph.count);
    d_out_eager.copy_to_host(h_eager);
    d_out_graph.copy_to_host(h_graph);
    if (h_eager != h_graph) {
        std::fprintf(stderr, "FAIL: CUDA Graph replay output differs from eager execution!\n");
        std::exit(1);
    }

    CHECK_CUDA(cudaGraphExecDestroy(exec));
    CHECK_CUDA(cudaGraphDestroy(graph));
    CHECK_CUDA(cudaStreamDestroy(stream));
    std::printf("  [GRAPH]  CUDA Graph capture + 5x replay (257 x 3072 x 3072): BIT-EXACT PASS\n");
}

void run_benchmark_shape(int m, int n, int k, int warmup, int iters) {
    Rng rng(static_cast<uint64_t>(m) * 131 + static_cast<uint64_t>(n) * 17 + k);
    std::vector<uint16_t> h_x(static_cast<size_t>(m) * k);
    for (size_t i = 0; i < h_x.size(); ++i) {
        h_x[i] = host_f32_to_raw16<false>(rng.uniform(-2.0f, 2.0f));
    }
    std::vector<uint8_t> h_w(static_cast<size_t>(n) * (k / 2), 0x32u);
    std::vector<uint8_t> h_ws(static_cast<size_t>(n) * (k / 16), 0x38u);  // 1.0 in UE4M3
    std::vector<float> h_ws2 = {0.125f};

    DevBuf<uint16_t> d_x(h_x.size());
    DevBuf<uint8_t> d_w(h_w.size());
    DevBuf<uint8_t> d_ws(h_ws.size());
    DevBuf<float> d_ws2(1);
    DevBuf<uint16_t> d_out(static_cast<size_t>(m) * n);

    d_x.copy_from_host(h_x);
    d_w.copy_from_host(h_w);
    d_ws.copy_from_host(h_ws);
    d_ws2.copy_from_host(h_ws2);

    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
    CHECK_CUDA(cudaEventCreate(&ev_start));
    CHECK_CUDA(cudaEventCreate(&ev_stop));

    auto bench_mode = [&](int hw_mode) -> double {
        CHECK_NVFP4(strassen_nvfp4_set_hw_mode(hw_mode));
        for (int i = 0; i < warmup; ++i) {
            CHECK_NVFP4(strassen_nvfp4_gemm(
                d_x.ptr, false, d_w.ptr, d_ws.ptr, d_ws2.ptr, nullptr,
                d_out.ptr, false, m, n, k, nullptr));
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaEventRecord(ev_start));
        for (int i = 0; i < iters; ++i) {
            CHECK_NVFP4(strassen_nvfp4_gemm(
                d_x.ptr, false, d_w.ptr, d_ws.ptr, d_ws2.ptr, nullptr,
                d_out.ptr, false, m, n, k, nullptr));
        }
        CHECK_CUDA(cudaEventRecord(ev_stop));
        CHECK_CUDA(cudaEventSynchronize(ev_stop));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        return static_cast<double>(ms) / static_cast<double>(iters);
    };

    const double hw_ms = bench_mode(1);
    const double sw_ms = bench_mode(0);
    const double flops = 2.0 * static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
    const double hw_tflops = (flops / (hw_ms * 1e-3)) / 1e12;
    const double sw_tflops = (flops / (sw_ms * 1e-3)) / 1e12;
    const double speedup = sw_ms / hw_ms;

    std::printf(
        "  %4d x %5d x %5d | HW: %7.3f ms (%7.2f TFLOP/s) | SW: %7.3f ms (%7.2f TFLOP/s) | %.2fx\n",
        m, n, k, hw_ms, hw_tflops, sw_ms, sw_tflops, speedup);

    CHECK_CUDA(cudaEventDestroy(ev_start));
    CHECK_CUDA(cudaEventDestroy(ev_stop));
}

}  // namespace

int main(int argc, char** argv) {
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--quick") == 0) {
            quick = true;
        }
    }

    int dev = 0;
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDevice(&dev));
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    const int hw_avail = strassen_nvfp4_hw_available();
    std::printf("=== Strassen NVFP4 Rule 17 Parity + Graph + Benchmark Harness ===\n");
    std::printf("Device: %s (SM %d.%d, %d SMs) | SM120a HW FP4 available: %s\n\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                hw_avail ? "YES" : "NO (SW fallback)");

    std::printf("--- 1. Numerical Parity (Exact W4A4 + FP32 Ref) ---\n");
    // Exact E2M1 activation tests (zero A-quantization error; isolates MMA / swizzle / scale bugs).
    run_parity_case<false, false>("exact_e2m1_ragged_bf16", 17, 37, 48, true, true, 101);
    run_parity_case<true, true>("exact_e2m1_ragged_fp16", 129, 131, 80, true, true, 102);
    run_parity_case<false, false>("exact_e2m1_square_bf16", 256, 256, 256, false, true, 103);

    // Gaussian activation tests across ragged tails and real model shapes.
    run_parity_case<false, false>("ragged_gemv_bf16", 1, 37, 48, true, false, 201);
    run_parity_case<false, false>("ragged_tail_k112_bf16", 257, 255, 112, true, false, 202);
    run_parity_case<true, false>("mixed_fp16_to_bf16", 64, 192, 128, true, false, 203);
    run_parity_case<false, true>("mixed_bf16_to_fp16", 64, 192, 128, true, false, 204);

    run_parity_case<false, false>("prod_m1_3072", 1, 3072, 3072, true, false, 301);
    run_parity_case<false, false>("prod_m17_3072", 17, 3072, 3072, true, false, 302);
    run_parity_case<false, false>("prod_m64_3072", 64, 3072, 3072, false, false, 303);
    if (!quick) {
        run_parity_case<false, false>("prod_m1024_3072", 1024, 3072, 3072, true, false, 304);
        run_parity_case<false, false>("prod_m4096_3072", 4096, 3072, 3072, false, false, 305);
        run_parity_case<false, false>("prod_m64_12288x3072", 64, 12288, 3072, true, false, 306);
        run_parity_case<false, false>("prod_m64_3072x12288", 64, 3072, 12288, true, false, 307);
    }

    std::printf("\n--- 2. CUDA Graph Capture & Replay ---\n");
    run_cuda_graph_test();

    if (!quick) {
        std::printf("\n--- 3. Head-to-Head Real-GPU Benchmark (HW FP4 vs SW LUT) ---\n");
        const int warmup = 10;
        const int iters = 50;
        run_benchmark_shape(1, 3072, 3072, warmup, iters);
        run_benchmark_shape(17, 3072, 3072, warmup, iters);
        run_benchmark_shape(64, 3072, 3072, warmup, iters);
        run_benchmark_shape(1024, 3072, 3072, warmup, iters);
        run_benchmark_shape(4096, 3072, 3072, warmup, iters);
        run_benchmark_shape(4096, 12288, 3072, warmup, iters);
        run_benchmark_shape(4096, 3072, 12288, warmup, iters);
    }

    std::printf("\nALL NVFP4 CHECKS PASSED!\n");
    return 0;
}
