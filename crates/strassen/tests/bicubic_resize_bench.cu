// SPDX-License-Identifier: Apache-2.0
// Standalone Rule 17 CUDA parity, CUDA-Graph, and RTX 5090 microbenchmark test for:
// - `strassen_bicubic_interpolate_nchw_{bf16,f32}` (compact 4-tap Keys a=-0.75 bicubic)
// - `strassen_nchw_to_rgb8_{bf16,f32}` (exact BF16/F32 [-1,1] NCHW -> packed RGB8 HWC)
//
// Build & run from `crates/strassen`:
//   nvcc -std=c++20 -arch=sm_120 -O3 tests/bicubic_resize_bench.cu csrc/strassen_conv_vae.cu -lcublas -o bicubic_resize_bench
//   ./bicubic_resize_bench
//   compute-sanitizer --tool memcheck --error-exitcode 1 ./bicubic_resize_bench
//   compute-sanitizer --tool racecheck --error-exitcode 1 ./bicubic_resize_bench
//
// Register & local-memory spill inspection across target SMs (Rule 17):
//   for sm in sm_86 sm_89 sm_90 sm_100 sm_120; do
//     nvcc -std=c++20 -arch=$sm -O3 --ptxas-options=-v -c csrc/strassen_conv_vae.cu -o /dev/null
//   done

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
int strassen_bicubic_interpolate_nchw_bf16(
    const void* src, void* dst,
    int batch, int channels, int in_h, int in_w, int out_h, int out_w,
    int align_corners, cudaStream_t stream);

int strassen_bicubic_interpolate_nchw_f32(
    const void* src, void* dst,
    int batch, int channels, int in_h, int in_w, int out_h, int out_w,
    int align_corners, cudaStream_t stream);

int strassen_nchw_to_rgb8_bf16(
    const void* src, void* dst,
    int batch, int64_t hw, cudaStream_t stream);

int strassen_nchw_to_rgb8_f32(
    const void* src, void* dst,
    int batch, int64_t hw, cudaStream_t stream);
}

namespace {

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(err));
        std::exit(1);
    }
}

void check_cublas(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "cuBLAS error (%s): %d\n", what, static_cast<int>(st));
        std::exit(1);
    }
}

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    explicit DevBuf(size_t n) {
        if (n > 0) {
            check_cuda(cudaMalloc(&ptr, n * sizeof(T)), "cudaMalloc");
        }
    }
    ~DevBuf() {
        if (ptr != nullptr) {
            cudaFree(ptr);
        }
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
};

double keys_weight(double d) {
    constexpr double kA = -0.75;
    const double ad = std::fabs(d);
    if (ad <= 1.0) {
        return ((kA + 2.0) * ad - (kA + 3.0)) * ad * ad + 1.0;
    }
    if (ad < 2.0) {
        return ((kA * ad - 5.0 * kA) * ad + 8.0 * kA) * ad - 4.0 * kA;
    }
    return 0.0;
}

// Exact dense 1D matrix builder matching `crates/strassen/src/v1/nn/ops.rs:3151-3184`.
std::vector<float> build_dense_1d_matrix(int in_len, int out_len, bool align_corners) {
    std::vector<float> mat(static_cast<size_t>(out_len) * in_len, 0.0f);
    const int max_i = in_len - 1;
    for (int o = 0; o < out_len; ++o) {
        const double src = align_corners
            ? ((out_len > 1)
                   ? (static_cast<double>(o) * static_cast<double>(in_len - 1)
                      / static_cast<double>(out_len - 1))
                   : 0.0)
            : ((static_cast<double>(o) + 0.5) * static_cast<double>(in_len)
                   / static_cast<double>(out_len)
               - 0.5);
        const int base = static_cast<int>(std::floor(src));
        const double t = src - static_cast<double>(base);
        const int idx[4] = {
            std::clamp(base - 1, 0, max_i),
            std::clamp(base, 0, max_i),
            std::clamp(base + 1, 0, max_i),
            std::clamp(base + 2, 0, max_i),
        };
        const double w[4] = {
            keys_weight(t + 1.0),
            keys_weight(t),
            keys_weight(1.0 - t),
            keys_weight(2.0 - t),
        };
        float* row = &mat[static_cast<size_t>(o) * in_len];
        for (int k = 0; k < 4; ++k) {
            row[idx[k]] = static_cast<float>(static_cast<double>(row[idx[k]]) + w[k]);
        }
    }
    return mat;
}

uint8_t cpu_f32_to_rgb8(float v) {
    if (std::isnan(v)) {
        return 0u;
    }
    const float s = std::round((v + 1.0f) * 127.5f);
    const float c = std::clamp(s, 0.0f, 255.0f);
    return static_cast<uint8_t>(static_cast<int>(c));
}

uint16_t bf16_to_u16(__nv_bfloat16 v) {
    uint16_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

__nv_bfloat16 u16_to_bf16(uint16_t bits) {
    __nv_bfloat16 v;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

int bf16_ulp_diff(__nv_bfloat16 a, __nv_bfloat16 b) {
    const uint16_t ua = bf16_to_u16(a);
    const uint16_t ub = bf16_to_u16(b);
    if (ua == ub) {
        return 0;
    }
    auto to_ordered = [](uint16_t u) -> int32_t {
        return (u & 0x8000u) ? (0x8000 - static_cast<int32_t>(u))
                             : (static_cast<int32_t>(u) + 0x8000);
    };
    return std::abs(to_ordered(ua) - to_ordered(ub));
}

float det_pixel(size_t idx) {
    uint64_t x = static_cast<uint64_t>(idx) * 0x9e3779b97f4a7c15ULL + 12345ULL;
    x ^= (x >> 30);
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= (x >> 27);
    const double u = static_cast<double>(x & 0x00ffffffULL) / static_cast<double>(0x01000000ULL);
    return static_cast<float>(2.0 * u - 1.0);
}

// Exact CPU separable reference matching `ops.rs:3151-3265` (dense 1D weights summed in FP32).
std::vector<float> cpu_dense_bicubic_ref(
    const std::vector<float>& src,
    int b, int c, int in_h, int in_w, int out_h, int out_w,
    bool align_corners) {
    const auto wx = build_dense_1d_matrix(in_w, out_w, align_corners);
    const auto wy = build_dense_1d_matrix(in_h, out_h, align_corners);
    const int bc = b * c;
    std::vector<float> tmp(static_cast<size_t>(bc) * in_h * out_w, 0.0f);
    std::vector<float> out(static_cast<size_t>(bc) * out_h * out_w, 0.0f);

    // Precompute non-zero spans of dense rows to keep CPU reference fast on 1080p shapes.
    std::vector<std::vector<std::pair<int, float>>> x_nz(out_w), y_nz(out_h);
    for (int ox = 0; ox < out_w; ++ox) {
        for (int ix = 0; ix < in_w; ++ix) {
            const float w = wx[static_cast<size_t>(ox) * in_w + ix];
            if (w != 0.0f) {
                x_nz[ox].push_back({ix, w});
            }
        }
    }
    for (int oy = 0; oy < out_h; ++oy) {
        for (int iy = 0; iy < in_h; ++iy) {
            const float w = wy[static_cast<size_t>(oy) * in_h + iy];
            if (w != 0.0f) {
                y_nz[oy].push_back({iy, w});
            }
        }
    }

    for (int p = 0; p < bc; ++p) {
        const float* sp = &src[static_cast<size_t>(p) * in_h * in_w];
        float* tp = &tmp[static_cast<size_t>(p) * in_h * out_w];
        for (int y = 0; y < in_h; ++y) {
            const float* srow = sp + static_cast<size_t>(y) * in_w;
            float* trow = tp + static_cast<size_t>(y) * out_w;
            for (int ox = 0; ox < out_w; ++ox) {
                float acc = 0.0f;
                for (const auto& [ix, w] : x_nz[ox]) {
                    acc += srow[ix] * w;
                }
                trow[ox] = acc;
            }
        }
        float* op = &out[static_cast<size_t>(p) * out_h * out_w];
        for (int oy = 0; oy < out_h; ++oy) {
            float* orow = op + static_cast<size_t>(oy) * out_w;
            for (int ox = 0; ox < out_w; ++ox) {
                float acc = 0.0f;
                for (const auto& [iy, w] : y_nz[oy]) {
                    acc += tp[static_cast<size_t>(iy) * out_w + ox] * w;
                }
                orow[ox] = acc;
            }
        }
    }
    return out;
}

void test_shape_parity(
    const char* name, int b, int c, int in_h, int in_w, int out_h, int out_w,
    bool align_corners) {
    const size_t in_n = static_cast<size_t>(b) * c * in_h * in_w;
    const size_t out_n = static_cast<size_t>(b) * c * out_h * out_w;

    std::vector<float> h_src_f32(in_n);
    std::vector<__nv_bfloat16> h_src_bf16(in_n);
    std::vector<float> h_src_bf16_as_f32(in_n);
    for (size_t i = 0; i < in_n; ++i) {
        h_src_f32[i] = det_pixel(i);
        h_src_bf16[i] = __float2bfloat16_rn(h_src_f32[i]);
        h_src_bf16_as_f32[i] = __bfloat162float(h_src_bf16[i]);
    }

    const auto ref_f32 = cpu_dense_bicubic_ref(
        h_src_f32, b, c, in_h, in_w, out_h, out_w, align_corners);
    const auto ref_bf16_f32 = cpu_dense_bicubic_ref(
        h_src_bf16_as_f32, b, c, in_h, in_w, out_h, out_w, align_corners);

    DevBuf<float> d_src_f32(in_n), d_dst_f32(out_n);
    DevBuf<__nv_bfloat16> d_src_bf16(in_n), d_dst_bf16(out_n);
    check_cuda(cudaMemcpy(d_src_f32.ptr, h_src_f32.data(), in_n * sizeof(float), cudaMemcpyHostToDevice), "H2D f32");
    check_cuda(cudaMemcpy(d_src_bf16.ptr, h_src_bf16.data(), in_n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "H2D bf16");

    check_cuda(
        static_cast<cudaError_t>(strassen_bicubic_interpolate_nchw_f32(
            d_src_f32.ptr, d_dst_f32.ptr, b, c, in_h, in_w, out_h, out_w,
            align_corners ? 1 : 0, nullptr)),
        "bicubic f32");
    check_cuda(
        static_cast<cudaError_t>(strassen_bicubic_interpolate_nchw_bf16(
            d_src_bf16.ptr, d_dst_bf16.ptr, b, c, in_h, in_w, out_h, out_w,
            align_corners ? 1 : 0, nullptr)),
        "bicubic bf16");
    check_cuda(cudaDeviceSynchronize(), "sync");

    std::vector<float> h_gpu_f32(out_n);
    std::vector<__nv_bfloat16> h_gpu_bf16(out_n);
    check_cuda(cudaMemcpy(h_gpu_f32.data(), d_dst_f32.ptr, out_n * sizeof(float), cudaMemcpyDeviceToHost), "D2H f32");
    check_cuda(cudaMemcpy(h_gpu_bf16.data(), d_dst_bf16.ptr, out_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "D2H bf16");

    float max_f32_err = 0.0f;
    int max_bf16_ulp = 0;
    int rgb8_diffs = 0;
    for (size_t i = 0; i < out_n; ++i) {
        const float ferr = std::fabs(h_gpu_f32[i] - ref_f32[i]);
        if (ferr > max_f32_err) {
            max_f32_err = ferr;
        }
        const __nv_bfloat16 ref_b = __float2bfloat16_rn(ref_bf16_f32[i]);
        const int ulp = bf16_ulp_diff(h_gpu_bf16[i], ref_b);
        if (ulp > max_bf16_ulp) {
            max_bf16_ulp = ulp;
        }
        if (cpu_f32_to_rgb8(__bfloat162float(h_gpu_bf16[i])) !=
            cpu_f32_to_rgb8(__bfloat162float(ref_b))) {
            ++rgb8_diffs;
        }
    }

    if (max_f32_err > 1e-5f || max_bf16_ulp > 1 || rgb8_diffs > 0) {
        std::fprintf(
            stderr,
            "FAIL [%s] align=%d max_f32_err=%g max_bf16_ulp=%d rgb8_diffs=%d\n",
            name, align_corners ? 1 : 0, max_f32_err, max_bf16_ulp, rgb8_diffs);
        std::exit(1);
    }
    std::printf(
        "PASS %-28s align=%d: max_f32_err=%.2e max_bf16_ulp=%d rgb8_diffs=%d\n",
        name, align_corners ? 1 : 0, max_f32_err, max_bf16_ulp, rgb8_diffs);
}

void test_exhaustive_bf16_to_rgb8() {
    constexpr int kTotalPatterns = 65536;
    // Pack all 65,536 BF16 bit patterns across 3 channels: hw = ceil(65536 / 3) = 21846.
    constexpr int64_t kHw = (kTotalPatterns + 2) / 3;
    std::vector<__nv_bfloat16> h_nchw(static_cast<size_t>(3 * kHw));
    for (int64_t pos = 0; pos < kHw; ++pos) {
        for (int ch = 0; ch < 3; ++ch) {
            const int pat = static_cast<int>(std::min<int64_t>(pos * 3 + ch, kTotalPatterns - 1));
            h_nchw[static_cast<size_t>(ch * kHw + pos)] = u16_to_bf16(static_cast<uint16_t>(pat));
        }
    }

    DevBuf<__nv_bfloat16> d_in(h_nchw.size());
    DevBuf<uint8_t> d_out(static_cast<size_t>(kHw * 3));
    check_cuda(cudaMemcpy(d_in.ptr, h_nchw.data(), h_nchw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "H2D lut");
    check_cuda(static_cast<cudaError_t>(strassen_nchw_to_rgb8_bf16(d_in.ptr, d_out.ptr, 1, kHw, nullptr)), "nchw_to_rgb8_bf16");
    check_cuda(cudaDeviceSynchronize(), "sync rgb8");

    std::vector<uint8_t> h_out(static_cast<size_t>(kHw * 3));
    check_cuda(cudaMemcpy(h_out.data(), d_out.ptr, h_out.size(), cudaMemcpyDeviceToHost), "D2H rgb8");

    int mismatches = 0;
    for (int pat = 0; pat < kTotalPatterns; ++pat) {
        const float v = __bfloat162float(u16_to_bf16(static_cast<uint16_t>(pat)));
        const uint8_t want = cpu_f32_to_rgb8(v);
        const uint8_t got = h_out[static_cast<size_t>(pat)];
        if (got != want) {
            if (mismatches < 10) {
                std::fprintf(stderr, "RGB8 mismatch pat=0x%04x v=%g got=%u want=%u\n", pat, v, got, want);
            }
            ++mismatches;
        }
    }
    if (mismatches != 0) {
        std::fprintf(stderr, "FAIL exhaustive BF16->RGB8: %d mismatches out of 65536\n", mismatches);
        std::exit(1);
    }
    std::printf("PASS exhaustive_bf16_to_rgb8      (all 65536 BF16 bit patterns: 0 mismatches)\n");
}

__global__ void bf16_to_f32_kernel(const __nv_bfloat16* src, float* dst, size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __bfloat162float(src[idx]);
    }
}

__global__ void f32_to_bf16_kernel(const float* src, __nv_bfloat16* dst, size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __float2bfloat16_rn(src[idx]);
    }
}

__global__ void transpose_3d_kernel(const float* src, float* dst, int bc, int d1, int d2) {
    const size_t total = static_cast<size_t>(bc) * d1 * d2;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int j = static_cast<int>(idx % d2);
    const size_t tmp = idx / d2;
    const int i = static_cast<int>(tmp % d1);
    const int p = static_cast<int>(tmp / d1);
    dst[(static_cast<size_t>(p) * d2 + j) * d1 + i] = src[idx];
}

void benchmark_relayvsr_9_frames() {
    constexpr int B = 9;
    constexpr int C = 3;
    constexpr int IN_H = 1024;
    constexpr int IN_W = 1536;
    constexpr int OUT_H = 1080;
    constexpr int OUT_W = 1620;
    constexpr int BC = B * C;
    const size_t in_n = static_cast<size_t>(BC) * IN_H * IN_W;
    const size_t out_n = static_cast<size_t>(BC) * OUT_H * OUT_W;

    std::vector<__nv_bfloat16> h_in(in_n);
    for (size_t i = 0; i < in_n; ++i) {
        h_in[i] = __float2bfloat16_rn(det_pixel(i));
    }

    DevBuf<__nv_bfloat16> d_in(in_n), d_out_compact(out_n), d_out_graph(out_n), d_out_dense(out_n);
    DevBuf<uint8_t> d_rgb8(static_cast<size_t>(B) * OUT_H * OUT_W * 3);
    check_cuda(cudaMemcpy(d_in.ptr, h_in.data(), in_n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "H2D bench");

    // 1. Dense cuBLAS reference (matching old `ops.rs:3199-3264`: cast F32 -> GEMM X -> transpose -> GEMM Y -> transpose -> cast BF16).
    const auto h_wx = build_dense_1d_matrix(IN_W, OUT_W, false);
    const auto h_wy = build_dense_1d_matrix(IN_H, OUT_H, false);
    DevBuf<float> d_wx(h_wx.size()), d_wy(h_wy.size());
    DevBuf<float> d_in_f32(in_n);
    DevBuf<float> d_tmp(static_cast<size_t>(BC) * IN_H * OUT_W);
    DevBuf<float> d_tmp_t(static_cast<size_t>(BC) * OUT_W * IN_H);
    DevBuf<float> d_out_t(static_cast<size_t>(BC) * OUT_W * OUT_H);
    DevBuf<float> d_out_f32(out_n);
    check_cuda(cudaMemcpy(d_wx.ptr, h_wx.data(), h_wx.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D wx");
    check_cuda(cudaMemcpy(d_wy.ptr, h_wy.data(), h_wy.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D wy");

    cublasHandle_t cublas = nullptr;
    check_cublas(cublasCreate(&cublas), "cublasCreate");
    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreate(&stream), "streamCreate");
    check_cublas(cublasSetStream(cublas, stream), "cublasSetStream");

    auto run_dense = [&]() {
        const float alpha = 1.0f, beta = 0.0f;
        bf16_to_f32_kernel<<<static_cast<unsigned>((in_n + 255) / 256), 256, 0, stream>>>(d_in.ptr, d_in_f32.ptr, in_n);
        // Row-major [BC*IN_H, IN_W] * [OUT_W, IN_W]^T = [BC*IN_H, OUT_W]
        // Column-major equivalent: [OUT_W, IN_W]^T * [IN_W, BC*IN_H] = [OUT_W, BC*IN_H].
        check_cublas(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                 OUT_W, BC * IN_H, IN_W,
                                 &alpha, d_wx.ptr, IN_W, d_in_f32.ptr, IN_W,
                                 &beta, d_tmp.ptr, OUT_W), "sgemm X");
        const size_t tn = static_cast<size_t>(BC) * IN_H * OUT_W;
        transpose_3d_kernel<<<static_cast<unsigned>((tn + 255) / 256), 256, 0, stream>>>(d_tmp.ptr, d_tmp_t.ptr, BC, IN_H, OUT_W);
        check_cublas(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                 OUT_H, BC * OUT_W, IN_H,
                                 &alpha, d_wy.ptr, IN_H, d_tmp_t.ptr, IN_H,
                                 &beta, d_out_t.ptr, OUT_H), "sgemm Y");
        transpose_3d_kernel<<<static_cast<unsigned>((out_n + 255) / 256), 256, 0, stream>>>(d_out_t.ptr, d_out_f32.ptr, BC, OUT_W, OUT_H);
        f32_to_bf16_kernel<<<static_cast<unsigned>((out_n + 255) / 256), 256, 0, stream>>>(d_out_f32.ptr, d_out_dense.ptr, out_n);
    };

    // Warmup & parity check between compact kernel and dense cuBLAS on full 9x3x1080x1620!
    run_dense();
    check_cuda(static_cast<cudaError_t>(strassen_bicubic_interpolate_nchw_bf16(
        d_in.ptr, d_out_compact.ptr, B, C, IN_H, IN_W, OUT_H, OUT_W, 0, stream)), "compact warmup");

    // CUDA Graph capture + replay check on compact bicubic + rgb8.
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "beginCapture");
    check_cuda(static_cast<cudaError_t>(strassen_bicubic_interpolate_nchw_bf16(
        d_in.ptr, d_out_graph.ptr, B, C, IN_H, IN_W, OUT_H, OUT_W, 0, stream)), "graph bicubic");
    check_cuda(static_cast<cudaError_t>(strassen_nchw_to_rgb8_bf16(
        d_out_graph.ptr, d_rgb8.ptr, B, static_cast<int64_t>(OUT_H) * OUT_W, stream)), "graph rgb8");
    check_cuda(cudaStreamEndCapture(stream, &graph), "endCapture");
    check_cuda(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0), "graphInst");
    check_cuda(cudaGraphLaunch(graph_exec, stream), "graphLaunch");
    check_cuda(cudaStreamSynchronize(stream), "sync parity");

    std::vector<__nv_bfloat16> h_dense(out_n), h_compact(out_n), h_graph(out_n);
    check_cuda(cudaMemcpy(h_dense.data(), d_out_dense.ptr, out_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "D2H dense");
    check_cuda(cudaMemcpy(h_compact.data(), d_out_compact.ptr, out_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "D2H compact");
    check_cuda(cudaMemcpy(h_graph.data(), d_out_graph.ptr, out_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "D2H graph");

    int max_ulp = 0;
    float max_abs_err = 0.0f;
    int max_rgb8_delta = 0;
    int rgb8_diffs = 0;
    int graph_diffs = 0;
    for (size_t i = 0; i < out_n; ++i) {
        const float cf = __bfloat162float(h_compact[i]);
        const float df = __bfloat162float(h_dense[i]);
        const float aerr = std::fabs(cf - df);
        if (aerr > max_abs_err) {
            max_abs_err = aerr;
        }
        const int ulp = bf16_ulp_diff(h_compact[i], h_dense[i]);
        if (ulp > max_ulp) {
            max_ulp = ulp;
        }
        const int r_c = static_cast<int>(cpu_f32_to_rgb8(cf));
        const int r_d = static_cast<int>(cpu_f32_to_rgb8(df));
        const int r_delta = std::abs(r_c - r_d);
        if (r_delta > 0) {
            ++rgb8_diffs;
            if (r_delta > max_rgb8_delta) {
                max_rgb8_delta = r_delta;
            }
        }
        if (bf16_to_u16(h_compact[i]) != bf16_to_u16(h_graph[i])) {
            ++graph_diffs;
        }
    }
    if (max_abs_err > 1e-2f || max_rgb8_delta > 1 || graph_diffs > 0) {
        std::fprintf(
            stderr,
            "FAIL 9x3x1024x1536->9x3x1080x1620 parity: max_abs=%.6e max_ulp=%d rgb8_diffs=%d (max_delta=%d) graph_diffs=%d\n",
            max_abs_err, max_ulp, rgb8_diffs, max_rgb8_delta, graph_diffs);
        std::exit(1);
    }
    std::printf(
        "PASS relayvsr_9x3x1080x1620_parity: max_abs=%.6e max_bf16_ulp=%d rgb8_diffs=%d/%zu (max_delta=%d) cuda_graph_diffs=%d\n",
        max_abs_err, max_ulp, rgb8_diffs, out_n, max_rgb8_delta, graph_diffs);

    // 2. Microbenchmark (20 timed iterations each).
    constexpr int kIters = 20;
    cudaEvent_t t0 = nullptr, t1 = nullptr;
    check_cuda(cudaEventCreate(&t0), "ev0");
    check_cuda(cudaEventCreate(&t1), "ev1");

    check_cuda(cudaEventRecord(t0, stream), "t0 dense");
    for (int it = 0; it < kIters; ++it) {
        run_dense();
    }
    check_cuda(cudaEventRecord(t1, stream), "t1 dense");
    check_cuda(cudaEventSynchronize(t1), "sync dense");
    float dense_ms = 0.0f;
    check_cuda(cudaEventElapsedTime(&dense_ms, t0, t1), "elapsed dense");
    dense_ms /= kIters;

    check_cuda(cudaEventRecord(t0, stream), "t0 compact");
    for (int it = 0; it < kIters; ++it) {
        check_cuda(static_cast<cudaError_t>(strassen_bicubic_interpolate_nchw_bf16(
            d_in.ptr, d_out_compact.ptr, B, C, IN_H, IN_W, OUT_H, OUT_W, 0, stream)), "bench compact");
    }
    check_cuda(cudaEventRecord(t1, stream), "t1 compact");
    check_cuda(cudaEventSynchronize(t1), "sync compact");
    float compact_ms = 0.0f;
    check_cuda(cudaEventElapsedTime(&compact_ms, t0, t1), "elapsed compact");
    compact_ms /= kIters;

    check_cuda(cudaEventRecord(t0, stream), "t0 compact+rgb8");
    for (int it = 0; it < kIters; ++it) {
        check_cuda(cudaGraphLaunch(graph_exec, stream), "bench graph");
    }
    check_cuda(cudaEventRecord(t1, stream), "t1 compact+rgb8");
    check_cuda(cudaEventSynchronize(t1), "sync compact+rgb8");
    float graph_ms = 0.0f;
    check_cuda(cudaEventElapsedTime(&graph_ms, t0, t1), "elapsed graph");
    graph_ms /= kIters;

    std::printf(
        "BENCH 9x3x1024x1536 -> 9x3x1080x1620 (BF16):\n"
        "  dense cuBLAS matmul:      %7.3f ms\n"
        "  compact 4-tap bicubic:    %7.3f ms  (%.2fx speedup)\n"
        "  compact bicubic+rgb8(CG): %7.3f ms  (%.2fx vs dense resize alone)\n",
        dense_ms, compact_ms, dense_ms / std::max(compact_ms, 1e-6f),
        graph_ms, dense_ms / std::max(graph_ms, 1e-6f));

    check_cuda(cudaEventDestroy(t0), "ev0");
    check_cuda(cudaEventDestroy(t1), "ev1");
    check_cuda(cudaGraphExecDestroy(graph_exec), "graphExecDestroy");
    check_cuda(cudaGraphDestroy(graph), "graphDestroy");
    check_cuda(cudaStreamDestroy(stream), "streamDestroy");
    check_cublas(cublasDestroy(cublas), "cublasDestroy");
}

}  // namespace

int main() {
    test_shape_parity("edge_1x3x1x1_to_5x7", 1, 3, 1, 1, 5, 7, false);
    test_shape_parity("edge_1x3x1x1_to_5x7", 1, 3, 1, 1, 5, 7, true);
    test_shape_parity("ragged_2x5x13x17_to_29x31", 2, 5, 13, 17, 29, 31, false);
    test_shape_parity("ragged_2x5x13x17_to_29x31", 2, 5, 13, 17, 29, 31, true);
    test_shape_parity("mixed_1x3x37x23_to_19x41", 1, 3, 37, 23, 19, 41, false);
    test_shape_parity("mixed_1x3x37x23_to_19x41", 1, 3, 37, 23, 19, 41, true);
    test_shape_parity("single_out_2x3x11x13_to_1x1", 2, 3, 11, 13, 1, 1, false);
    test_shape_parity("single_out_2x3x11x13_to_1x1", 2, 3, 11, 13, 1, 1, true);
    test_exhaustive_bf16_to_rgb8();
    benchmark_relayvsr_9_frames();
    std::printf("ALL bicubic resize & RGB8 tests PASSED!\n");
    return 0;
}
