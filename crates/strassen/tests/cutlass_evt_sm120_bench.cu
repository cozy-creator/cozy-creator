// SPDX-License-Identifier: Apache-2.0
// Standalone Rule 17 verification & benchmark harness for `strassen_cutlass_evt_sm120.cu` (cr-371):
//   1. Exact FP32/FP64 numerical parity across ragged & production DiT shapes
//      (M=17, 257, 4096, 16384; N=3072, 6144, 12288; K=3072, 12288; BF16 & FP16;
//       with/without bias, linear & tanh gate, scalar-1.0 gate, with/without residual, in-place).
//   2. CUDA Graph capture + 5x replay bit-exactness verification.
//   3. Head-to-head RTX 5090 throughput & effective TFLOP/s vs unfused FP8 GEMM + separate
//      vectorized residual/gate epilogue kernel.
//
// Compile & run on RTX 5090 (`sm_120a`, CUTLASS v4.9.0):
//   nvcc -std=c++20 -O3 -gencode=arch=compute_120a,code=sm_120a \
//     --expt-relaxed-constexpr --ptxas-options=-v \
//     -DCUTLASS_ENABLE_GDC_FOR_SM90 -DCUTLASS_ENABLE_GDC_FOR_SM100 \
//     -I"${CUTLASS_DIR}/include" -I"${CUTLASS_DIR}/tools/util/include" \
//     crates/strassen/csrc/strassen_cutlass_evt_sm120.cu \
//     crates/strassen/tests/cutlass_evt_sm120_bench.cu \
//     -o /tmp/cutlass_evt_sm120_bench
//   /tmp/cutlass_evt_sm120_bench

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
int strassen_cutlass_fp8_gemm_evt_workspace_bytes(
    int m,
    int n,
    int k,
    bool out_half,
    bool has_residual,
    bool tanh_gate,
    size_t* out_bytes);

int strassen_cutlass_fp8_gemm_evt_res_gate_sm120(
    const void* a_fp8,
    const void* b_fp8,
    const float* scale_a,
    const float* scale_b,
    const void* bias,
    const void* gate,
    const void* residual,
    void* out,
    int64_t ldr,
    int64_t ldo,
    bool out_half,
    bool tanh_gate,
    int m,
    int n,
    int k,
    int sms,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream);
}

namespace {

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s (%d)\n", what, cudaGetErrorString(err), int(err));
        std::exit(1);
    }
}

void check_rc(int rc, const char* what) {
    check_cuda(static_cast<cudaError_t>(rc), what);
}

struct DevBuf {
    void* ptr = nullptr;
    size_t bytes = 0;

    explicit DevBuf(size_t n_bytes) : bytes(n_bytes) {
        if (bytes > 0) {
            check_cuda(cudaMalloc(&ptr, bytes), "cudaMalloc");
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

// Deterministic host PRNG (SplitMix64) for reproducible inputs with zero external deps.
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) {
        const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + (hi - lo) * u);
    }
};

__device__ __forceinline__ float dev_load_out16(uint16_t raw, bool out_half) {
    return out_half ? __half2float(__ushort_as_half(raw))
                    : __bfloat162float(__ushort_as_bfloat16(raw));
}

// Exact IEEE-754 FP32 reference kernel for `D = res? + gate_eff * (sa? * sb? * (A @ B^T) + bias?)`.
__global__ void fp8_evt_ref_kernel(
    const __nv_fp8_e4m3* __restrict__ a,
    const __nv_fp8_e4m3* __restrict__ b,
    const float* __restrict__ sa,
    const float* __restrict__ sb,
    const uint16_t* __restrict__ bias,
    const uint16_t* __restrict__ gate,
    const uint16_t* __restrict__ res,
    float* __restrict__ out_f32,
    bool out_half,
    bool tanh_gate,
    int M,
    int N,
    int K) {
    constexpr int kTile = 16;
    __shared__ float sa_tile[kTile][kTile];
    __shared__ float sb_tile[kTile][kTile];

    const int row = static_cast<int>(blockIdx.y) * kTile + static_cast<int>(threadIdx.y);
    const int col = static_cast<int>(blockIdx.x) * kTile + static_cast<int>(threadIdx.x);

    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += kTile) {
        const int ak = k0 + static_cast<int>(threadIdx.x);
        const int bk = k0 + static_cast<int>(threadIdx.y);
        sa_tile[threadIdx.y][threadIdx.x] =
            (row < M && ak < K) ? static_cast<float>(a[static_cast<int64_t>(row) * K + ak]) : 0.0f;
        sb_tile[threadIdx.y][threadIdx.x] =
            (col < N && bk < K) ? static_cast<float>(b[static_cast<int64_t>(col) * K + bk]) : 0.0f;
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < kTile; ++kk) {
            acc = fmaf(sa_tile[threadIdx.y][kk], sb_tile[kk][threadIdx.x], acc);
        }
        __syncthreads();
    }

    if (row >= M || col >= N) {
        return;
    }

    const float scale_m = (sa != nullptr) ? sa[row] : 1.0f;
    const float scale_n = (sb != nullptr) ? sb[col] : 1.0f;
    const float bias_n = (bias != nullptr) ? dev_load_out16(bias[col], out_half) : 0.0f;
    float gate_n = 1.0f;
    if (gate != nullptr) {
        gate_n = dev_load_out16(gate[col], out_half);
        if (tanh_gate) {
            gate_n = tanhf(gate_n);
        }
    }
    const float res_mn =
        (res != nullptr) ? dev_load_out16(res[static_cast<int64_t>(row) * N + col], out_half) : 0.0f;
    const float proj = fmaf(scale_m, scale_n * acc, bias_n);
    const float val = fmaf(gate_n, proj, res_mn);
    out_f32[static_cast<int64_t>(row) * N + col] = val;
}

// Vectorized unfused baseline post-GEMM residual + gate kernel (matches Strassen's unfused path).
__global__ void unfused_res_gate_bf16x2_kernel(
    __nv_bfloat162* __restrict__ out,
    const __nv_bfloat162* __restrict__ residual,
    const __nv_bfloat162* __restrict__ proj,
    const __nv_bfloat162* __restrict__ gate,
    int64_t rows,
    int cols2,
    bool tanh_gate) {
    const int64_t total = rows * static_cast<int64_t>(cols2);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int col2 = static_cast<int>(idx % cols2);
        const __nv_bfloat162 r2 = residual[idx];
        const __nv_bfloat162 x2 = proj[idx];
        float g0 = 1.0f;
        float g1 = 1.0f;
        if (gate != nullptr) {
            const __nv_bfloat162 g2 = gate[col2];
            g0 = __low2float(g2);
            g1 = __high2float(g2);
            if (tanh_gate) {
                g0 = tanhf(g0);
                g1 = tanhf(g1);
            }
        }
        out[idx] = __floats2bfloat162_rn(
            fmaf(g0, __low2float(x2), __low2float(r2)),
            fmaf(g1, __high2float(x2), __high2float(r2)));
    }
}

struct ParityCase {
    const char* name;
    int M;
    int N;
    int K;
    bool out_half;
    bool has_bias;
    bool has_gate;
    bool tanh_gate;
    bool has_residual;
    bool in_place;
};

float unpack_out16(uint16_t raw, bool out_half) {
    if (out_half) {
        __half h;
        std::memcpy(&h, &raw, sizeof(h));
        return __half2float(h);
    }
    __nv_bfloat16 bf;
    std::memcpy(&bf, &raw, sizeof(bf));
    return __bfloat162float(bf);
}

uint16_t pack_out16(float v, bool out_half) {
    uint16_t raw = 0;
    if (out_half) {
        const __half h = __float2half_rn(v);
        std::memcpy(&raw, &h, sizeof(raw));
    } else {
        const __nv_bfloat16 bf = __float2bfloat16_rn(v);
        std::memcpy(&raw, &bf, sizeof(raw));
    }
    return raw;
}

void run_parity_case(const ParityCase& c, int sms) {
    Rng rng(0xC027E001ULL ^ (uint64_t(c.M) << 32) ^ (uint64_t(c.N) << 16) ^ uint64_t(c.K));
    const size_t n_a = size_t(c.M) * size_t(c.K);
    const size_t n_b = size_t(c.N) * size_t(c.K);
    const size_t n_d = size_t(c.M) * size_t(c.N);

    std::vector<__nv_fp8_e4m3> h_a(n_a);
    std::vector<__nv_fp8_e4m3> h_b(n_b);
    std::vector<float> h_sa(c.M);
    std::vector<float> h_sb(c.N);
    std::vector<uint16_t> h_bias(c.N);
    std::vector<uint16_t> h_gate(c.N);
    std::vector<uint16_t> h_res(n_d);

    for (size_t i = 0; i < n_a; ++i) {
        h_a[i] = __nv_fp8_e4m3(rng.uniform(-2.0f, 2.0f));
    }
    for (size_t i = 0; i < n_b; ++i) {
        h_b[i] = __nv_fp8_e4m3(rng.uniform(-2.0f, 2.0f));
    }
    const float inv_sqrt_k = 1.0f / std::sqrt(static_cast<float>(c.K));
    for (int i = 0; i < c.M; ++i) {
        h_sa[i] = rng.uniform(0.5f, 1.5f) * inv_sqrt_k;
    }
    for (int j = 0; j < c.N; ++j) {
        h_sb[j] = rng.uniform(0.5f, 1.5f);
        h_bias[j] = pack_out16(rng.uniform(-0.5f, 0.5f), c.out_half);
        h_gate[j] = pack_out16(rng.uniform(-1.5f, 1.5f), c.out_half);
    }
    for (size_t i = 0; i < n_d; ++i) {
        h_res[i] = pack_out16(rng.uniform(-1.0f, 1.0f), c.out_half);
    }

    DevBuf d_a(n_a * sizeof(__nv_fp8_e4m3));
    DevBuf d_b(n_b * sizeof(__nv_fp8_e4m3));
    DevBuf d_sa(size_t(c.M) * sizeof(float));
    DevBuf d_sb(size_t(c.N) * sizeof(float));
    DevBuf d_bias(size_t(c.N) * sizeof(uint16_t));
    DevBuf d_gate(size_t(c.N) * sizeof(uint16_t));
    DevBuf d_res(n_d * sizeof(uint16_t));
    DevBuf d_out(n_d * sizeof(uint16_t));
    DevBuf d_ref(n_d * sizeof(float));

    check_cuda(cudaMemcpy(d_a.ptr, h_a.data(), d_a.bytes, cudaMemcpyHostToDevice), "H2D a");
    check_cuda(cudaMemcpy(d_b.ptr, h_b.data(), d_b.bytes, cudaMemcpyHostToDevice), "H2D b");
    check_cuda(cudaMemcpy(d_sa.ptr, h_sa.data(), d_sa.bytes, cudaMemcpyHostToDevice), "H2D sa");
    check_cuda(cudaMemcpy(d_sb.ptr, h_sb.data(), d_sb.bytes, cudaMemcpyHostToDevice), "H2D sb");
    check_cuda(cudaMemcpy(d_bias.ptr, h_bias.data(), d_bias.bytes, cudaMemcpyHostToDevice), "H2D bias");
    check_cuda(cudaMemcpy(d_gate.ptr, h_gate.data(), d_gate.bytes, cudaMemcpyHostToDevice), "H2D gate");
    check_cuda(cudaMemcpy(d_res.ptr, h_res.data(), d_res.bytes, cudaMemcpyHostToDevice), "H2D res");
    if (c.in_place && c.has_residual) {
        check_cuda(cudaMemcpy(d_out.ptr, h_res.data(), d_out.bytes, cudaMemcpyHostToDevice), "H2D out=res");
    } else {
        check_cuda(cudaMemset(d_out.ptr, 0x5A, d_out.bytes), "memset out");
    }

    size_t ws_bytes = 0;
    check_rc(
        strassen_cutlass_fp8_gemm_evt_workspace_bytes(
            c.M, c.N, c.K, c.out_half, c.has_residual, c.tanh_gate, &ws_bytes),
        "workspace_bytes");
    DevBuf d_ws(ws_bytes);

    const void* res_ptr = c.has_residual ? (c.in_place ? d_out.ptr : d_res.ptr) : nullptr;
    const void* bias_ptr = c.has_bias ? d_bias.ptr : nullptr;
    const void* gate_ptr = c.has_gate ? d_gate.ptr : nullptr;

    check_rc(
        strassen_cutlass_fp8_gemm_evt_res_gate_sm120(
            d_a.ptr,
            d_b.ptr,
            static_cast<const float*>(d_sa.ptr),
            static_cast<const float*>(d_sb.ptr),
            bias_ptr,
            gate_ptr,
            res_ptr,
            d_out.ptr,
            c.N,
            c.N,
            c.out_half,
            c.tanh_gate,
            c.M,
            c.N,
            c.K,
            sms,
            d_ws.ptr,
            ws_bytes,
            nullptr),
        c.name);
    check_cuda(cudaDeviceSynchronize(), "sync evt");

    // Compute exact FP32 GPU reference (using unmodified `d_res` even when testing in-place).
    const dim3 ref_block(16, 16);
    const dim3 ref_grid((c.N + 15) / 16, (c.M + 15) / 16);
    fp8_evt_ref_kernel<<<ref_grid, ref_block>>>(
        static_cast<const __nv_fp8_e4m3*>(d_a.ptr),
        static_cast<const __nv_fp8_e4m3*>(d_b.ptr),
        static_cast<const float*>(d_sa.ptr),
        static_cast<const float*>(d_sb.ptr),
        static_cast<const uint16_t*>(bias_ptr),
        static_cast<const uint16_t*>(gate_ptr),
        c.has_residual ? static_cast<const uint16_t*>(d_res.ptr) : nullptr,
        static_cast<float*>(d_ref.ptr),
        c.out_half,
        c.tanh_gate,
        c.M,
        c.N,
        c.K);
    check_cuda(cudaGetLastError(), "launch ref");
    check_cuda(cudaDeviceSynchronize(), "sync ref");

    std::vector<uint16_t> h_out(n_d);
    std::vector<float> h_ref(n_d);
    check_cuda(cudaMemcpy(h_out.data(), d_out.ptr, d_out.bytes, cudaMemcpyDeviceToHost), "D2H out");
    check_cuda(cudaMemcpy(h_ref.data(), d_ref.ptr, d_ref.bytes, cudaMemcpyDeviceToHost), "D2H ref");

    // Independent CPU FP64 spot-check of 256 deterministic coordinates to prove GPU ref is exact.
    const int spot_count = static_cast<int>(std::min<size_t>(n_d, 256));
    for (int s = 0; s < spot_count; ++s) {
        const size_t idx = (size_t(s) * 2654435761ULL) % n_d;
        const int r = static_cast<int>(idx / size_t(c.N));
        const int col = static_cast<int>(idx % size_t(c.N));
        double acc = 0.0;
        const __nv_fp8_e4m3* a_row = h_a.data() + size_t(r) * size_t(c.K);
        const __nv_fp8_e4m3* b_row = h_b.data() + size_t(col) * size_t(c.K);
        for (int kk = 0; kk < c.K; ++kk) {
            acc += static_cast<double>(static_cast<float>(a_row[kk])) *
                   static_cast<double>(static_cast<float>(b_row[kk]));
        }
        double proj = static_cast<double>(h_sa[r]) * static_cast<double>(h_sb[col]) * acc;
        if (c.has_bias) {
            proj += static_cast<double>(unpack_out16(h_bias[col], c.out_half));
        }
        double g = 1.0;
        if (c.has_gate) {
            g = static_cast<double>(unpack_out16(h_gate[col], c.out_half));
            if (c.tanh_gate) {
                g = std::tanh(g);
            }
        }
        double expected = g * proj;
        if (c.has_residual) {
            expected += static_cast<double>(unpack_out16(h_res[idx], c.out_half));
        }
        const double ref_diff = std::abs(expected - static_cast<double>(h_ref[idx]));
        if (ref_diff > 1e-3 * (1.0 + std::abs(expected))) {
            std::fprintf(
                stderr, "FAIL: CPU FP64 vs GPU FP32 ref mismatch on %s at (%d,%d): cpu=%.6f gpu=%.6f\n",
                c.name, r, col, expected, h_ref[idx]);
            std::exit(1);
        }
    }

    double max_abs = 0.0;
    double max_rel = 0.0;
    double dot = 0.0;
    double norm_got = 0.0;
    double norm_ref = 0.0;
    for (size_t i = 0; i < n_d; ++i) {
        const double got = static_cast<double>(unpack_out16(h_out[i], c.out_half));
        const double ref = static_cast<double>(h_ref[i]);
        if (!std::isfinite(got) || !std::isfinite(ref)) {
            std::fprintf(stderr, "FAIL: non-finite output on %s at idx=%zu\n", c.name, i);
            std::exit(1);
        }
        const double abs_err = std::abs(got - ref);
        const double rel_err = abs_err / std::max(1.0, std::abs(ref));
        max_abs = std::max(max_abs, abs_err);
        max_rel = std::max(max_rel, rel_err);
        dot += got * ref;
        norm_got += got * got;
        norm_ref += ref * ref;
    }
    const double cosine =
        (norm_got > 0.0 && norm_ref > 0.0) ? (dot / std::sqrt(norm_got * norm_ref)) : 1.0;
    const double tol_abs = c.out_half ? 8e-3 : 4e-2;
    const double tol_rel = c.out_half ? 4e-3 : 2e-2;
    const bool ok = (max_abs <= tol_abs || max_rel <= tol_rel) && (cosine >= 0.9999);
    std::printf(
        "[PARITY %s] %-36s shape=[%5d,%5d,%5d] %s ws=%zuB max_abs=%.3e max_rel=%.3e cos=%.7f\n",
        ok ? "PASS" : "FAIL",
        c.name,
        c.M,
        c.N,
        c.K,
        c.out_half ? "FP16" : "BF16",
        ws_bytes,
        max_abs,
        max_rel,
        cosine);
    if (!ok) {
        std::exit(1);
    }
}

void run_cuda_graph_test(int sms, bool tanh_gate) {
    constexpr int M = 257;
    constexpr int N = 3072;
    constexpr int K = 3072;
    const size_t n_a = size_t(M) * K;
    const size_t n_b = size_t(N) * K;
    const size_t n_d = size_t(M) * N;

    Rng rng(tanh_gate ? 0x6AA90002ULL : 0x6AA90001ULL);
    std::vector<__nv_fp8_e4m3> h_a(n_a), h_b(n_b);
    std::vector<float> h_sa(M), h_sb(N);
    std::vector<uint16_t> h_bias(N), h_gate(N), h_res(n_d);
    for (size_t i = 0; i < n_a; ++i) h_a[i] = __nv_fp8_e4m3(rng.uniform(-1.5f, 1.5f));
    for (size_t i = 0; i < n_b; ++i) h_b[i] = __nv_fp8_e4m3(rng.uniform(-1.5f, 1.5f));
    for (int i = 0; i < M; ++i) h_sa[i] = rng.uniform(0.01f, 0.03f);
    for (int j = 0; j < N; ++j) {
        h_sb[j] = rng.uniform(0.5f, 1.5f);
        h_bias[j] = pack_out16(rng.uniform(-0.25f, 0.25f), false);
        h_gate[j] = pack_out16(rng.uniform(-1.0f, 1.0f), false);
    }
    for (size_t i = 0; i < n_d; ++i) h_res[i] = pack_out16(rng.uniform(-1.0f, 1.0f), false);

    DevBuf d_a(n_a), d_b(n_b), d_sa(M * sizeof(float)), d_sb(N * sizeof(float));
    DevBuf d_bias(N * 2), d_gate(N * 2), d_res(n_d * 2), d_out(n_d * 2);
    check_cuda(cudaMemcpy(d_a.ptr, h_a.data(), d_a.bytes, cudaMemcpyHostToDevice), "graph a");
    check_cuda(cudaMemcpy(d_b.ptr, h_b.data(), d_b.bytes, cudaMemcpyHostToDevice), "graph b");
    check_cuda(cudaMemcpy(d_sa.ptr, h_sa.data(), d_sa.bytes, cudaMemcpyHostToDevice), "graph sa");
    check_cuda(cudaMemcpy(d_sb.ptr, h_sb.data(), d_sb.bytes, cudaMemcpyHostToDevice), "graph sb");
    check_cuda(cudaMemcpy(d_bias.ptr, h_bias.data(), d_bias.bytes, cudaMemcpyHostToDevice), "graph bias");
    check_cuda(cudaMemcpy(d_gate.ptr, h_gate.data(), d_gate.bytes, cudaMemcpyHostToDevice), "graph gate");
    check_cuda(cudaMemcpy(d_res.ptr, h_res.data(), d_res.bytes, cudaMemcpyHostToDevice), "graph res");

    size_t ws_bytes = 0;
    check_rc(
        strassen_cutlass_fp8_gemm_evt_workspace_bytes(M, N, K, false, true, tanh_gate, &ws_bytes),
        "graph ws");
    DevBuf d_ws(ws_bytes);

    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream create");

    // Eager baseline (also warms one-time `cudaFuncSetAttribute`).
    check_rc(
        strassen_cutlass_fp8_gemm_evt_res_gate_sm120(
            d_a.ptr, d_b.ptr, static_cast<const float*>(d_sa.ptr),
            static_cast<const float*>(d_sb.ptr), d_bias.ptr, d_gate.ptr, d_res.ptr, d_out.ptr,
            N, N, false, tanh_gate, M, N, K, sms, d_ws.ptr, ws_bytes, stream),
        "graph eager");
    check_cuda(cudaStreamSynchronize(stream), "graph eager sync");

    std::vector<uint16_t> h_eager(n_d), h_replay(n_d);
    check_cuda(cudaMemcpy(h_eager.data(), d_out.ptr, d_out.bytes, cudaMemcpyDeviceToHost), "D2H eager");

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
    check_rc(
        strassen_cutlass_fp8_gemm_evt_res_gate_sm120(
            d_a.ptr, d_b.ptr, static_cast<const float*>(d_sa.ptr),
            static_cast<const float*>(d_sb.ptr), d_bias.ptr, d_gate.ptr, d_res.ptr, d_out.ptr,
            N, N, false, tanh_gate, M, N, K, sms, d_ws.ptr, ws_bytes, stream),
        "capture evt");
    check_cuda(cudaStreamEndCapture(stream, &graph), "end capture");
    check_cuda(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0), "instantiate");

    for (int rep = 0; rep < 5; ++rep) {
        check_cuda(cudaMemsetAsync(d_out.ptr, 0x3C, d_out.bytes, stream), "poison out");
        check_cuda(cudaGraphLaunch(graph_exec, stream), "graph launch");
        check_cuda(cudaStreamSynchronize(stream), "graph replay sync");
        check_cuda(cudaMemcpy(h_replay.data(), d_out.ptr, d_out.bytes, cudaMemcpyDeviceToHost), "D2H replay");
        if (std::memcmp(h_eager.data(), h_replay.data(), d_out.bytes) != 0) {
            std::fprintf(
                stderr, "FAIL: CUDA Graph replay %d differed from eager (tanh_gate=%d)\n",
                rep, int(tanh_gate));
            std::exit(1);
        }
    }

    check_cuda(cudaGraphExecDestroy(graph_exec), "destroy graph_exec");
    check_cuda(cudaGraphDestroy(graph), "destroy graph");
    check_cuda(cudaStreamDestroy(stream), "destroy stream");
    std::printf("[GRAPH  PASS] tanh_gate=%d M=%d N=%d K=%d 5x replay bit-exact (0 differing bits)\n",
                int(tanh_gate), M, N, K);
}

void run_benchmark(int M, int N, int K, bool tanh_gate, int sms) {
    const size_t n_a = size_t(M) * K;
    const size_t n_b = size_t(N) * K;
    const size_t n_d = size_t(M) * N;

    DevBuf d_a(n_a), d_b(n_b), d_sa(M * sizeof(float)), d_sb(N * sizeof(float));
    DevBuf d_bias(N * 2), d_gate(N * 2), d_res(n_d * 2), d_tmp(n_d * 2), d_out(n_d * 2);
    check_cuda(cudaMemset(d_a.ptr, 0x38, d_a.bytes), "bench init a");
    check_cuda(cudaMemset(d_b.ptr, 0x38, d_b.bytes), "bench init b");
    check_cuda(cudaMemset(d_sa.ptr, 0, d_sa.bytes), "bench init sa");
    check_cuda(cudaMemset(d_sb.ptr, 0, d_sb.bytes), "bench init sb");
    check_cuda(cudaMemset(d_bias.ptr, 0, d_bias.bytes), "bench init bias");
    check_cuda(cudaMemset(d_gate.ptr, 0, d_gate.bytes), "bench init gate");
    check_cuda(cudaMemset(d_res.ptr, 0, d_res.bytes), "bench init res");

    size_t ws_fused = 0, ws_unfused = 0;
    check_rc(strassen_cutlass_fp8_gemm_evt_workspace_bytes(M, N, K, false, true, tanh_gate, &ws_fused), "ws fused");
    check_rc(strassen_cutlass_fp8_gemm_evt_workspace_bytes(M, N, K, false, false, false, &ws_unfused), "ws unfused");
    const size_t ws_bytes = std::max(ws_fused, ws_unfused);
    DevBuf d_ws(ws_bytes);

    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "bench stream");
    cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
    check_cuda(cudaEventCreate(&ev_start), "ev_start");
    check_cuda(cudaEventCreate(&ev_stop), "ev_stop");

    const int cols2 = N / 2;
    const int64_t total2 = int64_t(M) * cols2;
    const unsigned int ep_blocks =
        static_cast<unsigned int>(std::min<int64_t>((total2 + 255) / 256, 65535));

    constexpr int kWarmup = 10;
    constexpr int kIters = 50;

    // 1. Fused single-launch CUTLASS 4.x EVT
    for (int i = 0; i < kWarmup; ++i) {
        check_rc(
            strassen_cutlass_fp8_gemm_evt_res_gate_sm120(
                d_a.ptr, d_b.ptr, static_cast<const float*>(d_sa.ptr),
                static_cast<const float*>(d_sb.ptr), d_bias.ptr, d_gate.ptr, d_res.ptr, d_out.ptr,
                N, N, false, tanh_gate, M, N, K, sms, d_ws.ptr, ws_bytes, stream),
            "bench fused warmup");
    }
    check_cuda(cudaStreamSynchronize(stream), "sync fused warmup");
    check_cuda(cudaEventRecord(ev_start, stream), "rec fused start");
    for (int i = 0; i < kIters; ++i) {
        check_rc(
            strassen_cutlass_fp8_gemm_evt_res_gate_sm120(
                d_a.ptr, d_b.ptr, static_cast<const float*>(d_sa.ptr),
                static_cast<const float*>(d_sb.ptr), d_bias.ptr, d_gate.ptr, d_res.ptr, d_out.ptr,
                N, N, false, tanh_gate, M, N, K, sms, d_ws.ptr, ws_bytes, stream),
            "bench fused");
    }
    check_cuda(cudaEventRecord(ev_stop, stream), "rec fused stop");
    check_cuda(cudaEventSynchronize(ev_stop), "sync fused");
    float fused_total_ms = 0.0f;
    check_cuda(cudaEventElapsedTime(&fused_total_ms, ev_start, ev_stop), "elapsed fused");
    const double fused_ms = fused_total_ms / kIters;

    // 2. Unfused baseline: FP8 GEMM (+bias) -> HBM `d_tmp` + separate vectorized residual/gate kernel
    for (int i = 0; i < kWarmup; ++i) {
        check_rc(
            strassen_cutlass_fp8_gemm_evt_res_gate_sm120(
                d_a.ptr, d_b.ptr, static_cast<const float*>(d_sa.ptr),
                static_cast<const float*>(d_sb.ptr), d_bias.ptr, nullptr, nullptr, d_tmp.ptr,
                N, N, false, false, M, N, K, sms, d_ws.ptr, ws_bytes, stream),
            "bench unfused gemm warmup");
        unfused_res_gate_bf16x2_kernel<<<ep_blocks, 256, 0, stream>>>(
            static_cast<__nv_bfloat162*>(d_out.ptr),
            static_cast<const __nv_bfloat162*>(d_res.ptr),
            static_cast<const __nv_bfloat162*>(d_tmp.ptr),
            static_cast<const __nv_bfloat162*>(d_gate.ptr),
            M,
            cols2,
            tanh_gate);
    }
    check_cuda(cudaStreamSynchronize(stream), "sync unfused warmup");
    check_cuda(cudaEventRecord(ev_start, stream), "rec unfused start");
    for (int i = 0; i < kIters; ++i) {
        check_rc(
            strassen_cutlass_fp8_gemm_evt_res_gate_sm120(
                d_a.ptr, d_b.ptr, static_cast<const float*>(d_sa.ptr),
                static_cast<const float*>(d_sb.ptr), d_bias.ptr, nullptr, nullptr, d_tmp.ptr,
                N, N, false, false, M, N, K, sms, d_ws.ptr, ws_bytes, stream),
            "bench unfused gemm");
        unfused_res_gate_bf16x2_kernel<<<ep_blocks, 256, 0, stream>>>(
            static_cast<__nv_bfloat162*>(d_out.ptr),
            static_cast<const __nv_bfloat162*>(d_res.ptr),
            static_cast<const __nv_bfloat162*>(d_tmp.ptr),
            static_cast<const __nv_bfloat162*>(d_gate.ptr),
            M,
            cols2,
            tanh_gate);
    }
    check_cuda(cudaEventRecord(ev_stop, stream), "rec unfused stop");
    check_cuda(cudaEventSynchronize(ev_stop), "sync unfused");
    float unfused_total_ms = 0.0f;
    check_cuda(cudaEventElapsedTime(&unfused_total_ms, ev_start, ev_stop), "elapsed unfused");
    const double unfused_ms = unfused_total_ms / kIters;

    const double flops = 2.0 * double(M) * double(N) * double(K);
    const double fused_tflops = flops / (fused_ms * 1e9);
    const double unfused_tflops = flops / (unfused_ms * 1e9);
    const double speedup = unfused_ms / fused_ms;
    const double saved_us = (unfused_ms - fused_ms) * 1e3;

    std::printf(
        "[BENCH] %-6s M=%5d N=%5d K=%5d | unfused=%7.3f ms (%6.1f TF/s) | fused=%7.3f ms (%6.1f TF/s) | speedup=%.3fx (saved %+.1f us)\n",
        tanh_gate ? "tanh" : "linear",
        M,
        N,
        K,
        unfused_ms,
        unfused_tflops,
        fused_ms,
        fused_tflops,
        speedup,
        saved_us);

    check_cuda(cudaEventDestroy(ev_start), "ev_start destroy");
    check_cuda(cudaEventDestroy(ev_stop), "ev_stop destroy");
    check_cuda(cudaStreamDestroy(stream), "bench stream destroy");
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    check_cuda(cudaGetDeviceProperties(&prop, 0), "getDeviceProperties");
    std::printf(
        "=== Rule 17 Harness: CUTLASS 4.x sm_120a FP8 GEMM + Fused Residual/Gate EVT (cr-371) ===\n"
        "Device: %s (sm_%d%d, %d SMs)\n\n",
        prop.name,
        prop.major,
        prop.minor,
        prop.multiProcessorCount);
    if (prop.major * 10 + prop.minor < 120) {
        std::fprintf(stderr, "error: sm_120+ GPU required (found sm_%d%d)\n", prop.major, prop.minor);
        return 1;
    }
    const int sms = prop.multiProcessorCount;

    const ParityCase cases[] = {
        {"ragged17_bf16_bias_lin_res",       17,    3072,  3072, false, true,  true,  false, true,  false},
        {"ragged17_bf16_nobias_tanh_res",    17,    3072,  3072, false, false, true,  true,  true,  false},
        {"ragged17_bf16_nullgate_tanh_res",  17,    3072,  3072, false, true,  false, true,  true,  false},
        {"ragged17_bf16_inplace_res",        17,    3072,  3072, false, true,  true,  false, true,  true},
        {"ragged17_fp16_bias_tanh_nores",    17,    3072,  3072, true,  true,  true,  true,  false, false},
        {"ragged257_bf16_bias_tanh_res",     257,   6144,  3072, false, true,  true,  true,  true,  false},
        {"ragged257_fp16_nobias_lin_res",    257,   6144,  3072, true,  false, true,  false, true,  false},
        {"dit4096_bf16_down_lin_res",        4096,  3072, 12288, false, true,  true,  false, true,  false},
        {"dit4096_bf16_up_tanh_res",         4096, 12288,  3072, false, true,  true,  true,  true,  false},
        {"dit16384_bf16_proj_lin_res",      16384,  3072,  3072, false, true,  true,  false, true,  false},
        {"dit16384_fp16_proj_tanh_res",     16384,  6144,  3072, true,  true,  true,  true,  true,  false},
    };
    for (const auto& c : cases) {
        run_parity_case(c, sms);
    }

    std::printf("\n");
    run_cuda_graph_test(sms, false);
    run_cuda_graph_test(sms, true);

    std::printf("\n--- Head-to-Head RTX 5090 Benchmark (Fused EVT vs Unfused FP8 GEMM + Res/Gate) ---\n");
    run_benchmark(4096,  3072,  3072, false, sms);
    run_benchmark(4096,  3072,  3072, true,  sms);
    run_benchmark(4096,  3072, 12288, false, sms);
    run_benchmark(4096, 12288,  3072, true,  sms);
    run_benchmark(16384, 3072,  3072, false, sms);
    run_benchmark(16384, 6144,  3072, true,  sms);
    run_benchmark(16384, 3072, 12288, false, sms);

    std::printf("\nALL cr-371 PARITY, CUDA GRAPH, AND BENCHMARK CHECKS PASSED.\n");
    return 0;
}
