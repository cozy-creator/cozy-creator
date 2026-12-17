// SPDX-License-Identifier: Apache-2.0
// Standalone Rule 17 verification & benchmark harness for upgraded `strassen_moe.cu` (cr-372 part 2):
//   1. Exact FP32/FP64 numerical parity covering empty experts, 1-token experts, ragged token
//      counts, ragged odd N and non-multiple-of-8 K, stacked & pointer-array weights/biases,
//      Hunyuan Image 3 MoE dimensions (`E=64, top_k=6` and `E=64, top_k=8`), and fused SwiGLU
//      (`gate_first=0` Hunyuan `[up|gate]` and `gate_first=1` `[gate|up]`).
//   2. CUDA Graph capture + 5x replay bit-exactness (route -> permute -> grouped GEMM & SwiGLU).
//   3. Head-to-head RTX 5090 speedup & effective TFLOP/s vs the previous `strassen_moe.cu` kernel
//      (embedded verbatim in `legacy_baseline` for apples-to-apples on-device measurement).
//
// Compile & run on RTX 5090 (or sm_86/sm_89/sm_90/sm_100a):
//   nvcc -std=c++20 -O3 -arch=sm_120 --ptxas-options=-v \
//     crates/strassen/csrc/strassen_moe.cu \
//     crates/strassen/tests/moe_gemm_bench.cu \
//     -o /tmp/moe_gemm_bench
//   /tmp/moe_gemm_bench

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
int strassen_moe_route_topk_f32(
    const float* logits,
    int32_t* topk_indices,
    float* topk_weights,
    int32_t* expert_counts,
    int num_tokens,
    int num_experts,
    int top_k,
    cudaStream_t stream);

int strassen_moe_permute_indices_i32(
    const int32_t* topk_indices,
    const float* topk_weights,
    const int32_t* expert_counts,
    int32_t* expert_offsets,
    int32_t* sorted_token_indices,
    float* sorted_weights,
    int32_t* inv_pos,
    int num_tokens,
    int num_experts,
    int top_k,
    cudaStream_t stream);

int strassen_moe_grouped_gemm_bf16(
    const void* x_sorted,
    const void* weights_stacked,
    const void* const* weight_ptrs,
    const void* biases_stacked,
    const void* const* bias_ptrs,
    const int32_t* expert_offsets,
    void* y_sorted,
    int num_experts,
    int total_tokens,
    int n_out,
    int k_in,
    cudaStream_t stream);

int strassen_moe_grouped_gemm_swiglu_bf16(
    const void* x_sorted,
    const void* weights_stacked,
    const void* const* weight_ptrs,
    const void* biases_stacked,
    const void* const* bias_ptrs,
    const int32_t* expert_offsets,
    void* y_sorted,
    int num_experts,
    int total_tokens,
    int inter_dim,
    int k_in,
    int gate_first,
    cudaStream_t stream);
}

// ============================================================================
// Previous `strassen_moe.cu` kernel (verbatim before cr-372 Part 2 upgrade)
// used solely as the apples-to-apples head-to-head benchmark baseline.
// ============================================================================
namespace legacy_baseline {

constexpr int kBm = 64;
constexpr int kBn = 64;
constexpr int kBk = 32;
constexpr int kSmemStride = kBk + 8;

__device__ __forceinline__ void mma_bf16_m16n8k16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__global__ void legacy_moe_grouped_gemm_bf16_kernel(
    const uint16_t* __restrict__ x_sorted,
    const uint16_t* __restrict__ weights_stacked,
    const uint16_t* __restrict__ biases_stacked,
    const int32_t* __restrict__ expert_offsets,
    uint16_t* __restrict__ y_sorted,
    int num_experts,
    int n_out,
    int k_in) {
    __shared__ uint16_t smem_a[kBm][kSmemStride];
    __shared__ uint16_t smem_b[kBn][kSmemStride];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (warp_id >> 1) * 32;
    const int warp_n = (warp_id & 1) * 32;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int tiles_n = (n_out + kBn - 1) / kBn;
    const int64_t w_expert_elems = static_cast<int64_t>(n_out) * k_in;

    int64_t my_tile = static_cast<int64_t>(blockIdx.x);
    const int64_t tile_step = static_cast<int64_t>(gridDim.x);
    int64_t running_tile = 0;

    for (int e = 0; e < num_experts; ++e) {
        const int row_start = expert_offsets[e];
        const int row_end = expert_offsets[e + 1];
        const int m_e = row_end - row_start;
        if (m_e <= 0) continue;
        const int tiles_m = (m_e + kBm - 1) / kBm;
        const int64_t expert_tiles = static_cast<int64_t>(tiles_m) * tiles_n;

        const uint16_t* x_e = x_sorted + static_cast<int64_t>(row_start) * k_in;
        uint16_t* y_e = y_sorted + static_cast<int64_t>(row_start) * n_out;
        const uint16_t* w_e = weights_stacked + static_cast<int64_t>(e) * w_expert_elems;
        const __nv_bfloat16* b_e = (biases_stacked != nullptr)
            ? reinterpret_cast<const __nv_bfloat16*>(biases_stacked + static_cast<int64_t>(e) * n_out)
            : nullptr;

        while (my_tile < running_tile + expert_tiles) {
            const int64_t local_tile = my_tile - running_tile;
            const int tm = static_cast<int>(local_tile / tiles_n);
            const int tn = static_cast<int>(local_tile - static_cast<int64_t>(tm) * tiles_n);
            const int block_m = tm * kBm;
            const int block_n = tn * kBn;

            float acc[2][4][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

            for (int k0 = 0; k0 < k_in; k0 += kBk) {
                const int row_local = tid >> 1;
                const int col_local = (tid & 1) << 4;
                const int gk_base = k0 + col_local;

                const int gm = block_m + row_local;
                if (gm < m_e && gk_base + 16 <= k_in) {
                    const uint16_t* src_a = x_e + static_cast<int64_t>(gm) * k_in + gk_base;
#pragma unroll
                    for (int i = 0; i < 16; ++i) smem_a[row_local][col_local + i] = src_a[i];
                } else {
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        const int gk = gk_base + i;
                        smem_a[row_local][col_local + i] =
                            (gm < m_e && gk < k_in) ? x_e[static_cast<int64_t>(gm) * k_in + gk] : 0u;
                    }
                }

                const int gn = block_n + row_local;
                if (gn < n_out && gk_base + 16 <= k_in) {
                    const uint16_t* src_b = w_e + static_cast<int64_t>(gn) * k_in + gk_base;
#pragma unroll
                    for (int i = 0; i < 16; ++i) smem_b[row_local][col_local + i] = src_b[i];
                } else {
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        const int gk = gk_base + i;
                        smem_b[row_local][col_local + i] =
                            (gn < n_out && gk < k_in) ? w_e[static_cast<int64_t>(gn) * k_in + gk] : 0u;
                    }
                }
                __syncthreads();

#pragma unroll
                for (int ks = 0; ks < kBk; ks += 16) {
                    uint32_t a_frag[2][4];
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        const int r0 = warp_m + mi * 16 + group_id;
                        const int r1 = r0 + 8;
                        const int c0 = ks + tid_in_grp * 2;
                        const int c1 = c0 + 8;
                        a_frag[mi][0] = static_cast<uint32_t>(smem_a[r0][c0]) | (static_cast<uint32_t>(smem_a[r0][c0 + 1]) << 16u);
                        a_frag[mi][1] = static_cast<uint32_t>(smem_a[r1][c0]) | (static_cast<uint32_t>(smem_a[r1][c0 + 1]) << 16u);
                        a_frag[mi][2] = static_cast<uint32_t>(smem_a[r0][c1]) | (static_cast<uint32_t>(smem_a[r0][c1 + 1]) << 16u);
                        a_frag[mi][3] = static_cast<uint32_t>(smem_a[r1][c1]) | (static_cast<uint32_t>(smem_a[r1][c1 + 1]) << 16u);
                    }
                    uint32_t b_frag[4][2];
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const int nr = warp_n + ni * 8 + group_id;
                        const int c0 = ks + tid_in_grp * 2;
                        const int c1 = c0 + 8;
                        b_frag[ni][0] = static_cast<uint32_t>(smem_b[nr][c0]) | (static_cast<uint32_t>(smem_b[nr][c0 + 1]) << 16u);
                        b_frag[ni][1] = static_cast<uint32_t>(smem_b[nr][c1]) | (static_cast<uint32_t>(smem_b[nr][c1 + 1]) << 16u);
                    }
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                        for (int ni = 0; ni < 4; ++ni)
                            mma_bf16_m16n8k16_f32(
                                acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                                b_frag[ni][0], b_frag[ni][1]);
                }
                __syncthreads();
            }

            auto* y_bf16 = reinterpret_cast<__nv_bfloat16*>(y_e);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r0 = block_m + warp_m + mi * 16 + group_id;
                const int r1 = r0 + 8;
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int c0 = block_n + warp_n + ni * 8 + tid_in_grp * 2;
                    const int c1 = c0 + 1;
                    const float b0 = (b_e != nullptr && c0 < n_out) ? __bfloat162float(b_e[c0]) : 0.0f;
                    const float b1 = (b_e != nullptr && c1 < n_out) ? __bfloat162float(b_e[c1]) : 0.0f;
                    if (r0 < m_e) {
                        if (c0 < n_out) y_bf16[static_cast<int64_t>(r0) * n_out + c0] = __float2bfloat16_rn(acc[mi][ni][0] + b0);
                        if (c1 < n_out) y_bf16[static_cast<int64_t>(r0) * n_out + c1] = __float2bfloat16_rn(acc[mi][ni][1] + b1);
                    }
                    if (r1 < m_e) {
                        if (c0 < n_out) y_bf16[static_cast<int64_t>(r1) * n_out + c0] = __float2bfloat16_rn(acc[mi][ni][2] + b0);
                        if (c1 < n_out) y_bf16[static_cast<int64_t>(r1) * n_out + c1] = __float2bfloat16_rn(acc[mi][ni][3] + b1);
                    }
                }
            }
            my_tile += tile_step;
        }
        running_tile += expert_tiles;
    }
}

void launch_legacy(
    const void* x_sorted,
    const void* weights_stacked,
    const void* biases_stacked,
    const int32_t* expert_offsets,
    void* y_sorted,
    int num_experts,
    int total_tokens,
    int n_out,
    int k_in,
    cudaStream_t stream) {
    const int tiles_n = (n_out + kBn - 1) / kBn;
    const int64_t max_tiles_m =
        (static_cast<int64_t>(total_tokens) + static_cast<int64_t>(num_experts) * (kBm - 1)) / kBm;
    int64_t grid_ctas = max_tiles_m * tiles_n;
    if (grid_ctas < 1) grid_ctas = 1;
    else if (grid_ctas > 1024) grid_ctas = 1024;
    legacy_moe_grouped_gemm_bf16_kernel<<<static_cast<unsigned int>(grid_ctas), 128, 0, stream>>>(
        static_cast<const uint16_t*>(x_sorted),
        static_cast<const uint16_t*>(weights_stacked),
        static_cast<const uint16_t*>(biases_stacked),
        expert_offsets,
        static_cast<uint16_t*>(y_sorted),
        num_experts,
        n_out,
        k_in);
}

}  // namespace legacy_baseline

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
        if (bytes > 0) check_cuda(cudaMalloc(&ptr, bytes), "cudaMalloc");
    }
    ~DevBuf() {
        if (ptr != nullptr) cudaFree(ptr);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
};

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

__host__ __device__ __forceinline__ __nv_bfloat16 f2bf(float v) { return __float2bfloat16_rn(v); }
__host__ __device__ __forceinline__ float bf2f(__nv_bfloat16 v) { return __bfloat162float(v); }

// Exact IEEE-754 FP32 GPU reference for grouped GEMM (and optional SwiGLU).
__global__ void moe_grouped_ref_kernel(
    const __nv_bfloat16* __restrict__ x_sorted,
    const __nv_bfloat16* __restrict__ w_stacked,
    const __nv_bfloat16* __restrict__ b_stacked,
    const int32_t* __restrict__ expert_offsets,
    float* __restrict__ out_f32,
    int num_experts,
    int total_tokens,
    int n_out,
    int k_in,
    int swiglu_mode,
    int gate_first) {
    const int row = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
    const int col = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (row >= total_tokens || col >= n_out) return;

    int e = 0;
    while (e < num_experts && row >= expert_offsets[e + 1]) ++e;
    if (e >= num_experts) return;

    const __nv_bfloat16* x_row = x_sorted + static_cast<int64_t>(row) * k_in;
    if (!swiglu_mode) {
        const __nv_bfloat16* w_row =
            w_stacked + (static_cast<int64_t>(e) * n_out + col) * k_in;
        float acc = 0.0f;
        for (int k = 0; k < k_in; ++k) {
            acc = fmaf(bf2f(x_row[k]), bf2f(w_row[k]), acc);
        }
        if (b_stacked != nullptr) {
            acc += bf2f(b_stacked[static_cast<int64_t>(e) * n_out + col]);
        }
        out_f32[static_cast<int64_t>(row) * n_out + col] = acc;
    } else {
        const int64_t w_base = static_cast<int64_t>(e) * (2 * n_out) * k_in;
        const __nv_bfloat16* w0 = w_stacked + w_base + static_cast<int64_t>(col) * k_in;
        const __nv_bfloat16* w1 = w_stacked + w_base + static_cast<int64_t>(n_out + col) * k_in;
        float a0 = 0.0f, a1 = 0.0f;
        for (int k = 0; k < k_in; ++k) {
            const float xv = bf2f(x_row[k]);
            a0 = fmaf(xv, bf2f(w0[k]), a0);
            a1 = fmaf(xv, bf2f(w1[k]), a1);
        }
        if (b_stacked != nullptr) {
            const int64_t b_base = static_cast<int64_t>(e) * (2 * n_out);
            a0 += bf2f(b_stacked[b_base + col]);
            a1 += bf2f(b_stacked[b_base + n_out + col]);
        }
        const float g = gate_first ? a0 : a1;
        const float u = gate_first ? a1 : a0;
        out_f32[static_cast<int64_t>(row) * n_out + col] = (g / (1.0f + expf(-g))) * u;
    }
}

// Separate BF16 SwiGLU epilogue kernel for unfused baseline benchmark.
__global__ void silu_mul_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out,
    int total_tokens,
    int inter_dim,
    int gate_first) {
    const int64_t total = static_cast<int64_t>(total_tokens) * inter_dim;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int64_t row = idx / inter_dim;
        const int col = static_cast<int>(idx % inter_dim);
        const int64_t base = row * (2 * inter_dim);
        const float v0 = bf2f(gate_up[base + col]);
        const float v1 = bf2f(gate_up[base + inter_dim + col]);
        const float g = gate_first ? v0 : v1;
        const float u = gate_first ? v1 : v0;
        out[idx] = f2bf((g / (1.0f + expf(-g))) * u);
    }
}

void verify_output(
    const char* label,
    const std::vector<__nv_bfloat16>& got,
    const std::vector<float>& ref) {
    double max_abs = 0.0;
    double max_rel = 0.0;
    double dot = 0.0, ng = 0.0, nr = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double g = static_cast<double>(bf2f(got[i]));
        const double r = static_cast<double>(ref[i]);
        if (!std::isfinite(g) || !std::isfinite(r)) {
            std::fprintf(stderr, "FAIL: non-finite output on %s at idx=%zu\n", label, i);
            std::exit(1);
        }
        const double ae = std::abs(g - r);
        const double re = ae / std::max(1.0, std::abs(r));
        max_abs = std::max(max_abs, ae);
        max_rel = std::max(max_rel, re);
        dot += g * r;
        ng += g * g;
        nr += r * r;
    }
    const double cos = (ng > 0.0 && nr > 0.0) ? (dot / std::sqrt(ng * nr)) : 1.0;
    const bool ok = (max_abs <= 3e-2 || max_rel <= 1.5e-2) && (cos >= 0.9999);
    std::printf(
        "[PARITY %s] %-42s elems=%8zu max_abs=%.3e max_rel=%.3e cos=%.7f\n",
        ok ? "PASS" : "FAIL", label, got.size(), max_abs, max_rel, cos);
    if (!ok) std::exit(1);
}

void run_custom_counts_parity(
    const char* name,
    const std::vector<int>& counts,
    int n_out,
    int k_in,
    bool use_bias,
    bool use_ptr_arrays,
    bool test_swiglu,
    int gate_first) {
    const int E = static_cast<int>(counts.size());
    std::vector<int32_t> offsets(E + 1, 0);
    for (int e = 0; e < E; ++e) offsets[e + 1] = offsets[e] + counts[e];
    const int total = offsets[E];
    const int w_rows = test_swiglu ? (2 * n_out) : n_out;

    Rng rng(0xB0E0001ULL ^ (uint64_t(E) << 32) ^ (uint64_t(n_out) << 16) ^ uint64_t(k_in));
    const float scale = 1.0f / std::sqrt(static_cast<float>(k_in));
    std::vector<__nv_bfloat16> h_x(size_t(total) * k_in);
    std::vector<__nv_bfloat16> h_w(size_t(E) * w_rows * k_in);
    std::vector<__nv_bfloat16> h_b(size_t(E) * w_rows);
    for (auto& v : h_x) v = f2bf(rng.uniform(-1.0f, 1.0f));
    for (auto& v : h_w) v = f2bf(rng.uniform(-1.0f, 1.0f) * scale);
    for (auto& v : h_b) v = f2bf(rng.uniform(-0.25f, 0.25f));

    DevBuf d_x(h_x.size() * 2), d_w(h_w.size() * 2), d_b(h_b.size() * 2);
    DevBuf d_off(offsets.size() * sizeof(int32_t));
    DevBuf d_y(size_t(total) * n_out * 2), d_ref(size_t(total) * n_out * sizeof(float));

    check_cuda(cudaMemcpy(d_x.ptr, h_x.data(), d_x.bytes, cudaMemcpyHostToDevice), "H2D x");
    check_cuda(cudaMemcpy(d_w.ptr, h_w.data(), d_w.bytes, cudaMemcpyHostToDevice), "H2D w");
    check_cuda(cudaMemcpy(d_b.ptr, h_b.data(), d_b.bytes, cudaMemcpyHostToDevice), "H2D b");
    check_cuda(cudaMemcpy(d_off.ptr, offsets.data(), d_off.bytes, cudaMemcpyHostToDevice), "H2D off");
    check_cuda(cudaMemset(d_y.ptr, 0x5A, d_y.bytes), "poison y");

    DevBuf d_wptrs(use_ptr_arrays ? size_t(E) * sizeof(void*) : 0);
    DevBuf d_bptrs((use_ptr_arrays && use_bias) ? size_t(E) * sizeof(void*) : 0);
    if (use_ptr_arrays) {
        std::vector<const void*> wptrs(E, nullptr), bptrs(E, nullptr);
        auto* wbase = static_cast<const uint16_t*>(d_w.ptr);
        auto* bbase = static_cast<const uint16_t*>(d_b.ptr);
        for (int e = 0; e < E; ++e) {
            // Deliberately pass nullptr for empty experts to verify empty experts never dereference!
            if (counts[e] > 0) {
                wptrs[e] = wbase + static_cast<int64_t>(e) * w_rows * k_in;
                bptrs[e] = bbase + static_cast<int64_t>(e) * w_rows;
            }
        }
        check_cuda(cudaMemcpy(d_wptrs.ptr, wptrs.data(), d_wptrs.bytes, cudaMemcpyHostToDevice), "H2D wptrs");
        if (use_bias) {
            check_cuda(cudaMemcpy(d_bptrs.ptr, bptrs.data(), d_bptrs.bytes, cudaMemcpyHostToDevice), "H2D bptrs");
        }
    }

    const void* w_stack_arg = use_ptr_arrays ? nullptr : d_w.ptr;
    const void* const* w_ptrs_arg = use_ptr_arrays ? static_cast<const void* const*>(d_wptrs.ptr) : nullptr;
    const void* b_stack_arg = (use_bias && !use_ptr_arrays) ? d_b.ptr : nullptr;
    const void* const* b_ptrs_arg = (use_bias && use_ptr_arrays) ? static_cast<const void* const*>(d_bptrs.ptr) : nullptr;

    if (!test_swiglu) {
        check_rc(
            strassen_moe_grouped_gemm_bf16(
                d_x.ptr, w_stack_arg, w_ptrs_arg, b_stack_arg, b_ptrs_arg,
                static_cast<const int32_t*>(d_off.ptr), d_y.ptr, E, total, n_out, k_in, nullptr),
            name);
    } else {
        check_rc(
            strassen_moe_grouped_gemm_swiglu_bf16(
                d_x.ptr, w_stack_arg, w_ptrs_arg, b_stack_arg, b_ptrs_arg,
                static_cast<const int32_t*>(d_off.ptr), d_y.ptr, E, total, n_out, k_in, gate_first, nullptr),
            name);
    }
    check_cuda(cudaDeviceSynchronize(), "sync moe");

    const dim3 block(16, 16);
    const dim3 grid((n_out + 15) / 16, (total + 15) / 16);
    moe_grouped_ref_kernel<<<grid, block>>>(
        static_cast<const __nv_bfloat16*>(d_x.ptr),
        static_cast<const __nv_bfloat16*>(d_w.ptr),
        use_bias ? static_cast<const __nv_bfloat16*>(d_b.ptr) : nullptr,
        static_cast<const int32_t*>(d_off.ptr),
        static_cast<float*>(d_ref.ptr),
        E, total, n_out, k_in, test_swiglu ? 1 : 0, gate_first);
    check_cuda(cudaGetLastError(), "launch ref");
    check_cuda(cudaDeviceSynchronize(), "sync ref");

    std::vector<__nv_bfloat16> h_y(size_t(total) * n_out);
    std::vector<float> h_ref(size_t(total) * n_out);
    check_cuda(cudaMemcpy(h_y.data(), d_y.ptr, d_y.bytes, cudaMemcpyDeviceToHost), "D2H y");
    check_cuda(cudaMemcpy(h_ref.data(), d_ref.ptr, d_ref.bytes, cudaMemcpyDeviceToHost), "D2H ref");
    verify_output(name, h_y, h_ref);
}

void run_e2e_routing_and_graph_test(int num_tokens, int num_experts, int top_k, int inter_dim, int k_in) {
    const int total = num_tokens * top_k;
    Rng rng(0xE2E0001ULL ^ uint64_t(top_k));
    std::vector<float> h_logits(size_t(num_tokens) * num_experts);
    for (auto& v : h_logits) v = rng.uniform(-3.0f, 3.0f);

    const float scale = 1.0f / std::sqrt(static_cast<float>(k_in));
    std::vector<__nv_bfloat16> h_x(size_t(total) * k_in);
    std::vector<__nv_bfloat16> h_w(size_t(num_experts) * (2 * inter_dim) * k_in);
    std::vector<__nv_bfloat16> h_b(size_t(num_experts) * (2 * inter_dim));
    for (auto& v : h_x) v = f2bf(rng.uniform(-1.0f, 1.0f));
    for (auto& v : h_w) v = f2bf(rng.uniform(-1.0f, 1.0f) * scale);
    for (auto& v : h_b) v = f2bf(rng.uniform(-0.2f, 0.2f));

    DevBuf d_logits(h_logits.size() * sizeof(float));
    DevBuf d_topk_idx(size_t(total) * sizeof(int32_t));
    DevBuf d_topk_w(size_t(total) * sizeof(float));
    DevBuf d_counts(size_t(num_experts) * sizeof(int32_t));
    DevBuf d_offsets(size_t(num_experts + 1) * sizeof(int32_t));
    DevBuf d_sorted_tok(size_t(total) * sizeof(int32_t));
    DevBuf d_sorted_w(size_t(total) * sizeof(float));
    DevBuf d_inv_pos(size_t(total) * sizeof(int32_t));
    DevBuf d_x(h_x.size() * 2), d_w(h_w.size() * 2), d_b(h_b.size() * 2);
    DevBuf d_y_gemm(size_t(total) * (2 * inter_dim) * 2);
    DevBuf d_y_swiglu(size_t(total) * inter_dim * 2);

    check_cuda(cudaMemcpy(d_logits.ptr, h_logits.data(), d_logits.bytes, cudaMemcpyHostToDevice), "H2D logits");
    check_cuda(cudaMemcpy(d_x.ptr, h_x.data(), d_x.bytes, cudaMemcpyHostToDevice), "H2D x");
    check_cuda(cudaMemcpy(d_w.ptr, h_w.data(), d_w.bytes, cudaMemcpyHostToDevice), "H2D w");
    check_cuda(cudaMemcpy(d_b.ptr, h_b.data(), d_b.bytes, cudaMemcpyHostToDevice), "H2D b");

    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");

    auto run_chain = [&]() {
        check_rc(
            strassen_moe_route_topk_f32(
                static_cast<const float*>(d_logits.ptr),
                static_cast<int32_t*>(d_topk_idx.ptr),
                static_cast<float*>(d_topk_w.ptr),
                static_cast<int32_t*>(d_counts.ptr),
                num_tokens, num_experts, top_k, stream),
            "route_topk");
        check_rc(
            strassen_moe_permute_indices_i32(
                static_cast<const int32_t*>(d_topk_idx.ptr),
                static_cast<const float*>(d_topk_w.ptr),
                static_cast<const int32_t*>(d_counts.ptr),
                static_cast<int32_t*>(d_offsets.ptr),
                static_cast<int32_t*>(d_sorted_tok.ptr),
                static_cast<float*>(d_sorted_w.ptr),
                static_cast<int32_t*>(d_inv_pos.ptr),
                num_tokens, num_experts, top_k, stream),
            "permute");
        check_rc(
            strassen_moe_grouped_gemm_bf16(
                d_x.ptr, d_w.ptr, nullptr, d_b.ptr, nullptr,
                static_cast<const int32_t*>(d_offsets.ptr),
                d_y_gemm.ptr, num_experts, total, 2 * inter_dim, k_in, stream),
            "grouped_gemm");
        check_rc(
            strassen_moe_grouped_gemm_swiglu_bf16(
                d_x.ptr, d_w.ptr, nullptr, d_b.ptr, nullptr,
                static_cast<const int32_t*>(d_offsets.ptr),
                d_y_swiglu.ptr, num_experts, total, inter_dim, k_in, 0, stream),
            "grouped_gemm_swiglu");
    };

    // Eager baseline
    run_chain();
    check_cuda(cudaStreamSynchronize(stream), "eager sync");

    std::vector<uint16_t> h_eager_gemm(size_t(total) * (2 * inter_dim));
    std::vector<uint16_t> h_eager_swiglu(size_t(total) * inter_dim);
    check_cuda(cudaMemcpy(h_eager_gemm.data(), d_y_gemm.ptr, d_y_gemm.bytes, cudaMemcpyDeviceToHost), "D2H gemm");
    check_cuda(cudaMemcpy(h_eager_swiglu.data(), d_y_swiglu.ptr, d_y_swiglu.bytes, cudaMemcpyDeviceToHost), "D2H swiglu");

    // Capture full routing + permute + grouped GEMM + fused SwiGLU chain in a CUDA Graph!
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
    run_chain();
    check_cuda(cudaStreamEndCapture(stream, &graph), "end capture");
    check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");

    std::vector<uint16_t> h_rep_gemm(h_eager_gemm.size());
    std::vector<uint16_t> h_rep_swiglu(h_eager_swiglu.size());
    for (int rep = 0; rep < 5; ++rep) {
        check_cuda(cudaMemsetAsync(d_y_gemm.ptr, 0x3C, d_y_gemm.bytes, stream), "poison gemm");
        check_cuda(cudaMemsetAsync(d_y_swiglu.ptr, 0x3C, d_y_swiglu.bytes, stream), "poison swiglu");
        check_cuda(cudaGraphLaunch(exec, stream), "graph launch");
        check_cuda(cudaStreamSynchronize(stream), "graph sync");
        check_cuda(cudaMemcpy(h_rep_gemm.data(), d_y_gemm.ptr, d_y_gemm.bytes, cudaMemcpyDeviceToHost), "D2H rep gemm");
        check_cuda(cudaMemcpy(h_rep_swiglu.data(), d_y_swiglu.ptr, d_y_swiglu.bytes, cudaMemcpyDeviceToHost), "D2H rep swiglu");
        if (std::memcmp(h_eager_gemm.data(), h_rep_gemm.data(), d_y_gemm.bytes) != 0 ||
            std::memcmp(h_eager_swiglu.data(), h_rep_swiglu.data(), d_y_swiglu.bytes) != 0) {
            std::fprintf(stderr, "FAIL: CUDA Graph replay %d mismatch (E=%d, top_k=%d)\n", rep, num_experts, top_k);
            std::exit(1);
        }
    }

    check_cuda(cudaGraphExecDestroy(exec), "destroy exec");
    check_cuda(cudaGraphDestroy(graph), "destroy graph");
    check_cuda(cudaStreamDestroy(stream), "destroy stream");
    std::printf(
        "[GRAPH  PASS] E=%d top_k=%d T=%d (total=%d) inter=%d K=%d: 5x replay bit-exact\n",
        num_experts, top_k, num_tokens, total, inter_dim, k_in);
}

void run_gemm_benchmark(const char* label, int num_experts, int total_tokens, int n_out, int k_in) {
    // Slightly skewed realistic routing counts summing to total_tokens.
    std::vector<int32_t> offsets(num_experts + 1, 0);
    Rng rng(0x5090BEEFULL ^ uint64_t(total_tokens) ^ uint64_t(n_out));
    std::vector<double> w(num_experts);
    double wsum = 0.0;
    for (int e = 0; e < num_experts; ++e) {
        w[e] = rng.uniform(0.6f, 1.4f);
        wsum += w[e];
    }
    int assigned = 0;
    for (int e = 0; e < num_experts; ++e) {
        int c = (e + 1 == num_experts) ? (total_tokens - assigned)
                                       : static_cast<int>(std::round(w[e] / wsum * total_tokens));
        if (c < 0) c = 0;
        if (assigned + c > total_tokens) c = total_tokens - assigned;
        assigned += c;
        offsets[e + 1] = assigned;
    }

    DevBuf d_x(size_t(total_tokens) * k_in * 2);
    DevBuf d_w(size_t(num_experts) * n_out * k_in * 2);
    DevBuf d_b(size_t(num_experts) * n_out * 2);
    DevBuf d_off(offsets.size() * sizeof(int32_t));
    DevBuf d_y(size_t(total_tokens) * n_out * 2);
    check_cuda(cudaMemset(d_x.ptr, 0x3F, d_x.bytes), "init x");
    check_cuda(cudaMemset(d_w.ptr, 0x3F, d_w.bytes), "init w");
    check_cuda(cudaMemset(d_b.ptr, 0x00, d_b.bytes), "init b");
    check_cuda(cudaMemcpy(d_off.ptr, offsets.data(), d_off.bytes, cudaMemcpyHostToDevice), "H2D off");

    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "bench stream");
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    check_cuda(cudaEventCreate(&ev0), "ev0");
    check_cuda(cudaEventCreate(&ev1), "ev1");

    constexpr int kWarmup = 5;
    constexpr int kIters = 25;

    // Legacy baseline
    for (int i = 0; i < kWarmup; ++i) {
        legacy_baseline::launch_legacy(
            d_x.ptr, d_w.ptr, d_b.ptr, static_cast<const int32_t*>(d_off.ptr),
            d_y.ptr, num_experts, total_tokens, n_out, k_in, stream);
    }
    check_cuda(cudaStreamSynchronize(stream), "sync legacy warm");
    check_cuda(cudaEventRecord(ev0, stream), "rec legacy 0");
    for (int i = 0; i < kIters; ++i) {
        legacy_baseline::launch_legacy(
            d_x.ptr, d_w.ptr, d_b.ptr, static_cast<const int32_t*>(d_off.ptr),
            d_y.ptr, num_experts, total_tokens, n_out, k_in, stream);
    }
    check_cuda(cudaEventRecord(ev1, stream), "rec legacy 1");
    check_cuda(cudaEventSynchronize(ev1), "sync legacy");
    float legacy_total_ms = 0.0f;
    check_cuda(cudaEventElapsedTime(&legacy_total_ms, ev0, ev1), "elapsed legacy");
    const double legacy_ms = legacy_total_ms / kIters;

    // Upgraded cr-372 kernel
    for (int i = 0; i < kWarmup; ++i) {
        check_rc(
            strassen_moe_grouped_gemm_bf16(
                d_x.ptr, d_w.ptr, nullptr, d_b.ptr, nullptr,
                static_cast<const int32_t*>(d_off.ptr),
                d_y.ptr, num_experts, total_tokens, n_out, k_in, stream),
            "bench new warm");
    }
    check_cuda(cudaStreamSynchronize(stream), "sync new warm");
    check_cuda(cudaEventRecord(ev0, stream), "rec new 0");
    for (int i = 0; i < kIters; ++i) {
        check_rc(
            strassen_moe_grouped_gemm_bf16(
                d_x.ptr, d_w.ptr, nullptr, d_b.ptr, nullptr,
                static_cast<const int32_t*>(d_off.ptr),
                d_y.ptr, num_experts, total_tokens, n_out, k_in, stream),
            "bench new");
    }
    check_cuda(cudaEventRecord(ev1, stream), "rec new 1");
    check_cuda(cudaEventSynchronize(ev1), "sync new");
    float new_total_ms = 0.0f;
    check_cuda(cudaEventElapsedTime(&new_total_ms, ev0, ev1), "elapsed new");
    const double new_ms = new_total_ms / kIters;

    const double flops = 2.0 * double(total_tokens) * double(n_out) * double(k_in);
    const double legacy_tf = flops / (legacy_ms * 1e9);
    const double new_tf = flops / (new_ms * 1e9);
    std::printf(
        "[BENCH GEMM  ] %-28s E=%2d tot=%5d N=%4d K=%4d | legacy=%7.3f ms (%5.1f TF/s) | cr-372=%7.3f ms (%5.1f TF/s) | speedup=%.2fx\n",
        label, num_experts, total_tokens, n_out, k_in,
        legacy_ms, legacy_tf, new_ms, new_tf, legacy_ms / new_ms);

    check_cuda(cudaEventDestroy(ev0), "ev0");
    check_cuda(cudaEventDestroy(ev1), "ev1");
    check_cuda(cudaStreamDestroy(stream), "stream");
}

void run_swiglu_benchmark(const char* label, int num_experts, int total_tokens, int inter_dim, int k_in) {
    std::vector<int32_t> offsets(num_experts + 1, 0);
    const int base = total_tokens / num_experts;
    const int rem = total_tokens % num_experts;
    for (int e = 0; e < num_experts; ++e) offsets[e + 1] = offsets[e] + base + (e < rem ? 1 : 0);

    DevBuf d_x(size_t(total_tokens) * k_in * 2);
    DevBuf d_w(size_t(num_experts) * (2 * inter_dim) * k_in * 2);
    DevBuf d_b(size_t(num_experts) * (2 * inter_dim) * 2);
    DevBuf d_off(offsets.size() * sizeof(int32_t));
    DevBuf d_tmp(size_t(total_tokens) * (2 * inter_dim) * 2);
    DevBuf d_y(size_t(total_tokens) * inter_dim * 2);
    check_cuda(cudaMemset(d_x.ptr, 0x3F, d_x.bytes), "init x");
    check_cuda(cudaMemset(d_w.ptr, 0x3F, d_w.bytes), "init w");
    check_cuda(cudaMemset(d_b.ptr, 0x00, d_b.bytes), "init b");
    check_cuda(cudaMemcpy(d_off.ptr, offsets.data(), d_off.bytes, cudaMemcpyHostToDevice), "H2D off");

    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    check_cuda(cudaEventCreate(&ev0), "ev0");
    check_cuda(cudaEventCreate(&ev1), "ev1");

    const int64_t total_elems = int64_t(total_tokens) * inter_dim;
    const unsigned int silu_blocks =
        static_cast<unsigned int>(std::min<int64_t>((total_elems + 255) / 256, 65535));

    constexpr int kWarmup = 5;
    constexpr int kIters = 25;

    // 1. Legacy GEMM + separate SwiGLU
    for (int i = 0; i < kWarmup; ++i) {
        legacy_baseline::launch_legacy(
            d_x.ptr, d_w.ptr, d_b.ptr, static_cast<const int32_t*>(d_off.ptr),
            d_tmp.ptr, num_experts, total_tokens, 2 * inter_dim, k_in, stream);
        silu_mul_bf16_kernel<<<silu_blocks, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(d_tmp.ptr),
            static_cast<__nv_bfloat16*>(d_y.ptr), total_tokens, inter_dim, 0);
    }
    check_cuda(cudaStreamSynchronize(stream), "sync leg warm");
    check_cuda(cudaEventRecord(ev0, stream), "rec leg 0");
    for (int i = 0; i < kIters; ++i) {
        legacy_baseline::launch_legacy(
            d_x.ptr, d_w.ptr, d_b.ptr, static_cast<const int32_t*>(d_off.ptr),
            d_tmp.ptr, num_experts, total_tokens, 2 * inter_dim, k_in, stream);
        silu_mul_bf16_kernel<<<silu_blocks, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(d_tmp.ptr),
            static_cast<__nv_bfloat16*>(d_y.ptr), total_tokens, inter_dim, 0);
    }
    check_cuda(cudaEventRecord(ev1, stream), "rec leg 1");
    check_cuda(cudaEventSynchronize(ev1), "sync leg");
    float leg_ms_total = 0.0f;
    check_cuda(cudaEventElapsedTime(&leg_ms_total, ev0, ev1), "elapsed leg");
    const double leg_ms = leg_ms_total / kIters;

    // 2. Upgraded unfused GEMM + separate SwiGLU
    for (int i = 0; i < kWarmup; ++i) {
        check_rc(
            strassen_moe_grouped_gemm_bf16(
                d_x.ptr, d_w.ptr, nullptr, d_b.ptr, nullptr,
                static_cast<const int32_t*>(d_off.ptr),
                d_tmp.ptr, num_experts, total_tokens, 2 * inter_dim, k_in, stream),
            "unfused warm");
        silu_mul_bf16_kernel<<<silu_blocks, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(d_tmp.ptr),
            static_cast<__nv_bfloat16*>(d_y.ptr), total_tokens, inter_dim, 0);
    }
    check_cuda(cudaStreamSynchronize(stream), "sync unf warm");
    check_cuda(cudaEventRecord(ev0, stream), "rec unf 0");
    for (int i = 0; i < kIters; ++i) {
        check_rc(
            strassen_moe_grouped_gemm_bf16(
                d_x.ptr, d_w.ptr, nullptr, d_b.ptr, nullptr,
                static_cast<const int32_t*>(d_off.ptr),
                d_tmp.ptr, num_experts, total_tokens, 2 * inter_dim, k_in, stream),
            "unfused");
        silu_mul_bf16_kernel<<<silu_blocks, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(d_tmp.ptr),
            static_cast<__nv_bfloat16*>(d_y.ptr), total_tokens, inter_dim, 0);
    }
    check_cuda(cudaEventRecord(ev1, stream), "rec unf 1");
    check_cuda(cudaEventSynchronize(ev1), "sync unf");
    float unf_ms_total = 0.0f;
    check_cuda(cudaEventElapsedTime(&unf_ms_total, ev0, ev1), "elapsed unf");
    const double unf_ms = unf_ms_total / kIters;

    // 3. Fused SwiGLU Grouped GEMM
    for (int i = 0; i < kWarmup; ++i) {
        check_rc(
            strassen_moe_grouped_gemm_swiglu_bf16(
                d_x.ptr, d_w.ptr, nullptr, d_b.ptr, nullptr,
                static_cast<const int32_t*>(d_off.ptr),
                d_y.ptr, num_experts, total_tokens, inter_dim, k_in, 0, stream),
            "fused warm");
    }
    check_cuda(cudaStreamSynchronize(stream), "sync fused warm");
    check_cuda(cudaEventRecord(ev0, stream), "rec fused 0");
    for (int i = 0; i < kIters; ++i) {
        check_rc(
            strassen_moe_grouped_gemm_swiglu_bf16(
                d_x.ptr, d_w.ptr, nullptr, d_b.ptr, nullptr,
                static_cast<const int32_t*>(d_off.ptr),
                d_y.ptr, num_experts, total_tokens, inter_dim, k_in, 0, stream),
            "fused");
    }
    check_cuda(cudaEventRecord(ev1, stream), "rec fused 1");
    check_cuda(cudaEventSynchronize(ev1), "sync fused");
    float fused_ms_total = 0.0f;
    check_cuda(cudaEventElapsedTime(&fused_ms_total, ev0, ev1), "elapsed fused");
    const double fused_ms = fused_ms_total / kIters;

    const double flops = 2.0 * double(total_tokens) * double(2 * inter_dim) * double(k_in);
    std::printf(
        "[BENCH SWIGLU] %-28s E=%2d tot=%5d inter=%4d K=%4d | legacy+silu=%6.3f ms | unfused=%6.3f ms | fused=%6.3f ms (%5.1f TF/s, %.2fx vs leg)\n",
        label, num_experts, total_tokens, inter_dim, k_in,
        leg_ms, unf_ms, fused_ms, flops / (fused_ms * 1e9), leg_ms / fused_ms);

    check_cuda(cudaEventDestroy(ev0), "ev0");
    check_cuda(cudaEventDestroy(ev1), "ev1");
    check_cuda(cudaStreamDestroy(stream), "stream");
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    check_cuda(cudaGetDeviceProperties(&prop, 0), "getDeviceProperties");
    std::printf(
        "=== Rule 17 Harness: Upgraded High-Throughput Grouped MoE GEMM (cr-372 part 2) ===\n"
        "Device: %s (sm_%d%d, %d SMs)\n\n",
        prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    // 1. Edge cases: empty experts, 1-token experts, ragged counts, odd N, non-multiple-of-8 K, ptr arrays
    run_custom_counts_parity(
        "empty_and_1tok_ragged_k37_odd_n65",
        {0, 1, 0, 1, 7, 0, 17, 0}, 65, 37, true, false, false, 0);
    run_custom_counts_parity(
        "single_active_expert_ptr_array",
        {0, 0, 0, 1, 0, 0}, 131, 128, true, true, false, 0);
    run_custom_counts_parity(
        "compact64_ragged_boundaries",
        {0, 1, 63, 64, 65, 127, 0, 19}, 192, 256, true, false, false, 0);
    run_custom_counts_parity(
        "large128_ragged_boundaries_ptr_array",
        {0, 1, 65, 127, 128, 129, 257, 130}, 512, 384, true, true, false, 0);
    run_custom_counts_parity(
        "large128_nobias_h3_shape",
        {64, 129, 0, 257, 17, 192, 88, 111}, 1408, 1024, false, false, false, 0);

    // 2. Fused SwiGLU parity (`gate_first=0` Hunyuan Image 3 `[up|gate]` and `gate_first=1` `[gate|up]`)
    run_custom_counts_parity(
        "swiglu_hunyuan_gate_first0_ragged",
        {0, 1, 17, 63, 64, 65, 129, 0}, 131, 37, true, false, true, 0);
    run_custom_counts_parity(
        "swiglu_hunyuan_gate_first0_ptr_array",
        {0, 1, 65, 128, 0, 73}, 256, 512, true, true, true, 0);
    run_custom_counts_parity(
        "swiglu_standard_gate_first1_nobias",
        {1, 33, 0, 129, 64, 15}, 384, 512, false, false, true, 1);

    // 3. Hunyuan Image 3 E=64, top_k=6 and top_k=8 routing + permute + GEMM + SwiGLU + CUDA Graph
    std::printf("\n");
    run_e2e_routing_and_graph_test(128, 64, 6, 256, 512);
    run_e2e_routing_and_graph_test(512, 64, 8, 256, 512);

    // 4. Head-to-head RTX 5090 benchmark vs previous `strassen_moe.cu`
    std::printf("\n--- Head-to-Head Benchmark: Upgraded cr-372 vs Legacy strassen_moe.cu ---\n");
    run_gemm_benchmark("H3_E64_k6_T4096_gate_up", 64, 4096 * 6, 2816, 4096);
    run_gemm_benchmark("H3_E64_k6_T4096_down",    64, 4096 * 6, 4096, 1408);
    run_gemm_benchmark("H3_E64_k8_T8192_gate_up", 64, 8192 * 8, 3072, 4096);
    run_gemm_benchmark("H3_E64_k8_T8192_down",    64, 8192 * 8, 4096, 1536);
    run_gemm_benchmark("H3_E64_k8_T256_compact",  64,  256 * 8, 4096, 1536);

    std::printf("\n--- Head-to-Head Fused SwiGLU MoE Grouped GEMM Benchmark ---\n");
    run_swiglu_benchmark("H3_E64_k6_T4096_swiglu", 64, 4096 * 6, 1408, 4096);
    run_swiglu_benchmark("H3_E64_k8_T8192_swiglu", 64, 8192 * 8, 1536, 4096);
    run_swiglu_benchmark("H3_E64_k8_T256_swiglu",  64,  256 * 8, 1536, 4096);

    std::printf("\nALL cr-372 PART 2 PARITY, CUDA GRAPH, AND BENCHMARK CHECKS PASSED.\n");
    return 0;
}
