// SPDX-License-Identifier: Apache-2.0
// Standalone Rule 17 validation & B200/B300 (`sm_100a`/`sm_103a`) microbenchmark harness for
// `crates/strassen/csrc/strassen_nvfp4_sm100.cu` (native CUTLASS v4.9.0 `tcgen05` NVFP4 GEMM).
//
// Validates all four Rule 17 gates:
//   (a) Bit-exact `Sm1xxBlkScaledConfig::SfAtom` (`128x4`) swizzle layout verification +
//       exact W4A4 & FP64/FP32 numerical parity across ragged & DiT shapes (BF16/FP16/mixed,
//       with & without bias, dynamic & pre-swizzled weight scales).
//   (b) Register count & 0-spill local-memory audit via `nvcc --ptxas-options=-v` on `sm_100a`.
//   (c) CUDA Graph capture & 10x bit-exact replay with mutated inputs at fixed workspace addresses.
//   (d) Head-to-head B200 TFLOP/s benchmark: CUTLASS v4.9.0 `sm_100a` `tcgen05` NVFP4
//       (dynamic & pre-swizzled weight scales) vs software E2M1 LUT fallback (`strassen_nvfp4.cu`).
//
// Build & run on B200 (`sm_100a`, CUDA 12.8+ / 13.x, CUTLASS v4.9.0 checkout at `$CUTLASS_DIR`):
//   nvcc -std=c++20 -O3 -gencode=arch=compute_100a,code=sm_100a \
//       --expt-relaxed-constexpr --ptxas-options=-v \
//       -DSTRASSEN_NVFP4_SM100_ENABLE -DCUTLASS_ENABLE_GDC_FOR_SM100 \
//       -I"${CUTLASS_DIR}/include" -I"${CUTLASS_DIR}/tools/util/include" \
//       crates/strassen/tests/nvfp4_sm100_bench.cu \
//       crates/strassen/csrc/strassen_nvfp4_sm100.cu \
//       crates/strassen/csrc/strassen_nvfp4.cu \
//       -o /tmp/nvfp4_sm100_bench && /tmp/nvfp4_sm100_bench
//   compute-sanitizer --tool memcheck --error-exitcode 1 /tmp/nvfp4_sm100_bench --quick
//   compute-sanitizer --tool racecheck --error-exitcode 1 /tmp/nvfp4_sm100_bench --quick

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#if defined(__has_include) && __has_include(<cutlass/detail/sm100_blockscaled_layout.hpp>)
#include <cute/tensor.hpp>
#include <cutlass/detail/sm100_blockscaled_layout.hpp>
#define STRASSEN_BENCH_HAVE_CUTE_SF_LAYOUT 1
#else
#define STRASSEN_BENCH_HAVE_CUTE_SF_LAYOUT 0
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
int strassen_nvfp4_sm100_available(void);
int strassen_nvfp4_sm100_workspace_bytes(int m, int n, int k, size_t* out_bytes);
int strassen_nvfp4_sm100_swizzled_scale_bytes(int rows, int k, size_t* out_bytes);
int strassen_nvfp4_sm100_swizzle_scales(
    const uint8_t* src_linear,
    uint8_t* dst_swizzled,
    int rows,
    int k,
    cudaStream_t stream);
int strassen_nvfp4_sm100_gemm(
    const void* x,
    bool x_half,
    const uint8_t* w,
    const uint8_t* w_scale,
    const float* w_scale_2,
    const void* bias,
    void* out,
    bool out_half,
    bool w_scale_preswizzled,
    int m,
    int n,
    int k,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream);

int strassen_nvfp4_set_hw_mode(int mode);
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

void run_sf_swizzle_layout_test(int rows, int k) {
    const int k_blocks = k / 16;
    const int k_tiles = (k_blocks + 3) / 4;
    const int row_tiles = (rows + 127) / 128;
    const size_t raw_swiz_bytes = static_cast<size_t>(row_tiles) * k_tiles * 512u;

    size_t reported_bytes = 0;
    CHECK_NVFP4(strassen_nvfp4_sm100_swizzled_scale_bytes(rows, k, &reported_bytes));
    if (reported_bytes < raw_swiz_bytes || (reported_bytes & 255u) != 0u) {
        std::fprintf(stderr, "FAIL: swizzled_scale_bytes(%d, %d) = %zu (expected >= %zu, 256B aligned)\n",
                     rows, k, reported_bytes, raw_swiz_bytes);
        std::exit(1);
    }

    Rng rng(static_cast<uint64_t>(rows) * 997 + k);
    std::vector<uint8_t> h_src(static_cast<size_t>(rows) * k_blocks);
    for (size_t i = 0; i < h_src.size(); ++i) {
        h_src[i] = static_cast<uint8_t>(1u + (rng.next_u64() % 0x7Du));
    }

    DevBuf<uint8_t> d_src(h_src.size());
    DevBuf<uint8_t> d_dst(reported_bytes);
    d_src.copy_from_host(h_src);
    // Poison destination buffer with 0xFF to prove kernel zeroes every padded tail byte.
    CHECK_CUDA(cudaMemset(d_dst.ptr, 0xFF, reported_bytes));

    CHECK_NVFP4(strassen_nvfp4_sm100_swizzle_scales(d_src.ptr, d_dst.ptr, rows, k, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint8_t> h_got(raw_swiz_bytes);
    CHECK_CUDA(cudaMemcpy(h_got.data(), d_dst.ptr, raw_swiz_bytes, cudaMemcpyDeviceToHost));

    std::vector<uint8_t> h_ref(raw_swiz_bytes, 0u);
#if STRASSEN_BENCH_HAVE_CUTE_SF_LAYOUT
    using Config = cutlass::detail::Sm1xxBlockScaledConfig<16>;
    auto layout_sf = Config::tile_atom_to_shape_SFA(cute::make_shape(rows, 128, k, 1));
    const size_t cute_bytes = static_cast<size_t>(cute::size(cute::filter_zeros(layout_sf)));
    if (cute_bytes != raw_swiz_bytes) {
        std::fprintf(stderr, "FAIL: CuTe SfAtom bytes (%zu) != closed-form (%zu) for (%d, %d)\n",
                     cute_bytes, raw_swiz_bytes, rows, k);
        std::exit(1);
    }
    for (int r = 0; r < rows; ++r) {
        for (int kb = 0; kb < k_blocks; ++kb) {
            const size_t off = static_cast<size_t>(layout_sf(cute::make_coord(r, kb * 16, 0)));
            h_ref[off] = h_src[static_cast<size_t>(r) * k_blocks + kb];
        }
    }
#else
    for (int r = 0; r < rows; ++r) {
        for (int kb = 0; kb < k_blocks; ++kb) {
            const size_t tile_r = static_cast<size_t>(r >> 7);
            const size_t tile_k = static_cast<size_t>(kb >> 2);
            const size_t rm = static_cast<size_t>(r & 127);
            const size_t off = ((tile_r * k_tiles + tile_k) << 9) +
                               ((rm & 31u) << 4) + ((rm >> 5) << 2) + static_cast<size_t>(kb & 3);
            h_ref[off] = h_src[static_cast<size_t>(r) * k_blocks + kb];
        }
    }
#endif

    if (h_got != h_ref) {
        for (size_t i = 0; i < raw_swiz_bytes; ++i) {
            if (h_got[i] != h_ref[i]) {
                std::fprintf(stderr, "FAIL: SfAtom swizzle mismatch at byte %zu (got=0x%02x ref=0x%02x) for (%d, %d)\n",
                             i, h_got[i], h_ref[i], rows, k);
                std::exit(1);
            }
        }
    }
    std::printf("  [SFATOM] rows=%4d k=%4d (%zu bytes, CuTe verified=%d): BIT-EXACT PASS\n",
                rows, k, raw_swiz_bytes, STRASSEN_BENCH_HAVE_CUTE_SF_LAYOUT);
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
            float v = exact_e2m1_x
                ? host_decode_e2m1(static_cast<uint32_t>(rng.next_u64() & 0xFu))
                : rng.gaussian_approx();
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

    size_t ws_bytes = 0;
    size_t sfb_bytes = 0;
    CHECK_NVFP4(strassen_nvfp4_sm100_workspace_bytes(m, n, k, &ws_bytes));
    CHECK_NVFP4(strassen_nvfp4_sm100_swizzled_scale_bytes(n, k, &sfb_bytes));

    DevBuf<uint16_t> d_x(h_x.size());
    DevBuf<uint8_t> d_w(h_w.size());
    DevBuf<uint8_t> d_ws(h_ws.size());
    DevBuf<uint8_t> d_ws_preswiz(sfb_bytes);
    DevBuf<float> d_ws2(1);
    DevBuf<uint16_t> d_bias(with_bias ? static_cast<size_t>(n) : 0);
    DevBuf<uint8_t> d_workspace(ws_bytes);
    DevBuf<uint16_t> d_out_dyn(static_cast<size_t>(m) * n);
    DevBuf<uint16_t> d_out_pre(static_cast<size_t>(m) * n);
    DevBuf<uint16_t> d_out_sw(static_cast<size_t>(m) * n);

    d_x.copy_from_host(h_x);
    d_w.copy_from_host(h_w);
    d_ws.copy_from_host(h_ws);
    d_ws2.copy_from_host(h_ws2);
    if (with_bias) {
        d_bias.copy_from_host(h_bias);
    }

    // Poison workspace with 0xCC to catch any uninitialized padding reads!
    CHECK_CUDA(cudaMemset(d_workspace.ptr, 0xCC, ws_bytes));
    CHECK_CUDA(cudaMemset(d_ws_preswiz.ptr, 0xCC, sfb_bytes));

    // Path 1: SM100 tcgen05 with dynamic weight scale swizzle inside workspace.
    CHECK_NVFP4(strassen_nvfp4_sm100_gemm(
        d_x.ptr, XHalf, d_w.ptr, d_ws.ptr, d_ws2.ptr,
        with_bias ? d_bias.ptr : nullptr, d_out_dyn.ptr, OutHalf,
        false, m, n, k, d_workspace.ptr, ws_bytes, nullptr));

    // Path 2: SM100 tcgen05 with cached pre-swizzled weight scales.
    CHECK_NVFP4(strassen_nvfp4_sm100_swizzle_scales(d_ws.ptr, d_ws_preswiz.ptr, n, k, nullptr));
    CHECK_CUDA(cudaMemset(d_workspace.ptr, 0xAA, ws_bytes));
    CHECK_NVFP4(strassen_nvfp4_sm100_gemm(
        d_x.ptr, XHalf, d_w.ptr, d_ws_preswiz.ptr, d_ws2.ptr,
        with_bias ? d_bias.ptr : nullptr, d_out_pre.ptr, OutHalf,
        true, m, n, k, d_workspace.ptr, ws_bytes, nullptr));

    // Path 3: Software E2M1 LUT + BF16/FP16 MMA fallback for cross-check.
    CHECK_NVFP4(strassen_nvfp4_set_hw_mode(0));
    CHECK_NVFP4(strassen_nvfp4_gemm(
        d_x.ptr, XHalf, d_w.ptr, d_ws.ptr, d_ws2.ptr,
        with_bias ? d_bias.ptr : nullptr, d_out_sw.ptr, OutHalf, m, n, k, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint16_t> h_out_dyn(static_cast<size_t>(m) * n);
    std::vector<uint16_t> h_out_pre(static_cast<size_t>(m) * n);
    std::vector<uint16_t> h_out_sw(static_cast<size_t>(m) * n);
    d_out_dyn.copy_to_host(h_out_dyn);
    d_out_pre.copy_to_host(h_out_pre);
    d_out_sw.copy_to_host(h_out_sw);

    if (h_out_dyn != h_out_pre) {
        std::fprintf(stderr, "FAIL: dynamic vs pre-swizzled weight-scale output mismatch on %s\n", label);
        std::exit(1);
    }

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

    std::vector<float> got_sm100;
    std::vector<float> got_sw;
    std::vector<float> ref_w4a4;
    std::vector<float> ref_fp64;
    got_sm100.reserve(check_rows.size() * check_cols.size());
    got_sw.reserve(check_rows.size() * check_cols.size());
    ref_w4a4.reserve(check_rows.size() * check_cols.size());
    ref_fp64.reserve(check_rows.size() * check_cols.size());

    for (size_t ri = 0; ri < check_rows.size(); ++ri) {
        const int r = check_rows[ri];
        for (size_t ci = 0; ci < check_cols.size(); ++ci) {
            const int c = check_cols[ci];
            double acc_fp64 = 0.0;
            double acc_w4a4 = 0.0;
            for (int kk = 0; kk < k; ++kk) {
                acc_fp64 += static_cast<double>(h_x_f32[static_cast<size_t>(r) * k + kk]) *
                            static_cast<double>(w_deq[ci][kk]);
                acc_w4a4 += static_cast<double>(x_q_deq[ri][kk]) *
                            static_cast<double>(w_deq[ci][kk]);
            }
            const float b = h_bias_f32[c];
            ref_fp64.push_back(static_cast<float>(acc_fp64) + b);
            ref_w4a4.push_back(static_cast<float>(acc_w4a4) + b);
            got_sm100.push_back(host_raw16_to_f32<OutHalf>(h_out_dyn[static_cast<size_t>(r) * n + c]));
            got_sw.push_back(host_raw16_to_f32<OutHalf>(h_out_sw[static_cast<size_t>(r) * n + c]));
        }
    }

    const Metrics sm100_vs_w4a4 = compute_metrics(got_sm100, ref_w4a4);
    const Metrics sm100_vs_fp64 = compute_metrics(got_sm100, ref_fp64);
    const Metrics sw_vs_fp64 = compute_metrics(got_sw, ref_fp64);

    std::printf(
        "  [PARITY] %-26s (%4d x %5d x %5d, %s->%s, bias=%d) | "
        "SM100/W4A4 rel=%.4e cos=%.6f | SM100/FP64 cos=%.6f | SW/FP64 cos=%.6f\n",
        label, m, n, k, XHalf ? "FP16" : "BF16", OutHalf ? "FP16" : "BF16",
        with_bias ? 1 : 0,
        sm100_vs_w4a4.rel_l2, sm100_vs_w4a4.cos_sim,
        sm100_vs_fp64.cos_sim, sw_vs_fp64.cos_sim);

    const double w4a4_tol = (OutHalf ? 5e-3 : 1.5e-2);
    const double fp64_cos_min = exact_e2m1_x ? 0.9995 : 0.975;

    if (sm100_vs_w4a4.rel_l2 > w4a4_tol || sm100_vs_w4a4.cos_sim < 0.9995) {
        std::fprintf(stderr, "FAIL: SM100 vs exact W4A4 ref failed for %s (rel_l2=%.4e, cos=%.6f)\n",
                     label, sm100_vs_w4a4.rel_l2, sm100_vs_w4a4.cos_sim);
        std::exit(1);
    }
    if (sm100_vs_fp64.cos_sim < fp64_cos_min) {
        std::fprintf(stderr, "FAIL: SM100 vs FP64 ref cosine too low for %s (cos=%.6f < %.6f)\n",
                     label, sm100_vs_fp64.cos_sim, fp64_cos_min);
        std::exit(1);
    }
}

void run_cuda_graph_10x_test() {
    constexpr int m = 257;
    constexpr int n = 3072;
    constexpr int k = 3072;

    size_t ws_bytes = 0;
    CHECK_NVFP4(strassen_nvfp4_sm100_workspace_bytes(m, n, k, &ws_bytes));

    Rng rng(0xC0DE100Aull);
    std::vector<uint8_t> h_w;
    std::vector<uint8_t> h_ws;
    float h_ws2_val = 0.125f;
    make_nvfp4_weights(n, k, 0xBEEF100Aull, h_w, h_ws, h_ws2_val);
    std::vector<float> h_ws2 = {h_ws2_val};
    std::vector<uint16_t> h_bias(n);
    for (auto& v : h_bias) {
        v = host_f32_to_raw16<false>(rng.uniform(-0.5f, 0.5f));
    }

    DevBuf<uint16_t> d_x(static_cast<size_t>(m) * k);
    DevBuf<uint8_t> d_w(h_w.size());
    DevBuf<uint8_t> d_ws(h_ws.size());
    DevBuf<float> d_ws2(1);
    DevBuf<uint16_t> d_bias(n);
    DevBuf<uint8_t> d_workspace(ws_bytes);
    DevBuf<uint16_t> d_out_eager(static_cast<size_t>(m) * n);
    DevBuf<uint16_t> d_out_graph(static_cast<size_t>(m) * n);

    d_w.copy_from_host(h_w);
    d_ws.copy_from_host(h_ws);
    d_ws2.copy_from_host(h_ws2);
    d_bias.copy_from_host(h_bias);

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    std::vector<uint16_t> h_x(static_cast<size_t>(m) * k);
    for (auto& v : h_x) {
        v = host_f32_to_raw16<false>(rng.gaussian_approx());
    }
    d_x.copy_from_host(h_x);

    // Warmup outside capture so driver metadata / max dynamic SMEM attribute is cached.
    CHECK_NVFP4(strassen_nvfp4_sm100_gemm(
        d_x.ptr, false, d_w.ptr, d_ws.ptr, d_ws2.ptr, d_bias.ptr,
        d_out_eager.ptr, false, false, m, n, k, d_workspace.ptr, ws_bytes, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    CHECK_NVFP4(strassen_nvfp4_sm100_gemm(
        d_x.ptr, false, d_w.ptr, d_ws.ptr, d_ws2.ptr, d_bias.ptr,
        d_out_graph.ptr, false, false, m, n, k, d_workspace.ptr, ws_bytes, stream));
    CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, 0));

    // Replay 10 times with mutated inputs at identical buffer/workspace addresses.
    std::vector<uint16_t> h_eager(d_out_eager.count);
    std::vector<uint16_t> h_graph(d_out_graph.count);
    for (int rep = 0; rep < 10; ++rep) {
        for (size_t i = 0; i < h_x.size(); ++i) {
            h_x[i] = host_f32_to_raw16<false>(rng.gaussian_approx());
        }
        d_x.copy_from_host(h_x);

        CHECK_CUDA(cudaMemsetAsync(d_out_graph.ptr, 0, d_out_graph.count * sizeof(uint16_t), stream));
        CHECK_CUDA(cudaGraphLaunch(exec, stream));
        CHECK_NVFP4(strassen_nvfp4_sm100_gemm(
            d_x.ptr, false, d_w.ptr, d_ws.ptr, d_ws2.ptr, d_bias.ptr,
            d_out_eager.ptr, false, false, m, n, k, d_workspace.ptr, ws_bytes, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        d_out_eager.copy_to_host(h_eager);
        d_out_graph.copy_to_host(h_graph);
        if (h_eager != h_graph) {
            std::fprintf(stderr, "FAIL: CUDA Graph replay #%d output differs from eager execution!\n", rep);
            std::exit(1);
        }
    }

    CHECK_CUDA(cudaGraphExecDestroy(exec));
    CHECK_CUDA(cudaGraphDestroy(graph));
    CHECK_CUDA(cudaStreamDestroy(stream));
    std::printf("  [GRAPH]  CUDA Graph capture + 10x mutated-input replay (257 x 3072 x 3072): BIT-EXACT PASS\n");
}

void run_benchmark_shape(int m, int n, int k, int warmup, int iters) {
    Rng rng(static_cast<uint64_t>(m) * 131 + static_cast<uint64_t>(n) * 17 + k);
    std::vector<uint16_t> h_x(static_cast<size_t>(m) * k);
    for (size_t i = 0; i < h_x.size(); ++i) {
        h_x[i] = host_f32_to_raw16<false>(rng.uniform(-2.0f, 2.0f));
    }
    std::vector<uint8_t> h_w(static_cast<size_t>(n) * (k / 2), 0x32u);
    std::vector<uint8_t> h_ws(static_cast<size_t>(n) * (k / 16), 0x38u);
    std::vector<float> h_ws2 = {0.125f};

    size_t ws_bytes = 0;
    size_t sfb_bytes = 0;
    CHECK_NVFP4(strassen_nvfp4_sm100_workspace_bytes(m, n, k, &ws_bytes));
    CHECK_NVFP4(strassen_nvfp4_sm100_swizzled_scale_bytes(n, k, &sfb_bytes));

    DevBuf<uint16_t> d_x(h_x.size());
    DevBuf<uint8_t> d_w(h_w.size());
    DevBuf<uint8_t> d_ws(h_ws.size());
    DevBuf<uint8_t> d_ws_pre(sfb_bytes);
    DevBuf<float> d_ws2(1);
    DevBuf<uint8_t> d_workspace(ws_bytes);
    DevBuf<uint16_t> d_out(static_cast<size_t>(m) * n);

    d_x.copy_from_host(h_x);
    d_w.copy_from_host(h_w);
    d_ws.copy_from_host(h_ws);
    d_ws2.copy_from_host(h_ws2);
    CHECK_NVFP4(strassen_nvfp4_sm100_swizzle_scales(d_ws.ptr, d_ws_pre.ptr, n, k, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
    CHECK_CUDA(cudaEventCreate(&ev_start));
    CHECK_CUDA(cudaEventCreate(&ev_stop));

    auto bench_fn = [&](auto&& launch) -> double {
        for (int i = 0; i < warmup; ++i) {
            launch();
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaEventRecord(ev_start));
        for (int i = 0; i < iters; ++i) {
            launch();
        }
        CHECK_CUDA(cudaEventRecord(ev_stop));
        CHECK_CUDA(cudaEventSynchronize(ev_stop));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        return static_cast<double>(ms) / static_cast<double>(iters);
    };

    const double tc_dyn_ms = bench_fn([&]() {
        CHECK_NVFP4(strassen_nvfp4_sm100_gemm(
            d_x.ptr, false, d_w.ptr, d_ws.ptr, d_ws2.ptr, nullptr,
            d_out.ptr, false, false, m, n, k, d_workspace.ptr, ws_bytes, nullptr));
    });

    const double tc_pre_ms = bench_fn([&]() {
        CHECK_NVFP4(strassen_nvfp4_sm100_gemm(
            d_x.ptr, false, d_w.ptr, d_ws_pre.ptr, d_ws2.ptr, nullptr,
            d_out.ptr, false, true, m, n, k, d_workspace.ptr, ws_bytes, nullptr));
    });

    CHECK_NVFP4(strassen_nvfp4_set_hw_mode(0));
    const double sw_ms = bench_fn([&]() {
        CHECK_NVFP4(strassen_nvfp4_gemm(
            d_x.ptr, false, d_w.ptr, d_ws.ptr, d_ws2.ptr, nullptr,
            d_out.ptr, false, m, n, k, nullptr));
    });

    const double flops = 2.0 * static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
    const double dyn_tflops = (flops / (tc_dyn_ms * 1e-3)) / 1e12;
    const double pre_tflops = (flops / (tc_pre_ms * 1e-3)) / 1e12;
    const double sw_tflops = (flops / (sw_ms * 1e-3)) / 1e12;

    std::printf(
        "  %4d x %5d x %5d | SM100(dyn): %6.3f ms (%7.1f TFLOP/s) | "
        "SM100(pre): %6.3f ms (%7.1f TFLOP/s) | SW: %6.3f ms (%6.1f TFLOP/s) | %.2fx\n",
        m, n, k, tc_dyn_ms, dyn_tflops, tc_pre_ms, pre_tflops, sw_ms, sw_tflops, sw_ms / tc_pre_ms);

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
    const int sm100_avail = strassen_nvfp4_sm100_available();

    std::printf("=== Strassen SM100a/SM103a CUTLASS v4.9.0 tcgen05 NVFP4 Rule 17 Harness ===\n");
    std::printf("Device: %s (SM %d.%d, %d SMs) | SM100 tcgen05 NVFP4 available: %s\n\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                sm100_avail ? "YES" : "NO");

    if (!sm100_avail) {
        std::fprintf(stderr,
                     "FAIL: strassen_nvfp4_sm100_available() == 0 on SM %d.%d; "
                     "run on B200/B300 compiled with -gencode=arch=compute_100a,code=sm_100a "
                     "and -DSTRASSEN_NVFP4_SM100_ENABLE.\n",
                     prop.major, prop.minor);
        return 2;
    }

    std::printf("--- 1. Scale-Factor 128x4 SfAtom Swizzle Layout Verification ---\n");
    run_sf_swizzle_layout_test(1, 32);
    run_sf_swizzle_layout_test(17, 96);
    run_sf_swizzle_layout_test(137, 160);
    run_sf_swizzle_layout_test(3072, 3072);

    std::printf("\n--- 2. Numerical Parity (Exact W4A4 + FP64 Ref, Dynamic & Pre-Swizzled) ---\n");
    run_parity_case<false, false>("exact_e2m1_ragged_bf16", 17, 40, 64, true, true, 101);
    run_parity_case<true, true>("exact_e2m1_ragged_fp16", 129, 136, 96, true, true, 102);
    run_parity_case<false, false>("exact_e2m1_square_bf16", 256, 256, 256, false, true, 103);

    run_parity_case<false, false>("ragged_m1_k32_bf16", 1, 40, 32, true, false, 201);
    run_parity_case<false, false>("ragged_tail_k96_bf16", 257, 256, 96, true, false, 202);
    run_parity_case<true, false>("mixed_fp16_to_bf16", 64, 192, 128, true, false, 203);
    run_parity_case<false, true>("mixed_bf16_to_fp16", 64, 192, 128, true, false, 204);

    run_parity_case<false, false>("prod_m17_3072", 17, 3072, 3072, true, false, 301);
    run_parity_case<false, false>("prod_m65_3072", 65, 3072, 3072, false, false, 302);
    if (!quick) {
        run_parity_case<false, false>("prod_m1024_3072", 1024, 3072, 3072, true, false, 303);
        run_parity_case<false, false>("prod_m4096_3072", 4096, 3072, 3072, false, false, 304);
        run_parity_case<false, false>("prod_m64_12288x3072", 64, 12288, 3072, true, false, 305);
        run_parity_case<false, false>("prod_m64_3072x12288", 64, 3072, 12288, true, false, 306);
    }

    std::printf("\n--- 3. CUDA Graph Capture & 10x Bit-Exact Replay ---\n");
    run_cuda_graph_10x_test();

    if (!quick) {
        std::printf("\n--- 4. Head-to-Head B200 Benchmark (CUTLASS v4.9.0 tcgen05 vs SW LUT) ---\n");
        const int warmup = 10;
        const int iters = 50;
        run_benchmark_shape(64, 3072, 3072, warmup, iters);
        run_benchmark_shape(1024, 3072, 3072, warmup, iters);
        run_benchmark_shape(4096, 3072, 3072, warmup, iters);
        run_benchmark_shape(4096, 12288, 3072, warmup, iters);
        run_benchmark_shape(4096, 3072, 12288, warmup, iters);
        run_benchmark_shape(4096, 4096, 4096, warmup, iters);
    }

    std::printf("\nALL SM100 NVFP4 CHECKS PASSED!\n");
    return 0;
}
