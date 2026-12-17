// SPDX-License-Identifier: Apache-2.0
// Standalone Rule 17 verification & benchmark harness for `crates/strassen/csrc/strassen_lora_bake.cu`.
//
// Compile & verify 0 register spills across all 5 SMs:
//   for sm in sm_86 sm_89 sm_90 sm_100a sm_120a; do
//     nvcc -std=c++20 -O3 -arch=$sm --ptxas-options=-v -c crates/strassen/csrc/strassen_lora_bake.cu -o /tmp/lora_bake_$sm.o
//   done
//
// Run full Rule 17 numerical parity + determinism + CUDA Graph + H3/FLUX.2 benchmark on RTX 5090:
//   nvcc -std=c++20 -O3 -arch=sm_120a --ptxas-options=-v -DSTRASSEN_BENCH_CUBLAS \
//     crates/strassen/tests/lora_bake_bench.cu crates/strassen/csrc/strassen_lora_bake.cu \
//     -lcublas -o /tmp/lora_bake_bench && /tmp/lora_bake_bench
//
// Run compute-sanitizer racecheck / memcheck:
//   compute-sanitizer --tool memcheck --error-exitcode=1 /tmp/lora_bake_bench --quick
//   compute-sanitizer --tool racecheck --error-exitcode=1 /tmp/lora_bake_bench --quick

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#ifdef STRASSEN_BENCH_CUBLAS
#include <cublas_v2.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <utility>
#include <vector>

extern "C" {

enum StrassenBakeRounding : int32_t {
    STRASSEN_BAKE_ROUND_NEAREST    = 0,
    STRASSEN_BAKE_ROUND_FEEDBACK   = 1,
    STRASSEN_BAKE_ROUND_STOCHASTIC = 2,
};

enum StrassenBakeGrid : int32_t {
    STRASSEN_BAKE_GRID_REFIT = 0,
    STRASSEN_BAKE_GRID_KEEP  = 1,
};

struct StrassenLoraBakeDelta {
    const float* up;
    const float* down;
    int32_t rank;
    float alpha;

    const float* lokr_w1;
    const float* lokr_w2;
    const int32_t* lokr_row_idx;
    int32_t lokr_w1_rows;
    int32_t lokr_w1_cols;
    int32_t lokr_w2_rows;
    int32_t lokr_w2_cols;
    float lokr_scale;

    const void* dense_delta;
    int32_t dense_delta_is_bf16;
    float dense_scale;

    const float* row_gain;

    int32_t rounding_mode;
    int32_t grid_mode;
    uint32_t seed;
};

int strassen_lora_bake_fp8_rowwise(
    const uint8_t* src_weight,
    const float* src_scale,
    uint8_t* dst_weight,
    float* dst_scale,
    int32_t rows,
    int32_t cols,
    const StrassenLoraBakeDelta* delta,
    cudaStream_t stream);

int strassen_lora_bake_int8_convrot(
    const int8_t* src_weight,
    const float* src_scale,
    int8_t* dst_weight,
    float* dst_scale,
    int32_t rows,
    int32_t cols,
    const StrassenLoraBakeDelta* delta,
    cudaStream_t stream);

int strassen_lora_bake_nvfp4(
    const uint8_t* src_weight,
    const uint8_t* src_scale,
    const float* src_scale_2,
    uint8_t* dst_weight,
    uint8_t* dst_scale,
    float* dst_scale_2,
    float* global_amax_scratch,
    int32_t rows,
    int32_t cols,
    const StrassenLoraBakeDelta* delta,
    cudaStream_t stream);

int strassen_lokr_expand_chunk(
    const float* w1,
    const float* w2,
    const int32_t* row_indices,
    void* out,
    int32_t out_is_bf16,
    int32_t accumulate,
    int32_t row_start,
    int32_t chunk_rows,
    int32_t w1_rows,
    int32_t w1_cols,
    int32_t w2_rows,
    int32_t w2_cols,
    float scale,
    cudaStream_t stream);

}  // extern "C"

namespace {

void check_cuda(int rc, const char* what) {
    if (rc != static_cast<int>(cudaSuccess)) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what,
                     cudaGetErrorString(static_cast<cudaError_t>(rc)));
        std::exit(1);
    }
}

void require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;

    explicit DevBuf(size_t n) : count(n) {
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

    void upload(const std::vector<T>& host) {
        require(host.size() == count, "upload size mismatch");
        if (count > 0) {
            check_cuda(cudaMemcpy(ptr, host.data(), count * sizeof(T), cudaMemcpyHostToDevice),
                       "H2D");
        }
    }
    std::vector<T> download() const {
        std::vector<T> out(count);
        if (count > 0) {
            check_cuda(cudaMemcpy(out.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost),
                       "D2H");
        }
        return out;
    }
};

// Deterministic host PRNG (SplitMix64) for reproducible test inputs.
struct HostRng {
    uint64_t state;
    explicit HostRng(uint64_t seed) : state(seed) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31u);
    }
    float uniform(float lo, float hi) {
        const double u = static_cast<double>(next_u64() >> 11u) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + (hi - lo) * u);
    }
};

// ----------------------------------------------------------------------------
// Exact CPU Reference Codecs (FP64 / exact table lookup, matching lora_bake.py)
// ----------------------------------------------------------------------------

double ref_e4m3_mag(int code) {
    if (code >= 127) return 448.0;
    const int exp = code >> 3;
    const int man = code & 7;
    if (exp == 0) return static_cast<double>(man) * std::ldexp(1.0, -9);
    return (1.0 + static_cast<double>(man) / 8.0) * std::ldexp(1.0, exp - 7);
}

double ref_decode_e4m3(uint8_t b) {
    const double m = ref_e4m3_mag(b & 0x7F);
    return (b & 0x80) ? -m : m;
}

uint8_t ref_encode_e4m3_nearest(double val) {
    const uint8_t sign = (val < 0.0) ? 0x80u : 0x00u;
    const double mag = std::min(std::abs(val), 448.0);
    int best = 0;
    double best_err = std::abs(mag - ref_e4m3_mag(0));
    for (int c = 1; c <= 126; ++c) {
        const double err = std::abs(mag - ref_e4m3_mag(c));
        if (err < best_err || (err == best_err && (c % 2 == 0))) {
            best = c;
            best_err = err;
        }
    }
    return static_cast<uint8_t>(sign | best);
}

uint8_t ref_e4m3_at_least(double need) {
    if (!(need > 0.0)) return 0;
    for (int c = 0; c <= 126; ++c) {
        if (ref_e4m3_mag(c) >= need) return static_cast<uint8_t>(c);
    }
    return 126;
}

constexpr double kRefE2m1[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};

double ref_decode_e2m1(uint32_t nib) {
    const double m = kRefE2m1[nib & 7u];
    return (nib & 8u) ? -m : m;
}

uint32_t ref_encode_e2m1_nearest(double val, bool preserve_neg_zero) {
    const double mag = std::min(std::abs(val), 6.0);
    int best = 0;
    double best_err = std::abs(mag - kRefE2m1[0]);
    for (int c = 1; c <= 7; ++c) {
        const double err = std::abs(mag - kRefE2m1[c]);
        if (err < best_err || (err == best_err && (c % 2 == 0))) {
            best = c;
            best_err = err;
        }
    }
    const bool neg = (val == 0.0) ? preserve_neg_zero : std::signbit(val);
    return static_cast<uint32_t>(best) | (neg ? 8u : 0u);
}

// Verbatim regular Hadamard-256 (`H4 ⊗ H4 ⊗ H4 ⊗ H4 / 16`) in FP64.
void ref_hadamard256_row_f64(std::vector<double>& row) {
    require(row.size() % 256 == 0, "hadamard256 requires cols % 256 == 0");
    for (size_t base = 0; base < row.size(); base += 256) {
        for (int stage = 0; stage < 4; ++stage) {
            const size_t stride = size_t{1} << (2 * stage);
            const size_t group = stride * 4;
            for (size_t g = 0; g < 256; g += group) {
                for (size_t o = 0; o < stride; ++o) {
                    const size_t i0 = base + g + o;
                    const size_t i1 = i0 + stride;
                    const size_t i2 = i0 + 2 * stride;
                    const size_t i3 = i0 + 3 * stride;
                    const double a = row[i0], b = row[i1], c = row[i2], d = row[i3];
                    row[i0] = a + b + c - d;
                    row[i1] = a + b - c + d;
                    row[i2] = a - b + c + d;
                    row[i3] = -a + b + c + d;
                }
            }
        }
        for (size_t j = 0; j < 256; ++j) {
            row[base + j] *= 0.0625;
        }
    }
}

StrassenLoraBakeDelta empty_delta(int32_t rounding, int32_t grid, uint32_t seed = 42u) {
    StrassenLoraBakeDelta d{};
    d.alpha = 1.0f;
    d.lokr_scale = 1.0f;
    d.dense_scale = 1.0f;
    d.rounding_mode = rounding;
    d.grid_mode = grid;
    d.seed = seed;
    return d;
}

// ============================================================================
// Test 1: Verbatim `lora_bake.py::probe` exact-grid tests for all 3 formats
// ============================================================================

void test_verbatim_probe() {
    constexpr int rows = 70, cols = 96, rank = 24;
    std::vector<float> h_up(rows * rank);
    for (int r = 0; r < rows; ++r) {
        const float v = (r % 2 == 0) ? (1.0f / 32.0f) : (-1.0f / 32.0f);
        for (int k = 0; k < rank; ++k) h_up[r * rank + k] = v;
    }
    std::vector<float> h_down(rank * cols, 1.0f);
    DevBuf<float> d_up(h_up.size()), d_down(h_down.size());
    d_up.upload(h_up);
    d_down.upload(h_down);

    // 1a. fp8.rowwise: 0.5 * 0.5 + 24 * +-1/32 = 1.0 or -0.5
    {
        const uint8_t code_05 = ref_encode_e4m3_nearest(0.5);
        std::vector<uint8_t> h_w(rows * cols, code_05);
        std::vector<float> h_s(rows, 0.5f);
        DevBuf<uint8_t> d_src_w(h_w.size()), d_dst_w(h_w.size());
        DevBuf<float> d_src_s(rows), d_dst_s(rows);
        d_src_w.upload(h_w);
        d_src_s.upload(h_s);

        for (int rmode : {STRASSEN_BAKE_ROUND_NEAREST, STRASSEN_BAKE_ROUND_FEEDBACK,
                          STRASSEN_BAKE_ROUND_STOCHASTIC}) {
            auto delta = empty_delta(rmode, STRASSEN_BAKE_GRID_KEEP, 7u);
            delta.up = d_up.ptr;
            delta.down = d_down.ptr;
            delta.rank = rank;
            check_cuda(strassen_lora_bake_fp8_rowwise(
                           d_src_w.ptr, d_src_s.ptr, d_dst_w.ptr, d_dst_s.ptr, rows, cols, &delta,
                           nullptr),
                       "probe fp8.rowwise");
            check_cuda(cudaDeviceSynchronize(), "sync");
            auto got_w = d_dst_w.download();
            auto got_s = d_dst_s.download();
            for (int r = 0; r < rows; ++r) {
                const double want = (r % 2 == 0) ? 1.0 : -0.5;
                for (int c = 0; c < cols; ++c) {
                    const double got = ref_decode_e4m3(got_w[r * cols + c]) * got_s[r];
                    require(got == want, "probe fp8.rowwise exact grid mismatch");
                }
            }
            // Verify out-of-place left base untouched.
            require(d_src_w.download() == h_w, "probe fp8.rowwise mutated src_weight");
            require(d_src_s.download() == h_s, "probe fp8.rowwise mutated src_scale");
        }
    }

    // 1b. nvfp4: 0x11 nibbles (0.5) * 0.5 block scale * 1.0 scale_2 + 24 * +-1/32 = 1.0 or -0.5
    {
        const uint8_t sc_05 = ref_encode_e4m3_nearest(0.5);
        std::vector<uint8_t> h_w(rows * (cols / 2), 0x11u);
        std::vector<uint8_t> h_s(rows * (cols / 16), sc_05);
        std::vector<float> h_s2(1, 1.0f);
        DevBuf<uint8_t> d_src_w(h_w.size()), d_dst_w(h_w.size());
        DevBuf<uint8_t> d_src_s(h_s.size()), d_dst_s(h_s.size());
        DevBuf<float> d_src_s2(1), d_dst_s2(1);
        d_src_w.upload(h_w);
        d_src_s.upload(h_s);
        d_src_s2.upload(h_s2);

        for (int rmode : {STRASSEN_BAKE_ROUND_NEAREST, STRASSEN_BAKE_ROUND_FEEDBACK,
                          STRASSEN_BAKE_ROUND_STOCHASTIC}) {
            auto delta = empty_delta(rmode, STRASSEN_BAKE_GRID_KEEP, 11u);
            delta.up = d_up.ptr;
            delta.down = d_down.ptr;
            delta.rank = rank;
            check_cuda(strassen_lora_bake_nvfp4(
                           d_src_w.ptr, d_src_s.ptr, d_src_s2.ptr, d_dst_w.ptr, d_dst_s.ptr,
                           d_dst_s2.ptr, nullptr, rows, cols, &delta, nullptr),
                       "probe nvfp4");
            check_cuda(cudaDeviceSynchronize(), "sync");
            auto got_w = d_dst_w.download();
            auto got_s = d_dst_s.download();
            auto got_s2 = d_dst_s2.download();
            require(got_s2[0] == 1.0f, "probe nvfp4 scale_2 changed in KEEP mode");
            for (int r = 0; r < rows; ++r) {
                const double want = (r % 2 == 0) ? 1.0 : -0.5;
                for (int c = 0; c < cols; ++c) {
                    const uint8_t byte = got_w[r * (cols / 2) + (c / 2)];
                    const uint32_t nib = (c % 2 == 0) ? (byte & 0x0Fu) : (byte >> 4u);
                    const double sc = ref_decode_e4m3(got_s[r * (cols / 16) + (c / 16)]);
                    const double got = ref_decode_e2m1(nib) * sc * got_s2[0];
                    require(got == want, "probe nvfp4 exact grid mismatch");
                }
            }
            require(d_src_w.download() == h_w, "probe nvfp4 mutated src_weight");
            require(d_src_s.download() == h_s, "probe nvfp4 mutated src_scale");
        }
    }

    // 1c. int8.convrot: constant-row regular Hadamard invariant (`lora_bake.py` lines 881-887)
    //     2 + 24 * (+-1/48) / 0.5 = 3 or 1
    {
        constexpr int i_cols = 256;
        std::vector<int8_t> h_w(rows * i_cols, 2);
        std::vector<float> h_s(rows, 0.5f);
        std::vector<float> h_i_up(rows * rank);
        for (int r = 0; r < rows; ++r) {
            const float v = (r % 2 == 0) ? (1.0f / 48.0f) : (-1.0f / 48.0f);
            for (int k = 0; k < rank; ++k) h_i_up[r * rank + k] = v;
        }
        std::vector<float> h_i_down(rank * i_cols, 1.0f);
        DevBuf<int8_t> d_src_w(h_w.size()), d_dst_w(h_w.size());
        DevBuf<float> d_src_s(rows), d_dst_s(rows), d_i_up(h_i_up.size()), d_i_down(h_i_down.size());
        d_src_w.upload(h_w);
        d_src_s.upload(h_s);
        d_i_up.upload(h_i_up);
        d_i_down.upload(h_i_down);

        for (int rmode : {STRASSEN_BAKE_ROUND_NEAREST, STRASSEN_BAKE_ROUND_FEEDBACK,
                          STRASSEN_BAKE_ROUND_STOCHASTIC}) {
            auto delta = empty_delta(rmode, STRASSEN_BAKE_GRID_KEEP, 13u);
            delta.up = d_i_up.ptr;
            delta.down = d_i_down.ptr;
            delta.rank = rank;
            check_cuda(strassen_lora_bake_int8_convrot(
                           d_src_w.ptr, d_src_s.ptr, d_dst_w.ptr, d_dst_s.ptr, rows, i_cols, &delta,
                           nullptr),
                       "probe int8.convrot");
            check_cuda(cudaDeviceSynchronize(), "sync");
            auto got_w = d_dst_w.download();
            for (int r = 0; r < rows; ++r) {
                const int8_t want = (r % 2 == 0) ? 3 : 1;
                for (int c = 0; c < i_cols; ++c) {
                    require(got_w[r * i_cols + c] == want, "probe int8.convrot exact grid mismatch");
                }
            }
            require(d_src_w.download() == h_w, "probe int8.convrot mutated src_weight");
        }
    }

    std::printf("[PASS] verbatim lora_bake.py::probe exact grid (fp8.rowwise, int8.convrot, nvfp4)\n");
}

// ============================================================================
// Test 2: FP8 Rowwise parity vs FP64 CPU reference (ragged shapes, tiny deltas,
//         32-col error feedback, multi-LoRA, LoKr + row_indices, DoRA gain)
// ============================================================================

void test_fp8_rowwise_parity() {
    HostRng rng(1001);
    const std::pair<int, int> shapes[] = {{17, 53}, {33, 1057}, {64, 256}, {128, 512}};
    for (auto [rows, cols] : shapes) {
        const int rank = 16;
        std::vector<uint8_t> h_w(rows * cols);
        std::vector<float> h_s(rows);
        std::vector<float> h_up(rows * rank), h_down(rank * cols);
        for (int r = 0; r < rows; ++r) {
            h_s[r] = rng.uniform(0.002f, 0.02f);
            for (int c = 0; c < cols; ++c) {
                h_w[r * cols + c] = ref_encode_e4m3_nearest(rng.uniform(-350.0f, 350.0f));
            }
        }
        for (float& v : h_up) v = rng.uniform(-0.15f, 0.15f);
        for (float& v : h_down) v = rng.uniform(-0.15f, 0.15f);

        DevBuf<uint8_t> d_sw(h_w.size()), d_dw(h_w.size()), d_ipw(h_w.size());
        DevBuf<float> d_ss(rows), d_ds(rows), d_ips(rows);
        DevBuf<float> d_up(h_up.size()), d_down(h_down.size());
        d_sw.upload(h_w);
        d_ss.upload(h_s);
        d_ipw.upload(h_w);
        d_ips.upload(h_s);
        d_up.upload(h_up);
        d_down.upload(h_down);

        auto delta = empty_delta(STRASSEN_BAKE_ROUND_FEEDBACK, STRASSEN_BAKE_GRID_REFIT, 99u);
        delta.up = d_up.ptr;
        delta.down = d_down.ptr;
        delta.rank = rank;
        delta.alpha = 0.75f;

        check_cuda(strassen_lora_bake_fp8_rowwise(
                       d_sw.ptr, d_ss.ptr, d_dw.ptr, d_ds.ptr, rows, cols, &delta, nullptr),
                   "fp8 refit+feedback oop");
        check_cuda(strassen_lora_bake_fp8_rowwise(
                       d_ipw.ptr, d_ips.ptr, d_ipw.ptr, d_ips.ptr, rows, cols, &delta, nullptr),
                   "fp8 refit+feedback inplace");
        check_cuda(cudaDeviceSynchronize(), "sync");

        auto got_w = d_dw.download();
        auto got_s = d_ds.download();
        require(got_w == d_ipw.download(), "fp8 inplace != out-of-place weight");
        require(got_s == d_ips.download(), "fp8 inplace != out-of-place scale");
        require(d_sw.download() == h_w, "fp8 out-of-place mutated base weight");

        // Compare against exact FP64 CPU reference.
        int byte_mismatches = 0;
        double max_scale_rel = 0.0;
        double delta_energy = 0.0, kept_dot = 0.0, err_energy = 0.0, weight_energy = 0.0;
        for (int r = 0; r < rows; ++r) {
            std::vector<double> target(cols), base(cols), drow(cols);
            double amax = 0.0;
            for (int c = 0; c < cols; ++c) {
                base[c] = ref_decode_e4m3(h_w[r * cols + c]) * static_cast<double>(h_s[r]);
                double acc = 0.0;
                for (int k = 0; k < rank; ++k) {
                    acc += static_cast<double>(h_up[r * rank + k]) *
                           static_cast<double>(h_down[k * cols + c]);
                }
                drow[c] = acc * 0.75;
                target[c] = base[c] + drow[c];
                amax = std::max(amax, std::abs(target[c]));
            }
            const double ref_scale = std::max(amax / 448.0, 1e-12);
            max_scale_rel = std::max(max_scale_rel,
                                     std::abs(got_s[r] - ref_scale) / std::max(ref_scale, 1e-12));
            for (int run = 0; run < cols; run += 32) {
                const int rlen = std::min(32, cols - run);
                double carry = 0.0;
                for (int k = 0; k < rlen; ++k) {
                    const int c = run + k;
                    const double want = target[c] / ref_scale + carry;
                    const uint8_t ref_code = ref_encode_e4m3_nearest(want);
                    carry = want - ref_decode_e4m3(ref_code);
                    if (got_w[r * cols + c] != ref_code) ++byte_mismatches;
                    const double stored = ref_decode_e4m3(got_w[r * cols + c]) * got_s[r];
                    delta_energy += drow[c] * drow[c];
                    kept_dot += (stored - base[c]) * drow[c];
                    err_energy += (stored - target[c]) * (stored - target[c]);
                    weight_energy += target[c] * target[c];
                }
            }
        }
        const double retention = kept_dot / delta_energy;
        const double sqnr_db = 10.0 * std::log10(weight_energy / std::max(err_energy, 1e-30));
        require(max_scale_rel < 1e-5, "fp8 refit scale relative error too high");
        require(retention > 0.90, "fp8 feedback retention too low");
        require(sqnr_db > 28.0, "fp8 feedback SQNR too low");
        require(byte_mismatches <= std::max(2, (rows * cols) / 500),
                "fp8 refit+feedback byte mismatch rate exceeded tie-boundary tolerance");
    }

    // Tiny delta preservation test: delta ~ 0.15 * ULP (vanishes under NEAREST, preserved by FEEDBACK).
    {
        constexpr int rows = 32, cols = 512, rank = 8;
        const uint8_t code_16 = ref_encode_e4m3_nearest(16.0);  // step at 16.0 is 2.0 (half step = 1.0)
        std::vector<uint8_t> h_w(rows * cols, code_16);
        std::vector<float> h_s(rows, 1.0f);
        // Constant tiny positive delta = +0.30 (0.15 * step of 2.0 -> rounds back to 16 under NEAREST!)
        std::vector<float> h_up(rows * rank, 0.30f / static_cast<float>(rank));
        std::vector<float> h_down(rank * cols, 1.0f);

        DevBuf<uint8_t> d_sw(h_w.size()), d_w_near(h_w.size()), d_w_fb(h_w.size());
        DevBuf<float> d_ss(rows), d_s_near(rows), d_s_fb(rows);
        DevBuf<float> d_up(h_up.size()), d_down(h_down.size());
        d_sw.upload(h_w);
        d_ss.upload(h_s);
        d_up.upload(h_up);
        d_down.upload(h_down);

        auto d_near = empty_delta(STRASSEN_BAKE_ROUND_NEAREST, STRASSEN_BAKE_GRID_KEEP);
        d_near.up = d_up.ptr;
        d_near.down = d_down.ptr;
        d_near.rank = rank;
        auto d_fb = d_near;
        d_fb.rounding_mode = STRASSEN_BAKE_ROUND_FEEDBACK;

        check_cuda(strassen_lora_bake_fp8_rowwise(
                       d_sw.ptr, d_ss.ptr, d_w_near.ptr, d_s_near.ptr, rows, cols, &d_near, nullptr),
                   "fp8 tiny nearest");
        check_cuda(strassen_lora_bake_fp8_rowwise(
                       d_sw.ptr, d_ss.ptr, d_w_fb.ptr, d_s_fb.ptr, rows, cols, &d_fb, nullptr),
                   "fp8 tiny feedback");
        check_cuda(cudaDeviceSynchronize(), "sync");

        auto wn = d_w_near.download();
        auto wf = d_w_fb.download();
        double sum_near = 0.0, sum_fb = 0.0, sum_want = 0.0;
        for (int i = 0; i < rows * cols; ++i) {
            sum_near += ref_decode_e4m3(wn[i]) - 16.0;
            sum_fb += ref_decode_e4m3(wf[i]) - 16.0;
            sum_want += 0.30;
        }
        const double ret_near = sum_near / sum_want;
        const double ret_fb = sum_fb / sum_want;
        require(ret_near < 0.01, "expected NEAREST to lose sub-half-ULP delta");
        require(ret_fb > 0.80 && ret_fb < 1.20, "FEEDBACK failed to preserve tiny sub-half-ULP delta");
        std::printf("[PASS] fp8.rowwise tiny-delta preservation: NEAREST=%.3f vs FEEDBACK=%.3f\n",
                    ret_near, ret_fb);
    }

    // LoKr + row_indices + DoRA gain + strassen_lokr_expand_chunk parity.
    {
        constexpr int w1_r = 8, w1_c = 4, w2_r = 8, w2_c = 16;  // full kron is 64 x 64
        constexpr int rows = 32, cols = 64;
        std::vector<float> h_w1(w1_r * w1_c), h_w2(w2_r * w2_c), h_gain(rows);
        std::vector<int32_t> h_idx(rows);
        for (float& v : h_w1) v = rng.uniform(-0.5f, 0.5f);
        for (float& v : h_w2) v = rng.uniform(-0.5f, 0.5f);
        for (int r = 0; r < rows; ++r) {
            h_idx[r] = 63 - r;  // reversed slice
            h_gain[r] = rng.uniform(0.85f, 1.15f);
        }
        std::vector<uint8_t> h_w(rows * cols, ref_encode_e4m3_nearest(2.0));
        std::vector<float> h_s(rows, 0.5f);

        DevBuf<uint8_t> d_sw(h_w.size()), d_dw_lokr(h_w.size()), d_dw_dense(h_w.size());
        DevBuf<float> d_ss(rows), d_ds_lokr(rows), d_ds_dense(rows);
        DevBuf<float> d_w1(h_w1.size()), d_w2(h_w2.size()), d_gain(rows), d_dense(rows * cols);
        DevBuf<int32_t> d_idx(rows);
        d_sw.upload(h_w);
        d_ss.upload(h_s);
        d_w1.upload(h_w1);
        d_w2.upload(h_w2);
        d_gain.upload(h_gain);
        d_idx.upload(h_idx);

        // Expand chunk via strassen_lokr_expand_chunk (FP32) and verify fused LoKr == dense chunk!
        check_cuda(strassen_lokr_expand_chunk(
                       d_w1.ptr, d_w2.ptr, d_idx.ptr, d_dense.ptr, 0, 0, 0, rows, w1_r, w1_c, w2_r,
                       w2_c, 0.6f, nullptr),
                   "lokr_expand_chunk");

        auto dl = empty_delta(STRASSEN_BAKE_ROUND_FEEDBACK, STRASSEN_BAKE_GRID_REFIT);
        dl.lokr_w1 = d_w1.ptr;
        dl.lokr_w2 = d_w2.ptr;
        dl.lokr_row_idx = d_idx.ptr;
        dl.lokr_w1_rows = w1_r;
        dl.lokr_w1_cols = w1_c;
        dl.lokr_w2_rows = w2_r;
        dl.lokr_w2_cols = w2_c;
        dl.lokr_scale = 0.6f;
        dl.row_gain = d_gain.ptr;

        auto dd = empty_delta(STRASSEN_BAKE_ROUND_FEEDBACK, STRASSEN_BAKE_GRID_REFIT);
        dd.dense_delta = d_dense.ptr;
        dd.dense_delta_is_bf16 = 0;
        dd.dense_scale = 1.0f;
        dd.row_gain = d_gain.ptr;

        check_cuda(strassen_lora_bake_fp8_rowwise(
                       d_sw.ptr, d_ss.ptr, d_dw_lokr.ptr, d_ds_lokr.ptr, rows, cols, &dl, nullptr),
                   "fp8 fused lokr+dora");
        check_cuda(strassen_lora_bake_fp8_rowwise(
                       d_sw.ptr, d_ss.ptr, d_dw_dense.ptr, d_ds_dense.ptr, rows, cols, &dd, nullptr),
                   "fp8 dense chunk+dora");
        check_cuda(cudaDeviceSynchronize(), "sync");

        require(d_dw_lokr.download() == d_dw_dense.download(),
                "fused LoKr != expanded dense chunk (weight)");
        require(d_ds_lokr.download() == d_ds_dense.download(),
                "fused LoKr != expanded dense chunk (scale)");
    }

    std::printf("[PASS] fp8.rowwise parity (ragged shapes, feedback, LoKr, DoRA, oop/inplace)\n");
}

// ============================================================================
// Test 3: INT8 ConvRot-256 parity: rotated W_baked * rotated x == unrotated x * (W + dW)^T
// ============================================================================

void test_int8_convrot_parity() {
    HostRng rng(2002);
    for (int cols : {256, 512, 1536}) {
        const int rows = 48;
        const int rank = 16;
        const int batch_m = 6;

        // Build unrotated base weight W_unrot, rotate into regular-H256 basis, quantize to INT8.
        std::vector<double> w_unrot(rows * cols);
        std::vector<int8_t> h_w_rot(rows * cols);
        std::vector<float> h_s(rows);
        for (int r = 0; r < rows; ++r) {
            std::vector<double> row(cols);
            for (int c = 0; c < cols; ++c) {
                row[c] = rng.uniform(-1.0f, 1.0f);
                w_unrot[r * cols + c] = row[c];
            }
            ref_hadamard256_row_f64(row);
            double amax = 0.0;
            for (double v : row) amax = std::max(amax, std::abs(v));
            const double sc = std::max(amax / 127.0, 1e-12);
            h_s[r] = static_cast<float>(sc);
            for (int c = 0; c < cols; ++c) {
                h_w_rot[r * cols + c] = static_cast<int8_t>(
                    std::clamp(std::nearbyint(row[c] / sc), -127.0, 127.0));
            }
        }

        // Unrotated LoRA (up @ down) + unrotated LoKr (w1 ⊗ w2).
        std::vector<float> h_up(rows * rank), h_down(rank * cols);
        for (float& v : h_up) v = rng.uniform(-0.15f, 0.15f);
        for (float& v : h_down) v = rng.uniform(-0.15f, 0.15f);

        const int w1_r = 6, w1_c = 8, w2_r = 8, w2_c = cols / 8;
        std::vector<float> h_w1(w1_r * w1_c), h_w2(w2_r * w2_c);
        for (float& v : h_w1) v = rng.uniform(-0.1f, 0.1f);
        for (float& v : h_w2) v = rng.uniform(-0.1f, 0.1f);

        DevBuf<int8_t> d_sw(h_w_rot.size()), d_dw(h_w_rot.size()), d_ipw(h_w_rot.size());
        DevBuf<float> d_ss(rows), d_ds(rows), d_ips(rows);
        DevBuf<float> d_up(h_up.size()), d_down(h_down.size());
        DevBuf<float> d_w1(h_w1.size()), d_w2(h_w2.size());
        d_sw.upload(h_w_rot);
        d_ss.upload(h_s);
        d_ipw.upload(h_w_rot);
        d_ips.upload(h_s);
        d_up.upload(h_up);
        d_down.upload(h_down);
        d_w1.upload(h_w1);
        d_w2.upload(h_w2);

        auto delta = empty_delta(STRASSEN_BAKE_ROUND_FEEDBACK, STRASSEN_BAKE_GRID_REFIT, 123u);
        delta.up = d_up.ptr;
        delta.down = d_down.ptr;
        delta.rank = rank;
        delta.alpha = 0.8f;
        delta.lokr_w1 = d_w1.ptr;
        delta.lokr_w2 = d_w2.ptr;
        delta.lokr_w1_rows = w1_r;
        delta.lokr_w1_cols = w1_c;
        delta.lokr_w2_rows = w2_r;
        delta.lokr_w2_cols = w2_c;
        delta.lokr_scale = 0.5f;

        check_cuda(strassen_lora_bake_int8_convrot(
                       d_sw.ptr, d_ss.ptr, d_dw.ptr, d_ds.ptr, rows, cols, &delta, nullptr),
                   "int8.convrot oop");
        check_cuda(strassen_lora_bake_int8_convrot(
                       d_ipw.ptr, d_ips.ptr, d_ipw.ptr, d_ips.ptr, rows, cols, &delta, nullptr),
                   "int8.convrot inplace");
        check_cuda(cudaDeviceSynchronize(), "sync");

        auto got_w = d_dw.download();
        auto got_s = d_ds.download();
        require(got_w == d_ipw.download(), "int8.convrot inplace != oop weight");
        require(got_s == d_ips.download(), "int8.convrot inplace != oop scale");
        require(d_sw.download() == h_w_rot, "int8.convrot oop mutated base weight");

        // Verify rotated-basis matmul `(x H256) @ (W_baked_rot)^T == x @ (W_base + dW)^T`!
        std::vector<std::vector<double>> x_unrot(batch_m, std::vector<double>(cols));
        std::vector<std::vector<double>> x_rot(batch_m, std::vector<double>(cols));
        for (int m = 0; m < batch_m; ++m) {
            for (int c = 0; c < cols; ++c) {
                x_unrot[m][c] = rng.uniform(-1.0f, 1.0f);
                x_rot[m][c] = x_unrot[m][c];
            }
            ref_hadamard256_row_f64(x_rot[m]);
        }

        double dot_xy = 0.0, norm_ref = 0.0, norm_got = 0.0, sq_err = 0.0;
        for (int r = 0; r < rows; ++r) {
            // Reconstruct exact dequantized base weight in unrotated basis + exact unrotated delta.
            std::vector<double> base_unrot(cols);
            for (int c = 0; c < cols; ++c) {
                base_unrot[c] = static_cast<double>(h_w_rot[r * cols + c]) * h_s[r];
            }
            ref_hadamard256_row_f64(base_unrot);  // H256 is self-inverse!

            std::vector<double> w_ref(cols);
            const int lp = r / w2_r, lq = r % w2_r;
            for (int c = 0; c < cols; ++c) {
                double d_lora = 0.0;
                for (int k = 0; k < rank; ++k) {
                    d_lora += static_cast<double>(h_up[r * rank + k]) *
                              static_cast<double>(h_down[k * cols + c]);
                }
                const double d_lokr = 0.5 * static_cast<double>(h_w1[lp * w1_c + (c / w2_c)]) *
                                      static_cast<double>(h_w2[lq * w2_c + (c % w2_c)]);
                w_ref[c] = base_unrot[c] + 0.8 * d_lora + d_lokr;
            }

            for (int m = 0; m < batch_m; ++m) {
                double y_ref = 0.0, y_got = 0.0;
                for (int c = 0; c < cols; ++c) {
                    y_ref += x_unrot[m][c] * w_ref[c];
                    y_got += x_rot[m][c] *
                             (static_cast<double>(got_w[r * cols + c]) * static_cast<double>(got_s[r]));
                }
                dot_xy += y_ref * y_got;
                norm_ref += y_ref * y_ref;
                norm_got += y_got * y_got;
                sq_err += (y_ref - y_got) * (y_ref - y_got);
            }
        }
        const double cos_sim = dot_xy / std::sqrt(norm_ref * norm_got);
        const double snr_db = 10.0 * std::log10(norm_ref / std::max(sq_err, 1e-30));
        require(cos_sim > 0.9999, "int8.convrot rotated-basis matmul cosine similarity < 0.9999");
        require(snr_db > 38.0, "int8.convrot rotated-basis matmul SNR < 38 dB");
        std::printf("[PASS] int8.convrot cols=%d: rotated (xH)@(W_baked_rot)^T vs x@(W+dW)^T cos=%.7f SNR=%.2f dB\n",
                    cols, cos_sim, snr_db);
    }
}

// ============================================================================
// Test 4: NVFP4 parity (low_first nibbles, zero-delta exact roundtrip,
//         E2M1_OUTGROWN=7/6 rule, 16-elem error feedback, global scale_2 refit)
// ============================================================================

void test_nvfp4_parity() {
    HostRng rng(3003);
    constexpr int rows = 64, cols = 256, rank = 16;

    std::vector<uint8_t> h_w(rows * (cols / 2));
    std::vector<uint8_t> h_s(rows * (cols / 16));
    std::vector<float> h_s2(1, 0.01f);
    for (size_t i = 0; i < h_w.size(); ++i) {
        const uint32_t lo = static_cast<uint32_t>(rng.next_u64() & 0xFu);
        const uint32_t hi = static_cast<uint32_t>(rng.next_u64() & 0xFu);
        h_w[i] = static_cast<uint8_t>(lo | (hi << 4u));
    }
    for (size_t i = 0; i < h_s.size(); ++i) {
        h_s[i] = ref_encode_e4m3_nearest(rng.uniform(0.5f, 32.0f));
    }

    DevBuf<uint8_t> d_sw(h_w.size()), d_dw(h_w.size());
    DevBuf<uint8_t> d_ss(h_s.size()), d_ds(h_s.size());
    DevBuf<float> d_ss2(1), d_ds2(1), d_amax(1);
    d_sw.upload(h_w);
    d_ss.upload(h_s);
    d_ss2.upload(h_s2);

    // 4a. Zero-delta bit-exact roundtrip (preserving -0.0 nibble 0x8!).
    for (int rmode : {STRASSEN_BAKE_ROUND_NEAREST, STRASSEN_BAKE_ROUND_FEEDBACK}) {
        auto d0 = empty_delta(rmode, STRASSEN_BAKE_GRID_KEEP);
        check_cuda(strassen_lora_bake_nvfp4(
                       d_sw.ptr, d_ss.ptr, d_ss2.ptr, d_dw.ptr, d_ds.ptr, d_ds2.ptr, nullptr, rows,
                       cols, &d0, nullptr),
                   "nvfp4 zero-delta roundtrip");
        check_cuda(cudaDeviceSynchronize(), "sync");
        require(d_dw.download() == h_w, "nvfp4 zero-delta altered weight bytes (check -0.0 sign!)");
        require(d_ds.download() == h_s, "nvfp4 zero-delta altered block scales");
        require(d_ds2.download() == h_s2, "nvfp4 zero-delta altered scale_2");
    }

    // 4b. E2M1_OUTGROWN = 7/6 threshold test in KEEP mode:
    //     Block 0 has base max = 6.0 (scale=1.0, scale_2=1.0) + delta 0.5 -> 6.5 (<= 7.0) => KEEP scale 1.0.
    //     Block 1 has base max = 6.0 (scale=1.0, scale_2=1.0) + delta 1.5 -> 7.5 (> 7.0)  => GROW scale to >= 1.25.
    {
        std::vector<uint8_t> bw(16, 0x07u);  // nib 0 = 6.0, others = 0.0 -> 2 blocks of 16
        std::vector<uint8_t> bs(2, ref_encode_e4m3_nearest(1.0));
        std::vector<float> bs2(1, 1.0f);
        std::vector<float> dense(32, 0.0f);
        dense[0] = 0.5f;   // block 0 max becomes 6.5 <= 7.0
        dense[16] = 1.5f;  // block 1 max becomes 7.5 > 7.0 -> need = 1.25

        DevBuf<uint8_t> dbw(16), ddw(16), dbs(2), dds(2);
        DevBuf<float> dbs2(1), dds2(1), ddense(32);
        dbw.upload(bw);
        dbs.upload(bs);
        dbs2.upload(bs2);
        ddense.upload(dense);

        auto d = empty_delta(STRASSEN_BAKE_ROUND_NEAREST, STRASSEN_BAKE_GRID_KEEP);
        d.dense_delta = ddense.ptr;
        check_cuda(strassen_lora_bake_nvfp4(
                       dbw.ptr, dbs.ptr, dbs2.ptr, ddw.ptr, dds.ptr, dds2.ptr, nullptr, 1, 32, &d,
                       nullptr),
                   "nvfp4 outgrown test");
        check_cuda(cudaDeviceSynchronize(), "sync");
        auto got_bs = dds.download();
        require(got_bs[0] == ref_encode_e4m3_nearest(1.0),
                "nvfp4 KEEP grew block 0 scale below 7/6 threshold");
        require(ref_decode_e4m3(got_bs[1]) >= 1.25,
                "nvfp4 KEEP failed to grow block 1 scale above 7/6 threshold");
    }

    // 4c. Global scale_2 REFIT + 16-elem FEEDBACK parity (out-of-place AND in-place race check).
    {
        constexpr int g_rows = 512, g_cols = 256;
        std::vector<uint8_t> gw(g_rows * (g_cols / 2));
        std::vector<uint8_t> gs(g_rows * (g_cols / 16));
        std::vector<float> gs2(1, 0.005f);
        std::vector<float> gup(g_rows * rank), gdown(rank * g_cols);
        for (size_t i = 0; i < gw.size(); ++i) gw[i] = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
        for (size_t i = 0; i < gs.size(); ++i) gs[i] = ref_encode_e4m3_nearest(rng.uniform(0.5f, 16.0f));
        for (float& v : gup) v = rng.uniform(-0.1f, 0.1f);
        for (float& v : gdown) v = rng.uniform(-0.1f, 0.1f);

        DevBuf<uint8_t> d_gw(gw.size()), d_dw_oop(gw.size()), d_dw_ip(gw.size());
        DevBuf<uint8_t> d_gs(gs.size()), d_ds_oop(gs.size()), d_ds_ip(gs.size());
        DevBuf<float> d_gs2(1), d_ds2_oop(1), d_ds2_ip(1), d_up(gup.size()), d_down(gdown.size());
        d_gw.upload(gw);
        d_gs.upload(gs);
        d_gs2.upload(gs2);
        d_dw_ip.upload(gw);
        d_ds_ip.upload(gs);
        d_ds2_ip.upload(gs2);
        d_up.upload(gup);
        d_down.upload(gdown);

        auto d = empty_delta(STRASSEN_BAKE_ROUND_FEEDBACK, STRASSEN_BAKE_GRID_REFIT, 77u);
        d.up = d_up.ptr;
        d.down = d_down.ptr;
        d.rank = rank;

        check_cuda(strassen_lora_bake_nvfp4(
                       d_gw.ptr, d_gs.ptr, d_gs2.ptr, d_dw_oop.ptr, d_ds_oop.ptr, d_ds2_oop.ptr,
                       d_amax.ptr, g_rows, g_cols, &d, nullptr),
                   "nvfp4 global refit oop");
        check_cuda(strassen_lora_bake_nvfp4(
                       d_dw_ip.ptr, d_ds_ip.ptr, d_ds2_ip.ptr, d_dw_ip.ptr, d_ds_ip.ptr,
                       d_ds2_ip.ptr, d_amax.ptr, g_rows, g_cols, &d, nullptr),
                   "nvfp4 global refit inplace");
        check_cuda(cudaDeviceSynchronize(), "sync");

        require(d_dw_oop.download() == d_dw_ip.download(),
                "nvfp4 global refit inplace != out-of-place weight");
        require(d_ds_oop.download() == d_ds_ip.download(),
                "nvfp4 global refit inplace != out-of-place scale");
        require(d_ds2_oop.download() == d_ds2_ip.download(),
                "nvfp4 global refit inplace != out-of-place scale_2");
        require(d_gw.download() == gw, "nvfp4 oop mutated base weight");
    }

    // 4d. Tiny-delta preservation in NVFP4: 16-element FEEDBACK vs NEAREST.
    {
        constexpr int t_rows = 32, t_cols = 256, t_rank = 8;
        // All base nibbles = 0x22 (value 1.0, step = 0.5, half-step = 0.25), scale = 1.0, scale_2 = 1.0.
        std::vector<uint8_t> tw(t_rows * (t_cols / 2), 0x22u);
        std::vector<uint8_t> ts(t_rows * (t_cols / 16), ref_encode_e4m3_nearest(1.0));
        std::vector<float> ts2(1, 1.0f);
        // Constant delta = +0.10 (< half-step 0.25 -> vanishes under NEAREST, preserved by FEEDBACK).
        std::vector<float> tup(t_rows * t_rank, 0.10f / static_cast<float>(t_rank));
        std::vector<float> tdown(t_rank * t_cols, 1.0f);

        DevBuf<uint8_t> d_tw(tw.size()), d_wn(tw.size()), d_wf(tw.size());
        DevBuf<uint8_t> d_ts(ts.size()), d_sn(ts.size()), d_sf(ts.size());
        DevBuf<float> d_ts2(1), d_s2n(1), d_s2f(1), d_tup(tup.size()), d_tdown(tdown.size());
        d_tw.upload(tw);
        d_ts.upload(ts);
        d_ts2.upload(ts2);
        d_tup.upload(tup);
        d_tdown.upload(tdown);

        auto dn = empty_delta(STRASSEN_BAKE_ROUND_NEAREST, STRASSEN_BAKE_GRID_KEEP);
        dn.up = d_tup.ptr;
        dn.down = d_tdown.ptr;
        dn.rank = t_rank;
        auto df = dn;
        df.rounding_mode = STRASSEN_BAKE_ROUND_FEEDBACK;

        check_cuda(strassen_lora_bake_nvfp4(
                       d_tw.ptr, d_ts.ptr, d_ts2.ptr, d_wn.ptr, d_sn.ptr, d_s2n.ptr, nullptr,
                       t_rows, t_cols, &dn, nullptr),
                   "nvfp4 tiny nearest");
        check_cuda(strassen_lora_bake_nvfp4(
                       d_tw.ptr, d_ts.ptr, d_ts2.ptr, d_wf.ptr, d_sf.ptr, d_s2f.ptr, nullptr,
                       t_rows, t_cols, &df, nullptr),
                   "nvfp4 tiny feedback");
        check_cuda(cudaDeviceSynchronize(), "sync");

        auto wn = d_wn.download();
        auto wf = d_wf.download();
        double sum_n = 0.0, sum_f = 0.0, sum_want = 0.0;
        for (int r = 0; r < t_rows; ++r) {
            for (int c = 0; c < t_cols; ++c) {
                const uint8_t bn = wn[r * (t_cols / 2) + (c / 2)];
                const uint8_t bf = wf[r * (t_cols / 2) + (c / 2)];
                const uint32_t nn = (c % 2 == 0) ? (bn & 0x0Fu) : (bn >> 4u);
                const uint32_t nf = (c % 2 == 0) ? (bf & 0x0Fu) : (bf >> 4u);
                sum_n += ref_decode_e2m1(nn) - 1.0;
                sum_f += ref_decode_e2m1(nf) - 1.0;
                sum_want += 0.10;
            }
        }
        const double rn = sum_n / sum_want;
        const double rf = sum_f / sum_want;
        require(rn < 0.01, "expected NVFP4 NEAREST to lose sub-half-ULP delta");
        require(rf > 0.80 && rf < 1.20, "NVFP4 FEEDBACK failed to preserve tiny delta");
        std::printf("[PASS] nvfp4 parity & tiny-delta preservation: NEAREST=%.3f vs FEEDBACK=%.3f\n",
                    rn, rf);
    }
}

// ============================================================================
// Test 5: Determinism & CUDA Graph Capture/Replay Verification
// ============================================================================

void test_determinism_and_cuda_graph() {
    HostRng rng(5005);
    constexpr int rows = 128, cols = 512, rank = 32;
    std::vector<uint8_t> h_fp8(rows * cols), h_nv4(rows * (cols / 2)), h_nv4_s(rows * (cols / 16));
    std::vector<int8_t> h_i8(rows * cols);
    std::vector<float> h_s(rows, 0.01f), h_s2(1, 0.01f), h_up(rows * rank), h_down(rank * cols);
    for (auto& b : h_fp8) b = ref_encode_e4m3_nearest(rng.uniform(-200.0f, 200.0f));
    for (auto& b : h_i8) b = static_cast<int8_t>(static_cast<int>(rng.next_u64() % 255) - 127);
    for (auto& b : h_nv4) b = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
    for (auto& b : h_nv4_s) b = ref_encode_e4m3_nearest(rng.uniform(0.5f, 16.0f));
    for (auto& v : h_up) v = rng.uniform(-0.1f, 0.1f);
    for (auto& v : h_down) v = rng.uniform(-0.1f, 0.1f);

    DevBuf<uint8_t> d_fp8_src(h_fp8.size()), d_fp8_eager(h_fp8.size()), d_fp8_graph(h_fp8.size());
    DevBuf<int8_t> d_i8_src(h_i8.size()), d_i8_eager(h_i8.size()), d_i8_graph(h_i8.size());
    DevBuf<uint8_t> d_nv4_src(h_nv4.size()), d_nv4_eager(h_nv4.size()), d_nv4_graph(h_nv4.size());
    DevBuf<uint8_t> d_nv4s_src(h_nv4_s.size()), d_nv4s_eager(h_nv4_s.size()), d_nv4s_graph(h_nv4_s.size());
    DevBuf<float> d_s_src(rows), d_fp8s_e(rows), d_fp8s_g(rows), d_i8s_e(rows), d_i8s_g(rows);
    DevBuf<float> d_s2_src(1), d_s2_e(1), d_s2_g(1), d_amax(1);
    DevBuf<float> d_up(h_up.size()), d_down(h_down.size());

    d_fp8_src.upload(h_fp8);
    d_i8_src.upload(h_i8);
    d_nv4_src.upload(h_nv4);
    d_nv4s_src.upload(h_nv4_s);
    d_s_src.upload(h_s);
    d_s2_src.upload(h_s2);
    d_up.upload(h_up);
    d_down.upload(h_down);

    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreate(&stream), "cudaStreamCreate");

    for (int rmode : {STRASSEN_BAKE_ROUND_NEAREST, STRASSEN_BAKE_ROUND_FEEDBACK,
                      STRASSEN_BAKE_ROUND_STOCHASTIC}) {
        auto d = empty_delta(rmode, STRASSEN_BAKE_GRID_REFIT, 0xCAFEBABEu);
        d.up = d_up.ptr;
        d.down = d_down.ptr;
        d.rank = rank;

        // Eager run 1
        check_cuda(strassen_lora_bake_fp8_rowwise(
                       d_fp8_src.ptr, d_s_src.ptr, d_fp8_eager.ptr, d_fp8s_e.ptr, rows, cols, &d, stream),
                   "eager fp8");
        check_cuda(strassen_lora_bake_int8_convrot(
                       d_i8_src.ptr, d_s_src.ptr, d_i8_eager.ptr, d_i8s_e.ptr, rows, cols, &d, stream),
                   "eager int8");
        check_cuda(strassen_lora_bake_nvfp4(
                       d_nv4_src.ptr, d_nv4s_src.ptr, d_s2_src.ptr, d_nv4_eager.ptr, d_nv4s_eager.ptr,
                       d_s2_e.ptr, d_amax.ptr, rows, cols, &d, stream),
                   "eager nvfp4");
        check_cuda(cudaStreamSynchronize(stream), "sync eager");

        // CUDA Graph capture & replay
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "beginCapture");
        check_cuda(strassen_lora_bake_fp8_rowwise(
                       d_fp8_src.ptr, d_s_src.ptr, d_fp8_graph.ptr, d_fp8s_g.ptr, rows, cols, &d, stream),
                   "graph fp8");
        check_cuda(strassen_lora_bake_int8_convrot(
                       d_i8_src.ptr, d_s_src.ptr, d_i8_graph.ptr, d_i8s_g.ptr, rows, cols, &d, stream),
                   "graph int8");
        check_cuda(strassen_lora_bake_nvfp4(
                       d_nv4_src.ptr, d_nv4s_src.ptr, d_s2_src.ptr, d_nv4_graph.ptr, d_nv4s_graph.ptr,
                       d_s2_g.ptr, d_amax.ptr, rows, cols, &d, stream),
                   "graph nvfp4");
        check_cuda(cudaStreamEndCapture(stream, &graph), "endCapture");
        check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");

        for (int rep = 0; rep < 3; ++rep) {
            check_cuda(cudaGraphLaunch(exec, stream), "graphLaunch");
            check_cuda(cudaStreamSynchronize(stream), "sync graph");
            require(d_fp8_graph.download() == d_fp8_eager.download(), "graph fp8 != eager");
            require(d_fp8s_g.download() == d_fp8s_e.download(), "graph fp8 scale != eager");
            require(d_i8_graph.download() == d_i8_eager.download(), "graph int8 != eager");
            require(d_i8s_g.download() == d_i8s_e.download(), "graph int8 scale != eager");
            require(d_nv4_graph.download() == d_nv4_eager.download(), "graph nvfp4 != eager");
            require(d_nv4s_graph.download() == d_nv4s_eager.download(), "graph nvfp4 scale != eager");
            require(d_s2_g.download() == d_s2_e.download(), "graph nvfp4 scale_2 != eager");
        }
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
    }

    cudaStreamDestroy(stream);
    std::printf("[PASS] deterministic reproducibility & CUDA Graph capture/replay (all 3 formats x 3 rounding modes)\n");
}

// ============================================================================
// Benchmark: Full H3 / FLUX.2-sized linear stack bake + LiveLowRank vs Baked
// ============================================================================

struct BenchShape {
    const char* name;
    int rows;
    int cols;
    int count_in_model;
};

void run_benchmarks() {
    const BenchShape shapes[] = {
        {"FLUX.2 attn_qkv / out (6144x6144)", 6144, 6144, 120},
        {"FLUX.2 mlp_up/gate (18432x6144)", 18432, 6144, 60},
        {"FLUX.2 mlp_down (6144x18432)", 6144, 18432, 60},
        {"H3 attn_proj (5376x5376)", 5376, 5376, 160},
        {"H3 mlp_up (14336x5376)", 14336, 5376, 80},
        {"H3 mlp_down (5376x14336)", 5376, 14336, 80},
    };
    constexpr int rank = 32;
    constexpr int warmup = 5;
    constexpr int iters = 25;

    cudaEvent_t ev0, ev1;
    check_cuda(cudaEventCreate(&ev0), "eventCreate");
    check_cuda(cudaEventCreate(&ev1), "eventCreate");

    std::printf("\n=== Quantized-Lane LoRA Bake Benchmark (rank=%d, FEEDBACK + REFIT) ===\n", rank);
    std::printf("%-34s | %9s | %9s | %9s\n", "Layer Shape", "FP8 (ms)", "INT8 (ms)", "NVFP4 (ms)");
    std::printf("------------------------------------------------------------------------\n");

    double total_flux_fp8 = 0.0, total_flux_i8 = 0.0, total_flux_nv4 = 0.0;
    double total_h3_fp8 = 0.0, total_h3_i8 = 0.0, total_h3_nv4 = 0.0;

    for (size_t si = 0; si < std::size(shapes); ++si) {
        const auto& sh = shapes[si];
        const size_t n_elems = static_cast<size_t>(sh.rows) * sh.cols;
        DevBuf<uint8_t> d_fp8_s(n_elems), d_fp8_d(n_elems);
        DevBuf<int8_t> d_i8_s(n_elems), d_i8_d(n_elems);
        DevBuf<uint8_t> d_nv4_s(n_elems / 2), d_nv4_d(n_elems / 2);
        DevBuf<uint8_t> d_nv4sc_s(n_elems / 16), d_nv4sc_d(n_elems / 16);
        DevBuf<float> d_sc_s(sh.rows), d_sc_d(sh.rows), d_s2_s(1), d_s2_d(1);
        DevBuf<float> d_up(static_cast<size_t>(sh.rows) * rank);
        DevBuf<float> d_down(static_cast<size_t>(rank) * sh.cols);
        check_cuda(cudaMemset(d_fp8_s.ptr, 0x38, n_elems), "memset fp8");
        check_cuda(cudaMemset(d_i8_s.ptr, 16, n_elems), "memset i8");
        check_cuda(cudaMemset(d_nv4_s.ptr, 0x22, n_elems / 2), "memset nv4");
        check_cuda(cudaMemset(d_nv4sc_s.ptr, 0x38, n_elems / 16), "memset nv4sc");
        std::vector<float> ones_r(sh.rows, 0.01f), one1(1, 0.01f);
        d_sc_s.upload(ones_r);
        d_s2_s.upload(one1);
        check_cuda(cudaMemset(d_up.ptr, 0, d_up.count * sizeof(float)), "memset up");
        check_cuda(cudaMemset(d_down.ptr, 0, d_down.count * sizeof(float)), "memset down");

        auto d = empty_delta(STRASSEN_BAKE_ROUND_FEEDBACK, STRASSEN_BAKE_GRID_REFIT, 42u);
        d.up = d_up.ptr;
        d.down = d_down.ptr;
        d.rank = rank;

        auto time_fn = [&](auto&& fn) -> float {
            for (int i = 0; i < warmup; ++i) check_cuda(fn(), "warmup");
            check_cuda(cudaDeviceSynchronize(), "sync");
            check_cuda(cudaEventRecord(ev0), "ev0");
            for (int i = 0; i < iters; ++i) check_cuda(fn(), "iter");
            check_cuda(cudaEventRecord(ev1), "ev1");
            check_cuda(cudaEventSynchronize(ev1), "evSync");
            float ms = 0.0f;
            check_cuda(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
            return ms / static_cast<float>(iters);
        };

        const float fp8_ms = time_fn([&]() {
            return strassen_lora_bake_fp8_rowwise(
                d_fp8_s.ptr, d_sc_s.ptr, d_fp8_d.ptr, d_sc_d.ptr, sh.rows, sh.cols, &d, nullptr);
        });
        const float i8_ms = time_fn([&]() {
            return strassen_lora_bake_int8_convrot(
                d_i8_s.ptr, d_sc_s.ptr, d_i8_d.ptr, d_sc_d.ptr, sh.rows, sh.cols, &d, nullptr);
        });
        auto d_nv = d;
        d_nv.grid_mode = STRASSEN_BAKE_GRID_KEEP;
        const float nv4_ms = time_fn([&]() {
            return strassen_lora_bake_nvfp4(
                d_nv4_s.ptr, d_nv4sc_s.ptr, d_s2_s.ptr, d_nv4_d.ptr, d_nv4sc_d.ptr, d_s2_d.ptr,
                nullptr, sh.rows, sh.cols, &d_nv, nullptr);
        });

        std::printf("%-34s | %9.3f | %9.3f | %9.3f\n", sh.name, fp8_ms, i8_ms, nv4_ms);
        if (si < 3) {
            total_flux_fp8 += fp8_ms * sh.count_in_model;
            total_flux_i8 += i8_ms * sh.count_in_model;
            total_flux_nv4 += nv4_ms * sh.count_in_model;
        } else {
            total_h3_fp8 += fp8_ms * sh.count_in_model;
            total_h3_i8 += i8_ms * sh.count_in_model;
            total_h3_nv4 += nv4_ms * sh.count_in_model;
        }
    }
    std::printf("------------------------------------------------------------------------\n");
    std::printf("Projected full FLUX.2 stack (240 layers): FP8=%.1f ms | INT8=%.1f ms | NVFP4=%.1f ms\n",
                total_flux_fp8, total_flux_i8, total_flux_nv4);
    std::printf("Projected full H3 stack     (320 layers): FP8=%.1f ms | INT8=%.1f ms | NVFP4=%.1f ms\n",
                total_h3_fp8, total_h3_i8, total_h3_nv4);

#ifdef STRASSEN_BENCH_CUBLAS
    std::printf("\n=== Inference Speedup: Baked Single GEMM vs LiveLowRank (Base + 2 LoRA GEMMs, rank=%d) ===\n",
                rank);
    cublasHandle_t cublas = nullptr;
    require(cublasCreate(&cublas) == CUBLAS_STATUS_SUCCESS, "cublasCreate");
    const int n_dim = 6144, k_dim = 6144;
    for (int m_tokens : {1024, 4096, 8192}) {
        DevBuf<__nv_bfloat16> d_x(static_cast<size_t>(m_tokens) * k_dim);
        DevBuf<__nv_bfloat16> d_w(static_cast<size_t>(n_dim) * k_dim);
        DevBuf<__nv_bfloat16> d_a(static_cast<size_t>(rank) * k_dim);
        DevBuf<__nv_bfloat16> d_b(static_cast<size_t>(n_dim) * rank);
        DevBuf<__nv_bfloat16> d_h(static_cast<size_t>(m_tokens) * rank);
        DevBuf<__nv_bfloat16> d_y(static_cast<size_t>(m_tokens) * n_dim);
        const float one = 1.0f, zero = 0.0f;

        auto run_base = [&]() {
            cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, n_dim, m_tokens, k_dim, &one, d_w.ptr,
                         CUDA_R_16BF, k_dim, d_x.ptr, CUDA_R_16BF, k_dim, &zero, d_y.ptr,
                         CUDA_R_16BF, n_dim, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        };
        auto run_live = [&]() {
            run_base();
            cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, rank, m_tokens, k_dim, &one, d_a.ptr,
                         CUDA_R_16BF, k_dim, d_x.ptr, CUDA_R_16BF, k_dim, &zero, d_h.ptr,
                         CUDA_R_16BF, rank, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, n_dim, m_tokens, rank, &one, d_b.ptr,
                         CUDA_R_16BF, rank, d_h.ptr, CUDA_R_16BF, rank, &one, d_y.ptr,
                         CUDA_R_16BF, n_dim, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        };
        for (int i = 0; i < warmup; ++i) {
            run_base();
            run_live();
        }
        check_cuda(cudaDeviceSynchronize(), "sync");
        check_cuda(cudaEventRecord(ev0), "ev0");
        for (int i = 0; i < iters; ++i) run_base();
        check_cuda(cudaEventRecord(ev1), "ev1");
        check_cuda(cudaEventSynchronize(ev1), "evSync");
        float baked_ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&baked_ms, ev0, ev1), "elapsed");
        baked_ms /= iters;

        check_cuda(cudaEventRecord(ev0), "ev0");
        for (int i = 0; i < iters; ++i) run_live();
        check_cuda(cudaEventRecord(ev1), "ev1");
        check_cuda(cudaEventSynchronize(ev1), "evSync");
        float live_ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&live_ms, ev0, ev1), "elapsed");
        live_ms /= iters;

        std::printf("M=%4d (6144x6144): baked=%.3f ms | LiveLowRank=%.3f ms | speedup=%.2fx (saves %.3f ms/layer)\n",
                    m_tokens, baked_ms, live_ms, live_ms / baked_ms, live_ms - baked_ms);
    }
    cublasDestroy(cublas);
#endif

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
}

}  // namespace

int main(int argc, char** argv) {
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--quick") == 0) quick = true;
    }

    int dev = 0;
    cudaDeviceProp prop{};
    check_cuda(cudaGetDevice(&dev), "cudaGetDevice");
    check_cuda(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
    std::printf("Running lora_bake_bench on %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    test_verbatim_probe();
    test_fp8_rowwise_parity();
    test_int8_convrot_parity();
    test_nvfp4_parity();
    test_determinism_and_cuda_graph();
    if (!quick) {
        run_benchmarks();
    }
    std::printf("\nALL RULE 17 QUANTIZED LORA BAKE CHECKS PASSED.\n");
    return 0;
}
