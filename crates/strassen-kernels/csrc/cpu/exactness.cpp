// SPDX-License-Identifier: Apache-2.0
//
// ggml rounds a product's input: for K weights on a processor to 8 bits in blocks of 256 numbers that share a 32-bit scale
// (Q8_K), for the other packed weights and for everything on the card in blocks of 32 with a 16-bit scale (Q8_0, Q8_1), and
// for BF16 weights to BF16. The library may differ from exact results (64-bit sums) by that rounding and
// by nothing else. Printed beside it: the card's rounding, and what packing the weights costs.
#include "strassen_kernels_cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "ggml.h"

using Row = std::vector<double>;

struct Matrix {
    int64_t inputs, outputs;
    ggml_type type;
    std::vector<uint8_t> packed;
    std::vector<float> values, original;

    Matrix(int64_t inputs, int64_t outputs, ggml_type type, std::mt19937& rng)
        : inputs(inputs), outputs(outputs), type(type), packed(ggml_row_size(type, inputs) * outputs), values(inputs * outputs) {
        std::normal_distribution<float> dist(0.0f, 1.0f / std::sqrt(static_cast<float>(inputs)));
        for (float& v : values) v = dist(rng);
        original = values;
        if (type == GGML_TYPE_F32) {
            std::memcpy(packed.data(), values.data(), packed.size());
            return;
        }
        ggml_quantize_chunk(type, values.data(), packed.data(), 0, outputs, inputs, nullptr);
        ggml_get_type_traits(type)->to_float(packed.data(), values.data(), inputs * outputs);
    }
    StrassenCpuMatrix held() const { return {packed.data(), packed.size(), type}; }
    Row times(const Row& x, bool unpacked) const {
        const std::vector<float>& weights = unpacked ? original : values;
        Row y(outputs);
        for (int64_t o = 0; o < outputs; o++) {
            for (int64_t i = 0; i < inputs; i++) y[o] += static_cast<double>(weights[o * inputs + i]) * x[i];
        }
        return y;
    }
};

static Row rounded(Row x, ggml_type to) {
    if (to == GGML_TYPE_BF16) {
        for (double& v : x) v = ggml_bf16_to_fp32(ggml_fp32_to_bf16(static_cast<float>(v)));
    }
    const size_t block = to == GGML_TYPE_Q8_K ? 256 : to == GGML_TYPE_Q8_0 ? 32 : 0;
    for (size_t at = 0; block && at < x.size(); at += block) {
        const size_t end = std::min(at + block, x.size());
        double most = 0;
        for (size_t i = at; i < end; i++) most = std::max(most, std::fabs(x[i]));
        const double step = most / 127;
        const double scale = block == 32 ? ggml_fp16_to_fp32(ggml_fp32_to_fp16(static_cast<float>(step))) : step;
        for (size_t i = at; i < end; i++) x[i] = step > 0 ? std::round(x[i] / step) * scale : 0;
    }
    return x;
}

struct Mlp {
    Matrix gate, up, down;
    Row through(const Row& x, ggml_type to, bool unpacked = false) const {
        const Row in = rounded(x, to);
        const Row g = gate.times(in, unpacked);
        Row h = up.times(in, unpacked);
        for (size_t i = 0; i < h.size(); i++) h[i] *= g[i] / (1 + std::exp(-g[i]));
        return down.times(rounded(h, to), unpacked);
    }
};

static int failures = 0;
static void expect(bool ok, const char* what) {
    if (!ok) failures++;
    if (!ok) std::printf("FAILED: %s\n", what);
}

int main() {
    const StrassenCpuKernels& cpu = *strassen_cpu_kernels();
    expect(cpu.abi_version == STRASSEN_CPU_ABI_VERSION && cpu.struct_size == sizeof(StrassenCpuKernels), "the table's header");
    std::mt19937 rng(527);
    char why[256] = "";
    StrassenCpuPool* pool = cpu.pool_new(4);
    expect(pool != nullptr, "a pool of 4 threads");

    struct Case {
        const char* name;
        int64_t dim, hidden;
        ggml_type wide, narrow, input;
    };
    const Case cases[] = {
        {"a 27B's MLP, a quarter as wide, Q4_K and Q6_K", 1280, 4352, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_K},
        {"a Qwen4 expert, Q4_K", 2048, 512, GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, GGML_TYPE_Q8_K},
        {"Q5_K", 1024, 2048, GGML_TYPE_Q5_K, GGML_TYPE_Q5_K, GGML_TYPE_Q8_K},
        {"Q8_0", 1024, 2048, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0},
        {"Q4_0", 1024, 2048, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0},
        {"Q5_0", 1024, 2048, GGML_TYPE_Q5_0, GGML_TYPE_Q5_0, GGML_TYPE_Q8_0},
        {"BF16", 1024, 2048, GGML_TYPE_BF16, GGML_TYPE_BF16, GGML_TYPE_BF16},
        {"F16", 1024, 2048, GGML_TYPE_F16, GGML_TYPE_F16, GGML_TYPE_F32},
        {"F32", 1024, 2048, GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32},
    };
    for (const auto& c : cases) {
        const Mlp mlp{Matrix(c.dim, c.hidden, c.wide, rng), Matrix(c.dim, c.hidden, c.wide, rng), Matrix(c.hidden, c.dim, c.narrow, rng)};
        for (const bool outliers : {false, true}) {
            // From 8 rows on, K weights take another way through ggml (tiled.cpp).
            constexpr int64_t kRows[] = {1, 4, 19}, kAll = 24;
            std::vector<float> x(kAll * c.dim), out(kAll * c.dim, NAN);
            std::normal_distribution<float> dist;
            for (float& v : x) v = dist(rng);
            for (int64_t row = 0; outliers && row < kAll; row++) x[row * c.dim + 7] = x[row * c.dim + c.dim / 2] = 60;
            std::vector<StrassenCpuGatedMlp> calls;
            int64_t start = 0;
            for (const int64_t rows : kRows) {
                calls.push_back({mlp.gate.held(), mlp.up.held(), mlp.down.held(), c.dim, c.hidden, rows,
                                 x.data() + start * c.dim, out.data() + start * c.dim});
                start += rows;
            }
            const int32_t code = cpu.gated_mlps(pool, calls.data(), calls.size(), why, sizeof why);
            if (code) std::printf("%s\n", why);
            expect(code == 0, c.name);
            double size = 0, unexplained = 0, ours = 0, card = 0, packing = 0;
            for (int64_t row = 0; row < kAll; row++) {
                const Row in(x.begin() + row * c.dim, x.begin() + (row + 1) * c.dim);
                const Row exact = mlp.through(in, GGML_TYPE_F32), expected = mlp.through(in, c.input), on_card = mlp.through(in, GGML_TYPE_Q8_0);
                const Row original = mlp.through(in, GGML_TYPE_F32, true);
                for (int64_t i = 0; i < c.dim; i++) {
                    const double got = out[row * c.dim + i];
                    size += exact[i] * exact[i];
                    unexplained += std::pow(got - expected[i], 2);
                    ours += std::pow(got - exact[i], 2);
                    card += std::pow(on_card[i] - exact[i], 2);
                    packing += std::pow(original[i] - exact[i], 2);
                }
            }
            const auto percent = [&](double sum) { return 100 * std::sqrt(sum / size); };
            std::printf("%-46s%-14s error %.3f%%, the card's %.3f%%, packing the weights %.3f%%, unexplained %.5f%%\n", c.name,
                        outliers ? " with outliers" : "", percent(ours), percent(card), percent(packing), percent(unexplained));
            // One hidden number of 2,560 that rounds to the other side is worth 0.08%.
            expect(percent(unexplained) < 0.1, "a difference that rounding doesn't explain");
        }
        cpu.pool_pause(pool);
    }

    const Matrix w(256, 256, GGML_TYPE_Q4_K, rng);
    std::vector<float> x(256), out(256);
    const StrassenCpuGatedMlp good{w.held(), w.held(), w.held(), 256, 256, 1, x.data(), out.data()};
    const auto refused = [&](StrassenCpuGatedMlp bad, const char* what) {
        why[0] = 0;
        expect(cpu.gated_mlps(pool, &bad, 1, why, sizeof why) == -1 && why[0], what);
        std::printf("refused: %s\n", why);
    };
    expect(cpu.gated_mlps(pool, &good, 1, why, sizeof why) == 0, "a small MLP");
    auto bad = good;
    bad.up.bytes--;
    refused(bad, "a weight that's too short");
    bad = good, bad.down.type = 9999;
    refused(bad, "an unknown type");
    bad = good, bad.gate.type = GGML_TYPE_Q4_1;
    refused(bad, "Q4_1, which ggml computes less exactly than this file allows");
    bad = good, bad.dim = 250;
    refused(bad, "rows that end within a block");
    bad = good, bad.rows = 0;
    refused(bad, "no rows");
    cpu.pool_free(pool);
    std::printf(failures ? "%d failed\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
