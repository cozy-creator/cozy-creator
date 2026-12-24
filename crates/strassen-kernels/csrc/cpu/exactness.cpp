// SPDX-License-Identifier: Apache-2.0
//
// Compares the library's gated MLPs with exact ones (weights unpacked, 64-bit sums), beside the error of the card's
// kernel, which differs only in how it rounds a product's input: to 8 bits in blocks of 32 (ggml's Q8_1).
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
    std::vector<float> values;

    Matrix(int64_t inputs, int64_t outputs, ggml_type type, std::mt19937& rng)
        : inputs(inputs), outputs(outputs), type(type), packed(ggml_row_size(type, inputs) * outputs), values(inputs * outputs) {
        std::normal_distribution<float> dist(0.0f, 1.0f / std::sqrt(static_cast<float>(inputs)));
        for (float& v : values) v = dist(rng);
        if (type == GGML_TYPE_F32) {
            std::memcpy(packed.data(), values.data(), packed.size());
            return;
        }
        ggml_quantize_chunk(type, values.data(), packed.data(), 0, outputs, inputs, nullptr);
        ggml_get_type_traits(type)->to_float(packed.data(), values.data(), inputs * outputs);
    }
    StrassenCpuMatrix held() const { return {packed.data(), packed.size(), type}; }
    Row times(const Row& x) const {
        Row y(outputs);
        for (int64_t o = 0; o < outputs; o++) {
            for (int64_t i = 0; i < inputs; i++) y[o] += static_cast<double>(values[o * inputs + i]) * x[i];
        }
        return y;
    }
};

static Row as_the_card_rounds(Row x) {
    for (size_t at = 0; at < x.size(); at += 32) {
        const size_t end = std::min(at + 32, x.size());
        double most = 0;
        for (size_t i = at; i < end; i++) most = std::max(most, std::fabs(x[i]));
        const double step = most / 127;
        for (size_t i = at; i < end; i++) x[i] = step > 0 ? std::round(x[i] / step) * step : 0;
    }
    return x;
}

struct Mlp {
    Matrix gate, up, down;
    Row through(const Row& x, bool card) const {
        const Row in = card ? as_the_card_rounds(x) : x;
        const Row g = gate.times(in);
        Row h = up.times(in);
        for (size_t i = 0; i < h.size(); i++) h[i] *= g[i] / (1 + std::exp(-g[i]));
        return down.times(card ? as_the_card_rounds(h) : h);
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
    StrassenCpuPool* pool = cpu.pool_new(4, nullptr);
    expect(pool != nullptr, "a pool of 4 threads");

    struct Case {
        const char* name;
        int64_t dim, hidden;
        ggml_type wide, narrow;
    };
    const Case cases[] = {
        {"a 27B's MLP, a quarter as wide, Q4_K and Q6_K", 1280, 4352, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K},
        {"a Qwen4 expert, Q4_K", 2048, 512, GGML_TYPE_Q4_K, GGML_TYPE_Q4_K},
        {"Q5_K", 1024, 2048, GGML_TYPE_Q5_K, GGML_TYPE_Q5_K},
        {"Q8_0", 1024, 2048, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0},
        {"F32", 1024, 2048, GGML_TYPE_F32, GGML_TYPE_F32},
    };
    for (const auto& c : cases) {
        const Mlp mlp{Matrix(c.dim, c.hidden, c.wide, rng), Matrix(c.dim, c.hidden, c.wide, rng), Matrix(c.hidden, c.dim, c.narrow, rng)};
        for (const bool outliers : {false, true}) {
            // One row, then four, in one call, as two MLPs.
            std::vector<float> x(5 * c.dim), out(5 * c.dim, NAN);
            std::normal_distribution<float> dist;
            for (float& v : x) v = dist(rng);
            for (int64_t row = 0; outliers && row < 5; row++) x[row * c.dim + 7] = x[row * c.dim + c.dim / 2] = 60;
            StrassenCpuGatedMlp calls[2];
            for (int i = 0; i < 2; i++) {
                calls[i] = {mlp.gate.held(), mlp.up.held(), mlp.down.held(), c.dim, c.hidden, i ? 4 : 1,
                            x.data() + i * c.dim, out.data() + i * c.dim};
            }
            const int32_t code = cpu.gated_mlps(pool, calls, 2, why, sizeof why);
            if (code) std::printf("%s\n", why);
            expect(code == 0, c.name);
            double size = 0, ours = 0, card = 0;
            for (int64_t row = 0; row < 5; row++) {
                const Row in(x.begin() + row * c.dim, x.begin() + (row + 1) * c.dim);
                const Row exact = mlp.through(in, false), rounded = mlp.through(in, true);
                for (int64_t i = 0; i < c.dim; i++) {
                    size += exact[i] * exact[i];
                    ours += std::pow(out[row * c.dim + i] - exact[i], 2);
                    card += std::pow(rounded[i] - exact[i], 2);
                }
            }
            ours = std::sqrt(ours / size), card = std::sqrt(card / size);
            std::printf("%-48s %-13s processor %.5f%%, card %.5f%%\n", c.name, outliers ? "with outliers" : "", 100 * ours, 100 * card);
            expect(ours < 0.02, "an error below 2%");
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
    bad = good, bad.dim = 250;
    refused(bad, "rows that end within a block");
    bad = good, bad.rows = 0;
    refused(bad, "no rows");
    cpu.pool_free(pool);
    std::printf(failures ? "%d failed\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
