// cr-769: NVFP4 on one Blackwell card. bench <libstrassen_kernels_sm120.so | -> <quant|prod|algos|fixed|step> <rows> [seconds a row]
// cuBLASLt comes from LD_LIBRARY_PATH.
#include <cublasLt.h>
#include <map>
#include <memory>
#include <random>
#include "common.h"
#include "quant.h"
extern "C" void launch_quantize_nvfp4_kernel(const void*, const void*, void*, void*, int64_t, int64_t, int64_t, int64_t, float, int, bool, cudaStream_t);
Watch* watch;
#define TILES(X) X(c128) X(m256) X(n256) X(k256) X(swap) X(ping) X(mm256) X(sw256)
#define DECL(N) int info_##N() __attribute__((weak)); int gemm_##N(const void*, const void*, const void*, const void*, void*, int, int, int, float, int, int, void*, cudaStream_t) __attribute__((weak));
TILES(DECL)
using GemmFn = int (*)(const void*, const void*, const void*, const void*, void*, int, int, int, float, int, int, void*, cudaStream_t);
using bf16 = __nv_bfloat16;
struct Prologue { const void *scale = nullptr, *shift = nullptr; int64_t scale_stride = 0, shift_stride = 0; int rows_per_entry = 1, norm = 0; float eps = 0; int activation = 0; const void* up = nullptr; };
struct Entry { const char *name, *group, *precision, *sm, *domain, *head_dims; uint32_t flags, spill; };
struct Manifest { uint32_t abi, size; uint64_t hash; uint32_t sm, os, count, active; const Entry* kernels; };
struct Table { uint32_t abi, size; uint64_t hash; uint32_t sm, os; const Manifest* manifest; void* slots[1]; };
static const Table* table = nullptr;
static void* slot(const char* name) { if (table) for (uint32_t i = 0; i < table->manifest->count; ++i) if (!strcmp(table->manifest->kernels[i].name, name) && table->slots[i]) return table->slots[i]; printf("no %s in the library\n", name); return nullptr; }
using QuantI8 = int (*)(const void*, bool, int8_t*, float*, int, int, const void*, cudaStream_t);
using Swiglu = int (*)(const void*, const void*, void*, int64_t, int, int64_t, int64_t, int, cudaStream_t);
using Adaln = int (*)(void*, const void*, const void*, const void*, const void*, const void*, int64_t, int, int64_t, float, cudaStream_t);
static int SMS; static double PEAK_MHZ = 2407, OPS = 4096;

__global__ void fill_kernel(bf16* p, size_t n, const float* noise, float scale, uint32_t a, uint32_t b, uint32_t c) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; if (i < n) p[i] = __float2bfloat16(scale * noise[(i * a + i / b + c) & 0xFFFFF]);
}
static float* noise_dev; static std::vector<float> noise(1 << 20);
static void fill(bf16* p, size_t n, float scale, uint32_t a, uint32_t b, uint32_t c) { fill_kernel<<<unsigned((n + 255) / 256), 256>>>(p, n, noise_dev, scale, a, b, c); CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); }
static float *one, *wscale, *zero; constexpr float WMAX = 0.02f * 5.5f;
static size_t scale_bytes(size_t rows, size_t k) { return (rows + 127) / 128 * 128 * ((k / 16 + 3) / 4 * 4); }
static void quant(const void* x, const float* g, void* q, void* s, int m, int k) { launch_quantize_nvfp4_kernel(x, g, q, s, m, k, m, k, 0.f, 2, false, nullptr); }

struct Lt {   // cuBLASLt's product: weight A (transposed), input B, BF16 out; the call as comfy-kitchen's ops/cublas_gemm_nvfp4.cu makes it
    cublasLtHandle_t h; cublasLtMatmulDesc_t d; cublasLtMatrixLayout_t a, b, c; std::vector<cublasLtMatmulHeuristicResult_t> found; void* work; size_t room = 256u << 20;
    Lt(void* work, int m, int n, int k, const void* ws, const void* xs, int most = 1) : work(work) {
        CK(cublasLtCreate(&h)); CK(cublasLtMatmulDescCreate(&d, CUBLAS_COMPUTE_32F, CUDA_R_32F)); const auto vec = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3; const cublasOperation_t t = CUBLAS_OP_T, no = CUBLAS_OP_N; const auto ptr = CUBLASLT_POINTER_MODE_DEVICE;
        CK(cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &vec, sizeof vec)); CK(cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &vec, sizeof vec));
        CK(cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_TRANSA, &t, sizeof t)); CK(cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_TRANSB, &no, sizeof no)); CK(cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_POINTER_MODE, &ptr, sizeof ptr));
        scales(ws, xs);
        CK(cublasLtMatrixLayoutCreate(&a, CUDA_R_4F_E2M1, k, n, k)); CK(cublasLtMatrixLayoutCreate(&b, CUDA_R_4F_E2M1, k, m, k)); CK(cublasLtMatrixLayoutCreate(&c, CUDA_R_16BF, n, m, n));
        cublasLtMatmulPreference_t p; CK(cublasLtMatmulPreferenceCreate(&p)); CK(cublasLtMatmulPreferenceSetAttribute(p, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &room, sizeof room));
        found.resize(most); int got = 0; const int e = cublasLtMatmulAlgoGetHeuristic(h, d, a, b, c, c, p, most, found.data(), &got); if (e || !got) printf("cuBLASLt offers nothing: status %d\n", e); found.resize(got); cublasLtMatmulPreferenceDestroy(p);
    }
    void scales(const void* ws, const void* xs) { CK(cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &ws, sizeof ws)); CK(cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &xs, sizeof xs)); }
    int best = 0;   // takes algorithm 67 with tile 24 where it's offered
    void prefer(const char* want) { best = 0; for (size_t i = 0; i < found.size(); ++i) if (name(i).rfind(want, 0) == 0) { best = i; return; } }
    void run(const void* w, const void* ws, const void* x, const void* xs, void* out, int i = -1) { if (i < 0) i = best; scales(ws, xs); CK(cublasLtMatmul(h, d, wscale, w, a, x, b, zero, out, c, out, c, &found[i].algo, work, room, nullptr)); }
    std::string name(int i) { std::string s; for (auto id : {CUBLASLT_ALGO_CONFIG_ID, CUBLASLT_ALGO_CONFIG_TILE_ID, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, CUBLASLT_ALGO_CONFIG_STAGES_ID, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION}) { int v = -1; size_t z; cublasLtMatmulAlgoConfigGetAttribute(&found[i].algo, id, &v, sizeof v, &z); s += std::to_string(v) + "/"; } return s; }
    ~Lt() { cublasLtMatrixLayoutDestroy(a); cublasLtMatrixLayoutDestroy(b); cublasLtMatrixLayoutDestroy(c); cublasLtMatmulDescDestroy(d); cublasLtDestroy(h); }
};
struct Weight { uint8_t *q, *s; };
static Weight weight(int n, int k, uint32_t seed) { auto* w = dev<bf16>(size_t(n) * k); fill(w, size_t(n) * k, 0.02f, 5, 1009, 333 + seed); Weight r{dev<uint8_t>(size_t(n) * k / 2), dev<uint8_t>(scale_bytes(n, k))}; CK(cudaMemset(r.s, 0, scale_bytes(n, k))); quant(w, wscale, r.q, r.s, n, k); CK(cudaDeviceSynchronize()); CK(cudaFree(w)); return r; }
static void drop(Weight w) { CK(cudaFree(w.q)); CK(cudaFree(w.s)); }
static void say(const char* what, int m, int n, int k, Row r, const char* more = "") {
    const double tf = 2.0 * m * n * k / r.ms / 1e9, nominal = SMS * OPS * PEAK_MHZ * 1e6 / 1e12, real = SMS * OPS * r.mhz * 1e6 / 1e12;
    printf("%-26s %6d x %5d <- %5d  %8.4f ms  %5.0f TF/s  %3.0f %% nominal  %3.0f %% at %4.0f MHz  %3.0f W  mem %3.0f %%  why %llx %s\n", what, m, n, k, r.ms, tf, 100 * tf / nominal, 100 * tf / real, r.mhz, r.watt, r.mem, r.why, more); fflush(stdout);
}
// 32 rows by 256 columns against the product of the values before they were quantized
static double error(const bf16* out, int n, int k, double* norm = nullptr) {
    static std::map<std::pair<int, int>, std::vector<double>> kept; auto& ref = kept[{n, k}]; auto val = [&](size_t i, float s, uint32_t a, uint32_t b, uint32_t c) { return double(__bfloat162float(__float2bfloat16(s * noise[(i * a + i / b + c) & 0xFFFFF]))); };
    const int cols = std::min(n, 256); if (ref.empty()) { ref.resize(32 * cols); for (int r = 0; r < 32; ++r) for (int c = 0; c < cols; ++c) { double v = 0; for (int i = 0; i < k; ++i) v += val(size_t(r) * k + i, 1.f, 7, 977, 0) * val(size_t(c) * k + i, 0.02f, 5, 1009, 333); ref[r * cols + c] = v; } }
    std::vector<bf16> o(size_t(32) * n); CK(cudaMemcpy(o.data(), out, o.size() * 2, cudaMemcpyDeviceToHost)); double e = 0, t = 0; for (int r = 0; r < 32; ++r) for (int c = 0; c < cols; ++c) { const double v = ref[r * cols + c], d = __bfloat162float(o[size_t(r) * n + c]) - v; e += d * d; t += v * v; }
    return std::sqrt(e / t);
}
static bool same(const uint8_t* a, const uint8_t* b, size_t n, size_t* where = nullptr) { std::vector<uint8_t> x(n), y(n); CK(cudaMemcpy(x.data(), a, n, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(y.data(), b, n, cudaMemcpyDeviceToHost)); for (size_t i = 0; i < n; ++i) if (x[i] != y[i]) { if (where) *where = i; return false; } return true; }

static void quantizers(int m, double secs) {
    auto q8 = (QuantI8)slot("quantize_int8_hadamard"); auto swi = (Swiglu)slot("swiglu_bf16"); auto ada = (Adaln)slot("adaln_layer_norm_bf16");
    for (int k : {3072, 9216, 5376, 14336}) {
        const size_t n = size_t(m) * k, sb = scale_bytes(m, k); auto* x = dev<bf16>(2 * n); fill(x, 2 * n, 1.f, 7, 977, 0); auto *q = dev<uint8_t>(n / 2), *s = dev<uint8_t>(sb), *q2 = dev<uint8_t>(n), *s2 = dev<uint8_t>(sb); auto* mid = dev<bf16>(n); auto* f = dev<float>(m); auto* mod = dev<bf16>(2 * k); fill(mod, 2 * k, 0.1f, 3, 17, 5);
        CK(cudaMemset(s, 0, sb)); quant(x, one, q, s, m, k); CK(cudaDeviceSynchronize());
        auto row = [&](const char* name, bool check, const std::function<void()>& go) {
            const char* verdict = ""; if (check) { CK(cudaMemset(q2, 0xEE, n / 2)); CK(cudaMemset(s2, 0, sb)); go(); CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); size_t at = 0; verdict = same(q, q2, n / 2, &at) && same(s, s2, sb, &at) ? "same bytes" : "DIFFERENT"; if (*verdict == 'D') printf("  first at %zu\n", at); }
            const Row r = timed(go, secs); printf("%6d x %5d  %-34s %8.4f ms  %6.0f GB/s in 16 bits  %4.0f MHz %3.0f W mem %3.0f %%  %s\n", m, k, name, r.ms, n * 2 / r.ms / 1e6, r.mhz, r.watt, r.mem, verdict); fflush(stdout);
        };
        row("upstream", true, [&] { quant(x, one, q2, s2, m, k); });
        row("line, 64-bit division", true, [&] { q_line(x, one, q2, s2, m, k, true, kAll, 1, 128, nullptr); });
        row("line, 32-bit reciprocal", true, [&] { q_line(x, one, q2, s2, m, k, false, kAll, 1, 128, nullptr); });
        row("  without the scales' store", false, [&] { q_line(x, one, q2, s2, m, k, false, kNoScales, 1, 128, nullptr); });
        row("  without the codes' store", false, [&] { q_line(x, one, q2, s2, m, k, false, kNoCodes, 1, 128, nullptr); });
        row("  only reading and the maximum", false, [&] { q_line(x, one, q2, s2, m, k, false, kRead, 1, 128, nullptr); });
        row("  empty blocks", false, [&] { q_line(x, one, q2, s2, m, k, false, kEmpty, 1, 128, nullptr); });
        row("  4 groups a thread", true, [&] { q_line(x, one, q2, s2, m, k, false, kAll, 4, 128, nullptr); });
        row("  8 groups a thread", true, [&] { q_line(x, one, q2, s2, m, k, false, kAll, 8, 128, nullptr); });
        row("  blocks of 512 threads", true, [&] { q_line(x, one, q2, s2, m, k, false, kAll, 1, 512, nullptr); });
        for (auto [w, r] : {std::pair{1, 8}, {1, 16}, {2, 8}, {2, 16}, {2, 32}, {4, 8}, {4, 16}, {8, 8}}) for (bool words : {false, true}) { char name[64]; snprintf(name, sizeof name, "strip %d warps %2d rows%s", w, r, words ? ", words" : ""); row(name, true, [&, w = w, r = r, words] { q_strip(x, one, q2, s2, m, k, w, r, words, false, nullptr); }); }
        if (q8) row("INT8's quantizer", false, [&] { CK(q8(x, false, (int8_t*)q2, f, m, k, nullptr, nullptr)); });
        if (ada) row("norm and modulation into BF16", false, [&] { CK(ada(mid, x, nullptr, nullptr, mod, mod + k, m, k, m, 1e-6f, nullptr)); });
        if (q8) { Prologue p; p.scale = mod + k; p.shift = mod; p.scale_stride = p.shift_stride = k; p.rows_per_entry = m; p.norm = 1; p.eps = 1e-6f; row("INT8's with norm and modulation", false, [&, p] { CK(q8(x, false, (int8_t*)q2, f, m, k, &p, nullptr)); }); }
        if (swi) { row("SwiGLU into BF16", false, [&] { CK(swi(x, nullptr, mid, m, k, 0, 0, 1, nullptr)); });
            CK(swi(x, nullptr, mid, m, k, 0, 0, 1, nullptr)); CK(cudaMemset(s, 0, sb)); quant(mid, one, q, s, m, k); CK(cudaDeviceSynchronize());
            for (bool words : {false, true}) row(words ? "SwiGLU and NVFP4 in one, words" : "SwiGLU and NVFP4 in one", true, [&, words] { q_strip(x, one, q2, s2, m, k, 2, 8, words, true, nullptr); }); }
        for (void* p : {(void*)x, (void*)q, (void*)s, (void*)q2, (void*)s2, (void*)mid, (void*)f, (void*)mod}) CK(cudaFree(p));
    }
}
struct Shape { int n, k; const char* what; };
static const Shape KLEIN[] = {{3072, 3072, "Klein Q/K/V/out"}, {18432, 3072, "Klein MLP in"}, {3072, 9216, "Klein MLP out"}}, H3[] = {{7168, 5376, "H3 Q/K/V"}, {5376, 7168, "H3 out"}, {28672, 5376, "H3 MLP in"}, {5376, 14336, "H3 MLP out"}}, JOINED[] = {{9216, 3072, "Klein Q+K+V"}, {27648, 3072, "Klein Q+K+V+MLP in"}, {3072, 12288, "Klein out+MLP out"}};
static void product(int m, Shape sh, double secs, bool all, int cold) {
    const int n = sh.n, k = sh.k; void* work = dev<char>(256u << 20); auto* x = dev<bf16>(size_t(m) * k); fill(x, size_t(m) * k, 1.f, 7, 977, 0); auto *xq = dev<uint8_t>(size_t(m) * k / 2), *xs = dev<uint8_t>(scale_bytes(m, k)); CK(cudaMemset(xs, 0, scale_bytes(m, k))); quant(x, one, xq, xs, m, k); CK(cudaDeviceSynchronize()); CK(cudaFree(x));
    const int copies = cold ? std::min<size_t>(64, size_t(300e6) / (size_t(n) * k / 2) + 1) : 1; std::vector<Weight> w; for (int i = 0; i < copies; ++i) w.push_back(weight(n, k, i)); auto* out = dev<bf16>(size_t(m) * n); int turn = 0; char more[96];
    printf("-- %s%s\n", sh.what, cold ? ", weights from the card's memory" : "");
    { Lt lt(work, m, n, k, w[0].s, xs); if (!lt.found.empty()) { lt.run(w[0].q, w[0].s, xq, xs, out); snprintf(more, sizeof more, "error %.4f algo %s", error(out, n, k), lt.name(0).c_str()); say("cuBLASLt", m, n, k, timed([&] { auto& c = w[turn++ % copies]; lt.run(c.q, c.s, xq, xs, out); }, secs), more); } }
    auto cut = [&](const char* name, GemmFn f, int stages, int swizzle) { if (!f) { return; } CK(cudaMemset(out, 0, size_t(m) * n * 2)); const float al = WMAX / 2688.f; const int e = f(xq, xs, w[0].q, w[0].s, out, m, n, k, al, swizzle, SMS, work, nullptr); CK(cudaGetLastError()); if (e) { printf("%s refuses: %d\n", name, e); return; } snprintf(more, sizeof more, "error %.4f stages %d", error(out, n, k), stages); char label[64]; snprintf(label, sizeof label, swizzle ? "CUTLASS %s, swizzle %d" : "CUTLASS %s", name, swizzle); say(label, m, n, k, timed([&] { auto& c = w[turn++ % copies]; f(xq, xs, c.q, c.s, out, m, n, k, al, swizzle, SMS, work, nullptr); }, secs), more); };
#define CUT(N) if (info_##N) cut(#N, gemm_##N, info_##N(), 0);
    if (all) { TILES(CUT) if (gemm_c128) { cut("c128", gemm_c128, info_c128(), 8); cut("c128", gemm_c128, info_c128(), 16); } }
    for (auto& c : w) drop(c); for (void* p : {work, (void*)xq, (void*)xs, (void*)out}) CK(cudaFree(p));
}
static void duel(int m, Shape sh, double secs) {
    const int n = sh.n, k = sh.k; void* work = dev<char>(256u << 20); auto* x = dev<bf16>(size_t(m) * k); fill(x, size_t(m) * k, 1.f, 7, 977, 0); auto *xq = dev<uint8_t>(size_t(m) * k / 2), *xs = dev<uint8_t>(scale_bytes(m, k)); CK(cudaMemset(xs, 0, scale_bytes(m, k))); quant(x, one, xq, xs, m, k); CK(cudaDeviceSynchronize()); CK(cudaFree(x));
    Weight w = weight(n, k, 0); auto* out = dev<bf16>(size_t(m) * n); Lt lt(work, m, n, k, w.s, xs, 40); const float al = WMAX / 2688.f; printf("-- %s, in turns\n", sh.what);
    std::vector<std::pair<const char*, std::function<void()>>> arms = {{"cuBLASLt's first", [&] { lt.run(w.q, w.s, xq, xs, out); }}};
    for (const char* want : {"67/23/1/", "67/24/1/"}) for (size_t i = 0; i < lt.found.size(); ++i) if (lt.name(i).rfind(want, 0) == 0) { arms.push_back({want[4] == '3' ? "cuBLASLt 67, tile 23" : "cuBLASLt 67, tile 24", [&, i] { lt.run(w.q, w.s, xq, xs, out, i); }}); break; }
#define ARM(N) if (gemm_##N) arms.push_back({"CUTLASS " #N, [&] { gemm_##N(xq, xs, w.q, w.s, out, m, n, k, al, 0, SMS, work, nullptr); }});
    ARM(c128) ARM(m256) ARM(mm256) ARM(sw256)
    timed(arms[0].second, 3 * secs); for (int turn = 0; turn < 3; ++turn) for (auto& a : arms) { timed(a.second, secs / 3); a.second(); char more[64]; snprintf(more, sizeof more, "turn %d error %.4f", turn, error(out, n, k)); say(a.first, m, n, k, timed(a.second, secs), more); }
    drop(w); for (void* p : {work, (void*)xq, (void*)xs, (void*)out}) CK(cudaFree(p));
}
static void algos(int m, Shape sh) {
    const int n = sh.n, k = sh.k; void* work = dev<char>(256u << 20); auto* x = dev<bf16>(size_t(m) * k); fill(x, size_t(m) * k, 1.f, 7, 977, 0); auto *xq = dev<uint8_t>(size_t(m) * k / 2), *xs = dev<uint8_t>(scale_bytes(m, k)); CK(cudaMemset(xs, 0, scale_bytes(m, k))); quant(x, one, xq, xs, m, k); CK(cudaDeviceSynchronize()); CK(cudaFree(x)); Weight w = weight(n, k, 0); auto* out = dev<bf16>(size_t(m) * n);
    printf("-- %s: every algorithm cuBLASLt offers\n", sh.what); Lt lt(work, m, n, k, w.s, xs, 40);
    for (size_t i = 0; i < lt.found.size(); ++i) { lt.run(w.q, w.s, xq, xs, out, i); char more[96]; snprintf(more, sizeof more, "error %.4f algo %s", error(out, n, k), lt.name(i).c_str()); say(("cuBLASLt no. " + std::to_string(i)).c_str(), m, n, k, timed([&] { lt.run(w.q, w.s, xq, xs, out, i); }, 0.2), more); }
    drop(w); for (void* p : {work, (void*)xq, (void*)xs, (void*)out}) CK(cudaFree(p));
}
// One block of Klein as the card sees it: the parts in their order, each layer's weight in a place of its own over `blocks` blocks.
static void step(int m, double secs) {
    auto swi = (Swiglu)slot("swiglu_bf16"); auto ada = (Adaln)slot("adaln_layer_norm_bf16"); if (!swi || !ada) return; const int d = 3072, ff = 9216, blocks = 6; void* work = dev<char>(256u << 20);
    auto *x = dev<bf16>(size_t(m) * d), *nx = dev<bf16>(size_t(m) * d), *h = dev<bf16>(size_t(m) * 2 * ff), *g = dev<bf16>(size_t(m) * ff), *qkv = dev<bf16>(size_t(m) * (3 * d)), *o1 = dev<bf16>(size_t(m) * d), *o2 = dev<bf16>(size_t(m) * d), *mod = dev<bf16>(2 * d), *wide = dev<bf16>(size_t(m) * (3 * d + 2 * ff));
    fill(x, size_t(m) * d, 1.f, 7, 977, 0); fill(mod, 2 * d, 0.1f, 3, 17, 5); auto *q = dev<uint8_t>(size_t(m) * ff / 2), *s = dev<uint8_t>(scale_bytes(m, ff)), *q2 = dev<uint8_t>(size_t(m) * ff / 2), *s2 = dev<uint8_t>(scale_bytes(m, ff)); struct B { Weight a, b, c, o, in, out, joined; }; std::vector<B> w; for (int i = 0; i < blocks; ++i) w.push_back({weight(d, d, 1), weight(d, d, 2), weight(d, d, 3), weight(d, d, 4), weight(2 * ff, d, 5), weight(d, ff, 6), weight(3 * d + 2 * ff, d, 7)});
    Lt small(work, m, d, d, w[0].a.s, s, 40), in(work, m, 2 * ff, d, w[0].in.s, s, 40), out(work, m, d, ff, w[0].out.s, s, 40), join(work, m, 3 * d + 2 * ff, d, w[0].joined.s, s, 40);
    auto fast = [&](const void* from, int k, bool sw) { q_strip(from, one, q, s, m, k, 2, 8, true, sw, nullptr); };
    auto body = [&](bool quick, bool fused, bool joined) { for (int i = 0; i < blocks; ++i) { B& b = w[i];
        CK(ada(nx, x, nullptr, nullptr, mod, mod + d, m, d, m, 1e-6f, nullptr)); if (quick) fast(nx, d, false); else quant(nx, one, q, s, m, d);
        if (joined) join.run(b.joined.q, b.joined.s, q, s, wide); else { small.run(b.a.q, b.a.s, q, s, qkv); small.run(b.b.q, b.b.s, q, s, qkv + size_t(m) * d); small.run(b.c.q, b.c.s, q, s, qkv + size_t(m) * 2 * d); in.run(b.in.q, b.in.s, q, s, h); }
        if (fused) fast(h, ff, true); else { CK(swi(h, nullptr, g, m, ff, 0, 0, 1, nullptr)); if (quick) fast(g, ff, false); else quant(g, one, q, s, m, ff); }
        out.run(b.out.q, b.out.s, q, s, o2); if (quick) fast(qkv, d, false); else quant(qkv, one, q, s, m, d); small.run(b.o.q, b.o.s, q, s, o1); } };
    const char* tile = "-"; std::map<int, std::unique_ptr<Lt>> inS, outS; auto stripes = [&](int count, GemmFn f) { const int part = m / count; if (!inS[count]) { inS[count].reset(new Lt(work, part, 2 * ff, d, w[0].in.s, s, 40)); outS[count].reset(new Lt(work, part, d, ff, w[0].out.s, s, 40)); }
        for (Lt* l : {inS[count].get(), outS[count].get()}) l->prefer(tile);
        const float al = WMAX / 2688.f; auto mul = [&](Lt& lt, Weight& W, const uint8_t* xq, const uint8_t* xs, void* o, int rows, int n, int k) { if (f) f(xq, xs, W.q, W.s, o, rows, n, k, al, 0, SMS, work, nullptr); else lt.run(W.q, W.s, xq, xs, o); };
        for (int i = 0; i < blocks; ++i) { B& b = w[i]; CK(ada(nx, x, nullptr, nullptr, mod, mod + d, m, d, m, 1e-6f, nullptr)); fast(nx, d, false); mul(small, b.a, q, s, qkv, m, d, d); mul(small, b.b, q, s, qkv + size_t(m) * d, m, d, d); mul(small, b.c, q, s, qkv + size_t(m) * 2 * d, m, d, d);
            for (int t = 0; t < count; ++t) { const size_t at = size_t(t) * part; mul(*inS[count], b.in, q + at * d / 2, s + at * (d / 16), h, part, 2 * ff, d); q_strip(h, one, q2, s2, part, ff, 2, 8, true, true, nullptr); mul(*outS[count], b.out, q2, s2, o2 + at * d, part, d, ff); }
            fast(qkv, d, false); mul(small, b.o, q, s, o1, m, d, d); } };
    auto srow = [&](int count, const char* which, GemmFn f) { if (m / count % 128) return; const Row r = timed([&] { stripes(count, f); }, secs * 2); printf("%-26s fused, MLP in %2d stripes of %5d rows   %7.4f ms a block  %6.1f ms for 86  %4.0f MHz %3.0f W mem %3.0f %%\n", which, count, m / count, r.ms / blocks, r.ms / blocks * 86, r.mhz, r.watt, r.mem); fflush(stdout); };
    auto row = [&](const char* name, bool a, bool b, bool c) { const Row r = timed([&] { body(a, b, c); }, secs * 2); printf("%-60s %7.4f ms a block  %6.1f ms for 86  %4.0f MHz %3.0f W mem %3.0f %% why %llx\n", name, r.ms / blocks, r.ms / blocks * 86, r.mhz, r.watt, r.mem, r.why); fflush(stdout); };
    printf("-- Klein's block without its attention, %d rows\n", m);
    for (int twice = 0; twice < 2; ++twice) for (const char* t : {"-", "67/24/1/"}) {
        tile = t; for (Lt* l : {&small, &in, &out, &join}) l->prefer(t); if (*t != '-' && small.best == 0) { printf("(no algorithm 67 in this cuBLASLt)\n"); continue; } printf("cuBLASLt's %s\n", *t == '-' ? "first" : "67 with tile 24");
        row("as in #6356 (its quantizer)", false, false, false); row("SwiGLU in the quantizer's pass", true, true, false); row("and Q, K, V and MLP in as one product", true, true, true);
        for (int c : {1, 2, 3, 4, 6, 9, 12, 22}) srow(c, "in stripes", nullptr); }
}
int main(int argc, char** argv) {
    if (argc < 4) { printf("bench <library|-> <quant|prod|cold|algos|fixed|step> <rows> [seconds]\n"); return 1; } const std::string mode = argv[2]; const int m = atoi(argv[3]); const double secs = argc > 4 ? atof(argv[4]) : 0.9;
    CK(cudaSetDevice(0)); cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0)); SMS = p.multiProcessorCount; watch = new Watch; if (strstr(p.name, "PRO")) PEAK_MHZ = 2617;
    if (strcmp(argv[1], "-")) { void* l = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL); if (!l) { printf("%s\n", dlerror()); return 1; } table = ((const Table* (*)())dlsym(l, "kernel_table"))(); }
    std::mt19937 rng(751); std::normal_distribution<float> gauss; for (auto& v : noise) v = std::max(-5.4f, std::min(5.4f, gauss(rng))); noise_dev = dev<float>(noise.size()); CK(cudaMemcpy(noise_dev, noise.data(), noise.size() * 4, cudaMemcpyHostToDevice));
    const float host[3] = {1.f, WMAX / 2688.f, 0.f}; one = dev<float>(3); wscale = one + 1; zero = one + 2; CK(cudaMemcpy(one, host, 12, cudaMemcpyHostToDevice));
    int v[3] = {}; cublasLtGetProperty(MAJOR_VERSION, &v[0]); cublasLtGetProperty(MINOR_VERSION, &v[1]); cublasLtGetProperty(PATCH_LEVEL, &v[2]);
    printf("== %s, %d SMs, cuBLASLt %d.%d.%d, %s, %d rows\n", p.name, SMS, v[0], v[1], v[2], mode.c_str(), m); fflush(stdout);
    if (mode == "quant") quantizers(m, secs);
    if (mode == "prod" || mode == "cold") { for (auto& s : KLEIN) product(m, s, secs, true, mode == "cold"); for (auto& s : H3) product(m, s, secs, true, mode == "cold"); for (auto& s : JOINED) product(m, s, secs, mode == "cold", mode == "cold"); }
    if (mode == "lt") { for (auto& s : KLEIN) product(m, s, secs, false, false); for (auto& s : H3) product(m, s, secs, false, false); for (auto& s : JOINED) product(m, s, secs, false, false); }
    if (mode == "algos") { algos(m, KLEIN[0]); algos(m, KLEIN[1]); algos(m, KLEIN[2]); algos(m, H3[0]); }
    if (mode == "fixed") for (int k : {512, 1024, 2048, 3072, 6144, 12288}) product(m, {3072, k, "inner side"}, secs, true, false);
    if (mode == "step") step(m, secs);
    if (mode == "duel") for (auto& s : KLEIN) duel(m, s, secs);
    if (mode == "duelh3") for (auto& s : H3) duel(m, s, secs);
    delete watch; return 0;
}
